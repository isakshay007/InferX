"""
InferX Profiler: Component-level GPU time attribution for LLM inference.
Uses PyTorch module hooks with CUDA events for accurate per-component timing.
"""

import torch
import time
import json
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer


class InferXProfiler:
    """Profile LLM inference at the component level on GPU."""

    def __init__(self, model_name="mistralai/Mistral-7B-v0.3", dtype=torch.float16):
        self.model_name = model_name
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, device_map="cuda"
        )
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.gpu_name = torch.cuda.get_device_name(0)
        self.config = self.model.config

    def _make_hook(self, name, timings):
        """Create pre/post forward hooks that record CUDA timing."""
        def pre_hook(module, input):
            module._start_event = torch.cuda.Event(enable_timing=True)
            module._end_event = torch.cuda.Event(enable_timing=True)
            module._start_event.record()

        def post_hook(module, input, output):
            module._end_event.record()
            torch.cuda.synchronize()
            elapsed_ms = module._start_event.elapsed_time(module._end_event)
            timings[name].append(elapsed_ms)

        return pre_hook, post_hook

    def _register_hooks(self, timings):
        """Register timing hooks on all model components."""
        hooks = []
        for layer_idx in range(self.config.num_hidden_layers):
            layer = self.model.model.layers[layer_idx]

            for comp_name, module in [
                ("Attention (full)", layer.self_attn),
                ("Q Proj", layer.self_attn.q_proj),
                ("K Proj", layer.self_attn.k_proj),
                ("V Proj", layer.self_attn.v_proj),
                ("O Proj", layer.self_attn.o_proj),
                ("MLP (full)", layer.mlp),
                ("Gate Proj", layer.mlp.gate_proj),
                ("Up Proj", layer.mlp.up_proj),
                ("Down Proj", layer.mlp.down_proj),
                ("Input RMSNorm", layer.input_layernorm),
                ("Post-Attn RMSNorm", layer.post_attention_layernorm),
            ]:
                pre, post = self._make_hook(comp_name, timings)
                hooks.append(module.register_forward_pre_hook(pre))
                hooks.append(module.register_forward_hook(post))

        for comp_name, module in [
            ("Embedding", self.model.model.embed_tokens),
            ("Final RMSNorm", self.model.model.norm),
            ("LM Head", self.model.lm_head),
        ]:
            pre, post = self._make_hook(comp_name, timings)
            hooks.append(module.register_forward_pre_hook(pre))
            hooks.append(module.register_forward_hook(post))

        return hooks

    def profile_baseline(self, prompt, max_new_tokens=100):
        """Run baseline inference and return throughput metrics."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        # Warmup
        with torch.no_grad():
            _ = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)
            _ = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)

        # Timed run
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        num_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
        return {
            "tokens_generated": num_tokens,
            "total_time_s": round(elapsed, 3),
            "throughput_tokens_per_sec": round(num_tokens / elapsed, 1),
            "per_token_latency_ms": round(elapsed / num_tokens * 1000, 2),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        }

    def profile_components(self, prompt, max_new_tokens=50):
        """Profile GPU time per model component."""
        timings = defaultdict(list)
        hooks = self._register_hooks(timings)
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        # Warmup
        with torch.no_grad():
            _ = self.model.generate(**inputs, max_new_tokens=10, do_sample=False)
        timings.clear()

        # Profiled run
        with torch.no_grad():
            self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

        for h in hooks:
            h.remove()

        return dict(timings)

    def profile_prefill_vs_decode(self, prompt, decode_tokens=49):
        """Separately time prefill and decode phases."""
        prefill_timings = defaultdict(list)
        decode_timings = defaultdict(list)
        current_phase = {"value": "prefill"}

        def make_phase_hook(name):
            def pre_hook(module, input):
                module._start_event = torch.cuda.Event(enable_timing=True)
                module._end_event = torch.cuda.Event(enable_timing=True)
                module._start_event.record()

            def post_hook(module, input, output):
                module._end_event.record()
                torch.cuda.synchronize()
                elapsed_ms = module._start_event.elapsed_time(module._end_event)
                if current_phase["value"] == "prefill":
                    prefill_timings[name].append(elapsed_ms)
                else:
                    decode_timings[name].append(elapsed_ms)

            return pre_hook, post_hook

        # Register hooks
        hooks = []
        for layer_idx in range(self.config.num_hidden_layers):
            layer = self.model.model.layers[layer_idx]
            for comp_name, module in [
                ("Attention (full)", layer.self_attn),
                ("MLP (full)", layer.mlp),
                ("Input RMSNorm", layer.input_layernorm),
                ("Post-Attn RMSNorm", layer.post_attention_layernorm),
            ]:
                pre, post = make_phase_hook(comp_name)
                hooks.append(module.register_forward_pre_hook(pre))
                hooks.append(module.register_forward_hook(post))

        for comp_name, module in [
            ("Embedding", self.model.model.embed_tokens),
            ("Final RMSNorm", self.model.model.norm),
            ("LM Head", self.model.lm_head),
        ]:
            pre, post = make_phase_hook(comp_name)
            hooks.append(module.register_forward_pre_hook(pre))
            hooks.append(module.register_forward_hook(post))

        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")

        # Warmup
        with torch.no_grad():
            _ = self.model.generate(input_ids, max_new_tokens=10, do_sample=False)
        prefill_timings.clear()
        decode_timings.clear()

        # Prefill
        current_phase["value"] = "prefill"
        with torch.no_grad():
            out = self.model(input_ids, use_cache=True)
            past_kv = out.past_key_values
            next_token = out.logits[:, -1:, :].argmax(dim=-1)

        # Decode
        current_phase["value"] = "decode"
        with torch.no_grad():
            for _ in range(decode_tokens):
                out = self.model(next_token, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_token = out.logits[:, -1:, :].argmax(dim=-1)

        for h in hooks:
            h.remove()

        return dict(prefill_timings), dict(decode_timings)

    def analyze_roofline(self):
        """Compute roofline classification for each operation."""
        # A100 SXM4 40GB specs
        peak_flops = 312e12   # FP16 TFLOPS
        peak_bw = 1555e9      # GB/s
        ridge = peak_flops / peak_bw

        H = self.config.hidden_size
        I = self.config.intermediate_size
        N_KV = self.config.num_key_value_heads
        HEAD_DIM = H // self.config.num_attention_heads

        def gemm_intensity(M, K, N):
            flops = 2 * M * N * K
            bytes_t = 2 * (M * K + K * N + M * N)
            return flops / bytes_t

        results = {
            "ridge_point": round(ridge, 1),
            "peak_flops_tflops": 312,
            "peak_bandwidth_gbs": 1555,
            "operations": {}
        }

        ops = [
            ("Q Projection", 1, H, H),
            ("K Projection", 1, H, N_KV * HEAD_DIM),
            ("V Projection", 1, H, N_KV * HEAD_DIM),
            ("O Projection", 1, H, H),
            ("Gate Projection", 1, H, I),
            ("Up Projection", 1, H, I),
            ("Down Projection", 1, I, H),
        ]

        for name, M, K, N in ops:
            intensity = gemm_intensity(M, K, N)
            results["operations"][name] = {
                "arithmetic_intensity": round(intensity, 1),
                "classification": "COMPUTE-BOUND" if intensity > ridge else "MEMORY-BOUND"
            }

        # RMSNorm
        rmsnorm_intensity = (4 * H) / (2 * 3 * H)
        results["operations"]["RMSNorm"] = {
            "arithmetic_intensity": round(rmsnorm_intensity, 1),
            "classification": "MEMORY-BOUND"
        }

        return results

    def analyze_kv_cache(self):
        """Analyze KV cache memory usage and scaling."""
        N_KV = self.config.num_key_value_heads
        HEAD_DIM = self.config.hidden_size // self.config.num_attention_heads
        N_LAYERS = self.config.num_hidden_layers
        BYTES = 2  # FP16
        weights_mb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1024**2
        max_seq = self.config.max_position_embeddings

        results = {
            "model_weights_mb": round(weights_mb, 2),
            "kv_config": {"kv_heads": N_KV, "head_dim": HEAD_DIM, "layers": N_LAYERS},
            "scaling": {},
        }

        for seq_len in [100, 500, 1000, 2048, 4096, 8192, 16384, max_seq]:
            kv_mb = 2 * N_KV * seq_len * HEAD_DIM * BYTES * N_LAYERS / 1024**2
            results["scaling"][seq_len] = {
                "kv_cache_mb": round(kv_mb, 2),
                "kv_as_pct_of_weights": round(kv_mb / weights_mb * 100, 1),
            }

        max_kv = 2 * N_KV * max_seq * HEAD_DIM * BYTES * N_LAYERS / 1024**2
        available = 40960 - weights_mb
        results["max_context"] = {
            "seq_len": max_seq,
            "kv_cache_mb": round(max_kv, 2),
            "concurrent_fp16": int(available / max_kv),
            "concurrent_int8": int(available / (max_kv / 2)),
        }

        return results
