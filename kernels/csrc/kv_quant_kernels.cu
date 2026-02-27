
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// KERNEL 1: Naive (already defined in previous build)

__global__ void quantize_kv_naive_kernel(
    const half* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    float* __restrict__ zeros,
    const int seq_len,
    const int head_dim,
    const int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;
    
    int d = idx % head_dim;
    int bh = idx / (seq_len * head_dim);
    int scale_idx = bh * head_dim + d;
    
    float val = __half2float(input[idx]);
    
    float channel_min = 1e10f;
    float channel_max = -1e10f;
    int channel_start = bh * seq_len * head_dim + d;
    for (int si = 0; si < seq_len; si++) {
        float v = __half2float(input[channel_start + si * head_dim]);
        channel_min = fminf(channel_min, v);
        channel_max = fmaxf(channel_max, v);
    }
    
    float scale = (channel_max - channel_min) / 255.0f;
    if (scale < 1e-8f) scale = 1e-8f;
    float zero = channel_min;
    
    scales[scale_idx] = scale;
    zeros[scale_idx] = zero;
    
    float quantized = roundf((val - zero) / scale);
    quantized = fminf(255.0f, fmaxf(0.0f, quantized));
    output[idx] = static_cast<int8_t>(quantized - 128);
}

__global__ void dequantize_kv_naive_kernel(
    const int8_t* __restrict__ input,
    half* __restrict__ output,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const int seq_len,
    const int head_dim,
    const int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;
    
    int d = idx % head_dim;
    int bh = idx / (seq_len * head_dim);
    int scale_idx = bh * head_dim + d;
    
    float scale = scales[scale_idx];
    float zero = zeros[scale_idx];
    float val = (static_cast<float>(input[idx]) + 128.0f) * scale + zero;
    output[idx] = __float2half(val);
}

// KERNEL 2: Tiled — Shared memory for cooperative min/max
// 
// Strategy: Each block handles one (batch*head, dim) channel.
// Threads cooperatively load seq_len values into shared memory,
// perform parallel reduction for min/max, then quantize.
// This eliminates the redundant global memory reads in Kernel 1.

#define TILE_SIZE 256  // threads per block = max elements loaded per tile

__global__ void quantize_kv_tiled_kernel(
    const half* __restrict__ input,     // [batch * kv_heads * seq_len * head_dim]
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    float* __restrict__ zeros,
    const int seq_len,
    const int head_dim
) {
    // Each block handles one channel: (bh, d)
    // blockIdx.x = channel index = bh * head_dim + d
    int channel_idx = blockIdx.x;
    int bh = channel_idx / head_dim;
    int d = channel_idx % head_dim;
    int tid = threadIdx.x;
    
    // Shared memory for parallel min/max reduction
    __shared__ float s_min[TILE_SIZE];
    __shared__ float s_max[TILE_SIZE];
    
    // Phase 1: Find min/max across all seq positions for this channel
    float local_min = 1e10f;
    float local_max = -1e10f;
    
    // Each thread handles multiple seq positions (strided)
    int base = bh * seq_len * head_dim + d;
    for (int s = tid; s < seq_len; s += TILE_SIZE) {
        float v = __half2float(input[base + s * head_dim]);
        local_min = fminf(local_min, v);
        local_max = fmaxf(local_max, v);
    }
    
    s_min[tid] = local_min;
    s_max[tid] = local_max;
    __syncthreads();
    
    // Parallel reduction for min and max
    for (int stride = TILE_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + stride]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        }
        __syncthreads();
    }
    
    // Compute scale and zero (all threads read from shared mem)
    float channel_min = s_min[0];
    float channel_max = s_max[0];
    float scale = (channel_max - channel_min) / 255.0f;
    if (scale < 1e-8f) scale = 1e-8f;
    float zero = channel_min;
    
    // Thread 0 writes scale and zero
    if (tid == 0) {
        scales[channel_idx] = scale;
        zeros[channel_idx] = zero;
    }
    
    // Phase 2: Quantize all elements in this channel
    for (int s = tid; s < seq_len; s += TILE_SIZE) {
        int global_idx = bh * seq_len * head_dim + s * head_dim + d;
        float val = __half2float(input[global_idx]);
        float quantized = roundf((val - zero) / scale);
        quantized = fminf(255.0f, fmaxf(0.0f, quantized));
        output[global_idx] = static_cast<int8_t>(quantized - 128);
    }
}

__global__ void dequantize_kv_tiled_kernel(
    const int8_t* __restrict__ input,
    half* __restrict__ output,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const int seq_len,
    const int head_dim
) {
    int channel_idx = blockIdx.x;
    int bh = channel_idx / head_dim;
    int d = channel_idx % head_dim;
    int tid = threadIdx.x;
    
    float scale = scales[channel_idx];
    float zero = zeros[channel_idx];
    
    for (int s = tid; s < seq_len; s += TILE_SIZE) {
        int global_idx = bh * seq_len * head_dim + s * head_dim + d;
        float val = (static_cast<float>(input[global_idx]) + 128.0f) * scale + zero;
        output[global_idx] = __float2half(val);
    }
}

// ============================================================
// C++ wrappers
// ============================================================

std::vector<torch::Tensor> quantize_kv_naive(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.dtype() == torch::kHalf && input.dim() == 4);
    const int batch = input.size(0), kv_heads = input.size(1);
    const int seq_len = input.size(2), head_dim = input.size(3);
    const int total = input.numel();
    
    auto output = torch::empty({batch, kv_heads, seq_len, head_dim}, 
                                torch::dtype(torch::kInt8).device(input.device()));
    auto scales = torch::empty({batch * kv_heads, head_dim}, 
                                torch::dtype(torch::kFloat32).device(input.device()));
    auto zeros = torch::empty({batch * kv_heads, head_dim}, 
                               torch::dtype(torch::kFloat32).device(input.device()));
    
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    quantize_kv_naive_kernel<<<blocks, threads>>>(
        reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
        output.data_ptr<int8_t>(), scales.data_ptr<float>(), zeros.data_ptr<float>(),
        seq_len, head_dim, total);
    
    return {output, scales, zeros};
}

torch::Tensor dequantize_kv_naive(torch::Tensor input, torch::Tensor scales, 
                                   torch::Tensor zeros, int seq_len, int head_dim) {
    TORCH_CHECK(input.is_cuda() && input.dtype() == torch::kInt8);
    const int total = input.numel();
    auto output = torch::empty_like(input, torch::dtype(torch::kHalf));
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    dequantize_kv_naive_kernel<<<blocks, threads>>>(
        input.data_ptr<int8_t>(), reinterpret_cast<half*>(output.data_ptr<at::Half>()),
        scales.data_ptr<float>(), zeros.data_ptr<float>(),
        seq_len, head_dim, total);
    return output;
}

std::vector<torch::Tensor> quantize_kv_tiled(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda() && input.dtype() == torch::kHalf && input.dim() == 4);
    const int batch = input.size(0), kv_heads = input.size(1);
    const int seq_len = input.size(2), head_dim = input.size(3);
    
    auto output = torch::empty({batch, kv_heads, seq_len, head_dim}, 
                                torch::dtype(torch::kInt8).device(input.device()));
    auto scales = torch::empty({batch * kv_heads, head_dim}, 
                                torch::dtype(torch::kFloat32).device(input.device()));
    auto zeros = torch::empty({batch * kv_heads, head_dim}, 
                               torch::dtype(torch::kFloat32).device(input.device()));
    
    // One block per channel: batch * kv_heads * head_dim channels
    const int num_channels = batch * kv_heads * head_dim;
    quantize_kv_tiled_kernel<<<num_channels, TILE_SIZE>>>(
        reinterpret_cast<const half*>(input.data_ptr<at::Half>()),
        output.data_ptr<int8_t>(), scales.data_ptr<float>(), zeros.data_ptr<float>(),
        seq_len, head_dim);
    
    return {output, scales, zeros};
}

torch::Tensor dequantize_kv_tiled(torch::Tensor input, torch::Tensor scales,
                                   torch::Tensor zeros, int seq_len, int head_dim) {
    TORCH_CHECK(input.is_cuda() && input.dtype() == torch::kInt8);
    const int total = input.numel();
    const int batch_kv = scales.size(0);
    const int num_channels = batch_kv * head_dim;
    
    auto output = torch::empty_like(input, torch::dtype(torch::kHalf));
    dequantize_kv_tiled_kernel<<<num_channels, TILE_SIZE>>>(
        input.data_ptr<int8_t>(), reinterpret_cast<half*>(output.data_ptr<at::Half>()),
        scales.data_ptr<float>(), zeros.data_ptr<float>(),
        seq_len, head_dim);
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_kv_naive", &quantize_kv_naive, "Naive INT8 KV cache quantization");
    m.def("dequantize_kv_naive", &dequantize_kv_naive, "Naive INT8 KV cache dequantization");
    m.def("quantize_kv_tiled", &quantize_kv_tiled, "Tiled INT8 KV cache quantization");
    m.def("dequantize_kv_tiled", &dequantize_kv_tiled, "Tiled INT8 KV cache dequantization");
}
