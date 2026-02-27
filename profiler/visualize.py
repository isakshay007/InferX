"""
InferX Visualization: Generate profiler dashboard plots.
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams["figure.dpi"] = 120


def generate_dashboard(report, save_path="inferx_profiler_dashboard.png"):
    """Generate the 6-panel profiler dashboard from a profiling report dict."""

    fig = plt.figure(figsize=(20, 24))
    fig.suptitle(
        f'InferX Profiler: {report["metadata"]["model"]} on {report["metadata"]["gpu"]}',
        fontsize=16, fontweight="bold", y=0.98,
    )

    # Plot 1: Component breakdown pie chart
    ax1 = fig.add_subplot(3, 2, 1)
    comps = report["component_breakdown"]["components"]
    attn_proj = sum(
        comps.get(k, {}).get("total_ms", 0)
        for k in ["Attention: Q Projection", "Attention: K Projection",
                   "Attention: V Projection", "Attention: O Projection"]
    )
    attn_total = comps.get("Attention (total)", {}).get("total_ms", 0)
    mlp_proj = sum(
        comps.get(k, {}).get("total_ms", 0)
        for k in ["MLP: Gate Projection", "MLP: Up Projection", "MLP: Down Projection"]
    )
    mlp_total = comps.get("MLP (total)", {}).get("total_ms", 0)
    norm_total = sum(
        comps.get(k, {}).get("total_ms", 0)
        for k in ["RMSNorm (input)", "RMSNorm (post-attn)", "Final RMSNorm"]
    )
    other = sum(
        comps.get(k, {}).get("total_ms", 0) for k in ["Embedding", "LM Head"]
    )

    labels = ["Attn (QKV+O)", "Attn (Flash/Rope)", "MLP (projs)", "MLP (SiLU)", "RMSNorm", "Other"]
    sizes = [attn_proj, attn_total - attn_proj, mlp_proj, mlp_total - mlp_proj, norm_total, other]
    colors = ["#2196F3", "#64B5F6", "#FF9800", "#FFB74D", "#4CAF50", "#9E9E9E"]
    ax1.pie(sizes, labels=labels, autopct="%1.1f%%", colors=colors, pctdistance=0.8, startangle=90)
    ax1.set_title("GPU Time Breakdown by Component", fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Dashboard saved to {save_path}")
