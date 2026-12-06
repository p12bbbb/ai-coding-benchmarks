#!/usr/bin/env python3
"""Generate Chinese benchmark comparison charts from results.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]
RESULTS_PATH = ROOT / "results.json"
OUT_DIR = ROOT


def setup_font():
    for fp in FONT_CANDIDATES:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            prop = font_manager.FontProperties(fname=fp)
            plt.rcParams["font.family"] = prop.get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_data():
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    rows = [r for r in data["results"] if r.get("status") == "ok"]
    return data["environment"], data["config"], rows


def short_label(r):
    mapping = {
        "Qwen/Qwen3-8B-AWQ": "Qwen3-8B\n(AWQ 4-bit)",
        "Qwen/Qwen3-14B-AWQ": "Qwen3-14B\n(AWQ 4-bit)",
        "google/gemma-4-E4B-it": "Gemma-4-E4B-it\n(BF16 · PLE 4.5B有效)",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "DeepSeek-R1-Llama-8B\n(BF16 · Llama架构)",
        "Qwen/Qwen3-8B": "Qwen3-8B\n(BF16 · 稠密GQA)",
        "Qwen/Qwen3.5-9B": "Qwen3.5-9B\n(BF16 · 混合线性)",
    }
    return mapping.get(r["id"], r["label"])


def compact_label(r):
    mapping = {
        "Qwen/Qwen3-8B-AWQ": "Qwen3-8B (AWQ 4-bit)",
        "Qwen/Qwen3-14B-AWQ": "Qwen3-14B (AWQ 4-bit)",
        "google/gemma-4-E4B-it": "Gemma-4-E4B-it (BF16)",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "DeepSeek-R1-Llama-8B (BF16)",
        "Qwen/Qwen3-8B": "Qwen3-8B (BF16)",
        "Qwen/Qwen3.5-9B": "Qwen3.5-9B (BF16)",
    }
    return mapping.get(r["id"], r["label"])


def bar_color(r):
    if r["precision"] == "AWQ 4-bit":
        return "#0D9488" if "8B" in r["id"] else "#0EA5E9"
    if "gemma" in r["id"].lower():
        return "#6366F1"
    if "3.5" in r["id"]:
        return "#F59E0B"
    return "#64748B"


def plot_speed_chart(env, rows):
    ordered = sorted(rows, key=lambda x: x["single_median_tok_per_s"], reverse=True)
    y = np.arange(len(ordered))
    labels = [short_label(r) for r in ordered]
    single_vals = [r["single_median_tok_per_s"] for r in ordered]
    conc_vals = [r["concurrent8_median_out_tok_per_s"] for r in ordered]
    colors = [bar_color(r) for r in ordered]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.6, 7.8), dpi=220, sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.10}
    )
    fig.patch.set_facecolor("#F8FAFC")

    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.grid(axis="x", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
        ax.set_axisbelow(True)

    bars1 = ax1.barh(y, single_vals, height=0.58, color=colors, edgecolor="none", zorder=3)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10.4, color="#0F172A", fontweight="bold")
    ax1.set_xlim(0, 72)
    ax1.set_xlabel("生成速度 (tokens/s)  ↑ 越高越好", fontsize=10.5, color="#334155", labelpad=8)
    ax1.set_title("单请求生成速度（输入 500 / 输出 256 tokens）", fontsize=12.2, fontweight="bold", color="#0F172A", pad=14)

    for bar, r, v in zip(bars1, ordered, single_vals):
        extra = ""
        if r["id"] == "Qwen/Qwen3-8B-AWQ":
            extra = "  (2.78× vs BF16)"
        elif r["id"] == "Qwen/Qwen3-14B-AWQ":
            extra = "  (1.68× vs 8B BF16)"
        elif r["id"] == "google/gemma-4-E4B-it":
            extra = "  (BF16 最快)"
        ax1.text(
            v + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.2f}{extra}",
            va="center",
            ha="left",
            fontsize=9.6,
            fontweight="bold",
            color="#0F172A",
        )

    bars2 = ax2.barh(y, conc_vals, height=0.58, color=colors, edgecolor="none", zorder=3)
    ax2.set_xlim(0, 445)
    ax2.set_xlabel("8 并发总输出吞吐 (tokens/s)  ↑ 越高越好", fontsize=10.5, color="#334155", labelpad=8)
    ax2.set_title("8 并发总输出吞吐（总输出 2,048 tokens）", fontsize=12.2, fontweight="bold", color="#0F172A", pad=14)
    ax2.tick_params(axis="y", length=0)

    for bar, r, v, sv in zip(bars2, ordered, conc_vals, single_vals):
        mult = v / sv
        ax2.text(
            v + 6.0,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f} tok/s  ({mult:.1f}× 并发放大)",
            va="center",
            ha="left",
            fontsize=9.6,
            fontweight="bold",
            color="#0F172A",
        )

    legend_handles = [
        Patch(facecolor="#0D9488", label="AWQ 4-bit (8B)"),
        Patch(facecolor="#0EA5E9", label="AWQ 4-bit (14B)"),
        Patch(facecolor="#6366F1", label="BF16 · PLE 架构 (Gemma 4)"),
        Patch(facecolor="#64748B", label="BF16 · 标准稠密 GQA (8B)"),
        Patch(facecolor="#F59E0B", label="BF16 · 混合线性注意力 (9B)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.878),
        ncol=5,
        frameon=False,
        fontsize=9.5,
    )

    fig.suptitle(
        "Google Colab 单卡 L4 (24GB) 开源小模型推理实测：生成速度与并发吞吐",
        fontsize=16,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.text(
        0.5,
        0.912,
        "核心发现：4-bit AWQ 让 Qwen3-8B 单请求提速 2.78×，甚至让 14B 量化模型全面反超 8B BF16；BF16 同档中 Gemma-4-E4B 凭 PLE 架构领先 56%",
        ha="center",
        fontsize=10.3,
        color="#475569",
    )
    fig.text(
        0.5,
        0.022,
        f"环境：{env['gpu_name']} ({env['gpu_vram_total_gib']} GiB) | vLLM {env['vllm_version']} | PyTorch {env['torch_version']} | "
        "条件：输入 500 / 输出 256 tokens，temperature=0，禁用前缀缓存，重复 3 次取中位数",
        ha="center",
        fontsize=9.2,
        color="#64748B",
    )

    plt.subplots_adjust(left=0.175, right=0.975, top=0.775, bottom=0.115)
    out_path = OUT_DIR / "colab-llm-speed.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_vram_and_quadrant(env, rows):
    ordered = sorted(rows, key=lambda x: x["model_weights_vram_gib"])
    y = np.arange(len(ordered))
    labels = [compact_label(r) for r in ordered]
    weights = np.array([r["model_weights_vram_gib"] for r in ordered])
    kv = np.array([r["kv_cache_vram_gib"] for r in ordered])
    total_alloc = np.array([r["vram_total_allocated_gib"] for r in ordered])
    overhead = np.maximum(0.2, total_alloc - weights - kv)
    kv_tokens = [r["kv_cache_max_tokens"] for r in ordered]
    total_vram = env["gpu_vram_total_gib"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 7.8), dpi=220,
        gridspec_kw={"width_ratios": [1.14, 1.04], "wspace": 0.21}
    )
    fig.patch.set_facecolor("#F8FAFC")

    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.grid(True, linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
        ax.set_axisbelow(True)

    h = 0.56
    ax1.barh(y, weights, height=h, color="#1E40AF", label="模型权重显存 (GiB)", zorder=3)
    ax1.barh(y, kv, left=weights, height=h, color="#10B981", label="可用 KV Cache 池 (GiB)", zorder=3)
    ax1.barh(y, overhead, left=weights + kv, height=h, color="#CBD5E1", label="CUDA Graph / 运行时开销", zorder=3)
    ax1.axvline(total_vram, color="#DC2626", linestyle="--", linewidth=1.6, zorder=4)
    ax1.text(
        total_vram - 0.3, 5.45,
        f"L4 物理上限 {total_vram:.2f} GiB",
        color="#DC2626", fontsize=8.8, fontweight="bold", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.8),
        zorder=6,
    )

    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10.2, fontweight="bold", color="#0F172A")
    ax1.set_xlim(0, 31.8)
    ax1.set_ylim(5.65, -0.65)
    ax1.set_xlabel("显存分配 (GiB)（vLLM gpu_memory_utilization = 0.90）", fontsize=10.2, color="#334155", labelpad=8)
    ax1.set_title("显存结构拆解与可用 KV Cache 容量", fontsize=12.4, fontweight="bold", color="#0F172A", pad=28)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.075),
        ncol=3,
        frameon=False,
        fontsize=8.9,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    for i, (w, k, tot, ktok) in enumerate(zip(weights, kv, total_alloc, kv_tokens)):
        ax1.text(w / 2, i, f"{w:.2f}G", va="center", ha="center", color="#FFFFFF", fontsize=9.2, fontweight="bold", zorder=5)
        if k >= 2.8:
            ax1.text(w + k / 2, i, f"{k:.2f}G", va="center", ha="center", color="#FFFFFF", fontsize=8.8, fontweight="bold", zorder=5)
        else:
            ax1.text(w + k / 2, i, f"{k:.1f}G", va="center", ha="center", color="#FFFFFF", fontsize=8.0, fontweight="bold", zorder=5)
        ax1.text(
            total_vram + 0.65,
            i,
            f"KV 池 {ktok/1000:.1f}K tok",
            va="center",
            ha="left",
            fontsize=9.3,
            fontweight="bold",
            color="#0F766E" if ktok >= 50000 else "#334155",
        )

    ax2.set_xlim(3.2, 19.6)
    ax2.set_ylim(9.5, 53.5)
    ax2.set_xlabel("模型权重显存占用 (GiB)  ← 越低越省显存", fontsize=10.2, color="#334155", labelpad=8)
    ax2.set_ylabel("单请求生成速度 (tokens/s)  ↑ 越快", fontsize=10.2, color="#334155", labelpad=8)
    ax2.set_title("显存效率 vs 生成速度（气泡大小 = 8 并发吞吐）", fontsize=12.4, fontweight="bold", color="#0F172A", pad=28)

    sweet = FancyBboxPatch(
        (3.8, 22.5), 11.4, 28.5,
        boxstyle="round,pad=0.3",
        facecolor="#ECFDF5", edgecolor="#6EE7B7", linewidth=1.2, linestyle="--", alpha=0.55, zorder=1
    )
    ax2.add_patch(sweet)
    ax2.text(4.2, 49.6, "L4 高性价比推荐区（低显存 / 高速度）", fontsize=9.2, fontweight="bold", color="#047857", zorder=2)

    q_bf16 = next(r for r in rows if r["id"] == "Qwen/Qwen3-8B")
    q_awq = next(r for r in rows if r["id"] == "Qwen/Qwen3-8B-AWQ")
    ax2.annotate(
        "",
        xy=(q_awq["model_weights_vram_gib"] + 0.65, q_awq["single_median_tok_per_s"] - 1.3),
        xytext=(q_bf16["model_weights_vram_gib"] - 0.45, q_bf16["single_median_tok_per_s"] + 1.1),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", color="#0D9488", lw=2.2, connectionstyle="arc3,rad=0.22"),
        zorder=3,
    )
    ax2.text(
        13.2, 39.2,
        "同模型 AWQ 4-bit 量化收益\n权重 -62.6% | 速度 2.78×\nKV 容量 4.72×",
        fontsize=8.9, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F0FDFA", edgecolor="#5EEAD4", lw=1.0),
        ha="center", va="center", zorder=6,
    )

    label_specs = {
        "Qwen/Qwen3-8B-AWQ": (7.3, 45.8, "left", False),
        "Qwen/Qwen3-14B-AWQ": (8.1, 27.6, "right", False),
        "google/gemma-4-E4B-it": (15.4, 29.5, "left", True),
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": (11.6, 19.6, "right", True),
        "Qwen/Qwen3-8B": (13.6, 12.1, "right", True),
        "Qwen/Qwen3.5-9B": (17.5, 21.8, "center", True),
    }

    for r in rows:
        x_val = r["model_weights_vram_gib"]
        y_val = r["single_median_tok_per_s"]
        c_val = r["concurrent8_median_out_tok_per_s"]
        col = bar_color(r)
        ax2.scatter(x_val, y_val, s=c_val * 2.6, color=col, alpha=0.88, edgecolors="#FFFFFF", linewidths=2.0, zorder=5)
        tx, ty, ha, use_arrow = label_specs[r["id"]]
        short_name = compact_label(r).replace(" (BF16)", "\n(BF16)").replace(" (AWQ 4-bit)", "\n(AWQ 4-bit)")
        txt = f"{short_name}\n{y_val:.1f} / {c_val:.0f} tok/s"
        if use_arrow:
            ax2.annotate(
                txt,
                xy=(x_val, y_val),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color="#0F172A",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=1.0, shrinkA=2, shrinkB=8),
                zorder=7,
            )
        else:
            ax2.text(
                tx, ty, txt,
                fontsize=8.6,
                fontweight="bold",
                color="#0F172A",
                ha=ha,
                va="center",
                zorder=7,
            )

    fig.suptitle(
        "单卡 L4 (24GB) 显存账本与量化选型：为什么 AWQ 4-bit 是 24GB 显存的胜负手",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.text(
        0.5,
        0.913,
        "BF16 8B–9B 权重吃掉 64%–74% 物理显存，留给高并发的 KV 空间捉襟见肘；4-bit AWQ 释放近 10 GiB 显存并同步解锁 14B 级模型",
        ha="center",
        fontsize=10.3,
        color="#475569",
    )
    fig.text(
        0.5,
        0.022,
        f"注：右图标注格式为「单请求 / 8 并发输出 tok/s」；数据基于 {env['gpu_name']} ({env['gpu_vram_total_gib']} GiB) + vLLM {env['vllm_version']} 实测",
        ha="center",
        fontsize=9.2,
        color="#64748B",
    )

    plt.subplots_adjust(left=0.165, right=0.975, top=0.79, bottom=0.115)
    out_path = OUT_DIR / "colab-llm-vram-quant.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    setup_font()
    env, cfg, rows = load_data()
    plot_speed_chart(env, rows)
    plot_vram_and_quadrant(env, rows)
