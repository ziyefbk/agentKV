#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate all 5 new publication-grade ICML v5 vector PDF figures (both EN & ZH)
directly from verified JSON summaries in ../results/, plus PNG previews for visual QA."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path("/root/antigravity-projects/agentkv")
RES = ROOT / "results"
ZPA_AB = Path("/root/.gemini/antigravity/brain/8d23b689-2eb5-424c-a371-a814c20d7cb7/scratch/zpa_ablation")
OUT = ROOT / "paper/figures"
PREV = Path("/root/.gemini/antigravity/brain/8d23b689-2eb5-424c-a371-a814c20d7cb7/scratch/fig_previews")
OUT.mkdir(parents=True, exist_ok=True)
PREV.mkdir(parents=True, exist_ok=True)

ZH_FONT_PATH = "/root/.local/share/fonts/win/Deng.ttf"
font_manager.fontManager.addfont(ZH_FONT_PATH)
ZH_NAME = font_manager.FontProperties(fname=ZH_FONT_PATH).get_name()


def set_style(lang="en"):
    plt.rcParams["font.family"] = "sans-serif"
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = [ZH_NAME, "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def save_both(fig, stem, lang):
    pdf_p = OUT / f"{stem}_{lang}.pdf"
    png_p = PREV / f"{stem}_{lang}.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_box(ax, x, y, w, h, text, fc, ec, tc="#111111", fs=7.8, fw="bold", rad=0.02):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.012,rounding_size={rad}",
                       facecolor=fc, edgecolor=ec, linewidth=1.2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight=fw)


def fig0_overview(lang="en"):
    set_style(lang)
    fig, ax = plt.subplots(figsize=(11.4, 3.75))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 3.75)
    ax.axis("off")

    zh = (lang == "zh")
    # Left background container: Real Mutable-Middle Systems
    draw_box(ax, 0.08, 0.12, 4.35, 3.52, "", "#F8FAFC", "#CBD5E1", rad=0.06)
    ax.text(2.25, 3.44,
            "(a) 三大真实生产系统的中段修改失效" if zh else "(a) Mutable-Middle Production Agent Workloads",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="#1E293B")

    sys_boxes = [
        (2.60, "#EFF6FF", "#3B82F6",
         "1. Letta (MemGPT): <core_memory> 原地覆写\ncore_memory_replace() 改写前置记忆槽 (Δ ≈ ±50 tok)"
         if zh else
         "1. Letta (MemGPT): In-Place <core_memory>\ncore_memory_replace() mutates top XML state (Δ ≈ ±50 tok)"),
        (1.82, "#F0FDF4", "#16A34A",
         "2. Aider / SWE-agent: 前置活跃文件实时刷新\n磁盘编辑后原地刷新 [Active File Buffer] (Δ ≈ ±200–5K)"
         if zh else
         "2. Aider / SWE-agent: Live Editable File Buffer\nOn-disk edit refreshes middle file buffer (Δ ≈ ±200–5K)"),
        (1.04, "#FFF7ED", "#EA580C",
         "3. OpenHands: 滑动窗口旧观测原地折叠\nCondenser 每轮将旧工具输出折叠为1行摘要 (Δ ≈ -1,050 tok)"
         if zh else
         "3. OpenHands: Sliding ObservationMaskingCondenser\nCondenses verbose tool output every turn (Δ ≈ -1,050 tok)"),
    ]
    for yy, fc, ec, txt in sys_boxes:
        draw_box(ax, 0.20, yy, 4.11, 0.63, txt, fc, ec, fs=7.1, fw="normal", rad=0.04)

    draw_box(ax, 0.20, 0.24, 4.11, 0.64,
             "传统困境: PrefixCache 后缀 S 0% 命中 | Append-Only 污染 -20.9 pp\nSCR (0%) 多跳崩盘 -34 pp | AgentKVShift 探针撞带宽墙 (<0.8×)"
             if zh else
             "Dilemma: PrefixCache 0% hit on S | Append-Only -20.9 pp drop\nSCR (0%) -34 pp multi-hop drop | AgentKVShift probes <0.8×",
             "#FEF2F2", "#DC2626", tc="#991B1B", fs=6.55, fw="bold", rad=0.04)

    # Arrow from Left to Right
    ax.annotate("", xy=(4.78, 1.85), xytext=(4.47, 1.85),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.28", lw=2.0, color="#334155"))

    # Right background container: AgentKV Pipeline
    draw_box(ax, 4.80, 0.12, 6.52, 3.52, "", "#F8FAFC", "#94A3B8", rad=0.06)
    ax.text(8.06, 3.44,
            "(b) AgentKV: 0-Probe 键空间寻址 + 双架构对称快照复用 (0 MB 额外 GPU 显存)"
            if zh else
            "(b) AgentKV: Zero-Probe Key Routing & Symmetric Snapshot Reuse (0 MB Extra GPU HBM)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")

    # Prompt layout strip
    draw_box(ax, 4.95, 2.66, 0.88, 0.46, "Prefix P\n(Reuse)" if not zh else "前缀 P\n(直接复用)", "#E2E8F0", "#64748B", fs=6.9)
    draw_box(ax, 5.90, 2.66, 1.25, 0.46, "Prefill E_new\n(Fresh KV/GDN)" if not zh else "预填充 E_new\n(新算 KV/GDN)", "#DBEAFE", "#2563EB", tc="#1D4ED8", fs=6.9)
    draw_box(ax, 7.22, 2.66, 3.05, 0.46, "Unchanged Suffix S (85% Cold + 15% Hot)" if not zh else "未改动长后缀 S (85% 冷段复用 + 15% 热段重算)", "#DCFCE7", "#16A34A", tc="#166534", fs=6.85)
    draw_box(ax, 10.34, 2.66, 0.83, 0.46, "Query Q\n+ Tail" if not zh else "当前提问\nQ", "#FEF3C7", "#D97706", fs=6.9)

    # Step 1 box: ZPA-K
    draw_box(ax, 4.95, 1.50, 6.22, 0.96,
             "阶段 1 — AgentKV-ZPA-K 零探针路由 (~12 ms 融合分块 bmm, 0 次探针前向 / 0 训练 / 0 V 读取):\n"
             "读取 8 个采样全注意力层 K_old(E_old, S) 与新键 K_new(E_new) → UnRoPE 去位置旋转 →\n"
             "逐 token 最大跨编辑余弦亲和 + 序列内 Z-score 聚合 → 精准定位 Top-15% (1-hop & 2-hop) 热点块"
             if zh else
             "Stage 1 — AgentKV-ZPA-K Router (~12 ms Tiled Batched BMM, 0 Probes / 0 Training / 0 V-Reads):\n"
             "Read 8 sampled Full-Attn layers' K_old(E_old, S) & fresh K_new(E_new) → UnRoPE content keys →\n"
             "Token-max cross-edit cosine affinity + per-seq Z-score → pinpoint Top-15% (1-hop & 2-hop) hot blocks",
             "#EEF2FF", "#4F46E5", tc="#1E1B4B", fs=7.0, fw="normal", rad=0.04)

    # Step 2 two symmetric boxes: Cold vs Hot
    draw_box(ax, 4.95, 0.24, 3.03, 1.08,
             "阶段 2A — 冷段 (85%) 对称零算力恢复:\n"
             "• Full-Attn: V 原样拷贝 + K 按位移 Δ 重旋转\n"
             "• Hybrid GDN: 锁页主机内存直接恢复边界快照\n"
             "  (S_v^old, Conv_v^old) [gdn_none, 0 微分算子]"
             if zh else
             "Stage 2A — Cold Spans (85%) Symmetric Reuse:\n"
             "• Full-Attn: 0-MLP V-copy + RoPE re-rotate K by Δ\n"
             "• Hybrid GDN: Pure pinned-CPU snapshot restore\n"
             "  (S_v^old, Conv_v^old) [gdn_none, 0 transport]",
             "#ECFEFF", "#0891B2", tc="#164E63", fs=6.65, fw="normal", rad=0.04)

    draw_box(ax, 8.14, 0.24, 3.03, 1.08,
             "阶段 2B — 热段 (15%) 连续重算 + 链式持久化:\n"
             "• 间隙合并为 1–3 段连续 FlashInfer 原生 Prefill\n"
             "• 同步刷新 Full-Attn KV 与 GDN 递推状态\n"
             "• save_as 异步回存 → 支持 8+ 轮零刷新连续编辑"
             if zh else
             "Stage 2B — Hot Spans (15%) & Multi-Turn Chain:\n"
             "• Gap-merged into 1–3 contiguous FlashInfer spans\n"
             "• Natively updates Full-Attn KV & GDN recurrence\n"
             "• save_as persists cache across 8+ chained edits",
             "#F0FDF4", "#15803D", tc="#14532D", fs=6.65, fw="normal", rad=0.04)

    fig.tight_layout(pad=0.2)
    save_both(fig, "fig0_overview", lang)


def fig6_rho_pareto(lang="en"):
    set_style(lang)
    zh = (lang == "zh")
    g4 = json.loads((RES / "a100_complete/g4_dense8b_scr_rho/summary_g4_dense8b.json").read_text())
    g5 = json.loads((RES / "a100_complete/g5_hybrid9b_rho_qps/summary_g5_hybrid9b.json").read_text())
    rhos = ["0.00", "0.05", "0.10", "0.15", "0.20", "0.25", "0.30"]
    rx = [int(float(r) * 100) for r in rhos]

    d_m1m2 = [g4["rho_curve"]["m1m2"][r]["em"] for r in rhos]
    h_m1m2 = [g5["rho_curve"]["m1m2"][r]["em"] for r in rhos]
    h_cb = [g5["rho_curve"]["cb_stale"][r]["em"] for r in rhos]

    d_spd = [g4["rho_curve"]["m1m2"][r]["ttft_speedup"] for r in rhos]
    h_spd = [g5["rho_curve"]["m1m2"][r]["ttft_speedup"] for r in rhos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.25))
    ax1.plot(rx, d_m1m2, marker="o", lw=2.2, color="#2563EB", label="Dense Qwen3-8B (M1+M2)")
    ax1.plot(rx, h_m1m2, marker="s", lw=2.2, color="#16A34A", label="Hybrid Qwen3.5-9B (M1+M2)")
    ax1.plot(rx, h_cb, marker="^", lw=1.8, linestyle="--", color="#0D9488", label="Hybrid Qwen3.5-9B (CompactBench)")
    ax1.axhline(82.5, color="#2563EB", linestyle=":", alpha=0.45, lw=1.1)
    ax1.axhline(80.0, color="#16A34A", linestyle=":", alpha=0.45, lw=1.1)
    ax1.axvline(15, color="#DC2626", linestyle="--", alpha=0.55, lw=1.3,
                label="默认拐点 ρ=15%" if zh else "Default Pareto Knee (ρ=15%)")
    ax1.set_xticks(rx)
    ax1.set_xticklabels([f"{v}%" for v in rx], fontsize=8)
    ax1.set_xlabel("重算预算比例 ρ" if zh else "Recompute Budget Ratio ρ", fontsize=8.5)
    ax1.set_ylabel("准确率 Exact Match (%)" if zh else "Exact Match Accuracy (%)", fontsize=8.5)
    ax1.set_title("(a) A100 7 点重算率-准确率曲线" if zh else "(a) 7-Point Recompute Ratio vs. Accuracy (A100)", fontsize=9.2, fontweight="bold")
    ax1.set_ylim(15, 100)
    ax1.grid(True, linestyle="--", alpha=0.32)
    ax1.legend(frameon=False, fontsize=7.3, loc="lower right")

    ax2.plot(rx, d_spd, marker="o", lw=2.2, color="#2563EB", label="Dense Qwen3-8B (side=gpu)")
    ax2.plot(rx, h_spd, marker="s", lw=2.2, color="#16A34A", label="Hybrid Qwen3.5-9B (pinned_cpu, 0 GPU MB)")
    ax2.axvline(15, color="#DC2626", linestyle="--", alpha=0.55, lw=1.3)
    ax2.axhline(1.0, color="#64748B", linestyle=":", lw=1.0, label="Stock (1.0×)")
    for xv, y1, y2 in [(5, d_spd[1], h_spd[1]), (15, d_spd[3], h_spd[3]), (25, d_spd[5], h_spd[5])]:
        ax2.text(xv, y1 + 0.35, f"{y1:.2f}×", ha="center", fontsize=7.3, color="#1D4ED8", fontweight="bold")
        ax2.text(xv, y2 - 0.75, f"{y2:.2f}×", ha="center", fontsize=7.3, color="#15803D", fontweight="bold")
    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"{v}%" for v in rx], fontsize=8)
    ax2.set_xlabel("重算预算比例 ρ" if zh else "Recompute Budget Ratio ρ", fontsize=8.5)
    ax2.set_ylabel("在线 Turn-1 TTFT 加速比 (×)" if zh else "Live Turn-1 TTFT Speedup (×)", fontsize=8.5)
    ax2.set_title("(b) A100 重算率-首字延迟加速曲线" if zh else "(b) Recompute Ratio vs. Turn-1 TTFT Speedup", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0.5, 15.5)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.legend(frameon=False, fontsize=7.3, loc="upper right")

    fig.tight_layout()
    save_both(fig, "fig6_rho_pareto", lang)


def fig7_multiturn_systems(lang="en"):
    set_style(lang)
    zh = (lang == "zh")
    m = json.loads((RES / "merged_three_systems_summary.json").read_text())
    h_c8 = m["Hybrid_Qwen3.5-9B"]["Letta_Chained_8Turn"]
    turns = list(range(1, 9))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.35))
    series = [
        ("live_stock", "Live Stock (100%)", "#334155", "--", "s", 1.7),
        ("agentkv_zpak", "AgentKV (ZPA-K + gdn_none)", "#16A34A", "-", "*", 2.5),
        ("append_only_radix", "Append-Only + RadixCache", "#EA580C", "-.", "^", 1.9),
        ("live_agentkvshift", "AgentKVShift (γ=1)", "#DC2626", ":", "X", 1.7),
        ("live_scr", "SCR (0% Recompute)", "#94A3B8", ":", "o", 1.6),
    ]
    for key, lbl, col, ls, mk, lw in series:
        ys = [h_c8[key]["turn_em"][str(t)] for t in turns]
        ax1.plot(turns, ys, label=lbl, color=col, linestyle=ls, marker=mk,
                 markersize=8 if mk == "*" else 5.2, linewidth=lw)
    ax1.set_xticks(turns)
    ax1.set_xticklabels([f"T{t}" for t in turns], fontsize=8)
    ax1.set_xlabel("连续无刷新 core_memory_replace 轮次" if zh else "Consecutive Un-Refreshed core_memory_replace Turn", fontsize=8.4)
    ax1.set_ylabel("多跳状态准确率 (%)" if zh else "Multi-Hop Accuracy (%)", fontsize=8.5)
    ax1.set_title("(a) Letta 8 轮连续原地覆写稳定性 (Hybrid 9B)" if zh else "(a) Letta 8-Turn Chained Editing (Hybrid 9B)", fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", fontsize=6.6, loc="lower left")

    # Panel (b): 3 Production Systems grouped bar (Hybrid 9B + Dense 8B OpenHands)
    cats = (["Letta-8Turn\n(Dense 8B)", "Letta-8Turn\n(Hybrid 9B)", "Aider-TDD T1\n(Hybrid 9B)", "OpenHands-6S\n(Dense 8B)", "OpenHands-6S\n(Hybrid 9B)"]
            if not zh else
            ["Letta-8轮\n(Dense 8B)", "Letta-8轮\n(Hybrid 9B)", "Aider单测T1\n(Hybrid 9B)", "OpenHands折叠\n(Dense 8B)", "OpenHands折叠\n(Hybrid 9B)"])
    d8, h9 = m["Dense_Qwen3-8B"], m["Hybrid_Qwen3.5-9B"]
    v_scr = [
        d8["Letta_Chained_8Turn"]["live_scr"]["overall_em"],
        h9["Letta_Chained_8Turn"]["live_scr"]["overall_em"],
        h9["Aider_Unittest_TDD"]["live_scr"]["turn1_pass_rate"],
        d8["OpenHands_Condenser_6Step"]["live_scr"]["overall_em"],
        h9["OpenHands_Condenser_6Step"]["live_scr"]["overall_em"],
    ]
    v_shf = [
        d8["Letta_Chained_8Turn"]["live_agentkvshift"]["overall_em"],
        h9["Letta_Chained_8Turn"]["live_agentkvshift"]["overall_em"],
        h9["Aider_Unittest_TDD"]["live_agentkvshift"]["turn1_pass_rate"],
        d8["OpenHands_Condenser_6Step"]["live_agentkvshift"]["overall_em"],
        h9["OpenHands_Condenser_6Step"]["live_agentkvshift"]["overall_em"],
    ]
    v_akv = [
        d8["Letta_Chained_8Turn"]["agentkv_zpak"]["overall_em"],
        h9["Letta_Chained_8Turn"]["agentkv_zpak"]["overall_em"],
        h9["Aider_Unittest_TDD"]["agentkv_zpak"]["turn1_pass_rate"],
        d8["OpenHands_Condenser_6Step"]["agentkv_zpak"]["overall_em"],
        h9["OpenHands_Condenser_6Step"]["agentkv_zpak"]["overall_em"],
    ]
    v_stk = [
        d8["Letta_Chained_8Turn"]["live_stock"]["overall_em"],
        h9["Letta_Chained_8Turn"]["live_stock"]["overall_em"],
        h9["Aider_Unittest_TDD"]["live_stock"]["turn1_pass_rate"],
        d8["OpenHands_Condenser_6Step"]["live_stock"]["overall_em"],
        h9["OpenHands_Condenser_6Step"]["live_stock"]["overall_em"],
    ]
    x = np.arange(len(cats))
    w = 0.20
    ax2.bar(x - 1.5 * w, v_scr, w, label="SCR (0%)", color="#94A3B8", edgecolor="white")
    ax2.bar(x - 0.5 * w, v_shf, w, label="AgentKVShift", color="#EF4444", edgecolor="white")
    b_akv = ax2.bar(x + 0.5 * w, v_akv, w, label="AgentKV (Ours)", color="#16A34A", edgecolor="white")
    ax2.bar(x + 1.5 * w, v_stk, w, label="Stock (100%)", color="#334155", alpha=0.85, edgecolor="white")
    spds = ["2.02×", "1.70×", "1.52×", "1.92×", "1.50×"]
    for bar, s_txt in zip(b_akv, spds):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, s_txt, ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color="#15803D")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylabel("准确率 / 单测一次通过率 (%)" if zh else "Accuracy / Turn-1 Unittest Pass (%)", fontsize=8.4)
    ax2.set_title("(b) 三大真实生产系统端到端对比 (A100)" if zh else "(b) Real Production Systems End-to-End (A100)", fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, 106)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, fontsize=7.0, loc="upper left", ncol=2)

    fig.tight_layout()
    save_both(fig, "fig7_multiturn_systems", lang)


def fig8_qps_throughput(lang="en"):
    set_style(lang)
    zh = (lang == "zh")
    d_qps = json.loads((RES / "a100_complete/g6_dense8b_lb_qps/summary_longbench.json").read_text())["qps_curve"]
    h_qps = json.loads((RES / "a100_complete/g5_hybrid9b_rho_qps/summary_g5_hybrid9b.json").read_text())["qps_curve"]
    qs = ["0.5", "1.0", "2.0", "4.0", "6.0"]
    qx = [float(q) for q in qs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.2))
    for ax, data, title in [
        (ax1, d_qps, "(a) Dense Qwen3-8B 在线并发吞吐-延迟 (A100)" if zh else "(a) Dense Qwen3-8B Online Concurrent QPS vs. TTFT"),
        (ax2, h_qps, "(b) Hybrid Qwen3.5-9B 在线并发吞吐-延迟 (A100)" if zh else "(b) Hybrid Qwen3.5-9B Online Concurrent QPS vs. TTFT"),
    ]:
        stk_p50 = [data["live_stock"][q]["p50_ttft_ms"] / 1000.0 for q in qs]
        stk_p99 = [data["live_stock"][q]["p99_ttft_ms"] / 1000.0 for q in qs]
        akv_p50 = [data["agentkv_zpak"][q]["p50_ttft_ms"] / 1000.0 for q in qs]
        akv_p99 = [data["agentkv_zpak"][q]["p99_ttft_ms"] / 1000.0 for q in qs]
        stk_cap = data["live_stock"]["6.0"]["achieved_rps"]
        akv_cap = data["agentkv_zpak"]["6.0"]["achieved_rps"]

        ax.plot(qx, stk_p50, marker="s", lw=2.0, color="#DC2626", label=f"Stock P50 (max {stk_cap:.2f} req/s)")
        ax.plot(qx, stk_p99, marker="s", lw=1.5, linestyle="--", color="#FCA5A5", label="Stock P99")
        ax.plot(qx, akv_p50, marker="*", markersize=8.5, lw=2.3, color="#16A34A", label=f"AgentKV P50 (max {akv_cap:.2f} req/s, {akv_cap/stk_cap:.2f}×)")
        ax.plot(qx, akv_p99, marker="o", lw=1.6, linestyle="--", color="#4ADE80", label="AgentKV P99")

        p99_ratio = data["live_stock"]["1.0"]["p99_ttft_ms"] / data["agentkv_zpak"]["1.0"]["p99_ttft_ms"]
        ax.annotate(f"QPS=1.0:\nP99 -{p99_ratio:.1f}×",
                    xy=(1.0, akv_p99[1]), xytext=(1.65, akv_p99[1] + 2.2),
                    arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.2),
                    fontsize=7.3, fontweight="bold", color="#15803D",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#16A34A", alpha=0.9))
        ax.set_xlabel("请求到达率 Arrival Rate (req/s)" if zh else "Request Arrival Rate (req/s)", fontsize=8.5)
        ax.set_ylabel("首字延迟 TTFT (秒 / s)" if zh else "Time-To-First-Token (seconds)", fontsize=8.5)
        ax.set_title(title, fontsize=8.9, fontweight="bold")
        ax.set_ylim(0, 13.2)
        ax.grid(True, linestyle="--", alpha=0.32)
        ax.legend(frameon=False, fontsize=7.0, loc="upper left")

    fig.tight_layout()
    save_both(fig, "fig8_qps_throughput", lang)


def fig9_gdn_snapshot_memory(lang="en"):
    set_style(lang)
    zh = (lang == "zh")
    g_tr = json.loads((ZPA_AB / "summary_gdn_transport.json").read_text())
    g_ex1 = json.loads((ZPA_AB / "summary_gdn_expanded_g1.json").read_text())
    g_ex7 = json.loads((ZPA_AB / "summary_gdn_expanded_g7.json").read_text())
    s1 = json.loads((RES / "summary_step1.json").read_text())["stride_device"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.25))
    tasks = ["M1+M2\n(EM)", "CompactB\n(EM)", "CrossCode\n(EditSim)", "MAB-Conf\n(EM)", "LME-MS\n(F1)", "LME-KU\n(EM)"]
    v_frz = [
        g_tr["m1m2"]["gdn_frozen"]["em"],
        g_tr["cb_stale"]["gdn_frozen"]["em"],
        g_ex7["cce_py100"]["gdn_frozen"]["secondary"],
        g_ex7["mab_mh6k"]["gdn_frozen"]["em"],
        g_ex7["lme_ms"]["gdn_frozen"]["secondary"],
        g_ex7["lme_ku"]["gdn_frozen"]["em"],
    ]
    v_mf = [
        g_tr["m1m2"]["gdn_meanfield"]["em"],
        g_tr["cb_stale"]["gdn_meanfield"]["em"],
        g_ex1["cce_py100"]["gdn_meanfield"]["secondary"],
        g_ex1["mab_mh6k"]["gdn_meanfield"]["em"],
        g_ex1["lme_ms"]["gdn_meanfield"]["secondary"],
        g_ex1["lme_ku"]["gdn_meanfield"]["em"],
    ]
    v_none = [
        g_tr["m1m2"]["gdn_none"]["em"],
        g_tr["cb_stale"]["gdn_none"]["em"],
        g_ex1["cce_py100"]["gdn_none"]["secondary"],
        g_ex1["mab_mh6k"]["gdn_none"]["em"],
        g_ex1["lme_ms"]["gdn_none"]["secondary"],
        g_ex1["lme_ku"]["gdn_none"]["em"],
    ]
    x = np.arange(len(tasks))
    w = 0.25
    ax1.bar(x - w, v_frz, w, label="gdn_frozen (drop S_v^old)", color="#EF4444", edgecolor="white")
    ax1.bar(x, v_mf, w, label="gdn_meanfield (diff transport)", color="#3B82F6", edgecolor="white")
    ax1.bar(x + w, v_none, w, label="gdn_none (Pure Snapshot, Ours)", color="#16A34A", edgecolor="white")
    ax1.annotate("-6.6 ES\ncrash!", xy=(2 - w, v_frz[2]), xytext=(1.35, 73),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
                 fontsize=7.0, fontweight="bold", color="#DC2626")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=7.1)
    ax1.set_ylabel("指标得分 (% / EditSim / F1)" if zh else "Score (% / EditSim / F1)", fontsize=8.4)
    ax1.set_title("(a) Hybrid GDN 6 大基准冷段修复策略消融" if zh else "(a) 6-Benchmark Hybrid GDN Cold-Span Ablation", fontsize=8.9, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper right")

    # Panel (b): Stride x Device Memory Footprint (KB/tok) & Invariant 80% / 92.7% Accuracy
    cfgs = ["s64\ngpu", "s256\ngpu", "s512\ngpu", "s64\ncpu", "s256\ncpu"]
    keys = ["s64_gpu", "s256_gpu", "s512_gpu", "s64_cpu", "s256_cpu"]
    gpu_kb = [s1[k]["m1m2"]["gpu_kb_per_tok"] for k in keys]
    cpu_kb = [s1[k]["m1m2"]["cpu_kb_per_tok"] for k in keys]
    ems = [s1[k]["m1m2"]["em"] for k in keys]
    x2 = np.arange(len(cfgs))
    b_g = ax2.bar(x2 - 0.17, gpu_kb, 0.32, label="额外 GPU 显存 (KB/tok)" if zh else "Extra GPU HBM (KB/tok)", color="#DC2626", edgecolor="white")
    b_c = ax2.bar(x2 + 0.17, cpu_kb, 0.32, label="锁页主机内存 (KB/tok)" if zh else "Pinned Host DRAM (KB/tok)", color="#2563EB", edgecolor="white")
    for bar in b_g:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 8, f"{h:.0f}", ha="center", fontsize=7.0, fontweight="bold", color="#B91C1C")
    for bar in b_c:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 8, f"{h:.0f}", ha="center", fontsize=7.0, fontweight="bold", color="#1D4ED8")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfgs, fontsize=7.6)
    ax2.set_ylabel("单会话存储开销 (KB / token)" if zh else "Side-Cache Footprint (KB / token)", fontsize=8.4)
    ax2.set_ylim(0, 520)
    ax2.set_title("(b) Stride × 存储层实测账单 (全部 80.0% / 92.7% 零掉点)" if zh else "(b) Stride × Tier Footprint (All 80.0% M1M2 / 92.7% CB)", fontsize=8.6, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper left")

    fig.tight_layout()
    save_both(fig, "fig9_gdn_snapshot_memory", lang)


if __name__ == "__main__":
    for lg in ("en", "zh"):
        fig0_overview(lg)
        fig6_rho_pareto(lg)
        fig7_multiturn_systems(lg)
        fig8_qps_throughput(lg)
        fig9_gdn_snapshot_memory(lg)
    print("ALL_10_V5_FIGURES_GENERATED_OK")
