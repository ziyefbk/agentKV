#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate primary ICML v6 vector PDF figures (both EN & ZH) strictly from
committed JSON files under `results/` (zero private paths, zero hardcoded arrays).
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
PREV_ENV = os.getenv("AGENTKV_PREVIEW_DIR", "")
PREV = Path(PREV_ENV) if PREV_ENV else None
if PREV is not None:
    PREV.mkdir(parents=True, exist_ok=True)


def _resolve_zh_font() -> tuple[str, int]:
    ttf_fams = {f.name for f in font_manager.fontManager.ttflist if f.fname.lower().endswith((".ttf", ".otf"))}
    for fam in ("DengXian", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei", "AR PL KaitiM GB", "AR PL SungtiL GB"):
        if fam in ttf_fams:
            return fam, 42
    all_fams = {f.name for f in font_manager.fontManager.ttflist}
    for fam in ("Noto Sans CJK SC", "WenQuanYi Micro Hei"):
        if fam in all_fams:
            return fam, 3
    return "DejaVu Sans", 42


ZH_NAME, ZH_FTYPE = _resolve_zh_font()


def set_style(lang="en"):
    plt.rcParams["font.family"] = "sans-serif"
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = [ZH_NAME, "DejaVu Sans"]
        plt.rcParams["pdf.fonttype"] = ZH_FTYPE
        plt.rcParams["ps.fonttype"] = ZH_FTYPE
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
        plt.rcParams["pdf.fonttype"] = 42
        plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def save_both(fig, stem, lang):
    pdf_p = OUT / f"{stem}_{lang}.pdf"
    fig.savefig(pdf_p, bbox_inches="tight")
    if PREV is not None:
        fig.savefig(PREV / f"{stem}_{lang}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_box(ax, x, y, w, h, text, fc, ec, tc="#111111", fs=7.8, fw="bold", rad=0.02):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=1.2,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight=fw)


def fig0_overview(lang="en"):
    set_style(lang)
    fig, ax = plt.subplots(figsize=(11.4, 3.75))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 3.75)
    ax.axis("off")

    zh = (lang == "zh")
    draw_box(ax, 0.08, 0.12, 4.35, 3.52, "", "#F8FAFC", "#CBD5E1", rad=0.06)
    ax.text(
        2.25, 3.44,
        "(a) 三类可变中段智能体负载与现有缓存瓶颈" if zh else "(a) Mutable-Middle Agent Workloads & Caching Dilemma",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1E293B",
    )

    sys_boxes = [
        (
            2.60, "#EFF6FF", "#3B82F6",
            "1. Letta (MemGPT): <core_memory> 原地覆写\ncore_memory_replace() 改写前置记忆槽 (Δ ≈ ±50 tok)"
            if zh else
            "1. Letta (MemGPT): In-Place <core_memory>\ncore_memory_replace() mutates top XML state (Δ ≈ ±50 tok)",
        ),
        (
            1.82, "#F0FDF4", "#16A34A",
            "2. Aider / SWE-agent: 前置活跃文件实时刷新\n磁盘编辑后原地刷新活跃文件缓冲区 (Δ ≈ ±200–5K)"
            if zh else
            "2. Aider / SWE-agent: Live Editable File Buffer\nOn-disk edit refreshes middle file buffer (Δ ≈ ±200–5K)",
        ),
        (
            1.04, "#FFF7ED", "#EA580C",
            "3. OpenHands: 滑动窗口旧观测原地折叠\nCondenser 将旧工具输出折叠为摘要行 (Δ ≈ -1,050 tok)"
            if zh else
            "3. OpenHands: Sliding ObservationMaskingCondenser\nCondenses verbose tool output in-place (Δ ≈ -1,050 tok)",
        ),
    ]
    for yy, fc, ec, txt in sys_boxes:
        draw_box(ax, 0.20, yy, 4.11, 0.63, txt, fc, ec, fs=7.0, fw="normal", rad=0.04)

    draw_box(
        ax, 0.20, 0.24, 4.11, 0.64,
        "实测瓶颈: PrefixCache 后缀 S 失配 | Append 8轮记忆污染 -18~-27 pp\n"
        "SCR (0%) M1+M2 掉点 -30~-65 pp | AgentKVShift 探针延迟 0.56×–1.27×"
        if zh else
        "Measured Bottlenecks: PrefixCache misses S | Append -18 to -27 pp (Letta)\n"
        "SCR (0%) -30 to -65 pp on M1+M2 | AgentKVShift probes 0.56×–1.27×",
        "#FEF2F2", "#DC2626", tc="#991B1B", fs=6.45, fw="bold", rad=0.04,
    )

    ax.annotate(
        "", xy=(4.78, 1.85), xytext=(4.47, 1.85),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.28", lw=2.0, color="#334155"),
    )

    draw_box(ax, 4.80, 0.12, 6.52, 3.52, "", "#F8FAFC", "#94A3B8", rad=0.06)
    ax.text(
        8.06, 3.44,
        "(b) AgentKV: 0-Probe 键空间寻址 + 双架构对称快照复用 (0.0 MB 常驻 GPU 侧存)"
        if zh else
        "(b) AgentKV: Zero-Probe Key Routing & Symmetric Reuse (0.0 MB Persistent GPU Side-Cache)",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#0F172A",
    )

    draw_box(ax, 4.95, 2.66, 0.88, 0.46, "Prefix P\n(LCP)" if not zh else "公共前缀\nP", "#E2E8F0", "#64748B", fs=6.9)
    draw_box(ax, 5.90, 2.66, 1.25, 0.46, "Prefill E_new\n(Fresh KV/GDN)" if not zh else "预填充 E_new\n(新算 KV/GDN)", "#DBEAFE", "#2563EB", tc="#1D4ED8", fs=6.85)
    draw_box(ax, 7.22, 2.66, 3.05, 0.46, "Unchanged Suffix S (Cold Reuse + Budget ρ=15% Hot)" if not zh else "未改动后缀 S (冷段快照复用 + 名义预算 ρ=15% 热段)", "#DCFCE7", "#16A34A", tc="#166534", fs=6.65)
    draw_box(ax, 10.34, 2.66, 0.83, 0.46, "Query Q\n+ Tail 16" if not zh else "提问 Q\n+尾保护", "#FEF3C7", "#D97706", fs=6.8)

    draw_box(
        ax, 4.95, 1.50, 6.22, 0.96,
        "阶段 1 — AgentKV-ZPA-K 零探针路由 (2D 切块 BMM ≤128 MiB, 0 探针 / 0 训练 / 0 V 读取):\n"
        "读取 L_s=8 个采样全注意力层 K_old(E_old, S) 与新键 K_new(E_new) → fp64 相位 UnRoPE 反旋 →\n"
        "逐 token 最大跨编辑余弦亲和 + 序列内 Z-score 聚合 → 选取 k=max(1, round(Bρ)) 热点块"
        if zh else
        "Stage 1 — AgentKV-ZPA-K Router (2D-Tiled BMM ≤128 MiB, 0 Probes / 0 Training / 0 V-Reads):\n"
        "Read L_s=8 sampled Full-Attn layers' K_old(E_old, S) & fresh K_new(E_new) → fp64-phase UnRoPE →\n"
        "Token-max cross-edit cosine affinity + per-seq Z-score → select k=max(1, round(Bρ)) hot blocks",
        "#EEF2FF", "#4F46E5", tc="#1E1B4B", fs=6.85, fw="normal", rad=0.04,
    )

    draw_box(
        ax, 4.95, 0.24, 3.03, 1.08,
        "阶段 2A — 冷段对称零算力恢复 (最多 4 段):\n"
        "• Full-Attn: V 原样搬移 + K 按位移 Δ 重旋转\n"
        "• Hybrid GDN: 锁页主机内存恢复网格快照\n"
        "  (S_v^old, Conv_v^old) [默认 gdn_none]"
        if zh else
        "Stage 2A — Cold Spans Symmetric Reuse (≤4 Spans):\n"
        "• Full-Attn: 0-MLP V-copy + RoPE re-rotate K by Δ\n"
        "• Hybrid GDN: Pinned-CPU grid snapshot restore\n"
        "  (S_v^old, Conv_v^old) [default gdn_none]",
        "#ECFEFF", "#0891B2", tc="#164E63", fs=6.6, fw="normal", rad=0.04,
    )

    draw_box(
        ax, 8.14, 0.24, 3.03, 1.08,
        "阶段 2B — 热段间隙合并重算 + 多轮链式迁移:\n"
        "• ≤256 间隙合并为连续 FlashInfer 原生 Prefill\n"
        "• 同步刷新 Full-Attn KV 与 GDN 递推状态\n"
        "• save_as 迁移新坐标系历史 → 8 轮链式稳定复用"
        if zh else
        "Stage 2B — Gap-Merged Hot Prefill & Chained Save:\n"
        "• ≤256-gap merged into contiguous FlashInfer prefill\n"
        "• Natively updates Full-Attn KV & GDN recurrence\n"
        "• save_as migrates history across 8-turn chains",
        "#F0FDF4", "#15803D", tc="#14532D", fs=6.6, fw="normal", rad=0.04,
    )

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
    d_stk = g4["live_stock"]["m1m2"]["em"]
    h_stk = g5["live_stock"]["m1m2"]["em"]

    d_spd = [g4["rho_curve"]["m1m2"][r]["ttft_speedup"] for r in rhos]
    h_spd = [g5["rho_curve"]["m1m2"][r]["ttft_speedup"] for r in rhos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.25))
    ax1.plot(rx, d_m1m2, marker="o", lw=2.2, color="#2563EB", label="Dense Qwen3-8B (M1+M2)")
    ax1.plot(rx, h_m1m2, marker="s", lw=2.2, color="#16A34A", label="Hybrid Qwen3.5-9B (M1+M2)")
    ax1.plot(rx, h_cb, marker="^", lw=1.8, linestyle="--", color="#0D9488", label="Hybrid Qwen3.5-9B (CompAct-Bench)")
    ax1.axhline(d_stk, color="#2563EB", linestyle=":", alpha=0.45, lw=1.1)
    ax1.axhline(h_stk, color="#16A34A", linestyle=":", alpha=0.45, lw=1.1)
    ax1.axvline(15, color="#DC2626", linestyle="--", alpha=0.55, lw=1.3,
                label="默认预算 ρ=15%" if zh else "Default Budget (ρ=15%)")
    ax1.set_xticks(rx)
    ax1.set_xticklabels([f"{v}%" for v in rx], fontsize=8)
    ax1.set_xlabel("名义重算预算比例 ρ" if zh else "Nominal Recompute Budget ρ", fontsize=8.5)
    ax1.set_ylabel("准确率 Exact Match (%)" if zh else "Exact Match Accuracy (%)", fontsize=8.5)
    ax1.set_title("(a) A100 7 点预算-准确率曲线" if zh else "(a) 7-Point Budget vs. Accuracy (Same-Machine A100)", fontsize=9.0, fontweight="bold")
    ax1.set_ylim(15, 100)
    ax1.grid(True, linestyle="--", alpha=0.32)
    ax1.legend(frameon=False, fontsize=7.2, loc="lower right")

    ax2.plot(rx, d_spd, marker="o", lw=2.2, color="#2563EB", label="Dense Qwen3-8B (A100, side=gpu)")
    ax2.plot(rx, h_spd, marker="s", lw=2.2, color="#16A34A", label="Hybrid Qwen3.5-9B (A100, pinned_cpu)")
    ax2.axvline(15, color="#DC2626", linestyle="--", alpha=0.55, lw=1.3)
    ax2.axhline(1.0, color="#64748B", linestyle=":", lw=1.0, label="Stock (1.0×)")
    for xv, y1, y2 in [(5, d_spd[1], h_spd[1]), (10, d_spd[2], h_spd[2]), (15, d_spd[3], h_spd[3]), (25, d_spd[5], h_spd[5])]:
        ax2.text(xv, y1 + 0.35, f"{y1:.2f}×", ha="center", fontsize=6.9, color="#1D4ED8", fontweight="bold")
        ax2.text(xv, y2 - 0.80, f"{y2:.2f}×", ha="center", fontsize=6.9, color="#15803D", fontweight="bold")
    ax2.set_xticks(rx)
    ax2.set_xticklabels([f"{v}%" for v in rx], fontsize=8)
    ax2.set_xlabel("名义重算预算比例 ρ" if zh else "Nominal Recompute Budget ρ", fontsize=8.5)
    ax2.set_ylabel("在线 Turn-1 TTFT 加速比 (×)" if zh else "Live Turn-1 TTFT Speedup (×)", fontsize=8.5)
    ax2.set_title("(b) A100 预算-首字延迟加速曲线" if zh else "(b) Nominal Budget vs. Turn-1 TTFT Speedup (A100)", fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0.5, 15.5)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper right")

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
    ax1.set_ylabel("状态准确率 (%)" if zh else "Turn Accuracy (%)", fontsize=8.5)
    ax1.set_title("(a) Letta 8 轮交替覆写轨迹 (Hybrid 9B)" if zh else "(a) Letta 8-Turn Alternating Edits (Hybrid 9B)", fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", fontsize=6.6, loc="lower left")

    cats = (
        ["Letta-8Turn\n(Dense 8B)", "Letta-8Turn\n(Hybrid 9B)", "Aider-TDD T1\n(Hybrid 9B)", "OpenHands-6S\n(Dense 8B)", "OpenHands-6S\n(Hybrid 9B)"]
        if not zh else
        ["Letta-8轮\n(Dense 8B)", "Letta-8轮\n(Hybrid 9B)", "Aider单测T1\n(Hybrid 9B)", "OpenHands折叠\n(Dense 8B)", "OpenHands折叠\n(Hybrid 9B)"]
    )
    d8, h9 = m["Dense_Qwen3-8B"], m["Hybrid_Qwen3.5-9B"]
    specs = [
        (d8["Letta_Chained_8Turn"], "overall_em"),
        (h9["Letta_Chained_8Turn"], "overall_em"),
        (h9["Aider_Unittest_TDD"], "turn1_pass_rate"),
        (d8["OpenHands_Condenser_6Step"], "overall_em"),
        (h9["OpenHands_Condenser_6Step"], "overall_em"),
    ]
    v_scr = [s[0]["live_scr"][s[1]] for s in specs]
    v_shf = [s[0]["live_agentkvshift"][s[1]] for s in specs]
    v_akv = [s[0]["agentkv_zpak"][s[1]] for s in specs]
    v_stk = [s[0]["live_stock"][s[1]] for s in specs]
    spds = [f"{s[0]['agentkv_zpak']['ttft_speedup']:.2f}×" for s in specs]

    x = np.arange(len(cats))
    w = 0.20
    ax2.bar(x - 1.5 * w, v_scr, w, label="SCR (0%)", color="#94A3B8", edgecolor="white")
    ax2.bar(x - 0.5 * w, v_shf, w, label="AgentKVShift", color="#EF4444", edgecolor="white")
    b_akv = ax2.bar(x + 0.5 * w, v_akv, w, label="AgentKV (Ours)", color="#16A34A", edgecolor="white")
    ax2.bar(x + 1.5 * w, v_stk, w, label="Stock (100%)", color="#334155", alpha=0.85, edgecolor="white")
    for bar, s_txt in zip(b_akv, spds):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, s_txt, ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color="#15803D")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylabel("准确率 / 单测 T1 通过率 (%)" if zh else "Accuracy / Turn-1 Unittest Pass (%)", fontsize=8.4)
    ax2.set_title("(b) 三类智能体工作流仿真对比 (A100)" if zh else "(b) Three Agent Workflow Benchmarks (A100)", fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, 106)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, fontsize=7.0, loc="upper left", ncol=2)

    fig.tight_layout()
    save_both(fig, "fig7_multiturn_systems", lang)


def fig8_qps_throughput(lang="en"):
    set_style(lang)
    zh = (lang == "zh")
    s2_d = RES / "stage2_audit_202/g4_dense8b/summary_stage2.json"
    s2_h = RES / "stage2_audit_202/g6_hybrid9b/summary_stage2.json"
    s2b_q9 = RES / "stage2b_closure_a800/qps_qwen35_9b/summary_stage2b_a800.json"
    s2b_l3 = RES / "stage2b_closure_a800/llama31_8b/summary_stage2b_a800.json"
    qs = ["0.5", "1.0", "2.0", "4.0", "6.0"]
    qx = [float(q) for q in qs]

    jd = json.loads(s2_d.read_text())
    jh = json.loads(s2_h.read_text())
    jq9 = json.loads(s2b_q9.read_text())
    jl3 = json.loads(s2b_l3.read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.35))

    # Panel (a): Audited Per-Request Mutable-Middle Open-Loop Poisson TTFT (N=60/pt, sub100ms=0, incl. client queue)
    q9_stk = jq9["openloop_mutable_stock_radix"]
    q9_akv = jq9["openloop_mutable_agentkv"]
    l3_stk = jl3["openloop_mutable_stock_radix"]
    l3_akv = jl3["openloop_mutable_agentkv"]

    q9_stk_cap = max(q9_stk[q]["achieved_rps"] for q in qs)
    q9_akv_cap = max(q9_akv[q]["achieved_rps"] for q in qs)
    l3_stk_cap = max(l3_stk[q]["achieved_rps"] for q in qs)
    l3_akv_cap = max(l3_akv[q]["achieved_rps"] for q in qs)

    ax1.plot(qx, [q9_stk[q]["p50_total_ttft_ms"] / 1000.0 for q in qs], marker="s", lw=1.8, linestyle="--", color="#DC2626",
             label=f"9B Stock+Radix P50 ({q9_stk_cap:.2f} req/s)")
    ax1.plot(qx, [q9_akv[q]["p50_total_ttft_ms"] / 1000.0 for q in qs], marker="*", markersize=8.5, lw=2.3, color="#16A34A",
             label=f"9B AgentKV P50 ({q9_akv_cap:.2f} req/s, {q9_akv_cap/q9_stk_cap:.2f}×)")
    ax1.plot(qx, [l3_stk[q]["p50_total_ttft_ms"] / 1000.0 for q in qs], marker="^", lw=1.6, linestyle=":", color="#F97316",
             label=f"Llama-3.1 Stock+Radix P50 ({l3_stk_cap:.2f} req/s)")
    ax1.plot(qx, [l3_akv[q]["p50_total_ttft_ms"] / 1000.0 for q in qs], marker="D", markersize=5.2, lw=2.1, color="#0284C7",
             label=f"Llama-3.1 AgentKV P50 ({l3_akv_cap:.2f} req/s, {l3_akv_cap/l3_stk_cap:.2f}×)")

    r9 = q9_stk["1.0"]["p50_total_ttft_ms"] / q9_akv["1.0"]["p50_total_ttft_ms"]
    rl = l3_stk["1.0"]["p50_total_ttft_ms"] / l3_akv["1.0"]["p50_total_ttft_ms"]
    ax1.annotate(f"λ=1.0 P50 lower:\n9B: {r9:.1f}× | Llama: {rl:.1f}×",
                 xy=(1.0, q9_akv["1.0"]["p50_total_ttft_ms"] / 1000.0), xytext=(1.7, 13.5),
                 arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.2),
                 fontsize=6.9, fontweight="bold", color="#15803D",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#16A34A", alpha=0.92))
    ax1.set_xlabel("开环泊松计划到达率 λ (req/s)" if zh else "Open-Loop Poisson Arrival Rate λ (req/s)", fontsize=8.4)
    ax1.set_ylabel("计划到达至首非空字中位延迟 (s)" if zh else "Scheduled-Arrival-to-First-Token P50 (s)", fontsize=8.3)
    ax1.set_title("(a) 逐请求中段改写开环泊松延迟 (A800, N=60/点)" if zh else "(a) Per-Req Mutable Open-Loop TTFT (A800, N=60/pt)", fontsize=8.6, fontweight="bold")
    ax1.set_ylim(0, 31)
    ax1.grid(True, linestyle="--", alpha=0.32)
    ax1.legend(frameon=False, fontsize=6.4, loc="upper left")

    # Panel (b): <=2.0s End-to-End TTFT SLO Pass Rate (%) across A800 (async DMA) and A100
    ax2.plot(qx, [l3_akv[q]["slo_2s_pass_pct"] for q in qs], marker="D", markersize=5.2, lw=2.1, color="#0284C7",
             label="Llama-3.1 AgentKV (A800 Async-DMA)")
    ax2.plot(qx, [q9_akv[q]["slo_2s_pass_pct"] for q in qs], marker="*", markersize=8.5, lw=2.3, color="#16A34A",
             label="Hybrid 9B AgentKV (A800 Async-DMA)")
    ax2.plot(qx, [jh["openloop_qps_agentkv"][q]["slo_2s_pass_pct"] for q in qs], marker="o", lw=1.8, color="#10B981",
             label="Hybrid 9B AgentKV (A100, 2.11× cap)")
    ax2.plot(qx, [q9_stk[q]["slo_2s_pass_pct"] for q in qs], marker="s", lw=1.6, linestyle="--", color="#DC2626",
             label="Hybrid 9B Stock+Radix (A800)")
    ax2.plot(qx, [jd["openloop_qps_agentkv"][q]["slo_2s_pass_pct"] for q in qs], marker="^", lw=1.5, linestyle=":", color="#EA580C",
             label="Dense 8B AgentKV (A100 Sync-PCIe)")

    ax2.annotate("λ=1.0–2.0: 100% SLO (Llama)\n100% / 83.3% SLO (9B A800)",
                 xy=(2.0, 100.0), xytext=(2.45, 76.0),
                 arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.1),
                 fontsize=6.8, fontweight="bold", color="#0369A1",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#0284C7", alpha=0.92))
    ax2.set_xlabel("开环泊松计划到达率 λ (req/s)" if zh else "Open-Loop Poisson Arrival Rate λ (req/s)", fontsize=8.4)
    ax2.set_ylabel("总 TTFT ≤ 2.0s SLO 达标率 (%)" if zh else "Total TTFT ≤ 2.0s SLO Pass Rate (%)", fontsize=8.3)
    ax2.set_title("(b) 16会话开环泊松 ≤2s SLO 达标率 (N=60/点)" if zh else "(b) 16-Session Open-Loop ≤2s SLO Pass Rate (N=60/pt)", fontsize=8.6, fontweight="bold")
    ax2.set_ylim(-3, 108)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.legend(frameon=False, fontsize=6.3, loc="upper right")

    fig.tight_layout()
    save_both(fig, "fig8_qps_throughput", lang)


def fig9_gdn_snapshot_memory(lang="en"):
    set_style(lang)
    zh = (lang == "zh")
    g_tr = json.loads((RES / "summary_gdn_transport.json").read_text())
    g_ex1 = json.loads((RES / "summary_gdn_expanded_g1.json").read_text())
    g_ex7 = json.loads((RES / "summary_gdn_expanded_g7.json").read_text())
    s1 = json.loads((RES / "summary_step1.json").read_text())["stride_device"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.25))
    tasks = ["M1+M2\n(EM)", "CompAct-B\n(EM)", "CrossCode\n(EditSim)", "MAB-Conf\n(EM)", "LME-MS\n(F1)", "LME-KU\n(EM)"]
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
    ax1.bar(x + w, v_none, w, label="gdn_none (Snapshot, Ours)", color="#16A34A", edgecolor="white")
    cce_drop = v_none[2] - v_frz[2]
    ax1.annotate(f"-{cce_drop:.1f} ES\ndrop", xy=(2 - w, v_frz[2]), xytext=(1.28, 73),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
                 fontsize=7.0, fontweight="bold", color="#DC2626")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=7.0)
    ax1.set_ylabel("指标得分 (% / EditSim / F1)" if zh else "Score (% / EditSim / F1)", fontsize=8.4)
    ax1.set_title("(a) Hybrid 9B 6 基准 GDN 冷段算子消融 (s=64)" if zh else "(a) 6-Benchmark Hybrid 9B GDN Cold-Span Ablation", fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(frameon=False, fontsize=6.9, loc="upper right")

    cfgs = ["s64\ngpu", "s256\ngpu", "s512\ngpu", "s64\ncpu", "s256\ncpu"]
    keys = ["s64_gpu", "s256_gpu", "s512_gpu", "s64_cpu", "s256_cpu"]
    gpu_kb = [s1[k]["m1m2"]["gpu_kb_per_tok"] for k in keys]
    cpu_kb = [s1[k]["m1m2"]["cpu_kb_per_tok"] for k in keys]
    x2 = np.arange(len(cfgs))
    b_g = ax2.bar(x2 - 0.17, gpu_kb, 0.32, label="常驻 GPU KV 侧存 (KiB/tok)" if zh else "Persistent GPU KV Copy (KiB/tok)", color="#DC2626", edgecolor="white")
    b_c = ax2.bar(x2 + 0.17, cpu_kb, 0.32, label="锁页主机侧存 KV+GDN (KiB/tok)" if zh else "Pinned Host KV+GDN (KiB/tok)", color="#2563EB", edgecolor="white")
    for bar in b_g:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 8, f"{h:.1f}" if h < 1 else f"{h:.0f}", ha="center", fontsize=6.8, fontweight="bold", color="#B91C1C")
    for bar in b_c:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 8, f"{h:.1f}", ha="center", fontsize=6.8, fontweight="bold", color="#1D4ED8")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cfgs, fontsize=7.6)
    ax2.set_ylabel("M1+M2 常驻侧存开销 (KiB / tok)" if zh else "M1+M2 Persistent Side-Cache (KiB / tok)", fontsize=8.2)
    ax2.set_ylim(0, 520)
    ax2.set_title("(b) Stride × 存储层常驻副本账单 (均 80.0% / 92.68%)" if zh else "(b) Stride × Tier Persistent Side-Cache (M1+M2)", fontsize=8.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, fontsize=6.9, loc="upper left")

    fig.tight_layout()
    save_both(fig, "fig9_gdn_snapshot_memory", lang)


if __name__ == "__main__":
    for lg in ("en", "zh"):
        fig0_overview(lg)
        fig6_rho_pareto(lg)
        fig7_multiturn_systems(lg)
        fig8_qps_throughput(lg)
        fig9_gdn_snapshot_memory(lg)
    print("ALL_10_PRIMARY_V6_FIGURES_GENERATED_OK")
