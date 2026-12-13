#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate all 5 Chinese secondary/appendix ICML v6 vector PDF figures strictly from
committed JSON files (`results/provenance_master.json` + `results/*.json`). Zero hardcoded arrays.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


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


_ZH_FAM, _ZH_FTYPE = _resolve_zh_font()
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [_ZH_FAM, "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = _ZH_FTYPE
plt.rcParams["ps.fonttype"] = _ZH_FTYPE
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def _master() -> dict:
    p = RES / "provenance_master.json"
    assert p.exists(), "Run `python3 paper/build_provenance_and_verify.py` first!"
    return json.loads(p.read_text(encoding="utf-8"))


def fig1_scaling():
    j0 = json.loads((RES / "a100_complete/g4_dense8b_scr_rho/summary_g4_dense8b.json").read_text())
    j1 = json.loads((RES / "a100_complete/g5_hybrid9b_rho_qps/summary_g5_hybrid9b.json").read_text())
    j7 = json.loads((RES / "a800_final/summary_llama31.json").read_text())
    j8 = json.loads((RES / "a800_final/summary_qwen27b.json").read_text())
    j9 = json.loads((RES / "merged_three_systems_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.2))
    models = [
        "Qwen3-8B\n(全注意力36层)",
        "Llama-3.1-8B\n(全注意力32层)",
        "Qwen3.5-9B\n(混合32层)",
        "Qwen3.6-27B\n(48层, H=0)",
        "Qwen3.6-27B\n(48层, H=1536)",
    ]
    x = np.arange(len(models))
    w = 0.26
    spd_m1m2 = [
        j0["rho_curve"]["m1m2"]["0.15"]["ttft_speedup"],
        j7["tasks"]["m1m2"]["zpa_k"]["ttft_speedup"],
        j1["rho_curve"]["m1m2"]["0.15"]["ttft_speedup"],
        j8["tasks"]["m1m2"]["zpak_none_h0"]["ttft_speedup"],
        j8["tasks"]["m1m2"]["zpak_none_h1536"]["ttft_speedup"],
    ]
    spd_cb = [
        j0["rho_curve"]["cb_stale"]["0.15"]["ttft_speedup"],
        j7["tasks"]["cb_stale"]["zpa_k"]["ttft_speedup"],
        j1["rho_curve"]["cb_stale"]["0.15"]["ttft_speedup"],
        j8["tasks"]["cb_stale"]["zpak_none_h0"]["ttft_speedup"],
        j8["tasks"]["cb_stale"]["zpak_none_h1536"]["ttft_speedup"],
    ]
    spd_c8 = [
        j9["Dense_Qwen3-8B"]["Letta_Chained_8Turn"]["agentkv_zpak"]["ttft_speedup"],
        j7["letta_8turn"]["zpa_k"]["ttft_speedup"],
        j9["Hybrid_Qwen3.5-9B"]["Letta_Chained_8Turn"]["agentkv_zpak"]["ttft_speedup"],
        j8["letta_8turn"]["zpak_none_h0"]["ttft_speedup"],
        j8["letta_8turn"]["zpak_none_h1536"]["ttft_speedup"],
    ]
    b1 = ax1.bar(x - w, spd_m1m2, w, label="M1+M2 (ρ=15%)", color="#2563EB", edgecolor="white")
    ax1.bar(x, spd_cb, w, label="CompAct-Bench (ρ=15%)", color="#0D9488", edgecolor="white")
    ax1.bar(x + w, spd_c8, w, label="Letta 8轮链式", color="#16A34A", edgecolor="white")
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}×", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1D4ED8")
    ax1.axhline(1.0, color="#64748B", linestyle=":", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=6.9)
    ax1.set_ylabel("在线 Turn-1 TTFT 加速比 (×)", fontsize=8.5)
    ax1.set_title("(a) 跨家族双架构统一 ZPA-K 加速对比 (TP=1)", fontsize=8.9, fontweight="bold")
    ax1.set_ylim(0, 4.6)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper right")

    rhos = ["0.00", "0.05", "0.10", "0.15", "0.20", "0.25", "0.30"]
    for curve, lbl, col, mk in [
        (j0["rho_curve"]["m1m2"], "Qwen3-8B (全注意力)", "#2563EB", "o"),
        (j1["rho_curve"]["m1m2"], "Qwen3.5-9B (混合架构)", "#16A34A", "s"),
        (j7["rho_curve"]["cb_stale"], "Llama-3.1-8B (CB)", "#EA580C", "^"),
    ]:
        xs = [curve[r]["mean_realized_recomp_pct"] for r in rhos]
        ys = [curve[r]["em"] for r in rhos]
        ax2.plot(xs, ys, marker=mk, lw=2.0, color=col, label=lbl)
        ax2.scatter([curve["0.15"]["mean_realized_recomp_pct"]], [curve["0.15"]["em"]],
                    s=95, facecolors="none", edgecolors="#DC2626", linewidths=1.6, zorder=6)
    ax2.set_xlabel("实测后缀实际重算率 (%)", fontsize=8.5)
    ax2.set_ylabel("精确匹配准确率 EM (%)", fontsize=8.5)
    ax2.set_title("(b) 实际重算成本-准确率前沿（红圈为名义 ρ=15%）", fontsize=8.7, fontweight="bold")
    ax2.set_ylim(18, 96)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT / "fig1_scaling_zh.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_pdrc_zpa_pareto():
    m = _master()["table5_appendix_pareto"]
    d8 = m["Dense_Qwen3-8B"]
    h9 = m["Hybrid_Qwen3.5-9B"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.9, 3.45))

    spec8 = [
        ("Stock (100%)", "Stock (100%)", "#333333", "s", (6, -11)),
        ("SCR (0%)", "SCR (0%)", "#888888", "o", (-46, 6)),
        ("AgentKVShift", "AgentKVShift", "#E45756", "X", (6, -4)),
        ("PDRC (s=512)", "PDRC (s=512)", "#B279A2", "^", (6, -12)),
        ("Fast-PDRC (s=2048)", "Fast-PDRC", "#4C78A8", "D", (6, -14)),
        ("ZPA (K+V, β=0.35)", "ZPA (K+V)", "#72B7B2", "p", (-52, -12)),
        ("PDRC+ v2 (Learned)", "PDRC+ v2 (134K)", "#F58518", "P", (8, -10)),
        ("ZPA-K (k_batch, J0)", "AgentKV-ZPA-K\n(A100 统一配置)", "#1B8A2E", "*", (8, 4)),
    ]
    stk8_y = d8["Stock (100%)"]["macro3_em"]
    for key, label, col, mk, off in spec8:
        sx = d8[key]["geomean_speedup"]
        sy = d8[key]["macro3_em"]
        sz = 210 if mk == "*" else 78
        ax1.scatter([sx], [sy], c=col, marker=mk, s=sz, zorder=6 if mk == "*" else 5, edgecolors="white", linewidths=0.7)
        ax1.annotate(label, (sx, sy), xytext=off, textcoords="offset points", fontsize=6.9,
                     fontweight="bold" if mk == "*" else "normal", color=col)
    ax1.axhline(stk8_y, color="#333333", linestyle="--", alpha=0.35, lw=1)
    ax1.axvline(1.0, color="#E45756", linestyle=":", alpha=0.35, lw=1)
    ax1.set_xlabel("同机 A100 中位 TTFT 几何平均加速比 (×)", fontsize=8.4)
    ax1.set_ylabel("三任务宏平均精确匹配 EM (%)", fontsize=8.5)
    ax1.set_title("(a) Dense Qwen3-8B 演进精度-速度前沿 (A100)", fontsize=9.0, fontweight="bold")
    ax1.set_xlim(0.4, max(9.5, d8["SCR (0%)"]["geomean_speedup"] + 0.8))
    ax1.set_ylim(28, 65)
    ax1.grid(True, linestyle="--", alpha=0.3)

    spec9 = [
        ("Stock (100%)", "Stock (100%)", "#333333", "s", (6, 2)),
        ("SCR (0%)", "SCR (0%)", "#888888", "o", (-42, -12)),
        ("AgentKVShift", "AgentKVShift", "#E45756", "X", (6, -4)),
        ("PDRC (s=1024)", "PDRC (s=1024)", "#B279A2", "^", (6, -4)),
        ("ZPA (K+V, β=0.35)", "ZPA (K+V)", "#72B7B2", "p", (8, -11)),
        ("PDRC+ v2 (Learned)", "PDRC+ v2 (101K)", "#F58518", "P", (8, -2)),
        ("ZPA-K (s256/pinned/none, J1)", "AgentKV-ZPA-K\n(s256/pinned/none)", "#1B8A2E", "*", (8, 3)),
    ]
    stk9_y = h9["Stock (100%)"]["macro3_em"]
    for key, label, col, mk, off in spec9:
        sx = h9[key]["geomean_speedup"]
        sy = h9[key]["macro3_em"]
        sz = 210 if mk == "*" else 78
        ax2.scatter([sx], [sy], c=col, marker=mk, s=sz, zorder=6 if mk == "*" else 5, edgecolors="white", linewidths=0.7)
        ax2.annotate(label, (sx, sy), xytext=off, textcoords="offset points", fontsize=6.9,
                     fontweight="bold" if mk == "*" else "normal", color=col)
    ax2.axhline(stk9_y, color="#333333", linestyle="--", alpha=0.35, lw=1)
    ax2.axvline(1.0, color="#E45756", linestyle=":", alpha=0.35, lw=1)
    ax2.set_xlabel("同机 A100 中位 TTFT 几何平均加速比 (×)", fontsize=8.4)
    ax2.set_ylabel("三任务宏平均精确匹配 EM (%)", fontsize=8.5)
    ax2.set_title("(b) Hybrid Qwen3.5-9B 演进精度-速度前沿 (A100)", fontsize=9.0, fontweight="bold")
    ax2.set_xlim(0.4, max(5.8, h9["SCR (0%)"]["geomean_speedup"] + 0.6))
    ax2.set_ylim(40, 72)
    ax2.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_pdrc_zpa_pareto_zh.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_hybrid27b_smearing():
    j8 = json.loads((RES / "a800_final/summary_qwen27b.json").read_text())
    j12 = json.loads((RES / "summary_gdn_transport.json").read_text())
    s2_h = RES / "stage2_audit_a800/g6_hybrid9b/summary_stage2_a800.json"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.15))

    cfgs27 = ["SCR\n(0%)", "gdn_none\n(H=0)", "gdn_none\n(H=1536)", "meanfield\n(H=1536)", "Stock\n(100%)"]
    m1m2_27 = [
        j8["tasks"]["m1m2"]["live_scr"]["em"],
        j8["tasks"]["m1m2"]["zpak_none_h0"]["em"],
        j8["tasks"]["m1m2"]["zpak_none_h1536"]["em"],
        j8["tasks"]["m1m2"]["zpak_mf_h1536"]["em"],
        j8["tasks"]["m1m2"]["live_stock"]["em"],
    ]
    spd_27 = [
        j8["tasks"]["m1m2"]["live_scr"]["ttft_speedup"],
        j8["tasks"]["m1m2"]["zpak_none_h0"]["ttft_speedup"],
        j8["tasks"]["m1m2"]["zpak_none_h1536"]["ttft_speedup"],
        j8["tasks"]["m1m2"]["zpak_mf_h1536"]["ttft_speedup"],
        1.0,
    ]
    x = np.arange(len(cfgs27))
    b1 = ax1.bar(x - 0.17, m1m2_27, 0.32, color=["#94A3B8", "#16A34A", "#0D9488", "#3B82F6", "#334155"])
    for bar, v in zip(b1, m1m2_27):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", fontsize=6.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cfgs27, fontsize=7.0)
    ax1.set_ylabel("M1+M2 精确匹配准确率 (%)", fontsize=8.4)
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.plot(x + 0.17, spd_27, marker="D", lw=1.8, linestyle="--", color="#EA580C")
    ax1r.set_ylabel("Turn-1 TTFT 加速比 (×)", fontsize=8.3, color="#EA580C")
    ax1r.set_ylim(0, 12.5)
    ax1.set_title("(a) 48层 Qwen3.6-27B 视野与传输算子对比 (A800)", fontsize=8.7, fontweight="bold")

    use_s2 = s2_h.exists() and "unified_gdn_ablation_256_pinned_kbatch" in json.loads(s2_h.read_text())
    ops = ["frozen", "scalar", "meanfield", "none"]
    op_lbls = ["gdn_frozen\n(仅恢复Conv)", "gdn_scalar\n(门控衰减)", "gdn_meanfield\n(迹匹配差分)", "gdn_none\n(快照恢复)"]
    if use_s2:
        ug = json.loads(s2_h.read_text())["unified_gdn_ablation_256_pinned_kbatch"]
        use_s2 = all(k in ug for k in ops)
    if use_s2:
        em_m = [ug[k]["m1m2"]["em"] for k in ops]
        em_c = [ug[k]["cb_stale"]["em"] for k in ops]
        tt_m = [ug[k]["m1m2"]["med_ttft_ms"] for k in ops]
        sub_t = "(b) 统一 256/锁页内存 四种 GDN 算子对比 (9B)"
    else:
        em_m = [j12["m1m2"][f"gdn_{k}"]["em"] for k in ops]
        em_c = [j12["cb_stale"][f"gdn_{k}"]["em"] for k in ops]
        tt_m = [j12["m1m2"][f"gdn_{k}"]["med_ttft_ms"] for k in ops]
        sub_t = "(b) 四种 GDN 冷段状态传输算子精度与时延 (9B)"

    x2 = np.arange(len(ops))
    ax2.bar(x2 - 0.16, em_m, 0.30, color="#2563EB", label="M1+M2 EM (%)")
    ax2.bar(x2 + 0.16, em_c, 0.30, color="#16A34A", label="CompAct-Bench EM (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(op_lbls, fontsize=7.0)
    ax2.set_ylabel("精确匹配准确率 (%)", fontsize=8.4)
    ax2.set_ylim(50, 106)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    ax2.legend(frameon=False, fontsize=6.9, loc="lower left")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.plot(x2, tt_m, marker="o", lw=1.9, color="#DC2626")
    for xi, tv in zip(x2, tt_m):
        ax2r.text(xi, tv + 8, f"{tv:.0f}ms", ha="center", fontsize=6.8, color="#B91C1C", fontweight="bold")
    ax2r.set_ylabel("中位 Turn-1 TTFT (ms)", fontsize=8.3, color="#DC2626")
    ax2r.set_ylim(min(tt_m) * 0.75, max(tt_m) * 1.18)
    ax2.set_title(sub_t, fontsize=8.7, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "fig3_hybrid27b_smearing_zh.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_roofline_and_newbench():
    m = _master()
    rf = m["roofline_dense8b"]
    sig = m["public_3729_significance"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.2))

    lengths = ["4096", "8192", "12288", "16384"]
    lx = [4, 8, 12, 16]
    akvs = [rf[k]["agentkvshift_spd"] for k in lengths]
    p512 = [rf[k]["pdrc_b512p16_spd"] for k in lengths]
    p1024 = [rf[k]["pdrc_b1024p16_spd"] for k in lengths]
    ax1.plot(lx, akvs, marker="X", lw=2.0, linestyle="--", color="#E45756", label="AgentKVShift (15% 探针)")
    ax1.plot(lx, p512, marker="o", lw=2.2, color="#4C78A8", label="打包 PDRC (s=512, 3.1% 探针)")
    ax1.plot(lx, p1024, marker="*", markersize=9, lw=2.2, color="#54A24B", label="打包 PDRC (s=1024, 1.56% 探针)")
    for xv, yv in zip(lx, p1024):
        ax1.text(xv, yv + 0.08, f"{yv:.2f}×", ha="center", fontsize=7.3, color="#2E7D32", fontweight="bold")
    ax1.set_xticks(lx)
    ax1.set_xticklabels(["4K", "8K", "12K", "16K"])
    ax1.set_xlabel("上下文长度 L (tokens)", fontsize=8.5)
    ax1.set_ylabel("实测墙钟 TTFT 加速比 (×)", fontsize=8.5)
    ax1.set_ylim(1.0, 3.55)
    ax1.set_title("(a) 打包单遍探针屋顶线 (Dense Qwen3-8B)", fontsize=8.9, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper left")

    benches = [
        f"MAB 冲突\n({sig['mab_1200']['n']:,})",
        f"LME 全集\n({sig['lme_all_1029']['n']:,})",
        f"LME 多会话\n({sig['lme_ms_399']['n']:,})",
        f"CrossCode\n({sig['cce_1500']['n']:,})",
    ]
    x = np.arange(len(benches))
    w = 0.24
    scr = [sig["mab_1200"]["scr_em"], sig["lme_all_1029"]["scr_em"], sig["lme_ms_399"]["scr_em"], sig["cce_1500"]["scr_em"]]
    akv = [sig["mab_1200"]["agentkv_em"], sig["lme_all_1029"]["agentkv_em"], sig["lme_ms_399"]["agentkv_em"], sig["cce_1500"]["agentkv_em"]]
    stk = [sig["mab_1200"]["stock_em"], sig["lme_all_1029"]["stock_em"], sig["lme_ms_399"]["stock_em"], sig["cce_1500"]["stock_em"]]
    ax2.bar(x - w, scr, w, label="SCR (0% 修复)", color="#9E9E9E", edgecolor="white")
    ax2.bar(x, akv, w, label="AgentKV", color="#4C78A8", edgecolor="white")
    ax2.bar(x + w, stk, w, label="Stock (100%)", color="#333333", alpha=0.82, edgecolor="white")

    app_mab = sig["mab_1200"]["append_em"]
    ax2.annotate(
        f"Append: {app_mab:.1f}%",
        xy=(0.0, app_mab), xytext=(0.45, 45),
        arrowprops=dict(arrowstyle="->", color="#E45756", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#E45756", alpha=0.92),
        fontsize=6.8, color="#E45756", fontweight="bold",
    )
    ax2.text(0, stk[0] + 1.5, f"p={sig['mab_1200']['mc_perm_p_10k']:.4f}", ha="center", fontsize=6.8, color="#2E5B88", fontweight="bold")
    ax2.text(1, stk[1] + 1.5, f"p={sig['lme_all_1029']['mc_perm_p_10k']:.4f}", ha="center", fontsize=6.8, color="#2E5B88", fontweight="bold")
    ax2.text(2, stk[2] + 1.5, f"p={sig['lme_ms_399']['mc_perm_p_10k']:.4f}", ha="center", fontsize=6.8, color="#2E5B88", fontweight="bold")
    ax2.text(3, max(akv[3], stk[3]) + 1.8, f"+{akv[3]-scr[3]:.2f} pp", ha="center", fontsize=6.8, color="#2E7D32", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(benches, fontsize=7.1)
    ax2.set_ylabel("三模型合并精确匹配 EM (%)", fontsize=8.4)
    ax2.set_ylim(0, 66)
    ax2.set_title("(b) 3,729 题配对显著性 (1,200+1,029+1,500; MC 1万次)", fontsize=8.6, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "fig4_roofline_newbench_zh.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_zpa_ablation():
    ab = _master()["table3_ablations"]["zpa_component_ablation"]
    order = [
        ("zpa_k", "ZPA-K\n(纯去RoPE K)"),
        ("no_graph", "No-Graph\n(K+V, β=0)"),
        ("zpa_kv", "ZPA\n(K+V, β=.35)"),
        ("v_only", "V-Only\n(仅读V)"),
        ("no_unrope", "No-UnRoPE\n(保留RoPE)"),
        ("mean_only", "Mean-Only\n(仅均值)"),
        ("random_15", "Random\n(随机15%)"),
    ]
    labels = [lbl for _, lbl in order]
    rec8 = [ab["Qwen3-8B"][k]["all_hop_recall_pct"] for k, _ in order]
    rec9 = [ab["Qwen3.5-9B"][k]["all_hop_recall_pct"] for k, _ in order]
    far8 = [ab["Qwen3-8B"][k]["far_4k_recall_pct"] for k, _ in order]
    far9 = [ab["Qwen3.5-9B"][k]["far_4k_recall_pct"] for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    x = np.arange(len(labels))
    w = 0.36

    b1 = ax1.bar(x - w / 2, rec8, w, label="Dense Qwen3-8B (100% RoPE)", color="#4C78A8", edgecolor="white")
    b2 = ax1.bar(x + w / 2, rec9, w, label="Hybrid Qwen3.5-9B (25% RoPE)", color="#54A24B", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.7)
    ax1.set_ylabel("真实 Hop 块召回率 (%)", fontsize=8.4)
    ax1.set_ylim(0, 78)
    ax1.set_title("(a) M1 多跳真实块召回率统一审计消融", fontsize=8.9, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.3, loc="upper right")

    b3 = ax2.bar(x - w / 2, far8, w, label="Dense 8B 远端块 (b >= 15)", color="#F58518", edgecolor="white")
    b4 = ax2.bar(x + w / 2, far9, w, label="Hybrid 9B 远端块 (b >= 15)", color="#E45756", edgecolor="white")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.7)
    ax2.set_ylabel("远端块 (b >= 15, ≥4K tok) 召回率 (%)", fontsize=8.4)
    ax2.set_ylim(0, 74)
    ax2.set_title("(b) 远端跨 4K token 热点块定位机理消融", fontsize=8.8, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.3, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "fig5_zpa_ablation_zh.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_scaling()
    fig2_pdrc_zpa_pareto()
    fig3_hybrid27b_smearing()
    fig4_roofline_and_newbench()
    fig5_zpa_ablation()
    print("ALL_5_ZH_SECONDARY_V6_PDF_FIGURES_GENERATED_OK")
