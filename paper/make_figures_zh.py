# SPDX-License-Identifier: Apache-2.0
"""Generate 5 crisp publication-grade Chinese vector PDF figures for main_zh.tex (v4)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

font_manager.fontManager.addfont("/root/.local/share/fonts/win/Deng.ttf")
_fp = font_manager.FontProperties(fname="/root/.local/share/fonts/win/Deng.ttf")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [_fp.get_name(), "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

OUT = Path("/root/antigravity-projects/agentkv/paper/figures")
OUT.mkdir(parents=True, exist_ok=True)


def fig1_scaling():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2))
    models = ["Qwen3-8B\n(Dense, TP1)", "Qwen3-14B\n(Dense, TP2)", "Qwen3-32B\n(Dense, TP4)",
              "Qwen3.5-9B\n(Hybrid, TP1)", "Qwen3.8-27B\n(Hybrid H=1536)"]
    x = np.arange(len(models))
    w = 0.34
    s16 = [4.45, 8.01, 10.74, 4.04, 4.80]
    s32 = [7.25, 12.04, 17.28, 6.75, 7.19]
    b1 = ax1.bar(x - w / 2, s16, w, label="16K 上下文 (C8)", color="#4C78A8", edgecolor="white")
    b2 = ax1.bar(x + w / 2, s32, w, label="32K 上下文 (C1)", color="#F58518", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=7.5)
    ax1.set_ylabel("首字延迟 TTFT 加速比 (×)", fontsize=9)
    ax1.set_title("(a) 5 模型双架构 16K/32K 在线 SGLang 加速缩放", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 20.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8, loc="upper left")

    ovh = [5.1, 7.6, 3.7, 9.3, 8.1]
    colors = ["#4C78A8", "#4C78A8", "#2E5B88", "#54A24B", "#54A24B"]
    b3 = ax2.bar(x, ovh, 0.52, color=colors, edgecolor="white")
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"+{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.axhline(10.0, color="#E45756", linestyle=":", linewidth=1.2, label="10% 工程开销红线")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=7.5)
    ax2.set_ylabel("首轮捕获额外延迟 (%)", fontsize=9)
    ax2.set_title("(b) 零额外内核块内异步捕获首轮开销", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 13.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "fig1_scaling_zh.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_pdrc_zpa_pareto():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.5))

    # (a) Dense Qwen3-8B Live SGLang 0.5.17 (3-task macro EM vs geo-mean TTFT speedup)
    # ZPA-K: (80.00+73.17+22.56)/3 = 58.58%, geo-spd=(3.73*3.60*1.90)^(1/3) = 2.94
    pts8 = [
        ("Stock (100%)", 1.00, 57.53, "#333333", "s", (6, -11)),
        ("SCR (0%)", 8.61, 35.21, "#888888", "o", (-46, 6)),
        ("AgentKVShift", 0.87, 33.65, "#E45756", "X", (6, -4)),
        ("PDRC (s=512)", 0.76, 53.43, "#B279A2", "^", (6, -12)),
        ("Fast-PDRC", 1.34, 56.28, "#4C78A8", "D", (6, -14)),
        ("ZPA (K+V)", 2.85, 58.26, "#72B7B2", "p", (10, -10)),
        ("PDRC+ v2 (134K)", 3.02, 54.86, "#F58518", "P", (10, -10)),
        ("★ AgentKV-ZPA-K\n(0探针/免训练/零超参)", 2.94, 58.58, "#1B8A2E", "*", (10, 4)),
    ]
    for name, sx, sy, c, mk, off in pts8:
        sz = 220 if mk == "*" else 80
        ax1.scatter([sx], [sy], c=c, marker=mk, s=sz, zorder=6 if mk == "*" else 5, edgecolors="white", linewidths=0.7)
        ax1.annotate(name, (sx, sy), xytext=off, textcoords="offset points", fontsize=7.0,
                     fontweight="bold" if "ZPA-K" in name else "normal", color=c)
    ax1.axhline(57.53, color="#333333", linestyle="--", alpha=0.35, linewidth=1)
    ax1.axvline(1.0, color="#E45756", linestyle=":", alpha=0.35, linewidth=1)
    ax1.set_xlabel("真实 SGLang 中位 TTFT 几何平均加速比 (×)", fontsize=8.5)
    ax1.set_ylabel("三任务宏平均精确匹配 EM (%)", fontsize=8.5)
    ax1.set_title("(a) Dense Qwen3-8B 真实 SGLang 精度-速度前沿", fontsize=9.2, fontweight="bold")
    ax1.set_xlim(0.4, 9.5)
    ax1.set_ylim(28, 65)
    ax1.grid(True, linestyle="--", alpha=0.3)

    # (b) Hybrid Qwen3.5-9B Live SGLang 0.5.17
    # ZPA-K: (80.00+92.68+24.06)/3 = 65.58%, geo-spd=(1.89*1.94*1.28)^(1/3) = 1.67
    pts9 = [
        ("Stock (100%)", 1.00, 66.77, "#333333", "s", (6, 2)),
        ("SCR (0%)", 5.03, 50.20, "#888888", "o", (-36, 7)),
        ("AgentKVShift", 0.78, 43.76, "#E45756", "X", (6, -4)),
        ("PDRC (s=1024)", 0.82, 59.00, "#B279A2", "^", (6, -4)),
        ("ZPA (K+V)", 1.74, 61.33, "#72B7B2", "p", (10, -10)),
        ("PDRC+ v2 (101K)", 1.74, 63.08, "#F58518", "P", (10, -2)),
        ("★ AgentKV-ZPA-K\n(0探针/免训练/零超参)", 1.67, 65.58, "#1B8A2E", "*", (10, 4)),
    ]
    for name, sx, sy, c, mk, off in pts9:
        sz = 220 if mk == "*" else 80
        ax2.scatter([sx], [sy], c=c, marker=mk, s=sz, zorder=6 if mk == "*" else 5, edgecolors="white", linewidths=0.7)
        ax2.annotate(name, (sx, sy), xytext=off, textcoords="offset points", fontsize=7.0,
                     fontweight="bold" if "ZPA-K" in name else "normal", color=c)
    ax2.axhline(66.77, color="#333333", linestyle="--", alpha=0.35, linewidth=1)
    ax2.axvline(1.0, color="#E45756", linestyle=":", alpha=0.35, linewidth=1)
    ax2.set_xlabel("真实 SGLang 中位 TTFT 几何平均加速比 (×)", fontsize=8.5)
    ax2.set_ylabel("三任务宏平均精确匹配 EM (%)", fontsize=8.5)
    ax2.set_title("(b) Hybrid Qwen3.5-9B 真实 SGLang 精度-速度前沿", fontsize=9.2, fontweight="bold")
    ax2.set_xlim(0.4, 5.8)
    ax2.set_ylim(40, 72)
    ax2.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_pdrc_zpa_pareto_zh.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_hybrid27b_smearing():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.1))
    hs = [0, 768, 1536, 2304, 3072]
    acc = [82.5, 82.5, 90.0, 90.0, 92.5]
    spd = [6.05, 4.70, 3.90, 3.12, 2.73]

    l1 = ax1.plot(hs, acc, marker="o", linewidth=2.2, color="#4C78A8", label="40题准确率 (%)")
    ax1.axhline(92.5, color="#333333", linestyle="--", alpha=0.45, linewidth=1, label="Stock 基线 (92.5%)")
    ax1.axvline(1185, color="#E45756", linestyle=":", linewidth=1.4, label=r"$p_{75}(\tau_{95})=1185$ tok")
    ax1.set_xlabel("修复后视野 $H_{\\mathrm{decay}}$ (tokens)", fontsize=8.5)
    ax1.set_ylabel("40 题 M1+M2 准确率 (%)", fontsize=8.5, color="#4C78A8")
    ax1.set_ylim(78, 96)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    l2 = ax1r.plot(hs, spd, marker="s", linestyle="--", linewidth=1.8, color="#F58518", label="40题 TTFT 加速比 (×)")
    ax1r.set_ylabel("TTFT 加速比 (×)", fontsize=8.5, color="#F58518")
    ax1r.set_ylim(1.5, 7.2)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, frameon=False, fontsize=7.2, loc="lower left")
    ax1.set_title("(a) 48 层 27B 视野扫描与 $\\tau_{95}$ 物理边界", fontsize=9.2, fontweight="bold")

    ops = ["Scalar\n(标量衰减)", "Mean-Field\n(零显存迹匹配)", "Block-WY\n(精确Householder)"]
    x = np.arange(3)
    err = [51.19, 16.14, 0.264]
    acc_op = [87.5, 90.0, 85.0]
    b1 = ax2.bar(x - 0.18, acc_op, 0.34, color=["#72B7B2", "#54A24B", "#E45756"], label="端到端 40 题准确率 (%)")
    for bar, v in zip(b1, acc_op):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(ops, fontsize=7.8)
    ax2.set_ylabel("端到端准确率 (%)", fontsize=8.5)
    ax2.set_ylim(75, 96)
    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    b2 = ax2r.bar(x + 0.18, err, 0.34, color="#B279A2", alpha=0.55, label="单层 1024-tok 算子误差 (%)")
    for bar, v in zip(b2, err):
        ax2r.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.2, color="#6A3D9A")
    ax2r.set_ylabel("单层 GDN 算子误差 (%)", fontsize=8.5, color="#6A3D9A")
    ax2r.set_ylim(0, 62)
    ax2.set_title("(b) 线性传输悖论（固定 $H=1536$）", fontsize=9.2, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_hybrid27b_smearing_zh.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_roofline_and_newbench():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2))

    L = [4, 8, 12, 16]
    akvs = [1.85, 2.31, 2.34, 2.27]
    pdrc512 = [1.53, 2.26, 2.43, 2.85]
    pdrc1024 = [1.28, 2.46, 2.57, 3.10]
    ax1.plot(L, akvs, marker="X", linewidth=2.0, linestyle="--", color="#E45756", label="AgentKVShift (15% 探针)")
    ax1.plot(L, pdrc512, marker="o", linewidth=2.2, color="#4C78A8", label="AgentKV-PDRC 打包 (3.1% 探针)")
    ax1.plot(L, pdrc1024, marker="*", markersize=9, linewidth=2.2, color="#54A24B", label="AgentKV-PDRC 打包 (1.56% 探针)")
    for xv, yv in zip(L, pdrc1024):
        ax1.text(xv, yv + 0.08, f"{yv:.2f}×", ha="center", fontsize=7.5, color="#2E7D32", fontweight="bold")
    ax1.set_xticks(L)
    ax1.set_xticklabels(["4K", "8K", "12K", "16K"])
    ax1.set_xlabel("上下文长度 $L$", fontsize=8.5)
    ax1.set_ylabel("精确 CUDA 墙钟 TTFT 加速比 (×)", fontsize=8.5)
    ax1.set_ylim(1.0, 3.55)
    ax1.set_title("(a) 打包单遍探测屋顶线（16K 反超 AKVS 27%）", fontsize=9.0, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper left")

    benches = ["MemoryAgentBench\nConflict (1,200)", "LongMemEval\n多会话 (399)", "CrossCodeEval\n跨文件代码 (1,500)"]
    x = np.arange(3)
    w = 0.22
    scr = [52.83, 22.06, 9.67]
    akv = [54.08, 24.56, 9.93]
    stk = [56.75, 33.33, 9.80]
    ax2.bar(x - w, scr, w, label="SCR (0% 修复)", color="#9E9E9E", edgecolor="white")
    ax2.bar(x, akv, w, label="AgentKV", color="#4C78A8", edgecolor="white")
    ax2.bar(x + w, stk, w, label="Stock (100% 重算)", color="#333333", alpha=0.82, edgecolor="white")
    ax2.annotate("Append-Only\n仅 27.3% (-26.8 pp!)", xy=(0.0, 27.3), xytext=(0.45, 42),
                 arrowprops=dict(arrowstyle="->", color="#E45756", lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#E45756", alpha=0.92),
                 fontsize=7.0, color="#E45756", fontweight="bold")
    ax2.text(0, 58.2, "p=0.0001", ha="center", fontsize=7.3, color="#2E5B88", fontweight="bold")
    ax2.text(1, 35.0, "p=0.0060", ha="center", fontsize=7.3, color="#2E5B88", fontweight="bold")
    ax2.text(2, 12.2, "超越Stock", ha="center", fontsize=7.3, color="#2E7D32", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(benches, fontsize=7.5)
    ax2.set_ylabel("三模型合并精确匹配 EM (%)", fontsize=8.5)
    ax2.set_ylim(0, 66)
    ax2.set_title("(b) 3,729 题新公开基准三模型合并显著性验证", fontsize=9.0, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "fig4_roofline_newbench_zh.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_zpa_ablation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    labels = ["ZPA-K\n(纯去RoPE K)", "ZPA\n(K+V, β=.35)", "No-Graph\n(K+V, β=0)", "V-Only\n(丢弃K)", "No-UnRoPE\n(留RoPE)", "Mean-Only\n(去max/top4)", "Random\n(随机15%)"]
    x = np.arange(len(labels))
    w = 0.36

    # (a) M1 GT Hop-Block Recall (%)
    rec8 = [61.6, 46.0, 50.5, 44.5, 31.6, 22.9, 22.0]
    rec9 = [71.6, 53.2, 55.8, 43.0, 50.7, 27.8, 14.4]
    b1 = ax1.bar(x - w / 2, rec8, w, label="Dense Qwen3-8B (100% RoPE)", color="#4C78A8", edgecolor="white")
    b2 = ax1.bar(x + w / 2, rec9, w, label="Hybrid Qwen3.5-9B (25% RoPE)", color="#54A24B", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.8)
    ax1.set_ylabel("真实 Hop 块精确召回率 (%)", fontsize=8.5)
    ax1.set_ylim(0, 84)
    ax1.set_title("(a) M1 代码多跳真实 Ground-Truth 块召回消融", fontsize=9.0, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.4, loc="upper right")

    # (b) Distant M1 Far(>=15, >=4K tok) Recall & Hybrid 9B M1 EM
    far8 = [61.5, 42.1, 46.5, 42.7, 20.0, 20.7, 23.0]
    far9 = [66.1, 46.3, 49.7, 38.6, 43.4, 12.2, 11.2]
    b3 = ax2.bar(x - w / 2, far8, w, label="Dense 8B 远端块(≥4K)召回", color="#F58518", edgecolor="white")
    b4 = ax2.bar(x + w / 2, far9, w, label="Hybrid 9B 远端块(≥4K)召回", color="#E45756", edgecolor="white")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.8)
    ax2.set_ylabel("远端块 (block ≥ 15) 召回率 (%)", fontsize=8.5)
    ax2.set_ylim(0, 78)
    ax2.set_title("(b) 远端跨万字 Hop 块定位消融（揭示 UnRoPE 与 max 池化机理）", fontsize=8.8, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.4, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "fig5_zpa_ablation_zh.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_scaling()
    fig2_pdrc_zpa_pareto()
    fig3_hybrid27b_smearing()
    fig4_roofline_and_newbench()
    fig5_zpa_ablation()
    print("ALL_5_ZH_PDF_FIGURES_GENERATED")
