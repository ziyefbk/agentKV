# SPDX-License-Identifier: Apache-2.0
"""Export all 4 AgentKV visual principle diagrams into /root/antigravity-projects/agentkv/paper/diagrams/
in standalone SVG, 300-DPI PNG, vector PDF, and standalone interactive HTML formats.
"""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

font_manager.fontManager.addfont("/root/.local/share/fonts/win/Deng.ttf")
_fp = font_manager.FontProperties(fname="/root/.local/share/fonts/win/Deng.ttf")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [_fp.get_name(), "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

OUT = Path("/root/antigravity-projects/agentkv/paper/diagrams")
OUT.mkdir(parents=True, exist_ok=True)

VAR_MAP = {
    "var(--background)": "#FFFFFF",
    "var(--content)": "#FFFFFF",
    "var(--card)": "#F8FAFC",
    "var(--secondary)": "#EFF6FF",
    "var(--card-border)": "#CBD5E1",
    "var(--border)": "#CBD5E1",
    "var(--foreground)": "#0F172A",
    "var(--muted-foreground)": "#475569",
    "var(--primary)": "#2563EB",
    "var(--primary-foreground)": "#FFFFFF",
    "var(--success)": "#16A34A",
    "var(--warning)": "#D97706",
    "var(--error)": "#DC2626",
    "var(--chart-1)": "#2563EB",
    "var(--chart-2)": "#EA580C",
    "var(--chart-3)": "#16A34A",
    "var(--chart-4)": "#7C3AED",
}

STANDALONE_STYLE = """
  <style>
    :root {
      --background: #ffffff;
      --content: #ffffff;
      --card: #f8fafc;
      --secondary: #eff6ff;
      --card-border: #cbd5e1;
      --border: #cbd5e1;
      --foreground: #0f172a;
      --muted-foreground: #475569;
      --primary: #2563eb;
      --primary-foreground: #ffffff;
      --success: #16a34a;
      --warning: #d97706;
      --error: #dc2626;
      --chart-1: #2563eb;
      --chart-2: #ea580c;
      --chart-3: #16a34a;
      --chart-4: #7c3aed;
    }
    body {
      font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", system-ui, sans-serif;
      background: #ffffff !important;
      color: #0f172a;
      max-width: 960px;
      margin: 24px auto !important;
      padding: 16px 20px !important;
    }
  </style>
"""


def export_html_and_svg():
    sources = [
        ("diagram1_hop_locator", Path("/root/.gemini/antigravity/brain/0e3194b0-015a-4d4d-a7cd-eb1872754b30/hop1_hop2_locator_diagram.html")),
        ("diagram2_full_kv_old_vs_new", Path("/root/.gemini/antigravity/brain/0e3194b0-015a-4d4d-a7cd-eb1872754b30/kv_old_vs_new_diagram.html")),
        ("diagram3_linear_gdn_relay", Path("/root/.gemini/antigravity/brain/0e3194b0-015a-4d4d-a7cd-eb1872754b30/linear_attn_relay_diagram.html")),
        ("diagram4_gdn_snapshot_restore", Path("/root/.gemini/antigravity/brain/8d23b689-2eb5-424c-a371-a814c20d7cb7/gdn_snapshot_diagram.html")),
    ]
    for name, src_path in sources:
        html = src_path.read_text(encoding="utf-8")
        html_standalone = html.replace("</head>", STANDALONE_STYLE + "\n</head>", 1)
        (OUT / f"{name}.html").write_text(html_standalone, encoding="utf-8")

        m = re.search(r"(<svg\b[^>]*>.*?</svg>)", html, flags=re.DOTALL)
        if m and "</g>" in m.group(1):
            svg_raw = m.group(1)
            for k, v in VAR_MAP.items():
                svg_raw = svg_raw.replace(k, v)
            if 'xmlns=' not in svg_raw:
                svg_raw = svg_raw.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
            vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg_raw)
            w, h = (vb.group(1), vb.group(2)) if vb else ("840", "380")
            bg_rect = f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>'
            if "</defs>" in svg_raw:
                svg_raw = svg_raw.replace("</defs>", "</defs>\n  " + bg_rect, 1)
            svg_raw = svg_raw.replace("<svg ", '<svg style="font-family: \'Noto Sans CJK SC\', \'Microsoft YaHei\', sans-serif;" ', 1)
            (OUT / f"{name}.svg").write_text(svg_raw, encoding="utf-8")


def box(ax, x, y, w, h, title, sub="", fc="#F8FAFC", ec="#CBD5E1", lw=1.6, tc="#0F172A", sc="#475569", ls="-", ts=9.5, ss=8.2, align="center"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
    ax.add_patch(p)
    tx = (x + w / 2) if align == "center" else (x + 0.14)
    if sub:
        ax.text(tx, y + h * 0.76, title, ha=align, va="center", fontsize=ts, fontweight="bold", color=tc)
        ax.text(tx, y + h * 0.34, sub, ha=align, va="center", fontsize=ss, color=sc, linespacing=1.35)
    else:
        ax.text(tx, y + h * 0.5, title, ha=align, va="center", fontsize=ts, fontweight="bold", color=tc)


def arrow(ax, x1, y1, x2, y2, color="#2563EB", lw=1.8, rad=0.0, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=6,head_width=3.5",
                        edgecolor=color, facecolor=color, linewidth=lw, linestyle=ls)
    ax.add_patch(a)


def save_all(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_diagram1_zpak_routing():
    """原理图 1：零探针 AgentKV-ZPA-K 去 RoPE 键空间跨编辑定位 1-hop 与 2-hop 热点块"""
    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    ax.text(0.15, 4.72, "原理图 1：零探针 AgentKV-ZPA-K 热点块定位（0 次探针前向 · 0 训练 · 0 超参 · 仅读 8 层键向量 K）",
            fontsize=11.5, fontweight="bold", color="#0F172A")

    ax.text(0.15, 4.32, "① 去 RoPE 逆旋转 + 逐 token 最大跨编辑键余弦亲和（针孔保真 max / top4 池化）",
            fontsize=9.8, fontweight="bold", color="#1E40AF")

    box(ax, 0.15, 2.90, 2.05, 0.82, "编辑区键向量 K", "K_old(E_old) 与 K_new(E_new)\n逆旋转 R(-pos) 消除相位衰减", fc="#DCFCE7", ec="#16A34A", lw=2.0, tc="#15803D", ss=8.0)
    box(ax, 2.50, 2.90, 1.45, 0.82, "后缀冷块 0..2", "无共享符号\nmax 余弦 = 0.21", fc="#F8FAFC", ec="#CBD5E1", ss=8.0)
    box(ax, 4.15, 2.90, 1.95, 0.82, "块 3（1-hop 直接依赖）", "含 calc_tax + def build_inv\n逐词 max 余弦 = 0.96!", fc="#FFEDD5", ec="#EA580C", lw=2.2, tc="#C2410C", ss=8.0)
    box(ax, 6.30, 2.90, 1.45, 0.82, "后缀冷块 4..18", "无关历史代码\nmax 余弦 = 0.19", fc="#F8FAFC", ec="#CBD5E1", ss=8.0)
    box(ax, 7.95, 2.90, 1.90, 0.82, "块 19（2-hop 调用方）", "Turn-0 深层 K 已聚合块 3\n隐式多跳亲和显著高于背景", fc="#FEF3C7", ec="#D97706", lw=2.0, tc="#B45309", ss=8.0)

    # Arch OVER the cold boxes cleanly (negative rad curves upward from left to right!)
    arrow(ax, 1.55, 3.74, 4.85, 3.74, color="#16A34A", lw=2.0, rad=-0.17)
    ax.text(3.22, 4.05, "跨编辑直接命中 calc_tax", fontsize=8.2, fontweight="bold", color="#15803D", ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    arrow(ax, 5.45, 3.74, 8.65, 3.74, color="#EA580C", lw=1.8, rad=-0.17, ls="--")
    ax.text(7.05, 4.05, "Turn-0 深层自注意力隐式传火", fontsize=8.2, fontweight="bold", color="#C2410C", ha="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    ax.text(0.15, 2.48, "② 逐序列跨块 Z-Score 等权标准化 → 全局 Top-15% 筛选 + 短缝合并（gap_merge = 256）",
            fontsize=9.8, fontweight="bold", color="#1E40AF")

    box(ax, 0.15, 0.28, 9.70, 2.04, "", "", fc="#F8FAFC", ec="#CBD5E1", lw=1.2)
    ax.text(0.38, 2.08, "真实基准实测定位精度（15% 预算）：M1 Hit≥1 = 100.0%（40/40 全中） | 精确块召回 61.6%(8B) / 71.6%(9B) | 2-hop caller 命中 60%–65%",
            fontsize=8.6, fontweight="bold", color="#0F172A")

    ax.plot([0.45, 9.55], [1.34, 1.34], linestyle="--", color="#EA580C", linewidth=1.6)
    ax.text(8.62, 1.43, "Top-15% 重算阈值线", fontsize=8.5, fontweight="bold", color="#EA580C")
    ax.plot([0.45, 9.55], [0.80, 0.80], linestyle="-", color="#94A3B8", linewidth=1.1)

    bars = [
        (1.05, 0.13, "块 0..2\n(-0.4)", "#CBD5E1", "#475569"),
        (2.65, 1.06, "块 3 (1-hop)\nZ = +3.8 (重算!)", "#EA580C", "#C2410C"),
        (4.35, 0.15, "块 4..18\n(-0.3)", "#CBD5E1", "#475569"),
        (6.05, 0.82, "块 19 (2-hop)\nZ = +1.7 (重算!)", "#F97316", "#C2410C"),
        (7.85, 0.11, "块 20..47 (85% 冷块)\n跳过重算!", "#CBD5E1", "#475569"),
    ]
    for bx, bh, lbl, bc, lc in bars:
        rect = FancyBboxPatch((bx - 0.55, 0.80), 1.10, bh, boxstyle="round,pad=0.01,rounding_size=0.02",
                              facecolor=bc, edgecolor="none")
        ax.add_patch(rect)
        ax.text(bx, 0.52, lbl, ha="center", va="center", fontsize=8.2, fontweight="bold", color=lc)

    save_all(fig, "fig_p1_zpak_routing")


def draw_diagram2_full_kv():
    """原理图 2：Full-Attention 层旧 KV vs 新 KV 与冷热段填空修复"""
    fig, ax = plt.subplots(figsize=(11.2, 4.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    ax.text(0.15, 4.22, "原理图 2：Full-Attention 层「旧 KV vs. 新 KV」定义与冷热段填空拼装流程",
            fontsize=11.5, fontweight="bold", color="#0F172A")

    ax.text(0.15, 3.80, "① Turn 0 备份在侧存的「旧 KV」= (K_old, V_old)（整条旧序列 P + E_old + S）",
            fontsize=9.5, fontweight="bold", color="#1D4ED8")
    box(ax, 0.15, 3.05, 1.15, 0.62, "前缀 P", "不变", fc="#F8FAFC", ec="#94A3B8")
    box(ax, 1.38, 3.05, 1.65, 0.62, "旧编辑区 E_old", "旧 KV", fc="#DBEAFE", ec="#2563EB", lw=1.8, tc="#1D4ED8")
    box(ax, 3.11, 3.05, 6.70, 0.62, "旧后缀 S 的全部 KV（块 0 .. 块 47，位置起点 s_old）", "含冷块与潜伏依赖块的旧 (K_old, V_old)", fc="#EFF6FF", ec="#3B82F6", lw=1.6)

    ax.text(0.15, 2.68, "② Turn 1 路由瞬间：刚预填充完 E_new（此时后缀 S 尚未算任何 1 个 token！）",
            fontsize=9.5, fontweight="bold", color="#15803D")
    box(ax, 0.15, 1.92, 1.15, 0.62, "前缀 P", "直接复用", fc="#F8FAFC", ec="#94A3B8")
    box(ax, 1.38, 1.92, 1.90, 0.62, "新编辑区 E_new", "刚算好的新 K_new!", fc="#DCFCE7", ec="#16A34A", lw=2.2, tc="#15803D")
    box(ax, 3.38, 1.92, 6.43, 0.62, "ZPA-K 立即用①的 K_old(E_old, S) 与②的 K_new(E_new) 选出 Top-15% 热点块",
        "耗时仅 58–74 ms · 0 次探针前向 · 长度位移 Δ = |E_new| - |E_old|", fc="#F8FAFC", ec="#94A3B8", ls="--")

    ax.text(0.15, 1.54, "③ Turn 1 最终拼装完喂给 Query Q 的完整 KV 池（85% 冷段拷贝旋转 + 15% 热段真算）",
            fontsize=9.5, fontweight="bold", color="#C2410C")
    box(ax, 0.15, 0.68, 0.95, 0.72, "前缀 P", "原样复用", fc="#F8FAFC", ec="#94A3B8")
    box(ax, 1.16, 0.68, 1.25, 0.72, "E_new", "真算新 KV", fc="#DCFCE7", ec="#16A34A", lw=1.8, tc="#15803D")
    box(ax, 2.47, 0.68, 1.40, 0.72, "冷段 0..2", "拷 V_old\n旋 R(Δ)K_old", fc="#DBEAFE", ec="#2563EB")
    box(ax, 3.93, 0.68, 1.32, 0.72, "热段 块3", "FlashInfer\n真算新 KV!", fc="#FFEDD5", ec="#EA580C", lw=2.2, tc="#C2410C")
    box(ax, 5.31, 0.68, 1.45, 0.72, "冷段 4..18", "拷 V_old\n旋 R(Δ)K_old", fc="#DBEAFE", ec="#2563EB")
    box(ax, 6.82, 0.68, 1.32, 0.72, "热段 块19", "FlashInfer\n真算新 KV!", fc="#FFEDD5", ec="#EA580C", lw=2.2, tc="#C2410C")
    box(ax, 8.20, 0.68, 0.92, 0.72, "冷 20+", "旧KV+旋", fc="#DBEAFE", ec="#2563EB")
    box(ax, 9.18, 0.68, 0.65, 0.72, "Q", "解码", fc="#DCFCE7", ec="#16A34A", lw=1.8, tc="#15803D")

    ax.text(0.15, 0.25, "注：蓝色 = 冷段（零 MLP 算力，仅显存拷 V + 对 K 施加位移 Δ 的 RoPE 相位旋转）；橙/绿色 = 仅占 15% 的连续 FlashInfer 真算段。",
            fontsize=8.5, color="#475569")

    save_all(fig, "fig_p2_full_attn_kv_reuse")


def draw_diagram3_linear_relay():
    """原理图 3：Hybrid Linear-Attention (GDN) 冷热交替接力与极简对称快照恢复 (gdn_none)"""
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    ax.text(0.15, 4.70, "原理图 3：Hybrid Linear-Attention（GDN）零额外核检查点捕获与冷段跳过接力（极简 gdn_none）",
            fontsize=11.3, fontweight="bold", color="#0F172A")

    ax.text(0.15, 4.30, "① Turn 0 块内零核异步捕获：直接切片 SGLang 原生 Triton 算子每 64/256 tok 已物化的中间态（首轮开销仅 +3.7%–9.3%）",
            fontsize=9.3, fontweight="bold", color="#1D4ED8")
    box(ax, 0.15, 3.60, 9.70, 0.54, "Turn 0 旧序列：   P    |    E_old    |   冷段 0..2   |   块 3   |   冷段 4..18   |   块 19   |   冷段 20..47",
        "", fc="#F8FAFC", ec="#94A3B8", ts=9.2)
    ckpts = [(3.66, "快照 $v_1$\n(冷段1出口)"), (4.96, "快照 $u_2$"), (6.58, "快照 $v_2$\n(冷段2出口)"), (7.88, "快照 $u_3$"), (9.18, "快照 $v_3$\n(末尾出口)")]
    for cx, clbl in ckpts:
        ax.plot([cx, cx], [3.60, 4.14], color="#2563EB", lw=1.8)
        ax.scatter([cx], [3.60], color="#2563EB", s=36, zorder=5)
        ax.text(cx, 3.31, clbl, ha="center", va="center", fontsize=7.9, fontweight="bold", color="#1D4ED8")

    # Place Row 2 header neatly on top-left and route vertical drop arrows BELOW y=2.66 cleanly!
    ax.text(0.15, 2.86, "② Turn 1 接力：热段真跑原生 Triton 推进黑板  |  85% 冷段跳过，出口一键拷回 (S_v^old, Conv_v^old)！",
            fontsize=9.3, fontweight="bold", color="#15803D")

    box(ax, 0.15, 1.46, 0.90, 0.82, "P", "复用", fc="#F8FAFC", ec="#94A3B8")
    box(ax, 1.12, 1.46, 1.15, 0.82, "E_new", "Triton 真算", fc="#DCFCE7", ec="#16A34A", lw=1.8, tc="#15803D")
    box(ax, 2.34, 1.46, 1.25, 0.82, "跳过冷段 0..2", "0 次前向!\n出口拷回快照 $v_1$", fc="#EFF6FF", ec="#2563EB", ls="--", tc="#1D4ED8")
    box(ax, 3.66, 1.46, 1.30, 0.82, "热段 块3", "从快照 $v_1$ 起跑\nTriton 真算!", fc="#FFEDD5", ec="#EA580C", lw=2.2, tc="#C2410C")
    box(ax, 5.03, 1.46, 1.48, 0.82, "跳过冷段 4..18", "0 次前向!\n出口拷回快照 $v_2$", fc="#EFF6FF", ec="#2563EB", ls="--", tc="#1D4ED8")
    box(ax, 6.58, 1.46, 1.30, 0.82, "热段 块19", "从快照 $v_2$ 起跑\nTriton 真算!", fc="#FFEDD5", ec="#EA580C", lw=2.2, tc="#C2410C")
    box(ax, 7.95, 1.46, 1.18, 0.82, "跳过 20..47", "出口拷回快照 $v_3$", fc="#EFF6FF", ec="#2563EB", ls="--", tc="#1D4ED8")
    box(ax, 9.19, 1.46, 0.66, 0.82, "Q", "解码", fc="#DCFCE7", ec="#16A34A", lw=1.8, tc="#15803D")

    # Clean short drop pills between y=2.66 and y=2.30 (zero crossing of Row-2 title!)
    for tx, lbl in [(3.66, "装入快照 $v_1$"), (6.58, "装入快照 $v_2$"), (9.19, "装入快照 $v_3$")]:
        ax.text(tx, 2.60, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1D4ED8",
                bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec="#2563EB", lw=1.1))
        arrow(ax, tx, 2.47, tx, 2.30, color="#2563EB", lw=1.8)

    box(ax, 0.15, 0.22, 9.70, 1.02,
        "为什么冷段无需复杂差分传输（6 大基准 492 题 6/6 打平或反超 meanfield）？",
        "① 短间距（<256 tok）已并入热段真算；② 长冷段上入口差 ΔS_u 按 ρ^(v-u)→0 自然衰减殆尽，且不注入 ΔS_u 避免了与冷段旧 KV 的跨层失配；\n③ 对 48 层超深模型（Qwen3.8-27B，339 个超慢衰减头），仅把热段右边界顺延 end += H_decay（1536–3072 tok），即达 40/40 零差异追平 Stock！",
        fc="#F8FAFC", ec="#CBD5E1", ts=9.1, ss=7.9)

    save_all(fig, "fig_p3_linear_gdn_relay")


def draw_diagram4_gdn_snapshot_math():
    """原理图 4：S_v^old 与 Conv_v^old 在 GDN 公式中的精确位置及 gdn_none vs gdn_frozen 对比"""
    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(0.15, 4.88, "原理图 4：(S_v^old, Conv_v^old) 的物理含义、在 GDN 公式中的填空位置及反例验证",
            fontsize=11.4, fontweight="bold", color="#0F172A")

    # Left top: Conv_v^old
    box(ax, 0.15, 3.16, 4.60, 1.48,
        "快照 ①：Conv_v^old（局部 3 词卷积尾巴）",
        "• 内容：冷段末尾 3 词特征 [z_{v-2}^old, z_{v-1}^old, z_v^old]（形状 [D_qkv, 3]）\n"
        "• 填入第 1 行 4-词 Conv1d 公式左边界（冷段词未改，比特级精确 atol=0）：\n"
        "  [q_{v+1}, k_{v+1}, v_{v+1}] = SiLU( w_0 z_{v+1}^new + Σ_{i=1..3} w_i z_{v+1-i}^old )",
        fc="#FEF3C7", ec="#D97706", lw=2.0, tc="#B45309", ss=7.8, align="left")

    # Left bottom: S_v^old
    box(ax, 0.15, 1.46, 4.60, 1.48,
        "快照 ②：S_v^old（长期循环记忆黑板矩阵）",
        "• 内容：Turn 0 读到冷段末尾词 v 时的记忆矩阵（形状 [头数 H, 128, 128]）\n"
        "• 填入第 2 行矩阵递推初值空位（完整装着整段冷段几千词的近期记忆）：\n"
        "  S_{v+1}^new = α_{v+1} · S_v^old · (I - β k k^T) + β v k^T   (k, v, β 均取自词 v+1)",
        fc="#DCFCE7", ec="#16A34A", lw=2.0, tc="#15803D", ss=7.8, align="left")

    # Right top: Seamless handoff
    box(ax, 5.18, 3.16, 4.67, 1.48,
        "第 v+1 个词（热段起点 / 末尾 Query）无缝恢复真算",
        "拿到 (Conv_v^old, S_v^old) 这组完整马尔可夫边界初值后：\n"
        "1. 先由 Conv_v^old + z_{v+1}^new 算出精确的 (q_{v+1}, k_{v+1}, v_{v+1})；\n"
        "2. 再在 S_v^old 基础上更新 S_{v+1}^new 并输出 o_{v+1} = S_{v+1}^new q_{v+1}。",
        fc="#EFF6FF", ec="#2563EB", lw=2.0, tc="#1D4ED8", ss=7.9, align="left")

    arrow(ax, 4.77, 3.90, 5.16, 3.90, color="#D97706", lw=2.0)
    arrow(ax, 4.77, 2.25, 5.16, 3.55, color="#16A34A", lw=2.0, rad=-0.10)

    # Right bottom: Empirical proof gdn_none vs gdn_frozen
    box(ax, 5.18, 1.46, 4.67, 1.48,
        "实验铁证：为什么 S_v^old 必不可少？（CrossCodeEval 100 题）",
        "• gdn_frozen（只拷 Conv_v^old，不拷 S_v^old）：丢失末尾冷段当前文件的\n"
        "  全部 GDN 局部变量与语法记忆 → 代码编辑相似度暴跌至 51.43 ES (-6.59)！\n"
        "• ★ gdn_none（双快照齐拷，0 差分公式）：58.02 ES（= Stock 58.08）！",
        fc="#FFF1F2", ec="#E11D48", lw=1.8, tc="#BE123C", ss=7.8, align="left")

    # Bottom unified symmetry summary bar
    box(ax, 0.15, 0.22, 9.70, 1.02,
        "终极对称极简法则：Full-Attention 与 Linear-Attention 冷段修复的完全统一",
        "• 热段（15%）：双架构统一走 SGLang 原生前向真算（FlashInfer + Triton GDN；48 层超深模型热段末尾延展 end += H_decay）。\n"
        "• 冷段（85%）：双架构统一直接复用 Turn-0 快照 —— Full 层拷旧 (K_old, V_old) 并旋位置 Δ；Linear 层直接拷冷段出口快照 (S_v^old, Conv_v^old)！",
        fc="#F8FAFC", ec="#16A34A", lw=1.8, tc="#15803D", ss=8.1)

    save_all(fig, "fig_p4_gdn_snapshot_math")


if __name__ == "__main__":
    export_html_and_svg()
    draw_diagram1_zpak_routing()
    draw_diagram2_full_kv()
    draw_diagram3_linear_relay()
    draw_diagram4_gdn_snapshot_math()
    print("ALL_PRINCIPLE_DIAGRAMS_EXPORTED_V2")
