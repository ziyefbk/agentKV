#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate crisp, zero-dependency ICML publication vector figures (SVG) from verified raw metrics."""
from pathlib import Path
import math

OUT_DIRS = [
    Path("/root/antigravity-projects/agentkv/paper/figures"),
    Path("/root/.gemini/antigravity/brain/0e3194b0-015a-4d4d-a7cd-eb1872754b30"),
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)


def save_svg(name, content):
    for d in OUT_DIRS:
        (d / name).write_text(content, encoding="utf-8")


STYLE = """
<style>
  text { font-family: 'DejaVu Sans', 'Helvetica Neue', Arial, sans-serif; fill: #1f2937; }
  .title { font-size: 15px; font-weight: 700; }
  .subtitle { font-size: 12px; font-weight: 600; fill: #374151; }
  .axis-label { font-size: 11.5px; font-weight: 600; fill: #374151; }
  .tick { font-size: 10.5px; fill: #4b5563; }
  .val { font-size: 10px; font-weight: 700; }
  .legend { font-size: 10.5px; fill: #1f2937; }
  .grid { stroke: #e5e7eb; stroke-width: 1; stroke-dasharray: 3,3; }
  .axis { stroke: #374151; stroke-width: 1.3; }
</style>
"""


def fig1_scaling():
    W, H = 860, 360
    # Left panel: Dense 8B -> 14B -> 32B; Right panel: Hybrid 9B -> 27B (H=0, H=1536, H=3072)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>', STYLE]
    parts.append(f'<text x="{W/2}" y="24" text-anchor="middle" class="title">Dual-Architecture Prefill Speedup Scaling on Live SGLang 0.5.17 (vs. Stock)</text>')

    # Panel A: Dense Scaling
    px, py, pw, ph = 65, 58, 355, 235
    ymax = 18.5
    parts.append(f'<text x="{px+pw/2}" y="46" text-anchor="middle" class="subtitle">(a) Dense Full-Attention (Qwen3 8B → 14B → 32B)</text>')
    for yv in [0, 3, 6, 9, 12, 15, 18]:
        yy = py + ph - (yv / ymax) * ph
        parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}×</text>')
    parts.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" class="axis"/>')
    parts.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" class="axis"/>')

    models_d = ["Qwen3-8B\n(TP=1)", "Qwen3-14B\n(TP=2)", "Qwen3-32B\n(TP=4)"]
    series_d = [
        ("40-Item TTFT", [2.92, 6.83, 8.96], "#64748b"),
        ("16K C8 Thr", [4.41, 7.73, 10.25], "#2563eb"),
        ("32K C4 Thr", [5.71, 11.33, 16.15], "#0d9488"),
        ("32K C1 TTFT", [7.25, 12.04, 17.28], "#dc2626"),
    ]
    bw = 21
    for gi, mlabel in enumerate(models_d):
        cx = px + (gi + 0.5) * (pw / 3)
        l1, l2 = mlabel.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{py+ph+16}" text-anchor="middle" class="tick" font-weight="600">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{py+ph+29}" text-anchor="middle" class="tick">{l2}</text>')
        for si, (sname, vals, col) in enumerate(series_d):
            v = vals[gi]
            bh = (v / ymax) * ph
            bx = cx + (si - 2) * (bw + 2) + 1
            by = py + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="val" fill="{col}">{v:.1f}×</text>')

    # Panel B: Hybrid Scaling & 27B Horizon Operating Points
    px2, py2, pw2, ph2 = 480, 58, 355, 235
    ymax2 = 11.0
    parts.append(f'<text x="{px2+pw2/2}" y="46" text-anchor="middle" class="subtitle">(b) Hybrid GDN+Full-Attn (Qwen3.5-9B → Qwen3.8-27B)</text>')
    for yv in [0, 2, 4, 6, 8, 10]:
        yy = py2 + ph2 - (yv / ymax2) * ph2
        parts.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{px2-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}×</text>')
    parts.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" class="axis"/>')
    parts.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" class="axis"/>')

    models_h = ["9B (TP=1)\n80.0%=stock", "27B H=3072\n92.5%=stock", "27B H=1536\n90.0% (1 diff)", "27B H=0\n82.5% (4 diffs)"]
    series_h = [
        ("40-Item TTFT", [3.31, 2.73, 3.90, 6.05], "#64748b"),
        ("16K C8 Thr", [4.04, 3.24, 4.67, 6.50], "#2563eb"),
        ("32K C4 Thr", [5.72, 3.41, 4.12, 4.73], "#0d9488"),
        ("32K C1 TTFT", [6.75, 5.20, 7.19, 9.53], "#dc2626"),
    ]
    bw2 = 16
    for gi, mlabel in enumerate(models_h):
        cx = px2 + (gi + 0.5) * (pw2 / 4)
        l1, l2 = mlabel.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{py2+ph2+16}" text-anchor="middle" class="tick" font-weight="600">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{py2+ph2+29}" text-anchor="middle" class="tick" font-size="9.5">{l2}</text>')
        for si, (sname, vals, col) in enumerate(series_h):
            v = vals[gi]
            bh = (v / ymax2) * ph2
            bx = cx + (si - 2) * (bw2 + 1.5) + 1
            by = py2 + ph2 - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'<text x="{bx+bw2/2:.1f}" y="{by-3:.1f}" text-anchor="middle" class="val" font-size="9" fill="{col}">{v:.1f}</text>')

    # Shared Legend at bottom
    lx = 185
    for sname, _, col in series_d:
        parts.append(f'<rect x="{lx}" y="334" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+17}" y="344" class="legend">{sname}</text>')
        lx += 130
    parts.append("</svg>")
    save_svg("fig1_scaling_curve.svg", "\n".join(parts))


def fig2_public_pareto():
    W, H = 860, 370
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>', STYLE]
    parts.append(f'<text x="{W/2}" y="24" text-anchor="middle" class="title">Public Benchmarks Quality vs. Speedup Pareto (Live SGLang 0.5.17, 5-Way Comparison)</text>')

    panels = [
        # (title, x0, xmin, xmax, ymin, ymax, xlabel, ylabel, points[(name, x, y, color, dx, dy)])
        ("(a) CompactBench stale_in_S (Dense Qwen3-8B, n=41)", 65, 0.8, 3.8, 61, 72.5,
         "Edited-Turn TTFT Speedup vs. Stock (×)", "Accuracy (%)",
         [("Stock", 1.00, 68.29, "#475569", 8, 4),
          ("Random-10%", 1.17, 70.73, "#d97706", 8, 4),
          ("CacheBlend-L1", 1.52, 63.41, "#7c3aed", 8, 4),
          ("SCR (0%)", 3.43, 65.85, "#dc2626", -56, -8),
          ("AgentKV", 3.16, 68.29, "#059669", -18, -12)]),
        ("(b) LongBench 2WikiMQA (Dense 8B & Hybrid 9B, n=100)", 485, 0.8, 2.2, 32, 60.5,
         "Edited-Turn TTFT Speedup vs. Stock (×)", "Official QA F1",
         [("8B Stock", 1.00, 37.80, "#475569", 7, 4),
          ("8B Rand10", 1.04, 34.27, "#d97706", 7, 4),
          ("8B CB-L1", 1.38, 33.38, "#7c3aed", 7, 10),
          ("8B SCR", 2.04, 33.62, "#dc2626", -44, -8),
          ("8B AgentKV", 1.84, 35.93, "#059669", -32, -11),
          ("9B Stock", 1.00, 58.70, "#475569", 7, 4),
          ("9B Rand10", 0.92, 56.47, "#d97706", 7, 10),
          ("9B CB-L1*", 0.93, 56.74, "#7c3aed", 7, -6),
          ("9B SCR", 1.79, 54.11, "#dc2626", -42, 14),
          ("9B AgentKV", 1.63, 57.33, "#059669", -28, -11)]),
    ]
    pw, ph, py = 345, 240, 56
    for title, px, xmin, xmax, ymin, ymax, xl, yl, pts in panels:
        parts.append(f'<text x="{px+pw/2}" y="44" text-anchor="middle" class="subtitle">{title}</text>')
        for i in range(5):
            xv = xmin + i * (xmax - xmin) / 4
            xx = px + (xv - xmin) / (xmax - xmin) * pw
            parts.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" class="grid"/>')
            parts.append(f'<text x="{xx:.1f}" y="{py+ph+15}" text-anchor="middle" class="tick">{xv:.1f}×</text>')
            yv = ymin + i * (ymax - ymin) / 4
            yy = py + ph - (yv - ymin) / (ymax - ymin) * ph
            parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" class="grid"/>')
            parts.append(f'<text x="{px-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.0f}</text>')
        parts.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" class="axis"/>')
        parts.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" class="axis"/>')
        parts.append(f'<text x="{px+pw/2}" y="{py+ph+34}" text-anchor="middle" class="axis-label">{xl}</text>')
        parts.append(f'<text x="{px-42}" y="{py+ph/2}" text-anchor="middle" class="axis-label" transform="rotate(-90 {px-42} {py+ph/2})">{yl}</text>')
        # Pareto highlight box in top-right
        for name, x, y, col, dx, dy in pts:
            cx = px + (x - xmin) / (xmax - xmin) * pw
            cy = py + ph - (y - ymin) / (ymax - ymin) * ph
            is_ag = "AgentKV" in name
            r = 7.5 if is_ag else 5.2
            stroke = ' stroke="#064e3b" stroke-width="2"' if is_ag else ' stroke="#ffffff" stroke-width="1.2"'
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}"{stroke}/>')
            fw = ' font-weight="700"' if is_ag else ''
            parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" class="tick"{fw} fill="{col}">{name}</text>')
    parts.append('<text x="430" y="356" text-anchor="middle" class="tick">*CacheBlend-L1 total TTFT includes its mandatory Layer-0/1 probe pass (75.5 ms Dense 8B; 264.5 ms Hybrid 9B 4-layer pre-pass).</text>')
    parts.append("</svg>")
    save_svg("fig2_public_pareto.svg", "\n".join(parts))


def fig3_hybrid27b_smearing():
    W, H = 860, 360
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>', STYLE]
    parts.append(f'<text x="{W/2}" y="24" text-anchor="middle" class="title">48-Layer Hybrid Qwen3.8-27B: GDN-to-KV Stale Smearing Horizon vs. Linear Transport Operator</text>')

    # Left: 5-point Horizon curve (dual axis: Accuracy & Speedup)
    px, py, pw, ph = 65, 58, 345, 228
    parts.append(f'<text x="{px+pw/2}" y="45" text-anchor="middle" class="subtitle">(a) Post-Repair Decay Horizon Sweep (40-Item M1+M2)</text>')
    hs = [0, 768, 1536, 2304, 3072]
    accs = [82.5, 82.5, 90.0, 90.0, 92.5]
    spds = [6.05, 4.70, 3.90, 3.12, 2.73]
    for yv in [80, 84, 88, 92, 96]:
        yy = py + ph - (yv - 78) / 18 * ph
        parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{px-7}" y="{yy+4:.1f}" text-anchor="end" class="tick" fill="#059669">{yv}%</text>')
    for sv in [2, 3, 4, 5, 6]:
        yy = py + ph - (sv - 1.5) / 5.5 * ph
        parts.append(f'<text x="{px+pw+7}" y="{yy+4:.1f}" text-anchor="start" class="tick" fill="#2563eb">{sv}×</text>')
    # Stock parity dashed line at 92.5%
    ystock = py + ph - (92.5 - 78) / 18 * ph
    parts.append(f'<line x1="{px}" y1="{ystock:.1f}" x2="{px+pw}" y2="{ystock:.1f}" stroke="#059669" stroke-width="1.2" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="{px+6}" y="{ystock-5:.1f}" class="tick" fill="#059669">Stock Parity (37/40 = 92.5%)</text>')
    parts.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" class="axis"/>')
    parts.append(f'<line x1="{px+pw}" y1="{py}" x2="{px+pw}" y2="{py+ph}" class="axis"/>')
    parts.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" class="axis"/>')

    acc_pts, spd_pts = [], []
    for h, a, s in zip(hs, accs, spds):
        xx = px + 20 + (h / 3072) * (pw - 40)
        ya = py + ph - (a - 78) / 18 * ph
        ys = py + ph - (s - 1.5) / 5.5 * ph
        acc_pts.append((xx, ya, a))
        spd_pts.append((xx, ys, s))
        parts.append(f'<text x="{xx:.1f}" y="{py+ph+16}" text-anchor="middle" class="tick">{h}</text>')
    parts.append(f'<polyline fill="none" stroke="#059669" stroke-width="2.4" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in acc_pts)}"/>')
    parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="4,2" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in spd_pts)}"/>')
    for (x, y, a) in acc_pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#059669"/>')
        parts.append(f'<text x="{x:.1f}" y="{y-8:.1f}" text-anchor="middle" class="val" fill="#059669">{a:.1f}%</text>')
    for (x, y, s) in spd_pts:
        parts.append(f'<rect x="{x-3.5:.1f}" y="{y-3.5:.1f}" width="7" height="7" fill="#2563eb"/>')
        parts.append(f'<text x="{x:.1f}" y="{y+15:.1f}" text-anchor="middle" class="val" fill="#2563eb">{s:.2f}×</text>')
    parts.append(f'<text x="{px+pw/2}" y="{py+ph+34}" text-anchor="middle" class="axis-label">Post-Repair Decay Horizon H (tokens)</text>')

    # Right: Transport Operator Paradox at H=1536
    px2, py2, pw2, ph2 = 495, 58, 335, 228
    parts.append(f'<text x="{px2+pw2/2}" y="45" text-anchor="middle" class="subtitle">(b) Linear Transport Paradox at H=1536 (Qwen3.8-27B)</text>')
    modes = [("Scalar\n(Err: 51.2%)", 35, 1.69, "#64748b"),
             ("Mean-Field\n(Err: 16.1%)", 36, 1.68, "#059669"),
             ("Block-WY\n(Err: 0.26%)", 34, 2.24, "#dc2626")]
    for yv in [30, 32, 34, 36, 38]:
        yy = py2 + ph2 - (yv - 30) / 8 * ph2
        parts.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{px2-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}/40</text>')
    parts.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" class="axis"/>')
    parts.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" class="axis"/>')
    for i, (ml, sc, lat, col) in enumerate(modes):
        cx = px2 + (i + 0.5) * (pw2 / 3)
        bh = ((sc - 30) / 8) * ph2
        by = py2 + ph2 - bh
        parts.append(f'<rect x="{cx-28:.1f}" y="{by:.1f}" width="56" height="{bh:.1f}" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by-6:.1f}" text-anchor="middle" class="val" fill="{col}">{sc}/40 ({lat:.2f}s)</text>')
        l1, l2 = ml.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{py2+ph2+16}" text-anchor="middle" class="tick" font-weight="600">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{py2+ph2+29}" text-anchor="middle" class="tick">{l2}</text>')
    parts.append('<text x="430" y="346" text-anchor="middle" class="tick">194× more accurate linear operator (Block-WY, 0.26% err) yields WORSE end-to-end accuracy &amp; latency than zero-memory Mean-Field + H_decay.</text>')
    parts.append("</svg>")
    save_svg("fig3_hybrid27b_smearing.svg", "\n".join(parts))


def fig4_agent_e2e():
    W, H = 860, 360
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>', STYLE]
    parts.append(f'<text x="{W/2}" y="24" text-anchor="middle" class="title">Real Multi-Turn Coding Agent End-to-End Evaluation (Live SGLang 0.5.17)</text>')

    # Panel A: Track 2B Hybrid 9B
    px, py, pw, ph = 65, 58, 355, 228
    parts.append(f'<text x="{px+pw/2}" y="45" text-anchor="middle" class="subtitle">(a) Cross-File Edit-Test-Fix (Hybrid 9B, 20 unittest tasks)</text>')
    for yv in [0, 25, 50, 75, 100]:
        yy = py + ph - (yv / 105) * ph
        parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{px-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    parts.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" class="axis"/>')
    parts.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" class="axis"/>')
    cats = [("Stock\n(1.25 rnd, 1.00×)", 75, 100), ("SCR (0%)\n(2.00 rnd, 1.38×)", 15, 90), ("AgentKV\n(1.30 rnd, 1.42×)", 70, 100)]
    for i, (cl, p1, ev) in enumerate(cats):
        cx = px + (i + 0.5) * (pw / 3)
        for j, (v, col, lbl) in enumerate([(p1, "#2563eb", "Pass@1"), (ev, "#059669", "Eventual")]):
            bh = (v / 105) * ph
            bx = cx + (j - 1) * 32 + 2
            by = py + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="28" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'<text x="{bx+14:.1f}" y="{by-5:.1f}" text-anchor="middle" class="val" fill="{col}">{v}%</text>')
        l1, l2 = cl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{py+ph+16}" text-anchor="middle" class="tick" font-weight="600">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{py+ph+29}" text-anchor="middle" class="tick">{l2}</text>')

    # Panel B: Official SWE-bench_Verified 20-Instance (27B TP=2)
    px2, py2, pw2, ph2 = 485, 58, 355, 228
    parts.append(f'<text x="{px2+pw2/2}" y="45" text-anchor="middle" class="subtitle">(b) Official SWE-bench Verified (Qwen3.8-27B, 20 inst)</text>')
    ymax2 = 1750
    for yv in [0, 400, 800, 1200, 1600]:
        yy = py2 + ph2 - (yv / ymax2) * ph2
        parts.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{px2-7}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}s</text>')
    parts.append(f'<line x1="{px2}" y1="{py2}" x2="{px2}" y2="{py2+ph2}" class="axis"/>')
    parts.append(f'<line x1="{px2}" y1="{py2+ph2}" x2="{px2+pw2}" y2="{py2+ph2}" class="axis"/>')
    swe_bars = [
        ("Live\nStock", 1617.9, "7/20 (35%)", "#64748b"),
        ("Live\nSCR", 1339.0, "8/20 (40%)", "#dc2626"),
        ("Live\nAgentKV", 1354.5, "8/20 (40%)", "#059669"),
        ("Append\nRadix*", 1068.2, "8/20 (40%)", "#2563eb"),
    ]
    for i, (lbl, sec, acc, col) in enumerate(swe_bars):
        cx = px2 + (i + 0.5) * (pw2 / 4)
        bh = (sec / ymax2) * ph2
        by = py2 + ph2 - bh
        parts.append(f'<rect x="{cx-24:.1f}" y="{by:.1f}" width="48" height="{bh:.1f}" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by-16:.1f}" text-anchor="middle" class="val" fill="{col}">{sec:.0f}s</text>')
        parts.append(f'<text x="{cx:.1f}" y="{by-4:.1f}" text-anchor="middle" class="tick" font-weight="600" fill="{col}">{acc}</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{py2+ph2+16}" text-anchor="middle" class="tick" font-weight="600">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{py2+ph2+29}" text-anchor="middle" class="tick">{l2}</text>')
    parts.append('<text x="242" y="346" text-anchor="middle" class="tick">Blue: First-Round Pass@1 | Green: Eventual unittest Pass (≤3 rnds)</text>')
    parts.append('<text x="662" y="346" text-anchor="middle" class="tick">*Append-Only RadixAttention is the non-mutable upper bound (16.7K peak tok).</text>')
    parts.append("</svg>")
    save_svg("fig4_agent_e2e.svg", "\n".join(parts))


if __name__ == "__main__":
    fig1_scaling()
    fig2_public_pareto()
    fig3_hybrid27b_smearing()
    fig4_agent_e2e()
    print("Generated 4 ICML SVG vector figures cleanly.")
