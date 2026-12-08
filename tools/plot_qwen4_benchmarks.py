"""Generate persistent, readable SVG benchmark graphs for Qwen4-35B-A3B in docs/assets/.

Edit the data tables below and run:
    python tools/plot_qwen4_benchmarks.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "assets"

# Quality gates on RTX 3090 (--kv int8 --vram-reserve-mib 3000, T=3).
QUALITY_MODELS = [
    ("NVFP4 (BF16 route)", "#64748b"),
    ("MSv4", "#0284c7"),
    ("EXL3-24GB (4.00 bpw mcg)", "#7c3aed"),
    ("EXL3-4.17bpw (h5 ng8)", "#059669"),
    ("SAGE-REXL3 (3.89 bpw mix)", "#d97706"),
]

# (panel_title, [(model_idx, value, label), ...], xmax, lower_is_better)
QUALITY_PANELS = [
    ("Wiki2 Mean KLD (lower is better)", [
        (0, 0.07315, "0.0732"),
        (1, 0.05269, "0.0527"),
        (2, 0.05492, "0.0549"),
        (3, 0.05657, "0.0566"),
        (4, 0.07072, "0.0707"),
    ], 0.088, True),
    ("Chat Mean KLD (lower is better)", [
        (0, 0.22988, "0.2299"),
        (1, 0.20047, "0.2005"),
        (2, 0.19955, "0.1996"),
        (3, 0.20251, "0.2025"),
        (4, 0.21524, "0.2152"),
    ], 0.265, True),
    ("CJK Mean KLD (lower is better)", [
        (0, 0.08105, "0.0811"),
        (1, 0.06356, "0.0636"),
        (2, 0.06334, "0.0633"),
        (3, 0.06625, "0.0663"),
        (4, 0.07714, "0.0771"),
    ], 0.095, True),
    ("Wiki2 Top-1 Agreement (higher is better)", [
        (0, 89.11, "89.11%"),
        (1, 90.73, "90.73%"),
        (2, 90.69, "90.69%"),
        (3, 90.05, "90.05%"),
        (4, 89.16, "89.16%"),
    ], 94.0, False, 86.0),
    ("Chat Top-1 Agreement (higher is better)", [
        (0, 88.33, "88.33%"),
        (1, 89.64, "89.64%"),
        (2, 89.22, "89.22%"),
        (3, 89.13, "89.13%"),
        (4, 88.69, "88.69%"),
    ], 94.0, False, 86.0),
    ("CJK Top-1 Agreement (higher is better)", [
        (0, 90.88, "90.88%"),
        (1, 92.29, "92.29%"),
        (2, 92.15, "92.15%"),
        (3, 92.03, "92.03%"),
        (4, 91.01, "91.01%"),
    ], 94.0, False, 86.0),
    ("Wiki2 PPL (BF16 base 7.5344)", [
        (0, 7.5819, "7.5819"),
        (1, 7.5327, "7.5327"),
        (2, 7.5631, "7.5631"),
        (3, 7.5963, "7.5963"),
        (4, 7.5722, "7.5722"),
    ], 7.75, True, 7.45),
    ("Chat PPL (BF16 base 8.7176)", [
        (0, 8.8459, "8.8459"),
        (1, 9.0031, "9.0031"),
        (2, 9.0164, "9.0164"),
        (3, 9.0055, "9.0055"),
        (4, 9.0226, "9.0226"),
    ], 9.20, True, 8.65),
    ("CJK PPL (BF16 base 5.1299)", [
        (0, 5.1540, "5.1540"),
        (1, 5.2476, "5.2476"),
        (2, 5.2176, "5.2176"),
        (3, 5.1964, "5.1964"),
        (4, 5.1985, "5.1985"),
    ], 5.38, True, 5.05),
]

# Speed on RTX 3090 at 280 W (--kv k8v5 --vram-reserve-mib 2600 --drafter dflash2 --spec 8 --seed 1).
SPEED_MODELS = [
    ("NVFP4 (280 W)", "#64748b"),
    ("MSv4 (280 W)", "#0284c7"),
    ("EXL3-24GB (280 W)", "#7c3aed"),
    ("EXL3-4.17bpw (280 W)", "#059669"),
    ("SAGE-REXL3 (280 W)", "#d97706"),
]

SPEED_PANELS = [
    ("Decode: Conversation (tok/s, higher is better)", [
        (0, 158.2, "158.2 t/s"),
        (1, 127.6, "127.6 t/s"),
        (2, 122.1, "122.1 t/s"),
        (3, 142.6, "142.6 t/s"),
        (4, 136.5, "136.5 t/s"),
    ], 185.0, False),
    ("Decode: Prose (tok/s, higher is better)", [
        (0, 118.0, "118.0 t/s"),
        (1, 116.7, "116.7 t/s"),
        (2, 106.1, "106.1 t/s"),
        (3, 129.5, "129.5 t/s"),
        (4, 117.9, "117.9 t/s"),
    ], 155.0, False),
    ("Decode: Structured Output (tok/s, higher is better)", [
        (0, 292.6, "292.6 t/s"),
        (1, 107.7, "107.7 t/s (8k cap)"),
        (2, 247.0, "247.0 t/s"),
        (3, 281.6, "281.6 t/s"),
        (4, 256.7, "256.7 t/s"),
    ], 345.0, False),
    ("Prefill: 16K Prompt (tok/s, higher is better)", [
        (0, 3007.0, "3,007 t/s"),
        (1, 2951.0, "2,951 t/s"),
        (2, 2551.0, "2,551 t/s"),
        (3, 2759.0, "2,759 t/s"),
        (4, 2595.0, "2,595 t/s"),
    ], 3450.0, False),
]


def _render_grid_svg(title: str, subtitle: str, models: list[tuple[str, str]],
                     panels: list[tuple], cols: int) -> str:
    pw, ph = 470, 194
    gap_x, gap_y = 24, 20
    margin_x, top_y = 24, 86
    rows = (len(panels) + cols - 1) // cols
    width = margin_x * 2 + cols * pw + (cols - 1) * gap_x
    height = top_y + rows * ph + (rows - 1) * gap_y + 24

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="background:#ffffff;font-family:Segoe UI,system-ui,-apple-system,sans-serif">',
        f'  <text x="{margin_x}" y="32" fill="#0f172a" font-size="18" font-weight="700">{title}</text>',
        f'  <text x="{margin_x}" y="52" fill="#475569" font-size="12">{subtitle}</text>',
    ]
    lx = margin_x
    for name, color in models:
        out.append(f'  <rect x="{lx}" y="64" width="11" height="11" rx="2" fill="{color}"/>')
        out.append(f'  <text x="{lx + 16}" y="74" fill="#334155" font-size="11.5" font-weight="500">{name}</text>')
        lx += len(name) * 6.8 + 34

    for idx, panel in enumerate(panels):
        ptitle, entries, xmax, lower_better = panel[:4]
        xmin = panel[4] if len(panel) > 4 else 0.0
        r, c = divmod(idx, cols)
        x0 = margin_x + c * (pw + gap_x)
        y0 = top_y + r * (ph + gap_y)

        out.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
        out.append(f'  <text x="{x0 + 14}" y="{y0 + 22}" fill="#0f172a" font-size="12.5" font-weight="600">{ptitle}</text>')

        best_val = min(v for _, v, _ in entries) if lower_better else max(v for _, v, _ in entries)
        bar_x0 = x0 + 148
        bar_max_w = pw - 148 - 96
        row_y0 = y0 + 36
        row_h = 28

        for g in range(5):
            gx = bar_x0 + g * bar_max_w / 4.0
            out.append(f'  <line x1="{gx:.1f}" y1="{row_y0 - 4}" x2="{gx:.1f}" '
                       f'y2="{row_y0 + len(entries) * row_h - 4}" stroke="#e2e8f0" stroke-dasharray="2,2"/>')

        for ri, (mi, val, lbl) in enumerate(entries):
            mname, color = models[mi]
            short_name = mname.split(" (")[0] if "EXL3-24GB pre-opt" not in mname else "EXL3-24GB (pre)"
            ry = row_y0 + ri * row_h
            w = max(3.0, (val - xmin) / (xmax - xmin) * bar_max_w)
            is_best = abs(val - best_val) < 1e-9
            fw = "700" if is_best else "500"
            lc = "#0f172a" if is_best else "#475569"
            out.append(f'  <text x="{bar_x0 - 8}" y="{ry + 15}" fill="#334155" font-size="11" '
                       f'text-anchor="end">{short_name}</text>')
            out.append(f'  <rect x="{bar_x0}" y="{ry + 3}" width="{w:.1f}" height="17" rx="3" fill="{color}"/>')
            out.append(f'  <text x="{bar_x0 + w + 7:.1f}" y="{ry + 15}" fill="{lc}" font-size="11" '
                       f'font-weight="{fw}">{lbl}</text>')

    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q_svg = _render_grid_svg(
        "Qwen4-35B-A3B: Quality vs BF16",
        "RTX 3090, --kv int8, T=3 (bold = best in panel)",
        QUALITY_MODELS,
        QUALITY_PANELS,
        cols=3,
    )
    (OUT_DIR / "qwen4-kld-quality.svg").write_text(q_svg, encoding="utf-8")

    s_svg = _render_grid_svg(
        "Qwen4-35B-A3B: Speed on RTX 3090 @ 280 W",
        "basalt-bench --kv k8v5 --drafter dflash2 --spec 8 --seed 1 (bold = best in panel)",
        SPEED_MODELS,
        SPEED_PANELS,
        cols=2,
    )
    (OUT_DIR / "qwen4-speed-280w.svg").write_text(s_svg, encoding="utf-8")
    print("wrote", OUT_DIR / "qwen4-kld-quality.svg")
    print("wrote", OUT_DIR / "qwen4-speed-280w.svg")


if __name__ == "__main__":
    main()
