"""Aggregate the num_inference_steps sweep into experiments/results/sweep_ep100.{json,svg}.

Success: from outputs/eval/sweep_ep100/steps{N}/eval_info.json (100 episodes each, seeds 1000-1099).
Latency: best case (min ms) across every measure_latency.py run for that setting, because background
load on this Mac inflated means by up to ~1.8x and interference can only make a call slower.

Usage: python3 experiments/make_sweep_report.py
"""

import json
import math
from pathlib import Path

STEPS = [100, 50, 25, 10, 5]
EVAL = Path("outputs/eval/sweep_ep100")
RES = Path("experiments/results")
LATENCY_FILES = {
    100: [RES / "latency_baseline.json"],
    50: [RES / "latency_steps50.json"],
}


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


rows = []
base = None
for s in STEPS:
    info = json.loads((EVAL / f"steps{s}" / "eval_info.json").read_text())
    m, o = info["per_task"][0]["metrics"], info["overall"]
    succ = m["successes"]
    if base is None:
        base = succ
    b = sum(1 for x, y in zip(base, succ, strict=True) if x and not y)
    c = sum(1 for x, y in zip(base, succ, strict=True) if y and not x)
    lat_files = LATENCY_FILES.get(s, []) + [
        RES / "sweep_ep100" / f"latency_steps{s}.json",
        RES / "sweep_ep100" / "latency_rerun" / f"latency_steps{s}.json",
    ]
    lats = {str(f): json.loads(f.read_text()) for f in lat_files}
    best_file, best = min(lats.items(), key=lambda kv: kv[1]["min_ms"])
    k = sum(succ)
    rows.append(
        {
            "num_inference_steps": s,
            "n_action_steps": 8,
            "n_episodes": len(succ),
            "n_success": k,
            "pc_success": o["pc_success"],
            "pc_success_95ci_wilson": wilson(k, len(succ)),
            "avg_sum_reward": o["avg_sum_reward"],
            "avg_max_reward": o["avg_max_reward"],
            "near_miss_failures_maxreward_ge_0.94": sum(
                1 for ok, mr in zip(succ, m["max_rewards"], strict=True) if not ok and mr >= 0.94
            ),
            "eval_s": o["eval_s"],
            "eval_ep_s": o["eval_ep_s"],
            "vs_100_paired": {
                "baseline_only_wins": b,
                "this_only_wins": c,
                "mcnemar_exact_p": round(mcnemar_exact(b, c), 3),
            },
            "latency_best_ms": round(best["min_ms"], 1),
            "latency_best_ms_per_step": round(best["min_ms"] / s, 1),
            "latency_best_source": best_file,
            "latency_best_source_mean_p90_ms": [round(best["mean_ms"], 1), round(best["p90_ms"], 1)],
            "latency_all_runs_mean_p90_min_ms": {
                f: [round(v["mean_ms"], 1), round(v["p90_ms"], 1), round(v["min_ms"], 1)] for f, v in lats.items()
            },
            "videos": o["video_paths"],
        }
    )

RES.joinpath("sweep_ep100.json").write_text(json.dumps(rows, indent=2))

# ---- SVG: two panels sharing the x categories (one measure per panel, no dual axis) ----
SURFACE, INK, INK2, MUTED, GRID, AXIS, SERIES = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#2a78d6",
)
W, H, PW, PH, ML, MT = 880, 400, 330, 250, 70, 80
order = sorted(rows, key=lambda r: r["num_inference_steps"])
xs = [ML + PW * (i + 0.5) / len(order) for i in range(len(order))]
out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    f'font-family="-apple-system, Helvetica, Arial, sans-serif">',
    f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
    f'<text x="{ML - 50}" y="30" font-size="17" font-weight="600" fill="{INK}">'
    "Diffusion Policy on PushT: fewer denoising steps</text>",
    f'<text x="{ML - 50}" y="52" font-size="12.5" fill="{INK2}">100 episodes per setting, same seeds, '
    "n_action_steps = 8, Apple M2 (mps). Whiskers: 95% Wilson interval.</text>",
]


def panel(x0, title, ymax, yticks, fmt, values, ci=None, ref=None):
    def y(v):
        return MT + 20 + PH - PH * v / ymax

    g = [f'<text x="{x0}" y="{MT}" font-size="13.5" font-weight="600" fill="{INK}">{title}</text>']
    for t in yticks:
        g.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{y(t)}" y2="{y(t)}" stroke="{GRID}" stroke-width="1"/>')
        g.append(f'<text x="{x0 - 8}" y="{y(t) + 4}" font-size="11" fill="{MUTED}" text-anchor="end">{fmt(t)}</text>')
    g.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{y(0)}" y2="{y(0)}" stroke="{AXIS}" stroke-width="1"/>')
    if ref is not None:
        g.append(
            f'<line x1="{x0}" x2="{x0 + PW}" y1="{y(ref)}" y2="{y(ref)}" stroke="{MUTED}" '
            'stroke-width="1" stroke-dasharray="4 3"/>'
        )
        g.append(
            f'<text x="{x0 + PW}" y="{MT}" font-size="11" fill="{MUTED}" text-anchor="end">'
            f"- - - 100-step baseline {fmt(ref)}</text>"
        )
    for i, (r, v) in enumerate(zip(order, values, strict=True)):
        cx = x0 + (xs[i] - ML)
        tip = f'{r["num_inference_steps"]} steps: {fmt(v)}'
        if ci:
            lo, hi = ci[i]
            tip += f" (95% CI {fmt(lo)}-{fmt(hi)})"
            g.append(f'<line x1="{cx}" x2="{cx}" y1="{y(lo)}" y2="{y(hi)}" stroke="{SERIES}" stroke-width="2"/>')
            for e in (lo, hi):
                g.append(
                    f'<line x1="{cx - 5}" x2="{cx + 5}" y1="{y(e)}" y2="{y(e)}" stroke="{SERIES}" stroke-width="2"/>'
                )
            g.append(
                f'<circle cx="{cx}" cy="{y(v)}" r="5" fill="{SERIES}" stroke="{SURFACE}" stroke-width="2">'
                f"<title>{tip}</title></circle>"
            )
        else:
            bw = 26
            g.append(
                f'<path d="M{cx - bw / 2},{y(0)} V{y(v) + 4} Q{cx - bw / 2},{y(v)} {cx - bw / 2 + 4},{y(v)} '
                f'H{cx + bw / 2 - 4} Q{cx + bw / 2},{y(v)} {cx + bw / 2},{y(v) + 4} V{y(0)} Z" fill="{SERIES}">'
                f"<title>{tip}</title></path>"
            )
            g.append(
                f'<text x="{cx}" y="{y(v) - 6}" font-size="11" fill="{INK2}" text-anchor="middle">{fmt(v)}</text>'
            )
        g.append(
            f'<text x="{cx}" y="{y(0) + 17}" font-size="11.5" fill="{INK2}" text-anchor="middle">'
            f'{r["num_inference_steps"]}</text>'
        )
    g.append(
        f'<text x="{x0 + PW / 2}" y="{y(0) + 36}" font-size="11.5" fill="{MUTED}" text-anchor="middle">'
        "denoising steps (num_inference_steps)</text>"
    )
    return g


out += panel(
    ML, "Success rate", 100, [0, 25, 50, 75, 100], lambda v: f"{v:.0f}%",
    [r["pc_success"] for r in order], ci=[r["pc_success_95ci_wilson"] for r in order],
    ref=next(r["pc_success"] for r in rows if r["num_inference_steps"] == 100),
)
lat_max = max(r["latency_best_ms"] for r in order)
out += panel(
    ML + PW + 140, "Time per plan, best case (s)", math.ceil(lat_max / 1000) * 1000,
    [i * 1000 for i in range(math.ceil(lat_max / 1000) + 1)], lambda v: f"{v / 1000:.1f}",
    [r["latency_best_ms"] for r in order],
)
out.append("</svg>")
RES.joinpath("sweep_ep100.svg").write_text("\n".join(out))
for r in order:
    print(
        r["num_inference_steps"], r["pc_success"], r["pc_success_95ci_wilson"], r["vs_100_paired"],
        r["latency_best_ms"], r["latency_best_ms_per_step"], round(r["eval_ep_s"], 1),
    )
