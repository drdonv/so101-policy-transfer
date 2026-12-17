"""Success rates, Wilson intervals and Fisher tests from results/start_positions.csv.

Run from the repo root:
    python tools/analysis/stats.py
"""

import math
import sys

import pandas as pd
from scipy.stats import fisher_exact

csv = sys.argv[1] if len(sys.argv) > 1 else "results/start_positions.csv"
df = pd.read_csv(csv)
df["away"] = df.dist >= 30  # usual spot = within 30 px of (489, 272)


def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def rate(rows):
    k, n = int(rows.success.sum()), len(rows)
    lo, hi = wilson(k, n)
    return k, n, f"{k}/{n} = {k / n:.0%} ({lo:.0%}-{hi:.0%})"


def fisher(a, b):
    ka, na, _ = rate(a)
    kb, nb, _ = rate(b)
    return fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]


A = df[df.arm_id == "A"]
B = df[df.arm_id == "B"]

print("Overall")
print("  arm A        ", rate(A)[2])
print("  arm B (tuned)", rate(B)[2])
print("  arm B s03    ", rate(B[B.session_id == "s03"])[2])

print("\nUsual spot vs away")
for name, arm in [("A", A), ("B", B)]:
    usual, away = arm[~arm.away], arm[arm.away]
    print(f"  arm {name}: usual {rate(usual)[2]}, away {rate(away)[2]}, {fmt_p(fisher(usual, away))}")
print(f"  away, A vs B: {fmt_p(fisher(A[A.away], B[B.away]))}")

# these bins overlap on purpose (a start can be both left and toward the base)
bins = {
    "toward base": lambda d: d.cy <= 235,
    "right": lambda d: d.cx >= 520,
    "left": lambda d: d.cx <= 455,
    "away from base": lambda d: d.cy >= 305,
}
print("\nAway starts by direction")
for name, f in bins.items():
    a, b = A[A.away & f(A)], B[B.away & f(B)]
    print(f"  {name:15s} A {rate(a)[0]}/{rate(a)[1]}, B {rate(b)[0]}/{rate(b)[1]}, {fmt_p(fisher(a, b))}")
