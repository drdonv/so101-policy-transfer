# Step 2 — num_inference_steps sweep (100 episodes each)

Date: 2026-11-03. Data: `sweep_ep100.json`. Chart: `sweep_ep100.svg`. Regenerate both with
`python3 experiments/make_sweep_report.py`.

![sweep](sweep_ep100.svg)

## Results

All runs: `lerobot/diffusion_pusht` (migrated, see `baseline.md`), n_action_steps = 8, 100 episodes,
seeds 1000–1099 (same starting layouts for every setting), batch_size 5 (auto), sync envs, mps,
no MPS fallback.

| Steps | Success | 95% CI | Paired vs 100 (lost / gained, p) | avg max reward | avg sum reward | **ms per plan** (best case) | ms per step |
|---|---|---|---|---|---|---|---|
| **100** (default) | **73%** | 63.6–80.7 | — | 0.943 | 100.1 | **4264** | 42.6 |
| 50 | 65% | 55.3–73.6 | 19 / 11, p = 0.20 | 0.945 | 101.2 | 2159 | 43.2 |
| 25 | 60% | 50.2–69.1 | 23 / 10, p = 0.035 | 0.962 | 101.4 | 1068 | 42.7 |
| 10 | 68% | 58.3–76.3 | 19 / 14, p = 0.49 | 0.960 | 89.8 | 432 | 43.2 |
| **5** | **70%** | 60.4–78.1 | 15 / 12, p = 0.70 | 0.944 | 99.5 | **220** | 44.0 |

"Paired" = on the same 100 layouts, games the 100-step policy won and this setting lost / vice versa;
p is an exact McNemar test.

## What it means

- **Latency is exactly linear in steps:** ~43 ms per denoising step on the M2 at batch 1, for every
  setting. 5 steps plans in 0.22 s vs 4.26 s — **19× faster**.
- **Success shows no clear dependence on step count.** 5 and 10 steps are within noise of 100.
  The only nominally significant gap is 25 steps (p = 0.035), but with 4 comparisons against the
  baseline the Bonferroni threshold is 0.0125, and the pattern is non-monotonic (25 is worse than
  both 10 and 5), so it is most likely noise.
- **Failures are mostly near-misses:** 16–31 of each setting's 27–40 failures still reached ≥ 89%
  coverage (max reward ≥ 0.94; success needs > 95%). Failure is mostly "almost aligned when time
  ran out", not "lost the block".
- With 100 games per setting, differences under ~10–13 percentage points cannot be detected.
  "No difference found" ≠ "no difference".

## Latency methodology (read this)

The Mac was under varying background load during the sweep (WindowServer, Messages, and later
macOS `suggestd` / `contactsd` indexing at 40–65% CPU), which inflated mean latencies by up to ~1.8×
and made a back-to-back re-measurement (`sweep_ep100/latency_rerun/`) *worse*, not better.

The table therefore reports the **fastest call observed across all runs** for each setting
(background load can only slow a call down). Sources: 100 and 50 steps from the quiet Step 1/2 runs
(`latency_baseline.json`, `latency_steps50.json`, where mean ≈ min within 0.5%); 25/10/5 from the
sweep (`sweep_ep100/latency_steps{25,10,5}.json`). The resulting ms-per-step is 42.6–44.0 for every
setting, which is the cross-check that these are clean. All raw means/p90s are kept in
`sweep_ep100.json` under `latency_all_runs_mean_p90_min_ms`.

For clean mean/p90 numbers, re-run on an idle machine:
`for s in 100 50 25 10 5; do python experiments/measure_latency.py --policy-path outputs/checkpoints/diffusion_pusht_migrated --num-inference-steps $s; done`

Seconds-per-game (`eval_ep_s`) in `sweep_ep100.json` is also load-affected (the 100-step run took
92 s/game vs 58 s/game in Step 1) and should not be compared across settings.

## Commands

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate pusht
cd ~/Calpoly-CSC/lerobot
caffeinate -i bash experiments/run_sweep.sh     # all 5 settings, eval + latency, resumable
python3 experiments/make_sweep_report.py        # -> sweep_ep100.json, sweep_ep100.svg
```

Each eval is:
`lerobot-eval --policy.path=outputs/checkpoints/diffusion_pusht_migrated --env.type=pusht --policy.device=mps --policy.num_inference_steps=N --eval.n_episodes=100 --eval.use_async_envs=false --output_dir=outputs/eval/sweep_ep100/stepsN`

Videos (first 10 episodes per setting): `outputs/eval/sweep_ep100/steps{100,50,25,10,5}/videos/pusht_0/`.

## Wall-clock

Sweep ran 11:14–15:59 (4 h 44 min) including latency runs. Per setting eval time: 100 → 153 min,
50 → 74 min, 25 → 31 min, 10 → 13 min, 5 → 6 min.
