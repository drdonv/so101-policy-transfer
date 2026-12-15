# Step 2 — num_inference_steps = 50 (50 episodes)

Date: 2026-11-03. Machine-readable copy: `steps50.json`. Baseline: `baseline.md`.

## Results vs baseline

| | Baseline (100 steps) | **50 steps** |
|---|---|---|
| Episodes | 20 | 50 |
| pc_success | 80.0% (16/20), CI 58.4–91.9 | **72.0% (36/50), CI 58.3–82.5** |
| pc_success, first 20 (same layouts) | 80.0% (16/20) | 65.0% (13/20), CI 43.3–81.9 |
| avg_sum_reward | 106.50 | 92.83 (first 20: 105.04) |
| avg_max_reward | 0.969 | 0.963 |
| Seconds per episode (batch 5) | 58.0 s | **32.2 s** (0.56×) |
| ms per inference, mean / p90 | 4284 / 4311 | **2169 / 2177** (0.51×) |

Total eval time: 1608.1 s (wall clock 1618.0 s). n_action_steps = 8 (default), seed 1000, batch_size 5.

## Is the success drop real?

Not detectable. On the 20 shared layouts (seeds 1000–1019): both won 10, both lost 1,
baseline-only wins 6, 50-step-only wins 3. Exact McNemar test on the 9 disagreements: p ≈ 0.51.
The 95% intervals overlap almost entirely.

Outcomes flip on the same layout because the diffusion noise is random: with a different step
count the noise is drawn and consumed differently, so the policy takes a different path.

Of the 14 failures, 9 were near-misses (max reward ≥ 0.94, i.e. ≥ 89% coverage; success needs > 95%).

## Takeaway

Halving the denoising steps halves inference latency (4.3 s → 2.2 s) with no statistically
detectable loss in success at this sample size. A small real drop (≲10 pp) cannot be ruled out.

## Commands

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate pusht
cd ~/Calpoly-CSC/lerobot
lerobot-eval --policy.path=outputs/checkpoints/diffusion_pusht_migrated --env.type=pusht \
    --policy.device=mps --policy.num_inference_steps=50 --eval.n_episodes=50 \
    --eval.use_async_envs=false --output_dir=outputs/eval/steps50_ep50
python experiments/measure_latency.py --policy-path outputs/checkpoints/diffusion_pusht_migrated \
    --num-inference-steps 50 --out experiments/results/latency_steps50.json
```

Videos: `outputs/eval/steps50_ep50/videos/pusht_0/eval_episode_{0..9}.mp4`.
