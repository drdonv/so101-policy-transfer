# Step 1 — Baseline: Diffusion Policy on PushT (Apple Silicon, mps)

Date: 2026-11-02. Machine-readable copy: `baseline.json`.

## Results

| Metric | Value |
|---|---|
| Episodes | 20 (batch_size 5 = auto, seed 1000) |
| **pc_success** | **80.0%** (16/20), 95% Wilson CI 58.4–91.9% |
| avg_sum_reward | 106.50 |
| avg_max_reward | 0.969 |
| Total eval time | 1159.5 s (wall clock 1166.7 s) |
| Seconds per episode | 58.0 s (at batch_size 5) |
| **ms per inference** (full 100-step denoise, batch 1) | **mean 4284.4 ms, p90 4311.2 ms** (min 4264.0, max 4372.1) |

Failures: 3 of the 4 were near-misses (max coverage 0.984, 0.953, 0.977); one real failure (0.461).

Published reference (`eval_info.json` on the Hub, 500 episodes): 65.4% success, avg_max_reward 0.955.
Our 80% is within noise of that at n=20 (the CI includes 65.4%).

Latency sanity check: a 300-step episode needs ~38 chunk inferences (300 / n_action_steps 8);
38 × 4.3 s ≈ 160 s, consistent with the ~147 s/episode seen in the batch_size-1 smoke test.

## Checkpoint defaults

| Param | Value |
|---|---|
| num_inference_steps | **100** (config has `null` → falls back to `num_train_timesteps` = 100) |
| n_action_steps | **8** |
| horizon | 16 |
| n_obs_steps | 2 |
| noise scheduler | DDPM |

## Commands that worked

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate pusht
cd ~/Calpoly-CSC/lerobot

# 0. One-time checkpoint conversion (see "Issues" below)
python experiments/migrate_checkpoint.py --pretrained-path lerobot/diffusion_pusht \
    --output-dir outputs/checkpoints/diffusion_pusht_migrated

# 1. Smoke test (2 episodes): 50% success, 147.6 s/episode
lerobot-eval --policy.path=outputs/checkpoints/diffusion_pusht_migrated --env.type=pusht \
    --policy.device=mps --eval.n_episodes=2 --eval.batch_size=1 \
    --eval.use_async_envs=false --output_dir=outputs/eval/smoke

# 2. Baseline (20 episodes, default inference settings)
lerobot-eval --policy.path=outputs/checkpoints/diffusion_pusht_migrated --env.type=pusht \
    --policy.device=mps --eval.n_episodes=20 \
    --eval.use_async_envs=false --output_dir=outputs/eval/baseline

# 3. Latency (3 warmup + 20 timed calls, torch.mps.synchronize() before each timer stop)
python experiments/measure_latency.py --policy-path outputs/checkpoints/diffusion_pusht_migrated \
    --out experiments/results/latency_baseline.json
```

## Environment

| | |
|---|---|
| LeRobot | 0.6.2, git `8c894413c0967d83624d17a440afd70754fddb01` (editable, no source changes) |
| torch | 2.11.0 |
| Python | 3.12.14 |
| gymnasium / gym_pusht | 1.3.0 / 0.1.8 |
| macOS | 15.7.3 (24G419), Apple M2, 8 cores |
| Device | mps; `PYTORCH_ENABLE_MPS_FALLBACK` **not** needed |

## Rollout videos

`outputs/eval/baseline/videos/pusht_0/eval_episode_{0..9}.mp4` — lerobot-eval renders at most 10
episodes, so episodes 10–19 have no video. Video saving worked; rendering was not disabled.

## Flags confirmed overridable for the Step 2 sweep

| Flag | Status |
|---|---|
| `--policy.num_inference_steps` | Confirmed by run: `=10` appeared in the logged config, episode took 34 s vs ~150 s (`outputs/eval/override_check`) |
| `--policy.n_action_steps` | Confirmed by run: `=4` appeared in the logged config. Constraint: ≤ horizon − n_obs_steps + 1 = **15** |
| `--policy.path`, `--env.type`, `--policy.device`, `--eval.n_episodes`, `--eval.batch_size`, `--eval.use_async_envs`, `--output_dir` | Confirmed (`--help` / `configs/eval.py`) |

`measure_latency.py` also takes `--num-inference-steps` and `--n-action-steps` for the sweep.

## Issues hit and how they were handled

1. **`NamespaceNotFound: gym_pusht`** — as pre-diagnosed; `--eval.use_async_envs=false`.
2. **Checkpoint won't load:** `ProcessorMigrationError: Model 'lerobot/diffusion_pusht' requires migration to processor format` (no `policy_preprocessor.json` on the Hub). Checked all repo branches (`main`, `v1.0`, `v1.1`, `staging`, `remove_hydra`, `original_dp_repo`, `v.10`) and other PushT diffusion repos: none ship processor files. Used LeRobot's own `src/lerobot/processor/migrate_policy_normalization.py`, which moves normalization stats out of the weights into processor files.
3. **Migration script bug:** `Exception: Couldn't encode 84` when saving `config.json` (raw JSON `crop_shape` list passed where `tuple[int, int]` is declared; leaves an empty `config.json`). Worked around without patching source via `experiments/migrate_checkpoint.py` (casts `crop_shape` to tuple, then runs the unmodified `main()`).
   **Verified lossless:** 213/213 network weights bit-identical to the Hub file; the 8 removed normalization buffers equal the processor stats exactly; defaults unchanged.
4. **`lerobot-info` crashes** — torchcodec can't load FFmpeg shared libs (none of FFmpeg 4–8 found). Not needed for sim eval; not fixed (would need an install, e.g. `conda install ffmpeg`).
5. Harmless warnings: duplicate `AVFFrameReceiver` class (cv2 and av both bundle libavdevice), `pkg_resources` deprecation, missing `task_description`.

## Notes for Step 2

- **20 episodes is noisy:** ±~17–21 pp at 95% confidence. Differences smaller than that between sweep settings are not distinguishable; consider more episodes or a fixed seed set across settings (seed is 1000 by default, so all runs already share the same initial states).
- Latency is dominated by the denoising loop (~43 ms per UNet step at batch 1), so `num_inference_steps` should scale latency roughly linearly.
