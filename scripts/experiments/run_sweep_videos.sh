#!/usr/bin/env bash
# Re-run the Step 2 sweep with a video for every episode (all 100 per setting).
# Same settings/seeds as run_sweep.sh, so outcomes should match outputs/eval/sweep_ep100 exactly.
# Skips settings already completed; safe to re-run after an interruption.
# Usage (from repo root): caffeinate -i bash experiments/run_sweep_videos.sh
set -uo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
conda activate pusht
cd ~/Calpoly-CSC/lerobot

CKPT=outputs/checkpoints/diffusion_pusht_migrated
OUT=outputs/eval/sweep_ep100_videos
mkdir -p "$OUT"

for STEPS in 100 50 25 10 5; do
    DIR="$OUT/steps$STEPS"
    if [ -f "$DIR/eval_info.json" ]; then
        echo "[$(date +%H:%M:%S)] steps=$STEPS already done, skipping"
        continue
    fi
    echo "[$(date +%H:%M:%S)] steps=$STEPS eval start"
    rm -rf "$DIR"
    python experiments/eval_all_videos.py --policy.path=$CKPT --env.type=pusht --policy.device=mps \
        --policy.num_inference_steps=$STEPS --eval.n_episodes=100 \
        --eval.use_async_envs=false --output_dir="$DIR" > "$OUT/steps$STEPS.log" 2>&1
    echo "[$(date +%H:%M:%S)] steps=$STEPS eval exit=$? videos=$(ls "$DIR/videos/pusht_0" 2>/dev/null | wc -l | tr -d ' ')"
done
echo "[$(date +%H:%M:%S)] sweep done"
