#!/usr/bin/env bash
# Step 2 sweep: num_inference_steps in {100, 50, 25, 10, 5}, 100 episodes each, n_action_steps=8 (default).
# Skips any setting whose eval_info.json already exists, so it is safe to re-run after an interruption.
# Usage (from repo root): caffeinate -i bash experiments/run_sweep.sh
set -uo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
conda activate pusht
cd ~/Calpoly-CSC/lerobot

CKPT=outputs/checkpoints/diffusion_pusht_migrated
OUT=outputs/eval/sweep_ep100
mkdir -p "$OUT" experiments/results/sweep_ep100

for STEPS in 100 50 25 10 5; do
    DIR="$OUT/steps$STEPS"
    if [ -f "$DIR/eval_info.json" ]; then
        echo "[$(date +%H:%M:%S)] steps=$STEPS already done, skipping eval"
    else
        echo "[$(date +%H:%M:%S)] steps=$STEPS eval start"
        rm -rf "$DIR"
        lerobot-eval --policy.path=$CKPT --env.type=pusht --policy.device=mps \
            --policy.num_inference_steps=$STEPS --eval.n_episodes=100 \
            --eval.use_async_envs=false --output_dir="$DIR" > "$OUT/steps$STEPS.log" 2>&1
        echo "[$(date +%H:%M:%S)] steps=$STEPS eval exit=$?"
    fi
    LAT=experiments/results/sweep_ep100/latency_steps$STEPS.json
    if [ ! -f "$LAT" ]; then
        python experiments/measure_latency.py --policy-path $CKPT --num-inference-steps $STEPS \
            --out "$LAT" > "$OUT/latency_steps$STEPS.log" 2>&1
        echo "[$(date +%H:%M:%S)] steps=$STEPS latency exit=$?"
    fi
done
echo "[$(date +%H:%M:%S)] sweep done"
