#!/usr/bin/env bash
# Rollout of the Nov 18 policy (act_so101_saronic_wristcam_25_eps, ~88% success then).
# Run from the repo root with the lerobot conda env active:  bash rollout_old.sh
set -e
FOLLOWER_PORT=${FOLLOWER_PORT:-/dev/tty.usbmodem5B3E0891431}

lerobot-rollout \
  --strategy.type=episodic \
  --policy.path=drdonv/act_so101_saronic_wristcam_25_eps \
  --policy.n_action_steps=50 \
  --device=mps \
  --robot.type=so101_follower \
  --robot.port="$FOLLOWER_PORT" \
  --robot.id=arm_a_follower \
  --robot.cameras="{ top: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --dataset.repo_id=local/rollout_so101_saronic_wristcam_25_eps_$(date +%Y%m%d_%H%M%S) \
  --dataset.num_episodes=10 \
  --dataset.episode_time_s=15 \
  --dataset.reset_time_s=4 \
  --dataset.single_task="Pick up the object and place it in the target zone" \
  --dataset.push_to_hub=false \
  --display_data=true
