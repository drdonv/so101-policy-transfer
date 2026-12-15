# Cross-arm policy transfer on low-cost SO-101 arms

Cal Poly CSC senior project. An ACT pick-and-place policy is trained on one SO-101 arm (arm A), then run unchanged on a second SO-101 built from the same design (arm B). This repo holds the study code, calibration files, per-session results and figures. Models and datasets live on Hugging Face (links below).

## Results

| Condition | Success | 95% Wilson interval |
|---|---|---|
| Arm A, all sessions | 143/156 = 92% | 86–95% |
| Arm B, standard calibration | 1/47 = 2% | 0.4–11% |
| Arm B, tuned calibration, final session | 40/46 = 87% | 74–94% |
| Arm A, die at usual start spot | 64/69 = 93% | 84–97% |
| Arm B (tuned), die at usual start spot | 46/51 = 90% | 79–96% |
| Arm A, die away from usual spot | 79/87 = 91% | 83–95% |
| Arm B (tuned), die away from usual spot | 26/45 = 58% | 43–71% |

- Run unchanged, the policy almost never works on arm B.
- Tuning arm B's calibration (shoulder lift about 12°, wrist flex about 6°) and re-mounting its wrist camera brings arm B to arm A's level at the usual start spot.
- Away from that spot, arm B drops to 58% while arm A holds at 91% (Fisher exact p < 0.001). Right of the usual spot: arm A 8/10, arm B 0/8 (p = 0.001).

"Usual spot" means the die's start center lies within 30 px of the spot used in the training demonstrations, in the overhead image. Success means at most 50% of the die hangs off the target pad in the after-photo.

![Start-position grid](figures/start_position_grid_v2.png)

## Hugging Face

**Policy used in the study**
- [drdonv/act_so101_saronic_yellow_32eps_armup_ending](https://huggingface.co/drdonv/act_so101_saronic_yellow_32eps_armup_ending): ACT, trained on arm A.
- Training data: [drdonv/so101_saronic_yellow_32eps_armup_ending](https://huggingface.co/datasets/drdonv/so101_saronic_yellow_32eps_armup_ending) (32 teleoperated demonstrations).

**Earlier models** (pilot runs and ablations leading up to the study)

| Model | Dataset |
|---|---|
| [act_so101_pilot](https://huggingface.co/drdonv/act_so101_pilot) | [so101_act_pilot](https://huggingface.co/datasets/drdonv/so101_act_pilot) |
| [act_so101_aug](https://huggingface.co/drdonv/act_so101_aug) | [so101_act_pilot](https://huggingface.co/datasets/drdonv/so101_act_pilot) |
| [act_so101_die_varpos_25_eps](https://huggingface.co/drdonv/act_so101_die_varpos_25_eps), [act_so101_die_varpos_50_eps](https://huggingface.co/drdonv/act_so101_die_varpos_50_eps) | [so101_die_varpos](https://huggingface.co/datasets/drdonv/so101_die_varpos) |
| [act_so101_die_varpos_wristcam2](https://huggingface.co/drdonv/act_so101_die_varpos_wristcam2) | [so101_die_varpos_wristcam2](https://huggingface.co/datasets/drdonv/so101_die_varpos_wristcam2) |
| [act_so101_saronic_wristcam_25_eps](https://huggingface.co/drdonv/act_so101_saronic_wristcam_25_eps), [act_so101_saronic_wristcam_50_eps](https://huggingface.co/drdonv/act_so101_saronic_wristcam_50_eps) | [so101_saronic_wristcam](https://huggingface.co/datasets/drdonv/so101_saronic_wristcam), [_25_eps](https://huggingface.co/datasets/drdonv/so101_saronic_wristcam_25_eps), [_50_eps](https://huggingface.co/datasets/drdonv/so101_saronic_wristcam_50_eps) |
| [act_so101_saronic_yellow](https://huggingface.co/drdonv/act_so101_saronic_yellow) | [so101_saronic_yellow](https://huggingface.co/datasets/drdonv/so101_saronic_yellow) |
| [act_saronic_wristcam_yellow_50_eps](https://huggingface.co/drdonv/act_saronic_wristcam_yellow_50_eps) | [saronic_wristcam_yellow_50_eps](https://huggingface.co/datasets/drdonv/saronic_wristcam_yellow_50_eps) |

## Repository layout

| Path | Contents |
|---|---|
| `study/` | Study harness. `run_session.py` wraps `lerobot-rollout`, logs every frame (commanded and measured joints, load, current, temperature, voltage), and takes start and after photos. `score_outcomes.py` and `vision.py` score the after-photos. `conditions.py` and `study_config*.yaml` define each test condition. |
| `calibration/` | LeRobot calibration files. `arm_a/saronic_follower.json` is arm A. `arm_b/arm_b_follower.json` is arm B's standard calibration, and `arm_b/arm_b_follower_fit_pan0_up1p5.json` is the final tuned file. The other `arm_b_follower_fit*` files are intermediate tuning steps. |
| `results/sessions/` | One folder per study session: `outcomes.csv` (automatic scores) and `session_log.json` (checkpoint and calibration hashes, settings, thermal events). |
| `results/start_positions.csv` | Die start position for every scored episode (overhead image px), with outcome. Final success labels after manual review. |
| `results/sweeps/` | Offline evaluation and latency sweeps from the pilot stage. |
| `figures/` | Figures used in the report. |
| `scripts/` | Data audits, offline checks, sweep and video scripts from earlier stages. |

## Running the study

The code runs inside a [LeRobot](https://github.com/huggingface/lerobot) checkout (version 0.6.2, commit `8c894413`). Copy `study/` to `tools/study/` in that checkout, then run from its root, for example on arm A:

```bash
python tools/study/run_session.py --arm-id A --session-id s01 --condition-id A_base --n-spots 1 \
  --policy.path=drdonv/act_so101_saronic_yellow_32eps_armup_ending --policy.n_action_steps=50 --device=mps \
  --robot.type=so101_follower --robot.port=<PORT> --robot.id=saronic_follower \
  --robot.cameras="{ top: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --dataset.num_episodes=50 --dataset.episode_time_s=50 \
  --dataset.single_task="Pick up the object and place it in the target zone"
```

Score a session:

```bash
python tools/study/score_outcomes.py ~/.cache/huggingface/lerobot/study/<session_folder>
```

## Notes on the data

- `outcomes.csv` holds the automatic scores. Final labels in `results/start_positions.csv` and the report come from checking each photo by hand; where the scorer could not score a photo (arm in view, tipped die), the manual label decides.
- Arm A's first s01 folder and arm B's s01, s04 and standard-calibration sessions re-planned every 100 steps; all other sessions used 50 (`--policy.n_action_steps`). Arm B still failed every start right of the usual spot at 50, so the main finding does not depend on this.
- Arm A's `s04_20261215_113336` and `_114524` folders are earlier attempts that are not counted; `_114812` is the scored off-spot session.
- Calibration sessions `A_calfile*` test arm A with deliberately shifted calibration files.
- Raw videos and per-frame logs are not in this repo because of their size.
