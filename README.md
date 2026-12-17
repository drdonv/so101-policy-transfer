# SO-101 policy transfer

Code and data for my Cal Poly CSC senior project. I trained an ACT pick-and-place policy on one SO-101 arm (arm A) and ran it with no changes on a second SO-101 I built from the same design (arm B), to see how well a policy carries over between two "identical" low-cost arms.

The task: pick up a die and put it on a paper pad. An episode counts as a success if no more than half of the die hangs off the pad in the after-photo.

## Results

| Condition | Success | 95% Wilson interval |
|---|---|---|
| Arm A, all sessions | 143/156 = 92% | 86-95% |
| Arm B, default calibration | 1/47 = 2% | 0.4-11% |
| Arm B, tuned calibration (final session) | 40/46 = 87% | 74-94% |
| Arm A, die at the usual spot | 64/69 = 93% | 84-97% |
| Arm B (tuned), die at the usual spot | 46/51 = 90% | 79-96% |
| Arm A, die away from the usual spot | 79/87 = 91% | 83-95% |
| Arm B (tuned), die away from the usual spot | 26/45 = 58% | 43-71% |

With the default calibration the policy basically doesn't work on arm B. After I tuned arm B's calibration (shoulder lift about 12°, wrist flex about 6°) and remounted its wrist camera, arm B matched arm A when the die started where it did in the training demos. Once the die was moved away from that spot, arm B fell to 58% while arm A stayed at 91% (Fisher exact, p < 0.001). The biggest gap was to the right of the usual spot, where arm A got 8/10 and arm B got 0/8.

"Usual spot" means the die's starting center is within 30 px of (489, 272) in the overhead camera image, which is where it sat in the training demos.

![Start position grid](figures/start_position_grid_v2.png)

## Models and datasets (Hugging Face)

Policy used for the study: [drdonv/act_so101_saronic_yellow_32eps_armup_ending](https://huggingface.co/drdonv/act_so101_saronic_yellow_32eps_armup_ending)

Trained on: [drdonv/so101_saronic_yellow_32eps_armup_ending](https://huggingface.co/datasets/drdonv/so101_saronic_yellow_32eps_armup_ending) (32 teleop demos recorded on arm A)

Earlier models and datasets from the pilot runs:

| Model | Dataset |
|---|---|
| [act_so101_pilot](https://huggingface.co/drdonv/act_so101_pilot) | [so101_act_pilot](https://huggingface.co/datasets/drdonv/so101_act_pilot) |
| [act_so101_aug](https://huggingface.co/drdonv/act_so101_aug) | [so101_act_pilot](https://huggingface.co/datasets/drdonv/so101_act_pilot) |
| [act_so101_die_varpos_25_eps](https://huggingface.co/drdonv/act_so101_die_varpos_25_eps), [act_so101_die_varpos_50_eps](https://huggingface.co/drdonv/act_so101_die_varpos_50_eps) | [so101_die_varpos](https://huggingface.co/datasets/drdonv/so101_die_varpos) |
| [act_so101_die_varpos_wristcam2](https://huggingface.co/drdonv/act_so101_die_varpos_wristcam2) | [so101_die_varpos_wristcam2](https://huggingface.co/datasets/drdonv/so101_die_varpos_wristcam2) |
| [act_so101_saronic_wristcam_25_eps](https://huggingface.co/drdonv/act_so101_saronic_wristcam_25_eps), [act_so101_saronic_wristcam_50_eps](https://huggingface.co/drdonv/act_so101_saronic_wristcam_50_eps) | [so101_saronic_wristcam](https://huggingface.co/datasets/drdonv/so101_saronic_wristcam), [_25_eps](https://huggingface.co/datasets/drdonv/so101_saronic_wristcam_25_eps), [_50_eps](https://huggingface.co/datasets/drdonv/so101_saronic_wristcam_50_eps) |
| [act_so101_saronic_yellow](https://huggingface.co/drdonv/act_so101_saronic_yellow) | [so101_saronic_yellow](https://huggingface.co/datasets/drdonv/so101_saronic_yellow) |
| [act_saronic_wristcam_yellow_50_eps](https://huggingface.co/drdonv/act_saronic_wristcam_yellow_50_eps) | [saronic_wristcam_yellow_50_eps](https://huggingface.co/datasets/drdonv/saronic_wristcam_yellow_50_eps) |

## What's in here

```
tools/study/       the harness I used to run every session
tools/analysis/    start position finder + stats
calibration/       LeRobot calibration files for both arms and the leader arm
results/           per-session results, photos, per-frame logs, start positions
figures/           figures from the report
scripts/           older scripts from the pilot stage (data checks, sweeps, latency, videos)
```

`tools/study/`
- `run_session.py` wraps `lerobot-rollout`. It logs every frame (commanded and measured joint positions, load, current, temperature, voltage), takes a start photo and an after-photo each episode, and pauses if a servo gets too hot.
- `conditions.py` and `study_config.yaml` define each test condition (which arm, which calibration file, joint offsets, gain scaling).
- `score_outcomes.py` and `vision.py` score the after-photos. They find the pad and the die, then measure the die's offset from the pad, its rotation, and how much of it hangs off.

`tools/analysis/`
- `find_starts.py` finds where the die started in each start photo (diff against the empty-pad reference photos, then take the biggest blob).
- `stats.py` computes the success rates, Wilson intervals and Fisher tests in the table above from `results/start_positions.csv`.

`calibration/`
- `arm_a/saronic_follower.json` is arm A.
- `arm_b/arm_b_follower.json` is arm B's default calibration and `arm_b/arm_b_follower_fit_pan0_up1p5.json` is the final tuned one. The other `fit` files are in-between tuning steps.

`results/sessions/<session>/`
- `outcomes.csv` holds the automatic scores from `score_outcomes.py`.
- `session_log.json` records checkpoint and calibration file hashes, settings and thermal pauses.
- `photos/` has the start and after photos for each episode, and `reference/` has the empty-pad photos.
- `sidecar/` has the per-frame servo logs (one parquet file per episode).

## Running it

Everything runs inside a [LeRobot](https://github.com/huggingface/lerobot) checkout (v0.6.2, commit `8c894413`). Copy `tools/` into the root of that checkout. Then, for example on arm A:

```bash
python tools/study/run_session.py --arm-id A --session-id s01 --condition-id A_base --n-spots 1 \
  --policy.path=drdonv/act_so101_saronic_yellow_32eps_armup_ending --policy.n_action_steps=50 --device=mps \
  --robot.type=so101_follower --robot.port=<PORT> --robot.id=saronic_follower \
  --robot.cameras="{ top: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --dataset.num_episodes=50 --dataset.episode_time_s=50 \
  --dataset.single_task="Pick up the object and place it in the target zone"
```

To score a session, find start positions, or redo the stats:

```bash
python tools/study/score_outcomes.py results/sessions/<session>
python tools/analysis/find_starts.py results/sessions/<session> > starts.csv
python tools/analysis/stats.py
```

The analysis scripts need `opencv-python`, `numpy`, `pandas` and `scipy`.

## Notes on the data

- The final success labels in `results/start_positions.csv` come from me checking every after-photo by hand. `outcomes.csv` is the automatic scorer. On a check of 36 photos the scorer could score, it agreed with my labels on all 36. When the arm was in the way or the die had tipped over, I used my hand label.
- Arm B's default-calibration run (`B_plaincal`, 1/47) isn't in `start_positions.csv` since almost nothing worked there.
- The policy re-plans every `n_action_steps` steps. Arm A's first s01 folder and arm B's s01, s04 and default-calibration sessions used 100; everything else used 50. Arm B still failed every start to the right of the usual spot at 50, so this doesn't change the main result.
- Arm A's `s04_20261215_113246`, `_113336` and `_114524` folders are false starts and aren't counted. `_114812` is the real s04 run.
- The `A_calfile*` sessions test arm A with calibration files I shifted on purpose.
- Photos are stored as JPEG here to keep the repo small (the originals were PNG). Re-scoring the JPEGs gives the same results.
- The start positions in the CSV came from an earlier version of `find_starts.py`, so re-running it can shift some episodes by a few to ~30 px.
- The raw camera videos aren't included because they're too big.
