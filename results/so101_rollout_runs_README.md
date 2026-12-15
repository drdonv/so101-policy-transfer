---
tags:
- LeRobot
- so101
- robotics
---

# SO-101 rollout runs (two-arm policy-transfer study)

Policy evaluation rollouts of an ACT policy that picks up a die and places it on a white target pad,
recorded for a study of whether a policy trained on one SO-101 arm performs differently on
other arms built to the same spec. This upload contains **arm A baseline (A_base)** sessions only.

- Policy: `drdonv/act_so101_saronic_yellow_32eps_armup_ending`
  (snapshot `9309d0b895693ddf38dbfe46663eb737db86af98`; model sha256 in each `session_log.json`)
- Arm A: SO-101 follower, calibration id `saronic_follower`
- Cameras: `top` (overhead, directly above the pad) and `wrist`, 640x480 @ 30 fps
- Recorded with `tools/study/run_session.py` (LeRobot 0.6.2 `lerobot-rollout` + a logging strategy)

## Layout

```
arm_A/
  s01/                      50 episodes
    dataset/                LeRobot v3.0 dataset (videos, observation.state, action)
    study/                  extra logging (see below)
  s02/                      54 episodes, recorded as two runs
    part1/ dataset/ study/  19 episodes
    part2/ dataset/ study/  35 episodes
```

## Loading

The datasets are in subfolders, so download first and point LeRobot at a folder:

```python
from huggingface_hub import snapshot_download
from lerobot.datasets import LeRobotDataset

root = snapshot_download("drdonv/so101_rollout_runs", repo_type="dataset")
ds = LeRobotDataset("local/arm_A_s01", root=f"{root}/arm_A/s01/dataset")
```

## `study/` contents

| File | Contents |
|---|---|
| `sidecar/episode_NNN.parquet` | one row per dataset frame, keyed by `episode_index`, `frame_index` (rows match the dataset exactly) |
| `photos/epNNN_start.png` | overhead frame at the start of each episode |
| `photos/epNNN_after.png` | overhead photo after the die settled (used for scoring) |
| `reference/ref_*.png` | empty-pad reference frames (`ref_r1_*` = taken when the session was resumed) |
| `outcomes.csv` | per-episode placement score |
| `overlays/` | scoring overlays: die on pad green, off pad red, pad outline white |
| `session_log.json` | session metadata, per-episode summaries, thermal events, hashes |

Sidecar columns (`<j>` = shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper):

| Column | Meaning | Units |
|---|---|---|
| `wall_time`, `loop_dt_ms` | clock time; time since previous frame | Unix s; ms |
| `cmd_sent_<j>` | command actually sent to the servo | degrees (gripper 0-100) |
| `pos_raw_<j>` | measured position | degrees (gripper 0-100) |
| `pos_seen_<j>` | position shown to the policy (= raw for A_base) | degrees (gripper 0-100) |
| `load_<j>` | Present_Load, signed | raw register (~0.1% of max torque; sign convention not yet verified) |
| `current_<j>` | Present_Current | raw counts (scale not yet verified, ~6.5 mA/count per Feetech docs) |
| `temp_<j>` | Present_Temperature, ~1 Hz (NaN on other frames) | deg C |
| `voltage_v` | median supply voltage across servos, ~1 Hz | V |

`outcomes.csv`: `dx_px`, `dy_px`, `miss_px` (die center minus pad center; +x = image right,
+y = image up), `rot_deg`, `overhang_pct` (share of die area off the paper), `success`
(1 = at most 50% of the die off the pad, 0 = fail, NaN = photo unusable), `photo_ok`,
`die_off_target_area` (die not visible on paper/tape = landed on the table = fail),
`pad_width_px`. Distances are in pixels; no mm calibration.

## Known issues - read before analysis

- **Start pose differs in s01 episodes 0-31:** the gripper started nearly closed (~11) instead of
  open (~37, as in s01 32-49 and all of s02; training demos start ~50). Success was lower in that
  block (77% vs 93-100%). Analyze it separately or exclude it.
- **Episode time limit:** s01 used 25 s, s02 used 50 s. About half of s01 episodes 0-31 hit the
  25 s limit; all s01 failures were timeouts.
- **s01 episode 14** was ended early by a false thermal abort (one corrupted 69 C reading); it is
  flagged `thermal_abort` in the session log. Servos actually stayed at 26-31 C throughout.
- **Temperature glitches:** occasional one-off corrupted readings (jumps of 15-40 C for a single
  sample) remain in the raw `temp_<j>` columns. Filter single-sample spikes.
- **Scoring limits:** the die is about as dark as the table, so it is only visible on the white
  paper or tape border. The die's top face sits ~2 cm above the table, so there is small parallax.
- **Arm checks** (backlash, repeatability, tracking) were not run for these sessions.
