"""Run one evaluation session (replaces lerobot-record / lerobot-rollout for the study).

Takes the same flags as your lerobot-rollout command, plus:
  --arm-id A|B  --session-id S  --condition-id C  --n-spots N  --pad-width-mm W
  [--check-every 50] [--note "..."] [--overhead-camera top] [--study-config path] [--no-extras]
  [--continuous]   no n press between episodes: reset lasts 5 s (arm goes to rest), then the next starts

Defaults it fills in if you leave them out:
  --dataset.repo_id=local/rollout_eval_<arm>_<condition>_<session>   (LeRobot adds a timestamp)
  --dataset.push_to_hub=false
  --dataset.reset_time_s=600   (the reset phase ends when you press n; 5 with --continuous)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_strategy  # noqa: E402,F401  (registers --strategy.type=study_episodic)

STUDY_FLAGS = {
    "--arm-id": "arm_id",
    "--session-id": "session_id",
    "--condition-id": "condition_id",
    "--n-spots": "n_spots",
    "--pad-width-mm": "pad_width_mm",
    "--check-every": "check_every",
    "--note": "note",
    "--overhead-camera": "overhead_camera",
    "--study-config": "study_config",
}


def translate(argv: list[str]) -> list[str]:
    out, vals, i = [], {}, 0
    while i < len(argv):
        a = argv[i]
        key, _, val = a.partition("=")
        if key in STUDY_FLAGS:
            if not val:
                i += 1
                val = argv[i]
            vals[STUDY_FLAGS[key]] = val
        elif a == "--no-extras":
            vals["log_extras"] = "false"
        elif a == "--continuous":
            vals["continuous"] = "true"
        elif key == "--strategy.type":
            pass  # always study_episodic
        else:
            out.append(a)
        i += 1
    for k in ("arm_id", "session_id", "condition_id"):
        if k not in vals:
            sys.exit(f"run_session: missing --{k.replace('_', '-')}")
    out.append("--strategy.type=study_episodic")
    out += [f"--strategy.{k}={v}" for k, v in vals.items()]
    given = {a.partition("=")[0] for a in out}
    if "--dataset.repo_id" not in given:
        out.append(f"--dataset.repo_id=local/rollout_eval_{vals['arm_id']}_{vals['condition_id']}_{vals['session_id']}")
    if "--dataset.push_to_hub" not in given:
        out.append("--dataset.push_to_hub=false")
    if "--dataset.reset_time_s" not in given:
        out.append(f"--dataset.reset_time_s={5 if 'continuous' in vals else 600}")
    return out


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *translate(sys.argv[1:])]
    from lerobot.scripts.lerobot_rollout import main

    main()
