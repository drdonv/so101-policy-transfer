#!/usr/bin/env python3
"""Offline check for a trained LeRobot policy: no robot needed.

Feeds recorded demo frames to the policy and compares, joint by joint, what you
actually did (gray line) with the moves the policy plans from those same frames
(colored segments). On the arm, ACT plans a chunk of moves at a time and runs it,
so this draws one plan per chunk, the same way.

Run it in Colab after training (same notebook, so the dataset and model download fast):

  !python offline_check.py --policy {HF_USER}/act_so101_pilot --dataset {HF_USER}/so101_act_pilot --episodes 0 1

On a Mac (from the folder with this file, lerobot env active):

  python offline_check.py --policy YOUR_HF_USERNAME/act_so101_pilot \
      --dataset local/so101_act_pilot --root ~/.cache/huggingface/lerobot/local/so101_act_pilot --episodes 0 1

Important: demos the policy trained on will look good almost no matter what, so a good
result there only shows training worked. The real offline test is demos it has never seen,
for example new demos you record before retraining.
"""

import argparse
import sys
from pathlib import Path

try:
    import matplotlib
except ImportError:
    sys.exit("matplotlib is missing. Run `pip install matplotlib`, then try again.")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare a trained policy's planned moves with recorded demos.")
    ap.add_argument("--policy", required=True, help="model on the Hub (user/name) or a local pretrained_model folder")
    ap.add_argument("--dataset", required=True, help="dataset repo id, e.g. user/so101_act_pilot or local/so101_act_pilot")
    ap.add_argument("--root", default=None, help="local dataset folder (only for datasets that aren't on the Hub)")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0, 1], help="demo numbers to check (default: 0 1)")
    ap.add_argument("--out", default="offline_check", help="folder for the plots")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    args = ap.parse_args()

    device = pick_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load the policy and the processors it was trained with ----
    print(f"Loading policy {args.policy} on {device} ...")
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=args.policy,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    stride = int(getattr(cfg, "n_action_steps", 1) or 1)  # how many moves the arm runs per plan

    summary = []
    for ep in args.episodes:
        ds = LeRobotDataset(args.dataset, root=args.root, episodes=[ep])
        n = len(ds)
        if n == 0:
            print(f"Demo {ep}: no frames found, skipping.")
            continue
        names = list(ds.meta.features["action"].get("names") or [])
        recorded = np.stack([to_numpy(ds[i]["action"]) for i in range(n)])  # (frames, joints)
        if not names:
            names = [f"joint {j}" for j in range(recorded.shape[1])]

        plans = []  # (start_frame, planned moves)
        for t in range(0, n, stride):
            frame = ds[t]
            obs = {k: v for k, v in frame.items() if k.startswith("observation.")}
            obs["task"] = frame.get("task", "")
            with torch.inference_mode():
                batch = preprocessor(obs)
                chunk = policy.predict_action_chunk(batch)[:, :stride]
                chunk = postprocessor(chunk)
            plan = to_numpy(chunk).reshape(-1, recorded.shape[1])
            plans.append((t, plan[: n - t]))

        # Error of each plan against what you actually did over the same frames.
        err_sum = np.zeros(recorded.shape[1])
        count = 0
        for t, plan in plans:
            err_sum += np.abs(plan - recorded[t : t + len(plan)]).sum(axis=0)
            count += len(plan)
        mae = err_sum / max(count, 1)
        motion = recorded.max(axis=0) - recorded.min(axis=0)

        # ---- Plot ----
        fig, axes = plt.subplots(len(names), 1, figsize=(10, 2.0 * len(names)), sharex=True)
        axes = np.atleast_1d(axes)
        frames = np.arange(n)
        for j, ax in enumerate(axes):
            ax.plot(frames, recorded[:, j], color="0.55", linewidth=2.2, label="what you did")
            for k, (t, plan) in enumerate(plans):
                ax.plot(np.arange(t, t + len(plan)), plan[:, j], color="C1", linewidth=1.4,
                        label="policy's plan" if k == 0 else None)
                ax.plot([t], [plan[0, j]], "o", color="C1", markersize=3)
            ax.set_ylabel(names[j].replace(".pos", ""), fontsize=9)
            ax.grid(alpha=0.3)
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].set_title(f"Demo {ep}: recorded moves (gray) vs policy plans (orange), one plan every {stride} frames")
        axes[-1].set_xlabel(f"frame (at {ds.meta.fps} fps)")
        fig.tight_layout()
        path = out_dir / f"demo_{ep:03d}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)

        # Joints that barely moved in this demo get no percentage (it would blow up).
        moved = motion > 0.05 * max(motion.max(), 1e-6)
        print(f"\nDemo {ep}: {n} frames, plot saved to {path}")
        print(f"  {'joint':<16}{'avg error':>10}{'joint moved':>13}{'error/moved':>13}")
        for name, e, m, ok in zip(names, mae, motion, moved):
            pct = f"{100 * e / m:>12.0f}%" if ok else f"{'barely moved':>13}"
            print(f"  {name.replace('.pos', ''):<16}{e:>10.2f}{m:>13.2f}{pct}")
        summary.append((ep, float(np.mean(100 * mae[moved] / motion[moved]))))

    if summary:
        print("\nOverall (average error as a share of how far each joint moved):")
        for ep, pct in summary:
            print(f"  demo {ep}: {pct:.0f}%")
        print("\nRough guide: on demos it trained on, orange should hug gray (low teens % or less).")
        print("Flat or wandering orange lines, or big %, mean training went wrong. Send the plots.")


if __name__ == "__main__":
    main()
