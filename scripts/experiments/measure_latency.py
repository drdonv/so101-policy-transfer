"""Time one full Diffusion Policy inference (complete denoising pass -> action chunk) on PushT.

Builds a single PushT observation with the same env / processor pipeline as lerobot-eval, then
times `select_action`. `policy.reset()` is called before every call so the action queue is empty
and each call runs the full reverse-diffusion loop (otherwise only 1 in n_action_steps calls would).
Preprocessing is done once outside the timer; only `select_action` is timed.

Usage:
    python experiments/measure_latency.py --policy-path outputs/checkpoints/diffusion_pusht_migrated \
        [--num-inference-steps N] [--n-action-steps N] [--out experiments/results/latency.json]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import PushtEnv
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.utils.random_utils import set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy-path", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--n-action-steps", type=int, default=None)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    set_seed(args.seed)
    overrides = [f"--device={args.device}"]
    if args.num_inference_steps is not None:
        overrides.append(f"--num_inference_steps={args.num_inference_steps}")
    if args.n_action_steps is not None:
        overrides.append(f"--n_action_steps={args.n_action_steps}")
    cfg = PreTrainedConfig.from_pretrained(args.policy_path, cli_overrides=overrides)
    cfg.pretrained_path = Path(args.policy_path)

    env_cfg = PushtEnv()
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    env = next(iter(next(iter(envs.values())).values()))

    policy = make_policy(cfg=cfg, env_cfg=env_cfg)
    policy.eval()
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=cfg.pretrained_path,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)}},
    )
    env_preprocessor, _ = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)

    obs, _ = env.reset(seed=args.seed)
    obs = preprocess_observation(obs)
    obs["task"] = [""]
    obs = preprocessor(env_preprocessor(obs))

    def one_call():
        policy.reset()
        batch = dict(obs)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            action = policy.select_action(batch)
        torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1000, action

    for _ in range(args.warmup):
        one_call()
    times = []
    for _ in range(args.iters):
        ms, action = one_call()
        times.append(ms)
    env.close()

    times = np.array(times)
    result = {
        "policy_path": args.policy_path,
        "device": str(policy.config.device),
        "num_inference_steps": policy.diffusion.num_inference_steps,
        "n_action_steps": policy.config.n_action_steps,
        "batch_size": 1,
        "warmup": args.warmup,
        "iters": args.iters,
        "mean_ms": float(times.mean()),
        "p90_ms": float(np.percentile(times, 90)),
        "min_ms": float(times.min()),
        "max_ms": float(times.max()),
        "action_shape": list(action.shape),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
