"""Run lerobot-eval unchanged, except render a video for every episode instead of the first 10.

lerobot_eval.py hardcodes `max_episodes_rendered = 10`. This wrapper replaces the module-level
`eval_policy_all` with one that forces `max_episodes_rendered` to n_episodes, then calls the normal
CLI entry point. Rendering does not touch the torch RNG, so outcomes match a plain lerobot-eval run.

Usage: same flags as lerobot-eval, e.g.
    python experiments/eval_all_videos.py --policy.path=... --env.type=pusht --eval.n_episodes=100 ...
"""

from lerobot.scripts import lerobot_eval

_eval_policy_all = lerobot_eval.eval_policy_all


def _eval_policy_all_render_all(*args, **kwargs):
    if kwargs.get("max_episodes_rendered", 0) > 0:
        kwargs["max_episodes_rendered"] = kwargs["n_episodes"]
    return _eval_policy_all(*args, **kwargs)


lerobot_eval.eval_policy_all = _eval_policy_all_render_all

if __name__ == "__main__":
    lerobot_eval.main()
