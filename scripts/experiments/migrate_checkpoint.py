"""Run LeRobot's official migrate_policy_normalization.py without patching the source.

The script feeds raw config.json values into the config constructor, so `crop_shape`
arrives as a list ([84, 84]) instead of tuple[int, int] and draccus fails to save it.
This wrapper converts it to a tuple, then runs the unmodified migration main().

Usage:
    python experiments/migrate_checkpoint.py --pretrained-path lerobot/diffusion_pusht \
        --output-dir outputs/checkpoints/diffusion_pusht_migrated
"""

from lerobot.processor import migrate_policy_normalization as mig

_make_policy_config = mig.make_policy_config


def _make_policy_config_with_tuples(policy_type, **kwargs):
    for key in ("crop_shape", "resize_shape"):
        if isinstance(kwargs.get(key), list):
            kwargs[key] = tuple(kwargs[key])
    return _make_policy_config(policy_type, **kwargs)


mig.make_policy_config = _make_policy_config_with_tuples

if __name__ == "__main__":
    mig.main()
