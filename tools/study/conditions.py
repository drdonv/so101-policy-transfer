"""Apply and restore study conditions on an SO-101 follower.

Calibration error (offset_deg):
    Behaves like a real miscalibration: the arm is physically off, but its readout looks normal.
    - command sent to the servo  = policy command + offset
    - position the policy sees   = raw measured position - offset
    Units: with `use_degrees=True` (LeRobot default, and what your datasets use) body joints are
    already in degrees (360/4095 deg per tick), so the offset is added as-is - no conversion.
    LeRobot truncates commands to whole ticks (~0.088 deg). Offsets on the gripper (0-100 range)
    are refused, as are robots running in -100..100 mode.

Stiffness (p_gain_scale):
    P_Coefficient is written exactly as SOFollower.configure() does: torque disabled on that
    motor, write, torque re-enabled. Only done with the arm at rest (right after connect and
    at teardown). The new value is never above the original. Original values are read back
    after restore.
    Persistence: P_Coefficient is in the servo's EPROM block and LeRobot writes it with Lock=0,
    which per Feetech's docs saves it to flash (survives power cycles) - NOT verified here. Every
    LeRobot connect rewrites robot.position_p_coefficient (default 16), so a crash cannot leave a
    soft arm for LeRobot, only for scripts that skip configure().
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.motors import MotorNormMode

from common import JOINTS


@dataclass
class Condition:
    condition_id: str
    arm: str
    offset_deg: dict[str, float] = field(default_factory=dict)
    p_gain_scale: dict[str, float] = field(default_factory=dict)
    label_only: bool = False
    note: str = ""


def get_condition(cfg: dict, condition_id: str, note: str = "") -> Condition:
    conds = cfg["conditions"]
    if condition_id not in conds:
        raise ValueError(f"Unknown condition '{condition_id}'. Known: {sorted(conds)}")
    c = conds[condition_id]
    if not c.get("enabled", True):
        raise ValueError(f"Condition '{condition_id}' is disabled in the config (enabled: false).")
    cond = Condition(
        condition_id=condition_id,
        arm=c["arm"],
        offset_deg={k: float(v) for k, v in (c.get("offset_deg") or {}).items()},
        p_gain_scale={k: float(v) for k, v in (c.get("p_gain_scale") or {}).items()},
        label_only=bool(c.get("label_only", False)),
        note=note,
    )
    max_off = float(cfg["safety"]["max_offset_deg"])
    for j, v in cond.offset_deg.items():
        if j not in JOINTS or j == "gripper":
            raise ValueError(f"offset_deg: '{j}' is not an allowed joint")
        if abs(v) > max_off:
            raise ValueError(f"offset_deg[{j}]={v} exceeds the {max_off} deg safety limit")
    for j, s in cond.p_gain_scale.items():
        if j not in JOINTS:
            raise ValueError(f"p_gain_scale: unknown joint '{j}'")
        if not 0 < s <= 1:
            raise ValueError(f"p_gain_scale[{j}]={s} must be in (0, 1] - gains are never raised")
    if cond.label_only and not note:
        raise ValueError(f"'{condition_id}' is label-only: describe the physical change with --note")
    return cond


class Stiffness:
    """Lower P_Coefficient on some joints; restore and verify on exit."""

    def __init__(self, scale: dict[str, float]):
        self.scale = scale
        self.original: dict[str, int] = {}
        self.applied: dict[str, int] = {}

    def apply(self, bus, default_p: int) -> dict:
        # Read P for every joint (also when nothing changes) so each trial logs p_gain_j.
        self.original = self.readback(bus)
        for j, s in self.scale.items():
            ceiling = min(self.original[j], default_p)
            new = max(1, min(ceiling, round(self.original[j] * s)))
            with bus.torque_disabled(j):
                bus.write("P_Coefficient", j, new)
            got = int(bus.read("P_Coefficient", j, normalize=False))
            if got != new:
                raise RuntimeError(f"P_Coefficient readback on {j}: wrote {new}, read {got}")
            self.applied[j] = new
        return {"before": dict(self.original), "during": self.readback(bus)}

    def restore(self, bus) -> dict:
        if not self.applied:
            return {}
        for j in self.applied:
            with bus.torque_disabled(j):
                bus.write("P_Coefficient", j, self.original[j])
        after = self.readback(bus)
        bad = {j: after[j] for j in self.applied if after[j] != self.original[j]}
        if bad:
            raise RuntimeError(f"P_Coefficient restore FAILED (expected {self.original}): {bad}")
        self.applied = {}
        return {"after": after}

    @staticmethod
    def readback(bus) -> dict[str, int]:
        return {j: int(bus.read("P_Coefficient", j, normalize=False)) for j in JOINTS}

    @property
    def p_gain(self) -> dict[str, int]:
        """P gain in effect per joint (for trial metadata)."""
        return {**self.original, **self.applied}


class ConditionedRobot:
    """Proxy around the real robot: applies the calibration offset and polls telemetry.

    Installed inside LeRobot's ThreadSafeRobot, so every call still goes through its lock and
    the same thread. Everything not overridden is forwarded to the real robot.
    """

    def __init__(self, robot, offset_deg: dict[str, float], telemetry):
        for j in offset_deg:
            if robot.bus.motors[j].norm_mode is not MotorNormMode.DEGREES:
                raise ValueError(f"offset on {j} needs use_degrees=True (joint is not in degrees)")
        self._robot = robot
        self._off = {f"{j}.pos": v for j, v in offset_deg.items()}
        self.telemetry = telemetry
        self.last_raw_pos: dict[str, float] = {}
        self.last_seen_pos: dict[str, float] = {}
        self.last_sent: dict[str, float] = {}  # what actually went to the servos (after clip + offset)

    def __getattr__(self, name):
        return getattr(self._robot, name)

    def to_policy_frame(self, pos: dict[str, float]) -> dict[str, float]:
        return {k: v - self._off.get(k, 0.0) for k, v in pos.items()}

    def get_observation(self):
        obs = self._robot.get_observation()
        self.last_raw_pos = {k: v for k, v in obs.items() if k.endswith(".pos")}
        for k, off in self._off.items():
            obs[k] = obs[k] - off
        self.last_seen_pos = {k: obs[k] for k in self.last_raw_pos}
        self.telemetry.poll()
        return obs

    def send_action(self, action):
        shifted = {k: v + self._off.get(k, 0.0) for k, v in action.items()}
        sent = self._robot.send_action(shifted)
        self.last_sent = dict(sent)
        return self.to_policy_frame(sent)
