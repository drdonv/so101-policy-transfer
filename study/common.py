"""Shared helpers for the SO-101 transfer study: config, hashing, servo telemetry, thermal waits."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import time
from collections import deque
from pathlib import Path

import yaml

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
STUDY_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = STUDY_DIR / "study_config.yaml"
NAN = float("nan")


def load_config(path: str | Path | None = None) -> dict:
    with open(Path(path or DEFAULT_CONFIG).expanduser()) as f:
        return yaml.safe_load(f)


def output_dir(cfg: dict, dataset_name: str) -> Path:
    d = Path(cfg["output_root"]).expanduser() / dataset_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256_file(path: str | Path | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_hash(pretrained_path: str | Path | None) -> tuple[str | None, str | None]:
    """sha256 of the policy's model.safetensors (local dir, or the Hub cache - no network)."""
    if pretrained_path is None:
        return None, None
    p = Path(str(pretrained_path)).expanduser()
    f = p / "model.safetensors" if p.is_dir() else None
    if f is None or not f.is_file():
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(str(pretrained_path), "model.safetensors")
        f = Path(cached) if isinstance(cached, str) else None
    return (str(f) if f else None), sha256_file(f)


def lerobot_version() -> str:
    return importlib.metadata.version("lerobot")


def read_raw(bus, register: str, retries: int = 2) -> dict[str, float] | None:
    """sync_read one register from every motor, unnormalized. None if the read fails."""
    try:
        return bus.sync_read(register, normalize=False, num_retry=retries)
    except Exception:
        return None


def _median_temps(history) -> dict[str, float]:
    return {j: sorted(h[j] for h in history)[len(history) // 2] for j in history[0]}


def read_temps(bus, n: int = 3) -> dict[str, float] | None:
    """Per-joint median of n quick reads. The bus occasionally returns a corrupted
    temperature (a one-off jump of 20-40 C); the median ignores a single bad read."""
    reads = [r for r in (read_raw(bus, "Present_Temperature") for _ in range(n)) if r is not None]
    return _median_temps(reads) if reads else None


class Telemetry:
    """Extra register reads, done in the control-loop thread through the robot's own bus.

    poll() is called right after each Present_Position read. Load/current every call;
    temperature/voltage every `slow_every_s`. Values are raw register units except voltage (V).
    """

    def __init__(self, bus, enabled: bool, read_load: bool, read_current: bool, slow_every_s: float):
        self.bus = bus
        self.enabled = enabled
        self.read_load = read_load
        self.read_current = read_current
        self.slow_every_s = slow_every_s
        self._last_slow = -math.inf
        self.temps: dict[str, float] = {}  # median of the last 3 readings per joint (C)
        self._temp_hist: deque = deque(maxlen=3)
        self.latest: dict[str, float] = {}
        self.read_errors = 0

    def _put(self, out: dict, prefix: str, vals: dict | None, scale: float = 1.0) -> None:
        if vals is None:
            self.read_errors += 1
        for j in JOINTS:
            out[f"{prefix}_{j}"] = vals[j] * scale if vals is not None else NAN

    def poll(self) -> None:
        out: dict[str, float] = {}
        if self.enabled and self.read_load:
            self._put(out, "load", read_raw(self.bus, "Present_Load"))
        if self.enabled and self.read_current:
            self._put(out, "current", read_raw(self.bus, "Present_Current"))
        now = time.perf_counter()
        if self.enabled and now - self._last_slow >= self.slow_every_s:
            self._last_slow = now
            temps = read_raw(self.bus, "Present_Temperature")
            self._put(out, "temp", temps)
            if temps is not None:  # raw reading is logged; decisions use the median of the last 3
                self._temp_hist.append(dict(temps))
                self.temps = _median_temps(list(self._temp_hist))
            volts = read_raw(self.bus, "Present_Voltage")
            out["voltage_v"] = (sorted(volts.values())[len(volts) // 2] / 10.0) if volts else NAN
        self.latest = out

    @property
    def max_temp(self) -> float:
        return max(self.temps.values()) if self.temps else NAN


def wait_until_cool(bus, max_c: float, print_every_s: float, should_stop) -> dict:
    """Block until every servo is <= max_c. Torque stays as it is. Returns a log record."""
    t0 = time.time()
    temps = read_temps(bus) or {}
    start_max = max(temps.values()) if temps else NAN
    last_print = -math.inf
    while temps and max(temps.values()) > max_c:
        if should_stop():
            break
        if time.time() - last_print >= print_every_s:
            last_print = time.time()
            shown = "  ".join(f"{j}={int(temps[j])}" for j in JOINTS)
            print(f"[thermal] waiting for <= {max_c} C: {shown}", flush=True)
        time.sleep(1.0)
        temps = read_temps(bus) or temps
    end_max = max(temps.values()) if temps else NAN
    return {
        "started_at": t0,
        "waited_s": round(time.time() - t0, 1),
        "target_c": max_c,
        "max_c_start": start_max,
        "max_c_end": end_max,
        "read_ok": bool(temps),
    }
