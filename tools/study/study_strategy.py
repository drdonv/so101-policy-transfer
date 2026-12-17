"""`study_episodic` rollout strategy: LeRobot's episodic rollout + study logging.

Registered through LeRobot's third-party strategy hook (no LeRobot edits). The control loop
is EpisodicStrategy._policy_loop with sidecar logging added next to dataset.add_frame, so
sidecar rows and dataset frames are 1:1 by construction.

Prompts use LeRobot's own key listener: press `n` (or Right arrow) to continue, `q`/Esc to quit.
"""

from __future__ import annotations

import json
import math
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from lerobot.rollout.configs import EpisodicStrategyConfig, RolloutStrategyConfig
from lerobot.rollout.strategies.core import safe_push_to_hub, send_next_action
from lerobot.rollout.strategies.episodic import EpisodicStrategy
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.utils import log_say

from common import (
    DEFAULT_CONFIG,
    JOINTS,
    NAN,
    Telemetry,
    checkpoint_hash,
    lerobot_version,
    load_config,
    output_dir,
    read_temps,
    sha256_file,
    wait_until_cool,
)
from conditions import ConditionedRobot, Stiffness, get_condition
from vision import arm_in_view, median_reference


@RolloutStrategyConfig.register_subclass("study_episodic")
@dataclass
class StudyEpisodicStrategyConfig(EpisodicStrategyConfig):
    arm_id: str = ""
    session_id: str = ""
    condition_id: str = ""
    n_spots: int = 1
    pad_width_mm: float = 0.0
    check_every: int = 50
    note: str = ""
    overhead_camera: str = "top"
    study_config: str = str(DEFAULT_CONFIG)
    log_extras: bool = True  # false = no extra register reads (for the timing comparison)
    continuous: bool = False  # reset ends on its own after reset_time_s (no n press needed)


def _rgb_to_png(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))


class StudyEpisodicStrategy(EpisodicStrategy):
    config: StudyEpisodicStrategyConfig

    # ------------------------------------------------------------------ setup
    def setup(self, ctx) -> None:
        c = self.config
        if not (c.arm_id and c.session_id and c.condition_id):
            raise ValueError("--arm-id, --session-id and --condition-id are required")
        self.scfg = load_config(c.study_config)
        self.cond = get_condition(self.scfg, c.condition_id, c.note)
        if self.cond.arm != c.arm_id:
            raise ValueError(f"Condition {c.condition_id} is for arm {self.cond.arm}, not {c.arm_id}")
        robot = ctx.hardware.robot_wrapper.inner
        expected_id = (self.scfg["arms"].get(c.arm_id) or {}).get("robot_id")
        if expected_id and robot.id != expected_id:
            raise ValueError(f"Arm {c.arm_id} should use --robot.id={expected_id}, got {robot.id}")
        if c.overhead_camera not in robot.cameras:
            raise ValueError(f"No camera named '{c.overhead_camera}' (have {list(robot.cameras)})")

        self.robot, self.bus, self.dataset = robot, robot.bus, ctx.data.dataset
        self.out = output_dir(self.scfg, self.dataset.repo_id.split("/")[-1])
        for sub in ("sidecar", "photos", "reference"):
            (self.out / sub).mkdir(exist_ok=True)
        self.thermal = self.scfg["thermal"]
        self._ep_rows: list[dict] = []
        self._ep_meta: dict = {}
        self._pause_before: dict | None = None
        self.n_saved = 0

        ckpt_file, ckpt_hash = checkpoint_hash(ctx.runtime.cfg.policy.pretrained_path)
        self.log = {
            "arm_id": c.arm_id,
            "session_id": c.session_id,
            "condition_id": c.condition_id,
            "condition": vars(self.cond),
            "robot_id": robot.id,
            "port": robot.config.port,
            "dataset_repo_id": self.dataset.repo_id,
            "dataset_root": str(self.dataset.root),
            "policy_path": str(ctx.runtime.cfg.policy.pretrained_path),
            "checkpoint_file": ckpt_file,
            "checkpoint_sha256": ckpt_hash,
            "calibration_file": str(robot.calibration_fpath),
            "calibration_sha256": sha256_file(robot.calibration_fpath),
            "lerobot_version": lerobot_version(),
            "fps": ctx.runtime.cfg.fps,
            "episode_time_s": ctx.runtime.cfg.dataset.episode_time_s,
            "n_spots": c.n_spots,
            "pad_width_mm": c.pad_width_mm,
            "log_extras": c.log_extras,
            "study_config": self.scfg,
            "started_at": time.time(),
            "stiffness": {},
            "thermal_pauses": [],
            "checks": [],
            "episodes": [],
            "warnings": [],
        }
        # Resume: keep the earlier log (episodes, pauses, checks) and append a "resumes" entry.
        old = self.out / "session_log.json"
        self.resume_index = 0
        if ctx.runtime.cfg.resume and old.is_file():
            prev = json.loads(old.read_text())
            for k in ("episodes", "thermal_pauses", "checks", "warnings"):
                self.log[k] = prev.get(k, []) + self.log[k]
            self.log["started_at"] = prev.get("started_at", self.log["started_at"])
            self.resume_index = len(prev.get("resumes", [])) + 1
            self.log["resumes"] = prev.get("resumes", []) + [
                {"resumed_at": time.time(), "episodes_before": self.dataset.num_episodes,
                 "previous_ended_at": prev.get("ended_at"), "checkpoint_sha256": ckpt_hash,
                 "calibration_sha256": self.log["calibration_sha256"]}
            ]
            if prev.get("checkpoint_sha256") != ckpt_hash:
                self.log["warnings"].append("resume: checkpoint hash differs from the original session")
            self.log.pop("ended_at", None)
        self._write_log()

        # 1) Stiffness - arm is still at rest right after connect, same as LeRobot's configure().
        self.stiff = Stiffness(self.cond.p_gain_scale)
        self.log["stiffness"] = self.stiff.apply(self.bus, robot.config.position_p_coefficient)
        self._write_log()

        # 2) Offset + telemetry proxy, installed inside LeRobot's ThreadSafeRobot.
        lg = self.scfg["logging"]
        self.tele = Telemetry(self.bus, c.log_extras, lg["read_load"], lg["read_current"], lg["slow_every_s"])
        self.proxy = ConditionedRobot(robot, self.cond.offset_deg, self.tele)
        ctx.hardware.robot_wrapper._robot = self.proxy
        if ctx.hardware.initial_position:  # captured raw at connect -> move into the policy frame
            ctx.hardware.initial_position = self.proxy.to_policy_frame(ctx.hardware.initial_position)

        super().setup(ctx)  # inference engine + key listener
        self._ctx = ctx

        # 3) Cold start.
        self._thermal_wait(self.thermal["start_max_c"], "session_start")

        # 4) Empty-pad reference.
        self._prompt("EMPTY-PAD REFERENCE: take the die completely out of the camera view (not just off the pad), "
                     "arm at rest. Press n to capture.")
        cam = robot.cameras[c.overhead_camera]
        refs = []
        for i in range(self.scfg["photos"]["n_reference"]):
            time.sleep(0.2)
            rgb = cam.read_latest()
            refs.append(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR))
            tag = f"r{self.resume_index}_" if self.resume_index else ""  # never overwrite earlier references
            _rgb_to_png(self.out / "reference" / f"ref_{tag}{i:02d}.png", rgb)
        self.ref_bgr = median_reference(refs)

        self._run_check("condition_start")
        self._patch_dataset()
        print(f"\n[study] Place the die {self._spot_text(self.dataset.num_episodes)}. "
              "The first episode starts now.\n", flush=True)
        self._write_log()

    # ------------------------------------------------------------- helpers
    def _spot_text(self, ep: int) -> str:
        n = self.config.n_spots
        return "in the start region" if n <= 1 else f"on start spot {ep % n}"

    def _write_log(self) -> None:
        with open(self.out / "session_log.json", "w") as f:
            json.dump(self.log, f, indent=2, default=str)

    def _stopping(self) -> bool:
        return bool(self._events and self._events["stop_recording"]) or self._ctx_shutdown()

    def _ctx_shutdown(self) -> bool:
        ctx = getattr(self, "_ctx", None)
        return bool(ctx and ctx.runtime.shutdown_event.is_set())

    def _prompt(self, msg: str) -> None:
        """Wait for `n` / Right arrow from LeRobot's key listener (stdin belongs to it)."""
        print(f"\n[study] {msg}", flush=True)
        self._events["exit_early"] = False
        while not self._events["exit_early"]:
            if self._stopping():
                raise KeyboardInterrupt
            time.sleep(0.05)
        self._events["exit_early"] = False

    def _thermal_wait(self, max_c: float, reason: str) -> dict | None:
        temps = read_temps(self.bus)
        if temps is None:
            self.log["warnings"].append(f"{reason}: temperature read failed")
            return None
        if max(temps.values()) <= max_c:
            return None
        rec = wait_until_cool(self.bus, max_c, self.thermal["print_every_s"], self._stopping)
        rec.update(reason=reason, episode_index=self.dataset.num_episodes)
        self.log["thermal_pauses"].append(rec)
        self._write_log()
        return rec

    def _run_check(self, reason: str) -> None:
        try:
            from arm_measurements import run_checks
        except ImportError:
            self.log["checks"].append({"reason": reason, "status": "skipped: arm_measurements.py not built yet",
                                       "trial_count": self.n_saved, "time": time.time()})
            return
        self._prompt(f"Arm check ({reason}): remove the die from the table, then press n.")
        rec = run_checks(self.proxy, self.scfg, arm_id=self.config.arm_id,
                         condition_id=self.config.condition_id, trial_count=self.n_saved,
                         camera=self.config.overhead_camera, should_stop=self._stopping)
        self.log["checks"].append({"reason": reason, "status": "done", **rec})
        self._write_log()

    def _patch_dataset(self) -> None:
        """Hook save/clear so sidecars are written/dropped together with the dataset episode."""
        ds = self.dataset
        orig_save, orig_clear = ds.save_episode, ds.clear_episode_buffer

        def save_episode(*a, **k):
            ep, frames_before = ds.num_episodes, ds.meta.total_frames
            orig_save(*a, **k)  # raises on an empty buffer -> nothing written below
            self._write_sidecar(ep, ds.meta.total_frames - frames_before)
            self.n_saved += 1
            self.log["n_episodes_total"] = ds.num_episodes
            if self.config.check_every and self.n_saved % self.config.check_every == 0:
                self._run_check("periodic")

        def clear_episode_buffer(*a, **k):
            orig_clear(*a, **k)
            self._ep_rows, self._ep_meta = [], {}

        ds.save_episode, ds.clear_episode_buffer = save_episode, clear_episode_buffer

    def _write_sidecar(self, ep: int, n_dataset_frames: int) -> None:
        rows = self._ep_rows
        df = pd.DataFrame(rows)
        df.to_parquet(self.out / "sidecar" / f"episode_{ep:03d}.parquet", index=False)
        dts = df["loop_dt_ms"].dropna().to_numpy() if len(df) else np.array([])
        fps = self.log["fps"]
        late_ms = 1000.0 / fps * (1 + self.scfg["logging"]["late_frame_tolerance"])
        meta = {
            **self._ep_meta,
            "episode_index": ep,
            "n_frames": len(rows),
            "n_dataset_frames": n_dataset_frames,
            "frames_match": len(rows) == n_dataset_frames,
            "loop_dt_mean_ms": float(dts.mean()) if dts.size else NAN,
            "loop_dt_p95_ms": float(np.percentile(dts, 95)) if dts.size else NAN,
            "n_late_frames": int((dts > late_ms).sum()),
            "telemetry_read_errors": self.tele.read_errors,
        }
        if not meta["frames_match"]:
            self.log["warnings"].append(f"episode {ep}: sidecar {len(rows)} rows != dataset {n_dataset_frames}")
        self.log["episodes"].append(meta)
        self._write_log()
        self._ep_rows, self._ep_meta = [], {}

    def _row(self, ep: int, now: float, last_t: float | None) -> dict:
        p = self.proxy
        r = {
            "episode_index": ep,
            "frame_index": len(self._ep_rows),
            "wall_time": time.time(),
            "loop_dt_ms": (now - last_t) * 1000.0 if last_t is not None else NAN,
        }
        for j in JOINTS:
            k = f"{j}.pos"
            r[f"cmd_sent_{j}"] = p.last_sent.get(k, NAN)
            r[f"pos_raw_{j}"] = p.last_raw_pos.get(k, NAN)
            r[f"pos_seen_{j}"] = p.last_seen_pos.get(k, NAN)
        for j in JOINTS:  # NaN when not read on this frame (temps: about once a second)
            for pre in ("load", "current", "temp"):
                r[f"{pre}_{j}"] = self.tele.latest.get(f"{pre}_{j}", NAN)
        r["voltage_v"] = self.tele.latest.get("voltage_v", NAN)
        return r

    # ------------------------------------------------------------ the loop
    def _policy_loop(self, ctx, robot, events, features, timer, control_time_s, dataset, single_task) -> None:
        """Copy of EpisodicStrategy._policy_loop + sidecar row, start photo, thermal abort."""
        interpolator = self._interpolator
        c = self.config
        ep = dataset.num_episodes
        self._ep_rows = []
        self._ep_meta = {
            "started_at": time.time(),
            "start_spot": ep % c.n_spots,
            "offset_deg": {j: self.cond.offset_deg.get(j, 0.0) for j in JOINTS},
            "p_gain": self.stiff.p_gain,
            "thermal_pause_before": self._pause_before,
            "thermal_abort": False,
        }
        self._pause_before = None
        abort_c = self.thermal["abort_at_c"]
        last_t = None
        events["exit_early"] = False  # ignore n presses from before the episode started

        timestamp = 0.0
        start_t = time.perf_counter()
        while timestamp < control_time_s:
            timer.tick(new_cycle=interpolator.needs_new_action())
            if events["exit_early"]:
                events["exit_early"] = False
                break
            if ctx.runtime.shutdown_event.is_set():
                break
            with timer.section("observe"):
                obs = robot.get_observation()
            with timer.section("process_obs"):
                obs_processed = self._process_observation_and_notify(ctx.processors, obs)
            if self._handle_warmup(ctx.runtime.cfg.use_torch_compile, timer):
                continue
            action_dict = send_next_action(obs_processed, obs, ctx, interpolator, timer)
            if action_dict is not None:
                with timer.section("telemetry"):
                    self._log_telemetry(obs_processed, action_dict, ctx.runtime)
                if interpolator.emitted_policy_action:
                    with timer.section("record"):
                        obs_frame = build_dataset_frame(features, obs_processed, prefix=OBS_STR)
                        action_frame = build_dataset_frame(features, action_dict, prefix=ACTION)
                        dataset.add_frame({**obs_frame, **action_frame, "task": single_task})
                        now = time.perf_counter()
                        self._ep_rows.append(self._row(ep, now, last_t))
                        last_t = now
                        if len(self._ep_rows) == 1:
                            _rgb_to_png(self.out / "photos" / f"ep{ep:03d}_start.png", obs[c.overhead_camera])
                    if self.tele.max_temp >= abort_c:  # end early; torque stays ON
                        print(f"\n[study] THERMAL ABORT: a servo reached {self.tele.max_temp} C", flush=True)
                        self._ep_meta["thermal_abort"] = True
                        break
            timer.wait()
            timestamp = time.perf_counter() - start_t

        if not self._ep_rows and not self._stopping():
            # Nothing recorded (e.g. a leftover key press ended it instantly): re-record instead of
            # letting LeRobot try to save an empty episode, which raises.
            print("\n[study] Episode ended before any frame was recorded - it will be re-recorded. "
                  "Press n to start it.", flush=True)
            events["rerecord_episode"] = True
            return
        if not events["rerecord_episode"] and not self._stopping():
            self._after_episode(ctx, ep)

    def _after_episode(self, ctx, ep: int) -> None:
        ph = self.scfg["photos"]
        cam = self.robot.cameras[self.config.overhead_camera]
        time.sleep(ph["settle_s"])  # servos keep holding their last goal
        rgb = cam.read_latest()
        moved = False
        if arm_in_view(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), self.ref_bgr, self.scfg["scoring"]):
            print("[study] arm is over the pad - moving slowly to rest before the photo", flush=True)
            self.return_to_initial_position(ctx.hardware, duration_s=ph["rest_move_s"])
            time.sleep(ph["settle_s"])
            rgb = cam.read_latest()
            moved = True
        _rgb_to_png(self.out / "photos" / f"ep{ep:03d}_after.png", rgb)
        self._ep_meta["moved_to_rest_before_photo"] = moved

        temps = read_temps(self.bus) or {}
        self._ep_meta["temp_end"] = temps
        if temps and max(temps.values()) >= self.thermal["pause_at_c"]:
            self._pause_before = self._thermal_wait(self.thermal["resume_at_c"], "post_episode")
        self._events["exit_early"] = False  # only an n pressed after this prompt ends the reset
        if self.config.continuous:
            print("\n[study] Photo saved. Continuous mode: next episode starts automatically.", flush=True)
        else:
            print(f"\n[study] Photo saved. RESET NOW: put the die {self._spot_text(ep + 1)}, "
                  "then press n.", flush=True)

    def run(self, ctx) -> None:
        try:
            super().run(ctx)
        except BaseException:
            self.log["error"] = traceback.format_exc()
            self._write_log()
            raise

    # ------------------------------------------------------------ teardown
    def teardown(self, ctx) -> None:
        """Like EpisodicStrategy.teardown, but restores servo settings with the arm at rest."""
        cfg = ctx.runtime.cfg
        if hasattr(self, "log"):
            self.log["teardown_started_at"] = time.time()
            self._write_log()
        try:
            if hasattr(self, "log") and not self._ctx_shutdown() and self.n_saved:
                try:
                    self._run_check("condition_end")
                except KeyboardInterrupt:
                    pass
        finally:
            log_say("Stop recording", cfg.play_sounds, blocking=True)
            if self._listener is not None:
                self._listener.stop()
            if ctx.data.dataset is not None:
                ctx.data.dataset.finalize()
            if cfg.dataset is not None and cfg.dataset.push_to_hub and ctx.data.dataset is not None:
                safe_push_to_hub(ctx.data.dataset, tags=cfg.dataset.tags, private=cfg.dataset.private)
            if self._engine is not None:
                self._engine.stop()
            robot = ctx.hardware.robot_wrapper.inner
            try:
                if robot.is_connected:
                    if cfg.return_to_initial_position and ctx.hardware.initial_position:
                        self.return_to_initial_position(ctx.hardware)
                    if hasattr(self, "stiff"):
                        self.log["stiffness"].update(self.stiff.restore(self.bus))
            finally:
                if hasattr(self, "log"):
                    self.log["ended_at"] = time.time()
                    self.log["n_episodes_saved"] = self.n_saved
                    self._write_log()
                if robot.is_connected:
                    robot.disconnect()
                if ctx.hardware.teleop is not None and ctx.hardware.teleop.is_connected:
                    ctx.hardware.teleop.disconnect()
