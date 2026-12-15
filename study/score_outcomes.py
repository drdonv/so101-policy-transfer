"""Score die placements from the overhead after-photos of one or more sessions.

  python tools/study/score_outcomes.py <session_dir> [<session_dir> ...]
  python tools/study/score_outcomes.py <session_dir> --validate ruler.csv

Writes <session_dir>/outcomes.csv and overlays/epNNN.png (green = die on pad, red = off pad,
white = pad outline).

Distances are always given in pixels (dx_px, dy_px, miss_px). mm columns are filled only when
a pad width is known (--pad-width-mm here or in run_session); otherwise they are NaN.
Axes: dx > 0 = die right of pad center in the image, dy > 0 = die ABOVE pad center.

Limitation: the die is about as dark as the table (gray ~56 vs ~49), so it is only found on the
white paper or the tape border. A die that lands on bare table is "not found"; if the arm is not
in view this is scored as a failure (die_off_target_area=True, distances NaN). The empty-pad
reference must have the die completely out of view.

Limitation: the die's top face sits ~2 cm above the table and is nearly as wide as the pad.
With the camera straight overhead the parallax shift is small but not zero; it grows toward
the image edges. The --validate mode measures the real error floor.

--validate CSV columns: photo (file name in photos/, e.g. ep003_after.png), dx_mm, dy_mm
(your ruler measurement of die center minus pad center, same axes as above).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config  # noqa: E402
from vision import arm_in_view, find_die, find_pad, median_reference, overlay  # noqa: E402


def score_photo(img, ref, pad, mm_per_px, sc):
    r = {"arm_in_view": arm_in_view(img, ref, sc)}
    die = find_die(img, ref, sc)
    if die is None:
        return {**r, "die_found": False}, None
    dx_px, dy_px = die["cx"] - pad["cx"], -(die["cy"] - pad["cy"])
    off = float((die["mask"] & (1 - pad["mask"])).sum())
    r.update(
        die_found=True,
        die_cx_px=die["cx"],
        die_cy_px=die["cy"],
        die_area_px=die["area_px"],
        dx_px=dx_px,
        dy_px=dy_px,
        miss_px=float(np.hypot(dx_px, dy_px)),
        dx_mm=dx_px * mm_per_px,  # NaN when no pad width was given
        dy_mm=dy_px * mm_per_px,
        miss_mm=float(np.hypot(dx_px, dy_px) * mm_per_px),
        rot_deg=die["rot_deg"],
        overhang_pct=100.0 * off / die["area_px"],
    )
    return r, die


def score_session(sdir: Path, cfg: dict, pad_width_mm: float | None) -> pd.DataFrame:
    sc = cfg["scoring"]
    log = json.loads((sdir / "session_log.json").read_text())
    width_mm = pad_width_mm or log.get("pad_width_mm") or None  # optional: pixels are always reported
    ref = median_reference([cv2.imread(str(p)) for p in sorted((sdir / "reference").glob("ref_*.png"))])
    pad = find_pad(ref, sc)
    if pad is None:
        sys.exit(f"{sdir}: pad not found in the reference images")
    mm_per_px = width_mm / pad["width_px"] if width_mm else np.nan
    (sdir / "overlays").mkdir(exist_ok=True)
    rows = []
    for p in sorted((sdir / "photos").glob("ep*_after.png")):
        img = cv2.imread(str(p))
        r, die = score_photo(img, ref, pad, mm_per_px, sc)
        rows.append({"photo": p.name, "episode_index": int(p.name[2:5]), **r})
        cv2.imwrite(str(sdir / "overlays" / f"{p.stem}.png"), overlay(img, pad, die))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("dx_px", "dy_px", "miss_px", "dx_mm", "dy_mm", "miss_mm", "rot_deg", "overhang_pct", "die_area_px"):
        if col not in df:
            df[col] = np.nan
    med = df.loc[df.die_found, "die_area_px"].median()
    tol = sc["die_area_tolerance"]
    size_ok = (df.die_area_px - med).abs() <= tol * med
    # The die is about the same color as the dark table, so it is only visible on the paper/tape.
    # Not found + arm not in view = it landed on bare table = a miss (success 0, distances NaN).
    lost = ~df.die_found & ~df.arm_in_view
    df["die_off_target_area"] = lost
    df["photo_ok"] = (df.die_found & ~df.arm_in_view & size_ok) | lost
    # 1.0 = success, 0.0 = failure, NaN = photo not usable
    df["success"] = (df.overhang_pct <= sc["fail_if_overhang_pct_over"]).astype(float)
    df.loc[lost, "success"] = 0.0
    df["success"] = df.success.where(df.photo_ok)
    for k in ("arm_id", "condition_id", "session_id"):
        df.insert(0, k, log[k])
    df["mm_per_px"] = mm_per_px
    df["pad_width_px"] = pad["width_px"]  # compare across sessions: a change means the camera moved
    df.to_csv(sdir / "outcomes.csv", index=False)
    return df


def validate(sdir: Path, df: pd.DataFrame, csv: Path) -> None:
    if df.mm_per_px.isna().all():
        sys.exit("--validate compares against ruler measurements, so it needs --pad-width-mm")
    truth = pd.read_csv(csv)
    m = truth.merge(df, on="photo", suffixes=("_true", ""))
    err = np.hypot(m.dx_mm - m.dx_mm_true, m.dy_mm - m.dy_mm_true)
    print(f"validation on {len(m)} photos: mean error {err.mean():.1f} mm, max {err.max():.1f} mm")
    m.assign(error_mm=err).to_csv(sdir / "validation.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dirs", nargs="+", type=Path)
    ap.add_argument("--pad-width-mm", type=float)
    ap.add_argument("--validate", type=Path)
    ap.add_argument("--study-config")
    a = ap.parse_args()
    cfg = load_config(a.study_config)
    for sdir in a.session_dirs:
        df = score_session(sdir, cfg, a.pad_width_mm)
        if df.empty:
            print(f"{sdir.name}: no after-photos")
            continue
        ok = df[df.photo_ok]
        print(f"{sdir.name}: {len(df)} photos, {len(ok)} ok, success {ok.success.sum():.0f}/{len(ok)}, "
              f"mean miss {ok.miss_px.mean():.1f} px, pad {df.pad_width_px.iloc[0]:.0f} px wide")
        if a.validate:
            validate(sdir, df, a.validate)


if __name__ == "__main__":
    main()
