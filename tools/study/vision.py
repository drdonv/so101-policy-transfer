"""Overhead-image helpers: pad detection, die detection, arm-in-view check.

Image directions: +x = image right, +y = image UP (row index decreases). Pixel centers
are (col, row). All images are BGR uint8 (OpenCV order).
"""

from __future__ import annotations

import cv2
import numpy as np


def _ignore_mask(shape, ignore_rect) -> np.ndarray:
    keep = np.ones(shape[:2], np.uint8)
    if ignore_rect:
        x, y, w, h = ignore_rect
        keep[y : y + h, x : x + w] = 0
    return keep


def median_reference(images: list[np.ndarray]) -> np.ndarray:
    return np.median(np.stack(images), axis=0).astype(np.uint8)


def find_pad(ref: np.ndarray, sc: dict) -> dict | None:
    """Largest bright, low-saturation region in the empty-pad reference.

    Brightness does the work: under warm light the white paper reads slightly yellow
    (S ~ 75), while the blue tape border is dimmer (V ~ 150-165 vs ~ 253 for paper).
    """
    hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 2] >= sc["pad_min_value"]) & (hsv[..., 1] <= sc["pad_max_saturation"])).astype(np.uint8)
    mask &= _ignore_mask(ref.shape, sc.get("ignore_rect"))
    k = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    pad_mask = np.zeros(ref.shape[:2], np.uint8)
    cv2.fillPoly(pad_mask, [hull], 1)
    (cx, cy), (w, h), angle = cv2.minAreaRect(hull)
    side = min(w, h) if sc.get("pad_width_side", "short") == "short" else max(w, h)
    return {"mask": pad_mask, "contour": hull, "cx": cx, "cy": cy, "width_px": side, "rect": ((cx, cy), (w, h), angle)}


def changed_mask(img: np.ndarray, ref: np.ndarray, min_diff: int) -> np.ndarray:
    diff = cv2.absdiff(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
    return (diff > min_diff).astype(np.uint8)


def target_area(ref: np.ndarray, sc: dict, pad: dict | None = None) -> np.ndarray:
    """Paper + tape border as a filled 0/1 mask: the low-saturation region connected to the pad.

    Saturation separates it cleanly from the glossy brown table and the die (S ~ 245 vs
    35-75 for tape/paper); brightness does not, because the table reflects the lamp.
    The die is about as dark as the table, so this is the only area where it can be seen.
    """
    pad = pad or find_pad(ref, sc)
    out = np.zeros(ref.shape[:2], np.uint8)
    if pad is None:
        return out
    hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] <= sc["target_max_saturation"]).astype(np.uint8) & _ignore_mask(ref.shape, sc.get("ignore_rect"))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    _, labels = cv2.connectedComponents(m)
    lab = labels[int(pad["cy"]), int(pad["cx"])]
    if lab == 0:
        return pad["mask"].copy()
    contours, _ = cv2.findContours((labels == lab).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.fillPoly(out, [cv2.convexHull(max(contours, key=cv2.contourArea))], 1)
    return out


def arm_in_view(img: np.ndarray, ref: np.ndarray, sc: dict) -> bool:
    """True if a changed blob reaches into the target area from outside it (arm or its shadow).

    The die alone cannot do this: off the target area it is invisible against the table.
    Changes away from the target area (e.g. the arm at rest in a slightly different spot,
    or the die's start spot) are ignored.
    """
    target = target_area(ref, sc)
    m = changed_mask(img, ref, sc["die_min_diff"]) & _ignore_mask(img.shape, sc.get("ignore_rect"))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels = cv2.connectedComponents(m)
    for i in range(1, n):
        blob = labels == i
        if (blob & (target == 1)).any() and (blob & (target == 0)).sum() >= sc["arm_min_area_px"]:
            return True
    return False


def find_die(img: np.ndarray, ref: np.ndarray, sc: dict) -> dict | None:
    """Inside the target area: dark pixels that differ strongly from the reference ->
    close/open -> largest blob -> filled convex hull."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = (gray < sc["die_dark_max_gray"]).astype(np.uint8) & changed_mask(img, ref, sc["die_min_diff"])
    m &= _ignore_mask(img.shape, sc.get("ignore_rect")) & target_area(ref, sc)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((sc["close_kernel_px"],) * 2, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((sc["open_kernel_px"],) * 2, np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    die_mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(die_mask, [hull], 1)
    mom = cv2.moments(die_mask, binaryImage=True)
    if mom["m00"] == 0:
        return None
    _, _, angle = cv2.minAreaRect(hull)
    return {
        "mask": die_mask,
        "contour": hull,
        "cx": mom["m10"] / mom["m00"],
        "cy": mom["m01"] / mom["m00"],
        "area_px": float(die_mask.sum()),
        "rot_deg": float(angle % 90.0),
    }


def overlay(img: np.ndarray, pad: dict, die: dict | None) -> np.ndarray:
    """Die on pad = green, die off pad = red, pad outline = white."""
    out = img.copy()
    if die is not None:
        on = (die["mask"] & pad["mask"]).astype(bool)
        off = (die["mask"] & (1 - pad["mask"])).astype(bool)
        out[on] = (0.5 * out[on] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        out[off] = (0.5 * out[off] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.circle(out, (int(die["cx"]), int(die["cy"])), 3, (0, 255, 255), -1)
    cv2.drawContours(out, [pad["contour"]], -1, (255, 255, 255), 1)
    cv2.circle(out, (int(pad["cx"]), int(pad["cy"])), 3, (255, 255, 255), -1)
    return out
