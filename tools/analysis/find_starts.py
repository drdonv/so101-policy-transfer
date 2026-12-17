"""Find where the die started in each episode of a session.

Takes the median of the empty-pad reference photos, diffs each start photo against it,
and keeps the biggest blob in the area where the die can be. Prints a CSV.

    python tools/analysis/find_starts.py results/sessions/<session_folder> > starts.csv
"""

import sys
from pathlib import Path

import cv2
import numpy as np

USUAL = (489, 272)  # die center at the spot used in the training demos

sdir = Path(sys.argv[1])
refs = [cv2.imread(str(p)) for p in sorted((sdir / "reference").glob("ref_*.*"))]
bg = np.median(np.stack(refs), axis=0).astype(np.int16)

print("episode,cx,cy,dist")
for p in sorted((sdir / "photos").glob("ep*_start.*")):
    img = cv2.imread(str(p)).astype(np.int16)
    h, w = img.shape[:2]
    mask = (np.abs(img - bg).sum(axis=2) > 70).astype(np.uint8)

    roi = np.zeros_like(mask)
    roi[int(0.2 * h) : int(0.92 * h), int(0.58 * w) : int(0.97 * w)] = 1
    mask &= roi
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    ep = int(p.stem[2:5])
    if n < 2:
        print(f"{ep},,,")
        continue
    i = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    cx, cy = centers[i]
    dist = np.hypot(cx - USUAL[0], cy - USUAL[1])
    print(f"{ep},{cx:.1f},{cy:.1f},{dist:.1f}")
