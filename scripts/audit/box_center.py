# Read-only: find the saronic box centroid in each last-frame PNG and measure its offset from the
# image center (= paper center). Writes overlay_*.png for visual checking and prints a table.
# Usage: python box_center.py <dir with last-frame PNGs>
import glob, os, sys
import numpy as np, scipy.ndimage as nd
from PIL import Image, ImageDraw

D = sys.argv[1]
W, H = 640, 480
CX, CY = (W - 1) / 2, (H - 1) / 2
# Search window = paper (x 272-366, y 174-304, measured on empty frames) + margin for overhang onto tape.
X0, X1, Y0, Y1 = 237, 401, 168, 339
DARK = 90       # grayscale: box ~40-80, tape ~140, paper ~240
MIN_AREA = 800  # box is ~50x50 px; smaller dark blobs are dots/shadow slivers
# Visually checked exceptions (overlays reviewed 2026-11-30). Box off the paper on the dark table can't be
# thresholded apart from its own shadow, so its top-face center was read off the image by eye (~+/-5 px).
MANUAL = {'20261130_195841_ep0': (515, 222), '20261130_200224_ep2': (535, 258)}
SKIP = {'20261130_200051_ep0': 'box under gripper (arm occludes)',
        '20261130_200433_ep5': 'box under gripper (arm occludes)',
        '20261130_200433_ep0': 'box not visible (still in gripper / out of frame)'}

print(f"{'episode':22s} {'box_x':>6s} {'box_y':>6s} {'dx_px':>6s} {'dy_px':>6s} {'dx_%W':>6s} {'dy_%H':>6s} {'dist_%':>6s}  note")
for f in sorted(glob.glob(f'{D}/2026*.png')):
    rgb = np.asarray(Image.open(f))
    g = np.asarray(Image.open(f).convert('L')).astype(int)
    m = np.zeros_like(g, bool)
    m[Y0:Y1, X0:X1] = g[Y0:Y1, X0:X1] < DARK
    m = nd.binary_fill_holes(nd.binary_opening(m, iterations=2))
    lab, n = nd.label(m)
    areas = np.bincount(lab.ravel())[1:]
    cand = [i + 1 for i, a in enumerate(areas) if a >= MIN_AREA]
    name = os.path.basename(f)[:-4]
    im = Image.fromarray(rgb.copy()); d = ImageDraw.Draw(im)
    d.rectangle([X0, Y0, X1, Y1], outline=(0, 0, 255))
    d.line([CX - 8, CY, CX + 8, CY], fill=(0, 255, 0)); d.line([CX, CY - 8, CX, CY + 8], fill=(0, 255, 0))
    if name in SKIP or (not cand and name not in MANUAL):
        print(f"{name:22s} {'':>6s} {'':>6s} {'':>6s} {'':>6s} {'':>6s} {'':>6s} {'':>6s}  {SKIP.get(name, 'no box blob on/near paper')}")
    else:
        if name in MANUAL:
            bx, by = MANUAL[name]; xs = np.array([bx - 30, bx + 30]); ys = np.array([by - 30, by + 30]); note = 'OFF PAPER, manual estimate'
        else:
            i = max(cand, key=lambda i: areas[i - 1])
            ys, xs = np.where(lab == i)
            bx, by = xs.mean(), ys.mean(); note = f'area={areas[i - 1]}'
        dx, dy = bx - CX, by - CY
        dist = np.hypot(dx, dy) / np.hypot(CX, CY) * 100  # % of center-to-corner distance
        print(f"{name:22s} {bx:6.1f} {by:6.1f} {dx:+6.1f} {dy:+6.1f} {dx / W * 100:+6.1f} {dy / H * 100:+6.1f} {dist:6.1f}  {note}")
        d.rectangle([xs.min(), ys.min(), xs.max(), ys.max()], outline=(255, 0, 0))
        d.ellipse([bx - 4, by - 4, bx + 4, by + 4], fill=(255, 0, 0))
    im.save(f'{D}/overlay_{name}.png')
