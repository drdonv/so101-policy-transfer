"""Live webcam view with a pixel-coordinate grid overlay.

Usage: uv run python experiments/cam_grid.py [index] [--w 640 --h 480 --step 40]
Keys: q/Esc quit, s save snapshot. Mouse: hover to read pixel coords.
"""

import argparse

import cv2

p = argparse.ArgumentParser()
p.add_argument("index", type=int, nargs="?", default=1)
p.add_argument("--w", type=int, default=640)
p.add_argument("--h", type=int, default=480)
p.add_argument("--step", type=int, default=40, help="grid spacing in pixels")
args = p.parse_args()

cap = cv2.VideoCapture(args.index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.w)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.h)
if not cap.isOpened():
    raise SystemExit(f"Could not open camera {args.index}")

mouse = [None]
cv2.namedWindow("cam_grid")
cv2.setMouseCallback("cam_grid", lambda e, x, y, *_: mouse.__setitem__(0, (x, y)))

font = cv2.FONT_HERSHEY_SIMPLEX
while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    for x in range(0, w, args.step):
        cv2.line(frame, (x, 0), (x, h), (80, 80, 80), 1)
        cv2.putText(frame, str(x), (x + 2, 12), font, 0.35, (0, 255, 255), 1)
    for y in range(0, h, args.step):
        cv2.line(frame, (0, y), (w, y), (80, 80, 80), 1)
        cv2.putText(frame, str(y), (2, y + 12), font, 0.35, (0, 255, 255), 1)

    # Center crosshair
    cv2.line(frame, (cx, 0), (cx, h), (0, 0, 255), 1)
    cv2.line(frame, (0, cy), (w, cy), (0, 0, 255), 1)
    cv2.circle(frame, (cx, cy), 6, (0, 0, 255), 2)
    cv2.putText(frame, f"center ({cx},{cy})", (cx + 8, cy - 8), font, 0.45, (0, 0, 255), 1)
    cv2.putText(frame, "(0,0)", (4, 26), font, 0.45, (0, 255, 0), 1)
    cv2.putText(frame, f"{w}x{h}", (w - 80, h - 8), font, 0.45, (0, 255, 0), 1)

    if mouse[0]:
        mx, my = mouse[0]
        cv2.drawMarker(frame, (mx, my), (255, 0, 255), cv2.MARKER_CROSS, 14, 1)
        cv2.putText(frame, f"({mx},{my})", (mx + 8, my + 16), font, 0.45, (255, 0, 255), 1)

    cv2.imshow("cam_grid", frame)
    k = cv2.waitKey(1) & 0xFF
    if k in (ord("q"), 27):
        break
    if k == ord("s"):
        cv2.imwrite("cam_grid_snapshot.png", frame)
        print("saved cam_grid_snapshot.png")

cap.release()
cv2.destroyAllWindows()
