"""Real-time comparison clip: one PushT game replayed for each num_inference_steps setting.

In the eval the simulator waits while the policy thinks, so the rollout videos hide the latency
difference. This reconstructs wall-clock time on the M2: before every chunk of n_action_steps moves
the tile freezes for that setting's measured inference latency (best case, sweep_ep100.json), then
plays the moves at the env's 10 fps. Outcomes are the real eval outcomes; only the pauses are added.

Usage:
    python experiments/make_compare_clip.py --game 5 --speed 4 --out outputs/media/pusht_steps_compare.mp4
"""

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE, FPS, HOLD_S, SRC_FPS, N_ACTION = 1080, 30, 3.0, 10, 8
BG, INK, INK2, MUTED, WIN, LOSS, THINK = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#006300", "#b3261e", "#2a78d6"
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
STEPS = [100, 50, 25, 10, 5]


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def timeline(n_frames, latency_s):
    """List of (start_s, end_s, frame_idx, thinking) in reconstructed wall-clock time."""
    segs, t = [], 0.0
    for f in range(n_frames):
        if f % N_ACTION == 0 and f < n_frames - 1:
            segs.append((t, t + latency_s, f, True))
            t += latency_s
        segs.append((t, t + 1 / SRC_FPS, f, False))
        t += 1 / SRC_FPS
    return segs, t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", type=int, default=5, help="0-based episode index (must have a video)")
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    sweep = {r["num_inference_steps"]: r for r in json.loads(Path("experiments/results/sweep_ep100.json").read_text())}
    tiles = []
    for s in STEPS:
        run = Path(f"outputs/eval/sweep_ep100/steps{s}")
        m = json.loads((run / "eval_info.json").read_text())["per_task"][0]["metrics"]
        frames = [
            f.to_ndarray(format="rgb24")
            for f in av.open(str(run / "videos" / "pusht_0" / f"eval_episode_{args.game}.mp4")).decode(video=0)
        ]
        lat = sweep[s]["latency_best_ms"] / 1000
        segs, end = timeline(len(frames), lat)
        tiles.append(
            {"steps": s, "frames": frames, "segs": segs, "end": end, "lat": lat, "win": m["successes"][args.game],
             "coverage": m["max_rewards"][args.game] * 95, "pc": sweep[s]["pc_success"]}
        )
    longest = max(t["end"] for t in tiles)

    gap, cols, header, label_h = 18, 3, 190, 44
    tile = (SIZE - gap * (cols + 1)) // cols

    def slot_xy(k):
        r, c = divmod(k, cols)
        return gap + c * (tile + gap), header + r * (tile + label_h + gap)

    base = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(base)
    d.text((gap + 6, 44), "Fewer denoising steps = faster robot", font=font(48, bold=True), fill=INK)
    d.text((gap + 6, 108), "Same PushT game, real time on an Apple M2. Max 300 moves each.",
           font=font(24), fill=INK2)
    d.text((gap + 6, 142), "Win = T covers >95% of the target. Miss % = best coverage reached.",
           font=font(24), fill=INK2)
    ix, iy = slot_xy(len(STEPS))
    d.text((ix + 10, iy + label_h + 82), "Success over 100 games:", font=font(22, bold=True), fill=INK2)
    y = iy + label_h + 116
    for t in tiles:
        d.text((ix + 120, y), f"{t['steps']} steps", font=font(22), fill=INK2, anchor="ra")
        d.text((ix + 200, y), f"{t['pc']:.0f}%", font=font(22, bold=True), fill=INK2)
        y += 30
    d.text((ix + 10, y + 8), f"{args.speed:g}× speed", font=font(19), fill=MUTED)

    total_out = int(longest / args.speed * FPS) + int(HOLD_S * FPS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(args.out), mode="w", options={"movflags": "faststart"})
    stream = container.add_stream("libx264", rate=FPS)
    stream.width = stream.height = SIZE
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "slow", "profile": "high"}

    seg_idx = [0] * len(tiles)
    for k_out in range(total_out):
        now = k_out / FPS * args.speed
        frame = base.copy()
        d = ImageDraw.Draw(frame)
        for k, t in enumerate(tiles):
            x, y = slot_xy(k)
            ended = now >= t["end"]
            if ended:
                f_idx, thinking = len(t["frames"]) - 1, False
            else:
                while t["segs"][seg_idx[k]][1] <= now:
                    seg_idx[k] += 1
                _, _, f_idx, thinking = t["segs"][seg_idx[k]]
            img = Image.fromarray(t["frames"][f_idx]).resize((tile, tile))
            if thinking:
                img = Image.blend(img, Image.new("RGB", img.size, "#ffffff"), 0.45)
            frame.paste(img, (x, y + label_h))
            d.text((x + 2, y + 6), f"{t['steps']} steps", font=font(28, bold=True), fill=INK)
            if thinking:
                d.text((x + tile // 2, y + label_h + tile // 2), "thinking…", font=font(34, bold=True),
                       fill=THINK, anchor="mm")
                d.text((x + tile // 2, y + label_h + tile // 2 + 40), f"{t['lat']:.2f} s per plan",
                       font=font(22), fill=THINK, anchor="mm")
            if ended:
                badge, color = (f"WIN · {t['end']:.0f} s", WIN) if t["win"] else (f"miss · {t['coverage']:.1f}%", LOSS)
                d.text((x + tile - 2, y + 6), badge, font=font(28, bold=True), fill=color, anchor="ra")
                d.rectangle([x, y + label_h, x + tile - 1, y + label_h + tile - 1], outline=color, width=5)
            else:
                d.text((x + tile - 2, y + 10), f"move {f_idx}/300", font=font(22), fill=MUTED, anchor="ra")
        d.text((ix + 10, iy + 6), f"t = {min(now, longest):5.1f} s", font=font(28, bold=True), fill=MUTED)
        d.text((ix + 10, iy + label_h + 20), "real time", font=font(40, bold=True), fill=INK)
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"wrote {args.out}  ({total_out / FPS:.1f} s, {args.out.stat().st_size / 1e6:.2f} MB)")
    for t in tiles:
        print(f"  {t['steps']:>3} steps: {len(t['frames'])} frames, finish {t['end']:.1f} s real time, win={t['win']}")


if __name__ == "__main__":
    main()
