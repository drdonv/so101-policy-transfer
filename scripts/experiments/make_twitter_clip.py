"""Compose the first N eval rollouts of one sweep setting into a square, phone-friendly MP4.

All games play simultaneously in a grid; when a game ends its tile freezes and shows WIN or the best
coverage reached. H.264 / yuv420p / faststart so it uploads cleanly to Twitter/X.

Usage:
    python experiments/make_twitter_clip.py --steps 100 --games 5 --speed 2 \
        --out outputs/media/pusht_first5_100steps.mp4
"""

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE, FPS, HOLD_S = 1080, 30, 2.5
BG, INK, INK2, MUTED, WIN, LOSS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#006300", "#b3261e"
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def load_frames(path):
    return [f.to_ndarray(format="rgb24") for f in av.open(str(path)).decode(video=0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--games", type=int, default=5)
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--src-fps", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    run = Path(f"outputs/eval/sweep_ep100/steps{args.steps}")
    metrics = json.loads((run / "eval_info.json").read_text())["per_task"][0]["metrics"]
    games = [
        {
            "frames": load_frames(run / "videos" / "pusht_0" / f"eval_episode_{i}.mp4"),
            "win": metrics["successes"][i],
            "coverage": metrics["max_rewards"][i] * 95,
        }
        for i in range(args.games)
    ]
    n_wins = sum(g["win"] for g in games)
    longest = max(len(g["frames"]) for g in games)

    # Layout: header, then a 3-column grid; the slot after the last game holds the info card.
    gap, cols, header = 18, 3, 190
    tile = (SIZE - gap * (cols + 1)) // cols
    label_h = 44

    def slot_xy(k):
        r, c = divmod(k, cols)
        return gap + c * (tile + gap), header + r * (tile + label_h + gap)

    base = Image.new("RGB", (SIZE, SIZE), BG)
    d = ImageDraw.Draw(base)
    d.text((gap + 6, 44), "Diffusion Policy plays PushT", font=font(50, bold=True), fill=INK)
    d.text(
        (gap + 6, 112),
        f"Push the grey T onto the green target. First {args.games} eval games, {args.steps} denoising steps.",
        font=font(25),
        fill=INK2,
    )
    ix, iy = slot_xy(args.games)
    lines = [
        ("win = T covers >95% of target", font(22), INK2),
        ("within 300 moves (30 s)", font(22), INK2),
        ("red + = where the policy aims", font(22), INK2),
        ("Pretrained lerobot/diffusion_pusht", font(20), MUTED),
        (f"Apple M2 (mps) · {args.speed:g}× speed", font(20), MUTED),
    ]
    y = iy + label_h + 92
    for text, f, color in lines:
        d.text((ix + 10, y), text, font=f, fill=color)
        y += f.size + 18

    total_out = int(longest / args.src_fps / args.speed * FPS) + int(HOLD_S * FPS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(args.out), mode="w", options={"movflags": "faststart"})
    stream = container.add_stream("libx264", rate=FPS)
    stream.width = stream.height = SIZE
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "slow", "profile": "high"}

    for t in range(total_out):
        src_idx = int(t / FPS * args.speed * args.src_fps)
        frame = base.copy()
        d = ImageDraw.Draw(frame)
        for k, g in enumerate(games):
            x, y = slot_xy(k)
            ended = src_idx >= len(g["frames"]) - 1
            img = Image.fromarray(g["frames"][min(src_idx, len(g["frames"]) - 1)]).resize((tile, tile))
            frame.paste(img, (x, y + label_h))
            d.text((x + 2, y + 6), f"Game {k + 1}", font=font(28, bold=True), fill=INK)
            if ended:
                badge, color = ("WIN", WIN) if g["win"] else (f"miss · {g['coverage']:.1f}%", LOSS)
                bf = font(28, bold=True)
                d.text((x + tile - 2, y + 6), badge, font=bf, fill=color, anchor="ra")
                d.rectangle([x, y + label_h, x + tile - 1, y + label_h + tile - 1], outline=color, width=5)
        won_so_far = sum(1 for g in games if g["win"] and src_idx >= len(g["frames"]) - 1)
        d.text((ix + 10, iy + label_h + 20), f"{won_so_far} / {args.games} won", font=font(46, bold=True), fill=INK)
        sim_s = min(src_idx, longest) / args.src_fps
        d.text((ix + 10, iy + 6), f"t = {sim_s:4.1f} s", font=font(28, bold=True), fill=MUTED)
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"wrote {args.out}  ({total_out / FPS:.1f} s, {args.out.stat().st_size / 1e6:.2f} MB, {n_wins}/{args.games} wins)")


if __name__ == "__main__":
    main()
