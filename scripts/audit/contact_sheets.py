# Read-only: decodes dataset videos, writes contact sheets to audit/frames.
import av, glob, os, sys, numpy as np, pandas as pd
from PIL import Image, ImageDraw
D = os.path.expanduser(sys.argv[1]); out = sys.argv[2]
ep = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(D + '/meta/episodes/*/*.parquet')))
for cam in ['top', 'wrist']:
    k = f'videos/observation.images.{cam}'
    frames = {}
    for fi in sorted(ep[f'{k}/file_index'].unique()):
        c = av.open(f'{D}/videos/observation.images.{cam}/chunk-000/file-{fi:03d}.mp4')
        frames[fi] = [(float(f.pts * f.time_base), f.to_ndarray(format='rgb24')) for f in c.decode(video=0)]
    rows = []
    stats = []
    for _, r in ep.iterrows():
        fl = frames[r[f'{k}/file_index']]
        a, b = r[f'{k}/from_timestamp'], r[f'{k}/to_timestamp']
        sel = [im for t, im in fl if a - 1e-3 <= t < b - 1e-3]
        stats.append((r.episode_index, len(sel), r.length, np.mean([s.mean() for s in sel[::30]])))
        picks = [sel[int(q * (len(sel) - 1))] for q in (0, .25, .5, .75, 1)]
        row = np.concatenate([np.asarray(Image.fromarray(p).resize((256, 192))) for p in picks], 1)
        im = Image.fromarray(row.copy()); ImageDraw.Draw(im).text((4, 4), f'ep{r.episode_index}', fill=(255, 0, 0))
        rows.append(np.asarray(im))
    for i in range(0, len(rows), 9):
        Image.fromarray(np.concatenate(rows[i:i + 9], 0)).save(f'{out}/{cam}_sheet_{i // 9}.jpg', quality=85)
    for s in stats: print(cam, 'ep%d decoded=%d expected=%d brightness=%.1f' % s)
