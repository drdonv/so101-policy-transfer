# Read-only: dump last top-cam frame of every episode in the given datasets.
import av, glob, os, sys, pandas as pd
from PIL import Image
out = sys.argv[1]
for D in sys.argv[2:]:
    name = os.path.basename(D)
    eps = sorted(glob.glob(D + '/meta/episodes/*/*.parquet'))
    if not eps: continue
    ep = pd.concat(pd.read_parquet(f) for f in eps)
    k = 'videos/observation.images.top'
    for _, r in ep.iterrows():
        c = av.open(f"{D}/videos/observation.images.top/chunk-000/file-{int(r[f'{k}/file_index']):03d}.mp4")
        b = r[f'{k}/to_timestamp']; last = None
        for f in c.decode(video=0):
            if float(f.pts * f.time_base) < b - 1e-3: last = f.to_ndarray(format='rgb24')
        Image.fromarray(last).save(f'{out}/{name[12:27]}_ep{r.episode_index}.png')
