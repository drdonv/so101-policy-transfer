# Read-only checks on so101_saronic_final: idle frames, jumps, gripper range, exposure drift.
import pandas as pd, numpy as np, glob, os, av
D=os.path.expanduser('~/.cache/huggingface/lerobot/local/so101_saronic_final')
df=pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(D+'/data/*/*.parquet')))
print('frames',len(df))
for e,g in df.groupby('episode_index'):
    a=np.stack(g['action'].values); s=np.stack(g['observation.state'].values)
    v=np.abs(np.diff(a,axis=0)).max(1)
    moving=np.where(v>0.5)[0]
    idle_start=moving[0] if len(moving) else len(a); idle_end=len(a)-1-moving[-1] if len(moving) else 0
    jump=np.abs(np.diff(s,axis=0)).max()
    track=np.abs(a[:-1,:5]-s[1:,:5]).mean()
    dt=np.diff(g['timestamp'].values)
    print(f'ep{e:2d} len={len(g)} idle_start={idle_start/30:.1f}s idle_end={idle_end/30:.1f}s max_state_jump={jump:.1f} track_err={track:.2f} grip[min,max]=[{s[:,5].min():.0f},{s[:,5].max():.0f}] dt_ok={np.allclose(dt,1/30,atol=1e-3)}')
# exposure: background patch (bottom-left corner, never occupied by arm) over episode 0 top video
c=av.open(D+'/videos/observation.images.top/chunk-000/file-000.mp4')
vals=[f.to_ndarray(format='rgb24')[400:470,10:80].mean(axis=(0,1)) for i,f in enumerate(c.decode(video=0)) if i<881]
vals=np.array(vals)
print('ep0 static-corner RGB min/max per channel:',vals.min(0).round(1),vals.max(0).round(1))
