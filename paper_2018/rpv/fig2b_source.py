"""Fig. 2b on the unified master domain, following the archived
pv_latitude_diff_yoz_v3.py definition (7 density windows centre±2.5 pp,
5° latitude bands 20–50°N, |old ratio|<=5, up to 15,000 random grids per
group, seed 42, mean of per-grid DR). Sign: current DR = 100*(S-D)/D."""
import numpy as np, pandas as pd, sys, json
from pathlib import Path
src=Path(sys.argv[1]); out=Path(sys.argv[2])
z=np.load(src); row,col=z['row'],z['col']
order=np.lexsort((col,row))           # raster row-major order as in the archived script
D=z['physical'][order]; S=z['static_physical'][order]; dens=z['density'][order]; lat=z['lat'][order]
ok=D>1e-6
ratio=np.full(len(D),np.nan); ratio[ok]=(D[ok]-S[ok])/D[ok]      # archived sign (ours-other)/ours
valid=ok&(dens>1e-6)&np.isfinite(ratio)&(ratio>=-5)&(ratio<=5)&(lat>=20)&(lat<=50)
rng=np.random.default_rng(42); rec=[]
for c in [0,.05,.10,.15,.20,.25,.30]:
    base=valid&(dens>=c-.025)&(dens<=c+.025)
    for i,lo in enumerate(range(20,50,5)):
        m=base&(lat>=lo)&((lat<lo+5) if i<5 else (lat<=lo+5))
        idx=np.flatnonzero(m); n=len(idx)
        if n<10: rec.append(dict(density_center=c,lat_low=lo,n_total=n,n_sample=0,mean_DR=np.nan)); continue
        pick=idx[rng.choice(np.arange(n),size=min(15000,n),replace=False)]
        dr=-100*ratio[pick]
        rec.append(dict(density_low_pct=max(0,100*(c-.025)),density_high_pct=100*(c+.025),density_center=c,lat_low=lo,lat_high=lo+5,
                        n_total=n,n_sample=len(pick),mean_DR=dr.mean(),sd_grid_DR=dr.std(ddof=1),median_DR=np.median(dr),
                        pooled_DR_allcells=100*(S[m].sum()/D[m].sum()-1)))
f=pd.DataFrame(rec); f.to_csv(out,index=False,encoding='utf-8-sig')
print(f.pivot(index='density_center',columns='lat_low',values='mean_DR').round(2).to_string())
print(f.pivot(index='density_center',columns='lat_low',values='n_total').to_string())
print('valid cells',int(valid.sum()))
