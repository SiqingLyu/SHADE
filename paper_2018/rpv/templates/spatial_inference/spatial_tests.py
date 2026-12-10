"""Spatially paired sign tests on the exact archived Figure 4 masks.

The primary scale is prespecified as 100 km; 50 and 200 km and shifted
100-km origins are sensitivity checks. These are conditional spatial
associations in the modelled domain, not causal or national survey tests.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.stats import binomtest, binom
from scipy.special import logsumexp
from scipy import __version__ as scipy_version

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'national_density_relief_groups/v10_unified_full_DR_20261029'
OUT=Path(__file__).resolve().parent/'spatial_statistics'
OUT.mkdir(exist_ok=True)
manifest=[]
def read(path):
    with rasterio.open(path) as src:
        ar=src.read(1); valid=src.read_masks(1)>0
        meta=(src.transform,src.crs,src.shape)
    manifest.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'shape':meta[2],'crs':str(meta[1])})
    return ar,valid,meta
def extract(kind,binary):
    dr,dv,dm=read(BASE/f'gub_rasters/{kind}_DR_full_static_minus_dynamic.tif')
    path=BASE/(f'source_rasters/{"core_noncore" if kind=="density" else "near_mountain"}.tif' if binary else f'gub_rasters/{kind}_groups_native.tif')
    groups,gv,gm=read(path)
    assert dm==gm,(dm,gm)
    if binary and kind=='terrain':
        # This archived proximity mask uses 0=flat and 1=heterogeneous;
        # its declared nodata=0 is not a validity rule on the DR support.
        gv=np.ones_like(gv,dtype=bool)
        groups=groups+1
    ids=[1,2] if binary else [1,5]
    valid=dv & gv & np.isfinite(dr) & np.isin(groups,ids)
    r,c=np.nonzero(valid); t=dm[0]
    x=t.c+(c+.5)*t.a+(r+.5)*t.b;y=t.f+(c+.5)*t.d+(r+.5)*t.e
    tr=Transformer.from_crs(dm[1],'EPSG:6933',always_xy=True)
    x,y=tr.transform(x,y)
    return pd.DataFrame({'x':x,'y':y,'group':groups[valid].astype(int),'DR_percent':dr[valid]*100})

tests=[('urban_core_vs_noncore','density',True),('urban_high_vs_low_density','density',False),('nonurban_heterogeneous_vs_flat','terrain',True),('nonurban_high_vs_low_relief','terrain',False)]
results=[]
for name,kind,binary in tests:
    df=extract(kind,binary)
    for size,ox,oy in [(50,0,0),(100,0,0),(200,0,0),(100,50,0),(100,0,50),(100,50,50)]:
        z=df.assign(bx=np.floor((df.x-ox*1000)/(size*1000)).astype(int),by=np.floor((df.y-oy*1000)/(size*1000)).astype(int))
        g=z.groupby(['bx','by','group']).DR_percent.agg(['median','size']).unstack('group')
        lo,hi=(1,2) if binary else (1,5)
        g=g.loc[(g['size',lo]>=20)&(g['size',hi]>=20)].copy()
        delta=(g['median',hi]-g['median',lo]).to_numpy()
        nonzero=delta[delta!=0]; pos=int((nonzero>0).sum()); n=len(nonzero)
        bt=binomtest(pos,n,p=.5,alternative='two-sided')
        tail=min(pos,n-pos)
        log10p=min(0.,float(logsumexp(binom.logpmf(np.arange(tail+1),n,.5))/np.log(10)+np.log10(2)))
        rng=np.random.default_rng(20261105)
        bs=np.median(rng.choice(delta,(9999,len(delta)),replace=True),axis=1)
        row={'test':name,'block_km':size,'origin_shift_x_km':ox,'origin_shift_y_km':oy,'n_blocks':len(delta),'n_positive':pos,'n_negative':int((nonzero<0).sum()),'median_paired_delta_pp':float(np.median(delta)),'bootstrap_median_95_low':float(np.quantile(bs,.025)),'bootstrap_median_95_high':float(np.quantile(bs,.975)),'p_two_sided_sign':bt.pvalue,'cell_count_in_paired_blocks':int(g['size'].sum().sum()),'minimum_cells_per_class_per_block':20}
        row['log10_p_two_sided_sign']=log10p
        row['p_two_sided_sign']=bt.pvalue if bt.pvalue>0 else np.nan
        row['p_exact_display']=f'{10**(log10p-np.floor(log10p)):.4f}e{int(np.floor(log10p)):+d}'
        results.append(row)
        block=g.copy();block.columns=['_'.join(map(str,c)) for c in block.columns];block['delta_pp']=delta
        block.to_csv(OUT/f'{name}_{size}km_shift{ox}_{oy}.csv')
        print(name,size,ox,oy,'n=',len(delta),'median delta=',round(row['median_paired_delta_pp'],4),'p=',bt.pvalue,flush=True)
    del df

res=pd.DataFrame(results)
for (size,ox,oy),sub in res.groupby(['block_km','origin_shift_x_km','origin_shift_y_km']):
    order=sub.sort_values('log10_p_two_sided_sign').index
    logadj=np.maximum.accumulate([min(0,np.log10(4-i)+res.loc[idx,'log10_p_two_sided_sign']) for i,idx in enumerate(order)])
    res.loc[order,'log10_p_holm']=logadj
    res.loc[order,'p_holm_within_four_tests']=[10**v if v>-323 else np.nan for v in logadj]
    res.loc[order,'p_holm_display']=[f'{10**(v-np.floor(v)):.4f}e{int(np.floor(v)):+d}' for v in logadj]
res.to_csv(OUT/'spatial_test_summary.csv',index=False)
(OUT/'analysis_protocol.json').write_text(json.dumps({'primary_block_km':100,'primary_origin_shift_km':[0,0],'sensitivity_block_km':[50,200],'shift_checks_100km':[[50,0],[0,50],[50,50]],'projection':'EPSG:6933','minimum_cells_per_group':20,'test':'Exact two-sided binomial sign test of high-minus-low within-block median contrasts; equal block weight; zero contrasts omitted','multiple_testing':'Holm correction over four prespecified contrasts separately for each size/origin','interval':'Percentile bootstrap of median block contrast, 9999 draws, seed 20261105','inference_scope':'Conditional modelled spatial associations in the archived Figure 4 support; spatial dependence can remain between blocks; no causal inference. Terrain support retains legacy positive-terrain-loss selection.','versions':{'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy_version,'rasterio':rasterio.__version__},'input_files':manifest},ensure_ascii=False,indent=2),encoding='utf8')
