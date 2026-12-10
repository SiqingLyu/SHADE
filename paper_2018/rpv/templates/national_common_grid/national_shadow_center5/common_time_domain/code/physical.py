from pathlib import Path
import json
import numpy as np
import pandas as pd
import rasterio
OUT = Path(__file__).resolve().parents[1]
PRE = OUT.parent
def main():
    with np.load(PRE/'qa/final_cells.npz') as z:
        r,c,urban,roof,d,unshaded,old=[z[k] for k in ('row','col','gub','roof','physical','theory','static_physical')]
    base=PRE.parent/'national_aggregation/national_results_2260409_cells/source_data'
    with np.load(base/'national_grid_attributes.npz') as z:
        a=np.stack([z[t+'_roof_m2'] for t in ('rural','urban_residential','industry','public')]).astype(float)
    with np.load(PRE/'qa/final_cells.npz') as z:
        u=np.clip((z['density']-.05)/.35,0,1)
    lo=np.array([1,.95,1,.90])[:,None]
    hi=np.array([.85,.70,.90,.60])[:,None]
    bf=((a/a.sum(axis=0))*(lo+(hi-lo)*u)).sum(axis=0)
    qualified=np.zeros(len(r))
    files=sorted((PRE/'periods').glob('*/energy_kWh.npz'))
    assert len(files)==36
    for f in files:
        with np.load(f) as z: qualified+=z['both_eligible']
    with rasterio.open(PRE/'raster/both_eligible.tif') as ds:
        np.testing.assert_allclose(qualified,ds.read(1)[r,c],rtol=6e-8)
    s=qualified*bf
    assert np.all(d<=qualified+.001) and np.all(qualified<=unshaded+.5)
    records=[]
    for name,m,rough in [('National',np.ones(len(r),bool),-7.63),('GUB urban',urban,-15.43),('GUB nonurban',~urban,-1.83)]:
        dyn=d[m].sum()
        dr=100*(s[m].sum()/dyn-1)
        records.append(dict(scope=name,cells=int(m.sum()),roof_km2=roof[m].sum()/1e6,static_TWh=s[m].sum()/1e9,dynamic_TWh=dyn/1e9,DR_pct=dr,previous_DR_pct=100*(old[m].sum()/dyn-1),excluded_GHI_TWh=(unshaded[m]-qualified[m]).sum()/1e9,excluded_GHI_pct=100*(unshaded[m]-qualified[m]).sum()/unshaded[m].sum(),rough_comparison_pp=dr-rough))
    df=pd.DataFrame(records)
    df.to_csv(OUT/'source_data/physical_c.csv',index=False,encoding='utf-8-sig')
    np.savez(OUT/'qa/physical_c.npz',qualified=qualified,static=s,weighted_bf=bf)
    print(df.to_string(index=False))
if __name__=='__main__': main()

