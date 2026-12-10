"""Add missing annual grid energy to the existing public/urban optimizer outputs.

No PF, CF or optimizer is rerun. Hourly generation is only summed, with an
independent closure against all 8760 existing city-class hourly values.
"""
import os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import ast,json,argparse,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from rasterio.transform import Affine
import run_schemes as r
OUT=r.OUT/'amplification_decomposition';SCHEMES=r.SCHEMES

def one(task):
    sys.stdout.reconfigure(encoding='utf-8')
    scheme,city=task;folder=OUT/'grid_annual'/scheme;folder.mkdir(parents=True,exist_ok=True)
    target=folder/(city+'.csv.gz');stamp=folder/(city+'_verification.json')
    if target.exists() and stamp.exists():return
    start=time.monotonic();print('GRID_ANNUAL_START',scheme,city,flush=True);r.setup(scheme)
    source=r.ROOT/'Figure5_mechanism_importance/grid_mechanism_frequencies.py'
    tree=ast.parse(source.read_text(encoding='utf-8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='grid_generation')
    code=ast.unparse(fn)
    code=code.replace('dynamic = np.zeros((8760, kept.size))','dynamic = np.zeros(kept.size)\n    hourly = np.zeros((2,8760,4))')
    code=code.replace('dynamic[i] = sun_by_date[day, hour] * irradiation',
        'v = sun_by_date[day, hour] * irradiation\n        dynamic += v\n        hourly[0,i] = np.bincount(types,weights=v,minlength=4)')
    code=code.replace('static[i] = bf_static_area * irradiation',
        'v = bf_static_area * irradiation\n        static += v\n        hourly[1,i] = np.bincount(types,weights=v,minlength=4)')
    code=code.replace('reconstructed = values[:, types == tp].sum(axis=1)','reconstructed = hourly[method,:,tp]')
    assert 'dynamic[i]' not in code and 'static[i]' not in code
    ns=dict(np=np,Weather=r.SchemeWeather,read_json=r.p.read_json,TEMPORAL=r.p.TEMPORAL,H=r.p.H,
        temporal_index=r.p.temporal_index,ANALYZED=[1,3])
    exec(compile(code,'annual_grid_energy_only','exec'),ns)
    frozen=r.p.FROZEN/'cities'/city;cfg=r.p.read_json(frozen/'run_config_frozen.json')['config']
    factors=r.update_factors(dict(np.load(frozen/'frozen_factors.npz')))
    transform=Affine(*factors['transform'][:6]);shape=factors['density'].shape
    with np.load(r.OUT/'schemes'/scheme/'cities'/city/'annual_state.npz') as cases:
        d,s,capacity,area,cell,types=ns['grid_generation'](city,cases,factors,cfg,transform,r.p.read_json(r.p.FROZEN/'audit/patch_blueprints.json'))
    row,col=np.unravel_index(cell,shape)
    energy=pd.DataFrame(dict(city=city,type=np.array(r.p.TYPES)[types],row=row,col=col,
        technical_dynamic_kWh=d,technical_static_kWh=s,capacity_kw=capacity))
    old=pd.read_csv(r.OUT/'schemes'/scheme/'grid_1km/cities'/(city+'.csv.gz'))
    old=old[old.type.isin(['public','urban_residential'])]
    merged=old.merge(energy,on=['city','type','row','col'],suffixes=('','_annual'),validate='one_to_one')
    assert len(merged)==len(old)==len(energy)
    np.testing.assert_allclose(merged.capacity_kw,merged.capacity_kw_annual,rtol=1e-10,atol=1e-5)
    merged['deployable_dynamic_kWh']=merged.theta_dynamic*merged.technical_dynamic_kWh
    merged['deployable_static_kWh']=merged.theta_static*merged.technical_static_kWh
    scratch=target.with_suffix('.part');merged.to_csv(scratch,index=False,compression='gzip',encoding='utf-8-sig');os.replace(scratch,target)
    stamp.write_text(json.dumps(dict(status='complete',scheme=scheme,city=city,grids=len(merged),
        hourly_technical_generation_closed=True,original_optimizer_reused=True,original_PF_CF_reused=True,
        full_year_hourly_values_verified=8760,scope='public and urban_residential only',seconds=time.monotonic()-start),ensure_ascii=False,indent=2),encoding='utf-8')
    print('GRID_ANNUAL_COMPLETE',scheme,city,len(merged),round(time.monotonic()-start),flush=True)
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);a=ap.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(one,[(s,c) for s in SCHEMES for c in r.CITIES]))
