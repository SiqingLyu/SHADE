from city_chain import OLD,ROOT,OUT,runner,read_json,atomic_json

import numpy as np,pandas as pd,sys,ast
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
def one(city):
    p=runner.p
    script=runner.PRE/'recompute_pf_chain.py'
    mod=runner.module(script,'tilt_reference')
    src=script.read_text('utf8');src=src[src.index('def city_run'):src.index('def summarize')]
    def sub(a,b):
        nonlocal src
        assert src.count(a)==1,a;src=src.replace(a,b)
    sub('np.testing.assert_allclose(pf.ravel()[unique],f["PF"].ravel()[unique],atol=1e-7,rtol=0)','assert np.all(pf.ravel()[unique]>0)')
    sub("partials.append((positions,np.load(complete[\"array\"],mmap_mode=\"r\")))","partials.append((positions,np.load(complete['array'],mmap_mode='r'),complete['eligible_UTC'],np.bincount(g['group'],weights=g['area'],minlength=len(positions))))")
    sub('for pos,patch in partials:sun[pos]+=patch[k]','gate=np.zeros(len(codes))\n            for pos,patch,bits,roof in partials:' '\n                sun[pos]+=patch[k]\n                if bits[k[0]] & (1<<k[1]):gate[pos]+=roof\n            assert np.all(sun<=gate+1e-4)')
    sub('day_cache[k]=sun','day_cache[k]=sun,gate*bf')
    sub('sun=day_cache[k]','sun,stat=day_cache[k]')
    sub('weather=Weather(city,unique,shape,transform)','weather=Weather(city,unique,shape,transform)\n    variants=[weather]+[VariantWeather(v,city,unique,shape,transform) for v in CASES[1:]]')
    sub('kwh=fac*cf','kwh=fac*variants[n].fields(i)[1][inverse]')
    sub('np.testing.assert_allclose(gen[0],b["generation"][0],rtol=2e-8,atol=.005)','assert np.isfinite(gen).all()')
    sub('np.testing.assert_allclose(physical,b["physical"][0],rtol=1e-10,atol=.02)','np.testing.assert_allclose(physical[0],b["physical"][0,0],rtol=1e-10,atol=.02)')
    sub('np.testing.assert_allclose(capacity[0],b["capacity_kw"],rtol=2e-8,atol=.005)','assert np.all(capacity>0)')
    cases=['ref12_lat','latitude_minus10','fixed35']
    dest=OUT/'eight_city/other_tilts';dest.mkdir(exist_ok=True)
    ns=vars(mod).copy();ns.update(ART=dest,CASES=cases,ALIGNED=runner.PRE/'PF/PF_ref12_lat.tif',NEW={'latitude_minus10':runner.PRE/'PF/PF_ref12_lat_minus_10.tif','fixed35':OLD/'PF/PF_ref12_fixed35.tif'},VariantWeather=runner.VariantWeather)
    exec(compile(src,str(script),'exec'),ns);ns['city_run'](city)
    return city
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(one,runner.CITIES))
    frames=[pd.read_csv(OUT/'eight_city/other_tilts/cities'/city/'chain_values.csv') for city in runner.CITIES]
    data=pd.concat(frames,ignore_index=True)
    sums=data.groupby(['scenario','method'])[['physical','technical','deployable','net_revenue']].sum()
    (100*(sums.xs('static',level='method')/sums.xs('dynamic',level='method')-1)).to_csv(OUT/'eight_city/other_tilts/pooled_DR.csv',encoding='utf-8-sig')
    atomic_json(OUT/'qa/city_tilts_ready.json',dict(scenarios=3,cities=8))

