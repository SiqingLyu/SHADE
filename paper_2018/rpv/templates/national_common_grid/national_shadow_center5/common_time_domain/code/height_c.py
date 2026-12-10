"""Re-evaluate paired-height samples using the city product's common UTC eligibility at each original receiver."""
from city_chain import OUT,ROOT,OLD,runner,atomic_json,read_json,Affine
import ast,sys,time
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
p=runner.p
def prepare(city,project,shape,tr,area):
    root=project/'height'/city;prep=read_json(root/'PREPARED.json')
    if 'reuse_fixed_geometry' in prep:
        raw=Path(prep['reuse_fixed_geometry']);cfg=read_json(raw/'experiment_config.json')
        z=np.load(raw/'roof_queries.npz');rt=Affine(*cfg['product_10m_transform'][:6])
        lon,lat=rt*(z['roof_cols']+.5,z['roof_rows']+.5)
        row=np.floor((lat-tr.f)/tr.e).astype(int);col=np.floor((lon-tr.c)/tr.a).astype(int)
        ids=row*shape[1]+col;patch=[(cfg['tile'].replace('.','p'),np.ones(len(ids),bool))]
        samples=raw/'paired_1m_SHADE_samples'
    else:
        z=np.load(root/'roof_queries.npz');ids=z['cell_ids'];samples=root/'shadow_samples'
        tile=z['tile'];tags=np.rint(tile[:,0]*10).astype(int)*1000+np.rint(tile[:,1]*10).astype(int)
        patch=[(f'{(tag//1000)/10:.1f}_{(tag%1000)/10:.1f}'.replace('.','p'),tags==tag) for tag in np.unique(tags)]
    cells=np.flatnonzero(area.sum(0)>0)
    loc=np.searchsorted(cells,ids);np.testing.assert_array_equal(cells[loc],ids)
    group=(z['class_code'].astype(int)-1)*len(cells)+loc;mass=z['pixel_area_m2']
    shape2=(4,len(cells))
    def reduce(index):return np.bincount(group[index],weights=mass[index],minlength=4*len(cells)).reshape(shape2)
    roofs=[reduce(mask) for _,mask in patch]
    np.testing.assert_allclose(sum(roofs),area.reshape(4,-1)[:,cells],rtol=1e-9,atol=1e-5)
    parts=[(mask,read_json(p.TEMPORAL/'patches'/key/'COMPLETE.json')['eligible_UTC'],roof) for (key,mask),roof in zip(patch,roofs)]
    def period(m,d):
        raw=np.load(samples/f'{m:02}_{d:02}.npz')['combined_sunlit']
        assert raw.shape==(2,len(group))
        old=np.load(root/'sunlit_area'/f'{m:02}_{d:02}.npz')['sunlit_area'].reshape(2,24,4,-1)[:,:,:,cells]
        sun=old.copy();gates=np.zeros((24,*shape2))
        for h in range(24):
            u,uh=p.temporal_index(pd.Timestamp(2018,m,d,h),representative=True)
            on=[(int(bits[u])>>uh)&1 for _,bits,_ in parts]
            if all(on):gates[h]=sum(roofs);continue
            if not any(on):sun[:,h]=0;continue
            eligible=np.zeros(len(group),bool)
            for active,(mask,bits,roof) in zip(on,parts):
                if active:eligible|=mask;gates[h]+=roof
            for k in range(2):
                sun[k,h]=reduce(eligible & ((raw[k]&(1<<h))!=0))
        assert np.all(sun<=gates[None]+1e-4)
        return old,sun,gates
    return cells,period
def height_integrate(city,project,area,fac,f,tr,mshape,weather,factors,cells):
    chosen,period=prepare(city,project,mshape,tr,area);np.testing.assert_array_equal(cells,chosen)
    bf=f['BF'].reshape(4,-1)[:,cells]
    factors=factors.reshape(2,4,-1)[:,:,cells]
    basearea=area.reshape(4,-1)[:,cells]
    physical=np.zeros((2,2,4));gen=np.zeros((2,2,8760,4));check=np.zeros_like(physical)
    last=None
    for i,t in enumerate(p.H):
        rad,cf=weather.fields(i)
        if not (np.any(rad) or np.any(cf)):continue
        key=(t.month,(5,15,25)[min((t.day-1)//10,2)])
        if last!=key:old,sun,gates=period(*key);last=key
        dyn=sun[:,t.hour];stat=bf*gates[t.hour]
        physical[:,0]+=(dyn*rad).sum(-1);physical[:,1]+=(stat*rad).sum(-1)
        gen[:,0,i]=(dyn*factors*cf).sum(-1);gen[:,1,i]=(stat*factors*cf).sum(-1)
        check[:,0]+=(old[:,t.hour]*rad).sum(-1);check[:,1]+=(bf*basearea*rad).sum(-1)
    prior=np.load(project/'experiments/height'/city/'state.npz')['physical']
    error=np.max(np.abs(check-prior)/np.maximum(prior,1))
    # Report numerical registration separately from the common-support change.
    assert error<.0005,(city,error)
    return physical,gen,float(error)
def one(task):
    scheme,city=task
    runner.STATE.update(scheme=scheme,pf=OLD/'PF'/('PF_'+scheme+'.tif'))
    dest=OUT/'eight_city'/scheme
    path=OLD/'schemes'/scheme/('adapted_height_'+city+'.py')
    src=path.read_text('utf8');a=src.index('    gen = np.zeros(');b=src.index('    scope = dict(',a)
    src=src[:a]+"    physical,gen,error=height_integrate(city,project,area,fac,f,m.transform,m.shape,weather,factors,cells)\n"+src[b:]
    src=src.replace("state['physical'][0]","physical[0]").replace("state['physical'][1]","physical[1]").replace("physical=state['physical']","physical=physical").replace('fixed_prediction_theta=True','fixed_prediction_theta=True,ungated_physical_max_relative=error,gate=\"city product both eligible per native patch\"')
    ns=dict(np=np,pd=pd,Path=Path,json=__import__('json'),p=p,ROOT=ROOT,OUT=dest,Affine=Affine,ast=ast,TYPES=p.TYPES,new=SimpleNamespace(NewWeather=runner.SchemeWeather),height_integrate=height_integrate,update_factors=runner.update_factors)
    exec(compile(src,str(path),'exec'),ns);ns['height'](city);return [scheme,city]
if __name__=='__main__':
    try:
        tasks=[(s,c) for s in runner.SCHEMES for c in runner.CITIES]
        with ProcessPoolExecutor(max_workers=2) as pool:
            for i,k in enumerate(pool.map(one,tasks),1):atomic_json(OUT/'qa/height_progress.json',dict(completed=i,last=k,total=len(tasks)))
    except Exception as exc:
        atomic_json(OUT/'qa/height_failure.json',dict(error=repr(exc)));raise

