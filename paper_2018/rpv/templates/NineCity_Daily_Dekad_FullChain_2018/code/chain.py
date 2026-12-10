"""2018 BJT daily-vs-dekad sensitivity through frozen four-stage city chains."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','GDAL_NUM_THREADS']:os.environ.setdefault(key,'1')
import ast,json,time,hashlib,traceback
import concurrent.futures as futures
from typing import Dict,Tuple
from pathlib import Path
import numpy as np
import pandas as pd
from rasterio.transform import Affine
from settings import *
from bitmap_io import read_json,atomic_json
from weather import Weather,H

def temporal_index(t,representative=False):
    day=t.replace(hour=0,minute=0,second=0)
    if representative:day=day.replace(day=(5,15,25)[min((day.day-1)//10,2)])
    idx=(day-pd.Timestamp('2017-12-31')).days
    # UTC output day before BJT date supplies the first eight BJT hours.
    return (idx-1,t.hour+16) if t.hour<8 else (idx,t.hour-8)

def frozen_optimizer():
    path=BASE/'beijing_2018_chain/code/originals/dynamic.py'
    tree=ast.parse(path.read_text(encoding='utf-8-sig'));scope=dict(np=np,pd=pd,Dict=Dict,Tuple=Tuple)
    names=['top5_mean','capital_recovery_factor','evaluate_theta','optimize_single_case']
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(path),'exec'),scope)
    return scope,path

def economic(city,cfg,physical,gen,capacity,out):
    code,source=frozen_optimizer();origin=FROZEN/'cities'/city
    loads=pd.read_csv(origin/'hourly_load_2018.csv');prices=pd.read_csv(origin/'retail_prices_used_2018.csv')
    ld=np.stack([loads['load_'+t+'_kWh'] for t in TYPES],1);pr=np.stack([prices[t] for t in TYPES],1)
    rows=[];optim=[];best_static={};daily_theta=np.zeros((2,4));crf=code['capital_recovery_factor'](cfg['DISCOUNT_RATE'],cfg['LIFETIME_YEARS'])
    for scene in range(2):
        for method in range(2):
            for j,typ in enumerate(TYPES):
                if method==1 and j in best_static:best=best_static[j]
                else:
                    best,_,scan=code['optimize_single_case'](cfg,typ,gen[scene,method,:,j],ld[:,j],pr[:,j],capacity[j])
                    folder=out/'optimization'/SCENES[scene]/['dynamic','static'][method];folder.mkdir(parents=True,exist_ok=True)
                    scan.to_csv(folder/('theta_scan_'+typ+'.csv'),index=False,encoding='utf-8-sig')
                    if method==1:best_static[j]=best
                if scene==0:daily_theta[method,j]=best['theta']
                data=dict(city=city,scene=SCENES[scene],method=['dynamic','static'][method],type=typ)
                optim.append(dict(**data,capacity_kw=capacity[j],**best))
                investment=best['installed_kw']*1000*cfg['INVESTMENT_COST_CNY_PER_W']
                val=dict(physical=physical[scene,method,j],technical=float(gen[scene,method,:,j].sum()),
                    deployable=best['total_generation_kWh'],installed_capacity=best['installed_kw'],
                    revenue=best['annual_revenue_cny'],net_revenue=best['vos_total_cny_per_year'],
                    lifetime_gross=cfg['LIFETIME_YEARS']*best['annual_revenue_cny'],
                    lifetime_net=cfg['LIFETIME_YEARS']*best['annual_revenue_cny']-investment,
                    NPV=best['annual_revenue_cny']/crf-investment)
                if not np.isclose(val['revenue']-investment*crf,val['net_revenue'],rtol=1e-10,atol=.01):raise AssertionError('Cashflow does not close')
                rows.extend(dict(**data,stage=k,value=float(v)) for k,v in val.items())
        print('ECONOMIC_COMPLETE',city,SCENES[scene],flush=True)
    fixed=[]
    for method in range(2):
        for j,typ in enumerate(TYPES):
            best=code['evaluate_theta'](cfg,float(daily_theta[method,j]),gen[1,method,:,j],ld[:,j],pr[:,j],capacity[j])
            ramp=cfg['RAMP_MULTIPLIER_INDUSTRY_MEANLOAD']*ld[:,j].mean() if typ=='industry' else cfg['RAMP_MULTIPLIER_UR_PB_RR']*best['max_ramp_pre']
            feasible=best['self_consumption_ratio']>=cfg['SELF_CONSUMPTION_MIN'] and best['max_ramp_post']<=ramp and best['peak_feed']<=cfg['FEEDIN_PEAK_MULTIPLIER']*best['peak_pre']
            fixed.append(dict(city=city,scene='dekad_fixed_daily_theta',method=['dynamic','static'][method],type=typ,feasible=bool(feasible),**best))
    frame=pd.DataFrame(rows);totals=frame.groupby(['city','scene','method','stage'],as_index=False).value.sum();totals['type']='total'
    frame=pd.concat([frame,totals],ignore_index=True);frame.to_csv(out/'chain_values.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(optim).to_csv(out/'theta_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(fixed).to_csv(out/'fixed_daily_theta_counterfactual.csv',index=False,encoding='utf-8-sig')
    return dict(optimizer_source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        fixed_theta_feasibility_violations=sum(not x['feasible'] for x in fixed))

def process_city(city):
    out=ROOT/'cities'/city;out.mkdir(parents=True,exist_ok=True);marker=out/'COMPLETE.json'
    if marker.exists() and read_json(marker).get('status')=='complete':return read_json(marker)
    start=time.monotonic();origin=FROZEN/'cities'/city;f=dict(np.load(origin/'frozen_factors.npz'));cfg=read_json(origin/'run_config_frozen.json')['config']
    codes=np.load(origin/'group_codes.npy');shape=f['roof_area'].shape[1:];ncells=int(np.prod(shape));typ=codes//ncells;cells=codes%ncells
    unique,inverse=np.unique(cells,return_inverse=True);weather=Weather(city,unique,shape,Affine(*f['transform'][:6]));checks=weather.verify()
    atomic_json(out/'weather_registration_checks.json',checks)
    factors=(f['DF']*f['PF'][None]*cfg['POWER_DENSITY_KW_M2']).ravel()[codes];area=f['roof_area'].ravel()[codes];bf=f['BF'].ravel()[codes]
    capacity=np.bincount(typ,weights=area*factors,minlength=4);partials=[];reconstructed=np.zeros(len(codes))
    for task in read_json(FROZEN/'audit/patch_blueprints.json'):
        if task['city']!=city:continue
        sid=task['site'];done=read_json(ROOT/'patches'/sid/'COMPLETE.json')
        if done['status']!='complete' or done['days']!=366:raise ValueError('Incomplete UTC temporal support')
        g=np.load(task['geometry']);pos=np.searchsorted(codes,g['group_codes'])
        if not np.array_equal(codes[pos],g['group_codes']):raise ValueError('Frozen grouping changed')
        np.add.at(reconstructed,pos,np.bincount(g['group'],weights=g['area'],minlength=len(pos)))
        partials.append((pos,np.load(done['array'],mmap_mode='r')))
    if not np.allclose(reconstructed,area,rtol=1e-10,atol=1e-5):raise AssertionError('City original roof support changed')
    maps=np.zeros((2,2,len(codes)));techmaps=np.zeros_like(maps);gen=np.zeros((2,2,8760,4));lastday=None;cache=None;last=time.monotonic()
    rep_checks=[];daily_difference=np.zeros((365,2))
    for i,t in enumerate(H):
        ghi,cfv=weather.fields(i)
        if not (np.any(ghi) or np.any(cfv)):continue
        ghi=ghi[inverse];cfv=cfv[inverse]
        if t.date()!=lastday:
            cache=np.zeros((2,24,len(codes)))
            for scene in range(2):
                for hour in range(24):
                    u,h=temporal_index(t.replace(hour=hour),scene==1)
                    for pos,part in partials:cache[scene,hour,pos]+=part[u,h]
            if np.any(cache<0) or np.any(cache>area[None,None]+1e-4):raise AssertionError('Temporal sunlit areas exceed common rooftops')
            if t.day in [5,15,25]:
                if not np.array_equal(cache[0],cache[1]):raise AssertionError('Representative dates differ from corresponding daily dates')
                rep_checks.append(str(t.date()))
            lastday=t.date()
        a=cache[:,t.hour]
        dphy=a*ghi[None];dtech=a*(cfv*factors)[None];sphy=area*bf*ghi;stech=area*bf*factors*cfv
        maps[:,0]+=dphy;maps[:,1]+=sphy[None];techmaps[:,0]+=dtech;techmaps[:,1]+=stech[None]
        for scene in range(2):gen[scene,0,i]=np.bincount(typ,weights=dtech[scene],minlength=4)
        gen[:,1,i]=np.bincount(typ,weights=stech,minlength=4)
        daily_difference[t.dayofyear-1,0]+=dphy[0].sum();daily_difference[t.dayofyear-1,1]+=dphy[1].sum()
        if time.monotonic()-last>30:print('CITY_HOURS',city,i,'/8760',round(time.monotonic()-start,1),'s',flush=True);last=time.monotonic()
    physical=np.zeros((2,2,4));tech=np.zeros_like(physical)
    for scene in range(2):
        for method in range(2):
            physical[scene,method]=np.bincount(typ,weights=maps[scene,method],minlength=4)
            tech[scene,method]=np.bincount(typ,weights=techmaps[scene,method],minlength=4)
    if not np.allclose(tech,gen.sum(2),rtol=1e-10,atol=.02):raise AssertionError('Hourly/annual technical energy closure failed')
    if not np.array_equal(gen[0,1],gen[1,1]) or not np.array_equal(physical[0,1],physical[1,1]):raise AssertionError('Static result changes with temporal shadow sampling')
    prior=np.load(read_json(origin/'input_sources.json')['prior']);expectedp=prior['physical'][1].sum((1,2));expectedg=prior['generation'][1]
    repro=dict(physical_max_relative_error=float(np.max(abs(physical[0,1]-expectedp)/np.maximum(abs(expectedp),1))),
        generation_max_abs_hourly_kwh=float(np.max(abs(gen[0,1]-expectedg))),
        generation_annual_relative_error=float(abs(gen[0,1].sum()-expectedg.sum())/expectedg.sum()))
    if not np.allclose(physical[0,1],expectedp,rtol=2e-7,atol=1) or not np.allclose(gen[0,1],expectedg,rtol=2e-7,atol=.02):raise AssertionError('Frozen static baseline cannot be reproduced: '+str(repro))
    np.savez_compressed(out/'annual_state.npz',physical=physical,technical=tech,generation=gen,capacity_kw=capacity,
        physical_maps=maps,technical_maps=techmaps,group_codes=codes,master_shape=np.array(shape),transform=f['transform'])
    pd.DataFrame(weather.logs).to_csv(out/'weather_missing_daytime_repair.csv',index=False,encoding='utf-8-sig')
    dayframe=pd.DataFrame(daily_difference,columns=['daily_kWh','dekad_kWh']);dayframe['date']=pd.date_range('2018-01-01',periods=365).strftime('%Y-%m-%d')
    dayframe['difference_kWh']=dayframe.dekad_kWh-dayframe.daily_kWh
    dayframe.to_csv(out/'daily_physical_comparison.csv',index=False,encoding='utf-8-sig')
    econ=economic(city,cfg,physical,gen,capacity,out)
    result=dict(status='complete',city=city,hours=8760,patches=len(partials),roof_area_m2=float(area.sum()),
        shared_C0=True,original_roof_support_reconstructed=True,static_identical=True,
        static_frozen_reproduction=repro,representative_date_identity_checks=rep_checks,
        source_GDAL_parity_checks=len(checks),economics=econ,seconds=time.monotonic()-start)
    atomic_json(marker,result);print('CITY_COMPLETE',city,result['seconds'],flush=True);return result

def watch(workers=2):
    tasks=read_json(FROZEN/'audit/patch_blueprints.json');pending=list(CITIES);running={};results=[];errors=[];last=0
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or running:
            for city in pending[:]:
                if len(running)>=workers:break
                if all((ROOT/'patches'/t['site']/'COMPLETE.json').exists() for t in tasks if t['city']==city):
                    running[pool.submit(process_city,city)]=city;pending.remove(city);print('CITY_START',city,flush=True)
            for future in list(running):
                if not future.done():continue
                city=running.pop(future)
                try:results.append(future.result())
                except Exception:errors.append(dict(city=city,error=traceback.format_exc()));print('CITY_ERROR',errors[-1],flush=True)
                atomic_json(ROOT/'audit/chain_progress.json',dict(complete=len(results),failed=len(errors),pending=pending,running=list(running.values()),errors=errors))
            marker=ROOT/'audit/AGGREGATE_COMPLETE.json'
            if pending and not running and marker.exists() and read_json(marker)['status']!='complete':
                errors.append(dict(error='Aggregate incomplete; remaining cities not started'));break
            if time.monotonic()-last>45:print('CHAIN_WAIT',pending,list(running.values()),flush=True);last=time.monotonic()
            if pending or running:time.sleep(3)
    atomic_json(ROOT/'audit/CHAIN_COMPLETE.json',dict(status='complete' if len(results)==9 and not errors else 'incomplete',cities=results,errors=errors))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--city',choices=CITIES);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    process_city(a.city) if a.city else watch(a.workers)
