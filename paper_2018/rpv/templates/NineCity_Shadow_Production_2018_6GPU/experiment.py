#!/usr/bin/env python3
"""Produce only: daily and 5/15/25 representative UTC24 sunlight bitmaps."""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from common import ROOT,atomic_json,calendar_dates,dekad,product_path,read_json,validate_tif
from common import production_dates,representative_dates

def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['plan','produce','verify'])
    p.add_argument('--config',default=str(ROOT/'config.json'))
    p.add_argument('--sites-file',default=str(ROOT/'sites.json'))
    p.add_argument('--sites',nargs='+',help='Exact lower-left patch IDs; omitted means all selected city patches.')
    p.add_argument('--cities',nargs='+',help='City names as used in the input data (e.g. Nanjing, Shanghai, Xi\'an); defaults to all nine.')
    p.add_argument('--products',nargs='+',choices=['building','terrain'],default=['building','terrain'])
    p.add_argument('--out-root',help='Override full directory; default Experiments/NineCity_2018_daily_dekad_6GPU_v1.')
    p.add_argument('--building-root',action='append',help='CBRA_NoS floors only; overrides config roots.')
    p.add_argument('--dem-root',action='append',help='China_0p5_DEM_SRTM_30m roots; overrides config roots.')
    p.add_argument('--months',type=int,nargs='+',help='Optional full-month subset for smoke production.')
    p.add_argument('--days',type=int,nargs='+',help='Smoke only; representative dates for selected periods must be included.')
    p.add_argument('--devices',type=int,nargs='+',default=[0,1,2,3,4,5])
    p.add_argument('--backend',choices=['cuda','cpu'],default='cuda',help='CPU is explicit and intended only for tiny tests; never an automatic fallback.')
    p.add_argument('--batch-dates',type=int,default=2)
    p.add_argument('--gpu-memory-fraction',type=float,default=.65)
    p.add_argument('--memory-gb',type=float,default=0.,help='Total host budget across workers; 0 uses 50%% currently available RAM.')
    p.add_argument('--nvrtc-lib',help='Optional existing NVRTC library; no installation or upgrades are performed.')
    p.add_argument('--verify-existing',choices=['quick','full'],default='quick')
    p.add_argument('--overwrite',action='store_true',help='Only then may incompatible files inside the experiment directory be replaced.')
    p.add_argument('--allow-incomplete-inputs',action='store_true',help='Run ready tasks, but report an incomplete result if other sites fail preflight.')
    p.add_argument('--allow-missing-buffer',action='store_true',help='Explicitly allow absent buffer-only tiles as 0; central source coverage is always mandatory.')
    p.add_argument('--progress-seconds',type=float,default=30.)
    return p.parse_args(argv)

def verify_products(cfg,sites,root,products,dates,full=False):
    rows=[]
    for site in sites:
        for product in products:
            manifest=Path(root)/'manifests'/f'{site["id"]}_{product}.json'
            signature=read_json(manifest)['signature'] if manifest.is_file() else '__missing_manifest__'
            representatives=representative_dates(dates,cfg)
            for kind,selected in [('daily',dates),('dekad',representatives)]:
                for date in selected:
                    path=product_path(root,site['id'],product,date,kind)
                    good,reason=validate_tif(path,signature,date,full)
                    rows.append(dict(site=site['id'],product=product,kind=kind,date=date.isoformat(),path=str(path),status='ok' if good else reason))
    destination=Path(root)/'audit'/'product_inventory.csv';destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(expected=len(rows),ok=sum(r['status']=='ok' for r in rows),not_ok=sum(r['status']!='ok' for r in rows),
                 full_block_read=full,note='File/format/bit validity only; no accuracy, temporal comparison or radiation calculation.')
    atomic_json(Path(root)/'audit'/'verification.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
    return 0 if summary['not_ok']==0 else 2

def main(argv=None):
    a=arguments(argv);cfg=read_json(a.config);sites=read_json(a.sites_file)
    if a.cities:
        unknown=set(a.cities)-{c for s in sites for c in s.get('cities',[])}
        if unknown:raise ValueError('Unknown cities: '+','.join(sorted(unknown)))
        sites=[s for s in sites if set(s.get('cities',[]))&set(a.cities)]
    if len(set(a.products))!=len(a.products):raise ValueError('Duplicate products would create duplicate output tasks.')
    if len({s['id'] for s in sites})!=len(sites):raise ValueError('Site codes must be unique.')
    if a.sites:
        unknown=set(a.sites)-{s['id'] for s in sites}
        if unknown:raise ValueError('Unknown sites: '+','.join(sorted(unknown)))
        sites=[s for s in sites if s['id'] in a.sites]
    if not sites:raise ValueError('No selected sites.')
    if a.building_root:cfg['building_roots']=a.building_root
    if a.dem_root:cfg['dem_roots']=a.dem_root
    if a.allow_missing_buffer:cfg['allow_missing_buffer']=True
    for key in ('window_degrees','buffer_degrees_each_side','floor_height_m','building_resolution_m','min_solar_elevation_deg'):
        if not math.isfinite(cfg[key]):raise ValueError('Nonfinite configuration: '+key)
    if cfg['window_degrees']!=.5:raise ValueError('This experiment fixes nominal output windows to 0.5 degrees.')
    if cfg['floor_height_m']!=3.:raise ValueError('CBRA input is floors; the confirmed conversion is exactly 3m per floor.')
    if cfg['representative_days']!=[5,15,25]:raise ValueError('Confirmed representative days are 5,15,25.')
    if not 0<=cfg['min_solar_elevation_deg']<90 or cfg['buffer_degrees_each_side']<0 or cfg['building_resolution_m']<=0:raise ValueError('Invalid spatial/solar configuration.')
    if a.months and (len(set(a.months))!=len(a.months) or not all(1<=m<=12 for m in a.months)):raise ValueError('Invalid/duplicate months.')
    if a.days and (len(set(a.days))!=len(a.days) or not all(1<=d<=31 for d in a.days)):raise ValueError('Invalid/duplicate days.')
    if len(set(a.devices))!=len(a.devices) or min(a.devices)<0:raise ValueError('GPU ordinals must be unique and nonnegative.')
    if a.batch_dates<1 or not 0<a.gpu_memory_fraction<1 or a.memory_gb<0 or a.progress_seconds<=0:raise ValueError('Invalid runtime budget.')
    root=Path(a.out_root or str(Path(cfg['output_root'])/cfg['experiment_name'])).resolve()
    for path in cfg['building_roots']+cfg['dem_roots']:
        source=Path(path).resolve()
        if source==root or source in root.parents or root in source.parents:raise ValueError('Input and output trees must be separate.')
    print('EXPERIMENT',root,flush=True)
    dates=production_dates(cfg,a.months,a.days)
    if not dates:raise ValueError('No valid selected dates.')
    representatives=set(representative_dates(dates,cfg))
    if not representatives<=set(dates):raise ValueError('Partial date list must include the representative date of each included dekad.')
    if a.command=='verify':return verify_products(cfg,sites,root,a.products,dates,a.verify_existing=='full')
    from produce import build_plan,run_production
    plan=build_plan(cfg,sites,root,a.products,a.months,a.days)
    print('PLAN',dict(ready_tasks=len(plan['tasks']),input_errors=len(plan['input_errors']),daily=plan['expected_daily_files'],dekad=plan['expected_dekad_files']),flush=True)
    for error in plan['input_errors']:print('INPUT_ERROR',error,flush=True)
    for assumption in plan.get('input_assumptions',[]):print('INPUT_ASSUMPTION',assumption,flush=True)
    if a.command=='plan':return 0 if not plan['input_errors'] else 2
    options=dict(backend=a.backend,batch_dates=a.batch_dates,gpu_memory_fraction=a.gpu_memory_fraction,
                 host_budget_bytes=int(a.memory_gb*1024**3),nvrtc_lib=a.nvrtc_lib,overwrite=a.overwrite,
                 verify=a.verify_existing,progress_seconds=a.progress_seconds)
    summary=run_production(plan,root,options,a.devices,a.allow_incomplete_inputs)
    return 0 if summary['status']=='complete' else 2

if __name__=='__main__':
    import signal
    # Explicitly reset SIGINT: background shells can inherit an ignored signal.
    signal.signal(signal.SIGINT,signal.default_int_handler)
    if hasattr(signal,'SIGTERM'):signal.signal(signal.SIGTERM,signal.default_int_handler)
    try:sys.exit(main())
    except KeyboardInterrupt:sys.exit(130)
