"""GPU-resident production adapter; unchanged rounded-shift shader and solar model."""
from __future__ import annotations
import datetime as dt
import hashlib
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from types import SimpleNamespace
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','GDAL_NUM_THREADS'):
    os.environ[_name]='1'
import numpy as np
import rasterio
from rasterio.transform import Affine,array_bounds
from common import ROOT,UTC,VERSION,atomic_json,atomic_tif,calendar_dates,code_signature,dekad,digest,file_fingerprint,output_lock,product_path,validate_tif
from inputs import bounds_for_site,expand,catalogue,source_headers,grid_spec,coverage_mask,prepare
from common import production_dates,representative_dates

def build_plan(cfg,sites,root,products,months=None,days=None):
    start=time.monotonic();tasks=[];errors=[];assumptions=[];indices={}
    for product in products:
        indices[product]=catalogue(cfg['building_roots'] if product=='building' else cfg['dem_roots'],product)
    dates=production_dates(cfg,months,days)
    for site in sites:
        for product in products:
            try:
                zero_missing_buildings=product=='building' and cfg.get('building_missing_tiles_as_zero',False)
                headers=source_headers(indices[product],expand(bounds_for_site(site,cfg),cfg['buffer_degrees_each_side']),product,
                                       allow_empty=zero_missing_buildings)
                grid=grid_spec(site,product,headers,cfg)
                # Ceil-to-pixel padding can extend slightly beyond the nominal box.
                # Select neighbours against the grid actually read, not only +/-0.1 deg.
                headers=source_headers(indices[product],array_bounds(*grid['shape'],Affine(*grid['transform'][:6])),product,
                                       allow_empty=zero_missing_buildings)
                cover=coverage_mask(headers,grid)
                r0,r1,c0,c1=grid['crop']
                if not cover[r0:r1,c0:c1].all() and not zero_missing_buildings:raise FileNotFoundError('Source file footprints do not cover the output window.')
                if not cover.all() and not (cfg['allow_missing_buffer'] or zero_missing_buildings):raise FileNotFoundError('Missing buffered source file coverage.')
                if zero_missing_buildings and not cover.all():
                    assumptions.append(dict(site=site['id'],product=product,rule='user_assumption_missing_CBRA_file_equals_zero_floors',
                                            source_tiles=len(headers),output_source_coverage_fraction=float(cover[r0:r1,c0:c1].mean()),
                                            full_grid_source_coverage_fraction=float(cover.mean())))
                paths=[h['path'] for h in headers]
                tasks.append(dict(site=site,product=product,sources=headers,grid=grid,input_fingerprint=file_fingerprint(paths),dates=[d.isoformat() for d in dates]))
            except Exception as exc:errors.append(dict(site=site['id'],product=product,error=f'{type(exc).__name__}: {exc}'))
    reps=set(representative_dates(dates,cfg))
    plan=dict(version=VERSION,cfg=cfg,code_signature=code_signature(),tasks=tasks,input_errors=errors,input_assumptions=assumptions,
              dates_per_task=len(dates),representative_dates_per_task=len(reps),year=cfg['year'],
              expected_daily_files=len(tasks)*len(dates),expected_dekad_files=len(tasks)*len(reps),
              estimated_uncompressed_bitmap_bytes=sum(math.prod(t['grid']['output_shape'])*4*(len(dates)+len(reps)) for t in tasks),
              full_calendar_year=months is None and days is None,planning_seconds=time.monotonic()-start,
              note='Header/source coverage checked; pixel validity and height QA are checked in produce.')
    atomic_json(Path(root)/'audit'/'plan.json',plan)
    with (Path(root)/'audit'/'sites_plan.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv
        columns=['site','product','region','longitude','latitude','rows','columns','dx_m','dy_m','source_tiles','daily_files','dekad_files']
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for t in tasks:
            writer.writerow(dict(site=t['site']['id'],product=t['product'],region=t['site']['region'],longitude=t['site']['longitude'],
                                 latitude=t['site']['latitude'],rows=t['grid']['output_shape'][0],columns=t['grid']['output_shape'][1],
                                 dx_m=t['grid']['dx'],dy_m=t['grid']['dy'],source_tiles=len(t['sources']),daily_files=len(dates),dekad_files=len(reps)))
    return plan

def source_modules():
    vendor=str(ROOT/'vendor')
    if vendor not in sys.path:sys.path.insert(0,vendor)
    import building_cpu_reference as ref
    from resident_engine import Engine,sun_jobs
    return ref,Engine,sun_jobs

def save_prepared(root,task,p,signature,overwrite):
    base=Path(root)/'prepared'/task['site']['id']/task['product']/signature[:16]
    tr=Affine(*task['grid']['out_transform'][:6])
    for name,array in [('height_m',p.center_height),('primary_mask',p.primary.astype(np.uint8)),('original_height_valid',p.original_valid_center.astype(np.uint8))]:
        path=base/(name+'.tif')
        if path.exists() and not overwrite:
            with rasterio.open(path) as src:
                if src.tags().get('EXPERIMENT_SIGNATURE')!=signature or not np.array_equal(src.read(1),array):raise FileExistsError('Prepared input cache conflict: '+str(path))
        else:atomic_tif(path,array,tr,dict(EXPERIMENT_SIGNATURE=signature,ROLE=name),overwrite=overwrite)
    info=dict(site=task['site'],product=task['product'],signature=signature,grid=task['grid'],prepared_dir=str(base),qa=p.metadata)
    atomic_json(Path(root)/'manifests'/f'{task["site"]["id"]}_{task["product"]}.json',info)
    return info

def bitmap_tags(task,cfg,signature,date,eligible,kind):
    tags=dict(EXPERIMENT_SIGNATURE=signature,VERSION=VERSION,SITE_ID=task['site']['id'],PRODUCT=task['product'],DATE_UTC=date.isoformat(),
              ELIGIBLE_UTC_BITMASK=eligible,MIN_SOLAR_ELEVATION_DEG=cfg['min_solar_elevation_deg'],SAMPLE_KIND=kind,
              BIT_SEMANTICS='bit0=UTC00 ... bit23=UTC23; 1=sunlit; 0=shade OR ineligible; use ELIGIBLE_UTC_BITMASK',
              HEIGHT_POLICY='floors_x3_float32_uncapped' if task['product']=='building' else 'native_DEM_nodata_to_zero_receivers',
              SOURCE_GEO_POLICY='filename_lower_left_0.5deg_north_up_EPSG4326_v2' if task['product']=='building' else 'native_DEM_georeferencing',
              MISSING_TILE_POLICY='user_assumption_zero_floors' if task['product']=='building' and cfg.get('building_missing_tiles_as_zero',False) else 'strict',
              NOMINAL_BOUNDS=str(task['grid']['nominal_bounds']),OUTPUT_GRID='frozen full-chain CBRA roof grid; native DEM; no packed-bit interpolation')
    if kind=='dekad_representative':
        period=dekad(date,cfg['representative_days'])
        tags.update(DEKAD_START=period['start'].isoformat(),DEKAD_END=period['end'].isoformat(),DEKAD_DAYS=period['days'],
                    APPROXIMATION='One independently date-simulated representative copied from daily; NOT the daily mean.')
    return tags

def ensure_bitmap(path,data,task,cfg,signature,date,eligible,kind,overwrite):
    exists,reason=validate_tif(path,signature,date,full=False)
    if exists and not overwrite:return 'already_complete'
    if Path(path).exists() and not overwrite:raise FileExistsError(f'{path}: {reason}; use a new experiment directory or explicit --overwrite.')
    atomic_tif(path,data,Affine(*task['grid']['out_transform'][:6]),bitmap_tags(task,cfg,signature,date,eligible,kind),
               valid=task.get('_output_valid',np.ones(data.shape,bool)),overwrite=overwrite,compress=cfg['compression'])
    return 'generated'

def process_task(task,cfg,root,options,engine,publish):
    ref,_,sun_jobs=source_modules();p=prepare(task,cfg)
    # Missing DEM pixels may be zero-height simulation receivers, but must not
    # become valid observations in later rooftop energy statistics.
    task['_output_valid']=p.original_valid_center if task['product']=='terrain' else np.ones(p.center_height.shape,bool)
    signature=digest(dict(code=options['code_signature'],cfg=cfg,site=task['site'],product=task['product'],content=p.content_hash))
    dates=[dt.date.fromisoformat(s) for s in task['dates']]
    args=SimpleNamespace(min_solar_elevation_deg=cfg['min_solar_elevation_deg'],sun_min_z=cfg['sun_min_z'],bit_value='sunlit',
                         gpu_memory_fraction=options['gpu_memory_fraction'],prefetch=False,_host_budget_bytes=options['host_budget_bytes'])
    _,eligible_masks=sun_jobs(task['site']['longitude']-.25,task['site']['latitude']-.25,dates,args)
    eligible_map={d:m for d,m in zip(dates,eligible_masks)}
    representative_set=set(representative_dates(dates,cfg))
    if not representative_set<=set(dates):
        raise ValueError('Requested partial day selection omits a representative date. Include all 5/15/25 or select complete months.')
    pending=[];skipped=0
    for date in dates:
        path=product_path(root,task['site']['id'],task['product'],date)
        good,reason=validate_tif(path,signature,date,full=options['verify']=='full')
        if good and not options['overwrite']:
            skipped+=1
            if date in representative_set:
                dest=product_path(root,task['site']['id'],task['product'],date,'dekad')
                with rasterio.open(path) as src:data=src.read(1)
                ensure_bitmap(dest,data,task,cfg,signature,date,eligible_map[date],'dekad_representative',False)
        else:
            if path.exists() and not options['overwrite']:raise FileExistsError(f'{path}: {reason}')
            pending.append(date)
    save_prepared(root,task,p,signature,options['overwrite'])
    publish(dict(type='skipped',site=task['site']['id'],product=task['product'],count=skipped))
    def callback(array,batch,masks):
        r0,r1,c0,c1=task['grid']['crop']
        for i,date in enumerate(batch):
            data=np.ascontiguousarray(array[i,r0:r1,c0:c1],dtype=np.uint32)
            dest=product_path(root,task['site']['id'],task['product'],date)
            ensure_bitmap(dest,data,task,cfg,signature,date,masks[i],'daily',options['overwrite'])
            if date in representative_set:
                ensure_bitmap(product_path(root,task['site']['id'],task['product'],date,'dekad'),data,task,cfg,signature,date,masks[i],'dekad_representative',options['overwrite'])
            publish(dict(type='generated',site=task['site']['id'],product=task['product'],date=date.isoformat(),count=1))
    if pending:
        if options['backend']=='cuda':
            engine.process(p,task['site']['longitude']-.25,task['site']['latitude']-.25,pending,'prepared',str(root),args,
                           batch_dates=options['batch_dates'],callback=callback)
        else:
            for date in pending:
                jobs,masks=sun_jobs(task['site']['longitude']-.25,task['site']['latitude']-.25,[date],args)
                packed=np.zeros(p.surface.shape,np.uint32)
                for _,hour,v in jobs:
                    shadow=ref.project_shadow_cpu(p.surface,v,p.dx,p.dy)
                    packed[shadow==0]|=np.uint32(1<<hour)
                callback(packed[None],[date],masks)
    return dict(signature=signature,qa=p.metadata,pending=len(pending),skipped=skipped)

def worker(device,tasks,events,cfg,root,options,lock_copy=None):
    engine=None;held=None
    def watchdog():
        parent=mp.parent_process()
        while parent is not None:
            if not parent.is_alive():os._exit(130)
            time.sleep(.25)
    try:
        if lock_copy is not None:held=os.fdopen(lock_copy.detach(),'rb')
        threading.Thread(target=watchdog,daemon=True).start()
        if options['backend']=='cuda':
            _,Engine,_=source_modules();engine=Engine(device,Path(root)/'cuda_cache',options.get('nvrtc_lib'))
            events.put(dict(type='ready',device=device,gpu=engine.session.info,compiler=engine.session.compile_info))
        while True:
            task=tasks.get()
            if task is None:break
            started=time.monotonic()
            try:
                result=process_task(task,cfg,root,options,engine,events.put)
                events.put(dict(type='task_done',site=task['site']['id'],product=task['product'],device=device,seconds=time.monotonic()-started,result=result))
            except Exception:
                events.put(dict(type='task_failed',site=task['site']['id'],product=task['product'],error=traceback.format_exc()))
    except Exception:events.put(dict(type='fatal',device=device,error=traceback.format_exc()))
    finally:
        if engine is not None:
            try:engine.close()
            except Exception:events.put(dict(type='fatal',device=device,error=traceback.format_exc()))
        if held is not None:held.close()
        events.put(dict(type='worker_done',device=device))

def run_production(plan,root,options,devices,allow_incomplete=False):
    if plan['input_errors'] and not allow_incomplete:raise RuntimeError('Input preflight failed; inspect audit/plan.json. No production started.')
    if not plan['tasks']:raise RuntimeError('No valid tasks.')
    cfg=plan['cfg'];devices=devices if options['backend']=='cuda' else [None]
    options=dict(options,code_signature=plan['code_signature'])
    if not options['host_budget_bytes']:
        try:
            import psutil
            budget=int(psutil.virtual_memory().available*.5)
        except ImportError:budget=8*1024**3
        options['host_budget_bytes']=budget//len(devices)
    root=Path(root);audit=root/'audit';audit.mkdir(parents=True,exist_ok=True)
    runid=dt.datetime.now(UTC).strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid())
    with output_lock(root) as handle:
        ctx=mp.get_context('spawn');tasks=ctx.Queue();events=ctx.Queue()
        for task in plan['tasks']:tasks.put(task)
        for _ in devices:tasks.put(None)
        processes=[]
        for device in devices:
            duplicate=None
            if os.name!='nt':
                from multiprocessing.reduction import DupFd
                duplicate=DupFd(handle.fileno())
            p=ctx.Process(target=worker,args=(device,tasks,events,cfg,str(root),options,duplicate));p.start();processes.append(p)
        started=time.monotonic();last=0.;done_workers=0;counts=dict(generated=0,skipped=0,task_done=0,task_failed=0,fatal=0)
        failures=[];fatal_devices=set();exited_since={}
        with (audit/f'events_{runid}.jsonl').open('w',encoding='utf-8',buffering=1) as log:
            try:
                while done_workers<len(processes):
                    try:
                        event=events.get(timeout=1)
                        log.write(__import__('json').dumps(event,default=str)+'\n')
                        kind=event['type']
                        if kind in ('generated','skipped'):counts[kind]+=event['count']
                        elif kind in ('task_done','task_failed','fatal'):counts[kind]+=1
                        elif kind=='worker_done':done_workers+=1
                        if kind in ('task_failed','fatal'):failures.append(event);print(kind,event.get('site',event.get('device')),event['error'],flush=True)
                    except queue.Empty:pass
                    now=time.monotonic()
                    if now-last>=options['progress_seconds']:
                        remaining=max(0,plan['expected_daily_files']-counts['generated']-counts['skipped'])
                        rate=counts['generated']/max(1.,now-started)
                        progress=dict(counts=counts,expected_daily_files=plan['expected_daily_files'],remaining=remaining,
                                      elapsed_seconds=now-started,eta_seconds=remaining/rate if rate else None)
                        atomic_json(audit/'progress.json',progress);print('PROGRESS',progress,flush=True);last=now
                    # A worker killed without its completion message must not hang the coordinator.
                    for p in processes:
                        if not p.is_alive() and p.exitcode not in (None,0):
                            raise RuntimeError(f'Worker pid={p.pid} exited with code {p.exitcode}; rerun the same command to resume.')
                    if all(not p.is_alive() for p in processes) and done_workers<len(processes):
                        if 'all' not in exited_since:exited_since['all']=now
                        elif now-exited_since['all']>5:raise RuntimeError('Workers exited without complete completion messages.')
                for p in processes:p.join()
            finally:
                for p in processes:
                    if p.is_alive():p.terminate()
                for p in processes:p.join(timeout=10)
        status='complete' if not failures and not plan['input_errors'] and counts['task_done']==len(plan['tasks']) else 'incomplete'
        summary=dict(status=status,counts=counts,input_errors=plan['input_errors'],failures=failures,
                     expected_daily_files=plan['expected_daily_files'],expected_dekad_files=plan['expected_dekad_files'],runid=runid)
        atomic_json(audit/'production_summary.json',summary)
        print('FINISHED',status,counts,flush=True)
        return summary
