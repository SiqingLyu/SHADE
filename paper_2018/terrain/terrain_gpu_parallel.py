#!/usr/bin/env python3
"""Six-GPU padded Terrain production with CPU-compatible durable TIFF resume."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','GDAL_NUM_THREADS'):os.environ[_key]='1'
import argparse
import csv
import contextlib
import datetime as dt
import hashlib
import itertools
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import signal
import sys
import time
import traceback
import threading
from collections import OrderedDict,deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import rasterio
import terrain_cpu_reference as ref
from resident_engine import Engine,signature
from cuda_driver import Driver,CudaError
from china_region import load_region
from io_control import IOControl
RELEASE='ChinaShadow_Terrain_20261110_v1'

class GPUAudit(ref.Audit):
    """Use coordinator wall time for parallel ETA, never sum six GPU durations."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.rate_points=deque();self.scanned_patches=0;self.total_patches=0;self.completed_gpu_patches=0
    def begin_compute(self):
        if not self.rate_points:self.rate_points.append((time.perf_counter(),self.counts['generated']))
    def row(self,*a,**kw):
        super().row(*a,**kw)
        if self.rate_points:
            now=time.perf_counter()
            if self.counts['generated']!=self.rate_points[-1][1]:self.rate_points.append((now,self.counts['generated']))
            while len(self.rate_points)>2 and self.rate_points[1][0]<now-300:self.rate_points.popleft()
    def progress(self):
        p=super().progress();rate=None
        if self.rate_points:
            t,n=self.rate_points[0];elapsed=time.perf_counter()-t;produced=self.counts['generated']-n
            if elapsed>0 and produced>0:rate=produced/elapsed
        remaining=p['remaining_with_source'];eta=remaining/rate if rate else (0. if remaining==0 else None)
        p.update(generated_files_per_second=rate,eta_seconds=eta,
            eta_finish_utc=(dt.datetime.now(ref.UTC)+dt.timedelta(seconds=eta)).isoformat() if eta is not None else None,
            sample_patches=self.completed_gpu_patches,eta_sample_completed_files=max(0,len(self.rate_points)-1),scanned_patches=self.scanned_patches,
            total_patches=self.total_patches,eta_provisional_during_resume_scan=self.scanned_patches<self.total_patches)
        return p

@contextlib.contextmanager
def shared_output_lock(root):
    # Exactly the CPU lock path/protocol. POSIX workers retain duplicate descriptors
    # so a SIGKILL of the coordinator cannot release the lock while GPUs still write.
    root.mkdir(parents=True,exist_ok=True);f=(root/'cpu_terrain.lock').open('a+b')
    try:
        if f.seek(0,2)==0:f.write(b' ');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise RuntimeError('Another CPU/GPU production run holds this output-directory lock.') from e
        else:
            import fcntl
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as e:raise RuntimeError('Another CPU/GPU production run holds this output-directory lock.') from e
        yield f
    finally:f.close()

def parent_watchdog():
    parent=mp.parent_process()
    while True:
        time.sleep(.25)
        if parent is not None and not parent.is_alive():os._exit(130)

def worker(device,tasks,results,options,lock_copy,io_control):
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    held_lock=None;engine=None;reader=None
    try:
        if lock_copy is not None:held_lock=os.fdopen(lock_copy.detach(),'rb')
        if mp.parent_process() is not None and not mp.parent_process().is_alive():return
        threading.Thread(target=parent_watchdog,daemon=True,name='parent-watchdog').start()
        args=argparse.Namespace(**options);args._device=device
        ref.IO_GATE=io_control
        args._host_budget_bytes=int(args._per_gpu_memory_gb*1024**3);args.max_memory_gb=args._per_gpu_memory_gb
        start=time.perf_counter();engine=Engine(device,args.gpu_cache,args.nvrtc_lib)
        results.put(dict(type='ready',device=device,info=engine.session.info,compiler=engine.session.compile_info,startup_seconds=time.perf_counter()-start))
        reader=ThreadPoolExecutor(1,thread_name_prefix='dem-reader')
        def read_next():
            task=tasks.get()
            if task is None:return None
            started=time.perf_counter()
            try:
                path=Path(task['source']);args._verified_zero_source=None
                if ref.source_fingerprint(path)!=task['fingerprint']:raise ValueError('DEM changed after the resume scan.')
                p=ref.prepare_dem(path,task['lon'],task['lat'],args)
                if ref.source_fingerprint(path)!=task['fingerprint']:raise ValueError('DEM changed during preparation.')
                return task,p,time.perf_counter()-started,None,None
            except Exception as e:
                status='all_nodata' if isinstance(e,ref.AllNoDataError) else 'input_invalid'
                return task,None,time.perf_counter()-started,f'{type(e).__name__}: {e}',status
        future=reader.submit(read_next)
        while True:
            item=future.result()
            if item is None:break
            task,p,read_seconds,error,input_status=item;resolved=set();started=time.perf_counter()
            if args.prefetch:future=reader.submit(read_next)
            def publish(date,name,out,status,eligible,seconds,error):
                resolved.add(date.isoformat())
                results.put(dict(type='product',id=task['id'],device=device,date=date.isoformat(),name=name,
                    out=str(out),status=status,eligible=eligible,write_seconds=seconds,latency=time.perf_counter()-started,error=error))
            stats={};fatal=False
            try:
                if error is not None:
                    for text,name in task['dates'].items():publish(dt.date.fromisoformat(text),name,'',input_status,'',0.,error)
                    if args.stop_on_error:raise ValueError(error)
                elif not np.any(p.native_valid_center):
                    for text,name in task['dates'].items():publish(dt.date.fromisoformat(text),name,'','outside_roi',0,0.,'No China pixel centres on this source grid')
                else:
                    args._output_names=task['dates']
                    dates=[dt.date.fromisoformat(s) for s in sorted(task['dates'])]
                    stats=engine.process(p,task['lon'],task['lat'],dates,task['source'],args.out_root,args,args.dates_per_batch,on_product=publish)
            except Exception as e:
                error=f'{type(e).__name__}: {e}'
                for text,name in task['dates'].items():
                    if text not in resolved:publish(dt.date.fromisoformat(text),name,'','failed','',0.,error)
                fatal=args.stop_on_error or isinstance(e,CudaError)
            results.put(dict(type='patch_done',id=task['id'],device=device,read_seconds=read_seconds,
                elapsed_seconds=time.perf_counter()-started,metadata=p.metadata if p is not None else {},stats=stats,error=error or '',input_status=input_status))
            del p
            if fatal:
                results.put(dict(type='fatal',device=device,error=error));break
            if not args.prefetch:future=reader.submit(read_next)
    except BaseException:results.put(dict(type='fatal',device=device,error=traceback.format_exc()))
    finally:
        if reader is not None:reader.shutdown(wait=False,cancel_futures=True)
        if engine is not None:
            try:engine.close()
            except Exception:results.put(dict(type='fatal',device=device,error=traceback.format_exc()))
        if held_lock is not None:held_lock.close()
        results.put(dict(type='worker_done',device=device))

def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode',choices=['missing','all'],default='all',help='China ROI x configured dates, or selected missing filenames.')
    p.add_argument('--missing-list',default=str(Path(__file__).with_name('missing_Terrain_filenames.txt')),help='UTF-8 TXT or CSV with expected_filename/filename column.')
    p.add_argument('--dem-root',action='append',help='Repeatable recursive regular DEM roots.')
    p.add_argument('--polar-dem-root',action='append',help='Merged PolarDEM root containing DEM_INDEX.csv, REMOVED_ALL_ZERO_20261015.csv, Arctic and Antarctica; default Polar_DEM if present.')
    p.add_argument('--no-default-polar-root',action='store_true',help='Do not auto-add Polar_DEM.')
    p.add_argument('--out-root',default=os.path.join(os.environ.get('SHADE_SERVER_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), '2_Shadow/Shadow_buildings_2024/ChinaShadow'))
    p.add_argument('--roi',default=str(Path(__file__).with_name('assets')/'china_mainland_taiwan_wgs84.geojson'),help='WGS84 GeoJSON Polygon/MultiPolygon or FeatureCollection.')
    p.add_argument('--io-readers',type=int,default=2,help='Global concurrent DEM read/preparation limit across all GPUs.')
    p.add_argument('--io-writers',type=int,default=2,help='Global concurrent TIFF write/verify/fsync limit.')
    p.add_argument('--io-slots',type=int,default=3,help='Global combined read/write operation limit.')
    p.add_argument('--read-mib-s',type=float,default=256.,help='Aggregate soft pacing target using compressed source bytes; 0 disables pacing.')
    p.add_argument('--write-mib-s',type=float,default=128.,help='Aggregate soft pacing target using uncompressed data+mask bytes; 0 disables pacing.')
    p.add_argument('--audit-root',help='Optional separate audit directory on fast local storage.')
    p.add_argument('--years',nargs='+',type=int,default=[2018],help='Full mode only. Missing mode takes year/month/day from each filename.')
    p.add_argument('--months',nargs='+',type=int,default=list(range(1,13)),help='Full mode only.')
    p.add_argument('--days',nargs='+',type=int,default=[5,15,25],help='Full mode only.')
    p.add_argument('--workers',type=int,default=min(24,os.cpu_count() or 1),help='Legacy CPU option retained; no CPU shadow kernels are launched.')
    p.add_argument('--dates-per-batch',type=int,default=3,help='Share one padded DEM across multiple dates so hours can fill the thread pool.')
    p.add_argument('--max-memory-gb',type=float,default=0.,help='0 uses 60%% of available RAM to cap concurrent hours and in-memory dates.')
    p.add_argument('--resume',action=argparse.BooleanOptionalAction,default=True,help='Skip compatible completed TIFFs. --no-resume requests reruns but still needs --overwrite for existing paths.')
    p.add_argument('--overwrite',action='store_true',help='Explicitly recompute/replace existing files atomically; default never overwrites incompatible existing results.')
    p.add_argument('--verify-existing',choices=['quick','full'],default='quick',help='Quick: header/tags and two corner reads; full: read/check every TIFF block.')
    p.add_argument('--legacy-existing',choices=['strict'],default='strict',help='China output always requires current ROI-aware signature.')
    p.add_argument('--min-solar-elevation-deg',type=float,default=5.)
    p.add_argument('--sun-min-z',type=float,default=.01)
    p.add_argument('--input-dtype',choices=['int16','float32'],default='int16')
    p.add_argument('--projection-mode',choices=['auto','wgs84','local_aeqd','native'],default='auto')
    p.add_argument('--high-lat-threshold',type=float,default=60.)
    p.add_argument('--projected-res-m',type=float,default=30.)
    p.add_argument('--chunk-pixels',type=int,default=8000)
    p.add_argument('--overlap-pixels',type=int,default=512)
    p.add_argument('--max-sim-pixels',type=int,default=120_000_000)
    p.add_argument('--max-nodata-ratio',type=float,default=.80,help='Legacy CLI compatibility only; ratio skipping is disabled.')
    p.add_argument('--max-zero-ratio',type=float,default=.95,help='Legacy CLI compatibility only; zero-ratio skipping is disabled.')
    p.add_argument('--source-zero-is-valid',action='store_true',help='Legacy CLI compatibility; 0 and partial NoData are always zero-height receivers now.')
    p.add_argument('--compress',choices=['LZW','DEFLATE','ZSTD'],default='LZW')
    p.add_argument('--patch-id',help='Optional single-patch filter, e.g. -176.5_-44.0 (use --patch-id=-176.5_-44.0).')
    p.add_argument('--limit-patches',type=int,default=0,help='0 means all selected patches.')
    p.add_argument('--limit-dates',type=int,default=0,help='Optional dates per patch for smoke tests.')
    p.add_argument('--hourly-log',action='store_true',help='Enable detailed hourly CSV; disabled by default to reduce millions of audit rows.')
    p.add_argument('--progress-seconds',type=float,default=30.)
    p.add_argument('--stop-on-error',action='store_true')
    p.add_argument('--plan-only',action='store_true',help='Validate/list task counts without opening DEM pixels or generating TIFFs.')
    p.add_argument('--devices',nargs='+',type=int,default=[0,1,2,3,4,5])
    p.add_argument('--gpu-memory-fraction',type=float,default=.65)
    p.add_argument('--gpu-cache',help='Compiled CUDA cache; default output/_gpu_cache.')
    p.add_argument('--nvrtc-lib',help='Optional explicit existing NVRTC library.')
    p.add_argument('--prefetch',action=argparse.BooleanOptionalAction,default=False)
    a=p.parse_args()
    if min(a.io_readers,a.io_writers,a.io_slots)<1:p.error('I/O concurrency limits must be positive')
    if not all(math.isfinite(v) and v>=0 for v in (a.read_mib_s,a.write_mib_s)):p.error('I/O rates must be finite and nonnegative')
    try:
        a.roi=str(Path(a.roi).resolve());a.roi_sha256=load_region(a.roi).sha256
        sorted({dt.date(y,m,d) for y,m,d in itertools.product(a.years,a.months,a.days)})
    except Exception as e:p.error(str(e))
    if a.limit_patches<0 or a.limit_dates<0:p.error('Limits must be nonnegative')
    if not a.devices or len(a.devices)>6 or len(set(a.devices))!=len(a.devices) or min(a.devices)<0:p.error('Select 1..6 unique nonnegative GPU ordinals.')
    if not math.isfinite(a.gpu_memory_fraction) or not 0<a.gpu_memory_fraction<=.9:p.error('--gpu-memory-fraction must be in (0,.9].')
    if not 1<=a.workers<=24:p.error('--workers must be 1..24')
    if a.dates_per_batch<1 or a.chunk_pixels<1 or a.overlap_pixels<0 or a.projected_res_m<=0 or a.max_memory_gb<0:p.error('Invalid memory/grid/concurrency configuration.')
    if not 0<=a.min_solar_elevation_deg<90 or not 0<=a.sun_min_z<1:p.error('Invalid solar threshold.')
    if not 0<a.max_nodata_ratio<=1 or a.max_zero_ratio<0 or a.progress_seconds<=0:p.error('Invalid skip/progress settings.')
    if not all(math.isfinite(x) for x in (a.projected_res_m,a.max_memory_gb,a.progress_seconds,a.min_solar_elevation_deg,a.sun_min_z,a.high_lat_threshold)):p.error('Numeric settings must be finite.')
    if a.max_sim_pixels<1 or not 0<a.high_lat_threshold<=90:p.error('Invalid maximum grid size / high latitude threshold.')
    if not a.dem_root:
        a.dem_root=[os.path.join(os.environ.get('SHADE_SERVER_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), '2_Shadow/World_DEM')]
    if a.polar_dem_root:p.error('This China release uses only explicitly configured WorldDEM roots')
    a.polar_dem_root=[]
    for root in a.dem_root+a.polar_dem_root:
        if not Path(root).is_dir():p.error('DEM root unavailable: '+root)
    if a.patch_id:
        try:lon,lat=map(float,a.patch_id.split('_'));ref.validated_coordinate(lon,lat);a.patch_id=ref.patch_id(lon,lat)
        except Exception:p.error('Invalid --patch-id.')
    return a

def scan_patch(index,key,dates,sources,exclusions,args,sig,legacy_sig,audit):
    lon,lat=key;source=sources.get(key);exclusion=exclusions.get(key)
    fingerprint=ref.source_fingerprint(source) if source is not None else None
    pending={}
    for date,name in sorted(dates.items()):
        dest=ref.target_path(Path(args.out_root),lon,lat,date,name)
        if exclusion is not None:
            audit.row(lon,lat,date,name,None,dest,'source_excluded_zero',error='Explicit all-zero DEM removal recorded in '+exclusion['manifest_path']+'; no input fallback or output generated.');continue
        ok,reason=ref.compatible_existing(dest,sig,fingerprint,lon,lat,date,args.verify_existing,legacy_sig) if args.resume and not args.overwrite else (False,'forced_recompute')
        if ok:
            audit.row(lon,lat,date,name,source,dest,'legacy_kept' if reason=='legacy_kept' else 'already_complete',
                error='Existing original-CPU product preserved; new NoData policy was not applied retroactively.' if reason=='legacy_kept' else '')
            continue
        if dest.exists() and not args.overwrite:
            audit.row(lon,lat,date,name,source,dest,'existing_conflict',error=reason+'; inspect first, then explicitly use --overwrite if replacement is intended');continue
        if source is None:
            audit.row(lon,lat,date,name,None,dest,'source_missing',error='DEM not found in configured roots; no placeholder output produced');continue
        pending[date.isoformat()]=name
    audit.scanned_patches=index
    if not pending:return None
    return dict(id=index,lon=lon,lat=lat,source=str(source),fingerprint=fingerprint,dates=pending)


def append_hour_log(audit,job,date,args):
    if audit.hours is None:return
    threshold=max(args.sun_min_z,math.sin(math.radians(args.min_solar_elevation_deg)))
    for hour in range(24):
        vector=ref.solar_utc.sun_vector_utc(dt.datetime.combine(date,dt.time(hour,tzinfo=ref.UTC)),job['lat']+.25,job['lon']+.25)
        z=float(vector[2]);eligible=math.isfinite(z) and z>threshold
        audit.hours.writerow(dict(patch_id=ref.patch_id(job['lon'],job['lat']),date=date.isoformat(),hour_utc=hour,
            status='computed' if eligible else 'skipped_solar_threshold',sun_elevation_deg=math.degrees(math.asin(max(-1.,min(1.,z)))),
            worker_wall_seconds='' if eligible else 0))

def run_pipeline(items,sources,exclusions,args,sig,legacy_sig,audit,lock_file):
    ctx=mp.get_context('spawn');task_queue=None;result_queue=None;workers=[];inflight={};index=0
    io_control=IOControl(ctx,args.io_readers,args.io_writers,args.io_slots,args.read_mib_s,args.write_mib_s)
    ready=[];last_progress=time.perf_counter();completed_patches=0;sentinels=False;done_workers=set()
    gpu_timings=audit.writer('gpu_timing.csv',['patch_id','device','read_prepare_seconds','patch_seconds','h2d_seconds','kernel_seconds','d2h_seconds','write_seconds',
        'plan_seconds','pinned_stage_seconds','surface_uploads','metadata_uploads','d2h_copies','h2d_bytes','d2h_bytes','batch_dates','error'])
    def launch():
        nonlocal task_queue,result_queue
        devices=Driver().devices();available={d['ordinal'] for d in devices}
        if not set(args.devices)<=available:raise ValueError(f'Requested devices {args.devices}, available ordinals {sorted(available)}. Use --devices to select existing GPUs.')
        budget=int(args.max_memory_gb*1024**3) if args.max_memory_gb else int(ref.available_memory()*.60)
        options=vars(args).copy();options['_per_gpu_memory_gb']=budget/(len(args.devices)*1024**3)
        task_queue=ctx.Queue(maxsize=2*len(args.devices));result_queue=ctx.Queue()
        audit.begin_compute()
        for device in args.devices:
            duplicate=mp.reduction.DupFd(lock_file.fileno()) if os.name=='posix' else None
            process=ctx.Process(target=worker,args=(device,task_queue,result_queue,options,duplicate,io_control),name=f'terrain-gpu-{device}')
            process.start();workers.append(process)
        ref.emit(f'GPU POOL devices={args.devices}; host_RAM_budget={budget/1024**3:.2f}GiB; prefetch={args.prefetch}')
    def accept(message):
        nonlocal completed_patches
        kind=message['type']
        if kind=='fatal':raise RuntimeError(f"GPU {message['device']}: {message['error']}")
        if kind=='ready':
            ready.append(message);ref.atomic_json(audit.path/'gpu_environment.json',ready)
            ref.emit(f"GPU READY cuda:{message['device']} {message['info']['name']} startup={message['startup_seconds']:.3f}s")
        elif kind=='worker_done':done_workers.add(message['device'])
        elif kind=='product':
            job,resolved=inflight[message['id']];text=message['date']
            if text in resolved:raise RuntimeError('Duplicate product completion for '+text)
            resolved.add(text);date=dt.date.fromisoformat(text);name=job['dates'][text]
            out=ref.target_path(Path(args.out_root),job['lon'],job['lat'],date,name)
            audit.row(job['lon'],job['lat'],date,name,job['source'],out,message['status'],message['eligible'],'',message['latency'],message['write_seconds'],message['error'])
            if message['status']=='generated':append_hour_log(audit,job,date,args)
            if args.stop_on_error and message['status'] in ('failed','input_invalid','all_nodata'):raise RuntimeError(message['error'])
        elif kind=='patch_done':
            job,resolved=inflight.pop(message['id'])
            if len(resolved)!=len(job['dates']):raise RuntimeError('GPU finished a patch without accounting for every date')
            patch_status='processed' if not message['error'] else (message.get('input_status') or 'failed')
            audit.patches.writerow(dict(patch_id=ref.patch_id(job['lon'],job['lat']),input_path=job['source'],status=patch_status,
                input_read_prepare_seconds=message['read_seconds'],workers_used=1,dates=len(job['dates']),metadata_json=json.dumps(message['metadata']),error=message['error']))
            row=dict(patch_id=ref.patch_id(job['lon'],job['lat']),device=message['device'],read_prepare_seconds=message['read_seconds'],patch_seconds=message['elapsed_seconds'],error=message['error'])
            row.update({k:message['stats'].get(k,'') for k in gpu_timings.fieldnames if k not in row});gpu_timings.writerow(row)
            completed_patches+=1;audit.completed_gpu_patches=completed_patches;audit.checkpoint(ref.patch_id(job['lon'],job['lat']))
            ref.emit(f"PATCH DONE GPU={message['device']} {ref.patch_id(job['lon'],job['lat'])} {audit.progress_text()} counts={dict(audit.counts)}")
    try:
        while index<len(items) or inflight or (workers and len(done_workers)<len(workers)):
            until=time.perf_counter()+.2
            while index<len(items) and len(inflight)<2*len(args.devices) and time.perf_counter()<until:
                key,dates=items[index];index+=1
                job=scan_patch(index,key,dates,sources,exclusions,args,sig,legacy_sig,audit)
                if job is not None:
                    if not workers:launch()
                    inflight[job['id']]=(job,set());task_queue.put(job)
            if workers and index==len(items) and not inflight and not sentinels:
                for _ in workers:task_queue.put(None)
                sentinels=True
            if workers:
                try:accept(result_queue.get(timeout=.2))
                except queue.Empty:
                    dead=[w for w in workers if w.exitcode is not None and (w.exitcode!=0 or not sentinels)]
                    if dead:raise RuntimeError('GPU worker exited unexpectedly: '+str([(w.name,w.exitcode) for w in dead]))
                # Drain queued results before doing more source/compatibility I/O.
                while True:
                    try:accept(result_queue.get_nowait())
                    except queue.Empty:break
            if time.perf_counter()-last_progress>=args.progress_seconds:
                ref.emit(f'PROGRESS scan={index:,}/{len(items):,} active_patches={len(inflight)} {audit.progress_text()} counts={dict(audit.counts)}')
                audit.checkpoint();last_progress=time.perf_counter()
        return dict(gpu_environment=ready,processed_patches=completed_patches)
    finally:
        for process in workers:
            if process.is_alive() and (not sentinels or len(done_workers)<len(workers)):process.terminate()
        for process in workers:
            process.join(timeout=10)
            if process.is_alive():process.kill();process.join()
        if task_queue is not None:task_queue.cancel_join_thread();task_queue.close()
        if result_queue is not None:result_queue.close()

def regional_plan(args):
    region=load_region(args.roi)
    if region.sha256!=args.roi_sha256:raise ValueError('ROI changed after argument validation')
    dates=sorted({dt.date(y,m,d) for y,m,d in itertools.product(args.years,args.months,args.days)})
    if args.mode=='missing':
        requested,_,duplicates=ref.read_missing(Path(args.missing_list),args.patch_id)
        # Reject foreign patches even if they appear in a missing list.
        plans=OrderedDict((k,v) for k,v in requested.items() if not region.clipped(*k).is_empty)
    else:
        if args.patch_id:
            key=tuple(map(float,args.patch_id.split('_')))
            keys=[key] if not region.clipped(*key).is_empty else []
        else:keys=region.keys()
        plans=OrderedDict((k,{d:ref.filename(*k,d) for d in dates}) for k in keys)
        duplicates=0
    total=sum(map(len,plans.values()))
    if args.limit_patches:plans=OrderedDict(list(plans.items())[:args.limit_patches])
    if args.limit_dates:plans=OrderedDict((k,dict(sorted(v.items())[:args.limit_dates])) for k,v in plans.items())
    # Probe only expected regional paths, never list/read the global DEM collection.
    roots=[Path(p) for p in args.dem_root]
    sources={}
    for key in plans:
        path=ref.find_dem(roots,*key)
        if path is not None:sources[key]=path
    counts=dict(regional_patches=len(plans),source_found=len(sources),source_missing=len(plans)-len(sources),
                recursive_scan=False,dem_pixel_reads_during_plan=0,roi_sha256=args.roi_sha256)
    return plans,sources,total,duplicates,counts


def main():
    args=arguments();out=Path(args.out_root);args.gpu_cache=args.gpu_cache or str(out/'_gpu_cache')
    config=ref.configuration(args);sig=signature(args);args._china_signature=sig
    legacy_sig=hashlib.sha256(json.dumps(ref.legacy_configuration(args),sort_keys=True).encode()).hexdigest() if args.legacy_existing=='preserve' else None
    with shared_output_lock(out/'_cpu_state') as lock_file:
        audit=GPUAudit(Path(args.audit_root) if args.audit_root else out/'_gpu_audit',args,sig)
        fatal=None;interrupted=False
        try:
            ref.emit(f'GPU RESIDENT Terrain mode={args.mode}, devices={args.devices}, threshold={args.min_solar_elevation_deg}deg, resume={args.resume}, out={out}')
            ref.emit(f'RELEASE {RELEASE}; original Terrain numerical core; regional signature={sig}')
            ref.emit(f'IO global readers={args.io_readers}, writers={args.io_writers}, combined={args.io_slots}, soft read/write MiB/s={args.read_mib_s}/{args.write_mib_s}; prefetch={args.prefetch}')
            plans,sources,total,duplicates,index_counts=regional_plan(args)
            exclusions={};source_duplicates=0
            ref.emit(f'REGIONAL INDEX {index_counts}; WorldDEM={args.dem_root}; no recursive world scan')
            items=list(plans.items())
            if args.limit_patches>0:items=items[:args.limit_patches]
            if args.limit_dates>0:items=[(k,dict(sorted(v.items())[:args.limit_dates])) for k,v in items]
            tasks=sum(len(v) for _,v in items);available=sum(len(v) for key,v in items if key in sources);excluded=sum(len(v) for key,v in items if key in exclusions)
            audit.planned_total=tasks;audit.available_total=available;audit.excluded_total=excluded;audit.total_patches=len(items)
            if tasks==0:raise ValueError('No selected tasks; check mode, list, input tree and filters.')
            with (audit.path/'source_availability.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.writer(f);writer.writerow(['patch_id','requested_files','source_found','input_path','source_excluded_zero','exclusion_manifest'])
                writer.writerows((ref.patch_id(*key),len(dates),key in sources,str(sources.get(key,'')),key in exclusions,exclusions.get(key,{}).get('manifest_path','')) for key,dates in items)
            ref.atomic_json(audit.path/'plan_summary.json',dict(mode=args.mode,unfiltered_task_count=total,selected_task_count=tasks,selected_patch_count=len(items),
                source_available_files=available,source_excluded_zero_files=excluded,source_missing_files=tasks-available-excluded,source_index=index_counts,
                duplicate_sources_ignored=source_duplicates,duplicate_rows_or_sources_ignored=duplicates,configuration=config,signature=sig,hotfix_release=ref.HOTFIX_RELEASE,gpu_release=RELEASE))
            ref.emit(f'PLAN patches={len(items):,}, patch-dates={tasks:,}, with_source={available:,}, source_excluded_zero={excluded:,}, source_missing={tasks-available-excluded:,}, duplicates_ignored={duplicates:,}')
            if args.plan_only:
                ref.atomic_json(audit.path/'summary.json',audit.checkpoint(final_status='plan_only'));return 0
            details=run_pipeline(items,sources,exclusions,args,sig,legacy_sig,audit,lock_file)
            unresolved=sum(audit.counts[k] for k in ('source_missing','input_invalid','all_nodata','existing_conflict','failed'))
            summary=audit.checkpoint(final_status='complete' if not unresolved else 'complete_with_unresolved')
            summary.update(dict(planned_tasks=tasks,planned_patches=len(items),unresolved_tasks=unresolved,configuration=config,gpu_release=RELEASE,
                hotfix_release=ref.HOTFIX_RELEASE,source_selection_policy=ref.SOURCE_SELECTION_POLICY,gpu_devices=args.devices,compute_thread_limit=args.workers,
                cpu_count=os.cpu_count(),python=sys.version,numpy=np.__version__,rasterio=rasterio.__version__,output_root=str(out),
                resume_strategy='Atomic TIFF checkpoints with original Terrain parameters plus China ROI hash; unfinished patch-dates rerun.',**details))
            ref.atomic_json(audit.path/'summary.json',summary);ref.emit(f'DONE {summary["status"]}: {dict(audit.counts)}; audit={audit.path}')
            return 0 if not unresolved else 2
        except KeyboardInterrupt:
            interrupted=True;ref.emit('Interrupted: committed TIFFs retained; unfinished dates rerun with the same command.');return 130
        except Exception as e:
            fatal=f'{type(e).__name__}: {e}';ref.emit('FATAL '+fatal);return 1
        finally:
            if fatal or interrupted:
                summary=audit.checkpoint(final_status='interrupted' if interrupted else 'failed');summary['error']=fatal;ref.atomic_json(audit.path/'summary.json',summary)
            audit.close()

if __name__=='__main__':
    if os.name=='posix':signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:code=main()
    except Exception as e:ref.emit(f'FATAL {type(e).__name__}: {e}');code=1
    raise SystemExit(code)

