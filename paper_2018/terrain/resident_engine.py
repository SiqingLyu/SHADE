"""Persistent padded Terrain CUDA engine, with UTC24 packing and two output slots."""
from __future__ import annotations
import ctypes as C
import datetime as dt
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import terrain_cpu_reference as ref
from cuda_driver import Session, D, I, P

JOB=np.dtype([('first','<i4'),('count','<i4'),('date_index','<i4'),('bit','<u4'),('hb','<f4'),('peak','<f4')])
SHIFT=np.dtype([('dx','<i4'),('dy','<i4'),('threshold','<f4'),('inverse','<f4')])
assert JOB.itemsize==24 and SHIFT.itemsize==16

def settings(**overrides):
    defaults=dict(min_solar_elevation_deg=5.,sun_min_z=.01,input_dtype='int16',projection_mode='auto',
        high_lat_threshold=60.,projected_res_m=30.,chunk_pixels=8000,overlap_pixels=512,
        max_sim_pixels=120000000,source_zero_is_valid=True,max_nodata_ratio=.8,max_zero_ratio=.95,
        compress='LZW',verify_existing='full')
    defaults.update(overrides)
    return SimpleNamespace(**defaults)

def signature(args):
    if hasattr(args,'_china_signature'):return args._china_signature
    return hashlib.sha256(json.dumps(ref.configuration(args),sort_keys=True).encode()).hexdigest()

def sun_jobs(lon,lat,dates,args):
    threshold=max(args.sun_min_z,math.sin(math.radians(args.min_solar_elevation_deg)))
    jobs=[];masks=[]
    for index,date in enumerate(dates):
        mask=0
        for hour in range(24):
            v=ref.solar_utc.sun_vector_utc(dt.datetime.combine(date,dt.time(hour,tzinfo=ref.UTC)),lat+.25,lon+.25)
            if math.isfinite(float(v[2])) and float(v[2])>threshold:
                jobs.append((index,hour,v));mask|=1<<hour
        masks.append(mask)
    return jobs,masks

def metadata(local,peak,dx,dy,jobs):
    records=np.zeros(len(jobs),JOB);all_shifts=[];offset=0
    for j,(date_index,hour,v) in enumerate(jobs):
        xd,yd,threshold,inverse,hb=ref.rounded_shifts(float(peak),v,dx,dy,*local.shape)
        shifts=np.empty(len(xd),SHIFT)
        shifts['dx']=xd;shifts['dy']=yd;shifts['threshold']=threshold;shifts['inverse']=inverse
        records[j]=(offset,len(xd),date_index,1<<hour,hb,peak)
        offset+=len(xd);all_shifts.append(shifts)
    shifts=np.concatenate(all_shifts) if all_shifts else np.empty(0,SHIFT)
    return np.concatenate([records.view(np.uint8),shifts.view(np.uint8)]),records.nbytes

def write_batch(host_array,dates,masks,p,lon,lat,source,out_root,args,on_product=None):
    started=time.perf_counter();products=[]
    for index,date in enumerate(dates):
        name=args._output_names[date.isoformat()];out=ref.target_path(Path(out_root),lon,lat,date,name)
        before=time.perf_counter();status='generated';error=''
        try:
            data=ref.to_native_center(host_array[index],p) if p.metadata['projection_mode']=='local_aeqd' else np.ascontiguousarray(host_array[index])
            # The original WGS84 path bypasses to_native_center; mask it explicitly.
            data=np.array(data,copy=True);data[~p.native_valid_center]=0
            tags=dict(ROI_SHA256=args.roi_sha256,ROI_MASK_RULE='WGS84 pixel centre intersects mainland+Taiwan boundary',
                ROI_VALID_PIXELS=str(p.metadata['roi_valid_pixels']),CHINA_RELEASE='ChinaShadow_Terrain_20261110_v1',
                CPU_TERRAIN_SIGNATURE=signature(args),ALGORITHM_VERSION=ref.VERSION,SOURCE_FINGERPRINT=p.input_fingerprint,
                PATCH_ID=ref.patch_id(lon,lat),LON0=str(lon),LAT0=str(lat),DATE_UTC=date.isoformat(),ELIGIBLE_UTC_BITMASK=str(masks[index]),
                MINIMUM_SOLAR_ELEVATION_DEG=str(args.min_solar_elevation_deg),EXECUTION_BACKEND='GPU_RESIDENT_CUDA',
                BIT_SEMANTICS='bit0=UTC00 .. bit23=UTC23; 1=sunlit; zero is valid; invalid cells use raster mask',
                FULL_PADDED_INPUT_SHAPE=json.dumps(list(p.surface.shape)),OUTPUT_CENTRAL_PATCH_DEGREES='0.5',
                INPUT_PATH=str(source),INPUT_PADDING_DEGREES=json.dumps(p.metadata['padding_degrees']),PROJECTION_MODE=p.metadata['projection_mode'],
                COMPUTE_WORKERS='1',GPU_DEVICE=str(args._device),OUTPUT_SHAPE=json.dumps(list(data.shape)),OUTPUT_TRANSFORM=json.dumps(list(p.out_transform)),
                OUTPUT_CRS_WKT=p.native_crs.to_wkt(),TERRAIN_INPUT_POLICY=ref.INPUT_POLICY,SOURCE_SELECTION_POLICY=ref.SOURCE_SELECTION_POLICY,
                VERIFIED_ZERO_SOURCE=json.dumps(p.metadata['verified_zero_source']),
                SOURCE_VALIDITY=json.dumps({k:p.metadata[k] for k in ('source_nodata','source_mask_flags','original_entire_nodata_ratio','center_nodata_ratio','center_zero_ratio')}))
            if out.exists() and not args.overwrite:raise FileExistsError('Output appeared after resume scan; preserving '+str(out))
            ref.atomic_product(out,data,p.native_valid_center,p.out_transform,p.native_crs,tags,args.compress,args.verify_existing)
            products.append(str(out))
        except Exception as e:
            status='existing_conflict' if isinstance(e,FileExistsError) else 'failed';error=f'{type(e).__name__}: {e}'
            if on_product is not None:on_product(date,name,out,status,bin(masks[index]).count('1'),time.perf_counter()-before,error)
            if getattr(args,'stop_on_error',False):raise
            continue
        if on_product is not None:on_product(date,name,out,status,bin(masks[index]).count('1'),time.perf_counter()-before,error)
    return dict(write_seconds=time.perf_counter()-started,products=products)

class Engine:
    def __init__(self,device,cache,nvrtc_lib=None):
        self.session=Session(device,cache,nvrtc_lib)
        self.compute=self.session.stream();self.copy=self.session.stream()
        self.writer=ThreadPoolExecutor(1,thread_name_prefix='tiff-writer')
    def close(self):
        self.writer.shutdown(wait=True);self.session.close()
    def process(self,p,lon,lat,dates,source,out_root,args,batch_dates=3,callback=None,on_product=None):
        """callback(array, dates, masks) may replace TIFF writing for correctness tests."""
        s=self.session;d=s.driver;t0=time.perf_counter();resources=[];events=[]
        stats=dict(h2d_seconds=0.,kernel_seconds=0.,d2h_seconds=0.,plan_seconds=0.,pinned_stage_seconds=0.,write_seconds=0.,
                   h2d_bytes=0,d2h_bytes=0,surface_uploads=0,metadata_uploads=0,d2h_copies=0,products=[],batches=0)
        def alloc(n,pinned=False):
            a=s.allocate(n,pinned);resources.append(a);return a
        def event():
            e=s.event();events.append(e);return e
        def free(a):
            a.close();s.resources.remove(a);resources.remove(a)
        output=(0,p.surface.shape[0],0,p.surface.shape[1]) if p.metadata['projection_mode']=='local_aeqd' else p.crop
        or0,or1,oc0,oc1=output;oh=or1-or0;ow=oc1-oc0
        free_bytes,total=s.memory();dem_bytes=sum(chunk[6].nbytes for chunk in p.chunks)
        # Conservative metadata reserve: at most 24 hours * 20000 slices per date, two slots.
        per_date=2*(oh*ow*4+len(p.chunks)*(24*20000*16+24*24))
        safe=int(free_bytes*getattr(args,'gpu_memory_fraction',.65))-dem_bytes-16*1024**2
        count=min(int(batch_dates),len(dates),int(safe//max(1,per_date)))
        if count<1:raise MemoryError(f'GPU memory insufficient: free={free_bytes}, padded_dem_bytes={dem_bytes}; select a device with more free memory or lower the batch size.')
        host_budget=getattr(args,'_host_budget_bytes',None)
        if host_budget:
            shared=p.surface.nbytes+p.valid.nbytes+dem_bytes+p.native_valid_center.nbytes
            # Account for optional one-patch look-ahead, two pinned outputs, warp/write
            # temporaries and conservative shift metadata for each resident chunk.
            reserved=shared*(2 if getattr(args,'prefetch',False) else 1)+int(np.prod(p.native_shape))*10
            count=min(count,int((host_budget-reserved)//max(1,per_date)))
            if count<1:raise MemoryError('Per-GPU host RAM budget insufficient; try --no-prefetch, fewer --devices, or a larger --max-memory-gb.')
        stats.update(batch_dates=count,output_shape=[oh,ow],device_memory_free_at_start=free_bytes)
        resident=[];slots=[]
        try:
            # All halo chunks remain resident for all dates of this patch.
            uploads=[]
            for chunk in p.chunks:
                a,a1,b,b1,cr,cc,local,peak=chunk
                staging=time.perf_counter()
                pin=alloc(local.nbytes,True);pin.copy_from(local);dev=alloc(local.nbytes)
                stats['pinned_stage_seconds']+=time.perf_counter()-staging
                upload_start=event();upload_end=event();s.record(upload_start,self.compute)
                d.check(d.HtoD(dev.pointer,pin.pointer,local.nbytes,self.compute))
                s.record(upload_end,self.compute);uploads.append((upload_start,upload_end))
                resident.append((chunk,dev,pin));stats['surface_uploads']+=1;stats['h2d_bytes']+=local.nbytes
            s.wait(uploads[-1][1])
            stats['h2d_seconds']+=sum(s.elapsed(start,end) for start,end in uploads)
            for chunk,dev,pin in resident:free(pin)
            size=count*oh*ow*4
            for _ in range(2):slots.append(dict(dev=alloc(size),host=alloc(size,True),pending=None,future=None))
            def launch_writer(slot):
                if slot['pending'] is None:return
                pending=slot['pending'];s.wait(pending['done'])
                for phase,start,end in pending['timings']:stats[phase]+=s.elapsed(start,end)
                array=slot['host'].array(np.uint32,(count,oh,ow))[:len(pending['dates'])]
                if callback is None:
                    slot['future']=self.writer.submit(write_batch,array,pending['dates'],pending['masks'],p,lon,lat,source,out_root,args,on_product)
                else:
                    callback(array.copy(),pending['dates'],pending['masks'])
                for a in pending['allocations']:free(a)
                slot['pending']=None
            def finish(slot):
                launch_writer(slot)
                if slot['future'] is not None:
                    result=slot['future'].result();stats['write_seconds']+=result['write_seconds'];stats['products'].extend(result['products']);slot['future']=None
            for offset in range(0,len(dates),count):
                slot=slots[(offset//count)%2];finish(slot)
                batch=dates[offset:offset+count];jobs,masks=sun_jobs(lon,lat,batch,args)
                d.check(d.Zero(slot['dev'].pointer,0,len(batch)*oh*ow,self.compute))
                timings=[];temp=[]
                for chunk,dev,_ in resident:
                    a,a1,b,b1,cr,cc,local,peak=chunk
                    r0=max(a,or0);r1=min(a1,or1);c0=max(b,oc0);c1=min(b1,oc1)
                    if r1<=r0 or c1<=c0 or not jobs:continue
                    before=time.perf_counter();blob,job_bytes=metadata(local,peak,p.dx,p.dy,jobs);stats['plan_seconds']+=time.perf_counter()-before
                    staging=time.perf_counter()
                    pin=alloc(blob.nbytes,True);pin.copy_from(blob);buf=alloc(blob.nbytes);temp.extend([pin,buf])
                    stats['pinned_stage_seconds']+=time.perf_counter()-staging
                    hs=event();he=event();ke=event();s.record(hs,self.compute)
                    d.check(d.HtoD(buf.pointer,pin.pointer,blob.nbytes,self.compute));s.record(he,self.compute)
                    boxes=[D(dev.address),D(buf.address),D(buf.address+job_bytes),D(slot['dev'].address)]
                    boxes.extend(I(v) for v in [*local.shape,cr+r0-a,cc+c0-b,r1-r0,c1-c0,r0,c0,or0,oc0,oh,ow])
                    s.launch(boxes,(((r1-r0)*(c1-c0)+127)//128,len(jobs)),self.compute);s.record(ke,self.compute)
                    timings.extend([('h2d_seconds',hs,he),('kernel_seconds',he,ke)])
                    stats['metadata_uploads']+=1;stats['h2d_bytes']+=blob.nbytes
                ready=event();cs=event();done=event();s.record(ready,self.compute)
                d.check(d.StreamWait(self.copy,ready,0));s.record(cs,self.copy)
                nbytes=len(batch)*oh*ow*4;d.check(d.DtoH(slot['host'].pointer,slot['dev'].pointer,nbytes,self.copy));s.record(done,self.copy)
                timings.append(('d2h_seconds',cs,done));stats['d2h_bytes']+=nbytes;stats['d2h_copies']+=1;stats['batches']+=1
                slot['pending']=dict(done=done,timings=timings,dates=batch,masks=masks,allocations=temp)
                # Start writing previous slot while this batch is in flight; pinned memory is retained until the writer finishes.
                previous=slots[1-(offset//count)%2]
                launch_writer(previous)
            for slot in slots:finish(slot)
            stats['wall_seconds']=time.perf_counter()-t0
            return stats
        finally:
            # Never release a pinned buffer while its writer or CUDA stream can still use it.
            try:
                for slot in slots:
                    if slot.get('future') is not None:
                        try:slot['future'].result()
                        except Exception:pass  # the primary exception is propagated by finish()
            finally:
                d.Synchronize()
                for resource in list(reversed(resources)):free(resource)
                for e in events:d.EventFree(e);s.events.remove(e)
