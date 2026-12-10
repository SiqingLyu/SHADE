#!/usr/bin/env python3
"""CPU-only, buffered Building production, bounded hourly threads and atomic resume.

SHADE geometry follows project_shadows_graphical_global_safe.py. Numba fuses
the exact ordered rounded shifts without PyTorch, CUDA or a GPU runtime.
One buffered building-height surface is shared read-only by at most 24
one-thread, nogil kernels. No DEM, PyTorch or CUDA is used.
"""
from __future__ import annotations
import os
# Prevent hidden nested BLAS/OpenMP/Numba thread pools; SHADE threads own parallelism.
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[_key]='1'
os.environ['GDAL_NUM_THREADS']='1'
os.environ.setdefault('GDAL_CACHEMAX','256')
import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import itertools
import json
import math
import socket
import sys
import tempfile
import time
import uuid
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from numba import njit
import solar_utc
import re
import building_geometry as geo

VERSION='building_cpu_exact_rounded_shift_v1_20261015'
NODATA_POLICY='declared_nodata_and_gdal_mask_to_zero_v2'
FILE_RE=re.compile(r'^([+-]?\d+(?:\.\d+)?)_([+-]?\d+(?:\.\d+)?)_(\d{8})_building_only_(?:sunlitbit|shadowbit)_utc24_10m_uint32\.tif$',re.I)
BUILDING_RE=re.compile(r'^([+-]?\d+(?:\.\d+)?)_([+-]?\d+(?:\.\d+)?)_building_height10m_uint8\.tiff?$',re.I)
UTC=dt.timezone.utc
STATUS_FIELDS=['time_utc','patch_id','date','filename','input_path','output_path','status','eligible_hours','worker_seconds_sum','date_latency_seconds','write_seconds','error']

def emit(message):
    print(f'[{dt.datetime.now(UTC).isoformat(timespec="seconds")}] {message}',flush=True)

def coord(v):return f'{0.0 if v==0 else v:.1f}'
def patch_id(lon,lat):return f'{coord(lon)}_{coord(lat)}'
def tile_folder(lon,lat):
    def tag(v,is_lon):return f'{("E" if v>=0 else "W") if is_lon else ("N" if v>=0 else "S")}{abs(int(v)):03d}'
    x=math.floor(lon/10)*10;y=math.floor(lat/10)*10
    return f'{tag(x,True)}_{tag(x+10,True)}_{tag(y,False)}_{tag(y+10,False)}'
def filename(lon,lat,date):return f'{patch_id(lon,lat)}_{date:%Y%m%d}_building_only_sunlitbit_utc24_10m_uint32.tif'
def product_name(name,bit_value):
    return re.sub(r'_(?:sunlit|shadow)bit_', '_'+bit_value+'bit_', name, flags=re.I)

def target_path(root,lon,lat,date,name):return root/'building_only'/f'{date:%Y}'/f'{date:%m}'/tile_folder(lon,lat)/name
def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    try:
        with temp.open('w',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()

@contextlib.contextmanager
def run_lock(root):
    """OS advisory lock releases even after a killed process; no stale PID decisions."""
    root.mkdir(parents=True,exist_ok=True);f=(root/'cpu_building.lock').open('a+b')
    try:
        f.seek(0,2)
        if f.tell()==0:f.write(b' ');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise RuntimeError('Another production run holds this output-directory lock.') from e
        else:
            import fcntl
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as e:raise RuntimeError('Another production run holds this output-directory lock.') from e
        f.seek(0);f.truncate();f.write(json.dumps({'pid':os.getpid(),'host':socket.gethostname(),'started_utc':dt.datetime.now(UTC).isoformat()}).encode());f.flush()
        yield
    finally:f.close()

def validated_coordinate(lon,lat):
    if not (-180<=lon<180 and -90<=lat<=89.5):raise ValueError(f'Invalid patch coordinates {lon},{lat}')
    if abs(lon*2-round(lon*2))>1e-7 or abs(lat*2-round(lat*2))>1e-7:raise ValueError('Global production IDs must be on the 0.5-degree lattice.')

def read_missing(path,selected_patch=None):
    plans=OrderedDict();total=duplicates=0
    with path.open(encoding='utf-8-sig',newline='') as f:
        if path.suffix.lower()=='.csv':
            reader=csv.DictReader(f)
            col=next((x for x in ['expected_filename','filename','file_name','missing_filename'] if x in (reader.fieldnames or [])),None)
            if col is None:raise ValueError('CSV needs expected_filename or filename column.')
            items=((i,r.get(col,'')) for i,r in enumerate(reader,2))
        else:items=enumerate(f,1)
        for line,name in items:
            name=Path(str(name).strip().replace('\\','/')).name
            if not name or name.startswith('#'):continue
            m=FILE_RE.fullmatch(name)
            if not m:raise ValueError(f'Malformed Building filename at line {line}: {name[:200]}')
            lon,lat=float(m[1]),float(m[2]);validated_coordinate(lon,lat)
            if selected_patch and patch_id(lon,lat)!=selected_patch:continue
            date=dt.datetime.strptime(m[3],'%Y%m%d').date()
            dates=plans.setdefault((lon,lat),{})
            if date in dates:duplicates+=1;continue
            dates[date]=name;total+=1
    return plans,total,duplicates

def scan_buildings(roots):
    """One recursive metadata-only index; root priority and path order are stable."""
    sources={};duplicates=0
    def walk_error(error):
        raise OSError(f'Cannot enumerate building source directory: {error}') from error
    for root in roots:
        for directory,subdirs,files in os.walk(root,onerror=walk_error):
            subdirs.sort()
            for name in sorted(files):
                match=BUILDING_RE.fullmatch(name)
                if not match:continue
                lon,lat=float(match[1]),float(match[2]);validated_coordinate(lon,lat)
                if (lon,lat) in sources:duplicates+=1;continue
                sources[(lon,lat)]=Path(directory)/name
    return sources,duplicates

def neighbor_sources(sources,lon,lat,buffer):
    # Keep requested longitudes unwrapped for a continuous simulation at the date line.
    bounds=(lon-buffer,max(-90.,lat-buffer),lon+.5+buffer,min(90.,lat+.5+buffer))
    result=[]
    for x,y in geo.patch_start_range(bounds):
        if y < -90 or y >= 90:continue
        wrapped=(x+180.)%360.-180.
        result.append((x,y,sources.get((wrapped,y))))
    return bounds,result

def source_fingerprint(neighbors):
    parts=[]
    for x,y,path in neighbors:
        if path is None:parts.append([x,y,None]);continue
        st=path.stat();parts.append([x,y,str(path.resolve()),st.st_size,st.st_mtime_ns])
        # External validity/PAM metadata can change without touching the height TIFF.
        for suffix in ('.msk','.aux.xml','.msk.aux.xml'):
            sidecar=Path(str(path)+suffix)
            if sidecar.is_file():
                side_st=sidecar.stat();parts.append(['sidecar',str(sidecar.resolve()),side_st.st_size,side_st.st_mtime_ns])
    return hashlib.sha256(json.dumps(parts,separators=(',',':')).encode()).hexdigest()

def read_height_background(src):
    """Honor both the declared sentinel and GDAL validity; 0 remains empty ground."""
    height=src.read(1)
    invalid=src.read_masks(1)==0
    # An explicit .msk can override GDAL's nodata-derived mask. Honor BOTH sources.
    if src.nodata is not None:invalid|=height==src.nodata
    positive_invalid=int(np.count_nonzero(invalid & (height>0)))
    info={'input_path':src.name,'nodata':src.nodata,
          'mask_flags':[flag.name for flag in src.mask_flag_enums[0]],
          'masked_or_nodata_input_pixels':int(np.count_nonzero(invalid)),
          'positive_invalid_pixels_zeroed':positive_invalid,
          'valid_height255_pixels':int(np.count_nonzero((height==255)&~invalid))}
    height[invalid]=0
    return height,info

@lru_cache(maxsize=256)
def legacy_source_safe_for_zero_only_policy(path_string,size,mtime_ns):
    """Reuse old products only when their inputs cannot hit the corrected cases."""
    with rasterio.open(path_string) as src:
        flags=src.mask_flag_enums[0]
        return (src.nodata in (None,0) and
                all(flag in (rasterio.enums.MaskFlags.all_valid,rasterio.enums.MaskFlags.nodata) for flag in flags) and
                src.scales==(1.,) and src.offsets==(0.,))

def available_memory():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:pass
    try:
        if os.name=='posix':
            for line in Path('/proc/meminfo').read_text().splitlines():
                if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    except OSError:pass
    return 2*1024**3

def rounded_shifts(peak,v,dx,dy,height,width):
    vx,vy,vz=map(float,v)
    bins=[abs(vz*d/c) for d,c in [(dx,vx),(dy,vy)] if abs(c)>1e-8]
    hb=max(.5,min(bins)/2.) if bins else .5
    h=float(peak);inv=0.;last=None;shifts=[];iterations=0
    while h>0.:
        iterations+=1
        if iterations>20000:raise RuntimeError('SHADE exceeded 20000 vertical slices; inspect heights or solar configuration.')
        inv+=hb;h-=hb
        shift=(int(round((vx*h/vz)/dx)),int(round((vy*h/vz)/dy)))
        if shift==last:continue
        last=shift
        if abs(shift[0])<width and abs(shift[1])<height:shifts.append((shift[0],shift[1],h,inv))
    if not shifts:return np.empty(0,np.int64),np.empty(0,np.int64),np.empty(0,np.float32),np.empty(0,np.float32),np.float32(hb)
    return (np.array([s[0] for s in shifts],np.int64),np.array([s[1] for s in shifts],np.int64),
            np.array([s[2] for s in shifts],np.float32),np.array([s[3] for s in shifts],np.float32),np.float32(hb))

@njit(cache=True,nogil=True,fastmath=False)
def _shadow_fused(surface,xd,yd,threshold,inverse,hb,peak):
    """Each receiver gathers the same complete rounded-shift source set as SHADE."""
    height,width=surface.shape;out=np.zeros((height,width),np.uint8)
    for row in range(height):
        for col in range(width):
            best=np.float32(0.)
            for k in range(len(xd)):
                sr=row+yd[k];sc=col+xd[k]
                if sr<0 or sr>=height or sc<0 or sc>=width:continue
                value=surface[sr,sc]
                if value>threshold[k]:
                    gap=np.float32(peak-value)
                    candidate=np.float32(inverse[k]-gap)
                    if candidate>best:best=candidate
                    # Only a binary mask is needed: a positive occluding candidate
                    # cannot be undone by the subsequent maximum reduction.
                    if np.float32(best-hb)>surface[row,col]:
                        out[row,col]=1
                        break
            if np.float32(best-hb)>surface[row,col]:out[row,col]=1
    return out

def project_shadow_cpu(surface,vector,dx,dy):
    arr=np.ascontiguousarray(surface,dtype=np.float32)
    arr=arr-np.float32(np.min(arr));peak=np.float32(np.max(arr))
    if peak<1e-4 or math.hypot(float(vector[0]),float(vector[1]))<=1e-8:return np.zeros(arr.shape,np.uint8)
    shifts=rounded_shifts(float(peak),vector,dx,dy,*arr.shape)
    return _shadow_fused(arr,*shifts,peak)

@dataclass
class Prepared:
    surface:np.ndarray
    valid:np.ndarray
    chunks:list
    dx:float
    dy:float
    native_shape:tuple
    native_transform:object
    native_crs:object
    crop:tuple
    out_transform:object
    native_valid_center:np.ndarray
    sim_transform:object
    sim_crs:object
    metadata:dict
    input_fingerprint:str

def crop_window(bounds,transform,height,width):
    w=from_bounds(*bounds,transform=transform)
    r0=max(0,int(math.floor(w.row_off)));c0=max(0,int(math.floor(w.col_off)))
    r1=min(height,int(math.ceil(w.row_off+w.height)));c1=min(width,int(math.ceil(w.col_off+w.width)))
    if r1<=r0 or c1<=c0:raise ValueError('Empty central patch.')
    return r0,r1,c0,c1

def prepare_buildings(path,lon,lat,args,neighbors,fingerprint):
    output_grid=geo.grid_from_raster(path)
    with rasterio.open(path) as d:
        validate_source_grid(d,lon,lat)
    b=args.buffer_deg
    bounds=(lon-b,max(-90.,lat-b),lon+.5+b,min(90.,lat+.5+b))
    grid=geo.make_approx_10m_wgs84_grid(bounds,args.res_m)
    pixels=grid.height*grid.width
    if pixels>args.max_sim_pixels:raise MemoryError(f'Building simulation too large: {grid.height}x{grid.width}')
    budget=int(args.max_memory_gb*1024**3) if args.max_memory_gb>0 else int(available_memory()*.60)
    # Includes preprocessing arrays, shared chunks, one packed date, conversion buffers.
    if pixels*30+output_grid.width*output_grid.height*10>budget:
        raise MemoryError('Insufficient available/configured RAM for Building preparation and one date.')
    missing=[patch_id(x,y) for x,y,p in neighbors if p is None]
    if args.require_complete_buffer and missing:
        raise ValueError('Building buffer source files absent: '+','.join(missing))
    if missing:
        emit(f'BUFFER {patch_id(lon,lat)} missing_neighbors={len(missing)}; legacy zero-height fill, IDs recorded in patch log and TIFF tags')
    mosaic=np.zeros((grid.height,grid.width),np.uint8);used=[];validity_records=[]
    for x,y,p in neighbors:
        if p is None:continue
        tmp=np.zeros_like(mosaic)
        with rasterio.open(p) as src:
            validate_source_grid(src,(x+180.)%360.-180.,y)
            native,validity=read_height_background(src);validity_records.append(validity)
            # Dateline neighbor placement is the only geometry extension to v2.
            shift=x-((x+180.)%360.-180.)
            src_tr=rasterio.Affine(src.transform.a,src.transform.b,src.transform.c+shift,
                                  src.transform.d,src.transform.e,src.transform.f)
            reproject(source=native,destination=tmp,src_transform=src_tr,
                      src_crs=src.crs,src_nodata=0,dst_transform=grid.transform,dst_crs=grid.crs,
                      dst_nodata=0,resampling=Resampling.nearest,num_threads=1)
            del native
        np.maximum(mosaic,tmp,out=mosaic);used.append(str(p))
    surface=geo.compact_building_height_uint8(mosaic,args.building_max_height_m)
    del mosaic,tmp
    valid=np.ones(surface.shape,bool);chunks=[];height,width=surface.shape
    for r in range(0,height,args.chunk_pixels):
        for c in range(0,width,args.chunk_pixels):
            r1=min(height,r+args.chunk_pixels);c1=min(width,c+args.chunk_pixels)
            ir=max(0,r-args.overlap_pixels);ic=max(0,c-args.overlap_pixels)
            ir1=min(height,r1+args.overlap_pixels);ic1=min(width,c1+args.overlap_pixels)
            local=np.array(surface[ir:ir1,ic:ic1],dtype=np.float32,order='C',copy=True)
            local-=np.min(local);local.setflags(write=False)
            chunks.append((r,r1,c,c1,r-ir,c-ic,local,np.float32(np.max(local))))
    flat=int(surface.max())==int(surface.min())
    surface.setflags(write=False);valid.setflags(write=False)
    metadata={'simulation_shape':list(surface.shape),'output_shape':[output_grid.height,output_grid.width],
              'projection_mode':'wgs84','buffer_degrees':b,'compute_bounds':list(bounds),
              'used_source_files':used,'missing_buffer_patch_ids':missing,
              'source_validity':validity_records,'nodata_policy':NODATA_POLICY,
              'height_max_m':int(surface.max()),'flat':flat,'dx_m':grid.xres_m,'dy_m':grid.yres_m}
    prepared=Prepared(surface,valid,chunks,grid.xres_m,grid.yres_m,
                      (output_grid.height,output_grid.width),output_grid.transform,
                      rasterio.crs.CRS.from_string(output_grid.crs),None,output_grid.transform,
                      np.ones((output_grid.height,output_grid.width),bool),grid.transform,
                      rasterio.crs.CRS.from_string(grid.crs),metadata,fingerprint)
    return prepared

def validate_source_grid(src,lon,lat):
    if src.count!=1 or src.dtypes[0]!='uint8':
        raise ValueError(f'Expected one-band uint8 building heights: {src.name}')
    if src.crs!=rasterio.crs.CRS.from_epsg(4326):
        raise ValueError(f'Building heights require EPSG:4326: {src.name}')
    if src.scales!=(1.,) or src.offsets!=(0.,):
        raise ValueError(f'Building heights must store metres directly (scale=1, offset=0): {src.name}')
    if src.transform.b!=0 or src.transform.d!=0 or src.transform.a<=0 or src.transform.e>=0:
        raise ValueError(f'Expected north-up building raster: {src.name}')
    tolerance=max(abs(src.transform.a),abs(src.transform.e))*1.01
    expected=(lon,lat,lon+.5,lat+.5)
    if any(abs(a-b)>tolerance for a,b in zip(src.bounds,expected)):
        raise ValueError(f'Building extent does not match its central 0.5-degree patch: {src.name}')

def hourly_sunlit(prepared,vector):
    started=time.perf_counter();out=np.zeros(prepared.surface.shape,np.uint8)
    if prepared.metadata['flat']:out[prepared.valid]=1;return out,time.perf_counter()-started
    for r0,r1,c0,c1,cr,cc,local,peak in prepared.chunks:
        shifts=rounded_shifts(float(peak),vector,prepared.dx,prepared.dy,*local.shape)
        shadow=_shadow_fused(local,*shifts,peak)
        out[r0:r1,c0:c1]=1-shadow[cr:cr+r1-r0,cc:cc+c1-c0]
    out[~prepared.valid]=0
    return out,time.perf_counter()-started

def to_native_center(packed,p):
    out=np.zeros(p.native_shape,np.uint32)
    reproject(source=packed,destination=out,src_transform=p.sim_transform,src_crs=p.sim_crs,
              src_nodata=0,dst_transform=p.out_transform,dst_crs=p.native_crs,dst_nodata=0,
              resampling=Resampling.nearest,num_threads=1)
    return out

def configuration(args):
    return {'algorithm':VERSION,'minimum_solar_elevation_deg':args.min_solar_elevation_deg,
            'sun_min_z':args.sun_min_z,'buffer_deg':args.buffer_deg,'res_m':args.res_m,
            'building_max_height_m':args.building_max_height_m,'bit_value':args.bit_value,
            'chunk_pixels':args.chunk_pixels,'overlap_pixels':args.overlap_pixels,
            'require_complete_buffer':args.require_complete_buffer,
            'solar_sha256':hashlib.sha256(Path(solar_utc.__file__).read_bytes()).hexdigest(),
            'geometry_sha256':hashlib.sha256(Path(geo.__file__).read_bytes()).hexdigest()}

def compatible_existing(path,signature,fingerprint,lon,lat,date,verify):
    if not path.exists():return False,'absent'
    try:
        with rasterio.open(path) as d:
            t=d.tags()
            if d.count!=1 or d.dtypes[0]!='uint32' or d.crs!=rasterio.crs.CRS.from_epsg(4326):return False,'wrong_raster_structure'
            if list(d.shape)!=json.loads(t.get('OUTPUT_SHAPE','null')) or list(d.transform)!=json.loads(t.get('OUTPUT_TRANSFORM','null')):return False,'output_grid_mismatch'
            if t.get('CPU_BUILDING_SIGNATURE')!=signature or not t.get('SOURCE_FINGERPRINT') or (fingerprint is not None and t.get('SOURCE_FINGERPRINT')!=fingerprint) or t.get('PATCH_ID')!=patch_id(lon,lat) or t.get('DATE_UTC')!=date.isoformat():return False,'source_or_configuration_mismatch'
            if t.get('BUILDING_NODATA_POLICY')!=NODATA_POLICY:
                paths=json.loads(t.get('BUILDING_SOURCE_FILES','[]'))
                if not paths:return False,'legacy_source_validity_unverifiable'
                for source in paths:
                    stat=Path(source).stat()
                    if not legacy_source_safe_for_zero_only_policy(source,stat.st_size,stat.st_mtime_ns):
                        return False,'legacy_nodata_or_mask_requires_recompute'
            eligible=int(t['ELIGIBLE_UTC_BITMASK'])
            if verify=='full':windows=(w for _,w in d.block_windows(1))
            else:windows=[Window(0,0,min(16,d.width),min(16,d.height)),Window(max(0,d.width-16),max(0,d.height-16),min(16,d.width),min(16,d.height))]
            for w in windows:
                data=d.read(1,window=w)
                if np.any(data&np.uint32(((1<<24)-1)^eligible)) or np.any(data>>np.uint32(24)):return False,'invalid_bit_encoding'
        return True,'verified'
    except Exception as e:return False,f'unreadable: {type(e).__name__}: {e}'

def atomic_product(path,data,valid,transform,crs,tags,compress,verify):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.stem+'.part-',suffix='.tif',dir=path.parent);os.close(fd);temp=Path(name)
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(temp,'w',driver='GTiff',height=data.shape[0],width=data.shape[1],count=1,dtype='uint32',crs=crs,transform=transform,
                               compress=compress,tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER',NUM_THREADS='1') as d:
                d.write(data,1);d.write_mask(valid.astype(np.uint8)*255);d.update_tags(**tags)
        ok,reason=compatible_existing(temp,tags['CPU_BUILDING_SIGNATURE'],tags['SOURCE_FINGERPRINT'],float(tags['LON0']),float(tags['LAT0']),dt.date.fromisoformat(tags['DATE_UTC']),verify)
        if not ok:raise IOError('Temporary output failed validation: '+reason)
        # Windows FlushFileBuffers needs a writable handle; also valid on Linux.
        with temp.open('r+b') as f:os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()

class Audit:
    def __init__(self,root,args,signature):
        self.path=root/f'{dt.datetime.now(UTC):%Y%m%d_%H%M%S_%f}_{os.getpid()}'
        self.path.mkdir(parents=True,exist_ok=False)
        self.files=[];self.counts=Counter();self.started=time.perf_counter();self.signature=signature
        self.samples=deque(maxlen=100);self.available_total=0;self.planned_total=0;self.available_done=0
        self.records=self.writer('records.csv',STATUS_FIELDS)
        self.unresolved=self.writer('unresolved_tasks.csv',STATUS_FIELDS)
        self.patches=self.writer('patch_records.csv',['patch_id','input_path','status','input_read_prepare_seconds','workers_used','dates','metadata_json','error'])
        self.hours=self.writer('hourly_timing.csv',['patch_id','date','hour_utc','status','sun_elevation_deg','worker_wall_seconds']) if args.hourly_log else None
        atomic_json(self.path/'parameters.json',vars(args))
    def writer(self,name,fields):
        f=(self.path/name).open('w',encoding='utf-8-sig',newline='',buffering=1024*1024);self.files.append(f)
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();return w
    def row(self,lon,lat,date,name,source,out,status,eligible='',worker_seconds='',latency='',write_seconds='',error=''):
        row=dict(zip(STATUS_FIELDS,[dt.datetime.now(UTC).isoformat(),patch_id(lon,lat),date.isoformat(),name,str(source or ''),str(out),status,eligible,worker_seconds,latency,write_seconds,error]))
        self.records.writerow(row);self.counts[status]+=1
        if source:self.available_done+=1
        if status in ['source_missing','input_invalid','existing_conflict','failed']:self.unresolved.writerow(row)
    def checkpoint(self,last_patch=None,final_status='running'):
        for f in self.files:f.flush()
        data={'status':final_status,'signature':self.signature,'elapsed_seconds':time.perf_counter()-self.started,
              'counts':dict(self.counts),'progress':self.progress(),'last_patch':last_patch,'time_utc':dt.datetime.now(UTC).isoformat()}
        atomic_json(self.path/'checkpoint.json',data)
        return data
    def progress(self):
        remaining=max(0,self.available_total-self.available_done)
        files=sum(n for n,s in self.samples);seconds=sum(s for n,s in self.samples)
        rate=files/seconds if seconds>0 and files>0 else None
        eta=remaining/rate if rate else (0. if remaining==0 else None)
        return {'planned_files':self.planned_total,'accounted_files':sum(self.counts.values()),
                'source_available_files':self.available_total,'source_unavailable_files':self.planned_total-self.available_total,
                'remaining_source_available_files':remaining,'rolling_generated_files_per_second':rate,
                'eta_seconds':eta,'eta_finish_utc':(dt.datetime.now(UTC)+dt.timedelta(seconds=eta)).isoformat() if eta is not None else None,
                'eta_sample_patches':len(self.samples),'eta_excludes_unavailable_sources':True}
    def progress_text(self):
        p=self.progress();eta=p['eta_seconds']
        duration='warming_up' if eta is None else str(dt.timedelta(seconds=round(eta)))
        return f"accounted={p['accounted_files']:,}/{p['planned_files']:,} generated={self.counts['generated']:,} remaining_with_source={p['remaining_source_available_files']:,} ETA={duration} ETA_end_UTC={p['eta_finish_utc']} samples={p['eta_sample_patches']}"
    def close(self):
        for f in self.files:f.close()

def schedule_dates(lon,lat,dates,prepared,args,signature,audit,pool):
    p=prepared
    budget=int(args.max_memory_gb*1024**3) if args.max_memory_gb>0 else int(available_memory()*.60)
    # Reserve coordinator packing/reprojection/write temporaries as well as shared arrays.
    shared=sum(c[6].nbytes for c in p.chunks)+p.surface.nbytes+p.valid.nbytes
    shared+=p.surface.size*12+int(np.prod(p.native_shape))*10
    per_date=p.surface.size*4
    per_worker=p.surface.size*2+max(c[6].size for c in p.chunks)
    worker_count=min(args.workers,max(1,int((budget-shared-per_date)/max(1,per_worker))))
    if budget<shared+per_date+per_worker:raise MemoryError('Configured/available RAM cannot safely hold one patch/date/hour. Increase budget or reduce the simulation size.')
    date_count=min(args.dates_per_batch,max(1,int((budget-shared-worker_count*per_worker)/per_date)))
    emit(f'PATCH {patch_id(lon,lat)} buffered height grid={p.surface.shape}, workers={worker_count}, dates_per_batch={date_count}')
    threshold=max(args.sun_min_z,math.sin(math.radians(args.min_solar_elevation_deg)))
    all_items=sorted(dates.items())
    last_progress=time.perf_counter()
    for offset in range(0,len(all_items),date_count):
        batch=all_items[offset:offset+date_count];states={};jobs=[]
        for date,name in batch:
            state={'packed':np.zeros(p.surface.shape,np.uint32),'pending':0,'hours':[],'seconds':0.,'started':time.perf_counter(),'error':None,'name':name}
            states[date]=state
            for hour in range(24):
                v=solar_utc.sun_vector_utc(dt.datetime.combine(date,dt.time(hour,tzinfo=UTC)),lat+.25,lon+.25)
                z=float(v[2]);eligible=math.isfinite(z) and z>threshold
                if eligible:
                    jobs.append((date,hour,v));state['hours'].append(hour);state['pending']+=1
                elif audit.hours:audit.hours.writerow({'patch_id':patch_id(lon,lat),'date':date.isoformat(),'hour_utc':hour,'status':'skipped_solar_threshold','sun_elevation_deg':math.degrees(math.asin(max(-1.,min(1.,z)))),'worker_wall_seconds':0})
        def finish(date):
            s=states[date];out=target_path(Path(args.out_root),lon,lat,date,s['name'])
            if s['error'] is not None:
                audit.row(lon,lat,date,s['name'],args._source_path,out,'failed',len(s['hours']),s['seconds'],time.perf_counter()-s['started'],error=s['error'])
                s['packed']=None
                if args.stop_on_error:raise RuntimeError(s['error'])
                return
            write_start=time.perf_counter()
            try:
                data=to_native_center(s['packed'],p)
                tags={'CPU_BUILDING_SIGNATURE':signature,'ALGORITHM_VERSION':VERSION,'SOURCE_FINGERPRINT':p.input_fingerprint,
                      'PATCH_ID':patch_id(lon,lat),'LON0':str(lon),'LAT0':str(lat),'DATE_UTC':date.isoformat(),
                      'ELIGIBLE_UTC_BITMASK':str(sum(1<<h for h in s['hours'])),'MINIMUM_SOLAR_ELEVATION_DEG':str(args.min_solar_elevation_deg),
                      'EXECUTION_BACKEND':'CPU_NUMBA_NOGIL','BIT_SEMANTICS':f'bit0=UTC00 .. bit23=UTC23; 1={args.bit_value}; night=0; zero height is valid',
                      'FULL_PADDED_INPUT_SHAPE':json.dumps(list(p.surface.shape)),'OUTPUT_CENTRAL_PATCH_DEGREES':'0.5',
                      'BUILDING_SOURCE_FILES':json.dumps(p.metadata['used_source_files']),
                      'BUILDING_NODATA_POLICY':NODATA_POLICY,
                      'BUILDING_SOURCE_VALIDITY':json.dumps(p.metadata['source_validity']),
                      'MISSING_BUFFER_PATCH_IDS':json.dumps(p.metadata['missing_buffer_patch_ids']),
                      'BIT_VALUE':args.bit_value,
                      'INPUT_PATH':args._source_path,'BUILDING_BUFFER_DEGREES':str(args.buffer_deg),
                      'PROJECTION_MODE':p.metadata['projection_mode'],'COMPUTE_WORKERS':str(worker_count),
                      'OUTPUT_SHAPE':json.dumps(list(data.shape)),'OUTPUT_TRANSFORM':json.dumps(list(p.out_transform)),
                      'WORKER_WALL_SECONDS_SUM':str(s['seconds'])}
                atomic_product(out,data,p.native_valid_center,p.out_transform,p.native_crs,tags,args.compress,args.verify_existing)
                audit.row(lon,lat,date,s['name'],args._source_path,out,'generated',len(s['hours']),s['seconds'],time.perf_counter()-s['started'],time.perf_counter()-write_start)
            except Exception as e:
                audit.row(lon,lat,date,s['name'],args._source_path,out,'failed',len(s['hours']),s['seconds'],time.perf_counter()-s['started'],time.perf_counter()-write_start,f'{type(e).__name__}: {e}')
                if args.stop_on_error:raise
            finally:s['packed']=None
        for date,s in states.items():
            if s['pending']==0:finish(date)
        iterator=iter(jobs);pending={};exhausted=False
        while pending or not exhausted:
            while not exhausted and len(pending)<worker_count:
                try:date,hour,vector=next(iterator)
                except StopIteration:exhausted=True;break
                pending[pool.submit(hourly_sunlit,p,vector)]=(date,hour,vector)
            if not pending:continue
            done,_=wait(pending,timeout=1.,return_when=FIRST_COMPLETED)
            for future in done:
                date,hour,v=pending.pop(future);s=states[date]
                try:
                    sunlit,seconds=future.result();s['seconds']+=seconds
                    if s['error'] is None:s['packed']|=((sunlit if args.bit_value=='sunlit' else 1-sunlit).astype(np.uint32)<<np.uint32(hour))
                    if audit.hours:audit.hours.writerow({'patch_id':patch_id(lon,lat),'date':date.isoformat(),'hour_utc':hour,'status':'computed','sun_elevation_deg':math.degrees(math.asin(float(v[2]))),'worker_wall_seconds':seconds})
                    del sunlit
                except Exception as e:s['error']=f'UTC{hour:02d}: {type(e).__name__}: {e}'
                s['pending']-=1
                if s['pending']==0:finish(date)
            if time.perf_counter()-last_progress>=args.progress_seconds:
                emit(f'PROGRESS patch={patch_id(lon,lat)} {audit.progress_text()} counts={dict(audit.counts)} active_hours={len(pending)}')
                audit.checkpoint(patch_id(lon,lat));last_progress=time.perf_counter()
        audit.checkpoint(patch_id(lon,lat))
    return worker_count

def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode',choices=['missing','all'],default='missing')
    p.add_argument('--missing-list',default=str(Path(__file__).with_name('missing_Building_filenames.txt')))
    p.add_argument('--building-root',action='append',help='Repeatable recursive source root; earlier root wins duplicate IDs.')
    p.add_argument('--out-root',default='__ROOT_LINUX_PROJECT__/ShadowProduct/Building_202610')
    p.add_argument('--audit-root',help='Optional separate directory for progress and audit logs.')
    p.add_argument('--years',nargs='+',type=int,default=[2019],help='All mode only; missing mode takes dates from filenames.')
    p.add_argument('--months',nargs='+',type=int,default=list(range(1,13)))
    p.add_argument('--days',nargs='+',type=int,default=[15])
    p.add_argument('--workers',type=int,default=min(24,os.cpu_count() or 1))
    p.add_argument('--dates-per-batch',type=int,default=12)
    p.add_argument('--max-memory-gb',type=float,default=0.,help='0: automatically use up to 60 percent of currently available RAM.')
    p.add_argument('--resume',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--overwrite',action='store_true',help='Explicitly recompute and atomically replace existing products.')
    p.add_argument('--verify-existing',choices=['quick','full'],default='quick')
    p.add_argument('--min-solar-elevation-deg',type=float,default=5.)
    p.add_argument('--sun-min-z',type=float,default=.01)
    p.add_argument('--buffer-deg',type=float,default=.1)
    p.add_argument('--require-complete-buffer',action='store_true',help='Reject missing neighbor height files instead of legacy zero fill.')
    p.add_argument('--res-m',type=float,default=10.)
    p.add_argument('--building-max-height-m',type=float,default=255.)
    p.add_argument('--bit-value',choices=['sunlit','shadow'],default='sunlit')
    p.add_argument('--chunk-pixels',type=int,default=8000)
    p.add_argument('--overlap-pixels',type=int,default=512)
    p.add_argument('--max-sim-pixels',type=int,default=120_000_000)
    p.add_argument('--compress',choices=['LZW','DEFLATE','ZSTD'],default='LZW')
    p.add_argument('--patch-id',help='Single patch, e.g. --patch-id=-166.0_61.5')
    p.add_argument('--limit-patches',type=int,default=0)
    p.add_argument('--limit-dates',type=int,default=0)
    p.add_argument('--hourly-log',action='store_true')
    p.add_argument('--progress-seconds',type=float,default=30.)
    p.add_argument('--stop-on-error',action='store_true')
    p.add_argument('--plan-only',action='store_true',help='Index filenames and count source availability; do not open raster pixels.')
    a=p.parse_args()
    if not 1<=a.workers<=24:p.error('--workers must be 1..24')
    if a.dates_per_batch<1 or a.chunk_pixels<1 or a.overlap_pixels<0 or a.progress_seconds<=0:p.error('Invalid batching/chunk/progress settings.')
    if not all(math.isfinite(x) for x in [a.max_memory_gb,a.min_solar_elevation_deg,a.sun_min_z,a.buffer_deg,a.res_m,a.building_max_height_m,a.progress_seconds]):p.error('Numeric settings must be finite.')
    if a.max_memory_gb<0 or a.max_sim_pixels<1 or not 0<=a.buffer_deg<=.5 or a.res_m<=0:p.error('Invalid memory/buffer/resolution settings.')
    if not 0<=a.min_solar_elevation_deg<90 or not 0<=a.sun_min_z<1 or not 1<=a.building_max_height_m<=255:p.error('Invalid solar/height settings.')
    a.building_root=a.building_root or ['__ROOT_LINUX_PROJECT__/ShadowProduct/Building_GBA']
    for root in a.building_root:
        if not Path(root).is_dir():p.error('Building root unavailable: '+root)
    if a.patch_id:
        try:lon,lat=map(float,a.patch_id.split('_'));validated_coordinate(lon,lat);a.patch_id=patch_id(lon,lat)
        except Exception:p.error('Invalid --patch-id.')
    return a

def main():
    args=arguments();roots=[Path(r) for r in args.building_root];out=Path(args.out_root)
    audit_root=Path(args.audit_root) if args.audit_root else out/'_cpu_audit'
    config=configuration(args);signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    with run_lock(out/'_cpu_state'):
        audit=Audit(audit_root,args,signature);fatal=None;interrupted=False
        try:
            emit(f'CPU ONLY mode={args.mode}, workers<={args.workers}, threshold={args.min_solar_elevation_deg}deg, resume={args.resume}, bit_value={args.bit_value}, out={out}')
            sources,source_duplicates=scan_buildings(roots)
            emit(f'INDEX building_patches={len(sources):,}, duplicate_sources={source_duplicates:,}; recursive source lookup')
            if not sources:raise ValueError('No building-height filenames found under the configured recursive roots.')
            if args.mode=='missing':
                plans,total,duplicates=read_missing(Path(args.missing_list),args.patch_id)
            else:
                dates=sorted({dt.date(y,m,d) for y,m,d in itertools.product(args.years,args.months,args.days)})
                plans=OrderedDict((key,{d:filename(*key,d) for d in dates}) for key in sorted(sources) if not args.patch_id or patch_id(*key)==args.patch_id)
                duplicates=0;total=sum(len(v) for v in plans.values())
            items=list(plans.items())
            if args.limit_patches>0:items=items[:args.limit_patches]
            if args.limit_dates>0:items=[(k,dict(sorted(v.items())[:args.limit_dates])) for k,v in items]
            tasks=sum(len(v) for _,v in items)
            available=sum(len(v) for key,v in items if key in sources)
            audit.planned_total=tasks;audit.available_total=available
            if tasks==0:raise ValueError('No selected tasks; check mode, list, input tree and filters.')
            with (audit.path/'source_availability.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.writer(f);writer.writerow(['patch_id','requested_files','center_source_found','input_path'])
                writer.writerows((patch_id(*key),len(dates),key in sources,str(sources.get(key,''))) for key,dates in items)
            atomic_json(audit.path/'plan_summary.json',{'mode':args.mode,'unfiltered_task_count':total,'selected_task_count':tasks,'selected_patch_count':len(items),'indexed_building_patches':len(sources),'source_available_files':available,'source_unavailable_files':tasks-available,'duplicate_sources_ignored':source_duplicates,'duplicate_rows_or_sources_ignored':duplicates,'configuration':config,'signature':signature})
            emit(f'PLAN patches={len(items):,}, patch-dates={tasks:,}, with_source={available:,}, source_missing={tasks-available:,}, duplicates_ignored={duplicates:,}')
            if args.plan_only:
                atomic_json(audit.path/'summary.json',audit.checkpoint(final_status='plan_only'));return 0
            # Compile the readonly array specialization once, before launching workers.
            t=time.perf_counter();warm=np.zeros((2,2),np.float32);warm.setflags(write=False)
            _shadow_fused(warm,np.zeros(1,np.int64),np.zeros(1,np.int64),np.zeros(1,np.float32),np.zeros(1,np.float32),np.float32(.5),np.float32(0.))
            jit_seconds=time.perf_counter()-t
            emit(f'CPU kernel ready in {jit_seconds:.3f}s; no CUDA/PyTorch imported')
            with ThreadPoolExecutor(max_workers=args.workers,thread_name_prefix='shade_cpu') as pool:
                for index,((lon,lat),dates) in enumerate(items,1):
                    source=sources.get((lon,lat));patch_started=time.perf_counter();generated_before=audit.counts['generated']
                    bounds,neighbors=neighbor_sources(sources,lon,lat,args.buffer_deg)
                    fp=None
                    if source is not None:
                        fp=source_fingerprint(neighbors)
                    pending_dates={}
                    for date,name in sorted(dates.items()):
                        name=product_name(name,args.bit_value)
                        dest=target_path(out,lon,lat,date,name)
                        ok,reason=compatible_existing(dest,signature,fp,lon,lat,date,args.verify_existing) if args.resume and not args.overwrite else (False,'forced_recompute')
                        if ok:audit.row(lon,lat,date,name,source,dest,'already_complete');continue
                        if dest.exists() and not args.overwrite:
                            audit.row(lon,lat,date,name,source,dest,'existing_conflict',error=reason+'; inspect first, then explicitly use --overwrite if replacement is intended');continue
                        if source is None:
                            audit.row(lon,lat,date,name,None,dest,'source_missing',error='Center building-height raster not found in recursive source index; no placeholder output produced');continue
                        pending_dates[date]=name
                    if not pending_dates:
                        if index%100==0:emit(f'SCAN {index:,}/{len(items):,} {audit.progress_text()} counts={dict(audit.counts)}');audit.checkpoint(patch_id(lon,lat))
                        continue
                    prepared=None;read_start=time.perf_counter();args._source_path=str(source)
                    try:
                        prepared=prepare_buildings(source,lon,lat,args,neighbors,fp)
                        prepared_seconds=time.perf_counter()-read_start
                        workers=schedule_dates(lon,lat,pending_dates,prepared,args,signature,audit,pool)
                        audit.patches.writerow({'patch_id':patch_id(lon,lat),'input_path':str(source),'status':'processed','input_read_prepare_seconds':prepared_seconds,
                                                'workers_used':workers,'dates':len(pending_dates),'metadata_json':json.dumps(prepared.metadata),'error':''})
                    except Exception as e:
                        if prepared is not None:pool.shutdown(wait=True,cancel_futures=True);raise
                        err=f'{type(e).__name__}: {e}'
                        audit.patches.writerow({'patch_id':patch_id(lon,lat),'input_path':str(source),'status':'input_invalid','input_read_prepare_seconds':time.perf_counter()-read_start,'error':err})
                        for date,name in pending_dates.items():audit.row(lon,lat,date,name,source,target_path(out,lon,lat,date,name),'input_invalid',error=err)
                        emit(f'INPUT ERROR {patch_id(lon,lat)} {err}')
                        if args.stop_on_error:raise
                    finally:prepared=None
                    new_files=audit.counts['generated']-generated_before
                    if new_files:audit.samples.append((new_files,time.perf_counter()-patch_started))
                    audit.checkpoint(patch_id(lon,lat))
                    emit(f'PATCH DONE {index:,}/{len(items):,} {audit.progress_text()} counts={dict(audit.counts)}')
            unresolved=sum(audit.counts[k] for k in ['source_missing','input_invalid','existing_conflict','failed'])
            summary=audit.checkpoint(final_status='complete' if not unresolved else 'complete_with_unresolved')
            summary.update({'planned_tasks':tasks,'planned_patches':len(items),'unresolved_tasks':unresolved,'jit_warmup_seconds':jit_seconds,
                            'compute_thread_limit':args.workers,'configuration':config,'cpu_count':os.cpu_count(),'python':sys.version,
                            'numpy':np.__version__,'rasterio':rasterio.__version__,'output_root':str(out),'resume_strategy':'Validated atomic TIFFs are durable checkpoints; pending/partial dates rerun.'})
            atomic_json(audit.path/'summary.json',summary)
            emit(f'DONE {summary["status"]}: {dict(audit.counts)}; audit={audit.path}')
            return 0 if unresolved==0 else 2
        except KeyboardInterrupt:
            interrupted=True;emit('Interrupted: published files are retained; unfinished dates will rerun on restart.');return 130
        except Exception as e:
            fatal=f'{type(e).__name__}: {e}';emit('FATAL '+fatal);return 1
        finally:
            if fatal or interrupted:
                state=audit.checkpoint(final_status='interrupted' if interrupted else 'failed');state['error']=fatal;atomic_json(audit.path/'summary.json',state)
            audit.close()

if __name__=='__main__':
    try:code=main()
    except Exception as e:emit(f'FATAL {type(e).__name__}: {e}');code=1
    raise SystemExit(code)

