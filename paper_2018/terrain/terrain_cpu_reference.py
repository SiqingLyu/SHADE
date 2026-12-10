#!/usr/bin/env python3
"""CPU Terrain merged-Unique hotfix: indexed Arctic/Antarctica inventory,
explicit removed-zero exclusions, unchanged recursive WorldDEM sources,
zero-elevation receivers, bounded hourly threads, ETA and atomic resume.

SHADE geometry follows project_shadows_graphical_global_safe.py. Numba fuses
the exact ordered rounded shifts without PyTorch, CUDA or a GPU runtime.
One padded DEM is shared read-only by at most 24 one-thread, nogil kernels.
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
from china_region import load_region

# Set once per GPU process; all six processes share the same IOControl instance.
IO_GATE=None

VERSION='terrain_cpu_polar_nodata_zero_hotfix_v2_20261015'
HOTFIX_RELEASE='terrain_cpu_merged_unique_hotfix_v4_20261015'
LEGACY_VERSION='terrain_cpu_exact_rounded_shift_v1_20261013'
INPUT_POLICY='all_declared_nodata_mask_nonfinite_and_legacy_sentinel_to_zero_v2'
SOURCE_SELECTION_POLICY='merged_polar_index_and_removed_zero_exclusions_v4_20261015'
FILE_RE=re.compile(r'^([+-]?\d+(?:\.\d+)?)_([+-]?\d+(?:\.\d+)?)_(\d{8})_terrain_only_sunlitbit_utc24_30m_uint32\.tif$',re.I)
DEM_RE=re.compile(r'^([+-]?\d+(?:\.\d+)?)_([+-]?\d+(?:\.\d+)?)\.tiff?$',re.I)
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
def filename(lon,lat,date):return f'{patch_id(lon,lat)}_{date:%Y%m%d}_terrain_only_sunlitbit_utc24_30m_uint32.tif'
def target_path(root,lon,lat,date,name):return root/'terrain_only'/f'{date:%Y}'/f'{date:%m}'/tile_folder(lon,lat)/name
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
    root.mkdir(parents=True,exist_ok=True);f=(root/'cpu_terrain.lock').open('a+b')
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
            if not m:raise ValueError(f'Malformed Terrain filename at line {line}: {name[:200]}')
            lon,lat=float(m[1]),float(m[2]);validated_coordinate(lon,lat)
            if selected_patch and patch_id(lon,lat)!=selected_patch:continue
            date=dt.datetime.strptime(m[3],'%Y%m%d').date()
            dates=plans.setdefault((lon,lat),{})
            if date in dates:duplicates+=1;continue
            dates[date]=name;total+=1
    return plans,total,duplicates

def full_plan(roots,dates,selected_patch=None):
    plans=OrderedDict();sources={};duplicate_sources=0
    for root in roots:
        for directory,subdirs,files in os.walk(root):
            subdirs.sort()
            for name in sorted(files):
                m=DEM_RE.fullmatch(name)
                if not m:continue
                lon,lat=float(m[1]),float(m[2]);validated_coordinate(lon,lat)
                if selected_patch and patch_id(lon,lat)!=selected_patch:continue
                key=(lon,lat)
                if key in sources:duplicate_sources+=1;continue
                sources[key]=Path(directory)/name;plans[key]={d:filename(lon,lat,d) for d in dates}
    return plans,sources,duplicate_sources

def find_dem(roots,lon,lat):
    name=f'{patch_id(lon,lat)}.tif'
    folders=[tile_folder(lon,lat)]
    # Source archives differ on the hemisphere letter at a zero-degree edge.
    if lon<0:folders+=list({s.replace('_E000_','_W000_') for s in folders})
    if lat<0:folders+=list({s[:-5]+'_S000' if s.endswith('_N000') else s for s in folders})
    for root in roots:
        for p in [root/f/name for f in dict.fromkeys(folders)]+[root/name]:
            if p.is_file():return p
    return None

class AllNoDataError(ValueError):
    pass

def polar_source_rank(path):
    """Curated source precedence applies across nested folders, never to heights."""
    parts=Path(path).parts
    for name in parts:
        if name.startswith(('arctic_repaired_nonzero_upload_','antarctica_repaired_nonzero_upload_')):
            suffix=name.rsplit('_',1)[-1]
            return (0,-int(suffix) if suffix.isdigit() else 0)
    for name in parts:
        if name.startswith('PolarDEM_AEQD_30m_Unique_'):
            suffix=name.rsplit('_',1)[-1]
            return (10,-int(suffix) if suffix.isdigit() else 0)
    if 'Arctic' in parts or 'Antarctica' in parts:return (20,0)
    if '60Nupper_DEM_FABDEM_AEQD_30m_Nodata0' in parts:return (50,0)
    if '60Nupper_DEM_ArcticDEM_Fill_AEQD_30m_Nodata0' in parts:return (60,0)
    if 'Antarctica_REMADEM_AEQD_30m_Nodata0' in parts:return (70,0)
    return (100,0)

def indexed_polar_relative(text,expected_patch):
    """Interpret only the region/tile/name suffix, never a CSV's local drive."""
    parts=str(text).replace('\\','/').split('/')
    starts=[i for i,part in enumerate(parts) if part in ('Arctic','Antarctica')]
    if len(starts)!=1:raise ValueError('Expected one Arctic/Antarctica path component')
    suffix=parts[starts[0]:]
    if len(suffix)!=3 or any(part in ('','.', '..') or ':' in part for part in suffix):
        raise ValueError('Expected a safe region/tile/filename path')
    match=DEM_RE.fullmatch(suffix[-1])
    if not match or patch_id(float(match[1]),float(match[2]))!=expected_patch:
        raise ValueError('Patch coordinate/path mismatch')
    return Path(*suffix)

def read_merged_polar_index(root):
    """Validate the current on-disk inventory; CSV Windows paths are portable."""
    root=Path(root)
    index_path=root/'DEM_INDEX.csv';removed_path=root/'REMOVED_ALL_ZERO_20261015.csv'
    for path in (index_path,removed_path):
        if not path.is_file():raise ValueError(f'Merged PolarDEM metadata missing: {path}')
    expected={};hashes={};repaired=0
    with index_path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'lon0','lat0','path','sha256'}.issubset(reader.fieldnames or []):raise ValueError(f'Invalid DEM_INDEX columns: {index_path}')
        for line,row in enumerate(reader,2):
            try:
                lon,lat=float(row['lon0']),float(row['lat0']);validated_coordinate(lon,lat);key=(lon,lat)
                relative=indexed_polar_relative(row['path'],patch_id(lon,lat))
                if key in expected:raise ValueError('Duplicate patch in current DEM_INDEX')
                if not re.fullmatch('[0-9a-fA-F]{64}',row['sha256']):raise ValueError('Invalid SHA256')
                if str(row.get('all_zero','false')).strip().lower() in ('true','1'):
                    raise ValueError('Current DEM_INDEX still lists an all-zero patch')
                expected[key]=relative;hashes[key]=row['sha256'].lower()
                repaired+=row.get('preparation','').startswith(('arctic_repaired_nonzero_upload_','antarctica_repaired_nonzero_upload_'))
            except Exception as error:raise ValueError(f'Invalid {index_path}, row {line}: {error}') from error
    removed={}
    with removed_path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'patch_id','relative_path','sha256'}.issubset(reader.fieldnames or []):raise ValueError(f'Invalid removed-zero columns: {removed_path}')
        for line,row in enumerate(reader,2):
            try:
                lon,lat=map(float,row['patch_id'].split('_'));validated_coordinate(lon,lat);key=(lon,lat)
                relative=indexed_polar_relative(row['relative_path'],patch_id(lon,lat))
                if key in removed or key in expected:raise ValueError('Duplicate or active/removed patch contradiction')
                if not re.fullmatch('[0-9a-fA-F]{64}',row['sha256']):raise ValueError('Invalid SHA256')
                removed[key]={'patch_id':patch_id(lon,lat),'manifest_path':str(removed_path),
                    'relative_path':relative.as_posix(),'deleted_sha256':row['sha256'].lower()}
            except Exception as error:raise ValueError(f'Invalid {removed_path}, row {line}: {error}') from error
    actual={}
    def onerror(error):raise OSError(f'Cannot enumerate PolarDEM directory: {error}') from error
    for region in ('Arctic','Antarctica'):
        folder=root/region
        if not folder.is_dir():raise ValueError(f'Merged PolarDEM region folder missing: {folder}')
        for directory,subdirs,files in os.walk(folder,onerror=onerror):
            subdirs.sort()
            for name in sorted(files):
                match=DEM_RE.fullmatch(name)
                if not match:continue
                lon,lat=float(match[1]),float(match[2]);validated_coordinate(lon,lat);key=(lon,lat)
                candidate=Path(directory)/name
                if key in actual:raise ValueError(f'Duplicate merged PolarDEM filename: {candidate}')
                if key in removed:raise ValueError(f'Removed all-zero TIFF is still present: {candidate}')
                actual[key]=candidate
    missing=[relative.as_posix() for key,relative in expected.items() if key not in actual or actual[key].relative_to(root)!=relative]
    extra=[str(path) for key,path in actual.items() if key not in expected]
    if missing or extra:
        raise ValueError(f'Merged PolarDEM upload/index mismatch: missing={len(missing)}, unindexed={len(extra)}; '
                         f'missing_examples={missing[:5]}, unindexed_examples={extra[:5]}')
    return actual,removed,hashes,repaired

def scan_dem_sources(roots,polar_roots,high_lat_threshold):
    """WorldDEM recursion is unchanged; current PolarDEM is index-authoritative."""
    regular={};duplicates=0
    def onerror(error):raise OSError(f'Cannot enumerate DEM directory: {error}') from error
    for root in roots:
        for directory,subdirs,files in os.walk(root,onerror=onerror):
            subdirs.sort();folder=Path(directory)
            for name in sorted(files):
                match=DEM_RE.fullmatch(name)
                if not match:continue
                lon,lat=float(match[1]),float(match[2]);validated_coordinate(lon,lat);key=(lon,lat);candidate=folder/name
                if key in regular:
                    duplicates+=1
                    if polar_source_rank(candidate)>=polar_source_rank(regular[key]):continue
                regular[key]=candidate
    polar={};removed={};polar_hashes={};repaired=0
    for root in polar_roots:
        found,excluded,hashes,count=read_merged_polar_index(root);repaired+=count
        if found.keys()&removed.keys() or excluded.keys()&polar.keys():raise ValueError('Polar roots disagree on active/removed patches')
        for key,path in found.items():
            if key in polar:
                duplicates+=1
                if polar_hashes[key]!=hashes[key]:raise ValueError(f'Polar roots have conflicting indexed data for {key}')
                continue
            polar[key]=path;polar_hashes[key]=hashes[key]
        removed.update(excluded)
    excluded={key:record for key,record in removed.items() if abs(key[1]+.25)>=high_lat_threshold}
    result={}
    for key in sorted(regular.keys()|polar.keys()):
        high=abs(key[1]+.25)>=high_lat_threshold
        if key in regular and key in polar:duplicates+=1
        if high and key in excluded:continue
        if high:
            candidates=[p for p in (polar.get(key),regular.get(key)) if p is not None]
            result[key]=min(candidates,key=polar_source_rank)
        else:result[key]=regular.get(key) or polar.get(key)
    return result,duplicates,{'regular_indexed':len(regular),'polar_indexed':len(polar),
        'selected_polar_merged':sum(key in polar and path==polar[key] for key,path in result.items()),
        'polar_repaired_rows':repaired,'polar_removed_zero_records':len(removed),
        'source_excluded_zero_patches':len(excluded),'polar_index_names_validated':True},excluded

def source_fingerprint(path,verified_zero=None):
    stat=path.stat();data={'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    sidecars={}
    for suffix in ('.msk','.aux.xml','.msk.aux.xml'):
        sidecar=Path(str(path)+suffix)
        if sidecar.is_file():
            st=sidecar.stat();sidecars[suffix]=[st.st_size,st.st_mtime_ns]
    if sidecars:data['sidecars']=sidecars
    if verified_zero:
        data['verified_zero_manifest_row_sha256']=verified_zero['manifest_row_sha256']
        data['verified_zero_pixels']=verified_zero['pixels']
    return json.dumps(data,sort_keys=True)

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
        if iterations>20000:raise RuntimeError('SHADE exceeded 20000 vertical slices; inspect DEM or solar configuration.')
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

def prepare_dem(path,lon,lat,args):
    # Keep the full padded input, including foreign terrain casting shadows into China.
    gate=IO_GATE.hold('read',Path(path).stat().st_size) if IO_GATE else contextlib.nullcontext()
    with gate:
        p=_prepare_dem_original(path,lon,lat,args)
    region=load_region(args.roi)
    if region.sha256!=args.roi_sha256:raise ValueError('ROI changed after planning')
    mask=region.mask(lon,lat,p.native_valid_center.shape,p.out_transform,p.native_crs)
    p.native_valid_center=mask
    p.metadata.update(roi_sha256=region.sha256,roi_valid_pixels=int(mask.sum()))
    return p


def _prepare_dem_original(path,lon,lat,args):
    verified_zero=getattr(args,'_verified_zero_source',None)
    fingerprint=source_fingerprint(path,verified_zero)
    with rasterio.open(path) as src:
        if src.crs is None:raise ValueError('DEM has no coordinate reference system.')
        if src.count!=1:raise ValueError('Expected a single-band DEM.')
        if src.transform.b!=0 or src.transform.d!=0 or src.transform.a<=0 or src.transform.e>=0:
            raise ValueError('Expected a north-up DEM; rotated rasters must first be warped.')
        if src.scales!=(1.,) or src.offsets!=(0.,):raise ValueError('DEM must store metres directly: scale=1, offset=0.')
        nd=src.nodata
        if verified_zero:
            if src.width*src.height!=verified_zero['pixels']:
                raise ValueError('Verified-zero manifest pixel count does not match the reference grid.')
            raw=np.zeros(src.shape,np.float32);original_nodata=np.zeros(src.shape,bool)
        else:
            raw=src.read(1).astype(np.float32)
            original_nodata=(src.read_masks(1)==0)|~np.isfinite(raw)|(raw<=-9999)
            if nd is not None and np.isfinite(nd):original_nodata|=raw==nd
        if np.all(original_nodata):raise AllNoDataError('Original entire padded DEM is NoData; no product generated.')
        tr=src.transform;crs=src.crs;bounds=tuple(src.bounds);native_shape=src.shape
        source_mask_flags=['verified_repaired_zero_all_valid'] if verified_zero else [flag.name for flag in src.mask_flag_enums[0]]
    latc=lat+.25;lonc=lon+.25
    wgs84=rasterio.crs.CRS.from_epsg(4326)
    center_geo=(lon,lat,lon+.5,min(90.,lat+.5))
    if crs.is_geographic:
        if crs!=wgs84:raise ValueError('Geographic DEMs must use EPSG:4326.')
        # Some date-line rasters store -180-degree IDs at +180 degrees.
        candidates=[(lon+s,lat,lon+.5+s,lat+.5) for s in (0.,360.,-360.)]
        def overlap_area(b):return max(0.,min(b[2],bounds[2])-max(b[0],bounds[0]))*max(0.,min(b[3],bounds[3])-max(b[1],bounds[1]))
        center_native=max(candidates,key=overlap_area)
    elif crs.is_projected:
        center_native=transform_bounds(wgs84,crs,*center_geo,densify_pts=21)
    else:raise ValueError('Unsupported DEM coordinate reference system.')
    # The filename identifies the CENTRAL 0.5-degree patch, never the padded extent.
    tolerance=max(abs(tr.a),abs(tr.e))*1.01
    if bounds[0]>center_native[0]+tolerance or bounds[1]>center_native[1]+tolerance or bounds[2]<center_native[2]-tolerance or bounds[3]<center_native[3]-tolerance:
        raise ValueError('DEM does not cover the complete central 0.5-degree patch identified by its filename.')
    crop=crop_window(center_native,tr,*native_shape)
    r0,r1,c0,c1=crop;ratio=float(original_nodata[r0:r1,c0:c1].mean())
    full_nodata_ratio=float(original_nodata.mean());raw[original_nodata]=0.
    valid_center=np.ones((r1-r0,c1-c0),bool)
    zero_ratio=float(np.mean(raw[r0:r1,c0:c1]==0))
    native_local=False
    if crs.is_projected:
        parameters=crs.to_dict();unit_factor=crs.linear_units_factor[1]
        native_local=(parameters.get('proj')=='aeqd' and abs(unit_factor-1.)<1e-12 and
                      abs(float(parameters.get('lat_0',999.))-latc)<1e-7 and
                      abs(((float(parameters.get('lon_0',999.))-lonc+180.)%360.)-180.)<1e-7)
    if verified_zero and (not native_local or abs(tr.a-30)>1e-8 or abs(tr.e+30)>1e-8):
        raise ValueError('Verified-zero records require the original patch-centered 30m AEQD reference grid.')
    if native_local:
        mode='native_projected';dx=abs(tr.a);dy=abs(tr.e)
    elif args.projection_mode=='native':
        raise ValueError('--projection-mode native requires a metre-based AEQD grid centered on this patch.')
    elif crs.is_projected or args.projection_mode=='local_aeqd' or abs(latc)>=args.high_lat_threshold:
        mode='local_aeqd';dx=dy=args.projected_res_m
    else:
        mode='wgs84'
        dx=abs(tr.a)*(111412.84*math.cos(math.radians(latc))-93.5*math.cos(3*math.radians(latc))+.118*math.cos(5*math.radians(latc)))
        dy=abs(tr.e)*(111132.92-559.82*math.cos(2*math.radians(latc))+1.175*math.cos(4*math.radians(latc))-.0023*math.cos(6*math.radians(latc)))
    if args.projection_mode=='wgs84' and abs(latc)>=args.high_lat_threshold:
        emit(f'POLAR {patch_id(lon,lat)}: enforcing local metric projection despite legacy --projection-mode wgs84')
    sim_tr=tr;sim_crs=crs;arr=raw
    if mode=='local_aeqd':
        sim_crs=rasterio.crs.CRS.from_string(f'+proj=aeqd +lat_0={latc:.12f} +lon_0={lon+.25:.12f} +datum=WGS84 +units=m +no_defs')
        x0,y0,x1,y1=transform_bounds(crs,sim_crs,*bounds,densify_pts=21)
        width=int(math.ceil((x1-x0)/args.projected_res_m));height=int(math.ceil((y1-y0)/args.projected_res_m))
        if width*height>args.max_sim_pixels:raise MemoryError(f'Projected DEM too large: {width}x{height}')
        sim_tr=from_origin(x0,y1,args.projected_res_m,args.projected_res_m)
        arr=np.zeros((height,width),np.float32)
        # Explicit zero is a valid elevation and participates in bilinear resampling.
        reproject(source=raw,destination=arr,src_transform=tr,src_crs=crs,src_nodata=None,dst_transform=sim_tr,dst_crs=sim_crs,dst_nodata=None,resampling=Resampling.bilinear,num_threads=1)
        dx=dy=args.projected_res_m
    if arr.size>args.max_sim_pixels:raise MemoryError(f'Input DEM too large: {arr.shape}')
    arr[~np.isfinite(arr)]=0.;valid=np.ones(arr.shape,bool)
    minimum=float(np.min(arr));shift=-minimum if minimum<0 else 0.
    filled=(arr+shift).astype(np.float32)
    if args.input_dtype=='int16':
        surface=np.zeros(arr.shape,np.int16);surface[valid]=np.clip(np.rint(filled[valid]),0,32767).astype(np.int16)
    else:surface=filled
    chunks=[];height,width=surface.shape;step=args.chunk_pixels;halo=args.overlap_pixels
    for a in range(0,height,step):
        for b in range(0,width,step):
            a1=min(height,a+step);b1=min(width,b+step);ia=max(0,a-halo);ib=max(0,b-halo);ia1=min(height,a1+halo);ib1=min(width,b1+halo)
            local=np.ascontiguousarray(surface[ia:ia1,ib:ib1],np.float32);local=local-np.float32(np.min(local));local.setflags(write=False)
            chunks.append((a,a1,b,b1,a-ia,b-ib,local,np.float32(np.max(local))))
    flat=float(np.max(surface[valid]))-float(np.min(surface[valid]))<1e-4
    surface.setflags(write=False);valid.setflags(write=False)
    metadata={'source_shape':list(native_shape),'source_bounds':list(bounds),'simulation_shape':list(surface.shape),'projection_mode':mode,
              'padding_degrees':{'west':center_native[0]-bounds[0],'south':center_native[1]-bounds[1],'east':bounds[2]-center_native[2],'north':bounds[3]-center_native[3]} if crs.is_geographic else None,
              'source_crs_wkt':crs.to_wkt(),'source_nodata':nd,'source_mask_flags':source_mask_flags,
              'verified_zero_source':verified_zero,
              'original_entire_nodata_ratio':full_nodata_ratio,'input_policy':INPUT_POLICY,
              'center_bounds_native':list(center_native),'center_nodata_ratio':ratio,'center_zero_ratio':zero_ratio,
              'dem_min_valid':minimum,'dem_shift_applied':shift,'flat':flat,'dx_m':dx,'dy_m':dy}
    return Prepared(surface,valid,chunks,dx,dy,native_shape,tr,crs,crop,tr*rasterio.Affine.translation(c0,r0),valid_center,sim_tr,sim_crs,metadata,fingerprint)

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
    if p.metadata['projection_mode']=='local_aeqd':
        native=np.zeros(p.native_shape,np.uint32)
        reproject(source=packed,destination=native,src_transform=p.sim_transform,src_crs=p.sim_crs,src_nodata=None,dst_transform=p.native_transform,dst_crs=p.native_crs,dst_nodata=None,resampling=Resampling.nearest,num_threads=1)
    else:native=packed
    r0,r1,c0,c1=p.crop;out=np.ascontiguousarray(native[r0:r1,c0:c1]);out[~p.native_valid_center]=0
    return out

def legacy_configuration(args):
    return {'algorithm':LEGACY_VERSION,'minimum_solar_elevation_deg':args.min_solar_elevation_deg,'sun_min_z':args.sun_min_z,
            'input_dtype':args.input_dtype,'projection_mode':args.projection_mode,'high_lat_threshold':args.high_lat_threshold,
            'projected_res_m':args.projected_res_m,'chunk_pixels':args.chunk_pixels,'overlap_pixels':args.overlap_pixels,
            'source_zero_is_valid':args.source_zero_is_valid,'max_nodata_ratio':args.max_nodata_ratio,'max_zero_ratio':args.max_zero_ratio,
            'solar_sha256':hashlib.sha256(Path(solar_utc.__file__).read_bytes()).hexdigest()}

def configuration(args):
    result=legacy_configuration(args)
    for name in ('max_nodata_ratio','max_zero_ratio','source_zero_is_valid'):result.pop(name)
    result.update(algorithm=VERSION,input_policy=INPUT_POLICY,high_latitude_uses_local_metric_crs=True)
    result.update(china_release='ChinaShadow_Terrain_20261110_v1',roi_sha256=args.roi_sha256,
                  roi_mask='pixel_center_intersects_wgs84_v1',output_layout='original_terrain_only_year_month_tile')
    return result

def compatible_existing(path,signature,fingerprint,lon,lat,date,verify,legacy_signature=None):
    if not path.exists():return False,'absent'
    try:
        with rasterio.open(path) as d:
            t=d.tags()
            if d.count!=1 or d.dtypes[0]!='uint32' or d.crs is None:return False,'wrong_raster_structure'
            if list(d.shape)!=json.loads(t.get('OUTPUT_SHAPE','null')) or list(d.transform)!=json.loads(t.get('OUTPUT_TRANSFORM','null')):return False,'output_grid_mismatch'
            legacy=legacy_signature is not None and t.get('CPU_TERRAIN_SIGNATURE')==legacy_signature
            if (t.get('CPU_TERRAIN_SIGNATURE')!=signature and not legacy) or not t.get('SOURCE_FINGERPRINT') or (not legacy and fingerprint is not None and t.get('SOURCE_FINGERPRINT')!=fingerprint) or t.get('PATCH_ID')!=patch_id(lon,lat) or t.get('DATE_UTC')!=date.isoformat():return False,'source_or_configuration_mismatch'
            if legacy:
                if d.crs!=rasterio.crs.CRS.from_epsg(4326):return False,'legacy_crs_mismatch'
            elif t.get('OUTPUT_CRS_WKT')!=d.crs.to_wkt() or t.get('TERRAIN_INPUT_POLICY')!=INPUT_POLICY:
                return False,'output_crs_or_input_policy_mismatch'
            eligible=int(t['ELIGIBLE_UTC_BITMASK'])
            if verify=='full':windows=(w for _,w in d.block_windows(1))
            else:windows=[Window(0,0,min(16,d.width),min(16,d.height)),Window(max(0,d.width-16),max(0,d.height-16),min(16,d.width),min(16,d.height))]
            for w in windows:
                data=d.read(1,window=w)
                if np.any(data&np.uint32(((1<<24)-1)^eligible)) or np.any(data>>np.uint32(24)):return False,'invalid_bit_encoding'
        return True,'legacy_kept' if legacy else 'verified'
    except Exception as e:return False,f'unreadable: {type(e).__name__}: {e}'

def atomic_product(path,data,valid,transform,crs,tags,compress,verify):
    # Charge uncompressed data+mask bytes, intentionally conservative for LZW output.
    gate=IO_GATE.hold('write',data.nbytes+valid.size) if IO_GATE else contextlib.nullcontext()
    with gate:
        return _atomic_product_original(path,data,valid,transform,crs,tags,compress,verify)


def _atomic_product_original(path,data,valid,transform,crs,tags,compress,verify):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.stem+'.part-',suffix='.tif',dir=path.parent);os.close(fd);temp=Path(name)
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(temp,'w',driver='GTiff',height=data.shape[0],width=data.shape[1],count=1,dtype='uint32',crs=crs,transform=transform,
                               compress=compress,tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER',NUM_THREADS='1') as d:
                d.write(data,1);d.write_mask(valid.astype(np.uint8)*255);d.update_tags(**tags)
        ok,reason=compatible_existing(temp,tags['CPU_TERRAIN_SIGNATURE'],tags['SOURCE_FINGERPRINT'],float(tags['LON0']),float(tags['LAT0']),dt.date.fromisoformat(tags['DATE_UTC']),verify)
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
        self.samples=deque(maxlen=100);self.planned_total=0;self.available_total=0;self.available_done=0;self.excluded_total=0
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
        if status in ['source_missing','input_invalid','all_nodata','existing_conflict','failed']:self.unresolved.writerow(row)
    def checkpoint(self,last_patch=None,final_status='running'):
        for f in self.files:f.flush()
        data={'status':final_status,'signature':self.signature,'elapsed_seconds':time.perf_counter()-self.started,
              'counts':dict(self.counts),'progress':self.progress(),'last_patch':last_patch,'time_utc':dt.datetime.now(UTC).isoformat()}
        atomic_json(self.path/'checkpoint.json',data)
        return data
    def progress(self):
        remaining=max(0,self.available_total-self.available_done)
        files=sum(n for n,s in self.samples);seconds=sum(s for n,s in self.samples)
        rate=files/seconds if files and seconds>0 else None
        eta=remaining/rate if rate else (0. if remaining==0 else None)
        return {'planned_files':self.planned_total,'accounted_files':sum(self.counts.values()),
                'source_available_files':self.available_total,'source_unavailable_files':self.planned_total-self.available_total,
                'source_excluded_zero_files':self.excluded_total,
                'source_missing_files_planned':max(0,self.planned_total-self.available_total-self.excluded_total),
                'remaining_with_source':remaining,'generated_files_per_second':rate,'eta_seconds':eta,
                'eta_finish_utc':(dt.datetime.now(UTC)+dt.timedelta(seconds=eta)).isoformat() if eta is not None else None,
                'sample_patches':len(self.samples),'eta_excludes_missing_sources':True,'eta_excludes_excluded_zero_sources':True}
    def progress_text(self):
        p=self.progress();eta=p['eta_seconds']
        duration='warming_up' if eta is None else str(dt.timedelta(seconds=round(eta)))
        return f"accounted={p['accounted_files']:,}/{p['planned_files']:,} generated={self.counts['generated']:,} remaining_with_source={p['remaining_with_source']:,} ETA={duration} ETA_end_UTC={p['eta_finish_utc']}"
    def close(self):
        for f in self.files:f.close()

def schedule_dates(lon,lat,dates,prepared,args,signature,audit,pool):
    p=prepared
    budget=int(args.max_memory_gb*1024**3) if args.max_memory_gb>0 else int(available_memory()*.60)
    shared=sum(c[6].nbytes for c in p.chunks)+p.surface.nbytes+p.valid.nbytes
    shared+=p.surface.size*12+int(np.prod(p.native_shape))*10
    per_date=p.surface.size*4
    per_worker=p.surface.size*2+max(c[6].size for c in p.chunks)
    worker_count=min(args.workers,max(1,int((budget-shared-per_date)/max(1,per_worker))))
    if budget<shared+per_date+per_worker:raise MemoryError('Configured/available RAM cannot safely hold one patch/date/hour. Increase budget or use a smaller DEM.')
    date_count=min(args.dates_per_batch,max(1,int((budget-shared-worker_count*per_worker)/per_date)))
    emit(f'PATCH {patch_id(lon,lat)} full padding grid={p.surface.shape}, workers={worker_count}, dates_per_batch={date_count}')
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
                tags={'CPU_TERRAIN_SIGNATURE':signature,'ALGORITHM_VERSION':VERSION,'SOURCE_FINGERPRINT':p.input_fingerprint,
                      'PATCH_ID':patch_id(lon,lat),'LON0':str(lon),'LAT0':str(lat),'DATE_UTC':date.isoformat(),
                      'ELIGIBLE_UTC_BITMASK':str(sum(1<<h for h in s['hours'])),'MINIMUM_SOLAR_ELEVATION_DEG':str(args.min_solar_elevation_deg),
                      'EXECUTION_BACKEND':'CPU_NUMBA_NOGIL','BIT_SEMANTICS':'bit0=UTC00 .. bit23=UTC23; 1=sunlit; zero is valid; invalid cells use raster mask',
                      'FULL_PADDED_INPUT_SHAPE':json.dumps(list(p.surface.shape)),'OUTPUT_CENTRAL_PATCH_DEGREES':'0.5',
                      'INPUT_PATH':args._source_path,'INPUT_PADDING_DEGREES':json.dumps(p.metadata['padding_degrees']),
                      'PROJECTION_MODE':p.metadata['projection_mode'],'COMPUTE_WORKERS':str(worker_count),
                      'OUTPUT_SHAPE':json.dumps(list(data.shape)),'OUTPUT_TRANSFORM':json.dumps(list(p.out_transform)),
                      'OUTPUT_CRS_WKT':p.native_crs.to_wkt(),'TERRAIN_INPUT_POLICY':INPUT_POLICY,
                      'SOURCE_SELECTION_POLICY':SOURCE_SELECTION_POLICY,
                      'VERIFIED_ZERO_SOURCE':json.dumps(p.metadata['verified_zero_source']),
                      'SOURCE_VALIDITY':json.dumps({k:p.metadata[k] for k in ('source_nodata','source_mask_flags','original_entire_nodata_ratio','center_nodata_ratio','center_zero_ratio')}),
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
                    if s['error'] is None:s['packed']|=(sunlit.astype(np.uint32)<<np.uint32(hour))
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
    p.add_argument('--mode',choices=['missing','all'],default='missing',help='Missing filenames only, or all DEMs x configured dates. Both resume by default.')
    p.add_argument('--missing-list',default=str(Path(__file__).with_name('missing_Terrain_filenames.txt')),help='UTF-8 TXT or CSV with expected_filename/filename column.')
    p.add_argument('--dem-root',action='append',help='Repeatable recursive regular DEM roots.')
    p.add_argument('--polar-dem-root',action='append',help='Merged PolarDEM root containing DEM_INDEX.csv, REMOVED_ALL_ZERO_20261015.csv, Arctic and Antarctica; default Polar_DEM if present.')
    p.add_argument('--no-default-polar-root',action='store_true',help='Do not auto-add Polar_DEM.')
    p.add_argument('--out-root',default=os.path.join(os.environ.get('SHADE_MEDIA_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), 'GlobalShadow/Terrain_202610'))
    p.add_argument('--audit-root',help='Optional separate audit directory on fast local storage.')
    p.add_argument('--years',nargs='+',type=int,default=[2018],help='Full mode only. Missing mode takes year/month/day from each filename.')
    p.add_argument('--months',nargs='+',type=int,default=list(range(1,13)),help='Full mode only.')
    p.add_argument('--days',nargs='+',type=int,default=[15],help='Full mode only.')
    p.add_argument('--workers',type=int,default=min(24,os.cpu_count() or 1),help='Global compute-thread count, hard maximum 24; each kernel is single-threaded.')
    p.add_argument('--dates-per-batch',type=int,default=12,help='Share one padded DEM across multiple dates so hours can fill the thread pool.')
    p.add_argument('--max-memory-gb',type=float,default=0.,help='0 uses 60%% of available RAM to cap concurrent hours and in-memory dates.')
    p.add_argument('--resume',action=argparse.BooleanOptionalAction,default=True,help='Skip compatible completed TIFFs. --no-resume requests reruns but still needs --overwrite for existing paths.')
    p.add_argument('--overwrite',action='store_true',help='Explicitly recompute/replace existing files atomically; default never overwrites incompatible existing results.')
    p.add_argument('--verify-existing',choices=['quick','full'],default='quick',help='Quick: header/tags and two corner reads; full: read/check every TIFF block.')
    p.add_argument('--legacy-existing',choices=['preserve','strict'],default='preserve',help='Preserve validated original CPU products, or require new input policy. No silent replacement.')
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
    a=p.parse_args()
    if not 1<=a.workers<=24:p.error('--workers must be 1..24')
    if a.dates_per_batch<1 or a.chunk_pixels<1 or a.overlap_pixels<0 or a.projected_res_m<=0 or a.max_memory_gb<0:p.error('Invalid memory/grid/concurrency configuration.')
    if not 0<=a.min_solar_elevation_deg<90 or not 0<=a.sun_min_z<1:p.error('Invalid solar threshold.')
    if not 0<a.max_nodata_ratio<=1 or a.max_zero_ratio<0 or a.progress_seconds<=0:p.error('Invalid skip/progress settings.')
    if not all(math.isfinite(x) for x in (a.projected_res_m,a.max_memory_gb,a.progress_seconds,a.min_solar_elevation_deg,a.sun_min_z,a.high_lat_threshold)):p.error('Numeric settings must be finite.')
    if a.max_sim_pixels<1 or not 0<a.high_lat_threshold<=90:p.error('Invalid maximum grid size / high latitude threshold.')
    a.dem_root=a.dem_root or [os.path.join(os.environ.get('SHADE_MEDIA_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), '00030-RemoteImages-World_STRMDEM-2010-30')]
    a.polar_dem_root=a.polar_dem_root or ([] if a.no_default_polar_root or not Path(os.path.join(os.environ.get('SHADE_MEDIA_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), 'Polar_DEM')).is_dir() else [os.path.join(os.environ.get('SHADE_MEDIA_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), 'Polar_DEM')])
    for root in a.dem_root+a.polar_dem_root:
        if not Path(root).is_dir():p.error('DEM root unavailable: '+root)
    if a.patch_id:
        try:lon,lat=map(float,a.patch_id.split('_'));validated_coordinate(lon,lat);a.patch_id=patch_id(lon,lat)
        except Exception:p.error('Invalid --patch-id.')
    return a

def main():
    args=arguments();roots=[Path(r) for r in args.dem_root];out=Path(args.out_root)
    polar_roots=[Path(r) for r in args.polar_dem_root]
    audit_root=Path(args.audit_root) if args.audit_root else out/'_cpu_audit'
    config=configuration(args);signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    old_signature=hashlib.sha256(json.dumps(legacy_configuration(args),sort_keys=True).encode()).hexdigest() if args.legacy_existing=='preserve' else None
    with run_lock(out/'_cpu_state'):
        audit=Audit(audit_root,args,signature);fatal=None;interrupted=False
        try:
            emit(f'CPU ONLY mode={args.mode}, workers<={args.workers}, threshold={args.min_solar_elevation_deg}deg, resume={args.resume}, out={out}')
            emit(f'HOTFIX {HOTFIX_RELEASE}: algorithm={VERSION}; NoData->0 receivers; legacy_existing={args.legacy_existing}; sources={SOURCE_SELECTION_POLICY}')
            sources,source_duplicates,index_counts,excluded_zero_records=scan_dem_sources(roots,polar_roots,args.high_lat_threshold)
            emit(f'INDEX {index_counts}, selected={len(sources):,}, duplicates={source_duplicates:,}, polar_roots={[str(p) for p in polar_roots]}')
            if not sources and not excluded_zero_records:raise ValueError('No DEM filenames indexed in the configured recursive roots.')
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
            excluded=sum(len(v) for key,v in items if key in excluded_zero_records)
            audit.planned_total=tasks;audit.available_total=available;audit.excluded_total=excluded
            if tasks==0:raise ValueError('No selected tasks; check mode, list, input tree and filters.')
            with (audit.path/'source_availability.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f);w.writerow(['patch_id','requested_files','source_found','input_path','source_excluded_zero','exclusion_manifest'])
                w.writerows((patch_id(*key),len(dates),key in sources,str(sources.get(key,'')),key in excluded_zero_records,excluded_zero_records.get(key,{}).get('manifest_path','')) for key,dates in items)
            atomic_json(audit.path/'plan_summary.json',{'mode':args.mode,'unfiltered_task_count':total,'selected_task_count':tasks,'selected_patch_count':len(items),'source_available_files':available,'source_excluded_zero_files':excluded,'source_missing_files':tasks-available-excluded,'source_index':index_counts,'duplicate_sources_ignored':source_duplicates,'duplicate_rows_or_sources_ignored':duplicates,'configuration':config,'signature':signature,'hotfix_release':HOTFIX_RELEASE})
            emit(f'PLAN patches={len(items):,}, patch-dates={tasks:,}, with_source={available:,}, source_excluded_zero={excluded:,}, source_missing={tasks-available-excluded:,}, duplicates_ignored={duplicates:,}')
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
                    # Keep numerical/tag compatibility with v2/v3. This release
                    # never reconstructs removed all-zero files or their surfaces.
                    args._verified_zero_source=None
                    exclusion=excluded_zero_records.get((lon,lat))
                    fp=None
                    if source is not None:
                        fp=source_fingerprint(source,args._verified_zero_source)
                    pending_dates={}
                    for date,name in sorted(dates.items()):
                        dest=target_path(out,lon,lat,date,name)
                        if exclusion is not None:
                            audit.row(lon,lat,date,name,None,dest,'source_excluded_zero',error='Explicit all-zero DEM removal recorded in '+exclusion['manifest_path']+'; no input fallback or output generated.')
                            continue
                        ok,reason=compatible_existing(dest,signature,fp,lon,lat,date,args.verify_existing,old_signature) if args.resume and not args.overwrite else (False,'forced_recompute')
                        if ok:
                            audit.row(lon,lat,date,name,source,dest,'legacy_kept' if reason=='legacy_kept' else 'already_complete',error='Existing original-CPU product preserved; new NoData policy was not applied retroactively.' if reason=='legacy_kept' else '')
                            continue
                        if dest.exists() and not args.overwrite:
                            audit.row(lon,lat,date,name,source,dest,'existing_conflict',error=reason+'; inspect first, then explicitly use --overwrite if replacement is intended');continue
                        if source is None:
                            audit.row(lon,lat,date,name,None,dest,'source_missing',error='DEM not found in configured roots; no placeholder output produced');continue
                        pending_dates[date]=name
                    if not pending_dates:
                        if index%100==0:emit(f'SCAN {index:,}/{len(items):,} {audit.progress_text()} counts={dict(audit.counts)}');audit.checkpoint(patch_id(lon,lat))
                        continue
                    prepared=None;read_start=time.perf_counter();args._source_path=str(source)
                    try:
                        prepared=prepare_dem(source,lon,lat,args)
                        prepared_seconds=time.perf_counter()-read_start
                        workers=schedule_dates(lon,lat,pending_dates,prepared,args,signature,audit,pool)
                        audit.patches.writerow({'patch_id':patch_id(lon,lat),'input_path':str(source),'status':'processed','input_read_prepare_seconds':prepared_seconds,
                                                'workers_used':workers,'dates':len(pending_dates),'metadata_json':json.dumps(prepared.metadata),'error':''})
                    except Exception as e:
                        if prepared is not None:pool.shutdown(wait=True,cancel_futures=True);raise
                        err=f'{type(e).__name__}: {e}'
                        status='all_nodata' if isinstance(e,AllNoDataError) else 'input_invalid'
                        audit.patches.writerow({'patch_id':patch_id(lon,lat),'input_path':str(source),'status':status,'input_read_prepare_seconds':time.perf_counter()-read_start,'error':err})
                        for date,name in pending_dates.items():audit.row(lon,lat,date,name,source,target_path(out,lon,lat,date,name),status,error=err)
                        emit(f'{"ALL_NODATA SKIP" if status=="all_nodata" else "INPUT ERROR"} {patch_id(lon,lat)} {err}')
                        if args.stop_on_error:raise
                    finally:prepared=None
                    new_files=audit.counts['generated']-generated_before
                    if new_files:audit.samples.append((new_files,time.perf_counter()-patch_started))
                    audit.checkpoint(patch_id(lon,lat))
                    emit(f'PATCH DONE {index:,}/{len(items):,} {audit.progress_text()} counts={dict(audit.counts)}')
            unresolved=sum(audit.counts[k] for k in ['source_missing','input_invalid','all_nodata','existing_conflict','failed'])
            summary=audit.checkpoint(final_status='complete' if not unresolved else 'complete_with_unresolved')
            summary.update({'planned_tasks':tasks,'planned_patches':len(items),'unresolved_tasks':unresolved,'jit_warmup_seconds':jit_seconds,
                            'hotfix_release':HOTFIX_RELEASE,'source_selection_policy':SOURCE_SELECTION_POLICY,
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

