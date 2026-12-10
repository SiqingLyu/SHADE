"""Calendar, signatures and safe GeoTIFF I/O shared by production and validation."""
from __future__ import annotations
import calendar
import contextlib
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import uuid
import numpy as np
import rasterio

ROOT=Path(__file__).resolve().parent
UTC=dt.timezone.utc
VERSION='TreeOmission-SHADE-paired-2018-native10m-v1'
LOW24=(1<<24)-1
POPCOUNT=np.array([i.bit_count() if hasattr(i,'bit_count') else bin(i).count('1') for i in range(256)],np.uint8)

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.part-'+uuid.uuid4().hex)
    try:
        with temp.open('w',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()

def calendar_dates(year,months=None,days=None):
    return [dt.date(year,m,d) for m in (months or range(1,13))
            for d in range(1,calendar.monthrange(year,m)[1]+1) if days is None or d in days]

def production_dates(cfg,months=None,days=None):
    dates=calendar_dates(cfg['year'],months,days)
    # BJT 2018 starts at UTC 2017-12-31T16. Preserve all eight boundary hours.
    if cfg.get('include_previous_utc_day') and months is None and days is None:
        dates.insert(0,dt.date(cfg['year'],1,1)-dt.timedelta(days=1))
    return dates

def representative_dates(dates,cfg):
    return sorted({dekad(d,cfg['representative_days'])['representative'] for d in dates if d.year==cfg['year']})

def dekad(date,representatives=(5,15,25)):
    index=min((date.day-1)//10,2)
    start=(1,11,21)[index];end=(10,20,calendar.monthrange(date.year,date.month)[1])[index]
    return dict(id=f'{date.year:04d}{date.month:02d}_D{index+1}',index=index+1,
                start=dt.date(date.year,date.month,start),end=dt.date(date.year,date.month,end),
                representative=dt.date(date.year,date.month,representatives[index]),days=end-start+1)

def bitcount(array):
    a=np.ascontiguousarray(array,dtype=np.uint32)
    return POPCOUNT[a.view(np.uint8).reshape(a.shape+(4,))].sum(axis=-1,dtype=np.uint8)

def product_path(root,site,product,date,kind='daily'):
    return Path(root)/product/site/f'{date.year:04d}'/f'{date:%m}'/f'{date:%Y%m%d}_sunlitbit_utc24.tif'

def code_signature():
    names=['common.py','inputs.py','production.py','run.py','sites.json','vendor/building_geometry.py',
           'vendor/resident_engine.py','vendor/building_cpu_reference.py','vendor/cuda_driver.py','vendor/shade_resident.cu','vendor/solar_utc.py']
    return digest({name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names})

def file_fingerprint(paths):
    records=[]
    for path in paths:
        for candidate in [Path(path),*[Path(str(path)+s) for s in ('.msk','.aux.xml','.msk.aux.xml')]]:
            if candidate.is_file():
                st=candidate.stat();records.append([str(candidate.resolve()),st.st_size,st.st_mtime_ns])
    return digest(records)

def validate_tif(path,signature=None,date=None,full=False):
    path=Path(path)
    if not path.exists():return False,'missing'
    try:
        with rasterio.open(path) as src:
            tags=src.tags()
            if signature and tags.get('EXPERIMENT_SIGNATURE')!=signature:return False,'signature_conflict'
            if date and tags.get('DATE_BJT')!=date.isoformat():return False,'date_conflict'
            if src.count!=1 or src.dtypes[0]!='uint32' or src.nodata is not None:return False,'format_conflict'
            if tags.get('ARRAY_SHAPE')!=json.dumps(list(src.shape)) or tags.get('GRID_TRANSFORM')!=json.dumps(list(src.transform)):
                return False,'grid_metadata_conflict'
            eligible=int(tags['ELIGIBLE_BJT_BITMASK'])
            if not 0<=eligible<=LOW24:return False,'invalid_eligibility'
            if tags.get('GRID_CRS')!=src.crs.to_wkt():return False,'crs_metadata_conflict'
            windows=[w for _,w in src.block_windows(1)] if full else [rasterio.windows.Window(0,0,min(32,src.width),min(32,src.height))]
            for window in windows:
                a=src.read(1,window=window)
                if np.any(a & np.uint32(LOW24 ^ eligible)) or np.any(a>>24):return False,'invalid_bits'
            if full:
                all_data=src.read(1)
                if hashlib.sha256(all_data.view(np.uint8)).hexdigest()!=tags.get('ARRAY_SHA256'):return False,'array_checksum_conflict'
                mask=src.read_masks(1)
                if hashlib.sha256(mask).hexdigest()!=tags.get('MASK_SHA256'):return False,'mask_checksum_conflict'
                if np.any(all_data[mask==0]):return False,'invalid_pixels_not_zero'
        return True,'ok'
    except Exception as e:return False,f'{type(e).__name__}: {e}'

def atomic_tif(path,array,transform,tags,valid=None,overwrite=False,compress='LZW',crs='EPSG:4326'):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and not overwrite:raise FileExistsError('Preserving existing file: '+str(path))
    temp=path.with_name(path.name+'.part-'+uuid.uuid4().hex+'.tif')
    a=np.ascontiguousarray(array)
    profile=dict(driver='GTiff',height=a.shape[-2],width=a.shape[-1],count=1,dtype=a.dtype,
                 crs=crs,transform=transform,compress=compress,tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER')
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(temp,'w',**profile) as dst:
                mask=np.full(a.shape,255,np.uint8) if valid is None else np.asarray(valid,np.uint8)*255
                dst.write(a,1);dst.update_tags(**{k:str(v) for k,v in tags.items()},
                    ARRAY_SHA256=hashlib.sha256(a.view(np.uint8)).hexdigest(),ARRAY_SHAPE=json.dumps(list(a.shape)),GRID_TRANSFORM=json.dumps(list(transform)),
                    GRID_CRS=rasterio.crs.CRS.from_user_input(crs).to_wkt(),MASK_SHA256=hashlib.sha256(mask).hexdigest())
                if valid is not None:dst.write_mask(np.asarray(valid,np.uint8)*255)
        with rasterio.open(temp) as src:
            if src.shape!=a.shape or src.transform!=transform:raise RuntimeError('Output geometry validation failed')
            for _,window in src.block_windows(1):
                r,c=window.toslices()
                if not np.array_equal(src.read(1,window=window),a[r,c]):raise RuntimeError('Output readback validation failed')
                if not np.array_equal(src.read_masks(1,window=window),mask[r,c]):raise RuntimeError('Output mask readback failed')
        with temp.open('r+b') as f:os.fsync(f.fileno())
        if path.exists() and not overwrite:raise FileExistsError('Output appeared while writing: '+str(path))
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()

@contextlib.contextmanager
def output_lock(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    handle=(root/'experiment.lock').open('a+b')
    try:
        if handle.seek(0,2)==0:handle.write(b' ');handle.flush()
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield handle
    finally:handle.close()
