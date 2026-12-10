"""Native nearest sampling at frozen original roof centres; aggregate UTC sunlit area.

The two temporal schemes derive from this SAME daily production. Never compare a
new daily product against an old algorithm, and never replace actual radiation.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','GDAL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
from pathlib import Path
import datetime as dt
import hashlib,json,time,traceback
import concurrent.futures as futures
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
from rasterio.enums import MaskFlags,Resampling
from rasterio.vrt import WarpedVRT
from numba import njit
from settings import *
from bitmap_io import read_json,atomic_json

@njit(cache=True)
def reduce_sunlit(words,weights,group,ngroups,eligible):
    out=np.zeros((24,ngroups),np.float64)
    # Hour-major output gives contiguous group arrays, and omits night entirely.
    for h in range(24):
        if ((eligible>>h)&1)==0:continue
        mask=np.uint32(1<<h)
        for p in range(len(words)):
            if words[p]&mask:out[h,group[p]]+=weights[p]
    return out

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def point_mapping(ds,task,g):
    tr=Affine(*task['transform'][:6]);rr=g['index']//task['shape'][1];cc=g['index']%task['shape'][1]
    x=tr.c+(cc+.5)*tr.a;y=tr.f+(rr+.5)*tr.e
    # Same CRS, rectilinear grids: nearest selects the cell containing the centre.
    if ds.crs!=rasterio.crs.CRS.from_epsg(4326) or ds.transform.b or ds.transform.d:
        raise ValueError('Unexpected input CRS/rotation')
    sr=np.floor((y-ds.transform.f)/ds.transform.e).astype(np.int64)
    sc=np.floor((x-ds.transform.c)/ds.transform.a).astype(np.int64)
    if np.any((sr<0)|(sc<0)|(sr>=ds.height)|(sc>=ds.width)):
        raise ValueError('Original roof centres extend beyond product coverage')
    r0,r1=int(sr.min()),int(sr.max())+1;c0,c1=int(sc.min()),int(sc.max())+1
    win=Window(c0,r0,c1-c0,r1-r0);idx=(sr-r0)*(c1-c0)+(sc-c0)
    return win,idx,dict(shape=list(ds.shape),transform=list(ds.transform),
        grid_exact=ds.shape==tuple(task['shape']) and list(ds.transform)==task['transform'],
        building_index_changes=int(np.count_nonzero(sr*ds.width+sc!=g['index'])) if ds.shape==tuple(task['shape']) else None)

def product_path(sid,kind,day):
    return INPUT/'products'/sid/kind/'daily'/str(day.year)/day.strftime('%m')/(day.strftime('%Y%m%d')+'_sunlitbit_utc24.tif')

def read_points(path,day,sid,kind,mapping,meta,signature):
    win,idx,_=mapping
    with rasterio.open(path) as ds:
        tags=ds.tags()
        if ds.shape!=tuple(meta['shape']) or list(ds.transform)!=meta['transform']:raise ValueError('Product grid changed: '+str(path))
        if tags.get('DATE_UTC')!=day.isoformat() or tags.get('SITE_ID')!=sid or tags.get('PRODUCT')!=kind:
            raise ValueError('Product date/site/kind mismatch: '+str(path))
        if tags.get('EXPERIMENT_SIGNATURE')!=signature or float(tags.get('MIN_SOLAR_ELEVATION_DEG','nan'))!=5.0:
            raise ValueError('Product signature/solar threshold mismatch: '+str(path))
        if ds.count!=1 or ds.dtypes[0]!='uint32' or ds.nodata is not None:raise ValueError('Packed-word format mismatch')
        words=ds.read(1,window=win).ravel()[idx]
        if MaskFlags.all_valid not in ds.mask_flag_enums[0]:
            valid=ds.read_masks(1,window=win).ravel()[idx]>0
            if not valid.all():raise ValueError(f'{sid} {kind} {day}: {np.count_nonzero(~valid)} original roof receivers invalid')
        eligible=int(tags['ELIGIBLE_UTC_BITMASK'])
        if not 0<=eligible<=LOW24 or np.any(words & np.uint32(0xffffffff ^ eligible)):
            raise ValueError('Invalid/ineligible packed bits: '+str(path))
    return words,eligible

def parity_check(path,task,g,mapping,words):
    # Verify explicit native nearest lookup against GDAL on frozen-grid windows.
    tr=Affine(*task['transform'][:6]);positions=np.unique(np.linspace(0,len(g['index'])-1,min(12,len(g['index']))).astype(int))
    with rasterio.open(path) as ds:
        with WarpedVRT(ds,crs='EPSG:4326',transform=tr,width=task['shape'][1],height=task['shape'][0],
                       resampling=Resampling.nearest,dtype='uint32') as vrt:
            for p in positions:
                i=int(g['index'][p]);r,c=divmod(i,task['shape'][1])
                actual=vrt.read(1,window=Window(c,r,1,1))[0,0]
                if actual!=words[p]:raise AssertionError('Native roof-centre sampling differs from GDAL nearest')
    return len(positions)

def aggregate_patch(task,limit=None):
    sid=task['site'];out=ROOT/'patches'/sid;out.mkdir(parents=True,exist_ok=True)
    marker=out/('COMPLETE.json' if limit is None else 'SMOKE.json')
    g=dict(np.load(task['geometry']));ng=len(g['group_codes'])
    manifests={kind:read_json(INPUT/'manifests'/(sid+'_'+kind+'.json')) for kind in ['building','terrain']}
    signature={kind:manifests[kind]['signature'] for kind in manifests}
    fingerprint=dict(geometry_sha256=sha(task['geometry']),manifest_sha256={kind:sha(INPUT/'manifests'/(sid+'_'+kind+'.json')) for kind in manifests},
        code_sha256=sha(__file__),grid=task['transform'],shape=task['shape'])
    if marker.exists() and read_json(marker).get('fingerprint')==fingerprint:return read_json(marker)
    start=time.monotonic();ndays=366 if limit is None else limit
    tmp=out/('utc_sunlit_area.partial.npy' if limit is None else 'smoke_utc_area.npy')
    a=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float64,shape=(ndays,24,ng))
    area=np.bincount(g['group'],weights=g['area'],minlength=ng)
    plans={};parity=0;all_eligible=[]
    if not g['available'].all():raise ValueError('Geometry omitted original roofs')
    with rasterio.Env(GDAL_CACHEMAX=32*1024**2,GDAL_NUM_THREADS='1'):
        for k in ['building','terrain']:
            with rasterio.open(product_path(sid,k,dt.date(2017,12,31))) as ds:plans[k]=point_mapping(ds,task,g)
        for i in range(ndays):
            day=dt.date(2017,12,31)+dt.timedelta(days=i)
            b,eb=read_points(product_path(sid,'building',day),day,sid,'building',plans['building'],plans['building'][2],signature['building'])
            t,et=read_points(product_path(sid,'terrain',day),day,sid,'terrain',plans['terrain'],plans['terrain'][2],signature['terrain'])
            if i==0:
                parity+=parity_check(product_path(sid,'building',day),task,g,plans['building'],b)
                parity+=parity_check(product_path(sid,'terrain',day),task,g,plans['terrain'],t)
            joint=b&t
            reduced=reduce_sunlit(joint,g['area'],g['group'],ng,eb&et)
            if np.any(reduced<0) or np.any(reduced>area[None]+1e-5):raise AssertionError('Sunlit area outside original roof support')
            a[i]=reduced;all_eligible.append(eb&et)
            if i==0 or (i+1)%30==0:print('PATCH',sid,i+1,'/',ndays,'seconds',round(time.monotonic()-start,1),flush=True)
    a.flush();del a
    final=out/'utc_sunlit_area.npy'
    if limit is None:os.replace(tmp,final)
    result=dict(status='complete' if limit is None else 'smoke',site=sid,city=task['city'],days=ndays,
        groups=ng,roof_pixels=len(g['index']),roof_area_m2=float(g['area'].sum()),fingerprint=fingerprint,
        sampling={kind:plans[kind][2] for kind in plans},GDAL_nearest_point_checks=parity,
        valid_original_roof_support=True,eligible_UTC=all_eligible,seconds=time.monotonic()-start,
        array=str(final if limit is None else tmp))
    atomic_json(marker,result);return result

def main(workers=4,site=None,limit=None):
    tasks=read_json(FROZEN/'audit/patch_blueprints.json')
    if site:tasks=[t for t in tasks if t['site']==site]
    if workers==1:
        for task in tasks:aggregate_patch(task,limit)
        return
    results=[];errors=[]
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(aggregate_patch,t,limit):t for t in tasks}
        for future in futures.as_completed(pending):
            task=pending[future]
            try:results.append(future.result())
            except Exception:errors.append(dict(site=task['site'],error=traceback.format_exc()));print('PATCH_ERROR',errors[-1],flush=True)
            atomic_json(ROOT/'audit/aggregate_progress.json',dict(complete=len(results),failed=len(errors),expected=len(tasks),errors=errors))
            print('AGGREGATE_PROGRESS',len(results),'/',len(tasks),'failed',len(errors),flush=True)
    atomic_json(ROOT/'audit/AGGREGATE_COMPLETE.json',dict(status='complete' if not errors and len(results)==len(tasks) else 'incomplete',patches=len(results),errors=errors))
    if errors:raise RuntimeError('Some original roof data could not be processed; see audit')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--site');p.add_argument('--days',type=int)
    args=p.parse_args();main(args.workers,args.site,args.days)
