"""National 2018 representative-day building-only SHADE on frozen rooftop grids."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS","GDAL_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import datetime as dt
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.transform import Affine,array_bounds

from common import atomic_json,atomic_tif,digest,file_fingerprint,output_lock,read_json
from inputs import grid_spec,prepare,source_headers

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"vendor"))
from resident_engine import Engine,metadata,sun_jobs

BJ="116p0_39p8"
DATES=[dt.date(2018,m,d) for m in range(1,13) for d in (5,15,25)]
DEFAULT_FLOORS=Path(os.path.join(os.environ.get('SHADE_PROJECT_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), 'CBRA_masked_2018'))
LOW24=(1<<24)-1


def bjt_jobs(lon,lat,dates,args):
    """Reuse exact hourly UTC vectors. Pick UTC16..23 yesterday and UTC00..15 today."""
    jobs=[];masks=[]
    for i,date in enumerate(dates):
        pairs,_=sun_jobs(lon,lat,[date-dt.timedelta(days=1),date],args)
        mask=0
        for day,h,v in pairs:
            if (day==0 and h>=16) or (day==1 and h<16):
                hour=(h+8)%24
                jobs.append((i,hour,v));mask|=1<<hour
        masks.append(mask)
    return jobs,masks


class CupyEngine:
    """Launch the same signed CUDA shader with CuPy, with the eight-city shift metadata."""
    def __init__(self,device):
        import cupy as cp
        self.cp=cp
        cp.cuda.Device(device).use()
        self.kernel=cp.RawKernel((HERE/"vendor/shade_resident.cu").read_text(), "shade_pack",
                                 options=("--std=c++11","--fmad=false","--ftz=false"))

    def compute(self,p,lon,lat,dates,args,write):
        cp=self.cp
        surface=cp.asarray(p.surface)
        r0,r1,c0,c1=p.crop
        h,w=r1-r0,c1-c0
        peak=np.float32(p.surface.max())
        for date in dates:
            jobs,masks=bjt_jobs(lon,lat,[date],args)
            out=cp.zeros((h,w),dtype=cp.uint32)
            if jobs:
                blob,njob=metadata(p.surface,peak,p.dx,p.dy,jobs)
                records=cp.asarray(blob[:njob])
                shifts=cp.asarray(blob[njob:]) if len(blob)>njob else cp.zeros(1,cp.uint8)
                dims=[*p.surface.shape,r0,c0,h,w,0,0,0,0,h,w,0]
                self.kernel(((h*w+127)//128,len(jobs)),(128,),
                            (surface,records,shifts,out,*[np.int32(x) for x in dims]))
            write(date,cp.asnumpy(out),masks[0])

    def close(self):
        self.cp.cuda.get_current_stream().synchronize()


def coord(site):
    return tuple(float(v.replace("p",".")) for v in site.split("_"))


def key_at(lon,lat):
    return (f"{lon:.1f}_{lat:.1f}").replace(".","p")


def neighbours(lon,lat):
    return [key_at(lon+x,lat+y) for x in (-.5,0,.5) for y in (-.5,0,.5)]


def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def contract():
    names=["buildings.py","inputs.py","common.py","config.json","inventory.json","beijing_expected.json"]
    paths=[HERE/n for n in names]+sorted((HERE/"vendor").glob("*.py"))+[HERE/"vendor/shade_resident.cu"]
    return digest({p.relative_to(HERE).as_posix():checksum(p) for p in paths})


def verify_inputs(root,inv,keys):
    required={f"CBRA_NoS_{near}.tif" for site in keys for near in neighbours(*coord(site))}
    required&=inv["files"].keys()
    if not root.is_dir():raise ValueError(f"No floor directory: {root}. Extract the supplied floor inputs or pass --floors.")
    snapshot={}
    for name in sorted(required):
        for suffix in ("",".msk",".aux.xml",".msk.aux.xml"):
            f=root/(name+suffix)
            expected=inv["files"].get(f.name)
            if expected is None and not f.exists():continue
            before=(f.stat().st_size,f.stat().st_mtime_ns) if f.is_file() else None
            if not expected or before is None or checksum(f)!=expected or before!=(f.stat().st_size,f.stat().st_mtime_ns):
                raise ValueError(f"Missing or different verified input: {f}. Check --floors or use supplied floor archive.")
            snapshot[f.name]=before
    return snapshot


def task_for(key,inv,root,cfg):
    lon,lat=coord(key)
    ref=inv["grids"][key]
    site=dict(id=key,longitude=lon+.25,latitude=lat+.25,building_reference_grid=ref,
              building_filename=f"CBRA_NoS_{key}.tif")
    candidates=[]
    for ident in neighbours(lon,lat):
        name=f"CBRA_NoS_{ident}.tif"
        if name in inv["files"]:
            x,y=coord(ident);candidates.append(dict(path=str(root/name),lon=x,lat=y))
    provisional=grid_spec(site,"building",[],cfg)
    headers=source_headers(sorted(candidates,key=lambda s:s["path"]),array_bounds(*provisional["shape"],Affine(*provisional["transform"][:6])),"building")
    grid=grid_spec(site,"building",headers,cfg)
    return dict(site=site,product="building",sources=headers,grid=grid,
                input_fingerprint=file_fingerprint([s["path"] for s in headers]))


def output(root,key,date):
    return root/"building_bjt24"/key/f"{date:%Y%m%d}.tif"


def inspect(path,date,sig,grid,mask,full=False):
    with rasterio.open(path) as ds:
        t=ds.tags()
        if (t.get("RUN_SIGNATURE")!=sig or t.get("DATE_BJT")!=date.isoformat()
            or int(t["ELIGIBLE_BJT_BITMASK"])!=mask or ds.shape!=tuple(grid["shape"])
            or ds.count!=1 or ds.dtypes[0]!="uint32" or ds.crs.to_epsg()!=4326
            or ds.nodata is not None or list(ds.transform)!=grid["transform"]):
            raise ValueError(f"Incompatible output {path}")
        if full:
            a=ds.read(1)
            if np.any(a & np.uint32(0xffffffff^mask)) or hashlib.sha256(a.view(np.uint8)).hexdigest()!=t["ARRAY_SHA256"]:
                raise ValueError(f"Output bit/checksum mismatch: {path}")
        return t["ARRAY_SHA256"]


def worker(keys,device,root,floors,backend,sig,nvrtc,batch,host_budget,snapshot):
    inv=read_json(HERE/"inventory.json");cfg=read_json(HERE/"config.json")
    args=SimpleNamespace(min_solar_elevation_deg=5.,sun_min_z=.01,bit_value="sunlit",
                         gpu_memory_fraction=.65,_host_budget_bytes=host_budget,prefetch=False,make_sun_jobs=bjt_jobs)
    engine=Engine(device,root/"cuda_cache",nvrtc) if backend=="cuda" else CupyEngine(device)
    start=time.monotonic();made=0;tile_count=0
    try:
        for key in keys:
            lon,lat=coord(key);grid=inv["grids"][key]
            _,masks=bjt_jobs(lon,lat,DATES,args);expected=dict(zip(DATES,masks))
            with output_lock(root/"tile_locks"/key):
                pending=[]
                for date in DATES:
                    path=output(root,key,date)
                    if path.exists():inspect(path,date,sig,grid,expected[date],full=True)
                    else:pending.append(date)
                if pending:
                    task=task_for(key,inv,floors,cfg)
                    for source in task["sources"]:
                        for suffix in ("",".msk",".aux.xml",".msk.aux.xml"):
                            f=Path(source["path"]+suffix)
                            state=(f.stat().st_size,f.stat().st_mtime_ns) if f.is_file() else None
                            if state!=snapshot.get(f.name):raise ValueError(f"Input changed after checksum verification: {f}")
                    p=prepare(task,cfg)
                    if p.surface.dtype!=np.uint8 or any(chunk[6].dtype!=np.uint8 for chunk in p.chunks):
                        raise TypeError("Building SHADE expects uint8 metre heights on both GPU backends")
                    def write(date,data,mask):
                        nonlocal made
                        if mask!=expected[date] or np.any(data & np.uint32(0xffffffff^mask)):
                            raise ValueError(f"Disallowed bits in {key} {date}")
                        atomic_tif(output(root,key,date),np.ascontiguousarray(data),Affine(*grid["transform"][:6]),
                                   dict(RUN_SIGNATURE=sig,DATE_BJT=date.isoformat(),SITE_ID=key,ELIGIBLE_BJT_BITMASK=mask,
                                        BIT_SEMANTICS="1=sunlit, bit0=BJT00; ineligible=0",MIN_SOLAR_ELEVATION_DEG=5,
                                        SOLAR_LON=lon+.25,SOLAR_LAT=lat+.25,BUFFER_DEG=.1,BACKEND=backend,
                                        HEIGHT_GPU_DTYPE="uint8",FLOOR_HEIGHT_M=3,HEIGHT_CAP_M=255))
                        made+=1
                    if backend=="cupy":
                        engine.compute(p,lon,lat,pending,args,write)
                    else:
                        def callback(array,dates,mask_list):
                            r0,r1,c0,c1=p.crop
                            for i,date in enumerate(dates):write(date,array[i,r0:r1,c0:c1],mask_list[i])
                        engine.process(p,lon,lat,pending,"building",str(root),args,batch_dates=batch,callback=callback)
                    atomic_json(root/"manifests"/(key+".json"),dict(qa=p.metadata,grid=task["grid"],signature=sig))
                    del p
                tile_count+=1
                state=dict(device=device,tiles=tile_count,total_tiles=len(keys),generated=made,elapsed_seconds=time.monotonic()-start)
                atomic_json(root/"audit"/f"device_{device}.json",state)
                print(f"GPU {device}: {tile_count}/{len(keys)} tiles, {made} files, {key}",flush=True)
        return state
    finally:engine.close()


def validate_beijing(root,sig,inv):
    reference=read_json(HERE/"beijing_expected.json")
    for date in DATES:
        ref=reference[date.isoformat()]
        path=output(root,BJ,date)
        if inspect(path,date,sig,inv["grids"][BJ],ref["eligible_bjt"],full=True)!=ref["array_sha256"]:
            raise ValueError(f"Beijing differs from eight-city reference on {date}.")
    atomic_json(root/"audit"/"beijing_pass.json",dict(dates=36,signature=sig,pixels_per_date=math.prod(inv["grids"][BJ]["shape"])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","pilot","national"])
    parser.add_argument("--floors",type=Path,default=DEFAULT_FLOORS)
    parser.add_argument("--out",type=Path,required=True,help="New output directory on the volume reserved for this run")
    parser.add_argument("--backend",choices=["cuda","cupy"],default="cuda")
    parser.add_argument("--devices",type=int,nargs="+")
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--nvrtc-lib")
    args=parser.parse_args();root=args.out.resolve();floors=args.floors.resolve()
    if floors==root or root in floors.parents or floors in root.parents:parser.error("Separate source and output trees required")
    devices=args.devices or ([0] if args.action=="pilot" else list(range(6)))
    if min(devices)<0 or len(set(devices))!=len(devices) or args.batch<1:parser.error("Invalid GPU list/batch")
    inv=read_json(HERE/"inventory.json");sig=contract()
    all_keys=sorted(k for k in inv["grids"] if f"CBRA_NoS_{k}.tif" in inv["files"])
    keys=[BJ] if args.action=="pilot" else all_keys
    snapshot=verify_inputs(floors,inv,keys)
    print(f"Verified {len(snapshot)} inputs, {len(keys)} target tiles; omitted centres: {sorted(set(inv['grids'])-set(all_keys))}",flush=True)
    if args.action=="check":return
    if root.exists() and any(root.iterdir()) and not (root/"contract.json").exists():
        raise ValueError("Choose a new, empty output directory")
    with output_lock(root):
        marker=root/"contract.json"
        if marker.exists() and (read_json(marker)["signature"]!=sig or read_json(marker)["backend"]!=args.backend):
            raise ValueError("Output belongs to a different package or GPU backend; choose a new output directory and run pilot.")
        atomic_json(marker,dict(signature=sig,backend=args.backend,grid_count=len(all_keys),centre_source_missing=sorted(set(inv["grids"])-set(all_keys))))
        if args.action=="national":validate_beijing(root,sig,inv)
        import psutil
        devices=devices[:len(keys)]
        host_budget=int(psutil.virtual_memory().available*.5/len(devices))
        with ProcessPoolExecutor(max_workers=len(devices),mp_context=mp.get_context("spawn")) as pool:
            tasks=[pool.submit(worker,keys[i::len(devices)],dev,root,floors,args.backend,sig,args.nvrtc_lib,args.batch,host_budget,snapshot)
                   for i,dev in enumerate(devices)]
            results=[t.result() for t in tasks]
        if args.action=="pilot":validate_beijing(root,sig,inv)
        atomic_json(root/"audit"/(args.action+"_complete.json"),dict(workers=results,signature=sig))
        print(f"{args.action} complete",flush=True)


if __name__=="__main__":
    main()
