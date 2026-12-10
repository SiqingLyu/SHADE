"""Runs on a real CUDA device; refuses to substitute CPU for CUDA."""
import argparse
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import terrain_cpu_reference as ref
from resident_engine import Engine,settings,sun_jobs
from cuda_driver import Compiler

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--out',default='cuda_selftest');parser.add_argument('--nvrtc-lib');a=parser.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);args=settings()
    engine=Engine(a.device,out/'cache',a.nvrtc_lib);rows=[]
    try:
        rng=np.random.default_rng(20261016)
        cases=[('flat',np.zeros((37,43),np.float32)),('rough',rng.integers(0,500,(37,43)).astype(np.float32)),
               ('fractional',rng.uniform(0,50,(37,43)).astype(np.float32)),('pit',np.pad(np.zeros((35,41),np.float32),1,constant_values=300))]
        dates=[dt.date(2018,m,15) for m in (1,3,6,9,12)]
        for name,arr in cases:
            for chunk_size in (8000,16):
                chunks=[];height,width=arr.shape
                for r in range(0,height,chunk_size):
                    for c in range(0,width,chunk_size):
                        r1=min(height,r+chunk_size);c1=min(width,c+chunk_size);ir=max(0,r-8);ic=max(0,c-8)
                        local=arr[ir:min(height,r1+8),ic:min(width,c1+8)].copy();local-=local.min()
                        chunks.append((r,r1,c,c1,r-ir,c-ic,local,np.float32(local.max())))
                for lat in (-70.,40.,80.):
                    p=SimpleNamespace(surface=arr,valid=np.ones(arr.shape,bool),chunks=chunks,dx=21.5,dy=30.,crop=(2,35,3,40),metadata=dict(projection_mode='native_projected',flat=bool(np.ptp(arr)<1e-4)))
                    expected={}
                    jobs,masks=sun_jobs(115.,lat,dates,args)
                    for date in dates:expected[date]=np.zeros(arr.shape,np.uint32)
                    for idx,hour,v in jobs:
                        sunlit,_=ref.hourly_sunlit(p,v);expected[dates[idx]]|=sunlit.astype(np.uint32)<<np.uint32(hour)
                    actual={}
                    def collect(array,batch,masks):actual.update(zip(batch,array.copy()))
                    stats=engine.process(p,115.,lat,dates,'synthetic',out,args,batch_dates=2,callback=collect)
                    mismatch=sum(int(np.count_nonzero(actual[d]!=expected[d][2:35,3:40])) for d in dates)
                    rows.append(dict(case=name,chunk_size=chunk_size,lat=lat,dates=len(dates),mismatched_pixels=mismatch,**stats))
                    if mismatch:raise AssertionError(rows[-1])
                    print(f'PASS {name} chunks={len(chunks)} lat={lat}',flush=True)
        code,compile_info=engine.session.compiler.compile(Path(__file__).with_name('shade_resident.cu').read_text(),37,out/'cache')
        result=dict(status='PASS',device=engine.session.info,nvrtc=engine.session.compile_info,sm37_compile_only=compile_info,
                    cases=len(rows),products_checked=sum(r['dates'] for r in rows),rows=rows)
        ref.atomic_json(out/'selftest.json',result)
    finally:engine.close()

if __name__=='__main__':main()
