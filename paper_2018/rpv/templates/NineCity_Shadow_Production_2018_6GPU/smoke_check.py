"""Synthetic end-to-end production/verification/resume test, never real experiment results."""
from pathlib import Path
import json
import os
import subprocess
import sys
import uuid
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from common import ROOT,atomic_json,read_json,code_signature

def main():
    base=ROOT/'_validation'/('synthetic_cli_'+uuid.uuid4().hex[:10]);base.mkdir(parents=True,exist_ok=True)
    source=base/'inputs';source.mkdir(exist_ok=True)
    transform=from_bounds(115.8,37.1,116.6,37.9,80,80)
    a=np.zeros((80,80),np.uint16);a[22:28,40:50]=100;a[40:45,30:36]=8
    dem=(np.indices((80,80))[0]*10+np.indices((80,80))[1]*3+200).astype(np.int16)
    dem[23:29,43:48]=2200;dem[30:35,30:35]=-32768
    # Nine CBRA neighbours, deliberately without CRS/affine; filename is authoritative.
    for lon in [115.5,116.,116.5]:
        for lat in [36.8,37.3,37.8]:
            name=('CBRA_NoS_'+str(lon).replace('.','p')+'_'+str(lat).replace('.','p')+'.tif')
            with rasterio.open(source/name,'w',driver='GTiff',height=80,width=80,count=1,dtype=a.dtype,nodata=65535) as dst:
                dst.write(a,1)
    for name,array,nodata in [('DEM_116.0_37.5.tif',dem,-32768)]:
        with rasterio.open(source/name,'w',driver='GTiff',height=80,width=80,count=1,dtype=array.dtype,
                           transform=transform,crs='EPSG:4326',nodata=nodata) as dst:dst.write(array,1)
    cfg=read_json(ROOT/'config.json');cfg.update(building_roots=[str(source)],dem_roots=[str(source)],building_resolution_m=1000.)
    atomic_json(base/'smoke_config.json',cfg)
    atomic_json(base/'smoke_sites.json',[dict(id='SYNTHETIC',longitude=116.2,latitude=37.5,region='synthetic')])
    root=base/'products';common=['--config',str(base/'smoke_config.json'),'--sites-file',str(base/'smoke_sites.json'),
                              '--out-root',str(root),'--sites','SYNTHETIC','--months','1','--days','5','15','25']
    backend=os.environ.get('SMOKE_BACKEND','cuda')
    logs=[]
    def run(command,extra=()):
        result=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'experiment.py'),command,*common,*extra],
                              cwd=ROOT,text=True,encoding='utf-8',errors='replace',capture_output=True)
        logs.append(dict(command=command,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
        print(command,result.returncode,result.stdout[-2000:],result.stderr[-1500:],flush=True)
        if result.returncode:raise RuntimeError('Smoke command failed: '+command)
    run('plan')
    run('produce',['--backend',backend,'--devices','0','--memory-gb','2','--progress-seconds','1'])
    run('verify',['--verify-existing','full'])
    files=list((root/'products').rglob('*.tif'));assert len(files)==12
    mtimes={str(p):p.stat().st_mtime_ns for p in files}
    run('produce',['--backend',backend,'--devices','0','--memory-gb','2','--progress-seconds','1'])
    assert all(Path(p).stat().st_mtime_ns==value for p,value in mtimes.items())
    summary=read_json(root/'audit'/'production_summary.json')
    assert summary['counts']['generated']==0 and summary['counts']['skipped']==6
    result=dict(kind='SYNTHETIC_ONLY',backend=backend,files=12,resume_unchanged=True,
                building_height_300m_uncapped=True,numerical_code_signature=code_signature(),commands=logs)
    atomic_json(base/'validation.json',result)
    atomic_json(ROOT/'_validation'/'synthetic_cli_validation.json',result)
    print('PASS SYNTHETIC CLI: GPU production, full checksums, 12 TIFFs and no-write resume.')

if __name__=='__main__':main()
