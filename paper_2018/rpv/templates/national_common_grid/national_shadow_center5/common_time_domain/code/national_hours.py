"""Reintegrate five CF archives and bound the allocation of shadow to its two sources on the common gate."""
import sys, os, hashlib, json, time
from pathlib import Path
from datetime import date,datetime,timedelta
from collections import defaultdict
import numpy as np
import pandas as pd
import rasterio
from physical import OUT,PRE
sys.path.insert(0,str(PRE/'code'))
from integrate import met_field, SOURCE
from job import AREA,DATES,sha,save
from eligibility import weights,masks,sums

def run():
    start=time.time()
    with np.load(SOURCE/'national_analysis_index.npz') as z:r,c=z['row'],z['col']
    with rasterio.open(AREA/'Annual/2018_roof_area_total.tif') as ds:
        profile=ds.profile;roof=ds.read(1)[r,c].astype(float)
    signatures=json.loads((PRE/'qa/verified_transfer.json').read_text('utf8'))
    periods=defaultdict(lambda:defaultdict(dict))
    inputs=pd.read_csv(PRE/'qa/weather_inputs.csv')
    scenarios=pd.read_csv(SOURCE/'class_and_scenario_sources.csv').set_index('scenario').drop('submitted')
    for x in inputs.itertuples():
        if x.kind=='fixed':continue
        p=Path(x.path);stat=p.stat()
        assert (stat.st_size,stat.st_mtime_ns)==(x.bytes,x.mtime_ns),p
        utc=datetime.strptime(p.stem[:10],'%Y%m%d%H');t=utc+timedelta(hours=8)
        slot=periods[t.month,(5,15,25)[min((t.day-1)//10,2)]][utc.hour]
        slot.setdefault(x.kind,[]).append(p)
    assert set(periods)==set(DATES)
    weights_data=weights(roof)
    hashes=[sha(Path(__file__)),sha(PRE/'qa/weather_inputs.csv'),sha(PRE/'qa/verified_transfer.json')]
    for i,(m,d) in enumerate(DATES):
        name=f'{m:02}_{d:02}';dst=OUT/'periods'/name;dst.mkdir(exist_ok=True)
        output=dst/'gate.npz';receipt=dst/'acceptance.json'
        contract=[*hashes,sha(AREA/str(m)/str(d)/'day.json')]
        if receipt.exists() and output.exists():
            meta=json.loads(receipt.read_text())
            if meta['contract']==contract and meta['sha256']==sha(output):continue
        bmask,tmask=masks(weights_data,date(2018,m,d))
        acc={k:np.zeros(len(r)) for k in [*scenarios.index,'building_loss_low','building_loss_high','geometric_overlap','joint_loss']}
        audits=[];uncertain=[]
        for h,files in sorted(periods[m,d].items()):
            save(OUT/'qa/national_progress.json',dict(pid=os.getpid(),period=i+1,periods=36,utc_hour=h,elapsed_seconds=round(time.time()-start),stage='integrating'))
            folder=AREA/str(m)/str(d)
            def read(kind,bands):
                p=folder/f'{h:02}_{kind}.tif';st=p.stat()
                assert signatures[str(p)][:2]==[st.st_size,st.st_mtime_ns],p
                with rasterio.open(p) as ds:
                    assert ds.transform==profile['transform'] and ds.crs==profile['crs']
                    return [ds.read(band)[r,c].astype(float) for band in bands]
            bj,tj,ov,gate=read('mechanism_area_4band',[1,2,3,4]);joint,=read('valid_area',[1])
            bit=1<<((h+8)%24)
            bg=sums(weights_data,bmask,bit,len(r)).astype(float)
            tg=sums(weights_data,tmask,bit,len(r)).astype(float)
            np.testing.assert_allclose(sums(weights_data,bmask&tmask,bit,len(r)),gate,rtol=2e-7,atol=.12)
            # Inside the common support B_sun + T_sun = gate + joint - overlap.
            # Outside it each component can be lit only on that source's own eligible-only roof.
            stotal=gate+joint-ov
            low=np.maximum.reduce([joint,bj-np.maximum(bg-gate,0),stotal-tj])
            high=np.minimum.reduce([gate-ov,bj,stotal-np.maximum(joint,tj-np.maximum(tg-gate,0))])
            assert (low-high).max()<.4
            high=np.minimum(gate,np.maximum(low,high));low=np.clip(low,0,high)
            flux=met_field(files['GHI'],h,False,profile,r,c)
            acc['building_loss_low']+=(gate-high)*flux
            acc['building_loss_high']+=(gate-low)*flux
            acc['geometric_overlap']+=ov*flux;acc['joint_loss']+=(gate-joint)*flux
            uncertain_idx=np.flatnonzero((high-low>.4)&(flux>0))
            if len(uncertain_idx):
                uncertain.append(pd.DataFrame(dict(utc=h,row=r[uncertain_idx],col=c[uncertain_idx],width_m2=(high-low)[uncertain_idx],GHI_kWh_m2=flux[uncertain_idx])))
            fraction=np.clip(gate/roof,0,1)
            for key in scenarios.index:
                assert len(files[key])==len(files['GHI'])
                cf=met_field(files[key],h,True,profile,r,c)
                acc[key]+=fraction*cf
                audits.append(dict(utc=h,scenario=key,hours=len(files[key]),all_CF_m2h=cf@roof,qualified_CF_m2h=cf@np.minimum(gate,roof)))
        pd.DataFrame(audits).to_csv(dst/'CF_hours.csv',index=False)
        df=pd.concat(uncertain,ignore_index=True) if uncertain else pd.DataFrame(columns=['utc','row','col','width_m2','GHI_kWh_m2'])
        df.to_csv(dst/'mixed_support.csv',index=False)
        temp=output.with_suffix('.part.npz');np.savez(temp,**acc);os.replace(temp,output)
        save(receipt,dict(contract=contract,sha256=sha(output),ambiguous_grid_hours=len(df)))
        print(name,len(df),'mixed grid-hours',round(time.time()-start,1),'s',flush=True)
    save(OUT/'qa/national_progress.json',dict(stage='36_periods_complete',pid=os.getpid(),elapsed_seconds=round(time.time()-start)))
if __name__=='__main__':
    try:
        with rasterio.Env(GDAL_CACHEMAX=150000000):run()
    except BaseException as exc:
        save(OUT/'qa/national_failure.json',dict(error=repr(exc),pid=os.getpid()))
        raise

