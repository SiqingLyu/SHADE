"""Versioned missing-file repair; preserve observed hours and original target shadows."""
from pathlib import Path
import sys,json,functools,hashlib
sys.dont_write_bytecode=True
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np,pandas as pd,rasterio
from rasterio.warp import Resampling
R=Path(__file__).resolve().parent;B=R.parent
sys.path.insert(0,str(B/'three_experiments_common_basis'))
import run_protocol as p
cards=json.loads((B/'eleven_city_chain_shared_capacity/eleven_city_input_sources.json').read_text(encoding='utf-8'))
H=p.HOURS;KEYS=(H-pd.Timedelta(hours=8)).strftime('%Y%m%d%H')
files={'CF':{x.name[:10]:x for x in Path('__ROOT_DRIVE_N__/2.Statistic/Capacity/CF_maps').glob('*_CF.tif')},
       'GHI':{x.name[:10]:x for x in Path('__ROOT_DRIVE_N__/1.SourceData/SunRadiaton/stage2_results_CBRAROI').glob('*.tif')}}

def solar_cos(t,lat,lon):
    # NOAA General Solar Position Calculations. Geographic grids, UTC+8.
    hour=t.hour+t.minute/60+t.second/3600
    g=2*np.pi/365*(t.dayofyear-1+(hour-12)/24)
    eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
    dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
    ha=np.deg2rad((hour*60+eq+4*lon-480)/4-180)
    la=np.deg2rad(lat)
    return np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(ha)

def donors(t,kind):
    result=[]
    for sign in [-1,1]:
        for days in range(1,32):
            tt=t+pd.Timedelta(days=sign*days)
            if tt.year!=2018:continue
            k=(tt-pd.Timedelta(hours=8)).strftime('%Y%m%d%H')
            if k in files[kind]:result.append((days,tt,k));break
    if not result:raise RuntimeError(f'No same-hour source within 31 days: {kind} {t}')
    ww=np.array([1/x[0] for x in result]);ww/=ww.sum()
    return [(x,float(w)) for x,w in zip(result,ww)]

all_summary=[]
for card in cards:
    c=card['city'];out=R/c;out.mkdir(exist_ok=True)
    if (out/'weather_repair_COMPLETE.json').exists():
        all_summary.append(p.readj(out/'weather_repair_COMPLETE.json'));continue
    src=Path(card.get('generation_source_unchanged',str(Path(card['final_result_dir'])/'annual_physical_technical.npz')));f=dict(np.load(src.parent/'spatial_factors.npz'))
    cfg=p.readj(Path(card['final_result_dir'])/'run_config.json')['config']
    m=p.D.prepare_master_grid(cfg)
    assert m.shape==tuple(f['roof_area'].shape[1:])
    z=dict(np.load(src));orig_gen=z['generation'].copy();fac=f['DF']*f['PF'][None]*.168
    roof=f['roof_area'];roofmask=roof.sum(0)>0
    lon=m.transform.c+(np.arange(m.shape[1])+.5)*m.transform.a
    lat=m.transform.f+(np.arange(m.shape[0])+.5)*m.transform.e
    if m.crs.to_epsg()!=4326:raise RuntimeError('Solar classification requires geographic grid')
    @functools.lru_cache(maxsize=64)
    def observed(kind,key):
        a,bad=p.aligned(files[kind][key],m,Resampling.bilinear if kind=='CF' else Resampling.nearest,scale=1 if kind=='CF' else .001)
        if kind=='CF':a=np.clip(a,0,1)
        return a,bad
    @functools.lru_cache(maxsize=3)
    def sunlit(mo,day):return np.load(src.parent/'sunlit_area'/f'{mo:02d}_{day:02d}.npz')['sunlit_area']
    rows=[];night=daycount=midday=0;spatialbad=0;filled_indices=[]
    for i,t in enumerate(H):
        missing=[k for k in files if KEYS[i] not in files[k]]
        if not missing:continue
        # Retain the existing source/shadow clock labels: no half-hour phase shift.
        # Classify solar elevation at that labelled hour, rather than inventing
        # sunlight at a later moment during an otherwise missing dawn sample.
        daymask=solar_cos(t,lat[:,None],lon[None,:])>0
        if not np.any(daymask&roofmask):
            night+=1
            assert np.max(np.abs(z['generation'][:,i]))<1e-6,'Nonzero source-missing night generation'
            rows.append(dict(city=c,time_local=str(t),utc_key=KEYS[i],status='night_zero',missing_sources=';'.join(missing),donors_json='[]'))
            continue
        daycount+=1;midday+=int(10<=t.hour<=14);filled_indices.append(i)
        fields={};field_bad={};log=[]
        for kind in ['CF','GHI']:
            if kind not in missing:fields[kind],field_bad[kind]=observed(kind,KEYS[i]);continue
            ds=donors(t,kind);num=np.zeros(m.shape);den=np.zeros(m.shape)
            for (distance,tt,key),weight in ds:
                a,bad=observed(kind,key);num+=weight*np.where(bad,0,a);den+=weight*(~bad)
                log.append(dict(kind=kind,time_local=str(tt),utc_key=key,distance_days=distance,weight=weight,path=str(files[kind][key])))
            bad=den<=0
            if np.any(bad&roofmask&daymask):
                raise RuntimeError(f'Donor spatial NoData on daylight roofs: {c} {t} {kind}')
            fields[kind]=np.divide(num,den,out=np.zeros_like(num),where=den>0)
            field_bad[kind]=bad
            fields[kind][~daymask]=0
        a=sunlit(t.month,p.D.dekad_rep_day(t.day))[t.hour]
        # Recover existing contribution if only one of the two sources is missing.
        old_cf=observed('CF',KEYS[i])[0] if 'CF' not in missing else np.zeros(m.shape)
        old_ghi=observed('GHI',KEYS[i])[0] if 'GHI' not in missing else np.zeros(m.shape)
        rr,cc=fields['GHI'],fields['CF']
        physical=np.stack([a*rr[None],roof*f['BF']*rr[None]])
        technical=np.stack([a*fac*cc[None],roof*f['BF']*fac*cc[None]])
        oldphysical=np.stack([a*old_ghi[None],roof*f['BF']*old_ghi[None]])
        oldtechnical=np.stack([a*fac*old_cf[None],roof*f['BF']*fac*old_cf[None]])
        assert np.allclose(z['generation'][:,i],oldtechnical.sum((2,3)),rtol=1e-7,atol=.001)
        z['physical']+=physical-oldphysical;z['technical']+=technical-oldtechnical
        z['generation'][:,i]=technical.sum((2,3))
        rows.append(dict(city=c,time_local=str(t),utc_key=KEYS[i],status='day_interpolated',missing_sources=';'.join(missing),donors_json=json.dumps(log,ensure_ascii=False),dynamic_added_kWh=float((technical-oldtechnical)[0].sum()),static_added_kWh=float((technical-oldtechnical)[1].sum()),daylight_roof_area_m2=float(roof[:,daymask].sum()),CF_spatial_bad_area_m2=float(roof[:,field_bad['CF']].sum()),GHI_spatial_bad_area_m2=float(roof[:,field_bad['GHI']].sum())))
    kept=np.ones(8760,bool);kept[filled_indices]=False
    assert np.array_equal(z['generation'][:,kept],orig_gen[:,kept]),'Observed hour changed'
    assert np.allclose(z['technical'].sum((2,3)),z['generation'].sum(1),rtol=1e-10)
    # Common no-shadow maximum capacity; shadow occurs only in energy.
    z['capacity_maps']=np.stack([roof*fac,roof*fac]);np.savez_compressed(out/'annual_physical_technical.npz',**z)
    pd.DataFrame(rows).to_csv(out/'hourly_gap_classification.csv',index=False,encoding='utf-8-sig')
    summary=dict(city=c,missing_file_hours=len(rows),night_zero_hours=night,day_filled_hours=daycount,day_filled_10to14_hours=midday,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),observed_hours_unchanged=True,target_date_shadows_retained=True,original_dynamic_tech_kWh=float(orig_gen[0].sum()),filled_dynamic_tech_kWh=float(z['generation'][0].sum()),original_static_tech_kWh=float(orig_gen[1].sum()),filled_static_tech_kWh=float(z['generation'][1].sum()),donor_method='nearest available previous and next date, same local clock hour, inverse day-distance weights, max31days, valid spatial donor normalization',night_rule='NOAA horizon at existing labelled hour, all roof cells below horizon; source/shadow time convention unchanged',solar_source='https://gml.noaa.gov/grad/solcalc/solareqns.PDF')
    p.writej(out/'weather_repair_COMPLETE.json',summary);all_summary.append(summary)
    pd.DataFrame(all_summary).to_csv(R/'eleven_city_weather_gapfill_summary.csv',index=False,encoding='utf-8-sig')
    print(c,night,daycount,midday,'technical addition %',100*(z['generation'][0].sum()/orig_gen[0].sum()-1),flush=True)
    observed.cache_clear();sunlit.cache_clear()
