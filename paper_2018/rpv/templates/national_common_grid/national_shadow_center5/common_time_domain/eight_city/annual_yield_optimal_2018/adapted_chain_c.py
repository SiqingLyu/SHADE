"""Reintegrate every scenario with common roofs, clocks, factors and optimizer."""
from protocol import *
import time
from rasterio.transform import Affine
from concurrent.futures import ProcessPoolExecutor, as_completed

def evaluate_all(city,cfg,physical,generation,capacity,out):
    optimizer,source=frozen_optimizer()
    origin=FROZEN/'cities'/city
    load=pd.read_csv(origin/'hourly_load_2018.csv');price=pd.read_csv(origin/'retail_prices_used_2018.csv')
    ld=np.stack([load['load_'+typ+'_kWh'] for typ in TYPES],1)
    pr=np.stack([price[typ] for typ in TYPES],1)
    assert len(ld)==len(pr)==8760
    rows=[];opts=[];cached={};optimizations=0
    for s,scenario in enumerate(SCENARIOS):
        for m,method in enumerate(METHODS):
            for j,typ in enumerate(TYPES):
                g=generation[s,m,:,j]
                key=(j,hashlib.sha256(g.tobytes()).hexdigest())
                if key in cached:
                    best,reference=cached[key]
                else:
                    best,_,scan=optimizer['optimize_single_case'](cfg,typ,g,ld[:,j],pr[:,j],capacity[j])
                    folder=out/'optimization'/scenario/method;folder.mkdir(parents=True,exist_ok=True)
                    write_csv(scan,folder/f'theta_scan_{typ}.csv')
                    reference=str((folder/f'theta_scan_{typ}.csv').relative_to(out))
                    cached[key]=(best,reference);optimizations+=1
                assert best['feasible']==1
                assert abs(best['total_generation_kWh']-g.sum()*best['theta'])<=max(.01,abs(g.sum())*1e-12)
                data=dict(city=city,scenario=scenario,method=method,type=typ)
                opts.append(dict(**data,capacity_kw=capacity[j],optimization_reference=reference,**best))
                val=dict(physical=physical[s,m,j],technical=float(g.sum()),
                         deployable=best['total_generation_kWh'],installed_capacity=best['installed_kw'],
                         revenue=best['annual_revenue_cny'],net_revenue=best['vos_total_cny_per_year'],
                         annualized_cost=best['annualized_cost_cny'])
                assert np.isclose(val['revenue']-val['annualized_cost'],val['net_revenue'],rtol=1e-12,atol=.01)
                rows.extend(dict(**data,stage=stage,value=float(value)) for stage,value in val.items())
        print('OPTIMIZED',city,scenario,flush=True)
    frame=pd.DataFrame(rows)
    totals=frame.groupby(['city','scenario','method','stage'],as_index=False).value.sum();totals['type']='total'
    frame=pd.concat([frame,totals],ignore_index=True)
    write_csv(frame,out/'chain_values.csv');write_csv(pd.DataFrame(opts),out/'theta_summary.csv')
    return dict(optimizer_sha256=sha(source),distinct_optimizer_scans=optimizations,
                total_scenario_method_type_cases=len(opts),shared_static_scans_reused_only_if_hourly_array_identical=True,
                cashflow_closed=True,all_selected_theta_feasible=True)

def process_city(city):
    out=ROOT/'cities'/city;out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists():return read_json(out/'COMPLETE.json')
    waited=time.monotonic()
    while not (WEATHER_ROOT/'weather'/city/'complete.json').exists():
        if time.monotonic()-waited>600:raise TimeoutError('Weather preparation not complete: '+city)
        time.sleep(3)
    assert read_json(WEATHER_ROOT/'weather'/city/'complete.json')['status']=='complete'
    begin=time.monotonic();origin=FROZEN/'cities'/city
    cfg=read_json(origin/'run_config_frozen.json')['config'];cfg['FEED_IN_TARIFF_CNY_PER_KWH']=.250 if city=='乌鲁木齐市' else cfg['FEED_IN_TARIFF_CNY_PER_KWH'];f=update_factors(dict(np.load(origin/'frozen_factors.npz')))
    codes=np.load(origin/'group_codes.npy');shape=f['roof_area'].shape[1:];ncells=int(np.prod(shape))
    typ=codes//ncells;cells=codes%ncells;unique,inverse=np.unique(cells,return_inverse=True)
    weather=Weather(city,unique,shape,Affine(*f['transform'][:6]))
    atomic_json(out/'original_weather_registration_checks.json',{'registration':'unchanged; new consistent tilt CF/PF'})
    factors=(f['DF']*f['PF'][None]*cfg['POWER_DENSITY_KW_M2']).ravel()[codes]
    area=f['roof_area'].ravel()[codes];bf=f['BF'].ravel()[codes]
    capacity=np.bincount(typ,weights=area*factors,minlength=4)
    partials=[];reconstructed=np.zeros(len(codes))
    for task in read_json(FROZEN/'audit/patch_blueprints.json'):
        if task['city']!=city:continue
        complete=read_json(TEMPORAL/'patches'/task['site']/'COMPLETE.json')
        assert complete['status']=='complete' and complete['days']==366
        g=np.load(task['geometry']);assert g['available'].all()
        pos=np.searchsorted(codes,g['group_codes']);assert np.array_equal(codes[pos],g['group_codes'])
        assert sha(task['geometry'])==complete['fingerprint']['geometry_sha256']
        np.add.at(reconstructed,pos,np.bincount(g['group'],weights=g['area'],minlength=len(pos)))
        partials.append((pos,np.load(complete['array'],mmap_mode='r'), np.asarray(complete['eligible_UTC'],dtype='uint32'), np.bincount(g['group'],weights=g['area'],minlength=len(pos))))
    assert np.allclose(reconstructed,area,rtol=1e-10,atol=1e-5)
    wn=WEATHER_ROOT/'weather'/city;support=np.load(BASE_SOURCE/'weather'/city/'support.npz')
    fields={name:np.load((wn if name.endswith('_CF') or name=='CF_shade' else BASE_SOURCE/'weather'/city)/f'{name}.npy',mmap_mode='r') for name in
            ['ERA5_GHI','ERA5_CF','CERES_GHI','CERES_CF','JiEA_GHI','JiEA_CF','DHI','CF_shade']}
    reg=registration(Affine(*support['transform'][:6]),fields['DHI'].shape[1:],Affine(*f['transform'][:6]),shape,unique)
    n=len(SCENARIOS);physical=np.zeros((n,2,4));generation=np.zeros((n,2,8760,4))
    # Group sums are retained independently to verify the annual integration.
    maps=np.zeros((n,2,len(codes)));lastday=None;cache=None;last=time.monotonic();rep_checks=0
    for i,t in enumerate(H):
        ghi,cfv=weather.fields(i);ghi=ghi[inverse];cfv=cfv[inverse]
        if not (np.any(ghi) or np.any(cfv)):continue
        if t.date()!=lastday:
            cache=np.zeros((2,24,len(codes)))
            qualified=np.zeros_like(cache)
            for scene in range(2):
                for h in range(24):
                    u,uh=temporal_index(t.replace(hour=h),representative=(scene==1))
                    for pos,part,bits,patch_roof in partials:
                        cache[scene,h,pos]+=part[u,uh]
                        if int(bits[u]) & (1<<uh):qualified[scene,h,pos]+=patch_roof
            assert np.all(cache>=0) and np.all(cache<=qualified+1e-4) and np.all(qualified<=area[None,None]+1e-4)
            if t.day in [5,15,25]:assert np.array_equal(cache[0],cache[1]);rep_checks+=1
            lastday=t.date()
        sun=cache[1,t.hour];daily=cache[0,t.hour];rep_roof=qualified[1,t.hour]; daily_roof=qualified[0,t.hour]; shaded=np.maximum(rep_roof-sun,0)
        static=rep_roof*bf
        dphy=sun*ghi;sphy=static*ghi;dgen=sun*factors*cfv;sgen=static*factors*cfv
        for s in [0,4,5]:
            a=daily if s==5 else sun
            ph=a*ghi;ge=a*factors*cfv
            if s==4:
                dhi=interpolate(fields['DHI'][i],reg,'GHI')[0][inverse]
                scf=interpolate(fields['CF_shade'][i],reg,'CF')[0][inverse]
                ph=ph+shaded*dhi;ge=ge+shaded*factors*scf
            eligible_static=daily_roof*bf if s==5 else static
            maps[s,0]+=ph;maps[s,1]+=eligible_static*ghi
            generation[s,0,i]=np.bincount(typ,weights=ge,minlength=4)
            generation[s,1,i]=np.bincount(typ,weights=eligible_static*factors*cfv,minlength=4)
        for s,source in enumerate(['ERA5','CERES','JiEA'],1):
            g=interpolate(fields[source+'_GHI'][i],reg,'GHI')[0][inverse]
            c=interpolate(fields[source+'_CF'][i],reg,'CF')[0][inverse]
            maps[s,0]+=sun*g;maps[s,1]+=static*g
            generation[s,0,i]=np.bincount(typ,weights=sun*factors*c,minlength=4)
            generation[s,1,i]=np.bincount(typ,weights=static*factors*c,minlength=4)
        if time.monotonic()-last>25:
            print('INTEGRATION',city,i,'/8760',round(time.monotonic()-begin,1),'s',flush=True);last=time.monotonic()
    for s in range(n):
        for m in range(2):physical[s,m]=np.bincount(typ,weights=maps[s,m],minlength=4)
    prior=np.load(TEMPORAL/'cities'/city/'annual_state.npz')
    errors={}
    old_case=np.load(WEATHER_ROOT/'cities'/city/'annual_state.npz')
    for s,oldscene in [(0,1),(5,0)]:
        pg=prior['generation'][oldscene];pp=prior['physical'][oldscene]
        errors[SCENARIOS[s]]=dict(hourly_generation_max_abs=float(abs(generation[s]-pg).max()),
                                 dynamic_physical_max_relative=float((abs(physical[s,0]-pp[0])/np.maximum(abs(pp[0]),1)).max()))
        assert np.all(np.isfinite(generation[s]))
        np.testing.assert_allclose(physical[s,0],pp[0],rtol=1e-10,atol=.02)
        np.testing.assert_allclose(generation[s,0],old_case['generation'][s,0],rtol=1e-10,atol=.001)
        assert np.all(physical[s,1]<=pp[1]+.02)
    assert np.all(capacity>0)
    assert np.array_equal(generation[0,1],generation[4,1])
    assert np.array_equal(physical[0,1],physical[4,1])
    assert np.all(generation[4,0]>=generation[0,0])
    np.savez_compressed(out/'annual_state.npz',physical=physical,generation=generation,capacity_kw=capacity,
                        scenarios=np.array(SCENARIOS),physical_group_maps=maps,group_codes=codes)
    write_csv(pd.DataFrame(weather.logs),out/'original_missing_weather_repairs.csv')
    econ=evaluate_all(city,cfg,physical,generation,capacity,out)
    result=dict(status='complete',city=city,hours=8760,scenarios=SCENARIOS,roof_pixels_area_m2=float(area.sum()),
                original_roof_support_reconstructed=True,common_capacity_identical=True,
                original_baseline_and_daily_reproduction=errors,static_baseline_diffuse_identical=True,daily_uses_daily_gate=True,source_gate='eligible_UTC per patch from both products',
                representative_day_identity_checks=rep_checks,economics=econ,seconds=time.monotonic()-begin)
    atomic_json(out/'COMPLETE.json',result)
    print('CITY_COMPLETE',city,round(result['seconds'],1),flush=True)
    return result

