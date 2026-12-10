"""Produce the common-support national rasters, comparison tables and decomposition bounds."""
from physical import OUT,PRE
from pathlib import Path
import sys,json,os,time,hashlib
import numpy as np
import pandas as pd
import rasterio
sys.path.insert(0,str(PRE/'code'))
from job import save,sha,DATES
import national_final as base
A=base.A
def run():
    schemes=pd.read_csv(base.SRC/'class_and_scenario_sources.csv').set_index('scenario').drop('submitted')
    n=2260409
    sums={k:np.zeros(n) for k in [*schemes.index,'building_loss_low','building_loss_high','geometric_overlap','joint_loss']}
    cf_moments=[];mixed=[]
    for m,d in DATES:
        f=OUT/'periods'/f'{m:02}_{d:02}'
        marker=f/'acceptance.json'
        while not marker.exists():
            if (OUT/'qa/national_failure.json').exists():raise RuntimeError((OUT/'qa/national_failure.json').read_text())
            time.sleep(15)
        assert sha(f/'gate.npz')==json.loads(marker.read_text())['sha256']
        with np.load(f/'gate.npz') as z:
            for k in sums:sums[k]+=z[k]
        cf_moments.append(pd.read_csv(f/'CF_hours.csv'))
        mixed.append(pd.read_csv(f/'mixed_support.csv').assign(month=m,day=d))
    cf=pd.concat(cf_moments).groupby('scenario')[['hours','all_CF_m2h','qualified_CF_m2h']].sum();cf['excluded_roof_weighted_CF_pct']=100*(1-cf.qualified_CF_m2h/cf.all_CF_m2h)
    cf.to_csv(OUT/'source_data/eligible_CF_hours.csv',encoding='utf-8-sig')
    pd.concat(mixed,ignore_index=True).to_csv(OUT/'qa/mixed_support_all.csv',index=False)
    with np.load(OUT/'qa/physical_c.npz') as z:theory=z['qualified']
    with np.load(PRE/'qa/final_cells.npz') as z:
        row,col,d,ov,urb,terrain_all_eligible=[z[k] for k in ('row','col','physical','overlap','gub','terrain_loss')]
    np.testing.assert_allclose(theory-d,sums['joint_loss'],rtol=2e-7,atol=.02)
    np.testing.assert_allclose(ov,sums['geometric_overlap'],rtol=2e-7,atol=.02)
    lower,upper=sums['building_loss_low'],sums['building_loss_high']
    centre=(lower+upper)/2
    # Use the direct integrated joint loss, retaining exact structural zeros.
    # The larger, terrain-eligible-only marginal is an observed upper bound:
    # restriction to mutual eligibility cannot add any terrain-shadow loss.
    total=sums['joint_loss']+ov
    initial_t=total-centre
    t=np.clip(initial_t,0,np.minimum(terrain_all_eligible,sums['joint_loss']))
    b=total-t
    radius=np.maximum(abs(b-lower),abs(b-upper))
    save(OUT/'qa/terrain_structural_zeros.json',dict(own_eligible_zero_cells=int((terrain_all_eligible==0).sum()),nonurban_spurious_positive_before_constraint=int(((terrain_all_eligible==0)&(initial_t>0)&~urb).sum()),nonurban_positive_after=int(((t>0)&~urb).sum()),total_constraint_correction_TWh=float(abs(t-initial_t).sum()/1e9),max_cell_correction_kWh=float(abs(t-initial_t).max())))
    assert t.min()>-.1 and b.min()>-.1
    e={'theory':theory,'joint_observed':d,'building_sunlit':theory-b,'terrain_shadow':t,'overlap_shadow':ov}
    records=[]
    for name,mask in [('National',np.ones(n,bool)),('GUB urban',urb),('GUB nonurban',~urb)]:
        epsilon=(theory-d)-(b+t-ov)
        records.append(dict(scope=name,building_loss_TWh=b[mask].sum()/1e9,terrain_loss_TWh=t[mask].sum()/1e9,overlap_TWh=ov[mask].sum()/1e9,joint_loss_TWh=(theory[mask]-d[mask]).sum()/1e9,allocation_max_abs_uncertainty_TWh=radius[mask].sum()/1e9,closure_epsilon_TWh=epsilon[mask].sum()/1e9,gate_source='common band; feasible-interval midpoint subject to observed terrain marginal; closure constructed, not independent'))
    pd.DataFrame(records).to_csv(OUT/'source_data/common_gate_closure.csv',index=False,encoding='utf-8-sig')
    with rasterio.open(PRE/'raster/theory.tif') as ds:profile=ds.profile
    def tif(key,v,unit):
        a=np.full((profile['height'],profile['width']),-9999,np.float32);a[row,col]=v
        with rasterio.open(OUT/'raster'/(key+'.tif'),'w',**profile) as ds:ds.write(a,1);ds.update_tags(units=unit,time_domain='building and terrain jointly eligible >5 degrees')
    for k,v in e.items():tif(k,v,'kWh')
    for k in schemes.index:
        p=OUT/'raster'/(k+'.tif')
        if not p.exists():os.link(PRE/'raster'/p.name,p)
        tif(k+'_CF_hours',sums[k],'h')
    # Reuse the verified national grouping and static formulas; substitute their gated inputs.
    src=(PRE/'code/national_final.py').read_text('utf8')
    src=src[:src.index("if __name__=='__main__'")]
    a=src.index("    e={k:np.zeros");end=src.index("    theory,d,building",a)
    src=src[:a]+"    e=gate_values\n"+src[end:]
    src=src.replace('s=baseline_theory*weighted','s=theory*weighted')
    src=src.replace('pf,cf=read(source.PF),read(source.annual_CF)','pf,cf=read(source.PF),gated_cf[key]')
    src=src.replace("prior[n] for n in ['eight_city", "np.nan for n in ['eight_city")
    ns={'__name__':'national_common','__file__':str(PRE/'code/national_final.py')}
    exec(compile(src,'national_common','exec'),ns)
    ns.update(OUT=OUT,ANNUAL=OUT/'raster',SC=OUT/'source_data',R=OUT/'raster',gate_values=e,gated_cf=sums)
    ns['main']()
    for label,p in [('20261127',PRE.parent/'final_definitions'),('run_am',PRE)]:
        current=pd.read_csv(OUT/'source_data/national.csv')
        prior=pd.read_csv(p/'source_data/national.csv')
        new=current.merge(prior,on=['stage','scope'],suffixes=('_c','_prior'),validate='one_to_one');assert len(new)==18
        for key in ('static_TWh','dynamic_TWh','DR_pct'):new[key+'_delta']=new[key+'_c']-new[key+'_prior']
        new.to_csv(OUT/'source_data'/('national_change_vs_'+label+'.csv'),index=False,encoding='utf-8-sig')
    # Bind the audited downstream modules to the new directory without modifying the archived modules.
    for k in ['OUT','ANNUAL','SC','R']:setattr(base,k,ns[k])
    import strata
    strata.main()
    with np.load(OUT/'qa/final_cells.npz') as z:
        dr=z['dr_physical'];rows=[]
        for g in pd.read_csv(OUT/'source_data/Fig3_eight_bins.csv').itertuples():
            mask=(dr>=g.lower)&((dr<=g.upper) if g.upper==40 else (dr<g.upper))&(dr!=0)
            delta=(100*radius[mask]/d[mask]).mean()
            vals=np.array([g.temporal_mean,g.terrain_mean,g.interaction_mean]);changes=np.array([delta,-delta,0.])
            shares=np.array([100*abs(vals+x*changes)/abs(vals+x*changes).sum() for x in [-1,0,1]])
            rows.append(dict(lower=g.lower,upper=g.upper,mean_component_error_bound_pp=delta,share_spread_max_pp=np.ptp(shares,axis=0).max()))
        pd.DataFrame(rows).to_csv(OUT/'qa/Fig3_allocation_bounds.csv',index=False)
    save(OUT/'qa/national_numbers_ready.json',dict(status='generated',domain_cells=n,scenarios=len(schemes),periods=36,mechanism_interval='see common_gate_closure.csv and Fig3_allocation_bounds.csv',city_columns='pending separate common-gate calculation'))
if __name__=='__main__':
    try:run()
    except Exception as exc:
        save(OUT/'qa/national_finish_failure.json',dict(error=repr(exc)));raise

