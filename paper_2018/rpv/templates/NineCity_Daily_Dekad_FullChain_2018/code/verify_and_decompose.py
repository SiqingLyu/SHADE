"""Independent cash-flow/constraint audit and ordered temporal-response identity."""
import argparse,json
import numpy as np
import pandas as pd
from settings import *
from bitmap_io import read_json,atomic_json

def top5(a):return np.sort(a)[-5:].mean()

def run(partial=False):
    cities=[c for c in CITIES if (ROOT/'cities'/c/'COMPLETE.json').exists()]
    if not partial and len(cities)!=9:raise ValueError('Require all nine verified cities')
    evidence=[];decomposition=[]
    for city in cities:
        p=ROOT/'cities'/city;origin=FROZEN/'cities'/city
        a=np.load(p/'annual_state.npz');gen=a['generation'];cap=a['capacity_kw']
        cfg=read_json(origin/'run_config_frozen.json')['config']
        load=pd.read_csv(origin/'hourly_load_2018.csv');price=pd.read_csv(origin/'retail_prices_used_2018.csv')
        th=pd.read_csv(p/'theta_summary.csv').set_index(['scene','method','type'])
        cf=pd.read_csv(p/'fixed_daily_theta_counterfactual.csv').set_index(['method','type'])
        rate=cfg['DISCOUNT_RATE'];n=cfg['LIFETIME_YEARS'];crf=rate/(1-(1+rate)**(-n))
        def check(g,theta,j,reported):
            typ=TYPES[j];l=load['load_'+typ+'_kWh'].to_numpy();pr=price[typ].to_numpy()
            pv=g*theta;s=np.minimum(pv,l);export=np.maximum(pv-l,0)
            revenue=np.dot(s,pr)+export.sum()*cfg['FEED_IN_TARIFF_CNY_PER_KWH']
            cost=theta*cap[j]*1000*cfg['INVESTMENT_COST_CNY_PER_W']*crf
            values=dict(total_generation_kWh=pv.sum(),annual_revenue_cny=revenue,annualized_cost_cny=cost,
                        vos_total_cny_per_year=revenue-cost,max_ramp_pre=top5(abs(np.diff(l))),
                        max_ramp_post=top5(abs(np.diff(l-pv))),peak_pre=top5(l),peak_feed=top5(export))
            for key,value in values.items():
                if not np.isclose(value,reported[key],rtol=2e-12,atol=.002):raise AssertionError((city,typ,key,value,reported[key]))
            ratio=s.sum()/pv.sum() if pv.sum()>0 else 1.
            ramp_limit=cfg['RAMP_MULTIPLIER_INDUSTRY_MEANLOAD']*l.mean() if typ=='industry' else cfg['RAMP_MULTIPLIER_UR_PB_RR']*values['max_ramp_pre']
            feasible=(ratio+1e-12>=cfg['SELF_CONSUMPTION_MIN'] and values['max_ramp_post']<=ramp_limit+1e-6
                      and values['peak_feed']<=cfg['FEEDIN_PEAK_MULTIPLIER']*values['peak_pre']+1e-6)
            return values,feasible
        for m,method in enumerate(['dynamic','static']):
            for j,typ in enumerate(TYPES):
                d=th.loc['daily',method,typ];k=th.loc['dekad',method,typ];f=cf.loc[method,typ]
                for si,scene in enumerate(SCENES):
                    selected=th.loc[scene,method,typ];values,ok=check(gen[si,m,:,j],selected.theta,j,selected)
                    if not ok:raise AssertionError('Selected deployment is infeasible')
                    # Static scan is intentionally reused because the two static series are identical.
                    scan_scene='daily' if method=='static' else scene
                    scan=pd.read_csv(p/'optimization'/scan_scene/method/('theta_scan_'+typ+'.csv'))
                    candidate=scan[scan.feasible==1]
                    if selected.vos_total_cny_per_year+0.01<candidate.vos_total_cny_per_year.max():raise AssertionError('Selected theta not scan maximum')
                    evidence.append(dict(city=city,scene=scene,method=method,type=typ,independent_cashflow_and_constraints=True,scan_maximum_checked=True))
                fixed,ok=check(gen[1,m,:,j],d.theta,j,f)
                if bool(f.feasible)!=ok:raise AssertionError('Counterfactual feasibility flag mismatch')
                for stage,key in [('deployable','total_generation_kWh'),('net_revenue','vos_total_cny_per_year')]:
                    v0=d[key];vf=f[key];v1=k[key]
                    shadow_effect=vf-v0;reopt_effect=v1-vf;total=v1-v0
                    if not np.isclose(total,shadow_effect+reopt_effect,atol=.002,rtol=1e-12):raise AssertionError('Ordered response does not close')
                    decomposition.append(dict(city=city,method=method,type=typ,stage=stage,daily=v0,dekad_fixed_daily_theta=vf,
                        dekad_reoptimized=v1,fixed_theta_effect=shadow_effect,reoptimization_effect=reopt_effect,
                        total_difference=total,fixed_daily_theta_feasible=ok,daily_theta=d.theta,dekad_theta=k.theta))
    prefix='INTERIM_' if len(cities)<9 else ''
    f=pd.DataFrame(decomposition)
    f.to_csv(ROOT/'results'/(prefix+'temporal_response_decomposition.csv'),index=False,encoding='utf-8-sig')
    totals=f.groupby(['city','method','stage'],as_index=False)[['daily','dekad_fixed_daily_theta','dekad_reoptimized','fixed_theta_effect','reoptimization_effect','total_difference']].sum()
    if len(cities)==9:
        pooled=totals.groupby(['method','stage'],as_index=False).sum(numeric_only=True);pooled['city']='Nine cities pooled'
        totals=pd.concat([totals,pooled],ignore_index=True)
    totals.to_csv(ROOT/'results'/(prefix+'temporal_response_decomposition_totals.csv'),index=False,encoding='utf-8-sig')
    result=dict(status='passed' if len(cities)==9 else 'interim_passed',cities=cities,selections_checked=len(evidence),
                independent_cashflow_and_constraint_checks=evidence,
                counterfactual_infeasible_rows=int((~f.fixed_daily_theta_feasible).sum()/2),
                decomposition='Ordered identity: change at fixed daily theta, then theta reoptimization. Infeasible fixed-theta counterfactuals are flagged; the identity is not a new feasible optimum.')
    atomic_json(ROOT/'audit'/(prefix+'INDEPENDENT_CHAIN_AUDIT.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k!='independent_cashflow_and_constraint_checks'},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--interim',action='store_true');args=p.parse_args();run(args.interim)
