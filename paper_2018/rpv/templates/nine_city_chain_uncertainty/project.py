from pathlib import Path
import sys,json,ast,hashlib
sys.stdout.reconfigure(encoding='utf-8');sys.dont_write_bytecode=True
import numpy as np,pandas as pd,rasterio
from types import SimpleNamespace
from typing import Dict,Tuple
R=Path(__file__).resolve().parent;B=R.parent;F=B/'eleven_city_weather_tariffs'
C=['南京','上海','重庆','北京','沈阳市','广州市','乌鲁木齐市','西安市','四平市']
T=['rural','urban_residential','industry','public'];M=['dynamic','static']
H=pd.date_range('2018-01-01',periods=8760,freq='h');KEY=(H-pd.Timedelta(hours=8)).strftime('%Y%m%d%H')
CARDS={x['city']:x for x in json.loads((B/'eleven_city_chain_shared_capacity/eleven_city_input_sources.json').read_text(encoding='utf-8'))}
sys.path.insert(0,str(B/'three_experiments_common_basis'))
import run_protocol as p
src=B/'beijing_2018_chain/code/originals/dynamic.py'
ns=dict(np=np,pd=pd,Dict=Dict,Tuple=Tuple)
exec(compile(ast.Module(body=[n for n in ast.parse(src.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name in ['top5_mean','capital_recovery_factor','evaluate_theta','optimize_single_case']],type_ignores=[]),str(src),'exec'),ns)
def writej(path,obj):p.writej(path,obj)
def setup(c):
    cfg=json.loads((F/c/'run_config.json').read_text(encoding='utf-8'))['config']
    source=Path(CARDS[c].get('generation_source_unchanged',str(Path(CARDS[c]['final_result_dir'])/'annual_physical_technical.npz'))).parent
    fac=dict(np.load(source/'spatial_factors.npz'))
    m=SimpleNamespace(shape=fac['roof_area'].shape[1:],transform=rasterio.Affine(*fac['transform'][:6]),crs=rasterio.crs.CRS.from_epsg(4326),city_mask=fac['roof_area'].sum(0)>0)
    return cfg,source,fac,m
def evaluate(c,scenario,physical,generation,C0,theta_fixed=None,loads=None):
    cfg,_,_,_=setup(c)
    L=pd.read_csv(F/c/'hourly_load_2018.csv');P=pd.read_csv(F/c/'retail_prices_used_2018.csv')
    ld=np.stack([L['load_'+t+'_kWh'] for t in T],1) if loads is None else loads
    physical=np.asarray(physical);technical=generation.sum(1);rows=[];opt=[]
    for i,m in enumerate(M):
        for j,t in enumerate(T):
            cap=float(C0[i,j]);g=generation[i,:,j];pr=P[t].to_numpy();load=ld[:,j]
            if theta_fixed is None:
                best,bal,scan=ns['optimize_single_case'](cfg,t,g,load,pr,cap)
                dest=R/'experiments'/scenario/c/'optimization'/m;dest.mkdir(parents=True,exist_ok=True)
                scan.to_csv(dest/f'theta_scan_{t}.csv',index=False,encoding='utf-8-sig')
            else:
                best=ns['evaluate_theta'](cfg,float(theta_fixed[i,j]),g,load,pr,cap)
                best['ok_sc']=int(best['self_consumption_ratio']>=float(cfg['SELF_CONSUMPTION_MIN']))
                ramp_limit=float(cfg['RAMP_MULTIPLIER_INDUSTRY_MEANLOAD'])*float(np.mean(load)) if t=='industry' else float(cfg['RAMP_MULTIPLIER_UR_PB_RR'])*best['max_ramp_pre']
                best['ok_ramp']=int(best['max_ramp_post']<=ramp_limit)
                best['ok_peak']=int(best['peak_feed']<=float(cfg['FEEDIN_PEAK_MULTIPLIER'])*best['peak_pre'])
                best['feasible']=best['ok_sc']*best['ok_ramp']*best['ok_peak']
            theta=best['theta'];I=best['installed_kw']*1000*5.9;crf=ns['capital_recovery_factor'](.045,25)
            assert np.isclose(best['annual_revenue_cny']-I*crf,best['vos_total_cny_per_year'],rtol=1e-10)
            opt.append(dict(city=c,scenario=scenario,method=m,type=t,capacity_kw=cap,fixed_theta=theta_fixed is not None,**best))
            val=dict(physical=physical[i,j],technical=technical[i,j],deployable=best['total_generation_kWh'],installed_capacity=best['installed_kw'],revenue=best['annual_revenue_cny'],net_revenue=best['vos_total_cny_per_year'],lifetime_gross=25*best['annual_revenue_cny'],lifetime_net=25*best['annual_revenue_cny']-I,NPV=best['annual_revenue_cny']/crf-I)
            for stage,v in val.items():rows.append(dict(city=c,scenario=scenario,method=m,type=t,stage=stage,value=float(v)))
    v=pd.DataFrame(rows);tot=v.groupby(['city','scenario','method','stage'],as_index=False).value.sum();tot['type']='total';v=pd.concat([v,tot],ignore_index=True)
    dest=R/'experiments'/scenario/c;dest.mkdir(parents=True,exist_ok=True)
    v.to_csv(dest/'chain_values.csv',index=False,encoding='utf-8-sig');pd.DataFrame(opt).to_csv(dest/'theta_summary.csv',index=False,encoding='utf-8-sig')
    return v,np.array([[x['theta'] for x in opt if x['method']==m] for m in M])
def dr_table(v):
    a=v.pivot(index=['city','scenario','stage','type'],columns='method',values='value').reset_index()
    a['DR_percent']=100*(a.static/a.dynamic-1);return a
def pooled(v,label):
    z=v.groupby(['scenario','method','stage','type'],as_index=False).value.sum();z['city']=label;return z
