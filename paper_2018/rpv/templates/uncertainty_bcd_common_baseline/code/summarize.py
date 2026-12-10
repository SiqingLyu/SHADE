from protocol import *

def summary():
    completions=[read_json(ROOT/'cities'/city/'COMPLETE.json') for city in CITIES]
    assert all(c['status']=='complete' and c['hours']==8760 for c in completions)
    values=pd.concat([pd.read_csv(ROOT/'cities'/city/'chain_values.csv') for city in CITIES],ignore_index=True)
    pooled=values.groupby(['scenario','method','stage','type'],as_index=False).value.sum();pooled['city']='Pooled'
    allv=pd.concat([values,pooled],ignore_index=True)
    dr=allv.pivot(index=['city','scenario','stage','type'],columns='method',values='value').reset_index()
    dr['DR']=100*(dr.static-dr.dynamic)/dr.dynamic
    write_csv(allv,ROOT/'results/all_city_and_pooled_absolute_values.csv')
    write_csv(dr,ROOT/'results/all_city_and_pooled_DR.csv')
    write_csv(pd.concat([pd.read_csv(ROOT/'cities'/c/'theta_summary.csv') for c in CITIES]),ROOT/'results/theta_all_cities.csv')
    old=BASE/'uncertainty_figure_v5'
    prev=pd.read_csv(old/'Source_Data_DR_all_city_scenarios.csv')
    plots=[prev[prev.experiment=='height']]
    for ex,scenarios in [('radiation',['Study_baseline','ERA5','CERES','JiEA']),('diffuse',['Study_baseline','Diffuse_added']),('temporal',['Study_baseline','Daily_shadows'])]:
        q=dr[(dr.type=='total')&dr.stage.isin(STAGES)&dr.scenario.isin(scenarios)].copy()
        q['experiment']=ex;q['is_baseline']=q.scenario=='Study_baseline'
        plots.append(q[prev.columns])
    frame=pd.concat(plots,ignore_index=True)
    changes=[]
    for ex,q in frame.groupby('experiment',sort=False):
        b=q[q.is_baseline][['city','stage','dynamic','static','DR']]
        z=q[~q.is_baseline].merge(b,on=['city','stage'],suffixes=('','_baseline'))
        z['delta_DR_pp']=z.DR-z.DR_baseline
        z['dynamic_change_percent']=100*(z.dynamic-z.dynamic_baseline)/z.dynamic_baseline
        z['static_change_percent']=100*(z.static-z.static_baseline)/z.static_baseline
        changes.append(z)
    paired=pd.concat(changes,ignore_index=True)
    evidence=frame.pivot(index=['experiment','scenario','city','is_baseline'],columns='stage',values='DR').reset_index()
    evidence['net_minus_technical_abs_DR_pp']=evidence.net_revenue.abs()-evidence.technical.abs()
    evidence['net_over_technical_abs_DR']=evidence.net_revenue.abs()/evidence.technical.abs()
    evidence['underestimation_retained']=evidence.net_revenue<0
    evidence['amplification_retained']=evidence.net_minus_technical_abs_DR_pp>0
    for dest in [ROOT/'results',ROOT/'figures']:
        write_csv(frame,dest/'Source_Data_DR_all_city_scenarios.csv')
        write_csv(paired,dest/'Source_Data_paired_changes.csv')
        write_csv(evidence,dest/'Source_Data_conclusion_checks.csv')
    comparisons=[];baseline_hashes={}
    for ex in ['radiation','diffuse','temporal']:
        b=frame[(frame.experiment==ex)&frame.is_baseline].drop(columns=['experiment']).sort_values(['city','stage']).reset_index(drop=True)
        baseline_hashes[ex]=hashlib.sha256(b.to_csv(index=False,float_format='%.17g').encode()).hexdigest()
        comparisons.append(b)
    assert comparisons[0].equals(comparisons[1]) and comparisons[0].equals(comparisons[2])
    assert len(set(baseline_hashes.values()))==1
    write_csv(comparisons[0],ROOT/'results/SHARED_NINE_CITY_BASELINE.csv')
    # Record the three distinct source points replaced by the one common baseline.
    oldnew=prev[prev.is_baseline].merge(frame[frame.is_baseline],on=['experiment','city','stage'],suffixes=('_old','_new'))
    oldnew['DR_change_pp']=oldnew.DR_new-oldnew.DR_old
    write_csv(oldnew,ROOT/'results/old_vs_new_baseline_comparison.csv')
    unique=evidence.copy();unique['baseline_family']=np.where(unique.experiment=='height','height','nine_city')
    unique=unique.drop_duplicates(['baseline_family','scenario','city'])
    pooled_unique=unique[unique.city=='Pooled']
    oldvalues=pd.read_csv(TEMPORAL/'results/all_city_and_pooled_chain_values.csv')
    # Physical/technical parity is checked hourly in the chain; annual economic parity is checked here.
    econ_parity=[]
    for c in CITIES:
        new=values[(values.city==c)&values.scenario.isin(['Study_baseline','Daily_shadows'])]
        oldv=pd.read_csv(TEMPORAL/'cities'/c/'chain_values.csv').rename(columns={'scene':'scenario'})
        oldv.scenario=oldv.scenario.replace({'dekad':'Study_baseline','daily':'Daily_shadows'})
        m=new.merge(oldv,on=['city','scenario','method','type','stage'],suffixes=('_new','_old'))
        m['relative_error']=abs(m.value_new-m.value_old)/np.maximum(abs(m.value_old),1)
        assert len(m)>0 and m.relative_error.max()<1e-9
        econ_parity.append(dict(city=c,max_relative_error=float(m.relative_error.max())))
    audit=dict(status='passed',bcd_baseline_identical=True,baseline_SHA256=baseline_hashes,
               one_baseline_city_stage_rows=len(comparisons[0]),two_total_baseline_families=True,
               unique_pooled_cases=len(pooled_unique),unique_city_cases=int((unique.city!='Pooled').sum()),
               pooled_all_net_DR_negative=bool((pooled_unique.net_revenue<0).all()),
               pooled_all_amplification=bool(pooled_unique.amplification_retained.all()),
               city_all_amplification=bool(unique[unique.city!='Pooled'].amplification_retained.all()),
               negative_DR_by_all_pooled_stages=bool((frame[frame.city=='Pooled'].DR<0).all()),
               prior_temporal_economic_reproduction=econ_parity,
               tree_inputs_used=False,manuscripts_changed=False)
    atomic_json(ROOT/'audit/SUMMARY_VERIFICATION.json',audit)
    write_csv(pooled_unique,ROOT/'results/unique_pooled_conclusion_checks.csv')
    write_csv(unique[unique.city!='Pooled'],ROOT/'results/unique_city_conclusion_checks.csv')
    write_csv(frame[frame.city=='Pooled'],ROOT/'results/pooled_plot_values.csv')
    print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__=='__main__':summary()
