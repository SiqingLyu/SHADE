"""Public/urban dominance audit without imposing a desired >50% outcome."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
MAIN=Path(__file__).resolve().parent;OUT=MAIN/'amplification_decomposition'
SCHEMES=['Shi_geometry_Jacobson2018','annual_yield_optimal_2018']
CITIES=['南京','上海','重庆','北京','沈阳市','广州市','乌鲁木齐市','西安市']
TYPES=['public','urban_residential']
def summary(city,typ,g,scheme):
    a=g[g.total_amplification_pp>1e-9]
    assert len(a)>0
    parts=a[['denominator_pp','extra_cost_pp','energy_to_income_residual_pp']]
    pos=parts.clip(lower=0);norm=pos.sum(axis=1);assert (norm>0).all()
    alloc=100*pos.div(norm,axis=0).mean()
    total=a.total_amplification_pp.sum()
    return dict(scheme=scheme,city=city,type=typ,eligible_grids=len(g),amplified_grids=len(a),
        mean_total_amplification_pp=a.total_amplification_pp.mean(),mean_denominator_pp=parts.denominator_pp.mean(),
        mean_extra_cost_pp=parts.extra_cost_pp.mean(),mean_energy_to_income_residual_pp=parts.energy_to_income_residual_pp.mean(),
        denominator_positive_allocation_pct=alloc.denominator_pp,extra_cost_positive_allocation_pct=alloc.extra_cost_pp,
        residual_positive_allocation_pct=alloc.energy_to_income_residual_pp,
        denominator_exact_sum_share_pct=100*parts.denominator_pp.sum()/total,
        extra_cost_exact_sum_share_pct=100*parts.extra_cost_pp.sum()/total,
        residual_exact_sum_share_pct=100*parts.energy_to_income_residual_pp.sum()/total,
        cost_amplification_event_pct=100*g.cost_amplification_event.mean(),
        public_denominator_over50=bool(alloc.denominator_pp>50),urban_cost_over50=bool(alloc.extra_cost_pp>50))
def main():
    sys.stdout.reconfigure(encoding='utf-8');rows=[];maxerr=0.;changes=[]
    oldroot=MAIN.parent/'cf_uncertainty_figures'
    for scheme in SCHEMES:
        blocks=[]
        for city in CITIES:
            path=OUT/'grid_annual'/scheme/(city+'.csv.gz')
            check=json.loads(path.with_name(city+'_verification.json').read_text(encoding='utf-8'))
            assert check['hourly_technical_generation_closed'] and check['original_optimizer_reused']
            f=pd.read_csv(path);old=pd.read_csv(oldroot/'grid_1km/cities'/(city+'.csv.gz'))
            old=old[old.type.isin(TYPES)]
            merged=f.merge(old,on=['city','type','row','col'],suffixes=('_new','_old'),validate='one_to_one')
            assert len(merged)==len(f)==len(old)
            for typ,b in merged.groupby('type'):
                mask=b.eligible_DR_new & b.eligible_DR_old
                changes.append(dict(scheme=scheme,city=city,type=typ,matched_grids=len(b),
                    old_eligible=int(b.eligible_DR_old.sum()),new_eligible=int(b.eligible_DR_new.sum()),
                    both_eligible=int(mask.sum()),median_capacity_ratio=float((b.capacity_kw_new/b.capacity_kw_old).median()),
                    old_cost_event_n=int(b.cost_amplification_event_old.sum()),new_cost_event_n=int(b.cost_amplification_event_new.sum()),
                    cost_event_lost_on_common_eligible=int((mask & b.cost_amplification_event_old & ~b.cost_amplification_event_new).sum()),
                    cost_event_gained_on_common_eligible=int((mask & ~b.cost_amplification_event_old & b.cost_amplification_event_new).sum())))
            eligible=f.eligible_DR & (f.deployable_dynamic_kWh>0) & (f.gross_income_dynamic_CNY>0)
            f=f[eligible].copy()
            f['deployable_DR_pct']=100*(f.deployable_static_kWh/f.deployable_dynamic_kWh-1)
            f['total_amplification_pp']=f.net_DR_pct.abs()-f.deployable_DR_pct.abs()
            f['denominator_pp']=f.equal_cost_net_DR_pct.abs()-f.gross_DR_pct.abs()
            f['extra_cost_pp']=f.net_DR_pct.abs()-f.equal_cost_net_DR_pct.abs()
            f['energy_to_income_residual_pp']=f.gross_DR_pct.abs()-f.deployable_DR_pct.abs()
            err=(f.denominator_pp+f.extra_cost_pp+f.energy_to_income_residual_pp-f.total_amplification_pp).abs().max()
            maxerr=max(maxerr,float(err));assert err<1e-8
            dest=OUT/'grid_decomposition'/scheme;dest.mkdir(parents=True,exist_ok=True)
            f.to_csv(dest/(city+'.csv.gz'),index=False,compression='gzip',encoding='utf-8-sig')
            blocks.append(f)
            for typ,g in f.groupby('type'):rows.append(summary(city,typ,g,scheme))
        allgrids=pd.concat(blocks,ignore_index=True)
        for typ,g in allgrids.groupby('type'):rows.append(summary('Eight cities pooled',typ,g,scheme))
    frame=pd.DataFrame(rows);assert len(frame)==36
    frame.to_csv(OUT/'A_B_public_urban_grid_contributions_by_city.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(changes).to_csv(OUT/'old_calibrated_to_A_B_matched_grid_transitions.csv',index=False,encoding='utf-8-sig')
    refs=[]
    for scenario,path in [('historical_calibrated',oldroot/'source_data/grid_mechanisms_full.csv'),
        *[(s,MAIN/'schemes'/s/'source_data/grid_mechanisms_full.csv') for s in SCHEMES]]:
        b=pd.read_csv(path);b['scenario']=scenario;b['scope_definition']='original gross-income to net; positive two-driver per-grid allocation; not deployable-energy to net'
        refs.append(b)
    pd.concat(refs,ignore_index=True).to_csv(OUT/'historical_event_frequency_vs_contribution_share.csv',index=False,encoding='utf-8-sig')
    macro=pd.read_csv(OUT/'A_B_city_function_decomposition.csv')
    macro[macro.type.isin(TYPES)].to_csv(OUT/'A_B_public_urban_city_aggregate_decomposition.csv',index=False,encoding='utf-8-sig')
    pooled=frame[frame.city.eq('Eight cities pooled')]
    verified=dict(status='public_urban_deployable_to_net_complete',schemes=2,study_cities=8,city_function_summary_rows=36,
        annual_grid_energy_controls=16,original_CF_PF_optimizer_reused=True,max_grid_closure_error_pp=maxerr,
        denominator_public_over50_all_pooled=bool(pooled[pooled.type.eq('public')].public_denominator_over50.all()),
        cost_urban_over50_all_pooled=bool(pooled[pooled.type.eq('urban_residential')].urban_cost_over50.all()),
        definition='positive-driver allocation: normalize positive components per amplified grid, then mean; signed exact components retained separately',
        desired_threshold_not_enforced=True)
    (OUT/'public_urban_verification.json').write_text(json.dumps(verified,ensure_ascii=False,indent=2),encoding='utf-8')
    report=['# Public and urban residential: dominance of deployment-to-net-revenue amplification','',
        'Scope: the eight study cities. The test examines whether the denominator effect for public buildings and the additional-cost effect for urban residential buildings exceed 50%; the threshold is tested, not targeted.','',
        '## Metrics and support','',
        'Annual deployed electricity per grid is the optimized theta multiplied by annual technical electricity per grid. Only annual technical electricity totals are added; hourly values close with the existing eight-city type generation, and PF, CF and the optimizer are not rerun. Existing per-grid optimization results (independent theta per grid with area-allocated load) are used; these differ from the aggregate model with a single theta per city function and are not interchangeable.','',
        'DR_E is deployed-electricity DR, DR_R income DR and DR_N net-revenue DR; DR_F is the counterfactual net-revenue DR keeping the dynamic cost and using static income. Per-grid identity:','',
        '|DR_N| − |DR_E| = (|DR_F| − |DR_R|) + (|DR_N| − |DR_F|) + (|DR_R| − |DR_E|).','',
        'The right-hand terms are the denominator, cost and income-conversion residual terms. All signed contributions are retained per grid and may be negative. In positive-amplification grids, the three positive contributions are normalized per grid and averaged, giving bounded positive contribution shares; offsetting terms are listed separately. Exact summed shares and net percentage points are also given. Positive shares, net shares and event frequencies are reported separately.','',
        '## By city and functional type','',
        '| Scheme | City | Functional type | Qualifying/positive-amplification grids | Denominator positive share % | Cost positive share % | Income-conversion positive share % | Cost event frequency % |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in frame.itertuples():report.append(f'| {"A" if r.scheme==SCHEMES[0] else "B"} | {r.city} | {r.type} | {r.eligible_grids}/{r.amplified_grids} | {r.denominator_positive_allocation_pct:.4f} | {r.extra_cost_positive_allocation_pct:.4f} | {r.residual_positive_allocation_pct:.4f} | {r.cost_amplification_event_pct:.4f} |')
    report+=['','## Interpretation of the earlier 54.4% value','',
        'Under the calibrated PF version, the cost-amplification event frequency for urban residential was 54.3679%, whereas the magnitude share of the two original drivers was 43.8260%. The 54.4% value is therefore an event frequency, not a cost contribution to magnitude above 50%. For schemes A/B the two-driver magnitude shares are 26.0467%/21.1696% and the event frequencies 34.7343%/32.5302%. The strict three-term deployment-to-net decomposition is given in the table above.','',
        'Three questions are distinguished: whether public amplification is dominated by the denominator effect; whether the urban-residential cost effect is stronger than that of public buildings; and whether cost accounts for the majority of urban-residential magnitude. The second does not imply the third, and event frequencies are not used as contribution shares.']
    (OUT/'public_urban_contributions.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(pooled.to_string(index=False),flush=True);print(json.dumps(verified,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
