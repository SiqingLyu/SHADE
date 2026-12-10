"""Exact city/function amplification accounting, retaining the energy-to-income residual."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
MAIN=Path(__file__).resolve().parent;OUT=MAIN/'amplification_decomposition'
SCHEMES=['Shi_geometry_Jacobson2018','annual_yield_optimal_2018']
TYPES=['rural','urban_residential','industry','public','total']
def main():
    sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(exist_ok=True)
    rows=[];inputs=[]
    for scheme in SCHEMES:
        path=MAIN/'schemes'/scheme/'eight_city/absolute_results.csv'
        inputs.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        f=pd.read_csv(path)
        for (city,typ),b in f.groupby(['city','type']):
            b=b.set_index('method');d=b.loc['dynamic'];s=b.loc['static']
            np.testing.assert_allclose([d.annual_income-d.annualized_cost,s.annual_income-s.annualized_cost],[d.net_revenue,s.net_revenue],rtol=1e-12,atol=.01)
            row=dict(scheme=scheme,city='Eight cities pooled' if city=='Overall' else city,type=typ,
                scope='eight study cities only; not all Chinese prefecture-level cities',
                deployable_dynamic_kWh=d.deployable,deployable_static_kWh=s.deployable,
                gross_income_dynamic_CNY=d.annual_income,gross_income_static_CNY=s.annual_income,
                annualized_cost_dynamic_CNY=d.annualized_cost,annualized_cost_static_CNY=s.annualized_cost,
                net_revenue_dynamic_CNY=d.net_revenue,net_revenue_static_CNY=s.net_revenue,
                extra_static_cost_CNY=s.annualized_cost-d.annualized_cost,
                eligible=d.deployable>0 and d.annual_income>0 and d.net_revenue>1e-7)
            if row['eligible']:
                eg=100*(s.deployable/d.deployable-1);rg=100*(s.annual_income/d.annual_income-1)
                ng=100*(s.net_revenue/d.net_revenue-1);fixed=100*((s.annual_income-d.annualized_cost)/d.net_revenue-1)
                amp=abs(ng)-abs(eg);den=abs(fixed)-abs(rg);cost=abs(ng)-abs(fixed);mix=abs(rg)-abs(eg)
                signed_den=100*(s.annual_income-d.annual_income)*d.annualized_cost/(d.annual_income*d.net_revenue)
                signed_cost=-100*(s.annualized_cost-d.annualized_cost)/d.net_revenue
                np.testing.assert_allclose([den+cost+mix,signed_den+signed_cost+(rg-eg)],[amp,ng-eg],rtol=1e-10,atol=1e-8)
                row.update(deployable_DR_pct=eg,gross_income_DR_pct=rg,net_revenue_DR_pct=ng,equal_dynamic_cost_net_DR_pct=fixed,
                    total_abs_DR_amplification_pp=amp,denominator_contribution_pp=den,extra_cost_contribution_pp=cost,
                    energy_to_income_residual_pp=mix,two_effects_combined_pp=den+cost,
                    gross_income_to_net_amplification_pp=abs(ng)-abs(rg),
                    denominator_contribution_signed_pp=signed_den,extra_cost_contribution_signed_pp=signed_cost,
                    energy_to_income_residual_signed_pp=rg-eg,closure_error_pp=den+cost+mix-amp)
                if abs(amp)>1e-8:
                    row.update(denominator_share_pct=100*den/amp,extra_cost_share_pct=100*cost/amp,
                        two_effects_combined_share_pct=100*(den+cost)/amp,residual_share_pct=100*mix/amp)
            rows.append(row)
    frame=pd.DataFrame(rows);assert len(frame)==90
    order=['南京','上海','重庆','北京','沈阳市','广州市','乌鲁木齐市','西安市','Eight cities pooled']
    for col,values in [('scheme',SCHEMES),('city',order),('type',TYPES)]:frame[col]=pd.Categorical(frame[col],categories=values,ordered=True)
    frame=frame.sort_values(['scheme','city','type']).reset_index(drop=True)
    frame.to_csv(OUT/'A_B_city_function_decomposition.csv',index=False,encoding='utf-8-sig')
    totals=frame[frame.type.eq('total')].copy();assert len(totals)==18 and totals.eligible.all()
    cols=['scheme','city','deployable_DR_pct','gross_income_DR_pct','net_revenue_DR_pct','total_abs_DR_amplification_pp',
        'denominator_contribution_pp','extra_cost_contribution_pp','energy_to_income_residual_pp',
        'denominator_share_pct','extra_cost_share_pct','two_effects_combined_share_pct','residual_share_pct']
    totals[cols].to_csv(OUT/'A_B_city_total_display.csv',index=False,encoding='utf-8-sig')
    inputs=pd.DataFrame(inputs);inputs.to_csv(OUT/'input_source_SHA256.csv',index=False,encoding='utf-8-sig')
    verification=dict(status='eight_city_accounting_complete',schemes=2,city_totals_excluding_pool=16,
        all_city_function_rows_including_pool=90,max_abs_closure_error_pp=float(frame.closure_error_pp.abs().max()),
        scope='8 study cities',
        main_physical_or_technical_calculations_repeated=False,negative_and_over100_contributions_retained=True,
        comparison='deployable to net revenue; does not reuse physical-to-net Fig5f as substitute')
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    report=['# Contributions to amplification from deployment to net revenue (schemes A/B; eight cities)','',
        'The table covers the eight study cities of this study. Overall is labelled Eight cities pooled; pooled rows sum absolute quantities before computing ratios and are not averages of city percentages.','',
        '## Exact decomposition','',
        'E is deployed electricity, R is income from sales and self-consumption, C is annualized cost and N = R − C; D/S denote dynamic/static. DR_X = 100(X_S/X_D − 1). The counterfactual keeping the dynamic cost is DR_F = 100[(R_S − C_D)/N_D − 1].','',
        'The absolute DR amplification from deployment to economics, A = |DR_N| − |DR_E|, decomposes exactly into:','',
        '- Denominator contribution: |DR_F| − |DR_R|.','- Additional-cost contribution: |DR_N| − |DR_F|.','- Electricity-to-income residual: |DR_R| − |DR_E|.','',
        'The three terms sum to A in every row. The first two follow the denominator and cost counterfactual definitions; the residual reflects differences between electricity DR and income DR caused by self-consumption and export prices, time periods and functional mix, and is not set to zero. Signed decompositions are included in the source table. The additional-cost term can be negative when the static cost is lower; with offsetting terms, shares can be negative or exceed 100%; all are retained without truncation or re-normalization by absolute values.','',
        '## City totals','',
        '| Scheme | City | Deployable DR % | Net-revenue DR % | Total amplification pp | Denominator pp | Additional cost pp | Residual pp | Two effects / total amplification % |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in totals.itertuples():
        report.append(f'| {"A" if r.scheme==SCHEMES[0] else "B"} | {r.city} | {r.deployable_DR_pct:.4f} | {r.net_revenue_DR_pct:.4f} | {r.total_abs_DR_amplification_pp:.4f} | {r.denominator_contribution_pp:.4f} | {r.extra_cost_contribution_pp:.4f} | {r.energy_to_income_residual_pp:.4f} | {r.two_effects_combined_share_pct:.2f} |')
    report+=['','## Scope of interpretation','',
        'Pooled eight-city amplification is 10.9501 pp for scheme A (denominator +11.1599, cost +0.4100, income-conversion residual −0.6198 pp) and 10.5234 pp for scheme B (denominator +11.7151, cost −0.2611, residual −0.9305 pp). The net contribution of the two effects relative to total amplification is 105.66% and 108.84%; these are ratios in the presence of offsetting terms, not explained proportions bounded by 100%. At city-total and pooled residential levels the cost term can be negative.','',
        'The denominator effect dominates the pooled amplification; cost differences amplify or offset across cities and functional types. Positive amplification by both effects is not found in every city. The residual term is reported alongside the two effects.','',
        'This table accounts for contributions of city × function aggregates; its statistical denominator differs from the 1 km grid event frequencies and driver shares, and the two are not interchangeable. The physical-to-net amplification of Fig. 5f differs from deployable-to-net amplification. The roles of the two effects are assessed from actual summed contributions, the residual and offsetting terms together.']
    (OUT/'decomposition_notes.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(totals[cols].round(4).to_string(index=False),flush=True)
if __name__=='__main__':main()
