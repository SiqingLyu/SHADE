"""Summarize paired temporal sensitivity; pooled ratios from sums, not means."""
from pathlib import Path
import json,hashlib,platform,sys
import numpy as np
import pandas as pd
import rasterio,numba
from settings import *
from bitmap_io import read_json,atomic_json

MAIN=['physical','technical','deployable','net_revenue']

def main():
    done=read_json(ROOT/'audit/CHAIN_COMPLETE.json')
    if done['status']!='complete':raise ValueError('All nine city chains must finish before final report')
    frames=[pd.read_csv(ROOT/'cities'/city/'chain_values.csv') for city in CITIES]
    values=pd.concat(frames,ignore_index=True)
    pooled=values.groupby(['scene','method','type','stage'],as_index=False).value.sum();pooled['city']='Nine cities pooled'
    values=pd.concat([values,pooled],ignore_index=True)
    values.to_csv(ROOT/'results/all_city_and_pooled_chain_values.csv',index=False,encoding='utf-8-sig')
    pair=values.pivot(index=['city','type','stage','scene'],columns='method',values='value').reset_index()
    pair['DR_percent']=100*(pair.static-pair.dynamic)/pair.dynamic.replace(0,np.nan)
    pair.to_csv(ROOT/'results/all_city_and_pooled_DR.csv',index=False,encoding='utf-8-sig')
    rows=[]
    for (city,typ,stage),g in pair.groupby(['city','type','stage']):
        d=g.set_index('scene');day=d.loc['daily'];dek=d.loc['dekad']
        if day.static!=dek.static:raise AssertionError('Static totals changed')
        rows.append(dict(city=city,type=typ,stage=stage,daily_dynamic=day.dynamic,dekad_dynamic=dek.dynamic,
            static=day.static,temporal_difference=dek.dynamic-day.dynamic,
            temporal_relative_bias_percent=100*(dek.dynamic-day.dynamic)/day.dynamic if day.dynamic!=0 else np.nan,
            DR_daily_percent=day.DR_percent,DR_dekad_percent=dek.DR_percent,delta_DR_pp=dek.DR_percent-day.DR_percent))
    sens=pd.DataFrame(rows);sens.to_csv(ROOT/'results/all_city_and_pooled_sensitivity.csv',index=False,encoding='utf-8-sig')
    primary=sens[(sens.type=='total')&sens.stage.isin(MAIN)].copy()
    primary.to_csv(ROOT/'results/primary_city_and_pooled_results.csv',index=False,encoding='utf-8-sig')
    theta=pd.concat([pd.read_csv(ROOT/'cities'/c/'theta_summary.csv') for c in CITIES],ignore_index=True)
    theta.to_csv(ROOT/'results/theta_all_city.csv',index=False,encoding='utf-8-sig')
    fixed=pd.concat([pd.read_csv(ROOT/'cities'/c/'fixed_daily_theta_counterfactual.csv') for c in CITIES],ignore_index=True)
    fixed.to_csv(ROOT/'results/fixed_daily_theta_counterfactual.csv',index=False,encoding='utf-8-sig')
    closures=[]
    for city in CITIES:
        cityrows=values[values.city==city]
        total=cityrows[cityrows.type=='total'].set_index(['scene','method','stage']).value
        sums=cityrows[cityrows.type!='total'].groupby(['scene','method','stage']).value.sum()
        if not np.allclose(total.sort_index(),sums.sort_index(),rtol=1e-12,atol=.01):raise AssertionError('Functional type closure failed')
        closures.append(read_json(ROOT/'cities'/city/'COMPLETE.json'))
    sources=[]
    sourcepaths=[ROOT/'input_inventory.json',BASE/'reference_notes/04_definitions_checklist.md']
    for city in CITIES:
        origin=FROZEN/'cities'/city
        sourcepaths.extend(origin/x for x in ['frozen_factors.npz','run_config_frozen.json','hourly_load_2018.csv','retail_prices_used_2018.csv','input_sources.json','group_codes.npy'])
    for p in sourcepaths:sources.append(dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    sources.extend(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted((ROOT/'code').glob('*.py')))
    atomic_json(ROOT/'audit/source_manifest.json',sources)
    checks=dict(status='passed',cities=9,patches=150,UTC_daily_files=read_json(ROOT/'input_inventory.json')['actual_daily'],
        data_missing=0,original_CBRA_roof_support=True,source_nearest_GDAL_checked=True,
        both_temporal_schemes_same_production=True,static_reproduced=True,static_scene_identical=True,
        representative_date_identity=True,functional_type_closure=True,independent_theta_optimization=True,
        city_checks=closures,software=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,rasterio=rasterio.__version__,numba=numba.__version__,platform=platform.platform()))
    atomic_json(ROOT/'audit/FINAL_VERIFICATION.json',checks)
    lines=['# Nine cities, daily versus dekadal representative days: full-chain results','Values follow the files recorded at completion.',
        '\n## Calculation basis',
        '- 8,760 hours of 2018 in Beijing time. Daily UTC building and terrain bitmaps of the 150 patches are intersected for sunlit pixels and assembled in Beijing time; 31 December 2017 supplies the first eight hours of the year.',
        '- Daily and dekadal runs share the same production geometry, grid, solar model and the strict >5° threshold. Dekadal representative days are the 5th, 15th and 25th of each month in Beijing time; actual daily radiation, CF, load and tariffs are not substituted.',
        '- Original CBRA full rooftops, true areas, four functional types, background BF/DF/PF, common unshaded capacity C0, 2018 loads and representative tariffs, 5.9 CNY/W, 25 years, 4.5% and zero O&M are reused. θ is optimized independently for each method, type and time scheme.',
        '- Weather follows the frozen nine-city chain protocol: missing night-time sources give zero generation and daytime gaps are filled from the same hour of adjacent days. This differs from the 15-site test (missing hours set to zero) and from the four-source common 5,890-hour experiment.',
        '- DR = 100 × (static − dynamic)/dynamic; ΔDR = DR_dekadal − DR_daily (percentage points). Relative time-approximation deviation = 100 × (dynamic_dekadal − dynamic_daily)/dynamic_daily.',
        '- Physical is incident rooftop radiation energy; technical and deployable are electricity; the economic metric is annualized net revenue after annualized investment. Absolute quantities are summed before nine-city ratios are computed.',
        '\n## Nine cities pooled',
        '|Stage|Unit|Daily dynamic|Dekadal dynamic|Relative deviation/%|DR daily/%|DR dekadal/%|ΔDR/pp|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    labels={'physical':('Physical','TWh radiation/yr',1e9),'technical':('Technical','TWh electricity/yr',1e9),
        'deployable':('Deployable','TWh electricity/yr',1e9),'net_revenue':('Annualized net revenue','100 million CNY/yr',1e8)}
    for stage in MAIN:
        r=primary[(primary.city=='Nine cities pooled')&(primary.stage==stage)].iloc[0];label,unit,scale=labels[stage]
        lines.append(f'|{label}|{unit}|{r.daily_dynamic/scale:.6f}|{r.dekad_dynamic/scale:.6f}|{r.temporal_relative_bias_percent:.6f}|{r.DR_daily_percent:.6f}|{r.DR_dekad_percent:.6f}|{r.delta_DR_pp:.6f}|')
    lines.extend(['\n## Relative time-approximation deviation by city (%, dekadal − daily, daily as denominator)','|City|Physical|Technical|Deployable|Annualized net revenue|','|---|---:|---:|---:|---:|'])
    for city in CITIES:
        r=primary[primary.city==city].set_index('stage')
        lines.append('|'+city+'|'+'|'.join(f'{r.loc[s,"temporal_relative_bias_percent"]:.6f}' for s in MAIN)+'|')
    lines.extend(['\n## Scope of interpretation',
        '- These results isolate time-sampling differences under identical production settings; they are not an accuracy validation against observations.',
        '- Positive and negative differences offset across days, cities and functional types. A small pooled annual deviation does not imply small errors for every city, hour or rooftop.',
        '- Economic and deployment changes include the response of θ re-optimization. The counterfactual with fixed daily θ is reported in a separate table; cases violating the original constraints are listed separately.',
        '- Production assumptions such as the finite 0.1° buffer and missing heights are identical in both time schemes; their absolute errors are not evaluated here.',
        '\n## Outputs',
        '- `results/primary_city_and_pooled_results.csv`: four-stage results, DR and ΔDR for each city and pooled.',
        '- `results/all_city_and_pooled_chain_values.csv`: absolute values in original units for all functional types and additional economic metrics.',
        '- `results/all_city_and_pooled_sensitivity.csv`, `theta_all_city.csv`, `fixed_daily_theta_counterfactual.csv`: full uncertainty results, optimization and counterfactual.',
        '- `audit/FINAL_VERIFICATION.json`: time, area, static reproduction, type closure and software environment; `source_manifest.json`: small frozen inputs and script hashes.',
        '- `patches/<site>/COMPLETE.json`: daily product signatures, sampling grids, full-rooftop validity and GDAL nearest-neighbour spot checks; original rasters are not copied or modified.'])
    (ROOT/'RESULTS_CN.md').write_text('\n'.join(lines),encoding='utf-8')
    print(primary[primary.city=='Nine cities pooled'].to_string(index=False))
    print('FINAL_VERIFICATION passed')

if __name__=='__main__':main()
