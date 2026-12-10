from physical import OUT,PRE
from pathlib import Path
from lxml import etree as E
from zipfile import ZipFile
import re,json,sys
import numpy as np
import pandas as pd
A='Shi_geometry_Jacobson2018'
B='annual_yield_optimal_2018'
CITIES=dict(zip(['Nanjing','Shanghai','Chongqing','Beijing','Shenyang','Guangzhou','Urumqi',"Xi’an",'Eight cities','Overall'],['南京','上海','重庆','北京','沈阳市','广州市','乌鲁木齐市','西安市','Eight cities pooled','Pooled']))
stages=['physical','technical','deployable','net_revenue']
cases=['Reference','Daily_shadows','Diffuse_added','ERA5','CERES','JiEA']
def fmt(v,places=2,sign=False):
    if pd.isna(v):return '—'
    if round(v,places)==0:v=0
    return format(v,('+' if sign and v else '')+'.'+str(places)+'f').replace('-','−')
def main(full):
    src=OUT/'source_data';dest=src/'supplementary_tables';dest.mkdir(exist_ok=True)
    city=OUT/'eight_city'/A/'source_data';grid=OUT/'eight_city/amplification_decomposition'
    msdir=PRE.parents[1]/'project_workspace/working/manuscript'
    si=next(msdir.glob('Supplementary*v11_clean.docx'))
    with ZipFile(si) as z:b=E.fromstring(z.read('word/document.xml')).find('{*}body')
    tbl={};matches={};index=0;last=''
    for q in b:
        if q.tag.endswith('}p'):
            s=''.join(q.xpath('.//*[local-name()="t"]/text()')).strip()
            if s:last=s
        if q.tag.endswith('}tbl'):
            index+=1
            cap=re.match(r'^Supplementary Table (\d+)\s*\|',last)
            if cap:
                k=int(cap[1]);matches[k]=index
                tbl[k]=[[''.join(x.xpath('.//*[local-name()="t"]/text()')) for x in row.findall('{*}tc')] for row in q.findall('{*}tr')]
    assert sorted(tbl)==list(range(1,24))
    paired=pd.read_csv(city/'sensitivity_paired_changes.csv');pooled=paired.query("city=='Pooled'").set_index(['scenario','stage'])
    records=[];sources={}
    for k,field in [(15,'A_B_public_urban_grid_contributions_by_city'),(16,'A_B_Fig5d_conditioned_mechanism_contributions')]:
        df=pd.read_csv(grid/(field+'.csv')).query("scheme==@A").set_index(['city','type'])
        rows=[tbl[k][0]];sources[k]=grid/(field+'.csv')
        for srcrow in tbl[k][1:]:
            n,typ=srcrow[:2];key=CITIES[n.replace("Xi'an","Xi’an")],{'Public':'public','Urban residential':'urban_residential'}[typ]
            v=df.loc[key];counts=f'{v.eligible_grids:,.0f} / {v.amplified_grids:,.0f}'
            if k==16:counts+=f' ({v.condition_fraction_of_all_eligible_pct:.1f}%)'
            vals=[fmt(v[x],2,True) for x in ['mean_total_amplification_pp','mean_denominator_pp','mean_extra_cost_pp','mean_energy_to_income_residual_pp']]
            rows.append([n,typ,counts,*vals,fmt(v.denominator_positive_allocation_pct,1),fmt(v.extra_cost_positive_allocation_pct,1)])
        records.append((k,rows))
    for i,k in enumerate([17,18,19,20]):
        rows=[tbl[k][0]];sources[k]=city/'sensitivity_paired_changes.csv'
        for j,old in enumerate(tbl[k][1:]):
            case=cases[i] if k<20 else cases[3+j//4]
            v=pooled.loc[case,stages[j%4]]
            rows.append([*old[:2 if k==20 else 1],*[fmt(v[key],4,n>=2) for n,key in enumerate(['DR_baseline','DR','delta_DR_pp','dynamic_relative_change_pct','static_relative_change_pct'])]])
        records.append((k,rows))
    maxima=paired.groupby(['city','scenario']).delta_DR_pp.agg(lambda v:v.abs().max())
    records.append((21,[tbl[21][0]]+[[v[0],*[fmt(maxima.loc[CITIES[v[0].replace("Xi'an","Xi’an")],case],4) for case in cases]] for v in tbl[21][1:]]))
    sources[21]=city/'sensitivity_paired_changes.csv'
    stats=paired.query("city!='Pooled'")
    rows=[tbl[22][0]]
    for j,old in enumerate(tbl[22][1:]):
        cells=[]
        for case in cases:
            s=stats[stats.scenario.eq(case)]
            if j<4:s=s[s.stage.eq(stages[j])]
            cells.append(fmt(s.delta_DR_pp.mean(),2,True)+' ± '+fmt(s.delta_DR_pp.std(ddof=1),2))
        rows.append([old[0],*cells])
    records.append((22,rows));sources[22]=city/'sensitivity_paired_changes.csv'
    if full:
        one=pd.read_csv(src/'SI_Table1.csv');two=pd.read_csv(src/'SI_Table2.csv')
        records.append((1,[tbl[1][0]]+[[v.group,v.Interval,*[fmt(v[x])+'%' for x in ('Shi','Zhang_35','Kakoulaki_25_40')]] for _,v in one.iterrows()]))
        records.append((2,[tbl[2][0]]+[[f"{v.iloc[0]:.0%}",*[fmt(x)+'%' for x in v.iloc[1:]]] for _,v in two.iterrows()]))
        sources[1]=src/'SI_Table1.csv';sources[2]=src/'SI_Table2.csv'
        si23=pd.read_csv(src/'SI_Table23.csv').set_index('scenario')
        for k in [A,B]:
            p=pd.read_csv(OUT/'eight_city'/k/'source_data/eight_city_pooled_c.csv').set_index('stage')
            for stage in stages[1:]:si23.loc[k,'eight_city_'+stage]=p.loc[stage,'DR_c']
        other=pd.read_csv(OUT/'eight_city/other_tilts/pooled_DR.csv').set_index('scenario')
        for k,p in other.iterrows():
            for stage in stages[1:]:si23.loc[k,'eight_city_'+stage]=p[stage]
        assert si23.notna().all().all();si23.to_csv(src/'SI_Table23.csv',encoding='utf-8-sig')
        rows=[tbl[23][0]]
        for old,k in zip(tbl[23][1:],[A,B,'latitude_minus10','ref12_lat','fixed35']):
            v=si23.loc[k];rows.append([old[0],f'{v.dynamic_TWh:,.1f}',f'{v.static_TWh:,.1f}',*[fmt(v[x]) for x in ['national_DR','eight_city_technical','eight_city_deployable','eight_city_net_revenue']]])
        records.append((23,rows));sources[23]=src/'SI_Table23.csv'
    for k in range(3,15):records.append((k,tbl[k]));sources[k]=si
    binds=[];manifest=[]
    for k,rows in sorted(records):
        assert len(rows)==len(tbl[k]) and len(rows[0])==len(tbl[k][0]),(k,rows[0],tbl[k][0])
        result=pd.DataFrame(rows[1:],columns=rows[0]);result.to_csv(dest/f'SI_Table{k:02}.csv',index=False,encoding='utf-8-sig')
        for ri,row in enumerate(rows[1:],1):
            assert len(row)==len(tbl[k][ri])
            if 3<=k<=14:continue
            for ci,value in enumerate(row):
                if value==tbl[k][ri][ci] and ci<2:continue
                binds.append(dict(document=si.name,location=f'OOXML table {matches[k]}, row {ri+1}, column {ci+1}',v11_context=row[0]+' / '+rows[0][ci],v11_value=tbl[k][ri][ci],new_value=value,metric=f'SI Table {k}',source=str(sources[k])))
        manifest.append(dict(table=k,source=str(sources[k]),data_rows=len(result),status='v11 inputs or definitions retained' if 3<=k<=14 else 'recalculated'))
    pd.DataFrame(binds).to_csv(OUT/'numbers/v11_supplementary_table_bindings.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(manifest).to_csv(dest/'table_index.csv',index=False,encoding='utf-8-sig')
    print('published tables:',len(manifest),'cell bindings:',len(binds))
if __name__=='__main__':main('--full' in sys.argv)

