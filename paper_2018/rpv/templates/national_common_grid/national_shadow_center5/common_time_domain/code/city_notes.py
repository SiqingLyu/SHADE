from physical import OUT,PRE
from lxml import etree as E
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
A='Shi_geometry_Jacobson2018'
def main():
    dest=OUT/'eight_city'/A;data=dest/'source_data'
    current=dest/'grid_1km/cities'
    allgrids=pd.concat([pd.read_csv(p) for p in current.glob('*.csv.gz')],ignore_index=True)
    assert allgrids.city.nunique()==8
    grid=allgrids.query('eligible_DR').copy()
    grid['amp_change']=grid.net_DR_pct.abs()-grid.gross_DR_pct.abs()
    summary=[]
    for typ in ['public','urban_residential']:
        sub=grid.query('type==@typ')
        for city,f in [('Overall',sub),*list(sub.groupby('city'))]:
            rem=f[~f.cost_amplification_event];same=rem[rem.amp_change.abs()<=1e-9]
            summary.append(dict(city=city,type=typ,grids=len(f),denom_n=int(f.pure_denominator_event.sum()),cost_n=int(f.cost_amplification_event.sum()),cost_pct=100*f.cost_amplification_event.mean(),denom_pct=100*f.pure_denominator_event.mean(),other=len(rem),other_larger=int((rem.amp_change>1e-9).sum()),other_same=len(same),other_smaller=int((rem.amp_change< -1e-9).sum())))
    event=pd.DataFrame(summary);event.to_csv(data/'grid_event_frequencies.csv',index=False,encoding='utf-8-sig')
    f=pd.read_csv(dest/'eight_city/absolute_results.csv').set_index(['city','type','method'])
    paired=pd.read_csv(data/'sensitivity_paired_changes.csv');pool=paired[paired.city.eq('Pooled')]
    pub,ur=[event.query("city=='Overall' and type==@t").iloc[0] for t in ('public','urban_residential')]
    money=lambda city,typ,m,k:f.loc[(city,typ,m),k]
    dr=lambda city,typ,k:100*(money(city,typ,'static',k)/money(city,typ,'dynamic',k)-1)
    delta=lambda city,typ,k:money(city,typ,'static',k)-money(city,typ,'dynamic',k)
    tt=pd.read_csv(data/'Fig5f_amplification_pp.csv').select_dtypes('number')
    both=pd.read_csv(OUT/'eight_city/amplification_decomposition/A_B_public_urban_grid_contributions_by_city.csv').query('scheme==@A')
    cond=pd.read_csv(OUT/'eight_city/amplification_decomposition/A_B_Fig5d_conditioned_mechanism_contributions.csv').query('scheme==@A')
    public=both.query("type=='public'");pu=public.query("city=='Eight cities pooled'").iloc[0]
    ru=both.query("type=='urban_residential' and city=='Eight cities pooled'").iloc[0]
    cr=cond.query("type=='urban_residential' and city=='Eight cities pooled'").iloc[0]
    ms=PRE.parents[1]/'project_workspace/working/manuscript'
    docs={}
    for p in ms.glob('*v11_clean.docx'):
        with ZipFile(p) as z:ps=E.fromstring(z.read('word/document.xml')).find('{*}body').findall('{*}p')
        docs['SI' if p.name.startswith('Supplementary') else 'MS']=(p,[''.join(q.xpath('.//*[local-name()="t"]/text()')) for q in ps])
    bindings=[]
    def bind(doc,no,old,new,label,source):
        p,ps=docs[doc];assert old in ps[no-1],(no,old)
        bindings.append(dict(document=p.name,location=f'P{no}',v11_context=ps[no-1],v11_value=old,new_value=str(new).replace('-','−'),metric=label,source=source))
    rows=[('−20.61%',f"{dr('Overall','public','annual_income'):.2f}%"),('−32.86%',f"{dr('Overall','public','net_revenue'):.2f}%"),('6.18%',f"{-dr('北京','urban_residential','deployable'):.2f}%"),('0.29',f"{-delta('北京','urban_residential','annual_income')/1e9:.2f}"),('0.39',f"{delta('北京','urban_residential','annualized_cost')/1e9:.2f}"),('35.66%',f"{-dr('北京','urban_residential','net_revenue'):.2f}%"),('99.2%',f'{pub.denom_pct:.1f}%'),('34.7%',f'{ur.cost_pct:.1f}%')]
    for old,new in rows:bind('MS',48,old,new,'city effects and observed frequencies','absolute_results.csv; grid_event_frequencies.csv')
    public_theta=f.reset_index().query("city!='Overall' and type=='public'").theta
    bind('MS',48,'in all eight cities',f'{int(public_theta.eq(1).sum())} of 16 public class-city-path deployments reach full buildout','check public optimum', 'absolute_results.csv')
    flagged=event.query("type=='urban_residential' and city!='Overall'").set_index('city');bm=flagged.cost_pct.idxmax()
    be=flagged.loc['重庆'];rows=[
        ('20,944',f'{pub.grids:,}'),('20,779',f'{pub.denom_n:,}'),('20,786',f'{pub.other_larger:,}'),('3 public grids',f'{pub.cost_n} public grids'),
        ('11,421',f'{ur.grids:,}'),('3,967',f'{ur.cost_n:,}'),('34.7%',f'{ur.cost_pct:.1f}%'),('75.2% in Beijing',f'{flagged.loc[bm,"cost_pct"]:.1f}% ({bm})'),
        ('3,552',f'{ur.denom_n:,}'),('31.1%',f'{ur.denom_pct:.1f}%'),('7,454',f'{ur.other:,}'),('6,187',f'{ur.other_larger:,}'),('788',f'{ur.other_same:,}'),('770',f'{be.other_same:,}'),('479',f'{ur.other_smaller:,}')]
    for old,new in rows:bind('SI',143,old,new,'grid count or observed event frequency','grid_event_frequencies.csv')
    for label,v in [('public pure denominator frequency',pub.denom_pct),('positive net amplification without extra cost event',100*pub.other_larger/pub.grids)]:bind('SI',143,'99.2%',f'{v:.1f}%',label,'grid_event_frequencies.csv')
    for old,v in [('−2.6',tt.min().min()),('+87.2',tt.max().max())]:bind('SI',144,old,f'{v:+.1f}','range of Fig5f net minus physical amplification, 32 groups','Fig5f_amplification_pp.csv')
    for old,v,places in [('99.87%',pu.denominator_positive_allocation_pct,2),('99.5%',public[public.city.ne('Eight cities pooled')].denominator_positive_allocation_pct.min(),1),('26.15%',ru.extra_cost_positive_allocation_pct,2),('45.95%',cr.condition_fraction_of_all_eligible_pct,2),('55.11%',cr.extra_cost_positive_allocation_pct,2)]:
        bind('SI',147,old,f'{v:.{places}f}%','positive allocation/share of qualifying grids','SI Tables 15 and 16')
    for no,case,old,peak in [(163,'Reference','+0.98 ± 2.06','1.5042'),(168,'Daily_shadows','+0.10 ± 0.32','0.0127'),(172,'Diffuse_added','−2.03 ± 1.26','2.2201'),(177,'ERA5','−0.05 ± 4.39','0.9919'),(177,'CERES','−1.43 ± 4.46','2.0716'),(177,'JiEA','−2.63 ± 5.28','4.7874')]:
        v=paired[(paired.city!='Pooled')&(paired.scenario==case)].delta_DR_pp
        b=pool[pool.scenario==case];idx=b.delta_DR_pp.abs().idxmax()
        bind('SI',no,old,f'{v.mean():+.2f} ± {v.std():.2f}',case+' mean ± sample SD over 32 pairs','sensitivity_paired_changes.csv')
        bind('SI',no,peak,f'{abs(b.loc[idx,"delta_DR_pp"]):.4f}',case+' maximum pooled absolute delta; stage = '+b.loc[idx,'stage'],'sensitivity_paired_changes.csv')
    jiea=pool.query("scenario=='JiEA' and stage=='net_revenue'").delta_DR_pp.item()
    bind('SI',177,'−3.7168',f"{jiea:+.4f}",'JiEA net-revenue change','sensitivity_paired_changes.csv')
    bind('SI',187,'−10.86%',f'{dr("Overall","total","physical"):.2f}%','same physical DR across 5 tilts','eight_city_pooled_c.csv')
    test=paired[paired.city!='Pooled'].pivot(index=['city','scenario'],columns='stage',values='DR')
    counts=(test.net_revenue.abs()>test.physical.abs()).sum()
    bases=paired[(paired.city!='Pooled')&paired.scenario.isin(['Reference','Daily_shadows'])].pivot(index=['city','scenario'],columns='stage',values='DR_baseline')
    counts+=int((bases.net_revenue.abs()>bases.physical.abs()).sum())
    bind('SI',182,'all 64',f'{counts} of 64','endpoint amplification count','sensitivity_paired_changes.csv')
    pd.DataFrame(bindings).to_csv(OUT/'numbers/v11_eight_city_notes_bindings.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':main()

