"""Update numerical layers in the established editable Fig5; preserve its full visual grammar."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import importlib.util,json,sys,hashlib
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lxml import etree as E
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
SOURCE=OUT.parent/'fig5_si9_figures/plotting/update_fig5_si9.py'
spec=importlib.util.spec_from_file_location('established_native_fig5',SOURCE)
native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
SCHEMES=['Shi_geometry_Jacobson2018','annual_yield_optimal_2018']

def rings(slide,shares):
    plt.rcParams.update({'font.family':'Arial','font.size':6,'svg.fonttype':'none','text.color':'#273640'})
    for stage,cx,first in [('technical',65,929),('deployable',112,939),('net_revenue',159,949)]:
        fig=plt.figure(figsize=(179/25.4,260/25.4))
        ax=fig.add_axes([(cx-11)/179,1-(88.74+22)/260,22/179,22/260])
        vals=shares[shares.stage.eq(stage)].set_index('type').loc[native.TYPES].share_pct.to_numpy()
        np.testing.assert_allclose(vals.sum(),100,atol=1e-9)
        colors=['#BF9000','#277EAF','#7C7C7C','#548235']
        wedges,_=ax.pie(vals,startangle=90,counterclock=False,radius=1,colors=colors,
            wedgeprops=dict(width=.57,edgecolor='white',linewidth=.55))
        for k,(w,v) in enumerate(zip(wedges,vals)):
            theta=np.deg2rad((w.theta1+w.theta2)/2);c,s=np.cos(theta),np.sin(theta)
            if v>=9:ax.text(.73*c,.73*s,f'{v:.1f}',ha='center',va='center',fontsize=5.5,color='white')
            else:
                where=(-.4,1.07) if k==0 else ((1.13,-.93) if stage=='technical' else (1.10,.72))
                ax.annotate(f'{v:.1f}',xy=(.84*c,.84*s),xytext=where,ha='center',va='center',fontsize=5.5,
                    arrowprops=dict(arrowstyle='-',lw=.4,color=colors[k],shrinkA=1,shrinkB=0))
        ax.set_xlim(-1.10,1.20);ax.set_ylim(-1.1,1.16);ax.set_axis_off()
        native.place_layers(slide,range(first,first+10),native.figure_svg(fig,transparent=True))

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    original_sha=hashlib.sha256(native.MASTER.read_bytes()).hexdigest()
    with ZipFile(native.MASTER) as z:original={k:z.read(k) for k in z.namelist()}
    for scheme in SCHEMES:
        dest=OUT/'schemes'/scheme;data=dest/'source_data';qa=dest/'audit/native_fig5';qa.mkdir(parents=True,exist_ok=True)
        f=pd.read_csv(data/'four_stage.csv');shares=pd.read_csv(data/'Functional_difference_shares.csv')
        shares=shares[shares.city.eq('Overall')]
        absolute=pd.read_csv(dest/'eight_city/absolute_results.csv').query("type=='total' and city!='Overall'")
        wide=absolute.pivot(index='city',columns='method',values=['annual_income','net_revenue'])
        econ=[]
        for city in native.CITIES:
            inc=wide.loc[city,('annual_income','dynamic')]-wide.loc[city,('annual_income','static')]
            net=wide.loc[city,('net_revenue','dynamic')]-wide.loc[city,('net_revenue','static')]
            econ.append(dict(city=city,type='total',generation_revenue_gain=inc,annualized_cost_saving=net-inc,net_value_gain=net))
        econ=pd.DataFrame(econ);econ.to_csv(qa/'economics.csv',index=False,encoding='utf-8-sig')
        amps=pd.read_csv(data/'Fig5f_amplification_pp.csv').set_index('city')
        exact=[]
        for city,en in zip(native.CITIES,native.NAMES):
            for typ,label in zip(native.TYPES,native.CLASSES):exact.append(dict(city=en,functional_class=label,amplification_pp=amps.loc[city,typ]))
        exact=pd.DataFrame(exact);exact.to_csv(qa/'Figure5de_physical_baseline.csv',index=False,encoding='utf-8-sig')
        tables={'four_stage.csv':f,'economics.csv':econ,'Figure5de_physical_baseline.csv':exact}
        native.read=lambda name:tables[name]
        native.QA=qa;native.AUDIT={'mother_deck_sha256':original_sha,'scheme':scheme}
        parts=dict(original);slide=E.fromstring(parts['ppt/slides/slide5.xml'])
        before=native.get_shapes(slide)
        # These native layers contain all horizontal connectors, three illustrations and captions.
        protected={k:E.tostring(v) for k,v in before.items() if 463<=k<=476 or 499<=k<=504 or 919<=k<=928 or (v.tag.endswith('}pic') and k not in [1292,1293])}
        native.data_distribution(slide);rings(slide,shares);native.economics(slide)
        # Keep panel letters and omit headings inside panels.
        shapes=native.get_shapes(slide);st=native.tree(slide)
        for ident in [478,494,895,1353,1355]:st.remove(shapes[ident])
        runs=shapes[1030].findall('.//a:t',native.NS)
        for run in runs:run.text=''
        runs[0].text='d'
        # Keep original vector artwork and panel geometry byte-for-byte.
        after=native.get_shapes(slide)
        assert all(E.tostring(after[k])==v for k,v in protected.items())
        assert all(k in after for k in range(471,477))
        ids=slide.xpath('.//p:cNvPr/@id',namespaces=native.NS);assert len(ids)==len(set(ids))
        parts['ppt/slides/slide5.xml']=native.xml(slide)
        path=dest/'figures'/('Fig5_'+scheme+'_editable_20261125.pptx')
        with ZipFile(path,'w',ZIP_DEFLATED,compresslevel=4) as z:
            for name,blob in parts.items():z.writestr(name,blob)
        assert [k for k in parts if parts[k]!=original[k]]==['ppt/slides/slide5.xml']
        record=dict(native.AUDIT,editable_deck=str(path),changed_parts=['ppt/slides/slide5.xml'],
            horizontal_connectors_preserved=6,illustration_captions_preserved=6,protected_layers=len(protected),
            numerical_panels_updated=['b','c','e','f'],source_geometry='established native submission Fig5',
            physical_donut_and_all_other_artwork_preserved=True)
        (qa/'layout_preservation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print('NATIVE_FIG5_COMPLETE',scheme,flush=True)
    assert hashlib.sha256(native.MASTER.read_bytes()).hexdigest()==original_sha
if __name__=='__main__':main()
