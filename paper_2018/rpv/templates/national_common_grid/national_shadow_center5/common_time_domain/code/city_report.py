from city_chain import OLD,OUT,ROOT,runner,atomic_json,read_json
import time,sys,shutil
from pathlib import Path
import pandas as pd
import numpy as np
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as ET
def wait_for(paths,failure):
    while not all(p.is_file() for p in paths):
        if failure.exists():raise RuntimeError(failure.read_text('utf8'))
        time.sleep(15)
def make_report(scheme):
    dest=OUT/'eight_city'/scheme
    data=dest/'source_data';data.mkdir(exist_ok=True)
    frames=[];scans=0
    for city in runner.CITIES:
        d=dest/'cities'/city
        values=pd.read_csv(d/'chain_values.csv').query("scenario=='Study_baseline'")
        opt=pd.read_csv(d/'theta_summary.csv').query("scenario=='Study_baseline'")
        for optfile in opt.optimization_reference.unique():
            scan=pd.read_csv(d/optfile)
            assert len(scan)==1001 and np.allclose(scan.theta,np.arange(1001)/1000);scans+=1
        f=values.pivot(index=['city','method','type'],columns='stage',values='value').reset_index()
        f=f.rename(columns={'revenue':'annual_income'});f['scenario']=scheme
        frames.append(f[f.type!='total'].merge(opt[['city','method','type','capacity_kw','theta']],on=['city','method','type'],validate='one_to_one'))
    old=runner.module(runner.PRE/'recompute_pf_chain.py','city_baseline_tables')
    old.ART=dest/'eight_city';old.ART.mkdir(exist_ok=True);old.CASES=[scheme];old.summarize(pd.concat(frames,ignore_index=True))
    current=pd.read_csv(old.ART/'four_stage_DR_comparison.csv')
    prior=pd.read_csv(OLD/'schemes'/scheme/'eight_city/four_stage_DR_comparison.csv')
    keys=['city','type','stage'];f=current.merge(prior,on=keys,suffixes=('_c','_old'),validate='one_to_one')
    assert len(f)==180
    f['DR_change_from_full_day_pp']=f.DR_c-f.DR_old
    np.testing.assert_allclose(f.dynamic_c,f.dynamic_old,rtol=1e-10,atol=.1)
    f.to_csv(data/'four_stages_c_vs_old.csv',index=False,encoding='utf-8-sig')
    overall=f.query("city=='Overall' and type=='total'")[['stage','static_c','dynamic_c','DR_c','DR_old','DR_change_from_full_day_pp']]
    overall.to_csv(data/'eight_city_pooled_c.csv',index=False,encoding='utf-8-sig')
    atomic_json(dest/'acceptance_four_stages.json',dict(status='accepted',cities=8,actual_hours_per_city=8760,distinct_baseline_scans_checked=scans,theta_points_per_scan=1001,aggregation='sum absolute values before forming DR',pooled=overall.to_dict('records')))
    return dest
def figures(scheme,dest):
    sdir=dest/'source_data';art=dest/'figures';art.mkdir(exist_ok=True)
    prior=OLD/'schemes'/scheme/'summarize_plot.py'
    src=prior.read_text('utf8')
    src=src.replace("DATA=OUT/'source_data';ART=OUT/'figures'","DATA=DEST/'source_data';ART=DEST/'figures'")
    sys.path.insert(0,str(runner.PRIOR))
    ns=dict(__name__='city_figures',__file__=str(prior),DEST=dest)
    exec(compile(src,str(prior),'exec'),ns)
    ns.update(ROOT=ROOT,OUT=dest,NEW=dest,DELIVERY_BASE=OLD.parent,DATA=sdir,ART=art)
    save0=ns['save']
    def save(fig,name):
        if name.startswith('Fig5'):
            ns['plt'].close(fig)
        else:save0(fig,name)
    ns['save']=save
    ns['figures5_9']()
    wait_for([dest/'height'/c/'complete.json' for c in runner.CITIES],OUT/'qa/height_failure.json')
    ns['sensitivity']()
    df=pd.read_csv(sdir/'sensitivity_paired_changes.csv')
    df.groupby(['city','scenario']).delta_DR_pp.agg(lambda v:v.abs().max()).unstack().rename(index={'Pooled':'Overall'}).to_csv(sdir/'SI_Table21_with_Overall.csv',encoding='utf-8-sig')
def native5(scheme,dest):
    import restore_native_fig5 as draw
    import inspect,hashlib
    source=inspect.getsource(draw.main)
    source=source.replace("dest=OUT/'schemes'/scheme","dest=DEST")
    source=source.replace(' or 919<=k<=928','')
    source=source.replace('physical_donut_and_all_other_artwork_preserved=True','four_quantitative_rings_updated=True')
    fn=inspect.getsource(draw.rings).replace("[('technical',65,929)","[('physical',18,919),('technical',65,929)")
    ns=vars(draw).copy();ns.update(DEST=dest,SCHEMES=[scheme])
    exec(compile(fn+'\n'+source,str(OLD/'restore_native_fig5.py'),'exec'),ns);ns['main']()
    donor=next((dest/'figures').glob('*editable*.pptx'))
    master=ROOT/'project_workspace/working/figures/editable/Fig5_editable.pptx'
    target=dest/'figures/Fig5_c_editable.pptx'
    with ZipFile(master) as a,ZipFile(donor) as b,ZipFile(target,'w',ZIP_DEFLATED) as z:
        part='ppt/slides/slide5.xml';qa=dest/'audit/native_fig5'
        n=draw.native
        before=n.get_shapes(ET.fromstring(a.read(part)));after=n.get_shapes(ET.fromstring(b.read(part)))
        ids=[i for i in before if 463<=i<=476 or 499<=i<=504 or before[i].tag.endswith('}pic') and i not in (1292,1293)]
        for i in ids:assert ET.tostring(before[i])==ET.tostring(after[i]),i
        for p in a.infolist():z.writestr(p,b.read(part) if p.filename==part else a.read(p))
    with ZipFile(target) as z,ZipFile(master) as a:
        assert z.testzip() is None
        assert [s for s in z.namelist() if a.getinfo(s).CRC!=z.getinfo(s).CRC]==[part]
    atomic_json(dest/'qa_fig5.json',dict(master=str(master),master_sha256=hashlib.sha256(master.read_bytes()).hexdigest(),editable=str(target),preserved_content_ids=ids))
if __name__=='__main__':
    try:
        for scheme in runner.SCHEMES:
            dest=OUT/'eight_city'/scheme
            wait_for([dest/'cities'/c/'COMPLETE.json' for c in runner.CITIES],OUT/'qa/city_failure.json')
            make_report(scheme)
            figures(scheme,dest)
            native5(scheme,dest)
        atomic_json(OUT/'qa/city_figures_ready.json',dict(status='figures_and_numeric_tables_generated'))
    except Exception as exc:
        atomic_json(OUT/'qa/city_report_failure.json',dict(error=repr(exc)));raise

