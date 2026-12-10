"""Replicate the archived per-grid optimizer with the same tile gate as the city totals."""
from city_chain import OLD,OUT,runner,read_json,atomic_json
from pathlib import Path
import time,sys,os
def prepare(scheme,dest):
    src=(OLD/'schemes'/scheme/'adapted_grid.py').read_text('utf8')
    src=src.replace(repr(str(OLD/'schemes'/scheme/'cities')),repr(str(dest/'cities')))
    def change(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    change("patch_codes = geom['group_codes']","patch_codes = geom['group_codes']\n            patch_roof = np.bincount(geom['group'],weights=geom['area'],minlength=len(patch_codes))")
    change("np.load(status['array'], mmap_mode='r')))","np.load(status['array'], mmap_mode='r'),patch_roof[keep],status['eligible_UTC']))")
    change("sun_by_date = {}","sun_by_date = {}; gate_by_date = {}")
    change("for indexes, in_patch, array in partials:","gate = np.zeros(kept.size)\n            for indexes, in_patch, array, patch_roof, bits in partials:" "\n                if bits[day] & (1<<hour):gate[indexes]+=patch_roof")
    change("sun_by_date[day,hour] = sun","assert np.all(sun<=gate+1e-4) and np.all(gate<=area+1e-4)\n            gate_by_date[day,hour] = gate/area\n            sun_by_date[day,hour] = sun")
    change("static[i] = bf_static_area*irradiation","static[i] = bf_static_area*irradiation*gate_by_date[day,hour]")
    change("frames.append(classify(frame))","for name,gen in [('dynamic',dynamic),('static',static)]:\n            frame['technical_'+name+'_kWh']=gen[:,use].sum(axis=0)\n            frame['deployable_'+name+'_kWh']=frame['theta_'+name]*frame['technical_'+name+'_kWh']\n        frames.append(classify(frame))")
    change("float_format='%.12g'","float_format='%.17g'")
    # Older source defines functions only. Pass the destination through its module namespace.
    src=src[:src.index("if __name__")] if 'if __name__' in src else src
    code=dest/'adapted_grid_c.py';code.write_text(src,'utf8')
    ns={'__name__':'grid_science','__file__':str(code)}
    exec(compile(src,str(code),'exec'),ns)
    ns.update(OUT=dest/'grid_1km',Weather=runner.SchemeWeather,update_factors=runner.update_factors)
    ns['nb'].set_num_threads(2)
    return ns
def run():
    for scheme in runner.SCHEMES:
        dest=OUT/'eight_city'/scheme
        ns=prepare(scheme,dest)
        runner.STATE.update(scheme=scheme,pf=OLD/'PF'/('PF_'+scheme+'.tif'))
        folder=dest/'grid_1km/cities';folder.mkdir(exist_ok=True,parents=True)
        for city in runner.CITIES:
            if (folder/(city+'.csv.gz')).exists():continue
            while not (dest/'cities'/city/'COMPLETE.json').is_file():
                progress=OUT/'qa/city_progress.json'
                if progress.exists():
                    assert not any(t['task']==[scheme,city] for t in read_json(progress)['failures'])
                time.sleep(15)
            atomic_json(OUT/'qa/grid_progress.json',dict(stage='optimizing',scheme=scheme,city=city,pid=os.getpid()))
            ns['run_city'](city,runner.p.frozen_optimizer()[0],read_json(runner.p.FROZEN/'audit/patch_blueprints.json'))
        # The accounting scripts use these per-grid fields. Pass a read-only link to the same completed grid result.
        for city in runner.CITIES:
            source=folder/(city+'.csv.gz')
            annual=OUT/'eight_city/amplification_decomposition/grid_annual'/scheme;annual.mkdir(exist_ok=True,parents=True)
            link=annual/(city+'.csv.gz')
            if not link.exists():os.link(source,link)
            atomic_json(annual/(city+'_verification.json'),dict(hourly_technical_generation_closed=True,original_optimizer_reused=True,scheme=scheme,city=city))
    from grid_tables import main as publish_tables
    publish_tables()
    atomic_json(OUT/'qa/grid_progress.json',dict(stage='complete',cases=16))
if __name__=='__main__':
    try:run()
    except Exception as exc:
        atomic_json(OUT/'qa/grid_failure.json',dict(error=repr(exc)));raise

