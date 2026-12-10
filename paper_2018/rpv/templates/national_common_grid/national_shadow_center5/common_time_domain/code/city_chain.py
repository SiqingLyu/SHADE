"""Apply the source tiles' UTC masks to each functional roof group before hourly integration."""
from pathlib import Path
import sys,os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from physical import OUT,PRE
ROOT=PRE.parents[1]
OLD=ROOT/'rpv_scenarios/geometric_pf_chain'
sys.path.insert(0,str(OLD))
import run_schemes as runner
import numpy as np
from rasterio.transform import Affine
from datetime import datetime
from protocol import atomic_json,read_json
def adapted(scheme):
    src=(OLD/'schemes'/scheme/'adapted_chain.py').read_text('utf8')
    def change(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    change("ROOT/'weather'/city/'complete.json'","WEATHER_ROOT/'weather'/city/'complete.json'") if src.count("ROOT/'weather'/city/'complete.json'")==1 else None
    src=src.replace("ROOT/'weather'/city/'complete.json'","WEATHER_ROOT/'weather'/city/'complete.json'") if 'WEATHER_ROOT' not in src else src
    change("wn=ROOT/'weather'/city","wn=WEATHER_ROOT/'weather'/city")
    change("partials.append((pos,np.load(complete['array'],mmap_mode='r')))","partials.append((pos,np.load(complete['array'],mmap_mode='r'), np.asarray(complete['eligible_UTC'],dtype='uint32'), np.bincount(g['group'],weights=g['area'],minlength=len(pos))))")
    change("for scene in range(2):","qualified=np.zeros_like(cache)\n            for scene in range(2):")
    change("for pos,part in partials:cache[scene,h,pos]+=part[u,uh]","for pos,part,bits,patch_roof in partials:" "\n                        cache[scene,h,pos]+=part[u,uh]\n                        if int(bits[u]) & (1<<uh):qualified[scene,h,pos]+=patch_roof")
    change("assert np.all(cache>=0) and np.all(cache<=area[None,None]+1e-4)","assert np.all(cache>=0) and np.all(cache<=qualified+1e-4) and np.all(qualified<=area[None,None]+1e-4)")
    change("shaded=np.maximum(area-sun,0)","rep_roof=qualified[1,t.hour]; daily_roof=qualified[0,t.hour]; shaded=np.maximum(rep_roof-sun,0)")
    change("static=area*bf","static=rep_roof*bf")
    change("maps[s,0]+=ph;maps[s,1]+=sphy","eligible_static=daily_roof*bf if s==5 else static\n            maps[s,0]+=ph;maps[s,1]+=eligible_static*ghi")
    change("weights=sgen,minlength=4","weights=eligible_static*factors*cfv,minlength=4")
    change("assert np.allclose(physical[s],pp,rtol=1e-10,atol=.02),errors","np.testing.assert_allclose(physical[s,0],pp[0],rtol=1e-10,atol=.02)\n        np.testing.assert_allclose(generation[s,0],old_case['generation'][s,0],rtol=1e-10,atol=.001)\n        assert np.all(physical[s,1]<=pp[1]+.02)")
    change("errors={}","errors={}\n    old_case=np.load(WEATHER_ROOT/'cities'/city/'annual_state.npz')")
    change(" and np.array_equal(generation[0,1],generation[5,1])","")
    change(" and np.array_equal(physical[0,1],physical[5,1])","")
    change("static_baseline_diffuse_daily_identical=True","static_baseline_diffuse_identical=True,daily_uses_daily_gate=True,source_gate='eligible_UTC per patch from both products'")
    change("physical_max_relative=float((abs(physical[s]-pp)/np.maximum(abs(pp),1)).max())","dynamic_physical_max_relative=float((abs(physical[s,0]-pp[0])/np.maximum(abs(pp[0]),1)).max())")
    return src
def one(task):
    scheme,city=task
    runner.STATE.update(scheme=scheme,pf=OLD/'PF'/('PF_'+scheme+'.tif'))
    dest=OUT/'eight_city'/scheme
    text=(dest/'adapted_chain_c.py').read_text('utf8')
    ns={'__file__':str(dest/'adapted_chain_c.py'),'__name__':'city_calculation'}
    exec(compile(text,ns['__file__'],'exec'),ns)
    ns.update(ROOT=dest,WEATHER_ROOT=OLD/'schemes'/scheme,BASE_SOURCE=runner.BASE,Weather=runner.SchemeWeather,update_factors=runner.update_factors)
    ns['process_city'](city)
    return [scheme,city]
def main():
    for scheme in runner.SCHEMES:
        dest=OUT/'eight_city'/scheme;dest.mkdir(exist_ok=True)
        (dest/'adapted_chain_c.py').write_text(adapted(scheme),'utf8')
    tasks=[(scheme,city) for scheme in runner.SCHEMES for city in runner.CITIES]
    from concurrent.futures import as_completed
    completed=[];failures=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending={pool.submit(one,task):task for task in tasks}
        for future in as_completed(pending):
            try:completed.append(future.result())
            except Exception as exc:
                import traceback
                failures.append(dict(task=pending[future],detail=traceback.format_exc()))
                print(failures[-1],flush=True)
            atomic_json(OUT/'qa/city_progress.json',dict(total=len(tasks),completed=completed,failures=failures,pid=os.getpid()))
    if failures:raise RuntimeError(failures)
if __name__=='__main__':main()

