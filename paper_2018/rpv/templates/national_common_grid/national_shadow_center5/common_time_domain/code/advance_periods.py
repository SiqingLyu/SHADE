"""Calculate later, disjoint months in private staging and atomically publish completed period folders."""
from physical import OUT,PRE
from pathlib import Path
import sys,os,json,time
from concurrent.futures import ProcessPoolExecutor
import psutil
import national_hours as n
def worker(periods):
    # Identical numerical implementation and receipt, only the scheduling is different.
    import inspect
    name='worker_'+str(periods[0])
    private=OUT/'qa'/name;private.mkdir(exist_ok=True)
    (private/'periods').mkdir(exist_ok=True);(private/'qa').mkdir(exist_ok=True)
    def publish(file,content):
        n.save(file,content)
        if file.name!='acceptance.json':return
        src=file.parent.resolve();dest=(OUT/'periods'/src.name).resolve()
        assert src.parent==(private/'periods').resolve() and dest.parent==(OUT/'periods').resolve()
        if dest.exists():return
        try:os.rename(src,dest)
        except FileExistsError:pass
    code=inspect.getsource(n.run)
    code=code.replace("name=f'{m:02}_{d:02}';dst=", "name=f'{m:02}_{d:02}'\n        if i not in selected or (canonical/'periods'/name).is_dir():continue\n        dst=")
    env=vars(n).copy();env.update(OUT=private,selected=periods,canonical=OUT,save=publish)
    exec(compile(code,n.__file__,'exec'),env)
    with n.rasterio.Env(GDAL_CACHEMAX=150000000):env['run']()
if __name__=='__main__':
    while psutil.virtual_memory().available<9*1024**3:time.sleep(15)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker,[list(range(20,28)),list(range(28,36))]))

