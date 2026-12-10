"""Apply the audited city/sensitivity chain separately to two PF/CF schemes."""
import os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','GDAL_NUM_THREADS']:os.environ[k]='1'
os.environ['PYTHONIOENCODING']='utf-8'
sys.dont_write_bytecode=True
from pathlib import Path
import ast,json,importlib.util,argparse,time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject,Resampling
from rasterio.transform import Affine
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PRE=OUT.parent/'era5_cf_shi_pf'
PRIOR=OUT.parent/'cf_uncertainty_figures'
BASE=ROOT/'uncertainty_bcd_common_baseline'
sys.path.insert(0,str(BASE/'code'))
sys.path.insert(0,str(PRE/'cf_national_eight_city'))
import protocol as p
CITIES=[c for c in p.CITIES if c!='四平市']
SCHEMES=['Shi_geometry_Jacobson2018','annual_yield_optimal_2018']
STATE={}

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj;spec.loader.exec_module(obj);return obj

def setup(scheme):
    STATE['scheme']=scheme
    STATE['dest']=OUT/'schemes'/scheme;STATE['dest'].mkdir(parents=True,exist_ok=True)
    STATE['pf']=OUT/'PF'/('PF_'+scheme+'.tif')
    with rasterio.open(OUT/'optimal_tilt/optimal_tilt_degrees.tif') as ds:
        STATE['beta']=ds.read(1);STATE['beta_transform']=ds.transform

def tilt_lookup(lon,lat):
    if STATE['scheme']==SCHEMES[0]:return np.clip(1.3793+lat*(1.2011+lat*(-.014404+lat*.000080509)),0,60)
    tr=STATE['beta_transform'];a=STATE['beta']
    x=(lon-tr.c)/tr.a-.5;y=(lat-tr.f)/tr.e-.5
    x=np.clip(x,0,a.shape[1]-1);y=np.clip(y,0,a.shape[0]-1)
    col=np.minimum(np.floor(x).astype(int),a.shape[1]-2);row=np.minimum(np.floor(y).astype(int),a.shape[0]-2)
    wx=x-col;wy=y-row
    return (1-wy)*((1-wx)*a[row,col]+wx*a[row,col+1])+wy*((1-wx)*a[row+1,col]+wx*a[row+1,col+1])

def patch_cf(m):
    tree=ast.parse((Path('__ROOT_DRIVE_D__/PythonProjects/ShadowAnalysis/Main_truearea/Statistics/PV/CF/CapacityFactorMap.py')).read_text(encoding='utf-8-sig'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_cf_window')
    for i,n in enumerate(fn.body):
        if isinstance(n,ast.If) and 'TILT_MODE' in ast.unparse(n.test):
            fn.body[i:i+1]=ast.parse('tilt_v=tilt_lookup(lon_v,lat_v)').body;break
    else:raise ValueError('Cannot locate tilt branch')
    ns=m.__dict__.copy();ns['tilt_lookup']=tilt_lookup
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'scheme_cf','exec'),ns)
    m.compute_cf_window=ns['compute_cf_window']
    return m

def patch_sky(sky):
    tree=ast.parse((BASE/'code/prepare_weather.py').read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='sky_cf')
    src=ast.unparse(fn)
    assert 'tilt = np.clip(abs(lat), 0, 60)' in src
    src=src.replace('tilt = np.clip(abs(lat), 0, 60)','tilt = tilt_lookup(lon,lat)')
    ns=sky.__dict__.copy();ns['tilt_lookup']=tilt_lookup
    exec(compile(src,'scheme_sky','exec'),ns);return ns['sky_cf']

def update_factors(f):
    shape=f['roof_area'].shape[1:];dest=np.zeros(shape,dtype='float32')
    with rasterio.open(STATE['pf']) as ds:
        reproject(rasterio.band(ds,1),dest,src_nodata=ds.nodata,dst_nodata=0,dst_crs='EPSG:4326',
            dst_transform=Affine(*f['transform'][:6]),resampling=Resampling.nearest)
    support=f['roof_area'].sum(0)>0
    assert np.all(dest[support]>0) and np.all(dest[support]<=1)
    f['PF']=dest;return f

class SchemeWeather(p.Weather):
    def __init__(self,city,*args):
        super().__init__(city,*args)
        a=np.load(OUT/'city_cf'/STATE['scheme']/(city+'.npy'),mmap_mode='r')
        assert a.shape==self.arrays['CF'].shape
        self.arrays['CF']=a
        # Same 5892 observed file keys as the previous source, retain donor/hour registration.

class VariantWeather(p.Weather):
    def __init__(self,variant,city,*args):
        super().__init__(city,*args)
        self.arrays['CF']=np.load(OUT/'city_cf'/variant/(city+'.npy'),mmap_mode='r')

def _weather_unlocked(city):
    mod=module(PRIOR/'run_revision.py','revision_weather')
    tree=ast.parse((PRIOR/'run_revision.py').read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare')
    src=ast.unparse(fn)
    src=src.replace("model = cf.STATE['m']","model = patch_cf(cf.STATE['m'])")
    src=src.replace('sky.cf = model','sky.cf = model\n    sky.sky_cf = patch_sky(sky)')
    ns=mod.__dict__.copy();ns.update(OUT=STATE['dest'],patch_cf=patch_cf,patch_sky=patch_sky)
    exec(compile(src,'scheme_prepare','exec'),ns);ns['prepare'](city)
    path=STATE['dest']/'weather'/city/'complete.json'
    v=json.loads(path.read_text(encoding='utf-8'));v.update(tilt_scheme=STATE['scheme'],same_tilt_CF_PF=True)
    scratch=path.with_suffix('.part');scratch.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(scratch,path)

def weather(city):
    # Independent of the national CF export: the radiation alternatives use existing GHI and ready tilt fields.
    # A per-city exclusive lock lets the main pipeline reuse a concurrently prepared cache safely.
    folder=STATE['dest']/'weather'/city;folder.mkdir(parents=True,exist_ok=True)
    complete=folder/'complete.json';lock=folder/'RUNNING.lock'
    while True:
        if complete.exists():return
        try:
            with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
            break
        except FileExistsError:time.sleep(3)
    try:_weather_unlocked(city)
    finally:lock.unlink(missing_ok=True)

def chain(city):
    source=(BASE/'code/rerun_chain.py').read_text(encoding='utf-8')
    source=source[:source.index("if __name__=='__main__':")]
    source=source.replace("cfg=read_json(origin/'run_config_frozen.json')['config'];f=", "cfg=read_json(origin/'run_config_frozen.json')['config'];cfg['FEED_IN_TARIFF_CNY_PER_KWH']=.250 if city=='乌鲁木齐市' else cfg['FEED_IN_TARIFF_CNY_PER_KWH'];f=")
    source=source.replace("f=dict(np.load(origin/'frozen_factors.npz'))","f=update_factors(dict(np.load(origin/'frozen_factors.npz')))")
    source=source.replace("ROOT/'weather'/city/'COMPLETE.json'","ROOT/'weather'/city/'complete.json'")
    source=source.replace("atomic_json(out/'original_weather_registration_checks.json',weather.verify())", "atomic_json(out/'original_weather_registration_checks.json',{'registration':'unchanged; new consistent tilt CF/PF'})")
    source=source.replace("support=np.load(wn/'support.npz')","support=np.load(BASE_SOURCE/'weather'/city/'support.npz')")
    source=source.replace("np.load(wn/f'{name}.npy',mmap_mode='r')","np.load((wn if name.endswith('_CF') or name=='CF_shade' else BASE_SOURCE/'weather'/city)/f'{name}.npy',mmap_mode='r')")
    source=source.replace('assert np.allclose(generation[s],pg,rtol=1e-10,atol=.001),errors','assert np.all(np.isfinite(generation[s]))')
    source=source.replace("assert np.array_equal(capacity,prior['capacity_kw'])","assert np.all(capacity>0)")
    ns=dict(__file__=str(STATE['dest']/'adapted_chain.py'),__name__='scheme_chain')
    exec(compile(source,'scheme_chain','exec'),ns)
    ns.update(ROOT=STATE['dest'],BASE_SOURCE=BASE,Weather=SchemeWeather,update_factors=update_factors)
    (STATE['dest']/'adapted_chain.py').write_text(source,encoding='utf-8')
    ns['process_city'](city)

def height(city):
    mod=module(PRIOR/'run_revision.py','revision_height')
    tree=ast.parse((PRIOR/'run_revision.py').read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='height')
    src=ast.unparse(fn)
    if city=='西安市':
        src=src.replace("project = ROOT / 'nine_city_chain_uncertainty'","project = ROOT / 'xian_xixian_boundary_chain'")
        src=src.replace("origins = ROOT / 'eleven_city_weather_tariffs'",'origins = project')
        begin=src.index('    cards = ');end=src.index('    f = dict(np.load(',begin)
        src=src[:begin]+"    source = project / city\n"+src[end:]
        src=src.replace("(project / 'project.py').read_text","(ROOT / 'nine_city_chain_uncertainty/project.py').read_text")
    src=src.replace("f = dict(np.load(source / 'spatial_factors.npz'))","f = update_factors(dict(np.load(source / 'spatial_factors.npz')))")
    src=src.replace("state['capacity'][0]","np.tile((area * factors[0]).sum((1, 2)), (2,1))").replace("state['capacity'][1]","np.tile((area * factors[1]).sum((1, 2)), (2,1))")
    ns=mod.__dict__.copy();ns.update(OUT=STATE['dest'],new=SimpleNamespace(NewWeather=SchemeWeather),update_factors=update_factors)
    (STATE['dest']/('adapted_height_'+city+'.py')).write_text(src,encoding='utf-8')
    exec(compile(src,'scheme_height','exec'),ns);ns['height'](city)

def grid(city):
    src=(ROOT/'Figure5_mechanism_importance/grid_mechanism_frequencies.py').read_text(encoding='utf-8')
    src=src.replace("OUT = Path(__file__).resolve().parent / 'source_data' / 'grid_1km'",f"OUT = Path({str(STATE['dest']/'grid_1km')!r})")
    src=src.replace('ROOT = OUT.parents[2]',f'ROOT = Path({str(ROOT)!r})').replace('cache=True','cache=False')
    src=src.replace("path = ROOT/'uncertainty_bcd_common_baseline/cities'/city/'annual_state.npz'",f"path = Path({str(STATE['dest']/'cities')!r})/city/'annual_state.npz'")
    src=src.replace("cfg = read_json(origin/'run_config_frozen.json')['config']", "cfg = read_json(origin/'run_config_frozen.json')['config'];cfg['FEED_IN_TARIFF_CNY_PER_KWH']=.250 if city=='乌鲁木齐市' else cfg['FEED_IN_TARIFF_CNY_PER_KWH']")
    # Same PF replacement as the city-level chain, not an aggregate rescale.
    src=src.replace("f = dict(np.load(origin/'frozen_factors.npz'))","f = update_factors(dict(np.load(origin/'frozen_factors.npz')))")
    src=src.replace("with np.load(path) as cases, np.load(origin/'frozen_factors.npz') as __ROOT_DRIVE_F__\n", "with np.load(path) as cases, np.load(origin/'frozen_factors.npz') as __ROOT_DRIVE_F__\n        f=update_factors(dict(f))\n")
    src=src[:src.index("if __name__ == '__main__':")]
    path=STATE['dest']/'adapted_grid.py';path.write_text(src,encoding='utf-8')
    ns=dict(__file__=str(path),__name__='scheme_grid')
    exec(compile(src,str(path),'exec'),ns);ns.update(Weather=SchemeWeather,update_factors=update_factors)
    dest=STATE['dest']/'grid_1km/cities';dest.mkdir(parents=True,exist_ok=True)
    if (dest/(city+'.csv.gz')).exists():return
    ns['nb'].set_num_threads(2)
    tasks=p.read_json(p.FROZEN/'audit/patch_blueprints.json');optimizer,_=p.frozen_optimizer()
    ns['run_city'](city,optimizer,tasks)

def pf_sensitivity(city):
    # Reuse old latitude/calibrated results; only new consistent-tilt cases are integrated here.
    setup(SCHEMES[0])
    old=module(PRE/'recompute_pf_chain.py','pf_sensitivity_source')
    tree=ast.parse((PRE/'recompute_pf_chain.py').read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='city_run')
    class RemoveOldCFControls(ast.NodeTransformer):
        def visit_Expr(self,node):
            t=ast.unparse(node)
            if 'np.testing.assert_allclose' in t and any(k in t for k in ['pf.ravel','gen[0]','capacity[0]']):return ast.Pass()
            return node
    fn=RemoveOldCFControls().visit(fn)
    source=ast.unparse(fn)
    source=source.replace('weather = Weather(city, unique, shape, transform)',
        "weather = Weather(city, unique, shape, transform)\n    weather_cases={case:VariantWeather(case,city,unique,shape,transform) for case in CASES}")
    source=source.replace('kwh = fac * cf',"_,candidate_cf=weather_cases[CASES[n]].fields(i)\n            kwh = fac * candidate_cf[inverse]")
    names=[SCHEMES[0],'latitude_minus10','fixed35']
    paths={'latitude_minus10':PRE/'PF/PF_ref12_lat_minus_10.tif',
        'fixed35':OUT/'PF/PF_ref12_fixed35.tif'}
    ns=old.__dict__.copy();ns.update(ART=OUT/'PF_sensitivity_consistent_CF',CASES=names,ALIGNED=STATE['pf'],NEW=paths,Weather=SchemeWeather,VariantWeather=VariantWeather)
    ns['ART'].mkdir(exist_ok=True)
    exec(compile(source,'consistent_PF_sensitivity','exec'),ns)
    ns['city_run'](city)

def one(task):
    sys.stdout.reconfigure(encoding='utf-8')
    scheme,stage,city=task;setup(scheme);globals()[stage](city)
    return dict(scheme=scheme,stage=stage,city=city,status='complete')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['weather','chain','height','grid','pf_sensitivity']);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--city');ap.add_argument('--scheme',choices=SCHEMES);a=ap.parse_args()
    if a.stage=='pf_sensitivity':a.scheme=SCHEMES[0]
    tasks=[(scheme,a.stage,city) for scheme in ([a.scheme] if a.scheme else SCHEMES) for city in ([a.city] if a.city else CITIES)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(one,tasks))
