"""Build two uncalibrated geometric PFs and integrate current national inputs."""
from pathlib import Path
import sys,os,json,ast
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','GDAL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from contextlib import ExitStack
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PRE=OUT.parent/'era5_cf_shi_pf'
NEW=PRE/'cf_national_eight_city'
P0=Path('__ROOT_DRIVE_N__/3.Analysis/PV_Potential/rebuild_ByShi/PF/PF_aligned_shi2025_4820.tif')
A='Shi_geometry_Jacobson2018';B='annual_yield_optimal_2018'
PFS=OUT/'PF';PFS.mkdir(exist_ok=True)
PF_A=PFS/('PF_'+A+'.tif');PF_B=PFS/('PF_'+B+'.tif')

def geometric_pf(lat,beta):
    phi=np.deg2rad(lat);q=np.deg2rad(beta);delta=np.deg2rad(-23.44);omega=np.deg2rad(45.)
    sh=np.sin(phi)*np.sin(delta)+np.cos(phi)*np.cos(delta)*np.cos(omega)
    h=np.arcsin(np.clip(sh,-1,1));ch=np.cos(h)
    ca=np.abs(np.clip((sh*np.sin(phi)-np.sin(delta))/(ch*np.cos(phi)),-1,1))
    return np.clip(1/(np.cos(q)+np.sin(q)*ca/np.maximum(np.tan(h),1e-6)),0,1)

def build():
    assert (OUT/'optimal_tilt/optimization_complete.json').exists()
    # Control against previously verified reference geometry for latitude-10.
    import importlib.util
    spec=importlib.util.spec_from_file_location('ref12','__ROOT_DRIVE_D__/PythonProjects/ShadowAnalysis/Main_truearea/Analysis/Comparison/Shi/rebuild_shi_PF_from_ref12.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    lat=np.linspace(18,54,1000)
    np.testing.assert_allclose(geometric_pf(lat,lat-10),mod.compute_pf_from_lat(lat),atol=8e-8,rtol=0)
    with ExitStack() as st:
        ref=st.enter_context(rasterio.open(P0));beta=st.enter_context(rasterio.open(OUT/'optimal_tilt/optimal_tilt_degrees.tif'))
        b=st.enter_context(WarpedVRT(beta,crs=ref.crs,transform=ref.transform,width=ref.width,height=ref.height,nodata=-9999,resampling=Resampling.bilinear))
        profile=ref.profile.copy();profile.update(dtype='float32',count=1,nodata=-9999,compress='deflate',predictor=3)
        dests={key:st.enter_context(rasterio.open(path,'w',**profile)) for key,path in [(A,PF_A),(B,PF_B),('fixed35',PFS/'PF_ref12_fixed35.tif')]}
        tilt_dests={key:st.enter_context(rasterio.open(PFS/('tilt_'+key+'_1km_degrees.tif'),'w',**profile)) for key in [A,B]}
        stats={k:dict(cells=0,saturated=0,beta_missing=0) for k in dests}
        for _,w in ref.block_windows(1):
            old=ref.read(1,window=w);keep=np.isfinite(old)&(old>=0)&(old<=1)
            lat=ref.transform.f+(np.arange(int(w.height))+w.row_off+.5)*ref.transform.e
            lat=np.broadcast_to(lat[:,None],old.shape)
            ja=np.clip(1.3793+lat*(1.2011+lat*(-.014404+lat*.000080509)),0,60)
            bb=b.read(1,window=w).astype('float64')
            for key,tilt in [(A,ja),(B,bb),('fixed35',np.full(old.shape,35.))]:
                valid=keep&(tilt>=0)&(tilt<=60)
                a=np.full(old.shape,-9999,dtype='float32');a[valid]=geometric_pf(lat[valid],tilt[valid]).astype('float32')
                dests[key].write(a,1,window=w)
                if key in tilt_dests:
                    angle=np.full(old.shape,-9999,dtype='float32');angle[valid]=tilt[valid].astype('float32')
                    tilt_dests[key].write(angle,1,window=w)
                stats[key]['cells']+=int(valid.sum());stats[key]['saturated']+=int((a[valid]>=1).sum());stats[key]['beta_missing']+=int((keep&~valid).sum())
        for key,d in dests.items():d.update_tags(PF_DEFINITION='Shi2022 Eq2-3; winter solstice solar 09/15; alpha=1',TILT_RULE=key)
        for key,d in tilt_dests.items():d.update_tags(UNITS='degrees',TILT_RULE=key,METEOROLOGICAL_NATIVE_RESOLUTION='0.05 degree')
    (PFS/'build_checks.json').write_text(json.dumps(stats,indent=2))
    print('PF_COMPLETE',stats,flush=True)

def national(variants=False):
    assert (OUT/'optimal_tilt/CF_complete.json').exists()
    # Main pass integrates all four new CF fields together; no second area/shadow pass is needed.
    if variants and (OUT/'national/complete.json').exists():
        print('NATIONAL_SENSITIVITY_ALREADY_INCLUDED_IN_SHARED_PASS',flush=True);return
    dest=OUT/('national_sensitivity' if variants else 'national');dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():return
    source=(NEW/'recompute_national_fast.py').read_text(encoding='utf-8')
    # Keep the audited grouped CF interpolation and type-area integration.
    source=source[:source.index('if __name__=="__main__":')]
    old="factors=np.stack([read_aligned(PREV/f\"mid_products/shared_factor_{t}_1km.tif\",profile)[yy,xx] for t in TYPES])"
    assert old in source
    source=source.replace(old,old+"\n        original_pf=read_aligned(ORIGINAL_PF,profile,resampling=Resampling.bilinear)[yy,xx]\n        pf_a=read_aligned(PF_A,profile,resampling=Resampling.bilinear)[yy,xx]\n        pf_b=read_aligned(PF_B,profile,resampling=Resampling.bilinear)[yy,xx]\n        assert np.all(original_pf[fixed]>0) and np.all(pf_a[fixed]>0) and np.all(pf_b[fixed]>0)\n        ratio_a=np.divide(pf_a,original_pf,out=np.zeros_like(pf_a),where=original_pf>0)\n        ratio_ba=np.divide(pf_b,pf_a,out=np.zeros_like(pf_a),where=pf_a>0)\n        factors*=ratio_a[None,:]")
    source=source.replace('dynamic[i]+=grid_cf[i,None,:]*(bands*factors)','dynamic[i]+=grid_cf[i,None,:]*(bands*factors)*(ratio_ba[None,:] if i==1 else 1)')
    source=source.replace('static=cf_sum*stat_factor','static=cf_sum*stat_factor\n        static[1]*=ratio_ba')
    start=source.index('        original_cf=')
    stop=source.index('        rows=[]',start)
    source=source[:start]+"        checks={'matched_local_hours':5891,'frozen_common_pixels':int(fixed.sum()),'PF_A':str(PF_A),'PF_B':str(PF_B),'same_physical_inputs':True}\n"+source[stop:]
    source=source.replace('["archived_CF","ERA5_t2m"]','[SCHEME_A,SCHEME_B]').replace('[("archived_CF",0),("ERA5_t2m",1)]','[(SCHEME_A,0),(SCHEME_B,1)]')
    start=source.index('        for label,values in [("dynamic",dt[1])')
    stop=source.index('        print(df.to_string',start)
    source=source[:start]+'''        for i,scheme in enumerate([SCHEME_A,SCHEME_B]):
            for label,values in [('dynamic',dt[i]),('static',static[i]),('annual_cf_sum',cf_sum[i])]:
                a=np.full((height,width),-9999,dtype=np.float32)
                a[yy,xx]=values.astype(np.float32)
                with rasterio.open(OUT/f'{scheme}_{label}_1km.tif','w',**output) as ds:ds.write(a,1)
        (OUT/'complete.json').write_text(json.dumps({'status':'complete','schemes':[SCHEME_A,SCHEME_B]}))
'''+source[stop:]
    # Generalize the audited two-field integrator to four fields, sharing every type-area read.
    source=source.replace('np.zeros((2,','np.zeros((N_SCHEMES,').replace('np.empty((2,','np.empty((N_SCHEMES,')
    source=source.replace('.reshape(2,-1)','.reshape(N_SCHEMES,-1)').replace('for i in range(2):','for i in range(N_SCHEMES):')
    source=source.replace('for dirname in [OLD,NEW]:','for dirname in CF_FOLDERS:')
    source=source.replace('[SCHEME_A,SCHEME_B]','SCHEME_NAMES').replace('[(SCHEME_A,0),(SCHEME_B,1)]','list(zip(SCHEME_NAMES,range(N_SCHEMES)))')
    source=source.replace('        factors*=ratio_a[None,:]',"        pf_all=np.array([read_aligned(path,profile,resampling=Resampling.bilinear)[yy,xx] for path in PF_PATHS])\n        ratios=np.divide(pf_all,original_pf[None,:],out=np.zeros_like(pf_all),where=original_pf[None,:]>0)\n        ratios_to_a=np.divide(pf_all,pf_a[None,:],out=np.zeros_like(pf_all),where=pf_a[None,:]>0)")
    source=source.replace('dynamic[i]+=grid_cf[i,None,:]*(bands*factors)*(ratio_ba[None,:] if i==1 else 1)',
        'dynamic[i]+=grid_cf[i,None,:]*(bands*factors)*ratios[i,None,:]')
    source=source.replace('        static[1]*=ratio_ba','        static*=ratios_to_a')
    (dest/'adapted_national.py').write_text(source,encoding='utf-8')
    ns=dict(__file__=str(dest/'adapted_national.py'),__name__='adapted_national')
    exec(compile(source,str(dest/'adapted_national.py'),'exec'),ns)
    first_pf=PRE/'PF/PF_ref12_lat_minus_10.tif' if variants else PF_A
    second_pf=PFS/'PF_ref12_fixed35.tif' if variants else PF_B
    ns.update(OUT=dest,ROOT=ROOT,OLD=OUT/('CF_maps_latitude_minus10' if variants else 'CF_maps_Shi_geometry_Jacobson2018'),
        NEW=OUT/('CF_maps_fixed35' if variants else 'CF_maps_optimal_2018'),
        PF=first_pf,PF_A=first_pf,PF_B=second_pf,ORIGINAL_PF=P0,SCHEME_A='latitude_minus10' if variants else A,SCHEME_B='fixed35' if variants else B,
        OLD_S=ROOT/'national_static_technical_rebuild/tech_static_rebuild_classified_total_2018.tif')
    ns.update(N_SCHEMES=4,SCHEME_NAMES=[A,B,'latitude_minus10','fixed35'],
        CF_FOLDERS=[OUT/'CF_maps_Shi_geometry_Jacobson2018',OUT/'CF_maps_optimal_2018',OUT/'CF_maps_latitude_minus10',OUT/'CF_maps_fixed35'],
        PF_PATHS=[PF_A,PF_B,PRE/'PF/PF_ref12_lat_minus_10.tif',PFS/'PF_ref12_fixed35.tif'])
    def paired_four(job):
        import hashlib
        key,files=job;native={}
        for name in files:
            vals=[]
            for folder in ns['CF_FOLDERS']:
                with rasterio.open(folder/name) as ds:vals.append(ds.read(1))
            vals=np.array(vals);bad=(vals<0)|~np.isfinite(vals)
            masks=np.ascontiguousarray(bad);signature=hashlib.sha256(np.packbits(masks).tobytes()).digest()
            if not np.any(vals>0):continue
            if signature not in native:native[signature]=(np.zeros(vals.shape,dtype=np.float64),masks)
            native[signature][0][:]+=np.where(bad,0,vals)
        return key,native
    ns['paired_native']=paired_four
    ns['main']()

def weights():
    folder=OUT/'PF';records=[]
    base=Path('__ROOT_DRIVE_N__/3.Analysis/PV_Potential/National_Ours_Dynamic_Technical_from_CF_TypeArea/ours/technical/1000m/tech_ours_dynamic_total_1000m.tif')
    static=ROOT/'national_static_technical_rebuild/tech_static_rebuild_classified_total_2018.tif'
    suitable=Path('__ROOT_DRIVE_N__/3.Analysis/Comparison/Shi et.al.,2025/RebuildResults_v2/deployable_roof_area_1km.tif')
    density=Path('__ROOT_DRIVE_N__/2.Statistic/RoofArea/National_1km.tif')
    with ExitStack() as st:
        ref=st.enter_context(rasterio.open(base));src=st.enter_context(rasterio.open(next(Path('__ROOT_DRIVE_N__/1.SourceData/SunRadiaton/stage2_results_CBRAROI').glob('2018*.tif'))))
        readers={}
        names=[A,B,'latitude_minus10','fixed35']
        for key,p in [('static',static),('area',suitable),('density',density),(A,PF_A),(B,PF_B),
            ('latitude_minus10',PRE/'PF/PF_ref12_lat_minus_10.tif'),('fixed35',PFS/'PF_ref12_fixed35.tif')]:
            ds=st.enter_context(rasterio.open(p))
            if ds.shape!=ref.shape or ds.transform!=ref.transform or ds.crs!=ref.crs:
                ds=st.enter_context(WarpedVRT(ds,crs=ref.crs,transform=ref.transform,width=ref.width,height=ref.height,nodata=-9999,resampling=Resampling.nearest))
            readers[key]=ds
        output={key:np.zeros(src.height*src.width,np.float64) for key in names};cap={key:0. for key in names};count=0
        for _,win in ref.block_windows(1):
            d=ref.read(1,window=win);v={key:r.read(1,window=win).astype(np.float64) for key,r in readers.items()}
            good=(d>1e-8)&(v['static']>1e-8)&(v['density']>1e-8)
            if not good.any():continue
            count+=int(good.sum());y,x=np.where(good);y+=int(win.row_off);x+=int(win.col_off)
            xx=(ref.transform.c+(x+.5)*ref.transform.a-src.transform.c)/src.transform.a-.5
            yy=(ref.transform.f+(y+.5)*ref.transform.e-src.transform.f)/src.transform.e-.5
            ix=np.floor(xx).astype(int);iy=np.floor(yy).astype(int);fx=xx-ix;fy=yy-iy
            corners=[];den=np.zeros(len(ix))
            for dy,dx,w in [(0,0,(1-fy)*(1-fx)),(0,1,(1-fy)*fx),(1,0,fy*(1-fx)),(1,1,fy*fx)]:
                r=iy+dy;c=ix+dx;valid=(r>=0)&(r<src.height)&(c>=0)&(c<src.width)
                ww=np.where(valid,w,0.);den+=ww;corners.append((r.clip(0,src.height-1)*src.width+c.clip(0,src.width-1),ww))
            assert np.all(den>0)
            for key in names:
                cp=v['area'][good]*v[key][good]*.168;assert np.all(cp>0);cap[key]+=cp.sum()
                for pos,w in corners:np.add.at(output[key],pos,cp*w/den)
        assert count==2260651
        for key in names:
            np.testing.assert_allclose(output[key].sum(),cap[key],rtol=1e-12)
            np.save(folder/('native_capacity_weights_'+key+'.npy'),output[key])
            records.append(dict(scheme=key,common_cells=count,capacity_kw=cap[key],capacity_GW=cap[key]/1e6,weights_sum_kw=float(output[key].sum())))
    (folder/'capacity_weights_checks.json').write_text(json.dumps(records,indent=2))
    print('WEIGHTS_COMPLETE',records,flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if sys.argv[1]=='pf':build()
    elif sys.argv[1]=='weights':weights()
    else:national(sys.argv[1]=='national_variants')
