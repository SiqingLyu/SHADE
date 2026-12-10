from probe import *
import sys,tarfile,hashlib
from datetime import date
from scipy.interpolate import PchipInterpolator
from pathlib import PurePosixPath
PACKAGE=PROJECT/'National_Shadow_2018_center5/roof_area_2018_v3'
sys.path.insert(0,str(PACKAGE))
from area_inputs import building_words,terrain_pieces,TerrainSources
DT=date(2018,1,5)
def main():
    archive=Path('__ROOT_DRIVE_D__/Download/fig1b_20180105.tgz')
    inputs=OUT/'inputs';inputs.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        for f in tar:
            name=PurePosixPath(f.name)
            assert f.isfile() and not name.is_absolute() and '..' not in name.parts and name.parts[0] in ['ChinaShadow','ChinaShadow_roof2018_fill']
            p=inputs/name;p.parent.mkdir(parents=True,exist_ok=True)
            data=tar.extractfile(f).read()
            assert len(data)==f.size;p.write_bytes(data)
    grid=json.loads((PACKAGE/'grids.json').read_text('utf8'))
    terrains=TerrainSources(inputs/'ChinaShadow/terrain_only',inputs/'ChinaShadow_roof2018_fill/terrain_only')
    info=json.loads((OLD/'profile_grid_definition.json').read_text('utf8'))
    r0,c0=info['global_row_offset'],info['global_col_offset'];nr,nc=info['shape'];nn=nr*nc
    win=Window(c0,r0,nc,nr)
    with rio.open(M/'Annual/2018_roof_area_total.tif') as ds:
        master=ds.transform;ref=ds.read(1,window=win).ravel();ref[ref==ds.nodata]=0
    counts=np.zeros(nn,int);num=counts.copy();total=np.zeros(nn);hit=total.copy();hour=np.zeros((7,nn));elig=hour.copy()
    usebits=sum(1<<(h+8) for h in range(1,8))
    signatures=set()
    for tile in ['115p5_39p8','116p0_39p8']:
        with rio.open(Path('__ROOT_DRIVE_N__/1.SourceData/CBRA/2018-10m')/('CBRA_2018_'+tile+'.tif')) as ds:
            tr=ds.transform;r,c=np.nonzero(ds.read(1)==255);x,y=tr*(c+.5,r+.5)
            mr=np.floor((~master).e*y+(~master).f).astype(int)-r0
            mc=np.floor((~master).a*x+(~master).c).astype(int)-c0
            use=(mr>=0)&(mr<nr)&(mc>=0)&(mc<nc)
            r,c,x,y,mr,mc=[a[use] for a in (r,c,x,y,mr,mc)]
            group=mr*nc+mc;keep=ref[group]>0
            r,c,x,y,group=[a[keep] for a in (r,c,x,y,group)]
        bw=inputs/'ChinaShadow/Building_only/building_bjt24'/tile/'20180105.tif'
        with rio.open(bw) as ds:
            sig=ds.tags()['RUN_SIGNATURE'];signatures.add(sig);flat=r*ds.width+c
        b,be=building_words(bw,tile,DT,grid[tile],flat,sig)
        areas=(6378137.**2*np.deg2rad(tr.a)*(np.sin(np.deg2rad(tr.f+r*tr.e))-np.sin(np.deg2rad(tr.f+(r+1)*tr.e)))).astype('float32').astype(float)
        owner=np.floor(2*x).astype(int)*1000+np.floor(2*y).astype(int)
        for tag in np.unique(owner):
            sub=np.flatnonzero(owner==tag)
            seen=np.zeros(len(sub),bool)
            for idx,t,valid,te,source in terrain_pieces(terrains,(tag//1000/2,tag%1000/2),DT,x[sub],y[sub]):
                assert np.all(valid) and not seen[idx].any();seen[idx]=True
                ii=sub[idx];a=areas[ii];g=group[ii]
                assert (be&te&usebits)==usebits
                joint=b[ii]&t
                affected=(joint&usebits)!=usebits
                def cells(mask,weights=None):
                    return np.bincount(g[mask],weights=None if weights is None else weights[mask],minlength=nn)
                counts+=np.bincount(g,minlength=nn);num+=cells(affected);total+=np.bincount(g,weights=a,minlength=nn);hit+=cells(affected,a)
                for j in range(7):
                    clear=(joint&(1<<(j+9)))!=0
                    hour[j]+=cells(clear,a);elig[j]+=np.bincount(g,weights=a,minlength=nn)
            assert seen.all()
    assert len(signatures)==1
    np.testing.assert_allclose(total,ref,rtol=2e-7,atol=.02)
    max_error=0;max_gate=0
    for j in range(7):
        for band,ch,values in [(1,'valid_area',hour[j]),(4,'mechanism_area_4band',elig[j])]:
            with rio.open(M/'1/5'/f'{j+1:02}_{ch}.tif') as ds:
                zz=ds.read(band,window=win).ravel()
                good=ref>0
                np.testing.assert_allclose(zz[good],values[good],rtol=2e-7,atol=.02)
                err=float(np.max(abs(zz[good]-values[good])))
                if band==1:max_error=max(max_error,err)
                else:max_gate=max(max_gate,err)
    profile=pd.read_csv(OLD/'profile_all_grid_cells.csv')
    idx=(profile.grid_row-r0)*nc+profile.grid_col-c0
    assert len(idx)==nn and idx.nunique()==nn
    profile['roof_area_m2']=total[idx];profile['building_density_pct']=100*total[idx]/1e6
    profile.to_csv(OUT/'source_data/profile_all_grid_cells.csv',index=False)
    valid=profile[profile.valid_relief].copy()
    strip=valid.groupby('longitude').agg(mean_terrain_relief_m=('terrain_relief_m','mean'),mean_building_density_pct=('building_density_pct','mean'),valid_grid_cells=('grid_row','size'),roof_grid_cells=('roof_area_m2',lambda a:(a>0).sum())).reset_index()
    strip.to_csv(OUT/'source_data/longitude_relief_density_profiles.csv',index=False)
    sample=valid[valid.roof_area_m2>0].copy()
    i=((sample.grid_row-r0)*nc+sample.grid_col-c0).to_numpy()
    sample['roof_pixel_count']=counts[i];sample['affected_roof_pixel_count']=num[i];sample['affected_roof_area_m2']=hit[i];sample['affected_roof_fraction']=hit[i]/total[i]
    assert len(sample)==1393 and (sample.affected_roof_fraction<=1+1e-12).all()
    sample.to_csv(OUT/'source_data/Jan05_UTC01to07_b1_roof_grid_samples.csv',index=False)
    ab=pd.read_csv(OLD/'AB_grid_values.csv')[['label','map_longitude','map_latitude','grid_row','grid_col']].merge(sample,on=['grid_row','grid_col'],validate='one_to_one')
    assert len(ab)==2;ab.to_csv(OUT/'source_data/AB_grid_values.csv',index=False)
    results=dict(source_sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),building_signature=next(iter(signatures)),sites=ab[['label','affected_roof_fraction','building_density_pct','terrain_relief_m']].to_dict('records'),cells=len(sample),roof_pixels=int(counts.sum()),hours_UTC=list(range(1,8)),max_hourly_joint_m2_error=max_error,max_hourly_gate_m2_error=max_gate)
    (OUT/'qa/spatial.json').write_text(json.dumps(results,indent=2),'utf8');print(results)
if __name__=='__main__':main()
