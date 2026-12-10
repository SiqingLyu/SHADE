"""Figure 3 and 4 groups, joint strata and prespecified spatial inference."""
from national_final import *
from pyproj import Transformer
import runpy
def main():
    z=np.load(OUT/'qa/final_cells.npz')
    dr,urban,admin,density,relief,di,area,lon,lat=[z[k] for k in ['dr_physical','gub','admin','density','relief','group','area','lon','lat']]
    b,t=z['building_loss'],z['terrain_loss']
    # Use direct independently integrated loss for dominance, as in native Building_more and Mountain_more.
    # Remove only arithmetic noise from differencing unshaded and sunlit energy (~machine precision).
    b0=np.where(np.abs(b)<1e-7,0,b)
    code=np.where(b0>t,1,np.where(t>b0,2,0))
    table('Fig3a_dominance',[dict(dominance=k,cells=(code==j).sum(),pct_of_classified=(100*(code==j).sum()/(code>0).sum()) if j else np.nan) for j,k in enumerate(['tie','building','terrain'])])
    comp=np.column_stack([z[k] for k in ['temporal','terrain','interaction']])
    bins=[]
    ref=pd.read_csv(usedfile(Path('__ROOT_GRID_ARCHIVE__/V100_joint_v4/annual/Fig3_eight_bins_v2_v4.csv')))
    for r in ref.sort_values('DR_lower').itertuples():
        lo,hi=r.DR_lower,r.DR_upper
        m=(dr>=lo)&((dr<=hi) if hi==40 else (dr<hi))&(dr!=0)
        means=comp[m].mean(0);shares=100*abs(means)/abs(means).sum()
        bins.append(dict(lower=lo,upper=hi,cells=m.sum(),total_mean_DR=dr[m].mean(),**dict(zip(['temporal_mean','terrain_mean','interaction_mean'],means)),**dict(zip(['temporal_share','terrain_share','interaction_share'],shares)),old_cells=r.n_v4,old_temporal_share=r.temporal_v4,old_terrain_share=r.terrain_v4,old_interaction_share=r.interaction_v4))
    table('Fig3_eight_bins',bins)
    ri=np.searchsorted([100,200,300,400],relief,side='right')
    subset=~urban&(t>0)
    base=ROOT/'national_density_relief_groups/v10_unified_full_DR_20261029'
    with rasterio.open(usedfile(base/'source_rasters/near_mountain.tif')) as f,rasterio.open(BASE/'grids/roof_m2.tif') as refgrid:
        assert (f.shape,f.transform,f.crs)==(refgrid.shape,refgrid.transform,refgrid.crs)
        near=f.read(1)[z['row'],z['col']]
    assert np.isin(near[subset],[0,1]).all()
    # Municipality-level codes can contain a municipal district and county partition (e.g. Chongqing).
    city=admin.copy()
    for prefix in [11,12,31,50]:
        city[admin//10000==prefix]=prefix*10000+100
    ids=np.flatnonzero(urban&(city>0)); f=pd.DataFrame(dict(city=city[ids],density=density[ids]))
    cuts=f.groupby('city').density.quantile(.7)
    core=np.zeros(len(dr),int);core[ids]=1+(density[ids]>=cuts.loc[city[ids]].values).astype(int)
    table('Fig4_core_city_thresholds',cuts.rename('density_p70').reset_index())
    inputs=[('density',np.where(urban,di+1,0)),('terrain',np.where(subset,ri+1,0)),('urban_binary',core),('terrain_binary',np.where(subset,1+near.astype(int),0)),('Fig3a',code)]
    groupstats=[];xy=np.floor(lon*10+1e-9).astype('int64')+10000*np.floor(lat*10+1e-9).astype('int64')
    for name,groups in inputs:
        valid=groups>0;nclass=int(groups.max())
        for j in range(1,nclass+1):
            mask=groups==j;v=dr[mask]/100;w=area[mask]
            q1,median,q3=np.quantile(v,[.25,.5,.75])
            groupstats.append(dict(indicator=name,code=j,n=mask.sum(),mean=v.mean(),median=median,p25=q1,p75=q3,positive_share=(v>0).mean(),negative_share=(v<0).mean(),geographic_area_km2=w.sum()/1e6,area_share_percent=100*w.sum()/area[valid].sum(),area_weighted_mean=np.average(v,weights=w)))
        if name not in ['density','terrain','Fig3a']:continue
        ids,pos=np.unique(xy[valid],return_inverse=True)
        flat=pos*nclass+groups[valid]-1
        n=np.bincount(flat,minlength=len(ids)*nclass).reshape(-1,nclass)
        a=np.bincount(flat,weights=area[valid]/1e6,minlength=n.size).reshape(n.shape)
        majority=(n if name=='Fig3a' else a).argmax(1)+1
        df=dict(ix=ids%10000,iy=ids//10000,longitude=(ids%10000+.5)/10,latitude=(ids//10000+.5)/10,dominant_class=majority,valid_pixel_count=n.sum(1),valid_area_km2=a.sum(1))
        for i in range(nclass):df[f'n_{i+1}']=n[:,i];df[f'area_{i+1}_km2']=a[:,i]
        table('map_'+name,df)
    table('Fig4_statistics',groupstats)
    edges=np.r_[0,pd.read_csv(SC/'urban_density_cutpoints.csv').upper.values]
    ref=usedfile(ROOT/'Four_layer_urban_density_relief_0_500/prepare_groups.py')
    src=ref.read_text(encoding='utf8')
    src=src[src.index('ids = ri*5+di'):src.index('density_dr_error =') if 'density_dr_error =' in src else src.index('density_dr_error=')] if 'density_dr_error' in src and ('density_dr_error =' in src or 'density_dr_error=' in src) else src[src.index('ids = ri*5+di'):]
    # Outputs through Group_edges.csv precede the original archived-result assertions.
    end=src.index("edge_records).to_csv")
    src=src[:src.index('\n',end)]
    ns=dict(np=np,pd=pd,N=len(dr),total=dr,di=di,ri=ri,de=edges,re=np.linspace(0,500,6),signed=comp,OUT=OUT,GROUP_NAMES={'density':['very sparse','sparse','normal','dense','very dense'],'relief':['very flat','flat','normal','rugged','very rugged']})
    src=src.replace("closed_round(100*axis_counts/N, decimals=1 if axis == 'density' else 3)", 'np.floor(1000*axis_counts/N+.5)/10')
    exec(compile(src,str(ref),'exec'),ns)
    # Use the archived inference implementation, passing just the corrected native group memberships.
    script=usedfile(ROOT/'spatial_inference/spatial_tests.py')
    recipe=script.read_text(encoding='utf8')
    dest=SC/'block_tests';dest.mkdir(exist_ok=True)
    X,Y=Transformer.from_crs('EPSG:4326','EPSG:6933',always_xy=True).transform(lon,lat)
    def extract(kind,binary):
        g=dict(inputs)[('urban_binary' if kind=='density' else 'terrain_binary') if binary else kind]
        m=np.isin(g,[1,2] if binary else [1,5])
        return pd.DataFrame(dict(x=X[m],y=Y[m],group=g[m],DR_percent=dr[m]))
    env=dict(np=np,pd=pd,extract=extract,OUT=dest)
    exec(recipe[recipe.index('from scipy.stats'):recipe.index('ROOT=Path')],env)
    exec(recipe[recipe.index('tests=['):recipe.index("(OUT/'analysis_protocol.json'")],env)
    (OUT/'qa/strata_inputs.json').write_text(json.dumps(sorted(used),ensure_ascii=False),encoding='utf8')
if __name__=='__main__':main()
