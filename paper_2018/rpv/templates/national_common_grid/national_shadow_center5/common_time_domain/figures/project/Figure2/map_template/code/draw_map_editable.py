"""Original raw-data map image layers, top/left degree labels and matching colourbar."""
from common import *
import rasterio,geopandas as gpd,pyproj
from shapely.geometry import box,LineString
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_bounds
from matplotlib.patches import Rectangle

CRS='+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +datum=WGS84 +units=m +no_defs'
META=json.loads((ROOT/'build/raw_DR_render_provenance.json').read_text(encoding='utf-8'))
EXT=META['target_extent'];PROJ=pyproj.Transformer.from_crs(4326,CRS,always_xy=True)

def original_colour_lookup():
    # Recover the numeric-to-RGB transfer from co-registered native cell centres.
    # This is a presentation LUT; no scientific value is transformed or inferred.
    t=pd.read_csv(DATA/'renderer_DR_RGB_samples.csv')
    q=t.groupby(['R','G','B']).DR_pct.agg(['min','median','max','count']).sort_values('median').reset_index()
    xx=q['median'].to_numpy().copy();rgb=q[['R','G','B']].to_numpy()/255
    xx[0]=q.iloc[0]['max'];xx[-1]=q.iloc[-1]['min']
    def colours(value):return np.stack([np.interp(value,xx,rgb[:,k]) for k in range(3)],axis=-1)
    err=np.abs(colours(t.DR_pct.to_numpy())*255-t[['R','G','B']].to_numpy())
    q['lookup_DR_pct']=xx;q.to_csv(DATA/'original_renderer_colour_lookup.csv',index=False)
    (ROOT/'build/colour_lookup_QA.json').write_text(json.dumps(dict(
        recovery='Native raw-cell centres matched to original numeric-layer render, with original georeferencing',
        colour_values_only=True,n_matched_cells=len(t),n_palette_colours=len(q),
        median_abs_RGB_error_8bit=float(np.median(err)),p99_abs_RGB_error_8bit=float(np.quantile(err,.99)),
        low_saturation_DR_pct=float(xx[0]),high_saturation_DR_pct=float(xx[-1]),
        raw_values_unchanged=True),indent=2),encoding='utf-8')
    return colours

def continuous_colours(lo,hi=10,gamma=.55):
    # A continuous display-only power stretch increases separation near zero.
    cmap=LinearSegmentedColormap.from_list('continuous_DR',[
        (0,'#173E72'),(.23,'#7794B5'),(.43,'#D9DED2'),(.5,'#FFF5C9'),
        (.67,'#F1D1B7'),(.83,'#D99C9C'),(1,'#BE6380')],N=4096)
    def colours(values):
        x=np.clip(np.asarray(values,dtype=float),lo,hi)
        f=np.where(x<0,.5*(1-(np.maximum(-x,0)/(-lo))**gamma),
            .5+.5*(np.maximum(x,0)/hi)**gamma)
        return np.asarray(cmap(f))[...,:3]
    return colours

def map_frame(fig,x,y,w,h,colours,coordinates=False):
    fw,fh=fig.get_size_inches()*25.4
    ax=fig.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh]);ax.set_aspect('auto')
    extent=[EXT[0],EXT[2],EXT[1],EXT[3]]
    cols=1650;rows=round(cols*(EXT[3]-EXT[1])/(EXT[2]-EXT[0]))
    tr=from_bounds(*EXT,cols,rows);rgb=np.full((3,rows,cols),255,'uint8')
    with rasterio.open(DATA/'World_Hillshade_Albers_RGB.tif') as ds:
        for k in range(3):reproject(rasterio.band(ds,k+1),rgb[k],src_transform=ds.transform,src_crs=ds.crs,
            dst_transform=tr,dst_crs=CRS,dst_nodata=255,resampling=Resampling.bilinear)
    im=ax.imshow(np.moveaxis(rgb,0,-1),extent=extent,origin='upper',interpolation='bilinear',zorder=0)
    im.set_gid('a_hillshade_georeferenced_raster')
    boundary=box(*EXT).boundary;ticks=[]
    for kind,vals in [('lon',range(70,141,10)),('lat',range(0,51,10))]:
        for v in vals:
            xy=PROJ.transform(np.full(1600,v),np.linspace(-10,80,1600)) if kind=='lon' else PROJ.transform(np.linspace(35,180,1600),np.full(1600,v))
            ax.plot(*xy,color='#BFC1C3',lw=.3,ls=(0,(3,4)),zorder=1,gid=f'a_graticule_{kind}_{v}')
            p=LineString(np.c_[xy[0],xy[1]]).intersection(boundary)
            for pt in (list(p.geoms) if hasattr(p,'geoms') else [p]):
                if pt.geom_type!='Point':continue
                # A meridian may intersect a side wall. That intersection is not a latitude tick.
                top=kind=='lon' and abs(pt.y-EXT[3])<1
                left=kind=='lat' and abs(pt.x-EXT[0])<1
                if not(top or left):continue
                if top:
                    dy=(EXT[3]-EXT[1])/h*.65
                    ax.plot([pt.x,pt.x],[pt.y,pt.y+dy],lw=.5,color='black',clip_on=False,gid=f'a_top_longitude_tick_{v}')
                    if coordinates:
                        ax.annotate(f'{v}°E',xy=(pt.x,pt.y),xytext=(0,3.8),textcoords='offset points',
                            ha='center',va='bottom',fontsize=6.5,linespacing=.97,annotation_clip=False,gid=f'a_longitude_DMS_{v}')
                if left:
                    dx=(EXT[2]-EXT[0])/w*.65
                    ax.plot([pt.x-dx,pt.x],[pt.y,pt.y],lw=.5,color='black',clip_on=False,gid=f'a_left_latitude_tick_{v}')
                    if coordinates:
                        ax.annotate(f'{v}°N' if v else '0°',xy=(pt.x,pt.y),xytext=(-3.8,0),textcoords='offset points',
                            ha='right',va='center',fontsize=6.5,linespacing=.97,annotation_clip=False,gid=f'a_latitude_DMS_{v}')
                ticks.append(dict(kind=kind,value=v,edge='top' if top else 'left',x=pt.x,y=pt.y))
    # Reproject raw numeric DR and apply the same continuous transfer as the colourbar.
    with rasterio.open(DATA/'national_DR_original_0p1deg.tif') as ds:
        raw=ds.read(1,masked=True);native_cell_count=int(raw.count());dr=np.full((rows,cols),np.nan,'float32')
        reproject(-100*raw.filled(np.nan),dr,src_transform=ds.transform,src_crs=ds.crs,src_nodata=np.nan,
            dst_transform=tr,dst_crs=CRS,dst_nodata=np.nan,resampling=Resampling.nearest)
    rgba=np.dstack([colours(dr),np.isfinite(dr).astype(float)])
    data_image=ax.imshow(rgba,extent=extent,origin='upper',
        interpolation='nearest',zorder=2)
    data_image.set_gid('a_DR_raw_numeric_raster_with_continuous_colours')
    country=gpd.read_file(DATA/'country.geojson').to_crs(CRS)
    country.plot(ax=ax,fc='none',ec='#747671',lw=.85,zorder=3)
    ax.collections[-1].set_gid('a_country_boundary_vector')
    pieces=country.explode(index_parts=False);small=pieces[pieces.area<1e9]
    if len(small):
        small.plot(ax=ax,fc='#747671',ec='none',zorder=1.5);ax.collections[-1].set_gid('a_small_island_land_vector')
    for name,lw,color in [('south_sea_islands',.4,'#747671'),('south_sea_lines',.6,'#A4A6A4')]:
        gpd.read_file(DATA/f'{name}.geojson').to_crs(CRS).plot(ax=ax,fc=color if name=='south_sea_islands' else 'none',ec=color,lw=lw,zorder=3)
        ax.collections[-1].set_gid('a_'+name+'_vector')
    ax.set_xlim(EXT[0],EXT[2]);ax.set_ylim(EXT[1],EXT[3]);ax.set_xticks([]);ax.set_yticks([]);ax.set_aspect('auto')
    for sp in ax.spines.values():sp.set_visible(True);sp.set_color('black');sp.set_linewidth(.6)
    credits=('Basemap: Esri World Hillshade. Sources: Esri, Vantor, Airbus DS, USGS, NGA,\n'
        'NASA, CGIAR, N Robinson, NCEAS, NLS, OS, NMA, Geodatastyrelsen, Rijkswaterstaat,\n'
        'GSA, Geoland, FEMA, Intermap, and the GIS user community')
    # Wrap by measured glyph width so both font variants fit the same fixed map frame.
    from matplotlib.font_manager import FontProperties
    fp=FontProperties(family=FONT,size=6);renderer=fig.canvas.get_renderer()
    lines=[];line='';limit=(w-2.5)/25.4*fig.dpi
    for word in credits.replace('\n',' ').split():
        candidate=(line+' '+word).strip()
        if line and renderer.get_text_width_height_descent(candidate,fp,False)[0]>limit:
            lines.append(line);line=word
        else:line=candidate
    lines.append(line);credits='\n'.join(lines)
    ax.text(.986,.004,credits,transform=ax.transAxes,ha='right',va='bottom',fontsize=6,
        color='#555B5C',linespacing=1.07,zorder=6,bbox=dict(fc='white',ec='none',alpha=.91,pad=1),gid='a_basemap_source_text')
    (ROOT/'build/map_ticks.json').write_text(json.dumps(ticks,indent=2),encoding='utf-8')
    (ROOT/'build/map_native_cells.json').write_text(json.dumps(dict(count=native_cell_count,
        vector_cell_paths=False,image_layer='Raw numeric DR raster, continuous colour mapping; image output',
        sign='DR_pct = -100 * original legacy raw fraction',
        source_resolution_deg=.1,old_finished_figure_pixels_used=False),indent=2),encoding='utf-8')
    return ax

def colourbar(fig,colours,x,y,w,h,lo=-30,hi=10):
    fw,fh=fig.get_size_inches()*25.4
    ax=fig.add_axes([x/fw,1-(y+h)/fh,w/fw,h/fh])
    rgb=np.repeat(colours(np.linspace(lo,hi,2048))[None,:,:],48,axis=0)
    im=ax.imshow(rgb,extent=[lo,hi,0,1],origin='lower',aspect='auto',interpolation='nearest')
    im.set_gid('a_colourbar_continuous_gradient_image')
    ax.set_xlim(lo,hi);ax.set_ylim(0,1);ax.set_yticks([])
    ticks=[-30,-20,-10,0,10] if lo==-30 else [-10,-5,0,5,10]
    ax.set_xticks(ticks,[f'{v}%'.replace('-','−') for v in ticks]);ax.tick_params(axis='x',length=1.6,pad=1.3,labelsize=6.5)
    from matplotlib.patches import Polygon
    span=hi-lo
    if lo==-10:ax.add_patch(Polygon([[lo,0],[lo,1],[lo-.012*span,.5]],fc=colours(lo),ec='none',clip_on=False))
    ax.add_patch(Polygon([[hi,0],[hi,1],[hi+.012*span,.5]],fc=colours(hi),ec='none',clip_on=False))
    for sp in ax.spines.values():sp.set_linewidth(.45);sp.set_color('#62666A')
    ax.set_title('DR',fontsize=7,pad=2.2)
    # Same interpretation labels, underneath the existing PPT colourbar slot.
    zero=(0-lo)/(hi-lo)
    ax.text(zero/2,-2.4,'Underestimation',transform=ax.transAxes,ha='center',va='top',fontsize=6.5,clip_on=False,gid='a_underestimation_label')
    ax.text((1+zero)/2,-2.4,'Overestimation',transform=ax.transAxes,ha='center',va='top',fontsize=6.5,clip_on=False,gid='a_overestimation_label')
    return ax

def national():
    for lo in [-30,-10]:national_variant(lo)

def national_variant(lo,only_main=False):
    colours=continuous_colours(lo);q=SLOTS['a'];w,h=q['width_mm'],q['height_mm']
    name=f'Figure2a_DR_m{abs(lo)}_p10'
    lx,ty,fw,fh=43/1750*w,61/2475*h,1684/1750*w,2352/2475*h
    # The map-only asset directly replaces the existing raw map image slot.
    if not only_main:
        fig,_,_=canvas('a');map_frame(fig,lx,ty,fw,fh,colours,coordinates=False)
        check_export(fig,'a',name+'_map_only_PPT_slot')
    # The assembled asset uses the same absolute map frame and colourbar positions.
    origin_x,origin_y=96,6.5;aw,ah=94.5,137.5
    slot=dict(x_mm=origin_x,y_mm=origin_y,width_mm=aw,height_mm=ah,crop={})
    fig=plt.figure(figsize=(aw/25.4,ah/25.4),dpi=240)
    map_frame(fig,q['x_mm']+lx-origin_x,q['y_mm']+ty-origin_y,fw,fh,colours,coordinates=True)
    colourbar(fig,colours,106.50038888888889-origin_x,132.93908333333334-origin_y,80.92747222222222,1.9657777777777778,lo=lo)
    from ppt_annotations import annotations
    annotations(fig,origin_x,origin_y)
    check_export(fig,None,name,slot=slot,transparent=True)
    # A separate colourbar can replace its native PPT objects without duplicating coordinates.
    if not only_main:
        fig=plt.figure(figsize=(90/25.4,15/25.4),dpi=240)
        colourbar(fig,colours,4.5,3.4,80.92747222222222,1.9657777777777778,lo=lo)
        check_export(fig,None,name+'_colourbar_separate')
    with rasterio.open(DATA/'national_DR_original_0p1deg.tif') as ds:values=-100*ds.read(1,masked=True).compressed()
    (ROOT/'build'/f'continuous_colour_m{abs(lo)}_p10.json').write_text(json.dumps(dict(
        DR='100*(static-dynamic)/dynamic',vmin_pct=lo,vmax_pct=10,gamma=.55,
        colour_transfer='negative: 0.5*(1-(-DR/(-vmin))^gamma); positive: 0.5+0.5*(DR/vmax)^gamma',
        same_transfer_for_map_and_colourbar=True,old_clipped_renderer_not_used=True,
        clipped_low_native_cells=int((values<lo).sum()),clipped_high_native_cells=int((values>10).sum()),
        extra_extent_triangles=True,numeric_data_unchanged=True),indent=2),encoding='utf-8')

if __name__=='__main__':national()
