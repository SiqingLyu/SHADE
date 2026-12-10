"""Georeferenced rectangular AOIs and matching terrain-only inset rasters."""
from pathlib import Path
import importlib.util,sys,json,hashlib
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.warp import reproject,Resampling
from rasterio.transform import from_bounds
from shapely.geometry import box
from shapely.ops import nearest_points,unary_union
from matplotlib.patches import Rectangle
from pyproj import Transformer
from shapely.ops import transform as project_geometry

sys.stdout.reconfigure(encoding='utf-8');sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;ROOT=Path('__ROOT_PROJECT__')
CODE=OUT/'code'
spec=importlib.util.spec_from_file_location('sanitized_plot_loader',OUT/'plot_loader.py')
loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
sys.path.insert(0,str(CODE))
common=loader.load('common',CODE/'common.py')
dm=loader.load('draw_map_editable',CODE/'draw_map_editable.py')
pa=loader.load('ppt_annotations',CODE/'ppt_annotations.py')
original_annotations=pa.annotations
records=[];geometries=[]
REGIONAL_WINDOWS={
    114:dict(bounds=[102,27.5,110.2,33.4],
        source_bounds=[[102,28,110,33],[102.5,27+40/60,110,32+40/60]],
        sources=['https://cjournal.hep.com.cn/1005-3409/CN/PDF/10.13869/j.cnki.rswc.2026.01.019',
                 'https://www.sciengine.com/doi/pdfView/E8819179C188432E8C2524616F1EACE4']),
    113:dict(bounds=[114,32,121,40],source_bounds=[[114,32,121,40]],
        sources=['https://igsnrr.cas.cn/cbkx/kpyd/zgdl/cndm/202009/t20200910_5692360.html'])
}
project=Transformer.from_crs(4326,dm.CRS,always_xy=True)

def geographic_window(bounds):
    # Densify before projection so curved latitude/longitude edges are included.
    return project_geometry(project.transform,box(*bounds).segmentize(.005))

def annotations(fig,origin_x=96,origin_y=6.5):
    original_annotations(fig,origin_x,origin_y)
    mapax=fig.axes[0];annot=fig.axes[-1]
    assert len(annot.images)==3
    fig.canvas.draw()
    pairs=[(115,116,118,'TianShan Mt.'),(114,119,120,'Sichuan Basin'),(113,122,123,'Northern Plain')]
    terrain=CODE.parent/'source_data/World_Hillshade_Albers_RGB.tif'
    country_boundary=unary_union(gpd.read_file(CODE.parent/'source_data/country.geojson').to_crs(dm.CRS).geometry).boundary
    for highlight,image_id,leader_id,label in pairs:
        ellipse=next(p for p in annot.patches if p.get_gid()==f'a_highlight_ellipse_{highlight}')
        image=next(im for im in annot.images if im.get_gid()==f'a_terrain_inset_{image_id}')
        leader=next(line for line in annot.lines if line.get_gid()==f'a_inset_leader_{leader_id}')
        ix0,ix1,iy1,iy0=map(float,image.get_extent())
        original_inset_rect=[ix0,iy0,ix1-ix0,iy1-iy0]
        if highlight in REGIONAL_WINDOWS:
            region=REGIONAL_WINDOWS[highlight]
            x0,y0,x1,y1=geographic_window(region['bounds']).bounds
            # Small cartographic margin; never enlarge the AOI for an inset slot.
            extent=[x0-5000,y0-5000,x1+5000,y1+5000]
            w,h=extent[2]-extent[0],extent[3]-extent[1]
            # Fit the true projected aspect INSIDE the old inset slot, keeping its
            # centre and top edge. Native editable labels retain their positions.
            slotw,sloth=ix1-ix0,iy1-iy0
            neww=min(slotw,sloth*w/h);newh=neww*h/w
            ix0+=(slotw-neww)/2;ix1=ix0+neww;iy1=iy0+newh
            image.set_extent([ix0,ix1,iy1,iy0])
            border=next(p for p in annot.patches if p.get_gid()==f'a_terrain_inset_frame_{image_id}')
            border.set_bounds(ix0,iy0,neww,newh)
        else:
            # Preserve the third region exactly as in the previous version.
            previous=json.loads((ROOT/'figures_v10/qa/Figure2_geographic_matching.json').read_text(encoding='utf-8'))
            extent=next(r['inset_raster_extent'] for r in previous['regions'] if r['highlight_id']==highlight)
            w,h=extent[2]-extent[0],extent[3]-extent[1]
        cols=max(2,round((ix1-ix0)/25.4*500));rows=max(2,round((iy1-iy0)/25.4*500))
        raster=np.full((3,rows,cols),255,dtype='uint8')
        target_transform=from_bounds(*extent,cols,rows)
        with rasterio.open(terrain) as src:
            for k in range(3):
                reproject(rasterio.band(src,k+1),raster[k],src_transform=src.transform,src_crs=src.crs,
                    dst_transform=target_transform,dst_crs=dm.CRS,dst_nodata=255,resampling=Resampling.bilinear)
        image.set_data(np.moveaxis(raster,0,-1))
        common.Image.fromarray(np.moveaxis(raster,0,-1)).save(OUT/'source_data'/f'terrain_{highlight}.png')
        def coastline(geom):
            if geom.is_empty:return
            if geom.geom_type in ['LineString','LinearRing']:
                xy=np.asarray(geom.coords)
                xx=ix0+(xy[:,0]-extent[0])/w*(ix1-ix0)
                yy=iy1-(xy[:,1]-extent[1])/h*(iy1-iy0)
                annot.plot(xx,yy,c='#737671',lw=.35,zorder=11.5,gid=f'a_inset_coastline_{highlight}')
            elif hasattr(geom,'geoms'):
                for child in geom.geoms:coastline(child)
        coastline(country_boundary.intersection(box(*extent)))
        # Transform the same projected corners back to the annotation plane.
        display=mapax.transData.transform([[extent[0],extent[1]],[extent[2],extent[3]]])
        corners=annot.transData.inverted().transform(display)
        ax0,ay0=corners.min(axis=0);ax1,ay1=corners.max(axis=0)
        rectangle=Rectangle((ax0,ay0),ax1-ax0,ay1-ay0,fc='none',ec='#262B2D',lw=.65,
            ls=(0,(5,3)),zorder=12,gid=f'a_highlight_rectangle_{highlight}')
        annot.add_patch(rectangle);ellipse.remove()
        aoi_mm=box(ax0,ay0,ax1,ay1);inset_mm=box(ix0,iy0,ix1,iy1)
        assert aoi_mm.disjoint(inset_mm)
        start,end=nearest_points(aoi_mm.boundary,inset_mm.boundary)
        leader.set_data([start.x,end.x],[start.y,end.y])
        assert aoi_mm.boundary.distance(start)<1e-9 and inset_mm.boundary.distance(end)<1e-9
        # Invert the displayed rectangle independently to verify exact matching.
        db=rectangle.get_patch_transform().transform([[0,0],[1,1]])
        actual=mapax.transData.inverted().transform(annot.transData.transform(db))
        drawn_extent=[actual[:,0].min(),actual[:,1].min(),actual[:,0].max(),actual[:,1].max()]
        error=float(np.max(np.abs(np.array(drawn_extent)-extent)))
        assert error<1e-6,error
        record=dict(label=label,highlight_id=highlight,inset_id=image_id,
            projected_crs=dm.CRS,rectangle_extent=drawn_extent,inset_raster_extent=extent,
            max_extent_difference_m=error,inset_pixel_dimensions=[cols,rows],
            leader_endpoints_on_frame_boundaries=True,
            original_inset_rectangle_mm=original_inset_rect,
            inset_rectangle_mm=[ix0,iy0,ix1-ix0,iy1-iy0],
            projected_terrain_aspect_preserved=abs((ix1-ix0)/(iy1-iy0)-w/h)<1e-10,
            leader_endpoints_mm=[[start.x,start.y],[end.x,end.y]],
            annotation_rectangle_mm=[ax0,ay0,ax1-ax0,ay1-ay0])
        if highlight in REGIONAL_WINDOWS:
            source_windows=[geographic_window(b) for b in REGIONAL_WINDOWS[highlight]['source_bounds']]
            record.update(geographic_context_window_WGS84=REGIONAL_WINDOWS[highlight]['bounds'],
                source_coordinate_envelopes_WGS84=REGIONAL_WINDOWS[highlight]['source_bounds'],
                source_coordinate_envelopes_fully_covered=all(box(*extent).covers(g) for g in source_windows),
                geographic_sources=REGIONAL_WINDOWS[highlight]['sources'],
                note='Rectangular context window, not a digitized physiographic boundary.')
            assert record['source_coordinate_envelopes_fully_covered']
        records.append(record);geometries.append(box(*extent))
    fig.canvas.draw()
    assert not any((p.get_gid() or '').startswith('a_highlight_ellipse_') for p in annot.patches)
    assert len([p for p in annot.patches if (p.get_gid() or '').startswith('a_highlight_rectangle_')])==3
    for i,a in enumerate(geometries):
        for b in geometries[i+1:]:assert a.disjoint(b)

pa.annotations=annotations
raw=CODE.parent/'source_data/national_DR_original_0p1deg.tif'
before=hashlib.sha256(raw.read_bytes()).hexdigest()
m=loader.load('figure2_revision',CODE/'quick_log_colour_m30_p10_softened.py')
country=gpd.read_file(CODE.parent/'source_data/country.geojson')
loader.hatch_west(m.fig.axes[0],country,dm.CRS,2.9)
loader.textless(m.fig,OUT/'components/Figure2_map_textless.png',dpi=600)
m.fig.savefig(OUT/'previews/Figure2_map.png',dpi=600)
m.fig.savefig(OUT/'previews/Figure2_map.svg',dpi=600)
assert hashlib.sha256(raw.read_bytes()).hexdigest()==before
gdf=gpd.GeoDataFrame({'region':[r['label'] for r in records]},geometry=geometries,crs=dm.CRS)
gdf.to_file(OUT/'source_data/Figure2_AOI_projected.geojson',driver='GeoJSON')
gdf.geometry=gdf.geometry.segmentize(5000)
gdf.to_crs(4326).to_file(OUT/'source_data/Figure2_AOI_WGS84.geojson',driver='GeoJSON')
qa=dict(status='passed',rectangles=3,ellipses_remaining=0,source_DR_sha256=before,
    original_DR_values_unchanged=True,terrain_source='Original georeferenced World Hillshade raster',
    source_and_inset_share_one_extent=True,all_selection_rectangles_pairwise_disjoint=True,
    Sichuan_Northern_Plain_gap_m=geometries[1].distance(geometries[2]),
    Sichuan_Northern_Plain_gap_mm=box(*[records[1]['annotation_rectangle_mm'][0],records[1]['annotation_rectangle_mm'][1],
        records[1]['annotation_rectangle_mm'][0]+records[1]['annotation_rectangle_mm'][2],records[1]['annotation_rectangle_mm'][1]+records[1]['annotation_rectangle_mm'][3]]).distance(
        box(records[2]['annotation_rectangle_mm'][0],records[2]['annotation_rectangle_mm'][1],
        records[2]['annotation_rectangle_mm'][0]+records[2]['annotation_rectangle_mm'][2],records[2]['annotation_rectangle_mm'][1]+records[2]['annotation_rectangle_mm'][3])),
    regions=records)
(OUT/'qa/Figure2_geographic_matching.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(qa,ensure_ascii=False,indent=2))
