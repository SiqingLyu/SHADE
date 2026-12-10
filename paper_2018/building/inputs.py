"""Native DEM grid and nearest-neighbour CBRA preparation on padded WGS84 grids."""
from __future__ import annotations
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
import numpy as np
import rasterio
from rasterio.transform import Affine,from_origin,array_bounds,from_bounds as transform_from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import from_bounds,Window,transform as window_transform
from rasterio.warp import reproject
from common import atomic_json,atomic_tif,digest,file_fingerprint

DEM_RE=re.compile(r'^(?:DEM_)?(-?\d+(?:[p.]\d+)?)_(-?\d+(?:[p.]\d+)?)\.tiff?$',re.I)
BUILDING_RE=re.compile(r'^CBRA_NoS_(-?\d+(?:[p.]\d+)?)_(-?\d+(?:[p.]\d+)?)\.tiff?$',re.I)
LEGACY_SENTINELS=(-9999.,-32768.,32767.)

def intersects(a,b):return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]
def bounds_for_site(site,cfg):
    d=cfg['window_degrees']/2;lon=site['longitude'];lat=site['latitude']
    return (lon-d,lat-d,lon+d,lat+d)
def expand(bounds,padding):return (bounds[0]-padding,bounds[1]-padding,bounds[2]+padding,bounds[3]+padding)
def catalogue(roots,kind):
    pattern=BUILDING_RE if kind=='building' else DEM_RE
    result=[]
    for root in roots:
        root=Path(root)
        if not root.is_dir():raise FileNotFoundError('Input root missing: '+str(root))
        def fail(error):raise error
        for parent,dirs,files in os.walk(root,onerror=fail):
            dirs.sort()
            for name in sorted(files):
                match=pattern.fullmatch(name)
                if match:result.append(dict(path=str(Path(parent)/name),lon=float(match[1].lower().replace('p','.')),lat=float(match[2].lower().replace('p','.'))))
    if not result:raise ValueError(f'No {kind} inputs match the expected filename pattern.')
    seen={}
    for item in result:
        key=(item['lon'],item['lat'])
        if key in seen:raise ValueError(f'Duplicate {kind} tile {key}; choose a single resolution/year root: {seen[key]} versus {item["path"]}')
        seen[key]=item['path']
    return result

BUILDING_GEO_POLICY='filename_lower_left_0.5deg_north_up_EPSG4326_v2'

def source_geometry(src,kind):
    """Override CBRA georeferencing in memory; never modify source files/rows."""
    if kind=='building':
        match=BUILDING_RE.fullmatch(Path(src.name).name)
        if not match:raise ValueError('Cannot locate CBRA from filename: '+src.name)
        lon,lat=[float(v.lower().replace('p','.')) for v in match.groups()]
        if not -180<=lon<=179.5 or not -90<=lat<=89.5:raise ValueError('Invalid CBRA filename coordinates: '+src.name)
        bounds=(lon,lat,lon+.5,lat+.5)
        return rasterio.crs.CRS.from_epsg(4326),transform_from_bounds(*bounds,src.width,src.height),bounds,BUILDING_GEO_POLICY
    if src.crs!=rasterio.crs.CRS.from_epsg(4326) or src.transform.b or src.transform.d or src.transform.a<=0 or src.transform.e>=0:
        raise ValueError('DEM requires valid north-up EPSG:4326 source georeferencing: '+src.name)
    return src.crs,src.transform,tuple(src.bounds),'native_DEM_georeferencing'

def source_headers(index,bounds,kind,allow_empty=False):
    result=[]
    for item in index:
        nominal=(item['lon'],item['lat'],item['lon']+.5,item['lat']+.5) if kind=='building' else (item['lon']-.2,item['lat']-.2,item['lon']+.7,item['lat']+.7)
        if not intersects(nominal,bounds):continue
        with rasterio.open(item['path']) as src:
            crs,transform,effective_bounds,policy=source_geometry(src,kind)
            if intersects(effective_bounds,bounds):
                result.append(dict(item,bounds=list(effective_bounds),transform=list(transform),width=src.width,height=src.height,
                                   georeference_policy=policy,effective_crs=crs.to_string(),
                                   stored_crs=src.crs.to_string() if src.crs else None,stored_transform=list(src.transform),stored_bounds=list(src.bounds),
                                   dtype=src.dtypes[0],nodata=src.nodata if src.nodata is None or math.isfinite(src.nodata) else 'NaN'))
    if not result and not allow_empty:raise FileNotFoundError('No source tile intersects '+str(bounds))
    return result

def metres_per_degree(lat):
    x=math.radians(lat)
    return (111412.84*math.cos(x)-93.5*math.cos(3*x)+.118*math.cos(5*x),
            111132.92-559.82*math.cos(2*x)+1.175*math.cos(4*x)-.0023*math.cos(6*x))

def grid_spec(site,kind,headers,cfg):
    bbox=bounds_for_site(site,cfg);mx,my=metres_per_degree(site['latitude'])
    if kind=='building':
        reference=site.get('building_reference_grid')
        if reference:
            out=Affine(*reference['transform'][:6]);height,width=reference['shape']
            sx=out.a;sy=-out.e
            for source in headers:
                if Path(source['path']).name==site['building_filename'] and [source['height'],source['width']]!=reference['shape']:
                    raise ValueError('Central CBRA shape differs from frozen full-chain roof indices.')
        else:
            sx=cfg['building_resolution_m']/mx;sy=cfg['building_resolution_m']/my
            out=from_origin(bbox[0],bbox[3],sx,sy)
            width=math.ceil((bbox[2]-bbox[0])/sx);height=math.ceil((bbox[3]-bbox[1])/sy)
    else:
        anchor=Affine(*headers[0]['transform'][:6]);sx=anchor.a;sy=-anchor.e
        for source in headers:
            tr=Affine(*source['transform'][:6])
            if not np.allclose([tr.a,tr.e],[sx,-sy],rtol=1e-6,atol=1e-12):raise ValueError('DEM tiles have inconsistent native resolution.')
        win=from_bounds(*bbox,transform=anchor)
        r0=math.floor(win.row_off);c0=math.floor(win.col_off)
        height=math.ceil(win.row_off+win.height)-r0;width=math.ceil(win.col_off+win.width)-c0
        out=anchor*Affine.translation(c0,r0)
    padc=math.ceil(cfg['buffer_degrees_each_side']/sx);padr=math.ceil(cfg['buffer_degrees_each_side']/sy)
    sim=out*Affine.translation(-padc,-padr)
    shape=(height+2*padr,width+2*padc)
    if math.prod(shape)>cfg['max_simulation_pixels']:raise MemoryError(f'Padded grid too large: {shape}; no silent chunk/halo approximation is applied.')
    return dict(transform=list(sim),out_transform=list(out),shape=list(shape),crop=[padr,padr+height,padc,padc+width],
                dx=sx*mx,dy=sy*my,nominal_bounds=list(bbox),output_shape=[height,width])

def coverage_mask(headers,grid):
    h,w=grid['shape'];tr=Affine(*grid['transform'][:6]);sy=-tr.e;sx=tr.a
    covered=np.zeros((h,w),bool)
    for source in headers:
        x0,y0,x1,y1=source['bounds']
        r0=max(0,math.ceil((tr.f-y1)/sy-.5-1e-8));r1=min(h,math.ceil((tr.f-y0)/sy-.5-1e-8))
        c0=max(0,math.ceil((x0-tr.c)/sx-.5-1e-8));c1=min(w,math.ceil((x1-tr.c)/sx-.5-1e-8))
        covered[r0:r1,c0:c1]=True
    return covered

def prepare(task,cfg):
    grid=task['grid'];shape=tuple(grid['shape']);tr=Affine(*grid['transform'][:6]);r0,r1,c0,c1=grid['crop']
    sources=task['sources'];paths=[s['path'] for s in sources]
    if file_fingerprint(paths)!=task['input_fingerprint']:raise RuntimeError('Inputs/sidecar masks changed since planning; re-run plan.')
    covered=coverage_mask(sources,grid)
    zero_missing_buildings=task['product']=='building' and cfg.get('building_missing_tiles_as_zero',False)
    if not covered[r0:r1,c0:c1].all() and not zero_missing_buildings:raise FileNotFoundError('Source footprints do not cover the full output window; DEM missing tiles are not empty ground.')
    if not covered.all() and not (cfg['allow_missing_buffer'] or zero_missing_buildings):raise FileNotFoundError('Padded input is incomplete. Supply neighbours or explicitly enable allow_missing_buffer.')
    surface=np.full(shape,np.nan,np.float32)
    for source in sources:
        with rasterio.open(source['path']) as src:
            source_crs,source_transform,source_bounds,policy=source_geometry(src,task['product'])
            if not intersects(source_bounds,array_bounds(*shape,tr)):continue
            with WarpedVRT(src,src_crs=source_crs,src_transform=source_transform,
                           crs='EPSG:4326',transform=tr,width=shape[1],height=shape[0],
                           dtype='float32',nodata=float('nan'),resampling=Resampling.nearest,warp_mem_limit=128) as vrt:
                masked=vrt.read(1,masked=True)
                a=np.asarray(masked.filled(np.nan),np.float32)
                invalid=np.ma.getmaskarray(masked)|~np.isfinite(a)
                # A nodata-aware WarpedVRT can ignore an explicit GDAL .msk.
                # Independently warp the true source mask and intersect BOTH rules.
                # Only the required source window is read; heights are never fully loaded.
                sw=from_bounds(*array_bounds(*shape,tr),transform=source_transform)
                sr0=max(0,math.floor(sw.row_off));sc0=max(0,math.floor(sw.col_off))
                sr1=min(src.height,math.ceil(sw.row_off+sw.height));sc1=min(src.width,math.ceil(sw.col_off+sw.width))
                source_window=Window(sc0,sr0,sc1-sc0,sr1-sr0)
                native_mask=src.read_masks(1,window=source_window)
                target_mask=np.zeros(shape,np.uint8)
                reproject(native_mask,target_mask,src_transform=window_transform(source_window,source_transform),src_crs=source_crs,
                          dst_transform=tr,dst_crs='EPSG:4326',resampling=Resampling.nearest,num_threads=1)
                invalid|=target_mask==0
                del native_mask,target_mask
                if src.nodata is not None and math.isfinite(src.nodata):invalid|=a==src.nodata
                if task['product']=='terrain':
                    for sentinel in LEGACY_SENTINELS:invalid|=a==sentinel
                a[invalid]=np.nan
                if task['product']=='building':
                    a[a<0]=np.nan
                    a*=np.float32(cfg['floor_height_m'])
                    np.fmax(surface,a,out=surface)
                else:
                    take=np.isnan(surface)&np.isfinite(a);surface[take]=a[take]
    original_valid=np.isfinite(surface)
    if task['product']=='terrain' and not original_valid.any():raise ValueError('ALL_NODATA_TERRAIN: no production, rather than fabricated zero DEM.')
    if task['product']=='terrain' and original_valid.any():
        lo=float(np.nanmin(surface));hi=float(np.nanmax(surface))
        if lo<cfg['dem_plausible_min_m'] or hi>cfg['dem_plausible_max_m']:raise ValueError(f'Implausible DEM {lo}..{hi}m; inspect/recover the source instead of silently clipping.')
    surface[~original_valid]=0
    height_qa={}
    if task['product']=='building':
        cap=cfg['building_height_cap_m']
        if cap!=255 or cfg['floor_height_m']!=3:
            raise ValueError('This production requires 3 m per storey and a 255 m height cap.')
        if any(np.dtype(s['dtype']).kind not in 'iu' for s in sources):
            raise ValueError('Expected integer floor counts for uint8 metre heights.')
        height_qa=dict(max_uncapped_height_m=float(surface.max()),
                       capped_center_pixels=int(np.count_nonzero(surface[r0:r1,c0:c1]>cap)),
                       capped_padded_pixels=int(np.count_nonzero(surface>cap)))
        # Clamp metre heights before narrowing, so 86 floors become 255 m, never 2 m.
        np.minimum(surface,cap,out=surface)
        surface=surface.astype(np.uint8)
    center=np.ascontiguousarray(surface[r0:r1,c0:c1])
    primary=(center>0) if task['product']=='building' else np.ascontiguousarray(original_valid[r0:r1,c0:c1])
    qa=dict(product=task['product'],site=task['site']['id'],shape=list(shape),output_shape=grid['output_shape'],
            input_fingerprint=task['input_fingerprint'],source_files=paths,
            source_georeferencing=BUILDING_GEO_POLICY if task['product']=='building' else 'native_DEM_georeferencing',
            missing_source_policy='user_assumption_missing_CBRA_file_equals_zero_floors' if zero_missing_buildings else 'strict_source_coverage',
            output_source_coverage_fraction=float(covered[r0:r1,c0:c1].mean()),
            missing_file_zero_center_pixels=int((~covered[r0:r1,c0:c1]).sum()) if zero_missing_buildings else 0,
            original_valid_center_fraction=float(original_valid[r0:r1,c0:c1].mean()),primary_pixels=int(primary.sum()),
            zero_filled_fraction=float((~original_valid).mean()),buffer_file_coverage_fraction=float(covered.mean()),
            max_height_m=float(surface.max()),min_height_m=float(surface.min()),
            receiver_policy='Invalid height pixels become 0m receivers; primary terrain validation excludes originally invalid DEM pixels.',
            height_conversion='min(floors * 3 m, 255 m), uint8 on GPU' if task['product']=='building' else 'native DEM metres; nearest only for exact grid mosaic',
            **height_qa)
    context_m=min(r0*grid['dy'],c0*grid['dx'])
    bound=float(surface.max()-surface.min())/math.tan(math.radians(cfg['min_solar_elevation_deg'])) if cfg['min_solar_elevation_deg']>0 else None
    qa.update(minimum_context_m=context_m,conservative_shadow_length_bound_m=bound,
              finite_buffer_warning=bound is None or bound>context_m,
              buffer_note='Finite 0.1-degree context is recorded, not an infinite-horizon terrain guarantee. Increase buffer in a new configuration if needed.')
    surface-=np.min(surface)
    surface=np.ascontiguousarray(surface);surface.setflags(write=False)
    peak=np.float32(surface.max());h,w=surface.shape
    prepared=SimpleNamespace(surface=surface,valid=np.ones(shape,bool),chunks=[(0,h,0,w,0,0,surface,peak)],dx=grid['dx'],dy=grid['dy'],
                             native_shape=tuple(grid['output_shape']),native_valid_center=np.ones(tuple(grid['output_shape']),bool),
                             crop=tuple(grid['crop']),center_height=center,primary=primary,original_valid_center=np.ascontiguousarray(original_valid[r0:r1,c0:c1]),metadata=qa)
    content_hash=__import__('hashlib').sha256(surface.view(np.uint8)).hexdigest()
    mask_hash=__import__('hashlib').sha256(primary.view(np.uint8)).hexdigest()
    prepared.content_hash=digest([content_hash,mask_hash,qa,grid])
    if file_fingerprint(paths)!=task['input_fingerprint']:raise RuntimeError('Inputs changed during preparation.')
    return prepared
