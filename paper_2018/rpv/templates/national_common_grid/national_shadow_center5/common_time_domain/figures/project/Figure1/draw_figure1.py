"""Reproduce the revised two-row national maps and existing Beijing panels."""
from pathlib import Path
import argparse
import copy
import gc
import io
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import geopandas as gpd
import pyproj
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from shapely.geometry import LineString, box
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize, FuncNorm, to_hex
from matplotlib.patches import Rectangle, ConnectionPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from PIL import Image

ROOT = Path('__ROOT_FIGURE_INPUTS__\\Figure1_alignment_Beijing_final')
NAT = Path('__ROOT_PROJECT__\\national_common_grid\\national_shadow_center5\\common_time_domain\\figures\\project\\Figure1\\source_data\\national')
parser = argparse.ArgumentParser()
parser.add_argument('--preview', action='store_true')
args = parser.parse_args()
# The archived right-panel module uses its own command-line parser.
saved_argv = sys.argv
sys.argv = [str(Path(__file__))]
import right_panels as rp
sys.argv = saved_argv
from export_artwork import split_svg

CONTRACT = {
    'core_conclusion': 'Show national surface-shadow loss per roof area and by administrative region, alongside the existing Beijing spatial and temporal evidence.',
    'evidence_chain': {'a.1': 'Annual gridded loss per roof area; original 0.05-degree display product', 'a.2': '371 displayed administrative regions; Chongqing merged; slightly lighter mid-to-high colour positions and white-outlined leaders', 'b.1': 'Longitude-strip mean native-grid terrain relief and building density, with dual axes and PCHIP interpolation', 'b.2': 'Original annual and hourly curves; bright green A and charcoal B', 'b.3': 'Original paired scatter data and bin counts; grey density count scale and green relief count scale'},
    'archetype': 'asymmetric mixed-modality figure',
    'backend': 'python',
    'size_mm': [183, 141],
    'font': 'Times New Roman',
    'exports': ['500 dpi PNG', 'PDF', 'SVG with editable text and embedded artwork', 'individual components'],
    'palette': ['#EDF4FB', '#D6E5F4', '#B6CEE7', '#8BACD2', '#6089BA', '#3E6B9F', '#24527F', '#123858'],
    'palette_positions': [0,.10,.22,.34,.48,.64,.82,1],
    'normalization': {'a.1': [0, 100], 'a.2': [0, 35], 'type': 'piecewise linear interpolation through empirical quantile anchors',
        'quantile_positions': [0,.05,.10,.25,.50,.75,.90,.95,1],
        'values_above_maximum': 'saturated; indicated by extended colorbar',
        'colorbar_ticks': 'Actual physical values at their nonlinear colour positions'},
    'no_data': 'Hatched administrative polygons without positive annual no-shadow physical-potential raster support; original summed zero fields are preserved',
    'administrative_colour_positions':[0,.03,.066,.195,.441,.69,.81,.90,1],
    'site_colours':{'A':'#35A454','B':'#43494D'},
    'layout_refinements':{'hourly_inset_xlabel':'Hour (UTC), 15 Feb 2018',
        'profile_to_map_height_ratio':.5,'B_hourly_range_colour':'#7C8791','B_hourly_range_alpha':.36,
        'map_site_labels':'white outline; no background box; editable outlined SVG text',
        'scatter_A_label_position':'centred vertically beside each marker, within the axes'},
    'alignment_refinements':{'a2_bottom':'Complete map and colourbar component aligned with lowest b-panel labels',
        'DEM_colourbar_height_fraction_of_map':.88,
        'Beijing_locator':'No point or guide on a.1; horizontal white-outlined leader to a.2 label, then horizontal dashed guide to left edge of b frame'},
    'integrity': 'Original inputs preserved. Chongqing geometry is the union of source codes 500100 and 500200; its annual total is their sum. National total conserved. No national hillshade, terrain callout or terrain inset.',
    'review_risks': ['Gridded display product is not native 1-km data', 'Administrative data preserve the original boundary aggregation rather than a new zonal calculation', 'Right-panel hourly and daily definitions remain unchanged'],
}
(ROOT / 'figure_contract.json').write_text(json.dumps(CONTRACT, indent=2), encoding='utf-8')

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 6.5,
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'axes.linewidth': .5,
    'text.color': '#26333D', 'axes.labelcolor': '#26333D',
    'xtick.color': '#26333D', 'ytick.color': '#26333D',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'hatch.linewidth': .35})

CRS = pyproj.CRS.from_proj4('+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +datum=WGS84 +units=m +no_defs')
TR = pyproj.Transformer.from_crs(4326, CRS, always_xy=True)
EXT = [-3488703.746113354, 1353530.1997536006, 3620046.2538865195, 6249905.199753861]
GEOG = {k: gpd.read_file(NAT / (k + '.geojson')).to_crs(CRS)
        for k in ['country', 'world', 'south_sea_lines']}
ADMIN = gpd.read_file(NAT / 'loss_cities_total.shp').to_crs(CRS)
assert len(ADMIN) == 372 and ADMIN.physica574.notna().all()
assert ADMIN.physica574.min() >= 0
COVERAGE = pd.read_csv(NAT/'administrative_data_coverage.csv',dtype={'ct_adcode':str})
coverage = COVERAGE.set_index('ct_adcode')['positive_annual_potential_cells']
ADMIN['supported_cells'] = ADMIN.ct_adcode.astype(str).map(coverage)
assert ADMIN.supported_cells.notna().all()
SOURCE_ADMIN_COUNT=len(ADMIN)
SOURCE_ADMIN_TOTAL=float(ADMIN.physica574.sum())
chongqing=ADMIN.loc[ADMIN.ct_adcode.astype(str).isin(['500100','500200'])].copy()
assert len(chongqing)==2
chongqing_original_geometry=chongqing.geometry.union_all()
merged=chongqing.dissolve(aggfunc={'physica574':'sum','supported_cells':'sum'})
merged['ct_adcode']='500000'
merged['ct_name']='Chongqing'
merged['pr_adcode']='500000'
others=ADMIN.loc[~ADMIN.ct_adcode.astype(str).isin(['500100','500200'])]
ADMIN=gpd.GeoDataFrame(pd.concat([others,merged],ignore_index=True),crs=CRS)
assert len(ADMIN)==371
assert np.isclose(ADMIN.physica574.sum(),SOURCE_ADMIN_TOTAL,rtol=0,atol=1e-10)
assert merged.geometry.iloc[0].symmetric_difference(chongqing_original_geometry).area==0
merged[['ct_adcode','ct_name','physica574','supported_cells','geometry']].to_crs(4326).to_file(
    NAT/'chongqing_merged.geojson',driver='GeoJSON')
ADMIN[['ct_adcode','physica574','supported_cells']].to_csv(NAT/'display_administrative_values.csv',index=False)
merge_report={'source_codes':['500100','500200'],'display_code':'500000',
    'source_values_TWh_per_year':chongqing.physica574.tolist(),
    'merged_value_TWh_per_year':float(merged.physica574.iloc[0]),
    'source_administrative_count':SOURCE_ADMIN_COUNT,'display_administrative_count':len(ADMIN),
    'source_national_total_TWh_per_year':SOURCE_ADMIN_TOTAL,
    'display_national_total_TWh_per_year':float(ADMIN.physica574.sum()),
    'geometry_equals_union':True,'internal_boundary_removed':True}
(ROOT/'qa/chongqing_merge.json').write_text(json.dumps(merge_report,indent=2),encoding='utf-8')
ADMIN['no_data'] = ADMIN.supported_cells.eq(0)
ADMIN['display_loss'] = ADMIN.physica574.where(~ADMIN.no_data)
assert np.array_equal(ADMIN.no_data,ADMIN.supported_cells.eq(0))
assert ADMIN.loc[ADMIN.no_data,'physica574'].eq(0).all()
CMAP = LinearSegmentedColormap.from_list('light_to_deep_blue',
    list(zip(CONTRACT['palette_positions'],CONTRACT['palette'])), N=1024)
CMAP.set_bad((0, 0, 0, 0))

with rasterio.open(NAT / 'original_national_loss_per_roof_area_0p05deg.tif') as ds:
    LOSS_GEOG = ds.read(1, masked=True)
    SOURCE_TRANSFORM, SOURCE_CRS = ds.transform, ds.crs
    LOSS_GEOG_EXT = [ds.bounds.left, ds.bounds.right, ds.bounds.bottom, ds.bounds.top]
    shape = (1378, 2000)
    DISPLAY = np.full(shape, np.nan, dtype='float32')
    reproject(source=LOSS_GEOG.filled(np.nan), destination=DISPLAY,
        src_transform=ds.transform, src_crs=ds.crs, src_nodata=np.nan,
        dst_transform=from_bounds(*EXT, shape[1], shape[0]), dst_crs=CRS,
        dst_nodata=np.nan, resampling=Resampling.nearest)
DISPLAY = np.ma.masked_invalid(DISPLAY)

def quantile_norm(values, vmax, positions=None):
    values=np.asarray(values)
    values=values[np.isfinite(values)]
    quantiles=np.array([0,.05,.10,.25,.50,.75,.90,.95,1])
    fractions=quantiles if positions is None else np.array(positions)
    anchors=np.array({100: [0.0, 4.42841100692749, 5.907740354537964, 9.927278518676758, 17.85879898071289, 32.194193840026855, 59.55173683166504, 85.9490795135498, 100.0], 35: [0.0, 0.30802019960865307, 0.5692686346946532, 1.5446978470794681, 2.4949918238184505, 4.462339893846833, 8.267497701208407, 11.35794440563506, 35.0]}[vmax])
    assert np.all(np.diff(anchors)>0)
    def forward(x):
        return np.ma.array(np.interp(x,anchors,fractions),mask=np.ma.getmaskarray(x))
    def inverse(x):
        return np.ma.array(np.interp(x,fractions,anchors),mask=np.ma.getmaskarray(x))
    norm=FuncNorm((forward,inverse),vmin=0,vmax=vmax,clip=True)
    return norm,anchors,fractions

PIXEL_NORM, PIXEL_ANCHORS, FRACTIONS = quantile_norm(LOSS_GEOG.compressed(),100)
ADMIN_NORM, ADMIN_ANCHORS, ADMIN_POSITIONS = quantile_norm(ADMIN.display_loss.dropna().to_numpy(),35,
    positions=CONTRACT['administrative_colour_positions'])
mapping=[]
for panel,anchors,positions in [('a.1',PIXEL_ANCHORS,FRACTIONS),('a.2',ADMIN_ANCHORS,ADMIN_POSITIONS)]:
    for value,fraction in zip(anchors,positions):
        mapping.append({'panel':panel,'value':float(value),'colour_position':float(fraction),
            'colour_hex':to_hex(CMAP(fraction))})
for norm,vmax in [(PIXEL_NORM,100),(ADMIN_NORM,35)]:
    check=np.linspace(0,vmax,1001)
    assert np.all(np.diff(norm(check))>=0)
    assert np.allclose(norm.inverse(norm(check)),check,atol=1e-10)
pd.DataFrame(mapping).to_csv(ROOT/'source_data/colour_mapping_quantile_anchors.csv',index=False)
(ROOT/'qa/colour_mapping.json').write_text(json.dumps({'normalization':'empirical quantile anchors with linear interpolation',
    'map_and_colorbar_share_the_same_norm':True,'monotonicity_and_inverse_checks':'passed',
    'mapping':mapping},indent=2),encoding='utf-8')

def administrative_layer(ax, crs=None, linewidth=.15):
    data=ADMIN if crs is None else ADMIN.to_crs(crs)
    data.loc[~data.no_data].plot(ax=ax,column='display_loss',cmap=CMAP,norm=ADMIN_NORM,
        edgecolor='#8F9AA5',lw=linewidth,zorder=2)
    data.loc[data.no_data].plot(ax=ax,facecolor='white',edgecolor='#6D7987',
        lw=linewidth,hatch='//////',zorder=3)

def frame(ax):
    for sp in ax.spines.values():
        sp.set_color('#777B7C')
        sp.set_linewidth(.45)
    ax.set_xticks([])
    ax.set_yticks([])

def gridline(ax, lon=None, lat=None):
    if lon is not None:
        x, y = TR.transform(np.full(700, lon), np.linspace(-5, 75, 700))
    else:
        x, y = TR.transform(np.linspace(30, 180, 700), np.full(700, lat))
    ax.plot(x, y, color='#D3D6D7', lw=.30, ls=(0, (3, 3)), zorder=1)
    crossings = LineString(np.c_[x, y]).intersection(box(*EXT).boundary)
    points = list(crossings.geoms) if hasattr(crossings, 'geoms') else [crossings]
    for p in points:
        if p.geom_type != 'Point':
            continue
        if lon is not None and abs(p.y-EXT[3]) < 1:
            ax.annotate(f'{lon}°E', (p.x, p.y), xytext=(0, 2.4),
                textcoords='offset points', fontsize=5.6, ha='center', va='bottom', annotation_clip=False)
        if lat is not None and abs(p.x-EXT[0]) < 1:
            ax.annotate(f'{lat}°N', (p.x, p.y), xytext=(-2.2, 0),
                textcoords='offset points', fontsize=5.6, rotation=90,
                ha='right', va='center', annotation_clip=False)

def geographic_base(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_facecolor('#FCFCFC')
    GEOG['world'].plot(ax=ax, facecolor='#F6F6F5', edgecolor='#E3E4E4', lw=.20, zorder=0)
    for lon in range(60, 151, 10):
        gridline(ax, lon=lon)
    for lat in range(10, 51, 10):
        gridline(ax, lat=lat)
    ax.set_xlim(EXT[0], EXT[2])
    ax.set_ylim(EXT[1], EXT[3])
    ax.set_aspect('auto')
    frame(ax)
    return ax

def sea_inset(fig, rect, kind):
    x, y, w, h = rect
    ia = fig.add_axes([x + .810*w, y + .053*h, .158*w, .340*h])
    ia.set_facecolor('white')
    country = GEOG['country'].to_crs(4326)
    lines = GEOG['south_sea_lines'].to_crs(4326)
    world = GEOG['world'].to_crs(4326)
    world.plot(ax=ia, facecolor='#FAFAF9', edgecolor='#E2E3E3', lw=.18, zorder=0)
    if kind == 'pixel':
        ia.imshow(LOSS_GEOG, extent=LOSS_GEOG_EXT, cmap=CMAP, norm=PIXEL_NORM,
            origin='upper', interpolation='nearest', zorder=2)
    else:
        administrative_layer(ia,crs=4326,linewidth=.08)
    country.plot(ax=ia, facecolor='none', edgecolor='#777B7C', lw=.32, zorder=4)
    lines.plot(ax=ia, color='#777B7C', lw=.42, zorder=4)
    ia.set_xlim(106.1108, 123.5900)
    ia.set_ylim(1.0712, 27.2084)
    ia.set_aspect('auto')
    frame(ia)
    ia.set_zorder(20)
    return ia

def colourbar(fig, rect, vmax, ticks, label):
    ca = fig.add_axes(rect)
    norm=PIXEL_NORM if vmax==100 else ADMIN_NORM
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP),
        cax=ca, orientation='horizontal', extend='max', extendfrac=.018)
    cb.set_ticks(ticks,labels=[f'{t:g}' for t in ticks])
    cb.set_label(label, fontsize=6.5, labelpad=1.1)
    cb.ax.tick_params(labelsize=5.8, length=1.5, pad=1.5)
    cb.outline.set_linewidth(.4)
    return ca

LABELS = [
    ('654000', 'Ili Kazakh\nAutonomous Prefecture', (.135,.875), 'center'),
    ('230100', 'Harbin', (.875,.745), 'center'),
    ('110100', 'Beijing', (.875,.580), 'center'),
    ('310100', 'Shanghai', (.883,.452), 'center'),
    ('532900', 'Dali Bai\nAutonomous Prefecture', (.267,.200), 'center'),
    ('530100', 'Kunming', (.532,.100), 'center'),
]

def national(fig, rect, cbrect, kind):
    start = len(fig.axes)
    ax = geographic_base(fig, rect)
    if kind == 'pixel':
        ax.imshow(DISPLAY, extent=[EXT[0],EXT[2],EXT[1],EXT[3]], origin='upper', interpolation='nearest',
            cmap=CMAP, norm=PIXEL_NORM, zorder=2)
        vmax, ticks = 100, [0,5,10,20,40,100]
        label = 'Physical RPV loss per area (kWh m⁻² yr⁻¹)'
        panel = 'a.1'
    else:
        administrative_layer(ax)
        vmax, ticks = 35, [0,.5,1,2,5,10,35]
        label = 'Physical RPV total loss (TWh yr⁻¹)'
        panel = 'a.2'
    GEOG['country'].plot(ax=ax, facecolor='none', edgecolor='#727879', lw=.56, zorder=4)
    GEOG['south_sea_lines'].plot(ax=ax, color='#8C9395', lw=.45, zorder=4)
    ax.set_xlim(EXT[0], EXT[2])
    ax.set_ylim(EXT[1], EXT[3])
    ax.set_aspect('auto')
    frame(ax)
    ax.text(.028,.975,panel, transform=ax.transAxes, ha='left', va='top',
        fontsize=7.5, fontweight='bold', color='#17242B', zorder=30)
    if kind == 'admin':
        ax.legend(handles=[Patch(facecolor='white',edgecolor='#6D7987',hatch='//////',label='No data')],
            loc='lower left',bbox_to_anchor=(.016,.026),fontsize=5.8,
            handlelength=1.7,handleheight=1.0,frameon=True,facecolor='white',
            edgecolor='none',framealpha=.9,borderpad=.3)
        for code, title, loc, align in LABELS:
            geom = ADMIN.loc[ADMIN.ct_adcode.astype(str).eq(code),'geometry'].iloc[0]
            p = geom.representative_point()
            if code=='110100':
                loc=(loc[0],(p.y-EXT[1])/(EXT[3]-EXT[1]))
            annotation=ax.annotate(title, (p.x,p.y), xytext=loc, textcoords='axes fraction',
                fontsize=5.9, ha=align, va='center', color='#343A3D', zorder=12,
                linespacing=1.05, arrowprops=dict(arrowstyle='-', color='#8A9194', lw=.40,
                shrinkA=1.5, shrinkB=1.2),
                bbox=dict(facecolor='white',edgecolor='none',alpha=.65,pad=.4))
            annotation.arrow_patch.set_path_effects([pe.Stroke(linewidth=1.35,foreground='white'),pe.Normal()])
            if code=='110100':
                ax._beijing_annotation=annotation
    inset = sea_inset(fig, rect, kind)
    cb = colourbar(fig, cbrect, vmax, ticks, label)
    return ax, list(fig.axes[start:])

def style_right(fig):
    for text in fig.findobj(Text):
        text.set_fontsize(max(5.5,text.get_fontsize()*.61))
        text.set_fontfamily('Times New Roman')
    for ax in fig.axes:
        ax.tick_params(length=1.65, pad=1.8)
        ax.xaxis.labelpad *= .6
        ax.yaxis.labelpad *= .6
        for sp in ax.spines.values():
            sp.set_linewidth(sp.get_linewidth()*.64)
        for line in ax.lines:
            line.set_linewidth(line.get_linewidth()*.64)
            line.set_markersize(line.get_markersize()*.66)
        for coll in ax.collections:
            if hasattr(coll, 'get_sizes') and len(coll.get_sizes()):
                coll.set_sizes(coll.get_sizes()*.44)
    for artist in fig.artists:
        if hasattr(artist,'get_linewidth'):
            artist.set_linewidth(artist.get_linewidth()*.64)

def build():
    fig = plt.figure(figsize=(183/25.4,141/25.4), dpi=150)
    rp.CURRENT = copy.deepcopy(rp.VARIANTS[0])
    # configure only changes the existing Beijing rendering colours and reloads its unchanged tables.
    rp.configure(rp.CURRENT)
    boxb = [.486, 0, .495, 1]
    local = rp.draw_b_group(fig, boxb)
    right_axes = list(fig.axes)
    right_artists = list(fig.artists)
    right_legends = list(fig.legends)
    style_right(fig)
    # Rebuild legends at their final physical size, including handle spacing.
    for legend in list(fig.legends):
        legend.remove()
    rp.annual_legend(fig, (.971,.525), font=5.8)
    right_legends = list(fig.legends)
    from matplotlib.patches import Patch
    local.legend(handles=[Patch(facecolor='#72777A',edgecolor='none',label='Buildings')],
        loc='upper right',fontsize=5.8,frameon=True,facecolor='white',edgecolor='none',
        framealpha=.88,borderpad=.30,handlelength=1,handleheight=.7)
    # Full-width marginal profile remains aligned with the map below it.
    w = .427
    h = w*183/141*(EXT[3]-EXT[1])/(EXT[2]-EXT[0])
    top_rect = [.033,.940-h,w,h]
    bot_rect = [.033,.478-h,w,h]
    a1, group1 = national(fig, top_rect, [.033,.543,.427,.010], 'pixel')
    a2, group2 = national(fig, bot_rect, [.033,.077,.427,.010], 'admin')
    # Align the complete a.2 component, including its colourbar labels, with b.
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    right_bottom=min(a.get_tightbbox(renderer).y0 for a in right_axes)
    a2_bottom=min(a.get_tightbbox(renderer).y0 for a in group2)
    shift=(right_bottom-a2_bottom)/fig.bbox.height
    assert shift<0
    for ax in group2:
        position=ax.get_position(original=True)
        ax.set_position([position.x0,position.y0+shift,position.width,position.height])
    fig.canvas.draw()
    label=a2._beijing_annotation
    label_box=Text.get_window_extent(label,fig.canvas.get_renderer())
    box_fig=label_box.transformed(fig.transFigure.inverted())
    anchor_y=a2.transData.transform(label.xy)[1]/fig.bbox.height
    label_center_y=(label_box.y0+label_box.y1)/2/fig.bbox.height
    assert np.isclose(anchor_y,label_center_y,atol=1e-6)
    guide=Line2D([box_fig.x1+.003,.484],[anchor_y,anchor_y],transform=fig.transFigure,
        ls=(0,(4,3)),color='#6C7478',lw=.55,zorder=15,gid='guide_Beijing_label_to_b_frame')
    fig.add_artist(guide)
    fig._alignment_audit={'a2_shift_mm':shift*141,
        'a2_group_bottom_figure':min(a.get_tightbbox(fig.canvas.get_renderer()).y0 for a in group2)/fig.bbox.height,
        'b_group_bottom_figure':right_bottom/fig.bbox.height,
        'Beijing_horizontal_guide_y':anchor_y,'Beijing_guide_start_x':box_fig.x1+.003,
        'Beijing_guide_end_x':.484,'Beijing_left_leader_horizontal':True,'a1_locator_removed':True}
    titlea = fig.text(.033,.986,'a. Physical RPV loss caused by surface shadow across China',
        fontsize=7.1,fontweight='bold',ha='left',va='top')
    titleb = fig.text(.497,.986,'b. Temporal and spatial surface-shadow effects around Beijing',
        fontsize=7.1,fontweight='bold',ha='left',va='top')
    dashed = Rectangle((.484,.006),.509,.958,transform=fig.transFigure,fill=False,
        edgecolor='#646E72',lw=.50,ls=(0,(6,4)),zorder=35)
    fig.add_artist(dashed)
    # Keep dense geographic paths as publication-resolution artwork; text stays editable.
    for ax in fig.axes:
        for collection in ax.collections:
            collection.set_rasterized(True)
    groups = {'a1_pixel_distribution': group1, 'a2_administrative_distribution': group2,
        'a_national_two_rows': group1+group2, 'b_Beijing_existing_panels': right_axes}
    return fig, groups, dict(a_title=titlea,b_title=titleb,guide=guide,frame=dashed,
        right_legends=right_legends,right_artists=right_artists)

QA = []
def export(fig, name, bbox=None):
    fig.canvas.draw()
    if name == 'Figure1_complete':
        renderer=fig.canvas.get_renderer()
        outside=[]
        visible_sizes=[]
        for t in fig.findobj(Text):
            if not t.get_visible() or not t.get_text():
                continue
            bb=t.get_window_extent(renderer)
            if bb.width < .1 or bb.height < .1:
                continue
            visible_sizes.append(t.get_fontsize())
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width+1 or bb.y1 > fig.bbox.height+1:
                outside.append(t.get_text())
        (ROOT/'qa/text_bounds.json').write_text(json.dumps({'outside_text':outside,
            'minimum_font_pt':min(visible_sizes),'maximum_font_pt':max(visible_sizes)},indent=2),encoding='utf-8')
        assert not outside, outside
        alignment=fig._alignment_audit
        assert np.isclose(alignment['a2_group_bottom_figure'],alignment['b_group_bottom_figure'],atol=1e-6)
        national_a1=next(a for a in fig.axes if any(t.get_text()=='a.1' for t in a.texts))
        assert not any(line.get_marker()=='o' for line in national_a1.lines)
        (ROOT/'qa/alignment_checks.json').write_text(json.dumps(alignment,indent=2),encoding='utf-8')
        main_map=next(a for a in fig.axes if any(t.get_gid()=='text_map_site_A' for t in a.texts))
        profile=next(a for a in fig.axes if a.get_gid()=='terrain_relief_profile')
        density_profile=next(a for a in fig.axes if a.get_gid()=='building_density_profile')
        dem_bar=next(a for a in fig.axes if a.get_ylabel()=='DEM (m)')
        density_zero=next(t for t in density_profile.get_yticklabels() if t.get_text()=='0')
        dem_top=next(t for t in dem_bar.get_yticklabels() if t.get_text()=='2000')
        gap=density_zero.get_window_extent(renderer).y0-dem_top.get_window_extent(renderer).y1
        assert gap>0
        alignment['DEM_2000_density_zero_vertical_gap_pt']=gap/fig.dpi*72
        (ROOT/'qa/alignment_checks.json').write_text(json.dumps(alignment,indent=2),encoding='utf-8')
        assert np.isclose(profile.get_position().height/main_map.get_position().height,.5)
        for ax in fig.axes:
            for t in ax.texts:
                if t.get_gid() in ['text_scatter_density_A','text_scatter_relief_A']:
                    bb=t.get_window_extent(renderer)
                    assert bb.y0>=ax.bbox.y0 and bb.y1<=ax.bbox.y1
                    assert bb.x0>=ax.bbox.x0 and bb.x1<=ax.bbox.x1
        day=next(a for a in fig.axes if a.get_xlabel()=='Hour (UTC), 15 Feb 2018')
        assert day.get_title()==''
        (ROOT/'qa/requested_layout_checks.json').write_text(json.dumps({
            'profile_to_map_height_ratio':profile.get_position().height/main_map.get_position().height,
            'scatter_A_labels_inside_axes':True,'hourly_title_removed':True,
            'hourly_xlabel':day.get_xlabel(),'map_site_background_boxes':0},indent=2),encoding='utf-8')
    fig.savefig(ROOT/'previews'/f'{name}.png',dpi=180,bbox_inches=bbox)
    if args.preview:
        print('PREVIEW',name,flush=True)
        return
    fig.savefig(ROOT/'figures'/f'{name}.png',dpi=500,bbox_inches=bbox)
    fig.savefig(ROOT/'figures'/f'{name}.pdf',dpi=500,bbox_inches=bbox)
    # SVG text stays editable: render map-label halos as duplicate white text.
    text_effects=[(t,t.get_path_effects()) for t in fig.findobj(Text) if t.get_path_effects()]
    for t,_ in text_effects:
        t.set_path_effects([])
    raw = io.BytesIO()
    fig.savefig(raw,format='svg',bbox_inches=bbox)
    raw_root=ET.fromstring(raw.getvalue())
    svg_ns='http://www.w3.org/2000/svg'
    for group in raw_root.findall('.//{%s}g'%svg_ns):
        if group.get('id') in ['text_map_site_A','text_map_site_B']:
            for parent in list(group.iter()):
                for child in list(parent):
                    if child.tag=='{%s}text'%svg_ns:
                        halo=copy.deepcopy(child)
                        halo.set('style',halo.get('style','')+';fill:#ffffff;stroke:#ffffff;stroke-width:1.6;stroke-linejoin:round')
                        halo.set('data-role','white-text-halo')
                        child.set('data-role','editable-site-label')
                        parent.insert(list(parent).index(child),halo)
    raw_svg=ET.tostring(raw_root,encoding='utf-8')
    states = [(t,t.get_color()) for t in fig.findobj(Text)]
    for t,_ in states:
        t.set_color((0,0,0,0))
    bitmap = io.BytesIO()
    fig.savefig(bitmap,format='png',dpi=500,bbox_inches=bbox)
    for t,c in states:
        t.set_color(c)
    for t,effects in text_effects:
        t.set_path_effects(effects)
    flat,_ = split_svg(raw_svg,bitmap.getvalue())
    target = ROOT/'figures'/f'{name}.svg'
    target.write_bytes(flat)
    ns={'s':'http://www.w3.org/2000/svg'}
    tree=ET.parse(target)
    texts=tree.findall('.//s:text',ns)
    assert texts and all(t.get('font-family')=='Times New Roman' for t in texts)
    assert len(tree.findall('.//s:image',ns)) == 1
    png=Image.open(ROOT/'figures'/f'{name}.png')
    record={'name':name,'pixels':list(png.size),'dpi':png.info.get('dpi'),
        'editable_svg_text_count':len(texts),'svg_embedded_artwork_count':1}
    QA.append(record)
    print('SAVED',record,flush=True)

def main():
    fig,groups,extras=build()
    export(fig,'Figure1_complete')
    if not args.preview:
        all_axes=list(fig.axes)
        all_text=list(fig.texts)
        all_artist=list(fig.artists)
        all_legends=list(fig.legends)
        for name,axes in groups.items():
            for ax in all_axes:
                ax.set_visible(ax in axes)
            for t in all_text:
                t.set_visible(name=='b_Beijing_existing_panels')
            extras['a_title'].set_visible(name=='a_national_two_rows')
            extras['b_title'].set_visible(name=='b_Beijing_existing_panels')
            for a in all_artist:
                a.set_visible(name=='b_Beijing_existing_panels' and a in extras['right_artists'])
            for legend in all_legends:
                legend.set_visible(name=='b_Beijing_existing_panels')
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            boxes=[a.get_tightbbox(renderer) for a in axes]
            boxes += [t.get_window_extent(renderer) for t in all_text if t.get_visible()]
            if name=='b_Beijing_existing_panels':
                boxes += [t.get_window_extent(renderer) for t in all_legends]
            bb=Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(.018)
            export(fig,name,bb)
        (ROOT/'qa/export_checks.json').write_text(json.dumps(QA,indent=2),encoding='utf-8')
    stats={'administrative_region_count':len(ADMIN),
        'administrative_loss_sum_TWh_per_year':float(ADMIN.physica574.sum()),
        'administrative_max_TWh_per_year':float(ADMIN.physica574.max()),
        'administrative_no_data_count':int(ADMIN.no_data.sum()),
        'administrative_hatched_codes':ADMIN.loc[ADMIN.no_data,'ct_adcode'].astype(str).tolist(),
        'colour_scale':'quantile-anchor nonlinear scale; actual numeric ticks; light blue to deep blue',
        'pixel_native_display_resolution_degrees':.05,
        'map_projection':CRS.to_string(),'map_extent':EXT,
        'national_hillshade_layers':0,'terrain_callouts':0,
        'b_hourly_window_UTC':list(range(10)),
        'A_daily_rows':len(rp.b.DAILY['A']), 'B_daily_rows':len(rp.b.DAILY['B']),
        'font':'Times New Roman', 'size_mm':[183,141]}
    (ROOT/'qa/data_and_layout_checks.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    plt.close(fig)

if __name__=='__main__':
    main()
