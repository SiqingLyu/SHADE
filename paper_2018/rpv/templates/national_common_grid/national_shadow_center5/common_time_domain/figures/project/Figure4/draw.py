"""Move the original c/e DR charts into the right-hand zoom positions."""
from pathlib import Path
import ast
import sys
import types
import json
import hashlib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from shapely.geometry import box
from PIL import Image
import xml.etree.ElementTree as ET

OUT=Path('__ROOT_PROJECT__\\national_common_grid\\national_shadow_center5\\common_time_domain\\figures\\project\\Figure4')
ROOT=Path('__ROOT_PROJECT__')
sys.path.insert(0,str(ROOT/'v14_portrait/code'))
sys.path.insert(0,str(ROOT/'eight_city_impact_figures/code'))
import common_v14 as common
common.style()
DATA=ROOT/'national_density_relief_groups/v4_national_scope_components_static_minus_dynamic_20261029'
reference=Path(r'__ROOT_FIGURE_INPUTS__\Figure4_nine_dash_lines\code\draw_figure4.py')
code=reference.read_text(encoding='utf-8')
code=code.replace('ROOT=Path(__file__).resolve().parents[1]',f'ROOT=Path({str(DATA)!r})')
code=code.replace("DATA=ROOT/'source_data'",'DATA=ROOT').replace('from export_artwork import split_svg','').replace('Times New Roman','Arial')


class ReadOnlyReference(ast.NodeTransformer):
    def visit_Expr(self,node):
        if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr in ['write_text','write_bytes','savefig','mkdir','to_csv']:
            return ast.Pass()
        return self.generic_visit(node)
    def visit_If(self,node):
        if '__name__' in ast.unparse(node.test):
            return None
        return self.generic_visit(node)


m=types.ModuleType('original_figure4')
m.__file__=str(reference)
exec(compile(ast.fix_missing_locations(ReadOnlyReference().visit(ast.parse(code))),str(reference),'exec'),m.__dict__)
common.style()
m.STATS=pd.read_csv('__ROOT_PROJECT__\\national_common_grid\\national_shadow_center5\\common_time_domain\\source_data\\Fig4_statistics.csv')
m.STATS.to_csv(OUT/'source_data/Original_five_class_statistics.csv',index=False,encoding='utf-8-sig')
m.LAYERS['world']=gpd.read_file(ROOT/'v14_portrait/source_data/Figure4_world_expanded.geojson').to_crs(m.AEA)
m.LABELS['density']=['0–4.75', '4.75–9.99', '9.99–16.30', '16.30–25.65', '25.65–100']
m.LABELS['terrain']=['0–100','100–200','200–300','300–400','≥400']
tables={key:pd.read_csv(Path('__ROOT_PROJECT__\\national_common_grid\\national_shadow_center5\\common_time_domain\\source_data')/f'map_{key}.csv') for key in ['density','terrain']}
for key,table in tables.items():
    expected=m.STATS.loc[m.STATS.indicator.eq(key)].sort_values('code')
    assert np.array_equal([table[f'n_{j}'].sum() for j in range(1,6)],expected.n)
    table.to_csv(OUT/f'source_data/National_{key}_010deg.csv',index=False,encoding='utf-8-sig')

W,H=179.,124.
m.W,m.H=W,H
fig=plt.figure(figsize=(W/25.4,H/25.4))
def txt(x,y,text,**kwargs):
    return common.txt(fig,x,y,text,**kwargs)
def axmm(x,y,w,h):
    return common.axmm(fig,x,y,w,h)

txt(7,1,'a',fontsize=8,fontweight='bold')
txt(11,1,'Urban and non-urban groups across China',fontsize=7,fontweight='bold')
map_w=104.
map_h=map_w*(m.MAIN[3]-m.MAIN[1])/(m.MAIN[2]-m.MAIN[0])
national=axmm(7,10,map_w,map_h)
m.frame(national,m.MAIN,True)


def coarse(ax):
    for key,hx,z in [('terrain',.045,3),('density',.0375,4)]:
        table=tables[key]
        lo=table.longitude.to_numpy()[:,None]+hx*np.array([[-1,1,1,-1]])
        la=table.latitude.to_numpy()[:,None]+.045*np.array([[-1,-1,1,1]])
        x,y=m.TRANS.transform(lo,la)
        ax.add_collection(PolyCollection(np.stack([x,y],axis=-1),
            facecolors=[m.PALETTE[key][int(v)-1] for v in table.dominant_class],
            edgecolors='none',linewidths=0,antialiaseds=False,zorder=z,rasterized=True))


coarse(national)
m.south_sea_lines(national,m.MAIN,'combined','national')
west=m.LAYERS['country'].to_crs(4326).geometry.intersection(box(-180,-90,80,90)).to_crs(m.AEA)
gpd.GeoSeries(west,crs=m.AEA).plot(ax=national,fc='#FCFCFC',ec='#7E8A92',hatch='/////',lw=.25,zorder=7)
national.set_xlim(m.MAIN[0],m.MAIN[2])
national.set_ylim(m.MAIN[1],m.MAIN[3])
national.set_aspect('equal')
national.legend(handles=[Patch(fc='#FCFCFC',ec='#7E8A92',hatch='/////',label='No data')],
    loc='lower left',fontsize=5.5,frameon=True,facecolor='white',edgecolor='none',framealpha=.92,borderpad=.2)
sea=national.inset_axes(m.INSET,zorder=15)
m.frame(sea,m.SOUTH)
coarse(sea)
for geometry in m.LAYERS['south_sea_islands'].geometry:
    m.draw_geometry(sea,geometry.intersection(box(*m.SOUTH)),face='#FAFAFA',edge='#7D878F',lw=.3,zorder=5)
m.south_sea_lines(sea,m.SOUTH,'combined','inset')
sea.set_xlim(m.SOUTH[0],m.SOUTH[2])
sea.set_ylim(m.SOUTH[1],m.SOUTH[3])
sea.set_aspect('equal')
# Keep panel a intact: retain its existing locator boxes and I/II marks.
for ident,name,lon,lat in m.REGIONS:
    b=m.region_bounds(lon,lat)
    b=(b[0]-64000,b[1],b[2]+64000,b[3])
    national.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fc='none',ec='#344650',lw=.7,zorder=9))
    national.text(b[2]+40000,b[3]+35000,ident,fontsize=6.5,fontweight='bold',zorder=11,
        bbox={'fc':'white','ec':'none','pad':.1})

m.stat_title=lambda *args,**kwargs:None
original_ring=m.ring


def retain_physical_ring(parent,rows,palette,bounds,name):
    # Original plot width was 33 mm. Keep the ring footprint as the chart widens.
    shifted=list(bounds)
    shifted[0]=33/47*(shifted[0]+.045)
    shifted[2]*=33/47
    return original_ring(parent,rows,palette,shifted,name)


m.ring=retain_physical_ring
chart_checks=[]
for key,letter,title,title_y,axis_y in [
    ('density','b','DR by building\ndensity',12,25),
    ('terrain','c','DR by terrain\nrelief',60,73)]:
    txt(117,title_y,letter,fontsize=8,fontweight='bold')
    txt(120.7,title_y,title,fontsize=6.5,fontweight='bold')
    ax=m.trend_panel(fig,key,127,letter)
    ax.set_position([127/W,1-(axis_y+25)/H,47/W,25/H])
    ax.set_ylabel('Mean DR (%)',fontsize=6.5,labelpad=2)
    ax.tick_params(labelsize=5.5)
    ax.xaxis.label.set_fontsize(6)
    rows=m.STATS.loc[m.STATS.indicator.eq(key)].sort_values('code')
    bars=np.array([p.get_height() for p in ax.patches])
    assert np.allclose(bars,100*rows['mean'])
    ring=ax.child_axes[0]
    assert np.allclose(ring._shares,rows.area_share_percent)
    errorbar=next(container for container in ax.containers if isinstance(container,mpl.container.ErrorbarContainer))
    assert np.allclose(errorbar.lines[0].get_ydata(),100*rows['median'])
    for index,segment in enumerate(errorbar.lines[2][0].get_segments()):
        assert np.allclose(segment[:,1],100*rows.iloc[index][['p25','p75']].to_numpy(float))
    chart_checks.append(dict(panel=letter,indicator=key,mean_DR_percent=bars.tolist(),
        median_percent=(100*rows['median']).tolist(),area_shares_percent=ring._shares.tolist(),
        means_medians_IQR_and_shares_identical_to_original=True,
        bin_labels=m.LABELS[key],plot_bounds_mm=[127,axis_y,47,25],ring_footprint_preserved=True))

for key,x,title in [('density',12,'Urban building density (%)'),('terrain',99,'Non-urban terrain relief (m)')]:
    txt(x,112,title,fontsize=6.5,fontweight='bold')
    for j,(colour,label) in enumerate(zip(m.PALETTE[key],m.LABELS[key])):
        xx=x+j*14.4
        fig.add_artist(Rectangle((xx/W,1-118/H),14.1/W,2/H,transform=fig.transFigure,fc=colour,ec='white',lw=.3))
        txt(xx+7.05,119,label,fontsize=5.5,ha='center')

common.OUT=OUT
outside=common.export(fig,'Figure4_a_ce_right_stack',dpi=600)
assert not outside,outside
fig.savefig(OUT/'artwork/Figure4_a_ce_right_stack.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
ET.parse(OUT/'artwork/Figure4_a_ce_right_stack.svg')
for ext in ['png','tiff']:
    with Image.open(OUT/f'artwork/Figure4_a_ce_right_stack.{ext}') as im:
        im.verify()
