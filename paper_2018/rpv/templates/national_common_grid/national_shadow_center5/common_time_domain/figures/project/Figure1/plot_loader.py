from pathlib import Path
import ast,sys,types,io,json,copy,base64,re
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from matplotlib.patches import Patch,Rectangle,Polygon
from lxml import etree as E
from PIL import Image
from shapely.geometry import box

OUT=Path(__file__).resolve().parent;ROOT=OUT.parent
YUE=Path(r'__ROOT_FIGURE_INPUTS__')
for folder in ['artwork','figures','qa','source_data']:(OUT/folder).mkdir(exist_ok=True)
SVG='http://www.w3.org/2000/svg';XLINK='http://www.w3.org/1999/xlink'
INK='#26333D'
plt.rcParams.update({'font.family':'Times New Roman','font.size':6.5,'svg.fonttype':'none','pdf.fonttype':42,'hatch.linewidth':.35,'figure.facecolor':'white','savefig.facecolor':'white'})

class Sanitize(ast.NodeTransformer):
    def visit_Expr(self,n):
        if isinstance(n.value,ast.Call):
            f=n.value.func
            if isinstance(f,ast.Attribute) and f.attr in ['write_text','write_bytes','to_csv','to_file','mkdir']:return None
            if isinstance(f,ast.Name) and f.id=='check_export':return None
        return self.generic_visit(n)
    def visit_If(self,n):
        if '__name__' in ast.unparse(n.test):return None
        return self.generic_visit(n)

def load(name,path,stop_main=False):
    tree=Sanitize().visit(ast.parse(Path(path).read_text(encoding='utf-8-sig')))
    if stop_main:
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        for i,n in enumerate(fn.body):
            if isinstance(n,ast.ImportFrom) and n.module=='export_panels':
                fn.body=fn.body[:i]+[ast.Return(ast.Name('fig',ast.Load()))];break
    m=types.ModuleType(name);m.__file__=str(path);sys.modules[name]=m
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),m.__dict__)
    return m

def western_geometry(country,crs):
    geo=country.to_crs(4326)
    west=geo.geometry.intersection(box(-180,-90,80,90))
    west=west[~west.is_empty].segmentize(.08)
    return gpd.GeoSeries(west,crs=4326).to_crs(crs)

def hatch_west(ax,country,crs,zorder=9):
    limits=ax.get_xlim(),ax.get_ylim();aspect=ax.get_aspect()
    west=western_geometry(country,crs)
    west.plot(ax=ax,facecolor='#FCFCFC',edgecolor='#7E8A92',hatch='/////',linewidth=.24,zorder=zorder)
    ax.set_xlim(*limits[0]);ax.set_ylim(*limits[1]);ax.set_aspect(aspect)
    return west

def textless(fig,path,dpi=500,bbox=None):
    states=[(t,t.get_alpha(),t.get_path_effects()) for t in fig.findobj(Text)]
    for t,_,_ in states:t.set_alpha(0);t.set_path_effects([])
    fig.savefig(path,dpi=dpi,bbox_inches=bbox,pad_inches=0,facecolor='white')
    for t,a,effects in states:t.set_alpha(a);t.set_path_effects(effects)

def flatten_svg(raw,bitmap):
    e=E.fromstring(raw);w,h=e.get('viewBox').split()[2:]
    out=E.Element('{'+SVG+'}svg',nsmap={None:SVG,'xlink':XLINK})
    for k,v in e.attrib.items():out.set(k,v)
    im=E.SubElement(out,'{'+SVG+'}image',x='0',y='0',width=w,height=h,preserveAspectRatio='none')
    im.set('{'+XLINK+'}href','data:image/png;base64,'+base64.b64encode(bitmap).decode())
    for t in e.findall('.//{'+SVG+'}text'):
        c=copy.deepcopy(t);style=c.get('style','');m=re.search(r'font[:]\s*([^;]+)',style)
        if m:
            decl=m.group(1);size=re.search(r'([\d.]+)px',decl)
            if size:c.set('font-size',size.group(1))
            c.set('font-family','Times New Roman');c.set('font-weight','700' if re.search(r'\b700\b|bold',decl) else '400');c.set('font-style','italic' if 'italic' in decl else 'normal')
            c.set('style',re.sub(r'font[:]\s*[^;]+;?\s*','',style))
        parent=out
        for a in reversed(list(t.iterancestors())):
            if a is not e and a.get('transform'):parent=E.SubElement(parent,'{'+SVG+'}g',transform=a.get('transform'))
        parent.append(c)
    return E.tostring(out,xml_declaration=True,encoding='UTF-8')

def export(fig,name,bbox=None):
    fig.canvas.draw();ren=fig.canvas.get_renderer();outside=[]
    excluded=set()
    for ax in fig.findobj(matplotlib.axes.Axes):
        for axis in [ax.xaxis,ax.yaxis]:
            if not ax.axison:
                excluded.update(id(t) for t in axis.findobj(Text));continue
            drawn={id(t) for tick in axis._update_ticks() for t in [tick.label1,tick.label2]}
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                for t in [tick.label1,tick.label2]:
                    if id(t) not in drawn:excluded.add(id(t))
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text() or id(t) in excluded:continue
        b=t.get_window_extent(ren)
        if b.width and b.height and (b.x0<-.8 or b.y0<-.8 or b.x1>fig.bbox.width+.8 or b.y1>fig.bbox.height+.8):outside.append(t.get_text())
    fig.savefig(OUT/'figures'/f'{name}.png',dpi=500,bbox_inches=bbox,pad_inches=0)
    fig.savefig(OUT/'figures'/f'{name}.pdf',dpi=500,bbox_inches=bbox,pad_inches=0)
    raw=io.BytesIO();fig.savefig(raw,format='svg',bbox_inches=bbox,pad_inches=0)
    bg=OUT/'artwork'/f'{name}_textless.png';textless(fig,bg,500,bbox)
    (OUT/'figures'/f'{name}.svg').write_bytes(flatten_svg(raw.getvalue(),bg.read_bytes()))
    (OUT/'qa'/f'{name}_text_bounds.json').write_text(json.dumps({'outside_text':outside},ensure_ascii=False,indent=2),encoding='utf8')
    print('EXPORTED',name,'outside:',outside,flush=True)
