"""Keep SVG text live and export individual plotted objects without rasterizing them."""
from pathlib import Path
import copy,json,re
import numpy as np
from lxml import etree as E
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.collections import Collection
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
SVG='http://www.w3.org/2000/svg'
INKSCAPE='http://www.inkscape.org/namespaces/inkscape'

def assign_ids(fig):
    counter=0
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_gid() is None:
            counter+=1;t.set_gid('editable_text_%03d'%counter)

def bounds(artist,renderer):
    try:
        b=artist.get_window_extent(renderer)
        if np.isfinite(b.extents).all() and b.width>.1 and b.height>.1:return b
    except Exception:pass
    try:
        pp=artist.get_paths();tr=artist.get_transform()
        bb=[p.get_extents(tr) for p in pp]
        bb=[b for b in bb if np.isfinite(b.extents).all()]
        if bb:return Bbox.union(bb)
    except Exception:pass
    return None

def split_objects(fig,path,outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    doc=E.parse(str(path));root=doc.getroot()
    ns={'s':SVG}
    nodes={n.get('id'):n for n in root.iter() if n.get('id')}
    objects={a.get_gid():a for a in fig.findobj() if hasattr(a,'get_gid') and a.get_gid()}
    ren=fig.canvas.get_renderer();records=[]
    for gid,artist in objects.items():
        if not isinstance(artist,Text):continue
        node=nodes.get(gid)
        if node is None:continue
        node.set('{'+INKSCAPE+'}label',gid)
        b=bounds(artist,ren)
        if b is None:continue
        # A cropped viewBox keeps the original object geometry and physical font size.
        box=np.array([b.x0,fig.bbox.height-b.y1,b.width,b.height])*72/fig.dpi
        box[:2]-=.7;box[2:]+=1.4
        if min(box[2:])<=0:continue
        part=E.Element('{'+SVG+'}svg',nsmap=root.nsmap)
        part.set('version','1.1');part.set('width',f'{box[2]}pt');part.set('height',f'{box[3]}pt')
        part.set('viewBox',' '.join(map(str,box)))
        defs=root.find('{'+SVG+'}defs')
        if defs is not None:part.append(copy.deepcopy(defs))
        # Definitions generated late in the document contain clipping rectangles.
        for d in root.findall('{'+SVG+'}defs')[1:]:part.append(copy.deepcopy(d))
        # Preserve transforms of ancestors, without copying unrelated siblings.
        chain=[];parent=node.getparent()
        while parent is not None and parent is not root:
            chain.append(parent);parent=parent.getparent()
        dest=part
        for ancestor in reversed(chain):
            g=E.SubElement(dest,'{'+SVG+'}g')
            for key,value in ancestor.attrib.items():
                if key!='id':g.set(key,value)
            dest=g
        dest.append(copy.deepcopy(node))
        safe=re.sub(r'[^A-Za-z0-9_.-]+','_',gid)
        E.ElementTree(part).write(str(outdir/(safe+'.svg')),encoding='utf-8',xml_declaration=True)
        records.append(dict(id=gid,file=safe+'.svg',text=artist.get_text() if isinstance(artist,Text) else '',
            x_mm=float(box[0]/72*25.4),y_mm=float(box[1]/72*25.4),width_mm=float(box[2]/72*25.4),height_mm=float(box[3]/72*25.4)))
    # No font outlining is applied; the SVG <text> nodes stay independently editable.
    doc.write(str(path),encoding='utf-8',xml_declaration=True)
    (outdir/'objects.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
