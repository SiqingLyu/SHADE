import numpy as np
from matplotlib.text import Text
from matplotlib.backends.backend_agg import RendererAgg

def qa_text(fig):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();records=[];excluded=set()
    for ax in fig.axes:
        for axis in [ax.xaxis,ax.yaxis]+([ax.zaxis] if hasattr(ax,'zaxis') else []):
            if not ax.axison and not hasattr(ax,'zaxis'):
                excluded.update(id(t) for t in axis.findobj(Text));continue
            # _update_ticks() resets already-projected 3D text positions: do not call it after draw.
            ticks=axis.get_major_ticks()+axis.get_minor_ticks() if hasattr(ax,'zaxis') else axis._update_ticks()
            drawn={id(t) for tick in ticks for t in [tick.label1,tick.label2]}
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                for label in [tick.label1,tick.label2]:
                    if id(label) not in drawn:excluded.add(id(label))
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text() or id(t) in excluded:continue
        # Annotation bounds must describe its text, not include the dashed leader.
        b=Text.get_window_extent(t,renderer=renderer)
        if b.width>.01 and b.height>.01:records.append((t,b))
    outside=[t.get_text() for t,b in records if b.x0<-.8 or b.y0<-.8 or b.x1>fig.bbox.width+.8 or b.y1>fig.bbox.height+.8]
    candidates=[]
    for i,(t,a) in enumerate(records):
        for u,b in records[i+1:]:
            dx=min(a.x1,b.x1)-max(a.x0,b.x0);dy=min(a.y1,b.y1)-max(a.y0,b.y0)
            if dx>1.2 and dy>1.2:candidates.append((t,u))
    # Rotated labels have large intersecting rectangles even when glyphs are separate.
    # Confirm actual glyph collisions in transparent, identically positioned text renders.
    masks={};collisions=[]
    for t,u in candidates:
        for obj in [t,u]:
            if id(obj) not in masks:
                r=RendererAgg(int(fig.bbox.width),int(fig.bbox.height),fig.dpi)
                Text.draw(obj,r)
                a=np.asarray(r.buffer_rgba())
                masks[id(obj)]=(a[:,:,3]>100)&(a[:,:,:3].min(axis=2)<210)
        count=int(np.count_nonzero(masks[id(t)]&masks[id(u)]))
        if count>2:collisions.append(dict(labels=[t.get_text(),u.get_text()],intersecting_text_pixels=count))
    return dict(outside_text=outside,text_collisions=collisions,
        bounding_box_candidates=[[t.get_text(),u.get_text()] for t,u in candidates],
        min_font_pt=min(t.get_fontsize() for t,b in records),
        max_font_pt=max(t.get_fontsize() for t,b in records),
        families=sorted(set(t.get_fontfamily()[0] for t,b in records)))

