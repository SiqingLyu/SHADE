from pathlib import Path
import json,sys,gc,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.text import Text
from PIL import Image
from text_qa import qa_text
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'source_data'
SLOTS=json.loads((ROOT/'build/slots.json').read_text(encoding='utf-8'))
INK='#30383D';RESULTS=[]
FONT=os.environ.get('FIGURE_FONT','Times New Roman')
VARIANT='TNR' if FONT=='Times New Roman' else 'Arial'
from matplotlib.font_manager import findfont,FontProperties
findfont(FontProperties(family=FONT),fallback_to_default=False)
OUT=ROOT/'figures'/VARIANT;OUT.mkdir(exist_ok=True)
PREVIEW=ROOT/'previews'/VARIANT;PREVIEW.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':FONT,'font.serif':[FONT],'font.sans-serif':[FONT],'font.size':6.5,
    'axes.labelsize':7,'axes.titlesize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,
    'axes.linewidth':.5,'xtick.major.width':.5,'ytick.major.width':.5,
    'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False,
    'text.color':INK,'figure.facecolor':'white','savefig.facecolor':'white',
    'mathtext.fontset':'custom','mathtext.rm':FONT,'mathtext.it':FONT+':italic',
    'mathtext.bf':FONT+':bold','mathtext.fallback':None})

def canvas(key):
    q=SLOTS[key];w,h=q['width_mm'],q['height_mm']
    return plt.figure(figsize=(w/25.4,h/25.4),dpi=240),w,h

def check_export(fig,key,name,transparent=False,empty=False,slot=None):
    visible=[t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    # No text at all is an explicit user requirement for the donut outputs.
    if key=='donuts' or empty:
        for ax in fig.axes:
            assert not ax.texts and not ax.lines
        qa=dict(outside_text=[],text_collisions=[],visible_text_objects=0,min_font_pt=None,max_font_pt=None)
    else:qa=qa_text(fig)
    fig.savefig(PREVIEW/f'{name}.png',dpi=240,transparent=transparent)
    assert not qa['outside_text'] and not qa['text_collisions'],(name,qa)
    from editable_svg import assign_ids,split_objects
    assign_ids(fig)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=500,transparent=transparent)
    split_objects(fig,OUT/f'{name}.svg',ROOT/'components_svg'/VARIANT/name)
    w,h=fig.get_size_inches()*25.4
    q=slot if slot is not None else ({} if key is None else SLOTS[key])
    if q:assert np.allclose([w,h],[q['width_mm'],q['height_mm']],atol=1e-8)
    with Image.open(OUT/f'{name}.png') as im:
        assert all(abs(v-500)<.03 for v in im.info['dpi']);qa.update(pixels=im.size,dpi=im.info['dpi'])
    qa.update(width_mm=float(w),height_mm=float(h),transparent=transparent)
    RESULTS.append(dict(component=name,**q,width_output_mm=w,height_output_mm=h,crop_mode='visible slot; no extra crop'))
    qa.update(font=FONT,variant=VARIANT)
    (ROOT/'build'/f'{name}_{VARIANT}_QA.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
    if q.get('crop'):
        crop={k:float(q['crop'].get(k,0))/100000 for k in ['l','r','t','b']}
        fullw=w/(1-crop['l']-crop['r']);fullh=h/(1-crop['t']-crop['b'])
        sx,sy=w/fullw,h/fullh;dx,dy=crop['l'],crop['b']
        positions=[(a,a.get_position(original=True).bounds) for a in fig.axes]
        texts=[(t,t.get_position()) for t in fig.texts]
        lines=[(a,np.asarray(a.get_xdata()),np.asarray(a.get_ydata())) for a in fig.artists if isinstance(a,Line2D)]
        fig.set_size_inches(fullw/25.4,fullh/25.4)
        for a,(x,y,aw,ah) in positions:a.set_position([dx+sx*x,dy+sy*y,sx*aw,sy*ah])
        for t,(x,y) in texts:t.set_position((dx+sx*x,dy+sy*y))
        for a,x,y in lines:a.set_data(dx+sx*x,dy+sy*y)
        out=OUT/'ppt_images_keep_crop';out.mkdir(exist_ok=True)
        for ext in ['png','pdf','svg']:fig.savefig(out/f'{name}_keep_crop.{ext}',dpi=500,transparent=transparent)
    print('EXPORTED',name,'size',round(w,3),round(h,3),flush=True)
    plt.close(fig);gc.collect()
