"""Render numerical layers with the extents and graphics of the reference figures."""
from probe import *
from io import BytesIO
from PIL import Image
from types import SimpleNamespace
import ast,sys
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.colors import LinearSegmentedColormap,LogNorm
from matplotlib.text import Text
from matplotlib.backends.backend_agg import FigureCanvasAgg
from datetime import date
SRC=OUT/'source_data'
def raster(fig):
    canvas=FigureCanvasAgg(fig);canvas.draw()
    a=Image.fromarray(np.array(canvas.buffer_rgba()));plt.close(fig);return a
def barefig(w,h,dpi=450):
    return plt.figure(figsize=(w/dpi,h/dpi),dpi=dpi,facecolor=(1,1,1,0))
def set_axes(fig,pixels,xlim,ylim):
    x0,y0,x1,y1=pixels
    w,h=fig.get_size_inches()*fig.dpi
    ax=fig.add_axes([x0/w,1-y1/h,(x1-x0)/w,(y1-y0)/h],xlim=xlim,ylim=ylim,frameon=False)
    ax.set_axis_off();return ax
def overlay(original,layer,boxes):
    original=original.convert('RGBA')
    for box in boxes:original.paste(layer.crop(box),box[:2])
    return original
def b2(im):
    w,h=im.size;assert (w,h)==(3029,1580)
    fig=barefig(w,h,600)
    # The 0 and 1 tick centres are at y=1263 and 739. The original plot's
    # full padded extent is y=721..1271. Work in pixel coordinates for guides.
    a=set_axes(fig,(300,739,1891,1263),(0,365),(0,1))
    b=set_axes(fig,(1997,739,2980,1263),(-.2,9.2),(0,1))
    allv=pd.read_csv(SRC/'AB_national_36_hourly.csv')
    s=pd.read_csv(SRC/'AB_national_36_date_summary.csv')
    for ax in (a,b):
        for y in [0,.25,.5,.75,1]:ax.axhline(y,linewidth=.43,color='#E3E7EA',clip_on=False)
    for site,color in [('A','#2FA450'),('B','#5C6771')]:
        v=s[s.site==site];x=(pd.to_datetime(v.date_UTC)-pd.Timestamp('2018-01-01')).dt.days.to_numpy()
        band=a.fill_between(x,v['min'].to_numpy(),v['max'].to_numpy(),color=color,alpha=.16,lw=0,zorder=2)
        band.set_clip_on(False)
        a.plot(x,v['mean'],color=color,linewidth=.96,marker='o',markersize=1.5,markeredgewidth=0,zorder=4,clip_on=False)
        feb=allv[(allv.site==site)&(allv.date_UTC=='2018-02-15')]
        b.plot(feb.hour_UTC,feb.affected_fraction,color=color,ls='--',lw=.98,marker='o',ms=2.3,mec='white',mew=.20,clip_on=False)
    a.axvline(45.19,color='#9099A1',ls=(0,(3.5,3)),lw=.6,zorder=5,clip_on=False)
    return overlay(im,raster(fig),[(304,720,1891,1268),(2000,720,2980,1268)])
def b1(im):
    w,h=im.size;assert (w,h)==(1793,334)
    fig=barefig(w,h,350);meta=json.loads((OLD/'map_metadata.json').read_text('utf8'))
    frame=pd.read_csv(SRC/'longitude_relief_density_profiles.csv')
    west,east=meta['bounds'][0::2];xx=np.linspace(west,east,650);centres=frame.longitude.to_numpy()
    xclip=np.clip(xx,centres[0],centres[-1]);save={'longitude':xx}
    for key,ymax,colour,fill,alpha in [('terrain_relief_m',450,'#699272','#A3C0A5',.58),('building_density_pct',35,'#737C83','#A8AFB4',.34)]:
        ax=set_axes(fig,(187,5,1533,332),(west,east),(0,ymax))
        val=PchipInterpolator(centres,frame['mean_'+key])(xclip);save[key]=val
        ax.fill_between(xx,0,val,color=fill,alpha=alpha,edgecolor='none')
        ax.plot(xx,val,color=colour,lw=.75);ax.patch.set_visible(False)
    pd.DataFrame(save).to_csv(SRC/'longitude_profiles_PCHIP_display.csv',index=False)
    layer=Image.new('RGBA',im.size,'white');layer.alpha_composite(raster(fig))
    return overlay(im,layer,[(188,0,1532,334)])
def selected(source,names,ns):
    tr=ast.parse(source.read_text('utf8'));funcs=[q for q in tr.body if isinstance(q,ast.FunctionDef) and q.name in names]
    assert len(funcs)==len(names);exec(compile(ast.Module(body=funcs,type_ignores=[]),str(source),'exec'),ns)
def b3(im):
    base=OLD.parent/'code';s=pd.read_csv(SRC/'Jan05_UTC01to07_b1_roof_grid_samples.csv');ab=pd.read_csv(SRC/'AB_grid_values.csv')
    specs={'density':('building_density_pct','Building density (%)',np.linspace(0,70,36),[0,20,40,60],(-1.5,72)),'relief':('terrain_relief_m','Terrain relief (m)',np.linspace(0,550,36),[0,200,400],(-15,565))}
    counts={};maximum=1;records=[]
    y=s.affected_roof_fraction.to_numpy();ye=np.linspace(0,1,36)
    for name,(key,_,xe,_,_) in specs.items():
        x=s[key].to_numpy();hist,_,_=np.histogram2d(x,y,bins=[xe,ye]);assert hist.sum()==len(s)
        i=np.clip(np.searchsorted(xe,x,side='right')-1,0,34);j=np.clip(np.searchsorted(ye,y,side='right')-1,0,34)
        counts[name]=hist[i,j];maximum=max(maximum,int(hist.max()))
        for g,h in np.ndindex(hist.shape):records.append((name,xe[g],xe[g+1],ye[h],ye[h+1],int(hist[g,h])))
    pd.DataFrame(records,columns=['axis','x_left','x_right','fraction_low','fraction_high','cells']).to_csv(SRC/'scatter_bin_counts.csv',index=False)
    ns=dict(SPECS=specs,SAMPLES=s,AB=ab,COUNTS=counts,maxcount=maximum,COUNT_NORM=LogNorm(1,maximum),np=np,matplotlib=matplotlib,plt=plt,INK='#26333D',COL={'A':'#35A454','B':'#43494D'})
    selected(base/'bpanel_core.py',{'draw_scatter','draw_count_colorbar'},ns)
    # right_panels sets the palette in the bpanel module each time it draws an axis.
    class Proxy:
        def __getattr__(self,key):return ns[key]
        def __setattr__(self,key,value):ns[key]=value
    bs=Proxy();rp=dict(b=bs,np=np,LinearSegmentedColormap=LinearSegmentedColormap)
    selected(base/'right_panels.py',{'transform_rect','draw_scatter_pair'},rp)
    fig=barefig(*im.size,500)
    ax,bx,ca,cb=rp['draw_scatter_pair'](fig,[.486,0,.495,1],font=10.5)
    for a in fig.axes:
        a.tick_params(length=1.65,pad=1.8)
        for sp in a.spines.values():sp.set_linewidth(sp.get_linewidth()*.64)
        for co in a.collections:
            if hasattr(co,'get_sizes') and len(co.get_sizes()):co.set_sizes(co.get_sizes()*.44)
    for t in fig.findobj(Text):t.set_visible(False)
    layer=raster(fig)
    white=Image.new('RGBA',im.size,'white');white.alpha_composite(layer)
    (OUT/'qa/scatter_display.json').write_text(json.dumps(dict(maximum=maximum,points_per_panel=len(s),y_limits=[-.035,1.035],grid_bins=[35,35])),'utf8')
    return overlay(im,white,[(1950,2070,3420,2651)])
def png(im):
    out=BytesIO();im.save(out,format='PNG');return out.getvalue()
def build(src):
    file='ppt/media/image{}.png'
    def im(i):return Image.open(BytesIO(src.read(file.format(i)))).convert('RGBA')
    return {file.format(i):png(fn(im(i))) for i,fn in [(1,b2),(2,b3),(3,b1)]}
