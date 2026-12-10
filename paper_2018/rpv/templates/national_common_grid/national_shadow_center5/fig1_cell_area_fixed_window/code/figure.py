"""Update the approved PowerPoint's three Fig. 1b layers and their editable labels."""
from data import OUT,PRE,SRC,QA
import sys,json
from zipfile import ZipFile,ZIP_DEFLATED
from io import BytesIO
from math import log
import numpy as np
import pandas as pd
from PIL import Image
from lxml import etree as E
sys.path.insert(0,str(PRE/'code'))
import artwork as art
import deck as template
from matplotlib.colors import LogNorm,LinearSegmentedColormap
from matplotlib.text import Text
from matplotlib import pyplot as plt

SOURCE=PRE/'figures/Figures1-5_c_20261130.pptx'
TARGET=OUT/'figures/Figures1-5_Fig1_20261130c.pptx'
NS=template.NS
OLDXL=(-1.5,72)
NEWXL=(-1.5,75)
def norm(x,limits):return (x-limits[0])/(limits[1]-limits[0])


def b3(original):
    sample=pd.read_csv(SRC/'Jan05_UTC01to07_b1_roof_grid_samples.csv')
    ab=pd.read_csv(SRC/'AB_grid_values.csv')
    specs={'density':('building_density_pct','Building density (%)',np.arange(0,76,2),[0,20,40,60],NEWXL),'relief':('terrain_relief_m','Terrain relief (m)',np.linspace(0,550,36),[0,200,400],(-15,565))}
    ye=np.linspace(0,1,36)
    y=sample.affected_roof_fraction.to_numpy()
    counts={};maximum=1;bins=[]
    for name,(k,_,xe,_,_) in specs.items():
        x=sample[k].to_numpy()
        hist,*_=np.histogram2d(x,y,bins=[xe,ye])
        assert int(hist.sum())==len(sample)
        ix=np.clip(np.searchsorted(xe,x,side='right')-1,0,len(xe)-2)
        iy=np.clip(np.searchsorted(ye,y,side='right')-1,0,len(ye)-2)
        counts[name]=hist[ix,iy]
        maximum=max(maximum,int(hist.max()))
        for i,j in np.ndindex(hist.shape):bins.append((name,xe[i],xe[i+1],ye[j],ye[j+1],int(hist[i,j])))
    pd.DataFrame(bins,columns=['axis','x_left','x_right','fraction_low','fraction_high','cells']).to_csv(SRC/'scatter_bin_counts.csv',index=False)
    ns=dict(SPECS=specs,SAMPLES=sample,AB=ab,COUNTS=counts,maxcount=maximum,COUNT_NORM=LogNorm(1,maximum),np=np,matplotlib=art.matplotlib,plt=plt,INK='#26333D',COL={'A':'#35A454','B':'#43494D'})
    modules=art.OLD.parent/'code'
    art.selected(modules/'bpanel_core.py',{'draw_scatter','draw_count_colorbar'},ns)
    class Panel:
        def __getattr__(self,key):return ns[key]
        def __setattr__(self,key,value):ns[key]=value
    rp=dict(b=Panel(),np=np,LinearSegmentedColormap=LinearSegmentedColormap)
    art.selected(modules/'right_panels.py',{'transform_rect','draw_scatter_pair'},rp)
    fig=art.barefig(*original.size,500)
    rp['draw_scatter_pair'](fig,[.486,0,.495,1],font=10.5)
    for axis in fig.axes:
        axis.tick_params(length=1.65,pad=1.8)
        for spine in axis.spines.values():spine.set_linewidth(spine.get_linewidth()*.64)
        for collection in axis.collections:
            if hasattr(collection,'get_sizes') and len(collection.get_sizes()):collection.set_sizes(collection.get_sizes()*.44)
    for item in fig.findobj(Text):item.set_visible(False)
    white=Image.new('RGBA',original.size,'white')
    white.alpha_composite(art.raster(fig))
    return art.overlay(original,white,[(1950,2070,3420,2651)]),maximum

def change_text(shape,value):
    nodes=shape.xpath('./p:txBody//a:t',namespaces=NS)
    assert len(nodes)>0
    nodes[0].text=value
    for node in nodes[1:]:node.text=''
