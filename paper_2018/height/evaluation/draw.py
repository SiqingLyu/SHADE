"""Render supplementary Fig. 4 from data, preserving its 1 December submission layout."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image,ImageChops

OUT=Path(__file__).resolve().parent
PRODUCTS=['3DGloBFP','CMAB','CNBH','GABLE','Ours']
COLORS=['#60768A','#AF784A','#4C8873','#877695','#215C9E']
LINES=['--',':','-.',(0,(4,1,1,1)),'-']
MARKS=['s','v','D','^','o']


def draw(folder,stem,verify_template=False):
    bins=pd.read_csv(folder/'height_bin_product_metrics.csv')
    groups=pd.read_csv(folder/'low_mid_high_product_metrics.csv')
    height_bins=list(bins.HeightBin.unique())
    height_groups=list(groups.HeightGroup.unique())
    fig,axes=plt.subplots(3,2,figsize=(180/25.4,174/25.4))
    fig.subplots_adjust(left=.102,right=.97,top=.917,bottom=.085,hspace=.73,wspace=.33)
    handles=[Line2D([0],[0],color=c,linestyle=l,marker=m,markersize=3,label=p)
             for p,c,l,m in zip(PRODUCTS,COLORS,LINES,MARKS)]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.535,.975),ncol=5,handlelength=1.6,
               columnspacing=.85,handletextpad=.35,fontsize=6)
    x=np.arange(len(height_bins))
    ticks=x[::2].copy()
    ticks[-1]=x[-1]
    for ax,k,label in zip(axes.flat,['RMSE','MAE','Bias','nRMSE'],
                          ['RMSE (m)','MAE (m)','Bias (m)','Normalized RMSE']):
        for p,c,l,m in zip(PRODUCTS,COLORS,LINES,MARKS):
            y=bins[bins.Product==p].set_index('HeightBin').loc[height_bins,k]
            ax.plot(x,y,color=c,marker=m,linestyle=l,markersize=2.4,linewidth=1.0 if p=='Ours' else .78)
            np.testing.assert_allclose(ax.lines[-1].get_ydata(),y,equal_nan=True)
        ax.set(xlim=(-.3,len(x)-.7),xticks=ticks,xticklabels=[height_bins[i] for i in ticks],
               xlabel='Reference-height bin (m)',ylabel=label)
        ax.tick_params(axis='x',labelsize=5.7,labelrotation=35,pad=1.2)
        if k=='Bias':
            ax.axhline(0,linewidth=.6,color='#687681',zorder=0)
    x=np.arange(3)
    for ax,k,label in zip(axes.flat[4:],['RMSE','R'],['RMSE (m)','Pearson correlation']):
        for i,(p,c) in enumerate(zip(PRODUCTS,COLORS)):
            y=groups[groups.Product==p].set_index('HeightGroup').loc[height_groups,k]
            bars=ax.bar(x+(i-2)*.145,y,width=.13,color=c,linewidth=.4,edgecolor='white')
            np.testing.assert_allclose([b.get_height() for b in bars],y,equal_nan=True)
        ax.set(xticks=x,xticklabels=['Low-rise\n1–21 m','Mid-rise\n>21–42 m','High-rise\n>42 m'],ylabel=label)
    for ax,letter in zip(axes.flat,'abcdef'):
        ax.text(-.14,1.04,letter,transform=ax.transAxes,fontweight='bold',fontsize=8)
        ax.grid(axis='y',linewidth=.4,color='#e1e5e8')
        ax.set_axisbelow(True)
    fig.legend(handles=[Patch(facecolor=c,label=p) for p,c in zip(PRODUCTS,COLORS)],loc='center',
               bbox_to_anchor=(.535,.0185),ncol=5,fontsize=6,handlelength=1.6,columnspacing=.85,handletextpad=.35)
    fig.canvas.draw()
    rend=fig.canvas.get_renderer()
    bounds=[a.get_tightbbox(rend) for a in axes.flat]+[l.get_window_extent(rend) for l in fig.legends]
    for i,b in enumerate(bounds):
        assert fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1)
        assert not any(b.overlaps(c) for c in bounds[:i])
    for ext in (['png'] if verify_template else ['png','svg','pdf']):
        fig.savefig(stem.with_suffix('.'+ext),dpi=600)
    plt.close(fig)


if __name__ == '__main__':
    plt.rcParams.update({'font.family':'Arial','font.size':7,'svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
                         'legend.frameon':False,'axes.unicode_minus':True})
    draw(OUT, OUT/'SI_Fig4')
