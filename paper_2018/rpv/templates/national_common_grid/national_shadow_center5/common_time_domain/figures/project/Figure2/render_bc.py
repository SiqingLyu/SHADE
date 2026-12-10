"""Fig. 2b and 2c on the unified 2,261,431-cell master domain.
b: archived definition (pv_latitude_diff_yoz_v3.py): 7 density windows, 5° lat bands,
   <=15,000 random grids/group (seed 42), mean of grid DR. Current sign DR=100*(S-D)/D.
c: rooftop-area shares by DR bin within urban (GUB) / non-urban grids with defined DR;
   rings = share of roof area with DR<=0 (under) and DR>0 (over).
Layout follows Revised_Figures_20261123_submission_copy_v3.pptx slide 2."""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
src=Path(sys.argv[1]); out=Path(sys.argv[2]); (out/'artwork').mkdir(parents=True,exist_ok=True); (out/'source_data').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':7.5,'svg.fonttype':'none','pdf.fonttype':42,
    'text.color':'#283943','axes.labelcolor':'#283943','xtick.color':'#283943','ytick.color':'#283943'})
z=np.load(src)
# ---------- b ----------
b=pd.read_csv(out/'source_data/Fig2b_latitude_density_meanDR_original_definition.csv')
b.to_csv(out/'source_data/Fig2b_source.csv',index=False,encoding='utf-8-sig')
cmap=LinearSegmentedColormap.from_list('dr',[(0,'#2F55A4'),(.55,'#9DB0DA'),(.82,'#DCDDE3'),(.9,'#EDE3D6'),(1,'#F2BFA8')])
lo,hi=-22.,4.
def col(v): return cmap(np.clip((v-lo)/(hi-lo),0,1))
fig=plt.figure(figsize=(140/25.4,120/25.4),dpi=240)
ax=fig.add_axes([.0,.07,.92,.88],projection='3d')
dens=sorted(b.density_center.unique()); lab=['0–2.5','2.5–7.5','7.5–12.5','12.5–17.5','17.5–22.5','22.5–27.5','27.5–32.5']
cub=[];cols=[]
for r in b.itertuples():
    j=dens.index(r.density_center); x0=r.lat_low; v=r.mean_DR
    for yy in [j,j+1]: pass
    ax.plot([x0,x0+5,x0+5,x0,x0],[j,j,j+1,j+1,j],[0]*5,color=(.55,.6,.68,.35),lw=.4)
    cub.append([x0+.6,j+.15,min(0,v),3.8,.7,abs(v) if abs(v)>0.05 else .05]); cols.append(col(v))
cub=np.array(cub)
bars=ax.bar3d(*cub.T,color=cols,shade=False,edgecolor=(.33,.42,.56,.7),linewidth=.4,zsort='average')
ax.set_xlim(52,18); ax.set_ylim(0,7); ax.set_zlim(4,-23)
ax.set_box_aspect((2.0,1.7,1.3)); ax.view_init(elev=24,azim=-50)
ax.set_xticks(np.arange(22.5,50,5),[f'[{v}, {v+5})' if v<45 else '[45, 50]' for v in range(20,50,5)])
ax.set_yticks(np.arange(.5,7,1),lab); ax.set_zticks([0,-5,-10,-15,-20])
ax.zaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p:f'{v:.0f}%'.replace('-','−')))
for a,s in [('x',7),('y',6.8),('z',7.5)]: ax.tick_params(axis=a,labelsize=s,pad=1)
ax.set_xlabel('Latitude',labelpad=8); ax.set_ylabel('Building density (%)',labelpad=12)
ax.zaxis.set_rotate_label(False); ax.set_zlabel('DR',labelpad=6,rotation=90)
for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
    axis.set_pane_color((.98,.98,.98,.2)); axis._axinfo['grid'].update(color=(.7,.72,.73,.6),linewidth=.45)
fig.text(.015,.975,'b',ha='left',va='top',fontsize=10,fontweight='bold')
fig.text(.05,.975,'DR distributes along latitude group by building intensity',ha='left',va='top',fontsize=8.6,fontweight='bold')
def save(fig,stem):
    for ext in ['png','pdf','svg']: fig.savefig(out/f'artwork/{stem}.{ext}',dpi=600)
    fig.savefig(out/f'artwork/{stem}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    p=out/f'artwork/{stem}.svg'; p.write_text(p.read_text(encoding='utf-8').replace('Liberation Sans','Arial'),encoding='utf-8')
save(fig,'Fig2b_latitude_density_meanDR'); plt.close(fig)
# ---------- c ----------
D=z['physical']; dr=z['dr_physical']; roof=z['roof']; g=z['gub']
edges=[(-40,-35,True)]+[(l,l+5,False) for l in range(-35,10,5)]
labels=['[−40,−35]']+[f'({l},{l+5}]'.replace('-','−') for l in range(-35,10,5)]
rec=[];ring=[]
for cls,m0 in [('Urban',g),('Non-urban',~g)]:
    eligible=m0&np.isfinite(dr); m=eligible&(dr!=0)&(dr>=-40)&(dr<=10); tot=roof[m].sum()
    for (l,r,inc),lb in zip(edges,labels):
        sel=m&((dr>=l) if inc else (dr>l))&(dr<=r)
        rec.append(dict(sample_class=cls,bin=lb,DR_left=l,DR_right=r,left_closed=inc,cells=int(sel.sum()),roof_m2=roof[sel].sum(),share=roof[sel].sum()/tot,class_roof_m2=tot))
    out_rng=eligible&((dr<-40)|(dr>10))
    ring.append(dict(sample_class=cls,cells=int(m.sum()),roof_m2=tot,under_share=roof[m&(dr<=0)].sum()/tot,over_share=roof[m&(dr>0)].sum()/tot,
                     all_group_cells=int(eligible.sum()),all_group_roof_m2=roof[eligible].sum(),outside_minus40_plus10_share=roof[out_rng].sum()/roof[eligible].sum(),pooled_DR=100*(z['static_physical'][m0].sum()/D[m0].sum()-1)))
c=pd.DataFrame(rec); rg=pd.DataFrame(ring)
c.to_csv(out/'source_data/Fig2c_histogram_source.csv',index=False,encoding='utf-8-sig'); rg.to_csv(out/'source_data/Fig2c_rings_source.csv',index=False,encoding='utf-8-sig')
C=dict(uu='#C5D9EC',un='#3E6894',ou='#F6D3BC',on='#CC7638')
fig=plt.figure(figsize=(140/25.4,66/25.4),dpi=240)
ax=fig.add_axes([.10,.27,.58,.58])
x=np.arange(len(labels)); w=.38
for cls,off,(cu,co) in [('Urban',-w/2,(C['uu'],C['ou'])),('Non-urban',w/2,(C['un'],C['on']))]:
    s=c[c.sample_class==cls].share.values*100
    colours=[cu if r<=0 else co for r in c[c.sample_class==cls].DR_right.values]
    ax.bar(x+off,s,w,color=colours,edgecolor='#5a6570',linewidth=.5)
ax.set_xticks(x,labels,rotation=35,ha='right',fontsize=7); ax.set_ylabel('Roof-area share (%)',fontsize=8)
ymax=np.ceil(c.share.max()*10)/10*100; ax.set_ylim(0,max(55,ymax+3)); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p:f'{v:.0f}%'))
ax.grid(axis='y',ls=':',lw=.5,color='#999'); ax.set_axisbelow(True)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
ax.set_xlabel('DR (%)',fontsize=8)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc=C[k],ec='#5a6570',lw=.5,label=t) for k,t in [('uu','Underestimation in urban areas'),('un','Underestimation in non-urban areas'),('ou','Overestimation in urban areas'),('on','Overestimation in non-urban areas')]],
          loc='upper left',frameon=False,fontsize=7,handlelength=1.2,borderaxespad=.2)
for i,(cls,cu,co) in enumerate([('Urban',C['uu'],C['ou']),('Non-urban',C['un'],C['on'])]):
    r=rg[rg.sample_class==cls].iloc[0]
    a2=fig.add_axes([.74,.52-.42*i,.22,.4])
    a2.pie([r.under_share,r.over_share],colors=[cu,co],startangle=90,counterclock=True,wedgeprops=dict(width=.28,edgecolor='white',linewidth=.5))
    a2.text(0,0,cls,ha='center',va='center',fontsize=7.5)
    a2.text(-1.25,1.05,f'{100*r.under_share:.1f}%',ha='right',fontsize=7.5); a2.text(1.25,1.05,f'{100*r.over_share:.1f}%',ha='left',fontsize=7.5)
fig.text(.015,.975,'c',ha='left',va='top',fontsize=10,fontweight='bold')
fig.text(.05,.975,'Influenced roof area ratio in urban and non-urban area',ha='left',va='top',fontsize=8.6,fontweight='bold')
save(fig,'Fig2c_histogram_rings'); plt.close(fig)
print(rg.to_string()); print(c.pivot(index='bin',columns='sample_class',values='share').loc[labels].round(4).to_string())
