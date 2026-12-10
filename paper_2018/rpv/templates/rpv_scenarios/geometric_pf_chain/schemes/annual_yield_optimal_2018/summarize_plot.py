from run_revision import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.lines import Line2D

DATA=OUT/'source_data';ART=OUT/'figures'
DATA.mkdir(exist_ok=True);ART.mkdir(exist_ok=True)
STAGES=p.STAGES
LABELS=['Physical','Technical','Deployable','Net revenue']
NAMES=['Nanjing','Shanghai','Chongqing','Beijing','Shenyang','Guangzhou','Urumqi',"Xi’an"]
COLORS=['#BF9000','#277EAF','#7C7C7C','#548235']
plt.rcParams.update({'font.family':'Arial','font.size':6.5,'svg.fonttype':'none','pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'savefig.facecolor':'white'})

def save(fig,name):
    fig.canvas.draw()
    for ext in ['png','svg','pdf','tiff']:
        kwargs={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
        fig.savefig(ART/f'{name}_20261124.{ext}',dpi=600,**kwargs)
    fig.savefig(ART/f'{name}_preview.png',dpi=150)
    plt.close(fig)

def baseline():
    df=pd.read_csv(NEW/'eight_city/four_stage_DR_comparison.csv')
    df=df[df.scenario.eq('annual_yield_optimal_2018')].copy()
    assert len(df)==180
    np.testing.assert_allclose(df.DR,100*(df.static/df.dynamic-1),atol=1e-11)
    df.to_csv(DATA/'four_stage.csv',index=False,encoding='utf-8-sig')
    shares=df[df.type.isin(TYPES)].copy()
    shares['absolute_difference']=(shares.static-shares.dynamic).abs()
    shares['share_pct']=100*shares.absolute_difference/shares.groupby(['city','stage']).absolute_difference.transform('sum')
    np.testing.assert_allclose(shares.groupby(['city','stage']).share_pct.sum(),100,atol=1e-10)
    shares.to_csv(DATA/'Functional_difference_shares.csv',index=False,encoding='utf-8-sig')
    shares[shares.city.ne('Overall')].to_csv(DATA/'City_function_stage_shares.csv',index=False,encoding='utf-8-sig')
    return df,shares

def figures5_9():
    df,shares=baseline()
    # Keep the original context map and explanatory diagrams.
    # Quantitative panels are redrawn from the new table, with editable vector text.
    image=plt.imread(DELIVERY_BASE/'fig5_si9_figures/replacement_figures/Fig5_0.250.png')
    ih,iw=image.shape[:2]
    fig=plt.figure(figsize=(179/25.4,242/25.4))
    def ax(x,y,w,h):return fig.add_axes([x/179,1-(y+h)/242,w/179,h/242])
    def letter(x,y,t):fig.text(x/179,1-y/242,t,fontweight='bold',fontsize=8,va='top')
    a=ax(0,0,85,70);a.imshow(image[int(.045*ih):int(.281*ih),:int(.478*iw)]);a.axis('off');letter(1,1,'a')
    citycols=['#80B1C6','#E3A16F','#BE7E8B','#356089','#9E94C0','#C2B76D','#A1C38B','#AA9587']
    for k,typ in enumerate(['total',*TYPES]):
        r,c=divmod(k,3);b=ax(94+c*28,8+r*36,23,22)
        matrix=df[df.type.eq(typ)&df.city.ne('Overall')].pivot(index='city',columns='stage',values='DR').loc[CITIES,STAGES].to_numpy()
        stats=[]
        for j,vals in enumerate(matrix.T):
            q1,q3=np.quantile(vals,[.25,.75]);keep=vals[(vals>=q1-1.5*(q3-q1))&(vals<=q3+1.5*(q3-q1))]
            lo,q1,med,q3,hi=np.quantile(keep,[0,.25,.5,.75,1])
            stats.append(dict(med=med,q1=q1,q3=q3,whislo=lo,whishi=hi,fliers=[]))
            b.scatter(j+1+np.linspace(-.15,.15,8),vals,c=citycols,s=7,zorder=3,linewidth=0)
        b.bxp(stats,showfliers=False,widths=.5,patch_artist=True,boxprops=dict(facecolor='#DFE5E8',edgecolor='#82909A'),medianprops=dict(color='#293A45'))
        b.axhline(0,color='#BCC4CA',lw=.4)
        b.set_xticks(range(1,5),['P','T','D','N'],fontsize=5.5)
        b.tick_params(labelsize=5.5,length=2);b.set_ylabel('DR (%)' if c==0 else '',labelpad=1)
        b.text(.5,1.10,['City total','Rural residential','Urban residential','Industrial','Public'][k],transform=b.transAxes,ha='center',fontsize=5.8)
    letter(90,1,'b')
    handles=[Line2D([],[],marker='o',ls='',color=co,label=na,markersize=3) for co,na in zip(citycols,NAMES)]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.995,.835),fontsize=5.5,frameon=False)
    fig.text(94/179,1-72/242,'P, Physical; T, Technical; D, Deployable; N, Net revenue',fontsize=5.1)
    letter(1,76,'c')
    pooled=shares[shares.city.eq('Overall')]
    for i,stage in enumerate(STAGES):
        c=ax(3+45*i,82,37,30)
        vals=pooled[pooled.stage.eq(stage)].set_index('type').loc[TYPES].share_pct.to_numpy()
        wedges,_=c.pie(vals,startangle=90,counterclock=False,colors=COLORS,wedgeprops=dict(width=.5,edgecolor='white',linewidth=.5))
        for wedge,value in zip(wedges,vals):
            ang=np.deg2rad((wedge.theta1+wedge.theta2)/2)
            if value>=7:c.text(.75*np.cos(ang),.75*np.sin(ang),f'{value:.1f}',ha='center',va='center',fontsize=6,color='white')
        c.text(0,0,'Share\n(%)',ha='center',va='center',fontsize=6)
        c.text(0,1.16,LABELS[i],ha='center',fontsize=6.5)
        # Small components are reported in a separate line to prevent label overlap.
        small=', '.join(f'{TYPES[j].replace("urban_residential","Urban").replace("rural","Rural").replace("industry","Industrial")}: {v:.1f}' for j,v in enumerate(vals) if v<7)
        c.text(0,-1.27,small,ha='center',fontsize=4.8)
    fig.legend(handles=[Line2D([],[],marker='s',ls='',color=co,label=na,markersize=4) for co,na in zip(COLORS,['Rural residential','Urban residential','Industrial','Public'])],
        loc='upper center',bbox_to_anchor=(.5,.53),ncol=4,fontsize=6,frameon=False)
    d=ax(0,118,179,75);d.imshow(image[int(.514*ih):int(.805*ih)]);d.axis('off');letter(1,118,'d')
    econ=pd.read_csv(NEW/'eight_city/absolute_results.csv').query("scenario=='annual_yield_optimal_2018' and type=='total' and city!='Overall'")
    ew=econ.pivot(index='city',columns='method',values=['annual_income','net_revenue']).loc[CITIES]
    income=(ew['annual_income']['static']-ew['annual_income']['dynamic'])/1e9
    net=(ew['net_revenue']['static']-ew['net_revenue']['dynamic'])/1e9
    cost=net-income
    bridge=pd.DataFrame(dict(city=CITIES,revenue_contribution=income,cost_contribution=cost,net_difference=net))
    bridge.to_csv(DATA/'economic_bridge_billion_CNY.csv',index=False,encoding='utf-8-sig')
    e=ax(16,202,65,28);ys=np.arange(8)
    e.barh(ys,income,color='#6E90A5',height=.7)
    e.barh(ys,cost,left=np.where(income*cost>0,income,0),color='#B4BEC4',height=.7)
    e.scatter(net,ys,c='#253640',marker='D',s=8,zorder=4)
    e.set_yticks(ys,NAMES,fontsize=5.5);e.invert_yaxis();e.set_xlabel('Static − dynamic (billion CNY per year)',fontsize=6)
    e.axvline(0,color='#9CA8AE',lw=.6);e.tick_params(labelsize=5.5,length=2);letter(1,198,'e')
    e.legend(handles=[Line2D([],[],lw=4,color='#6E90A5',label='Revenue'),Line2D([],[],lw=4,color='#B4BEC4',label='Cost'),Line2D([],[],ls='',marker='D',color='#253640',label='Net')],fontsize=5.4,ncol=3,frameon=False,loc='upper left',bbox_to_anchor=(-.2,-.3))
    f=ax(113,202,55,28)
    mat=df[df.type.isin(TYPES)&df.city.ne('Overall')].pivot(index=['city','type'],columns='stage',values='DR')
    amplification=(mat.net_revenue.abs()-mat.physical.abs()).unstack('type').loc[CITIES,TYPES]
    amplification.to_csv(DATA/'Fig5f_amplification_pp.csv',encoding='utf-8-sig')
    cmap=LinearSegmentedColormap.from_list('muted',['#CEB18A','#F5F5F4','#426F8D'])
    im=f.imshow(amplification,cmap=cmap,norm=TwoSlopeNorm(vmin=min(-3,float(amplification.min().min())),vcenter=0,vmax=max(90,float(amplification.max().max()))),aspect='auto')
    f.set_yticks(ys,NAMES,fontsize=5.5);f.set_xticks(range(4),['Rural','Urban','Industrial','Public'],rotation=40,ha='right',fontsize=5.5);f.tick_params(length=0)
    for y in range(8):
        for x in range(4):
            v=amplification.iloc[y,x];f.text(x,y,f'{v:+.1f}',ha='center',va='center',fontsize=5.8,color='white' if v>55 else '#273640')
    for sp in f.spines.values():sp.set_visible(False)
    cb=fig.colorbar(im,cax=ax(170,202,1.5,28),ticks=[-3,0,30,60,90])
    cb.ax.tick_params(labelsize=5,length=1.5,pad=1);cb.ax.set_title('pp',fontsize=5.5,pad=3)
    letter(99,198,'f')
    save(fig,'Fig5_annual_yield_optimal_2018')
    # Reuse the collision-checked native Python city-donut layout.
    original=ROOT/'Figure5_city_function_donuts_20261123'
    sys.path.insert(0,str(original))
    code=(original/'draw_submission_donuts.py').read_text(encoding='utf-8')
    code=code.replace('pd.read_csv(HERE / "City_function_stage_shares.csv")',f'pd.read_csv(Path({str(DATA / "City_function_stage_shares.csv")!r}))')
    code=code.replace('stem = HERE / "City_stage_donuts_Nature_Communications"',f'stem = Path({str(ART / "SI_Fig9_annual_yield_optimal_2018_20261124")!r})')
    code=code.replace('HERE = Path(__file__).resolve().parent',f'HERE = Path({str(ART)!r})')
    code=code.replace('ax.text(3, 3.65, "Functional shares of absolute static–dynamic differences (%)",\n            fontsize=7.0, weight="bold", va="center")','')
    code=code.replace('ax.text(176.7, 3.65, "2018 model", fontsize=5.7, ha="right", va="center")','')
    code=code.replace('fig.savefig(stem.with_suffix(".png"), dpi=600)', 'fig.savefig(stem.with_suffix(".png"), dpi=600)\n    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression":"tiff_lzw"})')
    exec(compile(code,str(original/'draw_submission_donuts.py'),'exec'),dict(__file__=str(original/'draw_submission_donuts.py'),__name__='__main__'))

def sensitivity():
    rows=[]
    for city in CITIES:
        rows.append(pd.read_csv(OUT/'cities'/city/'chain_values.csv'))
        rows.append(pd.read_csv(OUT/'height'/city/'chain_values.csv'))
    data=pd.concat(rows).query("type=='total' and stage in @STAGES")
    pooled=data.groupby(['scenario','method','stage'],as_index=False).value.sum();pooled['city']='Pooled';pooled['type']='total'
    data=pd.concat([data,pooled])
    w=data.pivot(index=['city','scenario','stage'],columns='method',values='value').reset_index()
    w['DR']=100*(w.static/w.dynamic-1)
    parts=[]
    for label,base,scenarios in [('height','Predicted',['Reference']),('temporal','Study_baseline',['Daily_shadows']),('diffuse','Study_baseline',['Diffuse_added']),('radiation','Study_baseline',['ERA5','CERES','JiEA'])]:
        b=w[w.scenario.eq(base)].drop(columns='scenario')
        for case in scenarios:
            part=w[w.scenario.eq(case)].merge(b,on=['city','stage'],suffixes=('','_baseline'))
            part['experiment']=label;part['delta_DR_pp']=part.DR-part.DR_baseline
            part['dynamic_relative_change_pct']=100*(part.dynamic/part.dynamic_baseline-1)
            part['static_relative_change_pct']=100*(part.static/part.static_baseline-1)
            parts.append(part)
    paired=pd.concat(parts,ignore_index=True)
    assert len(paired)==216
    paired.to_csv(DATA/'sensitivity_paired_changes.csv',index=False,encoding='utf-8-sig')
    paired[paired.city.eq('Pooled')].round(4).to_csv(DATA/'SI_Tables17_20_pooled_4dp.csv',index=False,encoding='utf-8-sig')
    city=paired[paired.city.ne('Pooled')]
    city.groupby(['city','scenario']).delta_DR_pp.agg(lambda v:v.abs().max()).unstack('scenario').to_csv(DATA/'SI_Table21_city_max_abs_deltaDR.csv',encoding='utf-8-sig')
    stats=city.groupby('scenario').delta_DR_pp.agg(['mean','std','size'])
    assert stats['size'].eq(32).all();stats.to_csv(DATA/'SI_Fig10_32_pairs_mean_SD.csv',encoding='utf-8-sig')
    city.groupby(['scenario','stage']).delta_DR_pp.agg(['mean','std','size']).to_csv(DATA/'SI_Table22_stage_mean_SD.csv',encoding='utf-8-sig')
    script=DELIVERY_BASE/'fig5_si9_figures/plotting/redraw_si10.py'
    code=script.read_text(encoding='utf-8')
    code=code.replace('DF=pd.read_csv(DATA/"uncertainty_source_data_paired_changes.csv")',f'DF=pd.read_csv(Path({str(DATA / "sensitivity_paired_changes.csv")!r}))')
    code=code.replace('ART=PACKAGE/"replacement_figures"',f'ART=Path({str(ART)!r})').replace('QA=PACKAGE/"check_records"',f'QA=Path({str(DATA)!r})')
    code=code.replace('SI_Fig10_sensitivity_0.250','SI_Fig10_annual_yield_optimal_2018_20261124')
    code=code.replace('text(6,top,title,fontweight="bold",fontsize=7.3)','')
    code=code.replace('a.set_xlim(-39,1)', "v=DF[DF.city.eq('Pooled')][['DR','DR_baseline']].to_numpy(); low=min(-10.,np.floor(v.min()/10)*10); a.set_xlim(low,1)")
    code=code.replace('FixedLocator([-30,-20,-10,0])', "FixedLocator(np.arange(np.ceil(low/10)*10,1,10))")
    code=code.replace('f"{x:g}"', 'f"{x:.1f}".rstrip("0").rstrip(".")')
    code=code.replace('plt.close(fig)', "fig.savefig(ART/'SI_Fig10_preview.png',dpi=150)\nplt.close(fig)")
    tree=ast.parse(code)
    # Remove only the obsolete hardcoded old-weather numerical expectation.
    tree.body=[n for n in tree.body if not (isinstance(n,ast.Assert) and 'stat_text(k)' in ast.unparse(n))]
    # Axis bounds adapt to new scenario deltas; all eight points remain visible.
    assign=ast.parse("from matplotlib.ticker import MaxNLocator\nRANGES = {}\nfor case,block in DF.groupby('scenario'):\n v=block.delta_DR_pp.to_numpy(); lo=min(0,float(v.min())); hi=max(0,float(v.max())); span=max(hi-lo,.05); low=lo-.13*span; high=hi+.13*span; ticks=MaxNLocator(nbins=3).tick_values(low,high); RANGES[case]=((low,high),ticks[(ticks>low)&(ticks<high)])").body
    idx=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STATS' for t in n.targets))
    tree.body[idx:idx]=assign
    exec(compile(ast.fix_missing_locations(tree),str(script),'exec'),dict(__file__=str(script),__name__='__main__'))
    print(stats.to_string(),flush=True)

