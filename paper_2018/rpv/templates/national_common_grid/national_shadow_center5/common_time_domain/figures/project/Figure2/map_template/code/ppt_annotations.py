"""Preserve the current PPT's a-panel inset geometry as independent SVG artists."""
from common import *
from matplotlib.patches import Rectangle,Ellipse
from lxml import etree as E

def annotations(fig,origin_x=96,origin_y=6.5):
    layout=json.loads((ROOT/'build/ppt_slide2_layout.json').read_text(encoding='utf-8'))
    shapes=[s for s in layout['shapes'] if s['group']==['组合 109']]
    xml=E.fromstring((ROOT/'reference/slide2.xml').read_bytes())
    ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
    nodes={n.find('.//p:cNvPr',ns).get('name'):n for n in xml.findall('.//p:cxnSp',ns)}
    w,h=fig.get_size_inches()*25.4
    # Identity figure-position axes avoid reprojecting the native PPT annotations.
    ax=fig.add_axes([0,0,1,1],zorder=10);ax.set_xlim(0,w);ax.set_ylim(h,0);ax.axis('off')
    for s in shapes:
        x,y=s['x_mm']-origin_x,s['y_mm']-origin_y;sw,sh=s['width_mm'],s['height_mm']
        name=s['name'];number=int(name.split()[-1])
        if number in [110,111,112]:continue  # Three redundant native PPT short ticks.
        if s['kind']=='pic':
            im=ax.imshow(np.asarray(Image.open(ROOT/'reference'/s['media'])),extent=[x,x+sw,y+sh,y],
                interpolation='bilinear',zorder=11,aspect='auto');im.set_gid(f'a_terrain_inset_{number}')
            border=Rectangle((x,y),sw,sh,fc='none',ec='#626767',lw=.65,ls=(0,(5,3)),zorder=12,gid=f'a_terrain_inset_frame_{number}')
            ax.add_patch(border)
        elif name.startswith('椭圆'):
            ax.add_patch(Ellipse((x+sw/2,y+sh/2),sw,sh,angle=s['rotation_deg'],
                fc='none',ec='#262B2D',lw=.65,ls=(0,(5,3)),zorder=12,gid=f'a_highlight_ellipse_{number}'))
        elif s['text']:
            text=s['text'].replace(' | ','')
            ax.text(x+sw/2,y+sh/2,text,ha='center',va='center',fontsize=6.5,
                color='#42494B',zorder=13,gid=f'a_inset_label_{number}')
        elif s['kind']=='cxnSp':
            xf=nodes[name].find('p:spPr/a:xfrm',ns)
            xx=[x+sw,x] if xf.get('flipH')=='1' else [x,x+sw]
            yy=[y+sh,y] if xf.get('flipV')=='1' else [y,y+sh]
            ax.plot(xx,yy,color='#434A4D',lw=.65,ls=(0,(5,3)),zorder=10,gid=f'a_inset_leader_{number}')
    ax.set_xlim(0,w);ax.set_ylim(h,0);ax.set_aspect('auto')
    fig.canvas.draw()
    credit=next(t for t in fig.findobj(Text) if t.get_gid()=='a_basemap_source_text')
    tb=credit.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
    inset=next(im for im in ax.images if im.get_gid()=='a_terrain_inset_122')
    ib=inset.get_window_extent(fig.canvas.get_renderer())
    source_gap=(ib.y0-tb.y1)/fig.dpi*25.4
    assert source_gap>=.2,('Attribution overlaps the fixed-position terrain inset',source_gap)
    (ROOT/'build/native_annotations_QA.json').write_text(json.dumps(dict(
        source='Current PPT second slide, group geometry',original_positions_preserved=True,
        redundant_short_tick_shapes_omitted=[110,111,112],
        inset_images='Original terrain-only inset assets; not the finished national DR image',
        inset_labels_redrawn_as_live_text=True,source_credit_to_inset_gap_mm=source_gap),indent=2),encoding='utf-8')

def title_assets():
    # Titles remain separate from picture slots, exactly as in the PPT.
    titles=[('a','Overall distribution of DR',103.49294,3.49153,40.21756),
        ('c','DR distributes along latitude group by building intensity',3.63278,3.39208,76.95306),
        ('d','Influenced roof area ratio in urban and non-urban area',3.63278,84.69083,69.24972)]
    for letter,text,x,y,w in titles:
        fig=plt.figure(figsize=(w/25.4,5.98456/25.4),dpi=240)
        fig.text(.2/w,.5,letter+'.',ha='left',va='center',fontsize=8,fontweight='bold',gid=letter+'_panel_letter')
        fig.text(3.8/w,.5,text,ha='left',va='center',fontsize=7,fontweight='bold',gid=letter+'_panel_title')
        slot=dict(x_mm=x,y_mm=y,width_mm=w,height_mm=5.98456,crop={})
        check_export(fig,None,'Figure2'+letter+'_title_separate',slot=slot,transparent=True)
    labels=[('Figure2d_overestimation_separate','Overestimation',57.1,89.56702777777778,22.673583333333333,5.984555555555556,6.5),
        ('Figure2d_underestimation_separate','Underestimation',38.55,89.56702777777778,24.098472222222224,5.984555555555556,6.5),
        ('Figure2d_xlabel_separate','DR (%)',37.453722222222225,136.65594444444446,9.58238888888889,6.412027777777777,7)]
    for name,text,x,y,w,h,size in labels:
        fig=plt.figure(figsize=(w/25.4,h/25.4),dpi=240)
        fig.text(.5,.5,text,ha='center',va='center',fontsize=size,gid=name+'_text')
        check_export(fig,None,name,transparent=True,slot=dict(x_mm=x,y_mm=y,width_mm=w,height_mm=h,crop={}))
