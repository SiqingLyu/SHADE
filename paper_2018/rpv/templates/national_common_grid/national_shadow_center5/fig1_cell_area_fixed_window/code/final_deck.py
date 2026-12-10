"""Render the author's fixed ten-hour choice. Spatial graphics share the corrected density calculation."""
import json
from copy import deepcopy
from math import log
from zipfile import ZipFile,ZIP_DEFLATED
from io import BytesIO
from lxml import etree as E
import pandas as pd
from PIL import Image
from data import SRC,QA,OUT,PRE
from figure import art,template,b3,change_text,OLDXL,NEWXL,norm,SOURCE,TARGET,NS
def main():
    art.SRC=SRC
    v=pd.read_csv(SRC/'AB_national_36_hourly.csv')
    d=pd.read_csv(SRC/'AB_national_36_date_summary.csv')
    assert v.groupby('site').size().eq(360).all() and d['count'].eq(10).all()
    assert v.loc[v.date_UTC=='2018-02-15','valid'].all()
    with ZipFile(SOURCE) as z:
        def im(i):return Image.open(BytesIO(z.read(f'ppt/media/image{i}.png'))).convert('RGBA')
        # The representative-day points are all observed; the annual means and ranges
        # include the assigned values. Use the same style and native axes as version b.
        fig=art.barefig(3029,1580,600)
        a=art.set_axes(fig,(300,739,1891,1263),(0,365),(0,1))
        for y in [0,.25,.5,.75,1]:a.axhline(y,linewidth=.43,color='#E3E7EA',clip_on=False)
        for site,color in [('A','#2FA450'),('B','#5C6771')]:
            q=d[d.site==site]
            x=(pd.to_datetime(q.date_UTC)-pd.Timestamp('2018-01-01')).dt.days.to_numpy()
            a.fill_between(x,q['min'].to_numpy(),q['max'].to_numpy(),color=color,alpha=.16,lw=0,zorder=2,clip_on=False)
            a.plot(x,q['mean'],color=color,linewidth=.96,marker='o',markersize=1.5,markeredgewidth=0,zorder=4,clip_on=False)
        a.axvline(45.19,color='#9099A1',ls=(0,(3.5,3)),lw=.6,zorder=5,clip_on=False)
        time=art.overlay(im(1),art.raster(fig),[(304,720,1891,1268)])
        scatter,maximum=b3(im(2))
        updated={f'ppt/media/image{i}.png':art.png(img) for i,img in [(1,time),(2,scatter),(3,art.b1(im(3)))]}
        slide=E.fromstring(z.read('ppt/slides/slide1.xml'));sh=template.shapes(slide)
        titles={135:('Physical RPV loss caused by surface shadow across China','Physical RPV loss from terrain-building shadow across China'),
                137:('Temporal and spatial surface-shadow effects around Beijing','Spatiotemporal effects of terrain-building shadow around Beijing')}
        for ident,(before,after) in titles.items():
            assert template.textval(sh[ident])==before
            change_text(sh[ident],after)
            template.move(sh[ident],dw=4.5)
        note=deepcopy(sh[236])
        props=note.find('./p:nvSpPr/p:cNvPr',NS);props.set('id',str(max(sh)+1));props.set('name','Unsimulated hours assumption')
        change_text(note,'Unsimulated hours assigned 100% affected roof area')
        tr=template.transform(note);off=tr.find('a:off',NS);ext=tr.find('a:ext',NS)
        off.set('x',str(round(93.4*template.EMU)));off.set('y',str(round(66.9*template.EMU)))
        ext.set('cx',str(round(81.2*template.EMU)))
        for paragraph in note.xpath('./p:txBody/a:p/a:pPr',namespaces=NS):paragraph.set('algn','ctr')
        sh[236].addnext(note)
        pic=sh[3].find('p:spPr/a:xfrm/a:ext',NS);grp=sh[2].find('p:grpSpPr/a:xfrm',NS)
        scale=int(grp.find('a:ext',NS).get('cx'))/int(grp.find('a:chExt',NS).get('cx'))
        w=int(pic.get('cx'))/template.EMU*scale*.495*.315
        h=int(pic.get('cy'))/template.EMU*scale*.199
        base=pd.read_csv(PRE/'source_data/AB_grid_values.csv').set_index('label');cur=pd.read_csv(SRC/'AB_grid_values.csv').set_index('label')
        for i,site in [(58,'A'),(59,'B')]:template.move(sh[i],dx=w*(norm(cur.loc[site,'building_density_pct'],NEWXL)-norm(base.loc[site,'building_density_pct'],OLDXL)))
        for i,x in zip(range(47,51),[0,20,40,60]):template.move(sh[i],dx=w*(norm(x,NEWXL)-norm(x,OLDXL)))
        prev=json.loads((PRE/'qa/scatter_display.json').read_text())['maximum']
        for i in [*range(60,65),*range(71,76)]:
            n=float(template.textval(sh[i]));template.move(sh[i],dy=h*(log(n)/log(prev)-log(n)/log(maximum)))
        updated['ppt/slides/slide1.xml']=E.tostring(slide,encoding='UTF-8',xml_declaration=True,standalone=True)
        with ZipFile(TARGET,'w',ZIP_DEFLATED) as dest:
            for member in z.infolist():dest.writestr(member,updated[member.filename] if member.filename in updated else z.read(member))
    with ZipFile(TARGET) as z,ZipFile(SOURCE) as prior:
        assert z.testzip() is None and set(updated)=={n for n in z.namelist() if z.read(n)!=prior.read(n)}
        assert len(template.shapes(E.fromstring(z.read('ppt/slides/slide1.xml'))))==len(sh)+1
        import re
        for i in range(1,6):
            shp=template.shapes(E.fromstring(z.read(f'ppt/slides/slide{i}.xml')))
            assert not any(re.search(r'surface[\s\-–‑]*shadow',template.textval(obj),re.I) for obj in shp.values())
    (QA/'artwork.json').write_text(json.dumps(dict(updated_zip_parts=list(updated),density_bins=37,relief_bins=35,maximum_bin_count=maximum,selected_UTC_hours=list(range(10)),unmodelled_value=1),indent=2),'utf8')
if __name__=='__main__':main()
