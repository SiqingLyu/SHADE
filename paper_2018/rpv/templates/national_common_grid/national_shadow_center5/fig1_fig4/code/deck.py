from probe import *
from artwork import build
from zipfile import ZIP_DEFLATED
from math import log
from lxml import etree as E
import hashlib
EMU=36000
def transform(shape):return shape.find('p:spPr/a:xfrm',NS)
def shapes(tree):return {int(q.find('./*/p:cNvPr',NS).get('id')):q for q in tree.xpath('//p:sp|//p:pic|//p:grpSp',namespaces=NS)}
def move(shape,dx=0,dy=0,dw=0):
    t=transform(shape);o=t.find('a:off',NS);sz=t.find('a:ext',NS)
    for k,shift in [('x',dx),('y',dy)]:o.set(k,str(int(o.get(k))+round(shift*EMU)))
    sz.set('cx',str(int(sz.get('cx'))+round(dw*EMU)))
def textval(shape):return ''.join(shape.xpath('./p:txBody//a:t/text()',namespaces=NS))
def main():
    target=OUT/'figures/Figures1-5_c_20261130.pptx'
    with ZipFile(DECK) as z:
        changed=build(z)
        a=E.fromstring(z.read('ppt/slides/slide1.xml'));sh=shapes(a)
        t=sh[233].find('.//a:t',NS);assert t.text=='Annual distribution'
        t.text='36 representative days';move(sh[233],dx=-1.8,dw=4.3)
        old=pd.read_csv(OLD/'AB_grid_values.csv').set_index('label')
        new=pd.read_csv(OUT/'source_data/AB_grid_values.csv').set_index('label')
        pic=sh[3].find('p:spPr/a:xfrm/a:ext',NS);grp=sh[2].find('p:grpSpPr/a:xfrm',NS)
        scale=int(grp.find('a:ext',NS).get('cx'))/int(grp.find('a:chExt',NS).get('cx'))
        h=int(pic.get('cy'))/EMU*scale*.199;w=int(pic.get('cx'))/EMU*scale*.495*.315
        for typ,ids,k,xrange in [('density',[58,59],'building_density_pct',73.5),('relief',[69,70],'terrain_relief_m',580)]:
            for i,s in zip(ids,'AB'):
                assert textval(sh[i])==s
                move(sh[i],dx=w*(new.loc[s,k]-old.loc[s,k])/xrange,dy=-h*(new.loc[s,'affected_roof_fraction']-old.loc[s,'affected_roof_fraction'])/1.07)
        m=json.loads((OUT/'qa/scatter_display.json').read_text())['maximum']
        for i in list(range(60,65))+list(range(71,76)):
            n=float(textval(sh[i]));move(sh[i],dy=h*(log(n)/log(105)-log(n)/log(m)))
        # The bitmap legend uses the same log normalization and tick positions as these native labels.
        a4=E.fromstring(z.read('ppt/slides/slide4.xml'));s4=shapes(a4);leader=s4[167];lab=s4[172];assert textval(lab)=='29.3%'
        # End the elbow close to the existing lower-right label. The upper tip lies
        # within the lower 29.3% sector, just inside its outer radius.
        tr=transform(leader);off=tr.find('a:off',NS);ext=tr.find('a:ext',NS)
        x0,y0,x1,y1=137.506,89.14,142.45,90.60
        off.set('x',str(round(x0*EMU)));off.set('y',str(round(y0*EMU)))
        dx=round((x1-x0)*EMU);dy=round((y1-y0)*EMU)
        ext.set('cx',str(dx));ext.set('cy',str(dy))
        path=leader.find('.//a:path',NS);path.set('w',str(dx));path.set('h',str(dy))
        for node,(x,y) in zip(path.xpath('.//a:pt',namespaces=NS),[(0,0),(0,dy),(dx,dy)]):node.set('x',str(x));node.set('y',str(y))
        move(lab,dy=-.38)
        xml=lambda tree:E.tostring(tree,encoding='UTF-8',xml_declaration=True,standalone=True)
        changed.update({'ppt/slides/slide1.xml':xml(a),'ppt/slides/slide4.xml':xml(a4)})
        with ZipFile(target,'w',ZIP_DEFLATED) as out:
            for member in z.infolist():out.writestr(member,changed.get(member.filename) if member.filename in changed else z.read(member))
    with ZipFile(target) as edited,ZipFile(DECK) as src:
        assert edited.testzip() is None
        diff=[n for n in edited.namelist() if src.getinfo(n).CRC!=edited.getinfo(n).CRC]
        assert set(diff)==set(changed)
        old4=shapes(E.fromstring(src.read('ppt/slides/slide4.xml')));new4=shapes(E.fromstring(edited.read('ppt/slides/slide4.xml')))
        assert {i for i in old4 if xml(old4[i])!=xml(new4[i])}=={167,172}
    (OUT/'qa/deck_edits.json').write_text(json.dumps(dict(changed_parts=diff,fig4_shapes=[167,172],fig4_sector_shape=162,leader_tip_mm=[x0,y0],leader_label_end_mm=[x1,y1]),indent=2),'utf8')
if __name__=='__main__':main()
