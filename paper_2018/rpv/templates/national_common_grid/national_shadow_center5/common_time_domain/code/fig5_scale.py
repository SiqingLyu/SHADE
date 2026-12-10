"""Keep all 32 observations inside each Fig. 5b axis, retaining the native editable objects."""
from physical import OUT
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as ET
import json,numpy as np
def fix(p):
    with ZipFile(p) as z:
        part='ppt/slides/slide5.xml';tree=ET.fromstring(z.read(part))
        nodes={}
        for s in tree.xpath('//*[local-name()="sp" or local-name()="cxnSp"]'):
            props=s.xpath('./*/*[local-name()="cNvPr"]')
            if props:nodes[int(props[0].get('id'))]=s
        def tr(i):return nodes[i].xpath('./*/*[local-name()="xfrm"]')[0]
        def y(i):return int(tr(i)[0].get('y'))
        def h(i):return int(tr(i)[1].get('cy'))
        def label(i):return nodes[i].xpath('.//*[local-name()="t"]')[0]
        checks=[]
        for axis,boxes,points,ticks in [(505,524,550,[518,520,522]),(582,601,627,[596,598,600]),(659,678,704,[673,675,677]),(736,754,780,[750,752]),(812,828,854,[825,827])]:
            low,high=y(axis),y(axis)+h(axis);pivot=min(ticks,key=lambda i:abs(y(i-1)-(low+high)/2))
            origin=y(pivot-1);anchor=int(label(pivot).text.replace('−','-'))
            pts=np.arange(points,points+32)
            centers=np.array([y(i)+h(i)/2 for i in pts]);r=max(h(i)/2 for i in pts)
            for stretch in (1,2,3,4,5):
                projected=origin+(centers-origin)/stretch
                if projected.min()>=low+r-1 and projected.max()<=high-r+1:break
            else:raise ValueError((axis,centers))
            if stretch>1:
                for i in pts:
                    v=origin+(y(i)+h(i)/2-origin)/stretch;tr(i)[0].set('y',str(round(v-h(i)/2)))
                for i in range(boxes,boxes+24):
                    pos=y(i);height=h(i)
                    tr(i)[0].set('y',str(round(origin+(pos-origin)/stretch)));tr(i)[1].set('cy',str(round(height/stretch)))
                for i in ticks:
                    value=int(label(i).text.replace('−','-'))
                    label(i).text=str(anchor+(value-anchor)*stretch).replace('-','−')
            checks.append(dict(axis=axis,stretch=stretch,points=len(centers),within_plot=True))
        tmp=p.with_suffix('.scale.pptx')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as new:
            for item in z.infolist():new.writestr(item,ET.tostring(tree,encoding='UTF-8',xml_declaration=True,standalone=True) if item.filename==part else z.read(item))
    tmp.replace(p);return checks
if __name__=='__main__':
    for scheme in ['Shi_geometry_Jacobson2018','annual_yield_optimal_2018']:
        dest=OUT/'eight_city'/scheme
        info=fix(dest/'figures/Fig5_c_editable.pptx')
        (dest/'qa_fig5_axis_limits.json').write_text(json.dumps(info),'utf8')
        print(scheme,info)

