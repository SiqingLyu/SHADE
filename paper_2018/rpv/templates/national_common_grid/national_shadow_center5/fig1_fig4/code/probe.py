from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
import numpy as np
import pandas as pd
import rasterio as rio
import json
from rasterio.windows import Window
OUT=Path(__file__).resolve().parents[1]
C=OUT.parent/'common_time_domain'
PROJECT=OUT.parents[2]
OLD=Path('__ROOT_FIGURE_INPUTS__/Figure1_alignment_Beijing_final/source_data')
M=Path('__ROOT_DRIVE_M__/OverallArea')
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
DECK=C/'figures/Figures1-5_c_20261130.pptx'
for s in ['qa','code','figures','source_data']:(OUT/s).mkdir(exist_ok=True)
def inspect():
    with ZipFile(DECK) as z:
        for i in [1,4]:
            root=E.fromstring(z.read(f'ppt/slides/slide{i}.xml'))
            records=[]
            for q in root.xpath('//p:sp|//p:pic|//p:grpSp|//p:graphicFrame',namespaces=NS):
                desc=q.find('./*/p:cNvPr',NS)
                tr=q.find('./*/a:xfrm',NS)
                text=' '.join(q.xpath('./p:txBody//a:t/text()',namespaces=NS))
                if tr is None:continue
                off=tr.find('a:off',NS);ext=tr.find('a:ext',NS)
                par=q.getparent().find('./*/p:cNvPr',NS)
                records.append([desc.get('id'),desc.get('name'),q.tag.split('}')[-1],par.get('id') if par is not None else '',*[round(float(val)/36000,3) for val in (off.get('x'),off.get('y'),ext.get('cx'),ext.get('cy'))],text,(q.xpath('.//a:blip/@r:embed',namespaces=NS) or [''])[0]])
            pd.DataFrame(records,columns=['id','name','type','parent','x','y','w','h','text','rid']).to_csv(OUT/'qa'/f'slide{i}_objects.csv',index=False,encoding='utf-8-sig')
    with rio.open(M/'Annual/2018_roof_area_total.tif') as ds:
        for row in pd.read_csv(OLD/'AB_grid_values.csv').itertuples():
            r,c=ds.index(row.longitude,row.latitude);print(row.label,row.grid_row,row.grid_col,r,c,row.roof_area_m2,ds.read(1,window=Window(c,r,1,1)).item(),ds.xy(r,c))
    for label in 'AB':
        with np.load(OLD/(label+'_roof_support_and_daily_words.npz')) as z:print(label,[(key,z[key].shape) for key in z.files])
if __name__=='__main__':inspect()
