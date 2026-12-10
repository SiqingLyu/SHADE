from data import OUT,PRE,QA
from pathlib import Path
import json
import tempfile
from PIL import Image,ImageChops
import win32com.client
def main():
    ppt=win32com.client.Dispatch('PowerPoint.Application')
    pres=ppt.Presentations.Open(str(OUT/'figures/Figures1-5_Fig1_20261130c.pptx'),True,False,False)
    try:
        assert pres.Slides.Count==5
        w,h=[round(v*600/72) for v in (pres.PageSetup.SlideWidth,pres.PageSetup.SlideHeight)]
        with tempfile.TemporaryDirectory(dir=QA) as td:
            tmp=Path(td)/'1.png'
            pres.Slides(1).Export(str(tmp),'PNG',w,h)
            with Image.open(tmp) as im:page=im.convert('RGB')
    finally:pres.Close()
    l,t,r,b=ImageChops.difference(page,Image.new('RGB',page.size,'white')).convert('L').point(lambda x:255 if x>5 else 0).getbbox()
    img=page.crop((max(0,l-30),max(0,t-30),min(w,r+30),min(h,b+30)))
    stem=OUT/'figures/Fig1_20261130c'
    img.save(stem.with_suffix('.png'),dpi=(600,600))
    img.save(stem.with_suffix('.tiff'),dpi=(600,600),compression='tiff_lzw')
    with Image.open(PRE/'figures/Fig1_20261130b.png') as old,Image.open(stem.with_suffix('.tiff')) as tif:
        assert old.size==img.size==tif.size
        assert ImageChops.difference(tif.convert('RGB'),img).getbbox() is None
        changed=ImageChops.difference(old.convert('RGB'),img).getbbox()
        assert changed
        # Numerical changes are restricted to the Beijing panel; the left title was revised.
        left=(0,round(img.height*.04),img.width//2,img.height)
        assert ImageChops.difference(old.convert('RGB').crop(left),img.crop(left)).getbbox() is None
    overview=img.copy();overview.thumbnail((1200,1000));overview.save(QA/'Figure1_review.png')
    crop=img.crop((round(.50*img.width),round(.38*img.height),img.width,round(.77*img.height)))
    crop.thumbnail((980,640));crop.save(QA/'b2_review.png')
    (QA/'export.json').write_text(json.dumps(dict(size=img.size,dpi=600,difference_bbox=changed,matched_TIFF=True),indent=2),'utf8')
if __name__=='__main__':main()
