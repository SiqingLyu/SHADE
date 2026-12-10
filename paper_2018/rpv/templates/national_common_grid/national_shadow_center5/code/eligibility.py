"""Recover each source's solar eligibility from the frozen roof membership and native grid.
The downloaded product independently records the intersection of those two eligibility masks.
"""
import json
import sys
from zipfile import ZipFile
import numpy as np
from job import OUT

PACKAGE=OUT.parents[1]/"National_Shadow_2018_center5"
sys.path.insert(0,str(PACKAGE/"roof_area_2018_v3"))
from datetime import datetime,timedelta,timezone
from pathlib import Path
from solar_utc import sun_vector_utc

def weights(roof):
    cache=OUT/"qa/roof_solar_locations.npz"
    if not cache.exists():
        grids=json.loads((PACKAGE/"roof_area_2018_v3/grids.json").read_text("utf-8"))
        with ZipFile(PACKAGE/"national_terrain_patch_check/terrain_roof_demand_2018.zip") as f:
            x0,y0,dx,dy=json.loads(f.read("index.json"))["reference"]
        archive=Path("__ROOT_GRID_ARCHIVE__/V100_joint_v4/geometry")
        cells=[]; terrain=[]; building=[]; areas=[]
        centres=[]
        for key,g in sorted(grids.items()):
            with np.load(archive/f"CBRA_2018_{key}.npz") as z:
                cell=z["cell"]; good=cell>=0
                r,c=np.divmod(z["flat"][good],g["shape"][1]);cell=cell[good]
            if not len(cell):continue
            a,_,west,_,e,north=g["transform"][:6]
            x=west+(c+.5)*a;y=north+(r+.5)*e
            x=x0+(np.floor((x-x0)/dx)+.5)*dx
            y=y0-(np.floor((y0-y)/dy)+.5)*dy
            tag=np.floor(x*2).astype("int32")*1000+np.floor(y*2).astype("int32")
            lat=north+r*e
            mass=(6378137.**2*np.deg2rad(a)*(np.sin(np.deg2rad(lat))-np.sin(np.deg2rad(north+(r+1)*e)))).astype("float32")
            codes,inverse=np.unique(cell.astype("int64")*1000000+tag,return_inverse=True)
            cells.append((codes//1000000).astype("int32"));terrain.append((codes%1000000).astype("int32"))
            building.append(np.full(len(codes),len(centres),dtype="int32"))
            centres.append([float(v.replace("p","."))+.25 for v in key.split("_")])
            areas.append(np.bincount(inverse,weights=mass))
        np.savez(cache.with_suffix(".tmp.npz"),cell=np.concatenate(cells),terrain=np.concatenate(terrain),
                 building=np.concatenate(building),mass=np.concatenate(areas),centres=centres)
        cache.with_suffix(".tmp.npz").replace(cache)
    with np.load(cache) as z: data={k:z[k] for k in z.files}
    np.testing.assert_allclose(np.bincount(data["cell"],weights=data["mass"],minlength=len(roof)),roof,rtol=2e-7,atol=.12)
    return data

def masks(data,date):
    def solar(x,y,offset):
        start=datetime.combine(date,datetime.min.time(),tzinfo=timezone.utc)
        result=np.zeros(len(x),dtype="uint32")
        for h in range(24):
            height=sun_vector_utc(start+timedelta(hours=h-offset),y,x)[:,2]
            result|=(height>np.sin(np.deg2rad(5))).astype("uint32")<<h
        return result
    tags,idx=np.unique(data["terrain"],return_inverse=True)
    b=solar(*data["centres"].T,8)[data["building"]]
    x=(tags//1000)/2+.25;y=(tags%1000)/2+.25
    utc=solar(x,y,0)
    terrain=(((utc&65535)<<8)|(utc>>16)) & solar(x,y,8)
    return b,terrain[idx]

def sums(data,mask,bit,n):
    keep=(mask&bit)!=0
    return np.bincount(data["cell"][keep],weights=data["mass"][keep],minlength=n).astype("float32")

