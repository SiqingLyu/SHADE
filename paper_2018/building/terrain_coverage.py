"""Read BJT representative terrain from one UTC24 file and inventory the 36 source dates."""
import os
import argparse
import csv
import datetime as dt
import math
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from common import atomic_json,read_json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"vendor"))
from solar_utc import sun_vector_utc

NAME=re.compile(r"^(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)_(\d{8})_terrain_only_sunlitbit_utc24_30m_uint32\.tif$")
VERSION="terrain_cpu_polar_nodata_zero_hotfix_v2_20261015"
SIGNATURE="dbc40d67e16899d3cf6e92e040ea1c31b990e95c2a149c616fa4f2faa4ac3e45"


def needed_tiles(grids):
    tiles=set()
    for spec in grids.values():
        a,_,x,_,e,y=spec["transform"][:6]
        h,w=spec["shape"]
        # Downstream uses roof pixel centres. The outer raster edge may slightly exceed half a degree.
        for ix in range(math.floor(2*(x+a*.5)),math.floor(2*(x+(w-.5)*a))+1):
            for iy in range(math.floor(2*(y+(h-.5)*e)),math.floor(2*(y+.5*e))+1):
                tiles.add((ix/2,iy/2))
    return sorted(tiles)


def masks(date,coords):
    arr=np.asarray(coords)
    word=np.zeros(len(coords),np.uint32)
    for h in range(24):
        when=dt.datetime.combine(date,dt.time(h,tzinfo=dt.timezone.utc))
        z=sun_vector_utc(when,arr[:,1]+.25,arr[:,0]+.25)[:,2]
        word|=((z>math.sin(math.radians(5))).astype(np.uint32)<<h)
    return word


@lru_cache(maxsize=8192)
def bjt_eligibility(date,lon,lat,source_utc):
    if not 0<=source_utc<1<<24:
        raise ValueError("Invalid 24-hour terrain eligibility mask")
    # BJT 08..23 is exact. For BJT 00..07 the shadow geometry comes from
    # tomorrow at the same BJT hour, while the target morning must also clear 5 degrees.
    morning=0
    previous=date-dt.timedelta(days=1)
    for h in range(8):
        if source_utc & (1<<(16+h)):
            instant=dt.datetime.combine(previous,dt.time(16+h,tzinfo=dt.timezone.utc))
            if sun_vector_utc(instant,lat+.25,lon+.25)[2]>math.sin(math.radians(5)):
                morning|=1<<h
    return ((source_utc & 0xffff)<<8)|morning


def read_terrain_bjt(src,date,window=None):
    """Return BJT24 sunlit words, spatial validity and effective eligible-hour bits.

    Call on a single native terrain tile before nearest-neighbour mosaicking.
    The UTC file has the same calendar date as the requested BJT representative.
    """
    t=src.tags()
    if (date.day not in (5,15,25) or t["DATE_UTC"]!=date.isoformat()
            or "1=sunlit" not in t["BIT_SEMANTICS"] or "bit0=UTC00" not in t["BIT_SEMANTICS"]
            or float(t["MINIMUM_SOLAR_ELEVATION_DEG"])!=5 or src.dtypes[0]!="uint32"):
        raise ValueError("Expected the UTC24 sunlit terrain product for this representative date")
    eligible=bjt_eligibility(date,float(t["LON0"]),float(t["LAT0"]),int(t["ELIGIBLE_UTC_BITMASK"]))
    word=src.read(1,window=window)
    bjt=((word & np.uint32(0xffff))<<np.uint32(8))|((word>>np.uint32(16)) & np.uint32(0xff))
    return bjt & np.uint32(eligible),src.read_masks(1,window=window)>0,eligible


def headers(path,lon,lat,date,expected):
    with rasterio.open(path) as f:
        t=f.tags()
        if not (t.get("ALGORITHM_VERSION")==VERSION and t.get("CPU_TERRAIN_SIGNATURE")==SIGNATURE and
                float(t["MINIMUM_SOLAR_ELEVATION_DEG"])==5 and float(t["LON0"])==lon and float(t["LAT0"])==lat
                and int(t["ELIGIBLE_UTC_BITMASK"])==expected and t["DATE_UTC"]==date.isoformat()
                and "1=sunlit" in t["BIT_SEMANTICS"] and "bit0=UTC00" in t["BIT_SEMANTICS"] and f.crs.to_epsg()==4326
                and f.count==1 and f.dtypes[0]=="uint32" and f.nodata is None
                and f.bounds.left<lon+.25<f.bounds.right and f.bounds.bottom<lat+.25<f.bounds.top):
            raise ValueError(f"Unexpected product tags or grid in {path}")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--terrain",type=Path,default=Path(os.path.join(os.environ.get('SHADE_SERVER_ROOT', os.environ.get('SHADE_DATA_ROOT', '.')), '2_Shadow/Shadow_buildings_2024/ChinaShadow/terrain_only')))
    cli.add_argument("--report",type=Path,required=True)
    cli.add_argument("--headers",action="store_true",help="Verify every contributing file's tags; reads headers only")
    args=cli.parse_args()
    root=args.terrain/"2018"
    if not root.is_dir():cli.error(f"Missing {root}")
    coords=needed_tiles(read_json(HERE/"inventory.json")["grids"])
    index={};target=set(coords)
    for f in root.rglob("*.tif"):
        m=NAME.fullmatch(f.name)
        if not m:continue
        xy=float(m[1]),float(m[2])
        if xy not in target:continue
        key=(*xy,m[3])
        if key in index:raise ValueError(f"Duplicate input: {index[key]} and {f}")
        index[key]=f
    if not index:raise ValueError("No matching 2018 terrain rasters")
    args.report.mkdir(parents=True,exist_ok=True)
    stats=Counter();checked=0
    with (args.report/"missing_terrain.csv.part").open("w",encoding="utf-8",newline="") as out:
        writer=csv.writer(out);writer.writerow(["expected_filename","BJT_date","required_UTC_bitmask","period"])
        for m in range(1,13):
            for day in (5,15,25):
                rep=dt.date(2018,m,day)
                eligibility=masks(rep,coords)
                for (x,y),mask in zip(coords,eligibility):
                    p=index.get((x,y,rep.strftime("%Y%m%d")))
                    if p is None:
                        name=f"{x:.1f}_{y:.1f}_{rep:%Y%m%d}_terrain_only_sunlitbit_utc24_30m_uint32.tif"
                        writer.writerow([name,rep.isoformat(),int(mask),"representative_UTC24"])
                        stats["missing_tile_dates"]+=1
                    else:
                        stats["present_tile_dates"]+=1
                        if args.headers:
                            headers(p,x,y,rep,int(mask))
                            checked+=1
    (args.report/"missing_terrain.csv.part").replace(args.report/"missing_terrain.csv")
    result=dict(terrain_tiles_over_roof_tile_extents=len(coords),headers_verified=checked,counts=stats,
                time_rule="For each BJT representative, use same-date UTC00..15 for BJT08..23 and same-date UTC16..23 as next-day same-hour terrain for BJT00..07; retain 5-degree eligibility.",
                scope="All 2018 national roof-tile pixel-centre bounding boxes. Includes empty roof areas. Nearest spatial mosaic and raster validity masks still required at integration.")
    atomic_json(args.report/"terrain_coverage.json",result)
    print(result)


if __name__=="__main__":main()
