"""Windowed downstream reader: nearest-align terrain, AND sunlight, UTC -> BJT.

No radiation/economic analysis and no separate building/terrain energy totals.
"""
import datetime as dt
from pathlib import Path
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from common import LOW24,product_path,dekad

def utc_pair_to_bjt(previous,current):
    """BJT h0..7 = previous UTC16..23; BJT h8..23 = current UTC0..15."""
    return ((np.asarray(previous,dtype=np.uint32)>>np.uint32(16)) |
            ((np.asarray(current,dtype=np.uint32)&np.uint32(65535))<<np.uint32(8))) & np.uint32(LOW24)

def joint_utc_window(root,patch,date,window=None):
    bpath=product_path(root,patch,'building',date)
    tpath=product_path(root,patch,'terrain',date)
    with rasterio.open(bpath) as b, rasterio.open(tpath) as t:
        if b.tags().get('DATE_UTC')!=date.isoformat() or t.tags().get('DATE_UTC')!=date.isoformat():
            raise ValueError('Date mismatch')
        data=b.read(1,window=window);valid=b.read_masks(1,window=window)>0
        tr=b.window_transform(window) if window is not None else b.transform
        # Packed words are labels: nearest ONLY. Zero is valid, never src_nodata=0.
        with WarpedVRT(t,crs=b.crs,transform=tr,width=data.shape[1],height=data.shape[0],
                       resampling=Resampling.nearest,dtype='uint32') as aligned:
            terrain=aligned.read(1);valid &= aligned.read_masks(1)>0
        eligible=int(b.tags()['ELIGIBLE_UTC_BITMASK']) & int(t.tags()['ELIGIBLE_UTC_BITMASK'])
    return (data & terrain & np.uint32(LOW24)),valid,eligible

def joint_bjt_window(root,patch,date,window=None,representative=False):
    """Apply 5/15/25 selection in BJT, NOT to the two UTC dates independently.

    Returns packed sunlight, spatial validity, eligible-hour mask. Weight with
    radiation/CF of the ACTUAL date; do not substitute representative radiation.
    Retain original full-chain roof indices/classes/areas from frozen caches.
    """
    selected=dekad(date)['representative'] if representative else date
    previous,valid0,eligible0=joint_utc_window(root,patch,selected-dt.timedelta(days=1),window)
    current,valid1,eligible1=joint_utc_window(root,patch,selected,window)
    return utc_pair_to_bjt(previous,current),valid0 & valid1,int(utc_pair_to_bjt(eligible0,eligible1))
