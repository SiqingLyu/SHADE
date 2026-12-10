import datetime as dt
import tempfile
import unittest
from pathlib import Path
import numpy as np
from rasterio.transform import from_bounds
from common import ROOT,LOW24,read_json,production_dates,representative_dates,atomic_tif,product_path
from inputs import grid_spec
from joint_reader import utc_pair_to_bjt,joint_bjt_window
from experiment import arguments

class NineCityContract(unittest.TestCase):
    def test_calendar_boundary_and_representatives(self):
        cfg=read_json(ROOT/'config.json');dates=production_dates(cfg)
        self.assertEqual(len(dates),366)
        self.assertEqual(dates[0],dt.date(2017,12,31))
        self.assertEqual(dates[-1],dt.date(2018,12,31))
        self.assertEqual(len(representative_dates(dates,cfg)),36)
        self.assertEqual(len(production_dates(cfg,[1],[5,15,25])),3)

    def test_frozen_reference_grid_not_metric_regridding(self):
        cfg=read_json(ROOT/'config.json');s=read_json(ROOT/'sites.json')[0]
        g=grid_spec(s,'building',[],cfg)
        self.assertEqual(g['output_shape'],s['building_reference_grid']['shape'])
        self.assertEqual(g['out_transform'],s['building_reference_grid']['transform'])

    def test_six_devices_and_unique_city_membership(self):
        self.assertEqual(arguments(['plan']).devices,list(range(6)))
        inv=read_json(ROOT/'city_patch_inventory.json')
        self.assertEqual([x['patch_count'] for x in inv['cities']],[9,7,57,16,14,10,13,9,15])
        self.assertEqual(inv['unique_patches'],150)

    def test_bit_conversion_every_hour(self):
        for local in range(24):
            prev=(1<<(local+16)) if local<8 else 0
            curr=(1<<(local-8)) if local>=8 else 0
            self.assertEqual(int(utc_pair_to_bjt(prev,curr)),1<<local)

    def test_joint_nearest_zeros_bjt_and_representative_selection(self):
        with tempfile.TemporaryDirectory() as td:
            # date Jan1 uses UTC Dec31/Jan1, while representative Jan5 uses Jan4/Jan5.
            for date in [dt.date(2017,12,31),dt.date(2018,1,1),dt.date(2018,1,4),dt.date(2018,1,5)]:
                for product in ['building','terrain']:
                    shape=(4,4) if product=='building' else (2,2)
                    a=np.full(shape,LOW24,np.uint32)
                    if product=='terrain':a[0,0]=0
                    if date.day==5 and product=='building':a[:]=1
                    tags=dict(DATE_UTC=date.isoformat(),ELIGIBLE_UTC_BITMASK=LOW24)
                    atomic_tif(product_path(td,'P',product,date),a,from_bounds(0,0,1,1,shape[1],shape[0]),tags,valid=np.ones(shape,bool))
            daily,valid,_=joint_bjt_window(td,'P',dt.date(2018,1,1))
            rep,validrep,_=joint_bjt_window(td,'P',dt.date(2018,1,1),representative=True)
            self.assertTrue(valid.all() and validrep.all())
            self.assertTrue((daily[:2,:2]==0).all())
            self.assertEqual(int(daily[3,3]),LOW24)
            self.assertEqual(int(rep[3,3]),255|256)

if __name__=='__main__':unittest.main(verbosity=2)
