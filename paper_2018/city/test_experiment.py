"""Scientific/IO regression tests; CUDA test runs only when explicitly requested."""
from __future__ import annotations
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from common import ROOT,LOW24,atomic_tif,bitcount,calendar_dates,dekad,digest,file_fingerprint,product_path,read_json,validate_tif
from inputs import prepare,grid_spec,coverage_mask,catalogue,source_headers,source_geometry,BUILDING_GEO_POLICY
from produce import source_modules,process_task

class CalendarAndContract(unittest.TestCase):
    def test_calendar_full_year_and_dekad_lengths(self):
        for year,expected in [(2018,365),(2020,366)]:
            dates=calendar_dates(year);self.assertEqual(len(dates),expected)
            periods={dekad(d)['id']:dekad(d) for d in dates}
            self.assertEqual(len(periods),36);self.assertEqual(sum(p['days'] for p in periods.values()),expected)
        self.assertEqual(dekad(dt.date(2018,2,28))['days'],8)
        self.assertEqual(dekad(dt.date(2018,1,31))['days'],11)

    def test_confirmed_nine_city_sites_and_cbra_contract(self):
        cfg=read_json(ROOT/'config.json');sites=read_json(ROOT/'sites.json')
        self.assertEqual(len(sites),150);self.assertEqual(len({s['id'] for s in sites}),150)
        self.assertEqual(len({c for s in sites for c in s['cities']}),9)
        self.assertEqual(cfg['floor_height_m'],3);self.assertEqual(cfg['representative_days'],[5,15,25])
        self.assertIn('CBRA_masked_2018',cfg['building_roots'][0]);self.assertNotIn('GBA',cfg['building_roots'][0])

    def test_frozen_sources_unchanged(self):
        for item in read_json(ROOT/'provenance.json')['files']:
            self.assertEqual(hashlib.sha256((ROOT/item['file']).read_bytes()).hexdigest(),item['sha256'])

    def test_popcount_and_upper_bits(self):
        a=np.array([[0,1,LOW24,1<<23]],np.uint32)
        np.testing.assert_array_equal(bitcount(a),[[0,1,24,1]])

    def test_user_cbra_p_decimal_filename(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'CBRA_NoS_101p5_22p8.tif';path.touch()
            rows=catalogue([temp],'building')
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['lon'],101.5);self.assertEqual(rows[0]['lat'],22.8)

class TinyInputs(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.cfg=read_json(ROOT/'config.json');self.cfg.update(building_resolution_m=1000.,buffer_degrees_each_side=.1)
        self.site=dict(id='TEST',region='test',city='synthetic',relief='test',longitude=116.2,latitude=37.5)
        self.transform=from_bounds(115.8,37.1,116.6,37.9,80,80)

    def tearDown(self):self.temp.cleanup()

    def fixture(self,kind,array,nodata=None,mask=None):
        if kind=='building':
            self.site.update(longitude=116.25,latitude=37.55)
            self.cfg['buffer_degrees_each_side']=0.
            self.cfg['window_degrees']=.4 # One source can cover rounded output pixel centres.
            self.transform=from_bounds(116.,37.3,116.5,37.8,80,80)
        path=self.root/('CBRA_NoS_116.0_37.3.tif' if kind=='building' else '116.0_37.5.tif')
        with rasterio.open(path,'w',driver='GTiff',width=80,height=80,count=1,dtype=array.dtype,
                           transform=self.transform,crs='EPSG:4326',nodata=nodata) as dst:
            dst.write(array,1)
            if mask is not None:dst.write_mask(mask)
        headers=source_headers(catalogue([self.root],kind),(115.7,37.,116.7,38.),kind)
        grid=grid_spec(self.site,kind,headers,self.cfg)
        return dict(site=self.site,product=kind,sources=headers,grid=grid,input_fingerprint=file_fingerprint([path]),
                    dates=['2018-01-05','2018-01-15','2018-01-25'])

    def test_floor_conversion_is_uncapped(self):
        a=np.zeros((80,80),np.uint16);a[20:60,20:60]=100
        task=self.fixture('building',a,nodata=65535);p=prepare(task,self.cfg)
        self.assertEqual(p.center_height.max(),300.)
        self.assertEqual(p.center_height.dtype,np.float32)

    def test_declared_nodata_and_external_mask_both_zeroed(self):
        a=np.full((80,80),4,np.uint16);a[20:35,20:35]=255;a[40:55,40:55]=100
        mask=np.full((80,80),255,np.uint8);mask[40:55,40:55]=0
        task=self.fixture('building',a,nodata=255,mask=mask);p=prepare(task,self.cfg)
        self.assertEqual(p.center_height.max(),12.)
        self.assertTrue(np.any(p.center_height==0))

    def test_filename_overrides_missing_and_wrong_georeferencing(self):
        task=self.fixture('building',np.full((80,80),7,np.uint16),nodata=65535)
        path=Path(task['sources'][0]['path'])
        for wrong in (False,True):
            profile=dict(driver='GTiff',width=80,height=80,count=1,dtype='uint16',nodata=65535)
            if wrong:profile.update(crs='EPSG:3857',transform=from_bounds(1e6,2e6,2e6,3e6,80,80))
            # The native raster and mask deliberately have no usable geographic location.
            values=np.full((80,80),7,np.uint16);values[:40]=11;values[:20,:20]=65535
            mask=np.full((80,80),255,np.uint8);mask[20:40,20:40]=0
            with rasterio.open(path,'w',**profile) as dst:dst.write(values,1);dst.write_mask(mask)
            task['sources']=source_headers(catalogue([self.root],'building'),(116.,37.3,116.5,37.8),'building')
            task['input_fingerprint']=file_fingerprint([path])
            p=prepare(task,self.cfg);a=p.center_height
            self.assertEqual(task['sources'][0]['georeference_policy'],BUILDING_GEO_POLICY)
            self.assertEqual(task['sources'][0]['bounds'],[116.,37.3,116.5,37.8])
            self.assertEqual(a.max(),33.)
            self.assertEqual(a[2,2],0.)  # declared NoData
            self.assertEqual(a[17,15],0.)  # true source mask, with filename transform
            self.assertEqual(a[2,-3],33.) # north at row zero: no row flip
            self.assertEqual(a[-3,-3],21.)

    def test_dem_without_georeferencing_is_still_rejected(self):
        path=self.root/'DEM_116.0_37.3.tif'
        with rasterio.open(path,'w',driver='GTiff',width=8,height=8,count=1,dtype='int16') as dst:
            dst.write(np.zeros((8,8),np.int16),1)
        with self.assertRaisesRegex(ValueError,'DEM requires valid'):
            source_headers(catalogue([self.root],'terrain'),(116.,37.3,116.5,37.8),'terrain')

    def test_filename_uses_real_non_square_array_dimensions(self):
        path=self.root/'CBRA_NoS_101p5_22p8.tif'
        with rasterio.open(path,'w',driver='GTiff',width=13,height=7,count=1,dtype='uint16') as dst:
            dst.write(np.zeros((7,13),np.uint16),1)
        with rasterio.open(path) as src:
            crs,tr,bounds,policy=source_geometry(src,'building')
        self.assertEqual(crs.to_epsg(),4326);self.assertAlmostEqual(tr.a,.5/13)
        self.assertAlmostEqual(tr.e,-.5/7);self.assertEqual(bounds,(101.5,22.8,102.,23.3))

    def test_no_building_source_is_explicit_zero_floors(self):
        self.cfg.update(window_degrees=.02,building_missing_tiles_as_zero=True,buffer_degrees_each_side=.01)
        task=dict(site=self.site,product='building',sources=[],
                  grid=grid_spec(self.site,'building',[],self.cfg),input_fingerprint=file_fingerprint([]),
                  dates=['2018-01-05','2018-01-15','2018-01-25'])
        p=prepare(task,self.cfg)
        self.assertTrue((p.surface==0).all());self.assertEqual(p.primary.sum(),0)
        self.assertEqual(p.metadata['output_source_coverage_fraction'],0.)
        self.assertIn('user_assumption',p.metadata['missing_source_policy'])
        self.cfg['building_missing_tiles_as_zero']=False
        with self.assertRaisesRegex(FileNotFoundError,'output window'):prepare(task,self.cfg)

    def test_missing_building_files_plan_is_not_a_dem_exemption(self):
        from produce import build_plan
        self.fixture('building',np.full((80,80),4,np.uint16))
        self.fixture('terrain',np.zeros((80,80),np.int16),nodata=-9999)
        absent=dict(self.site,longitude=87.,latitude=29.2,id='ABSENT')
        self.cfg.update(building_roots=[str(self.root)],dem_roots=[str(self.root)],building_missing_tiles_as_zero=True)
        plan=build_plan(self.cfg,[absent],self.root/'audit_out',['building','terrain'],[1],[5,15,25])
        self.assertEqual(len(plan['tasks']),1);self.assertEqual(plan['tasks'][0]['product'],'building')
        self.assertEqual(plan['tasks'][0]['sources'],[]);self.assertEqual(len(plan['input_assumptions']),1)
        self.assertEqual(len(plan['input_errors']),1);self.assertEqual(plan['input_errors'][0]['product'],'terrain')

    def test_empty_building_window_produces_sunlit_bits(self):
        self.cfg.update(window_degrees=.02,buffer_degrees_each_side=0.,building_missing_tiles_as_zero=True)
        task=dict(site=self.site,product='building',sources=[],
                  grid=grid_spec(self.site,'building',[],self.cfg),input_fingerprint=file_fingerprint([]),
                  dates=['2018-01-05','2018-01-15','2018-01-25'])
        options=dict(code_signature='test_empty',backend='cpu',gpu_memory_fraction=.65,host_budget_bytes=0,
                     batch_dates=1,overwrite=False,verify='full')
        result=process_task(task,self.cfg,self.root/'empty_out',options,None,lambda e:None)
        path=product_path(self.root/'empty_out','TEST','building',dt.date(2018,1,5))
        with rasterio.open(path) as src:
            eligible=int(src.tags()['ELIGIBLE_UTC_BITMASK'])
            self.assertGreater(eligible,0);self.assertTrue((src.read(1)==eligible).all())
            self.assertEqual(src.tags()['MISSING_TILE_POLICY'],'user_assumption_zero_floors')
        self.assertEqual(result['qa']['primary_pixels'],0)

    def test_terrain_nodata_zero_receiver_and_negative_valid(self):
        a=np.full((80,80),-15,np.int16);a[30:50,30:50]=-9999
        task=self.fixture('terrain',a,nodata=-9999);p=prepare(task,self.cfg)
        self.assertEqual(p.metadata['min_height_m'],-15.)
        self.assertEqual(p.metadata['max_height_m'],0.)
        self.assertTrue(np.any(~p.original_valid_center));self.assertTrue(p.valid.all())

    def test_all_nodata_terrain_rejected(self):
        task=self.fixture('terrain',np.full((80,80),-9999,np.int16),nodata=-9999)
        with self.assertRaisesRegex(ValueError,'ALL_NODATA'):prepare(task,self.cfg)

    def test_half_degree_dem_neighbours_keep_native_grid(self):
        from inputs import bounds_for_site,expand
        site=dict(self.site,longitude=99.75,latitude=35.05)
        for ix,lon in enumerate([99.,99.5,100.]):
            for iy,lat in enumerate([34.3,34.8,35.3]):
                path=self.root/f'DEM_{lon:.1f}_{lat:.1f}.tif'
                tr=from_bounds(lon,lat,lon+.5,lat+.5,50,50)
                with rasterio.open(path,'w',driver='GTiff',width=50,height=50,count=1,dtype='int16',
                                   transform=tr,crs='EPSG:4326',nodata=-9999) as dst:
                    dst.write(np.full((50,50),200+100*ix+10*iy,np.int16),1)
        headers=source_headers(catalogue([self.root],'terrain'),expand(bounds_for_site(site,self.cfg),.1),'terrain')
        self.assertEqual(len(headers),9)
        grid=grid_spec(site,'terrain',headers,self.cfg)
        task=dict(site=site,product='terrain',sources=headers,grid=grid,input_fingerprint=file_fingerprint([h['path'] for h in headers]))
        p=prepare(task,self.cfg)
        self.assertAlmostEqual(grid['transform'][0],.01);self.assertAlmostEqual(grid['transform'][4],-.01)
        self.assertTrue(p.original_valid_center.all());self.assertEqual(p.center_height[10,10],310.)
        self.assertEqual(p.metadata['buffer_file_coverage_fraction'],1.)

    def test_valid_zero_terrain_is_produced(self):
        task=self.fixture('terrain',np.zeros((80,80),np.int16),nodata=-9999)
        p=prepare(task,self.cfg);self.assertTrue(p.original_valid_center.all());self.assertTrue((p.surface==0).all())

    def test_input_changed_rejected(self):
        task=self.fixture('building',np.zeros((80,80),np.uint16))
        task['input_fingerprint']='changed'
        with self.assertRaisesRegex(RuntimeError,'changed since planning'):prepare(task,self.cfg)

    def test_missing_central_file_not_zero_ground(self):
        task=self.fixture('terrain',np.zeros((80,80),np.int16),nodata=-9999)
        task['sources'][0]['bounds']=[115.8,37.1,116.,37.9]
        with self.assertRaisesRegex(FileNotFoundError,'output window'):prepare(task,self.cfg)

    def test_exact_cpu_products_and_resume(self):
        a=np.zeros((80,80),np.uint16);a[30:34,35:40]=100
        task=self.fixture('building',a,nodata=65535)
        options=dict(code_signature='test',backend='cpu',gpu_memory_fraction=.65,host_budget_bytes=0,
                     batch_dates=1,overwrite=False,verify='full')
        events=[]
        first=process_task(task,self.cfg,self.root/'out',options,None,events.append)
        daily=product_path(self.root/'out','TEST','building',dt.date(2018,1,5))
        rep=product_path(self.root/'out','TEST','building',dt.date(2018,1,5),'dekad')
        self.assertTrue(validate_tif(daily,first['signature'],dt.date(2018,1,5),True)[0])
        with rasterio.open(daily) as d,rasterio.open(rep) as r:
            np.testing.assert_array_equal(d.read(1),r.read(1));self.assertIsNone(d.nodata)
            self.assertTrue((d.read_masks(1)==255).all())
        modified=daily.stat().st_mtime_ns
        second=process_task(task,self.cfg,self.root/'out',options,None,events.append)
        self.assertEqual(second['skipped'],3);self.assertEqual(second['pending'],0)
        self.assertEqual(daily.stat().st_mtime_ns,modified)
        rep.unlink() # Only a test product in TemporaryDirectory, to test recovery.
        process_task(task,self.cfg,self.root/'out',options,None,events.append)
        self.assertTrue(rep.is_file());self.assertEqual(daily.stat().st_mtime_ns,modified)

class KernelRegression(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('RUN_CUDA_TEST')=='1','Set RUN_CUDA_TEST=1 to run actual GPU regression.')
    def test_cuda_empty_building_surface_has_all_eligible_sunlit_bits(self):
        _,Engine,sun_jobs=source_modules()
        a=np.zeros((9,11),np.float32);h,w=a.shape
        p=SimpleNamespace(surface=a,valid=np.ones(a.shape,bool),chunks=[(0,h,0,w,0,0,a,np.float32(0))],
                          dx=10.,dy=10.,native_shape=a.shape,native_valid_center=np.ones(a.shape,bool))
        dates=[dt.date(2018,1,5),dt.date(2018,7,25)]
        args=SimpleNamespace(min_solar_elevation_deg=5.,sun_min_z=.01,bit_value='sunlit',gpu_memory_fraction=.65)
        _,expected=sun_jobs(87.,29.,dates,args);captured={}
        with tempfile.TemporaryDirectory() as temp:
            engine=Engine(0,Path(temp)/'cuda')
            try:engine.process(p,87.,29.,dates,'empty_CBRA',temp,args,2,callback=lambda values,batch,masks:captured.update({d:v.copy() for d,v in zip(batch,values)}))
            finally:engine.close()
        for date,mask in zip(dates,expected):self.assertTrue((captured[date]==mask).all())

    def test_geometry_matches_both_historical_products(self):
        building,_,_=source_modules()
        spec=importlib.util.spec_from_file_location('terrain_test_reference',ROOT/'vendor/terrain_cpu_reference.py')
        terrain=importlib.util.module_from_spec(spec);sys.modules[spec.name]=terrain;spec.loader.exec_module(terrain)
        rng=np.random.default_rng(20261021)
        for dx,dy in [(10.,10.),(25.,30.)]:
            surface=(rng.random((13,17))*60-15).astype(np.float32)
            for az,alt in [(90,5.1),(135,15),(270,60)]:
                ar,hr=np.deg2rad([az,alt]);v=np.array([np.sin(ar)*np.cos(hr),-np.cos(ar)*np.cos(hr),np.sin(hr)])
                np.testing.assert_array_equal(building.project_shadow_cpu(surface,v,dx,dy),terrain.project_shadow_cpu(surface,v,dx,dy))

    @unittest.skipUnless(os.environ.get('RUN_CUDA_TEST')=='1','Set RUN_CUDA_TEST=1 to run actual GPU regression.')
    def test_cuda_packed_products_equal_cpu(self):
        ref,Engine,sun_jobs=source_modules();rng=np.random.default_rng(8)
        a=(rng.random((19,23))*70).astype(np.float32);a-=a.min()
        h,w=a.shape;p=SimpleNamespace(surface=a,valid=np.ones(a.shape,bool),chunks=[(0,h,0,w,0,0,a,np.float32(a.max()))],
                                      dx=10.,dy=10.,native_shape=a.shape,native_valid_center=np.ones(a.shape,bool))
        dates=[dt.date(2018,1,5),dt.date(2018,7,25)]
        args=SimpleNamespace(min_solar_elevation_deg=5.,sun_min_z=.01,bit_value='sunlit',gpu_memory_fraction=.65)
        expected=[]
        for date in dates:
            out=np.zeros(a.shape,np.uint32);jobs,_=sun_jobs(116.,37.,[date],args)
            for _,hour,v in jobs:out[ref.project_shadow_cpu(a,v,10.,10.)==0]|=np.uint32(1<<hour)
            expected.append(out)
        captured={}
        with tempfile.TemporaryDirectory() as temp:
            engine=Engine(0,Path(temp)/'cuda')
            try:engine.process(p,116.,37.,dates,'synthetic',temp,args,2,callback=lambda values,batch,masks:captured.update({d:v.copy() for d,v in zip(batch,values)}))
            finally:engine.close()
        for date,expected_array in zip(dates,expected):np.testing.assert_array_equal(captured[date],expected_array)

if __name__=='__main__':unittest.main(verbosity=2)
