"""Small contract tests; no training, network, ERA5 access or source-data writes."""
import datetime as dt
import json
import tempfile
import unittest
import csv
from pathlib import Path

import numpy as np
import torch

from core import HERE, load_config, normalized_pangu, resize_radar, transfer_loss, source_sha256
from data import initialization, parse_time, read_feature, prepare_manifest
from pangu import normalize_selected, interpolate_forecast, crop_upper


class Contracts(unittest.TestCase):
    def test_selected_levels_use_exact_official_statistics(self):
        stats=json.loads((HERE/'pangu_statistics.json').read_text())
        raw=np.broadcast_to(np.asarray(stats['mean_pangu'],np.float32)[None,:,:,None,None],(20,5,13,32,32)).copy()
        self.assertTrue(np.array_equal(normalized_pangu(raw),np.zeros((20,20,32,32),np.float32)))
        raw[:,0,2]=np.asarray(stats['mean_pangu'])[0,2]+np.asarray(stats['std_pangu'])[0,2]
        out=normalized_pangu(raw)
        self.assertTrue(np.allclose(out[:,0],1,atol=1e-5))
        selected=raw[0,:,2:6].reshape(20,32,32)
        self.assertTrue(np.allclose(normalize_selected(selected),out[0]))

    def test_initialization_never_rounds_up(self):
        cfg={'initialization_interval_hours':6,'initialization_lag_hours':0}
        issue=parse_time('2026-08-01T05:59:00+00:00')
        self.assertEqual(initialization(issue,cfg),parse_time('2026-08-01T00:00:00+00:00'))
        cfg['initialization_lag_hours']=6
        self.assertLessEqual(initialization(issue,cfg),issue-dt.timedelta(hours=6))
        with self.assertRaises(ValueError):
            parse_time('2026-08-01T05:59:00')

    def test_native_grid_loss_only_uses_requested_lead(self):
        pred=torch.zeros(1,20,1,128,128,requires_grad=True)
        target=torch.ones(1,1,96,96)
        loss=transfer_loss(pred,target,[10],.57)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(pred.grad[:,0].abs().sum(),0)
        self.assertEqual(float(pred.grad[:,1:].abs().sum()),0)

    def test_resize_preserves_constant_ordinal_score(self):
        x=torch.full((5,1,96,96),131/255)
        self.assertTrue(torch.allclose(resize_radar(resize_radar(x,128),96),x,atol=1e-6))

    def test_missing_weather_does_not_become_zeros(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                read_feature({'work_root':folder},{'sample_id':'no-such-sample'})

    def test_forecast_interpolation_uses_correct_valid_times(self):
        hourly=np.arange(11,dtype=np.float32)[:,None,None,None]*np.ones((1,20,32,32),np.float32)
        output=interpolate_forecast(hourly,2.5)
        self.assertTrue(np.allclose(output[:,0,0,0],2.5+np.arange(1,21)/6))
        with self.assertRaises(ValueError):
            interpolate_forecast(hourly,-1)
        with self.assertRaises(ValueError):
            interpolate_forecast(hourly[:4],2.5)

    def test_regional_grid_keeps_north_south_orientation(self):
        lat=np.linspace(90,-90,721,dtype=np.float32)
        lon=np.arange(1440,dtype=np.float32)*.25
        field=lat[:,None]+2*lon[None,:]
        global_upper=np.broadcast_to(field,(5,13,721,1440))
        box=[103.342685,1.97854,104.602315,.719515]
        result=crop_upper(global_upper,box)
        west,north,east,south=box
        y=north-(np.arange(32)+.5)*(north-south)/32
        x=west+(np.arange(32)+.5)*(east-west)/32
        self.assertTrue(np.allclose(result[0],y[:,None]+2*x[None,:],atol=3e-5))
        self.assertGreater(result[0,0,0],result[0,-1,0])

    def test_future_initialization_is_rejected_even_with_matching_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            row={'sample_id':'future','issue_utc':'2026-08-01T01:00:00+00:00',
                 'initialization_utc':'2026-08-01T06:00:00+00:00'}
            cfg={'work_root':folder,'bbox':[103,2,105,0]}
            (Path(folder)/'features').mkdir()
            meta={**row,'bbox':cfg['bbox'],'normalization_sha256':source_sha256(HERE/'pangu_statistics.json')}
            np.savez(Path(folder)/'features/future.npz',features=np.zeros((20,20,32,32),np.float32),
                     metadata=json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'Future initialization'):
                read_feature(cfg,row)

    def test_two_stage_rejects_incomplete_targets(self):
        cfg=json.loads((HERE/'config.json').read_text())
        cfg['training_stage']='two_stage'
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'config.json'
            p.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'all twenty targets'):
                load_config(p)

    def test_split_boundaries_and_gaps_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            # Only 300 slots; no real source data, model update or network use.
            a=np.lib.format.open_memmap(root/'frames.npy',mode='w+',dtype='uint8',shape=(300,96,96))
            a[:]=0
            del a
            valid=np.ones(300,bool)
            valid[88]=False
            np.savez(root/'meta.npz',t0='2026-10-31 20:00:00',valid=valid,clutter=np.zeros((480,480),bool))
            with (root/'index.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['split','start'])
                writer.writeheader()
                writer.writerows([{'split':'train','start':0}, # fully within training
                                  {'split':'train','start':34}, # target crosses midnight
                                  {'split':'val','start':38}, # inputs cross midnight
                                  {'split':'val','start':75}, # gap at slot 88
                                  {'split':'val','start':100}])
            cfg=load_config(HERE/'config.json')
            cfg.update(nea_root=str(root),manifest=str(root/'manifest.csv'))
            result=prepare_manifest(cfg)
            self.assertEqual(result['retained'],{'train':1,'val':1,'test':0})
            self.assertEqual(result['rejected'],{'gap_or_edge':1,'split_boundary':2})


if __name__=='__main__':
    unittest.main()
