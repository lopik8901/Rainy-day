"""Explicit commands: inspection never starts downloads or training."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from core import HERE, build_model, json_write, load_config, normalized_pangu, sha256
from data import feature_file, load_rows, prepare_manifest, validate_manifest


def inspect(cfg):
    root=Path(cfg['nea_root'])
    meta=np.load(root/'meta.npz')
    frames=np.load(root/'frames.npy',mmap_mode='r')
    valid=meta['valid']
    changes=np.diff(np.r_[False,valid,False].astype(int))
    lengths=np.flatnonzero(changes==-1)-np.flatnonzero(changes==1)
    return {'torch':torch.__version__,'cuda_or_rocm_available':torch.cuda.is_available(),
            'hip':torch.version.hip,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
            'disk_free_bytes':shutil.disk_usage(root).free,'frames_shape':list(frames.shape),
            'first_frame_sgt':str(meta['t0']),'valid_frames':int(valid.sum()),
            'longest_gap_free_frames':int(lengths.max()),'clutter_pixels':int(meta['clutter'].sum()),
            'pretrained_exists':Path(cfg['pretrained']).exists(),
            'pangu_model_exists':Path(cfg['pangu_model']).exists()}


def check(cfg, reference=False):
    model=build_model(cfg,'cpu')
    model.eval()
    report={'strict_pretrained_load':True,'tensors_loaded':len(model.state_dict()),
            'parameters':sum(p.numel() for p in model.parameters()),
            'pretrained_sha256':sha256(cfg['pretrained']),
            'model_source_sha256':sha256(HERE/'official_model.py'),
            'reference_forward_passed':False,'real_nea_pangu_forward_tested':False,
            'training_or_optimizer_updates':0}
    if Path(cfg['manifest']).exists():
        validate_manifest(cfg)
        rows=load_rows(cfg)
        report['manifest_samples']=len(rows)
        report['feature_files_present']=sum(feature_file(cfg,r).exists() for r in rows)
    if reference:
        import h5py
        root=Path(cfg['pretrained']).parent
        with h5py.File(root/'data/radar/SEVIR_VIL_STORMEVENTS_2019_0101_0630.h5') as f:
            radar=f['vil'][634].astype(np.float32)
        pangu=np.load(root/'data/pangu/storm_201906010034_634_201906010000_upper.npy')
        x=torch.from_numpy(radar.transpose(2,0,1)[:5].copy())[None,:,None]/255
        p=torch.from_numpy(normalized_pangu(pangu))[None]
        torch.set_num_threads(cfg['torch_threads'])
        with torch.no_grad():
            pred=model(x,p,None)
        if pred.shape!=(1,20,1,128,128) or not torch.isfinite(pred).all():
            raise ValueError('Reference forward failed')
        report['reference_forward_passed']=True
        report['reference_note']='Original matched SEVIR/Pangu case; not a Singapore input test'
    json_write(HERE/'outputs/check_report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(HERE/'config.json'))
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('inspect')
    sub.add_parser('prepare')
    sub.add_parser('plan-era5')
    for cmd in ('download-era5','pack-era5','pangu'):
        p=sub.add_parser(cmd)
        group=p.add_mutually_exclusive_group()
        group.add_argument('--limit',type=int,default=1,help='Default: first real example only')
        group.add_argument('--all',action='store_true',help='Explicitly process the whole manifest')
        if cmd=='pangu':
            p.add_argument('--allow-cpu',action='store_true')
    p=sub.add_parser('check')
    p.add_argument('--reference',action='store_true',help='One forward on the existing real SEVIR/Pangu sample')
    p=sub.add_parser('benchmark')
    p.add_argument('--allow-cpu',action='store_true')
    p.add_argument('--steps',type=int,default=2)
    p=sub.add_parser('train')
    p.add_argument('--name',required=True)
    p.add_argument('--allow-cpu',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--debug-overfit',type=int,default=0)
    p=sub.add_parser('evaluate')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--name',required=True)
    p.add_argument('--simvp',default='nea_facl_short')
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--allow-cpu',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--aviation',action='store_true')
    args=parser.parse_args()
    cfg=load_config(args.config)
    if hasattr(args,'limit') and args.limit<0:
        parser.error('--limit cannot be negative')
    if args.command=='inspect':
        result=inspect(cfg)
    elif args.command=='prepare':
        result=prepare_manifest(cfg)
    elif args.command=='check':
        result=check(cfg,args.reference)
    elif args.command in ('plan-era5','download-era5','pack-era5','pangu'):
        import pangu
        limit=0 if args.command=='plan-era5' or args.all else args.limit
        if args.command!='plan-era5' and limit==0 and not args.all:
            parser.error('Use --all explicitly for full atmospheric processing')
        if args.command=='plan-era5':
            result=pangu.era5_plan(cfg)
            json_write(HERE/'outputs/era5_plan.json',result)
        elif args.command=='download-era5':
            pangu.download_era5(cfg,limit)
            result={'downloaded':True,'limit':limit}
        elif args.command=='pack-era5':
            pangu.pack_era5(cfg,limit)
            result={'packed':True,'limit':limit}
        else:
            result=pangu.generate_features(cfg,limit,args.allow_cpu)
    elif args.command=='benchmark':
        from training import benchmark
        result=benchmark(cfg,args.allow_cpu,args.steps)
    elif args.command=='train':
        from training import train
        if args.debug_overfit<0:
            parser.error('--debug-overfit cannot be negative')
        result=train(cfg,args.name,args.allow_cpu,args.resume,args.debug_overfit)
    else:
        from evaluation import evaluate
        result=evaluate(cfg,args.checkpoint,args.name,args.simvp,args.split,args.allow_cpu,args.limit,args.aviation)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
