"""GPU fine-tuning and explicit, update-free training-step benchmarks."""
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from core import (MODEL_CONFIG, THRESHOLDS, atomic_save, build_model, json_write,
                  resize_radar, seed_everything, sha256, transfer_loss, peak_process_ram_bytes)
from data import NEADataset, read_feature, validate_manifest


def device_for(allow_cpu):
    if torch.cuda.is_available():
        return torch.device('cuda')  # CUDA and ROCm PyTorch expose this same API.
    if not allow_cpu:
        raise RuntimeError('No supported PyTorch GPU. Training/benchmark refuses CPU by default.')
    return torch.device('cpu')


def configure_trainable(model, cfg):
    for name,param in model.named_parameters():
        enabled=cfg['trainable']=='all' or name.startswith('dec.')
        # Matching-only fine-tuning initially retains the SEVIR phase-memory bank.
        if cfg['training_stage']=='matching' and name=='memory.phase_memory':
            enabled=False
        param.requires_grad_(enabled)
    return {name:bool(param.requires_grad) for name,param in model.named_parameters()}


def loader(dataset, cfg, shuffle):
    return DataLoader(dataset,batch_size=cfg['batch_size'],shuffle=shuffle,
                      num_workers=cfg['workers'],pin_memory=torch.cuda.is_available(),drop_last=False)


def check_features(dataset):
    # Fail before a long run, never silently drop unmatched atmospheric samples.
    for row in dataset.rows:
        read_feature(dataset.cfg,row)


def target128(target):
    b,t=target.shape[:2]
    return resize_radar(target.reshape(b*t,1,96,96),128).reshape(b,t,1,128,128)


def synchronize(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def finite_gradients(model):
    gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError('Missing or nonfinite gradients')


def backward_batch(model,x,pangu,target,cfg,optimizer=None):
    stages=['store','match'] if cfg['training_stage']=='two_stage' else ['match']
    last_loss=None
    for stage in stages:
        if cfg['training_stage']=='two_stage':
            model.memory.phase_memory.requires_grad_(stage=='store' and cfg['trainable']=='all')
        if optimizer:
            optimizer.zero_grad(set_to_none=True)
        else:
            model.zero_grad(set_to_none=True)
        gt=target128(target) if stage=='store' else None
        prediction=model(x,pangu,gt)
        loss=transfer_loss(prediction,target,cfg['loss_leads_min'],cfg['spectral_weight'])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        finite_gradients(model)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
        if optimizer:
            optimizer.step()
        last_loss=float(loss.detach())
    return last_loss


def validation(model,dataset,cfg,device):
    model.eval()
    loss_sum,n=0.,0
    counts=np.zeros((len(cfg['loss_leads_min']),len(THRESHOLDS),3),np.int64)
    with torch.no_grad():
        for x,pangu,target,_ in loader(dataset,cfg,False):
            x,pangu,target=[a.to(device) for a in (x,pangu,target)]
            # Future radar is NEVER supplied in validation or evaluation.
            output=model(x,pangu,None)
            loss=transfer_loss(output,target,cfg['loss_leads_min'],cfg['spectral_weight'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite validation loss')
            b=target.shape[0]
            loss_sum+=float(loss)*b
            n+=b
            index=torch.tensor([m//10-1 for m in cfg['loss_leads_min']],device=device)
            out=output.index_select(1,index).reshape(-1,1,128,128)
            out=resize_radar(out,96).reshape_as(target).clamp(0,1)*255
            truth=target*255
            for j,threshold in enumerate(THRESHOLDS):
                f,o=out>=threshold,truth>=threshold
                for k,c in enumerate((f&o,~f&o,f&~o)):
                    counts[:,j,k]+=c.sum((0,2,3)).cpu().numpy()
    denom=counts.sum(-1)
    scores=np.divide(counts[...,0],denom,out=np.full(denom.shape,np.nan),where=denom>0)
    score_indices=[cfg['loss_leads_min'].index(m) for m in cfg['evaluation_leads_min']]
    selected=scores[score_indices]
    csi=float(np.nanmean(selected)) if np.isfinite(selected).any() else None
    return {'loss':loss_sum/n,'csi':csi,'counts':counts.tolist(),'n':n}


def benchmark(cfg,allow_cpu=False,steps=2):
    if steps<1 or steps>5:
        raise ValueError('Benchmark is restricted to 1..5 steps')
    seed_everything(cfg['seed'],cfg['torch_threads'])
    device=device_for(allow_cpu)
    dataset=NEADataset(cfg,'train',limit=cfg['batch_size'])
    model=build_model(cfg,device)
    configure_trainable(model,cfg)
    model.train()
    x,pangu,target,_=next(iter(loader(dataset,cfg,False)))
    x,pangu,target=[a.to(device) for a in (x,pangu,target)]
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    elapsed=[]
    for _ in range(steps):
        synchronize(device)
        start=time.perf_counter()
        loss=backward_batch(model,x,pangu,target,cfg,optimizer=None)
        synchronize(device)
        elapsed.append(time.perf_counter()-start)
    report={'device':str(device),'training_stage':cfg['training_stage'],'batch_size':len(x),
            'peak_process_ram_bytes':peak_process_ram_bytes(),
            'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
            'seconds_per_step':elapsed,'loss':loss,'optimizer_updates':0,
            'peak_torch_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None,
            'estimated_train_epoch_seconds':np.median(elapsed)*math.ceil(len(NEADataset(cfg,'train'))/cfg['batch_size']),
            'estimate_excludes_validation_and_optimizer_overhead':True,'config':cfg}
    report['estimated_train_epoch_seconds']=float(report['estimated_train_epoch_seconds'])
    json_write(Path(cfg['work_root'])/'benchmark.json',report)
    return report


def train(cfg,name,allow_cpu=False,resume=False,overfit_samples=0):
    if not name or Path(name).name!=name or name in ('.','..'):
        raise ValueError('Run name must be one simple directory name')
    seed_everything(cfg['seed'],cfg['torch_threads'])
    device=device_for(allow_cpu)
    benchmark_path=Path(cfg['work_root'])/'benchmark.json'
    if not benchmark_path.exists():
        raise FileNotFoundError('Run benchmark on this GPU and recipe before starting training')
    measured=json.loads(benchmark_path.read_text())
    for key in ('batch_size','loss_leads_min','training_stage','trainable','guidance','spectral_weight'):
        if measured['config'][key]!=cfg[key]:
            raise ValueError(f'Benchmark used a different {key}; benchmark the selected recipe first')
    gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None
    if measured['device']!=str(device) or measured['gpu']!=gpu:
        raise ValueError('Run the benchmark on this device before training')
    trainset=NEADataset(cfg,'train',limit=overfit_samples or None)
    valset=trainset if overfit_samples else NEADataset(cfg,'val')
    check_features(trainset)
    check_features(valset)
    folder=Path(cfg['work_root'])/'runs'/name
    if folder.exists() and any(folder.iterdir()) and not resume:
        raise FileExistsError(f'{folder} exists. Use --resume or a new run name.')
    folder.mkdir(parents=True,exist_ok=True)
    model=build_model(cfg,device)
    trainable=configure_trainable(model,cfg)
    # Include memory bank in optimizer even though stage 2 temporarily freezes it.
    parameters=[p for n,p in model.named_parameters() if trainable[n]]
    optimizer=torch.optim.AdamW(parameters,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    start_epoch,best,bad=0,None,0
    history=[]
    signature={'config':{k:v for k,v in cfg.items() if k not in ('_config_path','rainy_repo','nea_root','work_root','pretrained','manifest','pangu_model')},
               'manifest_sha256':sha256(cfg['manifest']),'model_config':MODEL_CONFIG,
               'overfit_samples':overfit_samples}
    if resume:
        ck=torch.load(folder/'last.pt',map_location=device,weights_only=False)
        if ck['signature']!=signature:
            raise ValueError('Resume configuration/manifest differs from the saved run')
        model.load_state_dict(ck['model'],strict=True)
        optimizer.load_state_dict(ck['optimizer'])
        start_epoch,best,bad=ck['epoch']+1,ck['best'],ck['bad_epochs']
        history=ck['history']
        torch.set_rng_state(ck['torch_rng'].cpu())
        random.setstate(ck['python_rng'])
        np.random.set_state(ck['numpy_rng'])
        if device.type=='cuda' and ck['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in ck['cuda_rng']])
    json_write(folder/'run_config.json',{'config':cfg,'trainable':trainable,'signature':signature,
               'parameters_total':sum(p.numel() for p in model.parameters()),
               'parameters_trainable':sum(p.numel() for p in parameters),
               'debug_overfit_not_validation':bool(overfit_samples)})
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    elapsed_start=time.perf_counter()
    for epoch in range(start_epoch,cfg['epochs']):
        model.train()
        # Explicit per-epoch seed gives the same shuffle after resume.
        generator=torch.Generator().manual_seed(cfg['seed']*100000+epoch)
        batches=DataLoader(trainset,batch_size=cfg['batch_size'],shuffle=True,generator=generator,
                           num_workers=cfg['workers'],pin_memory=device.type=='cuda')
        synchronize(device)
        start=time.perf_counter()
        total,n=0.,0
        for x,pangu,target,_ in batches:
            x,pangu,target=[a.to(device) for a in (x,pangu,target)]
            loss=backward_batch(model,x,pangu,target,cfg,optimizer)
            total+=loss*len(x)
            n+=len(x)
        synchronize(device)
        train_seconds=time.perf_counter()-start
        val=validation(model,valset,cfg,device)
        score=-val['loss'] if cfg['selection']=='val_loss' else val['csi']
        if score is None:
            raise ValueError('No validation rain events; use val_loss selection after reviewing the data')
        improved=best is None or score>best
        best=score if improved else best
        bad=0 if improved else bad+1
        row={'epoch':epoch+1,'train_loss':total/n,'val_loss':val['loss'],'val_csi':val['csi'],
             'train_seconds':train_seconds,'epoch_seconds':time.perf_counter()-start}
        history.append(row)
        checkpoint={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'model_config':MODEL_CONFIG,
                    'config':cfg,'signature':signature,'epoch':epoch,'best':best,'bad_epochs':bad,
                    'history':history,'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),
                    'numpy_rng':np.random.get_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
        atomic_save(folder/'last.pt',checkpoint)
        if improved:
            atomic_save(folder/'best.pt',checkpoint)
        json_write(folder/'history.json',history)
        with (folder/'history.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(json.dumps(row),flush=True)
        if bad>=cfg['patience'] and not overfit_samples:
            break
    # Save/reload verification of the actual fine-tuned checkpoint.
    reloaded=build_model(cfg,'cpu',folder/'best.pt')
    reloaded.eval()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for key in ('train_loss','val_loss'):
        axes[0].plot([r['epoch'] for r in history],[r[key] for r in history],label=key)
    axes[0].legend()
    axes[1].plot([r['epoch'] for r in history],[r['val_csi'] for r in history])
    axes[1].set_title('Validation mean CSI (native grid)')
    fig.tight_layout()
    fig.savefig(folder/'learning_curve.png',dpi=140)
    plt.close(fig)
    report={'epochs_completed':len(history),'elapsed_this_invocation_seconds':time.perf_counter()-elapsed_start,
            'peak_process_ram_bytes':peak_process_ram_bytes(),
            'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
            'peak_torch_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            'peak_torch_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None,
            'strict_reload_passed':True,'test_data_used_for_selection':False,
            'overfit_debug_only':bool(overfit_samples),'best_checkpoint':str(folder/'best.pt')}
    json_write(folder/'training_report.json',report)
    return report
