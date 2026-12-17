"""Evaluate matching samples using the original Rainy-day metric implementations."""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from core import THRESHOLDS, build_model, json_write, resize_radar, seed_everything, sha256
from data import NEADataset
from training import device_for, synchronize


def evaluate(cfg, checkpoint, name, simvp='nea_facl_short', split='test', allow_cpu=False, limit=0, aviation=False):
    if Path(name).name!=name or name in ('.','..'):
        raise ValueError('Use a simple evaluation name')
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if ck['signature'].get('overfit_samples'):
        raise ValueError('Debug-overfit checkpoint cannot be reported as a comparison model')
    for key in ('loss_leads_min','guidance','bbox','training_stage','require_full_context'):
        if cfg[key]!=ck['config'][key]:
            raise ValueError(f'Evaluation configuration differs from training: {key}')
    if ck['signature']['manifest_sha256']!=sha256(cfg['manifest']):
        raise ValueError('Evaluation manifest differs from the training manifest')
    seed_everything(cfg['seed'],cfg['torch_threads'])
    device=device_for(allow_cpu)
    dataset=NEADataset(cfg,split,limit=limit or None)
    scripts=Path(cfg['rainy_repo'])/'scripts'
    if not (scripts/'baselines.py').exists():
        raise FileNotFoundError('Original Rainy-day scripts required for exact metric reuse')
    os.environ['RAINY_DATA_DIR']=str(Path(cfg['nea_root']).parent.parent)
    sys.path.insert(0,str(scripts))
    import baselines as base
    if tuple(base.CFG['nea']['thr'])!=THRESHOLDS or base.N_IN!=13:
        raise ValueError('Original NEA metric configuration changed; review before comparing')
    model=build_model(cfg,device,checkpoint)
    model.eval()
    simvp_model=base.simvp_forecaster(simvp) if simvp else None
    methods=['pw_foucast','persistence','lagrangian']+(['simvp_'+simvp] if simvp_model else [])
    leads=cfg['evaluation_leads_min']
    if max(leads)>60 or (simvp and 'short' in simvp.split('_') and max(leads)>15):
        raise ValueError('Selected lead exceeds the original comparison model forecast horizon')
    scales=base.CFG['nea']['scales']
    counts={(m,t):np.zeros((len(leads),3),np.int64) for m in methods for t in THRESHOLDS}
    fss={(m,t,s,j):base.verification.spatialscores.fss_init(t,s)
         for m in methods for t in THRESHOLDS for s in scales for j in range(len(leads))}
    latency={m:[] for m in methods}
    area_rows=[]
    if aviation:
        import atco
    folder=Path(cfg['work_root'])/'evaluations'/name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError('Evaluation output exists; use a new name')
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    for i,row in enumerate(dataset.rows):
        x,pangu,_,_=dataset[i]
        k=int(row['issue_slot'])
        frames=dataset.frames
        obs=frames[k+np.array(leads)//5].astype(np.float32)
        inputs=frames[k-12:k+1].astype(np.float32)
        mask=np.ones((96,96),bool)  # Same all-valid processed NEA mask as baselines.samples().
        synchronize(device)
        tick=time.perf_counter()
        with torch.no_grad():
            pred=model(x[None].to(device),pangu[None].to(device),None)[0]
            idx=torch.tensor([x//10-1 for x in leads],device=device)
            pred=resize_radar(pred.index_select(0,idx),96)[:,0].clamp(0,1).cpu().numpy()*255
        synchronize(device)
        forecasts={'pw_foucast':pred}
        latency['pw_foucast'].append(time.perf_counter()-tick)
        tick=time.perf_counter()
        forecasts['persistence']=np.repeat(inputs[-1:],len(leads),0)
        latency['persistence'].append(time.perf_counter()-tick)
        tick=time.perf_counter()
        # Original extrapolator supports twelve 5-minute outputs; +10 pilot is compatible.
        if max(leads)>60:
            raise ValueError('Original comparison baselines only support leads through 60 min')
        forecasts['lagrangian']=base.lagrangian(inputs,mask,False)[0][np.array(leads)//5-1]
        latency['lagrangian'].append(time.perf_counter()-tick)
        if simvp_model:
            tick=time.perf_counter()
            forecasts['simvp_'+simvp]=simvp_model(inputs)[np.array(leads)//5-1]
            latency['simvp_'+simvp].append(time.perf_counter()-tick)
        for method,prediction in forecasts.items():
            if prediction.shape!=obs.shape or not np.isfinite(prediction).all():
                raise ValueError(f'Invalid predictions from {method}')
            for threshold in THRESHOLDS:
                counts[method,threshold]+=base.counts(prediction,obs,mask,threshold)
                for s in scales:
                    for j in range(len(leads)):
                        base.verification.spatialscores.fss_accum(fss[method,threshold,s,j],prediction[j],obs[j])
            if aviation:
                # Raw statuses, same 10% rule/geometry; NO SimVP-specific cut calibration.
                now=atco.status(inputs[-1])
                actual=atco.status(obs)
                forecast=atco.status(prediction)
                for j,lead in enumerate(leads):
                    for a,area in enumerate(atco.AREAS):
                        for level,label in [(2,'Moderate'),(3,'Heavy')]:
                            o,f=bool(actual[j,a]>=level),bool(forecast[j,a]>=level)
                            area_rows.append([method,row['sample_id'],area[0],lead,label,int(f and o),
                                              int(o and not f),int(f and not o),int(now[a]<level)])
        if i in {0,len(dataset)//2,len(dataset)-1}:
            plot_example(folder/f'example_{i}.png',row,inputs[-1],obs,forecasts,leads)
        if (i+1)%20==0:
            print(f'Evaluated {i+1}/{len(dataset)} matched issue times',flush=True)
    rows=[]
    for (method,threshold),value in counts.items():
        for j,lead in enumerate(leads):
            h,mi,fa=[int(v) for v in value[j]]
            for metric,num,den in [('CSI',h,h+mi+fa),('POD',h,h+mi),('FAR',fa,h+fa)]:
                rows.append(['nea',method,lead,metric,threshold,'',num/den if den else float('nan')])
            for s in scales:
                val=base.verification.spatialscores.fss_compute(fss[method,threshold,s,j])
                rows.append(['nea',method,lead,'FSS',threshold,s,float(val)])
    with (folder/'scores.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['dataset','method','lead_min','metric','threshold','fss_scale_cells','value'],*rows])
    if aviation:
        with (folder/'aviation_counts.csv').open('w',newline='') as f:
            csv.writer(f).writerows([['method','issue','area','lead_min','level','hit','miss','false_alarm','below_level_now'],*area_rows])
    report={'samples':len(dataset),'split':split,'lead_minutes':leads,'manifest_sha256':sha256(cfg['manifest']),
            'checkpoint_sha256':sha256(checkpoint),'elapsed_seconds':time.perf_counter()-start,
            'latency_seconds':{m:{'mean':float(np.mean(v)),'median':float(np.median(v)),
                                  'excludes_pangu_generation':m=='pw_foucast'} for m,v in latency.items()},
            'source_scoring_sha256':sha256(scripts/'baselines.py'),
            'all_methods_scored_on_identical_issue_times':True,'guidance':cfg['guidance'],
            'pangu_source':'Retrospective ERA5-initialized hindcast, not operational forecast',
            'simvp_input_minutes':60,'pw_foucast_input_minutes':40,
            'warning':'Same cases/horizon; radar history, model size and auxiliary inputs differ.'}
    json_write(folder/'evaluation_report.json',report)
    summary=['# Matched NEA evaluation','',
             f'{len(dataset)} {split} issue times. All methods use the same observations and native grid.',
             'Pangu inputs are retrospective hindcasts; this is not an operational verification.',
             '', '| Method | Lead (min) | NEA threshold | CSI | POD | FAR |',
             '|---|---:|---:|---:|---:|---:|']
    for method in methods:
        for j,lead in enumerate(leads):
            for threshold in THRESHOLDS:
                h,mi,fa=[int(x) for x in counts[method,threshold][j]]
                scores=[h/(h+mi+fa) if h+mi+fa else float('nan'),
                        h/(h+mi) if h+mi else float('nan'),fa/(h+fa) if h+fa else float('nan')]
                summary.append(f'| {method} | {lead} | {threshold:g} | '+ ' | '.join(f'{x:.4f}' for x in scores)+' |')
    summary+=['','FSS at the original NEA spatial scales is in scores.csv.',
              'Airport-area hit/miss/false-alarm counts, when requested, are in aviation_counts.csv.',
              'Latency excludes Pangu generation; see evaluation_report.json.',
              'A single run does not establish a reliable improvement. Repeat seeds and use day-level uncertainty analysis.']
    (folder/'REPORT.md').write_text('\n'.join(summary),encoding='utf-8')
    return report


def plot_example(path,row,last,obs,forecasts,leads):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields={'observed':obs,**forecasts}
    fig,axes=plt.subplots(len(leads),len(fields)+1,squeeze=False,figsize=(3*(len(fields)+1),3*len(leads)))
    for j,lead in enumerate(leads):
        for ax,(label,image) in zip(axes[j],[('last radar',last)]+[(m,x[j]) for m,x in fields.items()]):
            ax.imshow(image,vmin=0,vmax=255,cmap='turbo')
            ax.set_title(f'{label}, +{lead} min')
            ax.axis('off')
    fig.suptitle(row['issue_utc']+'; NEA ordinal score, not mm/h')
    fig.tight_layout()
    fig.savefig(path,dpi=110)
    plt.close(fig)
