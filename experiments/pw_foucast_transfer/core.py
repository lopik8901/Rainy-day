"""Shared transfer utilities. The vendored official architecture is unchanged."""
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
MODEL_CONFIG = dict(in_shape=[5, 1, 128, 128], mlp_ratio=8, hid_S=32,
                    N_S=4, N_T=8, spatio_kernel_enc=3, spatio_kernel_dec=3,
                    drop=0., drop_path=.1, mem_slots=240)
THRESHOLDS = (8., 131., 201.)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def source_sha256(path):
    """Stable across Windows CRLF and Linux LF checkouts."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8-sig'))
    cfg['_config_path'] = str(path)
    for k in ('rainy_repo', 'nea_root', 'work_root', 'pretrained', 'manifest', 'pangu_model'):
        p = Path(cfg[k]).expanduser()
        cfg[k] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    for key in ('loss_leads_min', 'evaluation_leads_min'):
        if not cfg[key] or any(x not in range(10, 201, 10) for x in cfg[key]):
            raise ValueError(f'{key} must contain genuine ten-minute model leads')
        if cfg[key] != sorted(set(cfg[key])):
            raise ValueError(f'{key} must be sorted without duplicates')
    if not set(cfg['evaluation_leads_min']) <= set(cfg['loss_leads_min']):
        raise ValueError('Evaluate only leads that were supervised during fine-tuning')
    if cfg['training_stage'] not in ('matching', 'two_stage'):
        raise ValueError('training_stage must be matching or two_stage')
    if cfg['training_stage'] == 'two_stage' and cfg['loss_leads_min'] != list(range(10, 201, 10)):
        raise ValueError('Official two-stage memory training requires all twenty targets')
    if cfg['guidance'] not in ('valid', 'zero') or cfg['trainable'] not in ('all', 'decoder'):
        raise ValueError('Invalid guidance or trainable setting')
    if cfg['selection'] not in ('val_csi', 'val_loss'):
        raise ValueError('selection must be val_csi or val_loss')
    if cfg['initialization_interval_hours'] not in (1, 3, 6, 12, 24):
        raise ValueError('Initialization interval must divide a UTC day')
    if cfg['initialization_lag_hours'] < 0:
        raise ValueError('Initialization lag cannot be negative')
    if cfg['batch_size'] < 1 or cfg['epochs'] < 1 or cfg['patience'] < 1 or cfg['workers'] < 0:
        raise ValueError('Batch size, epochs and patience must be positive; workers nonnegative')
    if cfg['learning_rate'] <= 0 or cfg['weight_decay'] < 0 or cfg['spectral_weight'] < 0:
        raise ValueError('Invalid optimizer/loss settings')
    return cfg


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_model(cfg, device, checkpoint=None):
    from official_model import PW_FouCast
    expected = json.loads((HERE / 'SOURCE.json').read_text())
    if source_sha256(HERE / 'official_model.py') != expected['official_model_normalized_sha256']:
        raise ValueError('Official model source changed; review compatibility before proceeding')
    model = PW_FouCast(SimpleNamespace(output_length=20), **MODEL_CONFIG)
    if checkpoint:
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if ck['model_config'] != MODEL_CONFIG:
            raise ValueError('Fine-tuned checkpoint architecture differs')
        state = ck['model']
    else:
        if sha256(cfg['pretrained']) != expected['checkpoint_sha256']:
            raise ValueError('Pretrained file does not match the reproduced official checkpoint')
        raw = load_file(cfg['pretrained'], device='cpu')
        state = {k.removeprefix('module.'): v for k, v in raw.items()}
    # Strict loading: no tensor is silently skipped or reinitialized.
    model.load_state_dict(state, strict=True)
    return model.to(device)


def normalized_pangu(upper):
    """Official variable order Z,Q,T,U,V; level indices 2:6 = 850,700,600,500 hPa."""
    stats = json.loads((HERE / 'pangu_statistics.json').read_text())
    upper = np.asarray(upper, dtype=np.float32)
    if upper.shape != (20, 5, 13, 32, 32):
        raise ValueError(f'Expected original upper-air array, got {upper.shape}')
    mean = np.array(stats['mean_pangu'], np.float32)[None, :, :, None, None]
    std = np.array(stats['std_pangu'], np.float32)[None, :, :, None, None]
    x = ((upper - mean) / std)[:, :, 2:6].reshape(20, 20, 32, 32)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite Pangu features')
    return x


def resize_radar(x, size):
    # Continuous ordinal scores already block-averaged by the original NEA prep.
    # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html
    return torch.nn.functional.interpolate(x, size=(size, size), mode='bilinear',
                                           align_corners=False, antialias=True)


def transfer_loss(prediction, target96, leads, spectral_weight):
    idx = torch.tensor([x // 10 - 1 for x in leads], device=prediction.device)
    pred = prediction.index_select(1, idx)
    b, t = pred.shape[:2]
    pred = resize_radar(pred.reshape(b * t, 1, 128, 128), 96).reshape(b, t, 96, 96)
    if pred.shape != target96.shape:
        raise ValueError('Loss target shape does not match selected forecast leads')
    mse = (pred - target96).square().mean()
    # Keep the authors' unnormalized FFT convention and 0.57 coefficient.
    # This is a documented transfer loss on the native grid, not paper retraining.
    spectral = (torch.fft.fft2(pred) - torch.fft.fft2(target96)).abs().mean()
    return mse + spectral_weight * spectral


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def atomic_save(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def peak_process_ram_bytes():
    """Measure this interpreter, avoiding the Windows venv launcher/child trap."""
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        class Memory(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[
                (name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize',
                'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
        fn=ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes=[wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
        fn.restype=wintypes.BOOL
        value=Memory()
        value.cb=ctypes.sizeof(value)
        if fn(wintypes.HANDLE(-1),ctypes.byref(value),value.cb):
            return int(value.PeakWorkingSetSize)
        return None
    import resource
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform=='darwin' else value*1024)
