"""Read-only access to the existing NEA arrays; separate transfer manifests/caches."""
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch

from core import json_write, resize_radar, sha256, source_sha256

UTC = dt.timezone.utc
SGT = dt.timezone(dt.timedelta(hours=8))


def parse_time(value):
    value = dt.datetime.fromisoformat(value)
    if value.tzinfo is None:
        raise ValueError('UTC/offset-aware timestamps are required for atmospheric inputs')
    return value.astimezone(UTC)


def initialization(issue, cfg):
    shifted = issue - dt.timedelta(hours=cfg['initialization_lag_hours'])
    h = cfg['initialization_interval_hours']
    return shifted.replace(hour=shifted.hour // h * h, minute=0, second=0, microsecond=0)


def tag(time):
    return time.astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')


def load_rows(cfg, split=None):
    with open(cfg['manifest'], newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if split is None or r['split'] == split]


def prepare_manifest(cfg):
    root = Path(cfg['nea_root'])
    meta = np.load(root / 'meta.npz')
    valid = meta['valid'].astype(bool)
    frames = np.load(root / 'frames.npy', mmap_mode='r')
    if frames.shape != (len(valid), 96, 96) or frames.dtype != np.uint8:
        raise ValueError('Expected the original uint8 NEA [time,96,96] arrays')
    first = dt.datetime.fromisoformat(str(meta['t0'])).replace(tzinfo=SGT)
    boundaries = {
        'train': (first, dt.datetime(2026, 11, 1, tzinfo=SGT)),
        'val': (dt.datetime(2026, 11, 1, tzinfo=SGT), dt.datetime(2026, 11, 16, tzinfo=SGT)),
        'test': (dt.datetime(2026, 11, 16, tzinfo=SGT), first + dt.timedelta(minutes=5 * len(valid))),
    }
    with (root / 'index.csv').open(newline='') as f:
        old = list(csv.DictReader(f))
    rows, rejected = [], {'gap_or_edge': 0, 'split_boundary': 0}
    last = 40 if cfg['require_full_context'] else max(cfg['loss_leads_min']) // 5
    for r in old:
        issue_slot = int(r['start']) + 12  # Original SimVP issue = its thirteenth input.
        left, right = issue_slot - 12, issue_slot + last
        if left < 0 or right >= len(valid) or not valid[left:right + 1].all():
            rejected['gap_or_edge'] += 1
            continue
        lo, hi = boundaries[r['split']]
        a, b = [first + dt.timedelta(minutes=5 * x) for x in (left, right)]
        if a < lo or b >= hi:
            rejected['split_boundary'] += 1
            continue
        issue = (first + dt.timedelta(minutes=5 * issue_slot)).astimezone(UTC)
        init = initialization(issue, cfg)
        rows.append(dict(split=r['split'], issue_slot=issue_slot,
                         issue_utc=issue.isoformat(), initialization_utc=init.isoformat(),
                         sample_id=tag(issue)))
    out = Path(cfg['manifest'])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['split', 'issue_slot', 'issue_utc',
                                             'initialization_utc', 'sample_id'])
        writer.writeheader()
        writer.writerows(rows)
    report = {'retained': {s: sum(r['split'] == s for r in rows) for s in boundaries},
              'rejected': rejected, 'source_range_sgt': [first.isoformat(),
                  (first + dt.timedelta(minutes=5 * (len(valid)-1))).isoformat()],
              'loss_leads_min': cfg['loss_leads_min'], 'require_full_context': cfg['require_full_context'],
              'baseline_input_frames': 13, 'pwfoucast_input_offsets_min': [-40,-30,-20,-10,0],
              'source_index_sha256': sha256(root/'index.csv'), 'meta_sha256': sha256(root/'meta.npz'),
              'manifest_sha256': sha256(out), 'config': cfg}
    json_write(out.with_suffix('.json'), report)
    return report


def validate_manifest(cfg):
    path = Path(cfg['manifest'])
    report = json.loads(path.with_suffix('.json').read_text())
    if report['manifest_sha256'] != sha256(path):
        raise ValueError('Manifest changed; regenerate it with prepare')
    for k in ('loss_leads_min', 'require_full_context', 'nea_root', 'initialization_interval_hours',
              'initialization_lag_hours'):
        if report['config'][k] != cfg[k]:
            raise ValueError(f'Manifest was prepared with a different {k}; run prepare again')
    root = Path(cfg['nea_root'])
    if report['source_index_sha256'] != sha256(root/'index.csv') or report['meta_sha256'] != sha256(root/'meta.npz'):
        raise ValueError('Original NEA index/metadata changed; review the split before rebuilding')
    return report


def feature_file(cfg, row):
    return Path(cfg['work_root']) / 'features' / (row['sample_id'] + '.npz')


def read_feature(cfg, row):
    path = feature_file(cfg, row)
    if not path.exists():
        raise FileNotFoundError(f'Missing real Singapore Pangu cache: {path}. Run the pangu pipeline first.')
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['metadata']))
        feature = z['features'].astype(np.float32)
    expected = {'issue_utc': row['issue_utc'], 'initialization_utc': row['initialization_utc'],
                'bbox': cfg['bbox'], 'normalization_sha256': source_sha256(Path(__file__).parent/'pangu_statistics.json')}
    for k, value in expected.items():
        if meta.get(k) != value:
            raise ValueError(f'Atmospheric cache mismatch for {row["sample_id"]}: {k}')
    if parse_time(meta['initialization_utc']) > parse_time(row['issue_utc']):
        raise ValueError('Future initialization in Pangu inputs')
    if meta.get('source') != 'ERA5-initialized retrospective Pangu hindcast':
        raise ValueError('Missing/unsupported atmospheric forecast provenance')
    if meta.get('lead_minutes') != list(range(10,201,10)):
        raise ValueError('Atmospheric forecast lead times do not match the pretrained model')
    if len(meta.get('pangu_model_sha256','')) != 64 or not meta.get('initial_provenance',{}).get('hindcast_not_operational'):
        raise ValueError('Missing model hash or initial-state provenance')
    if feature.shape != (20,20,32,32) or not np.isfinite(feature).all():
        raise ValueError('Invalid normalized atmospheric feature array')
    return feature


class NEADataset(torch.utils.data.Dataset):
    # Lazy mmap reopening works with Windows spawn and Linux DataLoader workers.
    # Source: https://docs.pytorch.org/docs/2.15/data.html
    def __init__(self, cfg, split, limit=None):
        validate_manifest(cfg)
        self.cfg = cfg
        self.rows = load_rows(cfg, split)[:limit]
        if not self.rows:
            raise ValueError(f'No samples in {split}')
        self.frames = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.frames is None:
            self.frames = np.load(Path(self.cfg['nea_root'])/'frames.npy', mmap_mode='r')
        r = self.rows[i]
        k = int(r['issue_slot'])
        x = torch.from_numpy(self.frames[k + np.array([-8,-6,-4,-2,0])].astype(np.float32))[:,None] / 255
        x = resize_radar(x, 128)
        target = torch.from_numpy(self.frames[k + np.array(self.cfg['loss_leads_min'])//5].astype(np.float32))/255
        # Even the zero-guidance control requires verified real caches, ensuring matched samples.
        pangu = torch.from_numpy(read_feature(self.cfg, r))
        if self.cfg['guidance'] == 'zero':
            pangu.zero_()
        return x, pangu, target, i

    def __getstate__(self):
        state = self.__dict__.copy()
        state['frames'] = None
        return state
