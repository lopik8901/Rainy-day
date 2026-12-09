"""Minimal SimVP training loop (CPU, or a CUDA GPU when PyTorch can see one).

  python scripts/train.py check              one training step of every variant on random frames; needs no data
  python scripts/train.py overfit            prove the code learns: memorise 8 sequences
  python scripts/train.py bench [H W BATCH]  time a few training steps, no saving (other sizes use random frames)
  python scripts/train.py train EPOCHS [NAME [INIT]]
                                             train; resumes from the last finished epoch if interrupted.
                                             INIT names a run whose best checkpoint is the starting point
                                             (fine-tuning, at a lower learning rate).

NAME is a dataset (sevir or nea) followed by any of these options, joined with "_", e.g. nea_aug_cap:
  aug     NEA only. Extra training patches cut from the 240 km frames (prep_nea.py crops, most with storms),
          random quarter-turns and mirroring, and errors weighted by observed intensity (WEIGHTS).
  cap     use the gentler WEIGHTS_CAP for the weighted loss (aimed at the light-rain over-forecast seen with aug).
  freeze  keep the outermost encoder layer, the outermost decoder layer and the readout fixed at their INIT
          values and train the rest (partial-freeze fine-tuning, after Beutler et al. 2024). Needs INIT.
  facl    Fourier Amplitude and Correlation Loss in place of MSE, with a sigmoid on the output (Yan et al.,
          NeurIPS 2024; written from the paper's equations). INIT, if given, must also be a facl run.
  corr    a small SimVP that corrects the optical-flow forecast: it sees the 13 inputs plus the 12
          extrapolated frames and predicts what to add to the extrapolation. Starts as pure optical flow.
          The extrapolations are computed once with pysteps and cached under <data root>/proc/<dataset>/.
  short   train on the first 3 forecast frames only (5 to 15 minutes); the later frames are then meaningless.
  sN      random seed N (e.g. nea_facl_s2), for repeat runs. Without it the seed is 0.
  rN      independent repeat N (e.g. nea_facl_short_r1): seed N as with sN, but each epoch's shuffle is seeded with the
          pair (N, epoch). With sN it is N + epoch, so seed 2's epoch order is seed 1's shifted by one epoch.
  all     with aug: every rainy 240 km patch (prep_nea.py crops all, about 26,700) instead of the 3,000 of aug,
          read from disk batch by batch.
  prob    NEA only. The model gives, for each forecast frame, the probability that intensity is at or above each of
          LEVELS (3 output channels), trained with weighted binary cross-entropy (PROB_WEIGHT). It has its own loss
          and readout, so it cannot be combined with facl, cap, corr or freeze, and aug adds its patches but not
          its loss weights. INIT may be any run: every tensor whose shape matches is loaded (all but the readout).
          predict() turns the probabilities into a field the scorer reads as before (see prob_field).
  jac     with prob: adds a soft CSI (soft Jaccard) term per level to the cross-entropy, so the loss also rewards
          overlap between the forecast and observed areas directly.
  lr10    when fine-tuning from INIT, use a tenth of the from-scratch learning rate (1e-4) instead of 3e-4.
  deploy  NEA only. Train on the train, validation AND test samples of index.csv, for a final model to be used on
          later data. Nothing is left to validate on, so the last epoch is kept and the val columns are empty.
          Such a model must only be judged on frames recorded after the last one in index.csv.
Validation and test data are always the plain sets, unchanged.

Inputs are 13 frames, targets the next 12, both scaled to 0-1 (pixel / 255). SimVP returns as many
frames as it is given, so the first 12 outputs are used. Loss is mean squared error unless an option changes it.
Checkpoints: <data root>/ckpt/simvp_<NAME>/{last,best}.pt   Log: outputs/results/train_log_simvp_<NAME>.csv
"""
import csv
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from common import N_IN, N_OUT, REPO, ROOT, SEQ
from simvp import SimVP_Model

SEED = 0
THREADS = 6  # of 8 physical cores: leaves room for the desktop and the NEA collector
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH, LR = 16, 1e-3
# loss weight by observed intensity on the 0-255 scale: echo-free 1, any echo 2, Light-to-Moderate 5, Moderate 10, Heavy 30
# (the same ladder as the HKO-7 benchmark's balanced MSE; the class boundaries are NEA's, see prep_nea.py). Not tuned.
WEIGHTS = ((8, 1.0), (93, 3.0), (131, 5.0), (201, 20.0))
WEIGHTS_CAP = ((8, 0.5), (93, 0.5), (131, 1.0), (201, 2.0))  # cumulative 1 / 1.5 / 2 / 3 / 5. A guess, not tuned.
FACL_ALPHA = 0.1  # share of training at the end that uses the amplitude loss only (the paper suggests 0.1 or 0.2)
LR_FINETUNE = 3e-4  # not tuned: a third of the from-scratch rate so the pretrained weights are not washed out
# Smallest configuration that keeps SimVP's structure: 4 encoder/decoder layers (96 -> 24 latent grid),
# 4 translator blocks. OpenSTL's default is hid_S=16, hid_T=256, N_S=4, N_T=4.
MODEL = dict(in_shape=(N_IN, 1, 96, 96), hid_S=32, hid_T=128, N_S=4, N_T=4)
MODEL_CORR = dict(in_shape=(SEQ, 1, 96, 96), hid_S=8, hid_T=64, N_S=4, N_T=4)  # 1.15 M parameters, a quarter of MODEL
OPTIONS = {"aug", "cap", "freeze", "facl", "corr", "short", "all", "prob", "deploy", "jac", "lr10"}
N_SHORT = 3
LEVELS = (8, 131, 201)  # prob: any echo, Moderate, Heavy on the 0-255 scale, the levels the scorer uses (CFG["nea"] in baselines.py)
# prob: loss weight on the cells at or above each level. With weight w the trained output is 0.5 where the true
# chance is 1 / (1 + w), and CSI is highest when a cell is called at a true chance of CSI / (1 + CSI) (half the best
# F1). So w = 1 / CSI makes the 0.5 cut used by prob_field the best one for CSI. 1 / CSI of nea_facl_short at 10
# minutes (0.711, 0.540, 0.339) is 1.4, 1.9, 2.9, rounded here. Weights that undo the rarity instead (about 6, 80, 600
# for 15%, 1.2% and 0.17% of cells) would call a cell Heavy at a 0.17% chance, nearly all false alarms. A guess, not tuned.
PROB_WEIGHT = (1.5, 2.0, 3.0)
MODEL_PROB = dict(MODEL, out_ch=len(LEVELS))
JAC_WEIGHT = 1.0  # jac: the soft CSI term counts as much as the cross-entropy. A guess, not tuned.


def opts(name):
    """'nea_aug_cap' -> ('nea', {'aug', 'cap'})."""
    base, *o = name.split("_")
    seeds = [t for t in o if t[0] in "sr" and t[1:].isdigit()]  # sN or rN is the seed, see seed_of
    o = set(o) - set(seeds)
    assert base in ("sevir", "nea") and o <= OPTIONS and len(seeds) <= 1, f"unknown run name {name}"
    assert "all" not in o or "aug" in o, f"{name}: all means every aug patch, write aug_all"
    assert base == "nea" or not o & {"prob", "deploy"}, f"{name}: prob and deploy are for NEA runs"
    assert "prob" not in o or not o & {"facl", "cap", "corr", "freeze"}, f"{name}: prob has its own loss and a new readout"
    assert "jac" not in o or "prob" in o, f"{name}: jac is an extra loss term for prob, write prob_jac"
    assert "corr" not in o or not o & {"all", "deploy"}, f"{name}: corr keeps one optical-flow cache per split, which all or deploy would overwrite"
    return base, o


def seed_of(name):
    return next((int(t[1:]) for t in name.split("_") if t[0] in "sr" and t[1:].isdigit()), 0)


def epoch_rng(name, epoch):
    """The shuffle and augmentation stream of one epoch. It depends only on the run name and the epoch, so resume is exact."""
    r = [int(t[1:]) for t in name.split("_") if t[0] == "r" and t[1:].isdigit()]
    # a spawn key, not the list [N, epoch]: numpy pads seeds with zeros, so [N, 0] is the same stream as sN's N + 0
    return np.random.default_rng(np.random.SeedSequence(r[0], spawn_key=(epoch,)) if r else seed_of(name) + epoch)


class Parts:
    """Two arrays read as one along the first axis without copying either (the second can be a memory-mapped file)."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def __len__(self):
        return len(self.a) + len(self.b)

    def __getitem__(self, idx):  # idx: a sorted integer array, which is all batch() is ever given
        n = len(self.a)
        return np.concatenate([self.a[idx[idx < n]], self.b[idx[idx >= n] - n]])


def load(split, name="sevir"):
    """uint8 [n, 25, 96, 96] for one split; with corr, [n, 37, 96, 96]: 13 inputs, 12 extrapolated, 12 targets."""
    ds, o = opts(name)
    assert "deploy" not in o or split == "train", f"{name} trains on every sample in index.csv: none is left to validate or test it on"
    rows = [r for r in csv.DictReader(open(ROOT / f"proc/{ds}/index.csv")) if r["split"] == split or "deploy" in o]
    if ds == "nea":
        frames = np.load(ROOT / "proc/nea/frames.npy", mmap_mode="r")
        data = np.stack([frames[int(r["start"]):int(r["start"]) + SEQ] for r in rows])
    else:
        files = {f: np.load(ROOT / f"proc/sevir/{f}.npy", mmap_mode="r") for f in {r["file"] for r in rows}}
        data = np.stack([files[r["file"]][int(r["event"]), int(r["start"]):int(r["start"]) + SEQ] for r in rows])
    more = "aug" in o and split == "train"
    if more and "all" in o:  # about 6 GB: left on disk, batch() reads the patches it needs
        return Parts(data, np.load(ROOT / "proc/nea/crops240_all.npy", mmap_mode="r"))
    if more:
        data = np.concatenate([data, np.load(ROOT / "proc/nea/crops240.npy")])
    if "corr" in o:
        cache = ROOT / f"proc/{ds}/lk_{split}{'_aug' if more else ''}.npy"
        if not cache.exists() or len(np.load(cache, mmap_mode="r")) != len(data):
            import baselines  # pysteps; only needed here
            mask, lk = np.ones(data.shape[2:], bool), np.zeros((len(data), N_OUT, *data.shape[2:]), np.uint8)
            for i, x in enumerate(data):
                lk[i] = np.rint(np.clip(baselines.lagrangian(x[:N_IN].astype(np.float32), mask, baselines.CFG[ds]["db"])[0], 0, 255))
                if i % 200 == 0:
                    print(f"optical-flow extrapolation {i}/{len(data)}", flush=True)
            np.save(cache, lk)
        data = np.concatenate([data[:, :N_IN], np.load(cache), data[:, N_IN:]], axis=1)
    return data


def batch(data, idx):
    x = torch.from_numpy(data[idx].astype(np.float32) / 255.0).unsqueeze(2).to(DEV)  # [B, T, 1, H, W]
    return x[:, :-N_OUT].contiguous(), x[:, -N_OUT:]  # the model reshapes with .view, which needs contiguous input


def predict(model, x, o=frozenset()):
    """The 12 forecast frames for a batch of inputs, as each option defines them."""
    if "corr" in o:
        return x[:, N_IN:] + model(x)[:, N_IN:]  # extrapolation plus the learned correction
    if "prob" in o:
        return prob_field(prob_levels(model, x))
    out = model(x)[:, :N_OUT]
    return torch.sigmoid(out) if "facl" in o else out


def prob_levels(model, x):
    """[B, 12, 3, H, W]: a prob model's probability that each forecast cell is at or above each of LEVELS.
    These are the outputs as trained, so they run high: without jac the true chance is p / (p + w (1 - p)), w from PROB_WEIGHT."""
    return torch.sigmoid(model(x)[:, :N_OUT])


def prob_field(p):
    """Probabilities [B, T, 3, H, W] -> [B, T, 1, H, W] on the 0-1 intensity scale, for the unchanged scorer: each cell
    gets the highest level whose probability is at least 0.5, as (level + 0.5) / 255, or 0 if none. The half keeps
    it above the scorer's threshold after rounding. A higher level at 0.5 or more counts for the lower levels too."""
    return ((p >= 0.5) * (p.new_tensor(LEVELS).view(-1, 1, 1) + 0.5) / 255).amax(2, keepdim=True)


def facl(pred, y, use_fal):
    """Fourier amplitude loss (how much energy at each spatial scale) or Fourier correlation loss (where it is)."""
    fp, fy = (torch.fft.fft2(a.float(), norm="ortho") for a in (pred, y))
    if use_fal:
        return ((fp.abs() - fy.abs()) ** 2).mean()
    return 1 - (fp.conj() * fy).sum().real / ((fp.abs() ** 2).sum() * (fy.abs() ** 2).sum()).sqrt().clamp_min(1e-8)


def loss_fn(model, x, y, o=frozenset(), use_fal=None):
    """use_fal is None for plain or weighted MSE; True / False picks the FACL term for this step."""
    if "prob" in o:  # one yes/no target per level; frame values are whole numbers / 255, so the half step is exact
        n = N_SHORT if "short" in o else N_OUT
        hit = torch.cat([y[:, :n] >= (t - 0.5) / 255 for t in LEVELS], 2).float()
        out = model(x)[:, :n]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, hit, pos_weight=torch.tensor(PROB_WEIGHT, device=DEV).view(-1, 1, 1))
        if "jac" in o:
            # 1 - soft CSI per level, summed over the whole batch and not per sample: Heavy is 0.17% of cells, so most
            # single samples have none and their term would be pure noise (it is still noisy for Heavy at batch 16)
            p, dims = torch.sigmoid(out), (0, 1, 3, 4)
            both = (p * hit).sum(dims)
            loss = loss + JAC_WEIGHT * (1 - both / (p.sum(dims) + hit.sum(dims) - both + 1e-6)).mean()
        return loss
    pred = predict(model, x, o)
    if "short" in o:
        pred, y = pred[:, :N_SHORT], y[:, :N_SHORT]
    if use_fal is not None:
        return facl(pred, y, use_fal)
    err = (pred - y) ** 2
    if o & {"aug", "cap"}:
        err = err * (1.0 + sum(w * (y >= t / 255.0) for t, w in (WEIGHTS_CAP if "cap" in o else WEIGHTS)))
    return err.mean()


def peak_mb():
    if DEV.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
    import ctypes
    import ctypes.wintypes

    class C(ctypes.Structure):
        _fields_ = [("cb", ctypes.wintypes.DWORD), ("faults", ctypes.wintypes.DWORD)] + \
                   [(n, ctypes.c_size_t) for n in ("peak_wss", "wss", "a", "b", "c", "d", "e", "f")]
    c = C()
    c.cb = ctypes.sizeof(c)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.wintypes.HANDLE(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.peak_wss / 1e6


def model_cfg(o):
    return MODEL_CORR if "corr" in o else MODEL_PROB if "prob" in o else MODEL


def setup(o=frozenset()):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(THREADS)
    cfg = model_cfg(o)
    model = SimVP_Model(**cfg).to(DEV)
    if "corr" in o:  # a zero readout makes the untrained corrector exactly the optical-flow forecast
        torch.nn.init.zeros_(model.dec.readout.weight)
        torch.nn.init.zeros_(model.dec.readout.bias)
    print(f"SimVP {cfg}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {DEV}, {THREADS} threads")
    return model


def load_init(model, weights, partial=False):
    """Copy a checkpoint's weights into the model. partial: only the tensors whose shape matches; returns the names left out."""
    own = model.state_dict()
    skip = [k for k, v in weights.items() if partial and (k not in own or v.shape != own[k].shape)]
    model.load_state_dict({k: v for k, v in weights.items() if k not in skip}, strict=not partial)
    return skip


def rate(o, init):
    return (LR / 10 if "lr10" in o else LR_FINETUNE) if init else LR


def freeze(model):
    for part in (model.enc.enc[0], model.dec.dec[-1], model.dec.readout):
        part.requires_grad_(False)


def check():
    """One optimiser step per variant on random frames, plus the properties each option promises."""
    rng = np.random.default_rng(0)
    y = torch.rand(2, N_OUT, 1, 96, 96, device=DEV)
    assert facl(y, y, True).item() < 1e-9 and abs(facl(y, y, False).item()) < 1e-5, "FACL of identical fields is not 0"
    assert abs(facl(y, torch.roll(y, 5, -1), True).item()) < 1e-6, "the amplitude loss should ignore a shift"
    assert opts("nea_facl_s2") == ("nea", {"facl"}) and seed_of("nea_facl_s2") == 2 and seed_of("sevir") == 0
    assert opts("nea_facl_short_r2") == ("nea", {"facl", "short"}) and seed_of("nea_facl_short_r2") == 2
    order = lambda name, epoch: epoch_rng(name, epoch).permutation(1000)
    assert np.array_equal(order("nea_facl_s1", 3), np.random.default_rng(4).permutation(1000)), "sN must shuffle as it always did"
    assert np.array_equal(order("nea_s2", 0), order("nea_s1", 1)), "sN must shuffle as it always did"
    assert not any(np.array_equal(order("nea_r2", 0), order(n, e)) for n in ("nea_r1", "nea_s2") for e in range(20)), "rN repeats share a shuffle"
    assert (rate(set(), None), rate(set(), "sevir"), rate({"lr10"}, None)) == (LR, LR_FINETUNE, LR) and abs(rate({"lr10"}, "sevir") - 1e-4) < 1e-12
    for bad in ("nea_all", "sevir_prob", "sevir_deploy", "nea_prob_facl", "nea_corr_deploy", "nea_s1_r1", "nea_jac", "nea_facl_jac"):
        try:
            opts(bad)
        except AssertionError:
            continue
        raise AssertionError(f"{bad} should be refused")

    global ROOT  # all and deploy change what load() reads: try them on a made-up data root
    real = ROOT
    with tempfile.TemporaryDirectory() as tmp:
        try:
            ROOT = Path(tmp)
            (ROOT / "proc/nea").mkdir(parents=True)
            np.save(ROOT / "proc/nea/frames.npy", rng.integers(0, 255, (4 * SEQ, 96, 96), dtype=np.uint8))
            np.save(ROOT / "proc/nea/crops240_all.npy", rng.integers(0, 255, (5, SEQ, 96, 96), dtype=np.uint8))
            csv.writer(open(ROOT / "proc/nea/index.csv", "w", newline="")).writerows(
                [["split", "start"], *[[s, i * SEQ] for i, s in enumerate(("train", "val", "train", "test"))]])
            every, crops = load("train", "nea_deploy"), np.load(ROOT / "proc/nea/crops240_all.npy")
            assert len(load("train", "nea")) == 2 and len(load("val", "nea")) == 1 and len(every) == 4, "deploy should add the val and test samples"
            both, idx = load("train", "nea_aug_all_deploy"), np.array([1, 3, 4, 8])
            assert len(both) == 9 and np.array_equal(both[idx], np.concatenate([every[[1, 3]], crops[[0, 4]]])), "all: wrong patches"
            assert isinstance(both.b, np.memmap) and batch(both, idx)[1].shape == (4, N_OUT, 1, 96, 96)
            del both  # Windows cannot delete the folder while the file is mapped
            try:
                load("val", "nea_deploy")
            except AssertionError:
                pass
            else:
                raise AssertionError("a deploy run must have no validation set")
        finally:
            ROOT = real
    print("ok all and deploy: load() on a made-up data root")

    p = torch.rand(2, N_OUT, 3, 8, 8, device=DEV)
    scored = prob_field(p).clamp(0, 1).cpu().numpy() * 255.0  # as baselines.py does before it applies its thresholds
    assert scored.shape == (2, N_OUT, 1, 8, 8)
    for k, t in enumerate(LEVELS):
        assert np.array_equal(scored >= float(t), (p[:, :, k:] >= 0.5).any(2, keepdim=True).cpu().numpy()), "prob_field does not match the scorer"
    model, x = setup({"prob"}), torch.rand(2, N_IN, 1, 96, 96, device=DEV)
    assert load_init(model, setup().state_dict(), partial=True) == ["dec.readout.weight", "dec.readout.bias"]
    with torch.no_grad():
        p = prob_levels(model, x)
        assert p.shape == (2, N_OUT, 3, 96, 96) and 0 <= p.min() and p.max() <= 1
        assert torch.equal(predict(model, x, {"prob"}), prob_field(p)) and predict(model, x, {"prob"}).shape == y.shape
        late = torch.rand_like(y)  # short: the targets after 15 minutes must not matter
        late[:, :N_SHORT] = y[:, :N_SHORT]
        assert loss_fn(model, x, y, {"prob", "short"}) == loss_fn(model, x, late, {"prob", "short"}) != loss_fn(model, x, late, {"prob"})
        bce, jac = loss_fn(model, x, y, {"prob"}), loss_fn(model, x, y, {"prob", "jac"})
        assert 0 < jac - bce <= JAC_WEIGHT, "jac should add a soft CSI term between 0 and 1"
        model.dec.readout.weight.zero_()
        model.dec.readout.bias.fill_(20.0)  # says yes at every level everywhere
        full = torch.ones_like(y)  # and the truth is Heavy everywhere: perfect overlap, so the soft CSI term is 0
        assert abs(loss_fn(model, x, full, {"prob", "jac"}) - loss_fn(model, x, full, {"prob"})) < 1e-4, "soft CSI of a perfect forecast is not 1"
    print("ok prob: field matches the scorer's thresholds, a non-prob checkpoint loads except the readout")

    for name in ("nea", "nea_aug", "nea_aug_cap", "nea_freeze", "sevir_facl", "nea_corr", "nea_aug_cap_freeze", "nea_aug_facl", "nea_facl_short_s1",
                 "nea_facl_short_r1", "nea_aug_all_facl_short", "nea_prob", "nea_prob_short_r1", "nea_facl_short_deploy",
                 "nea_prob_jac_short", "nea_prob_short_lr10"):
        o = opts(name)[1]
        model = setup(o)
        if "freeze" in o:
            freeze(model)
        data = rng.integers(0, 255, (2, SEQ + N_OUT * ("corr" in o), 96, 96), dtype=np.uint8)
        x, y = batch(data, np.arange(2))
        if "corr" in o:
            assert torch.equal(predict(model, x, o), x[:, N_IN:]), "untrained corrector should equal the extrapolation"
        before = {k: v.clone() for k, v in model.state_dict().items()}
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
        for use_fal in ((True, False) if "facl" in o else (None,)):
            loss = loss_fn(model, x, y, o, use_fal)
            assert torch.isfinite(loss), name
            opt.zero_grad()
            loss.backward()
            opt.step()
        moved = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
        fixed = {k for k in before if k.startswith(("enc.enc.0.", "dec.dec.3.", "dec.readout."))}
        assert moved and (not (moved & fixed) if "freeze" in o else moved & fixed), f"{name}: wrong layers were updated"
        print(f"ok {name}: loss {loss.item():.4f}, {len(moved)} of {len(before)} tensors updated")
    print("all variants ran one step on", DEV)


def overfit():
    model, data = setup(), load("train")[:8]
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    x, y = batch(data, np.arange(8))
    persist = torch.nn.functional.mse_loss(x[:, -1:].expand(-1, N_OUT, -1, -1, -1), y).item()
    first = None
    for step in range(300):
        loss = loss_fn(model, x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or loss.item()
        if step % 50 == 0 or step == 299:
            print(f"step {step:3d} loss {loss.item():.5f}", flush=True)
    print(f"overfit: loss {first:.5f} -> {loss.item():.5f}; persistence on the same 8 sequences {persist:.5f}")
    assert loss.item() < 0.2 * first and loss.item() < persist, "model failed to memorise 8 sequences"


def bench(h=None, w=None, bs=BATCH):
    model = setup()
    # speed does not depend on pixel values, so other grid sizes are timed on random frames
    data = np.random.randint(0, 255, (8 * bs, N_IN + N_OUT, h, w), np.uint8) if h else load("train")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    times = []
    for i in range(8):
        t = time.perf_counter()
        loss = loss_fn(model, *batch(data, np.arange(i * bs, (i + 1) * bs)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t)
    s = float(np.median(times[2:]))
    print(f"{data.shape[2]}x{data.shape[3]}, batch {bs}: {s:.2f} s/step (median of 6), {s / bs:.3f} s/sample, peak RAM {peak_mb():.0f} MB")


def train(epochs, name="sevir", init=None):
    CKPT, LOG = ROOT / "ckpt" / f"simvp_{name}", REPO / "outputs" / "results" / f"train_log_simvp_{name}.csv"
    global SEED
    o, SEED = opts(name)[1], seed_of(name)
    assert init or "freeze" not in o, "freeze needs INIT: there is nothing worth keeping fixed in a new model"
    assert not init or "corr" not in o, "corr trains a new small model; give no INIT"
    assert init or "lr10" not in o, "lr10 is a fine-tuning rate: give INIT"
    assert not init or "prob" in o or ("facl" in o) == ("facl" in opts(init)[1]), "a facl run can only start from a facl run"
    model, tr, va, aug, cfg = setup(o), load("train", name), [] if "deploy" in o else load("val", name), "aug" in o, model_cfg(o)
    steps, lr = len(tr) // BATCH, rate(o, init)
    start, best = 0, float("inf")
    CKPT.mkdir(parents=True, exist_ok=True)
    resume = (CKPT / "last.pt").exists()
    if init and not resume:
        skip = load_init(model, torch.load(ROOT / "ckpt" / f"simvp_{init}" / "best.pt", weights_only=False, map_location=DEV)["model"], "prob" in o)
        print(f"starting from the best simvp_{init} checkpoint, learning rate {lr}" + (f"; shape differs, so left as new: {skip}" if skip else ""))
    if "freeze" in o:
        freeze(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    if resume:
        ck = torch.load(CKPT / "last.pt", weights_only=False, map_location=DEV)
        assert ck["epochs"] == epochs and ck["model_cfg"] == cfg, "checkpoint is from a different run; move it away first"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resuming at epoch {start}")
    else:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        csv.writer(open(LOG, "w", newline="")).writerow(["epoch", "train_loss", "val_loss", "sec_per_step", "epoch_min", "peak_ram_mb", "val_mse_plain"])
    print(f"train {len(tr)} samples, val {len(va)}, {steps} steps/epoch, {epochs} epochs", flush=True)
    if "deploy" in o:
        last = list(csv.DictReader(open(ROOT / "proc/nea/index.csv")))[-1]["time"]
        print(f"{'!' * 110}\nDEPLOY RUN: the training data is EVERY sample in index.csv (train + validation + test). No held-out data is left,\n"
              f"so val is empty (nan) and the last epoch is kept. The last sample starts {last} and runs 2 hours:\n"
              f"judge simvp_{name} ONLY on radar frames recorded after that. A score on the current test set is not a test.\n{'!' * 110}", flush=True)
    for epoch in range(start, epochs):
        t0, total = time.perf_counter(), 0.0
        rng = epoch_rng(name, epoch)
        order = rng.permutation(len(tr))
        model.train()
        for i in range(steps):
            x, y = batch(tr, np.sort(order[i * BATCH:(i + 1) * BATCH]))
            if aug:  # the same random quarter-turn and mirror for inputs and targets
                turn, mirror = int(rng.integers(4)), bool(rng.integers(2))
                x, y = (torch.rot90(a.flip(-1) if mirror else a, turn, (-2, -1)).contiguous() for a in (x, y))
            use_fal = None
            if "facl" in o:  # correlation loss first, amplitude loss more and more often, amplitude only for the last ALPHA
                done = (epoch * steps + i) / (epochs * steps)
                use_fal = bool(rng.random() > max(0.0, 1 - done / (1 - FACL_ALPHA)))
            loss = loss_fn(model, x, y, o, use_fal)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        sec = (time.perf_counter() - t0) / steps
        model.eval()
        with torch.no_grad():
            vb = [batch(va, np.arange(i, min(i + 32, len(va)))) for i in range(0, len(va), 32)]
            val, plain = (float(np.mean([loss_fn(model, x, y, w).item() for x, y in vb] or [np.nan])) for w in (o, o - {"aug", "cap"}))
        best = min(best, val)
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                     epochs=epochs, best=best, model_cfg=cfg)
        torch.save(state, CKPT / "tmp.pt")
        (CKPT / "tmp.pt").replace(CKPT / "last.pt")
        # MSE rewards blur, which facl exists to remove, so a facl run keeps its last epoch instead of the lowest-MSE one;
        # a deploy run has no validation set to choose with
        if val == best or o & {"facl", "deploy"}:
            torch.save(dict(model=model.state_dict(), model_cfg=cfg, epoch=epoch, val_mse=val), CKPT / "best.pt")
        row = [epoch, round(total / steps, 6), round(val, 6), round(sec, 3), round((time.perf_counter() - t0) / 60, 2), round(peak_mb()), round(plain, 6)]
        csv.writer(open(LOG, "a", newline="")).writerow(row)
        print(time.strftime("%H:%M:%S"), dict(zip(["epoch", "train", "val", "s/step", "min", "ram_mb"], row)), flush=True)


if __name__ == "__main__":
    {"check": check, "overfit": overfit, "bench": lambda: bench(*map(int, sys.argv[2:])),
     "train": lambda: train(int(sys.argv[2]), *sys.argv[3:5])}[sys.argv[1]]()
