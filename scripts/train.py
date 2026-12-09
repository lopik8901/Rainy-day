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
Validation and test data are always the plain sets, unchanged.

Inputs are 13 frames, targets the next 12, both scaled to 0-1 (pixel / 255). SimVP returns as many
frames as it is given, so the first 12 outputs are used. Loss is mean squared error unless an option changes it.
Checkpoints: <data root>/ckpt/simvp_<NAME>/{last,best}.pt   Log: outputs/results/train_log_simvp_<NAME>.csv
"""
import csv
import sys
import time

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
OPTIONS = {"aug", "cap", "freeze", "facl", "corr", "short"}
N_SHORT = 3


def opts(name):
    """'nea_aug_cap' -> ('nea', {'aug', 'cap'})."""
    base, *o = name.split("_")
    o = [t for t in o if not (t[0] == "s" and t[1:].isdigit())]  # sN is the seed, see seed_of
    assert base in ("sevir", "nea") and set(o) <= OPTIONS, f"unknown run name {name}"
    return base, set(o)


def seed_of(name):
    return next((int(t[1:]) for t in name.split("_") if t[0] == "s" and t[1:].isdigit()), 0)


def load(split, name="sevir"):
    """uint8 [n, 25, 96, 96] for one split; with corr, [n, 37, 96, 96]: 13 inputs, 12 extrapolated, 12 targets."""
    ds, o = opts(name)
    rows = [r for r in csv.DictReader(open(ROOT / f"proc/{ds}/index.csv")) if r["split"] == split]
    if ds == "nea":
        frames = np.load(ROOT / "proc/nea/frames.npy", mmap_mode="r")
        data = np.stack([frames[int(r["start"]):int(r["start"]) + SEQ] for r in rows])
    else:
        files = {f: np.load(ROOT / f"proc/sevir/{f}.npy", mmap_mode="r") for f in {r["file"] for r in rows}}
        data = np.stack([files[r["file"]][int(r["event"]), int(r["start"]):int(r["start"]) + SEQ] for r in rows])
    more = "aug" in o and split == "train"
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
    out = model(x)[:, :N_OUT]
    return torch.sigmoid(out) if "facl" in o else out


def facl(pred, y, use_fal):
    """Fourier amplitude loss (how much energy at each spatial scale) or Fourier correlation loss (where it is)."""
    fp, fy = (torch.fft.fft2(a.float(), norm="ortho") for a in (pred, y))
    if use_fal:
        return ((fp.abs() - fy.abs()) ** 2).mean()
    return 1 - (fp.conj() * fy).sum().real / ((fp.abs() ** 2).sum() * (fy.abs() ** 2).sum()).sqrt().clamp_min(1e-8)


def loss_fn(model, x, y, o=frozenset(), use_fal=None):
    """use_fal is None for plain or weighted MSE; True / False picks the FACL term for this step."""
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


def setup(o=frozenset()):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(THREADS)
    cfg = MODEL_CORR if "corr" in o else MODEL
    model = SimVP_Model(**cfg).to(DEV)
    if "corr" in o:  # a zero readout makes the untrained corrector exactly the optical-flow forecast
        torch.nn.init.zeros_(model.dec.readout.weight)
        torch.nn.init.zeros_(model.dec.readout.bias)
    print(f"SimVP {cfg}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {DEV}, {THREADS} threads")
    return model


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
    for name in ("nea", "nea_aug", "nea_aug_cap", "nea_freeze", "sevir_facl", "nea_corr", "nea_aug_cap_freeze", "nea_aug_facl", "nea_facl_short_s1"):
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
    assert not init or ("facl" in o) == ("facl" in opts(init)[1]), "a facl run can only start from a facl run"
    model, tr, va, aug, cfg = setup(o), load("train", name), load("val", name), "aug" in o, MODEL_CORR if "corr" in o else MODEL
    steps, lr = len(tr) // BATCH, LR_FINETUNE if init else LR
    start, best = 0, float("inf")
    CKPT.mkdir(parents=True, exist_ok=True)
    resume = (CKPT / "last.pt").exists()
    if init and not resume:
        model.load_state_dict(torch.load(ROOT / "ckpt" / f"simvp_{init}" / "best.pt", weights_only=False, map_location=DEV)["model"])
        print(f"starting from the best simvp_{init} checkpoint, learning rate {lr}")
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
    for epoch in range(start, epochs):
        t0, total = time.perf_counter(), 0.0
        rng = np.random.default_rng(SEED + epoch)  # depends only on the epoch, so resume is exact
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
            val, plain = (float(np.mean([loss_fn(model, x, y, w).item() for x, y in vb])) for w in (o, o - {"aug", "cap"}))
        best = min(best, val)
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                     epochs=epochs, best=best, model_cfg=cfg)
        torch.save(state, CKPT / "tmp.pt")
        (CKPT / "tmp.pt").replace(CKPT / "last.pt")
        # MSE rewards blur, which facl exists to remove, so a facl run keeps its last epoch instead of the lowest-MSE one
        if val == best or "facl" in o:
            torch.save(dict(model=model.state_dict(), model_cfg=cfg, epoch=epoch, val_mse=val), CKPT / "best.pt")
        row = [epoch, round(total / steps, 6), round(val, 6), round(sec, 3), round((time.perf_counter() - t0) / 60, 2), round(peak_mb()), round(plain, 6)]
        csv.writer(open(LOG, "a", newline="")).writerow(row)
        print(time.strftime("%H:%M:%S"), dict(zip(["epoch", "train", "val", "s/step", "min", "ram_mb"], row)), flush=True)


if __name__ == "__main__":
    {"check": check, "overfit": overfit, "bench": lambda: bench(*map(int, sys.argv[2:])),
     "train": lambda: train(int(sys.argv[2]), *sys.argv[3:5])}[sys.argv[1]]()
