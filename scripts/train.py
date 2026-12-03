"""Minimal SimVP training loop for the SEVIR snippet (CPU).

  python scripts/train.py overfit            prove the code learns: memorise 8 sequences
  python scripts/train.py bench [H W BATCH]  time a few training steps, no saving (other sizes use random frames)
  python scripts/train.py train EPOCHS [DATASET [INIT]]
                                             train; resumes from the last finished epoch if interrupted.
                                             DATASET is sevir (default), nea or nea_aug. INIT names a dataset whose best
                                             checkpoint is the starting point (fine-tuning, at a lower learning rate).

nea_aug is the NEA data with four additions meant to stretch a short record:
  1. extra training patches cut from the 240 km frames (prep_nea.py crops), most of them containing storms (4);
  2. each batch randomly rotated by a multiple of 90 degrees and mirrored;
  3. errors weighted by how intense the observed rain is (WEIGHTS below), so heavy rain is not averaged away.
Validation and test data are the plain 70 km sets, unchanged.

Inputs are 13 frames, targets the next 12, both scaled to 0-1 (VIL pixel / 255). SimVP returns as many
frames as it is given, so the first 12 outputs are used. Loss is mean squared error.
Checkpoints: <data root>/ckpt/simvp_<dataset>/{last,best}.pt   Log: outputs/results/train_log_simvp_<dataset>.csv
"""
import csv
import ctypes
import ctypes.wintypes
import sys
import time

import numpy as np
import torch

from common import N_IN, N_OUT, REPO, ROOT
from simvp import SimVP_Model

SEED = 0
THREADS = 6  # of 8 physical cores: leaves room for the desktop and the NEA collector
BATCH, LR = 16, 1e-3
# loss weight by observed intensity on the 0-255 scale: echo-free 1, any echo 2, Light-to-Moderate 5, Moderate 10, Heavy 30
# (the same ladder as the HKO-7 benchmark's balanced MSE; the class boundaries are NEA's, see prep_nea.py). Not tuned.
WEIGHTS = ((8, 1.0), (93, 3.0), (131, 5.0), (201, 20.0))
LR_FINETUNE = 3e-4  # not tuned: a third of the from-scratch rate so the pretrained weights are not washed out
# Smallest configuration that keeps SimVP's structure: 4 encoder/decoder layers (96 -> 24 latent grid),
# 4 translator blocks. OpenSTL's default is hid_S=16, hid_T=256, N_S=4, N_T=4.
MODEL = dict(in_shape=(N_IN, 1, 96, 96), hid_S=32, hid_T=128, N_S=4, N_T=4)


def load(split, ds="sevir"):
    """uint8 [n, 25, 96, 96] for one split of a dataset's index."""
    if ds == "nea_aug":
        base = load(split, "nea")
        return np.concatenate([base, np.load(ROOT / "proc/nea/crops240.npy")]) if split == "train" else base
    rows = [r for r in csv.DictReader(open(ROOT / f"proc/{ds}/index.csv")) if r["split"] == split]
    if ds == "nea":
        frames = np.load(ROOT / "proc/nea/frames.npy", mmap_mode="r")
        return np.stack([frames[int(r["start"]):int(r["start"]) + N_IN + N_OUT] for r in rows])
    files = {f: np.load(ROOT / f"proc/sevir/{f}.npy", mmap_mode="r") for f in {r["file"] for r in rows}}
    return np.stack([files[r["file"]][int(r["event"]), int(r["start"]):int(r["start"]) + N_IN + N_OUT] for r in rows])


def batch(data, idx):
    x = torch.from_numpy(data[idx].astype(np.float32) / 255.0).unsqueeze(2)  # [B, 25, 1, H, W]
    return x[:, :N_IN].contiguous(), x[:, N_IN:]  # the model reshapes with .view, which needs contiguous input


def loss_fn(model, x, y, weighted=False):
    err = (model(x)[:, :N_OUT] - y) ** 2
    if weighted:
        err = err * (1.0 + sum(w * (y >= t / 255.0) for t, w in WEIGHTS))
    return err.mean()


def peak_mb():
    class C(ctypes.Structure):
        _fields_ = [("cb", ctypes.wintypes.DWORD), ("faults", ctypes.wintypes.DWORD)] + \
                   [(n, ctypes.c_size_t) for n in ("peak_wss", "wss", "a", "b", "c", "d", "e", "f")]
    c = C()
    c.cb = ctypes.sizeof(c)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.wintypes.HANDLE(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.peak_wss / 1e6


def setup():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(THREADS)
    model = SimVP_Model(**MODEL)
    print(f"SimVP {MODEL}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {THREADS} threads")
    return model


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


def train(epochs, ds="sevir", init=None):
    CKPT, LOG = ROOT / "ckpt" / f"simvp_{ds}", REPO / "outputs" / "results" / f"train_log_simvp_{ds}.csv"
    model, tr, va, aug = setup(), load("train", ds), load("val", ds), ds.endswith("_aug")
    steps, lr = len(tr) // BATCH, LR_FINETUNE if init else LR
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    start, best = 0, float("inf")
    CKPT.mkdir(parents=True, exist_ok=True)
    if (CKPT / "last.pt").exists():
        ck = torch.load(CKPT / "last.pt", weights_only=False)
        assert ck["epochs"] == epochs and ck["model_cfg"] == MODEL, "checkpoint is from a different run; move it away first"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resuming at epoch {start}")
    else:
        if init:
            model.load_state_dict(torch.load(ROOT / "ckpt" / f"simvp_{init}" / "best.pt", weights_only=False)["model"])
            print(f"starting from the best simvp_{init} checkpoint, learning rate {lr}")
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
            loss = loss_fn(model, x, y, aug)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        sec = (time.perf_counter() - t0) / steps
        model.eval()
        with torch.no_grad():
            vb = [batch(va, np.arange(i, min(i + 32, len(va)))) for i in range(0, len(va), 32)]
            val, plain = (float(np.mean([loss_fn(model, x, y, w).item() for x, y in vb])) for w in (aug, False))
        best = min(best, val)
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch,
                     epochs=epochs, best=best, model_cfg=MODEL)
        torch.save(state, CKPT / "tmp.pt")
        (CKPT / "tmp.pt").replace(CKPT / "last.pt")
        if val == best:
            torch.save(dict(model=model.state_dict(), model_cfg=MODEL, epoch=epoch, val_mse=val), CKPT / "best.pt")
        row = [epoch, round(total / steps, 6), round(val, 6), round(sec, 3), round((time.perf_counter() - t0) / 60, 2), round(peak_mb()), round(plain, 6)]
        csv.writer(open(LOG, "a", newline="")).writerow(row)
        print(time.strftime("%H:%M:%S"), dict(zip(["epoch", "train", "val", "s/step", "min", "ram_mb"], row)), flush=True)


if __name__ == "__main__":
    {"overfit": overfit, "bench": lambda: bench(*map(int, sys.argv[2:])), "train": lambda: train(int(sys.argv[2]), *sys.argv[3:5])}[sys.argv[1]]()
