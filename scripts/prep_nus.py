"""Convert the NUS zip to the common format and index rainy samples.

  python scripts/prep_nus.py            convert every day (resumable), then write the sample index

Per day: proc/nus/days/YYYY-MM-DD.npz with rain[288, 64, 112] float32 in mm/h (masked cells stored as 0).
Once:    proc/nus/grid.npz with mask[64, 112], lat[64], lon[112].
Index:   proc/nus/index.csv with one row per rainy 25-frame sample.

Conversions and assumptions:
- Source values are ASSUMED to be mm per 5 minutes (the files carry no units); x12 gives mm/h.
- 100 m -> 500 m by averaging 5 x 5 blocks over land pixels only. The 311 x 532 grid is padded with
  masked cells at the south and east edges to 320 x 560, giving 64 x 112.
- A 500 m cell is valid when at least half of its 25 fine pixels are land.
- Averaging lowers peak intensities, so thresholds here are not comparable to 100 m values.
"""
import csv
import datetime as dt
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

from common import ROOT, SEQ, THREADS

ZIP = ROOT / "raw" / "5min_SG.zip"
OUT = ROOT / "proc" / "nus"
F = 5  # block size
H, W = 64, 112
WET_MMH, WET_SHARE = 1.0, 0.05  # a sample is "rainy" if some frame has >= 5% of land cells at >= 1 mm/h
STRIDE = 12  # one sample start per hour, within a day


def coarsen(x):
    """[T, 311, 532] with NaN -> (mean over valid fine pixels [T, 64, 112], valid fraction [T, 64, 112])."""
    t, h, w = x.shape
    pad = np.full((t, H * F, W * F), np.nan, np.float32)
    pad[:, :h, :w] = x
    blocks = pad.reshape(t, H, F, W, F)
    ok = np.isfinite(blocks)
    n = ok.sum(axis=(2, 4))
    mean = np.where(ok, blocks, 0).sum(axis=(2, 4)) / np.maximum(n, 1)
    return mean.astype(np.float32), n / (F * F)


def convert(name):
    day = name[-13:-3]
    dest = OUT / "days" / f"{day}.npz"
    if dest.exists():
        return day, None
    with zipfile.ZipFile(ZIP) as z, h5py.File(io.BytesIO(z.read(name)), "r") as f:
        rain, frac = coarsen(f["rainfall"][:] * 12.0)
        assert f["rainfall"].shape == (288, 311, 532) and (frac == frac[0]).all(), f"{day}: unexpected grid or moving mask"
        lat, lon = f["lat"][:], f["lon"][:]
    mask = frac[0] >= 0.5
    rain[:, ~mask] = 0
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rain=rain)
    os.replace(tmp, dest)  # a finished file is always complete, so a reboot only loses the day in progress
    return day, (mask, lat, lon)


def index():
    mask = np.load(OUT / "grid.npz")["mask"]
    rows = []
    for p in sorted((OUT / "days").glob("*.npz")):
        wet = (np.load(p)["rain"][:, mask] >= WET_MMH).mean(axis=1)  # share of land cells wet, per frame
        for s in range(0, 288 - SEQ + 1, STRIDE):  # shortcut: samples never cross midnight, so storms spanning it are cut
            if wet[s:s + SEQ].max() >= WET_SHARE:
                year = int(p.stem[:4])
                split = "train" if year <= 2022 else "val" if year == 2023 else "test"
                rows.append([split, p.stem, s, round(float(wet[s:s + SEQ].max()), 4)])
    with open(OUT / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["split", "date", "start", "max_wet_share"], *rows])
    for sp in ("train", "val", "test"):
        sub = [r for r in rows if r[0] == sp]
        print(sp, len(sub), "samples from", len({r[1] for r in sub}), "days")


if __name__ == "__main__":
    x = np.full((1, 311, 532), np.nan, np.float32)
    x[0, :5, :5] = 2.0
    x[0, 0, 0] = np.nan
    m, fr = coarsen(x)
    assert m.shape == (1, H, W) and m[0, 0, 0] == 2.0 and fr[0, 0, 0] == 24 / 25 and fr[0, -1, -1] == 0

    (OUT / "days").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".nc"))
    grid = None
    with ProcessPoolExecutor(THREADS) as pool:
        for i, (day, info) in enumerate(pool.map(convert, names, chunksize=4)):
            if info:
                mask, lat, lon = info
                if grid is None:
                    grid = mask
                    pad = lambda a, n: np.pad(a, (0, n * F - a.size), mode="edge").reshape(n, F).mean(1)
                    np.savez(OUT / "grid.npz", mask=mask, lat=pad(lat, H), lon=pad(lon, W))
                assert (mask == grid).all(), f"{day}: land mask differs"
            if i % 100 == 0:
                print(dt.datetime.now().strftime("%H:%M:%S"), i, "/", len(names), day, flush=True)
    index()
