"""A second NEA test period: every 70 km frame archived after the last one in proc/nea/frames.npy.

  python scripts/prep_nea2.py

No model has seen these frames (training, validation and the first test period all end earlier). Same conversion
as prep_nea.py, with the clutter mask saved by that run, so nothing here was chosen after looking at this period.
Writes proc/nea2/frames.npy, meta.npz and index.csv (every sample has split "test": hourly starts, 25 gap-free
frames, some frame with at least 5% of cells showing an echo). proc/nea is not touched.
"""
import csv
import datetime as dt

import numpy as np

from common import ROOT, SEQ
from prep_nea import F, SCALE, SRC, WET_SHARE, legend, levels

OLD, OUT = ROOT / "proc" / "nea", ROOT / "proc" / "nea2"

if __name__ == "__main__":
    meta = np.load(OLD / "meta.npz")
    keep = ~meta["clutter"]
    last = dt.datetime.fromisoformat(str(meta["t0"])) + dt.timedelta(minutes=5 * (len(meta["valid"]) - 1))
    stamp = lambda p: dt.datetime.strptime(p.name[5:20], "%Y%m%dT%H%M%S")
    files = [p for p in sorted((SRC / "70km" / "png").rglob("*.png")) if stamp(p) > last]
    times = [stamp(p) for p in files]
    assert files and times[0] - last <= dt.timedelta(hours=1), "no new frames, or a long gap after the first archive"
    slot = [int((t - times[0]).total_seconds() // 300) for t in times]
    n, lut = slot[-1] + 1, legend()
    frames, valid, unknown = np.zeros((n, 96, 96), np.uint8), np.zeros(n, bool), 0
    cnt = np.maximum(keep.reshape(96, F, 96, F).sum(axis=(1, 3)), 1)
    for p, k in zip(files, slot):
        lv, u = levels(p, lut)
        unknown += u
        frames[k] = np.rint((lv * keep).reshape(96, F, 96, F).sum(axis=(1, 3)) / cnt * SCALE)
        valid[k] = True
    assert unknown == 0, f"{unknown} visible pixels are not legend colours"
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "frames.npy", frames)
    np.savez(OUT / "meta.npz", valid=valid, t0=str(times[0]))
    wet = (frames >= 8).mean(axis=(1, 2))
    rows = [["test", s, str(times[0] + dt.timedelta(minutes=5 * s)), round(float(wet[s:s + SEQ].max()), 4)]
            for s in range(0, n - SEQ + 1, 12) if valid[s:s + SEQ].all() and wet[s:s + SEQ].max() >= WET_SHARE]
    with open(OUT / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["split", "start", "time", "max_wet_share"], *rows])
    y = np.stack([frames[r[1] + 13:r[1] + SEQ] for r in rows])
    print(f"{len(files)} frames, {times[0]} to {times[-1]}, {n - int(valid.sum())} of {n} slots missing; first archive ended {last}")
    print(f"{len(rows)} samples on {len({r[2][:10] for r in rows})} days, {rows[0][2]} to {rows[-1][2]}")
    print("share of target cells at or above 8 / 131 / 201:", [round(float((y >= t).mean()), 5) for t in (8, 131, 201)])
