"""Convert the archived NEA 70 km radar PNGs to the common format and index rainy samples.

  python scripts/prep_nea.py

Reads the collector's archive (read-only) and writes proc/nea/frames.npy, uint8 [slots, 96, 96], one slot per
5 minutes from the first frame; proc/nea/meta.npz (valid[slots], first timestamp); proc/nea/index.csv.

Conversions and assumptions:
- Each pixel colour is one of the 33 colours in NEA's legend (saved by the collector with the API spec).
  Level = position in that legend, 1 (lightest) to 33 (heaviest), 0 = no echo. NEA gives no mm/h for the
  levels, only five class names, and the steps are ASSUMED to be in order of intensity as listed.
- Stored value = level x 255 / 33, so it sits on the same 0-255 scale the SimVP code uses for SEVIR.
  Class boundaries on that scale: Light from 8, Moderate from 131 (level 17), Heavy from 201 (level 26).
- 480 x 480 pixels (about 290 m) -> 96 x 96 cells (about 1.46 km) by averaging 5 x 5 blocks.
  Averaging lowers peaks, so "Heavy" cells are rarer here than heavy pixels in the pictures.
- Stationary false echoes: a pixel that shows an echo in more than half of all frames is treated as clutter
  and left out of the block averages.
- Split by time: before 1 Nov 2026 train, 1 to 15 Nov validation, from 16 Nov test. A sample is 25 gap-free
  frames where some frame has at least 5% of cells with an echo. Train starts every 30 minutes, the others hourly.
"""
import csv
import datetime as dt
import json
import re

import numpy as np
from PIL import Image

from common import ROOT, SEQ

SRC, OUT = ROOT / "nea" / "radar", ROOT / "proc" / "nea"
F, CLUTTER, WET_SHARE, SCALE = 5, 0.5, 0.05, 255 / 33
SPLITS = [("train", "2026-11-01", 6), ("val", "2026-11-16", 12), ("test", "9999", 12)]  # name, ends before, stride in frames


def legend():
    """{(r, g, b): level 1..33} in the order NEA lists the colours, lightest first."""
    text = json.dumps(json.load(open(SRC / "api_spec_with_colour_legend.json", encoding="utf-8"))).replace("\\n", "\n")
    colours = list(dict.fromkeys((int(r), int(g), int(b)) for r, g, b in re.findall(r"\| (\d+), (\d+), (\d+) \| `#", text)))
    assert len(colours) == 33, len(colours)
    return {c: i + 1 for i, c in enumerate(colours)}


def levels(path, lut):
    """One PNG -> (uint8 [480, 480] of legend levels, number of visible pixels whose colour is not in the legend)."""
    im = Image.open(path)
    rgba = np.asarray(im.convert("RGBA"))
    assert rgba.shape == (480, 480, 4), (path, rgba.shape)
    key = rgba[..., 0].astype(np.int32) << 16 | rgba[..., 1].astype(np.int32) << 8 | rgba[..., 2]
    table = {r << 16 | g << 8 | b: lv for (r, g, b), lv in lut.items()}
    out = np.zeros((480, 480), np.uint8)
    for k in np.unique(key[rgba[..., 3] > 0]):
        out[(key == k) & (rgba[..., 3] > 0)] = table.get(int(k), 255)
    unknown = int((out == 255).sum())
    out[out == 255] = 0
    return out, unknown


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lut = legend()
    files = sorted((SRC / "70km" / "png").rglob("*.png"))
    times = [dt.datetime.strptime(p.name[5:20], "%Y%m%dT%H%M%S") for p in files]
    slot = [int((t - times[0]).total_seconds() // 300) for t in times]
    n = slot[-1] + 1

    freq, unknown = np.zeros((480, 480)), 0
    for p in files:  # pass 1: how often each pixel shows an echo
        lv, u = levels(p, lut)
        freq += lv > 0
        unknown += u
    assert unknown == 0, f"{unknown} visible pixels are not legend colours; the level conversion would be wrong"
    keep = freq / len(files) <= CLUTTER
    print(f"{len(files)} frames, {times[0]} to {times[-1]}, {n - len(set(slot))} of {n} slots missing")
    print(f"clutter pixels (echo in > {CLUTTER:.0%} of frames): {int((~keep).sum())} of 230400; "
          f"echo frequency median {np.median(freq) / len(files):.3f}, 99th percentile {np.percentile(freq, 99) / len(files):.3f}")

    frames, valid = np.zeros((n, 96, 96), np.uint8), np.zeros(n, bool)
    cnt = np.maximum(keep.reshape(96, F, 96, F).sum(axis=(1, 3)), 1)
    for p, k in zip(files, slot):  # pass 2: block average over non-clutter pixels
        lv, _ = levels(p, lut)
        frames[k] = np.rint((lv * keep).reshape(96, F, 96, F).sum(axis=(1, 3)) / cnt * SCALE)
        valid[k] = True
    np.save(OUT / "frames.npy", frames)
    np.savez(OUT / "meta.npz", valid=valid, t0=str(times[0]), clutter=~keep)

    wet = (frames >= 8).mean(axis=(1, 2))  # share of cells with at least a level-1 echo
    rows, start = [], 0
    stamp = lambda k: str(times[0] + dt.timedelta(minutes=5 * k))
    for name, end, stride in SPLITS:
        stop = next((k for k in range(n) if stamp(k) >= end), n)
        for s in range(start, stop - SEQ + 1, stride):  # a window never crosses into the next split
            if valid[s:s + SEQ].all() and wet[s:s + SEQ].max() >= WET_SHARE:
                rows.append([name, s, stamp(s), round(float(wet[s:s + SEQ].max()), 4)])
        sub = [r for r in rows if r[0] == name]
        print(f"{name}: {len(sub)} samples, {sub[0][2]} to {sub[-1][2]}" if sub else f"{name}: 0 samples")
        start = stop
    with open(OUT / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["split", "start", "time", "max_wet_share"], *rows])
    test = np.stack([frames[r[1] + 13:r[1] + SEQ] for r in rows if r[0] == "test"])
    print("share of test target cells at or above 8 / 131 / 201:", [round(float((test >= t).mean()), 4) for t in (8, 131, 201)])
