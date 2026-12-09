"""Convert the archived NEA 70 km radar PNGs to the common format and index rainy samples.

  python scripts/prep_nea.py            the 70 km frames and the sample index (below)
  python scripts/prep_nea.py crops      extra training patches cut from the 240 km frames (see crops())
  python scripts/prep_nea.py crops all  every rainy patch instead of 3,000, to crops240_all.npy (about 6 GB; crops240.npy is untouched)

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
import sys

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
    if im.mode == "P":  # palette image: map the few palette entries instead of every pixel (about 10 times faster)
        pal, tr = im.getpalette(), im.info.get("transparency")
        table = np.full(256, 255, np.uint8)
        table[:len(pal) // 3] = [lut.get(tuple(pal[i:i + 3]), 255) for i in range(0, len(pal), 3)]
        table[[tr] if isinstance(tr, int) else [i for i, a in enumerate(tr or b"") if a == 0]] = 0
        out = table[np.asarray(im)]
        assert out.shape == (480, 480), (path, out.shape)
        unknown = int((out == 255).sum())
        out[out == 255] = 0
        return out, unknown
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


def crops(n_storm=2400, n_quiet=600, name="crops240"):
    """More training examples from the same months: 96 x 96 patches cut from the 240 km frames (1 km per pixel).

    Each 480 x 480 frame is split into a 5 x 5 grid of tiles, so storms anywhere within 240 km of Singapore
    become examples, not only those in the 70 km view. Windows are 25 gap-free frames starting every 30 minutes,
    training period only (before 1 Nov 2026). A tile is 'rainy' if some frame has echo on at least 5% of it and
    'storm' if some target frame has at least 0.5% of it at Moderate or more (level 17). Storm tiles are
    favoured: n_storm of them and n_quiet other rainy tiles are drawn at random (fixed seed).
    Writes proc/nea/<name>.npy, uint8 [n, 25, 96, 96] on the same level x 255/33 scale, and <name>.csv.
    """
    lut = legend()
    files = [p for p in sorted((SRC / "240km" / "png").rglob("*.png")) if p.name.split("_")[1][:8] < SPLITS[0][1].replace("-", "")]
    times = [dt.datetime.strptime(p.name.split("_")[1][:15], "%Y%m%dT%H%M%S") for p in files]
    slot = [int((t - times[0]).total_seconds() // 300) for t in times]
    freq, unknown = np.zeros((480, 480)), [0]

    def windows(count):
        buf = {}
        for p, k in zip(files, slot):
            lv, u = levels(p, lut)
            if count:
                freq[...] += lv > 0
                unknown[0] += u
            buf = {j: v for j, v in buf.items() if j > k - SEQ}
            buf[k] = lv
            s = k - SEQ + 1
            if s % 6 == 0 and len(buf) == SEQ:
                yield s, np.stack([buf[j] for j in range(s, k + 1)])

    tiles = lambda a: a.reshape(a.shape[0], 5, 96, 5, 96).mean(axis=(2, 4))
    meta = []
    for s, w in windows(True):
        rainy, storm = tiles(w > 0).max(0) >= WET_SHARE, tiles(w[13:] >= 17).max(0) >= 0.005
        meta += [(s, ty, tx, bool(storm[ty, tx])) for ty in range(5) for tx in range(5) if rainy[ty, tx]]
    assert unknown[0] == 0, f"{unknown[0]} visible pixels are not legend colours"
    keep = freq / len(files) <= CLUTTER
    n_st = sum(m[3] for m in meta)
    print(f"{len(files)} frames, {times[0]} to {times[-1]}; clutter pixels {int((~keep).sum())}; "
          f"rainy tiles {len(meta)}, of which storm tiles {n_st}")
    rng = np.random.default_rng(0)
    st, qu = [m for m in meta if m[3]], [m for m in meta if not m[3]]
    chosen = [st[i] for i in sorted(rng.choice(len(st), min(n_storm, len(st)), replace=False))] + \
             [qu[i] for i in sorted(rng.choice(len(qu), min(n_quiet, len(qu)), replace=False))]
    want = {}
    for m in chosen:
        want.setdefault(m[0], []).append(m)
    # written patch by patch straight to the file: every rainy patch together is about 6 GB, more than fits in memory
    out = np.lib.format.open_memmap(OUT / f"{name}.npy", "w+", np.uint8, (len(chosen), SEQ, 96, 96))
    rows, hits = [], np.zeros(3)
    for s, w in windows(False):
        for _, ty, tx, storm in want.get(s, []):
            a = out[len(rows)] = np.rint((w * keep)[:, ty * 96:(ty + 1) * 96, tx * 96:(tx + 1) * 96] * SCALE).astype(np.uint8)
            hits += [(a[13:] >= t).sum() for t in (8, 131, 201)]
            rows.append([str(times[0] + dt.timedelta(minutes=5 * s)), ty, tx, int(storm)])
    assert len(rows) == len(out)
    out.flush()
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["time", "tile_row", "tile_col", "storm"], *rows])
    print(f"saved {len(rows)} patches ({sum(r[3] for r in rows)} storm); share of target cells at or above 8 / 131 / 201:",
          [round(float(h / out[:, 13:].size), 4) for h in hits])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lut = legend()
    one = next((SRC / "70km" / "png").rglob("*.png"))  # self-check: the fast palette path and the pixel-by-pixel path agree
    im = Image.open(one).convert("RGBA")
    im.save(OUT / "selfcheck.png")
    assert (levels(one, lut)[0] == levels(OUT / "selfcheck.png", lut)[0]).all(), "palette and RGBA conversions disagree"
    (OUT / "selfcheck.png").unlink()
    if sys.argv[1:] == ["crops"]:
        crops()
        raise SystemExit
    if sys.argv[1:] == ["crops", "all"]:
        crops(10 ** 9, 10 ** 9, "crops240_all")  # more than exist, so every rainy patch is kept
        raise SystemExit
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
