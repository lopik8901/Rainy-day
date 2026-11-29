"""Convert downloaded SEVIR VIL files to the common format and index samples.

  python scripts/prep_sevir.py

Per source file: proc/sevir/<name>.npy, uint8 [events, 49, 96, 96].
Index: proc/sevir/index.csv, three samples per event (frames 0-24, 12-36, 24-48, as in Earthformer).

Conversions and assumptions:
- VIL stays on SEVIR's 0-255 pixel scale (see common.py for why it is not mm/h).
- 1 km -> 4 km by averaging 4 x 4 blocks of pixel values, rounded to the nearest integer (error <= 0.5).
  Averaging lowers peaks, so high VIL levels are rarer here than in the full-resolution benchmark.
- Events with missing data are dropped: catalog pct_missing > 0, or any pixel equal to 255.
- Split is by file, hence by time: 2017 files are train, 2019-07..12 is test. No event is in both.
"""
import csv
import os

import h5py
import numpy as np

from common import ROOT, SEQ

SRC, OUT = ROOT / "sevir", ROOT / "proc" / "sevir"
SPLIT = {"SEVIR_VIL_STORMEVENTS_2017_0101_0630": "train", "SEVIR_VIL_STORMEVENTS_2019_0701_1231": "test"}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cat = {r["id"]: r for r in csv.DictReader(open(SRC / "CATALOG.csv", encoding="utf-8", errors="replace"))
           if r["img_type"] == "vil"}
    rows = []
    for name, split in SPLIT.items():
        with h5py.File(SRC / f"{name}.h5", "r") as f:
            ids, vil = [i.decode() for i in f["id"][:]], f["vil"]
            assert vil.shape[1:] == (384, 384, 49) and vil.dtype == np.uint8, (vil.shape, vil.dtype)
            keep, dropped = [], 0
            for i, ev in enumerate(ids):
                x = vil[i]  # reading every event end to end also proves the file is intact
                if float(cat[ev]["pct_missing"] or 0) > 0 or (x == 255).any():
                    dropped += 1
                    continue
                x = np.moveaxis(x, 2, 0).reshape(49, 96, 4, 96, 4).mean(axis=(2, 4))
                keep.append(np.rint(x).astype(np.uint8))
                rows += [[split, name, len(keep) - 1, s, ev, cat[ev]["time_utc"], cat[ev]["event_type"]]
                         for s in range(0, 49 - SEQ + 1, 12)]
        np.save(OUT / "tmp.npy", np.stack(keep))
        os.replace(OUT / "tmp.npy", OUT / f"{name}.npy")
        times = [r[5] for r in rows if r[1] == name]
        print(f"{name}: {len(ids)} events, {dropped} dropped for missing data, {len(keep)} kept, "
              f"{3 * len(keep)} samples, {min(times)} to {max(times)} UTC, split={split}")
    with open(OUT / "index.csv", "w", newline="") as f:
        csv.writer(f).writerows([["split", "file", "event", "start", "id", "time_utc", "event_type"], *rows])
