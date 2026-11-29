"""Score the two no-training baselines on the test split of one dataset.

  python scripts/baselines.py nus|sevir [max_samples]

Baselines (pysteps): Eulerian persistence (last frame held), and Lagrangian persistence
(Lucas-Kanade motion from the last 4 input frames + semi-Lagrangian extrapolation).
Writes outputs/results/baselines_<dataset>.csv and outputs/fig_baselines_<dataset>.png.

Scoring rules:
- Only valid cells count (NUS: land; SEVIR: all). Masked cells are excluded, never scored as dry.
- Counts are pooled over all samples, then CSI = hits / (hits + misses + false alarms), etc.
- FSS uses pysteps, which treats masked cells as below threshold in BOTH forecast and observation.
- Extrapolation cannot know what flows in from outside the valid area (domain edge, or the masked
  sea for NUS). Those forecast cells are scored as dry (0), and their share is reported as
  `unknown_source_share`: it is the direct cost of not seeing upstream.
"""
import csv
import sys
import warnings

import numpy as np

from common import N_IN, N_OUT, REPO, ROOT, SEQ, THREADS

warnings.filterwarnings("ignore")
import cv2  # noqa: E402
from pysteps import motion, nowcasts, utils, verification  # noqa: E402

cv2.setNumThreads(THREADS)
CFG = {
    # thresholds in mm/h on the 500 m grid; FSS window sizes in cells (0.5 km each)
    "nus": dict(thr=[1.0, 10.0, 30.0], scales=[1, 4, 8, 16], km=0.5, unit="mm/h", db=True),
    # thresholds on the 0-255 VIL pixel scale (SEVIR's standard levels); cells are 4 km
    "sevir": dict(thr=[16.0, 74.0, 133.0], scales=[1, 2, 4, 8], km=4.0, unit="VIL px", db=False),
}


def samples(ds, split="test"):
    """Yield (frames[25, H, W] float32, mask[H, W] bool)."""
    rows = [r for r in csv.DictReader(open(ROOT / "proc" / ds / "index.csv")) if r["split"] == split]
    if ds == "nus":
        mask, last = np.load(ROOT / "proc/nus/grid.npz")["mask"], (None, None)
        for r in rows:
            if last[0] != r["date"]:
                last = (r["date"], np.load(ROOT / f"proc/nus/days/{r['date']}.npz")["rain"])
            s = int(r["start"])
            yield last[1][s:s + SEQ], mask
    else:
        files = {}
        for r in rows:
            a = files.setdefault(r["file"], np.load(ROOT / f"proc/sevir/{r['file']}.npy", mmap_mode="r"))
            s = int(r["start"])
            x = a[int(r["event"]), s:s + SEQ].astype(np.float32)
            yield x, np.ones(x.shape[1:], bool)


def lagrangian(x, mask, db):
    """x[13, H, W] -> (forecast[12, H, W] with unknown cells as 0, unknown[12, H, W] bool, ok flag)."""
    obs = np.where(mask, x[-4:], np.nan)  # masked cells are 'no observation', not 'no rain'
    field = utils.get_method("dB")(obs, threshold=0.1, zerovalue=-15.0)[0] if db else obs
    try:
        v = motion.get_method("LK")(field)
        ok = bool(np.isfinite(v).all())
    except Exception:
        ok = False
    if not ok:  # no trackable features: fall back to no motion, which equals persistence
        v = np.zeros((2, *mask.shape))
    # Advect the rain (masked cells as 0) and the validity mask separately, then divide. Advecting a field
    # with NaNs instead turns every cell next to the coast into NaN through interpolation, even with no motion.
    advect = lambda a: np.nan_to_num(nowcasts.get_method("extrapolation")(a, v, N_OUT), nan=0.0)
    num, den = advect(np.where(mask, x[-1], 0.0)), advect(mask.astype(float))
    known = den >= 0.5  # at least half of what arrives in this cell came from observed cells
    return np.where(known, num / np.maximum(den, 1e-6), 0.0), ~known & mask, ok


def counts(fc, ob, mask, thr):
    """[lead, 3] = hits, misses, false alarms over valid cells."""
    f, o = fc[:, mask] >= thr, ob[:, mask] >= thr
    return np.stack([(f & o).sum(1), (~f & o).sum(1), (f & ~o).sum(1)], 1)


def main(ds, limit=None):
    c = CFG[ds]
    methods = ["persistence", "lagrangian"]
    tab = {(m, t): np.zeros((N_OUT, 3)) for m in methods for t in c["thr"]}
    fss = {(m, t, s, L): verification.spatialscores.fss_init(t, s)
           for m in methods for t in c["thr"] for s in c["scales"] for L in range(N_OUT)}
    unknown, n, lk_failed, obs_cells, valid_cells = np.zeros(N_OUT), 0, 0, {t: 0 for t in c["thr"]}, 0
    for x, mask in samples(ds):
        if limit and n >= limit:
            break
        x_in, y = x[:N_IN], x[N_IN:]
        lag, unk, ok = lagrangian(x_in, mask, c["db"])
        fcs = {"persistence": np.repeat(x_in[-1:], N_OUT, 0), "lagrangian": lag}
        unknown += unk[:, mask].mean(1)
        lk_failed += not ok
        valid_cells += mask.sum() * N_OUT
        y_nan = np.where(mask, y, np.nan)
        for t in c["thr"]:
            obs_cells[t] += (y[:, mask] >= t).sum()
            for m in methods:
                tab[m, t] += counts(fcs[m], y, mask, t)
                f_nan = np.where(mask, fcs[m], np.nan)
                for s in c["scales"]:
                    for L in range(N_OUT):
                        verification.spatialscores.fss_accum(fss[m, t, s, L], f_nan[L], y_nan[L])
        n += 1
        if n % 200 == 0:
            print(n, "samples", flush=True)

    out = REPO / "outputs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (m, t), a in tab.items():
        h, mi, fa = a.T
        with np.errstate(invalid="ignore", divide="ignore"):
            for name, val in (("CSI", h / (h + mi + fa)), ("POD", h / (h + mi)), ("FAR", fa / (h + fa))):
                rows += [[ds, m, 5 * (L + 1), name, t, "", round(float(val[L]), 4)] for L in range(N_OUT)]
    for (m, t, s, L), acc in fss.items():
        rows.append([ds, m, 5 * (L + 1), "FSS", t, s, round(float(verification.spatialscores.fss_compute(acc)), 4)])
    rows += [[ds, "lagrangian", 5 * (L + 1), "unknown_source_share", "", "", round(float(unknown[L] / n), 4)] for L in range(N_OUT)]
    rows += [[ds, "observed", "", "base_rate", t, "", round(obs_cells[t] / valid_cells, 5)] for t in c["thr"]]
    rows += [[ds, "", "", "n_samples", "", "", n], [ds, "lagrangian", "", "lk_fallbacks", "", "", lk_failed]]
    with open(out / f"baselines_{ds}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["dataset", "method", "lead_min", "metric", "threshold", "fss_scale_cells", "value"], *rows])
    print(f"{ds}: {n} samples, LK fell back {lk_failed} time(s)")
    plot(ds, rows, n)


def plot(ds, rows, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = CFG[ds]
    get = lambda m, metric, t, s="": [r[6] for r in rows if r[1] == m and r[3] == metric and r[4] == t and r[5] == s]
    leads = [5 * (L + 1) for L in range(N_OUT)]
    mid = c["scales"][2]
    fig, axes = plt.subplots(2, len(c["thr"]), figsize=(4.6 * len(c["thr"]), 7), sharex=True, sharey="row")
    for j, t in enumerate(c["thr"]):
        for m, style in (("persistence", "o--"), ("lagrangian", "s-")):
            axes[0, j].plot(leads, get(m, "CSI", t), style, ms=4, label=m)
            axes[1, j].plot(leads, get(m, "FSS", t, mid), style, ms=4, label=m)
        axes[0, j].set_title(f">= {t:g} {c['unit']}")
        axes[1, j].set_xlabel("lead time (min)")
    axes[0, 0].set_ylabel("CSI (cell by cell)")
    axes[1, 0].set_ylabel(f"FSS, {mid * c['km']:g} km window")
    axes[0, 0].legend()
    for a in axes.flat:
        a.set_ylim(0, 1)
        a.grid(alpha=0.3)
    fig.suptitle(f"{ds.upper()} test split, {n} samples, {c['km']:g} km cells: baselines (higher is better)")
    fig.tight_layout()
    fig.savefig(REPO / "outputs" / f"fig_baselines_{ds}.png", dpi=130)


if __name__ == "__main__":
    # self-check: a perfect forecast scores CSI 1, and masked cells are ignored
    ob = np.zeros((1, 4, 4)); ob[0, 0, :2] = 5; fc = ob.copy(); fc[0, 3, 3] = 9
    mk = np.ones((4, 4), bool); mk[3, 3] = False
    assert counts(fc, ob, mk, 1.0).tolist() == [[2, 0, 0]] and counts(fc, ob, ~mk, 1.0).tolist() == [[0, 0, 1]]
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
