"""Score the two no-training baselines on the test split of one dataset.

  python scripts/baselines.py nus|sevir|nea|nea2 [max_samples] [--simvp[=CKPT,CKPT...]] [--blend=CKPT] [--tag=NAME]

With --simvp the trained SimVP checkpoint (ckpt/simvp_<dataset>/best.pt) is scored on the same samples,
and outputs are named scores_<dataset> instead of baselines_<dataset>. --simvp=sevir,nea scores several
checkpoints; one trained on another dataset is labelled zero-shot (it never saw this dataset).
--blend=CKPT (one of the --simvp checkpoints) adds the method "blend": optical flow for the 5-minute frame,
that checkpoint for every later frame (optical flow is best at 5 minutes, the FACL model from 10).
--tag=NAME writes <NAME>_<dataset> files instead, so a partial comparison does not replace the main score file.
nea2 is the second NEA test period (prep_nea2.py): frames archived after everything any model was trained,
selected or first tested on.

Baselines (pysteps): Eulerian persistence (last frame held), and Lagrangian persistence
(Lucas-Kanade motion from the last 4 input frames + semi-Lagrangian extrapolation).
Writes outputs/results/baselines_<dataset>.csv, outputs/fig_baselines_<dataset>.png and
outputs/fig_examples_baselines_<dataset>.png (three samples at fixed positions in the test list, not hand-picked).

Scoring rules:
- Only valid cells count (NUS: land; SEVIR: all). Masked cells are excluded, never scored as dry.
- Counts are pooled over all samples, then CSI = hits / (hits + misses + false alarms), etc.
- FSS uses pysteps, which treats masked cells as below threshold in BOTH forecast and observation.
- Extrapolation cannot know what flows in from outside the valid area (domain edge, or the masked
  sea for NUS). Those forecast cells are scored as dry (0), and their share is reported as
  `unknown_source_share`: it is the direct cost of not seeing upstream.

Benchmark-style rows (lead_min = "all"), added so the tables have the form used in the literature:
- CSI_pool1: counts summed over every sample, lead time and cell, then one ratio per threshold. This is the
  SEVIR protocol of Earthformer (Gao et al. 2022, Table 6; "mode 0" of its SEVIRSkillScore). threshold = "mean"
  is the mean over the thresholds in `thr_all` (their CSI-M: for SEVIR the six levels 16, 74, 133, 160, 181, 219).
- CSI_pool4, CSI_pool16: the same after max-pooling forecast and observation over 4 x 4 and 16 x 16 cells
  (the CSI4-m / CSI16-m columns of the FACL paper, Yan et al. 2024, which does not say max or mean; max is
  assumed here). A pooled cell is valid if any of its cells is.
- lead_min = "0-15" holds the same three pooled scores over the first 3 lead times only (5, 10, 15 minutes).
The form matches the papers; the numbers are comparable only on the same grid and split. Published SEVIR
numbers are for 384 x 384 at 1 km and the full dataset, ours for 96 x 96 at 4 km and three files.
"""
import csv
import sys
import types
import warnings

import numpy as np

from common import N_IN, N_OUT, REPO, ROOT, SEQ, THREADS

warnings.filterwarnings("ignore")
import cv2  # noqa: E402
try:
    from pysteps import motion, nowcasts, utils, verification  # noqa: E402
except ImportError:  # Smart App Control blocks these two compiled extensions on the laptop; neither is ever called
    for _m in ("_vet", "_proesmans"):
        sys.modules[f"pysteps.motion.{_m}"] = types.SimpleNamespace(_warp=None, _cost_function=None, _compute_advection_field=None)
    from pysteps import motion, nowcasts, utils, verification  # noqa: E402

cv2.setNumThreads(THREADS)
CFG = {
    # thresholds in mm/h on the 500 m grid; FSS window sizes in cells (0.5 km each)
    "nus": dict(thr=[1.0, 10.0, 30.0], scales=[1, 4, 8, 16], km=0.5, unit="mm/h", db=True),
    # thresholds on the 0-255 VIL pixel scale (SEVIR's standard levels); cells are 4 km
    # thr_all: the six levels of the SEVIR benchmark, used only for the benchmark-style rows
    "sevir": dict(thr=[16.0, 74.0, 133.0], scales=[1, 2, 4, 8], km=4.0, unit="VIL px", db=False,
                  thr_all=[16.0, 74.0, 133.0, 160.0, 181.0, 219.0]),
    # NEA legend level x 255/33 (see prep_nea.py): any echo, Moderate class, Heavy class; cells are about 1.46 km
    "nea": dict(thr=[8.0, 131.0, 201.0], scales=[1, 2, 4, 8], km=1.46, unit="NEA level x 255/33", db=False),
}
CFG["nea2"] = CFG["nea"]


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
    elif ds in ("nea", "nea2"):
        frames = np.load(ROOT / "proc" / ds / "frames.npy", mmap_mode="r")
        for r in rows:
            yield frames[int(r["start"]):int(r["start"]) + SEQ].astype(np.float32), np.ones((96, 96), bool)
    else:
        files = {}
        for r in rows:
            a = files.setdefault(r["file"], np.load(ROOT / f"proc/sevir/{r['file']}.npy", mmap_mode="r"))
            s = int(r["start"])
            x = a[int(r["event"]), s:s + SEQ].astype(np.float32)
            yield x, np.ones(x.shape[1:], bool)


def flow(x, mask, db):
    """Lucas-Kanade motion from the last 4 frames of x -> (v[2, H, W] in cells per step: x east, y south; ok flag)."""
    obs = np.where(mask, x[-4:], np.nan)  # masked cells are 'no observation', not 'no rain'
    field = utils.get_method("dB")(obs, threshold=0.1, zerovalue=-15.0)[0] if db else obs
    try:
        v = motion.get_method("LK")(field)
        ok = bool(np.isfinite(v).all())
    except Exception:
        ok = False
    # no trackable features: fall back to no motion, which equals persistence
    return (v if ok else np.zeros((2, *mask.shape))), ok


def lagrangian(x, mask, db, v=None):
    """x[13, H, W] -> (forecast[12, H, W] with unknown cells as 0, unknown[12, H, W] bool, ok flag).
    Motion is Lucas-Kanade unless a motion field v is given."""
    v, ok = flow(x, mask, db) if v is None else (v, True)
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


POOLS = (1, 4, 16)  # cells per side for the benchmark-style pooled CSI; 1 = no pooling
HORIZONS = {"all": N_OUT, "0-15": 3}  # lead times pooled together: every one, or the first 15 minutes


def pooled(a, mask, k):
    """Max over k x k blocks: a[T, H, W], mask[H, W] -> (a[T, H/k, W/k], mask[H/k, W/k]). Masked cells never win."""
    h, w = mask.shape[0] // k * k, mask.shape[1] // k * k
    a = np.where(mask, a, -np.inf)[:, :h, :w].reshape(a.shape[0], h // k, k, w // k, k).max((2, 4))
    return a, mask[:h, :w].reshape(h // k, k, w // k, k).any((1, 3))


def simvp_forecaster(ds):
    import torch
    from simvp import SimVP_Model

    torch.set_num_threads(THREADS)
    from train import DEV, opts, predict  # the run name says how its output is formed (see train.py)

    base, o = opts(ds)
    ck = torch.load(ROOT / "ckpt" / f"simvp_{ds}" / "best.pt", weights_only=False, map_location=DEV)
    model = SimVP_Model(**ck["model_cfg"]).to(DEV)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"SimVP checkpoint from epoch {ck['epoch']}, validation MSE {ck['val_mse']:.5f}")

    def forecast(x_in):  # same 0-1 scaling as training (pixel / 255)
        if "corr" in o:  # the corrector also sees the optical-flow forecast
            x_in = np.concatenate([x_in, np.rint(np.clip(lagrangian(x_in, np.ones(x_in.shape[1:], bool), CFG[base]["db"])[0], 0, 255))])
        with torch.no_grad():
            out = predict(model, torch.from_numpy(x_in / 255.0)[None, :, None].float().to(DEV), o)[0, :, 0]
        return out.clamp(0, 1).cpu().numpy() * 255.0
    return forecast


def main(ds, limit=None, simvp=(), blend=None, tag=None):
    c = CFG[ds]
    # a deploy model was trained on the first NEA test period, so only the second one can judge it
    assert ds == "nea2" or not any("deploy" in name.split("_") for name in simvp), "score deploy models on nea2 only"
    home = ds.rstrip("2")  # nea2 is NEA data, so a model trained on nea is not zero-shot there
    label = lambda name: "simvp" if name == ds else f"simvp_{name}" if name.startswith(home) else f"simvp_{name}_zero_shot"
    models = {label(name): simvp_forecaster(name) for name in simvp}
    methods = ["persistence", "lagrangian", *models, *(["blend"] if blend else [])]
    total = sum(r["split"] == "test" for r in csv.DictReader(open(ROOT / "proc" / ds / "index.csv")))
    total = min(total, limit or total)
    examples = {total // 4: None, total // 2: None, 3 * total // 4: None}
    tab = {(m, t): np.zeros((N_OUT, 3)) for m in methods for t in c["thr"]}
    fss = {(m, t, s, L): verification.spatialscores.fss_init(t, s)
           for m in methods for t in c["thr"] for s in c["scales"] for L in range(N_OUT)}
    thr_all = c.get("thr_all", c["thr"])
    ptab = {(m, k, t, hz): np.zeros(3) for m in methods for k in POOLS for t in thr_all for hz in HORIZONS}
    unknown, n, lk_failed, obs_cells, valid_cells = np.zeros(N_OUT), 0, 0, {t: 0 for t in c["thr"]}, 0
    for x, mask in samples(ds):
        if limit and n >= limit:
            break
        x_in, y = x[:N_IN], x[N_IN:]
        lag, unk, ok = lagrangian(x_in, mask, c["db"])
        fcs = {"persistence": np.repeat(x_in[-1:], N_OUT, 0), "lagrangian": lag}
        for m, model in models.items():
            fcs[m] = model(x_in)
        if blend:
            fcs["blend"] = np.concatenate([lag[:1], fcs[label(blend)][1:]])
        if n in examples:
            examples[n] = (x_in[-1], y, fcs, mask)
        unknown += unk[:, mask].mean(1)
        lk_failed += not ok
        valid_cells += mask.sum() * N_OUT
        for k in POOLS:
            yk, mk = pooled(y, mask, k)
            for m in methods:
                fk = pooled(fcs[m], mask, k)[0]
                for t in thr_all:
                    cnt = counts(fk, yk, mk, t)
                    for hz, nl in HORIZONS.items():
                        ptab[m, k, t, hz] += cnt[:nl].sum(0)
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
    for m in methods:
        for k in POOLS:
            for hz in HORIZONS:
                csi = [ptab[m, k, t, hz][0] / max(ptab[m, k, t, hz].sum(), 1.0) for t in thr_all]  # 0 when the level never occurs
                rows += [[ds, m, hz, f"CSI_pool{k}", t, "", round(float(v), 4)] for t, v in zip(thr_all, csi)]
                rows.append([ds, m, hz, f"CSI_pool{k}", "mean", "", round(float(np.mean(csi)), 4)])
    rows += [[ds, "lagrangian", 5 * (L + 1), "unknown_source_share", "", "", round(float(unknown[L] / n), 4)] for L in range(N_OUT)]
    rows += [[ds, "observed", "", "base_rate", t, "", round(obs_cells[t] / valid_cells, 5)] for t in c["thr"]]
    rows += [[ds, "", "", "n_samples", "", "", n], [ds, "lagrangian", "", "lk_fallbacks", "", "", lk_failed]]
    tag = tag or ("scores" if simvp else "baselines")
    with open(out / f"{tag}_{ds}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["dataset", "method", "lead_min", "metric", "threshold", "fss_scale_cells", "value"], *rows])
    print(f"{ds}: {n} samples, LK fell back {lk_failed} time(s)")
    plot(ds, rows, n, methods, tag)
    plot_examples(ds, examples, methods, tag)


def plot_examples(ds, examples, methods, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c, leads = CFG[ds], (5, 11)  # +30 and +60 minutes
    cols = ["last input (t0)", "observed"] + methods
    fig, axes = plt.subplots(2 * len(examples), len(cols), figsize=(2.6 * len(cols), 2.6 * 2 * len(examples)), squeeze=False)
    vmax = c["thr"][-1] * 1.5
    for i, (idx, (last, y, fcs, mask)) in enumerate(sorted(examples.items())):
        for k, L in enumerate(leads):
            fields = [last, y[L]] + [fcs[m][L] for m in methods]
            for j, f in enumerate(fields):
                ax = axes[2 * i + k, j]
                ax.imshow(np.where(mask, f, np.nan), vmin=0, vmax=vmax, cmap="turbo")
                ax.set_xticks([]); ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(f"sample {idx}, +{5 * (L + 1)} min")
                if i == 0 and k == 0:
                    ax.set_title(cols[j])
    fig.suptitle(f"{ds.upper()} test examples ({c['unit']}, colour scale 0 to {vmax:g}); samples at fixed list positions")
    fig.tight_layout()
    fig.savefig(REPO / "outputs" / f"fig_examples_{tag}_{ds}.png", dpi=110)


def plot(ds, rows, n, methods, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = CFG[ds]
    styles = {"persistence": "o--", "lagrangian": "s-", "simvp": "^-"}
    styles.update({m: "d-." for m in methods if m not in styles})
    get = lambda m, metric, t, s="": [r[6] for r in rows if r[1] == m and r[3] == metric and r[4] == t and r[5] == s]
    leads = [5 * (L + 1) for L in range(N_OUT)]
    mid = c["scales"][2]
    fig, axes = plt.subplots(2, len(c["thr"]), figsize=(4.6 * len(c["thr"]), 7), sharex=True, sharey="row")
    for j, t in enumerate(c["thr"]):
        for m in methods:
            axes[0, j].plot(leads, get(m, "CSI", t), styles[m], ms=4, label=m)
            axes[1, j].plot(leads, get(m, "FSS", t, mid), styles[m], ms=4, label=m)
        axes[0, j].set_title(f">= {t:g} {c['unit']}")
        axes[1, j].set_xlabel("lead time (min)")
    axes[0, 0].set_ylabel("CSI (cell by cell)")
    axes[1, 0].set_ylabel(f"FSS, {mid * c['km']:g} km window")
    axes[0, 0].legend()
    for a in axes.flat:
        a.set_ylim(0, 1)
        a.grid(alpha=0.3)
    fig.suptitle(f"{ds.upper()} test split, {n} samples, {c['km']:g} km cells (higher is better)")
    fig.tight_layout()
    fig.savefig(REPO / "outputs" / f"fig_{tag}_{ds}.png", dpi=130)


if __name__ == "__main__":
    # self-check: a perfect forecast scores CSI 1, and masked cells are ignored
    ob = np.zeros((1, 4, 4)); ob[0, 0, :2] = 5; fc = ob.copy(); fc[0, 3, 3] = 9
    mk = np.ones((4, 4), bool); mk[3, 3] = False
    assert counts(fc, ob, mk, 1.0).tolist() == [[2, 0, 0]] and counts(fc, ob, ~mk, 1.0).tolist() == [[0, 0, 1]]
    # pooling: the masked 9 never wins, a block is valid if any cell is, and k = 1 changes nothing
    pf, pm = pooled(fc, mk, 2)
    assert pf.tolist() == [[[5, 0], [0, 0]]] and pm.all() and np.array_equal(pooled(ob, mk, 1)[0][:, mk], ob[:, mk])
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    blend, tag = (next((a.partition("=")[2] for a in sys.argv[1:] if a.startswith(f"--{k}=")), None) for k in ("blend", "tag"))
    flag = next((a for a in sys.argv[1:] if a.startswith("--simvp")), None)
    main(args[0], int(args[1]) if len(args) > 1 else None, simvp=() if flag is None else flag.partition("=")[2].split(",") if "=" in flag else [args[0]], blend=blend, tag=tag)
