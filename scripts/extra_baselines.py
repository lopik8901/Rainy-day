"""Does the 15-minute model (nea_facl_short) also beat STRONGER extrapolation baselines at 5, 10 and 15 minutes?

  python scripts/extra_baselines.py

Scores every method on the test samples of both NEA periods (nea, nea2) with the counting rule of short_range.py
(hits, misses, false alarms per sample, lead time and level; CSI from pooled counts; bias = forecast cells /
observed cells). Writes outputs/results/extra_baselines.csv and prints a table. `diff_to_model` is the method's CSI
minus that of nea_facl_short; its 95% interval comes from 2,000 resamples of whole test days (as in short_range.py).
A NEGATIVE difference means the model is ahead.

Methods
  lagrangian      the existing baseline: Lucas-Kanade motion from the last 4 frames + semi-Lagrangian extrapolation.
  nea_facl_short  the trained 15-minute model.
  lkN, farnebackN, dartsN, constant2
                  the same extrapolation with another motion field: pysteps Lucas-Kanade, Farneback (OpenCV), DARTS
                  or one constant vector, estimated from the last N input frames. All at pysteps defaults. DARTS needs
                  more than 5 frames (N_t = 4), so only 8 and 13. VET and Proesmans are tried only if their compiled
                  extension loads; where Windows blocks it they get a "not run" row.
  flow_val_best   per level, the motion variant above (lagrangian included) with the best CSI pooled over 5 to 15
                  minutes on the VALIDATION split of nea. Nothing is chosen on test data.
  sprog_db, sprog_raw
                  pysteps S-PROG (AR(2) on a 6-level cascade, defaults incl. CDF matching; smooths small scales as
                  lead time grows), fed the last 3 frames.
  steps8_mean_*, steps8_half_*
                  pysteps STEPS, 8 members, seed 0, defaults (velocity perturbations with the default 'bps'
                  parameters, incremental mask, CDF matching), kmperpixel 1.46, timestep 5. `mean` is the cell-by-cell
                  mean of the members in the 0-255 scale; `half` is the 5th smallest member, so a cell is at or above
                  a level when at least 4 of 8 members are.
  linda_shitomasi, linda_domain
                  pysteps LINDA, deterministic (add_perturbations=False), ARI order 1, last 3 frames, with OpenCV
                  Shi-Tomasi features or with no localisation. The default 'blob' detector needs scikit-image, which
                  is not installed, so it gets a "not run" row.
S-PROG, STEPS and LINDA all use the motion field of `lagrangian` (LK, 4 frames).

Assumptions
- Our fields are NEA colour classes on a 0-255 scale (level x 255/33, interpolated to the grid), NOT mm/h or dBZ,
  and the class boundaries in physical units are unconfirmed. The pysteps models expect rain rate in dB (S-PROG,
  STEPS) or linear rain rate / reflectivity (LINDA). Two stand-in transforms are scored side by side, neither is
  physically justified, and none was chosen on test data:
    _db   the 0-255 value is treated as a linear rain rate: 10 log10(value), cells below 8 set to 10 log10(8) - 5,
          precip_thr = 10 log10(8); forecasts are transformed back and cells below 8 set to 0.
    _raw  the 0-255 value is used as it is (as if the class scale were already logarithmic), precip_thr = 8.
  LINDA gets the raw 0-255 values as its "linear scale" input.
- Rain / no rain is the "any echo" level, 8.
- Cells whose source lies outside the 96 x 96 grid are forecast as 0 (dry) for every method, as in baselines.py.
- If a motion method returns nothing usable the motion is zero (as baselines.flow does); if S-PROG, STEPS or LINDA
  raises, that sample gets the `lagrangian` forecast and the row's note counts those fallbacks.
- seconds_per_forecast is the mean wall time on this laptop with 3 threads, for all 12 extrapolated frames where
  the method goes through baselines.lagrangian. For S-PROG, STEPS and LINDA it excludes the shared motion estimate.
- The day bootstrap covers which days were in the test set only: not retraining noise, not other seasons.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "3")  # the laptop is shared with another job
import contextlib
import csv
import importlib
import io
import sys
import time
from collections import defaultdict

import numpy as np

from baselines import CFG, cv2, flow, lagrangian, motion, nowcasts, samples, simvp_forecaster
from common import N_IN, REPO, ROOT
from short_range import B, LEADS, NAMES, THR, csi, hmf

cv2.setNumThreads(3)
MODEL, RAIN, KM = "nea_facl_short", 8.0, CFG["nea"]["km"]
ZDB = 10 * np.log10(RAIN)
MASK = np.ones((96, 96), bool)
MOTION = {f"{m}{n}": (m, n) for m, ns in (("lk", (2, 8, 13)), ("farneback", (2, 4, 8, 13)), ("darts", (8, 13)),
                                             ("constant", (2,)), ("vet", (2,)), ("proesmans", (2,))) for n in ns}
NOT_RUN, FALLBACK, SEC = {}, defaultdict(int), defaultdict(lambda: [0.0, 0])


def blocked(ext):
    """The import error of a compiled pysteps extension, or None if it loads (baselines.py may hold a stand-in)."""
    saved = sys.modules.pop(ext, None)
    try:
        importlib.import_module(ext)
    except ImportError as e:
        return str(e)
    finally:
        if saved is not None:
            sys.modules[ext] = saved


def to_db(x):
    return np.where(x >= RAIN, 10 * np.log10(np.maximum(x, RAIN)), ZDB - 5.0)


def from_db(f):
    f = np.round(10 ** (np.nan_to_num(f, nan=-99.0) / 10), 3)  # rounding so that a cell at exactly 8 comes back as 8
    return np.where(f >= RAIN, f, 0.0)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):  # pysteps prints a page per call
        return f(*a, **k)


def motion_fc(name):
    method, n = MOTION[name]

    def fc(x, v4):
        try:
            v = quiet(motion.get_method(method), x[-n:])
            v = v if np.isfinite(v).all() else np.zeros((2, 96, 96))
        except Exception:
            v = np.zeros((2, 96, 96))
        return {name: lagrangian(x, MASK, False, v=v)[0]}
    return fc


def guarded(names, f):
    """Run a pysteps nowcast; on an error give the plain extrapolation for that sample and count it."""
    def fc(x, v4):
        try:
            return dict(zip(names, quiet(f, x, v4)))
        except Exception:
            for m in names:
                FALLBACK[m] += 1
            return dict.fromkeys(names, lagrangian(x, MASK, False, v=v4)[0])
    return fc


def nowcast_fcs():
    sprog, steps, linda = (nowcasts.get_method(m) for m in ("sprog", "steps", "linda"))
    ens = lambda a, v, thr: steps(a, v, LEADS, n_ens_members=8, precip_thr=thr, kmperpixel=KM, timestep=5, seed=0)
    both = lambda e: (e.mean(0), np.sort(e, 0)[4])  # 5th smallest of 8 >= t  <=>  at least 4 members >= t
    zero = lambda a: np.nan_to_num(a, nan=0.0)
    fcs = [guarded(["sprog_db"], lambda x, v: [from_db(sprog(to_db(x[-3:]), v, LEADS, precip_thr=ZDB))]),
           guarded(["sprog_raw"], lambda x, v: [zero(sprog(x[-3:], v, LEADS, precip_thr=RAIN))]),
           guarded(["steps8_mean_db", "steps8_half_db"], lambda x, v: both(from_db(ens(to_db(x[-3:]), v, ZDB)))),
           guarded(["steps8_mean_raw", "steps8_half_raw"], lambda x, v: both(zero(ens(x[-3:], v, RAIN)))),
           guarded(["linda_domain"], lambda x, v: [zero(linda(x[-3:], v, LEADS, feature_method="domain", add_perturbations=False))]),
           guarded(["linda_shitomasi"], lambda x, v: [zero(linda(x[-3:], v, LEADS, feature_method="shitomasi", add_perturbations=False))])]
    try:
        import skimage  # noqa: F401
        fcs.append(guarded(["linda_blob"], lambda x, v: [zero(linda(x[-3:], v, LEADS, add_perturbations=False))]))
    except ImportError as e:
        NOT_RUN["linda_blob"] = f"default feature detector needs scikit-image: {e}"
    return fcs


def collect(ds, split, fcs):
    """-> ({method: counts[sample, lead, thr, 3]}, day per sample)."""
    days = [r["time"][:10] for r in csv.DictReader(open(ROOT / "proc" / ds / "index.csv")) if r["split"] == split]
    out = {}
    for n, (x, mask) in enumerate(samples(ds, split)):
        x_in, y = x[:N_IN], x[N_IN:N_IN + LEADS]
        v4 = flow(x_in, mask, False)[0]
        for fc in fcs:
            t0 = time.perf_counter()
            res = fc(x_in, v4)
            dt = time.perf_counter() - t0
            for m, f in res.items():
                SEC[m][0] += dt
                SEC[m][1] += 1
                for j, t in enumerate(THR):
                    out.setdefault(m, np.zeros((len(days), LEADS, len(THR), 3)))[n, :, j] = hmf(f[:LEADS] >= t, y >= t)
        if n % 50 == 49:
            print(ds, split, n + 1, "samples", flush=True)
    return out, days


def table(period, counts, days, rng):
    """Result rows for one period: CSI and bias per method, and the CSI difference to the model with a day bootstrap."""
    uniq = sorted(set(days))
    by_day = {m: np.stack([c[[d == u for d in days]].sum(0) for u in uniq]) for m, c in counts.items()}  # [day, lead, thr, 3]
    by_day = {m: np.concatenate([c, c.sum(1, keepdims=True)], 1) for m, c in by_day.items()}  # last "lead" = 5 to 15 min pooled
    draws = rng.integers(len(uniq), size=(B, len(uniq)))
    ref = csi(by_day[MODEL][draws].sum(1))
    rows = []
    for m, c in by_day.items():
        tot, d = c.sum(0), csi(c[draws].sum(1)) - ref
        for L in range(LEADS + 1):
            for j, t in enumerate(THR):
                lo, hi = np.percentile(d[:, L, j], [2.5, 97.5])
                sec = round(SEC[m][0] / SEC[m][1], 3) if m in SEC else ""
                rows.append([period, m, "0-15" if L == LEADS else 5 * (L + 1), t, round(float(csi(tot)[L, j]), 4),
                             round(float((tot[L, j, 0] + tot[L, j, 2]) / max(tot[L, j, 0] + tot[L, j, 1], 1)), 3), len(days), sec,
                             round(float(csi(tot)[L, j] - csi(by_day[MODEL].sum(0))[L, j]), 4), round(float(lo), 4), round(float(hi), 4),
                             len(uniq), NOTES.get(m, "") + (f" {FALLBACK[m]} sample(s) fell back to lagrangian" if FALLBACK[m] else "")])
    return rows


NOTES = {}
if __name__ == "__main__":
    # self-check: the dB stand-in returns rainy cells unchanged and dry cells as 0; a method equals itself
    a = np.array([0.0, 3.0, 8.0, 131.0, 255.0])
    assert np.allclose(from_db(to_db(a)), [0, 0, 8, 131, 255]) and (from_db(to_db(a)) >= 8).tolist() == [False, False, True, True, True]
    c0 = {MODEL: np.arange(2 * LEADS * len(THR) * 3, dtype=float).reshape(2, LEADS, len(THR), 3)}
    assert all(r[8] == r[9] == r[10] == 0 for r in table("check", c0, ["a", "b"], np.random.default_rng(0)))

    for name in [m for m, (method, _) in MOTION.items() if method in ("vet", "proesmans")]:
        why = blocked(f"pysteps.motion._{MOTION[name][0]}")
        if why:
            NOT_RUN[name] = why
            del MOTION[name]
    flows = [lambda x, v4: {"lagrangian": lagrangian(x, MASK, False)[0]}, *(motion_fc(m) for m in MOTION)]
    val = collect("nea", "val", flows)[0]
    pick = [max(val, key=lambda m: csi(val[m][:, :, j].sum((0, 1)))) for j in range(len(THR))]
    NOTES["flow_val_best"] = "chosen on nea validation: " + ", ".join(f"{NAMES[t]} {m} (val CSI {csi(val[m][:, :, j].sum((0, 1))):.4f}, "
                                                                     f"lagrangian {csi(val['lagrangian'][:, :, j].sum((0, 1))):.4f})" for j, (t, m) in enumerate(zip(THR, pick)))
    print(NOTES["flow_val_best"])
    SEC.clear()  # timings are reported for the test runs only

    import torch
    model = simvp_forecaster(MODEL)
    torch.set_num_threads(3)
    fcs = [*flows, lambda x, v4: {MODEL: model(x)}, *nowcast_fcs()]
    data = {ds: collect(ds, "test", fcs) for ds in ("nea", "nea2")}
    for counts, _ in data.values():
        counts["flow_val_best"] = np.stack([counts[m][:, :, j] for j, m in enumerate(pick)], 2)
    data["both"] = ({m: np.concatenate([data["nea"][0][m], data["nea2"][0][m]]) for m in data["nea"][0]}, data["nea"][1] + data["nea2"][1])
    rows = [r for period, (counts, days) in data.items() for r in table(period, counts, days, np.random.default_rng(0))]

    # self-check: the two rows that short_range.py also scores come out the same
    old = {tuple(r[k] for k in ("period", "method", "lead_min", "threshold")): float(r["csi"])
           for r in csv.DictReader(open(REPO / "outputs" / "results" / "short_range.csv"))}
    for r in rows:
        if r[1] in ("lagrangian", MODEL):
            assert abs(old[r[0], r[1], str(r[2]), str(r[3])] - r[4]) < 1e-4, (r, "differs from short_range.csv")

    head = ["period", "method", "lead_min", "threshold", "csi", "bias", "n_samples", "seconds_per_forecast",
            "diff_to_model", "diff_lo95", "diff_hi95", "n_days", "note"]
    rows += [[p, m, "", "", "", "", 0, "", "", "", "", "", f"not run: {why}"] for p in data for m, why in NOT_RUN.items()]
    with open(REPO / "outputs" / "results" / "extra_baselines.csv", "w", newline="") as f:
        csv.writer(f).writerows([head, *rows])

    get = {(r[0], r[1], r[2], r[3]): r for r in rows}
    for period, (counts, days) in data.items():
        print(f"\n{period} ({len(days)} samples, {len(set(days))} days): CSI at 5 / 10 / 15 min | pooled 0-15: CSI, bias, "
              f"difference to {MODEL} [95% of day resamples]")
        for m in sorted(counts, key=lambda m: -get[period, m, "0-15", THR[1]][4]):
            cells = []
            for t in THR:
                p = get[period, m, "0-15", t]
                cells.append(f"{NAMES[t]} " + " ".join(f"{get[period, m, L, t][4]:.3f}" for L in (5, 10, 15))
                             + f" | {p[4]:.3f} b{p[5]:.2f} {p[8]:+.3f} [{p[9]:+.3f}, {p[10]:+.3f}]")
            print(f"  {m:17s}", "   ".join(cells), f"  {p[7]}s" if p[7] != "" else "")
    for m, why in NOT_RUN.items():
        print(f"not run: {m}: {why}")
    print("fallbacks to lagrangian:", dict(FALLBACK) or "none")
