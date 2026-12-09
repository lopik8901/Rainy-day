"""How sure is the lead over optical flow at 5, 10 and 15 minutes, and does combining the trained models help?

  python scripts/short_range.py

Runs on both NEA test periods (nea: 16 Nov to 1 Dec 2026; nea2: 1 to 9 Dec, see prep_nea2.py) and on the two
together. Writes outputs/results/short_range.csv and short_range_reliability.csv, and prints a summary.

Methods: persistence, lagrangian (optical flow), the four full-length FACL runs (RUNS), the 15-minute model
(SHORT), and two combinations that need no training:
  ens4   the cell-by-cell mean of the four full-length runs' forecast fields
  ens5   the mean of those four and the 15-minute model
  vote   "at or above the level" where at least 3 of those 5 models say so
  short_tuned   the 15-minute model with its cut value moved: a cell counts as "at or above the level" when the
         forecast reaches FACTOR x the level, with FACTOR chosen per level and lead time to give the best CSI on
         the VALIDATION period (1 to 15 Nov), then applied unchanged to both test periods.
The `bias` column is forecast cells / observed cells at the level (1 = right amount, above 1 = over-forecast).

Uncertainty: CSI is recomputed 2,000 times on test DAYS drawn with replacement (whole days, because samples
within a day show the same storms and are not independent). For each method the table gives the CSI
difference to optical flow, the middle 95% of the resampled differences, and the share of resamples in which
the method is ahead. This measures sensitivity to which days were in the test set. It does not cover
retraining noise (see the spread between RUNS for that) or seasons not sampled: both periods are
late November to early December.

Reliability: the share of the 5 models at or above a level is read as a probability (0, 0.2, ... 1); the table
gives how often the level was then observed, pooled over 5 to 15 minutes. Five models give only six
probability steps, and four of them share one training recipe, so this is a rough check, not a calibrated product.
"""
import csv

import numpy as np

from baselines import CFG, lagrangian, samples, simvp_forecaster
from common import N_IN, REPO, ROOT

RUNS, SHORT = ["nea_facl", "nea_facl_s1", "nea_facl_s2", "nea_facl_s3"], "nea_facl_short"
THR, LEADS, B = CFG["nea"]["thr"], 3, 2000
NAMES = {8.0: "any echo", 131.0: "moderate", 201.0: "heavy"}
FACTORS = np.round(np.arange(0.5, 1.301, 0.05), 2)  # candidate cut values as a multiple of the level


def csi(c):
    """c[..., 3] = hits, misses, false alarms -> CSI (0 when the level never occurs or is forecast)."""
    return c[..., 0] / np.maximum(c.sum(-1), 1)


def hmf(p, o):
    return np.stack([(p & o).sum((1, 2)), (~p & o).sum((1, 2)), (p & ~o).sum((1, 2))], -1)


def tune(model):
    """Best cut factor per [lead, thr] for one model on the NEA validation split, and the validation CSI gain it gave."""
    c = np.zeros((len(FACTORS), LEADS, len(THR), 3))
    for x, _ in samples("nea", "val"):
        f, y = model(x[:N_IN])[:LEADS], x[N_IN:N_IN + LEADS]
        for i, a in enumerate(FACTORS):
            for j, t in enumerate(THR):
                c[i, :, j] += hmf(f >= a * t, y >= t)
    best = csi(c).argmax(0)
    gain = csi(c).max(0) - csi(c)[list(FACTORS).index(1.0)]
    return FACTORS[best], gain


def collect(ds, models, cuts):
    """-> ({method: counts[sample, lead, thr, 3]}, day per sample, reliability[thr, k of 5, (forecasts, observed)])."""
    days = [r["time"][:10] for r in csv.DictReader(open(ROOT / "proc" / ds / "index.csv")) if r["split"] == "test"]
    out, rel = {}, np.zeros((len(THR), 6, 2))
    for n, (x, mask) in enumerate(samples(ds)):
        x_in, y = x[:N_IN], x[N_IN:N_IN + LEADS]
        fc = {"persistence": np.repeat(x_in[-1:], LEADS, 0), "lagrangian": lagrangian(x_in, mask, False)[0][:LEADS]}
        fc.update({m: f(x_in)[:LEADS] for m, f in models.items()})
        fc["ens4"] = np.mean([fc[m] for m in RUNS], 0)
        fc["ens5"] = np.mean([fc[m] for m in RUNS + [SHORT]], 0)
        for j, t in enumerate(THR):
            k = np.sum([fc[m] >= t for m in RUNS + [SHORT]], 0)  # how many of the 5 models are at or above the level
            o = y >= t
            rel[j, :, 0] += np.bincount(k.ravel(), minlength=6)
            rel[j, :, 1] += np.bincount(k.ravel(), weights=o.ravel(), minlength=6)
            for m, f in [*fc.items(), ("vote", None)]:
                p = k >= 3 if m == "vote" else f >= t
                out.setdefault(m, np.zeros((len(days), LEADS, len(THR), 3)))[n, :, j] = hmf(p, o)
            p = fc[SHORT] >= (cuts[:, j] * t)[:, None, None]
            out.setdefault("short_tuned", np.zeros((len(days), LEADS, len(THR), 3)))[n, :, j] = hmf(p, o)
    return out, days, rel


def table(period, counts, days, rng):
    """Rows of the result table for one period: CSI per method, and its difference to optical flow with a day bootstrap."""
    uniq = sorted(set(days))
    by_day = {m: np.stack([c[[d == u for d in days]].sum(0) for u in uniq]) for m, c in counts.items()}  # [day, lead, thr, 3]
    by_day = {m: np.concatenate([c, c.sum(1, keepdims=True)], 1) for m, c in by_day.items()}  # last "lead" = 5 to 15 min pooled
    draws = rng.integers(len(uniq), size=(B, len(uniq)))
    boot = {m: csi(c[draws].sum(1)) for m, c in by_day.items()}  # [B, lead, thr]
    rows = []
    for m, c in by_day.items():
        full, d, tot = csi(c.sum(0)), boot[m] - boot["lagrangian"], c.sum(0)
        for L in range(LEADS + 1):
            for j, t in enumerate(THR):
                lo, hi = np.percentile(d[:, L, j], [2.5, 97.5])
                rows.append([period, m, "0-15" if L == LEADS else 5 * (L + 1), t, round(float(full[L, j]), 4),
                             round(float(full[L, j] - csi(by_day["lagrangian"].sum(0))[L, j]), 4), round(float(lo), 4),
                             round(float(hi), 4), round(float((d[:, L, j] > 0).mean()), 3),
                             round(float((tot[L, j, 0] + tot[L, j, 2]) / max(tot[L, j, 0] + tot[L, j, 1], 1)), 3), len(uniq), len(days)])
    return rows


if __name__ == "__main__":
    # self-check: CSI of 2 hits, 1 miss, 1 false alarm is 0.5; a method compared with itself never differs
    assert csi(np.array([2.0, 1.0, 1.0])) == 0.5 and csi(np.zeros(3)) == 0
    c0 = {"lagrangian": np.arange(2 * LEADS * len(THR) * 3, dtype=float).reshape(2, LEADS, len(THR), 3)}
    assert all(r[5] == r[6] == r[7] == 0 for r in table("check", c0, ["a", "b"], np.random.default_rng(0)))

    models = {m: simvp_forecaster(m) for m in RUNS + [SHORT]}
    cuts, gain = tune(models[SHORT])
    print("cut factors chosen on validation [lead 5/10/15 x any/moderate/heavy]:", cuts.tolist(), "validation CSI gain:", np.round(gain, 3).tolist())
    data = {ds: collect(ds, models, cuts) for ds in ("nea", "nea2")}
    both = ({m: np.concatenate([data["nea"][0][m], data["nea2"][0][m]]) for m in data["nea"][0]}, data["nea"][1] + data["nea2"][1])
    rows = []
    for period, (counts, days) in [("nea", data["nea"][:2]), ("nea2", data["nea2"][:2]), ("both", both)]:
        rows += table(period, counts, days, np.random.default_rng(0))
    out = REPO / "outputs" / "results"
    head = ["period", "method", "lead_min", "threshold", "csi", "diff_to_flow", "diff_lo95", "diff_hi95", "share_resamples_ahead", "bias", "n_days", "n_samples"]
    with open(out / "short_range.csv", "w", newline="") as f:
        csv.writer(f).writerows([head, *rows])
    with open(out / "short_range_reliability.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period", "threshold", "models_at_or_above_of_5", "cells_forecast", "share_observed"])
        for ds in ("nea", "nea2"):
            for j, t in enumerate(THR):
                w.writerows([ds, t, k, int(a), round(float(b / max(a, 1)), 4)] for k, (a, b) in enumerate(data[ds][2][j]))
    for period in ("nea", "nea2", "both"):
        print(f"\n{period}: CSI difference to optical flow [95% of day resamples] share of resamples ahead   (5 to 15 min pooled)")
        for m in ("persistence", *RUNS, SHORT, "short_tuned", "ens4", "ens5", "vote"):
            cells = [f"{NAMES[r[3]]} {r[5]:+.3f} [{r[6]:+.3f}, {r[7]:+.3f}] {r[8]:.2f}" for r in rows if r[:3] == [period, m, "0-15"]]
            print(f"  {m:16s}", "   ".join(cells))
