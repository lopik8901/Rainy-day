"""Airport-centred rain warnings for Changi controllers from the 0 to 15 minute radar nowcast. First version.

  python scripts/atco.py verify nea|nea2 [model]      score area warnings -> outputs/results/atco_<ds>.csv, atco_<ds>_extra.csv
  python scripts/atco.py view nea|nea2 INDEX [model]  one display -> outputs/fig_atco_<ds>_<INDEX>.png
  python scripts/atco.py examples                     three displays from nea2, picked by the rule below
  python scripts/atco.py live                         newest archived frames -> outputs/live/nowcast.png, nowcast.txt

model = a run name under ckpt/simvp_<name> (default nea_facl_short, trained on the first 15 minutes only).
Only the +5, +10 and +15 minute frames of any model are ever used here.
"The review" below is outputs/lit_atc_products.md (10 Dec 2026); its [opened] / [snippet] tags are repeated.

Definitions
- Areas: the table AREAS below. Primary: a 6 km circle on the aerodrome reference point, and boxes along the
  extended runway centreline (023 / 203 degrees true), 3 km either side: 20 to 35 km out (final approach for one
  runway direction, departure for the other: the two are the same ground) and 6 to 20 km out (short final).
  Secondary: eight compass sectors from 6 to 30 km. Boxes overlap sectors. Land and sea cells both count.
- Status of an area = the highest level that at least MIN_SHARE (10%) of its cells reach: Clear / Rain (any echo) /
  Moderate / Heavy. Moderate and Heavy are NEA radar COLOUR CLASSES (0-255 scale of prep_nea.py, from 131 and 201).
  Their dBZ or mm/h boundaries are not confirmed (the review could not find them), so they are not FAA
  "moderate"/"heavy" and no dBZ is claimed. 10% of the circle is 6 cells (about 12 km2), of a sector about 15.
- Time to impact of a level: "now" if the observed status is already there, else the first of +5/+10/+15 whose
  forecast status reaches it, else none. Time to clear, for an area now at Moderate or Heavy: the first of
  +5/+10/+15 forecast below Moderate, else "not within 15 min".
- Cut factors (table CUT): the default model under-forecasts Heavy at 10 and 15 minutes, so for THAT model a cell
  counts as at or above a level when the forecast reaches FACTOR x the level. The factors were chosen by
  scripts/short_range.py for best cell CSI on the VALIDATION period (1 to 15 Nov 2026) only; the values here are as
  reported from that run and were not re-derived by this file. No factor was given for any echo, so it stays 1.
  They were tuned on cells, not on area warnings, and for nea_facl_short only: any other model runs without them.
  `verify` scores the model with and without them ("raw") side by side.
- Issue times: every 15 minutes in the test period with 16 gap-free frames (13 in, 3 out), dry times included.
  nea: from the first test row of index.csv (16 Nov 2026) to the end; nea2: the whole second period.
  INDEX in `view` is the position in this list. The hourly samples of baselines.samples() are a subset
  (wet hours only) and are scored separately as set "samples" in the CSV.
- Scores, per area, level (Moderate, Heavy) and lead (5, 10, 15, and "any" = at some point within 15 minutes):
  hit = forecast and observed status both at or above the level at that lead. POD = hits / (hits + misses),
  FAR = false alarms / (hits + false alarms), CSI = hits / (hits + misses + false alarms).
  "all" counts every issue time. "onset" counts only issue times where the area is BELOW the level now, so a hit
  is a warning of rain that is not there yet. Persistence scores 0 on onsets by construction.
  "ALL AREAS" sums the counts of all areas; they overlap and see the same storms, so it is not that many times the evidence.
- Extra tables (atco_<ds>_extra.csv; the forms come from the review, section 4):
  status3x3: forecast against observed status in three groups (Clear or Rain / Moderate / Heavy) per lead, with the
    share exactly right and the share two groups out. Most issue times are dry, so the exact share is also given
    over the cases where forecast or observation is Moderate or Heavy.
  lead_gain: for each observed onset (area below the level now, at it within 15 minutes), minutes from issue to
    the observed onset if the forecast showed the level at any of the three leads, else 0. Watching current radar
    (persistence) gains 0 by definition.
  clear_time: for areas now at Moderate or Heavy, forecast against observed time to clear; error in minutes
    (forecast minus observed) where both clear within 15 minutes.
- `examples` rule (no hand-picking): in nea2, default model, onsets of Moderate within 15 minutes: the first hit,
  the first miss and the first false alarm in time order at the Airport circle; if it has none of a kind, the
  earliest one in any other area (table order breaks ties). The figure says which area it was picked for.
- `live` reads the collector's archive (read-only, no internet), converts the frames exactly as prep_nea.py does
  with its stored clutter mask, and marks the output STALE if the latest usable frame is over 15 minutes old.

Assumptions (what is wrong if they are off)
- Georeferencing: the 480 x 480 image fills the API's boundary box (upper-left 103.342685 E, 1.97854 N; lower-right
  104.602315 E, 0.719515 N; identical in the API spec and in all daily meta files) linearly in latitude and
  longitude. The API says the projection is azimuthal equidistant about 1.34911 N, 103.972583 E; over 70 km the two
  differ by metres. NOT checked against a landmark in the image. If the box is off by one cell (1.5 km), about a
  quarter of the airport circle's cells are the wrong ones and every area shifts with it.
- Aerodrome reference point and runway bearing are as the review read them from the Singapore AIP ([opened]);
  no file on disk confirms them. A few degrees of bearing error moves the far end of a 35 km box by 1 to 2 km.
- The 6 km circle is Changi's LIGHTNING radius (review, [opened] NEA release); this product forecasts rain, not
  lightning. The 20 to 35 km boxes are the review's first cut from Hong Kong practice, "to be agreed with ATCOs".
  Box half-width, the 6 to 20 km boxes, the sectors and MIN_SHARE are this file's own placeholders.
  A smaller share warns earlier and more often; all scores change with it.
- Few events: both test periods are short (16 and 9 days) and Heavy onsets at one area are a handful. Event
  counts are printed beside every score; scores on under 30 events are marked * and should not be compared.
- Not done from the review: only the boxes for the runway in use, holds (SAMKO, NYLON, HOSBA: no coordinates),
  damping of status flips between updates, an on-screen running hit rate, squall-line against airmass split.
"""
import csv
import datetime as dt
import sys

import numpy as np

from baselines import cv2, lagrangian, simvp_forecaster
from common import N_IN, REPO, ROOT

BBOX_W, BBOX_N, BBOX_E, BBOX_S = 103.342685, 1.97854, 104.602315, 0.719515  # image edges, EPSG:4326 (see docstring)
ARP = (1.35921, 103.98933)  # aerodrome reference point, lat, lon: review section 5, AIP AD 2 WSSS [opened]
RUNWAY_DEG = 23  # true bearing of runways 02L/02C: review section 5, AIP AD 2 WSSS [opened]
COMPASS = "N NE E SE S SW W NW".split()
AREAS = [  # label, kind, parameters in km (degrees for a box's bearing from the airport), set
    # review rec. 3a: Changi's lightning-risk radius [opened, NEA release]. A lightning radius, used here for rain.
    ("Airport (6 km circle)", "circle", 6, "primary"),
    # review rec. 3b, 3c: "about 20 to 35 km out", from Hong Kong practice [opened, HKO r797], to be agreed with ATCOs.
    # The departure box of one runway direction is the same ground as the final-approach box of the other.
    ("RWY 20 final / 02 dep, 20-35 km NNE", "box", (RUNWAY_DEG, 20, 35, 3), "primary"),  # bearing, from, to, half-width (half-width: ours)
    ("RWY 02 final / 20 dep, 20-35 km SSW", "box", (RUNWAY_DEG + 180, 20, 35, 3), "primary"),
    # not from the review: the centreline between the circle and those boxes
    ("RWY 20 short final, 6-20 km NNE", "box", (RUNWAY_DEG, 6, 20, 3), "primary"),
    ("RWY 02 short final, 6-20 km SSW", "box", (RUNWAY_DEG + 180, 6, 20, 3), "primary"),
    # not from the review: general surroundings, kept as a secondary set
    *[(f"Sector {d}, 6-30 km", "sector", (d, 6, 30), "secondary") for d in COMPASS],
]
MIN_SHARE = 0.10
THR = (8.0, 131.0, 201.0)
NAMES = ("Clear", "Rain", "Moderate", "Heavy")  # status 0..3
GROUPS = ("Clear or Rain", "Moderate", "Heavy")  # the three groups of the status3x3 table
LEVELS = (2, 3)  # the statuses that are warned of and scored
DEFAULT, THREADS = "nea_facl_short", 3
LEADS = 3  # forecast frames used: +5, +10, +15 minutes
METHODS = ("model", "optical flow", "persistence")
# CUT[lead 5/10/15, Rain/Moderate/Heavy]: validation-chosen cut factors for DEFAULT (see docstring)
CUT = np.array([[1.0, 1.0, 1.0], [1.0, 0.95, 0.95], [1.0, 0.95, 0.90]])
RAW = np.ones((LEADS, 3))
W = N_IN + LEADS
SGT = dt.timezone(dt.timedelta(hours=8))
OUT = REPO / "outputs"
# fill, text. Green / yellow / red as controllers expect, in shades that stay apart for colour-blind readers
# (Okabe-Ito bluish green, yellow, vermillion; lightness differs too), and every cell carries its word.
STYLE = (("#e3f4ec", "#1b4d3a"), ("#8fd3bd", "#0b3b2c"), ("#f0e442", "#3a3500"), ("#d55e00", "#ffffff"))
FC_COLOUR = "#5e3c99"  # everything that is a forecast is framed in this purple and says FORECAST


def geometry():
    """km east and km north of the airport for every cell centre, [96, 96] each (rows run north to south)."""
    lon = BBOX_W + (np.arange(96) + 0.5) * (BBOX_E - BBOX_W) / 96
    lat = BBOX_N - (np.arange(96) + 0.5) * (BBOX_N - BBOX_S) / 96
    return np.meshgrid((lon - ARP[1]) * 111.32 * np.cos(np.radians(ARP[0])), (lat - ARP[0]) * 110.57)


def area_cells(east, north):
    """AREAS -> bool [areas, H, W]."""
    dist, bearing, out = np.hypot(east, north), np.degrees(np.arctan2(east, north)) % 360, []
    for _, kind, p, _ in AREAS:
        if kind == "circle":
            out.append(dist <= p)
        elif kind == "sector":
            out.append((dist > p[1]) & (dist <= p[2]) & ((bearing - COMPASS.index(p[0]) * 45 + 22.5) % 360 < 45))
        else:
            b = np.radians(p[0])
            along, across = east * np.sin(b) + north * np.cos(b), east * np.cos(b) - north * np.sin(b)
            out.append((along > p[1]) & (along <= p[2]) & (np.abs(across) <= p[3]))
    return np.stack(out)


EAST, NORTH = geometry()
CELLS = area_cells(EAST, NORTH)


def classes(x, cut=None):
    """x[..., H, W] -> class 0..3 per cell. cut[3 leads, 3 levels] scales the levels per frame of a 3-frame forecast."""
    thr = (np.asarray(THR) * (1.0 if cut is None else cut))[..., None, None]  # [3] or [leads, 3] -> [..., 1, 1]
    return sum((x >= thr[..., k, :, :]).astype(int) for k in range(3))


def status(x, cells=CELLS, cut=None):
    """x[..., H, W] -> status 0..3 per area, [..., areas]: the highest class that at least MIN_SHARE of the area's cells reach."""
    cl = classes(x, cut)
    return np.stack([sum(((cl[..., c] >= k).mean(-1) >= MIN_SHARE).astype(int) for k in (1, 2, 3)) for c in cells], -1)


def first(b):
    """b[..., 3 leads, areas] bool -> minutes to the first True lead (5, 10 or 15), 0 if none."""
    return np.where(b.any(-2), 5 * (b.argmax(-2) + 1), 0)


def impact(now, seq, level):
    """Time to impact for one area: 'now', 5, 10, 15 or None. seq = statuses at +5, +10, +15."""
    return "now" if now >= level else int(first(np.asarray(seq)[:, None] >= level)[0]) or None


def clear(now, seq):
    """Time to clear for one area: None if it is not at Moderate or Heavy now, else 5, 10, 15 or '>15'."""
    return None if now < LEVELS[0] else int(first(np.asarray(seq)[:, None] < LEVELS[0])[0]) or ">15"


def counts(now, fc, obs, level):
    """Statuses [n, areas], [n, 3, areas], [n, 3, areas] -> bool [2 (all, onset), n, areas, 4 leads (5, 10, 15, any), 4 (hit, miss, false alarm, correct no)]."""
    f, o = (np.concatenate([a >= level, (a >= level).any(1, keepdims=True)], 1).swapaxes(1, 2) for a in (fc, obs))
    c = np.stack([f & o, ~f & o, f & ~o, ~f & ~o], -1)
    return np.stack([c, c & (now < level)[:, :, None, None]])


def cut_of(name):
    return CUT if name == DEFAULT else RAW


def forecaster(name):
    import torch
    model = simvp_forecaster(name)
    torch.set_num_threads(THREADS)  # after the call: simvp_forecaster sets its own count
    cv2.setNumThreads(THREADS)
    return model


def forecasts(x_in, model):
    """13 input frames -> {method: forecast frames for +5, +10, +15}."""
    flow = lagrangian(x_in, np.ones(x_in.shape[1:], bool), False)[0]
    return dict(zip(METHODS, (model(x_in)[:LEADS], flow[:LEADS], np.repeat(x_in[-1:], LEADS, 0))))


def windows(ds):
    """(frames, [(first slot, issue time, is a baselines.samples() test sample)]) for every 15-minute issue time."""
    meta = np.load(ROOT / "proc" / ds / "meta.npz")
    valid, t0 = meta["valid"], dt.datetime.fromisoformat(str(meta["t0"]))
    test = {int(r["start"]) for r in csv.DictReader(open(ROOT / "proc" / ds / "index.csv")) if r["split"] == "test"}
    first_slot = 0 if ds == "nea2" else min(test)  # nea: nothing before the test split; nea2 is all test
    wins = [(s, t0 + dt.timedelta(minutes=5 * (s + N_IN - 1)), s in test)
            for s in range(first_slot, len(valid) - W + 1, 3) if valid[s:s + W].all()]
    return np.load(ROOT / "proc" / ds / "frames.npy", mmap_mode="r"), wins


def statuses(ds, name):
    """Area statuses at every issue time -> now[n, areas], obs[n, 3, areas], fc[4, n, 3, areas], windows.
    fc rows: the model with its cut factors, the model without, optical flow, persistence."""
    frames, wins = windows(ds)
    model = forecaster(name)
    now, obs, fc = [], [], []
    for i, (s, _, _) in enumerate(wins):
        x = frames[s:s + W].astype(np.float32)
        now.append(status(x[N_IN - 1]))
        obs.append(status(x[N_IN:]))
        f = forecasts(x[:N_IN], model)
        fc.append([status(f["model"], cut=cut_of(name)), *(status(v) for v in f.values())])
        if i % 300 == 0:
            print(i, "of", len(wins), "issue times", flush=True)
    return np.array(now), np.array(obs), np.array(fc).swapaxes(0, 1), wins


def ratio(a, b):
    return round(float(a) / float(b), 3) if b else None


def verify(ds, name=DEFAULT):
    now, obs, fc, wins = statuses(ds, name)
    sample = np.array([w[2] for w in wins])
    n, A = (len(wins), int(sample.sum())), len(AREAS)
    labels, leads, kinds = [a[0] for a in AREAS] + ["ALL AREAS"], ("5", "10", "15", "any"), ("all", "onset")
    scored = [f"{name} + cuts" if name == DEFAULT else f"{name} (= raw)", f"{name} raw", *METHODS[1:]]
    mname = lambda m: scored[m]
    pool = lambda t: np.concatenate([t, t.sum(-1, keepdims=True)], -1)  # areas on the last axis; append their sum
    blank = lambda v: "" if v is None else v

    rows = [["dataset", "model", "set", "issue_times", "events", "area", "level", "lead_min", "method",
             "hits", "misses", "false_alarms", "correct_negatives", "POD", "FAR", "CSI"]]
    tab = {}
    for si, sel in enumerate((slice(None), sample)):
        for m, (li, lv) in ((m, e) for m in range(len(scored)) for e in enumerate(LEVELS)):
            c = pool(np.moveaxis(counts(now[sel], fc[m][sel], obs[sel], lv).sum(1), 1, -1))  # [2, 4 leads, 4, areas + 1]
            for k, L, a in np.ndindex(2, 4, A + 1):
                h, mi, fa, cn = (int(v) for v in c[k, L, :, a])
                tab[si, k, a, li, L, m] = (h, mi, fa, cn)
                rows.append([ds, name, ("all issue times", "samples")[si], n[si], kinds[k], labels[a], NAMES[lv], leads[L], mname(m),
                             h, mi, fa, cn, blank(ratio(h, h + mi)), blank(ratio(fa, h + fa)), blank(ratio(h, h + mi + fa))])
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    with open(OUT / "results" / f"atco_{ds}.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)

    # the review's extra tables, over all issue times
    extra, ex = [["dataset", "model", "table", "area", "level_or_lead", "method", "key", "value"]], {}

    def put(table, a, sub, m, **kv):
        ex[table, a, sub, m] = kv
        extra.extend([ds, name, table, labels[a], sub, mname(m), k, blank(v)] for k, v in kv.items())

    g = lambda s: np.clip(s - 1, 0, 2)
    t_clear, at = first(obs < LEVELS[0]), now >= LEVELS[0]
    for m in range(len(scored)):
        for L in range(LEADS):
            conf = pool(np.array([[((g(fc[m][:, L]) == i) & (g(obs[:, L]) == j)).sum(0) for j in range(3)] for i in range(3)]))
            for a in range(A + 1):
                c = conf[:, :, a]
                wet = c.sum() - c[0, 0]
                put("status3x3", a, 5 * (L + 1), m, n=int(c.sum()), exact_share=ratio(np.trace(c), c.sum()), two_out_share=ratio(c[0, 2] + c[2, 0], c.sum()),
                    n_moderate_or_heavy=int(wet), exact_share_of_those=ratio(c[1, 1] + c[2, 2], wet),
                    **{f"fc {GROUPS[i]} | obs {GROUPS[j]}": int(c[i, j]) for i in range(3) for j in range(3)})
        for lv in LEVELS:
            t_on = first(obs >= lv) * (now < lv)  # minutes to the observed onset, 0 where there is none
            warned = (fc[m] >= lv).any(1)
            ev, w, gain = (pool(v.sum(0)) for v in (t_on > 0, (t_on > 0) & warned, t_on * warned))
            for a in range(A + 1):
                put("lead_gain", a, NAMES[lv], m, onsets=int(ev[a]), warned=int(w[a]), mean_gain_min_all_onsets=ratio(gain[a], ev[a]),
                    mean_gain_min_when_warned=ratio(gain[a], w[a]))
        tf = first(fc[m] < LEVELS[0])
        both = at & (tf > 0) & (t_clear > 0)
        parts = [pool(v.sum(0)) for v in (at, both, at & (tf > 0) & (t_clear == 0), at & (tf == 0) & (t_clear > 0), (tf - t_clear) * both, np.abs(tf - t_clear) * both)]
        for a in range(A + 1):
            cases, b, fc_only, obs_only, err, aerr = (int(p[a]) for p in parts)
            put("clear_time", a, "", m, cases=cases, both_clear=b, forecast_clear_only=fc_only, observed_clear_only=obs_only,
                neither=cases - b - fc_only - obs_only, mean_error_min=ratio(err, b), mean_abs_error_min=ratio(aerr, b))
    with open(OUT / "results" / f"atco_{ds}_extra.csv", "w", newline="") as f:
        csv.writer(f).writerows(extra)

    star = lambda k: f"{k}{'*' if k < 30 else ''}"
    fmt = lambda v: " -- " if v is None else f"{v:.2f}"
    print(f"\n{ds}: {n[0]} issue times every 15 min, {wins[0][1]} to {wins[-1][1]} ({n[1]} of them are hourly test samples). Model {name}.\n"
          "Moderate / Heavy = NEA radar colour classes (dBZ and mm/h boundaries not confirmed). * = under 30 events: too few to compare methods.\n"
          f"'+ cuts' = with the validation-chosen cut factors {CUT[:, 1:].T.tolist()} (Moderate, Heavy by lead); 'raw' = without.\n"
          f"Every area and the samples-only set: outputs/results/atco_{ds}.csv and atco_{ds}_extra.csv")
    h, mi, fa, cn = tab[0, 0, 0, 1, 3, 0]
    print(f"\nHEADLINE EVENT, Heavy in the 6 km airport circle within 15 min: {star(h + mi)} events in {n[0]} issue times.")
    for m in range(len(scored)):
        h, mi, fa, cn = tab[0, 0, 0, 1, 3, m]
        ho, mo, fo, _ = tab[0, 1, 0, 1, 3, m]
        print(f"  {mname(m):<22} POD {fmt(ratio(h, h + mi))}  FAR {fmt(ratio(fa, h + fa))}  (hits {h}, misses {mi}, false alarms {fa}); in alert {100 * (h + fa) / n[0]:.1f}% of issue times; "
              f"new onsets only ({star(ho + mo)} events): POD {fmt(ratio(ho, ho + mo))}  FAR {fmt(ratio(fo, ho + fo))}  ({ho}, {mo}, {fo})")
    print("\nPOD / FAR / CSI (hits, misses, false alarms); events = hits + misses")
    for k, a in ((0, 0), (1, 0), (0, A), (1, A)):
        what = "every issue time" if k == 0 else "ONSETS only (area below the level at issue time)"
        print(f"\n{labels[a]}, {what}\n{'level':9}{'lead':>5}{'events':>8}  " + "".join(f"{mname(m):<31}" for m in range(len(scored))))
        for li, L in np.ndindex(len(LEVELS), 4):
            cells = [f"{fmt(ratio(h, h + mi))}/{fmt(ratio(fa, h + fa))}/{fmt(ratio(h, h + mi + fa))} ({h},{mi},{fa})" for h, mi, fa, _ in (tab[0, k, a, li, L, m] for m in range(len(scored)))]
            print(f"{NAMES[LEVELS[li]]:9}{leads[L]:>5}{star(sum(tab[0, k, a, li, L, 0][:2])):>8}  " + "".join(f"{c:<31}" for c in cells))
    for a in (0, A):
        print(f"\n{labels[a]}: forecast status against observed status in three groups ({' / '.join(GROUPS)})")
        for L, m in np.ndindex(LEADS, len(scored)):
            e = ex["status3x3", a, 5 * (L + 1), m]
            print(f"  +{5 * (L + 1):<2} {mname(m):<22} exactly right {fmt(e['exact_share'])}, two groups out {e['two_out_share']:.4f} (n {e['n']}); "
                  f"where forecast or observed is Moderate or Heavy: exactly right {fmt(e['exact_share_of_those'])} (n {star(e['n_moderate_or_heavy'])})")
        e = ex["status3x3", a, 15, 0]
        print(f"  {scored[0]} at +15, rows = forecast, columns = observed:", [[e[f"fc {i} | obs {j}"] for j in GROUPS] for i in GROUPS])
        print(f"{labels[a]}: lead time gained on onsets, minutes (persistence = watching current radar = 0 by definition)")
        for lv, m in np.ndindex(len(LEVELS), 3):
            e = ex["lead_gain", a, NAMES[LEVELS[lv]], m]
            print(f"  {NAMES[LEVELS[lv]]:<9}{mname(m):<22} warned {e['warned']} of {star(e['onsets'])} onsets; mean gain {fmt(e['mean_gain_min_all_onsets'])} min over all onsets, "
                  f"{fmt(e['mean_gain_min_when_warned'])} min when warned")
        print(f"{labels[a]}: time to clear, areas at Moderate or Heavy at issue time (persistence never forecasts clearing)")
        for m in range(3):
            e = ex["clear_time", a, "", m]
            print(f"  {mname(m):<22} {star(e['cases'])} cases: both clear within 15 min {star(e['both_clear'])} (mean error {fmt(e['mean_error_min'])} min, mean absolute {fmt(e['mean_abs_error_min'])} min); "
                  f"forecast clear but stayed {e['forecast_clear_only']}; cleared but not forecast {e['observed_clear_only']}; neither {e['neither']}")


def lines(now, fc, areas=range(len(AREAS))):
    """Plain sentences per area from observed statuses now[areas] and forecast statuses fc[3, areas]."""
    out = []
    for a in areas:
        parts = [f"{NAMES[now[a]]} now"]
        parts += [f"{NAMES[lv]} expected in {t} min" for lv in LEVELS if (t := impact(now[a], fc[:, a], lv)) not in ("now", None)]
        c = clear(now[a], fc[:, a])
        if c:
            parts.append("not forecast to clear within 15 min" if c == ">15" else f"forecast below Moderate in {c} min")
        elif len(parts) == 1:
            parts.append("no Moderate or Heavy expected within 15 min")
        out.append(f"{AREAS[a][0]}: " + "; ".join(parts))
    return out


def draw(path, title, sub, now_frame, fc, cut, obs=None, alert=False):
    """The display: the status board first, then maps of the last observed frame and the three forecast frames; with obs[3], the outcome too."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import FancyBboxPatch, Rectangle

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13})
    cmap = ListedColormap([s[0] for s in STYLE])
    n_maps = 1 if obs is None else 2
    height = 2.2 + 8.2 + 4.6 * n_maps
    fig = plt.figure(figsize=(22, height), facecolor="white")
    gs = fig.add_gridspec(n_maps + 2, 8, height_ratios=[1.3, 8.2, *[4.6] * n_maps], left=0.02, right=0.985, top=0.988, bottom=1.25 / height, hspace=0.14, wspace=0.5)

    head = fig.add_subplot(gs[0, :])
    head.axis("off")
    bg, fg = ("#000000", "#ffffff") if alert else ("#f2f2f2", "#222222")
    head.add_patch(FancyBboxPatch((0, 0.05), 1, 0.9, boxstyle="round,pad=0,rounding_size=0.02", fc=bg, ec=fg, transform=head.transAxes))
    head.text(0.012, 0.72, title, fontsize=23, weight="bold", color=fg, va="center")
    head.text(0.012, 0.29, sub, fontsize=12.5, color=fg, va="center")

    def board(ax, name, now, seq, band, colour):
        gap = lambda a: 0.9 * (AREAS[a][3] != "primary")  # room for the heading of the secondary set
        ax.set_xlim(0, 100); ax.set_ylim(len(AREAS) + 3.7, 0); ax.axis("off")
        ax.text(0, 0.35, name, fontsize=19, weight="bold", va="center")
        xs = [37 + 9 * j for j in range(7)]
        ax.text(xs[0] + 4.3, 1.15, "RADAR", fontsize=11, weight="bold", ha="center", va="center")
        ax.add_patch(Rectangle((xs[1] + 0.3, 0.85), 26.3, 0.6, fc=colour, ec="none"))
        ax.text(xs[2] + 4.3, 1.15, band, fontsize=11, weight="bold", ha="center", va="center", color="white")
        for x, c in zip(xs, ["Now", "+5 min", "+10 min", "+15 min", "Moderate\nin", "Heavy\nin", "Clear\nin"]):
            ax.text(x + 4.3, 1.95, c, fontsize=12.5, weight="bold", ha="center", va="center")
        ax.text(xs[5] + 4.3, 1.15, "time to impact / clear", fontsize=10.5, ha="center", va="center", color="#444444")
        for a, (label, _, _, group) in enumerate(AREAS):
            y = a + 2.5 + gap(a)
            if group != "primary" and AREAS[a - 1][3] == "primary":
                ax.text(0, y - 0.4, "Surroundings (secondary)", fontsize=11.5, style="italic", color="#444444", va="center")
            ax.text(0, y + 0.45, label, fontsize=13, weight="bold" if a == 0 else "normal", va="center")
            for x, s in zip(xs, [now[a], *seq[:, a]]):
                ax.add_patch(FancyBboxPatch((x + 0.3, y + 0.06), 8.1, 0.8, boxstyle="round,pad=0,rounding_size=0.15", fc=STYLE[s][0], ec="#777777", lw=0.6))
                ax.text(x + 4.3, y + 0.46, NAMES[s], fontsize=11, weight="bold", color=STYLE[s][1], ha="center", va="center")
            times = [impact(now[a], seq[:, a], lv) for lv in LEVELS] + [clear(now[a], seq[:, a])]
            for x, t in zip(xs[4:], times):
                ax.text(x + 4.3, y + 0.46, "–" if t is None else f"{t} min" if t != "now" else t, fontsize=13,
                        weight="bold" if t not in (None, "now") else "normal", ha="center", va="center")

    st_now = status(now_frame)
    board(fig.add_subplot(gs[1, :4]), "Status board", st_now, status(fc, cut=cut), "FORECAST", FC_COLOUR)
    if obs is not None:
        board(fig.add_subplot(gs[1, 4:]), "What actually happened", st_now, status(obs), "OBSERVED LATER", "#333333")
    else:
        key = fig.add_subplot(gs[1, 4:])
        key.axis("off")
        key.text(0.04, 0.93, "How to read this", fontsize=19, weight="bold", va="top")
        key.text(0.04, 0.84, "Only the 'Now' column and the 'RADAR now' map are observations.\nEverything framed in purple is a FORECAST from a small research model.\n\n"
                 "Moderate in / Heavy in: minutes until the area is forecast to reach\nthat class ('now' = already there, – = not within 15 min).\n"
                 "Clear in: for an area at Moderate or Heavy now, minutes until it is\nforecast below Moderate ('>15 min' = not within 15 min).\n\n"
                 "Rain only. No lightning, no echo tops, no wind shear.\nNot an operational product.", fontsize=15, va="top", linespacing=1.5)

    ce, cn = EAST[0, 1] - EAST[0, 0], NORTH[0, 0] - NORTH[1, 0]
    extent = [EAST.min() - ce / 2, EAST.max() + ce / 2, NORTH.min() - cn / 2, NORTH.max() + cn / 2]
    b = np.radians(RUNWAY_DEG)

    def chart(ax, frame, name, forecast):
        ax.imshow(frame, cmap=cmap, vmin=-0.5, vmax=3.5, extent=extent, origin="upper", interpolation="nearest")
        for (_, kind, p, _), cells in zip(AREAS, CELLS):  # outlines follow the cells that are actually counted
            ax.contour(EAST, NORTH, cells.astype(float), levels=[0.5], colors="black", linewidths=0.6 if kind == "sector" else 1.8)
            if kind == "sector":
                ax.text(EAST[cells].mean(), NORTH[cells].mean(), p[0], fontsize=11, ha="center", va="center", alpha=0.6)
        ax.plot([-2 * np.sin(b), 2 * np.sin(b)], [-2 * np.cos(b), 2 * np.cos(b)], color="black", lw=3)  # runway direction, not to scale
        ax.set_xlim(-38, 38); ax.set_ylim(-38, 38)
        ax.set_xticks([-30, -15, 0, 15, 30]); ax.set_yticks([-30, -15, 0, 15, 30])
        ax.tick_params(labelsize=10)
        colour = FC_COLOUR if forecast else "black"
        ax.set_title(name, fontsize=16, weight="bold", color=colour)
        for sp in ax.spines.values():
            sp.set(color=colour, linewidth=5 if forecast else 1.5, linestyle="--" if forecast else "-")
        if forecast:  # a forecast panel must not be mistaken for live radar (review section 6)
            ax.text(-36, 34.5, "FORECAST,\nNOT RADAR", fontsize=12, weight="bold", color="white", ha="left", va="top", bbox=dict(fc=FC_COLOUR, ec="none", pad=4))

    panels = [(classes(now_frame), "RADAR now (observed)", False)] + [(f, f"FORECAST +{5 * (i + 1)} min", True) for i, f in enumerate(classes(fc, cut))]
    for j, (frame, name, is_fc) in enumerate(panels):
        chart(fig.add_subplot(gs[2, 2 * j:2 * j + 2]), frame, name, is_fc)
    if obs is not None:
        note = fig.add_subplot(gs[3, :2])
        note.axis("off")
        note.text(0.5, 0.5, "What actually happened:\nobserved radar at the\nsame three times  →", fontsize=18, weight="bold", ha="center", va="center")
        for i, f in enumerate(classes(obs)):
            chart(fig.add_subplot(gs[3, 2 * i + 2:2 * i + 4]), f, f"RADAR +{5 * (i + 1)} min (observed later)", False)

    fig.text(0.02, 0.006, f"Status = highest class reached by at least {MIN_SHARE:.0%} of the area's cells (cells about 1.46 km). Rain = any echo. Moderate / Heavy = NEA Moderate / Heavy radar colour class; "
             "their dBZ and mm/h boundaries are not confirmed, so they are not FAA 'moderate' / 'heavy'.\n"
             f"Maps: km east and north of the airport reference point; thick bar = runway direction ({RUNWAY_DEG:03d} deg true). Map position from the API boundary box, not checked against a landmark. "
             "6 km circle = Changi's lightning radius, used here for rain;\nboxes and the 10% rule are placeholders to be agreed with controllers. No lightning, echo tops or wind shear. "
             "Tested skill: outputs/results/atco_*.csv."
             + ("" if (cut == 1).all() else " Forecast classes use validation-chosen cut factors (see atco.py)."), fontsize=11, color="#333333", va="bottom")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
    print("wrote", path)


def view(ds, i, name=DEFAULT, model=None, tag=None, why="Not picked for any outcome"):
    frames, wins = windows(ds)
    s, t, _ = wins[i]
    x = frames[s:s + W].astype(np.float32)
    fc = (model or forecaster(name))(x[:N_IN])[:LEADS]
    head = lines(status(x[N_IN - 1]), status(fc, cut=cut_of(name)), [0])[0]
    draw(OUT / f"fig_atco_{tag or f'{ds}_{i}'}.png", head, f"Issued {t:%H:%M, %d %b %Y} SGT from archived test data ({ds}, issue {i}), model {name}.\n{why}.",
         x[N_IN - 1], fc, cut_of(name), x[N_IN:])
    return head


def examples():
    now, obs, fc, wins = statuses("nea2", DEFAULT)
    c = counts(now, fc[0], obs, LEVELS[0])[1, :, :, 3]  # the model's Moderate onsets within 15 min: [n, areas, 4 outcomes]
    model = forecaster(DEFAULT)
    for j, kind in enumerate(("hit", "miss", "false alarm")):
        found = [(a != 0, i, a) for i, a in zip(*np.nonzero(c[:, :, j]))]
        if not found:
            print(f"no Moderate onset {kind} in nea2 in any area: no figure")
            continue
        _, i, a = min(found)
        why = (f"Picked by rule: first Moderate-onset {kind} within 15 min at '{AREAS[a][0]}' "
               f"({sum(not other for other, _, _ in found)} such at the airport circle, {len(found)} over all areas in nea2)")
        print(f"{kind}: issue {i}, {wins[i][1]}, area '{AREAS[a][0]}' |", view("nea2", int(i), DEFAULT, model, f"example_{kind.replace(' ', '_')}", why))


def live(name=DEFAULT):
    from prep_nea import F, SCALE, SRC, legend, levels  # the archive location and the exact conversion

    days = sorted((SRC / "70km" / "png").glob("*/*/*"))[-2:]
    files = {dt.datetime.strptime(p.name[5:-4], "%Y%m%dT%H%M%S%z"): p for d in days for p in d.glob("*.png")}
    step = dt.timedelta(minutes=5)
    last = next((t for t in sorted(files, reverse=True) if all(t - k * step in files for k in range(N_IN))), None)
    if last is None:
        raise SystemExit("no 13 consecutive 5-minute frames in the last two archived days: no nowcast written")
    now, newest = dt.datetime.now(SGT), max(files)
    age = (now - last).total_seconds() / 60
    stale = age > 15
    lut, keep = legend(), ~np.load(ROOT / "proc" / "nea" / "meta.npz")["clutter"]
    cnt, unknown, x = np.maximum(keep.reshape(96, F, 96, F).sum(axis=(1, 3)), 1), 0, []
    for k in range(N_IN - 1, -1, -1):
        lv, u = levels(files[last - k * step], lut)
        unknown += u
        x.append(np.rint((lv * keep).reshape(96, F, 96, F).sum(axis=(1, 3)) / cnt * SCALE))
    x = np.stack(x).astype(np.float32)
    fc = forecaster(name)(x)[:LEADS]
    st_now, st_fc = status(x[-1]), status(fc, cut=cut_of(name))

    flag = "STALE, NOT A CURRENT FORECAST" if stale else "NOWCAST"
    text = [f"{flag}. Latest radar frame used: {last:%H:%M on %d %b %Y} SGT, {age:.0f} min old when this was written ({now:%H:%M} SGT).",
            f"Model {name}. Forecast times: {', '.join(f'{last + (i + 1) * step:%H:%M}' for i in range(LEADS))}."]
    if newest != last:
        text.append(f"GAP: the newest archived frame is {newest:%H:%M on %d %b}, but the 13 frames up to it are not all there. "
                    f"Used the latest gap-free 13, ending {last:%H:%M on %d %b}.")
    if unknown:
        text.append(f"WARNING: {unknown} pixels had colours outside the NEA legend and were read as no echo.")
    if stale:
        text.append(f"The lines below describe {last:%H:%M on %d %b}, not the present. Do not use them as a current forecast.")
    text += lines(st_now, st_fc)
    text.append(f"Status = highest class on at least {MIN_SHARE:.0%} of an area's cells. Moderate / Heavy = NEA radar colour classes "
                "(dBZ and mm/h boundaries not confirmed). Rain only: no lightning. Tested skill: outputs/results/atco_*.csv.")
    (OUT / "live").mkdir(parents=True, exist_ok=True)
    (OUT / "live" / "nowcast.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    draw(OUT / "live" / "nowcast.png", ("STALE, NOT CURRENT: " if stale else "") + lines(st_now, st_fc, [0])[0],
         f"Radar frame {last:%H:%M, %d %b %Y} SGT, {age:.0f} min old at {now:%H:%M}. Model {name}." + (" Frames are missing after it." if newest != last else ""),
         x[-1], fc, cut_of(name), alert=stale)


if __name__ == "__main__":
    # self-check on a hand-made 4 x 5 area: 2 of 20 cells is exactly the 10% share
    one = np.ones((1, 4, 5), bool)
    f = np.zeros((4, 4, 5), np.float32)
    f[1, 0, 0] = 255  # one Heavy cell, 5%: still Clear
    f[2, 0, :2] = 140  # two Moderate cells
    f[3, 0, :2], f[3, 1, :] = 255, 20  # two Heavy cells and five more with an echo
    assert status(f, one)[:, 0].tolist() == [0, 0, 2, 3], status(f, one)
    assert status(np.full((4, 5), 8.0), one).tolist() == [1]
    f3 = np.full((3, 4, 5), 185.0)  # between 0.90 x 201 and 0.95 x 201: Heavy only at +15, and only with the cut factors
    assert status(f3, one, CUT)[:, 0].tolist() == [2, 2, 3] and status(f3, one)[:, 0].tolist() == [2, 2, 2]
    assert [impact(0, [1, 2, 3], lv) for lv in LEVELS] == [10, 15] and impact(2, [0, 0, 0], 2) == "now" and impact(1, [1, 1, 1], 2) is None
    assert clear(1, [0, 0, 0]) is None and clear(3, [3, 2, 1]) == 15 and clear(2, [2, 3, 2]) == ">15"
    # two areas, one issue time. Area 0 is Clear now, area 1 already Moderate (so it is no onset case)
    c = counts(np.array([[0, 2]]), np.array([[[0, 2], [2, 2], [0, 2]]]), np.array([[[0, 2], [0, 2], [2, 0]]]), 2)[:, 0]
    assert c[0, 0].argmax(-1).tolist() == [3, 2, 1, 0] and c[0, 1].argmax(-1).tolist() == [0, 0, 2, 0]  # area 0: no, false alarm, miss, hit within 15
    assert c[1, 0].tolist() == c[0, 0].tolist() and not c[1, 1].any()
    assert CELLS[0].sum() >= 40 and CELLS[0][np.unravel_index(np.hypot(EAST, NORTH).argmin(), EAST.shape)] and (CELLS.sum((1, 2)) >= 30).all()
    cmd, *args = sys.argv[1:]
    if cmd == "view":
        print(view(args[0], int(args[1]), *args[2:3]))
    else:
        {"verify": verify, "examples": examples, "live": live}[cmd](*args)
