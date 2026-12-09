"""Airport-centred rain warnings for Changi controllers from the 0 to 15 minute radar nowcast. First version.

  python scripts/atco.py cache val|nea|nea2 [model]       run the model and optical flow at every 5-minute issue time; stops after
                                                          8 minutes and resumes on the next call. Needed once before the four below
  python scripts/atco.py cache val|nea|nea2 --extra=S-PROG|LINDA [--minutes=N]
                                                          the same for a stronger training-free method (see below); S-PROG takes
                                                          minutes, LINDA about an hour per period. Resumable, saves every 2 minutes
  python scripts/atco.py verify val|nea|nea2 [model]      score area warnings -> outputs/results/atco_<ds>.csv, atco_<ds>_extra.csv
  python scripts/atco.py combined [model]                 onsets over val + nea + nea2 with intervals, and for MIN_SHARE 5 / 10 / 20%
                                                          -> outputs/results/atco_combined.csv, atco_sensitivity.csv
  python scripts/atco.py step5 [model]                    a board refreshed every 5 minutes: warning lead, false-alarm episodes,
                                                          status flips, with and without damping -> outputs/results/atco_step5.csv
  python scripts/atco.py examples                         three displays from nea2, picked by the rule below
  python scripts/atco.py view val|nea|nea2 INDEX [model]  one display -> outputs/fig_atco_<ds>_<INDEX>.png
  python scripts/atco.py live [model]                     newest archived frames -> outputs/live/nowcast.png, nowcast.txt
  Options for view and live: --runway=02|20 (show only that direction's approach and departure boxes),
  --members=RUN,RUN,... (add "n/m agree": how many of those models reach the status shown; agreement, not a probability),
  --damp (a forecast status drops only when two issue times in a row agree; off by default).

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
- Issue times: every 15 minutes in the period with 16 gap-free frames (13 in, 3 out), dry times included.
  nea: from the first test row of index.csv (16 Nov 2026) to the end; nea2: the whole second period;
  val: from the first val row (1 Nov) to just before the first test row. No model trained on val frames, and
  nea_facl_short kept its last epoch rather than the best on validation, so its raw forecast is fair there.
  The cut factors were chosen on val, so val is scored WITHOUT them only.
  INDEX in `view` is the position in this list. The hourly samples of baselines.samples() are a subset
  (wet hours only) and are scored separately as set "samples" in the CSV.
- Comparison methods: persistence, optical flow (baselines.lagrangian), and two pysteps methods called exactly as
  scripts/extra_baselines.py calls its `sprog_raw` and `linda_shitomasi`: S-PROG and deterministic LINDA on the raw
  0-255 values (which are colour classes, not rain rates: a stand-in, as that file explains), rain / no rain at 8,
  the last 3 frames, optical flow's motion field, pysteps defaults. If pysteps raises, that issue time gets the
  optical-flow forecast and is counted as a fall-back. S-PROG is run at every 5-minute issue time. LINDA is run at
  the 15-minute issue times only, so it is in `verify` and `combined` but not in `step5`. A method appears in a
  table only when its cache covers every issue time of that table.
- `combined` adds a Wilson 95% interval to POD. It treats events as independent; onsets in overlapping areas and
  in the same storm are not, so the intervals of the pooled rows are too narrow.
- `step5` walks issue times every 5 minutes. Onset = an area goes from below a level to at or above it between two
  frames (only onsets with all three earlier issue times present are counted). Warning = the area is below the
  level at issue time and the forecast reaches it at +5, +10 or +15. Lead = minutes from the FIRST warning in the
  15 minutes before the onset, 0 if there was none. False-alarm episode = a run of consecutive warning issue times
  none of which is followed by the level within 15 minutes. Damping takes, per board cell, the higher of this
  issue's and the previous issue's forecast status.
- outputs/results/atco_cache_<ds>_<model>.npz holds, per 5-minute issue time and area, how many cells reach each
  class in the observation and in each forecast. Every score is derived from it, so no score needs a second
  model pass. It is rebuilt if the areas or the cut factors change.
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
- --runway shows the boxes whose label names that runway; which runway is in use is not known to this script.
- Not done from the review: holds (SAMKO, NYLON, HOSBA: no coordinates), an on-screen running hit rate,
  squall-line against airmass split.
"""
import contextlib
import csv
import datetime as dt
import io
import os
import sys
import time

import numpy as np

from baselines import cv2, flow, lagrangian, nowcasts, simvp_forecaster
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


def cell_counts(x, cells=CELLS, cut=None):
    """x[..., H, W] -> how many of each area's cells are at or above each class, [..., areas, 3]."""
    cl = classes(x, cut)
    return np.stack([np.stack([(cl[..., c] >= k).sum(-1) for k in (1, 2, 3)], -1) for c in cells], -2)


def to_status(cnt, n_cells, share=MIN_SHARE):
    """Counts [..., areas, 3] -> status 0..3 per area: the highest class that at least `share` of the area's cells reach."""
    return (cnt / n_cells[:, None] >= share).sum(-1)


def status(x, cells=CELLS, cut=None):
    """x[..., H, W] -> status 0..3 per area, [..., areas]."""
    return to_status(cell_counts(x, cells, cut), cells.sum((1, 2)))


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


def forecaster(name, threads=THREADS):
    import torch
    model = simvp_forecaster(name)
    torch.set_num_threads(threads)  # after the call: simvp_forecaster sets its own count
    cv2.setNumThreads(threads)
    return model


def forecasts(x_in, model):
    """13 input frames -> {method: forecast frames for +5, +10, +15}."""
    flow = lagrangian(x_in, np.ones(x_in.shape[1:], bool), False)[0]
    return dict(zip(METHODS, (model(x_in)[:LEADS], flow[:LEADS], np.repeat(x_in[-1:], LEADS, 0))))


def period(ds):
    """Verification set -> (folder under proc, first slot, slot the windows must end before or None)."""
    if ds == "nea2":
        return "nea2", 0, None  # all of it is test
    rows = list(csv.DictReader(open(ROOT / "proc" / "nea" / "index.csv")))
    start = {split: min(int(r["start"]) for r in rows if r["split"] == split) for split in ("val", "test")}
    return ("nea", start["val"], start["test"]) if ds == "val" else ("nea", start["test"], None)


def windows(ds, step=3):
    """(frames, [(first slot, issue time, is an hourly index.csv sample)]) for issue times every 5 x step minutes."""
    src, a, b = period(ds)
    meta = np.load(ROOT / "proc" / src / "meta.npz")
    valid, t0 = meta["valid"], dt.datetime.fromisoformat(str(meta["t0"]))
    hourly = {int(r["start"]) for r in csv.DictReader(open(ROOT / "proc" / src / "index.csv")) if r["split"] == ("val" if ds == "val" else "test")}
    wins = [(s, t0 + dt.timedelta(minutes=5 * (s + N_IN - 1)), s in hourly)
            for s in range(a, (b or len(valid)) - W + 1, step) if valid[s:s + W].all()]
    return np.load(ROOT / "proc" / src / "frames.npy", mmap_mode="r"), wins


def cached(ds, name, budget=0):
    """Cell counts per area for every 5-minute issue time, kept in outputs/results/atco_cache_<ds>_<model>.npz so that
    the 15-minute scores, the 5-minute scores and other MIN_SHARE values all come from one model pass.
    obs[n, 4 (now, +5, +10, +15), areas, 3 classes], fc[n, 3 (model with cuts, model raw, optical flow), 3 leads, areas, 3].
    With a budget in seconds it computes missing issue times (the 15-minute ones first) until the budget runs out."""
    path = OUT / "results" / f"atco_cache_{ds}_{name}.npz"
    frames, wins = windows(ds, 1)
    starts, A = np.array([w[0] for w in wins]), len(AREAS)
    z = dict(np.load(path)) if path.exists() else {}
    if not (z and np.array_equal(z["starts"], starts) and np.array_equal(z["cells"], CELLS) and np.array_equal(z["cut"], cut_of(name))):
        z = dict(starts=starts, cells=CELLS, cut=cut_of(name), done=np.zeros(len(wins), bool),
                 obs=np.zeros((len(wins), 4, A, 3), np.uint16), fc=np.zeros((len(wins), 3, LEADS, A, 3), np.uint16))
    todo = sorted(np.flatnonzero(~z["done"]), key=lambda i: ((starts[i] - period(ds)[1]) % 3 != 0, i))
    if todo and budget:
        model, stop = forecaster(name, 1), time.time() + budget  # one thread, so three sets can be cached side by side
        for i in todo:
            if time.time() > stop:
                break
            x = frames[starts[i]:starts[i] + W].astype(np.float32)
            f = forecasts(x[:N_IN], model)
            z["obs"][i] = cell_counts(x[N_IN - 1:])
            z["fc"][i] = [cell_counts(f["model"], cut=cut_of(name)), cell_counts(f["model"]), cell_counts(f["optical flow"])]
            z["done"][i] = True
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **z)
        print(f"{ds}: {int(z['done'].sum())} of {len(wins)} five-minute issue times cached", flush=True)
    return z, wins


# Stronger training-free methods, called exactly as scripts/extra_baselines.py calls `sprog_raw` and `linda_shitomasi`:
# raw 0-255 values, rain / no rain at 8, the last 3 frames, the motion field of baselines.flow, pysteps defaults.
# name: (issue times it is run at, in 5-minute steps; pysteps call). LINDA takes seconds per forecast, so 15-minute issue times only.
EXTRA = {"S-PROG": (1, lambda x, v: nowcasts.get_method("sprog")(x[-3:], v, LEADS, precip_thr=THR[0])),
         "LINDA": (3, lambda x, v: nowcasts.get_method("linda")(x[-3:], v, LEADS, feature_method="shitomasi", add_perturbations=False))}


def cached_extra(ds, method, budget=0):
    """Cell counts of one EXTRA method, in its own file outputs/results/atco_cache_<ds>_<method>.npz (the model's cache is
    not touched): fc[n, 3 leads, areas, 3 classes] on the 5-minute issue list, filled where done[n]. failed[n] marks issue
    times where pysteps raised and the optical-flow forecast was stored instead. Saves every two minutes, so it can be stopped."""
    path = OUT / "results" / f"atco_cache_{ds}_{method.lower().replace('-', '')}.npz"
    frames, wins = windows(ds, 1)
    starts, (step, call) = np.array([w[0] for w in wins]), EXTRA[method]
    z = dict(np.load(path)) if path.exists() else {}
    if not (z and np.array_equal(z["starts"], starts) and np.array_equal(z["cells"], CELLS)):
        z = dict(starts=starts, cells=CELLS, done=np.zeros(len(wins), bool), failed=np.zeros(len(wins), bool),
                 fc=np.zeros((len(wins), LEADS, len(AREAS), 3), np.uint16))
    wanted = (starts - period(ds)[1]) % step == 0
    todo = np.flatnonzero(wanted & ~z["done"])
    if len(todo) and budget:
        cv2.setNumThreads(1)
        mask, stop, saved = np.ones(CELLS.shape[1:], bool), time.time() + budget, time.time()

        def save():
            np.savez_compressed(path.with_suffix(".tmp.npz"), **z)
            os.replace(path.with_suffix(".tmp.npz"), path)  # a reader never sees a half-written file
            print(f"{ds} {method}: {int(z['done'].sum())} of {int(wanted.sum())} issue times cached, {int(z['failed'].sum())} fell back to optical flow", flush=True)

        for i in todo:
            if time.time() > stop:
                break
            x = frames[starts[i]:starts[i] + N_IN].astype(np.float32)
            v = flow(x, mask, False)[0]
            try:
                with contextlib.redirect_stdout(io.StringIO()):  # pysteps prints a page per call
                    f = np.nan_to_num(call(x, v), nan=0.0)  # cells with no source inside the grid are dry, as in baselines.py
            except Exception:
                f, z["failed"][i] = lagrangian(x, mask, False, v=v)[0][:LEADS], True
            z["fc"][i], z["done"][i] = cell_counts(f), True
            if time.time() - saved > 120:
                save()
                saved = time.time()
        save()
    return z, wanted


def statuses(ds, name, step=3, share=MIN_SHARE):
    """Area statuses at every issue time -> now[n, areas], obs[n, 3, areas], fc[methods, n, 3, areas], windows.
    fc rows, named by method_names(): the model with its cut factors, the model without, optical flow, each EXTRA method
    that covers every one of these issue times, persistence."""
    z, wins = cached(ds, name)
    use = np.flatnonzero((z["starts"] - period(ds)[1]) % step == 0)
    if not z["done"][use].all():
        raise SystemExit(f"{ds}: {int(z['done'][use].sum())} of {len(use)} issue times are cached. Run `python scripts/atco.py cache {ds}` until it is complete.")
    n_cells = CELLS.sum((1, 2))
    obs, fc = to_status(z["obs"][use], n_cells, share), to_status(z["fc"][use], n_cells, share)
    extra = [to_status(e["fc"][use], n_cells, share) for e in (cached_extra(ds, m)[0] for m in EXTRA) if e["done"][use].all()]
    return obs[:, 0], obs[:, 1:], np.stack([*fc.swapaxes(0, 1), *extra, np.repeat(obs[:, :1], LEADS, 1)]), [wins[i] for i in use]


def method_names(ds, name, step=3):
    """Labels of the fc rows that statuses() returns."""
    wanted = (cached(ds, name)[0]["starts"] - period(ds)[1]) % step == 0
    return [f"{name} + cuts" if name == DEFAULT else f"{name} (= raw)", f"{name} raw", "optical flow",
            *[m for m in EXTRA if cached_extra(ds, m)[0]["done"][wanted].all()], "persistence"]


def ratio(a, b):
    return round(float(a) / float(b), 3) if b else None


def verify(ds, name=DEFAULT):
    now, obs, fc, wins = statuses(ds, name)
    sample = np.array([w[2] for w in wins])
    n, A = (len(wins), int(sample.sum())), len(AREAS)
    labels, leads, kinds = [a[0] for a in AREAS] + ["ALL AREAS"], ("5", "10", "15", "any"), ("all", "onset")
    scored = method_names(ds, name)
    mname = lambda m: scored[m]
    ms = list(range(len(scored)))[ds == "val":]  # val: the cut factors were chosen on it, so only the raw model is fair there
    pool = lambda t: np.concatenate([t, t.sum(-1, keepdims=True)], -1)  # areas on the last axis; append their sum
    blank = lambda v: "" if v is None else v

    rows = [["dataset", "model", "set", "issue_times", "events", "area", "level", "lead_min", "method",
             "hits", "misses", "false_alarms", "correct_negatives", "POD", "FAR", "CSI"]]
    tab = {}
    for si, sel in enumerate((slice(None), sample)):
        for m, (li, lv) in ((m, e) for m in ms for e in enumerate(LEVELS)):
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
    for m in ms:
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
    print(f"\n{ds}: {n[0]} issue times every 15 min, {wins[0][1]} to {wins[-1][1]} ({n[1]} of them are hourly index samples). Model {name}.\n"
          "Moderate / Heavy = NEA radar colour classes (dBZ and mm/h boundaries not confirmed). * = under 30 events: too few to compare methods.\n"
          f"'+ cuts' = with the validation-chosen cut factors {CUT[:, 1:].T.tolist()} (Moderate, Heavy by lead); 'raw' = without.\n"
          f"Every area and the samples-only set: outputs/results/atco_{ds}.csv and atco_{ds}_extra.csv"
          + ("\nval: the cut factors were chosen on this period, so the model is scored here WITHOUT them only. The model itself kept its last epoch "
             "and was not selected on validation." if ds == "val" else ""))
    h, mi, fa, cn = tab[0, 0, 0, 1, 3, ms[0]]
    print(f"\nHEADLINE EVENT, Heavy in the 6 km airport circle within 15 min: {star(h + mi)} events in {n[0]} issue times.")
    for m in ms:
        h, mi, fa, cn = tab[0, 0, 0, 1, 3, m]
        ho, mo, fo, _ = tab[0, 1, 0, 1, 3, m]
        print(f"  {mname(m):<22} POD {fmt(ratio(h, h + mi))}  FAR {fmt(ratio(fa, h + fa))}  (hits {h}, misses {mi}, false alarms {fa}); in alert {100 * (h + fa) / n[0]:.1f}% of issue times; "
              f"new onsets only ({star(ho + mo)} events): POD {fmt(ratio(ho, ho + mo))}  FAR {fmt(ratio(fo, ho + fo))}  ({ho}, {mo}, {fo})")
    print("\nPOD / FAR / CSI (hits, misses, false alarms); events = hits + misses")
    for k, a in ((0, 0), (1, 0), (0, A), (1, A)):
        what = "every issue time" if k == 0 else "ONSETS only (area below the level at issue time)"
        print(f"\n{labels[a]}, {what}\n{'level':9}{'lead':>5}{'events':>8}  " + "".join(f"{mname(m):<31}" for m in ms))
        for li, L in np.ndindex(len(LEVELS), 4):
            cells = [f"{fmt(ratio(h, h + mi))}/{fmt(ratio(fa, h + fa))}/{fmt(ratio(h, h + mi + fa))} ({h},{mi},{fa})" for h, mi, fa, _ in (tab[0, k, a, li, L, m] for m in ms)]
            print(f"{NAMES[LEVELS[li]]:9}{leads[L]:>5}{star(sum(tab[0, k, a, li, L, ms[0]][:2])):>8}  " + "".join(f"{c:<31}" for c in cells))
    for a in (0, A):
        print(f"\n{labels[a]}: forecast status against observed status in three groups ({' / '.join(GROUPS)})")
        for L, m in ((L, m) for L in range(LEADS) for m in ms):
            e = ex["status3x3", a, 5 * (L + 1), m]
            print(f"  +{5 * (L + 1):<2} {mname(m):<22} exactly right {fmt(e['exact_share'])}, two groups out {e['two_out_share']:.4f} (n {e['n']}); "
                  f"where forecast or observed is Moderate or Heavy: exactly right {fmt(e['exact_share_of_those'])} (n {star(e['n_moderate_or_heavy'])})")
        e = ex["status3x3", a, 15, ms[0]]
        print(f"  {scored[ms[0]]} at +15, rows = forecast, columns = observed:", [[e[f"fc {i} | obs {j}"] for j in GROUPS] for i in GROUPS])
        print(f"{labels[a]}: lead time gained on onsets, minutes (persistence = watching current radar = 0 by definition)")
        for lv, m in ((lv, m) for lv in range(len(LEVELS)) for m in ms[:-1]):
            e = ex["lead_gain", a, NAMES[LEVELS[lv]], m]
            print(f"  {NAMES[LEVELS[lv]]:<9}{mname(m):<22} warned {e['warned']} of {star(e['onsets'])} onsets; mean gain {fmt(e['mean_gain_min_all_onsets'])} min over all onsets, "
                  f"{fmt(e['mean_gain_min_when_warned'])} min when warned")
        print(f"{labels[a]}: time to clear, areas at Moderate or Heavy at issue time (persistence never forecasts clearing)")
        for m in ms[:-1]:
            e = ex["clear_time", a, "", m]
            print(f"  {mname(m):<22} {star(e['cases'])} cases: both clear within 15 min {star(e['both_clear'])} (mean error {fmt(e['mean_error_min'])} min, mean absolute {fmt(e['mean_abs_error_min'])} min); "
                  f"forecast clear but stayed {e['forecast_clear_only']}; cleared but not forecast {e['observed_clear_only']}; neither {e['neither']}")


POOLS = {"Airport circle": [0], "5 primary areas": [a for a, r in enumerate(AREAS) if r[3] == "primary"], "All 13 areas": list(range(len(AREAS)))}
SETS = ("val", "nea", "nea2")
SHARES = (0.05, 0.10, 0.20)  # status rules tried by `combined`; MIN_SHARE stays the product's rule


def wilson(k, n):
    """95% Wilson interval for k of n -> (low, high); (None, None) when n is 0."""
    if not n:
        return None, None
    z = 1.96
    c, h = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return round(float(c - h), 3), round(float(c + h), 3)


def combined(name=DEFAULT):
    """Onsets within 15 minutes, raw model against every training-free method, over val + nea + nea2, for each status rule in SHARES."""
    tot, both = {}, "+".join(SETS)
    for share in SHARES:
        for ds in SETS:
            now, obs, fc, _ = statuses(ds, name, 3, share)
            for lv in LEVELS:
                for m, label in list(enumerate(method_names(ds, name)))[1:-1]:  # not the cut factors (chosen on val), not persistence (0 by construction)
                    c = counts(now, fc[m], obs, lv)[1, :, :, 3, :3].sum(0)  # [areas, (hit, miss, false alarm)]
                    for g, idx in POOLS.items():
                        for which in (ds, both):
                            key = (share, which, g, NAMES[lv], label)
                            tot[key] = tot.get(key, 0) + c[idx].sum(0)
    full = set.intersection(*({k[4] for k in tot if k[1] == ds} for ds in SETS))  # methods that cover all three periods
    tot = {k: v for k, v in tot.items() if k[1] != both or k[4] in full}  # no combined row from a partial sum
    rows = [["min_share", "set", "areas", "level", "method", "onsets", "hits", "misses", "false_alarms", "POD", "POD_low95", "POD_high95", "FAR", "CSI"]]
    for key, (h, mi, fa) in tot.items():
        h, mi, fa = int(h), int(mi), int(fa)
        rows.append([*key, h + mi, h, mi, fa, ratio(h, h + mi), *wilson(h, h + mi), ratio(fa, h + fa), ratio(h, h + mi + fa)])
    for file, keep in (("atco_sensitivity.csv", rows[1:]), ("atco_combined.csv", [r for r in rows[1:] if r[0] == MIN_SHARE])):
        with open(OUT / "results" / file, "w", newline="") as f:
            csv.writer(f).writerows([rows[0], *[["" if v is None else v for v in r] for r in keep]])

    fmt = lambda v: " -- " if v is None else f"{v:.2f}"
    cell = lambda r: f"POD {fmt(r[9])} [{fmt(r[10])}, {fmt(r[11])}]  FAR {fmt(r[12])}  CSI {fmt(r[13])}  ({r[6]},{r[7]},{r[8]})"
    get = lambda share, which, g, lv: [r for r in rows[1:] if r[:4] == [share, which, g, lv]]
    print(f"Onsets within 15 minutes (area below the level at issue time), issue times every 15 min. {name} WITHOUT cut factors against the training-free methods.\n"
          "POD with its Wilson 95% interval, FAR, CSI, (hits, misses, false alarms). Pooled areas overlap and share storms, so their intervals are too narrow.\n"
          "S-PROG and LINDA are pysteps methods called as in scripts/extra_baselines.py (sprog_raw, linda_shitomasi).")
    missing = [m for m in EXTRA if m not in full]
    if missing:
        print(f"NOT IN THIS TABLE: {', '.join(missing)} (its cache does not cover every 15-minute issue time of all three periods yet).")
    for which in (both, *SETS):
        print(f"\n{which}, status rule {MIN_SHARE:.0%}")
        for g, lv in ((g, NAMES[lv]) for g in POOLS for lv in LEVELS):
            for i, r in enumerate(get(MIN_SHARE, which, g, lv)):
                print(f"  {g if not i else '':<16}{lv if not i else '':<9}{str(r[5]) + ' onsets' if not i else '':<12}{r[4]:<20} {cell(r)}")
    print(f"\nSensitivity to the status rule, {both}")
    order = {}
    for share, g, lv in ((sh, g, NAMES[lv]) for sh in SHARES for g in POOLS for lv in LEVELS):
        mo, *others = [r for r in get(share, both, g, lv) if r[4] in full]
        for i, r in enumerate([mo, *others]):
            print(f"  {f'{share:.0%}' if not i else '':<5}{g if not i else '':<16}{lv if not i else '':<9}{str(r[5]) + ' onsets' if not i else '':<12}{r[4]:<20} {cell(r)}")
        for r in others:
            for k, col in (("POD", 9), ("CSI", 13)):
                if mo[5]:
                    o = order.setdefault((r[4], k), [0, 0, 0])
                    o[0], o[1], o[2] = o[0] + (mo[col] > r[col]), o[1] + (mo[col] == r[col]), o[2] + 1
    for (label, k), (ahead, tied, n) in order.items():
        print(f"Model against {label} on {k}: ahead in {ahead}, tied in {tied}, behind in {n - ahead - tied} of {n} rows with at least one onset.")


def damped(f):
    """Forecast statuses f[methods, slots, leads, areas] -> the same with a drop shown only when two issue times in a row agree."""
    out = f.copy()
    out[:, 1:] = np.maximum(f[:, 1:], f[:, :-1])
    return out


def timeline(ds, name):
    """5-minute issue times on the slot axis -> observed status so[slot, areas] (-1 = unknown), issue time exists ex[slot],
    forecast statuses f[methods as in method_names(ds, name, 1), slot, leads, areas] (0 where there is no issue time)."""
    now, obs, fc, wins = statuses(ds, name, 1)
    t = np.array([w[0] for w in wins])
    t = t - t.min() + 1
    so, ex, f = np.full((t.max() + 4, len(AREAS)), -1), np.zeros(t.max() + 4, bool), np.zeros((len(fc), t.max() + 4, LEADS, len(AREAS)), int)
    so[t], ex[t], f[:, t] = now, True, fc
    for k in range(LEADS):
        so[t + k + 1] = obs[:, k]
    return so, ex, f


def first_warnings(so, ex, f, lv):
    """One method's forecasts f[slot, leads, areas] -> lead[slots - 3, areas] (minutes from the first warning in the 15 minutes
    before to the onset, 0 if none), onset[slots - 3, areas], and per area: false warning issue times, warning issue times, false-alarm episodes.
    A warning = the area is below the level at issue time and the forecast reaches it at +5, +10 or +15."""
    below = (so >= 0) & (so < lv)
    warn = ex[:, None] & below & (f >= lv).any(1)
    T = np.arange(3, len(so))
    onset = (so[T] >= lv) & below[T - 1] & (ex[T - 1] & ex[T - 2] & ex[T - 3])[:, None]  # needs all three earlier issue times
    lead = np.select([warn[T - 3], warn[T - 2], warn[T - 1]], [15, 10, 5], 0)
    later = np.max([so[k:len(so) - 3 + k] for k in (1, 2, 3)], 0) >= lv
    false = warn[:-3] & ~later
    return lead, onset, false.sum(0), warn[:-3].sum(0), (false[1:] & ~false[:-1]).sum(0) + false[0]  # a run of false warnings is one episode


def step5(name=DEFAULT):
    """A board that refreshes every 5 minutes: warning lead per observed onset, false-alarm episodes, status flips, with and without damping."""
    acc, flips = {}, {}
    for ds in SETS:
        so, ex, f = timeline(ds, name)
        assert method_names(ds, name, 1)[3] == "S-PROG", f"{ds}: run `python scripts/atco.py cache {ds} --extra=S-PROG` first"
        days = ex.sum() * 5 / 1440
        for damp, ff in ((False, f), (True, damped(f))):
            for m, label in ((1, f"{name} raw"), (0, f"{name} + cuts"), (2, "optical flow"), (3, "S-PROG")):
                if ds == "val" and m == 0:
                    continue  # the cut factors were chosen on val
                for which in {ds, "nea+nea2" if ds != "val" else "val", "val+nea+nea2" if m else ds}:
                    pair = ex[1:] & ex[:-1]
                    change = (ff[m][1:] != ff[m][:-1]) & pair[:, None, None]
                    back = change[1:] & change[:-1] & (ff[m][2:] == ff[m][:-2])  # changed and changed straight back
                    for g, idx in POOLS.items():
                        v = flips.setdefault((which, label, damp, g), np.zeros(3))
                        v += [change[:, :, idx].sum(), back[:, :, idx].sum(), days]
                        for lv in LEVELS:
                            lead, onset, n_false, n_warn, episodes = first_warnings(so, ex, ff[m], lv)
                            e = acc.setdefault((which, label, damp, g, NAMES[lv]), dict(leads=[], false=0, warn=0, episodes=0, days=0.0))
                            e["leads"] += lead[:, idx][onset[:, idx]].tolist()
                            e["false"], e["warn"], e["episodes"], e["days"] = e["false"] + int(n_false[idx].sum()), e["warn"] + int(n_warn[idx].sum()), e["episodes"] + int(episodes[idx].sum()), e["days"] + days
    rows = [["set", "method", "damped", "areas", "level", "days", "onsets", "warned", "share_warned", "share_low95", "share_high95", "median_lead_min", "mean_lead_min",
             "mean_lead_min_when_warned", "false_alarm_episodes", "episodes_per_day", "warning_issue_times", "false_share_of_warning_issue_times",
             "status_changes_per_day", "changed_and_back_per_day"]]
    for (which, label, damp, g, lv), e in acc.items():
        L = np.array(e["leads"])
        ch, back, d = flips[which, label, damp, g]
        rows.append([which, label, int(damp), g, lv, round(e["days"], 2), len(L), int((L > 0).sum()), ratio((L > 0).sum(), len(L)), *wilson(int((L > 0).sum()), len(L)),
                     float(np.median(L)) if len(L) else None, ratio(L.sum(), len(L)), ratio(L.sum(), (L > 0).sum()), e["episodes"], ratio(e["episodes"], e["days"]),
                     e["warn"], ratio(e["false"], e["warn"]), ratio(ch, d), ratio(back, d)])
    with open(OUT / "results" / "atco_step5.csv", "w", newline="") as f:
        csv.writer(f).writerows([rows[0], *[["" if v is None else v for v in r] for r in rows[1:]]])

    fmt = lambda v: " -- " if v is None else f"{v:.2f}"
    print("Issue times every 5 minutes. For each observed onset (area goes from below to at or above the level, with the three earlier issue times present):\n"
          "the first warning in the 15 minutes before it gives the lead (0 if never warned). A false-alarm episode is a run of consecutive warning issue times\n"
          "none of which is followed by the level within 15 minutes. Status changes = forecast cells (+5, +10, +15) that differ from the previous issue time;\n"
          "'and back' = changed and changed straight back. Full table: outputs/results/atco_step5.csv\n"
          "LINDA is NOT in this table: it takes seconds per forecast and was run at the 15-minute issue times only (see `combined` and `verify`).")
    for which in ("val+nea+nea2", "nea+nea2", *SETS):
        for damp in (0, 1):
            print(f"\n{which}{', DAMPED (a status drops only when two issue times in a row agree)' if damp else ''}")
            print(f"  {'areas':<16}{'level':<9}{'method':<22}{'onsets':>7}{'warned':>7}  {'share [95%]':<19}{'median':>7}{'mean':>6} min  {'false ep./day':>13}{'false share':>12}{'changes/day':>12}{'and back':>9}")
            for r in rows[1:]:
                if r[0] == which and r[2] == damp:
                    print(f"  {r[3]:<16}{r[4]:<9}{r[1]:<22}{r[6]:>7}{r[7]:>7}  {fmt(r[8])} [{fmt(r[9])}, {fmt(r[10])}]  {fmt(r[11]):>7}{fmt(r[12]):>6}      {fmt(r[15]):>13}{fmt(r[17]):>12}{fmt(r[18]):>12}{fmt(r[19]):>9}")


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


def draw(path, title, sub, now_frame, fc, cut, obs=None, alert=False, st_fc=None, show=None, agree=None, note=""):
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
    gs = fig.add_gridspec(n_maps + 2, 8, height_ratios=[1.3, 8.2, *[4.6] * n_maps], left=0.02, right=0.985, top=0.988, bottom=(1.25 + 0.22 * len(note.splitlines())) / height, hspace=0.14, wspace=0.5)

    head = fig.add_subplot(gs[0, :])
    head.axis("off")
    bg, fg = ("#000000", "#ffffff") if alert else ("#f2f2f2", "#222222")
    head.add_patch(FancyBboxPatch((0, 0.05), 1, 0.9, boxstyle="round,pad=0,rounding_size=0.02", fc=bg, ec=fg, transform=head.transAxes))
    head.text(0.012, 0.72, title, fontsize=23, weight="bold", color=fg, va="center")
    head.text(0.012, 0.29, sub, fontsize=12.5, color=fg, va="center")

    show = list(range(len(AREAS))) if show is None else show

    def board(ax, name, now, seq, band, colour, agree=None):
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
        for r, a in enumerate(show):
            label, group, y = AREAS[a][0], AREAS[a][3], r + 2.5 + gap(a)
            if group != "primary" and AREAS[show[r - 1]][3] == "primary":
                ax.text(0, y - 0.4, "Surroundings (secondary)", fontsize=11.5, style="italic", color="#444444", va="center")
            ax.text(0, y + 0.45, label, fontsize=13, weight="bold" if a == 0 else "normal", va="center")
            for j, (x, s) in enumerate(zip(xs, [now[a], *seq[:, a]])):
                ax.add_patch(FancyBboxPatch((x + 0.3, y + 0.06), 8.1, 0.8, boxstyle="round,pad=0,rounding_size=0.15", fc=STYLE[s][0], ec="#777777", lw=0.6))
                both = agree is not None and j > 0
                ax.text(x + 4.3, y + (0.33 if both else 0.46), NAMES[s], fontsize=11, weight="bold", color=STYLE[s][1], ha="center", va="center")
                if both:  # model agreement, not a probability
                    ax.text(x + 4.3, y + 0.68, f"{agree[0][j - 1, a]}/{agree[1]} agree", fontsize=8.5, color=STYLE[s][1], ha="center", va="center")
            times = [impact(now[a], seq[:, a], lv) for lv in LEVELS] + [clear(now[a], seq[:, a])]
            for x, t in zip(xs[4:], times):
                ax.text(x + 4.3, y + 0.46, "–" if t is None else f"{t} min" if t != "now" else t, fontsize=13,
                        weight="bold" if t not in (None, "now") else "normal", ha="center", va="center")

    st_now = status(now_frame)
    board(fig.add_subplot(gs[1, :4]), "Status board", st_now, status(fc, cut=cut) if st_fc is None else st_fc, "FORECAST", FC_COLOUR, agree)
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
        for (_, kind, p, _), cells in ((AREAS[a], CELLS[a]) for a in show):  # outlines follow the cells that are actually counted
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
        side = fig.add_subplot(gs[3, :2])
        side.axis("off")
        side.text(0.5, 0.5, "What actually happened:\nobserved radar at the\nsame three times  →", fontsize=18, weight="bold", ha="center", va="center")
        for i, f in enumerate(classes(obs)):
            chart(fig.add_subplot(gs[3, 2 * i + 2:2 * i + 4]), f, f"RADAR +{5 * (i + 1)} min (observed later)", False)

    fig.text(0.02, 0.006, f"Status = highest class reached by at least {MIN_SHARE:.0%} of the area's cells (cells about 1.46 km). Rain = any echo. Moderate / Heavy = NEA Moderate / Heavy radar colour class; "
             "their dBZ and mm/h boundaries are not confirmed, so they are not FAA 'moderate' / 'heavy'.\n"
             f"Maps: km east and north of the airport reference point; thick bar = runway direction ({RUNWAY_DEG:03d} deg true). Map position from the API boundary box, not checked against a landmark. "
             "6 km circle = Changi's lightning radius, used here for rain;\nboxes and the 10% rule are placeholders to be agreed with controllers. No lightning, echo tops or wind shear. "
             "Tested skill: outputs/results/atco_*.csv."
             + ("" if (cut == 1).all() else " Forecast classes use validation-chosen cut factors (see atco.py).") + ("\n" + note if note else ""), fontsize=11, color="#333333", va="bottom")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
    print("wrote", path)


def options(x_in, x_prev, name, model, st_fc, runway=None, members="", damp=False):
    """Display options -> keyword arguments for draw(): the forecast statuses to show, the rows, model agreement and a note."""
    notes = []
    if damp and x_prev is not None:
        st_fc = np.maximum(st_fc, status(model(x_prev)[:LEADS], cut=cut_of(name)))
        notes.append("Damped: a forecast status drops only when two issue times in a row agree (the maps are not damped).")
    agree = None
    if members:
        names = members.split(",")
        agree = (sum((status(forecaster(m)(x_in)[:LEADS], cut=cut_of(m)) >= st_fc).astype(int) for m in names), len(names))
        notes.append(f"'n/{len(names)} agree' = how many of {', '.join(names)} reach the status shown: model agreement, not a probability.")
    if runway:
        notes.append(f"Runway {runway} in use: only its approach and departure boxes are shown.")
    show = [a for a, (label, kind, _, _) in enumerate(AREAS)
            if kind != "box" or not runway or any(f"{runway} {w}" in label for w in ("final", "dep", "short final"))]
    return dict(st_fc=st_fc, show=show, agree=agree, note="\n".join(notes))


def view(ds, i, name=DEFAULT, model=None, tag=None, why="Not picked for any outcome", **opts):
    frames, wins = windows(ds)
    s, t, _ = wins[i]
    x = frames[s:s + W].astype(np.float32)
    model = model or forecaster(name)
    fc = model(x[:N_IN])[:LEADS]
    prev = frames[s - 1:s - 1 + N_IN].astype(np.float32) if s - 1 in {w[0] for w in windows(ds, 1)[1]} else None
    o = options(x[:N_IN], prev, name, model, status(fc, cut=cut_of(name)), **opts)
    head = lines(status(x[N_IN - 1]), o["st_fc"], [0])[0]
    draw(OUT / f"fig_atco_{tag or f'{ds}_{i}'}.png", head, f"Issued {t:%H:%M, %d %b %Y} SGT from archived test data ({ds}, issue {i}), model {name}.\n{why}.",
         x[N_IN - 1], fc, cut_of(name), x[N_IN:], **o)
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


def live(name=DEFAULT, **opts):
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
    for k in range(N_IN - (last - N_IN * step not in files), -1, -1):  # one frame more, when it exists, for the damping option
        lv, u = levels(files[last - k * step], lut)
        unknown += u
        x.append(np.rint((lv * keep).reshape(96, F, 96, F).sum(axis=(1, 3)) / cnt * SCALE))
    x = np.stack(x).astype(np.float32)
    x, prev, model = x[-N_IN:], x[:N_IN] if len(x) > N_IN else None, forecaster(name)
    fc = model(x)[:LEADS]
    o = options(x, prev, name, model, status(fc, cut=cut_of(name)), **opts)
    st_now, st_fc = status(x[-1]), o["st_fc"]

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
    text += lines(st_now, st_fc, o["show"]) + ([o["note"]] if o["note"] else [])
    text.append(f"Status = highest class on at least {MIN_SHARE:.0%} of an area's cells. Moderate / Heavy = NEA radar colour classes "
                "(dBZ and mm/h boundaries not confirmed). Rain only: no lightning. Tested skill: outputs/results/atco_*.csv.")
    (OUT / "live").mkdir(parents=True, exist_ok=True)
    (OUT / "live" / "nowcast.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    draw(OUT / "live" / "nowcast.png", ("STALE, NOT CURRENT: " if stale else "") + lines(st_now, st_fc, [0])[0],
         f"Radar frame {last:%H:%M, %d %b %Y} SGT, {age:.0f} min old at {now:%H:%M}. Model {name}." + (" Frames are missing after it." if newest != last else ""),
         x[-1], fc, cut_of(name), alert=stale, **o)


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
    # damping: with forecasts Heavy, Rain, Rain at three issue times the board shows Heavy, Heavy, Rain
    assert damped(np.array([3, 1, 1, 2, 0])[None, :, None, None])[0, :, 0, 0].tolist() == [3, 3, 1, 2, 2]
    # 5-minute scoring on a hand-made timeline, one area: Moderate from slot 6; warned from slot 4 (lead 10); one false episode at slots 9-10
    so = np.array([0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0])[:, None]
    ff = np.zeros((15, 3, 1), int)
    ff[[4, 5, 9, 10], 0] = 2
    lead, onset, n_false, n_warn, episodes = first_warnings(so, np.arange(15) < 12, ff, 2)
    assert lead[onset].tolist() == [10] and (int(n_false[0]), int(n_warn[0]), int(episodes[0])) == (2, 4, 1)
    assert wilson(0, 0) == (None, None) and wilson(5, 10) == (0.237, 0.763)
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], True) for a in sys.argv[1:] if a.startswith("--"))
    cmd, *args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if cmd == "view":
        print(view(args[0], int(args[1]), *args[2:3], **opts))
    else:
        {"verify": verify, "examples": examples, "live": live, "combined": combined, "step5": step5,
         "cache": lambda ds, name=DEFAULT, extra=None, minutes=8: (cached_extra(ds, extra, 60 * float(minutes)) if extra
                                                                     else cached(ds, name, 60 * float(minutes)))}[cmd](*args, **opts)
