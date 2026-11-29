"""Phase 5: heavy rain at Changi on the land-only NUS data.

  python scripts/changi.py events     5a: find heavy-rain events at Changi and classify how they arrived
  python scripts/changi.py skill      5b: baseline skill at the Changi box, overall (2024) and by 5a class (all years)
  python scripts/changi.py figure     controller-style example figures for two 2024 events (needs both steps above)

Definitions (all placeholders, chosen from the data; see outputs/PROGRESS.md):
- Changi box: land cells within 5 km east-west and north-south of 1.36 N, 103.99 E (266 cells of 500 m).
- Box rain = 90th percentile of the box's cells, so "box rain >= 30 mm/h" means at least 10% of the box
  (about 6.7 km2) is at 30 mm/h or more. A single noisy cell cannot trigger it.
- Heavy-rain event: box rain reaches HEAVY after at least 60 minutes below it. Onset = that first frame.
- Storm motion: one vector for the whole domain, the shift that best matches the frame 15 minutes earlier to
  the current one (correlation of log rain over land, search up to 38 km/h). Lucas-Kanade is NOT used for
  this: on these land-only fields it reports a median of 2 km/h where the correlation search finds 16 km/h.
- 5a class at lead L: follow the storm motion at onset backwards for L minutes to an upstream point.
    sea      upstream point is mostly masked (under half of the 5 km disc around it is observed land)
    land     upstream is observed and already had significant rain (>= 4 cells at >= 10 mm/h in the disc)
    in_place upstream is observed and had no significant rain: the storm grew inside the observed area
  Storms that moved less than 5 km in L minutes use the box itself as the upstream point.
- Times are the file's own clock, ASSUMED to be Singapore local time (UTC+8).
"""
import csv
import datetime as dt
import sys
from functools import lru_cache

import numpy as np

from baselines import flow, lagrangian
from common import N_IN, N_OUT, REPO, ROOT

NUS = ROOT / "proc" / "nus"
DAYS = sorted((NUS / "days").glob("*.npz"))
LAT0, LON0, HALF_KM = 1.36, 103.99, 5.0
PCT, HEAVY = 90, 30.0
SIG, SIG_ALT, SIG_CELLS, R_SRC = 10.0, 1.0, 4, 5.0
LEADS = (15, 30, 60)
CLASSES = ("land", "sea", "in_place")
NAMES = {"land": "arrived over land", "sea": "arrived from masked sea side", "in_place": "formed in place"}
COMPASS = "N NE E SE S SW W NW".split()
OUT = REPO / "outputs"


def geometry():
    """mask[H, W], and km east / km north of Changi for every cell centre."""
    g = np.load(NUS / "grid.npz")
    lat = g["lat"][0] + np.arange(64) * (g["lat"][1] - g["lat"][0])  # the saved axes repeat the last value in the padding
    lon = g["lon"][0] + np.arange(112) * (g["lon"][1] - g["lon"][0])
    east, north = np.meshgrid((lon - LON0) * 111.32 * np.cos(np.radians(LAT0)), (lat - LAT0) * 110.57)
    return g["mask"], east, north


MASK, EAST, NORTH = geometry()
BOX = MASK & (np.abs(EAST) <= HALF_KM) & (np.abs(NORTH) <= HALF_KM)
CELL_E, CELL_N = EAST[0, 1] - EAST[0, 0], NORTH[0, 0] - NORTH[1, 0]  # km per cell; rows run north to south


@lru_cache(maxsize=4)
def day(i):
    return np.load(DAYS[i])["rain"]


def get(k0, k1):
    """Frames k0..k1-1 on the continuous 5-minute axis (frame k is day k // 288, slot k % 288)."""
    return np.concatenate([day(d)[max(k0 - d * 288, 0):k1 - d * 288] for d in range(k0 // 288, (k1 - 1) // 288 + 1)])


def box_rain(x):
    return np.percentile(x[..., BOX], PCT, axis=-1)


def series():
    """Per frame: box rain and the maximum over all land. Cached, 30 s to rebuild."""
    f = NUS / "changi_series.npz"
    if not f.exists():
        first = dt.date.fromisoformat(DAYS[0].stem)
        assert all(p.stem == str(first + dt.timedelta(days=i)) for i, p in enumerate(DAYS)), "days are not contiguous"
        rain = [np.load(p)["rain"] for p in DAYS]
        np.savez(f, box=np.concatenate([box_rain(r) for r in rain]), land=np.concatenate([r[:, MASK].max(1) for r in rain]))
    s = np.load(f)
    return s["box"], s["land"]


def onsets(heavy):
    idx = np.flatnonzero(heavy)
    on = idx[[not heavy[max(0, k - 12):k].any() for k in idx]]
    return on[(on >= 24) & (on + N_OUT < len(heavy))]  # room for a 13-frame input window 60 minutes earlier


def corr_flow(x, gap=3, S=16):
    """Whole-domain motion from frames x[-1-gap] and x[-1] -> v[2, H, W] in cells per step (x east, y south)."""
    a, c, best = np.log1p(x[-1 - gap]), np.log1p(x[-1]), (-2.0, 0, 0)
    H, W = a.shape
    for dy in range(-S, S + 1):
        for dx in range(-S, S + 1):
            ya, yb = slice(max(0, -dy), H - max(0, dy)), slice(max(0, dy), H - max(0, -dy))
            xa, xb = slice(max(0, -dx), W - max(0, dx)), slice(max(0, dx), W - max(0, -dx))
            ok = MASK[ya, xa] & MASK[yb, xb]
            p, q = a[ya, xa][ok], c[yb, xb][ok]
            if ok.sum() < 500 or p.std() == 0 or q.std() == 0:
                continue
            r = np.corrcoef(p, q)[0, 1] - 0.002 * np.hypot(dy, dx)  # near-ties go to the smaller shift
            if r > best[0]:
                best = (r, dy, dx)
    v = np.zeros((2, H, W))
    v[0], v[1] = best[2] / gap, best[1] / gap
    return v


def compass(east, north):
    return COMPASS[int(((np.degrees(np.arctan2(east, north)) + 22.5) % 360) // 45)]


def classify(frame, src_e, src_n, moved_km, sig):
    near = MASK & (np.hypot(EAST - src_e, NORTH - src_n) <= R_SRC)
    if moved_km >= HALF_KM and near.sum() < 0.5 * np.pi * R_SRC ** 2 / (CELL_E * CELL_N):
        return "sea"
    return "land" if (frame[near] >= sig).sum() >= SIG_CELLS else "in_place"


def events():
    box, _ = series()
    heavy = box >= HEAVY
    on = onsets(heavy)
    ring = MASK & ~BOX & (np.hypot(EAST, NORTH) <= 20)
    rows = []
    for n_ev, k in enumerate(on):
        end = on[n_ev + 1] if n_ev + 1 < len(on) else len(heavy)
        x4 = get(k - 3, k + 1)
        v, lk = corr_flow(x4), flow(x4, MASK, True)[0]
        ve, vn = v[0, 0, 0] * CELL_E, -v[1, 0, 0] * CELL_N  # km per 5 minutes, towards east / north
        speed = float(np.hypot(ve, vn)) * 12
        d = dt.date.fromisoformat(DAYS[k // 288].stem)
        row = dict(k=int(k), date=str(d), time=f"{k % 288 // 12:02d}:{k % 288 % 12 * 5:02d}", year=d.year, month=d.month,
                   hour=k % 288 // 12, peak_box_mmh=round(float(box[k:end].max()), 1), heavy_min=int(heavy[k:end].sum() * 5),
                   speed_kmh=round(speed, 1),
                   lk_speed_kmh=round(float(np.hypot(lk[0][BOX].mean() * CELL_E, lk[1][BOX].mean() * CELL_N)) * 12, 1), from_dir=compass(-ve, -vn) if speed >= 5 else "slow")
        for L in LEADS:
            n = L // 5
            frame = get(k - n, k - n + 1)[0]
            for name, sig in (("class", SIG), ("class_alt", SIG_ALT)):
                row[f"{name}_{L}"] = classify(frame, -ve * n, -vn * n, speed * L / 60, sig)
            seen = ring & (frame >= SIG)
            row[f"rain_within_20km_{L}"] = int(seen.sum() >= SIG_CELLS)
            near = np.argmin(np.where(seen, np.hypot(EAST, NORTH), np.inf))
            row[f"nearest_dir_{L}"] = compass(EAST.flat[near], NORTH.flat[near]) if seen.sum() >= SIG_CELLS else ""
        rows.append(row)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    with open(OUT / "results" / "changi_events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    def shares(sub, col):
        return [round(sum(r[col] == c for r in sub) / max(len(sub), 1), 4) for c in CLASSES]

    summ = [["group", "value", "lead_min", "n_events", *[f"share_{c}" for c in CLASSES]]]
    for L in LEADS:
        summ.append(["overall", "", L, len(rows), *shares(rows, f"class_{L}")])
        summ.append(["overall, significant rain = 1 mm/h", "", L, len(rows), *shares(rows, f"class_alt_{L}")])
        summ.append(["test year 2024", "", L, sum(r["year"] == 2024 for r in rows), *shares([r for r in rows if r["year"] == 2024], f"class_{L}")])
    bins = [("month", m, [r for r in rows if r["month"] == m]) for m in range(1, 13)]
    bins += [("hour", f"{h:02d}-{h + 3:02d}", [r for r in rows if h <= r["hour"] < h + 3]) for h in range(0, 24, 3)]
    summ += [[g, v, 30, len(sub), *shares(sub, "class_30")] for g, v, sub in bins]
    for L in LEADS:
        vis = [r for r in rows if r[f"rain_within_20km_{L}"]]
        summ.append(["significant rain on land within 20 km (outside box)", "", L, len(vis), round(len(vis) / len(rows), 4), "", ""])
        summ += [["nearest such rain, direction from Changi", c, L, sum(r[f"nearest_dir_{L}"] == c for r in vis), "", "", ""] for c in COMPASS]
    summ += [["storm came from", c, "", sum(r["from_dir"] == c for r in rows), "", "", ""] for c in COMPASS + ["slow"]]
    with open(OUT / "results" / "changi_5a_summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(summ)
    for r in summ[1:10]:
        print(r)
    for name in ("speed_kmh", "lk_speed_kmh"):
        print(name, "percentiles 10/50/90:", np.percentile([r[name] for r in rows], [10, 50, 90]).round(1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"land": "#4c9f70", "sea": "#7f7f7f", "in_place": "#e0a030"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[3, 12, 8]))
    panels = [("by lead time (min before onset)", [(str(L), [r for r in summ if r[0] == "overall" and r[2] == L][0]) for L in LEADS]),
              ("by month, 30 min before onset", [(str(r[1]), r) for r in summ if r[0] == "month"]),
              ("by time of day (assumed UTC+8), 30 min before", [(r[1], r) for r in summ if r[0] == "hour"])]
    for ax, (title, bars) in zip(axes, panels):
        bottom = np.zeros(len(bars))
        for j, c in enumerate(CLASSES):
            h = np.array([r[4 + j] for _, r in bars])
            ax.bar(range(len(bars)), h, bottom=bottom, color=colours[c], label=NAMES[c])
            bottom += h
        ax.set_xticks(range(len(bars)), [f"{lab}\nn={r[3]}" for lab, r in bars], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of heavy-rain events at Changi")
    axes[1].legend(loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(f"How heavy rain reached the Changi box: {len(rows)} events, NUS land-only data 2020-2024 "
                 f"(heavy = 10% of box at >= {HEAVY:g} mm/h)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_5a_breakdown.png", dpi=130)


def skill():
    box, land = series()
    heavy = box >= HEAVY
    ev = list(csv.DictReader(open(OUT / "results" / "changi_events.csv")))
    out = [["part", "method", "lead_min", "group", "n", "hits", "misses", "false_alarms", "POD", "FAR", "CSI"]]

    # Part 1, event onsets (all years; the baselines are not trained, so no year is held out):
    # forecast issued L minutes before onset. hit = heavy forecast at the onset frame;
    # warned = heavy forecast anywhere in that forecast's 60 minutes.
    res = []
    for e in ev:
        k = int(e["k"])
        for L in LEADS:
            n = L // 5
            x = get(k - n - N_IN + 1, k - n + 1)
            for m, v in (("lagrangian", None), ("correlation", corr_flow(x))):
                fc, unk, _ = lagrangian(x, MASK, True, v)
                b = box_rain(fc)
                res.append((e[f"class_{L}"], L, b[n - 1] >= HEAVY, (b >= HEAVY).any(), unk[n - 1][BOX].mean(), int(e["year"]), m))
    for L in LEADS:
        for grp in ("all",) + CLASSES + ("all, 2024 only",):
            for m in ("lagrangian", "correlation"):
                sub = [r for r in res if r[6] == m and r[1] == L and (grp == "all" or r[0] == grp or (grp.endswith("2024 only") and r[5] == 2024))]
                for name, col in ((f"{m}, hit at onset", 2), (f"{m}, warned within 60 min", 3)):
                    h = sum(r[col] for r in sub)
                    out.append(["event onsets", name, L, grp, len(sub), h, len(sub) - h, "", round(h / max(len(sub), 1), 4), "", ""])
                out.append(["event onsets", f"{m}, unknown-source share of box at onset", L, grp, len(sub), "", "", "",
                            round(float(np.mean([r[4] for r in sub])) if sub else 0, 4), "", ""])
    out.append(["event onsets", "persistence, hit at onset", "any", "all", len(ev), 0, len(ev), "", 0.0, "", ""])  # by construction

    # Part 2, every 5-minute issue time in the 2024 test year: is the box heavy at +5 ... +60?
    k0, k1 = 288 * [p.stem[:4] for p in DAYS].index("2024"), len(box) - N_OUT
    tab = {m: np.zeros((N_OUT, 3), int) for m in ("persistence", "lagrangian", "correlation")}
    runs = 0
    for k in range(k0, k1):
        obs = heavy[k + 1:k + 1 + N_OUT]
        fcs = {"persistence": np.full(N_OUT, heavy[k]), "lagrangian": np.zeros(N_OUT, bool), "correlation": np.zeros(N_OUT, bool)}
        if land[k] >= HEAVY:  # advection cannot raise the maximum, so below this the forecast cannot be heavy
            x = get(k - N_IN + 1, k + 1)
            fcs["lagrangian"] = box_rain(lagrangian(x, MASK, True)[0]) >= HEAVY
            fcs["correlation"] = box_rain(lagrangian(x, MASK, True, corr_flow(x))[0]) >= HEAVY
            runs += 1
        for m, f in fcs.items():
            tab[m] += np.stack([f & obs, ~f & obs, f & ~obs], 1)
        if (k - k0) % 20000 == 0:
            print(k - k0, "of", k1 - k0, "issue times,", runs, "optical-flow runs", flush=True)
    for m, a in tab.items():
        for L in range(N_OUT):
            h, mi, fa = (int(v) for v in a[L])
            out.append(["box state, 2024, all issue times", m, 5 * (L + 1), "all", k1 - k0, h, mi, fa, round(h / max(h + mi, 1), 4),
                        round(fa / max(h + fa, 1), 4), round(h / max(h + mi + fa, 1), 4)])
    with open(OUT / "results" / "changi_skill.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)
    for r in out:
        if r[2] in (15, 30, 60, "any"):
            print(r)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    w = 0.25
    for j, c in enumerate(CLASSES):
        sel = [r for r in out if r[1] == "correlation, warned within 60 min" and r[3] == c]
        axes[0].bar(np.arange(len(LEADS)) + (j - 1) * w, [r[8] for r in sel], w, label=f"{NAMES[c]} (n={'/'.join(str(r[4]) for r in sel)})")
    axes[0].set_xticks(range(len(LEADS)), [f"{L} min before onset" for L in LEADS])
    axes[0].set_ylabel("share of events warned (heavy forecast within 60 min)")
    axes[0].set_title("Extrapolation (correlation motion), event onsets 2020-2024, by how the storm arrived", fontsize=10)
    axes[0].legend(fontsize=8)
    leads = [5 * (L + 1) for L in range(N_OUT)]
    for m, st, col in (("persistence", "o-", "C0"), ("lagrangian", "s-", "C1"), ("correlation", "^-", "C2")):
        sel = [r for r in out if r[0].startswith("box state") and r[1] == m]
        axes[1].plot(leads, [r[8] for r in sel], st, color=col, label=f"{m}: hit rate")
        axes[1].plot(leads, [r[9] for r in sel], st.replace("-", ":"), color=col, alpha=0.6, label=f"{m}: false alarm ratio")
    axes[1].set_xlabel("lead time (min)")
    axes[1].set_title("Is the Changi box heavy? Every issue time in 2024", fontsize=10)
    axes[1].legend(fontsize=8)
    for a in axes:
        a.set_ylim(0, 1)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_changi_skill.png", dpi=130)


# ---- controller-style example figure -------------------------------------------------------------------
RAIN = 1.0  # mm/h: below this an area is "Clear"
MIN_SEEN = 0.25  # an area with less than this share of observed land is "No data"
FIG_METHOD = "correlation"  # which extrapolation the figure shows; 5b scores both
STYLE = {"Clear": ("#dff0e0", "#1e5a2a"), "Rain": ("#fbe8c4", "#7a4a00"), "Heavy": ("#f6cfcf", "#8a1414"), "No data": ("#e3e3e3", "#555555")}
FULL = {"N": "North", "NE": "North-east", "E": "East", "SE": "South-east", "S": "South", "SW": "South-west", "W": "West", "NW": "North-west"}


def areas():
    """[(label, cell mask, share of the area that is observed land)]: the airfield box, then sectors around it."""
    dist, bearing = np.hypot(EAST, NORTH), (np.degrees(np.arctan2(EAST, NORTH)) + 360) % 360
    out = [("Airfield (5 km box)", BOX, 1.0)]
    for d, r0, r1 in [("W", 5, 20), ("W", 20, 40), ("SW", 5, 20), ("NW", 5, 20), ("NE", 5, 20), ("N", 5, 20), ("E", 5, 20), ("SE", 5, 20), ("S", 5, 20)]:
        sec = MASK & ~BOX & (dist > r0) & (dist <= r1) & (((bearing - COMPASS.index(d) * 45 + 22.5) % 360) < 45)
        seen = sec.sum() * CELL_E * CELL_N / (np.pi * (r1 ** 2 - r0 ** 2) / 8)
        out.append((f"{FULL[d]} {r0}-{r1} km", sec, min(float(seen), 1.0)))
    return out


def state(frame, cells, seen):
    if seen < MIN_SEEN:
        return "No data"
    v = np.percentile(frame[cells], PCT)
    return "Heavy" if v >= HEAVY else "Rain" if v >= RAIN else "Clear"


def forecast(issue):
    """Forecast issued at frame `issue` with FIG_METHOD -> (fc[12], unknown[12], speed km/h, direction it comes from)."""
    x = get(issue - N_IN + 1, issue + 1)
    v = corr_flow(x) if FIG_METHOD == "correlation" else flow(x, MASK, True)[0]
    ve, vn = v[0][BOX].mean() * CELL_E, -v[1][BOX].mean() * CELL_N
    fc, unk, _ = lagrangian(x, MASK, True, v)
    return fc, unk, float(np.hypot(ve, vn)) * 12, compass(-ve, -vn)


def controller(k, tag, why):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

    issue = k - 6  # issued 30 minutes before the observed onset
    fc, unk, speed, came_from = forecast(issue)
    obs = get(issue, issue + N_OUT + 1)
    ar = areas()
    cols = [("Now", None), ("+15 min", 2), ("+30 min", 5), ("+45 min", 8), ("+60 min", 11)]
    skill_rows = {int(r["lead_min"]): r for r in csv.DictReader(open(OUT / "results" / "changi_skill.csv"))
                  if r["part"].startswith("box state") and r["method"] == FIG_METHOD}
    pct = lambda L, key: round(100 * float(skill_rows[L][key]))

    # headline, from the airfield row of the forecast at every 5-minute step
    air = [state(f, BOX, 1.0) for f in fc]
    now = state(obs[0], BOX, 1.0)
    if "Heavy" in air:
        first = air.index("Heavy")
        lead = 5 * (first + 1)
        run = next((i for i in range(first, N_OUT) if air[i] != "Heavy"), N_OUT) - first
        pod, far = pct(lead, "POD"), pct(lead, "FAR")
        conf = "high" if pod >= 70 and far <= 30 else "low" if pod < 40 or far > 60 else "medium"
        head, worst = f"Heavy rain likely at airfield in about {lead} min", "Heavy"
        second = (f"Approaching from the {FULL[came_from].lower()} at about {speed:.0f} km/h" if speed >= 5 else "Little movement") + \
                 f"  |  expected to last {'at least ' if first + run == N_OUT else 'about '}{5 * run} min  |  confidence: {conf}"
    else:
        worst = "Rain" if "Rain" in air or now == "Rain" else "Clear"
        head = ("Rain at airfield now, no heavy rain forecast in the next 60 min" if now == "Rain" else
                f"Rain likely at airfield in about {5 * (air.index('Rain') + 1)} min, not heavy" if worst == "Rain" else
                "No rain forecast at airfield in the next 60 min")
        second = f"Caution: in 2024 testing this method missed {100 - pct(30, 'POD')}% of heavy-rain periods 30 min ahead"
        if unk[5][BOX].mean() >= 0.25:
            second += f"  |  {100 * unk[5][BOX].mean():.0f}% of the airfield's inflow at +30 min comes from unobserved sea"

    d = dt.date.fromisoformat(DAYS[issue // 288].stem)
    when = f"{issue % 288 // 12:02d}:{issue % 288 % 12 * 5:02d}, {d.day} {d.strftime('%b %Y')}"
    plt.rcParams["font.family"] = "sans-serif"
    fig = plt.figure(figsize=(15, 13), facecolor="white")
    ax = fig.add_axes([0.02, 0.01, 0.66, 0.98])
    ax.set_xlim(0, 100); ax.set_ylim(100, 0); ax.axis("off")
    ax.text(0, 1.5, f"Issued {when} (data clock, assumed Singapore time)   |   Example from test data   |   "
            "Illustration from historical data; areas and thresholds are placeholders", fontsize=8.5, color="#666666", va="center")
    bg, fg = STYLE[worst]
    ax.add_patch(FancyBboxPatch((0.5, 3.5), 99, 7, boxstyle="round,pad=0.2,rounding_size=1", fc=bg, ec=fg, lw=1.2))
    ax.text(2.5, 6, head, fontsize=17, color=fg, weight="bold", va="center")
    ax.text(2.5, 9, second, fontsize=10, color=fg, va="center")

    x0, cw, rh = 27, 14.6, 3.25

    def grid(top, title, cell):
        ax.text(0, top, title, fontsize=12, weight="bold", va="center", color="#222222")
        for j, (name, L) in enumerate(cols):
            ax.text(x0 + j * cw + cw / 2 - 0.4, top + 2.1, name, fontsize=10.5, weight="bold", ha="center", va="center", color="#222222")
        for i, (label, cells, seen) in enumerate(ar):
            y = top + 4.9 + i * rh
            ax.text(0, y + rh / 2 - 0.3, label, fontsize=10, va="center", color="#222222", weight="bold" if i == 0 else "normal")
            ax.text(26, y + rh / 2 - 0.3, "" if i == 0 else f"{100 * seen:.0f}% seen", fontsize=7.5, va="center", ha="right", color="#777777")
            for j, (_, L) in enumerate(cols):
                st, note = cell(cells, seen, L)
                bg, fg = STYLE[st]
                ax.add_patch(FancyBboxPatch((x0 + j * cw + 0.3, y + 0.25), cw - 1.4, rh - 0.9, boxstyle="round,pad=0.15,rounding_size=0.6", fc=bg, ec="none"))
                ax.text(x0 + j * cw + cw / 2 - 0.4, y + rh / 2 - (0.75 if note else 0.3), st, fontsize=10.5, ha="center", va="center", color=fg, weight="bold")
                if note:
                    ax.text(x0 + j * cw + cw / 2 - 0.4, y + rh / 2 + 0.55, note, fontsize=6.5, ha="center", va="center", color=fg)

    def fc_cell(cells, seen, L):
        if L is None:
            return state(obs[0], cells, seen), ""
        st, u = state(fc[L], cells, seen), unk[L][cells].mean() if seen >= MIN_SEEN else 0
        return st, f"{100 * u:.0f}% of inflow unseen" if u >= 0.25 else ""

    name = "extrapolation, correlation motion" if FIG_METHOD == "correlation" else "optical-flow extrapolation"
    grid(13.5, f"Forecast ({name})", fc_cell)
    for j, (_, L) in enumerate(cols):
        txt = "observed" if L is None else f"hit {pct(5 * (L + 1), 'POD')}%, false alarm {pct(5 * (L + 1), 'FAR')}%"
        ax.text(x0 + j * cw + cw / 2 - 0.4, 17.2, txt, fontsize=7.5, ha="center", va="center", color="#666666")
    grid(54.5, "What actually happened (observed)", lambda cells, seen, L: (state(obs[0 if L is None else L + 1], cells, seen), ""))

    for j, (st, text) in enumerate([("Clear", f"below {RAIN:g} mm/h"), ("Rain", f"{RAIN:g} to {HEAVY:g} mm/h"), ("Heavy", f"{HEAVY:g} mm/h or more"),
                                    ("No data", f"under {100 * MIN_SEEN:.0f}% of area observed")]):
        ax.add_patch(FancyBboxPatch((0.5 + j * 25, 92.6), 3, 1.6, boxstyle="round,pad=0.1,rounding_size=0.4", fc=STYLE[st][0], ec="none"))
        ax.text(4.5 + j * 25, 93.4, f"{st}: {text}", fontsize=8.5, va="center", color=STYLE[st][1])
    notes = [f"State of an area = rain rate exceeded by the wettest 10% of its observed 500 m cells (land only). \"% seen\" = share of the sector that is observed land.",
             f"Hit and false-alarm figures: heavy rain at the airfield box, this method, every 5-minute issue time in 2024 (hit = share of heavy periods forecast; "
             f"false alarm = share of heavy forecasts that were wrong).",
             "Confidence word: high if hit >= 70% and false alarm <= 30%, low if hit < 40% or false alarm > 60%, otherwise medium (placeholder rule).",
             "Thunderstorm state needs lightning data, not yet included.",
             f"Event: {why}"]
    for i, t in enumerate(notes):
        ax.text(0, 95.3 + i * 1.05, t, fontsize=7.2, color="#666666", va="center")

    for i, (title, frame) in enumerate([("Forecast at +30 min", fc[5]), ("Observed at +30 min", obs[6])]):
        m = fig.add_axes([0.70, 0.56 - i * 0.30, 0.26, 0.24])
        im = m.imshow(np.where(MASK, frame, np.nan), cmap="turbo", vmin=0, vmax=60, origin="upper",
                      extent=[EAST.min() - CELL_E / 2, EAST.max() + CELL_E / 2, NORTH.min() - CELL_N / 2, NORTH.max() + CELL_N / 2])
        m.set_facecolor("#e3e3e3")
        m.add_patch(Rectangle((-HALF_KM, -HALF_KM), 2 * HALF_KM, 2 * HALF_KM, fill=False, ec="black", lw=1.3))
        for r in (20, 40):
            m.add_patch(Circle((0, 0), r, fill=False, ec="black", lw=0.6, ls="--"))
        for b in np.radians(np.arange(22.5, 360, 45)):
            m.plot([7 * np.sin(b), 40 * np.sin(b)], [7 * np.cos(b), 40 * np.cos(b)], color="black", lw=0.5, ls="--")
        m.set_xlim(EAST.min(), EAST.max()); m.set_ylim(NORTH.min(), NORTH.max())
        m.set_title(f"{title} (mm/h, grey = no data)", fontsize=9)
        m.set_xlabel("km east of Changi", fontsize=7); m.tick_params(labelsize=7)
        fig.colorbar(im, ax=m, fraction=0.03, pad=0.02).ax.tick_params(labelsize=7)
    fig.savefig(OUT / f"fig_controller_view_{tag}.png", dpi=120)
    plt.close(fig)
    print(tag, when, "|", head, "|", second)
    return [tag, str(d), when, int(k), head, second, why]


def figure():
    ev = [e for e in csv.DictReader(open(OUT / "results" / "changi_events.csv")) if e["year"] == "2024"]

    def warned(e):
        return any(state(f, BOX, 1.0) == "Heavy" for f in forecast(int(e["k"]) - 6)[0])

    picks = []
    for tag, cls, want in (("land_arrival", "land", True), ("sea_arrival", "sea", False)):
        pool = [e for e in ev if e["class_30"] == cls]
        flag = {e["k"]: warned(e) for e in pool}
        e = max([e for e in pool if flag[e["k"]] == want] or pool, key=lambda e: float(e["peak_box_mmh"]))
        why = (f"2024 onset {e['date']} {e['time']}, classed \"{NAMES[cls]}\" 30 min before. Chosen as the strongest of the "
               f"{sum(flag[x['k']] == want for x in pool)} of {len(pool)} such 2024 events where the forecast {'did' if want else 'did not'} warn of heavy rain.")
        picks.append(controller(int(e["k"]), tag, why))
    with open(OUT / "results" / "controller_examples.csv", "w", newline="") as f:
        csv.writer(f).writerows([["figure", "date", "issued", "onset_frame", "headline", "second_line", "how_chosen"], *picks])


if __name__ == "__main__":
    # self-check: a blob moving 2 cells east per step has an upstream point to the west, and the compass agrees
    yy, xx = np.mgrid[:64, :112]
    blob = np.stack([20 * np.exp(-((xx - 70 - 2 * t) ** 2 + (yy - 22) ** 2) / 30.0) for t in range(4)]).astype(np.float32)
    v = corr_flow(blob)
    assert v[0, 0, 0] == 2 and v[1, 0, 0] == 0, v[:, 0, 0]
    assert compass(-1, 0) == "W" and compass(0, 1) == "N" and compass(1, -1) == "SE"
    assert classify(np.zeros((64, 112)), 0, 0, 0, SIG) == "in_place" and classify(np.zeros((64, 112)), 12, 0, 12, SIG) == "sea"
    {"events": events, "skill": skill, "figure": figure}[sys.argv[1]]()
