"""Compare Changi airport heavy-rain reports (METAR) with the NUS-based heavy-rain events and box rain series.

  python scripts/check_metar.py <folder with the unzipped changi-storm-training-data> <repo folder>

The zip (airport reports from the Iowa Environmental Mesonet archive, station WSSS, 2020-2024) is not in the repo.
"""
import csv
import datetime as dt
import sys
from pathlib import Path

import numpy as np

zipdir, repo = Path(sys.argv[1]), Path(sys.argv[2])
T0 = dt.datetime(2020, 1, 1)
slot = lambda t: int((t - T0).total_seconds() // 300)
parse = lambda s: dt.datetime.fromisoformat(s).replace(tzinfo=None)  # the +08:00 wall-clock time

rep = list(csv.DictReader(open(zipdir / "storm-reports.csv", encoding="utf-8")))
heavy_rep = np.array(sorted(slot(parse(r["singapore_time"])) for r in rep if r["heavy_rain"] == "1"))
any_rep = np.array(sorted(slot(parse(r["singapore_time"])) for r in rep))
eps = [e for e in csv.DictReader(open(zipdir / "episodes.csv", encoding="utf-8")) if int(e["heavy_rain_reports"]) > 0]
print("heavy METAR reports", len(heavy_rep), "| heavy episodes", len(eps), "| all qualifying reports", len(any_rep))
print("minutes past the hour of reports:", sorted({parse(r["singapore_time"]).minute for r in rep}))

ev = list(csv.DictReader(open(repo / "outputs/results/changi_events.csv")))
onset = np.array([int(e["k"]) for e in ev]); dur = np.array([int(e["heavy_min"]) // 5 for e in ev])
box = np.load(Path.home() / "rainy-day-data/proc/nus/changi_series.npz")["box"]
n = len(box)


def rates(shift):
    """shift = slots added to METAR times (0 if NUS clock is Singapore time)."""
    h = heavy_rep + shift
    # A: share of NUS events with a heavy METAR report from 30 min before onset to 60 min after
    a = np.mean([((h >= k - 6) & (h <= k + 12)).any() for k in onset])
    # B: share of heavy METAR episodes with a NUS event onset from 90 min before first report to 30 min after last
    b = np.mean([((onset >= slot(parse(e["first_report_sgt"])) + shift - 18) & (onset <= slot(parse(e["last_report_sgt"])) + shift + 6)).any() for e in eps])
    # C: NUS box rain (wettest 10% of box) around heavy METAR reports: max within +-30 min
    ok = h[(h >= 6) & (h < n - 6)]
    peak = np.array([box[k - 6:k + 7].max() for k in ok])
    return a, b, np.median(peak), (peak >= 30).mean(), (peak >= 10).mean(), (peak >= 1).mean()


for name, sh in (("NUS clock = Singapore time (assumed)", 0), ("NUS clock = UTC", -96), ("control: METAR shifted 3 days", 864)):
    a, b, med, p30, p10, p1 = rates(sh)
    print(f"{name}: NUS events with a heavy report {a:.1%} | heavy episodes with a NUS event {b:.1%} | "
          f"box rain near heavy reports: median {med:.1f} mm/h, >=30: {p30:.1%}, >=10: {p10:.1%}, >=1: {p1:.1%}")

# how many NUS events have ANY qualifying report (heavy rain or thunderstorm) nearby
print("NUS events with any qualifying report (-30..+60 min):", f"{np.mean([((any_rep >= k - 6) & (any_rep <= k + 12)).any() for k in onset]):.1%}")
by_year = {}
for e in eps:
    by_year[e["first_report_sgt"][:4]] = by_year.get(e["first_report_sgt"][:4], 0) + 1
print("heavy episodes by year:", by_year, "| NUS events by year:", {y: sum(x["year"] == y for x in ev) for y in sorted({x["year"] for x in ev})})
g = list(csv.DictReader(open(zipdir / "nearby-gauges.csv", encoding="utf-8")))
print("gauge rows", len(g), "stations", len({r["station"] for r in g}), "report times", sorted({r["report_utc"] for r in g}), "max mm/5min", max(float(r["rain_mm_in_5min"]) for r in g))
