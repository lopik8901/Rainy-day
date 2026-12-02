"""Satellite rainfall around Singapore from NOAA's public Himawari-8 archive, and a check of whether it shows
storms approaching Changi over the sea, where the NUS data is blind.

  python scripts/himawari.py fetch     download the rainfall-product scans around each 2020-2022 Changi heavy-rain event
  python scripts/himawari.py check     was satellite rain visible upstream of Changi 30 and 60 minutes before each event?
  python scripts/himawari.py fetch ir  the same for raw infrared images (band 13), all 2020-2024 events
  python scripts/himawari.py check ir  were cold cloud tops visible upstream?
Only crops around Singapore are kept; the downloaded files are never written to disk.

Raw infrared: AHI-L1b-FLDK band 13 (10.4 um), Himawari Standard Data, segment 5 of 10 (it holds all of the crop),
about 3 MB per scan, buckets noaa-himawari8 (to 13 Dec 2022) and noaa-himawari9. Decoded to brightness
temperature in kelvin: colder means a higher cloud top. Deep convection is commonly taken as 235 K or colder.

Product: AHI-L2-FLDK-RainfallRate (bucket noaa-himawari8, Dec 2019 to Dec 2022), one NetCDF per 10-minute
full-disk scan (2.3 MB each until March 2021; from April 2021 the files are renamed and 68 MB each, and are
NOT fetched here, so the check covers January 2020 to March 2021 only), variable RRQPE in mm/h on the 2 km fixed grid (5500 x 5500). It is an ESTIMATE from infrared
cloud-top temperatures calibrated against microwave sensors, not a measurement of rain at the ground.

Assumptions:
- Pixel positions use the standard Himawari 2 km full-disk projection (sub-satellite longitude 140.7 E,
  CFAC = LFAC = 20466275, COFF = LOFF = 2750.5); the files carry no latitude/longitude.
- Parallax is NOT corrected: Singapore is viewed about 43 degrees off vertical, so a 12 km high cloud top
  appears roughly 10 km west of where it is. Checks therefore use discs of 10 km or more.
- A scan named HHMM starts then and reaches the equator about 5 minutes later.
"""
import bz2
import csv
import datetime as dt
import io
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

from common import REPO, ROOT

OUT = ROOT / "proc" / "himawari"
URL = "https://noaa-himawari8.s3.amazonaws.com/AHI-L2-FLDK-RainfallRate/{t:%Y/%m/%d/%H%M}/Himawari8_AHI_2KM_FLDK_{t:%Y%j_%H%M}_20_HYDRO_RAIN_RATE_EN.nc"
LAT0, LON0 = 1.36, 103.99  # Changi
BOX = (0.3, 2.4, 102.9, 105.1)  # south, north, west, east of the kept crop
OFFSETS = (-60, -30, 0)  # minutes relative to the event onset; plus one control scan 3 days before at -30


def pixel(lat, lon):
    """(line, column), fractional, on the 2 km full-disk grid (CGMS normalised geostationary projection)."""
    lat, dlon = np.radians(lat), np.radians(np.asarray(lon) - 140.7)
    c = np.arctan(0.993305616 * np.tan(lat))
    rl = 6356.7523 / np.sqrt(1 - 0.00669438444 * np.cos(c) ** 2)
    r1, r2, r3 = 42164 - rl * np.cos(c) * np.cos(dlon), -rl * np.cos(c) * np.sin(dlon), rl * np.sin(c)
    x, y = np.degrees(np.arctan(-r2 / r1)), np.degrees(np.arcsin(-r3 / np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)))
    return 2750.5 + y * 20466275 / 65536 - 1, 2750.5 + x * 20466275 / 65536 - 1  # -1: the formula counts from 1


L0, C0 = (int(np.floor(v)) for v in pixel(BOX[1], BOX[2]))
L1, C1 = (int(np.ceil(v)) + 1 for v in pixel(BOX[0], BOX[3]))


def grid():
    """Latitude and longitude of every crop pixel, by inverting pixel() numerically on a fine mesh."""
    la, lo = np.meshgrid(np.linspace(BOX[1] + 0.1, BOX[0] - 0.1, 600), np.linspace(BOX[2] - 0.1, BOX[3] + 0.1, 600), indexing="ij")
    li, co = pixel(la, lo)
    lat, lon = np.full((L1 - L0, C1 - C0), np.nan), np.full((L1 - L0, C1 - C0), np.nan)
    i, j = np.rint(li).astype(int) - L0, np.rint(co).astype(int) - C0
    ok = (i >= 0) & (i < L1 - L0) & (j >= 0) & (j < C1 - C0)
    lat[i[ok], j[ok]], lon[i[ok], j[ok]] = la[ok], lo[ok]
    assert np.isfinite(lat).all()
    return lat, lon


def scan_time(t_sgt):
    """Start of the scan that observes Singapore closest to a Singapore-time moment."""
    t = t_sgt - dt.timedelta(hours=8, minutes=5)
    return t.replace(minute=t.minute // 10 * 10, second=0) + dt.timedelta(minutes=10 * (t.minute % 10 >= 5))


def crop(t_utc):
    """Rain rate (mm/h, NaN where the product has no value) over the crop for one scan, or None if the file is missing."""
    try:
        raw = urllib.request.urlopen(URL.format(t=t_utc), timeout=120).read()
    except Exception:
        return None
    with h5py.File(io.BytesIO(raw), "r") as f:
        v = f["RRQPE"]
        a = v[L0:L1, C0:C1].astype(np.float32)
        return np.where(a == v.attrs["_FillValue"][0], np.nan, a * v.attrs["scale_factor"][0])


def hsd_tb(raw):
    """Himawari Standard Data (bz2) for an infrared band -> (brightness temperature K [lines, 5500], first line, 0-based)."""
    b = bz2.decompress(raw)
    pos, blk = 0, {}
    for _ in range(11):  # 11 header blocks, each starting with its number (1 byte) and length (2 bytes)
        n = struct.unpack_from("<H", b, pos + 1)[0]
        blk[b[pos]] = b[pos:pos + n]
        pos += n
    cols, lines = struct.unpack_from("<HH", blk[2], 5)
    wl, _, err, outside, gain, const, c0, c1, c2, _, _, _, c, h, k = struct.unpack_from("<dHHHddddddddddd", blk[5], 5)
    first = struct.unpack_from("<H", blk[7], 5)[0] - 1
    count = np.frombuffer(b, "<u2", lines * cols, pos).reshape(lines, cols)
    rad = np.where((count == err) | (count == outside), np.nan, gain * count + const) * 1e6  # W m-2 sr-1 per metre of wavelength
    lam = wl * 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        te = h * c / (k * lam) / np.log(2 * h * c * c / (lam ** 5 * rad) + 1)
    return (c0 + c1 * te + c2 * te * te).astype(np.float32), first


IR_URL = "https://noaa-himawari{n}.s3.amazonaws.com/AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/HS_H0{n}_{t:%Y%m%d_%H%M}_B13_FLDK_R20_S0510.DAT.bz2"


def crop_ir(t_utc):
    try:
        raw = urllib.request.urlopen(IR_URL.format(t=t_utc, n=8 if t_utc < dt.datetime(2022, 12, 13, 5) else 9), timeout=180).read()
    except Exception:
        return None
    tb, first = hsd_tb(raw)
    assert tb.shape[1] == 5500 and first <= L0 and L1 <= first + tb.shape[0], (tb.shape, first)
    return tb[L0 - first:L1 - first, C0:C1]


def events(years=("2020", "2021", "2022")):
    ev = [e for e in csv.DictReader(open(REPO / "outputs/results/changi_events.csv")) if e["year"] in years]
    for e in ev:
        e["t"] = dt.datetime.fromisoformat(f"{e['date']} {e['time']}")
    return ev


def fetch(ir=False):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for e in events(("2020", "2021", "2022", "2023", "2024") if ir else ("2020", "2021", "2022")):
        for off in OFFSETS:
            jobs[e["k"], off] = scan_time(e["t"] + dt.timedelta(minutes=off))
        jobs[e["k"], "control"] = scan_time(e["t"] - dt.timedelta(days=3, minutes=30))
    with ThreadPoolExecutor(6) as pool:
        got = dict(zip(jobs, pool.map(crop_ir if ir else crop, jobs.values())))
    keys = [k for k, v in got.items() if v is not None]
    np.savez_compressed(OUT / ("changi_event_scans_ir.npz" if ir else "changi_event_scans.npz"), rain=np.stack([got[k] for k in keys]), event=[k[0] for k in keys],
                        offset=[str(k[1]) for k in keys], scan_utc=[str(jobs[k]) for k in keys])
    print(f"{len(keys)} of {len(jobs)} scans retrieved, crop {L1 - L0} x {C1 - C0} pixels")


def check(ir=False):
    d = np.load(OUT / ("changi_event_scans_ir.npz" if ir else "changi_event_scans.npz"))
    # for infrared the field is minus the temperature, so "at or above a threshold" means "at least this cold"
    rain = {(k, o): (-np.nan_to_num(r, nan=400.0) if ir else np.nan_to_num(r)) for k, o, r in zip(d["event"], d["offset"], d["rain"])}
    thrs, unit, what = ((-235.0, -220.0, -208.0), "K_or_colder", "cold cloud tops") if ir else ((1.0, 5.0, 10.0), "mmh", "satellite rain")
    lat, lon = grid()
    east, north = (lon - LON0) * 111.32 * np.cos(np.radians(LAT0)), (lat - LAT0) * 110.57
    ev = [e for e in events(("2020", "2021", "2022", "2023", "2024")) if all((e["k"], o) in rain for o in ("0", "-30", "-60", "control"))]
    R, CELLS = 15.0, 2  # disc radius allows for the uncorrected parallax; 2 pixels is about 10 km2
    seen = lambda field, e_km, n_km, thr: int(((field >= thr) & (np.hypot(east - e_km, north - n_km) <= R)).sum() >= CELLS)
    rows = [["check", "group", "lead_min", f"threshold_{unit}", "n_events", "share_event", "share_control"]]

    def add(name, group, lead, thr, sub, where, offset):
        hit = [seen(rain[e["k"], offset], *where(e), thr) for e in sub]
        ctl = [seen(rain[e["k"], "control"], *where(e), thr) for e in sub]
        rows.append([name, group, lead, abs(thr), len(sub), round(float(np.mean(hit)), 4) if sub else "", round(float(np.mean(ctl)), 4) if sub else ""])

    for thr in thrs:
        # does the product see the storm when NUS says it is already heavy at the box?
        add(f"{what} within 15 km of Changi at onset", "all", 0, thr, ev, lambda e: (0.0, 0.0), "0")
        for L in (30, 60):
            up = lambda e, L=L: (-float(e["ve_kmh"]) * L / 60, -float(e["vn_kmh"]) * L / 60)
            for grp in ("all", "land", "sea", "in_place"):
                sub = [e for e in ev if grp == "all" or e[f"class_{L}"] == grp]
                add(f"{what} within 15 km of the upstream point", grp, L, thr, sub, up, str(-L))
    with open(REPO / "outputs/results" / ("himawari_visibility_ir.csv" if ir else "himawari_visibility.csv"), "w", newline="") as f:
        csv.writer(f).writerows(rows)
    for r in rows:
        print(r)
    # placement check: how often is the field over the first threshold at onset, minus the same for control scans, per pixel
    comp = np.mean([rain[e["k"], "0"] >= thrs[0] for e in ev], axis=0) - np.mean([rain[e["k"], "control"] >= thrs[0] for e in ev], axis=0)
    i, j = np.unravel_index(np.argmax(comp), comp.shape)
    dist = np.hypot(east, north)
    print(f"{len(ev)} events with all four scans. Extra frequency at onset peaks {east[i, j]:+.0f} km east, {north[i, j]:+.0f} km north of Changi "
          f"({comp[i, j]:.2f}); mean within 15 km {comp[dist <= 15].mean():.2f}, 15 to 40 km {comp[(dist > 15) & (dist <= 40)].mean():.2f}, "
          f"beyond 80 km {comp[dist > 80].mean():.2f}")

if __name__ == "__main__":
    # self-check: the sub-satellite point is the grid centre, and Singapore is west of it and just north of the equator
    li, co = pixel(0.0, 140.7)
    assert abs(li - 2749.5) < 1e-6 and abs(co - 2749.5) < 1e-6, (li, co)
    li, co = pixel(LAT0, LON0)
    assert 2650 < li < 2749 and 700 < co < 1100, (li, co)
    {"fetch": fetch, "check": check}[sys.argv[1]](ir=sys.argv[2:] == ["ir"])
