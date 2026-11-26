"""Inspect the NUS 5-min rainfall zip. Usage: python -I scripts/inspect_nus.py <zip> <sample_dir> <out_dir>

Reads with h5netcdf (netCDF4's DLL is blocked by Windows Application Control on this machine).
"""
import collections
import datetime as dt
import io
import os
import re
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ZIP, SAMPLE, OUT = sys.argv[1:4]
CHANGI = (1.36, 103.99)  # lat, lon, from the task brief
KM_LAT = 110.57  # km per degree latitude near 1.3 N
KM_LON = 111.32 * np.cos(np.radians(1.33))

os.makedirs(SAMPLE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
z = zipfile.ZipFile(ZIP)
members = {m.filename: m for m in z.infolist() if m.filename.endswith(".nc")}

# --- file naming and missing days ---
pat = re.compile(r"^5min_SG/SG_rainfall_5min_(\d{4}-\d{2}-\d{2})\.nc$")
by_date = {}
for name, m in members.items():
    g = pat.match(name)
    assert g, f"unexpected file name {name}"
    by_date[dt.date.fromisoformat(g.group(1))] = m
want = [dt.date(2020, 1, 1) + dt.timedelta(d) for d in range((dt.date(2025, 1, 1) - dt.date(2020, 1, 1)).days)]
missing = [d for d in want if d not in by_date]
print(f"files: {len(members)}  expected days 2020-2024: {len(want)}  missing: {missing or 'none'}")
print("files per year:", dict(collections.Counter(d.year for d in by_date)))
sizes = collections.Counter(m.file_size for m in members.values())
print("most common file sizes (bytes, count):", sizes.most_common(3))
print(f"zip: {sum(m.compress_size for m in members.values())/1e9:.2f} GB compressed, "
      f"{sum(m.file_size for m in members.values())/1e9:.2f} GB as .nc files")


def open_day(d, extract=False):
    m = by_date[d]
    if extract:  # write under a fixed basename, never the member's own path
        p = os.path.join(SAMPLE, f"SG_rainfall_5min_{d}.nc")
        if not os.path.exists(p):
            with open(p, "wb") as f:
                f.write(z.read(m))
        return xr.open_dataset(p, engine="h5netcdf", decode_times=False, mask_and_scale=False)
    return xr.open_dataset(io.BytesIO(z.read(m)), engine="h5netcdf", decode_times=False, mask_and_scale=False)


# --- sample days: rainiest, driest, biggest inter-monsoon (thunderstorm season) day, plus spread ---
biggest = max(by_date, key=lambda d: by_date[d].file_size)
smallest = min(by_date, key=lambda d: by_date[d].file_size)
storm = max((d for d in by_date if d.month in (4, 5, 10, 11)), key=lambda d: by_date[d].file_size)
days = sorted({biggest, smallest, storm, dt.date(2020, 1, 1), dt.date(2022, 7, 15), dt.date(2024, 12, 31)})

ref = None
masks = []
for d in days:
    ds = open_day(d, extract=True)
    r = ds["rainfall"].values
    nan = np.isnan(r)
    masks.append(nan.any(axis=0))
    t = ds["time"].values
    grid = (ds["lat"].values, ds["lon"].values)
    if ref is None:
        ref = grid
        print("\n== structure (first sample) ==")
        print(ds)
        print("global attrs:", ds.attrs)
        for n in ds.variables:
            e = ds[n].encoding
            print(f"  {n}: dtype={ds[n].dtype} attrs={ds[n].attrs} zlib={e.get('zlib')} level={e.get('complevel')} "
                  f"shuffle={e.get('shuffle')} chunks={e.get('chunksizes')}")
    same_grid = all(np.array_equal(a, b) for a, b in zip(grid, ref))
    valid = r[~nan]
    frames_all_nan = int(nan.all(axis=(1, 2)).sum())
    print(f"\n== {d}  ({by_date[d].file_size/1e6:.1f} MB on disk, {r.nbytes/1e6:.1f} MB in memory) ==")
    print(f"  shape={r.shape} same grid as first={same_grid} time units='{ds['time'].attrs.get('units')}'")
    print(f"  time: n={t.size} first={t[0]} last={t[-1]} all steps 5 min={bool((np.diff(t) == 5).all())}")
    print(f"  NaN share={nan.mean():.4%}  frames entirely NaN={frames_all_nan}  NaN mask constant in time={bool((nan == nan[0]).all())}")
    if valid.size:
        pos = valid[valid > 0]
        print(f"  min={valid.min():.4f} max={valid.max():.3f} negatives={int((valid < 0).sum())} zero share={np.mean(valid == 0):.2%}")
        if pos.size:
            print(f"  wet pixels: smallest={pos.min():.5f} median={np.median(pos):.3f} p99={np.percentile(pos, 99):.2f} "
                  f"distinct values={np.unique(pos).size}")

lat, lon = ref
dlat, dlon = np.abs(np.diff(lat)), np.abs(np.diff(lon))
print("\n== grid ==")
print(f"lat {lat[0]:.5f} -> {lat[-1]:.5f} ({lat.size} rows, step {dlat.mean():.6f} deg = {dlat.mean()*KM_LAT*1000:.1f} m, "
      f"uniform={bool(np.allclose(dlat, dlat.mean()))})")
print(f"lon {lon[0]:.5f} -> {lon[-1]:.5f} ({lon.size} cols, step {dlon.mean():.6f} deg = {dlon.mean()*KM_LON*1000:.1f} m, "
      f"uniform={bool(np.allclose(dlon, dlon.mean()))})")
# outer edges of the edge pixels, assuming coordinates are pixel centres
S, N = lat.min() - dlat.mean() / 2, lat.max() + dlat.mean() / 2
W, E = lon.min() - dlon.mean() / 2, lon.max() + dlon.mean() / 2
print(f"bounding box (pixel edges): S={S:.4f} N={N:.4f} W={W:.4f} E={E:.4f}")
print(f"size: {(N-S)*KM_LAT:.1f} km N-S x {(E-W)*KM_LON:.1f} km E-W")
print(f"reach from Changi {CHANGI}: north {(N-CHANGI[0])*KM_LAT:.1f} km, south {(CHANGI[0]-S)*KM_LAT:.1f} km, "
      f"east {(E-CHANGI[1])*KM_LON:.1f} km, west {(CHANGI[1]-W)*KM_LON:.1f} km")
day_bytes = 288 * lat.size * lon.size * 4
print(f"one day float32 in memory: {day_bytes/1e6:.1f} MB; 1827 days: {day_bytes*1827/1e9:.0f} GB")
print(f"pixels that are NaN at some time in any sample day: {np.any(masks, axis=0).mean():.4%}")

# --- time zone: Singapore's inter-monsoon rain peaks mid-afternoon local time (about 07 UTC) ---
tot = np.zeros(288)
bad_frames = 0
for d in (dt.date(2022, 4, 1) + dt.timedelta(i) for i in range(30)):
    r = open_day(d)["rainfall"].values
    bad_frames += int(np.isnan(r).all(axis=(1, 2)).sum())
    tot += np.nanmean(r, axis=(1, 2))
hourly = tot.reshape(24, 12).sum(axis=1)
print("\n== diurnal cycle, April 2022 (domain-mean mm summed per file-hour) ==")
print(" ".join(f"{h:02d}:{v:.1f}" for h, v in enumerate(hourly)))
print(f"peak file-hour: {int(hourly.argmax()):02d}; all-NaN frames in April 2022: {bad_frames}")

# --- plots ---
ext = [W, E, S, N]
towns = {"Johor Bahru": (1.4927, 103.7414), "Batam Centre": (1.13, 104.05), "Pasir Gudang": (1.47, 103.90)}


def frame(d):
    r = open_day(d, extract=True)["rainfall"].values
    i = int(np.nanmean(r, axis=(1, 2)).argmax())
    return r, i


def draw(ax, img, title, **kw):
    cm = plt.get_cmap(kw.pop("cmap", "viridis")).copy()
    cm.set_bad("lightgrey")  # NaN shows grey
    im = ax.imshow(np.ma.masked_invalid(img), extent=ext, origin="upper" if lat[0] > lat[-1] else "lower",
                   cmap=cm, aspect=KM_LAT / KM_LON, **kw)
    ax.plot([W, E, E, W, W], [S, S, N, N, S], "r-", lw=1.2, label="dataset bounding box")
    ax.plot(CHANGI[1], CHANGI[0], "r*", ms=14, mec="white", label="Changi Airport")
    ax.set(title=title, xlabel="longitude (deg E)", ylabel="latitude (deg N)")
    return im


for tag, d in (("rainiest", biggest), ("storm", storm)):
    r, i = frame(d)
    hhmm = f"{i*5//60:02d}:{i*5%60:02d}"
    fig, ax = plt.subplots(figsize=(11, 6.5))
    im = draw(ax, np.where(r[i] > 0, r[i], np.nan), f"{d} {hhmm} (file time) - 5-min rainfall, dry pixels grey", cmap="turbo")
    fig.colorbar(im, ax=ax, label="rainfall (mm per 5 min)", shrink=0.8)
    ax.legend(loc="lower left")
    fig.savefig(os.path.join(OUT, f"nus_{tag}_{d}_{hhmm.replace(':', '')}.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"plot: {tag} {d} step {i} ({hhmm})")

# context plot: daily total in a wider frame, with 10 km rings around Changi
r, _ = frame(storm)
fig, ax = plt.subplots(figsize=(10, 8))
total = np.where(np.isnan(r).all(axis=0), np.nan, np.nansum(r, axis=0))  # keep masked pixels masked
im = draw(ax, total, f"{storm} daily total in a wider frame (grey = masked, white = outside dataset)", cmap="Blues")
fig.colorbar(im, ax=ax, label="rainfall (mm per day)", shrink=0.7)
th = np.linspace(0, 2 * np.pi, 200)
for km in (10, 20, 40):
    ax.plot(CHANGI[1] + km / KM_LON * np.cos(th), CHANGI[0] + km / KM_LAT * np.sin(th), "k--", lw=0.7)
    ax.text(CHANGI[1], CHANGI[0] + km / KM_LAT, f"{km} km", ha="center", va="bottom", fontsize=8)
for name, (la, lo) in towns.items():  # approximate town positions, for orientation only
    ax.plot(lo, la, "k^", ms=6)
    ax.text(lo, la + 0.012, name, ha="center", fontsize=8)
ax.set(xlim=(103.45, 104.45), ylim=(0.95, 1.75))
ax.legend(loc="lower left")
fig.savefig(os.path.join(OUT, "nus_extent_context.png"), dpi=130, bbox_inches="tight")
print("plot: context")
