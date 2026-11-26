# NUS radar-gauge rainfall dataset: usability check

Checked 2026-11-26. Dataset: Zenodo record 19642566, file `5min_SG.zip`.
Everything below was read from the files by `scripts/inspect_nus.py`; the raw
log is `outputs/nus_inspect_log.txt`.

## Verdict

**The dataset is clean and complete, but it covers Singapore's land only, so it
cannot show storms approaching Changi from the sea or from Johor.** It is
usable for testing methods on rain that is already over the island, not as the
main training set for an approach-to-airport nowcast.

- **Extent is not wide enough.** The grid stops 11 km east and 12 km north of
  Changi, and every sea pixel inside the box is masked. In practice the only
  direction with a long view is west (43 km of land). A storm coming off the
  South China Sea or the Johor Strait appears only when it reaches the coast.
  As an illustration, a cell moving at 30 km/h covers 11 km in about 22
  minutes; cell speed is my assumption, not something measured here.
- **Matching to NEA's live radar is possible but lossy** (see the last
  section). The bigger issue is that the live radar sees a much wider area than
  this dataset does, so a model trained here could not use that wider view.
- **Surprises:** land-only mask, no metadata in the files, and fields that
  look much smoother than 100 m. Details below.

## Download

| Item | Observed |
|---|---|
| Source link | `https://zenodo.org/api/records/19642566/files/5min_SG.zip/content` (from the Zenodo API) |
| Size | 10,087,581,305 bytes |
| MD5 | `5d97d0700c23d028fa6e6977485359f7`, matches Zenodo and the brief |
| Location | `%USERPROFILE%\rainy-day-data\raw\` (outside the OneDrive-synced repo) |
| Licence on record | CC BY 4.0 |

## Files

- 1,827 files in one folder, named `5min_SG/SG_rainfall_5min_YYYY-MM-DD.nc`.
- One file per day, 2020-01-01 to 2024-12-31. **No missing days**
  (366 + 365 + 365 + 365 + 366).
- File size ranges from 2.8 MB (dry day) to 60.8 MB (2021-01-10). Seven files
  share the minimum size of 2,763,486 bytes; the one I opened (2020-03-01) is
  completely dry.

## Structure

| Item | Observed |
|---|---|
| Format | NetCDF-4 (HDF5), written with netCDF 4.8.1 |
| Dimensions | `time` 288, `lat` 311, `lon` 532 |
| Variable | `rainfall(time, lat, lon)`, float32 |
| Fill value | NaN |
| Compression | zlib level 4 with shuffle, chunks (96, 104, 178) |
| Units attribute | **none** |
| Global attributes | **none** |
| CRS attribute | **none** |

The files carry no units, no long name, no CRS and no time zone. "mm per
5 minutes" and "UTC+8" come from the Zenodo description, not from the files.

## Grid and extent

- **Plain lat/lon grid**, not SVY21. Coordinates are 1-D and evenly spaced.
- Pixel size: 0.000904 degrees latitude (100.0 m) by 0.000909 degrees
  longitude (101.2 m). The 100 m claim holds for the grid spacing.
- Latitude runs north to south (row 0 is the north edge).
- Bounding box (outer pixel edges): **1.1892 N to 1.4704 N, 103.6050 E to
  104.0888 E**, which is 31.1 km north-south by 53.8 km east-west.
- The grid is identical in all six sampled days.

Reach from Changi Airport (1.36 N, 103.99 E):

| Direction | Distance to edge of box | What is actually there |
|---|---|---|
| North | 12.2 km | Mostly masked (Johor Strait); Johor itself is outside |
| South | 18.9 km | Mostly masked sea; Batam is outside |
| East | 11.0 km | Changi coast, then Tekong, then masked sea |
| West | 42.8 km | Land across the whole island |

**Sea is masked out.** 56.75% of pixels are NaN, and the NaN mask is the same
at every time step and in every sampled day. Only 43.25% of the box (about
72,000 land pixels) ever has data. The mask also removes inland reservoirs and
does not include Johor or Batam at all. See `nus_extent_context.png`.

## Time axis

- 288 steps per day in all sampled days, at 0, 5, ..., 1435 minutes, with
  units `minutes since <that day> 00:00:00`. No gaps within a day.
- No frame is entirely NaN in the 6 sampled days or in the 30 days of
  April 2022.
- **Time zone is consistent with UTC+8, not proven.** The files do not state
  it. Rain summed over April 2022 peaks at file-hours 14 to 18, which matches
  Singapore's afternoon thunderstorm peak in local time; in UTC that peak would
  sit near 06 to 10.
- Not determined: whether a timestamp marks the start or the end of its
  5-minute accumulation.

## Values

| Day | Why sampled | Max (mm/5 min) | Dry share of land pixels |
|---|---|---|---|
| 2020-01-01 | first day | 6.5 | 99.89% |
| 2020-03-01 | smallest file | 0.0 | 100% |
| 2021-01-10 | largest file | 7.8 | 3.96% |
| 2022-07-15 | arbitrary | 13.1 | 97.99% |
| 2023-11-30 | largest inter-monsoon file | 32.3 | 66.07% |
| 2024-12-31 | last day | 15.5 | 84.07% |

- No negative values. Dry pixels are exact zeros.
- Wet pixels include values that round to 0.00000, so a "rain / no rain"
  threshold will be needed rather than testing `> 0`.
- 32.3 mm in 5 minutes equals 387 mm/h, which is extreme. I did not check
  whether it is a real cell or an artefact.

## Size

- One day uncompressed as float32: **190.6 MB**.
- All 1,827 days uncompressed: **about 348 GB**. Over half of that is NaN, so
  storing land pixels only, or keeping compression, cuts it sharply.
- Extracted `.nc` files (still compressed internally): 13.7 GB in total.

## Plots

- `nus_extent_context.png`: the box in a wider frame with 10, 20 and 40 km
  rings around Changi. Town markers are approximate, for orientation only.
- `nus_storm_2023-11-30_1535.png`: a convective cell over the south of the
  island.
- `nus_rainiest_2021-01-10_0030.png`: widespread monsoon rain.

No coastline file was used; the land mask in the data draws the coast itself.

## Anything wrong or surprising

1. **Land only.** The title says "over Singapore"; in the files that means
   land pixels only. This is the main limit for an aviation use case.
2. **Smoother than 100 m.** The rain fields show broad blobs, bullseyes and
   straight polygon-like edges, which look like gauge interpolation and
   upsampling. The real detail is coarser than the 100 m grid. This is a
   visual impression from two frames, not a measured resolution.
3. **No metadata** in the files (units, CRS, time zone), as listed above.
4. **Rainfall, not reflectivity.** It is a gauge-adjusted accumulation, a
   different quantity from what a radar image shows.
5. **Tooling:** on this machine Windows Application Control blocks the
   `netCDF4` library's DLL. The script reads the files with `h5netcdf`/`h5py`
   through xarray instead, which adds those two small packages.

## Matching to NEA's live 290 m colour-coded radar

I have not looked at the NEA images yet, so this lists what would be needed,
not what I verified.

1. **Decode colours to numbers.** Map each legend colour to a rain-rate or
   reflectivity class. The result is a handful of bins, not a continuous value.
2. **Put both in the same quantity.** Multiply NUS values by 12 to get mm/h,
   then bin them into the NEA classes (or convert NEA classes to mm/h
   midpoints). Either way the comparison is at class level.
3. **Georeference the NEA image.** Its corner coordinates and projection must
   be found and checked against a known coastline.
4. **Regrid.** Average NUS 100 m pixels in roughly 3 by 3 blocks to reach
   290 m, on the NEA grid.
5. **Mask.** Apply the NUS land mask to the NEA image for any like-for-like
   comparison, which throws away the sea and Johor part of the live picture.
6. **Align time.** Confirm NEA timestamps are local time and whether they are
   instantaneous scans, since NUS values are 5-minute totals.

Even with all six done, the two sources differ in kind: one is gauge-corrected
rain on land, the other is a raw radar picture over a wider area. A historical
archive of the radar images themselves would match the live feed far more
directly; whether one exists is not something I checked.

## Not checked

- Only 6 days were opened in full, plus April 2022 for the daily cycle. Grid,
  mask and 288-step claims are confirmed for those days, not all 1,827.
- The hourly file was not downloaded, as instructed.
- No comparison against rain gauges or any other source.
