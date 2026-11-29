# Progress

Last updated: 2026-11-29 13:50 SGT

**Scope of this pass:** Phases 0 to 3 only (environment, US data snippet, common format,
baselines), as asked on 29 Nov. All four are done. SimVP (Phase 4), the Singapore analysis
(Phase 5) and the resource verdict (Phase 6) are not started.

## Status

| Phase | State |
|---|---|
| 0 Environment | Done |
| 1 US data (SEVIR) | Done: 5.3 GB, 719 usable events, 2,157 samples |
| 2 Common format | Done for both datasets |
| 3 Baselines | Done: scored on both test splits |
| 4 to 7 | Not started (out of scope for this pass) |

Disk used by this job: 5.8 GB of the 20 GB budget (5.0 GB SEVIR raw, 0.8 GB converted).

## Headline results (small-scale, downsampled, CPU-only; they rank methods, they are not final skill)

CSI, cell by cell, test splits. P = persistence, L = Lucas-Kanade extrapolation.

| Dataset, threshold | 15 min P / L | 30 min P / L | 60 min P / L |
|---|---|---|---|
| SEVIR, VIL >= 74 (4 km cells, 1,578 samples) | 0.60 / 0.72 | 0.46 / 0.58 | 0.31 / 0.44 |
| SEVIR, VIL >= 133 | 0.34 / 0.49 | 0.19 / 0.32 | 0.11 / 0.17 |
| NUS, >= 10 mm/h (500 m cells, land only, 2,335 samples) | 0.28 / 0.30 | 0.15 / 0.16 | 0.06 / 0.06 |
| NUS, >= 30 mm/h | 0.17 / 0.18 | 0.05 / 0.05 | 0.01 / 0.01 |

- **On wide-area US radar, optical flow clearly beats persistence** at every lead time and threshold.
- **On land-only NUS data, optical flow is no better than persistence** (within 0.02 CSI everywhere,
  slightly worse at 60 minutes for light rain). This is a negative result and is reported as such.
- **Heavy rain on NUS is barely predictable beyond 15 to 20 minutes by either baseline.**
- **Unknown inflow:** the share of land cells whose forecast depends on unobserved cells
  (sea or outside the box) is 4% at 5 min, 16% at 30 min and 25% at 60 min on NUS, against
  2%, 7% and 12% on SEVIR. Those cells are forecast as dry.
- Why optical flow does not help on NUS is NOT established. Candidates, untested: the small
  land-only domain, the smooth gauge-merged fields, storms that grow and decay in place.

All numbers: `outputs/results/baselines_sevir.csv`, `baselines_nus.csv` (CSI, POD, FAR, FSS at
four window sizes, per 5-minute lead). Figures: `outputs/fig_baselines_sevir.png`, `fig_baselines_nus.png`.

## Phases 1 to 3: what was done

- **SEVIR download:** `SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5` (3.91 GB, test) and
  `SEVIR_VIL_STORMEVENTS_2017_0101_0630.h5` (1.39 GB, train) plus `CATALOG.csv`. Byte sizes match
  the bucket; every event was read end to end. S3 gives no simple checksum for multipart files.
- **SEVIR conversion:** 734 events, 15 dropped for missing data, 719 kept. 384x384 at 1 km to
  96x96 at 4 km by block mean, stored as uint8. Three samples per event. Train 579 samples
  (13 Jun to 1 Jul 2017), test 1,578 samples (1 Jul to 27 Sep 2019). No validation split yet.
- **NUS conversion:** all 1,827 days, 100 m to 500 m by 5x5 block mean over land pixels, x12 to
  mm/h, 64x112 grid, 2,845 valid land cells (39.7%). The land mask is identical on every day.
- **NUS samples:** a 25-frame window is kept if some frame has at least 5% of land cells at
  1 mm/h or more; one start per hour; windows never cross midnight. Train 5,996 (2020-2022,
  839 days), validation 2,277 (2023, 285 days), test 2,335 (2024, 307 days).
- **Baselines:** pysteps Lucas-Kanade on the last 4 input frames (in dB for NUS), semi-Lagrangian
  extrapolation for 12 steps. No fallbacks to zero motion were needed.
- **NaN handling:** masked cells are "no observation" for motion estimation. For extrapolation
  the rain field and the validity mask are advected separately and divided, and a cell is
  "unknown" when under half of what arrives came from observed cells.
- **Thresholds:** NUS 1, 10, 30 mm/h (16.3%, 3.3%, 0.7% of land cells in test targets).
  SEVIR VIL 16, 74, 133 (24.4%, 12.3%, 3.8%). These are provisional, not yet tied to an
  "adverse weather" definition.

## Correction made during this pass

The first NUS run advected a field containing NaNs. Interpolation then turned every cell next
to the coast into "unknown" even with no motion (13% of land cells at 5 minutes), which
unfairly lowered the optical-flow scores. Fixed as described under NaN handling and rerun.
SEVIR numbers were unchanged by the fix. The numbers above are from the corrected run.

## Assumptions, and what changes if they are wrong

- **NUS units are mm per 5 minutes.** If they were mm/h already, every NUS threshold here is
  12 times too high in effect and the heavy-rain rows would describe much rarer events.
- **NUS time is UTC+8.** Not used in Phases 0 to 3; it matters for the time-of-day analysis in Phase 5.
- **Block averaging** lowers peak values, so thresholds are specific to these grids.

## Verified / not checked

- Verified: file sizes, full read of all source data, constant land mask, split by time with no
  overlap, scoring self-check (perfect forecast gives hits only, masked cells ignored),
  Lucas-Kanade recovers a known shift.
- Not checked: Lucas-Kanade parameters (defaults used), sensitivity to the rainy-sample rule,
  statistical uncertainty of the scores, example forecast images, SEVIR at full resolution.

## Phase 0: environment (verified)

| Item | Value |
|---|---|
| CPU | AMD Ryzen AI 7 350, 8 cores / 16 threads |
| RAM | 23.2 GB |
| GPU | AMD Radeon 860M integrated. No NVIDIA GPU, so no CUDA |
| Free disk at start | 480.7 GB |
| Python | 3.11.5 |
| PyTorch | 2.15.0+cpu, `cuda.is_available()` False. Conv forward + backward on 8x16x64x64 ran in 0.10 s |
| pysteps | 1.21.5, built locally (no Windows wheel exists). Lucas-Kanade recovered a known 3 px/step shift exactly |
| NEA collector | Healthy at 13:17: last run result 0, latest frame 13:15, 34,020 + 25,155 frames |

## Decisions and why

- **pysteps install:** `pip install pysteps` failed (no wheel, build needs Cython). Second approach
  worked: install Cython, then build with `--no-build-isolation` using the VS 2022 Build Tools
  already on the machine.
- **jsonschema pinned below 4.18:** newer versions need `rpds`, whose DLL Windows Smart App
  Control blocks. The older version is pure Python.
- **pandas disabled inside our scripts:** Smart App Control began blocking a pandas DLL today
  (it loaded on 26 Nov). pysteps only uses pandas for cell tracking, which we do not use, so
  `scripts/common.py` tells Python to treat pandas as absent. Side effect: xarray no longer
  imports, so new scripts read NetCDF with h5py directly. `scripts/inspect_nus.py` will not
  run until pandas loads again.
- **SEVIR source:** option 1, the public AWS bucket `s3://sevir` (us-west-2), VIL only.
  The Earthformer download script is a thin wrapper that fetches the whole dataset, so I listed
  the bucket myself. VIL is 14 files, 147 GB in total. Taken: one test-period file and the
  smallest training file (5.3 GB together). A validation file (about 6 GB, 2018) is deferred
  until model training needs it.
- **SEVIR unit:** kept in the dataset's 0-255 VIL pixel scale, not converted to mm/h. There is
  no validated VIL-to-rain-rate relation, so the brief's "consistent unit" is met for layout
  only. Thresholds are per dataset.
- **Sample length:** 13 input frames and 12 output frames (the SEVIR benchmark task) for both
  datasets.
- **Data location:** `C:\Users\Darren\rainy-day-data\` (`sevir\`, `proc\`), outside OneDrive,
  next to the NUS zip.

## Problems

- **Smart App Control is unpredictable.** It blocks unsigned DLLs by cloud reputation and its
  verdicts changed between 26 and 29 Nov. Any compiled package (numpy, torch, OpenCV, the
  locally built pysteps) could be blocked later. Nothing in this project changes that setting.
- The virtual environment lives in the OneDrive-synced repo and is now about 1.5 GB larger
  (PyTorch, SciPy, OpenCV).

## Next step

Phase 4: port SimVP, overfit a few sequences, train the smallest useful configuration on SEVIR.
It needs a validation file (about 6 GB, 2018) and probably the second 2017 file (4.95 GB) for
enough training data; both fit the disk budget.
