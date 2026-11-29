# Progress

Last updated: 2026-11-29 16:45 SGT

**Scope so far:** Phases 0 to 4 are done (environment, US data snippet, common format,
baselines, SimVP on the US snippet). The Singapore analysis (Phase 5) and the resource
verdict (Phase 6) are not started.

## Status

| Phase | State |
|---|---|
| 0 Environment | Done |
| 1 US data (SEVIR) | Done: 10.3 GB, 1,400 usable events, 4,200 samples |
| 2 Common format | Done for both datasets |
| 3 Baselines | Done: scored on both test splits |
| 4 SimVP | Done on SEVIR: trained 12 epochs on CPU, scored on the same test set as the baselines |
| 5 to 7 | Not started |

## Phase 4 result: SimVP on SEVIR (small model, 4 km cells, CPU-only, one run, one seed)

CSI, cell by cell, 1,578 test samples (Jul to Sep 2019). P = persistence, L = Lucas-Kanade
extrapolation, S = SimVP.

| Threshold | 15 min P / L / S | 30 min P / L / S | 60 min P / L / S |
|---|---|---|---|
| VIL >= 16 | 0.72 / 0.79 / 0.81 | 0.59 / 0.68 / 0.75 | 0.45 / 0.55 / 0.65 |
| VIL >= 74 | 0.60 / 0.72 / 0.74 | 0.46 / 0.58 / 0.65 | 0.31 / 0.44 / 0.53 |
| VIL >= 133 | 0.34 / 0.49 / 0.51 | 0.19 / 0.32 / 0.37 | 0.11 / 0.17 / 0.22 |

- **SimVP beats optical-flow extrapolation on CSI at every threshold at 15, 30 and 60 minutes.**
  The margin is small at 15 minutes (0.01 to 0.02) and grows to 0.05 to 0.10 at 60 minutes.
  FSS at a 4-cell window agrees (for VIL >= 74 at 60 min: 0.59 / 0.74 / 0.80).
- **Caveat, heavy cells:** at VIL >= 133 SimVP detects slightly fewer heavy cells than
  extrapolation (POD at 30 min 0.43 against 0.45, at 60 min 0.26 against 0.27). Its CSI lead
  there comes from far fewer false alarms (FAR at 60 min 0.42 against 0.67).
- **Caveat, blur:** the example figure shows SimVP forecasts are smooth: small intense cores are
  smeared and peak values drop, more so at 60 minutes. This is expected from a mean-squared-error
  loss. It did not predict the new cells that appeared in the examples either.
- No uncertainty estimate: one training run, one seed, no confidence intervals on the scores.

**Training measurements (this laptop, 6 CPU threads, batch 16, 96x96, 4.81 M parameters):**
- 3.84 to 4.55 s per step (median 4.16), 9.9 to 11.7 min per epoch, 12 epochs in 2 h 9 min.
- Peak RAM 6.0 GB. Checkpoints 74 MB.
- Validation MSE (pixel/255): 0.0144 after epoch 0, best 0.00662 at epoch 8, 0.00672 at the end.
  Training MSE kept falling (0.0043), so the model was starting to overfit; the epoch-8
  checkpoint is the one scored.

**What was done:**
- SimVP gSTA ported from OpenSTL into `scripts/simvp.py` (Apache-2.0 notice kept, licence in
  `scripts/LICENSE-OpenSTL`). No OpenSTL or timm install.
- Overfit test passed: 8 sequences, 300 steps, MSE 0.1166 to 0.0020, below persistence (0.0209)
  on the same sequences.
- A third SEVIR file (4.95 GB, July to December 2017) was added. Splits by time:
  train 2,403 samples (13 Jun to 30 Sep 2017), validation 219 (1 Oct to 23 Dec 2017),
  test 1,578 (1 Jul to 27 Sep 2019, unchanged).
- Configuration: hid_S 32, hid_T 128, 4 + 4 layers, Adam, one-cycle learning rate up to 1e-3,
  MSE loss, seed 0. Chosen once as "small"; nothing was tuned.

Files: `outputs/results/scores_sevir.csv` (all methods, all leads, CSI/POD/FAR/FSS),
`outputs/results/train_log_simvp_sevir.csv`, `outputs/fig_scores_sevir.png`,
`outputs/fig_examples_scores_sevir.png`.

Not checked in Phase 4: other model sizes or seeds, longer training, a loss that weights heavy
rain, full 1 km resolution, SimVP on NUS data (not trained there at all).

Disk used by this job: 10.8 GB of the 20 GB budget (9.6 GB SEVIR raw, 1.1 GB converted, 0.07 GB checkpoints).

## Baseline results, Phases 1 to 3 (small-scale, downsampled, CPU-only; they rank methods, they are not final skill)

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
  statistical uncertainty of the scores, example forecast images for NUS, SEVIR at full resolution.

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
  verdicts changed between 26 and 29 Nov. On 29 Nov 16:25 it blocked a pysteps file for one run,
  then allowed the same file a minute later; the run was simply repeated. Any compiled package (numpy, torch, OpenCV, the
  locally built pysteps) could be blocked later. Nothing in this project changes that setting.
- The virtual environment lives in the OneDrive-synced repo and is now about 1.5 GB larger
  (PyTorch, SciPy, OpenCV).

## Next step

Phase 5 (Singapore analysis: is land-only NUS data enough around Changi) and Phase 6 (laptop
or lab GPU). Both wait for a go-ahead.
