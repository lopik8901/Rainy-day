# Reproduce (Phases 0 to 6)

Run from the repo root in PowerShell. Data goes to `%USERPROFILE%\rainy-day-data\`
(override with the `RAINY_DATA_DIR` environment variable).

## Environment

```powershell
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install cython setuptools wheel
.\.venv\Scripts\python -m pip install --no-build-isolation pysteps
.\.venv\Scripts\python -m pip install opencv-python-headless "jsonschema<4.18"
```

pysteps has no Windows wheel, so the third line compiles it and needs the Visual Studio
C++ Build Tools. Exact versions are pinned in `requirements.txt`.

## Data

NUS zip: see `README.md` (Zenodo record 19642566, `raw\5min_SG.zip`).

SEVIR (public bucket, no account needed), into `rainy-day-data\sevir\`:

```powershell
$b = "https://sevir.s3.us-west-2.amazonaws.com"; $d = "$env:USERPROFILE\rainy-day-data\sevir"
curl.exe --fail -C - -o "$d\CATALOG.csv" "$b/CATALOG.csv"
curl.exe --fail -C - -o "$d\SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5" "$b/data/vil/2019/SEVIR_VIL_STORMEVENTS_2019_0701_1231.h5"
curl.exe --fail -C - -o "$d\SEVIR_VIL_STORMEVENTS_2017_0101_0630.h5" "$b/data/vil/2017/SEVIR_VIL_STORMEVENTS_2017_0101_0630.h5"
```

## Convert and score

```powershell
.\.venv\Scripts\python scripts\prep_nus.py
.\.venv\Scripts\python scripts\prep_sevir.py
.\.venv\Scripts\python scripts\baselines.py sevir
.\.venv\Scripts\python scripts\baselines.py nus
```

`prep_nus.py` is resumable (it skips days already converted). Outputs:
`outputs\results\baselines_<dataset>.csv` and `outputs\fig_baselines_<dataset>.png`.

## Phase 4: SimVP on SEVIR

Also download `data/vil/2017/SEVIR_VIL_STORMEVENTS_2017_0701_1231.h5` (4.95 GB) from the same
bucket into `sevir\`, then rerun `prep_sevir.py` (it rebuilds the train / validation / test index).

```
.\.venv\Scripts\python scripts\prep_sevir.py
.\.venv\Scripts\python scripts\train.py overfit
.\.venv\Scripts\python scripts\train.py bench
.\.venv\Scripts\python scripts\train.py train 12
.\.venv\Scripts\python scripts\baselines.py sevir --simvp
```

- `overfit` takes a few minutes and must end with a loss below persistence.
- `train 12` took 2 h 9 min on 6 CPU threads. If interrupted, the same command resumes from the
  last finished epoch (checkpoints in `ckpt\simvp_sevir\` under the data folder).
- The last command writes `outputs\results\scores_sevir.csv`, `outputs\fig_scores_sevir.png`
  and `outputs\fig_examples_scores_sevir.png`.
- If a run dies with "An Application Control policy has blocked this file", run it again.

## Phase 5: Changi analysis (NUS data) and controller-style figures

```
.\.venv\Scripts\python scripts\changi.py events
.\.venv\Scripts\python scripts\changi.py skill
.\.venv\Scripts\python scripts\changi.py figure
```

- `events` (about 1 minute) writes `results\changi_events.csv`, `results\changi_5a_summary.csv`, `fig_5a_breakdown.png`.
- `skill` (about 20 minutes) writes `results\changi_skill.csv`, `fig_changi_skill.png`.
- `.\.venv\Scripts\python scripts\changi.py figure_us` (needs the Phase 4 checkpoint) writes
  `fig_controller_view_us_sevir.png` and `results\controller_us_skill.csv`.
- `figure` writes `fig_controller_view_land_arrival.png`, `fig_controller_view_sea_arrival.png`,
  `results\controller_examples.csv`. It needs the two files from the steps before.

## Phase 6: timings

```
.\.venv\Scripts\python scripts\train.py bench
.\.venv\Scripts\python scripts\train.py bench 64 112 16
.\.venv\Scripts\python scripts\train.py bench 384 384 1
.\.venv\Scripts\python scripts\train.py bench 384 384 2
```

The arithmetic built on these is in `results\resource_estimate.csv`.

## NEA radar experiment (needs the collector's archive in `rainy-day-data\nea\radar`)

```
.\.venv\Scripts\python scripts\prep_nea.py
.\.venv\Scripts\python scripts\train.py train 10 nea sevir
.\.venv\Scripts\python scripts\baselines.py nea --simvp=sevir,nea
```

- `prep_nea.py` takes about 20 minutes. Its sample counts grow as the collector adds frames, so
  a rerun will not reproduce the 1 Dec numbers exactly.
- The training line fine-tunes from `ckpt\simvp_sevir\best.pt` (82 minutes on 1 Dec).
- The last line writes `results\scores_nea.csv`, `fig_scores_nea.png`, `fig_examples_scores_nea.png`.

Data-stretching test (extra 240 km patches, flips, weighted loss; about 2 h 45 min of training):

```powershell
.\.venv\Scripts\python scripts\prep_nea.py crops
.\.venv\Scripts\python scripts\train.py train 6 nea_aug sevir
.\.venv\Scripts\python scripts\baselines.py nea --simvp=sevir,nea,nea_aug
```

## Satellite check (needs `results\changi_events.csv` from Phase 5)

```
.\.venv\Scripts\python scripts\himawari.py fetch
.\.venv\Scripts\python scripts\himawari.py check
```

`fetch` downloads about 460 scans of 2.3 MB from NOAA's public bucket and keeps only a 1 MB file of
crops. `check` writes `results\himawari_visibility.csv`.

