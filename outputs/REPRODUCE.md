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

## Next experiments on a GPU machine (built 4 Dec, NOT RUN YET)

Four techniques from the literature search, each a run name for `train.py` (see its header for
what every option does). The code uses a CUDA GPU automatically when PyTorch can see one.

**1. Move the data.** It is not in git. Copy these from the laptop's `%USERPROFILE%\rainy-day-data`
(about 1.7 GB), keeping the folder layout, and point `RAINY_DATA_DIR` at the copy:

```
proc/nea/      frames.npy, index.csv, meta.npz, crops240.npy, crops240.csv
proc/sevir/    the three .npy files and index.csv
ckpt/simvp_sevir/best.pt, ckpt/simvp_nea/best.pt, ckpt/simvp_nea_aug/best.pt
```

**2. Install.** `requirements.txt` pins the laptop's CPU-only PyTorch, so install the rest from it
and PyTorch separately (pick the CUDA build for the machine at pytorch.org):

```
python -m venv .venv            (Python 3.11)
grep -v "^torch" requirements.txt > req-gpu.txt
.venv/bin/pip install -r req-gpu.txt
.venv/bin/pip install torch
export RAINY_DATA_DIR=/path/to/rainy-day-data
.venv/bin/python scripts/train.py check       must end with "all variants ran one step on cuda"
```

On Windows use `.venv\Scripts\python`, `$env:RAINY_DATA_DIR = "..."` and
`Select-String -NotMatch "^torch" requirements.txt | % Line > req-gpu.txt`.

**3. Train** (each resumes if interrupted; epochs are the ones used on the laptop, not tuned):

```
python scripts/train.py train 10 nea_freeze sevir          partial freeze, plain NEA data
python scripts/train.py train 6 nea_aug_cap sevir          gentler loss weights, against the light-rain over-forecast
python scripts/train.py train 10 nea_corr                  small corrector on top of optical flow
python scripts/train.py train 20 sevir_facl                FACL loss: the US model must be retrained first...
python scripts/train.py train 10 nea_facl sevir_facl       ...then fine-tuned on NEA with the same loss
```

Options combine, e.g. `nea_aug_cap_freeze sevir` or `nea_aug_corr`. The first `corr` run spends
some minutes computing optical-flow forecasts on the CPU (cached in `proc/nea/lk_*.npy`).

**4. Score** everything on the unchanged NEA test set (old runs included for comparison):

```
python scripts/baselines.py nea --simvp=sevir,nea,nea_aug,nea_freeze,nea_aug_cap,nea_corr,sevir_facl,nea_facl
```

Bring back `outputs/results/scores_nea.csv`, `outputs/results/train_log_simvp_*.csv`, the two
`outputs/fig_*scores_nea.png` figures and the new `ckpt/simvp_*/best.pt` files.

What is and is not verified: `train.py check` passes on the laptop CPU (one step per variant;
frozen layers stay fixed; the untrained corrector equals optical flow; the FACL terms are 0 for
identical fields), and the earlier scores still reproduce exactly. No variant has been trained,
nothing has run on a GPU, and nothing has run on Linux. Choices that are guesses: the capped
weights (1 / 1.5 / 2 / 3 / 5), which layers are frozen (first encoder layer, last decoder layer,
readout), the corrector size (1.15 M parameters) and FACL alpha 0.1. FACL follows the paper's
equations with a linear schedule; the paper does not give the schedule formula. The corrector is
my own small design in the spirit of CorrectCast, without that paper's water-vapour input.
A facl run keeps its last epoch as "best", because choosing by MSE would favour blur.

## Satellite check (needs `results\changi_events.csv` from Phase 5)

```
.\.venv\Scripts\python scripts\himawari.py fetch
.\.venv\Scripts\python scripts\himawari.py check
```

`fetch` downloads about 460 scans of 2.3 MB from NOAA's public bucket and keeps only a 1 MB file of
crops. `check` writes `results\himawari_visibility.csv`.

