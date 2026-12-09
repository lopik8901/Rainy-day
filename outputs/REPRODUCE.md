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

## Next experiments on a GPU machine (built 4 Dec, run 7 Dec on an AMD GPU)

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

Added on 7 Dec, after the five runs above (FACL on the augmented data; with `facl` the intensity
weights are not used), and the scoring that produced the committed files:

```
python scripts/train.py train 6 nea_aug_facl sevir_facl
python scripts/baselines.py nea --simvp=sevir,nea,nea_aug,nea_freeze,nea_aug_cap,nea_corr,sevir_facl,nea_facl,nea_aug_facl
python scripts/baselines.py sevir --simvp=sevir,sevir_facl
```

Both score files now also hold benchmark-style rows (`lead_min = all`: `CSI_pool1`, `CSI_pool4`,
`CSI_pool16`, per threshold and their mean); see the header of `baselines.py`.

Added on 9 Dec (scope 0 to 15 minutes): three repeat runs with other seeds, a model trained on the
first 15 minutes only, and scoring with the blend (optical flow at 5 minutes, `nea_facl` after).
Settings are those of 7 Dec apart from the seed and `short`. The score file gains rows with
`lead_min = 0-15` (pooled CSI over the first three frames).

```
python scripts/train.py train 20 sevir_facl_s1
python scripts/train.py train 20 sevir_facl_s2
python scripts/train.py train 20 sevir_facl_s3
python scripts/train.py train 10 nea_facl_s1 sevir_facl_s1
python scripts/train.py train 10 nea_facl_s2 sevir_facl_s2
python scripts/train.py train 10 nea_facl_s3 sevir_facl_s3
python scripts/train.py train 20 sevir_facl_short
python scripts/train.py train 10 nea_facl_short sevir_facl_short
python scripts/baselines.py nea --simvp=sevir,nea,nea_aug,nea_freeze,nea_aug_cap,nea_corr,sevir_facl,nea_facl,nea_aug_facl,nea_facl_s1,nea_facl_s2,nea_facl_s3,nea_facl_short --blend=nea_facl
```

Measured on the AMD desktop, 9 Dec: `sevir_facl_s1` to `_s3` 16.1, 14.9 and 15.4 min;
`nea_facl_s1` to `_s3` 3.5 min each; `sevir_facl_short` 11.9; `nea_facl_short` 3.4; scoring 2.2.
About 75 minutes in all. The rows of the older models rescored identically to the 7 Dec file.

**Model files.** The `best.pt` of all 17 runs (18.4 MB each, the corrector 4.4 MB, 300 MB in all)
is committed in this repository as `checkpoints/simvp_<name>/best.pt`; no `last.pt` is included.
To use them on another computer, copy each to `<data root>/ckpt/simvp_<name>/best.pt`.

Bring back `outputs/results/scores_nea.csv`, `outputs/results/train_log_simvp_*.csv`, the two
`outputs/fig_*scores_nea.png` figures and the new `ckpt/simvp_*/best.pt` files.

**As run on 7 Dec: Windows 11 with an AMD Radeon RX 9070 XT.** An AMD card has no CUDA, but AMD's
ROCm build of PyTorch presents it as a CUDA device, so the code runs unchanged. Python 3.12 is
required by that build (3.11 will not work). The Radeon driver must be 26.2.2 or newer (26.11.2
was installed). From the repo root, with the data in `rainy-day-gpu-data\`:

```powershell
py -3.12 -m venv .venv
$b = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
.\.venv\Scripts\python -m pip install --no-cache-dir "$b/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" "$b/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl" "$b/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" "$b/rocm-7.2.1.tar.gz"
.\.venv\Scripts\python -m pip install --no-cache-dir "$b/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
Get-Content requirements.txt | Where-Object { $_ -notmatch '^(torch|pysteps)' } | Set-Content req-gpu.txt
.\.venv\Scripts\python -m pip install -r req-gpu.txt
$env:RAINY_DATA_DIR = "$PWD\rainy-day-gpu-data"
.\.venv\Scripts\python scripts\train.py check
```

- Source of the install lines: AMD's "PyTorch via PIP installation" page for Windows (ROCm 7.2.1).
- pysteps without a compiler: that machine had no C++ Build Tools, so pysteps 1.21.5 was taken
  prebuilt from conda-forge (`win-64/pysteps-1.21.5-py312h196c9fc_0.conda`, sha256
  `c0fee54dfcf194ef3c567baa94cc3ef53d98b524233cf230f34f75ae39342807`, checked against the conda-forge index). A `.conda` file is a zip holding `pkg-*.tar.zst`; its
  `Lib\site-packages\pysteps` and `pysteps-1.21.5.dist-info` folders were copied into
  `.venv\Lib\site-packages`. Both compiled modules load and Lucas-Kanade recovered a known
  3-cell shift (3.06). With Build Tools installed, the laptop's compile route works as well.
- `train.py bench` printed its result (0.23 s per step at batch 16, 4.5 GB peak GPU memory) and
  then did not exit; it was killed after about 80 minutes. It happened twice with `bench` and
  never with `check`, `overfit`, `train` or `baselines.py`. Cause not found. If a run has printed
  its last line and still holds the terminal, it is safe to stop.
- Measured times: `nea_freeze` 3.2 min, `nea_aug_cap` 7.0, `nea_corr` 10.4 (optical-flow step
  included), `sevir_facl` 16.0, `nea_facl` 3.6, scoring all eight checkpoints 1.7.

What is and is not verified: `train.py check` passes on the laptop CPU and on the AMD GPU (one
step per variant; frozen layers stay fixed; the untrained corrector equals optical flow; the FACL
terms are 0 for identical fields). On the GPU machine the three laptop checkpoints rescore to the
committed `scores_nea.csv` in 1,276 of 1,277 rows, the other differing by 0.0001. All five runs
have been trained once, one seed each; results are in `PROGRESS.md`. Nothing has run on an NVIDIA
GPU or on Linux. Choices that are guesses: the capped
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

