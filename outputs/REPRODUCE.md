# Reproduce (Phases 0 to 3)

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
