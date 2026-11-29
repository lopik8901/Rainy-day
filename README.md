# Rainy-day

Research prototype: short-term adverse weather (mainly thunderstorm) nowcasting
around Changi Airport, Singapore, for air traffic controllers.

Status: data inspection only. No models or baselines yet.

## Layout

- `scripts/` - Python scripts
- `%USERPROFILE%\rainy-day-data\raw\` - downloaded data, kept outside the
  repo because the repo folder is OneDrive-synced and the zip is 10 GB
- `outputs/` - plots and reports

## NEA radar collector

`scripts/nea_collect.py` archives the 70 km and 240 km radar frames from the
data.gov.sg real-time API (standard library only). A Windows scheduled task
named "RainyDay NEA radar collector" runs it every 5 minutes.

```powershell
.\.venv\Scripts\python scripts\nea_collect.py status
```

- Archive: `%USERPROFILE%\rainy-day-data\nea\radar\` (override with `NEA_DATA_DIR`).
- Log: `logs\nea_collect.log` (rolling, 5 x 1 MB).
- Optional API key: set the `DATA_GOV_SG_API_KEY` environment variable.

## Data

Historical: "High-Resolution Radar-Gauge Merged Rainfall Dataset over Singapore
(100 m, 5-min and hourly)", Zenodo record
[19642566](https://zenodo.org/records/19642566), CC BY 4.0.
