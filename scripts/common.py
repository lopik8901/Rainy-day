"""Shared paths and the common data format.

Common format: float32 [time, H, W] at 5-minute steps plus a boolean validity mask [H, W].
  NUS   : rain rate in mm/h on a 500 m grid, 64 x 112 (rows north to south).
  SEVIR : VIL in the dataset's own 0-255 pixel scale on a 4 km grid, 96 x 96.
          It is NOT converted to mm/h: there is no validated VIL-to-rain-rate relation, so the two
          datasets share a layout but not a unit, and each has its own thresholds.
A sample is 25 consecutive frames: 13 inputs (t-60..t0) and 12 targets (t+5..t+60), the SEVIR benchmark task.
"""
import os
import sys
from pathlib import Path

sys.modules.setdefault("pandas", None)  # Smart App Control blocks pandas' DLL here; pysteps only wants it for cell tracking

ROOT = Path(os.environ.get("RAINY_DATA_DIR") or Path.home() / "rainy-day-data")
REPO = Path(__file__).resolve().parent.parent
N_IN, N_OUT = 13, 12
SEQ = N_IN + N_OUT
THREADS = 4  # leave the laptop usable and the NEA collector running
