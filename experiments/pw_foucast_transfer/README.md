# Run PW-FouCast transfer on your GPU

Read [REPORT.md](REPORT.md) first. **Training has not been run. Singapore Pangu
features still have to be prepared.** These commands never modify the original
SimVP code or SEVIR reproduction. Commands below assume your current directory is
this folder and `python` is your new GPU environment's Python.

## 1. Copy the required files

Copy this folder, plus the existing Rainy-day `scripts/` and original dataset:

```
rainy-day-data/
  proc/nea/frames.npy
  proc/nea/meta.npz
  proc/nea/index.csv
  ckpt/simvp_nea_facl_short/best.pt       # needed for the SimVP comparison
```

The processed radar file is about 368 MB. Copy the **official pretrained**
`pw-foucast-reproduction/model.safetensors` (309 MB). No SEVIR/Pangu-US datasets
are required for NEA training. Keep the existing reproduction in place on the
laptop; make copies for the GPU machine.

If the SimVP file is available only in this repository's `checkpoints/` folder,
copy it to the `ckpt/` location above. The original scorer expects that layout.
You also need the original Rainy-day evaluation dependencies (notably pysteps)
in the GPU environment when comparing forecasts.

## 2. Create the environment and edit paths

Create a fresh Python 3.11 environment. Install **the PyTorch build appropriate to
your GPU and OS** using https://pytorch.org/get-started/locally/, then:

```
python -m pip install -r requirements.txt
```

For Pangu on NVIDIA CUDA, install a compatible `onnxruntime-gpu` build. Do not
install both CPU and GPU ONNX Runtime packages in the same environment. For AMD,
first verify the actual PyTorch and ONNX providers supported by your OS; a working
ROCm PyTorch environment does not establish Pangu ONNX compatibility.

Edit `config.json` paths:

| Key | Meaning |
|---|---|
| `rainy_repo` | Rainy-day repository root containing the original `scripts/` |
| `nea_root` | Original `proc/nea` directory |
| `pretrained` | Copied official SEVIR `model.safetensors` |
| `work_root` | New experiment data/output folder with ample free space |
| `pangu_model` | Official `pangu_weather_1.onnx` |
| `onnx_provider` | Normally `CUDAExecutionProvider` on a supported NVIDIA setup |

`~` and paths relative to the configuration file are supported. Keep `workers: 0`
initially, especially on Windows. Training batch size starts at 2. Do not change
the model architecture or the normalization file to resolve memory issues.

The other recipe files are complete configurations, so update their paths too
before using them. `python run.py --config config.zero.json ...` selects a recipe.

## 3. Verify files and prepare the manifest

```
python tests.py
python run.py inspect
python run.py check
python run.py prepare
python run.py plan-era5
```

`check` loads all pretrained tensors strictly; it performs no training. On the
laptop only, `check --reference` also uses our existing real SEVIR/Pangu reference
sample for one forward pass. Do not use that option on a GPU machine that lacks
the reference sample.

`prepare` creates a new manifest under `outputs/`, not in the original dataset.
`plan-era5` writes `outputs/era5_plan.json` with exact initializations, array sizes
and Pangu step counts. No download is started by these commands.

## 4. Prepare one real atmospheric example

Create a free Copernicus CDS account, accept the terms for both ERA5 pressure-level
and single-level datasets, and configure `.cdsapirc` following:
https://cds.climate.copernicus.eu/how-to-api

Download the official **one-hour** Pangu model, not the six- or twenty-four-hour model:
https://drive.google.com/file/d/1fg5jkiN_5dHzKb-5H9Aw4MOmfILmeY-S/view

Save it as `pangu_weather_1.onnx` at the configured location. The Pangu project
provides alternative download links: https://github.com/198808xc/Pangu-Weather

```
python run.py download-era5 --limit 1
python run.py pack-era5 --limit 1
python run.py pangu --limit 1
```

These are separate steps: obtain a global atmospheric initial state, convert it
to the required ordering, and run Pangu to produce the first local feature cache.
Inspect the printed provenance and cache metadata before scaling up. Server queues
and NetCDF formats have not been tested with a live request in this session. If
CDS returns an archive instead of one NetCDF file, stop and inspect the response;
do not rename ZIP bytes to `.nc` or guess variable mappings.

The code checks global grid shape, coordinate ordering, timestamp, pressure levels,
finite values and provenance. Initialization is in UTC; the NEA source clock is SGT.
Each cache records its issue time, initialization, original source/model hashes,
region and normalization hash. A future initialization is rejected.

## 5. Benchmark and debug on a few real examples

Prepare four matched training cases (a shared initial cycle is reused):

```
python run.py download-era5 --limit 4
python run.py pack-era5 --limit 4
python run.py pangu --limit 4
python run.py benchmark --steps 2
python run.py train --name debug_four --debug-overfit 4
```

The benchmark does forward/backward only, with **zero optimizer updates**. It writes
`work_root/benchmark.json`. Training requires a benchmark for the same recipe and
device. Neither command falls back to CPU silently. CPU execution requires explicit
`--allow-cpu`; do not use it for a long laptop run.

The debug run intentionally evaluates on its four training examples. It is not a
validation result and cannot be passed to the comparison evaluator. Check that the
training loss decreases substantially, gradients stay finite, and strict checkpoint
reload passes. If it does not overfit, investigate before launching a full run;
ten low-learning-rate epochs are not a guarantee of memorization.

If memory is insufficient, lower `batch_size` and repeat the benchmark. For an
initial partial fine-tuning experiment use `config.decoder.json`, which updates
only decoder parameters. A benchmark's peak memory excludes Adam state allocation;
leave additional headroom for the real run.

## 6. Prepare the full weather cache, then fine-tune

Only after the small real examples and benchmark pass:

```
python run.py download-era5 --all
python run.py pack-era5 --all
python run.py pangu --all
python run.py benchmark --steps 2
python run.py train --name nea_pwf_10min_s1
```

The defaults are AdamW, learning rate `1e-5`, ten epochs maximum, and three epochs
of patience. Model selection uses mean +10-minute validation CSI at the three NEA
thresholds. These are conservative starting choices, not tuned settings. The loss
uses native-grid MSE plus the authors' spectral coefficient 0.57.

The default recipe updates all parameters except the pretrained phase-memory bank.
The two-stage option is different: `config.full.json` supplies all twenty targets
and updates the memory bank in its storing stage. It is slower and drops cases
without the full context. Use a new run name and its own prepared manifest.

Each run writes `best.pt`, `last.pt`, `history.csv`, `learning_curve.png`,
`run_config.json` (including parameter update flags) and `training_report.json`.
Do not overwrite old runs. To resume exactly the same recipe:

```
python run.py train --name nea_pwf_10min_s1 --resume
```

Keep the original data and weather cache unchanged during a run. Do not change
epochs/hyperparameters while resuming; use a new experiment instead.

## 7. Compare on the original metric definitions

Replace the checkpoint path below with the real path on your machine:

```
python run.py evaluate --checkpoint /path/to/work_root/runs/nea_pwf_10min_s1/best.pt --name s1_test --simvp nea_facl_short --aviation
```

On Windows, quote paths containing spaces. This evaluates PW-FouCast, the selected
SimVP, persistence and optical flow on exactly the same test issue times. It does
not replace any original score file. Results are in
`work_root/evaluations/s1_test/`:

- `REPORT.md`: readable CSI/POD/FAR comparison.
- `scores.csv`: original-style CSI/POD/FAR/FSS rows.
- `evaluation_report.json`: sample count, timing, hashes and comparison limitations.
- `example_*.png`: fixed-position qualitative examples.
- `aviation_counts.csv`: optional raw fixed-lead airport/approach-area counts.

Run `--split val` for development. Choose settings on validation data, then run
the test comparison once the recipe is fixed. Repeatedly inspecting the test set
while choosing settings weakens its role as a held-out test.

## 8. Controls and repeat runs

For the zero-weather information control, use `config.zero.json`, run its own
benchmark, then fine-tune under a new run name. The same real caches are required
to ensure matched cases. Do not zero the inputs of a guided trained model and call
that a trained radar-only baseline.

For seeds 2 and 3, copy the selected config, change `seed`, and use new run names.
The pretrained starting weights remain identical; shuffling and dropout vary.
Report the mean and range across runs before treating a gain as reliable.

## Code map

| File | Purpose |
|---|---|
| `official_model.py` | Unmodified official model implementation |
| `SOURCE.json` | Original commit, architecture and pretrained-weight hashes |
| `pangu_statistics.json` | Exact fixed pretrained normalization constants |
| `data.py` | Split/gap-safe manifest and read-only NEA loader |
| `pangu.py` | ERA5 request/conversion, global forecasts, local feature alignment |
| `training.py` | Benchmark, fine-tuning, validation, resume and resource logs |
| `evaluation.py` | Matched comparison using existing Rainy-day metrics |
| `run.py` | Explicit command-line entry point |
| `tests.py` | Small offline contract checks |

GPU training and live CDS/ONNX processing remain untested until you run them on
the GPU device with real Singapore atmospheric inputs. See `REPORT.md` for the
verified checks and remaining uncertainties.
