# PW-FouCast transfer: code handover

The transfer code is written. **No NEA fine-tuning has been run.** You will run the
GPU work after preparing real Singapore atmospheric inputs.

The original SimVP scripts and completed SEVIR reproduction were not modified.
Everything new is in `experiments/pw_foucast_transfer/`. Large new data and model
files default to `~/pw-foucast-nea-data`, outside OneDrive and outside git.

## What the first experiment asks

Does a pretrained PW-FouCast model, adjusted to NEA radar and supplied with
Singapore Pangu forecasts, improve the **+10-minute** forecast over our existing
SimVP, optical flow and persistence?

The first recipe preserves the entire pretrained architecture: five radar frames
at ten-minute spacing, a 128x128 model grid, and twenty outputs. The loss uses only
the first output (+10 minutes), after resizing it back to our native 96x96 grid.
The other outputs are not validated forecasts in this recipe. No layers are
silently replaced, and no +5/+15 forecasts are invented by interpolation.

This recipe uses the model's inference path during fine-tuning and initially keeps
the pretrained phase-memory bank fixed. Other parameters are trainable. This is a
deliberate transfer recipe, not a claim to reproduce the authors' training method.

`config.full.json` is the separate option for the authors' two-stage memory-training
pattern with all twenty targets through +200 minutes. The first stage can use
future radar **during training only**. Validation and evaluation always pass
`gt=None`. Use this option only after the small pilot works.

## What has actually been checked

| Check | Result |
|---|---|
| Official pretrained weights | All 289 tensors load strictly; 77,168,257 parameters |
| Architecture | Unchanged copy of the verified official model, with source hash recorded |
| Reference inference | One original, correctly matched SEVIR/Pangu case passed |
| Radar archive | Original processed NEA data read without changing it |
| +10-minute pilot cases | 1,291 train, 202 validation, 202 test; all original issue times retained |
| Unit checks | Normalization, level ordering, gap/split exclusion, resize/loss behavior, forecast alignment |
| Singapore Pangu inputs | **Not yet acquired or generated** |
| Real NEA/Pangu forward/backward | **Not yet run**; requires those atmospheric inputs |
| GPU training, throughput, peak VRAM | **Not yet measured** |
| NEA forecast scores | **Not yet computed** |

The archive runs from 16 July to 1 December 2026. The original split boundaries
remain 1 November and 16 November, in Singapore time. Every sample keeps all
baseline inputs, selected labels and required context inside one split and across
no missing frame. The longer recipe will retain fewer issue times.

## The remaining data requirement

The Pangu inputs used for our successful SEVIR reproduction are US weather from
2019. **They cannot be reused as Singapore weather features.**

The new pipeline requests global ERA5 initial conditions, runs the official
pretrained **one-hour Pangu model**, then crops its forecasts to the NEA domain.
It uses the exact pretrained variable/pressure-level ordering and fixed SEVIR
normalization. For each radar issue, all twenty weather targets come from one
initialization at or before that issue. Hourly forecasts are interpolated in time;
future atmospheric analyses are never substituted for forecasts.

These are **ERA5-initialized retrospective hindcasts**, not operational weather
forecasts. Reanalysis can assimilate information unavailable in real time; the
results must retain this qualification. Recent months may use preliminary ERA5T.

For the actual 1,695 pilot cases, sharing six-hour initialization cycles gives:

| Item | Calculated amount |
|---|---:|
| Distinct global initializations | 272 |
| Initial states as float32 arrays | 77.94 GB total |
| Normalized regional feature arrays | 2.78 GB before compression |
| Global one-hour Pangu inference steps | 2,232 |

CDS NetCDF downloads add storage beyond the converted arrays. Their compressed
size and server wait time have not been measured. The code retains only small
regional forecast features rather than thousands of global forecast outputs.
The Pangu ONNX model is about 1.1 GB. The 77.94 GB estimate is for selected initial
states, not for the whole ERA5 archive.

## How long GPU work will take

The code provides a required benchmark before training. It measures forward and
backward passes without applying optimizer updates, records PyTorch allocated and
reserved GPU memory, and estimates training time per epoch. It does not include
Adam state allocation or validation in that estimate; full training records its
own peak allocation. Pangu's separate ONNX process is not included in these
PyTorch memory figures.

For atmospheric preparation, multiply **2,232 by the measured seconds per global
Pangu step**, then add download/server and disk-processing time. A small initial
run provides the first useful runtime estimate. Do not start the full atmospheric
download just because model fine-tuning itself might be fast.

The earlier laptop estimate is not a GPU runtime prediction. CUDA/ROCm throughput
and ONNX provider support must be verified on your chosen device. This code uses
float32 initially; mixed precision has not been validated for its complex FFTs.

## Comparison rules

- All methods are scored on identical manifest issue times, observations and lead times.
- CSI/POD/FAR and FSS call the existing Rainy-day metric implementations.
- Thresholds remain 8 / 131 / 201 on the NEA ordinal scale, using `>=` as in our scorer.
- Predictions return to 96x96 before scoring. The processed NEA mask remains all-valid.
- Values are continuous ordinal scores, already averaged by the original preprocessing;
  they are not millimetres per hour or validated radar reflectivity.
- SimVP retains its thirteen input frames; PW-FouCast uses five. Model size, history and
  auxiliary weather differ, so this is a comparison of complete forecasting systems.
- Optional airport-area counts use the existing geometry and status rule without the
  model-specific SimVP cut calibration. They are fixed-lead counts, not a reproduction
  of the five-minute refreshed board/episode analysis.
- Report latency both with and without atmospheric preprocessing. The evaluator's
  PW-FouCast latency excludes Pangu generation and cache reads.
- `config.zero.json` is a controlled **zero normalized weather-input** experiment.
  It requires the same real caches/cases and its own fine-tuning. The learned weather
  branch remains present, so call it an information ablation, not removal of the architecture.
- A single seed is exploratory. Repeat independent seeds and assess uncertainty by
  storm/day before claiming improvement; keep the test period out of model selection.

## Where to start

Read `README.md` for the exact commands and files to copy to the GPU machine.
Start with one real atmospheric example. Then prepare enough training examples
for the benchmark and four-example overfit check. Only after those pass should
you launch the complete data preparation and fine-tuning.

## Sources

- Official PW-FouCast source commit `8205b3fceae6c8daf6626048e1016ff3098b04d6`:
  https://github.com/Onemissed/PW-FouCast
- Reproduced checkpoint: https://huggingface.co/Onemiss/PW-FouCast
- Pangu inputs and pretrained models: https://github.com/198808xc/Pangu-Weather
- CDS setup and dataset terms: https://cds.climate.copernicus.eu/how-to-api
- Checkpoint state dictionaries: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
- Data loaders: https://docs.pytorch.org/docs/2.15/data.html
- Resizing: https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.interpolate.html
- ONNX providers: https://onnxruntime.ai/docs/api/python/api_summary.html
