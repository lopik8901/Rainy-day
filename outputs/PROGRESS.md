# Progress

Last updated: 2026-12-10 SGT. A plain-language summary of everything since 30 Nov is in `report_update_2026-12-10.md`.

## 10 Dec, second round: stronger baselines, more airport events, 5-minute updating

Also done on the laptop on 10 Dec, with no training.

**Short answers**

- **Negative result, stated first: stronger extrapolation methods close about half of the model's lead,
  and on the second test period they are level with it.** The lead reported so far was over plain
  optical flow, which is not the strongest baseline available.
- The warning product warns of clearly more new Moderate rain than optical flow, now over three
  periods, **but no more than LINDA does, and of new Heavy rain LINDA warns about twice as often.**
- The two radar products line up with no shift when placed by their recorded map bounds.

**1. Stronger baselines** (`extra_baselines.py`, `results/extra_baselines.csv`). pysteps LINDA and S-PROG
model growth, decay and smoothing on top of the same motion field. CSI, counts pooled over 5 to 15
minutes; the bracket is the difference to `nea_facl_short` with the middle 95% of day resamples
(negative = model ahead).

| Method | Level | `nea` (16 days) | `nea2` (9 days) | Both (24 days) |
|---|---|---|---|---|
| `nea_facl_short` | Any echo | 0.712 | 0.607 | 0.696 |
| | Moderate | 0.547 | 0.550 | 0.548 |
| | Heavy | 0.350 | 0.407 | 0.368 |
| LINDA | Any echo | 0.689 [-0.027, -0.019] | 0.600 [-0.012, -0.002] | 0.675 [-0.025, -0.016] |
| | Moderate | 0.510 [-0.044, -0.028] | 0.545 [-0.017, +0.013] | 0.518 [-0.038, -0.020] |
| | Heavy | 0.306 [-0.059, -0.025] | 0.394 [-0.034, +0.002] | 0.332 [-0.051, -0.019] |
| S-PROG | Any echo | 0.684 [-0.035, -0.021] | **0.617 [+0.004, +0.019]** | 0.674 [-0.030, -0.013] |
| | Moderate | 0.503 [-0.057, -0.030] | 0.527 [-0.034, -0.006] | 0.508 [-0.050, -0.027] |
| | Heavy | 0.308 [-0.058, -0.023] | 0.384 [-0.036, -0.011] | 0.332 [-0.049, -0.022] |
| Optical flow (`lagrangian`) | Any echo | 0.670 | 0.591 | 0.658 |
| | Moderate | 0.477 | 0.483 | 0.478 |
| | Heavy | 0.295 | 0.350 | 0.313 |

- On `nea` the model is ahead of every baseline at every level, intervals excluding zero.
- On `nea2`, S-PROG beats the model for any echo, and LINDA is level with it for Moderate and Heavy
  (intervals include zero). LINDA beats the model for Moderate at 5 minutes (0.687 against 0.669).
- Over both periods the model leads the best baseline by 0.021 / 0.030 / 0.036 (any echo / Moderate /
  Heavy), against 0.038 / 0.070 / 0.055 over optical flow.
- Changing only the motion estimate (more frames, Farneback, DARTS, a constant vector) changes almost
  nothing. The gain of LINDA and S-PROG comes from modelling growth, decay and smoothing.
- LINDA takes 3.5 s per forecast on the laptop; the model 0.13 s; S-PROG 0.02 s.
- Assumptions: pysteps expects rain rate or dBZ; the NEA values are intensity classes, used as they
  are (the alternative log transform scored far worse for Moderate and Heavy). All pysteps parameters are
  defaults. LINDA ran with the `shitomasi` detector because its default needs scikit-image.
- Not done: cut values were tuned for neither the model nor the baselines here; about 20 methods were
  compared with no correction for multiple comparisons; no position-tolerant scores; VET and Proesmans
  motion are blocked on this laptop.

**2. Warning product, three periods** (`results/atco_combined.csv`, `atco_step5.csv`,
`atco_sensitivity.csv`). The validation period (1 to 15 Nov) was added: the model kept its last epoch and
was never selected on it, so the raw model is fair there. Cut factors were chosen on it, so they are not
used in the combined tables.

Board refreshed every 5 minutes, val + `nea` + `nea2`, raw model. An onset counts as warned if any of
the three issue times before it warned.

| Areas | Level | Onsets | Model: warned, mean lead, false episodes a day | Optical flow |
|---|---|---|---|---|
| Airport circle | Moderate | 19 | 13 (0.68 [0.46, 0.85]), 6.6 min, 0.17 | 11 (0.58 [0.36, 0.77]), 3.9 min, 0.08 |
| Airport circle | Heavy | 2 | 1 | 0 |
| 5 primary areas | Moderate | 105 | 74 (0.70 [0.61, 0.78]), 7.0 min, 1.24 | 53 (0.51 [0.41, 0.60]), 4.3 min, 0.58 |
| 5 primary areas | Heavy | 19 | 11 (0.58 [0.36, 0.77]), 3.9 min, 0.17 | 5 (0.26 [0.12, 0.49]), 2.6 min, 0.28 |
| All 13 areas | Moderate | 243 | 172 (0.71 [0.65, 0.76]), 6.8 min, 3.01 | 99 (0.41 [0.35, 0.47]), 3.4 min, 1.27 |
| All 13 areas | Heavy | 42 | 25 (0.59 [0.45, 0.73]), 4.4 min, 0.58 | 9 (0.21 [0.12, 0.36]), 2.1 min, 0.41 |

- Brackets are Wilson 95% intervals. For pooled rows they are too narrow: areas overlap and share storms.
- The median lead is 5 minutes. The model raises two to four times as many false-alarm episodes.
- The ordering holds when the status rule is 5%, 10% or 20% of an area's cells.
- With cut factors (test periods only) a few more onsets are warned and false episodes rise further
  (Heavy, all areas: 0.23 to 1.25 a day for one more onset).
- Damping (a status only drops when two issues agree) removes about 80% of flip-flops and roughly doubles
  false-alarm episodes. It is off by default.
- The comparison with LINDA and S-PROG is in section 2b: **the model's lead in warnings does not
  survive against LINDA.**
- Live mode needs 13 consecutive frames, so one missed radar frame makes it STALE for up to an hour.
  Seen on 10 Dec (no 01:10 frame). Not fixed: filling a frame changes the model's input.
- New display options: `--runway=02|20`, `--members=...` (how many of the listed models agree), `--damp`.

**2b. The warning product against S-PROG and LINDA** (added overnight; `results/atco_combined.csv`,
`atco_cache_*_{sprog,linda}.npz`). Onsets within 15 minutes, one forecast per issue time, issue times
every 15 minutes, val + `nea` + `nea2`, 10% rule. Cells are hits of onsets, then POD / FAR / CSI.

| Areas | Level | Onsets | Model (raw) | LINDA | S-PROG | Optical flow |
|---|---|---|---|---|---|---|
| Airport circle | Moderate | 19 | 9, 0.47 / 0.18 / 0.43 | **10, 0.53 / 0.17 / 0.48** | 6, 0.32 / 0.00 / 0.32 | 7, 0.37 / 0.00 / 0.37 |
| 5 primary areas | Moderate | 104 | **51, 0.49 / 0.27 / 0.41** | 45, 0.43 / 0.33 / 0.36 | 33, 0.32 / 0.25 / 0.29 | 32, 0.31 / 0.26 / 0.28 |
| All 13 areas | Moderate | 242 | **109, 0.45 / 0.34 / 0.36** | 101, 0.42 / 0.35 / 0.34 | 71, 0.29 / 0.30 / 0.26 | 57, 0.24 / 0.32 / 0.21 |
| Airport circle | Heavy | 2 | 0 | 1 | 0 | 0 |
| 5 primary areas | Heavy | 19 | 4, 0.21 / 0.20 / 0.20 | **11, 0.58 / 0.48 / 0.38** | 5, 0.26 / 0.44 / 0.22 | 2, 0.10 / 0.71 / 0.08 |
| All 13 areas | Heavy | 42 | 12, 0.29 / 0.33 / 0.25 | **26, 0.62 / 0.48 / 0.39** | 8, 0.19 / 0.58 / 0.15 | 4, 0.10 / 0.60 / 0.08 |

- **Negative result for the model: LINDA warns of new Heavy rain about twice as often** (26 of 42
  against 12 of 42; Wilson intervals 0.47 to 0.75 and 0.17 to 0.44), with more false alarms and a higher
  CSI. For new Moderate rain the two are level (101 against 109 of 242).
- S-PROG is close to optical flow for Moderate and between optical flow and the model for Heavy.
- A likely reason, not tested: the raw model forecasts too little heavy rain (forecast / observed cells
  0.48 to 0.53 at 15 minutes), LINDA slightly too much (1.0 to 1.2). On `nea` alone, where the model's
  cut factors may be used, model + cuts warned of 10 of 15 Heavy onsets with 12 false alarms, LINDA of
  7 of 15 with 6; most Heavy onsets (22 of 42) are in the validation period, where cut factors cannot be
  used fairly.
- Per period, all 13 areas, Heavy: `nea` model 6 of 15, LINDA 7 of 15; `nea2` model 0 of 5, LINDA 2 of 5.
- LINDA was scored at 15-minute issue times only (3.5 s per forecast), so it is not in the 5-minute
  table. S-PROG is: refreshed every 5 minutes it warned of 115 of 243 Moderate onsets (0.47; model 0.71,
  optical flow 0.41) and 18 of 42 Heavy onsets (0.43; model 0.59, optical flow 0.21).
- One LINDA forecast failed in val and one in `nea2`; S-PROG failed 1 and 2 times. How failed issue times
  are scored was not checked.
- The earlier model and optical-flow rows in `atco_combined.csv` are unchanged (the diff only adds rows).
- This part was run by an agent that was cut off before reporting; the tables here are read from its
  output files, and its code changes in `atco.py` were not reviewed line by line.

**3. Map position.** Placing the 70 km and 240 km images by the boundary boxes in the API specification
and shifting one against the other, echo overlap is highest at zero shift (127 rainy frame pairs in
December; 1 km steps). The two products are mutually consistent to about 1 km. This is not a check
against a landmark.

## 10 Dec: second test period, uncertainty, airport warning product, next-run code

Done on the laptop on 10 Dec, with no training. Everything here is scored with the 17 model files in
`checkpoints/`.

**Short answers**

- **A second test period exists** (`prep_nea2.py`, dataset `nea2`): 58 hourly samples on 9 days, 1 to
  9 Dec 2026, from frames archived after everything any model was trained, selected or first tested on.
- **The 15-minute model (`nea_facl_short`) is the solid result.** Pooled over 5 to 15 minutes it beats
  optical flow at every rain level in both periods, and the range from resampling test days excludes zero.
- **The full-length model's lead for "any echo" did not replicate.** On `nea2` all four runs are below
  optical flow for any echo over 5 to 15 minutes. Their lead for moderate and heavy rain did replicate.
- **Lowering the cut value for heavy rain is a free gain cell by cell** (chosen on validation data only),
  but it does not clearly help area warnings.
- **Airport warning product built** (`atco.py`). Pooled over 13 areas it warns of about half of new
  Moderate onsets within 15 minutes against about a fifth for optical flow. **At the airport circle alone
  there are 5 or 6 onsets per period, too few to rank anything, and no method warned of the one new Heavy
  onset there in either period.**

**1. Uncertainty** (`short_range.py`, `results/short_range.csv`). CSI difference to optical flow, counts
pooled over 5, 10 and 15 minutes; brackets are the middle 95% of 2,000 resamples of whole test days.

| Method | Level | `nea` (16 days, 202 samples) | `nea2` (9 days, 58 samples) |
|---|---|---|---|
| `nea_facl_short` | Any echo | +0.042 [+0.037, +0.046] | +0.017 [+0.009, +0.024] |
| | Moderate | +0.070 [+0.058, +0.081] | +0.067 [+0.048, +0.080] |
| | Heavy | +0.055 [+0.041, +0.068] | +0.057 [+0.040, +0.085] |
| `short_tuned` (cut values from validation) | Any echo | +0.048 [+0.044, +0.052] | +0.027 [+0.016, +0.037] |
| | Moderate | +0.066 [+0.056, +0.075] | +0.067 [+0.050, +0.080] |
| | Heavy | +0.061 [+0.046, +0.076] | +0.071 [+0.051, +0.105] |
| Four full-length runs (range of the four) | Any echo | +0.019 to +0.026 | -0.020 to -0.009 |
| | Moderate | +0.022 to +0.045 | +0.032 to +0.043 |
| | Heavy | +0.021 to +0.046 | +0.028 to +0.063 |
| `ens5` (mean of the five models) | Any echo | +0.030 [+0.023, +0.036] | -0.005 [-0.013, +0.001] |
| | Moderate | +0.058 [+0.046, +0.069] | +0.055 [+0.032, +0.072] |
| | Heavy | +0.054 [+0.039, +0.068] | +0.063 [+0.041, +0.094] |

- For two full-length runs the heavy-rain interval on `nea2` touches zero ([-0.001, +0.077] and
  [-0.005, +0.064]).
- Combining models (`ens4`, `ens5`, `vote`) beats any single full-length run but not the 15-minute model.
- The 15-minute model under-forecasts heavy rain at 15 minutes: forecast cells / observed cells 0.48 on
  `nea` and 0.53 on `nea2`. Cut factors chosen on validation (heavy: 1.0, 0.95, 0.90 at 5, 10, 15 min)
  bring that to 1.2 and 1.1 and raise heavy CSI at 15 minutes from 0.208 to 0.262 (`nea`) and from 0.262
  to 0.315 (`nea2`); optical flow has 0.181 and 0.209. The any-echo factor came out at 1.3, the edge of
  the range tried, so it may not be the best value.
- Model agreement as a rough probability (`results/short_range_reliability.csv`): when all 5 models say
  heavy, heavy was observed in 69% (`nea`) and 79% (`nea2`) of cells; when 1 of 5 does, 22% and 27%.
- Limits: 9 days is a small base for resampling; both periods are late November to early December; the
  intervals do not include retraining noise for the 15-minute model, which is still one run.

**2. `nea2` scores per lead time** (`results/scores_nea2.csv`). CSI, no pooling.

| Level | Lead | Optical flow | Full-length, range of 4 | `nea_facl_short` |
|---|---|---|---|---|
| Any echo | 5 min | 0.691 | 0.636 to 0.650 | 0.689 |
| | 10 min | 0.584 | 0.567 to 0.580 | 0.604 |
| | 15 min | 0.507 | 0.515 to 0.524 | 0.539 |
| Moderate | 5 min | 0.642 | 0.606 to 0.614 | 0.669 |
| | 10 min | 0.471 | 0.507 to 0.524 | 0.543 |
| | 15 min | 0.361 | 0.423 to 0.441 | 0.442 |
| Heavy | 5 min | 0.527 | 0.498 to 0.523 | 0.556 |
| | 10 min | 0.347 | 0.383 to 0.421 | 0.401 |
| | 15 min | 0.209 | 0.239 to 0.289 | 0.262 |

- The earlier statement "the 15-minute model beats optical flow at 5 minutes at every level" does not
  hold for any echo on `nea2` (0.689 against 0.691).
- With 16-cell pooling over the first 15 minutes, persistence (0.710) and optical flow (0.688) still beat
  every trained model (0.605 to 0.642), as in the first period.

**3. Airport warning product** (`atco.py`; `results/atco_*.csv`; `fig_atco_example_*.png`).
Areas: a 6 km circle on the Changi reference point, final-approach and short-final boxes along
023 / 203 degrees, and eight 6 to 30 km sectors. An area's status is the highest class reached by at least
10% of its cells. Issue times every 15 minutes: 1,358 in `nea`, 730 in `nea2`. Model: `nea_facl_short`
with the cut factors above. Cells are POD / FAR / CSI.

| Event, within 15 min | Period | Events | Model | Optical flow |
|---|---|---|---|---|
| Moderate ONSET, all 13 areas pooled | `nea` | 79 | 0.53 / 0.47 / 0.36 | 0.20 / 0.27 / 0.19 |
| | `nea2` | 45 | 0.58 / 0.23 / 0.49 | 0.18 / 0.11 / 0.17 |
| Heavy ONSET, all areas pooled | `nea` | 15 | 0.67 / 0.55 / 0.37 | 0.13 / 0.33 / 0.12 |
| | `nea2` | 5 | 0 hits | 0 hits |
| Moderate ONSET, airport circle only | `nea` | 6 | 1 hit, 5 misses, 2 false alarms | 2 hits, 4 misses, 0 false alarms |
| | `nea2` | 5 | 3 hits, 2 misses, 0 false alarms | 2 hits, 3 misses, 0 false alarms |
| Heavy, airport circle (onset or not) | `nea` | 1 | missed | missed |
| | `nea2` | 3 | 2 hits (both already Heavy at issue time) | same |

- An onset is an area below the level now and at or above it at the lead time. Persistence scores 0 on
  onsets by construction, so this is the fair test of a warning.
- Mean warning time gained on Moderate onsets over watching the radar: 4.2 min (`nea`) and 4.0 min
  (`nea2`) for the model, 1.3 and 1.6 min for optical flow.
- The model also raises more false alarms: about half of its onset warnings in `nea` were wrong.
- Areas overlap and share storms, so the pooled counts are not 13 times the evidence.
- `python scripts/atco.py live` reads the collector's newest 13 frames and writes `outputs/live/`
  (status lines and a display); it marks itself STALE when the newest frame is over 15 minutes old.
- Assumptions: map position from the API's boundary box, not checked against a landmark (a one-cell
  error moves about a quarter of the airport circle); reference point 1.35921 N, 103.98933 E and runway
  bearing 023 / 203 from the literature review, not from a file on disk; the 6 km circle is Changi's
  lightning radius, used here for rain; box sizes and the 10% rule are placeholders to agree with
  controllers. Moderate and Heavy are NEA colour classes with unconfirmed dBZ or mm/h boundaries.
- Not built from the review: only the runway in use, holding fixes, damping of status flips, a running
  hit rate on screen.

**4. Literature** (`lit_atc_products.md`, `lit_short_range_methods.md`; claims are tagged by whether the
source was opened). A 15-minute horizon supports aerodrome and final-approach impact and all-clear
decisions, not rerouting. No opened source shows a learned model beating good extrapolation under
15 minutes with this little data once position errors are tolerated.

**5. Code for the next GPU runs** (`NEXT_RUNS.md`, built and self-checked, NOT RUN): independent seeds
(`rN`), all 240 km patches (`all`), a probability output per level (`prob`, optional soft-CSI term `jac`),
a lower fine-tuning rate (`lr10`) and a final model trained on every period (`deploy`, scorable on `nea2`
only). Verified on the laptop: one step per variant, old checkpoints give bit-identical forecasts, old
seeds keep their batch order.

**Found along the way**

- `proc/nea/meta.npz` has a clutter mask with no pixels set, so the clutter step removes nothing. That
  may be right for this archive; it has not been looked into.
- Rescoring on the laptop CPU differs from the desktop GPU scores in 9 of 1,394 rows, in the last digit.
- `prep_nea.py` must not be rerun as it is: it would rebuild `frames.npy` with the newer frames and
  recompute the clutter mask and the splits.

## 0 to 15 minutes: repeat runs, blend and short model (trained and scored 9 Dec on the desktop GPU)

All eight runs in the plan below were trained on 9 Dec on the AMD desktop (settings identical to
7 Dec except the seed and the `short` option) and scored on the unchanged NEA test set (202
samples, 16 Nov to 1 Dec 2026). Rows for the older models in `results/scores_nea.csv` are
identical to the committed file (all 2,921 rows; 1,512 rows added).

**Short answers**

- **The lead over optical flow at 10 and 15 minutes held in all four runs, at all three rain
  levels.** For heavy rain at 15 minutes the four runs gave 0.226, 0.207, 0.225 and 0.195 against
  0.181 for optical flow. The smallest margin is 0.014, a third of the first run's 0.045.
- **At 5 minutes optical flow beat all four runs at all three levels.** That also held every time.
- **The blend is barely different from `nea_facl` alone** over the first 15 minutes: better for
  moderate rain, the same or slightly worse for heavy rain.
- **The short model was better than `nea_facl` in 8 of 9 cells, and beat optical flow at 5 minutes
  too.** The exception is heavy rain at 15 minutes (0.208 against 0.226), which is inside the
  spread of the four full-length runs. This is one run; it has not been repeated.

**1. Repeat runs.** CSI, no pooling. Flow = optical flow; run 0 = `nea_facl` from 7 Dec (seed 0);
s1 to s3 = `nea_facl_s1` to `_s3`, each fine-tuned from its own `sevir_facl_sN`.

| Level | Lead | Flow | Run 0 | s1 | s2 | s3 | Mean of 4 | Range of 4 | Runs ahead of flow |
|---|---|---|---|---|---|---|---|---|---|
| Any echo (8) | 5 min | 0.752 | 0.743 | 0.752 | 0.747 | 0.743 | 0.746 | 0.743 to 0.752 | 0 of 4 |
| | 10 min | 0.666 | 0.689 | 0.696 | 0.692 | 0.689 | 0.692 | 0.689 to 0.696 | 4 of 4 |
| | 15 min | 0.599 | 0.642 | 0.646 | 0.646 | 0.641 | 0.644 | 0.641 to 0.646 | 4 of 4 |
| Moderate (131) | 5 min | 0.637 | 0.562 | 0.589 | 0.604 | 0.590 | 0.586 | 0.562 to 0.604 | 0 of 4 |
| | 10 min | 0.467 | 0.502 | 0.504 | 0.522 | 0.509 | 0.509 | 0.502 to 0.522 | 4 of 4 |
| | 15 min | 0.353 | 0.431 | 0.426 | 0.439 | 0.427 | 0.431 | 0.426 to 0.439 | 4 of 4 |
| Heavy (201) | 5 min | 0.459 | 0.424 | 0.446 | 0.448 | 0.440 | 0.439 | 0.424 to 0.448 | 0 of 4 |
| | 10 min | 0.278 | 0.335 | 0.327 | 0.339 | 0.302 | 0.326 | 0.302 to 0.339 | 4 of 4 |
| | 15 min | 0.181 | 0.226 | 0.207 | 0.225 | 0.195 | 0.213 | 0.195 to 0.226 | 4 of 4 |

- Any echo at 5 minutes is a near tie: s1 is 0.7522 against 0.7524.
- The spread between runs is small for any echo (0.005 to 0.010) and larger for moderate rain
  (0.013 to 0.042) and heavy rain (0.024 to 0.037), so heavy-rain differences of a few hundredths between two single runs mean little.
- The models detect more heavy rain than optical flow at 15 minutes in three of four runs (POD
  0.324, 0.272, 0.307, 0.249 against 0.269) with fewer false alarms in all four (FAR 0.573, 0.538,
  0.542, 0.525 against 0.644).

**2. Blend** (optical flow for the 5-minute frame, `nea_facl` run 0 from 10 minutes). CSI with
counts pooled over the 5, 10 and 15-minute frames (`lead_min = 0-15`).

| Pooling | Level | Flow | `nea_facl` | Blend |
|---|---|---|---|---|
| None | Any echo | 0.670 | 0.690 | 0.692 |
| | Moderate | 0.477 | 0.500 | 0.516 |
| | Heavy | 0.295 | 0.334 | 0.333 |
| | Mean of 3 | 0.481 | 0.508 | 0.514 |
| 4 x 4 cells | Any echo | 0.716 | 0.702 | 0.715 |
| | Moderate | 0.603 | 0.605 | 0.615 |
| | Heavy | 0.410 | 0.453 | 0.436 |
| | Mean of 3 | 0.577 | 0.587 | 0.588 |
| 16 x 16 cells | Any echo | 0.825 | 0.721 | 0.756 |
| | Moderate | 0.736 | 0.684 | 0.697 |
| | Heavy | 0.558 | 0.537 | 0.521 |
| | Mean of 3 | 0.706 | 0.648 | 0.658 |

- Without pooling the blend beats optical flow at every level and beats `nea_facl` only for
  moderate rain (0.516 against 0.500). For heavy rain it does not help: 0.333 against 0.334, and
  0.436 against 0.453 with 4-cell pooling.
- With 16-cell pooling optical flow beats both, and persistence (0.729 mean) beats all three. This
  is the same pattern as over the full hour.
- By construction the blend scores exactly as optical flow at 5 minutes and as `nea_facl` after.

**3. Short model** (`nea_facl_short`: loss on the first 3 frames only, in both training stages).
CSI, no pooling, against `nea_facl` run 0 and optical flow. Its frames after 15 minutes are
meaningless and are not reported.

| Level | Lead | Flow | `nea_facl` | Range of 4 runs | `nea_facl_short` |
|---|---|---|---|---|---|
| Any echo | 5 min | 0.752 | 0.743 | 0.743 to 0.752 | 0.775 |
| | 10 min | 0.666 | 0.689 | 0.689 to 0.696 | 0.711 |
| | 15 min | 0.599 | 0.642 | 0.641 to 0.646 | 0.656 |
| Moderate | 5 min | 0.637 | 0.562 | 0.562 to 0.604 | 0.667 |
| | 10 min | 0.467 | 0.502 | 0.502 to 0.522 | 0.540 |
| | 15 min | 0.353 | 0.431 | 0.426 to 0.439 | 0.439 |
| Heavy | 5 min | 0.459 | 0.424 | 0.424 to 0.448 | 0.493 |
| | 10 min | 0.278 | 0.335 | 0.302 to 0.339 | 0.339 |
| | 15 min | 0.181 | 0.226 | 0.195 to 0.226 | 0.208 |

- For any echo at all three lead times, moderate rain at 5 and 10 minutes, and heavy rain at
  5 minutes, the short model is clearly above the best of the four full-length runs. For moderate
  rain at 15 minutes and heavy rain at 10 minutes it equals the best of them (within 0.001), and
  for heavy rain at 15 minutes it is inside their range. No gain is shown in those three cells.
- It is the only trained model here that beats optical flow at 5 minutes, at all three levels.
  If that survives repeat runs, the blend is not needed.
- Pooled over the first 15 minutes it leads without pooling (mean 0.537 against 0.508 and 0.481
  for flow), is level with 4-cell pooling (0.590 against 0.587 and 0.577), and loses to optical
  flow with 16-cell pooling (0.641 against 0.706).
- It raises fewer false alarms than `nea_facl` in every cell (heavy rain at 5 minutes: FAR 0.345
  against 0.508) and detects less heavy rain (POD at 15 minutes 0.255 against 0.324).

**Limits**

- Four runs of the full-length model; one run of the short model and one blend (built on run 0).
- The seed changes the weight initialisation and the batch order, but batch order is seeded with
  seed + epoch, so each seed's shuffles are a one-epoch-shifted copy of the previous seed's. The
  repeats are independent in initialisation, not fully in data order.
- One test period of about two weeks (16 Nov to 1 Dec 2026), 202 overlapping samples from few
  storm days. Seed spread does not measure how the result would change in another period.
- Heavy rain is 0.17% of test cells, moderate 1.2%, any echo 15%. Heavy-rain CSI rests on few cells.
- No significance test was done. "Held in 4 of 4" is a count, not a confidence level.
- The comparison is cell by cell. With 16-cell pooling (about 23 km) optical flow and persistence
  still beat every trained model, including over the first 15 minutes.
- Training times: `sevir_facl_s1` to `_s3` 16.1, 14.9 and 15.4 min; `nea_facl_s1` to `_s3` 3.5
  each; `sevir_facl_short` 11.9; `nea_facl_short` 3.4; scoring all 13 checkpoints 2.2.

The `best.pt` file of every run is in `checkpoints/` in this repository (see `REPRODUCE.md`).

### The plan as written before the runs (9 Dec)

**Decision (the intern's, 9 Dec, to be confirmed with the supervisor):** focus on nowcasts 0 to 15
minutes ahead. Reason: that is where the results below show real skill; nothing here is useful for
heavy rain at 30 to 60 minutes. Whether 15 minutes of warning is operationally useful is not
something this project has checked.

To be run on the desktop GPU (a laptop CPU run was started on 9 Dec and stopped in its first epoch;
nothing from it was kept):

| Run | What it answers |
|---|---|
| `sevir_facl_s1`, `_s2`, `_s3` (20 epochs each), then `nea_facl_sN` from `sevir_facl_sN` (10 epochs each) | Does the `nea_facl` lead over optical flow at 10 to 15 minutes survive three fully independent repeats? Every score so far is one run. |
| `blend` method in `baselines.py` | Optical flow for the 5-minute frame, `nea_facl` for 10 minutes onward |
| `sevir_facl_short`, then `nea_facl_short` | Does training on the first 15 minutes only beat training on all 60? |

New in the code: run-name options `sN` (seed) and `short` (loss on the first 3 frames), scorer flags
`--blend=` and `--tag=`, and pooled CSI over the first 15 minutes (`lead_min = 0-15`). Verified on
the laptop: `train.py check` passes, and a six-sample scoring test of the blend gave optical flow's
score at 5 minutes and the model's from 10. At that point nothing had run on a GPU; the full runs
are reported above.

A draft data request to the Meteorological Service Singapore is in `mss_data_request_draft.md`
(not sent; the right contact channel is not verified).

## Four techniques from the literature search (built 4 Dec, trained and scored 7 Dec on a GPU)

A literature search (4 Dec) confirmed no open tropical radar dataset to download; the best data
lead is a formal request to the Meteorological Service Singapore. It suggested four cheap
techniques, in `train.py` as run-name options: `freeze` (partial-freeze fine-tuning),
`cap` (gentler loss weights), `facl` (Fourier amplitude and correlation loss) and `corr` (a small
corrector on optical flow). All five planned runs were trained on 7 Dec on a desktop with an AMD
Radeon RX 9070 XT (setup in `REPRODUCE.md`, section "Next experiments on a GPU machine") and
scored on the unchanged NEA test set: 202 samples of the 70 km view, 16 Nov to 1 Dec 2026.
One run each, one seed, epochs and settings as written on 4 Dec, nothing tuned.

**Short answer: the FACL loss helped; the other three gave no clean win.**

CSI on the test set (`results/scores_nea.csv`, `fig_scores_nea.png`, `fig_examples_scores_nea.png`).
L = optical flow, US = US model unchanged, FT = plain fine-tune (1 Dec), AUG = `nea_aug` (3 Dec),
FRZ = `nea_freeze`, CAP = `nea_aug_cap`, COR = `nea_corr`, US-F = `sevir_facl` (US data only, used
unchanged), FACL = `nea_facl`.

| Level | Lead | L | US | FT | AUG | FRZ | CAP | COR | US-F | FACL |
|---|---|---|---|---|---|---|---|---|---|---|
| Any echo | 15 min | 0.599 | 0.637 | 0.627 | 0.548 | 0.635 | 0.598 | 0.625 | 0.635 | **0.642** |
| Any echo | 30 min | 0.465 | 0.537 | 0.525 | 0.429 | 0.533 | 0.489 | 0.508 | 0.524 | **0.541** |
| Any echo | 60 min | 0.331 | 0.421 | 0.406 | 0.278 | 0.418 | 0.366 | 0.391 | 0.398 | **0.424** |
| Moderate or more | 15 min | 0.353 | 0.383 | 0.381 | 0.427 | 0.355 | **0.433** | 0.367 | 0.404 | 0.431 |
| Moderate or more | 30 min | 0.183 | 0.201 | 0.154 | **0.291** | 0.138 | 0.264 | 0.149 | 0.238 | 0.244 |
| Moderate or more | 60 min | 0.061 | 0.054 | 0.001 | **0.139** | 0.002 | 0.052 | 0.024 | 0.090 | 0.054 |
| Heavy | 15 min | 0.181 | 0.136 | 0.128 | 0.140 | 0.127 | 0.174 | 0.130 | 0.194 | **0.226** |
| Heavy | 30 min | 0.053 | 0.031 | 0.013 | 0.031 | 0.010 | 0.029 | 0.017 | **0.065** | 0.044 |
| Heavy | 60 min | **0.009** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.006 | 0.006 | 0.000 |

- **`nea_facl`: the best all-rounder.** Best at any echo at every lead, though only 0.003 to
  0.005 above the unchanged US model. It is the first model here to beat optical flow for heavy
  rain at 15 minutes (0.226 against 0.181). The gain comes from finding more heavy cells (hit
  rate 0.32 against 0.14 for the plain fine-tune) at a higher false-alarm ratio (0.57 against
  0.44). At 30 minutes it is below optical flow again (0.044 against 0.053).
- **`sevir_facl`: the loss helps even without Singapore data.** Used unchanged, it beats the
  original US model at the moderate and heavy levels at every lead, and is the best of all at
  heavy rain at 30 minutes. It is slightly below the original at any echo at every lead
  (0.635 / 0.524 / 0.398 against 0.637 / 0.537 / 0.421).
- **`nea_aug_cap`: only a partial fix for the light-rain over-forecast.** Any echo recovered to
  about optical-flow level (false-alarm ratio at 15 / 30 / 60 min 0.36 / 0.47 / 0.61, against
  0.42 / 0.55 / 0.72 for `nea_aug` and 0.26 / 0.36 / 0.49 for the US model) but stays below the
  US model, and the 60-minute moderate skill of `nea_aug` is gone (0.052 against 0.139).
- **`nea_corr`: no gain.** About the same as the plain fine-tune, below optical flow for heavy rain.
- **`nea_freeze`: no gain.** Nearly identical to the plain fine-tune, validation curve included
  (best validation MSE 0.005217 at epoch 1 against 0.005223; overfits from the second pass on).
- **Nothing is useful for heavy rain at 60 minutes.**

Training (`results/train_log_simvp_<name>.csv`), 0.16 to 0.53 s per step against 4.5 to 6.7 s on
the laptop CPU, 2.7 to 4.8 GB peak GPU memory:

| Run | Start | Epochs | Time | Checkpoint scored |
|---|---|---|---|---|
| `nea_freeze` | US model | 10 | 3.2 min | epoch 1 (validation MSE 0.00522) |
| `nea_aug_cap` | US model | 6 | 7.0 min | epoch 5 (weighted validation loss 0.01046, still falling) |
| `nea_corr` | new small model | 10 | 10.4 min, optical-flow step included | epoch 6 (0.00560) |
| `sevir_facl` | from scratch | 20 | 16.0 min | epoch 19, the last by design (0.00743) |
| `nea_facl` | `sevir_facl` | 10 | 3.6 min | epoch 9, the last by design (0.00568) |

Some runs overlapped on the one GPU, so the times are upper bounds.

Limits: one run and one seed each, no confidence intervals. The test period is two weeks of one
season, and heavy cells are 0.17% of the test cells, so the heavy-rain differences rest on few
cells. The facl runs keep their last epoch, not a validation-selected one. The guessed settings
(capped weights, frozen layers, corrector size, FACL alpha 0.1, the FACL schedule) are unchanged
from 4 Dec and untested against alternatives. `nea_aug_cap` was still improving at its last pass.

Check on the new machine: rescoring the three laptop checkpoints reproduces 1,276 of the 1,277
committed rows of `scores_nea.csv` exactly; one differs by 0.0001 (US model, GPU arithmetic).

Not checked: more seeds; longer `nea_aug_cap` training; other FACL alpha values; a larger cut of
the 240 km tiles; why `train.py bench` failed to exit on this machine (see `REPRODUCE.md`).

### FACL with the extra patches (`nea_aug_facl`, 7 Dec): no gain

`train.py train 6 nea_aug_facl sevir_facl`: the 4,291 samples of `nea_aug` (3,000 extra 240 km
patches, flips and quarter-turns) with the FACL loss. With `facl` the intensity weights are not
used, so this is "more Singapore data, sharper loss, no weights". 6 passes, 6.8 min, last pass
scored, one run, one seed.

CSI on the same test set. L = optical flow, FACL = `nea_facl`, A+F = `nea_aug_facl`.

| Level | 5 min L / FACL / A+F | 10 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|---|
| Any echo | **0.752** / 0.743 / 0.748 | 0.666 / 0.689 / **0.695** | 0.599 / 0.642 / **0.650** | 0.465 / 0.541 / **0.547** | 0.331 / 0.424 / **0.425** |
| Moderate or more | **0.637** / 0.562 / 0.598 | 0.467 / 0.502 / **0.521** | 0.353 / 0.431 / **0.438** | 0.183 / **0.244** / 0.224 | **0.061** / 0.054 / 0.009 |
| Heavy | **0.459** / 0.424 / 0.448 | 0.278 / **0.335** / **0.335** | 0.181 / **0.226** / 0.205 | **0.053** / 0.044 / 0.018 | **0.009** / 0.000 / 0.000 |

- **The extra patches made the model more cautious, not more skilful.** Heavy rain at 10 minutes:
  false-alarm ratio 0.46 against 0.53, hit rate 47% against 54%, CSI identical.
- Gains under 15 minutes for any echo and moderate rain are 0.005 to 0.02, within what another
  seed could produce (not measured). Beyond 15 minutes it is worse at the moderate and heavy
  levels, and at 60 minutes it forecasts almost no moderate rain (hit rate 0.9%).
- Worse with position tolerance (pooled scores below): 0.333 against 0.356 at 4 cells.
- The patches come from the same 3.5 months as the plain samples: more views of the same storms.
  **`nea_facl` stays the best model overall.**

### Under 15 minutes (7 Dec; rows were already in `scores_nea.csv`)

CSI at 5 / 10 / 15 minutes. P = persistence, L = optical flow, US = US model (MSE) unchanged,
US-F = `sevir_facl` unchanged, FACL = `nea_facl`.

| Level | P | L | US | US-F | FACL |
|---|---|---|---|---|---|
| Any echo | 0.745 / 0.649 / 0.582 | **0.752** / 0.666 / 0.599 | 0.734 / 0.683 / 0.637 | 0.746 / 0.688 / 0.635 | 0.743 / **0.689** / **0.642** |
| Moderate or more | 0.594 / 0.407 / 0.297 | **0.637** / 0.467 / 0.353 | 0.552 / 0.461 / 0.383 | 0.590 / 0.490 / 0.404 | 0.562 / **0.502** / **0.431** |
| Heavy | 0.425 / 0.233 / 0.146 | **0.459** / 0.278 / 0.181 | 0.321 / 0.217 / 0.136 | 0.413 / 0.270 / 0.194 | 0.424 / **0.335** / **0.226** |

- **At 5 minutes optical flow is best at every level; from 10 minutes `nea_facl` is.** A blend
  (optical flow first, the model from 10 minutes) is the obvious design. Not built or tested.
- Heavy rain, `nea_facl`: hit rate 75% / 54% / 32% at 5 / 10 / 15 minutes, false-alarm ratio
  0.51 / 0.53 / 0.57. About half of its heavy forecasts are wrong, cell by cell.
- This is cell-by-cell skill, not skill at the airfield or a sector. That has not been scored on
  NEA data (21 heavy events at the centre on 1 Dec, too few).

### Benchmark-style scores (7 Dec): the form used in the literature

`baselines.py` now also writes rows with `lead_min = all` (see its header): `CSI_pool1` is the
SEVIR protocol of Earthformer (Gao et al. 2022: counts summed over all samples, lead times and
cells; "mean" over thresholds is their CSI-M, for SEVIR over 16, 74, 133, 160, 181, 219), and
`CSI_pool4` / `CSI_pool16` are the same after max-pooling over 4 x 4 and 16 x 16 cells (the
CSI4-m / CSI16-m of the FACL paper, Yan et al. 2024; it does not say max or mean, max is assumed).
All earlier rows of both score files are unchanged (one SEVIR row differs by 0.0001 on the GPU).

Mean CSI over thresholds, all leads pooled:

| SEVIR, 1,578 test samples | No pooling | 4 cells (16 km) | 16 cells (64 km) |
|---|---|---|---|
| Persistence | 0.265 | 0.382 | 0.642 |
| Optical flow | 0.360 | 0.464 | **0.663** |
| SimVP, MSE | 0.389 | 0.404 | 0.466 |
| SimVP, FACL (`sevir_facl`) | **0.420** | **0.479** | 0.611 |

| NEA, 202 test samples | No pooling | 4 cells (6 km) | 16 cells (23 km) |
|---|---|---|---|
| Persistence | 0.242 | 0.333 | **0.552** |
| Optical flow | 0.258 | 0.345 | 0.533 |
| US model, MSE | 0.280 | 0.317 | 0.382 |
| Plain fine-tune | 0.262 | 0.294 | 0.338 |
| `nea_freeze` | 0.260 | 0.287 | 0.324 |
| `nea_corr` | 0.264 | 0.303 | 0.365 |
| `nea_aug` | 0.257 | 0.330 | 0.408 |
| `nea_aug_cap` | 0.286 | 0.331 | 0.373 |
| `sevir_facl`, unchanged | 0.296 | **0.365** | 0.492 |
| `nea_facl` | **0.313** | 0.356 | 0.401 |
| `nea_aug_facl` | 0.306 | 0.333 | 0.360 |

- **MSE-trained models lose to optical flow once position errors are tolerated**, on both
  datasets (4 cells: 0.404 against 0.464 on SEVIR). Only the FACL models beat it there.
- **At 16 cells nothing beats the no-training baselines.** They keep real intensities, which this
  score rewards. It is a very coarse window on these grids.
- **The gain from Singapore fine-tuning is not robust:** `nea_facl` leads without pooling, the
  US-only `sevir_facl` leads at both pooled scales.
- The pattern matches the FACL paper (their SimVP on SEVIR: CSI-M 0.399 with MSE, 0.410 with FACL;
  CSI16-m 0.396 and 0.518): pooling barely helps the MSE model and helps the FACL model a lot.

**These numbers are not comparable with published ones.** Published SEVIR results are for
384 x 384 frames at 1 km and the full dataset (Earthformer reports CSI-M 0.261 for persistence and
0.442 for its own model); ours are for 96 x 96 at 4 km from three of fourteen files, and block
averaging lowers peak values. Our no-pooling figures landing near the published ones is not
evidence of a match. A like-for-like result needs the full-resolution run (137 GB more download,
training time not measured). Nothing published uses the NEA data.

### Verdict on the data-scarcity question (7 Dec)

Which technique best overcomes the lack of Singapore data? On this evidence: **lean on the US
data, trained with the FACL loss.** The US model transfers unchanged; FACL is the largest single
gain and needs no Singapore data; fine-tuning on Singapore data adds little on top and not
robustly; extra patches, weights, partial freezing and the optical-flow corrector gave no clean
win. The clear cases are unlikely to flip with more seeds; the close ones (whether Singapore
fine-tuning helps at all on top of FACL) could. The 3.5 months of Singapore data is too little
to teach the model anything the US storms did not, and no data trick here changed that.

Hong Kong data (HKO-7) was looked at as a closer climate: not an open download. It is released to
universities and research institutes on a signed undertaking (project-only use, confidentiality,
Observatory officers as co-authors on any paper, a free licence to the method and source code;
form dated 2018, terms as read on 7 Dec, size not stated). Not pursued.

## Data-stretching test on NEA data (3 Dec): mixed result

Four techniques applied together to the NEA fine-tune (`train.py train 6 nea_aug sevir`):
(1) 3,000 extra 96 x 96 training patches cut from the 240 km frames (of 26,709 rainy tiles available),
(2) random quarter-turns and mirroring, (3) loss weighted by observed intensity (1/2/5/10/30),
(4) 2,400 of the 3,000 patches chosen because they contain Moderate or heavier echo.
Start = the US-trained model. 4,291 training samples, 6 passes, 2 h 43 min on the laptop CPU, one
run, one seed. Best checkpoint = pass 5 (chosen on weighted validation loss). Test set unchanged:
202 samples of the 70 km view, 16 Nov to 1 Dec 2026.

CSI on the test set (higher is better). P = no change, L = optical flow, US = US model unchanged,
FT = plain fine-tune (1 Dec), AUG = this run.

| Level | Lead | P | L | US | FT | AUG |
|---|---|---|---|---|---|---|
| Any echo | 15 min | 0.58 | 0.60 | **0.64** | 0.63 | 0.55 |
| Any echo | 30 min | 0.46 | 0.47 | **0.54** | 0.52 | 0.43 |
| Any echo | 60 min | 0.34 | 0.33 | **0.42** | 0.41 | 0.28 |
| Moderate or more | 15 min | 0.30 | 0.35 | 0.38 | 0.38 | **0.43** |
| Moderate or more | 30 min | 0.14 | 0.18 | 0.20 | 0.15 | **0.29** |
| Moderate or more | 60 min | 0.06 | 0.06 | 0.05 | 0.00 | **0.14** |
| Heavy | 15 min | 0.15 | **0.18** | 0.14 | 0.13 | 0.14 |
| Heavy | 30 min | 0.04 | **0.05** | 0.03 | 0.01 | 0.03 |
| Heavy | 60 min | 0.00 | **0.01** | 0.00 | 0.00 | 0.00 |

- **Moderate rain: clearly better.** It is the first model here that still has skill at Moderate
  level 60 minutes ahead. It finds far more of it (hit rate at 30 min 0.51 against 0.17 to 0.29
  for the others) at a false-alarm ratio of 0.60 (US model 0.46, optical flow 0.67).
- **Any echo: clearly worse, below "no change".** The model now paints rain too widely: hit rate
  0.90 to 0.92 but false-alarm ratio 0.42 / 0.55 / 0.72 at 15 / 30 / 60 min (US model 0.26 / 0.36 /
  0.49). This is the expected price of the intensity weights, which punish a missed echo more
  than a false one.
- **Heavy rain: no improvement.** Still at or below optical flow, and nothing at 60 minutes.
  Heavy cells are 0.35% of the patch targets; the techniques did not fix that.
- **Not a clean win.** Which model is "best" now depends on the level that matters. For a
  controller display, the over-forecast of light rain would have to be fixed first.

Limits: the four techniques were run together, so the gain and the loss cannot be assigned to one
of them (the over-forecasting most likely comes from the weights; that is an inference, not
tested). Weights were taken from the HKO-7 benchmark and not tuned. Validation loss was still
moving at the last pass, so 6 passes may be too few. Only 3,000 of 26,709 tiles were used. The
test period is two weeks of one season.

Windows note: PyTorch was blocked by Smart App Control on 3 Dec from about 11:25, worked again by
21:17, and the run completed. At scoring time Windows blocked one pysteps extension (`_vet`,
never used here); scoring was run with a stand-in for that one module, and it reproduced every
earlier row of `scores_nea.csv` exactly. If `baselines.py` fails with "Application Control
policy has blocked this file", retry later; nothing in the project is damaged.

## Status

| Phase | State |
|---|---|
| 0 Environment | Done |
| 1 US data (SEVIR) | Done: 10.3 GB, 1,400 usable events, 4,200 samples |
| 2 Common format | Done for both datasets |
| 3 Baselines | Done: scored on both test splits |
| 4 SimVP | Done on SEVIR: trained 12 epochs on CPU, scored on the same test set as the baselines |
| 5a Visibility at Changi | Done: 516 heavy-rain events classified |
| 5b Baseline skill at Changi | Done: by class (all years) and for every issue time in 2024 |
| 5c SimVP on NUS | Not done (dropped) |
| 6 Resource verdict | Done: three measured timings, GPU figures are estimates |
| Controller-style figures | Done: one land-arrival and one sea-arrival example from 2024 |
| Monday report | Done: `outputs/monday_report.md` |
| NEA radar (sea-covering) experiment, 1 Dec | Done: converted, SimVP fine-tuned and scored. Fine-tuning did NOT help |
| Four literature techniques on a GPU, 7 Dec | Done: six runs trained and scored. FACL loss helped; freeze, cap, corrector and extra patches did not |
| Benchmark-style scores (CSI-M, pooled CSI), 7 Dec | Done for SEVIR and NEA. Form matches the literature; numbers not comparable until a full-resolution SEVIR run |
| 7 Improvement loop | Not done |

## Satellite check (2 Dec): can public satellite data fill the sea blind spot?

Small test: 112 Changi heavy-rain events from January 2020 to March 2021 only.

**What was tested** (`scripts/himawari.py`, `results/himawari_visibility.csv`): NOAA's public
Himawari-8 rainfall-rate product (an estimate in mm/h from infrared cloud-top temperatures, 2 km,
every 10 minutes). For each NUS heavy-rain event at Changi, the scans at onset, 30 and 60 minutes
before, and a control scan 3 days earlier. "Seen" = at least 2 pixels at or above a threshold
within 15 km of a point. The upstream point is Changi moved back along the storm motion from 5a.

| Where and when | Threshold | Events | Control (3 days earlier) |
|---|---|---|---|
| Around Changi at onset (NUS says the box is heavy) | 1 mm/h | 62.5% | 19.6% |
| | 5 mm/h | 18.8% | 5.4% |
| | 10 mm/h | 10.7% | 0% |
| Upstream, 30 min before, sea-side events (61) | 1 mm/h | 49.2% | 21.3% |
| Upstream, 30 min before, land-visible events (28) | 1 mm/h | 57.1% | 14.3% |
| Upstream, 60 min before, sea-side events (76) | 1 mm/h | 42.1% | 19.7% |

- **The product carries some signal but is weak.** It shows rain upstream of about half the
  sea-side events 30 minutes ahead, against one in five by chance.
- **It misses a third of storms even when they are over Changi**, and almost never reports
  them as heavy: when NUS has at least 10% of the box at 30 mm/h, the satellite product shows
  10 mm/h anywhere within 15 km in only 11% of cases.
- So this ready-made product cannot stand in for radar. It might still help as an extra input.
- This tested NOAA's derived rain estimate, NOT the raw infrared images. A model trained on raw
  cloud-top temperatures could do better or worse; untested.

Limits of this check:
- **Placement, verified afterwards (see the raw infrared test below):** pixel positions come
  from the standard Himawari projection formula. The same formula applied to raw infrared files
  reproduces an independent decode to the exact pixel, so the weak result here is the product,
  not a positioning error.
- Parallax (about 10 km for a high cloud top at Singapore) is not corrected; the 15 km disc is
  meant to absorb it.
- Only 464 of 1,196 requested scans exist in the small format. From April 2021 the product's
  files are renamed and 68 MB each (about 50 GB for the rest of the sample), so 2021-04 to
  2022-12 was not fetched. The product does not exist for 2023 and 2024 (Himawari-9 bucket).
- Raw infrared images do exist for all of 2020 to 2024 (about 6 MB per scan for the two strips
  over Singapore).

**Raw infrared test (2 Dec, evening)** (`python scripts/himawari.py fetch ir`, `check ir`,
`results/himawari_visibility_ir.csv`): band 13 brightness temperature, 497 of the 516 Changi
events from 2020 to 2024 (2,039 of 2,064 scans exist). "Seen" = at least 2 pixels at or below
a temperature within 15 km.

Decoder check: my reader for the raw format agrees with the decoded examples in the
user-supplied zip to 0.01 K (correlation 0.9999 and 0.9998 on two scans), and the agreement is
best at zero pixel shift. Decoding and placement are verified against an independent decode.

| Where and when | 235 K or colder: events / control | 220 K or colder: events / control |
|---|---|---|
| Around Changi at onset (NUS says the box is heavy) | 69.4% / 28.6% | 45.5% / 15.7% |
| Upstream, 30 min before, sea-side events (262) | 58.4% / 30.5% | 38.9% / 15.3% |
| Upstream, 30 min before, land-visible events (134) | 65.7% / 26.1% | 47.8% / 12.7% |
| Upstream, 30 min before, formed in place (101) | 44.6% / 30.7% | 21.8% / 17.8% |
| Upstream, 60 min before, sea-side events (336) | 48.2% / 28.3% | 33.0% / 14.0% |

- **Raw infrared is no better than NOAA's rainfall product as a detector.** Both sit about 25
  to 30 percentage points above chance. Sea-side storms show deep cold cloud upstream 30
  minutes ahead in 58% of cases, but so do 31% of ordinary times.
- **Three in ten heavy-rain onsets at Changi have no deep cold cloud within 15 km at all**, so a
  cloud-top view cannot see them however it is processed with a fixed temperature threshold.
- "Formed in place" events show almost no upstream signal (45% against 31%), as expected.
- **Conclusion for option 1:** satellite images contain real but modest information about storms
  approaching over the sea. They are not a substitute for radar. A model could still extract
  more than a fixed threshold does (cooling rates, texture, several bands); that is untested,
  and the result here does not make a strong case for building the full dataset first.

Not checked: other infrared bands or band differences; cooling rate between scans; a parallax
correction; a different search radius; events as defined by the airport reports.

## NEA radar experiment (1 Dec): first test on data that sees the sea

Small test: 202 test samples from two weeks (16 Nov to 1 Dec 2026), one training run. It ranks
methods on this fortnight; it does not establish skill for other seasons.

**Data** (`scripts/prep_nea.py`): the collector's 70 km radar archive, 39,472 frames from
16 Jul to 1 Dec 2026, 409 of 39,881 five-minute slots missing. Every visible pixel is one of the
33 colours in NEA's legend (checked on all frames), so each pixel converts exactly to a level
1 to 33. No pixel shows an echo in more than half the frames, so no clutter mask was needed.
Reduced from 480x480 (about 290 m) to 96x96 cells (about 1.46 km), 140 km across, centred
2 km from Changi. Stored as level x 255/33. Samples: train 1,291 (16 Jul to 31 Oct, a start
every 30 min), validation 202 (1 to 15 Nov), test 202 (16 Nov to 1 Dec), hourly starts.
NEA gives class names, not mm/h: Light from level 1, Moderate from 17, Heavy from 26.

**CSI on the test set** (`results/scores_nea.csv`, `fig_scores_nea.png`,
`fig_examples_scores_nea.png`). P = persistence, L = Lucas-Kanade, U = SimVP trained on US
storms and used unchanged, F = the same model fine-tuned on NEA data.

| Level (share of test cells) | 15 min P / L / U / F | 30 min P / L / U / F | 60 min P / L / U / F |
|---|---|---|---|
| Any echo (15.2%) | 0.58 / 0.60 / 0.64 / 0.63 | 0.46 / 0.47 / 0.54 / 0.52 | 0.34 / 0.33 / 0.42 / 0.41 |
| Moderate or more (1.2%) | 0.30 / 0.35 / 0.38 / 0.38 | 0.14 / 0.18 / 0.20 / 0.15 | 0.06 / 0.06 / 0.05 / 0.00 |
| Heavy (0.17%) | 0.15 / 0.18 / 0.14 / 0.13 | 0.04 / 0.05 / 0.03 / 0.01 | 0.00 / 0.01 / 0.00 / 0.00 |

- **Fine-tuning did not help. The fine-tuned model is equal to or worse than the unchanged US
  model at every level and lead time**, and at 60 minutes it forecasts almost no moderate rain
  at all (hit rate 0.1% against 6% unchanged and 11% for the baselines). Negative result.
- **The US-trained model transfers without any Singapore training** for rain / no rain: best of
  the four at every lead (0.54 against 0.47 at 30 minutes), and best at the moderate level at
  15 and 30 minutes.
- **For heavy cells nothing beats optical flow**, and nothing is useful beyond 15 minutes. Both
  SimVP versions find fewer heavy cells than the baselines (hit rate at 15 minutes 14 to 15%
  against 26 to 27%).
- **Optical flow now beats persistence at the moderate level** (0.35 against 0.30 at 15 minutes,
  0.18 against 0.14 at 30), which it did not on the land-only NUS data. Only 5% of the forecast
  cells at 30 minutes and 8% at 60 depend on areas outside the view, against 16% and 25% on NUS.
  This is consistent with the Phase 5 conclusion that seeing the sea helps, on a different
  dataset, season and scale, so it is supporting evidence and not a controlled comparison.

**Fine-tuning run** (`results/train_log_simvp_nea.csv`): started from the best US checkpoint,
learning rate 3e-4 (a third of the original, not tuned), 10 epochs of 80 steps, 4.5 to 6.7 s
per step, 82 minutes in total, 5.7 GB peak RAM. Validation MSE was best after epoch 1 (0.00522)
and rose afterwards while training MSE kept falling (0.0056 to 0.0034): overfitting from the
second epoch on. The epoch-1 checkpoint is the one scored.

Why fine-tuning hurt is NOT established. Candidates, untested: too little data (1,291
overlapping samples from 3.5 months); the mean-squared-error loss, which rewards forecasting
nothing when moderate and heavy cells are 1.2% and 0.17% of the data; the learning rate.

Not checked: the 240 km range; a from-scratch model on NEA data; a loss weighted towards heavy
rain; a Changi-box analysis on this data (21 heavy events at the centre, too few); whether the
33 legend steps are evenly spaced in intensity; score uncertainty.

## Phase 5 result: is land-only data enough around Changi?

**Short answer: no, not for 30 to 60 minute warnings of heavy rain at Changi, and seeing the
sea would be necessary but is not shown to be sufficient.**

Definitions (placeholders, chosen from the data):
- **Changi box:** land cells within 5 km east-west and north-south of 1.36 N, 103.99 E.
  266 land cells of 500 m (of 400 in the square; the rest is sea).
- **Box rain:** the rain rate exceeded by the wettest 10% of the box's cells (90th percentile).
- **Heavy-rain event:** box rain reaches 30 mm/h after at least 60 minutes below it. So "heavy"
  means at least 10% of the box (about 6.7 km2) at 30 mm/h or more.
- **Why 30 mm/h on the 90th percentile:** among 5-minute frames with rain at the box (box rain
  >= 1 mm/h, 7.5% of all frames) 30 mm/h is about the 95th percentile (50th 3.7, 75th 9.0,
  90th 21.0, 95th 31.9, 99th 54.5 mm/h). It gives 516 events in five years (103 a year,
  on 442 days), 38 hours a year of heavy rain, 22 minutes per event on average. Using the box
  maximum instead would fire on 914 of 1,827 days, driven by single cells.

**5a, how the 516 events arrived** (`fig_5a_breakdown.png`, `results/changi_5a_summary.csv`,
`results/changi_events.csv`):

| Minutes before onset | Visible upstream over land | Upstream is masked sea | Formed in place |
|---|---|---|---|
| 15 | 59.5% | 29.5% | 11.0% |
| 30 | 26.9% | 52.5% | 20.5% |
| 60 | 8.1% | 67.6% | 24.2% |

- The 2024 test year alone (103 events) gives the same picture: 58 / 33 / 9% at 15 minutes,
  28 / 52 / 19% at 30, 11 / 67 / 22% at 60.
- By month (30 minutes before): the sea share is highest in January (79%, 33 events) and
  August (73%, 52 events) and lowest in October (36%) and April (38%). By time of day it is
  between 42% and 58% in every 3-hour block; most events start between 12:00 and 18:00
  (254 of 516). Counts per month are 30 to 60, so month-to-month differences are indicative only.
- Direction the storms came from (motion at onset): NW 77, W 65, N 58, SW 58, S 57, NE 51,
  SE 40, E 30, and 80 slower than 5 km/h. No single dominant direction.
- A simpler check that needs no motion estimate: significant rain (4 or more cells at
  10 mm/h) was somewhere on land within 20 km of Changi, outside the box, before 82% of events
  at 15 minutes, 72% at 30 and 49% at 60. Rain is often visible somewhere on the island; it is
  much less often visible where the Changi storm is coming from.

How the classes are decided: one motion vector is estimated at onset, followed backwards for
15, 30 or 60 minutes to an upstream point, and the 5 km disc around that point is inspected.
"Sea" = under half of the disc is observed land. "Land" = observed and it already held 4 or
more cells at 10 mm/h. "In place" = observed and it did not.

**These shares depend strongly on the motion estimate.** With pysteps Lucas-Kanade (median
speed 1.8 km/h at these onsets) the first pass gave 32% land, 2% sea, 66% in place at 30
minutes. A direct correlation search between frames 15 minutes apart gives a median of
16.5 km/h (10th to 90th percentile 3.4 to 34.2), which is physically plausible, and it raises
the correlation between the two frames from 0.45 (no shift) to 0.69 (median over 80 events).
The table above uses the correlation motion. About 7% of events sit at or near its 38 km/h search
limit. Lowering "significant rain" to 1 mm/h moves the 30-minute split to 39 / 53 / 9%: the sea
share does not change, the land and in-place shares trade places.

**5b, skill at the Changi box** (`fig_changi_skill.png`, `results/changi_skill.csv`):

Share of event onsets that the forecast warned of (heavy rain forecast at the box at any time
in the forecast's 60 minutes), extrapolation with the correlation motion, 2020 to 2024:

| Forecast issued | Visible over land | From masked sea | Formed in place |
|---|---|---|---|
| 15 min before onset | 17.9% (55 of 307) | 5.9% (9 of 152) | 7.0% (4 of 57) |
| 30 min before onset | 17.3% (24 of 139) | 3.3% (9 of 271) | 5.7% (6 of 106) |
| 60 min before onset | 7.1% (3 of 42) | 0.9% (3 of 349) | 2.4% (3 of 125) |

- **The key number:** events arriving from the sea side are warned about 3 to 5 times less
  often than events visible over land (3.3% against 17.3% at 30 minutes).
- **The bigger finding: even the visible events are mostly missed.** 83% of land-arrival
  events get no heavy-rain warning 30 minutes ahead. Extrapolation moves rain without
  strengthening it, and these events are by definition ones where the box was not yet heavy.
- Lucas-Kanade extrapolation warned of 2.7% of all onsets at 15 minutes, 0.4% at 30 and none
  at 60. Persistence can never forecast an onset (0%, by construction).
- At onset, 46% of the box's inflow (30-minute forecast, correlation motion) came from cells
  nobody observed; 56% for sea-side events, 35% for land arrivals.

Is the box heavy? Every 5-minute issue time in 2024 (105,396 issue times, 478 heavy frames):

| Lead | Persistence hit / false alarm | Lucas-Kanade | Correlation motion |
|---|---|---|---|
| 5 min | 69% / 31% | 69% / 29% | 64% / 26% |
| 15 min | 47% / 53% | 45% / 52% | 40% / 47% |
| 30 min | 22% / 78% | 20% / 78% | 15% / 71% |
| 60 min | 6% / 94% | 4% / 95% | 4% / 90% |

Hit = share of heavy frames that were forecast; false alarm = share of heavy forecasts that
were wrong. No baseline is useful for heavy rain at the box beyond about 15 minutes, and none
beats persistence. These frames are strongly correlated in time, so the effective sample is
closer to the 103 events of 2024 than to 478.

**Motion check that explains the Phase 3 negative result in part**
(`results/motion_check_nus_val.csv`, 253 validation samples from 2023, run inline, script not kept):
Lucas-Kanade badly underestimates motion on this data (median 2.8 km/h over the samples), which
is why it scored like persistence in Phase 3. But the faster correlation motion (11.7 km/h) does
not score better: CSI at 10 mm/h is 0.33 / 0.16 / 0.03 at 15 / 30 / 60 minutes against
0.34 / 0.17 / 0.08 for Lucas-Kanade and 0.33 / 0.16 / 0.08 for persistence. Moving the rain at
a realistic speed carries it off the observed land and pulls in unobserved sea, which is scored
as dry. Why Lucas-Kanade reads so slow here was not investigated (the static coastline mask is
the suspected cause).

**Conclusion.**
- Land-only data is enough to *see* an approaching storm for about 60% of heavy-rain events
  15 minutes ahead, 27% at 30 minutes and 8% at 60 minutes.
- For about half the events at 30 minutes and two thirds at 60 minutes the upstream area is
  masked sea. A radar product covering the sea is needed before any method can warn of those.
- Seeing them is not enough with these baselines: extrapolation warned of only 17% of the
  events it could see. A method that predicts growth is needed as well. Whether SimVP does
  that on Singapore data is untested (5c not done).

Not checked in Phase 5: SimVP on NUS; cell-by-cell scores inside the box; events crossing the
start of the record (none dropped in practice beyond the first two hours); any definition of
"adverse weather" from an operational source; sensitivity to the box size and to the 5 km disc.

**Controller-style example figures** (illustrations from 2024 data, not a live product):
- `fig_controller_view_land_arrival.png`: issued 23:10 on 20 Sep 2024, onset 23:40. The
  strongest of the only 3 (of 29) land-arrival events in 2024 where the forecast warned at all.
  The forecast says heavy at the airfield in about 60 minutes; it actually arrived in 30.
- `fig_controller_view_sea_arrival.png`: issued 16:00 on 28 Nov 2024, onset 16:30. The
  strongest of the 54 sea-side events of 2024; the forecast warned of none of the 54. It shows
  "Clear" at the airfield while heavy rain arrived.
- Sectors with under 25% observed land show "No data" (north-east, north, east, south-east,
  south). Forecast cells note when 25% or more of their inflow was unobserved.
- `fig_controller_view_us_sevir.png`: the same layout for one US storm (SEVIR test event S852247,
  12 Sep 2019), forecast by the trained SimVP. SEVIR patches are not tied to an airport, so the
  centre of the 384 km patch stands in as the "site" (16 km box, 4 km cells), with eight fully
  observed sectors from 8 to 60 km. States use VIL pixel levels (rain 16, heavy 133), not mm/h.
  SimVP forecast heavy rain at the site in 45 minutes and it arrived in 45. Over all 1,578 test
  windows its hit / false-alarm rates for "site is heavy" are 79% / 5% at 15 minutes, 58% / 12%
  at 30 and 38% / 9% at 60 (`results/controller_us_skill.csv`); it warned of 192 of the 454
  windows with a heavy-rain onset, and the figure shows the strongest of those 192. These US
  numbers are for SimVP and are not comparable with the Singapore baseline numbers: different
  data, units, cell size and method.
- The hit and false-alarm row uses the 2024 box-level numbers above. Selection rules and
  headlines are in `results/controller_examples.csv`.

## Phase 6 result: laptop or lab GPU?

Measured on this laptop (6 CPU threads, SimVP with 4.81 M parameters, `train.py bench`):

| Grid | Batch | Seconds per sample | Peak RAM |
|---|---|---|---|
| 96x96 (SEVIR at 4 km) | 16 | 0.251 | 5.9 GB |
| 64x112 (NUS at 500 m) | 16 | 0.192 | 4.3 GB |
| 384x384 (SEVIR at 1 km) | 1 | 4.24 | 5.3 GB |
| 384x384 | 2 | 4.04 | 10.1 GB |

Full resolution costs 16 to 17 times more per sample, in line with 16 times more pixels.

Arithmetic (`results/resource_estimate.csv`); everything below is an estimate:
- **Full SEVIR at 1 km on the laptop:** the catalogue has 12,182 training-period VIL events,
  x 3 windows = 36,546 samples. 36,546 x 4.04 s = 41 hours per epoch; 20 epochs = 34 days.
  Memory: about 4.8 GB per extra sample in the batch, so batch 16 would need about 77 GB
  against 23 GB installed. Not feasible.
- **Full SEVIR at 4 km on the laptop:** 36,546 x 0.251 s = 2.5 hours per epoch, 51 hours for
  20 epochs. Feasible over a weekend, needs 137 GB more download.
- **NUS at 500 m on the laptop:** 5,996 x 0.192 s = 19 minutes per epoch, 6.4 hours for
  20 epochs. Feasible overnight.
- **NUS at 100 m on the laptop:** 23 times more pixels, about 7.4 hours per epoch. Not practical.
- **Lab GPU:** NOT measured. Assuming one 24 GB GPU is 20 to 50 times faster than this CPU for
  a convolutional model (an assumption; it should be replaced by a 10-minute benchmark on the
  actual machine), full SEVIR at 1 km is 0.8 to 2.1 hours per epoch, 16 to 41 hours for
  20 epochs, 3.4 to 8.5 days for 100.

**Recommendation:** keep the laptop for data preparation, baselines, the Changi analysis and
SimVP on NUS at 500 m. Use a lab GPU for anything at full SEVIR resolution, for NUS at 100 m,
and for comparing several model sizes or seeds, which the laptop cannot do in useful time.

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

Disk used by this job: 10.8 GB of the 20 GB budget (9.6 GB SEVIR raw, 1.1 GB converted, 0.07 GB checkpoints). Unchanged by Phases 5 and 6.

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
- **NUS units, checked 29 Nov:** with mm per 5 minutes the yearly land-average total is 2,723 to
  3,076 mm for 2020 to 2024. With mm/h it would be 12 times less, which is impossible for
  Singapore, so the assumption stands. No official gauge total was fetched to compare against.
- **Checked against airport weather reports, 2 Dec** (`scripts/check_metar.py`, using Changi METAR
  reports 2020 to 2024 from the Iowa Environmental Mesonet archive, supplied by the user, not in the repo):
  around the 797 reports of heavy rain at the airport, the NUS Changi-box rain within 30 minutes was at
  least 1 mm/h for 100%, at least 10 mm/h for 93% and at least 30 mm/h for 65% (median 37.8 mm/h).
  If the NUS clock were UTC those figures fall to 24%, 9% and 4%, the same as a 3-day-shifted control.
  So the NUS clock is Singapore time: this is now verified, not assumed.
  The same check on the heavy-rain rule: 71% of the 406 airport heavy-rain episodes have one of the 516
  NUS events nearby, 57% of NUS events have a heavy-rain report nearby, and 84% have a heavy-rain or
  thunderstorm report. The two definitions overlap well but are not the same thing.
- **NUS time is UTC+8.** Used for the time-of-day chart in Phase 5a. If the files are in UTC the
  afternoon peak (12:00 to 18:00) would really be 20:00 to 02:00, which is not plausible for
  Singapore convection, so the assumption looks right.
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

The report is written. Later: 5c (SimVP on NUS at 500 m, about 6 hours of laptop training), and find out why
Lucas-Kanade reads motion so low on the NUS fields.
