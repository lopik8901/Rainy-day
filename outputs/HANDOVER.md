# Handover: where the project stands and how to continue

Written 10 December 2026, for continuing without an AI assistant. Read this first, then
`report_update_2026-12-10.md` for the results in plain language. `PROGRESS.md` has every detail and
`REPRODUCE.md` the exact commands used so far.

## 1. The state in five lines

- **Scope:** rain nowcasts 0 to 15 minutes ahead around Changi, from NEA radar (data.gov.sg).
- **Best model:** `nea_facl_short`: SimVP trained on US radar, then on Singapore radar, with the FACL
  loss, on the first 15 minutes only. It beats optical flow at every rain level on two separate test
  periods. Against stronger training-free methods (LINDA, S-PROG) it is ahead on the first period and
  only level on the second. It is one training run.
- **Product:** `scripts/atco.py` turns a forecast into a status board for the airport and its approach
  areas, and has a live mode that reads the collector's newest frames.
- **Honest limits:** 3.5 months of local data; two test periods from the same season; at the airport
  itself too few events to prove anything; heavy-rain onsets are mostly missed by every method.
- **Nothing here is operational.** Area definitions and thresholds are placeholders to agree with
  controllers.

## 2. What to do next, in order

| # | Task | Where | Time | Why |
|---|---|---|---|---|
| 1 | Confirm the 0 to 15 minute scope and show the status board to the supervisor | `fig_atco_example_*.png`, `report_update_2026-12-10.md` | a meeting | Everything else depends on whether this is the product wanted |
| 2 | Run the queued training | desktop, follow `NEXT_RUNS.md` group by group | about 2 h 20 min in all | Group 1 (three independent repeats of the 15-minute model) is the most important: the headline model is still one run |
| 3 | Copy new model files into `checkpoints/`, commit, pull on the laptop, copy to `<data root>/ckpt/` | both | minutes | The second test period (`nea2`) exists only on the laptop |
| 4 | Score the new models on both periods and rerun the uncertainty analysis | laptop, commands in section 3 | about 15 min | Decides which model the product should use |
| 5 | Rebuild the second test period as more radar arrives | laptop, `python scripts/prep_nea2.py` | 1 min | Each week adds about 6 rain days; the airport needs many more events |
| 6 | Send the data request to the Meteorological Service Singapore | `mss_data_request_draft.md` | an email | More local data is the main limit. The right contact is not confirmed |
| 7 | Agree warning areas, thresholds and the meaning of NEA's Moderate and Heavy classes with someone operational | `lit_atc_products.md`, area table at the top of `atco.py` | a meeting | The areas and the 10% rule are guesses |

## 3. Commands you will need

Run from the repository folder. On the laptop use `.venv\Scripts\python`; on the desktop the Python you
used on 9 December.

```
python scripts/train.py check                          self-check of every training option, no data needed
python scripts/baselines.py nea  --simvp=A,B --tag=next    score models A and B on test period 1
python scripts/baselines.py nea2 --simvp=A,B --tag=next    the same on test period 2 (laptop only)
python scripts/short_range.py                          day-resampling intervals, model combinations, cut values
python scripts/extra_baselines.py                      the model against LINDA, S-PROG and other extrapolation methods (25 min)
python scripts/prep_nea2.py                            rebuild test period 2 from the newest radar frames
python scripts/atco.py verify nea2                     area warning scores for the status board
python scripts/atco.py cache nea2                      rebuild the saved forecasts the next command reads (resumable)
python scripts/atco.py step5                           warning scores with the board refreshed every 5 minutes
python scripts/atco.py examples                        the three example displays
python scripts/atco.py live                            status board from the newest radar frames -> outputs/live/
```

- `--tag=next` writes `next_<dataset>.csv` and keeps the main score files unchanged. Keep it.
- To use a different model in `short_range.py` or `atco.py`, change `SHORT` / `RUNS` at the top of
  `short_range.py`, or pass the model name as the last argument to `atco.py verify`.
- If the best cut values change, copy the ones `short_range.py` prints into the `CUT` table in `atco.py`.

## 4. Rules that protect the results

- **Do not rerun `python scripts/prep_nea.py`** without arguments. It would rebuild the Singapore data
  from all frames, move the train / validation / test boundaries' contents and change every score.
- **Do not train on, or pick settings from, test period 2.** It is the only data no model has seen. A
  `deploy` model is trained on test period 1, so score it on `nea2` only (the scorer refuses otherwise).
- **Choose anything adjustable on the validation period** (1 to 15 November), as the cut values were.
- **Keep old run names unchanged.** New behaviour goes behind new option names, so earlier scores can
  be reproduced.
- **Leave the radar collector alone** (`scripts/nea_collect.py` and its scheduled task). It only needs
  the laptop to be on.
- **Never commit data.** Model files are the one exception and go in `checkpoints/`.
- **Report only numbers you computed**, with the number of events next to them when it is small.

## 5. Where things are

| Thing | Place |
|---|---|
| Code | `scripts/` (headers of `train.py`, `baselines.py`, `atco.py` explain their commands) |
| Model files | `checkpoints/simvp_<name>/best.pt` in the repository; the code reads `<data root>/ckpt/simvp_<name>/best.pt` |
| Data root | `%USERPROFILE%\rainy-day-data`, or the folder in `RAINY_DATA_DIR`. Not in git |
| Radar archive | `<data root>/nea/radar/` on the laptop, written by the collector |
| Test period 2 | `<data root>/proc/nea2/` on the laptop (22 MB; copy the folder to the desktop to score there) |
| Scores | `outputs/results/*.csv` |
| Literature | `outputs/lit_atc_products.md`, `outputs/lit_short_range_methods.md` |

## 6. Known weak points, most important first

1. **The headline model is one training run.** `NEXT_RUNS.md` group 1 fixes this.
2. **Stronger baselines nearly match it.** LINDA and S-PROG close about half the gap and are level on the
   second period. On the status board LINDA warns of new heavy rain about twice as often as the model
   (26 against 12 of 42 onsets). Compare every new model with them (`extra_baselines.py`, and
   `atco.py cache <ds> --extra=LINDA`), and consider LINDA itself for the product.
3. **Too few airport events.** Two new Heavy onsets at the airport circle in about 40 days, and 19 Moderate ones. Only more months of data, or an archive from MSS, can change this.
4. **One season.** Both test periods are late November to early December (north-east monsoon).
5. **Position tolerance.** When errors of about 23 km are allowed, optical flow and "no change" beat every
   trained model. The model is better at exact cells, not at roughly where it rains.
6. **Map position** of the radar image is taken from the API's boundary box and not checked against a
   landmark. The 70 km and 240 km products do agree with each other to about 1 km. Check against a
   coastline before trusting the airport circle.
7. **Class meaning.** NEA's Moderate and Heavy colour classes have no confirmed dBZ or mm/h values.
8. **The clutter mask is empty** (no pixel is filtered). Probably harmless, not investigated.
9. **Live mode goes stale after one missed radar frame**, for up to an hour, because it needs 13
   consecutive frames.
10. **Untuned guesses** in the next-run code: the probability-loss weights, the soft-CSI weight, the area
   sizes and the 10% status rule.
