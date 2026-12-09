# Rain nowcasting for Changi: update, 10 December 2026

This follows the report of 30 November (`monday_report.md`). That report ended with "SimVP on
Singapore data is untested". It has now been tested.

**Read this first.** These are still small-scale results: a small model, a 96 x 96 grid, 3.5 months
of Singapore radar, and one two-week test period. They are good enough to rank methods. They are
not final forecast skill.

---

## Summary

| # | Question | Answer |
|---|---|---|
| 1 | Does a trained model beat optical flow on Singapore radar? | **Yes at 10 and 15 minutes ahead, in four out of four training runs, at every rain level. No at 5 minutes** for the standard model. |
| 2 | Is it useful at 30 to 60 minutes? | **Not for heavy rain.** No method here forecasts heavy rain usefully at 60 minutes. |
| 3 | What made the difference? | **A different training loss (FACL)**, which keeps forecasts sharp. Three other techniques gave no clear gain. |
| 4 | Is 3.5 months of Singapore data enough? | **No.** It adds little beyond a model trained on US data. More local data is the main limit. |

**Proposed scope change, for your decision:** focus the project on nowcasts **0 to 15 minutes
ahead**. That is the range where the results show real skill. Whether 15 minutes of warning is
useful to controllers has not been checked and is a question for someone operational.

---

## 1. What was done since 30 November

- **Singapore radar that covers the sea.** The project collects NEA radar images from the public
  data.gov.sg service. The coloured images were decoded into intensity grids: 1,291 training
  samples, 202 validation and 202 test samples (test period 16 November to 1 December 2026).
- **A model trained on US radar, then adjusted to Singapore.** The same SimVP model as before is
  first trained on US storms, then training continues on the Singapore samples at a lower
  learning rate.
- **Four techniques from the research literature**, each tried once: a sharper training loss
  (FACL), freezing part of the model, gentler loss weights, and a small model that corrects optical
  flow. Extra training samples cut from the wider 240 km radar were also tried.
- **Repeat runs.** The best model was trained four times with different random starting points,
  to see whether its lead is real or luck.
- Training now runs on a desktop graphics card: 3 to 16 minutes per run, against hours on the laptop.

---

## 2. Result: the model leads from 10 minutes, in every run

CSI on the Singapore test period (0 to 1, higher is better). "Model" is the FACL model adjusted to
Singapore; the range covers its four training runs.

| Rain level | Minutes ahead | Optical flow | Model, mean of 4 runs | Model, range of 4 runs | Runs ahead of optical flow |
|---|---|---|---|---|---|
| Any rain | 5 | **0.752** | 0.746 | 0.743 to 0.752 | 0 of 4 |
| | 10 | 0.666 | **0.692** | 0.689 to 0.696 | 4 of 4 |
| | 15 | 0.599 | **0.644** | 0.641 to 0.646 | 4 of 4 |
| Moderate | 5 | **0.637** | 0.586 | 0.562 to 0.604 | 0 of 4 |
| | 10 | 0.467 | **0.509** | 0.502 to 0.522 | 4 of 4 |
| | 15 | 0.353 | **0.431** | 0.426 to 0.439 | 4 of 4 |
| Heavy | 5 | **0.459** | 0.439 | 0.424 to 0.448 | 0 of 4 |
| | 10 | 0.278 | **0.326** | 0.302 to 0.339 | 4 of 4 |
| | 15 | 0.181 | **0.213** | 0.195 to 0.226 | 4 of 4 |

- **The lead is consistent but modest.** For heavy rain at 15 minutes the four runs gave 0.226,
  0.207, 0.225 and 0.195 against 0.181. The smallest margin is 0.014.
- **At 5 minutes, moving the rain along its track is still better.** Very short range leaves a
  model little to add.
- **Beyond 15 minutes heavy-rain skill collapses** for every method: at 60 minutes the best CSI is
  below 0.01.

---

## 3. Result: a model trained only for 15 minutes looks better still (one run)

The standard model is trained to forecast a full hour. A second model was trained on the first
15 minutes only.

| Rain level | Minutes ahead | Optical flow | Standard model, range of 4 runs | 15-minute model |
|---|---|---|---|---|
| Any rain | 5 | 0.752 | 0.743 to 0.752 | **0.775** |
| | 10 | 0.666 | 0.689 to 0.696 | **0.711** |
| | 15 | 0.599 | 0.641 to 0.646 | **0.656** |
| Moderate | 5 | 0.637 | 0.562 to 0.604 | **0.667** |
| | 10 | 0.467 | 0.502 to 0.522 | **0.540** |
| | 15 | 0.353 | 0.426 to 0.439 | 0.439 |
| Heavy | 5 | 0.459 | 0.424 to 0.448 | **0.493** |
| | 10 | 0.278 | 0.302 to 0.339 | 0.339 |
| | 15 | 0.181 | 0.195 to 0.226 | 0.208 |

- **It is the only trained model that beats optical flow at 5 minutes**, at every rain level.
- It is clearly ahead in six of the nine cells and level with the standard model in the other three.
- **This is one training run.** The four-run comparison above shows how much a single run can
  move, so this needs repeating before it is relied on.

A simpler idea, using optical flow for the 5-minute frame and the standard model afterwards, was
also tested. It made almost no difference (mean CSI over the first 15 minutes 0.514 against 0.508)
and did not help for heavy rain.

---

## 4. What did not work

Negative results, reported as such. Each was tried once.

| Technique | Outcome |
|---|---|
| Freezing part of the model while adjusting to Singapore | No gain |
| Gentler loss weights | Only partly fixed an over-forecast of light rain; lost skill elsewhere |
| A small model that corrects optical flow | No gain |
| Extra training samples from the 240 km radar | Mixed: moderate rain better, light rain over-forecast, heavy rain unchanged |

**Singapore data adds little so far.** With the FACL loss, the model trained on US data alone
scores 0.635 / 0.404 / 0.194 at 15 minutes (any rain / moderate / heavy), against 0.642 / 0.431 /
0.226 after adjusting to Singapore in the first run. The gain is small, and it disappears when
small position errors are tolerated.

---

## 5. What is verified and what is not

**Verified:**

- Every number here is in `results/scores_nea.csv`. Two of the models were rescored on a second
  computer and gave identical numbers.
- Adding new models never changed the scores of earlier ones.
- Train, validation and test periods do not overlap; the test period is the latest.
- The lead at 10 and 15 minutes appears in four out of four training runs.

**Not checked:**

- **Another test period.** There is one, of about two weeks, from few storm days. Repeat training
  runs do not show how the result would change in another month or season.
- **Statistical significance.** "Four out of four" is a count, not a confidence level.
- **Repeat runs of the 15-minute model.**
- **Whether the lead matters at the scale a controller cares about.** The scores above are cell by
  cell (about 1.5 km). When position errors of about 23 km are tolerated, optical flow and even
  "no change" beat every trained model, including within 15 minutes. The models are better at
  getting the exact cells right, not at saying roughly where it will rain.
- **Rain rates.** The NEA images give intensity classes, not millimetres per hour.

**Assumptions, and what changes if they are wrong:**

| Assumption | If wrong |
|---|---|
| The "moderate" and "heavy" levels are NEA's own colour classes | The levels would mean something else; the method ranking would not change |
| Heavy rain is 0.17% of test cells, moderate 1.2% | These are measured. They mean heavy-rain scores rest on few cells and can move a lot |
| The four repeat runs are independent | Partly. They start from different random weights, but the order in which they see the training data is related between runs |
| US radar and Singapore radar can be treated as the same kind of image | They measure different things at different cell sizes. Adjusting on Singapore data is what corrects for this, with only 3.5 months to do it |

---

## 6. Decisions needed and next steps

**For your decision:**

1. **Confirm the 0 to 15 minute scope**, and whether that lead time is useful operationally.
2. **Whether to request archived radar from the Meteorological Service Singapore.** A draft is in
   `mss_data_request_draft.md`. It has not been sent and the right contact is not confirmed. More
   local data is the single biggest limit on these results.

**Planned next, in order:**

1. Repeat the 15-minute model three more times (about 15 minutes each on the desktop).
2. Score at the airport itself: does the forecast warn of heavy rain at Changi, as in the
   30 November report, not only cell by cell.
3. Test on a second period as the radar collection grows.

---

## 7. Added later on 10 December: a second test period and a first controller product

Three of the gaps listed in section 5 were worked on the same day, without any new training.

### 7.1 A second, unseen test period

Nine more days of radar (1 to 9 December, 58 samples) had been collected since the first test. No model
had seen them. CSI gain over optical flow, pooled over 5 to 15 minutes; the bracket is the range from
re-drawing which test days are included (95%):

| Model | Rain level | First period (16 days) | Second period (9 days) |
|---|---|---|---|
| 15-minute model | Any rain | +0.042 [+0.037, +0.046] | +0.017 [+0.009, +0.024] |
| | Moderate | +0.070 [+0.058, +0.081] | +0.067 [+0.048, +0.080] |
| | Heavy | +0.055 [+0.041, +0.068] | +0.057 [+0.040, +0.085] |
| Standard model, range of 4 runs | Any rain | +0.019 to +0.026 | **-0.020 to -0.009** |
| | Moderate | +0.022 to +0.045 | +0.032 to +0.043 |
| | Heavy | +0.021 to +0.046 | +0.028 to +0.063 |

- **The 15-minute model's lead held** at every rain level in both periods.
- **One earlier claim is withdrawn:** for "any rain", the standard model is behind optical flow in the
  second period. Its lead for moderate and heavy rain held.
- The 15-minute model forecasts only about half as much heavy rain at 15 minutes as is observed.
  Adjusting its cut-off, using validation data only, raised heavy-rain CSI at 15 minutes from 0.208 to
  0.262 and from 0.262 to 0.315 in the two periods (optical flow: 0.181 and 0.209).
- Nine days is a small base, and both periods are from the same season.

### 7.2 A first product for controllers

A review of what controllers use elsewhere (sources in `lit_atc_products.md`) points to a **status table
by area** as the main display, and says a 15-minute horizon suits airfield and final-approach impact and
"all clear" decisions, not rerouting. That is what was built:

![Status board example](fig_atco_example_hit.png)

*An archived case from 6 December. Left: the forecast status board. Right: what happened. Below: the
radar and the forecast maps. The areas (a 6 km circle on the airport, approach boxes along the runway
direction, eight surrounding sectors) are placeholders to be agreed with controllers.*

How often it warns of **new** moderate rain in an area within 15 minutes (rain that is not there yet):

| | Period | New-rain events | Warned by the model | Warned by optical flow | Model's false-alarm share |
|---|---|---|---|---|---|
| All 13 areas together | First | 79 | 53% | 20% | 47% |
| | Second | 45 | 58% | 18% | 23% |
| Airport circle only | First | 6 | 1 of 6 | 2 of 6 | |
| | Second | 5 | 3 of 5 | 2 of 5 | |

- **Across all areas the model warns of about half of new moderate rain; optical flow of about a
  fifth.** Average warning time gained over watching the radar: about 4 minutes against about 1.5.
- **At the airport itself there are too few events to say anything.** Five or six per period.
- **New heavy rain at the airport: one event per period, missed by every method.**
- The areas overlap and share storms, so "all 13 areas" is not 13 times the evidence.
- A live mode reads the newest radar frames and writes the same board. It is a demonstration, not an
  operational tool.

### 7.3 A harder comparison: the model against stronger extrapolation methods

Optical flow only moves the rain. Two established methods, LINDA and S-PROG, also let it grow, fade and
smooth out. They need no training. CSI pooled over 5 to 15 minutes:

| Rain level | 15-minute model | LINDA | S-PROG | Optical flow |
|---|---|---|---|---|
| **First period (16 days)** | | | | |
| Any rain | **0.712** | 0.689 | 0.684 | 0.670 |
| Moderate | **0.547** | 0.510 | 0.503 | 0.477 |
| Heavy | **0.350** | 0.306 | 0.308 | 0.295 |
| **Second period (9 days)** | | | | |
| Any rain | 0.607 | 0.600 | **0.617** | 0.591 |
| Moderate | 0.550 | 0.545 (level) | 0.527 | 0.483 |
| Heavy | 0.407 | 0.394 (level) | 0.384 | 0.350 |

- **In the first period the model beats everything.**
- **In the second period it does not:** S-PROG is ahead for any rain, and LINDA is level with the model
  for moderate and heavy rain ("level" = the difference is inside the day-to-day uncertainty).
- Over both periods the model's lead over the best alternative is about half of its lead over optical
  flow (0.02 to 0.04 CSI in place of 0.04 to 0.07).
- These methods expect rain rates; they were given NEA's intensity classes as they are. That is an
  assumption, and their scores depend on it.

**This is the most important caution in this report.** The fair statement is: the model is ahead of
optical flow, and slightly ahead of or level with the best training-free methods.

### 7.4 The status board, refreshed every 5 minutes, over three periods

Adding the validation period gives about 40 days. An event counts as warned if any of the three
forecasts before it warned.

| | New moderate-rain events | Warned by the model | Warned by optical flow |
|---|---|---|---|
| Airport circle | 19 | 13 (68%) | 11 (58%) |
| Airport and approach areas | 105 | 74 (70%) | 53 (51%) |
| All 13 areas | 243 | 172 (71%) | 99 (41%) |

- Typical warning time is 5 minutes.
- The model raises two to four times as many false-alarm episodes as optical flow.
- At the airport circle the difference (13 against 11 of 19) is not significant.
- New heavy rain at the airport: 2 events in 40 days; the model warned of 1, optical flow of none.

**The same board driven by LINDA** (one forecast every 15 minutes, same 40 days):

| New-rain events, all 13 areas | Events | Warned by the model | Warned by LINDA | Warned by optical flow |
|---|---|---|---|---|
| Moderate | 242 | 109 (45%) | 101 (42%) | 57 (24%) |
| Heavy | 42 | 12 (29%) | **26 (62%)** | 4 (10%) |

- **For new moderate rain the model and LINDA are level. For new heavy rain LINDA warns about twice as
  often**, with more false alarms (48% of its warnings against 33%).
- A likely reason: the model forecasts too little heavy rain. Its adjusted cut-off narrows the gap in
  the one period where it can be tested fairly, but that is 15 events.

### 7.5 What this changes

- The model to carry forward is the **15-minute model**, not the standard one.
- The claim to make is: **better than optical flow at exact cells and at warning of new moderate rain
  nearby, within 15 minutes; slightly ahead of or level with the best training-free methods cell by
  cell; behind LINDA at warning of new heavy rain; not yet shown at the airport itself.**
- **For the product, LINDA is a serious candidate in its own right**: no training, no GPU, 3.5 seconds
  per forecast. The honest next step is to make the model beat it or to use it.
- Any future model must be compared with LINDA and S-PROG, not only optical flow.
- The next training runs are written and checked but not run (`NEXT_RUNS.md`, about 2 h 20 min on the
  desktop). The first group repeats the 15-minute model three times, because it is still a single run.
- How to continue is in `HANDOVER.md`.

Details are in `PROGRESS.md`; exact commands in `REPRODUCE.md`.
