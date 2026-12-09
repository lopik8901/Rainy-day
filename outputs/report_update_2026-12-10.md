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

Details are in `PROGRESS.md`; exact commands in `REPRODUCE.md`.
