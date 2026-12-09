# Next runs on the GPU desktop

Written 10 Dec 2026. Nothing in this list has been trained yet. The code for every option was
checked on the laptop with one training step each (`python scripts/train.py check`) and a
two-step throwaway run on 52 samples. No score below exists until you run it.

Run the groups in order. Each group answers one question, and the later groups only make
sense once group 1 has shown how much three repeats of the same model differ.

## Before you start

1. Get the current code onto the desktop, then run the self-check. It needs no data and takes
   about a minute. It must end with `all variants ran one step on cuda`.

   ```
   python scripts/train.py check
   ```

2. Data root. Everything is read from and written to the data root: `~/rainy-day-data`, or
   the folder in the `RAINY_DATA_DIR` environment variable if it is set. It must hold
   `proc/sevir/`, `proc/nea/` and `ckpt/` as on 9 Dec.
3. Model files. Each run writes `<data root>/ckpt/simvp_<name>/best.pt` (the model to score)
   and `last.pt` (only for resuming). The scorer reads `best.pt` from there. The folder
   `checkpoints/` in the repository holds copies: after a run you want to keep, copy
   `<data root>/ckpt/simvp_<name>/best.pt` to `checkpoints/simvp_<name>/best.pt`.
4. If a run is interrupted, type the same command again: it continues from the last finished
   epoch. To start a run over, delete its `<data root>/ckpt/simvp_<name>/` folder first.
5. A run name is a dataset (`sevir` or `nea`) plus options joined by `_`. The second name on a
   command line is the run it starts from. The options are explained at the top of
   `scripts/train.py`.

## How to score

```
python scripts/baselines.py nea --simvp=<comma list of run names> --tag=next
```

- No spaces in the list. About 10 seconds per model (13 models took 2.2 minutes).
- `--tag=next` writes `outputs/results/next_nea.csv` and two figures named `..._next_nea.png`.
  Without `--tag` the main file `scores_nea.csv` is replaced, so keep the tag.
- Optical flow is always scored too: it is the method called `lagrangian` in the file.
- Read the rows with `metric` CSI at `lead_min` 5, 10 and 15, thresholds 8, 131 and 201.

## What to compare against

CSI on the NEA test set (202 samples, 16 Nov to 1 Dec 2026), no pooling. Higher is better.

| Level | Lead | Optical flow | `nea_facl_short` (one run, 9 Dec) |
|---|---|---|---|
| Any echo (8) | 5 min | 0.752 | 0.775 |
| | 10 min | 0.666 | 0.711 |
| | 15 min | 0.599 | 0.656 |
| Moderate (131) | 5 min | 0.637 | 0.667 |
| | 10 min | 0.467 | 0.540 |
| | 15 min | 0.353 | 0.439 |
| Heavy (201) | 5 min | 0.459 | 0.493 |
| | 10 min | 0.278 | 0.339 |
| | 15 min | 0.181 | 0.208 |

Four repeats of the full-length model differed by up to 0.01 for any echo, 0.04 for moderate
rain and 0.04 for heavy rain. A difference smaller than that between two single runs means
nothing. This is why every group below has three repeats, and why "better" always means the
average of three against the average of three.

## Group 1: is the short model's result repeatable? (about 47 minutes)

Question: `nea_facl_short` beat optical flow in all 9 cells of the table, but it was run once.
Does that hold in three independent repeats?

`rN` is new. Like the older `sN` it sets the random seed, but it also gives each repeat its
own shuffle of the training data. With `sN`, seed 2 saw the same epoch orders as seed 1,
one epoch later.

```
python scripts/train.py train 20 sevir_facl_short_r1
python scripts/train.py train 20 sevir_facl_short_r2
python scripts/train.py train 20 sevir_facl_short_r3
python scripts/train.py train 10 nea_facl_short_r1 sevir_facl_short_r1
python scripts/train.py train 10 nea_facl_short_r2 sevir_facl_short_r2
python scripts/train.py train 10 nea_facl_short_r3 sevir_facl_short_r3
python scripts/baselines.py nea --simvp=nea_facl,nea_facl_short,nea_facl_short_r1,nea_facl_short_r2,nea_facl_short_r3 --tag=next
```

- Expected: 12 minutes for each `sevir_facl_short_rN`, 3.5 minutes for each
  `nea_facl_short_rN`, under 1 minute to score.
- Counts as confirmed: each of the three repeats is above optical flow in at least 8 of the 9
  cells, including all three levels at 5 minutes (the 5-minute lead is what the full-length
  model never had).
- Counts as not confirmed: any repeat falls below optical flow at 5 minutes for two or more
  levels. Then the first run was lucky at 5 minutes and the blend (optical flow at 5 minutes,
  model after) is still needed.
- Write down, for each cell, the lowest, highest and average of the three repeats. Every later
  group is compared against these averages, not against the single 9 Dec run.

## Group 2: a model that outputs probabilities (about 11 minutes)

Question: the score only asks "is this cell at or above the level, yes or no". Does a model
trained to answer exactly that, for the three levels, beat a model trained to draw the rain
field (`nea_facl_short`)?

`prob` gives three probabilities per cell and forecast frame (any echo, moderate, heavy). It
starts from the same US-trained model as group 1; only its last layer is new, and the log line
says so (`shape differs, so left as new: ['dec.readout.weight', 'dec.readout.bias']`). For
scoring, each cell gets the highest level whose probability is at least one half.

```
python scripts/train.py train 10 nea_prob_short_r1 sevir_facl_short_r1
python scripts/train.py train 10 nea_prob_short_r2 sevir_facl_short_r2
python scripts/train.py train 10 nea_prob_short_r3 sevir_facl_short_r3
python scripts/baselines.py nea --simvp=nea_facl_short_r1,nea_facl_short_r2,nea_facl_short_r3,nea_prob_short_r1,nea_prob_short_r2,nea_prob_short_r3 --tag=next
```

- Expected: 3.5 minutes each (same data and number of steps as `nea_facl_short`).
- Counts as better: the average of the three `prob` repeats is above the average of the three
  group 1 repeats in at least 6 of the 9 cells, and by more than the group 1 spread (highest
  minus lowest) in at least one level, and heavy rain at 10 and 15 minutes is not lower.
- Also read POD and FAR. If `prob` wins CSI only by calling much more rain (FAR clearly up),
  say so: the loss weights (1.5, 2 and 3 for the three levels) are a first guess, not tuned.
- Things that look odd but are expected: the scorer prints "validation MSE" for these models
  and the number is the cross-entropy loss, not an MSE; the forecast has only four values
  (none, 8.5, 131.5, 201.5), so the example pictures look like flat colour bands.
- The val loss of a `prob` run cannot be compared with the val loss of any other run.

### 2b: add a soft-CSI term to the loss (about 11 minutes)

Question: does adding a term that rewards overlap directly (soft CSI, also called a Jaccard
loss) on top of the cross-entropy improve CSI over plain `prob`? The literature review
(`outputs/lit_short_range_methods.md`) found this helped in one study with hourly totals. Its
caution: with heavy rain in 0.17% of cells the term is noisy.

```
python scripts/train.py train 10 nea_prob_jac_short_r1 sevir_facl_short_r1
python scripts/train.py train 10 nea_prob_jac_short_r2 sevir_facl_short_r2
python scripts/train.py train 10 nea_prob_jac_short_r3 sevir_facl_short_r3
python scripts/baselines.py nea --simvp=nea_prob_short_r1,nea_prob_short_r2,nea_prob_short_r3,nea_prob_jac_short_r1,nea_prob_jac_short_r2,nea_prob_jac_short_r3 --tag=next
```

- Expected: 3.5 minutes each.
- Counts as better: average of three above plain `prob` (group 2) in at least 6 of 9 cells
  with heavy rain not lower. If only any echo and moderate improve and heavy rain gets worse
  or jumps around between repeats, that is the noise the review warned about: report it as
  "no gain for heavy rain".
- The weight of the new term (1, equal to the cross-entropy) is a guess.

### 2c: gentler fine-tuning (about 11 minutes)

Question: fine-tuning on Singapore data uses a learning rate of 0.0003. Does one tenth of
the from-scratch rate (0.0001), which keeps more of what the US training learned, do better?
This is tested on the group 1 model so that only the learning rate differs.

```
python scripts/train.py train 10 nea_facl_short_lr10_r1 sevir_facl_short_r1
python scripts/train.py train 10 nea_facl_short_lr10_r2 sevir_facl_short_r2
python scripts/train.py train 10 nea_facl_short_lr10_r3 sevir_facl_short_r3
python scripts/baselines.py nea --simvp=nea_facl_short_r1,nea_facl_short_r2,nea_facl_short_r3,nea_facl_short_lr10_r1,nea_facl_short_lr10_r2,nea_facl_short_lr10_r3 --tag=next
```

- Expected: 3.5 minutes each. The first log line must say `learning rate 0.0001`.
- Counts as better: average of three above group 1 in at least 6 of 9 cells and by more than
  the group 1 spread in at least one level.
- If `prob` won group 2, the same test on it is `nea_prob_short_lr10_rN` (same commands with
  that name). `lr10` needs a starting run; without one the command stops with a message.

## Group 3: all the 240 km patches (about 50 minutes of training, plus building one file)

Question: `aug` adds 3,000 patches cut from the wider 240 km radar picture. 26,709 rainy
patches exist. Does training on all of them help at 0 to 15 minutes?

Step 1, once: build the big patch file. This needs the raw radar archive (the PNG files under
`<data root>/nea/radar/240km/`), which is on the laptop that collects them. Run it there and
copy the result, or copy the archive to the desktop first.

```
python scripts/prep_nea.py crops all
```

- It writes `<data root>/proc/nea/crops240_all.npy` (about 6.2 GB) and `crops240_all.csv`. It
  does not touch `crops240.npy`. It reads every training-period picture twice. How long that
  takes has not been measured; it uses little memory.
- It must print `saved 26709 patches`. A different number means the archive is not the one
  the earlier results used: stop and find out why.
- Put the file in `<data root>/proc/nea/` on the desktop.

Step 2: train. The first run is the fair comparison (3,000 patches, same loss); it does not
exist yet with `short`.

```
python scripts/train.py train 6 nea_aug_facl_short_r1 sevir_facl_short_r1
python scripts/train.py train 6 nea_aug_all_facl_short_r1 sevir_facl_short_r1
python scripts/baselines.py nea --simvp=nea_facl_short_r1,nea_aug_facl_short_r1,nea_aug_all_facl_short_r1 --tag=next
```

- Expected: `nea_aug_facl_short_r1` about 7 minutes (268 steps per epoch).
  `nea_aug_all_facl_short_r1` about 42 minutes (1,750 steps per epoch at 0.24 seconds), longer
  if the disk is slow, because patches are read from the file as needed. The first log line
  must say `train 28000 samples`.
- Counts as better: `aug_all` above both `nea_facl_short_r1` and `nea_aug_facl_short_r1` by
  more than the group 1 spread, in most cells. This is one run each. If it looks better, run
  `_r2` and `_r3` of both before believing it (another 100 minutes).
- Know before reading the result: the `all` run takes 6.5 times as many training steps as the
  3,000-patch run, so a gain could come from longer training and not from more data. And the
  3,000 were picked to be mostly storms (2,400 of them); the full set has a lower share of
  storms.

## Group 4: the final model for real use (about 5 minutes) - do this last

Question: none. This is not an experiment. Once groups 1 to 3 have picked the best recipe,
`deploy` trains that recipe on all the data there is (training, validation and test periods
together, 1,695 samples) to get the model you would actually run on new radar pictures.

Using the group 1 recipe as the example (replace the name with the winner, keeping `_deploy`):

```
python scripts/train.py train 10 nea_facl_short_deploy_r1 sevir_facl_short_r1
```

- Expected: about 4.5 minutes (105 steps per epoch). The run prints a warning box. The `val`
  column in the log is `nan`: there is nothing left to validate on, so the last epoch is kept.
- **Do not score this model with `baselines.py nea`.** It has seen the test set, so the score
  would be flattering and wrong. Nothing in the scorer stops you. The only honest test is on
  radar frames recorded after the time printed in the warning box (the last sample in
  `index.csv` plus 2 hours). `baselines.py` has a second test period, `nea2`, described as
  frames archived after everything any model was trained on: check that its first frame is
  later than that printed time before using it for a deploy model.
- "Better" cannot be judged from this run on existing data. It is the model to ship, chosen
  by the earlier groups.

## Total time

| Group | Training | Scoring |
|---|---|---|
| 1 repeats of the short model | 47 min | 1 min |
| 2 `prob` | 11 min | 1 min |
| 2b `prob_jac` | 11 min | 1 min |
| 2c `lr10` | 11 min | 1 min |
| 3 `aug` and `aug_all` | 49 min, plus building the patch file | 1 min |
| 4 `deploy` | 5 min | not scored |

About 2 hours 20 minutes in all. The times come from the 9 Dec runs on the same desktop
(Radeon RX 9070 XT): 0.23 to 0.24 seconds per training step.

## What to report back

For each group: the CSI table (3 levels by 5, 10, 15 minutes) with optical flow, each repeat,
and the average and lowest-to-highest of the repeats; POD and FAR for heavy rain; the minutes
each run took; and anything that did not go as written here.
