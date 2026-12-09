# Rain nowcasting for Changi: what the first weekend of experiments shows

Report date: Monday 30 November 2026. All numbers were computed on Sunday 29 November on one laptop. **A later update is in `report_update_2026-12-10.md`.**

**Read this first.** These are small-scale results: reduced resolution, CPU only, one model, one
training run. They are good enough to rank methods and to answer the three questions below. They
are not final forecast skill.

---

## One-page summary

### Three questions, three answers

| # | Question | Answer |
|---|---|---|
| A | Do optical-flow baselines and the SimVP model work on wide-area US radar data? | **Yes.** Moving the rain along its track beats "no change" at every lead time, and SimVP beats both, most clearly at 60 minutes. |
| B | Is land-only Singapore data enough for heavy rain around Changi, or do we need radar that covers the sea? | **No, it is not enough.** Thirty minutes before heavy rain reaches Changi, the place the storm is coming from is hidden sea for about half of the events. Sea-covering radar is needed. It is necessary but not sufficient: even storms we could see were mostly missed by simple methods, because they grow as they arrive. |
| C | Laptop or lab GPU? | **Both, for different jobs.** The laptop handles data preparation, baselines and small models (hours). Full-resolution training needs a lab GPU (a month on the laptop, and it would not fit in memory). |

### The three numbers to remember

| | |
|---|---|
| **0.53 against 0.44** | SimVP against optical flow on US data, 60 minutes ahead (CSI score, higher is better, moderate-rain level) |
| **27%** | Share of heavy-rain events at Changi where the incoming storm was visible over land 30 minutes earlier. For 53% it was coming from masked sea. |
| **34 days** | Estimated laptop time to train on the full US dataset at full resolution, against 16 to 41 hours on a lab GPU (GPU figure is an estimate, not measured) |

### One recommendation

**Switch the Singapore input from the land-only NUS dataset to radar that covers the sea, and move
model training to a lab GPU.** The method works where the radar sees the whole storm (US data). In
Singapore the limiting factor is what the data can see, not the model. An NEA radar archive
(70 km and 240 km range, sea included) is already being collected by this project.

```mermaid
flowchart LR
    A["US radar<br/>sees whole storms"] --> B["Optical flow: works<br/>SimVP: works better"]
    C["Singapore NUS data<br/>land only, sea masked"] --> D["Half of Changi storms<br/>arrive from the hidden side"]
    D --> E["Simple methods miss<br/>most heavy-rain onsets"]
    B --> F["Next: sea-covering radar<br/>+ a model that predicts growth<br/>+ lab GPU"]
    E --> F
```

---

## 1. What was built

```mermaid
flowchart TD
    subgraph Data
        S["SEVIR, US radar<br/>3 files, 1,400 storm events<br/>reduced to 4 km cells"]
        N["NUS, Singapore rainfall<br/>2020 to 2024, every 5 min<br/>reduced to 500 m cells, land only"]
    end
    subgraph Methods
        P["Persistence<br/>'nothing changes'"]
        L["Optical flow<br/>'move the rain along its track'"]
        M["SimVP<br/>a neural network trained on<br/>2017 US storms"]
    end
    subgraph Tests
        T1["Score at 5 to 60 min ahead<br/>on unseen data"]
        T2["Changi analysis<br/>516 heavy-rain events"]
    end
    S --> P & L & M --> T1
    N --> P & L --> T1
    N --> T2
```

Every forecast uses the last 65 minutes of radar (13 frames) to predict the next 60 minutes
(12 frames). Test data is always from a later period than anything used to build the method:
2019 for the US, 2024 for Singapore.

**How to read the scores.** CSI (critical success index) runs from 0 to 1. It counts cells where
rain above a threshold was correctly forecast, and penalises both misses and false alarms.
1 is perfect; 0 is useless.

---

## 2. Question A: does it work on US radar? Yes

CSI on 1,578 unseen US test samples (July to September 2019), at the moderate-rain level
(VIL 74). Higher is better.

| Minutes ahead | Persistence | Optical flow | SimVP |
|---|---|---|---|
| 15 | 0.60 | 0.72 | **0.74** |
| 30 | 0.46 | 0.58 | **0.65** |
| 60 | 0.31 | 0.44 | **0.53** |

At the heavy level (VIL 133): 0.11 / 0.17 / **0.22** at 60 minutes.

![Skill against lead time on US data](fig_scores_sevir.png)

*Top row: cell-by-cell score. Bottom row: a more forgiving score that accepts a near miss. Each
column is a rain level, light to heavy. SimVP (green) is on top throughout, and its lead grows
with time.*

**Two honest caveats about SimVP:**

- **Its forecasts are blurry.** It smooths out small intense cores, more so at 60 minutes. You can
  see this in the right-hand column below.
- **At the heavy level it finds slightly fewer heavy cells than optical flow** (26% against 27% at
  60 minutes). Its better score comes from far fewer false alarms (42% against 67%).

![Example US forecasts](fig_examples_scores_sevir.png)

*Three test storms, not hand-picked. Columns: last radar frame, what happened, then the three
forecasts. Rows alternate +30 and +60 minutes.*

**Training cost for this small model:** 12 passes over 2,403 training samples took 2 hours
9 minutes on the laptop and 6 GB of memory.

---

## 3. Question B: is land-only Singapore data enough? No

### 3.1 What the NUS data can see

![NUS coverage with Changi marked](nus_extent_context.png)

*The NUS dataset covers Singapore's land only (blue). Grey is masked. Changi (star) sits at the
eastern tip: the data reaches about 11 km east of it and 12 km north, then stops. Anything
approaching over water from the north, east or south is invisible until it reaches land.*

### 3.2 On the whole island, optical flow adds nothing over "no change"

CSI on 2,335 unseen Singapore samples (2024), at 10 mm/h:

| Minutes ahead | Persistence | Optical flow |
|---|---|---|
| 15 | 0.28 | 0.30 |
| 30 | 0.15 | 0.16 |
| 60 | 0.06 | 0.06 |

Compare with the US table above, where optical flow gains 0.12 to 0.13. Here it gains almost
nothing. This is a negative result and is reported as one.

![Skill against lead time on Singapore data](fig_baselines_nus.png)

### 3.3 How does heavy rain actually reach Changi?

I defined a **Changi box** (land within 5 km of the airport) and a **heavy-rain event** (at least
10% of the box at 30 mm/h or more, after an hour below that). The NUS data has **516 such events
in five years**, about two a week.

For each event I traced the storm's motion backwards and looked at where it came from:

| Minutes before the heavy rain | Storm visible over land | Coming from masked sea | Not there yet (formed in place) |
|---|---|---|---|
| 15 | 60% | 29% | 11% |
| 30 | **27%** | **53%** | 21% |
| 60 | 8% | 68% | 24% |

![How heavy rain reached Changi](fig_5a_breakdown.png)

*Green = visible over land beforehand. Grey = coming from the masked sea side. Orange = grew on
the spot. The grey share is large in every month and at every time of day, highest in January and
August.*

**Plain reading:** to give a 30-minute warning from this dataset, the storm must be visible over
land 30 minutes ahead. That is true for about one event in four.

### 3.4 Does being able to see the storm help? Yes, but far less than hoped

Share of events where the forecast warned of heavy rain at Changi at all:

| Forecast issued | Storm visible over land | From masked sea | Formed in place |
|---|---|---|---|
| 15 min before | 18% | 6% | 7% |
| 30 min before | 17% | 3% | 6% |
| 60 min before | 7% | 1% | 2% |

![Skill at the Changi box](fig_changi_skill.png)

- **Sea-side events are warned about five times less often** than land-visible ones at 30 minutes
  (3% against 17%). That is the cost of not seeing the sea.
- **But 83% of the visible events are missed too.** Simple extrapolation only moves rain; it cannot
  make it stronger. These storms intensify as they arrive.
- Checking every 5 minutes through 2024: the chance of correctly forecasting "heavy at Changi" is
  40 to 47% at 15 minutes ahead, 15 to 22% at 30 and about 5% at 60, with most alarms false beyond
  15 minutes.

### 3.5 Conclusion for Singapore

```mermaid
flowchart TD
    Q["Heavy rain reaches Changi<br/>(516 events, 2020 to 2024)"] --> A["27%: storm was visible<br/>over land 30 min before"]
    Q --> B["53%: storm came from<br/>the masked sea side"]
    Q --> C["21%: storm grew<br/>on the spot"]
    A --> A2["Simple methods warned of 17%.<br/>Needs a model that predicts growth."]
    B --> B2["Simple methods warned of 3%.<br/>Needs radar that covers the sea,<br/>then the same model."]
    C --> C2["Simple methods warned of 6%.<br/>Hardest case: needs growth<br/>prediction, maybe other data."]
```

- **Land-only data is enough to see the storm coming for about 60% of events at 15 minutes, 27% at
  30 minutes and 8% at 60 minutes.**
- **Sea-covering radar would make the other half to two thirds visible.** No method can warn of a
  storm that is not in its input.
- **Seeing is not enough.** A model that predicts growth is needed as well. On US data SimVP is
  that kind of improvement over extrapolation. Whether it works in Singapore is untested.

---

## 4. What a controller would see

These are mock-ups built from real past events, to show the intended end product. The top grid
is the forecast, the bottom grid is what actually happened.

### 4.1 Singapore, a storm that came over land (20 September 2024)

![Controller view, land arrival](fig_controller_view_land_arrival.png)

*The forecast did warn of heavy rain at the airfield, but said 60 minutes and it arrived in 30.
This is one of the best cases: only 3 of 29 such events in 2024 got any warning.*

### 4.2 Singapore, a storm that came from the sea (28 November 2024)

![Controller view, sea arrival](fig_controller_view_sea_arrival.png)

*The failure case. The forecast shows "Clear" at the airfield while heavy rain arrived 30 minutes
later. None of the 54 sea-side events in 2024 was warned about. Note the grey "No data" rows: five
of the nine sectors around Changi are mostly sea.*

### 4.3 United States, with the SimVP model (12 September 2019)

![Controller view, US example](fig_controller_view_us_sevir.png)

*What it looks like when the radar sees in every direction and the model can predict growth:
heavy rain forecast in 45 minutes, arrived in 45. This is a good case, the strongest of 192
warned events out of 454. There is no real airport here; the centre of the radar image stands in
for one.*

---

## 5. Question C: laptop or lab GPU?

Measured on the laptop (8-core CPU, 23 GB memory, no usable GPU):

| Job | Time | Fits in memory? |
|---|---|---|
| Baselines on a full test set | minutes | yes |
| Changi analysis, 5 years of data | about 20 minutes | yes |
| SimVP, small US sample at 4 km (done) | 2 h 9 min | yes, 6 GB |
| SimVP on Singapore data at 500 m, 20 passes | about 6 hours (estimate) | yes, 4 GB |
| SimVP on the full US dataset at 4 km, 20 passes | about 51 hours (estimate) | yes |
| SimVP on the full US dataset at full 1 km resolution, 20 passes | **about 34 days (estimate)** | **no: needs about 77 GB** |

How the 34 days is worked out: one full-resolution sample takes 4.04 seconds (measured). The full
dataset has 36,546 training samples. 36,546 x 4.04 s = 41 hours per pass, x 20 passes = 34 days.

**Lab GPU, estimated, not measured.** Assuming one 24 GB GPU is 20 to 50 times faster than this
CPU for this kind of model, the same job takes 0.8 to 2.1 hours per pass, so 16 to 41 hours for
20 passes. A 10-minute test on the actual lab machine would replace this assumption.

**Verdict:** keep the laptop for preparation, baselines and analysis. Use the lab GPU for
full-resolution training and for trying several model sizes.

---

## 6. What is verified and what is not

**Verified (computed and checked):**

- All data files read end to end; file sizes match the source.
- Train and test periods never overlap.
- Scoring gives the right answer on known cases (a perfect forecast scores perfectly; masked cells
  are ignored).
- SimVP can learn: it memorised 8 sequences in a test before the real training.
- The Singapore data's units: assuming millimetres per 5 minutes gives 2,700 to 3,100 mm of rain a
  year, the right size for Singapore. The other reading (mm per hour) would give 12 times less.
- Every number in this report is in a file under `outputs/results/`.

**Not checked:**

- SimVP on Singapore data. It was not trained or tested there at all.
- Other model sizes, longer training, or repeat runs. One model, one run.
- How sure the scores are (no error bars).
- An official definition of "adverse weather". The 30 mm/h rule is mine, chosen from the data.
- A real GPU timing.
- Whether the NEA radar images now being collected can be turned into rain rates good enough for
  this. They cover the sea, but they are colour-coded pictures, not measurements.

**Assumptions, and what changes if they are wrong:**

| Assumption | If wrong |
|---|---|
| NUS times are Singapore local time | Only the time-of-day chart changes. The afternoon peak it shows fits local time. |
| Heavy rain = 10% of the Changi box at 30 mm/h | A lower bar gives more, weaker events. The sea share did not move when I varied a related threshold, but I did not vary this one. |
| Storm direction comes from matching frames 15 minutes apart | **This matters most.** The standard optical-flow tool read these storms as almost stationary (2 km/h against 16 km/h from direct matching) and with it the sea share drops to 2%. I used the matching method because 16 km/h is physically sensible and it fits the data better. |
| US radar levels are kept in the dataset's own scale, not converted to mm/h | US and Singapore thresholds cannot be compared directly. Method rankings are unaffected. |

---

## 7. Suggested next steps

1. **Get sea-covering radar into a usable form.** Check whether the NEA radar archive this project
   is collecting can be converted to rain rates, or ask for a research radar product.
2. **Train SimVP on Singapore data** (about 6 hours on the laptop at 500 m) to see whether a
   growth-predicting model helps the 27% of events that are already visible.
3. **Run a 10-minute benchmark on the lab GPU** to replace the estimated speed-up.
4. **Agree a definition of "heavy rain at Changi"** with someone operational, and rerun the Changi
   analysis with it.
5. **Find out why standard optical flow reads Singapore storms as stationary.** The masked
   coastline is the suspected cause.

Details, decisions and problems along the way are in `PROGRESS.md`. Exact commands are in
`REPRODUCE.md`.
