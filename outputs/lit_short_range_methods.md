# Short-range (0 to 15 min) nowcasting with little data: what the literature supports

Compiled 10 December 2026. Scope: techniques that are cheap to add to a small PyTorch SimVP script (4.8 M parameters, 96 x 96, 1,291 Singapore sequences, one consumer GPU).

**How to read the evidence labels**

- **[opened]** I opened the page or full text and the claim is in it.
- **[snippet]** The claim comes from a search-result summary only; I did not open the source. Treat as unconfirmed.
- **[inference]** My own reasoning from the opened sources, not a published result.

**Three caveats that apply to the whole document**

- Almost no paper reports results specifically at 5 to 15 minutes with a few thousand sequences. Most evidence is at 30 to 120 minutes on datasets 10 to 1,000 times larger. Every "plausibly helps" below is an extrapolation.
- Several sources are preprints or conference abstracts; each is marked.
- Effort estimates are my own judgement for a script like ours, not published figures.

---

## 1. Probabilistic or categorical outputs for exceedance

### 1a. Per-threshold exceedance classification ("segmentation") instead of thresholded regression

- **What it is.** The network outputs, per cell and frame, the probability that rain exceeds each threshold, trained with a classification loss. A yes/no map is then cut at a probability chosen on validation data.
- **Evidence.**
  - Ayzel and Heistermann (NHESS 2025, peer-reviewed) trained one segmentation model per threshold with a Jaccard loss, which they describe as a relaxed, differentiable version of CSI. It beat the regression model, PySTEPS and persistence at every threshold (5 to 40 mm in the next hour), by roughly 0.06 CSI over the second best. Data: German RADKLIM, 19,613 events, 2001 to 2020. [opened] https://nhess.copernicus.org/articles/25/41/2025/
  - Caveat from the same paper: the target also changed from 5-minute intensity to hourly accumulation, so the gain from classification alone is not isolated. Their regression model fell behind persistence at 20 mm and above. [opened] same URL
  - MetNet outputs a 512-bin categorical distribution (0.2 mm/h bins) and sums bins to get exceedance probabilities. It reports being better than optical flow and persistence at all lead times, on very large US data, with no numbers in the text for the first 15 minutes. [opened] https://arxiv.org/abs/2003.12140 (read via https://ar5iv.labs.arxiv.org/html/2003.12140). The page does not name the loss; cross-entropy for the MetNet family is stated only in a search summary of RainPro-8. [snippet]
  - In DGMR's evaluation (Nature 2021) the deterministic UNet and the MetNet-style "axial attention" model were both significantly better than PySTEPS on CSI, but lost small-scale variability (effective resolution 32 km and 16 km at T+90) and the categorical model was significantly worse on pooled CRPS at larger scales. The paper warns that per-cell scores such as CSI can favour blurry models. [opened] https://doi.org/10.1038/s41586-021-03854-z (read via https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8481123/fullTextXML)
  - Leinonen et al. train probabilistic exceedance outputs for heavy rain with cross-entropy and for lightning with focal loss (gamma = 2); no head-to-head comparison of the two losses is reported. [opened] https://arxiv.org/abs/2211.01001 (read via ar5iv)
- **Does it beat thresholded regression at short leads?** Not shown directly. The only controlled comparison I found (Ayzel 2025) is for hourly accumulation and is confounded. [opened] Could not confirm any 5 to 15 minute comparison.
- **Licence.** Ayzel 2025 code on Zenodo (doi 10.5281/zenodo.12547127), code licence not stated on the article page [opened]. MeteoSwiss code https://github.com/MeteoSwiss/c4dl-multi, licence not confirmed.
- **Effort.** Low. Change the last layer to K channels per frame, build binary targets from existing thresholds, add BCE. About 30 to 60 lines; half a day including evaluation.

### 1b. Ordinal-aware binning and CRPS-type losses

- **What it is.** Thresholds are treated as an ordered chain (probability of exceeding level c given level c-1 was exceeded), so predicted probabilities are monotone by construction. CRPS-type losses score the whole predictive distribution.
- **Evidence.** RainPro-8 (arXiv preprint, v3 February 2026) uses a masked binary cross-entropy over conditional exceedance classes. Against plain cross-entropy the gain is tiny: CRPS 0.06096 vs 0.06098, CSI 0.2791 vs 0.2787, FSS 0.5367 vs 0.5357, averaged over an 8-hour horizon; trained on over one million samples. [opened] https://arxiv.org/abs/2505.10271
- **Licence.** https://github.com/rafapablos/RainPro, licence not confirmed.
- **Effort.** Low on top of 1a (a mask and a cumulative product). The published gain is too small to prioritise.

### 1c. Multi-quantile (pinball) regression

- **What it is.** The model predicts several quantiles of rain rate per cell with the pinball loss instead of one mean. The upper quantiles act as a heavy-rain risk output and the median as the deterministic forecast.
- **Evidence.** van Nieuwkoop and Mehrkanoon (arXiv preprint, May 2026): on Dutch radar with SmaAt-UNet, multi-quantile training lowered test MSE by 8.6% relative to MSE training. No per-lead-time numbers in the abstract. [opened, abstract only] https://arxiv.org/abs/2605.30122
- **Licence.** https://github.com/gijsvn/Multi-Quantile-Precipitation-Nowcasting, licence not confirmed.
- **Effort.** Low (output Q channels per frame, 10-line loss). Interaction with FACL is unknown.

## 2. Cheap ensembles and calibration

### 2a. Multi-seed (deep) ensembles and snapshot ensembles

- **What it is.** Train the same model several times with different seeds and average or count the members; snapshot ensembles get the members from one run with a cyclic learning rate. The fraction of members above a threshold is a rough exceedance probability.
- **Evidence.**
  - General ML only: deep ensembles give well-calibrated uncertainty [opened, abstract] https://arxiv.org/abs/1612.01474 ; snapshot ensembles give ensemble-like gains at no extra training cost on CIFAR [opened, abstract] https://arxiv.org/abs/1704.00109 .
  - Nowcasting-specific, and a warning: Franch et al. (Atmosphere 2020, peer-reviewed) averaged four TrajGRU models. The average was best at light rain (CSI 0.625 vs 0.618 for the best member at 0.1 mm/h; 0.171 vs 0.166 at 5 mm/h) but worse than the best member at heavy rain (0.081 vs 0.090 at 10 mm/h; 0.025 vs 0.031 at 20; 0.007 vs 0.012 at 30). A small learned combiner (stacking) roughly doubled CSI at 30 mm/h (0.026 vs 0.012). Data: 202,054 sequences, lead times to 100 minutes. [opened] https://www.mdpi.com/2073-4433/11/3/267/htm
  - Could not confirm any published multi-seed, snapshot, test-time-augmentation or MC-dropout result for deterministic radar nowcasting at short leads. One search turned up only generative-sampling ensembles with marginal CSI gains. [snippet] https://arxiv.org/abs/2611.20815
- **Licence.** Nothing to license; Franch 2020 links no code [opened].
- **Effort.** Very low for multi-seed: the three repeat runs already exist, so it is an evaluation-script change. Snapshot: a cyclic schedule plus checkpoint saving, about 20 lines. Test-time augmentation (flips, 90-degree rotations) about 15 lines, but no published support found.

### 2b. Threshold tuning and frequency-bias correction on validation data

- **What it is.** Instead of cutting the forecast at the nominal threshold, choose the cut (or a monotone remapping of forecast values) on validation data so that forecast frequency matches observed frequency or CSI is maximised. It needs no retraining.
- **Evidence.**
  - Leinonen et al. report "optimal-CSI" scores, i.e. the probability threshold is chosen for best CSI, and state the model lets users choose thresholds. [opened] https://arxiv.org/abs/2211.01001
  - DGMR's UNet baseline was early-stopped on validation precision-recall AUC, a threshold-free score. [opened] https://doi.org/10.1038/s41586-021-03854-z
  - L-CNN's main reported advantage over RainNet is less underestimation (bias and POD), i.e. frequency bias is a known weakness of regression nets. [snippet] https://doi.org/10.1109/JSTARS.2023.3238016
  - Warning: Baldwin and Kain (Weather and Forecasting 2006) found the threat score (CSI) is maximised at bias above 1, so tuning for CSI alone buys score with over-forecasting. [snippet; the PDF returned 404] Report frequency bias next to every CSI.
  - Could not confirm a published before/after CSI number for threshold tuning of a deterministic nowcast.
- **Effort.** Very low: a grid search over cut values per threshold and lead time on validation days, about 30 lines.

### 2c. Probability calibration (temperature, isotonic, Platt)

- **What it is.** A small post-hoc map is fitted on held-out data so that forecast probabilities match observed frequencies. Temperature scaling fits one number; isotonic regression fits a monotone curve.
- **Evidence.** Kurki et al. (Vaisala, arXiv preprint October 2025) on a 12-bin MRMS model: plain temperature scaling did not help (their threshold-aware calibration error 0.080 vs 0.079 uncalibrated); lead-time-conditioned "selective scaling" with a small MLP cut it by about 23% (0.060). F1 at 1 mm/h was unchanged (0.565 vs 0.564), so calibration did not buy skill. Calibrators used 1K to 110K samples. [opened] https://arxiv.org/abs/2510.00594
- Isotonic and Platt scaling: could not confirm any nowcasting result; the paper above does not test them.
- **Effort.** Low (scikit-learn `IsotonicRegression` on flattened validation probabilities). Only meaningful after 1a or 2a gives probabilities, and with 0.17% heavy-rain cells the upper end of the curve will be noisy.

## 3. Hybrid extrapolation plus learning

### 3a. NowcastNet evolution network

- **What it is.** A U-Net with two decoders predicts motion fields and intensity residuals for all future steps; each step warps the previous field backwards along the motion (semi-Lagrangian) and adds the residual. The motion is learned end to end rather than taken from an external optical-flow code.
- **Evidence and the details that matter.** [all opened] https://doi.org/10.1038/s41586-023-06184-4 (read via https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10356617/fullTextXML)
  - Gradients are stopped between time steps; the paper says the system is underdetermined and repeated interpolation makes end-to-end training unstable, and that detaching "will markedly improve" stability.
  - The forward pass uses nearest interpolation, because bilinear warping repeated over steps blurs; bilinear is used only to get gradients for the motion.
  - The loss is a weighted L1 on both the advected field and the advected-plus-residual field, weight min(24, 1 + rain rate), plus a rain-weighted smoothness penalty on the motion (lambda = 0.01).
  - It works at a 20 km scale; fine detail is left to a separate generative network.
  - Results are forecaster rankings up to 3 hours (first choice in 71% of cases) and figures; no numeric short-lead CSI in the text. Training used US MRMS 2016 to 2020 with 500,000 iterations at batch 16, far beyond our budget.
- **Licence.** Code and weights on Code Ocean (doi 10.24433/CO.0832447.v1); no licence stated in the paper [opened]. A GitHub mirror could not be confirmed (thuml/NowcastNet returned 404).
- **Effort.** Medium to high: a second decoder, a `grid_sample` warp loop with detach, two extra loss terms; about 150 to 250 lines and several days of tuning.

### 3b. Learning in Lagrangian coordinates (L-CNN, LUPIN)

- **What it is.** The inputs are first moved into a frame that travels with the rain using an advection field, so the network only has to learn growth and decay; the output is moved back. Motion and intensity change are thus separated before the network sees the data.
- **Evidence.**
  - L-CNN (Ritvanen et al., IEEE JSTARS 2023, peer-reviewed): higher ETS than the LINDA extrapolation method for lead times under 15 minutes, by up to 7% at 5 mm/h and 10% at 10 mm/h; less underestimation than RainNet (POD +29% at 30 min at 1 mm/h). This is the only source I found that reports a gain specifically below 15 minutes. [snippet; DOAJ page returned 403] https://doi.org/10.1109/JSTARS.2023.3238016
  - LUPIN makes the transform differentiable and learned; the abstract claims it matches or exceeds its benchmarks, without numbers. arXiv preprint, submitted to a journal. [opened, abstract] https://arxiv.org/abs/2402.10747
  - Nowcast3D splits the update into semi-Lagrangian advection, diffusion and a learned additive source term, with L1 losses on each intermediate field. arXiv preprint, results in figures only. [opened] https://arxiv.org/abs/2511.04659
- **Licence.** pysteps (motion estimation, semi-Lagrangian extrapolation, LINDA) is BSD-3-Clause [opened] https://github.com/pySTEPS/pysteps . Nowcast3D code https://github.com/Huaguan-Chen/Nowcast3D, licence not stated [opened].
- **Effort.** Medium: precompute the motion field per sequence once (cached), warp the 13 inputs to the last frame's coordinates, train SimVP on differences, warp back. About 100 to 150 lines; the data pipeline changes, the model does not.

### 3c. STEPS and LINDA as stronger baselines or blend partners

- **What it is.** STEPS advects the field and adds scale-dependent stochastic noise to make an ensemble; LINDA adds cell tracking and is, per the pysteps documentation, "specifically designed for nowcasting intense localized rainfall". [opened] https://pysteps.readthedocs.io/en/stable/pysteps_reference/nowcasts.html
- **Evidence.** DGMR and PySTEPS (STEPS) both keep realistic spectra and do well on pooled CRPS where deterministic nets blur [opened, DGMR URL above]. RainNet lost to optical flow at 10 and 15 mm/h and at 5 mm/h once neighbourhoods reach 5 km, and already loses power below 16 km at 5 minutes [opened] https://gmd.copernicus.org/articles/13/2631/2020/ . This matches our 23 km tolerance result.
- **Effort.** Low to try as a baseline (a pip install and about 40 lines); LINDA on 96 x 96 frames should run in seconds per case [inference].

### 3d. Why a simple residual corrector on optical flow may have failed [inference, built on the opened sources above]

- The successful designs do not regress a residual on a fixed external flow forecast with a plain pixel loss. NowcastNet learns the motion jointly, supervises both the advected and the corrected field, regularises the motion, stops gradients between steps and avoids repeated bilinear warps. L-CNN changes the coordinate system of the inputs instead of correcting the output.
- With a pixel loss, the residual that minimises error on an already sharp, slightly displaced extrapolation is a smoothing one: it removes the peaks that carry the heavy-rain score. RainNet shows this learned smoothing already at 5 minutes.
- A fixed flow forecast has position errors; an additive correction cannot move rain, it can only delete it in one place and create it in another, which a small model on 1,291 sequences will not learn.
- At 5 to 15 minutes the true growth-and-decay signal is small relative to radar noise, so the target for the corrector is mostly noise.
- A recent preprint reports that a frozen-base residual corrector does work (mean CSI +0.023 and +0.029 across six base models), but it conditions on extra observations (precipitable water vapour) and uses scale-aware modulation; US data, no lead-time breakdown, not peer-reviewed. [opened, abstract] https://arxiv.org/abs/2611.22178

## 4. Losses and sampling for rare heavy rain

### 4a. FACL and what followed

- **What it is.** FACL replaces MSE with a Fourier amplitude term (sharpness) and a Fourier correlation term (position), mixed by a schedule. It adds no parameters.
- **Evidence.** SimVP on SEVIR, MSE to FACL: CSI-m 0.3989 to 0.4100, CSI pooled 4x4 0.3939 to 0.4387, pooled 16x16 0.3956 to 0.5176, FSS 0.5225 to 0.5656, MAE slightly worse (26.26 to 27.55 x 10^-3). On HKO-7: CSI-m 0.2739 to 0.3018, FSS 0.2617 to 0.3973. Horizons are 60 and 120 minutes, not 15. [opened] https://arxiv.org/abs/2410.23159
- **Follow-up.** A NeurIPS 2026 climate workshop poster finds the FACL effect depends strongly on architecture (small change for ConvLSTM, large for a spatiotemporal U-Net) on Indian monsoon satellite rainfall. Workshop paper, not a full peer-reviewed article. [opened] https://neurips.cc/virtual/2026/174623
- **Licence.** MIT. [opened] https://github.com/argenycw/FACL . Already in use here.

### 4b. Balanced (weighted) MSE/MAE

- **What it is.** Each cell's error is multiplied by a weight that rises with observed rain rate. Heavy cells then count for more than their tiny share of the grid.
- **Evidence.** Shi et al. (NeurIPS 2017, HKO-7): weights 1, 2, 5, 10, 30 for bands split at 2, 5, 10, 30 mm/h. A ConvGRU without balancing scored worse than optical flow at 10 and 30 mm/h; with balancing all deep models beat optical flow (CSI at 30 mm/h: ROVER 0.107, TrajGRU 0.186). Online fine-tuning on recent data helped further (0.193). Data: seven years of Hong Kong radar. [opened] https://arxiv.org/abs/1706.03458 (read via ar5iv). DGMR's UNet and NowcastNet use a similar weight capped at 24. [opened, URLs above]
- **Small-data evidence.** None found. Our capped balanced-MSE result (no gain) is not contradicted by anything I opened; all positive results are on datasets of 10^5 sequences or more.
- **Effort.** Already tried.

### 4c. Differentiable CSI, Jaccard and focal losses

- **What it is.** Hits, misses and false alarms are computed from predicted probabilities instead of hard yes/no values, so CSI itself can be the loss. Focal loss is cross-entropy that down-weights easy cells.
- **Evidence.**
  - Jaccard loss: see 1a (Ayzel 2025). [opened]
  - Ko et al. (Computers and Geosciences 2022, peer-reviewed): loss is the negative mean of soft CSI for "rain" and "heavy", with counts summed over the whole batch before the ratio. Against focal loss, heavy-rain (10 mm/h and above) CSI was worse at 1 hour (0.390 vs 0.402) and better from 2 hours (0.280 vs 0.255) up to +43.6% at 5 hours. So at the shortest lead reported, focal loss won. Korea, 2014 to 2020, lead times 1 to 6 hours. [opened] https://arxiv.org/abs/2202.10555 (read via ar5iv)
- **Licence.** DeepRaNE is GPL-3.0 [opened] https://github.com/jihoonko/DeepRaNE ; re-implement the ten-line formula rather than copy code if GPL is a problem.
- **Effort.** Low once 1a exists (about 15 lines). With 0.17% positive cells, per-batch counts are noisy; sum over the batch as Ko et al. do and use a smoothing constant [inference].

### 4d. Importance (storm-weighted) sampling

- **What it is.** Training crops or sequences are drawn with probability that rises with how much rain they contain. The model sees heavy and growing storms far more often than their natural frequency.
- **Evidence.**
  - NowcastNet accepts a crop with probability based on the sum of 1 - exp(-x) over all cells and frames plus a small constant. [opened, NowcastNet URL above]
  - DGMR rebalances training data toward heavier rain (about 89% of cells are dry); the formula is in a supplement I could not open. [opened for the statement; formula not confirmed]
  - For Singapore: Niu et al. (EGU 2026 abstract, NUS and Meteorological Service Singapore) prioritise sequences with steep growth of 35 dBZ cells and few initial cells. Conference abstract; the gain from sampling alone is not separated. [opened] https://meetingorganizer.copernicus.org/EGU26/EGU26-7775.html
- **Small-data evidence.** None isolated. Risk: over-sampling shifts forecast frequency upward, so pair it with 2b [inference].
- **Effort.** Low: a `WeightedRandomSampler` with one precomputed weight per sequence, about 15 lines.

## 5. Transfer across radars and climates

- **Pretrain then fine-tune with a reduced learning rate.**
  - NowcastNet pre-trains all models on US data and fine-tunes on China for 200,000 iterations, with the evolution network at one tenth of the generative network's learning rate "to avoid forgetting". No ablation against training from scratch is reported. [opened, NowcastNet URL above]
  - Rad-cGAN (Choi and Kim, GMD 2022, peer-reviewed), transfer between Korean dam basins: using the pre-trained generator frozen, or fine-tuned at one tenth learning rate, both beat training from scratch on the new basin; fine-tuning was worse than the frozen model at one basin, attributed to overfitting; pre-training on several basins helped high-intensity CSI and longer leads. Same radar network and climate, so a much easier transfer than SEVIR to Singapore. [opened] https://gmd.copernicus.org/articles/15/5967/2022/
  - Ko et al. 2022: pre-training on future radar reflectivity before fine-tuning on gauges improved heavy-rain CSI by 3.7% at 1 hour and 95.7% at 5 hours. The benefit grows with lead time and is smallest at the shortest lead. [opened, URL in 4c]
- **Small target sets.** SII-NowNet (AIES 2025, satellite, Sumatra) is trained on 8,661 samples and reportedly still beats climatology when cut to three weeks of data for intensification; it transferred to other tropical regions without retraining. [snippet] https://eprints.whiterose.ac.uk/id/eprint/236133
- **Resolution mismatch.** Nowcast3D pre-trains at 0.04 degrees and fine-tunes at 0.01 degrees with the same 256-pixel patches (arXiv preprint; no ablation, details in a supplement). [opened] https://arxiv.org/abs/2511.04659 . Could not confirm any study of the effect of a 4 km to 1.5 km mismatch. [inference] What matters for a convolutional model is displacement in pixels per frame: the same storm moves about 2.7 times more pixels per 5 minutes at 1.5 km than at 4 km, so SEVIR motion statistics do not match unless SEVIR is used at a finer native crop or the frames are resampled.
- **Normalisation or histogram matching between products (VIL versus reflectivity or rain rate).** Could not confirm any published test in nowcasting transfer; one search found only fine-tuning approaches. [snippet] If tried, it is a quantile map from the Singapore value distribution to the SEVIR VIL distribution applied before the network, about 20 lines [inference].
- **Other.** MIT Lincoln Laboratory "weight superposition" paper on adapting to a target context with less data: page returned 403, not confirmed. https://www.ll.mit.edu/r-d/publications/adapting-deep-learning-models-new-meteorological-contexts-using-transfer-learning
- **Effort.** Low for learning-rate groups (a few lines in the optimiser). Our partial-freezing result (no gain) agrees with the mixed Rad-cGAN picture.

## 6. Extra inputs in the first 15 minutes

- **Satellite.** Kassoumeh et al. (arXiv preprint, November 2025; Germany, about 141,000 images, radar plus 11 SEVIRI bands): CSI for "heavy" rain 0.672 to 0.707 at 5 minutes, 0.368 to 0.379 at 15 minutes, 0.140 to 0.141 at 30 minutes. So about +0.035 at 5 minutes and +0.011 at 15 minutes, from a model that grows from 31 M to 44 M parameters. The abstract's own percentages (4% and 3%) do not match its table. [opened] https://arxiv.org/abs/2511.00716
- **Lightning.** Leinonen et al.: radar is the most important input for every hazard; for heavy rain the benefit of lightning is described as slightly smaller than for hail, with no numbers in the text; lightning's importance is highest at the first steps and drops quickly, while satellite and NWP importance rise with lead time. [opened] https://arxiv.org/abs/2211.01001 . Could not find a published CSI gain for rain nowcasts at 5 to 15 minutes from adding lightning.
- **Polarimetric radar variables.** Rombeek et al. (NHESS 2024, peer-reviewed): largest improvement for heavy precipitation among three hazards, but the lightning-loss gain (0.335 to 0.333) was within run-to-run spread; trained on one convective season. [opened] https://nhess.copernicus.org/articles/24/133/2024/
- **Multi-altitude reflectivity, Doppler wind, time of day (Singapore).** Niu et al. (EGU 2026 abstract): multi-altitude reflectivity contributes most, the influence of diurnal and seasonal "time-regime" information grows with lead time, and 3-D wind contributes little. [opened] https://meetingorganizer.copernicus.org/EGU26/EGU26-7775.html
- **Wider radar context.** MetNet with context cut to 512 km performs like the full model up to 150 minutes, and 30 minutes of input history is enough. [opened, MetNet URL in 1a] For 15 minutes a wider domain is therefore unlikely to matter, except at the edges of a 96 x 96 grid (about 144 km) where rain enters from outside [inference].
- **Time-of-day encoding.** MetNet tiles hour/24, day/31, month/12 as constant input maps. [opened] No ablation of its effect found. With 3.5 months of data the hour-of-day channel can memorise the afternoon-storm climatology of that period [inference].
- **Effort.** Time-of-day: two sin/cos channels, 10 lines. Satellite or lightning: new data pipeline, days to weeks, for a published gain of about 0.01 CSI at 15 minutes.

## 7. Evaluation practice at short lead times

- **Fractions skill score (FSS).** Compares the fraction of cells above a threshold in neighbourhoods of growing size, so small position errors are not punished twice. The usual "useful" line FSS > 0.5 + f0/2 is attributed to Roberts and Lean (2008). [snippet] https://centaur.reading.ac.uk/31220 . A 2023 paper argues this reference does not scale with neighbourhood size and derives a random-forecast reference instead. [opened, abstract] https://arxiv.org/abs/2311.11985 . pysteps provides neighbourhood verification. [opened] https://github.com/pySTEPS/pysteps
- **Pooled CSI and pooled CRPS.** DGMR reports CRPS at grid, 4 km and 16 km pooling with both average and maximum pooling [opened]; FACL reports CSI with 4 x 4 and 16 x 16 max pooling and proposes a patch-histogram divergence (RHD) [opened]. Niu et al. report correlation at 0.5, 2 and 8 km pooling for Singapore [opened].
- **Spectra.** RainNet and DGMR both use power spectral density to show at which scale a model has smoothed (RainNet: below 16 km already at 5 minutes; optical flow: below about 4 km). [opened] This is the direct check of whether our model's 5-minute win comes from learned smoothing.
- **Confidence intervals.** Resample whole days (block bootstrap) because cells and consecutive frames are correlated; day-as-block is attributed to Hamill (1999) [snippet]. The `scores` tutorial cites Gilleland (2020): blocks should be much longer than the dependence length and much shorter than the series. [opened] https://scores.readthedocs.io/en/2.3.0/tutorials/Block_Bootstrapping.html . Compute the interval on the paired difference between two systems, not on each separately [snippet] https://cawcr.gov.au/projects/verification/BootstrapCIs.html
- **Significance in published work.** DGMR tests CSI differences with n = 26 and reports P values [opened]. Rombeek et al. compare gains with run-to-run standard deviation [opened]; with three seeds we can do the same.
- **Always report frequency bias with CSI** (see 2b).
- **Object or event-based verification.** Becker et al. mention loss terms and scores for structure, amplitude and location for Singapore but give no numbers. [opened] https://ams.confex.com/ams/40RADAR/webprogram/Paper426290.html . No other object-based short-lead results were opened.
- **Effort.** FSS and pooled CSI partly exist; day-block bootstrap about 40 lines; radial spectrum about 20 lines or via pysteps.

## 8. Recent (2024 to 2026) and tropical results to compare against

- **Singapore, Niu et al. (EGU 2026 abstract, not peer-reviewed).** Physics-informed DGMR variant with extra radar inputs: POD 0.70, 0.47, 0.21 and CSI 0.47, 0.30, 0.15 at 1, 4, 16 mm/h, averaged over a 90-minute horizon; POD gains of about 25 to 27% over plain DGMR. The abstract does not give the data period or per-lead scores, so it is not directly comparable with our 15-minute pooled scores. [opened] https://meetingorganizer.copernicus.org/EGU26/EGU26-7775.html
- **Singapore, Becker et al. (AMS radar conference 2023, abstract).** RainNet-based, trained on 3 years (176,820 samples) of the Singapore composite, rolling 5-minute steps to 90 minutes. States that optical flow and pre-trained ML have struggled to beat persistence at 30 to 60 minutes, that back-building storms under weak wind are the core difficulty, and that initiation is poorly captured. No scores. [opened] https://ams.confex.com/ams/40RADAR/webprogram/Paper426290.html . Their training set is about 137 times ours.
- **Tropics, satellite only.** SII-NowNet beats optical flow for intensification at 1 to 6 hours over Sumatra [snippet, URL in 5]. Global MetNet (Google, arXiv October 2025) targets the tropics at about 5 km and 15-minute steps and is scored at 3 to 12 hours against satellite-radar retrievals [snippet] https://arxiv.org/abs/2510.13050 . Neither says anything about 0 to 15 minutes at radar resolution.
- **Short-horizon training as a technique.** SimCast (ICME 2025) studies how the prediction horizon affects models and distils short-horizon models into long-horizon ones; mean CSI 0.452 on SEVIR, 0.474 on HKO-7. This is the nearest published support for our "train on the first 3 frames" finding; mechanics not in the abstract. [opened, abstract] https://arxiv.org/abs/2510.07953
- **"Seamless" systems.** pysteps blending of ensemble nowcasts with NWP (Imhoff et al., QJRMS 2023) is the open reference implementation [opened, pysteps README]. The Belgian IMA project runs 0 to 6 hour seamless nowcasts with 5-minute steps and mentions deep-learning blending without results [snippet] https://meetingorganizer.copernicus.org/EGU25/EGU25-19706.html . A 2026 Nordic preprint notes extrapolation methods "remain strong options" and aims only to be competitive with optical flow up to two hours [snippet] https://arxiv.org/abs/2606.18436 . Blending with NWP is irrelevant at 0 to 15 minutes [inference].
- **Could not confirm** any peer-reviewed radar nowcasting scores for Singapore, Malaysia or Thailand at 5 to 15 minutes.

---

## What the evidence says overall

- No opened source shows a learned model beating good extrapolation at 5 to 15 minutes under spatially tolerant scoring with so little data. RainNet (42,000 sequences) lost to optical flow at high thresholds and at neighbourhoods of 5 km or more; L-CNN's under-15-minute gain over LINDA comes from working in advected coordinates.
- The published short-lead weaknesses of regression nets are smoothing and under-forecasting. Both are measurable (spectrum, frequency bias) and partly fixable without retraining (threshold tuning).
- Classification-type outputs have the best controlled evidence for exceedance skill, with a confound. Ensemble averaging helps light rain and hurts heavy rain. Calibration improves reliability, not skill. Extra inputs buy about 0.01 to 0.035 CSI at 5 to 15 minutes in one preprint.

## What to try next, in order

1. **Day-block bootstrap intervals, frequency bias and a power spectrum for every existing run.** Reason: without them none of the later gains can be told from noise, and the spectrum shows whether the 5-minute win is learned smoothing. Main risk: with 3.5 months the test set may hold too few independent rain days for any interval to exclude zero.
2. **Tune the cut value per threshold and lead time on validation days (frequency-bias correction).** Reason: zero training cost and it targets the documented under-forecasting of regression nets. Main risk: CSI rewards over-forecasting, so the tuned cut may raise CSI while making bias worse; and it can overfit a short validation period.
3. **Lagrangian-coordinate training (advect inputs with the existing optical flow, learn only growth and decay, advect back).** Reason: the only approach with a reported gain over extrapolation specifically below 15 minutes (L-CNN, ETS up to +7 to 10%). Main risk: Singapore storms often back-build under weak wind, where motion is not the main error, and the evidence was read from a search summary only.
4. **Per-threshold exceedance head trained with BCE plus a soft-CSI (Jaccard) term, on the first 3 frames.** Reason: best controlled evidence for exceedance skill (+0.06 CSI in Ayzel 2025) and about 50 lines. Main risk: the published gain is confounded with an hourly target, and with 0.17% positives the soft-CSI term is noisy in small batches.
5. **Use the three existing seeds as an ensemble: member-count probability plus a tuned cut, not the plain mean.** Reason: free, and gives a probability output to calibrate. Main risk: Franch 2020 shows plain averaging lowers heavy-rain CSI.
6. **Storm-weighted sequence sampling (NowcastNet-style 1 - exp(-x) weights).** Reason: 15 lines and standard in the strongest systems. Main risk: no isolated evidence of its gain, and it shifts forecast frequency, so it must be followed by step 2.
7. **Run pysteps LINDA and STEPS as extra baselines.** Reason: LINDA is built for intense localised rain and may be a harder bar than our current optical flow; BSD-3 licence. Main risk: it may simply widen the gap the model has to close.
8. **Match SEVIR pretraining to the target (resample so storm motion in pixels per frame is similar; quantile-map intensities) and fine-tune with a one-tenth learning rate on pretrained layers.** Reason: the 4 km versus 1.5 km gap changes apparent motion by about 2.7 times. Main risk: no published test of either step; Rad-cGAN found fine-tuning can overfit a small target.
9. **Time-of-day sin/cos channels.** Reason: 10 lines and used by MetNet and the Singapore DGMR variant. Main risk: its reported influence grows with lead time, so little is expected at 15 minutes, and 3.5 months invites memorising that season's diurnal cycle.
10. **Do not prioritise: satellite or lightning inputs, ordinal or CRPS losses, post-hoc probability calibration.** Reason: published gains at 5 to 15 minutes are about 0.01 to 0.035 CSI (preprint), about 0.0004 CSI, and zero skill change respectively. Main risk of skipping: lightning may matter more for tropical initiation than the mid-latitude evidence suggests.
