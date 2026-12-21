# A Data-Driven Sensing Abstraction Methodology for ISAC System-Level Simulation

This is the companion repository for the paper of the same name (Lin, Blandino, Sahoo, Golmie). The abstraction is trained offline on 5GNRad sensing-link simulations. At run time it replaces waveform generation, channel estimation, range–Doppler processing, CFAR detection and angle estimation. For each target it samples:

- whether the target is detected (jointly for mutual nearest-neighbour pairs)
- the range, azimuth and elevation error of each detected target, and from them the 3D position error

This README collects the paper's evaluation results and the extended results the paper refers to. **Every number below links to the exact run that produced it.**

## How results are stored

Each evaluation run is a *test record* in `results/<suite>/<test>/<run_id>/`. The run id is `<date>_<time>_<git commit>`; `-dirty` means the working tree had uncommitted changes when the run started. Each record holds:

| File | Contents |
|---|---|
| `context.md` | what the test measures, how, and what a good or bad model would show; written and signed off before the first run |
| `spec.json` | every setting and seed, row/drop counts per split, and the path and sha256 of each model file used |
| `results.json`, `tables/` | the raw numbers |
| `figures/` | the figures |
| `data.md` | the data and split, checked against `spec.json` |
| `analysis.md` | the reading of the results, signed off by the author |
| `report.md` | all of the above in one generated page (**start here**) |

Run `uv run python -m src.evaluation.record tests` to list every registered test with its latest run.

## Data and split

The splits are grouped by sensing drop `(scenario_id, drop_id)`, so targets in the same scene never sit on both sides. Confidence intervals come from a cluster bootstrap over whole drops (1,000 resamples, paired for skill scores and deltas).

| | Train | Test | Source |
|---|---|---|---|
| Detection: targets (drops) | 40,085 (18,266) | 9,914 (4,567) | [`brier/2026-12-19_232658`](results/detection/brier/2026-12-19_232658_9ea1730-dirty/report.md) |
| Detection test: unpaired targets / MNN pairs | | 4,146 / 2,884 (5,768 targets) | same |
| Localization: detected targets (drops) | 36,042 (17,910) | 9,011 (4,478) | [`w1_crps/2026-12-20_192741`](results/position_error/w1_crps/2026-12-20_192741_9ea1730-dirty/report.md) |

UT = unpaired target, MNN = target in a mutual nearest-neighbour pair, All = every test target.

---

## 1. Detection fidelity (paper Table III)

| Model | Subset | Brier [95% CI] | BSS | AUROC |
|---|---|---|---|---|
| Constant | UT | 0.0641 [0.0576, 0.0705] | 0 (ref.) | 0.500 |
| | MNN | 0.1075 [0.1012, 0.1137] | 0 (ref.) | 0.500 |
| | All | 0.0893 [0.0847, 0.0938] | 0 (ref.) | 0.573 |
| MLP | UT | 0.0218 [0.0184, 0.0251] | 0.660 | 0.973 |
| | MNN | 0.0679 [0.0632, 0.0729] | 0.368 | 0.893 |
| | All | 0.0486 [0.0455, 0.0519] | 0.456 | 0.930 |
| **Proposed** | UT | **0.0204** [0.0172, 0.0236] | **0.681** | **0.983** |
| | MNN | **0.0629** [0.0574, 0.0683] | **0.414** | **0.906** |
| | All | **0.0452** [0.0418, 0.0487] | **0.494** | **0.934** |

Source: [`detection/brier/2026-12-19_232658_9ea1730-dirty`](results/detection/brier/2026-12-19_232658_9ea1730-dirty/report.md)

**Calibration and two-sample test (all targets)**

| Model | ECE | ECE null mean | ECE p | C2ST AUC | C2ST null 95th pct | C2ST p |
|---|---|---|---|---|---|---|
| Constant | 0.0349 | 0.0089 | 0.001 | 0.617 | 0.505 | 0.020 |
| MLP | 0.0071 | 0.0052 | **0.081** | 0.543 | 0.504 | 0.020 |
| Proposed | 0.0071 | 0.0048 | 0.038 | **0.508** | 0.503 | 0.020 |

Sources: ECE from [`detection/ece_mc_null/2026-12-19_232758_9ea1730-dirty`](results/detection/ece_mc_null/2026-12-19_232758_9ea1730-dirty/report.md) (15 equal-mass bins, 1,000 null simulations, p floor 0.001). C2ST from [`detection/c2st/2026-12-19_233047_9ea1730-dirty`](results/detection/c2st/2026-12-19_233047_9ea1730-dirty/report.md) (50 null replications, p floor 1/51 = 0.020; each MNN target also carries its partner's detection outcome).

All three runs reproduce the combined record [`detection/combined_extreme/2026-12-19_230828_9ea1730-dirty`](results/detection/combined_extreme/2026-12-19_230828_9ea1730-dirty/report.md) exactly.

**Reading the tests**
- **All three models hit the C2ST p floor.** With about 10,000 test targets, every model can be told apart from the reference, so the AUC above 0.5 is the effect size to compare. The proposed model's excess is +0.008, against +0.043 for the MLP and +0.117 for the constant.
- **The proposed model is only 0.0026 above its largest null AUC** ([c2st analysis](results/detection/c2st/2026-12-19_233047_9ea1730-dirty/analysis.md)).
- **ECE by subset.** The proposed model's UT ECE is inside its null range (0.0087, p = 0.080). Its MNN ECE is not (0.0156, p = 0.001), because the pair model is overconfident ([ece analysis](results/detection/ece_mc_null/2026-12-19_232758_9ea1730-dirty/analysis.md)).

## 2. Joint detection and feature ablation (paper Table IV)

| Model | UT Brier | MNN Brier | All Brier | AUROC | Joint Brier [95% CI] |
|---|---|---|---|---|---|
| Proposed | 0.0204 | 0.0629 | 0.0452 | 0.934 | **0.215** [0.197, 0.234] |
| Independent MNN | 0.0204 | 0.0629 | 0.0452 | 0.934 | 0.224 [0.206, 0.242] |
| SNR/channel only | 0.0224 | 0.0803 | 0.0561 | 0.886 | 0.289 |
| No SNR/channel | 0.0253 | 0.0657 | 0.0488 | 0.931 | 0.229 |
| No NN distance | 0.0212 | 0.0697 | 0.0494 | 0.916 | 0.242 |
| *MLP (reference)* | 0.0218 | 0.0679 | 0.0486 | 0.930 | 0.248 [0.232, 0.266] |
| *Constant (reference)* | 0.0641 | 0.1075 | 0.0893 | 0.573 | 0.393 [0.372, 0.413] |

Sources:
- Ablation rows: [`detection/feature_ablation/2026-12-20_000721_9ea1730-dirty`](results/detection/feature_ablation/2026-12-20_000721_9ea1730-dirty/report.md)
- Joint Brier of Proposed, Independent MNN, MLP and Constant: [`detection/pair_dependence/2026-12-20_000538_9ea1730-dirty`](results/detection/pair_dependence/2026-12-20_000538_9ea1730-dirty/report.md)
- Per-target columns of Proposed, MLP and Constant: the Table III run

"Independent MNN" replaces each pair's learned joint with the product of the proposed model's own marginals. So its per-target columns equal Proposed's by construction; only the joint Brier changes.

### 2a. Ablation deltas against the full model (paired, 95% CI)

Positive Δ Brier means the ablated model is worse.

| Model | Δ UT Brier | Δ MNN Brier | Δ Joint Brier | Δ AUROC (all) |
|---|---|---|---|---|
| No SNR/channel | 0.0049 [0.0034, 0.0065] | 0.0027 [0.0007, 0.0049] | 0.0142 [0.0067, 0.0219] | −0.0028 [−0.0072, 0.0020] |
| No NN distance | 0.0007 [0.0001, 0.0014] | 0.0067 [0.0052, 0.0083] | 0.0268 [0.0204, 0.0329] | −0.0178 [−0.0224, −0.0135] |
| SNR/channel only | 0.0020 [0.0009, 0.0031] | 0.0173 [0.0147, 0.0200] | 0.0746 [0.0643, 0.0857] | −0.0474 [−0.0554, −0.0391] |

Source: [`detection/feature_ablation/2026-12-20_000721_9ea1730-dirty`](results/detection/feature_ablation/2026-12-20_000721_9ea1730-dirty/report.md)

**What the ablation shows**
- **NN distance matters for pairs, not for unpaired targets.** Removing it costs about 10× more on MNN targets than on UTs.
- **SNR/channel features matter more for UTs.** Removing them costs more on UTs than on MNN targets. The AUROC CI for this ablation includes 0.
- **A link-quality-only model is nearly enough for unpaired targets.** The SNR/channel-only model recovers 95% of the full model's UT skill (BSS 0.651 vs 0.681). On MNN pairs it falls well short (joint Brier Δ 0.0746).

Details are in the [ablation analysis](results/detection/feature_ablation/2026-12-20_000721_9ea1730-dirty/analysis.md).

### 2b. Joint detection by pair separation (subgroup breakdown)

Quartiles of the 2,884 MNN test pairs by normalized range separation `nn_norm_range_sep`, with 721 pairs each. ρ is the pooled detection correlation over the pairs in a quartile. The penalty is the independent-sampling joint Brier minus the proposed model's joint Brier.

| Quartile | ρ real [95% CI] | ρ simulated (Proposed) | Joint Brier Proposed | Joint Brier Independent | Penalty [95% CI] | Joint Brier MLP |
|---|---|---|---|---|---|---|
| q1 (closest) | −0.254 [−0.303, −0.206] | −0.223 | **0.357** | 0.396 | 0.0391 [0.0311, 0.0467] | 0.531 |
| q2 | −0.012 | −0.036 | 0.201 | 0.201 | −0.0004 [−0.0020, 0.0011] | **0.170** |
| q3 | −0.014 | −0.028 | 0.172 | 0.172 | 0.0002 [−0.0021, 0.0026] | **0.165** |
| q4 (farthest) | −0.044 | −0.031 | 0.129 | 0.128 | −0.0014 [−0.0029, −0.0000] | **0.127** |
| All | −0.071 | −0.074 | **0.215** | 0.224 | 0.0094 [0.0072, 0.0115] | 0.248 |

Source: [`detection/pair_dependence/2026-12-20_000538_9ea1730-dirty`](results/detection/pair_dependence/2026-12-20_000538_9ea1730-dirty/report.md). The same run also has the breakdown by angular separation (`nn_norm_ang_sep`), which shows the same pattern.

**What the breakdown shows**
- **All of the benefit of joint sampling is in the closest quarter of pairs.** That is the only quartile where detections are clearly anti-correlated, and the proposed model reproduces that correlation.
- **Outside the closest quarter, the MLP's joint Brier is as good as the proposed model's or better.** So the proposed model's whole advantage over the MLP on MNN pairs comes from q1 ([pair dependence analysis](results/detection/pair_dependence/2026-12-20_000538_9ea1730-dirty/analysis.md)).

---

## 3. Localization fidelity (paper Tables V and VI, Fig. 3)

### 3D position error

| Model | W1 (m) | W1 null p | CRPS (m) [95% CI] | CRPSS [95% CI] |
|---|---|---|---|---|
| Climatology | 0.022 | 0.619 | 0.977 [0.953, 1.004] | 0 (ref.) |
| Quantile regressor | 0.082 | 0.024 | 0.200 [0.183, 0.217] | 0.796 [0.781, 0.809] |
| **Proposed** | **0.017** | 0.333 | **0.142** [0.125, 0.160] | **0.854** [0.838, 0.870] |

Source: [`position_error/w1_crps/2026-12-20_192741_9ea1730-dirty`](results/position_error/w1_crps/2026-12-20_192741_9ea1730-dirty/report.md). It uses 41 draws per target; the W1 null p floor is 0.024.

### Range error

| Model | W1 (m) | W1 null p | CRPS (m) [95% CI] | CRPSS [95% CI] |
|---|---|---|---|---|
| Climatology | **0.016** | 0.710 | 0.379 [0.355, 0.403] | 0 (ref.) |
| Gaussian | 0.772 | 0.032 | 0.506 [0.483, 0.528] | −0.335 [−0.365, −0.309] |
| **Proposed** | 0.025 | 0.032 | **0.290** [0.278, 0.303] | **0.235** [0.205, 0.265] |

Source: [`position_error/range_w1/2026-12-20_193040_9ea1730-dirty`](results/position_error/range_w1/2026-12-20_193040_9ea1730-dirty/report.md). It uses 30 draws per target; the W1 null p floor is 0.032, so the proposed model's p is at its floor. The run also breaks CRPS and W1 down by bistatic range and by neighbour separation. The range model's gain is largest at short range and close separation.

### 3D position-error two-sample test

| Model | C2ST AUC | AUC − null mean | C2ST p |
|---|---|---|---|
| Climatology | 0.869 | 0.370 | 0.01 |
| Quantile regressor | 0.518 | 0.018 | 0.01 |
| **Proposed** | **0.509** | **0.009** | 0.01 |

Source: [`position_error/c2st/2026-12-20_191325_9ea1730-dirty`](results/position_error/c2st/2026-12-20_191325_9ea1730-dirty/report.md). It uses 99 null replications, so the p floor is 0.01. All three models are at the floor. The proposed model's AUC is above all 99 null AUCs (largest 0.5066), but its excess is about half the quantile regressor's.

### Angular error (paper Table VI)

| Model | Azimuth W1 (°) | Azimuth null p | Elevation W1 (°) | Elevation null p |
|---|---|---|---|---|
| Climatology | 0.0223 | 0.135 | 0.0155 | 0.085 |
| No slip (quantization only) | 0.0135 | 0.005 | 0.0127 | 0.005 |
| **Proposed** | **0.0060** | 0.720 | **0.0093** | 0.015 |

Source: [`position_error/angle_w1/2026-12-21_002646_9ea1730-dirty`](results/position_error/angle_w1/2026-12-21_002646_9ea1730-dirty/report.md). It uses 199 draws per target; the p floor is 0.005. Climatology is not rejected on either axis, but it is several times worse than both grid models in every geometry slice in the same run.

### CDF of 3D position error (paper Fig. 3)

![3D position error CDF](results/position_error/cdf/2026-12-20_233651_9ea1730-dirty/figures/cdf_3d_error.png)

Source: [`position_error/cdf/2026-12-20_233651_9ea1730-dirty`](results/position_error/cdf/2026-12-20_233651_9ea1730-dirty/report.md), with 50 draws per target. The analysis of this run is still a draft.

### 3D position error by sensing condition (extended)

The 9,011 test detections are cut into 8 bins on each of four features (azimuth off boresight, bistatic range, elevation, neighbour separation), 32 bins in all.

- **The proposed model has the lowest CRPS in all 32 bins and the lowest W1 in 30 of them.** The quantile regressor is lower in the other two, by at most 0.012 m.
- **Climatology's pooled W1 hides large per-bin errors.** Its per-bin W1 ranges from 0.066 to 1.46 m, against 0.022 m pooled.
- **The proposed model's weakest bins** are the lowest-elevation bin (2.8°: W1 0.204 m, CRPS 0.342 m) and the closest-neighbour bin (W1 0.155 m, CRPS 0.615 m). Every model is worst in those two bins.

Source: [`position_error/slices/2026-12-20_192745_9ea1730-dirty`](results/position_error/slices/2026-12-20_192745_9ea1730-dirty/report.md)

---

## 4. Computational efficiency (paper Table VII)

The timing benchmark is not yet stored as a test record, so its numbers are not reproduced here.

## Model details

- **Hyperparameters:** each run's `spec.json` records the class, hyperparameters, fitted settings, file path and sha256 of every model it used.
- **Model files:** detection uses `models/extreme/full_classifier.joblib`; localization uses `models/position_model.joblib`.
- **Range-error regime boundaries:** `label_regime` in [src/components/range/distributions.py](src/components/range/distributions.py).
- **Nearest-neighbour encoding:** unpaired targets get "infinitely far" neighbour features, as described in [src/feature_building/nn.py](src/feature_building/nn.py).

## Reproducing the runs

From the repo root:

```
uv run python -m scripts.detection_testing                    # Table III: brier, ece_mc_null, c2st
uv run python -m scripts.detection_testing --tests pairs      # joint Brier and the separation breakdown
uv run python -m scripts.detection_testing --tests ablation   # feature ablation
uv run python -m scripts.position_testing                     # 3D position: w1_crps, slices, c2st
uv run python -m src.evaluation.range_tests                   # range error
uv run python -m src.evaluation.angle_tests                   # angular error
uv run python -m scripts.cdf                                  # Fig. 3
```

Each run writes a new record folder. Earlier runs are never overwritten.

## Run index

| Paper item | Test | Run | Analysis |
|---|---|---|---|
| Table III (Brier, BSS, AUROC) | `detection/brier` | [2026-12-19_232658_9ea1730-dirty](results/detection/brier/2026-12-19_232658_9ea1730-dirty/report.md) | signed off |
| Table III (ECE) | `detection/ece_mc_null` | [2026-12-19_232758_9ea1730-dirty](results/detection/ece_mc_null/2026-12-19_232758_9ea1730-dirty/report.md) | signed off |
| Table III (C2ST) | `detection/c2st` | [2026-12-19_233047_9ea1730-dirty](results/detection/c2st/2026-12-19_233047_9ea1730-dirty/report.md) | signed off |
| Table IV (joint Brier), §2b | `detection/pair_dependence` | [2026-12-20_000538_9ea1730-dirty](results/detection/pair_dependence/2026-12-20_000538_9ea1730-dirty/report.md) | signed off |
| Table IV (ablations), §2a | `detection/feature_ablation` | [2026-12-20_000721_9ea1730-dirty](results/detection/feature_ablation/2026-12-20_000721_9ea1730-dirty/report.md) | signed off |
| Table V (3D W1, CRPS) | `position_error/w1_crps` | [2026-12-20_192741_9ea1730-dirty](results/position_error/w1_crps/2026-12-20_192741_9ea1730-dirty/report.md) | signed off |
| Table V (range) | `position_error/range_w1` | [2026-12-20_193040_9ea1730-dirty](results/position_error/range_w1/2026-12-20_193040_9ea1730-dirty/report.md) | signed off |
| Table V (C2ST) | `position_error/c2st` | [2026-12-20_191325_9ea1730-dirty](results/position_error/c2st/2026-12-20_191325_9ea1730-dirty/report.md) | signed off |
| Table VI | `position_error/angle_w1` | [2026-12-21_002646_9ea1730-dirty](results/position_error/angle_w1/2026-12-21_002646_9ea1730-dirty/report.md) | signed off |
| Fig. 3 | `position_error/cdf` | [2026-12-20_233651_9ea1730-dirty](results/position_error/cdf/2026-12-20_233651_9ea1730-dirty/report.md) | draft |
| Extended: slices | `position_error/slices` | [2026-12-20_192745_9ea1730-dirty](results/position_error/slices/2026-12-20_192745_9ea1730-dirty/report.md) | signed off |
| Table VII | none | not recorded | |
