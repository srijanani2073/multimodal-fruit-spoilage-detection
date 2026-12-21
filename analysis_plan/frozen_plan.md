# Phase 2 frozen analysis plan (E1)

Sri Janani S · CB.SC.P2CSE25034 · Guide: Dr. Bagyammal T
Written 21 December 2026. The freeze date is the date of the commit that adds this file; git history is the record.

This plan fixes the scores, thresholds, data, metrics, statistical tests and success criteria of Phase 2 before
any new test-set or out-of-distribution (OOD) result exists. Anything done differently later is logged in
[Section 12](#12-deviations-after-freezing) with the date and reason, and reported in the thesis.

## 1. State of the test set at freezing

| Item | Touched? |
|---|---|
| TR-6 test set (11 trajectories, 18 days) | Only to reproduce the Phase 1 result (F1 0.8000, AUC 0.7333, MAE 0.9188, RMSE 1.0593, R² 0.0439) from the `04_fusion_model/model_a_winner` checkpoints. No new model or score has been evaluated on it. |
| External sets and control inputs | Indexed, sampled and passed once through one checkpoint to check the input format (notebook 01, C5). No score or metric computed. |

## 2. Reference model and reproduction

1. The reference model is the Phase 1 `model_a_winner` ensemble: ten checkpoints (seeds 0–9), ConvNeXt-Tiny + CBAM
   (sRGB), EfficientNet-B0 (thermal), GRU-D (gas), mask-gated cross-attention, temporal Transformer.
2. These checkpoints were trained with gas normalised by the training-split statistics of 27 August 2026
   (`gas_norm_stats.json`, MD5 `d5e24670…`) and with fusion pooling over all three modality tokens
   (`pooling="all"`). With both, the `trimodal` package reproduces every Phase 1 test metric exactly. Both are
   fixed for every Phase 2 model.
3. Phase 1 notebooks 08, 10, 11 and 14 were run after 18 September 2026 with unnormalised gas (and 10 and 14
   with the edited pooling). Their numbers are not used as Phase 2 baselines; the corresponding Phase 2 results
   come from C1, C3 and C4 below. The Phase 1 SHAP ranking of gas features (notebook 10) is re-computed with
   normalised gas before it is used to interpret E4.
4. Environment: Python 3.14.6, torch 2.12.1, torchvision 0.27.1, scikit-learn 1.9.0, timm 1.0.28, numpy 2.4.6;
   Apple MPS. Training uses deterministic settings and a fixed data order.

## 3. Data

| Set | Content | Use |
|---|---|---|
| TR-6 train / val / test | 12 / 12 / 11 trajectories; 73 / 21 / 18 days; split of Phase 1 (`splits_info.json`, seed 42) | All chapters |
| TR-6 calibration pool | train + val (24 trajectories) | Spoilage threshold (k-fold median, as Phase 1) |
| External tiers and controls | `runs_P2/01_data_preparation/ood_samples.json`: 2,400 samples, seed 2026 | C2, C3 (real shift), E6 |

External tiers (up to 300 samples each, stratified over the groups of each set):

| Tier | Source | Cameras | TR-6 label mapping | Role |
|---|---|---|---|---|
| `guava_both` | Guava digital + thermal (CC BY 4.0) | sRGB + thermal, paired at random within condition, day and maturity | healthy → not spoiled; drop-damaged → none | Near-OOD |
| `guava_rgb` | same | sRGB | healthy → not spoiled; diseased → spoiled; drop, chilling → none | Near-OOD, accuracy |
| `fruitvision_same` | FruitVision originals (CC BY-NC-ND 4.0, not redistributed) | sRGB | fresh → not spoiled; rotten → spoiled; formalin-mixed → none | Near-OOD, accuracy |
| `fruitvision_new` | FruitVision apple, grape, orange | sRGB | as above | New produce |
| `organic_both` | Organic / non-organic apple, mushroom, cucumber (CC BY 4.0) | sRGB + thermal, paired at random within produce and organic status | none | New produce, detection only |
| `fruits360_tr6` | Fruits-360 Test, banana, carrot, guava, mango, tomato (CC BY-SA 4.0) | sRGB | fresh → not spoiled | Background shift |
| `fruits360_new` | Fruits-360 Test, all other classes | sRGB | fresh → not spoiled; rotten → spoiled | New produce, background shift |
| `far_ood` | Built from TR-6: black, white, grey, uniform noise, blocked (80% of frame covered), 60 each | both cameras replaced, gas absent | none | Must be flagged |
| `masked_gas` | TR-6 test days, gas flag set to 0 | sRGB + thermal | TR-6 labels | Control: should not be flagged |
| `masked_thermal_gas` | TR-6 test days, thermal and gas flags set to 0 | sRGB | TR-6 labels | Control: should not be flagged |
| `lofo_heldout` | Held-out produce of each Phase 1 leave-one-fruit-out model (notebook 09) | all three | TR-6 labels | Clean OOD, same rig |

Notes fixed here:

- External sets have no gas sensor, and their sRGB and thermal images are not taken together; pairing is random
  within groups.
- Pomegranate thermal images are not used (no licence).
- No non-produce natural-image set is used; far-OOD is the constructed set above.
- Fruits-360 "Gooseberry" (*Ribes*) is a different plant from Indian gooseberry and belongs to `fruits360_new`.
- External thermal images carry camera overlays (logos, scale bars); results on thermal tiers are reported with
  this stated. If a thermal tier is detected with AUROC ≥ 0.99, overlays are cropped and the tier re-scored as a
  sensitivity check.
- `lofo_heldout` is used only if the notebook 09 checkpoints reproduce notebook 09's reported LOFO results
  (same check as for notebook 04). Otherwise the tier is dropped and the deviation logged.

## 4. Common statistical procedure

- **Ensemble.** A model's prediction is the mean of its ten seeds' probabilities.
- **Spoilage threshold.** k-fold median threshold on the calibration pool (Phase 1 procedure, K = 6), never on test.
- **Intervals.** Percentile bootstrap, B = 10,000. Resampling unit: trajectory for TR-6 test metrics, specimen for
  leave-one-specimen-out, trajectory (TR-6) or sample (external) for OOD metrics, trajectory for per-day fault
  metrics (cluster bootstrap).
- **Paired comparison.** Δ⁽ᵇ⁾ = metric_A⁽ᵇ⁾ − metric_B⁽ᵇ⁾ on the same replicates; 95% interval and two-sided bootstrap
  p-value (2 × the smaller tail share of Δ⁽ᵇ⁾ around 0).
- **Multiple comparisons.** Benjamini–Hochberg at FDR 0.05 within each family below. Only the tests listed as
  primary enter a family; everything else is reported descriptively, without p-values.
- **Significance language.** "Better" means the corrected p < 0.05 and the 95% interval of Δ excludes 0.

| Family | Primary tests |
|---|---|
| C1 | Full trimodal vs each of the 8 matched baselines, test F1 (8 tests); same on pooled leave-one-specimen-out F1 for early and late fusion (2 tests) |
| C2 | Each of energy, Mahalanobis, ensemble vs MSP, AUROC on `lofo_heldout` and on near-OOD (guava + FruitVision same produce) (6 tests) |
| C3 | Auto-masking vs no masking, F1 at κ = 4, per gas fault type (4 tests) |
| C4 | Best modality-dropout rate vs Phase 1, F1 under persistent and under correlated failure (2 tests) |
| C6 | Dense vs Phase 1 regression, MAE on not-spoiled test days (1 test) |

## 5. C1 Evaluation protocol

- **Variants** (Table 2 of the methodology): unimodal sRGB, thermal, gas; bimodal sRGB+thermal, sRGB+gas,
  thermal+gas (mask-gated attention); early fusion; late fusion; full trimodal. Same encoders, optimiser,
  augmentation, epochs (30), threshold procedure, gas normalisation and pooling as Phase 1. Hyperparameters are
  the Phase 1 values and are not re-tuned.
- **Seeds.** 10 per variant, everywhere.
- **Run-to-run variation.** The full trimodal model is trained twice (runs A and B, 10 seeds each) with
  deterministic settings. Run A is the trimodal row of the matched table. Reported: |F1_A − F1_B| and
  |AUC_A − AUC_B|, plus both against the Phase 1 checkpoints.
- **Leave-one-specimen-out.** 12 rounds (one specimen = one produce × label), each training on the other 11
  specimens' days from all splits; full trimodal, early fusion and late fusion, 10 seeds each. Predictions are
  pooled over the 12 rounds before scoring; cluster bootstrap over specimens. The confound that a held-out
  specimen's produce still appears in training (through its other-label specimen) is stated.
- **Nested cross-validation.** Inside each round, the spoilage threshold is chosen by the Phase 1 k-fold median
  on the round's training specimens. Hyperparameters are not selected in the inner loop.
- **Metrics.** F1 and AUC with 95% intervals; ECE (10 equal-width bins) and Brier score.
- **Fallback if compute runs short.** Leave-one-specimen-out for the full trimodal model only (10 seeds). Logged if used.

## 6. C2 OOD detection with abstention

- **Scores** (frozen reference model): MSP 1 − max_c p̄(c|x); energy −T log Σ_c exp(f̄_c/T) with T = 1 on
  seed-averaged logits; Mahalanobis min_c (H_T − μ_c)ᵀ Σ_λ⁻¹ (H_T − μ_c) per seed, averaged over seeds, with
  Ledoit–Wolf shrinkage λ fitted on training H_T; ensemble variance of p_s(spoiled) over the 10 seeds.
- **Unit.** Every input is scored as a single day, because external samples are single days without gas. The
  in-distribution reference is the 18 TR-6 test days scored one at a time with the inputs available on that day.
  Full TR-6 test trajectories are scored as well and reported separately.
- **Threshold τ.** Set on the 21 TR-6 validation days at 95% acceptance (the ⌈0.95 · 21⌉-th smallest score);
  sensitivity at 90% and 99% (with 21 days, 99% is the maximum).
- **Detection metrics.** AUROC, FPR at 95% TPR, AUPR (OOD as positive), per score and tier, TR-6 test days as
  negatives.
- **Abstention.** Risk–coverage curve and AURC on TR-6 test and on tiers with labels; F1 on accepted inputs at
  80%, 90% and 100% coverage.
- **Comparison across models.** The same scores computed for early fusion, late fusion and the unimodal sRGB
  model from C1, reported descriptively.
- **E3.** Six-class produce head on stopped-gradient H_T, trained per leave-one-fruit-out fold on five produce;
  u_prod = 1 − max_j q_j; compared with the four scores on `lofo_heldout`, descriptively.

## 7. C3 Faulty-sensor detection with automatic masking

- **Fault scores.** Per-modality Mahalanobis distance on the modality's 64-d embedding (before masking), Ledoit–Wolf
  shrinkage, fitted on training days; gas additionally uses r_t = |ĝ_t − g_t| from the gas-reconstruction head,
  combined as the mean of the two scores' ranks on validation days.
- **Thresholds.** τ_k at 95% acceptance of clean validation days, per modality.
- **Masking.** a′ = a(1 − 1[d > τ]); abstain if all three flags are 0.
- **Gas faults** on test trajectories, in units of σ_j from E4 (`gas_behaviour.json`; the session-index feature is
  never perturbed). Severities **κ ∈ {0.5, 1, 2, 4, 8}**: E4 measured healthy behaviour at a typical left−right gap of
  0.53σ, a maximum of 1.59σ and a maximum drift of 2.32σ, so κ = 0.5 and 1 lie inside healthy noise, κ = 2 at its
  edge and κ = 4 and 8 beyond it. **Primary severity: κ = 4.**

  | Fault | Model | Parameters |
  |---|---|---|
  | Drift | x̃_t = x_t + κσ_j t/T | from the first day |
  | Spike | x̃_t = x_t + κσ_j with probability q per day | q = 0.3 |
  | Stuck-at | x̃_t = x_{t0} for t ≥ t0 | t0 = first day; κ not used |
  | Noise | x̃_t = x_t + ε_t, ε_t ~ N(0, (κσ_j)²) | |
  | Left/right disagreement | right sensor offset by κσ_right, |left − right| recomputed | |

- **Image faults** (three severities each, fixed before scoring): thermal global offset, palette mismatch, blur,
  occlusion; sRGB colour cast, blur, occlusion, background replacement. Severity parameters are fixed in the C3
  code before any detector is scored, and recorded in that notebook's first committed version.
- **Metrics.** Per-day detection AUROC per modality, fault type and severity (cluster bootstrap over trajectories);
  F1 with no masking, auto-masking and oracle masking; false-masking rate on clean test days and on test days with
  days-until-spoilage 0.
- **Real shift.** The fault scores are also reported on the external tiers, descriptively.
- 10 random fault draws per (fault, severity); results averaged over draws.

## 8. C4 Realistic failures and modality-dropout training

- **Failure models** on test trajectories: two-state Markov chain per modality with (p_f, p_r) ∈
  {(0.1, 0.5), (0.2, 0.5), (0.3, 0.5)} (bursts) and (p_f, 0) for p_f ∈ {0.1, 0.2, 0.3} (persistent); correlated
  outage removing two or three modalities together on the same days with the same p_f grid; last-day failure of
  each single modality and each pair. 20 draws per setting.
- **Modality dropout training.** a_k ~ Bernoulli(1 − p_drop) per day during training, p_drop ∈ {0.1, 0.2, 0.3},
  at least one modality kept; 10 seeds per rate; one image per day (as Phase 1). The rate compared in the primary
  tests is the one with the highest clean F1 on validation.
- **Compared models.** Phase 1 reference, the three dropout models, early fusion, late fusion.
- **Metrics.** F1 against failure severity under each model; clean test F1.

## 9. C5 Calibration and conformal prediction

- **Temperature scaling.** One T on the 12 validation trajectories (NLL), applied to seed-averaged logits.
- **Calibration metrics.** ECE (10 equal-width bins), Brier score, reliability diagrams, before and after scaling,
  on test trajectories.
- **Split conformal.** Nonconformity 1 − p(y|x); α = 0.1 with the 12 validation trajectories as the calibration set;
  as a second analysis, calibration pooled over the leave-one-specimen-out rounds of C1. Reported: achieved coverage,
  mean set size, share of {both}.

## 10. C6 Shelf-life regression and freshness stages

- **Dense supervision.** Causal mask; per-day Huber loss (δ = 1) with per-produce weights inversely proportional
  to the produce's number of training days; 10 seeds; otherwise Phase 1 settings.
- **Hurdle.** ŝ_t = (1 − p(spoiled)_t) g(H_t).
- **Evaluation.** MAE on not-spoiled test days (primary), on all test days and per produce; baselines: always 0
  and the training-set mean of not-spoiled days. R² is reported but not used for decisions.
- **Stages.** r_t = s_t / S_tot per specimen; Fresh (r > 0.66), Ripe (0.33 < r ≤ 0.66), Near spoilage (0 < r ≤ 0.33),
  Spoiled (r = 0). If a stage has fewer than 3 training days in total, it is merged with its neighbour towards
  Spoiled, and the merge is reported. CORAL head; metrics: stage accuracy, within-one-stage accuracy, quadratic
  weighted kappa against the most-common-stage baseline.

## 11. Success criteria

| Chapter | Criterion (all on TR-6 test unless stated) |
|---|---|
| C1 | All 9 variants run with 10 seeds, leave-one-specimen-out completed for at least the full model, run-to-run variation reported. (Delivery criterion: no particular difference is required.) |
| C2 | At least one score beats MSP on AUROC on `lofo_heldout` **and** on near-OOD (primary tests, corrected); F1 on accepted inputs higher at 80% and at 90% coverage than at 100% on TR-6 test. |
| C3 | At κ = 4, auto-masking recovers ≥ 50% of the F1 gap between no masking and oracle masking (mean over gas fault types, with 95% interval); false-masking rate on clean test days < 10%. |
| C4 | The selected dropout model has a smaller F1 drop than Phase 1 under persistent and under correlated failure (primary tests, corrected); its clean F1 differs from Phase 1 by no more than the C1 run-to-run variation. |
| C5 | ECE after scaling < ECE before; conformal coverage within the finite-sample bound of 90%. |
| C6 | Dense MAE on not-spoiled test days below both baselines (primary test vs Phase 1); within-one-stage accuracy and weighted kappa above the most-common-stage baseline; spoilage F1 not lower than Phase 1 by more than the C1 run-to-run variation. |

The extra items (E2–E9) have no pass mark; they are reported against the settings in the methodology document, with
these fixed now: E2 random image per epoch, then attention pooling and test-time averaging; E5 cost ratios
c_FN/c_FP ∈ {1, 2, 5, 10} and a 10% inspection budget; E6 TENT on the EfficientNet branch, guava and FruitVision
tiers; E7 few-shot k ∈ {1, 2, 4, 8}; E8 RGB–thermal contrastive pre-training on TR-6 images only; E9 budgets of
1, 2 and 5 synthetic trajectories per class, against random, herding and k-center selection, 10 seeds.

## 12. Deviations after freezing

| Date | Section | Change | Reason |
|---|---|---|---|
| | | | |

### Decided before freezing (differences from the methodology document of 10 December 2026)

| Item | Methodology | This plan | Reason |
|---|---|---|---|
| Gas severities | κ ∈ {0.5, 1, 2, 4} | κ ∈ {0.5, 1, 2, 4, 8}, κ = 4 primary | E4: κ ≤ 2 lies within healthy sensor behaviour |
| Leave-one-specimen-out | All 9 variants | Full, early and late fusion | 9 × 12 × 10 runs ≈ 450 h of training |
| Nested CV | Threshold and hyperparameters | Threshold only | Hyperparameters fixed from Phase 1; inner tuning would multiply training ~5× |
| OOD unit | Trajectory | Single day, cluster bootstrap over trajectories; full trajectories reported separately | External sets are single images without gas |
| Far-OOD | Non-produce, blank and blocked frames | Blank, noise and blocked | No licensed non-produce set selected |
| Pomegranate | If permitted | Not used | No licence |
| Guava labels | rot → spoiled | diseased (incl. rot) → spoiled | The set groups all diseases in one folder |
