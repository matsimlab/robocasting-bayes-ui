# Multi-Fidelity GPR Validation: SiO₂ Batch Transfer

*2026-12-04 · Nazarii Mediukh*

Using the 2025 SiO₂ grid (57 prints) as low-fidelity data improves **height** prediction for the 2026 SiO₂ batch: leave-one-out MAE 0.095 vs 0.123 mm, lower in 10 of 13 replicates, with better-calibrated intervals. For **width**, it helps only when 2–3 target experiments are available. From 4 onwards the single-batch model is more accurate (0.247 vs 0.368 mm with 7), and the app's comparison correctly flags negative transfer in 12 of 13 replicates.

Three alternative multi-fidelity models (input-dependent ρ, NARGP-style, kernel transfer) don't change this: none beats the single-batch model on width with 7 points. One of them, borrowing only the kernel length-scale from the 2025 batch, gives the best width predictions with 4–5 target points.

No MoSi₂ data exists yet. Both batches are SiO₂ printed nine months apart, so this tests transfer between batches, not between materials.

---

## Setup

Each replicate trains on all 57 low-fidelity prints and 8 target points. It is evaluated by leave-one-out over the 8 target settings.

- **Low fidelity:** SiO₂ grid printed on 12 Aug 2025 (`raw_data/low.csv`): speed 3–22 mm/s, extrusion multiplier 0.4–0.8, 1–3 layers, 57 prints.
- **Target ("high"):** SiO₂ printed on 25 May 2026 (`raw_data/high.xlsx`): 8 settings, single layer. Each setting was printed as 13 consecutive strips.
- **Replicates:** strip *k* of every setting forms one target dataset of 8 points, giving 13 replicate datasets.
- **Models compared:**
  - single-batch GPR, trained on the target points only;
  - the app's multi-fidelity model, f_target = ρ · f_low + δ;
  - the old-batch GPR used directly, without correction;
  - three alternative multi-fidelity models, compared in [their own section](#alternative-multi-fidelity-models).

| Setting | Speed (mm/s) | Extrusion multiplier | Inside the 2025 range? |
| --- | --- | --- | --- |
| 0 | 11.13 | 0.66 | Yes |
| 1 | 4.28 | 0.93 | No (multiplier > 0.8) |
| 2 | 9.64 | 0.40 | Yes |
| 3 | 7.77 | 1.12 | No (multiplier > 0.8) |
| 4 | 3.98 | 0.85 | No (multiplier > 0.8) |
| 5 | 10.46 | 0.51 | Yes |
| 6 | 6.78 | 1.02 | No (multiplier > 0.8) |
| 7 | 5.88 | 0.78 | Yes |

Half of the target settings lie outside the multiplier range of the 2025 batch, so the low-fidelity model has to extrapolate there.

### Strip drift

![Width and height along the strip sequence](results/strip_drift.png)

- **Width drifts upward along the print order.**
  - Settings 0, 1, 5 and 7 rise steadily: about +0.03 to +0.08 mm per strip, Spearman 0.85–0.97.
  - The widest settings, 3 and 6, rise over the first 3–4 strips and then plateau.
  - Setting 2 (the narrowest) is flat.
- **Height has no consistent trend.**

The drift is why the analysis uses 13 replicates rather than one. The conclusions below hold across all of them.

---

## Results

Multi-fidelity wins on height and gives better-calibrated uncertainty on both outputs. With 7 target points, it loses on width accuracy.

| Output | Model | MAE (mm) | RMSE (mm) | R² | 95% coverage | Interval half-width (mm) | NLPD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Height | **Multi-fidelity** | **0.095** | **0.112** | **0.72** | 91% | 0.23 | **−0.65** |
| Height | Single batch | 0.123 | 0.147 | 0.50 | 82% | 0.22 | 0.98 |
| Height | Old batch alone | 0.462 | 0.571 | −6.04 | 99% | 0.90 | 0.75 |
| Width | Multi-fidelity | 0.368 | 0.420 | 0.94 | 99% | 1.23 | **0.69** |
| Width | **Single batch** | **0.247** | **0.295** | **0.97** | 81% | 0.55 | 2.73 |
| Width | Old batch alone | 0.765 | 1.115 | 0.60 | 72% | 1.55 | 2.19 |

Values are means over the 13 replicates. Each replicate is evaluated by leave-one-out over its 8 target settings. NLPD (negative log predictive density) scores accuracy and uncertainty together; lower is better.

![Per-replicate MAE, single batch vs multi-fidelity](results/replicates.png)

- **Consistency across replicates:**
  - Height: multi-fidelity has lower MAE in 10 of 13 replicates, and in 9 the margin exceeds 10%, so the app's verdict is "multi-fidelity better".
  - Width: it is worse in 12 of 13, and the verdict is "negative transfer".
- **ρ is stable:** 0.69–0.81 for width and 0.29–0.44 for height. The link between batches is identified consistently, not fitted to noise.
- **The correction matters:** the old-batch model used directly is 2–5× worse than either trained model. The batches differ, and multi-fidelity recovers most of that difference from 7 target points.
- **Calibration:**
  - The single-batch intervals are too narrow, covering 81–82% of held-out values instead of 95%.
  - The multi-fidelity intervals are honest, but for width they are also 2.2× wider.

### Learning curve

![Test MAE vs number of target experiments](results/learning_curve.png)

Method: for each training size, 10 random subsets of the 8 settings were used for training, and the held-out settings were used for testing. This was repeated for all 13 replicates.

| Target experiments | Width: single (mm) | Width: multi (mm) | Multi better (width) | Height: single (mm) | Height: multi (mm) | Multi better (height) |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1.57 | **1.12** | 13 / 13 | 0.194 | **0.134** | 12 / 13 |
| 3 | 0.92 | **0.81** | 10 / 13 | 0.162 | **0.125** | 13 / 13 |
| 4 | **0.49** | 0.66 | 0 / 13 | 0.139 | **0.088** | 13 / 13 |
| 5 | **0.49** | 0.62 | 1 / 13 | 0.148 | **0.103** | 13 / 13 |
| 6 | **0.34** | 0.53 | 0 / 13 | 0.127 | **0.104** | 10 / 13 |
| 7 | **0.27** | 0.39 | 1 / 13 | 0.136 | **0.104** | 10 / 13 |

- **Height:** multi-fidelity is better at every training size, with 18–37% lower MAE.
- **Width:** it is better only with 2–3 experiments, by 28% and 11%. After that the single-batch model learns the new batch faster than the transfer bias can be corrected.

---

## Why width transfer fails

![2025 batch prediction vs 2026 measurement per setting](results/fidelity.png)

The 2025 batch printed the **slow settings** (4–6 mm/s) 1.3–2.2 mm wider than the 2026 batch. Elsewhere the two agree. No single scale factor ρ can link them.

| Setting | Speed (mm/s) | Multiplier | Measured width (mm) | 2025-batch prediction (mm) | Error, single batch (mm) | Error, multi-fidelity (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 3.98 | 0.85 | 4.29 | 6.51 | 0.30 | 0.40 |
| 1 | 4.28 | 0.93 | 5.42 | 6.76 | 0.28 | 0.32 |
| 7 | 5.88 | 0.78 | 3.71 | 5.41 | 0.21 | 0.30 |
| 6 | 6.78 | 1.02 | 6.16 | 6.34 | 0.21 | 0.32 |
| 3 | 7.77 | 1.12 | 6.28 | 6.28 | 0.48 | 0.69 |
| 2 | 9.64 | 0.40 | 1.39 | 1.33 | 0.19 | 0.21 |
| 5 | 10.46 | 0.51 | 1.68 | 1.86 | 0.10 | 0.25 |
| 0 | 11.13 | 0.66 | 2.93 | 2.95 | 0.22 | 0.46 |

Rows are sorted by speed. Values are means over the 13 replicates, and errors are leave-one-out.

- **Fast settings agree:** at 6.8 mm/s and above, the 2025 model is within 0.0–0.2 mm of the 2026 measurements. This includes settings 3 and 6, which lie outside the 2025 multiplier range.
- **Slow settings diverge:**
  - At settings 4, 1 and 7, the 2025 batch is 1.3–2.2 mm wider.
  - Setting 7 is inside the 2025 range, so this is a change in the ink's behaviour at low speed, not only extrapolation.
  - One plausible cause is a stiffer 2026 ink that spreads less when deposited slowly. This is not verified.
- **Consequence:**
  - AR1 fits one compromise ρ, about 0.75.
  - The discrepancy GP cannot fully correct the speed-dependent offset from 7 points.
  - The single-batch model has no such bias.

Height transfers better. The 2026 heights stay within 1.1–1.7 mm, and the 2025 model ranks the settings in nearly the same order. With ρ ≈ 0.35 the low-fidelity model mainly contributes the shape of the response.

---

## Alternative multi-fidelity models

None of the three alternatives makes transfer beat the single-batch model on width with 7 target points. For height, the app's constant-ρ AR1 remains the best overall. These models exist only in the analysis code (`analysis/mf_variants.py`), not in the app.

| Model | How it uses the 2025 batch | Settings |
| --- | --- | --- |
| **AR1, ρ(speed)** | f_target = ρ(x) · f_low + δ, with ρ(x) = β₀ + β₁ · speed | Priors: β₀ ~ N(1, 0.5²) as in the app; β₁ ~ N(0, 0.5²) per standard deviation of speed (4.9 mm/s). Chosen *after* seeing the speed-dependent width offset |
| **NARGP-style** | One GP on the inputs plus the 2025 prediction, [speed, multiplier, layers, μ_low(x)]. The link can be nonlinear and input-dependent | Separate length-scale for each input (ARD RBF). Simplified relative to Perdikaris et al. (2017): the low-fidelity uncertainty is not propagated, and there is no separate additive discrepancy kernel |
| **Kernel transfer** | Target-only GP whose RBF length-scale is fixed to the 2025 GP's. The old batch says how smooth the response is, not what values it takes | Amplitude and noise are fitted to the target points |

### Leave-one-out with 7 target points

| Output | Model | MAE (mm) | 95% coverage | Interval half-width (mm) | NLPD | Lower MAE than single batch |
| --- | --- | --- | --- | --- | --- | --- |
| Width | **Single batch** | **0.247** | 81% | 0.55 | 2.73 | — |
| Width | AR1, constant ρ (app) | 0.368 | 99% | 1.23 | **0.69** | 1 / 13 |
| Width | AR1, ρ(speed) | 0.343 | 93% | 1.24 | 0.80 | 1 / 13 |
| Width | NARGP-style | 0.317 | 71% | 0.52 | 11.30 | 1 / 13 |
| Width | Kernel transfer | 0.310 | 86% | 0.73 | 0.79 | 5 / 13 |
| Height | Single batch | 0.123 | 82% | 0.22 | 0.98 | — |
| Height | **AR1, constant ρ (app)** | **0.095** | 91% | 0.23 | **−0.65** | 10 / 13 |
| Height | AR1, ρ(speed) | **0.095** | 84% | 0.21 | −0.33 | 11 / 13 |
| Height | NARGP-style | 0.121 | 68% | 0.17 | 10.44 | 6 / 13 |
| Height | Kernel transfer | 0.106 | 85% | 0.20 | 0.98 | 11 / 13 |

All five models used identical folds and training subsets. The single-batch and constant-ρ rows reproduce the Results table above exactly.

### Learning curves

![Learning curves of all five models](results/variants_learning_curve.png)

The best width model changes with the number of target points. For height, constant-ρ AR1 is best almost everywhere.

| Target experiments | Best for width (MAE, mm) | Best for height (MAE, mm) |
| --- | --- | --- |
| 2 | AR1, constant ρ (1.12) | AR1, constant ρ (0.134) |
| 3 | AR1, constant ρ (0.81) | AR1, constant ρ (0.125) |
| 4 | Kernel transfer (0.39; best in 13 / 13 replicates) | AR1, constant ρ (0.088) |
| 5 | Kernel transfer (0.40; best in 12 / 13 replicates) | AR1, constant ρ (0.103) |
| 6 | Single batch (0.34) | AR1, constant ρ (0.104) |
| 7 | Single batch (0.27) | AR1, ρ(speed) (0.097) |

### What the alternatives show

- **ρ(speed) confirms the diagnosis but only partly fixes it.**
  - Width: β₁ is positive in all 13 replicates (0.23–0.42), so ρ ≈ 0.8 at 4 mm/s and ≈ 1.3 at 11 mm/s. That is the speed-dependent offset seen in the fidelity plot.
  - Height: β₁ ≈ 0 (−0.13 to 0.00), so a constant ρ is adequate there.
  - Per setting, it fixes 0 and 3 (0.46 → 0.19 and 0.69 → 0.25 mm) but worsens 2 and 7 (0.21 → 0.40 and 0.30 → 0.64 mm). A straight line in speed is too crude for the change between the batches.
- **NARGP-style needs more data than this.**
  - At 2–3 target points it is the worst model.
  - Its intervals are badly overconfident: 68–71% coverage and NLPD above 10. Four length-scales fitted from at most 7 points overfit.
- **Kernel transfer is the robust choice in the middle.**
  - At 4–5 points it beats every other width model: 0.39–0.40 mm vs 0.49 for single batch and 0.62–0.66 for AR1.
  - At 2–3 points it cannot use the 2025 values, so it is as poor as a GP with no transfer.
- **No single model wins everywhere for width:** constant-ρ AR1 at 2–3 points → kernel transfer at 4–5 → single batch at 6–7.

**Caveat:** these are four extra candidates evaluated on the same 8 settings, and ρ(speed) was designed after seeing this data. The best-model-per-size table is a set of hypotheses to check on the MoSi₂ pilot, not a result.

---

## What the evidence supports

The data support three claims and rule out a fourth.

1. **Multi-fidelity transfer improves height prediction between SiO₂ batches.** MAE is 23% lower, error is lower at every training size, and calibration is better.
2. **With 2–3 target experiments it improves both outputs.** This is the regime multi-fidelity is meant for. With 2 target experiments it beats the single-batch model in 13 of 13 replicates for width and 12 of 13 for height.
3. **The app detects negative transfer.** The leave-one-out verdict flags width in 12 of 13 replicates, so the tool tells the user when not to rely on the low-fidelity batch.
4. **Not supported:** that multi-fidelity is generally more accurate. For width with 4 or more target experiments the single-batch model beats the app's model, because the speed response changed between the batches. Three alternative transfer models don't close the gap at 7 points. Kernel transfer does beat the single-batch model at 4–5 points, but that is a post-hoc finding.

These results come from SiO₂ → SiO₂. Transfer to MoSi₂ needs its own pilot, since a different material is likely to be less similar than two batches of the same powder.

---

## Limitations and next steps

- **Small target set:** there are only 8 settings. The 13 replicates repeat the same 8 settings and ink, so they measure strip-to-strip variability, not independent experiments.
- **Extrapolation:** 4 of 8 target settings use multipliers above the 2025 maximum of 0.8.
- **Strip drift is not modelled.** It is unknown which strip best matches how the 2025 prints were made, but the results hold across all 13.
- **Link between batches:** a linear speed-dependent ρ and a NARGP-style nonlinear link were tried; neither captures the width change from 7 points. A full NARGP, which propagates low-fidelity uncertainty, was not tried.
- **Next:**
  - Run a MoSi₂ pilot of 5–8 prints across the SiO₂ grid's multiplier range, ideally at settings already printed in SiO₂.
  - Repeat this protocol on it, with the five models fixed in advance.
  - If kernel transfer again wins at 4–5 points, consider adding it to the app.

---

## Reproduce

The single-batch and AR1 numbers come from the app's own model code (`multi_fidelity.py`, `models.py`), run outside the UI. The alternative models are in `analysis/mf_variants.py`.

1. `python analysis/convert_high.py` converts `raw_data/high.xlsx` to `raw_data/high.csv`. It fills speed and multiplier from the setting number and adds the strip index; it needs `openpyxl`.
2. `python analysis/mf_validation.py` runs the comparison and learning curve for each of the 13 replicates. It takes about 6 minutes and writes `analysis/results/mf_validation.json` and `analysis/results/mf_validation_metrics.csv`.
3. `python analysis/mf_variants_validation.py` runs all five models with the same protocol, one process per replicate. It takes about 3 minutes and writes `analysis/results/mf_variants.json` and `analysis/results/mf_variants_metrics.csv`.
4. `python analysis/make_figures.py` writes the figures in `analysis/results/`.

Model settings:
- GPR kernel: ConstantKernel · RBF + WhiteKernel.
- ρ: MAP estimate on [0, 3] with prior N(1, 0.5²).
- Features: speed, extrusion multiplier and layer count, standardized with one scaler fitted on both batches.
