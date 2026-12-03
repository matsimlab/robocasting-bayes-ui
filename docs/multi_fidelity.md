# Batches and Multi-Fidelity GPR — Implementation Notes

This document describes what was added to support **experiment batches** and **two-level
multi-fidelity Gaussian process regression**: the motivation, the data model, the model, how it
is validated, how it shows up in the app, and what was verified. User-facing instructions are in
the [README](../README.md#6-batches-and-multi-fidelity).

---

## 1. Motivation

Robocasting experiments with the target ink (e.g. MoSi₂) are expensive. A cheaper proxy ink
(e.g. SiO₂) can be printed many times across the parameter range. If the two inks respond to the
slicer parameters in a related way, the cheap experiments should reduce the number of expensive
experiments needed to model — and optimize — the target ink.

This is framed as **transfer from a cheap proxy batch**: many low-fidelity experiments inform a
few high-fidelity ones. Whether the transfer actually helps is not assumed; the app measures it
against a model trained on the target batch alone, and reports negative transfer when the proxy
makes predictions worse.

## 2. Concepts and decisions

| Decision | Rationale |
|---|---|
| Experiments are grouped into **batches**, not tagged with a material | A batch can be a different material *or* the same material with a different powder/particle size |
| Batch properties are **not** model inputs | Inputs stay the 3 slicer features used throughout the app; batch identity selects the training data instead |
| The **single-batch** GPR is trained within one batch only | Mixing inks in one GP would average incompatible responses |
| **Multi-fidelity uses exactly two batches** (low → target) | Not "all other batches vs one": the user picks the proxy explicitly, and the comparison stays interpretable |
| **Two-level AR1 co-kriging** (GP on low data + GP mapping low → high) | Established approach (Kennedy & O'Hagan 2000), cheap to fit, interpretable scale factor ρ |
| Validation = single-batch GP on the target batch vs the multi-fidelity model | Directly answers "does the proxy batch help?" |

## 3. Data model and migration (`database.py`)

### Schema

New table:

```sql
CREATE TABLE batches (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

New columns (added with `ALTER TABLE` when missing):

| Table | Column | Meaning |
|---|---|---|
| `experiments` | `batch_id` | Batch the experiment belongs to |
| `suggested_experiments` | `batch_id` | Target batch the suggestion was made for |
| `suggested_experiments` | `low_fidelity_batch_id` | Low-fidelity batch (multi-fidelity suggestions only) |
| `suggested_experiments` | `model_type` | `'single_batch'` or `'multi_fidelity'` |

### Migration

`init_db()` calls `_assign_unbatched_records()` on every start:

- If no batch exists, it creates **`Batch 1`** ("Experiments recorded before batches were introduced").
- Experiments and suggestions without a batch (old databases, the CSV import) are assigned to the
  lowest-id batch; old suggestions get `model_type = 'single_batch'`.

An existing database therefore behaves exactly as before after the upgrade: all data is in one
batch and the default model is the single-batch GPR.

### New / changed functions

| Function | Change |
|---|---|
| `get_data(include_archived, batch_id)` | Optional batch filter |
| `get_data_for_display(...)` | Adds the batch name as a `batch` column |
| `add_data_point(data_point)` | Requires `data_point['batch_id']` |
| `add_suggested_experiment(..., batch_id, low_fidelity_batch_id, model_type)` | Stores the model context; **returns the new suggestion id** |
| `get_suggested_experiments()` | Joins `batch_name` and `low_fidelity_batch_name` |
| `get_batches()` | Batches with active/archived experiment counts |
| `add_batch(name, description)`, `update_batch(...)` | Raise `ValueError` on empty or duplicate names |
| `assign_experiments_to_batch(ids, batch_id)` | Moves experiments between batches |

## 4. The model (`multi_fidelity.py`)

### Formulation

Recursive autoregressive (AR1) co-kriging — Kennedy & O'Hagan (2000), in the recursive
formulation of Le Gratiet & Garnier (2014):

```
f_target(x) = ρ · f_low(x) + δ(x)
```

1. **GP_low** is trained on the low-fidelity batch only.
2. **ρ** and the **discrepancy GP δ** are trained on the target batch only, on the residuals
   `y_target − ρ · μ_low(x)`.

Both GPs are the same fixed configuration as the single-batch model (`models.make_gpr()`):
`ConstantKernel · RBF + WhiteKernel`, `alpha=1e-10`, `normalize_y=True`, 5 optimizer restarts,
`random_state=42`. Features are standardized with **one scaler fitted on both batches**, so both
GPs share an input space. Width and height are modeled independently.

The design does not need to be nested: GP_low is evaluated wherever the target experiments are.
Target experiments at parameters also printed with the proxy ink still give the cleanest
estimates of ρ and δ.

### Estimating ρ

ρ is the **MAP estimate** on `[0, 3]`:

```
ρ̂ = argmin  −log p(y_target − ρ·μ_low | δ-GP)  +  ½ ((ρ − 1) / 0.5)²
```

- The log marginal likelihood is corrected for `normalize_y` (sklearn reports it for the
  standardized targets): `LML − n · log(σ_y)`. Without the correction, likelihoods for different
  ρ — which produce residuals with different scales — are not comparable.
- Search: a 13-point grid over `[0, 3]` (the objective can be multimodal), then bounded Brent
  refinement between the neighbours of the best grid point. During the search δ is fitted with
  0 optimizer restarts (cheap, deterministic); the final δ uses the configured restarts.

**Why the prior ρ ~ N(1, 0.5²).** With pure maximum likelihood ρ was unidentifiable when the
target batch covered a narrow region: if μ_low barely varies over the target points, ρ trades off
against δ's constant level. In one leave-one-out fold on real data, every training point had
`layer_count = 3`, ρ jumped to 2.14, and the held-out `layer_count = 1` print was predicted at
**−2.7 mm**. The weak prior keeps ρ near 1 unless the data clearly say otherwise; with it, height
LOO MAE in that case dropped from 0.99 to 0.50 mm (single-batch: 0.85 mm). Well-identified cases
are not affected. The constants (`RHO_BOUNDS`, `RHO_PRIOR_MEAN`, `RHO_PRIOR_STD`) are at the top
of `multi_fidelity.py`; increase `RHO_PRIOR_STD` to approach pure ML.

Interpretation: ρ ≈ 1 — inks respond alike; far from 1 — proportional difference; ≈ 0 — the
proxy carries no information and the model reduces to a single-batch GP on the target batch.

### Prediction

```
mean(x) = ρ · μ_low(x) + μ_δ(x)
var(x)  = ρ² · σ²_low,latent(x) + σ²_δ(x)
```

`σ²_low,latent` excludes the low batch's WhiteKernel noise
(`noise_level · σ_y²`), because the proxy's measurement noise is not part of the target response.
The target batch's noise is included through δ.

### Code structure

| Item | Purpose |
|---|---|
| `AR1GaussianProcess(low_model, n_restarts_optimizer)` | `fit(X_high, y_high)`, `predict(X, return_std)`; same interface as `GaussianProcessRegressor`, so prediction and optimization code is unchanged. Takes an already fitted GP_low so it can be reused across CV folds. Exposes `rho_`, `kernel_` (string with ρ and both kernels), `alpha`, `normalize_y` |
| `train_multi_fidelity_models(low_data, high_data)` | Cached (`st.cache_resource`). Returns `(width_model, height_model, info)` with `n_low`, `n_high`, `rho` per target, or `(None, None, {'error': msg})` |
| `check_batch_sizes(n_low, n_high)` | Minimum **3 target** and **5 low-fidelity** valid experiments |
| `compare_single_vs_multi(low_data, high_data)` | Cached cross-validated comparison (section 5) |
| `learning_curve(low_data, high_data, repeats=5)` | Cached learning curve (section 5) |

Supporting changes in `models.py`:

- `make_gpr()` and `prepare_training_data()` extracted so both models use identical GPs and
  cleaning; `FEATURES` / `METADATA_COLUMNS` constants (`batch_id` is metadata, not a feature).
- `train_gpr_models()` now uses **leave-one-out** CV when a batch has fewer than 10 experiments
  (5-fold fails or is meaningless on a new batch) and requires at least 3 experiments.
- `make_prediction()` also returns `width_rho` / `height_rho` (`None` for single-batch models).

## 5. Validation

### Cross-validated comparison (`compare_single_vs_multi`)

Over the **target batch**: leave-one-out for up to 15 target experiments, 10-fold above that. In
each fold the held-out target points are excluded from both models:

- **Single batch**: GP trained on the remaining target experiments.
- **Multi-fidelity**: the full low-fidelity batch + the remaining target experiments.

Metrics per target (width, height) and model:

| Metric | Meaning |
|---|---|
| MAE, RMSE | Point accuracy |
| R² | Over the pooled held-out predictions (`None` if the targets have no variance) |
| 95% coverage | Fraction of held-out values inside `mean ± 1.96σ` — calibration |
| CI half-width | Mean `1.96σ` — how confident the model is |
| NLPD | Negative log predictive density — accuracy and calibration combined |

**Verdict** per target: `multi` if multi-fidelity MAE is more than 10% lower, `single` (negative
transfer) if it is more than 10% higher, otherwise `tie` (`VERDICT_MARGIN`).

The result also includes ρ fitted on the full target batch and μ_low at each target point, used
for the fidelity plot (target measurement vs low-GP prediction — a roughly straight cloud supports
the linear AR1 link).

### Learning curve (`learning_curve`)

Test MAE of both models vs the number of target experiments used for training: up to 10 sizes
from 2 to n−1, 5 random subsets each, tested on the remaining target points (1 optimizer restart
for speed). Multi-fidelity is expected to help most at small sizes and converge to single-batch
as the target batch grows.

## 6. Application changes (`app.py`, `next_point.py`, `visualization.py`)

### Sidebar — Model Setup

Used by **Predictions** and **Next Experiment**:

- **Target batch** — predictions and suggestions are made for this batch.
- **Model** — *Single batch* or *Multi-fidelity* (disabled while only one batch exists).
- **Low-fidelity batch** — shown in multi-fidelity mode; any batch except the target.

`load_active_models(setup)` trains the selected model and returns an error message instead of
stopping the page, so failures (too few experiments) are shown inline.

### Pages

| Page | Change |
|---|---|
| **Data Explorer** | Batch filter; charts colored by batch when all batches are shown. **Manage Batches** expander: create, rename/describe, move selected experiments to another batch |
| **Predictions** | Uses the active model. Single batch: CV metrics (LOO title for small batches). Multi-fidelity: ρ and LOO MAE vs single-batch. Input ranges span both batches. Shared `show_prediction_results()` replaces duplicated display code |
| **Next Experiment** | Optimizes for the target batch with the active model; stores batch, low-fidelity batch and model type with each suggestion |
| **Model Comparison** (new) | Verdict banner + *Use multi-fidelity with these batches* button (switches the sidebar), metrics table, ρ, LOO plots (measured vs predicted with 95% intervals), fidelity plots, on-demand learning curve, "How to read this" help |
| **Add New Data** | Batch selector; defaults to the batch of the linked suggestion, else the sidebar target batch |
| **Optimization History** | Batch filter; grouped by batch and dataset size; each card shows batch and model |

New plots in `visualization.py`: `create_loo_plot`, `create_fidelity_plot`,
`create_learning_curve_plot`; `create_scatter_plot` gained an optional `color` column.

`next_point.py`: both suggestion functions accept `batch_id`, `low_fidelity_batch_id`,
`model_type`, and each returned point carries its `suggestion_id`. The optimizer itself is
unchanged — it calls `predict()` on whichever model is active.

## 7. Incidental fixes

- **Suggestion linking in design-space mode**: "Use Parameters N" matched suggestions by their
  parameters; design-space suggestions share temperature, humidity and layer height, so it always
  linked the first one. Each point now links by its stored `suggestion_id`.
- **Fresh database**: `target_height` / `target_width` were only added to `suggested_experiments`
  on the second start (the `CREATE TABLE` ran after its `ALTER`s). The order is fixed.

## 8. Verification

There is no automated test suite in the repository; verification was done with scripts against a
copy of the database and Streamlit's `AppTest`.

| Check | Result |
|---|---|
| Synthetic data, true ρ = 0.8 | ρ recovered as 0.86 (width) / 0.81 (height); LOO MAE width 0.40 → 0.06, height 0.071 → 0.036 |
| Unrelated low-fidelity batch | Verdict `tie` — no harm to predictions |
| Real data, 6 experiments moved to a second batch | Multi-fidelity better on both: width 0.29 vs 0.55 mm, height 0.20 vs 0.40 mm |
| Target point outside the proxy's range (extrusion multiplier 1.0 vs 0.4–0.8) | Negative transfer correctly flagged for width |
| End-to-end `AppTest` on every page | No exceptions: batch creation, moving experiments, adding data, comparison + switch button, multi-fidelity predictions and design-space suggestions (stored with `model_type = 'multi_fidelity'` and linked ids), history filter, single-batch LOO on a 7-experiment batch |
| Performance (58-experiment target batch) | Comparison 230 s → 13 s after 10-fold above 15 points and restart-free ρ search; learning curve ~30 s; 100-call multi-fidelity optimization ~30 s |

## 9. Known limitations

- ρ is constant over the parameter space (AR1). A parameter-dependent ρ(x) or a nonlinear link
  (e.g. NARGP) would be the next step if the fidelity plot shows a curved relationship.
- The prior on ρ is a modelling choice; report it when publishing results.
- Width and height are modeled independently, as in the single-batch model.
- In design-space mode, "Target Total" in the suggestion display is still computed from slicer
  settings rather than the entered targets (pre-existing, unchanged).
- Verification scripts are not part of the repository.

## References

- Kennedy, M. C., & O'Hagan, A. (2000). Predicting the output from a complex computer code when
  fast approximations are available. *Biometrika*, 87(1), 1–13.
- Le Gratiet, L., & Garnier, J. (2014). Recursive co-kriging model for design of computer
  experiments with multiple levels of fidelity. *International Journal for Uncertainty
  Quantification*, 4(5), 365–386.
