"""Two-level multi-fidelity GPR across experiment batches

Implements the recursive autoregressive (AR1) co-kriging model of Kennedy & O'Hagan (2000)
in the recursive formulation of Le Gratiet & Garnier (2014):

    f_high(x) = rho * f_low(x) + delta(x)

    - GP_low is trained on the low-fidelity batch only (e.g. many cheap SiO2 prints)
    - rho and the discrepancy GP delta are trained on the high-fidelity batch only
      (e.g. a few expensive MoSi2 prints)

Both GPs use the same fixed GPR_RBF+White configuration as the single-batch models.
rho is the MAP estimate over the bounded interval RHO_BOUNDS: marginal likelihood of delta
plus a weakly-informative Gaussian prior N(RHO_PRIOR_MEAN, RHO_PRIOR_STD^2). Without the
prior, rho is unidentifiable when the low-GP predictions barely vary over the high points
(rho trades off against delta's constant mean) and can extrapolate wildly. rho close to 0
means the low batch carries no information about the high batch, in which case the model
reduces to a single-batch GP on the high batch.

Predictive variance: rho^2 * var_low(x) + var_delta(x), where var_low excludes the
low-batch measurement noise (it is not part of f_high).

Validation: leave-one-out over the high batch (10-fold above MAX_LOO_POINTS) comparing the
single-batch GP (high batch only) to the multi-fidelity model (all low points + the remaining
high points).

Author: Nazarii Mediukh
Institution: IPMS NASU
"""

import numpy as np
import streamlit as st
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from models import FEATURES, make_gpr, prepare_training_data

RHO_BOUNDS = (0.0, 3.0)
RHO_PRIOR_MEAN = 1.0
RHO_PRIOR_STD = 0.5
MIN_HIGH_POINTS = 3
MIN_LOW_POINTS = 5
TARGETS = {'width': 'avg_width', 'height': 'avg_height'}

# Above this many high points, cross-validation switches from leave-one-out to 10-fold
MAX_LOO_POINTS = 15
MAX_LEARNING_CURVE_SIZES = 10

# Relative MAE difference needed before one model is declared better than the other
VERDICT_MARGIN = 0.10


def _latent_std(gp, X):
    """Posterior std of the latent function, i.e. without the WhiteKernel noise term"""
    _, std = gp.predict(X, return_std=True)
    noise_var = gp.kernel_.k2.noise_level * gp._y_train_std ** 2
    return np.sqrt(np.maximum(std ** 2 - noise_var, 0.0))


def _log_marginal_likelihood(gp, n):
    """Marginal likelihood of the un-normalized targets (normalize_y rescales y by its std)"""
    return gp.log_marginal_likelihood_value_ - n * np.log(gp._y_train_std)


class AR1GaussianProcess:
    """Recursive two-level co-kriging: f_high(x) = rho * f_low(x) + delta(x)

    Takes an already fitted low-fidelity GP so that it can be shared between fits
    (the low batch does not change during cross-validation). Exposes the same
    predict(X, return_std) interface as GaussianProcessRegressor on scaled inputs.
    """

    def __init__(self, low_model, n_restarts_optimizer=5):
        self.low_model = low_model
        self.n_restarts_optimizer = n_restarts_optimizer
        # Same values as the underlying GPs, for display compatibility with single-batch models
        self.alpha = low_model.alpha
        self.normalize_y = low_model.normalize_y

    def _fit_delta(self, X, residual, n_restarts_optimizer):
        return make_gpr(n_restarts_optimizer).fit(X, residual)

    def fit(self, X_high, y_high):
        mu_low = self.low_model.predict(X_high)
        n = len(y_high)

        def neg_log_posterior(rho):
            # No optimizer restarts while searching rho keeps the objective cheap and deterministic
            gp = self._fit_delta(X_high, y_high - rho * mu_low, n_restarts_optimizer=0)
            prior = 0.5 * ((rho - RHO_PRIOR_MEAN) / RHO_PRIOR_STD) ** 2
            return -_log_marginal_likelihood(gp, n) + prior

        # Coarse grid first (the objective can be multimodal), then refine around the best value
        grid = np.linspace(*RHO_BOUNDS, 13)
        best = int(np.argmin([neg_log_posterior(rho) for rho in grid]))
        lower = grid[max(best - 1, 0)]
        upper = grid[min(best + 1, len(grid) - 1)]
        result = minimize_scalar(neg_log_posterior, bounds=(lower, upper), method='bounded',
                                 options={'xatol': 1e-3})

        self.rho_ = float(result.x)
        self.delta_model = self._fit_delta(X_high, y_high - self.rho_ * mu_low, self.n_restarts_optimizer)
        return self

    def predict(self, X, return_std=False):
        mean = self.rho_ * self.low_model.predict(X)
        if not return_std:
            return mean + self.delta_model.predict(X)
        delta_mean, delta_std = self.delta_model.predict(X, return_std=True)
        std = np.sqrt(self.rho_ ** 2 * _latent_std(self.low_model, X) ** 2 + delta_std ** 2)
        return mean + delta_mean, std

    @property
    def kernel_(self):
        return (f"rho = {self.rho_:.4f}\n"
                f"GP_low: {self.low_model.kernel_}\n"
                f"delta:  {self.delta_model.kernel_}")


def _scaled_arrays(low_data, high_data):
    """Clean both batches and scale their features with one shared scaler"""
    low = prepare_training_data(low_data)
    high = prepare_training_data(high_data)
    scaler = StandardScaler().fit(np.vstack([low[FEATURES].values, high[FEATURES].values]))
    return scaler, low, high, scaler.transform(low[FEATURES].values), scaler.transform(high[FEATURES].values)


def check_batch_sizes(n_low, n_high):
    """Return an error message if the batches are too small for multi-fidelity, else None"""
    if n_high < MIN_HIGH_POINTS:
        return (f"The target batch has {n_high} valid experiment(s); multi-fidelity needs at least "
                f"{MIN_HIGH_POINTS}. Add more target-batch experiments or use the single-batch model.")
    if n_low < MIN_LOW_POINTS:
        return (f"The low-fidelity batch has {n_low} valid experiment(s); at least {MIN_LOW_POINTS} "
                f"are needed for it to inform the target batch.")
    return None


@st.cache_resource(show_spinner="Training multi-fidelity models...")
def train_multi_fidelity_models(low_data, high_data):
    """Train AR1 width and height models from a low-fidelity and a high-fidelity batch.

    Returns: (width_model, height_model, info) with info = {'n_low', 'n_high', 'rho': {...}},
    or (None, None, {'error': message}) if the batches are too small.
    """
    scaler, low, high, X_low, X_high = _scaled_arrays(low_data, high_data)
    error = check_batch_sizes(len(low), len(high))
    if error:
        return None, None, {'error': error}

    models = {}
    for target, column in TARGETS.items():
        low_model = make_gpr().fit(X_low, low[column].values)
        model = AR1GaussianProcess(low_model).fit(X_high, high[column].values)
        model._scaler = scaler
        model._features = FEATURES
        models[target] = model

    info = {
        'n_low': len(low),
        'n_high': len(high),
        'rho': {target: model.rho_ for target, model in models.items()}
    }
    return models['width'], models['height'], info


def _metrics(y, mean, std):
    errors = y - mean
    std = np.maximum(std, 1e-9)
    return {
        'mae': float(np.mean(np.abs(errors))),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'r2': float(1 - np.sum(errors ** 2) / np.sum((y - y.mean()) ** 2)) if np.var(y) > 0 else None,
        'coverage_95': float(np.mean(np.abs(errors) <= 1.96 * std)),
        'ci_half_width': float(np.mean(1.96 * std)),
        'nlpd': float(np.mean(-norm.logpdf(y, mean, std)))
    }


def _verdict(single_mae, multi_mae):
    if multi_mae < (1 - VERDICT_MARGIN) * single_mae:
        return 'multi'
    if single_mae < (1 - VERDICT_MARGIN) * multi_mae:
        return 'single'
    return 'tie'


def _cv_folds(n):
    """Held-out index sets: leave-one-out for small high batches, 10-fold otherwise"""
    if n <= MAX_LOO_POINTS:
        return [np.array([i]) for i in range(n)]
    return np.array_split(np.random.default_rng(42).permutation(n), 10)


@st.cache_data(show_spinner="Cross-validating both models on the target batch...")
def compare_single_vs_multi(low_data, high_data):
    """Cross-validated comparison on the high batch: single-batch GP vs multi-fidelity AR1.

    Leave-one-out for up to MAX_LOO_POINTS high points, 10-fold above. In each fold the
    held-out high points are excluded from both models; the multi-fidelity model always keeps
    the complete low batch.

    Returns a dict per target with LOO predictions, metrics for both models, a verdict
    ('multi', 'single' or 'tie'), rho fitted on the full high batch, and the low-GP mean at
    the high points (to check how linear the low → high relationship is).
    """
    _, low, high, X_low, X_high = _scaled_arrays(low_data, high_data)
    error = check_batch_sizes(len(low), len(high))
    if error:
        return {'error': error}

    n = len(high)
    folds = _cv_folds(n)
    results = {'n_low': len(low), 'n_high': n, 'n_folds': len(folds)}
    for target, column in TARGETS.items():
        y_low, y_high = low[column].values, high[column].values
        low_model = make_gpr().fit(X_low, y_low)

        predictions = {name: {'mean': np.zeros(n), 'std': np.zeros(n)} for name in ('single', 'multi')}
        for test in folds:
            train = np.setdiff1d(np.arange(n), test)
            single = make_gpr().fit(X_high[train], y_high[train])
            multi = AR1GaussianProcess(low_model).fit(X_high[train], y_high[train])
            for name, model in (('single', single), ('multi', multi)):
                mean, std = model.predict(X_high[test], return_std=True)
                predictions[name]['mean'][test] = mean
                predictions[name]['std'][test] = std

        metrics = {name: _metrics(y_high, p['mean'], p['std']) for name, p in predictions.items()}
        results[target] = {
            'y_true': y_high.tolist(),
            'low_mean_at_high': low_model.predict(X_high).tolist(),
            'rho': AR1GaussianProcess(low_model).fit(X_high, y_high).rho_,
            'predictions': {name: {k: v.tolist() for k, v in p.items()} for name, p in predictions.items()},
            'metrics': metrics,
            'verdict': _verdict(metrics['single']['mae'], metrics['multi']['mae'])
        }
    return results


@st.cache_data(show_spinner="Computing learning curve...")
def learning_curve(low_data, high_data, repeats=5):
    """Test MAE of both models as a function of the number of high-batch training points.

    For each training size, random subsets of the high batch are used for training and the
    remaining high points for testing. Returns {target: {'sizes', 'single', 'multi'}} with
    mean MAE per size, or {'error': message}.
    """
    _, low, high, X_low, X_high = _scaled_arrays(low_data, high_data)
    error = check_batch_sizes(len(low), len(high))
    if error:
        return {'error': error}

    n = len(high)
    rng = np.random.default_rng(42)
    sizes = sorted({int(round(size)) for size in np.linspace(2, n - 1, MAX_LEARNING_CURVE_SIZES)})
    subsets = {size: [rng.choice(n, size, replace=False) for _ in range(repeats)] for size in sizes}

    curves = {}
    for target, column in TARGETS.items():
        y_high = high[column].values
        low_model = make_gpr().fit(X_low, low[column].values)
        curve = {'sizes': sizes, 'single': [], 'multi': []}
        for size in sizes:
            maes = {'single': [], 'multi': []}
            for train in subsets[size]:
                test = np.setdiff1d(np.arange(n), train)
                models = {
                    'single': make_gpr(n_restarts_optimizer=1).fit(X_high[train], y_high[train]),
                    'multi': AR1GaussianProcess(low_model, n_restarts_optimizer=1).fit(X_high[train], y_high[train])
                }
                for name, model in models.items():
                    maes[name].append(np.mean(np.abs(y_high[test] - model.predict(X_high[test]))))
            for name in ('single', 'multi'):
                curve[name].append(float(np.mean(maes[name])))
        curves[target] = curve
    return curves
