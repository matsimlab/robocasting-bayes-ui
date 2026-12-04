"""Alternative multi-fidelity models, for analysis only (not used by the app).

All take an already fitted low-fidelity GP and expose fit(X_high, y_high) and
predict(X, return_std) on scaled inputs, like AR1GaussianProcess in multi_fidelity.py.

- VaryingRhoAR1:   f_high(x) = rho(x) * f_low(x) + delta(x), rho(x) linear in one feature
- AugmentedInputGP: NARGP-style nonlinear link, f_high(x) = g(x, f_low(x))
- KernelTransferGP: single-batch GP whose RBF length-scale is fixed to the low-fidelity GP's
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from models import make_gpr
from multi_fidelity import RHO_BOUNDS, RHO_PRIOR_MEAN, RHO_PRIOR_STD, _latent_std, _log_marginal_likelihood

# Prior on the slope of rho(x) per standard deviation of the feature
RHO_SLOPE_PRIOR_STD = 0.5


class VaryingRhoAR1:
    """AR1 with an input-dependent scale factor: rho(x) = beta0 + beta1 * x[rho_feature].

    MAP estimate of (beta0, beta1) with priors beta0 ~ N(1, 0.5^2) (as for the constant-rho
    model) and beta1 ~ N(0, 0.5^2). Feature 0 is the scaled nozzle speed.
    """

    def __init__(self, low_model, n_restarts_optimizer=5, rho_feature=0):
        self.low_model = low_model
        self.n_restarts_optimizer = n_restarts_optimizer
        self.rho_feature = rho_feature

    def _rho(self, X, beta):
        return beta[0] + beta[1] * X[:, self.rho_feature]

    def fit(self, X_high, y_high):
        mu_low = self.low_model.predict(X_high)
        n = len(y_high)

        def neg_log_posterior(beta):
            if not RHO_BOUNDS[0] <= beta[0] <= RHO_BOUNDS[1]:
                return 1e10
            gp = make_gpr(0).fit(X_high, y_high - self._rho(X_high, beta) * mu_low)
            prior = (0.5 * ((beta[0] - RHO_PRIOR_MEAN) / RHO_PRIOR_STD) ** 2
                     + 0.5 * (beta[1] / RHO_SLOPE_PRIOR_STD) ** 2)
            return -_log_marginal_likelihood(gp, n) + prior

        # Constant-rho grid for the starting point, then a joint search over both coefficients
        grid = np.linspace(*RHO_BOUNDS, 13)
        start = grid[int(np.argmin([neg_log_posterior([b0, 0.0]) for b0 in grid]))]
        result = minimize(neg_log_posterior, [start, 0.0], method='Nelder-Mead',
                          options={'xatol': 1e-3, 'fatol': 1e-4, 'maxiter': 100})

        self.beta_ = result.x
        self.delta_model = make_gpr(self.n_restarts_optimizer).fit(
            X_high, y_high - self._rho(X_high, self.beta_) * mu_low)
        return self

    def predict(self, X, return_std=False):
        rho = self._rho(X, self.beta_)
        mean = rho * self.low_model.predict(X)
        if not return_std:
            return mean + self.delta_model.predict(X)
        delta_mean, delta_std = self.delta_model.predict(X, return_std=True)
        std = np.sqrt(rho ** 2 * _latent_std(self.low_model, X) ** 2 + delta_std ** 2)
        return mean + delta_mean, std


class AugmentedInputGP:
    """NARGP-style nonlinear multi-fidelity (Perdikaris et al. 2017), simplified.

    One GP on the augmented input [x, mu_low(x)] with an ARD RBF kernel (one length-scale per
    input), so the link between the batches can be nonlinear and input-dependent. Simplification:
    the low-fidelity posterior mean is used as input; its uncertainty is not propagated.
    """

    def __init__(self, low_model, n_restarts_optimizer=5):
        self.low_model = low_model
        self.n_restarts_optimizer = n_restarts_optimizer

    def _augment(self, X):
        # Low-fidelity prediction on the same standardized scale as the inputs
        mu = (self.low_model.predict(X) - self.low_model._y_train_mean) / self.low_model._y_train_std
        return np.column_stack([X, mu])

    def fit(self, X_high, y_high):
        Z = self._augment(X_high)
        kernel = ConstantKernel(1.0) * RBF(length_scale=np.ones(Z.shape[1])) + WhiteKernel(noise_level=0.1)
        self.gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-10, normalize_y=True,
                                           n_restarts_optimizer=self.n_restarts_optimizer,
                                           random_state=42).fit(Z, y_high)
        return self

    def predict(self, X, return_std=False):
        return self.gp.predict(self._augment(X), return_std=return_std)


class KernelTransferGP:
    """Single-batch GP on the high batch with the RBF length-scale fixed to the low GP's.

    The low batch informs only how smooth the response is, not its values. Amplitude and noise
    are still fitted to the high batch.
    """

    def __init__(self, low_model, n_restarts_optimizer=5):
        self.low_model = low_model
        self.n_restarts_optimizer = n_restarts_optimizer

    def fit(self, X_high, y_high):
        length_scale = self.low_model.kernel_.k1.k2.length_scale
        kernel = (ConstantKernel(1.0) * RBF(length_scale=length_scale, length_scale_bounds='fixed')
                  + WhiteKernel(noise_level=0.1))
        self.gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-10, normalize_y=True,
                                           n_restarts_optimizer=self.n_restarts_optimizer,
                                           random_state=42).fit(X_high, y_high)
        return self

    def predict(self, X, return_std=False):
        return self.gp.predict(X, return_std=return_std)
