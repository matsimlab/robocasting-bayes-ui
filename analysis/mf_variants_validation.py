"""Compare the app's models with three alternative multi-fidelity models (analysis/mf_variants.py).

Same protocol as mf_validation.py: 13 replicate target datasets (strip k of each of the 8
MoSi2-protocol settings), leave-one-out over the 8 settings, and a learning curve with
10 random training subsets per size. All models use identical folds and subsets, so the
'single' and 'ar1' results reproduce mf_validation.py.

Usage: python analysis/mf_variants_validation.py   (writes analysis/results/mf_variants.*)
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'analysis'))

from models import FEATURES, make_gpr  # noqa: E402
from multi_fidelity import TARGETS, AR1GaussianProcess, _cv_folds, _metrics, _scaled_arrays  # noqa: E402
from mf_variants import AugmentedInputGP, KernelTransferGP, VaryingRhoAR1  # noqa: E402

MEASUREMENTS = [f'{dim}_{i}' for dim in ('height', 'width') for i in (1, 2, 3)]
COLUMNS = FEATURES + MEASUREMENTS
OUT = ROOT / 'analysis' / 'results'
REPEATS = 10
LC_RESTARTS = 1

MODELS = {
    'single': lambda low, restarts: make_gpr(restarts),
    'ar1': lambda low, restarts: AR1GaussianProcess(low, restarts),
    'rho_x': lambda low, restarts: VaryingRhoAR1(low, restarts),
    'nargp': lambda low, restarts: AugmentedInputGP(low, restarts),
    'kernel_transfer': lambda low, restarts: KernelTransferGP(low, restarts),
}


def run_replicate(args):
    warnings.filterwarnings('ignore')
    strip, low, high = args
    _, low_c, high_c, X_low, X_high = _scaled_arrays(low, high)
    n = len(high_c)
    folds = _cv_folds(n)

    # Learning-curve subsets drawn exactly as in multi_fidelity.learning_curve
    rng = np.random.default_rng(42)
    sizes = sorted({int(round(size)) for size in np.linspace(2, n - 1, 10)})
    subsets = {size: [rng.choice(n, size, replace=False) for _ in range(REPEATS)] for size in sizes}

    result = {'strip': strip}
    for target, column in TARGETS.items():
        y_high = high_c[column].values
        low_model = make_gpr().fit(X_low, low_c[column].values)

        predictions = {name: {'mean': np.zeros(n), 'std': np.zeros(n)} for name in MODELS}
        for test in folds:
            train = np.setdiff1d(np.arange(n), test)
            for name, make in MODELS.items():
                model = make(low_model, 5).fit(X_high[train], y_high[train])
                mean, std = model.predict(X_high[test], return_std=True)
                predictions[name]['mean'][test] = mean
                predictions[name]['std'][test] = std

        curve = {'sizes': sizes, **{name: [] for name in MODELS}}
        for size in sizes:
            maes = {name: [] for name in MODELS}
            for train in subsets[size]:
                test = np.setdiff1d(np.arange(n), train)
                for name, make in MODELS.items():
                    model = make(low_model, LC_RESTARTS).fit(X_high[train], y_high[train])
                    maes[name].append(np.mean(np.abs(y_high[test] - model.predict(X_high[test]))))
            for name in MODELS:
                curve[name].append(float(np.mean(maes[name])))

        rho_x = VaryingRhoAR1(low_model).fit(X_high, y_high)
        result[target] = {
            'y_true': y_high.tolist(),
            'predictions': {name: {k: v.tolist() for k, v in p.items()} for name, p in predictions.items()},
            'metrics': {name: _metrics(y_high, p['mean'], p['std']) for name, p in predictions.items()},
            'learning_curve': curve,
            'rho_x_beta': rho_x.beta_.tolist(),
        }
    return result


def main():
    OUT.mkdir(exist_ok=True)
    low = pd.read_csv(ROOT / 'raw_data' / 'low.csv')[COLUMNS]
    high_all = pd.read_csv(ROOT / 'raw_data' / 'high.csv')
    jobs = [(int(strip), low, high.sort_values('number')[COLUMNS].reset_index(drop=True))
            for strip, high in high_all.groupby('strip')]

    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count())) as pool:
        replicates = list(pool.map(run_replicate, jobs))

    with open(OUT / 'mf_variants.json', 'w') as f:
        json.dump({'models': list(MODELS), 'replicates': replicates}, f, indent=1)

    rows = [{'strip': rep['strip'], 'target': target, 'model': name, **metrics}
            for rep in replicates for target in TARGETS
            for name, metrics in rep[target]['metrics'].items()]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'mf_variants_metrics.csv', index=False)
    print(table.groupby(['target', 'model'])[['mae', 'rmse', 'coverage_95', 'ci_half_width', 'nlpd']]
          .mean().round(3))


if __name__ == '__main__':
    main()
