"""Validate multi-fidelity GPR on real data: SiO2 (low) -> MoSi2 (high).

Each MoSi2 setting ("number" 0-7) was printed as 13 consecutive strips. Strip k of every
setting forms one high-fidelity dataset of 8 points, giving 13 replicate datasets. For each
one, the app's model comparison (leave-one-out over the 8 MoSi2 settings) and learning curve
are run against the full SiO2 batch (raw_data/low.csv).

Also reported per replicate: the SiO2 GP used directly as a MoSi2 predictor (no transfer
correction), to show what the multi-fidelity correction adds.

Usage: python analysis/mf_validation.py   (writes analysis/results/)
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import logging  # noqa: E402
logging.getLogger('streamlit').setLevel(logging.ERROR)

from models import FEATURES, make_gpr  # noqa: E402
from multi_fidelity import (TARGETS, _metrics, _scaled_arrays, compare_single_vs_multi,  # noqa: E402
                            learning_curve)

MEASUREMENTS = [f'{dim}_{i}' for dim in ('height', 'width') for i in (1, 2, 3)]
COLUMNS = FEATURES + MEASUREMENTS
OUT = ROOT / 'analysis' / 'results'


def low_only_metrics(low, high):
    """SiO2 GP used directly to predict MoSi2 (rho = 1, no discrepancy)"""
    _, low_c, high_c, X_low, X_high = _scaled_arrays(low, high)
    result = {}
    for target, column in TARGETS.items():
        gp = make_gpr().fit(X_low, low_c[column].values)
        mean, std = gp.predict(X_high, return_std=True)
        result[target] = _metrics(high_c[column].values, mean, std)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    low = pd.read_csv(ROOT / 'raw_data' / 'low.csv')[COLUMNS]
    high_all = pd.read_csv(ROOT / 'raw_data' / 'high.csv')

    replicates = []
    for strip, high in high_all.groupby('strip'):
        high = high.sort_values('number')
        numbers = high['number'].tolist()
        high = high[COLUMNS].reset_index(drop=True)
        comparison = compare_single_vs_multi(low, high)
        curve = learning_curve(low, high, repeats=10)
        replicates.append({
            'strip': int(strip),
            'numbers': numbers,
            'comparison': comparison,
            'learning_curve': curve,
            'low_only': low_only_metrics(low, high)
        })
        summary = ', '.join(
            f"{t}: single {comparison[t]['metrics']['single']['mae']:.3f} "
            f"multi {comparison[t]['metrics']['multi']['mae']:.3f} rho {comparison[t]['rho']:.2f}"
            for t in TARGETS)
        print(f"strip {strip:2d}  {summary}", flush=True)

    settings = (high_all.groupby('number')[['slicer_nozzle_speed', 'slicer_extrusion_multiplier']]
                .first().reset_index().to_dict('records'))
    low_ranges = {f: [float(low[f].min()), float(low[f].max())] for f in FEATURES}
    with open(OUT / 'mf_validation.json', 'w') as f:
        json.dump({'settings': settings, 'low_ranges': low_ranges, 'n_low': len(low),
                   'replicates': replicates}, f, indent=1)

    rows = []
    for rep in replicates:
        for target in TARGETS:
            c = rep['comparison'][target]
            for model in ('single', 'multi'):
                rows.append({'strip': rep['strip'], 'target': target, 'model': model,
                             'rho': c['rho'], 'verdict': c['verdict'], **c['metrics'][model]})
            rows.append({'strip': rep['strip'], 'target': target, 'model': 'low_only',
                         **rep['low_only'][target]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'mf_validation_metrics.csv', index=False)
    print(table.groupby(['target', 'model'])[['mae', 'rmse', 'coverage_95', 'nlpd']].mean().round(3))


if __name__ == '__main__':
    main()
