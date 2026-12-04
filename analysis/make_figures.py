"""Figures for the multi-fidelity validation report, from analysis/results/mf_validation.json.

Usage: python analysis/make_figures.py   (run analysis/mf_validation.py first)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent / 'results'
COLORS = {'single': '#7f7f7f', 'multi': '#1f77b4'}
LABELS = {'single': 'Single batch', 'multi': 'Multi-fidelity'}


def learning_curve_figure(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, target in zip(axes, ('width', 'height')):
        curves = [rep['learning_curve'][target] for rep in results['replicates']]
        sizes = curves[0]['sizes']
        for model in ('single', 'multi'):
            maes = np.array([c[model] for c in curves])
            mean = maes.mean(axis=0)
            ax.fill_between(sizes, maes.min(axis=0), maes.max(axis=0), color=COLORS[model], alpha=0.15)
            ax.plot(sizes, mean, 'o-', color=COLORS[model], label=LABELS[model])
        ax.set_title(target.capitalize())
        ax.set_xlabel('Target experiments used for training')
        ax.set_ylabel('Test MAE (mm)')
        ax.set_xticks(sizes)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle('Learning curve: mean over 13 replicates, band = min-max')
    fig.tight_layout()
    fig.savefig(OUT / 'learning_curve.png', dpi=150)


def fidelity_figure(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    multipliers = [s['slicer_extrusion_multiplier'] for s in results['settings']]
    max_low = results['low_ranges']['slicer_extrusion_multiplier'][1]
    for ax, target in zip(axes, ('width', 'height')):
        comparisons = [rep['comparison'][target] for rep in results['replicates']]
        low = np.mean([c['low_mean_at_high'] for c in comparisons], axis=0)
        measured = np.mean([c['y_true'] for c in comparisons], axis=0)
        inside = np.array(multipliers) <= max_low
        ax.scatter(low[inside], measured[inside], color='#1f77b4', label='Multiplier within 2025 range')
        ax.scatter(low[~inside], measured[~inside], color='#d62728', marker='s',
                   label=f'Multiplier > {max_low} (extrapolated)')
        for number, x, y in zip(range(len(low)), low, measured):
            ax.annotate(str(number), (x, y), textcoords='offset points', xytext=(5, 3), fontsize=9)
        lims = [min(low.min(), measured.min()) * 0.9, max(low.max(), measured.max()) * 1.05]
        ax.plot(lims, lims, '--', color='grey', lw=1, label='Equal')
        ax.set_title(target.capitalize())
        ax.set_xlabel('2025 batch GPR prediction (mm)')
        ax.set_ylabel('2026 batch measured (mm)')
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle('Old-batch prediction vs new-batch measurement per setting (mean over strips)')
    fig.tight_layout()
    fig.savefig(OUT / 'fidelity.png', dpi=150)


def replicate_figure(results):
    """Leave-one-out MAE of both models for each of the 13 replicates"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, target in zip(axes, ('width', 'height')):
        single = np.array([rep['comparison'][target]['metrics']['single']['mae'] for rep in results['replicates']])
        multi = np.array([rep['comparison'][target]['metrics']['multi']['mae'] for rep in results['replicates']])
        strips = [rep['strip'] for rep in results['replicates']]
        ax.scatter(single, multi, color=np.where(multi < single, '#1f77b4', '#d62728'))
        for strip, x, y in zip(strips, single, multi):
            ax.annotate(str(strip), (x, y), textcoords='offset points', xytext=(4, 3), fontsize=8)
        lims = [0, max(single.max(), multi.max()) * 1.1]
        ax.plot(lims, lims, '--', color='grey', lw=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal')
        wins = int((multi < single).sum())
        ax.set_title(f'{target.capitalize()}: multi-fidelity lower in {wins} of {len(strips)}')
        ax.set_xlabel('Single batch LOO MAE (mm)')
        ax.set_ylabel('Multi-fidelity LOO MAE (mm)')
        ax.grid(alpha=0.3)
    fig.suptitle('Per replicate (label = strip number); below the diagonal = multi-fidelity better')
    fig.tight_layout()
    fig.savefig(OUT / 'replicates.png', dpi=150)


def strip_drift_figure():
    """Width and height along the 13 consecutive strips of each 2026 setting"""
    import pandas as pd
    high = pd.read_csv(OUT.parent.parent / 'raw_data' / 'high.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, dim in zip(axes, ('width', 'height')):
        high[dim] = high[[f'{dim}_{i}' for i in (1, 2, 3)]].mean(axis=1)
        for number, group in high.groupby('number'):
            setting = group.iloc[0]
            ax.plot(group['strip'], group[dim], 'o-', ms=3,
                    label=f"{number}: {setting['slicer_nozzle_speed']} mm/s, "
                          f"x{setting['slicer_extrusion_multiplier']}")
        ax.set_title(dim.capitalize())
        ax.set_xlabel('Strip (print order)')
        ax.set_ylabel(f'Mean {dim} (mm)')
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc='center left', bbox_to_anchor=(1, 0.5))
    fig.suptitle('2026 batch: drift along the strip sequence')
    fig.tight_layout()
    fig.savefig(OUT / 'strip_drift.png', dpi=150)


VARIANT_STYLES = {
    'single': ('Single batch', '#7f7f7f', 'o-'),
    'ar1': ('AR1, constant ρ (app)', '#1f77b4', 'o-'),
    'rho_x': ('AR1, ρ(speed)', '#2ca02c', 's--'),
    'nargp': ('NARGP-style', '#d62728', '^--'),
    'kernel_transfer': ('Kernel transfer', '#9467bd', 'D--'),
}


def variants_figure(variants):
    """Learning curves of the app's models and the three alternatives (mean over replicates)"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, target in zip(axes, ('width', 'height')):
        sizes = variants['replicates'][0][target]['learning_curve']['sizes']
        for name, (label, color, style) in VARIANT_STYLES.items():
            mean = np.mean([rep[target]['learning_curve'][name] for rep in variants['replicates']], axis=0)
            ax.plot(sizes, mean, style, color=color, label=label, ms=5)
        ax.set_title(target.capitalize())
        ax.set_xlabel('Target experiments used for training')
        ax.set_ylabel('Test MAE (mm)')
        ax.set_xticks(sizes)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle('Learning curves of alternative multi-fidelity models (mean over 13 replicates)')
    fig.tight_layout()
    fig.savefig(OUT / 'variants_learning_curve.png', dpi=150)


def main():
    with open(OUT / 'mf_validation.json') as f:
        results = json.load(f)
    learning_curve_figure(results)
    fidelity_figure(results)
    replicate_figure(results)
    strip_drift_figure()
    if (OUT / 'mf_variants.json').exists():
        with open(OUT / 'mf_variants.json') as f:
            variants_figure(json.load(f))
    print(f"Wrote figures to {OUT}")


if __name__ == '__main__':
    main()
