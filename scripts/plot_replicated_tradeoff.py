"""Render the full three-base endpoint and within-run learning–forgetting figures.

Uses the audited summary CSVs without changing the underlying estimands or SDs.
"""
from pathlib import Path
import argparse
import math

from scripts.plot_endpoint_evidence import (
    DATASETS, EXPERTS, LONG_LENGTHS, PAIRS, TARGETS,
    endpoint_series, pair_label, read_csv, save, style,
)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from scripts.plot_styles import pair_style


def legend(fig):
    fig.legend(handles=[Line2D([], [], marker="o", label=pair_label(pair),
                               **pair_style(pair)) for pair in PAIRS],
               loc="outside lower center", ncols=4, frameon=False)


def endpoint_figures(summary, matched, out):
    for d in DATASETS:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True,
                                 layout="constrained")
        for e, ax in zip(EXPERTS, axes.flat):
            for j, pair in enumerate(PAIRS):
                rows = sorted((r for r in summary if (r['dataset'], int(r['n_experts']),
                               r['pretrain_optimizer'], r['ft_optimizer']) == (d, e, *pair)),
                              key=lambda r: int(r['steps']))
                if tuple(int(r['steps']) for r in rows) != LONG_LENGTHS[d]:
                    raise ValueError(f"Incomplete endpoint series: {d}, E={e}, {pair}")
                appearance = pair_style(pair)
                endpoint_series(ax, rows, appearance['color'], appearance['ls'], j)
            ax.axvline(TARGETS[d], color='.3', ls=':', lw=1)
            ax.set(title=f'E = {e}', xlabel='Learning (nats/token)', ylabel='Forgetting (nats/token)')
            ax.margins(.15)
            style(ax)
        fig.suptitle(f'{DATASETS[d]}: learning–forgetting trade-off\n'
                     'Five independently decayed horizons · mean ± SD across 3 base-seed means',
                     fontweight='semibold')
        legend(fig)
        save(fig, out, f'endpoint_tradeoff_{d}', labels=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for d, ax in zip(DATASETS, axes):
        for pair in PAIRS:
            rows = sorted((r for r in matched if (r['dataset'], r['pretrain_optimizer'],
                           r['ft_optimizer']) == (d, *pair)), key=lambda r: int(r['n_experts']))
            if tuple(int(r['n_experts']) for r in rows) != EXPERTS:
                raise ValueError(f'Incomplete matched-learning series: {d}, {pair}')
            ax.errorbar([int(r['n_experts']) for r in rows],
                        [float(r['mean_forgetting']) for r in rows],
                        yerr=[float(r['sd_forgetting']) for r in rows],
                        marker='o', capsize=3, **pair_style(pair))
        ax.set_xscale('log', base=2)
        ax.set_xticks(EXPERTS, labels=EXPERTS)
        ax.set(xlabel='Number of experts', ylabel='Minimum forgetting (nats/token)',
               title=f'{DATASETS[d]} · ℓ₀={TARGETS[d]}')
        style(ax)
    legend(fig)
    fig.suptitle('Matched-learning forgetting across sparsities\n'
                 'Mean ± SD across three pretraining-seed means', fontweight='semibold')
    save(fig, out, 'matched_forgetting_by_sparsity')


def within_run_figures(summary, out):
    for d in DATASETS:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True,
                                 layout='constrained')
        for e, ax in zip(EXPERTS, axes.flat):
            for pair in PAIRS:
                rows = sorted((r for r in summary if (r['dataset'], int(r['n_experts']),
                               r['pretrain_optimizer']) == (d, e, pair[0])),
                              key=lambda r: int(r['horizon']))
                if tuple(int(r['horizon']) for r in rows) != LONG_LENGTHS[d]:
                    raise ValueError(f'Incomplete within-run series: {d}, E={e}, {pair}')
                # Omit unsupported horizons; the only one here is WikiText E1 at 60 steps.
                field = 'matched_forgetting' if pair[0] == pair[1] else 'mismatched_forgetting'
                supported = [r for r in rows if r['status'] == 'supported']
                ax.errorbar([int(r['horizon']) for r in supported],
                            [float(r[field + '_mean']) for r in supported],
                            yerr=[float(r[field + '_sd']) for r in supported],
                            marker='o', capsize=3, **pair_style(pair))
            ax.set_xscale('log')
            ax.set_xticks(LONG_LENGTHS[d], labels=[f'{h:,}' for h in LONG_LENGTHS[d]], rotation=20)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set(xlabel='Run horizon (optimizer steps)', ylabel='Within-run minimum F (nats/token)', title=f'E={e}')
            if (d, e) == ('wikitext103', 1):
                ax.text(60, .04, 'unsupported', rotation=90, ha='center', color='.4')
            style(ax)
        fig.suptitle(f'{DATASETS[d]} · within-run F(ℓ₀ = {1 if d == "starcoderdata" else .12:g})\n'
                     'Mean ± SD of three base means; intermediate states need not be LR-decayed')
        legend(fig)
        save(fig, out, 'within_run_F_' + d)


def matched_step_figures(summary, out):
    """Plot only the final checkpoint of each independently decayed run."""
    for d in DATASETS:
        # Validate the complete grid before making either metric figure.
        series = {}
        for e in EXPERTS:
            for pair in PAIRS:
                rows = sorted((r for r in summary if (r['dataset'], int(r['n_experts']),
                               r['pretrain_optimizer'], r['ft_optimizer']) == (d, e, *pair)),
                              key=lambda r: int(r['steps']))
                if tuple(int(r['steps']) for r in rows) != LONG_LENGTHS[d]:
                    raise ValueError(f"Incomplete or duplicate endpoint series: {d}, E={e}, {pair}")
                for r in rows:
                    if (int(r['n_base_seeds']) != 3 or int(r['n_ft_seeds']) != 3 or
                            r['sd_unit'] != 'pretraining-seed means'):
                        raise ValueError(f"Unexpected replication or SD unit: {d}, E={e}, {pair}")
                    for metric in ('learning', 'forgetting'):
                        mean, sd = (float(r[f'{stat}_{metric}']) for stat in ('mean', 'sd'))
                        if not (math.isfinite(mean) and math.isfinite(sd) and sd >= 0):
                            raise ValueError(f"Invalid endpoint statistics: {d}, E={e}, {pair}")
                series[e, pair] = rows
        for metric in ('learning', 'forgetting'):
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True,
                                     layout='constrained')
            for e, ax in zip(EXPERTS, axes.flat):
                for pair in PAIRS:
                    rows = series[e, pair]
                    ax.errorbar([int(r['steps']) for r in rows],
                                [float(r[f'mean_{metric}']) for r in rows],
                                yerr=[float(r[f'sd_{metric}']) for r in rows],
                                marker='o', capsize=3, **pair_style(pair))
                ax.set_xscale('log')
                ax.set_xlim(LONG_LENGTHS[d][0] / 1.25, LONG_LENGTHS[d][-1] * 1.25)
                ax.set_xticks(LONG_LENGTHS[d], labels=[f'{h:,}' for h in LONG_LENGTHS[d]])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set(title=f'E = {e}', xlabel='Final run length (optimizer steps)',
                       ylabel=f'Final {metric} (nats/token)')
                style(ax)
            fig.suptitle(f'{DATASETS[d]}: final {metric} versus run length\n'
                         'Independently decayed endpoints · mean ± SD across 3 base-seed means',
                         fontweight='semibold')
            legend(fig)
            save(fig, out, f'endpoint_{metric}_vs_steps_{d}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint-dir', type=Path, default=Path('results/replicated_endpoint_evidence/derived'))
    p.add_argument('--within-dir', type=Path, default=Path('results/router_mechanism/replicated/within-run'))
    a = p.parse_args()
    summary = read_csv(a.endpoint_dir / 'endpoint_summary.csv')
    endpoint_figures(summary,
                     read_csv(a.endpoint_dir / 'matched_cells.csv'), a.endpoint_dir)
    matched_step_figures(summary, a.endpoint_dir)
    within_run_figures(read_csv(a.within_dir / 'within_run_summary.csv'), a.within_dir)


if __name__ == '__main__':
    main()
