"""Plot terminal route diagnostics from the complete-cohort summary CSV."""
import argparse
from pathlib import Path

from scripts.plot_endpoint_evidence import DATASETS, PAIRS, LONG_LENGTHS, read_csv, style, save, pair_label
from scripts.plot_styles import pair_style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

METRICS = {
    'base_multilayer_fraction': 'Tokens changed in ≥2 layers',
    'adjacent_any_layer_fraction': 'Tokens flipped in any terminal layer',
    'return_to_base_any_layer_fraction': 'Tokens returning in any terminal layer',
    'expert_macro_retention': 'Expert macro retention',
    'ft_expert_load_cv': 'Cumulative FT load CV',
}


def plot(rows, out):
    for d in DATASETS:
        fig, axes = plt.subplots(3, 5, figsize=(18, 10), sharex='col', layout='constrained')
        for e, row_axes in zip((4, 8, 16), axes):
            for (metric, label), ax in zip(METRICS.items(), row_axes):
                for pair in PAIRS:
                    rs = sorted((r for r in rows if (r['dataset'], int(r['n_experts']), r['eval_set'],
                                 r['pretrain_optimizer'], r['ft_optimizer']) == (d, e, 'D0', *pair)),
                                key=lambda r: int(r['steps']))
                    if tuple(int(r['steps']) for r in rs) != LONG_LENGTHS[d]:
                        raise ValueError(f'Incomplete terminal diagnostics: {d}, E={e}, {pair}')
                    ax.errorbar([int(r['steps']) for r in rs], [float(r[metric+'_mean']) for r in rs],
                                yerr=[float(r[metric+'_sd']) for r in rs], marker='o', ms=3, capsize=2,
                                **pair_style(pair))
                ax.set_xscale('log')
                ax.set_xticks(LONG_LENGTHS[d], labels=[str(h) for h in LONG_LENGTHS[d]], rotation=20)
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set_title(f'E={e} · {label}', fontsize=10)
                ax.set_xlabel('FT steps')
                style(ax)
        fig.legend(handles=[Line2D([], [], marker='o', label=pair_label(pair), **pair_style(pair))
                            for pair in PAIRS], loc='outside lower center', ncols=4, frameon=False)
        fig.suptitle(f'{DATASETS[d]} · exact token/expert terminal diagnostics\n'
                     'D₀; mean ± SD across 3 base-seed means; terminal intervals vary with run horizon',
                     fontweight='semibold')
        save(fig, out, f'token_expert_horizons_{d}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/router_mechanism/replicated/token-expert'))
    args = parser.parse_args()
    plot(read_csv(args.root / 'terminal_token_expert_summary.csv'), args.root)


if __name__ == '__main__':
    main()
