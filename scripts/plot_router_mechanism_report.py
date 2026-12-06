"""Build the diagnostic figures from the report's published numerical tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


from scripts.plot_styles import PRETRAIN_COLORS as COLORS
CORPORA = (('starcoderdata', 'StarCoderData'), ('wikitext103', 'WikiText-103'))


def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def apply_style(ax):
    ax.grid(axis='x', color='#c7d2da', alpha=.7, lw=.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)


def draw_conditional(root, out):
    arms = rows(root/'replay_document_intervals.csv')
    contrasts = rows(root/'replay_document_contrasts.csv')
    fig, axs = plt.subplots(2, 2, figsize=(10.8, 8.2), layout='constrained')
    for rowaxs, (dataset, title) in zip(axs, CORPORA):
        for ax, table, coltitle in zip(rowaxs, (arms, contrasts),
                ('Benefit of restoring base hard routes', 'Extra replay benefit from switching')):
            ax.axvline(0, color='#6f7b86', lw=.9)
            apply_style(ax)
            items = [r for r in table if r['dataset'] == dataset and int(r['n_experts']) > 1]
            labels, positions = [], []
            for i, r in enumerate(items):
                x, lo, hi = (float(r[k]) for k in ('mean','percentile_2_5','percentile_97_5'))
                y = len(items)-i-1
                positions.append(y)
                pre, ft = r['pretrain_optimizer'], r.get('ft_optimizer')
                shorthand = {'adamw':'A','muon':'M'}
                labels.append(f"E{r['n_experts']}  {shorthand[pre]}"
                              + (f' → {shorthand[ft]}' if ft else ' base'))
                ax.errorbar(x, y, xerr=[[x-lo],[hi-x]], fmt='o', markersize=4.2,
                            capsize=2.5, color=COLORS[pre])
            ax.set_yticks(positions, labels, fontsize=8)
            ax.set_title(f'{title} · {coltitle}', fontsize=11, loc='left', pad=8)
            ax.set_xlabel('Nats per scored pretraining-distribution token', fontsize=9)
    fig.suptitle('At the common learning thresholds, restoring base routes helps',
                 fontsize=14, fontweight='bold')
    fig.savefig(out/'replay_conditional_intervals.png', dpi=170, facecolor='white')
    plt.close(fig)


def draw_replay_order(document_table, out):
    replay = rows(document_table)
    group = [r for r in replay if r['dataset']=='starcoderdata' and
             r['n_experts']=='8' and r['pretrain_optimizer']=='muon' and
             r['comparison']=='switch_minus_match' and int(r['steps'])>=960
             and r['steps']==r['checkpoint_step']]
    if len(group)!=9:
        raise ValueError('expected E8 StarCoderData Muon 3×3 endpoint grid')
    fig, axs = plt.subplots(1, 3, figsize=(11.2,3.45), sharey=True, layout='constrained')
    metrics = (('R','At fine-tuned weights (ΔR)','o','#ab442b'),
               ('R0','At pretrained weights (ΔR₀)','s','#296f96'),
               ('F','Natural forgetting (ΔF)','D','#39454e'))
    for ax, seed in zip(axs,(42,43,44)):
        metric_rows = sorted((r for r in group if int(r['base_seed'])==seed),
                             key=lambda r:int(r['steps']))
        ax.axhline(0, color='#6f7b86', lw=.8)
        ax.grid(axis='y', color='#c7d2da', alpha=.7, lw=.6)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        for metric,label,mark,color in metrics:
            center=np.array([float(r[f'{metric}_mean']) for r in metric_rows])
            lo=np.array([float(r[f'{metric}_lo']) for r in metric_rows])
            hi=np.array([float(r[f'{metric}_hi']) for r in metric_rows])
            ax.errorbar(np.arange(3),center,yerr=[center-lo,hi-center],marker=mark,
                        label=label,markersize=4,capsize=2,color=color,lw=1.3)
        ax.set_xticks(range(3), [f"{int(r['steps']):,}" for r in metric_rows])
        ax.set_title(f'Pretrained seed {seed}', fontsize=11)
        ax.set_xlabel('Independently decayed horizon', fontsize=9)
    axs[0].set_ylabel('Switch − match (nats/token)', fontsize=9)
    axs[-1].legend(fontsize=7, loc='lower left', frameon=True)
    fig.suptitle('E=8 StarCoderData · Muon base: replay changes sign with weight context',
                 fontsize=13,fontweight='bold')
    fig.savefig(out/'replay_order_e8_starcoderdata.png',dpi=170,facecolor='white')
    plt.close(fig)


def draw_document_weighting(fits, out):
    subset = [r for r in rows(fits)
              if r['base_seed'] == '42' and r['horizon_scope'] == 'original'
              and r['metric'] == 'displacement' and r['outcome'] == 'F']
    if len(subset) != 48:
        raise ValueError('expected two weightings for 24 seed-42 sparse cells')
    weighting = (('token', 'Equal weight per scored token'),
                 ('equal_document', 'Equal weight per document'))
    shorthand = {'adamw': 'A', 'muon': 'M'}
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.6), sharex='col', layout='constrained')
    for line, (dataset, name) in zip(axes, CORPORA):
        for ax, (weight, title) in zip(line, weighting):
            cells = sorted((r for r in subset if r['dataset'] == dataset and r['weighting'] == weight),
                           key=lambda r:(int(r['n_experts']), r['pretrain_optimizer'], r['ft_optimizer']))
            for j, r in enumerate(cells):
                center, lo, hi = (.1*float(r[k]) for k in ('slope_per_unit', 'lo', 'hi'))
                ax.errorbar(center, j, xerr=[[center-lo], [hi-center]], color=COLORS[r['pretrain_optimizer']],
                            fmt='o', markersize=4, capsize=2)
            labels = [f"E{r['n_experts']}  {shorthand[r['pretrain_optimizer']]} → {shorthand[r['ft_optimizer']]}" for r in cells]
            ax.set_yticks(range(len(cells)), labels, fontsize=8)
            ax.invert_yaxis()
            ax.axvline(0, color='#6f7b86', lw=.8)
            apply_style(ax)
            ax.set_title(f'{name} · {title}', fontsize=10, loc='left')
    for ax in axes[-1]:
        ax.set_xlabel('Forgetting slope per +10 pp D₀ displacement (nats/token)', fontsize=8)
    fig.suptitle('The apparent document association depends on how documents are weighted',
                 fontsize=13, fontweight='bold')
    fig.savefig(out/'document_weighting_sensitivity.png', dpi=170, facecolor='white')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cross-sparsity',type=Path,default=Path('results/cross_sparsity'))
    p.add_argument('--documents',type=Path,default=Path('results/router_mechanism/current/documents'))
    p.add_argument('--out',type=Path,default=Path('results/router_mechanism/current/figures'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    draw_conditional(args.cross_sparsity,args.out)
    draw_replay_order(args.documents/'document_replay_trajectory.csv',args.out)
    draw_document_weighting(args.documents/'document_fixed_effects.csv',args.out)


if __name__=='__main__':
    main()
