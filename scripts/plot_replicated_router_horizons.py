"""Q2/Q3 descriptive plots from the full, audited three-base cohort.

No new forward passes. Extract compact endpoint evidence from the verified
scalar-state manifest, cross-check against selected runs and exact D0 interval
export, then join the already agreed matched-learning brackets. Average FT
seeds before calculating base-level uncertainty or paired effects.

Run: python -m scripts.plot_replicated_router_horizons
"""
from collections import defaultdict
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scripts.plot_endpoint_evidence import (
    DATASETS, EXPERTS, LONG_LENGTHS, PAIRS, TARGETS,
    pair_label, read_csv, save, style,
)
from scripts.plot_replicated_tradeoff import legend
from scripts.plot_styles import pair_style
from scripts.replicated_router_summary import merge_minima
from scripts.router_mechanism_model import correlation, ranks, exact_sign_test
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

ROOT = Path('results/router_mechanism/replicated')
DEFAULT_STATES = Path('.codex/replicated-mechanism-output/selected-meta/states.csv')
DEFAULT_ROUTES = Path('.codex/replicated-mechanism-output/combined/route_states.csv')
KEY = ('dataset', 'n_experts', 'pretrain_optimizer', 'ft_optimizer', 'base_seed', 'ft_seed')
METRICS = ('displacement', 'adjacent_mean', 'adjacent_per_step', 'maxvio', 'load_tv')
SCALAR_FIELDS = dict(displacement='d0_flip_rate', maxvio='d0_maxvio', load_tv='d0_tv')
BASES = (42, 43, 44)
FT_SEEDS = (1, 2, 3)
LABELS = {
    'displacement': 'Base displacement (fraction)',
    'adjacent_mean': 'Mean adjacent disagreement (fraction)',
    'adjacent_per_step': 'Observed disagreements / 100 steps',
    'maxvio': 'MaxVio (layer mean)',
    'load_tv': 'Expert-load TV to base',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-9)


def identity(row):
    return (row['dataset'], int(row['n_experts']), row['pretrain_optimizer'],
            row['ft_optimizer'], int(row['base_seed']), int(row['ft_seed']))


def identities():
    return {(d, e, *pair, b, s) for d, e, pair, b, s in
            itertools.product(DATASETS, EXPERTS, PAIRS, BASES, FT_SEEDS)}


def grouped(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[f] for f in fields)].append(row)
    return result


def interval_values(rows, horizon):
    """Use all *between-FT-checkpoint* intervals, never base→first.

    Time-normalized rate is sum of endpoint disagreements / elapsed optimizer
    steps, i.e. the elapsed-time-weighted mean of A_i / delta_t_i. It is not
    an observed count of every transient routing switch between samples.
    """
    rows = sorted(rows, key=lambda r: int(r['checkpoint_step']))
    require(len(rows) >= 2, 'Missing between-checkpoint intervals')
    prev = 0
    values, durations = [], []
    for row in rows:
        start, end, duration = map(int, (row['prev_step'], row['checkpoint_step'], row['interval_steps']))
        require(start == prev and end > start and duration == end - start,
                'Noncontiguous or invalid checkpoint intervals')
        require(row['status'] in ('measured', 'structural_zero'), 'Unavailable D0 interval')
        value = float(row['adjacent_flip_fraction'])
        require(math.isfinite(value) and 0 <= value <= 1, 'Invalid adjacent fraction')
        if row['status'] == 'structural_zero':
            require(value == 0, 'Nonzero dense interval')
        if start > 0:
            values.append(value)
            durations.append(duration)
        prev = end
    require(prev == horizon, 'Intervals do not end at final checkpoint')
    return dict(adjacent_mean=mean(values), adjacent_per_step=sum(values)/sum(durations),
                n_adjacent_intervals=len(values), adjacent_elapsed_steps=sum(durations),
                mean_interval_steps=mean(durations))


def endpoint_rows(states, intervals, selected_runs):
    expected = {(k, h) for k in identities() for h in LONG_LENGTHS[k[0]]}
    selected = {r['run_id']: r for r in selected_runs}
    require(len(selected) == len(selected_runs) == len(expected), 'Selected-run grid incomplete')
    require({(identity(r), int(r['steps'])) for r in selected_runs} == expected, 'Unexpected selected grid')
    by_run = grouped([r for r in intervals if r['eval_set'] == 'D0'], ('run_id',))
    require({k[0] for k in by_run} == selected.keys(), 'Interval run coverage differs')
    result = {}
    for s in states:
        h = int(s['steps'])
        if int(s['checkpoint_step']) != h:
            continue
        k = identity(s)
        run = selected[s['run_id']]
        require((k,h) in expected and (k,h) not in result and identity(run)==k and
                int(run['steps'])==h and run['base_model_sha256']==s['base_model_sha256'],
                'Duplicate or mismatched final-state identity')
        require(all(same(run[f],s[f]) for f in ('lr','learning','forgetting')), 'Final-state loss/LR mismatch')
        interval = by_run[(s['run_id'],)]
        require(all(identity(r)==k and int(r['horizon_steps'])==h and
                    r['base_model_sha256']==s['base_model_sha256'] and same(r['lr'],s['lr'])
                    for r in interval), 'Interval identity mismatch')
        require(max(interval,key=lambda r:int(r['checkpoint_step']))['state_id']==s['state_id'],
                'Interval final state differs')
        row = dict(zip(KEY,k), horizon=h, run_id=s['run_id'], state_id=s['state_id'],
                   base_model_sha256=s['base_model_sha256'], lr=float(s['lr']),
                   forgetting=float(s['forgetting']), F_route=float(s['F_route']),
                   F_fixed=float(s['F_fixed']), learning=float(s['learning']))
        require(same(row['forgetting'], row['F_route']+row['F_fixed']), 'Replay decomposition mismatch')
        row.update({name:float(s[field]) for name,field in SCALAR_FIELDS.items()})
        row.update(interval_values(interval,h))
        require(all(math.isfinite(row[m]) and row[m]>=0 for m in METRICS), 'Nonfinite router metrics')
        require(row['displacement']<=1 and row['load_tv']<=1 and row['maxvio']<=k[1]-1,
                'Out-of-range routing metric')
        if k[1]==1:
            require(all(row[m]==0 for m in (*METRICS,'F_route')), 'Nonzero dense metric')
        result[k,h] = row
    require(result.keys()==expected, 'Incomplete endpoint metrics')
    return list(result.values())


def verify_hard_routes(endpoints, routes):
    """Independently check logged scalar diagnostics against raw-route reductions."""
    index = {}
    for row in routes:
        if row['eval_set']=='D0':
            require(row['state_id'] not in index,'Duplicate raw D0 route reduction')
            index[row['state_id']]=row
    maximum_error = dict.fromkeys(SCALAR_FIELDS,0.)
    for ep in endpoints:
        r = index[ep['state_id']]
        require(int(r['checkpoint_step'])==ep['horizon'] and int(r['n_experts'])==ep['n_experts'],
                'Raw-route endpoint identity differs')
        for m,field in (('displacement','displacement_fraction'),('maxvio','maxvio'),('load_tv','load_tv_base')):
            a,b=ep[m],float(r[field])
            require(same(a,b),f'Raw-route reduction mismatch: {m}')
            maximum_error[m]=max(maximum_error[m],abs(a-b))
    return maximum_error


def matched_rows(endpoints, minima, selections):
    # Reuse the existing verified minimum-F comparator, then verify the
    # scalar interpolations independently against our endpoint data.
    verified = {identity(r):r for r in merge_minima(selections,minima)}
    end = {(identity(r),r['horizon']):r for r in endpoints}
    rows = []
    for row in minima:
        if row['scope']!='all_completed' or float(row['target'])!=TARGETS[row['dataset']]:
            continue
        k = identity(row)
        left, right = end[k,int(row['left_axis'])],end[k,int(row['right_axis'])]
        w = float(row['interpolation_weight'])
        require(0<=w<=1 and left['state_id']==row['left_state_id'] and
                right['state_id']==row['right_state_id'], 'Minimum bracket state mismatch')
        out = dict(zip(KEY,k), horizon='matched_learning', target=float(row['target']),
                   left_horizon=left['horizon'], right_horizon=right['horizon'], weight_right=w,
                   left_state_id=left['state_id'],right_state_id=right['state_id'])
        for m in (*METRICS,'learning','forgetting','F_route','F_fixed'):
            out[m] = (1-w)*left[m]+w*right[m]
            if m in SCALAR_FIELDS:
                require(same(out[m],verified[k][SCALAR_FIELDS[m]]), 'Interpolated router metric differs')
            elif m in ('forgetting','F_route','F_fixed'):
                require(same(out[m],verified[k][m]), 'Interpolated replay/loss differs')
        rows.append(out)
    require(len(rows)==len(verified)==len(identities()),'Missing matched rows')
    return rows


def base_means(rows):
    fields = (*KEY[:-1], 'horizon')
    result = []
    for k, group in grouped(rows,fields).items():
        require(sorted(int(r['ft_seed']) for r in group)==list(FT_SEEDS),'Incorrect FT coverage')
        out = dict(zip(fields,k))
        out.update({m:mean(r[m] for r in group) for m in (*METRICS,'learning','forgetting','F_route','F_fixed')})
        require(out['forgetting']>0,'Nonpositive forgetting; replay share undefined')
        out['chi1'] = out['F_route']/out['forgetting']
        result.append(out)
    return result


def summaries(base_rows):
    fields = (*KEY[:4],'horizon')
    result = []
    for k,g in grouped(base_rows,fields).items():
        require(sorted(int(r['base_seed']) for r in g)==list(BASES),'Incorrect base coverage')
        out = dict(zip(fields,k))
        for m in (*METRICS,'learning','forgetting','F_route','F_fixed','chi1'):
            values = [r[m] for r in g]
            out[m+'_mean'],out[m+'_sd'] = mean(values),stdev(values)
        out['chi1_ratio_of_cell_means'] = out['F_route_mean']/out['forgetting_mean']
        result.append(out)
    return result


def paired_rows(bases):
    fields = ('dataset','n_experts','pretrain_optimizer','base_seed','horizon')
    result = []
    for k,g in grouped(bases,fields).items():
        pre = k[2]
        require(len(g)==2 and {r['ft_optimizer'] for r in g}=={'adamw','muon'},'Missing paired setting')
        match = next(r for r in g if r['ft_optimizer']==pre)
        switch = next(r for r in g if r['ft_optimizer']!=pre)
        out = dict(zip(fields,k))
        out.update({m:switch[m]-match[m] for m in (*METRICS,'learning','forgetting','chi1')})
        result.append(out)
    return result


def contrast_summaries(paired):
    fields = ('dataset','n_experts','pretrain_optimizer','horizon')
    result = []
    for k,g in grouped(paired,fields).items():
        require(sorted(r['base_seed'] for r in g)==list(BASES),'Missing base pairs')
        for m in (*METRICS,'forgetting','chi1'):
            vals = [r[m] for r in sorted(g,key=lambda r:r['base_seed'])]
            result.append(dict(zip(fields,k),metric=m,mean=mean(vals),sd=stdev(vals),
                               positive_bases=sum(v>0 for v in vals),negative_bases=sum(v<0 for v in vals),
                               p_two_sided_sign=exact_sign_test(sum(v>0 for v in vals),sum(v<0 for v in vals)),
                               **{f'base_{b}':v for b,v in zip(BASES,vals)}))
    return result


def contrast_overview(paired):
    """Descriptive correlation with the binary mismatch indicator, centered
    within matched/switch pairs. r = mean(delta) / sqrt(mean(delta^2)).
    No pooled p-value: horizons share bases and trajectories."""
    groups = defaultdict(list)
    for r in paired:
        if r['n_experts']!=1:
            scope = 'matched_learning' if r['horizon']=='matched_learning' else 'matched_step'
            groups[r['dataset'],r['pretrain_optimizer'],scope].append(r)
    result = []
    for (d,pre,scope),g in groups.items():
        for m in (*METRICS,'forgetting','chi1'):
            vals = [r[m] for r in g]
            rms=math.sqrt(mean(v*v for v in vals))
            result.append(dict(dataset=d,pretrain_optimizer=pre,scope=scope,metric=m,n_pairs=len(vals),
                               mean_delta=mean(vals),positive=sum(v>0 for v in vals),
                               negative=sum(v<0 for v in vals),zero=sum(v==0 for v in vals),
                               paired_centered_r=mean(vals)/rms if rms else ''))
    return result


def forgetting_correlations(bases, pairs):
    """Match the existing fixed-learning Spearman estimand, adding A and rate."""
    results = []
    for d in DATASETS:
        for mode, rows in (('absolute_F', bases), ('paired_delta_F', pairs)):
            group = [r for r in rows if r['dataset']==d and r['n_experts']!=1
                     and r['horizon']=='matched_learning']
            for m in METRICS:
                values = []
                for b in BASES:
                    g = [r for r in group if r['base_seed']==b]
                    require(len(g)==(12 if mode=='absolute_F' else 6),'Correlation design incomplete')
                    values.append(float(correlation(ranks([r[m] for r in g]),
                                                    ranks([r['forgetting'] for r in g]))))
                require(all(math.isfinite(v) for v in values),'Unidentified correlation')
                results.append(dict(dataset=d,metric=m,comparison=mode,mean_rho=mean(values),
                                    sd_rho=stdev(values),**{f'base_{b}':v for b,v in zip(BASES,values)}))
    return results


def horizon_plots(summary,out):
    # Q2 concerns nontrivial routing only; E=1 remains in the data and Q1/Q3.
    experts = tuple(e for e in EXPERTS if e > 1)
    for d in DATASETS:
        for metric in ('displacement','adjacent_mean','maxvio','load_tv'):
            # Put the two instability normalizations side by side in the same
            # requested figure, one row per sparsity.
            adjacent = metric=='adjacent_mean'
            fig,axes = plt.subplots(len(experts) if adjacent else 1,
                                    2 if adjacent else len(experts),
                                    figsize=(12,9.5) if adjacent else (14,4.8),
                                    squeeze=False,sharex=True,
                                    sharey='col' if adjacent else True,layout='constrained')
            panels = [(e,m,axes[i,j]) for i,e in enumerate(experts)
                      for j,m in enumerate(('adjacent_mean','adjacent_per_step'))] if adjacent else [
                          (e,metric,ax) for e,ax in zip(experts,axes.flat)]
            for e,m,ax in panels:
                factor=100 if m=='adjacent_per_step' else 1
                for pair in PAIRS:
                    series=sorted((r for r in summary if (r['dataset'],r['n_experts'],r['pretrain_optimizer'],r['ft_optimizer'])
                                   ==(d,e,*pair)),key=lambda r:r['horizon'])
                    require(tuple(r['horizon'] for r in series)==LONG_LENGTHS[d],'Plot series incomplete')
                    ax.errorbar([r['horizon'] for r in series],
                                [factor*r[m+'_mean'] for r in series],
                                yerr=[factor*r[m+'_sd'] for r in series],
                                marker='o',markersize=4,capsize=3,**pair_style(pair))
                ax.set_xscale('log')
                ax.set_xlim(LONG_LENGTHS[d][0]/1.25,LONG_LENGTHS[d][-1]*1.25)
                ax.set_xticks(LONG_LENGTHS[d],labels=[f'{h:,}' for h in LONG_LENGTHS[d]])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set(title=f'E = {e}' + (' · '+('per interval' if m=='adjacent_mean' else 'per step') if adjacent else ''),
                       xlabel='Final run length (optimizer steps)',ylabel=LABELS[m])
                style(ax)
            name = 'adjacent_instability' if adjacent else metric
            fig.suptitle(f'{DATASETS[d]} · D₀ {name.replace("_"," ")} by training horizon\n'
                         'Selected-LR runs · mean ± SD across three pretrained-base means',fontweight='semibold')
            legend(fig)
            save(fig,out,f'{name}_vs_horizon_{d}')


def replay_plots(base_rows,summary,out):
    for d in DATASETS:
        fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True,layout='constrained')
        for e,ax in zip(EXPERTS,axes.flat):
            for x,pair in enumerate(PAIRS):
                g=sorted((r for r in base_rows if (r['dataset'],r['n_experts'],r['pretrain_optimizer'],r['ft_optimizer'])
                          ==(d,e,*pair)),key=lambda r:r['base_seed'])
                require([r['base_seed'] for r in g]==list(BASES),'Replay base coverage incomplete')
                color=pair_style(pair)['color']
                for offset,marker,r in zip((-.14,0,.14),('o','s','^'),g):
                    ax.scatter(x+offset,100*r['chi1'],marker=marker,s=38,
                               facecolors=color if pair[0]==pair[1] else 'none',edgecolors=color,zorder=3)
                cell=next(r for r in summary if (r['dataset'],r['n_experts'],r['pretrain_optimizer'],r['ft_optimizer'])==(d,e,*pair))
                ax.hlines(100*cell['chi1_ratio_of_cell_means'],x-.22,x+.22,color=color,
                          ls=pair_style(pair)['ls'],lw=2,zorder=2)
            ax.axhline(0,color='.45',lw=1)
            ax.set_xticks(range(4),labels=[pair_label(p).replace(' → ','\n→ ') for p in PAIRS])
            ax.set(xlim=(-.45,3.45),title=f'E = {e}',ylabel='Routing-accounted share χ₁ (%)')
            style(ax)
        fig.suptitle(f'{DATASETS[d]} · share of forgetting accounted for by route replay\n'
                     f'Matched endpoint learning ℓ₀={TARGETS[d]} · each point is one pretrained base',fontweight='semibold')
        handles=[Line2D([],[],color='.3',marker=m,ls='none',label=f'PT seed {b}') for m,b in zip(('o','s','^'),BASES)]
        handles += [Line2D([],[],color='.3',lw=2,label='Ratio of cell means')]
        fig.legend(handles=handles,loc='outside lower center',ncols=4,frameon=False)
        save(fig,out,f'chi1_matched_learning_{d}')


def matched_contrast_plot(contrasts,out):
    """Direct view of the mismatch effect after applying the endpoint target."""
    fig,axes=plt.subplots(2,5,figsize=(17,6),sharex=True,sharey='col',layout='constrained')
    scales={'displacement':100,'adjacent_mean':100,'adjacent_per_step':100,
            'maxvio':1,'load_tv':100}
    labels={'displacement':'Displacement (pp)','adjacent_mean':'Mean adjacent (pp)',
            'adjacent_per_step':'Adjacent / 100 steps','maxvio':'MaxVio',
            'load_tv':'Load TV (pp)'}
    directions=(('adamw','muon'),('muon','adamw'))
    experts=EXPERTS[1:]
    for d,row_axes in zip(DATASETS,axes):
        for m,ax in zip(METRICS,row_axes):
            for pair in directions:
                series=sorted((r for r in contrasts if r['dataset']==d and
                               r['pretrain_optimizer']==pair[0] and r['horizon']=='matched_learning'
                               and r['metric']==m and r['n_experts'] in experts),
                              key=lambda r:r['n_experts'])
                require(tuple(r['n_experts'] for r in series)==experts,'Incomplete contrast plot')
                ax.errorbar(experts,[scales[m]*r['mean'] for r in series],
                            yerr=[scales[m]*r['sd'] for r in series],marker='o',
                            markersize=4,capsize=3,**pair_style(pair))
            ax.axhline(0,color='.45',lw=1)
            ax.set_xscale('log',base=2)
            ax.set_xlim(3.3,19.5)
            ax.set_xticks(experts,labels=experts)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set(title=labels[m],xlabel='Experts',
                   ylabel=f'{DATASETS[d]}\nSwitch − match' if m==METRICS[0] else 'Switch − match')
            style(ax)
    fig.suptitle('Mismatch effect on D₀ routing at matched endpoint learning\n'
                 'ℓ₀=1.50 SC / .25 WT · paired mean ± SD across three pretrained bases',
                 fontweight='semibold')
    fig.legend(handles=[Line2D([],[],marker='o',label=f'{pair_label(p)} minus match',
                               **pair_style(p)) for p in directions],
               loc='outside lower center',ncols=2,frameon=False)
    save(fig,out,'matched_learning_router_contrasts')


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--states',type=Path,default=DEFAULT_STATES)
    p.add_argument('--route-states',type=Path,default=DEFAULT_ROUTES)
    p.add_argument('--root',type=Path,default=ROOT)
    a=p.parse_args()
    root=a.root
    out=root/'horizon-diagnostics'
    out.mkdir(parents=True,exist_ok=True)
    provenance=json.loads((root/'local_model_provenance.json').read_text())
    state_hash=hashlib.sha256(a.states.read_bytes()).hexdigest()
    require(state_hash==provenance['hashes'][str(DEFAULT_STATES)],'State manifest does not match audited hash')
    route_provenance=json.loads((root/'token_expert_provenance.json').read_text())
    route_hash=hashlib.sha256(a.route_states.read_bytes()).hexdigest()
    require(route_hash==route_provenance['local_input_hashes'][str(DEFAULT_ROUTES)],
            'Route-state reductions do not match audited hash')
    interval_path=root/'interval-export.csv.gz'
    require(hashlib.sha256(interval_path.read_bytes()).hexdigest()==
            provenance['remote_output_sha256']['interval-export.csv.gz'],
            'Interval export does not match verified remote output')
    with gzip.open(interval_path,'rt') as f:
        intervals=list(csv.DictReader(f))
    ep=endpoint_rows(read_csv(a.states),intervals,read_csv(root/'selected_runs.csv'))
    max_route_error=verify_hard_routes(ep,read_csv(a.route_states))
    matched=matched_rows(ep,read_csv(root/'model/matched_learning_minima.csv'),read_csv(root/'matched_selections.csv'))
    eb,mb=base_means(ep),base_means(matched)
    es,ms=summaries(eb),summaries(mb)
    pairs=paired_rows(eb)+paired_rows(mb)
    for name,rows in [('run_horizon_metrics',ep),('run_matched_learning_metrics',matched),
                      ('horizon_base_means',eb),('horizon_summary',es),('matched_learning_base_means',mb),
                      ('matched_learning_summary',ms),('paired_base_differences',pairs),
                      ('paired_contrasts',contrast_summaries(pairs)),('contrast_overview',contrast_overview(pairs)),
                      ('matched_forgetting_correlations',forgetting_correlations(mb,pairs))]:
        write(out/(name+'.csv'),rows)
    (out/'provenance.json').write_text(json.dumps({
        'states_sha256':state_hash,
        'route_states_sha256':route_hash,
        'maximum_absolute_endpoint_scalar_vs_raw_route_error':max_route_error,
        'inputs_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                        (interval_path,root/'selected_runs.csv',root/'model/matched_learning_minima.csv',root/'matched_selections.csv')},
        'n_endpoints':len(ep),'n_matched_minima':len(matched),
        'adjacent_definition':'Exclude base-to-first; sum(A)/number of remaining intervals; time rate=sum(A)/sum(interval_steps)',
        'chi1_definition':'Ratio of FT-seed-averaged R and F per pretrained base; line is ratio of cell means',
    },indent=2)+'\n')
    horizon_plots(es,out)
    replay_plots(mb,ms,out)
    matched_contrast_plot(contrast_summaries(pairs),out)


if __name__=='__main__':
    main()
