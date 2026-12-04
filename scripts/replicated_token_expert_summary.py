"""Full-cohort per-token/expert summaries from the audited saved route reductions."""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from scripts.replicated_router_layers import rows, grouped, layer_statistics
from scripts.replicated_router_summary import identity, BASES, FT_SEEDS
from scripts.router_mechanism_original_horizons import join_metrics, METRICS, OUTCOMES, SPLITS
from scripts.router_mechanism_model import write_csv

DIAGNOSTICS=('base_coflip_fraction','expert_update_base_weighted','expert_update_exposure_gap',
             'ft_expert_load_cv','ft_vs_base_load_tv','expert_macro_retention','base_multilayer_fraction')
FIELDS=('dataset','n_experts','steps','eval_set','pretrain_optimizer','ft_optimizer')


def terminal_summary(joined):
    out=[]
    for k, rs in sorted(grouped(joined,*FIELDS).items()):
        if sorted((int(r['base_seed']),int(r['ft_seed'])) for r in rs) != [(b,s) for b in BASES for s in FT_SEEDS]:
            raise ValueError(f'incomplete endpoint seed coverage: {k}')
        if len({r['interval_steps'] for r in rs}) != 1:
            raise ValueError(f'mixed terminal intervals: {k}')
        row=dict(zip(FIELDS,k),n_hard_route_seeds=sum(r['hard_routes'] for r in rs),interval_steps=rs[0]['interval_steps'])
        for m in (*METRICS,*OUTCOMES):
            all_base=[[r.get(m,math.nan) for r in rs if int(r['base_seed'])==b] for b in BASES]
            valid=[mean(v) for v in all_base if all(map(math.isfinite,v))]
            row[m+'_n_bases']=len(valid)
            row[m+'_mean']=mean(valid) if len(valid)==3 else math.nan
            row[m+'_sd']=stdev(valid) if len(valid)==3 else math.nan
        out.append(row)
    return out


def matched_diagnostics(selections, states, diagnostics):
    selections=[r for r in selections if int(r['n_experts'])>1]
    refs={}
    for r in states:
        k=r['source_run'],r['checkpoint_step']
        if k in refs:raise ValueError('duplicate checkpoint reference')
        refs[k]=r
    diag={}
    for r in diagnostics:
        if r['eval_set']!='D0':continue
        k=r['state_id']
        if k in diag:raise ValueError('duplicate D0 diagnostic state')
        diag[k]=r
    out=[]
    for r in selections:
        w=float(r['weight_right']);a=[]
        if not 0<=w<=1:raise ValueError('invalid interpolation weight')
        for side in ('left','right'):
            s=refs[r[f'{side}_source_run'],r[f'{side}_checkpoint_step']]
            if identity(s)!=identity(r) or int(s['steps'])!=int(r[f'{side}_horizon']) or float(s['lr'])!=float(r[f'{side}_lr']):
                raise ValueError('diagnostic bracket provenance differs')
            a.append(diag[s['state_id']])
        v={m:(1-w)*float(a[0][m])+w*float(a[1][m]) for m in DIAGNOSTICS}
        if not all(map(math.isfinite,v.values())):raise ValueError('missing primary D0 diagnostic')
        out.append(dict(zip(('dataset','n_experts','pretrain_optimizer','ft_optimizer','base_seed','ft_seed'),identity(r)),
                        estimand=r['estimand'],horizon=r['horizon'],layer=0,forgetting=float(r['forgetting']),**v))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--states',type=Path,required=True);p.add_argument('--routes',type=Path,required=True)
    p.add_argument('--selections',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();states=list(rows(a.states));end=[r for r in states if r['steps']==r['checkpoint_step']]
    if len(end)!=1440 or len({r['state_id'] for r in end})!=1440:raise ValueError('expected 1440 distinct endpoints')
    joined=join_metrics(a.routes,end);summary=terminal_summary(joined)
    if len(summary)!=320:raise ValueError('expected 320 terminal rows (both evaluation sets)')
    matched=matched_diagnostics(rows(a.selections),states,rows(a.routes/'router_state_diagnostics.csv'))
    if len(matched)!=216:raise ValueError('expected 216 sparse seed-level endpoint minima')
    cells,cor=layer_statistics(matched,DIAGNOSTICS)
    a.out.mkdir(parents=True,exist_ok=True)
    keep=(*FIELDS,'base_seed','ft_seed','state_id','prev_state_id','source_run','hard_routes','n_tokens_eval','interval_steps',*METRICS,*OUTCOMES)
    for name,data in [('terminal_token_expert_runs',[{k:r.get(k,'') for k in keep} for r in joined]),
                      ('terminal_token_expert_summary',summary),('matched_token_expert_runs',matched),
                      ('matched_token_expert_cells',cells),('matched_token_expert_correlations',cor)]:
        write_csv(a.out/(name+'.csv'),data)


if __name__=='__main__':main()
