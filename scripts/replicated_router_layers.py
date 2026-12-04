"""Replay the audited minimum-F brackets for D0 per-layer diagnostics.

A blended metric is a descriptive interpolation, not the routing of a
physical intermediate model. E=1 is excluded from sparse correlations.
"""
import argparse
import csv
from collections import defaultdict
import gzip
import math
import itertools
from pathlib import Path
from statistics import mean, stdev

from scripts.replicated_router_summary import BASES, FT_SEEDS, identity
from scripts.router_mechanism_model import correlation, exact_sign_test, ranks, write_csv

METRICS = ('displacement_fraction', 'maxvio', 'load_tv_base', 'load_cv',
           'load_entropy_norm', 'excess_flip_fraction', 'chance_normalized_flip_fraction')


def rows(path):
    with (gzip.open(path, 'rt', newline='') if path.suffix == '.gz' else path.open(newline='')) as stream:
        yield from csv.DictReader(stream)


def match_layers(selections, states, layers):
    selections = [r for r in selections if int(r['n_experts']) > 1]
    needed = {(r[f'{side}_source_run'], int(r[f'{side}_checkpoint_step']))
              for r in selections for side in ('left', 'right')}
    by_ref = {}
    for r in states:
        key = r['source_run'], int(r['checkpoint_step'])
        if key in needed:
            if key in by_ref:
                raise ValueError(f'duplicate checkpoint reference: {key}')
            by_ref[key] = r
    if by_ref.keys() != needed:
        raise ValueError('missing selected checkpoint references')
    ids = {r['state_id'] for r in by_ref.values()}
    by_state = defaultdict(dict)
    for r in layers:
        if r['eval_set'] != 'D0' or r['state_id'] not in ids:
            continue
        sid, layer = r['state_id'], int(r['layer'])
        if layer in by_state[sid]:
            raise ValueError(f'duplicate layer: {sid}/{layer}')
        by_state[sid][layer] = r
    out, seen = [], set()
    for r in selections:
        key = (r['estimand'], r['horizon'], *identity(r))
        if key in seen:
            raise ValueError(f'duplicate matched selection: {key}')
        seen.add(key)
        w = float(r['weight_right'])
        if not 0 <= w <= 1:
            raise ValueError('invalid matching weight')
        left, right = (by_ref[r[f'{side}_source_run'], int(r[f'{side}_checkpoint_step'])]
                       for side in ('left', 'right'))
        for state, side in ((left, 'left'), (right, 'right')):
            if (identity(state) != identity(r) or int(state['steps']) != int(r[f'{side}_horizon'])
                    or float(state['lr']) != float(r[f'{side}_lr'])):
                raise ValueError(f'selected model provenance differs: {key}')
        a, b = by_state[left['state_id']], by_state[right['state_id']]
        if not a or set(a) != set(range(len(a))) or a.keys() != b.keys() or len(a) != int(next(iter(a.values()))['n_layers']):
            raise ValueError(f'incomplete matched layer data: {key}')
        for layer in sorted(a):
            if any(int(p['n_experts']) != key[3] or int(p['n_layers']) != len(a) for p in (a[layer], b[layer])):
                raise ValueError(f'layer architecture differs: {key}')
            values = {m: (1-w)*float(a[layer][m])+w*float(b[layer][m]) for m in METRICS}
            if not all(map(math.isfinite, values.values())):
                raise ValueError(f'nonfinite matched layer values: {key}')
            out.append(dict(estimand=key[0], horizon=key[1], dataset=key[2], n_experts=key[3],
                            pretrain_optimizer=key[4], ft_optimizer=key[5], base_seed=key[6], ft_seed=key[7],
                            layer=layer, target_learning=float(r['target_learning']), forgetting=float(r['forgetting']),
                            left_state_id=left['state_id'], right_state_id=right['state_id'], weight_right=w, **values))
    return out


def grouped(values, *keys):
    out = defaultdict(list)
    for r in values:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def layer_statistics(values, metric_names=METRICS):
    scope = ('estimand','horizon','dataset','layer')
    cell_fields = ('n_experts','pretrain_optimizer','ft_optimizer')
    out, cell_means = [], []
    for k, block in sorted(grouped(values, *scope).items()):
        base_cells = defaultdict(dict)
        metrics = ('forgetting', *metric_names)
        for (*cell, base), group in grouped(block, *cell_fields, 'base_seed').items():
            if sorted(r['ft_seed'] for r in group) != list(FT_SEEDS):
                raise ValueError(f'incomplete FT seed group: {k}/{cell}/{base}')
            base_cells[base][tuple(cell)] = {m:mean(r[m] for r in group) for m in metrics}
        expected_cells = set(itertools.product((4,8,16), ('adamw','muon'), ('adamw','muon')))
        if sorted(base_cells) != list(BASES) or any(set(x) != expected_cells for x in base_cells.values()):
            raise ValueError(f'incomplete sparse condition grid: {k}')
        for cell, _ in sorted(base_cells[42].items()):
            means = {m:mean(base_cells[b][cell][m] for b in BASES) for m in metrics}
            sds = {m+'_sd':stdev(base_cells[b][cell][m] for b in BASES) for m in metrics}
            cell_means.append(dict(zip((*scope,*cell_fields),(*k,*cell)),**means,**sds))
        for paired in (False, True):
            for m in metric_names:
                rho = []
                for base in BASES:
                    cells = base_cells[base]
                    data = (list(cells.values()) if not paired else [
                        {field:v[field]-cells[e,pre,pre][field] for field in (m,'forgetting')}
                        for (e,pre,ft),v in cells.items() if pre != ft])
                    x,y = ([r[f] for r in data] for f in (m,'forgetting'))
                    rho.append(float(correlation(ranks(x),ranks(y))) if len(set(x))>1 and len(set(y))>1 else math.nan)
                good = all(map(math.isfinite, rho))
                pos,neg = sum(x>0 for x in rho),sum(x<0 for x in rho)
                out.append(dict(zip(scope,k),metric=m,comparison='switch_delta' if paired else 'absolute_F',
                                n_conditions=6 if paired else 12,mean_rho=mean(rho) if good else math.nan,
                                sd_rho=stdev(rho) if good else math.nan,positive_bases=pos if good else '',
                                p_two_sided_sign=exact_sign_test(pos,neg) if good and pos+neg else math.nan,
                                **{f'rho_base_{b}':v for b,v in zip(BASES,rho)}))
    return cell_means,out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selections', action='append', type=Path, required=True)
    p.add_argument('--states',type=Path,required=True)
    p.add_argument('--layers',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    values=match_layers((r for path in a.selections for r in rows(path)), rows(a.states), rows(a.layers))
    cells,stats=layer_statistics(values)
    a.out.mkdir(exist_ok=True,parents=True)
    for name,data in [('matched_layers',values),('matched_layer_cells',cells),('matched_layer_correlations',stats)]:
        write_csv(a.out/f'{name}.csv',data)


if __name__ == '__main__':
    main()
