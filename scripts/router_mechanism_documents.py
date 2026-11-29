"""Conditional document inference for audited router mechanism states.

Inference is over documents, conditional on the models that were evaluated.
The same document resample/multiplier is applied to all paired states. No
checkpoint, token, layer, or nested fine-tuning seed is an independent model.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.router_mechanism_model import verify_pair, write_csv

DESIGN = ('dataset', 'n_experts', 'pretrain_optimizer', 'base_seed',
          'base_model_sha256', 'ft_optimizer')
OUTCOMES = ('F', 'R', 'W', 'R0')
ORIGINAL = {'starcoderdata': 960, 'wikitext103': 720}


def average_ranks(x):
    _, inverse, freq = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(freq) - (freq + 1) / 2)[inverse]


def standardized_ranks(x):
    r = average_ranks(x)
    r = r - r.mean()
    norm = np.linalg.norm(r)
    return r / norm if norm else np.full_like(r, np.nan)


def strata_for_documents(counts, baseline):
    # Quartile rank bins, retaining ties together (including repeated lengths).
    return (np.minimum((4 * average_ranks(counts) / len(counts)).astype(int), 3) * 4
            + np.minimum((4 * average_ranks(baseline) / len(counts)).astype(int), 3))


def holm(p):
    p = np.asarray(p, float)
    result = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    result[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return result


def permutation_tests(x, outcomes, strata, reps=10000, seed=1922):
    """Mean state Spearman with synchronized permutation of x profiles."""
    x, y = np.asarray(x), np.asarray(outcomes)
    if x.ndim != 2 or x.shape != y.shape[1:] or len(strata) != x.shape[-1]:
        raise ValueError("Misaligned permutation inputs")
    xr = np.stack([standardized_ranks(a) for a in x])
    yr = np.stack([np.stack([standardized_ranks(a) for a in states]) for states in y])
    valid = np.isfinite(xr).all(axis=1) & np.isfinite(yr).all(axis=2)
    denom = valid.sum(axis=1)
    xr = np.nan_to_num(xr)
    yr = np.where(valid[:, :, None], np.nan_to_num(yr), 0.)
    safe_denom = np.maximum(denom, 1)
    observed = np.einsum('si,osi->o', xr, yr) / safe_denom
    # A stratified null can have nonzero mean. Center at its exact expectation.
    cells = [np.flatnonzero(strata == j) for j in np.unique(strata)]
    null_mean = sum(xr[:, cell].mean(axis=1) @ yr[:, :, cell].sum(axis=2).T
                    for cell in cells) / safe_denom
    rng = np.random.default_rng(seed)
    exceed = np.zeros(len(y), dtype=int)
    for start in range(0, reps, 128):
        batch = min(128, reps - start)
        perm = np.zeros((batch, len(y)))
        for cell in cells:
            idx = cell[np.argsort(rng.random((batch, len(cell))), axis=1)]
            perm += np.einsum('sbi,osi->bo', xr[:, idx], yr[:, :, cell], optimize=True)
        exceed += (np.abs(perm / safe_denom - null_mean)
                   >= np.abs(observed - null_mean) - 1e-14).sum(axis=0)
    p = (1 + exceed) / (1 + reps)
    return np.where(denom, observed, np.nan), np.where(denom, p, np.nan)


def permutation_test(x, y, strata, reps=10000, seed=1922):
    rho, p = permutation_tests(x, np.asarray(y)[None], strata, reps, seed)
    return float(rho[0]), float(p[0])


def partial_slopes(x, y, counts, baseline):
    """WLS of each outcome in y (outcome x document) on identical adjusted x."""
    weights = np.sqrt(counts / np.mean(counts))
    covariates = np.column_stack([np.ones(len(x)), baseline, np.log(counts)])
    z = covariates * weights[:, None]
    wx = weights * x
    xres = wx - z @ np.linalg.lstsq(z, wx, rcond=None)[0]
    denom = xres @ xres
    if denom < 1e-20:
        return np.full(len(y), np.nan)
    return (y * weights) @ xres / denom


def within(x, weights):
    """Exact rectangular two-way demeaning for constant document weights."""
    x = np.asarray(x, float)
    row = np.average(x, axis=-1, weights=weights)
    return x - row[..., None] - x.mean(axis=-2, keepdims=True) + row.mean(axis=-1)[..., None, None]


def fixed_effects(x, y, weights, multipliers):
    """Two-way FE, document-cluster score multiplier CIs and two-sided p values.

    x is state x document, y is outcome x state x document. A single shared
    Rademacher draw multiplies each document's whole residual score profile.
    """
    x = within(x, weights)
    y = within(y, weights)
    q = np.sum(x*x, axis=0) * weights
    n = np.sum(y*x, axis=1) * weights
    denom = q.sum()
    if denom < 1e-20:
        return np.full((len(y), 4), np.nan)
    beta = n.sum(axis=1) / denom
    score = (n - beta[:, None] * q) / denom
    # Finite document-cluster correction, not a model-level degrees-of-freedom claim.
    dx = (multipliers @ score.T) * np.sqrt(len(q) / (len(q)-1))
    lo, hi = np.quantile(dx, [.025, .975], axis=0) + beta
    p = (1 + (np.abs(dx) >= np.abs(beta)[None, :]).sum(axis=0)) / (len(dx) + 1)
    return np.column_stack([beta, lo, hi, p])


def paired_bootstrap(values, counts, draws):
    """Per-token mean and bootstrap CIs for paired signed per-document values."""
    values = np.asarray(values, float)
    mean = np.average(values, axis=1, weights=counts)
    boot = (draws @ (values * counts).T) / (draws @ counts)[:, None]
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    p = (1 + np.sum(np.abs(boot - mean) >= np.abs(mean), axis=0)) / (len(draws)+1)
    return np.column_stack([mean, lo, hi, p]), boot


def group(rows, keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def metadata(keys, key):
    return dict(zip(keys, key))


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def unique_states(rows):
    seen = {}
    for row in rows:
        seen.setdefault(row['state_id'], row)
    return list(seen.values())


def get_replay_groups(rows, archive, idx, counts):
    fields = (*DESIGN, 'steps', 'checkpoint_step')
    items = {}
    controls = {}
    for key, rr in group(rows, fields).items():
        if len(rr) != 3 or {int(r['ft_seed']) for r in rr} != {1, 2, 3}:
            continue
        sel = [idx[r['state_id']] for r in rr]
        arr = np.mean(archive[:, sel, :], axis=1)
        if not np.allclose(np.average(arr, axis=1, weights=counts), [np.mean([float(r[name]) for r in rr]) for name in ('forgetting','F_route','F_fixed','reverse_order')], atol=1e-5):
            raise ValueError(f'scalar replay mismatch {key}')
        items[key] = arr
        controls[key] = {r['ft_seed']: r for r in rr}
    for key, arr in items.items():
        yield {**metadata(fields,key), 'comparison':'cell'}, arr
        pre, ft = key[2], key[5]
        if pre != ft:
            other = key[:5] + (pre,) + key[6:]
            if other in items:
                for seed in controls[key]:
                    verify_pair(controls[other][seed], controls[key][seed], (*key, seed))
                yield {**metadata(fields,key), 'comparison':'switch_minus_match'}, arr-items[other]


ROUTER_FIELDS = ('overload_loo', 'overload_change_loo', 'expert_update',
                 'ft_load_over_uniform_base_routes')


def layer_displacement(flip_counts, counts):
    layers = np.arange(flip_counts.shape[-1])
    averaged = {'displacement': flip_counts.mean(axis=-1) / counts}
    for name, group_ids in zip(('early', 'middle', 'late'), np.array_split(layers, 3)):
        if len(group_ids):
            averaged[f'displacement_{name}'] = flip_counts[:, :, group_ids].mean(axis=-1) / counts
    return averaged


def load_data(directory):
    rows = read_csv(directory/'states.csv')
    with np.load(directory/'documents_d0.npz', allow_pickle=False) as d:
        state_ids = d['state_ids'].astype(str)
        counts = d['doc_counts']
        keep = counts > 0
        counts = counts[keep].astype(float)
        y = np.stack([d[k][:, keep] for k in OUTCOMES])
        baseline = d['base_nll'][:, keep]
        metrics = layer_displacement(d['flip_counts'][:, keep], counts)
        doc_rows = d['doc_rows']
        doc_identity = str(d['doc_identity'])
    idx = {s:i for i,s in enumerate(state_ids)}
    if len(idx) != len(state_ids) or set(idx) != {r['state_id'] for r in rows}:
        raise ValueError('document archive state coverage mismatch')
    if not np.allclose(y[0], y[1]+y[2], atol=2e-6):
        raise ValueError('document replay decomposition mismatch')
    print('Loaded audited D0 document loss and route flips', y.shape, flush=True)
    return rows, idx, counts, y, baseline, metrics, doc_rows, doc_identity, keep


def load_router_shards(paths, idx, counts, doc_rows, doc_identity, keep):
    metrics = {}
    adjacent = {}
    seen_states = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            ids = archive['state_ids'].astype(str)
            if (not np.array_equal(doc_rows, archive['doc_rows'])
                    or str(archive['doc_identity']) != doc_identity
                    or not np.array_equal(archive['doc_counts'][keep], counts)):
                raise ValueError(f'{path}: router document identity mismatch')
            if set(ids) - idx.keys() or seen_states.intersection(ids) or len(set(ids)) != len(ids):
                raise ValueError(f'{path}: router shard has unknown or duplicate physical states')
            seen_states.update(ids)
            dest_idx = [idx[s] for s in ids]
            for name in ROUTER_FIELDS:
                if name not in archive:
                    continue
                target = metrics.setdefault(name, None)
                if target is None:
                    target = np.full((len(idx), len(counts)), np.nan, dtype=np.float32)
                    metrics[name] = target
                target[dest_idx] = archive[name][:, keep]
            if 'adjacent_flip' in archive:
                current = archive['interval_state_ids'].astype(str)
                previous = archive['interval_prev_state_ids'].astype(str)
                values = archive['adjacent_flip'][:, keep]
                if len(current) != len(values) or len(previous) != len(values):
                    raise ValueError(f'{path}: malformed router interval document table')
                for cur, prev, value in zip(current, previous, values):
                    if (cur, prev) in adjacent or cur not in seen_states or (prev and prev not in idx):
                        raise ValueError(f'{path}: unknown or duplicate physical interval {(cur, prev)}')
                    adjacent[cur, prev] = value
        print('Loaded D0 router document shard', path, len(ids), flush=True)
    return metrics, adjacent


def fe_outputs(details, x, y, counts, multipliers):
    for weighting, weights in (('token', counts), ('equal_document', np.ones_like(counts))):
        result = fixed_effects(x, y, weights, multipliers)
        for outcome, stats in zip(OUTCOMES, result):
            yield dict(**details, weighting=weighting, outcome=outcome, n_states=len(x), n_docs=len(counts),
                       **dict(zip(('slope_per_unit','lo','hi','p'), stats)))


def physical_intervals(rows):
    result = {}
    for row in rows:
        pair = row['state_id'], row['prev_state_id']
        if row['prev_state_id'] and int(row['prev_step']) > 0:
            result.setdefault(pair, row)
    return result


def switch_pairs(rows, idx):
    """One ordered physical switched/matched pair per aligned training state."""
    keys = ('dataset', 'n_experts', 'pretrain_optimizer', 'base_seed', 'base_model_sha256',
            'ft_seed', 'steps', 'checkpoint_step')
    switch_groups = defaultdict(set)
    for key, values in group(rows, keys).items():
        matched = [r for r in values if r['pretrain_optimizer'] == r['ft_optimizer']]
        switched = [r for r in values if r['pretrain_optimizer'] != r['ft_optimizer']]
        if len(matched) > 1 or len(switched) > 1:
            raise ValueError(f'ambiguous optimizer pairing for {key}')
        if matched and switched:
            pair = switched[0], matched[0]
            verify_pair(pair[1], pair[0], key)
            switch_groups[(*key[:5], switched[0]['ft_optimizer'])].add(
                (idx[switched[0]['state_id']], idx[matched[0]['state_id']]))
    return switch_groups


def adjusted_document_effects(rows, idx, counts, y, metrics, adjacent, multipliers):
    for key, rr in group(rows, DESIGN).items():
        if int(key[1]) == 1:
            continue
        intervals = physical_intervals(rr)
        pairs = list(intervals)
        if len(pairs) < 2:
            continue
        current = [idx[cur] for cur, _ in pairs]
        previous = [idx[prev] for _, prev in pairs]
        increments = y[:, current] - y[:, previous]
        lookups = {name: a[current] - a[previous] for name, a in metrics.items()}
        if adjacent:
            lookups['adjacent_flip'] = np.stack([adjacent.get(pair, np.full(len(counts), np.nan))
                                                for pair in pairs])
        for name, x in lookups.items():
            keep = np.isfinite(x).all(axis=1)
            if keep.sum() >= 2:
                details = dict(**metadata(DESIGN, key), metric=name,
                               comparison='checkpoint_increment')
                yield from fe_outputs(details, x[keep], increments[:, keep], counts, multipliers)
    for key, pairs in switch_pairs(rows, idx).items():
        if int(key[1]) == 1 or len(pairs) < 2:
            continue
        switched, matched = zip(*sorted(pairs))
        contrasts = y[:, switched] - y[:, matched]
        for name, mat in metrics.items():
            x = mat[list(switched)] - mat[list(matched)]
            keep = np.isfinite(x).all(axis=1)
            if keep.sum() >= 2:
                details = dict(**metadata(DESIGN, key), metric=name,
                               comparison='switch_minus_match')
                yield from fe_outputs(details, x[keep], contrasts[:, keep], counts, multipliers)


def replay_holm(rows):
    for comparison in ('cell', 'switch_minus_match'):
        chosen = [row for row in rows if row['comparison'] == comparison
                  and int(row['base_seed']) == 42 and int(row['n_experts']) > 1
                  and int(row['steps']) == int(row['checkpoint_step']) == ORIGINAL[row['dataset']]]
        for row, corrected in zip(chosen, holm([row['R_p'] for row in chosen])):
            row['R_p_holm_original_seed42'] = corrected


def association_holm(rows):
    for outcome in ('F', 'R'):
        family = [row for row in rows if row['outcome'] == outcome and row['metric'] == 'displacement'
                  and row['weighting'] == 'token' and row['comparison'] == 'checkpoint_level'
                  and row.get('horizon_scope') == 'original' and int(row['base_seed']) == 42]
        for row, corrected in zip(family, holm([row['p'] for row in family])):
            row['p_holm_original_seed42_exploratory'] = corrected


def analyze(directory, out, reps=10000, router=()):
    rows, idx, counts, y, baseline, metrics, doc_rows, doc_identity, keep = load_data(directory)
    router_metrics, adjacent = load_router_shards(router, idx, counts, doc_rows, doc_identity, keep)
    metrics.update(router_metrics)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7313)
    mult = rng.choice([-1., 1.], size=(reps,len(counts)))
    draws = rng.multinomial(len(counts), np.full(len(counts),1/len(counts)), size=reps).astype(float)
    state_results, bins, fe_results, permutations = [], [], [], []
    for row in unique_states(rows):
        if int(row['n_experts']) == 1 or int(row['checkpoint_step']) == 0:
            continue
        i = idx[row['state_id']]
        for name,a in metrics.items():
            x = a[i]
            if not np.isfinite(x).all() or np.ptp(x) < 1e-12:
                continue
            yy = y[:,i]
            rho = standardized_ranks(x) @ np.stack([standardized_ranks(v) for v in yy]).T
            slopes = partial_slopes(x, yy, counts, baseline[i])
            equal = partial_slopes(x, yy, np.ones_like(counts), baseline[i])
            for k,outcome in enumerate(OUTCOMES):
                state_results.append(dict(state_id=row['state_id'], metric=name, outcome=outcome, rho=rho[k], slope_per_unit=slopes[k], slope_equal_doc=equal[k], n_docs=len(x)))
            if name=='displacement':
                quantile = np.minimum((10*average_ranks(x)/len(x)).astype(int),9)
                for q in np.unique(quantile):
                    sel = quantile==q
                    means = np.average(yy[:,sel],axis=1,weights=counts[sel])
                    bins.append(dict(state_id=row['state_id'],quantile=q,n_docs=sel.sum(),n_tokens=counts[sel].sum(),metric_mean=np.average(x[sel],weights=counts[sel]),**dict(zip(OUTCOMES,means))))
    write_csv(out/'document_state_associations.csv',state_results)
    write_csv(out/'document_displacement_bins.csv',bins)
    for key, rr in group(rows,DESIGN).items():
        if int(key[1])==1:
            continue
        rr = [r for r in rr if int(r['checkpoint_step'])>0]
        for name,a in metrics.items():
            sel = [idx[r['state_id']] for r in unique_states(rr) if np.isfinite(a[idx[r['state_id']]]).all()]
            if len(sel) < 2:
                continue
            if not np.allclose(baseline[sel],baseline[sel[0]],atol=1e-8):
                raise ValueError('base loss differs within pretrained group')
            details = dict(**metadata(DESIGN, key), metric=name, comparison='checkpoint_level')
            fe_results.extend(fe_outputs(dict(**details, horizon_scope='all'),
                                         a[sel], y[:, sel], counts, mult))
            original = [r for r in rr if int(r['steps']) == ORIGINAL[key[0]]]
            original_ids = [idx[r['state_id']] for r in unique_states(original)
                            if np.isfinite(a[idx[r['state_id']]]).all()]
            if name == 'displacement' and len(original_ids) >= 2:
                fe_results.extend(fe_outputs(dict(**details, horizon_scope='original'),
                                             a[original_ids], y[:, original_ids], counts, mult))
            endpoints = [r for r in original if int(r['checkpoint_step']) == ORIGINAL[key[0]]]
            end = [idx[r['state_id']] for r in endpoints if np.isfinite(a[idx[r['state_id']]]).all()]
            if name=='displacement' and len(end)==3:
                strata = strata_for_documents(counts,baseline[end[0]])
                rho, p = permutation_tests(a[end], y[:, end], strata, reps=reps)
                for outcome, coeff, prob in zip(OUTCOMES, rho, p):
                    permutations.append({**metadata(DESIGN,key),'metric':name,'outcome':outcome,
                                         'n_states':len(end),'n_docs':len(counts),'rho':coeff,'p':prob})
        print('Finished conditional document group',key,flush=True)
    for outcome in OUTCOMES:
        select = [r for r in permutations if r['outcome']==outcome and int(r['base_seed'])==42]
        for row,p in zip(select,holm([r['p'] for r in select])):
            row['p_holm_seed42_family']=p
    fe_results.extend(adjusted_document_effects(rows, idx, counts, y, metrics, adjacent, mult))
    association_holm(fe_results)
    write_csv(out/'document_fixed_effects.csv',fe_results)
    write_csv(out/'document_permutations.csv',permutations)
    replay = []
    items = list(get_replay_groups(rows,y,idx,counts))
    for start in range(0,len(items),32):
        batch = items[start:start+32]
        values = np.stack([np.concatenate([a,(a[1]-a[3])[None,:]],axis=0) for _,a in batch])
        results, boot = paired_bootstrap(values.reshape(-1,len(counts)),counts,draws)
        results=results.reshape(len(batch),5,4)
        boot=boot.reshape(reps,len(batch),5)
        for j,((meta,_),stats) in enumerate(zip(batch,results)):
            row=dict(meta)
            for outcome,s in zip((*OUTCOMES,'R_minus_R0'),stats):
                for stat,value in zip(('mean','lo','hi','p'),s):
                    row[f'{outcome}_{stat}']=value
            if meta['comparison']=='cell' and row['F_mean']>.05 and np.min(boot[:,j,0]) > 1e-6:
                row['R_over_F']=row['R_mean']/row['F_mean']
                row['R_over_F_lo'],row['R_over_F_hi']=np.quantile(boot[:,j,1]/boot[:,j,0],[.025,.975])
            replay.append(row)
    replay_holm(replay)
    write_csv(out/'document_replay_trajectory.csv',replay)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--router-documents', type=Path, nargs='+', default=[])
    p.add_argument('--repetitions',type=int,default=10000)
    args=p.parse_args()
    analyze(args.input,args.out,args.repetitions,args.router_documents)


if __name__=='__main__':
    main()
