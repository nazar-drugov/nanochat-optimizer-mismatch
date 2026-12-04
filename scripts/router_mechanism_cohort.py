"""Materialize canonical, completed saved-data cohorts for mechanism analysis."""
import argparse
import csv
import hashlib
import itertools
from collections import defaultdict
from pathlib import Path

from nanochat.pretrain_sweep import resolve_base_pin


def read(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def run_id(path):
    return hashlib.sha256(path.encode()).hexdigest()[:24]


def key(row):
    return tuple(str(row[k]) for k in ('n_experts','dataset','pretrain_optimizer','ft_optimizer','base_seed','ft_seed','steps'))


def current_cohorts(root):
    common=read(root/'results/cross_sparsity/selected_endpoints.csv')
    full_e8=read(root/'results/e8/finetune_endpoint_runs.csv')
    selected=[{'run_id':run_id(r['source_run']),**r} for r in common if r['n_experts']!='8']
    for r in full_e8:
        name=f"e8-main-{r['pretrain_optimizer']}-s{r['base_seed']}"
        pin=resolve_base_pin(name)
        selected.append(dict(run_id=run_id(r['source_run']),n_experts='8',base_model_sha256=pin.model_sha256,
                             base_checkpoint_run=pin.checkpoint_dir.name,base_checkpoint_step=str(pin.step),**r))
    assert len(selected)==528 and len({key(r) for r in selected})==528 and len({r['run_id'] for r in selected})==528
    selected=sorted(selected,key=key)
    for r in selected:
        r['cohort']='common_seed42' if r['base_seed']=='42' and int(r['steps'])<=960 else 'e8_additional'
    registry=read(root/'results/checkpoint_registry/runs.csv')
    grid=[]
    for r in registry:
        if r['run_type']!='finetune' or r['status']!='completed' or r['validity']!='valid' or r['base_seed']!='42':continue
        stage=r['stage'];length=int(r['length_steps'])
        if stage not in ('finetune_pilot','finetune_pilot_e1','finetune_pilot_e4','finetune_pilot_e16',
                         'finetune_pilot_long','finetune_pilot_long_wikitext103'):continue
        if stage in ('finetune_pilot_long','finetune_pilot_long_wikitext103') and length not in (1920,3200):continue
        path=r['run_dir'];grid.append(dict(run_id=run_id(path),n_experts=r['n_experts'],dataset=r['dataset'],
                pretrain_optimizer=r['pretrain_optimizer'],ft_optimizer=r['ft_optimizer'],base_seed=r['base_seed'],
                ft_seed=r['ft_seed'],steps=r['length_steps'],lr=r['lr'],source_run=path,source=stage,
                base_model_sha256=r['base_model_sha256'],base_checkpoint_step=r['base_checkpoint_step']))
    assert len({(key(r),r['lr']) for r in grid})==len(grid)
    assert len({r['run_id'] for r in grid})==len(grid)
    return selected,sorted(grid,key=lambda r:(key(r),float(r['lr'])))



def replicated_cohorts(endpoint_path, registry_path):
    """Full three-base selected grid and clean seed42 LR grid, including new long pilots."""
    from scripts.endpoint_evidence import normalize, registry_lookup, verify_pin, check, LONG_HORIZONS, EXPERTS
    from scripts.matched_learning import PRE, FT_SEEDS
    selected_raw=read(endpoint_path)
    registry=read(registry_path)
    valid=registry_lookup(registry)
    expected={(str(e),d,p,f,str(b),str(s),str(t))
              for d,e,p,f,b,s in itertools.product(LONG_HORIZONS,EXPERTS,PRE,PRE,(42,43,44),FT_SEEDS)
              for t in LONG_HORIZONS[d]}
    selected=[]
    for raw in selected_raw:
        row=verify_pin(normalize(raw),valid)
        selected.append(dict(run_id=run_id(row['source_run']),**row,cohort='three_bases_five_horizons'))
    check(len(selected)==len(expected)==1440 and {key(r) for r in selected}==expected
          and len({r['run_id'] for r in selected})==1440,'incomplete or duplicate replicated selected cohort')
    grid=replicated_grid(registry)
    grid_identity={(key(r),float(r['lr'])):(r['base_model_sha256'],int(r['base_checkpoint_step'])) for r in grid}
    check(all(grid_identity.get((key(r),float(r['lr'])))==(r['base_model_sha256'],int(r['base_checkpoint_step']))
              for r in selected if int(r['base_seed'])==42),'selected seed42 pin/LR absent from grid')
    return sorted(selected,key=key),grid


def replicated_grid(registry):
    from scripts.endpoint_evidence import check, LONG_HORIZONS, EXPERTS
    from scripts.matched_learning import PRE, FT_SEEDS
    short={'finetune_pilot','finetune_pilot_e1','finetune_pilot_e4','finetune_pilot_e16'}
    long={'finetune_pilot_long','finetune_pilot_long_wikitext103',
          'finetune_pilot_long_e1','finetune_pilot_long_e4','finetune_pilot_long_e16'}
    grid=[]
    for r in registry:
        if r['run_type']!='finetune' or r['status']!='completed' or r['validity']!='valid' or r['base_seed']!='42':
            continue
        stage=r['stage']
        if stage not in short|long:continue
        length=int(r['length_steps'])
        if stage in long and length not in (1920,3200):continue
        if stage in short and length not in LONG_HORIZONS[r['dataset']][:3]:continue
        path=r['run_dir'];grid.append(dict(run_id=run_id(path),n_experts=r['n_experts'],dataset=r['dataset'],
            pretrain_optimizer=r['pretrain_optimizer'],ft_optimizer=r['ft_optimizer'],base_seed=r['base_seed'],
            ft_seed=r['ft_seed'],steps=r['length_steps'],lr=r['lr'],source_run=path,source=stage,
            base_model_sha256=r['base_model_sha256'],base_checkpoint_step=r['base_checkpoint_step']))
    check(len({(key(r),float(r['lr'])) for r in grid})==len(grid) and
          len({r['run_id'] for r in grid})==len(grid),'duplicate LR-grid identity')
    gridkeys={(r['n_experts'],r['dataset'],r['pretrain_optimizer'],r['ft_optimizer'],r['steps'],r['ft_seed']) for r in grid}
    expected_grid={(str(e),d,p,f,str(t),str(s)) for d,e,p,f,s in itertools.product(LONG_HORIZONS,EXPERTS,PRE,PRE,FT_SEEDS)
                   for t in LONG_HORIZONS[d]}
    check(gridkeys==expected_grid,'LR-grid horizon coverage incomplete')
    groups=defaultdict(set);pins=defaultdict(set)
    for r in grid:
        k=key(r)
        groups[(*k[:5],k[6],float(r['lr']))].add(k[5])
        pins[(k[0],k[2])].add((r['base_model_sha256'],r['base_checkpoint_step']))
    check(all(v=={'1','2','3'} for v in groups.values()),'incomplete LR-grid FT seed triplet')
    check(all(len(v)==1 and all(len(sha)==64 and int(step)==11445 for sha,step in v)
              for v in pins.values()),'LR-grid base pin differs')
    return sorted(grid,key=lambda r:(key(r),float(r['lr'])))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('results/router_mechanism/current'))
    p.add_argument('--replicated-endpoints',type=Path,help='verified complete 1440-endpoint export')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    selected,grid=(replicated_cohorts(a.replicated_endpoints,a.root/'results/checkpoint_registry/runs.csv')
                   if a.replicated_endpoints else current_cohorts(a.root));write(a.out/'selected_runs.csv',selected);write(a.out/'grid_runs.csv',grid)
    print(len(selected),'selected runs;',len(grid),'clean seed42 LR-grid runs')


if __name__=='__main__':main()
