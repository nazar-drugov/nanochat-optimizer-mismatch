"""Materialize canonical, completed saved-data cohorts for mechanism analysis."""
import argparse
import csv
import hashlib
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


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('results/router_mechanism/current'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    selected,grid=current_cohorts(a.root);write(a.out/'selected_runs.csv',selected);write(a.out/'grid_runs.csv',grid)
    print(len(selected),'selected runs;',len(grid),'clean seed42 LR-grid runs')


if __name__=='__main__':main()
