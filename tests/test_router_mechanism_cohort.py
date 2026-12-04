from pathlib import Path
from collections import Counter
from scripts.router_mechanism_cohort import current_cohorts, key


def test_current_cohort_coverage():
    selected,grid = current_cohorts(Path(__file__).resolve().parents[1])
    assert len(selected)==528
    assert Counter(r['n_experts'] for r in selected)=={'1':72,'4':72,'8':312,'16':72}
    assert len({key(r) for r in selected})==len(selected)
    assert len({(key(r),r['lr']) for r in grid})==len(grid)
    assert {r['base_seed'] for r in grid}=={'42'}
    assert {r['ft_seed'] for r in selected}=={'1','2','3'}
    assert Counter(r['n_experts'] for r in grid)=={'1':405,'4':414,'8':690,'16':414}


def test_full_grid_includes_long_pilots_but_not_repeated_short_controls():
    from scripts.router_mechanism_cohort import read,replicated_grid
    root=Path(__file__).resolve().parents[1]
    g=replicated_grid(read(root/'results/checkpoint_registry/runs.csv'))
    assert len(g)==2559
    assert Counter(r['n_experts'] for r in g)=={'1':621,'4':618,'8':690,'16':630}
    assert all(int(r['steps']) in (1920,3200) for r in g if 'pilot_long' in r['source'])
    _,old=current_cohorts(root)
    assert {r['run_id'] for r in old} < {r['run_id'] for r in g}


def test_full_selected_grid_completeness(tmp_path,monkeypatch):
    import itertools
    import pytest
    import scripts.endpoint_evidence as ep
    from scripts.router_mechanism_cohort import replicated_cohorts,replicated_grid,read,write
    root=Path(__file__).resolve().parents[1]
    rows=[]
    registry=root/'results/checkpoint_registry/runs.csv'
    grid=replicated_grid(read(registry))
    choices={(r['n_experts'],r['dataset'],r['pretrain_optimizer'],r['ft_optimizer'],r['steps']):r for r in grid if r['ft_seed']=='1'}
    for e,d,p,f,b,s in itertools.product(ep.EXPERTS,ep.LONG_HORIZONS,('adamw','muon'),('adamw','muon'),(42,43,44),(1,2,3)):
        for t in ep.LONG_HORIZONS[d]:
            c=choices[str(e),d,p,f,str(t)]
            rows.append(dict(n_experts=e,dataset=d,pretrain_optimizer=p,ft_optimizer=f,base_seed=b,ft_seed=s,
                             steps=t,source_run=f'/test/{e}/{d}/{p}/{f}/{b}/{s}/{t}',lr=c['lr'],
                             base_model_sha256=c['base_model_sha256'],base_checkpoint_step=c['base_checkpoint_step']))
    # Endpoint registry verification itself is covered in endpoint_evidence
    # tests; here test the exact all-condition cohort identity.
    monkeypatch.setattr(ep,'verify_pin',lambda row,registry:row)
    path=tmp_path/'selected.csv';write(path,rows)
    selected,grid=replicated_cohorts(path,root/'results/checkpoint_registry/runs.csv')
    assert len(selected)==1440 and len(grid)==2559
    assert {r['cohort'] for r in selected}=={'three_bases_five_horizons'}
    write(path,rows[:-1])
    with pytest.raises(ValueError,match='incomplete'):
        replicated_cohorts(path,root/'results/checkpoint_registry/runs.csv')


def test_grid_rejects_missing_ft_seed_at_specific_lr():
    import pytest
    from scripts.router_mechanism_cohort import read,replicated_grid
    root=Path(__file__).resolve().parents[1]
    rows=read(root/'results/checkpoint_registry/runs.csv')
    i=next(i for i,r in enumerate(rows) if r['stage']=='finetune_pilot_long_e4' and
           r['validity']=='valid' and r['status']=='completed' and r['length_steps']=='1920')
    with pytest.raises(ValueError,match='triplet'):
        replicated_grid(rows[:i]+rows[i+1:])
