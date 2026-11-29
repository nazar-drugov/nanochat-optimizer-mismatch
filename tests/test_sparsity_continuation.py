import json
from pathlib import Path
import subprocess

import pytest

from scripts.run_sparsity_continuation import (
    DATASETS, HORIZONS, LONG, PAIRS, SEEDS, check_control, check_control_configs, group_selected,
    initial_rates, render_trial, selected_rates, unique_states, verify_local_data,
)
from scripts.run_sparsity_workflow import ft_extensions, storage_requirements_gb

ROOT = Path(__file__).resolve().parents[1]


def analysis(experts, dataset, horizon):
    return json.loads((ROOT/f'results/e{experts}/final_grid/{dataset}-{horizon}.json').read_text())


@pytest.mark.parametrize('experts',(1,4,16))
def test_pilot_grid_anchors_and_generated_jobs(experts,tmp_path):
    short={d:analysis(experts,d,HORIZONS[d][-1]) for d in DATASETS}
    grids=initial_rates(short,experts)
    assert sum(len(x) for d in grids.values() for x in d.values())*len(SEEDS)==72
    for d in DATASETS:
        picks=selected_rates(short[d],experts,d,HORIZONS[d][-1])
        for pre,ft in PAIRS:
            assert grids[d][pre,ft] == tuple(picks[pre,ft]*x for x in (.25,.5,1.))
            name,script=render_trial(experts,d,pre,ft,42,picks[pre,ft],(*HORIZONS[d],*LONG),SEEDS,
                          tmp_path/'finetune_pilot_long',tmp_path,ROOT,ROOT/f'results/e{experts}/base_manifest.json')
            assert '--warmup-steps 8' in script and '--train-tokens 3932160' in script
            assert '--branch-tokens 15728640 ' in script and '125829120 209715200' in script
            assert '--checkpoint-retention none' in script and '--soft-router-sample-size 8192' in script
            assert '--stage finetune_pilot_long' in script and f'--base-run e{experts}-main-{pre}-s42' in script
            assert f'--lrs {ft}={picks[pre,ft]!r}' in script
            p=tmp_path/(name+'.sbatch');p.write_text(script);subprocess.run(['bash','-n',str(p)],check=True)


def test_all_selected_horizons_grouped_exactly_once():
    e=4; d='starcoderdata'; hs=HORIZONS[d]
    decisions={t:analysis(e,d,t) for t in hs}
    actual={(pre,ft,t,lr) for pre,ft,lr,lengths in group_selected(decisions,e,d,hs) for t in lengths}
    expected={(pre,ft,t,lr) for t in hs for (pre,ft),lr in selected_rates(decisions[t],e,d,t).items()}
    assert actual==expected and len(actual)==12
    assert sum(len(lengths) for _,_,_,lengths in group_selected(decisions,e,d,hs))==12


def test_checkpoint_state_bound_and_repeated_controls():
    assert unique_states((60,240,960,1920,3200))==26
    assert unique_states((60,240,720,1920,3200))==26
    assert unique_states((1920,3200))==17
    cost=storage_requirements_gb(16,0,True,8192,'logits','none',states=26*72,finals=360)
    assert cost['SCRATCH']==pytest.approx(79.53,abs=.1) and cost['SCRATCH']==cost['POOL']
    row=dict(status='completed',lr=.01,warmup_steps=8,decay_steps=12,data_fingerprint='fp',steps_completed=60,
             curve=[dict(step=60,loss_d0=3.,loss_d1=2.,learning=.5,forgetting=.3,F_route=.01)])
    assert check_control(row,row)['loss_d0']==0
    with pytest.raises(ValueError,match='data_fingerprint'):
        check_control(row,{**row,'data_fingerprint':'bad'})
    with pytest.raises(ValueError,match='loss_d0 base baseline'):
        check_control(row,{**row,'curve':[{**row['curve'][0],'loss_d0':3.1}]})
    repeat={**row,'curve':[{**row['curve'][0],'loss_d0':3.013,'forgetting':.313}]}
    assert check_control(row,repeat)['loss_d0']==pytest.approx(.013)


def test_selected_rates_reject_edge():
    a=analysis(4,'wikitext103',720)
    next(x for x in a['lr_selection'] if x['selected'])['edge']=True
    with pytest.raises(ValueError,match='bad selected'):
        selected_rates(a,4,'wikitext103',720)


def test_repeat_config_ignores_schedule_syntax_but_not_science():
    cfg = dict(model_config={'n_experts':4}, data={'ft_train_files':{'a':'sha'},
               'eval_sets':{'D0':{'sha256':'d0','file':'/owner-a/input'}}}, cell={'ft_steps':240},
               warmup_steps=8,decay_steps=48,checkpoint_steps=[2,240],
               base={'model_sha256':'base-sha','step':11445},
               args={'train_tokens':15728640,'branch_tokens':[3932160], 'warmup_steps':None,
                     'total_batch_size':65536,'eval_packing':'bestfit'})
    repeated={**cfg,'args':{**cfg['args'],'train_tokens':3932160,'branch_tokens':[15728640,209715200],
                            'warmup_steps':8}}
    repeated['data']={**cfg['data'],'eval_sets':{'D0':{'sha256':'d0','file':'/owner-b/input'}}}
    check_control_configs(cfg,repeated)
    with pytest.raises(ValueError,match='scientific arguments'):
        check_control_configs(cfg,{**repeated,'args':{**repeated['args'],'total_batch_size':32768}})
    with pytest.raises(ValueError,match='base differs'):
        check_control_configs(cfg,{**repeated,'base':{**cfg['base'],'model_sha256':'wrong'}})
    with pytest.raises(ValueError,match='data identity differs'):
        check_control_configs(cfg,{**repeated,'data':{**repeated['data'],'ft_train_files':{'a':'wrong'}}})


def test_cross_owner_preflight_hashes_actual_local_inputs(tmp_path):
    from nanochat.train_config import file_sha256
    folder=tmp_path/'finetune_data/starcoderdata';folder.mkdir(parents=True)
    d0=tmp_path/'heldout/fineweb-edu-100b/d0.parquet';d0.parent.mkdir(parents=True)
    train=folder/'train_00000.parquet'; val=folder/'val_00000.parquet'
    for p in (d0,train,val):p.write_text(p.name)
    data={'ft_train_files':{train.name:file_sha256(train)},'eval_sets':{
        'D0':{'file':'/old/d0.parquet','sha256':file_sha256(d0)},
        'D1':{'file':'/old/val_00000.parquet','sha256':file_sha256(val)}}}
    verify_local_data(tmp_path,'starcoderdata',data)
    stray=folder/'other.parquet';stray.write_text('extra')
    with pytest.raises(ValueError,match='training files differ'):
        verify_local_data(tmp_path,'starcoderdata',data)
    stray.unlink()
    train.write_text('changed')
    with pytest.raises(ValueError,match='training hash differs'):
        verify_local_data(tmp_path,'starcoderdata',data)


def test_replica_renderer_no_unselected_short_horizon(tmp_path):
    _, script=render_trial(8,'wikitext103','adamw','muon',43,.0002218465,(1920,3200),SEEDS,
                           tmp_path/'finetune_replicated_e8',tmp_path,ROOT,None)
    assert '--base-run e8-main-adamw-s43' in script
    assert '--train-tokens 125829120' in script and '--branch-tokens 209715200' in script
    assert '--warmup-steps 8' in script and '--seeds 1 2 3' in script
    assert '--stage finetune_replicated_e8' in script
    assert '3932160' not in script and '15728640' not in script
