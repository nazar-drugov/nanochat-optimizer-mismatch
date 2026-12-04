import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from scripts.run_sparsity_continuation import (
    Continuation, DATASETS, HORIZONS, LONG, PAIRS, POOL_INPUTS, SEEDS, check_control,
    check_control_configs, group_selected, initial_rates, pool_requirements,
    pretrain_data_identity, render_trial, selected_rates, unique_states, verify_local_data,
    verify_pool_input_links,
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


def test_pool_backed_replication_preflight_and_resume(monkeypatch,tmp_path):
    home=tmp_path/'home';scratch=home/'orcd/scratch/public/nanochat-optimizer-mismatch'
    pool=tmp_path/'pool/results';pool.mkdir(parents=True)
    for name in POOL_INPUTS:
        source=scratch/name;source.mkdir(parents=True)
        (pool/name).symlink_to(source,target_is_directory=True)
    monkeypatch.setattr(Path,'home',lambda:home)
    monkeypatch.setenv('NANOCHAT_POOL_BASE',str(pool.parent))
    verify_pool_input_links(pool,pool,scratch)
    with pytest.raises(ValueError,match='canonical pool'):
        verify_pool_input_links(scratch,pool,scratch)
    (pool/'heldout').unlink()
    with pytest.raises(ValueError,match='pool input link'):
        verify_pool_input_links(pool,pool,scratch)
    (pool/'heldout').symlink_to(scratch/'heldout',target_is_directory=True)
    args=SimpleNamespace(mode='replicate',experts=4,work_dir=tmp_path/'work',prior_work_dir=None,
                         long_work_dir=None,pilot_barrier=None,scratch_base=pool,pool_output=True,
                         poll_seconds=10,nice=0,checkpoint_retention='none',soft_router_capture=True,
                         soft_router_sample_size=8192,soft_router_sample_format='logits')
    c=Continuation(args)
    assert c.checkpoints==pool/'base_checkpoints' and c.source_scratch==scratch
    assert c.state['scratch']==str(pool) and c.replica_root==pool/'finetune_replicated_e4'
    collision=scratch/'base_checkpoints/e4-main-adamw-s43';collision.mkdir(parents=True)
    with pytest.raises(ValueError,match='pre-existing replica output'):
        c.prepare_replica_storage()
    collision.rmdir()
    c.prepare_replica_storage()
    # The immutable plan permits authoritative pool outputs on resume.
    c.replica_root.mkdir()
    (c.checkpoints/'e4-main-adamw-s43').mkdir(parents=True)
    Continuation(args).prepare_replica_storage()
    collision.mkdir()
    with pytest.raises(ValueError,match='pre-existing replica output'):
        Continuation(args).prepare_replica_storage()
    collision.rmdir()
    args.pool_output=False
    with pytest.raises(ValueError,match='explicit --pool-output'):
        Continuation(args)


def test_pool_requirements_and_pretrain_identity():
    assert pool_requirements({'SCRATCH':32.,'POOL':32.})=={'SCRATCH':0.,'POOL':32.}
    assert pool_requirements({'SCRATCH':120.,'POOL':2.},pretraining=True)=={'SCRATCH':0.,'POOL':122.}
    data=dict(train_data_dir='/old/train',val_data_dir='/old/train',heldout_data_dir='/old/heldout',
              val_data_file='/old/train/val.parquet',heldout_data_file='/old/heldout/d0.parquet',
              train_shards=[{'name':'train.parquet','size':1234}],val_data_sha256='valsha',
              heldout_data_sha256='d0sha',val_excluded_heldout_rows=12,tokenizer_name='gpt2',
              tokenizer={'dir':'/old/cache','files':{'encoding':'abc'}})
    relocated={**data,'train_data_dir':'/new/train','val_data_dir':'/new/train',
               'heldout_data_dir':'/new/heldout','val_data_file':'/new/train/val.parquet',
               'heldout_data_file':'/new/heldout/d0.parquet','tokenizer':{**data['tokenizer'],'dir':'/new/cache'}}
    assert pretrain_data_identity(data)==pretrain_data_identity(relocated)
    assert pretrain_data_identity(data)!=pretrain_data_identity({**relocated,'heldout_data_sha256':'wrong'})
    assert pretrain_data_identity(data)!=pretrain_data_identity({**relocated,'tokenizer':{'dir':'/new/cache','files':{'encoding':'wrong'}}})


def test_pool_renderers_skip_self_mirror(tmp_path):
    from nanochat.pretrain_sweep import main_runs, render_job

    pool_base=tmp_path/'pool';pool_results=pool_base/'results';pool_results.mkdir(parents=True)
    scratch=tmp_path/'scratch';scratch.mkdir()
    fake=tmp_path/'bin';fake.mkdir()
    rsync=fake/'rsync';rsync.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$TEST_RSYNC_LOG"\n');rsync.chmod(0o755)
    python=fake/'python';python.write_text('#!/bin/bash\nexit 0\n');python.chmod(0o755)
    log=tmp_path/'rsync.log'
    env={**os.environ,'NANOCHAT_POOL_BASE':str(pool_base),'NANOCHAT_PYTHON':str(python),
         'WANDB_MODE':'offline','WANDB_API_KEY':'','NETRC':str(tmp_path/'no-netrc'),
         'TEST_RSYNC_LOG':str(log),'PATH':str(fake)+os.pathsep+os.environ['PATH']}
    run=main_runs({'adamw':.001,'muon':.002},seeds=(43,),n_experts=4)[0]
    for root in (pool_results,scratch):
        base=root/'base_checkpoints'/run.name;base.mkdir(parents=True)
        (base/'result.json').write_text('{}')  # renderer skips training for this fixture
        ft=root/'finetune_replicated_e8';ft.mkdir()
        pt_job=render_job('pt-test',[run],'01:00:00',ROOT,root)
        _,ft_job=render_trial(8,'wikitext103','adamw','muon',43,.0002,(1920,),SEEDS,ft,root,ROOT,None)
        for script in (pt_job,ft_job):
            path=tmp_path/'test.sbatch';path.write_text(script)
            subprocess.run(['bash','-n',str(path)],check=True)
            subprocess.run(['bash',str(path)],check=True,env=env,capture_output=True)
        if root==pool_results:
            assert not log.exists()
    copied=log.read_text()
    assert str(scratch/'base_checkpoints') in copied and str(scratch/'finetune_replicated_e8') in copied


def external_specs():
    return [('wikitext103',p,f,44,.0002,(*HORIZONS['wikitext103'],*LONG),SEEDS)
            for p,f in PAIRS]


def test_external_expected_and_local_ownership_guard(tmp_path):
    from scripts.run_sparsity_continuation import external_expected,require_external_untouched,EXTERNAL_LABEL
    specs=external_specs()
    assert len(external_expected(specs))==60
    with pytest.raises(ValueError,match='exactly'):
        external_expected(specs[:-1])
    wrong=[(*spec[:3],43,*spec[4:]) for spec in specs]
    with pytest.raises(ValueError,match='exactly'):
        external_expected(wrong)
    work=tmp_path/'work';root=tmp_path/'local';work.mkdir();root.mkdir()
    require_external_untouched(work,root)
    (work/EXTERNAL_LABEL).mkdir()
    with pytest.raises(ValueError,match='ledger'):
        require_external_untouched(work,root)
    (work/EXTERNAL_LABEL).rmdir()
    (root/'e16-main-muon-s44'/'wikitext103').mkdir(parents=True)
    with pytest.raises(ValueError,match='output'):
        require_external_untouched(work,root)


def test_external_wave_complete_partial_and_invalid(monkeypatch,tmp_path):
    from scripts.run_sparsity_continuation import external_expected,verify_external_wave,checkpoint_steps,BATCH
    import scripts.run_sparsity_continuation as module
    import scripts.log_finetune_wandb as logger
    keys=sorted(external_expected(external_specs()))
    paths=[tmp_path/str(i) for i in range(60)]
    cells={}
    for path,(d,p,f,b,lr,t,s) in zip(paths,keys):
        cells[path]=SimpleNamespace(metadata=dict(dataset=d,pretrain_optimizer=p,ft_optimizer=f,pretrain_seed=b,
                        lr=lr,ft_steps=t,ft_seed=s,n_experts=16,soft_router_sample_size=8192,
                        soft_router_sample_format='logits',warmup_steps=8,decay_steps=round(.2*t),batch_tokens=BATCH),
                        summary={'result_status':'completed'},points=[{'step':x} for x in checkpoint_steps(t,round(.2*t))])
    monkeypatch.setattr(module,'load_base_manifest',lambda _: {})
    monkeypatch.setattr(logger,'load_cell',lambda path,**kwargs: cells[path])
    active=paths[:15]
    monkeypatch.setattr(logger,'result_paths',lambda _:iter(active))
    assert verify_external_wave(tmp_path,external_specs(),tmp_path/'manifest')==15
    active=paths
    assert verify_external_wave(tmp_path,external_specs(),tmp_path/'manifest')==60
    active=paths+[paths[0]]
    with pytest.raises(ValueError,match='invalid external'):
        verify_external_wave(tmp_path,external_specs(),tmp_path/'manifest')
    active=paths
    cells[paths[0]].metadata['lr']*=2
    with pytest.raises(ValueError,match='invalid external'):
        verify_external_wave(tmp_path,external_specs(),tmp_path/'manifest')
    cells[paths[0]].metadata['lr']/=2
    cells[paths[0]].metadata['soft_router_sample_size']=4096
    with pytest.raises(ValueError,match='evaluation/schedule'):
        verify_external_wave(tmp_path,external_specs(),tmp_path/'manifest')


def test_external_wait_does_not_submit_and_reports_counts(monkeypatch,tmp_path):
    import scripts.run_sparsity_continuation as module
    counts=iter([0,20,60]);phases=[]
    monkeypatch.setattr(module,'verify_external_wave',lambda *args: next(counts))
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    c=object.__new__(Continuation)
    c.work=tmp_path/'work';c.replica_root=tmp_path/'local';c.external_root=tmp_path/'external'
    c.manifest=tmp_path/'manifest';c.poll=1
    c.phase=lambda name,**details:phases.append((name,details['external_completed']))
    c.wait_external_wikitext_s44(external_specs())
    assert phases==[('external-wikitext103-s44',0),('external-wikitext103-s44',20),('external-wikitext103-s44',60)]
    assert not c.work.exists() and not c.replica_root.exists()
