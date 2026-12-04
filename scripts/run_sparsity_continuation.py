"""Continue approved sparsity pilots and fixed-LR replication in separate stages.

Use the completed original workflow as the source of immutable seed-42 inputs.
The long-pilot stage never submits pretraining. The replication stage requires a
completed long pilot (E8 already has one) and never submits an LR sweep.
"""
import argparse
from collections import defaultdict
import fcntl
import itertools
import math
import os
import time
from pathlib import Path

from nanochat.pretrain_sweep import (
    OPTIMIZERS, completed_base_manifest, load_base_manifest,
    render_finetune_job, resolve_base_pin,
)
from nanochat.train_config import file_sha256
from scripts.finetune import checkpoint_steps
from scripts.run_sparsity_workflow import (
    Coordinator, HORIZONS, ft_extensions, load, store, storage_requirements_gb,
    verify_soft_canary,
)

LONG = (1920, 3200)
DATASETS = tuple(HORIZONS)
PAIRS = tuple(itertools.product(OPTIMIZERS, repeat=2))
SEEDS = (1, 2, 3)
BATCH = 65536
POOL_INPUTS = ('base_data_fineweb_edu_100b', 'heldout', 'finetune_data')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def selected_rates(analysis, experts, dataset, horizon):
    check((analysis.get('dataset'), analysis.get('steps'), analysis.get('n_experts', 8)) ==
          (dataset, horizon, experts), 'wrong LR selection cohort')
    check(sorted(analysis.get('seeds', [])) == list(SEEDS) and
          not analysis.get('lr_selection_source') and not analysis.get('edge_winners'),
          'selection must be independent, bracketed, and use seeds 1–3')
    expected = {f'e{experts}-main-{opt}-s42' for opt in OPTIMIZERS}
    rates = {}
    for row in analysis['lr_selection']:
        if not row['selected']:
            continue
        check(row['base_run'] in expected and not row['edge'] and row['seeds'] == 3 and
              not row['diverged_seeds'], 'bad selected pilot LR')
        key = (row['base_run'].split('-')[2], row['ft_optimizer'])
        check(key not in rates and math.isfinite(row['lr']) and row['lr'] > 0, 'invalid or duplicate LR')
        rates[key] = row['lr']
    check(set(rates) == set(PAIRS), 'incomplete four-pair LR selection')
    return rates


def initial_rates(short_analyses, experts):
    return {dataset: {pair: tuple(lr * f for f in (.25, .5, 1.))
                      for pair, lr in selected_rates(short_analyses[dataset], experts, dataset,
                                                     HORIZONS[dataset][-1]).items()}
            for dataset in DATASETS}


def group_selected(analyses, experts, dataset, horizons):
    """Group exactly equal winning rates; no unselected lengths or rounded identities."""
    grouped = defaultdict(list)
    for horizon in horizons:
        for (pre, ft), lr in selected_rates(analyses[horizon], experts, dataset, horizon).items():
            grouped[pre, ft, lr].append(horizon)
    tags = defaultdict(set)
    for pre, ft, lr in grouped:
        tag = f'{lr:.3g}'
        check(tag not in tags[pre, ft], 'selected rates collide in 3-digit run directory tags')
        tags[pre, ft].add(tag)
    return [(pre, ft, lr, tuple(steps)) for (pre, ft, lr), steps in sorted(grouped.items())]


def unique_states(horizons):
    """Count distinct measured states, sharing the pre-decay prefix only."""
    return len({(step, horizon if step > horizon - round(.2*horizon) else 0)
                for horizon in horizons for step in checkpoint_steps(horizon, round(.2*horizon))})


def render_trial(experts, dataset, pre, ft, base_seed, lr, horizons, seeds, root, scratch, repo, manifest):
    horizons = tuple(sorted(horizons))
    check(horizons and len(set(horizons)) == len(horizons) and all(t in (*HORIZONS[dataset], *LONG) for t in horizons),
          'unexpected or duplicate horizon')
    base = f'e{experts}-main-{pre}-s{base_seed}'
    name = f'ft-{base}-{dataset}-{ft}-lr{lr:.3g}'
    extra = ['--out-root', root, '--train-tokens', horizons[0]*BATCH,
             '--total-batch-size', BATCH, '--device-batch-size', 32,
             '--warmup-steps', 8, '--warmdown-ratio', .2, '--weight-decay', 0,
             '--grad-clip', 1, '--non-matrix-lr-scale', .1, '--eval-packing', 'bestfit',
             '--eval-tokens', 1048576, '--checkpoint-spacing', 'log',
             '--checkpoint-retention', 'none', '--soft-router-capture', '--soft-router-sample-size', 8192,
             '--soft-router-sample-format', 'logits']
    if len(horizons) > 1:
        extra += ['--branch-tokens', *[t*BATCH for t in horizons[1:]]]
    return name, render_finetune_job(name, base, dataset, scratch/'finetune_data'/dataset,
                                    scratch/'heldout/fineweb-edu-100b/d0.parquet', ft, [lr], '06:00:00', repo,
                                    seeds=seeds, scratch_base=scratch, extra_args=extra, base_manifest=manifest)


def check_control(old, new):
    """Validate repeated short branches and record signed numerical variation.

    GPU training is not bitwise deterministic (see the E8 long-main report).
    Matching the scientific recipe and data stream is a hard requirement;
    endpoint differences are preserved as repeat measurements.
    """
    for key in ('status', 'lr', 'warmup_steps', 'decay_steps', 'data_fingerprint', 'steps_completed'):
        check(old[key] == new[key], f'repeated short control differs in {key}')
    check(old['status'] == 'completed', 'short control did not complete')
    check([p['step'] for p in old['curve']] == [p['step'] for p in new['curve']], 'repeated checkpoint schedule differs')
    deltas = {}
    for key in ('loss_d0', 'loss_d1', 'learning', 'forgetting', 'F_route'):
        a,b = old['curve'][-1][key],new['curve'][-1][key]
        check(math.isfinite(a) and math.isfinite(b), f'nonfinite repeat {key}')
        deltas[key] = b-a
    for loss, change, sign in [('loss_d0','forgetting',-1),('loss_d1','learning',1)]:
        a,b = old['curve'][-1],new['curve'][-1]
        check(math.isclose(a[loss]+sign*a[change],b[loss]+sign*b[change],rel_tol=0,abs_tol=1e-10),
              f'repeated control {loss} base baseline differs')
    return deltas


def check_control_configs(old, new):
    for key in ('model_config','cell','warmup_steps','decay_steps','checkpoint_steps'):
        check(old[key]==new[key],f'repeated control configuration differs: {key}')
    check(data_identity(old['data'])==data_identity(new['data']),
          'repeated control data identity differs')
    for key in ('model_sha256','step'):
        check(old['base'][key]==new['base'][key],f'repeated control base differs: {key}')
    # Main length, branch list, and explicit warmup flag are scheduling syntax.
    # Resolved warmup/decay and the actual horizon were checked above.
    excluded = {'base_manifest','train_tokens','branch_tokens','seeds','lrs','out_root','warmup_steps',
                'ft_data_dir','d0_file'}
    a,b = old['args'],new['args']
    check({k:v for k,v in a.items() if k not in excluded}=={k:v for k,v in b.items() if k not in excluded},
          'repeated control scientific arguments differ')


def data_identity(data):
    """Compare actual file fingerprints, not account-local absolute input paths."""
    return {'ft_train_files':data['ft_train_files'],
            'eval_sets':{name:{k:v for k,v in ev.items() if k!='file'}
                         for name,ev in data['eval_sets'].items()}}


def verify_local_data(scratch, dataset, original):
    """Rehash every input when reusing a pilot owned by the other account."""
    folder=scratch/'finetune_data'/dataset
    training=original['ft_train_files']
    files=sorted(folder.glob('*.parquet'))
    check(files and files[-1].name==Path(original['eval_sets']['D1']['file']).name,
          'cross-owner D1 must be the same last parquet file')
    paths=files[:-1]
    check({p.name for p in paths}==set(training),'cross-owner training files differ')
    for path in paths:
        check(file_sha256(path)==training[path.name],f'cross-owner training hash differs: {path}')
    for name,ev in original['eval_sets'].items():
        path=(scratch/'heldout/fineweb-edu-100b/d0.parquet' if name=='D0'
              else folder/Path(ev['file']).name)
        check(file_sha256(path)==ev['sha256'],f'cross-owner {name} hash differs: {path}')


def verify_pool_input_links(output, pool_results, scratch):
    """Use canonical pool results as an output root with read-only input aliases.

    Creating links is a separate, owner-side preparation step. Never replace
    any existing directories or silently accept a link to another dataset.
    """
    check(output.resolve() == pool_results.resolve() and output.is_dir(),
          'pool-backed output must be the canonical pool results directory')
    check(scratch.is_dir() and scratch.resolve() != output.resolve(),
          'pool-backed inputs must reference the existing scratch study root')
    for name in POOL_INPUTS:
        link, source = output/name, scratch/name
        check(source.is_dir() and link.is_symlink() and link.is_dir() and
              link.resolve() == source.resolve(), f'missing or incompatible pool input link: {link}')


def replica_paths(root, experts):
    stage = root/f'finetune_replicated_e{experts}'
    if experts == 8:
        return [stage]
    return [stage, *[root/'base_checkpoints'/f'e{experts}-main-{opt}-s{seed}'
                    for opt, seed in itertools.product(OPTIMIZERS,(43,44))]]


def check_new_replica_paths(roots, experts):
    for root in roots:
        for path in replica_paths(root,experts):
            check(not (path.exists() or path.is_symlink()), f'pre-existing replica output requires review: {path}')


def pool_requirements(required, *, pretraining=False):
    """Move authoritative output storage to pool; avoid counting its mirror twice."""
    # For FT the existing scratch/pool estimates represent the same rich
    # evaluation arrays. For PT the pool estimate is extra metadata overhead.
    return {'SCRATCH':0.0, 'POOL':required['SCRATCH']+(required['POOL'] if pretraining else 0.0)}


def pretrain_data_identity(data):
    """Preserve recorded pretraining and tokenizer provenance across storage tiers."""
    identity = {k:v for k,v in data.items() if k not in ('train_data_dir','val_data_dir','heldout_data_dir')}
    for key in ('val_data_file','heldout_data_file'):
        identity[key] = Path(identity[key]).name
    identity['tokenizer'] = {k:v for k,v in identity['tokenizer'].items() if k!='dir'}
    return identity


EXTERNAL_LABEL = 'ft-replicate-wikitext103-s44'


def external_expected(specs):
    """The exact selected-LR identity grid of the externally owned wave."""
    keys = {(dataset, pre, ft, base, float(lr), horizon, seed)
            for dataset, pre, ft, base, lr, horizons, seeds in specs
            for horizon, seed in itertools.product(horizons, seeds)}
    check(len(keys) == 60 and all(d == 'wikitext103' and b == 44 for d,_,_,b,_,_,_ in keys)
          and {(p,f,t,s) for _,p,f,_,_,t,s in keys} ==
          set(itertools.product(OPTIMIZERS,OPTIMIZERS,(*HORIZONS['wikitext103'],*LONG),SEEDS)),
          'external wave must be exactly the untouched 60 E16 WikiText seed-44 branches')
    return keys


def verify_external_wave(root, specs, manifest):
    """Count only complete authoritative results; fail closed on wrong identities."""
    from scripts.log_finetune_wandb import load_cell, result_paths
    expected = external_expected(specs)
    pins = load_base_manifest(manifest)
    seen = set()
    for path in result_paths([root]):
        cell = load_cell(path, stage='finetune_replicated_e16',base_manifest=pins)
        m = cell.metadata
        key = (m['dataset'],m['pretrain_optimizer'],m['ft_optimizer'],m['pretrain_seed'],
               m['lr'],m['ft_steps'],m['ft_seed'])
        check(key in expected and key not in seen and m['n_experts']==16 and
              cell.summary['result_status']=='completed', f'invalid external result: {path}')
        check(m.get('soft_router_sample_size')==8192 and m.get('soft_router_sample_format')=='logits'
              and m.get('warmup_steps')==8 and m.get('decay_steps')==round(.2*m['ft_steps'])
              and m.get('batch_tokens')==BATCH
              and [p['step'] for p in cell.points]==checkpoint_steps(m['ft_steps'],round(.2*m['ft_steps'])),
              f'external evaluation/schedule differs: {path}')
        seen.add(key)
    return len(seen)


def require_external_untouched(work, local_root):
    check(not (work/EXTERNAL_LABEL).exists(), 'local external-wave submission ledger exists')
    for opt in OPTIMIZERS:
        check(not (local_root/f'e16-main-{opt}-s44'/'wikitext103').exists(),
              'local external-wave output already exists')


class Continuation(Coordinator):
    def __init__(self, args):
        super().__init__(args)
        self.mode = args.mode
        self.prior = args.prior_work_dir.resolve() if args.prior_work_dir else None
        self.long = args.long_work_dir.resolve() if args.long_work_dir else None
        self.barrier = args.pilot_barrier.resolve() if args.pilot_barrier else None
        self.pool_output = getattr(args,'pool_output',False)
        self.pool_results = (Path(os.environ.get('NANOCHAT_POOL_BASE',Path.home()/'orcd/pool/nanochat-optimizer-mismatch'))/'results').resolve()
        self.source_scratch = (Path.home()/'orcd/scratch/public/nanochat-optimizer-mismatch').resolve() if self.pool_output else self.scratch
        check(self.pool_output == (self.scratch==self.pool_results),
              'canonical pool results output requires explicit --pool-output')
        if self.pool_output:
            check(self.mode=='replicate','pool-backed output is for stage2 replication only')
            verify_pool_input_links(self.scratch,self.pool_results,self.source_scratch)
        self.pilot_root = self.scratch/f'finetune_pilot_long_e{self.e}'
        self.replica_root = self.scratch/f'finetune_replicated_e{self.e}'
        self.short_root = self.scratch/f'finetune_pilot_e{self.e}'
        self.manifest = self.selection/'base_manifest.json' if self.e != 8 else None
        self.external_root = getattr(args,'external_wikitext_s44_root',None)
        release = self.work/'external_wikitext_s44.json'
        if self.external_root is not None:
            self.external_root = self.external_root.resolve()
            check(self.mode=='replicate' and self.e==16 and self.external_root!=self.replica_root
                  and self.external_root.name=='finetune_replicated_e16',
                  'external wave is supported only for E16 WikiText seed44 with a distinct canonical root')
            require_external_untouched(self.work,self.replica_root)
            self.frozen(release,dict(version=1,experts=16,dataset='wikitext103',base_seed=44,
                                     owner='ndrugov',root=str(self.external_root),training_pin='19e70f1'))
        else:
            check(not release.exists(),'external wave released; resume must retain external root')
        check(self.checkpoint_retention == 'none' and self.soft_policy ==
              {'capture': True, 'sample_size':8192, 'sample_format':'logits'}, 'continuation retention policy must match approved rich capture')
        identity = dict(mode=self.mode, prior=str(self.prior), long=str(self.long), barrier=str(self.barrier),
                        checkpoint_retention=self.checkpoint_retention, soft_policy=self.soft_policy)
        if self.pool_output:
            identity.update(pool_output=True,source_scratch=str(self.source_scratch),pool_results=str(self.pool_results))
        p = self.work/'continuation.json'
        if p.exists():
            check(load(p) == identity, 'continuation plan changed on resume')
        else:
            store(p, identity)

    def frozen(self, path, value):
        if path.exists():
            check(load(path) == value, f'input changed on resume: {path}')
        else:
            store(path, value)
        return path

    def load_original(self):
        state = load(self.prior/'state.json')
        check(state['phase']=='complete' and state['experts']==self.e,
              'original workflow must be complete for this architecture')
        original_scratch=Path(state['scratch'])
        self.short_root=original_scratch/f'finetune_pilot_e{self.e}'
        pin = load(Path(state['base_manifest']))
        selection = load(Path(state['selection']))
        self.frozen(self.selection/'lr_selection_3b.json',selection)
        pins = load_base_manifest(self.frozen(self.selection/'seed42_manifest.json',pin))
        for opt in OPTIMIZERS:
            choice = selection[opt]; base = resolve_base_pin(f'e{self.e}-main-{opt}-s42', pins)
            check(choice['status']=='selected' and choice['seed']==42 and choice['n_experts']==self.e and
                  choice['full_lr']==base.matrix_lr, 'pretraining LR selection/pin disagreement')
        original = {}
        for dataset in DATASETS:
            original[dataset] = {}
            for horizon in HORIZONS[dataset]:
                a = load(self.prior/'analysis'/f'{dataset}-{horizon}'/'analysis.json')
                selected_rates(a,self.e,dataset,horizon)
                original[dataset][horizon] = a
                self.frozen(self.selection/f'{dataset}-{horizon}.json',a)
            if original_scratch!=self.scratch:
                # Previous authoritative configurations carry the exact input
                # hashes, which remain valid across readable public roots.
                example=Path(original[dataset][HORIZONS[dataset][-1]]['source_runs'][0])
                verify_local_data(self.scratch,dataset,load(example/'config.json')['data'])
        return selection, pin, original

    def run_wave(self, label, generate, required):
        done = self.work/label/'scheduler_complete.json'
        if done.exists():
            return
        self.reserve_storage(required,label)
        self.wave(label,generate)
        self.release_ft_storage(label)
        store(done, {'completed':True})

    def prepare_replica_storage(self):
        """Reject an unexpected run on either storage tier before the first wave."""
        plan = self.selection/'replica_storage.json'
        identity = dict(experts=self.e,output_root=str(self.scratch),source_scratch=str(self.source_scratch),
                        pool_results=str(self.pool_results),pool_output=self.pool_output,
                        planned_outputs=[str(p) for p in replica_paths(self.scratch,self.e)])
        if not plan.exists():
            check_new_replica_paths((self.source_scratch,self.pool_results),self.e)
        elif self.pool_output:
            # Pool-backed runs never write a scratch mirror. An unexpected
            # duplicate on scratch would otherwise mask the canonical registry.
            check_new_replica_paths((self.source_scratch,),self.e)
        self.frozen(plan,identity)

    def ft_wave(self, label, specs, root):
        # Each spec is (dataset, pre, ft, base seed, LR, lengths, FT seeds).
        states = sum(unique_states(horizons)*len(seeds) for _,_,_,_,_,horizons,seeds in specs)
        finals = sum(len(horizons)*len(seeds) for _,_,_,_,_,horizons,seeds in specs)
        requirement = storage_requirements_gb(self.e,0,**self.soft_policy,retention='none',states=states,finals=finals)
        requirement = {tier: value+2.0 for tier,value in requirement.items()}
        if self.pool_output:
            requirement = pool_requirements(requirement)
        def generate(directory):
            names = set()
            for dataset,pre,ft,base_seed,lr,horizons,seeds in specs:
                name, job = render_trial(self.e,dataset,pre,ft,base_seed,lr,horizons,seeds,root,
                                         self.scratch,self.repo,self.manifest)
                check(name not in names,'duplicate job name')
                names.add(name)
                (directory/(name+'.sbatch')).write_text(job)
        self.run_wave(label,generate,requirement)

    def wait_external_wikitext_s44(self, specs):
        require_external_untouched(self.work,self.replica_root)
        while True:
            count = verify_external_wave(self.external_root,specs,self.manifest)
            self.phase('external-wikitext103-s44',jobs={},external_owner='ndrugov',
                       external_root=str(self.external_root),external_completed=count,external_expected=60)
            if count==60:
                return
            time.sleep(self.poll)

    def analyze(self, dataset, horizon, roots, out, bases, source=None):
        args = [*itertools.chain.from_iterable(('--root',r) for r in roots),'--dataset',dataset,'--steps',horizon,
                '--seeds',*SEEDS,'--bases',*bases,'--min-lrs',3,'--out',out]
        if self.manifest is not None: args += ['--base-manifest',self.manifest]
        if source is not None: args += ['--lr-selection',source]
        self.module('scripts.analyze_finetune',args)
        return load(out/'analysis.json')

    def pilot(self):
        selection,pin,original = self.load_original()
        self.frozen(self.manifest,pin)
        rates = initial_rates({d: original[d][HORIZONS[d][-1]] for d in DATASETS},self.e)
        bases = [f'e{self.e}-main-{opt}-s42' for opt in OPTIMIZERS]
        canary_lr = rates['starcoderdata']['adamw','adamw'][2]
        canary_horizons = (*HORIZONS['starcoderdata'], *LONG)
        if 'canary' not in self.state:
            self.ft_wave('ft-long-canary',[('starcoderdata','adamw','adamw',42,canary_lr,canary_horizons,(1,))],self.pilot_root)
            canary = verify_soft_canary(self.pilot_root,self.e,canary_lr,8192,'logits','none',branches=canary_horizons)
            check(canary['unique_npz']==unique_states(canary_horizons),'unexpected physical long canary state count')
            controls = self.check_short_controls('starcoderdata','adamw','adamw',canary_lr,(1,))
            store(self.work/'short_control_canary.json',controls)
            self.phase('long-canary-verified',canary=canary,jobs={})
        for dataset in DATASETS:
            horizons = (*HORIZONS[dataset], *LONG)
            initial = [(dataset,pre,ft,42,lr,horizons,SEEDS) for (pre,ft), grid in rates[dataset].items() for lr in grid]
            self.ft_wave(f'ft-long-{dataset}-initial',initial,self.pilot_root)
            for round_ in range(12):
                plan_file = self.work/f'{dataset}-round-{round_:03d}.json'
                if plan_file.is_file():
                    plan = load(plan_file)
                else:
                    analyses = [(dataset,self.analyze(dataset,t,[self.pilot_root],
                                 self.work/'analysis'/f'{dataset}-{t}',bases)) for t in LONG]
                    extensions = ft_extensions(analyses,selection)
                    plan = [[list(k), factors] for k,factors in sorted(extensions.items())]
                    store(plan_file,plan)
                if not plan: break
                additions = [(dataset,pre,ft,42,selection[ft]['full_lr']*factor,horizons,SEEDS)
                             for (name,pre,ft),factors in plan for factor in factors if name==dataset]
                check(additions,'no progress in LR edge expansion')
                self.ft_wave(f'ft-long-{dataset}-edge-{round_:03d}',additions,self.pilot_root)
            else: raise RuntimeError('long LR bracket extensions did not converge')
            for t in LONG:
                selected_rates(load(self.work/'analysis'/f'{dataset}-{t}'/'analysis.json'),self.e,dataset,t)
            controls = []
            for (pre,ft), grid in rates[dataset].items():
                controls.extend(self.check_short_controls(dataset,pre,ft,grid[-1],SEEDS))
            store(self.work/f'short_controls_{dataset}.json',controls)
            print(f'E={self.e} {dataset}: repeated short controls verified',flush=True)
        self.phase('complete',jobs={},analysis=str(self.work/'analysis'),pilot_root=str(self.pilot_root))

    def check_short_controls(self,dataset,pre,ft,lr,seeds):
        controls = []
        for t,seed in itertools.product(HORIZONS[dataset],seeds):
            rel = Path(f'e{self.e}-main-{pre}-s42')/dataset/f'{ft}-lr{lr:.3g}-s{seed}-T{t}'
            old,new = self.short_root/rel,self.pilot_root/rel
            check_control_configs(load(old/'config.json'),load(new/'config.json'))
            delta = check_control(load(old/'result.json'),load(new/'result.json'))
            controls.append(dict(dataset=dataset,pre=pre,ft=ft,lr=lr,steps=t,seed=seed,delta=delta))
            print(f'E={self.e} repeated control {rel} signed deltas {delta}',flush=True)
        return controls

    def replicate(self):
        paths = load(self.barrier)
        check(set(paths)=={'1','4','16'}, 'replication requires all three completed long pilots')
        states = {e:load(Path(path)) for e,path in paths.items()}
        check(all(s['phase']=='complete' and str(s['experts'])==e and
                  Path(s.get('pilot_root','')).name==f'finetune_pilot_long_e{e}' and
                  Path(s['analysis']).is_dir() for e,s in states.items()),
              'at least one long pilot is incomplete')
        self.frozen(self.selection/'pilot_barrier.json',states)
        self.prepare_replica_storage()
        bases = [f'e{self.e}-main-{opt}-s{seed}' for opt,seed in itertools.product(OPTIMIZERS,(42,43,44))]
        if self.e == 8:
            datasets = ('wikitext103',)
            old = self.source_scratch/'finetune_pilot_long_wikitext103'
            decisions = {'wikitext103':{}}
            for t in LONG:
                out = self.selection/f'wikitext103-{t}'
                path = out/'analysis.json'
                a = load(path) if path.exists() else self.analyze('wikitext103',t,[old],out,[b for b in bases if b.endswith('-s42')])
                selected_rates(a,8,'wikitext103',t)
                decisions['wikitext103'][t] = a
                self.frozen(self.selection/f'wikitext103-{t}-frozen.json',a)
            horizon_map = {d:LONG for d in datasets}
        else:
            selection,pin,decisions = self.load_original()
            status = load(self.long/'state.json')
            check(status['phase']=='complete' and status['experts']==self.e and
                  Path(status['pilot_root']).name==f'finetune_pilot_long_e{self.e}',
                  'long pilot must be complete before replication')
            self.pilot_root=Path(status['pilot_root'])
            datasets = DATASETS
            horizon_map = {d:(*HORIZONS[d], *LONG) for d in datasets}
            for d,t in itertools.product(datasets,LONG):
                a = load(self.long/'analysis'/f'{d}-{t}'/'analysis.json')
                selected_rates(a,self.e,d,t)
                decisions[d][t] = a
                self.frozen(self.selection/f'{d}-{t}.json',a)
            # Reserve based on measured original checkpoint directories with margin.
            previous = sum(sum(f.stat().st_size for f in Path(v['checkpoint_dir']).rglob('*') if f.is_file())
                           for v in pin['bases'].values())
            requirement = {'SCRATCH':2.4*previous/1e9,'POOL':2.0}
            if self.pool_output:
                requirement = pool_requirements(requirement,pretraining=True)
            self.run_wave('base-replicates',lambda directory:self.pretrain_jobs(directory,'main',
                          extra=('--seeds',43,44),selection=self.selection/'lr_selection_3b.json'),
                          requirement)
            additional = completed_base_manifest(selection,self.checkpoints,self.e,seeds=(43,44))
            check(not (pin['bases'].keys() & additional['bases'].keys()),'duplicate base pin')
            for name, base in additional['bases'].items():
                prior = pin['bases'][f"e{self.e}-main-{base['optimizer']}-s42"]
                expected = pretrain_data_identity(load(Path(prior['checkpoint_dir'])/'config.json')['data'])
                actual = pretrain_data_identity(load(Path(base['checkpoint_dir'])/'config.json')['data'])
                check(actual==expected,f'pretraining data/tokenizer identity differs: {name}')
            self.frozen(self.manifest,{'version':1,'bases':{**pin['bases'],**additional['bases']}})
            load_base_manifest(self.manifest)
        for dataset in datasets:
            grouped = group_selected(decisions[dataset],self.e,dataset,horizon_map[dataset])
            for base_seed in (43,44):
                specs = [(dataset,pre,ft,base_seed,lr,horizons,SEEDS) for pre,ft,lr,horizons in grouped]
                if self.external_root is not None and dataset=='wikitext103' and base_seed==44:
                    self.wait_external_wikitext_s44(specs)
                else:
                    self.ft_wave(f'ft-replicate-{dataset}-s{base_seed}',specs,self.replica_root)
            for horizon in horizon_map[dataset]:
                if self.e == 8:
                    seed42_root,source = old,self.selection/f'{dataset}-{horizon}-frozen.json'
                else:
                    seed42_root = self.pilot_root if horizon in LONG else self.short_root
                    source = self.selection/f'{dataset}-{horizon}.json'
                roots = [seed42_root,self.replica_root]
                if self.external_root is not None and dataset=='wikitext103':
                    roots.append(self.external_root)
                self.analyze(dataset,horizon,roots,self.work/'analysis'/f'{dataset}-{horizon}',bases,source)
        self.phase('complete',jobs={},analysis=str(self.work/'analysis'),replica_root=str(self.replica_root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('pilot','replicate'),required=True)
    parser.add_argument('--experts',type=int,choices=(1,4,8,16),required=True)
    parser.add_argument('--work-dir',type=Path,required=True)
    parser.add_argument('--prior-work-dir',type=Path)
    parser.add_argument('--long-work-dir',type=Path)
    parser.add_argument('--pilot-barrier',type=Path,help='JSON mapping 1/4/16 to completed long-pilot state paths')
    parser.add_argument('--scratch-base',type=Path,required=True)
    parser.add_argument('--pool-output',action='store_true',
                        help='stage2 only: --scratch-base is the canonical pool results directory with verified input links')
    parser.add_argument('--external-wikitext-s44-root',type=Path,help='E16 replication only: wait for Nazar-owned untouched WT seed44 wave instead of submitting it')
    parser.add_argument('--poll-seconds',type=int,default=60)
    parser.add_argument('--nice',type=int,default=0)
    parser.set_defaults(checkpoint_retention='none',soft_router_capture=True,soft_router_sample_size=8192,soft_router_sample_format='logits')
    args = parser.parse_args()
    if args.pool_output and args.mode!='replicate':
        parser.error('--pool-output is only supported for stage2 replication')
    if (args.mode=='replicate' and not args.pilot_barrier or
            args.experts==8 and args.mode!='replicate' or args.experts!=8 and (not args.prior_work_dir or
            args.mode=='replicate' and not args.long_work_dir)):
        parser.error('E8 replication only; other E require original workflow and replication requires completed long workflow')
    args.work_dir.mkdir(parents=True,exist_ok=True)
    with (args.work_dir/'coordinator.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        c=Continuation(args)
        try:
            c.pilot() if args.mode=='pilot' else c.replicate()
        except Exception as exc:
            c.phase('blocked',error=str(exc))
            raise


if __name__=='__main__':
    main()
