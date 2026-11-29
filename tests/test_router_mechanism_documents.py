import numpy as np
from scripts.router_mechanism_documents import (
    average_ranks, partial_slopes, fixed_effects, within, permutation_test,
    paired_bootstrap, holm, strata_for_documents,
)


def test_rank_ties_and_holm():
    assert np.array_equal(average_ranks([5,1,5,3]),[2.5,0,2.5,1])
    assert np.allclose(holm([.03,.01,.04]),[.06,.03,.06])
    assert np.isnan(holm([np.nan,.02])[0])


def test_wls_decomposition():
    rng=np.random.default_rng(123)
    x=rng.uniform(size=50); base=rng.normal(size=50); counts=rng.integers(1,15,size=50)
    r=2*x+3*base+1; w=-.5*x+.1*np.log(counts)
    assert np.allclose(partial_slopes(x,np.stack([r+w,r,w]),counts,base),[1.5,2.,-.5])


def test_two_way_weighted_demeaning_and_slope():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(8,20)); counts=np.arange(1,21)
    rx=within(x,counts)
    assert np.allclose(rx.mean(axis=0),0)
    assert np.allclose(np.average(rx,axis=1,weights=counts),0)
    r=2*x+rng.normal(size=(8,1))+rng.normal(size=(1,20))
    w=-.5*x+rng.normal(size=(8,1))+rng.normal(size=(1,20))
    mult=rng.choice([-1,1],size=(100,20))
    slopes=fixed_effects(x,np.stack([r+w,r,w]),counts,mult)
    assert np.allclose(slopes[:,0],[1.5,2.,-.5])
    assert np.allclose(slopes[:,1],slopes[:,0])
    assert np.allclose(slopes[:,2],slopes[:,0])


def test_conditioned_permutation_and_synchronized_profiles():
    r=np.arange(40); x=np.stack([r,r[::-1]])
    y=x.copy()
    strata=np.repeat(np.arange(4),10)
    rho,p=permutation_test(x,y,strata,reps=999)
    assert np.isclose(rho,1) and p<=.01
    assert np.array_equal(strata_for_documents(np.ones(40),r),4+np.repeat(np.arange(4),10))
    assert np.isnan(permutation_test(np.ones((2,40)),y,strata,reps=99)[0])


def test_bootstrap_pairs_weight_by_token_not_document():
    counts=np.array([1,3,2])
    a=np.array([2.,4.,8.]); b=np.array([1.,-2.,2.])
    draws=np.array([[3,0,0],[0,3,0],[0,0,3],[1,1,1]])
    result,boot=paired_bootstrap(np.stack([a,b,a-b]),counts,draws)
    assert np.allclose(result[:,0],[5.,-1/6,31/6])
    assert np.allclose(boot[:,0]-boot[:,1],boot[:,2])


def test_permutation_uses_same_profile_shuffle_for_outcomes():
    from scripts.router_mechanism_documents import permutation_tests
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 24))
    y = rng.normal(size=(3, 24))
    strata = np.repeat(np.arange(4), 6)
    rho, p = permutation_tests(x, [y, -y, np.ones_like(y)], strata, reps=255)
    assert np.allclose(rho[:2], [rho[0], -rho[0]])
    assert p[0] == p[1]
    assert np.isnan(rho[2]) and np.isnan(p[2])


def test_loads_disjoint_router_shards_on_same_document_axis(tmp_path):
    import pytest
    from scripts.router_mechanism_documents import load_router_shards
    identities = dict(doc_rows=np.arange(4), doc_counts=np.array([1, 2, 0, 4]), doc_identity='D0')
    keep = identities['doc_counts'] > 0
    paths = []
    for state, prev in [('a', ''), ('b', 'a')]:
        path = tmp_path / f'{state}.npz'
        np.savez_compressed(path, **identities, state_ids=[state], interval_state_ids=[state],
                            interval_prev_state_ids=[prev], overload_loo=[[.1, .2, .3, .4]],
                            adjacent_flip=[[.0, .8, .3, .2]])
        paths.append(path)
    arguments = dict(idx={'a': 0, 'b': 1, 'c': 2}, keep=keep, doc_rows=identities['doc_rows'],
                     counts=identities['doc_counts'][keep], doc_identity='D0')
    metrics, adjacent = load_router_shards(paths, **arguments)
    assert np.allclose(metrics['overload_loo'][:2], [[.1, .2, .4], [.1, .2, .4]])
    assert np.isnan(metrics['overload_loo'][2]).all()
    assert np.allclose(adjacent[('b', 'a')], [0., .8, .2])
    with pytest.raises(ValueError, match='duplicate physical'):
        load_router_shards([paths[0], *paths], **arguments)
    with pytest.raises(ValueError, match='identity mismatch'):
        load_router_shards(paths, **dict(arguments, doc_identity='D1'))


def test_increment_and_same_step_switch_document_effects():
    from scripts.router_mechanism_documents import adjusted_document_effects, switch_pairs
    import pytest
    rng = np.random.default_rng(17)
    rows = []
    for arm in ('adamw', 'muon'):
        for step, prev in [(30, 0), (60, 30), (90, 60)]:
            prefix = arm[0]
            rows.append(dict(dataset='starcoderdata', n_experts='8', pretrain_optimizer='adamw',
                             base_seed='42', base_model_sha256='base', ft_optimizer=arm,
                             ft_seed='3', steps='960', checkpoint_step=str(step), state_id=f'{prefix}{step}',
                             prev_state_id=f'{prefix}{prev}' if prev else '', prev_step=str(prev),
                             final_data_fingerprint='train-stream'))
    rows += [dict(r, steps='3200') for r in rows]
    idx = {r['state_id']: i for i,r in enumerate(rows[:6])}
    documents = 30
    x = rng.normal(size=(6, documents))
    counts = rng.integers(1, 40, size=documents)
    fixed = 1.8*x + rng.normal(size=(1, documents)) + rng.normal(size=(6, 1))
    replay = .2*x + rng.normal(size=(1, documents)) + rng.normal(size=(6, 1))
    y = np.stack([fixed+replay, replay, fixed, -.1*x])
    results = list(adjusted_document_effects(rows, idx, counts, y, {'disp': x}, {},
                                             rng.choice([-1.,1.], (200,documents))))
    for row in results:
        assert row['slope_per_unit'] == pytest.approx({'F':2., 'R':.2, 'W':1.8, 'R0':-.1}[row['outcome']])
        assert row['n_states'] == {'checkpoint_increment':2,'switch_minus_match':3}[row['comparison']]
    rows[3]['final_data_fingerprint'] = 'other-stream'
    with pytest.raises(ValueError, match='final_data_fingerprint'):
        switch_pairs(rows, idx)
