import numpy as np
import pytest

from scripts.router_mechanism_threshold_bootstrap import (
    aggregate, candidates, evaluate, resample_archive, threshold_samples,
)


def test_endpoint_minimum_includes_descending_crossing_and_eligible_vertex():
    horizon = (60, 240, 960)
    learning = np.array([[.8, 1.2, .9], [.8, 1.2, 1.3], [.7, .9, 1.], [1.2, 1.3, 1.4]])
    forgetting = np.array([[.2, .8, .1], [.7, .7, .3], [.1, .2, .3], [.1, .2, .3]])
    selected = candidates(learning, forgetting, horizon, 1.1)
    left, right, weight, support = selected
    assert support.tolist() == [True, True, False, False]
    assert (left[0], right[0], weight[0]) == pytest.approx((1, 2, 1/3))
    assert (left[1], right[1], weight[1]) == (2, 2, 0)
    assert evaluate(forgetting, selected)[:2] == pytest.approx([.8*2/3+.1/3, .3])
    assert np.isnan(evaluate(forgetting, selected)[2:]).all()


def test_joint_reselection_and_fixed_horizon_bootstrap_share_R_W_choice():
    lr = np.array([[.8, 1.5, 1.7], [.7, 1.4, 1.6], [.8, 1.1, 1.4], [.8, 1.4, 1.7]])
    f = np.array([[.2, .7, .9], [.3, .7, .8], [.1, .4, .6], [.15, .6, .5]])
    replay = -.25*f
    results = threshold_samples([dict(dataset='starcoderdata')], dict(L=lr, F=f, R=replay, W=f-replay), 1.5)
    fixed, fixed_l, joint = results
    assert fixed["support"].tolist() == fixed_l["support"].tolist() == [True]*3
    assert joint["support"].tolist() == [True, False, True]
    assert joint["reselected"].tolist()[0]
    assert not fixed["reselected"].any()
    assert fixed["sampled"]["F"][0] == pytest.approx(.7)
    assert joint["sampled"]["F"][0] == pytest.approx(.75)
    for row in results:
        sample = row["sampled"]
        assert np.allclose(sample["F"], sample["R"] + sample["W"], equal_nan=True)


def test_bootstrap_uses_same_draws_and_ignores_documents_with_no_scored_tokens(tmp_path):
    archive = tmp_path/'docs.npz'
    counts = np.array([1,0,3,5])
    sample = np.array([1.,10.,2.,3.])
    np.savez_compressed(archive, state_ids=['a','b'], doc_counts=counts, F=[sample,sample+1])
    rows = [dict(state_id=ident, forgetting=np.average(values,weights=counts))
            for ident, values in [('a', sample), ('b', sample+1)]]
    values, n = resample_archive(archive, rows, ('F',), np.random.default_rng(4), 20)
    assert n == 3
    assert np.allclose(values["F"][:, 1] - values["F"][:, 0], 1)


def test_paired_aggregate_requires_every_seed_per_draw():
    rows = []
    for optimizer in ('adamw','muon'):
        for seed in ('1','2','3'):
            empirical = .4 if optimizer == 'adamw' else .6
            draw = np.array([empirical, empirical + .1, np.nan if seed == '2' else empirical])
            rows.append(dict(dataset='starcoderdata',n_experts='4',pretrain_optimizer='adamw',
                             ft_optimizer=optimizer,base_seed='42',ft_seed=seed,target=1.5,
                             mode='joint_reselect_LF',truth={'F':empirical,'R':0.,'W':empirical},
                             sampled={'F':draw,'W':draw,'R':draw*0}))
    cells, pairs = aggregate(rows)
    f = next(row for row in pairs if row['metric'] == 'F')
    assert f['observed'] == f['lo'] == f['hi'] == pytest.approx(.2)
    assert f['support_fraction'] == pytest.approx(2/3)
    assert len(cells) == 6
