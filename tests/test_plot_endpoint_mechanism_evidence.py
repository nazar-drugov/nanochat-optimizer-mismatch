import numpy as np
import pytest

from scripts.plot_endpoint_mechanism_evidence import (
    actual_endpoints, actual_summary, bootstrap_replay_shares, check_canonical_endpoints,
    layer_correlations,
)


def test_layer_correlations_exclude_dense_and_use_one_cell_per_layer():
    rows = [dict(dataset="starcoderdata", n_experts=str(e), pretrain_optimizer=pre,
                 ft_optimizer=ft, layer=str(layer), forgetting=f, flip_rate=f/10,
                 maxvio=-f, tv=f/5)
            for layer in (0,1) for e in (4,8,16) for pre in ("adamw","muon")
            for ft in ("adamw","muon") for f in (e+.1*(pre=="muon")+.2*(ft=="muon"),)]
    rows += [dict(row,n_experts="1",forgetting=1e6,flip_rate=0.,maxvio=0.,tv=0.)
             for row in rows if row["n_experts"]=="4"]
    fits=list(layer_correlations(rows))
    assert len(fits)==6
    for row in fits:
        assert row["n_cells"]==12
        assert row["spearman"]==pytest.approx(-1. if row["metric"]=="maxvio" else 1.)
    with pytest.raises(ValueError,match="Duplicate"):
        list(layer_correlations([*rows,rows[0]]))


def test_bootstrap_share_uses_joint_token_weighted_signed_replay():
    counts=np.array([1,5,10])
    f=np.array([.2,.5,.8])
    draws=np.stack([[f,.25*f],[f,-.5*f],[f,np.zeros_like(f)],[-f,-f]])
    results=bootstrap_replay_shares(draws,counts,reps=300)
    for row,ratio in zip(results[:3],(.25,-.5,0.)):
        assert row["R_over_F"]==pytest.approx(ratio)
        assert row["share_lo"]==pytest.approx(ratio)
        assert row["share_hi"]==pytest.approx(ratio)
        assert row["forgetting"]==pytest.approx(np.average(f,weights=counts))
    assert np.isnan(results[-1]["R_over_F"])


def test_actual_replay_summary_treats_ft_replicates_as_nested():
    rows=[]
    for base,means in [("42",.1),("43",.2),("44",.3)]:
        for seed,offset in [("1",-.02),("2",0),("3",.02)]:
            r=means+offset
            rows.append(dict(dataset="starcoderdata",n_experts="8",pretrain_optimizer="muon",
                             ft_optimizer="adamw",steps="3200",base_seed=base,ft_seed=seed,
                             forgetting=.5,F_route=r,F_fixed=.5-r,reverse_order=r,learning=1.8))
    summary,=actual_summary(rows)
    assert summary["n_bases"]==3
    assert summary["F_route"]==pytest.approx(.2)
    assert summary["F_route_sd"]==pytest.approx(.1)
    assert summary["R_over_F"]==pytest.approx(.4)
    single,=actual_summary(rows[:3])
    assert single["spread_unit"]=="FT seeds conditional on base"
    assert single["F_route_sd"]==pytest.approx(.02)


def test_actual_endpoint_join_rejects_duplicates_and_nonadditive_replay():
    row=dict(dataset="starcoderdata",n_experts="4",pretrain_optimizer="adamw",ft_optimizer="adamw",
             base_seed="42",ft_seed="1",steps="3200",forgetting=".5",F_route="-.2",F_fixed=".7",
             reverse_order=".1",learning="1.8",lr=".001",source_run="path",scope="extension")
    assert len(actual_endpoints({"path":row},[]))==1
    with pytest.raises(ValueError,match="Duplicate"):
        actual_endpoints({"path":row},[row])
    with pytest.raises(ValueError,match="decomposition"):
        actual_endpoints({"path":dict(row,F_fixed=".6")},[])


def test_extension_datasets_reconcile_exactly_with_canonical_endpoints():
    common=dict(n_experts="4",pretrain_optimizer="adamw",ft_optimizer="muon",
                ft_seed="1",steps="3200",forgetting=".5",F_route="-.2",F_fixed=".7",
                reverse_order=".1",learning="1.8",lr=".001",scope="extension")
    sc=dict(common,source_run="sc")
    wt=dict(common,source_run="wt")
    records=actual_endpoints({},[sc],[wt])
    canonical=[dict(sc,dataset="starcoderdata",base_seed="42"),
               dict(wt,dataset="wikitext103",base_seed="42")]
    check_canonical_endpoints(records,canonical)
    assert len(records)==2
    with pytest.raises(ValueError,match="source paths"):
        check_canonical_endpoints(records,canonical[:1])
    with pytest.raises(ValueError,match="identity"):
        check_canonical_endpoints(records,[canonical[0],dict(canonical[1],dataset="starcoderdata")])
    with pytest.raises(ValueError,match="tradeoff"):
        check_canonical_endpoints(records,[canonical[0],dict(canonical[1],learning="0")])
    with pytest.raises(ValueError,match="dataset or base"):
        actual_endpoints({},[dict(sc,dataset="wikitext103")])
    with pytest.raises(ValueError,match="Dense"):
        actual_endpoints({},[dict(sc,n_experts="1")])
