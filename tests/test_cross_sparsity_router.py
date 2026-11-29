import pytest
from scripts.cross_sparsity_router import (
    aggregate, endpoint_layer, linear, load_metrics, pair_differences,
    select_interpolants, spearman,
)


def test_load_stats_share_checks():
    a = load_metrics([0.75, 0.25])
    assert a["maxvio"] == pytest.approx(0.5)
    assert a["load_cv"] == pytest.approx(0.5)
    assert a["load_gini"] == pytest.approx(0.25)
    assert a["load_tv_uniform"] == pytest.approx(0.25)
    assert load_metrics([1])["load_entropy_norm"] is None
    with pytest.raises(AssertionError):
        load_metrics([0.1, 0.1])


def test_spearman_ties_and_constant():
    rs = [{"x": x, "forgetting": y} for x, y in zip((1, 2, 2, 3), (1, 3, 3, 4))]
    assert spearman(rs, "x") == (4, 1.0)
    assert spearman([{"x": 3, "forgetting": y} for y in range(4)], "x") == (4, None)
    assert spearman(rs[:2], "x") == (2, None)
    assert linear(0.12345678901234567, 0.12345678901234567, 0.177) == 0.12345678901234567
    assert linear(None, 5, 1) == 5
    assert linear(None, 5, 0.5) is None


def test_endpoint_layer_math_and_missing_soft():
    row = {"load": [.75, .25], "flip_rate": .5, "chance_flip_rate": .5,
           "flip_rate_normalized": 1., "tv": .25, "churn": .25, "maxvio": .5,
           "base_maxvio": 0., "tokens": 100,
           "cause_flips": 50, "cause_input_driven": 10, "cause_weight_driven": 20,
           "cause_either": 5, "cause_interaction": 15,
           "rho": [.2, .4], "ft_tokens_per_expert": [25, 75]}
    a = endpoint_layer(row, {"load_d0": [.5,.5]}, {"load":[.25,.75]}, [.75,.25], "D0", 2, 100)
    assert a["maxvio_change"] == pytest.approx(.5)
    assert a["domain_load_overlap"] == pytest.approx(.5)
    assert a["base_domain_load_overlap"] == pytest.approx(.75)
    assert a["flip_cause_weight_driven_share"] == pytest.approx(.4)
    assert a["expert_update_mean"] == pytest.approx(.3)
    assert "soft_entropy_nats" not in a
    with pytest.raises(AssertionError):
        endpoint_layer({**row, "tv": .3}, {"load_d0":[.5,.5]}, {"load":[.25,.75]}, [.75,.25], "D0", 2, 100)


def test_endpoint_interpolants_same_weights_replay_identity():
    fields = {"n_experts":4, "dataset":"starcoderdata", "pretrain_optimizer":"adamw",
              "ft_optimizer":"muon", "base_seed":42,"ft_seed":1,"lr":.01}
    def obj(step, learning, forgetting, route, flip):
        return {"fields": fields, "point":{"step":step, "learning":learning,"forgetting":forgetting,
                                            "F_route":route,"F_fixed":forgetting-route,"reverse_order":route},
                "layers":{ds:[{"layer":i,"flip_rate":flip,"base_maxvio":.17} for i in range(10)]
                          for ds in ("D0","D1")}}
    row = {"left_source_run":"left", "right_source_run":"right", "weight_right":.25,
           "left_horizon":60, "right_horizon":240, "left_checkpoint_step":60, "right_checkpoint_step":240,
           "left_lr":.01, "right_lr":.01,"left_learning":1,"right_learning":2,
           "left_forgetting":.4,"right_forgetting":.8,"target_learning":1.25,"actual_learning":1.25,
           "forgetting":.5,"selection_kind":"interpolated_crossing"}
    layers, points = select_interpolants([row], {"left":obj(60,1,.4,.1,.2),
                                                "right":obj(240,2,.8,.2,.4)})
    assert len(layers)==20 and len(points)==2
    assert points[0]["forgetting"] == .5
    assert points[0]["F_route"] == pytest.approx(.125)
    assert points[0]["F_fixed"] == pytest.approx(.375)
    assert points[0]["flip_rate"] == pytest.approx(.25)
    assert points[0]["base_maxvio"] == .17


def test_pair_differences_preserve_seed_pairing():
    fields = {"dataset":"wikitext103","eval_set":"D0","n_experts":8,"pretrain_optimizer":"muon",
              "base_maxvio":.1,"base_load_cv":.2,"base_domain_load_overlap":.3}
    metrics = ("forgetting","F_route","F_fixed","base_maxvio","base_load_cv","base_domain_load_overlap")
    rows=[]
    for seed in (1,2,3):
        rows.extend([{**fields,"ft_seed":seed,"ft_optimizer":"muon","forgetting":.2,"F_route":.05,"F_fixed":.15},
                     {**fields,"ft_seed":seed,"ft_optimizer":"adamw","forgetting":.2+seed/100,
                      "F_route":.05,"F_fixed":.15+seed/100}])
    pairs=pair_differences(rows,metrics)
    cells=aggregate(pairs,("dataset","eval_set","n_experts","pretrain_optimizer"),metrics)
    assert cells[0]["forgetting"] == pytest.approx(.02)
    assert cells[0]["forgetting_sd"] == pytest.approx(.01)
    assert cells[0]["F_route"] == 0
    assert cells[0]["base_maxvio"] == 0


def test_actual_eligible_endpoint_chooses_minimum_forgetting_not_minimum_horizon():
    from scripts.cross_sparsity_router import actual_eligible_selections
    fields = {"n_experts":4, "dataset":"starcoderdata", "pretrain_optimizer":"adamw",
              "ft_optimizer":"muon", "base_seed":42,"ft_seed":1,"lr":.01}
    def obj(t, learning, forgetting):
        return {"fields":fields,"point":{"step":t,"learning":learning,"forgetting":forgetting}}
    selected = actual_eligible_selections([{**fields,"target_learning":1.0}],
                {"early":obj(60,.9,.1),"middle":obj(240,1.1,.7),"late":obj(960,1.3,.6)})[0]
    assert selected["selection_kind"] == "actual_eligible_vertex"
    assert selected["weight_right"] == 0
    assert selected["actual_learning"] == 1.3
    assert selected["forgetting"] == .6
    assert selected["left_source_run"] == selected["right_source_run"] == "late"
