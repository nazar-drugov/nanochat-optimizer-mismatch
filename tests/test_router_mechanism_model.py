import csv
import math

import numpy as np
import pytest

from scripts import router_mechanism_model as model


def state(step, learning, forgetting, *, run="a", ft_optimizer="adamw", ft_seed=1,
          base_seed=42, horizon=60, previous=0, previous_id="", state_id=None,
          maxvio=.2, lr=.002):
    row = dict(dataset="starcoderdata", n_experts=4, pretrain_optimizer="adamw",
               ft_optimizer=ft_optimizer, base_model_sha256=f"pin-{base_seed}",
               base_seed=base_seed, ft_seed=ft_seed, steps=horizon, lr=lr, run_id=run,
               state_id=state_id or f"{run}-{step}", checkpoint_step=step, prev_step=previous,
               prev_state_id=previous_id, interval_phase="constant", phase="constant",
               applied_lr=lr, tokens=step*64, learning=learning, forgetting=forgetting,
               F_route=.2*forgetting, F_fixed=.8*forgetting, reverse_order=-.1*forgetting,
               d0_flip_rate=step/80, d1_flip_rate=step/100, d0_tv=step/500, d1_tv=step/400,
               d0_maxvio=maxvio, d1_maxvio=.15, d0_base_maxvio=.4, d1_base_maxvio=.15)
    return model.normalize(row)


def test_intervals_use_physical_pairs_and_genuine_initial_baseline():
    states = [state(30, .8, .2, state_id="shared"),
              state(60, .9, .29, previous=30, previous_id="shared"),
              state(30, .8, .2, run="b", horizon=240, state_id="shared"),
              state(60, .9, .29, run="b", horizon=240, previous=30,
                    previous_id="shared", state_id="a-60"),
              state(60, .9, .29, run="c", horizon=480)]
    routes = [dict(state_id="a-60", prev_state_id="shared", eval_set="D0", adjacent_flip_fraction=.13),
              dict(state_id="shared", prev_state_id="", eval_set="D0", adjacent_flip_fraction=.37)]
    rows = list(model.training_intervals(states, routes))
    assert len(rows) == 5 and len(model.deduplicate_intervals(rows)) == 3
    assert rows[0]["prev_step"] == 0
    assert rows[0]["delta_d0_maxvio"] == pytest.approx(-.2)
    assert rows[1]["delta_forgetting"] == pytest.approx(.09)
    assert rows[1]["rate_forgetting"] == pytest.approx(.09/30)
    assert rows[1]["d0_adjacent_flip"] == pytest.approx(.13)
    assert math.isnan(rows[1]["d1_adjacent_flip"])


def test_interval_refuses_misaligned_previous_state():
    states = [state(30, .8, .2), state(60, .9, .3, previous=30, previous_id="foreign")]
    with pytest.raises(ValueError, match="Saved predecessor differs"):
        list(model.training_intervals(states, []))


def test_first_upward_crossing_and_endpoint_minimum_are_distinct():
    points = [state(10, .6, .4), state(20, 1.2, .7), state(30, .8, .4), state(60, 1.3, .5)]
    first = model.extrema(points, 1., "checkpoint_step")
    assert model.blend(first, "forgetting") == pytest.approx(.6)
    assert model.blend(first, "checkpoint_step") == pytest.approx(50/3)
    best = model.extrema(points, 1., "checkpoint_step", minimize=True)
    assert best[:2] == (points[2], points[3])
    assert model.blend(best, "forgetting") == pytest.approx(.44)
    assert model.extrema(points, 1.5, "checkpoint_step", minimize=True) is None
    assert model.extrema(points, .5, "checkpoint_step", minimize=True) is None
    assert model.extrema(points, .5, "checkpoint_step") is None
    assert model.extrema(points, 1.2, "checkpoint_step") == (points[1], points[1], 0.)


def test_minimum_can_be_a_vertex_above_target_and_exact_sensitivity_is_distinct():
    points = [state(10, .9, .5), state(20, 1.2, .5), state(50, 1.4, .2)]
    best = model.extrema(points, 1., "checkpoint_step", minimize=True)
    assert model.blend(best, "forgetting") == .2
    assert model.blend(best, "learning") == 1.4
    assert model.blend(model.exact_learning_minimum(points, 1.), "forgetting") == .5


def test_fwl_slopes_share_sample_and_sum_to_total():
    rng = np.random.default_rng(19)
    rows = []
    for run in range(3):
        for step in range(10):
            route = rng.normal()
            learning = rng.normal()
            y_route = 2*route + .1*learning + run + .5*step
            y_fixed = -3*route + .4*learning + .1*run + .2*step
            rows.append(dict(run_id=run, checkpoint_step=step, delta_learning=learning,
                             x=route, delta_forgetting=y_route+y_fixed,
                             delta_F_route=y_route, delta_F_fixed=y_fixed))
    rows[0]["delta_F_route"] = math.nan
    diagnostics, slopes = model.estimate(rows, ["x"], ["delta_learning"],
                                         [("run_id",), ("checkpoint_step",)])
    assert diagnostics["n_intervals"] == 29
    assert diagnostics["status"] == "ok"
    assert diagnostics["partial_r2"] == pytest.approx(1.)
    assert slopes["x"] == pytest.approx(dict(forgetting=-1., F_route=2., F_fixed=-3.))
    for row in rows:
        row["x"] = row["delta_learning"]
    diagnostics, slopes = model.estimate(rows, ["x"], ["delta_learning"], [("run_id",)])
    assert diagnostics["status"] == "no_predictor_variation_after_controls"
    assert not slopes


def test_paired_switch_preserves_ft_seed_and_base_identity():
    states = [
        state(60, 1.2, .5), state(60, 1.1, .7, run="b", ft_optimizer="muon"),
        state(60, 1.2, .7, run="c", ft_seed=2),
        state(60, 1.2, 1.1, run="d", ft_optimizer="muon", ft_seed=3),
        state(60, 1.2, .8, run="e", ft_optimizer="muon", base_seed=43),
    ]
    pairs = list(model.paired_switch(states, ("steps", "checkpoint_step")))
    assert len(pairs) == 1
    assert pairs[0]["delta_learning"] == pytest.approx(-.1)
    assert pairs[0]["delta_forgetting"] == pytest.approx(.2)
    assert pairs[0]["delta_forgetting"] == pytest.approx(pairs[0]["delta_F_route"]+pairs[0]["delta_F_fixed"])
    states[1]["tokens"] += 1
    with pytest.raises(ValueError, match="disagrees on tokens"):
        list(model.paired_switch(states, ("steps", "checkpoint_step")))


def test_seed_blocks_ignore_incomplete_ft_replications_and_report_discrete_p():
    rows = [dict(group="g", base_seed=base, ft_seed=seed, metric=.1*seed)
            for base in (42, 43, 44) for seed in (1, 2, 3)]
    report, = model.seed_summaries(rows, ("group",), ("metric",))
    assert report["n_bases"] == report["positive_bases"] == 3
    assert report["mean"] == pytest.approx(.2)
    assert report["p_two_sided_sign"] == .25
    incomplete, = model.seed_summaries(rows[1:], ("group",), ("metric",))
    assert incomplete["n_bases"] == 2
    assert incomplete["p_two_sided_sign"] == .5


def test_horizon_grid_does_not_pair_across_lr_or_seed():
    endpoints = [state(step, 1.2, steps_f, run=f"{step}-{lr}", horizon=step, lr=lr)
                 for step, lr, steps_f in [(60, .001, .1), (240, .002, .3), (720, .001, .45)]]
    same_lr, = model.horizon_pairs(endpoints, "same_lr_grid")
    assert same_lr["lower_steps"] == 60 and same_lr["upper_steps"] == 720
    assert same_lr["same_lr"]
    optimized = list(model.horizon_pairs(endpoints, "selected_lr"))
    assert [(row["lower_steps"], row["upper_steps"]) for row in optimized] == [(60, 240), (240, 720)]
    assert not any(row["same_lr"] for row in optimized)


def test_model_tables_round_trip_with_missing_d1_intervals(tmp_path):
    rows = []
    for horizon in (60, 240, 960):
        for optimizer in ("adamw", "muon"):
            for seed in (1, 2, 3):
                run = f"{horizon}-{optimizer}-{seed}"
                previous = 0
                for step, progress in [(30, .6), (60, 1.1), (horizon, 1.6)]:
                    if step <= previous:
                        continue
                    row = state(step, progress, .35*progress*(1 + .04*seed), ft_optimizer=optimizer,
                                ft_seed=seed, run=run, horizon=horizon, previous=previous,
                                previous_id=f"{run}-{previous}" if previous else "")
                    rows.append(row)
                    previous = step
    tables = model.prepare_model_tables(rows, [], [])
    assert len(tables["mismatch_steps"]) == 24
    assert all(math.isnan(row["d1_adjacent_flip"]) for row in tables["intervals"])
    assert any(row["supported"] for row in tables["mismatch_minimum_forgetting"])
    output = tmp_path / "steps.csv"
    model.write_csv(output, tables["mismatch_steps"])
    with output.open() as handle:
        parsed = list(csv.DictReader(handle))
    assert len(parsed) == len(tables["mismatch_steps"])
    assert parsed[0]["delta_d1_adjacent_flip"] == ""


def test_figures_written_from_saved_state_tables(tmp_path):
    states = [state(t, learning, .2*learning, run=str(ft_seed), ft_seed=ft_seed,
                    horizon=960, previous=prev, previous_id=f"{ft_seed}-{prev}" if prev else "")
              for ft_seed in (1, 2, 3) for t, prev, learning in [(30, 0, .5), (960, 30, 1.2)]]
    tables = model.prepare_model_tables(states, [], [])
    model.plot_tables(states, tables, tmp_path)
    for stem in ("trajectories", "paired_learning", "endpoints"):
        assert (tmp_path / f"{stem}_starcoderdata.png").stat().st_size > 1000


def test_provisional_cache_keeps_short_endpoint_separate_from_complete_trajectory(monkeypatch):
    from scripts import router_mechanism_provisional as adapter

    def point(step):
        return dict(point=dict(step=step, learning=.1, forgetting=.2, F_route=.05,
                               F_fixed=.15, reverse_order=.02, tokens=64*step))

    paths = {"long": tuple(range(1, 12)) + (960,), "short": (240,)}
    raw = [dict(path=path, measurements=[point(step) for step in times])
           for path, times in paths.items()]
    selected = [dict(source_run=path, steps=max(times), lr=.001, dataset="starcoderdata")
                for path, times in paths.items()]
    saved = [dict(source_run="long", checkpoint_step=step, eval_set=split, flip_rate=.2)
             for step in paths["long"] for split in ("D0", "D1")]
    endpoints = {"short": {"layers": {split: [dict(layer=layer, flip_rate=flip) for layer in range(10)]
                                      for split, flip in (("D0", .1), ("D1", .2))}}}
    monkeypatch.setattr(adapter, "reduce_saved", lambda *_: (None, saved, endpoints, None))
    *full, endpoint = adapter.fallback_states(raw, selected)
    assert len(full) == 12
    assert full[0]["prev_step"] == 0 and full[0]["prev_state_id"] == ""
    assert full[1]["prev_state_id"] == full[0]["state_id"]
    assert full[-1]["interval_phase"] == "mixed"
    assert endpoint["prev_step"] == endpoint["prev_state_id"] == ""
    assert endpoint["d0_flip_rate"] == .1
    assert (endpoint["F_route"], endpoint["F_fixed"]) == (.05, .15)
