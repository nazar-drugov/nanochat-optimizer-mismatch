import math

import numpy as np
import pytest

from scripts.router_mechanism_adjacent_summary import build_summary, supported_intervals
from scripts.router_mechanism_model import normalize


def test_summary_preserves_original_scope_and_independent_long_base_effects():
    selected, routes = [], []
    rng = np.random.default_rng(39114)
    for horizon, bases in [(960, (42, 43, 44)), (3200, (42, 43, 44))]:
        for base in bases:
            for ft_seed in (1, 2, 3):
                run = f"{horizon}-{base}-{ft_seed}"
                f = learning = 0.
                previous, previous_state = 0, ""
                for step in (2, 4, 8, 16, 32, 64, horizon):
                    state = f"{run}-{step}"
                    flip = rng.uniform(.03, .25)
                    progress = rng.uniform(.01, .15)
                    f += .8 * flip + progress / 4
                    learning += progress
                    selected.append(normalize(dict(
                        dataset="starcoderdata", n_experts=8, pretrain_optimizer="adamw",
                        ft_optimizer="muon", base_seed=base, ft_seed=ft_seed,
                        run_id=run, state_id=state, prev_state_id=previous_state, prev_step=previous,
                        base_model_sha256=f"pin-{base}", checkpoint_step=step, steps=horizon,
                        lr=.01, applied_lr=.01, phase="constant", interval_phase="constant",
                        forgetting=f, learning=learning, F_route=f/8, F_fixed=f*7/8,
                        reverse_order=f/16, d0_maxvio=rng.uniform(0., 1.),
                    )))
                    routes.append(dict(state_id=state, prev_state_id=previous_state, eval_set="D0",
                                       adjacent_flip_fraction=flip))
                    previous, previous_state = step, state
    results = build_summary(selected, routes)
    assert {row["base_seed"] for row in results["original_horizon_slopes"]} == {42}
    signs = next(row for row in results["e8_long_base_signs"]
                 if row["model"] == "adjacent_flip" and row["lag"] == 0
                 and row["phase_filter"] == "all_with_transition_labels"
                 and row["outcome"] == "forgetting_per_0_1")
    assert signs["n_bases"] == signs["positive_bases"] == 3
    assert signs["p_two_sided_sign"] == .25
    for base in (42, 43, 44):
        assert signs[f"base_{base}_slope_per_0_1"] == pytest.approx(.08)
    assert {row["status"] for row in results["coverage"] if row["eval_set"] == "D1"} == {"unavailable"}
    original = next(row for row in results["original_horizon_heldout"] if row["model"] == "adjacent_flip")
    assert original["n_improved"] == original["n_defined"] == 3


def test_dense_adjacent_routing_must_be_exact_zero_for_available_routes():
    row = dict(dataset="starcoderdata", n_experts=1, pretrain_optimizer="adamw",
               ft_optimizer="muon", steps=960, base_seed=42, state_id="x", prev_state_id="y",
               d0_adjacent_flip=0., d1_adjacent_flip=math.nan)
    measured, unavailable = supported_intervals([row, dict(row)])
    assert measured["status"] == "structural_zero" and measured["n_physical_intervals"] == 1
    assert unavailable["status"] == "unavailable"
    with pytest.raises(ValueError, match="Dense control"):
        list(supported_intervals([dict(row, d0_adjacent_flip=.01)]))
