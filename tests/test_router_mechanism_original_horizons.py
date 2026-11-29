import itertools

import numpy as np
import pytest

from scripts.router_mechanism_original_horizons import (HORIZONS, OPTIMIZERS, original_endpoints, plotted_values,
                                                        summarize_switches, terminal_histograms)


def test_endpoint_cohort_keeps_only_original_measured_full_horizon_cells():
    dataset = "starcoderdata"
    cells = itertools.product(HORIZONS[dataset], OPTIMIZERS, OPTIMIZERS, ("1", "2", "3"))
    rows = [{"dataset": dataset, "n_experts": "4", "steps": str(horizon), "base_seed": "42",
             "cohort": "common_seed42", "checkpoint_step": str(horizon), "prev_step": str(int(.9*horizon)),
             "state_id": f"ckpt-{i}", "prev_state_id": f"prior-{i}", "pretrain_optimizer": pre,
             "ft_optimizer": ft, "ft_seed": seed} for i, (horizon, pre, ft, seed) in enumerate(cells)]
    earlier = dict(rows[0], checkpoint_step="2")
    extension = dict(rows[0], steps="3200", checkpoint_step="3200", cohort="e8_additional")
    assert original_endpoints([*rows, earlier, extension]) == rows
    with pytest.raises(ValueError, match="incomplete common endpoint cohort"):
        original_endpoints(rows[:-1])


def test_terminal_token_fractions_count_positions_once_and_ignore_other_intervals():
    key = {"state_id": "x", "prev_state_id": "w", "eval_set": "D0"}
    hist = [{**key, "kind": kind, "changed_layers": str(k), "token_count": str(count)}
            for kind, counts in (("adjacent_flip", [5, 3, 2]), ("return_to_base", [8, 2, 0]))
            for k, count in enumerate(counts)]
    earlier = [{**r, "prev_state_id": "v", "token_count": "99"} for r in hist]
    summary = terminal_histograms(earlier+hist, {("x", "w", "D0"): 10})
    assert summary["x", "w", "D0"] == {"adjacent_any_layer_fraction": .5, "return_to_base_any_layer_fraction": .2}
    with pytest.raises(ValueError, match="terminal return_to_base histogram is incomplete"):
        terminal_histograms(hist[:-2], {("x", "w", "D0"): 10})


def test_switches_pair_seed_and_report_exact_signs_missing_geometry_and_stream_errors():
    key = {"dataset": "wikitext103", "n_experts": "8", "steps": "720", "eval_set": "D1",
           "pretrain_optimizer": "muon", "base_model_sha256": "base", "prev_step": "648",
           "interval_steps": "72", "phase": "decay", "tokens": "720000", "train_data_sha256": "data",
           "n_tokens_eval": 999}
    rows = [{**key, "ft_optimizer": ft, "ft_seed": str(seed), "final_data_fingerprint": f"stream-{seed}",
             "ft_expert_load_cv": .125 + (delta if ft == "adamw" else 0)}
            for seed, delta in enumerate((.25, -.125, 0), start=1) for ft in OPTIMIZERS]
    summary = {r["metric"]: r for r in summarize_switches(rows)}
    assert [summary["ft_expert_load_cv"][k] for k in ("positive_seeds", "negative_seeds", "zero_seeds")] == [1, 1, 1]
    assert summary["ft_expert_load_cv"]["mean_switch_minus_match"] == pytest.approx(1/24)
    assert summary["expert_macro_retention"]["n_available_pairs"] == 0
    assert summary["expert_macro_retention"]["mean_switch_minus_match"] is None
    with pytest.raises(ValueError, match="changes terminal interval or training"):
        summarize_switches([dict(rows[0], final_data_fingerprint="wrong"), *rows[1:]])


def test_figure_balances_arms_and_uses_ft_seed_sd():
    key = {"dataset": "starcoderdata", "n_experts": "4", "steps": "960", "eval_set": "D0"}
    rows = [{**key, "ft_seed": str(seed), "adjacent_any_layer_fraction": seed/10+arm/20} for seed in (1, 2, 3) for arm in range(4)]
    metrics = plotted_values(rows, "adjacent_any_layer_fraction")
    assert metrics["starcoderdata", "4", "960", "D0"] == pytest.approx((.275, .1))
    assert plotted_values([dict(rows[0], adjacent_any_layer_fraction=np.nan), *rows[1:]], "adjacent_any_layer_fraction") == {}
