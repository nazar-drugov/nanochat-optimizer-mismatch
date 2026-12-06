import csv
from statistics import mean

import pytest

from scripts import plot_replay_by_steps as rbs


def grid(route=lambda key: .1, forgetting=lambda key: 1.):
    rows = []
    for d, lengths in rbs.STEPS.items():
        for e in (1, *rbs.EXPERTS):
            for p in rbs.PAIRS:
                for b in rbs.BASES:
                    for t in lengths:
                        key = (d, e, *p, b, t)
                        rows.append(dict(dataset=d, n_experts=e, pretrain_optimizer=p[0], ft_optimizer=p[1],
                                         base_seed=b, horizon=t, forgetting=forgetting(key),
                                         F_route=route(key), learning=1.))
    return rows


def test_summary_signs_and_counts():
    # Switching doubles the share for Muon-pretrained models only; one base is harmed at 3,200 steps.
    def route(key):
        _, e, pre, ft, b, t = key
        if (e, pre, ft, b, t) == (8, "muon", "adamw", 43, 3200):
            return -1.
        return .2 if (pre, ft) == ("muon", "adamw") else .1
    for r in rbs.summary(rbs.load(grid(route))):
        harmed = r["steps"] == 3200
        assert r["n"] == 36 and r["positive_R"] == 36 - harmed
        assert r["adamw_switch_n"] == 9 and r["adamw_switch_median_chi1"] == 0 and r["adamw_switch_positive"] == 0
        assert r["muon_switch_median_chi1"] == pytest.approx(.1) and r["muon_switch_positive"] == 9 - harmed


def test_load_rejects_missing_and_undefined_shares():
    with pytest.raises(ValueError, match="cover"):
        rbs.load(grid()[:-1])
    with pytest.raises(ValueError, match="undefined"):
        rbs.load(grid(forgetting=lambda key: 0.))


def test_matches_saved_contrasts_and_document_level_replay():
    with open(rbs.ROOT / "horizon-diagnostics/horizon_base_means.csv", newline="") as f:
        cells = rbs.load(csv.DictReader(f))
    got = {(r["dataset"], r["steps"]): r for r in rbs.summary(cells)}
    contrasts = {}
    with open(rbs.ROOT / "horizon-diagnostics/paired_contrasts.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["metric"] == "chi1" and r["horizon"] != "matched_learning" and r["n_experts"] != "1":
                contrasts.setdefault((r["dataset"], int(r["horizon"]), r["pretrain_optimizer"]), []).append(
                    float(r["mean"]))
    assert len(contrasts) == 20
    for (d, t, pre), v in contrasts.items():
        assert len(v) == 3 and got[d, t][f"{pre}_switch_mean_chi1"] == pytest.approx(mean(v))
    # The per-document replay analysis reached the same R and F independently.
    checked = 0
    with open(rbs.ROOT / "documents-model/document_replay_trajectory.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["comparison"] == "cell" and r["steps"] == r["checkpoint_step"] and r["n_experts"] != "1":
                v = cells[r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"],
                          int(r["base_seed"]), int(r["steps"])]
                assert v["R"] == pytest.approx(float(r["R_mean"]), abs=1e-5)
                assert v["F"] == pytest.approx(float(r["F_mean"]), abs=1e-5)
                checked += 1
    assert checked == 360


def test_figures_are_written(tmp_path):
    cells = rbs.load(grid())
    rbs.plot(cells, "starcoderdata", "chi1", tmp_path)
    rbs.plot(cells, "wikitext103", "R", tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 2
