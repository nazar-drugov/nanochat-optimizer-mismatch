import re
from statistics import mean, stdev

import pytest

from scripts import paper_figures as pf


def test_forgetting_table_layout_values_and_bold_row_minimum():
    """Entries equal the per-run matched minima; bold marks the lower of the two in each block row."""
    runs = {}
    for r in pf.read(pf.ENDPOINTS / "matched_selections.csv"):
        key = (r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"])
        runs.setdefault(key, {}).setdefault(int(r["base_seed"]), []).append(float(r["forgetting"]))
    tex = pf.forgetting_table(pf.read(pf.ENDPOINTS / "matched_cells.csv"))
    rows = [line for line in tex.splitlines() if "scriptsize" in line]
    assert len(rows) == 8
    mismatched_wins = []
    for i, line in enumerate(rows):
        e, pre = pf.EXPERTS[i // 2], list(pf.OPTIMIZERS)[i % 2]
        columns = line.split("&")
        assert len(columns) == 6 and columns[1].strip() == pf.OPTIMIZERS[pre]
        for cell, (d, ft) in zip(columns[2:], [(d, ft) for d in pf.DATASETS for ft in pf.OPTIMIZERS]):
            bases = [mean(v) for v in runs[d, e, pre, ft].values()]
            assert len(bases) == 3
            value, sd = re.findall(r"\d?\.\d{3}", cell)
            assert float(value) == pytest.approx(mean(bases), abs=5.01e-4)
            assert float(sd) == pytest.approx(stdev(bases), abs=5.01e-4)
            other = "muon" if ft == "adamw" else "adamw"
            best = mean(bases) < mean(mean(v) for v in runs[d, e, pre, other].values())
            assert ("textbf" in cell) == best
            if best and ft != pre:
                mismatched_wins.append((d, e, pre))
    assert mismatched_wins == [("wikitext103", 4, "muon")]  # the one reversal in the report


def test_gaps_agree_with_the_table_and_need_all_seeds():
    rows = pf.read(pf.ENDPOINTS / "matched_per_seed.csv")
    gaps = pf.mismatch_gaps(rows)
    cells = {(r["dataset"], r["pretrain_optimizer"], int(r["n_experts"]), r["ft_optimizer"]):
             float(r["mean_forgetting"]) for r in pf.read(pf.ENDPOINTS / "matched_cells.csv")}
    assert len(gaps) == 16
    for (d, pre, e), v in gaps.items():
        other = "muon" if pre == "adamw" else "adamw"
        assert mean(v) == pytest.approx(cells[d, pre, e, other] - cells[d, pre, e, pre])
    with pytest.raises(ValueError, match="three fine-tuning seeds"):
        pf.mismatch_gaps(rows[1:])


def test_correlation_table_has_the_three_agreed_metrics():
    tex = pf.correlation_table(pf.read(pf.ROUTER / "horizon-diagnostics/matched_forgetting_correlations.csv"))
    rows = [line.split("&")[0].strip() for line in tex.splitlines() if "scriptsize" in line]
    assert rows == ["Displacement", "MaxVio", "Load TV"]
    displacement = next(line for line in tex.splitlines() if line.startswith("Displacement"))
    # rho(m, F) for both datasets, then rho(delta m, delta F)
    assert re.findall(r"\b0\.\d\d", displacement) == ["0.54", "0.38", "0.83", "0.66"]


def test_tradeoff_keeps_only_runs_within_one_epoch():
    kept = {d: [t for t in pf.STEPS[d] if t * pf.TOKENS_PER_STEP <= pf.TOKENS_PER_EPOCH[d]] for d in pf.DATASETS}
    assert kept == {"starcoderdata": [60, 240, 960, 1920, 3200], "wikitext103": [60, 240, 720]}
    # Run lengths are not labeled in the figure: the caption can say they increase from left to right.
    series = pf.tradeoff_series(pf.read(pf.ENDPOINTS / "endpoint_summary.csv"))
    for (d, _, _), points in series.items():
        learning = [p[0] for p in points[:len(kept[d])]]
        assert learning == sorted(learning)


def test_matched_wikitext_values_do_not_use_the_omitted_runs():
    for r in pf.read(pf.ENDPOINTS / "matched_selections.csv"):
        if r["dataset"] == "wikitext103":
            assert max(int(r["left_horizon"]), int(r["right_horizon"])) <= 720


def test_target_table_counts_p_values_and_bold_target():
    tex = pf.target_table(pf.read(pf.CLAIMS / "target_sensitivity.csv"))
    rows = [line for line in tex.splitlines() if "/24" in line]
    assert len(rows) == 7
    assert rows[1].startswith(r"\textbf{1.50} & 24/24 & $1\times10^{-7}$") and r"\textbf{0.250} & 21/24" in rows[3]
    assert [pf.p_value(p) for p in (.0226, .307, .0636)] == ["0.023", "0.31", "0.064"]


def test_expert_change_table_stays_within_one_epoch():
    tex = pf.expert_change_table(pf.read(pf.EXPERT_CHANGE / "summary.csv"))
    rows = [line for line in tex.splitlines() if r"\%" in line]
    assert [line.split("&")[1].strip() for line in rows] == ["60", "240", "960", "1,920", "3,200", "60", "240", "720"]


def test_negative_estimates_keep_their_sign():
    assert pf.estimate(-.0112, .0194, 3).startswith("$-$0.011")


def test_all_outputs_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["paper_figures", "--out", str(tmp_path)])
    pf.main()
    figures = ("q1_tradeoff", "appendix_tradeoff_all_lengths", "appendix_gap_by_target", "appendix_replay_by_sparsity",
               "appendix_expert_change", "appendix_learning_by_steps", "q1_forgetting_by_sparsity",
               "q1_mismatch_gap", "q2_router_effects", "q3_replay")
    expected = {f"{n}.{s}" for n in figures for s in ("pdf", "png")}
    expected |= {f"{n}.tex" for n in ("q1_forgetting_table", "q2_router_correlation_table", "appendix_target_table",
                                      "appendix_expert_change_table")}
    assert {f.name for f in tmp_path.iterdir()} == expected
