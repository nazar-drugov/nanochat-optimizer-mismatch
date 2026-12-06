import re
from statistics import mean, stdev

import pytest

from scripts import paper_figures as pf


def test_forgetting_table_layout_values_and_bold_diagonal():
    """Every entry must equal the per-run matched minima, with bold exactly on matched optimizers."""
    runs = {}
    for r in pf.read(pf.ENDPOINTS / "matched_selections.csv"):
        key = (r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"])
        runs.setdefault(key, {}).setdefault(int(r["base_seed"]), []).append(float(r["forgetting"]))
    tex = pf.forgetting_table(pf.read(pf.ENDPOINTS / "matched_cells.csv"))
    rows = [line for line in tex.splitlines() if "scriptsize" in line]
    assert len(rows) == 8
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
            assert ("textbf" in cell) == (pre == ft)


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
    assert "0.83" in tex and "0.66" in tex  # displacement versus the mismatch gap


def test_negative_estimates_keep_their_sign():
    assert pf.estimate(-.0112, .0194, 3).startswith("$-$0.011")


def test_all_outputs_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["paper_figures", "--out", str(tmp_path)])
    pf.main()
    figures = ("q1_tradeoff", "q1_mismatch_gap", "q2_router_effects", "q3_replay")
    expected = {f"{n}.{s}" for n in figures for s in ("pdf", "png")}
    expected |= {"q1_forgetting_table.tex", "q2_router_correlation_table.tex"}
    assert {f.name for f in tmp_path.iterdir()} == expected
