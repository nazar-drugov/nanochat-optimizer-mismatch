import csv
import gzip
import hashlib
import json

import numpy as np
import pytest
import torch

from scripts import router_mechanism_tokens as tokens
from scripts.router_mechanism_tokens import (coflip_fraction, doc_expert_counts, link_states, overload_exposure,
                                             reduce_routes, route_events, sample_probs, transition_counts)
from scripts.router_mechanism_route_shards import combine, trajectory_correlation


def test_transition_and_leave_document_out_exposure():
    old = np.array([0, 0, 1, 1, 0])
    new = np.array([1, 0, 1, 0, 0])
    assert np.array_equal(transition_counts(old, new, 2), [[2, 1], [1, 1]])
    doc = np.array([0, 0, 1, 1, 0])
    counts = np.array([3, 2, 0])
    before = doc_expert_counts(doc, old, 3, 2)
    after = doc_expert_counts(doc, new, 3, 2)
    assert np.array_equal(before, [[3, 0], [0, 2], [0, 0]])
    assert np.allclose(overload_exposure(before, counts), [-1, -1, np.nan], equal_nan=True)
    assert np.allclose(overload_exposure(after, counts), [0, 0, np.nan], equal_nan=True)
    assert np.isnan(overload_exposure(np.array([[3, 2]]), np.array([5]))).all()


def test_adjacent_events_and_layer_coflips():
    base = np.array([0, 0, 0, 0, 0])
    previous = np.array([1, 1, 0, 2, 0])
    current = np.array([1, 0, 1, 1, 0])
    events = route_events(base, previous, current)
    assert np.flatnonzero(events["persistent_nonbase"]).tolist() == [0]
    assert np.flatnonzero(events["return_to_base"]).tolist() == [1]
    assert np.flatnonzero(events["new_displacement"]).tolist() == [2]
    assert np.flatnonzero(events["lateral_flip"]).tolist() == [3]
    assert np.flatnonzero(events["adjacent_flip"]).tolist() == [1, 2, 3]
    # Of four tokens and three unordered layer pairs, four pairs co-flip.
    assert coflip_fraction(np.array([1, 1, 1, 1])) == pytest.approx(4/12)
    assert coflip_fraction(np.array([3, 1])) is None


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def write_fixture(root, old_d1, dense=False):
    source = root / "run"
    source.mkdir()
    base = root / "base"
    base.mkdir()
    n_experts = 1 if dense else 2
    layers = [0, 2]
    doc_ids = np.array([0, 0, -1, 1, 1, 0])
    mask = doc_ids >= 0
    counts = np.array([3, 2, 0])
    before = np.array([[0, 0, 99, 1, 1, 0], [0, 1, 99, 0, 1, 1]], dtype=np.uint8)
    mid = np.array([[1, 0, 99, 1, 0, 0], [1, 1, 99, 1, 1, 1]], dtype=np.uint8)
    end = np.array([[1, 1, 99, 0, 1, 0], [0, 0, 99, 1, 1, 1]], dtype=np.uint8)
    if dense:
        for routes in (before, mid, end):
            routes[:, mask] = 0
    config = {}
    for split in ("D0", "D1"):
        sha = split + " synthetic sha"
        packed = {"source_sha256": sha, "packing": "bestfit", "doc_ids": torch.tensor(doc_ids[None, :]),
                  "doc_rows": torch.tensor([1, 4, 10]), "n_docs": 3,
                  "inputs": torch.tensor([[0, 2, 4, 6, 8, 10]]), "targets": torch.tensor([[2, 4, 6, 8, 10, 12]])}
        torch.save(packed, base / f"eval_set_{split}.pt")
        config[split] = {"sha256": sha, "packing": "bestfit", "rows": 1, "seq_len": 6,
                         "scored_tokens": int(mask.sum()), "documents": len(counts)}
    (source / "config.json").write_text(json.dumps({"data": {"eval_sets": config}}))
    before_load = [np.bincount(r[mask], minlength=n_experts)/mask.sum() for r in before]
    (base / "base_metrics.json").write_text(json.dumps({"layers": {
        layer: {"load_d0": p.tolist(), "load_d1": p.tolist()} for layer, p in zip(layers, before_load)}}))
    positions = np.array([1, 3, 5], dtype="<i8")
    digest = hashlib.sha256(positions.tobytes()).hexdigest()
    base_soft = {"d0_soft_sample_positions": positions, "d0_soft_sample_doc_ids": doc_ids[positions],
                 "d0_soft_sample_positions_sha256": digest,
                 "d0_soft_sample_logits": np.zeros((2, 3, n_experts), dtype=np.float32),
                 "d0_soft_sample_probs": np.empty((2, 0, n_experts), dtype=np.float32)}
    base_arrays = {"layers": layers, "d0_doc_tokens": counts, "d1_doc_tokens": counts,
                   "d0_routes": before[:, None, :], **base_soft}
    if not old_d1:
        base_arrays["d1_routes"] = before[:, None, :]
        if dense:
            base_arrays.update({"d1"+key[2:]: value for key, value in base_soft.items()})
    np.savez_compressed(base / "base_arrays.npz", **base_arrays)
    rows, records = [], []
    prev, prev_step = "", 0
    for current, step, ident in ((mid, 2, "s2"), (end, 4, "s4")):
        path = source / f"ckpt_{step:06d}.npz"
        flip = before != current
        doc_flips = np.stack([np.bincount(doc_ids[f & mask], minlength=len(counts)) for f in flip], axis=1)
        arrays = {"layers": layers, "d0_routes": current[:, None, :], "d0_doc_flips": doc_flips,
                  "d0_soft_sample_positions_sha256": digest,
                  "d0_soft_sample_logits": (np.broadcast_to([0, 2][:n_experts], (2, 3, n_experts))*step).astype(np.float32),
                  "d0_soft_sample_probs": np.empty((2, 0, n_experts), dtype=np.float32)}
        if not old_d1:
            arrays.update(d1_routes=current[:, None, :], d1_doc_flips=doc_flips)
            if dense:
                arrays.update({"d1"+key[2:]: value for key, value in arrays.items() if key.startswith("d0_soft_")})
        np.savez_compressed(path, **arrays)
        for split in ("D0", "D1"):
            for i, layer in enumerate(layers):
                p = np.bincount(current[i, mask], minlength=n_experts)/mask.sum()
                records.append({"step": step, "eval_set": split, "layer": layer, "tokens": 16*step,
                                "load": p.tolist(), "flip_rate": float(flip[i, mask].mean()),
                                "tv": float(.5*np.abs(p-before_load[i]).sum()), "maxvio": float(n_experts*p.max()-1),
                                "rho": [float(step), float(step*2)][:n_experts],
                                "ft_tokens_per_expert": [16*step] if dense else [12*step, 4*step]})
        rows.append({"state_id": ident, "prev_state_id": prev, "prev_step": str(prev_step),
                     "checkpoint_step": str(step), "checkpoint_path": str(path), "n_experts": str(n_experts),
                     "source_run": str(source), "base_dir": str(base), "dataset": "starcoderdata"})
        if dense:
            rows[-1]["soft_capture"] = "True"
        prev, prev_step = ident, step
    (source / "metrics.jsonl").write_text("\n".join(map(json.dumps, records)))
    # One physical state repeated across two length branches must be emitted once.
    rows.append({**rows[0], "run_id": "shared prefix"})
    return rows


@pytest.mark.parametrize("old_d1", [False, True])
def test_read_masked_routes_and_emit_deduplicated_aligned_evidence(tmp_path, old_d1):
    rows = write_fixture(tmp_path, old_d1)
    destination = tmp_path / "extract"
    reduce_routes(rows, destination)
    states = read_rows(destination / "route_states.csv")
    intervals = read_rows(destination / "route_intervals.csv")
    experts = read_rows(destination / "router_experts.csv.gz")
    layers = read_rows(destination / "route_layers.csv.gz")
    hist = read_rows(destination / "route_token_histograms.csv.gz")
    assert len(states) == 4
    assert len(intervals) == (2 if old_d1 else 4)
    assert len(experts) == 16 and len(layers) == 8
    s2_start = next(r for r in intervals if r["state_id"] == "s2" and r["eval_set"] == "D0")
    assert s2_start["prev_state_id"] == ""
    assert int(s2_start["n_tokens"]) == 5
    assert float(s2_start["adjacent_flip_fraction"]) == pytest.approx(.4)
    assert float(s2_start["new_displacement_fraction"]) == pytest.approx(.4)
    assert float(s2_start["sample_tv"]) > 0
    s4 = next(r for r in intervals if r["state_id"] == "s4" and r["eval_set"] == "D0")
    assert s4["prev_state_id"] == "s2"
    assert float(s4["adjacent_flip_fraction"]) == pytest.approx(.5)
    assert float(s4["persistent_nonbase_fraction"]) == pytest.approx(.2)
    assert float(s4["return_to_base_fraction"]) == pytest.approx(.2)
    assert float(s4["new_displacement_fraction"]) == pytest.approx(.3)
    assert float(s4["adjacent_marginal_tv"]) == pytest.approx(.3)
    assert float(s4["adjacent_excess_flip_fraction"]) == pytest.approx(.2)
    by_k = {int(r["changed_layers"]): int(r["token_count"]) for r in hist
            if r["state_id"] == "s4" and r["eval_set"] == "D0" and r["kind"] == "adjacent_flip"}
    assert by_k == {0: 1, 1: 3, 2: 1}
    assert float(s4["adjacent_coflip_fraction"]) == .2
    first = next(r for r in experts if r["state_id"] == "s2" and r["eval_set"] == "D0"
                 and r["expert"] == "0" and r["layer"] == "0")
    assert json.loads(first["transition_to_expert_counts"]) == [2, 1]
    assert (first["leave_count"], first["enter_count"], first["cumulative_ft_count"]) == ("1", "1", "24")
    d1_expert = next(r for r in experts if r["eval_set"] == "D1")
    assert (d1_expert["transition_to_expert_counts"] == "") == old_d1
    with np.load(destination / "document_router.npz", allow_pickle=False) as docs:
        assert docs["state_ids"].tolist() == ["s2", "s4"]
        assert docs["doc_counts"].tolist() == [3, 2, 0]
        assert docs["doc_rows"].tolist() == [1, 4, 10]
        assert docs["interval_state_ids"].tolist() == ["s2", "s4"]
        assert docs["interval_prev_state_ids"].tolist() == ["", "s2"]
        assert np.allclose(docs["adjacent_flip"][0], [1/3, .5, np.nan], equal_nan=True)
        assert np.allclose(docs["adjacent_flip"][1], [.5, .5, np.nan], equal_nan=True)
        assert np.allclose(docs["expert_update"][0], [8/3, 3.5, np.nan], equal_nan=True)
        assert np.allclose(docs["overload_change_loo"], docs["overload_loo"]-docs["base_overload_loo"], equal_nan=True)


def test_conflicting_predecessor_rejected(tmp_path):
    rows = write_fixture(tmp_path, True)
    rows[1]["prev_step"] = "1"
    with pytest.raises(ValueError, match="unpaired predecessor"):
        link_states(rows)
    rows.append({**rows[1], "prev_step": "2"})
    with pytest.raises(ValueError, match="conflicting predecessor step"):
        link_states(rows)


def test_rich_state_failure_closes_mappings_before_staging_cleanup(tmp_path, monkeypatch):
    tracked = []
    open_matrix = tokens.open_document_matrix

    def inspect_matrix(path, shape, stack):
        matrix = open_matrix(path, shape, stack)
        tracked.append(matrix.base)
        return matrix

    class VerifyNfsCleanup(tokens.TemporaryDirectory):
        def cleanup(self):
            assert tracked and all(mapping.closed for mapping in tracked)
            super().cleanup()

    monkeypatch.setattr(tokens, "open_document_matrix", inspect_matrix)
    monkeypatch.setattr(tokens, "TemporaryDirectory", VerifyNfsCleanup)
    rows = write_fixture(tmp_path, old_d1=True)
    for row in rows:
        row["soft_capture"] = "True"
    with pytest.raises(ValueError, match="missing rich D1 hard or soft route evidence"):
        reduce_routes(rows, tmp_path / "extract")
    assert not list((tmp_path / "extract").iterdir())


def test_dense_logit_sample_keeps_positions_at_both_base_and_checkpoint(tmp_path):
    rows = write_fixture(tmp_path, old_d1=False, dense=True)
    output = tmp_path / "extract"
    reduce_routes(rows, output)
    assert {int(r["soft_sample"]) for r in read_rows(output / "route_coverage.csv")} == {3}
    for r in read_rows(output / "route_intervals.csv"):
        assert float(r["adjacent_flip_fraction"]) == 0
        assert r["sample_gate"] == ""
    for r in read_rows(output / "route_states.csv"):
        assert r["sample_gate"] == ""
        assert float(r["displacement_fraction"]) == 0
    with np.load(output / "document_router.npz", allow_pickle=False) as docs:
        np.testing.assert_array_equal(docs["adjacent_flip"][:, :2], 0)


def test_misaligned_sample_rejected():
    info = {"positions": np.array([1, 3]), "doc_index": np.array([0, 1])}
    saved = {"d0_soft_sample_positions_sha256": np.array("digest"), "d0_soft_sample_positions": np.array([1, 2]),
             "d0_soft_sample_doc_ids": np.array([0, 1])}
    with pytest.raises(ValueError, match="does not align"):
        sample_probs(saved, "D0", 4, info, np.zeros((2, 2)), None)


@pytest.mark.parametrize("n_experts", [1, 4])
def test_probability_only_soft_capture(n_experts):
    positions = np.array([1, 3], dtype="<i8") if n_experts > 1 else np.array([], dtype="<i8")
    digest = hashlib.sha256(positions.tobytes()).hexdigest()
    info = {"positions": np.array([1, 3]), "doc_index": np.array([0, 1])}
    probs = np.full((2, len(positions), n_experts), 1/n_experts, dtype=np.float32)
    saved = {"d0_soft_sample_positions_sha256": np.array(digest), "d0_soft_sample_positions": positions,
             "d0_soft_sample_doc_ids": np.arange(len(positions)), "d0_soft_sample_probs": probs,
             "d0_soft_sample_logits": np.empty((2, 0, n_experts), dtype=np.float32)}
    _, sample_idx, values = sample_probs(saved, "D0", n_experts, info, np.zeros((2, 2)), None)
    assert len(sample_idx) == len(positions)
    np.testing.assert_array_equal(values, probs)


@pytest.fixture
def routing_shards(tmp_path):
    rows_all = []
    shards = tmp_path / "shards"
    for dataset, old_d1 in (("starcoderdata", False), ("wikitext103", True)):
        source = tmp_path / dataset
        source.mkdir()
        rows = write_fixture(source, old_d1)[:2]
        for row in rows:
            offset_state = {name: f"{dataset}-{row[name]}" if row[name] else "" for name in ("state_id", "prev_state_id")}
            row.update(offset_state, dataset=dataset, run_id=dataset, steps="4", base_seed="42", ft_seed="1", lr="0.1",
                       base_model_sha256="model", pretrain_optimizer="adamw", ft_optimizer="muon",
                       learning="0.1", forgetting="0.3", F_route="0.1", F_fixed="0.2")
        reduce_routes(rows, shards / f"e2-{dataset}")
        rows_all.extend(rows)
    return rows_all, shards


def test_merge_completes_physical_state_and_document_coverage(routing_shards, tmp_path):
    rows, shards = routing_shards
    output = tmp_path / "combined"
    combine(rows, shards, output, include_documents=True)
    totals = read_rows(output / "route_intervals.csv")
    assert len(totals) == 6
    d0_multi = next(row for row in read_rows(output / "router_state_diagnostics.csv")
                    if row["state_id"] == "starcoderdata-s2" and row["eval_set"] == "D0")
    assert float(d0_multi["base_multilayer_fraction"]) == .2
    assert float(d0_multi["expert_update_base_weighted"]) == pytest.approx(3.)
    assert float(d0_multi["ft_expert_load_cv"]) == pytest.approx(.5)
    d1_missing = next(row for row in read_rows(output / "router_state_diagnostics.csv")
                      if row["state_id"] == "wikitext103-s2" and row["eval_set"] == "D1")
    assert d1_missing["expert_macro_retention"] == ""
    assert d1_missing["base_multilayer_fraction"] == ""
    with np.load(output / "document_router.npz", allow_pickle=False) as archive:
        assert set(archive["state_ids"]) == {row["state_id"] for row in rows}
        assert archive["expert_update"].shape == (4, 3)
        assert archive["adjacent_flip"].shape == (4, 3)


def test_merge_rejects_duplicate_state_split(routing_shards, tmp_path):
    rows, shards = routing_shards
    path = shards / "e2-starcoderdata" / "route_states.csv"
    with path.open("a") as handle:
        handle.write(path.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate state row"):
        combine(rows, shards, tmp_path / "combined")


def test_trajectory_conditional_diagnostics_exclude_perfect_progress_confound():
    history = [{"router": x, "forgetting": x*x, "time": x, "progress": x} for x in range(1, 9)]
    uncomplicated = trajectory_correlation(history, "router", "forgetting", False)
    assert uncomplicated["spearman"] == pytest.approx(1)
    assert np.isnan(uncomplicated["progress_adjusted_rank_correlation"])
    rng = np.random.default_rng(15)
    for row, x in zip(history, rng.permutation(8)):
        row.update(router=x, forgetting=-x)
    adjusted = trajectory_correlation(history, "router", "forgetting", True)
    assert adjusted["spearman"] == pytest.approx(-1)
    assert adjusted["progress_adjusted_rank_correlation"] == pytest.approx(-1)
