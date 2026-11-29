import csv
import gzip
import hashlib
import json

import numpy as np
import pytest
import torch

from scripts.router_mechanism_tokens import (coflip_fraction, doc_expert_counts, link_states, overload_exposure,
                                             reduce_routes, route_events, sample_probs, transition_counts)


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


def write_fixture(root, old_d1):
    source = root / "run"
    source.mkdir()
    base = root / "base"
    base.mkdir()
    n_experts = 2
    layers = [0, 2]
    doc_ids = np.array([0, 0, -1, 1, 1, 0])
    mask = doc_ids >= 0
    counts = np.array([3, 2, 0])
    before = np.array([[0, 0, 99, 1, 1, 0], [0, 1, 99, 0, 1, 1]], dtype=np.uint8)
    mid = np.array([[1, 0, 99, 1, 0, 0], [1, 1, 99, 1, 1, 1]], dtype=np.uint8)
    end = np.array([[1, 1, 99, 0, 1, 0], [0, 0, 99, 1, 1, 1]], dtype=np.uint8)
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
    before_load = [np.bincount(r[mask], minlength=2)/mask.sum() for r in before]
    (base / "base_metrics.json").write_text(json.dumps({"layers": {
        layer: {"load_d0": p.tolist(), "load_d1": p.tolist()} for layer, p in zip(layers, before_load)}}))
    positions = np.array([1, 3, 5], dtype="<i8")
    digest = hashlib.sha256(positions.tobytes()).hexdigest()
    base_soft = {"d0_soft_sample_positions": positions, "d0_soft_sample_doc_ids": doc_ids[positions],
                 "d0_soft_sample_positions_sha256": digest, "d0_soft_sample_logits": np.zeros((2, 3, 2), dtype=np.float32)}
    base_arrays = {"layers": layers, "d0_doc_tokens": counts, "d1_doc_tokens": counts,
                   "d0_routes": before[:, None, :], **base_soft}
    if not old_d1:
        base_arrays["d1_routes"] = before[:, None, :]
    np.savez_compressed(base / "base_arrays.npz", **base_arrays)
    rows, records = [], []
    prev, prev_step = "", 0
    for current, step, ident in ((mid, 2, "s2"), (end, 4, "s4")):
        path = source / f"ckpt_{step:06d}.npz"
        flip = before != current
        doc_flips = np.stack([np.bincount(doc_ids[f & mask], minlength=len(counts)) for f in flip], axis=1)
        arrays = {"layers": layers, "d0_routes": current[:, None, :], "d0_doc_flips": doc_flips,
                  "d0_soft_sample_positions_sha256": digest,
                  "d0_soft_sample_logits": (np.broadcast_to([0, 2], (2, 3, 2))*step).astype(np.float32)}
        if not old_d1:
            arrays.update(d1_routes=current[:, None, :], d1_doc_flips=doc_flips)
        np.savez_compressed(path, **arrays)
        for split in ("D0", "D1"):
            for i, layer in enumerate(layers):
                p = np.bincount(current[i, mask], minlength=2)/mask.sum()
                records.append({"step": step, "eval_set": split, "layer": layer, "tokens": 16*step,
                                "load": p.tolist(), "flip_rate": float(flip[i, mask].mean()),
                                "tv": float(.5*np.abs(p-before_load[i]).sum()), "maxvio": float(2*p.max()-1),
                                "rho": [float(step), float(step*2)], "ft_tokens_per_expert": [12*step, 4*step]})
        rows.append({"state_id": ident, "prev_state_id": prev, "prev_step": str(prev_step),
                     "checkpoint_step": str(step), "checkpoint_path": str(path), "n_experts": str(n_experts),
                     "source_run": str(source), "base_dir": str(base), "dataset": "starcoderdata"})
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


def test_rich_state_rejects_missing_d1_routes(tmp_path):
    rows = write_fixture(tmp_path, old_d1=True)
    for row in rows:
        row["soft_capture"] = "True"
    with pytest.raises(ValueError, match="missing rich D1 hard or soft route evidence"):
        reduce_routes(rows, tmp_path / "extract")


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
