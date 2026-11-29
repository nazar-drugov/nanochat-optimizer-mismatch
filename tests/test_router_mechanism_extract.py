"""Regression tests for saved router-mechanism state and document provenance."""

import json
import os

import numpy as np
import pytest
import torch

from nanochat.train_config import wsd_lr_multiplier
from scripts.cross_sparsity_router import SOFT, write_csv
from scripts.router_mechanism_extract import collect_documents, read_manifest, scan, schedule


COUNTS = np.array([2, 0, 2])
BASE_LOSS = {"D0": np.array([4.0, 0, 6]), "D1": np.array([3.0, 0, 6])}
POINT = {"loss_d0": 3.25, "loss_d1": 1.75, "learning": 0.5, "forgetting": 0.75,
         "F_route": 0.25, "F_fixed": 0.5, "reverse_order": -0.125}
FLIPS = np.array([[1], [0], [0]])
BASE_RUN = "e4-main-adamw-s42"
DATASET = "starcoderdata"


def write_json(path, data):
    path.write_text(json.dumps(data))


def set_up_base(path, rich):
    path.mkdir()
    datasets = {}
    for split in ("D0", "D1"):
        sha = ("a" if split == "D0" else "b") * 64
        ids = torch.tensor([[0, 0, 2, 2, -1]])
        torch.save({"source_sha256": sha, "packing": "bestfit", "doc_ids": ids,
                    "doc_rows": torch.tensor([5, 9, 15]), "n_docs": 3,
                    "inputs": torch.zeros_like(ids), "targets": torch.ones_like(ids)}, path / f"eval_set_{split}.pt")
        datasets[split] = {"file": f"{split}.parquet", "sha256": sha,
                           "rows": 1, "seq_len": 5, "scored_tokens": 4, "documents": 3, "packing": "bestfit"}
    np.savez(path / "base_arrays.npz", layers=[0], d0_doc_tokens=COUNTS, d1_doc_tokens=COUNTS,
             d0_doc_loss=BASE_LOSS["D0"], d1_doc_loss=BASE_LOSS["D1"])
    layer = {"load_d0": [0.75, 0.25, 0, 0], "load_d1": [0.75, 0.25, 0, 0]}
    if rich:
        layer.update({f"soft_{key}": {"soft_entropy_nats_mean": 0.4} for key in ("d0", "d1")})
    write_json(path / "base_metrics.json", {"base_run": BASE_RUN, "base_step": 30, "ft_dataset": DATASET,
                                           "loss_d0": 2.5, "loss_d1": 2.25, "layers": {"0": layer}})
    return datasets


def set_up_run(path, steps, eval_sets, rich, optimizer="muon"):
    path.mkdir()
    horizon = steps[-1]
    cell = {"run": path.name, "base_run": BASE_RUN, "ft_dataset": DATASET, "pretrain_optimizer": "adamw",
            "ft_optimizer": optimizer, "n_experts": 4, "seed": 1, "ft_steps": horizon, "lr": 0.2}
    curve = []
    soft = {f"soft_{key}_mean": 0.1 for key in SOFT} if rich else {}
    config = {"stage": "finetune", "steps": horizon, "args": {"total_batch_size": 4},
              "cell": cell, "moe_layer_indices": [0], "checkpoint_steps": steps, "warmup_steps": 1,
              "decay_steps": 2, "model_config": {"n_experts": 4},
              "base": {"dir": f"/models/{BASE_RUN}", "step": 30, "model_sha256": "c" * 64,
                       "user_config": {"seed": 42, "optimizer_name": "adamw"}},
              "data": {"eval_sets": eval_sets, "ft_train_files": {"train_00000.parquet": "d" * 64}}}
    if rich:
        config.update(soft_router={"schema": 1}, attempt_id="same-attempt")
    metrics = []
    for step in steps:
        model_point = {**POINT, **{f"soft_{split}_{key[5:]}": value for key, value in soft.items()
                                    for split in ("d0", "d1")}}
        curve.append({"step": step, "tokens": 4 * step, **model_point})
        for split in ("D0", "D1"):
            common = {**cell, "step": step, "tokens": 4 * step, "eval_set": split}
            if split == "D0":
                model = model_point
            else:
                model = {"loss": POINT["loss_d1"], "learning": POINT["learning"],
                         **{f"soft_d1_{key[5:]}": val for key, val in soft.items()}}
            layer = {"flip_rate": 0.25, "chance_flip_rate": 0.5, "flip_rate_normalized": 0.5, "tv": 0.25,
                     "churn": 0.0, "load": [0.5, 0.5, 0, 0], "maxvio": 1.0, "base_maxvio": 2.0}
            if split == "D0":
                layer.update(rho=[0.1, 0.2, 0, 0], ft_tokens_per_expert=[2 * step, 2 * step, 0, 0],
                             cause_flips=1, cause_input_driven=1, cause_weight_driven=0,
                             cause_either=0, cause_interaction=0)
            if rich:
                layer.update(soft, soft_mean_expert_probs=[0.7, 0.3, 0, 0])
            metrics.extend([{**common, "layer": -1, **model}, {**common, "layer": 0, **layer}])
        np.savez(path / f"ckpt_{step:06d}.npz", layers=[0], d0_doc_loss=[5.0, 0, 8],
                 d0_doc_loss_replay=[4.5, 0, 7.5], d0_doc_loss_reverse=[4.0, 0, 5.5],
                 d1_doc_loss=[2.0, 0, 5], d0_doc_flips=FLIPS, d1_doc_flips=FLIPS)
    write_json(path / "config.json", config)
    result = {**cell, "status": "completed", "steps": horizon, "steps_completed": horizon,
              "warmup_steps": 1, "decay_steps": 2, "curve": curve, "final_learning": POINT["learning"],
              "final_forgetting": POINT["forgetting"], "data_fingerprint": 100 + horizon}
    if rich:
        result.update(soft_router=config["soft_router"], attempt_id=config["attempt_id"])
    write_json(path / "result.json", result)
    (path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in metrics))
    return {**{key: cell[key] for key in ("pretrain_optimizer", "ft_optimizer", "n_experts", "lr")},
            **POINT, "run_id": path.name, "base_seed": 42, "ft_seed": 1, "source_run": str(path),
            "dataset": DATASET, "steps": horizon, "base_checkpoint_step": 30,
            "base_model_sha256": "c" * 64, "base_loss_d0": 2.5, "base_loss_d1": 2.25}


@pytest.fixture
def cohort(tmp_path):
    eval_sets = set_up_base(tmp_path / "base", rich=True)
    rows = [set_up_run(tmp_path / address, steps, eval_sets, rich=True)
            for address, steps in [("short", [1, 2, 4]), ("long", [2, 3, 6]), ("other", [1, 2, 7])]]
    short = tmp_path / "short" / "ckpt_000002.npz"
    long = tmp_path / "long" / "ckpt_000002.npz"
    long.unlink()
    os.link(short, long)
    manifest = tmp_path / "cohort.csv"
    write_csv(manifest, rows)
    return manifest


def test_extract_deduplicates_physical_states_and_retains_branch_predecessors(cohort, tmp_path):
    rows, states = scan(read_manifest(cohort))
    by_run = {(row["run_id"], row["checkpoint_step"]): row for row in rows}
    short, long, other = (by_run[(name, 2)] for name in ("short", "long", "other"))
    assert len(rows) == 9
    assert len(states) == 8
    assert short["state_id"] == long["state_id"] != other["state_id"]
    assert short["n_checkpoint_refs"] == long["n_checkpoint_refs"] == 2
    assert short["prev_state_id"] == by_run[("short", 1)]["state_id"]
    assert short["prev_step"] == 1
    assert long["prev_step"] == 0 and long["prev_state_id"] == ""
    assert short["d0_maxvio"] == 1 and short["d0_maxvio_change"] == -1
    assert short["d0_soft_entropy_nats_mean"] == pytest.approx(0.1)
    assert short["d1_soft_tv_base_current_mean"] == pytest.approx(0.1)
    assert by_run[("short", 4)]["applied_lr"] == pytest.approx(0.1)
    assert by_run[("short", 4)]["interval_phase"] == "mixed"

    collect_documents(states, tmp_path)
    with np.load(tmp_path / "documents_d0.npz", allow_pickle=False) as d0:
        assert set(d0["state_ids"]) == {state.row["state_id"] for state in states}
        assert len(d0["doc_identity"].item()) == 64
        assert d0["doc_rows"].tolist() == [5, 9, 15]
        np.testing.assert_array_equal(d0["doc_counts"], COUNTS)
        np.testing.assert_array_equal(d0["F"][0], [0.5, 0, 1.0])
        np.testing.assert_array_equal(d0["R"][0], [0.25, 0, 0.25])
        np.testing.assert_array_equal(d0["W"][0], [0.25, 0, 0.75])
        np.testing.assert_array_equal(d0["R0"][0], [0, 0, -0.25])
        np.testing.assert_array_equal(d0["base_nll"][0], [2, 0, 3])
        np.testing.assert_array_equal(d0["flip_counts"][0], FLIPS)
        np.testing.assert_array_equal(d0["F"], d0["R"] + d0["W"])
    with np.load(tmp_path / f"documents_d1_{DATASET}.npz", allow_pickle=False) as d1:
        np.testing.assert_array_equal(d1["L"][0], [0.5, 0, 0.5])


def test_endpoint_only_needs_no_npz_payload(cohort, tmp_path):
    (tmp_path / "short" / "ckpt_000004.npz").write_bytes(b"placeholder")
    rows, states = scan(read_manifest(cohort), endpoint_only=True)
    assert len(rows) == len(states) == 3
    assert all(row["checkpoint_step"] == row["steps"] and row["prev_step"] > 0 and row["prev_state_id"] == ""
               for row in rows)


def test_manifest_rejects_wrong_exact_lr(cohort):
    rows = read_manifest(cohort)
    rows[0]["lr"] *= 1.000001
    with pytest.raises(ValueError, match="lr differs"):
        scan(rows)


def test_rejects_unpaired_training_stream(cohort, tmp_path):
    rows = read_manifest(cohort)
    config_path = tmp_path / "short" / "config.json"
    eval_sets = json.loads(config_path.read_text())["data"]["eval_sets"]
    path = tmp_path / "matched"
    rows.append(set_up_run(path, [1, 2, 4], eval_sets, rich=True, optimizer="adamw"))
    assert len(scan(rows, endpoint_only=True)[0]) == 4
    result_path = path / "result.json"
    result = json.loads(result_path.read_text())
    result["data_fingerprint"] += 1
    write_json(result_path, result)
    with pytest.raises(ValueError, match="final training stream fingerprint differs"):
        scan(rows, endpoint_only=True)


def test_rejects_misaligned_ordered_eval_content(cohort, tmp_path):
    rows = read_manifest(cohort)
    one = rows[0]
    out = tmp_path / "second"
    out.mkdir()
    eval_sets = set_up_base(out / "base", rich=True)
    one.update(set_up_run(out / one["run_id"], [2, 3, one["steps"]], eval_sets, rich=True))
    eval_path = out / "base" / "eval_set_D0.pt"
    packed = torch.load(eval_path, map_location="cpu", weights_only=True)
    packed["targets"][0, 0] = 100
    torch.save(packed, eval_path)
    # Repoint the former shared checkpoint to its original branch identity.
    _, states = scan(rows)
    with pytest.raises(ValueError, match="exact ordered evaluation content"):
        collect_documents(states, tmp_path)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("d0_doc_loss_replay", [4.5, 0, 8], "R reduction"),
    ("d0_doc_loss", [5, 1, 8], "invalid per-document loss"),
    ("d1_doc_flips", [[1], [0], [1]], "document flip counts disagree"),
])
def test_rejects_invalid_checkpoint_document_reductions(cohort, tmp_path, field, value, error):
    _, states = scan(read_manifest(cohort))
    path = states[0].row["checkpoint_path"]
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    arrays[field] = np.array(value)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=error):
        collect_documents(states, tmp_path)


def test_schedule_reports_the_actual_update_multiplier():
    for horizon, warmup, decay in [(10, 0, 0), (24, 8, 4), (24, 8, 1), (24, 8, 16)]:
        for step in range(1, horizon + 1):
            previous = max(0, step - 5)
            info = schedule(step, previous, horizon, warmup, decay)
            assert info["lr_multiplier"] == pytest.approx(wsd_lr_multiplier(step - 1, horizon, warmup, decay, 0))
            assert sum(info[f"interval_{phase}_updates"] for phase in ("warmup", "constant", "decay")) == step - previous
