"""Paired held-out-document replay intervals conditional on matched endpoint selections.

Collect from the existing saved arrays on ORCD (read-only, no training):

    python -m scripts.cross_sparsity_replay collect results/cross_sparsity \
        .codex/cross_sparsity_replay_documents.npz

Then bootstrap the saved, already selected/interpolated document losses locally:

    python -m scripts.cross_sparsity_replay analyze results/cross_sparsity \
        .codex/cross_sparsity_replay_documents.npz

The same D0 document draws are shared by all conditions and FT seeds. Endpoint
LRs, horizons, interpolation weights and the pretrained samples stay fixed.
Consequently these intervals are conditional held-out-document uncertainty in
F_route and paired optimizer contrasts, not training-seed uncertainty.
"""

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


EXPERTS = (1, 4, 8, 16)
DATASETS = ("starcoderdata", "wikitext103")
OPTIMIZERS = ("adamw", "muon")
REMOTE_PYTHON = "/home/hgo/nanochat-mismatch-sparsity-a7e06a7/.venv/bin/python"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def selection_key(row):
    return (row["dataset"], int(row["n_experts"]), row["pretrain_optimizer"],
            row["ft_optimizer"], int(row["ft_seed"]))


def validate_selections(rows):
    expected = set(itertools.product(DATASETS, EXPERTS, OPTIMIZERS, OPTIMIZERS, (1, 2, 3)))
    check(len(rows) == len(expected) and {selection_key(r) for r in rows} == expected,
          "expected 96 unique selected endpoint curves (base42, three FT seeds)")
    check(all(r["estimand"] == "endpoint" and int(r["base_seed"]) == 42 for r in rows),
          "selection is not the base42 endpoint cohort")


def ordered_doc_identity(path, config, counts):
    """Check the stored eval packing and hash its ordered contents, returning no tokens."""
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    check(saved["source_sha256"] == config["sha256"] and saved["packing"] == "bestfit",
          f"D0 eval metadata mismatch: {path}")
    ids = saved["doc_ids"].numpy()
    doc_rows = saved["doc_rows"].numpy()
    check(len(counts) == saved["n_docs"] == len(doc_rows) and np.all(np.diff(doc_rows) > 0),
          f"D0 document rows missing/unordered: {path}")
    check(ids.shape == (config["rows"], config["seq_len"]) and ids.min() >= -1
          and ids.max() < len(doc_rows), f"D0 doc id shape/range mismatch: {path}")
    check(np.array_equal(np.bincount(ids[ids >= 0], minlength=len(counts)), counts),
          f"D0 evaluation IDs do not match ordered document token counts: {path}")
    hashed = hashlib.sha256()
    for key in ("doc_rows", "doc_ids", "inputs", "targets"):
        value = saved[key].numpy()
        hashed.update(key.encode())
        hashed.update(str(value.dtype).encode())
        hashed.update(str(value.shape).encode())
        hashed.update(value.tobytes())
    return hashed.hexdigest()


def read_selected_documents(rows):
    """Run where the authoritative ORCD paths are mounted. Return aggregate arrays only."""
    validate_selections(rows)
    bases, points = {}, {}
    reference_counts = None
    reference_identity = None
    reference_hash = None

    def point(row, side):
        nonlocal reference_counts, reference_identity, reference_hash
        path = Path(row[f"{side}_source_run"])
        step = int(row[f"{side}_checkpoint_step"])
        result = json.loads((path / "result.json").read_text())
        config = json.loads((path / "config.json").read_text())
        dataset, E, pre, ft, seed = selection_key(row)
        check(result["status"] == "completed" and result["base_run"] == f"e{E}-main-{pre}-s42"
              and result["ft_dataset"] == dataset and result["ft_optimizer"] == ft
              and result["seed"] == seed and result["steps"] == step == int(row[f"{side}_horizon"])
              and result["lr"] == float(row[f"{side}_lr"]), f"endpoint identity mismatch: {path}")
        recorded = result["curve"][-1]
        check(recorded["step"] == step and abs(recorded["learning"] - float(row[f"{side}_learning"])) < 1e-10
              and abs(recorded["forgetting"] - float(row[f"{side}_forgetting"])) < 1e-10,
              f"endpoint L/F mismatch: {path}")
        base_path = path.parent / "base"
        identity = {k: v for k, v in config["data"]["eval_sets"]["D0"].items() if k != "file"}
        check(identity["packing"] == "bestfit", f"incompatible D0 packing: {path}")
        if reference_identity is not None:
            check(identity == reference_identity, f"D0 evaluation metadata differs: {path}")
        if base_path not in bases:
            with np.load(base_path / "base_arrays.npz", allow_pickle=False) as saved:
                raw_counts = saved["d0_doc_tokens"]
                counts = raw_counts.astype(np.int64)
                base_loss = saved["d0_doc_loss"].astype(np.float64)
            check(counts.ndim == 1 and base_loss.shape == counts.shape and np.array_equal(counts, raw_counts)
                  and np.all(counts >= 0) and counts.sum() > 0
                  and np.isfinite(base_loss).all() and np.all(base_loss[counts == 0] == 0) and len(counts) == identity["documents"]
                  and counts.sum() == identity["scored_tokens"], f"D0 base document counts invalid: {path}")
            content_hash = ordered_doc_identity(base_path / "eval_set_D0.pt", identity, counts)
            if reference_counts is None:
                reference_counts = counts
                reference_identity = identity
                reference_hash = content_hash
            else:
                check(np.array_equal(counts, reference_counts) and content_hash == reference_hash,
                      f"D0 ordered document alignment differs: {path}")
            bases[base_path] = base_loss
        if (path, step) not in points:
            with np.load(path / f"ckpt_{step:06d}.npz", allow_pickle=False) as saved:
                normal = saved["d0_doc_loss"].astype(np.float64)
                replay = saved["d0_doc_loss_replay"].astype(np.float64)
            check(normal.shape == replay.shape == reference_counts.shape and np.isfinite(normal).all()
                  and np.isfinite(replay).all() and np.all(normal[reference_counts == 0] == 0)
                  and np.all(replay[reference_counts == 0] == 0), f"D0 checkpoint document arrays invalid: {path}")
            denom = reference_counts.sum()
            route = (normal - replay).sum() / denom
            forgetting = (normal - bases[base_path]).sum() / denom
            check(abs(route - recorded["F_route"]) < 1e-8 and
                  abs(forgetting - recorded["forgetting"]) < 1e-8 and
                  abs(normal.sum() / denom - recorded["loss_d0"]) < 1e-8,
                  f"D0 saved arrays disagree with checkpoint scalars: {path}")
            points[path, step] = normal, replay, recorded["F_route"]
        return points[path, step]

    normal, replay, route_reference = [], [], []
    for row in rows:
        weight = float(row["weight_right"])
        check(0 <= weight <= 1 and np.isfinite(weight), "invalid interpolation weight")
        left, right = point(row, "left"), point(row, "right")
        n, r, route = ((1 - weight) * a + weight * b for a, b in zip(left, right))
        check(abs((n-r).sum() / reference_counts.sum() - route) < 1e-8,
              "interpolated document reduction disagrees with scalar replay")
        normal.append(n)
        replay.append(r)
        route_reference.append(route)
    return dict(normal=np.stack(normal), replay=np.stack(replay), counts=reference_counts,
                route_reference=np.asarray(route_reference), selection_digest=digest(rows),
                d0_content_sha256=reference_hash, d0_identity=json.dumps(reference_identity, sort_keys=True),
                n_base_eval_sets=len(bases), n_distinct_checkpoints=len(points))


def collect(rows, output):
    # Execute this module's definitions with the CSV rows embedded as a Python string
    # on ORCD. Stream one small compressed NPZ to our local directory; no cluster writes.
    source = Path(__file__).read_text().split('\nif __name__ == "__main__":', 1)[0]
    payload = source + "\nnp.savez_compressed(sys.stdout.buffer, **read_selected_documents(json.loads(" + repr(json.dumps(rows)) + ")))\n"
    # ZipFile needs a nonseekable stream with a tell() fallback, which NumPy's
    # savez_compressed supports. stderr stays separate from the binary stdout.
    temp = output.with_suffix(output.suffix + ".partial")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temp.open("wb") as stream:
            subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o",
                            f"ControlPath={Path.home()}/.ssh/cm_socket/orcd-%C", "hgo@orcd-login.mit.edu",
                            REMOTE_PYTHON, "-"], input=payload.encode(), stdout=stream, check=True)
        with np.load(temp, allow_pickle=False) as data:
            check(str(data["selection_digest"]) == digest(rows), "collector returned wrong selection identity")
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


def bootstrap_document_means(counts, document_sums, repetitions, random_seed, batch_size=256):
    """Token-weighted estimates under paired uniform draws of documents.

    For each replicate draw one shared multiplicity vector over documents, then
    apply to the numerator and denominator of every condition and contrast.
    """
    counts = np.asarray(counts, dtype=np.float64)
    document_sums = np.asarray(document_sums, dtype=np.float64)
    check(counts.ndim == 1 and len(counts) > 0 and np.all(counts > 0) and np.isfinite(counts).all()
          and document_sums.ndim == 2 and document_sums.shape[1] == len(counts)
          and np.isfinite(document_sums).all(), "invalid document bootstrap arrays")
    check(repetitions > 0 and batch_size > 0, "invalid bootstrap repetitions/batch size")
    n_docs = len(counts)
    probabilities = np.full(n_docs, 1 / n_docs)
    rng = np.random.default_rng(random_seed)
    boot = np.empty((repetitions, len(document_sums)), dtype=np.float64)
    for start in range(0, repetitions, batch_size):
        stop = min(start + batch_size, repetitions)
        draws = rng.multinomial(n_docs, probabilities, size=stop - start).astype(np.float64)
        boot[start:stop] = (draws @ document_sums.T) / (draws @ counts)[:, None]
    return document_sums.sum(axis=1) / counts.sum(), *np.percentile(boot, [2.5, 97.5], axis=0)


def analyze(rows, archive, repetitions, random_seed):
    validate_selections(rows)
    with np.load(archive, allow_pickle=False) as data:
        check(str(data["selection_digest"]) == digest(rows), "archive does not match current selections")
        counts = data["counts"]
        doc_sums = data["normal"] - data["replay"]
        check(doc_sums.shape == (len(rows), len(counts)) and np.allclose(
            doc_sums.sum(axis=1) / counts.sum(), data["route_reference"], rtol=0, atol=1e-8),
            "archive scalar/shape consistency failed")
        meta = dict(d0_documents=len(counts), d0_scored_documents=int(np.count_nonzero(counts)),
                    d0_scored_tokens=int(counts.sum()),
                    d0_content_sha256=str(data["d0_content_sha256"]),
                    n_base_eval_sets=int(data["n_base_eval_sets"]),
                    n_distinct_checkpoints=int(data["n_distinct_checkpoints"]),
                    replicates=repetitions, random_seed=random_seed)
    # Packing records can include zero-token documents. They contain no scored
    # data and are excluded from the uniform draws over contributing documents.
    scored = counts > 0
    check(np.all(counts >= 0) and scored.any() and np.all(doc_sums[:, ~scored] == 0),
          "unscored document has nonzero contribution")
    counts, doc_sums = counts[scored], doc_sums[:, scored]
    by_seed = {selection_key(row): values for row, values in zip(rows, doc_sums)}
    arm_keys = list(itertools.product(DATASETS, EXPERTS, OPTIMIZERS, OPTIMIZERS))
    arm_docs = {key: np.mean([by_seed[(*key, seed)] for seed in (1, 2, 3)], axis=0) for key in arm_keys}
    contrasts = list(itertools.product(DATASETS, EXPERTS, OPTIMIZERS))
    other = {"adamw": "muon", "muon": "adamw"}
    contrast_docs = [arm_docs[d, E, pre, other[pre]] - arm_docs[d, E, pre, pre] for d, E, pre in contrasts]
    numerator = np.stack([*arm_docs.values(), *contrast_docs])
    means, lower, upper = bootstrap_document_means(counts, numerator, repetitions, random_seed)
    metrics = [dict(mean=float(m), percentile_2_5=float(lo), percentile_97_5=float(hi),
                    n_ft_seeds=3, **meta) for m, lo, hi in zip(means, lower, upper)]
    arms = [dict(dataset=d, n_experts=E, pretrain_optimizer=pre, ft_optimizer=ft, **m)
            for (d, E, pre, ft), m in zip(arm_keys, metrics[:len(arm_keys)])]
    deltas = [dict(dataset=d, n_experts=E, pretrain_optimizer=pre, **m)
              for (d, E, pre), m in zip(contrasts, metrics[len(arm_keys):])]
    return arms, deltas


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "analyze"))
    parser.add_argument("export", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--repetitions", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=20261129)
    args = parser.parse_args()
    with (args.export / "matched_selections.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if args.mode == "collect":
        collect(rows, args.archive)
    else:
        arms, deltas = analyze(rows, args.archive, args.repetitions, args.random_seed)
        write_csv(args.export / "replay_document_intervals.csv", arms)
        write_csv(args.export / "replay_document_contrasts.csv", deltas)


if __name__ == "__main__":
    main()
