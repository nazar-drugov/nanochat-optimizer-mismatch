"""Collect verified checkpoint references and aligned document reductions.

Run where the saved evaluation directories are mounted:

    python -m scripts.router_mechanism_extract selected_runs.csv --out-dir analysis
    python -m scripts.router_mechanism_extract grid_runs.csv --out-dir grid --endpoint-only

states.csv keeps every measured checkpoint reference in each run and its own
predecessor, even where shorter branches share a physical state. state_id is
scoped to this extraction. Only paths sharing both device and inode are
deduplicated. A state can therefore have different predecessor IDs across
branch references. The first measurement has prev_step=0 and no predecessor
ID. In endpoint-only mode prev_step is the actual preceding measurement and
prev_state_id is empty.

The document bundles have a unique state_id axis and the ordered source
document axis (doc_rows, doc_counts, doc_identity). Document loss differences
are nats per scored token. F is normal minus base, R is normal minus replay,
W is replay minus base, and R0 is reverse replay minus base. D1 stores L,
base minus normal. flip_counts is an integer [state, document, layer] array.
All document reductions are zero where doc_counts is zero. Only aggregate
document results leave the source directory.
"""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.cross_sparsity_replay import check, ordered_doc_identity
from scripts.cross_sparsity_router import endpoint_layer, mean, read_json, write_csv


SPLITS = ("D0", "D1")
POINT_FIELDS = ("learning", "forgetting", "F_route", "F_fixed", "reverse_order", "loss_d0", "loss_d1")
BASE_FIELDS = ("base_loss_d0", "base_loss_d1")
KEY_FIELDS = ("n_experts", "dataset", "pretrain_optimizer", "ft_optimizer", "base_seed", "ft_seed", "steps", "lr")
SHARED_FIELDS = ("n_experts", "dataset", "pretrain_optimizer", "ft_optimizer", "base_seed", "ft_seed",
                 "lr", "checkpoint_step", "base_model_sha256", "attempt_id", "applied_lr", "train_data_sha256",
                 "tokens", *POINT_FIELDS, *BASE_FIELDS)


@dataclass
class BaseEvaluation:
    path: Path
    layers: list
    summary: dict
    identities: dict


@dataclass
class Checkpoint:
    row: dict
    base: BaseEvaluation
    flip_rate: dict


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def match(actual, expected, context, fields):
    for key in fields:
        check(actual.get(key) == expected[key], f"{context}: {key} differs from expected identity")


def agree(a, b, context, tolerance=1e-8):
    check(math.isclose(a, b, rel_tol=0, abs_tol=tolerance), f"{context}: {a!r} != {b!r}")


def read_manifest(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(rows, "empty analysis manifest")
    for row in rows:
        if not row.get("steps"):
            row["steps"] = row["horizon"]
        for name in ("n_experts", "base_seed", "ft_seed", "steps", "base_checkpoint_step"):
            row[name] = int(row[name])
        row["lr"] = float(row["lr"])
        check(math.isfinite(row["lr"]) and row["lr"] > 0, f"invalid LR: {row}")
        check(row["source_run"] and row["base_model_sha256"], f"missing checkpoint identity: {row}")
        if not row.get("run_id"):
            row["run_id"] = digest({key: row[key] for key in (*KEY_FIELDS, "source_run")})[:24]
    for keys in [("run_id",), ("source_run",), KEY_FIELDS]:
        check(len({tuple(row[key] for key in keys) for row in rows}) == len(rows),
              f"duplicate manifest run for {keys}")
    return sorted(rows, key=lambda row: row["run_id"])


def schedule(step, previous, horizon, warmup, decay):
    # Training passes step - 1 to nanochat.train_config.wsd_lr_multiplier.
    # The first update after the nominal decay boundary still has full LR.
    boundary = horizon - decay
    last_peak_step = min(horizon, boundary + 1)
    warmup_updates = max(0, min(step, warmup) - previous)
    constant_updates = max(0, min(step, last_peak_step) - max(previous, warmup))
    decay_updates = max(0, step - max(previous, last_peak_step))
    if step <= warmup:
        phase, multiplier = "warmup", step / warmup
    elif step <= last_peak_step:
        phase, multiplier = "constant", 1.0
    else:
        phase, multiplier = "decay", (horizon - step + 1) / decay
    phases = [p for p, n in (("warmup", warmup_updates), ("constant", constant_updates),
                             ("decay", decay_updates)) if n]
    check(sum((warmup_updates, constant_updates, decay_updates)) == step - previous,
          "invalid interval schedule")
    return {"phase": phase, "lr_multiplier": multiplier, "decay_boundary_step": boundary,
            "interval_phase": phases[0] if len(phases) == 1 else "mixed",
            "interval_warmup_updates": warmup_updates, "interval_constant_updates": constant_updates,
            "interval_decay_updates": decay_updates}


def read_run(manifest, bases):
    source = Path(manifest["source_run"])
    config = read_json(source / "config.json")
    result = read_json(source / "result.json")
    horizon = manifest["steps"]
    check(config["stage"] == "finetune" and result["status"] == "completed" and
          result["steps"] == result["steps_completed"] == config["steps"] == horizon,
          f"{source}: invalid stage or incomplete run")
    logical_base = f"e{manifest['n_experts']}-main-{manifest['pretrain_optimizer']}-s{manifest['base_seed']}"
    cell = {"run": source.name, "base_run": logical_base, "ft_steps": horizon, "ft_dataset": manifest["dataset"],
            "seed": manifest["ft_seed"], **{key: manifest[key] for key in
                                             ("n_experts", "pretrain_optimizer", "ft_optimizer", "lr")}}
    match(config["cell"], cell, source, cell)
    match(result, cell, source, cell)
    pin = config["base"]
    match(pin, {"model_sha256": manifest["base_model_sha256"], "step": manifest["base_checkpoint_step"]},
          source, ("model_sha256", "step"))
    match(pin["user_config"], {"seed": manifest["base_seed"], "optimizer_name": manifest["pretrain_optimizer"]},
          source, ("seed", "optimizer_name"))
    checkpoint_run = pin.get("checkpoint_run", Path(pin["dir"]).name)
    check(checkpoint_run == manifest.get("base_checkpoint_run", checkpoint_run) and
          pin.get("logical_run", logical_base) == logical_base and
          config["model_config"]["n_experts"] == manifest["n_experts"],
          f"{source}: pretraining checkpoint or model mismatch")
    match(result, config, source, ("warmup_steps", "decay_steps"))
    attempt = config.get("attempt_id")
    check(attempt == result.get("attempt_id") and config.get("soft_router") == result.get("soft_router"),
          f"{source}: attempt or soft capture provenance differs")
    warmup, decay = config["warmup_steps"], config["decay_steps"]
    check(0 <= warmup <= horizon - decay <= horizon and 0 <= decay <= horizon,
          f"{source}: invalid warmup/decay schedule")
    curve = result["curve"]
    steps = [point["step"] for point in curve]
    check(steps and steps == sorted(set(steps)) == config["checkpoint_steps"] and
          steps[0] > 0 and steps[-1] == horizon, f"{source}: invalid measurement schedule")
    for key in POINT_FIELDS:
        if manifest.get(key):
            agree(curve[-1][key], float(manifest[key]), f"{source}: selected endpoint {key}")
    for key in ("learning", "forgetting"):
        agree(curve[-1][key], result[f"final_{key}"], f"{source}: result endpoint {key}")

    base_dir = (source.parent / "base").resolve(strict=True)
    identities = {split: {key: value for key, value in config["data"]["eval_sets"][split].items() if key != "file"}
                  for split in SPLITS}
    check(all(identity["packing"] == "bestfit" and 0 < identity["scored_tokens"] <=
              identity["rows"] * identity["seq_len"] for identity in identities.values()),
          f"{source}: invalid evaluation packing or shape")
    layers = config["moe_layer_indices"]
    summary = bases[base_dir].summary if base_dir in bases else read_json(base_dir / "base_metrics.json")
    match(summary, {"base_run": logical_base, "base_step": pin["step"], "ft_dataset": manifest["dataset"]},
          base_dir, ("base_run", "base_step", "ft_dataset"))
    check(layers and set(map(str, layers)) == set(summary["layers"]), f"{source}: inconsistent evaluation layers")
    base = bases.setdefault(base_dir, BaseEvaluation(base_dir, layers, summary, identities))
    check(base.layers == layers and base.identities == identities, f"{source}: inconsistent shared base protocol")
    for key in BASE_FIELDS:
        if manifest.get(key):
            agree(summary[key[5:]], float(manifest[key]), f"{source}: {key}")
    token_batch = config["args"]["total_batch_size"]
    check(token_batch > 0 and bool(config["data"]["ft_train_files"]), f"{source}: missing training data identity")
    return result, config, cell, base, token_batch


def read_metrics(source, cell, steps, token_batch):
    measured = defaultdict(dict)
    with (source / "metrics.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            step = row["step"]
            if step not in steps:
                continue
            match(row, cell, source, cell)
            key = (row["eval_set"], row["layer"])
            check(key not in measured[step] and row["tokens"] == step * token_batch,
                  f"{source}: duplicate or misaligned metric {step}, {key}")
            measured[step][key] = row
    return measured


def scalar_metrics(rows, base, point, n_experts, context):
    required = {(split, layer) for split in SPLITS for layer in [-1, *base.layers]}
    check(set(rows) == required, f"{context}: missing or unexpected metric records")
    for key in POINT_FIELDS:
        agree(point[key], rows[("D0", -1)][key], f"{context}: checkpoint {key}")
    agree(point["loss_d1"], rows[("D1", -1)]["loss"], f"{context}: D1 loss")
    agree(point["learning"], rows[("D1", -1)]["learning"], f"{context}: D1 learning")
    agree(point["forgetting"], point["loss_d0"] - base.summary["loss_d0"], f"{context}: D0 baseline")
    agree(point["learning"], base.summary["loss_d1"] - point["loss_d1"], f"{context}: D1 baseline")
    agree(point["forgetting"], point["F_route"] + point["F_fixed"], f"{context}: replay decomposition")
    scalars, rates = {}, {}
    for split, opposite in (("D0", "D1"), ("D1", "D0")):
        prefix = split.lower()
        identity = base.identities[split]
        total = identity["rows"] * identity["seq_len"]
        layer_stats = []
        for layer in base.layers:
            base_layer = base.summary["layers"][str(layer)]
            log = rows[(split, layer)]
            try:
                reduced = endpoint_layer(log, base_layer, rows[(opposite, layer)],
                                         base_layer[f"load_{opposite.lower()}"], split, n_experts, total)
            except AssertionError as exc:
                raise ValueError(f"{context}: invalid metrics for {split}, layer {layer}") from exc
            reduced["chance_flip_rate"] = log["chance_flip_rate"]
            reduced.update({key: value for key, value in log.items()
                            if key.startswith("soft_") and key.endswith("_mean")})
            layer_stats.append(reduced)
        keys = sorted({key for layer in layer_stats for key in layer})
        for key in keys:
            scalars[f"{prefix}_{key}"] = mean(layer.get(key) for layer in layer_stats)
        for key, value in rows[(split, -1)].items():
            if key.startswith(f"soft_{prefix}_"):
                layer_mean = scalars[f"{prefix}_soft_{key.removeprefix(f'soft_{prefix}_')}"]
                check(point.get(key) == value, f"{context}: {key} differs from curve")
                if value is None or layer_mean is None:
                    check(value is layer_mean, f"{context}: missing layer summary for {key}")
                else:
                    agree(value, layer_mean, f"{context}: layer mean for {key}")
        rates[split] = [row["flip_rate"] for row in layer_stats]
    return scalars, rates


def scan(manifest_rows, endpoint_only=False):
    """Return checkpoint references and one physical state record per hard link."""
    references, physical, bases = [], {}, {}
    eval_by_split, train_by_dataset, baseline_by_model, paired_streams = {}, {}, {}, {}
    for manifest in manifest_rows:
        source = Path(manifest["source_run"])
        result, config, cell, base, token_batch = read_run(manifest, bases)
        dataset = manifest["dataset"]
        train_hash = digest(config["data"]["ft_train_files"])
        check(train_by_dataset.setdefault(dataset, train_hash) == train_hash, f"{source}: training data differs")
        fingerprint = result["data_fingerprint"]
        stream_key = (dataset, manifest["ft_seed"], manifest["steps"], token_batch)
        check(isinstance(fingerprint, int) and paired_streams.setdefault(stream_key, fingerprint) == fingerprint,
              f"{source}: final training stream fingerprint differs for {stream_key}")
        for split, tag in (("D0", "D0"), ("D1", dataset)):
            identity = base.identities[split]
            check(eval_by_split.setdefault(tag, identity) == identity, f"{source}: {split} evaluation differs")
            loss = base.summary[f"loss_{split.lower()}"]
            key = (tag, manifest["base_model_sha256"])
            agree(loss, baseline_by_model.setdefault(key, loss), f"{source}: repeated {split} base")
        curve = result["curve"]
        selected = curve[-1:] if endpoint_only else curve
        measured = read_metrics(source, cell, {point["step"] for point in selected}, token_batch)
        previous_id = ""
        previous_step = curve[-2]["step"] if endpoint_only and len(curve) > 1 else 0
        for point in selected:
            step = point["step"]
            path = source / f"ckpt_{step:06d}.npz"
            stat = path.stat()
            check(path.is_file() and stat.st_size > 0 and point["tokens"] == step * token_batch,
                  f"{path}: missing arrays or inconsistent scored-step reference")
            physical_key = (stat.st_dev, stat.st_ino)
            state_id = physical[physical_key].row["state_id"] if physical_key in physical else digest(
                [manifest["run_id"], step])[:24]
            timing = schedule(step, previous_step, manifest["steps"], config["warmup_steps"], config["decay_steps"])
            scalars, flip_rate = scalar_metrics(measured[step], base, point, manifest["n_experts"], path)
            row = {**manifest, "state_id": state_id, "checkpoint_step": step, "checkpoint_path": str(path),
                   "base_dir": str(base.path), "base_checkpoint_run": config["base"].get(
                       "checkpoint_run", Path(config["base"]["dir"]).name),
                   "prev_state_id": previous_id, "prev_step": previous_step, "interval_steps": step - previous_step,
                   "checkpoint_device": stat.st_dev, "checkpoint_inode": stat.st_ino,
                   "attempt_id": config.get("attempt_id") or "", "soft_capture": bool(config.get("soft_router")),
                   "base_loss_d0": base.summary["loss_d0"], "base_loss_d1": base.summary["loss_d1"],
                   "train_data_sha256": train_hash, "final_data_fingerprint": fingerprint,
                   "d0_source_sha256": base.identities["D0"]["sha256"], "d1_source_sha256": base.identities["D1"]["sha256"],
                   "warmup_steps": config["warmup_steps"], "decay_steps": config["decay_steps"],
                   "applied_lr": manifest["lr"] * timing["lr_multiplier"], **timing,
                   "tokens": point["tokens"], "train_loss": point.get("train_loss"),
                   **{key: point[key] for key in POINT_FIELDS}, **scalars}
            if physical_key in physical:
                existing = physical[physical_key]
                match(row, existing.row, path, (*SHARED_FIELDS, *scalars))
                check(base.path == existing.base.path and flip_rate == existing.flip_rate,
                      f"{path}: hard-linked checkpoints disagree on base or per-layer flips")
            else:
                physical[physical_key] = Checkpoint(row, base, flip_rate)
            references.append(row)
            previous_step, previous_id = step, state_id
    copies = Counter(row["state_id"] for row in references)
    for row in references:
        row["n_checkpoint_refs"] = copies[row["state_id"]]
    states = list(physical.values())
    check(len({state.row["state_id"] for state in states}) == len(states), "state ID collision")
    return references, states


def validate_loss(array, counts, context):
    check(array.shape == counts.shape and np.isfinite(array).all() and np.all(array >= 0)
          and np.all(array[counts == 0] == 0), f"{context}: invalid per-document loss")
    return array.astype(np.float64, copy=False)


def load_base_documents(base, split):
    key = split.lower()
    identity = base.identities[split]
    with np.load(base.path / "base_arrays.npz", allow_pickle=False) as bundle:
        raw = bundle[f"{key}_doc_tokens"]
        check(raw.ndim == 1 and np.isfinite(raw).all() and np.all(raw >= 0)
              and np.all(raw <= identity["scored_tokens"]), f"{base.path}: invalid {split} document counts")
        counts = raw.astype(np.int64)
        check(np.array_equal(raw, counts) and len(counts) == identity["documents"]
              and counts.sum() == identity["scored_tokens"], f"{base.path}: {split} scored token count mismatch")
        loss = validate_loss(bundle[f"{key}_doc_loss"], counts, base.path)
        check(np.array_equal(bundle["layers"], base.layers), f"{base.path}: base layer order mismatch")
    agree(loss.sum() / counts.sum(), base.summary[f"loss_{key}"], f"{base.path}: {split} base reduction")
    path = base.path / f"eval_set_{split}.pt"
    content_hash = ordered_doc_identity(path, identity, counts)
    return path, counts, content_hash, loss


def per_doc(values, counts):
    return np.divide(values, counts, out=np.zeros_like(values), where=counts > 0)


def load_point_documents(saved, state, split, counts, baseline):
    row = state.row
    path = row["checkpoint_path"]
    check(np.array_equal(saved["layers"], state.base.layers), f"{path}: checkpoint layer order mismatch")
    key = split.lower()
    normal = validate_loss(saved[f"{key}_doc_loss"], counts, path)
    total = counts.sum()
    agree(normal.sum() / total, row[f"loss_{key}"], f"{path}: {split} loss reduction")
    if split == "D0":
        replay = validate_loss(saved["d0_doc_loss_replay"], counts, path)
        reverse = validate_loss(saved["d0_doc_loss_reverse"], counts, path)
        differences = {"F": normal - baseline, "R": normal - replay, "W": replay - baseline, "R0": reverse - baseline}
        targets = {"F": "forgetting", "R": "F_route", "W": "F_fixed", "R0": "reverse_order"}
    else:
        differences, targets = {"L": baseline - normal}, {"L": "learning"}
    for name, value in differences.items():
        agree(value.sum() / total, row[targets[name]], f"{path}: {name} reduction")
    flips = saved[f"{key}_doc_flips"]
    check(flips.shape == (len(counts), len(state.base.layers)) and np.isfinite(flips).all()
          and np.all(flips >= 0) and np.all(flips <= counts[:, None]) and np.all(flips == np.floor(flips))
          and np.allclose(flips.sum(axis=0) / total, state.flip_rate[split], atol=1e-10, rtol=0),
          f"{path}: {split} document flip counts disagree with scored hard-route rates")
    return {**{name: per_doc(values, counts) for name, values in differences.items()},
            "base_nll": per_doc(baseline, counts), "flip_counts": flips}


def collect_documents(states, out_dir):
    import torch

    subsets = {"D0": states, **{dataset: [state for state in states if state.row["dataset"] == dataset]
                                for dataset in sorted({state.row["dataset"] for state in states})}}
    for tag, selected in subsets.items():
        split = "D0" if tag == "D0" else "D1"
        base_documents, by_model = {}, {}
        reference = None
        for index, state in enumerate(selected):
            base = state.base
            if base.path not in base_documents:
                path, counts, content_hash, loss = load_base_documents(base, split)
                if reference is None:
                    reference = (counts, content_hash, base.identities[split], base.layers)
                    doc_rows = torch.load(path, map_location="cpu", weights_only=True)["doc_rows"].numpy()
                    bundle = {"state_ids": np.asarray([p.row["state_id"] for p in selected]),
                              "doc_counts": counts, "doc_rows": doc_rows, "doc_identity": content_hash,
                              "eval_identity_json": canonical_json(base.identities[split]), "layer_ids": np.asarray(base.layers)}
                    shape = len(selected), len(counts)
                    for key in (("F", "R", "W", "R0", "base_nll") if split == "D0" else ("L", "base_nll")):
                        bundle[key] = np.empty(shape, dtype=np.float64)
                    bundle["flip_counts"] = np.empty((*shape, len(base.layers)), dtype=np.uint32)
                else:
                    check(np.array_equal(reference[0], counts) and
                          reference[1:] == (content_hash, base.identities[split], base.layers),
                          f"{path}: {split} exact ordered evaluation content or layer order differs")
                sha = state.row["base_model_sha256"]
                model_reference = by_model.setdefault(sha, loss)
                check(np.allclose(loss, model_reference, rtol=0, atol=1e-8),
                      f"{path}: {split} loss arrays differ for the same pretrained weights")
                base_documents[base.path] = loss
            with np.load(state.row["checkpoint_path"], allow_pickle=False) as saved:
                values = load_point_documents(saved, state, split, reference[0], base_documents[base.path])
            for key, value in values.items():
                bundle[key][index] = value
        filename = "documents_d0.npz" if split == "D0" else f"documents_d1_{tag}.npz"
        np.savez_compressed(out_dir / filename, **bundle)
        del bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--metadata-only", action="store_true", help="validate curves and emit state CSV without opening NPZs")
    parser.add_argument("--endpoint-only", action="store_true", help="produce endpoint state CSV only, for the complete LR grid")
    args = parser.parse_args()
    manifest = read_manifest(args.manifest)
    rows, states = scan(manifest, args.endpoint_only)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".router-collect-", dir=args.out_dir) as temporary:
        temporary = Path(temporary)
        if not (args.metadata_only or args.endpoint_only):
            collect_documents(states, temporary)
        write_csv(temporary / "states.csv", rows)
        for path in temporary.iterdir():
            path.replace(args.out_dir / path.name)
    print(f"{len(manifest)} runs, {len(rows)} checkpoint references, {len(states)} unique physical states")


if __name__ == "__main__":
    main()
