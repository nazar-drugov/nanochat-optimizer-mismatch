"""Reduce saved scored-token routes and expert exposure for audited FT states.

Reads the mechanism state manifest alongside its saved evaluation arrays. Token
outputs are histograms or means over positions, with no token IDs or text.
"""

import argparse
from contextlib import ExitStack
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import math
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.cross_sparsity_replay import ordered_doc_identity
from scripts.cross_sparsity_router import load_metrics, read_csv, read_json


SPLITS = ("D0", "D1")
STATE_KEY = ("state_id", "eval_set", "checkpoint_step", "n_experts", "n_tokens", "n_layers")
INTERVAL_KEY = ("state_id", "prev_state_id", "eval_set", "checkpoint_step", "prev_step",
                "n_experts", "n_tokens", "n_layers")
STATE_METRICS = ("displacement_fraction", "maxvio", "maxvio_change", "load_cv", "load_entropy_norm",
                 "load_tv_uniform", "load_tv_base", "excess_flip_fraction", "chance_normalized_flip_fraction")
INTERVAL_METRICS = ("adjacent_flip_fraction", "previous_displacement_fraction", "current_displacement_fraction",
                    "persistent_nonbase_fraction", "return_to_base_fraction", "new_displacement_fraction",
                    "lateral_flip_fraction", "adjacent_marginal_tv", "adjacent_excess_flip_fraction",
                    "adjacent_chance_normalized_flip_fraction")
DOC_FIELDS = ("overload_loo", "base_overload_loo", "overload_change_loo", "expert_update",
              "ft_load_over_uniform_base_routes")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def divide(numer, denom):
    numer, denom = np.asarray(numer), np.asarray(denom)
    out = np.full(np.broadcast_shapes(numer.shape, denom.shape), np.nan)
    return np.divide(numer, denom, where=denom > 0, out=out)


def transition_counts(before, after, n_experts):
    """Paired route table; row is base expert and column is current expert."""
    pairs = before.astype(np.int32) * n_experts + after
    return np.bincount(pairs, minlength=n_experts**2).reshape(n_experts, n_experts)


def doc_expert_counts(doc_index, routes, n_docs, n_experts):
    pairs = doc_index * n_experts + routes
    return np.bincount(pairs, minlength=n_docs*n_experts).reshape(n_docs, n_experts)


def overload_exposure(doc_routes, counts):
    """Mean E*p_e-1 of current assignments within each scored document.

    Estimate p_e using only scored positions outside the focal document.
    """
    n_experts = doc_routes.shape[1]
    out_counts = doc_routes.sum(axis=0) - doc_routes
    leave_out = divide(out_counts, (counts.sum() - counts)[:, None])
    return divide(np.sum(doc_routes * (n_experts*leave_out-1), axis=1), counts)


def route_events(base, previous, current):
    """Classify paired hard assignments at two consecutive measured states."""
    old_displaced, displaced = previous != base, current != base
    flip = previous != current
    return {
        "adjacent_flip": flip,
        "previous_displacement": old_displaced,
        "current_displacement": displaced,
        "persistent_nonbase": displaced & ~flip,
        "return_to_base": old_displaced & ~displaced,
        "new_displacement": displaced & ~old_displaced,
        "lateral_flip": old_displaced & displaced & flip,
    }


def coflip_fraction(histogram):
    """Average over tokens and unordered distinct layer pairs that both flip."""
    layers = len(histogram)-1
    k = np.arange(layers+1)
    possible = histogram.sum()*layers*(layers-1)
    return float(histogram @ (k*(k-1)) / possible) if possible else None


def load_eval(base_dir, split, config, counts):
    import torch

    path = base_dir / f"eval_set_{split}.pt"
    identity = ordered_doc_identity(path, config, counts)
    packed = torch.load(path, map_location="cpu", weights_only=True)
    ids = packed["doc_ids"].numpy()
    positions = np.flatnonzero(ids.ravel() >= 0)
    return {"shape": ids.shape, "positions": positions, "doc_index": ids.ravel()[positions],
            "doc_counts": counts, "doc_rows": packed["doc_rows"].numpy(), "doc_identity": identity}


def masked_routes(saved, split, info, layers, n_experts):
    key = split.lower()+"_routes"
    if key not in saved:
        return None
    routes = saved[key]
    require(routes.shape == (len(layers), *info["shape"]) and routes.dtype.kind in "ui",
            f"{split} route shape or dtype mismatch")
    masked = routes.reshape(len(layers), -1)[:, info["positions"]]
    require(masked.max() < n_experts and masked.min() >= 0, f"{split} expert id out of range")
    return np.ascontiguousarray(masked, dtype=np.uint8)


def sample_probs(saved, split, n_experts, info, routes, base_info):
    """Decode the same saved sample at base and current states into probabilities."""
    prefix = split.lower()+"_soft_sample_"
    if prefix+"positions_sha256" not in saved:
        return None
    stated_hash = saved[prefix+"positions_sha256"].item()
    if base_info is None:
        positions = saved[prefix+"positions"]
        sample_idx = np.searchsorted(info["positions"], positions)
        require(positions.ndim == 1 and positions.dtype.kind in "ui" and np.all(np.diff(positions) > 0)
                and np.all(sample_idx < len(info["positions"]))
                and np.array_equal(info["positions"][sample_idx], positions)
                and np.array_equal(info["doc_index"][sample_idx], saved[prefix+"doc_ids"]),
                f"{split} soft sample does not align with scored positions")
        actual = hashlib.sha256(positions.astype("<i8", copy=False).tobytes()).hexdigest()
        require(stated_hash == actual, f"{split} soft sample position hash mismatch")
    else:
        actual, sample_idx, _ = base_info
        require(stated_hash == actual, f"{split} soft sample changed across states")
    logits = saved[prefix+"logits"]
    has_logits = logits.shape[1] > 0
    values = logits if has_logits else saved[prefix+"probs"]
    require(values.ndim == 3 and values.shape[0] == len(routes) and values.shape[2] == n_experts
            and np.isfinite(values).all(), f"{split} malformed soft sample")
    require(values.shape[1] == len(sample_idx), f"{split} soft sample count mismatch")
    if n_experts == 1:
        # Raw logits retain their sampled positions at E1. Preserve those
        # coordinates for checkpoint validation, with no probability geometry.
        return actual, sample_idx, values[:, :0, :]
    if has_logits:
        probs = np.exp(values - values.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
    else:
        probs = values
        require(np.all(probs >= 0) and np.allclose(probs.sum(axis=-1), 1, atol=2e-6, rtol=0),
                f"{split} saved soft probabilities invalid")
    return actual, sample_idx, probs


def log_term(x):
    """x log(x) with the continuous value zero at x=0."""
    return x*np.log(x, out=np.zeros_like(x), where=x > 0)


def soft_summary(before, current, choices, flip):
    """Per-sample probability geometry and current confidence by flip status."""
    mix = (before+current)/2
    js = (.5*(log_term(before)+log_term(current))-log_term(mix)).sum(axis=-1)
    gate = np.take_along_axis(current, choices[:, None], axis=-1)[:, 0]
    top2 = np.partition(current, -2, axis=-1)[:, -2:]
    return {"soft_sample_n": len(current), "soft_sample_flip_n": int(flip.sum()),
            "sample_js_nats": float(np.clip(js, 0, math.log(2)).mean()),
            "sample_tv": float(.5*np.abs(current-before).sum(axis=-1).mean()),
            "sample_entropy_nats": float(-log_term(current).sum(axis=-1).mean()),
            "sample_top2_margin": float((top2[:, 1]-top2[:, 0]).mean()),
            "sample_gate": float(gate.mean()),
            "sample_gate_flipped": float(gate[flip].mean()) if flip.any() else None,
            "sample_gate_retained": float(gate[~flip].mean()) if not flip.all() else None}


SOFT_METRICS = ("soft_sample_n", "soft_sample_flip_n", "sample_js_nats", "sample_tv", "sample_entropy_nats",
                "sample_top2_margin", "sample_gate", "sample_gate_flipped", "sample_gate_retained")


def average_layers(layers, fields):
    out = {}
    for name in fields:
        values = [r[name] for r in layers if r.get(name) is not None]
        out[name] = float(np.mean(values)) if values else None
    return out


def state_layer(record, before_share, n_tokens, n_experts, before=None, current=None):
    current_share = np.asarray(record["load"])
    require(current_share.shape == before_share.shape == (n_experts,), "bad hard load vector shape")
    now = load_metrics(current_share)
    displacement = record["flip_rate"]
    drift = .5*np.abs(before_share-current_share).sum()
    chance = 1-before_share @ current_share
    require(0 <= displacement <= 1 and displacement+1e-8 >= drift
            and math.isclose(drift, record["tv"], rel_tol=0, abs_tol=1e-8)
            and math.isclose(now["maxvio"], record["maxvio"], rel_tol=0, abs_tol=1e-8),
            "saved layer metrics disagree with marginal loads")
    table = None
    if before is not None and current is not None:
        table = transition_counts(before, current, n_experts)
        require(np.allclose(table.sum(axis=1)/n_tokens, before_share, rtol=0, atol=1e-8)
                and np.allclose(table.sum(axis=0)/n_tokens, current_share, rtol=0, atol=1e-8)
                and math.isclose(1-np.trace(table)/n_tokens, displacement, rel_tol=0, abs_tol=1e-8),
                "raw paired routes disagree with saved scored-token layer metrics")
    return {"displacement_fraction": displacement, "maxvio": now["maxvio"],
            "maxvio_change": now["maxvio"]-(n_experts*before_share.max()-1),
            "load_cv": now["load_cv"], "load_entropy_norm": now["load_entropy_norm"],
            "load_tv_uniform": now["load_tv_uniform"], "load_tv_base": drift,
            "excess_flip_fraction": max(displacement-drift, 0),
            "chance_normalized_flip_fraction": displacement/chance if chance > 0 else None}, table


def expert_rows(train_record, record, before_share, n_tokens, table):
    e_count = len(before_share)
    rho = np.asarray(train_record["rho"], dtype=np.float64)
    training = np.asarray(train_record["ft_tokens_per_expert"])
    require(rho.shape == training.shape == (e_count,) and np.isfinite(rho).all() and np.all(rho >= 0)
            and np.all(training >= 0) and training.dtype.kind in "ui"
            and training.sum() == train_record["tokens"] and training.sum() > 0, "expert training counters invalid")
    load_share = np.asarray(record["load"])
    base_counts = np.rint(before_share*n_tokens).astype(np.int64)
    current_counts = np.rint(load_share*n_tokens).astype(np.int64)
    require(np.allclose(base_counts/n_tokens, before_share, rtol=0, atol=1e-8)
            and np.allclose(current_counts/n_tokens, load_share, rtol=0, atol=1e-8)
            and base_counts.sum() == current_counts.sum() == n_tokens, "expert load cannot recover integer counts")
    for expert in range(e_count):
        start, end = base_counts[expert], current_counts[expert]
        retained = table[expert, expert] if table is not None else None
        yield {"expert": expert, "base_count": start, "current_count": end, "base_load": before_share[expert],
               "current_load": load_share[expert], "load_change": load_share[expert]-before_share[expert],
               "retained_count": retained, "leave_count": start-retained if retained is not None else None,
               "enter_count": end-retained if retained is not None else None,
               "retention_fraction": retained/start if retained is not None and start else None,
               "transition_to_expert_counts": json.dumps(table[expert].tolist()) if table is not None else None,
               "relative_weight_update": rho[expert], "cumulative_ft_count": training[expert],
               "cumulative_ft_share": training[expert]/training.sum()}


EXPERT_FIELDS = ("expert", "base_count", "current_count", "base_load", "current_load", "load_change",
                 "retained_count", "leave_count", "enter_count", "retention_fraction", "transition_to_expert_counts",
                 "relative_weight_update", "cumulative_ft_count", "cumulative_ft_share")


def base_routes(base_dir, source_run, n_experts):
    config = read_json(source_run / "config.json")["data"]["eval_sets"]
    records = read_json(base_dir / "base_metrics.json")["layers"]
    out = {}
    with np.load(base_dir / "base_arrays.npz", allow_pickle=False) as saved:
        layers = saved["layers"].tolist()
        require(layers and len(layers) < 256 and len(set(layers)) == len(layers), f"invalid router layer list: {base_dir}")
        for split in SPLITS:
            counts = saved[split.lower()+"_doc_tokens"].astype(np.int64)
            require(counts.ndim == 1 and counts.sum() == config[split]["scored_tokens"]
                    and len(counts) == config[split]["documents"], f"{split} invalid saved document counts")
            info = load_eval(base_dir, split, config[split], counts)
            routes = masked_routes(saved, split, info, layers, n_experts)
            info["routes"] = routes
            info["soft"] = sample_probs(saved, split, n_experts, info, routes, None) if routes is not None else None
            info["load"] = np.asarray([records[str(layer)]["load_"+split.lower()] for layer in layers])
            out[split] = info
    d0 = out["D0"]
    require(d0["routes"] is not None, f"missing base D0 routes: {base_dir}")
    d0["base_doc_routes"] = [doc_expert_counts(d0["doc_index"], route, len(d0["doc_counts"]), n_experts)
                             for route in d0["routes"]]
    d0["base_overload_loo"] = np.mean([overload_exposure(c, d0["doc_counts"]) for c in d0["base_doc_routes"]], axis=0)
    return layers, out


def checkpoint_routes(path, layers, base, n_experts):
    with np.load(path, allow_pickle=False) as saved:
        require(saved["layers"].tolist() == layers, f"checkpoint layer mismatch: {path}")
        out = {}
        for split in SPLITS:
            info = base[split]
            routes = masked_routes(saved, split, info, layers, n_experts)
            if routes is None:
                continue
            require(info["soft"] is not None or split.lower()+"_soft_sample_positions_sha256" not in saved,
                    f"{path}: checkpoint soft routes lack matching {split} base sample")
            flips = saved[split.lower()+"_doc_flips"]
            require(flips.shape == (len(info["doc_counts"]), len(layers)), f"{path}: bad {split} document flip shape")
            out[split] = {"routes": routes, "soft": sample_probs(saved, split, n_experts, info, routes, info["soft"]),
                          "doc_flips": flips}
        return out


def read_layers(source_run):
    by_state = {}
    with (source_run / "metrics.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            layer = record["layer"]
            if layer >= 0:
                key = (record["step"], record["eval_set"], layer)
                require(key not in by_state, f"duplicate layer record {key} in {source_run}")
                by_state[key] = record
    return by_state


def distributions(hist_counts, histogram_writer, key, kind):
    for changed_layers, count in enumerate(hist_counts):
        histogram_writer.writerow({**key, "kind": kind, "changed_layers": changed_layers, "token_count": count})


def state_summary(writers, key, layers, info, capture, records, d0_records):
    split = key["eval_set"]
    tokens, n_experts = key["n_tokens"], key["n_experts"]
    before = info["routes"]
    current = capture["routes"] if capture is not None else None
    base_soft = info["soft"]
    current_soft = capture["soft"] if capture is not None else None
    have_sample = base_soft is not None and current_soft is not None and current_soft[2].shape[1] > 0
    displacement_counts = np.zeros(tokens, dtype=np.uint8) if current is not None else None
    all_layers = []
    doc = {name: [] for name in DOC_FIELDS if name not in ("base_overload_loo", "overload_change_loo")}
    for i, layer in enumerate(layers):
        start = before[i] if before is not None else None
        end = current[i] if current is not None else None
        record = records[i]
        shares = info["load"][i]
        metrics, table = state_layer(record, shares, tokens, n_experts, start, end)
        layer_key = {**key, "layer": layer}
        if end is not None:
            require(start is not None, f"checkpoint raw routes have no base routes for {split}")
            flip = start != end
            displacement_counts += flip
            doc_flips = np.bincount(info["doc_index"][flip], minlength=len(info["doc_counts"]))
            require(np.array_equal(doc_flips, capture["doc_flips"][:, i]), "raw routes disagree with saved document flips")
            if have_sample:
                sample = current_soft[1]
                metrics.update(soft_summary(base_soft[2][i], current_soft[2][i], end[sample], flip[sample]))
        for row in expert_rows(d0_records[i], record, shares, tokens, table):
            writers["expert"].writerow({**layer_key, **row})
        writers["layer"].writerow({**layer_key, **metrics})
        all_layers.append(metrics)
        if split == "D0":
            counts = info["doc_counts"]
            doc_end = doc_expert_counts(info["doc_index"], end, len(counts), n_experts)
            rho = d0_records[i]["rho"]
            train = np.asarray(d0_records[i]["ft_tokens_per_expert"])
            doc_start = info["base_doc_routes"][i]
            doc["overload_loo"].append(overload_exposure(doc_end, counts))
            doc["expert_update"].append(divide(doc_start @ rho, counts))
            doc["ft_load_over_uniform_base_routes"].append(divide(doc_start @ (n_experts*train/train.sum()-1), counts))
    summary = average_layers(all_layers, STATE_METRICS+SOFT_METRICS)
    histogram = None
    if displacement_counts is not None:
        histogram = np.bincount(displacement_counts, minlength=len(layers)+1)
        distributions(histogram, writers["token"], {**key, "prev_state_id": None}, "base_displacement")
    writers["state"].writerow({**key, **summary, "base_coflip_fraction": coflip_fraction(histogram) if histogram is not None else None})
    if split != "D0":
        return None
    exposures = {name: np.mean(layer_values, axis=0) for name, layer_values in doc.items()}
    exposures["base_overload_loo"] = info["base_overload_loo"]
    exposures["overload_change_loo"] = exposures["overload_loo"]-exposures["base_overload_loo"]
    return exposures


def interval_summary(writers, key, layers, info, old, current, old_loads, current_loads):
    before = info["routes"]
    tokens, n_experts = key["n_tokens"], key["n_experts"]
    counted = ("adjacent_flip", "persistent_nonbase", "return_to_base", "new_displacement", "lateral_flip")
    events_per_token = {name: np.zeros(tokens, dtype=np.uint8) for name in counted}
    by_layer = []
    doc_index, counts = info["doc_index"], info["doc_counts"]
    doc_flip_count = np.zeros(len(counts), dtype=np.int64)
    for i, layer in enumerate(layers):
        start, previous, end = before[i], old["routes"][i], current["routes"][i]
        events = route_events(start, previous, end)
        flip = events["adjacent_flip"]
        require(np.array_equal(flip, events["return_to_base"] | events["lateral_flip"] | events["new_displacement"]),
                "adjacent flip classifications do not conserve tokens")
        for name in counted:
            events_per_token[name] += events[name]
        means = {name+"_fraction": float(values.mean()) for name, values in events.items()}
        old_share, new_share = old_loads[i], current_loads[i]
        marginal_tv = .5*np.abs(old_share-new_share).sum()
        chance = 1-old_share @ new_share
        adjacent_flip = means["adjacent_flip_fraction"]
        require(adjacent_flip+1e-8 >= marginal_tv, "adjacent marginal TV exceeds paired route flip rate")
        means.update(adjacent_marginal_tv=marginal_tv, adjacent_excess_flip_fraction=max(0, adjacent_flip-marginal_tv),
                     adjacent_chance_normalized_flip_fraction=adjacent_flip/chance if chance > 0 else None)
        if key["eval_set"] == "D0":
            doc_flip_count += np.bincount(doc_index[flip], minlength=len(counts))
        previous_soft, current_soft = old["soft"], current["soft"]
        if previous_soft is not None and current_soft is not None and current_soft[2].shape[1] > 0:
            sample = current_soft[1]
            means.update(soft_summary(previous_soft[2][i], current_soft[2][i], end[sample], flip[sample]))
        writers["interval_layer"].writerow({**key, "layer": layer, **means})
        by_layer.append(means)
    histograms = {name: np.bincount(values, minlength=len(layers)+1) for name, values in events_per_token.items()}
    for name, histogram in histograms.items():
        token_key = {k: key[k] for k in (*STATE_KEY, "prev_state_id")}
        distributions(histogram, writers["token"], token_key, name)
    writers["interval"].writerow({**key, **average_layers(by_layer, INTERVAL_METRICS+SOFT_METRICS),
                                  "adjacent_coflip_fraction": coflip_fraction(histograms["adjacent_flip"])})
    return divide(doc_flip_count, counts*len(layers)) if key["eval_set"] == "D0" else None


TABLES = {
    "state": ("route_states.csv", STATE_KEY+STATE_METRICS+SOFT_METRICS+("base_coflip_fraction",)),
    "layer": ("route_layers.csv.gz", STATE_KEY+("layer",)+STATE_METRICS+SOFT_METRICS),
    "expert": ("router_experts.csv.gz", STATE_KEY+("layer",)+EXPERT_FIELDS),
    "interval": ("route_intervals.csv", INTERVAL_KEY+INTERVAL_METRICS+SOFT_METRICS+("adjacent_coflip_fraction",)),
    "interval_layer": ("route_interval_layers.csv.gz", INTERVAL_KEY+("layer",)+INTERVAL_METRICS+SOFT_METRICS),
    "token": ("route_token_histograms.csv.gz", STATE_KEY+("prev_state_id", "kind", "changed_layers", "token_count")),
    "coverage": ("route_coverage.csv", STATE_KEY+("doc_identity", "hard_routes", "soft_sample")),
}


def open_outputs(directory, stack):
    writers = {}
    for label, (name, fields) in TABLES.items():
        path = directory / name
        if path.suffix == ".gz":
            handle = stack.enter_context(gzip.open(path, "wt", newline="", compresslevel=3))
        else:
            handle = stack.enter_context(path.open("w", newline=""))
        writers[label] = csv.DictWriter(handle, fieldnames=fields)
        writers[label].writeheader()
    return writers


def open_document_matrix(path, shape, stack):
    """Back a temporary matrix with a mapping that closes before NFS cleanup."""
    dtype = np.dtype(np.float32)
    size = math.prod(shape)*dtype.itemsize
    with path.open("w+b") as handle:
        handle.truncate(size)
        backing = stack.enter_context(mmap.mmap(handle.fileno(), size))
    return np.ndarray(shape, dtype=dtype, buffer=backing)


def link_states(rows):
    """One state per checked physical key, one interval per distinct ordered pair."""
    states, intervals = {}, {}
    for row in rows:
        ident, prev = row["state_id"], row["prev_state_id"]
        require(ident and 0 <= int(row["prev_step"]) < int(row["checkpoint_step"]), "invalid state/interval key")
        existing = states.setdefault(ident, row)
        compare_fields = ("n_experts", "dataset", "checkpoint_step", "base_dir", "base_model_sha256")
        require(all(existing.get(field) == row.get(field) for field in compare_fields),
                f"physical state has conflicting provenance: {ident}")
        previous_step = int(row["prev_step"])
        require(intervals.setdefault(ident, {}).setdefault(prev, previous_step) == previous_step,
                f"physical interval has conflicting predecessor step: {prev}, {ident}")
    for ident, predecessors in intervals.items():
        row = states[ident]
        for prev, step in predecessors.items():
            if not prev:
                require(step == 0, f"base interval has nonzero previous step: {ident}")
                continue
            old = states.get(prev)
            paired_fields = ("base_dir", "n_experts", "dataset", "base_model_sha256", "ft_seed", "lr", "ft_optimizer")
            require(old is not None and int(old["checkpoint_step"]) == step
                    and all(old.get(field) == row.get(field) for field in paired_fields),
                    f"unpaired predecessor {prev} for state {ident}")
    return states, intervals


def reduce_routes(rows, destination):
    states, intervals = link_states(rows)
    require(states, "no input routing states")
    destination.mkdir(parents=True, exist_ok=True)
    states = dict(sorted(states.items(), key=lambda item: (item[1]["base_dir"], item[1]["source_run"],
                                                           int(item[1]["checkpoint_step"]))))

    # Base/config directories repeat across optimizers and lengths. A bounded
    # cache keeps the exact packing and paired predecessor arrays near the reader.
    base_sources = {Path(row["base_dir"]): (Path(row["source_run"]), int(row["n_experts"])) for row in states.values()}

    @lru_cache(maxsize=2)
    def get_base(directory):
        source, n_experts = base_sources[directory]
        return base_routes(directory, source, n_experts)

    @lru_cache(maxsize=3)
    def get_checkpoint(ident):
        row = states[ident]
        layers, base = get_base(Path(row["base_dir"]))
        return checkpoint_routes(Path(row["checkpoint_path"]), layers, base, int(row["n_experts"]))

    metric_cache = lru_cache(maxsize=3)(read_layers)
    first = states[next(iter(states))]
    ref_d0 = get_base(Path(first["base_dir"]))[1]["D0"]
    docs = ref_d0["doc_counts"]
    interval_ids = [(ident, prev) for ident in states for prev in intervals[ident]]
    interval_index = {key: pos for pos, key in enumerate(interval_ids)}
    with TemporaryDirectory(prefix=".router-temporary-", dir=destination) as tmp, ExitStack() as files:
        tmp = Path(tmp)
        writers = open_outputs(tmp, files)
        # The D0 bundles share a single ordered document axis. Memory map the
        # potentially large state-by-document matrices until final compression.
        matrices = {name: open_document_matrix(tmp / f"{name}.dat", (len(states), len(docs)), files)
                    for name in DOC_FIELDS}
        adjacent = open_document_matrix(tmp / "adjacent_flip.dat", (len(interval_ids), len(docs)), files)
        d1_ref = {}
        for index, (ident, row) in enumerate(states.items()):
            n_experts = int(row["n_experts"])
            step = int(row["checkpoint_step"])
            layers, base = get_base(Path(row["base_dir"]))
            current = get_checkpoint(ident)
            by_state = metric_cache(Path(row["source_run"]))
            d0_records = [by_state[(step, "D0", layer)] for layer in layers]
            require("D0" in current and ref_d0["doc_identity"] == base["D0"]["doc_identity"],
                    f"D0 raw routes or document alignment missing: {ident}")
            ref = d1_ref.setdefault(row["dataset"], base["D1"]["doc_identity"])
            require(ref == base["D1"]["doc_identity"], f"D1 content alignment differs: {ident}")
            for split in SPLITS:
                info, capture = base[split], current.get(split)
                key = {"state_id": ident, "eval_set": split, "checkpoint_step": step, "n_experts": n_experts,
                       "n_tokens": len(info["doc_index"]), "n_layers": len(layers)}
                sample = capture["soft"] if capture is not None else None
                if str(row.get("soft_capture", "")).lower() == "true":
                    require(sample is not None and (len(sample[1]) > 0 or n_experts == 1),
                            f"{ident} is missing rich {split} hard or soft route evidence")
                writers["coverage"].writerow({**key, "doc_identity": info["doc_identity"],
                                             "hard_routes": int(capture is not None),
                                             "soft_sample": len(sample[1]) if sample is not None else 0})
                records = [by_state[(step, split, layer)] for layer in layers]
                current_loads = np.asarray([r["load"] for r in records])
                exposures = state_summary(writers, key, layers, info, capture, records, d0_records)
                if exposures is not None:
                    for name, values in exposures.items():
                        matrices[name][index] = values
                if capture is None:
                    continue
                for prev, prev_step in intervals[ident].items():
                    old = get_checkpoint(prev).get(split) if prev else info
                    if old is None:
                        require(split != "D0", f"missing adjacent D0 routes: {prev}")
                        continue
                    if prev:
                        old_records = metric_cache(Path(states[prev]["source_run"]))
                        old_loads = np.asarray([old_records[prev_step, split, layer]["load"] for layer in layers])
                    else:
                        old_loads = info["load"]
                    interval_key = {**key, "prev_state_id": prev, "prev_step": prev_step}
                    flips = interval_summary(writers, interval_key, layers, info, old, capture, old_loads, current_loads)
                    if flips is not None:
                        adjacent[interval_index[ident, prev]] = flips
            if (index+1) % 100 == 0:
                print(f"Reduced {index+1}/{len(states)} unique routing states", flush=True)
        np.savez_compressed(tmp / "document_router.npz", state_ids=np.asarray(list(states)),
                            interval_state_ids=np.asarray([key[0] for key in interval_ids]),
                            interval_prev_state_ids=np.asarray([key[1] for key in interval_ids]),
                            doc_counts=docs, doc_rows=ref_d0["doc_rows"], doc_identity=ref_d0["doc_identity"],
                            adjacent_flip=adjacent, **matrices)
        files.close()
        for name in [name for name, _ in TABLES.values()] + ["document_router.npz"]:
            (tmp / name).replace(destination / name)
    print(f"Reduced {len(states)} unique routing states and {len(interval_ids)} D0 intervals", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expert-count", type=int, choices=(1, 4, 8, 16))
    parser.add_argument("--dataset", choices=("starcoderdata", "wikitext103"))
    args = parser.parse_args()
    rows = [row for row in read_csv(args.states) if (args.expert_count is None or int(row["n_experts"]) == args.expert_count)
            and (args.dataset is None or row["dataset"] == args.dataset)]
    reduce_routes(rows, args.out)


if __name__ == "__main__":
    main()
