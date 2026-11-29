"""Summarize checked token and expert reductions at the original FT endpoints.

Run after combining route shards from the same selected checkpoint manifest:

    python -m scripts.router_mechanism_original_horizons --states selected/states.csv \
        --routes combined/all --out results/router_mechanism/current/original_horizons

An adjacent observation compares the actual last two measured states within an
independently decayed branch. Paired deltas are switched minus matched at the
same horizon, with each arm's selected LR and the same pretrained model and FT
seed. Signs and standard deviations describe FT seeds conditional on base 42.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.cross_sparsity_router import read_csv
from scripts.router_mechanism_model import write_csv
from scripts.router_mechanism_route_shards import number, table
from scripts.router_mechanism_tokens import SPLITS, require


HORIZONS = {"starcoderdata": (60, 240, 960), "wikitext103": (60, 240, 720)}
OPTIMIZERS = ("adamw", "muon")
PAIR_KEY = ("dataset", "n_experts", "steps", "eval_set", "pretrain_optimizer")
STATE_METRICS = ("base_multilayer_fraction", "expert_macro_retention", "ft_expert_load_cv",
                 "expert_update_base_weighted", "ft_vs_base_load_tv")
INTERVAL_METRICS = ("adjacent_flip_fraction", "return_to_base_fraction")
TOKEN_METRICS = {"adjacent_flip": "adjacent_any_layer_fraction", "return_to_base": "return_to_base_any_layer_fraction"}
METRICS = (*STATE_METRICS, *INTERVAL_METRICS, *TOKEN_METRICS.values())
OUTCOMES = ("learning", "forgetting", "F_route")


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def ordered_groups(groups, keys):
    def sort_order(item):
        return tuple(int(value) if name in ("n_experts", "steps") else value for name, value in zip(keys, item[0]))

    return sorted(groups.items(), key=sort_order)


def original_endpoints(states):
    rows = [row for row in states if row["cohort"] == "common_seed42" and row["checkpoint_step"] == row["steps"]]
    require(rows, "no original common seed-42 endpoints")
    for row in rows:
        require(row["base_seed"] == "42" and int(row["steps"]) in HORIZONS[row["dataset"]]
                and row["prev_state_id"] and 0 < int(row["prev_step"]) < int(row["steps"]),
                f"invalid original endpoint or terminal interval: {row['state_id']}")
    for cell, subset in grouped(rows, ("dataset", "n_experts")).items():
        observed = [(int(row["steps"]), row["pretrain_optimizer"], row["ft_optimizer"], row["ft_seed"]) for row in subset]
        expected = {(steps, pre, ft, seed) for steps in HORIZONS[cell[0]] for pre in OPTIMIZERS for ft in OPTIMIZERS
                    for seed in ("1", "2", "3")}
        require(len(observed) == len(expected) and set(observed) == expected, f"incomplete common endpoint cohort: {cell}")
    require(len({r["state_id"] for r in rows}) == len(rows), "common endpoints repeat a physical state")
    return rows


def keyed_rows(rows, keys, included):
    out = {}
    for row in rows:
        if row["state_id"] in included:
            key = tuple(row[name] for name in keys)
            require(key not in out, f"duplicated saved table key: {key}")
            out[key] = row
    return out


def terminal_histograms(rows, wanted):
    total = defaultdict(int)
    affected = defaultdict(int)
    for row in rows:
        key = row["state_id"], row["prev_state_id"], row["eval_set"]
        kind = row["kind"]
        if kind not in TOKEN_METRICS or key not in wanted:
            continue
        k, count = int(row["changed_layers"]), int(row["token_count"])
        total[key, kind] += count
        if k:
            affected[key, kind] += count
    out = defaultdict(dict)
    for key, n_tokens in wanted.items():
        for kind, metric in TOKEN_METRICS.items():
            require(n_tokens > 0 and total[key, kind] == n_tokens, f"terminal {kind} histogram is incomplete: {key}")
            out[key][metric] = affected[key, kind]/n_tokens
    return out


def join_metrics(routes, endpoints):
    ids = {row["state_id"] for row in endpoints}
    state = keyed_rows(read_csv(routes / "router_state_diagnostics.csv"), ("state_id", "eval_set"), ids)
    coverage = keyed_rows(table(routes, "coverage"), ("state_id", "eval_set"), ids)
    intervals = keyed_rows(table(routes, "interval"), ("state_id", "prev_state_id", "eval_set"), ids)
    needed = {(r["state_id"], r["prev_state_id"], split) for r in endpoints for split in SPLITS}
    hist = terminal_histograms(table(routes, "token"), {k: int(r["n_tokens"]) for k, r in intervals.items() if k in needed})
    joined = []
    for r in endpoints:
        for split in SPLITS:
            ident, prev = r["state_id"], r["prev_state_id"]
            if (ident, split) not in state or (ident, split) not in coverage:
                raise ValueError(f"route bundle is missing {split} endpoint {ident}")
            st, cov = state[ident, split], coverage[ident, split]
            interval = intervals.get((ident, prev, split))
            shared = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer", "base_seed", "ft_seed", "checkpoint_step")
            require(all(st[name] == r[name] for name in shared), f"endpoint route manifest differs: {ident}, {split}")
            hard = cov["hard_routes"] == "1"
            require((interval is not None) == hard and (hard or split == "D1"), f"missing exact terminal interval: {ident}, {split}")
            if interval is not None:
                require(interval["prev_step"] == r["prev_step"] and interval["n_tokens"] == cov["n_tokens"],
                        f"terminal interval metadata differs: {ident}, {split}")
            metrics = {m: number(st[m]) for m in STATE_METRICS}
            require(np.isfinite(metrics["base_multilayer_fraction"]) == hard
                    and np.isfinite(metrics["expert_macro_retention"]) == hard,
                    f"paired route values differ from hard route availability: {ident}, {split}")
            metrics.update({m: number(interval[m]) if interval else np.nan for m in INTERVAL_METRICS})
            metrics.update(hist.get((ident, prev, split), {}))
            joined.append({**r, "eval_set": split, "hard_routes": int(hard), "n_tokens_eval": int(cov["n_tokens"]),
                           **metrics, **{m: float(r[m]) for m in OUTCOMES}})
    return joined


def summarize_arms(rows):
    keys = (*PAIR_KEY, "ft_optimizer", "prev_step", "interval_steps")
    out = []
    for k, runs in ordered_groups(grouped(rows, keys), keys):
        row = {**dict(zip(keys, k)), "ft_seeds": len(runs), "hard_route_seeds": sum(r["hard_routes"] for r in runs)}
        for metric in (*METRICS, *OUTCOMES):
            valid = [r[metric] for r in runs if np.isfinite(r.get(metric, np.nan))]
            row[f"{metric}_mean"] = float(np.mean(valid)) if valid else None
            row[f"{metric}_sd"] = float(np.std(valid, ddof=1)) if len(valid) > 1 else None
        out.append(row)
    return out


def summarize_switches(rows):
    pairs = defaultdict(list)
    pair_fields = ("base_model_sha256", "ft_seed")
    for k, arms in grouped(rows, (*PAIR_KEY, *pair_fields)).items():
        matched = [row for row in arms if row["pretrain_optimizer"] == row["ft_optimizer"]]
        switched = [row for row in arms if row["pretrain_optimizer"] != row["ft_optimizer"]]
        require(len(matched) == len(switched) == 1, f"unpaired optimizer switch: {k}")
        reference, treatment = matched[0], switched[0]
        same = ("prev_step", "interval_steps", "phase", "tokens", "final_data_fingerprint", "train_data_sha256", "n_tokens_eval")
        require(all(reference[field] and reference[field] == treatment[field] for field in same),
                f"optimizer switch changes terminal interval or training/evaluation data: {k}")
        pairs[k[:-len(pair_fields)]].append((reference, treatment))
    out = []
    for k, paired in ordered_groups(pairs, PAIR_KEY):
        for metric in (*METRICS, *OUTCOMES):
            changes = [b[metric]-a[metric] for a, b in paired if np.isfinite(a.get(metric, np.nan))
                       and np.isfinite(b.get(metric, np.nan))]
            out.append({**dict(zip(PAIR_KEY, k)), "metric": metric, "n_available_pairs": len(changes),
                        "mean_switch_minus_match": float(np.mean(changes)) if changes else None,
                        "sd_paired_difference": float(np.std(changes, ddof=1)) if len(changes) > 1 else None,
                        "positive_seeds": sum(change > 0 for change in changes),
                        "negative_seeds": sum(change < 0 for change in changes),
                        "zero_seeds": sum(change == 0 for change in changes)})
    return out


def representative_experts(experts, endpoints):
    # Pick the example by design before inspecting expert outcomes.
    example = next((r for r in endpoints if r["dataset"] == "starcoderdata" and r["n_experts"] == "4"
                    and r["steps"] == "960" and r["pretrain_optimizer"] == "adamw" and r["ft_optimizer"] == "muon"
                    and r["ft_seed"] == "1"), None)
    if example is None:
        return []
    selected = [r for r in experts if r["state_id"] == example["state_id"]]
    layers = sorted({int(r["layer"]) for r in selected})
    require(layers, "example layer has no saved expert data")
    layer = layers[len(layers)//2]
    rows = sorted((r for r in selected if int(r["layer"]) == layer), key=lambda r: (r["eval_set"], int(r["expert"])))
    require(len(rows) == 8 and {(r["eval_set"], int(r["expert"])) for r in rows} == {(s, e) for s in SPLITS for e in range(4)},
            "example layer expert transitions are incomplete")
    return [{**r, **{name: example[name] for name in ("dataset", "pretrain_optimizer", "ft_optimizer", "base_seed", "ft_seed", "lr")}}
            for r in rows]


def plotted_values(rows, metric):
    """Equal-weight optimizer pairs within a seed, then mean and SD across FT seeds."""
    groups = grouped(rows, ("dataset", "n_experts", "steps", "eval_set"))
    values = {}
    for k, subset in groups.items():
        means = []
        for runs in grouped(subset, ("ft_seed",)).values():
            sample = [r[metric] for r in runs if np.isfinite(r.get(metric, np.nan))]
            if len(sample) == len(OPTIMIZERS)**2:
                means.append(np.mean(sample))
        if len(means) == 3:
            values[k] = float(np.mean(means)), float(np.std(means, ddof=1))
    return values


def plot_horizons(rows, path):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    colors = {"1": "#737373", "4": "#287eb0", "8": "#c66b00", "16": "#188260"}
    styles = {"D0": ("-", "o"), "D1": ("--", "s")}
    labels = {"starcoderdata": "StarCoderData", "wikitext103": "WikiText-103"}
    panels = {"base_multilayer_fraction": "Different base route in ≥2 layers",
              "adjacent_any_layer_fraction": "Flipped in ≥1 layer\nFinal checkpoint interval",
              "return_to_base_any_layer_fraction": "Returned to base in ≥1 layer\nFinal checkpoint interval"}
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.05), layout="constrained", squeeze=False)
    for column, (metric, title) in enumerate(panels.items()):
        values = plotted_values(rows, metric)
        for ri, (dataset, horizons) in enumerate(HORIZONS.items()):
            ax = axes[ri, column]
            for e, color in colors.items():
                for split, (line, marker) in styles.items():
                    points = [values.get((dataset, e, str(step), split), (np.nan, np.nan)) for step in horizons]
                    y, sd = np.asarray(points).T
                    if np.isfinite(y).any():
                        ax.errorbar(horizons, y*100, yerr=sd*100, color=color, linestyle=line, marker=marker,
                                    markerfacecolor=color if split == "D0" else "white", markersize=4.5,
                                    linewidth=1.4, capsize=2, alpha=.92)
            if column == 0:
                ax.set_ylabel(f"{labels[dataset]}\nScored tokens")
            if ri == 0:
                ax.set_title(title, fontsize=10.5, pad=10)
            ax.set_xscale("log", base=2)
            ax.set_xticks(horizons, [str(x) for x in horizons])
            ax.minorticks_off()
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ax.set_ylim(-3, 107)
            ax.grid(axis="y", alpha=.24)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("Fine-tuning horizon (steps)")
    handles = [Line2D([0], [0], color=c, lw=2, label=f"E={e}") for e, c in colors.items()]
    handles.extend(Line2D([0], [0], color="#252525", ls=ls, marker=mk, markersize=5,
                          markerfacecolor="white" if s == "D1" else "#252525", label=s) for s, (ls, mk) in styles.items())
    fig.legend(handles=handles, ncols=6, frameon=False, loc="outside upper center",
               title="Seed 42, equal weight across optimizer pairs")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate(states, routes, out):
    endpoints = original_endpoints(read_csv(states))
    rows = join_metrics(routes, endpoints)
    arms, switches = summarize_arms(rows), summarize_switches(rows)
    example = representative_experts(table(routes, "expert"), endpoints)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "cross_e_horizon_metrics.csv", arms)
    write_csv(out / "paired_router_switches.csv", switches)
    if example:
        write_csv(out / "example_expert_transitions.csv", example)
    plot_horizons(rows, out / "cross_e_original_horizons.png")
    inputs = ("router_state_diagnostics.csv", "route_coverage.csv", "route_intervals.csv", "route_token_histograms.csv.gz",
              "router_experts.csv.gz")
    provenance = {"selected_states_sha256": file_digest(states), "route_tables_sha256": {name: file_digest(routes / name) for name in inputs},
                  "endpoints": len(endpoints), "original_horizons": HORIZONS,
                  "hard_route_endpoints": {split: sum(r["hard_routes"] for r in rows if r["eval_set"] == split) for split in SPLITS},
                  "stage": "original selected-LR common-horizon seed42 endpoints", "n_ft_seeds_per_arm": 3,
                  "figure_aggregation": "equal weight across four optimizer pairs within FT seed, then mean and sample SD across FT seeds",
                  "terminal_interval": "last two actual measured checkpoints within the independently decayed horizon"}
    (out / "input_provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.states, args.routes, args.out)


if __name__ == "__main__":
    main()
