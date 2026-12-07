"""How much do the weights of each expert change during fine-tuning, and is the change concentrated?

Motivation. Route replay forces the base model's expert choices on a fine-tuned model. That is
easiest to justify if fine-tuning changes only a fraction of the experts and leaves the others
substantially as they were. This study tests that assumption on every fine-tuned model.

Measurement (made during training, `nanochat.finetune_metrics.expert_relative_change`): for expert i of
a layer, rho_i = ||W_i - W_i^base||_F / ||W_i^base||_F over its three SwiGLU matrices. Here it is read at
the end of each of the 1,440 selected-learning-rate runs; no training or forward pass is repeated.

Questions and measures, per run and layer, then averaged over the ten layers:
1. How large is the change?  mean_change: mean of rho_i over experts (least_change and most_change: the least-
   and most-changed expert of the layer). E = 1 is the dense reference.
2. Is it concentrated in some experts?
   cv                 SD / mean of rho_i across the experts of a layer
   min_over_mean      least-changed expert relative to the layer mean (max_over_mean: most-changed)
   unchanged_fraction share of experts with rho_i < UNCHANGED x the layer mean
   evenness           (sum u)^2 / (E sum u^2) with u = rho_i^2: 1 if all experts change equally, 1/E if one does
   Decision rule: the "only a fraction of experts changes" assumption is supported for a setting if at least
   half of its experts are unchanged in this sense, and contradicted if none are.
3. Do experts that matter for the pre-training data change less?
   usage_spearman     rank correlation between rho_i and the expert's share of fine-tuning tokens
   d0_weighted_ratio  mean rho_i weighted by base-model load on held-out D0, over the unweighted mean
4. Does optimizer mismatch change the weights more at equal run length?  Paired by base model, sign test.
5. Is a larger change associated with a smaller replay benefit (chi_1 = R/F)?  Spearman across the 12 sparse
   settings within each pretraining seed, averaged, with a joint permutation p-value, at each run length.

The decision rule and measures were fixed after the average change and its average spread across experts had
been seen, but before any per-expert, usage, mismatch or replay result here was computed. Tests are exploratory
and not corrected for multiplicity.

  python -m scripts.expert_weight_change                  # analyse the committed endpoint table
  python -m scripts.expert_weight_change --extract        # rebuild that table from the saved route reductions
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.claim_statistics import permutation_p
from scripts.router_mechanism_model import correlation, exact_sign_test, ranks

OUT = Path("results/expert_weight_change")
SAVED = Path(".codex/replicated-mechanism-output")
STATES, EXPERT_ROWS = SAVED / "selected-meta/states.csv", SAVED / "combined/router_experts.csv.gz"
PROVENANCE = Path("results/router_mechanism/replicated/token_expert_provenance.json")
REPLAY = Path("results/router_mechanism/replicated/horizon-diagnostics/horizon_base_means.csv")
STEPS = {"starcoderdata": (60, 240, 960, 1920, 3200), "wikitext103": (60, 240, 720, 1920, 3200)}
EXPERTS, SPARSE, BASES, FT_SEEDS, N_LAYERS = (1, 4, 8, 16), (4, 8, 16), (42, 43, 44), (1, 2, 3), 10
OPTIMIZERS = ("adamw", "muon")
OTHER = {"adamw": "muon", "muon": "adamw"}
UNCHANGED = .5
RUN = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer", "base_seed", "ft_seed", "steps")
VALUES = ("rho", "ft_share", "d0_base_load")
METRICS = ("mean_change", "least_change", "most_change", "cv", "min_over_mean", "max_over_mean", "unchanged_fraction", "evenness",
           "usage_spearman", "d0_weighted_ratio")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_key(r):
    return (r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"],
            int(r["base_seed"]), int(r["ft_seed"]), int(r["steps"]))


def expected_runs():
    return {(d, e, p, q, b, s, t) for d in STEPS for e, p, q, b, s, t in
            itertools.product(EXPERTS, OPTIMIZERS, OPTIMIZERS, BASES, FT_SEEDS, STEPS[d])}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Extraction

def endpoint_table(states, expert_rows):
    """One row per run endpoint, layer and expert, checked against the scalars logged by the trainer."""
    ends = {}
    for r in states:
        if r["checkpoint_step"] == r["steps"]:
            require(r["state_id"] not in ends, "duplicate endpoint state")
            ends[r["state_id"]] = r
    require({run_key(r) for r in ends.values()} == expected_runs() and len(ends) == len(expected_runs()),
            "endpoints do not cover the selected runs")
    rows = []
    for r in expert_rows:
        if r["eval_set"] == "D0" and r["state_id"] in ends:
            state = ends[r["state_id"]]
            require(r["n_experts"] == state["n_experts"] and r["checkpoint_step"] == state["steps"], "state mismatch")
            rows.append(dict(zip(RUN, run_key(state)), layer=int(r["layer"]), expert=int(r["expert"]),
                             rho=float(r["relative_weight_update"]), ft_share=float(r["cumulative_ft_share"]),
                             d0_base_load=float(r["base_load"])))
    rows.sort(key=lambda r: tuple(r[k] for k in (*RUN, "layer", "expert")))
    runs = run_arrays(rows)
    for r in ends.values():
        logged = r["d0_expert_update_mean"]
        if logged not in ("", "nan"):
            require(math.isclose(float(logged), runs[run_key(r)]["rho"].mean(), rel_tol=1e-6),
                    f"expert change disagrees with the logged mean: {run_key(r)}")
    return rows


def run_arrays(rows):
    """run -> {value: array (layers, experts)}; every run, layer and expert must be present exactly once."""
    grouped = defaultdict(dict)
    for r in rows:
        key, cell = run_key(r), (int(r["layer"]), int(r["expert"]))
        require(cell not in grouped[key], f"duplicate expert: {key} {cell}")
        grouped[key][cell] = [float(r[v]) for v in VALUES]
    require(grouped.keys() == expected_runs(), "expert table does not cover the selected runs")
    out = {}
    for key, cells in grouped.items():
        e = key[1]
        require(cells.keys() == set(itertools.product(range(N_LAYERS), range(e))), f"missing experts: {key}")
        a = np.array([[cells[l, i] for i in range(e)] for l in range(N_LAYERS)])
        require(np.isfinite(a).all() and (a >= 0).all(), f"invalid values: {key}")
        require(np.allclose(a[..., 1:].sum(axis=1), 1, atol=1e-6), f"shares do not sum to one: {key}")
        out[key] = {v: a[..., j] for j, v in enumerate(VALUES)}
    return out


# ---------------------------------------------------------------------------
# Measures

def layer_measures(rho, ft_share, d0_load):
    """Measures of one layer from three arrays over its experts."""
    m, u = rho.mean(), rho ** 2
    require(m > 0, "no weight change")
    out = dict(mean_change=m, least_change=rho.min(), most_change=rho.max(), cv=rho.std() / m, min_over_mean=rho.min() / m, max_over_mean=rho.max() / m,
               unchanged_fraction=float((rho < UNCHANGED * m).mean()), evenness=u.sum() ** 2 / (len(u) * (u ** 2).sum()),
               d0_weighted_ratio=float(rho @ d0_load) / m, usage_spearman=math.nan)
    if len(rho) > 1:
        out["usage_spearman"] = float(correlation(ranks(rho), ranks(ft_share)))
    return out


def run_measures(run):
    """Average of the layer measures over layers, plus the spread of the mean change between layers."""
    layers = [layer_measures(*(run[v][l] for v in VALUES)) for l in range(len(run["rho"]))]
    out = {m: float(np.mean([x[m] for x in layers])) for m in METRICS}
    out["min_layer_change"], out["max_layer_change"] = (f(x["mean_change"] for x in layers) for f in (min, max))
    return out


def base_means(runs):
    """Average the three fine-tuning seeds: (dataset, E, pre, ft, base, steps) -> measures."""
    grouped = defaultdict(list)
    for (d, e, p, q, b, _, t), run in runs.items():
        grouped[d, e, p, q, b, t].append(run_measures(run))
    require(all(len(v) == len(FT_SEEDS) for v in grouped.values()), "missing fine-tuning seeds")
    return {k: {m: mean(x[m] for x in v) for m in v[0]} for k, v in grouped.items()}


def summary(cells, by_pair=False):
    """Mean and SD over base-level cells, per dataset, run length and E (and optimizer pair)."""
    grouped = defaultdict(list)
    for (d, e, p, q, b, t), v in cells.items():
        grouped[(d, t, e, p, q) if by_pair else (d, t, e)].append(v)
    fields = ("dataset", "steps", "n_experts", "pretrain_optimizer", "ft_optimizer")
    out = []
    for k in sorted(grouped):
        row = dict(zip(fields, k), n_cells=len(grouped[k]))
        for m in grouped[k][0]:
            v = [x[m] for x in grouped[k]]
            row[m + "_mean"], row[m + "_sd"] = float(np.mean(v)), float(np.std(v, ddof=1))  # NaN for E = 1 usage
        out.append(row)
    return out


def concentration(runs):
    """Decision rule: how many sparse layers contain unchanged experts, and the least-changed expert anywhere."""
    out = []
    for d in STEPS:
        for t, e in itertools.product(STEPS[d], SPARSE):
            rho = np.array([r["rho"] for k, r in runs.items() if (k[0], k[1], k[-1]) == (d, e, t)])  # runs, layers, E
            relative = rho / rho.mean(axis=2, keepdims=True)
            unchanged = relative < UNCHANGED
            per_run = unchanged.mean(axis=(1, 2))
            out.append(dict(dataset=d, steps=t, n_experts=e, n_runs=len(rho), n_experts_measured=rho.size,
                            unchanged_experts=int(unchanged.sum()), smallest_relative_change=float(relative.min()),
                            largest_relative_change=float(relative.max()),
                            runs_supporting_assumption=int((per_run >= .5).sum()),
                            runs_without_unchanged_experts=int((per_run == 0).sum())))
    return out


def mismatch_tests(cells):
    """Mismatched over matched mean change at equal run length, paired by base model."""
    out = []
    for d in STEPS:
        for t, pre, (scope, experts) in itertools.product(STEPS[d], OPTIMIZERS, (("sparse", SPARSE), ("dense", (1,)))):
            ratios = [cells[d, e, pre, OTHER[pre], b, t]["mean_change"] / cells[d, e, pre, pre, b, t]["mean_change"]
                      for e in experts for b in BASES]
            up, down = sum(r > 1 for r in ratios), sum(r < 1 for r in ratios)
            out.append(dict(dataset=d, steps=t, switch=f"{pre} to {OTHER[pre]}", scope=scope, n=len(ratios),
                            geometric_mean_ratio=math.exp(mean(map(math.log, ratios))), larger_under_mismatch=up,
                            p_two_sided=exact_sign_test(up, down)))
    return out


def replay_association(cells, replay_rows, draws=20000):
    """Seed-averaged Spearman between mean weight change and chi_1 over the 12 sparse settings."""
    chi = {(r["dataset"], int(r["n_experts"]), r["pretrain_optimizer"], r["ft_optimizer"], int(r["base_seed"]),
            int(r["horizon"])): float(r["F_route"]) / float(r["forgetting"]) for r in replay_rows}
    settings = tuple(itertools.product(SPARSE, OPTIMIZERS, OPTIMIZERS))
    out = []
    for d in STEPS:
        for t in STEPS[d]:
            change = [[cells[(d, *s, b, t)]["mean_change"] for s in settings] for b in BASES]
            share = [[chi[(d, *s, b, t)] for s in settings] for b in BASES]
            rho, p = permutation_p(change, share, draws)
            out.append(dict(dataset=d, steps=t, n_settings=len(settings), rho=rho, p_permutation=p,
                            mean_change=float(np.mean(change)), median_chi1=float(np.median(share))))
    return out


def write(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def extract(out):
    recorded = json.loads(PROVENANCE.read_text())["local_input_hashes"]
    hashes = {str(p): sha256(p) for p in (STATES, EXPERT_ROWS)}
    require(all(recorded[p] == h for p, h in hashes.items()), "saved inputs differ from the audited files")
    rows = endpoint_table(read(STATES), read(EXPERT_ROWS))
    write(out / "endpoint_experts.csv.gz", rows)
    (out / "provenance.json").write_text(json.dumps(dict(
        source=hashes, recorded_in=str(PROVENANCE), n_runs=len(expected_runs()), n_rows=len(rows)), indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--extract", action="store_true", help="rebuild endpoint_experts.csv.gz from the saved reductions")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.extract:
        extract(a.out)
    runs = run_arrays(read(OUT / "endpoint_experts.csv.gz" if not a.extract else a.out / "endpoint_experts.csv.gz"))
    cells = base_means(runs)
    write(a.out / "summary.csv", summary(cells))
    write(a.out / "summary_by_pair.csv", summary(cells, by_pair=True))
    write(a.out / "concentration.csv", concentration(runs))
    write(a.out / "mismatch_tests.csv", mismatch_tests(cells))
    write(a.out / "replay_association.csv", replay_association(cells, list(read(REPLAY))))


if __name__ == "__main__":
    main()
