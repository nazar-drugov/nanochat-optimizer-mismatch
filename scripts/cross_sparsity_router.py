"""Compare saved router diagnostics at fixed-learning endpoint selections.

Extraction only reads JSON records, never loads weights or touches training.
Perform analysis locally from the extracted JSONL and validated selection CSVs.
Endpoint crossings are scalar interpolation between measured, decayed branches;
they are not new models or actual interventions at the interpolated location.
"""
import argparse
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path


DATASETS = ("starcoderdata", "wikitext103")
PAIR = (("adamw", "adamw"), ("adamw", "muon"), ("muon", "adamw"), ("muon", "muon"))
HARD = ("flip_rate", "maxvio", "tv", "churn", "flip_rate_normalized")
REPLAY = ("F_route", "F_fixed", "reverse_order")
SOFT = ("entropy_nats", "top2_margin", "chosen_gate", "max_probability",
        "js_base_current_nats", "tv_base_current", "raw_z_loss")
CAUSES = ("input_driven", "weight_driven", "either", "interaction")
KEYS = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer")


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    assert rows, path
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def close(a, b, tol=1e-8):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def read_saved_run(path):
    """Read the result, identity, base summaries, endpoint and longest-branch logs."""
    root = Path(path)
    result = read_json(root / "result.json")
    config = read_json(root / "config.json")
    base = read_json(root.parent / "base" / "base_metrics.json")
    layers = config["moe_layer_indices"]
    assert result["status"] == "completed" and result["steps_completed"] == result["steps"]
    assert result["curve"][-1]["step"] == result["steps"]
    # Make low-cost extractions of complete observed curves only for a shared
    # maximum horizon. All selected horizons retain their endpoint layer records.
    longest = 960 if result["ft_dataset"] == "starcoderdata" else 720
    steps = {point["step"] for point in result["curve"]} if result["steps"] == longest else {result["steps"]}
    measured = defaultdict(dict)
    for line in (root / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["step"] not in steps:
            continue
        key = (row["eval_set"], row["layer"])
        assert key not in measured[row["step"]], (path, row["step"], key)
        for field in ("base_run", "pretrain_optimizer", "ft_dataset", "ft_optimizer", "lr", "seed", "ft_steps", "n_experts"):
            assert result[field] == row[field], (path, field)
        measured[row["step"]][key] = row
    points = []
    for point in result["curve"]:
        if point["step"] not in steps:
            continue
        rows = measured[point["step"]]
        assert set(rows) == {(ds, l) for ds in ("D0", "D1") for l in [-1] + layers}
        for key in ["learning", "forgetting", "loss_d0", "loss_d1", *REPLAY]:
            assert close(point[key], rows[("D0", -1)][key]), (path, key)
        assert close(point["loss_d1"], rows[("D1", -1)]["loss"])
        points.append({"point": point, "layers": {ds: [rows[(ds, l)] for l in layers] for ds in ("D0", "D1")}})
    assert {p["point"]["step"] for p in points} == steps
    return {"path": str(root), "base": base,
            "identity": {field: result[field] for field in ("base_run", "pretrain_optimizer", "ft_dataset",
                         "ft_optimizer", "lr", "seed", "steps", "n_experts")},
            "base_identity": {k: config["base"].get(k) for k in ("model_sha256", "step", "logical_run", "checkpoint_run")},
            "eval_sets": config["data"]["eval_sets"], "layers": layers, "measurements": points,
            "soft_capture": bool(result.get("soft_router"))}


def mean(seq):
    seq = list(seq)
    return stats.mean(seq) if seq and all(x is not None for x in seq) else None


def sd(seq):
    seq = list(seq)
    return stats.stdev(seq) if len(seq) > 1 and all(x is not None for x in seq) else None


def tv(a, b):
    assert len(a) == len(b)
    return 0.5 * sum(abs(x-y) for x, y in zip(a, b))


def load_metrics(p):
    """Unit-sum expert shares; CV and entropy normalized for comparisons by E."""
    n = len(p)
    assert n > 0 and all(0 <= x <= 1 for x in p) and close(sum(p), 1.0, 1e-6)
    return {"maxvio": n * max(p) - 1,
            "load_cv": math.sqrt(sum((n*x-1)**2 for x in p) / n),
            "load_entropy_norm": -sum(x*math.log(x) for x in p if x) / math.log(n) if n > 1 else None,
            "load_gini": sum(abs(x-y) for x in p for y in p) / (2*n),
            "load_tv_uniform": tv(p, [1/n]*n)}


def endpoint_layer(row, base, other, base_other, eval_set, n, total_positions):
    """Reduce one observed layer's hard and available soft routing diagnostics."""
    base_p = base["load_" + eval_set.lower()]
    p = row["load"]
    b = load_metrics(base_p)
    now = load_metrics(p)
    assert len(p) == len(base_p) == n
    for key in HARD:
        if row[key] is not None:
            assert math.isfinite(row[key])
    assert close(now["maxvio"], row["maxvio"]) and close(b["maxvio"], row["base_maxvio"])
    assert close(tv(p, base_p), row["tv"])
    chance = 1-sum(x*y for x, y in zip(p, base_p))
    assert close(chance, row["chance_flip_rate"])
    assert close(row["flip_rate"] - row["tv"], row["churn"])
    assert 0 <= row["flip_rate"] <= 1 and row["churn"] >= -1e-8
    if chance > 0:
        assert close(row["flip_rate"]/chance, row["flip_rate_normalized"])
    else:
        assert row["flip_rate_normalized"] is None
    out = {**now, **{key: row[key] for key in HARD}, "maxvio_change": now["maxvio"] - b["maxvio"],
           "load_cv_change": now["load_cv"] - b["load_cv"],
           "base_maxvio": b["maxvio"], "base_load_cv": b["load_cv"],
           "domain_load_overlap": 1-tv(p, other["load"]),
           "base_domain_load_overlap": 1-tv(base_p, base_other)}
    if "soft_entropy_nats_mean" in row:
        out.update({"soft_" + key: row["soft_" + key + "_mean"] for key in SOFT})
        out["soft_entropy_norm"] = out["soft_entropy_nats"] / math.log(n) if n > 1 else None
        out["soft_gate_over_uniform"] = n*out["soft_chosen_gate"]
        soft = row["soft_mean_expert_probs"]
        out.update({"soft_" + k: v for k, v in load_metrics(soft).items()})
        out["soft_hard_load_tv"] = tv(soft, p)
        out["soft_entropy_change"] = (out["soft_entropy_nats"] - base["soft_" + eval_set.lower()]["soft_entropy_nats_mean"]) / math.log(n) if n > 1 else None
        assert 0 <= out["soft_tv_base_current"] <= 1 and -1e-8 <= out["soft_js_base_current_nats"] <= math.log(2)+1e-8
    if eval_set == "D0":
        flips = row["cause_flips"]
        assert sum(row["cause_" + key] for key in CAUSES) == flips
        # Common across the historical and rich runs: unmasked cause fractions,
        # explicitly distinct from the primary scored-token flip rate.
        out["flip_cause_all_position_rate"] = flips / total_positions
        out.update({"flip_cause_" + key + "_share": row["cause_" + key]/flips if flips else None
                    for key in CAUSES})
        # Rich branch logs also record scored-only attribution, for auditing.
        if "cause_scored_flips" in row:
            scored_flips = row["cause_scored_flips"]
            assert sum(row["cause_scored_" + key] for key in CAUSES) == scored_flips
            out.update({"scored_cause_" + key + "_share": row["cause_scored_" + key]/scored_flips if scored_flips else None
                        for key in CAUSES})
        rho = row["rho"]
        counts = row["ft_tokens_per_expert"]
        assert len(rho) == len(counts) == n and all(math.isfinite(x) and x >= 0 for x in rho)
        assert sum(counts) == row["tokens"], (sum(counts), row["tokens"])
        out["expert_update_mean"] = mean(rho)
        out["expert_update_cv"] = (stats.pstdev(rho)/mean(rho)) if mean(rho) else None
        ft_p = [x/sum(counts) for x in counts]
        out["train_count_cv"] = load_metrics(ft_p)["load_cv"]
        out["train_count_tv_d0"] = tv(ft_p, base_p)
        out["train_count_tv_d1"] = tv(ft_p, base_other)
    return out


def group(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def layer_mean(rows):
    assert len(rows) == 10 and {r["layer"] for r in rows} == set(range(10))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return {key: mean(r.get(key) for r in rows) for key in keys if key not in ("layer",)}


def checked_run(raw, src):
    ident = raw["identity"]
    for field, expected in {"n_experts": int(src["n_experts"]), "seed": int(src["ft_seed"]),
                            "ft_dataset": src["dataset"], "ft_optimizer": src["ft_optimizer"],
                            "pretrain_optimizer": src["pretrain_optimizer"], "steps": int(src["steps"]),
                            "lr": float(src["lr"])}.items():
        assert ident[field] == expected, (raw["path"], field)
    assert raw["base_identity"]["model_sha256"] == src["base_model_sha256"]
    assert raw["base_identity"]["step"] == int(src["base_checkpoint_step"])
    assert set(raw["layers"]) == set(range(10))
    assert raw["soft_capture"] == (int(src["n_experts"]) != 8)
    for key in ("learning", "forgetting", "loss_d0", "loss_d1"):
        assert close(raw["measurements"][-1]["point"][key], float(src[key]))
    for eval_set in ("D0", "D1"):
        assert raw["eval_sets"][eval_set]["packing"] == "bestfit"
    assert close(raw["base"]["loss_d0"], float(src["base_loss_d0"]))
    assert close(raw["base"]["loss_d1"], float(src["base_loss_d1"]))


def reduce_saved(raw_rows, endpoint_rows):
    """Validate source identities; reduce exact checkpoint scalars and layers."""
    srcs = {r["source_run"]: r for r in endpoint_rows}
    assert len(srcs) == len(endpoint_rows) == len(raw_rows)
    assert len(raw_rows) == len({raw["path"] for raw in raw_rows})
    endpoints, trajectory, objects = [], [], {}
    eval_identities = {}
    for raw in raw_rows:
        src = srcs[raw["path"]]
        checked_run(raw, src)
        fields = {k: src[k] for k in KEYS}
        fields.update(n_experts=int(src["n_experts"]), ft_seed=int(src["ft_seed"]),
                      base_seed=int(src["base_seed"]), horizon=int(src["steps"]), lr=float(src["lr"]),
                      source_run=src["source_run"])
        n = fields["n_experts"]
        for ds, eid in raw["eval_sets"].items():
            key = (ds, "all" if ds == "D0" else src["dataset"])
            val = {k: v for k, v in eid.items() if k != "file"}
            assert key not in eval_identities or eval_identities[key] == val
            eval_identities[key] = val
        for measurement in raw["measurements"]:
            point = measurement["point"]
            assert close(point["F_route"]+point["F_fixed"], point["forgetting"])
            if n == 1:
                assert point["F_route"] == 0 and point["reverse_order"] == 0
            saved = {}
            for ds in ("D0", "D1"):
                other_ds = "D1" if ds == "D0" else "D0"
                layers = []
                for row, other in zip(measurement["layers"][ds], measurement["layers"][other_ds]):
                    assert row["layer"] == other["layer"]
                    layer = row["layer"]
                    base = raw["base"]["layers"][str(layer)]
                    values = endpoint_layer(row, base, other, base["load_" + other_ds.lower()],
                                            ds, n, raw["eval_sets"][ds]["rows"]*raw["eval_sets"][ds]["seq_len"])
                    if "cause_scored_flips" in row:
                        assert close(row["cause_scored_flips"]/raw["eval_sets"][ds]["scored_tokens"], row["flip_rate"])
                    if n == 1:
                        assert all(values[k] == 0 for k in ("flip_rate", "tv", "maxvio", "churn"))
                    layers.append({"layer": layer, **values})
                saved[ds] = layers
                avg = layer_mean(layers)
                if raw["soft_capture"]:
                    for field in SOFT:
                        value = avg["soft_" + field]
                        observed = point["soft_" + ds.lower() + "_" + field + "_mean"]
                        assert (value is None and observed is None) or close(value, observed)
                meta = {**fields, "checkpoint_step": point["step"], "eval_set": ds,
                        **{k: point[k] for k in ("learning", "forgetting", *REPLAY)}}
                if fields["horizon"] == (960 if src["dataset"] == "starcoderdata" else 720):
                    trajectory.append({**meta, **avg})
                if point["step"] == fields["horizon"]:
                    endpoints.extend({**meta, **layer} for layer in layers)
            if point["step"] == fields["horizon"]:
                objects[raw["path"]] = {"point": point, "layers": saved, "fields": fields}
    return endpoints, trajectory, objects, eval_identities


def linear(a, b, w):
    if w == 0 or a == b:
        return a
    if w == 1:
        return b
    return (1-w)*a + w*b if a is not None and b is not None else None


def select_interpolants(selections, objects):
    matched_layers, matched_points = [], []
    for row in selections:
        left = objects[row["left_source_run"]]
        right = objects[row["right_source_run"]]
        w = float(row["weight_right"])
        assert 0 <= w <= 1 and all(left["fields"][k] == right["fields"][k] for k in (*KEYS, "ft_seed", "base_seed"))
        for side, obj in [("left", left), ("right", right)]:
            for k in ("learning", "forgetting"):
                assert close(obj["point"][k], float(row[side+"_"+k]))
            assert obj["point"]["step"] == int(row[side+"_checkpoint_step"])
            assert obj["fields"]["lr"] == float(row[side+"_lr"])
        for field, target in [("forgetting", "forgetting"), ("learning", "actual_learning")]:
            assert close(linear(left["point"][field], right["point"][field], w), float(row[target]))
        meta = {**{k: left["fields"][k] for k in (*KEYS, "base_seed", "ft_seed")},
                **{k: float(row[k]) for k in ("target_learning", "actual_learning", "forgetting", "weight_right")},
                **{k: linear(left["point"][k], right["point"][k], w) for k in REPLAY},
                **{k: row[k] for k in ("selection_kind", "left_horizon", "right_horizon", "left_source_run", "right_source_run")}}
        assert close(meta["F_route"]+meta["F_fixed"], meta["forgetting"])
        for ds in ("D0", "D1"):
            layers = []
            for a, b in zip(left["layers"][ds], right["layers"][ds]):
                assert a["layer"] == b["layer"]
                vals = {"layer": a["layer"], **{key: linear(a.get(key), b.get(key), w)
                         for key in sorted((set(a) | set(b)) - {"layer"})}}
                layers.append(vals)
                matched_layers.append({**meta, "eval_set": ds, **vals})
            matched_points.append({**meta, "eval_set": ds, **layer_mean(layers)})
    return matched_layers, matched_points


def actual_eligible_selections(selections, objects):
    """Choose only measured eligible endpoints, independently for each seed."""
    fields = (*KEYS, "base_seed", "ft_seed")
    groups = defaultdict(list)
    for path, obj in objects.items():
        key = tuple(str(obj["fields"][k]) for k in fields)
        groups[key].append((path, obj))
    chosen = []
    for row in selections:
        key = tuple(str(row[k]) for k in fields)
        candidates = [(p, obj) for p, obj in groups[key]
                      if obj["point"]["learning"] >= float(row["target_learning"])]
        path, obj = min(candidates, key=lambda pair: (pair[1]["point"]["forgetting"], pair[1]["point"]["step"]))
        point = obj["point"]
        pick = {**row, "selection_kind": "actual_eligible_vertex", "weight_right": 0,
                "forgetting": point["forgetting"], "actual_learning": point["learning"]}
        for side in ("left", "right"):
            pick.update({side+"_source_run":path, side+"_horizon":point["step"],
                         side+"_checkpoint_step":point["step"], side+"_lr":obj["fields"]["lr"],
                         side+"_learning":point["learning"], side+"_forgetting":point["forgetting"]})
        chosen.append(pick)
    return chosen


def aggregate(rows, keys, metrics):
    out = []
    for k, rs in sorted(group(rows, keys).items()):
        assert sorted(r["ft_seed"] for r in rs) == [1, 2, 3], k
        item = {**dict(zip(keys, k)), "n_ft_seeds": len(rs)}
        for metric in metrics:
            item[metric] = mean(r.get(metric) for r in rs)
            item[metric+"_sd"] = sd(r.get(metric) for r in rs)
        out.append(item)
    return out


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for index in order[i:j]:
            out[index] = (i+j-1)/2
        i = j
    return out


def spearman(rows, x, y="forgetting"):
    pairs = [(r[x], r[y]) for r in rows if r.get(x) is not None and r.get(y) is not None]
    n = len(pairs)
    if n < 3:
        return n, None
    a, b = map(ranks, zip(*pairs))
    ma, mb = mean(a), mean(b)
    cov = sum((x-ma)*(y-mb) for x, y in zip(a, b))
    norm = (sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))**0.5
    return n, cov/norm if norm else None


def correlations(cells, seeds, metrics):
    out = []
    for scope, rows in [("cell_mean", cells), ("seed_conditional", seeds)]:
        for k, items in sorted(group(rows, ("dataset", "eval_set", "layer")).items()):
            ds, ev, layer = k
            if scope == "seed_conditional" and layer != -1:
                continue
            for group_name, subset in [("E4_8_16", [r for r in items if r["n_experts"] > 1]),
                                        ("E4_16", [r for r in items if r["n_experts"] in (4,16)]),
                                        *[("E"+str(e), [r for r in items if r["n_experts"] == e]) for e in (4,8,16)]]:
                if layer != -1 and group_name not in ("E4_8_16", "E4_16"):
                    continue
                for metric in metrics:
                    if metric in ("forgetting", "actual_learning"):
                        continue
                    n, rho = spearman(subset, metric)
                    if n and n == len(subset):
                        out.append({"dataset": ds, "eval_set": ev, "layer": layer, "scope": scope,
                                    "architecture_group": group_name, "metric": metric, "n": n, "spearman_rho": rho})
    return out


def pair_differences(seeds, metrics):
    out = []
    keys = ("dataset", "eval_set", "n_experts", "pretrain_optimizer", "ft_seed")
    for k, rs in sorted(group(seeds, keys).items()):
        pre = k[3]
        assert len(rs) == 2
        matched = next(r for r in rs if r["ft_optimizer"] == pre)
        switched = next(r for r in rs if r["ft_optimizer"] != pre)
        item = dict(zip(keys, k))
        for metric in metrics:
            a, b = matched.get(metric), switched.get(metric)
            item[metric] = b-a if a is not None and b is not None else None
        assert close(item["F_route"]+item["F_fixed"], item["forgetting"])
        assert all(item[m] == 0 for m in ("base_maxvio", "base_load_cv", "base_domain_load_overlap") if m in metrics)
        out.append(item)
    return out


def make_plots(out, cells, layer_cells, series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {4: "#1c7c7d", 8: "#985ac2", 16: "#c8752a"}
    markers = {("adamw","adamw"):"o", ("adamw","muon"):"s", ("muon","adamw"):"^", ("muon","muon"):"D"}
    legend = [Line2D([0], [0], marker="o", linestyle="", color=colors[e], label=f"E={e}") for e in colors]
    legend += [Line2D([0], [0], marker=markers[pair], linestyle="", color="#555555",
                      label="→".join(pair)) for pair in PAIR]
    for ds in DATASETS:
        rows = [r for r in cells if r["dataset"] == ds and r["eval_set"] == "D0" and r["n_experts"] > 1]
        fig, axes = plt.subplots(1, 3, figsize=(13.2,4.7), layout="constrained")
        for ax, metric, label in zip(axes, ("flip_rate","maxvio","tv"), ("Instability", "MaxVio", "Load TV vs base")):
            for r in rows:
                pair = (r["pretrain_optimizer"],r["ft_optimizer"])
                ax.errorbar(r[metric], r["forgetting"], xerr=r[metric+"_sd"], yerr=r["forgetting_sd"],
                            color=colors[r["n_experts"]], marker=markers[pair], markersize=7,
                            linestyle="", alpha=.85, capsize=2)
            ax.set(xlabel=f"D0 {label} (mean over layers)",ylabel="F at fixed learning (nats/token)",
                   title=f"Spearman ρ = {spearman(rows, metric)[1]:.2f}")
            ax.grid(alpha=.2)
        fig.suptitle(f"{ds} · design-cell means ± FT-seed SD")
        fig.legend(handles=legend, loc="outside lower center", ncol=7, fontsize=9, frameon=False)
        fig.savefig(out/f"router_scatter_{ds}.png", dpi=180)
        plt.close(fig)
        for metric, title in [("flip_rate","Instability"),("maxvio","MaxVio")]:
            fig, axes = plt.subplots(2,5, figsize=(14,6), layout="constrained")
            for layer, ax in enumerate(axes.flat):
                rr=[r for r in layer_cells if r["dataset"]==ds and r["eval_set"]=="D0" and r["n_experts"]>1 and r["layer"]==layer]
                for r in rr:
                    pair=(r["pretrain_optimizer"],r["ft_optimizer"])
                    ax.scatter(r[metric],r["forgetting"],color=colors[r["n_experts"]],marker=markers[pair],s=35)
                n,rho=spearman(rr,metric)
                ax.set_title(f"Layer {layer} · ρ={rho:.2f}" if rho is not None else f"Layer {layer}")
                ax.set_xlabel(title)
                ax.set_ylabel("F")
                ax.grid(alpha=.2)
            fig.suptitle(f"{ds} · D0 per-layer {title} vs F")
            fig.legend(handles=legend, loc="outside lower center", ncol=7, fontsize=9, frameon=False)
            fig.savefig(out/f"router_layers_{metric}_{ds}.png",dpi=170)
            plt.close(fig)
        ss=[r for r in series if r["dataset"]==ds and r["eval_set"]=="D0" and r["n_experts"]>1]
        fig, axes = plt.subplots(3,3,figsize=(13,9),sharex=True,layout="constrained")
        pair_colors=dict(zip(PAIR,("#2865a8","#d58c19","#3f9763","#8b52a1")))
        for i,e in enumerate((4,8,16)):
            for j,(metric,title) in enumerate((("flip_rate","Instability"),("maxvio","MaxVio"),("tv","Load TV vs base"))):
                ax=axes[i,j]
                for pair in PAIR:
                    rr=sorted([r for r in ss if r["n_experts"]==e and (r["pretrain_optimizer"],r["ft_optimizer"])==pair],key=lambda r:r["checkpoint_step"])
                    xs=[r["checkpoint_step"] for r in rr]; ys=[r[metric] for r in rr]
                    ax.plot(xs,ys,color=pair_colors[pair],marker=".",label="→".join(pair))
                    ax.fill_between(xs,[y-r[metric+"_sd"] for y,r in zip(ys,rr)],
                                    [y+r[metric+"_sd"] for y,r in zip(ys,rr)],color=pair_colors[pair],alpha=.13)
                ax.set_title(f"E={e} · {title}"); ax.grid(alpha=.2)
                if i==2: ax.set_xlabel("Fine-tuning step")
                if i==0 and j==0: ax.legend(fontsize=7)
        fig.suptitle(f"{ds} · longest common horizon, observed checkpoint means ± FT-seed SD")
        fig.savefig(out/f"router_timecourse_{ds}.png",dpi=180)
        plt.close(fig)


def analyze(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    raws = [json.loads(line) for line in args.extracted.read_text().splitlines()]
    endpoints, trajectory, objects, identities = reduce_saved(raws, read_csv(args.endpoints))
    selections = read_csv(args.selections)
    layers, seeds = select_interpolants(selections, objects)
    router_metrics = sorted({k for row in endpoints for k in row}
                            - {*KEYS, "source_run", "base_seed", "ft_seed", "layer", "horizon", "lr", "checkpoint_step",
                               "eval_set", "learning", "forgetting", *REPLAY})
    metrics = ["forgetting", "actual_learning", *REPLAY, *router_metrics]
    cells = aggregate(seeds, (*KEYS, "eval_set"), metrics)
    for row in cells:
        row["F_route_share"] = row["F_route"]/row["forgetting"] if abs(row["forgetting"]) > 1e-8 else None
    layer_cells = aggregate(layers, (*KEYS, "eval_set", "layer"), metrics)
    corr = correlations([{**r, "layer": -1} for r in cells]+layer_cells,
                        [{**r, "layer": -1} for r in seeds], metrics)
    pairs = pair_differences(seeds, metrics)
    pair_cells = aggregate(pairs, ("dataset","n_experts","pretrain_optimizer","eval_set"), metrics)
    paired_corr=[]
    for k, items in sorted(group(pair_cells, ("dataset","eval_set")).items()):
        for metric in metrics:
            if metric in ("forgetting", "actual_learning"):
                continue
            for name, es in [("E4_8_16", (4,8,16)), ("E4_16", (4,16))]:
                subset = [r for r in items if r["n_experts"] in es]
                n,rho = spearman(subset,metric)
                if n and n == len(subset):
                    paired_corr.append({"dataset":k[0],"eval_set":k[1],"architecture_group":name,"metric":metric,
                                        "n":n,"spearman_rho":rho})
    series = aggregate(trajectory, (*KEYS, "eval_set", "checkpoint_step", "horizon"),
                       ["learning", "forgetting",*REPLAY,*router_metrics])
    for file, rows in [("router_endpoint_layers.csv",endpoints),("router_matched_layers.csv",layers),
                       ("router_matched_seeds.csv",seeds),("router_matched_cells.csv",cells),
                       ("router_matched_layer_cells.csv",layer_cells),("router_correlations.csv",corr),
                       ("router_mismatch_pairs.csv",pairs),("router_mismatch_cells.csv",pair_cells),
                       ("router_mismatch_correlations.csv",paired_corr),("router_timecourse.csv",series)]:
        write_csv(out/file,rows)
    # Sanity check without interpolation: achieved learning can vary above the threshold,
    # so do not interpret these as the equal-learning comparison.
    _, eligible = select_interpolants(actual_eligible_selections(selections, objects), objects)
    eligible = [r for r in eligible if r["eval_set"] == "D0"]
    actual_metrics = ["forgetting", "actual_learning", *REPLAY, *HARD]
    actual_cells = aggregate(eligible, (*KEYS, "eval_set"), actual_metrics)
    actual_pairs = aggregate(pair_differences(eligible, actual_metrics),
                             ("dataset", "n_experts", "pretrain_optimizer", "eval_set"), actual_metrics)
    actual_corr = []
    for scope, rows in (("cell_mean", actual_cells), ("mismatch_delta", actual_pairs)):
        for k, items in sorted(group(rows, ("dataset",)).items()):
            items = [r for r in items if r["n_experts"] != 1]
            for metric in (*HARD, "F_route", "F_fixed", "actual_learning"):
                n, rho = spearman(items, metric)
                actual_corr.append({"dataset": k[0], "scope":scope, "metric":metric,
                                    "n": n, "spearman_rho":rho})
    for file, rows in (("router_actual_sensitivity_cells.csv",actual_cells),
                       ("router_actual_sensitivity_mismatch_cells.csv",actual_pairs),
                       ("router_actual_sensitivity_correlations.csv",actual_corr)):
        write_csv(out/file,rows)
    metadata = {"endpoint_runs":len(raws),"endpoint_layer_records":len(endpoints),"matched_selections":len(seeds)//2,
                "matched_layer_records":len(layers),
                "eval_set_identity":{"/".join(k):v for k,v in identities.items()},
                "support":"seed 42, original three horizons, per-horizon selected LR",
                "interpolation":"same brackets/weights as matched forgetting; scalar diagnostic proxies, not measured states",
                "correlation":"Spearman, equal mean across 10 layers then three FT seeds per design cell; E1 excluded; stratify dataset; no significance claims",
                "soft_coverage":"E1/4/16 saved rich metrics; E8 missing; dense E1 excluded from correlations",
                "hard_coverage":"all E have D0/D1 scored-token summary statistics; historical E8 lacks D1 endpoint hard IDs",
                "flip_cause":"all-position attribution fractions comparable across sparsities; scored-only E4/16 additionally available",
                "replay":"signed F_route and F_fixed interpolated linearly; cell share ratio of means"}
    (out/"router_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    make_plots(out, cells, layer_cells, series)
    print(json.dumps({k:metadata[k] for k in ("endpoint_runs","endpoint_layer_records","matched_selections","matched_layer_records")},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    extract = sub.add_parser("extract")
    extract.add_argument("paths", nargs="+")
    local = sub.add_parser("analyze")
    local.add_argument("--extracted",type=Path,required=True)
    local.add_argument("--endpoints",type=Path,required=True)
    local.add_argument("--selections",type=Path,required=True)
    local.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.action == "extract":
        for path in args.paths:
            print(json.dumps(read_saved_run(path), allow_nan=False))
    elif args.action == "analyze":
        analyze(args)
    else:
        parser.error("choose extract or analyze")


if __name__ == "__main__":
    main()
