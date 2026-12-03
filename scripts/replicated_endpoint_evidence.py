"""Endpoint-only update for completed three-base replication waves.

Preserve the dated seed-42 pilot cohort; never mix partially replicated
optimizer cells into the replicated comparison. New rows are exported from
the authoritative finalized result/config pairs, checked against the online
verification cache and checkpoint registry, and must reuse the seed-42 LR.
A cohort is reported only when all four optimizer pairs, five horizons,
and all nine (base seed, FT seed) combinations are present.
"""
import argparse
from collections import defaultdict
import itertools
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

BASES = (42, 43, 44)
PRIOR_SHA256 = "cd49732b3bfe2d023e25e69e1364e45e12b5569570f95bcc91a2aad9d7a3ad08"


def export_rows(root, expert, manifest=None):
    """Read the established finalized results; no model loading or training."""
    from scripts.log_finetune_wandb import load_cell, result_paths
    from nanochat.pretrain_sweep import load_base_manifest
    stage = f"finetune_replicated_e{expert}"
    pins = load_base_manifest(manifest) if manifest else None
    if expert != 8 and pins is None:
        raise ValueError("non-E8 replicas require the base manifest")
    for path in result_paths([root]):
        cell = load_cell(path, stage=stage, base_manifest=pins)
        m = cell.metadata
        if m["n_experts"] != expert or cell.summary["result_status"] != "completed":
            raise ValueError(f"unexpected or non-complete replica: {path}")
        point = cell.points[-1]
        d0, d1, l, f = (point[k] for k in ("loss_d0", "loss_d1", "learning", "forgetting"))
        yield dict(n_experts=expert, dataset=m["dataset"], steps=m["ft_steps"],
                   pretrain_optimizer=m["pretrain_optimizer"], ft_optimizer=m["ft_optimizer"],
                   base_seed=m["pretrain_seed"], ft_seed=m["ft_seed"], lr=m["lr"],
                   learning=l, forgetting=f, loss_d0=d0, loss_d1=d1,
                   base_loss_d0=d0-f, base_loss_d1=d1+l, source=stage,
                   source_run=str(path.parent), run_id=cell.run_id, digest=cell.source_digest,
                   **{k: m[k] for k in ("base_checkpoint_step", "base_checkpoint_run", "base_model_sha256") if k in m})


def merge(prior, replicas, registry, verified):
    from scripts.endpoint_evidence import (check, close, key, normalize, verify_pin, registry_lookup,
                                           FIELDS, NUMERIC, EXTRA, LONG_HORIZONS, EXPERTS)
    from scripts.matched_learning import PRE, FT_SEEDS
    allowed = set(itertools.product(LONG_HORIZONS, EXPERTS, PRE, PRE))
    expected = {(d,e,p,f,t,b,s) for d,e,p,f in allowed for t in LONG_HORIZONS[d]
                for b in BASES for s in FT_SEEDS}
    lookup = registry_lookup(registry)
    merged = {}
    seen_runs = set()
    for row in prior:
        row = normalize(row)
        k = key(row)
        check(k in expected and k not in merged, f"invalid/duplicate prior key: {k}")
        merged[k] = verify_pin(row, lookup)
    pilot = {k: r for k,r in merged.items() if k[-2] == 42}
    prior_keys = {k for k in expected if k[-2] == 42 or
                  (k[1] == 8 and (k[0] == "starcoderdata" or k[4] < 1920))}
    check(merged.keys() == prior_keys and len(pilot) == 480 and len(prior_keys) == 672,
          "December 2 prior cohort differs from the frozen 672 endpoints")
    for raw in replicas:
        row = normalize(raw)
        k = key(row)
        check(k in expected and k not in merged and k[-2] != 42, f"invalid/duplicate replica key: {k}")
        check(row["source"] == f"finetune_replicated_e{k[1]}" and row["run_id"] not in seen_runs
              and verified.get(row["run_id"]) == row["digest"], f"unverified or duplicate replica: {k}")
        seen_runs.add(row["run_id"])
        check(row["lr"] == pilot[(*k[:-2],42,k[-1])]["lr"], f"replica LR differs from seed-42 winner: {k}")
        merged[k] = verify_pin(row, lookup)
        check(lookup[row["source_run"]][0]["stage"] == row["source"],
              f"registry replica stage differs: {k}")
    basepins, baselines = {}, {}
    for k, row in merged.items():
        check(all(math.isfinite(row[f]) for f in NUMERIC) and row["lr"] > 0
              and close(row["loss_d0"]-row["base_loss_d0"], row["forgetting"])
              and close(row["base_loss_d1"]-row["loss_d1"], row["learning"]), f"invalid loss values: {k}")
        base = (k[1],k[2],k[-2])
        pin = tuple(row[f] for f in EXTRA)
        check(basepins.setdefault(base,pin) == pin, f"inconsistent base pin: {k}")
        for label, value in ((base+("D0",),row["base_loss_d0"]), (base+(k[0],"D1"),row["base_loss_d1"])):
            check(close(baselines.setdefault(label,value),value), f"inconsistent baseline: {k}")
    return [{f:merged[k][f] for f in FIELDS} for k in sorted(merged)]


def validate_analyses(rows, analyses):
    """Require the coordinator's fixed-LR identity/paired-data audit for new complete waves.

    Pre-existing E8 StarCoderData and the three E8 WikiText short horizons
    were already verified in the December 2 snapshot. The coordinator
    validates all paired data fingerprints and D0/D1 evaluation identities
    at each newly completed dataset/horizon, including base 42.
    """
    from scripts.endpoint_evidence import LONG_HORIZONS, EXPERTS, check
    from scripts.matched_learning import PRE, FT_SEEDS
    required = {}
    for dataset, expert in itertools.product(LONG_HORIZONS, EXPERTS):
        subset = [r for r in rows if (r["dataset"],r["n_experts"]) == (dataset,expert)]
        if len(subset) != 180:
            continue
        for t in LONG_HORIZONS[dataset]:
            if expert == 8 and (dataset == "starcoderdata" or t < 1920):
                continue
            required[(dataset,expert,t)] = [r for r in subset if r["steps"] == t]
    seen = set()
    for a in analyses:
        bases = a["bases"]
        experts = {int(b.split("-")[0][1:]) for b in bases}
        check(len(experts)==1,"coordinator analysis mixes sparsities")
        expert = experts.pop()
        k = a["dataset"],expert,a["steps"]
        check(k in required and k not in seen,"unexpected or duplicate coordinator analysis")
        seen.add(k)
        group = required[k]
        expected_bases = {f"e{expert}-main-{pre}-s{b}" for pre,b in itertools.product(PRE,BASES)}
        check(set(bases)==expected_bases and len(bases)==6 and sorted(a["seeds"])==list(FT_SEEDS)
              and a["status"]=="fixed_lrs" and a["lr_selection_source"] and not a["edge_winners"]
              and a["eval_packing"]=="bestfit" and not a["runs_without_packing_field"],
              "coordinator fixed-LR/data audit is incomplete")
        check(all(r["source_run"] in a["source_runs"] for r in group),
              "selected source missing from coordinator audit")
        valid_lrs = {(r["base_run"],r["ft_optimizer"],r["lr"]) for r in a["lr_selection"] if r["selected"]}
        expected_lrs = {(f'e{expert}-main-{r["pretrain_optimizer"]}-s{r["base_seed"]}',
                         r["ft_optimizer"],r["lr"]) for r in group}
        check(valid_lrs==expected_lrs and len(valid_lrs)==12,"coordinator selected LR differs")
    check(seen == required.keys(),"missing coordinator fixed-LR/data audit")


def summarize(rows):
    from scripts.endpoint_evidence import (LONG_HORIZONS, EXPERTS, TARGETS, balanced_values, check)
    from scripts.matched_learning import Cohort, Curve, Comparison, PRE, FT_SEEDS, vertex, support, analyze
    coverage, endpoints, cells, selections, pairs = [], [], [], [], []
    for dataset, expert in itertools.product(LONG_HORIZONS, EXPERTS):
        horizons = LONG_HORIZONS[dataset]
        subset = [r for r in rows if (r["dataset"],r["n_experts"]) == (dataset,expert)]
        complete = len(subset) == 180
        info = dict(dataset=dataset,n_experts=expert,completed=len(subset),expected=180,
                    cohort_complete=complete,target_learning=TARGETS[dataset],support_min="",
                    support_max="",target_supported=False)
        coverage.append(info)
        if not complete:
            continue
        curves = []
        for pre, ft, b, s in itertools.product(PRE, PRE, BASES, FT_SEEDS):
            points = sorted((vertex(r,"endpoint") for r in subset
                             if (r["pretrain_optimizer"],r["ft_optimizer"],r["base_seed"],r["ft_seed"]) == (pre,ft,b,s)),key=lambda v:v.axis)
            check(tuple(p.axis for p in points) == horizons,"incomplete replicated trajectory")
            curves.append(Curve(pre,ft,b,s,tuple(points)))
        comparison = Comparison(Cohort(dataset,"three_bases_five_horizons",BASES,horizons),"endpoint",None,tuple(curves))
        low,high = support(comparison)
        target = TARGETS[dataset]
        info.update(support_min=low,support_max=high,target_supported=low<=target<=high)
        for pre,ft,t in itertools.product(PRE,PRE,horizons):
            group = [r for r in subset if (r["pretrain_optimizer"],r["ft_optimizer"],r["steps"]) == (pre,ft,t)]
            lrs = {r["lr"] for r in group}
            check(len(lrs)==1,"replica LR differs across seeds")
            summary = dict(dataset=dataset,n_experts=expert,pretrain_optimizer=pre,ft_optimizer=ft,
                           steps=t,lr=lrs.pop(),n_base_seeds=3,n_ft_seeds=3,sd_unit="pretraining-seed means")
            for field in ("learning","forgetting","loss_d0","loss_d1"):
                vals = balanced_values(group,field)
                summary.update({"mean_"+field:mean(vals),"sd_"+field:stdev(vals)})
            endpoints.append(summary)
        if not info["target_supported"]:
            continue
        _,per_seed,chosen = analyze(comparison,target,details=True)
        selections.extend(dict(n_experts=expert,**r) for r in chosen)
        pairs.extend(dict(n_experts=expert,**r) for r in per_seed)
        for pre,ft in itertools.product(PRE,PRE):
            selected = [r for r in chosen if (r["pretrain_optimizer"],r["ft_optimizer"]) == (pre,ft)]
            vals = balanced_values(selected,"forgetting")
            cells.append(dict(dataset=dataset,n_experts=expert,pretrain_optimizer=pre,ft_optimizer=ft,
                              target_learning=target,mean_forgetting=mean(vals),sd_forgetting=stdev(vals),
                              n_base_seeds=3,n_ft_seeds=3,sd_unit="pretraining-seed means"))
    return dict(coverage=coverage,endpoint_summary=endpoints,matched_cells=cells,
                matched_selections=selections,matched_per_seed=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--root",type=Path,required=True)
    exp.add_argument("--expert",type=int,choices=(1,4,8,16),required=True)
    exp.add_argument("--manifest",type=Path)
    combine = sub.add_parser("combine")
    combine.add_argument("--prior",type=Path,required=True)
    combine.add_argument("--replicas",type=Path,action="append",required=True)
    combine.add_argument("--registry",type=Path,required=True)
    combine.add_argument("--analysis",type=Path,action="append",default=[])
    combine.add_argument("--verified",type=Path,required=True)
    combine.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.mode == "export":
        for row in export_rows(args.root,args.expert,args.manifest):
            print(json.dumps(row))
    else:
        from scripts.endpoint_evidence import load_csv
        from scripts.matched_learning import write_csv
        from scripts.endpoint_evidence import check
        check(hashlib.sha256(args.prior.read_bytes()).hexdigest()==PRIOR_SHA256,
              "prior file differs from the immutable December 2 source")
        check(not args.output.exists() or not any(args.output.iterdir()),"output must be empty")
        replicas = [json.loads(line) for p in args.replicas for line in p.read_text().splitlines()]
        rows = merge(load_csv(args.prior),replicas,load_csv(args.registry),json.loads(args.verified.read_text()))
        analyses = [json.loads(p.read_text()) for p in args.analysis]
        validate_analyses(rows,analyses)
        args.output.mkdir(parents=True,exist_ok=True)
        proof_fields = ("run_id","digest","source","source_run")
        if replicas:
            write_csv(args.output/"replica_wandb_provenance.csv",[{k:r[k] for k in proof_fields} for r in replicas])
        sources = [args.prior,args.registry,args.verified,*args.replicas,*args.analysis]
        (args.output/"provenance.json").write_text(json.dumps({
            "source_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "n_endpoints":len(rows),"n_new_replicas":len(replicas),
            "coordinator_audits":[str(p) for p in args.analysis]},indent=2)+"\n")
        write_csv(args.output/"selected_endpoints.csv",rows)
        for name,values in summarize(rows).items():
            if values:
                write_csv(args.output/(name+".csv"),values)


if __name__ == "__main__":
    main()
