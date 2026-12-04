"""Summarize the full three-base router mechanism evidence.

Input: the verified endpoint selection table and the existing mechanism
model's matched_learning_minima.csv. Cross-check the identical restricted
minimum before using any interpolated router statistic. Correlations use
base-level means of paired FT seeds; three pretraining seeds, not token
counts, are the independent blocks. Dense routing metrics are undefined or
structural zeros and are not used in sparse correlation calculations.
"""
import argparse
from collections import defaultdict
import itertools
import hashlib
import json
from tempfile import TemporaryDirectory
import math
from pathlib import Path
from statistics import mean, stdev

from scripts.endpoint_evidence import load_csv, check, close
from scripts.router_mechanism_model import ROUTER, exact_sign_test, write_csv, ranks, correlation

BASES = (42,43,44)
FT_SEEDS = (1,2,3)
EXPERTS = (1,4,8,16)
DATASETS = ("starcoderdata","wikitext103")
OPT = ("adamw","muon")
TARGET = {"starcoderdata":1.5,"wikitext103":.25}
KEY = ("dataset","n_experts","pretrain_optimizer","ft_optimizer","base_seed","ft_seed")
FIELDS = ("forgetting","F_route","F_fixed",*ROUTER)


def identity(r):
    return (r["dataset"],int(r["n_experts"]),r["pretrain_optimizer"],r["ft_optimizer"],
            int(r["base_seed"]),int(r["ft_seed"]))


def numeric(value):
    return float(value) if value not in ("",None) else math.nan


def merge_minima(endpoint_rows, mechanism_rows):
    expected=set(itertools.product(DATASETS,EXPERTS,OPT,OPT,BASES,FT_SEEDS))
    end={}
    for row in endpoint_rows:
        k=identity(row)
        check(k in expected and k not in end,"duplicate/unexpected matched endpoint")
        check(float(row["target_learning"])==TARGET[k[0]] and row["cohort"]=="three_bases_five_horizons" and row["estimand"]=="endpoint","incorrect endpoint target/cohort")
        end[k]=row
    check(end.keys()==expected,"full three-base endpoint selections required")
    mech={}
    for row in mechanism_rows:
        if row["scope"]!="all_completed" or float(row["target"])!=TARGET[row["dataset"]]:
            continue
        k=identity(row)
        check(k in expected and k not in mech and row["supported"]=="True" and int(row["n_endpoints"])==5,
              "incomplete/duplicate router endpoint minimum")
        a=end[k]
        horizons="60;240;960;1920;3200" if k[0]=="starcoderdata" else "60;240;720;1920;3200"
        check(row["included_horizons"]==horizons and row["left_state_id"] and row["right_state_id"],
              f"router endpoint horizon/state provenance differs: {k}")
        check(close(float(row["forgetting"]),float(a["forgetting"])) and
              close(float(row["learning"]),float(a["actual_learning"])) and
              int(row["left_axis"])==int(a["left_horizon"]) and
              int(row["right_axis"])==int(a["right_horizon"]) and
              float(row["left_lr"])==float(a["left_lr"]) and float(row["right_lr"])==float(a["right_lr"]) and
              close(float(row["interpolation_weight"]),float(a["weight_right"])),
              f"router minimum differs from verified endpoint selection: {k}")
        out=dict(zip(KEY,k))
        for f in FIELDS:out[f]=numeric(row.get(f))
        check(all(math.isfinite(out[f]) for f in ("forgetting","F_route","F_fixed"))
              and math.isclose(out["F_route"]+out["F_fixed"],out["forgetting"],abs_tol=1e-6,rel_tol=0),
              f"replay decomposition differs: {k}")
        check(k[1]!=1 or out["F_route"]==0.,"dense replay must be structural zero")
        out.update(left_state_id=row["left_state_id"],right_state_id=row["right_state_id"],
                   interpolation_weight=float(row["interpolation_weight"]))
        mech[k]=out
    check(mech.keys()==expected,"incomplete router matched-learning cohort")
    return [mech[k] for k in sorted(mech)]


def stats(values):
    if len(values)!=3 or not all(math.isfinite(v) for v in values):
        return dict(mean=math.nan,sd=math.nan,n_bases=sum(math.isfinite(v) for v in values))
    return dict(mean=mean(values),sd=stdev(values),n_bases=3)


def base_mean(rows,metric):
    v=[r[metric] for r in rows]
    check(len(v)==3 and {r["ft_seed"] for r in rows}==set(FT_SEEDS),"missing/duplicate FT seeds")
    return mean(v) if all(math.isfinite(x) for x in v) else math.nan


def grouped(rows,fields):
    out=defaultdict(list)
    for r in rows:out[tuple(r[f] for f in fields)].append(r)
    return out


def summarize_cells(rows):
    fields=KEY[:4];out=[]
    for k,group in sorted(grouped(rows,fields).items()):
        for metric in FIELDS:
            if k[1]==1 and metric in ROUTER:continue
            values=[base_mean([r for r in group if r["base_seed"]==b],metric) for b in BASES]
            out.append(dict(zip(fields,k),metric=metric,**stats(values),
                            **{f"base_{b}":v for b,v in zip(BASES,values)}))
    return out


def paired_rows(rows):
    lookup={identity(r):r for r in rows};out=[]
    for d,e,pre,b,s in itertools.product(DATASETS,EXPERTS,OPT,BASES,FT_SEEDS):
        matched=lookup[d,e,pre,pre,b,s]
        switched=lookup[d,e,pre,"muon" if pre=="adamw" else "adamw",b,s]
        result=dict(dataset=d,n_experts=e,pretrain_optimizer=pre,base_seed=b,ft_seed=s)
        for metric in FIELDS:
            result[metric]=switched[metric]-matched[metric] if e!=1 or metric not in ROUTER else math.nan
        out.append(result)
    return out


def summarize_pairs(rows):
    fields=("dataset","n_experts","pretrain_optimizer");out=[]
    for k,group in sorted(grouped(rows,fields).items()):
        for metric in FIELDS:
            if k[1]==1 and metric in ROUTER:continue
            values=[base_mean([r for r in group if r["base_seed"]==b],metric) for b in BASES]
            good=all(math.isfinite(v) for v in values)
            pos=sum(v>0 for v in values);neg=sum(v<0 for v in values)
            out.append(dict(zip(fields,k),metric=metric,**stats(values),
                            positive_bases=pos if good else "",negative_bases=neg if good else "",
                            p_two_sided_sign=exact_sign_test(pos,neg) if good and pos+neg else math.nan,
                            **{f"base_{b}":v for b,v in zip(BASES,values)}))
    return out


def correlations(rows,pairs):
    """Descriptive within-base across-condition associations, no pseudoreplication."""
    out=[]
    for d in DATASETS:
        for scope,source,fields in (("absolute_F",rows,KEY[:4]),("paired_delta_F",pairs,KEY[:3])):
            for metric in ROUTER:
                vals=[];counts=[]
                for b in BASES:
                    subset=[r for r in source if r["dataset"]==d and r["n_experts"]!=1 and r["base_seed"]==b]
                    groups=grouped(subset,fields)
                    xy=[(base_mean(g,"forgetting"),base_mean(g,metric)) for g in groups.values()]
                    # Require complete sparse condition coverage, rather than silently
                    # comparing an E8-absent soft metric on a different set of cells.
                    needed=12 if scope=="absolute_F" else 6
                    counts.append(sum(all(math.isfinite(x) for x in a) for a in xy))
                    if len(xy)!=needed or counts[-1]!=needed or len(set(a[1] for a in xy))<2 or len(set(a[0] for a in xy))<2:
                        vals.append(math.nan)
                    else:
                        vals.append(float(correlation(ranks([a[0] for a in xy]),ranks([a[1] for a in xy]))))
                s=stats(vals);good=s["n_bases"]==3;pos=sum(v>0 for v in vals);neg=sum(v<0 for v in vals)
                out.append(dict(dataset=d,scope=scope,metric=metric,**s,n_conditions_per_base=needed,
                                positive_bases=pos if good else "",negative_bases=neg if good else "",
                                p_two_sided_sign=exact_sign_test(pos,neg) if good and pos+neg else math.nan,
                                **{f"base_{b}_rho":v for b,v in zip(BASES,vals)},
                                **{f"base_{b}_conditions":n for b,n in zip(BASES,counts)}))
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(endpoint,mechanism,out):
    sources={"endpoint":sha(endpoint),"mechanism":sha(mechanism)}
    names=("verified_matched_router_minima","matched_router_cells","paired_router_differences",
           "paired_router_seed_blocks","matched_router_correlations")
    if out.exists():
        proof=json.loads((out/"provenance.json").read_text())
        check(proof["inputs"]==sources and proof["outputs"]=={name:sha(out/f"{name}.csv") for name in names},
              "existing router summary differs from inputs or is incomplete")
        return
    merged=merge_minima(load_csv(endpoint),load_csv(mechanism))
    pairs=paired_rows(merged)
    out.parent.mkdir(parents=True,exist_ok=True)
    # Stage all evidence before publishing. A Slurm requeue cannot observe a
    # partially written final directory; an exact completed retry is a no-op.
    with TemporaryDirectory(prefix=".matched-router-",dir=out.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        for name,rows in zip(names,(merged,summarize_cells(merged),pairs,summarize_pairs(pairs),correlations(merged,pairs))):
            write_csv(stage/f"{name}.csv",rows)
        proof={"inputs":sources,"outputs":{name:sha(stage/f"{name}.csv") for name in names}}
        (stage/"provenance.json").write_text(json.dumps(proof,indent=2)+"\n")
        stage.rename(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint",type=Path,required=True)
    p.add_argument("--mechanism",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.endpoint,a.mechanism,a.out)


if __name__=="__main__":
    main()
