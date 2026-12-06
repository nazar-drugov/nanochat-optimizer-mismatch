"""Endpoint-only matched learning and signed replay figures from audited data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.router_mechanism_model import correlation, groups, ranks, read_csv, write_csv
from scripts.cross_sparsity_replay import validate_selections


CELL = ("dataset", "n_experts", "pretrain_optimizer", "ft_optimizer")
PAIR = ("pretrain_optimizer", "ft_optimizer")
METRICS = {"flip_rate": "Base-route displacement", "maxvio": "MaxVio", "tv": "Marginal load TV"}
LABELS = {"starcoderdata": "StarCoderData", "wikitext103": "WikiText-103"}
EXPERT_COLORS = {"1": "#7A7A7A", "4": "#247CA5", "8": "#C66B00", "16": "#15856A"}
COLORS = ("#21678D", "#7EAACD", "#BD482A", "#D99068")
PAIRS = tuple((pre, ft) for pre in ("adamw", "muon") for ft in ("adamw", "muon"))
MARKERS = dict(zip(PAIRS, ("o", "^", "s", "D")))
PAIR_NAMES = {pair: f"{'AdamW' if pair[0]=='adamw' else 'Muon'} → {'AdamW' if pair[1]=='adamw' else 'Muon'}"
              for pair in PAIRS}
SCORES = ("forgetting", "F_route", "F_fixed")


def checked_mean(values, reported):
    if not np.isclose(np.mean(values), float(reported), atol=1e-9, rtol=0):
        raise ValueError("Seed-level source differs from reported cell mean")
    return float(reported)


def matched_layers(source):
    """One point per E/optimizer cell and layer, averaging the three FT seeds."""
    seeds = [row for row in read_csv(source/"router_matched_layers.csv") if row["eval_set"] == "D0"]
    layer_cells = [row for row in read_csv(source/"router_matched_layer_cells.csv") if row["eval_set"] == "D0"]
    values = groups(seeds, (*CELL, "layer"))
    n_expected = 2*4*4*10
    cell_keys = {tuple(row[k] for k in (*CELL, "layer")) for row in layer_cells}
    if len(values) != n_expected or len(layer_cells) != n_expected or cell_keys != values.keys():
        raise ValueError("Incomplete original-horizon per-layer evidence")
    output = []
    for row in layer_cells:
        key = tuple(row[k] for k in (*CELL, "layer"))
        sample = values[key]
        if {r["base_seed"] for r in sample} != {"42"} or {r["ft_seed"] for r in sample} != {"1", "2", "3"} or len(sample) != 3:
            raise ValueError(f"Invalid matched seed sample: {key}")
        point = dict(zip((*CELL, "layer"), key), n_ft_seeds=3, target_learning=float(sample[0]["target_learning"]),
                     actual_vertex_seeds=sum(r["selection_kind"]=="vertex" for r in sample))
        for metric in (*METRICS, "forgetting", "F_route", "actual_learning"):
            observed = np.array([float(r[metric]) for r in sample])
            point[metric] = checked_mean(observed, row[metric])
            point[f"{metric}_sd"] = float(row[f"{metric}_sd"])
            if not np.isclose(np.std(observed, ddof=1), point[f"{metric}_sd"], atol=1e-9):
                raise ValueError(f"Invalid matched seed spread: {key}")
        output.append(point)
    return output


def layer_correlations(rows):
    for (dataset, layer), values in sorted(groups(rows, ("dataset", "layer")).items()):
        sparse = [row for row in values if int(row["n_experts"]) != 1]
        if len({tuple(row[k] for k in CELL) for row in sparse}) != len(sparse):
            raise ValueError("Duplicate E/optimizer cell in a layer")
        for metric in METRICS:
            x = [row[metric] for row in sparse]
            y = [row["forgetting"] for row in sparse]
            yield dict(dataset=dataset, layer=layer, metric=metric, n_cells=len(sparse),
                       spearman=correlation(ranks(x), ranks(y)))


def matched_cell_means(rows):
    for key, layers in groups(rows, CELL).items():
        if len(layers) != 10:
            raise ValueError("Expected ten layers per matched cell")
        first = layers[0]
        if any(not np.isclose(row["forgetting"], first["forgetting"], atol=1e-9)
               for row in layers):
            raise ValueError("Forgetting should be the same outcome across layers")
        yield dict(zip(CELL, key), **{m: float(np.mean([r[m] for r in layers])) for m in METRICS},
                   forgetting=first["forgetting"], F_route=first["F_route"])


def endpoint_states(rows):
    endpoints = [row for row in rows if row["checkpoint_step"] == row["steps"]]
    by_source = {row["source_run"]: row for row in endpoints}
    if len(by_source) != len(endpoints):
        raise ValueError("Duplicate selected source endpoint")
    return by_source


def interpolate_docs(selections, states, archive_path):
    """Apply original min-F endpoint weights to audited signed per-document F/R."""
    validate_selections(selections)
    with np.load(archive_path, allow_pickle=False) as archive:
        lookup = {key: i for i, key in enumerate(archive["state_ids"].astype(str))}
        counts = archive["doc_counts"]
        keep = counts > 0
        if len(lookup) != len(archive["state_ids"]) or np.any(counts<0) or not keep.any():
            raise ValueError("Invalid audited D0 archive coordinates")
        values = {key: archive[key] for key in ("F", "R")}
        by_arm = {}
        for row in selections:
            left, right = (states[row[f"{side}_source_run"]] for side in ("left", "right"))
            for side, chosen in (("left", left), ("right", right)):
                if not all(row[key]==chosen[key] for key in (*CELL, "base_seed", "ft_seed")):
                    raise ValueError("Wrong arm/seed in matched bracket")
                if row[f"{side}_horizon"]!=chosen["steps"] or float(row[f"{side}_lr"]) != float(chosen["lr"]):
                    raise ValueError("Wrong selected horizon/LR in matched bracket")
            weight = float(row["weight_right"])
            if not 0<=weight<=1:
                raise ValueError("Invalid scalar interpolation weight")
            indices = lookup[left["state_id"]], lookup[right["state_id"]]
            record = np.stack([(1-weight)*v[indices[0]] + weight*v[indices[1]] for v in values.values()])
            if not np.isclose(np.average(record[0], weights=counts), float(row["forgetting"]), atol=1e-8):
                raise ValueError("Matched forgetting differs from D0 documents")
            key = tuple(row[k] for k in CELL)
            by_arm.setdefault(key, []).append(record[:, keep])
        if any(len(value)!=3 for value in by_arm.values()):
            raise ValueError("Incomplete matched-level document arm")
        return list(by_arm), np.stack([np.mean(x, axis=0) for x in by_arm.values()]), counts[keep]


def bootstrap_replay_shares(document_values, counts, reps=10000, seed=20261129):
    """Ratio of means; common multiplicities for numerator and denominator."""
    document_values = np.asarray(document_values, float)
    n_arms, n_outcomes, n_documents = document_values.shape
    if n_outcomes!=2 or len(counts)!=n_documents or np.any(counts<=0):
        raise ValueError("Need synchronized scored document F/R arrays")
    if not np.isfinite(document_values).all():
        raise ValueError("Nonfinite document replay values")
    totals = document_values * counts
    observed = totals.sum(axis=-1) / counts.sum()
    rng = np.random.default_rng(seed)
    boot = np.empty((reps,n_arms,2))
    for start in range(0,reps,256):
        n = min(256,reps-start)
        draw = rng.multinomial(n_documents,np.full(n_documents,1/n_documents),size=n)
        boot[start:start+n] = ((draw@totals.reshape(-1,n_documents).T)/(draw@counts)[:,None]).reshape(n,n_arms,2)
    results=[]
    for i,(f,r) in enumerate(observed):
        lo,hi = np.quantile(boot[:,i,1],[.025,.975])
        # Following the existing replay analysis, avoid ratios where draws
        # include near-zero or nonpositive total forgetting.
        valid = f>.05 and np.min(boot[:,i,0])>1e-6
        if valid:
            share = r/f
            share_lo,share_hi = np.quantile(boot[:,i,1]/boot[:,i,0],[.025,.975])
        else:
            share=share_lo=share_hi=np.nan
        results.append(dict(forgetting=f,F_route=r,R_lo=lo,R_hi=hi,R_over_F=share,
                            share_lo=share_lo,share_hi=share_hi,documents=n_documents,replicates=reps))
    return results


def replay_evidence(source, states, archive):
    selections=read_csv(source/"matched_selections.csv")
    keys,document_values,counts=interpolate_docs(selections,states,archive)
    expected={tuple(row[k] for k in CELL): row for row in read_csv(source/"replay_document_intervals.csv")}
    cells={tuple(row[k] for k in CELL): row for row in read_csv(source/"router_matched_cells.csv") if row["eval_set"]=="D0"}
    results=[]
    for key,values in zip(keys,bootstrap_replay_shares(document_values,counts)):
        reference=expected[key]
        for field,saved in (("F_route","mean"),("R_lo","percentile_2_5"),("R_hi","percentile_97_5")):
            if not np.isclose(values[field],float(reference[saved]),atol=1e-8,rtol=0):
                raise ValueError("Saved conditional replay interval disagrees")
        if not np.isclose(values["R_over_F"],float(cells[key]["F_route_share"]),atol=1e-9,rtol=0):
            raise ValueError("Saved matched cell replay share disagrees")
        results.append(dict(zip(CELL,key),**values,selection="fixed endpoint vertices and interpolation weights",
                            target_learning=float(next(r["target_learning"] for r in selections if tuple(r[k] for k in CELL)==key)),
                            n_ft_seeds=3,base_seed=42,seed=20261129))
    return results


def paired_replay_switches(rows, source):
    stored = {(row["dataset"],row["n_experts"],row["pretrain_optimizer"]): row
              for row in read_csv(source/"replay_document_contrasts.csv")}
    for key, arms in groups(rows, CELL[:-1]).items():
        matched = next(row for row in arms if row["pretrain_optimizer"] == row["ft_optimizer"])
        switched = next(row for row in arms if row is not matched)
        delta_f = switched["forgetting"] - matched["forgetting"]
        delta_r = switched["F_route"] - matched["F_route"]
        reference = stored[key]
        if not np.isclose(delta_r, float(reference["mean"]), atol=1e-8):
            raise ValueError("Conditional paired replay contrast disagrees")
        yield dict(zip(CELL[:-1],key), delta_F=delta_f, delta_R=delta_r,
                   delta_W=delta_f-delta_r,R_lo=float(reference["percentile_2_5"]),
                   R_hi=float(reference["percentile_97_5"]))


def actual_endpoints(states, extension, wikitext_extension=()):
    records=[{k: row[k] for k in (*CELL,"base_seed","ft_seed","steps",*SCORES,"reverse_order","learning","lr","source_run")}
             for row in states.values()]
    for dataset, additions in (("starcoderdata",extension),("wikitext103",wikitext_extension)):
        for row in additions:
            if row["scope"]=="extension" and int(row["steps"]) in (1920,3200):
                if row.get("dataset",dataset)!=dataset or row.get("base_seed","42")!="42":
                    raise ValueError("Extension endpoint dataset or base seed differs")
                records.append(dict(row,dataset=dataset,base_seed="42"))
    seen=set()
    for r in records:
        key=tuple(r[k] for k in (*CELL,"base_seed","ft_seed","steps"))
        if key in seen:
            raise ValueError("Duplicate actual endpoint seed/horizon")
        seen.add(key)
        if not all(np.isfinite(float(r[name])) for name in (*SCORES,"reverse_order","learning","lr")):
            raise ValueError("Nonfinite actual endpoint metrics")
        if not np.isclose(float(r["forgetting"]),float(r["F_route"])+float(r["F_fixed"]),atol=1e-8,rtol=0):
            raise ValueError("Actual endpoint replay decomposition disagrees")
        if r["n_experts"]=="1" and (float(r["F_route"])!=0. or float(r["reverse_order"])!=0.):
            raise ValueError("Dense endpoint replay must be structural zero")
    return records


def check_canonical_endpoints(records, canonical):
    """Require a bijection with the separately verified endpoint cohort."""
    actual={r["source_run"]:r for r in records}
    expected={r["source_run"]:r for r in canonical}
    if len(actual)!=len(records) or len(expected)!=len(canonical) or actual.keys()!=expected.keys():
        raise ValueError("Replay endpoints differ from canonical selected source paths")
    identity=(*CELL,"base_seed","ft_seed","steps")
    for path,row in actual.items():
        other=expected[path]
        if not all(row[name]==other[name] for name in identity):
            raise ValueError(f"Replay endpoint identity differs: {path}")
        if float(row["lr"])!=float(other["lr"]) or any(
            not np.isclose(float(row[name]),float(other[name]),atol=1e-10,rtol=0)
            for name in ("learning","forgetting")
        ):
            raise ValueError(f"Replay endpoint LR or tradeoff differs: {path}")


def actual_summary(records):
    for key,rows in sorted(groups(records,(*CELL,"steps")).items()):
        by_base=groups(rows,("base_seed",))
        if any(len(r)!=3 or {x["ft_seed"] for x in r}!={"1","2","3"} for r in by_base.values()):
            raise ValueError(f"Incomplete actual endpoint FT seed coverage: {key}")
        base_count=len(by_base)
        summary=dict(zip((*CELL,"steps"),key), n_bases=base_count,
                     base_seeds=",".join(sorted(k[0] for k in by_base)), n_ft_seeds_per_base=3,
                     spread_unit="pretrained-base means" if base_count>1 else "FT seeds conditional on base")
        for name in (*SCORES,"reverse_order","learning"):
            samples=np.array([np.mean([float(r[name]) for r in b]) for b in by_base.values()]) if base_count>1 else np.array([float(r[name]) for r in rows])
            summary[name]=float(samples.mean())
            summary[name+"_sd"]=float(samples.std(ddof=1))
        summary["R_over_F"]=summary["F_route"]/summary["forgetting"] if summary["forgetting"]>.05 else np.nan
        yield summary


def scatter_cell(ax,row,x,y,errors=False):
    pair=tuple(row[k] for k in PAIR)
    dense=row["n_experts"]=="1"
    color=EXPERT_COLORS[row["n_experts"]]
    ax.errorbar(row[x],row[y],xerr=row.get(x+"_sd") if errors else None,
                yerr=row.get(y+"_sd") if errors else None,fmt=MARKERS[pair],
                mfc="none" if dense else color,mec=color,color=color,ms=4 if dense else 5,
                lw=.7,capsize=1,alpha=.75 if dense else .9)


def legends(fig):
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],color=c,marker="o",ls="none",label=f"E={e}") for e,c in EXPERT_COLORS.items()]
    handles += [Line2D([0],[0],color=".35",marker=MARKERS[pair],ls="none",label=PAIR_NAMES[pair]) for pair in PAIRS]
    fig.legend(handles=handles,loc="outside lower center",ncols=4,frameon=False,fontsize=9)


def style(ax):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(alpha=.17)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plot_layer_scatter(rows,stats,out,plt):
    lookup={(row["dataset"],row["layer"],row["metric"]):row["spearman"] for row in stats}
    for dataset,label in LABELS.items():
        for metric,title in METRICS.items():
            fig,axes=plt.subplots(2,5,figsize=(12,5.7),sharex=True,sharey=True,layout="constrained")
            for i,ax in enumerate(axes.flat):
                xs=[row for row in rows if row["dataset"]==dataset and int(row["layer"])==i]
                for row in xs:
                    scatter_cell(ax,row,metric,"forgetting",errors=True)
                rho=lookup[dataset,str(i),metric]
                ax.set_title(f"Layer {i+1} · ρ={rho:+.2f}",fontsize=10)
                style(ax)
            axes[1,2].set_xlabel(title+" on D₀",fontsize=10)
            fig.supylabel("F(ℓ₀), nats/token")
            target = "1.50" if dataset == "starcoderdata" else "0.25"
            fig.suptitle(f"{label} · ℓ₀={target} · common original horizons · seed 42, 3 FT seeds\n"
                         "Endpoint interpolation / vertices · ρ over 12 sparse cells · FT-seed SD bars",fontsize=11)
            legends(fig)
            fig.savefig(out/f"layer_scatter_{metric}_{dataset}.png",dpi=155)
            plt.close(fig)


def plot_associations(rows,stats,out,plt):
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout="constrained",sharey=True)
    for (dataset,label),ax in zip(LABELS.items(),axes):
        for (metric,title),color in zip(METRICS.items(),COLORS):
            points=sorted([r for r in stats if r["dataset"]==dataset and r["metric"]==metric],key=lambda r:int(r["layer"]))
            ax.plot([int(r["layer"])+1 for r in points],[r["spearman"] for r in points],marker="o",ms=4,label=title,color=color)
        ax.set_xticks(range(1,11));ax.axhline(0,color=".5",lw=.7);ax.set_title(label)
        ax.set_ylim(-1,1);ax.set_xlabel("Layer");style(ax)
    axes[0].set_ylabel("Spearman ρ vs F(ℓ₀) · 12 sparse cells")
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Per-layer associations at matched endpoint learning")
    fig.savefig(out/"layer_spearman.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(9.8,6),layout="constrained")
    for ri,(dataset,label) in enumerate(LABELS.items()):
        for ci,(y,title) in enumerate((("forgetting","Forgetting"),("flip_rate","Base displacement"),("F_route","Replay reduction"))):
            ax=axes[ri,ci]
            for row in rows:
                if row["dataset"]==dataset:scatter_cell(ax,row,"tv",y)
            ax.set_xlabel("Marginal load TV on D₀")
            ax.set_ylabel(title);ax.set_title(label);style(ax)
    fig.suptitle("Matched endpoint cells · mean of ten layers, three FT seeds")
    legends(fig);fig.savefig(out/"marginal_load_tv.png",dpi=160);plt.close(fig)


def plot_matched_replay(rows,out,plt):
    fig,axes=plt.subplots(2,2,figsize=(9.2,6.5),layout="constrained")
    for ri,(dataset,label) in enumerate(LABELS.items()):
        for ci,(metric,lo,hi,title,scale) in enumerate((("F_route","R_lo","R_hi","Replay reduction R (nats/token)",1),
                                                        ("R_over_F","share_lo","share_hi","R / F (%)",100))):
            ax=axes[ri,ci]
            for j,pair in enumerate(PAIRS):
                r=sorted([r for r in rows if r["dataset"]==dataset and tuple(r[k] for k in PAIR)==pair],key=lambda r:int(r["n_experts"]))
                x=np.arange(len(r))+(j-1.5)*.13
                center=np.array([v[metric] for v in r])*scale
                lower=np.array([v[lo] for v in r])*scale
                upper=np.array([v[hi] for v in r])*scale
                ax.plot(x,center,marker=MARKERS[pair],color=COLORS[j],ls="none",label=PAIR_NAMES[pair],ms=5)
                ax.vlines(x,lower,upper,color=COLORS[j],lw=1.3)
            ax.set_xticks(np.arange(4),["1","4","8","16"])
            ax.set_xlabel("Experts E");ax.set_ylabel(title);ax.set_title(label);ax.axhline(0,color=".5",lw=.7);style(ax)
    handles, labels = axes[0,1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=4,fontsize=9,frameon=False)
    fig.suptitle("Matched endpoint replay · conditional D₀ document 95% intervals\n"
                 "Fixed LRs and selection weights · seed 42 · dense identity control",fontsize=11)
    fig.savefig(out/"matched_replay.png",dpi=170);plt.close(fig)


def plot_switches(rows,out,plt):
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.7),layout="constrained")
    for (dataset,label),ax in zip(LABELS.items(),axes):
        for j,(pre,color) in enumerate((("adamw",COLORS[0]),("muon",COLORS[2]))):
            subset=sorted([r for r in rows if r["dataset"]==dataset and r["pretrain_optimizer"]==pre],
                          key=lambda r:int(r["n_experts"]))
            xs=np.arange(len(subset))+(j-.5)*.22
            name = "AdamW" if pre=="adamw" else "Muon"
            ax.plot(xs,[r["delta_F"] for r in subset],marker="s",mfc="none",color=color,ls="none",
                    label=f"{name} base · ΔF")
            ax.plot(xs,[r["delta_R"] for r in subset],marker="o",color=color,ls="none",
                    label=f"{name} base · ΔR")
            ax.vlines(xs,[r["R_lo"] for r in subset],[r["R_hi"] for r in subset],color=color,lw=1.3)
        ax.axhline(0,color=".5",lw=.7);style(ax)
        ax.set_xticks(np.arange(4),["1","4","8","16"]);ax.set_xlabel("Experts E");ax.set_title(label)
    axes[0].set_ylabel("Switched − matched (nats/token)")
    axes[1].legend(fontsize=8,frameon=False)
    fig.suptitle("Optimizer-switch change in matched endpoint F and replay R\n"
                 "ΔR bars: paired D₀ document 95% intervals at fixed selection",fontsize=11)
    fig.savefig(out/"matched_replay_switches.png",dpi=170);plt.close(fig)


def plot_actual_endpoints(rows,out,plt):
    from matplotlib.lines import Line2D
    from scripts.plot_styles import pair_style
    for dataset,label in LABELS.items():
        fig,axes=plt.subplots(2,4,figsize=(11.2,5.6),layout="constrained")
        for ci,e in enumerate(("1","4","8","16")):
            for ri,(metric,scale,title) in enumerate((("F_route",1,"R (nats/token)"),("R_over_F",100,"R/F (%)"))):
                ax=axes[ri,ci]
                for j,pair in enumerate(PAIRS):
                    pts=sorted([r for r in rows if r["dataset"]==dataset and r["n_experts"]==e and tuple(r[k] for k in PAIR)==pair],key=lambda r:int(r["steps"]))
                    xs=[int(r["steps"]) for r in pts]
                    ys=[r[metric]*scale for r in pts]
                    appearance = pair_style(pair)
                    for x, y, rec in zip(xs, ys, pts):
                        ax.plot(x, y, color=appearance["color"], marker=MARKERS[pair], ms=4, ls="none",
                                markerfacecolor="white" if rec["base_seeds"] == "42" else appearance["color"])
                    for i in range(1,len(xs)):
                        ax.plot(xs[i-1:i+1],ys[i-1:i+1],lw=1.2,**appearance)
                    if metric=="F_route":
                        ax.errorbar(xs,ys,yerr=[r["F_route_sd"] for r in pts],fmt="none",color=appearance["color"],capsize=2,lw=.8)
                ax.axhline(0,c=".5",lw=.7);style(ax)
                ax.set_xscale("log");ax.set_xticks(sorted({int(r["steps"]) for r in rows if r["dataset"]==dataset and r["n_experts"]==e}))
                from matplotlib.ticker import ScalarFormatter,NullLocator
                ax.xaxis.set_major_formatter(ScalarFormatter());ax.xaxis.set_minor_locator(NullLocator())
                ax.tick_params(axis="x",labelsize=8,labelrotation=25)
                if ci==0:ax.set_ylabel(title)
                if ri==0:ax.set_title(f"E={e}")
                else:ax.set_xlabel("Endpoint horizon")
        handles=[Line2D([0],[0],**pair_style(pair),marker=MARKERS[pair],label=PAIR_NAMES[pair]) for pair in PAIRS]
        fig.legend(handles=handles,loc="outside lower center",ncols=4,fontsize=9,frameon=False)
        note = " · open markers: base 42 only"
        fig.suptitle(f"{label} · actual selected-LR endpoints · all audited available lengths{note}\n"
                     "R bars: SD over base means (3 bases) or FT seeds (1 base); ratios use cell means\n"
                     "Each E panel has its own vertical scale",fontsize=10)
        fig.savefig(out/f"actual_endpoint_replay_{dataset}.png",dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched",type=Path,default=Path("results/cross_sparsity"))
    parser.add_argument("--states",type=Path,required=True)
    parser.add_argument("--doc-archive",type=Path,required=True)
    parser.add_argument("--extension",type=Path,action="append",required=True,
                        help="Finalized StarCoderData pilot endpoint CSV; may be repeated")
    parser.add_argument("--wikitext-extension",type=Path,action="append",default=[],
                        help="Finalized WikiText pilot endpoint CSV; may be repeated")
    parser.add_argument("--canonical-endpoints",type=Path,
                        help="Separately verified selected endpoint cohort to reconcile")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    args.out.mkdir(parents=True,exist_ok=True)
    layers=matched_layers(args.matched);stats=list(layer_correlations(layers));cells=list(matched_cell_means(layers))
    states=endpoint_states(read_csv(args.states))
    replay=replay_evidence(args.matched,states,args.doc_archive)
    switches=list(paired_replay_switches(replay,args.matched))
    actual=actual_endpoints(states,
                            [row for path in args.extension for row in read_csv(path)],
                            [row for path in args.wikitext_extension for row in read_csv(path)])
    if args.canonical_endpoints:
        check_canonical_endpoints(actual,read_csv(args.canonical_endpoints))
    actual_rows=list(actual_summary(actual))
    for name,rows in (("matched_layer_points",layers),("matched_layer_spearman",stats),("matched_cell_tv",cells),
                      ("matched_replay_shares",replay),("matched_replay_switches",switches),
                      ("actual_replay_endpoints",actual),("actual_replay_cells",actual_rows)):
        write_csv(args.out/f"{name}.csv",rows)
    plot_layer_scatter(layers,stats,args.out,plt)
    plot_associations(cells,stats,args.out,plt)
    plot_matched_replay(replay,args.out,plt)
    plot_switches(switches,args.out,plt)
    plot_actual_endpoints(actual_rows,args.out,plt)
    inputs = [args.states,args.doc_archive,*args.extension,*args.wikitext_extension,
              *(args.matched/f"{name}.csv" for name in (
                "router_matched_layers","router_matched_layer_cells","router_matched_cells",
                "matched_selections","replay_document_intervals","replay_document_contrasts"))]
    if args.canonical_endpoints:
        inputs.append(args.canonical_endpoints)
    (args.out/"mechanism_provenance.json").write_text(json.dumps({
        "inputs_sha256": {str(path):file_digest(path) for path in inputs},
        "matched_cohort": "original selected-LR horizons, base42 and FT1–3, scalar interpolation",
        "actual_selected_endpoint_runs": len(actual),
        "matched_layer_cells": len(layers),
        "replay_bootstrap": "10,000 synchronized scored-document multiplicities, fixed brackets/LRs",
    },indent=2)+"\n")


if __name__=="__main__":
    main()
