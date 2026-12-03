"""Regression checks for the completed-wave endpoint extension."""
from pathlib import Path

import pytest

from scripts.endpoint_evidence import key, load_csv, normalize
from scripts.replicated_endpoint_evidence import merge, summarize

ROOT = Path(__file__).resolve().parent.parent
PRIOR = ROOT / "results/endpoint_evidence_20261202/selected_endpoints.csv"
REGISTRY = ROOT / "results/checkpoint_registry/runs.csv"


@pytest.fixture(scope="module")
def fixture():
    prior = [normalize(r) for r in load_csv(PRIOR)]
    registry = load_csv(REGISTRY)
    # Synthetic replicas: keep seed-42 changes, but respect each replica base's
    # actual pinned baseline. These are test fixtures, never scientific data.
    base = {(r["pretrain_optimizer"], r["base_seed"]): r for r in prior
            if r["n_experts"] == 8 and r["dataset"] == "wikitext103" and r["steps"] == 60}
    pin_source = {r["run_dir"]: r for r in registry}
    replicas, records, verified = [], [], {}
    for r in prior:
        if r["dataset"] != "wikitext103" or r["n_experts"] != 8 or r["steps"] < 1920:
            continue
        for b in (43,44):
            old = base[r["pretrain_optimizer"], b]
            stem = f"/test/replicate/{len(replicas)}"
            replica = dict(r, base_seed=b, source="finetune_replicated_e8",source_run=stem,
                           base_checkpoint_run=old["base_checkpoint_run"],
                           base_model_sha256=old["base_model_sha256"],
                           base_loss_d0=old["base_loss_d0"],base_loss_d1=old["base_loss_d1"],
                           loss_d0=old["base_loss_d0"]+r["forgetting"],
                           loss_d1=old["base_loss_d1"]-r["learning"],
                           run_id=f"test-{len(replicas)}",digest=f"test-digest-{len(replicas)}")
            records.append(dict(pin_source[old["source_run"]],run_dir=stem,stage="finetune_replicated_e8",ft_optimizer=r["ft_optimizer"],
                                ft_seed=str(r["ft_seed"]),lr=str(r["lr"]),length_steps=str(r["steps"]),
                                steps_completed=str(r["steps"])))
            replicas.append(replica)
            verified[replica["run_id"]] = replica["digest"]
    assert len(replicas) == 48
    return prior, replicas, registry+records, verified


def test_full_wave_and_unchanged_prior(fixture):
    prior, replicas, registry, verified = fixture
    rows = merge(prior, replicas, registry, verified)
    assert len(rows) == 720
    mapping = {key(r):r for r in rows}
    assert all(mapping[key(r)] == r for r in prior)
    out = summarize(rows)
    complete = {(r["dataset"],r["n_experts"]) for r in out["coverage"] if r["cohort_complete"]}
    assert complete == {("starcoderdata",8),("wikitext103",8)}
    assert len(out["endpoint_summary"]) == 40
    assert len(out["matched_cells"]) == 8
    assert len(out["matched_selections"]) == 72
    assert all(r["sd_unit"]=="pretraining-seed means" for r in out["matched_cells"])


def test_partial_wave_not_reported(fixture):
    prior, replicas, registry, verified = fixture
    out = summarize(merge(prior,replicas[:-1],registry,verified))
    assert {r["dataset"] for r in out["matched_cells"]} == {"starcoderdata"}
    assert next(r for r in out["coverage"] if r["n_experts"]==8 and r["dataset"]=="wikitext103")["completed"] == 179


@pytest.mark.parametrize("defect",["lr","digest","duplicate"])
def test_invalid_replication_rejected(fixture,defect):
    prior, replicas, registry, verified = fixture
    replicas = [dict(r) for r in replicas]
    if defect=="lr":
        replicas[0]["lr"] *= 2
    elif defect=="digest":
        replicas[0]["digest"] = "wrong"
    else:
        replicas.append(replicas[0])
    with pytest.raises(ValueError):
        merge(prior,replicas,registry,verified)


def test_frozen_prior_cannot_admit_unverified_replica(fixture):
    prior, replicas, registry, verified = fixture
    with pytest.raises(ValueError,match="prior cohort"):
        merge(prior[:-1],replicas,registry,verified)
    with pytest.raises(ValueError,match="prior cohort"):
        merge(prior+[replicas[0]],replicas[1:],registry,verified)


def test_coordinator_audit_required_for_complete_new_wave(fixture):
    from scripts.replicated_endpoint_evidence import validate_analyses
    prior, replicas, registry, verified = fixture
    rows = merge(prior,replicas,registry,verified)
    audits = []
    for t in (1920,3200):
        group = [r for r in rows if r["n_experts"]==8 and r["dataset"]=="wikitext103" and r["steps"]==t]
        rates = {(r["base_checkpoint_run"],r["ft_optimizer"],r["lr"]) for r in group}
        audits.append(dict(dataset="wikitext103",steps=t,
                           bases=sorted({r["base_checkpoint_run"] for r in group}),
                           seeds=[1,2,3],status="fixed_lrs",lr_selection_source="/frozen",
                           edge_winners=[],eval_packing="bestfit",runs_without_packing_field=0,
                           source_runs=[r["source_run"] for r in group],
                           lr_selection=[dict(base_run=b,ft_optimizer=f,lr=lr,selected=True) for b,f,lr in rates]))
    validate_analyses(rows,audits)
    with pytest.raises(ValueError,match="missing coordinator"):
        validate_analyses(rows,audits[:1])
    audits[0]["source_runs"].pop()
    with pytest.raises(ValueError,match="selected source missing"):
        validate_analyses(rows,audits)


def test_unsupported_target_is_not_extrapolated(fixture):
    prior, replicas, registry, verified = fixture
    rows = merge(prior,replicas,registry,verified)
    for r in rows:
        if r["n_experts"]==8 and r["dataset"]=="wikitext103":
            r["learning"] *= .01
    out = summarize(rows)
    wt = next(r for r in out["coverage"] if r["n_experts"]==8 and r["dataset"]=="wikitext103")
    assert wt["cohort_complete"] and not wt["target_supported"]
    assert len(out["endpoint_summary"]) == 40
    assert {r["dataset"] for r in out["matched_cells"]}=={"starcoderdata"}


def test_coordinator_logical_names_allow_physical_transfer_alias():
    from scripts.replicated_endpoint_evidence import validate_analyses
    from scripts.endpoint_evidence import LONG_HORIZONS
    from itertools import product
    dataset,expert="starcoderdata",16
    rows = []
    audits = []
    for t in LONG_HORIZONS[dataset]:
        group = []
        for pre,ft,b,s in product(("adamw","muon"),("adamw","muon"),(42,43,44),(1,2,3)):
            logical = f"e16-main-{pre}-s{b}"
            physical = "e16-xfer-muon-lr0.000904-s42" if (pre,b)==("muon",42) else logical
            group.append(dict(dataset=dataset,n_experts=expert,steps=t,pretrain_optimizer=pre,
                              ft_optimizer=ft,base_seed=b,ft_seed=s,base_checkpoint_run=physical,
                              lr=.01,source_run=f"/{t}/{logical}/{ft}/{s}"))
        rows.extend(group)
        audits.append(dict(dataset=dataset,steps=t,
                           bases=[f"e16-main-{p}-s{b}" for p,b in product(("adamw","muon"),(42,43,44))],
                           seeds=[1,2,3],status="fixed_lrs",lr_selection_source="/frozen",
                           edge_winners=[],eval_packing="bestfit",runs_without_packing_field=0,
                           source_runs=[r["source_run"] for r in group],
                           lr_selection=[dict(base_run=f"e16-main-{p}-s{b}",ft_optimizer=f,lr=.01,selected=True)
                                         for p,f,b in product(("adamw","muon"),("adamw","muon"),(42,43,44))]))
    validate_analyses(rows,audits)
