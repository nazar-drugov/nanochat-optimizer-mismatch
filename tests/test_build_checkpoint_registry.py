"""Checkpoint registry tests use only tiny fake files; no cluster access required."""

import csv
import json
import os
from pathlib import Path

from scripts import build_checkpoint_registry as r


def roots(tmp_path):
    items = [tmp_path / name for name in ("hgo_scratch", "hgo_pool", "nazar_ft", "nazar_legacy")]
    for path in items:
        path.mkdir()
    return items


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a real checkpoint")
    return path


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_ft(root, *, stage, base_seed=42, length=60, suffix=True, completed=True,
            model=None, recorded_model=None, sha=None, n_experts=8):
    base_name, dataset = f"e{n_experts}-main-adamw-s{base_seed}", "wikitext103"
    before = root / stage if stage else root
    directory = before / base_name / dataset / ("muon-lr0.00044-s1" + (f"-T{length}" if suffix else ""))
    cell = {"base_run": base_name, "pretrain_optimizer": "adamw", "ft_dataset": dataset,
            "ft_optimizer": "muon", "lr": .000443, "seed": 1, "n_experts": n_experts, "ft_steps": length}
    base = {"step": 11445, "user_config": {"seed": base_seed, "optimizer_name": "adamw"}}
    if model or recorded_model:
        base["model_file"] = str(model or recorded_model)
    if sha:
        base["model_sha256"] = sha
    write_json(directory / "config.json", {"cell": cell, "steps": length, "base": base,
                                        "branch": {"lengths": [60, length]} if suffix else None})
    touch(directory / "ckpt_000002.npz")
    if completed:
        write_json(directory / "result.json", dict(cell, status="completed", steps=length, steps_completed=length))
        touch(directory / f"ckpt_{length:06d}.npz")
    return directory


def indexed(rows):
    return {row["run_key"]: row for row in rows}


def test_primary_model_checkpoint_and_pool_mirror_no_metadata_reads(tmp_path, monkeypatch):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    directory = scratch / "base_checkpoints" / "e8-main-adamw-s42"
    mirror = pool / "base_checkpoints" / directory.name
    model = touch(directory / "model_011445.pt")
    meta = touch(directory / "meta_011445.json")  # intentionally malformed: never parse it
    optimizer0 = touch(directory / "optim_011445_rank0.pt")
    optimizer2 = touch(directory / "optim_011445_rank2.pt")
    route = touch(directory / "routing_011445.pt")
    pool_meta = touch(mirror / "meta_011445.json")
    touch(mirror / "meta_001526.json")  # only pool retains this step, no weights
    write_json(directory / "result.json", {"status": "completed", "num_iterations": 11445,
                                        "steps_trained": 11445, "settings": {"matrix_lr": .00131}})
    old_read = Path.read_text

    def guard(path, *args, **kwargs):
        if path.name.startswith("meta_"):
            raise AssertionError("must not read checkpoint metadata")
        return old_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guard)
    runs, checks, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings
    assert len(runs) == 1 and len(checks) == 2
    run = runs[0]
    assert run["run_key"] == "hgo:base_checkpoints/e8-main-adamw-s42"
    assert run["stage"] == "pretrain_main" and run["validity"] == "valid"
    assert run["lr"] == .00131 and run["length_steps"] == 11445 and run["base_seed"] == 42
    assert run["result_path"] == str(directory / "result.json") and run["pool_run_dir"] == str(mirror)
    early, last = checks
    assert early["step"] == 1526 and early["availability"] == "pool_only"
    assert early["has_model_weights"] == "no" and early["checkpoint_kind"] == "model_related_only"
    assert last["step"] == 11445 and last["availability"] == "scratch_and_pool"
    assert last["has_model_weights"] == "yes" and last["checkpoint_kind"] == "model_weights"
    assert last["model_path"] == str(model) and last["meta_path"] == str(meta)
    assert last["pool_meta_path"] == str(pool_meta) and last["routing_probe_path"] == str(route)
    assert json.loads(last["optimizer_paths"]) == [str(optimizer0), str(optimizer2)]


def test_finetune_base_reference_and_pool_checkpoint_paths(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    model = touch(scratch / "base_checkpoints" / "e8-main-adamw-s42" / "model_011445.pt")
    cell = make_ft(scratch, stage="finetune_pilot", model=model, sha="abc123")
    mirror = pool / cell.relative_to(scratch)
    touch(mirror / "ckpt_000060.npz")
    baseline = cell.parent / "base"
    base_arrays = touch(baseline / "base_arrays.npz")
    eval_set = touch(baseline / "eval_set_D1.pt")
    write_json(baseline / "base_metrics.json", {"base_step": 11445})
    touch(mirror.parent / "base" / "base_arrays.npz")
    runs, checks, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings and len(runs) == 3  # base weights, branch, shared eval (not an extra experiment)
    branch = next(x for x in runs if x["run_type"] == "finetune")
    assert branch["base_model_path"] == str(model) and branch["base_model_sha256"] == "abc123"
    assert branch["base_model_path_source"] == "recorded_existing"
    assert branch["length_steps"] == 60 and branch["lr"] == .000443  # full LR, not truncated filename
    assert branch["shared_base_eval_dir"] == str(baseline)
    bchecks = [x for x in checks if x["run_key"] == branch["run_key"]]
    assert len(bchecks) == 2
    assert all(x["checkpoint_kind"] == "finetune_eval_arrays" and x["has_model_weights"] == "no" for x in bchecks)
    assert bchecks[-1]["eval_npz_path"] == str(cell / "ckpt_000060.npz")
    assert bchecks[-1]["pool_eval_npz_path"] == str(mirror / "ckpt_000060.npz")
    shared = next(x for x in checks if x["checkpoint_kind"] == "shared_base_eval")
    assert shared["step"] == 0 and shared["base_eval_arrays_path"] == str(base_arrays)
    assert json.loads(shared["base_eval_set_paths"]) == [str(eval_set)]


def test_finetune_retained_weights_optimizer_and_shared_prefix(tmp_path, monkeypatch):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    short = make_ft(scratch, stage="finetune_pilot_e1", n_experts=1, length=60)
    longer = make_ft(scratch, stage="finetune_pilot_e1", n_experts=1, length=240)
    for cell in (short, longer):
        config = json.loads((cell / "config.json").read_text())
        config["attempt_id"] = "a" * 32
        write_json(cell / "config.json", config)
    first_model = touch(short / "model_000002.pt")
    first_optim = touch(short / "optim_000002_rank0.pt")
    os.link(first_model, longer / first_model.name)
    os.link(first_optim, longer / first_optim.name)
    meta = touch(short / "meta_000002.json")
    touch(longer / "meta_000002.json")
    # A model-only measurement and an optimizer-only partial save are reported
    # without claiming the other artifacts exist.
    partial = touch(short / "model_000004.pt")
    touch(longer / "optim_000008_rank0.pt")
    mirror = pool / short.relative_to(scratch)
    write_json(mirror / "config.json", json.loads((short / "config.json").read_text()))
    touch(mirror / "ckpt_000002.npz")
    touch(mirror / meta.name)
    old_read = Path.read_text
    def guard(path, *args, **kwargs):
        if path.name.startswith("meta_"):
            raise AssertionError("must not read checkpoint metadata")
        return old_read(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", guard)
    _, checkpoints, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings
    steps = {(x["run_dir"], x["step"]): x for x in checkpoints}
    a = steps[str(short), 2]
    b = steps[str(longer), 2]
    assert a["checkpoint_kind"] == b["checkpoint_kind"] == "finetune_model_weights_and_eval"
    assert a["has_model_weights"] == b["has_model_weights"] == "yes"
    assert a["has_optimizer_state"] == b["has_optimizer_state"] == "yes"
    assert a["model_path"] == str(first_model) and b["model_path"] == str(longer / first_model.name)
    assert json.loads(a["optimizer_paths"]) == [str(first_optim)]
    assert os.stat(a["model_path"]).st_ino == os.stat(b["model_path"]).st_ino
    assert a["pool_attempt_consistency"] == "same_attempt"
    assert a["pool_meta_path"] == str(mirror / meta.name) and not a["pool_model_path"]
    assert steps[str(short), 4]["model_path"] == str(partial)
    assert steps[str(short), 4]["checkpoint_kind"] == "finetune_model_weights"
    assert steps[str(short), 4]["has_optimizer_state"] == "no"
    assert steps[str(longer), 8]["checkpoint_kind"] == "finetune_related_only"
    assert steps[str(longer), 8]["has_optimizer_state"] == "yes"


def test_interrupted_archive_and_stale_pool_attempt_do_not_merge(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    active = make_ft(scratch, stage="finetune_pilot_e4", n_experts=4, length=240, completed=False)
    active_config = json.loads((active / "config.json").read_text())
    write_json(active / "config.json", {**active_config, "attempt_id": "a" * 32})
    mirror = pool / active.relative_to(scratch)
    write_json(mirror / "config.json", {**active_config, "attempt_id": "b" * 32})
    old_weight = touch(mirror / "model_000002.pt")
    old_eval = touch(mirror / "ckpt_000240.npz")
    archive = active.parents[2] / ".interrupted" / active.parent.parent.name / active.parent.name / (active.name + "." + "c" * 32)
    # No finalized config or evaluation array is necessary to discover an
    # interrupted branch that only managed to write a model.
    archive_weight = touch(archive / "model_000002.pt")
    runs, checkpoints, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings
    by_dir = {x["run_dir"]: x for x in runs}
    stale = by_dir[str(active)]
    assert stale["pool_attempt_consistency"] == "different_attempt"
    assert stale["attempt_id"] == "a" * 32 and stale["pool_attempt_id"] == "b" * 32
    archived = by_dir[str(archive)]
    assert archived["validity"] == "interrupted_archive" and archived["status"] == "incomplete"
    assert archived["base_seed"] == 42 and archived["length_steps"] == 240
    steps = {(x["run_dir"], x["step"]): x for x in checkpoints}
    assert steps[str(active), 2]["pool_model_path"] == str(old_weight)
    assert steps[str(active), 2]["has_model_weights"] == "no" and not steps[str(active), 2]["model_path"]
    assert steps[str(active), 240]["pool_eval_npz_path"] == str(old_eval)
    assert steps[str(active), 240]["checkpoint_kind"] == "stale_pool_artifacts"
    assert not steps[str(active), 240]["eval_npz_path"]
    assert steps[str(archive), 2]["model_path"] == str(archive_weight)


def test_archive_validity_and_nazar_standalone_no_length_suffix(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    short = make_ft(scratch, stage="finetune_pilot_v1_replaybug", length=60)
    long = make_ft(scratch, stage="finetune_pilot_v1_replaybug", length=240, completed=False)
    contiguous = make_ft(scratch, stage="finetune_pilot_v0_contiguous_eval", length=60)
    nazar_short = make_ft(nazar_ft, stage="", base_seed=42, length=60)
    nazar_long = make_ft(nazar_ft, stage="", base_seed=42, length=240)
    standalone = make_ft(nazar_ft, stage="", base_seed=44, length=720, suffix=False)
    smoke = touch(nazar_legacy / "chatsft_checkpoints" / "verify_chat" / "model_000001.pt")
    transfer = touch(scratch / "base_checkpoints" / "e8-xfer-adamw-lr0.000651-s42" / "model_011445.pt")
    runs, _, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings
    rows = {row["run_dir"]: row for row in runs}
    assert rows[str(short)]["validity"] == "unaffected_archive_excluded"
    assert rows[str(long)]["validity"] == "invalid_replaybug" and rows[str(long)]["status"] == "incomplete"
    assert rows[str(contiguous)]["validity"] == "invalid_contiguous_eval"
    assert rows[str(nazar_short)]["validity"] == "unaffected_archive_excluded"
    assert rows[str(nazar_long)]["validity"] == "invalid_replaybug"
    assert rows[str(standalone)]["stage"] == "finetune_main_reused_nazar"
    assert rows[str(standalone)]["validity"] == "valid" and rows[str(standalone)]["length_steps"] == 720
    assert rows[str(smoke.parent)]["validity"] == "verification_only"
    assert rows[str(transfer.parent)]["stage"] == "pretrain_transfer" and rows[str(transfer.parent)]["validity"] == "valid"


def test_new_sparsity_pilot_roots_are_separate_from_legacy_archive(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    dense = make_ft(scratch, stage="finetune_pilot_e1", n_experts=1, length=240)
    sparse = make_ft(nazar_legacy, stage="finetune_pilot_e16", n_experts=16, length=240)
    wrong = make_ft(scratch, stage="finetune_pilot_e4", n_experts=8, length=60)
    runs, _, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings
    rows = {row["run_dir"]: row for row in runs}
    assert rows[str(dense)]["validity"] == "valid"
    assert rows[str(sparse)]["validity"] == "valid" and rows[str(sparse)]["owner"] == "ndrugov"
    assert rows[str(wrong)]["validity"] == "needs_review"


def test_long_pilot_and_replicated_stage_roots(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    long = make_ft(nazar_legacy, stage="finetune_pilot_long_e16", n_experts=16, length=1920)
    replicated = make_ft(scratch, stage="finetune_replicated_e4", n_experts=4, length=3200)
    runs, _, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings
    rows = {row["run_dir"]: row for row in runs}
    assert rows[str(long)]["validity"] == "valid" and rows[str(long)]["owner"] == "ndrugov"
    assert rows[str(replicated)]["validity"] == "valid"


def test_pool_authoritative_pretrain_and_replicated_finetune(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    directory=pool/'base_checkpoints/e16-main-adamw-s43'
    model=touch(directory/'model_011445.pt')
    optimizer=touch(directory/'optim_011445_rank0.pt')
    write_json(directory/'result.json',{'status':'completed','num_iterations':11445,
                                         'steps_trained':11445,'settings':{'matrix_lr':.00109}})
    cell=make_ft(pool,stage='finetune_replicated_e16',n_experts=16,base_seed=43,length=3200,model=model)
    runs, checks, warnings=r.build_registry(scratch,pool,nazar_ft,nazar_legacy)
    assert not warnings
    by_dir={row['run_dir']:row for row in runs}
    assert by_dir[str(directory)]['availability']=='pool_only'
    assert by_dir[str(directory)]['validity']=='valid'
    assert by_dir[str(cell)]['availability']=='pool_only'
    assert by_dir[str(cell)]['base_model_path']==str(model)
    assert by_dir[str(cell)]['validity']=='valid'
    pt=next(row for row in checks if row['run_dir']==str(directory))
    assert pt['has_model_weights']=='yes' and pt['model_path']==str(model)
    assert pt['has_optimizer_state']=='yes' and json.loads(pt['optimizer_paths'])==[str(optimizer)]
    assert all(row['eval_npz_path'] and row['checkpoint_kind']=='finetune_eval_arrays'
               for row in checks if row['run_dir']==str(cell))


def test_nazar_public_pilot_keeps_distinct_paths_and_base_identity(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    public = tmp_path / "nazar_public"
    public.mkdir()
    name = "e8-main-adamw-s42"
    hgo_model = touch(scratch / "base_checkpoints" / name / "model_011445.pt")
    old_model = touch(nazar_legacy / "base_checkpoints" / name / "model_011445.pt")
    new_model = touch(public / "base_checkpoints" / name / "model_011445.pt")
    branch = make_ft(public, stage="finetune_pilot_e8", length=240, model=new_model, sha="new8")
    missing = make_ft(public, stage="finetune_pilot_e8", length=60,
                      recorded_model=public / "missing" / "model_011445.pt")
    old_branch = make_ft(nazar_ft, stage="", length=240, model=hgo_model)
    runs, checks, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy, public)
    assert not warnings
    assert len({row["run_key"] for row in runs}) == len(runs) == 6
    rows = {row["run_dir"]: row for row in runs}
    assert rows[str(old_model.parent)]["validity"] == "verification_only"
    new = rows[str(new_model.parent)]
    assert new["run_type"] == "pretrain" and new["validity"] == "valid"
    assert new["run_key"] == f"ndrugov:public:base_checkpoints/{name}"
    assert any(row["run_key"] == new["run_key"] and row["model_path"] == str(new_model) for row in checks)
    assert rows[str(old_branch)]["validity"] == "invalid_replaybug"
    assert rows[str(branch)]["validity"] == "valid"
    assert rows[str(branch)]["base_model_path"] == str(new_model)
    assert rows[str(branch)]["base_model_sha256"] == "new8"
    assert rows[str(missing)]["base_model_path"] == ""
    assert "missing or inaccessible" in rows[str(missing)]["note"]


def test_pool_only_incomplete_and_aliases(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    orphan = make_ft(pool, stage="finetune_main", base_seed=43, length=60)
    current = make_ft(scratch, stage="finetune_main", base_seed=44, length=60, completed=False)
    stale = make_ft(pool, stage="finetune_main", base_seed=44, length=60, completed=True)
    alias = scratch / "finetune_stage_link"
    alias.symlink_to(current.parents[2], target_is_directory=True)
    runs, checks, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings and len(runs) == 2  # no stage-link alias
    rows = {row["run_dir"]: row for row in runs}
    assert rows[str(orphan)]["availability"] == "pool_only" and rows[str(orphan)]["status"] == "completed"
    assert rows[str(current)]["status"] == "incomplete" and "stale" in rows[str(current)]["note"]
    assert rows[str(current)]["pool_result_path"] == str(stale / "result.json")
    assert any(x["step"] == 60 and x["availability"] == "pool_only" for x in checks if x["run_dir"] == str(current))


def test_base_path_fallback_and_lf_csv(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    public = tmp_path / "nazar_public"
    public.mkdir()
    model = touch(scratch / "base_checkpoints" / "e8-main-adamw-s42" / "model_011445.pt")
    cell = make_ft(scratch, stage="finetune_pilot", recorded_model="/unavailable/recorded/model.pt")
    out = tmp_path / "output"
    assert r.main(["--hgo-scratch", str(scratch), "--hgo-pool", str(pool),
                   "--nazar-finetune", str(nazar_ft), "--nazar-legacy", str(nazar_legacy),
                   "--nazar-public", str(public),
                   "--out", str(out)]) == 0
    for name in ("runs.csv", "checkpoints.csv"):
        assert b"\r\n" not in (out / name).read_bytes()
    with (out / "runs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    branch = next(x for x in rows if x["run_dir"] == str(cell))
    assert branch["base_model_recorded_path"] == "/unavailable/recorded/model.pt"
    assert branch["base_model_path"] == str(model)
    assert branch["base_model_path_source"] == "shared_hgo_path_inferred"


def test_missing_root_reported_as_partial(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    nazar_legacy.rmdir()
    _, _, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert len(warnings) == 1 and "missing or inaccessible" in warnings[0]


def test_empty_primary_directory_prevents_claiming_pool_result_is_current(tmp_path):
    scratch, pool, nazar_ft, nazar_legacy = roots(tmp_path)
    old = make_ft(pool, stage="finetune_main", base_seed=43, length=60)
    current = scratch / old.relative_to(pool)
    current.mkdir(parents=True)
    runs, _, warnings = r.build_registry(scratch, pool, nazar_ft, nazar_legacy)
    assert not warnings and len(runs) == 1
    assert runs[0]["run_dir"] == str(current) and runs[0]["status"] == "incomplete"
    assert "stale" in runs[0]["note"]


def test_nazar_nested_handoff_preserves_canonical_path_and_deduplicates_root_alias(tmp_path):
    scratch,pool,nazar_ft,nazar_legacy=roots(tmp_path)
    public=tmp_path/"nazar_public";public.mkdir()
    nested=public/"wikitext-replication-handoff-20261203"
    cell=make_ft(nested,stage="finetune_replicated_e16",base_seed=44,n_experts=16)
    locs,warnings=r.inventory(scratch,pool,nazar_ft,nazar_legacy,public)
    assert not warnings and len(locs)==1
    assert locs[0].owner=="ndrugov" and locs[0].scope=="public"
    assert locs[0].primary==cell and locs[0].key.startswith("ndrugov:public:finetune_replicated_e16/")
    (public/"finetune_replicated_e16").symlink_to(nested/"finetune_replicated_e16",target_is_directory=True)
    again,warnings=r.inventory(scratch,pool,nazar_ft,nazar_legacy,public)
    assert not warnings and len(again)==1 and again[0]==locs[0]


def test_nazar_nested_handoff_rejects_distinct_duplicate_primary(tmp_path):
    import pytest
    scratch,pool,nazar_ft,nazar_legacy=roots(tmp_path)
    public=tmp_path/"nazar_public";public.mkdir()
    make_ft(public,stage="finetune_replicated_e16",base_seed=44,n_experts=16)
    make_ft(public/"wikitext-replication-handoff-20261203",stage="finetune_replicated_e16",base_seed=44,n_experts=16)
    with pytest.raises(ValueError,match="duplicate distinct primary"):
        r.inventory(scratch,pool,nazar_ft,nazar_legacy,public)
