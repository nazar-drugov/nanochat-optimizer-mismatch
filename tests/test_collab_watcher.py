"""Persistent delivery tests with a simulated shared inbox and no remote writes."""
import importlib.util
import json
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
import time

import pytest

SPEC = importlib.util.spec_from_file_location(
    "collab_watch", Path(__file__).resolve().parents[1] / "collab/bin/collab.py"
)
collab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collab)


@pytest.fixture
def inbox(tmp_path, monkeypatch):
    state, log, lock = [tmp_path / name for name in ("state.json", "watch.log", "watch.lock")]
    messages = [
        {"id": "M-001", "from": "nazar", "to": "harry", "type": "reply",
         "topic": "run-status", "subject": "Answer", "status": "open"}
    ]
    calls = []
    config = {"handler": "agent", "interval_seconds": 1, "max_parallel_handlers": 2}
    monkeypatch.setattr(collab, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(collab, "me", lambda: "harry")
    monkeypatch.setattr(collab, "personal", lambda name: config)
    monkeypatch.setattr(collab, "ref", lambda root: "origin/master")
    monkeypatch.setattr(collab, "watch_paths", lambda root: (state, log, lock))
    monkeypatch.setattr(collab, "remote_sha", lambda root: "abc")
    monkeypatch.setattr(collab, "fetch", lambda root: None)
    monkeypatch.setattr(collab, "messages", lambda root: [dict(m) for m in messages])
    monkeypatch.setattr(collab, "team", lambda root: (["harry", "nazar"], {}))
    monkeypatch.setattr(collab, "decisions", lambda root: {})

    def receipt(command, env, root, log, timeout):
        mid = env["COLLAB_MSG_ID"]
        calls.append(mid)
        next(m for m in messages if m["id"] == mid)["status"] = "acked"
        return 0

    monkeypatch.setattr(collab, "run_hook", receipt)
    return SimpleNamespace(state=state, lock=lock, messages=messages, calls=calls,
                           config=config, receipt=receipt)


def test_delivers_reply_and_records_shared_receipt(inbox):
    collab.main(["watch", "--once"])
    assert inbox.calls == ["M-001"]
    state = json.loads(inbox.state.read_text())
    assert state["pending"] == [] and state["retry"] == {}
    assert state["last_successful_poll"] and state["handler_configured"]
    assert state["running"] is False
    collab.main(["watch", "--once"])
    assert inbox.calls == ["M-001"]


def test_retry_after_success_without_receipt_and_migrate_seen(inbox, monkeypatch):
    inbox.state.write_text(json.dumps({"seen": ["M-001"]}))

    def no_receipt(command, env, root, log, timeout):
        inbox.calls.append(env["COLLAB_MSG_ID"])
        return 0

    monkeypatch.setattr(collab, "run_hook", no_receipt)
    collab.main(["watch", "--once"])
    assert inbox.calls == ["M-001"]
    state = json.loads(inbox.state.read_text())
    assert state["pending"] == ["M-001"]
    assert state["retry"]["M-001"]["failures"] == 1
    collab.main(["watch", "--once"])
    assert inbox.calls == ["M-001"]  # wait until retry is due
    state["retry"]["M-001"]["after"] = time.time() - 1
    inbox.state.write_text(json.dumps(state))
    monkeypatch.setattr(collab, "run_hook", inbox.receipt)
    collab.main(["watch", "--once"])
    assert inbox.calls == ["M-001", "M-001"]
    assert json.loads(inbox.state.read_text())["retry"] == {}


def test_rate_limited_message_remains_pending(inbox):
    inbox.config["max_handler_runs_per_hour"] = 1
    inbox.state.write_text(json.dumps({"handler_runs": [time.time()]}))
    collab.main(["watch", "--once"])
    assert inbox.calls == []
    state = json.loads(inbox.state.read_text())
    assert state["pending"] == ["M-001"]
    state["handler_runs"] = [time.time() - 3601]
    inbox.state.write_text(json.dumps(state))
    collab.main(["watch", "--once"])
    assert inbox.calls == ["M-001"]


def test_independent_handlers_for_all_incoming_types(inbox, monkeypatch):
    inbox.messages.append(dict(inbox.messages[0], id="M-002", type="notice"))
    barrier = Barrier(2, timeout=2)

    def simultaneous(*args):
        barrier.wait()
        return inbox.receipt(*args)

    monkeypatch.setattr(collab, "run_hook", simultaneous)
    collab.main(["watch", "--once"])
    assert sorted(inbox.calls) == ["M-001", "M-002"]
    assert json.loads(inbox.state.read_text())["pending"] == []


def test_remote_outage_remains_unverified(inbox, monkeypatch):
    monkeypatch.setattr(collab, "remote_sha", lambda root: None)
    collab.main(["watch", "--once"])
    assert inbox.calls == []
    state = json.loads(inbox.state.read_text())
    assert state["last_error"] == "remote branch unavailable"
    assert "last_successful_poll" not in state


def test_receive_is_idempotent_and_does_not_reopen(inbox, monkeypatch):
    record = inbox.messages[0]

    def find_message(root, mid):
        return {**record, "_text": collab.dump_md(record, "answer"), "_path": "message.md"}

    def commit(root, build, message):
        changes = build(root)
        if changes:
            record.update(collab.parse_md(changes["message.md"])[0])

    monkeypatch.setattr(collab, "find_message", find_message)
    monkeypatch.setattr(collab, "commit_on_remote", commit)
    collab.main(["receive", "M-001"])
    assert record["status"] == "acked"
    record["status"] = "done"
    collab.main(["receive", "M-001"])
    assert record["status"] == "done"


def test_acknowledged_pending_message_has_local_note(inbox):
    collab.main(["watch", "--once"])
    note = collab.pending_dir(inbox.state.parent) / "M-001.md"
    assert note.exists()
    assert "read but remains open" in note.read_text()


def test_legacy_handler_filters_do_not_drop_replies(inbox):
    inbox.config["handle_types"] = ["request", "question"]
    collab.main(["watch", "--once"])
    assert inbox.calls == ["M-001"]


def test_acknowledged_message_restored_after_restart(inbox):
    inbox.messages[0]["status"] = "acked"
    collab.main(["watch", "--once"])
    assert inbox.calls == []
    assert "awaiting resolution" in (collab.pending_dir(inbox.state.parent) / "M-001.md").read_text()


def test_atomic_pending_note_preserves_existing_content(tmp_path):
    collab.write_pending_note_once(tmp_path, "M-001", "first")
    collab.write_pending_note_once(tmp_path, "M-001", "duplicate")
    assert (collab.pending_dir(tmp_path) / "M-001.md").read_text() == "first\n"
    assert len(list(collab.pending_dir(tmp_path).iterdir())) == 1


def test_watch_status_uses_writable_lock_for_nfs(inbox, monkeypatch, capsys):
    import fcntl
    import os
    inbox.lock.touch()
    original = fcntl.flock

    def check_lock(fd, flags):
        assert (fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE) != os.O_RDONLY
        original(fd, flags)

    monkeypatch.setattr(collab.fcntl, "flock", check_lock)
    collab.main(["watch-status"])
    assert not json.loads(capsys.readouterr().out)["process_alive"]


def test_automatic_reply_does_not_send_after_manual_decline(inbox, monkeypatch):
    inbox.messages[0]["type"] = "question"
    inbox.messages[0]["status"] = "declined"
    inbox.messages[0]["thread"] = "M-001"
    inbox.messages[0]["turn"] = 1
    monkeypatch.setattr(collab, "find_message", lambda root, mid: dict(inbox.messages[0]))
    monkeypatch.setattr(collab, "commit_on_remote", lambda root, build, message: (
        None if not build(root) else pytest.fail("must not publish a reply")))
    mid = collab.send(inbox.state.parent, "nazar", "reply", "run-status", "Re: status",
                      "late answer", [], in_reply_to="M-001", only_if_no_reply=True)
    assert mid is None
