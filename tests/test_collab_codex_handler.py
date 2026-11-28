"""The receiving adapter grants the model no project writes or compute access."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "collab/bin"))
    spec = importlib.util.spec_from_file_location("receive_test", ROOT / "collab/bin/receive_with_codex.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    message = {"id": "M-001", "to": "harry", "from": "nazar", "type": "question",
               "topic": "run-status", "subject": "Status?", "status": "open", "_text": "message"}
    writes = []

    def status(root, mid, target, note, only_open=False, expected_status=None):
        # The local note exists before remote acknowledgement.
        assert (tmp_path / "notes/M-001.md").exists()
        writes.append(target)
        if ((only_open and message["status"] != "open") or
                (expected_status is not None and message["status"] != expected_status)):
            return None
        message["status"] = target
        return "commit"

    monkeypatch.setattr(mod, "collab", SimpleNamespace(
        fetch=lambda root: None, find_message=lambda root, mid: dict(message),
        me=lambda: "harry",
        write_pending_note_once=lambda root, mid, text: note(mid, text),
        safe_id=lambda mid: mid, set_status=status,
        send=lambda *args, **kwargs: writes.append(("reply", kwargs["only_if_no_reply"])) or "M-002",
    ))
    def note(mid, text):
        path = tmp_path / "notes" / (mid + ".md")
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    return mod, message, writes


def test_automatic_authorized_factual_reply(adapter, tmp_path, monkeypatch):
    mod, msg, writes = adapter
    monkeypatch.setattr(mod, "run_agent", lambda *args: {
        "summary": "Asked for a status", "reply": "E1 complete", "needs_user": False})
    mod.deliver(tmp_path, "M-001", "codex", auto_reply=True)
    assert writes == ["acked", ("reply", True), "done"]


def test_needs_user_acknowledges_and_defers(adapter, tmp_path, monkeypatch):
    mod, msg, writes = adapter
    monkeypatch.setattr(mod, "run_agent", lambda *args: {
        "summary": "Requested new training", "reply": None, "needs_user": True})
    mod.deliver(tmp_path, "M-001", "codex", auto_reply=True)
    assert writes == ["acked"]
    assert "Requested new training" in (tmp_path / "notes/M-001.md").read_text()


def test_informational_reply_is_read_and_closed(adapter, tmp_path, monkeypatch):
    mod, msg, writes = adapter
    msg["type"] = "reply"
    monkeypatch.setattr(mod, "run_agent", lambda *args: {
        "summary": "Received update", "reply": "Do not send", "needs_user": False})
    mod.deliver(tmp_path, "M-001", "codex", auto_reply=True)
    assert writes == ["acked", "done"]


def test_other_receiver_wins_during_agent_read(adapter, tmp_path, monkeypatch):
    mod, msg, writes = adapter

    def already_handled(*args):
        msg["status"] = "done"
        return {"summary": "Read", "reply": "Duplicate", "needs_user": False}

    monkeypatch.setattr(mod, "run_agent", already_handled)
    mod.deliver(tmp_path, "M-001", "codex", auto_reply=True)
    assert writes == ["acked"]
    assert msg["status"] == "done"


def test_autoreply_stays_within_routine_information_topics(adapter, tmp_path, monkeypatch):
    mod, msg, writes = adapter
    msg["topic"] = "job-placement"
    monkeypatch.setattr(mod, "run_agent", lambda *args: {
        "summary": "New job", "reply": "Will submit", "needs_user": False})
    mod.deliver(tmp_path, "M-001", "codex", auto_reply=True)
    assert writes == ["acked"]
