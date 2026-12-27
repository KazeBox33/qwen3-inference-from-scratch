"""Day 7 regressions for read-only evaluation and evidence provenance."""

import pytest

from tiny_llm.agent import (
    AgentEvent,
    AgentRun,
    EffectReceipt,
    EvaluationCase,
    FileExpectation,
    ReceiptExpectation,
    ReceiptStore,
    ResultExpectation,
    ToolAction,
    ToolPolicy,
    Workspace,
    evaluate_run,
)

DONE = AgentRun(True, "completed", "done", ())


@pytest.mark.parametrize("path", [".", "/app.py", "a/../b", "a\0b"])
def test_invalid_paths_rejected_for_files_and_changed_artifacts(path):
    with pytest.raises(ValueError):
        FileExpectation(path, "")
    with pytest.raises(ValueError):
        ReceiptExpectation("call", "edit_file", "ok", "edited", (path,))


def test_checking_a_file_does_not_count_as_an_agent_read(tmp_path):
    file = tmp_path / "note"
    file.write_bytes(b"")
    workspace = Workspace(ToolPolicy(tmp_path, allow_writes=True), lambda _: True)
    case = EvaluationCase("done", files=(FileExpectation("note", ""),))

    assert evaluate_run(DONE, workspace, ReceiptStore(), case).passed
    action = ToolAction("write_file", {"path": "note", "content": "changed"})
    assert "read the existing file" in workspace.execute(action)
    assert file.read_bytes() == b""


def test_symlink_fails_even_when_target_content_matches(tmp_path):
    target = tmp_path / "note"
    target.write_bytes(b"data")
    (tmp_path / "alias").symlink_to(target)
    case = EvaluationCase(
        "done",
        files=(FileExpectation("alias", "data"), FileExpectation("note", "data")),
    )
    report = evaluate_run(DONE, Workspace(ToolPolicy(tmp_path)), ReceiptStore(), case)
    assert [c.name for c in report.checks if not c.passed] == ["file:alias"]


def test_removed_receipt_log_cannot_pass_from_memory(tmp_path):
    path = tmp_path / "effects.jsonl"
    store = ReceiptStore(path)
    store.put(EffectReceipt("call", "run_command", {}, "ok", "success"))
    case = EvaluationCase(
        "done", receipts=(ReceiptExpectation("call", "run_command", "ok", "success"),)
    )
    workspace = Workspace(ToolPolicy(tmp_path))
    assert evaluate_run(DONE, workspace, store, case).passed
    path.rename(tmp_path / "archived.jsonl")
    report = evaluate_run(DONE, workspace, store, case)
    assert not report.passed
    assert report.checks[-1].name == "receipt:call"
    assert store.get("call") is not None
    assert not path.exists()


def test_expected_error_is_evidence_but_a_parse_error_is_not(tmp_path):
    action = ToolAction("run_command", {"argv": ["validate"]})
    observed = "status: 1\noutput:\ninvalid input"
    events = (
        AgentEvent(1, "not json", None, "error: not valid JSON"),
        AgentEvent(2, '{"tool":"run_command","argv":["validate"]}', action, observed),
    )
    run = AgentRun(True, "completed", "done", events)
    store = ReceiptStore()
    store.put(EffectReceipt("call", action.tool, action.arguments, "error", observed))
    case = EvaluationCase(
        "done",
        results=(ResultExpectation(action.tool, "invalid input"),),
        receipts=(ReceiptExpectation("call", action.tool, "error", "status: 1"),),
    )
    report = evaluate_run(run, Workspace(ToolPolicy(tmp_path)), store, case)
    assert report.passed
