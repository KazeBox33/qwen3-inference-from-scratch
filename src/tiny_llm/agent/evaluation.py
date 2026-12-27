"""Week 4, Day 7: evaluate one run from declared observable facts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .loop import AgentRun
from .protocol import AgentError, ToolAction
from .receipts import ReceiptStore
from .workspace import Workspace


def _require_type(value: object, kind: type, name: str) -> None:
    # The course API reports all invalid evaluation inputs as ValueError.
    if not isinstance(value, kind):
        raise ValueError(f"{name} must be an instance of {kind.__name__}")  # noqa: TRY004


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be blank")


def _relative_path(value: str, name: str) -> str:
    _require_text(value, name)
    path = Path(value)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\0" in value:
        raise ValueError(f"{name} must be a relative file path")
    return path.as_posix()


@dataclass(frozen=True)
class FileExpectation:
    """One exact UTF-8 file fact expected after the run."""

    path: str
    content: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _relative_path(self.path, "file path"))
        _require_type(self.content, str, "file content")


@dataclass(frozen=True)
class ResultExpectation:
    """One required substring in an observable tool result."""

    tool: str
    contains: str

    def __post_init__(self) -> None:
        _require_text(self.tool, "result tool")
        _require_text(self.contains, "result substring")


@dataclass(frozen=True)
class ReceiptExpectation:
    """Declared facts for one named durable effect receipt."""

    tool_call_id: str
    tool: str
    exit_state: str
    result_contains: str
    changed_artifacts: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _require_text(self.tool_call_id, "receipt call id")
        _require_text(self.tool, "receipt tool")
        _require_text(self.result_contains, "receipt result substring")
        if self.exit_state not in ("ok", "error"):
            raise ValueError("receipt exit_state must be 'ok' or 'error'")
        _require_type(self.changed_artifacts, tuple, "receipt changed_artifacts")
        paths = tuple(
            _relative_path(p, "changed artifact") for p in self.changed_artifacts
        )
        object.__setattr__(self, "changed_artifacts", paths)


@dataclass(frozen=True)
class EvaluationCase:
    """The observable facts one deterministic course case requires."""

    final_contains: str
    files: tuple[FileExpectation, ...] = field(default_factory=tuple)
    results: tuple[ResultExpectation, ...] = field(default_factory=tuple)
    receipts: tuple[ReceiptExpectation, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _require_text(self.final_contains, "final substring")
        for name, items, kind in (
            ("files", self.files, FileExpectation),
            ("results", self.results, ResultExpectation),
            ("receipts", self.receipts, ReceiptExpectation),
        ):
            if not isinstance(items, tuple) or not all(
                isinstance(i, kind) for i in items
            ):
                raise ValueError(
                    f"evaluation {name} must be a tuple of {kind.__name__}"
                )
        if len({f.path for f in self.files}) != len(self.files):
            raise ValueError("evaluation file paths must be unique")
        if len({r.tool_call_id for r in self.receipts}) != len(self.receipts):
            raise ValueError("evaluation receipt call ids must be unique")


@dataclass(frozen=True)
class EvaluationCheck:
    """One named PASS/FAIL result backed by an observable fact."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class EvaluationReport:
    """Stable ordered checks for one evaluation case."""

    checks: tuple[EvaluationCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(check.passed for check in self.checks)

    def render(self) -> str:
        lines = [f"evaluation: {'PASS' if self.passed else 'FAIL'}"]
        for check in self.checks:
            status = "PASS" if check.passed else "FAIL"
            lines.append(f"- {check.name}: {status} ({check.detail})")
        return "\n".join(lines)


def _check_file(workspace: Workspace, expected: FileExpectation) -> EvaluationCheck:
    name = f"file:{expected.path}"
    try:
        # Do not update the agent's read history or normalize line endings.
        path = workspace.resolve_path(expected.path)
        if not path.is_file():
            return EvaluationCheck(
                name, False, "evidence unavailable: not a regular file"
            )
        content = path.read_bytes().decode("utf-8")
    except (AgentError, OSError, UnicodeError) as error:
        return EvaluationCheck(name, False, f"evidence unavailable: {error}")
    matched = content == expected.content
    detail = "content matches" if matched else "content does not match"
    return EvaluationCheck(name, matched, detail)


def _check_result(run: AgentRun, expected: ResultExpectation) -> EvaluationCheck:
    matched = any(
        isinstance(event.action, ToolAction)
        and event.action.tool == expected.tool
        and event.result is not None
        and expected.contains in event.result
        for event in run.events
    )
    detail = "required result observed" if matched else "required result not observed"
    return EvaluationCheck(f"result:{expected.tool}", matched, detail)


def _check_receipt(
    store: ReceiptStore, expected: ReceiptExpectation
) -> EvaluationCheck:
    name = f"receipt:{expected.tool_call_id}"
    try:
        receipt = store.get(expected.tool_call_id)
    except (AgentError, OSError) as error:
        return EvaluationCheck(name, False, f"receipt lookup failed: {error}")
    if receipt is None:
        return EvaluationCheck(name, False, "receipt is absent")
    matched = (
        receipt.tool == expected.tool
        and receipt.exit_state == expected.exit_state
        and expected.result_contains in receipt.result
        and receipt.changed_artifacts == expected.changed_artifacts
    )
    detail = "receipt facts match" if matched else "receipt facts do not match"
    return EvaluationCheck(name, matched, detail)


def evaluate_run(
    run: AgentRun,
    workspace: Workspace,
    receipts: ReceiptStore,
    case: EvaluationCase,
) -> EvaluationReport:
    """Judge one run only from the observable facts declared by ``case``."""

    _require_type(run, AgentRun, "run")
    _require_type(workspace, Workspace, "workspace")
    _require_type(receipts, ReceiptStore, "receipts")
    _require_type(case, EvaluationCase, "case")

    final_ok = (
        run.completed and run.final is not None and case.final_contains in run.final
    )
    detail = "required final observed" if final_ok else "required final not observed"
    checks = [EvaluationCheck("final", final_ok, detail)]
    checks.extend(_check_file(workspace, item) for item in case.files)
    checks.extend(_check_result(run, item) for item in case.results)

    if case.receipts:
        # Reload a persisted log once: cached entries may outlive the on-disk evidence.
        try:
            store = (
                ReceiptStore(receipts.path) if receipts.path is not None else receipts
            )
        except (OSError, ValueError, RecursionError) as error:
            detail = f"receipt evidence unavailable: {error}"
            checks.extend(
                EvaluationCheck(f"receipt:{item.tool_call_id}", False, detail)
                for item in case.receipts
            )
        else:
            checks.extend(_check_receipt(store, item) for item in case.receipts)

    return EvaluationReport(tuple(checks))
