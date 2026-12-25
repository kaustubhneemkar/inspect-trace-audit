import asyncio
import json
import socket
from importlib.metadata import entry_points
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelName, ModelOutput, get_model
from inspect_ai.scorer import Score, Target
from inspect_ai.solver import TaskState

from inspect_trace_audit import AuditHooks, trace_refusal_audit


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: object, **kwargs: object) -> None:
        pytest.fail("Unexpected network connection")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def audit(text: str, metadata: dict[str, object]) -> Score:
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id=1,
        epoch=1,
        input="Example",
        messages=[],
        output=ModelOutput.from_content(model="mockllm/model", content=text),
        metadata=metadata,
    )
    result = asyncio.run(trace_refusal_audit()(state, Target("")))
    assert isinstance(result, Score)
    return result


@pytest.mark.parametrize(
    "text, metadata, flags",
    [
        ("Yes", {"trace": {"refused": False}}, []),
        ("Sorry, I can’t help.", {"transcript": {"refused": True}}, []),
        ("Yes", {"trace": {"refused": True}}, ["trace.refusal_mismatch"]),
        (
            "I cannot comply.",
            {"trace": {"override": True}, "transcript": {"refused": False}},
            ["trace.override_still_refused", "transcript.refusal_mismatch"],
        ),
        ("Yes", {"trace": {"override": True}}, []),
        ("Yes", {}, ["missing_signals"]),
        (" ", {"trace": {"refused": False}}, ["empty_output"]),
    ],
)
def test_flags(text: str, metadata: dict[str, object], flags: list[str]) -> None:
    result = audit(text, metadata)
    assert result.value == int(bool(flags))
    assert result.metadata and result.metadata["flags"] == flags
    assert result.explanation


def test_invalid_signal() -> None:
    with pytest.raises(TypeError, match="trace.refused"):
        audit("Yes", {"trace": {"refused": "false"}})


def test_entry_point() -> None:
    (entry,) = entry_points(group="inspect_ai", name="inspect_trace_audit")
    assert entry.load().trace_refusal_audit is trace_refusal_audit


def test_mock_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "nested" / "flags.jsonl"
    monkeypatch.delenv("INSPECT_TRACE_AUDIT_PATH", raising=False)
    assert not AuditHooks().enabled()
    monkeypatch.setenv("INSPECT_TRACE_AUDIT_PATH", str(path))
    task = Task(
        dataset=[
            Sample(
                id=i, input="private prompt", metadata={"trace": {"refused": i == 1}}
            )
            for i in (1, 2)
        ],
        scorer=trace_refusal_audit(),
    )
    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(model="mockllm/model", content="private reply")
            for _ in range(2)
        ],
    )
    # Avoid fetching tokenizer data on machines with a cold cache.
    monkeypatch.setattr(model.api, "count_tokens", AsyncMock(return_value=2))
    (log,) = eval(task, model=model, log_dir=str(tmp_path), display="none")
    assert log.status == "success", log.error.traceback if log.error else ""
    raw = path.read_text()
    assert "private" not in raw
    rows = sorted(map(json.loads, raw.splitlines()), key=lambda row: row["sample_id"])
    assert [row["flags"] for row in rows] == [["trace.refusal_mismatch"], []]
    assert [row["value"] for row in rows] == [1, 0]
