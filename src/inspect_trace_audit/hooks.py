"""Opt-in local JSONL sink for audit scores."""

import json
import os
from pathlib import Path

from inspect_ai.hooks import Hooks, SampleEnd, hooks

_ENV = "INSPECT_TRACE_AUDIT_PATH"


@hooks(name="audit", description="Append trace refusal audit flags to local JSONL.")
class AuditHooks(Hooks):
    """Write one record per scored sample, excluding prompt and response text."""

    def enabled(self) -> bool:
        return bool(os.getenv(_ENV))

    def needs_full_sample(self) -> bool:
        return False

    async def on_sample_end(self, data: SampleEnd) -> None:
        path = os.getenv(_ENV)
        if not path:
            return
        for name, score in (data.sample.scores or {}).items():
            if name.rsplit("/", 1)[-1] != "trace_refusal_audit":
                continue
            record = {
                "run_id": data.run_id,
                "eval_id": data.eval_id,
                "sample_id": data.sample.id,
                "epoch": data.sample.epoch,
                "value": score.value,
                "flags": (score.metadata or {})["flags"],
            }
            output = Path(path).expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            return
