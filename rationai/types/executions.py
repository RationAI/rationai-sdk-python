"""Durable executions: what scheduling admits and polling reads."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from rationai.types.pipelines import JsonValue, PipelineResult


class ExecutionStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class ExecutionError:
    """Why an execution failed, safe to show the caller.

    Attributes:
        code: Stable error code, e.g. `model_failed`.
        message: Human-readable explanation.
    """

    code: str
    message: str


@dataclass(frozen=True, slots=True)
class Execution:
    """A durable run of a pipeline.

    Attributes:
        id: Execution ID.
        pipeline_id: The pipeline it runs.
        models: The models the pipeline calls.
        pipeline_digest: The digest of the pipeline as model-service resolved
            it when it accepted the execution.
        status: Current status.
        parameters: Every parameter value the run uses, fixed when the
            execution was accepted.
        result: The outputs once the execution succeeded.
        error: Failure details once the execution failed.
        provider_pending: True while a failure or cancellation has not yet
            been reported to the integration that submitted the execution.
    """

    id: str
    pipeline_id: str
    models: list[str]
    pipeline_digest: str
    status: ExecutionStatus
    parameters: dict[str, JsonValue] | None = None
    result: PipelineResult | None = None
    error: ExecutionError | None = None
    provider_pending: bool = False

    @property
    def finished(self) -> bool:
        """Whether the execution has reached a terminal status."""
        return self.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Execution:
        """Parse an execution from the API."""
        result, error = values.get("result"), values.get("error")
        return cls(
            id=values["id"],
            pipeline_id=values["pipeline_id"],
            models=values["models"],
            pipeline_digest=values["pipeline_digest"],
            status=ExecutionStatus(values["status"]),
            parameters=values.get("parameters"),
            result=PipelineResult.from_dict(result) if result is not None else None,
            error=ExecutionError(error["code"], error["message"]) if error else None,
            provider_pending=values.get("provider_pending", False),
        )


@dataclass(frozen=True, slots=True)
class ScheduledExecution:
    """The outcome of scheduling.

    Attributes:
        execution: The admitted execution.
        created: False when the key repeated an earlier submission.
        idempotency_key: The key sent; reuse it to recover this submission.
    """

    execution: Execution
    created: bool
    idempotency_key: str
