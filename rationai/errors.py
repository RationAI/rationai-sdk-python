from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import httpx


class RationAIAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int,
        retryable: bool,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        # model-service's id for the request, in its log lines.
        self.request_id = request_id


class InvalidRequestError(RationAIAPIError):
    pass


class UnknownPipelineError(RationAIAPIError):
    """No deployed pipeline has the requested ID."""


class UnknownModelError(RationAIAPIError):
    pass


class ScheduleConflictError(RationAIAPIError):
    pass


class SchedulingUnavailableError(RationAIAPIError):
    pass


class UnknownExecutionError(RationAIAPIError):
    pass


class PipelineRunnerBackpressureError(RationAIAPIError):
    """The pipeline runner has no free capacity now; retry later."""


class PipelineRunnerUnavailableError(RationAIAPIError):
    """Runs are unavailable or their outcome unknown."""


class UnauthenticatedError(RationAIAPIError):
    """The request carried no valid credentials."""


class ForbiddenError(RationAIAPIError):
    """The credentials do not allow this action."""


# Any other code, such as a failed run's own, raises the base class.
_ERROR_TYPES: dict[str, type[RationAIAPIError]] = {
    "invalid_request": InvalidRequestError,
    "unknown_pipeline": UnknownPipelineError,
    "unknown_model": UnknownModelError,
    "schedule_conflict": ScheduleConflictError,
    "scheduling_unavailable": SchedulingUnavailableError,
    "unknown_execution": UnknownExecutionError,
    "pipeline_runner_backpressure": PipelineRunnerBackpressureError,
    "pipeline_runner_unavailable": PipelineRunnerUnavailableError,
    "unauthenticated": UnauthenticatedError,
    "forbidden": ForbiddenError,
}


def raise_for_api_error(response: httpx.Response) -> None:
    """Raise model-service's error for a refused request.

    Args:
        response: The response to check.

    Raises:
        RationAIAPIError: The subclass for the body's
            `{"detail": {"code", "message", "retryable"}}`.
        httpx.HTTPStatusError: For an error status without that body.
    """
    if not response.is_error:
        return
    try:
        detail = response.json()["detail"]
        code, message, retryable = (
            detail["code"],
            detail["message"],
            detail["retryable"],
        )
    except (ValueError, KeyError, TypeError):
        response.raise_for_status()
        return
    raise _ERROR_TYPES.get(code, RationAIAPIError)(
        message,
        code=code,
        status_code=response.status_code,
        retryable=retryable,
        request_id=response.headers.get("x-request-id"),
    )


class UnsupportedFormatError(ValueError):
    """A stored output whose media type or version no reader knows."""
