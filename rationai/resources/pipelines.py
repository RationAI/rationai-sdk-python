"""Pipelines: `GET /v1/pipelines`, and synchronous and scheduled runs of one."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import quote
from uuid import UUID, uuid4

import httpx
from httpx import USE_CLIENT_DEFAULT
from httpx._client import UseClientDefault
from httpx._types import TimeoutTypes
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from rationai._resource import APIResource, AsyncAPIResource
from rationai.errors import SchedulingUnavailableError, raise_for_api_error
from rationai.types.executions import Execution, ScheduledExecution
from rationai.types.pipelines import PipelineInfo, PipelineResult


if TYPE_CHECKING:
    from rationai.types.pipelines import PipelineRequest


# The idempotency key makes a repeated submission safe.
_retry_scheduling = retry(
    retry=retry_if_exception_type((SchedulingUnavailableError, httpx.TransportError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.25, max=2),
    reraise=True,
)


class Pipelines(APIResource):
    """List deployed pipelines and run them."""

    def list(
        self, *, timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT
    ) -> list[PipelineInfo]:
        """List the deployed pipelines.

        Args:
            timeout: HTTP timeout for the request.

        Returns:
            Every pipeline with its inputs, output, parameters and models.
        """
        response = self._get("v1/pipelines", timeout=timeout)
        raise_for_api_error(response)
        return [PipelineInfo.from_dict(item) for item in response.json()]

    def run(
        self,
        pipeline_id: str,
        request: PipelineRequest,
        *,
        run_timeout_seconds: float = 3600,
        timeout: TimeoutTypes | UseClientDefault = None,
    ) -> PipelineResult:
        """Run a pipeline and wait for its outputs.

        Args:
            pipeline_id: The pipeline, e.g. "prostate-heatmap".
            request: Inputs, parameters and output path.
            run_timeout_seconds: Server-side deadline from the time of this call.
            timeout: HTTP timeout; defaults to no timeout for this request.

        Returns:
            The run's outputs.

        Raises:
            UnknownPipelineError: If the pipeline is not deployed.
            InvalidRequestError: If the request does not fit the pipeline.
            PipelineRunnerBackpressureError: If the runner is busy or a model
                has no replica ready yet (e.g. scaled to zero); retry later,
                or schedule the run to have it wait.
        """
        response = self._post(
            _path(pipeline_id, "run"),
            json=_run_body(request, run_timeout_seconds),
            timeout=timeout,
        )
        raise_for_api_error(response)
        return PipelineResult.from_dict(response.json())

    def schedule(
        self,
        pipeline_id: str,
        request: PipelineRequest,
        *,
        run_timeout_seconds: int | None = None,
        idempotency_key: str | UUID | None = None,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> ScheduledExecution:
        """Schedule a durable run, retrying transient failures with the same key.

        Args:
            pipeline_id: The pipeline, e.g. "prostate-heatmap".
            request: Inputs, parameters and output path.
            run_timeout_seconds: Server-side execution deadline; None for the
                server's default.
            idempotency_key: Recovery key, a UUID; a random one if omitted.
                Model-service refuses any other key. Reuse the same key after a
                client restart to recover an ambiguous submission.
            timeout: HTTP timeout for each submission attempt.

        Returns:
            The admitted execution, replay flag, and idempotency key.

        Raises:
            UnknownPipelineError: If the pipeline is not deployed.
            ScheduleConflictError: If the key was used for another request.
            SchedulingUnavailableError: If scheduling stayed unavailable
                through every retry.
            httpx.TransportError: If the last attempt could not reach the server.
        """
        key = str(idempotency_key or uuid4())
        response = self._submit(
            _path(pipeline_id, "schedule"),
            {**request.to_dict(), "requested_timeout_seconds": run_timeout_seconds},
            key,
            timeout,
        )
        return _scheduled(response, key)

    @_retry_scheduling
    def _submit(
        self,
        path: str,
        body: dict[str, object],
        key: str,
        timeout: TimeoutTypes | UseClientDefault,
    ) -> httpx.Response:
        response = self._post(
            path, json=body, headers={"idempotency-key": key}, timeout=timeout
        )
        raise_for_api_error(response)
        return response


class AsyncPipelines(AsyncAPIResource):
    """List deployed pipelines and run them without blocking the event loop."""

    async def list(
        self, *, timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT
    ) -> list[PipelineInfo]:
        """List the deployed pipelines.

        Args:
            timeout: HTTP timeout for the request.

        Returns:
            Every pipeline with its inputs, output, parameters and models.
        """
        response = await self._get("v1/pipelines", timeout=timeout)
        raise_for_api_error(response)
        return [PipelineInfo.from_dict(item) for item in response.json()]

    async def run(
        self,
        pipeline_id: str,
        request: PipelineRequest,
        *,
        run_timeout_seconds: float = 3600,
        timeout: TimeoutTypes | UseClientDefault = None,
    ) -> PipelineResult:
        """Run a pipeline and wait for its outputs.

        Args:
            pipeline_id: The pipeline, e.g. "prostate-heatmap".
            request: Inputs, parameters and output path.
            run_timeout_seconds: Server-side deadline from the time of this call.
            timeout: HTTP timeout; defaults to no timeout for this request.

        Returns:
            The run's outputs.

        Raises:
            UnknownPipelineError: If the pipeline is not deployed.
            InvalidRequestError: If the request does not fit the pipeline.
            PipelineRunnerBackpressureError: If the runner is busy or a model
                has no replica ready yet (e.g. scaled to zero); retry later,
                or schedule the run to have it wait.
        """
        response = await self._post(
            _path(pipeline_id, "run"),
            json=_run_body(request, run_timeout_seconds),
            timeout=timeout,
        )
        raise_for_api_error(response)
        return PipelineResult.from_dict(response.json())

    async def schedule(
        self,
        pipeline_id: str,
        request: PipelineRequest,
        *,
        run_timeout_seconds: int | None = None,
        idempotency_key: str | UUID | None = None,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> ScheduledExecution:
        """Schedule a durable run, retrying transient failures with the same key.

        Args:
            pipeline_id: The pipeline, e.g. "prostate-heatmap".
            request: Inputs, parameters and output path.
            run_timeout_seconds: Server-side execution deadline; None for the
                server's default.
            idempotency_key: Recovery key, a UUID; a random one if omitted.
                Model-service refuses any other key. Reuse the same key after a
                client restart to recover an ambiguous submission.
            timeout: HTTP timeout for each submission attempt.

        Returns:
            The admitted execution, replay flag, and idempotency key.

        Raises:
            UnknownPipelineError: If the pipeline is not deployed.
            ScheduleConflictError: If the key was used for another request.
            SchedulingUnavailableError: If scheduling stayed unavailable
                through every retry.
            httpx.TransportError: If the last attempt could not reach the server.
        """
        key = str(idempotency_key or uuid4())
        response = await self._submit(
            _path(pipeline_id, "schedule"),
            {**request.to_dict(), "requested_timeout_seconds": run_timeout_seconds},
            key,
            timeout,
        )
        return _scheduled(response, key)

    @_retry_scheduling
    async def _submit(
        self,
        path: str,
        body: dict[str, object],
        key: str,
        timeout: TimeoutTypes | UseClientDefault,
    ) -> httpx.Response:
        response = await self._post(
            path, json=body, headers={"idempotency-key": key}, timeout=timeout
        )
        raise_for_api_error(response)
        return response


def _run_body(
    request: PipelineRequest, run_timeout_seconds: float
) -> dict[str, object]:
    deadline = datetime.now(UTC) + timedelta(seconds=run_timeout_seconds)
    return {**request.to_dict(), "deadline_at": deadline.isoformat()}


def _scheduled(response: httpx.Response, key: str) -> ScheduledExecution:
    body = response.json()
    return ScheduledExecution(
        Execution.from_dict(body["execution"]), body["created"], key
    )


def _path(pipeline_id: str, action: str) -> str:
    return f"v1/pipelines/{quote(pipeline_id, safe='')}/{action}"
