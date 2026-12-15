from __future__ import annotations

import asyncio
import time
from urllib.parse import quote

import httpx
from httpx import USE_CLIENT_DEFAULT
from httpx._client import UseClientDefault
from httpx._types import TimeoutTypes

from rationai._resource import APIResource, AsyncAPIResource
from rationai.errors import SchedulingUnavailableError, raise_for_api_error
from rationai.types.executions import Execution


# A poll that fails on these is missed, not fatal: the next one tries again.
_TRANSIENT = (SchedulingUnavailableError, httpx.TransportError)


class Executions(APIResource):
    """Read, wait on and cancel durable executions."""

    def get(
        self,
        execution_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> Execution:
        """Fetch one execution.

        Args:
            execution_id: Execution ID.
            timeout: HTTP timeout for the request.

        Returns:
            The execution's current state.

        Raises:
            UnknownExecutionError: If the execution does not exist.
        """
        response = self._get(_path(execution_id), timeout=timeout)
        raise_for_api_error(response)
        return Execution.from_dict(response.json())

    def cancel(
        self,
        execution_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> Execution:
        """Request cancellation of an execution.

        Args:
            execution_id: Execution ID.
            timeout: HTTP timeout for the request.

        Returns:
            The execution after the cancellation request.

        Raises:
            UnknownExecutionError: If the execution does not exist.
        """
        response = self._post(f"{_path(execution_id)}/cancel", timeout=timeout)
        raise_for_api_error(response)
        return Execution.from_dict(response.json())

    def wait(
        self,
        execution_id: str,
        *,
        poll_interval: float = 2.0,
        wait_timeout: float | None = None,
    ) -> Execution:
        """Poll an execution until it has finished.

        Args:
            execution_id: Execution ID.
            poll_interval: Seconds between polls.
            wait_timeout: Seconds to wait in total; None waits forever.

        Returns:
            The finished execution, whether it succeeded, failed or was
            cancelled; a poll that meets a transient failure is skipped.

        Raises:
            UnknownExecutionError: If the execution does not exist.
            TimeoutError: If it does not finish within `wait_timeout`.
        """
        deadline = None if wait_timeout is None else time.monotonic() + wait_timeout
        while True:
            try:
                if (execution := self.get(execution_id)).finished:
                    return execution
            except _TRANSIENT:
                pass
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"execution {execution_id} did not finish in time")
            time.sleep(poll_interval)


class AsyncExecutions(AsyncAPIResource):
    """Read, wait on and cancel durable executions without blocking."""

    async def get(
        self,
        execution_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> Execution:
        """Fetch one execution.

        Args:
            execution_id: Execution ID.
            timeout: HTTP timeout for the request.

        Returns:
            The execution's current state.

        Raises:
            UnknownExecutionError: If the execution does not exist.
        """
        response = await self._get(_path(execution_id), timeout=timeout)
        raise_for_api_error(response)
        return Execution.from_dict(response.json())

    async def cancel(
        self,
        execution_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> Execution:
        """Request cancellation of an execution.

        Args:
            execution_id: Execution ID.
            timeout: HTTP timeout for the request.

        Returns:
            The execution after the cancellation request.

        Raises:
            UnknownExecutionError: If the execution does not exist.
        """
        response = await self._post(f"{_path(execution_id)}/cancel", timeout=timeout)
        raise_for_api_error(response)
        return Execution.from_dict(response.json())

    async def wait(
        self,
        execution_id: str,
        *,
        poll_interval: float = 2.0,
        wait_timeout: float | None = None,
    ) -> Execution:
        """Poll an execution until it has finished.

        Args:
            execution_id: Execution ID.
            poll_interval: Seconds between polls.
            wait_timeout: Seconds to wait in total; None waits forever.

        Returns:
            The finished execution, whether it succeeded, failed or was
            cancelled; a poll that meets a transient failure is skipped.

        Raises:
            UnknownExecutionError: If the execution does not exist.
            TimeoutError: If it does not finish within `wait_timeout`.
        """
        deadline = None if wait_timeout is None else time.monotonic() + wait_timeout
        while True:
            try:
                if (execution := await self.get(execution_id)).finished:
                    return execution
            except _TRANSIENT:
                pass
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"execution {execution_id} did not finish in time")
            await asyncio.sleep(poll_interval)


def _path(execution_id: str) -> str:
    return f"v1/executions/{quote(execution_id, safe='')}"
