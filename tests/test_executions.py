from __future__ import annotations

import unittest

import httpx

import rationai
from rationai.types import ExecutionError, ExecutionStatus
from tests.test_pipelines import RESULT, api_error, execution_body


class ExecutionTests(unittest.TestCase):
    def test_get_and_cancel_report_the_pipeline_and_its_result(self) -> None:
        requests: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append((request.method, request.url.path))
            if request.url.path.endswith("missing"):
                return api_error("unknown_execution", 404)
            return httpx.Response(
                200, json=execution_body(status="succeeded", result=RESULT)
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            execution = client.executions.get("execution-1")
            cancelled = client.executions.cancel("execution-1")
            with self.assertRaises(rationai.UnknownExecutionError):
                client.executions.get("missing")

        self.assertEqual(execution.pipeline_id, "prostate-heatmap")
        self.assertEqual(execution.pipeline_digest, "a1b2c3")
        self.assertEqual(execution.parameters, {"stride_fraction": 1.0})
        self.assertEqual(execution.status, ExecutionStatus.SUCCEEDED)
        self.assertEqual(cancelled.result, execution.result)
        assert execution.result is not None
        self.assertEqual(
            execution.result.models["prostate-classifier-1"].digest, "d1e2f3"
        )
        self.assertEqual(
            requests,
            [
                ("GET", "/v1/executions/execution-1"),
                ("POST", "/v1/executions/execution-1/cancel"),
                ("GET", "/v1/executions/missing"),
            ],
        )

    def test_wait_polls_until_the_execution_finishes(self) -> None:
        statuses = iter(["queued", "running", "failed"])

        def handler(request: httpx.Request) -> httpx.Response:
            status = next(statuses)
            error = {"code": "model_failed", "message": "the model failed"}
            return httpx.Response(
                200,
                json=execution_body(
                    status=status, error=error if status == "failed" else None
                ),
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            execution = client.executions.wait("execution-1", poll_interval=0)

        self.assertEqual(execution.status, ExecutionStatus.FAILED)
        self.assertEqual(
            execution.error, ExecutionError("model_failed", "the model failed")
        )

    def test_wait_gives_up_after_its_timeout(self) -> None:
        with (
            rationai.Client(
                base_url="http://model-service",
                transport=httpx.MockTransport(
                    lambda _request: httpx.Response(200, json=execution_body())
                ),
            ) as client,
            self.assertRaises(TimeoutError),
        ):
            client.executions.wait("execution-1", poll_interval=0, wait_timeout=0)


if __name__ == "__main__":
    unittest.main()
