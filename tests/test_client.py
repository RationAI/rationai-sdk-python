from __future__ import annotations

import unittest

import httpx
import lz4.frame
import numpy as np

import rationai
from rationai.types import ExecutionStatus, SharedArtifact
from tests.test_models import PROSTATE_CLASSIFIER
from tests.test_pipelines import (
    KEY,
    PROSTATE_HEATMAP,
    RESULT,
    execution_body,
    heatmap_request,
)


def model_service(requests: list[tuple[str, str]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        path = request.url.path
        if path.endswith("/v1/pipelines"):
            return httpx.Response(200, json=[PROSTATE_HEATMAP])
        if path.endswith("/run"):
            return httpx.Response(200, json=RESULT)
        if path.endswith("/schedule"):
            return httpx.Response(
                202, json={"execution": execution_body(), "created": True}
            )
        if path.endswith("/cancel"):
            return httpx.Response(200, json=execution_body(status="cancelled"))
        if "/v1/executions/" in path:
            return httpx.Response(200, json=execution_body())
        return httpx.Response(200, json=PROSTATE_CLASSIFIER)

    return httpx.MockTransport(handler)


PREFIXED_CALLS = [
    ("GET", "/model-service/v1/models/prostate-classifier-1"),
    ("GET", "/model-service/v1/pipelines"),
    ("POST", "/model-service/v1/pipelines/prostate-heatmap/run"),
    ("POST", "/model-service/v1/pipelines/prostate-heatmap/schedule"),
    ("GET", "/model-service/v1/executions/execution-1"),
    ("POST", "/model-service/v1/executions/execution-1/cancel"),
]


class ClientTests(unittest.TestCase):
    def test_every_resource_keeps_the_url_prefix(self) -> None:
        requests: list[tuple[str, str]] = []
        with rationai.Client(
            base_url="https://example.invalid/model-service/",
            transport=model_service(requests),
        ) as client:
            client.models.get("prostate-classifier-1")
            client.pipelines.list()
            client.pipelines.run("prostate-heatmap", heatmap_request())
            scheduled = client.pipelines.schedule("prostate-heatmap", heatmap_request())
            client.executions.get(scheduled.execution.id)
            client.executions.cancel(scheduled.execution.id)

        self.assertEqual(requests, PREFIXED_CALLS)

    def test_raw_inference_keeps_the_serve_url_prefix(self) -> None:
        paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.path)
            return httpx.Response(
                200,
                content=lz4.frame.compress(np.zeros(1, np.float32).tobytes()),
                headers={"x-output-shape": "1"},
            )

        with rationai.Client(
            serve_base_url="https://example.invalid/serve",
            transport=httpx.MockTransport(handler),
        ) as client:
            client.models.infer("virchow2", np.zeros((3, 2, 2), np.uint8))

        self.assertEqual(paths, ["/serve/virchow2/"])


class AsyncClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_async_resource_keeps_the_url_prefix(self) -> None:
        requests: list[tuple[str, str]] = []
        async with rationai.AsyncClient(
            base_url="https://example.invalid/model-service",
            transport=model_service(requests),
        ) as client:
            await client.models.get("prostate-classifier-1")
            (pipeline,) = await client.pipelines.list()
            result = await client.pipelines.run("prostate-heatmap", heatmap_request())
            scheduled = await client.pipelines.schedule(
                "prostate-heatmap", heatmap_request(), idempotency_key=KEY
            )
            await client.executions.get(scheduled.execution.id)
            cancelled = await client.executions.cancel(scheduled.execution.id)

        self.assertEqual(requests, PREFIXED_CALLS)
        self.assertEqual(pipeline.id, "prostate-heatmap")
        self.assertIsInstance(result.outputs["heatmap"], SharedArtifact)
        self.assertEqual(scheduled.idempotency_key, KEY)
        self.assertEqual(scheduled.execution.pipeline_id, "prostate-heatmap")
        self.assertEqual(cancelled.status, ExecutionStatus.CANCELLED)


if __name__ == "__main__":
    unittest.main()
