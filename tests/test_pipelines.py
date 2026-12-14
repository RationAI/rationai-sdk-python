from __future__ import annotations

import json
import unittest
from datetime import datetime
from uuid import UUID

import httpx

import rationai
from rationai.types import (
    ExecutionStatus,
    ModelRun,
    PipelineOutput,
    PipelineParameter,
    PipelineRequest,
    SharedArtifact,
)


KEY = "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
SCORE_GRID = "application/vnd.rationai.score-grid+npz; version=1"

# What POST /v1/pipelines/prostate-heatmap/run answers: its one output and
# what its model ran.
RESULT = {
    "outputs": {
        "heatmap": {
            "path": "/shared/outputs/heatmap.npz",
            "media_type": SCORE_GRID,
        },
    },
    "models": {
        "prostate-classifier-1": {
            "digest": "d1e2f3",
            "weights_revision": "file:///weights/prostate.onnx@sha256:abc",
            "execution_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        }
    },
}


def execution_body(
    *, status: str = "queued", result: object = None, error: object = None
) -> dict[str, object]:
    return {
        "id": "execution-1",
        "pipeline_id": "prostate-heatmap",
        "models": ["prostate-classifier-1"],
        "pipeline_digest": "a1b2c3",
        "status": status,
        "parameters": {"stride_fraction": 1.0},
        "result": result,
        "error": error,
        "provider_pending": False,
    }


def api_error(code: str, status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code,
        json={
            "detail": {
                "code": code,
                "message": f"safe {code}",
                "retryable": code == "scheduling_unavailable",
            }
        },
    )


def heatmap_request() -> PipelineRequest:
    return PipelineRequest(
        inputs={"slide": "slides/input.svs", "region_of_interest": "roi.geojson"},
        root="/shared",
        output_path="outputs/heatmap.npz",
        parameters={"stride_fraction": 1.0},
    )


# GET /v1/pipelines as model-service answers it for the prostate heatmap.
PROSTATE_HEATMAP = {
    "id": "prostate-heatmap",
    "summary": "Scores each tile of a prostate slide into a heatmap.",
    "inputs": {
        "slide": {"required": True},
        "region_of_interest": {"required": False},
    },
    "outputs": {
        "heatmap": {
            "format": "score_grid",
            "media_type": "application/vnd.rationai.score-grid+npz; version=1",
        }
    },
    "parameters": {
        "stride_fraction": {
            "schema": {
                "type": "number",
                "minimum": 0.05,
                "maximum": 1,
                "description": "How far apart tiles are.",
            },
            "default": 0.5,
        },
    },
    "models": ["prostate-classifier-1"],
    "providers": {},
}


class PipelineCatalogTests(unittest.TestCase):
    def test_pipelines_list_inputs_output_parameters_and_models(self) -> None:
        paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.path)
            return httpx.Response(200, json=[PROSTATE_HEATMAP])

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            (pipeline,) = client.pipelines.list()

        self.assertEqual(paths, ["/v1/pipelines"])
        self.assertEqual(pipeline.id, "prostate-heatmap")
        self.assertEqual(pipeline.inputs, {"slide": True, "region_of_interest": False})
        self.assertEqual(
            pipeline.outputs["heatmap"], PipelineOutput("score_grid", SCORE_GRID)
        )
        self.assertEqual(
            pipeline.parameters,
            {
                "stride_fraction": PipelineParameter(
                    schema={
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 1,
                        "description": "How far apart tiles are.",
                    },
                    default=0.5,
                )
            },
        )
        self.assertEqual(pipeline.models, ["prostate-classifier-1"])


class PipelineRunTests(unittest.TestCase):
    def test_run_posts_the_request_without_a_model_and_parses_the_outputs(
        self,
    ) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=RESULT)

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            result = client.pipelines.run(
                "prostate-heatmap", heatmap_request(), run_timeout_seconds=30
            )

        (sent,) = captured
        self.assertEqual(
            (sent.method, sent.url.path), ("POST", "/v1/pipelines/prostate-heatmap/run")
        )
        body = json.loads(sent.content)
        deadline = datetime.fromisoformat(body.pop("deadline_at"))
        self.assertIsNotNone(deadline.tzinfo)
        self.assertEqual(
            body,
            {
                "inputs": {
                    "slide": {"kind": "shared_path", "path": "slides/input.svs"},
                    "region_of_interest": {
                        "kind": "shared_path",
                        "path": "roi.geojson",
                    },
                },
                "input_access": {
                    "kind": "shared_storage",
                    "state": {"root": "/shared"},
                },
                "output_path": "outputs/heatmap.npz",
                "parameters": {"stride_fraction": 1.0},
            },
        )
        self.assertEqual(
            result.outputs["heatmap"],
            SharedArtifact("/shared/outputs/heatmap.npz", SCORE_GRID),
        )
        self.assertEqual(
            result.models,
            {
                "prostate-classifier-1": ModelRun(
                    digest="d1e2f3",
                    weights_revision="file:///weights/prostate.onnx@sha256:abc",
                    execution_providers=[
                        "CUDAExecutionProvider",
                        "CPUExecutionProvider",
                    ],
                )
            },
        )

    def test_optional_fields_are_left_out_of_the_body(self) -> None:
        bodies: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=RESULT)

        request = PipelineRequest(inputs={"slide": "slide.svs"}, root="/shared")
        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            client.pipelines.run("prostate-heatmap", request)

        self.assertNotIn("parameters", bodies[0])
        self.assertNotIn("output_path", bodies[0])


class PipelineErrorTests(unittest.TestCase):
    def test_an_error_body_picks_the_exception_and_names_the_request(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/run"):
                response = api_error("model_contract_mismatch", 422)
                response.headers["X-Request-ID"] = "7f3c"
                return response
            if request.url.path == "/v1/pipelines":
                return httpx.Response(502, text="Bad Gateway")
            return api_error("schedule_conflict", 409)

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            with self.assertRaises(rationai.RationAIAPIError) as failed_run:
                client.pipelines.run("prostate-heatmap", heatmap_request())
            with self.assertRaises(rationai.ScheduleConflictError):
                client.pipelines.schedule("prostate-heatmap", heatmap_request())
            with self.assertRaises(httpx.HTTPStatusError):
                client.pipelines.list()

        self.assertIs(type(failed_run.exception), rationai.RationAIAPIError)
        self.assertEqual(failed_run.exception.code, "model_contract_mismatch")
        self.assertEqual(failed_run.exception.status_code, 422)
        self.assertEqual(failed_run.exception.request_id, "7f3c")


class PipelineScheduleTests(unittest.TestCase):
    def test_schedule_names_the_pipeline_and_reports_its_identity(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                202, json={"execution": execution_body(), "created": True}
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            scheduled = client.pipelines.schedule(
                "prostate-heatmap",
                heatmap_request(),
                run_timeout_seconds=600,
                idempotency_key=UUID(KEY),
            )

        (sent,) = captured
        self.assertEqual(
            (sent.method, sent.url.path),
            ("POST", "/v1/pipelines/prostate-heatmap/schedule"),
        )
        self.assertEqual(sent.headers["idempotency-key"], KEY)
        body = json.loads(sent.content)
        self.assertEqual(body["requested_timeout_seconds"], 600)
        self.assertEqual(body["parameters"], {"stride_fraction": 1.0})
        self.assertNotIn("deadline_at", body)
        self.assertTrue(scheduled.created)
        self.assertEqual(scheduled.idempotency_key, KEY)
        execution = scheduled.execution
        self.assertEqual(execution.pipeline_id, "prostate-heatmap")
        self.assertEqual(execution.models, ["prostate-classifier-1"])
        self.assertEqual(execution.pipeline_digest, "a1b2c3")
        self.assertEqual(execution.status, ExecutionStatus.QUEUED)

    def test_generated_idempotency_key_is_reused_for_schedule_retry(self) -> None:
        payloads: list[dict[str, object]] = []
        keys: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payloads.append(json.loads(request.content))
            keys.append(request.headers["idempotency-key"])
            if len(payloads) == 1:
                return api_error("scheduling_unavailable", 503)
            return httpx.Response(
                202, json={"execution": execution_body(), "created": True}
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            scheduled = client.pipelines.schedule("prostate-heatmap", heatmap_request())

        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0], payloads[1])
        self.assertNotIn("idempotency_key", payloads[0])
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(scheduled.idempotency_key, keys[0])

    def test_schedule_raises_the_last_transport_error(self) -> None:
        attempts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(request.headers["idempotency-key"])
            raise httpx.ConnectError("connection refused", request=request)

        with (
            rationai.Client(
                base_url="http://model-service", transport=httpx.MockTransport(handler)
            ) as client,
            self.assertRaises(httpx.ConnectError),
        ):
            client.pipelines.schedule("prostate-heatmap", heatmap_request())

        self.assertEqual(len(attempts), 3)
        self.assertEqual(len(set(attempts)), 1)


class ExecutionWaitTests(unittest.TestCase):
    def test_wait_skips_a_poll_that_meets_a_transient_failure(self) -> None:
        answers = iter(
            [
                api_error("scheduling_unavailable", 503),
                httpx.ConnectError("connection refused"),
                httpx.Response(
                    200, json=execution_body(status="succeeded", result=RESULT)
                ),
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            execution = client.executions.wait("execution-1", poll_interval=0)

        self.assertEqual(execution.status, ExecutionStatus.SUCCEEDED)


if __name__ == "__main__":
    unittest.main()
