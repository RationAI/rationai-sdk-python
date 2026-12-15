from __future__ import annotations

import os
import unittest
from uuid import uuid4

import rationai
from rationai.types import ExecutionStatus, PipelineRequest


class PipelineIntegrationTests(unittest.TestCase):
    def test_run_and_schedule_return_equivalent_results(self) -> None:
        required = {
            name: os.environ.get(name)
            for name in (
                "RATIONAI_MODEL_SERVICE_URL",
                "RATIONAI_PIPELINE_SHARED_ROOT",
                "RATIONAI_PIPELINE_SLIDE_PATH",
            )
        }
        missing = tuple(name for name, value in required.items() if not value)
        if missing:
            self.skipTest("pipeline integration environment is not configured")
        service_url = required["RATIONAI_MODEL_SERVICE_URL"]
        shared_root = required["RATIONAI_PIPELINE_SHARED_ROOT"]
        slide_path = required["RATIONAI_PIPELINE_SLIDE_PATH"]
        # Optional: prostate-heatmap runs without a region of interest.
        roi_path = os.environ.get("RATIONAI_PIPELINE_ROI_PATH")
        assert service_url is not None
        assert shared_root is not None
        assert slide_path is not None
        timeout_seconds = int(
            os.environ.get("RATIONAI_PIPELINE_TIMEOUT_SECONDS", "3600")
        )
        pipeline_id = os.environ.get("RATIONAI_TEST_PIPELINE", "prostate-heatmap")
        inputs = {"slide": slide_path}
        if roi_path:
            inputs["region_of_interest"] = roi_path
        request = PipelineRequest(
            inputs=inputs,
            root=shared_root,
            output_path=f"outputs/sdk-integration-{uuid4()}.npz",
        )

        with rationai.Client(base_url=service_url) as client:
            synchronous = client.pipelines.run(
                pipeline_id,
                request,
                run_timeout_seconds=timeout_seconds,
            )
            scheduled = client.pipelines.schedule(
                pipeline_id,
                request,
                run_timeout_seconds=timeout_seconds,
                idempotency_key=uuid4(),
            )
            execution = client.executions.wait(
                scheduled.execution.id, wait_timeout=timeout_seconds
            )

        self.assertEqual(execution.status, ExecutionStatus.SUCCEEDED)
        self.assertEqual(execution.pipeline_id, pipeline_id)
        self.assertEqual(execution.result, synchronous)


if __name__ == "__main__":
    unittest.main()
