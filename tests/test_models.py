from __future__ import annotations

import unittest

import httpx
import lz4.frame
import numpy as np

import rationai


# GET /v1/models/prostate-classifier-1 as model-service answers it.
PROSTATE_CLASSIFIER = {
    "id": "prostate-classifier-1",
    "declaration": {
        "loader": {
            "use": "mlflow",
            "uri": "mlflow-artifacts:/65/aebc892f526047249b972f200bef4381/artifacts/checkpoints/epoch=0-step=6972/prostate_model_norm.onnx",
            "sha256": "a4db8c01735c6b4b992e1735e4bf9c1749e6e1b9dffa20b8e020cd3f0cabc3b1",
        },
        "runtime": {
            "use": "onnx",
            "tensorrt": True,
            "workspace_gib": 8,
            "optimization_level": 3,
            "threads": 4,
        },
        "post": [{"use": "class_scores"}],
        "input": {"type": "image", "shape": [3, 512, 512], "mpp": 0.468},
        "output": {"type": "scores", "shape": [1, 1, 1], "range": [0, 1]},
        "batching": {"max_size": 256, "wait_s": 0.05},
        "resources": {"gpus": 1, "cpus": 4, "memory_gib": 12},
    },
    "digest": "10a8ee8a2b15a8e79d1e304eddf97b0ec8243c1dbd27bf94054ba3e4f256e557",
    "pipelines": ["prostate-heatmap"],
}


class ModelCatalogTests(unittest.TestCase):
    def test_models_list_their_declaration_digest_and_pipelines(self) -> None:
        paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.path)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json=[PROSTATE_CLASSIFIER])
            if request.url.path == "/v1/models/prostate-classifier-1":
                return httpx.Response(200, json=PROSTATE_CLASSIFIER)
            return httpx.Response(
                404,
                json={
                    "detail": {
                        "code": "unknown_model",
                        "message": "unknown model",
                        "retryable": False,
                    }
                },
            )

        with rationai.Client(
            base_url="http://model-service", transport=httpx.MockTransport(handler)
        ) as client:
            (listed,) = client.models.list()
            single = client.models.get("prostate-classifier-1")
            with self.assertRaises(rationai.UnknownModelError):
                client.models.get("missing")

        self.assertEqual(single, listed)
        self.assertEqual(listed.id, "prostate-classifier-1")
        self.assertEqual(
            listed.declaration["input"],
            {"type": "image", "shape": [3, 512, 512], "mpp": 0.468},
        )
        self.assertEqual(listed.digest, PROSTATE_CLASSIFIER["digest"])
        self.assertEqual(listed.pipelines, ["prostate-heatmap"])


# What a classifier's raw route declares and answers: a CHW uint8 tile in,
# one (1, 1, 1) float32 score out.
TILE_SHAPE = (3, 4, 4)
SCORE = np.array([[[0.25]]], dtype=np.float32)


def refused(status_code: int, message: str) -> httpx.Response:
    detail = {"code": "invalid_request", "message": message, "retryable": False}
    return httpx.Response(status_code, json={"detail": detail})


def ray_serve(sent: list[httpx.Request]) -> httpx.MockTransport:
    """A Ray Serve origin serving prostate-classifier-1 on its raw route."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.url.path != "/prostate-classifier-1/":
            return httpx.Response(404, text="Path not found")
        try:
            shape = tuple(
                int(size) for size in request.headers["x-input-shape"].split(",")
            )
        except (KeyError, ValueError):
            return refused(400, "x-input-shape must be comma-separated integers")
        if shape != TILE_SHAPE:
            return refused(422, "x-input-shape must equal the declared input shape")
        if len(lz4.frame.decompress(request.content)) != np.prod(TILE_SHAPE):
            return refused(422, "the body must be one LZ4 frame of the declared input")
        return httpx.Response(
            200,
            content=lz4.frame.compress(SCORE.tobytes()),
            headers={
                "content-type": "application/octet-stream",
                "x-output-shape": "1,1,1",
            },
        )

    return httpx.MockTransport(handler)


def tile() -> np.ndarray:
    return np.arange(np.prod(TILE_SHAPE), dtype=np.uint8).reshape(TILE_SHAPE)


class RawInferenceTests(unittest.TestCase):
    def test_infer_sends_the_array_as_it_is_and_reads_the_float32_reply(
        self,
    ) -> None:
        sent: list[httpx.Request] = []
        with rationai.Client(
            serve_base_url="http://ray-serve:8000", transport=ray_serve(sent)
        ) as client:
            score = client.models.infer("prostate-classifier-1", tile())

        (request,) = sent
        self.assertEqual(
            str(request.url), "http://ray-serve:8000/prostate-classifier-1/"
        )
        self.assertEqual(request.headers["x-input-shape"], "3,4,4")
        self.assertEqual(lz4.frame.decompress(request.content), tile().tobytes())
        self.assertEqual(
            request.extensions["timeout"],
            {"connect": None, "read": None, "write": None, "pool": None},
        )
        self.assertEqual(score.dtype, np.float32)
        np.testing.assert_array_equal(score, SCORE)

    def test_a_refused_input_raises_the_sdk_error(self) -> None:
        with rationai.Client(
            serve_base_url="http://ray-serve:8000", transport=ray_serve([])
        ) as client:
            with self.assertRaises(rationai.InvalidRequestError) as wrong_shape:
                client.models.infer("prostate-classifier-1", np.moveaxis(tile(), 0, -1))
            with self.assertRaises(rationai.InvalidRequestError) as wrong_size:
                client.models.infer("prostate-classifier-1", tile().astype(np.int16))
            with self.assertRaises(rationai.InvalidRequestError) as malformed:
                client.models.infer("prostate-classifier-1", np.zeros((), np.uint8))
            with self.assertRaises(httpx.HTTPStatusError) as unknown:
                client.models.infer("missing", tile())

        self.assertEqual(wrong_shape.exception.status_code, 422)
        self.assertIn("declared input shape", str(wrong_shape.exception))
        self.assertEqual(wrong_size.exception.status_code, 422)
        self.assertIn("LZ4 frame", str(wrong_size.exception))
        self.assertEqual(malformed.exception.status_code, 400)
        self.assertEqual(unknown.exception.response.status_code, 404)


class AsyncRawInferenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_infer_matches_the_sync_one(self) -> None:
        sent: list[httpx.Request] = []
        async with rationai.AsyncClient(
            serve_base_url="http://ray-serve:8000", transport=ray_serve(sent)
        ) as client:
            score = await client.models.infer("prostate-classifier-1", tile())
            with self.assertRaises(rationai.InvalidRequestError):
                await client.models.infer("prostate-classifier-1", tile()[:1])

        self.assertEqual(sent[0].headers["x-input-shape"], "3,4,4")
        self.assertEqual(lz4.frame.decompress(sent[0].content), tile().tobytes())
        np.testing.assert_array_equal(score, SCORE)


if __name__ == "__main__":
    unittest.main()
