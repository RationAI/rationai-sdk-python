"""The model catalog and raw inference.

The catalog is model-service's `GET /v1/models` and `GET /v1/models/{model_id}`.
Raw inference sends one input straight to the model's Ray Serve route,
`POST {serve_base_url}/{model_id}/`, without model-service.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import quote

import lz4.frame
import numpy as np
from httpx import URL, USE_CLIENT_DEFAULT
from httpx._client import UseClientDefault
from httpx._types import TimeoutTypes

from rationai._resource import APIResource, AsyncAPIResource, _wrap
from rationai.errors import raise_for_api_error
from rationai.types.models import ModelInfo


if TYPE_CHECKING:
    import httpx
    from numpy.typing import NDArray

INPUT_SHAPE = "x-input-shape"
OUTPUT_SHAPE = "x-output-shape"


class Models(APIResource):
    """Read the catalog of deployed models and run one input through a model."""

    def __init__(
        self,
        client: httpx.Client,
        base_url: URL | str = "",
        serve_base_url: URL | str = "",
    ) -> None:
        super().__init__(client, base_url)
        self._post_serve = _wrap(client.post, serve_base_url)

    def list(
        self, *, timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT
    ) -> list[ModelInfo]:
        """List the models with their declarations and pipelines.

        Args:
            timeout: HTTP timeout for the request.

        Returns:
            Every deployed model.
        """
        response = self._get("v1/models", timeout=timeout)
        raise_for_api_error(response)
        return [ModelInfo.from_dict(item) for item in response.json()]

    def get(
        self,
        model_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> ModelInfo:
        """Describe one deployed model.

        Args:
            model_id: Model ID, e.g. "virchow2".
            timeout: HTTP timeout for the request.

        Returns:
            Its declaration, digest and the pipelines that call it.

        Raises:
            UnknownModelError: If the model is not deployed.
        """
        response = self._get(_model_path(model_id), timeout=timeout)
        raise_for_api_error(response)
        return ModelInfo.from_dict(response.json())

    def infer(
        self,
        model_id: str,
        array: NDArray[np.generic],
        *,
        timeout: TimeoutTypes | UseClientDefault = None,
    ) -> NDArray[np.float32]:
        """Run one input through a model on its Ray Serve route.

        The array is sent as it is, in the shape and dtype the model
        declares under `input` (see `get`). An image is channels first and
        uint8 unless `input.dtype` says otherwise: a `(3, height, width)`
        tile, so turn an `(height, width, 3)` one around with
        `np.moveaxis(tile, -1, 0)`. The server checks only the shape header
        and the byte count, not the dtype: an array of another dtype with
        the same byte count is read as the declared dtype, so pass that one.

        Args:
            model_id: Model ID, e.g. "virchow2".
            array: The input in the model's declared shape and dtype.
            timeout: HTTP timeout; defaults to no timeout for this request,
                since the first request to a model scaled to zero waits for
                a worker, which can take minutes.

        Returns:
            The model's float32 output in the shape it replied with, e.g.
            `(1, 1, 1)` for a score or `(summaries, dim)` for an embedding.

        Raises:
            InvalidRequestError: If the model does not take the array's shape
                or byte count.
            httpx.HTTPStatusError: For any other error: a 404 for a model
                Ray Serve doesn't serve, a 500 or 503 for a replica that is
                down or an output that breaks the model's declaration.
        """
        content, headers = _raw_request(array)
        response = self._post_serve(
            _serve_path(model_id), content=content, headers=headers, timeout=timeout
        )
        return _raw_output(response)


class AsyncModels(AsyncAPIResource):
    """The catalog and raw inference without blocking the event loop."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: URL | str = "",
        serve_base_url: URL | str = "",
    ) -> None:
        super().__init__(client, base_url)
        self._post_serve = _wrap(client.post, serve_base_url)

    async def list(
        self, *, timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT
    ) -> list[ModelInfo]:
        """List the models with their declarations and pipelines.

        Args:
            timeout: HTTP timeout for the request.

        Returns:
            Every deployed model.
        """
        response = await self._get("v1/models", timeout=timeout)
        raise_for_api_error(response)
        return [ModelInfo.from_dict(item) for item in response.json()]

    async def get(
        self,
        model_id: str,
        *,
        timeout: TimeoutTypes | UseClientDefault = USE_CLIENT_DEFAULT,
    ) -> ModelInfo:
        """Describe one deployed model.

        Args:
            model_id: Model ID, e.g. "virchow2".
            timeout: HTTP timeout for the request.

        Returns:
            Its declaration, digest and the pipelines that call it.

        Raises:
            UnknownModelError: If the model is not deployed.
        """
        response = await self._get(_model_path(model_id), timeout=timeout)
        raise_for_api_error(response)
        return ModelInfo.from_dict(response.json())

    async def infer(
        self,
        model_id: str,
        array: NDArray[np.generic],
        *,
        timeout: TimeoutTypes | UseClientDefault = None,
    ) -> NDArray[np.float32]:
        """Run one input through a model on its Ray Serve route.

        The array is sent as it is, in the shape and dtype the model
        declares under `input` (see `get`). An image is channels first and
        uint8 unless `input.dtype` says otherwise: a `(3, height, width)`
        tile, so turn an `(height, width, 3)` one around with
        `np.moveaxis(tile, -1, 0)`. The server checks only the shape header
        and the byte count, not the dtype: an array of another dtype with
        the same byte count is read as the declared dtype, so pass that one.

        Args:
            model_id: Model ID, e.g. "virchow2".
            array: The input in the model's declared shape and dtype.
            timeout: HTTP timeout; defaults to no timeout for this request,
                since the first request to a model scaled to zero waits for
                a worker, which can take minutes.

        Returns:
            The model's float32 output in the shape it replied with, e.g.
            `(1, 1, 1)` for a score or `(summaries, dim)` for an embedding.

        Raises:
            InvalidRequestError: If the model does not take the array's shape
                or byte count.
            httpx.HTTPStatusError: For any other error: a 404 for a model
                Ray Serve doesn't serve, a 500 or 503 for a replica that is
                down or an output that breaks the model's declaration.
        """
        content, headers = _raw_request(array)
        response = await self._post_serve(
            _serve_path(model_id), content=content, headers=headers, timeout=timeout
        )
        return _raw_output(response)


def _model_path(model_id: str) -> str:
    return f"v1/models/{quote(model_id, safe='')}"


def _serve_path(model_id: str) -> str:
    return f"{quote(model_id, safe='')}/"


def _raw_request(array: NDArray[np.generic]) -> tuple[bytes, dict[str, str]]:
    content = lz4.frame.compress(array.tobytes(order="C"))
    return content, {INPUT_SHAPE: ",".join(map(str, array.shape))}


def _raw_output(response: httpx.Response) -> NDArray[np.float32]:
    raise_for_api_error(response)
    shape = tuple(int(size) for size in response.headers[OUTPUT_SHAPE].split(","))
    data = lz4.frame.decompress(response.content, return_bytearray=True)
    return np.frombuffer(data, dtype=np.float32).reshape(shape)
