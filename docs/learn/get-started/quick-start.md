# Quick start

## Sync vs Async clients

This SDK provides two clients:

- `rationai.Client` (sync): Uses blocking HTTP requests. Best for scripts, notebooks, CLIs, or when your code is already synchronous.
- `rationai.AsyncClient` (async): Uses non-blocking HTTP requests (`await`). Best when you already have an `asyncio` event loop (FastAPI, async workers) or you want to run many requests concurrently.

Both clients expose the same high-level resources:

- `client.models` for the model catalog and running one tile through a model
- `client.qc` for quality control endpoints
- `client.pipelines` for listing pipelines and running them, immediately or scheduled
- `client.executions` for polling, waiting on and cancelling scheduled work

### What’s the actual difference?

- **Sync** calls (e.g. `client.models.list()`) block the current thread until the request completes.
- **Async** calls (e.g. `await client.models.list()`) yield control back to the event loop while the network request is in flight, so other tasks can run.

### Lifecycle (important)

- Prefer using context managers so connections are closed:
  - sync: `with rationai.Client(...) as client: ...`
  - async: `async with rationai.AsyncClient(...) as client: ...`
- If you don’t use `with`, call `client.close()` (sync) / `await client.aclose()` (async).

For details on what is sent over the wire, see: [How it works](../how-it-works.md).

For the full API reference, see the [reference documentation](../../reference/client.md).

## Synchronous client

```python
import rationai

with rationai.Client() as client:
    for pipeline in client.pipelines.list():
        print(pipeline.id, pipeline.models, list(pipeline.outputs))
```

## Asynchronous client

```python
import asyncio
import rationai

async def main():
    async with rationai.AsyncClient() as client:
        model = await client.models.get("virchow2")
        print(model.declaration["input"], model.pipelines)

asyncio.run(main())
```

## Concurrency with the async client

Concurrent requests to one model are batched on the server, so many tiles
sent in parallel run much faster than the same tiles sent one by one. Cap the
number of requests in flight with a semaphore:

```python
import asyncio
import numpy as np
import rationai

async def infer_many(
    model_id: str, tiles: list[np.ndarray], *, max_concurrent: int = 16
) -> list[np.ndarray]:
    sem = asyncio.Semaphore(max_concurrent)
    async with rationai.AsyncClient() as client:
        async def one(tile: np.ndarray) -> np.ndarray:
            async with sem:
                return await client.models.infer(model_id, tile)
        return await asyncio.gather(*(one(t) for t in tiles))
```

For whole slides, run pipelines instead; several can be scheduled at once
with `client.pipelines.schedule` and awaited with `asyncio.gather`.

To run a model over a slide, run a pipeline that calls it; see
[Pipelines](../../reference/resources/pipelines.md). For one tile, use
`client.models.infer(model_id, array)`; see
[Models](../../reference/resources/models.md).

## Common pitfalls

- **Forgetting to close clients**: prefer `with ...` / `async with ...`.

- **Too much async concurrency**: cap with a semaphore (start small like 4–16) to avoid server overload/timeouts.

- **Timeouts**: QC can take longer. Increase per-request timeout if needed.

- **QC and pipeline paths are server-side**: `wsi_path` / `output_path` and pipeline input paths must exist where the service runs.

## Configuration

You can override service URLs and timeouts:

```python
from rationai import Client

client = Client(
    base_url="http://localhost:8080",
    serve_base_url="http://localhost:8000",
    qc_base_url="http://localhost:8001",
    timeout=300,
)
```

See [Pipelines](../../reference/resources/pipelines.md) for a request example.

## Coming from the earlier SDK

| Earlier | Now |
|---|---|
| `Client(models_base_url=...)` | `Client(base_url=..., serve_base_url=...)`: model-service, and the Ray Serve origin for `infer` |
| `client.models.classify_image`, `segment_image`, `embed_image` | `client.models.infer(model_id, array)`: a channels-first `(3, h, w)` uint8 tile in, a float32 array out |
| `client.slide.heatmap(model, slide_path, ...)` | `client.pipelines.run("prostate-heatmap", PipelineRequest(...))`, or `prostate-heatmap-mask` with a `tissue_mask` input; paths are relative to `root`, `stride_fraction` is a parameter, and the output is a `score_grid` read with `rationai.formats` |
