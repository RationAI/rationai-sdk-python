# How it works

This SDK is a thin client around RationAI services. It does not run ML models locally; it **sends requests** to remote services and returns their responses.

At a high level:

- You pick a pipeline and point it at slides on shared storage, or pass file paths for QC.
- The SDK builds an HTTP request using `httpx`.
- It parses the JSON response into typed dataclasses (`PipelineResult`, `Execution`, `ModelInfo`).
- `rationai.formats` reads the files a pipeline wrote.

## Clients and base URLs

- `rationai.Client` wraps `httpx.Client` (synchronous, blocking I/O)
- `rationai.AsyncClient` wraps `httpx.AsyncClient` (asynchronous, `await`-based)

Each client holds three service base URLs:

- `base_url`: the model catalog, pipelines and executions through one
  model-service origin
- `serve_base_url`: the same release's Ray Serve origin, where each model
  answers raw inference on `/<model-id>/`
- `qc_base_url`: quality-control endpoints

The `client.models`, `client.pipelines`, `client.executions`, and `client.qc`
properties return resource objects that build requests relative to those base
URLs.

Internally, requests are constructed by joining relative paths onto the configured base URLs (using `httpx.URL(...).join(...)`).

## Models and raw tiles

`client.models.list()` and `client.models.get(model_id)` read model-service's
models: each model's declaration (with the type, shape and mpp it takes under
`input`), its digest and the pipelines that call it.

`client.models.infer(model_id, array)` runs one input through a model. It
skips model-service and posts to the model's Ray Serve route,
`POST {serve_base_url}/<model-id>/`. The body is one LZ4 frame of the array's
bytes, C order, with its shape in the `x-input-shape` header, e.g.
`3,512,512`. The reply is one LZ4 frame of the float32 output with its shape
in `x-output-shape`, e.g. `1,1,1`, which `infer` returns as a numpy array;
an embedding is always `(summaries, dim)`.

The SDK sends the array as it is: it must have the shape and dtype the model
declares under `input`. An image is channels first, a `(3, height, width)`
tile, and uint8 unless `input.dtype` says otherwise. `infer` does not turn an
`(height, width, 3)` tile around for you, since a guess about the layout could
send the wrong bytes for an input that happens to end in 3; use
`np.moveaxis(tile, -1, 0)`. The server checks only the shape header and the
byte count, not the dtype: an array of another dtype with the same byte count
is read as the declared dtype, so pass that one.

A missing or malformed `x-input-shape` is a 400 and a shape or body the
model does not take a 422; both raise `InvalidRequestError`. A 404 (no such
model on Ray Serve), 500 or 503 (a replica that is down, or an output that
breaks the model's declaration) raises `httpx.HTTPStatusError`. `infer`
waits without an HTTP timeout by default, like `pipelines.run`: the first
request to a model scaled to zero waits for a worker, which can take minutes.

## Pipelines and their outputs

`client.pipelines.list()` lists the deployed pipelines with their inputs,
output, parameters and models. `client.pipelines.run(...)` waits for the
outputs and `client.pipelines.schedule(...)` admits a durable execution. A
file output is a `SharedArtifact` whose media type names its data format and
version; `rationai.formats.read(path, media_type)` opens it and refuses a
version it doesn't know.

## Quality control (QC)

### `check_slide`

`client.qc.check_slide(wsi_path, output_path, config=...)` sends a JSON payload to the QC service containing:

- `wsi_path`: path to the WSI
- `output_path`: where masks should be written
- configuration flags from `SlideCheckConfig`

The SDK retries up to 3 times **only for HTTP 500** responses (using `tenacity`).

"Paths are evaluated by the server"
`wsi_path` and `output_path` must make sense in the environment where the QC service runs (not necessarily your local machine).

### `generate_report`

`client.qc.generate_report(...)` sends a JSON payload to the `/report` endpoint and does not return a value.

### `check_slides` (async only)

`await client.qc.check_slides(...)` runs multiple `check_slide` requests concurrently and yields `SlideCheckResult` objects as each finishes.

- Concurrency is capped by `max_concurrent` (default: 4).
- Exceptions are captured per-slide and returned as `SlideCheckResult(..., success=False, error=str(e))`.

## Timeouts

- The client defaults to a global `timeout=100` seconds.
- `client.models.infer` and `client.pipelines.run` have no HTTP timeout by
  default: `infer` on a model scaled to zero waits for a GPU worker, and a run
  takes as long as its slide. A run whose model has no replica ready fails fast
  with a retryable `PipelineRunnerBackpressureError`; schedule it instead to
  have it wait.
- QC slide checks use a much larger default (`timeout=3600` seconds) because slide processing can take time.

You can override:

- global per-client timeout in the client constructor
- per-request timeout in method calls

## Errors and status codes

- QC endpoints raise `httpx.HTTPStatusError` for
  non-2xx responses.
- Model catalog, pipeline and execution endpoints raise a `RationAIAPIError`
  subclass for a structured API error (`UnknownPipelineError` for a pipeline
  that isn't deployed). A failed synchronous run raises `RationAIAPIError`
  with the run's own code, such as `model_contract_mismatch`. An unrecognized
  error body falls back to `httpx.HTTPStatusError`.
- `client.models.infer` reads the same error body, so a refused input
  raises `InvalidRequestError`; Ray Serve's own 404, 500 and 503 raise
  `httpx.HTTPStatusError`. Transport failures raise `httpx.TransportError`.
- A scheduled run's failure appears in `Execution.error` when polling; it
  does not make `client.executions.get(...)` raise.
- QC `check_slide` / async `check_slide` are retried only for HTTP 500 (up to 3 attempts with exponential backoff).
