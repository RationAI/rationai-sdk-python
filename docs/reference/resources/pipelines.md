# Pipelines

A pipeline is a deployed whole-slide job, such as `prostate-heatmap` or
`virchow2-embeddings`. It names the models it calls, so a request only
gives inputs, parameters and an output path.

`client.pipelines.list()` lists the deployed pipelines: each one's inputs, its
output with its data format, its parameters with their JSON Schemas and
defaults, and its models.

`client.pipelines.run` waits for the outputs on the request it opens.
`client.pipelines.schedule` returns a durable execution that can be recovered
through `client.executions`.

Both use the client's `base_url`. Scheduling sends an `Idempotency-Key`
header, which must be a UUID, generates a random one when none is given, and retries with the same key
when scheduling is briefly unavailable or the server can't be reached. Pass
your own key when a submission must be recovered after the client restarts.

A synchronous run has no HTTP timeout by default; `run_timeout_seconds` sets
its deadline on the server. Pass `timeout` when the client should stop
waiting sooner.

Input paths are relative to `root`, a directory model-service shares and
resolves on its side, not on your machine. The region of interest is a
GeoJSON feature collection.

```python
from uuid import uuid4

from rationai import Client, formats
from rationai.types import PipelineRequest

request = PipelineRequest(
    inputs={"slide": "slides/input.svs", "region_of_interest": "rois/input.geojson"},
    root="/shared",
    output_path="outputs/heatmap.npz",
    parameters={"stride_fraction": 1.0},
)

with Client(base_url="http://localhost:8080") as client:
    # Wait on the open request:
    heatmap = client.pipelines.run("prostate-heatmap", request).outputs["heatmap"]
    # Or schedule it and poll:
    key = uuid4()  # keep it to recover this submission
    scheduled = client.pipelines.schedule(
        "prostate-heatmap", request, idempotency_key=key
    )
    execution = client.executions.wait(scheduled.execution.id)

grid = formats.read(heatmap.path, heatmap.media_type)
```

`wait` returns once the execution has finished, whether it succeeded, failed or
was cancelled; check `execution.status`, then read `execution.result.outputs`
or `execution.error`.

Use a new idempotency key for each new request, and the same key only to
recover that one.

## `rationai.resources.pipelines.Pipelines`

::: rationai.resources.pipelines.Pipelines

## `rationai.resources.pipelines.AsyncPipelines`

::: rationai.resources.pipelines.AsyncPipelines
