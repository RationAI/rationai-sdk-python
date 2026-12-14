# Pipeline, execution and model types

`PipelineRequest` names each input's path on shared storage, the `root` those
paths are relative to, an optional `output_path` and optional `parameters`.
`PipelineInfo.parameters` lists what a run may set, each with its JSON Schema
and default; the rest keep their defaults. model-service refuses a value the
pipeline rejects (`InvalidRequestError`, whose message names the parameter),
and `Execution.parameters` reports every value a scheduled run uses. Without
`output_path` the output is written to
`<output name>-<execution id>.<extension>` at the root (a random id for a
synchronous run); read the path from the result.

An `Execution` names the pipeline it runs (`pipeline_id`), the models it
calls (`models`) and the digest of the pipeline as model-service resolved it
when it accepted the execution (`pipeline_digest`).

API errors carry `request_id`, the id model-service's log lines name the
request by.

::: rationai.types.pipelines

::: rationai.types.executions

::: rationai.types.models
