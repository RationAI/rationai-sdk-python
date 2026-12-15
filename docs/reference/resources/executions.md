# Executions

A scheduled run is an execution with one of the statuses `queued`, `running`,
`succeeded`, `failed` and `cancelled`. `get` reads it, `cancel` asks to stop
it, and `wait` polls `get` until it finishes. A succeeded execution carries
its outputs in `Execution.result` (open a file output with
`rationai.formats.read`); a failed one carries a safe `Execution.error`.
`pipeline_id`, `models` and `pipeline_digest` say what ran.
`provider_pending` stays true while a failure or cancellation is still being
reported to the integration that submitted the execution.

## `rationai.resources.executions.Executions`

::: rationai.resources.executions.Executions

## `rationai.resources.executions.AsyncExecutions`

::: rationai.resources.executions.AsyncExecutions
