"""Pipelines: what the catalog lists, what a run sends and what it returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


type JsonValue = (
    bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None
)


@dataclass(frozen=True, slots=True)
class PipelineRequest:
    """The inputs of one pipeline run, on shared storage, and its settings.

    Paths are relative to `root`, a directory model-service shares and
    resolves on its side. The pipeline names the models it calls, so a request
    names none. `parameters` sets some of the pipeline's parameters for this
    run (see `PipelineInfo.parameters`); the rest keep their defaults.

    Attributes:
        inputs: Each input's path by the pipeline's name for it, e.g.
            `{"slide": "slides/a.svs"}`.
        root: The shared-storage directory the paths are relative to.
        output_path: Where the output file goes, with the output format's
            suffix. None writes `<output name>-<execution id>.<extension>`
            at the root (a random id for a synchronous run); the result
            gives the path.
        parameters: Parameter values that differ from the defaults, by name.
    """

    inputs: dict[str, str]
    root: str
    output_path: str | None = None
    parameters: dict[str, JsonValue] | None = None

    def to_dict(self) -> dict[str, object]:
        """The request body; the pipeline is in the URL.

        Returns:
            The JSON body.
        """
        body: dict[str, object] = {
            "inputs": {
                name: {"kind": "shared_path", "path": path}
                for name, path in self.inputs.items()
            },
            "input_access": {"kind": "shared_storage", "state": {"root": self.root}},
        }
        if self.output_path is not None:
            body["output_path"] = self.output_path
        if self.parameters is not None:
            body["parameters"] = self.parameters
        return body


@dataclass(frozen=True, slots=True)
class SharedArtifact:
    """An output file on shared storage; `rationai.formats.read` opens it.

    Attributes:
        path: The file's path on the server.
        media_type: Its versioned media type, naming its data format.
    """

    path: str
    media_type: str | None = None


@dataclass(frozen=True, slots=True)
class ModelRun:
    """What a model ran during a run.

    Attributes:
        digest: The model's declaration digest.
        weights_revision: The weights it loaded, e.g. `<repo>@<commit>`.
        execution_providers: What its runtime actually ran on: ONNX Runtime's
            providers in priority order, or the torch device.
    """

    digest: str
    weights_revision: str
    execution_providers: list[str]


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """What a run produced.

    Attributes:
        outputs: Each output by the name the pipeline gives it.
        models: What each model the pipeline called ran, by
            model ID; empty for a pipeline that calls none.
    """

    outputs: dict[str, SharedArtifact]
    models: dict[str, ModelRun]

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> PipelineResult:
        """Parse a run result from the API."""
        return cls(
            outputs={
                name: SharedArtifact(output["path"], output.get("media_type"))
                for name, output in values["outputs"].items()
            },
            models={
                model_id: ModelRun(
                    ran["digest"], ran["weights_revision"], ran["execution_providers"]
                )
                for model_id, ran in values["models"].items()
            },
        )


@dataclass(frozen=True, slots=True)
class PipelineOutput:
    """A pipeline output, as the catalog lists it.

    Attributes:
        format: The data format's name, e.g. "score_grid".
        media_type: The format's versioned media type.
    """

    format: str
    media_type: str


@dataclass(frozen=True, slots=True)
class PipelineParameter:
    """A pipeline parameter, as the catalog lists it.

    Attributes:
        schema: The JSON Schema of its values: type, limits and description.
        default: The value a run uses unless it sets one.
    """

    schema: dict[str, JsonValue]
    default: JsonValue


@dataclass(frozen=True, slots=True)
class PipelineInfo:
    """A deployed pipeline: its inputs, output, parameters and models.

    Attributes:
        id: The pipeline ID, e.g. "prostate-heatmap".
        summary: What it does.
        inputs: Whether a run must give each input, by name.
        outputs: What a run writes: the pipeline's one output, by its name,
            with its data format.
        parameters: What a run may set, by name, each with its schema and
            default.
        models: The models it calls, in step order.
    """

    id: str
    summary: str
    inputs: dict[str, bool]
    outputs: dict[str, PipelineOutput]
    parameters: dict[str, PipelineParameter]
    models: list[str]

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> PipelineInfo:
        """Parse a pipeline from `GET /v1/pipelines`."""
        return cls(
            id=values["id"],
            summary=values["summary"],
            inputs={name: item["required"] for name, item in values["inputs"].items()},
            outputs={
                name: PipelineOutput(item["format"], item["media_type"])
                for name, item in values["outputs"].items()
            },
            parameters={
                name: PipelineParameter(item["schema"], item["default"])
                for name, item in values["parameters"].items()
            },
            models=values["models"],
        )
