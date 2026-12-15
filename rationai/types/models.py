"""The model catalog, as `GET /v1/models` lists it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from rationai.types.pipelines import JsonValue


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """A model: what it computes and the pipelines that call it.

    Attributes:
        id: The model's ID, e.g. "virchow2".
        declaration: Its model file as deployed: loader, runtime,
            `input` (type, shape and mpp), `output`, batching and resources.
        digest: What decides its outputs; an execution's pipeline was
            resolved against it.
        pipelines: IDs of the deployed pipelines that call it.
    """

    id: str
    declaration: dict[str, JsonValue]
    digest: str
    pipelines: list[str]

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ModelInfo:
        """Parse a model from `GET /v1/models`."""
        return cls(
            values["id"], values["declaration"], values["digest"], values["pipelines"]
        )
