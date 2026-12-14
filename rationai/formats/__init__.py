"""Readers for the data formats pipelines write.

Each output in `PipelineInfo.outputs` names its format and versioned media
type, and a `SharedArtifact` carries the media type it was stored with.
`read` picks the reader by that media type and refuses a version it doesn't
know, so a layout change can't be read as the old one. The modules mirror
model-service's `components.value_types` (same media types and layouts)
without depending on it.

A `score_pyramid` output (`.tif`, e.g. episeg-heatmap's) is a standard tiled
pyramidal TIFF with no reader here: open it with pyvips, OpenSlide or tifffile.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rationai.errors import UnsupportedFormatError
from rationai.formats import embedding_table, score_grid


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ["embedding_table", "read", "score_grid"]

_FORMATS = (score_grid, embedding_table)
_READERS = {module.MEDIA_TYPE.replace(" ", ""): module.read for module in _FORMATS}


def read(
    path: Path | str, media_type: str
) -> score_grid.ScoreGrid | embedding_table.EmbeddingTable:
    """Read an output with the reader its media type names.

    Args:
        path: The output file, e.g. a `SharedArtifact.path` as mounted here.
        media_type: The media type it was stored with, e.g.
            `SharedArtifact.media_type`.

    Returns:
        A `ScoreGrid` or an `EmbeddingTable`.

    Raises:
        UnsupportedFormatError: If no reader knows that media type or version.
    """
    reader = _READERS.get(media_type.replace(" ", ""))
    if reader is None:
        raise UnsupportedFormatError(
            f"cannot read `{media_type}`; the readers know "
            f"{', '.join(module.MEDIA_TYPE for module in _FORMATS)}"
        )
    return reader(path)
