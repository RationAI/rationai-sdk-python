"""`score_grid` v1: scores, one per cell of a grid laid over a slide level.

Media type `application/vnd.rationai.score-grid+npz; version=1`. A NumPy
`.npz` archive holding what the model produced, at the resolution it produced
it:

- `values`: float32 scores in 0..1, shaped (channels, rows, columns); NaN in
  the cells no tile covered, so a cell the model gave 0 differs from one it
  never scored;
- `level`: int64, the slide level the scores were computed at;
- `level_size`: int64 (2,), that level's width and height in pixels;
- `cell_size`: float64, pixels of that level one cell covers along each axis;
- `mpp`: float64 (2,), microns per pixel of that level, x and y.

Cell (r, c) covers the level's pixels from (c, r) * cell_size; the grid may
reach past the level's edge. An image of the slide's size is the grid scaled
by `cell_size`. Several channels are allowed. model-service's `stitch`
gather writes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


MEDIA_TYPE = "application/vnd.rationai.score-grid+npz; version=1"


@dataclass(frozen=True, slots=True)
class ScoreGrid:
    """A score grid, as described in the module docstring.

    Attributes:
        values: float32 scores in 0..1, shaped (channels, rows, columns), NaN
            where no tile covered the cell.
        level: The slide level the scores were computed at.
        level_size: That level's width and height in pixels.
        cell_size: Pixels of that level one cell covers along each axis.
        mpp: Microns per pixel of that level, x and y.
    """

    values: NDArray[np.float32]
    level: int
    level_size: tuple[int, int]
    cell_size: float
    mpp: tuple[float, float]

    @property
    def scored(self) -> NDArray[np.bool_]:
        """Bool (rows, columns): whether any tile covered the cell."""
        return ~np.all(np.isnan(self.values), axis=0)


def read(path: Path | str) -> ScoreGrid:
    """Read a score grid.

    Args:
        path: `.npz` file to read; pickled arrays are refused.

    Returns:
        The score grid.
    """
    with np.load(path, allow_pickle=False) as stored:
        width, height = (int(value) for value in stored["level_size"])
        mpp_x, mpp_y = (float(value) for value in stored["mpp"])
        return ScoreGrid(
            values=stored["values"],
            level=int(stored["level"]),
            level_size=(width, height),
            cell_size=float(stored["cell_size"]),
            mpp=(mpp_x, mpp_y),
        )
