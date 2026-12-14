from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from rationai import UnsupportedFormatError, formats
from rationai.formats import embedding_table, score_grid


SCORE_GRID = "application/vnd.rationai.score-grid+npz; version=1"
EMBEDDING_TABLE = "application/vnd.rationai.embedding-table+hdf5; version=1"


def write_score_grid(path: Path) -> None:
    # The layout model-service's stitch gather writes (version 1).
    np.savez_compressed(
        path,
        values=np.array([[[0.25, 1.0], [np.nan, 0.5]]], dtype=np.float32),
        level=np.int64(2),
        level_size=np.array([1000, 800], dtype=np.int64),
        cell_size=np.float64(256.0),
        mpp=np.array([0.48, 0.5], dtype=np.float64),
    )


class ScoreGridTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "heatmap.npz"
        write_score_grid(self.path)

    def test_a_version_1_grid_reads_with_its_placement(self) -> None:
        grid = score_grid.read(self.path)

        np.testing.assert_array_equal(
            grid.values, np.array([[[0.25, 1.0], [np.nan, 0.5]]], dtype=np.float32)
        )
        self.assertEqual(grid.values.dtype, np.float32)
        np.testing.assert_array_equal(
            grid.scored, np.array([[True, True], [False, True]])
        )
        self.assertEqual(grid.level, 2)
        self.assertEqual(grid.level_size, (1000, 800))
        self.assertEqual(grid.cell_size, 256.0)
        self.assertEqual(grid.mpp, (0.48, 0.5))


HEADER = {
    "schema_version": 1,
    "model_id": "virchow2",
    "coordinate_space": "slide_level",
    "slide_level": 1,
    "level_downsample": 2.0,
    "slide_width": 4000,
    "slide_height": 3000,
    "mpp_x": 0.5,
    "mpp_y": 0.5,
    "model_mpp": 0.5,
    "tile_size": 224,
    "stride": 224,
}


def write_embedding_table(
    path: Path, summary_names: list[bytes], features: np.ndarray, **changes: object
) -> None:
    # The layout model-service's stack gather writes (version 3), with
    # strings stored as bytes the way h5py hands back numpy string arrays.
    coordinates = np.array([[0, 0], [224, 0]], dtype=np.int64)
    with h5py.File(path, "w") as file:
        file.attrs.update(
            {**HEADER, "summary_names": summary_names, "tile_count": 2, **changes}
        )
        file.create_dataset("coordinates", data=coordinates)
        file.create_dataset("features", data=features.astype(np.float32))


class EmbeddingTableTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_a_version_1_table_reads_with_its_header(self) -> None:
        path = self.directory / "embeddings.h5"
        features = np.arange(6).reshape(2, 1, 3) / 10
        write_embedding_table(path, [b"global"], features)

        table = embedding_table.read(path)

        np.testing.assert_array_equal(table.coordinates, [[0, 0], [224, 0]])
        np.testing.assert_array_equal(table.features, features.astype(np.float32))
        self.assertEqual(table.features.dtype, np.float32)
        self.assertEqual(
            table.header,
            embedding_table.Header(
                model_id="virchow2",
                summary_names=("global",),
                slide_level=1,
                level_downsample=2.0,
                slide_width=4000,
                slide_height=3000,
                mpp_x=0.5,
                mpp_y=0.5,
                model_mpp=0.5,
                tile_size=224,
                stride=224,
            ),
        )

    def test_several_summaries_give_one_row_per_summary(self) -> None:
        path = self.directory / "embeddings.h5"
        features = np.ones((2, 2, 3))
        write_embedding_table(path, [b"global", b"local_mean"], features)

        table = embedding_table.read(path)

        self.assertEqual(table.header.summary_names, ("global", "local_mean"))
        self.assertEqual(table.features.shape, (2, 2, 3))

    def test_another_schema_version_is_refused(self) -> None:
        path = self.directory / "newer.h5"
        write_embedding_table(path, [b"global"], np.ones((2, 1, 3)), schema_version=2)

        with self.assertRaises(UnsupportedFormatError):
            embedding_table.read(path)


class ReadByMediaTypeTests(unittest.TestCase):
    def test_the_media_type_picks_the_reader(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        grid_path = Path(directory.name) / "heatmap.npz"
        table_path = Path(directory.name) / "embeddings.h5"
        write_score_grid(grid_path)
        write_embedding_table(table_path, [b"global"], np.ones((2, 1, 3)))

        grid = formats.read(grid_path, SCORE_GRID)
        table = formats.read(table_path, EMBEDDING_TABLE)

        self.assertIsInstance(grid, score_grid.ScoreGrid)
        self.assertIsInstance(table, embedding_table.EmbeddingTable)
        self.assertIsInstance(
            formats.read(grid_path, SCORE_GRID.replace("; ", ";")), score_grid.ScoreGrid
        )
        for media_type in (
            "application/vnd.rationai.score-grid+npz; version=2",
            "application/vnd.rationai.embedding-table+hdf5; version=2",
            "image/tiff",
        ):
            with (
                self.subTest(media_type=media_type),
                self.assertRaises(UnsupportedFormatError),
            ):
                formats.read(grid_path, media_type)


if __name__ == "__main__":
    unittest.main()
