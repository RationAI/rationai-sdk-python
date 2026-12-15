# Data formats

Pipelines write their outputs as files in named, versioned data formats. A
`SharedArtifact` output carries its path on shared storage and its media type,
and `rationai.formats.read` opens it with the reader that media type names:

```python
from rationai import formats

heatmap = result.outputs["heatmap"]  # a SharedArtifact from a pipeline run
grid = formats.read(heatmap.path, heatmap.media_type)
print(grid.values.shape, grid.cell_size)
```

The path is the server's; where shared storage is mounted elsewhere on your
machine, pass the local path with the same media type.

A reader refuses a media type or version it doesn't know (`UnsupportedFormatError`),
so a newer layout is never read as an older one. `score_grid` needs only
NumPy; `embedding_table` needs `h5py`, from the `hdf5` extra
(`pip install "rationai-sdk[hdf5] @ git+https://github.com/RationAI/rationai-sdk-python.git"`).

::: rationai.formats.read

::: rationai.formats.score_grid

::: rationai.formats.embedding_table
