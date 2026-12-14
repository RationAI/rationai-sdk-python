# Models

`client.models` reads the catalog of models (`list` and `get`): each
model's declaration (its model file as deployed, with `input` giving the
type, shape and mpp it takes), its digest and the pipelines that call it.

`infer` runs one input through a model on its Ray Serve route,
`POST {serve_base_url}/<model-id>/`, and returns the float32 output. The
array must have the shape and dtype the model declares under `input`; an
image is a channels-first `(3, height, width)` tile, uint8 unless
`input.dtype` says otherwise, and an `(height, width, 3)` one is not turned
around for you. The server checks only the shape and the byte count, so an
array of another dtype with the same byte count is read as the declared one.
`infer` has no HTTP timeout by default, since a cold start can take minutes.
A shape or body the model refuses raises `InvalidRequestError`; a 404 (no
such model on Ray Serve), 500 or 503 raises `httpx.HTTPStatusError`. Whole
slides go through pipelines.

```python
import numpy as np
from rationai import Client

with Client(serve_base_url="http://localhost:8000") as client:
    tile = np.zeros((3, 512, 512), dtype=np.uint8)
    score = client.models.infer("prostate-classifier-1", tile)
print(score.shape)  # (1, 1, 1)
```

A tile read with Pillow (not an SDK dependency) is `(height, width, 3)`; convert it to RGB and move
the channels first:

```python
import numpy as np
from PIL import Image

tile = np.moveaxis(np.asarray(Image.open(path).convert("RGB")), -1, 0)  # (3, h, w) uint8
```

## `rationai.resources.models.Models`

::: rationai.resources.models.Models

## `rationai.resources.models.AsyncModels`

::: rationai.resources.models.AsyncModels
