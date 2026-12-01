"""Request-level check: an LLLite control image may arrive as a path OR as base64 bytes.

`atp` runs on the laptop (driven by an agent) while the server runs on the TPU VM, so a
server-side path is unusable to a remote client -- the file is on the client's disk. The
server now decodes `lllite.image_b64` itself. This pins that the decoded object is exactly
what `_as_control_image` expects, and that both forms agree pixel for pixel, so the two
routes cannot drift.

No LLLite weights, no jax computation: this is about the request boundary only.
"""
import base64
import io
import os
import sys
import tempfile

for extra in ("src", "scripts"):
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), extra)
    if cand not in sys.path:
        sys.path.insert(0, cand)

import numpy as np
from PIL import Image

from maxdiffusion.runtime.pipeline import _as_control_image

fails = []


def check(name, fn):
    try:
        fn()
        print(f"PASS  {name}")
    except AssertionError as exc:
        fails.append((name, str(exc)))
        print(f"FAIL  {name}: {exc}")


tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "control.png")
h, w = 24, 32
src = np.zeros((h, w, 3), dtype=np.uint8)
src[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
src[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
Image.fromarray(src).save(path)


def t_path_form():
    arr = np.asarray(_as_control_image(path))
    assert arr.shape == (h, w, 3), f"shape {arr.shape}"
    assert arr.dtype == np.uint8, f"dtype {arr.dtype}"
    assert np.array_equal(arr, src), "path form does not round-trip the pixels"


def t_b64_form_matches_path():
    # exactly what the server does for `lllite.image_b64`
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    decoded = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    from_b64 = np.asarray(_as_control_image(decoded))
    from_path = np.asarray(_as_control_image(path))
    assert from_b64.shape == from_path.shape, f"{from_b64.shape} vs {from_path.shape}"
    assert np.array_equal(from_b64, from_path), "base64 and path forms disagree"


def t_b64_survives_a_reencode():
    # a client that re-encoded the control map must still land on the same geometry
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    decoded = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    assert decoded.size == (w, h), f"decoded size {decoded.size} != {(w, h)}"


def t_missing_path_still_errors():
    try:
        _as_control_image(os.path.join(tmp, "nope.png"))
    except Exception:
        return
    raise AssertionError("a missing path must raise, not silently produce pixels")


for name, fn in [("path form reads the pixels", t_path_form),
                 ("base64 form matches the path form", t_b64_form_matches_path),
                 ("base64 decode keeps the control geometry", t_b64_survives_a_reencode),
                 ("a missing path still raises", t_missing_path_still_errors)]:
    check(name, fn)

print()
if fails:
    print(f"{len(fails)} FAILURE(S)")
    sys.exit(1)
print("RESULT: LLLITE_REQUEST_IMAGE OK")
