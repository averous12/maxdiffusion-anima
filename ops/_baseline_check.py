"""Compare the shared forward against the pre-change baseline (bit-exact)."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _baseline_capture import build, snapref_style_tree  # noqa: E402

base = np.load(os.path.join(HERE, "baseline_forward.npz"))

model, params, x, t, ctx, pad = build()
plain = np.asarray(model.apply(params, x, t, ctx, None, padding_mask=pad))
tree = snapref_style_tree(model, params)
adapter = np.asarray(model.apply(params, x, t, ctx, None, padding_mask=pad, lora=tree))

ok_plain = np.array_equal(plain, base["plain"])
ok_adapter = np.array_equal(adapter, base["adapter"])
print("plain      identical:", ok_plain, "sum", float(np.sum(plain)),
      "baseline", float(base["plain_sum"]))
print("snapref    identical:", ok_adapter, "sum", float(np.sum(adapter)),
      "baseline", float(base["adapter_sum"]))
if not (ok_plain and ok_adapter):
    print("plain max abs diff:", float(np.max(np.abs(plain - base["plain"]))))
    print("adapter max abs diff:", float(np.max(np.abs(adapter - base["adapter"]))))
    raise SystemExit(1)
print("OK: shared forward unchanged for both existing paths")