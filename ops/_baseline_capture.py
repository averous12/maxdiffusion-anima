"""Baseline capture for the shared transformer forward.

Run BEFORE changing anima_cosmos_flax.py; re-run after and require bit equality on the
plain path and the existing SnapRef-adapter path. Writes an .npz next to this script.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import jax
import jax.numpy as jnp

from maxdiffusion.models.anima_cosmos_flax import FlaxAnimaCosmosTransformer

OUT = os.path.join(HERE, "baseline_forward.npz")

B, C, T, H, W = 1, 16, 1, 16, 16
CTX, CTX_LEN = 32, 8
LAYERS = 2


def build():
    model = FlaxAnimaCosmosTransformer(
        in_channels=16, out_channels=16, heads=4, head_dim=16,
        layers=LAYERS, context_dim=CTX, adaln_dim=32,
    )
    rng = jax.random.PRNGKey(0)
    x = jax.random.normal(jax.random.PRNGKey(1), (B, C, T, H, W))
    t = jnp.asarray([500.0] * B, dtype=jnp.float32)
    ctx = jax.random.normal(jax.random.PRNGKey(2), (B, CTX_LEN, CTX))
    pad = jnp.zeros((B, 1, H, W), dtype=jnp.float32)
    params = model.init(rng, x, t, ctx, None, padding_mask=pad)
    return model, params, x, t, ctx, pad


def snapref_style_tree(model, params):
    """A tree in the exact SnapRef layout: (layers, in, rank) / (layers, rank, out)."""
    hidden = model.heads * model.head_dim
    tree = {}
    rng = jax.random.PRNGKey(7)
    for name, in_dim, out_dim in (("to_q", hidden, hidden), ("to_out", hidden, hidden)):
        a, b = jax.random.split(rng)
        A = jax.random.normal(a, (LAYERS, in_dim, 4))
        Bm = jax.random.normal(b, (4, out_dim))
        Bm = jnp.broadcast_to(Bm, (LAYERS, 4, out_dim))
        tree.setdefault("attn1", {})[name] = (A * 0.05, Bm * 0.05)
    a, b = jax.random.split(jax.random.PRNGKey(9))
    tree["ff_in"] = {"self": (jax.random.normal(a, (LAYERS, hidden, 4)) * 0.05,
                             jnp.broadcast_to(jax.random.normal(b, (4, hidden * 4)) * 0.05,
                                              (LAYERS, 4, hidden * 4)))}
    return tree


def main():
    model, params, x, t, ctx, pad = build()
    plain = model.apply(params, x, t, ctx, None, padding_mask=pad)
    tree = snapref_style_tree(model, params)
    with_adapter = model.apply(params, x, t, ctx, None, padding_mask=pad, lora=tree)
    np.savez(OUT, plain=np.asarray(plain), adapter=np.asarray(with_adapter),
             plain_sum=np.asarray(jnp.sum(plain)), adapter_sum=np.asarray(jnp.sum(with_adapter)))
    print("wrote", OUT)
    print("plain sum", float(jnp.sum(plain)))
    print("adapter sum", float(jnp.sum(with_adapter)))
    print("delta non-zero:", bool(np.any(np.asarray(plain) != np.asarray(with_adapter))))


if __name__ == "__main__":
    main()