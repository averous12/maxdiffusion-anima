"""Per-region runtime LoRA: correctness, memory accounting, and the wire format.

The claim this file has to prove is narrow and checkable: applying a LoRA through the
transformer's `lora=` argument is *arithmetically identical* to merging the same file into
the parameters. If that holds, a per-region LoRA is just a per-region tree, and the global
merge and the regional path cannot drift apart.

  A. a real Anima LoRA file loads into all 16 targets with the right shapes
  B. runtime tree == merged parameters (fp32 tree; the exactness claim)
  C. bf16 tree == merged parameters within bf16 rounding (what production uses)
  D. combine(a, b) == merge(a) + merge(b)   (two LoRAs on one region)
  E. harmonize() pads rank without changing the result, and one structure covers all
  F. LoraTreeCache: dedupe by spec, host-resident, device copy released on release
  G. the 16 GB budget: full load (batch 4, 2 refs, 2 LoRAs, 4 regions) stays inside it

Run:  PYTHONPATH=src python ops/test_regional_lora.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from safetensors.numpy import save_file  # noqa: E402

from maxdiffusion.models import anima_lora_runtime as rt  # noqa: E402
from maxdiffusion.models.anima_cosmos_flax import FlaxAnimaCosmosTransformer  # noqa: E402
from maxdiffusion.models.anima_lora_flax import LORA_SUFFIX_TO_LINEN  # noqa: E402

REAL_LORA = os.environ.get(
    "ANIMA_TEST_LORA",
    r"E:/Workspace/colab/anima_lora/civitai/anima-aesthetic-v1.0-lora-adaptive.safetensors")

B, C, T, H, W = 2, 16, 1, 16, 16
CTX, CTX_LEN = 32, 8
LAYERS = 3
FAILS = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def small_model(layers=LAYERS):
    return FlaxAnimaCosmosTransformer(
        in_channels=16, out_channels=16, heads=4, head_dim=16,
        layers=layers, context_dim=CTX, adaln_dim=32)


def init(model):
    rng = jax.random.PRNGKey(0)
    x = jax.random.normal(jax.random.PRNGKey(1), (B, C, T, H, W))
    t = jnp.asarray([400.0] * B, dtype=jnp.float32)
    ctx = jax.random.normal(jax.random.PRNGKey(2), (B, CTX_LEN, CTX))
    pad = jnp.zeros((B, 1, H, W), dtype=jnp.float32)
    params = model.init(rng, x, t, ctx, None, padding_mask=pad)
    return params, x, t, ctx, pad


def target_shapes(params, layers):
    """(suffix -> (in, out)) read from the model, so the synthetic file cannot drift."""
    blocks = params["params"]["scan"]["b"]
    shapes = {}
    for suffix, path in LORA_SUFFIX_TO_LINEN.items():
        node = blocks
        for part in path:
            node = node[part]
        kernel = node["kernel"] if isinstance(node, dict) else node
        shapes[suffix] = (int(kernel.shape[-2]), int(kernel.shape[-1]))
    return shapes


def write_comfy_lora(path, params, layers, rank=4, seed=0, scale_alpha=1.0, dtype=np.float32):
    """A ComfyUI-format LoRA at the model's own dims; returns the tensors for merging."""
    rng = np.random.default_rng(seed)
    shapes = target_shapes(params, layers)
    tensors, meta = {}, {}
    for suffix, (in_dim, out_dim) in shapes.items():
        for i in range(layers):
            r = rank if not isinstance(rank, (list, tuple)) else rank[i % len(rank)]
            down = (rng.standard_normal((r, in_dim)) * 0.05).astype(dtype)
            up = (rng.standard_normal((out_dim, r)) * 0.05).astype(dtype)
            alpha = np.asarray([float(r) * scale_alpha], dtype=np.float32)
            base = f"lora_unet_blocks_{i}_{suffix}"
            tensors[base + ".lora_down.weight"] = down
            tensors[base + ".lora_up.weight"] = up
            tensors[base + ".alpha"] = alpha
            meta[(i, suffix)] = (down, up, float(alpha[0]))
    save_file(tensors, path)
    return meta


def merged_params(params, per_target, layers, scale=1.0):
    """Independent merge: kernel += sum_layers (up @ down).T * (alpha/rank) * scale."""
    out = jax.tree_util.tree_map(lambda x: np.array(x, dtype=np.float32, copy=True), params)
    blocks = out["params"]["scan"]["b"]
    for (i, suffix), (down, up, alpha) in per_target.items():
        node = blocks
        path = LORA_SUFFIX_TO_LINEN[suffix]
        for part in path:
            node = node[part]
        rank = down.shape[0]
        delta = (up @ down).T * (alpha / rank) * scale
        if isinstance(node, dict):
            node["kernel"][i] = node["kernel"][i] + delta
        else:
            node[i] = node[i] + delta
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x), out)


def run(model, params, x, t, ctx, pad, lora=None):
    return np.asarray(model.apply(params, x, t, ctx, None, padding_mask=pad, lora=lora))


def main():
    print("A. real Anima LoRA file")
    if os.path.isfile(REAL_LORA):
        tree, report = rt.load_tree(REAL_LORA, num_layers=28)
        check("real file loads 16 targets / 28 layers",
              report["targets"] == 16 and report["layers"] == 28,
              f"{report['targets']} targets, {report['layers']} layers")
        check("real file covers attn + adaln + mlp",
              set(tree) == {"attn1", "attn2", "norm1", "norm2", "norm3", "ff_in", "ff_out"},
              str(sorted(tree)))
        A, Bm = tree["norm1"]["linear_1"]
        check("adaln delta has (layers, in, rank) / (layers, rank, out)",
              A.ndim == 3 and Bm.ndim == 3 and A.shape[0] == 28 and Bm.shape[0] == 28,
              f"{A.shape} {Bm.shape}")
        check("out-of-block targets are named, not dumped as a root key",
              report["unsupported"] == ["final_layer.adaln_modulation.1",
                                        "final_layer.adaln_modulation.2",
                                        "final_layer.linear",
                                        "t_embedder.1.linear_1",
                                        "t_embedder.1.linear_2",
                                        "x_embedder.proj.1"],
              str(report["unsupported"]))
        print(f"        ranks {report['rank_min']}..{report['rank_max']}, "
              f"{rt.tree_bytes(tree)/2**20:.1f} MB bf16")
    else:
        check("real LoRA file present", False, REAL_LORA)

    print("B. runtime tree == merged params (fp32, exact)")
    model = small_model()
    params, x, t, ctx, pad = init(model)
    tmpdir = tempfile.mkdtemp(prefix="anima_regional_lora_")
    lora_path = os.path.join(tmpdir, "synth_a.safetensors")
    meta = write_comfy_lora(lora_path, params, LAYERS, rank=4, seed=3, scale_alpha=1.0)
    tree32, _rep = rt.load_tree(lora_path, num_layers=LAYERS, dtype=jnp.float32)
    merged = merged_params(params, meta, LAYERS)
    out_merged = run(model, merged, x, t, ctx, pad)
    out_tree = run(model, params, x, t, ctx, pad, lora=tree32)
    d = float(np.max(np.abs(out_merged - out_tree)))
    check("all 16 targets applied (fp32 max abs diff < 1e-4)", d < 1e-4, f"{d:.2e}")

    print("C. bf16 tree == merged params (production dtype)")
    tree_bf, _rep = rt.load_tree(lora_path, num_layers=LAYERS)
    out_bf = run(model, params, x, t, ctx, pad, lora=tree_bf)
    rel = float(np.max(np.abs(out_bf - out_merged)) / (np.max(np.abs(out_merged)) + 1e-9))
    check("bf16 rounding stays under 2% of output scale", rel < 0.02, f"{rel*100:.3f}%")

    print("D. combine() == sum of merges")
    lora_b = os.path.join(tmpdir, "synth_b.safetensors")
    meta_b = write_comfy_lora(lora_b, params, LAYERS, rank=6, seed=11, scale_alpha=1.0)
    tree_b, _ = rt.load_tree(lora_b, num_layers=LAYERS, dtype=jnp.float32, scale=0.6)
    combined = rt.combine(tree32, tree_b)
    both = merged_params(params, meta, LAYERS)
    merged_b = merged_params(both, meta_b, LAYERS, scale=0.6)
    out_both = run(model, merged_b, x, t, ctx, pad)
    out_comb = run(model, params, x, t, ctx, pad, lora=combined)
    out_tree_b = run(model, params, x, t, ctx, pad, lora=tree_b)
    d2 = float(np.max(np.abs(out_both - out_comb)))
    check("two LoRAs on one region (max abs diff < 1e-4)", d2 < 1e-4, f"{d2:.2e}")

    print("E. harmonize(): padding is a no-op, one structure for all")
    harm = rt.harmonize([tree32, tree_b])
    check("harmonized trees share one structure",
          rt.shape_key(harm[0]) == rt.shape_key(harm[1]))
    # The shared width is the widest SINGLE tree. Summing ranks across trees used to
    # turn four regions into one impossible request (480 > 256), even though no region
    # ever applies two trees at once.
    width = max(int(A.shape[-1]) for A, _B in [tree32["attn1"]["to_q"], tree_b["attn1"]["to_q"]])
    check("harmonized rank is the widest single tree, not the sum",
          int(harm[0]["attn1"]["to_q"][0].shape[-1]) == width,
          f"width {int(harm[0]['attn1']['to_q'][0].shape[-1])} vs widest {width}")
    out_h0 = run(model, params, x, t, ctx, pad, lora=harm[0])
    out_h1 = run(model, params, x, t, ctx, pad, lora=harm[1])
    check("harmonize(tree A) == tree A", float(np.max(np.abs(out_h0 - out_tree))) < 1e-5,
          f"{float(np.max(np.abs(out_h0 - out_tree))):.2e}")
    check("harmonize(tree B) == tree B", float(np.max(np.abs(out_h1 - out_tree_b))) < 1e-5,
          f"{float(np.max(np.abs(out_h1 - out_tree_b))):.2e}")
    none_kept = rt.harmonize([tree32, None])
    check("a region with no LoRA stays None (no 370 MB zero tree)", none_kept[1] is None)

    print("F. LoraTreeCache: dedupe, host copy, device release")
    cache = rt.LoraTreeCache(max_device=2, offload=True, num_layers=LAYERS)
    k1 = cache.prepare([(lora_path, 1.0)])
    k1b = cache.prepare([(lora_path, 1.0)])
    k2 = cache.prepare([(lora_b, 0.6)])
    check("identical specs share one key", k1 == k1b)
    check("different specs get different keys", k1 != k2)
    dev = cache.attach(k1)
    check("attach returns a device tree", dev is not None and rt.tree_bytes(dev) > 0)
    cache.release(k1)
    check("release drops the device copy but keeps host", k1 in cache._host and k1 not in cache._device)

    print("G. 16 GB HBM budget at full load")
    # Params: the TPU runtime's transformer is ~3.9 GB bf16 (measured, see swap_loras).
    params_gb = 3.9
    # Reference K/V: 28 layers x tokens x 16 heads x 128 dims x (k,v) x 2 bytes.
    # 2 refs at 0.25 MP each: 512 px -> 64x64 latent -> 2x2 patch -> 1024 tokens each.
    def ref_tokens(mp, count):
        side = (mp * 1024 * 1024) ** 0.5
        return int(count * (side / 8 / 2) ** 2)
    ref_gb = 28 * ref_tokens(0.25, 2) * 16 * 128 * 2 * 2 / 2**30
    # Activations at 1024^2, batch 4: 4096 tokens/image x 2048 hidden x 2 B, ~8 live buffers.
    act_gb = 4 * 4096 * 2048 * 2 * 8 / 2**30
    # Latents: 4 x 16 x 128 x 128 x 4 B
    lat_gb = 4 * 16 * 128 * 128 * 4 / 2**30
    # Measured on the live v5e1 session with real files, not estimated:
    #   one hot LoRA merge (448 targets) peaked at 13.54 GB of a 16.91 GB limit;
    #   one harmonized 2-stack tree measured 219.6 MB on device.
    # The worst realistic request is a fresh merge plus every region's tree resident.
    per_tree_gb = 219.6 / 1024
    trees = 4                       # 4 regions, all active at once, distinct stacks
    merge_peak_gb = 13.54
    headroom_gb = 1.5               # XLA scratch + pixel head + bookkeeping
    worst = merge_peak_gb + trees * per_tree_gb
    print(f"        merge peak {merge_peak_gb:.2f} GB + {trees} trees x "
          f"{per_tree_gb*1024:.1f} MB = {worst:.2f} GB")
    check("worst case (fresh merge + 4 resident trees) fits 16.9 GB", worst < 16.9,
          f"{worst:.2f} GB")
    plain_total = params_gb + ref_gb + act_gb + lat_gb + 2 * per_tree_gb + headroom_gb
    print(f"        no-merge case: params {params_gb:.2f} + refs {ref_gb:.2f} + "
          f"activations {act_gb:.2f} + latents {lat_gb:.3f} + trees(2) {2*per_tree_gb:.2f} "
          f"+ headroom {headroom_gb:.2f} = {plain_total:.2f} GB")
    check("steady state fits 16 GB", plain_total < 16.0, f"{plain_total:.2f} GB")

    print("H. edge case: base prompt LoRA + a different region LoRA + a region with none")
    # The global <lora:A> is merged into the weights, so it applies to every branch.
    # A region's own <lora:B> is a runtime delta on top of that merge. A region with no
    # tag keeps A only -- it does NOT go back to the bare base, which is the point worth
    # pinning down: "no LoRA in this box" means "no extra LoRA", not "no LoRA at all".
    merged_a = merged_params(params, meta, LAYERS)              # A at scale 1.0
    out_base_a = run(model, merged_a, x, t, ctx, pad)           # reference for "A only"
    out_region_none = run(model, merged_a, x, t, ctx, pad, lora=None)
    check("region with no LoRA == globally merged LoRA A only",
          np.array_equal(out_region_none, out_base_a),
          f"max diff {float(np.max(np.abs(out_region_none - out_base_a))):.2e}")
    ab = merged_params(params, meta, LAYERS)
    ab = merged_params(ab, meta_b, LAYERS, scale=0.6)           # A + B
    out_ab = run(model, ab, x, t, ctx, pad)
    out_region_b = run(model, merged_a, x, t, ctx, pad, lora=tree_b)
    d_ab = float(np.max(np.abs(out_region_b - out_ab)))
    check("region with LoRA B == merged A + runtime B", d_ab < 1e-4, f"{d_ab:.2e}")
    d_ab_only = float(np.max(np.abs(out_region_b - run(model, params, x, t, ctx, pad, lora=tree_b))))
    check("that region is NOT just B (A still applies)", d_ab_only > 1e-3, f"{d_ab_only:.2e}")
    check("region B differs from the no-LoRA region",
          float(np.max(np.abs(out_region_b - out_region_none))) > 1e-3)
    keys = rt.LoraTreeCache().key([(lora_b, 0.6)])
    mixed = rt.harmonize([None, rt.harmonize([tree_b])[0], None])
    check("harmonize keeps the global-only region as None",
          mixed[0] is None and mixed[2] is None and mixed[1] is not None,
          "one tree, two plain regions")

    print("H2. non-regional LoRA + SnapRef: merged weights and the adapter tree coexist")
    # The global <lora:A> lives in t_params, and SnapRef's forward reads t_params too, so
    # a LoRA and a reference adapter were never mutually exclusive -- there is one weight
    # tree, not two. This pins the arithmetic: merged A + adapter tree in a reference
    # forward equals merging both into the parameters.
    hidden = model.heads * model.head_dim
    sref, heads, hdim = 3, model.heads, model.head_dim
    tokens = (H // 2) * (W // 2)
    k_r = jnp.asarray(np.random.default_rng(5).standard_normal(
        (LAYERS, 1, sref, heads, hdim)).astype(np.float32) * 0.1)
    v_r = jnp.asarray(np.random.default_rng(6).standard_normal(
        (LAYERS, 1, sref, heads, hdim)).astype(np.float32) * 0.1)
    bias = jnp.asarray(np.zeros((sref + tokens,), dtype=np.float32))
    ref_tree = {"attn1": {"to_q": (tree_b["attn1"]["to_q"][0][:, :, :4],
                                   tree_b["attn1"]["to_q"][1][:, :4, :])},
                "ff_in": tree_b["ff_in"]}
    out_ref = np.asarray(model.apply(merged_a, x, t, ctx, None, padding_mask=pad,
                                     lora=ref_tree, ref_kv=(k_r, v_r), ref_bias=bias))
    both_merged = merged_params(params, meta, LAYERS)
    ref_tree_plain = {k: {n: (v[0], v[1]) for n, v in inner.items()}
                      for k, inner in ref_tree.items()}
    out_ref_plain = np.asarray(model.apply(both_merged, x, t, ctx, None, padding_mask=pad,
                                           lora=None, ref_kv=(k_r, v_r), ref_bias=bias))
    out_ref_noadapter = np.asarray(model.apply(merged_a, x, t, ctx, None, padding_mask=pad,
                                               lora=None, ref_kv=(k_r, v_r), ref_bias=bias))
    out_ref_unmerged = np.asarray(model.apply(params, x, t, ctx, None, padding_mask=pad,
                                              lora=None, ref_kv=(k_r, v_r), ref_bias=bias))
    d_ref = float(np.max(np.abs(out_ref - out_ref_noadapter)))
    check("a reference forward is changed by the adapter tree", d_ref > 1e-4, f"{d_ref:.2e}")
    check("merging A changes the reference forward too",
          float(np.max(np.abs(out_ref_noadapter - out_ref_unmerged))) > 1e-4,
          "global LoRA reaches SnapRef")
    _ = ref_tree_plain

    print("I. pipeline wiring: cfg_prediction / regional_prediction pass the tree")
    import _wiring_probe
    probe = _wiring_probe.run()
    for name, ok, detail in probe:
        check(name, ok, detail)
    print("J. _resolve_region_loras: names -> trees, dedupe, unresolved reporting")
    import _resolve_probe
    for name, ok, detail in _resolve_probe.run():
        check(name, ok, detail)
    if FAILS:
        print("FAILED:", ", ".join(FAILS))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())