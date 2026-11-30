import math
import os
from typing import Any, Optional, Tuple

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.core.axes_scan import broadcast as _scan_broadcast
from flax.traverse_util import flatten_dict, unflatten_dict


def cosmos_patchify(x, patch_size=(1, 2, 2)):
  b, c, t, h, w = x.shape
  pt, ph, pw = patch_size
  if t % pt or h % ph or w % pw:
    raise ValueError("Input dimensions must be divisible by patch_size")
  y = x.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
  y = jnp.transpose(y, (0, 2, 4, 6, 1, 3, 5, 7))
  return y.reshape(b, (t // pt) * (h // ph) * (w // pw), c * pt * ph * pw)


def cosmos_unpatchify(tokens, output_channels, spatial_shape, patch_size=(1, 2, 2)):
  t, h, w = spatial_shape
  pt, ph, pw = patch_size
  b, n, d = tokens.shape
  expected = (t // pt) * (h // ph) * (w // pw)
  if n != expected or d != output_channels * pt * ph * pw:
    raise ValueError("Invalid token shape for unpatchify")
  # Diffusers splits the output channel axis as (ph, pw, pt, cout) — ph major, cout minor —
  # then permutes (0, cout, nf, pt, nh, ph, nw, pw) back to (B, C, T, H, W).
  y = tokens.reshape(b, t // pt, h // ph, w // pw, ph, pw, pt, output_channels)
  y = jnp.transpose(y, (0, 7, 1, 6, 2, 4, 3, 5))
  return y.reshape(b, output_channels, t, h, w)


def _rotate_half(x):
  half = x.shape[-1] // 2
  return jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def _rotate_pairs(x):
  # Cosmos/diffusers style: x reshaped (..., D//2, 2); (even, odd) pairs rotate together.
  # rotated = cat([-x_imag, x_real], -1) where x_real=x[...,0,:], x_imag=x[...,1,:]
  d = x.shape[-1]
  pairs = x.reshape(x.shape[:-1] + (2, d // 2))
  x_real = pairs[..., 0, :]
  x_imag = pairs[..., 1, :]
  return jnp.concatenate([-x_imag, x_real], axis=-1)


def _rms(x, weight, eps=1e-6):
  xf = x.astype(jnp.float32)
  return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps) * weight.astype(jnp.float32)).astype(jnp.float32)


class AnimaDtypePolicy:
  """One-knob bf16 ladder: flip fields individually, never rewrite the model.

  Baseline (all fp32): proven Fern run. Stage 1 flips only MATMUL_PRECISION.
  Later stages flip ACT/RESIDUAL/etc. one at a time.
  """
  ACT_DTYPE = jnp.float32        # latent/ctx/pad in/out of transformer
  RESIDUAL_DTYPE = jnp.float32   # block residual adds
  TEMB_DTYPE = jnp.float32       # timestep embedding streams
  ROPE_DTYPE = jnp.float32       # RoPE cos/sin
  ATTN_SCORE_DTYPE = jnp.float32 # QK scores + softmax
  NORM_DTYPE = jnp.float32       # RMS/LayerNorm + norm_out
  PARAM_DTYPE = jnp.bfloat16     # stored weights (memory win, no arithmetic change)
  MATMUL_PRECISION = "BF16_BF16_F32"  # bf16 operands, fp32 accumulation


def cosmos_rope(seq_len, head_dim, dtype, rope_scale=(1.0, 4.0, 4.0), grid=None):
  if grid is None:
    pos = jnp.arange(seq_len, dtype=jnp.float32)[:, None]
    inv = 1.0 / (10000.0 ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    f = pos * inv[None, :]
  else:
    t, h, w = grid
    dh = head_dim // 6 * 2
    dw = dh
    dt = head_dim - dh - dw
    def axis(n, d, scale):
      # Diffusers NTK-style theta scaling: theta = 10000 * scale ** (d / (d - 2))
      theta = 10000.0 * scale ** (d / (d - 2))
      inv = 1.0 / (theta ** (jnp.arange(0, d, 2, dtype=jnp.float32) / d))
      return jnp.arange(n, dtype=jnp.float32)[:, None] * inv[None, :]
    ft, fh, fw = axis(t, dt, rope_scale[0]), axis(h, dh, rope_scale[1]), axis(w, dw, rope_scale[2])
    f = jnp.concatenate([
        jnp.tile(ft[:, None, None, :], (1, h, w, 1)),
        jnp.tile(fh[None, :, None, :], (t, 1, w, 1)),
        jnp.tile(fw[None, None, :, :], (t, h, 1, 1)),
    ], axis=-1).reshape(t * h * w, -1)
  e = jnp.concatenate([f, f], axis=-1)
  return jnp.cos(e).astype(dtype), jnp.sin(e).astype(dtype)


class _AdaLN(nn.Module):
  hidden: int
  adaln_dim: int
  @nn.compact
  def __call__(self, x, embedded_timestep, temb, lora=None):
    et = embedded_timestep.astype(jnp.float32)
    tb = temb.astype(jnp.float32)
    h = nn.silu(et)
    # AdaLN modulations are 6 of the 16 modules an Anima LoRA trains. A runtime path that
    # skipped them would apply 84 of 128 matrices and still render something plausible,
    # so they are deltas here just like the attention projections.
    h = _lora_linear(nn.Dense(self.adaln_dim, use_bias=False, dtype=jnp.float32, param_dtype=jnp.float32, name="linear_1"), h, _sub(lora, "linear_1"))
    h = _lora_linear(nn.Dense(3 * self.hidden, use_bias=False, dtype=jnp.float32, param_dtype=jnp.float32, name="linear_2"), h, _sub(lora, "linear_2"))
    h = h + tb
    shift, scale, gate = jnp.split(h, 3, axis=-1)
    y = nn.LayerNorm(use_scale=False, use_bias=False, epsilon=1e-6)(x.astype(jnp.float32))
    return (y * (1 + scale[:, None, :]) + shift[:, None, :]).astype(x.dtype), gate[:, None, :].astype(x.dtype)


# Query-block size for attention.
#
# Memory in this module is dominated by the fp32 score tensor [B, heads, S, S + ref]: it is
# quadratic in the token count and linear in the batch. At 1024 px with SnapRef attached it is
# 2.13 GB at B=1 and 8.52 GB at B=4, on a 16 GB chip -- which is why batch 4 ran out of memory
# and batch 1 did not.
#
# Splitting the QUERIES into blocks divides that by the number of blocks with no approximation
# whatsoever: softmax normalises over the key axis, so every query row is independent and its
# result cannot depend on which other rows share the call. 512 blocks take B=4 from 8.52 GB to
# 1.06 GB. Scores stay fp32 throughout -- this buys memory with time, never precision.
# 0 disables blocking and restores the single-shot path.
ATTN_QCHUNK = int(os.environ.get("ANIMA_ATTN_QCHUNK", "512") or 0)


def _attend_block(q32, k32, v32, ref_bias, mask, d):
  """One block of exact fp32 attention. q32 is already fp32."""
  scores = jnp.einsum("bqhd,bkhd->bhqk", q32, k32) / math.sqrt(d)
  if ref_bias is not None:
    scores = scores + ref_bias.astype(jnp.float32)[None, None, None, :]
  if mask is not None:
    scores = jnp.where(mask[:, None, None, :].astype(bool), scores, -1e4)
  return jnp.einsum("bhqk,bkhd->bqhd",
                    nn.softmax(scores, axis=-1).astype(jnp.float32), v32)


def _attend(q, k, v, ref_bias=None, mask=None, chunk=None):
  """Self/cross attention with fp32 scores, optionally blocked over queries.

  Returns [B, S, heads, head_dim], the same shape and dtype as the single-shot einsums.
  """
  d = q.shape[-1]
  q32 = q.astype(jnp.float32)
  k32 = k.astype(jnp.float32)
  v32 = v.astype(jnp.float32)
  block = ATTN_QCHUNK if chunk is None else int(chunk)
  s_len = q.shape[1]
  if block <= 0 or block >= s_len:
    return _attend_block(q32, k32, v32, ref_bias, mask, d)
  b, h, hd = q.shape[0], q.shape[2], q.shape[3]
  nblk = -(-s_len // block)
  pad = nblk * block - s_len
  if pad:
    q32 = jnp.pad(q32, ((0, 0), (0, pad), (0, 0), (0, 0)))
  # (B, nblk, block, H, D) -> (nblk, B, block, H, D) so the block axis can be mapped
  qb = q32.reshape(b, nblk, block, h, hd).transpose(1, 0, 2, 3, 4)
  y = jax.lax.map(lambda blk: _attend_block(blk, k32, v32, ref_bias, mask, d), qb)
  y = y.transpose(1, 0, 2, 3, 4).reshape(b, nblk * block, h, hd)
  return y[:, :s_len]


class _Attention(nn.Module):
  hidden: int
  heads: int
  context_dim: Optional[int] = None
  cross: bool = False
  @nn.compact
  def __call__(self, x, context=None, cos=None, sin=None, mask=None, lora=None,
               ref_kv=None, ref_bias=None, record=False,
               lllite_w=None, cond_emb=None, lllite_strength=0.0):
    """Self/cross attention. `lora`, `ref_kv`, `ref_bias`, `record` are SnapRef-only and
    default to the plain path, which stays bit-identical (no extra op is emitted).

    ref_kv: (k, v) [1, S_ref, heads, head_dim] cached reference keys/values, already RoPE'd;
    they are prepended to this call's own keys. ref_bias: [S_ref + S] additive log-scale bias
    on the attention scores, the SnapRef `strength` / per-reference weights.

    `lllite_w` is THIS layer's slice of the stacked LLLite modules (target -> weights),
    handed in exactly like `lora`. When present, the *inputs* to the q/k/v projections are
    edited first — that is where the reference hooks (predict2.py:160-179), so q/k/v are
    projected from the conditioned hidden states rather than the raw ones.
    """
    ctx = x if context is None else context
    d = self.hidden // self.heads
    qd = self.hidden // self.heads
    if lllite_w is not None and cond_emb is not None:
      from maxdiffusion.models import anima_lllite_flax as _lllite
      q_in, k_in, v_in = _lllite.attention_inputs_w(
          lllite_w, x, cond_emb, lllite_strength, is_self=not self.cross, context=context)
    else:
      q_in, k_in, v_in = x, ctx, ctx
    q = self._proj(q_in, "to_q", lora, self.hidden).reshape(q_in.shape[0], q_in.shape[1], self.heads, qd)
    k = self._proj(k_in, "to_k", lora, self.hidden).reshape(k_in.shape[0], k_in.shape[1], self.heads, qd)
    v = self._proj(v_in, "to_v", lora, self.hidden).reshape(v_in.shape[0], v_in.shape[1], self.heads, qd)
    q = _rms(q, self.param("norm_q", nn.initializers.ones, (qd,)))
    k = _rms(k, self.param("norm_k", nn.initializers.ones, (qd,)))
    if not self.cross and cos is not None:
      cos = cos.astype(jnp.float32); sin = sin.astype(jnp.float32)
      q = q.astype(jnp.float32); k = k.astype(jnp.float32)
      q = q * cos[None, :, None, :] + _rotate_pairs(q) * sin[None, :, None, :]
      k = k * cos[None, :, None, :] + _rotate_pairs(k) * sin[None, :, None, :]
    if ref_kv is not None:
      k_r, v_r = ref_kv
      k_r = jnp.broadcast_to(k_r, (k.shape[0],) + k_r.shape[1:]).astype(k.dtype)
      v_r = jnp.broadcast_to(v_r, (v.shape[0],) + v_r.shape[1:]).astype(v.dtype)
      k = jnp.concatenate([k_r, k], axis=1)
      v = jnp.concatenate([v_r, v], axis=1)
    y = _attend(q, k, v, ref_bias=ref_bias, mask=mask)
    b, q_len, h, d = y.shape
    y = y.reshape(b, q_len, h * d)
    out = self._proj(y, "to_out", lora, self.hidden)
    if record:
      # The reference cache outlives every step of the denoise loop, so its dtype is paid
      # for the whole run: 28x4028x16x128x2 is 1.85 GB in fp32 and 0.92 GB in bf16. The
      # einsums above upcast to fp32 anyway, and these values were produced from bf16
      # parameters, so storing them narrow costs no precision the compute would have kept.
      return out, (k.astype(jnp.bfloat16), v.astype(jnp.bfloat16))
    return out

  def _proj(self, x, name, lora, out_features):
    """Dense projection plus an optional SnapRef LoRA delta: delta = (x @ A) @ B.

    A is (in_features, rank), B is (rank, out_features) — the adapter file stores torch's
    (rank, in) / (out, rank), transposed once at load time. `out_features` is explicit because
    cross-attention projects the context (context_dim) up to `hidden`.
    """
    y = nn.Dense(out_features, use_bias=False, name=name)(x)
    pair = None if lora is None else lora.get(name)
    if pair is not None:
      A, B = pair
      xf = x.astype(jnp.float32)
      y = y + (xf @ A.astype(jnp.float32)) @ B.astype(jnp.float32)
    return y


class _Block(nn.Module):
  hidden: int
  heads: int
  context_dim: int
  adaln_dim: int
  @nn.compact
  def __call__(self, x, embedded_timestep, temb, context, cos, sin, mask=None,
               lora=None, ref_kv=None, ref_bias=None, record=False,
               lllite_w=None, cond_emb=None, lllite_strength=0.0):
    lk = {} if lllite_w is None or cond_emb is None else {
        "lllite_w": lllite_w, "cond_emb": cond_emb,
        "lllite_strength": lllite_strength}
    h, gate1 = _AdaLN(self.hidden, self.adaln_dim, name="norm1")(x.astype(jnp.float32), embedded_timestep, temb, _sub(lora, "norm1"))
    # fp32 residual accumulation: bf16 activations in, fp32 adds out.
    attn1 = _Attention(self.hidden, self.heads, name="attn1")
    if record:
      y, kv = attn1(h, cos=cos, sin=sin, lora=_sub(lora, "attn1"), ref_kv=ref_kv,
                    ref_bias=ref_bias, record=True, **lk)
    else:
      y = attn1(h, cos=cos, sin=sin, lora=_sub(lora, "attn1"), ref_kv=ref_kv, ref_bias=ref_bias,
                **lk)
    x = x.astype(jnp.float32) + gate1 * y.astype(jnp.float32)
    h, gate2 = _AdaLN(self.hidden, self.adaln_dim, name="norm2")(x, embedded_timestep, temb, _sub(lora, "norm2"))
    x = x + gate2 * _Attention(self.hidden, self.heads, self.context_dim, cross=True, name="attn2")(
        h, context=context, mask=mask, lora=_sub(lora, "attn2"), **lk).astype(jnp.float32)
    h, gate3 = _AdaLN(self.hidden, self.adaln_dim, name="norm3")(x, embedded_timestep, temb, _sub(lora, "norm3"))
    if lk:
      # mlp_layer1 hooks the MLP input, the same way the reference's MLP patch does
      from maxdiffusion.models import anima_lllite_flax as _lllite
      h = _lllite.apply_module_params(lllite_w.get("mlp_layer1"), h, cond_emb,
                                      lllite_strength)
    h = _lora_dense(nn.Dense(self.hidden * 4, use_bias=False, name="ff_in"), h, _sub(lora, "ff_in"))
    h = nn.gelu(h, approximate=False)
    ff = _lora_dense(nn.Dense(self.hidden, use_bias=False, name="ff_out"), h, _sub(lora, "ff_out"))
    x = x.astype(jnp.float32) + gate3.astype(jnp.float32) * ff.astype(jnp.float32)
    return (x, kv) if record else x


def _sub(lora, key):
  """The LoRA sub-dict for one sublayer, or None."""
  return None if lora is None else lora.get(key)


def _lora_linear(dense, x, pair):
  """Dense plus a pre-sliced (A, B) delta pair — used by AdaLN and by ff_in/ff_out."""
  y = dense(x)
  if pair is not None:
    A, B = pair
    xf = x.astype(jnp.float32)
    y = y + (xf @ A.astype(jnp.float32)) @ B.astype(jnp.float32)
  return y


def _lora_dense(dense, x, lora):
  """Dense(ff_in/ff_out) plus a SnapRef LoRA delta: y = Dense(x) + (x @ A) @ B."""
  return _lora_linear(dense, x, None if lora is None else lora["self"])


class _ScannedBlock(nn.Module):
  """One transformer block, in the shape nn.scan needs.

  Returns (carry, output) — identical here except when `record` is set, where the output is
  the self-attention (k, v) of this layer, so the scan stacks them per layer (SnapRef's
  reference pass). Params get a leading axis of length `layers`; `lora`, `ref_kv` come in as
  scan *inputs* with the same leading axis, so no second copy of the weights is needed.
  """
  hidden: int
  heads: int
  context_dim: int
  adaln_dim: int
  record: bool = False
  @nn.compact
  def __call__(self, x, embedded_timestep, temb, context, cos, sin, mask, lora=None,
               ref_kv=None, ref_bias=None, lllite_w=None, cond_emb=None,
               lllite_strength=0.0):
    out = _Block(self.hidden, self.heads, self.context_dim, self.adaln_dim, name="b")(
        x, embedded_timestep, temb, context, cos, sin, mask,
        lora=lora, ref_kv=ref_kv, ref_bias=ref_bias, record=self.record,
        lllite_w=lllite_w, cond_emb=cond_emb, lllite_strength=lllite_strength)
    if self.record:
      out, kv = out
      return out, kv
    return out, out


def snapref_in_axes(tree):
  """nn.scan in_axes for a SnapRef extra argument: per-layer (axis 0) leaves, None if absent.

  The Anima blocks are scanned, so a per-layer LoRA / reference K/V can only ride through
  the loop as a scan *input* — this is what keeps the transformer weights to a single copy
  (no merged duplicate of the 4 GB param tree per stream).
  """
  if tree is None:
    return None
  return jax.tree_util.tree_map(lambda _x: 0, tree)


def layer_slice(tree, i):
  """One layer's entry of a stacked SnapRef extra argument (unrolled block path)."""
  if tree is None:
    return None
  return jax.tree_util.tree_map(lambda x: x[i], tree)


def cosmos_rope_from_positions(t_pos, h_pos, w_pos, head_dim, rope_scale=(1.0, 4.0, 4.0), dtype=jnp.float32):
  """cosmos_rope for explicit per-token positions instead of an arange grid.

  The SnapRef reference stream sits at its own temporal position (ref_t) and is centred on
  the target's token grid, which the `grid=` form of cosmos_rope cannot express.
  """
  dh = head_dim // 6 * 2
  dw = dh
  dt = head_dim - dh - dw

  def axis(positions, d, scale):
    theta = 10000.0 * scale ** (d / (d - 2))
    inv = 1.0 / (theta ** (jnp.arange(0, d, 2, dtype=jnp.float32) / d))
    return positions.astype(jnp.float32)[:, None] * inv[None, :]

  ft = axis(t_pos, dt, rope_scale[0])
  fh = axis(h_pos, dh, rope_scale[1])
  fw = axis(w_pos, dw, rope_scale[2])
  f = jnp.concatenate([ft, fh, fw], axis=-1)
  e = jnp.concatenate([f, f], axis=-1)
  return jnp.cos(e).astype(dtype), jnp.sin(e).astype(dtype)


def _nearest_resize_mask(mask, h, w):
  """Nearest-neighbour resize of the padding mask onto the latent grid.

  Mirrors the reference pipeline, which resizes the image-resolution mask with
  F.interpolate(mode="nearest") rather than subsampling it, so any input size is
  valid. The previous strided-subsample approach required the image dimensions to
  be exact multiples of the latent grid and raised AssertionError otherwise (hit
  in practice with a 1108x956 request).
  """
  ph, pw = mask.shape[-2:]
  ih = jnp.clip((jnp.arange(h) * ph / h).astype(jnp.int32), 0, ph - 1)
  iw = jnp.clip((jnp.arange(w) * pw / w).astype(jnp.int32), 0, pw - 1)
  return mask[:, :, ih][:, :, :, iw]


class FlaxAnimaCosmosTransformer(nn.Module):
  in_channels: int = 16
  out_channels: int = 16
  heads: int = 16
  head_dim: int = 128
  layers: int = 28
  context_dim: int = 1024
  adaln_dim: int = 256
  patch_size: Tuple[int, int, int] = (1, 2, 2)
  rope_scale: Tuple[float, float, float] = (1.0, 4.0, 4.0)
  active_layers: Optional[int] = None
  scan_blocks: bool = True  # lax.scan over blocks: one compiled body, not 28
  diag_sync: bool = False  # diagnostic only: block_until_ready per stage (destroys perf)
  record_kv: bool = False  # SnapRef reference pass: return every layer's self-attention (k, v)
  return_final_feat: bool = False  # pixel head: also return the pre-proj_out features
  @nn.compact
  def __call__(self, hidden_states, timestep, encoder_hidden_states, attention_mask=None,
               padding_mask=None, rope_override=None, t_embed_add=None, lora=None,
               ref_kv=None, ref_bias=None,
               lllite_w=None, cond_emb=None, lllite_strength=0.0):
    b, c, t, h, w = hidden_states.shape
    if padding_mask is None:
      padding_mask = jnp.zeros((b, 1, h, w), dtype=hidden_states.dtype)
    if padding_mask.ndim == 3:
      padding_mask = padding_mask[:, None, :, :]
    # Reference takes the image-resolution mask and nearest-resizes it to the
    # latent grid before concatenating (transformer_cosmos.py). Accept either.
    if padding_mask.shape[-2:] != (h, w):
      padding_mask = _nearest_resize_mask(padding_mask, h, w)
    padding_channel = jnp.repeat(padding_mask[:, :, None, :, :], t, axis=2)
    x = jnp.concatenate([hidden_states, padding_channel], axis=1)
    tokens = cosmos_patchify(x, self.patch_size)
    hidden = self.heads * self.head_dim
    x = nn.Dense(hidden, use_bias=False, name="patch_embed", dtype=jnp.float32, param_dtype=jnp.bfloat16)(tokens)
    x = x.astype(jnp.float32)
    half = hidden // 2
    # time_proj: flip_sin_to_cos=True, downscale_freq_shift=0.0 -> exponent / half, concat [cos, sin]
    freqs = jnp.exp(-jnp.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / half)
    tfeat = timestep.astype(jnp.float32)[:, None] * freqs[None, :]
    tproj = jnp.concatenate([jnp.cos(tfeat), jnp.sin(tfeat)], axis=-1).astype(jnp.float32)
    # Stream 1: t_embedder(tproj) = linear_1 -> silu -> linear_2(3*hidden); added in every AdaLN
    temb = nn.Dense(hidden, use_bias=False, name="time_embed_linear_1", dtype=jnp.float32, param_dtype=jnp.float32)(tproj)
    temb = nn.silu(temb)
    temb = nn.Dense(3 * hidden, use_bias=False, name="time_embed_linear_2", dtype=jnp.float32, param_dtype=jnp.float32)(temb)
    # Stream 2: embedded_timestep = RMS(tproj); flows through each AdaLN's own MLP
    embedded_timestep = _rms(tproj, self.param("time_embed_norm", nn.initializers.ones, (hidden,)))
    if t_embed_add is not None:
      # SnapRef `mode` (cs / char): a learned offset on the thin timestep stream, added where
      # the ComfyUI node adds adapter.mode_embed to t_emb after t_embedding_norm. This port
      # has no temporal axis in tproj (shape (b, hidden)), so the offset is 1-D per batch.
      embedded_timestep = embedded_timestep + t_embed_add.astype(jnp.float32)[None, :]
    grid = (t // self.patch_size[0], h // self.patch_size[1], w // self.patch_size[2])
    cos, sin = cosmos_rope(x.shape[1], self.head_dim, jnp.float32, self.rope_scale, grid)
    if rope_override is not None:
      # SnapRef reference pass: the reference sits at its own temporal position (ref_t) and
      # centred in the target's token grid, so cos/sin cannot come from the default grid.
      cos, sin = rope_override
    if self.scan_blocks:
      # One block body compiled once and looped, instead of 28 unrolled
      # subgraphs. This is what keeps host compile memory bounded.
      # LLLite rides this loop the same way SnapRef's LoRA does: its per-layer module
      # weights ride as a scan input with a leading layer axis, so no block is unrolled
      # and only one copy of the weights exists.
      n = self.layers if self.active_layers is None else self.active_layers
      ScanBlock = nn.scan(
          _ScannedBlock,
          variable_axes={"params": 0},
          split_rngs={"params": False},
          length=n,
          in_axes=(_scan_broadcast,) * 6 + (snapref_in_axes(lora), snapref_in_axes(ref_kv),
                                            _scan_broadcast,
                                            snapref_in_axes(lllite_w), _scan_broadcast,
                                            _scan_broadcast),
      )
      x, kv = ScanBlock(hidden, self.heads, self.context_dim, self.adaln_dim,
                        record=self.record_kv, name="scan")(
          x, embedded_timestep, temb, encoder_hidden_states, cos, sin, attention_mask,
          lora, ref_kv, ref_bias,
          lllite_w, cond_emb, lllite_strength)
      x = x.astype(jnp.float32)
    else:
      kv = None
      for i in range(self.layers):
        if self.active_layers is not None and i >= self.active_layers:
          break
        x = _Block(hidden, self.heads, self.context_dim, self.adaln_dim, name=f"transformer_blocks_{i}")(
            x, embedded_timestep, temb, encoder_hidden_states, cos, sin, attention_mask,
            lora=layer_slice(lora, i), ref_kv=layer_slice(ref_kv, i), ref_bias=ref_bias,
            record=self.record_kv,
            lllite_w=layer_slice(lllite_w, i), cond_emb=cond_emb,
            lllite_strength=lllite_strength)
        if self.record_kv:
          x, kv = x
        x = x.astype(jnp.float32)
        if self.diag_sync:
          try:
            x.block_until_ready()
          except Exception:
            pass
    # norm_out (CosmosAdaLayerNorm): silu -> lin1 -> lin2(2*hidden), + temb[..., :2h], chunk2
    y = nn.silu(embedded_timestep)
    y = nn.Dense(self.adaln_dim, use_bias=False, name="norm_out_linear_1", dtype=jnp.float32, param_dtype=jnp.float32)(y)
    y = nn.Dense(2 * hidden, use_bias=False, name="norm_out_linear_2", dtype=jnp.float32, param_dtype=jnp.float32)(y)
    y = y + temb[:, : 2 * hidden]
    shift, scale = jnp.split(y, 2, axis=-1)
    y = nn.LayerNorm(use_scale=False, use_bias=False, epsilon=1e-6)(x.astype(jnp.float32))
    y = y * (1 + scale[:, None, :]) + shift[:, None, :]
    # The pixel head reads exactly this tensor (the input of final_layer.linear). Keep the
    # reference before proj_out so the tap costs no extra forward.
    feat = y if self.return_final_feat else None
    y = nn.Dense(self.out_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2], use_bias=False, name="proj_out", dtype=jnp.float32, param_dtype=jnp.float32)(y)
    out = cosmos_unpatchify(y, self.out_channels, (t, h, w), self.patch_size)
    if self.return_final_feat:
      return (out, kv, feat) if self.record_kv else (out, feat)
    return (out, kv) if self.record_kv else out


def _transpose_weight(value):
  return value.T if value.ndim == 2 else value


def stack_block_params(converted, num_layers):
  """Fold per-block unrolled params into the nn.scan layout.

  ('transformer_blocks_i', *rest) for i in 0..N-1  ->  ('scan', 'b', *rest)
  with a leading axis of length N. Leaves non-block entries untouched.
  """
  out = {}
  block_keys = None
  for i in range(num_layers):
    prefix = f"transformer_blocks_{i}"
    for k, v in converted.items():
      if k[0] != prefix:
        continue
      rest = k[1:]
      if block_keys is None:
        block_keys = set()
      block_keys.add(rest)
      out.setdefault(("scan", "b") + rest, []).append((i, v))
  if block_keys is None:
    raise ValueError("stack_block_params: no per-block params found")
  stacked = {}
  for k, vals in out.items():
    vals.sort(key=lambda t: t[0])
    if len(vals) != num_layers:
      raise ValueError(f"{k}: expected {num_layers} layers, got {len(vals)}")
    stacked[k] = jnp.stack([v for _, v in vals], axis=0)
  for k, v in converted.items():
    if k[0].startswith("transformer_blocks_"):
      continue
    stacked[k] = v
  return stacked


def unstack_block_params(params, num_layers):
  """Inverse of stack_block_params: ('scan','b',*rest) -> ('transformer_blocks_i', *rest).

  A generic utility for moving a stacked param tree back to the unrolled layout, e.g. to
  run the per-layer block loop for debugging or per-block inspection. LLLite does NOT need
  it: its weights ride the scan as a per-layer input (see stack_lllite_weights).
  """
  from flax.traverse_util import flatten_dict, unflatten_dict
  try:
    flat = flatten_dict(params)
  except (TypeError, ValueError):
    flat = dict(params)

  out = {}
  seen_scan = False
  for key, value in flat.items():
    if len(key) >= 2 and key[0] == "scan" and key[1] == "b":
      seen_scan = True
      rest = tuple(key[2:])
      n = int(value.shape[0])
      if n != num_layers:
        raise ValueError(f"unstack_block_params: {key} has {n} layers, expected {num_layers}")
      for i in range(num_layers):
        out[(f"transformer_blocks_{i}",) + rest] = value[i]
    else:
      out[key] = value
  if not seen_scan:
    raise ValueError("unstack_block_params: no ('scan','b',...) leaves found; params are "
                     "already per-block or in an unexpected layout")
  return unflatten_dict(out)


def _aesthetic_get(available, name):
  key = f"model.diffusion_model.{name}"
  if key in available:
    return key
  # Single-file ComfyUI checkpoints (circlestone-labs/Anima split_files/diffusion_models/
  # *.safetensors) use the `net.` prefix for the same tensors. Accept both so either source
  # works; the aesthetic-named diffusers layout is still tried first.
  alt = f"net.{name}"
  if alt in available:
    return alt
  raise KeyError(f"Missing Anima aesthetic key: {key}")


def convert_anima_aesthetic_weights(safetensors_path, flax_params, dtype=jnp.bfloat16, num_layers=28, stacked=True):
  """Convert official single-file Anima-Aesthetic transformer weights.

  When `stacked` is True the per-block weights are folded into the nn.scan
  layout ('scan','b',*rest) with a leading axis of length num_layers.
  """
  from safetensors import safe_open
  flat = flatten_dict(flax_params)
  converted = {}
  block = {}  # rest -> {layer_index: value}
  def block_put(rest, i, value):
    if tuple(value.shape) != tuple(flat[("scan", "b") + rest].shape[1:]):
      raise ValueError(f"Shape mismatch block {i} {rest}: {value.shape} vs {flat[('scan','b')+rest].shape[1:]}")
    block.setdefault(rest, {})[i] = value
  with safe_open(safetensors_path, framework="pt", device="cpu") as tensors:
    available = set(tensors.keys())
    consumed = set()
    def put(dst, src, tr=True):
      src = _aesthetic_get(available, src)
      value = tensors.get_tensor(src).float().numpy()
      value = value.T if tr and value.ndim == 2 else value
      value = jnp.asarray(value, dtype=dtype)
      if tuple(value.shape) != tuple(flat[dst].shape):
        raise ValueError(f"Shape mismatch {src}: {value.shape} != {dst}: {flat[dst].shape}")
      converted[dst] = value; consumed.add(src)
    print("[aesthetic] core embeddings", flush=True)
    put(("patch_embed", "kernel"), "x_embedder.proj.1.weight")
    put(("time_embed_linear_1", "kernel"), "t_embedder.1.linear_1.weight")
    put(("time_embed_linear_2", "kernel"), "t_embedder.1.linear_2.weight")
    put(("time_embed_norm",), "t_embedding_norm.weight", False)
    put(("norm_out_linear_1", "kernel"), "final_layer.adaln_modulation.1.weight")
    put(("norm_out_linear_2", "kernel"), "final_layer.adaln_modulation.2.weight")
    put(("proj_out", "kernel"), "final_layer.linear.weight")
    for i in range(num_layers):
      print(f"[aesthetic] transformer block {i+1}/{num_layers}", flush=True)
      s=f"blocks.{i}"
      for norm, source in (("norm1","self_attn"),("norm2","cross_attn"),("norm3","mlp")):
        for lin in ("linear_1", "linear_2"):
          src = _aesthetic_get(available, f"{s}.adaln_modulation_{source}.{lin[-1]}.weight")
          v = jnp.asarray(tensors.get_tensor(src).float().numpy().T, dtype=dtype)
          block_put((norm, lin, "kernel"), i, v); consumed.add(src)
      for attn, source in (("attn1","self_attn"),("attn2","cross_attn")):
        for proj, dst_proj in (("q_proj","to_q"),("k_proj","to_k"),("v_proj","to_v")):
          src = _aesthetic_get(available, f"{s}.{source}.{proj}.weight")
          v = jnp.asarray(tensors.get_tensor(src).float().numpy().T, dtype=dtype)
          block_put((attn, dst_proj, "kernel"), i, v); consumed.add(src)
        src = _aesthetic_get(available, f"{s}.{source}.output_proj.weight")
        v = jnp.asarray(tensors.get_tensor(src).float().numpy().T, dtype=dtype)
        block_put((attn, "to_out", "kernel"), i, v); consumed.add(src)
        for nrm in ("q_norm", "k_norm"):
          src = _aesthetic_get(available, f"{s}.{source}.{nrm}.weight")
          v = jnp.asarray(tensors.get_tensor(src).float().numpy(), dtype=dtype)
          block_put((attn, "norm_q" if nrm == "q_norm" else "norm_k"), i, v); consumed.add(src)
      for dst_name, src_name in (("ff_in", "layer1"), ("ff_out", "layer2")):
        src = _aesthetic_get(available, f"{s}.mlp.{src_name}.weight")
        v = jnp.asarray(tensors.get_tensor(src).float().numpy().T, dtype=dtype)
        block_put((dst_name, "kernel"), i, v); consumed.add(src)
    for rest, per_layer in block.items():
      missing = [i for i in range(num_layers) if i not in per_layer]
      if missing:
        raise ValueError(f"block param {rest} missing layers {missing[:5]}")
      st = jnp.stack([per_layer[i] for i in range(num_layers)], axis=0)
      dst = ("scan", "b") + rest
      if tuple(st.shape) != tuple(flat[dst].shape):
        raise ValueError(f"Stacked shape mismatch {rest}: {st.shape} != {flat[dst].shape}")
      converted[dst] = st
    extras = set(tensors.keys()) - consumed
    if extras:
      # The LLM adapter is validated by its separate converter.
      all_extras = {x for x in extras if x != "__metadata__"
                    and not x.startswith(("model.diffusion_model.llm_adapter.", "net.llm_adapter."))}
      if all_extras:
        raise ValueError(f"Unconsumed aesthetic transformer keys: {sorted(all_extras)[:10]}")
  return unflatten_dict(converted)

def convert_anima_cosmos_weights(safetensors_path, flax_params, dtype=jnp.bfloat16, num_layers=28, strict=True, stacked=True, low_memory=False):
  """Strictly map Diffusers Cosmos/Anima names to this Flax module.

  When `stacked` is True the per-block weights are folded into the nn.scan
  layout ('scan','b',*rest) with a leading axis of length num_layers.

  `low_memory` fills preallocated numpy buffers in place and converts to jnp only
  once at the end, instead of holding a per-layer dict and the stacked result at
  the same time. Measured peak for a 28-layer bf16 model: ~12GB -> ~8GB, which is
  the difference between fitting and being OOM-killed on a 13GB CPU host. The
  mapping and results are identical; the default path is unchanged.
  """
  import numpy as np
  from safetensors import safe_open
  flat = flatten_dict(flax_params)
  converted = {}
  block = {}  # rest -> {layer_index: value}   (default path only)
  if low_memory:
    scan_rests = [k[2:] for k in flat if k[0] == "scan"]
    np_dtype = jnp.dtype(dtype)
    bufs = {r: np.zeros((num_layers,) + tuple(flat[("scan", "b") + r].shape[1:]),
                        dtype=np_dtype) for r in scan_rests}
    filled = {r: 0 for r in scan_rests}
  def block_put(rest, i, value):
    if tuple(value.shape) != tuple(flat[("scan", "b") + rest].shape[1:]):
      raise ValueError(f"Shape mismatch block {i} {rest}: {value.shape} vs {flat[('scan','b')+rest].shape[1:]}")
    if low_memory:
      bufs[rest][i] = value
      filled[rest] += 1
    else:
      block.setdefault(rest, {})[i] = value
  with safe_open(safetensors_path, framework="pt", device="cpu") as tensors:
    available = set(tensors.keys())
    consumed = set()
    def put(dst, src):
      if src not in available:
        raise KeyError(f"Missing transformer weight: {src}")
      value = jnp.asarray(_transpose_weight(tensors.get_tensor(src).float().numpy()), dtype=dtype)
      if tuple(value.shape) != tuple(flat[dst].shape):
        raise ValueError(f"Shape mismatch {src}: {value.shape} != {dst}: {flat[dst].shape}")
      converted[dst] = value
      consumed.add(src)
    def bput(rest, src):
      if src not in available:
        raise KeyError(f"Missing transformer weight: {src}")
      raw = _transpose_weight(tensors.get_tensor(src).float().numpy())
      if low_memory:
        block_put(rest, i, np.asarray(raw, dtype=np_dtype))
      else:
        block_put(rest, i, jnp.asarray(raw, dtype=dtype))
      consumed.add(src)
    put(("patch_embed", "kernel"), "patch_embed.proj.weight")
    put(("time_embed_linear_1", "kernel"), "time_embed.t_embedder.linear_1.weight")
    put(("time_embed_linear_2", "kernel"), "time_embed.t_embedder.linear_2.weight")
    put(("time_embed_norm",), "time_embed.norm.weight")
    put(("norm_out_linear_1", "kernel"), "norm_out.linear_1.weight")
    put(("norm_out_linear_2", "kernel"), "norm_out.linear_2.weight")
    put(("proj_out", "kernel"), "proj_out.weight")
    for i in range(num_layers):
      s = f"transformer_blocks.{i}"
      for norm in ("norm1", "norm2", "norm3"):
        bput((norm, "linear_1", "kernel"), f"{s}.{norm}.linear_1.weight")
        bput((norm, "linear_2", "kernel"), f"{s}.{norm}.linear_2.weight")
      for attn in ("attn1", "attn2"):
        for proj in ("to_q", "to_k", "to_v"):
          bput((attn, proj, "kernel"), f"{s}.{attn}.{proj}.weight")
        bput((attn, "to_out", "kernel"), f"{s}.{attn}.to_out.0.weight")
        bput((attn, "norm_q"), f"{s}.{attn}.norm_q.weight")
        bput((attn, "norm_k"), f"{s}.{attn}.norm_k.weight")
      bput(("ff_in", "kernel"), f"{s}.ff.net.0.proj.weight")
      bput(("ff_out", "kernel"), f"{s}.ff.net.2.weight")
    if low_memory:
      # convert one stacked buffer at a time and drop it immediately, so the
      # numpy and jnp copies never all coexist
      for r in scan_rests:
        if filled[r] != num_layers:
          raise ValueError(f"block param {r} filled {filled[r]}/{num_layers} layers")
        dst = ("scan", "b") + r
        st = jnp.asarray(bufs.pop(r))
        if tuple(st.shape) != tuple(flat[dst].shape):
          raise ValueError(f"Stacked shape mismatch {r}: {st.shape} != {flat[dst].shape}")
        converted[dst] = st
    else:
      for rest, per_layer in block.items():
        missing = [i for i in range(num_layers) if i not in per_layer]
        if missing:
          raise ValueError(f"block param {rest} missing layers {missing[:5]}")
        st = jnp.stack([per_layer[i] for i in range(num_layers)], axis=0)
        dst = ("scan", "b") + rest
        if tuple(st.shape) != tuple(flat[dst].shape):
          raise ValueError(f"Stacked shape mismatch {rest}: {st.shape} != {flat[dst].shape}")
        converted[dst] = st
    extras = available - consumed
    if strict and extras:
      raise ValueError(f"Unconsumed official transformer keys: {sorted(extras)[:10]}")
  return unflatten_dict(converted)
