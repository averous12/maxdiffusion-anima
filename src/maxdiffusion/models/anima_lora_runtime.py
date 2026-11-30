"""Runtime (unmerged) LoRA deltas for the Anima-Cosmos transformer.

`anima_lora_flax` merges a LoRA into the parameter tree, which is right for a global
style: one merge, one set of weights, every branch sees it.  That is also why a merged
LoRA cannot be per-region -- there is one parameter tree, and a second one costs another
3.9 GB.  This module is the other half: it loads the same files into the *runtime* tree
the transformer already accepts through `lora=`, so a delta can be applied per forward
pass (per denoise step, per regional branch) with no second copy of the weights.

Layout matches the SnapRef adapter tree exactly, because `_ScannedBlock` already carries
`lora` through `nn.scan` as a per-layer input:

    {"attn1": {"to_q": (A, B), ...},          # A: (layers, in, rank)  B: (layers, rank, out)
     "attn2": {"to_k": (A, B), ...},
     "norm1": {"linear_1": (A, B), ...},      # AdaLN modulations
     "ff_in":  {"self": (A, B)},
     "ff_out": {"self": (A, B)}}

Every target in `anima_lora_flax.LORA_SUFFIX_TO_LINEN` is supported, including the six
AdaLN modulations per layer.  That matters: a real Anima LoRA (verified against
anima-aesthetic-v1.0-lora-adaptive) carries all 16 modules per layer, so a runtime path
that only handled attention + MLP would silently drop 37% of the delta and still look
like it worked.

MEMORY
------
Deltas are stored in bf16, matching the transformer parameters.  A fully-populated
28-layer tree is ~137 MB, so it is a real cost that has to be managed rather than
ignored:

* trees are cached by content key, so regions that name the same LoRA share one object
  (three regions, two LoRAs -> two trees, not three);
* `harmonize` gives a request's trees one identical shape (max rank per target, zero
  padded), which keeps XLA to a single executable instead of one compile per rank.
  The padded width is the WIDEST single region's rank, never the sum across regions:
  regions each apply only their own tree, so their ranks must not add up. The cap is
  256 per-target rank (ANIMA_REGIONAL_LORA_MAX_RANK), which covers two stacked
  adaptive-rank files (combined rank 192 on one projection, measured on v5e1).
* `LOraCache` keeps the authoritative copy on host RAM and device_put()s a tree only
  while a region that uses it is active, mirroring the SnapRef reference bank -- a
  region's window opens and closes once, so this is one transfer per activation, not
  one per step.

`tree_bytes()` exists so the budget can be asserted in a test instead of guessed at.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from maxdiffusion.models.anima_lora_flax import (
  LORA_SUFFIX_TO_LINEN,
  _COMFY_RE,
  _DIFFUSERS_RE,
  _LLM_ADAPTER,
  _suffix_from_diffusers_module,
)
import re

# Targets an LLM/ComfyUI LoRA can carry that this transformer forward cannot use.
_UNSUPPORTED_PREFIXES = ("final_layer.", "time_embed", "norm_out", "x_embedder",
                         "t_embedder", "proj_out", "llm_adapter")
# Any non-block module in a diffusers/PEFT LoRA: diffusion_model.<module>.(lora_A|lora_B|alpha)
_EXTRA_RE = re.compile(r"^diffusion_model\.(.+?)\.(lora_A|lora_B|alpha)(\.weight)?$")
# Text-encoder LoRA keys (`lora_te`, `lora_te1`, `lora_te_layers`, `..._text_model_encoder`)
_TE_RE = re.compile(r"(?:^|\.)lora_te1?(?:_|$)|text_model_encoder")

DEFAULT_MAX_RANK = 256


class RuntimeLoraError(RuntimeError):
  """Raised for a LoRA this path cannot express, instead of dropping it silently."""


def _dtype():
  import jax.numpy as jnp
  return jnp.bfloat16


def _index(handle):
  """Read a LoRA's key layout without materialising every tensor.

  Returns ({linen_path: {layer: {"down": key, "up": key, "alpha": float|None}}},
           format, unsupported_modules)
  """
  slots = {}
  formats = set()
  unsupported = set()
  for key in handle.keys():
    if key.startswith(_LLM_ADAPTER):
      continue
    m = _COMFY_RE.match(key)
    if m:
      layer, suffix, kind = int(m.group(1)), m.group(2), m.group(3)
      formats.add("comfyui")
    else:
      m = _DIFFUSERS_RE.match(key)
      if not m:
        # Targets outside the scanned block (final_layer, t_embedder, x_embedder). The
        # weight-merge path does not apply these either, so dropping them keeps the two
        # paths in parity -- but they are reported, because a silent drop is how a LoRA
        # ends up "mostly applied".
        m2 = _EXTRA_RE.match(key)
        if m2:
          unsupported.add(m2.group(1))
        continue
      layer, suffix, kind = int(m.group(1)), _suffix_from_diffusers_module(m.group(2)), m.group(3)
      formats.add("diffusers")
    if suffix not in LORA_SUFFIX_TO_LINEN:
      # Text-encoder LoRAs (`lora_te_...`, `lora_te1_...`, `lora_te1_text_model_...`,
      # `lora_te_layers_...`) act on the conditioning stream, not the transformer. They
      # have no home here, but naming them is what tells the operator "wrong stage"
      # instead of "unknown file".
      if _TE_RE.search(key):
        unsupported.add("text encoder (" + key.rsplit(".", 2)[0][:16] + "…)")
        continue
      unsupported.add(suffix)
      continue
    path = LORA_SUFFIX_TO_LINEN[suffix]
    slot = slots.setdefault(path, {}).setdefault(
        layer, {"down": None, "up": None, "alpha": None})
    if kind in ("lora_down", "lora_A"):
      slot["down"] = key
    elif kind in ("lora_up", "lora_B"):
      slot["up"] = key
    else:
      slot["alpha"] = float(np.asarray(handle.get_tensor(key)).reshape(-1)[0])
  return slots, (formats.pop() if len(formats) == 1 else "mixed" if formats else "unknown"), \
      sorted(unsupported)


def load_tree(path, num_layers=28, scale=1.0, dtype=None):
  """Load one LoRA file into a runtime tree, stacked per layer.

  Raises RuntimeLoraError when a module is present but incomplete (a half-loaded LoRA
  is the failure mode that still produces an image).
  """
  import jax.numpy as jnp
  from safetensors import safe_open

  dtype = dtype or _dtype()
  if not os.path.isfile(path):
    raise RuntimeLoraError(f"LoRA not found: {path}")
  with safe_open(path, framework="np") as handle:
    slots, fmt, unsupported = _index(handle)
    if not slots:
      raise RuntimeLoraError(
          f"{os.path.basename(path)} has no transformer targets this path can use "
          f"(format {fmt}); unsupported keys: {', '.join(unsupported[:4]) or 'none'}")
    tree = {}
    report = {"format": fmt, "unsupported": unsupported, "layers": 0, "targets": 0,
              "rank_max": 0, "rank_min": None}
    for linen_path, per_layer in slots.items():
      missing = sorted(set(per_layer) - {i for i, s in per_layer.items()
                                         if s["down"] and s["up"]})
      incomplete = sorted(i for i, s in per_layer.items() if not (s["down"] and s["up"]))
      if incomplete:
        raise RuntimeLoraError(
            f"{os.path.basename(path)} {'.'.join(linen_path)}: incomplete layer(s) "
            f"{incomplete[:5]} (lora_down without lora_up)")
      present = sorted(per_layer)
      if len(present) != num_layers:
        missing_layers = sorted(set(range(num_layers)) - set(present))
        if len(present) < num_layers:
          raise RuntimeLoraError(
              f"{os.path.basename(path)} {'.'.join(linen_path)}: {len(present)} layers, "
              f"expected {num_layers} (missing {missing_layers[:5]})")
      report["layers"] = max(report["layers"], len(present))
      As, Bs, ranks = [], [], []
      for i in range(num_layers):
        slot = per_layer[i]
        down = np.asarray(handle.get_tensor(slot["down"]), dtype=np.float32)
        up = np.asarray(handle.get_tensor(slot["up"]), dtype=np.float32)
        rank = down.shape[0]
        alpha = slot["alpha"] if slot["alpha"] is not None else float(rank)
        # torch (rank, in) / (out, rank) -> flax (in, rank) / (rank, out)
        As.append(down.T * (alpha / rank) * float(scale))
        Bs.append(up.T)
        ranks.append(rank)
        report["rank_max"] = max(report["rank_max"], rank)
        report["rank_min"] = rank if report["rank_min"] is None else min(report["rank_min"], rank)
      # "Adaptive rank" is per-module AND per-layer: the same module carries rank 12 in
      # block 0 and rank 16 in block 1 in a real file. The blocks are scanned, so every
      # layer must present one shape -- pad the short ranks with zeros, which is exactly
      # a no-op delta for the padding columns.
      width = max(ranks)
      for n, (A_i, B_i, r) in enumerate(zip(As, Bs, ranks)):
        if r < width:
          As[n] = np.concatenate(
              [A_i, np.zeros((A_i.shape[0], width - r), dtype=A_i.dtype)], axis=1)
          Bs[n] = np.concatenate(
              [B_i, np.zeros((width - r, B_i.shape[1]), dtype=B_i.dtype)], axis=0)
      A = jnp.asarray(np.stack(As), dtype=dtype)
      B = jnp.asarray(np.stack(Bs), dtype=dtype)
      if len(linen_path) == 1:
        tree.setdefault(linen_path[0], {})["self"] = (A, B)
      else:
        tree.setdefault(linen_path[0], {})[linen_path[1]] = (A, B)
      report["targets"] += 1
  return tree, report


def tree_bytes(tree):
  """Resident bytes of a tree, ignoring object overhead."""
  import jax
  if tree is None:
    return 0
  return int(sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(tree)))


def _cat(a, b, axis):
  """Concatenate on whichever side of the host/device boundary these arrays live."""
  if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
    return np.concatenate([a, b], axis=axis)
  import jax.numpy as jnp
  dt = jnp.result_type(a, b)
  return jnp.concatenate([a.astype(dt), b.astype(dt)], axis=axis)


def combine(a, b):
  """Sum two trees exactly, by concatenating their ranks (no weights are copied twice).

  (x@A1)@B1 + (x@A2)@B2 == (x@[A1 A2])@[B1; B2], so the sum of two low-rank deltas is
  another low-rank delta of rank r1+r2.  Cheap, exact, and keeps one parameter tree.
  """
  import jax.numpy as jnp
  if a is None:
    return b
  if b is None:
    return a
  out = {}
  for outer in sorted(set(a) | set(b)):
    sa, sb = a.get(outer), b.get(outer)
    if sa is None:
      out[outer] = dict(sb)
      continue
    if sb is None:
      out[outer] = dict(sa)
      continue
    inner = {}
    for name in sorted(set(sa) | set(sb)):
      pa, pb = sa.get(name), sb.get(name)
      if pa is None:
        inner[name] = pb
      elif pb is None:
        inner[name] = pa
      else:
        A1, B1 = pa
        A2, B2 = pb
        # Rank concatenation needs one dtype; both sides are bf16 in practice.
        inner[name] = (_cat(A1, A2, axis=-1), _cat(B1, B2, axis=-2))
    out[outer] = inner
  return out


def shape_key(tree):
  """A hashable description of a tree's pytree structure (outer/name -> shapes)."""
  import jax
  if tree is None:
    return None
  leaves, treedef = jax.tree_util.tree_flatten(tree)
  return (str(treedef), tuple((tuple(x.shape), str(x.dtype)) for x in leaves))


def harmonize(trees, max_rank=DEFAULT_MAX_RANK):
  """Give the real trees in a list one identical structure, zero-padding ranks.

  Two regions that name different LoRAs otherwise hand `_transformer_forward` two
  different pytrees, and XLA compiles an executable per structure -- at 1024 px x batch 4
  that is the kind of silent cost that shows up as "the first step after a region opens
  takes 40 s".  Padding to the widest rank keeps one executable for the whole request.

  A `None` entry (a region with no LoRA of its own) stays `None`: it keeps the plain
  forward instead of paying for a full zero tree, at the cost of one extra compiled
  signature.  Memory wins that trade at batch 4.
  """
  import jax
  import jax.numpy as jnp
  trees = list(trees)
  live = [t for t in trees if t]
  if not live:
    return trees
  # Host trees stay host trees: harmonizing must not silently move 370 MB to the device
  # before the region that needs it is even active.
  xnp = np if isinstance(jax.tree_util.tree_leaves(live[0])[0], np.ndarray) else jnp
  outer_names = sorted({o for t in live for o in t})
  plan = {}
  for outer in outer_names:
    inner_names = sorted({n for t in live for n in (t.get(outer) or {})})
    for name in inner_names:
      pairs = [t[outer][name] for t in live if (t.get(outer) or {}).get(name)]
      # The widest SINGLE tree, not the sum: each region applies only its own delta, so
      # two regions with rank 160 each never need a 320-wide executable. Summing them
      # made four regions of real LoRAs trip the cap at 480 even though any one of them
      # is 160. The pad only has to reach the biggest tree any region will hand over.
      rank = max(int(A.shape[-1]) for A, _B in pairs)
      if rank > max_rank:
        raise RuntimeLoraError(
            f"regional LoRAs need rank {rank} on {outer}.{name} together, over the "
            f"{max_rank} cap (ANIMA_REGIONAL_LORA_MAX_RANK); use fewer LoRAs or lower "
            f"their ranks")
      A0, B0 = pairs[0]
      plan[(outer, name)] = (tuple(A0.shape[:-1]), tuple(B0.shape[:-2]) + (B0.shape[-1],),
                             rank, A0.dtype)
  out = []
  for tree in trees:
    if not tree:
      out.append(tree)          # None stays None: the plain forward, no zero tree
      continue
    built = {}
    for outer in outer_names:
      inner = {}
      for name in [n for (o, n) in plan if o == outer]:
        a_shape, b_shape, rank, dt = plan[(outer, name)]
        have = (tree or {}).get(outer, {}).get(name)
        if have is None:
          A = xnp.zeros(a_shape + (rank,), dtype=dt)
          B = xnp.zeros(b_shape[:-1] + (rank,) + b_shape[-1:], dtype=dt)
        else:
          A, B = have
          pad = rank - int(A.shape[-1])
          if pad:
            A = xnp.concatenate([A, xnp.zeros(A.shape[:-1] + (pad,), dtype=A.dtype)], axis=-1)
            B = xnp.concatenate([B, xnp.zeros(B.shape[:-2] + (pad,) + B.shape[-1:],
                                              dtype=B.dtype)], axis=-2)
        inner[name] = (A, B)
      built[outer] = inner
    out.append(built)
  return out


class LoraTreeCache:
  """Load trees once, keep the authoritative copy on host RAM, hand out device copies.

  Mirrors the SnapRef reference bank: `prepare` loads + caches on host, `attach` returns
  a device tree (put once), `release` drops the device copy when the last region using it
  closes.  Regions without a LoRA get None and keep the old code path.
  """

  def __init__(self, max_device=None, offload=None, num_layers=28):
    self._host = {}
    self._device = {}
    self._reports = {}
    self._lock = threading.Lock()
    self.num_layers = int(num_layers)
    self.max_device = int(max_device if max_device is not None else
                          os.environ.get("ANIMA_LORA_TREE_CACHE", "6"))
    if offload is None:
      offload = os.environ.get("ANIMA_LORA_OFFLOAD", "1") not in ("0", "false", "False")
    self.offload = bool(offload)
    self.stats = {"loads": 0, "hits": 0, "puts": 0, "bytes": 0}

  @staticmethod
  def key(specs):
    """Content key for a spec list: identical specs share one tree."""
    if not specs:
      return None
    parts = []
    for path, scale in specs:
      try:
        st = os.stat(path)
        stamp = (int(st.st_mtime), int(st.st_size))
      except OSError:
        stamp = (0, 0)
      parts.append((os.path.abspath(path), stamp, round(float(scale), 6)))
    return tuple(sorted(parts))

  def prepare(self, specs, num_layers=None):
    """Load (or hit) a tree for `specs`, keeping it in host RAM. Returns the key."""
    import jax
    key = self.key(specs)
    if key is None:
      return None
    with self._lock:
      if key in self._host:
        self.stats["hits"] += 1
        return key
    n = int(num_layers or self.num_layers)
    tree = None
    for path, scale in specs:
      part, report = load_tree(path, num_layers=n, scale=scale)
      tree = combine(tree, part)
      with self._lock:
        self._reports[os.path.abspath(str(path))] = report
    host = jax.tree_util.tree_map(lambda x: np.asarray(x), tree)
    with self._lock:
      self._host[key] = host
      self.stats["loads"] += 1
      self.stats["bytes"] = sum(int(a.size * a.dtype.itemsize)
                                for t in self._host.values()
                                for a in jax.tree_util.tree_leaves(t))
    return key

  def attach(self, key):
    """Device copy of a prepared tree, or None. Puts once per resident key."""
    import jax
    if key is None:
      return None
    if not self.offload:
      return self.attach_resident(key)
    with self._lock:
      hit = self._device.get(key)
      if hit is not None:
        self._device[key] = self._device.pop(key)
        return hit
      host = self._host.get(key)
    if host is None:
      return None
    tree = jax.tree_util.tree_map(lambda x: jax.device_put(x), host)
    with self._lock:
      self._device[key] = tree
      self.stats["puts"] += 1
      while len(self._device) > max(1, self.max_device):
        self._device.pop(next(iter(self._device)))
    return tree

  def attach_resident(self, key):
    """Offload disabled: keep the device copy for the process lifetime (LRU bounded)."""
    import jax
    with self._lock:
      hit = self._device.get(key)
      if hit is not None:
        self._device[key] = self._device.pop(key)
        return hit
      host = self._host.get(key)
    if host is None:
      return None
    tree = jax.tree_util.tree_map(lambda x: jax.device_put(x), host)
    with self._lock:
      self._device[key] = tree
      self.stats["puts"] += 1
    return tree

  def report_for(self, path):
    """Load report of one LoRA file (format, ranks, out-of-block modules), or None."""
    with self._lock:
      return self._reports.get(os.path.abspath(str(path)))

  def harmonize_keys(self, keys):
    """Give every distinct host tree among `keys` one structure; returns keys unchanged.

    Distinct trees listed more than once (two regions naming the same stack) are
    harmonized once, and the padded tree is stored back under every key that shared it,
    so `attach` still returns one device copy per key.
    """
    unique, seen = [], set()
    for key in keys:
      if key is not None and key not in seen:
        seen.add(key)
        unique.append(key)
    if len(unique) < 1:
      return keys
    with self._lock:
      trees = [self._host.get(k) for k in unique]
    padded = harmonize(trees)
    with self._lock:
      for key, tree in zip(unique, padded):
        self._host[key] = tree
    return keys

  def release_all(self):
    """Drop every device copy (host copies stay, so re-entry is a device_put)."""
    with self._lock:
      self._device.clear()

  def release(self, key):
    """Drop a device copy; the host copy survives so re-entry does not re-read the file."""
    if key is None or not self.offload:
      return
    with self._lock:
      self._device.pop(key, None)

  def describe(self):
    return (f"regional LoRA trees: {len(self._host)} host ({self.stats['bytes']/2**20:.1f} MB), "
            f"{len(self._device)} device, loads {self.stats['loads']}, hits {self.stats['hits']}, "
            f"puts {self.stats['puts']}, offload {self.offload}")