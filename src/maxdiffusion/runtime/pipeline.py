"""The Anima generation runtime: model boot, request handling and the IPC serve loop.

Lifted verbatim out of a code = r'''...''' string in scripts/anima_aesthetic_server.py.
The logic is untouched; what changes is that this is now a real file, so tracebacks carry
file:line, linters can read it, and edits are edits rather than string surgery.

Run as a module:  python -m maxdiffusion.runtime.pipeline
"""

import os
import threading
import time
import hashlib
import json
import math
import numpy as np
import gc
import io
import traceback
import faulthandler
import jax
import jax.numpy as jnp
from maxdiffusion.models.anima_cosmos_flax import FlaxAnimaCosmosTransformer, convert_anima_aesthetic_weights
from maxdiffusion.models.anima_text_conditioner_flax import (
    AnimaTextConditionerConfig, FlaxAnimaTextConditioner,
    convert_anima_aesthetic_adapter_weights)
from maxdiffusion.models.anima_lora_flax import load_and_merge_anima_loras
from maxdiffusion.models import anima_lora_runtime
from maxdiffusion.models import anima_snapref_flax as anima_snapref
from maxdiffusion.models import anima_regional
from maxdiffusion.models import anima_pixel_head_flax as anima_pixel_head
from maxdiffusion.models import anima_lllite_flax as anima_lllite
from maxdiffusion.models.anima_control_modes import (
    SUPPORTED_CONTROL_COMBOS, resolve_control_modes)
from maxdiffusion.models.qwen3_flax import FlaxQwen3Config, FlaxQwen3Model
from maxdiffusion.models.qwen3_utils import load_and_convert_qwen3_weights
from maxdiffusion.models.qwen_image_vae_utils import load_qwen_image_vae
from maxdiffusion.models.wan.autoencoder_kl_wan import AutoencoderKLWan, AutoencoderKLWanCache
from maxdiffusion.schedulers.scheduling_flow_match_flax import (
    FlaxFlowMatchScheduler, FlowMatchSchedulerState)
from flax import nnx
from flax.traverse_util import flatten_dict as _flatten_dict
from huggingface_hub import snapshot_download
import shutil
from transformers import AutoConfig as HFAutoConfig, AutoTokenizer
from tokenizers import Tokenizer as _RawTokenizer
import maxdiffusion.anima_prompt_control as prompt_control

# Lazy caches normally created by boot(). Defaulting them at module level keeps the helper
# functions (get_lllite, get_pixel_head, get_snapref_adapter) usable and testable without
# loading 6.6 GB of weights -- and removes another ordering dependency on boot() having run.
_LLLITE_CACHE = {}

# Regional LoRA trees. The authoritative copy lives in host RAM and a device copy exists
# only while a region that uses it is active, which is what keeps 4 regions x 2 LoRAs
# inside 16 GB (see anima_lora_runtime.LoraTreeCache and ops/test_regional_lora.py).
_LORA_TREES = anima_lora_runtime.LoraTreeCache()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    _sink = globals().get("LOG")     # created by boot(); absent when a helper is used alone
    if _sink is not None:
        _sink.write(line + "\n")


def rss_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    # Non-Linux fallback (local CPU runs of this same script): keep the field meaningful.
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return 0.0


def hbm_stats():
    try:
        ms = jax.devices()[0].memory_stats() or {}
        return {"in_use_gb": round(ms.get("bytes_in_use", 0) / 1e9, 2),
                "peak_gb": round(ms.get("peak_bytes_in_use", 0) / 1e9, 2),
                "limit_gb": round(ms.get("bytes_limit", 0) / 1e9, 2)}
    except Exception:
        return {}


def _json_public(value):
    """Drop private runtime handles before writing request/progress JSON."""
    if isinstance(value, dict):
        return {k: _json_public(v) for k, v in value.items()
                if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_json_public(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def write_prog(**kw):
    try:
        tmp = PROG_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_json_public({"t": time.time(), "rss_gb": round(rss_gb(), 2), **kw}), f)
        os.replace(tmp, PROG_PATH)
    except Exception:
        pass


def write_req(payload):
    """Write the request file and close it.

    The inline `json.dump(x, open(REQ_PATH, "w"))` form leaked a descriptor per call --
    eight call sites, and CPython's refcounting only hides it.
    """
    with open(REQ_PATH, "w") as fh:
        json.dump(payload, fh)


class _Plan:
    """The whole generation as a fixed number of units, decided before it starts.

    The denoise loop alone is NOT the run: a request also pays for a LoRA merge, the
    text encode, reference encoding, the control image, regional prompt encoding and the
    final decode, and those can dominate a short run (a cold SnapRef prepare measured
    ~108 s against a 40 s denoise). A bar driven only by `step/steps` therefore sits at
    0% for the slowest part and then jumps.

    Each blocking phase is worth one unit, the denoise loop is worth its step count, and
    the decode is one more. Every progress record carries `done_units`, `total_units` and
    the `phase` it belongs to, so a client can show a single honest bar.
    """

    def __init__(self):
        self._phases = []
        self._units = {}

    def add(self, name, units=1):
        units = int(units)
        if units <= 0 or name in self._units:
            return self
        self._phases.append(name)
        self._units[name] = units
        return self

    @property
    def total(self):
        return sum(self._units.values())

    def before(self, name):
        """Units completed once `name` starts (0 if the phase is not in the plan)."""
        done = 0
        for phase in self._phases:
            if phase == name:
                return done
            done += self._units[phase]
        return done

    def units_of(self, name):
        return self._units.get(name, 0)

    def at(self, name, frac=0.0):
        """Progress record fields for being `frac` of the way through `name`."""
        frac = min(max(float(frac), 0.0), 1.0)
        return {"phase": name,
                "done_units": round(self.before(name) + frac * self.units_of(name), 3),
                "total_units": self.total}

    def finished(self):
        return {"phase": "done", "done_units": self.total, "total_units": self.total}

    def describe(self):
        return " + ".join(f"{p}:{self._units[p]}" for p in self._phases)


def token_weights(offsets, cw, text):
    """Per-token weight = mean char weight over the token's span (leading spaces ignored)."""
    tw = np.ones(len(offsets), np.float32)
    n = len(cw)
    for k, (a, b) in enumerate(offsets):
        a, b = int(a), min(int(b), n)
        while a < b and text[a].isspace():
            a += 1
        if b > a:
            tw[k] = float(cw[a:b].mean())
    return tw


def _encode_text_list(pairs):
    """[(clean_text, per_char_weights)] -> (qhidden, qmask, t5ids, t5mask), batched.

    The weight application is the same as before: the conditioner RMS-normalises
    K, so plain per-token scaling would barely change attention. Instead move each
    weighted token away from (w>1) or toward (w<1) the prompt's mean embedding:
    (z - mu) * w + mu. Tokens with weight exactly 1.0 are untouched, so an
    unweighted prompt is bit-identical to the unweighted path.
    """
    ids, masks, wts, clean = [], [], [], []
    kw = dict(padding="max_length", max_length=512, truncation=True, return_tensors="np")
    for text, cw in pairs:
        clean.append(text)
        tw = np.ones(512, np.float32)
        if len(cw) and (cw != 1.0).any():
            try:
                ti = tok(text, return_offsets_mapping=True, **kw)
                tw = token_weights(ti["offset_mapping"][0], cw, text)
            except Exception as e:  # slow tokenizer has no offsets: weights ignored, not fatal
                log(f"prompt weights ignored ({type(e).__name__}: {e})")
                ti = tok(text, **kw)
        else:
            ti = tok(text, **kw)
        ids.append(ti.input_ids[0]); masks.append(ti.attention_mask[0]); wts.append(tw)

    qids = jnp.asarray(np.stack(ids), dtype=jnp.int32)
    qmask = jnp.asarray(np.stack(masks), dtype=jnp.int32)
    qhidden = qwen3_jit(qwen3_params, qids, qmask)
    qhidden = (qhidden * qmask[..., None].astype(qhidden.dtype)).astype(jnp.float32)
    tw = np.stack(wts)
    if (tw != 1.0).any():
        w = jnp.asarray(tw)[..., None]
        valid = qmask[..., None].astype(jnp.float32)
        mu = qhidden.sum(axis=1, keepdims=True) / jnp.maximum(valid.sum(axis=1, keepdims=True), 1.0)
        qhidden = jnp.where(w != 1.0, (qhidden - mu) * w + mu, qhidden) * valid

    out = []
    for b in range(len(clean)):
        enc = _t5.encode(clean[b])
        out.append((np.asarray(qhidden[b:b + 1]), np.asarray(qmask[b:b + 1]),
                    np.asarray([enc.ids], dtype=np.int32),
                    np.asarray([enc.attention_mask], dtype=np.int32)))
    return out


def encode_texts(prompt, neg, steps=30, style=None, tags=None, seed=0):
    """Schedule-aware encoding.

    Returns (positive, negative) where each is (contexts, step_state, planned):
      contexts   : list of (1, 512, 1024) bf16 conditioning tensors, one per
                   distinct prompt state the schedule passes through
      step_state : index into `contexts` for each denoise step
      planned    : the planner record, for logging

    Combination semantics:
      * AVG(w) → every term is encoded separately and the contexts are averaged
        as w*acc + (1-w)*next, which is what ConditioningAverage does.
      * AND / CAT / plain → prompt-control concatenates tensors, but our context
        window is a FIXED 512 tokens shared with the T5 encoder, so instead the
        terms are packed into that single window (term, space, term, ...). Same
        effect for prompts of ordinary length, and it keeps the compiled shape
        stable. Long multi-term prompts truncate at 512 like any other prompt.
    """
    style = (style or PROMPT_STYLE).lower()
    if style not in prompt_control.WEIGHT_MODES:
        log(f"unknown prompt style {style!r}, falling back to comfy")
        style = "comfy"

    def build(text):
        planned = prompt_control.plan(text or "", steps, weight_mode=style,
                                      tags=tags, seed=seed)
        contexts = []
        for result in planned["states"]:
            pairs = [prompt_control._segments_to_text(term) for term in result["terms"]]
            pairs = [(prompt_control.apply_escapes(t), cw) for t, cw in pairs]
            pairs = [(t, cw) for t, cw in pairs if t]
            if not pairs:
                pairs = [("", np.zeros(0, np.float32))]
            ops = result["ops"]

            if len(pairs) > 1 and ops and all(o[0] == "AVG" for o in ops):
                ctxs = []
                for t, cw in pairs:
                    qh, qm, ti, tm = _encode_text_list([(t, cw)])[0]
                    c = cond_forward(cond_params, jnp.asarray(qh, dtype=jnp.float32),
                                     qm, ti, tm).astype(jnp.bfloat16)
                    c.block_until_ready()
                    ctxs.append(c.astype(jnp.float32))
                acc = ctxs[0]
                for k, (_, w) in enumerate(ops):
                    nxt = ctxs[k + 1]
                    acc = acc * float(w) + nxt * (1.0 - float(w))
                ctx = acc.astype(jnp.bfloat16)
            else:
                buf, wbuf = [], []
                for t, cw in pairs:
                    if buf:
                        buf.append(" "); wbuf.append(1.0)
                    buf.append(t)
                    wbuf.extend(cw.tolist() if len(cw) == len(t) else [1.0] * len(t))
                full = "".join(buf)
                cw_full = np.asarray(wbuf, np.float32)
                qh, qm, ti, tm = _encode_text_list([(full, cw_full)])[0]
                ctx = cond_forward(cond_params, jnp.asarray(qh, dtype=jnp.float32),
                                   qm, ti, tm).astype(jnp.bfloat16)
                ctx.block_until_ready()
            contexts.append(ctx)
        return contexts, planned["step_state"], planned

    pos_ctxs, pos_map, pos_plan = build(prompt)
    neg_ctxs, neg_map, neg_plan = build(neg)
    log(f"prompt control [{style}]: pos {prompt_control.describe(pos_plan)} | "
        f"neg {prompt_control.describe(neg_plan)}")
    return (pos_ctxs, pos_map, pos_plan), (neg_ctxs, neg_map, neg_plan)


def swap_loras(specs):
    """Rebuild t_params from the pristine as-booted weights with `specs` merged.

    No restart, no torch->jax re-conversion, no VAE reload, no warmup, no XLA
    compile: the transformer's executable is keyed on shapes, not values, so the
    new weight arrays reuse it. Measured ~1.1 s for a real 665 MB CivitAI LoRA
    against 366 s for a reboot.

    `specs` is [] to go back to the bare base model.
    """
    global t_params, _LORA_SPECS
    t0 = time.perf_counter()
    work = dict(_T_PARAMS_PRISTINE)
    stats = {"merged": 0, "skipped": 0, "details": []}
    t_merge = 0.0
    if specs:
        # The merger mutates the dict it is handed, so it gets a shallow copy of
        # the pristine tree and never the tree itself -- otherwise repeated
        # swaps would stack deltas and drift.
        os.environ["ANIMA_MERGE_DEVICE"] = "device"
        tm = time.perf_counter()
        work, stats = load_and_merge_anima_loras(work, specs, dtype=jnp.bfloat16)
        t_merge = time.perf_counter() - tm
    # Split the two costs: the merge is compute (one-time kernel compiles on the
    # first call), the device_put is 3.9 GB of host->accelerator traffic and is
    # paid on every single swap, LoRA or not.
    tp = time.perf_counter()
    t_params = jax.device_put(work, jax.devices()[0])
    jax.tree_util.tree_map(lambda x: x.block_until_ready(), t_params)
    t_put = time.perf_counter() - tp
    del work
    secs = time.perf_counter() - t0
    _LORA_SPECS = list(specs)
    log(f"LoRA swap: merged={stats['merged']} skipped={stats['skipped']} "
        f"in {secs:.2f}s (merge {t_merge:.2f}s + device_put {t_put:.2f}s) "
        f"| {[os.path.basename(p) + '@' + str(s) for p, s in specs] or 'base'}"
        f" | {hbm_stats()}")
    for d in (stats.get("details") or [])[:5]:
        log(f"  swap: {d}")
    return stats, secs, t_merge, t_put


def _lora_specs():
    raw = os.environ.get("ANIMA_LORAS", "").strip()
    specs = []
    if raw:
        try:
            for item in json.loads(raw):
                p = str(item.get("path", "")).strip()
                if p:
                    specs.append((p, float(item.get("scale", 1.0))))
        except Exception as e:
            log(f"ANIMA_LORAS is not valid JSON ({type(e).__name__}: {e}); ignoring it")
    if not specs:
        p = os.environ.get("ANIMA_LORA_PATH", "").strip()
        if p:
            specs.append((p, float(os.environ.get("ANIMA_LORA_SCALE", "1.0"))))
    return specs


def installed_lora_files():
    """Every .safetensors under LORA_DIRS, cheapest-first ordered."""
    out = []
    for d in LORA_DIRS:
        if not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f.lower().endswith(".safetensors"):
                    out.append(os.path.join(root, f))
    return sorted(set(out))


@jax.jit
def cond_forward(c_params, source_hidden, source_mask, target_ids, target_mask):
    return conditioner.apply({"params": c_params}, source_hidden_states=source_hidden,
                             target_input_ids=target_ids,
                             source_attention_mask=source_mask,
                             target_attention_mask=target_mask)


@jax.jit
def _transformer_forward(tp, lat, t_vec, ctx, pad, lora=None, refkv=None, refbias=None,
                         lllite_w=None, cond_emb=None, strength=0.0):
    kwargs = {}
    if lora is not None:
        kwargs["lora"] = lora
    if refkv is not None:
        kwargs["ref_kv"] = refkv
        kwargs["ref_bias"] = refbias
    if lllite_w is not None and cond_emb is not None:
        kwargs["lllite_w"] = lllite_w
        kwargs["cond_emb"] = cond_emb
        kwargs["lllite_strength"] = strength
    return transformer.apply({"params": tp}, lat, t_vec, ctx, None, pad, **kwargs)


def transformer_forward(tp, lat, t_vec, ctx, pad):
    """Plain forward: no LoRA, no reference, no control."""
    return _transformer_forward(tp, lat, t_vec, ctx, pad)


def snapref_target_forward(tp, lat, t_vec, ctx, pad, lora, refkv, refbias):
    """LoRA and/or reference; refkv=None disables the reference half of the pair."""
    return _transformer_forward(tp, lat, t_vec, ctx, pad, lora=lora, refkv=refkv,
                                refbias=refbias)


@jax.jit
def snapref_reference_forward(tp, lat, ctx, pad, cos, sin, mode_vec, lora):
    # record_kv is a Module field, not a call argument: a separate instance is what makes the
    # scan emit every layer's self-attention (k, v) instead of the residual stream alone.
    return _SNAPREF_RECORDER.apply({"params": tp}, lat,
                                   jnp.zeros((lat.shape[0],), jnp.float32), ctx, None, pad,
                                   rope_override=(cos, sin), t_embed_add=mode_vec, lora=lora)


def lllite_forward(tp, lat, t_vec, ctx, pad, lllite_w, cond_emb, strength):
    """LLLite control only. The per-layer module weights ride as a scan input, exactly
    like SnapRef's LoRA, so the 28 blocks stay scanned and nothing is unrolled."""
    return _transformer_forward(tp, lat, t_vec, ctx, pad, lllite_w=lllite_w,
                                cond_emb=cond_emb, strength=strength)


def lllite_snapref_target_forward(tp, lat, t_vec, ctx, pad, lora, refkv, refbias,
                                  lllite_w, cond_emb, strength):
    """Character reference (SnapRef) and pose control (LLLite) in the same pass.

    LLLite edits the q/k/v inputs pre-projection, then SnapRef prepends the cached
    reference keys/values — the same order the reference workflow installs the patches."""
    return _transformer_forward(tp, lat, t_vec, ctx, pad, lora=lora, refkv=refkv,
                                refbias=refbias, lllite_w=lllite_w,
                                cond_emb=cond_emb, strength=strength)


def resolve_lllite(name):
    """Resolve an LLLite checkpoint by exact path, else by filename under the model dirs."""
    if name and os.path.isfile(name):
        return name
    for d in (os.environ.get("ANIMA_LLLITE_DIR", "").strip(),
              os.path.join(CROOT, "anima_lllite")):
        if d and os.path.isdir(d):
            p = os.path.join(d, name or "")
            if os.path.isfile(p):
                return p
            # a stem is a natural thing to pass, so try the extension before giving up
            if name and not name.endswith(".safetensors"):
                p2 = p + ".safetensors"
                if os.path.isfile(p2):
                    return p2
            if not name:
                files = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
                if files:
                    return os.path.join(d, files[0])
    raise anima_lllite.LLLiteError(f"LLLite checkpoint not found: {name!r}")


def get_lllite(name, layers=28):
    """Load and cache an LLLite checkpoint plus its per-layer stacked weights.

    The stacked tree is the layout the scan body consumes (leading layer axis), built with
    the same idiom as the SnapRef LoRA tree — one copy, no unrolled blocks.
    """
    key = (name, int(layers))
    if key not in _LLLITE_CACHE:
        path = resolve_lllite(name)
        lite = anima_lllite.load_lllite(path, dtype=jnp.float32)
        _LLLITE_CACHE[key] = {
            "path": path,
            "config": lite.config,
            # encode_conditioning operates on the loaded object (it reads .config and .cond),
            # not on this dict. Keeping only derived scalars here is what made the server path
            # raise `'dict' object has no attribute 'config'` the first time it ever ran.
            "lite": lite,
            "w": anima_lllite.stack_lllite_weights(lite, layers),
        }
    return _LLLITE_CACHE[key]


def _as_control_image(image):
    """Coerce a request value into something `preprocess_control` can read.

    Requests carry a *path* (the UI uploads to a temp file and puts the name in the JSON), but
    preprocess_control expects pixels and does `Image.fromarray(np.asarray(image))`. Handing it
    a path turns into a (1,1) '<U21' string array -- exactly the width of the path it was given --
    and PIL raises `TypeError: Cannot handle this data type: (1, 1), <U21>`. That is why every
    LLLite request through the server failed while the CPU probes passed their arrays directly.
    """
    if image is None:
        raise ValueError("lllite.image is required")
    if isinstance(image, str):
        from PIL import Image as _Image
        if not os.path.exists(image):
            raise FileNotFoundError(f"lllite.image does not exist: {image}")
        with _Image.open(image) as im:
            return im.convert("RGB").copy()
    if isinstance(image, (bytes, bytearray)):
        import io as _io
        from PIL import Image as _Image
        return _Image.open(_io.BytesIO(bytes(image))).convert("RGB")
    return image            # already a PIL image or an array


def lllite_cond_emb(lite, image, height, width, aspect="letterbox"):
    """Control image -> per-token conditioning embedding, sized to the pixel resolution.

    Defaults to letterbox: stretching a control map to the pixel target changes the figure's
    proportions (a 0.67-aspect control squashed to 1:1 measured 1.149 against a true 1.720),
    which quietly degrades every pose the user asks for.
    """
    arr = anima_lllite.preprocess_control(_as_control_image(image), (height, width), aspect=aspect)
    # get_lllite() returns a dict of derived fields; the encoder needs the loaded LLLite
    # object itself, so accept either and unwrap.
    lite_obj = lite.get("lite") if isinstance(lite, dict) else lite
    if lite_obj is None:
        raise ValueError("LLLite object missing from cache entry (expected key 'lite')")
    return anima_lllite.encode_conditioning(lite_obj, jnp.asarray(arr))


def lllite_cfg_prediction(latents, timestep, context, neg_context, pad, guidance, cfg):
    """CFG with LLLite control and no SnapRef attached."""
    w, emb = cfg["w"], cfg["cond_emb"]
    strength = cfg.get("strength", 1.0)
    t_vec = jnp.broadcast_to(timestep / jnp.float32(1000.0),
                             (latents.shape[0],)).astype(jnp.float32)
    nc = lllite_forward(t_params, latents, t_vec, context, pad, w, emb, strength)
    nu = lllite_forward(t_params, latents, t_vec, neg_context, pad, w, emb, strength)
    # keep the guidance delta in fp32 before bf16 rounding amplifies it
    return (nu.astype(jnp.float32)
            + jnp.float32(guidance) * (nc.astype(jnp.float32) - nu.astype(jnp.float32)))


@jax.jit
def pixel_tap_forward(tp, lat, t_vec, ctx, pad, lora, refkv, refbias):
    return _PIXEL_TAP.apply({"params": tp}, lat, t_vec, ctx, None, pad,
                            lora=lora, ref_kv=refkv, ref_bias=refbias)


def installed_pixel_heads():
    out = []
    for d in PIXEL_DIRS:
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f.lower().endswith(".safetensors"):
                    out.append(os.path.join(root, f))
    return sorted(set(out))


def resolve_pixel_head(name):
    want = (name or PIXEL_HEAD_DEFAULT or "").strip()
    files = installed_pixel_heads()
    if not want:
        if not files:
            raise anima_pixel_head.PixelHeadError(
                "no pixel head installed; put a .safetensors under "
                + (PIXEL_DIRS[0] if PIXEL_DIRS else os.path.join(CROOT, "anima_pixel_heads")))
        return files[0]
    if os.path.isfile(want):
        return want
    stem = want if want.endswith(".safetensors") else want + ".safetensors"
    for f in files:
        if os.path.basename(f) in (want, stem):
            return f
    raise anima_pixel_head.PixelHeadError(
        f"pixel head not found: {want} (have {[os.path.basename(f) for f in files]})")


def get_pixel_head(name):
    path = resolve_pixel_head(name)
    if path not in _PIXEL_HEADS:
        t0 = time.perf_counter()
        head, params, info = anima_pixel_head.load_pixel_head(path, dtype=jnp.float32)
        params = jax.device_put(params, jax.devices()[0])
        fn = jax.jit(lambda p, f, l, _h=head: _h.apply({"params": p}, f, l))
        _PIXEL_HEADS.clear()   # one head at a time: the tap feature is the only big buffer
        _PIXEL_HEADS[path] = (fn, params, info)
        log(f"pixel head loaded in {time.perf_counter()-t0:.2f}s: {os.path.basename(path)} "
            f"(width {info['width']}, depth {info['depth']}, up {info['up']}, "
            f"patch {info['patch']}px, channels {info['channels']}) | {hbm_stats()}")
    return _PIXEL_HEADS[path]


def pixel_features(latents, timestep, context, neg_context, pad, guidance, snap_cfg):
    """CFG-combined final-layer features f_u + g*(f_c - f_u), as the node does.

    The tap sits immediately before a linear map, so the combined feature maps to v_cfg.
    Two extra forward passes at the final timestep; everything earlier is untouched.
    """
    # Same timestep convention as cfg_prediction / snapref_cfg_prediction: the transformer
    # wants a (batch,) vector scaled by 1/1000, not the raw scalar.
    t_vec = jnp.broadcast_to(timestep / jnp.float32(1000.0),
                             (latents.shape[0],)).astype(jnp.float32)
    lora = refkv = refbias = None
    if snap_cfg:
        ad = get_snapref_adapter(snap_cfg.get("adapter"))
        lora = ad.lora_tree("tgt", snap_cfg.get("mode") or "cs")
        sizes = list(snap_cfg["_sizes"])
        weights = list(snap_cfg["_weights"])
        biases = [anima_snapref.reference_biases(snap_cfg.get("strength", 0.0), weights)[i]
                  for i in range(len(weights))]
        tgt_tokens = (latents.shape[-2] // 2) * (latents.shape[-1] // 2)
        refkv = _SNAPREF_STATE["kv"]
        refbias = jnp.asarray(anima_snapref.key_biases(sizes, biases, tgt_tokens))
    _, fc = pixel_tap_forward(t_params, latents, t_vec, context, pad, lora, refkv, refbias)
    _, fu = pixel_tap_forward(t_params, latents, t_vec, neg_context, pad, lora, None, None)
    return fu + jnp.asarray(np.float32(guidance)) * (fc - fu)


def pixel_decode_images(feats, x_t, head_name):
    """Features (B, tokens, d_feat) + the last x_t -> list of B uint8 HxWx3 arrays."""
    fn, params, info = get_pixel_head(head_name)
    gh, gw = x_t.shape[-2] // 2, x_t.shape[-1] // 2
    out = []
    for b in range(x_t.shape[0]):
        # The head takes patchified tokens (gh, gw, 64), not the raw (16, h, w) latent:
        # lat_patches is what turns 2x2 latent blocks into one 64-wide token each.
        lat = anima_pixel_head.lat_patches(x_t[b, :, 0])
        img = fn(params, feats[b].reshape(gh, gw, info["d_feat"]), lat)
        img = jnp.clip(img * 0.5 + 0.5, 0.0, 1.0)
        arr = np.asarray(jnp.transpose(img, (1, 2, 0)))
        out.append((arr * 255.0).round().astype(np.uint8))
    return out


def snapref_encode_latent(z):
    """Reference pixels (1,3,1,H,W) -> sampler-space latent, jitted on one active shape."""
    global _SNAPREF_ENC_KEY
    key = (int(z.shape[-2]), int(z.shape[-1]))
    if key != _SNAPREF_ENC_KEY:
        _SNAPREF_ENC.clear()
        _SNAPREF_ENC_CACHE.clear()
        _SNAPREF_ENC_KEY = key
        _, merged = anima_snapref.encode_reference_latent(vae, z, vae.latents_mean, vae.latents_std)
        _SNAPREF_ENC_CACHE[key] = (merged,)
        _SNAPREF_ENC[key] = jax.jit(lambda q, _m=merged: anima_snapref.encode_reference_latent(
            _m, q, vae.latents_mean, vae.latents_std)[0])
    return _SNAPREF_ENC[key](z)


def cfg_prediction(latents, timestep, context, neg_context, pad, guidance, lora=None):
    """CFG, with an optional runtime LoRA tree.

    `lora=None` is the plain path and stays bit-identical (no extra op, same executable).
    A tree is a regional stack: one delta applied to both CFG branches, which is what
    "this box uses this LoRA" means.
    """
    t_vec = jnp.broadcast_to(timestep / jnp.float32(1000.0), (latents.shape[0],)).astype(jnp.float32)
    if lora is None:
        nc = transformer_forward(t_params, latents, t_vec, context, pad)
        nu = transformer_forward(t_params, latents, t_vec, neg_context, pad)
    else:
        # The reference-free branch of the SnapRef forward is exactly "forward with a
        # runtime LoRA tree": same jitted body, refkv=None disables the reference half.
        nc = snapref_target_forward(t_params, latents, t_vec, context, pad, lora, None, None)
        nu = snapref_target_forward(t_params, latents, t_vec, neg_context, pad, lora, None, None)
    nc32 = nc.astype(jnp.float32)
    nu32 = nu.astype(jnp.float32)
    return nu32 + jnp.float32(guidance) * (nc32 - nu32)


def _snapref_cache_key(ad, cfg, active, target_hw, megapixels, layout, lora_key=None):
    """Content-keyed so the cache hits across generations.

    The API writes each upload to ref_<gen_id>_<i>.png, so a path-based key never matches
    twice even for byte-identical images. Hash the bytes instead.

    The key also carries the merged LoRA set and (for a region) that region's own runtime
    LoRA tree. Reference K/V is the output of a forward pass, so it is only valid for the
    weights that produced it: without these two terms a LoRA hot-swap -- or a second
    region using the same reference images but a different LoRA -- would silently reuse
    keys from the wrong weights.
    """
    refs = []
    for path, weight in active:
        try:
            with open(path, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            digest = None
        refs.append((digest, float(weight)))
    payload = repr((ad.path, target_hw, layout, megapixels, cfg.get("mode") or "cs",
                    cfg.get("ref_caption") or "", cfg.get("strength", 0.0), refs,
                    _lora_merge_key(), lora_key)).encode()
    return hashlib.sha256(payload).hexdigest()


def clear_snapref_runtime():
    """Release request-scoped reference K/V without evicting reusable XLA executables."""
    _SNAPREF_STATE["kv"] = None
    # Regional LoRA trees followed the same lifecycle as the reference banks: resident
    # only while a region that uses them is open. Anything left over after a run (an
    # exception mid-loop, a batch that ended early) goes back to host RAM here.
    globals().get("_LORA_TREES") and _LORA_TREES.release_all()
    gc.collect()


def _ref_mp_budget(cfg):
    """Combined pixel budget for separate references: request field, else env, else 1.0.

    The request field exists because the budget used to be environment-only, so a client
    could not ask for three full-megapixel references without a server restart.
    """
    raw = cfg.get("ref_mp_budget")
    if raw is None or raw == "":
        raw = os.environ.get("ANIMA_SNAPREF_REF_MP_BUDGET", "1.0")
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return 1.0


def installed_snapref_files():
    out = []
    for d in SNAPREF_DIRS:
        if not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f.lower().endswith(".safetensors") and ("snapref" in f.lower() or "anima_ref_kv" in f.lower()):
                    out.append(os.path.join(root, f))
    return sorted(set(out))


def resolve_snapref_adapter(name):
    """Accept an absolute path, a bare file name, or '' (the only installed file)."""
    files = installed_snapref_files()
    name = (name or "").strip()
    if not name:
        if not files:
            raise anima_snapref.SnapRefError("no SnapRef adapter installed; upload one to "
                                             + ", ".join(SNAPREF_DIRS))
        return files[0]
    if os.path.exists(name):
        return name
    for f in files:
        if os.path.basename(f) == name or os.path.basename(f).rsplit(".", 1)[0] == name:
            return f
    raise anima_snapref.SnapRefError(f"SnapRef adapter not found: {name} (have {[os.path.basename(f) for f in files]})")


def get_snapref_adapter(name):
    global _SNAPREF_ACTIVE_ADAPTER
    path = resolve_snapref_adapter(name)
    if _SNAPREF_ACTIVE_ADAPTER != path:
        _SNAPREF_ADAPTERS.clear()
        _SNAPREF_HOST_CACHE.clear()
        gc.collect()
        _SNAPREF_ACTIVE_ADAPTER = path
    if path not in _SNAPREF_ADAPTERS:
        t0 = time.perf_counter()
        _SNAPREF_ADAPTERS[path] = anima_snapref.load_snapref(path, num_layers=28, dtype=jnp.bfloat16)
        ad = _SNAPREF_ADAPTERS[path]
        log(f"SnapRef adapter loaded in {time.perf_counter()-t0:.2f}s: {os.path.basename(path)} "
            f"(release {ad.meta.get('version', 'unknown')}, step {ad.meta.get('step', '?')}, "
            f"streams {list(ad.stream_names())}, ref_t {ad.ref_t}, modes {list(ad.modes)}, "
            f"mode_embed {None if ad.mode_embed is None else ad.mode_embed.shape})")
    return _SNAPREF_ADAPTERS[path]


def _open_reference_image(path):
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    return img.convert("RGB")


def _load_reference_pixels(path, megapixels, canvas_size=None):
    """Reference image file -> (1,3,1,h,w) pixels in [-1,1]."""
    from PIL import Image
    img = _open_reference_image(path)
    if canvas_size is None:
        w, h = anima_snapref.reference_latent_size(img.width, img.height, megapixels)
        img = img.resize((w, h), Image.LANCZOS)
    else:
        w, h = (int(canvas_size[0]), int(canvas_size[1]))
        img.thumbnail((w, h), Image.LANCZOS)
        canvas = Image.new("RGB", (w, h), "white")
        canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
        img = canvas
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, :, None]          # (1,3,1,h,w)
    return jnp.asarray(arr * 2.0 - 1.0), (w, h)


def _load_stitched_reference_pixels(paths, megapixels):
    """Stitch references side-by-side, preserving each image's aspect ratio."""
    from PIL import Image
    imgs = [_open_reference_image(p) for p in paths]
    if not imgs:
        raise anima_snapref.SnapRefError("stitch layout has no positive references")
    target_h = max(im.height for im in imgs)
    resized = []
    for im in imgs:
        w = max(1, round(im.width * target_h / im.height))
        resized.append(im.resize((w, target_h), Image.LANCZOS))
    canvas = Image.new("RGB", (sum(im.width for im in resized), target_h), "white")
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width
    w, h = anima_snapref.reference_latent_size(canvas.width, canvas.height, megapixels)
    canvas = canvas.resize((w, h), Image.LANCZOS)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, :, None]
    return jnp.asarray(arr * 2.0 - 1.0), (w, h)


def _snapref_cond_tensor(text):
    """Encode the optional appearance caption the same way the positive prompt is encoded."""
    pairs = [(text or "", np.ones(max(1, len(text or "")), np.float32))]
    qh, qmask, t5ids, t5mask = _encode_text_list(pairs)[0]
    return cond_forward(cond_params, jnp.asarray(qh, dtype=jnp.float32), jnp.asarray(qmask),
                        jnp.asarray(t5ids), jnp.asarray(t5mask))


def prepare_snapref(cfg, target_hw, lora_key=None):
    """Encode the reference(s) once per run: one reference pass, cached per-block K/V."""
    t0 = time.perf_counter()
    ad = get_snapref_adapter(cfg.get("adapter"))
    refs = cfg.get("images") or []
    if not refs:
        raise anima_snapref.SnapRefError("snapref.images is empty")
    weights = [float(w) for w in (cfg.get("weights") or [1.0] * len(refs))]
    if len(weights) != len(refs):
        raise anima_snapref.SnapRefError("snapref.weights must match snapref.images")
    if sum(1 for w in weights if w > 0) == 0:
        raise anima_snapref.SnapRefError("every reference has weight 0")
    mode = str(cfg.get("mode") or "cs").lower()
    if mode not in ad.modes:
        raise anima_snapref.SnapRefError(
            f"SnapRef adapter {os.path.basename(ad.path)} does not support mode {mode!r}; "
            f"available modes: {list(ad.modes)}")
    if mode == "style" and not any(mode in b["modes"] and b["stream"] == "ref" for b in ad.branches.values()):
        raise anima_snapref.SnapRefError(
            f"SnapRef adapter {os.path.basename(ad.path)} lists style without a style ref branch; "
            "use snapref_v2s_pre1 or select cs/char")
    requested_megapixels = float(cfg.get("ref_megapixels") or 1.0)
    layout = str(cfg.get("multi_layout") or "separate").lower()
    if layout not in ("separate", "stitch"):
        raise anima_snapref.SnapRefError("snapref.multi_layout must be 'separate' or 'stitch'")
    active = [(p, w) for p, w in zip(refs, weights) if w > 0]
    if not active:
        raise anima_snapref.SnapRefError("every reference has weight 0")
    megapixels = anima_snapref.reference_megapixels_for_layout(
        requested_megapixels, len(active), layout,
        _ref_mp_budget(cfg))
    canvas_size = (anima_snapref.reference_canvas_size(megapixels)
                   if layout == "separate" else None)
    if megapixels != requested_megapixels:
        log(f"SnapRef separate layout: {len(active)} references share "
            f"{requested_megapixels:.3g} MP -> {megapixels:.3g} MP each")
    if canvas_size is not None:
        log(f"SnapRef separate layout: canonical reference canvas {canvas_size[0]}x{canvas_size[1]}")
    caption = str(cfg.get("ref_caption") or "")
    mode_vec = ad.mode_vector(mode)
    cache_key = _snapref_cache_key(ad, cfg, active, target_hw, megapixels, layout,
                                   lora_key=lora_key)
    cached = _SNAPREF_HOST_CACHE.get(cache_key)
    if cached is not None:
        # LRU touch without retaining any device arrays.
        _SNAPREF_HOST_CACHE[cache_key] = _SNAPREF_HOST_CACHE.pop(cache_key)
        host_kv, size_list, effective_weights, ref_pixels = cached
        cache = (jnp.asarray(host_kv[0]), jnp.asarray(host_kv[1]))
        _SNAPREF_STATE["kv"] = cache
        bias = anima_snapref.key_biases(
            size_list,
            anima_snapref.reference_biases(cfg.get("strength", 0.0), effective_weights),
            (target_hw[0] // 16) * (target_hw[1] // 16))
        log(f"SnapRef host cache hit: {len(size_list)} reference(s), "
            f"{sum(size_list)} tokens, key {cache_key[:12]}")
        cfg["_kv"] = cache
        return {"adapter": os.path.basename(ad.path), "mode": mode, "sizes": list(size_list),
                "weights": [w for w in weights if w > 0], "biases": list(bias.shape),
                "ref_seconds": round(time.perf_counter() - t0, 3),
                "tokens": int(sum(size_list)), "ref_pixels": list(ref_pixels)}
    ref_ctx = _snapref_cond_tensor(caption)
    if layout == "stitch":
        paths = [p for p, _w in active]
        px, (pw, ph) = _load_stitched_reference_pixels(paths, megapixels)
        lat = snapref_encode_latent(px)
        rh, rw = max(1, ph // 16), max(1, pw // 16)
        th, tw = max(1, target_hw[0] // 16), max(1, target_hw[1] // 16)
        cos, sin = anima_snapref.reference_rope((th, tw), (rh, rw), ad.ref_t)
        _out, kv = snapref_reference_forward(t_params, lat, ref_ctx, jnp.zeros(
            (1, 1, int(target_hw[0]), int(target_hw[1])), jnp.float32), cos, sin, mode_vec,
            ad.lora_tree("ref"))
        kv[0].block_until_ready()
        records, sizes = [kv], [int(kv[0].shape[2])]
        effective_weights = [max(weights)]
        log(f"SnapRef stitched {len(paths)} references -> {pw}x{ph}px, {sizes[0]} tokens")
    else:
        records, sizes, effective_weights = [], [], []
        for path, w in active:
            px, (pw, ph) = _load_reference_pixels(path, megapixels, canvas_size)
            lat = snapref_encode_latent(px)
            rh, rw = max(1, ph // 16), max(1, pw // 16)
            th, tw = max(1, target_hw[0] // 16), max(1, target_hw[1] // 16)
            cos, sin = anima_snapref.reference_rope((th, tw), (rh, rw), ad.ref_t)
            _out, kv = snapref_reference_forward(t_params, lat, ref_ctx, jnp.zeros(
                (1, 1, int(target_hw[0]), int(target_hw[1])), jnp.float32), cos, sin, mode_vec,
                ad.lora_tree("ref", mode))
            kv[0].block_until_ready()
            # Park this reference on the host and drop the device copy now: keeping every
            # record resident and then concatenating them doubles the TPU peak.
            records.append((np.array(kv[0]), np.array(kv[1])))
            del kv, _out
            sizes.append(int(records[-1][0].shape[2])); effective_weights.append(w)
            log(f"SnapRef reference {os.path.basename(path)} -> {pw}x{ph}px, {sizes[-1]} tokens, weight {w}")
    cache = (anima_snapref.concat_reference_kv(records) if layout == "stitch"
             else anima_snapref.concat_reference_kv_host(records))
    size_list = list(sizes)
    bias = anima_snapref.key_biases(size_list,
                                    anima_snapref.reference_biases(cfg.get("strength", 0.0),
                                                                   effective_weights),
                                    (target_hw[0] // 16) * (target_hw[1] // 16))
    _SNAPREF_STATE["kv"] = cache
    cfg["_kv"] = cache
    # Keep all prepared banks on host RAM, bounded by LRU count. Do not retain the
    # device `cache` tuple after this request; the caller owns the active copy.
    _SNAPREF_HOST_CACHE[cache_key] = (
        (np.asarray(cache[0]), np.asarray(cache[1])),
        list(size_list), list(effective_weights),
        [_load_reference_pixels(p, megapixels, canvas_size)[1] if canvas_size is not None else
         _load_reference_pixels(p, megapixels)[1] for p in refs][:len(records)])
    while len(_SNAPREF_HOST_CACHE) > _SNAPREF_HOST_CACHE_MAX:
        _SNAPREF_HOST_CACHE.pop(next(iter(_SNAPREF_HOST_CACHE)))
    secs = time.perf_counter() - t0
    log(f"SnapRef reference cached: {len(records)} image(s), {sum(size_list)} tokens, "
        f"{secs:.2f}s, mode {mode}, strength {cfg.get('strength', 0.0)}")
    return {"adapter": os.path.basename(ad.path), "mode": mode, "sizes": size_list,
            "weights": [w for w in weights if w > 0], "biases": list(bias.shape),
            "ref_seconds": round(secs, 3), "tokens": int(sum(size_list)),
            "ref_pixels": [
                (canvas_size if canvas_size is not None else
                 _load_reference_pixels(p, megapixels)[1])
                for p in refs
            ][:len(records)]}


def _lora_merge_key():
    """Identity of the LoRA set currently merged into the weights.

    SnapRef's reference K/V is produced by a forward pass, so it is only valid for the
    weights that produced it: a prompt-triggered hot swap between two generations must
    invalidate it, or the second generation reuses keys from the un-LoRA'd model.
    """
    return tuple(sorted((os.path.basename(str(p)), round(float(s), 6))
                        for p, s in (globals().get("_LORA_SPECS") or [])))


def _resolve_region_loras(regions, num_layers):
    """Resolve each region's LoRA names, load their trees, harmonize to one structure.

    Returns (keys, note). `keys[i]` is the host-cache key for region i, or None. Loading
    happens here (once per distinct stack) rather than at activation because the shared
    structure has to be known before the first step compiles.
    """
    installed = installed_lora_files()
    index = prompt_control.lora_index(installed)
    per_region, unresolved = [], {}
    for i, region in enumerate(regions):
        specs = []
        for entry in region.get("lora") or []:
            if isinstance(entry, dict):
                name, scale = entry.get("name"), float(entry.get("scale", 1.0))
            else:
                name, scale = entry, 1.0
            path = prompt_control.resolve_lora_name(name, index)
            if not path:
                unresolved.setdefault(str(name), []).append(i)
                continue
            specs.append((path, scale))
        per_region.append(specs)
    note = {"regional_lora": [], "regional_lora_unresolved": unresolved}
    if not any(per_region):
        if unresolved:
            log("WARNING: regional prompts name LoRA(s) that are not installed: "
                + ", ".join(f"{n} (region {i + 1})" for n, idxs in unresolved.items()
                            for i in idxs[:1])
                + f" (searched {', '.join(LORA_DIRS)})")
        return [None] * len(regions), note
    keys = [_LORA_TREES.prepare(specs, num_layers=num_layers) if specs else None
            for specs in per_region]
    keys = _LORA_TREES.harmonize_keys(keys)
    for i, region in enumerate(regions):
        region["_lora_key"] = keys[i]
    for name, idxs in unresolved.items():
        log(f"WARNING: region LoRA {name!r} is not installed; region(s) "
            f"{[i + 1 for i in idxs]} run without it (searched {', '.join(LORA_DIRS)})")
    note["regional_lora"] = [
        {"region": i + 1, "names": [e.get("name") for e in (r.get("lora") or [])],
         "scale": [e.get("scale") for e in (r.get("lora") or [])],
         "loaded": bool(keys[i])}
        for i, r in enumerate(regions) if r.get("lora")]
    for i, r in enumerate(regions):
        for entry in r.get("lora") or []:
            name = entry.get("name") if isinstance(entry, dict) else entry
            _path = prompt_control.resolve_lora_name(name, index)
            if _path:
                _rep = _LORA_TREES.report_for(_path)
                if _rep and _rep.get("unsupported"):
                    log(f"regional LoRA {os.path.basename(_path)}: "
                        f"{len(_rep['unsupported'])} module(s) outside the scanned blocks "
                        f"are ignored, same as the merge path: "
                        f"{', '.join(_rep['unsupported'][:4])}")
                    break
    log(_LORA_TREES.describe())
    return keys, note


def prepare_regional(regions, target_hw, steps, style, tags, seed, default_negative="",
                     common=None, global_snapref=None):
    """Prepare regional text; SnapRef K/V is deliberately lazy per active interval."""
    prepared = []
    for index, raw in enumerate(anima_regional.normalize_schedule(
            regions, maximum=16, common=common)):
        if not raw["negative_prompt"]:
            raw = dict(raw, negative_prompt=default_negative)
        pos, neg = encode_texts(raw["prompt"], raw["negative_prompt"], steps=steps,
                                style=style, tags=tags, seed=seed + index)
        item = dict(raw, pos_ctxs=pos[0], pos_map=pos[1], pos_plan=pos[2],
                    neg_ctxs=neg[0], neg_map=neg[1], neg_plan=neg[2])
        # A region may carry its own reference. Falling back to the request's global SnapRef is
        # what makes the advertised "regional + snapref" mode mean anything: without it the
        # global payload was accepted, reported as a mode by resolve_control_modes, and then
        # dropped -- the output was bit-identical to regional alone.
        snap = raw.get("snapref") or global_snapref
        if snap and "adapter" not in snap and snap.get("ref_adapter"):
            snap = dict(snap, adapter=snap["ref_adapter"])
            item["snapref"] = snap
        if snap and snap.get("enabled", True) and snap.get("images"):
            # A COPY per region. The denoise loop pops "_kv"/"_sizes"/"_weights" off a region's
            # snapcfg when that region ends (see the _leaving branch), and every region used to
            # hold the very same dict as the request's global snapref. So with regional_end < 1
            # the first region to close stripped "_sizes" from the global payload and the next
            # step died in snapref_cfg_prediction with KeyError: '_sizes'. Each region also owns
            # its own reference bank, which a shared dict could never express.
            item["snapcfg"] = dict(snap)
        prepared.append(item)
    return prepared


def regional_prediction(latents, timestep, pad, guidance, region):
    """One region's scheduled CFG prediction; its SnapRef bank and LoRA tree are its own."""
    pos = region["pos_ctxs"][region["pos_map"][region["_step"]]]
    neg = region["neg_ctxs"][region["neg_map"][region["_step"]]]
    tree = region.get("_lora_tree")
    snap = region.get("snapcfg")
    if snap:
        return snapref_cfg_prediction(latents, timestep, pos, neg, pad, guidance, snap,
                                      extra_lora=tree)
    return cfg_prediction(latents, timestep, pos, neg, pad, guidance, lora=tree)


def snapref_cfg_prediction(latents, timestep, context, neg_context, pad, guidance, cfg,
                           extra_lora=None):
    """CFG along the SnapRef branches, then the documented post-CFG steps.

    Off (the trained default): only the positive branch reads the reference, so cfg pushes
    toward it — exactly the initial CFG per-step sample.
    ref_in_uncond: both branches read it.
    fidelity < 1: every row reads it, the negative rows with an extra log(1-f) key bias.
    ref_guidance_on: both read it, plus one reference-free negative call per step, and
      guided = base + rg*(uncond_ref - base) + cfg*(cond_ref - uncond_ref), then APG.
    """
    cache = (cfg.get("_kv") if cfg.get("_kv") is not None else _SNAPREF_STATE["kv"])
    ad = get_snapref_adapter(cfg.get("adapter"))
    lora = ad.lora_tree("tgt", cfg.get("mode") or "cs")
    if extra_lora is not None:
        # A region carries both a reference and its own style LoRA: the two deltas are
        # summed by concatenating ranks, which is exact. Computed once per region and
        # parked on the cfg dict -- doing it inside this per-step function would allocate
        # a fresh ~370 MB tree on every denoise step.
        cached = cfg.get("_lora_combined")
        if cached is None or cached[0] is not extra_lora:
            cached = (extra_lora, anima_lora_runtime.combine(lora, extra_lora))
            cfg["_lora_combined"] = cached
        lora = cached[1]
    sizes = list(cfg["_sizes"])
    biases = [anima_snapref.reference_biases(cfg.get("strength", 0.0), cfg["_weights"])[i]
              for i in range(len(cfg["_weights"]))]
    # The transformer patchifies the latent 2x2, so the token count is the latent grid
    # divided by the patch area -- not the latent pixel count. Using the raw grid made the
    # reference bias 4x too long and the attention add failed to broadcast.
    _pa = 2
    tgt_tokens = (latents.shape[-2] // _pa) * (latents.shape[-1] // _pa)
    t_vec = jnp.broadcast_to(timestep / jnp.float32(1000.0), (latents.shape[0],)).astype(jnp.float32)

    rg_on = bool(cfg.get("ref_guidance_on"))
    in_uncond = bool(cfg.get("ref_in_uncond")) or rg_on
    fid = cfg.get("fidelity", 1.0)
    ubias = anima_snapref.uncond_bias_for_fidelity(fid, in_uncond, rg_on)

    def run(ctx, extra_bias=0.0, with_ref=True):
        lw = cfg.get("_lllite")
        if not with_ref:
            if lw:
                return lllite_forward(t_params, latents, t_vec, ctx, pad,
                                      lw["w"], lw["cond_emb"], lw.get("strength", 1.0))
            return snapref_target_forward(t_params, latents, t_vec, ctx, pad, lora, None, None)
        b = jnp.asarray(anima_snapref.key_biases(sizes, biases, tgt_tokens, extra_bias))
        if lw:
            # pose control and character reference in one pass: LLLite edits q/k/v inputs
            # pre-projection, SnapRef then prepends the cached reference keys/values
            return lllite_snapref_target_forward(
                t_params, latents, t_vec, ctx, pad, lora, cache, b,
                lw["w"], lw["cond_emb"], lw.get("strength", 1.0))
        return snapref_target_forward(t_params, latents, t_vec, ctx, pad, lora, cache, b)

    cond_ref = run(context)
    if not in_uncond and ubias is None:
        uncond_ref = run(neg_context, with_ref=False)     # trained default
        base = uncond_ref
    elif ubias is None:
        uncond_ref = run(neg_context)
        base = uncond_ref
    else:
        uncond_ref = run(neg_context, extra_bias=ubias)
        base = None

    cond_ref = cond_ref.astype(jnp.float32)
    uncond_ref = uncond_ref.astype(jnp.float32)
    if not rg_on:
        out = uncond_ref + jnp.float32(guidance) * (cond_ref - uncond_ref)
    else:
        if not anima_snapref.guidance_active(float(np.asarray(timestep)), float(cfg.get("ref_end", 1.0))):
            out = uncond_ref + jnp.float32(guidance) * (cond_ref - uncond_ref)
        else:
            base = run(neg_context, with_ref=False).astype(jnp.float32)
            out = anima_snapref.ref_guidance_combine(cond_ref, uncond_ref, base,
                                                     guidance, cfg.get("ref_guidance", 4.5))
        out = anima_snapref.snapref_correct(out, cond_ref, cfg.get("correction") or "apg")
    return out


def decode_latents(latents):
    """Decode a (B,16,1,h,w) latent batch -> list of B uint8 HxWx3 arrays.
    Each sample is decoded on its own, so the (1,...)-shaped VAE executable that warmup
    compiled is reused for every batch size: no per-B recompile, and decode memory stays flat.
    """
    lmean = jnp.array(vae.latents_mean, dtype=latents.dtype).reshape(1, 16, 1, 1, 1)
    lstd = jnp.array(vae.latents_std, dtype=latents.dtype).reshape(1, 16, 1, 1, 1)
    graphdef, state, rest = nnx.split(vae, nnx.Param, ...)
    out = []
    for b in range(latents.shape[0]):
        z = latents[b:b + 1] / (1.0 / lstd) + lmean
        merged = nnx.merge(graphdef, state, rest)
        video = merged.decode(z, AutoencoderKLWanCache(merged), return_dict=False)[0]
        video = jnp.clip(video / 2.0 + 0.5, 0.0, 1.0)
        video.block_until_ready()
        img = np.asarray(video)
        if img.ndim == 5:
            img = img[:, 0]
        if img.shape[-1] not in (1, 3):
            img = np.moveaxis(img, 1, -1)
        out.append((img[0] * 255.0).round().astype(np.uint8))
    return out


def grid_cols(n, w, h):
    """Column count closest to 3:2, preferring a layout that tiles exactly.

    Empty cells are painted black, and at 0.15 each the 3:2 preference outvoted them: a 4-image
    batch came out 3 wide with two black holes (score 0.30 for 3x2 vs 0.405 for 2x2) and read as
    "two results are missing". Exact tiling is what a user sees as "four results", so holes cost
    0.6 -- still cheap enough that 5 images prefer 3+2 with one hole over a 1x5 strip.
    """
    best = None
    for cols in range(1, n + 1):
        rows = -(-n // cols)
        score = abs(math.log((cols * w) / (rows * h) / 1.5)) + 0.6 * (rows * cols - n)
        if best is None or score < best[0]:
            best = (score, cols)
    return best[1]


def make_grid_u8(imgs):
    if len(imgs) == 1:
        return imgs[0]
    h, w = imgs[0].shape[:2]
    cols = grid_cols(len(imgs), w, h)
    rows = -(-len(imgs) // cols)
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
    return canvas


def save_u8(u8, path):
    """Save a numpy RGB (H, W, 3) array as a lossless PNG.

    No overlay: images used to carry a burned-in "step X/Y, N ms/step, CFG Z"
    progress stamp so consecutive previews did not look frozen. The UI now has
    a real progress bar and status line, and the stamp ended up permanently in
    archived/final images, so it was removed — output pixels == input pixels.
    """
    from PIL import Image
    img = Image.fromarray(u8)
    # Clients write to an output directory the server has no guarantee of having
    # created: a request asking for /content/stress_out/x.png ran the whole denoise
    # and then died here. A directory costs one mkdir.
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp.png"
    img.save(tmp)
    os.replace(tmp, path)


def _pv_state():
    return {"preview_ok": prev_ok, "preview_fails": prev_fail,
            "preview_fails_total": prev_fails_total, "preview_total": _pv_expected,
            "preview_gaveup": prev_giveup, "preview_error": prev_err or None}


def default_req():
    return {"prompt": "masterpiece, best quality, 1girl",
            "negative_prompt": "worst quality, low quality, blurry",
            "height": 1024, "width": 1024, "steps": 30, "guidance": 4.0,
            # -1 = pick a random seed; the server resolves it and reports the value.
            "seed": -1, "preview_every": 0, "out": "/content/anima_perstep.png"}


def _stall_watchdog():
    while True:
        time.sleep(10.0)
        if not _ARMED["on"]:
            continue
        idle = time.time() - _HEARTBEAT["t"]
        if not _RUN_ACTIVE["on"] and idle > STALL_IDLE_S:
            log(f"WATCHDOG: main loop stalled for {idle:.0f}s with no run in flight; "
                f"dumping thread stacks and exiting for a clean restart")
            try:
                faulthandler.dump_traceback()
            except Exception:
                pass
            os._exit(1)


def handle_request(d, gen_id):
    """Prepare, denoise, decode and record one request.

    Returns False when an interruption already refreshed last_mtime, so the
    caller must not refresh it again; True otherwise."""
    global _pv_expected, prev_err, prev_fail, prev_fails_total, prev_giveup, prev_ok, last_mtime
    try:
        # One prompt, one negative, N images. Older clients sent lists: use the first entry.
        _p = d.get("prompt", "")
        if isinstance(_p, (list, tuple)):
            _p = _p[0] if _p else ""
        _n = d.get("negative_prompt", "")
        if isinstance(_n, (list, tuple)):
            _n = _n[0] if _n else ""

        # --- in-prompt LoRA control: <lora:name:0.8> -------------------------
        # Semantics:
        #   * only the POSITIVE prompt is authoritative for which LoRAs are
        #     merged; a tag in the negative prompt is stripped and otherwise
        #     ignored, so it can never wipe the stack by accident;
        #   * a positive prompt with no tags leaves the weights alone, so the
        #     Gradio panel's applied LoRAs survive an ordinary prompt;
        #   * `<lora:none>` is the explicit way back to the bare base;
        #   * if tags resolve to nothing at all (every name is a typo), the
        #     current merge is KEPT and the names are reported -- clearing the
        #     stack because of a typo would be destructive and silent.
        # Tags are always stripped from both prompts: leaving them in would
        # feed the encoder literal "<lora:...>" tokens.
        _lora_note = {}
        _tags_pos = "<lora:" in (_p or "").lower()
        _tags_neg = "<lora:" in (_n or "").lower()
        if _tags_neg:
            _n = prompt_control.strip_lora_tags(_n)[0]
        if _tags_pos:
            _parsed = prompt_control.parse_lora_tags(_p, installed_lora_files())
            _p = _parsed["clean"]
            _want = _parsed["specs"]
            _have = [(str(a), float(b)) for a, b in (globals().get("_LORA_SPECS") or [])]
            _lora_note = {"lora_requested": [{"path": a, "scale": b} for a, b in _want],
                          "lora_unresolved": _parsed["unresolved"],
                          "lora_ignored_clip": _parsed["ignored_clip"],
                          "lora_clamped": _parsed["clamped"],
                          "lora_cleared": bool(_parsed.get("clear")),
                          "lora_swapped": False}
            if _parsed["unresolved"]:
                log("WARNING: prompt names LoRA(s) that are not installed: "
                    + ", ".join(_parsed["unresolved"])
                    + f" (searched {', '.join(LORA_DIRS)})")
            _skip = (not _want and not _parsed.get("clear") and _parsed["unresolved"])
            if _skip:
                log("prompt named only unknown LoRAs -> keeping the current merge")
                _lora_note["lora_skipped_reason"] = "no named LoRA is installed"
            elif prompt_control.lora_specs_key(_want) != prompt_control.lora_specs_key(_have):
                log(f"prompt requests {len(_want)} LoRA(s), merged set differs -> hot swap")
                try:
                    _sw_stats, _sw_secs, _sw_merge, _sw_put = swap_loras(_want)
                    _lora_note.update(lora_swapped=True,
                                      auto_swap_seconds=round(_sw_secs, 3),
                                      auto_swap_merged=_sw_stats.get("merged"),
                                      auto_swap_skipped=_sw_stats.get("skipped"))
                    log(f"in-prompt LoRA swap: {_sw_secs:.2f}s "
                        f"(merge {_sw_merge:.2f}s + put {_sw_put:.2f}s) "
                        f"merged={_sw_stats.get('merged')}")
                    if not _sw_stats.get("merged") and _want:
                        log("WARNING: swap reported 0 merged targets; the prompt's "
                            "LoRAs had no effect")
                except Exception:
                    log("in-prompt LoRA swap failed:\n" + traceback.format_exc())
                    _lora_note["auto_swap_error"] = "swap failed; using previous weights"
            else:
                log(f"prompt requests {len(_want)} LoRA(s), already merged -> no swap")
        BATCH = max(1, min(8, int(d.get("batch_count", 1) or 1)))
        H, W, STEPS, GUIDANCE, SEED = d["height"], d["width"], d["steps"], d["guidance"], d["seed"]

        # ---- the run's unit plan, decided before the first slow call ------------------
        # These are the SAME predicates the phases below use, so the total matches what
        # this request will actually do: a LoRA merge only counts when one happened, a
        # reference only when one is supplied, and so on. If a phase is skipped later
        # anyway (cache hit), the final record snaps the bar to 100%.
        plan = _Plan()
        if _lora_note.get("lora_swapped"):
            plan.add("lora merge")
        plan.add("text encode")
        _snap_req = d.get("snapref") or {}
        if _snap_req and _snap_req.get("enabled", True) and (_snap_req.get("images") or []):
            plan.add("reference encode")
        _ctl_req = d.get("lllite") or {}
        if _ctl_req and _ctl_req.get("enabled", True) and _ctl_req.get("image") is not None:
            plan.add("control image")
        if d.get("regional") or d.get("regions"):
            plan.add("regional prompts")
        plan.add("denoise", int(STEPS))
        plan.add("decode")
        log(f"plan: {plan.describe()} = {plan.total} units")
        OUT = d["out"]
        PREV_EVERY = int(d.get("preview_every", 0) or 0)   # no previews unless asked: in pixel
        # decode the first preview compiles the VAE (~50 s at 1024 px)
        # Compute the expected preview count up front and log it, so "off" is explicit in the
        # server log rather than a silent truthiness fall-through (preview_every=0 and a
        # missing/None value both mean "no previews", which is invisible to the client).
        _pv_expected = sum(1 for _i in range(int(STEPS))
                           if PREV_EVERY and ((_i + 1) % PREV_EVERY == 0 or _i == STEPS - 1))
        log(f"preview_every={PREV_EVERY} -> {_pv_expected} VAE previews "
            f"{'(OFF: no live preview will be written)' if not PREV_EVERY else ''}")
        _MULT = 16
        H0, W0 = int(H), int(W)
        H = max(_MULT, int(round(H0 / _MULT)) * _MULT)
        W = max(_MULT, int(round(W0 / _MULT)) * _MULT)
        if (H, W) != (H0, W0):
            log(f"requested {H0}x{W0} is not a multiple of {_MULT}; using {H}x{W} "
                f"(VAE stride 8, patchify stride 2)")
        _seed_req = int(SEED)
        if _seed_req < 0:
            SEED = int(np.random.default_rng().integers(0, 2**31 - 1 - 8))
            log(f"seed {_seed_req} requested; using random seed {SEED}")
        # Image k uses seed SEED + k, so any image of a batch can be reproduced on its own.
        seeds = [int(SEED) + k for k in range(BATCH)]
        try:
            os.remove(SNAP_PATH)  # never let a client show the previous run's preview
        except FileNotFoundError:
            pass
        g0 = time.perf_counter()

        write_prog(stage="text-encoding", step=0, steps=STEPS, seed=int(SEED), seeds=seeds,
                   gen_id=gen_id, batch_total=BATCH, **plan.at("text encode"))
        # Prompt-control scheduling: every distinct state the schedule passes through is
        # encoded once up front, then the denoise loop indexes the right one per step.
        # All states share the same (1,512,1024) shape, so switching costs no recompile.
        tags = d.get("tags") or None
        style = d.get("prompt_style") or PROMPT_STYLE
        seed_i = int(SEED) if int(SEED) >= 0 else 0
        (pos_ctxs, pos_map, pos_plan), (neg_ctxs, neg_map, neg_plan) = encode_texts(
            _p, _n, steps=STEPS, style=style, tags=tags, seed=seed_i)
        if BATCH > 1:
            pos_ctxs = [jnp.repeat(c, BATCH, axis=0) for c in pos_ctxs]
            neg_ctxs = [jnp.repeat(c, BATCH, axis=0) for c in neg_ctxs]
        prompt_states = max(len(pos_ctxs), len(neg_ctxs))
        prompt_switches = [round(b, 3) for b in
                           sorted(set(pos_plan["breakpoints"]) |
                                  set(neg_plan["breakpoints"])) if 0 < b < 1]
        write_prog(stage="text-encoded", step=0, steps=STEPS, seed=int(SEED), seeds=seeds,
                   gen_id=gen_id, batch_total=BATCH,
                   prompt_states=prompt_states, prompt_switches=prompt_switches,
                   **plan.at("text encode", 1.0))

        sched = FlaxFlowMatchScheduler()
        st = FlowMatchSchedulerState.create()
        sigmas_raw = np.linspace(1.0, 1.0 / STEPS, STEPS).astype(np.float32)
        st = sched.set_timesteps(st, sigmas=jnp.asarray(sigmas_raw))
        timesteps = np.asarray(st.timesteps)
        sigmas = np.asarray(st.sigmas[:-1])

        # Validate the control combination before any encoding work, using the shared rules.
        # Raises ControlModeError for regional+lllite and any three-way request, so no TPU
        # time is spent preparing a run that cannot be honoured.
        modes = resolve_control_modes(d)
        write_prog(stage="modes", step=0, steps=STEPS, seed=int(SEED), seeds=seeds,
                   gen_id=gen_id, batch_total=BATCH, note=f"mode {modes['mode']}",
                   **plan.at("text encode", 1.0))
        # SnapRef: opt-in reference adapter. Absent/off keeps the plain path untouched.
        _snap = d.get("snapref") or {}
        snap_info = {}
        if _snap and _snap.get("enabled", True) and (_snap.get("images") or []):
            write_prog(stage="snapref", step=0, steps=STEPS, seed=int(SEED), seeds=seeds,
                       gen_id=gen_id, batch_total=BATCH, note="encoding reference",
                       **plan.at("reference encode"))
            snap_info = prepare_snapref(_snap, (H, W))
            _snap["_sizes"] = snap_info["sizes"]
            _snap["_weights"] = snap_info["weights"]
            snap_info.update(adapter=snap_info.get("adapter"), mode=snap_info.get("mode"),
                             strength=float(_snap.get("strength", 0.0)),
                             fidelity=float(_snap.get("fidelity", 1.0)),
                             ref_in_uncond=bool(_snap.get("ref_in_uncond", False)),
                             ref_guidance_on=bool(_snap.get("ref_guidance_on", False)),
                             ref_guidance=float(_snap.get("ref_guidance", 4.5)))
        else:
            _SNAPREF_STATE["kv"] = None
        # LLLite: opt-in pose / outline / regional control. Absent/off keeps the plain path.
        _lllite = d.get("lllite") or {}
        lllite_info = {}
        # A remote client (atp on the laptop, driven by an agent) cannot hand us a path: the
        # file is on ITS disk, not ours. Accept base64 bytes as well and decode to pixels
        # here, so `lllite.image` and `lllite.image_b64` are interchangeable to the rest of
        # this block. _as_control_image() already accepts a decoded image object.
        _ctl_image = _lllite.get("image")
        if _ctl_image is None and _lllite.get("image_b64"):
            import base64 as _b64
            import io as _io
            from PIL import Image as _PILImage
            _ctl_image = _PILImage.open(
                _io.BytesIO(_b64.b64decode(_lllite["image_b64"]))).convert("RGB")
        if _lllite and _lllite.get("enabled", True) and _ctl_image is not None:
            write_prog(stage="lllite", step=0, steps=STEPS, seed=int(SEED), seeds=seeds,
                       gen_id=gen_id, batch_total=BATCH, note="encoding control image",
                       **plan.at("control image"))
            _ll = get_lllite(_lllite.get("model"))
            lllite_info = {
                "w": _ll["w"],
                "cond_emb": lllite_cond_emb(_ll, _ctl_image, H, W,
                                            aspect=_lllite.get("aspect", "letterbox")),
                "aspect": _lllite.get("aspect", "letterbox"),
                "strength": float(_lllite.get("strength", 1.0)),
                "_base": float(_lllite.get("strength", 1.0)),
                "start_percent": float(_lllite.get("start_percent", 0.0)),
                "end_percent": float(_lllite.get("end_percent", 1.0)),
                "model": os.path.basename(_ll["path"]),
                "blocks": int(_ll["config"].block_count),
            }
            # SnapRef's predictor reads its own cfg dict, so hang LLLite off it when both
            # are requested — one forward then applies pose control and the reference.
            _snap["_lllite"] = lllite_info
        regional_specs = d.get("regional") or d.get("regions") or []
        regional_info = []
        regional_schedule = (anima_regional.normalize_schedule(
            regional_specs, maximum=16, common=d.get("common")) if regional_specs else [])
        regional_active_key = None
        regional_active = {}
        if regional_specs:
            write_prog(stage="regional-text", step=0, steps=STEPS, seed=int(SEED), seeds=seeds,
                       gen_id=gen_id, batch_total=BATCH, note="encoding regional prompts",
                       **plan.at("regional prompts"))
            regional_info = prepare_regional(regional_specs, (H, W), STEPS, style, tags,
                                             int(SEED), _n, common=d.get("common"),
                                             global_snapref=(_snap or None))
            for _r in regional_info:
                if BATCH > 1:
                    _r["pos_ctxs"] = [jnp.repeat(c, BATCH, axis=0) for c in _r["pos_ctxs"]]
                    _r["neg_ctxs"] = [jnp.repeat(c, BATCH, axis=0) for c in _r["neg_ctxs"]]
            # Per-region LoRA stacks live in host RAM until their region opens; loading
            # here (not at activation) is what lets the whole request share one compiled
            # structure. A region with no LoRA keeps the plain forward.
            _region_lora_keys, _region_lora_note = _resolve_region_loras(
                regional_info, int(getattr(transformer, "layers", 28) or 28))
            _lora_note = {**_lora_note, **_region_lora_note}
            for _r, _k in zip(regional_info, _region_lora_keys):
                _r["_lora_key"] = _k
        # (B,512,1024), pad (B,1,H,W). The padding mask is concatenated channel-wise inside the
        # transformer, so its batch dim must equal the latents' batch dim.
        latents = jnp.asarray(np.concatenate(
            [np.random.default_rng(s).standard_normal((1, 16, 1, H // 8, W // 8)).astype(np.float32)
             for s in seeds], axis=0))
        pad = jnp.zeros((BATCH, 1, H, W), dtype=jnp.float32)
        # prompt_states / prompt_switches belong in `common` so every later record
        # (denoise, done, error) carries them. Writing them only on the intermediate
        # "text-encoded" record left the FINAL record with None, which is exactly the
        # record the UI and the archive sidecar read.
        common = dict(steps=STEPS, seed=int(SEED), seeds=seeds, gen_id=gen_id,
                      batch_total=BATCH, prompt_states=prompt_states,
                      prompt_switches=prompt_switches, **_lora_note)
        public_info = {k: v for k, v in snap_info.items() if not str(k).startswith("_")}
        common["snapref"] = public_info
        if (BATCH, H, W) not in _tf_compiled:
            log(f"new transformer shape batch={BATCH} {H}x{W}: XLA compile on first step")
            write_prog(stage="compiling", step=0, note=f"transformer {BATCH}x{W}x{H}",
                       **common, **_pv_state(), **plan.at("denoise"))
        # An interrupt is a file the client creates; checked every step so a stop
        # lands within ~1 step (~0.5 s) instead of finishing the whole run.
        try:
            if os.path.exists(INTERRUPT_PATH):
                os.remove(INTERRUPT_PATH)
        except OSError:
            pass

        d0 = time.perf_counter()
        prev_total = 0.0
        first_s = 0.0
        _interrupted = False
        # Pixel decode needs the final timestep's (x_t, features), captured on the last step
        # so nothing earlier in the loop changes. Pixel is the default decode path; the VAE
        # is the fallback when no head resolves.
        _want_pixel = (str(d.get("decode") or DECODE_MODE).strip().lower() == "pixel")
        # Fraction of the schedule at which regional routing stops (1.0 = whole run).
        try:
            _reg_end = float(d.get("regional_end") or os.environ.get(
                "ANIMA_REGIONAL_END_PERCENT") or 1.0)
        except (TypeError, ValueError):
            _reg_end = 1.0
        _reg_end = min(1.0, max(0.0, _reg_end))
        if _want_pixel:
            # Resolve the head up front: a missing/!x1/RGBA head must degrade to the VAE
            # instead of failing the run 20 steps in, and failing early keeps the error text
            # in the log next to the request rather than inside the decode handler.
            try:
                get_pixel_head(d.get("pixel_head"))
            except Exception as _pe:
                log(f"pixel decode unavailable ({type(_pe).__name__}: {_pe}); "
                    f"falling back to VAE")
                _want_pixel = False
        x_last = None
        f_last = None
        for i in range(STEPS):
            if os.path.exists(INTERRUPT_PATH):
                try:
                    os.remove(INTERRUPT_PATH)
                except OSError:
                    pass
                _interrupted = True
                log(f"INTERRUPT at step {i}/{STEPS}; aborting before decode")
                write_prog(stage="interrupted", step=i, steps=STEPS,
                           **plan.at("denoise", i / max(1, STEPS)),
                           **common, **_pv_state())
                break
            context = pos_ctxs[pos_map[i]]
            neg_context = neg_ctxs[neg_map[i]]
            # Regional routing can stop early: structural composition is decided in the
            # first fraction of the schedule, so running per-region prediction to the last
            # step is mostly wasted compute. `regional_end` (0..1) closes the window for
            # regions that carry no schedule of their own; a region with an explicit
            # start/end keeps it and is never shortened by this value.
            # A regional set that fully tiles the canvas makes the base prediction
            # algebraically redundant: the blend below cancels `pred` on every covered
            # pixel, so running the base CFG pair is pure wasted compute. Decide before
            # paying for it -- but only when coverage is genuinely complete.
            _active_key = (anima_regional.active_indices(regional_schedule, i, STEPS, _reg_end)
                           if regional_specs else ())
            _skip_base = bool(
                regional_specs and REGIONAL_FAST and _active_key
                and anima_regional.full_coverage(
                    [regional_schedule[x] for x in _active_key], H // 8, W // 8))
            if lllite_info:
                # Workflow semantics: the control is active only inside
                # [start_percent, end_percent] of the schedule, expressed via sigma.
                lllite_info["strength"] = (lllite_info["_base"]
                                           if anima_lllite.active_at(
                                               float(sigmas[i]), lllite_info["_base"],
                                               lllite_info["start_percent"],
                                               lllite_info["end_percent"])
                                           else 0.0)
            if _skip_base:
                pred = None
            elif snap_info:
                pred = snapref_cfg_prediction(latents, jnp.asarray(np.float32(timesteps[i])),
                                              context, neg_context, pad, GUIDANCE, _snap)
            elif lllite_info:
                pred = lllite_cfg_prediction(latents, jnp.asarray(np.float32(timesteps[i])),
                                             context, neg_context, pad, GUIDANCE, lllite_info)
            else:
                pred = cfg_prediction(latents, jnp.asarray(np.float32(timesteps[i])),
                                      context, neg_context, pad, GUIDANCE)
            if regional_specs:
                if _active_key != regional_active_key:
                    _new_set = set(_active_key)
                    _old_set = set(regional_active_key or ())
                    _leaving = _old_set - _new_set
                    _entering = _new_set - _old_set
                    # Release only regions that just ended. Banks that remain active
                    # across a transition keep their K/V and are not re-encoded.
                    for _ri in _leaving:
                        _old = regional_info[_ri]
                        _old_snap = _old.get("snapcfg") or {}
                        _old_snap.pop("_kv", None)
                        _old_snap.pop("_sizes", None)
                        _old_snap.pop("_weights", None)
                        # The combined adapter+LoRA tree is a device array the size of a
                        # full tree; dropping it here is what keeps only the OPEN regions'
                        # LoRAs resident.
                        _old_snap.pop("_lora_combined", None)
                        _old.pop("_lora_tree", None)
                        if _old.get("_lora_key"):
                            _LORA_TREES.release(_old["_lora_key"])
                        regional_active.pop(_ri, None)
                    if _leaving:
                        _SNAPREF_STATE["kv"] = None
                        gc.collect()
                    for _ri in sorted(_entering):
                        _entry = regional_info[_ri]
                        _key = _entry.get("_lora_key")
                        if _key and _entry.get("_lora_tree") is None:
                            _entry["_lora_tree"] = _LORA_TREES.attach(_key)
                            log(f"region {_ri + 1}: LoRA tree on device "
                                f"({anima_lora_runtime.tree_bytes(_entry['_lora_tree']) / 2**20:.1f} MB)")
                        _snapcfg = _entry.get("snapcfg")
                        if _snapcfg and _snapcfg.get("images"):
                            _info = prepare_snapref(_snapcfg, (H, W), lora_key=_key)
                            _snapcfg["_sizes"] = _info["sizes"]
                            _snapcfg["_weights"] = _info["weights"]
                        regional_active[_ri] = _entry
                    regional_active_key = _active_key
                    if _active_key:
                        _tokens = sum(sum(x.get("snapcfg", {}).get("_sizes", []))
                                      for x in regional_active.values())
                        log(f"regional active at step {i+1}: regions {_active_key}; "
                            f"{_tokens} ref tokens ({len(_entering)} entered, {len(_leaving)} released)")
                _SNAPREF_STATE["kv"] = _snap.get("_kv")
            if regional_active:
                _reg_t = jnp.asarray(np.float32(timesteps[i]))
                _has_base = pred is not None
                _reg_delta = jnp.zeros(
                    (latents.shape[0], latents.shape[1], latents.shape[2],
                     H // 8, W // 8), dtype=jnp.float32)
                _reg_mass = jnp.zeros((1, 1, 1, H // 8, W // 8), dtype=jnp.float32)
                for _ri, _region in regional_active.items():
                    _region["_step"] = i
                    _mask_np = (anima_regional.mask_file_mask(_region, H // 8, W // 8, (H, W))
                               if _region.get("mask") else
                               anima_regional.box_mask(_region, H // 8, W // 8))
                    _mask = jnp.asarray(_mask_np, dtype=jnp.float32)
                    # With a base global SnapRef plus regional references, each region's cfg
                    # uses its own cache. No reference state is retained after stage changes.
                    _branch = regional_prediction(latents, _reg_t, pad, GUIDANCE, _region).astype(jnp.float32)
                    # With a skipped base there is nothing to subtract from: sum the masked
                    # branches and normalize, which is exactly what the base-containing
                    # expression collapses to wherever coverage is complete.
                    _reg_delta = _reg_delta + _mask * (
                        _branch if not _has_base else (_branch - pred.astype(jnp.float32)))
                    _reg_mass = _reg_mass + _mask
                _blend = _reg_delta / jnp.maximum(_reg_mass, 1.0)
                pred = _blend if not _has_base else pred.astype(jnp.float32) + _blend
            sigma_next = sigmas[i + 1] if i + 1 < STEPS else 0.0
            if _want_pixel and i == STEPS - 1:
                x_last = latents
                f_last = pixel_features(latents, jnp.asarray(np.float32(timesteps[i])),
                                        context, neg_context, pad, GUIDANCE,
                                        _snap if snap_info else None)
            latents = latents + (jnp.asarray(np.float32(sigma_next - sigmas[i]))) * pred
            latents.block_until_ready()
            step_s = time.perf_counter() - d0 - prev_total
            if i == 0:
                first_s = step_s
                _tf_compiled.add((BATCH, H, W))
            # ms/step excludes step 1 (which carries any XLA compile) and preview decodes.
            ms = round((step_s - first_s) / i * 1000.0, 1) if i > 0 else round(step_s * 1000.0, 1)
            if i % 2 == 0 or i == STEPS - 1:
                write_prog(stage="denoise", step=i + 1, ms_per_step=ms, guidance=GUIDANCE,
                           **common, **_pv_state(),
                           **plan.at("denoise", (i + 1) / max(1, STEPS)))
            if PREV_EVERY and not prev_giveup and ((i + 1) % PREV_EVERY == 0 or i == STEPS - 1):
                # A failed preview must never be silent: the old handler logged one line and
                # carried on, so the UI showed snap=None forever behind a healthy status line
                # and a normal "done". Every outcome is now counted and published to the
                # progress JSON (preview_ok / preview_fails / preview_error / preview_gaveup).
                # _pv_stage records which half failed, so a full disk or a PIL/grid error is
                # not reported to the client as a VAE decode failure. Guessing it from the
                # traceback text would mislabel it the moment a frame mentions "decode".
                _pv_t0 = time.perf_counter()
                _pv_stage = "decode"
                try:
                    if (H, W) not in _vae_compiled and (H, W) not in _vae_failed:
                        write_prog(stage="compiling", step=i + 1, note=f"VAE decode {W}x{H}",
                                   **common, **_pv_state(),
                                   **plan.at("denoise", (i + 1) / max(1, STEPS)))
                    _imgs = decode_latents(latents)
                    _pv_stage = "preview write"
                    save_u8(make_grid_u8(_imgs), SNAP_PATH)
                    _vae_compiled.add((H, W))
                    # ALL preview wall time, success or failure, is charged to prev_total.
                    # Otherwise a failed attempt's ~50s XLA compile lands in denoise_s and
                    # inflates ms_per_step, the figure the perf docs quote.
                    prev_total += time.perf_counter() - _pv_t0
                    prev_ok += 1
                    prev_fail = 0
                    prev_err = ""      # a recovered preview must not keep reporting failure
                    write_prog(stage="denoise", step=i + 1, preview_step=i + 1,
                               preview_s=round(prev_total, 2), ms_per_step=ms,
                               guidance=GUIDANCE, **common, **_pv_state(),
                               **plan.at("denoise", (i + 1) / max(1, STEPS)))
                except Exception as _e:
                    prev_total += time.perf_counter() - _pv_t0
                    prev_fail += 1
                    prev_fails_total += 1
                    prev_err = f"{type(_e).__name__}: {str(_e)[:200]}"
                    _vae_failed.add((H, W))
                    log(f"preview failed at step {i+1} during {_pv_stage} "
                        f"({type(_e).__name__}): {_e}\n" + traceback.format_exc())
                    if prev_fail >= 2:
                        prev_giveup = True
                        log(f"previews disabled after {prev_fail} consecutive failures; "
                            f"denoise continues to completion")
                    write_prog(stage="denoise", step=i + 1, ms_per_step=ms,
                               guidance=GUIDANCE, **common, **_pv_state(),
                               **plan.at("denoise", (i + 1) / max(1, STEPS)))
        latents.block_until_ready()
        if _interrupted:
            # Skip the VAE decode entirely: the run was cancelled, so producing
            # (and writing) an image would be misleading.
            clear_snapref_runtime()
            write_req(_json_public({**d, "go": False, "status": "interrupted"}))
            last_mtime = os.path.getmtime(REQ_PATH)
            return False
        denoise_s = time.perf_counter() - d0 - prev_total
        write_prog(stage="decode", step=STEPS, **common, **_pv_state(), **plan.at("decode"))
        v0 = time.perf_counter()
        if _want_pixel and x_last is not None and f_last is not None:
            u8s = pixel_decode_images(f_last, x_last, d.get("pixel_head"))
            decode_kind = "pixel"
            log(f"pixel decode: {len(u8s)} image(s) via {os.path.basename(get_pixel_head(d.get('pixel_head'))[2]['path'])}")
        else:
            if _want_pixel:
                log("pixel decode requested but no final-step capture; falling back to VAE")
            u8s = decode_latents(latents)
            _vae_compiled.add((H, W))
            decode_kind = "vae"
        stem, ext = os.path.splitext(OUT)
        ext = ext or ".png"
        if BATCH == 1:
            images = [OUT]
            save_u8(u8s[0], OUT)
        else:
            images = []
            for k, u in enumerate(u8s, start=1):
                per = f"{stem}_batch{k}{ext}"
                save_u8(u, per)
                images.append(per)
            save_u8(make_grid_u8(u8s), OUT)
            log(f"batch grid saved to {OUT}")
        decode_s = time.perf_counter() - v0
        total_s = time.perf_counter() - g0
        log(f"GEN DONE {OUT} {H}x{W} batch {BATCH} seeds {seeds[0]}..{seeds[-1]} "
            f"denoise {denoise_s:.1f}s decode {decode_s:.1f}s total {total_s:.1f}s")
        write_prog(stage="done", step=STEPS, out=OUT, grid=OUT, images=images,
                   **plan.finished(),
                   elapsed_s=round(total_s, 1), denoise_s=round(denoise_s, 1),
                   decode_s=round(decode_s, 1), height=H, width=W, hbm=hbm_stats(),
                   decode_kind=decode_kind, **common, **_pv_state())
        write_req(_json_public({**d, "go": False, "status": "done",
                                "elapsed_s": round(total_s, 1)}))
        clear_snapref_runtime()
    except Exception as _err:
        clear_snapref_runtime()
        log("gen raised:\n" + traceback.format_exc())
        # The preview state must survive into the error record too: a run that OOMs during
        # the final decode used to lose the fact that previews had already failed.
        write_prog(stage="error", gen_id=gen_id, error=f"{type(_err).__name__}: {str(_err)[:300]}",
                   **_pv_state())
        try:
            write_req(_json_public({**d, "go": False, "status": "error"}))
        except Exception:
            pass
    finally:
        # Cleared on every exit path, including the interrupted `continue`.
        _RUN_ACTIVE["on"] = False
    return True


def serve():
    """Watch for requests and handle them, one at a time, until the process dies."""
    global _pv_expected, prev_err, prev_fail, prev_fails_total, prev_giveup, prev_ok, last_mtime, last_gen_id
    while True:
        _HEARTBEAT["t"] = time.time()
        try:
            mt = os.path.getmtime(REQ_PATH)
        except FileNotFoundError:
            time.sleep(1.0)
            continue
        if mt == last_mtime:
            time.sleep(0.5)
            continue
        last_mtime = mt
        try:
            req = json.load(open(REQ_PATH))
        except Exception as e:
            log(f"bad request json: {e}")
            continue
        if not req.get("go"):
            continue
        d = default_req(); d.update({k: v for k, v in req.items() if k != "go"})
        # Every progress record carries the id of the request that produced it. Without it a
        # client cannot tell its own result from a previous run's: the UI polled the progress
        # file, found the leftover stage="done" record, and returned the previous image
        # instantly instead of waiting for the request it had just submitted.
        gen_id = str(d.get("gen_id") or "")
        if gen_id and gen_id == last_gen_id:
            # Already ran this exact request (a duplicate write or a re-touched file).
            log(f"ignoring request gen_id {gen_id}: already handled")
            write_req(_json_public({**d, "go": False, "status": "duplicate"}))
            last_mtime = os.path.getmtime(REQ_PATH)
            continue
        last_gen_id = gen_id
        write_req(_json_public({**d, "go": False, "status": "running"}))

        # --- hot LoRA swap: same process, no restart, no recompile -----------------
        # transformer_forward takes the params as a jitted argument, so replacing the
        # weight arrays reuses the compiled executable (asserted in
        # anima_tpu_project/ops/xla_cache_bench.py, weight_swap -> reused_executable).
        if d.get("lora_swap") is not None:
            specs = [(str(it.get("path", "")), float(it.get("scale", 1.0)))
                     for it in (d.get("lora_swap") or [])
                     if str(it.get("path", "")).strip()]
            try:
                stats, secs, t_merge, t_put = swap_loras(specs)
                write_prog(stage="lora-swapped", step=0, gen_id=gen_id,
                           swap_seconds=round(secs, 3),
                           merge_seconds=round(t_merge, 3),
                           put_seconds=round(t_put, 3),
                           merged=stats.get("merged"), skipped=stats.get("skipped"),
                           loras=[{"path": p, "scale": s} for p, s in specs],
                           # A standalone swap is its own request: one unit, already done.
                           phase="lora merge", done_units=1, total_units=1)
                write_req({**d, "go": False, "status": "swapped",
                           "swap_seconds": round(secs, 3)})
            except Exception:
                log("LoRA swap failed:\n" + traceback.format_exc())
                write_prog(stage="error", step=0, gen_id=gen_id,
                           error="lora swap failed")
                write_req(_json_public({**d, "go": False, "status": "error"}))
            last_mtime = os.path.getmtime(REQ_PATH)
            continue
        # Reset before the FIRST record of this request, so a client polling "starting" can
        # never see the previous request's preview_gaveup / preview_error.
        prev_ok = 0
        prev_fail = 0
        prev_fails_total = 0
        prev_err = ""
        prev_giveup = False
        _pv_expected = 0
        # Clean up any interrupt left over from a previous, already-aborted run so it
        # cannot kill the next one.
        try:
            if os.path.exists(INTERRUPT_PATH):
                os.remove(INTERRUPT_PATH)
        except OSError:
            pass

        write_prog(stage="starting", step=0, steps=d.get("steps", 30), gen_id=gen_id,
                   **_pv_state())
        last_mtime = os.path.getmtime(REQ_PATH)
        # Tell the stall watchdog a run is in flight: a long denoise step is not a stall.
        _RUN_ACTIVE["on"] = True
        if handle_request(d, gen_id):
            last_mtime = os.path.getmtime(REQ_PATH)


def boot():
    """Load the models and compile the executables. Called once, before serve().

    Nothing above this line runs on import, so the module can be imported by tests
    without pulling 6.6 GB of weights.
    """
    # The module-level state this function fills in. One statement is unavoidable here
    # (Python needs a global declaration per name), so keep it grouped and readable.
    global CROOT, DECODE_MODE, INTERRUPT_PATH, LOG, LORA_DIRS, PIXEL_DIRS
    global PIXEL_HEAD_DEFAULT, PROG_PATH, PROMPT_STYLE, REGIONAL_FAST, REQ_PATH
    global SNAPREF_DIRS, SNAP_PATH, STALL_IDLE_S, _ARMED, _HEARTBEAT, _LLLITE_CACHE
    global _LORA_SPECS, _PIXEL_HEADS, _PIXEL_TAP, _RUN_ACTIVE, _SNAPREF_ACTIVE_ADAPTER
    global _SNAPREF_ADAPTERS, _SNAPREF_ENC, _SNAPREF_ENC_CACHE, _SNAPREF_ENC_KEY
    global _SNAPREF_HOST_CACHE, _SNAPREF_HOST_CACHE_MAX, _SNAPREF_RECORDER
    global _SNAPREF_STATE, _T_PARAMS_PRISTINE, _pv_expected, _t5, _tf_compiled
    global _vae_compiled, _vae_failed, cond_params, conditioner, last_gen_id, last_mtime
    global prev_err, prev_fail, prev_fails_total, prev_giveup, prev_ok, qwen3_jit
    global qwen3_model, qwen3_params, t_params, tok, transformer, vae

    # Content root. Colab keeps the historical /content; ANIMA_CONTENT_ROOT lets the same
    # script run (and be tested) on a normal machine without touching any other default.
    CROOT = os.environ.get("ANIMA_CONTENT_ROOT", "/content")
    LOG = open(os.path.join(CROOT, "anima_server.log"), "a", buffering=1)

    log("=== SERVER boot: imports ===")
    # Diagnostic only: exit=False so the watchdog can never kill a long-lived server.
    # It dumps the live stack of every thread once, which is what localizes a stall.
    #
    # faulthandler writes to a *file descriptor*, so it needs stderr to have fileno(). Inside a
    # Jupyter kernel (ipykernel's OutStream) it does not, and the call raises UnsupportedOperation
    # -- which used to take the whole boot down, making the runtime unrunnable from a notebook
    # cell even though Colab is the documented environment. Absence of the watchdog is acceptable;
    # failing to start is not.
    try:
        faulthandler.dump_traceback_later(int(os.environ.get("ANIMA_SERVER_TIMEOUT_S", "1800")), exit=False)
    except (io.UnsupportedOperation, AttributeError, ValueError, OSError) as _fh_err:
        log(f"stall watchdog unavailable ({type(_fh_err).__name__}: {_fh_err}); continuing without it")
    # A dump on SIGUSR1 lets a stall be inspected without killing the process:
    #   kill -USR1 <pid>   -> every thread's stack goes to the log.
    try:
        import signal as _signal
        faulthandler.register(_signal.SIGUSR1, all_threads=True)
    except Exception:
        pass
    jax.config.update("jax_default_matmul_precision", "BF16_BF16_F32")

    # Persistent XLA executable cache: the 52s VAE + 16s transformer warmup
    # compiles are pure compile cost, keyed on SHAPES not weight values, so a
    # server reboot (LoRA Apply, watchdog restart) can load them instead of
    # recompiling. The cache key includes JAX/libtpu versions + topology, so a
    # fresh VM allocation recompiles once — that is expected and cheap-ish.
    # Drive is used ONLY when actually mounted (cold_start / anima_job do not
    # mount it, and an unmounted makedirs would silently create a dead local
    # directory under /content); otherwise fall back to the VM-local path, which
    # still spans server reboots within this VM's life.
    XLA_CACHE = os.environ.get("ANIMA_XLA_CACHE", "")
    # One Drive tree for both caches: /content/drive/MyDrive/anima_cache/{hf,xla}.
    # This default only exists so a forgotten env var cannot silently lose the
    # cache; the agenda sets ANIMA_XLA_CACHE explicitly. The pre-unification
    # /content/drive/MyDrive/anima_xla_cache stays readable as a fallback so
    # entries written before the tree was unified are not thrown away.
    DRIVE_XLA = "/content/drive/MyDrive/anima_cache/xla"
    LEGACY_DRIVE_XLA = "/content/drive/MyDrive/anima_xla_cache"
    if not XLA_CACHE:
        if os.path.isdir("/content/drive/MyDrive"):
            XLA_CACHE = DRIVE_XLA
        elif os.path.isdir(LEGACY_DRIVE_XLA):
            XLA_CACHE = LEGACY_DRIVE_XLA
        else:
            XLA_CACHE = "/content/anima_xla_cache"
    try:
        os.makedirs(XLA_CACHE, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", XLA_CACHE)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        _persistent = XLA_CACHE.startswith("/content/drive/")
        log(f"XLA cache: {XLA_CACHE} (drive={_persistent} persistent={_persistent})")
        if not _persistent:
            # Loud on purpose: a silent fallback here means the ~68 s of warmup
            # compiles is paid every single session and nobody notices.
            log("XLA cache WARNING: NOT persistent -- this directory lives on the VM "
                "and is lost at the next allocation; set ANIMA_XLA_CACHE="
                + DRIVE_XLA + " to keep it")
    except Exception as e:
        log(f"XLA cache disabled ({type(e).__name__}: {e}); compiling every boot")
        XLA_CACHE = ""
    log("matmul precision: BF16_BF16_F32 (bf16 operands, fp32 accumulate; activations stay fp32)")

    log(f"devices: {jax.devices()}")
    log(f"HBM at boot: {hbm_stats()}")

    # ---------------------------------------------------------------------------
    # All weight conversion runs with CPU as the default device.
    #
    # The converters build their trees leaf-by-leaf with jnp.asarray. With the TPU as
    # the default device each leaf becomes its own host->TPU transfer: measured 227.9s
    # for the transformer instead of 60.6s. One explicit device_put at the end is far
    # cheaper, and it keeps the HBM peak at 3.91 GB instead of 10.21 GB.
    #
    # There is deliberately NO msgpack parameter cache here. Measured on the real tree,
    # flax_serialization.to_bytes + write costs 76s for the 6.6 GB stacked transformer
    # tree (45.9s serialize + 30.1s write) while re-converting the whole thing takes
    # ~10s, so caching is a net loss. The old VAE cache write was also a latent crash
    # ("TypeError: can not serialize 'State' object") that killed the server outright
    # whenever the cache was invalid.
    # ---------------------------------------------------------------------------
    # The project's Colab venv installs a TPU-only jax build, where jax.devices("cpu")
    # raises "Unknown backend cpu". Fall back to the default device so the host-side
    # weight conversion still runs (it just happens on the TPU device instead).
    try:
        _CPU = jax.devices("cpu")[0]
    except (RuntimeError, ValueError):
        _CPU = jax.devices()[0]
        log(f"no CPU backend in this jax build; host conversion uses {_CPU.device_kind}")

    REQ_PATH = os.path.join(CROOT, "anima_request.json")
    PROG_PATH = os.path.join(CROOT, "anima_progress.json")
    SNAP_PATH = os.path.join(CROOT, "anima_snap.png")
    # The client creates this file to cancel the running generation.
    INTERRUPT_PATH = os.path.join(CROOT, "anima_interrupt")

    t_all = time.perf_counter()
    # Weight cache: the two snapshot_download calls below used to hardcode
    # /content/hf_cache, which ignored HF_HOME entirely -- so weights pre-fetched
    # into Drive were never used and every session paid the ~5.6 GB download again.
    # ANIMA_HF_CACHE wins, then HF_HOME, then the old VM-local path.
    HF_CACHE = (os.environ.get("ANIMA_HF_CACHE") or os.environ.get("HF_HOME")
                or "/content/hf_cache")
    os.makedirs(HF_CACHE, exist_ok=True)
    log(f"weight cache (HF): {HF_CACHE} (persistent={HF_CACHE.startswith('/content/drive/')})")
    # Weight sources are overridable from the notebook's "links" cell via env; empty
    # = the standard Anima aesthetic family. Each is an HF repo id that
    # snapshot_download / from_pretrained can resolve (the base repo must carry the
    # tokenizer / text_encoder / t5_tokenizer subfolders the loader reads).
    BASE_REPO = os.environ.get("ANIMA_BASE_REPO", "circlestone-labs/Anima-Base-v1.0-Diffusers").strip()
    AESTHETIC_REPO = os.environ.get("ANIMA_AESTHETIC_REPO", "circlestone-labs/Anima").strip()
    AESTHETIC_FILE = os.environ.get("ANIMA_AESTHETIC_FILE",
                                    "split_files/diffusion_models/anima-aesthetic-v1.1.safetensors").strip()
    # Only these four subfolders are ever read back out of the base snapshot: the two
    # tokenizers, the Qwen3 text encoder (+ its config.json), and the VAE. The diffusers repo
    # also ships transformer/ (3.91 GB) and text_conditioner/ (269 MB), but this server takes
    # both from the single-file ComfyUI checkpoint (AESTHETIC_FILE), so downloading them is
    # ~4.18 GB of dead transfer on every cold session. ANIMA_BASE_FULL=1 restores the whole
    # snapshot for tooling that still reads the diffusers layout (generate_anima.py).
    BASE_PATTERNS = ["tokenizer/*", "t5_tokenizer/*", "text_encoder/*", "vae/*"]
    if os.environ.get("ANIMA_BASE_FULL", "").strip().lower() in ("1", "true", "yes"):
        BASE_PATTERNS = None
    log(f"weight sources: base={BASE_REPO} | aesthetic={AESTHETIC_REPO}/{AESTHETIC_FILE}")
    log(f"base fetch patterns: {BASE_PATTERNS or 'ALL (ANIMA_BASE_FULL)'}")
    snapshot_dir = snapshot_download(BASE_REPO, cache_dir=HF_CACHE, allow_patterns=BASE_PATTERNS)
    aesthetic_snapshot = snapshot_download(AESTHETIC_REPO, cache_dir=HF_CACHE,
                                           allow_patterns=[AESTHETIC_FILE])
    aesthetic_path = os.path.join(CROOT, os.path.basename(AESTHETIC_FILE))
    _src = os.path.join(aesthetic_snapshot, AESTHETIC_FILE)
    if not os.path.exists(aesthetic_path) or os.path.getsize(aesthetic_path) != os.path.getsize(_src):
        shutil.copyfile(_src, aesthetic_path)
    log(f"base weights at {snapshot_dir}")
    log(f"aesthetic transformer+conditioner: {aesthetic_path} ({os.path.getsize(aesthetic_path)/1e9:.2f} GB)")

    log("=== SERVER: torch tokenizer + TPU Qwen3 load (once) ===")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(BASE_REPO, subfolder="tokenizer")
    _t5 = _RawTokenizer.from_file(os.path.join(snapshot_dir, "t5_tokenizer", "tokenizer.json"))
    _t5.enable_padding(pad_id=0, pad_token="<pad>", length=512)
    _t5.enable_truncation(max_length=512)
    pc = HFAutoConfig.from_pretrained(BASE_REPO, subfolder="text_encoder")
    rope_theta = getattr(pc, "rope_theta", None) or pc.rope_parameters["rope_theta"]
    qcfg = FlaxQwen3Config(vocab_size=pc.vocab_size, hidden_size=pc.hidden_size,
        intermediate_size=pc.intermediate_size, num_hidden_layers=pc.num_hidden_layers,
        num_attention_heads=pc.num_attention_heads, num_key_value_heads=pc.num_key_value_heads,
        head_dim=getattr(pc, "head_dim", pc.hidden_size // pc.num_attention_heads),
        rms_norm_eps=pc.rms_norm_eps, rope_theta=rope_theta,
        max_position_embeddings=pc.max_position_embeddings, dtype=jnp.bfloat16,
        max_layer_to_run=None, is_causal=True)
    qwen3_model = FlaxQwen3Model(qcfg)
    qv = jax.eval_shape(qwen3_model.init, jax.random.key(0),
                        jax.ShapeDtypeStruct((1, 512), jnp.int32),
                        jax.ShapeDtypeStruct((1, 512), jnp.int32))
    with jax.default_device(_CPU):
        qwen3_params = load_and_convert_qwen3_weights(os.path.join(snapshot_dir, "text_encoder"), qv["params"], qcfg)
    del qv
    gc.collect()
    qwen3_params = jax.device_put(qwen3_params, jax.devices()[0])
    qwen3_jit = jax.jit(lambda p, ids, mask: qwen3_model.apply({"params": p}, ids, mask)[0])
    log(f"Qwen3 TPU model ready in {time.perf_counter()-t0:.1f}s; {hbm_stats()}")

    PROMPT_STYLE = (os.environ.get("ANIMA_PROMPT_STYLE", "comfy").strip().lower()
                    or "comfy")
    # T5 is our text encoder, and prompt-control documents BREAK as a no-op for T5;
    # CAT is the operator that actually splits/concatenates conditioning.

    # --- prompt control end ---

    log(f"text/Qwen3 TPU ready in {time.perf_counter()-t0:.1f}s")

    log("=== SERVER: conditioner ===")
    t0 = time.perf_counter()
    cond_cfg = AnimaTextConditionerConfig(dtype=jnp.float32, param_dtype=jnp.float32)
    conditioner = FlaxAnimaTextConditioner(cond_cfg)
    cv = jax.eval_shape(conditioner.init, jax.random.key(1),
                        jax.ShapeDtypeStruct((1, 8, 1024), jnp.float32),
                        jax.ShapeDtypeStruct((1, 8), jnp.int32))
    with jax.default_device(_CPU):
        cond_params = convert_anima_aesthetic_adapter_weights(aesthetic_path, cv["params"], dtype=jnp.float32)
    del cv
    gc.collect()
    log(f"conditioner converted in {time.perf_counter()-t0:.1f}s")

    log("=== SERVER: transformer (scan_blocks=True) ===")
    t0 = time.perf_counter()
    transformer = FlaxAnimaCosmosTransformer(layers=28, scan_blocks=True)
    # Shape-only init: the converters read .shape, never values, so eval_shape gives the
    # full parameter tree in ~0.2s with negligible RSS (vs ~40s and a multi-GB dummy tree).
    tv = jax.eval_shape(
        transformer.init, jax.random.key(2),
        jax.ShapeDtypeStruct((1, 16, 1, 8, 8), jnp.float32),
        jax.ShapeDtypeStruct((1,), jnp.float32),
        jax.ShapeDtypeStruct((1, 8, 1024), jnp.float32),
    )
    t_shape = time.perf_counter() - t0
    t0 = time.perf_counter()
    try:
        with jax.default_device(_CPU):
            t_params = convert_anima_aesthetic_weights(aesthetic_path, tv["params"],
                                                       dtype=jnp.bfloat16, num_layers=28)
    except Exception:
        log("transformer: conversion raised:\n" + traceback.format_exc())
        raise
    t_conv = time.perf_counter() - t0
    del tv
    gc.collect()
    log(f"transformer: eval_shape {t_shape:.2f}s + convert {t_conv:.1f}s")

    lora_specs = [(p, s) for p, s in _lora_specs() if os.path.exists(p)]
    missing = [(p, s) for p, s in _lora_specs() if not os.path.exists(p)]
    for p, _ in missing:
        log(f"WARNING: LoRA path not found, skipping: {p}")

    if lora_specs:
        log("merging %d LoRA(s): %s" % (len(lora_specs),
            ", ".join(f"{os.path.basename(p)}@{s}" for p, s in lora_specs)))
        t_lora0 = time.perf_counter()
        try:
            t_params, lora_stats = load_and_merge_anima_loras(
                t_params, lora_specs, dtype=jnp.bfloat16)
            log(f"LoRA merged: {lora_stats['merged']} layer-targets, "
                f"{lora_stats['skipped']} skipped | format={lora_stats.get('format')} "
                f"targets={lora_stats.get('targets')} "
                f"convention={lora_stats.get('convention')} "
                f"in {time.perf_counter()-t_lora0:.2f}s")
            # A partially applied LoRA still produces a plausible image, so an
            # unexpected skip count must be loud rather than silent.
            if lora_stats.get("skipped"):
                log(f"WARNING: {lora_stats['skipped']} layer-targets were skipped; "
                    f"the LoRA is only partially applied")
            for _d in lora_stats.get("details", [])[:10]:
                log(f"  lora: {_d}")
        except Exception:
            log("LoRA merge failed:\n" + traceback.format_exc())
            raise
    else:
        log("no LoRA configured (ANIMA_LORAS / ANIMA_LORA_PATH) or file not found")

    # What is merged into the weights right now. swap_loras maintains this; seeding
    # it from the boot spec matters because the diff below compares against it -- an
    # empty seed would make the first prompt re-merge a LoRA that is already loaded,
    # and would make a tag-free prompt look like it needed nothing when the boot
    # LoRA was still resident.
    _LORA_SPECS = list(lora_specs)

    # Directories scanned for <lora:name:scale> resolution. Both are accepted: the
    # UI's own folder and the one the benchmark tooling downloads into.
    LORA_DIRS = [d for d in (os.environ.get("ANIMA_LORA_DIR", "").strip(),
                             os.path.join(CROOT, "anima_lora"), os.path.join(CROOT, "loras")) if d]

    t0 = time.perf_counter()
    # Keep the as-booted tree alive on the host: it is what every later hot-swap
    # rebuilds from. jax.device_put does not consume the host arrays, so this holds
    # a reference rather than making a copy, and HBM is unchanged.
    _T_PARAMS_PRISTINE = t_params
    t_params = jax.device_put(t_params, jax.devices()[0])
    log(f"transformer params -> TPU in {time.perf_counter()-t0:.1f}s; {hbm_stats()}")

    log("=== SERVER: VAE ===")
    t0 = time.perf_counter()
    vae = AutoencoderKLWan(nnx.Rngs(0), dtype=jnp.bfloat16, weights_dtype=jnp.bfloat16)
    _st = nnx.state(vae, nnx.Param)
    _fs = dict(nnx.to_flat_state(_st))
    _ft = {k: v.value for k, v in _fs.items()}
    with jax.default_device(_CPU):
        _conv = load_qwen_image_vae(snapshot_dir, _ft)
        _cf = _flatten_dict(_conv)
        _cf_by_path = {"/".join(str(x) for x in k): v for k, v in _cf.items()}
        _nf, _miss = {}, []
        for _k, _vs in _fs.items():
            _p = "/".join(str(x) for x in _k)
            if _p in _cf_by_path:
                _nf[_k] = _vs.replace(jnp.asarray(_cf_by_path[_p], dtype=_vs.value.dtype))
            else:
                _miss.append(_p)
    assert not _miss, f"VAE merge incomplete: {_miss[:8]}"
    nnx.update(vae, nnx.State.from_flat_path(_nf))
    del _ft, _conv, _cf, _cf_by_path, _nf, _st, _fs
    gc.collect()
    log(f"vae converted+merged in {time.perf_counter()-t0:.1f}s")

    # --- SnapRef (reference adapter) -------------------------------------------------------
    # Nothing here runs unless a request carries "snapref".
    # A second module instance whose scan emits every layer's self-attention (k, v): the
    # reference pass needs those, the target pass does not, so they cannot share one instance.
    _SNAPREF_RECORDER = FlaxAnimaCosmosTransformer(layers=28, scan_blocks=True, record_kv=True)

    # --- LLLite control (ControlNet-LLLite: 3D pose / outline / regional) -------------------
    # Same opt-in shape as SnapRef: nothing here runs unless a request carries "lllite".
    _LLLITE_CACHE = {}

    # Exactly the control combinations the generate path supports. The definition lives in
    # anima_control_modes so the server and its tests cannot disagree about the rules.
    # "regional+lllite" is excluded on purpose: regional prediction replaces the base prediction
    # per region, so a whole-image control would be silently dropped rather than applied.
    assert SUPPORTED_CONTROL_COMBOS, "control-mode table must not be empty"

    # --- pixel head decoder (optional) ------------------------------------------------------
    # A 25M-parameter ConvNeXt readout over the input of the DiT's final_layer.linear. It
    # replaces the VAE decode, whose decoder activations are the single largest transient in a
    # 1024px run (~8.7 GB measured), with a small head plus one 2048-wide feature tensor.
    PIXEL_DIRS = [d for d in (os.environ.get("ANIMA_PIXEL_DIR", "").strip(),
                              os.path.join(CROOT, "anima_pixel_heads")) if d and os.path.isdir(d)]
    DECODE_MODE = (os.environ.get("ANIMA_DECODE") or "pixel").strip().lower()
    # Skip the base CFG pair when active regions fully tile the canvas (the blend cancels it
    # exactly). Kept switchable so the optimisation can be A/B'd against the old maths.
    REGIONAL_FAST = (os.environ.get("ANIMA_REGIONAL_FAST", "1").strip().lower()
                     not in ("0", "false", "no", "off"))
    PIXEL_HEAD_DEFAULT = (os.environ.get("ANIMA_PIXEL_HEAD") or "").strip()

    _PIXEL_TAP = FlaxAnimaCosmosTransformer(layers=28, scan_blocks=True, return_final_feat=True)
    _PIXEL_HEADS = {}

    _SNAPREF_ENC = {}
    _SNAPREF_ENC_CACHE = {}
    _SNAPREF_ENC_KEY = None

    # --- SnapRef session: reference prep + reference-aware CFG -------------------------------
    SNAPREF_DIRS = [d for d in (os.environ.get("ANIMA_SNAPREF_DIR", "").strip(),
                                os.path.join(CROOT, "anima_snapref"),
                                os.path.join(os.path.dirname(LORA_DIRS[0]), "snapref"))
                    if d]
    _SNAPREF_ADAPTERS = {}          # current adapter path -> SnapRefAdapter (lazy)
    _SNAPREF_ACTIVE_ADAPTER = None
    _SNAPREF_STATE = {"kv": None}   # cached reference K/V of the current run
    _SNAPREF_HOST_CACHE = {}         # key -> host-side prepared result; never TPU-resident
    _SNAPREF_HOST_CACHE_MAX = max(1, int(os.environ.get("ANIMA_SNAPREF_HOST_CACHE_MAX", "8")))

    # (batch, H, W) shapes the transformer has compiled for, (H, W) shapes the VAE has, and the VAE
    # shapes whose PREVIEW decode failed during the CURRENT request. A new shape means a one-time XLA
    # compile, which the UI is told about so it does not look frozen. _vae_failed is reset per request
    # on purpose: it exists so the give-up path stops re-advertising a compile for a shape that just
    # failed, NOT to blacklist that shape for the server's whole life -- a later request at the same
    # shape pays the same real compile and must still say so.
    _tf_compiled = set(); _vae_compiled = set(); _vae_failed = set()

    # Preview bookkeeping, at module level, with _pv_state() defined here rather than inside the
    # request body. The request loop is itself module level, so EVERY progress record can carry the
    # state -- including "starting" and the transformer "compiling" record, which fire before the
    # denoise loop, and "decode"/"error", which fire after it. A closure defined inside the request
    # body would raise NameError in the request's own error handler whenever a request died before
    # that def -- exactly the case where the client most needs to know whether previews had failed.
    #
    # preview_fails counts CONSECUTIVE failures (it drives the give-up policy) and resets on success;
    # preview_fails_total is cumulative, so a recovered transient failure still shows in "done".
    prev_ok = 0
    prev_fail = 0
    prev_fails_total = 0
    prev_err = ""
    prev_giveup = False
    _pv_expected = 0

    log("=== SERVER: warming executables at production shape (1024px) ===")
    try:
        t0 = time.perf_counter()
        # Warmup shape. Colab/TPU keeps 1024; ANIMA_WARMUP_PX lets the same script be exercised
        # at a smaller production shape (a CPU box cannot compile 1024px in reasonable time).
        # A request at a different size simply pays its own compile, exactly as before.
        _WPX = int(os.environ.get("ANIMA_WARMUP_PX", "1024"))
        _sched = FlaxFlowMatchScheduler()
        _st8 = FlowMatchSchedulerState.create()
        _sr = np.linspace(1.0, 1.0 / 4, 4).astype(np.float32)
        _st8 = _sched.set_timesteps(_st8, sigmas=jnp.asarray(_sr))
        _ts = np.asarray(_st8.timesteps); _sg = np.asarray(_st8.sigmas[:-1])
        # Warm the transformer at the real 1024px latent/pad shapes so the first user
        # generation does not pay the XLA compile.
        _lat = jnp.asarray(np.random.default_rng(0).standard_normal(
            (1, 16, 1, _WPX // 8, _WPX // 8)).astype(np.float32))
        _pad = jnp.zeros((1, 1, _WPX, _WPX), dtype=jnp.float32)
        # These dtypes must match the real generation path exactly or XLA compiles a
        # SECOND executable for the first real request. They did not: the real context
        # is bf16 (cast after the conditioner) and the real latents are fp32. Warmup
        # therefore warmed an fp32-context/fp32-latent signature the server never uses,
        # and the first generation paid both compiles again (~124s vs 21s measured).
        _ctx = jnp.zeros((1, 512, 1024), dtype=jnp.bfloat16)
        for _i in range(2):
            _pred = cfg_prediction(_lat, jnp.asarray(np.float32(_ts[_i])), _ctx, _ctx, _pad, 4.0)
            _sn = _sg[_i + 1] if _i + 1 < 4 else 0.0
            _lat = _lat + jnp.asarray(np.float32(_sn - _sg[_i])) * _pred
        _lat.block_until_ready()
        _tf_compiled.add((1, _WPX, _WPX))
        del _lat, _pad, _ctx, _pred
        gc.collect()
        log(f"warmup: transformer forward compiled+ran at {_WPX}px in {time.perf_counter()-t0:.1f}s; {hbm_stats()}")
        t0 = time.perf_counter()
        # Warm the decoder the default path will actually call. Pixel decode is the default, and
        # the VAE compile is the single most expensive part of boot (~52s at 1024px), so
        # compiling the VAE when every request decodes with the pixel head was a fixed boot tax
        # for an executable nobody runs. The VAE still compiles on first use for anyone who
        # selects it (or when no pixel head is installed), which is the pre-existing behaviour.
        if DECODE_MODE == "pixel":
            _ph_name = os.environ.get("ANIMA_PIXEL_HEAD", "") or ""
            _warmed = False
            if _ph_name:
                try:
                    _fn, _pp, _pinfo = get_pixel_head(_ph_name)
                    # Same shapes the real path uses (see pixel_decode_images): patchified
                    # latent tokens, not the raw (16, h, w) latent, and feats on the token grid.
                    _gh = (_WPX // 8) // 2
                    # Build the latent here: the transformer warmup above deletes `_lat` to
                    # free it, so reaching for that variable raised UnboundLocalError and the
                    # head was never warmed -- the first pixel decode then paid its own compile
                    # (9.2 s measured). This branch only runs when pixel decode is selected,
                    # which is why the bug hid until the default changed.
                    _wlat = anima_pixel_head.lat_patches(
                        jnp.zeros((16, 1, _WPX // 8, _WPX // 8), dtype=jnp.float32)[:, 0])
                    _wfeats = jnp.zeros((_gh, _gh, _pinfo["d_feat"]), dtype=jnp.float32)
                    _wimg = _fn(_pp, _wfeats, _wlat)
                    _wimg = jnp.clip(_wimg * 0.5 + 0.5, 0.0, 1.0)
                    _warr = np.asarray(jnp.transpose(_wimg, (1, 2, 0)))
                    # Deliberately NOT recorded in _vae_compiled: that set means "a real VAE
                    # decode executable exists for this size", and here only the pixel head was
                    # compiled. Stamping it made the first preview skip its "compiling VAE
                    # decode" status line while it silently paid the same ~52 s compile -- the
                    # boot tax reappeared mid-generation wearing a denoise status. Previews
                    # always decode through the VAE, so they must announce that compile.
                    _warmed = True
                    log(f"warmup: pixel decode compiled+ran at {_WPX}px in "
                        f"{time.perf_counter()-t0:.1f}s; out {_warr.shape}; {hbm_stats()}")
                    del _wlat, _wfeats, _wimg, _warr
                except Exception as _we:
                    log(f"warmup: pixel head warmup skipped ({type(_we).__name__}: {_we}); "
                        f"the first request will compile it")
            if not _warmed:
                log("warmup: no pixel head warmed; first decode will compile its own executable")
        else:
            # fp32, not bf16: the real latents entering decode_latents are fp32 (they come
            # from an fp32 noise tensor), and decode_latents derives latents_mean/std from
            # the latent dtype, so a bf16 warmup compiles an executable the server never
            # calls -- the first real preview then recompiled the VAE (~50s, matching this
            # warmup's own compile time).
            _wz = jnp.zeros((1, 16, 1, _WPX // 8, _WPX // 8), dtype=jnp.float32)
            _wv = decode_latents(_wz)
            log(f"warmup: VAE decode compiled+ran at {_WPX}px in {time.perf_counter()-t0:.1f}s; out {_wv[0].shape}; {hbm_stats()}")
            _vae_compiled.add((_WPX, _WPX))
            del _wz, _wv
        gc.collect()
        log(f"warmup done; executables compiled; host RSS {rss_gb():.2f} GB")
    except Exception:
        log("warmup raised:\n" + traceback.format_exc())
        raise

    log(f"SERVER READY total {(time.perf_counter()-t_all)/60:.1f} min; watching {REQ_PATH}")
    if XLA_CACHE:
        try:
            _n = len(os.listdir(XLA_CACHE))
        except Exception:
            _n = -1
        log(f"xla cache: {_n} entries at {XLA_CACHE}")
    write_prog(stage="ready", step=0, steps=0, gen_id="warmup")

    if not os.path.exists(REQ_PATH):
        write_req({**default_req(), "go": False})

    last_mtime = 0.0
    last_gen_id = ""          # id of the last request we actually ran

    # --- stall watchdog -----------------------------------------------------------------
    # Observed failure mode: the process stays alive and keeps the TPU, but stops picking
    # up new requests, with nothing in the log. A file mtime cannot be trusted to reappear,
    # so treat "main loop has not iterated for STALL_IDLE_S while no run is in flight" as a
    # stall: dump every thread's stack (so the cause is on record) and exit non-zero so the
    # supervisor restarts a healthy process instead of leaving a zombie on the device.
    _HEARTBEAT = {"t": time.time()}
    _RUN_ACTIVE = {"on": False}
    # Booting the model (transformer params, VAE merge, warmup) legitimately takes minutes
    # and does not touch the main loop, so the watchdog must not be armed until the loop is
    # actually watching for requests. Without this the watchdog kills the server mid-boot.
    _ARMED = {"on": False}
    STALL_IDLE_S = float(os.environ.get("ANIMA_STALL_IDLE_S", "180") or 180)

    try:
        _t = threading.Thread(target=_stall_watchdog, name="stall-watchdog", daemon=True)
        _t.start()
    except Exception as _e:
        log(f"stall watchdog unavailable ({type(_e).__name__}: {_e})")

    # Boot is finished and the loop is about to watch for requests: only now can a quiet
    # main loop be called a stall.
    _ARMED["on"] = True
    _HEARTBEAT["t"] = time.time()

if __name__ == "__main__":
    boot()
    serve()
