"""Small, backend-neutral contract helpers for scheduled Anima regional prompting.

A region is a normalized box plus a prompt schedule. The server owns the expensive
conditioning and SnapRef preparation; this module only validates the public shape,
selects active regions, and builds latent-grid masks.

LoRA in a region
----------------
A region may name its own LoRA stack, and unlike the global merge that stack is applied
at run time, so it can differ from box to box. Two spellings, both accepted:

  * `<lora:name:0.8>` inside the region's prompt or negative. The tag is stripped before
    the text is encoded -- leaving it in would feed the encoder literal "<lora:...>"
    tokens, which is exactly what used to happen to region prompts.
  * an explicit `lora` / `loras` field: a string ("a:0.8, b"), a list of strings, or a
    list of objects ({"name": "a", "scale": 0.8}).

Precedence is common block < prompt tags < explicit field, last one per name wins, which
matches how the global prompt treats a repeated tag. Names are NOT resolved here: this
module stays pure, and the server resolves them against the installed files.
"""
from __future__ import annotations

import math
from typing import Any

from maxdiffusion.anima_prompt_control import _LORA_SCALE_CLAMP, strip_lora_tags


class RegionalPromptError(ValueError):
  pass


def _finite(value: Any, name: str) -> float:
  if isinstance(value, bool):
    raise RegionalPromptError(f"{name} must be a number")
  try:
    result = float(value)
  except (TypeError, ValueError) as exc:
    raise RegionalPromptError(f"{name} must be a number") from exc
  if not math.isfinite(result):
    raise RegionalPromptError(f"{name} must be finite")
  return result


def _join(prefix: str, text: str) -> str:
  """Join a common prefix with per-region text, without stray separators."""
  prefix = (prefix or "").strip().rstrip(",")
  text = (text or "").strip().lstrip(",")
  if prefix and text:
    return f"{prefix}, {text}"
  return prefix or text


def _lora_pair(name, scale, where: str):
  name = str(name or "").strip()
  if not name:
    raise RegionalPromptError(f"{where}: LoRA name is empty")
  value = _finite(scale, f"{where} LoRA scale")
  if abs(value) > _LORA_SCALE_CLAMP:
    value = math.copysign(_LORA_SCALE_CLAMP, value)
  return name, float(value)


def _parse_lora_field(raw, where: str) -> list:
  """An explicit `lora`/`loras` field -> [(name, scale)]."""
  if raw in (None, "", []):
    return []
  if isinstance(raw, str):
    items = [x.strip() for x in raw.replace("\n", ",").split(",") if x.strip()]
  elif isinstance(raw, dict):
    items = [raw]
  elif isinstance(raw, (list, tuple)):
    items = list(raw)
  else:
    raise RegionalPromptError(f"{where} lora must be a string, object or list")
  out = []
  for item in items:
    if isinstance(item, str):
      name, _, scale = item.partition(":")
      out.append(_lora_pair(name, scale.strip() or 1.0, where))
    elif isinstance(item, dict):
      name = item.get("name") or item.get("path") or item.get("lora")
      out.append(_lora_pair(name, item.get("scale", 1.0), where))
    elif isinstance(item, (list, tuple)) and len(item) == 2:
      out.append(_lora_pair(item[0], item[1], where))
    else:
      raise RegionalPromptError(f"{where} lora entry {item!r} is not a name or an object")
  return out


def _merge_lora(*groups) -> list:
  """Last entry per name wins; names compare case-insensitively like filenames do."""
  merged = {}
  for group in groups:
    for item in group or []:
      if isinstance(item, dict):          # already-canonical entries from `common`
        name, scale = item.get("name"), item.get("scale", 1.0)
      else:
        name, scale = item
      merged[str(name).lower()] = (str(name), float(scale))
  return [{"name": name, "scale": scale} for name, scale in merged.values()]


def normalize_common(common: Any) -> dict:
  """Validate the shared prompt block that is prepended to every region.

  The quality preamble and artist tags belong to every region, but repeating them by
  hand is how halves drift apart. This carries them once and prepends them, so the
  CLI, the API and the UI all produce identical text. A LoRA tag in this block applies
  to every region; a region's own tag or field overrides it by name.
  """
  if not common or not isinstance(common, dict):
    return {"prompt": "", "negative_prompt": "", "lora": []}
  prompt, tags = strip_lora_tags(str(common.get("prompt", "") or ""))
  negative, _ignored = strip_lora_tags(str(common.get("negative_prompt", "") or ""))
  return {"prompt": prompt.strip(), "negative_prompt": negative.strip(),
          "lora": _merge_lora([(n, s) for n, s, _c in tags])}


def normalize_region(spec: Any, index: int = 0, common: dict = None) -> dict:
  """Validate one public region and return a canonical copy.

  ``box`` is normalized ``[x, y, width, height]``. Alternatively, ``mask``
  is a request-local PNG path, normalized by the API before the server sees it.
  ``start``/``end`` are schedule fractions; ``snapref`` is passed through.
  ``common`` (positive/negative) is prepended to this region's prompts.
  Returns ``None`` for a region explicitly switched off, so a disabled row in the
  UI costs nothing: it is never encoded and never runs.
  """
  if not isinstance(spec, dict):
    raise RegionalPromptError(f"region {index} must be an object")
  if spec.get("enabled") is False:
    return None
  common = common or {"prompt": "", "negative_prompt": "", "lora": []}
  prompt = _join(common.get("prompt", ""), spec.get("prompt", ""))
  negative = _join(common.get("negative_prompt", ""), spec.get("negative_prompt", ""))
  # Tags are stripped before encoding, exactly like the top-level prompt: a literal
  # "<lora:name:0.8>" would otherwise be tokenised into this region's conditioning and
  # look like a LoRA had been requested when nothing was applied.
  prompt, prompt_tags = strip_lora_tags(prompt)
  negative, _neg_tags = strip_lora_tags(negative)
  prompt, negative = prompt.strip(), negative.strip()
  if not prompt:
    raise RegionalPromptError(f"region {index} prompt is empty")
  lora_specs = _merge_lora(
      common.get("lora"),
      [(n, s) for n, s, _c in prompt_tags],
      _parse_lora_field(spec.get("lora") if spec.get("lora") is not None
                        else spec.get("loras"), f"region {index}"))
  mask = spec.get("mask")
  box = spec.get("box")
  if mask:
    canonical_box = None
  else:
    if isinstance(box, dict):
      values = [box.get(k) for k in ("x", "y", "w", "h")]
    elif isinstance(box, (list, tuple)) and len(box) == 4:
      values = list(box)
    else:
      raise RegionalPromptError(f"region {index} needs either mask or box [x, y, width, height]")
    x, y, w, h = (_finite(v, f"region {index} box[{n}]") for n, v in enumerate(values))
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and w > 0.0 and h > 0.0):
      raise RegionalPromptError(f"region {index} box must start in [0,1] and have positive size")
    if x + w > 1.0 or y + h > 1.0:
      raise RegionalPromptError(f"region {index} box extends outside the canvas")
    canonical_box = [x, y, w, h]
  start = _finite(spec.get("start", 0.0), f"region {index} start")
  end = _finite(spec.get("end", 1.0), f"region {index} end")
  # A region that carries a real window owns it; only unscheduled regions are bounded by
  # the request's global regional_end. "Scheduled" means a window narrower than the whole
  # run: the editor always emits start/end (defaults 0.0/1.0), so keying on mere presence
  # would make every UI region scheduled and silently disable regional_end. Stage-level
  # windows are injected into each region before this call, so an inherited stage window
  # counts as scheduling too -- the user asked for it explicitly.
  scheduled = (start > 0.0) or (end < 1.0)
  feather = _finite(spec.get("feather", 0.0), f"region {index} feather")
  strength = _finite(spec.get("strength", 1.0), f"region {index} strength")
  if not (0.0 <= start < end <= 1.0):
    raise RegionalPromptError(f"region {index} requires 0 <= start < end <= 1")
  if mask:
    if feather != 0.0:
      raise RegionalPromptError(f"region {index} feather belongs in the uploaded mask")
  elif not (0.0 <= feather <= 0.5):
    raise RegionalPromptError(f"region {index} feather must be between 0 and 0.5")
  if strength < 0.0:
    raise RegionalPromptError(f"region {index} strength cannot be negative")
  return {
    "prompt": prompt,
    "negative_prompt": negative,
    "lora": lora_specs,
    "box": canonical_box,
    "mask": str(mask) if mask else None,
    "start": start,
    "end": end,
    "scheduled": scheduled,
    "feather": feather,
    "strength": strength,
    "snapref": spec.get("snapref") if isinstance(spec.get("snapref"), dict) else None,
  }


def normalize_schedule(schedule: Any, maximum: int = 16, common: Any = None) -> list[dict]:
  """Flatten a stage schedule while preserving arbitrary interval overlap.

  Accepted forms:
    * legacy list of region objects;
    * {"stages": [{"id", "start", "end", "regions": [...]}]};
  Both may carry a shared ``common`` block whose prompt/negative is prepended to
  every region. Regions with ``enabled: false`` are dropped entirely.

  Empty stages are valid composition-only phases and produce no regional branch.
  Region intervals override stage bounds when explicitly supplied.
  """
  if schedule in (None, "", []):
    return []
  shared = normalize_common(common)
  if isinstance(schedule, dict):
    shared = normalize_common(schedule.get("common") or common)
  if isinstance(schedule, list):
    out = []
    for i, item in enumerate(schedule):
      region = normalize_region(item, i, shared)
      if region is None:
        continue
      region["stage_id"] = "legacy"
      out.append(region)
      if len(out) > maximum:
        raise RegionalPromptError(f"at most {maximum} regional prompts are supported")
    return out
  if not isinstance(schedule, dict) or not isinstance(schedule.get("stages"), list):
    raise RegionalPromptError("regional must be a list or an object with stages")
  out = []
  for stage_index, stage in enumerate(schedule["stages"]):
    if not isinstance(stage, dict):
      raise RegionalPromptError(f"stage {stage_index} must be an object")
    stage_id = str(stage.get("id", f"stage_{stage_index}")).strip() or f"stage_{stage_index}"
    start = _finite(stage.get("start", 0.0), f"stage {stage_index} start")
    end = _finite(stage.get("end", 1.0), f"stage {stage_index} end")
    if not 0.0 <= start < end <= 1.0:
      raise RegionalPromptError(f"stage {stage_id!r} requires 0 <= start < end <= 1")
    regions = stage.get("regions") or []
    if not isinstance(regions, list):
      raise RegionalPromptError(f"stage {stage_id!r} regions must be a list")
    for region_index, raw in enumerate(regions):
      if not isinstance(raw, dict):
        raise RegionalPromptError(f"stage {stage_id!r} region {region_index} must be an object")
      item = dict(raw)
      if "start" not in item:
        item["start"] = start
      if "end" not in item:
        item["end"] = end
      region = normalize_region(item, len(out), shared)
      if region is None:
        continue
      region["stage_id"] = stage_id
      out.append(region)
      if len(out) > maximum:
        raise RegionalPromptError(f"at most {maximum} regional prompts are supported")
  return out


def normalize_regions(regions: Any, maximum: int = 4) -> list[dict]:
  return normalize_schedule(regions, maximum=maximum)


def active_indices(regions: list[dict], step: int, steps: int,
                   default_end: float = 1.0) -> tuple[int, ...]:
  """Return the stable active-region key used for lazy stage activation."""
  return tuple(i for i, region in enumerate(regions)
               if active(region, step, steps, default_end))


def effective_end(region: dict, default_end: float = 1.0) -> float:
  """The end a region actually uses.

  An explicitly scheduled region owns its window; ``default_end`` (the request's
  ``regional_end``) only shortens regions that carry no schedule of their own.
  """
  if region.get("scheduled"):
    return region["end"]
  return min(region["end"], float(default_end))


def active(region: dict, step: int, steps: int, default_end: float = 1.0) -> bool:
  fraction = (int(step) + 1) / max(1, int(steps))
  end = effective_end(region, default_end)
  return region["start"] <= fraction < end or (
      step == int(steps) - 1 and fraction <= end
  )


def full_coverage(regions: list[dict], height: int, width: int, eps: float = 1e-6) -> bool:
  """True only when the active masks cover every latent cell with total mass >= 1.

  In that case the server's blend `pred + sum(m*(branch-pred))/max(sum(m),1)` cancels
  `pred` everywhere, so the base CFG pair can be skipped without changing the result.
  Anything less than complete coverage keeps the base prediction.
  """
  import numpy as np
  if not regions:
    return False
  total = None
  for region in regions:
    if region.get("mask"):
      mask = mask_file_mask(region, height, width, (height * 8, width * 8))
    else:
      mask = box_mask(region, height, width)
    total = mask if total is None else total + mask
  return bool(np.all(total >= 1.0 - eps))


def box_mask(region: dict, height: int, width: int):
  """Return normalized box-mask at latent grid resolution (5-D broadcast shape)."""
  import numpy as np
  x, y, w, h = region["box"]
  yy = (np.arange(int(height), dtype=np.float32) + 0.5) / max(1, int(height))
  xx = (np.arange(int(width), dtype=np.float32) + 0.5) / max(1, int(width))
  dx = np.minimum(xx - x, x + w - xx)
  dy = np.minimum(yy - y, y + h - yy)
  inside = np.minimum(dy[:, None], dx[None, :])
  feather = float(region.get("feather", 0.0))
  if feather <= 0.0:
    mask = (inside >= 0.0).astype(np.float32)
  else:
    mask = np.clip(inside / feather, 0.0, 1.0).astype(np.float32)
  return mask[None, None, None, :, :] * float(region.get("strength", 1.0))


def mask_file_mask(region: dict, height: int, width: int, canvas_hw):
  """Load an explicit grayscale mask and nearest-resize it to latent resolution."""
  from PIL import Image
  import numpy as np
  path = region.get("mask")
  if not path:
    raise RegionalPromptError("region has no mask path")
  try:
    with Image.open(path) as image:
      image = image.convert("L")
      if image.size != (int(canvas_hw[1]), int(canvas_hw[0])):
        raise RegionalPromptError(
            f"mask dimensions {image.size} do not match canvas {(int(canvas_hw[1]), int(canvas_hw[0]))}")
      image = image.resize((int(width), int(height)), Image.Resampling.NEAREST)
      array = np.asarray(image, dtype=np.float32) / 255.0
  except RegionalPromptError:
    raise
  except Exception as exc:
    raise RegionalPromptError(f"cannot read region mask {path!r}: {exc}") from exc
  return array[None, None, None, :, :] * float(region.get("strength", 1.0))
