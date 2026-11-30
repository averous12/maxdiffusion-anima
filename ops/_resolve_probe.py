"""Exercise the real `_resolve_region_loras` from pipeline.py against the real LoRA file.

The function is lifted out of the server source with AST (importing pipeline boots the
server) and run with the real prompt_control module and a real LoraTreeCache. It answers
the part unit tests of the model layer cannot: do region *names* land on the right files,
do two regions naming the same stack share one tree, and does an unknown name stay a
reported miss instead of turning into a crash or a silent no-op.
"""
from __future__ import annotations

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import maxdiffusion.anima_prompt_control as pc  # noqa: E402
from maxdiffusion.models import anima_lora_runtime as rt  # noqa: E402

PIPELINE = os.path.join(ROOT, "src", "maxdiffusion", "runtime", "pipeline.py")
LORA = os.environ.get(
    "ANIMA_TEST_LORA",
    r"E:/Workspace/colab/anima_lora/civitai/anima-aesthetic-v1.0-lora-adaptive.safetensors")


def _load():
    src = open(PIPELINE, encoding="utf-8").read()
    tree = ast.parse(src)
    chunk = next(ast.get_source_segment(src, n) for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name == "_resolve_region_loras")
    cache = rt.LoraTreeCache()
    logs = []
    ns = {
        "os": os, "prompt_control": pc, "anima_lora_runtime": rt,
        "_LORA_TREES": cache, "LORA_DIRS": [os.path.dirname(LORA)],
        "installed_lora_files": lambda: [LORA],
        "log": logs.append,
    }
    exec(compile(chunk, "<resolve>", "exec"), ns)
    return ns["_resolve_region_loras"], cache, logs


def run():
    out = []
    if not os.path.isfile(LORA):
        return [("real LoRA file present", False, LORA)]
    fn, cache, logs = _load()
    stem = os.path.splitext(os.path.basename(LORA))[0]
    regions = [
        {"prompt": "a", "lora": [{"name": stem, "scale": 0.8}]},   # by filename stem
        {"prompt": "b", "lora": [{"name": stem, "scale": 0.8}]},   # same stack
        {"prompt": "c", "lora": []},                               # none
        {"prompt": "d", "lora": [{"name": "missing_lora", "scale": 1.0}]},  # unknown
    ]
    keys, note = fn(regions, 28)
    out.append(("same stack on two regions -> one cache key",
                keys[0] is not None and keys[0] == keys[1], str(keys[0])[:24]))
    out.append(("region with no LoRA -> no key", keys[2] is None, repr(keys[2])))
    out.append(("unknown name -> no key, reported",
                keys[3] is None and "missing_lora" in note["regional_lora_unresolved"],
                str(note["regional_lora_unresolved"])))
    out.append(("cache holds one host tree", len(cache._host) == 1, str(len(cache._host))))
    out.append(("no device copy before activation", len(cache._device) == 0,
                str(len(cache._device))))
    out.append(("warning logged for the unknown name",
                any("missing_lora" in line for line in logs), str(logs[:1])[:80]))
    out.append(("report notes the loaded regions",
                [r["region"] for r in note["regional_lora"]] == [1, 2, 4],
                str([r["region"] for r in note["regional_lora"]])))
    # Harmonizing never happens for a single structure.
    out.append(("single structure is left alone", cache.harmonize_keys(keys) == keys, "no padding"))
    return out


if __name__ == "__main__":
    for name, ok, detail in run():
        print(("  PASS  " if ok else "  FAIL  ") + name + f"  [{detail}]")