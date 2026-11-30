"""Check the kwargs the real cfg_prediction / regional_prediction emit.

pipeline.py is the server: importing it boots things, so the two defs are lifted out of
the source with AST (the same trick ops/test_forward_adapters.py uses) and executed
against stubs. What matters is the wiring, not the arithmetic:

  * plain CFG must not grow a `lora=` kwarg (that would retrace the plain executable)
  * a region tree must reach the forward
  * a region with no tree must not
"""
from __future__ import annotations

import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.join(os.path.dirname(HERE), "src", "maxdiffusion", "runtime", "pipeline.py")
WANTED = ("cfg_prediction", "regional_prediction")


class _Arr:
    """Just enough array surface for the two functions' arithmetic."""

    shape = (1,)

    def astype(self, _dt):
        return self

    def __truediv__(self, _o):
        return self

    def __add__(self, _o):
        return self

    def __radd__(self, _o):
        return self

    def __sub__(self, _o):
        return self

    def __mul__(self, _o):
        return self

    def __rmul__(self, _o):
        return self


class _Jnp:
    float32 = staticmethod(lambda x: x)

    @staticmethod
    def broadcast_to(x, shape):
        return _Arr()


def _load():
    src = open(PIPELINE, encoding="utf-8").read()
    tree = ast.parse(src)
    chunks = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in WANTED:
            node.decorator_list = []
            chunks.append(ast.get_source_segment(src, node))
    if len(chunks) != len(WANTED):
        raise SystemExit(f"missing defs in {PIPELINE}: {sorted(n.name for n in tree.body if isinstance(n, ast.FunctionDef))[:40]}")
    calls = {"plain": [], "snapref": []}
    ns = {
        "jnp": _Jnp, "t_params": "PARAMS",
        "transformer_forward": lambda *a, **k: calls["plain"].append((a, k)) or _Arr(),
        "snapref_target_forward": lambda *a, **k: calls["snapref"].append((a, k)) or _Arr(),
        "snapref_cfg_prediction": lambda *a, **k: ("snapref_cfg", a, k),
        "cfg_prediction": None,
    }
    exec(compile("\n\n".join(chunks), "<wiring>", "exec"), ns)
    return ns, calls


def run():
    ns, calls = _load()
    out = []

    def call_plain(lora=_Arr()):
        calls["plain"].clear()
        calls["snapref"].clear()
        ns["cfg_prediction"](_Arr(), 1.0, "CTX", "NEG", "PAD", 4.0) if lora is None else \
            ns["cfg_prediction"](_Arr(), 1.0, "CTX", "NEG", "PAD", 4.0, lora=lora)
        return list(calls["plain"]), list(calls["snapref"])

    plain_calls, snap_calls = call_plain(None)
    out.append(("plain CFG emits no lora kwarg",
                len(plain_calls) == 2 and all("lora" not in k for _a, k in plain_calls)
                and not snap_calls,
                f"{len(plain_calls)} transformer_forward calls"))
    plain_calls, snap_calls = call_plain(_Arr())
    out.append(("CFG with a region tree routes through the LoRA forward",
                len(snap_calls) == 2
                and all(len(a) > 5 and a[5] is not None for a, _k in snap_calls)
                and not plain_calls,
                f"{len(snap_calls)} snapref_target_forward calls, tree positional"))

    grid = {"pos_ctxs": ["P0", "P1"], "pos_map": [0, 1], "neg_ctxs": ["N0", "N1"],
            "neg_map": [0, 1], "_step": 1}
    region_no_tree = dict(grid)
    got = ns["regional_prediction"](_Arr(), 1.0, "PAD", 4.0, region_no_tree)
    out.append(("region without a tree predicts without one",
                isinstance(got, _Arr), "cfg_prediction path"))
    region_tree = dict(grid, _lora_tree=_Arr())
    got = ns["regional_prediction"](_Arr(), 1.0, "PAD", 4.0, region_tree)
    out.append(("region with a tree predicts with it", isinstance(got, _Arr), "cfg_prediction path"))
    region_snap = dict(grid, snapcfg={"adapter": "x"}, _lora_tree=_Arr())
    _kind, args, kwargs = ns["regional_prediction"](_Arr(), 1.0, "PAD", 4.0, region_snap)
    out.append(("region with reference + tree passes extra_lora to SnapRef",
                kwargs.get("extra_lora") is not None, str(sorted(kwargs))))
    return out


if __name__ == "__main__":
    for name, ok, detail in run():
        print(("  PASS  " if ok else "  FAIL  ") + name + f"  [{detail}]")