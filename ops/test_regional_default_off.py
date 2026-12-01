"""An untouched UI must produce a plain request.

The regional editor shipped with box 1 already ticked ("Include"), covering the left half
(x=0, w=0.5) with a blank prompt. Regional is a different conditioning path, so every generation
from a fresh page silently took it, and the user had not asked for anything of the kind.

Two checks:
  1. every "Include" checkbox defaults to False;
  2. start_gen with the real default values emits a request with no regional, no lllite and no
     snapref keys -- i.e. the default path is plain.

The second one is the one that matters: a False checkbox is only correct if the request path
also drops the stage.
"""
import sys

sys.path.insert(0, "maxdiffusion/scripts")

FIRST12 = ("masterpiece, 1girl", "worst quality", 1, 1, "Custom size", 512, 512, 4, 1234, 4.0, 0, 1)


class _Captured(Exception):
    pass


def capture(ui, args=(), **kw):
    seen = {}

    def fake_atomic(path, payload):
        seen["req"] = payload
        raise _Captured()

    real = ui._atomic_json
    ui._atomic_json = fake_atomic
    try:
        gen = ui.start_gen(*FIRST12, *args, **kw)
        try:
            next(gen)
        except _Captured:
            pass
        except Exception as e:
            print(f"FAIL  start_gen raised {type(e).__name__}: {e}")
            return None
    finally:
        ui._atomic_json = real
    return seen.get("req")


def main():
    import anima_gradio_ui as ui

    fails = []
    cfg = ui.build().config["components"]

    # --- every checkbox default, so any "on by default" surprise is visible here
    boxes = []
    for c in cfg:
        if c.get("type") == "checkbox":
            p = c.get("props") or {}
            boxes.append((p.get("label"), p.get("value")))
    print("checkbox defaults:")
    for label, value in boxes:
        mark = "  <-- ON BY DEFAULT" if value else ""
        print(f"   {str(label)[:52]:54} {value}{mark}")
    includes = [v for l, v in boxes if l == "Include"]
    inc_ok = bool(includes) and not any(includes)
    print(f"\n{'PASS' if inc_ok else 'FAIL'}  all {len(includes)} regional Include boxes default off")
    if not inc_ok:
        fails.append("Include default")

    # --- the default request must be plain
    n_boxes = len(includes)
    # Derive the per-box defaults from FIELDS itself. This list used to be hand-written,
    # and it had already drifted once (when the per-box LoRA textbox was added) -- the
    # misalignment then surfaced as "ref1 is a float", which reads like a ref bug rather
    # than a stale test. Building it from FIELDS makes the test fail loudly instead.
    import anima_regional_ui as rui
    box_defaults = {
        "enabled": False, "prompt": "", "negative": "", "loras": "",
        "x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0, "start": 0.0, "end": 1.0,
        "feather": 0.0, "strength": 1.0, "mode": "char", "layout": "separate",
        "ref1": None, "ref2": None, "ref3": None, "weights": "",
    }
    missing = [f for f in rui.FIELDS if f not in box_defaults]
    if missing:
        raise SystemExit(f"test has no default for editor field(s): {missing}")
    flat = []
    for _ in range(n_boxes):
        flat += [box_defaults[f] for f in rui.FIELDS]
    assert len(flat) == n_boxes * len(rui.FIELDS), "flat must match the editor stride"
    # Everything between batch_count and the regional expansion, in signature order, so the
    # box values land on *regional_values rather than on the snapref parameters.
    MID = ("comfy", "", False, "", None, "cs", "separate", None, 0.0, 1.0, False, False,
           4.5, "apg", "", "pixel", "", None, "", "", "", 0.35,
           False, None, "", 1.0, "letterbox", 0.0, 1.0)
    req = capture(ui, MID + tuple(flat))
    if req is None:
        fails.append("default request")
    else:
        plain = [k for k in ("regional", "lllite", "snapref", "lora_swap", "loras") if k in req]
        ok = not plain
        print(f"{'PASS' if ok else 'FAIL'}  default request is plain "
              f"(extra keys: {plain or 'none'})")
        if not ok:
            fails.append("default not plain")
        print(f"      keys: {sorted(req)}")

    # --- the Correction dropdown must actually reach the payload --------------
    # It was rendered in the SnapRef tab but the call site passed a literal "apg", so
    # choosing rescale or none changed nothing. Spy on the builder rather than asserting
    # on the request: a snapshot failure and a wiring failure are different bugs.
    seen = {}
    real_cfg = ui.build_snapref_config

    def spy(*args, **kw):
        seen["args"] = args
        seen["kw"] = kw
        return None            # no snapref in the request; we only want the arguments

    ui.build_snapref_config = spy
    try:
        CORR_MID = ("comfy", "", True, "", None, "cs", "separate", None, 0.9, 1.0, False,
                    False, 4.5, "none", "", "pixel", "", None, "", "", "", 0.35,
                    False, None, "", 1.0, "letterbox", 0.0, 1.0)
        capture(ui, CORR_MID)
    finally:
        ui.build_snapref_config = real_cfg

    sent = None
    if seen.get("kwargs_correction") is not None:
        sent = seen["kwargs_correction"]
    elif seen.get("args"):
        # build_snapref_config(enabled, adapter, images, mode, layout, weights, strength,
        #                      fidelity, megapixels, ref_in_uncond, ref_guidance_on,
        #                      ref_guidance, correction, caption, ...)
        sent = seen["args"][12] if len(seen["args"]) > 12 else None
    corr_ok = sent == "none"
    print(f"{'PASS' if corr_ok else 'FAIL'}  chosen Correction is forwarded (got {sent!r})")
    if not corr_ok:
        fails.append("correction wiring")

    print()
    print("RESULT: DEFAULT IS PLAIN" if not fails else f"RESULT: FAILED {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
