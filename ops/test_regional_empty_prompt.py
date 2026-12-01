"""SnapRef + a ticked-but-empty regional box used to fail on the server, not the UI.

The runtime's regional canonicaliser joins the common prompt with the box prompt and rejects an
empty result:

    RegionalPromptError: region 0 prompt is empty

The editor happily assembled the box (Include ticked, prompt blank), wrote the request, and the
error came back mid-submit naming "region 0" -- an index the UI never shows, and nothing to do
with SnapRef, which is why it looked like a keys/size problem in the snapref payload.

Now that is caught before the request is written and the message names the box.

Run from the workspace root.
"""
import sys

sys.path.insert(0, "maxdiffusion/scripts")

FIRST12 = ("masterpiece, 1girl", "worst quality", 1, 1, "Custom size", 512, 512, 4, 1234, 4.0, 0, 1)
REF = "samples/pose4_control.png"


class _Captured(Exception):
    pass


def mid_args(ui, images, common_pos=""):
    """start_gen's arguments from `prompt_style` to `lllite_end`, by NAME.

    This was a positional list, and every parameter added to start_gen shifted it: the
    first symptom was `could not convert string to float: 'char'`, which reads like a
    regional bug rather than a stale test. Building it from the signature means a new
    parameter takes its default instead of silently moving everything after it.
    """
    import inspect

    values = {
        "prompt_style": "comfy", "tags": "", "snapref_on": True, "snapref_adapter": "",
        "snapref_images": images, "snapref_mode": "cs", "snapref_layout": "separate",
        "snapref_weights": None, "snapref_strength": 0.9, "snapref_fidelity": 1.0,
        "snapref_in_uncond": False, "snapref_rg_on": False, "snapref_rg": 4.5,
        "snapref_correction": "apg", "snapref_caption": "",
        "decode_mode": "pixel", "pixel_head": "", "snapref_budget": None,
        "regional_json": "", "regional_common_pos": common_pos,
        "regional_common_neg": "", "regional_end": 0.35,
        "lllite_on": False, "lllite_image": None, "lllite_model": "",
        "lllite_strength": 1.0, "lllite_aspect": "letterbox",
        "lllite_start": 0.0, "lllite_end": 1.0,
    }
    names = list(inspect.signature(ui.start_gen).parameters)
    window = names[names.index("prompt_style"):names.index("lllite_end") + 1]
    missing = [n for n in window if n not in values]
    if missing:
        raise SystemExit(f"test has no value for start_gen parameter(s): {missing}")
    return [values[n] for n in window]


def capture(ui, mid, boxes):
    """start_gen takes the regional editor values positionally, after the common prompt."""
    seen = {}
    mid = list(mid)

    def fake_atomic(path, payload):
        seen["req"] = payload
        raise _Captured()

    real = ui._atomic_json
    ui._atomic_json = fake_atomic
    try:
        gen = ui.start_gen(*FIRST12, *mid, *boxes)
        try:
            next(gen)
        except _Captured:
            pass
        except StopIteration as stop:
            seen["returns"] = stop.value
    finally:
        ui._atomic_json = real
    return seen


def box(enabled, prompt=""):
    """One editor slot, built in the editor's OWN field order.

    This used to be a hand-written list. It silently drifted twice -- once when the
    per-box `loras` textbox was added, once when feather/strength/layout were -- and the
    symptom was `could not convert string to float: 'char'`, which has nothing to do with
    the empty-box rule this file exists to guard. Deriving the order from FIELDS means a
    new widget fails here loudly instead of misaligning.
    """
    import anima_regional_ui as rui

    values = {"enabled": enabled, "prompt": prompt, "negative": "", "loras": "",
              "x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0, "start": 0.0, "end": 1.0,
              "feather": 0.0, "strength": 1.0, "mode": "char", "layout": "separate",
              "ref1": None, "ref2": None, "ref3": None, "weights": ""}
    missing = [f for f in rui.FIELDS if f not in values]
    if missing:
        raise SystemExit(f"test has no default for editor field(s): {missing}")
    return [values[f] for f in rui.FIELDS]


def main():
    import os

    import anima_gradio_ui as ui

    if not os.path.exists(REF):
        print(f"SKIP: no reference image at {REF}")
        return 2

    fails = []
    MID = mid_args(ui, [REF])
    boxes = box(True, "") + box(False) + box(False) + box(False)

    # --- A: the reported case. Must be refused before a request is written.
    got = capture(ui, MID, boxes)
    msg = ""
    if "returns" in got and got["returns"]:
        msg = str(got["returns"][0])
    refused = ("Box 1" in msg) and ("no prompt" in msg)
    wrote = "req" in got
    print(f"{'PASS' if refused and not wrote else 'FAIL'}  snapref + ticked empty box is refused, "
          f"naming the box (wrote_request={wrote})")
    print(f"      message: {msg[:120]}")
    if not (refused and not wrote):
        fails.append("empty box refusal")

    # --- B: with a prompt, snapref + regional must go through together.
    got = capture(ui, MID, box(True, "1girl, red coat") + box(False) * 1 +
                  box(False) + box(False))
    req = got.get("req") or {}
    both = "regional" in req and "snapref" in req
    slots = [r.get("slot") for r in req.get("regional", [])]
    print(f"{'PASS' if both else 'FAIL'}  snapref + regional both present "
          f"(keys: {sorted(req) if req else 'no request'})")
    print(f"      regional slots: {slots}")
    if not both:
        fails.append("regional+snapref")

    # --- C: an empty box is legitimate when the common prompt carries the text.
    got = capture(ui, mid_args(ui, [REF], common_pos="cinematic scene"), boxes)
    req = got.get("req") or {}
    ok_common = "regional" in req and "snapref" in req
    print(f"{'PASS' if ok_common else 'FAIL'}  empty box allowed when a common prompt is set")
    if not ok_common:
        fails.append("common prompt")

    # --- D: the server-side backstop is still there for API clients.
    sys.path.insert(0, "maxdiffusion/src")
    from maxdiffusion.models import anima_regional as R
    try:
        R.normalize_schedule([{"prompt": "", "box": [0, 0, 0.5, 1]}], maximum=16)
        print("FAIL  server backstop missing (empty prompt accepted)")
        fails.append("server backstop")
    except Exception as e:
        print(f"PASS  server still rejects it directly: {type(e).__name__}: {e}")

    print()
    print("RESULT: REGIONAL EMPTY PROMPT OK" if not fails else f"RESULT: FAILED {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
