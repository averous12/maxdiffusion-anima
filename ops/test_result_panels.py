"""Result panels, seed readout and result->SnapRef wiring.

Static checks only: no TPU, no browser. The browser round trip lives in
ops/shot_ui_tabs.py; this covers the pieces that are pure logic.
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]

import anima_gradio_ui as ui  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS {name}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


class prog_override:
    """Point the UI's progress reader at a dict, the way the server would."""

    def __init__(self, prog):
        self.prog = prog
        self.saved = ui._read_prog

    def __enter__(self):
        ui._read_prog = lambda: dict(self.prog)
        return self

    def __exit__(self, *a):
        ui._read_prog = self.saved


def test_mode_detection():
    for label, want in (("Regional", True), ("regional", True), ("Reg", True),
                        ("Basic", False), (None, False), ("", False)):
        check(f"mode {label!r} -> regional={want}",
              ui._is_regional(label) is want)


def test_seed_readout():
    with prog_override({"seeds": [111], "seed": 111}):
        text = ui._seed_readout()
        check("single seed shown", "`111`" in text, text)
    with prog_override({"seeds": [111, 112, 113, 114], "seed": 111}):
        text = ui._seed_readout()
        check("every batch seed listed",
              all(f"`{s}`" in text for s in (111, 112, 113, 114)), text)
        check("batch readout explains seed+k", "seed + k" in text, text)
    with prog_override({"seed": 4242}):
        check("falls back to the plain seed", "`4242`" in ui._seed_readout())
    with prog_override({"seed": -1}):
        # A random request that has not resolved yet: better blank than a lie.
        saved = ui._read_json
        ui._read_json = lambda *_a, **_k: {"seed": -1}
        try:
            check("unresolved random seed stays blank", ui._seed_readout() == "")
        finally:
            ui._read_json = saved


def test_route_result_keeps_panels_apart():
    """A regional run must not touch the basic panel, and vice versa."""
    row = ("IMG", "STAT", "PROG", "BTN", "STOP", "GAL")
    with prog_override({"seeds": [7]}):
        basic = ui._route_result(row, "Basic")
        region = ui._route_result(row, "Regional")

    check("routing returns nine outputs", len(basic) == len(region) == 9,
          f"{len(basic)} {len(region)}")

    b_res, b_status, b_prog, b_btn, b_stop, b_gal, b_res_r, b_gal_r, b_seeds = basic
    check("basic writes its own panel", b_res == "IMG" and b_gal == "GAL")
    check("basic leaves the regional panel alone",
          isinstance(b_res_r, dict) and isinstance(b_gal_r, dict))
    check("shared status still updates", b_status == "STAT" and b_prog == "PROG")

    r_res, r_status, r_prog, r_btn, r_stop, r_gal, r_res_r, r_gal_r, r_seeds = region
    check("regional writes only its own panel",
          r_res_r == "IMG" and r_gal_r == "GAL")
    check("regional leaves the basic panel alone",
          isinstance(r_res, dict) and isinstance(r_gal, dict))
    check("status is shared in regional mode too",
          r_status == "STAT" and r_btn == "BTN")


def test_start_gen_mode_pops_only_the_mode():
    """The mode travels as the LAST positional arg, so it must be popped, not eaten
    by *regional_values. This is the coupling that would silently break a run."""
    seen = {}

    def fake_runs(*a):
        seen["args"] = a
        yield ("IMG", "STAT", "PROG", "BTN", "STOP", "GAL")

    orig = ui.start_gen_runs
    ui.start_gen_runs = fake_runs
    try:
        with prog_override({"seeds": [5]}):
            rows = list(ui.start_gen_mode(1, 2, 3, "a", "b", "Regional"))
    finally:
        ui.start_gen_runs = orig

    check("mode is removed before start_gen_runs sees it",
          seen.get("args") == (1, 2, 3, "a", "b"), str(seen.get("args")))
    check("box values survive the pop",
          seen.get("args", ())[-2:] == ("a", "b"), str(seen.get("args")))
    check("regional mode routes the image to the regional panel",
          rows[0][6] == "IMG" and isinstance(rows[0][0], dict), str(rows[0]))


def test_file_list_coercion():
    check("none -> []", ui._as_file_list(None) == [])
    check("str -> one", ui._as_file_list("/a.png") == ["/a.png"])
    check("list kept", ui._as_file_list(["/a.png", "/b.png"]) == ["/a.png", "/b.png"])
    check("update dict unwrapped",
          ui._as_file_list({"value": ["/a.png"]}) == ["/a.png"])
    check("path dicts unwrapped",
          ui._as_file_list([{"path": "/a.png"}, "/b.png"]) == ["/a.png", "/b.png"])


def test_persist_reference_writes_a_png():
    with tempfile.TemporaryDirectory() as td:
        saved = ui.REF_DIR
        ui.REF_DIR = td
        try:
            arr = np.zeros((8, 8, 3), dtype=np.uint8)
            arr[:, :, 0] = 200
            path = ui._persist_reference(arr)
            check("reference written", os.path.exists(path), path)
            with open(path, "rb") as fh:
                check("reference is a png", fh.read(4) == b"\x89PNG")
            again = ui._persist_reference(arr)
            check("second reference gets its own name", path != again, again)
        finally:
            ui.REF_DIR = saved


def test_send_refuses_when_full():
    """Full means full: no silent overwrite of an existing reference."""
    calls = []
    real = ui.gr_warning if hasattr(ui, "gr_warning") else None

    import gradio as gr

    class captured:
        def __init__(self):
            self.orig = gr.Warning

        def __enter__(self):
            def fake(msg, *a, **k):
                calls.append(msg)
                raise RuntimeError("warning surfaced")
            gr.Warning = fake
            return self

        def __exit__(self, *a):
            gr.Warning = self.orig

    img = np.zeros((8, 8, 3), dtype=np.uint8)
    full = ["/r1.png", "/r2.png", "/r3.png"]

    with captured():
        try:
            ui.send_result_to_snapref(full, img)
            check("full list refuses", False, "no warning raised")
        except RuntimeError:
            check("full list refuses", True)
            check("full message names the cap",
                  "full" in calls[-1] and str(ui.MAX_SNAPREFS) in calls[-1], calls[-1])

        calls.clear()
        try:
            ui.send_result_to_snapref([], None)
            check("no image refuses", False, "no warning raised")
        except RuntimeError:
            check("no image refuses", True)

    check("cap is three, matching the SnapRef slots", ui.MAX_SNAPREFS == 3,
          str(ui.MAX_SNAPREFS))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
    print(f"RESULT_PANELS {PASS}/{PASS + FAIL}")
    sys.exit(1 if FAIL else 0)
