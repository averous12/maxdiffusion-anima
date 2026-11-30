"""Contract tests for the Gradio regional editor: widgets -> request JSON.

Runs without a TPU: it exercises the assembly and the preview together, which is the
part that used to be a hand-written JSON textbox.
"""
import base64
import io
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]

import anima_regional_ui as rui  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS {name}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


def png(path):
    from PIL import Image
    Image.new("RGB", (8, 8), (120, 30, 30)).save(path)


def slot(enabled=True, prompt="1girl, red coat", negative="", loras="", x=0.0, y=0.0, w=0.5, h=1.0,
         start=0.0, end=1.0, feather=0.0, strength=1.0, mode="char", layout="separate",
         ref1=None, ref2=None, ref3=None, weights=""):
    return [enabled, prompt, negative, loras, x, y, w, h, start, end, feather, strength,
            mode, layout, ref1, ref2, ref3, weights]


def test_unchecked_boxes_are_dropped():
    values = slot(True, "1girl") + slot(False, "1boy")
    regions = rui.assemble(values)
    check("unchecked dropped", len(regions) == 1 and regions[0]["prompt"] == "1girl",
          str(regions))


def test_box_is_canonical_and_clamped():
    regions = rui.assemble(slot(x=0.5, y=0.0, w=0.9, h=1.0))
    x, y, w, h = regions[0]["box"]
    check("box clamped to canvas", abs(x + w - 1.0) < 1e-6, f"{x} {w}")
    regions = rui.assemble(slot(x=-0.2, y=-0.1, w=0.1, h=0.1))
    x, y, w, h = regions[0]["box"]
    check("negative coords clamped", x == 0.0 and y == 0.0 and w >= 0.05 and h >= 0.05,
          f"{regions[0]['box']}")


def test_per_box_references_and_weights():
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "a.png"), os.path.join(td, "b.png")
        png(a), png(b)
        regions = rui.assemble(slot(ref1=a, ref2=b, weights="1.0, 0.6"))
        snap = regions[0]["snapref"]
        check("two refs encoded", len(regions[0]["ref_images_b64"]) == 2)
        check("weights parsed", snap["weights"] == [1.0, 0.6], str(snap["weights"]))
        check("budget scales with ref count", abs(snap["ref_mp_budget"] - 0.5) < 1e-6,
              str(snap["ref_mp_budget"]))
        raw = base64.b64decode(regions[0]["ref_images_b64"][0])
        check("ref payload is png", raw[:4] == b"\x89PNG")
        # Blank weights default to 1.0 each.
        regions = rui.assemble(slot(ref1=a, ref2=b, weights=""))
        check("default weights", regions[0]["snapref"]["weights"] == [1.0, 1.0])


def test_no_reference_means_no_snapref():
    regions = rui.assemble(slot())
    check("no snapref key", "snapref" not in regions[0], str(regions[0].keys()))


def test_negative_only_when_present():
    check("no empty negative key",
          "negative_prompt" not in rui.assemble(slot(negative="  "))[0])
    regions = rui.assemble(slot(negative="bad hands"))
    check("negative carried", regions[0]["negative_prompt"] == "bad hands")


def test_per_box_lora():
    """A box's LoRA is forwarded as text and canonicalised by the server."""
    from maxdiffusion.models import anima_regional as ar
    regions = rui.assemble(slot(loras="aesthetic:0.8, charb"))
    check("box lora forwarded", regions[0].get("lora") == "aesthetic:0.8, charb",
          str(regions[0].get("lora")))
    check("blank box lora adds no key", "lora" not in rui.assemble(slot())[0])
    normalized = ar.normalize_schedule(regions, maximum=16)
    check("server canonicalises box lora",
          normalized[0]["lora"] == [{"name": "aesthetic", "scale": 0.8},
                                    {"name": "charb", "scale": 1.0}],
          str(normalized[0]["lora"]))
    # A tag in the box prompt is the other spelling, and must not reach the encoder.
    tagged = ar.normalize_schedule(rui.assemble(slot(prompt="1girl, <lora:x:0.5>")), maximum=16)
    check("tag in box prompt is stripped",
          "<lora" not in tagged[0]["prompt"] and tagged[0]["lora"] == [{"name": "x", "scale": 0.5}],
          f"{tagged[0]['prompt']!r} {tagged[0]['lora']}")
    # A box with no LoRA of its own keeps an empty list, not None: the server uses it to
    # decide "no runtime tree" and leaves that region on the globally merged weights.
    plain = ar.normalize_schedule(rui.assemble(slot()), maximum=16)
    check("box without lora has an empty stack", plain[0]["lora"] == [], str(plain[0]["lora"]))


def test_wire_shape_matches_server():
    """The dict must be accepted by the server's own normalizer."""
    from maxdiffusion.models import anima_regional as ar
    values = slot(True, "1girl") + slot(True, "1boy", x=0.5)
    regions = rui.assemble(values)
    normalized = ar.normalize_schedule(regions, maximum=16,
                                       common={"prompt": "masterpiece, best quality"})
    check("server accepts editor output", len(normalized) == 2, str(len(normalized)))
    check("common prepended by server",
          normalized[0]["prompt"] == "masterpiece, best quality, 1girl",
          normalized[0]["prompt"])


def test_mask_shaping_reaches_the_wire():
    """Feather and strength default to 'absent', so untouched runtimes are unchanged."""
    untouched = rui.assemble(slot())[0]
    check("feather absent by default", "feather" not in untouched, str(untouched.keys()))
    check("strength absent by default", "strength" not in untouched, str(untouched.keys()))

    shaped = rui.assemble(slot(feather=0.06, strength=0.8))[0]
    check("feather carried", shaped.get("feather") == 0.06, str(shaped.get("feather")))
    check("strength carried", shaped.get("strength") == 0.8, str(shaped.get("strength")))

    # An explicit 1.0 is the identity value and must not put a key on the wire.
    check("strength 1.0 omitted", "strength" not in rui.assemble(slot(strength=1.0))[0])

    # Gradio sends None/"" for an untouched slider; that must not raise.
    nulled = rui.assemble(slot(feather=None, strength=""))[0]
    check("none/empty tolerated", "feather" not in nulled and "strength" not in nulled,
          str(nulled.keys()))


def test_per_box_ref_layout():
    """stitch is per box, and only meaningful once there are two refs to lay out."""
    import json as _json
    from maxdiffusion.models import anima_regional as ar
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "a.png"), os.path.join(td, "b.png")
        png(a), png(b)

        single = rui.assemble(slot(ref1=a, layout="stitch"))[0]
        check("one ref has no layout key", "multi_layout" not in single["snapref"],
              str(single["snapref"].keys()))

        pair = rui.assemble(slot(ref1=a, ref2=b, layout="stitch"))[0]
        check("stitch carried per box", pair["snapref"].get("multi_layout") == "stitch",
              str(pair["snapref"].get("multi_layout")))

        default = rui.assemble(slot(ref1=a, ref2=b))[0]
        check("separate is the default", default["snapref"].get("multi_layout") == "separate",
              str(default["snapref"].get("multi_layout")))

        # The shape the two-character runs actually used: each character box gets ONE
        # card (so no layout key at all -- there is nothing to lay out), while the late
        # interaction box gets both cards stitched. The global radio could not express
        # this, because it applied one layout to every box.
        mixed = rui.assemble(slot(ref1=a, layout="separate")
                             + slot(ref1=a, ref2=b, x=0.5, layout="stitch"))
        check("single-ref box carries no layout",
              "multi_layout" not in mixed[0]["snapref"], str(mixed[0]["snapref"].keys()))
        check("stitched pair box alongside it",
              mixed[1]["snapref"]["multi_layout"] == "stitch",
              str(mixed[1]["snapref"].get("multi_layout")))

        # And the server takes the whole thing, feather and strength included.
        normalized = ar.normalize_schedule(
            rui.assemble(slot(prompt="1girl", feather=0.06, strength=0.9, ref1=a, ref2=b,
                              layout="stitch")), maximum=16)
        check("server accepts shaped region", len(normalized) == 1, str(normalized))
        check("server keeps feather", abs(normalized[0].get("feather", 0) - 0.06) < 1e-6,
              str(normalized[0].get("feather")))
        check("server keeps strength", abs(normalized[0].get("strength", 1) - 0.9) < 1e-6,
              str(normalized[0].get("strength")))


def test_preview_flags_gaps_and_overlap():
    gap = rui.preview_html(slot(True, "1girl", w=0.4))
    check("gap reported", "uncovered" in gap, gap[:80])
    full = rui.preview_html(slot(True, "1girl", w=1.0))
    check("complete coverage reported", "Coverage complete" in full, full[:80])
    over = rui.preview_html(slot(True, "1girl", w=1.0) + slot(True, "1boy", w=1.0))
    check("overlap reported", "covered twice" in over, over[:80])
    empty = rui.preview_html(slot(False, "x"))
    check("empty state", "plain generation" in empty, empty[:80])


def test_preview_warns_on_missing_common():
    html = rui.preview_html(slot(True, "1girl", w=1.0), "", "")
    check("warns when common empty", "Common prompt is empty" in html)


def test_preview_follows_aspect_ratio():
    """The canvas must match the generated shape, not always be square."""
    ss = slot(True, "1girl", w=1.0)
    square = rui.preview_html(ss, "mp", "low", 1024, 1024)
    wide = rui.preview_html(ss, "mp", "low", 1344, 768)
    tall = rui.preview_html(ss, "mp", "low", 768, 1344)
    check("square is 200x200", "width:200px;height:200px" in square)
    check("wide is 200x114", "width:200px;height:114px" in wide, wide[wide.find("width:"):][:40])
    check("tall is 114x200", "width:114px;height:200px" in tall, tall[tall.find("width:"):][:40])
    check("size printed", "1344×768" in wide)
    check("long side is always 200",
          "width:200px" in wide and "height:200px" in tall)


def test_preview_coverage_is_aspect_aware():
    """A half-canvas box is 50% uncovered in any aspect."""
    half = slot(True, "1girl", w=0.5, h=1.0)
    for w_px, h_px in ((1024, 1024), (1536, 640), (640, 1536)):
        html = rui.preview_html(half, "mp", "low", w_px, h_px)
        check(f"50% gap at {w_px}x{h_px}", "50% of the canvas is uncovered" in html,
              html[:120])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
    print(f"REGIONAL_UI {PASS}/{PASS + FAIL}")
    sys.exit(1 if FAIL else 0)