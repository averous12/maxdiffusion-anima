"""Settings must survive a page reload, not just live in Gradio's per-session State.

Reported bug: the prompt kept reverting to the hardcoded FERN default on the same
device and domain. Gradio State is per browser session, so a reload produced an empty
State and every component fell back to its build-time value. Settings are now written
to ui_settings.json and read back when the session starts empty.

Run: python ops/test_settings_persist.py
"""

import json
import os
import sys
import tempfile

CONTENT = os.environ.setdefault("ANIMA_CONTENT_ROOT",
                                os.path.join(os.environ.get("TEMP", "/tmp"), "anima_ui_settings"))
os.makedirs(CONTENT, exist_ok=True)
os.makedirs(os.path.join(CONTENT, "anima_pixel_heads"), exist_ok=True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import anima_gradio_ui as ui  # noqa: E402


def _use_temp_settings():
    d = tempfile.mkdtemp(prefix="anima_settings_")
    ui.SETTINGS_PATH = os.path.join(d, "ui_settings.json")
    return ui.SETTINGS_PATH


def test_save_writes_to_disk():
    path = _use_temp_settings()
    vals = ["my prompt", "my neg", "a1111", "tag1, tag2", 12, 5.5,
            -1, 0, 1, 1, 1, "1.0 MP", 1024, 1024]
    out = ui.save_settings(*vals)
    assert out["prompt"] == "my prompt", out
    assert os.path.exists(path), "settings file was not written"
    on_disk = json.load(open(path, encoding="utf-8"))
    assert on_disk["prompt"] == "my prompt"
    assert on_disk["prompt_style"] == "a1111"
    print("save writes the full setting set to disk")


def test_fresh_session_restores_from_disk():
    _use_temp_settings()
    vals = ["survives reload", "neg here", "safe", "", 8, 4.0, 7, 0, 1, 1, 1, "1.0 MP", 1024, 1024]
    ui.save_settings(*vals)
    # A new browser session arrives with an empty State.
    restored = ui.restore_settings({})
    got = {k: v.get("value") for k, v in zip(ui.SETTING_KEYS, restored) if isinstance(v, dict)}
    assert got.get("prompt") == "survives reload", got
    assert got.get("prompt_style") == "safe", got
    print("fresh session recovers the last prompt from disk (no Fern override)")


def test_no_file_means_build_defaults():
    _use_temp_settings()  # temp dir with no file written
    restored = ui.restore_settings({})
    assert len(restored) == len(ui.SETTING_KEYS)
    # gr.update() with no value leaves the component at its build-time value.
    assert all(v.get("value") is None for v in restored), restored[:2]
    print("no saved file -> components keep their built-in defaults")


def test_build_uses_saved_prompt():
    _use_temp_settings()
    vals = ["prompt from disk", "n", "comfy", "", 20, 4.5, -1, 0, 1, 1, 1, "1.0 MP", 1024, 1024]
    ui.save_settings(*vals)
    demo = ui.build()
    cfg = demo.get_config_file()
    prompts = [c["props"].get("value") for c in cfg.get("components", [])
               if (c.get("props") or {}).get("label") == "Prompt"]
    assert prompts and prompts[0] == "prompt from disk", prompts
    print("build() paints the saved prompt on first render")


if __name__ == "__main__":
    tests = [test_save_writes_to_disk, test_fresh_session_restores_from_disk,
             test_no_file_means_build_defaults, test_build_uses_saved_prompt]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"SETTINGS_PERSIST {len(tests) - failed}/{len(tests)}")
    sys.exit(1 if failed else 0)
