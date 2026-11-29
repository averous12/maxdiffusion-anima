"""Settings must live in the browser, per user -- not on the shared server.

The UI is meant to be shared (friends, no auth), so anything stored server-side is shared
state: one person's prompt would overwrite everyone else's. Settings therefore live in
Gradio's BrowserState (localStorage), and this suite pins that down:

  * the settings component is a BrowserState keyed on a stable storage key
  * nothing is written to a server-side settings file
  * a browser with no stored state gets the build defaults, never another user's values
  * a browser with stored state gets its own values back

Run: python ops/test_settings_persist.py
"""

import json
import os
import sys

CONTENT = os.environ.setdefault("ANIMA_CONTENT_ROOT",
                                os.path.join(os.environ.get("TEMP", "/tmp"), "anima_ui_settings"))
os.makedirs(CONTENT, exist_ok=True)
os.makedirs(os.path.join(CONTENT, "anima_pixel_heads"), exist_ok=True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import anima_gradio_ui as ui  # noqa: E402

VALS = ["my prompt", "my neg", "a1111", "tag1, tag2", 12, 5.5,
        -1, 0, 1, 1, 1, "1.0 MP", 1024, 1024]


def _walk_find(obj, needle):
  """Find a value/type name anywhere in the app config, tolerating non-JSON values."""
  if isinstance(obj, dict):
    for k, v in obj.items():
      if isinstance(v, str) and needle in v:
        return True
      if k == "storage_key" and v == needle:
        return True
      if _walk_find(v, needle):
        return True
  elif isinstance(obj, (list, tuple)):
    return any(_walk_find(v, needle) for v in obj)
  elif isinstance(obj, str):
    return needle in obj
  return False


def test_settings_use_browser_storage():
  demo = ui.build()
  cfg = demo.get_config_file()
  assert _walk_find(cfg, "anima_settings_v1"), "browser storage key missing from the app config"
  assert _walk_find(cfg, "browserstate"), "settings component is not a BrowserState"
  print("settings component is BrowserState(localStorage) with a stable key")


def test_nothing_is_written_server_side():
  out = ui.save_settings(*VALS)
  assert out["prompt"] == "my prompt", out
  # A shared server must not accumulate one file of everybody's prompts.
  leftovers = [f for f in os.listdir(CONTENT) if "ui_settings" in f]
  assert not leftovers, f"server-side settings file appeared: {leftovers}"
  assert not hasattr(ui, "SETTINGS_PATH"), "disk settings path still wired"
  print("save_settings keeps state client-side; no shared file written")


def test_save_returns_every_key():
  out = ui.save_settings(*VALS)
  assert set(out) == set(ui.SETTING_KEYS), (set(ui.SETTING_KEYS) - set(out))
  assert out["prompt_style"] == "a1111"
  print(f"save_settings returns all {len(ui.SETTING_KEYS)} setting keys")


def test_new_browser_gets_defaults_not_someone_elses_prompt():
  # BrowserState hands over None for a browser that has stored nothing yet.
  for empty in (None, {}):
    restored = ui.restore_settings(empty)
    assert len(restored) == len(ui.SETTING_KEYS)
    # No value -> the component keeps its build-time default (the stock prompt).
    assert all(v.get("value") is None for v in restored), empty
  print("browser with no stored state -> build defaults, never another user's prompt")


def test_stored_state_is_restored_per_browser():
  stored = dict(zip(ui.SETTING_KEYS, VALS))
  restored = ui.restore_settings(stored)
  got = {k: v.get("value") for k, v in zip(ui.SETTING_KEYS, restored)}
  assert got["prompt"] == "my prompt", got
  assert got["prompt_style"] == "a1111", got
  assert got["steps"] == 12, got
  print("a browser's own stored state comes back intact")


if __name__ == "__main__":
  tests = [test_settings_use_browser_storage, test_nothing_is_written_server_side,
           test_save_returns_every_key, test_new_browser_gets_defaults_not_someone_elses_prompt,
           test_stored_state_is_restored_per_browser]
  failed = 0
  for t in tests:
    try:
      t()
      print(f"PASS {t.__name__}")
    except AssertionError as e:
      failed += 1
      print(f"FAIL {t.__name__}: {e}")
  print(f"SETTINGS_BROWSER {len(tests) - failed}/{len(tests)}")
  sys.exit(1 if failed else 0)
