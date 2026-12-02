"""Settings must be able to carry over to the next VM session -- without leaking between users.

`test_settings_persist.py` pins the sharing rule: this UI has no auth and is handed to friends, so
one server-side settings file would let anyone's prompt overwrite everyone else's. That is why
settings live in `gr.BrowserState`.

But BrowserState alone cannot cross sessions here: localStorage is scoped to the page ORIGIN, and a
quick tunnel hands out a fresh random `*.trycloudflare.com` hostname on every boot -- so the next
session is a new origin with an empty store, and the form always came back as defaults.

So server-side storage exists, opt-in, for a single-user bench:

  ANIMA_UI_SETTINGS=1   -> also write a settings file (ANIMA_SAVE_DIR / Drive when mounted)
  unset (default)       -> browser only, exactly as before; nothing shared is written

These cases cover both modes plus the failure modes, with the disk pointed at a temp dir.
"""
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))

spec = importlib.util.spec_from_file_location(
    "anima_ui", os.path.join(REPO, "scripts", "anima_gradio_ui.py"))
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)

fails = []


def check(name, fn):
    try:
        fn()
        print(f"PASS  {name}")
    except AssertionError as exc:
        fails.append((name, str(exc)))
        print(f"FAIL  {name}: {exc}")


def _vals(**over):
    base = {"prompt": "a cat", "neg": "worst quality", "prompt_style": "comfy", "tags": "",
            "steps": 24, "guidance": 4.5, "seed": 1234, "preview_every": 2, "batch_count": 1,
            "aspect_w": 1, "aspect_h": 1, "mp_target": "1 MP", "width": 1024, "height": 1024}
    base.update(over)
    return [base[k] for k in ui.SETTING_KEYS]


def _env(shared, save_dir=None):
    if shared is None:
        os.environ.pop("ANIMA_UI_SETTINGS", None)
    else:
        os.environ["ANIMA_UI_SETTINGS"] = shared
    if save_dir is None:
        os.environ.pop("ANIMA_SAVE_DIR", None)
    else:
        os.environ["ANIMA_SAVE_DIR"] = save_dir


def _values_restored(out):
    return {k: (v or {}).get("value") for k, v in zip(ui.SETTING_KEYS, out)}


def t_the_encryption_key_is_stable():
    """The actual cause: BrowserState's secret defaults to random PER PROCESS.

    With a random key each start, the stored blob cannot be decrypted by the next UI process, so
    `preprocess()` returns `default_value` and every session looked like a fresh install -- even
    on a named tunnel with a stable origin and a stable storage_key.
    """
    from gradio.components import BrowserState
    demo = ui.build()
    states = [b for b in demo.blocks.values() if isinstance(b, BrowserState)]
    assert states, "no BrowserState in the app -- settings would not persist at all"
    for st in states:
        assert getattr(st, "secret", None) == ui.STATE_SECRET, (
            "BrowserState secret is not the stable one; localStorage cannot be decrypted by the "
            "next process")
        assert st.storage_key == "anima_settings_v1", st.storage_key


def t_default_writes_nothing():
    """The sharing contract: no opt-in, no shared file."""
    d = tempfile.mkdtemp()
    _env(None, d)
    # A file from an earlier opt-in run must not be mistaken for this one writing.
    stale = os.path.join(ui.CONTENT, ui.SETTINGS_NAME)
    if os.path.exists(stale):
        os.remove(stale)
    ui.save_settings(*_vals())
    assert not os.path.exists(os.path.join(d, ui.SETTINGS_NAME)), "wrote a shared file by default"
    assert not os.path.exists(stale), "default mode wrote to CONTENT"
    assert ui._settings_path() is None


def t_opt_in_writes_to_the_durable_dir():
    d = tempfile.mkdtemp()
    _env("1", d)
    ui.save_settings(*_vals(steps=31))
    path = os.path.join(d, ui.SETTINGS_NAME)
    assert os.path.isfile(path), f"expected {path}"
    assert json.load(open(path))["steps"] == 31


def t_new_session_restores_from_the_file():
    """The reported failure: a fresh origin has no localStorage, so the file is all there is."""
    d = tempfile.mkdtemp()
    _env("1", d)
    ui.save_settings(*_vals(prompt="a red fox", steps=19))
    got = _values_restored(ui.restore_settings(None))
    assert got["prompt"] == "a red fox", got["prompt"]
    assert got["steps"] == 19, got["steps"]


def t_browser_state_still_wins():
    d = tempfile.mkdtemp()
    _env("1", d)
    ui.save_settings(*_vals(prompt="from disk"))
    got = _values_restored(ui.restore_settings({"prompt": "from browser"}))
    assert got["prompt"] == "from browser", got["prompt"]


def t_off_means_browser_only_even_if_a_file_exists():
    d = tempfile.mkdtemp()
    _env("1", d)
    ui.save_settings(*_vals(prompt="stale shared file"))
    _env(None, d)                      # sharing turned back off
    got = _values_restored(ui.restore_settings(None))
    assert got["prompt"] is None, f"a leftover shared file leaked into browser-only mode: {got}"


def t_nothing_saved_means_no_updates():
    d = tempfile.mkdtemp()
    _env("1", d)
    out = ui.restore_settings(None)
    assert len(out) == len(ui.SETTING_KEYS)
    assert all((v or {}).get("value") is None for v in out), out


def t_without_drive_it_still_writes_locally():
    _env("1", None)
    ui.save_settings(*_vals(prompt="local only"))
    assert os.path.isfile(os.path.join(ui.CONTENT, ui.SETTINGS_NAME))


def t_an_unwritable_path_never_raises():
    _env("1", "/definitely/not/a/directory")
    got = ui.save_settings(*_vals())
    assert isinstance(got, dict), "save_settings must still return the dict the browser keeps"


def t_a_corrupt_file_is_ignored():
    d = tempfile.mkdtemp()
    _env("1", d)
    with open(os.path.join(d, ui.SETTINGS_NAME), "w") as fh:
        fh.write("{not json")
    got = _values_restored(ui.restore_settings(None))
    assert got["prompt"] is None, got


for name, fn in [("the encryption key is stable across processes", t_the_encryption_key_is_stable),
                 ("default mode writes nothing (sharing contract)", t_default_writes_nothing),
                 ("opt-in writes into the durable dir", t_opt_in_writes_to_the_durable_dir),
                 ("a new session restores from the file", t_new_session_restores_from_the_file),
                 ("browser state still wins", t_browser_state_still_wins),
                 ("turning the opt-in off ignores a leftover file", t_off_means_browser_only_even_if_a_file_exists),
                 ("nothing saved means no widget updates", t_nothing_saved_means_no_updates),
                 ("no Drive still persists locally", t_without_drive_it_still_writes_locally),
                 ("an unwritable path never raises", t_an_unwritable_path_never_raises),
                 ("a corrupt file is ignored", t_a_corrupt_file_is_ignored)]:
    check(name, fn)

_env(None, None)
# Leave CONTENT as we found it: test_settings_persist.py asserts no shared file exists there,
# and one of the cases above deliberately writes one.
try:
    os.remove(os.path.join(ui.CONTENT, ui.SETTINGS_NAME))
except OSError:
    pass
print()
if fails:
    print(f"{len(fails)} FAILURE(S)")
    sys.exit(1)
print("RESULT: SETTINGS CARRY-OVER OK")
