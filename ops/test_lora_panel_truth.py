"""The LoRA panel must report what the server just did, not what it did at boot.

Reported symptom: pick a LoRA, the picker says "prompt now uses <lora:...>", the run comes back
looking like the base model. The cause was here: `_loaded_loras()` read only the boot log, and a
runtime hot swap never writes the boot-time lines it looked for ("no LoRA configured" /
"merging ... LoRA(s):"). So the panel showed "none — base model" over weights that had in fact
been replaced, and the one place a user checks for this contradicted reality.

The server has published `lora_swapped` / `lora_requested` / `auto_swap_merged` /
`lora_skipped_reason` in the progress record all along; nothing read it.
"""
import importlib.util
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


def _panel(prog, boot_log_text=None):
    """Render the panel against a given progress record and boot log."""
    tmp = tempfile.mkdtemp()
    if boot_log_text is not None:
        log = os.path.join(tmp, "launch.log")
        open(log, "w", encoding="utf-8").write(boot_log_text)
        ui.LAUNCH_LOG = log
    else:
        ui.LAUNCH_LOG = os.path.join(tmp, "missing.log")
    ui._read_prog = lambda: prog
    ui._read_json = lambda path: {}
    ui._installed_loras = lambda: []
    ui._lora_menu_html = lambda text=None: ""
    return ui._lora_state_html()


def t_swapped_shows_the_lora():
    out = _panel({"stage": "done", "lora_swapped": True,
                  "lora_requested": [{"path": "/content/anima_lora/manemobV4.safetensors",
                                      "scale": 0.8}],
                  "auto_swap_merged": 16, "auto_swap_seconds": 1.1},
                 boot_log_text="[00:00:00] no LoRA configured (ANIMA_LORAS)\n")
    assert "manemobV4.safetensors" in out, out
    assert "16 targets" in out, out
    assert "base model" not in out, "a swapped run must not report the base model"
    assert "no LoRA configured" not in out


def t_real_boot_merge_still_reports():
    out = _panel({}, boot_log_text="[00:00:09] merging 1 LoRA(s): anima-turbo-lora-v0.2.safetensors\n")
    assert "anima-turbo-lora-v0.2.safetensors" in out, out
    assert "base model" not in out, out


def t_no_lora_at_all_is_base():
    out = _panel({}, boot_log_text="[00:00:09] no LoRA configured (ANIMA_LORAS)\n")
    assert "base model" in out, out


def t_skipped_is_explained_not_base():
    out = _panel({"stage": "done", "lora_skipped_reason": "no named LoRA is installed"})
    assert "not applied" in out and "no named LoRA is installed" in out, out
    assert "base model" not in out, "a skipped swap must say why, not look like a clean base run"


def t_failed_swap_is_explained():
    out = _panel({"stage": "done", "auto_swap_error": "swap failed; using previous weights"})
    assert "not applied" in out, out
    assert "base model" not in out, out


def t_untagged_run_falls_back_to_boot_log():
    out = _panel({"stage": "done"}, boot_log_text="[00:00:09] no LoRA configured (ANIMA_LORAS)\n")
    assert "base model" in out, "a run with no tags must still describe the boot state"


for name, fn in [("a hot swap shows the LoRA and its target count", t_swapped_shows_the_lora),
                 ("a boot-time merge is still reported", t_real_boot_merge_still_reports),
                 ("no LoRA anywhere reads as base", t_no_lora_at_all_is_base),
                 ("a skipped swap says why", t_skipped_is_explained_not_base),
                 ("a failed swap says so", t_failed_swap_is_explained),
                 ("an untagged run falls back to the boot log", t_untagged_run_falls_back_to_boot_log)]:
    check(name, fn)

print()
if fails:
    print(f"{len(fails)} FAILURE(S)")
    sys.exit(1)
print("RESULT: LORA PANEL TRUTH OK")
