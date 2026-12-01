# ops/ — checks, probes and one-off tooling

Nothing here is library code. This index exists so a reader can tell a **check** (wired to
the refactor plan, expected to pass) from a **probe** (a past diagnostic kept for
reproducibility) from **scratch** (superseded, safe to delete).

## Checks — expect these to pass

| File | What it proves |
|---|---|
| `test_control_modes.py` | the six legal control combinations resolve; `regional+lllite` and 3-way refused. Pure CPU, no model |
| `test_forward_adapters.py` | the one forward forwards the right kwargs per mode, and no `None` leaks into the trace. Pure CPU |
| `test_forward_equivalence.py` | **inference is unchanged**: adapters are bitwise identical to a direct `apply`, with the real LLLite checkpoint. Pure CPU |
| `cpu_setup_all.py` | Colab CPU: clone, install the frozen package set, fetch checkpoints from HF, spawn the server detached -- then return. Never poll inside this |
| `cpu_fetch.py` | fetch + hash-verify the SnapRef / LLLite checkpoints on the VM. Pulling from HF took 14 s where uploading took minutes |
| `cpu_boot_inline.py` | call `boot()` in-process to turn a silent death into a traceback (this is how the `fileno` bug was found); purges stale modules first |
| `cpu_drive.py` | drive every control mode against a running server, one request each, and hash the images so an inert control shows up as identical output |
| `webui_cpu_verify.py` | Colab CPU: assemble the Gradio graph and report component/wiring counts. No model needed |
| `webui_launch.py` | launch the UI on `0.0.0.0:7860`, blocking — started detached by the serve helper |
| `webui_cpu_shot.py` | Colab CPU: render the running UI in headless Chromium and screenshot it. Runs Playwright in a child process because the sync API cannot start inside Jupyter's loop |
| `webui_cpu_submit.py` | Colab CPU: click Generate and validate the `anima_request.json` the UI produced |
| `test_runtime_import.py` | importing the runtime boots nothing, and the jitted-function census is intact (this caught 4 dropped `@jax.jit` decorators). Pure CPU |
| `lllite_parity.py` | LLLite matches the ComfyUI reference (conditioning ~2.7e-06, 828 tensors, 0 missing) |
| `lllite_scan_test.py` | LLLite rides `nn.scan`; scan ≡ loop (1.1e-05); strength 0 is bit-exact |
| `lllite_full_forward.py` | the real transformer forward with LLLite; effect linear in strength (set `LL_LAYERS=28` for production depth) |
| `lllite_block_hook.py` | block-level hook wiring |
| `test_server_json_contract.py`, `test_decode_ui_contract.py`, `test_help_content.py`, `test_regional_editor.py`, `test_regional_end_ui.py`, `test_stall_watchdog.py` | server/UI contracts and the watchdog |
| `test_regional_lora.py` | per-region LoRA: runtime tree ≡ merged weights (**2.4e-06** fp32, **0.012 %** bf16), two stacks on one box, rank padding, host/device lifecycle, base-prompt-LoRA + box-LoRA + box-with-none, and the 16 GB full-load budget (**7.07 GB**, worst case 7.79 GB). Pure CPU |
| `_baseline_check.py` | the shared forward is **bit-identical** to the pre-regional-LoRA baseline on both existing paths (plain + SnapRef adapter). Pure CPU |
| `_wiring_probe.py`, `_resolve_probe.py` | the wiring `test_regional_lora.py` depends on: plain CFG grows no `lora=` kwarg, a region tree reaches the forward, names resolve to files, unknown names are reported. Pure CPU |
| `test_lora_download_auth.py` | the civitai download 403, pinned: a 307 to a pre-signed R2 URL must NOT carry the `Authorization` header (R2 reads it as SigV4 and answers `Missing x-amz-content-sha256`), while a same-host redirect keeps it. Local servers only, no network, no token |
| `test_result_panels.py` | Basic and Regional each keep their own result panel: a run routed to one leaves the other untouched, the mode travels as the last click input and is popped before `start_gen_runs` sees it, the seed readout formats single and batch, and result→SnapRef refuses at three | Pure CPU |
| `test_progress_plan.py` | the run plan: units sum over merge + encode + reference + control + regional + denoise + decode, the bar never goes backwards or past 100%, fractions clamp, and the UI falls back to step counting for a record with no plan. Pure CPU |
| `test_regional_default_off.py` | an untouched editor emits a **plain** request (no regional / lllite / snapref / lora keys), and every Include box defaults off. Pure CPU |
| `test_regional_empty_prompt.py` | a ticked box with no prompt is refused **before** the request is written, naming the box; SnapRef + regional can coexist; the server still rejects the same case directly. Run from the workspace root |
| `test_weight_sources.py` | the base-repo `allow_patterns` covers every subfolder the runtime reads and still excludes `transformer/` + `text_conditioner/`, in both directions. Pure CPU |
| `test_settings_persist.py` | the localStorage round trip: saved form values restore into the same widgets, including the mode. Browser-backed |

`ops/run_all_checks.py` runs every `test_*.py` and prints one line each — `<n>/<n> pass`. Two files
resolve inputs from the workspace root (`test_notebook_fallbacks.py`, `test_regional_empty_prompt.py`),
so the runner tries the repo first and then one level up.

## Tooling — used, load-bearing

| File | Purpose |
|---|---|
| `anima_tpu_bootstrap.py` | Colab VM bootstrap: clone, overlay model files, setup, import check. **Setup only** — generation is the server's job |

## Probes — past diagnostics, kept for reproducibility

Three SnapRef files remain, the minimum needed to redo that investigation: `snapref_scan_probe.py`
(the scan-vs-loop driver), `snapref_fetch_weights.py` (fetches only the checkpoint subsets the
runtime reads) and `snapref_make_reference.py` (builds the reference images the probes expect).

Everything else from that line was deleted: `snapref_scan_probe{2,3,4}.py`, the three
`snapref_dd_*.js` steps, the seven `snapref_ui_*.js` UI-capture scripts (their contracts are now
asserted by `test_*_ui_contract.py`), plus `snapref_cpu_probe.py`, `snapref_e2e_driver.py`,
`snapref_mp_find.js` and `snapref_start_server.py`. Also gone: `_phase1{a_analysis,a_wrap,b_extract,b_hoist}_*.py`
and `_phase1c_boot.py` — one-shot refactor edits that have been applied to `pipeline.py`;
`_phase1c_boot.py` refused to run twice by its own guard.

`browser_test.py` — standalone browser smoke test.

## Running them

The `lllite_*` checks resolve the HF cache relative to the current directory, so run them
from the workspace root (one level above this repo):

```bash
PYTHONPATH=maxdiffusion/src python maxdiffusion/ops/lllite_scan_test.py
```

`test_control_modes.py`, `test_forward_adapters.py` and `test_forward_equivalence.py` resolve
paths from `__file__` and run from any directory. The `lllite_*` checks still expect the
workspace root; making their checkpoint paths absolute is tracked in `docs/REFACTOR_PLAN.md`.

## Deleting

Pruning the superseded files is a judgement call, not a mechanical one: they are not
referenced by code, CI or the docs, but they are also the only remaining record of how
certain SnapRef behaviour was established. Decide per file; do not bulk-delete.
