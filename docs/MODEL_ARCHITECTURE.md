# Architecture and status — Anima Flax port

> **Scope.** This is the *model and feature* map: what the transformer is, how the four
> conditioning features hook into it, which runtime supports which mode, and what is proven.
> For *serving* architecture — the persistent TPU server, Gradio UI, cloudflared tunnel and
> the file-based IPC protocol — see
> `anima_tpu_project/reports/ARCHITECTURE.md`. For TPU operational status see
> `anima_tpu_project/reports/CONSOLIDATED_STATUS.md`. A rendered diagram of this document
> lives at `docs/model-diagram.html`.

Anima (a flow-matching DiT image model) ported to JAX/Flax, with four conditioning
features layered on top: **LoRA**, **SnapRef** (character reference), **LLLite**
(ControlNet-LLLite: 3D pose / outline / regional control) and **regional** prompting.

This document is the map. It records what exists, which runtime supports what, and what is
actually proven versus assumed. Numbers here were measured on this machine or on TPU and
are labelled with the check that produced them; nothing is copied from a README.

Upstream: fork of `averous12/maxdiffusion-anima` (see `FORK_SUMMARY.md` for divergence).

---

## 1. Repository map

```
maxdiffusion/
├── src/maxdiffusion/
│   ├── runtime/                                    the generation runtime (real module)
│   │   └── pipeline.py               2002 L  boot() / serve() / handle_request()
│   ├── models/
│   │   ├── anima_cosmos_flax.py        697 L  transformer: _Attention / _Block / _ScannedBlock
│   │   ├── anima_lora_flax.py          695 L  LoRA load, merge, apply  ← no tests
│   │   ├── anima_lllite_flax.py        588 L  ControlNet-LLLite (28 blocks × attn q/k/v + mlp)
│   │   ├── anima_snapref_flax.py       462 L  SnapRef reference adapter
│   │   ├── anima_regional.py           267 L  region schedules and masks
│   │   ├── anima_pixel_head_flax.py    246 L  optional pixel-space decoder
│   │   ├── anima_control_modes.py      100 L  which control combos are legal (pure, testable)
│   │   └── anima_text_conditioner_flax.py 101 L  Qwen text conditioner
│   ├── schedulers/scheduling_flow_match_flax.py   flow-match sigma schedule
│   └── utils/                                      shared helpers
├── scripts/
│   ├── anima_aesthetic_server.py        27 L  launcher: env + subprocess, nothing else
│   ├── anima_gradio_ui.py             1920 L  browser UI over the server
│   ├── anima_regional_ui.py                   regional mask editor UI
│   ├── anima_colab_setup.py                   Colab venv bootstrap
│   ├── anima_cloudflared.py                   tunnel helper
│   └── anima_scan_e2e.py                      scan equivalence harness
├── docs/
│   ├── MODEL_ARCHITECTURE.md                  this document
│   ├── VALIDATION_MATRIX.md                   per-feature + per-combination validation state
│   ├── REFACTOR_PLAN.md                       what changed, what is outstanding
│   └── model-diagram.html                     rendered system diagram
└── ops/                                       35 checks / probes / tooling (see ops/README.md)
```

## 2. One runtime

**One runtime, two files.** `scripts/anima_aesthetic_server.py` is a 27-line launcher (env +
subprocess); the program itself is `src/maxdiffusion/runtime/pipeline.py`. Together they support
all six control modes.

The one-shot TPU driver (`anima_aesthetic_tpu.py`) existed only for validation and was
**deleted**: it duplicated the server's generation logic behind a `code` string and had to be
kept in step with the server by hand. It reached "plain + lllite" and could never exercise
SnapRef or regional — measured 0 references to either — so it was also structurally unable
to validate most of the surface. Its LLLite block is gone with it; the server is the single
implementation.

Generation on a TPU VM therefore means starting the server and posting a request to it, not
running a separate script.

The runtime used to be **98% a `code = r'''…'''` string** (1964 of 1996 lines) executed via
`subprocess.run`. It is now a real module: `src/maxdiffusion/runtime/pipeline.py`, launched with
`python -m maxdiffusion.runtime.pipeline`, with `boot()` / `serve()` / `handle_request()` as
addressable units and side-effect-free import. See `docs/REFACTOR_PLAN.md` for what moved and
what is still outstanding.

## 3. Control-mode matrix

| Mode | Server | Notes |
|---|---|---|
| plain | yes | baseline |
| regional | yes | |
| snapref | yes | |
| lllite | yes | |
| regional + snapref | yes | |
| lllite + snapref | yes | separate jit |
| regional + lllite | **refused** | rejected by design |

`regional + lllite` is refused in the server with `SUPPORTED_CONTROL_COMBOS` as the error
payload. The rule itself lives in `models/anima_control_modes.py`, not in the server's
request loop, so it is testable without booting the runtime:

```python
SUPPORTED_CONTROL_COMBOS = ("plain", "regional", "snapref", "lllite",
                            "regional+snapref", "lllite+snapref")
```

`resolve_control_modes(request)` returns the canonical mode name plus per-feature flags and
raises `ControlModeError` (a `ValueError`) for anything else. The server calls it **before**
encoding references or control maps, so an impossible request costs no TPU time.
`ops/test_control_modes.py` covers all 15 cases in milliseconds.

Reason: regional prediction replaces the base prediction per region, so a whole-image LLLite
control would be silently dropped — the image would look controlled while ignoring the
control map. Refusing is honest; silently ignoring is not.

## 4. System diagram

```mermaid
flowchart TD
    subgraph IN["Inputs"]
        P["prompt / negative"]
        CTL["control map<br/>3dpose / outline"]
        REF["reference image<br/>SnapRef"]
        MASK["region masks"]
        LORA["LoRA weights"]
    end

    subgraph COND["Conditioning"]
        TE["Qwen text conditioner<br/>anima_text_conditioner_flax"]
        VAE["Qwen VAE<br/>latent x 8"]
        LL["LLLite conditioner<br/>anima_lllite_flax<br/>bicubic to latentx8, letterbox<br/>→ (H/16)*(W/16) tokens"]
    end

    subgraph DIT["FlaxAnimaCosmosTransformer — 28 blocks via nn.scan"]
        PATCH["patchify latent"]
        subgraph BLK["_Block (one compiled body, looped)"]
            AD1["AdaLN norm1"]
            A1["attn1 self-attention<br/>← LoRA · SnapRef kv · LLLite q/k/v"]
            AD2["AdaLN norm2"]
            A2["attn2 cross-attention<br/>← LoRA · regional masks"]
            AD3["AdaLN norm3"]
            MLP["MLP<br/>← LoRA · LLLite mlp_layer1"]
        end
        FINAL["final layer + unpatchify"]
    end

    subgraph OUT["Decode"]
        DEC["VAE decode"]
        PH["pixel head (optional)"]
    end

    P --> TE
    CTL --> LL
    REF --> VAE
    P --> VAE
    TE --> A2
    LL --> A1
    LL --> MLP
    REF --> A1
    MASK --> A2
    LORA --> A1
    LORA --> MLP
    VAE --> PATCH --> BLK --> FINAL --> DEC
    FINAL -.-> PH
    DEC --> IMG["1024×1024 image"]
    PH -.-> IMG
```

### Where each feature hooks the transformer

| Feature | Hook point | Mechanism |
|---|---|---|
| **LoRA** | q/k/v/out projections, `ff_in`/`ff_out` | additive low-rank delta on the dense kernel |
| **SnapRef** | `attn1` | cached reference keys/values prepended; per-key bias on the score matrix |
| **LLLite** | **inputs** to q/k/v projections, and the MLP input | per-block FiLM-modulated residual, added pre-projection |
| **regional** | `attn2` | per-region attention masks during the scheduled window |

LLLite editing the q/k/v **inputs** (not the projections' output) matches the reference
implementation: `comfy/ldm/cosmos/predict2.py` runs the attention patch over
`q_input/k_input/v_input` before calling `q_proj/k_proj/v_proj`, which is what
`target_atomics = self_attn_q_pre, self_attn_kv_pre` means — the tensors are *named* `*_proj`
but are consumed as pre-projection. The port reproduces that ordering; it was confirmed
against a PyTorch transcription of `comfy/ldm/anima/lllite.py`, not inferred from shapes.

## 5. Validation status

> **This section is LLLite in depth. The full feature × combination matrix — WebUI, LoRA,
> SnapRef, regional, LLLite and their combinations — is in `docs/VALIDATION_MATRIX.md`.**
> Short version: only `plain` and `lllite` have ever run on TPU, LoRA has **no tests at all**,
> and `lllite + snapref` has a unit-tested jit but has never produced a pixel.

Proven — reproduced by a command in this repo:

| Claim | Number | Check |
|---|---|---|
| LLLite matches the ComfyUI reference | conditioning max abs diff **2.742e-06**, rel **9.379e-07**; 828 tensors, `missing=0 unexpected=0` | `ops/lllite_parity.py` |
| ...on all three checkpoints | 6200 / outline_7000 / regional_4335 → 2.742e-06 / 4.411e-06 / 5.305e-06 | `ops/lllite_parity.py` |
| LLLite rides `nn.scan`, scan ≡ loop | max abs diff **1.144e-05** (fp32 fusion order) | `ops/lllite_scan_test.py` |
| strength 0 is inert | **0.000e+00** vs no LLLite, bit-exact | `ops/lllite_scan_test.py`, `ops/lllite_full_forward.py` |
| full transformer forward, 28 layers | delta linear in strength: **3.41e-02 / 6.82e-02 / 1.36e-01** at 0.5 / 1.0 / 2.0 | `ops/lllite_full_forward.py` |
| token grid law | `(H/16)*(W/16)`; 1024² → **4096** | driver log, `match=True` |
| LLLite cost on TPU | **2303–2341 ms/step** vs **1896 ms/step** baseline (+21–24%) | TPU run, 20 steps — measured with the pre-refactor driver, since deleted; re-measure through the server |
| control changes the image | strength 1.0 vs 0.0 differ on **643,837 px** (mean 39.7, max 255) | TPU sweep, sha256 + pixel diff |
| letterbox preserves proportions | figure bbox aspect **1.724** vs true **1.720**; stretch gave **1.149** | `preprocess_control(aspect=...)` |
| control modes resolve correctly | **15/15** cases, 6/6 modes exercised, `regional+lllite` and 3-way refused | `ops/test_control_modes.py` |

Not proven — do not claim these:

* **Pose adherence is unproven.** The control demonstrably changes the image, but the
  generation has not yet been shown to reproduce the control's pose. The last judged run
  used strength 1.0 with a prompt that already implied the composition, so the result was
  consistent with the control being ignored.
* **Only the 3dpose checkpoint has run end to end.** outline_7000 and regional_4335 are
  parity-tested only.
* **`lllite + snapref` in one pass is untested.** The two hooks touch different tensors and
  the jit exists, but no combined run has been made.
* **SnapRef and regional have never run on TPU** through the driver (§2).

## 6. ops/ — probes, not library code

58 files. They are checks and diagnostics, not an API surface:

* `lllite_*` (4) — `lllite_parity.py`, `lllite_scan_test.py`, `lllite_full_forward.py`, `lllite_block_hook.py`: the four checks in §5
* `test_*` (33) — the runnable suite: control modes, forward adapters/equivalence, the server and UI contracts, regional editor and per-region LoRA, the run plan, result panels, the watchdog. `ops/run_all_checks.py` runs them all
* `snapref_*` (3) — the minimum needed to redo the SnapRef investigation: a scan driver, a weight fetcher and a reference builder. Probes, not assertions
* `cpu_*`, `webui_*` (8) — Colab-CPU setup, boot, drive and UI screenshot helpers
* `_baseline_check.py` + `baseline_forward.npz` — the forward is bit-identical to the pre-regional-LoRA baseline
* `anima_tpu_bootstrap.py` — Colab VM bootstrap: clone, overlay, setup, import check (setup only; generation is the server's job)

Pruned in the 2026-11-30 housekeeping: the `_phase1*` refactor one-shots (already applied), every
superseded `snapref_*` iteration, and `scripts/anima_headless_gen.py`, which no notebook or VM path
called any more. `ops/README.md` records what went and why.

## 7. Known issues

| Issue | Impact | Where |
|---|---|---|
| `adapter_block_map` assumes an iterable | `TypeError: 'int' object is not iterable` for a scalar layer count | `anima_snapref_flax.py:65` |
| **LoRA has no tests** | 112 runtime refs, zero assertions — regressions invisible until a run looks wrong | `ops/`, `tests/` (empty) |
| `lllite + snapref` untested | jit exists and kwargs are unit-tested, but it has never produced a pixel | — |
| Pose adherence unverified | effect proven (643,837 px differ), correctness not | `VALIDATION_MATRIX.md` §4 |
| `handle_request` still 467 lines, depth 16 | readable as a unit, but internally still deeply nested | `REFACTOR_PLAN.md` Phase 1 |
| `build()` is 328 lines | UI layout, widgets, wiring and defaults in one scope | `anima_gradio_ui.py` |
| Superseded `snapref_scan_probe{2,3,4}.py` | clutter in `ops/` | `ops/` |

The refactor that produced the current shape — and what is still outstanding — is written up
with measured baselines and per-phase acceptance criteria in `docs/REFACTOR_PLAN.md`. The
per-feature validation state, including LoRA's complete lack of tests, is in
`docs/VALIDATION_MATRIX.md`.

## 8. Running it

```bash
# CPU checks — no GPU/TPU required. Run from the workspace root for the lllite_* ones.
PYTHONPATH=src python ops/lllite_parity.py          # vs the ComfyUI reference
PYTHONPATH=src python ops/lllite_scan_test.py       # scan == loop, strength 0 inert
PYTHONPATH=src python ops/lllite_full_forward.py    # real transformer, 2 layers
LL_LAYERS=28 PYTHONPATH=src python ops/lllite_full_forward.py
PYTHONPATH=src python ops/test_control_modes.py     # the six modes + refusals
PYTHONPATH=src python ops/test_forward_adapters.py  # per-mode kwargs, no None leaks
PYTHONPATH=src python ops/test_forward_equivalence.py  # inference is bitwise unchanged
PYTHONPATH=src python ops/test_runtime_import.py    # import boots nothing; decorator census

# Launcher (unchanged interface — no args, env only)
python scripts/anima_aesthetic_server.py
#   equivalently:
python -m maxdiffusion.runtime.pipeline

# TPU: bootstrap the VM, then start the server and post a request to it
python ops/anima_tpu_bootstrap.py                   # clone, overlay, setup, import check
# generation is the server's job — there is no separate one-shot driver
```

LLLite is configured **per request**, in the `lllite` object of the request JSON:

| Field | Meaning |
|---|---|
| `image` | control map (3D pose / outline). **Required** — strength alone steers nothing |
| `model` | checkpoint name or path |
| `strength` | control strength |
| `aspect` | `letterbox` (default) or `stretch` |
| `start_percent` / `end_percent` | the sigma window the control is active in |
| `enabled` | `false` keeps the request plain |

The whole request is classified first by `resolve_control_modes`, so an unsupported
combination is refused before any encoding work begins.
