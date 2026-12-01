"""The run plan: one bar covering encode -> denoise -> decode.

Pure arithmetic plus the UI's reader, so this runs with no TPU. The plan decides its
units from the request the same way the pipeline decides which phases to run.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]

from maxdiffusion.runtime.pipeline import _Plan  # noqa: E402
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


def build(lora=False, snapref=False, control=False, regional=False, steps=14):
    """The same composition handle_request uses."""
    plan = _Plan()
    if lora:
        plan.add("lora merge")
    plan.add("text encode")
    if snapref:
        plan.add("reference encode")
    if control:
        plan.add("control image")
    if regional:
        plan.add("regional prompts")
    plan.add("denoise", steps)
    plan.add("decode")
    return plan


def test_plain_run_is_encode_denoise_decode():
    plan = build(steps=14)
    check("plain total is 1 + 14 + 1", plan.total == 16, str(plan.total))
    check("plain description", plan.describe() == "text encode:1 + denoise:14 + decode:1",
          plan.describe())
    check("decode starts after 15 units", plan.before("decode") == 15)
    check("denoise starts after the encode", plan.before("denoise") == 1)


def test_every_optional_phase_adds_one():
    plan = build(lora=True, snapref=True, control=True, regional=True, steps=30)
    # five one-unit phases (merge, text, reference, control, regional) + 30 + decode
    check("all phases: 5 + 30 + 1", plan.total == 36, str(plan.total))
    check("order is the order the run does them",
          plan.describe() ==
          "lora merge:1 + text encode:1 + reference encode:1 + control image:1 + "
          "regional prompts:1 + denoise:30 + decode:1", plan.describe())


def test_duplicate_add_is_ignored():
    plan = _Plan()
    plan.add("text encode").add("text encode", 5)
    check("a phase cannot be added twice", plan.total == 1, str(plan.total))


def test_units_monotonic_and_reach_one_hundred():
    """Walk a realistic run and assert the bar never goes backwards or overshoots."""
    plan = build(lora=True, snapref=True, regional=True, steps=14)
    seq = [plan.at("text encode", 0.0), plan.at("text encode", 1.0),
           plan.at("reference encode", 0.0), plan.at("regional prompts", 0.0)]
    seq += [plan.at("denoise", (i + 1) / 14) for i in range(14)]
    seq += [plan.at("decode", 0.0), plan.finished()]

    pcts = [100.0 * d["done_units"] / d["total_units"] for d in seq]
    check("bar never goes backwards", all(b >= a - 1e-9 for a, b in zip(pcts, pcts[1:])),
          str([round(x) for x in pcts]))
    # A LoRA merge runs before the first record, so this run does NOT start at 0% --
    # one unit is already done. That is the correct reading, not a rounding artefact.
    check("bar opens at the merge already done",
          abs(pcts[0] - 100.0 / plan.total) < 1e-9, str(pcts[0]))
    check("a run with no merge opens at zero",
          build(steps=14).at("text encode", 0.0)["done_units"] == 0)
    check("bar ends at 100", abs(pcts[-1] - 100.0) < 1e-9, str(pcts[-1]))
    check("total is stable through the whole run",
          len({d["total_units"] for d in seq}) == 1, str({d["total_units"] for d in seq}))
    check("every record names its phase", all(d.get("phase") for d in seq))


def test_fraction_is_clamped():
    plan = build(steps=4)
    check("frac above 1 clamps", plan.at("denoise", 9.0)["done_units"] == 1 + 4)
    check("frac below 0 clamps", plan.at("denoise", -3.0)["done_units"] == 1)


def test_unknown_phase_does_not_crash():
    """A record from a phase this plan never added must still render."""
    plan = build(steps=4)
    got = plan.at("something else")
    check("unknown phase starts where the plan ends", got["done_units"] == plan.total,
          str(got))


def test_ui_reads_the_plan():
    prog = {"stage": "snapref", "phase": "reference encode",
            "done_units": 2, "total_units": 18, "step": 0, "steps": 14}
    pct, label = ui._progress_frac(prog)
    check("percent comes from units", pct == 11, str(pct))     # 2/18
    check("label names the phase", label == "reference encode", label)

    mid = {"stage": "denoise", "phase": "denoise", "done_units": 8,
           "total_units": 18, "step": 7, "steps": 14}
    pct, label = ui._progress_frac(mid)
    check("denoise keeps its step label", label == "denoise 7/14", label)
    check("denoise percent is still unit based", pct == 44, str(pct))

    done = {"stage": "done", "phase": "done", "done_units": 18, "total_units": 18}
    check("done is 100", ui._progress_frac(done) == (100, "done"), str(ui._progress_frac(done)))


def test_ui_falls_back_for_old_records():
    old = {"stage": "denoise", "step": 7, "steps": 14}
    pct, label = ui._progress_frac(old, 14)
    check("old record still shows steps", (pct, label) == (50, "step 7/14"),
          str((pct, label)))
    check("nothing at all is safe", ui._progress_frac({}, 10) == (0, "step 0/10"),
          str(ui._progress_frac({}, 10)))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
    print(f"PROGRESS_PLAN {PASS}/{PASS + FAIL}")
    sys.exit(1 if FAIL else 0)
