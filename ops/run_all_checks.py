"""Run every check in ops/ and print one line each.

No TPU, no network. Two checks resolve their inputs from the workspace root
(`test_notebook_fallbacks.py` needs the sibling notebook, `test_regional_empty_prompt.py` needs
`samples/pose4_control.png`), so each script is tried from the repo and then one level up and the
first cwd that passes wins.

    python ops/run_all_checks.py            # whole suite
    python ops/run_all_checks.py regional   # only names containing "regional"

Exit code is 0 only when every check passes, so it drops straight into CI.
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PARENT = os.path.dirname(REPO)
PER_CHECK_TIMEOUT = 150


def checks(filt=None):
    names = sorted(n for n in os.listdir(HERE)
                   if n.startswith("test_") and n.endswith(".py"))
    if filt:
        names = [n for n in names if filt in n]
    return names


def run(name):
    env = dict(os.environ,
               PYTHONPATH=os.pathsep.join(os.path.join(REPO, d) for d in ("src", "scripts", "ops")),
               JAX_PLATFORMS="cpu")
    tails = []
    for cwd in (REPO, PARENT):
        try:
            proc = subprocess.run([sys.executable, os.path.join(HERE, name)], cwd=cwd,
                                  capture_output=True, text=True, timeout=PER_CHECK_TIMEOUT,
                                  env=env)
        except subprocess.TimeoutExpired:
            tails.append("TIMEOUT")
            continue
        out = (proc.stdout or "").strip().splitlines()
        tail = out[-1] if out else ((proc.stderr or "").strip().splitlines() or ["?"])[-1]
        if proc.returncode == 0:
            return True, tail
        tails.append(tail)

    # Neither cwd passed. Several checks read inputs with workspace-root relative paths, so a
    # FileNotFoundError from the repo cwd is expected and says nothing -- prefer reporting a
    # real verdict, and only call it SKIP when every attempt merely skipped.
    failed = [t for t in tails if t and not t.upper().startswith(("SKIP", "FILE"))]
    if failed:
        return False, failed[-1]
    if any(t.upper().startswith("SKIP") for t in tails):
        return False, "SKIP (input missing, not run)"
    return False, (tails[-1] if tails else "?")


def main(argv):
    filt = argv[1] if len(argv) > 1 else None
    names = checks(filt)
    if not names:
        print("no checks matched")
        return 1
    failed = []
    for name in names:
        ok, tail = run(name)
        print(f"{'PASS' if ok else 'FAIL'}  {name:34s} {tail[:96]}", flush=True)
        if not ok:
            failed.append(name)
    print(f"\n{len(names) - len(failed)}/{len(names)} pass")
    if failed:
        print("failed: " + ", ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
