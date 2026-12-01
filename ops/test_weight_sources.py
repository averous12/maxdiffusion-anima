"""Guard: the runtime downloads only the base-repo subfolders it actually reads.

The diffusers base repo is 5.64 GB. The server reads 1.46 GB of it -- the two tokenizers, the
Qwen3 text encoder (+ config.json) and the VAE -- and takes the transformer and the llm_adapter
from the single-file ComfyUI checkpoint (ANIMA_AESTHETIC_FILE) instead. A bare snapshot_download
pulled the unused transformer/ (3.91 GB) and text_conditioner/ (269 MB) on every cold boot.

This pins the allow_patterns list to the code, in both directions:
  * every `snapshot_dir/<sub>` the runtime reads must be covered by a pattern;
  * the two dead folders must stay uncovered (ANIMA_BASE_FULL=1 is the documented escape hatch).
Static only: no network, no weights, runs in a fraction of a second.
"""
from __future__ import annotations

import ast
import fnmatch
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PIPELINE = os.path.join(ROOT, "src", "maxdiffusion", "runtime", "pipeline.py")

# Measured from the HF repo tree (blob sizes), used only for the savings readout.
SIZES_MB = {
    "transformer": 3912.9,
    "text_encoder": 1192.1,
    "text_conditioner": 269.3,
    "vae": 253.8,
    "tokenizer": 11.4,
    "t5_tokenizer": 2.4,
}
DEAD = ("transformer", "text_conditioner")
REQUIRED = ("tokenizer", "t5_tokenizer", "text_encoder", "vae")


def main() -> int:
  tree = ast.parse(open(PIPELINE, encoding="utf-8").read())

  patterns = None
  reads: set[str] = set()
  subfolders: set[str] = set()
  has_override = False

  for node in ast.walk(tree):
    if isinstance(node, ast.Assign):
      for t in node.targets:
        if isinstance(t, ast.Name) and t.id == "BASE_PATTERNS":
          if isinstance(node.value, ast.List):
            patterns = [e.value for e in node.value.elts if isinstance(e, ast.Constant)]
          elif isinstance(node.value, ast.Constant) and node.value.value is None:
            has_override = True
    if isinstance(node, ast.If):
      src = ast.dump(node.test)
      if "ANIMA_BASE_FULL" in src:
        has_override = True
        print("  PASS  ANIMA_BASE_FULL escape hatch present")
    if isinstance(node, ast.Call):
      f = node.func
      # os.path.join(snapshot_dir, "<sub>", ...)
      if (isinstance(f, ast.Attribute) and f.attr == "join" and node.args
          and isinstance(node.args[0], ast.Name) and node.args[0].id == "snapshot_dir"
          and len(node.args) > 1 and isinstance(node.args[1], ast.Constant)):
        reads.add(node.args[1].value)
      # from_pretrained(..., subfolder="<sub>")
      for kw in node.keywords:
        if kw.arg == "subfolder" and isinstance(kw.value, ast.Constant):
          subfolders.add(kw.value.value)

  ok = True

  def check(label: str, cond: bool, detail: str = "") -> None:
    nonlocal ok
    print(("  PASS  " if cond else "  FAIL  ") + label + (f"   {detail}" if detail else ""))
    ok = ok and cond

  check("BASE_PATTERNS found in runtime", patterns is not None, str(patterns))
  if patterns is None:
    print("\nRESULT: WEIGHT SOURCE GUARD FAILED")
    return 1

  print(f"  info  patterns: {patterns}")
  print(f"  info  snapshot_dir reads: {sorted(reads) or '(none parsed)'}")
  print(f"  info  from_pretrained subfolders: {sorted(subfolders) or '(none)'}")

  needed = reads | subfolders

  def covered(sub: str) -> bool:
    # "text_encoder/*" describes children of the folder, so probe with a child path
    return any(fnmatch.fnmatch(sub + "/probe", p) for p in patterns)

  uncovered = sorted(s for s in needed if not covered(s))
  check("every subfolder the runtime reads is covered", not uncovered, str(uncovered))

  for sub in REQUIRED:
    check(f"{sub}/ still fetched", covered(sub))

  leaked = [s for s in DEAD if covered(s)]
  check("dead folders not fetched", not leaked, str(leaked))

  used = sum(SIZES_MB[s] for s in REQUIRED)
  all_ = sum(SIZES_MB.values())
  print(f"  info  transfer {all_/1000:.2f} GB -> {used/1000:.2f} GB "
        f"(-{(all_-used)/1000:.2f} GB, {100*(all_-used)/all_:.0f}%)")

  print(f"\nRESULT: {'WEIGHT SOURCE GUARD OK' if ok else 'WEIGHT SOURCE GUARD FAILED'}")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
