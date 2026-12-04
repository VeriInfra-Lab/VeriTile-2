#!/usr/bin/env python3
"""Verify the UTF-8 §7 quotation and elaborated metadata against #768's approval."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# SHA-256 of the issue's three quoted paragraphs, separated by blank lines, no final LF.
APPROVED = "8dacefd287195d7a5c21e6790fad5ca3bbb40bcb0663b5755825fe505a1b408c"
HEADING = "### B3(b) `same_rank_stream_join_order`"
PROBE = """
import VeriTile.Dist.Assumptions
open VeriTile.Dist
#eval IO.println (Lean.toJson (TrustAssumptions.same_rank_stream_join_order
  ⟨0, ⟨0, 0⟩, ⟨0, 1⟩, "", [], 0⟩).sourceOrRationale).compress
"""


def main():
    document = (ROOT / "documents/dist/PrimitiveSources.md").read_text(encoding="utf-8")
    section = document.split(HEADING + "\n", 1)[1].split("\n### ", 1)[0]
    quoted = "\n".join(line[1:].removeprefix(" ") for line in section.splitlines()
                       if line.startswith(">"))
    output = subprocess.check_output(["lake", "env", "lean", "--stdin"], cwd=ROOT,
                                     input=PROBE, text=True)
    registered = json.loads(output)
    for source, text in [("PrimitiveSources §7", quoted), ("elaborated assumption", registered)]:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest != APPROVED:
            raise SystemExit(f"{source}: expected {APPROVED}, got {digest}")
        print(f"{source}: {digest}")


if __name__ == "__main__":
    main()
