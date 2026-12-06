#!/usr/bin/env python3
"""Check the A14 lane-source call clause in PrimitiveSources.md against its signed hash.

The owner signed the clause of #1097 comment 7438974766 by its SHA-256 on
2026-12-06 (#183). The hashed block runs from its bold heading through
"remains refused (A13)." and ends with one LF.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPROVED = "01b2f04077af88451bc0dee043da843fcd6a0c7cd7b807be05feb56720b3f212"
START = "**Lane-source calls (reading of the implicit-region clause, decision ck(b)).**"
END = "remains refused (A13).\n"


def main():
    # read_bytes keeps any CR, so a changed line ending inside the clause changes the digest.
    document = (ROOT / "documents/dist/PrimitiveSources.md").read_bytes().decode("utf-8")
    section = document.split("\n### A14 `simt_region_handoff`\n", 1)[1].split("\n### ", 1)[0]
    if section.count(START) != 1:
        raise SystemExit(f"A14: expected the lane-source call clause once, found {section.count(START)}")
    start = section.index(START)
    clause = section[start:section.index(END, start) + len(END)]
    digest = hashlib.sha256(clause.encode("utf-8")).hexdigest()
    if digest != APPROVED:
        raise SystemExit(f"A14 lane-source call clause: expected {APPROVED}, got {digest}")
    print(f"A14 lane-source call clause: {digest}")


if __name__ == "__main__":
    main()
