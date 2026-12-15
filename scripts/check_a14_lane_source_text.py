#!/usr/bin/env python3
"""Check the signed A14 clauses in PrimitiveSources.md against their signed hashes.

The owner signed the lane-source call clause of #1097 comment 7438974766 by its
SHA-256 on 2026-12-06 (#183), and the A13 readings for lane-source paths
(#1476 Q1 (b), scope (B)) on 2026-12-12 (#1476 comment 7652026768). A13 reading 3
(#1476, D3) was signed by its SHA-256 on 2026-12-15 (owner list 34, #1534 comment
7719897484). A13 reading (b′) (D3 inventory row 5, repair C16; #1534, owner list 24,
2026-12-14: probe as a deviation; presented, not accepted) is pinned to the hash of
the text presented for signature. A13 reading 4 (#1476, D3) was signed by its
SHA-256 on 2026-12-15 (owner list 34); its block ends at "No other exceptions are
added.". Every other hashed block runs from its bold heading through "remains
refused (A13)." and ends with one LF.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
END = "remains refused (A13).\n"
CLAUSES = [
    ("A14 lane-source call clause",
     "**Lane-source calls (reading of the implicit-region clause, decision ck(b)).**",
     "01b2f04077af88451bc0dee043da843fcd6a0c7cd7b807be05feb56720b3f212"),
    ("A13 readings for lane-source paths",
     "**A13 readings for lane-source paths (decision #1476 Q1 (b)).**",
     "faa817200b242b02975f9e2a8e9a94efe61f2c743288081758ec3ae4d9d5d05d"),
    ("A13 reading 3 for lane-source paths (signed 2026-12-15, owner list 34)",
     "**A13 reading 3 for lane-source paths (decision #1476, D3 refusals 1 and 4).**",
     "f00f87fd3ff31d1ac6f3b50457ebb32a10704e05e2a81514f6d716b1fb80ac6b"),
    ("A13 reading (b′) for lane-source paths (presented, not signed)",
     "**A13 reading (b′) for lane-source paths (D3 inventory row 5, repair C16).**",
     "8c81a36c1f06ec5a3f85e62990fb6f57e32fd1d946da54cc7db03ea8cf3ef40c"),
    ("A13 reading 4 for lane-source paths (signed 2026-12-15, owner list 34)",
     "**Reading 4 for lane-source paths: warp-strided puts (decision #1476, D3 decision page §5 item 2).**",
     "134fba6c482e56870b3febf4b659ee9cf9e551aa1522bb3f18491001f4f56850", "No other exceptions are added.\n"),
]


def main():
    # read_bytes keeps any CR, so a changed line ending inside a clause changes the digest.
    document = (ROOT / "documents/dist/PrimitiveSources.md").read_bytes().decode("utf-8")
    section = document.split("\n### A14 `simt_region_handoff`\n", 1)[1].split("\n### ", 1)[0]
    for name, start, approved, *end in CLAUSES:
        end = end[0] if end else END
        if section.count(start) != 1:
            raise SystemExit(f"A14: expected the {name} once, found {section.count(start)}")
        begin = section.index(start)
        clause = section[begin:section.index(end, begin) + len(end)]
        digest = hashlib.sha256(clause.encode("utf-8")).hexdigest()
        if digest != approved:
            raise SystemExit(f"{name}: expected {approved}, got {digest}")
        print(f"{name}: {digest}")


if __name__ == "__main__":
    main()
