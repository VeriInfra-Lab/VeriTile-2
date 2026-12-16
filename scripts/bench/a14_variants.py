"""Materialize the unsigned A14 candidates without changing the quoted D1/D2 sources.

Use --out DIR with --nvidia PATH pointing at third_party/nvidia of Triton
f797708c0626e5f9840ca5b0a98790e2c7cb09ad. The host grid is not the block
shape. The CUDA backend's driver.c:857-859 sets (32 * num_warps, 1, 1).
The two build constants are defined in language/cuda/utils.py:17-23.
"""
import argparse
from hashlib import sha256
from pathlib import Path

MOE = Path(__file__).resolve().parents[2] / "bench/dist/moe"
D1 = "all_to_all_single_2d"
D2 = "all_to_all_vdev_2d_offset"
INPUTS = {
    D1 + "_fixed": (D1, "6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4"),
    D2 + "_fixed": (D2, "56ab86f4de8e5fe4c4617816705a572a67a6bd78ba3ea74ca95ac02702ebc6f1"),
    D2 + "_aligned": (D2, "0a9e69837bd27a18a77c9aaa345815cdb705e1cf888df793e9d3c655451314c2"),
}
BACKEND = {
    "backend/driver.c": "835f068cf517d237dc62be91275261e260c2bae985a9242fd28866303c1e5a60",
    "language/cuda/utils.py": "a610dc5c215589aab7a784e1c07acef3e16d53ef00f08de793899964956f4e2a",
}
GUARD = (
    "    tl.static_assert(tl.extra.cuda.num_warps() == 32)\n"
    "    tl.static_assert(tl.extra.cuda.num_threads() == 1024)\n"
)


def pinned(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"review changed A14 input: {path}")
    return data.decode()


def render(name):
    family, digest = INPUTS[name]
    lines = pinned(MOE / family / (name + ".py"), digest).splitlines(keepends=True)
    # Coordinates are one-based, inclusive, in the pinned repaired sources.
    if family == D1:
        lines[34] += "from triton_dist.language.extra.cuda.language_extra import __syncthreads\n"
        entries = (57, 94)
        regions = [(96, 97)]
    else:
        delta = 3 if name.endswith("_aligned") else 0
        entries = (221 + delta,)
        # Independent pairs even at adjacent sites. Leave extra_barrier=False,
        # the existing conditional barrier, and the entire V2 kernel alone.
        regions = [(a + delta, b + delta) for a, b in ((179, 197), (199, 199), (243, 243))]
    for line in entries:
        lines[line - 1] = GUARD + lines[line - 1]
    for first, last in regions:
        text = lines[first - 1]
        sync = text[:len(text) - len(text.lstrip())] + "__syncthreads()  # A14\n"
        lines[first - 1] = sync + text
        lines[last - 1] += sync
    return "# Unsigned A14 variant (#1791). Adds block guards and explicit CTA barriers.\n" + "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvidia", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    for path, digest in BACKEND.items():
        pinned(args.nvidia / path, digest)
    files = {name: render(name) for name in INPUTS}
    args.out.mkdir()
    for name, source in files.items():
        (args.out / (name + "_a14.py")).write_text(source, encoding="utf-8")


if __name__ == "__main__":
    main()
