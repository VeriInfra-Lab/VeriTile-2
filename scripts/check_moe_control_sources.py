"""Verify the complete MoE quotations, optionally against the pinned checkout."""
import argparse
import ast
import hashlib
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PIN = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"
SOURCES = {
    "D4": ("moe_reduce_rs", "85002be7b57a4f26bc0910599621902f9e9c5b9782e63588474e1092be7214a1", {
        "moe_gather_rs_grouped_gemm_kernel": "0a4e462df083a97337bd789a505a65d97c5208c93a91e76de1a62411d086f33f",
        "moe_gather_rs_grouped_gemm_persistent_kernel": "f7d216fcb265469f8b8d71427ac835ab6db4068659879968c2202989d628e29c",
        "moe_grouped_gemm_kernel": "fd9848d2ccba3a1e8c1a180712597bed7740b22bc9a4162004f69ae970936c95",
        "moe_grouped_gemm_persistent_kernel": "708bfe1db100da07ff37d94ed198ba0095424a84625b4b5b7fa45d6ce3e261b4",
    }),
    "D6": ("allgather_group_gemm", "b8e743943486dd1b73f5eeec599d1242510ec29ea95e9ace13233cf9af963b3a", {
        "kernel_consumer_m_parallel_scatter_group_gemm": "16983ae9e1e9a5c406fe7ffc2512f26b43631c8b1d84a1c0b6a8d67e6d280b61",
        "moe_grouped_gemm_kernel": "87e3d41f820bba4f3417e0223fe41a01c87892ef10512b6e698653c701d8790b",
        "moe_grouped_gemm_persistent_kernel": "a6de6d064a29f06474b29970b44107e1e122790021e8242f69cfd6f0ebdab692",
    }),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check(lean, checkout):
    for family, (filename, file_digest, roots) in SOURCES.items():
        section = lean.split(f"\nnamespace {family}\n", 1)[1].split(f"\nend {family}\n", 1)[0]
        names = re.findall(r"^namespace (\w+)$", section, re.MULTILINE)
        assert len(names) == len(roots) and set(names) == roots.keys(), (family, names)
        if checkout:
            raw = (checkout / "python/triton_dist/kernels/nvidia" / f"{filename}.py").read_bytes()
            assert digest(raw) == file_digest, f"{filename}.py differs from {PIN}"
            lines = raw.decode().splitlines()
            functions = {n.name: n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)}
        for name, body_digest in roots.items():
            kernel = section.split(f"\nnamespace {name}\n", 1)[1].split(f"\nend {name}\n", 1)[0]
            body, = re.findall(r"\] in triton \{\n(.*?)\n\}", kernel, re.DOTALL)
            assert digest(body.encode()) == body_digest, f"changed quotation: {family}.{name}"
            if checkout:
                fn = functions[name]
                assert body == "\n".join(lines[fn.body[0].lineno - 1:fn.end_lineno]), name
    count = sum(len(roots) for _, _, roots in SOURCES.values())
    print(f"{count} complete MoE source bodies match {PIN}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, metavar="TRITON_DISTRIBUTED")
    args = parser.parse_args()
    check((ROOT / "bench/dist/moe/ControlKernels.lean").read_text(), args.checkout)
