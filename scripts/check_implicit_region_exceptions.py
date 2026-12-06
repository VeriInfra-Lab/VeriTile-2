"""Check declarations that retain ordinary source IR instead of inferring a SIMT region."""
from collections import Counter
from pathlib import Path
import re
import subprocess

from bench.audit_source import _lean_namespace_at, lean_code_mask

ROOT = Path(__file__).resolve().parents[1]
OPTION = "tritonDist.inferImplicitRegions"
MOE = "bench/dist/moe/ControlKernels.lean"
PUBLISH = "bench/dist/moe/moe_reduce_rs/Kernels.lean"
AR_PUBLISH = "bench/dist/moe/moe_reduce_ar/Kernels.lean"
NEGATIVES = "tests/lean/dist/TritonDistRegions.lean"
EXPECTED = Counter({
    (MOE, "VeriTile.Bench.MoE.D4.moe_gather_rs_grouped_gemm_kernel.kernel"): 1,
    (PUBLISH, "VeriTile.Bench.MoeReduceRS.nonPersistentPublish"): 1,
    # Source-correspondence-only D5 excerpts ending inside `if thread_idx == 0:`
    # with no closing `__syncthreads()`: `nonPersistentPublish` (D5:395-401) ends
    # its kernel, whereas `persistentPublish` (D5:476-482) closes the persistent
    # loop body at D5:438 so only the excerpt is terminal (next iteration loads
    # 443/446 and the C store 474 follow thread 0's branch with no `__syncthreads`).
    # A proof over the persistent loop must not reuse this ordinary reading.
    (AR_PUBLISH, "VeriTile.Bench.MoeReduceAR.nonPersistentPublish"): 1,
    (AR_PUBLISH, "VeriTile.Bench.MoeReduceAR.persistentPublish"): 1,
    (NEGATIVES, "guarded rejection"): 2,
})
# A14 exception E4 (signed 2026-12-06) is for source correspondence only: no Lean
# module that can see it may use it. The check works per file: the module that
# defines it and the test module that holds its `regionPrograms = none` theorem
# are allowed whole, so a use added inside those two files is not caught.
# Conservative elsewhere: a bare `persistentPublish` token in any module
# importing the D5 kernels counts as a use.
AR_MODULE = "bench.dist.moe.moe_reduce_ar.Kernels"
PERSISTENT = "persistentPublish"
PERSISTENT_ALLOWED = {AR_PUBLISH, "tests/lean/dist/MoeReturn.lean"}


def check(root=ROOT):
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.lean"],
        cwd=root,
    ).decode().split("\0")
    found = Counter()
    for name in filter(None, files):
        path = root / name
        if not path.is_file():
            continue
        raw = path.read_text()
        if OPTION not in raw:
            continue
        code = lean_code_mask(raw)
        for match in re.finditer(r"\bset_option\s+" + re.escape(OPTION) + r"\s+false\b", code):
            after = code[match.end():]
            decl = re.match(r"\s+in\s+def\s+([\w.]+)\b", after)
            if decl:
                key = ".".join((*_lean_namespace_at(code, match.start()), decl[1]))
            elif name == NEGATIVES and re.match(r"\s+in\s+#guard_msgs\s+in\s+example\b", after):
                # Each client expects an error and introduces no reusable declaration.
                key = "guarded rejection"
            else:
                raise ValueError(f"{path}:{raw.count(chr(10), 0, match.start()) + 1}: unexpected {OPTION} override")
            found[name, key] += 1
    if found != EXPECTED:
        raise ValueError(f"unreviewed opt-outs {dict(found - EXPECTED)}, missing {dict(EXPECTED - found)}")
    print("Four reviewed ordinary MoE declarations and two rejection clients match the allowlist.")
    check_no_persistent_consumer(root, [name for name in files if name and (root / name).is_file()])


def check_no_persistent_consumer(root, files):
    modules, imports, codes = {}, {}, {}
    for name in files:
        code = lean_code_mask((root / name).read_text())
        modules[".".join(Path(name).with_suffix("").parts)] = name
        imports[name] = {m for line in re.findall(r"^import\s+(.*)$", code, re.M) for m in line.split()}
        codes[name] = code
    seeing = {name for name in files if AR_MODULE in imports[name]}
    while True:
        more = {name for name in files
                if any(modules.get(m) in seeing for m in imports[name])} - seeing
        if not more:
            break
        seeing |= more
    users = sorted(name for name in seeing - PERSISTENT_ALLOWED
                   if re.search(r"\b" + PERSISTENT + r"\b", codes.get(name, "")))
    if users:
        raise ValueError(f"MoeReduceAR.{PERSISTENT} (A14 exception E4) is source correspondence only; used in {users}")
    # shortcut: only looks for a code mention of the name; building MoeReturn is what proves the theorem.
    if not any(re.search(r"\bMoeReduceAR\.persistentPublish\b", codes.get(n, "")) for n in PERSISTENT_ALLOWED):
        raise ValueError("E4 regionPrograms = none theorem not found")
    print(f"MoeReduceAR.{PERSISTENT} (E4) has no consumer outside {sorted(PERSISTENT_ALLOWED)}.")


if __name__ == "__main__":
    check()
