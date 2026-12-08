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
PRODUCER = "bench/dist/moe/moe_reduce_rs/Proofs/Producer.lean"
D4_CHECK = "bench/dist/moe/moe_reduce_rs/check_sources.py"
AR_PUBLISH = "bench/dist/moe/moe_reduce_ar/Kernels.lean"
NEGATIVES = "tests/lean/dist/TritonDistRegions.lean"
EXPECTED = Counter({
    (MOE, "VeriTile.Bench.MoE.D4.moe_gather_rs_grouped_gemm_kernel.kernel"): 1,
    # A14 exception E5 (owner decision list ec, 2026-12-07; E1's conditions):
    # used only through `counterCut` in `Producer.lean`; verified mechanically below.
    (MOE, "VeriTile.Bench.MoE.D4.moe_gather_rs_grouped_gemm_persistent_kernel.kernel"): 1,
    (PUBLISH, "VeriTile.Bench.MoeReduceRS.nonPersistentPublish"): 1,
    # D5 excerpts ending inside `if thread_idx == 0:` with no closing `__syncthreads()`:
    # - `nonPersistentPublish` (D5:395-401, A14 exception E3, extended on E5-style
    #   conditions by owner decision list d5-optout option B, 2026-12-08, #1273) ends
    #   its kernel; used only through `private def counterCut` in D5 `Producer.lean`
    #   (plus `d5NonPersistentPublishNoRegionRoster` in `MoeReturn.lean`), checked below.
    # - `persistentPublish` (D5:476-482, A14 exception E4) closes the persistent loop
    #   body at D5:438 so only the excerpt is terminal (next iteration loads 443/446
    #   and the C store 474 follow thread 0's branch with no `__syncthreads`); source
    #   correspondence only. A proof over the persistent loop must not reuse it.
    (AR_PUBLISH, "VeriTile.Bench.MoeReduceAR.nonPersistentPublish"): 1,
    (AR_PUBLISH, "VeriTile.Bench.MoeReduceAR.persistentPublish"): 1,
    (NEGATIVES, "guarded rejection"): 2,
})
# Python files allowed to mention `tritonDist.inferImplicitRegions` (#1213, list ec):
# the checker itself and D4's `check_repair_controls`, which tests both default-A14
# refusals and E5 persistent thread election in Python-generated Lean.
EXPECTED_PYTHON = {
    "scripts/check_implicit_region_exceptions.py",
    D4_CHECK,
}
# A14 exception E4 (signed 2026-12-06) is for source correspondence only: no Lean
# module that can see it may use it. The check works per file: the module that
# defines it and the test module that holds its `regionPrograms = none` theorem
# are allowed whole, so a use added inside those two files is not caught.
# Conservative elsewhere: a bare `persistentPublish` token in any module
# importing the D5 kernels counts as a use.
AR_MODULE = "bench.dist.moe.moe_reduce_ar.Kernels"
AR_PRODUCER = "bench/dist/moe/moe_reduce_ar/Proofs/Producer.lean"
MOE_RETURN = "tests/lean/dist/MoeReturn.lean"
PERSISTENT = "persistentPublish"
PERSISTENT_ALLOWED = {AR_PUBLISH, MOE_RETURN}
AR_NONPERSISTENT = "nonPersistentPublish"
AR_NONPERSISTENT_ALLOWED = {AR_PUBLISH, MOE_RETURN, AR_PRODUCER}
E5_KERNEL = "moe_gather_rs_grouped_gemm_persistent_kernel"
E5_ALLOWED = {MOE, PRODUCER}


def check(root=ROOT):
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.lean"],
        cwd=root,
    ).decode().split("\0")
    lean_files = [name for name in files if name and (root / name).is_file()]
    found = Counter()
    for name in lean_files:
        path = root / name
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
    print("Five reviewed ordinary MoE declarations and two rejection clients match the allowlist.")
    check_no_persistent_consumer(root, lean_files)
    check_d5_nonpersistent_countercut_only(root, lean_files)
    check_e5_countercut_only(root, lean_files)
    check_python_generated_optouts(root)


def _seeing_module(root, files, target_module):
    """Return `(seeing, codes)` for files that transitively import `target_module`."""
    modules, imports, codes = {}, {}, {}
    for name in files:
        code = lean_code_mask((root / name).read_text())
        modules[".".join(Path(name).with_suffix("").parts)] = name
        imports[name] = {m for line in re.findall(r"^import\s+(.*)$", code, re.M) for m in line.split()}
        codes[name] = code
    seeing = {name for name in files if target_module in imports[name]}
    while True:
        more = {name for name in files
                if any(modules.get(m) in seeing for m in imports[name])} - seeing
        if not more:
            break
        seeing |= more
    return seeing, codes


def check_no_persistent_consumer(root, files):
    seeing, codes = _seeing_module(root, files, AR_MODULE)
    users = sorted(name for name in seeing - PERSISTENT_ALLOWED
                   if re.search(r"\b" + PERSISTENT + r"\b", codes.get(name, "")))
    if users:
        raise ValueError(f"MoeReduceAR.{PERSISTENT} (A14 exception E4) is source correspondence only; used in {users}")
    # shortcut: only looks for a code mention of the name; building MoeReturn is what proves the theorem.
    if not any(re.search(r"\bMoeReduceAR\.persistentPublish\b", codes.get(n, "")) for n in PERSISTENT_ALLOWED):
        raise ValueError("E4 regionPrograms = none theorem not found")
    print(f"MoeReduceAR.{PERSISTENT} (E4) has no consumer outside {sorted(PERSISTENT_ALLOWED)}.")


_CMD_KEYWORDS = (
    r"attribute|def|theorem|lemma|abbrev|instance|opaque|example|axiom|"
    r"structure|inductive|class|notation|infix[lr]?|prefix|postfix|macro|"
    r"macro_rules|syntax|elab|export|variable|universe|namespace|section|end|"
    r"open|private|protected|noncomputable|local|scoped|set_option"
)
_INDENTED_CMD_RE = re.compile(rf"^[ \t]+(?:@\[|(?:{_CMD_KEYWORDS})\b)", re.M)
_HEADER_EXTRA_CMD_RE = re.compile(rf"@\[|\b(?:{_CMD_KEYWORDS})\b")


def _col0_segments(code):
    """Split masked Lean code at every line starting in column 0 (`^\\S`).
    Returns `(header_line, segment_text)` pairs covering every byte of `code`
    so attributes (`@[...]`), `opaque`, `notation`, `open ... renaming`,
    `variable`, and bare preamble lines cannot hide inside a preceding decl."""
    starts = [m.start() for m in re.finditer(r"^\S", code, re.M)]
    segments = []
    if starts and starts[0] > 0:
        segments.append(("", code[:starts[0]]))
    elif not starts and code.strip():
        segments.append(("", code))
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(code)
        seg = code[start:end]
        header = seg.splitlines()[0] if seg else ""
        segments.append((header, seg))
    return segments


def _check_single_allowed_segment(code, token_pat, allowed_header_re, error_prefix, *, skip_header_re=None):
    """Require every match of `token_pat` in `code` to fall inside one column-0
    segment matching `allowed_header_re`, with no extra command keyword on the
    header line and no indented command-keyword line inside the segment body."""
    matches = []
    for header, seg in _col0_segments(code):
        if skip_header_re is not None and skip_header_re.match(header):
            continue
        if token_pat.search(seg):
            matches.append((header, seg))
    headers = [h for h, _ in matches]
    if len(matches) != 1:
        raise ValueError(f"{error_prefix}, found in {headers}")
    header, seg = matches[0]
    m = allowed_header_re.match(header)
    if not m:
        raise ValueError(f"{error_prefix}, found in {headers}")
    extra_hdr = _HEADER_EXTRA_CMD_RE.search(header[m.end():])
    if extra_hdr:
        raise ValueError(
            f"{error_prefix}: unexpected command `{extra_hdr.group(0)}` on header line {header!r}"
        )
    body = "\n".join(seg.splitlines()[1:])
    indented = _INDENTED_CMD_RE.search(body)
    if indented:
        raise ValueError(
            f"{error_prefix}: unexpected indented command `{indented.group(0).strip()}` inside segment"
        )


def check_d5_nonpersistent_countercut_only(root, files):
    """Verify D5 `MoeReduceAR.nonPersistentPublish` (E3, #1273) is used only via `Producer.counterCut` and `MoeReturn`'s `regionPrograms = none` theorem."""
    seeing, codes = _seeing_module(root, files, AR_MODULE)
    # Remaining textual gap: `AR_PUBLISH` (`bench/dist/moe/moe_reduce_ar/Kernels.lean`)
    # is allowed whole, so an alias or re-export defined inside `Kernels.lean` itself
    # is not caught by this check. Inside `MoeReturn.lean` and `Producer.lean`, splitting
    # at every column-0 line plus rejecting extra same-line or indented command keywords
    # inside the allowed segment fails closed on attributes, `opaque`, `notation`,
    # `open ... renaming`, indented decls, and same-line decls.
    other_users = sorted(
        name for name in seeing - AR_NONPERSISTENT_ALLOWED
        if re.search(r"\b" + AR_NONPERSISTENT + r"\b", codes.get(name, ""))
    )
    qualified_other = sorted(
        name for name in set(files) - AR_NONPERSISTENT_ALLOWED
        if re.search(r"\bMoeReduceAR\." + AR_NONPERSISTENT + r"\b", codes.get(name, ""))
    )
    bad = sorted(set(other_users) | set(qualified_other))
    if bad:
        raise ValueError(
            f"MoeReduceAR.{AR_NONPERSISTENT} (A14 exception E3, #1273) is counterCut-only; referenced in {bad}"
        )
    if MOE_RETURN not in codes:
        raise ValueError(f"E3 regionPrograms = none module {MOE_RETURN} not found")
    # Match both qualified `MoeReduceAR.nonPersistentPublish` and bare `nonPersistentPublish`,
    # while excluding D4's `MoeReduceRS.nonPersistentPublish`.
    d5_return_pat = re.compile(r"(?<!MoeReduceRS\.)\b" + AR_NONPERSISTENT + r"\b")
    _check_single_allowed_segment(
        codes[MOE_RETURN],
        d5_return_pat,
        re.compile(r"^theorem\s+d5NonPersistentPublishNoRegionRoster\b"),
        f"{MOE_RETURN}: MoeReduceAR.{AR_NONPERSISTENT} must appear only in "
        f"`theorem d5NonPersistentPublishNoRegionRoster`",
    )
    if AR_PRODUCER in codes:
        _check_single_allowed_segment(
            codes[AR_PRODUCER],
            re.compile(r"\b" + AR_NONPERSISTENT + r"\b"),
            re.compile(r"^private\s+def\s+counterCut\b"),
            f"{AR_PRODUCER}: {AR_NONPERSISTENT} must appear only in `private def counterCut`",
        )
        print(
            f"MoeReduceAR.{AR_NONPERSISTENT} (E3, #1273) is referenced only via "
            f"{AR_PRODUCER}:counterCut and {MOE_RETURN}:d5NonPersistentPublishNoRegionRoster."
        )
    else:
        print(
            f"MoeReduceAR.{AR_NONPERSISTENT} (E3, #1273) has no consumer outside "
            f"{AR_PUBLISH} and {MOE_RETURN}:d5NonPersistentPublishNoRegionRoster ({AR_PRODUCER} not yet present)."
        )


def check_e5_countercut_only(root, files):
    """Verify A14 exception E5 is used only through `Producer.counterCut` and `MoeReduceRS.persistentPublish` is gone."""
    # shortcut: checks only `bench/dist/moe/moe_reduce_rs/Kernels.lean` for `persistentPublish`.
    rs_code = lean_code_mask((root / PUBLISH).read_text())
    if re.search(r"\bpersistentPublish\b", rs_code):
        raise ValueError(f"{PUBLISH} must not define persistentPublish (deleted per #1213)")
    # shortcut: allows `ControlKernels.lean` whole (so an internal reuse there is not caught).
    # Inside `Producer.lean`, uses the same column-0 + same-line/indented-command check as E3.
    other_users = []
    for name in files:
        if name in E5_ALLOWED:
            continue
        code = lean_code_mask((root / name).read_text())
        if re.search(r"\b" + E5_KERNEL + r"\b", code):
            other_users.append(name)
    if other_users:
        raise ValueError(f"{E5_KERNEL} (A14 exception E5) is counterCut-only; referenced in {sorted(other_users)}")
    producer_code = lean_code_mask((root / PRODUCER).read_text())
    root_header_re = re.compile(r"^private\s+def\s+root\b")
    _check_single_allowed_segment(
        producer_code,
        re.compile(r"\b" + E5_KERNEL + r"\b"),
        root_header_re,
        f"{PRODUCER}: {E5_KERNEL} must appear only in `private def root`",
    )
    _check_single_allowed_segment(
        producer_code,
        re.compile(r"\broot\b"),
        re.compile(r"^(?:private\s+)?def\s+counterCut\b"),
        f"{PRODUCER}: `root` must be referenced only by `counterCut`",
        skip_header_re=root_header_re,
    )
    print(f"MoE.D4.{E5_KERNEL}.kernel (E5) is referenced only via {PRODUCER}:counterCut.")


def check_python_generated_optouts(root):
    """Verify every Python script mentioning `tritonDist.inferImplicitRegions` is allowlisted."""
    py_files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.py"],
        cwd=root,
    ).decode().split("\0")
    found = set()
    for name in py_files:
        if not name:
            continue
        path = root / name
        if not path.is_file():
            continue
        raw = path.read_text()
        if OPTION in raw:
            found.add(name)
    if found != EXPECTED_PYTHON:
        raise ValueError(
            f"unreviewed Python {OPTION} references {sorted(found - EXPECTED_PYTHON)}, "
            f"missing {sorted(EXPECTED_PYTHON - found)}"
        )
    d4_raw = (root / D4_CHECK).read_text()
    matches = re.findall(r"set_option\s+" + re.escape(OPTION) + r"\s+false\s+in", d4_raw)
    if len(matches) != 1 or "def check_repair_controls(" not in d4_raw:
        raise ValueError(f"{D4_CHECK}: expected exactly one reviewed opt-out directive in check_repair_controls")
    print(f"Python-generated {OPTION} allowlist matches ({D4_CHECK}:check_repair_controls).")


if __name__ == "__main__":
    check()
