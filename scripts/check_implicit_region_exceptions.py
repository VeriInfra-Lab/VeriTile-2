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
# A13 reading 3 (#1476, D3 repairs C8 and C11; signed 2026-12-15, owner list 34), Coverage:
# `tritonDist.a13Reading3` is set only on the repaired D3 quotation and on the reading's
# front-end tests, each `set_option … true in` one declaration or one rejection client.
# The front end's reserved marker binding is spelled only in the front end, in this
# checker and in the test of its refusal.
R3_OPTION = "tritonDist.a13Reading3"
R3_MARKER = "__a13_reading3__"
D3_FIXED = "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/SourceCasesFixed.lean.in"
# R0 (#1739): the gate-built module, byte for byte D3_FIXED (check_sources.py), sets the same options.
D3_MODULE = "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/SourceCasesFixed.lean"
R3_TESTS = "tests/lean/dist/CheckedLaneScope.lean"
R3_BOTH = "tests/lean/dist/WarpStridedPuts.lean"
R3_FRONT = {
    "VeriTile/Dist/Frontend/TritonDist/Segments.lean",
    "VeriTile/Dist/Frontend/TritonDist/CheckedLaneScope.lean",
}
R3_EXPECTED = Counter({
    (D3_FIXED, "VeriTile.Bench.MoeAllToAllInterNode.all_to_all_v_2d_inter_node_kernel"): 1,
    (D3_MODULE, "VeriTile.Bench.MoeAllToAllInterNode.all_to_all_v_2d_inter_node_kernel"): 1,
    (R3_TESTS, "VeriTile.Tests.CheckedLaneScope.r3EntryB"): 1,
    (R3_TESTS, "VeriTile.Tests.CheckedLaneScope.r3EntryA"): 1,
    (R3_TESTS, "VeriTile.Tests.CheckedLaneScope.r3GridExit"): 1,
    (R3_TESTS, "VeriTile.Tests.CheckedLaneScope.r3GridExitAfterIf"): 1,
    (R3_TESTS, "VeriTile.Tests.CheckedLaneScope.r3C8Repaired"): 1,
    (R3_TESTS, "VeriTile.Tests.CheckedLaneScope.r3C11Repaired"): 1,
    # 15 reverse controls, the C2 routing control and the three marker-gating controls (#1621),
    # and the (b′) closer as an opening barrier (with reading (b′)'s option before this one).
    (R3_TESTS, "guarded rejection"): 20,
    # Both readings on the C11 shape (reading 4's test file).
    (R3_BOTH, "VeriTile.Tests.WarpStridedPuts.r34C11"): 1,
})
R3_FILES = R3_FRONT | {D3_FIXED, D3_MODULE, R3_TESTS, R3_BOTH, "scripts/check_implicit_region_exceptions.py",
                       "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/check_sources.py"}
R3_MARKER_FILES = {"VeriTile/Dist/Frontend/TritonDist/Segments.lean", R3_TESTS,
                   "scripts/check_implicit_region_exceptions.py"}
# Reading 4 (warp-strided puts; D3 decision page §5 item 2; clause 134fba6c…, signed 2026-12-15),
# Coverage: `tritonDist.warpStridedPuts` is set only on the repaired D3 quotation and on
# the reading's tests (target shapes and reverse controls), each `set_option … true in`
# one declaration or one rejection client.
WARP_OPTION = "tritonDist.warpStridedPuts"
D3_FIXED = "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/SourceCasesFixed.lean.in"
WARP_TESTS = "tests/lean/dist/WarpStridedPuts.lean"
WARP_EXPECTED = Counter({
    (D3_FIXED, "VeriTile.Bench.MoeAllToAllInterNode.all_to_all_v_2d_inter_node_kernel"): 1,
    (D3_MODULE, "VeriTile.Bench.MoeAllToAllInterNode.all_to_all_v_2d_inter_node_kernel"): 1,
    (WARP_TESTS, "VeriTile.Tests.WarpStridedPuts.d3Exchange"): 1,
    (WARP_TESTS, "VeriTile.Tests.WarpStridedPuts.d3ExchangeRelayStore"): 1,
    (WARP_TESTS, "guarded rejection"): 31,
    (WARP_TESTS, "VeriTile.Tests.WarpStridedPuts.r34C11"): 1,
})
# Every tracked file that names the option: its registration, the two Lean files that
# set it, this checker and the D3 source check (which pins the quotation's option line).
WARP_FILES = {
    "VeriTile/Dist/Frontend/TritonDist/CheckedLaneScope.lean", D3_FIXED, D3_MODULE, WARP_TESTS,
    "scripts/check_implicit_region_exceptions.py",
    "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/check_sources.py",
}
# A13 reading (b′) (D3 inventory row 5, repair C16; owner list 24, 2026-12-14: probe as a
# deviation; signed with C16 accepted 2026-12-14, owner list 29), Coverage: `tritonDist.a13ReadingB5` is set
# only on the repaired D3 quotation and on the reading's front-end tests, each
# `set_option … true in` one declaration or one rejection client.
B5_OPTION = "tritonDist.a13ReadingB5"
B5_EXPECTED = Counter({
    (D3_FIXED, "VeriTile.Bench.MoeAllToAllInterNode.all_to_all_v_2d_inter_node_kernel"): 1,
    (D3_MODULE, "VeriTile.Bench.MoeAllToAllInterNode.all_to_all_v_2d_inter_node_kernel"): 1,
    (R3_TESTS, "VeriTile.Tests.CheckedLaneScope.implicitCloser"): 1,
    (R3_TESTS, "VeriTile.Tests.CheckedLaneScope.d3TokenCloser"): 1,
    # 7 reverse controls (the barrier not right after the branch, after leaving an
    # enclosing `if`, a second barrier after the closer, no SIMT region before, CTA
    # work before the branch, the closer followed by a lane-source call, the closer as
    # reading 3's opening barrier, which also sets reading 3's option).
    (R3_TESTS, "guarded rejection"): 7,
})
# Every tracked file that names the option: its registration, the two Lean files that set
# it, this checker, its unit test and the D3 source check (which pins the option line).
B5_FILES = {
    "VeriTile/Dist/Frontend/TritonDist/CheckedLaneScope.lean", D3_FIXED, D3_MODULE, R3_TESTS,
    "scripts/check_implicit_region_exceptions.py",
    "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/check_sources.py",
}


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
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root).decode().split("\0")
    check_reading3(root, files)
    check_warp_strided(root, files)
    check_reading_b5(root, files)


def check_reading3(root, files):
    """A13 reading 3 Coverage: the option and the marker are named only in R3_FILES, and
    the option is set only as R3_EXPECTED lists."""
    for word, allowed in ((R3_OPTION, R3_FILES), (R3_MARKER, R3_MARKER_FILES)):
        named = {name for name in files
                 if name and (root / name).is_file() and word.encode() in (root / name).read_bytes()}
        if named != allowed:
            raise ValueError(f"{word} named outside the allowlist {sorted(named - allowed)}, "
                             f"missing {sorted(allowed - named)}")
    found = Counter()
    for name in (D3_FIXED, D3_MODULE, R3_TESTS, R3_BOTH):
        code = lean_code_mask((root / name).read_text())
        for match in re.finditer(r"\bset_option\s+" + re.escape(R3_OPTION) + r"\b", code):
            after = code[match.end():]
            decl = re.match(r"\s+true\s+in\s+(?:set_option\s+[\w.]+\s+true\s+in\s+)?def\s+([\w.]+)\b", after)
            if decl:
                key = ".".join((*_lean_namespace_at(code, match.start()), decl[1]))
            elif name == R3_TESTS and re.match(
                    r"\s+true\s+in\s+(/--.*?-/\s+)?#guard_msgs\s+in\s+example\b", after, re.S):
                key = "guarded rejection"
            else:
                line = code.count("\n", 0, match.start()) + 1
                raise ValueError(f"{name}:{line}: unexpected {R3_OPTION} setting")
            found[name, key] += 1
    if found != R3_EXPECTED:
        raise ValueError(f"unreviewed {R3_OPTION} uses {dict(found - R3_EXPECTED)}, "
                         f"missing {dict(R3_EXPECTED - found)}")
    print(f"{R3_OPTION} (A13 reading 3) is set only on the repaired D3 quotation (fixture and module) and its "
          f"{sum(R3_EXPECTED.values()) - 2} test declarations.")



def check_warp_strided(root, files):
    """Reading 4 Coverage: the option is named only in WARP_FILES and set only as WARP_EXPECTED lists."""
    option = WARP_OPTION.encode()
    named = {name for name in files if name and (root / name).is_file() and option in (root / name).read_bytes()}
    if named != WARP_FILES:
        raise ValueError(f"{WARP_OPTION} named outside the allowlist {sorted(named - WARP_FILES)}, "
                         f"missing {sorted(WARP_FILES - named)}")
    found = Counter()
    for name in sorted(n for n in named if n.endswith((".lean", ".lean.in"))):
        code = lean_code_mask((root / name).read_text())
        for match in re.finditer(r"\bset_option\s+" + re.escape(WARP_OPTION) + r"\b", code):
            after = code[match.end():]
            decl = re.match(r"\s+true\s+in\s+def\s+([\w.]+)\b", after)
            if decl and name in (D3_FIXED, D3_MODULE, WARP_TESTS):
                key = ".".join((*_lean_namespace_at(code, match.start()), decl[1]))
            elif name == WARP_TESTS and re.match(r"\s+true\s+in\s+#guard_msgs\s+in\s+example\b", after):
                key = "guarded rejection"
            else:
                line = code.count("\n", 0, match.start()) + 1
                raise ValueError(f"{name}:{line}: unexpected {WARP_OPTION} setting")
            found[name, key] += 1
    if found != WARP_EXPECTED:
        raise ValueError(f"unreviewed {WARP_OPTION} uses {dict(found - WARP_EXPECTED)}, "
                         f"missing {dict(WARP_EXPECTED - found)}")
    print(f"{WARP_OPTION} (reading 4) is set only on the repaired D3 quotation (fixture and module) and its "
          f"{sum(WARP_EXPECTED.values()) - 2} test declarations.")


def check_reading_b5(root, files):
    """A13 reading (b′) Coverage: the option is named only in B5_FILES and set only as
    B5_EXPECTED lists, each time on one declaration (other options may follow before the
    `def`) or on one rejection client."""
    option = B5_OPTION.encode()
    named = {name for name in files if name and (root / name).is_file() and option in (root / name).read_bytes()}
    if named != B5_FILES:
        raise ValueError(f"{B5_OPTION} named outside the allowlist {sorted(named - B5_FILES)}, "
                         f"missing {sorted(B5_FILES - named)}")
    found = Counter()
    for name in (D3_FIXED, D3_MODULE, R3_TESTS):
        code = lean_code_mask((root / name).read_text())
        for match in re.finditer(r"\bset_option\s+" + re.escape(B5_OPTION) + r"\b", code):
            after = code[match.end():]
            decl = re.match(r"\s+true\s+in\s+(?:set_option\s+[\w.]+\s+true\s+in\s+)*def\s+([\w.]+)\b", after)
            if decl:
                key = ".".join((*_lean_namespace_at(code, match.start()), decl[1]))
            elif name == R3_TESTS and re.match(
                    r"\s+true\s+in\s+(?:set_option\s+[\w.]+\s+true\s+in\s+)?(/--.*?-/\s+)?#guard_msgs\s+in\s+example\b",
                    after, re.S):
                key = "guarded rejection"
            else:
                line = code.count("\n", 0, match.start()) + 1
                raise ValueError(f"{name}:{line}: unexpected {B5_OPTION} setting")
            found[name, key] += 1
    if found != B5_EXPECTED:
        raise ValueError(f"unreviewed {B5_OPTION} uses {dict(found - B5_EXPECTED)}, "
                         f"missing {dict(B5_EXPECTED - found)}")
    print(f"{B5_OPTION} (A13 reading (b′)) is set only on the repaired D3 quotation (fixture and module) and its "
          f"{sum(B5_EXPECTED.values()) - 2} test declarations.")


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


# Exact comment-free, whitespace-normalized text pinned for each allowed E3/E5 segment (#1339, option B).
# Any code change to one of these four segments (other than comments and whitespace) fails the check until its pin is updated in the same PR.
PINNED_D5_RETURN_SEGMENT = (
    "theorem d5NonPersistentPublishNoRegionRoster : "
    "let publish := Bench.MoeReduceAR.nonPersistentPublish counter flag "
    "publish.regionPrograms args count initial source other w valid inputs = none := rfl"
)
PINNED_D5_PRODUCER_SEGMENT = (
    'private def counterCut : Option Body := do '
    'let b := nonPersistentPublish "counter" "barrier" '
    'let .branch _ yes [] ← b.nodes[4]? | none '
    'return { b with nodes := yes }'
)
PINNED_E5_ROOT_SEGMENT = (
    "private def root (persistent : Bool) : Body := "
    "let build := if persistent then MoE.D4.moe_gather_rs_grouped_gemm_persistent_kernel.kernel "
    "else MoE.D4.moe_gather_rs_grouped_gemm_kernel.kernel "
    'build "a" "b" "c" "scale" "gather" "expert" "rows" "counter" "ready" '
    "256 64 2 64 1 16384 256 1 256 1 (fun _ => 0)"
)
PINNED_E5_COUNTERCUT_SEGMENT = (
    "def counterCut (persistent : Bool) : Option Body := do "
    "let b := root persistent "
    "let enclosing ← if persistent then do "
    "let .loop _ _ tile ← b.nodes[1]? | none "
    "pure tile "
    "else do "
    "let .branch _ tile [] ← b.nodes[3]? | none "
    "pure tile "
    "let .branch _ yes [] ← enclosing[if persistent then 4 else 5]? | none "
    "return {b with nodes := yes}"
)


def _normalize_ws(text):
    return " ".join(text.split())


def _col0_segments(masked_code, comment_free_code):
    """Split Lean code at every line starting in column 0 (`^\\S`) in `masked_code`
    (comments and string literals blanked while preserving exact byte offsets).
    Returns `(header_line, masked_segment, comment_free_segment)` triples covering
    every byte of the file."""
    if len(masked_code) != len(comment_free_code):
        raise ValueError("masked_code and comment_free_code length mismatch")
    starts = [m.start() for m in re.finditer(r"^\S", masked_code, re.M)]
    segments = []
    if starts and starts[0] > 0:
        segments.append(("", masked_code[:starts[0]], comment_free_code[:starts[0]]))
    elif not starts and masked_code.strip():
        segments.append(("", masked_code, comment_free_code))
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(masked_code)
        mseg = masked_code[start:end]
        cseg = comment_free_code[start:end]
        header = mseg.splitlines()[0] if mseg else ""
        segments.append((header, mseg, cseg))
    return segments


def _check_single_allowed_segment(
    masked_code,
    comment_free_code,
    token_pat,
    pinned_segment,
    error_prefix,
    *,
    skip_pinned=None,
):
    """Require every match of `token_pat` in `masked_code` to fall inside one
    column-0 segment whose comment-free, whitespace-normalized text matches
    `pinned_segment` exactly (excluding any segment matching `skip_pinned`)."""
    expected = _normalize_ws(pinned_segment)
    skip_norm = _normalize_ws(skip_pinned) if skip_pinned is not None else None
    matches = []
    for header, mseg, cseg in _col0_segments(masked_code, comment_free_code):
        if skip_norm is not None and _normalize_ws(cseg) == skip_norm:
            continue
        if token_pat.search(mseg):
            matches.append((header, cseg))
    headers = [h for h, _ in matches]
    if len(matches) != 1:
        raise ValueError(f"{error_prefix}, found in {headers}")
    header, cseg = matches[0]
    if _normalize_ws(cseg) != expected:
        raise ValueError(
            f"{error_prefix}: pinned segment text mismatch (header {header!r}); "
            f"update the pin in scripts/check_implicit_region_exceptions.py in the same PR"
        )


def check_d5_nonpersistent_countercut_only(root, files):
    """Verify D5 `MoeReduceAR.nonPersistentPublish` (E3, #1273) is used only via `Producer.counterCut` and `MoeReturn`'s `regionPrograms = none` theorem."""
    seeing, codes = _seeing_module(root, files, AR_MODULE)
    # Remaining textual gap: `AR_PUBLISH` (`bench/dist/moe/moe_reduce_ar/Kernels.lean`)
    # is allowed whole, so an alias or re-export defined inside `Kernels.lean` itself
    # is not caught by this check. Inside `MoeReturn.lean` and `Producer.lean`, this
    # check splits at every column-0 line of the comment/string-masked file and pins
    # the exact comment-free, whitespace-normalized text of the single allowed segment
    # (`PINNED_D5_RETURN_SEGMENT` and `PINNED_D5_PRODUCER_SEGMENT`); any code change (other than comments and
    # whitespace) to an allowed segment fails until its pin is updated in the same PR (#1339).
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
    moe_return_comment_free = lean_code_mask((root / MOE_RETURN).read_text(), strings=False)
    _check_single_allowed_segment(
        codes[MOE_RETURN],
        moe_return_comment_free,
        d5_return_pat,
        PINNED_D5_RETURN_SEGMENT,
        f"{MOE_RETURN}: MoeReduceAR.{AR_NONPERSISTENT} must appear only in "
        f"`theorem d5NonPersistentPublishNoRegionRoster`",
    )
    if AR_PRODUCER in codes:
        ar_producer_comment_free = lean_code_mask((root / AR_PRODUCER).read_text(), strings=False)
        _check_single_allowed_segment(
            codes[AR_PRODUCER],
            ar_producer_comment_free,
            re.compile(r"\b" + AR_NONPERSISTENT + r"\b"),
            PINNED_D5_PRODUCER_SEGMENT,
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
    # Inside `Producer.lean`, splits at every column-0 line and pins the exact comment-free,
    # whitespace-normalized text of `private def root` (`PINNED_E5_ROOT_SEGMENT`) and
    # `def counterCut` (`PINNED_E5_COUNTERCUT_SEGMENT`) (#1339).
    other_users = []
    for name in files:
        if name in E5_ALLOWED:
            continue
        code = lean_code_mask((root / name).read_text())
        if re.search(r"\b" + E5_KERNEL + r"\b", code):
            other_users.append(name)
    if other_users:
        raise ValueError(f"{E5_KERNEL} (A14 exception E5) is counterCut-only; referenced in {sorted(other_users)}")
    producer_raw = (root / PRODUCER).read_text()
    producer_code = lean_code_mask(producer_raw)
    producer_comment_free = lean_code_mask(producer_raw, strings=False)
    _check_single_allowed_segment(
        producer_code,
        producer_comment_free,
        re.compile(r"\b" + E5_KERNEL + r"\b"),
        PINNED_E5_ROOT_SEGMENT,
        f"{PRODUCER}: {E5_KERNEL} must appear only in `private def root`",
    )
    _check_single_allowed_segment(
        producer_code,
        producer_comment_free,
        re.compile(r"\broot\b"),
        PINNED_E5_COUNTERCUT_SEGMENT,
        f"{PRODUCER}: `root` must be referenced only by `counterCut`",
        skip_pinned=PINNED_E5_ROOT_SEGMENT,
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
