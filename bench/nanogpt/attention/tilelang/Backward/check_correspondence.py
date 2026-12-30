#!/usr/bin/env python3
"""Source AST correspondence, typed round trip, compiler-pinning, and bound/expanded-structure
check for TileLang causal multi-head attention backward
(`bench/nanogpt/attention/tilelang/Backward`, #209, pinned upstream
`examples/flash_attention/example_mha_bwd_bhsd.py`, census roots 2, 3, and 4).

Note on TIR correspondence: no exported TVM TIR fixture exists for roots 2, 3, or 4
(`scripts/tilelang/fixtures/` holds only `sequential_gemm.json` for root 8), and
`tvm`/`tilelang` are not installed on this CPU host; accordingly,
`scripts/tilelang/tir_correspondence.py` is not run here. Instead:
- Default / `--self-test` (pure Python, Class A gate):
  1. Verifies the exact Git blob SHA-1 (`34e8fefc51bbcf64dc05d9d6e47f6e3ee3381102`)
     and byte equality of local `example_mha_bwd_bhsd.py` and its
     `example_mha_bwd_bhsd.py.attribution` sidecar against
     `scripts/fixtures/tilelang_roots/example_mha_bwd_bhsd.py.txt` (and
     `.attribution`).
  2. Parses the three local backward `@tilelang.jit` functions
     (`flashattn_bwd_preprocess`, `flashattn_bwd_postprocess`, `flashattn_bwd`)
     together with their referenced layout helper (`make_dq_layout`).
  3. Extracts the three `tilelang { ... }` quotations from `Kernels.lean`,
     reconstructs Python via `scripts.transcribe_tilelang_roots.as_python`, and
     asserts exact CPython `ast.dump` equality against `example_mha_bwd_bhsd.py`.
  4. In `--self-test`, applies 11 targeted source mutations across all three
     kernels (strict causal `<` vs `<=`, dropping `transpose_A=True`, dropping
     `transpose_B=True`, corrupting `1.44269504`, dropping `- delta[j]`,
     dropping `* sm_scale`, corrupting `T.atomic_add`, corrupting `reduce_sum`
     dim `1` -> `0`, changing `blk = 32` -> `64`, corrupting postprocess
     `dQ_out` destination, flipping `TL_ENABLE_FAST_MATH`) plus local `.py`
     blob drift and `.attribution` drift mutations and verifies every mutation
     fails.
  5. Audits `Correspondence.lean` for the machine-checked AST-to-contract
     compilers, semantic equivalence theorems, end-to-end AST-sourced
     correctness theorems, two-sided mutation theorems, and zero trust escapes.
- `--typed` (Lean reader, Class B gate, after `lake build NanoGPTCausalForward`):
  Runs `lake env lean --run` over a temporary driver importing
  `bench.nanogpt.attention.tilelang.Backward.Kernels`,
  `bench.nanogpt.attention.tilelang.Backward.Correspondence`, and
  `VeriTile.TileLang.DSL.Macro`:
  1. Reconstructs Python directly from the three elaborated Lean `Program`
     values (including `make_dq_layout`) and asserts exact CPython `ast.dump`
     equality against the pinned fixture.
  2. Checks `accepted = true`, `fastMath = some true`, and all A3.6
     `Program.tileOps` contracts, `erasable` flags, and key GEMM/reduction
     operands across preprocess (5 ops), postprocess (2 ops), and main
     backward (24 ops).
  3. Checks `Program.bind` + `Program.expand` on the concrete sample geometries
     (`prep`, `post`, and `bwd` causal vs non-causal), verifying `signature`,
     `allocations`, static `if is_causal:` elimination, and bound `loop_st`.
  4. Evaluates `compileFlashAttnBwdPrep`, `compileFlashAttnBwdPost`, and
     `compileFlashAttnBwd` directly on the elaborated `Program`s (`.ok`) and
     on all 8 mutated ASTs from `Correspondence.lean` (`.error`).
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import transcribe_tilelang_roots as quotes

PY_SOURCE = HERE / "example_mha_bwd_bhsd.py"
PY_ATTRIBUTION = HERE / "example_mha_bwd_bhsd.py.attribution"
PINNED_FIXTURE = ROOT / "scripts/fixtures/tilelang_roots/example_mha_bwd_bhsd.py.txt"
PINNED_ATTRIBUTION = ROOT / "scripts/fixtures/tilelang_roots/example_mha_bwd_bhsd.py.txt.attribution"
EXPECTED_PIN = "tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc"
EXPECTED_BLOB_SHA1 = "34e8fefc51bbcf64dc05d9d6e47f6e3ee3381102"
KERNELS_LEAN = HERE / "Kernels.lean"
CORRESPONDENCE_LEAN = HERE / "Correspondence.lean"

KERNEL_MAPPING = [
    ("flashattnBwdPreprocessProgram", "flashattn_bwd_preprocess", False),
    ("flashattnBwdPostprocessProgram", "flashattn_bwd_postprocess", True),
    ("flashattnBwdProgram", "flashattn_bwd", True),
]


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def check_blob_pin(
    py_bytes: bytes | None = None,
    attr_bytes: bytes | None = None,
) -> str:
    raw = PY_SOURCE.read_bytes() if py_bytes is None else py_bytes
    digest = git_blob_sha(raw)
    if digest != EXPECTED_BLOB_SHA1:
        raise ValueError(
            f"{PY_SOURCE.name}: expected Git blob {EXPECTED_BLOB_SHA1}, got {digest}"
        )
    fixture_bytes = PINNED_FIXTURE.read_bytes()
    fixture_digest = git_blob_sha(fixture_bytes)
    if fixture_digest != EXPECTED_BLOB_SHA1:
        raise ValueError(
            f"{PINNED_FIXTURE.name}: expected Git blob {EXPECTED_BLOB_SHA1}, got {fixture_digest}"
        )
    if raw != fixture_bytes:
        raise ValueError(
            f"{PY_SOURCE.name} differs from scripts/fixtures/tilelang_roots/{PINNED_FIXTURE.name}"
        )
    if attr_bytes is None:
        if not PY_ATTRIBUTION.is_file():
            raise ValueError(f"missing attribution sidecar {PY_ATTRIBUTION.name}")
        attr_raw = PY_ATTRIBUTION.read_bytes()
    else:
        attr_raw = attr_bytes
    if attr_raw != PINNED_ATTRIBUTION.read_bytes():
        raise ValueError(
            f"{PY_ATTRIBUTION.name} differs from scripts/fixtures/tilelang_roots/{PINNED_ATTRIBUTION.name}"
        )
    lines = attr_raw.decode("utf-8").splitlines()
    if (
        len(lines) < 3
        or EXPECTED_PIN not in lines[0]
        or "examples/flash_attention/example_mha_bwd_bhsd.py:1-390" not in lines[0]
        or lines[1].strip() != "# Licence: MIT"
        or lines[2].strip() != "# Changes: unmodified copy"
    ):
        raise ValueError(f"malformed attribution sidecar {PY_ATTRIBUTION.name}: {lines!r}")
    return digest


def _extract_pinned_backward_modules(py_text: str) -> dict[str, ast.Module]:
    tree = ast.parse(py_text, filename="example_mha_bwd_bhsd.py")
    funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    if "make_dq_layout" not in funcs:
        raise ValueError("pinned fixture missing helper function 'make_dq_layout'")
    helper_node = funcs["make_dq_layout"]

    modules: dict[str, ast.Module] = {}
    for lean_name, py_name, needs_helper in KERNEL_MAPPING:
        if py_name not in funcs:
            raise ValueError(f"pinned fixture missing function {py_name!r}")
        fn = funcs[py_name]
        jit_decs = [
            d
            for d in fn.decorator_list
            if ast.unparse(d.func if isinstance(d, ast.Call) else d) == "tilelang.jit"
        ]
        if not jit_decs:
            raise ValueError(f"pinned function {py_name!r} missing @tilelang.jit decorator")
        fn_copy = ast.copy_location(
            ast.FunctionDef(
                name=fn.name,
                args=fn.args,
                body=fn.body,
                decorator_list=jit_decs,
                returns=fn.returns,
                type_comment=fn.type_comment,
                type_params=getattr(fn, "type_params", []),
            ),
            fn,
        )
        body = [helper_node, fn_copy] if needs_helper else [fn_copy]
        modules[lean_name] = ast.Module(body=body, type_ignores=[])
    return modules


def _extract_lean_quotations(lean_text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    pattern = re.compile(
        r"\bdef\s+(\w+)\s*:\s*Program\s*:=\s*(tilelang \{.*?^\})",
        re.MULTILINE | re.DOTALL,
    )
    for match in pattern.finditer(lean_text):
        found[match.group(1)] = match.group(2)
    return found


def _dump_module(source: str, label: str, expected_len: int) -> str:
    mod = ast.parse(source, filename=label)
    if len(mod.body) != expected_len or not all(isinstance(s, ast.FunctionDef) for s in mod.body):
        raise ValueError(
            f"{label}: expected {expected_len} FunctionDef statements, got "
            f"{[type(s).__name__ for s in mod.body]}"
        )
    return ast.dump(mod, include_attributes=False)


def check_source(
    py_text: str | None = None,
    lean_text: str | None = None,
    *,
    verify_blob: bool = True,
) -> None:
    if py_text is None:
        if verify_blob:
            check_blob_pin()
        py_text = PY_SOURCE.read_text(encoding="utf-8")
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8") if lean_text is None else lean_text

    pinned_mods = _extract_pinned_backward_modules(py_text)
    lean_quotes = _extract_lean_quotations(lean_text)
    expected_names = sorted(lean_name for lean_name, _, _ in KERNEL_MAPPING)
    if sorted(lean_quotes) != expected_names:
        raise ValueError(
            f"Kernels.lean quotations {sorted(lean_quotes)} differ from {expected_names}"
        )

    for lean_name, py_name, needs_helper in KERNEL_MAPPING:
        expected_mod = pinned_mods[lean_name]
        expected_dump = ast.dump(expected_mod, include_attributes=False)
        reconstructed = quotes.as_python(lean_quotes[lean_name])
        actual_dump = _dump_module(
            reconstructed,
            f"Kernels.lean::{lean_name}",
            expected_len=2 if needs_helper else 1,
        )
        if actual_dump != expected_dump:
            diff = "\n".join(
                difflib.unified_diff(
                    ast.unparse(expected_mod).splitlines(),
                    reconstructed.splitlines(),
                    fromfile=f"example_mha_bwd_bhsd.py::{py_name}",
                    tofile=f"Kernels.lean::{lean_name}",
                    lineterm="",
                )
            )
            raise ValueError(f"AST mismatch for {py_name} vs {lean_name}:\n{diff}")


def audit_correspondence_lean() -> None:
    text = CORRESPONDENCE_LEAN.read_text(encoding="utf-8")
    required_symbols = [
        "def compileFlashAttnBwdPrep",
        "def compileFlashAttnBwdPost",
        "def compileFlashAttnBwd",
        "theorem compileFlashAttnBwdPrep_ok",
        "theorem compileFlashAttnBwdPost_ok",
        "theorem compileFlashAttnBwd_ok",
        "theorem execCompiledPrepGrid_eq_runPrepGrid",
        "theorem execCompiledPostGrid_eq_runPostGrid",
        "theorem execCompiledBwd_eq_runBwdCTA",
        "theorem execCompiledBwdGrid_eq_runBwdGrid",
        "theorem execCompiledPipeline_eq_runBwdPipeline",
        "theorem compiled_causal_backward_correct",
        "theorem compiled_pipeline_causal_backward_correct",
        "theorem mutBwdStrictCausal_rejected",
        "theorem mutBwdDropTransA_rejected",
        "theorem mutBwdDropDelta_rejected",
        "theorem mutBwdDropSmScale_rejected",
        "theorem mutBwdDropAtomicAdd_rejected",
        "theorem mutBwdDropCausalMask_rejected",
        "theorem mutPrepWrongReduceAxis_rejected",
        "theorem mutPostWrongDst_rejected",
        "theorem mutContractNoCausal_ne_compiled",
        "theorem mutContractDropDelta_ne_compiled",
        "theorem mutContractNoCausal_semantically_disagrees",
    ]
    missing = [sym for sym in required_symbols if sym not in text]
    if missing:
        raise ValueError(f"Correspondence.lean missing required symbols: {missing}")

    forbidden = [
        (r"\bsorry\b", "sorry"),
        (r"\badmit\b", "admit"),
        (r"\baxiom\b", "axiom"),
        (r"\bnative_decide\b", "native_decide"),
    ]
    # Strip `-- ...` line comments and `/- ... -/` block comments for hygiene checks.
    stripped = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    for pat, label in forbidden:
        if re.search(pat, stripped):
            raise ValueError(f"Correspondence.lean contains forbidden token: {label}")


def run_self_test() -> None:
    check_blob_pin()
    py_text = PY_SOURCE.read_text(encoding="utf-8")
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8")
    check_source(py_text, lean_text, verify_blob=False)
    audit_correspondence_lean()

    mutations = [
        (
            "strict causal inequality by * block_M + i < k * block_N + j (drops diagonal)",
            "by * block_M + i <= k * block_N + j",
            "by * block_M + i < k * block_N + j",
        ),
        (
            "drop transpose_A=True on dsT_shared^T @ K_shared dQ gemm",
            "T.gemm(dsT_shared, K_shared, dq, transpose_A=True)",
            "T.gemm(dsT_shared, K_shared, dq, transpose_A=False)",
        ),
        (
            "drop transpose_B=True on K_shared @ q^T gemm",
            "T.gemm(K_shared, q, qkT, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)",
            "T.gemm(K_shared, q, qkT, transpose_B=False, policy=T.GemmWarpPolicy.FullRow)",
        ),
        (
            "corrupt log2(e) constant 1.44269504 in flashattn_bwd",
            "sm_scale = (1.0 / dim) ** 0.5\n    scale = (1.0 / dim) ** 0.5 * 1.44269504",
            "sm_scale = (1.0 / dim) ** 0.5\n    scale = (1.0 / dim) ** 0.5 * 1.0",
        ),
        (
            "drop - delta[j] in dS formula",
            "dsT_cast[i, j] = qkT[i, j] * (dsT[i, j] - delta[j]) * sm_scale",
            "dsT_cast[i, j] = qkT[i, j] * dsT[i, j] * sm_scale",
        ),
        (
            "drop * sm_scale in dS formula",
            "dsT_cast[i, j] = qkT[i, j] * (dsT[i, j] - delta[j]) * sm_scale",
            "dsT_cast[i, j] = qkT[i, j] * (dsT[i, j] - delta[j])",
        ),
        (
            "corrupt T.atomic_add target in flashattn_bwd",
            "T.atomic_add(dQ[bz, bx, k * block_N + i, j], dq[i, j])",
            "T.atomic_add(dK[bz, bx, k * block_N + i, j], dq[i, j])",
        ),
        (
            "corrupt T.reduce_sum axis from 1 to 0 in flashattn_bwd_preprocess",
            "T.reduce_sum(acc, delta, 1)",
            "T.reduce_sum(acc, delta, 0)",
        ),
        (
            "corrupt blk = 32 to blk = 64 in flashattn_bwd_preprocess",
            "    blk = 32\n",
            "    blk = 64\n",
        ),
        (
            "corrupt dQ_out destination in flashattn_bwd_postprocess",
            "dQ_out[bz, by, bx * blk : (bx + 1) * blk, :]",
            "dQ[bz, by, bx * blk : (bx + 1) * blk, :]",
        ),
        (
            "flip TL_ENABLE_FAST_MATH flag on flashattn_bwd",
            "@tilelang.jit(\n    pass_configs={\n        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,\n    }\n)",
            "@tilelang.jit(\n    pass_configs={\n        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,\n    }\n)",
        ),
    ]
    for label, old, new in mutations:
        if old not in py_text:
            raise AssertionError(f"self-test pattern missing for {label!r}: {old!r}")
        mutated = py_text.replace(old, new, 1)
        try:
            check_source(mutated, lean_text, verify_blob=False)
        except ValueError:
            continue
        raise AssertionError(f"negative control accepted by check_source: {label}")

    try:
        check_blob_pin(PY_SOURCE.read_bytes() + b"# drift\n")
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: Git blob drift in example_mha_bwd_bhsd.py")

    try:
        check_blob_pin(attr_bytes=PY_ATTRIBUTION.read_bytes() + b"# drift\n")
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: drift in example_mha_bwd_bhsd.py.attribution")


TYPED_DRIVER = r"""
import bench.nanogpt.attention.tilelang.Backward.Kernels
import bench.nanogpt.attention.tilelang.Backward.Correspondence
import VeriTile.TileLang.DSL.Macro
import Lean.Data.Json

open Lean VeriTile.TileLang
open VeriTile.Bench.NanoGPT.Attention.TileLang.Backward

deriving instance ToJson for Binary
deriving instance ToJson for Value, Argument, Index
deriving instance ToJson for Place, Parameter, Statement
deriving instance ToJson for Procedure
deriving instance ToJson for Definition
deriving instance ToJson for DType, Dim
deriving instance ToJson for TensorSig, Signature
deriving instance ToJson for TileOpCall

private def comma (xs : List String) := String.intercalate ", " xs
private def quoted (s : String) := (Lean.Json.str s).compress
private def pyBool (b : Bool) := if b then "True" else "False"
private def tuple (xs : List String) :=
  "(" ++ comma xs ++ (if xs.length == 1 then "," else "") ++ ")"

private def binary : Binary → String
  | .pow => "**" | .mul => "*" | .div => "/" | .floorDiv => "//" | .mod => "%"
  | .add => "+" | .sub => "-" | .xor => "^" | .lt => "<" | .gt => ">"
  | .le => "<=" | .ge => ">=" | .eq => "==" | .ne => "!=" | .and => "and" | .or => "or"

mutual
private partial def renderVal : Value → String
  | .ident n => n.toString
  | .integer n => toString n
  | .decimal s => s
  | .string s => quoted s
  | .boolean b => pyBool b
  | .tuple xs => tuple (xs.map renderVal)
  | .list xs => "[" ++ comma (xs.map renderVal) ++ "]"
  | .index n xs => n.toString ++ "[" ++ comma (xs.map renderCoord) ++ "]"
  | .neg x => "(-" ++ renderVal x ++ ")"
  | .not x => "(not " ++ renderVal x ++ ")"
  | .binary op x y => "(" ++ renderVal x ++ " " ++ binary op ++ " " ++ renderVal y ++ ")"
  | .conditional y c n => "(" ++ renderVal y ++ " if " ++ renderVal c ++ " else " ++ renderVal n ++ ")"
  | .call n args => n.toString ++ "(" ++ comma (args.map renderArg) ++ ")"
  | .layout s ns m => "T.Layout(" ++ renderVal s ++ ", lambda " ++ comma (ns.map toString) ++ ": " ++ renderVal m ++ ")"
  | .layoutMap n l => "{" ++ n.toString ++ ": " ++ renderVal l ++ "}"
private partial def renderArg : Argument → String
  | .pos v => renderVal v
  | .keyword n v => n.toString ++ "=" ++ renderVal v
private partial def renderCoord : Index → String
  | .atIndex v => renderVal v
  | .slice lo hi => (lo.map renderVal).getD "" ++ ":" ++ (hi.map renderVal).getD ""
end

private def renderPlace : Place → String
  | .variable n => n.toString
  | .index n xs => n.toString ++ "[" ++ comma (xs.map renderCoord) ++ "]"
  | .unpack ns => comma (ns.map toString)

private def renderTensor (n : Lean.Name) (s d : Value) :=
  n.toString ++ ": T.Tensor(" ++ renderVal s ++ ", " ++ renderVal d ++ ")"

private def renderParam : Parameter → String
  | .required n => n.toString
  | .optional n v => n.toString ++ "=" ++ renderVal v
  | .tensor n s d => renderTensor n s d
  | .scalar n d => n.toString ++ ": " ++ renderVal d

private def indent (s : String) :=
  String.intercalate "\n" ((s.splitOn "\n").map ("    " ++ ·))

private def block (header : String) (body : List String) :=
  header ++ ":\n" ++ indent (String.intercalate "\n" body)

private partial def renderStmt : Statement → String
  | .assign p v => renderPlace p ++ " = " ++ renderVal v
  | .annotate n s d => renderTensor n s d
  | .update p op v => renderPlace p ++ " " ++ binary op ++ "= " ++ renderVal v
  | .invoke n args => n.toString ++ "(" ++ comma (args.map renderArg) ++ ")"
  | .ret v => "return " ++ renderVal v
  | .branch c y n => block ("if " ++ renderVal c) (y.map renderStmt) ++
      (if n.isEmpty then "" else "\n" ++ block "else" (n.map renderStmt))
  | .loop ns it args body => block ("for " ++ comma (ns.map toString) ++ " in " ++
      it.toString ++ "(" ++ comma (args.map renderArg) ++ ")") (body.map renderStmt)
  | .kernel args ns body => block ("with T.Kernel(" ++ comma (args.map renderArg) ++ ") as " ++
      (if ns.length == 1 then comma (ns.map toString) else tuple (ns.map toString))) (body.map renderStmt)
  | .role v body => block ("with T.ws(" ++ renderVal v ++ ")") (body.map renderStmt)
  | .assertStatic c msg => "assert " ++ renderVal c ++ (msg.map (fun s => ", " ++ quoted s)).getD ""
  | .whileLoop c body => block ("while " ++ renderVal c) (body.map renderStmt)
  | .breakLoop => "break"
  | .continueLoop => "continue"

private def renderProc (p : Procedure) (afterBody : List String := []) :=
  block ("def " ++ p.name.toString ++ "(" ++ comma (p.params.map renderParam) ++ ")")
    (p.body.map renderStmt ++ afterBody)

private def renderHelper (h : LayoutHelper) :=
  block ("def " ++ h.name.toString ++ "(" ++ h.param.toString ++ ")")
    ["return " ++ renderVal (.layout h.shape h.coordinates h.mapping)]

private def renderJitOption : JitOption → String
  | .outputs ns => "out_idx=[" ++ comma (ns.map toString) ++ "]"
  | .flag k b =>
    let key := match k with
      | .literal s => quoted s
      | .symbol n => n.toString
    "pass_configs={" ++ key ++ ": " ++ pyBool b ++ "}"

private def renderProgram (p : Program) : String := Id.run do
  let dec := match p.jit with
    | none => ""
    | some [] => "@tilelang.jit\n"
    | some opts => "@tilelang.jit(" ++ comma (opts.map renderJitOption) ++ ")\n"
  let body := match p.definition with
    | .direct f => renderProc f
    | .factory f macros prim ret =>
      renderProc f (macros.map (fun m => "@T.macro\n" ++ renderProc m) ++
        ["@T.prim_func\n" ++ renderProc prim, "return " ++ ret.toString])
  return String.intercalate "\n" (p.layouts.map renderHelper ++ [dec ++ body])

private def allocKind : AllocForm → String
  | .shared .. => "shared"
  | .fragment .. => "fragment"
  | .local .. => "local"
  | .var .. => "var"
  | .barrier .. => "barrier"
  | .reducer .. => "reducer"

private def inspectProgram (name : String) (p : Program) : IO Json := do
  let ops ← match p.tileOps with
    | .ok os => pure os
    | .error msg => throw (IO.userError s!"{name}: tileOps failed: {msg}")
  return Json.mkObj [
    ("name", toJson name),
    ("rendered", toJson (renderProgram p)),
    ("accepted", toJson p.accepted),
    ("fastMath", toJson p.fastMath),
    ("tileOps", toJson ops),
    ("tileOpPairs", toJson (ops.map fun c => (c.contract.toString, c.erasable)))
  ]

private def inspectBound (label : String) (epRes : Except String Program) : IO Json := do
  match epRes with
  | .error msg => throw (IO.userError s!"{label}: bind/expand failed: {msg}")
  | .ok ep =>
    match ep.signature, ep.allocations, ep.tileOps with
    | .ok sig, .ok allocs, .ok ops =>
      return Json.mkObj [
        ("label", toJson label),
        ("accepted", toJson ep.accepted),
        ("fastMath", toJson ep.fastMath),
        ("signature", toJson sig),
        ("allocations", toJson (allocs.map fun a => (a.name.toString, allocKind a.form))),
        ("tileOps", toJson (ops.map fun c => (c.contract.toString, c.erasable))),
        ("renderedExpanded", toJson (renderProgram ep))
      ]
    | .error msg, _, _ => throw (IO.userError s!"{label}: signature failed: {msg}")
    | _, .error msg, _ => throw (IO.userError s!"{label}: allocations failed: {msg}")
    | _, _, .error msg => throw (IO.userError s!"{label}: tileOps failed: {msg}")

def main : IO Unit := do
  let pPrep ← inspectProgram "flashattnBwdPreprocessProgram" flashattnBwdPreprocessProgram
  let pPost ← inspectProgram "flashattnBwdPostprocessProgram" flashattnBwdPostprocessProgram
  let pBwd  ← inspectProgram "flashattnBwdProgram" flashattnBwdProgram

  let bPrep ← inspectBound "prep" flashattnBwdPrepBoundSample
  let bPost ← inspectBound "post" flashattnBwdPostBoundSample
  let eCausal ← inspectBound "bwd_causal" (flashattnBwdExpandedSample true)
  let eNonCausal ← inspectBound "bwd_noncausal" (flashattnBwdExpandedSample false)

  let compileResults := Json.mkObj [
    ("prepOk", toJson (compileFlashAttnBwdPrep flashattnBwdPreprocessProgram).isOk),
    ("postOk", toJson (compileFlashAttnBwdPost flashattnBwdPostprocessProgram).isOk),
    ("bwdOk",  toJson (compileFlashAttnBwd flashattnBwdProgram).isOk),
    ("mutStrictCausalOk", toJson (compileFlashAttnBwd mutBwdStrictCausal).isOk),
    ("mutDropTransAOk",   toJson (compileFlashAttnBwd mutBwdDropTransA).isOk),
    ("mutDropDeltaOk",    toJson (compileFlashAttnBwd mutBwdDropDelta).isOk),
    ("mutDropSmScaleOk",  toJson (compileFlashAttnBwd mutBwdDropSmScale).isOk),
    ("mutDropAtomicOk",   toJson (compileFlashAttnBwd mutBwdDropAtomicAdd).isOk),
    ("mutDropMaskOk",     toJson (compileFlashAttnBwd mutBwdDropCausalMask).isOk),
    ("mutPrepAxisOk",     toJson (compileFlashAttnBwdPrep mutPrepWrongReduceAxis).isOk),
    ("mutPostDstOk",      toJson (compileFlashAttnBwdPost mutPostWrongDst).isOk)
  ]

  let payload := Json.mkObj [
    ("programs", Json.arr #[pPrep, pPost, pBwd]),
    ("bound", Json.arr #[bPrep, bPost, eCausal, eNonCausal]),
    ("compiler", compileResults)
  ]
  IO.println payload.compress
"""

EXPECTED_PREP_TILE_OPS = [
    ["T.clear", False],
    ["T.copy", False],
    ["T.copy", False],
    ["T.reduce_sum", False],
    ["T.copy", False],
]

EXPECTED_POST_TILE_OPS = [
    ["T.annotate_layout", True],
    ["T.copy", False],
]

EXPECTED_BWD_TILE_OPS = [
    ["T.annotate_layout", True],
    ["T.copy", False],
    ["T.copy", False],
    ["T.clear", False],
    ["T.clear", False],
    ["T.copy", False],
    ["T.clear", False],
    ["T.gemm", False],
    ["T.copy", False],
    ["T.copy", False],
    ["T.clear", False],
    ["T.gemm", False],
    ["T.copy", False],
    ["T.gemm", False],
    ["T.copy", False],
    ["T.gemm", False],
    ["T.copy", False],
    ["T.clear", False],
    ["T.gemm", False],
    ["T.atomic_add", False],
    ["T.copy", False],
    ["T.copy", False],
    ["T.copy", False],
    ["T.copy", False],
]

EXPECTED_PREP_ALLOCATIONS = [
    ["o", "fragment"],
    ["do", "fragment"],
    ["acc", "fragment"],
    ["delta", "fragment"],
]

EXPECTED_BWD_ALLOCATIONS = [
    ["K_shared", "shared"],
    ["dsT_shared", "shared"],
    ["q", "shared"],
    ["V_shared", "shared"],
    ["qkT", "fragment"],
    ["dsT", "fragment"],
    ["qkT_cast", "fragment"],
    ["dsT_cast", "fragment"],
    ["lse_shared", "shared"],
    ["delta", "shared"],
    ["do", "shared"],
    ["dv", "fragment"],
    ["dk", "fragment"],
    ["dq", "fragment"],
    ["dv_shared", "shared"],
    ["dk_shared", "shared"],
]


def _extract_buffers(sig: dict) -> dict[str, list]:
    return {
        t["name"]: [t["dtype"], [d["static"]["n"] for d in t["shape"]]]
        for t in sig["params"] + sig["created"]
    }


def _check_expanded_bwd(entry: dict, *, is_causal: bool) -> dict:
    if entry["accepted"] is not True:
        raise ValueError(f"{entry['label']}: expanded program is not accepted")
    if entry["fastMath"] is not True:
        raise ValueError(f"{entry['label']}: fastMath expected True, got {entry['fastMath']!r}")
    rendered = entry["renderedExpanded"]
    expanded_tree = ast.parse(rendered)
    # Static `if is_causal:` statement must be eliminated by Program.expand (0 ast.If nodes).
    if_stmts = [n for n in ast.walk(expanded_tree) if isinstance(n, ast.If)]
    if if_stmts:
        raise ValueError(
            f"{entry['label']}: expected 0 `if` statements after Program.expand, found {len(if_stmts)}"
        )
    # `loop_st = T.floordiv(by * block_M, block_N) if is_causal else 0` must bind `is_causal`.
    if_exps = [n for n in ast.walk(expanded_tree) if isinstance(n, ast.IfExp)]
    if len(if_exps) != 1 or not (
        isinstance(if_exps[0].test, ast.Constant)
        and if_exps[0].test.value is bool(is_causal)
    ):
        raise ValueError(
            f"{entry['label']}: expected bound loop_st ternary for is_causal={is_causal!r}"
        )
    has_causal_mask = "T.if_then_else" in rendered
    if has_causal_mask != is_causal:
        raise ValueError(
            f"{entry['label']}: expected has_causal_mask={is_causal}, got {has_causal_mask}"
        )
    return {
        "buffers": _extract_buffers(entry["signature"]),
        "allocations": entry["allocations"],
        "tileOps": entry["tileOps"],
        "hasCausalMask": has_causal_mask,
    }


def check_typed() -> dict:
    check_blob_pin()
    pinned_mods = _extract_pinned_backward_modules(PY_SOURCE.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckAttentionBwdTyped.lean"
        driver.write_text(TYPED_DRIVER, encoding="utf-8")
        proc = subprocess.run(
            ["lake", "env", "lean", "--run", str(driver)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Lean typed-round-trip driver failed (exit {proc.returncode}):\n"
                f"{proc.stdout}{proc.stderr}"
            )
    data = json.loads(proc.stdout)

    # 1. Verify typed round-trip AST equality, accepted, fastMath, and tileOps for all 3 kernels.
    progs_by_name = {p["name"]: p for p in data["programs"]}
    expected_ops_by_name = {
        "flashattnBwdPreprocessProgram": EXPECTED_PREP_TILE_OPS,
        "flashattnBwdPostprocessProgram": EXPECTED_POST_TILE_OPS,
        "flashattnBwdProgram": EXPECTED_BWD_TILE_OPS,
    }
    for lean_name, py_name, needs_helper in KERNEL_MAPPING:
        p = progs_by_name[lean_name]
        if p["accepted"] is not True:
            raise ValueError(f"{lean_name}.accepted is not true")
        if p["fastMath"] is not True:
            raise ValueError(f"{lean_name}.fastMath expected True, got {p['fastMath']!r}")
        expected_dump = ast.dump(pinned_mods[lean_name], include_attributes=False)
        rendered_dump = _dump_module(
            p["rendered"],
            f"typed::{lean_name}",
            expected_len=2 if needs_helper else 1,
        )
        if rendered_dump != expected_dump:
            raise ValueError(
                f"typed round-trip AST mismatch for {lean_name} vs example_mha_bwd_bhsd.py::{py_name}"
            )
        actual_ops = [[contract, bool(erasable)] for contract, erasable in p["tileOpPairs"]]
        if actual_ops != expected_ops_by_name[lean_name]:
            raise ValueError(
                f"{lean_name} tileOps mismatch:\nactual:   {actual_ops}\n"
                f"expected: {expected_ops_by_name[lean_name]}"
            )

    # 2. Verify key operands on all 5 T.gemm calls in flashattn_bwd and T.reduce_sum in preprocess.
    prep_ops = progs_by_name["flashattnBwdPreprocessProgram"]["tileOps"]
    bwd_ops = progs_by_name["flashattnBwdProgram"]["tileOps"]
    prep_rsum = dict(prep_ops[3]["operands"])
    if prep_rsum.get("dim") != {"integer": {"n": 1}}:
        raise ValueError(f"unexpected preprocess reduce_sum operands: {prep_rsum!r}")

    gemm_checks = [
        (7, "qkT gemm", True, False),
        (11, "dsT gemm", True, False),
        (13, "dv gemm", False, False),
        (15, "dk gemm", False, False),
        (18, "dq gemm", False, True),
    ]
    for idx, label, want_tb, want_ta in gemm_checks:
        operands = dict(bwd_ops[idx]["operands"])
        got_tb = operands.get("transpose_B") == {"boolean": {"b": True}}
        got_ta = operands.get("transpose_A") == {"boolean": {"b": True}}
        if got_tb != want_tb or got_ta != want_ta:
            raise ValueError(
                f"{label} transpose flags mismatch: expected (A={want_ta}, B={want_tb}), "
                f"got operands={operands!r}"
            )

    # 3. Verify bound/expanded signatures, allocations, tileOps, and static causal elimination.
    bound_by_label = {b["label"]: b for b in data["bound"]}
    prep_bufs = _extract_buffers(bound_by_label["prep"]["signature"])
    if prep_bufs != {
        "O": ["float16", [1, 1, 32, 32]],
        "dO": ["float16", [1, 1, 32, 32]],
        "Delta": ["float32", [1, 1, 32]],
    }:
        raise ValueError(f"unexpected prep buffers: {prep_bufs!r}")
    if bound_by_label["prep"]["allocations"] != EXPECTED_PREP_ALLOCATIONS:
        raise ValueError(f"unexpected prep allocations: {bound_by_label['prep']['allocations']!r}")

    post_bufs = _extract_buffers(bound_by_label["post"]["signature"])
    if post_bufs != {
        "dQ": ["float32", [1, 1, 64, 64]],
        "dQ_out": ["float16", [1, 1, 64, 64]],
    }:
        raise ValueError(f"unexpected post buffers: {post_bufs!r}")
    if bound_by_label["post"]["allocations"] != []:
        raise ValueError(f"unexpected post allocations: {bound_by_label['post']['allocations']!r}")

    expected_bwd_buffers = {
        "Q": ["float16", [1, 1, 4, 2]],
        "K": ["float16", [1, 1, 4, 2]],
        "V": ["float16", [1, 1, 4, 2]],
        "dO": ["float16", [1, 1, 4, 2]],
        "lse": ["float32", [1, 1, 4]],
        "Delta": ["float32", [1, 1, 4]],
        "dQ": ["float32", [1, 1, 4, 2]],
        "dK": ["float16", [1, 1, 4, 2]],
        "dV": ["float16", [1, 1, 4, 2]],
    }
    report = {}
    for label, is_causal in (("bwd_causal", True), ("bwd_noncausal", False)):
        struct = _check_expanded_bwd(bound_by_label[label], is_causal=is_causal)
        expected = {
            "buffers": expected_bwd_buffers,
            "allocations": EXPECTED_BWD_ALLOCATIONS,
            "tileOps": EXPECTED_BWD_TILE_OPS,
            "hasCausalMask": is_causal,
        }
        if struct != expected:
            raise ValueError(
                f"expanded structure mismatch for {label}:\n"
                f"actual:   {struct}\nexpected: {expected}"
            )
        report[label] = struct

    # 4. Verify live Lean compiler evaluation (3 genuine `.ok`, 8 AST-side mutations `.error`).
    comp = data["compiler"]
    expected_comp = {
        "prepOk": True,
        "postOk": True,
        "bwdOk": True,
        "mutStrictCausalOk": False,
        "mutDropTransAOk": False,
        "mutDropDeltaOk": False,
        "mutDropSmScaleOk": False,
        "mutDropAtomicOk": False,
        "mutDropMaskOk": False,
        "mutPrepAxisOk": False,
        "mutPostDstOk": False,
    }
    if comp != expected_comp:
        raise ValueError(f"compiler evaluation mismatch:\nactual:   {comp}\nexpected: {expected_comp}")

    # Bound/expanded negative control.
    bad_entry = json.loads(json.dumps(bound_by_label["bwd_causal"]))
    bad_entry["accepted"] = False
    try:
        _check_expanded_bwd(bad_entry, is_causal=True)
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: accepted=False")

    if report["bwd_causal"]["hasCausalMask"] == report["bwd_noncausal"]["hasCausalMask"]:
        raise AssertionError("negative control failed: causal and noncausal arms identical")

    return {"prep": prep_bufs, "post": post_bufs, **report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run negative source mutation controls")
    parser.add_argument(
        "--typed",
        action="store_true",
        help="run typed round trip, tileOps, compiler checks, and bind/expand check (no exported TIR fixture)",
    )
    args = parser.parse_args()

    check_source()
    if args.self_test:
        run_self_test()
    if args.typed:
        report = check_typed()
        print(
            "TileLang causal attention backward typed round trip, 5+2+24 A3.6 tileOps, "
            f"AST-to-contract compiler & bind/expand check (no exported TIR fixture): PASS ({', '.join(report)})"
        )
    elif args.self_test:
        print(
            "TileLang causal attention backward blob pin + source AST correspondence + "
            "13 negative controls + Correspondence.lean audit: PASS"
        )
    else:
        print("TileLang causal attention backward blob pin + source AST correspondence (3 kernels): PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
