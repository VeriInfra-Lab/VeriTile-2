#!/usr/bin/env python3
"""Source AST correspondence, typed round trip, and bound/expanded-structure check
for TileLang causal multi-head attention forward (`bench/nanogpt/attention/tilelang/Forward`,
#208, pinned upstream `examples/flash_attention/example_mha_fwd_bhsd.py`, census root 5).

Note on TIR correspondence: no exported TVM TIR fixture exists for root 5
(`scripts/tilelang/fixtures/` holds only `sequential_gemm.json` for root 8), and
`tvm`/`tilelang` are not installed on this CPU host; accordingly,
`scripts/tilelang/tir_correspondence.py` is not run here. Instead:
- Default / `--self-test` (pure Python, Class A gate):
  1. Verifies the exact Git blob SHA-1 (`4007365418b58f7c435244939025cc91a33d1c9f`)
     and byte equality of local `example_mha_fwd_bhsd.py` and its
     `example_mha_fwd_bhsd.py.attribution` sidecar against
     `scripts/fixtures/tilelang_roots/example_mha_fwd_bhsd.py.txt` (and
     `.attribution`).
  2. Parses the local `@tilelang.jit` `flashattn` function (excluding the outer
     host `@autotune` decorator, matching `scripts/transcribe_tilelang_roots.py`).
  3. Extracts `flashattnProgram` from `Kernels.lean`, reconstructs Python via
     `scripts.transcribe_tilelang_roots.as_python`, and asserts exact CPython
     `ast.dump` equality against `example_mha_fwd_bhsd.py`.
  4. In `--self-test`, applies 8 targeted source mutations plus 4
     `Kernels.lean` quotation mutations (causal comparison `>=` vs `>`, dropping
     `transpose_B=True`, changing `1.44269504`, dropping `T.reduce_sum`, changing
     `dim=1` to `dim=0`, dropping final `logsum` division, dropping `clear=False`
     on `reduce_max`, flipping `fast_math`) plus local `.py` blob drift and
     `.attribution` drift mutations and verifies every mutation fails, and
     verifies `Correspondence.lean` declares the machine-checked AST-to-contract
     equivalence and two-sided negative-control theorems.
- `--typed` (Lean reader, Class B gate, after `lake build NanoGPTCausalForward`):
  Runs `lake env lean --run` over a temporary driver importing
  `bench.nanogpt.attention.tilelang.Forward.Correspondence` and `VeriTile.TileLang.DSL.Macro`:
  1. Reconstructs Python directly from the elaborated Lean `Program` value
     `flashattnProgram` — independently of quotation text — and asserts exact
     CPython `ast.dump` equality against the pinned fixture.
  2. Checks `accepted = true`, `fastMath = some true`, and all 15 A3.6
     `Program.tileOps` contracts and key operands in source order.
  3. Checks `Program.bind` + `Program.expand` on the multi-tile witness geometry
     `(B=1, H=1, T=4, D=2, blockM=2, blockN=2)` for both `is_causal=True` and
     `is_causal=False`, verifying `signature`, `allocations`, and that the static
     `if is_causal:` branch selects the causal vs non-causal arm.
  4. Checks `compileFlashAttn flashattnProgram == .ok expectedCompiledFlashAttn`
     (12 allocations, 4 pre-loop steps, 15 loop-body steps, 3 post-loop steps),
     checks that all 9 Lean AST one-line mutations are rejected or yield a
     strictly different compiled plan, and statically type-checks the Lean
     correspondence and contract-mutation theorems in `Correspondence.lean`.
  5. Verifies negative mutations of the bound/expanded and compiled structure
     are rejected.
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

PY_SOURCE = HERE / "example_mha_fwd_bhsd.py"
PY_ATTRIBUTION = HERE / "example_mha_fwd_bhsd.py.attribution"
PINNED_FIXTURE = ROOT / "scripts/fixtures/tilelang_roots/example_mha_fwd_bhsd.py.txt"
PINNED_ATTRIBUTION = ROOT / "scripts/fixtures/tilelang_roots/example_mha_fwd_bhsd.py.txt.attribution"
EXPECTED_PIN = "tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc"
EXPECTED_BLOB_SHA1 = "4007365418b58f7c435244939025cc91a33d1c9f"
KERNELS_LEAN = HERE / "Kernels.lean"
CORRESPONDENCE_LEAN = HERE / "Correspondence.lean"

REQUIRED_CORRESPONDENCE_THEOREMS = (
    "compileFlashAttn_flashattnProgram",
    "flashattnProgram_eval_eq_runTileLangForward",
    "flashattnProgram_evalGrid_eq_runTileLangGrid",
    "flashattnProgram_causal_forward_cta_correct",
    "flashattnProgram_causal_forward_grid_correct",
    "ast_mutations_rejected_in_kernel",
    "ast_rejected_mutations_diverge_from_runTileLangForward",
    "ast_mutation_dropTransposeB_diverges",
    "ast_mutation_dropOutputCopy_diverges",
    "ast_mutation_dropNormalize_postLoop_diverges",
    "contract_mutation_flipCausal_disagrees",
    "contract_mutation_dropTransposeB_disagrees",
    "contract_mutation_dropOutputCopy_disagrees",
    "contract_mutation_dropNormalize_postLoop_disagrees",
)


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
        or "examples/flash_attention/example_mha_fwd_bhsd.py:1-182" not in lines[0]
        or lines[1].strip() != "# Licence: MIT"
        or lines[2].strip() != "# Changes: unmodified copy"
    ):
        raise ValueError(f"malformed attribution sidecar {PY_ATTRIBUTION.name}: {lines!r}")
    return digest


def _extract_pinned_jit_function(py_text: str) -> ast.FunctionDef:
    tree = ast.parse(py_text, filename="example_mha_fwd_bhsd.py")
    matches: list[ast.FunctionDef] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        jit_decs = [
            d
            for d in node.decorator_list
            if ast.unparse(d.func if isinstance(d, ast.Call) else d) == "tilelang.jit"
        ]
        if jit_decs:
            node.decorator_list = jit_decs
            matches.append(node)
    if len(matches) != 1 or matches[0].name != "flashattn":
        raise ValueError(
            f"expected single @tilelang.jit function 'flashattn', got {[m.name for m in matches]}"
        )
    return matches[0]


def _extract_lean_quotations(lean_text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    pattern = re.compile(
        r"\bdef\s+(\w+)\s*:\s*Program\s*:=\s*(tilelang \{.*?^\})",
        re.MULTILINE | re.DOTALL,
    )
    for match in pattern.finditer(lean_text):
        found[match.group(1)] = match.group(2)
    return found


def _dump_single_func(source: str, label: str) -> str:
    mod = ast.parse(source, filename=label)
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
        raise ValueError(f"{label}: expected a single FunctionDef, got {len(mod.body)} statements")
    return ast.dump(mod.body[0], include_attributes=False)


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

    py_fn = _extract_pinned_jit_function(py_text)
    lean_quotes = _extract_lean_quotations(lean_text)
    if sorted(lean_quotes) != ["flashattnProgram"]:
        raise ValueError(
            f"Kernels.lean quotations {sorted(lean_quotes)} differ from ['flashattnProgram']"
        )

    expected_dump = ast.dump(py_fn, include_attributes=False)
    reconstructed = quotes.as_python(lean_quotes["flashattnProgram"])
    actual_dump = _dump_single_func(reconstructed, "Kernels.lean::flashattnProgram")
    if actual_dump != expected_dump:
        diff = "\n".join(
            difflib.unified_diff(
                ast.unparse(py_fn).splitlines(),
                reconstructed.splitlines(),
                fromfile="example_mha_fwd_bhsd.py::flashattn",
                tofile="Kernels.lean::flashattnProgram",
                lineterm="",
            )
        )
        raise ValueError(f"AST mismatch for flashattn vs flashattnProgram:\n{diff}")


def run_self_test() -> None:
    check_blob_pin()
    py_text = PY_SOURCE.read_text(encoding="utf-8")
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8")
    check_source(py_text, lean_text, verify_blob=False)

    mutations = [
        (
            "strict causal inequality q_idx > k_idx (drops diagonal)",
            "q_idx >= k_idx",
            "q_idx > k_idx",
        ),
        (
            "drop transpose_B=True on Q @ K^T gemm",
            "transpose_B=True, policy=T.GemmWarpPolicy.FullRow",
            "transpose_B=False, policy=T.GemmWarpPolicy.FullRow",
        ),
        (
            "corrupt log2(e) constant 1.44269504",
            "1.44269504",
            "1.0",
        ),
        (
            "corrupt reduce_sum dim from 1 to 0",
            "T.reduce_sum(acc_s, scores_sum, dim=1)",
            "T.reduce_sum(acc_s, scores_sum, dim=0)",
        ),
        (
            "corrupt reduce_max clear=False to clear=True",
            "T.reduce_max(acc_s, scores_max, dim=1, clear=False)",
            "T.reduce_max(acc_s, scores_max, dim=1, clear=True)",
        ),
        (
            "drop final logsum division",
            "acc_o[i, j] /= logsum[i]",
            "acc_o[i, j] *= logsum[i]",
        ),
        (
            "corrupt online logsum accumulation",
            "logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]",
            "logsum[i] = logsum[i] + scores_sum[i]",
        ),
        (
            "flip TL_ENABLE_FAST_MATH flag",
            "tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True",
            "tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False",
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

    lean_mutations = [
        (
            "Lean quotation: strict causal inequality q_idx > k_idx",
            "q_idx >= k_idx",
            "q_idx > k_idx",
        ),
        (
            "Lean quotation: drop transpose_B=True on QK gemm",
            "transpose_B=True, policy=T.GemmWarpPolicy.FullRow",
            "transpose_B=False, policy=T.GemmWarpPolicy.FullRow",
        ),
        (
            "Lean quotation: corrupt final logsum division",
            "acc_o[i, j] /= logsum[i]",
            "acc_o[i, j] *= logsum[i]",
        ),
        (
            "Lean quotation: flip TL_ENABLE_FAST_MATH flag",
            "tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True",
            "tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False",
        ),
    ]
    for label, old, new in lean_mutations:
        if old not in lean_text:
            raise AssertionError(f"self-test Lean pattern missing for {label!r}: {old!r}")
        mutated_lean = lean_text.replace(old, new, 1)
        try:
            check_source(py_text, mutated_lean, verify_blob=False)
        except ValueError:
            continue
        raise AssertionError(f"Lean negative control accepted by check_source: {label}")

    try:
        check_blob_pin(PY_SOURCE.read_bytes() + b"# drift\n")
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: Git blob drift in example_mha_fwd_bhsd.py")

    try:
        check_blob_pin(attr_bytes=PY_ATTRIBUTION.read_bytes() + b"# drift\n")
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: drift in example_mha_fwd_bhsd.py.attribution")

    corr_text = CORRESPONDENCE_LEAN.read_text(encoding="utf-8")
    for thm in REQUIRED_CORRESPONDENCE_THEOREMS:
        if f"theorem {thm}" not in corr_text:
            raise AssertionError(f"Correspondence.lean missing required theorem: {thm}")
        if f"#axiomsClean {thm}" not in corr_text:
            raise AssertionError(f"Correspondence.lean missing #axiomsClean audit for: {thm}")


TYPED_DRIVER = r"""
import bench.nanogpt.attention.tilelang.Forward.Correspondence
import VeriTile.TileLang.DSL.Macro
import Lean.Data.Json

open Lean VeriTile.TileLang
open VeriTile.Bench.NanoGPT.Attention.TileLang.Forward
open VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check

-- Statically pin the exact types of the machine-checked correspondence and negative-control theorems.
private theorem _pin_correspondence_theorems :
    (compileFlashAttn flashattnProgram = .ok expectedCompiledFlashAttn) ∧
    (∀ cfg isCausal bz by_ bx σ,
      evalFlashAttnProgram flashattnProgram cfg isCausal bz by_ bx σ =
        runTileLangForward cfg isCausal bz by_ bx σ) ∧
    (∀ cfg isCausal sched σ,
      evalFlashAttnProgramGrid flashattnProgram cfg isCausal sched σ =
        runTileLangGrid cfg isCausal sched σ) ∧
    (runTileLangForward cfg4 false 0 0 1 σ4 ≠
      evalFlashAttnProgram flashattnProgram cfg4 true 0 0 1 σ4) ∧
    (mutRunTileLangForward_dropTransposeB cfg4 true 0 0 1 σ4 ≠
      evalFlashAttnProgram flashattnProgram cfg4 true 0 0 1 σ4) ∧
    (mutRunTileLangForward_dropOutputCopy cfg4 true 0 0 1 σ4 ≠
      evalFlashAttnProgram flashattnProgram cfg4 true 0 0 1 σ4) ∧
    (runContracts (mutPostLoopContracts_dropNormalize cfg4 0 0 0) σPostLoopMid ≠
      runSteps cfg4 true 0 0 0 none expectedCompiledFlashAttn.postLoop σPostLoopMid) :=
  ⟨compileFlashAttn_flashattnProgram,
   flashattnProgram_eval_eq_runTileLangForward,
   flashattnProgram_evalGrid_eq_runTileLangGrid,
   contract_mutation_flipCausal_disagrees,
   contract_mutation_dropTransposeB_disagrees,
   contract_mutation_dropOutputCopy_disagrees,
   contract_mutation_dropNormalize_postLoop_disagrees⟩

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
  return dec ++ body

private def allocKind : AllocForm → String
  | .shared .. => "shared"
  | .fragment .. => "fragment"
  | .local .. => "local"
  | .var .. => "var"
  | .barrier .. => "barrier"
  | .reducer .. => "reducer"

private def inspectExpanded (label : String) (isCausal : Bool) : IO Json := do
  match flashattnExpandedSample isCausal with
  | .error msg => throw (IO.userError s!"{label}: expand failed: {msg}")
  | .ok ep =>
    match ep.signature, ep.allocations, ep.tileOps with
    | .ok sig, .ok allocs, .ok ops =>
      return Json.mkObj [
        ("label", toJson label),
        ("isCausal", toJson isCausal),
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

private def checkMutationStatus (label : String) (p : Program) : Json :=
  match compileFlashAttn p with
  | .error _ => Json.mkObj [("label", toJson label), ("status", toJson "error")]
  | .ok c =>
    Json.mkObj [
      ("label", toJson label),
      ("status", toJson (if c == expectedCompiledFlashAttn then "same" else "different"))
    ]

def main : IO Unit := do
  let baseOps ← match flashattnProgram.tileOps with
    | .ok ops => pure ops
    | .error msg => throw (IO.userError s!"base tileOps failed: {msg}")
  let compiled ← match compileFlashAttn flashattnProgram with
    | .ok c => pure c
    | .error msg => throw (IO.userError s!"compileFlashAttn failed: {msg}")
  let causal ← inspectExpanded "causal" true
  let noncausal ← inspectExpanded "noncausal" false
  let mutations := [
    checkMutationStatus "causalStrictGt" mutFlashAttn_causalStrictGt,
    checkMutationStatus "dropTransposeB" mutFlashAttn_dropTransposeB,
    checkMutationStatus "dropNormalize" mutFlashAttn_dropNormalize,
    checkMutationStatus "dropOutputCopy" mutFlashAttn_dropOutputCopy,
    checkMutationStatus "reduceMaxClearTrue" mutFlashAttn_reduceMaxClearTrue,
    checkMutationStatus "reduceSumDim0" mutFlashAttn_reduceSumDim0,
    checkMutationStatus "scaleLiteral" mutFlashAttn_scaleLiteral,
    checkMutationStatus "fastMathFalse" mutFlashAttn_fastMathFalse,
    checkMutationStatus "dropLogsumScale" mutFlashAttn_dropLogsumScale
  ]
  let compiledSummary := Json.mkObj [
    ("matchesExpected", toJson (compiled == expectedCompiledFlashAttn)),
    ("fastMath", toJson compiled.fastMath),
    ("scaleLiteral", toJson compiled.scaleLiteral),
    ("allocCount", toJson compiled.allocs.length),
    ("preLoopCount", toJson compiled.preLoop.length),
    ("causalBlockSkip", toJson compiled.causalBlockSkip),
    ("loopBodyCount", toJson compiled.loopBody.length),
    ("postLoopCount", toJson compiled.postLoop.length),
    ("mutations", Json.arr mutations.toArray)
  ]
  let payload := Json.mkObj [
    ("rendered", toJson (renderProgram flashattnProgram)),
    ("accepted", toJson flashattnProgram.accepted),
    ("fastMath", toJson flashattnProgram.fastMath),
    ("tileOps", toJson baseOps),
    ("expanded", Json.arr #[causal, noncausal]),
    ("compiled", compiledSummary)
  ]
  IO.println payload.compress
"""

EXPECTED_TILE_OPS = [
    ["T.copy", False],
    ["T.fill", False],
    ["T.fill", False],
    ["T.fill", False],
    ["T.copy", False],
    ["T.gemm", False],
    ["T.copy", False],
    ["T.fill", False],
    ["T.reduce_max", False],
    ["T.reduce_sum", False],
    ["T.copy", False],
    ["T.copy", False],
    ["T.gemm", False],
    ["T.copy", False],
    ["T.copy", False],
]

EXPECTED_ALLOCATIONS = [
    ["Q_shared", "shared"],
    ["K_shared", "shared"],
    ["V_shared", "shared"],
    ["O_shared", "shared"],
    ["acc_s", "fragment"],
    ["acc_s_cast", "fragment"],
    ["acc_o", "fragment"],
    ["scores_max", "fragment"],
    ["scores_max_prev", "fragment"],
    ["scores_scale", "fragment"],
    ["scores_sum", "fragment"],
    ["logsum", "fragment"],
]


def _extract_expanded_structure(entry: dict) -> dict:
    if entry["accepted"] is not True:
        raise ValueError(f"{entry['label']}: expanded program is not accepted")
    if entry["fastMath"] is not True:
        raise ValueError(f"{entry['label']}: fastMath expected True, got {entry['fastMath']!r}")
    sig = entry["signature"]
    buffers = {
        t["name"]: [t["dtype"], [d["static"]["n"] for d in t["shape"]]]
        for t in sig["params"] + sig["created"]
    }
    rendered = entry["renderedExpanded"]
    # Static `if is_causal:` statement must be eliminated by Program.expand (zero `ast.If` nodes).
    expanded_tree = ast.parse(rendered)
    if_stmts = [n for n in ast.walk(expanded_tree) if isinstance(n, ast.If)]
    if if_stmts:
        raise ValueError(
            f"{entry['label']}: expected 0 `if` statements after Program.expand, found {len(if_stmts)}"
        )
    # The `loop_range = T.min(...) if is_causal else T.ceildiv(...)` ternary must bind `is_causal`.
    if_exps = [n for n in ast.walk(expanded_tree) if isinstance(n, ast.IfExp)]
    if len(if_exps) != 1 or not (
        isinstance(if_exps[0].test, ast.Constant)
        and if_exps[0].test.value is bool(entry["isCausal"])
    ):
        raise ValueError(
            f"{entry['label']}: expected bound loop_range ternary for is_causal={entry['isCausal']!r}"
        )
    has_causal_arm = "q_idx" in rendered and "k_idx" in rendered
    has_noncausal_arm = "k * 2 + j >= 4" in rendered or "((k * 2) + j) >= 4" in rendered
    return {
        "buffers": buffers,
        "allocations": entry["allocations"],
        "tileOps": entry["tileOps"],
        "hasCausalArm": has_causal_arm,
        "hasNonCausalArm": has_noncausal_arm,
    }


EXPECTED_COMPILED_MUTATIONS = {
    "causalStrictGt": "error",
    "dropTransposeB": "different",
    "dropNormalize": "different",
    "dropOutputCopy": "different",
    "reduceMaxClearTrue": "error",
    "reduceSumDim0": "error",
    "scaleLiteral": "error",
    "fastMathFalse": "error",
    "dropLogsumScale": "error",
}


def _check_compiled_summary(compiled: dict) -> None:
    if compiled.get("matchesExpected") is not True:
        raise ValueError(f"compileFlashAttn did not match expectedCompiledFlashAttn: {compiled!r}")
    expected_fields = {
        "fastMath": True,
        "scaleLiteral": "1.44269504",
        "allocCount": 12,
        "preLoopCount": 4,
        "causalBlockSkip": True,
        "loopBodyCount": 15,
        "postLoopCount": 3,
    }
    for key, val in expected_fields.items():
        if compiled.get(key) != val:
            raise ValueError(f"compiled.{key} mismatch: expected {val!r}, got {compiled.get(key)!r}")
    actual_muts = {m["label"]: m["status"] for m in compiled.get("mutations", [])}
    if actual_muts != EXPECTED_COMPILED_MUTATIONS:
        raise ValueError(
            f"compiled AST mutation outcomes mismatch:\n"
            f"actual:   {actual_muts}\nexpected: {EXPECTED_COMPILED_MUTATIONS}"
        )


def check_typed() -> dict:
    check_blob_pin()
    py_fn = _extract_pinned_jit_function(PY_SOURCE.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckAttentionTyped.lean"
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
    if data["accepted"] is not True:
        raise ValueError("flashattnProgram.accepted is not true")
    if data["fastMath"] is not True:
        raise ValueError(f"flashattnProgram.fastMath expected True, got {data['fastMath']!r}")

    expected_dump = ast.dump(py_fn, include_attributes=False)
    rendered_dump = _dump_single_func(data["rendered"], "typed::flashattnProgram")
    if rendered_dump != expected_dump:
        raise ValueError(
            "typed round-trip AST mismatch for flashattnProgram vs example_mha_fwd_bhsd.py"
        )

    base_ops = [[op["contract"], False] for op in data["tileOps"]]
    if base_ops != EXPECTED_TILE_OPS:
        raise ValueError(f"tileOps mismatch:\nactual:   {base_ops}\nexpected: {EXPECTED_TILE_OPS}")

    # Verify key tile-op operands on the two T.gemm calls and both reductions.
    qk_gemm = dict(data["tileOps"][5]["operands"])
    pv_gemm = dict(data["tileOps"][12]["operands"])
    rmax = dict(data["tileOps"][8]["operands"])
    rsum = dict(data["tileOps"][9]["operands"])
    if qk_gemm.get("transpose_B") != {"boolean": {"b": True}}:
        raise ValueError(f"expected transpose_B=True on QK gemm, got {qk_gemm!r}")
    if pv_gemm.get("transpose_B") is not None or pv_gemm.get("transpose_A") is not None:
        raise ValueError(f"expected no transpose on PV gemm, got {pv_gemm!r}")
    if rmax.get("dim") != {"integer": {"n": 1}} or rmax.get("clear") != {"boolean": {"b": False}}:
        raise ValueError(f"unexpected reduce_max operands: {rmax!r}")
    if rsum.get("dim") != {"integer": {"n": 1}}:
        raise ValueError(f"unexpected reduce_sum operands: {rsum!r}")

    expected_buffers = {
        "Q": ["float16", [1, 1, 4, 2]],
        "K": ["float16", [1, 1, 4, 2]],
        "V": ["float16", [1, 1, 4, 2]],
        "Output": ["float16", [1, 1, 4, 2]],
    }
    report = {}
    for entry in data["expanded"]:
        struct = _extract_expanded_structure(entry)
        expected = {
            "buffers": expected_buffers,
            "allocations": EXPECTED_ALLOCATIONS,
            "tileOps": EXPECTED_TILE_OPS,
            "hasCausalArm": bool(entry["isCausal"]),
            "hasNonCausalArm": not bool(entry["isCausal"]),
        }
        if struct != expected:
            raise ValueError(
                f"expanded structure mismatch for {entry['label']}:\n"
                f"actual:   {struct}\nexpected: {expected}"
            )
        report[entry["label"]] = struct

    # Bound/expanded negative controls.
    bad_entry = json.loads(json.dumps(data["expanded"][0]))
    bad_entry["accepted"] = False
    try:
        _extract_expanded_structure(bad_entry)
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: accepted=False")

    if report["causal"]["hasCausalArm"] == report["noncausal"]["hasCausalArm"]:
        raise AssertionError("negative control failed: causal and noncausal arms identical")

    _check_compiled_summary(data["compiled"])

    # Compiled-correspondence negative controls.
    bad_compiled = json.loads(json.dumps(data["compiled"]))
    bad_compiled["matchesExpected"] = False
    try:
        _check_compiled_summary(bad_compiled)
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: matchesExpected=False")

    bad_mut = json.loads(json.dumps(data["compiled"]))
    bad_mut["mutations"][0]["status"] = "same"
    try:
        _check_compiled_summary(bad_mut)
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: mutation marked same")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run negative source mutation controls")
    parser.add_argument(
        "--typed",
        action="store_true",
        help="run typed round trip, tileOps, and bind/expand check (no exported TIR fixture)",
    )
    args = parser.parse_args()

    check_source()
    if args.self_test:
        run_self_test()
    if args.typed:
        report = check_typed()
        print(
            "TileLang causal attention forward typed round trip, 15 A3.6 tileOps, "
            "bind/expand & Correspondence.lean AST-to-contract check: PASS "
            f"({', '.join(report)})"
        )
    elif args.self_test:
        print(
            "TileLang causal attention forward blob pin + source AST correspondence + "
            "14 negative controls & Correspondence.lean audit: PASS"
        )
    else:
        print("TileLang causal attention forward blob pin + source AST correspondence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
