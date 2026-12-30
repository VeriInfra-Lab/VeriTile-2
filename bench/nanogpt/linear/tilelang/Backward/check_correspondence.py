#!/usr/bin/env python3
"""Source AST check plus typed round trip, bound-structure, and live AST-compiler check
(no exported TVM TIR) for TileLang nanoGPT Linear backward
(`bench/nanogpt/linear/tilelang/Backward`, K-N.8 / #205).

Modes:
- Default (pure Python, Class A gate):
  1. Parses `kernels.py` with CPython `ast.parse` and verifies all four `@tilelang.jit`
     functions (`linear_bwd_dx`, `linear_bwd_dw`, `linear_bwd_db`,
     `linear_bwd_dx_wrong_trans`) disable fast math (`TL_ENABLE_FAST_MATH: False`).
  2. Extracts the four `tilelang { ... }` quotations (`dxTemplate`, `dwTemplate`,
     `dbTemplate`, `dxWrongTransTemplate`) from `Kernels.lean`, reconstructs Python,
     and asserts exact CPython `ast.dump` equality with `kernels.py`.
  3. Audits `Correspondence.lean` for AST-driven compiler/executor entrypoints.
- `--self-test` (pure Python, Class A gate):
  Runs all checks above plus 9 targeted negative mutations (fast-math enabled,
  flipping `transpose_B=True` on `linear_bwd_dx`, dropping `transpose_A=True` on
  `linear_bwd_dw`, changing `clear=False` to `clear=True` on `linear_bwd_db`,
  changing `dim=0` to `dim=1` on `linear_bwd_db`, replacing `T.Pipelined` with
  `T.Serial`, dropping `T.clear(C_local)`, swapping `dY`/`W` copy slices, changing
  `A_shared` to `T.alloc_fragment` in `linear_bwd_dw`) and verifies every mutation fails.
- `--typed` (Lean reader, Class B gate, after `lake build NanoGPTLinear`):
  Runs `lake env lean --run` over a temporary driver importing
  `bench.nanogpt.linear.tilelang.Backward.Correspondence`:
  1. Renders each elaborated Lean `Program` AST back to Python independently of
     quotation text and asserts exact CPython `ast.dump` equality with `kernels.py`.
  2. Binds concrete shape/tile/stage/dtype parameters (`M=4, N=6, K=4, block_M=2,
     block_N=2, block_K=2, num_stages=3`) via `Program.bind` and verifies
     `accepted = true`, `fastMath = some false`, `signature`, `allocations`,
     `tileOps`, `loops`, and live `compileGemmProgram` / `compileReduceProgram`
     compiled plans (including exact `transA`, `transB`, `reduceDim`, `clearFlag`).
  3. Verifies negative mutations of the bound structure and compiled plan are rejected.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]

KERNELS_PY = HERE / "kernels.py"
KERNELS_LEAN = HERE / "Kernels.lean"
CORRESPONDENCE_LEAN = HERE / "Correspondence.lean"
EXPECTED_KERNELS = (
    ("dxTemplate", "linear_bwd_dx"),
    ("dwTemplate", "linear_bwd_dw"),
    ("dbTemplate", "linear_bwd_db"),
    ("dxWrongTransTemplate", "linear_bwd_dx_wrong_trans"),
)


def _lean_quotation_to_python(block: str) -> str:
    """Convert brace-and-semicolon `tilelang { ... }` quotation syntax to Python."""
    lines: list[str] = []
    indent = 0
    for raw in block.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("}"):
            indent -= 1
            if indent < 0:
                raise ValueError(f"unbalanced '}}' in quotation line: {raw!r}")
            rest = s[1:].lstrip(";").strip()
            if rest:
                lines.append("    " * indent + rest)
            continue
        if s.endswith(": {"):
            header = s[:-2].rstrip()
            lines.append("    " * indent + header)
            indent += 1
            continue
        stmt = s.rstrip(";").strip()
        lines.append("    " * indent + stmt)
    if indent != 0:
        raise ValueError(f"unbalanced braces in quotation (remaining indent={indent})")
    return "\n".join(lines) + "\n"


def _extract_python_jit_functions(py_text: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(py_text, filename="kernels.py")
    found: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        is_jit = any(
            ast.unparse(d.func if isinstance(d, ast.Call) else d) == "tilelang.jit"
            for d in node.decorator_list
        )
        if is_jit:
            if node.name in found:
                raise ValueError(f"duplicate @tilelang.jit function {node.name}")
            found[node.name] = node
    return found


def _extract_lean_quotations(lean_text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    pattern = re.compile(
        r"\bdef\s+(\w+)\s*:\s*Program\s*:=\s*tilelang\s*\{(.*?)^\}",
        re.MULTILINE | re.DOTALL,
    )
    for match in pattern.finditer(lean_text):
        found[match.group(1)] = match.group(2)
    return found


def _dump_single_func(source: str, label: str) -> str:
    mod = ast.parse(source, filename=label)
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
        raise ValueError(
            f"{label}: expected a single FunctionDef, got {len(mod.body)} statements"
        )
    return ast.dump(mod.body[0], include_attributes=False)


def _check_fast_math_false(func: ast.FunctionDef) -> None:
    if len(func.decorator_list) != 1:
        raise ValueError(f"{func.name}: expected exactly one @tilelang.jit decorator")
    dec = func.decorator_list[0]
    if not isinstance(dec, ast.Call) or ast.unparse(dec.func) != "tilelang.jit":
        raise ValueError(f"{func.name}: expected @tilelang.jit(...) call decorator")
    pass_cfgs = [kw.value for kw in dec.keywords if kw.arg == "pass_configs"]
    if len(pass_cfgs) != 1 or not isinstance(pass_cfgs[0], ast.Dict):
        raise ValueError(f"{func.name}: expected pass_configs dict")
    cfg = {
        ast.unparse(k): ast.unparse(v)
        for k, v in zip(pass_cfgs[0].keys, pass_cfgs[0].values)
        if k is not None
    }
    if cfg.get("tilelang.PassConfigKey.TL_ENABLE_FAST_MATH") != "False":
        raise ValueError(
            f"{func.name}: TL_ENABLE_FAST_MATH must be False, got {cfg!r}"
        )


def _audit_correspondence_lean() -> None:
    if not CORRESPONDENCE_LEAN.exists():
        raise ValueError(f"missing {CORRESPONDENCE_LEAN}")
    text = CORRESPONDENCE_LEAN.read_text(encoding="utf-8")
    required_symbols = (
        "def compileGemmProgram",
        "def compileReduceProgram",
        "def runGemmProgramCta",
        "def runGemmProgramGrid",
        "def runReduceProgramCta",
        "def runReduceProgramGrid",
        "theorem compile_dxKernel_eq",
        "theorem compile_dwKernel_eq",
        "theorem compile_dbKernel_eq",
        "theorem compile_dxWrongTransKernel_eq",
        "theorem compile_dxWrongTrans_ne_dx",
    )
    for sym in required_symbols:
        if sym not in text:
            raise ValueError(f"Correspondence.lean missing required declaration: {sym}")


def check_source(py_text: str | None = None, lean_text: str | None = None) -> None:
    py_text = KERNELS_PY.read_text(encoding="utf-8") if py_text is None else py_text
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8") if lean_text is None else lean_text

    py_funcs = _extract_python_jit_functions(py_text)
    expected_py_names = [py_name for _, py_name in EXPECTED_KERNELS]
    if sorted(py_funcs) != sorted(expected_py_names):
        raise ValueError(
            f"kernels.py JIT functions {sorted(py_funcs)} differ from expected "
            f"{sorted(expected_py_names)}"
        )

    lean_quotes = _extract_lean_quotations(lean_text)
    expected_lean_names = [lean_name for lean_name, _ in EXPECTED_KERNELS]
    if sorted(lean_quotes) != sorted(expected_lean_names):
        raise ValueError(
            f"Kernels.lean quotations {sorted(lean_quotes)} differ from expected "
            f"{sorted(expected_lean_names)}"
        )

    for lean_name, py_name in EXPECTED_KERNELS:
        py_fn = py_funcs[py_name]
        _check_fast_math_false(py_fn)
        expected_dump = ast.dump(py_fn, include_attributes=False)
        reconstructed = _lean_quotation_to_python(lean_quotes[lean_name])
        actual_dump = _dump_single_func(reconstructed, f"Kernels.lean::{lean_name}")
        if actual_dump != expected_dump:
            diff = "\n".join(
                difflib.unified_diff(
                    ast.unparse(py_fn).splitlines(),
                    reconstructed.splitlines(),
                    fromfile=f"kernels.py::{py_name}",
                    tofile=f"Kernels.lean::{lean_name}",
                    lineterm="",
                )
            )
            raise ValueError(f"AST mismatch for {py_name} vs {lean_name}:\n{diff}")

    _audit_correspondence_lean()


def run_self_test() -> None:
    py_text = KERNELS_PY.read_text(encoding="utf-8")
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8")
    check_source(py_text, lean_text)

    mutations = [
        (
            "enable fast math in linear_bwd_dx",
            "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})",
            "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})",
        ),
        (
            "flip transpose_B=True in linear_bwd_dx",
            "            T.gemm(A_shared, B_shared, C_local)\n",
            "            T.gemm(A_shared, B_shared, C_local, transpose_B=True)\n",
        ),
        (
            "drop transpose_A=True in linear_bwd_dw",
            "            T.gemm(A_shared, B_shared, C_local, transpose_A=True)\n",
            "            T.gemm(A_shared, B_shared, C_local)\n",
        ),
        (
            "flip clear=False to clear=True in linear_bwd_db",
            "            T.reduce_sum(dY_shared, db_local, dim=0, clear=False)",
            "            T.reduce_sum(dY_shared, db_local, dim=0, clear=True)",
        ),
        (
            "flip dim=0 to dim=1 in linear_bwd_db",
            "            T.reduce_sum(dY_shared, db_local, dim=0, clear=False)",
            "            T.reduce_sum(dY_shared, db_local, dim=1, clear=False)",
        ),
        (
            "replace T.Pipelined with T.Serial in linear_bwd_dx",
            "for ko in T.Pipelined(T.ceildiv(N, block_N), num_stages=num_stages):",
            "for ko in T.Serial(T.ceildiv(N, block_N)):",
        ),
        (
            "drop T.clear(C_local) in linear_bwd_dx",
            "        T.clear(C_local)\n",
            "",
        ),
        (
            "swap dY and W copy slices in linear_bwd_dx",
            "T.copy(dY[by * block_M : (by + 1) * block_M, ko * block_N : (ko + 1) * block_N], A_shared)",
            "T.copy(W[by * block_M : (by + 1) * block_M, ko * block_N : (ko + 1) * block_N], A_shared)",
        ),
        (
            "change A_shared to alloc_fragment in linear_bwd_dw",
            "        A_shared = T.alloc_shared([block_M, block_N], dtype)\n        B_shared = T.alloc_shared([block_M, block_K], dtype)",
            "        A_shared = T.alloc_fragment([block_M, block_N], dtype)\n        B_shared = T.alloc_shared([block_M, block_K], dtype)",
        ),
    ]
    for label, old, new in mutations:
        if old not in py_text:
            raise AssertionError(f"self-test pattern missing for {label!r}: {old!r}")
        mutated = py_text.replace(old, new, 1)
        try:
            check_source(mutated, lean_text)
        except ValueError:
            continue
        raise AssertionError(f"negative control accepted by check_source: {label}")


TYPED_DRIVER = r"""
import bench.nanogpt.linear.tilelang.Backward.Correspondence
import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.TileOps
import VeriTile.TileLang.DSL.Loops
import VeriTile.TileLang.DSL.Alloc
import Lean.Data.Json

open Lean VeriTile.TileLang
open VeriTile.Bench.NanoGPT.Linear.TileLang.Backward

deriving instance ToJson for Binary
deriving instance ToJson for Value, Argument, Index
deriving instance ToJson for Place, Parameter, Statement
deriving instance ToJson for Procedure
deriving instance ToJson for Definition
deriving instance ToJson for DType, Dim
deriving instance ToJson for TensorSig, Signature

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

private def renderAlloc (a : Allocation) : Json :=
  match a.form with
  | .shared shape dtype =>
    Json.mkObj [
      ("name", toJson a.name.toString),
      ("space", toJson "shared"),
      ("shape", toJson (renderVal shape)),
      ("dtype", toJson (renderVal dtype))
    ]
  | .fragment shape dtype =>
    Json.mkObj [
      ("name", toJson a.name.toString),
      ("space", toJson "fragment"),
      ("shape", toJson (renderVal shape)),
      ("dtype", toJson (renderVal dtype))
    ]
  | _ => Json.mkObj [("name", toJson a.name.toString), ("space", toJson "other")]

private def renderTileOp (c : TileOpCall) : Json :=
  Json.mkObj [
    ("contract", toJson c.contract.toString),
    ("operands", toJson (c.operands.map fun (k, v) =>
      Json.mkObj [("param", toJson k.toString), ("value", toJson (v.map renderVal))]))
  ]

private def renderLoop (l : LoopForm) : Json :=
  let (sched, stages) := match l.schedule with
    | .parallel => ("parallel", none)
    | .serial => ("serial", none)
    | .vectorized => ("vectorized", none)
    | .pipelined s => ("pipelined", some (renderVal s))
    | .persistent _ _ _ => ("persistent", none)
  Json.mkObj [
    ("schedule", toJson sched),
    ("numStages", toJson stages),
    ("ranges", toJson (l.ranges.map fun r =>
      Json.mkObj [
        ("binder", toJson r.binder.toString),
        ("start", toJson (renderVal r.start)),
        ("stop", toJson (renderVal r.stop)),
        ("step", toJson (renderVal r.step))
      ]))
  ]

private def renderCompiledGemm (p : Program) : IO Json := do
  match compileGemmProgram p with
  | .error msg => throw (IO.userError s!"compileGemmProgram failed: {msg}")
  | .ok plan =>
    return Json.mkObj [
      ("kind", toJson "gemm"),
      ("transA", toJson plan.transA),
      ("transB", toJson plan.transB),
      ("numStages", toJson plan.numStages),
      ("loopVar", toJson plan.kVar.toString),
      ("loopTiles", toJson ((plan.kTotal + plan.kBlk - 1) / plan.kBlk)),
      ("srcA", toJson plan.sliceA.buf.toString),
      ("srcB", toJson plan.sliceB.buf.toString),
      ("dstC", toJson plan.sliceC.buf.toString),
      ("shapeA", toJson plan.aShape),
      ("shapeB", toJson plan.bShape),
      ("shapeC", toJson plan.cShape)
    ]

private def renderCompiledReduce (p : Program) : IO Json := do
  match compileReduceProgram p with
  | .error msg => throw (IO.userError s!"compileReduceProgram failed: {msg}")
  | .ok plan =>
    return Json.mkObj [
      ("kind", toJson "reduce"),
      ("reduceDim", toJson plan.reduceDim),
      ("clearFlag", toJson plan.reduceClear),
      ("loopVar", toJson plan.kVar.toString),
      ("loopTiles", toJson ((plan.kTotal + plan.kBlk - 1) / plan.kBlk)),
      ("src", toJson plan.sliceIn.buf.toString),
      ("dst", toJson plan.sliceOut.buf.toString),
      ("shapeShared", toJson plan.srcSharedShape),
      ("shapeFrag", toJson plan.accFragShape)
    ]

private def inspectBound (label : String) (isGemm : Bool) (template : Program)
    (boundRes : Except String Program) : IO Json := do
  match boundRes with
  | .error msg => throw (IO.userError s!"{label}: bind failed: {msg}")
  | .ok bp =>
    match bp.signature, bp.allocations, bp.tileOps, bp.loops with
    | .ok sig, .ok allocs, .ok tops, .ok lps =>
      let compiled ← if isGemm then renderCompiledGemm bp else renderCompiledReduce bp
      return Json.mkObj [
        ("label", toJson label),
        ("rendered", toJson (renderProgram template)),
        ("accepted", toJson bp.accepted),
        ("fastMath", toJson bp.fastMath),
        ("signature", toJson sig),
        ("allocations", toJson (allocs.map renderAlloc)),
        ("tileOps", toJson (tops.map renderTileOp)),
        ("loops", toJson (lps.map renderLoop)),
        ("compiled", compiled)
      ]
    | .error m, _, _, _ => throw (IO.userError s!"{label}: signature: {m}")
    | _, .error m, _, _ => throw (IO.userError s!"{label}: allocations: {m}")
    | _, _, .error m, _ => throw (IO.userError s!"{label}: tileOps: {m}")
    | _, _, _, .error m => throw (IO.userError s!"{label}: loops: {m}")

def main : IO Unit := do
  let r1 ← inspectBound "dxTemplate" true dxTemplate (dxAt 4 6 4 2 2 2 3 .fp16)
  let r2 ← inspectBound "dwTemplate" true dwTemplate (dwAt 4 6 4 2 2 2 3 .bf16)
  let r3 ← inspectBound "dbTemplate" false dbTemplate (dbAt 4 6 2 2 .fp32)
  let r4 ← inspectBound "dxWrongTransTemplate" true dxWrongTransTemplate (dxWrongTransAt 4 6 4 2 2 2 3 .fp16)
  IO.println (Json.arr #[r1, r2, r3, r4]).compress
"""


def _extract_structure(entry: dict) -> dict:
    if entry["accepted"] is not True:
        raise ValueError(f"{entry['label']}: bound program is not accepted")
    if entry["fastMath"] is not False:
        raise ValueError(
            f"{entry['label']}: fastMath is not false: {entry['fastMath']!r}"
        )
    sig = entry["signature"]
    buffers: dict[str, list] = {}
    for tensor in sig["params"] + sig["created"]:
        shape = [d["static"]["n"] for d in tensor["shape"]]
        buffers[tensor["name"]] = ["global", tensor["dtype"], shape]
    allocs = [
        [a["name"], a["space"], a["dtype"], a["shape"]]
        for a in entry["allocations"]
    ]
    op_names = [op["contract"] for op in entry["tileOps"]]
    key_op = None
    for op in entry["tileOps"]:
        if op["contract"] in ("T.gemm", "T.reduce_sum"):
            key_op = {o["param"]: o["value"] for o in op["operands"]}
    if key_op is None:
        raise ValueError(f"{entry['label']}: missing T.gemm or T.reduce_sum site")
    return {
        "buffers": buffers,
        "allocations": allocs,
        "tileOpNames": op_names,
        "keyOpParams": key_op,
        "loops": entry["loops"],
        "compiled": entry["compiled"],
    }


def _verify_bound_negative_controls(
    rows: list[dict], expected_structures: dict[str, dict]
) -> None:
    bad_fm = json.loads(json.dumps(rows[0]))
    bad_fm["fastMath"] = True
    try:
        _extract_structure(bad_fm)
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: fastMath=True")

    dx_struct = _extract_structure(rows[0])
    dx_wrong_struct = _extract_structure(rows[3])
    if dx_struct["compiled"] == dx_wrong_struct["compiled"]:
        raise AssertionError("dxTemplate and dxWrongTransTemplate compiled identically")
    if dx_struct["compiled"]["transB"] is not False or dx_wrong_struct["compiled"]["transB"] is not True:
        raise AssertionError("wrong transpose flag not reflected in live AST compiler output")

    dw_struct = _extract_structure(rows[1])
    bad_dw = dict(dw_struct, compiled=dict(dw_struct["compiled"], transA=False))
    if bad_dw == expected_structures["dwTemplate"]:
        raise AssertionError("negative control accepted: dropped transpose_A in dW")

    db_struct = _extract_structure(rows[2])
    bad_db = dict(db_struct, compiled=dict(db_struct["compiled"], clearFlag=True))
    if bad_db == expected_structures["dbTemplate"]:
        raise AssertionError("negative control accepted: clearFlag=True in dB")


def check_typed() -> dict:
    py_funcs = _extract_python_jit_functions(KERNELS_PY.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckLinearBackwardTyped.lean"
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
    rows = json.loads(proc.stdout)
    if len(rows) != 4:
        raise ValueError(f"expected 4 kernel records, got {len(rows)}")

    expected_structures = {
        "dxTemplate": {
            "buffers": {
                "dY": ["global", "float16", [4, 6]],
                "W": ["global", "float16", [6, 4]],
                "dX": ["global", "float16", [4, 4]],
            },
            "allocations": [
                ["A_shared", "shared", "T.float16", "[2, 2]"],
                ["B_shared", "shared", "T.float16", "[2, 2]"],
                ["C_local", "fragment", "T.float32", "[2, 2]"],
            ],
            "tileOpNames": ["T.clear", "T.copy", "T.copy", "T.gemm", "T.copy"],
            "keyOpParams": {
                "A": "A_shared",
                "B": "B_shared",
                "C": "C_local",
                "transpose_A": None,
                "transpose_B": None,
                "policy": None,
                "clear_accum": None,
            },
            "loops": [
                {
                    "schedule": "pipelined",
                    "numStages": "3",
                    "ranges": [{"binder": "ko", "start": "0", "stop": "T.ceildiv(6, 2)", "step": "1"}],
                }
            ],
            "compiled": {
                "kind": "gemm",
                "transA": False,
                "transB": False,
                "numStages": 3,
                "loopVar": "ko",
                "loopTiles": 3,
                "srcA": "dY",
                "srcB": "W",
                "dstC": "dX",
                "shapeA": [2, 2],
                "shapeB": [2, 2],
                "shapeC": [2, 2],
            },
        },
        "dwTemplate": {
            "buffers": {
                "dY": ["global", "bfloat16", [4, 6]],
                "X": ["global", "bfloat16", [4, 4]],
                "dW": ["global", "bfloat16", [6, 4]],
            },
            "allocations": [
                ["A_shared", "shared", "T.bfloat16", "[2, 2]"],
                ["B_shared", "shared", "T.bfloat16", "[2, 2]"],
                ["C_local", "fragment", "T.float32", "[2, 2]"],
            ],
            "tileOpNames": ["T.clear", "T.copy", "T.copy", "T.gemm", "T.copy"],
            "keyOpParams": {
                "A": "A_shared",
                "B": "B_shared",
                "C": "C_local",
                "transpose_A": "True",
                "transpose_B": None,
                "policy": None,
                "clear_accum": None,
            },
            "loops": [
                {
                    "schedule": "pipelined",
                    "numStages": "3",
                    "ranges": [{"binder": "km", "start": "0", "stop": "T.ceildiv(4, 2)", "step": "1"}],
                }
            ],
            "compiled": {
                "kind": "gemm",
                "transA": True,
                "transB": False,
                "numStages": 3,
                "loopVar": "km",
                "loopTiles": 2,
                "srcA": "dY",
                "srcB": "X",
                "dstC": "dW",
                "shapeA": [2, 2],
                "shapeB": [2, 2],
                "shapeC": [2, 2],
            },
        },
        "dbTemplate": {
            "buffers": {
                "dY": ["global", "float32", [4, 6]],
                "dB": ["global", "float32", [6]],
            },
            "allocations": [
                ["dY_shared", "shared", "T.float32", "[2, 2]"],
                ["db_local", "fragment", "T.float32", "[2]"],
            ],
            "tileOpNames": ["T.clear", "T.copy", "T.reduce_sum", "T.copy"],
            "keyOpParams": {
                "buffer": "dY_shared",
                "out": "db_local",
                "dim": "0",
                "clear": "False",
            },
            "loops": [
                {
                    "schedule": "serial",
                    "numStages": None,
                    "ranges": [{"binder": "km", "start": "0", "stop": "T.ceildiv(4, 2)", "step": "1"}],
                }
            ],
            "compiled": {
                "kind": "reduce",
                "reduceDim": 0,
                "clearFlag": False,
                "loopVar": "km",
                "loopTiles": 2,
                "src": "dY",
                "dst": "dB",
                "shapeShared": [2, 2],
                "shapeFrag": [2],
            },
        },
        "dxWrongTransTemplate": {
            "buffers": {
                "dY": ["global", "float16", [4, 6]],
                "W": ["global", "float16", [6, 4]],
                "dX": ["global", "float16", [4, 4]],
            },
            "allocations": [
                ["A_shared", "shared", "T.float16", "[2, 2]"],
                ["B_shared", "shared", "T.float16", "[2, 2]"],
                ["C_local", "fragment", "T.float32", "[2, 2]"],
            ],
            "tileOpNames": ["T.clear", "T.copy", "T.copy", "T.gemm", "T.copy"],
            "keyOpParams": {
                "A": "A_shared",
                "B": "B_shared",
                "C": "C_local",
                "transpose_A": None,
                "transpose_B": "True",
                "policy": None,
                "clear_accum": None,
            },
            "loops": [
                {
                    "schedule": "pipelined",
                    "numStages": "3",
                    "ranges": [{"binder": "ko", "start": "0", "stop": "T.ceildiv(6, 2)", "step": "1"}],
                }
            ],
            "compiled": {
                "kind": "gemm",
                "transA": False,
                "transB": True,
                "numStages": 3,
                "loopVar": "ko",
                "loopTiles": 3,
                "srcA": "dY",
                "srcB": "W",
                "dstC": "dX",
                "shapeA": [2, 2],
                "shapeB": [2, 2],
                "shapeC": [2, 2],
            },
        },
    }

    report = {}
    for row, (lean_name, py_name) in zip(rows, EXPECTED_KERNELS, strict=True):
        if row["label"] != lean_name:
            raise ValueError(f"unexpected label {row['label']!r}, expected {lean_name!r}")
        expected_dump = ast.dump(py_funcs[py_name], include_attributes=False)
        rendered_dump = _dump_single_func(row["rendered"], f"typed::{lean_name}")
        if rendered_dump != expected_dump:
            raise ValueError(
                f"typed round-trip AST mismatch for {lean_name} vs {py_name}:\n"
                f"rendered:\n{row['rendered']}\n"
            )
        struct = _extract_structure(row)
        if struct != expected_structures[lean_name]:
            raise ValueError(
                f"bound structure mismatch for {lean_name}:\n"
                f"actual:   {struct}\nexpected: {expected_structures[lean_name]}"
            )
        report[lean_name] = struct
    _verify_bound_negative_controls(rows, expected_structures)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run negative source mutation controls",
    )
    parser.add_argument(
        "--typed",
        action="store_true",
        help="run typed round trip, bound-structure, and live AST-compiler check (no exported TIR)",
    )
    args = parser.parse_args()

    check_source()
    if args.self_test:
        run_self_test()
    if args.typed:
        report = check_typed()
        print(
            "TileLang Linear backward typed round trip & AST-compiler check "
            f"(no exported TIR): PASS ({', '.join(report)})"
        )
    elif args.self_test:
        print("TileLang Linear backward source AST correspondence + 9 negative controls: PASS")
    else:
        print("TileLang Linear backward source AST correspondence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
