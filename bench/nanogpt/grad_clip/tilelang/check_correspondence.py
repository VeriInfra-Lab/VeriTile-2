#!/usr/bin/env python3
"""Source AST check plus typed round trip and bound-structure check (hand-written
expectation; no exported TIR) for TileLang L2 gradient clipping
(`bench/nanogpt/grad_clip/tilelang`, #219).

Note: this script does NOT run exported-TIR correspondence
(`scripts/tilelang/tir_correspondence.py` against TVM TIR exported from the TileLang
frontend); its `--typed` mode performs a typed round trip of the elaborated Lean
`Program` values back to Python AST and checks the bound/expanded structures,
`signature`, `allocations`, `tileOps`, and `loops` against a hand-written expected
dictionary (no exported TVM TIR fixture exists on this host).

Modes:
- Default (pure Python, Class A gate):
  1. Parses `kernels.py` with CPython `ast.parse` and verifies all three
     `@tilelang.jit` functions (`reduce_tile`, `coefficient`, `scale`) have
     `TL_ENABLE_FAST_MATH: False`.
  2. Extracts the `tilelang { ... }` quotations (`reduceTileKernel`,
     `coefficientKernel`, `scaleKernel`) from `Kernels.lean`, reconstructs Python
     via `scripts.transcribe_tilelang_roots.as_python`, and asserts exact CPython
     `ast.dump` equality with `kernels.py`.
- `--self-test` (pure Python, Class A gate):
  Runs all checks above plus 7 targeted negative AST mutations (fast-math enabled,
  dropped `T.min(1.0, ...)` clamp, wrong epsilon `1.0e-5`, dropped squaring in
  `reduce_tile`, dropped `T.clear(tile)`, wrong `T.reduce_sum` axis, dropped
  `Coeff[0]` multiplier in `scale`) and verifies every mutation fails.
- `--typed` (Lean reader, Class B gate, after `lake build NanoGPTGradClip`):
  Runs `lake env lean --run` over a temporary driver importing
  `bench.nanogpt.grad_clip.tilelang.Kernels` and `VeriTile.TileLang.DSL.Params`:
  1. Reconstructs Python directly from the elaborated Lean `Program` values
     (`reduceTileKernel`, `coefficientKernel`, `scaleKernel`) — independently of
     quotation text — and asserts exact CPython `ast.dump` equality against
     `kernels.py`.
  2. Binds `reduce_tile` (both `SQUARE=True` and `SQUARE=False`) and `scale` via
     `Program.bind`, expands `reduce_tile` via `Program.expand`, and checks
     `accepted = true`, `fastMath = some false`, `signature`, `allocations`,
     `tileOps`, `loops`, and `coefficient` launch/body structure against a
     hand-written expected structure dictionary (no exported TIR).
  3. Verifies negative mutations of the bound structure are rejected.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import transcribe_tilelang_roots as quotes

KERNELS_PY = HERE / "kernels.py"
KERNELS_LEAN = HERE / "Kernels.lean"
EXPECTED_KERNELS = (
    ("reduceTileKernel", "reduce_tile"),
    ("coefficientKernel", "coefficient"),
    ("scaleKernel", "scale"),
)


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
            found[node.name] = node
    return found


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


def check_source(py_text: str | None = None, lean_text: str | None = None) -> None:
    py_text = KERNELS_PY.read_text(encoding="utf-8") if py_text is None else py_text
    lean_text = (
        KERNELS_LEAN.read_text(encoding="utf-8") if lean_text is None else lean_text
    )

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
        reconstructed = quotes.as_python(lean_quotes[lean_name])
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


def run_self_test() -> None:
    py_text = KERNELS_PY.read_text(encoding="utf-8")
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8")
    check_source(py_text, lean_text)

    mutations = [
        (
            "enable fast math in reduce_tile",
            "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})",
            "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})",
        ),
        (
            "drop T.min(1.0, ...) clamp in coefficient",
            "coeff = T.min(1.0, MaxNorm[0] / (norm + 1.0e-6))",
            "coeff = MaxNorm[0] / (norm + 1.0e-6)",
        ),
        (
            "wrong epsilon 1.0e-5 in coefficient",
            "coeff = T.min(1.0, MaxNorm[0] / (norm + 1.0e-6))",
            "coeff = T.min(1.0, MaxNorm[0] / (norm + 1.0e-5))",
        ),
        (
            "drop squaring in reduce_tile",
            "tile[i] = X[pid * BLOCK + i] * X[pid * BLOCK + i]",
            "tile[i] = X[pid * BLOCK + i]",
        ),
        (
            "drop T.clear(tile) in reduce_tile",
            "            T.clear(tile)\n",
            "",
        ),
        (
            "wrong T.reduce_sum dim in reduce_tile",
            "T.reduce_sum(tile, acc, dim=0)",
            "T.reduce_sum(tile, acc, dim=1)",
        ),
        (
            "drop Coeff[0] multiplier in scale",
            "Grad[pid * BLOCK + i] = Coeff[0] * Grad[pid * BLOCK + i]",
            "Grad[pid * BLOCK + i] = Grad[pid * BLOCK + i]",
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
import bench.nanogpt.grad_clip.tilelang.Kernels
import VeriTile.TileLang.DSL.Params
import Lean.Data.Json

open Lean VeriTile.TileLang
open VeriTile.Bench.NanoGPT.GradClip.TileLang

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
  | .fragment shape dtype =>
    Json.mkObj [
      ("name", toJson a.name.toString),
      ("space", toJson "fragment"),
      ("shape", toJson (renderVal shape)),
      ("dtype", toJson (renderVal dtype))
    ]
  | .shared shape dtype =>
    Json.mkObj [
      ("name", toJson a.name.toString),
      ("space", toJson "shared"),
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
  let sched := match l.schedule with
    | .parallel => "parallel"
    | .serial => "serial"
    | .vectorized => "vectorized"
    | .pipelined _ => "pipelined"
    | .persistent _ _ _ => "persistent"
  Json.mkObj [
    ("schedule", toJson sched),
    ("ranges", toJson (l.ranges.map fun r =>
      Json.mkObj [
        ("binder", toJson r.binder.toString),
        ("start", toJson (renderVal r.start)),
        ("stop", toJson (renderVal r.stop)),
        ("step", toJson (renderVal r.step))
      ]))
  ]

private def inspectReduce (label : String) (sq : Bool) : IO Json := do
  let env : List (Lean.Name × Value) := [
    (`N, .integer 5), (`BLOCK, .integer 4), (`BASE, .integer 0),
    (`NUM_BLOCKS, .integer 2), (`OUT_LEN, .integer 2), (`SQUARE, .boolean sq)
  ]
  match reduceTileKernel.bind env with
  | .error msg => throw (IO.userError s!"{label}: bind failed: {msg}")
  | .ok bp =>
    match bp.expand with
    | .error msg => throw (IO.userError s!"{label}: expand failed: {msg}")
    | .ok ep =>
      match ep.signature, ep.allocations, ep.tileOps, ep.loops with
      | .ok sig, .ok allocs, .ok tops, .ok lps =>
        return Json.mkObj [
          ("label", toJson label),
          ("rendered", toJson (renderProgram reduceTileKernel)),
          ("accepted", toJson ep.accepted),
          ("fastMath", toJson ep.fastMath),
          ("signature", toJson sig),
          ("allocations", toJson (allocs.map renderAlloc)),
          ("tileOps", toJson (tops.map renderTileOp)),
          ("loops", toJson (lps.map renderLoop)),
          ("definition", toJson ep.definition)
        ]
      | .error m, _, _, _ => throw (IO.userError s!"{label}: signature: {m}")
      | _, .error m, _, _ => throw (IO.userError s!"{label}: allocations: {m}")
      | _, _, .error m, _ => throw (IO.userError s!"{label}: tileOps: {m}")
      | _, _, _, .error m => throw (IO.userError s!"{label}: loops: {m}")

private def inspectCoefficient : IO Json := do
  match coefficientKernel.signature, coefficientKernel.tileOps, coefficientKernel.loops with
  | .ok sig, .ok tops, .ok lps =>
    return Json.mkObj [
      ("label", toJson "coefficientKernel"),
      ("rendered", toJson (renderProgram coefficientKernel)),
      ("accepted", toJson coefficientKernel.accepted),
      ("fastMath", toJson coefficientKernel.fastMath),
      ("signature", toJson sig),
      ("tileOps", toJson (tops.map renderTileOp)),
      ("loops", toJson (lps.map renderLoop)),
      ("definition", toJson coefficientKernel.definition)
    ]
  | .error m, _, _ => throw (IO.userError s!"coefficientKernel: signature: {m}")
  | _, .error m, _ => throw (IO.userError s!"coefficientKernel: tileOps: {m}")
  | _, _, .error m => throw (IO.userError s!"coefficientKernel: loops: {m}")

private def inspectScale : IO Json := do
  let env : List (Lean.Name × Value) := [
    (`N, .integer 5), (`BLOCK, .integer 4), (`NUM_BLOCKS, .integer 2)
  ]
  match scaleKernel.bind env with
  | .error msg => throw (IO.userError s!"scaleKernel: bind failed: {msg}")
  | .ok bp =>
    match bp.signature, bp.allocations, bp.tileOps, bp.loops with
    | .ok sig, .ok allocs, .ok tops, .ok lps =>
      return Json.mkObj [
        ("label", toJson "scaleKernel"),
        ("rendered", toJson (renderProgram scaleKernel)),
        ("accepted", toJson bp.accepted),
        ("fastMath", toJson bp.fastMath),
        ("signature", toJson sig),
        ("allocations", toJson (allocs.map renderAlloc)),
        ("tileOps", toJson (tops.map renderTileOp)),
        ("loops", toJson (lps.map renderLoop)),
        ("definition", toJson bp.definition)
      ]
    | .error m, _, _, _ => throw (IO.userError s!"scaleKernel: signature: {m}")
    | _, .error m, _, _ => throw (IO.userError s!"scaleKernel: allocations: {m}")
    | _, _, .error m, _ => throw (IO.userError s!"scaleKernel: tileOps: {m}")
    | _, _, _, .error m => throw (IO.userError s!"scaleKernel: loops: {m}")

def main : IO Unit := do
  let rSq ← inspectReduce "reduceTileKernel_square" true
  let rNoSq ← inspectReduce "reduceTileKernel_nosquare" false
  let coeff ← inspectCoefficient
  let sc ← inspectScale
  IO.println (Json.arr #[rSq, rNoSq, coeff, sc]).compress
"""


def _extract_buffers(sig: dict) -> dict[str, list]:
    buffers: dict[str, list] = {}
    for tensor in sig["params"] + sig["created"]:
        shape = [d["static"]["n"] for d in tensor["shape"]]
        buffers[tensor["name"]] = ["global", tensor["dtype"], shape]
    return buffers


def _extract_structure(entry: dict) -> dict:
    if entry["accepted"] is not True:
        raise ValueError(f"{entry['label']}: bound program is not accepted")
    if entry["fastMath"] is not False:
        raise ValueError(
            f"{entry['label']}: fastMath is not false: {entry['fastMath']!r}"
        )
    buffers = _extract_buffers(entry["signature"])
    defn = entry["definition"]
    if "direct" in defn:
        proc = defn["direct"]["function"]
        launch: dict[str, object] = {}
        body_targets: list[str] = []
        returned: str | None = None
        for stmt in proc["body"]:
            [(kind, data)] = stmt.items()
            if kind == "ret":
                returned = data["value"]["ident"]["id"]
            elif kind == "kernel":
                pos_args = [a["pos"]["value"] for a in data["grid"] if "pos" in a]
                kw_args = {
                    a["keyword"]["key"]: a["keyword"]["value"]
                    for a in data["grid"]
                    if "keyword" in a
                }
                launch["blockIdx.x"] = pos_args[0]["integer"]["n"]
                launch["threadIdx.x"] = kw_args["threads"]["integer"]["n"]
                launch["binders"] = data["binders"]
                for s in data["body"]:
                    [(sk, sd)] = s.items()
                    if sk != "assign":
                        raise ValueError(f"{entry['label']}: unexpected stmt {sk}")
                    dst = sd["dst"]
                    if "variable" in dst:
                        body_targets.append(f"var:{dst['variable']['id']}")
                    elif "index" in dst:
                        body_targets.append(f"store:{dst['index']['buffer']}")
                    else:
                        raise ValueError(f"{entry['label']}: unexpected assign {dst}")
        return {
            "kind": "direct",
            "buffers": buffers,
            "launch": launch,
            "body_targets": body_targets,
            "returned": returned,
            "tileOps": entry["tileOps"],
            "loops": entry["loops"],
        }
    elif "factory" in defn:
        prim = defn["factory"]["primFunc"]
        kstmt = prim["body"][0]["kernel"]
        pos_args = [a["pos"]["value"] for a in kstmt["grid"] if "pos" in a]
        kw_args = {
            a["keyword"]["key"]: a["keyword"]["value"]
            for a in kstmt["grid"]
            if "keyword" in a
        }
        allocs = [
            [a["name"], a["space"], a["dtype"], a["shape"]]
            for a in entry["allocations"]
        ]
        # Check that expand removed the static `if SQUARE:` branch inside `T.Parallel`.
        loop_stmt = next(s["loop"] for s in kstmt["body"] if "loop" in s)
        guard_branch = loop_stmt["body"][0]["branch"]
        inner_stmts = guard_branch["yes"]
        inner_assign_kind = "other"
        if len(inner_stmts) == 1 and "assign" in inner_stmts[0]:
            rhs = inner_stmts[0]["assign"]["value"]
            if "binary" in rhs and rhs["binary"]["op"] == "mul":
                inner_assign_kind = "mul"
            elif "index" in rhs:
                inner_assign_kind = "index"
        return {
            "kind": "factory",
            "buffers": buffers,
            "launch": {
                "blockIdx.x": pos_args[0]["integer"]["n"],
                "threadIdx.x": kw_args["threads"]["integer"]["n"],
                "binders": kstmt["binders"],
            },
            "allocations": allocs,
            "tileOps": entry["tileOps"],
            "loops": entry["loops"],
            "inner_assign_kind": inner_assign_kind,
        }
    raise ValueError(f"{entry['label']}: unknown definition kind {defn.keys()}")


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

    coeff_struct = _extract_structure(rows[2])
    dropped_coeff = dict(
        coeff_struct,
        body_targets=[t for t in coeff_struct["body_targets"] if t != "var:coeff"],
    )
    if dropped_coeff == expected_structures["coefficientKernel"]:
        raise AssertionError("negative control accepted: dropped var:coeff")

    red_struct = _extract_structure(rows[0])
    dropped_clear = dict(red_struct, tileOps=red_struct["tileOps"][1:])
    if dropped_clear == expected_structures["reduceTileKernel_square"]:
        raise AssertionError("negative control accepted: dropped clear tileOp")


def check_typed() -> dict:
    py_funcs = _extract_python_jit_functions(KERNELS_PY.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckGradClipTyped.lean"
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

    expected_tile_ops = [
        {
            "contract": "T.clear",
            "operands": [{"param": "buffer", "value": "tile"}],
        },
        {
            "contract": "T.reduce_sum",
            "operands": [
                {"param": "buffer", "value": "tile"},
                {"param": "out", "value": "acc"},
                {"param": "dim", "value": "0"},
                {"param": "clear", "value": None},
            ],
        },
        {
            "contract": "T.copy",
            "operands": [
                {"param": "src", "value": "acc"},
                {"param": "dst", "value": "Partial[(0 + pid):((0 + pid) + 1)]"},
            ],
        },
    ]
    expected_loop = [
        {
            "schedule": "parallel",
            "ranges": [{"binder": "i", "start": "0", "stop": "4", "step": "1"}],
        }
    ]
    expected_structures = {
        "reduceTileKernel_square": {
            "kind": "factory",
            "buffers": {
                "X": ["global", "float32", [5]],
                "Partial": ["global", "float32", [2]],
            },
            "launch": {"blockIdx.x": 2, "threadIdx.x": 128, "binders": ["pid"]},
            "allocations": [
                ["tile", "fragment", "T.float32", "[4]"],
                ["acc", "fragment", "T.float32", "[1]"],
            ],
            "tileOps": expected_tile_ops,
            "loops": expected_loop,
            "inner_assign_kind": "mul",
        },
        "reduceTileKernel_nosquare": {
            "kind": "factory",
            "buffers": {
                "X": ["global", "float32", [5]],
                "Partial": ["global", "float32", [2]],
            },
            "launch": {"blockIdx.x": 2, "threadIdx.x": 128, "binders": ["pid"]},
            "allocations": [
                ["tile", "fragment", "T.float32", "[4]"],
                ["acc", "fragment", "T.float32", "[1]"],
            ],
            "tileOps": expected_tile_ops,
            "loops": expected_loop,
            "inner_assign_kind": "index",
        },
        "coefficientKernel": {
            "kind": "direct",
            "buffers": {
                "Total": ["global", "float32", [1]],
                "MaxNorm": ["global", "float32", [1]],
                "Norm": ["global", "float32", [1]],
                "Coeff": ["global", "float32", [1]],
            },
            "launch": {"blockIdx.x": 1, "threadIdx.x": 1, "binders": ["pid"]},
            "body_targets": ["var:norm", "var:coeff", "store:Norm", "store:Coeff"],
            "returned": "Coeff",
            "tileOps": [],
            "loops": [],
        },
        "scaleKernel": {
            "kind": "factory",
            "buffers": {
                "Grad": ["global", "float32", [5]],
                "Coeff": ["global", "float32", [1]],
            },
            "launch": {"blockIdx.x": 2, "threadIdx.x": 128, "binders": ["pid"]},
            "allocations": [],
            "tileOps": [],
            "loops": expected_loop,
            "inner_assign_kind": "mul",
        },
    }

    py_for_label = {
        "reduceTileKernel_square": "reduce_tile",
        "reduceTileKernel_nosquare": "reduce_tile",
        "coefficientKernel": "coefficient",
        "scaleKernel": "scale",
    }

    report = {}
    for row in rows:
        label = row["label"]
        py_name = py_for_label[label]
        expected_dump = ast.dump(py_funcs[py_name], include_attributes=False)
        rendered_dump = _dump_single_func(row["rendered"], f"typed::{label}")
        if rendered_dump != expected_dump:
            raise ValueError(
                f"typed round-trip AST mismatch for {label} vs {py_name}:\n"
                f"rendered:\n{row['rendered']}\n"
            )
        struct = _extract_structure(row)
        if struct != expected_structures[label]:
            raise ValueError(
                f"bound structure mismatch for {label}:\n"
                f"actual:   {struct}\nexpected: {expected_structures[label]}"
            )
        report[label] = struct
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
        help="run typed round trip and bound/expanded structure check (hand-written expectation; no exported TIR)",
    )
    args = parser.parse_args()

    check_source()
    if args.self_test:
        run_self_test()
    if args.typed:
        report = check_typed()
        print(
            "TileLang grad_clip typed round trip & bound/expanded/tileOps check "
            "(hand-written expectation; no exported TIR): PASS "
            f"({', '.join(report)})"
        )
    elif args.self_test:
        print("TileLang grad_clip source AST correspondence + 7 negative controls: PASS")
    else:
        print("TileLang grad_clip source AST correspondence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
