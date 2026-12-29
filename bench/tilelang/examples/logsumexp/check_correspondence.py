#!/usr/bin/env python3
"""Source AST check plus typed round trip and bound-structure check for the
K-L.5 TileLang StableLogSumExp example (`bench/tilelang/examples/logsumexp`, #232).

Note: this script does NOT run exported-TIR correspondence against TVM TIR;
its `--typed` mode performs a typed round trip of every elaborated Lean
`Program` back to Python AST and checks the specialized `Program.bind`
structures (signature, allocations, A3.6 `tileOps`, loop forms, body)
against hand-written expected dictionaries.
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
    ("directLogSumExpKernel", "direct_logsumexp"),
    ("stableLogSumExpKernel", "stable_logsumexp"),
    ("guardedLogSumExpKernel", "guarded_logsumexp"),
    ("logSumExpMissingMaxKernel", "logsumexp_missing_max"),
    ("logSumExpWrongReduceKernel", "logsumexp_wrong_reduce"),
)
LEAN_ONLY_QUOTES = ("stableLogSumExpFastMathKernel",)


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
        raise ValueError(f"{label}: expected a single FunctionDef, got {len(mod.body)} statements")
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
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8") if lean_text is None else lean_text

    py_funcs = _extract_python_jit_functions(py_text)
    expected_py_names = [py_name for _, py_name in EXPECTED_KERNELS]
    if sorted(py_funcs) != sorted(expected_py_names):
        raise ValueError(
            f"kernels.py JIT functions {sorted(py_funcs)} differ from expected {sorted(expected_py_names)}"
        )

    lean_quotes = _extract_lean_quotations(lean_text)
    expected_lean_names = [lean_name for lean_name, _ in EXPECTED_KERNELS] + list(LEAN_ONLY_QUOTES)
    if sorted(lean_quotes) != sorted(expected_lean_names):
        raise ValueError(
            f"Kernels.lean quotations {sorted(lean_quotes)} differ from expected {sorted(expected_lean_names)}"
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
            "enable fast math in direct_logsumexp",
            "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})",
            "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})",
        ),
        (
            "stable_logsumexp drop max shift in T.exp2",
            "e_f[j] = T.exp2((x_f[j] - m_f[0]) * Consts[0])",
            "e_f[j] = T.exp2(x_f[j] * Consts[0])",
        ),
        (
            "stable_logsumexp drop + m_f[0] on store",
            "Y[row] = m_f[0] + T.log2(s_f[0]) * Consts[1]",
            "Y[row] = T.log2(s_f[0]) * Consts[1]",
        ),
        (
            "stable_logsumexp wrong reduction op",
            "        T.reduce_sum(e_f, s_f, dim=-1, clear=True)\n        Y[row] = m_f[0] + T.log2(s_f[0]) * Consts[1]",
            "        T.reduce_max(e_f, s_f, dim=-1, clear=True)\n        Y[row] = m_f[0] + T.log2(s_f[0]) * Consts[1]",
        ),
        (
            "guarded_logsumexp corrupt keep upper bound 2.0 -> 4.0",
            "keep = T.if_then_else(p >= 0.5, p <= 2.0, False)",
            "keep = T.if_then_else(p >= 0.5, p <= 4.0, False)",
        ),
        (
            "guarded_logsumexp drop fallback branch",
            "log_em = T.if_then_else(simplify, split_m, fallback)",
            "log_em = split_m",
        ),
        (
            "direct_logsumexp wrong output dtype float32 instead of bfloat16",
            "Y = T.empty([M], T.bfloat16)",
            "Y = T.empty([M], T.float32)",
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
import bench.tilelang.examples.logsumexp.Kernels
import VeriTile.TileLang.DSL.Params
import Lean.Data.Json

open Lean VeriTile.TileLang
open VeriTile.Bench.TileLang.Examples.LogSumExp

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

private def inspectBound (label : String) (p : Program) (args : Bindings) : IO Json := do
  match p.bind args with
  | .error msg => throw (IO.userError s!"{label}: bind failed: {msg}")
  | .ok bp =>
    match bp.signature with
    | .error msg => throw (IO.userError s!"{label}: signature failed: {msg}")
    | .ok sig =>
      match bp.tileOps with
      | .error msg => throw (IO.userError s!"{label}: tileOps failed: {msg}")
      | .ok tops =>
        match bp.allocations with
        | .error msg => throw (IO.userError s!"{label}: allocations failed: {msg}")
        | .ok allocs =>
          return Json.mkObj [
            ("label", toJson label),
            ("rendered", toJson (renderProgram p)),
            ("accepted", toJson bp.accepted),
            ("fastMath", toJson bp.fastMath),
            ("signature", toJson sig),
            ("tileOps", toJson (tops.map fun t => t.contract.toString)),
            ("allocations", toJson (allocs.map fun a => a.name.toString)),
            ("definition", toJson bp.definition)
          ]

def main : IO Unit := do
  let rows ← #[
    inspectBound "directLogSumExpKernel" directLogSumExpKernel [(`M, .integer 2), (`N, .integer 3)],
    inspectBound "stableLogSumExpKernel" stableLogSumExpKernel [(`M, .integer 2), (`N, .integer 3)],
    inspectBound "guardedLogSumExpKernel" guardedLogSumExpKernel [(`M, .integer 2), (`N, .integer 3)],
    inspectBound "logSumExpMissingMaxKernel" logSumExpMissingMaxKernel [(`M, .integer 2), (`N, .integer 3)],
    inspectBound "logSumExpWrongReduceKernel" logSumExpWrongReduceKernel [(`M, .integer 2), (`N, .integer 3)]
  ].mapM id
  IO.println (Json.arr rows).compress
"""


def _extract_bound_structure(entry: dict) -> dict:
    if entry["accepted"] is not True:
        raise ValueError(f"{entry['label']}: bound program is not accepted")
    if entry["fastMath"] is not False:
        raise ValueError(f"{entry['label']}: fastMath is not false: {entry['fastMath']!r}")
    sig = entry["signature"]
    proc = entry["definition"]["direct"]["function"]
    buffers: dict[str, list] = {}
    returned: str | None = None
    for tensor in sig["params"] + sig["created"]:
        shape = [d["static"]["n"] for d in tensor["shape"]]
        buffers[tensor["name"]] = ["global", tensor["dtype"], shape]
    for stmt in proc["body"]:
        [(kind, data)] = stmt.items()
        if kind == "ret":
            returned = data["value"]["ident"]["id"]
    return {
        "buffers": buffers,
        "tileOps": entry["tileOps"],
        "allocations": entry["allocations"],
        "returned": returned,
    }


def check_typed() -> dict:
    py_funcs = _extract_python_jit_functions(KERNELS_PY.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckLogSumExpTyped.lean"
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
    if len(rows) != len(EXPECTED_KERNELS):
        raise ValueError(f"expected {len(EXPECTED_KERNELS)} kernel records, got {len(rows)}")

    common_buffers = {
        "X": ["global", "float32", [2, 3]],
        "Consts": ["global", "float32", [2]],
        "Y": ["global", "bfloat16", [2]],
    }
    expected_structures = {
        "directLogSumExpKernel": {
            "buffers": common_buffers,
            "tileOps": ["T.copy", "T.reduce_sum"],
            "allocations": ["x_f", "e_f", "s_f"],
            "returned": "Y",
        },
        "stableLogSumExpKernel": {
            "buffers": common_buffers,
            "tileOps": ["T.copy", "T.reduce_max", "T.reduce_sum"],
            "allocations": ["x_f", "e_f", "m_f", "s_f"],
            "returned": "Y",
        },
        "guardedLogSumExpKernel": {
            "buffers": common_buffers,
            "tileOps": ["T.copy", "T.reduce_max", "T.reduce_sum"],
            "allocations": ["x_f", "e_f", "m_f", "s_f"],
            "returned": "Y",
        },
        "logSumExpMissingMaxKernel": {
            "buffers": common_buffers,
            "tileOps": ["T.copy", "T.reduce_max", "T.reduce_sum"],
            "allocations": ["x_f", "e_f", "m_f", "s_f"],
            "returned": "Y",
        },
        "logSumExpWrongReduceKernel": {
            "buffers": common_buffers,
            "tileOps": ["T.copy", "T.reduce_max", "T.reduce_max"],
            "allocations": ["x_f", "e_f", "m_f", "s_f"],
            "returned": "Y",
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
        struct = _extract_bound_structure(row)
        if struct != expected_structures[lean_name]:
            raise ValueError(
                f"bound structure mismatch for {lean_name}:\n"
                f"actual:   {struct}\nexpected: {expected_structures[lean_name]}"
            )
        report[lean_name] = struct

    # Bound negative controls
    bad_fastmath = json.loads(json.dumps(rows[1]))
    bad_fastmath["fastMath"] = True
    try:
        _extract_bound_structure(bad_fastmath)
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: fastMath=True")

    bad_tileops = dict(report["stableLogSumExpKernel"], tileOps=["T.copy", "T.reduce_max", "T.reduce_max"])
    if bad_tileops == expected_structures["stableLogSumExpKernel"]:
        raise AssertionError("negative control accepted: wrong reduce op")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run negative source mutation controls")
    parser.add_argument(
        "--typed",
        action="store_true",
        help="run typed round trip and bound-structure check (hand-written expectation; no exported TIR)",
    )
    args = parser.parse_args()

    check_source()
    if args.self_test:
        run_self_test()
    if args.typed:
        report = check_typed()
        print(
            "TileLang logsumexp typed round trip & bound-structure check: PASS "
            f"({len(report)} kernels)"
        )
    elif args.self_test:
        print("TileLang logsumexp source AST correspondence + 7 negative controls: PASS")
    else:
        print("TileLang logsumexp source AST correspondence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
