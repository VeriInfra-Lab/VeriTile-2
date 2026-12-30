#!/usr/bin/env python3
"""SHA-256 + AST source-correspondence and typed round-trip check for T04_local K5/K7/K8/K9 (#2587).

Modes:
- Default: verifies SHA-256 pins of `k5_ceil_div.py`, `k7_gather_index.py`, `k8_quant.py`, and
  `k9_dequant.py`, checks that all 11 `@tilelang.jit` functions disable fast math
  (`TL_ENABLE_FAST_MATH: False`), and verifies AST-for-AST equality against the 11
  `tilelang { ... }` quotations in `Kernels.lean`.
- `--self-test`: runs all default checks plus 10 targeted negative mutations (SHA-256 tamper,
  fast-math toggle, K5 off-by-one, K7 dropped `ROW_START`, K7 dropped `// TOPK`, K8 dropped
  `OutScale` row guard, K8 dropped `1.0 / 448.0`, K8 altered `448.0` constant, K9 wrong group,
  and K9 dropped scale).
- `--typed`: runs `lake env lean --run` over a temporary script importing
  `bench.tilelang.tutorials.T04_local.Kernels`, verifying typed AST round-trip and specialized
  `Program.bind` buffer signatures and fast-math flags.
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
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import transcribe_tilelang_roots as quotes

KERNELS_LEAN = HERE / "Kernels.lean"

SOURCE_PINS: dict[str, str] = {
    "k5_ceil_div.py": "a689145f460850405cf23bf1211d0e543a0d21024b15ab69eaabfab7209a08ca",
    "k7_gather_index.py": "dcaba612d3f972e6de0f5224e3a219d38d56d7ef5d0cef2c9c43c47e38806057",
    "k8_quant.py": "27ac6b3c1f364f53c15b906c7eb4f95a9eda2b527b725f9d0f1f7ff1494f8f34",
    "k9_dequant.py": "333d5475cdee4e962d2352dcb8ff7cd77b50441be148a8d3009d919502a0f1ad",
}

EXPECTED_KERNELS: tuple[tuple[str, str, str], ...] = (
    ("k5CeilDivKernel", "k5_ceil_div.py", "ceil_div_kernel"),
    ("k5CeilDivNegOffByOneKernel", "k5_ceil_div.py", "ceil_div_neg_off_by_one"),
    ("k7GatherIndexKernel", "k7_gather_index.py", "gather_index_kernel"),
    ("k7GatherIndexNegDropRowStartKernel", "k7_gather_index.py", "gather_index_neg_drop_row_start"),
    ("k7GatherIndexNegNoTopkDivKernel", "k7_gather_index.py", "gather_index_neg_no_topk_div"),
    ("k8QuantKernel", "k8_quant.py", "quant_kernel"),
    ("k8QuantNegDropScaleRowGuardKernel", "k8_quant.py", "quant_neg_drop_scale_row_guard"),
    ("k8QuantNegNoFp8MaxInvKernel", "k8_quant.py", "quant_neg_no_fp8_max_inv"),
    ("k9DequantKernel", "k9_dequant.py", "dequant_kernel"),
    ("k9DequantNegWrongGroupKernel", "k9_dequant.py", "dequant_neg_wrong_group"),
    ("k9DequantNegNoScaleKernel", "k9_dequant.py", "dequant_neg_no_scale"),
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_python_jit_functions(py_text: str, filename: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(py_text, filename=filename)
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
        raise ValueError(f"{func.name}: TL_ENABLE_FAST_MATH must be False, got {cfg!r}")


def check_source(
    py_texts: dict[str, str] | None = None,
    lean_text: str | None = None,
    *,
    verify_pins: bool = True,
) -> None:
    if py_texts is None:
        py_texts = {name: (HERE / name).read_text(encoding="utf-8") for name in SOURCE_PINS}
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8") if lean_text is None else lean_text

    if verify_pins:
        for fname, expected_sha in SOURCE_PINS.items():
            actual_sha = _sha256_text(py_texts[fname])
            if actual_sha != expected_sha:
                raise ValueError(
                    f"{fname}: SHA-256 mismatch (expected {expected_sha}, got {actual_sha})"
                )

    py_funcs_by_file: dict[str, dict[str, ast.FunctionDef]] = {}
    for fname in SOURCE_PINS:
        py_funcs_by_file[fname] = _extract_python_jit_functions(py_texts[fname], fname)
        expected_in_file = sorted(
            py_name for _, f, py_name in EXPECTED_KERNELS if f == fname
        )
        if sorted(py_funcs_by_file[fname]) != expected_in_file:
            raise ValueError(
                f"{fname}: JIT functions {sorted(py_funcs_by_file[fname])} differ from expected {expected_in_file}"
            )

    lean_quotes = _extract_lean_quotations(lean_text)
    expected_lean_names = sorted(lean_name for lean_name, _, _ in EXPECTED_KERNELS)
    if sorted(lean_quotes) != expected_lean_names:
        raise ValueError(
            f"Kernels.lean quotations {sorted(lean_quotes)} differ from expected {expected_lean_names}"
        )

    for lean_name, fname, py_name in EXPECTED_KERNELS:
        py_fn = py_funcs_by_file[fname][py_name]
        _check_fast_math_false(py_fn)
        expected_dump = ast.dump(py_fn, include_attributes=False)
        reconstructed = quotes.as_python(lean_quotes[lean_name])
        actual_dump = _dump_single_func(reconstructed, f"Kernels.lean::{lean_name}")
        if actual_dump != expected_dump:
            diff = "\n".join(
                difflib.unified_diff(
                    ast.unparse(py_fn).splitlines(),
                    reconstructed.splitlines(),
                    fromfile=f"{fname}::{py_name}",
                    tofile=f"Kernels.lean::{lean_name}",
                    lineterm="",
                )
            )
            raise ValueError(f"AST mismatch for {fname}::{py_name} vs {lean_name}:\n{diff}")


def run_self_test() -> None:
    py_texts = {name: (HERE / name).read_text(encoding="utf-8") for name in SOURCE_PINS}
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8")
    check_source(py_texts, lean_text, verify_pins=True)

    # 1. SHA-256 pin tamper (comment-only edit still caught when verify_pins=True).
    tampered = dict(py_texts)
    tampered["k5_ceil_div.py"] = py_texts["k5_ceil_div.py"] + "\n# tamper\n"
    try:
        check_source(tampered, lean_text, verify_pins=True)
    except ValueError:
        pass
    else:
        raise AssertionError("SHA-256 pin check accepted a tampered k5_ceil_div.py")

    # 2. AST mutations (checked with verify_pins=False so AST check itself must reject).
    mutations = [
        (
            "k5_ceil_div.py",
            "enable fast math in k5",
            "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})",
            "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})",
        ),
        (
            "k5_ceil_div.py",
            "k5 off-by-one drop - 1",
            "        Out[i] = (a + b - 1) // b",
            "        Out[i] = (a + b) // b",
        ),
        (
            "k7_gather_index.py",
            "k7 drop ROW_START subtraction",
            "                GatherIndex[s - ROW_START] = offset // TOPK",
            "                GatherIndex[s] = offset // TOPK",
        ),
        (
            "k7_gather_index.py",
            "k7 drop // TOPK division",
            "                GatherIndex[s - ROW_START] = offset // TOPK",
            "                GatherIndex[s - ROW_START] = offset",
        ),
        (
            "k8_quant.py",
            "k8 drop OutScale row guard",
            "        if row < M:\n            OutScale[row, g] = scale",
            "        OutScale[row, g] = scale",
        ),
        (
            "k8_quant.py",
            "k8 drop FP8_MAX_INV factor",
            "        scale = absmax_frag[0] * (1.0 / 448.0)",
            "        scale = absmax_frag[0]",
        ),
        (
            "k8_quant.py",
            "k8 alter 448.0 constant",
            "        scale = absmax_frag[0] * (1.0 / 448.0)",
            "        scale = absmax_frag[0] * (1.0 / 240.0)",
        ),
        (
            "k9_dequant.py",
            "k9 wrong scale group index 0",
            "        scale = Scales[m, n // FP8_GSIZE]",
            "        scale = Scales[m, 0]",
        ),
        (
            "k8_quant.py",
            "k8 drop OutScale row guard",
            "        if row < M:\n            OutScale[row, g] = scale",
            "        OutScale[row, g] = scale",
        ),
        (
            "k8_quant.py",
            "k8 drop FP8_MAX_INV factor",
            "        scale = absmax_frag[0] * (1.0 / 448.0)",
            "        scale = absmax_frag[0]",
        ),
        (
            "k8_quant.py",
            "k8 alter 448.0 constant",
            "        scale = absmax_frag[0] * (1.0 / 448.0)",
            "        scale = absmax_frag[0] * (1.0 / 240.0)",
        ),
        (
            "k9_dequant.py",
            "k9 drop scale factor",
            "        Out[m, n] = val * scale",
            "        Out[m, n] = val",
        ),
    ]
    for fname, label, old, new in mutations:
        if old not in py_texts[fname]:
            raise AssertionError(f"self-test pattern missing for {label!r}: {old!r}")
        mutated = dict(py_texts)
        mutated[fname] = py_texts[fname].replace(old, new, 1)
        try:
            check_source(mutated, lean_text, verify_pins=False)
        except ValueError:
            continue
        raise AssertionError(f"negative control accepted by check_source: {label}")


TYPED_DRIVER = r"""
import bench.tilelang.tutorials.T04_local.Kernels
import VeriTile.TileLang.DSL.Params
import Lean.Data.Json

open Lean VeriTile.TileLang
open VeriTile.Bench.TileLang.Tutorials.T04Local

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
      return Json.mkObj [
        ("label", toJson label),
        ("rendered", toJson (renderProgram p)),
        ("accepted", toJson bp.accepted),
        ("fastMath", toJson bp.fastMath),
        ("signature", toJson sig)
      ]

def main : IO Unit := do
  let rows ← #[
    inspectBound "k5CeilDivKernel" k5CeilDivKernel [(`N, .integer 8)],
    inspectBound "k5CeilDivNegOffByOneKernel" k5CeilDivNegOffByOneKernel [(`N, .integer 8)],
    inspectBound "k7GatherIndexKernel" k7GatherIndexKernel
      [(`TOTAL, .integer 6), (`TOPK, .integer 2), (`ROW_START, .integer 2), (`ROW_END, .integer 5), (`OUT_LEN, .integer 3)],
    inspectBound "k7GatherIndexNegDropRowStartKernel" k7GatherIndexNegDropRowStartKernel
      [(`TOTAL, .integer 6), (`TOPK, .integer 2), (`ROW_START, .integer 2), (`ROW_END, .integer 5), (`OUT_LEN, .integer 3)],
    inspectBound "k7GatherIndexNegNoTopkDivKernel" k7GatherIndexNegNoTopkDivKernel
      [(`TOTAL, .integer 6), (`TOPK, .integer 2), (`ROW_START, .integer 2), (`ROW_END, .integer 5), (`OUT_LEN, .integer 3)],
    inspectBound "k8QuantKernel" k8QuantKernel
      [(`M, .integer 2), (`N, .integer 4), (`NUM_GROUPS, .integer 2), (`FP8_GSIZE, .integer 2), (`GRID_M, .integer 3), (`SCALE_ROWS, .integer 3)],
    inspectBound "k8QuantNegDropScaleRowGuardKernel" k8QuantNegDropScaleRowGuardKernel
      [(`M, .integer 2), (`N, .integer 4), (`NUM_GROUPS, .integer 2), (`FP8_GSIZE, .integer 2), (`GRID_M, .integer 3), (`SCALE_ROWS, .integer 3)],
    inspectBound "k8QuantNegNoFp8MaxInvKernel" k8QuantNegNoFp8MaxInvKernel
      [(`M, .integer 2), (`N, .integer 4), (`NUM_GROUPS, .integer 2), (`FP8_GSIZE, .integer 2), (`GRID_M, .integer 3), (`SCALE_ROWS, .integer 3)],
    inspectBound "k9DequantKernel" k9DequantKernel
      [(`M, .integer 2), (`N, .integer 4), (`NUM_GROUPS, .integer 2), (`FP8_GSIZE, .integer 2)],
    inspectBound "k9DequantNegWrongGroupKernel" k9DequantNegWrongGroupKernel
      [(`M, .integer 2), (`N, .integer 4), (`NUM_GROUPS, .integer 2), (`FP8_GSIZE, .integer 2)],
    inspectBound "k9DequantNegNoScaleKernel" k9DequantNegNoScaleKernel
      [(`M, .integer 2), (`N, .integer 4), (`NUM_GROUPS, .integer 2), (`FP8_GSIZE, .integer 2)]
  ].mapM id
  IO.println (Json.arr rows).compress
"""


def check_typed() -> dict:
    py_funcs_by_file = {
        fname: _extract_python_jit_functions((HERE / fname).read_text(encoding="utf-8"), fname)
        for fname in SOURCE_PINS
    }
    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckT04LocalTyped.lean"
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
    report = {}
    for row, (lean_name, fname, py_name) in zip(rows, EXPECTED_KERNELS, strict=True):
        if row["label"] != lean_name:
            raise ValueError(f"unexpected label {row['label']!r}, expected {lean_name!r}")
        if row["accepted"] is not True or row["fastMath"] is not False:
            raise ValueError(f"{lean_name}: expected accepted=True and fastMath=False")
        expected_dump = ast.dump(py_funcs_by_file[fname][py_name], include_attributes=False)
        rendered_dump = _dump_single_func(row["rendered"], f"typed::{lean_name}")
        if rendered_dump != expected_dump:
            raise ValueError(f"typed round-trip AST mismatch for {lean_name} vs {fname}::{py_name}")
        report[lean_name] = row["signature"]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run correspondence + negative-mutation self-tests.")
    parser.add_argument("--typed", action="store_true", help="Also run Lean typed AST round-trip check.")
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
    else:
        check_source()
    if args.typed:
        check_typed()
    print(f"OK: T04_local correspondence verified ({len(EXPECTED_KERNELS)} kernels across {len(SOURCE_PINS)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
