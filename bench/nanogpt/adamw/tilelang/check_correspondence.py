#!/usr/bin/env python3
"""Source AST check plus typed round trip and bound-structure check (hand-written
expectation; no exported TIR) for TileLang grouped AdamW and coupled-L2 negative
control (`bench/nanogpt/adamw/tilelang`, #217).

Note: this script does NOT run exported-TIR correspondence
(`scripts/tilelang/tir_correspondence.py` against TVM TIR exported from the TileLang
frontend); its `--typed` mode performs a typed round trip of the elaborated Lean
`Program` back to Python AST and checks the bound `N = 37` structure against a
hand-written expected dictionary.

Modes:
- Default (pure Python, Class A gate):
  1. Parses `kernels.py` with CPython `ast.parse` and verifies both `@tilelang.jit`
     functions (`adamw_step`, `adamw_coupled_l2_step`) have `TL_ENABLE_FAST_MATH: False`.
  2. Extracts the `tilelang { ... }` quotations (`adamwKernel`, `coupledL2Kernel`)
     from `Kernels.lean`, reconstructs Python via `scripts.transcribe_tilelang_roots.as_python`,
     and asserts exact CPython `ast.dump` equality with `kernels.py`.
- `--self-test` (pure Python, Class A gate):
  Runs all checks above plus 6 targeted negative mutations (fast-math enabled,
  replacing decoupled weight decay with coupled L2 in `adamw_step`, dropping
  decoupled decay term, wrong square-root exponent, swapped bias-correction
  `Cfg[4]`/`Cfg[5]` index, wrong moment-weight literal) and verifies every
  mutation fails.
- `--typed` (Lean reader, Class B gate, after `lake build NanoGPTAdamW`):
  Runs `lake env lean --run` over a temporary script importing
  `bench.nanogpt.adamw.tilelang.Kernels` and `VeriTile.TileLang.DSL.Params`:
  1. Reconstructs Python directly from the elaborated Lean `Program` values
     (`adamwKernel`, `coupledL2Kernel`) — independently of quotation text — and
     asserts exact CPython `ast.dump` equality against `kernels.py`.
  2. Binds `N := 37` via `Program.bind`, checks `accepted = true`,
     `fastMath = some false`, `Program.signature` buffer names/shapes/dtypes,
     launch domain (`blockIdx.x = 37`, `threads = 1`), and ordered body statements
     against a hand-written expected structure dictionary (no exported TIR).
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
    ("adamwKernel", "adamw_step"),
    ("coupledL2Kernel", "adamw_coupled_l2_step"),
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
    expected_lean_names = [lean_name for lean_name, _ in EXPECTED_KERNELS]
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
            "enable fast math in adamw_step",
            "TL_ENABLE_FAST_MATH: False",
            "TL_ENABLE_FAST_MATH: True",
        ),
        (
            "drop decoupled weight decay in adamw_step",
            "p * (1.0 - Cfg[0] * Cfg[1]) - Cfg[0]",
            "p - Cfg[0]",
        ),
        (
            "couple L2 decay into gradient in adamw_step",
            "g = G[i]",
            "g = G[i] + Cfg[1] * p",
        ),
        (
            "wrong sqrt exponent 0.25 in adamw_step",
            "((v1 / Cfg[5]) ** 0.5 + Cfg[6])",
            "((v1 / Cfg[5]) ** 0.25 + Cfg[6])",
        ),
        (
            "swap bias-correction Cfg[4] to Cfg[5] in adamw_step",
            "m1 / Cfg[4]",
            "m1 / Cfg[5]",
        ),
        (
            "wrong literal 2.0 instead of 1.0 in moment update",
            "(1.0 - Cfg[2]) * g",
            "(2.0 - Cfg[2]) * g",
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
import bench.nanogpt.adamw.tilelang.Kernels
import VeriTile.TileLang.DSL.Params
import Lean.Data.Json

open Lean VeriTile.TileLang
open VeriTile.Bench.NanoGPT.AdamW.TileLang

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

private def inspectBound (label : String) (p : Program) (n : Nat) : IO Json := do
  match p.bind [(`N, Value.integer n)] with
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
        ("signature", toJson sig),
        ("definition", toJson bp.definition)
      ]

def main : IO Unit := do
  let adamw ← inspectBound "adamwKernel" adamwKernel 37
  let l2 ← inspectBound "coupledL2Kernel" coupledL2Kernel 37
  IO.println (Json.arr #[adamw, l2]).compress
"""


def _extract_bound_structure(entry: dict) -> dict:
    """Normalize an instantiated bound Lean Program into a plain structure dictionary."""
    if entry["accepted"] is not True:
        raise ValueError(f"{entry['label']}: bound program is not accepted")
    if entry["fastMath"] is not False:
        raise ValueError(f"{entry['label']}: fastMath is not false: {entry['fastMath']!r}")
    sig = entry["signature"]
    proc = entry["definition"]["direct"]["function"]
    buffers: dict[str, list] = {}
    launch: dict[str, object] = {}
    body_stmts: list[str] = []
    returned: str | None = None

    for tensor in sig["params"] + sig["created"]:
        shape = [d["static"]["n"] for d in tensor["shape"]]
        buffers[tensor["name"]] = ["global", tensor["dtype"], shape]

    for stmt in proc["body"]:
        [(kind, data)] = stmt.items()
        if kind == "ret":
            returned = data["value"]["ident"]["id"]
        elif kind == "kernel":
            pos_args = [a["pos"]["value"] for a in data["grid"] if "pos" in a]
            kw_args = {a["keyword"]["key"]: a["keyword"]["value"] for a in data["grid"] if "keyword" in a}
            if len(pos_args) != 1:
                raise ValueError(f"{entry['label']}: expected 1D grid")
            launch["blockIdx.x"] = pos_args[0]["integer"]["n"]
            launch["threadIdx.x"] = kw_args["threads"]["integer"]["n"]
            launch["binders"] = data["binders"]
            for s in data["body"]:
                [(sk, sd)] = s.items()
                if sk != "assign":
                    raise ValueError(f"{entry['label']}: unexpected statement kind {sk}")
                dst = sd["dst"]
                if "variable" in dst:
                    body_stmts.append(f"var:{dst['variable']['id']}")
                elif "index" in dst:
                    body_stmts.append(f"store:{dst['index']['buffer']}")
                else:
                    raise ValueError(f"{entry['label']}: unexpected assign target {dst}")
    return {
        "buffers": buffers,
        "launch": launch,
        "body_targets": body_stmts,
        "returned": returned,
    }


def _verify_bound_negative_controls(rows: list[dict], expected_structures: dict[str, dict]) -> None:
    adamw_row = json.loads(json.dumps(rows[0]))
    adamw_row["fastMath"] = True
    try:
        _extract_bound_structure(adamw_row)
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: fastMath=True")

    adamw_struct = _extract_bound_structure(rows[0])
    l2_struct = _extract_bound_structure(rows[1])
    if adamw_struct["body_targets"] == l2_struct["body_targets"]:
        raise AssertionError("negative control accepted: adamw and coupledL2 have identical body_targets")

    mutated_struct = dict(
        adamw_struct,
        body_targets=[t for t in adamw_struct["body_targets"] if t != "store:V"],
    )
    if mutated_struct == expected_structures["adamwKernel"]:
        raise AssertionError("negative control accepted: dropped store:V")


def check_typed() -> dict:
    py_funcs = _extract_python_jit_functions(KERNELS_PY.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckAdamWTyped.lean"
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
    if len(rows) != 2:
        raise ValueError(f"expected 2 kernel records, got {len(rows)}")

    expected_buffers = {
        "P_in": ["global", "float32", [37]],
        "G": ["global", "float32", [37]],
        "M": ["global", "float32", [37]],
        "V": ["global", "float32", [37]],
        "Cfg": ["global", "float32", [7]],
        "P": ["global", "float32", [37]],
    }
    expected_structures = {
        "adamwKernel": {
            "buffers": expected_buffers,
            "launch": {"blockIdx.x": 37, "threadIdx.x": 1, "binders": ["i"]},
            "body_targets": [
                "var:p",
                "var:g",
                "var:m",
                "var:v",
                "var:m1",
                "var:v1",
                "var:p1",
                "store:P",
                "store:M",
                "store:V",
            ],
            "returned": "P",
        },
        "coupledL2Kernel": {
            "buffers": expected_buffers,
            "launch": {"blockIdx.x": 37, "threadIdx.x": 1, "binders": ["i"]},
            "body_targets": [
                "var:p",
                "var:g_eff",
                "var:m",
                "var:v",
                "var:m1",
                "var:v1",
                "var:p1",
                "store:P",
                "store:M",
                "store:V",
            ],
            "returned": "P",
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
    _verify_bound_negative_controls(rows, expected_structures)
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
            "TileLang AdamW typed round trip & N=37 bound-structure check (hand-written expectation; no exported TIR): PASS "
            f"({', '.join(report)})"
        )
    elif args.self_test:
        print("TileLang AdamW source AST correspondence + 6 negative controls: PASS")
    else:
        print("TileLang AdamW source AST correspondence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
