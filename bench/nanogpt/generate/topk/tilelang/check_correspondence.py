#!/usr/bin/env python3
"""Source AST correspondence and typed round-trip checker for TileLang nanoGPT
temperature scaling and top-k threshold filtering
(`bench/nanogpt/generate/topk/tilelang`, #224).

Note: this script does NOT run exported-TIR correspondence
(`scripts/tilelang/tir_correspondence.py` against TVM TIR exported from the
TileLang frontend); its `--typed` mode performs a typed round trip of the
elaborated Lean `Program` (`VeriTile.Bench.NanoGPT.Generate.TopK.Tile.kernel`)
back to Python AST and checks `accepted`, `fastMath`, `signature`,
`allocations`, and `tileOps`.

Modes:
- Default (pure Python, Class A gate):
  1. Parses `topk.py` with CPython `ast.parse` and verifies `@tilelang.jit`
     function `filter_cell` sets `TL_ENABLE_FAST_MATH: False`.
  2. Extracts the `tilelang { ... }` quotation for `kernel` from `Kernels.lean`,
     reconstructs Python via `scripts.transcribe_tilelang_roots.as_python`, and
     asserts exact CPython `ast.dump` equality against `filter_cell` in `topk.py`.
- `--self-test` (pure Python, Class A gate):
  Runs the default check plus 7 targeted live negative mutations spanning both
  `topk.py` and `Kernels.lean` (enabling fast math, `<` -> `<=`, `/` -> `*`,
  `-T.infinity` -> `T.infinity`, output index `Z[0]` -> `Z[1]`, and two Lean
  quotation mutations) and verifies every mutation fails.
- `--typed` (Lean reader, Class B gate, after `lake build NanoGPTGenerateTopK`):
  Runs `lake env lean --run` over a temporary script importing
  `bench.nanogpt.generate.topk.tilelang.Kernels` and `VeriTile.TileLang.DSL.Macro`,
  renders `VeriTile.Bench.NanoGPT.Generate.TopK.Tile.kernel` back to Python AST
  independently of quotation text, and verifies `accepted == true`,
  `fastMath == some false`, `signature`, `allocations`, `tileOps`, and exact
  CPython `ast.dump` equality against `filter_cell` in `topk.py`.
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
ROOT = HERE.parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import transcribe_tilelang_roots as quotes

KERNELS_PY = HERE / "topk.py"
KERNELS_LEAN = HERE / "Kernels.lean"
EXPECTED_KERNELS = (("kernel", "filter_cell"),)


def _extract_python_jit_functions(py_text: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(py_text, filename="topk.py")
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
                raise ValueError(f"duplicate @tilelang.jit function {node.name!r}")
            found[node.name] = node
    return found


def _extract_lean_quotations(lean_text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    pattern = re.compile(
        r"\bdef\s+(\w+)\s*:\s*Program\s*:=\s*(tilelang \{.*?^\})",
        re.MULTILINE | re.DOTALL,
    )
    for match in pattern.finditer(lean_text):
        name = match.group(1)
        if name in found:
            raise ValueError(f"duplicate Lean Program quotation {name!r}")
        found[name] = match.group(2)
    return found


def _normalize_quotation_for_as_python(quotation: str) -> str:
    """Normalize multi-line signatures, standalone decorators, and `}; stmt` lines
    into the canonical line layout accepted by `scripts.transcribe_tilelang_roots.as_python`."""
    lines = quotation.splitlines()
    if not lines or lines[0].strip() != "tilelang {" or lines[-1].strip() != "}":
        raise ValueError("expected complete `tilelang { ... }` quotation")

    joined: list[str] = []
    paren_depth = 0
    for raw in lines[1:-1]:
        text = raw.strip()
        if not text:
            continue
        if paren_depth > 0:
            joined[-1] = joined[-1] + " " + text
        else:
            joined.append(text)
        paren_depth += text.count("(") - text.count(")")
        paren_depth += text.count("[") - text.count("]")
        if paren_depth < 0:
            raise ValueError(f"unbalanced parentheses/brackets in quotation line: {raw!r}")
    if paren_depth != 0:
        raise ValueError(f"unclosed parentheses/brackets in quotation (depth={paren_depth})")

    canonical: list[str] = []
    pending_decorators: list[str] = []
    for text in joined:
        if text.startswith("}") and text not in ("}", "} else: {"):
            rest = text[1:].lstrip(";").strip()
            canonical.append("}")
            if rest:
                canonical.append(rest)
            continue
        if text.startswith("@") and not re.search(r"\bdef\b", text):
            pending_decorators.append(text)
            continue
        if pending_decorators:
            text = " ".join(pending_decorators) + " " + text
            pending_decorators.clear()
        canonical.append(text)
    if pending_decorators:
        raise ValueError(f"dangling decorator(s) without def: {pending_decorators!r}")

    return "tilelang {\n" + "\n".join(canonical) + "\n}"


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
            f"topk.py JIT functions {sorted(py_funcs)} differ from expected {sorted(expected_py_names)}"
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
        normalized = _normalize_quotation_for_as_python(lean_quotes[lean_name])
        reconstructed = quotes.as_python(normalized)
        actual_dump = _dump_single_func(reconstructed, f"Kernels.lean::{lean_name}")
        if actual_dump != expected_dump:
            diff = "\n".join(
                difflib.unified_diff(
                    ast.unparse(py_fn).splitlines(),
                    reconstructed.splitlines(),
                    fromfile=f"topk.py::{py_name}",
                    tofile=f"Kernels.lean::{lean_name}",
                    lineterm="",
                )
            )
            raise ValueError(f"AST mismatch for {py_name} vs {lean_name}:\n{diff}")


def run_self_test() -> None:
    py_text = KERNELS_PY.read_text(encoding="utf-8")
    lean_text = KERNELS_LEAN.read_text(encoding="utf-8")
    check_source(py_text, lean_text)

    py_mutations = [
        (
            "enable fast math in filter_cell",
            "TL_ENABLE_FAST_MATH: False",
            "TL_ENABLE_FAST_MATH: True",
        ),
        (
            "strict-to-nonstrict threshold comparison scaled < Cut[0] -> scaled <= Cut[0]",
            "scaled < Cut[0]",
            "scaled <= Cut[0]",
        ),
        (
            "replace division with multiplication X[0] / Temp[0] -> X[0] * Temp[0]",
            "scaled = X[0] / Temp[0]",
            "scaled = X[0] * Temp[0]",
        ),
        (
            "flip -T.infinity(T.float32) -> T.infinity(T.float32)",
            "-T.infinity(T.float32)",
            "T.infinity(T.float32)",
        ),
        (
            "corrupt output index Z[0] -> Z[1]",
            "Z[0] = T.if_then_else",
            "Z[1] = T.if_then_else",
        ),
    ]
    for label, old, new in py_mutations:
        if old not in py_text:
            raise AssertionError(f"self-test pattern missing for {label!r}: {old!r}")
        mutated = py_text.replace(old, new, 1)
        try:
            check_source(mutated, lean_text)
        except ValueError:
            continue
        raise AssertionError(f"negative control accepted by check_source: {label}")

    lean_mutations = [
        (
            "Lean quotation: comparison drift scaled < Cut[0] -> scaled <= Cut[0]",
            "scaled < Cut[0]",
            "scaled <= Cut[0]",
        ),
        (
            "Lean quotation: enable fast math TL_ENABLE_FAST_MATH: False -> True",
            "TL_ENABLE_FAST_MATH: False",
            "TL_ENABLE_FAST_MATH: True",
        ),
    ]
    for label, old, new in lean_mutations:
        if old not in lean_text:
            raise AssertionError(f"self-test Lean pattern missing for {label!r}: {old!r}")
        mutated_lean = lean_text.replace(old, new, 1)
        try:
            check_source(py_text, mutated_lean)
        except ValueError:
            continue
        raise AssertionError(f"Lean negative control accepted by check_source: {label}")


TYPED_DRIVER = r"""
import bench.nanogpt.generate.topk.tilelang.Kernels
import VeriTile.TileLang.DSL.Macro
import Lean.Data.Json

open Lean VeriTile.TileLang
open VeriTile.Bench.NanoGPT.Generate.TopK.Tile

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

def main : IO Unit := do
  match kernel.signature, kernel.allocations, kernel.tileOps with
  | .ok sig, .ok allocs, .ok tops =>
    let payload := Json.mkObj [
      ("label", toJson "kernel"),
      ("rendered", toJson (renderProgram kernel)),
      ("accepted", toJson kernel.accepted),
      ("fastMath", toJson kernel.fastMath),
      ("signature", toJson sig),
      ("allocations", toJson (allocs.map fun a => a.name.toString)),
      ("tileOps", toJson (tops.map fun t => t.contract.toString))
    ]
    IO.println payload.compress
  | .error msg, _, _ => throw (IO.userError s!"kernel: signature failed: {msg}")
  | _, .error msg, _ => throw (IO.userError s!"kernel: allocations failed: {msg}")
  | _, _, .error msg => throw (IO.userError s!"kernel: tileOps failed: {msg}")
"""

EXPECTED_STRUCTURE = {
    "buffers": {
        "X": ["global", "float32", [1]],
        "Temp": ["global", "float32", [1]],
        "Cut": ["global", "float32", [1]],
        "Z": ["global", "float32", [1]],
    },
    "allocations": [],
    "tileOps": [],
}


def _extract_typed_structure(entry: dict) -> dict:
    if entry["accepted"] is not True:
        raise ValueError(f"{entry['label']}: elaborated program is not accepted")
    if entry["fastMath"] is not False:
        raise ValueError(f"{entry['label']}: fastMath is not false: {entry['fastMath']!r}")
    sig = entry["signature"]
    buffers: dict[str, list] = {}
    for tensor in sig["params"] + sig["created"]:
        shape = [d["static"]["n"] for d in tensor["shape"]]
        buffers[tensor["name"]] = ["global", tensor["dtype"], shape]
    return {
        "buffers": buffers,
        "allocations": entry["allocations"],
        "tileOps": entry["tileOps"],
    }


def check_typed() -> dict:
    py_funcs = _extract_python_jit_functions(KERNELS_PY.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckTopKTyped.lean"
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
    row = json.loads(proc.stdout)
    expected_dump = ast.dump(py_funcs["filter_cell"], include_attributes=False)
    rendered_dump = _dump_single_func(row["rendered"], "typed::kernel")
    if rendered_dump != expected_dump:
        raise ValueError(
            f"typed round-trip AST mismatch for kernel vs filter_cell:\n"
            f"rendered:\n{row['rendered']}\n"
        )
    struct = _extract_typed_structure(row)
    if struct != EXPECTED_STRUCTURE:
        raise ValueError(
            f"elaborated structure mismatch for kernel:\n"
            f"actual:   {struct}\nexpected: {EXPECTED_STRUCTURE}"
        )

    bad_fastmath = json.loads(json.dumps(row))
    bad_fastmath["fastMath"] = True
    try:
        _extract_typed_structure(bad_fastmath)
    except ValueError:
        pass
    else:
        raise AssertionError("typed negative control accepted: fastMath=True")

    bad_accepted = json.loads(json.dumps(row))
    bad_accepted["accepted"] = False
    try:
        _extract_typed_structure(bad_accepted)
    except ValueError:
        pass
    else:
        raise AssertionError("typed negative control accepted: accepted=False")

    return struct


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run negative source mutation controls")
    parser.add_argument(
        "--typed",
        action="store_true",
        help="run typed round trip and structural check on elaborated Lean Program",
    )
    args = parser.parse_args()

    check_source()
    if args.self_test:
        run_self_test()
    if args.typed:
        check_typed()
        print("TileLang nanoGPT topk typed round trip & structural check: PASS")
    elif args.self_test:
        print("TileLang nanoGPT topk source AST correspondence + 7 negative controls: PASS")
    else:
        print("TileLang nanoGPT topk source AST correspondence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
