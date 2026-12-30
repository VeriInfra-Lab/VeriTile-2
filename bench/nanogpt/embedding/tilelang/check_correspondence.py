#!/usr/bin/env python3
"""AST, typed round-trip, and mutation correspondence checker for TileLang embedding (K-N.3 / #200).

Modes:
- Default: parses `kernels.py` with CPython `ast.parse`, extracts the verbatim
  `tilelang { ... }` quotations of `forwardTemplate` and `backwardTemplate` from
  `Kernels.lean`, reverses the Lean brace-delimited quotations back to Python ASTs,
  and checks exact `ast.dump` and `ast.unparse` equality for both `embedding_forward`
  and `embedding_backward` (including `TL_ENABLE_FAST_MATH: False`, tensor dtypes,
  grid binders, and both `T.atomic_add` statements).
- `--typed`: invokes Lean (`lake env lean --run`) on the elaborated `Program` objects
  (`forwardTemplate`, `backwardTemplate`) in `bench.nanogpt.embedding.tilelang.Kernels`,
  renders each typed `Program` back to Python source (following
  `tests/lean/TileLangTypedRoundTrip.lean`), verifies exact CPython `ast.dump` equality
  against `kernels.py`, and verifies `Program.accepted`, `Program.fastMath == some false`,
  and `Program.tileOps` directly on the elaborated Lean terms.
- `--self-test`: runs targeted mutation negative controls on both `kernels.py` and
  `Kernels.lean` (plain store replacing `T.atomic_add`, omitting `+ Wpe[pos, c]`,
  enabling fast math, dtype drift, modulo/index drift, grid binder swap, thread count
  drift) and asserts every mutation is rejected.

Note: Exported TVM TIR checking (`scripts/tilelang/export_tir.py`) is not run here
because neither `tvm` nor `tilelang` Python packages are installed on this CPU host.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import tempfile
import tokenize
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PY_PATH = HERE / "kernels.py"
LEAN_PATH = HERE / "Kernels.lean"

KERNEL_PAIRS = [
    ("embedding_forward", "forwardTemplate"),
    ("embedding_backward", "backwardTemplate"),
]


def as_python(quotation: str) -> str:
    """Invert brace-delimited `tilelang { ... }` quotation text into Python source."""
    lines = quotation.splitlines()
    if not lines or lines[0].strip() != "tilelang {" or lines[-1].strip() != "}":
        raise ValueError("expected complete `tilelang { ... }` quotation")
    result: list[str] = []
    depth = 0
    for raw_line in lines[1:-1]:
        text = raw_line.strip().removesuffix(";")
        if not text:
            continue
        if text in ("}", "} else: {"):
            depth -= 1
            if depth < 0:
                raise ValueError("unexpected closing brace in quotation")
            if text == "}":
                continue
            text = "else: {"
        opens = text.endswith(": {")
        if opens:
            text = text[:-2]
        if text.startswith("@") and "def " in text:
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            at = next(
                (t.start[1] for t in tokens if t.type == tokenize.NAME and t.string == "def"),
                None,
            )
            if at is not None:
                result.append("    " * depth + text[:at].rstrip())
                text = text[at:]
        result.append("    " * depth + text)
        if opens:
            depth += 1
    if depth != 0:
        raise ValueError(f"unclosed brace suite in quotation (depth={depth})")
    return "\n".join(result) + "\n"


def extract_python_jits(py_text: str) -> dict[str, ast.Module]:
    tree = ast.parse(py_text, filename="kernels.py")
    found: dict[str, ast.Module] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Call) and ast.unparse(d.func) == "tilelang.jit"
            for d in node.decorator_list
        ):
            if node.name in found:
                raise ValueError(f"duplicate @tilelang.jit function {node.name}")
            # Require TL_ENABLE_FAST_MATH: False explicitly on every JIT kernel.
            dec = node.decorator_list[0]
            assert isinstance(dec, ast.Call)
            pass_cfg = None
            for kw in dec.keywords:
                if kw.arg == "pass_configs":
                    pass_cfg = ast.unparse(kw.value)
            if pass_cfg != "{tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}":
                raise ValueError(f"{node.name}: unexpected pass_configs {pass_cfg!r}")
            found[node.name] = ast.Module(body=[node], type_ignores=[])
    expected_names = {py_name for py_name, _ in KERNEL_PAIRS}
    if set(found) != expected_names:
        raise ValueError(f"expected JIT kernels {sorted(expected_names)}, found {sorted(found)}")
    return found


def extract_lean_quotation_block(lean_text: str, def_name: str) -> str:
    pattern = re.compile(
        rf"def\s+{re.escape(def_name)}\s*:\s*Program\s*:=\s*(tilelang\s*\{{.*?\n\}})",
        re.DOTALL,
    )
    matches = pattern.findall(lean_text)
    if len(matches) != 1:
        raise ValueError(f"expected 1 quotation for `{def_name}`, found {len(matches)}")
    return matches[0]


def check_ast_correspondence(py_text: str, lean_text: str) -> None:
    py_jits = extract_python_jits(py_text)
    for py_name, lean_def in KERNEL_PAIRS:
        quotation = extract_lean_quotation_block(lean_text, lean_def)
        lean_py = as_python(quotation)
        got_mod = ast.parse(lean_py, filename=f"{lean_def}.py")
        exp_mod = py_jits[py_name]
        if ast.dump(got_mod) != ast.dump(exp_mod) or ast.unparse(got_mod) != ast.unparse(exp_mod):
            raise ValueError(
                f"AST mismatch for {py_name} vs {lean_def}:\n"
                f"--- python ---\n{ast.unparse(exp_mod)}\n"
                f"--- lean ---\n{ast.unparse(got_mod)}"
            )


TYPED_ROUNDTRIP_LEAN = r"""
import bench.nanogpt.embedding.tilelang.Kernels
import Lean.Data.Json

namespace VeriTile.Bench.NanoGPT.Embedding.Tile.RoundTrip
open VeriTile.TileLang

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
private partial def value : Value → String
  | .ident n => n.toString
  | .integer n => toString n
  | .decimal s => s
  | .string s => quoted s
  | .boolean b => pyBool b
  | .tuple xs => tuple (xs.map value)
  | .list xs => "[" ++ comma (xs.map value) ++ "]"
  | .index n xs => n.toString ++ "[" ++ comma (xs.map coord) ++ "]"
  | .neg x => "(-" ++ value x ++ ")"
  | .not x => "(not " ++ value x ++ ")"
  | .binary op x y => "(" ++ value x ++ " " ++ binary op ++ " " ++ value y ++ ")"
  | .conditional y c n => "(" ++ value y ++ " if " ++ value c ++ " else " ++ value n ++ ")"
  | .call n args => n.toString ++ "(" ++ comma (args.map arg) ++ ")"
  | .layout s ns m => "T.Layout(" ++ value s ++ ", lambda " ++ comma (ns.map toString) ++ ": " ++ value m ++ ")"
  | .layoutMap n l => "{" ++ n.toString ++ ": " ++ value l ++ "}"
private partial def arg : Argument → String
  | .pos v => value v
  | .keyword n v => n.toString ++ "=" ++ value v
private partial def coord : Index → String
  | .atIndex v => value v
  | .slice lo hi => (lo.map value).getD "" ++ ":" ++ (hi.map value).getD ""
end

private def place : Place → String
  | .variable n => n.toString
  | .index n xs => n.toString ++ "[" ++ comma (xs.map coord) ++ "]"
  | .unpack ns => comma (ns.map toString)

private def tensor (n : Lean.Name) (s d : Value) :=
  n.toString ++ ": T.Tensor(" ++ value s ++ ", " ++ value d ++ ")"

private def param : Parameter → String
  | .required n => n.toString
  | .optional n v => n.toString ++ "=" ++ value v
  | .tensor n s d => tensor n s d
  | .scalar n d => n.toString ++ ": " ++ value d

private def indent (s : String) :=
  String.intercalate "\n" ((s.splitOn "\n").map ("    " ++ ·))

private def block (header : String) (body : List String) :=
  header ++ ":\n" ++ indent (String.intercalate "\n" body)

private partial def stmt : Statement → String
  | .assign p v => place p ++ " = " ++ value v
  | .annotate n s d => tensor n s d
  | .update p op v => place p ++ " " ++ binary op ++ "= " ++ value v
  | .invoke n args => n.toString ++ "(" ++ comma (args.map arg) ++ ")"
  | .ret v => "return " ++ value v
  | .branch c y n => block ("if " ++ value c) (y.map stmt) ++
      (if n.isEmpty then "" else "\n" ++ block "else" (n.map stmt))
  | .loop ns it args body => block ("for " ++ comma (ns.map toString) ++ " in " ++
      it.toString ++ "(" ++ comma (args.map arg) ++ ")") (body.map stmt)
  | .kernel args ns body => block ("with T.Kernel(" ++ comma (args.map arg) ++ ") as " ++
      (if ns.length == 1 then comma (ns.map toString) else tuple (ns.map toString))) (body.map stmt)
  | .role v body => block ("with T.ws(" ++ value v ++ ")") (body.map stmt)
  | .assertStatic c msg => "assert " ++ value c ++ (msg.map (fun s => ", " ++ quoted s)).getD ""
  | .whileLoop c body => block ("while " ++ value c) (body.map stmt)
  | .breakLoop => "break"
  | .continueLoop => "continue"

private def proc (p : Procedure) (afterBody : List String := []) :=
  block ("def " ++ p.name.toString ++ "(" ++ comma (p.params.map param) ++ ")")
    (p.body.map stmt ++ afterBody)

private def jitOption : JitOption → String
  | .outputs ns => "out_idx=[" ++ comma (ns.map toString) ++ "]"
  | .flag k b =>
    let key := match k with
      | .literal s => quoted s
      | .symbol n => n.toString
    "pass_configs={" ++ key ++ ": " ++ pyBool b ++ "}"

private def renderProgram (p : Program) : String :=
  let dec := match p.jit with
    | none => ""
    | some [] => "@tilelang.jit\n"
    | some opts => "@tilelang.jit(" ++ comma (opts.map jitOption) ++ ")\n"
  let body := match p.definition with
    | .direct f => proc f
    | .factory f macros prim ret =>
      proc f (macros.map (fun m => "@T.macro\n" ++ proc m) ++
        ["@T.prim_func\n" ++ proc prim, "return " ++ ret.toString])
  dec ++ body

def main : IO Unit := do
  let fwd := VeriTile.Bench.NanoGPT.Embedding.Tile.forwardTemplate
  let bwd := VeriTile.Bench.NanoGPT.Embedding.Tile.backwardTemplate
  unless fwd.accepted && bwd.accepted do
    throw (IO.userError "template failed Program.accepted")
  unless fwd.fastMath == some false && bwd.fastMath == some false do
    throw (IO.userError "template did not set TL_ENABLE_FAST_MATH: False")
  let bwdOps ← match bwd.tileOps with
    | .ok ops => pure (ops.map (·.contract.toString))
    | .error e => throw (IO.userError e)
  let out := Lean.Json.mkObj
    [ ("embedding_forward", Lean.Json.str (renderProgram fwd))
    , ("embedding_backward", Lean.Json.str (renderProgram bwd))
    , ("backward_tile_ops", Lean.Json.arr (bwdOps.map Lean.Json.str).toArray) ]
  IO.println out.compress
end VeriTile.Bench.NanoGPT.Embedding.Tile.RoundTrip

def main : IO Unit := VeriTile.Bench.NanoGPT.Embedding.Tile.RoundTrip.main
"""


def check_typed_roundtrip(py_text: str) -> None:
    """Round-trip the elaborated Lean `Program` objects through Lean and compare ASTs."""
    py_jits = extract_python_jits(py_text)
    with tempfile.TemporaryDirectory(prefix="embedding-tilelang-typed-") as tmp:
        driver = Path(tmp) / "RoundTrip.lean"
        driver.write_text(TYPED_ROUNDTRIP_LEAN)
        proc = subprocess.run(
            ["lake", "env", "lean", "--run", str(driver)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise ValueError(
                f"typed Lean round-trip failed (rc={proc.returncode}):\n{proc.stdout}{proc.stderr}"
            )
    payload = json.loads(proc.stdout)
    if payload.get("backward_tile_ops") != ["T.atomic_add", "T.atomic_add"]:
        raise ValueError(f"unexpected backward_tile_ops: {payload.get('backward_tile_ops')!r}")
    for py_name, _ in KERNEL_PAIRS:
        rendered = payload[py_name]
        got_mod = ast.parse(rendered, filename=f"typed_{py_name}.py")
        exp_mod = py_jits[py_name]
        if ast.dump(got_mod) != ast.dump(exp_mod):
            raise ValueError(
                f"typed round-trip AST mismatch for {py_name}:\n"
                f"--- python ---\n{ast.unparse(exp_mod)}\n"
                f"--- lean typed ---\n{ast.unparse(got_mod)}"
            )


class EmbeddingCorrespondenceTests(unittest.TestCase):
    py_text = PY_PATH.read_text()
    lean_text = LEAN_PATH.read_text()

    def test_exact_correspondence(self) -> None:
        check_ast_correspondence(self.py_text, self.lean_text)

    def test_mutations_rejected(self) -> None:
        mutations = [
            # Plain store replacing T.atomic_add on either side
            (
                "python",
                "            T.atomic_add(dWte[tok, c], g)",
                "            dWte[tok, c] = g",
                "AST mismatch",
            ),
            (
                "lean",
                "        T.atomic_add(dWte[tok, c], g);",
                "        dWte[tok, c] = g;",
                "AST mismatch",
            ),
            # Omitting position embedding in forward
            (
                "python",
                "        Out[n, c] = Wte[tok, c] + Wpe[pos, c]",
                "        Out[n, c] = Wte[tok, c]",
                "AST mismatch",
            ),
            (
                "lean",
                "      Out[n, c] = Wte[tok, c] + Wpe[pos, c]",
                "      Out[n, c] = Wte[tok, c]",
                "AST mismatch",
            ),
            # Fast-math toggle
            (
                "python",
                "TL_ENABLE_FAST_MATH: False",
                "TL_ENABLE_FAST_MATH: True",
                "pass_configs",
            ),
            (
                "lean",
                "TL_ENABLE_FAST_MATH: False",
                "TL_ENABLE_FAST_MATH: True",
                "AST mismatch",
            ),
            # Index dtype drift int64 -> int32
            (
                "python",
                "    Idx: T.Tensor([N], T.int64)",
                "    Idx: T.Tensor([N], T.int32)",
                "AST mismatch",
            ),
            # Grid binder swap (n, c) -> (c, n)
            (
                "lean",
                "    with T.Kernel(N, C, threads=1) as (n, c): {",
                "    with T.Kernel(N, C, threads=1) as (c, n): {",
                "AST mismatch",
            ),
            # Thread extent drift
            (
                "python",
                "        with T.Kernel(N, C, threads=1) as (n, c):",
                "        with T.Kernel(N, C, threads=128) as (n, c):",
                "AST mismatch",
            ),
            # Position modulo drift
            (
                "lean",
                "      pos = n % T_seq;",
                "      pos = n // T_seq;",
                "AST mismatch",
            ),
        ]
        for side, old, new, expected_err in mutations:
            with self.subTest(side=side, change=new.strip()):
                src = self.py_text if side == "python" else self.lean_text
                self.assertIn(old, src)
                mutated = src.replace(old, new, 1)
                with self.assertRaisesRegex(ValueError, expected_err):
                    if side == "python":
                        check_ast_correspondence(mutated, self.lean_text)
                    else:
                        check_ast_correspondence(self.py_text, mutated)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run correspondence check plus mutation negative controls.",
    )
    parser.add_argument(
        "--typed",
        action="store_true",
        help="Also round-trip elaborated Lean Program objects via `lake env lean --run`.",
    )
    args = parser.parse_args()

    py_text = PY_PATH.read_text()
    lean_text = LEAN_PATH.read_text()
    check_ast_correspondence(py_text, lean_text)

    if args.typed:
        check_typed_roundtrip(py_text)

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(EmbeddingCorrespondenceTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            return 1

    mode_str = "AST" + (" + typed Lean round-trip" if args.typed else "")
    print(f"OK: TileLang embedding forward/backward correspondence verified ({mode_str}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
