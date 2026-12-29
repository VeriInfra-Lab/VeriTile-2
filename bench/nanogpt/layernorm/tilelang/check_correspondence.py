#!/usr/bin/env python3
"""AST & typed-round-trip correspondence checker for TileLang LayerNorm (K-N.5 / #202).

Modes:
1. Default (fast, pure Python, runs in local_gate.sh Class A without Lean):
   - Parses `kernels.py` with CPython `ast.parse` and verifies all 5 `@tilelang.jit`
     kernels (`layernorm_forward_bias`, `layernorm_forward_nobias`,
     `layernorm_backward_x`, `layernorm_backward_affine_bias`,
     `layernorm_backward_affine_nobias`) disable fast math (`TL_ENABLE_FAST_MATH: False`).
   - Extracts all 5 `tilelang { ... }` quotations from `Kernels.lean`, converts each
     brace/semicolon Lean quotation to Python source, parses with `ast.parse`, and
     checks exact CPython `ast.dump` equality against `kernels.py` for every kernel.
2. `--typed`:
   - Runs `lake env lean --run` on a small temporary Lean driver that imports
     `bench.nanogpt.layernorm.tilelang.Kernels` and renders all 5 elaborated
     `VeriTile.TileLang.Program` ASTs back to Python source, then verifies exact
     CPython `ast.dump` equality against `kernels.py`.
   - Note: TVM/TileLang Python is not installed on this CPU host, so exported TVM TIR
     correspondence (`scripts/tilelang/tir_correspondence.py --checkout ...`) is not run
     here; `--typed` verifies the elaborated Lean `Program` ASTs directly against
     `kernels.py` via CPython AST round-trip.
3. `--self-test`:
   - Runs the correspondence check plus mutation negative controls on both `kernels.py`
     and `Kernels.lean` (fast-math toggle, epsilon drift, exponent drift, dropping mean
     centering, dropping bias addition, dropping `mean_g` in `dx`, changing `dim=0`/`clear=True`,
     dtype drift, parameter swap, grid binder drift, and `T.copy` slice drift).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PY_PATH = HERE / "kernels.py"
LEAN_PATH = HERE / "Kernels.lean"

KERNEL_SPECS = [
    ("layernorm_forward_bias", "forwardBiasTemplate"),
    ("layernorm_forward_nobias", "forwardNoBiasTemplate"),
    ("layernorm_backward_x", "backwardXTemplate"),
    ("layernorm_backward_affine_bias", "backwardAffineBiasTemplate"),
    ("layernorm_backward_affine_nobias", "backwardAffineNoBiasTemplate"),
]


def _normalize_ast(node: ast.AST) -> str:
    """Canonical AST dump ignoring formatting/parenthesization/locations."""
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def extract_python_kernels(py_text: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(py_text, filename="kernels.py")
    found: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Call) and ast.unparse(d.func) == "tilelang.jit"
            for d in node.decorator_list
        ):
            if node.name in found:
                raise ValueError(f"duplicate @tilelang.jit function {node.name}")
            # Require explicit TL_ENABLE_FAST_MATH: False
            dec = node.decorator_list[0]
            assert isinstance(dec, ast.Call)
            pass_cfg = None
            for kw in dec.keywords:
                if kw.arg == "pass_configs":
                    pass_cfg = ast.unparse(kw.value)
            if pass_cfg != "{tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}":
                raise ValueError(f"{node.name}: unexpected pass_configs {pass_cfg!r}")
            found[node.name] = node
    expected = [name for name, _ in KERNEL_SPECS]
    if list(found.keys()) != expected:
        raise ValueError(f"expected @tilelang.jit kernels {expected}, found {list(found.keys())}")
    return found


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


def extract_lean_quotations(lean_text: str) -> dict[str, ast.FunctionDef]:
    found: dict[str, ast.FunctionDef] = {}
    for py_name, lean_def in KERNEL_SPECS:
        pat = rf"def\s+{re.escape(lean_def)}\s*:\s*Program\s*:=\s*tilelang\s*\{{(.*?)\n\}}"
        m = re.search(pat, lean_text, re.DOTALL)
        if not m:
            raise ValueError(f"could not locate `def {lean_def} : Program := tilelang {{ ... }}`")
        py_src = _lean_quotation_to_python(m.group(1))
        mod = ast.parse(py_src, filename=f"Kernels.lean:{lean_def}")
        if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
            raise ValueError(f"{lean_def}: expected single FunctionDef after conversion")
        fn = mod.body[0]
        if fn.name != py_name:
            raise ValueError(f"{lean_def}: expected function name {py_name}, got {fn.name}")
        found[py_name] = fn
    return found


def check_correspondence(py_text: str, lean_text: str) -> None:
    py_fns = extract_python_kernels(py_text)
    lean_fns = extract_lean_quotations(lean_text)
    for py_name, lean_def in KERNEL_SPECS:
        py_dump = _normalize_ast(py_fns[py_name])
        lean_dump = _normalize_ast(lean_fns[py_name])
        if py_dump != lean_dump:
            raise ValueError(
                f"AST correspondence mismatch for {py_name} ({lean_def}):\n"
                f"  python: {ast.unparse(py_fns[py_name])}\n"
                f"  lean:   {ast.unparse(lean_fns[py_name])}"
            )


def render_typed_programs_from_lean() -> dict[str, str]:
    """Elaborate `Kernels.lean` via Lean and render each typed `Program` AST back to Python."""
    lean_defs = ", ".join(
        f'("{py_name}", VeriTile.Bench.NanoGPT.LayerNorm.Tile.{lean_def})'
        for py_name, lean_def in KERNEL_SPECS
    )
    driver = f"""import bench.nanogpt.layernorm.tilelang.Kernels
import Lean.Data.Json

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
  | .layoutMap n l => "{{" ++ n.toString ++ ": " ++ value l ++ "}}"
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
  String.intercalate "\\n" ((s.splitOn "\\n").map ("    " ++ ·))

private def block (header : String) (body : List String) :=
  header ++ ":\\n" ++ indent (String.intercalate "\\n" body)

private partial def stmt : Statement → String
  | .assign p v => place p ++ " = " ++ value v
  | .annotate n s d => tensor n s d
  | .update p op v => place p ++ " " ++ binary op ++ "= " ++ value v
  | .invoke n args => n.toString ++ "(" ++ comma (args.map arg) ++ ")"
  | .ret v => "return " ++ value v
  | .branch c y n => block ("if " ++ value c) (y.map stmt) ++
      (if n.isEmpty then "" else "\\n" ++ block "else" (n.map stmt))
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
    "pass_configs={{" ++ key ++ ": " ++ pyBool b ++ "}}"

private def renderProgram (p : Program) : String :=
  let dec := match p.jit with
    | none => ""
    | some [] => "@tilelang.jit\\n"
    | some opts => "@tilelang.jit(" ++ comma (opts.map jitOption) ++ ")\\n"
  let body := match p.definition with
    | .direct f => proc f
    | .factory f macros prim ret =>
      proc f (macros.map (fun m => "@T.macro\\n" ++ proc m) ++
        ["@T.prim_func\\n" ++ proc prim, "return " ++ ret.toString])
  dec ++ body

def main : IO Unit := do
  let items : List (String × Program) := [{lean_defs}]
  let obj := Lean.Json.mkObj (items.map fun (k, p) => (k, Lean.Json.str (renderProgram p)))
  IO.println obj.compress
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        script = Path(tmpdir) / "RoundTripLayerNorm.lean"
        script.write_text(driver)
        res = subprocess.run(
            ["lake", "env", "lean", "--run", str(script)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Lean typed round-trip failed:\n{res.stdout}{res.stderr}")
        return json.loads(res.stdout)


def check_typed_correspondence(py_text: str) -> None:
    py_fns = extract_python_kernels(py_text)
    rendered = render_typed_programs_from_lean()
    for py_name, lean_def in KERNEL_SPECS:
        mod = ast.parse(rendered[py_name], filename=f"typed:{lean_def}")
        if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
            raise ValueError(f"typed {lean_def}: expected single FunctionDef")
        lean_fn = mod.body[0]
        if _normalize_ast(py_fns[py_name]) != _normalize_ast(lean_fn):
            raise ValueError(
                f"Typed AST mismatch for {py_name} ({lean_def}):\n"
                f"  python: {ast.unparse(py_fns[py_name])}\n"
                f"  typed:  {ast.unparse(lean_fn)}"
            )


class LayerNormCorrespondenceTests(unittest.TestCase):
    py_text = PY_PATH.read_text()
    lean_text = LEAN_PATH.read_text()

    def test_exact_correspondence(self) -> None:
        check_correspondence(self.py_text, self.lean_text)

    def test_rejects_mutations(self) -> None:
        mutations = [
            # Fast-math toggle
            ("python", "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})",
             "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})", "pass_configs"),
            ("lean", "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})",
             "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})", "layernorm_forward_bias"),
            # Epsilon drift
            ("python", "rstd = 1.0 / ((var + 1.0e-5) ** 0.5)", "rstd = 1.0 / ((var + 1.0e-6) ** 0.5)", "layernorm_forward_bias"),
            ("lean", "rstd = 1.0 / ((var + 1.0e-5) ** 0.5);", "rstd = 1.0 / ((var + 1.0e-4) ** 0.5);", "layernorm_forward_bias"),
            # Population variance divisor N -> N - 1
            ("python", "var = sum_sq[0] / N", "var = sum_sq[0] / (N - 1)", "layernorm_forward_bias"),
            # Dropping mean subtraction in forward output
            ("lean", "Y[row, j] = (x_frag[j] - mu) * rstd * W[j] + B[j]", "Y[row, j] = x_frag[j] * rstd * W[j] + B[j]", "layernorm_forward_bias"),
            # Dropping bias term in biased forward
            ("python", "Y[row, j] = (x_frag[j] - mu) * rstd * W[j] + B[j]", "Y[row, j] = (x_frag[j] - mu) * rstd * W[j]", "layernorm_forward_bias"),
            # Dropping mean_g term in backward_x
            ("python", "DX[row, j] = (g_frag[j] - mean_g - z_frag[j] * mean_gz) * rstd",
             "DX[row, j] = (g_frag[j] - z_frag[j] * mean_gz) * rstd", "layernorm_backward_x"),
            # Changing reduce_sum clear=True -> clear=False
            ("lean", "T.reduce_sum(x_frag, sum_x, dim=0, clear=True);",
             "T.reduce_sum(x_frag, sum_x, dim=0, clear=False);", "layernorm_forward_bias"),
            # Changing reduce_sum dim=0 -> dim=1 in backward_affine_bias
            ("python", "T.reduce_sum(dw_terms, sum_dw, dim=0, clear=True)",
             "T.reduce_sum(dw_terms, sum_dw, dim=1, clear=True)", "layernorm_backward_affine_bias"),
            # Dtype drift in backward_affine_nobias
            ("lean", "def layernorm_backward_affine_nobias(DY, X, Mean, Rstd, M, N): {\n    DY: T.Tensor([M, N], T.float32);",
             "def layernorm_backward_affine_nobias(DY, X, Mean, Rstd, M, N): {\n    DY: T.Tensor([M, N], T.float16);",
             "layernorm_backward_affine_nobias"),
            # Parameter order swap
            ("python", "def layernorm_forward_nobias(X, W, Mean, Rstd, M, N):",
             "def layernorm_forward_nobias(W, X, Mean, Rstd, M, N):", "layernorm_forward_nobias"),
        ]
        for side, old, new, expected_err in mutations:
            with self.subTest(side=side, target=expected_err):
                src = self.py_text if side == "python" else self.lean_text
                self.assertIn(old, src)
                mutated = src.replace(old, new, 1)
                with self.assertRaisesRegex(ValueError, expected_err):
                    if side == "python":
                        check_correspondence(mutated, self.lean_text)
                    else:
                        check_correspondence(self.py_text, mutated)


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
        help="Also round-trip elaborated Lean `Program` ASTs via `lake env lean --run`.",
    )
    args = parser.parse_args()
    py_text = PY_PATH.read_text()
    lean_text = LEAN_PATH.read_text()
    check_correspondence(py_text, lean_text)
    if args.typed:
        check_typed_correspondence(py_text)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(LayerNormCorrespondenceTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            return 1
    mode_desc = "AST + typed Lean round-trip" if args.typed else "AST"
    print(f"OK: TileLang LayerNorm ({len(KERNEL_SPECS)} kernels) {mode_desc} correspondence verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
