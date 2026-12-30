#!/usr/bin/env python3
"""AST & typed-round-trip correspondence checker for TileLang FusedLayerNorm (#2585).

Modes:
1. Default:
   - Parses `kernels.py` with CPython `ast.parse` and verifies all 3 `@tilelang.jit`
     kernels (`two_pass_layernorm`, `fused_layernorm`, `layernorm_no_beta`) disable
     fast math (`TL_ENABLE_FAST_MATH: False`).
   - Extracts all 3 `tilelang { ... }` quotations from `Kernels.lean`, converts each
     to Python source, and verifies exact CPython `ast.dump` equality against `kernels.py`.
2. `--typed`:
   - Runs `lake env lean --run` on a temporary Lean driver importing
     `bench.tilelang.examples.fused_layernorm.Kernels` and renders all 3 elaborated
     `VeriTile.TileLang.Program` ASTs back to Python, verifying exact CPython `ast.dump`
     equality against `kernels.py`.
3. `--self-test`:
   - Runs correspondence checks plus mutation negative controls on both `kernels.py`
     and `Kernels.lean`.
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
    ("two_pass_layernorm", "twoPassLayerNormKernel"),
    ("fused_layernorm", "fusedLayerNormKernel"),
    ("layernorm_no_beta", "layerNormNoBetaKernel"),
]
# #2782: the `T.rsqrt` quotations correspond to the kernels GPU batch
# `tilelang-l71-fused-layernorm-002` ran; pinned TileLang rejects the `** 0.5` of `kernels.py`.
RSQRT_PY_PATH = ROOT / "experiments/interp_gpu/batches/tilelang-l71-fused-layernorm-002/kernels.py"
RSQRT_SPECS = [
    ("two_pass_layernorm", "twoPassLayerNormRsqrtKernel"),
    ("fused_layernorm", "fusedLayerNormRsqrtKernel"),
    ("layernorm_no_beta", "layerNormNoBetaRsqrtKernel"),
]


def _normalize_ast(node: ast.AST) -> str:
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def extract_python_kernels(py_text: str, specs=KERNEL_SPECS) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(py_text, filename="kernels.py")
    found: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Call) and ast.unparse(d.func) == "tilelang.jit"
            for d in node.decorator_list
        ):
            if node.name in found:
                raise ValueError(f"duplicate @tilelang.jit function {node.name}")
            dec = node.decorator_list[0]
            assert isinstance(dec, ast.Call)
            pass_cfg = None
            for kw in dec.keywords:
                if kw.arg == "pass_configs":
                    pass_cfg = ast.unparse(kw.value)
            if pass_cfg != "{tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}":
                raise ValueError(f"{node.name}: unexpected pass_configs {pass_cfg!r}")
            found[node.name] = node
    expected = [name for name, _ in specs]
    if list(found.keys()) != expected:
        raise ValueError(f"expected @tilelang.jit kernels {expected}, found {list(found.keys())}")
    return found


def _lean_quotation_to_python(block: str) -> str:
    lines: list[str] = []
    indent = 0
    for raw in block.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("@tilelang.jit") and ") def " in s:
            dec, rest = s.split(") def ", 1)
            lines.append("    " * indent + dec + ")")
            s = "def " + rest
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


def extract_lean_quotations(lean_text: str, specs=KERNEL_SPECS) -> dict[str, ast.FunctionDef]:
    found: dict[str, ast.FunctionDef] = {}
    for py_name, lean_def in specs:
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


def check_correspondence(py_text: str, lean_text: str, specs=KERNEL_SPECS) -> None:
    py_fns = extract_python_kernels(py_text, specs)
    lean_fns = extract_lean_quotations(lean_text, specs)
    for py_name, lean_def in specs:
        if _normalize_ast(py_fns[py_name]) != _normalize_ast(lean_fns[py_name]):
            raise ValueError(
                f"AST correspondence mismatch for {py_name} ({lean_def}):\n"
                f"  python: {ast.unparse(py_fns[py_name])}\n"
                f"  lean:   {ast.unparse(lean_fns[py_name])}"
            )


def render_typed_programs_from_lean(specs=KERNEL_SPECS) -> dict[str, str]:
    lean_defs = ", ".join(
        f'("{py_name}", VeriTile.Bench.TileLang.Examples.FusedLayerNorm.{lean_def})'
        for py_name, lean_def in specs
    )
    driver = f"""import bench.tilelang.examples.fused_layernorm.Kernels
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
        script = Path(tmpdir) / "RoundTripFusedLayerNorm.lean"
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


def check_typed_correspondence(py_text: str, specs=KERNEL_SPECS) -> None:
    py_fns = extract_python_kernels(py_text, specs)
    rendered = render_typed_programs_from_lean(specs)
    for py_name, lean_def in specs:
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


class FusedLayerNormCorrespondenceTests(unittest.TestCase):
    py_text = PY_PATH.read_text()
    lean_text = LEAN_PATH.read_text()

    def test_exact_correspondence(self) -> None:
        check_correspondence(self.py_text, self.lean_text)
        check_correspondence(RSQRT_PY_PATH.read_text(), self.lean_text, RSQRT_SPECS)

    def test_rsqrt_rejects_mutations(self) -> None:
        rsqrt_text = RSQRT_PY_PATH.read_text()
        for side, old, new in [
            ("python", "        rstd = T.rsqrt(var + Eps[0])", "        rstd = 1.0 / ((var + Eps[0]) ** 0.5)"),
            ("lean", "rstd = T.rsqrt(var + Eps[0]);", "rstd = T.rsqrt(var);"),
        ]:
            with self.subTest(side=side):
                src = rsqrt_text if side == "python" else self.lean_text
                self.assertIn(old, src)
                mutated = src.replace(old, new, 1)
                with self.assertRaisesRegex(ValueError, "two_pass_layernorm"):
                    if side == "python":
                        check_correspondence(mutated, self.lean_text, RSQRT_SPECS)
                    else:
                        check_correspondence(rsqrt_text, mutated, RSQRT_SPECS)

    def test_rejects_mutations(self) -> None:
        mutations = [
            ("python", "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})",
             "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})", "pass_configs"),
            ("lean", "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})",
             "@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})", "two_pass_layernorm"),
            ("python", "        Y = T.empty([M, S], T.bfloat16)" if False else "    Y = T.empty([M, S], T.bfloat16)",
             "    Y = T.empty([M, S], T.float32)", "two_pass_layernorm"),
            ("lean", "T.reduce_sum(x_frag, sum_x, dim=0, clear=True);",
             "T.reduce_sum(x_frag, sum_x, dim=0, clear=False);", "two_pass_layernorm"),
            ("python", "            m2_f[0] = m2_f[0] + delta * delta2",
             "            m2_f[0] = m2_f[0] + delta * delta", "fused_layernorm"),
            ("lean", "T.clear(m2_f);", "T.clear(x_frag);", "fused_layernorm"),
            ("python", "        mu = sum_x[0] / N",
             "        mu = sum_x[0] / M", "two_pass_layernorm"),
            ("python", "        rstd = 1.0 / ((var + Eps[0]) ** 0.5)",
             "        rstd = 1.0 / ((var + Eps[0]) ** 0.25)", "two_pass_layernorm"),
            ("lean", "Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j] + Beta[j]",
             "Y[row, j] = (x_frag[j] - mu) * rstd * Gamma[j]", "two_pass_layernorm"),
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
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--typed", action="store_true")
    args = parser.parse_args()
    py_text = PY_PATH.read_text()
    lean_text = LEAN_PATH.read_text()
    check_correspondence(py_text, lean_text)
    check_correspondence(RSQRT_PY_PATH.read_text(), lean_text, RSQRT_SPECS)
    if args.typed:
        check_typed_correspondence(py_text)
        check_typed_correspondence(RSQRT_PY_PATH.read_text(), RSQRT_SPECS)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(FusedLayerNormCorrespondenceTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            return 1
    mode_desc = "AST + typed Lean round-trip" if args.typed else "AST"
    print(f"OK: TileLang FusedLayerNorm ({len(KERNEL_SPECS)} + {len(RSQRT_SPECS)} T.rsqrt kernels) {mode_desc} correspondence verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
