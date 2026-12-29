#!/usr/bin/env python3
"""Source blob/AST correspondence, stage-decomposition parity, and typed round-trip
checks for TileLang fused MoE (`bench/tilelang/fusedmoe`, K-M.12 / #191).

Honest boundary:
- This script does NOT run exported-TIR correspondence
  (`scripts/tilelang/tir_correspondence.py` against TVM TIR exported from the TileLang
  frontend): `tvm`/`tilelang` are absent on this CPU host, and the verbatim two-launch
  functions (`moe_forward_tilelang_shared`, `moe_forward_tilelang_routed`) are excluded
  from single-launch admission by rule T1 (`documents/TileLangSubset.md` L351).
- `--typed` runs `lake env lean --run` over the elaborated Lean `Program` terms in
  `bench/tilelang/fusedmoe/Kernels.lean`, renders all 6 `Program`s back to Python AST
  independently of quotation text, and verifies `bind`, `signature`, `accepted`,
  `kernelContext`, `allocations`, `tileOps`, `loops`, and `T.use_swizzle(10)` decoding.

Modes:
- Default (pure Python, Class A gate):
  1. Verifies exact Git blob SHA (`a8c78c7674b78a6589daf1c90b6c99dca4c61792`) and byte
     equality of `example_fusedmoe_tilelang.py` against
     `scripts/fixtures/tilelang_roots/example_fusedmoe_tilelang.py.txt`, plus the
     `example_fusedmoe_tilelang.py.attribution` sidecar.
  2. Verifies verbatim CPython `ast.dump` equality of `moeForwardSharedProgram` and
     `moeForwardRoutedProgram` in `Kernels.lean` against `moe_forward_tilelang_shared`
     and `moe_forward_tilelang_routed` in `example_fusedmoe_tilelang.py`.
  3. Verifies that all 4 single-launch stage transcriptions (`moeForwardSharedStage1Program`,
     `moeForwardSharedStage2Program`, `moeForwardRoutedStage1Program`,
     `moeForwardRoutedStage2Program`) match their parent function's `@tilelang.jit`
     decorator, outer parameters/defaults, resolved tensor annotations, and exact
     `with T.Kernel(...)` launch ASTs, partitioning all 4 launches 1-to-1.
- `--self-test` (pure Python, Class A gate):
  Runs all checks above plus 8 live negative mutation controls (including `T.gemm`
  `transpose_B`, `T.exp2` scale `1.44269504`, `T.use_swizzle(10)`, `T.clear`,
  `math.ceil(group_sum / block_token) + group_count`, routed weighting
  `output_local[i, j] * routed_expert_weights[m_start + i]`, stage drift in
  `Kernels.lean`, and blob pin drift).
- `--typed` (Lean reader, Class B gate, after `lake build TileLangFusedMoE`):
  Runs `lake env lean --run` to verify typed round trip back to Python AST plus
  elaborated `bind`/`signature`/`kernelContext`/`allocations`/`tileOps`/`loops`/swizzle
  checks on both verbatim roots and all 4 stage programs.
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
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import transcribe_tilelang_roots as quotes

PY_SOURCE = HERE / "example_fusedmoe_tilelang.py"
PY_ATTRIBUTION = HERE / "example_fusedmoe_tilelang.py.attribution"
FIXTURE_SOURCE = ROOT / "scripts/fixtures/tilelang_roots/example_fusedmoe_tilelang.py.txt"
LEAN_KERNELS = HERE / "Kernels.lean"

EXPECTED_PIN = "tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc"
EXPECTED_GIT_BLOB = "a8c78c7674b78a6589daf1c90b6c99dca4c61792"

VERBATIM_ROOTS = (
    ("moeForwardSharedProgram", "moe_forward_tilelang_shared"),
    ("moeForwardRoutedProgram", "moe_forward_tilelang_routed"),
)

STAGE_PROGRAMS = (
    ("moeForwardSharedStage1Program", "moe_forward_tilelang_shared", 0),
    ("moeForwardSharedStage2Program", "moe_forward_tilelang_shared", 1),
    ("moeForwardRoutedStage1Program", "moe_forward_tilelang_routed", 0),
    ("moeForwardRoutedStage2Program", "moe_forward_tilelang_routed", 1),
)


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def check_blob_pin(py_bytes: bytes | None = None, attr_text: str | None = None) -> str:
    raw = PY_SOURCE.read_bytes() if py_bytes is None else py_bytes
    digest = git_blob_sha(raw)
    if digest != EXPECTED_GIT_BLOB:
        raise ValueError(
            f"example_fusedmoe_tilelang.py: expected Git blob {EXPECTED_GIT_BLOB}, got {digest}"
        )
    fixture_bytes = FIXTURE_SOURCE.read_bytes()
    if raw != fixture_bytes:
        raise ValueError(
            "example_fusedmoe_tilelang.py differs from scripts/fixtures/tilelang_roots/example_fusedmoe_tilelang.py.txt"
        )
    if attr_text is None:
        if not PY_ATTRIBUTION.is_file():
            raise ValueError(f"missing attribution sidecar {PY_ATTRIBUTION.name}")
        attr_text = PY_ATTRIBUTION.read_text(encoding="utf-8")
    lines = attr_text.splitlines()
    if (
        len(lines) < 3
        or EXPECTED_PIN not in lines[0]
        or "examples/fusedmoe/example_fusedmoe_tilelang.py:1-611" not in lines[0]
        or lines[1].strip() != "# Licence: MIT"
        or lines[2].strip() != "# Changes: unmodified copy"
    ):
        raise ValueError(f"malformed attribution sidecar {PY_ATTRIBUTION.name}: {lines!r}")
    return digest


def _extract_python_jit_functions(py_text: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(py_text, filename="example_fusedmoe_tilelang.py")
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


def _extract_public_lean_quotations(lean_text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    pattern = re.compile(
        r"^def\s+(\w+)\s*:\s*Program\s*:=\s*(tilelang \{.*?^\})",
        re.MULTILINE | re.DOTALL,
    )
    for match in pattern.finditer(lean_text):
        name = match.group(1)
        if name in found:
            raise ValueError(f"duplicate Lean Program quotation {name!r}")
        found[name] = match.group(2)
    return found


def _parse_single_func(source: str, label: str) -> ast.FunctionDef:
    mod = ast.parse(source, filename=label)
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
        raise ValueError(f"{label}: expected a single FunctionDef, got {len(mod.body)} statements")
    return mod.body[0]


def _subst_names(expr: ast.AST, env: dict[str, ast.AST]) -> ast.AST:
    class _Sub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load) and node.id in env:
                return ast.copy_location(ast.parse(ast.unparse(env[node.id]), mode="eval").body, node)
            return node

    return _Sub().visit(ast.parse(ast.unparse(expr), mode="eval").body)


def _extract_direct_parent_info(func: ast.FunctionDef) -> dict:
    """Extract decorator, non-tensor outer params/defaults, resolved tensor annotations,
    and top-level `with T.Kernel(...)` statements from a verbatim direct JIT function."""
    prelude_env: dict[str, ast.AST] = {}
    tensor_anns: dict[str, tuple[str, str]] = {}
    launches: list[ast.With] = []
    for stmt in func.body:
        if isinstance(stmt, ast.With):
            launches.append(stmt)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            prelude_env[stmt.targets[0].id] = _subst_names(stmt.value, prelude_env)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            ann = stmt.annotation
            if not (isinstance(ann, ast.Call) and ast.unparse(ann.func) == "T.Tensor" and len(ann.args) == 2):
                raise ValueError(f"{func.name}: unexpected annotation on {stmt.target.id}")
            shape = ast.dump(_subst_names(ann.args[0], prelude_env), include_attributes=False)
            dtype = ast.dump(_subst_names(ann.args[1], prelude_env), include_attributes=False)
            tensor_anns[stmt.target.id] = (shape, dtype)

    outer_args = [a.arg for a in func.args.args if a.arg not in tensor_anns]
    outer_defaults = [ast.dump(d, include_attributes=False) for d in func.args.defaults]
    return {
        "decorators": [ast.dump(d, include_attributes=False) for d in func.decorator_list],
        "outer_args": outer_args,
        "outer_defaults": outer_defaults,
        "tensor_anns": tensor_anns,
        "launches": launches,
    }


def _check_stage_against_parent(
    stage_fn: ast.FunctionDef,
    stage_label: str,
    parent_name: str,
    parent_info: dict,
    launch_idx: int,
) -> None:
    stage_decs = [ast.dump(d, include_attributes=False) for d in stage_fn.decorator_list]
    if stage_decs != parent_info["decorators"]:
        raise ValueError(f"{stage_label}: decorator differs from {parent_name}")

    stage_outer_args = [a.arg for a in stage_fn.args.args]
    stage_outer_defaults = [ast.dump(d, include_attributes=False) for d in stage_fn.args.defaults]
    if stage_outer_args != parent_info["outer_args"] or stage_outer_defaults != parent_info["outer_defaults"]:
        raise ValueError(
            f"{stage_label}: outer params/defaults {(stage_outer_args, stage_outer_defaults)} "
            f"differ from {parent_name} {(parent_info['outer_args'], parent_info['outer_defaults'])}"
        )

    prelude_env: dict[str, ast.AST] = {}
    prim_funcs: list[ast.FunctionDef] = []
    for stmt in stage_fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            prelude_env[stmt.targets[0].id] = _subst_names(stmt.value, prelude_env)
        elif isinstance(stmt, ast.FunctionDef):
            prim_funcs.append(stmt)

    if len(prim_funcs) != 1:
        raise ValueError(f"{stage_label}: expected 1 nested @T.prim_func, got {len(prim_funcs)}")
    prim = prim_funcs[0]
    prim_decs = [ast.unparse(d) for d in prim.decorator_list]
    if prim_decs != ["T.prim_func"]:
        raise ValueError(f"{stage_label}: expected @T.prim_func decorator, got {prim_decs!r}")

    for arg in prim.args.args:
        ann = arg.annotation
        if not (isinstance(ann, ast.Call) and ast.unparse(ann.func) == "T.Tensor" and len(ann.args) == 2):
            raise ValueError(f"{stage_label}: prim_func arg {arg.arg} missing T.Tensor annotation")
        shape = ast.dump(_subst_names(ann.args[0], prelude_env), include_attributes=False)
        dtype = ast.dump(_subst_names(ann.args[1], prelude_env), include_attributes=False)
        if arg.arg not in parent_info["tensor_anns"]:
            raise ValueError(f"{stage_label}: unknown tensor parameter {arg.arg!r} not in {parent_name}")
        if (shape, dtype) != parent_info["tensor_anns"][arg.arg]:
            raise ValueError(
                f"{stage_label}: tensor {arg.arg!r} signature differs from {parent_name}"
            )

    if len(prim.body) != 1 or not isinstance(prim.body[0], ast.With):
        raise ValueError(f"{stage_label}: expected exactly 1 with T.Kernel launch in prim_func body")

    expected_launch = parent_info["launches"][launch_idx]
    actual_dump = ast.dump(prim.body[0], include_attributes=False)
    expected_dump = ast.dump(expected_launch, include_attributes=False)
    if actual_dump != expected_dump:
        diff = "\n".join(
            difflib.unified_diff(
                ast.unparse(expected_launch).splitlines(),
                ast.unparse(prim.body[0]).splitlines(),
                fromfile=f"{parent_name}::launch[{launch_idx}]",
                tofile=stage_label,
                lineterm="",
            )
        )
        raise ValueError(f"Launch AST mismatch for {stage_label} vs {parent_name}[{launch_idx}]:\n{diff}")


def check_source(py_text: str | None = None, lean_text: str | None = None) -> None:
    py_text = PY_SOURCE.read_text(encoding="utf-8") if py_text is None else py_text
    lean_text = LEAN_KERNELS.read_text(encoding="utf-8") if lean_text is None else lean_text

    py_funcs = _extract_python_jit_functions(py_text)
    expected_py_names = [py_name for _, py_name in VERBATIM_ROOTS]
    if sorted(py_funcs) != sorted(expected_py_names):
        raise ValueError(
            f"example_fusedmoe_tilelang.py JIT functions {sorted(py_funcs)} "
            f"differ from expected {sorted(expected_py_names)}"
        )

    lean_quotes = _extract_public_lean_quotations(lean_text)
    expected_lean_names = [n for n, _ in VERBATIM_ROOTS] + [n for n, _, _ in STAGE_PROGRAMS]
    if sorted(lean_quotes) != sorted(expected_lean_names):
        raise ValueError(
            f"Kernels.lean public quotations {sorted(lean_quotes)} "
            f"differ from expected {sorted(expected_lean_names)}"
        )

    parent_infos: dict[str, dict] = {}
    for lean_name, py_name in VERBATIM_ROOTS:
        py_fn = py_funcs[py_name]
        parent_infos[py_name] = _extract_direct_parent_info(py_fn)
        if len(parent_infos[py_name]["launches"]) != 2:
            raise ValueError(
                f"{py_name}: expected 2 top-level with T.Kernel launches, got {len(parent_infos[py_name]['launches'])}"
            )
        reconstructed = quotes.as_python(lean_quotes[lean_name])
        actual_fn = _parse_single_func(reconstructed, f"Kernels.lean::{lean_name}")
        if ast.dump(actual_fn, include_attributes=False) != ast.dump(py_fn, include_attributes=False):
            diff = "\n".join(
                difflib.unified_diff(
                    ast.unparse(py_fn).splitlines(),
                    reconstructed.splitlines(),
                    fromfile=f"example_fusedmoe_tilelang.py::{py_name}",
                    tofile=f"Kernels.lean::{lean_name}",
                    lineterm="",
                )
            )
            raise ValueError(f"Verbatim AST mismatch for {py_name} vs {lean_name}:\n{diff}")

    covered: dict[str, set[int]] = {name: set() for _, name in VERBATIM_ROOTS}
    for stage_lean_name, parent_name, launch_idx in STAGE_PROGRAMS:
        reconstructed = quotes.as_python(lean_quotes[stage_lean_name])
        stage_fn = _parse_single_func(reconstructed, f"Kernels.lean::{stage_lean_name}")
        _check_stage_against_parent(
            stage_fn,
            f"Kernels.lean::{stage_lean_name}",
            parent_name,
            parent_infos[parent_name],
            launch_idx,
        )
        covered[parent_name].add(launch_idx)

    for parent_name, indices in covered.items():
        if indices != {0, 1}:
            raise ValueError(f"{parent_name}: stage coverage incomplete: {sorted(indices)}")


def run_self_test() -> None:
    check_blob_pin()
    py_text = PY_SOURCE.read_text(encoding="utf-8")
    lean_text = LEAN_KERNELS.read_text(encoding="utf-8")
    check_source(py_text, lean_text)

    py_mutations = [
        (
            "T.gemm transpose_B=False in moe_forward_tilelang_shared",
            "T.gemm(input_shared, W_gate_shared, gate_logits_local, transpose_B=True)",
            "T.gemm(input_shared, W_gate_shared, gate_logits_local, transpose_B=False)",
        ),
        (
            "T.exp2 log2(e) scale 1.44269504 -> 1.0 in moe_forward_tilelang_shared",
            "scale = 1.44269504  # log2(e)",
            "scale = 1.0  # log2(e)",
        ),
        (
            "T.use_swizzle(10) -> T.use_swizzle(8) in moe_forward_tilelang_shared",
            "        T.use_swizzle(10)\n        T.clear(gate_logits_local)",
            "        T.use_swizzle(8)\n        T.clear(gate_logits_local)",
        ),
        (
            "T.clear(gate_logits_local) -> T.clear(up_logits_local)",
            "        T.clear(gate_logits_local)\n        T.clear(up_logits_local)",
            "        T.clear(up_logits_local)\n        T.clear(up_logits_local)",
        ),
        (
            "drop + group_count from M = math.ceil(group_sum / block_token) + group_count",
            "M = math.ceil(group_sum / block_token) + group_count",
            "M = math.ceil(group_sum / block_token)",
        ),
        (
            "drop routed_expert_weights multiply in routed Stage 2",
            "output[m_start + i, by * block_dhidden + j] = output_local[i, j] * routed_expert_weights[m_start + i]",
            "output[m_start + i, by * block_dhidden + j] = output_local[i, j]",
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

    # 7th mutation: drift inside a single-launch stage quotation in Kernels.lean.
    stage_old = "def moeForwardRoutedStage2Program"
    stage_pos = lean_text.index(stage_old)
    swz_pos = lean_text.index("T.use_swizzle(10);", stage_pos)
    mutated_lean = lean_text[:swz_pos] + "T.use_swizzle(4);" + lean_text[swz_pos + len("T.use_swizzle(10);"):]
    try:
        check_source(py_text, mutated_lean)
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: stage swizzle drift in Kernels.lean")

    # 8th mutation: single-comment drift in example_fusedmoe_tilelang.py bytes fails blob check.
    try:
        check_blob_pin(PY_SOURCE.read_bytes() + b"# drift\n")
    except ValueError:
        pass
    else:
        raise AssertionError("negative control accepted: Git blob drift in example_fusedmoe_tilelang.py")


TYPED_DRIVER = r"""
import bench.tilelang.fusedmoe.Kernels
import VeriTile.TileLang.DSL.Params
import Lean.Data.Json

open Lean VeriTile.TileLang VeriTile.TileLang.UseSwizzle
open VeriTile.Bench.TileLang.FusedMoE

deriving instance ToJson for Binary
deriving instance ToJson for Value, Argument, Index
deriving instance ToJson for Place, Parameter, Statement
deriving instance ToJson for Procedure
deriving instance ToJson for Definition
deriving instance ToJson for DType, Dim
deriving instance ToJson for TensorSig, Signature
deriving instance ToJson for KernelContext
deriving instance ToJson for AllocForm, Allocation
deriving instance ToJson for TileOpCall
deriving instance ToJson for LoopSchedule, LoopRange, LoopForm
deriving instance ToJson for SwizzleOrder, SwizzleConfig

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

private def exceptToJson [ToJson α] : Except String α → Json
  | .ok v => Json.mkObj [("ok", toJson v)]
  | .error e => Json.mkObj [("error", toJson e)]

private def inspectProgram (label : String) (p : Program) (bindings : Bindings) : IO Json := do
  match p.bind bindings with
  | .error msg => throw (IO.userError s!"{label}: bind failed: {msg}")
  | .ok bp =>
    match bp.signature with
    | .error msg => throw (IO.userError s!"{label}: signature failed: {msg}")
    | .ok sig =>
      let swizzleCfg := match p.tileOps with
        | .ok cs => cs.head?.bind SwizzleConfig.ofCall?
        | .error _ => none
      return Json.mkObj [
        ("label", toJson label),
        ("rendered", toJson (renderProgram p)),
        ("accepted", toJson p.accepted),
        ("signature", toJson sig),
        ("kernelContext", exceptToJson bp.kernelContext),
        ("allocations", exceptToJson bp.allocations),
        ("tileOps", exceptToJson (p.tileOps.map (·.map (·.contract.toString)))),
        ("loops", exceptToJson (p.loops.map (·.map (fun l => match l.schedule with
          | .pipelined _ => "pipelined"
          | .parallel => "parallel"
          | .serial => "serial"
          | .vectorized => "vectorized"
          | .persistent .. => "persistent")))),
        ("swizzle", toJson swizzleCfg)
      ]

def main : IO Unit := do
  let r0 ← inspectProgram "moeForwardSharedProgram" moeForwardSharedProgram sharedDefaultBindings
  let r1 ← inspectProgram "moeForwardRoutedProgram" moeForwardRoutedProgram (routedSampleBindings 1000 3)
  let r2 ← inspectProgram "moeForwardSharedStage1Program" moeForwardSharedStage1Program sharedDefaultBindings
  let r3 ← inspectProgram "moeForwardSharedStage2Program" moeForwardSharedStage2Program sharedDefaultBindings
  let r4 ← inspectProgram "moeForwardRoutedStage1Program" moeForwardRoutedStage1Program (routedSampleBindings 1000 3)
  let r5 ← inspectProgram "moeForwardRoutedStage2Program" moeForwardRoutedStage2Program (routedSampleBindings 1000 3)
  IO.println (Json.arr #[r0, r1, r2, r3, r4, r5]).compress
"""


EXPECTED_TYPED = {
    "moeForwardSharedProgram": {
        "accepted": False,
        "param_count": 6,
        "alloc_error": "a second launch",
        "ctx_error": "a second launch",
    },
    "moeForwardRoutedProgram": {
        "accepted": False,
        "param_count": 11,
        "group_idx_shape": [{"static": {"n": 11}}],
        "alloc_error": "a second launch",
        "ctx_error": "a second launch",
    },
    "moeForwardSharedStage1Program": {
        "accepted": True,
        "param_count": 4,
        "alloc_names": ["input_shared", "W_gate_shared", "W_up_shared", "gate_logits_local", "up_logits_local"],
        "tile_ops": ["T.use_swizzle", "T.clear", "T.clear", "T.copy", "T.copy", "T.copy", "T.gemm", "T.gemm", "T.copy"],
        "loops": ["pipelined", "parallel"],
    },
    "moeForwardSharedStage2Program": {
        "accepted": True,
        "param_count": 3,
        "alloc_names": ["up_logits_shared", "W_down_shared", "output_local"],
        "tile_ops": ["T.use_swizzle", "T.clear", "T.copy", "T.copy", "T.gemm", "T.copy"],
        "loops": ["pipelined"],
    },
    "moeForwardRoutedStage1Program": {
        "accepted": True,
        "param_count": 8,
        "group_idx_shape": [{"static": {"n": 11}}],
        "alloc_names": [
            "input_shared",
            "routed_expert_gate_shared",
            "routed_expert_up_shared",
            "gate_logits_local",
            "up_logits_local",
        ],
        "tile_ops": ["T.use_swizzle", "T.clear", "T.clear", "T.copy", "T.copy", "T.gemm", "T.copy", "T.gemm"],
        "loops": ["pipelined", "parallel", "parallel"],
    },
    "moeForwardRoutedStage2Program": {
        "accepted": True,
        "param_count": 8,
        "group_idx_shape": [{"static": {"n": 11}}],
        "alloc_names": ["up_logits_shared", "routed_expert_down_shared", "output_local"],
        "tile_ops": ["T.use_swizzle", "T.clear", "T.copy", "T.copy", "T.gemm"],
        "loops": ["pipelined", "parallel"],
    },
}


def _verify_typed_row(row: dict, spec: dict) -> None:
    label = row["label"]
    if row["accepted"] is not spec["accepted"]:
        raise ValueError(f"{label}: expected accepted={spec['accepted']}, got {row['accepted']!r}")
    sig = row["signature"]
    if len(sig["params"]) != spec["param_count"]:
        raise ValueError(f"{label}: expected {spec['param_count']} tensor params, got {len(sig['params'])}")
    if "group_idx_shape" in spec:
        gi = [p for p in sig["params"] if p["name"] == "group_idx_for_bx"]
        if len(gi) != 1 or gi[0]["shape"] != spec["group_idx_shape"]:
            raise ValueError(f"{label}: unexpected group_idx_for_bx shape {gi!r}")
    if not spec["accepted"]:
        if row["allocations"] != {"error": spec["alloc_error"]}:
            raise ValueError(f"{label}: expected allocations error {spec['alloc_error']!r}, got {row['allocations']!r}")
        if row["kernelContext"] != {"error": spec["ctx_error"]}:
            raise ValueError(f"{label}: expected kernelContext error {spec['ctx_error']!r}, got {row['kernelContext']!r}")
        return
    ctx = row["kernelContext"].get("ok")
    if ctx is None or ctx["binders"] != ["bx", "by"] or len(ctx["grid"]) != 2:
        raise ValueError(f"{label}: unexpected kernelContext {row['kernelContext']!r}")
    allocs = row["allocations"].get("ok")
    if allocs is None or [a["name"] for a in allocs] != spec["alloc_names"]:
        raise ValueError(f"{label}: unexpected allocations {row['allocations']!r}")
    if row["tileOps"] != {"ok": spec["tile_ops"]}:
        raise ValueError(f"{label}: unexpected tileOps {row['tileOps']!r}")
    if row["loops"] != {"ok": spec["loops"]}:
        raise ValueError(f"{label}: unexpected loops {row['loops']!r}")
    if row["swizzle"] != {"panelSize": 10, "order": "row", "enable": True}:
        raise ValueError(f"{label}: unexpected swizzle config {row['swizzle']!r}")


def check_typed() -> list[str]:
    py_funcs = _extract_python_jit_functions(PY_SOURCE.read_text(encoding="utf-8"))
    parent_infos = {name: _extract_direct_parent_info(fn) for name, fn in py_funcs.items()}

    with tempfile.TemporaryDirectory() as tmp:
        driver = Path(tmp) / "CheckFusedMoETyped.lean"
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
    if len(rows) != 6:
        raise ValueError(f"expected 6 program records, got {len(rows)}")

    by_label = {row["label"]: row for row in rows}
    for lean_name, py_name in VERBATIM_ROOTS:
        row = by_label[lean_name]
        rendered_fn = _parse_single_func(row["rendered"], f"typed::{lean_name}")
        if ast.dump(rendered_fn, include_attributes=False) != ast.dump(py_funcs[py_name], include_attributes=False):
            raise ValueError(f"typed round-trip AST mismatch for {lean_name} vs {py_name}")
        _verify_typed_row(row, EXPECTED_TYPED[lean_name])

    for stage_lean_name, parent_name, launch_idx in STAGE_PROGRAMS:
        row = by_label[stage_lean_name]
        stage_fn = _parse_single_func(row["rendered"], f"typed::{stage_lean_name}")
        _check_stage_against_parent(
            stage_fn,
            f"typed::{stage_lean_name}",
            parent_name,
            parent_infos[parent_name],
            launch_idx,
        )
        _verify_typed_row(row, EXPECTED_TYPED[stage_lean_name])

    # Negative controls on elaborated structure checker.
    bad_swizzle = json.loads(json.dumps(by_label["moeForwardSharedStage1Program"]))
    bad_swizzle["swizzle"]["panelSize"] = 8
    try:
        _verify_typed_row(bad_swizzle, EXPECTED_TYPED["moeForwardSharedStage1Program"])
    except ValueError:
        pass
    else:
        raise AssertionError("typed negative control accepted: panelSize=8")

    bad_t1 = json.loads(json.dumps(by_label["moeForwardSharedProgram"]))
    bad_t1["accepted"] = True
    try:
        _verify_typed_row(bad_t1, EXPECTED_TYPED["moeForwardSharedProgram"])
    except ValueError:
        pass
    else:
        raise AssertionError("typed negative control accepted: T1 accepted=True")

    return [row["label"] for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run negative source & blob mutation controls")
    parser.add_argument(
        "--typed",
        action="store_true",
        help="run typed round trip and bound/contract checks (no exported TVM TIR on this CPU host)",
    )
    args = parser.parse_args()

    check_blob_pin()
    check_source()
    if args.self_test:
        run_self_test()
    if args.typed:
        labels = check_typed()
        print(
            "TileLang fusedmoe typed round trip & structural checks "
            "(no exported TVM TIR on this CPU host; verbatim 2-launch roots excluded by T1): PASS "
            f"({', '.join(labels)})"
        )
    elif args.self_test:
        print("TileLang fusedmoe blob pin + verbatim/stage AST correspondence + 8 negative controls: PASS")
    else:
        print("TileLang fusedmoe blob pin + verbatim/stage AST correspondence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
