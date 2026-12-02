"""Elaborate the complete K19 computational body at its pinned T08 ABI.

Pass the upstream tutorial at 7908e4ea or the attributed copy from #164.
The parent extents are Lean family indices; cdiv and strides read the runtime ABI.
NUM_SMS carries the explicit signed-int32 cursor-offset limit checked by the frontend.
The exit status is Lean's.
"""
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import tempfile
import textwrap

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SHA = "a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb"
COPY_SHA = "af627854762a23bc2e6e07dc88d5370efc45c5c905d5c50d63f500f8ffc2b896"
NAME = "kernel_gemm_rs_producer_persistent"
HEADER = """import VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonDist.Segments
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
open scoped VeriTile.Dist.Frontend.TritonDist
def signature : CallSignature where
  pointers := [("a_ptr", .fp16), ("b_ptr", .fp16), ("c_ptr", .fp16),
               ("barrier_ptr", .i64), ("counter_ptr", .i32)]
  scalars := [("M", .integer), ("N", .integer), ("K", .integer), ("local_world_size", .integer)]
  constexpr := ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "EPILOGUE_SUBTILE", "NUM_SMS"]
def k19 (a_ptr b_ptr c_ptr barrier_ptr counter_ptr : RegionName)
    (M N K BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K GROUP_SIZE_M NUM_SMS : Nat)
    (_fits : NUM_SMS < 2^31) (EPILOGUE_SUBTILE : Bool) : Body := with_triton_signature signature in triton {
"""

READBACK = """
-- Read back four distributed operations from the complete body, including the
-- last-arriver's GPU release ADD and its conditional SET. Two nodes of two
-- ranks can each own a nonempty 128-row slice at these descriptor dimensions.
private inductive SiteKind
  | rank | world | counter (branchDepth : Nat) | publish (branchDepth : Nat) | other
  deriving DecidableEq
private def sites : Nat → Nat → List Node → List SiteKind
  | 0, _, _ => [.other]
  | depth + 1, guards, nodes => nodes.flatMap fun
    | .code _ => []
    | .loop _ _ body => sites depth guards body
    | .branch _ yes no => sites depth (guards + 1) yes ++ sites depth (guards + 1) no
    | .site site => [match site.call with
        | .dl .rank => .rank
        | .dl .numRanks => .world
        | .extra (.memory _ none (.atomic .gpu .release) (.add _)) =>
            if site.dest.isSome then .counter guards else .other
        | .dl (.notify _ _ _ .gpu .set) => .publish guards
        | _ => .other]
    | .atomic .. => [.other]

private def sample (split : Bool) :=
  k19 "lhs" "rhs" "output" "barrier" "counter" 512 256 64 128 256 64 8 4 (by decide) split

set_option maxRecDepth 16000 in
example (split : Bool) : sites 8 0 (sample split).nodes = [.rank, .world, .counter 1, .publish 2] := by
  cases split <;> rfl
"""


def quotation(path: Path) -> str:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == COPY_SHA:
        raw = raw.split(b"\n", 3)[3]
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("K19 source differs from Triton-distributed 7908e4ea")
    source = raw.decode()
    (kernel,) = (node for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name == NAME)
    lines = source.splitlines()
    for node in ast.walk(kernel):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            # Standalone prose strings have no computational effect.
            lines[node.lineno - 1:node.end_lineno] = [""] * (node.end_lineno - node.lineno + 1)
    body = textwrap.dedent("\n".join(lines[kernel.body[0].lineno - 1:kernel.end_lineno]))
    return HEADER + textwrap.indent(body, "  ") + "\n}\n" + READBACK


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    try:
        client = quotation(args.source)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    with tempfile.TemporaryDirectory() as directory:
        trial = Path(directory) / "K19.lean"
        trial.write_text(client)
        return subprocess.run(["lake", "env", "lean", str(trial)], cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
