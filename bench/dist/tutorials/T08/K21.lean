-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:185-196
-- Licence: MIT
-- Changes: transcribed verbatim to Lean with BF16 pointer ABI matching T08's ring reduction.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.SegmentBridge
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T08.K21
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def signature : CallSignature where
  pointers := [("lhs_ptr", .bf16), ("rhs_ptr", .bf16), ("out_ptr", .bf16)]
  scalars := [("N", .integer)]
  constexpr := ["BLOCK_SIZE"]

/-- Verbatim K21 `add_continuous_kernel` (`reduce_scatter.py:185-196`) with T08's BF16 pointers.
Elaborates as a pure `ComputeKernel` (zero synchronization or communication sites). -/
def addContinuous (lhs_ptr rhs_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) : ComputeKernel :=
  with_triton_signature signature in triton {
    pid = tl.program_id(axis=0)
    n_blocks = tl.cdiv(N, BLOCK_SIZE)
    num_pid = tl.num_programs(axis=0)
    for n in range(pid, n_blocks, num_pid):
      offs = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
      mask = offs < N
      lhs = tl.load(lhs_ptr + offs, mask)
      rhs = tl.load(rhs_ptr + offs, mask)
      tl.store(out_ptr + offs, lhs + rhs, mask)
  }

/-- The flat statement list of K21's pure compute kernel. -/
def stmts (lhs_ptr rhs_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) : List Stmt :=
  (addContinuous lhs_ptr rhs_ptr out_ptr BLOCK_SIZE).body

/-- The S3 segment executing K21 as CTA `c`. -/
noncomputable def segment (c : Cta) (lhs_ptr rhs_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) : Segment :=
  Segment.ofStmts (.cta c) (stmts lhs_ptr rhs_ptr out_ptr BLOCK_SIZE)

theorem segment_footprintSound (c : Cta) (lhs_ptr rhs_ptr out_ptr : RegionName) (BLOCK_SIZE : Nat) :
    (segment c lhs_ptr rhs_ptr out_ptr BLOCK_SIZE).FootprintSound :=
  Segment.ofStmts_footprintSound c (stmts lhs_ptr rhs_ptr out_ptr BLOCK_SIZE)

#axiomsClean segment_footprintSound
end VeriTile.Bench.T08.K21
