-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:638-790
-- Licence: MIT
-- Changes: transcribed to Lean; paste K14 and check the K13 descriptor and bound launch.
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
import VeriTile.Dist.Frontend.TritonExt.Range
import bench.dist.tutorials.T05.Kernels
import VeriTile.Interp.Carrier.FPValue
import VeriTile.Interp.Carrier.Float
import VeriTile.Interp.Reflect

namespace VeriTile.Bench.T06.FinalRead
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor VeriTile.Dist.Frontend.TritonExt.Range
open scoped VeriTile.Dist.Frontend.TritonDist

open VeriTile.Interp

def tmaSignature : CallSignature where
  pointers := [("c_ptr", .bf16), ("out_ptr", .bf16)]
  scalars := [("M_per_rank", .integer), ("N", .integer), ("begin_idx", .integer)]
  constexpr := ["num_splits", "BLOCK_SIZE_M", "BLOCK_SIZE_N"]

def nonTmaSignature : CallSignature where
  pointers := [("in_ptr", .bf16), ("out_ptr", .bf16)]
  scalars := [("elems_per_rank", .integer), ("begin_idx", .integer)]
  constexpr := ["NUM_SPLITS", "BLOCK_SIZE"]

/-- error: tl.make_block_ptr shape: each entry must be a numeric literal or `$(t)` antiquote -/
#guard_msgs in
example (c_ptr out_ptr : RegionName) (num_splits BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : ComputeKernel :=
  with_triton_signature tmaSignature in triton {
  c_desc = tl.make_tensor_descriptor(
      c_ptr,
      shape=[M_per_rank * num_splits, N],
      strides=[N, 1],
      block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N],
  )
}

def kernel_ring_reduce_non_tma (in_ptr out_ptr : RegionName) (NUM_SPLITS BLOCK_SIZE : Nat) : ComputeKernel :=
  with_triton_signature nonTmaSignature in triton {
  num_blocks = tl.cdiv(elems_per_rank, BLOCK_SIZE)
  pid = tl.program_id(0)
  npid = tl.num_programs(0)
  for n in range(pid, num_blocks, npid):
      segment = (begin_idx + 1) % NUM_SPLITS
      c_offs = elems_per_rank * segment + BLOCK_SIZE * n + tl.arange(0, BLOCK_SIZE)
      mask = c_offs < elems_per_rank * (segment + 1)
      accum = tl.load(in_ptr + c_offs, mask=mask)
      for i in range(1, NUM_SPLITS):
          segment = (i + begin_idx + 1) % NUM_SPLITS
          c_offs = elems_per_rank * segment + BLOCK_SIZE * n + tl.arange(0, BLOCK_SIZE)
          data = tl.load(in_ptr + c_offs, mask=mask)
          accum += data

      out_offs = BLOCK_SIZE * n + tl.arange(0, BLOCK_SIZE)
      tl.store(out_ptr + out_offs, accum, mask=mask)
}


private def sample := kernel_ring_reduce_non_tma "p2p" "output" 2 32768
reflect_kernel sample

private def initial (node0 node1 : Nat) (grid : Nat := 16) : State Float where
  init region i := .mk .bf16 (if region == "p2p" then
    (if i < 3 then node0 + i else node1 + (i-3)).toFloat else 19)
  pids _ := 0
  numPids _ := grid
  undef d _ _ := FP.Structural.defaultValue d

private def launched (node0 node1 : Nat) : State Float :=
  (((initial node0 node1).setReg "elems_per_rank" .int [] (fun _ => 3)).setReg "begin_idx" .int [] (fun _ => 1))

private def outputs (node0 node1 : Nat) : Option (List Float) := do
  let result ← interp Binary64.algebra sample.mirror (launched node0 node1)
  return (List.range 4).map fun i => (result.read "output" i).read .bf16

/- The non-TMA launcher uses 16 CTAs and a 32,768-element block. With
three elements per chunk, only CTA 0 is active. The first three outputs
depend on both physical chunks; offset 3 remains the initial sentinel. -/
#guard outputs 2 7 == some [9,11,13,19]
#guard outputs 12 7 == some [19,21,23,19]
#guard outputs 2 27 == some [29,31,33,19]

-- Expose the concrete first K13 diagnostic above and reuse the source-checked
-- T05 descriptor loop only after binding its dimensions and starting chunk.
-- The default TMA grid here is one 256×64 tile for a one-row, three-column output.
private def descriptor := VeriTile.Bench.T05.ringAt "p2p" "output" 1 3 1 2 256 64
reflect_kernel descriptor

private def descriptorOutputs (node0 node1 : Nat) : Option (List Float) := do
  let result ← interp Binary64.algebra descriptor.mirror (initial node0 node1 1)
  return (List.range 4).map fun i => (result.read "output" i).read .bf16

#guard descriptorOutputs 2 7 == some [9,11,13,19]
#guard descriptorOutputs 12 7 == some [19,21,23,19]
#guard descriptorOutputs 2 27 == some [29,31,33,19]

-- Both address/control probes run on exactly representable binary64 inputs.
-- The checked BF16 runner declines these reflected kernels.
#guard !(FPValue.admits .bf16 sample.mirror)
#guard !(FPValue.admits .bf16 descriptor.mirror)

/-- The selected two-node launch specialization. The TMA branch binds its
descriptor dimensions as above. The non-TMA branch keeps its scalar ABI. -/
def finalKernel (tma : Bool) : ComputeKernel := if tma then descriptor else sample

def algorithm (tma : Bool) : Kernel :=
  ((finalKernel tma).toAlgorithm?).toOption.getD ⟨[],[],[]⟩

set_option maxRecDepth 8192 in
theorem final_lowering (tma : Bool) :
    (finalKernel tma).toAlgorithm? = .ok (algorithm tma) ∧
      noAtomicStmts (algorithm tma).body = Bool.true := by cases tma <;> exact ⟨rfl,rfl⟩

/-- The actual specialized final kernel on PE 3 lowers to the public
distributed agent program and performs exactly its upstream execution.
The caller supplies its launch state, including the K14 scalar registers.
This theorem supplies no host order or per-address footprint claim. -/
theorem final_cursor (tma : Bool) (args : LaunchArgs) (actor : args.agent = .cta ⟨3,[0]⟩)
    (world : args.numRanks = 4) {s f : VeriTile.Dist.DistState}
    (ranks : s.numRanks = args.numRanks) (n : VeriTile.Dist.Next Cursor) :
    (agentProgram args).Step (Body.ofKernel (algorithm tma)).start s f n ↔
      (exec (algorithm tma) (s.block 3 [0])).map (s.setBlock 3 [0]) = some f ∧ n = .finish :=
  agentProgram_ofKernel_noAtomic actor (by change 3 < args.numRanks; omega)
    (algorithm tma) (final_lowering tma).2 ranks n

#axiomsClean final_lowering
#axiomsClean final_cursor
#print_trust_assumptions final_cursor
end VeriTile.Bench.T06.FinalRead
