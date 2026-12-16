import bench.dist.moe.allgather_group_gemm.Proofs.Launch
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public client for D6 fixed `allgather_group_gemm` (#190)

Uses only public exports (no `open private`) of the D6 proof modules. Closed instances of three
theorems that `bench.dist.moe.allgather_group_gemm` states for all parameters:

1. `source_launch_body` at the block sizes, strides and buffer names of `launch_instance`: the
   quoted fixed consumer lowers to the top code and one branch around the code before the
   barrier, the barrier site and the code after it.
2. `noGather_fails` with concrete undefined values: without the gather, PE 0's buffer is not the
   allgather and the peer token's lane stores 55; with the gather (`fixture_lane`) the same lane
   stores the specified 3.
3. `tail_undef_changes_output` on a two-PE shape with `K = 3`, `BLOCK_SIZE_K = 2`: some undefined
   values at the masked-off tail make slot 1's output `expected + 1`. -/

namespace VeriTile.Tests.Dist.D6AllgatherGroupGemm

open VeriTile.Dist VeriTile.Bench.MoeAGGroupGemm VeriTile.Bench.MoeAGGroupGemm.Consumer

/-- The lowered fixed consumer at `BLOCK_SIZE_M = BLOCK_SIZE_N = BLOCK_SIZE_K = GROUP_SIZE_M =
TOP_K = 1`, `M = 2`, `N = K = 1`, unit strides, with the buffer names of `launch_instance`. -/
theorem body_instance :
    ∃ site, (Fixed.kernel ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"block_barrier"⟩ sortedR expertsR tiledR
      ⟨"segment_start"⟩ ⟨"segment_end"⟩ ntilesR 1 1 1 1 1 2 1 1 1 1 1 1 1 1 1).nodes =
      [.code (topStmts ntilesR 1 1 1),
       .branch topCond [.code (preStmts ⟨"a"⟩ sortedR expertsR tiledR 1 1 1 1 2 1 1 1), .site site,
         .code (postStmts ⟨"b"⟩ ⟨"c"⟩ 1 1 1 1 1 1 1 1 1 1 1)] []] :=
  source_launch_body _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

/-- The acceptance negative with undefined values 0 and 7, next to the gathered lane: the same
lane stores 55 without the gather and 3 with it, and the specification is 3. -/
theorem noGather_instance :
    (¬ Gathered fixture fixtureInput pe0 localOnlyBuf ∧
      laneValue fixture localOnlyBuf fixtureWeight 0 peerSlot.val 0 (fun _ => 0) (fun _ => 7) = 55 ∧
      expected fixture fixtureInput pe0 fixtureWeight (fun _ => 0) peerSlot 0 = 3) ∧
    laneValue fixture gatheredBuf fixtureWeight 0 peerSlot.val 0 (fun _ => 0) (fun _ => 7) = 3 :=
  ⟨noGather_fails _ _, fixture_lane _ _⟩

/-- Two PEs with one token row each, `TOP_K = 1`, `K = 3`, `BLOCK_SIZE_K = 2`: the K loop runs
two blocks and the second has one masked-off key. -/
def tailShape : Shape where
  w := 2
  rows := 1
  K := 3
  topk := 1
  bk := 2
  posTopk := by decide
  posBk := by decide

/-- The input shards cut from `gatheredBuf`, so `gatheredBuf` is their allgather. -/
noncomputable def tailInput : RankTensor tailShape.w (Fin tailShape.rows × Fin tailShape.K) :=
  fun q ik => gatheredBuf (finProdFinEquiv (q, ik.1)).val ik.2.val

/-- The K-tail finding on `tailShape`: slot 1 (PE 1's token), column 0, expert 0. -/
theorem tail_instance :
    ∃ ua ub : Nat → ℝ,
      laneValue tailShape gatheredBuf fixtureWeight 0 1 0 ua ub =
        expected tailShape tailInput ⟨0, by decide⟩ fixtureWeight (fun _ => 0) ⟨1, by decide⟩ 0 + 1 :=
  tail_undef_changes_output tailShape tailInput ⟨0, by decide⟩ fixtureWeight (fun _ => 0)
    (gathered_of_buf tailShape ⟨0, by decide⟩ gatheredBuf) (by unfold KTileDivides; decide)
    ⟨1, by decide⟩ 0

#axiomsClean body_instance
#axiomsClean noGather_instance
#axiomsClean tail_instance

/--
info: Trust assumptions used by body_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions body_instance

/--
info: Trust assumptions used by noGather_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions noGather_instance

/--
info: Trust assumptions used by tail_instance:
  none
-/
#guard_msgs in
#print_trust_assumptions tail_instance

end VeriTile.Tests.Dist.D6AllgatherGroupGemm
