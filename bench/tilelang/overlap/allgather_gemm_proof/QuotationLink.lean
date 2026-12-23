import bench.tilelang.overlap.allgather_gemm.QuotationLink
import bench.tilelang.overlap.allgather_gemm_proof.RealCorrect
import bench.tilelang.overlap.allgather_gemm_proof.Symbolic
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Issue #2684 (Part 1 — AG+GEMM Proof Link): End-to-End Quotation-to-Proof Corollary

Connects `bench/tilelang/overlap/allgather_gemm/QuotationLink.lean` to the proof theorems in
`bench/tilelang/overlap/allgather_gemm_proof/RealCorrect.lean` and `Symbolic.lean`:
1. In every complete run of `agGemmLaunch fixedVariant` from `twoRankInit`, the exact S4 wait
   event lowered directly from `FixedAGGemm.program` and `FixedAGPersistent.program` is actually
   issued in `f.history` by `gemmRemoteAgent r` for every `r : Fin 2`.
2. In `Symbolic.chunk A B r q`, the wait comparison, expected value, and acquire mode match the
   exact `T.wait_eq` event lowered from `FixedAGGemm.program` and `FixedAGPersistent.program`.

## Explicit Refusal Disclosure (`FixedAGPull.lean`, `#2580`)
`References.FixedAGPull` (`allgather_pull_producer_kernel.main`) is refused by the TileScale
parser under `#2580` at scalar parameter `signal_target: T.uint32`, so the producer side of
`agGemmLaunch` / `Symbolic.chunk` remains a hand-model transcription rather than an elaborated
quotation AST.
-/

namespace VeriTile.Bench.TileScale.AllGatherGemm.Proof.QuotationLink

open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.References
open VeriTile.Bench.TileScale.AllGatherGemm.Contract
open VeriTile.Bench.TileScale.AllGatherGemm.QuotationLink
open VeriTile.Bench.TileScale.AllGatherGemm.Proof

/-- For every rank `r : Fin 2`, the wait event lowered directly from `FixedAGGemm.program` and
`FixedAGPersistent.program` is literally `(remoteWait r).event` from `RealCorrect.lean`, and in
every complete run of `agGemmLaunch fixedVariant` from `twoRankInit`, `gemmRemoteAgent r` issues
that exact lowered event in `f.history`. -/
theorem ag_quotations_issued_in_every_complete_run (x : Args) :
    (∀ r : Fin 2,
      let flag := sigAddr r.val (otherRank r).val
      (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
        [some (.events [(remoteWait r).event])] ∧
      (programWaitEqCalls FixedAGPersistent.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
        [some (.events [(remoteWait r).event])]) ∧
    (∀ {sched : Schedule} {f : Config AGPC},
      Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial twoRankInit) sched f →
      Complete f →
      ∀ r : Fin 2,
        let flag := sigAddr r.val (otherRank r).val
        ∃ ev,
          (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
            [some (.events [ev])] ∧
          Occurrence.issued (gemmRemoteAgent r) ⟨gemmRemoteAgent r, ev, .noValue⟩ ∈ f.history) := by
  refine ⟨fun r => ⟨rfl, rfl⟩, ?_⟩
  intro sched f run done r
  have hfired := (twoRank_correct.2.1.2 sched f run done).2.2 r
  exact ⟨(remoteWait r).event, rfl, hfired⟩

/-- In the arbitrary-rank single-destination model (`Symbolic.chunk`), the wait comparison,
expected flag value, and acquire mode match the exact `T.wait_eq` event lowered from
`FixedAGGemm.program` and `FixedAGPersistent.program`. -/
theorem ag_quotations_match_symbolic_chunk_wait {n : Nat}
    (A : Symbolic.Shards n) (B : Symbolic.Weights n) (r q : Fin (n + 2)) (x : Args) :
    let ch := Symbolic.chunk A B r q
    (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w ch.flag x) =
      [some (.events [.wait (.word ch.flag) ch.waitCmp ch.waitVal ch.acquireMode])] ∧
    (programWaitEqCalls FixedAGPersistent.program).map (fun w => lowerExtractedWaitEqExplicit w ch.flag x) =
      [some (.events [.wait (.word ch.flag) ch.waitCmp ch.waitVal ch.acquireMode])] :=
  ⟨rfl, rfl⟩

/-- Non-vacuity witness showing `twoRank_correct` supplies a complete run in which the exact
event lowered from `FixedAGGemm.program` is issued in `f.history` on both ranks. -/
theorem ag_proof_quotation_link_nonvacuous :
    let x : Args := { issuer := gemmRemoteAgent 0, cells := [], src := [], dst := [], word := sigAddr 0 1 }
    ∃ sched f,
      Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial twoRankInit) sched f ∧
      Complete f ∧
      ∀ r : Fin 2,
        let flag := sigAddr r.val (otherRank r).val
        ∃ ev,
          (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
            [some (.events [ev])] ∧
          Occurrence.issued (gemmRemoteAgent r) ⟨gemmRemoteAgent r, ev, .noValue⟩ ∈ f.history := by
  obtain ⟨sched, f, run, done, _⟩ := twoRank_correct.2.2.1
  exact ⟨sched, f, run, done, (ag_quotations_issued_in_every_complete_run _).2 run done⟩

#axiomsClean ag_quotations_issued_in_every_complete_run
/--
info: Trust assumptions used by ag_quotations_issued_in_every_complete_run:
  none
-/
#guard_msgs in #print_trust_assumptions ag_quotations_issued_in_every_complete_run

#axiomsClean ag_quotations_match_symbolic_chunk_wait
/--
info: Trust assumptions used by ag_quotations_match_symbolic_chunk_wait:
  none
-/
#guard_msgs in #print_trust_assumptions ag_quotations_match_symbolic_chunk_wait

#axiomsClean ag_proof_quotation_link_nonvacuous
/--
info: Trust assumptions used by ag_proof_quotation_link_nonvacuous:
  none
-/
#guard_msgs in #print_trust_assumptions ag_proof_quotation_link_nonvacuous

end VeriTile.Bench.TileScale.AllGatherGemm.Proof.QuotationLink
