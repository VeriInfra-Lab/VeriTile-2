import bench.tilelang.overlap.allgather_gemm.QuotationLink
import bench.tilelang.overlap.allgather_gemm_proof.RealCorrect
import bench.tilelang.overlap.allgather_gemm_proof.Symbolic
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Issue #2684 (Part 1 — AG+GEMM Proof Link) & #2582 Option (b): End-to-End Quotation-to-Proof Corollary

Connects `bench/tilelang/overlap/allgather_gemm/QuotationLink.lean` to the proof theorems in
`bench/tilelang/overlap/allgather_gemm_proof/RealCorrect.lean` and `Symbolic.lean`:
1. In every complete run of `agGemmLaunch fixedVariant` from `twoRankInit`, the exact S4 wait
   event lowered directly from `FixedAGGemm.program` and `FixedAGPersistent.program` is actually
   issued in `f.history` by `gemmRemoteAgent r` for every `r : Fin 2`.
2. In every complete run of `agGemmLaunch fixedVariant` from `twoRankInit`, the exact S4
   `T.st(scope="sys", sem="release")` event lowered directly from `FixedAGPull.program` (`#2582`
   Option (b) / `DL-176`) is actually issued in `f.history` by `prodAgent r` for every `r : Fin 2`.
3. In `Symbolic.chunk A B r q`, both the consumer wait (`waitCmp`, `waitVal`, `acquireMode`) and
   the producer pull/publication (`T.get_block` payload lanes, `flag`, `releaseMode`) match the
   exact events lowered from `FixedAGGemm.program`, `FixedAGPersistent.program`, and
   `FixedAGPull.program`.

## Declared Host-Premise Rewrite (`FixedAGPull.lean`, `#2582` Option (b), `DL-176`)
`References.FixedAGPull.program` elaborates under Owner List 85 Option (b) (`DL-176`), lifting
scalar `signal_target: T.uint32` to a factory parameter under the declared host premise that the
host passes constant `signal_target = 1` (`example_allgather_gemm_overlapped_fixed.py:293,305,218`),
while keeping signed row 85 (`VeriTile.TileLang.Parameter`) unchanged and retaining a live parser
refusal regression check for the raw scalar signature.
-/

namespace VeriTile.Bench.TileScale.AllGatherGemm.Proof.QuotationLink

open VeriTile.Dist VeriTile.Dist.Primitive
open VeriTile.Bench.References
open VeriTile.Bench.TileScale.AllGatherGemm.Contract
open VeriTile.Bench.TileScale.AllGatherGemm.QuotationLink
open VeriTile.Bench.TileScale.AllGatherGemm.Proof

/-- Producer signal release emission on rank `r` (`T.st(signal_buffer[src_rank], 1, scope="sys",
sem="release")`). -/
def prodSignal (r : Fin 2) : Emission :=
  ⟨prodAgent r, .access .store (sigAddr r.val (otherRank r).val) (.atomic .sys .release),
    .store (.of .nat 1)⟩

private def isProdActive : AGPC → Prop
  | .pLd0 | .pSt0 _ | .pLd1 | .pSt1 _ | .pSig => True
  | _ => False

private def SigInv (r : Fin 2) (c : Config AGPC) : Prop :=
  Occurrence.issued (prodAgent r) (prodSignal r) ∈ c.history ∨
  (∃ pc, isProdActive pc ∧ c.pc (prodAgent r) = some (.ready pc)) ∨
  (∃ pc, isProdActive pc ∧ c.pc (prodAgent r) = (prodNext fixedVariant r pc).cursor)

private theorem preserves_history {l : Launch AGPC} {a s xs f vs x}
    (fire : FireGroup l a s xs f vs) (h : x ∈ s.history) : x ∈ f.history := by
  induction fire with
  | nil => exact h
  | cons _ _ _ _ _ ih => exact ih (List.mem_append_left _ h)

private theorem prodNext_cursor_not_ready (r : Fin 2) {pc pc' : AGPC}
    (ha : isProdActive pc) (heq : (prodNext fixedVariant r pc).cursor = some (.ready pc')) : False := by
  cases pc <;> simp [isProdActive, prodNext, Next.cursor] at ha heq

private theorem sig_step {r : Fin 2} {s f : Config AGPC} {ch}
    (h : SigInv r s) (st : step (agGemmLaunch fixedVariant) s ch f) : SigInv r f := by
  cases st with
  | @segment a pc seg mem cursor =>
    rcases h with fired | ⟨pc0, ha0, hpc0⟩ | ⟨pc0, ha0, hpc0⟩
    · exact .inl (List.mem_append_left _ fired)
    · by_cases same : prodAgent r = a
      · subst same
        rw [hpc0] at cursor
        cases cursor
        right; right
        refine ⟨pc, ha0, ?_⟩
        simp only [Function.update_self]
        fin_cases r <;> rfl
      · right; left
        exact ⟨pc0, ha0, by simpa [Function.update_of_ne same] using hpc0⟩
    · by_cases same : prodAgent r = a
      · subst same
        rw [hpc0] at cursor
        exact False.elim (prodNext_cursor_not_ready r ha0 cursor)
      · right; right
        exact ⟨pc0, ha0, by simpa [Function.update_of_ne same] using hpc0⟩
  | @fire a x xs k final values cursor _ fire =>
    rcases h with fired | ⟨pc0, ha0, hpc0⟩ | ⟨pc0, ha0, hpc0⟩
    · exact .inl (preserves_history fire fired)
    · by_cases same : prodAgent r = a
      · subst same
        rw [hpc0] at cursor
        cases cursor
      · right; left
        exact ⟨pc0, ha0, by simpa [Function.update_of_ne same] using hpc0⟩
    · by_cases same : prodAgent r = a
      · subst same
        rw [hpc0] at cursor
        cases pc0 with
        | pLd0 =>
          simp only [prodNext, Next.cursor] at cursor; cases cursor
          right; left
          refine ⟨_, ?_, Function.update_self ..⟩
          trivial
        | pSt0 a0 =>
          simp only [prodNext, Next.cursor] at cursor; cases cursor
          right; left
          exact ⟨.pLd1, trivial, Function.update_self ..⟩
        | pLd1 =>
          simp only [prodNext, Next.cursor] at cursor; cases cursor
          right; left
          refine ⟨_, ?_, Function.update_self ..⟩
          trivial
        | pSt1 a1 =>
          simp only [prodNext, Next.cursor] at cursor; cases cursor
          right; left
          exact ⟨.pSig, trivial, Function.update_self ..⟩
        | pSig =>
          simp only [prodNext, Next.cursor] at cursor; cases cursor
          cases fire with
          | cons _ _ _ _ rest =>
            exact .inl (preserves_history rest (List.mem_append_right _ (List.mem_singleton.mpr rfl)))
        | gWait | gLdA0 | gLdA1 _ | gLdB0 _ _ | gLdB1 _ _ _ | gStC _ | done =>
          exact False.elim ha0
      · right; right
        exact ⟨pc0, ha0, by simpa [Function.update_of_ne same] using hpc0⟩
  | deliver =>
    rcases h with fired | pending
    · exact .inl (List.mem_append_left _ fired)
    · exact .inr pending

/-- In every complete run from `twoRankInit`, `prodAgent r` actually issues its system-scope
release signal store `prodSignal r` in `f.history`. -/
theorem prod_signal_fired {sched : Schedule} {f : Config AGPC}
    (run : Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial twoRankInit) sched f)
    (done : Complete f) (r : Fin 2) :
    Occurrence.issued (prodAgent r) (prodSignal r) ∈ f.history := by
  have inv : ∀ {s f : Config AGPC} {sched}, SigInv r s →
      Run (agGemmLaunch fixedVariant) s sched f → SigInv r f := by
    intro s f sched start steps
    induction steps with
    | nil => exact start
    | cons st _ ih => exact ih (sig_step start st)
  have start : SigInv r ((agGemmLaunch fixedVariant).initial twoRankInit) :=
    .inr (.inl ⟨.pLd0, trivial, by fin_cases r <;> rfl⟩)
  rcases inv start run with fired | ⟨pc0, _, hpc⟩ | ⟨pc0, ha0, hpc⟩
  · exact fired
  · rw [done.1] at hpc; contradiction
  · rw [done.1] at hpc
    cases pc0 <;> simp [isProdActive, prodNext, Next.cursor] at ha0 hpc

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

/-- For every rank `r : Fin 2`, the release signal store lowered directly from
`FixedAGPull.program` (`#2582` Option (b) / `DL-176`) is literally `(prodSignal r).event`, and in
every complete run of `agGemmLaunch fixedVariant` from `twoRankInit`, `prodAgent r` issues that
exact lowered event in `f.history`. -/
theorem ag_fixed_pull_issued_in_every_complete_run (x : Args) :
    (∀ r : Fin 2,
      let flag := sigAddr r.val (otherRank r).val
      (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s flag x) =
        [some (.lanes [[(prodSignal r).event]])]) ∧
    (∀ {sched : Schedule} {f : Config AGPC},
      Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial twoRankInit) sched f →
      Complete f →
      ∀ r : Fin 2,
        let flag := sigAddr r.val (otherRank r).val
        ∃ ev,
          (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s flag x) =
            [some (.lanes [[ev]])] ∧
          Occurrence.issued (prodAgent r) ⟨prodAgent r, ev, .store (.of .nat 1)⟩ ∈ f.history) := by
  refine ⟨fun r => rfl, ?_⟩
  intro sched f run done r
  exact ⟨(prodSignal r).event, rfl, prod_signal_fired run done r⟩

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

/-- In the arbitrary-rank single-destination model (`Symbolic.chunk`), the producer `flag`,
`releaseMode`, and `payload` copy lanes match the exact `T.st(scope="sys", sem="release")` and
`T.get_block` events lowered directly from `FixedAGPull.program` (`#2582` Option (b) / `DL-176`). -/
theorem ag_fixed_pull_matches_symbolic_chunk {n : Nat}
    (A : Symbolic.Shards n) (B : Symbolic.Weights n) (r q : Fin (n + 2)) (x : Args) :
    let ch := Symbolic.chunk A B r q
    let src := [agAddr q.val q.val 0, agAddr q.val q.val 1]
    (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s ch.flag x) =
      [some (.lanes [[.access .store ch.flag ch.releaseMode]])] ∧
    (programGetBlockCalls FixedAGPull.program).map
        (fun b => lowerExtractedGetBlock b src (ch.payload.map Prod.fst) x) =
      [some (.lanes
        [ [.access .load (agAddr q.val q.val 0) .plain, .access .store (agAddr r.val q.val 0) .plain],
          [.access .load (agAddr q.val q.val 1) .plain, .access .store (agAddr r.val q.val 1) .plain] ])] :=
  ⟨rfl, rfl⟩

/-- Non-vacuity witness showing `twoRank_correct` supplies a complete run in which BOTH the exact
producer release store lowered from `FixedAGPull.program` and the exact consumer acquire wait
lowered from `FixedAGGemm.program` are issued in `f.history` on both ranks. -/
theorem ag_proof_quotation_link_nonvacuous :
    let x : Args := { issuer := gemmRemoteAgent 0, cells := [], src := [], dst := [], word := sigAddr 0 1 }
    ∃ sched f,
      Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial twoRankInit) sched f ∧
      Complete f ∧
      (∀ r : Fin 2,
        let flag := sigAddr r.val (otherRank r).val
        ∃ evP evG,
          (programStCalls FixedAGPull.program).map (fun s => lowerExtractedStExplicit s flag x) =
            [some (.lanes [[evP]])] ∧
          Occurrence.issued (prodAgent r) ⟨prodAgent r, evP, .store (.of .nat 1)⟩ ∈ f.history ∧
          (programWaitEqCalls FixedAGGemm.program).map (fun w => lowerExtractedWaitEqExplicit w flag x) =
            [some (.events [evG])] ∧
          Occurrence.issued (gemmRemoteAgent r) ⟨gemmRemoteAgent r, evG, .noValue⟩ ∈ f.history) := by
  obtain ⟨sched, f, run, done, _⟩ := twoRank_correct.2.2.1
  refine ⟨sched, f, run, done, fun r => ?_⟩
  obtain ⟨evP, hP1, hP2⟩ := (ag_fixed_pull_issued_in_every_complete_run _).2 run done r
  obtain ⟨evG, hG1, hG2⟩ := (ag_quotations_issued_in_every_complete_run _).2 run done r
  exact ⟨evP, evG, hP1, hP2, hG1, hG2⟩

#axiomsClean prod_signal_fired
/--
info: Trust assumptions used by prod_signal_fired:
  none
-/
#guard_msgs in #print_trust_assumptions prod_signal_fired

#axiomsClean ag_quotations_issued_in_every_complete_run
/--
info: Trust assumptions used by ag_quotations_issued_in_every_complete_run:
  none
-/
#guard_msgs in #print_trust_assumptions ag_quotations_issued_in_every_complete_run

#axiomsClean ag_fixed_pull_issued_in_every_complete_run
/--
info: Trust assumptions used by ag_fixed_pull_issued_in_every_complete_run:
  none
-/
#guard_msgs in #print_trust_assumptions ag_fixed_pull_issued_in_every_complete_run

#axiomsClean ag_quotations_match_symbolic_chunk_wait
/--
info: Trust assumptions used by ag_quotations_match_symbolic_chunk_wait:
  none
-/
#guard_msgs in #print_trust_assumptions ag_quotations_match_symbolic_chunk_wait

#axiomsClean ag_fixed_pull_matches_symbolic_chunk
/--
info: Trust assumptions used by ag_fixed_pull_matches_symbolic_chunk:
  none
-/
#guard_msgs in #print_trust_assumptions ag_fixed_pull_matches_symbolic_chunk

#axiomsClean ag_proof_quotation_link_nonvacuous
/--
info: Trust assumptions used by ag_proof_quotation_link_nonvacuous:
  none
-/
#guard_msgs in #print_trust_assumptions ag_proof_quotation_link_nonvacuous

end VeriTile.Bench.TileScale.AllGatherGemm.Proof.QuotationLink
