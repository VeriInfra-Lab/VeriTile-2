import bench.tilelang.overlap.allgather_gemm_proof.Ranked
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! K-S.3 (#292). Two scopes: arbitrary shapes at the level of timed tensor reads,
and the signed S4 judgment for the fixed K-S.2 launch. -/

namespace VeriTile.Bench.TileScale.AllGatherGemm.Proof

open VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.TileScale.AllGatherGemm.Kernels
open VeriTile.Bench.TileScale.AllGatherGemm.Contract

section Geometry

variable {R m K N : Nat}

/-- For each valid row, the inclusive interval in both fixed GEMM loops
contains its owner, even on a partial last tile or across a shard boundary. -/
theorem owner_covered (row : Fin (R * m)) (block : Nat) (pos : 0 < block) :
    let bounds := fixedOwnerInterval (row.val / block) block (R * m) m
    bounds.1 ≤ row.divNat.val ∧ row.divNat.val ≤ bounds.2 := by
  have lo := Nat.div_mul_le_self row.val block
  have hi : row.val < (row.val / block + 1) * block := by
    rw [Nat.add_mul, one_mul, Nat.mul_comm (row.val / block)]
    have := Nat.mod_add_div row.val block
    have := Nat.mod_lt row.val pos
    omega
  have h := lt_min hi row.isLt
  exact ⟨Nat.div_le_div_right lo, Nat.div_le_div_right (Nat.le_sub_one_of_lt h)⟩

/-- Per-cell pull completion, publication, successful tile wait and A-read
times. A column may have its own reader. All times are local to a single
dispatch, with zero-initialized flags and a single publication per chunk. -/
structure Times (R m K N : Nat) where
  pull : Fin R → Fin R → Fin m → Fin K → Nat
  signal : Fin R → Fin R → Nat
  acquire : Fin R → Nat → Fin N → Fin R → Nat
  readA : Fin R → Fin (R * m) → Fin N → Fin K → Nat

/-- In the projection a remote flag changes from 0 to 1 at publication.
The middle inequality is the successful EQ-1 test on that one-write slot. -/
structure Ordered (t : Times R m K N) (block : Nat) : Prop where
  publish : ∀ r q, q ≠ r → ∀ i k, t.pull r q i k < t.signal r q
  wait : ∀ r (row : Fin (R * m)) j q, q ≠ r →
    let pid := row.val / block
    let bounds := fixedOwnerInterval pid block (R * m) m
    bounds.1 ≤ q.val → q.val ≤ bounds.2 →
    t.signal r q < t.acquire r pid j q ∧ ∀ k, t.acquire r pid j q < t.readA r row j k

/-- A local row exists at bootstrap. A remote read before its copy sees
the previous contents, which may be arbitrary and differ on every PE. -/
noncomputable def overlap (t : Times R m K N)
    (A : RankTensor R (TileIndex [m, K])) (B : RankTensor R (TileIndex [K, N]))
    (old : RankTensor R (TileIndex [R * m, K])) : RankTensor R (TileIndex [R * m, N]) :=
  fun r ij =>
    let row := ij.1
    let q := row.divNat
    let i := row.modNat
    ∑ k : Fin K,
      (if q = r ∨ t.pull r q i k < t.readA r row ij.2.1 k then A q (i, k, PUnit.unit)
       else old r (row, k, PUnit.unit)) * B r (k, ij.2.1, PUnit.unit)

/-- All timings respecting the producer and the fixed inclusive wait loop
give the signed real-valued composition. Other chunks need not be ready. -/
theorem overlap_eq_allGatherGemm (t : Times R m K N) (block : Nat) (pos : 0 < block)
    (order : Ordered t block) (A : RankTensor R (TileIndex [m, K]))
    (B : RankTensor R (TileIndex [K, N])) (old : RankTensor R (TileIndex [R * m, K])) :
    overlap t A B old = VeriTile.Dist.allGatherGemm A B := by
  funext r ⟨row, j, u⟩
  cases u
  rw [allGatherGemm_eq, gemm_apply]
  apply Finset.sum_congr rfl
  intro k _
  have visible : row.divNat = r ∨
      t.pull r row.divNat row.modNat k < t.readA r row j k := by
    by_cases localRow : row.divNat = r
    · exact .inl localRow
    obtain ⟨lo, hi⟩ := owner_covered row block pos
    obtain ⟨sig, acq⟩ := order.wait r row j row.divNat localRow lo hi
    exact .inr (lt_trans (order.publish r row.divNat localRow row.modNat k)
      (lt_trans sig (acq k)))
  simp only [if_pos visible, allGather]

/-- The timing conditions are satisfiable for every shape. -/
theorem ordered_exists (R m K N block : Nat) : ∃ t : Times R m K N, Ordered t block :=
  ⟨⟨fun _ _ _ _ => 0, fun _ _ => 1, fun _ _ _ _ => 2, fun _ _ _ _ => 3⟩,
   fun _ _ _ _ _ => Nat.lt_succ_self _, fun _ _ _ _ _ _ _ => ⟨Nat.lt_succ_self _, fun _ => Nat.lt_succ_self _⟩⟩

/-- On rank 0 the tile [128,255] starts before the pull. The original
first-row test skips its wait. Other tiles read after the publication. -/
private def crossing : Times 2 129 1 1 where
  pull _ _ _ _ := 1
  signal _ _ := 2
  acquire _ _ _ _ := 3
  readA r row _ _ := if r = 0 ∧ row.val / 128 = 1 then 0 else 4

/-- The one-owner test allows this timing for every tile. The fixed
interval rejects it, and the first row on PE 1 gives 99 instead of 3. -/
theorem crossing_fails :
    (∀ (r : Fin 2) (row : Fin (2 * 129)) (q : Fin 2), q ≠ r →
      q.val = origOwnerRank (row.val / 128) 128 129 →
      crossing.signal r q < crossing.acquire r (row.val / 128) 0 q ∧
        crossing.acquire r (row.val / 128) 0 q < crossing.readA r row 0 0) ∧
    ¬ Ordered crossing 128 ∧
    overlap crossing (fun _ _ => 3) (fun _ _ => 1) (fun _ _ => 99) 0 (129, 0, PUnit.unit) = 99 ∧
    VeriTile.Dist.allGatherGemm (m := 129) (K := 1) (N := 1) (numRanks := 2)
      (fun _ _ => 3) (fun _ _ => 1) 0 (129, 0, PUnit.unit) = 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r row q remote owner
    have late : ¬ (r = 0 ∧ row.val / 128 = 1) := by
      rintro ⟨rfl, tile⟩
      rw [tile] at owner
      exact remote (Fin.ext owner)
    simp [crossing, late]
  · intro order
    have h := (order.wait 0 129 0 1 (by decide) (by decide) (by decide)).2 0
    exact absurd (show 3 < 0 from h) (by decide)
  · simp only [overlap, Fin.sum_univ_one, mul_one]
    exact if_neg (by decide)
  · rw [allGatherGemm_eq, gemm_apply]
    simp [allGather]

end Geometry

/-! ## Signed S4 launch. A pending cursor is distinct from a fired wait. -/

def remoteWait (r : Fin 2) : Emission :=
  ⟨gemmRemoteAgent r, .wait (.word (sigAddr r.val (otherRank r).val)) .eq 1
    (.atomic .sys .acquire), .noValue⟩

private def WaitInv (r : Fin 2) (c : Config AGPC) : Prop :=
  Occurrence.issued (gemmRemoteAgent r) (remoteWait r) ∈ c.history ∨
  c.pc (gemmRemoteAgent r) = some (.ready .gWait) ∨
  c.pc (gemmRemoteAgent r) = some (.waiting (remoteWait r) [] (fun _ => .gLdA0))

private theorem preserves_history {l : Launch AGPC} {a s xs f vs x}
    (fire : FireGroup l a s xs f vs) (h : x ∈ s.history) : x ∈ f.history := by
  induction fire with
  | nil => exact h
  | cons _ _ _ _ _ ih => exact ih (List.mem_append_left _ h)

private theorem wait_step {r : Fin 2} {s f : Config AGPC} {ch}
    (h : WaitInv r s) (st : step (agGemmLaunch fixedVariant) s ch f) : WaitInv r f := by
  cases st with
  | @segment a pc seg mem cursor =>
    rcases h with fired | pending
    · exact .inl (List.mem_append_left _ fired)
    by_cases same : gemmRemoteAgent r = a
    · subst same
      rcases pending with start | waiting
      · rw [start] at cursor
        cases cursor
        right; right
        simp only [Function.update_self]
        fin_cases r <;> rfl
      · rw [waiting] at cursor
        cases cursor
    · right
      simp only [Function.update_of_ne same]
      exact pending
  | @fire a x xs k final values cursor _ fire =>
    rcases h with fired | pending
    · exact .inl (preserves_history fire fired)
    by_cases same : gemmRemoteAgent r = a
    · subst same
      rcases pending with start | waiting
      · rw [start] at cursor
        cases cursor
      · rw [waiting] at cursor
        cases cursor
        cases fire with
        | cons _ _ _ _ rest => exact .inl (preserves_history rest (List.mem_append_right _ (by simp)))
    · right
      simp only [Function.update_of_ne same]
      exact pending
  | deliver =>
    rcases h with fired | pending
    · exact .inl (List.mem_append_left _ fired)
    · exact .inr pending

/-- In every complete run each remote CTA actually issued its acquire. -/
theorem remote_wait_fired {sched : Schedule} {f : Config AGPC}
    (run : Run (agGemmLaunch fixedVariant) ((agGemmLaunch fixedVariant).initial agInit) sched f)
    (done : Complete f) (r : Fin 2) :
    Occurrence.issued (gemmRemoteAgent r) (remoteWait r) ∈ f.history := by
  have inv : ∀ {s f : Config AGPC} {sched}, WaitInv r s →
      Run (agGemmLaunch fixedVariant) s sched f → WaitInv r f := by
    intro s f sched start steps
    induction steps with
    | nil => exact start
    | cons st _ ih => exact ih (wait_step start st)
  have start : WaitInv r ((agGemmLaunch fixedVariant).initial agInit) :=
    .inr (.inl (by fin_cases r <;> rfl))
  rcases inv start run with fired | h | h
  · exact fired
  · rw [done.1] at h; contradiction
  · rw [done.1] at h; contradiction

/-- The observable of the S4 launch reads the whole result, not just the
corrupted cell singled out by the negative control. -/
def correctOutput (f : Config AGPC) : Prop :=
  cTensorOfState f.mem = VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor

/-- S4 safety and the signed allgather-then-GEMM specification on the
repaired two-PE launch. Completion and continuation are separate claims. -/
theorem fixed_correct :
    ImplementsAll (agGemmLaunch fixedVariant) agInit (fun f =>
      correctOutput f ∧ agGemmPost f ∧
      ∀ r, Occurrence.issued (gemmRemoteAgent r) (remoteWait r) ∈ f.history) ∧
    Completes (agGemmLaunch fixedVariant) agInit ∧
    CanCompleteFromEveryPrefix (agGemmLaunch fixedVariant) agInit := by
  refine ⟨⟨agGemm_implementsAll.1, ?_⟩, agGemm_completes, agGemm_canCompleteFromEveryPrefix⟩
  intro sched f run done
  have post := agGemm_implementsAll.2 sched f run done
  refine ⟨?_, post, remote_wait_fired run done⟩
  unfold correctOutput
  funext r ⟨i, j, u⟩
  cases u
  fin_cases i <;> fin_cases j
  · exact agGemmPost_implies_allGatherGemm post r 0
  · exact agGemmPost_implies_allGatherGemm post r 1

/-- The two-rank claim uses the same CTA programs and payload cells,
with the advertised rank count corrected. Both waits fire in the
completing schedule and in every other complete schedule. -/
theorem twoRank_correct :
    RankJob 2 (agGemmLaunch fixedVariant) twoRankInit ∧
    ImplementsAll (agGemmLaunch fixedVariant) twoRankInit (fun f =>
      correctOutput f ∧ agGemmPost f ∧
      ∀ r, Occurrence.issued (gemmRemoteAgent r) (remoteWait r) ∈ f.history) ∧
    Completes (agGemmLaunch fixedVariant) twoRankInit ∧
    CanCompleteFromEveryPrefix (agGemmLaunch fixedVariant) twoRankInit := by
  refine ⟨twoRank_job _, ⟨twoRank_safe, ?_⟩, ?_, twoRank_progress⟩
  · intro sched f run done
    exact fixed_correct.1.2 sched (flipConfig f) (twoRank_run run) done
  · obtain ⟨sched, f, run, done⟩ := twoRank_progress [] _ (.nil _)
    exact ⟨sched, f, run, done, twoRank_safe.2.1 sched f run⟩

/-- A zero flag cannot discharge the fixed wait. In contrast the mutated
program can actually issue its first A load with that same flag still zero,
and the continuation captures the stale value 99. -/
theorem early_load :
    (¬ ∃ mem pend v, Fire (agGemmLaunch fixedVariant)
      ((agGemmLaunch fixedVariant).initial twoRankInit).toMachine (remoteWait 0) mem pend v) ∧
    ∃ f, Run (agGemmLaunch droppedWaitVariant) ((agGemmLaunch droppedWaitVariant).initial twoRankInit)
      [.agent (gemmRemoteAgent 0), .agent (gemmRemoteAgent 0)] f ∧
      f.mem.cell (sigAddr 0 1) = .of .nat 0 ∧
      f.pc (gemmRemoteAgent 0) = some (.ready (.gLdA1 99)) := by
  constructor
  · rintro ⟨mem, pend, v, h⟩
    unfold remoteWait at h
    cases h with
    | wait _ _ _ _ _ old read enabled =>
      change some 0 = some old at read
      cases read
      exact Nat.zero_ne_one enabled
  · let a := gemmRemoteAgent 0
    let l := agGemmLaunch droppedWaitVariant
    let s := l.initial twoRankInit
    let c : Config AGPC := { s with
      history := [.segment a ∅ ∅]
      pc := Function.update s.pc a ((l.program a).next .gLdA0 s.mem).cursor }
    have first : step l s (.agent a) c :=
      step.segment (l := l) (s := s) (a := a) (pc := AGPC.gLdA0) rfl rfl rfl
        (fun _ hp => by simp [l, agGemmLaunch, agProgram] at hp) rfl
    let x : Emission := ⟨a, .access .load (agAddr 0 1 0) .plain, .noValue⟩
    have next : c.pc a = some (.waiting x [] (fun vs =>
        .gLdA1 (match vs[0]?.join with
        | some cell => (cell.readAs .nat).getD 0
        | none => 0))) := by
      simp only [c, Function.update_self]
      rfl
    have fire : FireGroup l a c.toMachine [x]
        ⟨c.mem, c.history ++ [.issued a x], []⟩ [some (c.mem.cell (agAddr 0 1 0))] := by
      apply FireGroup.cons _ _ _ (.load a (agAddr 0 1 0) .plain) (.nil _)
      · rintro _ _ _ h
        simp [Event.accesses] at h
        rcases h with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, agAddr, l, agGemmLaunch, droppedWaitVariant]
      · intro _ p _ _
        rintro ⟨t, ht, _⟩
        exact Nat.lt_irrefl 0 ht
      · simp [PendingFence, c, s, Launch.initial]
    refine ⟨_, .cons first (.cons (.fire next ?_ fire) (.nil _)), rfl, ?_⟩
    · intro y hy
      obtain rfl := List.mem_singleton.mp hy
      simp [x, a, gemmRemoteAgent, Agent.within, Agent.cta?]
    · change Function.update c.pc a _ a = _
      rw [Function.update_self]
      rfl

/-- The failure is at the output postcondition itself, even if one ignores
the safety conjunct. The complete execution commits 1188 instead of 43. -/
theorem early_gemm_fails :
    (∃ sched f, Run (agGemmLaunch droppedWaitVariant) ((agGemmLaunch droppedWaitVariant).initial twoRankInit)
      sched f ∧ Complete f ∧ f.mem.cell (cAddr 0 1) = .of .nat 1188 ∧ ¬ correctOutput f) ∧
    ¬ ImplementsAll (agGemmLaunch droppedWaitVariant) twoRankInit correctOutput := by
  obtain ⟨sched, f, run, done, value, wrong⟩ := neg_droppedWait_corrupts_output
  have bad : ¬ correctOutput f := by
    intro eq
    exact wrong (congrFun (congrFun eq 0) _)
  have changed := flip_run (.nil _) run
  rw [flip_initial] at changed
  exact ⟨⟨sched, flipConfig f, changed, done, value, bad⟩,
    fun spec => bad (spec.2 sched (flipConfig f) changed done)⟩

#axiomsClean owner_covered
#axiomsClean ordered_exists
#axiomsClean overlap_eq_allGatherGemm
#axiomsClean crossing_fails
#axiomsClean remote_wait_fired
#axiomsClean fixed_correct
#axiomsClean twoRank_correct
#axiomsClean early_load
#axiomsClean early_gemm_fails

#print_trust_assumptions overlap_eq_allGatherGemm
#print_trust_assumptions crossing_fails
#print_trust_assumptions fixed_correct
#print_trust_assumptions twoRank_correct
#print_trust_assumptions early_load
#print_trust_assumptions early_gemm_fails

end VeriTile.Bench.TileScale.AllGatherGemm.Proof
