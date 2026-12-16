import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled
import VeriTile.Dist.FiniteRuns

/-! #1786. A scheduler-choice bound for both compiled producer branches
interleaved with the compiled consumer CTAs in the two-rank D5 launch. -/

namespace VeriTile.Bench.MoeReduceAR.UnifiedCompiled
open VeriTile.Dist VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer
open private UniGhost UniGhost.fC UniGhost.rp RankProdGhost.stage
  UniInv UniInv.pendingU UniInv.dom UniInv.ctaPC UniInv.prodPC UniInv.prodStageLe UniInv.runC
  uniInv_init uniInv_step prodRemSteps prod_step_decreases prodCursorAtStage
  consInit_validInit liftCursorRight step_agent_det prod_ne_cta
  from bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled
open private RepGhost RepGhost.stage RepInvAt RepInvAt.valid RepInvAt.pcAt
  repInvAt_step repInv_of_run remSteps expectedCursor
  from bench.dist.moe.moe_reduce_ar.Proofs.RepairedSourceConsumer

/-- Decode the two stage scales from the actual unified cursors. Waiting
cursors precede their empty-result continuation's stage. In particular
the counter RMW's empty result gives stage 2, so its waiting stage is 1
regardless of the value later returned. Finished cursors exhaust either
budget by saturating subtraction. -/
private def readyStage : UnifiedPC → Nat
  | .inl .counter => 0
  | .inl .afterFirst => 2
  | .inl .afterLast => 3
  | .inl .reset => 5
  | .inr .start => 0
  | .inr .localReduce => 2
  | .inr .preWait => 4
  | .inr .afterPre => 6
  | .inr .poll0 => 8
  | .inr .poll1 => 10
  | .inr .postArrive => 12
  | .inr .postWait => 14
  | .inr .allreduce => 16

private def stageOf : Option (Cursor UnifiedPC) → Nat
  | none => 17
  | some (.ready pc) => readyStage pc
  | some (.waiting _ _ k) => readyStage (k []) - 1

private def producerFuel (s : Config UnifiedPC) : Nat :=
  (6 - stageOf (s.pc (prod 0 0))) + (6 - stageOf (s.pc (prod 0 1))) +
  (6 - stageOf (s.pc (prod 1 0))) + (6 - stageOf (s.pc (prod 1 1)))

private def consumerFuel (s : Config UnifiedPC) : Nat :=
  remSteps (fun r p => stageOf (s.pc (cta r p)))

variable {persistent : Bool} {inp : Inputs} {w : CellWrites} {init : DistState}
  {s t : Config UnifiedPC} {g : UniGhost}

private theorem producer_fuel_eq (inv : UniInv persistent inp w init s g) :
    producerFuel s = prodRemSteps g := by
  have eq (r k : Fin 2) :
      6 - stageOf (s.pc (prod r k)) = 6 - RankProdGhost.stage (UniGhost.rp g r) k := by
    rw [UniInv.prodPC inv r k]
    have h := UniInv.prodStageLe inv r k
    generalize RankProdGhost.stage (UniGhost.rp g r) k = i at *
    interval_cases i <;> rfl
  unfold producerFuel
  rw [eq, eq, eq, eq]
  rfl

private theorem consumer_fuel_eq (inv : UniInv persistent inp w init s g)
    {cg : RepGhost} (hi : RepInvAt w inp (consInit inp init) (UniGhost.fC g) cg) :
    consumerFuel s = remSteps (RepGhost.stage cg) := by
  unfold consumerFuel
  apply congrArg remSteps
  funext r p
  rw [UniInv.ctaPC inv r p, RepInvAt.pcAt hi r p]
  have h : RepGhost.stage cg r p ≤ 17 := (RepInvAt.valid hi r p).1
  generalize RepGhost.stage cg r p = i at *
  interval_cases i <;> rfl

private theorem consumer_decrease {sC tC : Config RepPC} {cg : RepGhost} {ch}
    (hi : RepInvAt w inp init sC cg) (mv : step (repairedLocalLaunch w) sC ch tC) :
    ∃ cg', RepInvAt w inp init tC cg' ∧ remSteps (RepGhost.stage cg') < remSteps (RepGhost.stage cg) := by
  obtain ⟨cg', after, mono, r, p, strict⟩ := repInvAt_step hi mv
  refine ⟨cg', after, ?_⟩
  have m00 := mono 0 0
  have m01 := mono 0 1
  have m10 := mono 1 0
  have m11 := mono 1 1
  have upper : RepGhost.stage cg' r p ≤ 17 := (RepInvAt.valid after r p).1
  fin_cases r <;> fin_cases p <;>
    simp only [remSteps, Fin.mk_one, Fin.zero_eta] at upper strict ⊢ <;> omega

/-- One scheduler choice affects a single family of cursors. The producer
progress witness uses the chosen actor, so agent determinism identifies
its successor with the actual one. The consumer projection provides an
actual step to which the all-schedules stage invariant applies. -/
private theorem unified_drop (hv : UnifiedValidInit init)
    (inv : UniInv persistent inp w init s g) {ch}
    (mv : step (unifiedLaunch persistent inp w) s ch t) :
    (∃ g', UniInv persistent inp w init t g') ∧
      producerFuel t + consumerFuel t < producerFuel s + consumerFuel s := by
  obtain ⟨a, chosen, live⟩ : ∃ a, ch = .agent a ∧ s.pc a ≠ none := by
    cases mv with
    | segment atPC => exact ⟨_, rfl, by simp [atPC]⟩
    | fire atPC => exact ⟨_, rfl, by simp [atPC]⟩
    | deliver pend =>
      rw [UniInv.pendingU inv] at pend
      simp at pend
  subst ch
  have same (b : Agent) (ne : b ≠ a) : t.pc b = s.pc b := by
    cases mv <;> exact Function.update_of_ne ne ..
  rcases UniInv.dom inv a live with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
  · have lt : RankProdGhost.stage (UniGhost.rp g r) k < 6 := by
      have le := UniInv.prodStageLe inv r k
      by_contra bad
      have done : RankProdGhost.stage (UniGhost.rp g r) k = 6 := by omega
      rw [UniInv.prodPC inv r k, done] at live
      exact live rfl
    obtain ⟨u, g', chosenStep, after, smaller⟩ := prod_step_decreases inv r k lt
    have eq := step_agent_det chosenStep mv
    subst u
    refine ⟨⟨g', after⟩, ?_⟩
    have unchanged : consumerFuel t = consumerFuel s := by
      unfold consumerFuel
      apply congrArg remSteps
      funext r' p'
      rw [same _ (prod_ne_cta r k r' p').symm]
    rw [unchanged, producer_fuel_eq inv, producer_fuel_eq after]
    exact Nat.add_lt_add_right smaller _
  · obtain ⟨g', after, projected⟩ := uniInv_step inv mv
    obtain ⟨cg, ci⟩ := repInv_of_run (consInit_validInit hv) (UniInv.runC inv)
    obtain ⟨cg', ci', smaller⟩ := consumer_decrease ci (projected r p rfl)
    refine ⟨⟨g', after⟩, ?_⟩
    have unchanged : producerFuel t = producerFuel s := by
      unfold producerFuel
      rw [same _ (prod_ne_cta 0 0 r p), same _ (prod_ne_cta 0 1 r p),
        same _ (prod_ne_cta 1 0 r p), same _ (prod_ne_cta 1 1 r p)]
    rw [unchanged, consumer_fuel_eq inv ci, consumer_fuel_eq after ci']
    exact Nat.add_lt_add_left smaller _

/-- Every prefix of the two-rank launch with four elected producers and
four compiled consumer CTAs takes at most 92 scheduler steps. The bound
allows six stages per producer and seventeen per consumer. It applies
to both repaired branches and does not count the full GEMM computation. -/
theorem unified_step_bound (persistent : Bool) (inp : Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedValidInit init) {sched f}
    (run : Run (unifiedLaunch persistent inp w)
      ((unifiedLaunch persistent inp w).initial init) sched f) :
    sched.length ≤ 92 := by
  let start := (unifiedLaunch persistent inp w).initial init
  apply le_trans (b := producerFuel start + consumerFuel start)
  · refine Run.length_le_of_decreasing
      (fun s k => (∃ g, UniInv persistent inp w init s g) ∧ k = producerFuel s + consumerFuel s)
      ?_ run ⟨⟨_, uniInv_init persistent inp w hv⟩, rfl⟩
    rintro s k ch t ⟨⟨g, inv⟩, rfl⟩ mv
    obtain ⟨after, drop⟩ := unified_drop hv inv mv
    exact ⟨_, drop, after, rfl⟩
  · unfold producerFuel consumerFuel remSteps
    omega

#axiomsClean producer_fuel_eq
#print_trust_assumptions producer_fuel_eq
#axiomsClean consumer_fuel_eq
#print_trust_assumptions consumer_fuel_eq
#axiomsClean consumer_decrease
#print_trust_assumptions consumer_decrease
#axiomsClean unified_drop
#print_trust_assumptions unified_drop
#axiomsClean unified_step_bound
#print_trust_assumptions unified_step_bound
end VeriTile.Bench.MoeReduceAR.UnifiedCompiled
