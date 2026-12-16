import VeriTile.Dist.FiniteRuns
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRing
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2A

/-!
# D4 (`moe_reduce_rs`) Issue #1938: Parametric Step Bounds for `OtherGeomRing` and `OtherGeomA2A`

Proves unconditional scheduler-choice upper bounds (`cs.length ≤ ...`) for every run of the
signed parametric D4 launches (`OtherGeomRing.ringLaunch` and `OtherGeomA2A.a2aLaunch`) over
arbitrary `G : D4Geom`, `persist : Bool`, `reach : ShmemReach`, `w : CellWrites`, `vals`,
and arbitrary initial `DistState` `s₀`.

* **No initialization premise (`ClearedRingFlags` / `ClearedA2AFlags`)** is needed: every
  transition strictly decreases a structural per-actor remaining-choice weight, and neither
  launch ever emits `.initiate` (so `pending = []` along every run).
* **Zero A21/A22 trust assumptions:** `#print_trust_assumptions` prints `none` for every
  theorem in this module.
* **Geometry dependence:** Each tile computation (`prodStoreSeg`, `ringComputeSeg`,
  `a2aScatterSeg`, `a2aHostSumSeg`) is one atomic `Segment` per CTA per chunk/round, so the
  choice bound is closed in `(G.numRanks, G.nChunks, G.numProdPerChunk, G.numRingCtas)` for
  ring and `(G.numRanks, G.nChunks, G.numProdPerChunk, G.numA2ACtas)` for A2A, independent of
  `G.tokensPerRank`, `G.topk`, `G.nPerChunk`, `G.blockM`, and `G.blockN`.
* **Relation to signed two-rank rows:** These bounds sit beside the signed two-rank compiled
  bounds (`RingConsumerComplete.run_length_le ≤ 120`, `A2AConsumerMeasure.run_length_le ≤ 104`);
  no launch, memory, event, or execution correspondence is claimed between the parametric
  whole-CTA launches and the compiled two-rank slices.
-/

namespace VeriTile.Bench.MoeReduceRS

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open scoped BigOperators

private theorem fireGroup_pending_eq {P : Type} {l : Launch P} {a : Agent}
    {m₁ m₂ : Machine} {xs : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m₁ xs m₂ vs)
    (hnoInit : ∀ x ∈ xs, ∀ tr, x.event ≠ .initiate tr) :
    m₂.pending = m₁.pending := by
  induction fg with
  | nil _ => rfl
  | @cons m x mem' pend' v xs' final' vs' _ _ _ fstep _ ih =>
    have hhead := hnoInit x List.mem_cons_self
    have htail : ∀ y ∈ xs', ∀ tr, y.event ≠ .initiate tr :=
      fun y hy => hnoInit y (List.mem_cons_of_mem x hy)
    have hp : pend' = m.pending := by
      cases fstep with
      | initiate _ tr _ => exact (hhead tr rfl).elim
      | _ => rfl
    rw [ih htail, hp]

/-! ## Parametric Ring Step Bound (`OtherGeomRing`) -/

namespace OtherGeomRing

noncomputable section

private abbrev RingWorker (G : D4Geom) :=
  (Fin G.numRanks × Fin G.nChunks × Fin G.numProdPerChunk) ⊕
  (Fin G.numRanks × Fin G.numRingCtas)

private def ringActor (G : D4Geom) : RingWorker G → Agent
  | .inl (r, ch, p) => prodAgent G r ch p
  | .inr (r, pid) => ringAgent G r pid

private theorem ringActor_inj {G : D4Geom} {i j : RingWorker G}
    (h : ringActor G i = ringActor G j) : i = j := by
  rcases i with ⟨r₁, ch₁, p₁⟩ | ⟨r₁, pid₁⟩ <;> rcases j with ⟨r₂, ch₂, p₂⟩ | ⟨r₂, pid₂⟩
  · obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; rfl
  · exact (prodAgent_ne_ringAgent r₁ ch₁ p₁ r₂ pid₂ h).elim
  · exact (prodAgent_ne_ringAgent r₂ ch₂ p₂ r₁ pid₁ h.symm).elim
  · obtain ⟨rfl, rfl⟩ := ringAgent_inj h; rfl

private def ringAfterChunk (G : D4Geom) (ch : Fin G.nChunks) : Nat :=
  (G.nChunks - 1 - ch.val) * (8 * G.numRanks) + 1

private def ringAfterRound (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  (G.numRanks - 1 - rid.val) * 8 + ringAfterChunk G ch

private def ringRemaining (G : D4Geom) : RingPC G → Nat
  | .prodStore => 5
  | .prodSetFlag => 3
  | .prodResetCnt => 1
  | .prodDone => 1
  | .ringWaitFlag ch => 8 * G.numRanks + ringAfterChunk G ch
  | .ringWaitSig ch rid => 8 + ringAfterRound G ch rid
  | .ringCompute ch rid => 6 + ringAfterRound G ch rid
  | .ringFence ch rid => 4 + ringAfterRound G ch rid
  | .ringSignal ch rid => 2 + ringAfterRound G ch rid
  | .ringDone => 1

private theorem ringRemaining_pos (G : D4Geom) (pc : RingPC G) : 0 < ringRemaining G pc := by
  cases pc <;> simp [ringRemaining, ringAfterChunk, ringAfterRound]

private theorem ringRemaining_nextPC (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    ringRemaining G (ringNextPC G ch rid) = ringAfterRound G ch rid := by
  unfold ringNextPC
  by_cases hrid : rid.val + 1 < G.numRanks
  · simp only [hrid, ↓reduceDIte, ringRemaining, ringAfterRound]
    have hsub : G.numRanks - 1 - rid.val = (G.numRanks - 1 - (rid.val + 1)) + 1 := by omega
    rw [hsub, Nat.add_mul, Nat.one_mul]; omega
  · simp only [hrid, ↓reduceDIte]
    have hrid0 : G.numRanks - 1 - rid.val = 0 := by have := rid.isLt; omega
    by_cases hch : ch.val + 1 < G.nChunks
    · simp only [hch, ↓reduceDIte, ringRemaining, ringAfterRound, ringAfterChunk, hrid0,
        Nat.zero_mul, Nat.zero_add]
      have hsub : G.nChunks - 1 - ch.val = (G.nChunks - 1 - (ch.val + 1)) + 1 := by omega
      rw [hsub, Nat.add_mul, Nat.one_mul]; omega
    · simp only [hch, ↓reduceDIte, ringRemaining, ringAfterRound, ringAfterChunk, hrid0,
        Nat.zero_mul, Nat.zero_add]
      have hch0 : G.nChunks - 1 - ch.val = 0 := by have := ch.isLt; omega
      rw [hch0]; simp

private def ringLongest (G : D4Geom) : RingWorker G → (List (Option MemCell) → RingPC G) → Nat
  | .inl _, k => ringRemaining G (k [some (.of .nat (G.numProdPerChunk - 1))])
  | .inr _, k => ringRemaining G (k [some (.of .nat (G.numRingCtas - 1))])

private def ringCost (G : D4Geom) (w : RingWorker G) : Option (Cursor (RingPC G)) → Nat
  | some (.ready pc) => ringRemaining G pc
  | some (.waiting _ _ k) => 1 + ringLongest G w k
  | none => 0

private def ringLegal (G : D4Geom) (w : RingWorker G) : Option (Cursor (RingPC G)) → Prop
  | some (.waiting e es k) =>
    (∀ x ∈ e :: es, ∀ tr, x.event ≠ .initiate tr) ∧
    ∀ vs, ringRemaining G (k vs) ≤ ringLongest G w k
  | _ => True

private theorem prodCntCont_longest (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) :
    ringLongest G (.inl (r, ch, p)) (prodCntCont G) = 3 := by
  simp [ringLongest, prodCntCont, MemCell.of, Nat.sub_add_cancel G.hProd, ringRemaining]

private theorem prodCntCont_le (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) (vs : List (Option MemCell)) :
    ringRemaining G (prodCntCont G vs) ≤ ringLongest G (.inl (r, ch, p)) (prodCntCont G) := by
  rw [prodCntCont_longest]
  unfold prodCntCont
  split
  · split <;> simp [ringRemaining]
  · simp [ringRemaining]

private theorem rsCntCont_longest (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    ringLongest G (.inr (r, pid)) (rsCntCont G ch rid) = 4 + ringAfterRound G ch rid := by
  simp [ringLongest, rsCntCont, MemCell.of, Nat.sub_add_cancel G.hRingCtas, ringRemaining]

private theorem rsCntCont_le (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (ch : Fin G.nChunks) (rid : Fin G.numRanks) (vs : List (Option MemCell)) :
    ringRemaining G (rsCntCont G ch rid vs) ≤ ringLongest G (.inr (r, pid)) (rsCntCont G ch rid) := by
  rw [rsCntCont_longest]
  unfold rsCntCont
  split
  · split
    · simp [ringRemaining]
    · rw [ringRemaining_nextPC]; omega
  · rw [ringRemaining_nextPC]; omega

private theorem ringNextCost (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (i : RingWorker G) (pc : RingPC G) (mem : DistState) :
    let after := (((ringLaunch G persist reach w vals).program (ringActor G i)).next pc mem).cursor
    ringLegal G i after ∧ ringCost G i after < ringRemaining G pc := by
  rcases i with ⟨r, ch, p⟩ | ⟨r, pid⟩
  · simp only [ringActor, ringLaunch_prog_prod, prodProg]
    cases pc with
    | prodStore =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [cntRmwEm] at he,
               prodCntCont_le G r ch p⟩, ?_⟩
      simp only [Next.cursor, ringCost, prodCntCont_longest, ringRemaining]
      omega
    | prodSetFlag =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [flagSetEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp [Next.cursor, ringCost, ringLongest, ringRemaining]
    | _ =>
      exact ⟨trivial, ringRemaining_pos G _⟩
  · simp only [ringActor, ringLaunch_prog_ring, ringProg]
    cases pc with
    | ringWaitFlag ch =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [waitFlagEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp only [Next.cursor, ringCost, ringLongest, ringRemaining, ringAfterRound]
      have hR := G.hRanks
      have hmul : 8 * G.numRanks = 8 + (G.numRanks - 1) * 8 := by
        have : G.numRanks = (G.numRanks - 1) + 1 := by omega
        conv_lhs => rw [this, Nat.mul_add, Nat.mul_one, Nat.mul_comm]
        omega
      omega
    | ringWaitSig ch rid =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [waitSigEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp only [Next.cursor, ringCost, ringLongest, ringRemaining]
      omega
    | ringCompute ch rid =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [rsCntRmwEm] at he,
               rsCntCont_le G r pid ch rid⟩, ?_⟩
      simp only [Next.cursor, ringCost, rsCntCont_longest, ringRemaining]
      omega
    | ringFence ch rid =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [fenceEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp only [Next.cursor, ringCost, ringLongest, ringRemaining]
      omega
    | ringSignal ch rid =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [sigSetEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp only [Next.cursor, ringCost, ringLongest]
      rw [ringRemaining_nextPC]
      simp only [ringRemaining]
      omega
    | _ =>
      exact ⟨trivial, ringRemaining_pos G _⟩

private def RingSupported (G : D4Geom) (c : Config (RingPC G)) : Prop :=
  c.pending = [] ∧
  (∀ i : RingWorker G, ringLegal G i (c.pc (ringActor G i))) ∧
  (∀ a, (c.pc a).isSome → ∃ i : RingWorker G, ringActor G i = a)

private def ringWeight (G : D4Geom) (c : Config (RingPC G)) : Nat :=
  ∑ i : RingWorker G, ringCost G i (c.pc (ringActor G i))

private theorem ringActor_step {G : D4Geom} {s : Config (RingPC G)} {a : Agent}
    (good : RingSupported G s) (i : RingWorker G) (hi : ringActor G i = a)
    (after : Option (Cursor (RingPC G))) (hlegal : ringLegal G i after)
    (m : Machine) (hpend : m.pending = [])
    (hdrop : ringCost G i after < ringCost G i (s.pc a)) :
    RingSupported G ⟨m, Function.update s.pc a after⟩ ∧
      ringWeight G ⟨m, Function.update s.pc a after⟩ < ringWeight G s := by
  subst hi
  refine ⟨⟨hpend, ?_, ?_⟩, ?_⟩
  · intro j
    by_cases hje : j = i
    · subst hje; simp only [Function.update_self]; exact hlegal
    · have hne : ringActor G j ≠ ringActor G i := fun h => hje (ringActor_inj h)
      simp only [Function.update_of_ne hne]; exact good.2.1 j
  · intro b hb
    by_cases hbe : b = ringActor G i
    · exact ⟨i, hbe.symm⟩
    · simp only [Function.update_of_ne hbe] at hb
      exact good.2.2 b hb
  · unfold ringWeight
    apply Finset.sum_lt_sum
    · intro j _
      by_cases hje : j = i
      · subst hje; simp only [Function.update_self]; exact Nat.le_of_lt hdrop
      · have hne : ringActor G j ≠ ringActor G i := fun h => hje (ringActor_inj h)
        simp only [Function.update_of_ne hne]; exact le_rfl
    · exact ⟨i, Finset.mem_univ _, by simp only [Function.update_self]; exact hdrop⟩

private theorem ringStep_drop {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s t : Config (RingPC G)} {ch : Choice}
    (good : RingSupported G s)
    (mv : step (ringLaunch G persist reach w vals) s ch t) :
    RingSupported G t ∧ ringWeight G t < ringWeight G s := by
  cases mv with
  | @segment a pc seg mem atPC =>
    obtain ⟨i, hi⟩ := good.2.2 a (by simp [atPC])
    have hnext := ringNextCost G persist reach w vals i pc s.mem
    have hdrop : ringCost G i (((ringLaunch G persist reach w vals).program a).next pc s.mem).cursor <
        ringCost G i (s.pc a) := by
      rw [atPC, ← hi]; exact hnext.2
    exact ringActor_step good i hi _ (hi ▸ hnext.1) _ good.1 hdrop
  | @fire a e es k final vs atPC _ grp =>
    obtain ⟨i, hi⟩ := good.2.2 a (by simp [atPC])
    have hleg := good.2.1 i
    rw [hi, atPC] at hleg
    have hpend : final.pending = [] := (fireGroup_pending_eq grp hleg.1).trans good.1
    have hdrop : ringCost G i (some (.ready (k vs))) < ringCost G i (s.pc a) := by
      rw [atPC]; simp only [ringCost]; have := hleg.2 vs; omega
    exact ringActor_step good i hi (some (.ready (k vs))) trivial final hpend hdrop
  | @deliver pre post o _ _ pend =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← pend, good.1] at this; cases this

/-- Scheduler-choice upper bound for every run of the signed parametric D4 ring launch
`ringLaunch`. Every producer CTA takes at most 5 choices and every ring consumer CTA takes
at most `8 * G.nChunks * G.numRanks + 1` choices. Holds unconditionally for every `G : D4Geom`,
both `persist` modes, every `reach`, every `CellWrites`, any input tensor `vals`, and any
initial `DistState` `s₀`, with zero trust assumptions (`none`). -/
theorem ringGeom_step_bound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤
      G.numRanks * (5 * G.nChunks * G.numProdPerChunk +
        G.numRingCtas * (8 * G.nChunks * G.numRanks + 1)) := by
  let start := (ringLaunch G persist reach w vals).initial s₀
  have hprod_pc (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
      start.pc (prodAgent G r ch p) = some (.ready .prodStore) := by
    show (Launch.initial (ringLaunch G persist reach w vals) s₀).pc (RingWho.prod r ch p).agent = _
    simp [Launch.initial, ringLaunch, ringWho?_agent]
  have hring_pc (r : Fin G.numRanks) (pid : Fin G.numRingCtas) :
      start.pc (ringAgent G r pid) = some (.ready (.ringWaitFlag ⟨0, G.nChunks_pos⟩)) := by
    show (Launch.initial (ringLaunch G persist reach w vals) s₀).pc (RingWho.ring r pid).agent = _
    simp [Launch.initial, ringLaunch, ringWho?_agent]
  have hgood : RingSupported G start := by
    refine ⟨rfl, ?_, ?_⟩
    · intro i
      rcases i with ⟨r, ch, p⟩ | ⟨r, pid⟩
      · simp [ringActor, hprod_pc, ringLegal]
      · simp [ringActor, hring_pc, ringLegal]
    · intro a ha
      simp only [start, Launch.initial, ringLaunch] at ha
      cases hw : ringWho? G a with
      | none => rw [hw] at ha; simp at ha
      | some who =>
        have ha' := eq_of_ringWho? hw
        cases who with
        | prod r ch p => exact ⟨.inl (r, ch, p), ha'.symm⟩
        | ring r pid => exact ⟨.inr (r, pid), ha'.symm⟩
  have hinit : ringWeight G start =
      G.numRanks * (5 * G.nChunks * G.numProdPerChunk +
        G.numRingCtas * (8 * G.nChunks * G.numRanks + 1)) := by
    unfold ringWeight RingWorker
    rw [Fintype.sum_sum_type]
    have hprod_sum :
        (∑ i : Fin G.numRanks × Fin G.nChunks × Fin G.numProdPerChunk,
          ringCost G (.inl i) (start.pc (ringActor G (.inl i)))) =
        G.numRanks * (5 * G.nChunks * G.numProdPerChunk) := by
      have heach (i : Fin G.numRanks × Fin G.nChunks × Fin G.numProdPerChunk) :
          ringCost G (.inl i) (start.pc (ringActor G (.inl i))) = 5 := by
        rcases i with ⟨r, ch, p⟩
        simp [ringActor, hprod_pc, ringCost, ringRemaining]
      simp [heach, Fintype.card_prod]
      ring
    have hring_sum :
        (∑ i : Fin G.numRanks × Fin G.numRingCtas,
          ringCost G (.inr i) (start.pc (ringActor G (.inr i)))) =
        G.numRanks * (G.numRingCtas * (8 * G.nChunks * G.numRanks + 1)) := by
      have hchunk : 8 * G.numRanks + (G.nChunks - 1) * (8 * G.numRanks) + 1 =
          8 * G.nChunks * G.numRanks + 1 := by
        have hC := G.hChunks
        have hsub : G.nChunks = (G.nChunks - 1) + 1 := by omega
        calc 8 * G.numRanks + (G.nChunks - 1) * (8 * G.numRanks) + 1
            = ((G.nChunks - 1) + 1) * (8 * G.numRanks) + 1 := by ring
          _ = G.nChunks * (8 * G.numRanks) + 1 := by rw [← hsub]
          _ = 8 * G.nChunks * G.numRanks + 1 := by ring
      have heach (i : Fin G.numRanks × Fin G.numRingCtas) :
          ringCost G (.inr i) (start.pc (ringActor G (.inr i))) =
            8 * G.nChunks * G.numRanks + 1 := by
        rcases i with ⟨r, pid⟩
        simp only [ringActor, hring_pc, ringCost, ringRemaining, ringAfterChunk, Nat.sub_zero]
        exact hchunk
      simp [heach, Fintype.card_prod]
      ring
    rw [hprod_sum, hring_sum, ← Nat.mul_add]
  refine Run.length_le_of_decreasing (fun s k => RingSupported G s ∧ ringWeight G s = k)
    ?_ run ⟨hgood, hinit⟩
  rintro s k ch t ⟨ok, rfl⟩ mv
  obtain ⟨next, lt⟩ := ringStep_drop ok mv
  exact ⟨_, lt, next, rfl⟩

/-- Two-rank specialization of `ringGeom_step_bound` matching the actor counts of the signed
two-rank compiled ring launch (`numRanks = 2`, `nChunks = 1`, `numProdPerChunk = 2`,
`numRingCtas = 2`): every run has at most `88` scheduler choices, which is at most the `#1802`
fixed bound `120` of `RingConsumerComplete.run_length_le`. -/
theorem ringGeom_step_bound_twoRanks (G : D4Geom)
    (hR : G.numRanks = 2) (hC : G.nChunks = 1) (hP : G.numProdPerChunk = 2) (hRC : G.numRingCtas = 2)
    (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤ 88 ∧ 88 ≤ 120 := by
  have h := ringGeom_step_bound G persist reach w vals s₀ run
  rw [hR, hC, hP, hRC] at h
  exact ⟨h, by omega⟩

end

#axiomsClean ringGeom_step_bound
#axiomsClean ringGeom_step_bound_twoRanks

/--
info: Trust assumptions used by ringGeom_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions ringGeom_step_bound

/--
info: Trust assumptions used by ringGeom_step_bound_twoRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions ringGeom_step_bound_twoRanks

end OtherGeomRing

/-! ## Parametric All-to-All Step Bound (`OtherGeomA2A`) -/

namespace OtherGeomA2A

open VeriTile.Bench.MoeReduceRS.OtherGeomRing (prodAgent prodAgent_inj)

noncomputable section

private abbrev A2AWorker (G : D4Geom) :=
  (Fin G.numRanks × Fin G.nChunks × Fin G.numProdPerChunk) ⊕
  (Fin G.numRanks × Fin G.numA2ACtas)

private def a2aActor (G : D4Geom) : A2AWorker G → Agent
  | .inl (r, ch, p) => prodAgent G r ch p
  | .inr (r, pid) => a2aAgent G r pid

private theorem a2aActor_inj {G : D4Geom} {i j : A2AWorker G}
    (h : a2aActor G i = a2aActor G j) : i = j := by
  rcases i with ⟨r₁, ch₁, p₁⟩ | ⟨r₁, pid₁⟩ <;> rcases j with ⟨r₂, ch₂, p₂⟩ | ⟨r₂, pid₂⟩
  · obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; rfl
  · exact (prodAgent_ne_a2aAgent r₁ ch₁ p₁ r₂ pid₂ h).elim
  · exact (prodAgent_ne_a2aAgent r₂ ch₂ p₂ r₁ pid₁ h.symm).elim
  · obtain ⟨rfl, rfl⟩ := a2aAgent_inj h; rfl

private def a2aIsZero {G : D4Geom} : A2AWorker G → Bool
  | .inl _ => false
  | .inr (_, pid) => pid.val == 0

private def a2aRemaining (G : D4Geom) (isZero : Bool) : A2APC G → Nat
  | .prodStore => 5
  | .prodSetFlag => 3
  | .prodResetCnt => 1
  | .prodDone => 1
  | .a2aInit => 2 * G.nChunks + (if isZero then 4 * G.numRanks + 7 else 5)
  | .a2aScatter ch => 2 * (G.nChunks - 1 - ch.val) + (if isZero then 4 * G.numRanks + 7 else 5)
  | .a2aBarSetFlag => if isZero then 4 * G.numRanks + 5 else 3
  | .a2aBarWait => 4 * G.numRanks + 3
  | .a2aK11Set q => (G.numRanks - q.val) * 2 + 2 * G.numRanks + 1
  | .a2aK11Clear q => (G.numRanks - q.val) * 2 + 1
  | .a2aHostSum => 1
  | .a2aDone => 1

private theorem a2aRemaining_pos (G : D4Geom) (isZero : Bool) (pc : A2APC G) :
    0 < a2aRemaining G isZero pc := by
  cases pc <;> cases isZero <;> simp [a2aRemaining]

private def a2aLongest (G : D4Geom) : A2AWorker G → (List (Option MemCell) → A2APC G) → Nat
  | .inl _, k => a2aRemaining G false (k [some (.of .nat (G.numProdPerChunk - 1))])
  | .inr (_, pid), k => a2aRemaining G (pid.val == 0) (k [some (.of .nat (G.numA2ACtas - 1))])

private def a2aCost (G : D4Geom) (w : A2AWorker G) : Option (Cursor (A2APC G)) → Nat
  | some (.ready pc) => a2aRemaining G (a2aIsZero w) pc
  | some (.waiting _ _ k) => 1 + a2aLongest G w k
  | none => 0

private def a2aLegal (G : D4Geom) (w : A2AWorker G) : Option (Cursor (A2APC G)) → Prop
  | some (.waiting e es k) =>
    (∀ x ∈ e :: es, ∀ tr, x.event ≠ .initiate tr) ∧
    ∀ vs, a2aRemaining G (a2aIsZero w) (k vs) ≤ a2aLongest G w k
  | _ => True

private theorem a2aProdCntCont_longest (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) :
    a2aLongest G (.inl (r, ch, p)) (a2aProdCntCont G) = 3 := by
  simp [a2aLongest, a2aProdCntCont, MemCell.of, Nat.sub_add_cancel G.hProd, a2aRemaining]

private theorem a2aProdCntCont_le (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) (vs : List (Option MemCell)) :
    a2aRemaining G false (a2aProdCntCont G vs) ≤
      a2aLongest G (.inl (r, ch, p)) (a2aProdCntCont G) := by
  rw [a2aProdCntCont_longest]
  unfold a2aProdCntCont
  split
  · split <;> simp [a2aRemaining]
  · simp [a2aRemaining]

private theorem a2aBarAddCont_longest (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
    a2aLongest G (.inr (r, pid)) (a2aBarAddCont G pid) =
      if (pid.val == 0) then 4 * G.numRanks + 5 else 3 := by
  simp [a2aLongest, a2aBarAddCont, MemCell.of, Nat.sub_add_cancel G.hA2ACtas, a2aRemaining]

private theorem a2aBarAddCont_le (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numA2ACtas)
    (vs : List (Option MemCell)) :
    a2aRemaining G (pid.val == 0) (a2aBarAddCont G pid vs) ≤
      a2aLongest G (.inr (r, pid)) (a2aBarAddCont G pid) := by
  rw [a2aBarAddCont_longest]
  unfold a2aBarAddCont
  split
  · split
    · simp [a2aRemaining]
    · by_cases hz : (pid.val == 0) = true <;> simp [hz, a2aRemaining]
  · by_cases hz : (pid.val == 0) = true <;> simp [hz, a2aRemaining]

private theorem a2aNextCost (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (i : A2AWorker G) (pc : A2APC G) (mem : DistState) :
    let after := (((a2aLaunch G persist reach w vals).program (a2aActor G i)).next pc mem).cursor
    a2aLegal G i after ∧ a2aCost G i after < a2aRemaining G (a2aIsZero i) pc := by
  rcases i with ⟨r, ch, p⟩ | ⟨r, pid⟩
  · simp only [a2aActor, a2aLaunch_prog_prod, a2aProdProg, a2aIsZero]
    cases pc with
    | prodStore =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [a2aCntRmwEm] at he,
               a2aProdCntCont_le G r ch p⟩, ?_⟩
      simp only [Next.cursor, a2aCost, a2aProdCntCont_longest, a2aRemaining]
      omega
    | prodSetFlag =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [a2aFlagSetEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp [Next.cursor, a2aCost, a2aLongest, a2aRemaining]
    | _ =>
      exact ⟨trivial, a2aRemaining_pos G false _⟩
  · simp only [a2aActor, a2aLaunch_prog_a2a, a2aConsumerProg, a2aIsZero]
    cases pc with
    | a2aInit =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [a2aWaitFlagEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      have hC := G.hChunks
      simp only [Next.cursor, a2aCost, a2aLongest, a2aRemaining, Nat.sub_zero]
      cases (pid.val == 0) <;> simp <;> omega
    | a2aScatter ch =>
      by_cases hch : ch.val + 1 < G.nChunks
      · simp only [hch, ↓reduceDIte]
        refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [a2aWaitFlagEm] at he,
                 fun _ => le_rfl⟩, ?_⟩
        simp only [Next.cursor, a2aCost, a2aLongest, a2aRemaining]
        cases (pid.val == 0) <;> simp <;> omega
      · simp only [hch, ↓reduceDIte]
        refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [a2aBarAddEm] at he,
                 a2aBarAddCont_le G r pid⟩, ?_⟩
        simp only [Next.cursor, a2aCost, a2aBarAddCont_longest, a2aRemaining]
        have hch0 : G.nChunks - 1 - ch.val = 0 := by have := ch.isLt; omega
        rw [hch0]
        by_cases hz : (pid.val == 0) = true
        · simp [hz]; omega
        · simp [hz]
    | a2aBarSetFlag =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [a2aBarSetEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp only [Next.cursor, a2aCost, a2aLongest]
      by_cases hz : (pid.val == 0) = true
      · simp [hz, a2aRemaining]; omega
      · simp [hz, a2aRemaining]
    | a2aBarWait =>
      refine ⟨⟨fun x hx tr he => by simp at hx; subst hx; simp [a2aBarWaitEm] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp only [Next.cursor, a2aCost, a2aLongest, a2aRemaining, Nat.sub_zero]
      omega
    | a2aK11Set q =>
      refine ⟨⟨fun x hx tr he => by
                 simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
                 rcases hx with rfl | rfl <;> simp [k11SetHead, k11SetTail] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp only [Next.cursor, a2aCost, a2aLongest, a2aNextK11SetPC]
      by_cases hq : q.val + 1 < G.numRanks
      · simp only [hq, ↓reduceDIte, a2aRemaining]; omega
      · have hq1 : G.numRanks - q.val = 1 := by have := q.isLt; omega
        simp only [hq, ↓reduceDIte, a2aRemaining, Nat.sub_zero, hq1]; omega
    | a2aK11Clear q =>
      refine ⟨⟨fun x hx tr he => by
                 simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
                 rcases hx with rfl | rfl <;> simp [k11ClrHead, k11ClrTail] at he,
               fun _ => le_rfl⟩, ?_⟩
      simp only [Next.cursor, a2aCost, a2aLongest, a2aNextK11ClrPC]
      by_cases hq : q.val + 1 < G.numRanks
      · simp only [hq, ↓reduceDIte, a2aRemaining]; omega
      · have hq1 : G.numRanks - q.val = 1 := by have := q.isLt; omega
        simp only [hq, ↓reduceDIte, a2aRemaining, hq1]; omega
    | _ =>
      exact ⟨trivial, a2aRemaining_pos G (pid.val == 0) _⟩

private def A2ASupported (G : D4Geom) (c : Config (A2APC G)) : Prop :=
  c.pending = [] ∧
  (∀ i : A2AWorker G, a2aLegal G i (c.pc (a2aActor G i))) ∧
  (∀ a, (c.pc a).isSome → ∃ i : A2AWorker G, a2aActor G i = a)

private def a2aWeight (G : D4Geom) (c : Config (A2APC G)) : Nat :=
  ∑ i : A2AWorker G, a2aCost G i (c.pc (a2aActor G i))

private theorem a2aActor_step {G : D4Geom} {s : Config (A2APC G)} {a : Agent}
    (good : A2ASupported G s) (i : A2AWorker G) (hi : a2aActor G i = a)
    (after : Option (Cursor (A2APC G))) (hlegal : a2aLegal G i after)
    (m : Machine) (hpend : m.pending = [])
    (hdrop : a2aCost G i after < a2aCost G i (s.pc a)) :
    A2ASupported G ⟨m, Function.update s.pc a after⟩ ∧
      a2aWeight G ⟨m, Function.update s.pc a after⟩ < a2aWeight G s := by
  subst hi
  refine ⟨⟨hpend, ?_, ?_⟩, ?_⟩
  · intro j
    by_cases hje : j = i
    · subst hje; simp only [Function.update_self]; exact hlegal
    · have hne : a2aActor G j ≠ a2aActor G i := fun h => hje (a2aActor_inj h)
      simp only [Function.update_of_ne hne]; exact good.2.1 j
  · intro b hb
    by_cases hbe : b = a2aActor G i
    · exact ⟨i, hbe.symm⟩
    · simp only [Function.update_of_ne hbe] at hb
      exact good.2.2 b hb
  · unfold a2aWeight
    apply Finset.sum_lt_sum
    · intro j _
      by_cases hje : j = i
      · subst hje; simp only [Function.update_self]; exact Nat.le_of_lt hdrop
      · have hne : a2aActor G j ≠ a2aActor G i := fun h => hje (a2aActor_inj h)
        simp only [Function.update_of_ne hne]; exact le_rfl
    · exact ⟨i, Finset.mem_univ _, by simp only [Function.update_self]; exact hdrop⟩

private theorem a2aStep_drop {G : D4Geom} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s t : Config (A2APC G)} {ch : Choice}
    (good : A2ASupported G s)
    (mv : step (a2aLaunch G persist reach w vals) s ch t) :
    A2ASupported G t ∧ a2aWeight G t < a2aWeight G s := by
  cases mv with
  | @segment a pc seg mem atPC =>
    obtain ⟨i, hi⟩ := good.2.2 a (by simp [atPC])
    have hnext := a2aNextCost G persist reach w vals i pc s.mem
    have hdrop : a2aCost G i (((a2aLaunch G persist reach w vals).program a).next pc s.mem).cursor <
        a2aCost G i (s.pc a) := by
      rw [atPC, ← hi]; exact hnext.2
    exact a2aActor_step good i hi _ (hi ▸ hnext.1) _ good.1 hdrop
  | @fire a e es k final vs atPC _ grp =>
    obtain ⟨i, hi⟩ := good.2.2 a (by simp [atPC])
    have hleg := good.2.1 i
    rw [hi, atPC] at hleg
    have hpend : final.pending = [] := (fireGroup_pending_eq grp hleg.1).trans good.1
    have hdrop : a2aCost G i (some (.ready (k vs))) < a2aCost G i (s.pc a) := by
      rw [atPC]; simp only [a2aCost]; have := hleg.2 vs; omega
    exact a2aActor_step good i hi (some (.ready (k vs))) trivial final hpend hdrop
  | @deliver pre post o _ _ pend =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← pend, good.1] at this; cases this

/-- Scheduler-choice upper bound for every run of the signed parametric D4 all-to-all launch
`a2aLaunch`. Every producer CTA takes at most 5 choices, CTA `0` on each rank takes at most
`2 * G.nChunks + 4 * G.numRanks + 7` choices, and each nonzero A2A CTA takes at most
`2 * G.nChunks + 5` choices, summing (for `G.numA2ACtas ≥ 1`) to
`G.numRanks * (5 * G.nChunks * G.numProdPerChunk + G.numA2ACtas * (2 * G.nChunks + 5) + 4 * G.numRanks + 2)`.
Holds unconditionally for every `G : D4Geom`, both `persist` modes, every `reach`, every
`CellWrites`, any input tensor `vals`, and any initial `DistState` `s₀`, with zero trust
assumptions (`none`). -/
theorem a2aGeom_step_bound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤
      G.numRanks * (5 * G.nChunks * G.numProdPerChunk +
        G.numA2ACtas * (2 * G.nChunks + 5) + 4 * G.numRanks + 2) := by
  let start := (a2aLaunch G persist reach w vals).initial s₀
  have hprod_pc (r : Fin G.numRanks) (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
      start.pc (prodAgent G r ch p) = some (.ready .prodStore) := by
    show (Launch.initial (a2aLaunch G persist reach w vals) s₀).pc (A2AWho.prod r ch p).agent = _
    simp [Launch.initial, a2aLaunch, a2aWho?_agent]
  have ha2a_pc (r : Fin G.numRanks) (pid : Fin G.numA2ACtas) :
      start.pc (a2aAgent G r pid) = some (.ready .a2aInit) := by
    show (Launch.initial (a2aLaunch G persist reach w vals) s₀).pc (A2AWho.a2a r pid).agent = _
    simp [Launch.initial, a2aLaunch, a2aWho?_agent]
  have hgood : A2ASupported G start := by
    refine ⟨rfl, ?_, ?_⟩
    · intro i
      rcases i with ⟨r, ch, p⟩ | ⟨r, pid⟩
      · simp [a2aActor, hprod_pc, a2aLegal]
      · simp [a2aActor, ha2a_pc, a2aLegal]
    · intro a ha
      simp only [start, Launch.initial, a2aLaunch] at ha
      cases hw : a2aWho? G a with
      | none => rw [hw] at ha; simp at ha
      | some who =>
        have ha' := eq_of_a2aWho? hw
        cases who with
        | prod r ch p => exact ⟨.inl (r, ch, p), ha'.symm⟩
        | a2a r pid => exact ⟨.inr (r, pid), ha'.symm⟩
  have hinit : a2aWeight G start =
      G.numRanks * (5 * G.nChunks * G.numProdPerChunk +
        G.numA2ACtas * (2 * G.nChunks + 5) + 4 * G.numRanks + 2) := by
    unfold a2aWeight A2AWorker
    rw [Fintype.sum_sum_type]
    have hprod_sum :
        (∑ i : Fin G.numRanks × Fin G.nChunks × Fin G.numProdPerChunk,
          a2aCost G (.inl i) (start.pc (a2aActor G (.inl i)))) =
        G.numRanks * (5 * G.nChunks * G.numProdPerChunk) := by
      have heach (i : Fin G.numRanks × Fin G.nChunks × Fin G.numProdPerChunk) :
          a2aCost G (.inl i) (start.pc (a2aActor G (.inl i))) = 5 := by
        rcases i with ⟨r, ch, p⟩
        simp [a2aActor, hprod_pc, a2aCost, a2aRemaining]
      simp [heach, Fintype.card_prod]
      ring
    have ha2a_sum :
        (∑ i : Fin G.numRanks × Fin G.numA2ACtas,
          a2aCost G (.inr i) (start.pc (a2aActor G (.inr i)))) =
        G.numRanks * (G.numA2ACtas * (2 * G.nChunks + 5) + 4 * G.numRanks + 2) := by
      rw [Fintype.sum_prod_type]
      have hrank (r : Fin G.numRanks) :
          (∑ pid : Fin G.numA2ACtas,
            a2aCost G (.inr (r, pid)) (start.pc (a2aActor G (.inr (r, pid))))) =
          G.numA2ACtas * (2 * G.nChunks + 5) + 4 * G.numRanks + 2 := by
        let p0 : Fin G.numA2ACtas := ⟨0, G.numA2ACtas_pos⟩
        have hsplit (pid : Fin G.numA2ACtas) :
            a2aCost G (.inr (r, pid)) (start.pc (a2aActor G (.inr (r, pid)))) =
              (2 * G.nChunks + 5) + (if pid = p0 then 4 * G.numRanks + 2 else 0) := by
          simp only [a2aActor, ha2a_pc, a2aCost, a2aIsZero, a2aRemaining]
          by_cases hz : pid = p0
          · subst hz; simp [p0]; omega
          · have hne : pid.val ≠ 0 := fun h => hz (Fin.ext h)
            simp [hz, hne]
        simp_rw [hsplit]
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            smul_eq_mul, Finset.sum_ite_eq' (Finset.univ : Finset (Fin G.numA2ACtas)) p0]
        simp [Nat.add_assoc]
      simp [hrank]
    rw [hprod_sum, ha2a_sum, ← Nat.mul_add]
    ring
  refine Run.length_le_of_decreasing (fun s k => A2ASupported G s ∧ a2aWeight G s = k)
    ?_ run ⟨hgood, hinit⟩
  rintro s k ch t ⟨ok, rfl⟩ mv
  obtain ⟨next, lt⟩ := a2aStep_drop ok mv
  exact ⟨_, lt, next, rfl⟩

/-- Two-rank specialization of `a2aGeom_step_bound` matching the CTA count of the signed
two-rank compiled A2A launch (`numRanks = 2`, `nChunks = 1`, `numProdPerChunk = 2`,
`numA2ACtas = 1`): every run has at most `54` scheduler choices, which is at most the `#1802`
fixed bound `104` of `A2AConsumerMeasure.run_length_le`. -/
theorem a2aGeom_step_bound_twoRanks (G : D4Geom)
    (hR : G.numRanks = 2) (hC : G.nChunks = 1) (hP : G.numProdPerChunk = 2) (hAC : G.numA2ACtas = 1)
    (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤ 54 ∧ 54 ≤ 104 := by
  have h := a2aGeom_step_bound G persist reach w vals s₀ run
  rw [hR, hC, hP, hAC] at h
  exact ⟨h, by omega⟩

end

#axiomsClean a2aGeom_step_bound
#axiomsClean a2aGeom_step_bound_twoRanks

/--
info: Trust assumptions used by a2aGeom_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions a2aGeom_step_bound

/--
info: Trust assumptions used by a2aGeom_step_bound_twoRanks:
  none
-/
#guard_msgs in
#print_trust_assumptions a2aGeom_step_bound_twoRanks

end OtherGeomA2A

end VeriTile.Bench.MoeReduceRS

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numProdPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRingCtas,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.RingPC,
   VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringLaunch,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound ⊆
  [VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nChunks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.nPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numA2ACtas,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numProdPerChunk,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.numRanks,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.tokensPerRank,
   VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom.topk,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.A2APC,
   VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aLaunch,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach]
