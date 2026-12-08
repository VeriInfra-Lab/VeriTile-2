import bench.dist.moe.moe_reduce_rs.Proofs.Distributed
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Negative Witnesses (`#187`)

Two concrete counterexamples proving why BOTH repairs in `moe_reduce_rs_fixed.py`
are necessary for the D4 full-mesh launch `launch repair reach w vals`:

1. `stale_flag_allows_early_scatter` and `stale_flag_not_drf` (unrepaired host
   stream-wait order `:920` before `:945`, leaving stale `flagAddr 0 0 = 1`):
   - In 3 steps, `cons 0 0` passes `consWaitEmit 0 0` and scatters stale GEMM
     sentinels `a0 + b0`, `a1 + b1` into `symmAddr 0 0 0/1` before any producer
     CTA executes.
   - Taking a 4th step (`prod 0 0 0` storing `gemmAddr 0 0 0 0/1`) exhibits a
     reachable `DataRace` on `gemmAddr 0 0 0 0`, proving `¬ DRF`.

2. `original_release_counter_not_drf` (unrepaired producer counter ADD `:243`/`:324`
   with `repair = Bool.false`, GPU `.release` order instead of decision `cs` `.acqRel`):
   - From ANY `ClearedD4Flags s₀`, a 7-step run of `launch Bool.false reach w vals`
     executes `prod 0 0 0` (store + `.gpu .release` RMW returning `0`), then
     `prod 0 0 1` (store + `.gpu .release` RMW returning `1` + flag SET + plain
     counter reset `:246`/`:327`).
   - Because `.release` is not acquiring (`MemOrder.acquires .release = false`),
     no `HB` edge crosses from `prod 0 0 0` (`idx 1`) to `prod 0 0 1` (`idx 6`),
     yielding a `DataRace` on `cntAddr 0 0` and proving
     `¬ DRF (launch Bool.false reach w vals) s₀` for every `reach`, `w`, `vals`.
-/
namespace VeriTile.Bench.MoeReduceRS.Distributed

open VeriTile.Triton VeriTile.Dist

private theorem not_inFlight_empty_trace (p : Addr) : ¬ InFlight ([] : Trace) p := by
  rintro ⟨t, hpos, _⟩
  simp [Transfer.pending] at hpos

private theorem not_inFlight_of_no_init_list {h : List Occurrence}
    (hNo : ∀ x ∈ h, ∀ t, x.event? ≠ some (x.owner, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro y hy
    rw [List.mem_filterMap] at hy
    obtain ⟨x, hx, hxe⟩ := hy
    have howner : y.1 = x.owner := by
      cases x <;> simp [Occurrence.event?, Occurrence.owner] at hxe ⊢
      · exact (congrArg Prod.fst hxe).symm
      · exact (congrArg Prod.fst hxe).symm
    intro heq
    have hye : y = (x.owner, .initiate t) := Prod.ext howner (by simpa using heq)
    rw [hye] at hxe
    exact hNo x hx t hxe
  simp [Transfer.pending, hzero] at hpos

private theorem not_pendingFence_nil {m : Machine} (h : m.pending = []) (x : Emission) :
    ¬ PendingFence m x := by
  simp [PendingFence, h]

private theorem acc_local_neg {a : Agent} {p : Addr} {r : Fin 2}
    (hr : a.rankOf = r.val) (hp : p.space = .global r.val) :
    AccessibleAt isSymm a p := by
  simp [AccessibleAt, Accessible, hp, hr]

private theorem acc_symm_neg (a : Agent) (d src c : Fin 2) :
    AccessibleAt isSymm a (symmAddr d src c) := by
  simp [AccessibleAt, Accessible, symmAddr, isSymm]

private theorem readBF16Real?_of_neg (x : ℝ) : readBF16Real? (.of .bf16 (some x)) = some x := by
  simp [readBF16Real?, MemCell.readAs, MemCell.of]

private theorem count?_word_of_neg (l : Launch PC) (m : Machine) (p : Addr) (n : Nat)
    (h : m.mem.cell p = .of .nat n) :
    m.count? l.initialCount (.word p) = some n := by
  dsimp [Machine.count?]
  rw [h]
  rfl

private theorem within_self_cta_neg (c : Cta) : Agent.within (.cta c) (.cta c) := rfl

private theorem start_prod (repair : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (r g s : Fin 2) :
    (launch repair reach w vals).start (prod r g s) = some .prodStore := by
  simp [launch, prodLookup_prod]

private theorem start_cons (repair : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (r g : Fin 2) :
    (launch repair reach w vals).start (cons r g) = some .consWait := by
  simp [launch, prodLookup_cons, consLookup_cons]

/-! ## Negative 1: Stale `flagAddr 0 0 = 1` (unrepaired host `:920` before `:945`) -/

/-- When a prior invocation leaves `flagAddr 0 0 = 1` (unrepaired host `:920` before
`:945`), `cons 0 0` executes 3 steps and scatters stale GEMM sentinels `a0 + b0` and
`a1 + b1` into `symmAddr 0 0 0/1` before ANY producer CTA runs; taking a 4th step
(`prod 0 0 0` storing `gemmAddr 0 0 0 0/1`) reaches a `DataRace` on `gemmAddr 0 0 0 0`. -/
theorem stale_flag_allows_early_scatter (repair : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (a0 b0 a1 b1 : ℝ)
    (hStaleFlag : s₀.cell (flagAddr 0 0) = .of .nat 1)
    (hG00 : s₀.cell (gemmAddr 0 0 0 0) = .of .bf16 (some a0))
    (hG10 : s₀.cell (gemmAddr 0 0 1 0) = .of .bf16 (some b0))
    (hG01 : s₀.cell (gemmAddr 0 0 0 1) = .of .bf16 (some a1))
    (hG11 : s₀.cell (gemmAddr 0 0 1 1) = .of .bf16 (some b1)) :
    (∃ sched f,
      Run (launch repair reach w vals) ((launch repair reach w vals).initial s₀) sched f ∧
      f.mem.cell (symmAddr 0 0 0) = .of .bf16 (some (a0 + b0)) ∧
      f.mem.cell (symmAddr 0 0 1) = .of .bf16 (some (a1 + b1)) ∧
      (∀ r g s, f.pc (prod r g s) = some (.ready .prodStore)) ∧
      (∀ x ∈ f.history, ∀ r g s, x.owner ≠ prod r g s)) ∧
    ¬ DRF (launch repair reach w vals) s₀ := by
  let l := launch repair reach w vals
  let c0 := l.initial s₀
  -- Step 1: cons 0 0 runs .consWait (idleSeg) -> waiting [consWaitEmit 0 0]
  have hpc0 : c0.pc (cons 0 0) = some (.ready .consWait) := by
    simp [c0, l, Launch.initial, start_cons]
  have hS1 : step l c0 (.agent (cons 0 0))
      { c0 with
        mem := s₀
        history := c0.history ++ [.segment (cons 0 0) ∅ ∅]
        pc := Function.update c0.pc (cons 0 0) ((l.program (cons 0 0)).next .consWait s₀).cursor } :=
    step.segment (a := cons 0 0) (pc := PC.consWait) (seg := idleSeg (cons 0 0)) (mem := s₀)
      hpc0 (by simp [l, launch, prodLookup_cons, consLookup_cons, consProg]) rfl
      (by intro p hp; simp [idleSeg] at hp) rfl
  set c1 : Config PC := { c0 with
    mem := s₀
    history := c0.history ++ [.segment (cons 0 0) ∅ ∅]
    pc := Function.update c0.pc (cons 0 0) ((l.program (cons 0 0)).next .consWait s₀).cursor }
  -- Step 2: cons 0 0 fires [consWaitEmit 0 0] immediately because flagAddr 0 0 = 1!
  have hpc1 : c1.pc (cons 0 0) = some (.waiting (consWaitEmit 0 0) [] (fun _ => .consScatter)) := by
    simp [c1, l, launch, prodLookup_cons, consLookup_cons, consProg, Next.cursor]
  have hReadFlag : c1.toMachine.count? l.initialCount (.word (flagAddr 0 0)) = some 1 :=
    count?_word_of_neg l c1.toMachine (flagAddr 0 0) 1 hStaleFlag
  have hNoInit1 : ∀ x ∈ c1.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t
    simp [c1, c0, Launch.initial] at hx
    subst hx; simp [Occurrence.event?]
  have hFG2 : FireGroup l (cons 0 0) c1.toMachine [consWaitEmit 0 0]
      ⟨s₀, c1.history ++ [.issued (cons 0 0) (consWaitEmit 0 0)], []⟩
      [some (.of .nat 1)] :=
    FireGroup.cons
      (by intro k p m hm; simp [consWaitEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local_neg (r := 0) rfl rfl)
      (fun k p m _ => not_inFlight_of_no_init_list hNoInit1 p)
      (not_pendingFence_nil rfl _)
      (Fire.wait _ _ _ _ _ 1 hReadFlag rfl)
      (FireGroup.nil _)
  have hS2 : step l c1 (.agent (cons 0 0))
      { mem := s₀
        history := c1.history ++ [.issued (cons 0 0) (consWaitEmit 0 0)]
        pending := []
        pc := Function.update c1.pc (cons 0 0) (some (.ready .consScatter)) } :=
    step.fire hpc1 (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG2
  set c2 : Config PC := {
    mem := s₀
    history := c1.history ++ [.issued (cons 0 0) (consWaitEmit 0 0)]
    pending := []
    pc := Function.update c1.pc (cons 0 0) (some (.ready .consScatter)) }
  -- Step 3: cons 0 0 executes consScatterSeg 0 0 reading stale a0,b0,a1,b1!
  have hpc2 : c2.pc (cons 0 0) = some (.ready .consScatter) := by simp [c2]
  have hNoInit2 : ∀ x ∈ c2.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t
    simp [c2, c1, c0, Launch.initial] at hx
    rcases hx with rfl | rfl <;> simp [Occurrence.event?, consWaitEmit]
  let m3 : DistState :=
    (s₀.putCell (symmAddr 0 0 0) (.of .bf16 (some (a0 + b0)))).putCell
      (symmAddr 0 0 1) (.of .bf16 (some (a1 + b1)))
  have hrun3 : (consScatterSeg 0 0).run s₀ = some m3 := by
    simp [consScatterSeg, m3, hG00, hG10, hG01, hG11, readBF16Real?_of_neg]
  have hS3 : step l c2 (.agent (cons 0 0))
      { c2 with
        mem := m3
        history := c2.history ++ [.segment (cons 0 0)
          {gemmAddr 0 0 0 0, gemmAddr 0 0 1 0, gemmAddr 0 0 0 1, gemmAddr 0 0 1 1}
          {symmAddr 0 0 0, symmAddr 0 0 1}]
        pc := Function.update c2.pc (cons 0 0) ((l.program (cons 0 0)).next .consScatter s₀).cursor } :=
    step.segment (a := cons 0 0) (pc := PC.consScatter) (seg := consScatterSeg 0 0) (mem := m3)
      hpc2 (by simp [l, launch, prodLookup_cons, consLookup_cons, consProg]) rfl
      (by
        intro p hpMem
        simp only [consScatterSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hpMem
        rcases hpMem with (rfl | rfl | rfl | rfl) | (rfl | rfl)
        · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit2 _⟩
        · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit2 _⟩
        · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit2 _⟩
        · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit2 _⟩
        · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init_list hNoInit2 _⟩
        · exact ⟨acc_symm_neg _ _ _ _, not_inFlight_of_no_init_list hNoInit2 _⟩)
      hrun3
  set c3 : Config PC := { c2 with
    mem := m3
    history := c2.history ++ [.segment (cons 0 0)
      {gemmAddr 0 0 0 0, gemmAddr 0 0 1 0, gemmAddr 0 0 0 1, gemmAddr 0 0 1 1}
      {symmAddr 0 0 0, symmAddr 0 0 1}]
    pc := Function.update c2.pc (cons 0 0) ((l.program (cons 0 0)).next .consScatter s₀).cursor }
  have hRun3 : Run l c0 [.agent (cons 0 0), .agent (cons 0 0), .agent (cons 0 0)] c3 :=
    .cons hS1 (.cons hS2 (.cons hS3 (.nil c3)))
  constructor
  · refine ⟨[.agent (cons 0 0), .agent (cons 0 0), .agent (cons 0 0)], c3, hRun3, ?_, ?_, ?_, ?_⟩
    · have hne : symmAddr 0 0 0 ≠ symmAddr 0 0 1 := fun h => by cases (symmAddr_inj h).2.2
      simp [c3, m3, DistState.putCell, Function.update_of_ne hne]
    · simp [c3, m3, DistState.putCell]
    · intro r g s
      have hne : prod r g s ≠ cons 0 0 := prod_ne_cons r g s 0 0
      simp [c3, c2, c1, c0, Function.update_of_ne hne, Launch.initial, l, start_prod]
    · intro x hx r g s
      simp [c3, c2, c1, c0, Launch.initial] at hx
      rcases hx with rfl | rfl | rfl <;>
        simpa [Occurrence.owner, consWaitEmit] using (prod_ne_cons r g s 0 0).symm
  · -- Step 4: prod 0 0 0 runs .prodStore, creating a DataRace with index 2 on gemmAddr 0 0 0 0!
    intro hDRF
    have hpc3P : c3.pc (prod 0 0 0) = some (.ready .prodStore) := by
      have hne : prod 0 0 0 ≠ cons 0 0 := prod_ne_cons 0 0 0 0 0
      simp [c3, c2, c1, c0, Function.update_of_ne hne, Launch.initial, l, start_prod]
    have hNoInit3 : ∀ x ∈ c3.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
      intro x hx t
      simp [c3, c2, c1, c0, Launch.initial] at hx
      rcases hx with rfl | rfl | rfl <;> simp [Occurrence.event?, consWaitEmit]
    let m4 : DistState :=
      (m3.putCell (gemmAddr 0 0 0 0) (.of .bf16 (some (vals 0 0 0 0)))).putCell
        (gemmAddr 0 0 0 1) (.of .bf16 (some (vals 0 0 0 1)))
    have hS4 : step l c3 (.agent (prod 0 0 0))
        { c3 with
          mem := m4
          history := c3.history ++ [.segment (prod 0 0 0) ∅ {gemmAddr 0 0 0 0, gemmAddr 0 0 0 1}]
          pc := Function.update c3.pc (prod 0 0 0) ((l.program (prod 0 0 0)).next .prodStore m3).cursor } :=
      step.segment (a := prod 0 0 0) (pc := PC.prodStore)
        (seg := prodStoreSeg 0 0 0 (vals 0 0 0 0) (vals 0 0 0 1)) (mem := m4)
        hpc3P (by simp [l, launch, prodLookup_prod, prodProg]) rfl
        (by
          intro p hpMem
          simp [prodStoreSeg] at hpMem
          rcases hpMem with rfl | rfl
          · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit3 _⟩
          · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit3 _⟩)
        rfl
    set c4 : Config PC := { c3 with
      mem := m4
      history := c3.history ++ [.segment (prod 0 0 0) ∅ {gemmAddr 0 0 0 0, gemmAddr 0 0 0 1}]
      pc := Function.update c3.pc (prod 0 0 0) ((l.program (prod 0 0 0)).next .prodStore m3).cursor }
    have hRun4 : Run l c0 [.agent (cons 0 0), .agent (cons 0 0), .agent (cons 0 0), .agent (prod 0 0 0)] c4 :=
      .cons hS1 (.cons hS2 (.cons hS3 (.cons hS4 (.nil c4))))
    apply hDRF _ _ hRun4
    have hHist4 : c4.history =
        [.segment (cons 0 0) ∅ ∅,
         .issued (cons 0 0) (consWaitEmit 0 0),
         .segment (cons 0 0)
           {gemmAddr 0 0 0 0, gemmAddr 0 0 1 0, gemmAddr 0 0 0 1, gemmAddr 0 0 1 1}
           {symmAddr 0 0 0, symmAddr 0 0 1},
         .segment (prod 0 0 0) ∅ {gemmAddr 0 0 0 0, gemmAddr 0 0 0 1}] := by
      simp [c4, c3, c2, c1, c0, Launch.initial]
    refine ⟨2, 3,
      .segment (cons 0 0)
        {gemmAddr 0 0 0 0, gemmAddr 0 0 1 0, gemmAddr 0 0 0 1, gemmAddr 0 0 1 1}
        {symmAddr 0 0 0, symmAddr 0 0 1},
      .segment (prod 0 0 0) ∅ {gemmAddr 0 0 0 0, gemmAddr 0 0 0 1},
      gemmAddr 0 0 0 0, .load, .store, .plain, .plain,
      by decide, by rw [hHist4]; rfl, by rw [hHist4]; rfl,
      by simp [Occurrence.access], by simp [Occurrence.access],
      Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
    intro hHB
    -- Since 2 < 3, any HB chain 2 → 3 must be a single DirectHB edge 2 → 3!
    have hDir : DirectHB l c4.history (gemmAddr 0 0 0 0) 2 3 := by
      cases hHB with
      | single d => exact d
      | tail h1 d2 =>
        have hlt1 := HB.lt h1
        have hlt2 := d2.choose_spec.choose_spec.2.2.1
        omega
    obtain ⟨x, y, hx, hy, _, hCases⟩ := hDir
    rw [hHist4] at hx hy
    simp at hx hy
    subst hx hy
    rcases hCases with ⟨a, hpx, hpy⟩ | hRound | ⟨a, t, hInit, _⟩ | ⟨a, b, c, m, hEvX, _⟩ | hCount | hBar | hQuiet
    · simp [Occurrence.program?] at hpx hpy
      exact prod_ne_cons 0 0 0 0 0 (hpy.trans hpx.symm)
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAt, _⟩ := hRound
      rw [hHist4] at hAt; simp [Occurrence.event?] at hAt
    · simp [Occurrence.event?] at hInit
    · simp [Occurrence.event?] at hEvX
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hAt, _⟩ := hCount
      rw [hHist4] at hAt; simp [Occurrence.event?] at hAt
    · obtain ⟨_, _, _, _, _, _, hDel, _⟩ := hBar
      rw [hHist4] at hDel; simp at hDel
    · obtain ⟨_, _, _, _, _, _, _, _, hDel, _⟩ := hQuiet
      rw [hHist4] at hDel; simp at hDel

/-! ## Negative 2: Original `.release` counter ADD (`repair = Bool.false`, `:243`/`:324`) -/

/-- Under the unmodified producer counter ADD (`repair = Bool.false`, GPU `.release`
order at `:243`/`:324`), starting from ANY `ClearedD4Flags s₀`, a 7-step run reaches a
`DataRace` on `cntAddr 0 0` between `prod 0 0 0`'s `.atomic .gpu .release` RMW (`idx 1`)
and `prod 0 0 1`'s plain counter reset (`:246`/`:327`, `idx 6`). Thus
`¬ DRF (launch Bool.false reach w vals) s₀` for every `reach`, `w`, `vals`. -/
theorem original_release_counter_not_drf (reach : ShmemReach) (w : CellWrites)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ) (s₀ : DistState)
    (hClr : ClearedD4Flags s₀) :
    ¬ DRF (launch Bool.false reach w vals) s₀ := by
  intro hDRF
  let l := launch Bool.false reach w vals
  let c0 := l.initial s₀
  -- Step 1 (idx 0): prod 0 0 0 .prodStore
  have hpc0 : c0.pc (prod 0 0 0) = some (.ready .prodStore) := by
    simp [c0, l, Launch.initial, start_prod]
  let m1 : DistState :=
    (s₀.putCell (gemmAddr 0 0 0 0) (.of .bf16 (some (vals 0 0 0 0)))).putCell
      (gemmAddr 0 0 0 1) (.of .bf16 (some (vals 0 0 0 1)))
  have hS1 : step l c0 (.agent (prod 0 0 0))
      { c0 with
        mem := m1
        history := c0.history ++ [.segment (prod 0 0 0) ∅ {gemmAddr 0 0 0 0, gemmAddr 0 0 0 1}]
        pc := Function.update c0.pc (prod 0 0 0) ((l.program (prod 0 0 0)).next .prodStore s₀).cursor } :=
    step.segment (a := prod 0 0 0) (pc := PC.prodStore)
      (seg := prodStoreSeg 0 0 0 (vals 0 0 0 0) (vals 0 0 0 1)) (mem := m1)
      hpc0 (by simp [l, launch, prodLookup_prod, prodProg]) rfl
      (by
        intro p hpMem
        simp [prodStoreSeg] at hpMem
        rcases hpMem with rfl | rfl
        · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_empty_trace _⟩
        · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_empty_trace _⟩)
      rfl
  set c1 : Config PC := { c0 with
    mem := m1
    history := c0.history ++ [.segment (prod 0 0 0) ∅ {gemmAddr 0 0 0 0, gemmAddr 0 0 0 1}]
    pc := Function.update c0.pc (prod 0 0 0) ((l.program (prod 0 0 0)).next .prodStore s₀).cursor }
  -- Step 2 (idx 1): prod 0 0 0 fires [prodRmwEmit false 0 0 0] (old cnt = 0 -> 1, loser)
  have hpc1 : c1.pc (prod 0 0 0) = some (.waiting (prodRmwEmit Bool.false 0 0 0) [] prodAfterRmw) := by
    simp [c1, l, launch, prodLookup_prod, prodProg, Next.cursor]
  have hCnt1 : m1.cell (cntAddr 0 0) = .of .nat 0 := by
    have hne0 : cntAddr 0 0 ≠ gemmAddr 0 0 0 0 := fun h => by
      have := congrArg Addr.region h; simp [cntAddr, gemmAddr] at this
    have hne1 : cntAddr 0 0 ≠ gemmAddr 0 0 0 1 := fun h => by
      have := congrArg Addr.region h; simp [cntAddr, gemmAddr] at this
    simp [m1, DistState.putCell, Function.update_of_ne hne1, Function.update_of_ne hne0, hClr.cntZero 0 0]
  have hNoInit1 : ∀ x ∈ c1.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp [c1, c0, Launch.initial] at hx; subst hx; simp [Occurrence.event?]
  let m2 : DistState := w.put m1 (cntAddr 0 0) (addOne (m1.cell (cntAddr 0 0)))
  have hFG2 : FireGroup l (prod 0 0 0) c1.toMachine [prodRmwEmit Bool.false 0 0 0]
      ⟨m2, c1.history ++ [.issued (prod 0 0 0) (prodRmwEmit Bool.false 0 0 0)], []⟩
      [some (m1.cell (cntAddr 0 0))] :=
    FireGroup.cons
      (by intro k p m hm; simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local_neg (r := 0) rfl rfl)
      (fun k p m _ => not_inFlight_of_no_init_list hNoInit1 p)
      (not_pendingFence_nil rfl _)
      (Fire.update _ _ _ _)
      (FireGroup.nil _)
  have hS2 : step l c1 (.agent (prod 0 0 0))
      { mem := m2
        history := c1.history ++ [.issued (prod 0 0 0) (prodRmwEmit Bool.false 0 0 0)]
        pending := []
        pc := Function.update c1.pc (prod 0 0 0) (some (.ready (prodAfterRmw [some (m1.cell (cntAddr 0 0))]))) } :=
    step.fire hpc1 (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG2
  set c2 : Config PC := {
    mem := m2
    history := c1.history ++ [.issued (prod 0 0 0) (prodRmwEmit Bool.false 0 0 0)]
    pending := []
    pc := Function.update c1.pc (prod 0 0 0) (some (.ready (prodAfterRmw [some (m1.cell (cntAddr 0 0))]))) }
  -- Step 3 (idx 2): prod 0 0 1 .prodStore
  have hP01 : prod 0 0 1 ≠ prod 0 0 0 := fun h => by cases (prod_inj h).2.2
  have hpc2 : c2.pc (prod 0 0 1) = some (.ready .prodStore) := by
    simp [c2, c1, c0, Function.update_of_ne hP01, Launch.initial, l, start_prod]
  have hNoInit2 : ∀ x ∈ c2.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp [c2, c1, c0, Launch.initial] at hx
    rcases hx with rfl | rfl <;> simp [Occurrence.event?, prodRmwEmit]
  let m3 : DistState :=
    (m2.putCell (gemmAddr 0 0 1 0) (.of .bf16 (some (vals 0 0 1 0)))).putCell
      (gemmAddr 0 0 1 1) (.of .bf16 (some (vals 0 0 1 1)))
  have hS3 : step l c2 (.agent (prod 0 0 1))
      { c2 with
        mem := m3
        history := c2.history ++ [.segment (prod 0 0 1) ∅ {gemmAddr 0 0 1 0, gemmAddr 0 0 1 1}]
        pc := Function.update c2.pc (prod 0 0 1) ((l.program (prod 0 0 1)).next .prodStore m2).cursor } :=
    step.segment (a := prod 0 0 1) (pc := PC.prodStore)
      (seg := prodStoreSeg 0 0 1 (vals 0 0 1 0) (vals 0 0 1 1)) (mem := m3)
      hpc2 (by simp [l, launch, prodLookup_prod, prodProg]) rfl
      (by
        intro p hpMem
        simp [prodStoreSeg] at hpMem
        rcases hpMem with rfl | rfl
        · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit2 _⟩
        · exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit2 _⟩)
      rfl
  set c3 : Config PC := { c2 with
    mem := m3
    history := c2.history ++ [.segment (prod 0 0 1) ∅ {gemmAddr 0 0 1 0, gemmAddr 0 0 1 1}]
    pc := Function.update c2.pc (prod 0 0 1) ((l.program (prod 0 0 1)).next .prodStore m2).cursor }
  -- Step 4 (idx 3): prod 0 0 1 fires [prodRmwEmit false 0 0 1] (old cnt = 1 -> 2, winner -> .prodSet!)
  have hpc3 : c3.pc (prod 0 0 1) = some (.waiting (prodRmwEmit Bool.false 0 0 1) [] prodAfterRmw) := by
    simp [c3, l, launch, prodLookup_prod, prodProg, Next.cursor]
  have hCnt3 : m3.cell (cntAddr 0 0) = .of .nat 1 := by
    have hne0 : cntAddr 0 0 ≠ gemmAddr 0 0 1 0 := fun h => by
      have := congrArg Addr.region h; simp [cntAddr, gemmAddr] at this
    have hne1 : cntAddr 0 0 ≠ gemmAddr 0 0 1 1 := fun h => by
      have := congrArg Addr.region h; simp [cntAddr, gemmAddr] at this
    simp only [m3, DistState.putCell, Function.update_of_ne hne1, Function.update_of_ne hne0]
    change m2.cell (cntAddr 0 0) = .of .nat 1
    simp only [m2, w.read_same, hCnt1]
    simp [addOne, MemCell.readAs, MemCell.of]
  have hNoInit3 : ∀ x ∈ c3.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp [c3, c2, c1, c0, Launch.initial] at hx
    rcases hx with rfl | rfl | rfl <;> simp [Occurrence.event?, prodRmwEmit]
  let m4 : DistState := w.put m3 (cntAddr 0 0) (addOne (m3.cell (cntAddr 0 0)))
  have hFG4 : FireGroup l (prod 0 0 1) c3.toMachine [prodRmwEmit Bool.false 0 0 1]
      ⟨m4, c3.history ++ [.issued (prod 0 0 1) (prodRmwEmit Bool.false 0 0 1)], []⟩
      [some (m3.cell (cntAddr 0 0))] :=
    FireGroup.cons
      (by intro k p m hm; simp [prodRmwEmit, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local_neg (r := 0) rfl rfl)
      (fun k p m _ => not_inFlight_of_no_init_list hNoInit3 p)
      (not_pendingFence_nil rfl _)
      (Fire.update _ _ _ _)
      (FireGroup.nil _)
  have hS4 : step l c3 (.agent (prod 0 0 1))
      { mem := m4
        history := c3.history ++ [.issued (prod 0 0 1) (prodRmwEmit Bool.false 0 0 1)]
        pending := []
        pc := Function.update c3.pc (prod 0 0 1) (some (.ready (prodAfterRmw [some (m3.cell (cntAddr 0 0))]))) } :=
    step.fire hpc3 (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG4
  set c4 : Config PC := {
    mem := m4
    history := c3.history ++ [.issued (prod 0 0 1) (prodRmwEmit Bool.false 0 0 1)]
    pending := []
    pc := Function.update c3.pc (prod 0 0 1) (some (.ready (prodAfterRmw [some (m3.cell (cntAddr 0 0))]))) }
  -- Step 5 (idx 4): prod 0 0 1 runs .prodSet (idleSeg) -> waiting [prodSetEmit 0 0 1]
  have hWinPC : prodAfterRmw [some (m3.cell (cntAddr 0 0))] = .prodSet := by
    rw [hCnt3]; rfl
  have hpc4 : c4.pc (prod 0 0 1) = some (.ready .prodSet) := by
    simp [c4, hWinPC]
  have hS5 : step l c4 (.agent (prod 0 0 1))
      { c4 with
        mem := m4
        history := c4.history ++ [.segment (prod 0 0 1) ∅ ∅]
        pc := Function.update c4.pc (prod 0 0 1) ((l.program (prod 0 0 1)).next .prodSet m4).cursor } :=
    step.segment (a := prod 0 0 1) (pc := PC.prodSet) (seg := idleSeg (prod 0 0 1)) (mem := m4)
      hpc4 (by simp [l, launch, prodLookup_prod, prodProg]) rfl
      (by intro p hp; simp [idleSeg] at hp) rfl
  set c5 : Config PC := { c4 with
    mem := m4
    history := c4.history ++ [.segment (prod 0 0 1) ∅ ∅]
    pc := Function.update c4.pc (prod 0 0 1) ((l.program (prod 0 0 1)).next .prodSet m4).cursor }
  -- Step 6 (idx 5): prod 0 0 1 fires [prodSetEmit 0 0 1] -> ready .prodReset
  have hpc5 : c5.pc (prod 0 0 1) = some (.waiting (prodSetEmit 0 0 1) [] (fun _ => .prodReset)) := by
    simp [c5, l, launch, prodLookup_prod, prodProg, Next.cursor]
  have hNoInit5 : ∀ x ∈ c5.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp [c5, c4, c3, c2, c1, c0, Launch.initial] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl <;> simp [Occurrence.event?, prodRmwEmit]
  let m6 : DistState := w.put m4 (flagAddr 0 0) (.of .nat 1)
  have hFG6 : FireGroup l (prod 0 0 1) c5.toMachine [prodSetEmit 0 0 1]
      ⟨m6, c5.history ++ [.issued (prod 0 0 1) (prodSetEmit 0 0 1)], []⟩ [none] :=
    FireGroup.cons
      (by intro k p m hm; simp [prodSetEmit, Event.accesses, Bump.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; exact acc_local_neg (r := 0) rfl rfl)
      (fun k p m _ => not_inFlight_of_no_init_list hNoInit5 p)
      (not_pendingFence_nil rfl _)
      (Fire.bump _ _ 0 (fun h => by cases h))
      (FireGroup.nil _)
  have hS6 : step l c5 (.agent (prod 0 0 1))
      { mem := m6
        history := c5.history ++ [.issued (prod 0 0 1) (prodSetEmit 0 0 1)]
        pending := []
        pc := Function.update c5.pc (prod 0 0 1) (some (.ready .prodReset)) } :=
    step.fire hpc5 (by intro x hx; simp at hx; subst hx; exact within_self_cta_neg _) hFG6
  set c6 : Config PC := {
    mem := m6
    history := c5.history ++ [.issued (prod 0 0 1) (prodSetEmit 0 0 1)]
    pending := []
    pc := Function.update c5.pc (prod 0 0 1) (some (.ready .prodReset)) }
  -- Step 7 (idx 6): prod 0 0 1 executes prodResetSeg (plain store cntAddr 0 0 := 0)!
  have hpc6 : c6.pc (prod 0 0 1) = some (.ready .prodReset) := by simp [c6]
  have hNoInit6 : ∀ x ∈ c6.history, ∀ t, x.event? ≠ some (x.owner, .initiate t) := by
    intro x hx t; simp [c6, c5, c4, c3, c2, c1, c0, Launch.initial] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [Occurrence.event?, prodRmwEmit, prodSetEmit]
  let m7 : DistState := m6.putCell (cntAddr 0 0) (.of .nat 0)
  have hS7 : step l c6 (.agent (prod 0 0 1))
      { c6 with
        mem := m7
        history := c6.history ++ [.segment (prod 0 0 1) ∅ {cntAddr 0 0}]
        pc := Function.update c6.pc (prod 0 0 1) ((l.program (prod 0 0 1)).next .prodReset m6).cursor } :=
    step.segment (a := prod 0 0 1) (pc := PC.prodReset) (seg := prodResetSeg 0 0 1) (mem := m7)
      hpc6 (by simp [l, launch, prodLookup_prod, prodProg]) rfl
      (by
        intro p hpMem
        simp [prodResetSeg] at hpMem
        subst hpMem
        exact ⟨acc_local_neg (r := 0) rfl rfl, not_inFlight_of_no_init_list hNoInit6 _⟩)
      rfl
  set c7 : Config PC := { c6 with
    mem := m7
    history := c6.history ++ [.segment (prod 0 0 1) ∅ {cntAddr 0 0}]
    pc := Function.update c6.pc (prod 0 0 1) ((l.program (prod 0 0 1)).next .prodReset m6).cursor }
  have hRun7 : Run l c0
      [.agent (prod 0 0 0), .agent (prod 0 0 0),
       .agent (prod 0 0 1), .agent (prod 0 0 1), .agent (prod 0 0 1), .agent (prod 0 0 1), .agent (prod 0 0 1)] c7 :=
    .cons hS1 (.cons hS2 (.cons hS3 (.cons hS4 (.cons hS5 (.cons hS6 (.cons hS7 (.nil c7)))))))
  apply hDRF _ _ hRun7
  have hHist7 : c7.history =
      [.segment (prod 0 0 0) ∅ {gemmAddr 0 0 0 0, gemmAddr 0 0 0 1},
       .issued (prod 0 0 0) (prodRmwEmit Bool.false 0 0 0),
       .segment (prod 0 0 1) ∅ {gemmAddr 0 0 1 0, gemmAddr 0 0 1 1},
       .issued (prod 0 0 1) (prodRmwEmit Bool.false 0 0 1),
       .segment (prod 0 0 1) ∅ ∅,
       .issued (prod 0 0 1) (prodSetEmit 0 0 1),
       .segment (prod 0 0 1) ∅ {cntAddr 0 0}] := by
    simp [c7, c6, c5, c4, c3, c2, c1, c0, Launch.initial]
  -- Prove NO DirectHB edge crosses from {0, 1} (prod 0 0 0) into {2..6} (prod 0 0 1)!
  have hNoCrossDir : ∀ i j, i < 2 → 2 ≤ j → ¬ DirectHB l c7.history (cntAddr 0 0) i j := by
    intro i j hi hj ⟨x, y, hx, hy, hlt, hCases⟩
    rw [hHist7] at hx hy
    have hiCases : i = 0 ∨ i = 1 := by omega
    have hjLen : j < 7 := by
      have := (List.getElem?_eq_some_iff.mp hy).1
      simpa using this
    have hjCases : j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 := by omega
    -- First show x.program? = some (prod 0 0 0) and y.program? = some (prod 0 0 1),
    -- and no occurrence in {2..6} is an acquire or wait or delivered!
    have hpx : x.program? = some (prod 0 0 0) := by
      rcases hiCases with rfl | rfl <;> simp at hx <;> subst hx <;> rfl
    have hpy : y.program? = some (prod 0 0 1) := by
      rcases hjCases with rfl | rfl | rfl | rfl | rfl <;> simp at hy <;> subst hy <;> rfl
    rcases hCases with ⟨a, hpa, hpb⟩ | hRound | ⟨a, t, _, hDel⟩ | ⟨a, b, c, m, _, hEvY, _, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpx] at hpa; rw [hpy] at hpb
      exact hP01 ((Option.some.inj hpb).trans (Option.some.inj hpa).symm)
    · -- RoundEdge requires y to be a .wait event
      obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAtJ, _⟩ := hRound
      rw [hHist7] at hAtJ
      rcases hjCases with rfl | rfl | rfl | rfl | rfl <;>
        simp [Occurrence.event?, prodRmwEmit, prodSetEmit] at hAtJ
    · -- Delivered transfer requires y = .delivered ...
      rcases hjCases with rfl | rfl | rfl | rfl | rfl <;> simp at hy <;> subst hy <;> cases hDel
    · -- SyncEdge requires b = y.event? to have acquireOf? = some (_, m') with m'.acquires = true!
      obtain ⟨_, mRel, mAcq, _, hAcq, hPairs⟩ := hSync
      rcases hjCases with rfl | rfl | rfl | rfl | rfl
      · simp at hy; subst hy; simp [Occurrence.event?] at hEvY
      · -- idx 3 is prodRmwEmit Bool.false (mode = .atomic .gpu .release, NOT acquiring!)
        simp at hy; subst hy; simp [Occurrence.event?, prodRmwEmit] at hEvY
        subst hEvY
        simp [Event.acquireOf?] at hAcq
        obtain ⟨_, _, hEqM⟩ := hAcq
        rw [← hEqM] at hPairs
        cases mRel <;> simp [Mode.Pairs, MemOrder.acquires] at hPairs
      · simp at hy; subst hy; simp [Occurrence.event?] at hEvY
      · -- idx 5 is prodSetEmit (.bump, acquireOf? = none!)
        simp at hy; subst hy; simp [Occurrence.event?, prodSetEmit] at hEvY
        subst hEvY
        simp [Event.acquireOf?] at hAcq
      · simp at hy; subst hy; simp [Occurrence.event?] at hEvY
    · -- CountingEdge requires y to be a .wait event
      obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hAtJ, _⟩ := hCount
      rw [hHist7] at hAtJ
      rcases hjCases with rfl | rfl | rfl | rfl | rfl <;>
        simp [Occurrence.event?, prodRmwEmit, prodSetEmit] at hAtJ
    · -- BarrierCompletionEdge requires h[i]? = some (.delivered ...)
      obtain ⟨_, _, _, _, _, _, hDel, _⟩ := hBar
      rw [hHist7] at hDel
      rcases hiCases with rfl | rfl <;> simp at hDel
    · -- QuietCompletionEdge requires h[i]? = some (.delivered ...)
      obtain ⟨_, _, _, _, _, _, _, _, hDel, _⟩ := hQuiet
      rw [hHist7] at hDel
      rcases hiCases with rfl | rfl <;> simp at hDel
  have hNoCrossHB : ∀ i j, HB l c7.history (cntAddr 0 0) i j → i < 2 → 2 ≤ j → False := by
    intro i j hHB
    induction hHB with
    | single d => intro hi hj; exact hNoCrossDir _ _ hi hj d
    | @tail b c _ d ih =>
      intro hi hj
      by_cases hb : b < 2
      · exact hNoCrossDir b c hb hj d
      · exact ih hi (by omega)
  refine ⟨1, 6,
    .issued (prod 0 0 0) (prodRmwEmit Bool.false 0 0 0),
    .segment (prod 0 0 1) ∅ {cntAddr 0 0},
    cntAddr 0 0, .update, .store, .atomic .gpu .release, .plain,
    by decide, by rw [hHist7]; rfl, by rw [hHist7]; rfl,
    by simp [Occurrence.access, prodRmwEmit, Event.accesses],
    by simp [Occurrence.access],
    Or.inr rfl, by simp [Mode.AtomicFor],
    fun hHB => hNoCrossHB 1 6 hHB (by decide) (by decide)⟩

#axiomsClean stale_flag_allows_early_scatter
#axiomsClean original_release_counter_not_drf
#print_trust_assumptions stale_flag_allows_early_scatter
#print_trust_assumptions original_release_counter_not_drf

end VeriTile.Bench.MoeReduceRS.Distributed
