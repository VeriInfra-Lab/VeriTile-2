import bench.dist.moe.moe_reduce_ar.Contract
import VeriTile.Dist.Judgment
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D5 `moe_reduce_ar` Negative Controls

Two committed negative theorems on the same 8-actor `d5Launch` used by the repaired proof
(`bench/dist/moe/moe_reduce_ar/Proofs/RepairedDistributed.lean`):

1. **Unrepaired release-only producer counter (`repairCounter = false`, `withPreBarrier = true`,
   matching `D5:398` `atomic_add(..., sem="release")`):**
   `unrepaired_counter_not_drf` constructs an explicit 9-step reachable prefix of
   `d5Launch false true inp reach w` from any `ClearedD5Flags` state in which `prod 0 0`'s
   `gemmCell 0 0 0` store and `cons 0 0`'s `consLocalReduceSeg` read form a signed `DataRace`,
   refuting `DRF` and hence `ImplementsAll` for every postcondition.

2. **Missing pre-publish grid barrier (`repairCounter = true`, `withPreBarrier = false`,
   matching `D5:616-624` where CTA 0 publishes `topkDoneCell r` without waiting for CTA 1's
   `consLocalReduceSeg`):**
   `no_pre_barrier_race_and_wrong_output` constructs an explicit **completed** run of
   `d5Launch true false inp reach w` from any `ClearedD5Flags` state in which:
   - `cons 1 1`'s `consAllReduceSeg` reads `reduceCell 0 1` before `cons 0 1` runs
     `consLocalReduceSeg`, yielding a signed `DataRace` (`¬ DRF`), and
   - `final.mem.cell (outCell 1 1)` equals
     `MemCell.real (readReal (init.cell (reduceCell 0 1)) + (inp 1 0 1 + inp 1 1 1))`,
     disagreeing with `MemCell.real (expectedOutput inp 1 1)` whenever the initial sentinel at
     `reduceCell 0 1` differs from `inp 0 0 1 + inp 0 1 1` (refuting the S7.3 postcondition
     independently of `DRF`).

Both theorems use zero `CountingEdge`s (`#print_trust_assumptions` reports `none` on the
Lean model's theorems). -/

namespace VeriTile.Bench.MoeReduceAR.Negatives

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.MoeReduceAR.Contract

/-! ### Generic HB, `InFlight`, and counter helpers -/

/-- No `DirectHB` edge leaves a `.segment` occurrence `i` of actor `a` to any position `j`
whose `program?` is not `some a`. -/
private theorem no_directHB_from_segment_other_actor {P : Type} {l : Launch P} {h : History}
    {p : Addr} {i j : Nat} {a : Agent} {rs ws : Set Addr}
    (hi : h[i]? = some (.segment a rs ws))
    (hj_ne : ∀ y, h[j]? = some y → y.program? ≠ some a) :
    ¬ DirectHB l h p i j := by
  rintro ⟨x, y, hx, hy, _, hdir⟩
  rw [hi] at hx; cases Option.some.inj hx
  rcases hdir with ⟨a', hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ |
      hcnt | hbar | hquiet
  · simp [Occurrence.program?] at hpx; subst hpx
    exact hj_ne y hy hpy
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
    rw [hi] at hsrc; simp [Occurrence.event?] at hsrc
  · simp [Occurrence.event?] at hev
  · simp [Occurrence.event?] at hev
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hcnt
    rw [hi] at hsrc; simp [Occurrence.event?] at hsrc
  · obtain ⟨_, _, _, hdel⟩ := hbar.delivered
    rw [hi] at hdel; cases hdel
  · obtain ⟨_, _, _, hdel⟩ := hquiet.delivered
    rw [hi] at hdel; cases hdel

/-- If no `DirectHB` edge leaves a set `S : Nat → Prop`, then `HB` preserves `S`. -/
private theorem hb_closed {P : Type} {l : Launch P} {h : History} {p : Addr} {S : Nat → Prop}
    (hclosed : ∀ i j, S i → DirectHB l h p i j → S j) {i j : Nat}
    (hi : S i) (hhb : HB l h p i j) : S j := by
  induction hhb with
  | single hd => exact hclosed _ _ hi hd
  | tail _ hd ih => exact hclosed _ _ ih hd

/-- If `i` is a `.segment` of actor `a` and no occurrence after `i` has `program? = some a`,
then no `HB` path can leave `i`. -/
private theorem no_hb_from_final_segment {P : Type} {l : Launch P} {h : History}
    {p : Addr} {i j : Nat} {a : Agent} {rs ws : Set Addr}
    (hi : h[i]? = some (.segment a rs ws))
    (hlast : ∀ k y, i < k → h[k]? = some y → y.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hhb
  have hne : i ≠ j := Nat.ne_of_lt hhb.lt
  have heq : j = i := hb_closed (S := fun k => k = i) (fun k₁ k₂ hk₁ hd => by
    subst hk₁
    have hlt : k₁ < k₂ := hd.choose_spec.choose_spec.2.2.1
    exact False.elim (no_directHB_from_segment_other_actor hi (fun y hy => hlast k₂ y hlt hy) hd))
    rfl hhb
  exact hne heq.symm

/-- Predicate asserting that no occurrence in `h` is a transfer `.initiate`. -/
private def NoInit (h : History) : Prop :=
  ∀ o ∈ h, ∀ ae, o.event? = some ae → ∀ t, ae.2 ≠ .initiate t

private theorem noInit_nil : NoInit [] := fun _ h => by simp at h

private theorem noInit_append_segment {h : History} (hn : NoInit h) (a : Agent) (rs ws : Set Addr) :
    NoInit (h ++ [.segment a rs ws]) := by
  intro o ho ae hev t
  rcases List.mem_append.mp ho with h1 | h2
  · exact hn o h1 ae hev t
  · simp at h2; subst h2; simp [Occurrence.event?] at hev

private theorem noInit_append_occ {h : History} (hn : NoInit h) {o : Occurrence}
    (ho : ∀ ae, o.event? = some ae → ∀ t, ae.2 ≠ .initiate t) :
    NoInit (h ++ [o]) := by
  intro x hx ae hev t
  rcases List.mem_append.mp hx with h1 | h2
  · exact hn x h1 ae hev t
  · simp at h2; subst h2; exact ho ae hev t

private theorem noInit_append_issued {h : History} (hn : NoInit h) (a : Agent) (e : Emission)
    (hne : ∀ t, e.event ≠ .initiate t) :
    NoInit (h ++ [.issued a e]) := by
  intro o ho ae hev t
  rcases List.mem_append.mp ho with h1 | h2
  · exact hn o h1 ae hev t
  · simp at h2; subst h2; simp [Occurrence.event?] at hev; subst hev; exact hne t

private theorem not_inFlight_of_noInit {s : Machine} (hn : NoInit s.history) (p : Addr) :
    ¬ InFlight s.trace p := by
  rintro ⟨t, hpos, _⟩
  have hzero : s.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp only [Machine.trace, List.mem_filterMap] at hx
    obtain ⟨o, ho, hev⟩ := hx
    simp [hn o ho x hev t]
  unfold Transfer.pending at hpos
  simp [hzero] at hpos

private theorem not_pendingFence_of_nil {s : Machine} (hpen : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  rintro (⟨_, hmem, _⟩ | ⟨_, _, hmem, _⟩) <;> simp [hpen] at hmem

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem accessible_local (r : Fin 2) (pid : List Nat) (reg : RegionName) (off : Nat) :
    AccessibleAt isSymm (.cta ⟨r.val, pid⟩) ⟨.global r.val, reg, off⟩ := by
  simp [AccessibleAt, Accessible, Agent.rankOf]

private theorem accessible_symm (a : Agent) (r : Nat) (reg : RegionName) (off : Nat)
    (hs : isSymm reg = true) :
    AccessibleAt isSymm a ⟨.global r, reg, off⟩ := by
  simp [AccessibleAt, Accessible, hs]

private theorem addr_ne_of_region_ne {a b : Addr} (h : a.region ≠ b.region) : a ≠ b :=
  fun heq => h (congrArg Addr.region heq)

private theorem counterValue_append_bar (init : Counter → Nat) (h : History) (r₀ p₀ r : Fin 2) :
    Counter.value init
      ((h ++ [Occurrence.issued (cons r₀ p₀) (consBarArriveEmit r₀ p₀)]).filterMap Occurrence.event?)
      (gridBar r) =
    Counter.value init (h.filterMap Occurrence.event?) (gridBar r) +
      if r = r₀ then 1 else 0 := by
  simp only [Counter.value, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
    List.foldl_append, Occurrence.event?, consBarArriveEmit, Event.bump?, gridBar,
    List.foldl_cons, List.foldl_nil]
  by_cases hr : r = r₀
  · subst hr; simp [SignalOp.apply]
  · have hne : Counter.rendezvous r₀.val ≠ Counter.rendezvous r.val := by
      intro h'; exact hr (Fin.ext (Counter.rendezvous.inj h').symm)
    simp [hr, hne]

/-! ### Step-building helpers -/

private theorem step_segment_of {l : Launch PC} {c : Config PC} {a : Agent} {pc : PC}
    {m' : DistState}
    (hpc : c.pc a = some (.ready pc))
    (hown : ((l.program a).segment pc).agent = a)
    (hacc : ∀ p, p ∈ ((l.program a).segment pc).reads c.mem ∪
                     ((l.program a).segment pc).writes c.mem →
      AccessibleAt l.symm a p ∧ ¬ InFlight c.trace p)
    (hseg : ((l.program a).segment pc).run c.mem = some m') :
    step l c (.agent a)
      { c with
        mem := m'
        history := c.history ++ [.segment a (((l.program a).segment pc).reads c.mem)
                                            (((l.program a).segment pc).writes c.mem)]
        pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) } :=
  step.segment hpc rfl hown hacc hseg

private theorem step_fire_single_of {l : Launch PC} {c : Config PC} {a : Agent}
    {e : Emission} {k : List (Option MemCell) → PC}
    {mem' : DistState} {pen' : List Outstanding} {v : Option MemCell}
    (hpc : c.pc a = some (.waiting e [] k))
    (hown : e.actor.within a)
    (hacc : e.event.AccessibleBy l.symm e.actor)
    (havail : ∀ kd p m, (kd, p, m) ∈ e.event.accesses → ¬ InFlight c.trace p)
    (hord : ¬ PendingFence c.toMachine e)
    (hfire : Fire l c.toMachine e mem' pen' v) :
    step l c (.agent a)
      { mem := mem'
        history := c.history ++ [.issued a e]
        pending := pen'
        pc := Function.update c.pc a (some (.ready (k [v]))) } :=
  step.fire hpc (fun x hx => by simp at hx; subst hx; exact hown)
    (FireGroup.cons hacc havail hord hfire (FireGroup.nil _))

private theorem run_cons {l : Launch PC} {c₁ c₂ c₃ : Config PC} {ch : Choice} {rest : Schedule}
    (hs : step l c₁ ch c₂) (hr : Run l c₂ rest c₃) :
    Run l c₁ (ch :: rest) c₃ :=
  Run.cons hs hr

private theorem run_append {l : Launch PC} {c₁ c₂ c₃ : Config PC} {s₁ s₂ : Schedule}
    (h1 : Run l c₁ s₁ c₂) (h2 : Run l c₂ s₂ c₃) :
    Run l c₁ (s₁ ++ s₂) c₃ := by
  induction h1 with
  | nil => exact h2
  | cons hs _ ih => exact Run.cons hs (ih h2)

private theorem incCell_of_nat (n : Nat) :
    (fun c : MemCell => match c.readAs .nat with | some k => MemCell.of .nat (k + 1) | none => MemCell.of .nat 1)
      (MemCell.of .nat n) = MemCell.of .nat (n + 1) := by
  simp [MemCell.readAs, MemCell.of]

/-! ### Negative 1: Unrepaired release-only producer counter (`repairCounter = false`) -/

/-- Under `repairCounter = false` (original `D5:398` release-only `atomic_add`), the 8-actor
launch `d5Launch false true inp reach w` is **not** data-race-free from any `ClearedD5Flags`
initial state: after `prod 0 0` stores `gemmCell 0 0 0` and bumps `cntCell 0` (release),
`prod 0 1` stores its slice, bumps `cntCell 0` (release-only — no acquire), and publishes
`gemmDoneCell 0 := 1`, `cons 0 0` acquires `gemmDoneCell 0 == 1` and reads `gemmCell 0 0 0`
in `consLocalReduceSeg` without any happens-before edge from `prod 0 0`'s store. -/
theorem unrepaired_counter_not_drf (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclear : ClearedD5Flags init) :
    ¬ DRF (d5Launch false true inp reach w) init := by
  intro hdrf
  set L := d5Launch false true inp reach w
  -- Step 0: prod 0 0 runs .prodStore
  let c0 := L.initial init
  have hn0 : NoInit c0.history := noInit_nil
  have hpc0_p00 : c0.pc (prod 0 0) = some (.ready .prodStore) := by
    simp [c0, Launch.initial, L, d5Launch, prod]
  let m1 := writeLocalCell2 init (prod 0 0) "grouped_gemm_out" 0 (MemCell.real (inp 0 0 0))
              1 (MemCell.real (inp 0 0 1))
  let e0 : Occurrence := .segment (prod 0 0) ∅ {gemmCell 0 0 0, gemmCell 0 0 1}
  let c1 : Config PC :=
    { mem := m1, pending := [], history := [e0]
      pc := Function.update c0.pc (prod 0 0) (some (.waiting (prodCounterEmit false 0 0) []
        (fun vs => match vs.head? with
          | some (some c) => if c.readAs .nat = some 1 then .prodPublish else .prodDone
          | _ => .prodDone))) }
  have hs0 : step L c0 (.agent (prod 0 0)) c1 := by
    have h := step_segment_of (l := L) (c := c0) (a := prod 0 0) (pc := .prodStore) (m' := m1)
      hpc0_p00 (by rw [program_prod]; rfl)
      (fun p hp => by
        rw [program_prod] at hp
        simp only [prodProg, prodStoreSeg, Set.empty_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
        refine ⟨?_, not_inFlight_of_noInit hn0 p⟩
        rcases hp with rfl | rfl <;> exact accessible_local 0 [0] _ _)
      (by rw [program_prod]; rfl)
    simpa [c1, c0, m1, e0, L, program_prod, prodProg, prodStoreSeg, Next.cursor] using h
  have hn1 : NoInit c1.history := noInit_append_segment hn0 _ _ _
  -- Step 1: prod 0 0 fires release-only fetchAdd on cntCell 0 (reads 0, writes 1)
  have hm1_cnt0 : m1.cell (cntCell 0) = .of .nat 0 := by
    have hc := prodStoreSeg_cell inp 0 0 init (cntCell 0)
    rw [if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))] at hc
    simpa [m1] using hc.trans (hclear 0).1
  let m2 := w.put m1 (cntCell 0) (.of .nat 1)
  let e1 : Occurrence := .issued (prod 0 0) (prodCounterEmit false 0 0)
  let c2 : Config PC :=
    { mem := m2, pending := [], history := [e0, e1]
      pc := Function.update c1.pc (prod 0 0) (some (.ready .prodDone)) }
  have hs1 : step L c1 (.agent (prod 0 0)) c2 := by
    have hfire : Fire L c1.toMachine (prodCounterEmit false 0 0) m2 [] (some (.of .nat 0)) := by
      have hf := Fire.update (l := L) (s := c1.toMachine) (a := prod 0 0) (p := cntCell 0)
        (m := .atomic .gpu .release)
        (f := fun c => match c.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1)
      change Fire L c1.toMachine (prodCounterEmit false 0 0) (w.put m1 (cntCell 0) ((fun c : MemCell => match c.readAs .nat with | some k => MemCell.of .nat (k + 1) | none => MemCell.of .nat 1) (m1.cell (cntCell 0)))) [] (some (m1.cell (cntCell 0))) at hf
      rw [hm1_cnt0, incCell_of_nat] at hf; exact hf
    have h := step_fire_single_of (l := L) (c := c1) (a := prod 0 0) (by dsimp only [c1]; rw [Function.update_self])
      (actor_within_self _)
      (fun _ p _ hp => by
        simp [prodCounterEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
        exact accessible_local 0 [0] _ _)
      (fun _ p _ _ => not_inFlight_of_noInit hn1 p)
      (not_pendingFence_of_nil rfl _)
      hfire
    simpa [c2, c1, e1, MemCell.readAs, MemCell.of] using h
  have hn2 : NoInit c2.history := noInit_append_issued hn1 _ _ (fun _ h => by simp [prodCounterEmit] at h)
  -- Step 2: prod 0 1 runs .prodStore
  have hpc2_p01 : c2.pc (prod 0 1) = some (.ready .prodStore) := by
    have hne : prod 0 1 ≠ prod 0 0 := fun h => by have := (prod_inj h).2; simp at this
    simp [c2, c1, Function.update_of_ne hne, c0, Launch.initial, L, d5Launch, prod]
  let m3 := writeLocalCell2 m2 (prod 0 1) "grouped_gemm_out" 2 (MemCell.real (inp 0 1 0))
              3 (MemCell.real (inp 0 1 1))
  let e2 : Occurrence := .segment (prod 0 1) ∅ {gemmCell 0 1 0, gemmCell 0 1 1}
  let c3 : Config PC :=
    { mem := m3, pending := [], history := [e0, e1, e2]
      pc := Function.update c2.pc (prod 0 1) (some (.waiting (prodCounterEmit false 0 1) []
        (fun vs => match vs.head? with
          | some (some c) => if c.readAs .nat = some 1 then .prodPublish else .prodDone
          | _ => .prodDone))) }
  have hs2 : step L c2 (.agent (prod 0 1)) c3 := by
    have h := step_segment_of (l := L) (c := c2) (a := prod 0 1) (pc := .prodStore) (m' := m3)
      hpc2_p01 (by rw [program_prod]; rfl)
      (fun p hp => by
        rw [program_prod] at hp
        simp only [prodProg, prodStoreSeg, Set.empty_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
        refine ⟨?_, not_inFlight_of_noInit hn2 p⟩
        rcases hp with rfl | rfl <;> exact accessible_local 0 [1] _ _)
      (by rw [program_prod]; rfl)
    simpa [c3, c2, m3, e2, L, program_prod, prodProg, prodStoreSeg, Next.cursor] using h
  have hn3 : NoInit c3.history := noInit_append_segment hn2 _ _ _
  -- Step 3: prod 0 1 fires release-only fetchAdd on cntCell 0 (reads 1, writes 2, -> .prodPublish)
  have hm3_cnt0 : m3.cell (cntCell 0) = .of .nat 1 := by
    have hc := prodStoreSeg_cell inp 0 1 m2 (cntCell 0)
    rw [if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))] at hc
    simpa [m3] using hc.trans (w.read_same m1 (cntCell 0) (.of .nat 1))
  let m4 := w.put m3 (cntCell 0) (.of .nat 2)
  let e3 : Occurrence := .issued (prod 0 1) (prodCounterEmit false 0 1)
  let c4 : Config PC :=
    { mem := m4, pending := [], history := [e0, e1, e2, e3]
      pc := Function.update c3.pc (prod 0 1) (some (.ready .prodPublish)) }
  have hs3 : step L c3 (.agent (prod 0 1)) c4 := by
    have hfire : Fire L c3.toMachine (prodCounterEmit false 0 1) m4 [] (some (.of .nat 1)) := by
      have hf := Fire.update (l := L) (s := c3.toMachine) (a := prod 0 1) (p := cntCell 0)
        (m := .atomic .gpu .release)
        (f := fun c => match c.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1)
      change Fire L c3.toMachine (prodCounterEmit false 0 1) (w.put m3 (cntCell 0) ((fun c : MemCell => match c.readAs .nat with | some k => MemCell.of .nat (k + 1) | none => MemCell.of .nat 1) (m3.cell (cntCell 0)))) [] (some (m3.cell (cntCell 0))) at hf
      rw [hm3_cnt0, incCell_of_nat] at hf; exact hf
    have h := step_fire_single_of (l := L) (c := c3) (a := prod 0 1) (by dsimp only [c3]; rw [Function.update_self])
      (actor_within_self _)
      (fun _ p _ hp => by
        simp [prodCounterEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
        exact accessible_local 0 [1] _ _)
      (fun _ p _ _ => not_inFlight_of_noInit hn3 p)
      (not_pendingFence_of_nil rfl _)
      hfire
    simpa [c4, c3, e3, MemCell.readAs, MemCell.of] using h
  have hn4 : NoInit c4.history := noInit_append_issued hn3 _ _ (fun _ h => by simp [prodCounterEmit] at h)
  -- Step 4: prod 0 1 runs empty .prodPublish segment
  let e4 : Occurrence := .segment (prod 0 1) ∅ ∅
  let c5 : Config PC :=
    { mem := m4, pending := [], history := [e0, e1, e2, e3, e4]
      pc := Function.update c4.pc (prod 0 1) (some (.waiting (prodPublishEmit 0 1) [] (fun _ => .prodReset))) }
  have hs4 : step L c4 (.agent (prod 0 1)) c5 := by
    have h := step_segment_of (l := L) (c := c4) (a := prod 0 1) (pc := .prodPublish) (m' := m4)
      (by simp [c4]) (by rw [program_prod]; rfl)
      (fun p hp => by rw [program_prod] at hp; simp [prodProg, emptySeg] at hp)
      (by rw [program_prod]; rfl)
    simpa [c5, c4, e4, L, program_prod, prodProg, emptySeg, Next.cursor] using h
  have hn5 : NoInit c5.history := noInit_append_segment hn4 _ _ _
  -- Step 5: prod 0 1 fires prodPublishEmit (increments gemmDoneCell 0 from 0 to 1)
  have hm4_gd0 : m4.cell (gemmDoneCell 0) = .of .nat 0 := by
    rw [w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
    have hc3 := prodStoreSeg_cell inp 0 1 m2 (gemmDoneCell 0)
    rw [if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))] at hc3
    have hm3_gd : m3.cell (gemmDoneCell 0) = m2.cell (gemmDoneCell 0) := by simpa [m3] using hc3
    rw [hm3_gd, w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
    have hc1 := prodStoreSeg_cell inp 0 0 init (gemmDoneCell 0)
    rw [if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))] at hc1
    simpa [m1] using hc1.trans (hclear 0).2.1
  let m6 := w.put m4 (gemmDoneCell 0) (.of .nat 1)
  let e5 : Occurrence := .issued (prod 0 1) (prodPublishEmit 0 1)
  let c6 : Config PC :=
    { mem := m6, pending := [], history := [e0, e1, e2, e3, e4, e5]
      pc := Function.update c5.pc (prod 0 1) (some (.ready .prodReset)) }
  have hs5 : step L c5 (.agent (prod 0 1)) c6 := by
    have hfire : Fire L c5.toMachine (prodPublishEmit 0 1) m6 [] (some (.of .nat 0)) := by
      have hf := Fire.update (l := L) (s := c5.toMachine) (a := prod 0 1) (p := gemmDoneCell 0)
        (m := .atomic .sys .release)
        (f := fun c => match c.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1)
      change Fire L c5.toMachine (prodPublishEmit 0 1) (w.put m4 (gemmDoneCell 0) ((fun c : MemCell => match c.readAs .nat with | some k => MemCell.of .nat (k + 1) | none => MemCell.of .nat 1) (m4.cell (gemmDoneCell 0)))) [] (some (m4.cell (gemmDoneCell 0))) at hf
      rw [hm4_gd0, incCell_of_nat] at hf; exact hf
    have h := step_fire_single_of (l := L) (c := c5) (a := prod 0 1) (by dsimp only [c5]; rw [Function.update_self])
      (actor_within_self _)
      (fun _ p _ hp => by
        simp [prodPublishEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
        exact accessible_local 0 [1] _ _)
      (fun _ p _ _ => not_inFlight_of_noInit hn5 p)
      (not_pendingFence_of_nil rfl _)
      hfire
    simpa [c6, c5, e5] using h
  have hn6 : NoInit c6.history := noInit_append_issued hn5 _ _ (fun _ h => by simp [prodPublishEmit] at h)
  -- Step 6: cons 0 0 runs empty .consGemmWait segment
  have hpc6_c00 : c6.pc (cons 0 0) = some (.ready .consGemmWait) := by
    have h1 : cons 0 0 ≠ prod 0 1 := Ne.symm (prod_ne_cons 0 1 0 0)
    have h2 : cons 0 0 ≠ prod 0 0 := Ne.symm (prod_ne_cons 0 0 0 0)
    dsimp only [c6, c5, c4, c3, c2, c1]
    rw [Function.update_of_ne h1, Function.update_of_ne h1, Function.update_of_ne h1,
      Function.update_of_ne h1, Function.update_of_ne h2, Function.update_of_ne h2]
    rfl
  let e6 : Occurrence := .segment (cons 0 0) ∅ ∅
  let c7 : Config PC :=
    { mem := m6, pending := [], history := [e0, e1, e2, e3, e4, e5, e6]
      pc := Function.update c6.pc (cons 0 0) (some (.waiting (consGemmWaitEmit 0 0) [] (fun _ => .consLocalReduce))) }
  have hs6 : step L c6 (.agent (cons 0 0)) c7 := by
    have h := step_segment_of (l := L) (c := c6) (a := cons 0 0) (pc := .consGemmWait) (m' := m6)
      hpc6_c00 (by rw [program_cons]; rfl)
      (fun p hp => by rw [program_cons] at hp; simp [consProg, emptySeg] at hp)
      (by rw [program_cons]; rfl)
    simpa [c7, c6, e6, L, program_cons, consProg, emptySeg, Next.cursor] using h
  have hn7 : NoInit c7.history := noInit_append_segment hn6 _ _ _
  -- Step 7: cons 0 0 fires consGemmWaitEmit (acquires gemmDoneCell 0 == 1)
  have hm6_gd0 : m6.cell (gemmDoneCell 0) = .of .nat 1 := w.read_same m4 (gemmDoneCell 0) (.of .nat 1)
  let e7 : Occurrence := .issued (cons 0 0) (consGemmWaitEmit 0 0)
  let c8 : Config PC :=
    { mem := m6, pending := [], history := [e0, e1, e2, e3, e4, e5, e6, e7]
      pc := Function.update c7.pc (cons 0 0) (some (.ready .consLocalReduce)) }
  have hs7 : step L c7 (.agent (cons 0 0)) c8 := by
    have hfire : Fire L c7.toMachine (consGemmWaitEmit 0 0) m6 [] (some (.of .nat 1)) := by
      have hf := Fire.wait (l := L) (s := c7.toMachine) (a := cons 0 0)
        (c := .word (gemmDoneCell 0)) (cmp := .eq) (n := 1) (m := .atomic .gpu .acquire) (old := 1)
        (by dsimp only [c7, Machine.count?]; rw [hm6_gd0]; rfl) rfl
      simpa [c7, consGemmWaitEmit] using hf
    have h := step_fire_single_of (l := L) (c := c7) (a := cons 0 0) (by dsimp only [c7]; rw [Function.update_self])
      (actor_within_self _)
      (fun _ p _ hp => by
        simp [consGemmWaitEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
        exact accessible_local 0 [2] _ _)
      (fun _ p _ _ => not_inFlight_of_noInit hn7 p)
      (not_pendingFence_of_nil rfl _)
      hfire
    simpa [c8, c7, e7] using h
  have hn8 : NoInit c8.history := noInit_append_issued hn7 _ _ (fun _ h => by simp [consGemmWaitEmit] at h)
  -- Step 8: cons 0 0 runs .consLocalReduce (reads gemmCell 0 0 0 and gemmCell 0 1 0)
  let vRed := readReal (m6.cell (gemmCell 0 0 0)) + readReal (m6.cell (gemmCell 0 1 0))
  let m9 := writeLocalCell m6 (cons 0 0) "symm_reduce_buffer" 0 (MemCell.real vRed)
  let e8 : Occurrence := .segment (cons 0 0) {gemmCell 0 0 0, gemmCell 0 1 0} {reduceCell 0 0}
  let c9 : Config PC :=
    { mem := m9, pending := [], history := [e0, e1, e2, e3, e4, e5, e6, e7, e8]
      pc := Function.update c8.pc (cons 0 0) (some (.waiting (consBarArriveEmit 0 0) [] (fun _ => .consPreWait))) }
  have hs8 : step L c8 (.agent (cons 0 0)) c9 := by
    have h := step_segment_of (l := L) (c := c8) (a := cons 0 0) (pc := .consLocalReduce) (m' := m9)
      (by simp [c8]) (by rw [program_cons]; rfl)
      (fun p hp => by
        rw [program_cons] at hp
        simp only [consProg, consLocalReduceSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
        refine ⟨?_, not_inFlight_of_noInit hn8 p⟩
        rcases hp with (rfl | rfl) | rfl <;> exact accessible_local 0 [2] _ _)
      (by rw [program_cons]; rfl)
    simpa [c9, c8, m9, vRed, e8, L, program_cons, consProg, consLocalReduceSeg, Next.cursor] using h
  -- Assemble the 9-step Run
  have hrun : Run L (L.initial init)
      [.agent (prod 0 0), .agent (prod 0 0), .agent (prod 0 1), .agent (prod 0 1),
       .agent (prod 0 1), .agent (prod 0 1), .agent (cons 0 0), .agent (cons 0 0),
       .agent (cons 0 0)] c9 :=
    run_cons hs0 (run_cons hs1 (run_cons hs2 (run_cons hs3 (run_cons hs4
      (run_cons hs5 (run_cons hs6 (run_cons hs7 (run_cons hs8 (Run.nil _)))))))))
  -- Show DataRace between index 0 (e0) and index 8 (e8) on gemmCell 0 0 0
  have hrace : DataRace L c9.history := by
    refine ⟨0, 8, e0, e8, gemmCell 0 0 0, .store, .load, .plain, .plain,
      by decide, rfl, rfl, ?_, ?_, Or.inl rfl, ?_, ?_⟩
    · simp [e0, Occurrence.access]
    · simp [e8, Occurrence.access]
    · simp [Mode.AtomicFor]
    · intro hhb
      have hle1 : 8 ≤ 1 := hb_closed (S := fun i => i ≤ 1) (fun i j hi hdir => by
        rcases hdir with ⟨x, y, hx, hy, hlt, hcase⟩
        have hjlt : j < 9 := by
          have := (List.getElem?_eq_some_iff.mp hy).1
          simpa [c9] using this
        have hi01 : i = 0 ∨ i = 1 := by omega
        rcases hi01 with rfl | rfl
        · have : j = 1 := by
            by_contra hjne
            exact no_directHB_from_segment_other_actor (hi := rfl) (hj_ne := fun y' hy' => by
              have hcases : j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 ∨ j = 8 := by omega
              rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
                (simp [c9] at hy'; subst hy'; simp [e2, e3, e4, e5, e6, e7, e8, Occurrence.program?, prod, cons]))
              ⟨x, y, hx, hy, hlt, hcase⟩
          omega
        · exfalso
          simp [c9] at hx; subst hx
          have hj28 : j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 ∨ j = 8 := by omega
          rcases hcase with ⟨a', hpx, hpy⟩ | hround | ⟨_, _, hev, _⟩ |
              ⟨⟨a1', a2'⟩, ⟨b1', b2'⟩, c', m', hea, heb, hrel, _, hsync⟩ | hcnt | hbar | hquiet
          · simp [e1, Occurrence.program?] at hpx; subst hpx
            rcases hj28 with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
              (simp [c9] at hy; subst hy; simp [e2, e3, e4, e5, e6, e7, e8, Occurrence.program?, prod, cons] at hpy)
          · obtain ⟨c', _, _, _, _, _, _, hkind, _, _, _, _, _, _, _, hsrc, _⟩ := hround
            simp [c9, e1, Occurrence.event?, prodCounterEmit, Event.bump?] at hsrc
          · simp [e1, Occurrence.event?, prodCounterEmit] at hev
          · simp [e1, Occurrence.event?, prodCounterEmit] at hea
            rcases hea with ⟨rfl, rfl⟩
            rcases hsync with ⟨c'', m₁, m₂, hrel', hacq', hpair⟩
            simp [Event.releaseOf?, counterOrder] at hrel'
            rcases hrel' with ⟨_, rfl, rfl⟩
            rcases hj28 with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
              (simp [c9] at hy; subst hy
               simp [e2, e3, e4, e5, e6, e7, e8, Occurrence.event?, prodCounterEmit, prodPublishEmit, consGemmWaitEmit] at heb
               try (rcases heb with ⟨rfl, rfl⟩
                    simp [Event.acquireOf?, counterOrder, Counter.word.injEq, cntCell, gemmDoneCell, Addr.mk.injEq] at hacq'
                    try (rcases hacq' with ⟨_, rfl⟩; simp [Mode.Pairs, MemOrder.acquires] at hpair)))
          · obtain ⟨_, _, _, c', _, _, _, _, _, _, hsrc, hbmp, _, _⟩ := hcnt
            simp [c9, e1, Occurrence.event?, prodCounterEmit] at hsrc
            rcases hsrc with ⟨_, rfl⟩
            simp [Event.bump?] at hbmp
          · obtain ⟨_, _, _, hdel⟩ := hbar.delivered
            simp [c9, e1] at hdel
          · obtain ⟨_, _, _, hdel⟩ := hquiet.delivered
            simp [c9, e1] at hdel) (by omega) hhb
      omega
  exact hdrf _ _ hrun hrace

/-- Corollary: `d5Launch false true` fails `ImplementsAll` for every postcondition `P`. -/
theorem unrepaired_counter_not_implementsAll (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclear : ClearedD5Flags init) (P : Config PC → Prop) :
    ¬ ImplementsAll (d5Launch false true inp reach w) init P :=
  fun h => unrepaired_counter_not_drf inp reach w hclear h.1.2.1

/-! ### Negative 2: Missing pre-publish grid barrier (`withPreBarrier = false`) -/

/-- Under `withPreBarrier = false` (matching `D5:616-624` where CTA 0 publishes `topkDoneCell r`
without a pre-publish grid barrier waiting for CTA 1's `consLocalReduceSeg`), the 8-actor launch
`d5Launch true false inp reach w` admits an explicit **completed** run from any `ClearedD5Flags`
state in which:
1. `cons 1 1`'s `consAllReduceSeg` reads `reduceCell 0 1` before `cons 0 1`'s `consLocalReduceSeg`
   writes `reduceCell 0 1`, producing a signed `DataRace` (`¬ DRF`), and
2. `final.mem.cell (outCell 1 1)` equals
   `MemCell.real (readReal (init.cell (reduceCell 0 1)) + (inp 1 0 1 + inp 1 1 1))`,
   which disagrees with `MemCell.real (expectedOutput inp 1 1)` whenever the initial sentinel at
   `reduceCell 0 1` differs from `inp 0 0 1 + inp 0 1 1`. -/
theorem no_pre_barrier_race_and_wrong_output (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclear : ClearedD5Flags init) :
    ∃ sched final,
      Run (d5Launch true false inp reach w) ((d5Launch true false inp reach w).initial init) sched final ∧
      Complete final ∧
      DataRace (d5Launch true false inp reach w) final.history ∧
      final.mem.cell (outCell 1 1) =
        MemCell.real (readReal (init.cell (reduceCell 0 1)) + (inp 1 0 1 + inp 1 1 1)) := by
  set L := d5Launch true false inp reach w
  -- Helper A: run both producers on rank `r` to completion (`gemmDoneCell r = 1`, `cntCell r = 0`).
  have hprod_rank : ∀ (r : Fin 2) (c : Config PC),
      c.pending = [] → NoInit c.history →
      c.pc (prod r 0) = some (.ready .prodStore) →
      c.pc (prod r 1) = some (.ready .prodStore) →
      c.mem.cell (cntCell r.val) = .of .nat 0 →
      c.mem.cell (gemmDoneCell r.val) = .of .nat 0 →
      ∃ sched c',
        Run L c sched c' ∧
        c'.pending = [] ∧ NoInit c'.history ∧
        c'.pc = Function.update (Function.update c.pc (prod r 0) none) (prod r 1) none ∧
        c'.mem.cell (gemmDoneCell r.val) = .of .nat 1 ∧
        (∀ p : Fin 2, c'.mem.cell (gemmCell r.val 0 p.val) = MemCell.real (inp r 0 p)) ∧
        (∀ p : Fin 2, c'.mem.cell (gemmCell r.val 1 p.val) = MemCell.real (inp r 1 p)) ∧
        (∀ q : Addr, q ≠ cntCell r.val → q ≠ gemmDoneCell r.val →
          (∀ k p : Fin 2, q ≠ gemmCell r.val k.val p.val) →
          c'.mem.cell q = c.mem.cell q) ∧
        (∀ r' : Fin 2, Counter.value L.initialCount c'.trace (gridBar r') =
          Counter.value L.initialCount c.trace (gridBar r')) := by
    intro r c hpen hn hp0 hp1 hcnt0 hgd0_init
    let m1 := writeLocalCell2 c.mem (prod r 0) "grouped_gemm_out" 0 (MemCell.real (inp r 0 0))
                1 (MemCell.real (inp r 0 1))
    let e0 : Occurrence := .segment (prod r 0) ∅ {gemmCell r.val 0 0, gemmCell r.val 0 1}
    let c1 : Config PC :=
      { mem := m1, pending := [], history := c.history ++ [e0]
        pc := Function.update c.pc (prod r 0) (some (.waiting (prodCounterEmit true r 0) []
          (fun vs => match vs.head? with
            | some (some cell) => if cell.readAs .nat = some 1 then .prodPublish else .prodDone
            | _ => .prodDone))) }
    have hs0 : step L c (.agent (prod r 0)) c1 := by
      have h := step_segment_of (l := L) (c := c) (a := prod r 0) (pc := .prodStore) (m' := m1)
        hp0 (by rw [program_prod]; rfl)
        (fun p hp => by
          rw [program_prod] at hp
          simp only [prodProg, prodStoreSeg, Set.empty_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
          refine ⟨?_, not_inFlight_of_noInit hn p⟩
          rcases hp with rfl | rfl <;> exact accessible_local r [0] _ _)
        (by rw [program_prod]; rfl)
      simpa [c1, m1, e0, hpen, L, program_prod, prodProg, prodStoreSeg, Next.cursor] using h
    have hn1 : NoInit c1.history := noInit_append_segment hn _ _ _
    have hm1_cell : ∀ q, m1.cell q =
        if q = gemmCell r.val 0 1 then MemCell.real (inp r 0 1)
        else if q = gemmCell r.val 0 0 then MemCell.real (inp r 0 0)
        else c.mem.cell q :=
      fun q => prodStoreSeg_cell inp r 0 c.mem q
    have hm1_cnt : m1.cell (cntCell r.val) = .of .nat 0 := by
      rw [hm1_cell, if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
          if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      exact hcnt0
    let m2 := w.put m1 (cntCell r.val) (.of .nat 1)
    let e1 : Occurrence := .issued (prod r 0) (prodCounterEmit true r 0)
    let c2 : Config PC :=
      { mem := m2, pending := [], history := c.history ++ [e0, e1]
        pc := Function.update c1.pc (prod r 0) (some (.ready .prodDone)) }
    have hs1 : step L c1 (.agent (prod r 0)) c2 := by
      have hfire : Fire L c1.toMachine (prodCounterEmit true r 0) m2 [] (some (.of .nat 0)) := by
        have hf := Fire.update (l := L) (s := c1.toMachine) (a := prod r 0) (p := cntCell r.val)
          (m := .atomic .gpu .acqRel)
          (f := fun cell => match cell.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1)
        change Fire L c1.toMachine (prodCounterEmit true r 0) (w.put m1 (cntCell r.val) ((fun c : MemCell => match c.readAs .nat with | some k => MemCell.of .nat (k + 1) | none => MemCell.of .nat 1) (m1.cell (cntCell r.val)))) [] (some (m1.cell (cntCell r.val))) at hf
        rw [hm1_cnt, incCell_of_nat] at hf; exact hf
      have h := step_fire_single_of (l := L) (c := c1) (a := prod r 0) (by dsimp only [c1]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ p _ hp => by
          simp [prodCounterEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
          exact accessible_local r [0] _ _)
        (fun _ p _ _ => not_inFlight_of_noInit hn1 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c2, c1, e1, List.append_assoc, MemCell.readAs, MemCell.of] using h
    have hn2 : NoInit c2.history := by
      simpa [c2, c1, List.append_assoc] using noInit_append_occ (o := e1) hn1 (by simp [e1, Occurrence.event?, prodCounterEmit])
    let e2 : Occurrence := .segment (prod r 0) ∅ ∅
    let c3 : Config PC :=
      { mem := m2, pending := [], history := c.history ++ [e0, e1, e2]
        pc := Function.update c2.pc (prod r 0) none }
    have hs2 : step L c2 (.agent (prod r 0)) c3 := by
      have h := step_segment_of (l := L) (c := c2) (a := prod r 0) (pc := .prodDone) (m' := m2)
        (by simp [c2]) (by rw [program_prod]; rfl)
        (fun p hp => by rw [program_prod] at hp; simp [prodProg, emptySeg] at hp)
        (by rw [program_prod]; rfl)
      simpa [c3, c2, e2, L, program_prod, prodProg, emptySeg, Next.cursor, List.append_assoc] using h
    have hn3 : NoInit c3.history := by
      simpa [c3, c2, List.append_assoc] using noInit_append_occ (o := e2) hn2 (by simp [e2, Occurrence.event?])
    have hne10 : prod r 1 ≠ prod r 0 := fun h => by have := (prod_inj h).2; simp at this
    have hp1_c3 : c3.pc (prod r 1) = some (.ready .prodStore) := by
      simp [c3, c2, c1, Function.update_of_ne hne10, hp1]
    let m4 := writeLocalCell2 m2 (prod r 1) "grouped_gemm_out" 2 (MemCell.real (inp r 1 0))
                3 (MemCell.real (inp r 1 1))
    let e3 : Occurrence := .segment (prod r 1) ∅ {gemmCell r.val 1 0, gemmCell r.val 1 1}
    let c4 : Config PC :=
      { mem := m4, pending := [], history := c.history ++ [e0, e1, e2, e3]
        pc := Function.update c3.pc (prod r 1) (some (.waiting (prodCounterEmit true r 1) []
          (fun vs => match vs.head? with
            | some (some cell) => if cell.readAs .nat = some 1 then .prodPublish else .prodDone
            | _ => .prodDone))) }
    have hs3 : step L c3 (.agent (prod r 1)) c4 := by
      have h := step_segment_of (l := L) (c := c3) (a := prod r 1) (pc := .prodStore) (m' := m4)
        hp1_c3 (by rw [program_prod]; rfl)
        (fun p hp => by
          rw [program_prod] at hp
          simp only [prodProg, prodStoreSeg, Set.empty_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
          refine ⟨?_, not_inFlight_of_noInit hn3 p⟩
          rcases hp with rfl | rfl <;> exact accessible_local r [1] _ _)
        (by rw [program_prod]; rfl)
      simpa [c4, c3, m4, e3, L, program_prod, prodProg, prodStoreSeg, Next.cursor, List.append_assoc] using h
    have hn4 : NoInit c4.history := by
      simpa [c4, c3, List.append_assoc] using noInit_append_occ (o := e3) hn3 (by simp [e3, Occurrence.event?])
    have hm4_cell : ∀ q, m4.cell q =
        if q = gemmCell r.val 1 1 then MemCell.real (inp r 1 1)
        else if q = gemmCell r.val 1 0 then MemCell.real (inp r 1 0)
        else m2.cell q :=
      fun q => prodStoreSeg_cell inp r 1 m2 q
    have hm4_cnt : m4.cell (cntCell r.val) = .of .nat 1 := by
      rw [hm4_cell, if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
          if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      exact w.read_same m1 (cntCell r.val) (.of .nat 1)
    let m5 := w.put m4 (cntCell r.val) (.of .nat 2)
    let e4 : Occurrence := .issued (prod r 1) (prodCounterEmit true r 1)
    let c5 : Config PC :=
      { mem := m5, pending := [], history := c.history ++ [e0, e1, e2, e3, e4]
        pc := Function.update c4.pc (prod r 1) (some (.ready .prodPublish)) }
    have hs4 : step L c4 (.agent (prod r 1)) c5 := by
      have hfire : Fire L c4.toMachine (prodCounterEmit true r 1) m5 [] (some (.of .nat 1)) := by
        have hf := Fire.update (l := L) (s := c4.toMachine) (a := prod r 1) (p := cntCell r.val)
          (m := .atomic .gpu .acqRel)
          (f := fun cell => match cell.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1)
        change Fire L c4.toMachine (prodCounterEmit true r 1) (w.put m4 (cntCell r.val) ((fun c : MemCell => match c.readAs .nat with | some k => MemCell.of .nat (k + 1) | none => MemCell.of .nat 1) (m4.cell (cntCell r.val)))) [] (some (m4.cell (cntCell r.val))) at hf
        rw [hm4_cnt, incCell_of_nat] at hf; exact hf
      have h := step_fire_single_of (l := L) (c := c4) (a := prod r 1) (by dsimp only [c4]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ p _ hp => by
          simp [prodCounterEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
          exact accessible_local r [1] _ _)
        (fun _ p _ _ => not_inFlight_of_noInit hn4 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c5, c4, e4, List.append_assoc, MemCell.readAs, MemCell.of] using h
    have hn5 : NoInit c5.history := by
      simpa [c5, c4, List.append_assoc] using noInit_append_occ (o := e4) hn4 (by simp [e4, Occurrence.event?, prodCounterEmit])
    let e5 : Occurrence := .segment (prod r 1) ∅ ∅
    let c6 : Config PC :=
      { mem := m5, pending := [], history := c.history ++ [e0, e1, e2, e3, e4, e5]
        pc := Function.update c5.pc (prod r 1) (some (.waiting (prodPublishEmit r 1) [] (fun _ => .prodReset))) }
    have hs5 : step L c5 (.agent (prod r 1)) c6 := by
      have h := step_segment_of (l := L) (c := c5) (a := prod r 1) (pc := .prodPublish) (m' := m5)
        (by simp [c5]) (by rw [program_prod]; rfl)
        (fun p hp => by rw [program_prod] at hp; simp [prodProg, emptySeg] at hp)
        (by rw [program_prod]; rfl)
      simpa [c6, c5, e5, L, program_prod, prodProg, emptySeg, Next.cursor, List.append_assoc] using h
    have hn6 : NoInit c6.history := by
      simpa [c6, c5, List.append_assoc] using noInit_append_occ (o := e5) hn5 (by simp [e5, Occurrence.event?])
    have hm5_gd : m5.cell (gemmDoneCell r.val) = .of .nat 0 := by
      rw [w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [hm4_cell, if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [hm1_cell, if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      exact hgd0_init
    let m7 := w.put m5 (gemmDoneCell r.val) (.of .nat 1)
    let e6 : Occurrence := .issued (prod r 1) (prodPublishEmit r 1)
    let c7 : Config PC :=
      { mem := m7, pending := [], history := c.history ++ [e0, e1, e2, e3, e4, e5, e6]
        pc := Function.update c6.pc (prod r 1) (some (.ready .prodReset)) }
    have hs6 : step L c6 (.agent (prod r 1)) c7 := by
      have hfire : Fire L c6.toMachine (prodPublishEmit r 1) m7 [] (some (.of .nat 0)) := by
        have hf := Fire.update (l := L) (s := c6.toMachine) (a := prod r 1) (p := gemmDoneCell r.val)
          (m := .atomic .sys .release)
          (f := fun cell => match cell.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1)
        change Fire L c6.toMachine (prodPublishEmit r 1) (w.put m5 (gemmDoneCell r.val) ((fun c : MemCell => match c.readAs .nat with | some k => MemCell.of .nat (k + 1) | none => MemCell.of .nat 1) (m5.cell (gemmDoneCell r.val)))) [] (some (m5.cell (gemmDoneCell r.val))) at hf
        rw [hm5_gd, incCell_of_nat] at hf; exact hf
      have h := step_fire_single_of (l := L) (c := c6) (a := prod r 1) (by dsimp only [c6]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ p _ hp => by
          simp [prodPublishEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
          exact accessible_local r [1] _ _)
        (fun _ p _ _ => not_inFlight_of_noInit hn6 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c7, c6, e6, List.append_assoc] using h
    have hn7 : NoInit c7.history := by
      simpa [c7, c6, List.append_assoc] using noInit_append_occ (o := e6) hn6 (by simp [e6, Occurrence.event?, prodPublishEmit])
    let m8 := writeLocalCell m7 (prod r 1) "gemm_counter" 0 (.of .nat 0)
    let e7 : Occurrence := .segment (prod r 1) ∅ {cntCell r.val}
    let c8 : Config PC :=
      { mem := m8, pending := [], history := c.history ++ [e0, e1, e2, e3, e4, e5, e6, e7]
        pc := Function.update c7.pc (prod r 1) none }
    have hs7 : step L c7 (.agent (prod r 1)) c8 := by
      have h := step_segment_of (l := L) (c := c7) (a := prod r 1) (pc := .prodReset) (m' := m8)
        (by simp [c7]) (by rw [program_prod]; rfl)
        (fun p hp => by
          rw [program_prod] at hp; simp [prodProg, prodResetSeg] at hp; subst hp
          exact ⟨accessible_local r [1] _ _, not_inFlight_of_noInit hn7 _⟩)
        (by rw [program_prod]; rfl)
      simpa [c8, c7, m8, e7, L, program_prod, prodProg, prodResetSeg, Next.cursor, List.append_assoc] using h
    have hn8 : NoInit c8.history := by
      simpa [c8, c7, List.append_assoc] using noInit_append_occ (o := e7) hn7 (by simp [e7, Occurrence.event?])
    have hm8_cell : ∀ q, m8.cell q = if q = cntCell r.val then .of .nat 0 else m7.cell q :=
      fun q => prodResetSeg_cell r 1 m7 q
    refine ⟨_, c8,
      run_cons hs0 (run_cons hs1 (run_cons hs2 (run_cons hs3
        (run_cons hs4 (run_cons hs5 (run_cons hs6 (run_cons hs7 (Run.nil _)))))))),
      rfl, hn8, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · funext a
      by_cases h1 : a = prod r 1
      · subst h1; simp [c8]
      · by_cases h0 : a = prod r 0
        · subst h0; simp [c8, c7, c6, c5, c4, c3, Function.update_of_ne h1]
        · simp [c8, c7, c6, c5, c4, c3, c2, c1, Function.update_of_ne h1, Function.update_of_ne h0]
    · simp only [c8]
      rw [hm8_cell, if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      exact w.read_same m5 (gemmDoneCell r.val) (.of .nat 1)
    · intro p
      simp only [c8]
      rw [hm8_cell, if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [hm4_cell]
      have hne1 : gemmCell r.val 0 p.val ≠ gemmCell r.val 1 1 := by
        intro h; have := congrArg Addr.offset h; simp [gemmCell] at this; omega
      have hne0 : gemmCell r.val 0 p.val ≠ gemmCell r.val 1 0 := by
        intro h; have := congrArg Addr.offset h; simp [gemmCell] at this; omega
      rw [if_neg hne1, if_neg hne0]
      rw [w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [hm1_cell]
      fin_cases p
      · have hne01 : gemmCell r.val 0 0 ≠ gemmCell r.val 0 1 := by
          intro h; have := congrArg Addr.offset h; simp [gemmCell] at this
        simp [hne01]
      · simp
    · intro p
      simp only [c8]
      rw [hm8_cell, if_neg (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [w.read_other _ _ _ _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      rw [hm4_cell]
      fin_cases p
      · have hne01 : gemmCell r.val 1 0 ≠ gemmCell r.val 1 1 := by
          intro h; have := congrArg Addr.offset h; simp [gemmCell] at this
        simp [hne01]
      · simp
    · intro q hqCnt hqGd hqGemm
      simp only [c8]
      rw [hm8_cell, if_neg hqCnt]
      rw [w.read_other _ _ _ _ hqGd]
      rw [w.read_other _ _ _ _ hqCnt]
      rw [hm4_cell, if_neg (by simpa using hqGemm 1 1), if_neg (by simpa using hqGemm 1 0)]
      rw [w.read_other _ _ _ _ hqCnt]
      rw [hm1_cell, if_neg (by simpa using hqGemm 0 1), if_neg (by simpa using hqGemm 0 0)]
    · intro r'
      change Counter.value L.initialCount ((c.history ++ [e0, e1, e2, e3, e4, e5, e6, e7]).filterMap Occurrence.event?) (gridBar r') = _
      simp [Counter.value, List.filterMap_append, Occurrence.event?, e0, e1, e2, e3, e4, e5, e6, e7,
        prodCounterEmit, prodPublishEmit, Event.bump?, gridBar, Machine.trace]
  -- Helper B: run cons r 0 from .consGemmWait through publish (topkDoneCell r := 1, -> .consPoll0)
  have hcons0_pub : ∀ (r : Fin 2) (c : Config PC),
      c.pending = [] → NoInit c.history →
      c.pc (cons r 0) = some (.ready .consGemmWait) →
      c.mem.cell (gemmDoneCell r.val) = .of .nat 1 →
      ∃ sched c',
        Run L c sched c' ∧
        c'.pending = [] ∧ NoInit c'.history ∧
        c'.pc = Function.update c.pc (cons r 0) (some (.ready .consPoll0)) ∧
        c'.mem.cell (topkDoneCell r.val) = .of .nat 1 ∧
        (∀ q : Addr, q ≠ reduceCell r.val 0 → q ≠ topkDoneCell r.val → c'.mem.cell q = c.mem.cell q) ∧
        (∀ r' : Fin 2, Counter.value L.initialCount c'.trace (gridBar r') =
          Counter.value L.initialCount c.trace (gridBar r')) := by
    intro r c hpen hn hpc hgd
    let e0 : Occurrence := .segment (cons r 0) ∅ ∅
    let c1 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0]
        pc := Function.update c.pc (cons r 0) (some (.waiting (consGemmWaitEmit r 0) [] (fun _ => .consLocalReduce))) }
    have hs0 : step L c (.agent (cons r 0)) c1 := by
      have h := step_segment_of (l := L) (c := c) (a := cons r 0) (pc := .consGemmWait) (m' := c.mem)
        hpc (by rw [program_cons]; rfl)
        (fun p hp => by rw [program_cons] at hp; simp [consProg, emptySeg] at hp)
        (by rw [program_cons]; rfl)
      simpa [c1, e0, hpen, L, program_cons, consProg, emptySeg, Next.cursor] using h
    have hn1 : NoInit c1.history := noInit_append_segment hn _ _ _
    let e1 : Occurrence := .issued (cons r 0) (consGemmWaitEmit r 0)
    let c2 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0, e1]
        pc := Function.update c1.pc (cons r 0) (some (.ready .consLocalReduce)) }
    have hs1 : step L c1 (.agent (cons r 0)) c2 := by
      have hfire : Fire L c1.toMachine (consGemmWaitEmit r 0) c.mem [] (some (.of .nat 1)) := by
        have hf := Fire.wait (l := L) (s := c1.toMachine) (a := cons r 0)
          (c := .word (gemmDoneCell r.val)) (cmp := .eq) (n := 1) (m := .atomic .gpu .acquire) (old := 1)
          (by dsimp only [c1, Machine.count?]; rw [hgd]; rfl) rfl
        simpa [c1, consGemmWaitEmit] using hf
      have h := step_fire_single_of (l := L) (c := c1) (a := cons r 0) (by dsimp only [c1]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ p _ hp => by
          simp [consGemmWaitEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
          exact accessible_local r [2] _ _)
        (fun _ p _ _ => not_inFlight_of_noInit hn1 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c2, c1, e1, List.append_assoc] using h
    have hn2 : NoInit c2.history := by
      simpa [c2, c1, List.append_assoc] using noInit_append_occ (o := e1) hn1 (by simp [e1, Occurrence.event?, consGemmWaitEmit])
    let vRed := readReal (c.mem.cell (gemmCell r.val 0 0)) + readReal (c.mem.cell (gemmCell r.val 1 0))
    let m3 := writeLocalCell c.mem (cons r 0) "symm_reduce_buffer" 0 (MemCell.real vRed)
    let e2 : Occurrence := .segment (cons r 0) {gemmCell r.val 0 0, gemmCell r.val 1 0} {reduceCell r.val 0}
    let c3 : Config PC :=
      { mem := m3, pending := [], history := c.history ++ [e0, e1, e2]
        pc := Function.update c2.pc (cons r 0) (some (.waiting (consPublishEmit r) [] (fun _ => .consPoll0))) }
    have hs2 : step L c2 (.agent (cons r 0)) c3 := by
      have h := step_segment_of (l := L) (c := c2) (a := cons r 0) (pc := .consLocalReduce) (m' := m3)
        (by simp [c2]) (by rw [program_cons]; rfl)
        (fun p hp => by
          rw [program_cons] at hp
          simp only [consProg, consLocalReduceSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
          refine ⟨?_, not_inFlight_of_noInit hn2 p⟩
          rcases hp with (rfl | rfl) | rfl <;> exact accessible_local r [2] _ _)
        (by rw [program_cons]; rfl)
      simpa [c3, c2, m3, vRed, e2, L, program_cons, consProg, consLocalReduceSeg, Next.cursor, List.append_assoc] using h
    have hn3 : NoInit c3.history := by
      simpa [c3, c2, List.append_assoc] using noInit_append_occ (o := e2) hn2 (by simp [e2, Occurrence.event?])
    let m4 := w.put m3 (topkDoneCell r.val) (.of .nat 1)
    let e3 : Occurrence := .issued (cons r 0) (consPublishEmit r)
    let c4 : Config PC :=
      { mem := m4, pending := [], history := c.history ++ [e0, e1, e2, e3]
        pc := Function.update c3.pc (cons r 0) (some (.ready .consPoll0)) }
    have hs3 : step L c3 (.agent (cons r 0)) c4 := by
      have hfire : Fire L c3.toMachine (consPublishEmit r) m4 [] none := by
        have hf := Fire.store (l := L) (s := c3.toMachine) (a := cons r 0) (p := topkDoneCell r.val)
          (m := .atomic .sys .release) (v := .of .nat 1)
        simpa [c3, m4, consPublishEmit, L, d5Launch] using hf
      have h := step_fire_single_of (l := L) (c := c3) (a := cons r 0) (by dsimp only [c3]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ p _ hp => by
          simp [consPublishEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
          exact accessible_symm _ _ _ _ rfl)
        (fun _ p _ _ => not_inFlight_of_noInit hn3 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c4, c3, e3, List.append_assoc] using h
    have hn4 : NoInit c4.history := by
      simpa [c4, c3, List.append_assoc] using noInit_append_occ (o := e3) hn3 (by simp [e3, Occurrence.event?, consPublishEmit])
    have hm3_cell : ∀ q, m3.cell q = if q = reduceCell r.val 0 then MemCell.real vRed else c.mem.cell q :=
      fun q => consLocalReduceSeg_cell r 0 c.mem q
    refine ⟨_, c4, run_cons hs0 (run_cons hs1 (run_cons hs2 (run_cons hs3 (Run.nil _)))),
      rfl, hn4, ?_, w.read_same m3 (topkDoneCell r.val) (.of .nat 1), ?_, ?_⟩
    · funext a
      by_cases ha : a = cons r 0
      · subst ha; simp [c4]
      · simp [c4, c3, c2, c1, Function.update_of_ne ha]
    · intro q hqRed hqTopk
      simp only [c4]
      rw [w.read_other _ _ _ _ hqTopk, hm3_cell, if_neg hqRed]
    · intro r'
      change Counter.value L.initialCount ((c.history ++ [e0, e1, e2, e3]).filterMap Occurrence.event?) (gridBar r') = _
      simp [Counter.value, List.filterMap_append, Occurrence.event?, e0, e1, e2, e3,
        consGemmWaitEmit, consPublishEmit, Event.bump?, gridBar, Machine.trace]
  -- Helper C: run cons r 0 from .consPoll0 through .consPostArrive (increments gridBar r by 1, -> .consPostWait)
  have hcons0_poll_arr : ∀ (r : Fin 2) (c : Config PC),
      c.pending = [] → NoInit c.history →
      c.pc (cons r 0) = some (.ready .consPoll0) →
      c.mem.cell (topkDoneCell 0) = .of .nat 1 →
      c.mem.cell (topkDoneCell 1) = .of .nat 1 →
      ∃ sched c',
        Run L c sched c' ∧
        c'.pending = [] ∧ NoInit c'.history ∧
        c'.mem = c.mem ∧
        c'.pc = Function.update c.pc (cons r 0) (some (.ready .consPostWait)) ∧
        (∀ r' : Fin 2, Counter.value L.initialCount c'.trace (gridBar r') =
          Counter.value L.initialCount c.trace (gridBar r') + if r' = r then 1 else 0) ∧
        c'.history.length = c.history.length + 6 ∧
        (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
        (∀ j y, c.history.length ≤ j → c'.history[j]? = some y → y.program? = some (cons r 0)) := by
    intro r c hpen hn hpc ht0 ht1
    let e0 : Occurrence := .segment (cons r 0) ∅ ∅
    let c1 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0]
        pc := Function.update c.pc (cons r 0) (some (.waiting (consPollEmit r 0) [] (fun _ => .consPoll1))) }
    have hs0 : step L c (.agent (cons r 0)) c1 := by
      have h := step_segment_of (l := L) (c := c) (a := cons r 0) (pc := .consPoll0) (m' := c.mem)
        hpc (by rw [program_cons]; rfl)
        (fun p hp => by rw [program_cons] at hp; simp [consProg, emptySeg] at hp)
        (by rw [program_cons]; rfl)
      simpa [c1, e0, hpen, L, program_cons, consProg, emptySeg, Next.cursor] using h
    have hn1 : NoInit c1.history := noInit_append_segment hn _ _ _
    let e1 : Occurrence := .issued (cons r 0) (consPollEmit r 0)
    let c2 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0, e1]
        pc := Function.update c1.pc (cons r 0) (some (.ready .consPoll1)) }
    have hs1 : step L c1 (.agent (cons r 0)) c2 := by
      have hfire : Fire L c1.toMachine (consPollEmit r 0) c.mem [] (some (.of .nat 1)) := by
        have hf := Fire.wait (l := L) (s := c1.toMachine) (a := cons r 0)
          (c := .word (topkDoneCell 0)) (cmp := .eq) (n := 1) (m := .atomic .sys .acquire) (old := 1)
          (by dsimp only [c1, Machine.count?]; rw [ht0]; rfl) rfl
        simpa [c1, consPollEmit] using hf
      have h := step_fire_single_of (l := L) (c := c1) (a := cons r 0) (by dsimp only [c1]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ p _ hp => by
          simp [consPollEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
          exact accessible_symm _ _ _ _ rfl)
        (fun _ p _ _ => not_inFlight_of_noInit hn1 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c2, c1, e1, List.append_assoc] using h
    have hn2 : NoInit c2.history := by
      simpa [c2, c1, List.append_assoc] using noInit_append_occ (o := e1) hn1 (by simp [e1, Occurrence.event?, consPollEmit])
    let e2 : Occurrence := .segment (cons r 0) ∅ ∅
    let c3 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0, e1, e2]
        pc := Function.update c2.pc (cons r 0) (some (.waiting (consPollEmit r 1) [] (fun _ => .consPostArrive))) }
    have hs2 : step L c2 (.agent (cons r 0)) c3 := by
      have h := step_segment_of (l := L) (c := c2) (a := cons r 0) (pc := .consPoll1) (m' := c.mem)
        (by simp [c2]) (by rw [program_cons]; rfl)
        (fun p hp => by rw [program_cons] at hp; simp [consProg, emptySeg] at hp)
        (by rw [program_cons]; rfl)
      simpa [c3, c2, e2, L, program_cons, consProg, emptySeg, Next.cursor, List.append_assoc] using h
    have hn3 : NoInit c3.history := by
      simpa [c3, c2, List.append_assoc] using noInit_append_occ (o := e2) hn2 (by simp [e2, Occurrence.event?])
    let e3 : Occurrence := .issued (cons r 0) (consPollEmit r 1)
    let c4 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0, e1, e2, e3]
        pc := Function.update c3.pc (cons r 0) (some (.ready .consPostArrive)) }
    have hs3 : step L c3 (.agent (cons r 0)) c4 := by
      have hfire : Fire L c3.toMachine (consPollEmit r 1) c.mem [] (some (.of .nat 1)) := by
        have hf := Fire.wait (l := L) (s := c3.toMachine) (a := cons r 0)
          (c := .word (topkDoneCell 1)) (cmp := .eq) (n := 1) (m := .atomic .sys .acquire) (old := 1)
          (by dsimp only [c3, Machine.count?]; rw [ht1]; rfl) rfl
        simpa [c3, consPollEmit] using hf
      have h := step_fire_single_of (l := L) (c := c3) (a := cons r 0) (by dsimp only [c3]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ p _ hp => by
          simp [consPollEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
          exact accessible_symm _ _ _ _ rfl)
        (fun _ p _ _ => not_inFlight_of_noInit hn3 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c4, c3, e3, List.append_assoc] using h
    have hn4 : NoInit c4.history := by
      simpa [c4, c3, List.append_assoc] using noInit_append_occ (o := e3) hn3 (by simp [e3, Occurrence.event?, consPollEmit])
    let e4 : Occurrence := .segment (cons r 0) ∅ ∅
    let c5 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0, e1, e2, e3, e4]
        pc := Function.update c4.pc (cons r 0) (some (.waiting (consBarArriveEmit r 0) [] (fun _ => .consPostWait))) }
    have hs4 : step L c4 (.agent (cons r 0)) c5 := by
      have h := step_segment_of (l := L) (c := c4) (a := cons r 0) (pc := .consPostArrive) (m' := c.mem)
        (by simp [c4]) (by rw [program_cons]; rfl)
        (fun p hp => by rw [program_cons] at hp; simp [consProg, emptySeg] at hp)
        (by rw [program_cons]; rfl)
      simpa [c5, c4, e4, L, program_cons, consProg, emptySeg, Next.cursor, List.append_assoc] using h
    have hn5 : NoInit c5.history := by
      simpa [c5, c4, List.append_assoc] using noInit_append_occ (o := e4) hn4 (by simp [e4, Occurrence.event?])
    let e5 : Occurrence := .issued (cons r 0) (consBarArriveEmit r 0)
    let c6 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0, e1, e2, e3, e4, e5]
        pc := Function.update c5.pc (cons r 0) (some (.ready .consPostWait)) }
    have hs5 : step L c5 (.agent (cons r 0)) c6 := by
      have hfire : Fire L c5.toMachine (consBarArriveEmit r 0) c.mem [] none := by
        have hf := Fire.bump (l := L) (s := c5.toMachine) (a := cons r 0)
          (b := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
          (old := Counter.value L.initialCount c5.trace (gridBar r))
          (fun _ => by simp [Machine.count?, gridBar])
        simpa [c5, consBarArriveEmit, gridBar] using hf
      have h := step_fire_single_of (l := L) (c := c5) (a := cons r 0) (by dsimp only [c5]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ _ _ hp => by simp [consBarArriveEmit, Event.accesses, gridBar, Bump.accesses] at hp)
        (fun _ p _ _ => not_inFlight_of_noInit hn5 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c6, c5, e5, List.append_assoc] using h
    have hn6 : NoInit c6.history := by
      simpa [c6, c5, List.append_assoc] using noInit_append_occ (o := e5) hn5 (by simp [e5, Occurrence.event?, consBarArriveEmit])
    refine ⟨_, c6,
      run_cons hs0 (run_cons hs1 (run_cons hs2 (run_cons hs3 (run_cons hs4 (run_cons hs5 (Run.nil _)))))),
      rfl, hn6, rfl, ?_, ?_, by simp [c6], ?_, ?_⟩
    · funext a
      by_cases ha : a = cons r 0
      · subst ha; simp [c6]
      · simp [c6, c5, c4, c3, c2, c1, Function.update_of_ne ha]
    · intro r'
      have h1 := counterValue_append_bar L.initialCount (c.history ++ [e0, e1, e2, e3, e4]) r 0 r'
      have h2 : Counter.value L.initialCount ((c.history ++ [e0, e1, e2, e3, e4]).filterMap Occurrence.event?) (gridBar r') =
          Counter.value L.initialCount c.trace (gridBar r') := by
        simp [Counter.value, List.filterMap_append, Occurrence.event?, e0, e1, e2, e3, e4,
          consPollEmit, Event.bump?, gridBar, Machine.trace]
      have h3 : c6.history = (c.history ++ [e0, e1, e2, e3, e4]) ++ [e5] := by
        simp [c6, List.append_assoc]
      change Counter.value L.initialCount (c6.history.filterMap Occurrence.event?) (gridBar r') = _
      rw [h3, h1, h2]
    · intro i hi; simp [c6, List.getElem?_append_left hi]
    · intro j y hge hj
      simp only [c6, List.getElem?_append_right hge] at hj
      have hlt : j - c.history.length < 6 := (List.getElem?_eq_some_iff.mp hj).1
      have hcases : j - c.history.length = 0 ∨ j - c.history.length = 1 ∨ j - c.history.length = 2 ∨
          j - c.history.length = 3 ∨ j - c.history.length = 4 ∨ j - c.history.length = 5 := by omega
      rcases hcases with h | h | h | h | h | h <;> (rw [h] at hj; simp at hj; subst hj; rfl)
  -- Helper D: finish cons r 0 from .consPostWait (when gridBar r ≥ 2) -> none
  have hcons0_finish : ∀ (r : Fin 2) (c : Config PC),
      c.pending = [] → NoInit c.history →
      c.pc (cons r 0) = some (.ready .consPostWait) →
      2 ≤ Counter.value L.initialCount c.trace (gridBar r) →
      ∃ sched c',
        Run L c sched c' ∧
        c'.pending = [] ∧ NoInit c'.history ∧
        c'.pc = Function.update c.pc (cons r 0) none ∧
        (∀ q : Addr, q ≠ outCell r.val 0 → c'.mem.cell q = c.mem.cell q) ∧
        (∀ r' : Fin 2, Counter.value L.initialCount c'.trace (gridBar r') =
          Counter.value L.initialCount c.trace (gridBar r')) ∧
        c'.history.length = c.history.length + 3 ∧
        (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
        (∀ j y, c.history.length ≤ j → c'.history[j]? = some y → y.program? = some (cons r 0)) := by
    intro r c hpen hn hpc hbar
    let e0 : Occurrence := .segment (cons r 0) ∅ ∅
    let c1 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0]
        pc := Function.update c.pc (cons r 0) (some (.waiting (consBarWaitEmit r 0 2) [] (fun _ => .consAllReduce))) }
    have hs0 : step L c (.agent (cons r 0)) c1 := by
      have h := step_segment_of (l := L) (c := c) (a := cons r 0) (pc := .consPostWait) (m' := c.mem)
        hpc (by rw [program_cons]; rfl)
        (fun p hp => by rw [program_cons] at hp; simp [consProg, emptySeg] at hp)
        (by rw [program_cons]; rfl)
      simpa [c1, e0, hpen, L, program_cons, consProg, emptySeg, Next.cursor] using h
    have hn1 : NoInit c1.history := noInit_append_segment hn _ _ _
    let e1 : Occurrence := .issued (cons r 0) (consBarWaitEmit r 0 2)
    let c2 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0, e1]
        pc := Function.update c1.pc (cons r 0) (some (.ready .consAllReduce)) }
    have hs1 : step L c1 (.agent (cons r 0)) c2 := by
      have hbar1 : 2 ≤ Counter.value L.initialCount c1.trace (gridBar r) := by
        simpa [c1, Machine.trace, Counter.value, List.filterMap_append, Occurrence.event?, e0] using hbar
      have hfire : Fire L c1.toMachine (consBarWaitEmit r 0 2) c.mem [] none := by
        have hf := Fire.wait (l := L) (s := c1.toMachine) (a := cons r 0)
          (c := gridBar r) (cmp := .ge) (n := 2) (m := .atomic .gpu .acquire)
          (old := Counter.value L.initialCount c1.trace (gridBar r))
          (by simp [Machine.count?, gridBar]) (by simp [Cmp.holds, hbar1])
        simpa [c1, consBarWaitEmit, gridBar] using hf
      have h := step_fire_single_of (l := L) (c := c1) (a := cons r 0) (by dsimp only [c1]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ _ _ hp => by simp [consBarWaitEmit, Event.accesses, gridBar] at hp)
        (fun _ p _ _ => not_inFlight_of_noInit hn1 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c2, c1, e1, List.append_assoc] using h
    have hn2 : NoInit c2.history := by
      simpa [c2, c1, List.append_assoc] using noInit_append_occ (o := e1) hn1 (by simp [e1, Occurrence.event?, consBarWaitEmit])
    let vOut := readReal (c.mem.cell (reduceCell 0 0)) + readReal (c.mem.cell (reduceCell 1 0))
    let m3 := writeLocalCell c.mem (cons r 0) "symm_output_buffer" 0 (MemCell.real vOut)
    let e2 : Occurrence := .segment (cons r 0) {reduceCell 0 0, reduceCell 1 0} {outCell r.val 0}
    let c3 : Config PC :=
      { mem := m3, pending := [], history := c.history ++ [e0, e1, e2]
        pc := Function.update c2.pc (cons r 0) none }
    have hs2 : step L c2 (.agent (cons r 0)) c3 := by
      have h := step_segment_of (l := L) (c := c2) (a := cons r 0) (pc := .consAllReduce) (m' := m3)
        (by simp [c2]) (by rw [program_cons]; rfl)
        (fun p hp => by
          rw [program_cons] at hp
          simp only [consProg, consAllReduceSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
          refine ⟨?_, not_inFlight_of_noInit hn2 p⟩
          rcases hp with (rfl | rfl) | rfl <;> exact accessible_symm _ _ _ _ rfl)
        (by rw [program_cons]; rfl)
      simpa [c3, c2, m3, vOut, e2, L, program_cons, consProg, consAllReduceSeg, Next.cursor, List.append_assoc] using h
    have hn3 : NoInit c3.history := by
      simpa [c3, c2, List.append_assoc] using noInit_append_occ (o := e2) hn2 (by simp [e2, Occurrence.event?])
    have hm3_cell : ∀ q, m3.cell q = if q = outCell r.val 0 then MemCell.real vOut else c.mem.cell q :=
      fun q => consAllReduceSeg_cell r 0 c.mem q
    refine ⟨_, c3, run_cons hs0 (run_cons hs1 (run_cons hs2 (Run.nil _))),
      rfl, hn3, ?_, ?_, ?_, by simp [c3], ?_, ?_⟩
    · funext a
      by_cases ha : a = cons r 0
      · subst ha; simp [c3]
      · simp [c3, c2, c1, Function.update_of_ne ha]
    · intro q hq; simp only [c3]; rw [hm3_cell, if_neg hq]
    · intro r'
      change Counter.value L.initialCount ((c.history ++ [e0, e1, e2]).filterMap Occurrence.event?) (gridBar r') = _
      simp [Counter.value, List.filterMap_append, Occurrence.event?, e0, e1, e2,
        consBarWaitEmit, Event.bump?, gridBar, Machine.trace]
    · intro i hi; simp [c3, List.getElem?_append_left hi]
    · intro j y hge hj
      simp only [c3, List.getElem?_append_right hge] at hj
      have hlt : j - c.history.length < 3 := (List.getElem?_eq_some_iff.mp hj).1
      have hcases : j - c.history.length = 0 ∨ j - c.history.length = 1 ∨ j - c.history.length = 2 := by omega
      rcases hcases with h | h | h <;> (rw [h] at hj; simp at hj; subst hj; rfl)
  -- Helper E: run cons r 1 from .consGemmWait to completion (when gridBar r ≥ 1)
  have hcons1_full : ∀ (r : Fin 2) (c : Config PC),
      c.pending = [] → NoInit c.history →
      c.pc (cons r 1) = some (.ready .consGemmWait) →
      c.mem.cell (gemmDoneCell r.val) = .of .nat 1 →
      1 ≤ Counter.value L.initialCount c.trace (gridBar r) →
      ∃ sched c',
        Run L c sched c' ∧
        c'.pending = [] ∧ NoInit c'.history ∧
        c'.pc = Function.update c.pc (cons r 1) none ∧
        (r = 1 → c'.mem.cell (outCell 1 1) =
          MemCell.real (readReal (c.mem.cell (reduceCell 0 1)) +
                        (readReal (c.mem.cell (gemmCell 1 0 1)) +
                         readReal (c.mem.cell (gemmCell 1 1 1))))) ∧
        (∀ q : Addr, q ≠ reduceCell r.val 1 → q ≠ outCell r.val 1 → c'.mem.cell q = c.mem.cell q) ∧
        (∀ r' : Fin 2, Counter.value L.initialCount c'.trace (gridBar r') =
          Counter.value L.initialCount c.trace (gridBar r') + if r' = r then 1 else 0) ∧
        c'.history.length = c.history.length + 7 ∧
        c'.history[c.history.length + 2]? =
          some (.segment (cons r 1) {gemmCell r.val 0 1, gemmCell r.val 1 1} {reduceCell r.val 1}) ∧
        c'.history[c.history.length + 6]? =
          some (.segment (cons r 1) {reduceCell 0 1, reduceCell 1 1} {outCell r.val 1}) ∧
        (∀ i < c.history.length, c'.history[i]? = c.history[i]?) ∧
        (∀ j y, c.history.length ≤ j → c'.history[j]? = some y → y.program? = some (cons r 1)) := by
    intro r c hpen hn hpc hgd hbar
    let e0 : Occurrence := .segment (cons r 1) ∅ ∅
    let c1 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0]
        pc := Function.update c.pc (cons r 1) (some (.waiting (consGemmWaitEmit r 1) [] (fun _ => .consLocalReduce))) }
    have hs0 : step L c (.agent (cons r 1)) c1 := by
      have h := step_segment_of (l := L) (c := c) (a := cons r 1) (pc := .consGemmWait) (m' := c.mem)
        hpc (by rw [program_cons]; rfl)
        (fun p hp => by rw [program_cons] at hp; simp [consProg, emptySeg] at hp)
        (by rw [program_cons]; rfl)
      simpa [c1, e0, hpen, L, program_cons, consProg, emptySeg, Next.cursor] using h
    have hn1 : NoInit c1.history := noInit_append_segment hn _ _ _
    let e1 : Occurrence := .issued (cons r 1) (consGemmWaitEmit r 1)
    let c2 : Config PC :=
      { mem := c.mem, pending := [], history := c.history ++ [e0, e1]
        pc := Function.update c1.pc (cons r 1) (some (.ready .consLocalReduce)) }
    have hs1 : step L c1 (.agent (cons r 1)) c2 := by
      have hfire : Fire L c1.toMachine (consGemmWaitEmit r 1) c.mem [] (some (.of .nat 1)) := by
        have hf := Fire.wait (l := L) (s := c1.toMachine) (a := cons r 1)
          (c := .word (gemmDoneCell r.val)) (cmp := .eq) (n := 1) (m := .atomic .gpu .acquire) (old := 1)
          (by dsimp only [c1, Machine.count?]; rw [hgd]; rfl) rfl
        simpa [c1, consGemmWaitEmit] using hf
      have h := step_fire_single_of (l := L) (c := c1) (a := cons r 1) (by dsimp only [c1]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ p _ hp => by
          simp [consGemmWaitEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
          exact accessible_local r [3] _ _)
        (fun _ p _ _ => not_inFlight_of_noInit hn1 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c2, c1, e1, List.append_assoc] using h
    have hn2 : NoInit c2.history := by
      simpa [c2, c1, List.append_assoc] using noInit_append_occ (o := e1) hn1 (by simp [e1, Occurrence.event?, consGemmWaitEmit])
    let vRed := readReal (c.mem.cell (gemmCell r.val 0 1)) + readReal (c.mem.cell (gemmCell r.val 1 1))
    let m3 := writeLocalCell c.mem (cons r 1) "symm_reduce_buffer" 1 (MemCell.real vRed)
    let e2 : Occurrence := .segment (cons r 1) {gemmCell r.val 0 1, gemmCell r.val 1 1} {reduceCell r.val 1}
    let c3 : Config PC :=
      { mem := m3, pending := [], history := c.history ++ [e0, e1, e2]
        pc := Function.update c2.pc (cons r 1) (some (.waiting (consBarArriveEmit r 1) [] (fun _ => .consPostWait))) }
    have hs2 : step L c2 (.agent (cons r 1)) c3 := by
      have h := step_segment_of (l := L) (c := c2) (a := cons r 1) (pc := .consLocalReduce) (m' := m3)
        (by simp [c2]) (by rw [program_cons]; rfl)
        (fun p hp => by
          rw [program_cons] at hp
          simp only [consProg, consLocalReduceSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
          refine ⟨?_, not_inFlight_of_noInit hn2 p⟩
          rcases hp with (rfl | rfl) | rfl <;> exact accessible_local r [3] _ _)
        (by rw [program_cons]; rfl)
      simpa [c3, c2, m3, vRed, e2, L, program_cons, consProg, consLocalReduceSeg, Next.cursor, List.append_assoc] using h
    have hn3 : NoInit c3.history := by
      simpa [c3, c2, List.append_assoc] using noInit_append_occ (o := e2) hn2 (by simp [e2, Occurrence.event?])
    let e3 : Occurrence := .issued (cons r 1) (consBarArriveEmit r 1)
    let c4 : Config PC :=
      { mem := m3, pending := [], history := c.history ++ [e0, e1, e2, e3]
        pc := Function.update c3.pc (cons r 1) (some (.ready .consPostWait)) }
    have hs3 : step L c3 (.agent (cons r 1)) c4 := by
      have hfire : Fire L c3.toMachine (consBarArriveEmit r 1) m3 [] none := by
        have hf := Fire.bump (l := L) (s := c3.toMachine) (a := cons r 1)
          (b := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
          (old := Counter.value L.initialCount c3.trace (gridBar r))
          (fun _ => by simp [Machine.count?, gridBar])
        simpa [c3, consBarArriveEmit, gridBar] using hf
      have h := step_fire_single_of (l := L) (c := c3) (a := cons r 1) (by dsimp only [c3]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ _ _ hp => by simp [consBarArriveEmit, Event.accesses, gridBar, Bump.accesses] at hp)
        (fun _ p _ _ => not_inFlight_of_noInit hn3 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c4, c3, e3, List.append_assoc] using h
    have hn4 : NoInit c4.history := by
      simpa [c4, c3, List.append_assoc] using noInit_append_occ (o := e3) hn3 (by simp [e3, Occurrence.event?, consBarArriveEmit])
    let e4 : Occurrence := .segment (cons r 1) ∅ ∅
    let c5 : Config PC :=
      { mem := m3, pending := [], history := c.history ++ [e0, e1, e2, e3, e4]
        pc := Function.update c4.pc (cons r 1) (some (.waiting (consBarWaitEmit r 1 2) [] (fun _ => .consAllReduce))) }
    have hs4 : step L c4 (.agent (cons r 1)) c5 := by
      have h := step_segment_of (l := L) (c := c4) (a := cons r 1) (pc := .consPostWait) (m' := m3)
        (by simp [c4]) (by rw [program_cons]; rfl)
        (fun p hp => by rw [program_cons] at hp; simp [consProg, emptySeg] at hp)
        (by rw [program_cons]; rfl)
      simpa [c5, c4, e4, L, program_cons, consProg, emptySeg, Next.cursor, List.append_assoc] using h
    have hn5 : NoInit c5.history := by
      simpa [c5, c4, List.append_assoc] using noInit_append_occ (o := e4) hn4 (by simp [e4, Occurrence.event?])
    have hbar5 : ∀ r' : Fin 2, Counter.value L.initialCount c5.trace (gridBar r') =
        Counter.value L.initialCount c.trace (gridBar r') + if r' = r then 1 else 0 := by
      intro r'
      have h1 := counterValue_append_bar L.initialCount (c.history ++ [e0, e1, e2]) r 1 r'
      have h2 : Counter.value L.initialCount ((c.history ++ [e0, e1, e2]).filterMap Occurrence.event?) (gridBar r') =
          Counter.value L.initialCount c.trace (gridBar r') := by
        simp [Counter.value, List.filterMap_append, Occurrence.event?, e0, e1, e2,
          consGemmWaitEmit, Event.bump?, gridBar, Machine.trace]
      have h3 : Counter.value L.initialCount c5.trace (gridBar r') =
          Counter.value L.initialCount ((c.history ++ [e0, e1, e2] ++ [e3]).filterMap Occurrence.event?) (gridBar r') := by
        have hhist : c5.history = (c.history ++ [e0, e1, e2] ++ [e3]) ++ [e4] := by
          simp [c5]
        change Counter.value L.initialCount (c5.history.filterMap Occurrence.event?) (gridBar r') = _
        rw [hhist, List.filterMap_append]
        simp only [Counter.value, List.foldl_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, e4, List.foldl_nil]
      rw [h3, h1, h2]
    let e5 : Occurrence := .issued (cons r 1) (consBarWaitEmit r 1 2)
    let c6 : Config PC :=
      { mem := m3, pending := [], history := c.history ++ [e0, e1, e2, e3, e4, e5]
        pc := Function.update c5.pc (cons r 1) (some (.ready .consAllReduce)) }
    have hs5 : step L c5 (.agent (cons r 1)) c6 := by
      have hge2 : 2 ≤ Counter.value L.initialCount c5.trace (gridBar r) := by
        have := hbar5 r; simp at this; omega
      have hfire : Fire L c5.toMachine (consBarWaitEmit r 1 2) m3 [] none := by
        have hf := Fire.wait (l := L) (s := c5.toMachine) (a := cons r 1)
          (c := gridBar r) (cmp := .ge) (n := 2) (m := .atomic .gpu .acquire)
          (old := Counter.value L.initialCount c5.trace (gridBar r))
          (by simp [Machine.count?, gridBar]) (by simp [Cmp.holds, hge2])
        simpa [c5, consBarWaitEmit, gridBar] using hf
      have h := step_fire_single_of (l := L) (c := c5) (a := cons r 1) (by dsimp only [c5]; rw [Function.update_self])
        (actor_within_self _)
        (fun _ _ _ hp => by simp [consBarWaitEmit, Event.accesses, gridBar] at hp)
        (fun _ p _ _ => not_inFlight_of_noInit hn5 p)
        (not_pendingFence_of_nil rfl _)
        hfire
      simpa [c6, c5, e5, List.append_assoc] using h
    have hn6 : NoInit c6.history := by
      simpa [c6, c5, List.append_assoc] using noInit_append_occ (o := e5) hn5 (by simp [e5, Occurrence.event?, consBarWaitEmit])
    let vOut := readReal (m3.cell (reduceCell 0 1)) + readReal (m3.cell (reduceCell 1 1))
    let m7 := writeLocalCell m3 (cons r 1) "symm_output_buffer" 1 (MemCell.real vOut)
    let e6 : Occurrence := .segment (cons r 1) {reduceCell 0 1, reduceCell 1 1} {outCell r.val 1}
    let c7 : Config PC :=
      { mem := m7, pending := [], history := c.history ++ [e0, e1, e2, e3, e4, e5, e6]
        pc := Function.update c6.pc (cons r 1) none }
    have hs6 : step L c6 (.agent (cons r 1)) c7 := by
      have h := step_segment_of (l := L) (c := c6) (a := cons r 1) (pc := .consAllReduce) (m' := m7)
        (by simp [c6]) (by rw [program_cons]; rfl)
        (fun p hp => by
          rw [program_cons] at hp
          simp only [consProg, consAllReduceSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hp
          refine ⟨?_, not_inFlight_of_noInit hn6 p⟩
          rcases hp with (rfl | rfl) | rfl <;> exact accessible_symm _ _ _ _ rfl)
        (by rw [program_cons]; rfl)
      simpa [c7, c6, m7, vOut, e6, L, program_cons, consProg, consAllReduceSeg, Next.cursor, List.append_assoc] using h
    have hn7 : NoInit c7.history := by
      simpa [c7, c6, List.append_assoc] using noInit_append_occ (o := e6) hn6 (by simp [e6, Occurrence.event?])
    have hm3_cell : ∀ q, m3.cell q = if q = reduceCell r.val 1 then MemCell.real vRed else c.mem.cell q :=
      fun q => consLocalReduceSeg_cell r 1 c.mem q
    have hm7_cell : ∀ q, m7.cell q = if q = outCell r.val 1 then MemCell.real vOut else m3.cell q :=
      fun q => consAllReduceSeg_cell r 1 m3 q
    refine ⟨_, c7,
      run_cons hs0 (run_cons hs1 (run_cons hs2 (run_cons hs3 (run_cons hs4 (run_cons hs5 (run_cons hs6 (Run.nil _))))))),
      rfl, hn7, ?_, ?_, ?_, ?_, by simp [c7], ?_, ?_, ?_, ?_⟩
    · funext a
      by_cases ha : a = cons r 1
      · subst ha; simp [c7]
      · simp [c7, c6, c5, c4, c3, c2, c1, Function.update_of_ne ha]
    · intro hr1; subst hr1
      simp only [c7]
      rw [hm7_cell]
      simp only [Fin.val_one, ↓reduceIte]
      have h01 : m3.cell (reduceCell 0 1) = c.mem.cell (reduceCell 0 1) := by
        rw [hm3_cell]
        simp only [Fin.val_one]
        rw [if_neg (by decide)]
      have h11 : m3.cell (reduceCell 1 1) = MemCell.real vRed := by
        rw [hm3_cell]
        simp only [Fin.val_one, ↓reduceIte]
      simp [vOut, h01, h11, readReal_real, vRed]
    · intro q hqRed hqOut
      simp only [c7]
      rw [hm7_cell, if_neg hqOut, hm3_cell, if_neg hqRed]
    · intro r'
      have : Counter.value L.initialCount c7.trace (gridBar r') =
          Counter.value L.initialCount c5.trace (gridBar r') := by
        have hhist : c7.history = c5.history ++ [e5, e6] := by
          simp [c7, c5, List.append_assoc]
        change Counter.value L.initialCount (c7.history.filterMap Occurrence.event?) (gridBar r') =
          Counter.value L.initialCount (c5.history.filterMap Occurrence.event?) (gridBar r')
        rw [hhist]
        simp [Counter.value, List.filterMap_append, Occurrence.event?,
          e5, e6, consBarWaitEmit, Event.bump?]
      rw [this, hbar5 r']
    · simp [c7, e2]
    · simp [c7, e6]
    · intro i hi; simp [c7, List.getElem?_append_left hi]
    · intro j y hge hj
      simp only [c7, List.getElem?_append_right hge] at hj
      have hlt : j - c.history.length < 7 := (List.getElem?_eq_some_iff.mp hj).1
      have hcases : j - c.history.length = 0 ∨ j - c.history.length = 1 ∨ j - c.history.length = 2 ∨
          j - c.history.length = 3 ∨ j - c.history.length = 4 ∨ j - c.history.length = 5 ∨
          j - c.history.length = 6 := by omega
      rcases hcases with h | h | h | h | h | h | h <;> (rw [h] at hj; simp at hj; subst hj; rfl)
  -- Phase 1: run producers on rank 0 and rank 1
  let c0 := L.initial init
  obtain ⟨sp0, cP0, hrunP0, hpenP0, hnP0, hpcP0, hgd0, _, _, hfrP0, hbarP0⟩ :=
    hprod_rank 0 c0 rfl noInit_nil
      (by simp [c0, Launch.initial, L, d5Launch, prod])
      (by simp [c0, Launch.initial, L, d5Launch, prod])
      (hclear 0).1 (hclear 0).2.1
  have hcnt1_P0 : cP0.mem.cell (cntCell 1) = .of .nat 0 := by
    rw [hfrP0 _ (by decide) (by decide) (fun k p => addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
    exact (hclear 1).1
  have hgd1_P0 : cP0.mem.cell (gemmDoneCell 1) = .of .nat 0 := by
    rw [hfrP0 _ (by decide) (by decide) (fun k p => addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
    exact (hclear 1).2.1
  obtain ⟨sp1, cP1, hrunP1, hpenP1, hnP1, hpcP1, hgd1, hgemm10, hgemm11, hfrP1, hbarP1⟩ :=
    hprod_rank 1 cP0 hpenP0 hnP0
      (by rw [hpcP0]; simp [Function.update_of_ne, c0, Launch.initial, L, d5Launch, prod])
      (by rw [hpcP0]; simp [Function.update_of_ne, c0, Launch.initial, L, d5Launch, prod])
      hcnt1_P0 hgd1_P0
  have hgd0_P1 : cP1.mem.cell (gemmDoneCell 0) = .of .nat 1 := by
    rw [hfrP1 _ (by decide) (by decide) (fun k p => addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
    exact hgd0
  have hred01_P1 : cP1.mem.cell (reduceCell 0 1) = init.cell (reduceCell 0 1) := by
    rw [hfrP1 _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))
          (fun k p => addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
        hfrP0 _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))
          (fun k p => addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
    rfl
  have hbar_P1 : ∀ r : Fin 2, Counter.value L.initialCount cP1.trace (gridBar r) = 0 := by
    intro r; rw [hbarP1 r, hbarP0 r]; rfl
  -- Phase 2: cons 0 0 publishes topkDoneCell 0 := 1 (NO pre-barrier!)
  obtain ⟨sA, cA, hrunA, hpenA, hnA, hpcA, ht0_A, hfrA, hbarA⟩ :=
    hcons0_pub 0 cP1 hpenP1 hnP1
      (by rw [hpcP1, hpcP0]; simp [Function.update_of_ne, c0, Launch.initial, L, d5Launch, prod, cons])
      hgd0_P1
  -- Phase 3: cons 1 0 publishes topkDoneCell 1 := 1
  obtain ⟨sB, cB, hrunB, hpenB, hnB, hpcB, ht1_B, hfrB, hbarB⟩ :=
    hcons0_pub 1 cA hpenA hnA
      (by rw [hpcA, hpcP1, hpcP0]; simp [Function.update_of_ne, c0, Launch.initial, L, d5Launch, prod, cons])
      (by rw [hfrA _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]; exact hgd1)
  have ht0_B : cB.mem.cell (topkDoneCell 0) = .of .nat 1 := by
    rw [hfrB _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (by decide)]; exact ht0_A
  -- Phase 4: cons 1 0 polls both flags and arrives at gridBar 1 (bar1 = 1)
  obtain ⟨sC, cC, hrunC, hpenC, hnC, hmemC, hpcC, hbarC, _, _, _⟩ :=
    hcons0_poll_arr 1 cB hpenB hnB (by rw [hpcB]; simp) ht0_B ht1_B
  -- Phase 5: cons 1 1 runs to completion, reading STALE reduceCell 0 1 at iRead!
  have hgd1_C : cC.mem.cell (gemmDoneCell 1) = .of .nat 1 := by
    rw [hmemC, hfrB _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
        hfrA _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
    exact hgd1
  have hbar1_C : 1 ≤ Counter.value L.initialCount cC.trace (gridBar 1) := by
    rw [hbarC 1, hbarB 1, hbarA 1, hbar_P1 1]; simp
  obtain ⟨sD, cD, hrunD, hpenD, hnD, hpcD, hout11_D, hfrD, hbarD, hlenD, _, hreadD, _, _⟩ :=
    hcons1_full 1 cC hpenC hnC
      (by rw [hpcC, hpcB, hpcA, hpcP1, hpcP0]; simp [Function.update_of_ne, c0, Launch.initial, L, d5Launch, prod, cons])
      hgd1_C hbar1_C
  have hout11_val : cD.mem.cell (outCell 1 1) =
      MemCell.real (readReal (init.cell (reduceCell 0 1)) + (inp 1 0 1 + inp 1 1 1)) := by
    have h1 := hout11_D rfl
    have hred : cC.mem.cell (reduceCell 0 1) = init.cell (reduceCell 0 1) := by
      rw [hmemC, hfrB _ (by decide) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
          hfrA _ (by decide) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      exact hred01_P1
    have hg0 : cC.mem.cell (gemmCell 1 0 1) = MemCell.real (inp 1 0 1) := by
      rw [hmemC, hfrB _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
          hfrA _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      exact hgemm10 1
    have hg1 : cC.mem.cell (gemmCell 1 1 1) = MemCell.real (inp 1 1 1) := by
      rw [hmemC, hfrB _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
          hfrA _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
      exact hgemm11 1
    rw [h1, hred, hg0, hg1, readReal_real, readReal_real]
  let iRead := cC.history.length + 6
  have hiRead_lt : iRead < cD.history.length := by omega
  -- Phase 6: cons 1 0 finishes (.consPostWait -> none; writes only outCell 1 0)
  have hbar1_D : 2 ≤ Counter.value L.initialCount cD.trace (gridBar 1) := by
    rw [hbarD 1]; simp; omega
  obtain ⟨sE, cE, hrunE, hpenE, hnE, hpcE, hfrE, hbarE, hlenE, hprefE, hnewE⟩ :=
    hcons0_finish 1 cD hpenD hnD
      (by rw [hpcD, Function.update_of_ne (by decide), hpcC]; simp)
      hbar1_D
  -- Phase 7: cons 0 0 polls both flags and arrives at gridBar 0 (bar0 = 1)
  have ht0_E : cE.mem.cell (topkDoneCell 0) = .of .nat 1 := by
    rw [hfrE _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
        hfrD _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), hmemC]
    exact ht0_B
  have ht1_E : cE.mem.cell (topkDoneCell 1) = .of .nat 1 := by
    rw [hfrE _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
        hfrD _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), hmemC]
    exact ht1_B
  obtain ⟨sF, cF, hrunF, hpenF, hnF, hmemF, hpcF, hbarF, hlenF, hprefF, hnewF⟩ :=
    hcons0_poll_arr 0 cE hpenE hnE
      (by rw [hpcE, Function.update_of_ne (by decide), hpcD, Function.update_of_ne (by decide),
              hpcC, Function.update_of_ne (by decide), hpcB, Function.update_of_ne (by decide), hpcA]; simp)
      ht0_E ht1_E
  -- Phase 8: cons 0 1 runs to completion — WRITES reduceCell 0 1 at iWrite > iRead!
  have hgd0_F : cF.mem.cell (gemmDoneCell 0) = .of .nat 1 := by
    rw [hmemF, hfrE _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
        hfrD _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])), hmemC,
        hfrB _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])),
        hfrA _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell]))]
    exact hgd0_P1
  have hbar0_F : 1 ≤ Counter.value L.initialCount cF.trace (gridBar 0) := by
    rw [hbarF 0]; simp
  obtain ⟨sG, cG, hrunG, hpenG, hnG, hpcG, _, hfrG, hbarG, hlenG, hwriteG, _, hprefG, hnewG⟩ :=
    hcons1_full 0 cF hpenF hnF
      (by rw [hpcF, Function.update_of_ne (by decide), hpcE, Function.update_of_ne (by decide),
              hpcD, Function.update_of_ne (by decide), hpcC, Function.update_of_ne (by decide),
              hpcB, Function.update_of_ne (by decide), hpcA, Function.update_of_ne (by decide),
              hpcP1, hpcP0]
          simp [Function.update_of_ne, c0, Launch.initial, L, d5Launch, prod, cons])
      hgd0_F hbar0_F
  let iWrite := cF.history.length + 2
  have hiRead_lt_iWrite : iRead < iWrite := by omega
  -- Phase 9: cons 0 0 finishes (.consPostWait -> none; writes only outCell 0 0)
  have hbar0_G : 2 ≤ Counter.value L.initialCount cG.trace (gridBar 0) := by
    rw [hbarG 0]; simp; omega
  obtain ⟨sH, cH, hrunH, hpenH, _, hpcH, hfrH, _, _, hprefH, hnewH⟩ :=
    hcons0_finish 0 cG hpenG hnG
      (by rw [hpcG, Function.update_of_ne (by decide), hpcF]; simp)
      hbar0_G
  -- Combine all 9 phases into one complete Run
  have hrun_all : Run L c0 (sp0 ++ sp1 ++ sA ++ sB ++ sC ++ sD ++ sE ++ sF ++ sG ++ sH) cH :=
    run_append (run_append (run_append (run_append (run_append (run_append (run_append (run_append (run_append hrunP0 hrunP1) hrunA) hrunB) hrunC) hrunD) hrunE) hrunF) hrunG) hrunH
  -- Complete cH: every agent has pc = none, pending = []
  have hcomp : Complete cH := by
    refine ⟨?_, fun _ h => by rw [hpenH] at h; cases h⟩
    intro a
    rw [hpcH, hpcG, hpcF, hpcE, hpcD, hpcC, hpcB, hpcA, hpcP1, hpcP0]
    by_cases h1 : a = cons 0 0; · subst h1; simp
    by_cases h2 : a = cons 0 1; · subst h2; simp [Function.update_of_ne h1]
    by_cases h3 : a = cons 1 0; · subst h3; simp [Function.update_of_ne h1, Function.update_of_ne h2]
    by_cases h4 : a = cons 1 1; · subst h4; simp [Function.update_of_ne h1, Function.update_of_ne h2, Function.update_of_ne h3]
    by_cases h5 : a = prod 1 1; · subst h5; simp [Function.update_of_ne h1, Function.update_of_ne h2, Function.update_of_ne h3, Function.update_of_ne h4]
    by_cases h6 : a = prod 1 0; · subst h6; simp [Function.update_of_ne h1, Function.update_of_ne h2, Function.update_of_ne h3, Function.update_of_ne h4, Function.update_of_ne h5]
    by_cases h7 : a = prod 0 1; · subst h7; simp [Function.update_of_ne h1, Function.update_of_ne h2, Function.update_of_ne h3, Function.update_of_ne h4, Function.update_of_ne h5, Function.update_of_ne h6]
    by_cases h8 : a = prod 0 0; · subst h8; simp [Function.update_of_ne h1, Function.update_of_ne h2, Function.update_of_ne h3, Function.update_of_ne h4, Function.update_of_ne h5, Function.update_of_ne h6, Function.update_of_ne h7]
    simp only [Function.update_of_ne h1, Function.update_of_ne h2, Function.update_of_ne h3,
      Function.update_of_ne h4, Function.update_of_ne h5, Function.update_of_ne h6,
      Function.update_of_ne h7, Function.update_of_ne h8]
    simp only [c0, Launch.initial, Option.map_eq_none_iff]
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact False.elim (h8 rfl)
      | 0, [1] => exact False.elim (h7 rfl)
      | 1, [0] => exact False.elim (h6 rfl)
      | 1, [1] => exact False.elim (h5 rfl)
      | 0, [2] => exact False.elim (h1 rfl)
      | 0, [3] => exact False.elim (h2 rfl)
      | 1, [2] => exact False.elim (h3 rfl)
      | 1, [3] => exact False.elim (h4 rfl)
      | 0, [] | 0, [_ + 4] | 0, _ :: _ :: _ | 1, [] | 1, [_ + 4] | 1, _ :: _ :: _ | _ + 2, _ =>
        simp [L, d5Launch]
    | rank _ | group _ _ | thread _ _ _ => simp [L, d5Launch]
  -- History entries at iRead and iWrite in cH.history
  have hreadH : cH.history[iRead]? = some (.segment (cons 1 1) {reduceCell 0 1, reduceCell 1 1} {outCell 1 1}) := by
    rw [hprefH iRead (by omega), hprefG iRead (by omega), hprefF iRead (by omega), hprefE iRead hiRead_lt]
    exact hreadD
  have hwriteH : cH.history[iWrite]? = some (.segment (cons 0 1) {gemmCell 0 0 1, gemmCell 0 1 1} {reduceCell 0 1}) := by
    rw [hprefH iWrite (by omega)]
    exact hwriteG
  -- No occurrence after iRead in cH.history belongs to cons 1 1
  have hlast_c11 : ∀ k y, iRead < k → cH.history[k]? = some y → y.program? ≠ some (cons 1 1) := by
    intro k y hgt hk
    have hgeD : cD.history.length ≤ k := by omega
    by_cases hltG : k < cG.history.length
    · rw [hprefH k hltG] at hk
      by_cases hltF : k < cF.history.length
      · rw [hprefG k hltF] at hk
        by_cases hltE : k < cE.history.length
        · rw [hprefF k hltE] at hk
          rw [hnewE k y hgeD hk]; decide
        · rw [hnewF k y (by omega) hk]; decide
      · rw [hnewG k y (by omega) hk]; decide
    · rw [hnewH k y (by omega) hk]; decide
  -- DataRace between iRead (read of reduceCell 0 1) and iWrite (write of reduceCell 0 1)
  have hrace : DataRace L cH.history := by
    refine ⟨iRead, iWrite, _, _, reduceCell 0 1, .load, .store, .plain, .plain,
      hiRead_lt_iWrite, hreadH, hwriteH, ?_, ?_, Or.inr rfl, ?_, ?_⟩
    · simp [Occurrence.access]
    · simp [Occurrence.access]
    · simp [Mode.AtomicFor]
    · exact no_hb_from_final_segment hreadH hlast_c11
  -- Final outCell 1 1 still holds the stale-read value
  have hout11_H : cH.mem.cell (outCell 1 1) =
      MemCell.real (readReal (init.cell (reduceCell 0 1)) + (inp 1 0 1 + inp 1 1 1)) := by
    rw [hfrH _ (by decide),
        hfrG _ (addr_ne_of_region_ne (by simp [cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell])) (by decide),
        hmemF, hfrE _ (by decide)]
    exact hout11_val
  exact ⟨_, cH, hrun_all, hcomp, hrace, hout11_H⟩

/-- Corollary: `d5Launch true false` fails `DRF` from any `ClearedD5Flags` state. -/
theorem no_pre_barrier_not_drf (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclear : ClearedD5Flags init) :
    ¬ DRF (d5Launch true false inp reach w) init := by
  intro hdrf
  obtain ⟨sched, final, hrun, _, hrace, _⟩ :=
    no_pre_barrier_race_and_wrong_output inp reach w hclear
  exact hdrf sched final hrun hrace

/-- Corollary: whenever the initial sentinel at `reduceCell 0 1` differs from
`inp 0 0 1 + inp 0 1 1`, `d5Launch true false` admits a completed run whose final
`outCell 1 1` disagrees with signed S7.3 `expectedOutput inp 1 1`. -/
theorem no_pre_barrier_wrong_output (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclear : ClearedD5Flags init)
    (hstale : readReal (init.cell (reduceCell 0 1)) ≠ inp 0 0 1 + inp 0 1 1) :
    ∃ sched final,
      Run (d5Launch true false inp reach w) ((d5Launch true false inp reach w).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (outCell 1 1) ≠ MemCell.real (expectedOutput inp 1 1) := by
  obtain ⟨sched, final, hrun, hcomp, _, hout⟩ :=
    no_pre_barrier_race_and_wrong_output inp reach w hclear
  refine ⟨sched, final, hrun, hcomp, ?_⟩
  rw [hout, expectedOutput_eq]
  intro heq
  have hv := congrArg readReal heq
  simp only [readReal_real] at hv
  exact hstale (by linarith)

#axiomsClean unrepaired_counter_not_drf
#axiomsClean unrepaired_counter_not_implementsAll
#axiomsClean no_pre_barrier_race_and_wrong_output
#axiomsClean no_pre_barrier_not_drf
#axiomsClean no_pre_barrier_wrong_output

#print_trust_assumptions unrepaired_counter_not_drf
#print_trust_assumptions no_pre_barrier_race_and_wrong_output
#print_trust_assumptions no_pre_barrier_wrong_output

end VeriTile.Bench.MoeReduceAR.Negatives
