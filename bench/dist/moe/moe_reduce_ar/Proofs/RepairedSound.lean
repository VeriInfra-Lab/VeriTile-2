import bench.dist.moe.moe_reduce_ar.Proofs.RepairedInv

/-! `SoundLaunch` proof for the repaired 8-actor D5 `moe_reduce_ar` launch
(`repLaunch inp reach w := d5Launch true true inp reach w`, `#188`), including
memory-independent `RosterDiscipline`, `nestedPath`, and `uniqueThreadPath`
from every initial `DistState`. -/

namespace VeriTile.Bench.MoeReduceAR.Repaired
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.MoeReduceAR.Contract

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem roster_nodup (r : Fin 2) : [cons r 0, cons r 1].Nodup := by
  fin_cases r <;> decide

private theorem cons_mem_roster (r p : Fin 2) : cons r p ∈ [cons r 0, cons r 1] := by
  fin_cases p <;> simp

private theorem roster_eq_gridBar {c : Counter} {members : List Agent}
    (hr : gridRoster c = some members) :
    ∃ r : Fin 2, c = gridBar r ∧ members = [cons r 0, cons r 1] := by
  cases c with
  | rendezvous n =>
    match n with
    | 0 => simp [gridRoster] at hr; exact ⟨0, rfl, hr.symm⟩
    | 1 => simp [gridRoster] at hr; exact ⟨1, rfl, hr.symm⟩
    | _ + 2 => simp [gridRoster] at hr
  | word _ | phase _ _ | delivered _ => simp [gridRoster] at hr

private theorem roster_append_nonbarrier {l : Launch PC} {tr : Trace} {x : Agent × Event}
    (h : RosterDiscipline l tr)
    (hnb : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter ≠ c) ∧
      (∀ cmp n m, x.2 ≠ .wait c cmp n m)) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have hpre : tr = pre ∧ x = y := by simpa using heq
    rcases hpre with ⟨rfl, rfl⟩
    refine ⟨fun b hb hbc => False.elim ((hnb c hc).1 b hb hbc),
            fun cmp n m _ hw _ => False.elim ((hnb c hc).2 cmp n m hw)⟩
  | append_singleton rest last =>
    have hpair : tr = pre ++ y :: rest ∧ x = last := by
      have h1 : tr ++ [x] = (pre ++ y :: rest) ++ [last] := by
        rw [List.append_assoc, List.cons_append]; exact heq
      exact ⟨(List.append_inj_left' h1 rfl), List.singleton_injective (List.append_inj_right' h1 rfl)⟩
    exact h pre y rest hpair.1 c hc

private theorem roster_append_event {l : Launch PC} {tr : Trace} {x : Agent × Event}
    (h : RosterDiscipline l tr)
    (hlast : ∀ c, c.IsBarrier →
      (∀ b, x.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          x.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr x.1 c = 0 ∨
            ∃ m', (x.1, .wait c .ge (Trace.arrivals tr x.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, x.2 = .wait c cmp n m → l.roster c = some members →
        x.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr x.1 c ∧
          n = Trace.arrivals tr x.1 c * members.length) :
    RosterDiscipline l (tr ++ [x]) := by
  intro pre y post heq c hc
  cases post using List.reverseRecOn with
  | nil =>
    have hpre : tr = pre ∧ x = y := by simpa using heq
    rcases hpre with ⟨rfl, rfl⟩
    exact hlast c hc
  | append_singleton rest last =>
    have hpair : tr = pre ++ y :: rest ∧ x = last := by
      have h1 : tr ++ [x] = (pre ++ y :: rest) ++ [last] := by
        rw [List.append_assoc, List.cons_append]; exact heq
      exact ⟨(List.append_inj_left' h1 rfl), List.singleton_injective (List.append_inj_right' h1 rfl)⟩
    exact h pre y rest hpair.1 c hc

private theorem arrivals_append_one (tr : Trace) (x : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [x]) who c =
      Trace.arrivals tr who c +
        if decide (x.1 = who ∧ x.2.bump?.map Bump.counter = some c) then 1 else 0 := by
  unfold Trace.arrivals
  rw [List.countP_append, List.countP_cons, List.countP_nil]
  split_ifs <;> omega

private def singleConsArr (k : Nat) : Nat :=
  (if 4 ≤ k then 1 else 0) + (if 14 ≤ k then 1 else 0)

/-- Memory-independent control invariant proving `RosterDiscipline`, `nestedPath`, and
`uniqueThreadPath` from ANY initial `DistState`. -/
private structure ControlInv (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    (s : Config PC) : Prop where
  pendingNil : s.pending = []
  otherNone : ∀ a, (∀ r k : Fin 2, a ≠ prod r k) → (∀ r p : Fin 2, a ≠ cons r p) → s.pc a = none
  prodForm : ∀ r k : Fin 2,
    s.pc (prod r k) = none ∨
    (∃ pc, s.pc (prod r k) = some (.ready pc)) ∨
    (∃ cont, s.pc (prod r k) = some (.waiting (prodCounterEmit true r k) [] cont)) ∨
    (∃ cont, s.pc (prod r k) = some (.waiting (prodPublishEmit r k) [] cont))
  consStage : ∀ r p : Fin 2, ∃ k : Nat,
    ConsAt r p (s.pc (cons r p)) k ∧
    Trace.arrivals s.trace (cons r p) (gridBar r) = singleConsArr k ∧
    (6 ≤ k → (cons r p, .wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∈ s.trace)
  ownCta : ∀ occ ∈ s.history, ∀ a, occ.program? = some a → occ.owner = a ∧ ∃ c, a = .cta c
  roster : RosterDiscipline (repLaunch inp reach w) s.trace

private theorem controlInv_init (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) :
    ControlInv inp reach w ((repLaunch inp reach w).initial init) where
  pendingNil := rfl
  otherNone a hp hc := by
    simp only [Launch.initial, Option.map_eq_none_iff]
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact False.elim (hp 0 0 rfl)
      | 0, [1] => exact False.elim (hp 0 1 rfl)
      | 1, [0] => exact False.elim (hp 1 0 rfl)
      | 1, [1] => exact False.elim (hp 1 1 rfl)
      | 0, [2] => exact False.elim (hc 0 0 rfl)
      | 0, [3] => exact False.elim (hc 0 1 rfl)
      | 1, [2] => exact False.elim (hc 1 0 rfl)
      | 1, [3] => exact False.elim (hc 1 1 rfl)
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 4) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 4) :: _
      | _ + 2, _ => simp [repLaunch, d5Launch]
    | rank _ | group _ _ | thread _ _ _ => rfl
  prodForm r k := Or.inr (Or.inl ⟨.prodStore, by fin_cases r <;> fin_cases k <;> rfl⟩)
  consStage r p := ⟨0, by fin_cases r <;> fin_cases p <;> rfl, rfl, fun h => by omega⟩
  ownCta _ h := by simp [Launch.initial] at h
  roster pre x post heq := by simp [Launch.initial, Machine.trace] at heq

private theorem controlInv_step {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {s t : Config PC} {c : Choice}
    (hc : ControlInv inp reach w s)
    (hstep : step (repLaunch inp reach w) s c t) :
    ControlInv inp reach w t := by
  cases hstep with
  | deliver outstanding =>
    simp [hc.pendingNil] at outstanding
  | @segment a pc seg mem atPC code owner _ success =>
    have hact : (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cons r p) := by
      by_contra hnot; push Not at hnot
      rw [hc.otherNone a hnot.1 hnot.2] at atPC; cases atPC
    have htrace : (s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)]).filterMap Occurrence.event? = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rcases hact with ⟨r₀, k₀, rfl⟩ | ⟨r₀, p₀, rfl⟩
    · -- Producer segment step
      refine
        { pendingNil := hc.pendingNil
          otherNone := fun a hp hco => by
            dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hc.otherNone a hp hco
          prodForm := fun r k => by
            dsimp only
            by_cases he : r = r₀ ∧ k = k₀
            · rcases he with ⟨rfl, rfl⟩
              rw [Function.update_self, program_prod]
              cases ‹PC› with
              | prodStore =>
                exact Or.inr (Or.inr (Or.inl ⟨_, rfl⟩))
              | prodPublish =>
                exact Or.inr (Or.inr (Or.inr ⟨_, rfl⟩))
              | prodReset | prodDone | consGemmWait | consLocalReduce | consPreWait
              | consPublish | consPoll0 | consPoll1 | consPostArrive | consPostWait | consAllReduce =>
                exact Or.inl rfl
            · rw [Function.update_of_ne (fun h => he (prod_inj h))]
              exact hc.prodForm r k
          consStage := fun r p => by
            obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
            refine ⟨k, ?_, ?_, ?_⟩
            · dsimp only; rw [Function.update_of_ne (Ne.symm (prod_ne_cons r₀ k₀ r p))]; exact hk
            · simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using harr
            · intro h6; simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hwait h6
          ownCta := fun occ hmem a hprog => by
            dsimp only at hmem
            rcases List.mem_append.mp hmem with hold | hnew
            · exact hc.ownCta occ hold a hprog
            · simp only [List.mem_singleton] at hnew; subst hnew
              simp only [Occurrence.program?, Option.some.injEq] at hprog
              subst hprog; exact ⟨rfl, ⟨⟨r₀.val, [k₀.val]⟩, rfl⟩⟩
          roster := by
            show RosterDiscipline (repLaunch inp reach w)
              ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?)
            rw [htrace]; exact hc.roster }
    · -- Consumer segment step
      obtain ⟨k₀, hk₀, harr₀, hwait₀⟩ := hc.consStage r₀ p₀
      have hnext : ∃ k', ConsAt r₀ p₀ (((repLaunch inp reach w).program (cons r₀ p₀)).next pc s.mem).cursor k' ∧
          singleConsArr k' = singleConsArr k₀ ∧ (6 ≤ k' → 6 ≤ k₀) := by
        rw [program_cons]
        match k₀ with
        | 0 => simp [ConsAt] at hk₀; rw [hk₀] at atPC; cases Option.some.inj atPC
               exact ⟨1, rfl, rfl, by omega⟩
        | 2 => simp [ConsAt] at hk₀; rw [hk₀] at atPC; cases Option.some.inj atPC
               exact ⟨3, rfl, rfl, by omega⟩
        | 4 => simp [ConsAt] at hk₀; rw [hk₀] at atPC; cases Option.some.inj atPC
               exact ⟨5, rfl, rfl, by omega⟩
        | 6 => simp [ConsAt] at hk₀; rcases hk₀ with ⟨rfl, hk₀⟩; rw [hk₀] at atPC; cases Option.some.inj atPC
               exact ⟨7, ⟨rfl, by simp [consProg, Next.cursor]⟩, rfl, by omega⟩
        | 8 => simp [ConsAt] at hk₀; rcases hk₀ with ⟨rfl, hk₀⟩; rw [hk₀] at atPC; cases Option.some.inj atPC
               exact ⟨9, ⟨rfl, by simp [consProg, Next.cursor]⟩, rfl, by omega⟩
        | 10 => simp [ConsAt] at hk₀; rcases hk₀ with ⟨rfl, hk₀⟩; rw [hk₀] at atPC; cases Option.some.inj atPC
                exact ⟨11, ⟨rfl, by simp [consProg, Next.cursor]⟩, rfl, by omega⟩
        | 12 => simp [ConsAt] at hk₀; rw [hk₀] at atPC; cases Option.some.inj atPC
                exact ⟨13, rfl, rfl, by omega⟩
        | 14 => simp [ConsAt] at hk₀; rw [hk₀] at atPC; cases Option.some.inj atPC
                exact ⟨15, rfl, rfl, by omega⟩
        | 16 => simp [ConsAt] at hk₀; rw [hk₀] at atPC; cases Option.some.inj atPC
                exact ⟨17, rfl, rfl, by omega⟩
        | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 =>
          simp [ConsAt] at hk₀; try (rcases hk₀ with ⟨_, hk₀⟩)
          rw [hk₀] at atPC; cases atPC
        | _ + 18 => simp [ConsAt] at hk₀
      obtain ⟨k', hk', hsame, hle6⟩ := hnext
      refine
        { pendingNil := hc.pendingNil
          otherNone := fun a hp hco => by
            dsimp only; rw [Function.update_of_ne (hco r₀ p₀)]; exact hc.otherNone a hp hco
          prodForm := fun r k => by
            dsimp only; rw [Function.update_of_ne (prod_ne_cons r k r₀ p₀)]; exact hc.prodForm r k
          consStage := fun r p => by
            by_cases he : r = r₀ ∧ p = p₀
            · rcases he with ⟨rfl, rfl⟩
              refine ⟨k', ?_, ?_, ?_⟩
              · dsimp only; rw [Function.update_self]; exact hk'
              · simpa [Machine.trace, List.filterMap_append, Occurrence.event?, hsame] using harr₀
              · intro h6; simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hwait₀ (hle6 h6)
            · obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
              refine ⟨k, ?_, ?_, ?_⟩
              · dsimp only; rw [Function.update_of_ne (fun h => he (cons_inj h))]; exact hk
              · simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using harr
              · intro h6; simpa [Machine.trace, List.filterMap_append, Occurrence.event?] using hwait h6
          ownCta := fun occ hmem a hprog => by
            dsimp only at hmem
            rcases List.mem_append.mp hmem with hold | hnew
            · exact hc.ownCta occ hold a hprog
            · simp only [List.mem_singleton] at hnew; subst hnew
              simp only [Occurrence.program?, Option.some.injEq] at hprog
              subst hprog; exact ⟨rfl, ⟨⟨r₀.val, [2 + p₀.val]⟩, rfl⟩⟩
          roster := by
            show RosterDiscipline (repLaunch inp reach w)
              ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?)
            rw [htrace]; exact hc.roster }
  | @fire a _ _ kCont final values atPC _ events =>
    have hact : (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cons r p) := by
      by_contra hnot; push Not at hnot
      rw [hc.otherNone a hnot.1 hnot.2] at atPC; cases atPC
    rcases hact with ⟨r₀, k₀, rfl⟩ | ⟨r₀, p₀, rfl⟩
    · -- Producer fire step (prodCounterEmit or prodPublishEmit — neither touches barrier counters)
      rcases hc.prodForm r₀ k₀ with hnone | ⟨pc, hready⟩ | ⟨cont, hcnt⟩ | ⟨cont, hpub⟩
      · rw [hnone] at atPC; cases atPC
      · rw [hready] at atPC; cases atPC
      · rw [hcnt] at atPC
        rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          have htr : (s.history ++ [Occurrence.issued (prod r₀ k₀) (prodCounterEmit true r₀ k₀)]).filterMap
              Occurrence.event? = s.trace ++ [(prod r₀ k₀, (prodCounterEmit true r₀ k₀).event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, prodCounterEmit]
          refine
            { pendingNil := hc.pendingNil
              otherNone := fun a hp hco => by
                dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hc.otherNone a hp hco
              prodForm := fun r k => by
                dsimp only
                by_cases he : r = r₀ ∧ k = k₀
                · rcases he with ⟨rfl, rfl⟩; rw [Function.update_self]; exact Or.inr (Or.inl ⟨_, rfl⟩)
                · rw [Function.update_of_ne (fun h => he (prod_inj h))]; exact hc.prodForm r k
              consStage := fun r p => by
                obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
                refine ⟨k, ?_, ?_, ?_⟩
                · dsimp only; rw [Function.update_of_ne (Ne.symm (prod_ne_cons r₀ k₀ r p))]; exact hk
                · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                  rw [htr, arrivals_append_one]; simp [prodCounterEmit, Event.bump?, harr]
                · intro h6
                  show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                  rw [htr]; exact List.mem_append_left _ (hwait h6)
              ownCta := fun occ hmem a hprog => by
                dsimp only at hmem
                rcases List.mem_append.mp hmem with hold | hnew
                · exact hc.ownCta occ hold a hprog
                · simp only [List.mem_singleton] at hnew; subst hnew
                  simp only [Occurrence.program?, Option.some.injEq] at hprog
                  subst hprog; exact ⟨rfl, ⟨⟨r₀.val, [k₀.val]⟩, rfl⟩⟩
              roster := by
                show RosterDiscipline (repLaunch inp reach w) ((s.history ++ [_]).filterMap Occurrence.event?)
                rw [htr]
                exact roster_append_nonbarrier hc.roster fun _ _ =>
                  ⟨fun _ hb => by simp [prodCounterEmit, Event.bump?] at hb,
                   fun _ _ _ hw => by simp [prodCounterEmit] at hw⟩ }
      · rw [hpub] at atPC
        rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          have htr : (s.history ++ [Occurrence.issued (prod r₀ k₀) (prodPublishEmit r₀ k₀)]).filterMap
              Occurrence.event? = s.trace ++ [(prod r₀ k₀, (prodPublishEmit r₀ k₀).event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, prodPublishEmit]
          refine
            { pendingNil := hc.pendingNil
              otherNone := fun a hp hco => by
                dsimp only; rw [Function.update_of_ne (hp r₀ k₀)]; exact hc.otherNone a hp hco
              prodForm := fun r k => by
                dsimp only
                by_cases he : r = r₀ ∧ k = k₀
                · rcases he with ⟨rfl, rfl⟩; rw [Function.update_self]; exact Or.inr (Or.inl ⟨_, rfl⟩)
                · rw [Function.update_of_ne (fun h => he (prod_inj h))]; exact hc.prodForm r k
              consStage := fun r p => by
                obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
                refine ⟨k, ?_, ?_, ?_⟩
                · dsimp only; rw [Function.update_of_ne (Ne.symm (prod_ne_cons r₀ k₀ r p))]; exact hk
                · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                  rw [htr, arrivals_append_one]; simp [prodPublishEmit, Event.bump?, harr]
                · intro h6
                  show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                  rw [htr]; exact List.mem_append_left _ (hwait h6)
              ownCta := fun occ hmem a hprog => by
                dsimp only at hmem
                rcases List.mem_append.mp hmem with hold | hnew
                · exact hc.ownCta occ hold a hprog
                · simp only [List.mem_singleton] at hnew; subst hnew
                  simp only [Occurrence.program?, Option.some.injEq] at hprog
                  subst hprog; exact ⟨rfl, ⟨⟨r₀.val, [k₀.val]⟩, rfl⟩⟩
              roster := by
                show RosterDiscipline (repLaunch inp reach w) ((s.history ++ [_]).filterMap Occurrence.event?)
                rw [htr]
                exact roster_append_nonbarrier hc.roster fun _ _ =>
                  ⟨fun _ hb => by simp [prodPublishEmit, Event.bump?] at hb,
                   fun _ _ _ hw => by simp [prodPublishEmit] at hw⟩ }
    · -- Consumer fire step
      have hstep_nonbar : ∀ (k' : Nat) (e : Emission) (nextPC : PC),
          s.pc (cons r₀ p₀) = some (.waiting e [] (fun _ => nextPC)) →
          e.actor = cons r₀ p₀ →
          (∀ c, c.IsBarrier →
            (∀ b, e.event.bump? = some b → b.counter ≠ c) ∧
            (∀ cmp n m, e.event ≠ .wait c cmp n m)) →
          (∀ t, e.event ≠ .initiate t) →
          ConsAt r₀ p₀ (some (.ready nextPC)) k' →
          Trace.arrivals s.trace (cons r₀ p₀) (gridBar r₀) = singleConsArr k' →
          (6 ≤ k' → (cons r₀ p₀, .wait (gridBar r₀) .ge 2 (.atomic .gpu .acquire)) ∈ s.trace) →
          ControlInv inp reach w ⟨final, Function.update s.pc (cons r₀ p₀) (some (.ready (kCont values)))⟩ := by
        intro k' e nextPC heqPC hactE hnb hnoInit hk' harr' hwait'
        rw [heqPC] at atPC
        rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
        cases events with
        | cons _ _ _ fire rest =>
          cases rest
          have htr : (s.history ++ [Occurrence.issued (cons r₀ p₀) e]).filterMap Occurrence.event? =
              s.trace ++ [(cons r₀ p₀, e.event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, hactE]
          refine
            { pendingNil := by
                cases fire with
                | initiate _ => exact False.elim (hnoInit _ rfl)
                | _ => exact hc.pendingNil
              otherNone := fun a hp hco => by
                dsimp only; rw [Function.update_of_ne (hco r₀ p₀)]; exact hc.otherNone a hp hco
              prodForm := fun r k => by
                dsimp only; rw [Function.update_of_ne (prod_ne_cons r k r₀ p₀)]; exact hc.prodForm r k
              consStage := fun r p => by
                by_cases he : r = r₀ ∧ p = p₀
                · rcases he with ⟨rfl, rfl⟩
                  refine ⟨k', ?_, ?_, ?_⟩
                  · dsimp only; rw [Function.update_self]; exact hk'
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    have hno : ¬ (cons r p = cons r p ∧ e.event.bump?.map Bump.counter = some (gridBar r)) := by
                      rintro ⟨_, hb⟩
                      cases hbm : e.event.bump? with
                      | none => simp [hbm] at hb
                      | some b =>
                        simp [hbm] at hb
                        exact (hnb (gridBar r) trivial).1 b hbm hb
                    rw [decide_eq_false hno]; simp [harr']
                  · intro h6
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_left _ (hwait' h6)
                · obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
                  refine ⟨k, ?_, ?_, ?_⟩
                  · dsimp only; rw [Function.update_of_ne (fun h => he (cons_inj h))]; exact hk
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    have hne : cons r₀ p₀ ≠ cons r p := fun h => he (cons_inj h.symm)
                    simp [hne, harr]
                  · intro h6
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_left _ (hwait h6)
              ownCta := fun occ hmem a hprog => by
                dsimp only at hmem
                rcases List.mem_append.mp hmem with hold | hnew
                · exact hc.ownCta occ hold a hprog
                · simp only [List.mem_singleton] at hnew; subst hnew
                  simp only [Occurrence.program?, Option.some.injEq] at hprog
                  subst hprog; exact ⟨hactE, ⟨⟨r₀.val, [2 + p₀.val]⟩, rfl⟩⟩
              roster := by
                show RosterDiscipline (repLaunch inp reach w) ((s.history ++ [_]).filterMap Occurrence.event?)
                rw [htr]
                exact roster_append_nonbarrier hc.roster hnb }
      obtain ⟨k₀, hk₀, harr₀, hwait₀⟩ := hc.consStage r₀ p₀
      match k₀ with
      | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 17 =>
        simp [ConsAt] at hk₀; try (rcases hk₀ with ⟨_, hk₀⟩)
        rw [hk₀] at atPC; cases atPC
      | _ + 18 => simp [ConsAt] at hk₀
      | 1 =>
        exact hstep_nonbar 2 (consGemmWaitEmit r₀ p₀) .consLocalReduce hk₀ rfl (fun c hc =>
          ⟨fun _ hb => by simp [consGemmWaitEmit, Event.bump?] at hb,
           fun _ _ _ hw => by simp [consGemmWaitEmit] at hw; rcases hw with ⟨rfl, _, _, _⟩; simp [Counter.IsBarrier] at hc⟩)
          (fun _ h => by simp [consGemmWaitEmit] at h) rfl harr₀ (fun h => by omega)
      | 7 =>
        rcases hk₀ with ⟨hp0, hk⟩; subst hp0
        exact hstep_nonbar 8 (consPublishEmit r₀) .consPoll0 hk rfl (fun _ _ =>
          ⟨fun _ hb => by simp [consPublishEmit, Event.bump?] at hb,
           fun _ _ _ hw => by simp [consPublishEmit] at hw⟩)
          (fun _ h => by simp [consPublishEmit] at h) ⟨rfl, rfl⟩ harr₀ (fun _ => hwait₀ (by omega))
      | 9 =>
        rcases hk₀ with ⟨hp0, hk⟩; subst hp0
        exact hstep_nonbar 10 (consPollEmit r₀ 0) .consPoll1 hk rfl (fun c hc =>
          ⟨fun _ hb => by simp [consPollEmit, Event.bump?] at hb,
           fun _ _ _ hw => by simp [consPollEmit] at hw; rcases hw with ⟨rfl, _, _, _⟩; simp [Counter.IsBarrier] at hc⟩)
          (fun _ h => by simp [consPollEmit] at h) ⟨rfl, rfl⟩ harr₀ (fun _ => hwait₀ (by omega))
      | 11 =>
        rcases hk₀ with ⟨hp0, hk⟩; subst hp0
        exact hstep_nonbar 12 (consPollEmit r₀ 1) .consPostArrive hk rfl (fun c hc =>
          ⟨fun _ hb => by simp [consPollEmit, Event.bump?] at hb,
           fun _ _ _ hw => by simp [consPollEmit] at hw; rcases hw with ⟨rfl, _, _, _⟩; simp [Counter.IsBarrier] at hc⟩)
          (fun _ h => by simp [consPollEmit] at h) rfl harr₀ (fun _ => hwait₀ (by omega))
      | 3 =>
        -- Phase 1 barrier arrival (arrivals 0 → 1)
        simp only [ConsAt] at hk₀; rw [hk₀] at atPC
        rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          have htr : (s.history ++ [Occurrence.issued (cons r₀ p₀) (consBarArriveEmit r₀ p₀)]).filterMap
              Occurrence.event? = s.trace ++ [(cons r₀ p₀, (consBarArriveEmit r₀ p₀).event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, consBarArriveEmit]
          refine
            { pendingNil := hc.pendingNil
              otherNone := fun a hp hco => by
                dsimp only; rw [Function.update_of_ne (hco r₀ p₀)]; exact hc.otherNone a hp hco
              prodForm := fun r k => by
                dsimp only; rw [Function.update_of_ne (prod_ne_cons r k r₀ p₀)]; exact hc.prodForm r k
              consStage := fun r p => by
                by_cases he : r = r₀ ∧ p = p₀
                · rcases he with ⟨rfl, rfl⟩
                  refine ⟨4, by dsimp only; rw [Function.update_self]; rfl, ?_, fun h => by omega⟩
                  show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                  rw [htr, arrivals_append_one]
                  simp only [consBarArriveEmit, Event.bump?, Option.map_some, and_self, decide_true, ↓reduceIte, harr₀, singleConsArr]
                  rfl
                · obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
                  refine ⟨k, ?_, ?_, ?_⟩
                  · dsimp only; rw [Function.update_of_ne (fun h => he (cons_inj h))]; exact hk
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    have hne : cons r₀ p₀ ≠ cons r p := fun h => he (cons_inj h.symm)
                    simp [hne, harr]
                  · intro h6
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_left _ (hwait h6)
              ownCta := fun occ hmem a hprog => by
                dsimp only at hmem
                rcases List.mem_append.mp hmem with hold | hnew
                · exact hc.ownCta occ hold a hprog
                · simp only [List.mem_singleton] at hnew; subst hnew
                  simp only [Occurrence.program?, Option.some.injEq] at hprog
                  subst hprog; exact ⟨rfl, ⟨⟨r₀.val, [2 + p₀.val]⟩, rfl⟩⟩
              roster := by
                show RosterDiscipline (repLaunch inp reach w) ((s.history ++ [_]).filterMap Occurrence.event?)
                rw [htr]
                refine roster_append_event hc.roster fun c _ => ⟨?_, ?_⟩
                · intro b hb hbc
                  simp [consBarArriveEmit, Event.bump?] at hb; subst hb; subst hbc
                  refine ⟨[cons r₀ 0, cons r₀ 1], .atomic .gpu .release, ?_, roster_nodup r₀,
                    by fin_cases r₀ <;> rfl, cons_mem_roster r₀ p₀, rfl, Or.inl ?_⟩
                  · fin_cases r₀ <;> rfl
                  · simpa [singleConsArr] using harr₀
                · intro _ _ _ _ hw _; simp [consBarArriveEmit] at hw }
      | 5 =>
        -- Phase 1 barrier wait (ge 2 = 1 * 2)
        simp only [ConsAt] at hk₀; rw [hk₀] at atPC
        rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          have htr : (s.history ++ [Occurrence.issued (cons r₀ p₀) (consBarWaitEmit r₀ p₀ 2)]).filterMap
              Occurrence.event? = s.trace ++ [(cons r₀ p₀, (consBarWaitEmit r₀ p₀ 2).event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, consBarWaitEmit]
          refine
            { pendingNil := hc.pendingNil
              otherNone := fun a hp hco => by
                dsimp only; rw [Function.update_of_ne (hco r₀ p₀)]; exact hc.otherNone a hp hco
              prodForm := fun r k => by
                dsimp only; rw [Function.update_of_ne (prod_ne_cons r k r₀ p₀)]; exact hc.prodForm r k
              consStage := fun r p => by
                by_cases he : r = r₀ ∧ p = p₀
                · rcases he with ⟨rfl, rfl⟩
                  refine ⟨if p = 0 then 6 else 12, ?_, ?_, ?_⟩
                  · dsimp only; rw [Function.update_self]
                    fin_cases p <;> simp [ConsAt]
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    simp only [consBarWaitEmit, Event.bump?, Option.map_none, reduceCtorEq,
                      and_false, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, harr₀]
                    fin_cases p <;> rfl
                  · intro _
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_right _ (by simp [consBarWaitEmit])
                · obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
                  refine ⟨k, ?_, ?_, ?_⟩
                  · dsimp only; rw [Function.update_of_ne (fun h => he (cons_inj h))]; exact hk
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    simp [consBarWaitEmit, Event.bump?, harr]
                  · intro h6
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_left _ (hwait h6)
              ownCta := fun occ hmem a hprog => by
                dsimp only at hmem
                rcases List.mem_append.mp hmem with hold | hnew
                · exact hc.ownCta occ hold a hprog
                · simp only [List.mem_singleton] at hnew; subst hnew
                  simp only [Occurrence.program?, Option.some.injEq] at hprog
                  subst hprog; exact ⟨rfl, ⟨⟨r₀.val, [2 + p₀.val]⟩, rfl⟩⟩
              roster := by
                show RosterDiscipline (repLaunch inp reach w) ((s.history ++ [_]).filterMap Occurrence.event?)
                rw [htr]
                refine roster_append_event hc.roster fun c _ => ⟨?_, ?_⟩
                · intro _ hb _; simp [consBarWaitEmit, Event.bump?] at hb
                · intro cmp n m members hw hros
                  simp [consBarWaitEmit] at hw
                  rcases hw with ⟨rfl, rfl, rfl, rfl⟩
                  have hm : members = [cons r₀ 0, cons r₀ 1] := by
                    fin_cases r₀ <;> (simp [repLaunch, d5Launch, gridRoster, gridBar] at hros; exact hros.symm)
                  subst hm
                  have ha1 : Trace.arrivals s.trace (cons r₀ p₀) (gridBar r₀) = 1 := by
                    simpa [singleConsArr] using harr₀
                  exact ⟨cons_mem_roster r₀ p₀, rfl, by rw [ha1]; decide, by simp [ha1]⟩ }
      | 13 =>
        -- Phase 2 barrier arrival (arrivals 1 → 2; phase-1 wait already in s.trace!)
        simp only [ConsAt] at hk₀; rw [hk₀] at atPC
        rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          have htr : (s.history ++ [Occurrence.issued (cons r₀ p₀) (consBarArriveEmit r₀ p₀)]).filterMap
              Occurrence.event? = s.trace ++ [(cons r₀ p₀, (consBarArriveEmit r₀ p₀).event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, consBarArriveEmit]
          refine
            { pendingNil := hc.pendingNil
              otherNone := fun a hp hco => by
                dsimp only; rw [Function.update_of_ne (hco r₀ p₀)]; exact hc.otherNone a hp hco
              prodForm := fun r k => by
                dsimp only; rw [Function.update_of_ne (prod_ne_cons r k r₀ p₀)]; exact hc.prodForm r k
              consStage := fun r p => by
                by_cases he : r = r₀ ∧ p = p₀
                · rcases he with ⟨rfl, rfl⟩
                  refine ⟨14, by dsimp only; rw [Function.update_self]; rfl, ?_, ?_⟩
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    simp only [consBarArriveEmit, Event.bump?, Option.map_some, and_self, decide_true, ↓reduceIte, harr₀]
                    rfl
                  · intro _
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_left _ (hwait₀ (by omega))
                · obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
                  refine ⟨k, ?_, ?_, ?_⟩
                  · dsimp only; rw [Function.update_of_ne (fun h => he (cons_inj h))]; exact hk
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    have hne : cons r₀ p₀ ≠ cons r p := fun h => he (cons_inj h.symm)
                    simp [hne, harr]
                  · intro h6
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_left _ (hwait h6)
              ownCta := fun occ hmem a hprog => by
                dsimp only at hmem
                rcases List.mem_append.mp hmem with hold | hnew
                · exact hc.ownCta occ hold a hprog
                · simp only [List.mem_singleton] at hnew; subst hnew
                  simp only [Occurrence.program?, Option.some.injEq] at hprog
                  subst hprog; exact ⟨rfl, ⟨⟨r₀.val, [2 + p₀.val]⟩, rfl⟩⟩
              roster := by
                show RosterDiscipline (repLaunch inp reach w) ((s.history ++ [_]).filterMap Occurrence.event?)
                rw [htr]
                refine roster_append_event hc.roster fun c _ => ⟨?_, ?_⟩
                · intro b hb hbc
                  simp [consBarArriveEmit, Event.bump?] at hb; subst hb; subst hbc
                  have ha1 : Trace.arrivals s.trace (cons r₀ p₀) (gridBar r₀) = 1 := by
                    simpa [singleConsArr] using harr₀
                  refine ⟨[cons r₀ 0, cons r₀ 1], .atomic .gpu .release, ?_, roster_nodup r₀,
                    by fin_cases r₀ <;> rfl, cons_mem_roster r₀ p₀, rfl, Or.inr ⟨.atomic .gpu .acquire, ?_⟩⟩
                  · fin_cases r₀ <;> rfl
                  · simpa [ha1] using hwait₀ (by omega)
                · intro _ _ _ _ hw _; simp [consBarArriveEmit] at hw }
      | 15 =>
        -- Phase 2 barrier wait (ge 4 = 2 * 2)
        simp only [ConsAt] at hk₀; rw [hk₀] at atPC
        rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          have htr : (s.history ++ [Occurrence.issued (cons r₀ p₀) (consBarWaitEmit r₀ p₀ 4)]).filterMap
              Occurrence.event? = s.trace ++ [(cons r₀ p₀, (consBarWaitEmit r₀ p₀ 4).event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?, consBarWaitEmit]
          refine
            { pendingNil := hc.pendingNil
              otherNone := fun a hp hco => by
                dsimp only; rw [Function.update_of_ne (hco r₀ p₀)]; exact hc.otherNone a hp hco
              prodForm := fun r k => by
                dsimp only; rw [Function.update_of_ne (prod_ne_cons r k r₀ p₀)]; exact hc.prodForm r k
              consStage := fun r p => by
                by_cases he : r = r₀ ∧ p = p₀
                · rcases he with ⟨rfl, rfl⟩
                  refine ⟨16, by dsimp only; rw [Function.update_self]; rfl, ?_, ?_⟩
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    simp [consBarWaitEmit, Event.bump?, harr₀, singleConsArr]
                  · intro _
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_left _ (hwait₀ (by omega))
                · obtain ⟨k, hk, harr, hwait⟩ := hc.consStage r p
                  refine ⟨k, ?_, ?_, ?_⟩
                  · dsimp only; rw [Function.update_of_ne (fun h => he (cons_inj h))]; exact hk
                  · show Trace.arrivals ((s.history ++ [_]).filterMap Occurrence.event?) _ _ = _
                    rw [htr, arrivals_append_one]
                    simp [consBarWaitEmit, Event.bump?, harr]
                  · intro h6
                    show _ ∈ (s.history ++ [_]).filterMap Occurrence.event?
                    rw [htr]; exact List.mem_append_left _ (hwait h6)
              ownCta := fun occ hmem a hprog => by
                dsimp only at hmem
                rcases List.mem_append.mp hmem with hold | hnew
                · exact hc.ownCta occ hold a hprog
                · simp only [List.mem_singleton] at hnew; subst hnew
                  simp only [Occurrence.program?, Option.some.injEq] at hprog
                  subst hprog; exact ⟨rfl, ⟨⟨r₀.val, [2 + p₀.val]⟩, rfl⟩⟩
              roster := by
                show RosterDiscipline (repLaunch inp reach w) ((s.history ++ [_]).filterMap Occurrence.event?)
                rw [htr]
                refine roster_append_event hc.roster fun c _ => ⟨?_, ?_⟩
                · intro _ hb _; simp [consBarWaitEmit, Event.bump?] at hb
                · intro cmp n m members hw hros
                  simp [consBarWaitEmit] at hw
                  rcases hw with ⟨rfl, rfl, rfl, rfl⟩
                  have hm : members = [cons r₀ 0, cons r₀ 1] := by
                    fin_cases r₀ <;> (simp [repLaunch, d5Launch, gridRoster, gridBar] at hros; exact hros.symm)
                  subst hm
                  have ha2 : Trace.arrivals s.trace (cons r₀ p₀) (gridBar r₀) = 2 := by
                    simpa [singleConsArr] using harr₀
                  exact ⟨cons_mem_roster r₀ p₀, rfl, by rw [ha2]; decide, by simp [ha2]⟩ }

private theorem controlInv_run {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {s t : Config PC} {cs : Schedule}
    (hc : ControlInv inp reach w s) (hrun : Run (repLaunch inp reach w) s cs t) :
    ControlInv inp reach w t := by
  induction hrun with
  | nil => exact hc
  | cons hs _ ih => exact ih (controlInv_step hc hs)

private theorem prodProg_footprint (inp : Inputs) (r k : Fin 2) (pc : PC) :
    ((prodProg true inp r k).segment pc).FootprintSound := by
  cases pc with
  | prodStore => exact prodStoreSeg_sound inp r k
  | prodReset => exact prodResetSeg_sound r k
  | _ => exact emptySeg_sound _

private theorem consProg_footprint (r p : Fin 2) (pc : PC) :
    ((consProg true r p).segment pc).FootprintSound := by
  cases pc with
  | consLocalReduce => exact consLocalReduceSeg_sound r p
  | consAllReduce => exact consAllReduceSeg_sound r p
  | _ => exact emptySeg_sound _

/-- `repLaunch inp reach w` is a `SoundLaunch` over every `reach`, `w`, and `inp`. -/
theorem repLaunch_sound (inp : Inputs) (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (repLaunch inp reach w) where
  localNext a pc σ τ _ _ := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] | 0, [1] | 1, [0] | 1, [1] => cases pc <;> rfl
      | 0, [2] | 0, [3] | 1, [2] | 1, [3] => cases pc <;> rfl
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 4) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 4) :: _
      | _ + 2, _ => simp [repLaunch, d5Launch, idleProg]
    | rank _ | group _ _ | thread _ _ _ => rfl
  footprints a pc := by
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact prodProg_footprint inp 0 0 pc
      | 0, [1] => exact prodProg_footprint inp 0 1 pc
      | 1, [0] => exact prodProg_footprint inp 1 0 pc
      | 1, [1] => exact prodProg_footprint inp 1 1 pc
      | 0, [2] => exact consProg_footprint 0 0 pc
      | 0, [3] => exact consProg_footprint 0 1 pc
      | 1, [2] => exact consProg_footprint 1 0 pc
      | 1, [3] => exact consProg_footprint 1 1 pc
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 4) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 4) :: _
      | _ + 2, _ => simp only [repLaunch, d5Launch, idleProg]; exact emptySeg_sound _
    | rank _ | group _ _ | thread _ _ _ => exact emptySeg_sound _
  pidLength a c hs hcta := by
    cases a with
    | cta c' =>
      cases Option.some.inj hcta
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] | 0, [1] | 1, [0] | 1, [1]
      | 0, [2] | 0, [3] | 1, [2] | 1, [3] => rfl
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 4) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 4) :: _
      | _ + 2, _ => simp [repLaunch, d5Launch] at hs
    | rank _ => cases hcta
    | group _ _ | thread _ _ _ => simp [repLaunch, d5Launch] at hs
  groups a pc s h t k hnext := by
    have hprod : ∀ (r k' : Fin 2), (prodProg true inp r k').next pc s = .emitGroup h t k →
        CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within (prod r k') := by
      intro r k' hn
      cases pc <;> simp [prodProg] at hn
      · rcases hn with ⟨rfl, rfl, _⟩
        exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
      · rcases hn with ⟨rfl, rfl, _⟩
        exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
    have hcons : ∀ (r p' : Fin 2), (consProg true r p').next pc s = .emitGroup h t k →
        CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within (cons r p') := by
      intro r p' hn
      rcases fin2_cases p' with rfl | rfl <;>
        cases pc <;> simp [consProg] at hn <;>
          (rcases hn with ⟨rfl, rfl, _⟩;
           exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩)
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact hprod 0 0 hnext
      | 0, [1] => exact hprod 0 1 hnext
      | 1, [0] => exact hprod 1 0 hnext
      | 1, [1] => exact hprod 1 1 hnext
      | 0, [2] => exact hcons 0 0 hnext
      | 0, [3] => exact hcons 0 1 hnext
      | 1, [2] => exact hcons 1 0 hnext
      | 1, [3] => exact hcons 1 1 hnext
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 4) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 4) :: _
      | _ + 2, _ => simp [repLaunch, d5Launch, idleProg] at hnext
    | rank _ | group _ _ | thread _ _ _ => simp [repLaunch, d5Launch, idleProg] at hnext
  nestedPath s sched f hrun x hx y hy a hpx hpy := by
    have hci := controlInv_run (controlInv_init inp reach w s) hrun
    have h1 := (hci.ownCta x hx a hpx).1
    have h2 := (hci.ownCta y hy a hpy).1
    rw [h1, h2]
    exact Or.inl (actor_within_self a)
  uniqueThreadPath s sched f hrun x hx _ _ c g t hown _ _ _ hpx _ := by
    have hci := controlInv_run (controlInv_init inp reach w s) hrun
    obtain ⟨h1, c', hc'⟩ := hci.ownCta x hx _ hpx
    rw [h1, hc'] at hown; cases hown
  rosters s sched f hrun :=
    (controlInv_run (controlInv_init inp reach w s) hrun).roster

end VeriTile.Bench.MoeReduceAR.Repaired
