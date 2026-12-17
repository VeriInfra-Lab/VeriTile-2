import bench.nanogpt.allreduce.triton_dist.Proofs.Invariant

/-!
# Inductive Step Preservation for Repaired One-Shot & One-Shot TMA AllReduce (K-N.23, #220)

Proves `inv_step` and `inv_run`: every reachable configuration of `launch G nbi w`
from any initial `DistState` satisfies `ARInv G nbi w init s`, with **zero `open private`**.
-/

namespace VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open scoped BigOperators

noncomputable section

private theorem or2_inr {A B C : Prop} (h : C) : A ∨ B ∨ C := Or.inr (Or.inr h)

/-! ## Generic List & Fin Helpers -/

theorem countP_finRange_eq_all {n : Nat} (p : Fin n → Bool)
    (hge : n ≤ (List.finRange n).countP p) : ∀ x : Fin n, p x = true := by
  have hle : (List.finRange n).countP p ≤ (List.finRange n).length := List.countP_le_length
  have hlen : (List.finRange n).length = n := List.length_finRange
  have heq : (List.finRange n).countP p = (List.finRange n).length := by omega
  intro x
  exact List.countP_eq_length.mp heq x (List.mem_finRange x)

theorem countP_nodup_flip_true {α : Type} [DecidableEq α] {l : List α} (hnd : l.Nodup)
    (p : α → Bool) {a : α} (hmem : a ∈ l) (hfalse : p a = false) :
    l.countP (fun x => if x = a then true else p x) = l.countP p + 1 := by
  induction l with
  | nil => cases hmem
  | cons y ys ih =>
    have ⟨hny, hnd'⟩ := List.nodup_cons.mp hnd
    rcases List.mem_cons.mp hmem with hya | hmem'
    · subst hya
      have hrest : ys.countP (fun x => if x = a then true else p x) = ys.countP p :=
        List.countP_congr (fun x hx => by
          have hne : x ≠ a := fun h => hny (h ▸ hx)
          simp [hne])
      rw [List.countP_cons, List.countP_cons, if_pos rfl, hfalse, hrest]
      simp
    · have hne : y ≠ a := fun h => hny (h ▸ hmem')
      have hih := ih hnd' hmem'
      rw [List.countP_cons, List.countP_cons, if_neg hne, hih]
      cases p y <;> simp

theorem countP_one_of_unique {α : Type} (l : List α) (p : α → Bool) (idx : Nat)
    (hlt : idx < l.length) (hiff : ∀ k x, l[k]? = some x → (p x = true ↔ k = idx)) :
    l.countP p = 1 := by
  induction l generalizing idx with
  | nil => simp at hlt
  | cons x xs ih =>
    cases idx with
    | zero =>
      have hx : p x = true := (hiff 0 x rfl).mpr rfl
      have hrest : xs.countP p = 0 := List.countP_eq_zero.mpr fun y hy => by
        obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hy
        intro hp
        have := (hiff (k + 1) xs[k] (by simp [hk])).mp hp
        omega
      simp [hx, hrest]
    | succ idx' =>
      have hx : p x = false := Bool.eq_false_iff.mpr fun hp => by
        have := (hiff 0 x rfl).mp hp; omega
      have hrest := ih idx' (by simpa using hlt) (fun k oc hk => by
        simpa using hiff (k + 1) oc (by simpa using hk))
      simp [hx, hrest]

theorem arrivals_eq_history_countP (h : History) (who : Agent) (c : Counter) :
    Trace.arrivals (h.filterMap Occurrence.event?) who c =
      h.countP (fun oc => decide (∃ ae, oc.event? = some ae ∧ ae.1 = who ∧ ae.2.bump?.map Bump.counter = some c)) := by
  unfold Trace.arrivals
  induction h with
  | nil => rfl
  | cons x xs ih =>
    cases hx : x.event? with
    | none =>
      simp only [List.filterMap_cons, hx, List.countP_cons, reduceCtorEq, false_and, exists_false,
        decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact ih
    | some ae =>
      simp only [List.filterMap_cons, hx, List.countP_cons, Option.some.injEq, exists_eq_left', ih]

/-! ## `Trace.arrivals` for the Four Barrier Counters -/

theorem inv_arrivals_barAll {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv) (r : Fin G.W) :
    Trace.arrivals s.trace (agent G r (cta0 G)) barAllCounter =
      if 2 ≤ st r (cta0 G) then 1 else 0 := by
  rw [Machine.trace, arrivals_eq_history_countP]
  by_cases h2 : 2 ≤ st r (cta0 G)
  · rw [if_pos h2]
    obtain ⟨idx, hidx⟩ := (inv.barAllArrPos r).1 h2
    refine countP_one_of_unique s.history _ idx (lt_length_of_getElem?_eq_some hidx) ?_
    intro k oc hk
    simp only [decide_eq_true_eq]
    constructor
    · rintro ⟨ae, hev, hact, hbmp⟩
      rcases inv.validHist k oc hk with
        ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨r', rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
        ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
      all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
      all_goals subst hev
      all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
        putEv, putTransfer, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
        barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
      obtain ⟨rfl, _⟩ := agent_inj hact
      exact inv.barAllArrUnique r' k idx hk hidx
    · rintro rfl; rw [hidx] at hk; cases hk
      exact ⟨_, rfl, rfl, rfl⟩
  · rw [if_neg h2]
    apply List.countP_eq_zero.mpr
    intro oc hoc hpred
    simp only [decide_eq_true_eq] at hpred
    obtain ⟨ae, hev, hact, hbmp⟩ := hpred
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hoc
    have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
    rcases inv.validHist k _ hk' with
      ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨r', he⟩ | ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ |
      ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
    all_goals rw [he] at hev
    all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
    all_goals subst hev
    all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
      putEv, putTransfer, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
      barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
    obtain ⟨rfl, _⟩ := agent_inj hact
    exact h2 ((inv.barAllArrPos r').2 k (by rw [hk', he]))

theorem inv_arrivals_gridBar {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    (r : Fin G.W) (pid : Fin G.numCtas) :
    Trace.arrivals s.trace (agent G r pid) (gridBarCounter r) =
      if 6 ≤ st r pid then 1 else 0 := by
  rw [Machine.trace, arrivals_eq_history_countP]
  by_cases h6 : 6 ≤ st r pid
  · rw [if_pos h6]
    obtain ⟨idx, hidx⟩ := (inv.gridArrPos r pid).1 h6
    refine countP_one_of_unique s.history _ idx (lt_length_of_getElem?_eq_some hidx) ?_
    intro k oc hk
    simp only [decide_eq_true_eq]
    constructor
    · rintro ⟨ae, hev, hact, hbmp⟩
      rcases inv.validHist k oc hk with
        ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨r', p', rfl⟩ | ⟨_, _, rfl⟩ |
        ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
      all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
      all_goals subst hev
      all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
        putEv, putTransfer, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
        barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
      obtain ⟨rfl, rfl⟩ := agent_inj hact
      exact inv.gridArrUnique r' p' k idx hk hidx
    · rintro rfl; rw [hidx] at hk; cases hk
      exact ⟨_, rfl, rfl, rfl⟩
  · rw [if_neg h6]
    apply List.countP_eq_zero.mpr
    intro oc hoc hpred
    simp only [decide_eq_true_eq] at hpred
    obtain ⟨ae, hev, hact, hbmp⟩ := hpred
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hoc
    have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
    rcases inv.validHist k _ hk' with
      ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨r', p', he⟩ | ⟨_, _, he⟩ |
      ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
    all_goals rw [he] at hev
    all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
    all_goals subst hev
    all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
      putEv, putTransfer, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
      barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
    obtain ⟨rfl, rfl⟩ := agent_inj hact
    exact h6 ((inv.gridArrPos r' p').2 k (by rw [hk', he]))

theorem inv_arrivals_preWait {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    (r : Fin G.W) (pid : Fin G.numCtas) :
    Trace.arrivals s.trace (agent G r pid) (preWaitPhaseCounter G r pid) =
      if 10 + 2 * (putPeers G pid).length ≤ st r pid then 1 else 0 := by
  rw [Machine.trace, arrivals_eq_history_countP]
  by_cases h10 : 10 + 2 * (putPeers G pid).length ≤ st r pid
  · rw [if_pos h10]
    obtain ⟨idx, hidx⟩ := (inv.preWaitArrPos r pid).1 h10
    refine countP_one_of_unique s.history _ idx (lt_length_of_getElem?_eq_some hidx) ?_
    intro k oc hk
    simp only [decide_eq_true_eq]
    constructor
    · rintro ⟨ae, hev, hact, hbmp⟩
      rcases inv.validHist k oc hk with
        ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
        ⟨_, _, rfl⟩ | ⟨r', p', rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
      all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
      all_goals subst hev
      all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
        putEv, putTransfer, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
        barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
      obtain ⟨rfl, rfl⟩ := agent_inj hact
      exact inv.preWaitArrUnique r' p' k idx hk hidx
    · rintro rfl; rw [hidx] at hk; cases hk
      exact ⟨_, rfl, rfl, rfl⟩
  · rw [if_neg h10]
    apply List.countP_eq_zero.mpr
    intro oc hoc hpred
    simp only [decide_eq_true_eq] at hpred
    obtain ⟨ae, hev, hact, hbmp⟩ := hpred
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hoc
    have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
    rcases inv.validHist k _ hk' with
      ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ |
      ⟨_, _, he⟩ | ⟨r', p', he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
    all_goals rw [he] at hev
    all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
    all_goals subst hev
    all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
      putEv, putTransfer, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
      barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
    obtain ⟨rfl, rfl⟩ := agent_inj hact
    exact h10 ((inv.preWaitArrPos r' p').2 k (by rw [hk', he]))

theorem inv_arrivals_postWait {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    (r : Fin G.W) (pid : Fin G.numCtas) :
    Trace.arrivals s.trace (agent G r pid) (postWaitPhaseCounter G r pid) =
      if 14 + 2 * (putPeers G pid).length + 2 * G.W ≤ st r pid then 1 else 0 := by
  rw [Machine.trace, arrivals_eq_history_countP]
  by_cases h14 : 14 + 2 * (putPeers G pid).length + 2 * G.W ≤ st r pid
  · rw [if_pos h14]
    obtain ⟨idx, hidx⟩ := (inv.postWaitArrPos r pid).1 h14
    refine countP_one_of_unique s.history _ idx (lt_length_of_getElem?_eq_some hidx) ?_
    intro k oc hk
    simp only [decide_eq_true_eq]
    constructor
    · rintro ⟨ae, hev, hact, hbmp⟩
      rcases inv.validHist k oc hk with
        ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ |
        ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩ | ⟨r', p', rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, rfl⟩
      all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
      all_goals subst hev
      all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
        putEv, putTransfer, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
        barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
      obtain ⟨rfl, rfl⟩ := agent_inj hact
      exact inv.postWaitArrUnique r' p' k idx hk hidx
    · rintro rfl; rw [hidx] at hk; cases hk
      exact ⟨_, rfl, rfl, rfl⟩
  · rw [if_neg h14]
    apply List.countP_eq_zero.mpr
    intro oc hoc hpred
    simp only [decide_eq_true_eq] at hpred
    obtain ⟨ae, hev, hact, hbmp⟩ := hpred
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hoc
    have hk' : s.history[k]? = some s.history[k] := List.getElem?_eq_getElem hk
    rcases inv.validHist k _ hk' with
      ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, he⟩ | ⟨_, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ |
      ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩ | ⟨r', p', he⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he⟩
    all_goals rw [he] at hev
    all_goals simp only [Occurrence.event?, Option.some.injEq, reduceCtorEq] at hev
    all_goals subst hev
    all_goals simp [Event.bump?, barAllArriveEv, barAllWaitEv, gridArriveEv, gridWaitEv,
      putEv, putTransfer, preWaitArriveEv, preWaitWaitEv, waitSigEv, postWaitArriveEv, postWaitWaitEv,
      barAllCounter, gridBarCounter, preWaitPhaseCounter, postWaitPhaseCounter] at hact hbmp
    obtain ⟨rfl, rfl⟩ := agent_inj hact
    exact h14 ((inv.postWaitArrPos r' p').2 k (by rw [hk', he]))

/-! ## Exact `cursorAt` Step Lemmas -/

/-- Whenever `cursorAt G nbi r pid st = some (.ready pc)`, running the segment and taking
`next pc` advances `cursorAt` to `st + 1`. -/
theorem cursorAt_segment_next {G : Geom} {nbi : Bool} {r : Fin G.W} {pid : Fin G.numCtas}
    {st : Nat} {pc : PC G} {σ : DistState}
    (hb : initStage G pid ≤ st ∧ st ≤ maxStage G pid)
    (hc : cursorAt G nbi r pid st = some (.ready pc)) :
    st < maxStage G pid ∧
    (((ctaProgram G nbi r pid).next pc σ).cursor = cursorAt G nbi r pid (st + 1)) ∧
    ((st = 0 ∧ pid = cta0 G ∧ pc = .resetSig) ∨
     (st = 16 + 2 * (putPeers G pid).length + 2 * G.W ∧ pc = .reduce) ∨
     (((ctaProgram G nbi r pid).segment pc = idleSeg (agent G r pid)) ∧
      (st ≠ 0 ∧ st ≠ 1 ∧ st ≠ 3 ∧ st ≠ 5 ∧ st ≠ 7 ∧
       st ≠ 9 + 2 * (putPeers G pid).length ∧
       st ≠ 13 + 2 * (putPeers G pid).length + 2 * G.W ∧
       st ≠ 16 + 2 * (putPeers G pid).length + 2 * G.W ∧
       (∀ dst : Fin G.W, peerOwner G dst = pid → st + 1 ≠ putDoneStage G dst) ∧
       (∀ src : Fin G.W, st + 1 ≠ waitDoneStage G pid src)))) := by
  have hW := G.hW
  have hmax := hb.2
  have hmin := hb.1
  unfold maxStage at hmax
  unfold cursorAt at hc; dsimp only at hc
  by_cases h0 : st = 0
  · subst h0
    simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc
    subst hc
    have hpid : pid = cta0 G := by unfold initStage at hmin; split at hmin <;> first | assumption | omega
    refine ⟨by unfold maxStage; omega, ?_, Or.inl ⟨rfl, hpid, rfl⟩⟩
    simp [ctaProgram, hpid, Next.cursor, cursorAt]
  rw [if_neg h0] at hc
  by_cases h1 : st = 1; · rw [if_pos h1] at hc; cases hc
  rw [if_neg h1] at hc
  by_cases h2 : st = 2
  · subst h2; simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
    have hpid : pid = cta0 G := by unfold initStage at hmin; split at hmin <;> first | assumption | omega
    refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
      refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · intro dst _; unfold putDoneStage; omega
      · intro src; unfold waitDoneStage; omega⟩)⟩
    simp [ctaProgram, hpid, Next.cursor, cursorAt]
  rw [if_neg h2] at hc
  by_cases h3 : st = 3; · rw [if_pos h3] at hc; cases hc
  rw [if_neg h3] at hc
  by_cases h4 : st = 4
  · subst h4; simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
    refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
      refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · intro dst _; unfold putDoneStage; omega
      · intro src; unfold waitDoneStage; omega⟩)⟩
    simp [ctaProgram, Next.cursor, cursorAt]
  rw [if_neg h4] at hc
  by_cases h5 : st = 5; · rw [if_pos h5] at hc; cases hc
  rw [if_neg h5] at hc
  by_cases h6 : st = 6
  · subst h6; simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
    refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
      refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · intro dst _; unfold putDoneStage; omega
      · intro src; unfold waitDoneStage; omega⟩)⟩
    simp [ctaProgram, Next.cursor, cursorAt]
  rw [if_neg h6] at hc
  by_cases h7 : st = 7; · rw [if_pos h7] at hc; cases hc
  rw [if_neg h7] at hc
  by_cases hp : 8 ≤ st ∧ st < 8 + 2 * (putPeers G pid).length
  · rw [dif_pos hp] at hc
    by_cases hev : (st - 8) % 2 = 0
    · rw [if_pos hev] at hc; simp only [Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
      have hk : (st - 8) / 2 < (putPeers G pid).length := by omega
      have hne1 : st + 1 ≠ 8 + 2 * (putPeers G pid).length := by omega
      refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
        refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
        · intro dst _; unfold putDoneStage; omega
        · intro src; unfold waitDoneStage; omega⟩)⟩
      simp only [ctaProgram, hk, ↓reduceDIte, Next.cursor]
      unfold cursorAt; dsimp only
      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
        if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
        dif_pos (by omega), if_neg (by omega)]
      have hdiv : (st + 1 - 8) / 2 = (st - 8) / 2 := by omega
      simp only [hdiv]
    · rw [if_neg hev] at hc; cases hc
  rw [dif_neg hp] at hc
  by_cases h8 : st = 8 + 2 * (putPeers G pid).length
  · subst h8; simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
    refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
      refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · intro dst _; unfold putDoneStage; omega
      · intro src; unfold waitDoneStage; omega⟩)⟩
    simp only [ctaProgram, Next.cursor]
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [if_neg h8] at hc
  by_cases h9 : st = 9 + 2 * (putPeers G pid).length; · rw [if_pos h9] at hc; cases hc
  rw [if_neg h9] at hc
  by_cases h10 : st = 10 + 2 * (putPeers G pid).length
  · subst h10; simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
    refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
      refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · intro dst _; unfold putDoneStage; omega
      · intro src; unfold waitDoneStage; omega⟩)⟩
    simp only [ctaProgram, Next.cursor]
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [if_neg h10] at hc
  by_cases h11 : st = 11 + 2 * (putPeers G pid).length; · rw [if_pos h11] at hc; cases hc
  rw [if_neg h11] at hc
  by_cases hw : 12 + 2 * (putPeers G pid).length ≤ st ∧ st < 12 + 2 * (putPeers G pid).length + 2 * G.W
  · rw [dif_pos hw] at hc
    by_cases hev : (st - (12 + 2 * (putPeers G pid).length)) % 2 = 0
    · rw [if_pos hev] at hc; simp only [Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
      have hk : (st - (12 + 2 * (putPeers G pid).length)) / 2 < G.W := by omega
      refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
        refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
        · intro dst _; unfold putDoneStage; omega
        · intro src; unfold waitDoneStage; omega⟩)⟩
      simp only [ctaProgram, hk, ↓reduceDIte, Next.cursor]
      unfold cursorAt; dsimp only
      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
        if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
        dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
        if_neg (by omega), dif_pos (by omega), if_neg (by omega)]
      have hdiv : (st + 1 - (12 + 2 * (putPeers G pid).length)) / 2 = (st - (12 + 2 * (putPeers G pid).length)) / 2 := by omega
      simp only [hdiv]
    · rw [if_neg hev] at hc; cases hc
  rw [dif_neg hw] at hc
  by_cases h12 : st = 12 + 2 * (putPeers G pid).length + 2 * G.W
  · subst h12; simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
    refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
      refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · intro dst _; unfold putDoneStage; omega
      · intro src; unfold waitDoneStage; omega⟩)⟩
    simp only [ctaProgram, Next.cursor]
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), dif_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [if_neg h12] at hc
  by_cases h13 : st = 13 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h13] at hc; cases hc
  rw [if_neg h13] at hc
  by_cases h14 : st = 14 + 2 * (putPeers G pid).length + 2 * G.W
  · subst h14; simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
    refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inr ⟨rfl, by
      refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_, ?_⟩
      · intro dst _; unfold putDoneStage; omega
      · intro src; unfold waitDoneStage; omega⟩)⟩
    simp only [ctaProgram, Next.cursor]
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), dif_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_pos (by omega)]
  rw [if_neg h14] at hc
  by_cases h15 : st = 15 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h15] at hc; cases hc
  rw [if_neg h15] at hc
  by_cases h16 : st = 16 + 2 * (putPeers G pid).length + 2 * G.W
  · subst h16; simp only [↓reduceIte, Option.some.injEq, Cursor.ready.injEq] at hc; subst hc
    refine ⟨by unfold maxStage; omega, ?_, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩
    simp only [ctaProgram, Next.cursor]
    have hms : 16 + 2 * (putPeers G pid).length + 2 * G.W + 1 = maxStage G pid := by unfold maxStage; omega
    rw [hms, cursorAt_maxStage]
  rw [if_neg h16] at hc; cases hc

/-! ## Segment Step Preservation: `inv_step_segment` -/

theorem inv_step_segment {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {a : Agent} {pc : PC G} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((launch G nbi w).program a).segment pc)
    (success : seg.run s.mem = some mem) :
    ARInv G nbi w init { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((launch G nbi w).program a).next pc s.mem).cursor } := by
  cases hw : who? G a with
  | none => rw [inv.pcInactive a hw] at atPC; cases atPC
  | some rp =>
    rcases rp with ⟨r, pid⟩
    have ha := eq_of_who? hw
    subst ha
    rw [inv.pcActive r pid] at atPC
    have ⟨hlt, hnext, hcases⟩ := cursorAt_segment_next (σ := s.mem) (inv.stBounds r pid) atPC
    rw [launch_program_agent] at code ⊢
    let st' : Fin G.W → Fin G.numCtas → Nat :=
      fun r' p' => if r' = r ∧ p' = pid then st r pid + 1 else st r' p'
    have hpcActive : ∀ r' p',
        Function.update s.pc (agent G r pid) (((ctaProgram G nbi r pid).next pc s.mem).cursor) (agent G r' p') =
          cursorAt G nbi r' p' (st' r' p') := by
      intro r' p'
      by_cases hsame : r' = r ∧ p' = pid
      · rcases hsame with ⟨rfl, rfl⟩
        simp only [st', and_self, ↓reduceIte, Function.update_self, hnext]
      · have hne : agent G r' p' ≠ agent G r pid := fun heq => hsame (agent_inj heq)
        simp only [st', hsame, ↓reduceIte, Function.update_of_ne hne, inv.pcActive r' p']
    have hpcInactive : ∀ b, who? G b = none →
        Function.update s.pc (agent G r pid) (((ctaProgram G nbi r pid).next pc s.mem).cursor) b = none := by
      intro b hb
      have hne : b ≠ agent G r pid := fun heq => by subst heq; rw [who?_agent] at hb; cases hb
      simp [Function.update_of_ne hne, inv.pcInactive b hb]
    have hstBounds : ∀ r' p', initStage G p' ≤ st' r' p' ∧ st' r' p' ≤ maxStage G p' := by
      intro r' p'
      by_cases hsame : r' = r ∧ p' = pid
      · rcases hsame with ⟨rfl, rfl⟩
        have hb := inv.stBounds r' p'
        simp only [st', and_self, ↓reduceIte]; omega
      · simp only [st', hsame, ↓reduceIte]; exact inv.stBounds r' p'
    have htrace : ({ s with
        mem := mem
        history := s.history ++ [.segment (agent G r pid) (seg.reads s.mem) (seg.writes s.mem)]
        pc := Function.update s.pc (agent G r pid) (((ctaProgram G nbi r pid).next pc s.mem).cursor) } : Config (PC G)).trace =
        s.trace := by
      simp [Machine.trace, Occurrence.event?]
    -- Split on the 3 cases: resetSig (st = 0), reduce (st = 16+2P+2W), or idleSeg
    rcases hcases with ⟨hst0, hpid0, rfl⟩ | ⟨hstRed, rfl⟩ | ⟨hidle, hne0, hne1, hne3, hne5, hne7, hne9, hne13, hne16, hnePut, hneWait⟩
    · -- Case 1: resetSig (st r (cta0 G) = 0 -> 1)
      subst hpid0
      have hseg : seg = resetSigSeg G r := by simpa [ctaProgram] using code
      subst hseg
      simp only [resetSigSeg, mkGlobalSeg, Option.some.injEq] at success
      subst success
      have hnoReset : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.segment (agent G r (cta0 G)) ∅ {p | isResetSigCell G r p = true}) := by
        intro i hi; have := (inv.resetPos r).2 i hi; omega
      have hnoBarArr : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r (cta0 G)) (barAllArriveEv G r)) := by
        intro i hi; have := (inv.barAllArrPos r).2 i hi; omega
      have hnoDelivToR : ∀ src : Fin G.W, deliv src r = false := by
        intro src
        by_contra h
        have ht : deliv src r = true := by cases hd : deliv src r <;> simp_all
        have hinit := inv.delivImpliesInit src r ht
        have h8 : 8 ≤ st src (peerOwner G r) := by unfold putDoneStage at hinit; omega
        have h6 : 6 ≤ st src (cta0 G) := inv.gridBarMono src (peerOwner G r) h8 (cta0 G)
        have h2 : 2 ≤ st r (cta0 G) := inv.barAllMono src (by omega) r
        omega
      have hst_ge2 : ∀ q, (2 ≤ st' q (cta0 G) ↔ 2 ≤ st q (cta0 G)) := fun q => by
        by_cases hq : q = r <;> simp [st', hq, hst0]
      have hst_ge4 : ∀ q, (4 ≤ st' q (cta0 G) ↔ 4 ≤ st q (cta0 G)) := fun q => by
        by_cases hq : q = r <;> simp [st', hq, hst0]
      have hst_ge6 : ∀ q p, (6 ≤ st' q p ↔ 6 ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = cta0 G <;> simp [st', hqp, hst0]
      have hst_ge8 : ∀ q p, (8 ≤ st' q p ↔ 8 ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = cta0 G <;> simp [st', hqp, hst0]
      have hst_put : ∀ q d, (putDoneStage G d ≤ st' q (peerOwner G d) ↔ putDoneStage G d ≤ st q (peerOwner G d)) := fun q d => by
        by_cases hqp : q = r ∧ peerOwner G d = cta0 G
        · rcases hqp with ⟨rfl, hp⟩; simp only [st', hp, and_self, ↓reduceIte, hst0]; unfold putDoneStage; omega
        · simp [st', hqp]
      have hst_wait : ∀ q p src, (waitDoneStage G p src ≤ st' q p ↔ waitDoneStage G p src ≤ st q p) := fun q p src => by
        by_cases hqp : q = r ∧ p = cta0 G
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst0]; unfold waitDoneStage; omega
        · simp [st', hqp]
      have hst_pre : ∀ q p, (10 + 2 * (putPeers G p).length ≤ st' q p ↔ 10 + 2 * (putPeers G p).length ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = cta0 G
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst0]; omega
        · simp [st', hqp]
      have hst_post : ∀ q p, (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p ↔ 14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = cta0 G
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst0]; omega
        · simp [st', hqp]
      have hst_max : ∀ q p, (st' q p = maxStage G p ↔ st q p = maxStage G p) := fun q p => by
        by_cases hqp : q = r ∧ p = cta0 G
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst0]; unfold maxStage; omega
        · simp [st', hqp]
      refine ⟨st', deliv, {
        stBounds := hstBounds
        pcActive := hpcActive
        pcInactive := hpcInactive
        delivImpliesInit := fun s' d' hd => (hst_put s' d').mpr (inv.delivImpliesInit s' d' hd)
        pendShape := fun o ho => by
          obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
          exact ⟨s', d', h1, h2, (hst_put s' d').mpr h3, h4, snoc_lift h5, h6⟩
        pendCount := fun s' d' => by simp only [hst_put s' d']; exact inv.pendCount s' d'
        barAllMono := fun q h4 q' => (hst_ge2 q').mpr (inv.barAllMono q ((hst_ge4 q).mp h4) q')
        gridBarMono := fun q p h8 p' => (hst_ge6 q p').mpr (inv.gridBarMono q p ((hst_ge8 q p).mp h8) p')
        waitSigMono := fun d s' p hw => inv.waitSigMono d s' p ((hst_wait d p s').mp hw)
        barAllVal := by
          rw [htrace, inv.barAllVal]
          exact List.countP_congr (fun q _ => by simp [hst_ge2 q])
        gridBarVal := fun q => by
          rw [htrace, inv.gridBarVal q]
          exact List.countP_congr (fun p _ => by simp [hst_ge6 q p])
        preWaitVal := fun q p => by rw [htrace, inv.preWaitVal q p]; simp [hst_pre q p]
        postWaitVal := fun q p => by rw [htrace, inv.postWaitVal q p]; simp [hst_post q p]
        inputMem := fun q e => by
          have hf : isResetSigCell G r (inputAddr G q e) = false :=
            Bool.eq_false_iff.mpr (fun h => by obtain ⟨s', hs⟩ := isResetSigCell_iff.mp h; exact inputAddr_ne_symmSigAddr q r s' e hs)
          simpa [hf] using inv.inputMem q e
        symmSigMem := fun d' q' => by
          by_cases hd : d' = r
          · subst hd
            have ht : isResetSigCell G d' (symmSigAddr G d' q') = true := isResetSigCell_iff.mpr ⟨q', rfl⟩
            simp [ht, hnoDelivToR q', st', hst0]
          · have hf : isResetSigCell G r (symmSigAddr G d' q') = false :=
              Bool.eq_false_iff.mpr (fun h => by obtain ⟨_, hs⟩ := isResetSigCell_iff.mp h; exact hd (symmSigAddr_inj hs).1)
            simpa [hf, st', hd] using inv.symmSigMem d' q'
        symmBufMem := fun d' q' e => by
          have hf : isResetSigCell G r (symmBufAddr G d' q' e) = false :=
            Bool.eq_false_iff.mpr (fun h => by obtain ⟨s', hs⟩ := isResetSigCell_iff.mp h; exact symmBufAddr_ne_symmSigAddr d' q' r s' e hs)
          simpa [hf] using inv.symmBufMem d' q' e
        outputMem := fun q e => by
          have hf : isResetSigCell G r (outputAddr G q e) = false :=
            Bool.eq_false_iff.mpr (fun h => by obtain ⟨s', hs⟩ := isResetSigCell_iff.mp h; exact (symmSigAddr_ne_outputAddr r s' q e).symm hs)
          simpa [hf, hst_max q (G.ownerCta e)] using inv.outputMem q e
        validHist := fun i oc hi => by
          rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
          · exact inv.validHist i oc hi'
          · exact Or.inl ⟨r, rfl⟩
        resetPos := fun q => by
          constructor
          · intro h1
            by_cases hq : q = r
            · subst hq; exact ⟨s.history.length, getElem?_snoc_eq⟩
            · simp only [st', hq, false_and, ↓reduceIte] at h1
              obtain ⟨i, hi⟩ := (inv.resetPos q).1 h1
              exact ⟨i, snoc_lift hi⟩
          · intro i hi
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
            · have h1 := (inv.resetPos q).2 i hi'
              by_cases hq : q = r
              · subst hq; simp [st', hst0]
              · simp [st', hq, h1]
            · simp only [Occurrence.segment.injEq] at heq
              obtain ⟨rfl, _⟩ := agent_inj heq.1
              simp [st', hst0]
        resetUnique := fun q i j hi hj => by
          rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
          · exact inv.resetUnique q i j hi' hj'
          · simp only [Occurrence.segment.injEq] at h2
            obtain ⟨rfl, _⟩ := agent_inj h2.1; exact (hnoReset i hi').elim
          · simp only [Occurrence.segment.injEq] at h1
            obtain ⟨rfl, _⟩ := agent_inj h1.1; exact (hnoReset j hj').elim
          · rfl
        barAllArrPos := fun q =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 ((hst_ge2 q).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge2 q).mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        barAllArrUnique := fun q i j hi hj =>
          inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        barAllWaitPos := fun q =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 ((hst_ge4 q).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge4 q).mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        barAllWaitUnique := fun q i j hi hj =>
          inv.barAllWaitUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        gridArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 ((hst_ge6 q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge6 q p).mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        gridArrUnique := fun q p i j hi hj =>
          inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        gridWaitPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 ((hst_ge8 q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge8 q p).mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        gridWaitUnique := fun q p i j hi hj =>
          inv.gridWaitUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        putPos := fun s' d' =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 ((hst_put s' d').mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_put s' d').mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        putUnique := fun s' d' i j hi hj =>
          inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        delivPos := fun s' d' =>
          ⟨fun h => let ⟨i, st', hlt, hst, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st', hlt, snoc_lift hst, snoc_lift hi⟩,
           fun i st' hi => let ⟨hd, hlt, hst⟩ := (inv.delivPos s' d').2 i st' (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt, snoc_lift hst⟩⟩
        delivUnique := fun s' d' i j s₁ s₂ hi hj =>
          inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        waitSigPos := fun d p s' =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 ((hst_wait d p s').mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_wait d p s').mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        reducePos := fun q p hne =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 ((hst_max q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_max q p).mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by
            intro heq; simp only [resetSigSeg, mkGlobalSeg, Occurrence.segment.injEq] at heq
            have h0 : symmSigAddr G r ⟨0, G.hW⟩ ∈ {p | isResetSigCell G r p = true} :=
              isResetSigCell_iff.mpr ⟨⟨0, G.hW⟩, rfl⟩
            have hwr := heq.2.2
            rw [hwr] at h0
            obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp h0
            exact symmSigAddr_ne_outputAddr r ⟨0, G.hW⟩ q e' he)).2)⟩
        reduceUnique := fun q p i j hne hi hj => by
          have hne' : Occurrence.segment (agent G r (cta0 G)) ∅ {p | isResetSigCell G r p = true} ≠
              Occurrence.segment (agent G q p) (reduceReadSet G q p) {p' | isOwnedOutCell G q p p' = true} := by
            intro heq; simp only [Occurrence.segment.injEq] at heq
            have h0 : symmSigAddr G r ⟨0, G.hW⟩ ∈ {p | isResetSigCell G r p = true} :=
              isResetSigCell_iff.mpr ⟨⟨0, G.hW⟩, rfl⟩
            have hwr := heq.2.2
            rw [hwr] at h0
            obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp h0
            exact symmSigAddr_ne_outputAddr r ⟨0, G.hW⟩ q e' he
          exact inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi hne').2 (snoc_eq_some_of_ne hj hne').2
        ordResetBarArr := fun q i j hi hj => by
          obtain ⟨_, hj'⟩ := snoc_eq_some_of_ne hj (by simp)
          rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
          · exact inv.ordResetBarArr q i j hi' hj'
          · simp only [Occurrence.segment.injEq] at heq
            obtain ⟨rfl, _⟩ := agent_inj heq.1
            exact (hnoBarArr j hj').elim
        ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
          inv.ordBarArrBarWait q₁ q₂ i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordBarWaitGridArr := fun q i j hi hj =>
          inv.ordBarWaitGridArr q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
          inv.ordGridArrGridWait q p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridWaitPut := fun s' d' i j hi hj =>
          inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridWaitWaitSig := fun d p s' i j hi hj =>
          inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordDelivWaitSig := fun d p s' i j st' hi hj =>
          inv.ordDelivWaitSig d p s' i j st' (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordWaitSigReduce := fun d p s' i j hne hi hj => by
          obtain ⟨_, hi'⟩ := snoc_eq_some_of_ne hi (by simp)
          rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨_, heq⟩
          · exact inv.ordWaitSigReduce d p s' i j hne hi' hj'
          · simp only [Occurrence.segment.injEq] at heq
            have hwr : {p | isResetSigCell G r p = true} = {p' | isOwnedOutCell G d p p' = true} := heq.2.2
            have h0 : symmSigAddr G r ⟨0, G.hW⟩ ∈ {p | isResetSigCell G r p = true} :=
              isResetSigCell_iff.mpr ⟨⟨0, G.hW⟩, rfl⟩
            rw [hwr] at h0
            obtain ⟨e, _, he⟩ := isOwnedOutCell_iff.mp h0
            exact (symmSigAddr_ne_outputAddr r ⟨0, G.hW⟩ d e he).elim
        preWaitArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 ((hst_pre q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_pre q p).mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        preWaitArrUnique := fun q p i j hi hj =>
          inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        postWaitArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 ((hst_post q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_post q p).mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        postWaitArrUnique := fun q p i j hi hj =>
          inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        rosterDisc := by rw [htrace]; exact inv.rosterDisc
      }⟩
    · -- Case 2: reduce (st r pid = 16 + 2*P + 2*W -> maxStage G pid)
      have hseg : seg = reduceSeg G r pid := by simpa [ctaProgram] using code
      subst hseg
      simp only [reduceSeg, mkGlobalSeg, Option.some.injEq] at success
      subst success
      have hW := G.hW
      have hallDeliv : ∀ src : Fin G.W, deliv src r = true := fun src =>
        inv.waitSigMono r src pid (by unfold waitDoneStage; have := src.isLt; try omega)
      have hnoRed : ∀ hne : (∃ e : Fin G.nElems, G.ownerCta e = pid), ∀ i : Nat,
          s.history[i]? ≠ some (Occurrence.segment (agent G r pid) (reduceReadSet G r pid)
          {p | isOwnedOutCell G r pid p = true}) := by
        intro hne i hi; have := (inv.reducePos r pid hne).2 i hi; unfold maxStage at this; omega
      have hst_ge1 : ∀ q, (1 ≤ st' q (cta0 G) ↔ 1 ≤ st q (cta0 G)) := fun q => by
        by_cases hqp : q = r ∧ cta0 G = pid
        · rcases hqp with ⟨rfl, hp⟩; subst hp; simp only [st', and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_ge2 : ∀ q, (2 ≤ st' q (cta0 G) ↔ 2 ≤ st q (cta0 G)) := fun q => by
        by_cases hqp : q = r ∧ cta0 G = pid
        · rcases hqp with ⟨rfl, hp⟩; subst hp; simp only [st', and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_ge4 : ∀ q, (4 ≤ st' q (cta0 G) ↔ 4 ≤ st q (cta0 G)) := fun q => by
        by_cases hqp : q = r ∧ cta0 G = pid
        · rcases hqp with ⟨rfl, hp⟩; subst hp; simp only [st', and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_ge6 : ∀ q p, (6 ≤ st' q p ↔ 6 ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_ge8 : ∀ q p, (8 ≤ st' q p ↔ 8 ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_put : ∀ q d, (putDoneStage G d ≤ st' q (peerOwner G d) ↔ putDoneStage G d ≤ st q (peerOwner G d)) := fun q d => by
        by_cases hqp : q = r ∧ peerOwner G d = pid
        · rcases hqp with ⟨rfl, hp⟩
          have hle := putDoneStage_le_preWait G d; rw [hp] at hle
          simp only [st', hp, and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_wait : ∀ q p src, (waitDoneStage G p src ≤ st' q p ↔ waitDoneStage G p src ≤ st q p) := fun q p src => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩
          have hle := waitDoneStage_le_postWait G p src
          simp only [st', and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_pre : ∀ q p, (10 + 2 * (putPeers G p).length ≤ st' q p ↔ 10 + 2 * (putPeers G p).length ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_post : ∀ q p, (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p ↔ 14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstRed]; omega
        · simp [st', hqp]
      have hst_max_eq : st' r pid = maxStage G pid := by simp [st', hstRed, maxStage]; omega
      refine ⟨st', deliv, {
        stBounds := hstBounds
        pcActive := hpcActive
        pcInactive := hpcInactive
        delivImpliesInit := fun s' d' hd => (hst_put s' d').mpr (inv.delivImpliesInit s' d' hd)
        pendShape := fun o ho => by
          obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
          exact ⟨s', d', h1, h2, (hst_put s' d').mpr h3, h4, snoc_lift h5, h6⟩
        pendCount := fun s' d' => by simp only [hst_put s' d']; exact inv.pendCount s' d'
        barAllMono := fun q h4 q' => (hst_ge2 q').mpr (inv.barAllMono q ((hst_ge4 q).mp h4) q')
        gridBarMono := fun q p h8 p' => (hst_ge6 q p').mpr (inv.gridBarMono q p ((hst_ge8 q p).mp h8) p')
        waitSigMono := fun d s' p hw => inv.waitSigMono d s' p ((hst_wait d p s').mp hw)
        barAllVal := by
          rw [htrace, inv.barAllVal]
          exact List.countP_congr (fun q _ => by simp [hst_ge2 q])
        gridBarVal := fun q => by
          rw [htrace, inv.gridBarVal q]
          exact List.countP_congr (fun p _ => by simp [hst_ge6 q p])
        preWaitVal := fun q p => by rw [htrace, inv.preWaitVal q p]; simp [hst_pre q p]
        postWaitVal := fun q p => by rw [htrace, inv.postWaitVal q p]; simp [hst_post q p]
        inputMem := fun q e => by
          have hf : isOwnedOutCell G r pid (inputAddr G q e) = false :=
            Bool.eq_false_iff.mpr (fun h => by obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp h; exact inputAddr_ne_outputAddr q r e e' he)
          simpa [hf] using inv.inputMem q e
        symmSigMem := fun d' q' => by
          have hf : isOwnedOutCell G r pid (symmSigAddr G d' q') = false :=
            Bool.eq_false_iff.mpr (fun h => by obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp h; exact symmSigAddr_ne_outputAddr d' q' r e' he)
          simpa [hf, hst_ge1 d'] using inv.symmSigMem d' q'
        symmBufMem := fun d' q' e => by
          have hf : isOwnedOutCell G r pid (symmBufAddr G d' q' e) = false :=
            Bool.eq_false_iff.mpr (fun h => by obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp h; exact symmBufAddr_ne_outputAddr d' q' r e e' he)
          simpa [hf] using inv.symmBufMem d' q' e
        outputMem := fun q e => by
          by_cases hown : q = r ∧ G.ownerCta e = pid
          · rcases hown with ⟨rfl, hpe⟩
            have ht : isOwnedOutCell G q pid (outputAddr G q e) = true := isOwnedOutCell_iff.mpr ⟨e, hpe, rfl⟩
            have hst' : st' q (G.ownerCta e) = maxStage G (G.ownerCta e) := by rw [hpe]; exact hst_max_eq
            dsimp only
            rw [if_pos ht, if_pos hst']
            simp only [outputAddr, e.isLt, ↓reduceDIte]
            congr 1
            have hfn : (fun src => cellReal (s.mem.cell (symmBufAddr G q src e))) =
                (fun src => cellReal (init.cell (inputAddr G src e))) := by
              funext src
              rw [inv.symmBufMem q src e, hallDeliv src, if_pos rfl]
            rw [hfn]
          · have hf : isOwnedOutCell G r pid (outputAddr G q e) = false :=
              Bool.eq_false_iff.mpr (fun h => by
                obtain ⟨e', hp', he⟩ := isOwnedOutCell_iff.mp h
                obtain ⟨rfl, rfl⟩ := outputAddr_inj he
                exact hown ⟨rfl, hp'⟩)
            have hst' : st' q (G.ownerCta e) = st q (G.ownerCta e) := by simp [st', hown]
            simpa [hf, hst'] using inv.outputMem q e
        validHist := fun i oc hi => by
          rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
          · exact inv.validHist i oc hi'
          · exact Or.inr (Or.inr (Or.inl ⟨r, pid, rfl⟩))
        resetPos := fun q =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 ((hst_ge1 q).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge1 q).mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by
            intro heq; simp only [Occurrence.segment.injEq] at heq
            have h0 : symmSigAddr G q ⟨0, G.hW⟩ ∈ {p | isResetSigCell G q p = true} :=
              isResetSigCell_iff.mpr ⟨⟨0, G.hW⟩, rfl⟩
            rw [← heq.2.2] at h0
            obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp h0
            exact symmSigAddr_ne_outputAddr q ⟨0, G.hW⟩ r e' he)).2)⟩
        resetUnique := fun q i j hi hj => by
          have hne : Occurrence.segment (agent G r pid) (reduceReadSet G r pid) {p | isOwnedOutCell G r pid p = true} ≠
              Occurrence.segment (agent G q (cta0 G)) ∅ {p | isResetSigCell G q p = true} := by
            intro heq; simp only [Occurrence.segment.injEq] at heq
            have h0 : symmSigAddr G q ⟨0, G.hW⟩ ∈ {p | isResetSigCell G q p = true} :=
              isResetSigCell_iff.mpr ⟨⟨0, G.hW⟩, rfl⟩
            rw [← heq.2.2] at h0
            obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp h0
            exact symmSigAddr_ne_outputAddr q ⟨0, G.hW⟩ r e' he
          exact inv.resetUnique q i j (snoc_eq_some_of_ne hi hne).2 (snoc_eq_some_of_ne hj hne).2
        barAllArrPos := fun q =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 ((hst_ge2 q).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge2 q).mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        barAllArrUnique := fun q i j hi hj =>
          inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        barAllWaitPos := fun q =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 ((hst_ge4 q).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge4 q).mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        barAllWaitUnique := fun q i j hi hj =>
          inv.barAllWaitUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        gridArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 ((hst_ge6 q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge6 q p).mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        gridArrUnique := fun q p i j hi hj =>
          inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        gridWaitPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 ((hst_ge8 q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge8 q p).mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        gridWaitUnique := fun q p i j hi hj =>
          inv.gridWaitUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        putPos := fun s' d' =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 ((hst_put s' d').mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_put s' d').mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        putUnique := fun s' d' i j hi hj =>
          inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        delivPos := fun s' d' =>
          ⟨fun h => let ⟨i, st', hlt, hst, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st', hlt, snoc_lift hst, snoc_lift hi⟩,
           fun i st' hi => let ⟨hd, hlt, hst⟩ := (inv.delivPos s' d').2 i st' (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt, snoc_lift hst⟩⟩
        delivUnique := fun s' d' i j s₁ s₂ hi hj =>
          inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        waitSigPos := fun d p s' =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 ((hst_wait d p s').mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_wait d p s').mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        reducePos := fun q p hne => by
          constructor
          · intro hmax
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; exact ⟨s.history.length, getElem?_snoc_eq⟩
            · simp only [st', hqp, ↓reduceIte] at hmax
              obtain ⟨i, hi⟩ := (inv.reducePos q p hne).1 hmax
              exact ⟨i, snoc_lift hi⟩
          · intro i hi
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
            · have hm := (inv.reducePos q p hne).2 i hi'
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; exact hst_max_eq
              · simp [st', hqp, hm]
            · simp only [Occurrence.segment.injEq] at heq
              obtain ⟨rfl, rfl⟩ := agent_inj heq.1
              exact hst_max_eq
        reduceUnique := fun q p i j hne hi hj => by
          rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
          · exact inv.reduceUnique q p i j hne hi' hj'
          · simp only [Occurrence.segment.injEq] at h2
            obtain ⟨rfl, rfl⟩ := agent_inj h2.1; exact (hnoRed hne i hi').elim
          · simp only [Occurrence.segment.injEq] at h1
            obtain ⟨rfl, rfl⟩ := agent_inj h1.1; exact (hnoRed hne j hj').elim
          · rfl
        ordResetBarArr := fun q i j hi hj => by
          have hne : Occurrence.segment (agent G r pid) (reduceReadSet G r pid) {p | isOwnedOutCell G r pid p = true} ≠
              Occurrence.segment (agent G q (cta0 G)) ∅ {p | isResetSigCell G q p = true} := by
            intro heq; simp only [Occurrence.segment.injEq] at heq
            have h0 : symmSigAddr G q ⟨0, G.hW⟩ ∈ {p | isResetSigCell G q p = true} :=
              isResetSigCell_iff.mpr ⟨⟨0, G.hW⟩, rfl⟩
            rw [← heq.2.2] at h0
            obtain ⟨e', _, he⟩ := isOwnedOutCell_iff.mp h0
            exact symmSigAddr_ne_outputAddr q ⟨0, G.hW⟩ r e' he
          exact inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi hne).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
          inv.ordBarArrBarWait q₁ q₂ i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordBarWaitGridArr := fun q i j hi hj =>
          inv.ordBarWaitGridArr q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
          inv.ordGridArrGridWait q p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridWaitPut := fun s' d' i j hi hj =>
          inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridWaitWaitSig := fun d p s' i j hi hj =>
          inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordDelivWaitSig := fun d p s' i j st' hi hj =>
          inv.ordDelivWaitSig d p s' i j st' (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordWaitSigReduce := fun d p s' i j hne hi hj => by
          obtain ⟨hlti, hi'⟩ := snoc_eq_some_of_ne hi (by simp)
          rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
          · exact inv.ordWaitSigReduce d p s' i j hne hi' hj'
          · exact hlti
        preWaitArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 ((hst_pre q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_pre q p).mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        preWaitArrUnique := fun q p i j hi hj =>
          inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        postWaitArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 ((hst_post q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_post q p).mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        postWaitArrUnique := fun q p i j hi hj =>
          inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        rosterDisc := by rw [htrace]; exact inv.rosterDisc
      }⟩
    · -- Case 3: all 9 idle segments (mem, trace, pending, and EVERY threshold unchanged!)
      have hseg : seg = idleSeg (agent G r pid) := code.trans hidle
      subst hseg
      simp only [idleSeg, Option.some.injEq] at success
      subst success
      have hst_ge1 : ∀ q, (1 ≤ st' q (cta0 G) ↔ 1 ≤ st q (cta0 G)) := fun q => by
        by_cases hqp : q = r ∧ cta0 G = pid
        · rcases hqp with ⟨rfl, hp⟩; subst hp; simp only [st', and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_ge2 : ∀ q, (2 ≤ st' q (cta0 G) ↔ 2 ≤ st q (cta0 G)) := fun q => by
        by_cases hqp : q = r ∧ cta0 G = pid
        · rcases hqp with ⟨rfl, hp⟩; subst hp; simp only [st', and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_ge4 : ∀ q, (4 ≤ st' q (cta0 G) ↔ 4 ≤ st q (cta0 G)) := fun q => by
        by_cases hqp : q = r ∧ cta0 G = pid
        · rcases hqp with ⟨rfl, hp⟩; subst hp; simp only [st', and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_ge6 : ∀ q p, (6 ≤ st' q p ↔ 6 ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_ge8 : ∀ q p, (8 ≤ st' q p ↔ 8 ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_put : ∀ q d, (putDoneStage G d ≤ st' q (peerOwner G d) ↔ putDoneStage G d ≤ st q (peerOwner G d)) := fun q d => by
        by_cases hqp : q = r ∧ peerOwner G d = pid
        · rcases hqp with ⟨rfl, hp⟩
          have hne := hnePut d hp
          simp only [st', hp, and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_wait : ∀ q p src, (waitDoneStage G p src ≤ st' q p ↔ waitDoneStage G p src ≤ st q p) := fun q p src => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩
          have hne := hneWait src
          simp only [st', and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_pre : ∀ q p, (10 + 2 * (putPeers G p).length ≤ st' q p ↔ 10 + 2 * (putPeers G p).length ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_post : ∀ q p, (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p ↔ 14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; omega
        · simp [st', hqp]
      have hst_max : ∀ q p, (st' q p = maxStage G p ↔ st q p = maxStage G p) := fun q p => by
        by_cases hqp : q = r ∧ p = pid
        · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte]; unfold maxStage at hlt ⊢; omega
        · simp [st', hqp]
      have hneReset : ∀ q, Occurrence.segment (agent G r pid) ∅ ∅ ≠
          Occurrence.segment (agent G q (cta0 G)) ∅ {p | isResetSigCell G q p = true} := by
        intro q heq; simp only [Occurrence.segment.injEq] at heq
        have h0 : symmSigAddr G q ⟨0, G.hW⟩ ∈ {p | isResetSigCell G q p = true} :=
          isResetSigCell_iff.mpr ⟨⟨0, G.hW⟩, rfl⟩
        rw [← heq.2.2] at h0; exact h0
      have hneReduce : ∀ q p, (∃ e : Fin G.nElems, G.ownerCta e = p) →
          Occurrence.segment (agent G r pid) ∅ ∅ ≠
          Occurrence.segment (agent G q p) (reduceReadSet G q p) {p' | isOwnedOutCell G q p p' = true} := by
        rintro q p ⟨e, he⟩ heq; simp only [Occurrence.segment.injEq] at heq
        have h0 : outputAddr G q e ∈ {p' | isOwnedOutCell G q p p' = true} :=
          isOwnedOutCell_iff.mpr ⟨e, he, rfl⟩
        rw [← heq.2.2] at h0; exact h0
      refine ⟨st', deliv, {
        stBounds := hstBounds
        pcActive := hpcActive
        pcInactive := hpcInactive
        delivImpliesInit := fun s' d' hd => (hst_put s' d').mpr (inv.delivImpliesInit s' d' hd)
        pendShape := fun o ho => by
          obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
          exact ⟨s', d', h1, h2, (hst_put s' d').mpr h3, h4, snoc_lift h5, h6⟩
        pendCount := fun s' d' => by simp only [hst_put s' d']; exact inv.pendCount s' d'
        barAllMono := fun q h4 q' => (hst_ge2 q').mpr (inv.barAllMono q ((hst_ge4 q).mp h4) q')
        gridBarMono := fun q p h8 p' => (hst_ge6 q p').mpr (inv.gridBarMono q p ((hst_ge8 q p).mp h8) p')
        waitSigMono := fun d s' p hw => inv.waitSigMono d s' p ((hst_wait d p s').mp hw)
        barAllVal := by
          rw [htrace, inv.barAllVal]
          exact List.countP_congr (fun q _ => by simp [hst_ge2 q])
        gridBarVal := fun q => by
          rw [htrace, inv.gridBarVal q]
          exact List.countP_congr (fun p _ => by simp [hst_ge6 q p])
        preWaitVal := fun q p => by rw [htrace, inv.preWaitVal q p]; simp [hst_pre q p]
        postWaitVal := fun q p => by rw [htrace, inv.postWaitVal q p]; simp [hst_post q p]
        inputMem := inv.inputMem
        symmSigMem := fun d' q' => by simpa [hst_ge1 d'] using inv.symmSigMem d' q'
        symmBufMem := inv.symmBufMem
        outputMem := fun q e => by simpa [hst_max q (G.ownerCta e)] using inv.outputMem q e
        validHist := fun i oc hi => by
          rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
          · exact inv.validHist i oc hi'
          · exact Or.inr (Or.inl ⟨r, pid, rfl⟩)
        resetPos := fun q =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 ((hst_ge1 q).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge1 q).mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (hneReset q)).2)⟩
        resetUnique := fun q i j hi hj =>
          inv.resetUnique q i j (snoc_eq_some_of_ne hi (hneReset q)).2 (snoc_eq_some_of_ne hj (hneReset q)).2
        barAllArrPos := fun q =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 ((hst_ge2 q).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge2 q).mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        barAllArrUnique := fun q i j hi hj =>
          inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        barAllWaitPos := fun q =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 ((hst_ge4 q).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge4 q).mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        barAllWaitUnique := fun q i j hi hj =>
          inv.barAllWaitUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        gridArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 ((hst_ge6 q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge6 q p).mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        gridArrUnique := fun q p i j hi hj =>
          inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        gridWaitPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 ((hst_ge8 q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_ge8 q p).mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        gridWaitUnique := fun q p i j hi hj =>
          inv.gridWaitUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        putPos := fun s' d' =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 ((hst_put s' d').mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_put s' d').mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        putUnique := fun s' d' i j hi hj =>
          inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        delivPos := fun s' d' =>
          ⟨fun h => let ⟨i, st', hlt, hst, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st', hlt, snoc_lift hst, snoc_lift hi⟩,
           fun i st' hi => let ⟨hd, hlt, hst⟩ := (inv.delivPos s' d').2 i st' (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt, snoc_lift hst⟩⟩
        delivUnique := fun s' d' i j s₁ s₂ hi hj =>
          inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        waitSigPos := fun d p s' =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 ((hst_wait d p s').mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_wait d p s').mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        reducePos := fun q p hne =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 ((hst_max q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_max q p).mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (hneReduce q p hne)).2)⟩
        reduceUnique := fun q p i j hne hi hj =>
          inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (hneReduce q p hne)).2 (snoc_eq_some_of_ne hj (hneReduce q p hne)).2
        ordResetBarArr := fun q i j hi hj =>
          inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (hneReset q)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
          inv.ordBarArrBarWait q₁ q₂ i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordBarWaitGridArr := fun q i j hi hj =>
          inv.ordBarWaitGridArr q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
          inv.ordGridArrGridWait q p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridWaitPut := fun s' d' i j hi hj =>
          inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordGridWaitWaitSig := fun d p s' i j hi hj =>
          inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordDelivWaitSig := fun d p s' i j st' hi hj =>
          inv.ordDelivWaitSig d p s' i j st' (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        ordWaitSigReduce := fun d p s' i j hne hi hj =>
          inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (hneReduce d p hne)).2
        preWaitArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 ((hst_pre q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_pre q p).mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        preWaitArrUnique := fun q p i j hi hj =>
          inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        postWaitArrPos := fun q p =>
          ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 ((hst_post q p).mp h); ⟨i, snoc_lift hi⟩,
           fun i hi => (hst_post q p).mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
        postWaitArrUnique := fun q p i j hi hj =>
          inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
        rosterDisc := by rw [htrace]; exact inv.rosterDisc
      }⟩

/-! ## Fire Step Preservation: `inv_step_fire` -/

/-- Decode a singleton `FireGroup` into the exact `Fire` witness. -/
theorem fireGroup_singleton_inv {P : Type} {l : Launch P} {a : Agent} {m final : Machine}
    {x : Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m [x] final vs) :
    ∃ mem' pend' v, Fire l m x mem' pend' v ∧
      final = ⟨mem', m.history ++ [.issued a x], pend'⟩ ∧ vs = [v] := by
  cases fg with
  | cons _ _ _ f rest =>
    cases rest with
    | nil => exact ⟨_, _, _, f, rfl, rfl⟩

/-- Classify every waiting cursor of `cursorAt G nbi r pid st`. -/
theorem cursorAt_waiting_cases {G : Geom} {nbi : Bool} {r : Fin G.W} {pid : Fin G.numCtas}
    {st : Nat} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC G}
    (hb : initStage G pid ≤ st ∧ st ≤ maxStage G pid)
    (hc : cursorAt G nbi r pid st = some (.waiting h t k)) :
    t = [] ∧ (∀ vs, some (.ready (k vs)) = cursorAt G nbi r pid (st + 1)) ∧ st < maxStage G pid ∧
    ((st = 1 ∧ pid = cta0 G ∧ h = barAllArriveEv G r) ∨
     (st = 3 ∧ pid = cta0 G ∧ h = barAllWaitEv G r) ∨
     (st = 5 ∧ h = gridArriveEv G r pid) ∨
     (st = 7 ∧ h = gridWaitEv G r pid) ∨
     (∃ idx, ∃ (hidx : idx < (putPeers G pid).length),
       st = 8 + 2 * idx + 1 ∧ h = putEv G nbi r pid ((putPeers G pid)[idx]'hidx)) ∨
     (st = 9 + 2 * (putPeers G pid).length ∧ h = preWaitArriveEv G r pid) ∨
     (st = 11 + 2 * (putPeers G pid).length ∧ h = preWaitWaitEv G r pid) ∨
     (∃ idx, ∃ (hidx : idx < G.W),
       st = 12 + 2 * (putPeers G pid).length + 2 * idx + 1 ∧ h = waitSigEv G r pid ⟨idx, hidx⟩) ∨
     (st = 13 + 2 * (putPeers G pid).length + 2 * G.W ∧ h = postWaitArriveEv G r pid) ∨
     (st = 15 + 2 * (putPeers G pid).length + 2 * G.W ∧ h = postWaitWaitEv G r pid)) := by
  have hW := G.hW
  have hmin := hb.1
  have hmax := hb.2
  unfold maxStage at hmax
  unfold cursorAt at hc; dsimp only at hc
  by_cases h0 : st = 0; · rw [if_pos h0] at hc; cases hc
  rw [if_neg h0] at hc
  by_cases h1 : st = 1
  · subst h1; simp only [↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hc
    obtain ⟨rfl, rfl, rfl⟩ := hc
    have hpid : pid = cta0 G := by unfold initStage at hmin; split at hmin <;> first | assumption | omega
    exact ⟨rfl, fun _ => by simp [cursorAt], by unfold maxStage; omega, Or.inl ⟨rfl, hpid, rfl⟩⟩
  rw [if_neg h1] at hc
  by_cases h2 : st = 2; · rw [if_pos h2] at hc; cases hc
  rw [if_neg h2] at hc
  by_cases h3 : st = 3
  · subst h3; simp only [↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hc
    obtain ⟨rfl, rfl, rfl⟩ := hc
    have hpid : pid = cta0 G := by unfold initStage at hmin; split at hmin <;> first | assumption | omega
    exact ⟨rfl, fun _ => by simp [cursorAt], by unfold maxStage; omega, Or.inr (Or.inl ⟨rfl, hpid, rfl⟩)⟩
  rw [if_neg h3] at hc
  by_cases h4 : st = 4; · rw [if_pos h4] at hc; cases hc
  rw [if_neg h4] at hc
  by_cases h5 : st = 5
  · subst h5; simp only [↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hc
    obtain ⟨rfl, rfl, rfl⟩ := hc
    exact ⟨rfl, fun _ => by simp [cursorAt], by unfold maxStage; omega, Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))⟩
  rw [if_neg h5] at hc
  by_cases h6 : st = 6; · rw [if_pos h6] at hc; cases hc
  rw [if_neg h6] at hc
  by_cases h7 : st = 7
  · subst h7; simp only [↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hc
    obtain ⟨rfl, rfl, rfl⟩ := hc
    exact ⟨rfl, fun _ => (cursorAt_nextPut G nbi r pid 0 (Nat.zero_le _)).symm, by unfold maxStage; omega,
      Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩)))⟩
  rw [if_neg h7] at hc
  by_cases hp : 8 ≤ st ∧ st < 8 + 2 * (putPeers G pid).length
  · rw [dif_pos hp] at hc
    by_cases hev : (st - 8) % 2 = 0
    · rw [if_pos hev] at hc; cases hc
    · rw [if_neg hev] at hc; simp only [Option.some.injEq, Cursor.waiting.injEq] at hc
      obtain ⟨rfl, rfl, rfl⟩ := hc
      set idx := (st - 8) / 2
      have hidx : idx < (putPeers G pid).length := by omega
      have hst : st = 8 + 2 * idx + 1 := by omega
      have hst1 : st + 1 = 8 + 2 * (idx + 1) := by omega
      refine ⟨rfl, fun _ => ?_, by unfold maxStage; omega, or2_inr (or2_inr (Or.inl ⟨idx, hidx, hst, rfl⟩))⟩
      rw [hst1]; exact (cursorAt_nextPut G nbi r pid (idx + 1) hidx).symm
  rw [dif_neg hp] at hc
  by_cases h8 : st = 8 + 2 * (putPeers G pid).length; · rw [if_pos h8] at hc; cases hc
  rw [if_neg h8] at hc
  by_cases h9 : st = 9 + 2 * (putPeers G pid).length
  · subst h9; simp only [↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hc
    obtain ⟨rfl, rfl, rfl⟩ := hc
    refine ⟨rfl, fun _ => ?_, by unfold maxStage; omega, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩)))))⟩
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [if_neg h9] at hc
  by_cases h10 : st = 10 + 2 * (putPeers G pid).length; · rw [if_pos h10] at hc; cases hc
  rw [if_neg h10] at hc
  by_cases h11 : st = 11 + 2 * (putPeers G pid).length
  · subst h11; simp only [↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hc
    obtain ⟨rfl, rfl, rfl⟩ := hc
    refine ⟨rfl, fun _ => ?_, by unfold maxStage; omega, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))))))⟩
    have hst1 : 11 + 2 * (putPeers G pid).length + 1 = 12 + 2 * (putPeers G pid).length + 2 * 0 := by omega
    rw [hst1]; exact (cursorAt_nextWait G nbi r pid 0 (Nat.zero_le _)).symm
  rw [if_neg h11] at hc
  by_cases hw : 12 + 2 * (putPeers G pid).length ≤ st ∧ st < 12 + 2 * (putPeers G pid).length + 2 * G.W
  · rw [dif_pos hw] at hc
    by_cases hev : (st - (12 + 2 * (putPeers G pid).length)) % 2 = 0
    · rw [if_pos hev] at hc; cases hc
    · rw [if_neg hev] at hc; simp only [Option.some.injEq, Cursor.waiting.injEq] at hc
      obtain ⟨rfl, rfl, rfl⟩ := hc
      set idx := (st - (12 + 2 * (putPeers G pid).length)) / 2
      have hidx : idx < G.W := by omega
      have hst : st = 12 + 2 * (putPeers G pid).length + 2 * idx + 1 := by omega
      have hst1 : st + 1 = 12 + 2 * (putPeers G pid).length + 2 * (idx + 1) := by omega
      refine ⟨rfl, fun _ => ?_, by unfold maxStage; omega, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨idx, hidx, hst, rfl⟩)))))))⟩
      rw [hst1]; exact (cursorAt_nextWait G nbi r pid (idx + 1) hidx).symm
  rw [dif_neg hw] at hc
  by_cases h12 : st = 12 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h12] at hc; cases hc
  rw [if_neg h12] at hc
  by_cases h13 : st = 13 + 2 * (putPeers G pid).length + 2 * G.W
  · subst h13; simp only [↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hc
    obtain ⟨rfl, rfl, rfl⟩ := hc
    refine ⟨rfl, fun _ => ?_, by unfold maxStage; omega, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, rfl⟩))))))))⟩
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [if_neg h13] at hc
  by_cases h14 : st = 14 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h14] at hc; cases hc
  rw [if_neg h14] at hc
  by_cases h15 : st = 15 + 2 * (putPeers G pid).length + 2 * G.W
  · subst h15; simp only [↓reduceIte, Option.some.injEq, Cursor.waiting.injEq] at hc
    obtain ⟨rfl, rfl, rfl⟩ := hc
    refine ⟨rfl, fun _ => ?_, by unfold maxStage; omega, Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨rfl, rfl⟩))))))))⟩
    unfold cursorAt; dsimp only
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      dif_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), dif_neg (by omega), if_neg (by omega), if_neg (by omega),
      if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [if_neg h15] at hc
  by_cases h16 : st = 16 + 2 * (putPeers G pid).length + 2 * G.W; · rw [if_pos h16] at hc; cases hc
  rw [if_neg h16] at hc; cases hc

set_option maxHeartbeats 400000 in
theorem inv_step_fire {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s : Config (PC G)} {st deliv} (inv : ARInvAt G nbi w init s st deliv)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC G}
    {final : Machine} {values : List (Option MemCell)}
    (atPC : s.pc a = some (.waiting h t k))
    (events : FireGroup (launch G nbi w) a s.toMachine (h :: t) final values) :
    ARInv G nbi w init { final with pc := Function.update s.pc a (some (.ready (k values))) } := by
  cases hw : who? G a with
  | none => rw [inv.pcInactive a hw] at atPC; cases atPC
  | some rp =>
    rcases rp with ⟨r, pid⟩
    have ha := eq_of_who? hw
    subst ha
    rw [inv.pcActive r pid] at atPC
    obtain ⟨rfl, hcont, hlt, hcases⟩ := cursorAt_waiting_cases (inv.stBounds r pid) atPC
    obtain ⟨mem', pend', v, hfire, rfl, rfl⟩ := fireGroup_singleton_inv events
    let st' : Fin G.W → Fin G.numCtas → Nat :=
      fun r' p' => if r' = r ∧ p' = pid then st r pid + 1 else st r' p'
    have hpcActive : ∀ r' p',
        Function.update s.pc (agent G r pid) (some (.ready (k [v]))) (agent G r' p') =
          cursorAt G nbi r' p' (st' r' p') := by
      intro r' p'
      by_cases hsame : r' = r ∧ p' = pid
      · rcases hsame with ⟨rfl, rfl⟩
        simp only [st', and_self, ↓reduceIte, Function.update_self, hcont]
      · have hne : agent G r' p' ≠ agent G r pid := fun heq => hsame (agent_inj heq)
        simp only [st', hsame, ↓reduceIte, Function.update_of_ne hne, inv.pcActive r' p']
    have hpcInactive : ∀ b, who? G b = none →
        Function.update s.pc (agent G r pid) (some (.ready (k [v]))) b = none := by
      intro b hb
      have hne : b ≠ agent G r pid := fun heq => by subst heq; rw [who?_agent] at hb; cases hb
      simp [Function.update_of_ne hne, inv.pcInactive b hb]
    have hstBounds : ∀ r' p', initStage G p' ≤ st' r' p' ∧ st' r' p' ≤ maxStage G p' := by
      intro r' p'
      by_cases hsame : r' = r ∧ p' = pid
      · rcases hsame with ⟨rfl, rfl⟩
        have hb := inv.stBounds r' p'
        simp only [st', and_self, ↓reduceIte]; omega
      · simp only [st', hsame, ↓reduceIte]; exact inv.stBounds r' p'
    have hW := G.hW
    -- Common trace append identity
    have htr_snoc : ∀ (m : DistState) (p : List Outstanding),
        ({ mem := m, history := s.history ++ [.issued (agent G r pid) h], pending := p,
           pc := Function.update s.pc (agent G r pid) (some (.ready (k [v]))) } : Config (PC G)).trace =
          s.trace ++ [(h.actor, h.event)] := by
      intro m p; simp [Machine.trace, Occurrence.event?]
    -- Case split on the 10 waiting emissions
    rcases hcases with ⟨hst1, hpid0, rfl⟩ | ⟨hst3, hpid0, rfl⟩ | ⟨hst5, rfl⟩ | ⟨hst7, rfl⟩ |
      ⟨idx, hidx, hstPut, rfl⟩ | ⟨hst9, rfl⟩ | ⟨hst11, rfl⟩ | ⟨idx, hidx, hstWait, rfl⟩ |
      ⟨hst13, rfl⟩ | ⟨hst15, rfl⟩
    · -- 1. barAllArrive (st = 1 -> 2, pid = cta0 G)
      subst hpid0
      cases hfire with
      | bump _ _ old _ =>
        have hnoArr : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r (cta0 G)) (barAllArriveEv G r)) := by
          intro i hi; have := (inv.barAllArrPos r).2 i hi; omega
        have hnoWait : ∀ q (i : Nat), s.history[i]? ≠ some (Occurrence.issued (agent G q (cta0 G)) (barAllWaitEv G q)) := by
          intro q i hi; have := inv.barAllMono q ((inv.barAllWaitPos q).2 i hi) r; omega
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = cta0 G
            · rcases hqp with ⟨rfl, hp⟩; rw [hp] at this; unfold putDoneStage at this; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = cta0 G
            · rcases hqp with ⟨rfl, hp⟩; rw [hp] at h3; unfold putDoneStage at h3; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = cta0 G
              · rcases hqp with ⟨rfl, hp⟩; simp only [st', hp, and_self, ↓reduceIte, hst1]; unfold putDoneStage; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hq : q = r <;> (simp [st', hq, hst1] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hq' : q' = r <;> (simp [st', hq', hst1]; try omega)
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = cta0 G <;> (simp [st', hqp, hst1] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = cta0 G
            · rcases hqp' with ⟨rfl, rfl⟩; omega
            · simp [st', hqp', h6]
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = cta0 G
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst1] at hw; unfold waitDoneStage at hw; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [barAllArriveEv, Event.bump?, ↓reduceIte, SignalOp.apply]
            have hcongr : (List.finRange G.W).countP (fun q => decide (2 ≤ st' q (cta0 G))) =
                (List.finRange G.W).countP (fun q => if q = r then true else decide (2 ≤ st q (cta0 G))) :=
              List.countP_congr (fun q _ => by by_cases hq : q = r <;> simp [st', hq, hst1])
            rw [hcongr, countP_nodup_flip_true (List.nodup_finRange G.W) _ (List.mem_finRange r) (by simp [hst1])]
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [barAllArriveEv, Event.bump?, barAllCounter, gridBarCounter,
              Counter.rendezvous.injEq, Nat.zero_ne_add_one, ↓reduceIte]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = cta0 G <;> simp [st', hqp, hst1])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [barAllArriveEv, Event.bump?, barAllCounter, preWaitPhaseCounter,
              reduceCtorEq, ↓reduceIte]
            by_cases hqp : q = r ∧ p = cta0 G
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst1]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [barAllArriveEv, Event.bump?, barAllCounter, postWaitPhaseCounter,
              reduceCtorEq, ↓reduceIte]
            by_cases hqp : q = r ∧ p = cta0 G
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst1]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by
              by_cases hd : d' = r <;> simp [st', hd, hst1]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = cta0 G
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hst1, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl⟩)))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hq : q = r <;> simp [st', hq, hst1]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            constructor
            · intro h2
              by_cases hq : q = r
              · subst hq; exact ⟨s.history.length, getElem?_snoc_eq⟩
              · simp only [st', hq, false_and, ↓reduceIte] at h2
                obtain ⟨i, hi⟩ := (inv.barAllArrPos q).1 h2; exact ⟨i, snoc_lift hi⟩
            · intro i hi
              rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · have h2 := (inv.barAllArrPos q).2 i hi'
                by_cases hq : q = r <;> simp [st', hq, hst1, h2]
              · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, _⟩ := agent_inj heq.1; simp [st', hst1]
          barAllArrUnique := fun q i j hi hj => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
              rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
            · exact inv.barAllArrUnique q i j hi' hj'
            · simp only [Occurrence.issued.injEq] at h2; obtain ⟨rfl, _⟩ := agent_inj h2.1; exact (hnoArr i hi').elim
            · simp only [Occurrence.issued.injEq] at h1; obtain ⟨rfl, _⟩ := agent_inj h1.1; exact (hnoArr j hj').elim
            · rfl
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hq : q = r <;> simp [st', hq, hst1]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, barAllWaitEv])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, barAllWaitEv])).2
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = cta0 G <;> simp [st', hqp, hst1]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, gridArriveEv, barAllCounter, gridBarCounter])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, gridArriveEv, barAllCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, gridArriveEv, barAllCounter, gridBarCounter])).2
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = cta0 G <;> simp [st', hqp, hst1]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, gridWaitEv])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, gridWaitEv])).2
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = cta0 G
              · rcases hqp with ⟨rfl, hp'⟩; simp only [st', hp', and_self, ↓reduceIte, hst1]; unfold putDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = cta0 G
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst1]; unfold waitDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, waitSigEv])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = cta0 G
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst1]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj => by
            obtain ⟨hlti, hi'⟩ := snoc_eq_some_of_ne hi (by simp)
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · exact inv.ordResetBarArr q i j hi' hj'
            · exact hlti
          ordBarArrBarWait := fun q₁ q₂ i j hi hj => by
            obtain ⟨_, hj'⟩ := snoc_eq_some_of_ne hj (by simp [barAllArriveEv, barAllWaitEv])
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
            · exact inv.ordBarArrBarWait q₁ q₂ i j hi' hj'
            · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, _⟩ := agent_inj heq.1
              exact (hnoWait q₁ j hj').elim
          ordBarWaitGridArr := fun q i j hi hj =>
            inv.ordBarWaitGridArr q i j (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, gridArriveEv, barAllCounter, gridBarCounter])).2
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
            inv.ordGridArrGridWait q p₁ p₂ i j
              (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, gridArriveEv, barAllCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, gridWaitEv])).2
          ordGridWaitPut := fun s' d' i j hi hj =>
            inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, putEv])).2
          ordGridWaitWaitSig := fun d p s' i j hi hj =>
            inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, waitSigEv])).2
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, waitSigEv])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, waitSigEv])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = cta0 G
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst1]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, preWaitArriveEv, barAllCounter, preWaitPhaseCounter])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, preWaitArriveEv, barAllCounter, preWaitPhaseCounter])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, preWaitArriveEv, barAllCounter, preWaitPhaseCounter])).2
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = cta0 G
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst1]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, postWaitArriveEv, barAllCounter, postWaitPhaseCounter])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [barAllArriveEv, postWaitArriveEv, barAllCounter, postWaitPhaseCounter])).2
              (snoc_eq_some_of_ne hj (by simp [barAllArriveEv, postWaitArriveEv, barAllCounter, postWaitPhaseCounter])).2
          rosterDisc := by
            rw [htr_snoc]
            exact rosterDisc_append_arrive inv.rosterDisc (agent G r (cta0 G)) barAllCounter (.shmem .release)
              (barAllRoster G) rfl (barAllRoster_nodup G) rfl
              (List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩) (by rw [inv_arrivals_barAll inv r]; simp [hst1])
        }⟩
    · -- 2. barAllWait (st = 3 -> 4, pid = cta0 G)
      subst hpid0
      cases hfire with
      | wait _ _ _ _ _ old hread henab =>
        have hold : old = Counter.value (launch G nbi w).initialCount s.trace barAllCounter := by
          simpa [Machine.count?, barAllCounter] using hread.symm
        rw [hold, inv.barAllVal] at henab
        have hall2 : ∀ q : Fin G.W, 2 ≤ st q (cta0 G) := fun q =>
          of_decide_eq_true (countP_finRange_eq_all _ henab q)
        have hnoBW : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r (cta0 G)) (barAllWaitEv G r)) := by
          intro i hi; have := (inv.barAllWaitPos r).2 i hi; omega
        have hnoGA : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r (cta0 G)) (gridArriveEv G r (cta0 G))) := by
          intro i hi; have := (inv.gridArrPos r (cta0 G)).2 i hi; omega
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = cta0 G
            · rcases hqp with ⟨rfl, hp⟩; rw [hp] at this; unfold putDoneStage at this; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = cta0 G
            · rcases hqp with ⟨rfl, hp⟩; rw [hp] at h3; unfold putDoneStage at h3; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = cta0 G
              · rcases hqp with ⟨rfl, hp⟩; simp only [st', hp, and_self, ↓reduceIte, hst3]; unfold putDoneStage; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h2 : 2 ≤ st q' (cta0 G) := hall2 q'
            by_cases hq' : q' = r <;> simp [st', hq', hst3, h2]
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = cta0 G <;> (simp [st', hqp, hst3] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = cta0 G
            · rcases hqp' with ⟨rfl, rfl⟩; omega
            · simp [st', hqp', h6]
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = cta0 G
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst3] at hw; unfold waitDoneStage at hw; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [barAllWaitEv, Event.bump?]
            exact List.countP_congr (fun q _ => by by_cases hq : q = r <;> simp [st', hq, hst3])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [barAllWaitEv, Event.bump?]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = cta0 G <;> simp [st', hqp, hst3])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [barAllWaitEv, Event.bump?]
            by_cases hqp : q = r ∧ p = cta0 G
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst3]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [barAllWaitEv, Event.bump?]
            by_cases hqp : q = r ∧ p = cta0 G
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst3]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hd : d' = r <;> simp [st', hd, hst3]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = cta0 G
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hst3, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact or2_inr (or2_inr (Or.inl ⟨r, rfl⟩))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hq : q = r <;> simp [st', hq, hst3]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hq : q = r <;> simp [st', hq, hst3]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, barAllArriveEv])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, barAllArriveEv])).2
          barAllWaitPos := fun q => by
            constructor
            · intro h4
              by_cases hq : q = r
              · subst hq; exact ⟨s.history.length, getElem?_snoc_eq⟩
              · simp only [st', hq, false_and, ↓reduceIte] at h4
                obtain ⟨i, hi⟩ := (inv.barAllWaitPos q).1 h4; exact ⟨i, snoc_lift hi⟩
            · intro i hi
              rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · have h4 := (inv.barAllWaitPos q).2 i hi'
                by_cases hq : q = r <;> simp [st', hq, hst3, h4]
              · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, _⟩ := agent_inj heq.1; simp [st', hst3]
          barAllWaitUnique := fun q i j hi hj => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
              rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
            · exact inv.barAllWaitUnique q i j hi' hj'
            · simp only [Occurrence.issued.injEq] at h2; obtain ⟨rfl, _⟩ := agent_inj h2.1; exact (hnoBW i hi').elim
            · simp only [Occurrence.issued.injEq] at h1; obtain ⟨rfl, _⟩ := agent_inj h1.1; exact (hnoBW j hj').elim
            · rfl
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = cta0 G <;> simp [st', hqp, hst3]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, gridArriveEv])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, gridArriveEv])).2
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = cta0 G <;> simp [st', hqp, hst3]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, gridWaitEv, barAllCounter, gridBarCounter])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, gridWaitEv, barAllCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, gridWaitEv, barAllCounter, gridBarCounter])).2
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = cta0 G
              · rcases hqp with ⟨rfl, hp'⟩; simp only [st', hp', and_self, ↓reduceIte, hst3]; unfold putDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = cta0 G
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst3]; unfold waitDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, waitSigEv, barAllCounter])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = cta0 G
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst3]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, barAllArriveEv])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj => by
            obtain ⟨hlti, hi'⟩ := snoc_eq_some_of_ne hi (by simp [barAllWaitEv, barAllArriveEv])
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · exact inv.ordBarArrBarWait q₁ q₂ i j hi' hj'
            · exact hlti
          ordBarWaitGridArr := fun q i j hi hj => by
            obtain ⟨_, hj'⟩ := snoc_eq_some_of_ne hj (by simp [barAllWaitEv, gridArriveEv])
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
            · exact inv.ordBarWaitGridArr q i j hi' hj'
            · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, _⟩ := agent_inj heq.1
              exact (hnoGA j hj').elim
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
            inv.ordGridArrGridWait q p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, gridWaitEv, barAllCounter, gridBarCounter])).2
          ordGridWaitPut := fun s' d' i j hi hj =>
            inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, gridWaitEv, barAllCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, putEv])).2
          ordGridWaitWaitSig := fun d p s' i j hi hj =>
            inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, gridWaitEv, barAllCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, waitSigEv, barAllCounter])).2
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, waitSigEv, barAllCounter])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, waitSigEv, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = cta0 G
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst3]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, preWaitArriveEv])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, preWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, preWaitArriveEv])).2
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = cta0 G
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst3]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, postWaitArriveEv])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [barAllWaitEv, postWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [barAllWaitEv, postWaitArriveEv])).2
          rosterDisc := by
            rw [htr_snoc]
            simpa [barAllRoster_length] using
              rosterDisc_append_wait inv.rosterDisc (agent G r (cta0 G)) barAllCounter (.shmem .acquire)
                (barAllRoster G) rfl (List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩)
                (by rw [inv_arrivals_barAll inv r]; simp [hst3])
        }⟩
    · -- 3. gridArrive (st = 5 -> 6)
      cases hfire with
      | bump _ _ old _ =>
        have hnoGA : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r pid) (gridArriveEv G r pid)) := by
          intro i hi; have := (inv.gridArrPos r pid).2 i hi; omega
        have hnoGW : ∀ p' (i : Nat), s.history[i]? ≠ some (Occurrence.issued (agent G r p') (gridWaitEv G r p')) := by
          intro p' i hi; have := inv.gridBarMono r p' ((inv.gridWaitPos r p').2 i hi) pid; omega
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; rw [hp] at this; unfold putDoneStage at this; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; rw [hp] at h3; unfold putDoneStage at h3; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp⟩; simp only [st', hp, and_self, ↓reduceIte, hst5]; unfold putDoneStage; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hqp : q = r ∧ cta0 G = pid <;> (simp [st', hqp, hst5] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hqp' : q' = r ∧ cta0 G = pid <;> (simp [st', hqp', hst5]; try omega)
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = pid <;> (simp [st', hqp, hst5] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = pid <;> (simp [st', hqp', hst5]; try omega)
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst5] at hw; unfold waitDoneStage at hw; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [gridArriveEv, Event.bump?, gridBarCounter, barAllCounter,
              Counter.rendezvous.injEq, Nat.add_one_ne_zero, ↓reduceIte]
            exact List.countP_congr (fun q _ => by by_cases hqp : q = r ∧ cta0 G = pid <;> simp [st', hqp, hst5])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [gridArriveEv, Event.bump?, gridBarCounter, Counter.rendezvous.injEq,
              Nat.add_right_cancel_iff, Fin.val_inj]
            by_cases hq : q = r
            · subst hq
              simp only [↓reduceIte, SignalOp.apply]
              have hcongr : (List.finRange G.numCtas).countP (fun p => decide (6 ≤ st' q p)) =
                  (List.finRange G.numCtas).countP (fun p => if p = pid then true else decide (6 ≤ st q p)) :=
                List.countP_congr (fun p _ => by by_cases hp : p = pid <;> simp [st', hp, hst5])
              rw [hcongr, countP_nodup_flip_true (List.nodup_finRange G.numCtas) _ (List.mem_finRange pid) (by simp [hst5])]
            · have hne : r ≠ q := Ne.symm hq
              simp only [hne, ↓reduceIte]
              exact List.countP_congr (fun p _ => by simp [st', hq])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [gridArriveEv, Event.bump?, gridBarCounter, preWaitPhaseCounter,
              reduceCtorEq, ↓reduceIte]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst5]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [gridArriveEv, Event.bump?, gridBarCounter, postWaitPhaseCounter,
              reduceCtorEq, ↓reduceIte]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst5]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hqp : d' = r ∧ cta0 G = pid <;> simp [st', hqp, hst5]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = pid
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hst5, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, rfl⟩)))))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> simp [st', hqp, hst5]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> simp [st', hqp, hst5]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [gridArriveEv, barAllArriveEv, gridBarCounter, barAllCounter])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j
              (snoc_eq_some_of_ne hi (by simp [gridArriveEv, barAllArriveEv, gridBarCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, barAllArriveEv, gridBarCounter, barAllCounter])).2
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> simp [st', hqp, hst5]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [gridArriveEv, barAllWaitEv])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j (snoc_eq_some_of_ne hi (by simp [gridArriveEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, barAllWaitEv])).2
          gridArrPos := fun q p => by
            constructor
            · intro h6
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; exact ⟨s.history.length, getElem?_snoc_eq⟩
              · simp only [st', hqp, ↓reduceIte] at h6
                obtain ⟨i, hi⟩ := (inv.gridArrPos q p).1 h6; exact ⟨i, snoc_lift hi⟩
            · intro i hi
              rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · have h6 := (inv.gridArrPos q p).2 i hi'
                by_cases hqp : q = r ∧ p = pid <;> simp [st', hqp, hst5, h6]
              · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, rfl⟩ := agent_inj heq.1; simp [st', hst5]
          gridArrUnique := fun q p i j hi hj => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
              rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
            · exact inv.gridArrUnique q p i j hi' hj'
            · simp only [Occurrence.issued.injEq] at h2; obtain ⟨rfl, rfl⟩ := agent_inj h2.1; exact (hnoGA i hi').elim
            · simp only [Occurrence.issued.injEq] at h1; obtain ⟨rfl, rfl⟩ := agent_inj h1.1; exact (hnoGA j hj').elim
            · rfl
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> simp [st', hqp, hst5]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [gridArriveEv, gridWaitEv])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j (snoc_eq_some_of_ne hi (by simp [gridArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, gridWaitEv])).2
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp'⟩; simp only [st', hp', and_self, ↓reduceIte, hst5]; unfold putDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [gridArriveEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [gridArriveEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst5]; unfold waitDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [gridArriveEv, waitSigEv])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst5]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, barAllArriveEv, gridBarCounter, barAllCounter])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
            inv.ordBarArrBarWait q₁ q₂ i j
              (snoc_eq_some_of_ne hi (by simp [gridArriveEv, barAllArriveEv, gridBarCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, barAllWaitEv])).2
          ordBarWaitGridArr := fun q i j hi hj => by
            obtain ⟨hlti, hi'⟩ := snoc_eq_some_of_ne hi (by simp [gridArriveEv, barAllWaitEv])
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · exact inv.ordBarWaitGridArr q i j hi' hj'
            · exact hlti
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj => by
            obtain ⟨_, hj'⟩ := snoc_eq_some_of_ne hj (by simp [gridArriveEv, gridWaitEv])
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
            · exact inv.ordGridArrGridWait q p₁ p₂ i j hi' hj'
            · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, rfl⟩ := agent_inj heq.1
              exact (hnoGW p₂ j hj').elim
          ordGridWaitPut := fun s' d' i j hi hj =>
            inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp [gridArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, putEv])).2
          ordGridWaitWaitSig := fun d p s' i j hi hj =>
            inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp [gridArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, waitSigEv])).2
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, waitSigEv])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [gridArriveEv, waitSigEv])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst5]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [gridArriveEv, preWaitArriveEv, gridBarCounter, preWaitPhaseCounter])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [gridArriveEv, preWaitArriveEv, gridBarCounter, preWaitPhaseCounter])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, preWaitArriveEv, gridBarCounter, preWaitPhaseCounter])).2
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst5]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [gridArriveEv, postWaitArriveEv, gridBarCounter, postWaitPhaseCounter])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [gridArriveEv, postWaitArriveEv, gridBarCounter, postWaitPhaseCounter])).2
              (snoc_eq_some_of_ne hj (by simp [gridArriveEv, postWaitArriveEv, gridBarCounter, postWaitPhaseCounter])).2
          rosterDisc := by
            rw [htr_snoc]
            exact rosterDisc_append_arrive inv.rosterDisc (agent G r pid) (gridBarCounter r) (.atomic .gpu .release)
              (gridBarRoster G r) (by simp [launch, launchRoster, gridBarCounter, r.isLt])
              (gridBarRoster_nodup G r) rfl
              (List.mem_map.mpr ⟨pid, List.mem_finRange pid, rfl⟩)
              (by rw [inv_arrivals_gridBar inv r pid]; simp [hst5])
        }⟩
    · -- 4. gridWait (st = 7 -> 8)
      cases hfire with
      | wait _ _ _ _ _ old hread henab =>
        have hold : old = Counter.value (launch G nbi w).initialCount s.trace (gridBarCounter r) := by
          simpa [Machine.count?, gridBarCounter] using hread.symm
        rw [hold, inv.gridBarVal r] at henab
        have hall6 : ∀ p' : Fin G.numCtas, 6 ≤ st r p' := fun p' =>
          of_decide_eq_true (countP_finRange_eq_all _ henab p')
        have hnoGW : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r pid) (gridWaitEv G r pid)) := by
          intro i hi; have := (inv.gridWaitPos r pid).2 i hi; omega
        have hnoPut : ∀ d' (i : Nat), peerOwner G d' = pid →
            s.history[i]? ≠ some (Occurrence.issued (agent G r pid) (putEv G nbi r pid d')) := by
          intro d' i hp hi; rw [← hp] at hi; have := (inv.putPos r d').2 i hi
          rw [hp] at this; unfold putDoneStage at this; omega
        have hnoWS : ∀ s' (i : Nat),
            s.history[i]? ≠ some (Occurrence.issued (agent G r pid) (waitSigEv G r pid s')) := by
          intro s' i hi; have := (inv.waitSigPos r pid s').2 i hi; unfold waitDoneStage at this; omega
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; rw [hp] at this; unfold putDoneStage at this; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; rw [hp] at h3; unfold putDoneStage at h3; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp⟩; simp only [st', hp, and_self, ↓reduceIte, hst7]; unfold putDoneStage; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hqp : q = r ∧ cta0 G = pid <;> (simp [st', hqp, hst7] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hqp' : q' = r ∧ cta0 G = pid <;> (simp [st', hqp', hst7]; try omega)
          gridBarMono := fun q p h8 p' => by
            by_cases hq : q = r
            · subst hq
              have h6 := hall6 p'
              by_cases hp' : p' = pid <;> simp [st', hp', hst7, h6]
            · simp only [st', hq, false_and, ↓reduceIte] at h8 ⊢
              exact inv.gridBarMono q p h8 p'
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst7] at hw; unfold waitDoneStage at hw; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [gridWaitEv, Event.bump?]
            exact List.countP_congr (fun q _ => by by_cases hqp : q = r ∧ cta0 G = pid <;> simp [st', hqp, hst7])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [gridWaitEv, Event.bump?]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = pid <;> simp [st', hqp, hst7])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [gridWaitEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst7]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [gridWaitEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst7]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hqp : d' = r ∧ cta0 G = pid <;> simp [st', hqp, hst7]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = pid
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hst7, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, rfl⟩))))))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> simp [st', hqp, hst7]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> simp [st', hqp, hst7]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [gridWaitEv, barAllArriveEv])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp [gridWaitEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, barAllArriveEv])).2
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> simp [st', hqp, hst7]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [gridWaitEv, barAllWaitEv, gridBarCounter, barAllCounter])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j
              (snoc_eq_some_of_ne hi (by simp [gridWaitEv, barAllWaitEv, gridBarCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, barAllWaitEv, gridBarCounter, barAllCounter])).2
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> simp [st', hqp, hst7]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [gridWaitEv, gridArriveEv])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [gridWaitEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, gridArriveEv])).2
          gridWaitPos := fun q p => by
            constructor
            · intro h8
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; exact ⟨s.history.length, getElem?_snoc_eq⟩
              · simp only [st', hqp, ↓reduceIte] at h8
                obtain ⟨i, hi⟩ := (inv.gridWaitPos q p).1 h8; exact ⟨i, snoc_lift hi⟩
            · intro i hi
              rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · have h8 := (inv.gridWaitPos q p).2 i hi'
                by_cases hqp : q = r ∧ p = pid <;> simp [st', hqp, hst7, h8]
              · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, rfl⟩ := agent_inj heq.1; simp [st', hst7]
          gridWaitUnique := fun q p i j hi hj => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
              rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
            · exact inv.gridWaitUnique q p i j hi' hj'
            · simp only [Occurrence.issued.injEq] at h2; obtain ⟨rfl, rfl⟩ := agent_inj h2.1; exact (hnoGW i hi').elim
            · simp only [Occurrence.issued.injEq] at h1; obtain ⟨rfl, rfl⟩ := agent_inj h1.1; exact (hnoGW j hj').elim
            · rfl
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp'⟩; simp only [st', hp', and_self, ↓reduceIte, hst7]; unfold putDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [gridWaitEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [gridWaitEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst7]; unfold waitDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [gridWaitEv, waitSigEv, gridBarCounter])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst7]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, barAllArriveEv])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
            inv.ordBarArrBarWait q₁ q₂ i j (snoc_eq_some_of_ne hi (by simp [gridWaitEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, barAllWaitEv, gridBarCounter, barAllCounter])).2
          ordBarWaitGridArr := fun q i j hi hj =>
            inv.ordBarWaitGridArr q i j
              (snoc_eq_some_of_ne hi (by simp [gridWaitEv, barAllWaitEv, gridBarCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, gridArriveEv])).2
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj => by
            obtain ⟨hlti, hi'⟩ := snoc_eq_some_of_ne hi (by simp [gridWaitEv, gridArriveEv])
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · exact inv.ordGridArrGridWait q p₁ p₂ i j hi' hj'
            · exact hlti
          ordGridWaitPut := fun s' d' i j hi hj => by
            obtain ⟨_, hj'⟩ := snoc_eq_some_of_ne hj (by simp [gridWaitEv, putEv])
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
            · exact inv.ordGridWaitPut s' d' i j hi' hj'
            · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, hp⟩ := agent_inj heq.1
              exact (hnoPut d' j hp.symm (by simpa [hp] using hj')).elim
          ordGridWaitWaitSig := fun d p s' i j hi hj => by
            obtain ⟨_, hj'⟩ := snoc_eq_some_of_ne hj (by simp [gridWaitEv, waitSigEv, gridBarCounter])
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
            · exact inv.ordGridWaitWaitSig d p s' i j hi' hj'
            · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, rfl⟩ := agent_inj heq.1
              exact (hnoWS s' j hj').elim
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, waitSigEv, gridBarCounter])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [gridWaitEv, waitSigEv, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst7]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [gridWaitEv, preWaitArriveEv])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [gridWaitEv, preWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, preWaitArriveEv])).2
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst7]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [gridWaitEv, postWaitArriveEv])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [gridWaitEv, postWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [gridWaitEv, postWaitArriveEv])).2
          rosterDisc := by
            rw [htr_snoc]
            simpa [gridBarRoster_length] using
              rosterDisc_append_wait inv.rosterDisc (agent G r pid) (gridBarCounter r) (.atomic .gpu .acquire)
                (gridBarRoster G r) (by simp [launch, launchRoster, gridBarCounter, r.isLt])
                (List.mem_map.mpr ⟨pid, List.mem_finRange pid, rfl⟩)
                (by rw [inv_arrivals_gridBar inv r pid]; simp [hst7])
        }⟩
    · -- 5. put idx (st = 8 + 2*idx + 1 -> 8 + 2*(idx + 1))
      cases hfire with
      | initiate _ _ _ =>
        set peer : Fin G.W := (putPeers G pid)[idx]'hidx
        have ⟨hownPeer, hposPeer⟩ := peerPos_putPeers_getElem hidx
        have hputDonePeer : putDoneStage G peer = 10 + 2 * idx := by unfold putDoneStage; rw [hposPeer]
        have hdelPeerF : deliv r peer = false := by
          by_contra h
          have ht : deliv r peer = true := by cases hd : deliv r peer <;> simp_all
          have hinit := inv.delivImpliesInit r peer ht
          rw [hownPeer, hputDonePeer] at hinit; omega
        have hnoOldPut : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r pid) (putEv G nbi r pid peer)) := by
          intro i hi; have := (inv.putPos r peer).2 i (by rw [hownPeer]; exact hi)
          rw [hownPeer, hputDonePeer] at this; omega
        have hvalsNew : (if nbi then none else some ((putTransfer G nbi r peer).src.map s.mem.cell)) =
            if nbi then none else some ((List.finRange G.nElems).map (fun e => init.cell (inputAddr G r e))) := by
          cases nbi with
          | true => rfl
          | false =>
            simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq, putTransfer, List.map_map, Function.comp_def]
            exact List.map_congr_left (fun e _ => inv.inputMem r e)
        have hst_put_other : ∀ s' d', ¬ (s' = r ∧ d' = peer) →
            (putDoneStage G d' ≤ st' s' (peerOwner G d') ↔ putDoneStage G d' ≤ st s' (peerOwner G d')) := by
          intro s' d' hne
          by_cases hqp : s' = r ∧ peerOwner G d' = pid
          · rcases hqp with ⟨rfl, hp⟩
            have hposNe : peerPos G d' ≠ idx := by
              intro hpeq
              have h1 := putPeers_getElem_peerPos G d'
              simp only [hp] at h1
              have hlt' := peerPos_lt G d'; simp only [hp] at hlt'
              have h2 : (putPeers G pid)[idx]'hidx = d' := by
                have := h1; subst hpeq; exact this
              exact hne ⟨rfl, h2.symm⟩
            simp only [st', hp, and_self, ↓reduceIte, hstPut]; unfold putDoneStage; omega
          · simp [st', hqp]
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have hne : ¬ (s' = r ∧ d' = peer) := by rintro ⟨rfl, rfl⟩; rw [hdelPeerF] at hd; cases hd
            exact (hst_put_other s' d' hne).mpr (inv.delivImpliesInit s' d' hd)
          pendShape := fun o ho => by
            rcases List.mem_cons.mp ho with rfl | ho'
            · refine ⟨r, peer, by rw [hownPeer], rfl, ?_, hdelPeerF, ?_, hvalsNew⟩
              · rw [hownPeer, hputDonePeer]; simp [st', hstPut]; omega
              · rw [getElem?_snoc_eq, hownPeer]
            · obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho'
              have hne : ¬ (s' = r ∧ d' = peer) := by
                rintro ⟨rfl, rfl⟩; rw [hownPeer, hputDonePeer] at h3; omega
              exact ⟨s', d', h1, h2, (hst_put_other s' d' hne).mpr h3, h4, snoc_lift h5, h6⟩
          pendCount := fun s' d' => by
            by_cases hsd : s' = r ∧ d' = peer
            · rcases hsd with ⟨rfl, rfl⟩
              have hcnt0 := inv.pendCount s' peer
              have hnotinit : ¬ putDoneStage G peer ≤ st s' (peerOwner G peer) := by
                rw [hownPeer, hputDonePeer]; omega
              simp only [hnotinit, false_and, ↓reduceIte] at hcnt0
              have hinit' : putDoneStage G peer ≤ st' s' (peerOwner G peer) := by
                rw [hownPeer, hputDonePeer]; simp [st', hstPut]; omega
              simp only [List.countP_cons, decide_true, hcnt0, hinit', hdelPeerF, and_self, ↓reduceIte]
            · have hneT : putTransfer G nbi r peer ≠ putTransfer G nbi s' d' := fun heq =>
                hsd (by obtain ⟨rfl, rfl⟩ := putTransfer_inj heq; exact ⟨rfl, rfl⟩)
              simp only [List.countP_cons, decide_eq_false hneT, Bool.false_eq_true, ↓reduceIte, Nat.add_zero,
                hst_put_other s' d' hsd]
              exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hqp : q = r ∧ cta0 G = pid <;> (simp [st', hqp, hstPut] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hqp' : q' = r ∧ cta0 G = pid <;> (simp [st', hqp', hstPut]; try omega)
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = pid <;> (simp [st', hqp, hstPut] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = pid <;> (simp [st', hqp', hstPut]; try omega)
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstPut] at hw; unfold waitDoneStage at hw; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [putEv, Event.bump?]
            exact List.countP_congr (fun q _ => by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstPut]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [putEv, Event.bump?]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstPut]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [putEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstPut]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [putEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstPut]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hqp : d' = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstPut]; try omega) | simp [st', hqp]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = pid
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hstPut, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, peer, by rw [hownPeer]⟩)))))))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstPut]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstPut]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [putEv, barAllArriveEv])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp [putEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, barAllArriveEv])).2
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstPut]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [putEv, barAllWaitEv])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j (snoc_eq_some_of_ne hi (by simp [putEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, barAllWaitEv])).2
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstPut]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [putEv, gridArriveEv])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [putEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, gridArriveEv])).2
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstPut]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [putEv, gridWaitEv])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j (snoc_eq_some_of_ne hi (by simp [putEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, gridWaitEv])).2
          putPos := fun s' d' => by
            constructor
            · intro hpd
              by_cases hsd : s' = r ∧ d' = peer
              · rcases hsd with ⟨rfl, rfl⟩
                refine ⟨s.history.length, ?_⟩; rw [getElem?_snoc_eq, hownPeer]
              · obtain ⟨i, hi⟩ := (inv.putPos s' d').1 ((hst_put_other s' d' hsd).mp hpd)
                exact ⟨i, snoc_lift hi⟩
            · intro i hi
              rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · have hpd := (inv.putPos s' d').2 i hi'
                by_cases hsd : s' = r ∧ d' = peer
                · rcases hsd with ⟨rfl, rfl⟩; rw [hownPeer, hputDonePeer]; simp [st', hstPut]; omega
                · exact (hst_put_other s' d' hsd).mpr hpd
              · simp only [Occurrence.issued.injEq, putEv, Emission.mk.injEq, Event.initiate.injEq] at heq
                obtain ⟨rfl, rfl⟩ := putTransfer_inj heq.2.2.1
                rw [hownPeer, hputDonePeer]; simp [st', hstPut]; omega
          putUnique := fun s' d' i j hi hj => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
              rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
            · exact inv.putUnique s' d' i j hi' hj'
            · simp only [Occurrence.issued.injEq, putEv, Emission.mk.injEq, Event.initiate.injEq] at h2
              obtain ⟨rfl, rfl⟩ := putTransfer_inj h2.2.2.1
              exact (hnoOldPut i (by rw [← hownPeer]; exact hi')).elim
            · simp only [Occurrence.issued.injEq, putEv, Emission.mk.injEq, Event.initiate.injEq] at h1
              obtain ⟨rfl, rfl⟩ := putTransfer_inj h1.2.2.1
              exact (hnoOldPut j (by rw [← hownPeer]; exact hj')).elim
            · rfl
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstPut]; unfold waitDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [putEv, waitSigEv])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstPut]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [putEv, barAllArriveEv])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
            inv.ordBarArrBarWait q₁ q₂ i j (snoc_eq_some_of_ne hi (by simp [putEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, barAllWaitEv])).2
          ordBarWaitGridArr := fun q i j hi hj =>
            inv.ordBarWaitGridArr q i j (snoc_eq_some_of_ne hi (by simp [putEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, gridArriveEv])).2
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
            inv.ordGridArrGridWait q p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp [putEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, gridWaitEv])).2
          ordGridWaitPut := fun s' d' i j hi hj => by
            obtain ⟨hlti, hi'⟩ := snoc_eq_some_of_ne hi (by simp [putEv, gridWaitEv])
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · exact inv.ordGridWaitPut s' d' i j hi' hj'
            · exact hlti
          ordGridWaitWaitSig := fun d p s' i j hi hj =>
            inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp [putEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, waitSigEv])).2
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [putEv, waitSigEv])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [putEv, waitSigEv])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstPut]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [putEv, preWaitArriveEv])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [putEv, preWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, preWaitArriveEv])).2
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstPut]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [putEv, postWaitArriveEv])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [putEv, postWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [putEv, postWaitArriveEv])).2
          rosterDisc := by
            rw [htr_snoc]
            exact rosterDisc_append_nonBarrier inv.rosterDisc _ fun c _ =>
              ⟨fun b hb => by simp [putEv, Event.bump?] at hb, fun _ _ _ hw => by cases hw⟩
        }⟩
    · -- 6. preWaitArrive (st = 9 + 2*P -> 10 + 2*P)
      cases hfire with
      | bump _ _ old _ =>
        have hnoPA : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r pid) (preWaitArriveEv G r pid)) := by
          intro i hi; have := (inv.preWaitArrPos r pid).2 i hi; omega
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hst9]; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hst9]; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this
                simp only [st', hp, and_self, ↓reduceIte, hst9]; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hqp : q = r ∧ cta0 G = pid <;> (simp [st', hqp, hst9] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hqp' : q' = r ∧ cta0 G = pid <;> simp [st', hqp', hst9] <;> omega
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = pid <;> (simp [st', hqp, hst9] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = pid <;> simp [st', hqp', hst9] <;> omega
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst9] at hw; unfold waitDoneStage at hw; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [preWaitArriveEv, Event.bump?, preWaitPhaseCounter, barAllCounter,
              reduceCtorEq, ↓reduceIte]
            exact List.countP_congr (fun q _ => by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst9]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [preWaitArriveEv, Event.bump?, preWaitPhaseCounter, gridBarCounter,
              reduceCtorEq, ↓reduceIte]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst9]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [preWaitArriveEv, Event.bump?, preWaitPhaseCounter, Counter.phase.injEq,
              and_true]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩
              simp only [st', and_self, ↓reduceIte, hst9, SignalOp.apply]; split_ifs <;> omega
            · have hne : cta G r pid ≠ cta G q p := fun h => hqp (by obtain ⟨rfl, rfl⟩ := cta_inj h; exact ⟨rfl, rfl⟩)
              simp [hne, st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [preWaitArriveEv, Event.bump?, preWaitPhaseCounter, postWaitPhaseCounter,
              Counter.phase.injEq, Nat.zero_ne_one, and_false, ↓reduceIte]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst9]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hqp : d' = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst9]; try omega) | simp [st', hqp]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = pid
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hst9, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, rfl⟩))))))))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst9]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst9]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, barAllArriveEv, preWaitPhaseCounter, barAllCounter])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j
              (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, barAllArriveEv, preWaitPhaseCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, barAllArriveEv, preWaitPhaseCounter, barAllCounter])).2
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst9]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, barAllWaitEv])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, barAllWaitEv])).2
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst9]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, gridArriveEv, preWaitPhaseCounter, gridBarCounter])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, gridArriveEv, preWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, gridArriveEv, preWaitPhaseCounter, gridBarCounter])).2
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst9]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, gridWaitEv])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, gridWaitEv])).2
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp'⟩; have := putDoneStage_le_preWait G d'; rw [hp'] at this
                simp only [st', hp', and_self, ↓reduceIte, hst9]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst9]; unfold waitDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, waitSigEv])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst9]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, barAllArriveEv, preWaitPhaseCounter, barAllCounter])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
            inv.ordBarArrBarWait q₁ q₂ i j
              (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, barAllArriveEv, preWaitPhaseCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, barAllWaitEv])).2
          ordBarWaitGridArr := fun q i j hi hj =>
            inv.ordBarWaitGridArr q i j (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, gridArriveEv, preWaitPhaseCounter, gridBarCounter])).2
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
            inv.ordGridArrGridWait q p₁ p₂ i j
              (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, gridArriveEv, preWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, gridWaitEv])).2
          ordGridWaitPut := fun s' d' i j hi hj =>
            inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, putEv])).2
          ordGridWaitWaitSig := fun d p s' i j hi hj =>
            inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, waitSigEv])).2
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, waitSigEv])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, waitSigEv])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            constructor
            · intro h10
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; exact ⟨s.history.length, getElem?_snoc_eq⟩
              · simp only [st', hqp, ↓reduceIte] at h10
                obtain ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 h10; exact ⟨i, snoc_lift hi⟩
            · intro i hi
              rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · have h10 := (inv.preWaitArrPos q p).2 i hi'
                by_cases hqp : q = r ∧ p = pid
                · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst9]; omega
                · simp [st', hqp, h10]
              · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, rfl⟩ := agent_inj heq.1; simp only [st', and_self, ↓reduceIte, hst9]; omega
          preWaitArrUnique := fun q p i j hi hj => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
              rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
            · exact inv.preWaitArrUnique q p i j hi' hj'
            · simp only [Occurrence.issued.injEq] at h2; obtain ⟨rfl, rfl⟩ := agent_inj h2.1; exact (hnoPA i hi').elim
            · simp only [Occurrence.issued.injEq] at h1; obtain ⟨rfl, rfl⟩ := agent_inj h1.1; exact (hnoPA j hj').elim
            · rfl
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst9]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, postWaitArriveEv, preWaitPhaseCounter, postWaitPhaseCounter])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [preWaitArriveEv, postWaitArriveEv, preWaitPhaseCounter, postWaitPhaseCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitArriveEv, postWaitArriveEv, preWaitPhaseCounter, postWaitPhaseCounter])).2
          rosterDisc := by
            rw [htr_snoc]
            exact rosterDisc_append_arrive inv.rosterDisc (agent G r pid) (preWaitPhaseCounter G r pid)
              (.atomic .cta .release) [agent G r pid]
              (by simp [launch, launchRoster, preWaitPhaseCounter, cta, r.isLt, pid.isLt])
              (List.nodup_singleton _) rfl (List.mem_singleton_self _)
              (by rw [inv_arrivals_preWait inv r pid]; simp [hst9])
        }⟩
    · -- 7. preWaitWait (st = 11 + 2*P -> 12 + 2*P)
      cases hfire with
      | wait _ _ _ _ _ old hread henab =>
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hst11]; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hst11]; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this
                simp only [st', hp, and_self, ↓reduceIte, hst11]; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hqp : q = r ∧ cta0 G = pid <;> (simp [st', hqp, hst11] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hqp' : q' = r ∧ cta0 G = pid <;> simp [st', hqp', hst11] <;> omega
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = pid <;> (simp [st', hqp, hst11] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = pid <;> simp [st', hqp', hst11] <;> omega
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst11] at hw; unfold waitDoneStage at hw; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [preWaitWaitEv, Event.bump?]
            exact List.countP_congr (fun q _ => by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst11]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [preWaitWaitEv, Event.bump?]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst11]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [preWaitWaitEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst11]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [preWaitWaitEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst11]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hqp : d' = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst11]; try omega) | simp [st', hqp]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = pid
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hst11, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, rfl⟩)))))))))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst11]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst11]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, barAllArriveEv])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, barAllArriveEv])).2
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst11]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, barAllWaitEv, preWaitPhaseCounter, barAllCounter])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j
              (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, barAllWaitEv, preWaitPhaseCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, barAllWaitEv, preWaitPhaseCounter, barAllCounter])).2
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst11]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, gridArriveEv])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, gridArriveEv])).2
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst11]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, gridWaitEv, preWaitPhaseCounter, gridBarCounter])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, gridWaitEv, preWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, gridWaitEv, preWaitPhaseCounter, gridBarCounter])).2
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp'⟩; have := putDoneStage_le_preWait G d'; rw [hp'] at this
                simp only [st', hp', and_self, ↓reduceIte, hst11]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst11]; unfold waitDoneStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, waitSigEv, preWaitPhaseCounter])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst11]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, barAllArriveEv])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
            inv.ordBarArrBarWait q₁ q₂ i j (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, barAllWaitEv, preWaitPhaseCounter, barAllCounter])).2
          ordBarWaitGridArr := fun q i j hi hj =>
            inv.ordBarWaitGridArr q i j
              (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, barAllWaitEv, preWaitPhaseCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, gridArriveEv])).2
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
            inv.ordGridArrGridWait q p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, gridWaitEv, preWaitPhaseCounter, gridBarCounter])).2
          ordGridWaitPut := fun s' d' i j hi hj =>
            inv.ordGridWaitPut s' d' i j
              (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, gridWaitEv, preWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, putEv])).2
          ordGridWaitWaitSig := fun d p s' i j hi hj =>
            inv.ordGridWaitWaitSig d p s' i j
              (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, gridWaitEv, preWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, waitSigEv, preWaitPhaseCounter])).2
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, waitSigEv, preWaitPhaseCounter])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, waitSigEv, preWaitPhaseCounter])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst11]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, preWaitArriveEv])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, preWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, preWaitArriveEv])).2
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst11]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, postWaitArriveEv])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [preWaitWaitEv, postWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [preWaitWaitEv, postWaitArriveEv])).2
          rosterDisc := by
            rw [htr_snoc]
            simpa using rosterDisc_append_wait inv.rosterDisc (agent G r pid) (preWaitPhaseCounter G r pid)
              (.atomic .cta .acquire) [agent G r pid]
              (by simp [launch, launchRoster, preWaitPhaseCounter, cta, r.isLt, pid.isLt])
              (List.mem_singleton_self _)
              (by rw [inv_arrivals_preWait inv r pid]; simp [hst11])
        }⟩
    · -- 8. waitSig idx (st = 12 + 2*P + 2*idx + 1 -> 14 + 2*P + 2*idx)
      cases hfire with
      | wait _ _ _ _ _ old hread henab =>
        set src : Fin G.W := ⟨idx, hidx⟩
        have h1r : 1 ≤ st r (cta0 G) := by
          have h6 := inv.gridBarMono r pid (by omega) (cta0 G); omega
        have hdelTrue : deliv src r = true := by
          simp only [Machine.count?] at hread
          rw [inv.symmSigMem r src] at hread
          cases hd : deliv src r with
          | true => rfl
          | false =>
            simp only [hd, Bool.false_eq_true, ↓reduceIte, h1r, MemCell.readAs_of_same, Option.some.injEq] at hread
            change 0 = old at hread
            change old = 1 at henab; omega
        have hnoRed : ∀ hne : (∃ e : Fin G.nElems, G.ownerCta e = pid), ∀ i : Nat,
            s.history[i]? ≠ some (Occurrence.segment (agent G r pid) (reduceReadSet G r pid)
            {p | isOwnedOutCell G r pid p = true}) := by
          intro hne i hi; have := (inv.reducePos r pid hne).2 i hi; unfold maxStage at this; omega
        have hwait_other : ∀ d p s', ¬ (d = r ∧ p = pid ∧ s' = src) →
            (waitDoneStage G p s' ≤ st' d p ↔ waitDoneStage G p s' ≤ st d p) := by
          intro d p s' hne
          by_cases hqp : d = r ∧ p = pid
          · rcases hqp with ⟨rfl, rfl⟩
            have hns : s'.val ≠ idx := fun h => hne ⟨rfl, rfl, Fin.ext h⟩
            simp only [st', and_self, ↓reduceIte, hstWait]; unfold waitDoneStage; omega
          · simp [st', hqp]
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hstWait]; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hstWait]; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this
                simp only [st', hp, and_self, ↓reduceIte, hstWait]; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hqp : q = r ∧ cta0 G = pid <;> (simp [st', hqp, hstWait] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hqp' : q' = r ∧ cta0 G = pid <;> (simp [st', hqp', hstWait]; try omega)
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = pid <;> (simp [st', hqp, hstWait] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = pid <;> (simp [st', hqp', hstWait]; try omega)
          waitSigMono := fun d s' p hw => by
            by_cases hsame : d = r ∧ p = pid ∧ s' = src
            · rcases hsame with ⟨rfl, rfl, rfl⟩; exact hdelTrue
            · exact inv.waitSigMono d s' p ((hwait_other d p s' hsame).mp hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [waitSigEv, Event.bump?]
            exact List.countP_congr (fun q _ => by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstWait]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [waitSigEv, Event.bump?]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstWait]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [waitSigEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstWait]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [waitSigEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstWait]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hqp : d' = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstWait]; try omega) | simp [st', hqp]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = pid
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hstWait, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, src, pid, rfl⟩))))))))))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstWait]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstWait]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [waitSigEv, barAllArriveEv])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, barAllArriveEv])).2
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstWait]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [waitSigEv, barAllWaitEv, barAllCounter])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j
              (snoc_eq_some_of_ne hi (by simp [waitSigEv, barAllWaitEv, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, barAllWaitEv, barAllCounter])).2
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstWait]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [waitSigEv, gridArriveEv])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, gridArriveEv])).2
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hstWait]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [waitSigEv, gridWaitEv, gridBarCounter])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [waitSigEv, gridWaitEv, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, gridWaitEv, gridBarCounter])).2
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp'⟩; have := putDoneStage_le_preWait G d'; rw [hp'] at this
                simp only [st', hp', and_self, ↓reduceIte, hstWait]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [waitSigEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            constructor
            · intro hwd
              by_cases hsame : d = r ∧ p = pid ∧ s' = src
              · rcases hsame with ⟨rfl, rfl, rfl⟩; exact ⟨s.history.length, getElem?_snoc_eq⟩
              · obtain ⟨i, hi⟩ := (inv.waitSigPos d p s').1 ((hwait_other d p s' hsame).mp hwd)
                exact ⟨i, snoc_lift hi⟩
            · intro i hi
              rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · have hwd := (inv.waitSigPos d p s').2 i hi'
                by_cases hsame : d = r ∧ p = pid ∧ s' = src
                · rcases hsame with ⟨rfl, rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstWait, src]; unfold waitDoneStage; dsimp only; omega
                · exact (hwait_other d p s' hsame).mpr hwd
              · simp only [Occurrence.issued.injEq, waitSigEv, Emission.mk.injEq, Event.wait.injEq, Counter.word.injEq] at heq
                obtain ⟨rfl, rfl⟩ := agent_inj heq.1
                obtain ⟨_, hsrc⟩ := symmSigAddr_inj heq.2.2.1.1
                subst hsrc
                simp only [st', and_self, ↓reduceIte, hstWait, src]; unfold waitDoneStage; dsimp only; omega
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstWait]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, barAllArriveEv])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
            inv.ordBarArrBarWait q₁ q₂ i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, barAllWaitEv, barAllCounter])).2
          ordBarWaitGridArr := fun q i j hi hj =>
            inv.ordBarWaitGridArr q i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, barAllWaitEv, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, gridArriveEv])).2
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
            inv.ordGridArrGridWait q p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, gridWaitEv, gridBarCounter])).2
          ordGridWaitPut := fun s' d' i j hi hj =>
            inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, gridWaitEv, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, putEv])).2
          ordGridWaitWaitSig := fun d p s' i j hi hj => by
            obtain ⟨hlti, hi'⟩ := snoc_eq_some_of_ne hi (by simp [waitSigEv, gridWaitEv, gridBarCounter])
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · exact inv.ordGridWaitWaitSig d p s' i j hi' hj'
            · exact hlti
          ordDelivWaitSig := fun d p s' i j st0 hi hj => by
            obtain ⟨hlti, hi'⟩ := snoc_eq_some_of_ne hi (by simp)
            rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · exact inv.ordDelivWaitSig d p s' i j st0 hi' hj'
            · exact hlti
          ordWaitSigReduce := fun d p s' i j hne hi hj => by
            obtain ⟨_, hj'⟩ := snoc_eq_some_of_ne hj (by simp)
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, heq⟩
            · exact inv.ordWaitSigReduce d p s' i j hne hi' hj'
            · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, rfl⟩ := agent_inj heq.1
              exact (hnoRed hne j hj').elim
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstWait]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [waitSigEv, preWaitArriveEv])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, preWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, preWaitArriveEv])).2
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hstWait]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [waitSigEv, postWaitArriveEv])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [waitSigEv, postWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [waitSigEv, postWaitArriveEv])).2
          rosterDisc := by
            rw [htr_snoc]
            exact rosterDisc_append_nonBarrier inv.rosterDisc _ fun c hc =>
              ⟨fun b hb => by simp [waitSigEv, Event.bump?] at hb,
               fun _ _ _ hw => by cases hw; cases hc⟩
        }⟩
    · -- 9. postWaitArrive (st = 13 + 2*P + 2*W -> 14 + 2*P + 2*W)
      cases hfire with
      | bump _ _ old _ =>
        have hnoPA : ∀ i : Nat, s.history[i]? ≠ some (Occurrence.issued (agent G r pid) (postWaitArriveEv G r pid)) := by
          intro i hi; have := (inv.postWaitArrPos r pid).2 i hi; omega
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hst13]; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hst13]; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this
                simp only [st', hp, and_self, ↓reduceIte, hst13]; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hqp : q = r ∧ cta0 G = pid <;> (simp [st', hqp, hst13] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hqp' : q' = r ∧ cta0 G = pid <;> simp [st', hqp', hst13] <;> omega
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = pid <;> (simp [st', hqp, hst13] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = pid <;> simp [st', hqp', hst13] <;> omega
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; have := waitDoneStage_le_postWait G p s'; simp only [st', and_self, ↓reduceIte, hst13] at hw ⊢; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [postWaitArriveEv, Event.bump?, postWaitPhaseCounter, barAllCounter,
              reduceCtorEq, ↓reduceIte]
            exact List.countP_congr (fun q _ => by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst13]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [postWaitArriveEv, Event.bump?, postWaitPhaseCounter, gridBarCounter,
              reduceCtorEq, ↓reduceIte]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst13]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [postWaitArriveEv, Event.bump?, postWaitPhaseCounter, preWaitPhaseCounter,
              Counter.phase.injEq, Nat.one_ne_zero, and_false, ↓reduceIte]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst13]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [postWaitArriveEv, Event.bump?, postWaitPhaseCounter, Counter.phase.injEq,
              and_true]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst13, SignalOp.apply]; split_ifs <;> omega
            · have hne : cta G r pid ≠ cta G q p := fun h => hqp (by obtain ⟨rfl, rfl⟩ := cta_inj h; exact ⟨rfl, rfl⟩)
              simp [hne, st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hqp : d' = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst13]; try omega) | simp [st', hqp]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = pid
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hst13, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, rfl⟩)))))))))))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst13]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst13]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, barAllArriveEv, postWaitPhaseCounter, barAllCounter])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j
              (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, barAllArriveEv, postWaitPhaseCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, barAllArriveEv, postWaitPhaseCounter, barAllCounter])).2
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst13]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, barAllWaitEv])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, barAllWaitEv])).2
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst13]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, gridArriveEv, postWaitPhaseCounter, gridBarCounter])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, gridArriveEv, postWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, gridArriveEv, postWaitPhaseCounter, gridBarCounter])).2
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst13]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, gridWaitEv])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, gridWaitEv])).2
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp'⟩; have := putDoneStage_le_preWait G d'; rw [hp'] at this
                simp only [st', hp', and_self, ↓reduceIte, hst13]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; have := waitDoneStage_le_postWait G p s'
                simp only [st', and_self, ↓reduceIte, hst13]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, waitSigEv])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst13]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, barAllArriveEv, postWaitPhaseCounter, barAllCounter])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
            inv.ordBarArrBarWait q₁ q₂ i j
              (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, barAllArriveEv, postWaitPhaseCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, barAllWaitEv])).2
          ordBarWaitGridArr := fun q i j hi hj =>
            inv.ordBarWaitGridArr q i j (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, barAllWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, gridArriveEv, postWaitPhaseCounter, gridBarCounter])).2
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
            inv.ordGridArrGridWait q p₁ p₂ i j
              (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, gridArriveEv, postWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, gridWaitEv])).2
          ordGridWaitPut := fun s' d' i j hi hj =>
            inv.ordGridWaitPut s' d' i j (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, putEv])).2
          ordGridWaitWaitSig := fun d p s' i j hi hj =>
            inv.ordGridWaitWaitSig d p s' i j (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, gridWaitEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, waitSigEv])).2
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, waitSigEv])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, waitSigEv])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst13]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, preWaitArriveEv, postWaitPhaseCounter, preWaitPhaseCounter])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [postWaitArriveEv, preWaitArriveEv, postWaitPhaseCounter, preWaitPhaseCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitArriveEv, preWaitArriveEv, postWaitPhaseCounter, preWaitPhaseCounter])).2
          postWaitArrPos := fun q p => by
            constructor
            · intro h14
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; exact ⟨s.history.length, getElem?_snoc_eq⟩
              · simp only [st', hqp, ↓reduceIte] at h14
                obtain ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 h14; exact ⟨i, snoc_lift hi⟩
            · intro i hi
              rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, heq⟩
              · have h14 := (inv.postWaitArrPos q p).2 i hi'
                by_cases hqp : q = r ∧ p = pid
                · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst13]; omega
                · simp [st', hqp, h14]
              · simp only [Occurrence.issued.injEq] at heq; obtain ⟨rfl, rfl⟩ := agent_inj heq.1; simp only [st', and_self, ↓reduceIte, hst13]; omega
          postWaitArrUnique := fun q p i j hi hj => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨rfl, h1⟩ <;>
              rcases snoc_eq_some_iff hj with ⟨_, hj'⟩ | ⟨rfl, h2⟩
            · exact inv.postWaitArrUnique q p i j hi' hj'
            · simp only [Occurrence.issued.injEq] at h2; obtain ⟨rfl, rfl⟩ := agent_inj h2.1; exact (hnoPA i hi').elim
            · simp only [Occurrence.issued.injEq] at h1; obtain ⟨rfl, rfl⟩ := agent_inj h1.1; exact (hnoPA j hj').elim
            · rfl
          rosterDisc := by
            rw [htr_snoc]
            exact rosterDisc_append_arrive inv.rosterDisc (agent G r pid) (postWaitPhaseCounter G r pid)
              (.atomic .cta .release) [agent G r pid]
              (by simp [launch, launchRoster, postWaitPhaseCounter, cta, r.isLt, pid.isLt])
              (List.nodup_singleton _) rfl (List.mem_singleton_self _)
              (by rw [inv_arrivals_postWait inv r pid]; simp [hst13])
        }⟩
    · -- 10. postWaitWait (st = 15 + 2*P + 2*W -> 16 + 2*P + 2*W)
      cases hfire with
      | wait _ _ _ _ _ old hread henab =>
        refine ⟨st', deliv, {
          stBounds := hstBounds, pcActive := hpcActive, pcInactive := hpcInactive
          delivImpliesInit := fun s' d' hd => by
            have := inv.delivImpliesInit s' d' hd
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hst15]; omega
            · simpa [st', hqp] using this
          pendShape := fun o ho => by
            obtain ⟨s', d', h1, h2, h3, h4, h5, h6⟩ := inv.pendShape o ho
            refine ⟨s', d', h1, h2, ?_, h4, snoc_lift h5, h6⟩
            by_cases hqp : s' = r ∧ peerOwner G d' = pid
            · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this; simp [st', hp, hst15]; omega
            · simpa [st', hqp] using h3
          pendCount := fun s' d' => by
            have heq : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp⟩; have := putDoneStage_le_preWait G d'; rw [hp] at this
                simp only [st', hp, and_self, ↓reduceIte, hst15]; omega
              · simp [st', hqp]
            simp only [heq]; exact inv.pendCount s' d'
          barAllMono := fun q h4 q' => by
            have h4' : 4 ≤ st q (cta0 G) := by by_cases hqp : q = r ∧ cta0 G = pid <;> (simp [st', hqp, hst15] at h4 ⊢; try omega)
            have h2 := inv.barAllMono q h4' q'
            by_cases hqp' : q' = r ∧ cta0 G = pid <;> simp [st', hqp', hst15] <;> omega
          gridBarMono := fun q p h8 p' => by
            have h8' : 8 ≤ st q p := by by_cases hqp : q = r ∧ p = pid <;> (simp [st', hqp, hst15] at h8 ⊢; try omega)
            have h6 := inv.gridBarMono q p h8' p'
            by_cases hqp' : q = r ∧ p' = pid <;> simp [st', hqp', hst15] <;> omega
          waitSigMono := fun d s' p hw => inv.waitSigMono d s' p (by
            by_cases hqp : d = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; have := waitDoneStage_le_postWait G p s'; simp only [st', and_self, ↓reduceIte, hst15] at hw ⊢; omega
            · simpa [st', hqp] using hw)
          barAllVal := by
            rw [htr_snoc, counter_value_snoc, inv.barAllVal]; simp only [postWaitWaitEv, Event.bump?]
            exact List.countP_congr (fun q _ => by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst15]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          gridBarVal := fun q => by
            rw [htr_snoc, counter_value_snoc, inv.gridBarVal q]; simp only [postWaitWaitEv, Event.bump?]
            exact List.countP_congr (fun p _ => by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst15]; rw [decide_eq_true (by omega), decide_eq_true (by omega)]) | simp [st', hqp])
          preWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.preWaitVal q p]; simp only [postWaitWaitEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst15]; split_ifs <;> omega
            · simp [st', hqp]
          postWaitVal := fun q p => by
            rw [htr_snoc, counter_value_snoc, inv.postWaitVal q p]; simp only [postWaitWaitEv, Event.bump?]
            by_cases hqp : q = r ∧ p = pid
            · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst15]; split_ifs <;> omega
            · simp [st', hqp]
          inputMem := inv.inputMem
          symmSigMem := fun d' q' => by
            have h1 : (1 ≤ st' d' (cta0 G)) ↔ (1 ≤ st d' (cta0 G)) := by by_cases hqp : d' = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst15]; try omega) | simp [st', hqp]
            simpa [h1] using inv.symmSigMem d' q'
          symmBufMem := inv.symmBufMem
          outputMem := fun q e => by
            have hm : (st' q (G.ownerCta e) = maxStage G (G.ownerCta e)) ↔ (st q (G.ownerCta e) = maxStage G (G.ownerCta e)) := by
              by_cases hqp : q = r ∧ G.ownerCta e = pid
              · rcases hqp with ⟨rfl, hp⟩; rw [hp]; simp [st', hst15, maxStage]; omega
              · simp [st', hqp]
            simpa [hm] using inv.outputMem q e
          validHist := fun i oc hi => by
            rcases snoc_eq_some_iff hi with ⟨_, hi'⟩ | ⟨_, rfl⟩
            · exact inv.validHist i oc hi'
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, rfl⟩))))))))))))
          resetPos := fun q => by
            have h1 : (1 ≤ st' q (cta0 G)) ↔ (1 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst15]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.resetPos q).1 (h1.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h1.mpr ((inv.resetPos q).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          resetUnique := fun q i j hi hj =>
            inv.resetUnique q i j (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          barAllArrPos := fun q => by
            have h2 : (2 ≤ st' q (cta0 G)) ↔ (2 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst15]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllArrPos q).1 (h2.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h2.mpr ((inv.barAllArrPos q).2 i (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, barAllArriveEv])).2)⟩
          barAllArrUnique := fun q i j hi hj =>
            inv.barAllArrUnique q i j (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, barAllArriveEv])).2
          barAllWaitPos := fun q => by
            have h4 : (4 ≤ st' q (cta0 G)) ↔ (4 ≤ st q (cta0 G)) := by by_cases hqp : q = r ∧ cta0 G = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst15]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.barAllWaitPos q).1 (h4.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h4.mpr ((inv.barAllWaitPos q).2 i (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, barAllWaitEv, postWaitPhaseCounter, barAllCounter])).2)⟩
          barAllWaitUnique := fun q i j hi hj =>
            inv.barAllWaitUnique q i j
              (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, barAllWaitEv, postWaitPhaseCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, barAllWaitEv, postWaitPhaseCounter, barAllCounter])).2
          gridArrPos := fun q p => by
            have h6 : (6 ≤ st' q p) ↔ (6 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst15]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridArrPos q p).1 (h6.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h6.mpr ((inv.gridArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, gridArriveEv])).2)⟩
          gridArrUnique := fun q p i j hi hj =>
            inv.gridArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, gridArriveEv])).2
          gridWaitPos := fun q p => by
            have h8 : (8 ≤ st' q p) ↔ (8 ≤ st q p) := by by_cases hqp : q = r ∧ p = pid <;> first | (rcases hqp with ⟨h1, h2⟩; rw [h1, h2]; simp only [st', and_self, ↓reduceIte, hst15]; try omega) | simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.gridWaitPos q p).1 (h8.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h8.mpr ((inv.gridWaitPos q p).2 i (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, gridWaitEv, postWaitPhaseCounter, gridBarCounter])).2)⟩
          gridWaitUnique := fun q p i j hi hj =>
            inv.gridWaitUnique q p i j
              (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, gridWaitEv, postWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, gridWaitEv, postWaitPhaseCounter, gridBarCounter])).2
          putPos := fun s' d' => by
            have hp : (putDoneStage G d' ≤ st' s' (peerOwner G d')) ↔ (putDoneStage G d' ≤ st s' (peerOwner G d')) := by
              by_cases hqp : s' = r ∧ peerOwner G d' = pid
              · rcases hqp with ⟨rfl, hp'⟩; have := putDoneStage_le_preWait G d'; rw [hp'] at this
                simp only [st', hp', and_self, ↓reduceIte, hst15]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.putPos s' d').1 (hp.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hp.mpr ((inv.putPos s' d').2 i (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, putEv])).2)⟩
          putUnique := fun s' d' i j hi hj =>
            inv.putUnique s' d' i j (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, putEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, putEv])).2
          delivPos := fun s' d' =>
            ⟨fun h => let ⟨i, st0, hlt', hst0, hi⟩ := (inv.delivPos s' d').1 h; ⟨i, st0, hlt', snoc_lift hst0, snoc_lift hi⟩,
             fun i st0 hi => let ⟨hd, hlt', hst0⟩ := (inv.delivPos s' d').2 i st0 (snoc_eq_some_of_ne hi (by simp)).2; ⟨hd, hlt', snoc_lift hst0⟩⟩
          delivUnique := fun s' d' i j s₁ s₂ hi hj =>
            inv.delivUnique s' d' i j s₁ s₂ (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          waitSigPos := fun d p s' => by
            have hw' : (waitDoneStage G p s' ≤ st' d p) ↔ (waitDoneStage G p s' ≤ st d p) := by
              by_cases hqp : d = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; have := waitDoneStage_le_postWait G p s'
                simp only [st', and_self, ↓reduceIte, hst15]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.waitSigPos d p s').1 (hw'.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hw'.mpr ((inv.waitSigPos d p s').2 i (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, waitSigEv, postWaitPhaseCounter])).2)⟩
          reducePos := fun q p hne => by
            have hm : (st' q p = maxStage G p) ↔ (st q p = maxStage G p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst15]; unfold maxStage; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.reducePos q p hne).1 (hm.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => hm.mpr ((inv.reducePos q p hne).2 i (snoc_eq_some_of_ne hi (by simp)).2)⟩
          reduceUnique := fun q p i j hne hi hj =>
            inv.reduceUnique q p i j hne (snoc_eq_some_of_ne hi (by simp)).2 (snoc_eq_some_of_ne hj (by simp)).2
          ordResetBarArr := fun q i j hi hj =>
            inv.ordResetBarArr q i j (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, barAllArriveEv])).2
          ordBarArrBarWait := fun q₁ q₂ i j hi hj =>
            inv.ordBarArrBarWait q₁ q₂ i j (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, barAllArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, barAllWaitEv, postWaitPhaseCounter, barAllCounter])).2
          ordBarWaitGridArr := fun q i j hi hj =>
            inv.ordBarWaitGridArr q i j
              (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, barAllWaitEv, postWaitPhaseCounter, barAllCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, gridArriveEv])).2
          ordGridArrGridWait := fun q p₁ p₂ i j hi hj =>
            inv.ordGridArrGridWait q p₁ p₂ i j (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, gridArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, gridWaitEv, postWaitPhaseCounter, gridBarCounter])).2
          ordGridWaitPut := fun s' d' i j hi hj =>
            inv.ordGridWaitPut s' d' i j
              (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, gridWaitEv, postWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, putEv])).2
          ordGridWaitWaitSig := fun d p s' i j hi hj =>
            inv.ordGridWaitWaitSig d p s' i j
              (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, gridWaitEv, postWaitPhaseCounter, gridBarCounter])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, waitSigEv, postWaitPhaseCounter])).2
          ordDelivWaitSig := fun d p s' i j st0 hi hj =>
            inv.ordDelivWaitSig d p s' i j st0 (snoc_eq_some_of_ne hi (by simp)).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, waitSigEv, postWaitPhaseCounter])).2
          ordWaitSigReduce := fun d p s' i j hne hi hj =>
            inv.ordWaitSigReduce d p s' i j hne (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, waitSigEv, postWaitPhaseCounter])).2
              (snoc_eq_some_of_ne hj (by simp)).2
          preWaitArrPos := fun q p => by
            have h10 : (10 + 2 * (putPeers G p).length ≤ st' q p) ↔ (10 + 2 * (putPeers G p).length ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst15]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.preWaitArrPos q p).1 (h10.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h10.mpr ((inv.preWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, preWaitArriveEv])).2)⟩
          preWaitArrUnique := fun q p i j hi hj =>
            inv.preWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, preWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, preWaitArriveEv])).2
          postWaitArrPos := fun q p => by
            have h14 : (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st' q p) ↔ (14 + 2 * (putPeers G p).length + 2 * G.W ≤ st q p) := by
              by_cases hqp : q = r ∧ p = pid
              · rcases hqp with ⟨rfl, rfl⟩; simp only [st', and_self, ↓reduceIte, hst15]; omega
              · simp [st', hqp]
            exact ⟨fun h => let ⟨i, hi⟩ := (inv.postWaitArrPos q p).1 (h14.mp h); ⟨i, snoc_lift hi⟩,
              fun i hi => h14.mpr ((inv.postWaitArrPos q p).2 i (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, postWaitArriveEv])).2)⟩
          postWaitArrUnique := fun q p i j hi hj =>
            inv.postWaitArrUnique q p i j (snoc_eq_some_of_ne hi (by simp [postWaitWaitEv, postWaitArriveEv])).2
              (snoc_eq_some_of_ne hj (by simp [postWaitWaitEv, postWaitArriveEv])).2
          rosterDisc := by
            rw [htr_snoc]
            simpa using rosterDisc_append_wait inv.rosterDisc (agent G r pid) (postWaitPhaseCounter G r pid)
              (.atomic .cta .acquire) [agent G r pid]
              (by simp [launch, launchRoster, postWaitPhaseCounter, cta, r.isLt, pid.isLt])
              (List.mem_singleton_self _)
              (by rw [inv_arrivals_postWait inv r pid]; simp [hst15])
        }⟩

/-! ## Complete Step & Run Preservation -/

theorem inv_step {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {s u : Config (PC G)} {c : Choice}
    (inv : ARInv G nbi w init s) (st : step (launch G nbi w) s c u) :
    ARInv G nbi w init u := by
  obtain ⟨stf, deliv, hinv⟩ := inv
  cases st with
  | segment atPC code _ _ success =>
    exact inv_step_segment hinv atPC code success
  | fire atPC _ events =>
    exact inv_step_fire hinv atPC events
  | deliver outstanding bound _ _ _ _ _ =>
    exact inv_step_deliver hinv outstanding bound

theorem inv_run {G : Geom} {nbi : Bool} {w : CellWrites} {init : DistState}
    {sched : Schedule} {f : Config (PC G)}
    (hrun : Run (launch G nbi w) ((launch G nbi w).initial init) sched f) :
    ARInv G nbi w init f := by
  have go : ∀ {s t : Config (PC G)} {cs}, Run (launch G nbi w) s cs t →
      ARInv G nbi w init s → ARInv G nbi w init t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons mv _ ih => exact fun hi => ih (inv_step hi mv)
  exact go hrun (inv_initial G nbi w init)

end
end VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs
