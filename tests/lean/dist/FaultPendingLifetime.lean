import VeriTile.Dist.Judgment
import tests.lean.dist.FetchAddObservation

/-! Regressions for the pending cases of `Fault` added by decision list ce (A-b1, B-b).

One program `prog` runs a segment, issues one NBI transfer `t` as `actor`, runs a second
segment and returns, without `quiet`. Each instance makes every access of the completion
`AccessibleBy` its owner, so the access case of decision list cc does not apply.

- `DeadShared` (probe A of the second bv refutation): a CTA gets into its own shared
  memory and returns. Before ce the launch was `Safe` and the delivery wrote the dead
  shared memory after the CTA returned. Now the configuration after the return is a `Fault`.
- `RankIssued` (condition a of the decision): a running `.rank 0` program issues the same
  get as `.cta c0`, while `.cta c0` itself never has a cursor. The shared memory stays live
  while the rank program runs, so that configuration is no `PendingFault`.
- `SignalAdd` (probe C): the completion adds to a word that does not read as a natural
  number. Before ce the put stayed pending forever with no `Fault`.
- `SignalInDst`: the completion signal word lies inside the destination. -/

namespace VeriTile.Tests.FaultPendingLifetime
open VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (emptySegment own putCellWrites)
open VeriTile.Triton (MemCell)

def c0 : Cta := ⟨0, [0]⟩

def iss (actor : Agent) (t : Transfer) : Emission := ⟨actor, .initiate t, .noValue⟩

def launch (prog actor : Agent) (t : Transfer) : Launch Bool where
  program a := ⟨fun _ => emptySegment a, fun done _ =>
    if done then .finish else .emitGroup (iss actor t) [] (fun _ => true)⟩
  start a := if a = prog then some false else none
  symm := fun _ => true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := putCellWrites

section Run
variable (prog actor : Agent) (t : Transfer) (σ : DistState)

def o : Outstanding := ⟨actor, t, 1, none⟩

def c1 : Config Bool :=
  { (launch prog actor t).initial σ with
    history := [.segment prog ∅ ∅]
    pc := Function.update ((launch prog actor t).initial σ).pc prog
      (some (.waiting (iss actor t) [] (fun _ => true))) }
def c2 : Config Bool :=
  { mem := σ, history := [.segment prog ∅ ∅, .issued prog (iss actor t)], pending := [o actor t]
    pc := Function.update (c1 prog actor t σ).pc prog (some (.ready true)) }
def c3 : Config Bool :=
  { c2 prog actor t σ with
    history := (c2 prog actor t σ).history ++ [.segment prog ∅ ∅]
    pc := Function.update (c2 prog actor t σ).pc prog none }

variable {prog actor t}

theorem run2 (nbi : t.nbi = true) (sizes : t.src.length = t.dst.length) (owned : actor.within prog) :
    Run (launch prog actor t) ((launch prog actor t).initial σ) [.agent prog, .agent prog]
      (c2 prog actor t σ) := by
  have s1 := step.segment (l := launch prog actor t) (s := (launch prog actor t).initial σ)
    (a := prog) (pc := false) (by simp [Launch.initial, launch]) rfl rfl
    (by simp [launch, emptySegment]) rfl
  have fg : FireGroup (launch prog actor t) prog (c1 prog actor t σ).toMachine [iss actor t]
      { mem := σ, history := [.segment prog ∅ ∅, .issued prog (iss actor t)], pending := [o actor t] }
      [none] := by
    refine .cons ?_ ?_ ?_ ?_ (.nil _)
    · intro k p m h; simp [iss, Event.accesses, nbi] at h
    · intro k p m h; simp [iss, Event.accesses, nbi] at h
    · rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> simp [c1, Launch.initial] at ho
    · have := Fire.initiate (l := launch prog actor t) (s := (c1 prog actor t σ).toMachine) actor t sizes
      simpa [c1, Launch.initial, o, nbi] using this
  have s2 := step.fire (l := launch prog actor t) (s := c1 prog actor t σ) (a := prog)
    (k := fun _ => true) (by simp [c1]) (by intro x hx; simp at hx; subst hx; exact owned) fg
  refine .cons (by convert s1 using 1) (.cons (by simpa [c2] using s2) (.nil _))

theorem run3 (nbi : t.nbi = true) (sizes : t.src.length = t.dst.length) (owned : actor.within prog) :
    Run (launch prog actor t) ((launch prog actor t).initial σ) [.agent prog, .agent prog, .agent prog]
      (c3 prog actor t σ) := by
  have s3 := step.segment (l := launch prog actor t) (s := c2 prog actor t σ) (a := prog) (pc := true)
    (by simp [c2]) rfl rfl (by simp [launch, emptySegment]) rfl
  have r := run2 σ nbi sizes owned
  have : Run (launch prog actor t) (c2 prog actor t σ) [.agent prog] (c3 prog actor t σ) :=
    .cons (by convert s3 using 1) (.nil _)
  cases r with | cons a r => cases r with | cons b r => cases r with
    | nil => exact .cons a (.cons b this)

theorem idle3 (a : Agent) : (c3 prog actor t σ).pc a = none := by
  by_cases h : a = prog
  · subst h; simp [c3]
  · simp [c3, c2, c1, Launch.initial, launch, h]

theorem nothing_runs : ¬ (c3 prog actor t σ).Running c t' := fun ⟨a, _, h, _⟩ => h (idle3 σ a)

end Run

/-! ## DeadShared: a get into the CTA's own shared memory, then return -/

def getT : Transfer :=
  ⟨[⟨.global 1, "x", 0⟩], [⟨.shared c0, "buf", 0⟩], true, some ⟨.delivered (.cta c0), .add, 1, .shmem .release⟩⟩

theorem get_accessible : (Event.complete getT).AccessibleBy (fun _ => true) (.cta c0) := by
  intro k p m h
  simp [Event.accesses, getT, Bump.accesses] at h
  rcases h with ⟨-, rfl, -⟩ | ⟨-, rfl, -⟩
  · exact ⟨by simp [Accessible, Agent.within, Agent.cta?], by simp⟩
  · exact ⟨accessible_global _ _, by simp⟩

theorem deadShared_fault (σ : DistState) : Fault (launch (.cta c0) (.cta c0) getT) (c3 (.cta c0) (.cta c0) getT σ) :=
  .inr ⟨o (.cta c0) getT, by simp [c3, c2], .inr (.inl ⟨.store, ⟨.shared c0, "buf", 0⟩, .plain,
    by simp [o, Event.accesses, getT], by simp only [Space.live]; exact fun ⟨_, h⟩ => nothing_runs σ h⟩)⟩

theorem deadShared (σ : DistState) :
    (Event.complete getT).AccessibleBy (launch (.cta c0) (.cta c0) getT).symm (.cta c0) ∧
      ¬ Safe (launch (.cta c0) (.cta c0) getT) σ :=
  ⟨get_accessible, fun ⟨_, _, ok⟩ => ok _ _ (run3 σ rfl rfl (own _)) (deadShared_fault σ)⟩

/-! ## RankIssued: the same get issued by a running rank program as `.cta c0` -/

theorem rankIssued (σ : DistState) :
    (¬ ∃ a, (c2 (.rank 0) (.cta c0) getT σ).pc a ≠ none ∧ a.cta? = some c0) ∧
      ¬ PendingFault (launch (.rank 0) (.cta c0) getT) (c2 (.rank 0) (.cta c0) getT σ) (o (.cta c0) getT) ∧
      Fault (launch (.rank 0) (.cta c0) getT) (c3 (.rank 0) (.cta c0) getT σ) := by
  have running : (c2 (.rank 0) (.cta c0) getT σ).pc (.rank 0) ≠ none := by simp [c2]
  refine ⟨?_, ?_, .inr ⟨o (.cta c0) getT, by simp [c3, c2], .inr (.inl ⟨.store, ⟨.shared c0, "buf", 0⟩, .plain,
    by simp [o, Event.accesses, getT], by simp only [Space.live]; exact fun ⟨_, h⟩ => nothing_runs σ h⟩)⟩⟩
  · rintro ⟨a, h, hc⟩
    by_cases e : a = .rank 0
    · subst e; simp [Agent.cta?] at hc
    · simp [c2, c1, Launch.initial, launch, e] at h
  · rintro (bad | ⟨k, p, m, hp, dead⟩ | ⟨b, hb, _, none_⟩ | ⟨b, p, hb, hw, _⟩)
    · exact bad get_accessible
    · simp [o, Event.accesses, getT, Bump.accesses] at hp
      rcases hp with ⟨-, rfl, -⟩ | ⟨-, rfl, -⟩
      · exact dead ⟨0, .rank 0, 0, running, by simp [Agent.within, Agent.rankOf, c0]⟩
      · exact dead trivial
    · simp [o, getT] at hb; subst hb; simp [Machine.count?] at none_
    · simp [o, getT] at hb; subst hb; cases hw

/-! ## SignalAdd: the completion adds to a word that does not hold a natural number -/

def S : Addr := ⟨.global 0, "sig", 0⟩

def addT : Transfer := ⟨[⟨.global 0, "x", 0⟩], [⟨.global 0, "y", 0⟩], true, some ⟨.word S, .add, 1, .shmem .release⟩⟩

theorem signalAdd (σ : DistState) (bad : (σ.cell S).readAs .nat = none) :
    ¬ Safe (launch (.cta c0) (.cta c0) addT) σ := fun ⟨_, _, ok⟩ =>
  ok _ _ (run2 σ rfl rfl (own _)) (.inr ⟨o (.cta c0) addT, by simp [c2], .inr (.inr (.inl
    ⟨_, rfl, rfl, by simp [c2, Machine.count?, bad]⟩))⟩)

/-- The literal `0 : MemCell` is `MemCell.real 0`, which does not read as a natural number. -/
theorem literal_zero_not_nat : (0 : MemCell).readAs .nat = none := by decide

/-! ## SignalInDst: the completion signal word lies inside the destination -/

def inDstT : Transfer := ⟨[⟨.global 0, "x", 0⟩], [S], true, some ⟨.word S, .set, 1, .shmem .release⟩⟩

theorem signalInDst (σ : DistState) : ¬ Safe (launch (.cta c0) (.cta c0) inDstT) σ := fun ⟨_, _, ok⟩ =>
  ok _ _ (run2 σ rfl rfl (own _)) (.inr ⟨o (.cta c0) inDstT, by simp [c2], .inr (.inr (.inr ⟨_, S, rfl, rfl, by simp [o, inDstT]⟩))⟩)

#axiomsClean deadShared
#axiomsClean rankIssued
#axiomsClean signalAdd
#axiomsClean signalInDst

end VeriTile.Tests.FaultPendingLifetime
