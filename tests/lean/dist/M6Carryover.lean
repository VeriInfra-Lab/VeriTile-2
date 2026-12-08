import VeriTile.Dist.Judgment

/-! M6 (#1091) and #819 Decision A: do the conclusions signed before them still hold after?

`Old` restates the pre-M6 judgment of fork/main `7e49064e6`: `PendingFence` without its
`PendingArrival` disjunct, and `DirectHB` without `BarrierCompletionEdge` and
`QuietCompletionEdge`. Segment and
delivery steps are unchanged by M6, so `Old.step` takes them from `step` (`other`; the
memory function of `step.deliver` is private), and only its group firing uses the old
premise. Every other definition is copied with `Old` names substituted.

Checked here, for every launch, initial state and spec:
- `Run.toOld`: every run after M6 is a run before it (M6 adds no transition);
- `fault_toOld`: every `Fault` after M6 is a `Fault` before it, because an arrival held
  back by `PendingArrival` is a `BlockedMember` (through `PendingFence`);
- `dataRace_toOld`: every race after M6 is a race before it (the two edges only add order);
- `implementsAll_carries`: `Old.ImplementsAll l s spec → ImplementsAll l s spec`;
- `completes_carries`: an old race-free completing witness that is still a run gives
  `Completes`. `Completes` and `CanCompleteFromEveryPrefix` are not carried in general. -/

namespace VeriTile.Tests.M6Carryover
open VeriTile.Dist
open VeriTile.Triton (MemCell)

namespace Old

variable {P : Type}

def PendingFence (s : Machine) (x : Emission) : Prop :=
  ∃ old ∈ s.pending, ∃ i mode b p r,
    old.transfer.nbi = false ∧ FenceCovers x.actor old.owner ∧ old.start < i ∧
    (s.history[i]? >>= Occurrence.event?) = some (x.actor,.fence (.shmem mode)) ∧
    x.event = .bump b ∧ b.counter = .word p ∧ (∃ order, b.mode = .shmem order) ∧
    p.space = .global r ∧ ∃ dst ∈ old.transfer.dst, dst.space = .global r

inductive FireGroup (l : Launch P) (program : Agent) : Machine → List Emission → Machine → List (Option MemCell) → Prop
  | nil (s) : FireGroup l program s [] s []
  | cons {s x mem pending v xs final vs} (access : x.event.AccessibleBy l.symm x.actor)
      (available : ∀ k p m, (k,p,m) ∈ x.event.accesses → ¬ InFlight s.trace p)
      (ordered : ¬ PendingFence s x)
      (fire : Fire l s x mem pending v)
      (rest : FireGroup l program ⟨mem,s.history ++ [.issued program x],pending⟩ xs final vs) :
      FireGroup l program s (x :: xs) final (v :: vs)

inductive step (l : Launch P) (s : Config P) : Choice → Config P → Prop
  | other {c u} (move : VeriTile.Dist.step l s c u)
      (notFire : ∀ a, c = .agent a → ∀ h t k, s.pc a ≠ some (.waiting h t k)) : step l s c u
  | fire {a h t k final values} (atPC : s.pc a = some (.waiting h t k))
      (owned : ∀ x ∈ h :: t, x.actor.within a)
      (events : FireGroup l a s.toMachine (h :: t) final values) :
      step l s (.agent a) { final with pc := Function.update s.pc a (some (.ready (k values))) }

inductive Run (l : Launch P) : Config P → Schedule → Config P → Prop
  | nil (s) : Run l s [] s
  | cons {s t u c cs} : step l s c t → Run l t cs u → Run l s (c :: cs) u

def BlockedMember (l : Launch P) (s : Machine) (x : Emission) : Prop :=
  x.event.AccessibleBy l.symm x.actor ∧
  (∀ k p m, (k,p,m) ∈ x.event.accesses → ¬ InFlight s.trace p) ∧
  (PendingFence s x ∨ ∃ c cmp n m actual, x.data = .noValue ∧ x.event = .wait c cmp n m ∧
    s.count? l.initialCount c = some actual ∧ ¬ cmp.holds actual n)

def BlockedGroup (l : Launch P) (program : Agent) (s : Machine) (es : List Emission) : Prop :=
  ∃ pre x post mid vs, es = pre ++ x :: post ∧ FireGroup l program s pre mid vs ∧ BlockedMember l mid x

def Fault (l : Launch P) (s : Config P) : Prop :=
  (∃ a cursor, s.pc a = some cursor ∧ (¬ ∃ next, step l s (.agent a) next) ∧
    match cursor with
    | .ready _ => True
    | .waiting h t _ => ¬ ((∀ x ∈ h :: t, x.actor.within a) ∧ BlockedGroup l a s.toMachine (h :: t))) ∨
  ∃ o ∈ s.pending, PendingFault l s o

def DirectHB (l : Launch P) (h : History) (p : Addr) (i j : Nat) : Prop :=
  ∃ x y, h[i]? = some x ∧ h[j]? = some y ∧ i < j ∧
    ((∃ a, x.program? = some a ∧ y.program? = some a) ∨
      RoundEdge l h p i j ∨
      (∃ a t, x.event? = some (a,.initiate t) ∧ y = .delivered a t i) ∨
      (∃ a b c m, x.event? = some a ∧ y.event? = some b ∧ a.2.releaseOf? = some (c,m) ∧
        ReadsFrom h i j c ∧ SyncEdge l.reach p a b) ∨ CountingEdge l h p i j)

def HB (l : Launch P) (h : History) (p : Addr) := Relation.TransGen (DirectHB l h p)

def DataRace (l : Launch P) (h : History) : Prop :=
  ∃ i j x y p k k' m m', i < j ∧ h[i]? = some x ∧ h[j]? = some y ∧
    x.access p k m ∧ y.access p k' m' ∧ (k.writes = true ∨ k'.writes = true) ∧
    ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB l h p i j

def DRF (l : Launch P) (s : DistState) : Prop :=
  ∀ sched final, Run l (l.initial s) sched final → ¬ DataRace l final.history

structure SoundLaunch (l : Launch P) : Prop where
  localNext : ∀ a, (l.program a).NextLocal
  footprints : ∀ a pc, ((l.program a).segment pc).FootprintSound
  pidLength : ∀ a c, (l.start a).isSome → a.cta? = some c → c.pid.length = l.gridRank c.rank
  groups : ∀ a pc s h t k, (l.program a).next pc s = .emitGroup h t k →
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a
  nestedPath : ∀ s sched f, Run l (l.initial s) sched f →
    ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
      x.owner.within y.owner ∨ y.owner.within x.owner
  uniqueThreadPath : ∀ s sched f, Run l (l.initial s) sched f →
    ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
      y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b
  rosters : ∀ s sched f, Run l (l.initial s) sched f → RosterDiscipline l f.trace

def Safe (l : Launch P) (s : DistState) : Prop :=
  SoundLaunch l ∧ DRF l s ∧ ∀ sched final, Run l (l.initial s) sched final → ¬ Fault l final

def ImplementsAll (l : Launch P) (s : DistState) (spec : Config P → Prop) : Prop :=
  Safe l s ∧ ∀ sched final, Run l (l.initial s) sched final → Complete final → spec final

def Completes (l : Launch P) (s : DistState) : Prop :=
  ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ ¬ DataRace l final.history

end Old

variable {P : Type} {l : Launch P}

/-! ### Runs only shrink -/

theorem FireGroup.toOld {a s es f vs} (g : FireGroup l a s es f vs) : Old.FireGroup l a s es f vs := by
  induction g with
  | nil => exact .nil _
  | cons access available ordered fire _ ih => exact .cons access available (fun h => ordered (.inl h)) fire ih

theorem step.toOld {s : Config P} {c u} (m : step l s c u) : Old.step l s c u := by
  cases m with
  | segment atPC code owner access success =>
    exact .other (.segment atPC code owner access success) (fun b hb h t k hw => by
      cases hb; rw [atPC] at hw; cases hw)
  | fire atPC owned events => exact .fire atPC owned (FireGroup.toOld events)
  | deliver a b c d e f g => exact .other (.deliver a b c d e f g) (fun _ hb => by cases hb)

theorem Run.toOld {s : Config P} {cs u} (r : Run l s cs u) : Old.Run l s cs u := by
  induction r with
  | nil => exact .nil _
  | cons m _ ih => exact .cons (step.toOld m) ih

/-! ### Fault only shrinks: a held-back arrival is blocked -/

theorem split {a s es f vs} (g : Old.FireGroup l a s es f vs) :
    FireGroup l a s es f vs ∨ BlockedGroup l a s es := by
  induction g with
  | nil => exact .inl (.nil _)
  | @cons s x mem pending v xs final vs access available ordered fire rest ih =>
    by_cases arr : PendingArrival s x
    · exact .inr ⟨[], x, xs, s, [], rfl, .nil _, access, available, .inl (.inr arr)⟩
    · have ord : ¬ PendingFence s x := by rintro (h | h); exacts [ordered h, arr h]
      rcases ih with g | ⟨pre, y, post, mid, ws, eq, g, b⟩
      · exact .inl (.cons access available ord fire g)
      · exact .inr ⟨x :: pre, y, post, mid, v :: ws, by simp [eq], .cons access available ord fire g, b⟩

theorem blocked_append {a s pre} (rest : List Emission) (b : BlockedGroup l a s pre) :
    BlockedGroup l a s (pre ++ rest) := by
  obtain ⟨p1, x, p2, mid, vs, eq, g, bm⟩ := b
  exact ⟨p1, x, p2 ++ rest, mid, vs, by simp [eq], g, bm⟩

theorem blocked_ofOld {a s es} (b : Old.BlockedGroup l a s es) : BlockedGroup l a s es := by
  obtain ⟨pre, x, post, mid, vs, eq, g, acc, av, why⟩ := b
  rcases split g with gn | bn
  · exact ⟨pre, x, post, mid, vs, eq, gn, acc, av, why.imp_left .inl⟩
  · rw [eq]; exact blocked_append _ bn

theorem fault_toOld {s : Config P} (f : Fault l s) : Old.Fault l s := by
  rcases f with ⟨a, cursor, at_, nostep, cls⟩ | pend
  · left
    cases cursor with
    | ready pc =>
      refine ⟨a, _, at_, ?_, trivial⟩
      rintro ⟨u, move⟩
      cases move with
      | other move _ => exact nostep ⟨u, move⟩
      | fire atPC => rw [at_] at atPC; cases atPC
    | waiting h t k =>
      refine ⟨a, _, at_, ?_, ?_⟩
      · rintro ⟨u, move⟩
        cases move with
        | other move notFire => exact notFire a rfl h t k at_
        | fire atPC owned events =>
          rw [at_] at atPC; cases atPC
          rcases split events with gn | bn
          · exact nostep ⟨_, .fire at_ owned gn⟩
          · exact cls ⟨owned, bn⟩
      · rintro ⟨owned, bg⟩
        exact cls ⟨owned, blocked_ofOld bg⟩
  · exact .inr pend

/-! ### Races only shrink: the edge only adds order -/

theorem hb_ofOld {h : History} {p : Addr} {i j : Nat} (e : Old.HB l h p i j) : HB l h p i j :=
  Relation.TransGen.mono (fun _ _ ⟨x, y, hx, hy, lt, d⟩ =>
    ⟨x, y, hx, hy, lt, d.imp_right (.imp_right (.imp_right (.imp_right .inl)))⟩) e

theorem dataRace_toOld {h : History} (r : DataRace l h) : Old.DataRace l h := by
  obtain ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, w, na, nhb⟩ := r
  exact ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, w, na, fun e => nhb (hb_ofOld e)⟩

/-! ### The judgments -/

theorem soundLaunch_ofOld (h : Old.SoundLaunch l) : SoundLaunch l :=
  ⟨h.localNext, h.footprints, h.pidLength, h.groups,
   fun s sched f r => h.nestedPath s sched f (Run.toOld r),
   fun s sched f r => h.uniqueThreadPath s sched f (Run.toOld r),
   fun s sched f r => h.rosters s sched f (Run.toOld r)⟩

/-- Universal conclusions carry over M6, for every launch, initial state and spec. -/
theorem implementsAll_carries {s : DistState} {spec : Config P → Prop}
    (h : Old.ImplementsAll l s spec) : ImplementsAll l s spec := by
  obtain ⟨⟨sound, drf, nofault⟩, post⟩ := h
  exact ⟨⟨soundLaunch_ofOld sound, fun sched f r race => drf sched f (Run.toOld r) (dataRace_toOld race),
    fun sched f r fault => nofault sched f (Run.toOld r) (fault_toOld fault)⟩,
    fun sched f r c => post sched f (Run.toOld r) c⟩

/-- `Completes` carries over when its old witness run is still a run after M6. -/
theorem completes_carries {s : DistState}
    (w : ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ ¬ Old.DataRace l final.history) :
    Completes l s := by
  obtain ⟨sched, f, r, c, nr⟩ := w
  exact ⟨sched, f, r, c, fun race => nr (dataRace_toOld race)⟩

#axiomsClean Run.toOld
#axiomsClean fault_toOld
#axiomsClean dataRace_toOld
#axiomsClean implementsAll_carries
#axiomsClean completes_carries

end VeriTile.Tests.M6Carryover
