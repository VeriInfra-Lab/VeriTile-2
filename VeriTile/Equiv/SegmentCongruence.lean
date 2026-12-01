import VeriTile.Equiv.Judgment

namespace VeriTile.Equiv
open Triton Dist

noncomputable section

/-- A statement sequence in its ordinary sequential kernel context. -/
def splice (k : AlgKernel) (before body after : List Stmt) : AlgKernel :=
  { k with body := before ++ body ++ after }

private theorem stmts_append (R : RoundingModel) (a b : List Stmt) (s : BlockState) :
    stepStmtsR R (a ++ b) s = (stepStmtsR R a s).bind (stepStmtsR R b) := by
  induction a generalizing s with
  | nil => simp [stepStmtsR]
  | cons st ss ih =>
    simp only [List.cons_append, stepStmtsR]
    cases stepStmtR R st s <;> simp [ih]

/-- Actual inputs to a block: either the ambient single program, or the next index
of a legal order after the preceding blocks have executed successfully. -/
inductive BlockEntry (R : RoundingModel) (k : AlgKernel) (s : BlockState) :
    Partition → BlockState → Prop where
  | single : BlockEntry R k s .single s
  | grid {g : Grid} {pre post : List (GridIndex g)} {i prev}
      (once : (pre ++ i :: post).Nodup) (all : ∀ j, j ∈ pre ++ i :: post)
      (ran : pre.foldlM (m := Option) (fun t j => execR R k ({s with mem := t.mem}.withGridIndex j)) s = some prev) :
      BlockEntry R k s (.grid g) ({s with mem := prev.mem}.withGridIndex i)

private theorem fold_congr_at {α β : Type} (f g : β → α → Option β) (s : β) (xs : List α)
    (agree : ∀ pre i post prev, xs = pre ++ i :: post →
      pre.foldlM f s = some prev → f prev i = g prev i) :
    xs.foldlM f s = xs.foldlM g s := by
  induction xs generalizing s with
  | nil => rfl
  | cons i xs ih =>
    have hi := agree [] i xs s rfl rfl
    simp only [List.foldlM_cons]
    rw [← hi]
    cases he : f s i with
    | none => rfl
    | some t =>
      apply ih
      intro pre j post prev h ran
      exact agree (i :: pre) j post prev (by simp [h]) (by simpa [List.foldlM_cons, he] using ran)

/-- A common prefix reaches the segment. Only at these inputs must the two
segments agree, including failure. The surrounding suffix, block order, memory
observation and rounding model remain arbitrary. -/
theorem GridEquiv.segment_congr (R : RoundingModel) (k : AlgKernel)
    (before old new after : List Stmt) (p : Partition) (s : BlockState)
    (read : (RegionName → Nat → MemCell) → O)
    (agree : ∀ entry t, BlockEntry R (splice k before old after) s p entry →
      stepStmtsR R before entry = some t → stepStmtsR R old t = stepStmtsR R new t) :
    GridEquiv R (splice k before old after) (splice k before new after) p p s read := by
  have block : ∀ entry, BlockEntry R (splice k before old after) s p entry →
      execR R (splice k before old after) entry = execR R (splice k before new after) entry := by
    intro entry h
    simp only [execR, splice, stmts_append]
    cases he : stepStmtsR R before entry with
    | none => rfl
    | some t => simp [agree entry t h he]
  have orderEq (order : BlockOrder p) :
      runPartition R (splice k before old after) order s =
      runPartition R (splice k before new after) order s := by
    cases order with
    | single => exact block s .single
    | grid indices once all =>
      apply fold_congr_at
      intro pre i post prev h ran
      subst indices
      exact block _ (.grid once all ran)
  intro out
  unfold GridOutput
  simp only [orderEq]

/-- Replace only the sequential segments. Event continuations, participants,
physical store and delivery semantics are shared. -/
def replaceSegments (l : Launch P) (code : Agent → P → Segment) : Launch P :=
  { l with program := fun a => { l.program a with segment := code a } }

private theorem fireTransport {l : Launch P} {left right : Agent → P → Segment}
    (h : Fire (replaceSegments l left) s x mem pending v) :
    Fire (replaceSegments l right) s x mem pending v := by
  cases h with
  | load => apply Fire.load
  | store => apply Fire.store
  | update => apply Fire.update
  | fence => apply Fire.fence
  | wait _ _ _ _ _ _ hr he => exact .wait _ _ _ _ _ _ hr he
  | bump _ _ _ hr => exact .bump _ _ _ hr
  | discardAdd _ _ _ _ _ hr => exact .discardAdd _ _ _ _ _ hr
  | initiate _ _ hs => exact .initiate _ _ hs

private theorem groupTransport {l : Launch P} {left right : Agent → P → Segment}
    (h : FireGroup (replaceSegments l left) a s xs t vs) :
    FireGroup (replaceSegments l right) a s xs t vs := by
  induction h with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    exact .cons access available ordered (fireTransport fire) ih

/-- Segment behavior used by the scheduler at one input. Footprints also enter the
history and determine whether this step can interleave with an outstanding transfer. -/
def SegmentAgrees (left right : Segment) (s : DistState) : Prop :=
  left.agent = right.agent ∧ left.reads s = right.reads s ∧
  left.writes s = right.writes s ∧ left.run s = right.run s

private theorem stepTransport {l : Launch P} {left right : Agent → P → Segment}
    (agree : ∀ a pc, s.pc a = some (.ready pc) → SegmentAgrees (left a pc) (right a pc) s.mem)
    (h : step (replaceSegments l left) s choice t) : step (replaceSegments l right) s choice t := by
  cases h with
  | @segment a pc seg mem hpc code owner access success =>
    subst seg
    obtain ⟨ho,hr,hw,hx⟩ := agree a pc hpc
    have h := step.segment (l := replaceSegments l right) (seg := right a pc) hpc rfl
      (ho ▸ owner) (by simpa only [← hr, ← hw] using access) (hx ▸ success)
    simpa only [replaceSegments, ← hr, ← hw] using h
  | fire hpc owned group => exact .fire hpc owned (groupTransport group)
  | deliver outstanding bound counter ordered disjoint access free =>
    exact .deliver outstanding bound counter ordered disjoint access free

private theorem appendChoice {l : Launch P} (h : Run l a cs b) (st : step l b c d) :
    Run l a (cs ++ [c]) d := by
  induction h with
  | nil => exact .cons st (.nil _)
  | cons first _ ih => exact .cons first (ih st)

/-- A local agreement at the ready program counter of each reachable configuration
of the original launch suffices for both directions, even for failed segments.
Neither unreachable code nor the segment functions themselves need be equal. -/
theorem DistEquiv.segment_congr (l : Launch P) (left right : Agent → P → Segment)
    (s : DistState) (observe : (Addr → MemCell) → O)
    (agree : ∀ {path c}, Run (replaceSegments l left) (l.initial s) path c →
      ∀ a pc, c.pc a = some (.ready pc) → SegmentAgrees (left a pc) (right a pc) c.mem) :
    DistEquiv (replaceSegments l left) (replaceSegments l right) s observe := by
  have transport {c t cs} :
      (∃ path, Run (replaceSegments l left) (l.initial s) path c) →
      (Run (replaceSegments l left) c cs t ↔ Run (replaceSegments l right) c cs t) := by
    intro start
    constructor
    · intro run
      induction run with
      | nil => exact .nil _
      | cons st _ ih =>
        obtain ⟨path,h⟩ := start
        exact .cons (stepTransport (agree h) st) (ih ⟨_,appendChoice h st⟩)
    · intro run
      induction run with
      | nil => exact .nil _
      | cons st _ ih =>
        obtain ⟨path,h⟩ := start
        have back := stepTransport (right := left) (by
          intro a pc hpc
          obtain ⟨ho,hr,hw,hx⟩ := agree h a pc hpc
          exact ⟨ho.symm,hr.symm,hw.symm,hx.symm⟩) st
        exact .cons back (ih ⟨_,appendChoice h back⟩)
  intro out
  constructor <;> rintro ⟨cs,t,h,done,obs⟩
  · exact ⟨cs,t,(transport ⟨[],.nil _⟩).mp h,done,obs⟩
  · exact ⟨cs,t,(transport ⟨[],.nil _⟩).mpr h,done,obs⟩

end
end VeriTile.Equiv
