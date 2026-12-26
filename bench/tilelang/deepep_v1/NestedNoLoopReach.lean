import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.WalkFacts
import VeriTile.Meta.StatementAudit

/-! # No loop hides a site at a reachable cursor of the nested-site walk (#2597 K24)

Since #2946 the generated TileScale launch runs `Unroll.program`. The bridge
`Unroll.program_eq_nested` gives `Nested.program`'s segment and next event at every cursor `p` with
`NL p`: no loop of `p.todo`, at any depth, hides a site (`Unroll.loopHides`). This module proves
that `NL` is kept by every step of `Nested.program`: `next_nl` says that every continuation of the
next event of a cursor with `NL` has `NL`. The step does not depend on the program's library, the
worker or the layout.

The proof follows the statements. The walk leaves statements reached from `p.todo` by dropping
heads and entering branch arms (`Nested.walk_leaves`), so they have `NL`; the cut drops the local
prefix (`dropWhile_free`); and every resolver continues with the statements after the site, the
site itself, a branch arm or a while body of the site, or one `.assign` of a load result
(`resolveCut_nl`), or with no statement (`emitActions_nl`). A launch whose started cursors have
`NL` and whose agents run `Nested.program` therefore has `NL` at every reachable cursor; the K24
module states that for its launch (`genK24N_noLoopReach`). -/

namespace VeriTile.Bench.DeepEP.NestedNoLoopReach
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open private resolveAtom resolveGuard from VeriTile.TileLang.Scale.Cursor
open private result from VeriTile.TileLang.Scale.CursorEvent

/-- No loop of the cursor's statements, at any depth, hides a site: the first disjunct of the
hypothesis of `Unroll.program_eq_nested`. -/
def NL (q : Cursor) : Prop := Macro.anyNestedList (Unroll.loopHides q.signals) q.todo = Bool.false

/-- Every continuation of a next step has `NL`. -/
def GoodNext (n : Next (Except String Cursor)) : Prop :=
  ∀ h t k, n = .emitGroup h t k → ∀ vs q, k vs = .ok q → NL q

/-- Every next step a resolver returns is good. -/
def GoodRes (x : Except String (Next (Except String Cursor))) : Prop :=
  ∀ n, x = .ok n → GoodNext n

theorem goodNext_finish : GoodNext .finish := by
  intro h t k he; cases he

theorem goodNext_of {m : Emission} {t : List Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hk : ∀ vs q, k vs = .ok q → NL q) : GoodNext (.emitGroup m t k) := by
  intro h t' k' he
  cases he
  exact hk

/-! ## Statement lists -/

theorem free_append (p : Statement → Bool) (l m : List Statement) :
    Macro.anyNestedList p (l ++ m) = (Macro.anyNestedList p l || Macro.anyNestedList p m) := by
  induction l with
  | nil => simp [Macro.anyNestedList]
  | cons s l ih => simp [Macro.anyNestedList, ih, Bool.or_assoc]

theorem cons_free {p : Statement → Bool} {s : Statement} {l : List Statement}
    (hs : Macro.anyNested p s = Bool.false) (hl : Macro.anyNestedList p l = Bool.false) :
    Macro.anyNestedList p (s :: l) = Bool.false := by
  simp [Macro.anyNestedList, hs, hl]

theorem ite_free {p : Statement → Bool} {c : Prop} [Decidable c] {s : Statement}
    {l : List Statement} (hs : Macro.anyNested p s = Bool.false)
    (hl : Macro.anyNestedList p l = Bool.false) :
    Macro.anyNestedList p (if c then s :: l else l) = Bool.false := by
  split
  · exact cons_free hs hl
  · exact hl

theorem assign_free (signals : List Name) (d : Place) (v : Value) :
    Macro.anyNested (Unroll.loopHides signals) (.assign d v) = Bool.false := by
  simp [Macro.anyNested, Unroll.loopHides]

theorem dropWhile_free {p : Statement → Bool} {P : Statement → Bool} :
    ∀ {l : List Statement}, Macro.anyNestedList p l = Bool.false →
      Macro.anyNestedList p (l.dropWhile P) = Bool.false
  | [], h => h
  | s :: l, h => by
    rw [List.dropWhile_cons]
    split
    · simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at h
      exact dropWhile_free h.2
    · exact h

/-- A branch arm of a statement with no hidden loop, followed by `l`. -/
theorem arm_free {p : Statement → Bool} {c : Value} {yes no l : List Statement} (b : Bool)
    (hs : Macro.anyNested p (.branch c yes no) = Bool.false)
    (hl : Macro.anyNestedList p l = Bool.false) :
    Macro.anyNestedList p ((if b then yes else no) ++ l) = Bool.false := by
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs
  rw [free_append]
  cases b <;> simp [hs, hl]

/-- The body of a while statement with no hidden loop, then the statement, then `l`. -/
theorem while_free {p : Statement → Bool} {c : Value} {body l : List Statement} (b : Bool)
    (hs : Macro.anyNested p (.whileLoop c body) = Bool.false)
    (hl : Macro.anyNestedList p l = Bool.false) :
    Macro.anyNestedList p ((if b then body ++ [.whileLoop c body] else []) ++ l) = Bool.false := by
  have hs' := hs
  simp only [Macro.anyNested, Bool.or_eq_false_iff] at hs'
  rw [free_append]
  cases b
  · simp [hl, Macro.anyNestedList]
  · simp only [if_true, free_append, Macro.anyNestedList, hs, hs'.2, hl]; rfl

/-! ## Resolved cuts -/

section
variable {q : Cursor} {s : Statement} (hQ : NL q)
  (hS : Macro.anyNested (Unroll.loopHides q.signals) s = Bool.false)
include hQ

theorem st_nl {a : Agent} {args : List Argument} : GoodRes (q.resolveSt a args) := by
  intro n hn
  unfold Cursor.resolveSt at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; exact goodNext_of (fun vs q' hq => by cases hq; exact hQ))

theorem ld_nl {a : Agent} {args : List Argument} : GoodRes (q.resolveLd a args) := by
  intro n hn
  unfold Cursor.resolveLd at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; refine goodNext_of (fun vs q' hq => ?_))
  all_goals
    repeat' (first | (cases hq; done) | split at hq)
    all_goals (cases hq; exact cons_free (assign_free _ _ _) hQ)

theorem wait_nl {a : Agent} {rel : Comm.Relation} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} :
    GoodRes (q.resolveWait a rel args layout) := by
  intro n hn
  unfold Cursor.resolveWait at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; exact goodNext_of (fun vs q' hq => by cases hq; exact hQ))

include hS

theorem barrier_nl {a : Agent} : GoodRes (q.resolveBlockBarrier s a) := by
  intro n hn
  unfold Cursor.resolveBlockBarrier at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; exact goodNext_of (fun vs q' hq => by
    cases hq; exact ite_free hS hQ))

theorem rendezvous_nl {a : Agent} {release : Bool} {n : Name} :
    GoodRes (q.resolveRendezvous s a release n) := by
  intro x hx
  unfold Cursor.resolveRendezvous at hx
  simp only [bind, Except.bind, pure, Except.pure] at hx
  repeat' (first | (cases hx; done) | split at hx)
  all_goals (cases hx; exact goodNext_of (fun vs q' hq => by
    cases hq
    first
      | exact ite_free hS hQ
      | exact cons_free hS hQ))

theorem guard_nl {a : Agent} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {cond : Value} : GoodRes (resolveGuard q s a layout cond) := by
  intro n hn
  unfold resolveGuard at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals
    unfold Cursor.guardCut at hn
    simp only [bind, Except.bind, pure, Except.pure] at hn
    repeat' (first | (cases hn; done) | split at hn)
    all_goals (cases hn; refine goodNext_of (fun vs q' hq => ?_))
    all_goals
      unfold result at hq
      repeat' (first | (cases hq; done) | split at hq)
      all_goals (try simp only [bind, Except.bind] at hq)
      all_goals (repeat' (first | (cases hq; done) | split at hq))
      all_goals (cases hq; first
        | exact arm_free _ hS hQ
        | exact while_free _ hS hQ
        | simp_all [NL, free_append, Macro.anyNestedList, Macro.anyNested, Unroll.loopHides])

omit hS in
theorem atomAdd_nl {a : Agent} {p : Addr} {scope sem : String} {delta : BitVec 32}
    {k : BitVec 32 → Except String Cursor} {n : Next (Except String Cursor)}
    (hk : ∀ w q, k w = .ok q → NL q)
    (h : CursorEvent.atomAdd a p scope sem delta k = some n) : GoodNext n := by
  unfold CursorEvent.atomAdd at h
  simp only [bind, Option.bind, pure] at h
  repeat' (first | (cases h; done) | split at h)
  all_goals (cases h; refine goodNext_of (fun vs q' hq => ?_))
  all_goals
    unfold result at hq
    repeat' (first | (cases hq; done) | split at hq)
    all_goals (try simp only [bind, Except.bind, pure, Except.pure] at hq)
    all_goals (repeat' (first | (cases hq; done) | split at hq))
    all_goals exact hk _ _ hq

omit hS in
theorem atomCut_nl {a : Agent} {p : Addr} {scope sem : String}
    {delta : BitVec 32} {n : Next (Except String Cursor)}
    (h : q.atomCut s a p scope sem delta = some n) : GoodNext n := by
  unfold Cursor.atomCut at h
  split at h
  · exact atomAdd_nl hQ (fun w q' hq => by cases hq; exact hQ) h
  · refine atomAdd_nl hQ (fun w q' hq => ?_) h
    simp only [bind, Except.bind, pure, Except.pure] at hq
    repeat' (first | (cases hq; done) | split at hq)
    all_goals (cases hq; exact hQ)
  · cases h

omit hS in
theorem atom_nl {a : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} :
    GoodRes (resolveAtom q s a args layout) := by
  intro n hn
  unfold resolveAtom at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn)
  all_goals (rename_i h; first
    | exact atomAdd_nl hQ (fun w q' hq => by cases hq; exact hQ) h
    | exact atomCut_nl hQ h)

end

theorem loadResult_nl {again : Option Expr.Scalar → Cursor} (hag : ∀ v, NL (again v)) :
    ∀ vs q, PutCut.loadResult again vs = .ok q → NL q := by
  intro vs q hq
  unfold PutCut.loadResult at hq
  repeat' (first | (cases hq; done) | split at hq)
  cases hq
  exact hag _

theorem putStep_nl {a : Agent} {P : PutCut.Plan} {lane k : Nat} {value : Option Expr.Scalar}
    {again : Nat → Option Expr.Scalar → Cursor} {done : Cursor}
    (hag : ∀ k v, NL (again k v)) (hd : NL done) :
    GoodRes (PutCut.step a P lane k value again done) := by
  intro n hn
  unfold PutCut.step at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn)
  all_goals first
    | exact goodNext_of (loadResult_nl (hag _))
    | exact goodNext_of (fun vs q' hq => by cases hq; exact hag _ _)
    | exact goodNext_of (fun vs q' hq => by cases hq; exact hd)
    | (refine goodNext_of (fun vs q' hq => ?_); cases hq; split
       · exact hag _ _
       · exact hd)

theorem putVecStep_nl {a : Agent} {P : PutCut.Plan} {c lane k : Nat} {value : Option Expr.Scalar}
    {again : Nat → Option Expr.Scalar → Cursor} {done : Cursor}
    (hag : ∀ k v, NL (again k v)) (hd : NL done) :
    GoodRes (PutVec.step a P c lane k value again done) := by
  intro n hn
  unfold PutVec.step at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn)
  all_goals first
    | exact goodNext_of (loadResult_nl (hag _))
    | exact goodNext_of (fun vs q' hq => by cases hq; exact hag _ _)
    | exact goodNext_of (fun vs q' hq => by cases hq; exact hd)
    | (refine goodNext_of (fun vs q' hq => ?_); cases hq; split
       · exact hag _ _
       · exact hd)

theorem put_nl {q : Cursor} {s : Statement} {a : Agent} {args : List Argument} (hQ : NL q)
    (hS : Macro.anyNested (Unroll.loopHides q.signals) s = Bool.false) :
    GoodRes (q.resolvePutWarp s a args) := by
  intro n hn
  unfold Cursor.resolvePutWarp at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals exact (putStep_nl (again := q.putNext s) (done := q.putDone)
    (fun _ _ => cons_free hS hQ) hQ n hn)

theorem putVec_nl {q : Cursor} {s : Statement} {a : Agent} {args : List Argument} (hQ : NL q)
    (hS : Macro.anyNested (Unroll.loopHides q.signals) s = Bool.false) :
    GoodRes (q.resolvePutWarpVec s a args) := by
  intro n hn
  unfold Cursor.resolvePutWarpVec at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals exact (putVecStep_nl (again := q.putNext s) (done := q.putDone)
    (fun _ _ => cons_free hS hQ) hQ n hn)

set_option maxHeartbeats 4000000 in
/-- UNSIGNED. **Every resolved cut keeps `NL`**: if no loop hides a site in the statements after
the site, nor in the site, every continuation has `NL`. -/
theorem resolveCut_nl {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} (hQ : NL q)
    (hS : Macro.anyNested (Unroll.loopHides q.signals) s = Bool.false) :
    GoodRes (q.resolveCut s a layout) := by
  intro n hn
  unfold Cursor.resolveCut at hn
  split at hn
  all_goals first
    | (cases hn; done)
    | exact atom_nl hQ n hn
    | exact guard_nl hQ hS n hn
    | exact st_nl hQ n hn
    | exact ld_nl hQ n hn
    | exact wait_nl hQ n hn
    | exact barrier_nl hQ hS n hn
    | exact rendezvous_nl hQ hS n hn
    | (split at hn
       · exact putVec_nl hQ hS n hn
       · exact put_nl hQ hS n hn)

theorem emitActions_nl (a : Agent) (ops : List Cursor.Action) :
    GoodNext (Cursor.emitActions a ops) := by
  cases ops with
  | nil => exact goodNext_finish
  | cons op tail =>
    cases op with
    | issue e v => exact goodNext_of (fun vs q hq => by cases hq; rfl)
    | copy p q =>
      refine goodNext_of (fun vs q' hq => ?_)
      repeat' (first | (cases hq; done) | split at hq)
      all_goals (cases hq; rfl)

/-- UNSIGNED. The cut after a walk keeps `NL` when the statements after the local prefix have it. -/
theorem cutAfter_nl {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame}
    (hp : Macro.anyNestedList (Unroll.loopHides p.signals) p.rest = Bool.false) :
    GoodRes (p.cutAfter ctx layout f) := by
  intro n hn
  unfold Cursor.cutAfter at hn
  revert hp hn
  generalize p.rest = R
  generalize p.terminal = T
  intro hp hn
  cases T <;> cases R
  · cases hn; exact goodNext_finish
  · simp only [Macro.anyNestedList, Bool.or_eq_false_iff] at hp
    exact resolveCut_nl (q := Cursor.start f _ p.signals) hp.2 hp.1 n hn
  · simp only [bind, Except.bind, pure, Except.pure] at hn
    split at hn
    · cases hn
    · cases hn; exact emitActions_nl _ _
  · cases hn

/-- UNSIGNED. **One step of the nested-site program keeps `NL`**, for every worker, layout and
library: every continuation of the next event of a cursor with `NL` has `NL`. -/
theorem next_nl {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} {p : Cursor} (σ : DistState) (hp : NL p) :
    GoodNext ((Nested.program ctx layout lib).next (.ok p) σ) := by
  show GoodNext (((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish)
  cases hr : (Nested.walk ctx layout p lib).run (p.frame σ) with
  | error e => exact goodNext_finish
  | ok fr =>
    obtain ⟨f, r⟩ := fr
    have hl : Macro.anyNestedList (Unroll.loopHides p.signals) r = Bool.false :=
      (Nested.walk_leaves hr).anyNestedList hp
    show GoodNext (((Nested.resume p r).cutAfter ctx layout f).toOption.getD .finish)
    cases hc : (Nested.resume p r).cutAfter ctx layout f with
    | error e => exact goodNext_finish
    | ok n => exact cutAfter_nl (p := Nested.resume p r) (dropWhile_free hl) n hc

#axiomsClean resolveCut_nl
#axiomsClean cutAfter_nl
#axiomsClean next_nl

#print axioms resolveCut_nl
#print axioms next_nl

end VeriTile.Bench.DeepEP.NestedNoLoopReach
