import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.SoundAt
import bench.tilelang.deepep_v1.ReachWrap
import VeriTile.Meta.StatementAudit

/-! # Reachable states of the loop-walk program (#2804 P13)

Since #2946 the generated TileScale launch runs `Unroll.program`, the program whose walk takes
an admitted serial loop iteration by iteration and resolves a site inside the loop in the
iteration's scope (`Unroll.cutIn`). The bridge `Unroll.program_eq_nested` covers only cursors at
which no loop hides a site, so a reachability fact stated for `Nested.program` does not reach a
cursor inside such a loop, for example the `DD:67` loop of K23 that hides the `DD:68` store.

This module states the reachability facts for `Unroll.program` itself, at every cursor:
`unroll_reach_good` (every reachable state has scoped names and waits only on a singleton group of
its own agent), and from it `unroll_footprints`, `unroll_groups` and `unroll_ownActor`, the
`footprints`, group-shape and `OwnActor` obligations of `ReachWrap`. The only hypothesis is
`UnrollStarts`: every started agent runs `Unroll.program` of a worker acting as itself, with a
sound library, from a start with scoped names.

The resolver lemmas (`resolveCut_good` and the lemmas before it) are those of the
`NestedScopedReach` module of the K23 and K27 pull requests, which are not on main; they do not
depend on the program. The new lemmas are `cutIn_good` (the cut of a unit iteration keeps the
names scoped and leaves the scope with the frame it entered from) and the reachability lemmas
after it. -/

namespace VeriTile.Bench.DeepEP.UnrollScopedReach
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open private resolveAtom resolveGuard from VeriTile.TileLang.Scale.Cursor
open private result from VeriTile.TileLang.Scale.CursorEvent
open private assign from VeriTile.TileLang.DSL.Expr


/-! ## Resolved cuts -/

/-- A resolved next step is a singleton group of `a` whose continuations keep the names scoped. -/
def GoodNext (a : Agent) (n : Next (Except String Cursor)) : Prop :=
  ∀ h t k, n = .emitGroup h t k → t = [] ∧ h.actor = a ∧
    ∀ vs q, k vs = .ok q → Expr.Scoped a q.names

/-- Every next step a resolver returns is good. -/
def GoodRes (a : Agent) (x : Except String (Next (Except String Cursor))) : Prop :=
  ∀ n, x = .ok n → GoodNext a n

theorem goodNext_finish (a : Agent) : GoodNext a .finish := by
  intro h t k he; cases he

theorem scoped_cons {a : Agent} {names : List (Name × Expr.Scalar)} {n : Name} {v : Expr.Scalar}
    (hv : ∀ r, v ≠ .region r) (h : Expr.Scoped a names) : Expr.Scoped a ((n, v) :: names) := by
  intro m reg hm
  rcases List.mem_cons.mp hm with hm | hm
  · cases hm; exact absurd rfl (hv reg)
  · exact h m reg hm

theorem scoped_int {a : Agent} {names : List (Name × Expr.Scalar)} {n : Name} {i : Int}
    (h : Expr.Scoped a names) : Expr.Scoped a ((n, .integer i) :: names) :=
  scoped_cons (fun _ h => by cases h) h

theorem scoped_clear {a : Agent} {names : List (Name × Expr.Scalar)} (h : Expr.Scoped a names) :
    Expr.Scoped a (PutCut.clear names) := by
  intro m reg hm
  exact h m reg (List.mem_filter.mp hm).1

theorem scoped_nil (a : Agent) : Expr.Scoped a [] := by
  intro m reg hm; cases hm

theorem goodNext_of {a : Agent} {m : Emission}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor} (hm : m.actor = a)
    (hk : ∀ vs q, k vs = .ok q → Expr.Scoped a q.names) : GoodNext a (.emitGroup m [] k) := by
  intro h t k' he
  cases he
  exact ⟨rfl, hm, hk⟩

theorem goodNext_single {a : Agent} {e : Event} {d : AccessValue}
    {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hk : ∀ vs q, k vs = .ok q → Expr.Scoped a q.names) : GoodNext a (.emitGroup ⟨a, e, d⟩ [] k) :=
  goodNext_of rfl hk

theorem st_good {q : Cursor} {a : Agent} {args : List Argument} (hs : Expr.Scoped a q.names) :
    GoodRes a (q.resolveSt a args) := by
  intro n hn
  unfold Cursor.resolveSt at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; exact goodNext_single (fun vs q' hq => by cases hq; exact hs))

theorem ld_good {q : Cursor} {a : Agent} {args : List Argument} (hs : Expr.Scoped a q.names) :
    GoodRes a (q.resolveLd a args) := by
  intro n hn
  unfold Cursor.resolveLd at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; refine goodNext_single (fun vs q' hq => ?_))
  all_goals
    repeat' (first | (cases hq; done) | split at hq)
    all_goals (cases hq; exact hs)

theorem wait_good {q : Cursor} {a : Agent} {rel : Comm.Relation} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} (hs : Expr.Scoped a q.names) :
    GoodRes a (q.resolveWait a rel args layout) := by
  intro n hn
  unfold Cursor.resolveWait at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; exact goodNext_single (fun vs q' hq => by cases hq; exact hs))

theorem barrier_good {q : Cursor} {s : Statement} {a : Agent} (hs : Expr.Scoped a q.names) :
    GoodRes a (q.resolveBlockBarrier s a) := by
  intro n hn
  unfold Cursor.resolveBlockBarrier at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn; exact goodNext_single (fun vs q' hq => by
    cases hq; exact scoped_int hs))

theorem nextRelease_actor {x : BlocksCut.Site} {a : Agent} {release : Bool} {j : Nat}
    {m : Emission} (h : x.nextRelease a release j = some m) : m.actor = a := by
  unfold BlocksCut.Site.nextRelease at h
  split at h
  · simp only [BlocksCut.Site.releases, List.getElem?_map, Option.map_eq_some_iff] at h
    obtain ⟨_, _, rfl⟩ := h
    rfl
  · cases h

theorem rendezvous_good {q : Cursor} {s : Statement} {a : Agent} {release : Bool} {n : Name}
    (hs : Expr.Scoped a q.names) : GoodRes a (q.resolveRendezvous s a release n) := by
  intro x hx
  unfold Cursor.resolveRendezvous at hx
  simp only [bind, Except.bind, pure, Except.pure] at hx
  repeat' (first | (cases hx; done) | split at hx)
  · cases hx
    exact goodNext_of (nextRelease_actor ‹_›) (fun vs q' hq => by cases hq; exact scoped_int hs)
  · cases hx
    exact goodNext_single (fun vs q' hq => by cases hq; exact scoped_int (scoped_int hs))

theorem guard_good {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {cond : Value}
    (hs : Expr.Scoped a q.names) : GoodRes a (resolveGuard q s a layout cond) := by
  intro n hn
  unfold resolveGuard at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals
    unfold Cursor.guardCut at hn
    simp only [bind, Except.bind, pure, Except.pure] at hn
    repeat' (first | (cases hn; done) | split at hn)
    all_goals (cases hn; refine goodNext_single (fun vs q' hq => ?_))
    all_goals
      unfold result at hq
      repeat' (first | (cases hq; done) | split at hq)
      all_goals (try simp only [bind, Except.bind] at hq)
      all_goals (repeat' (first | (cases hq; done) | split at hq))
      all_goals (cases hq; exact hs)

theorem step_scoped {a : Agent} {f g : Expr.Frame} {n : Name} {x : Value}
    (hs : Expr.Scoped a f.names) (h : Expr.step f (.assign (.variable n) x) = .ok g) :
    Expr.Scoped a g.names := by
  simp only [Expr.step, bind, Except.bind] at h
  split at h
  · cases h
  unfold assign at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (first | (cases h; done) | split at h)
  all_goals (cases h)
  all_goals (refine scoped_cons ?_ hs; intro r hr)
  all_goals first
    | (cases hr; done)
    | (subst hr; first
        | contradiction
        | exact ‹∀ view : Expr.Region, Expr.Scalar.region _ = Expr.Scalar.region view → False› _ rfl
        | simp_all)

theorem atomAdd_good {a : Agent} {p : Addr} {scope sem : String} {delta : BitVec 32}
    {k : BitVec 32 → Except String Cursor} {n : Next (Except String Cursor)}
    (hk : ∀ w q, k w = .ok q → Expr.Scoped a q.names)
    (h : CursorEvent.atomAdd a p scope sem delta k = some n) : GoodNext a n := by
  unfold CursorEvent.atomAdd at h
  simp only [bind, Option.bind, pure] at h
  repeat' (first | (cases h; done) | split at h)
  all_goals (cases h; refine goodNext_single (fun vs q' hq => ?_))
  all_goals
    unfold result at hq
    repeat' (first | (cases hq; done) | split at hq)
    all_goals (try simp only [bind, Except.bind, pure, Except.pure] at hq)
    all_goals (repeat' (first | (cases hq; done) | split at hq))
    all_goals exact hk _ _ hq

theorem atomCut_good {q : Cursor} {s : Statement} {a : Agent} {p : Addr} {scope sem : String}
    {delta : BitVec 32} {n : Next (Except String Cursor)} (hs : Expr.Scoped a q.names)
    (h : q.atomCut s a p scope sem delta = some n) : GoodNext a n := by
  unfold Cursor.atomCut at h
  split at h
  · exact atomAdd_good (fun w q' hq => by cases hq; exact hs) h
  · refine atomAdd_good (fun w q' hq => ?_) h
    simp only [bind, Except.bind, pure, Except.pure] at hq
    repeat' (first | (cases hq; done) | split at hq)
    all_goals (cases hq; exact step_scoped (f := q.frame (.single default)) hs ‹_›)
  · cases h

theorem atom_good {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {layout : Addr → Option Frontend.SignalRegion.Reading} (hs : Expr.Scoped a q.names) :
    GoodRes a (resolveAtom q s a args layout) := by
  intro n hn
  unfold resolveAtom at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn)
  all_goals (rename_i h; first
    | exact atomAdd_good (fun w q' hq => by cases hq; exact hs) h
    | exact atomCut_good hs h)

theorem toScalar_not_region {c : VeriTile.Triton.MemCell} {v : Expr.Scalar}
    (h : PutCut.toScalar c = some v) : ∀ r, v ≠ .region r := by
  unfold PutCut.toScalar at h
  split at h <;> cases h <;> intro r hr <;> cases hr

theorem putNext_scoped {q : Cursor} {s : Statement} {a : Agent} (hs : Expr.Scoped a q.names)
    (k : Nat) (v : Option Expr.Scalar) (hv : ∀ r, v ≠ some (.region r)) :
    Expr.Scoped a (q.putNext s k v).names := by
  simp only [Cursor.putNext, PutCut.bind]
  cases v with
  | none => exact scoped_int (scoped_clear hs)
  | some v => exact scoped_int (scoped_cons (fun r h => hv r (by rw [h])) (scoped_clear hs))

theorem loadResult_good {a : Agent} {again : Option Expr.Scalar → Cursor}
    (hag : ∀ v, (∀ r, v ≠ some (.region r)) → Expr.Scoped a (again v).names) :
    ∀ vs q, PutCut.loadResult again vs = .ok q → Expr.Scoped a q.names := by
  intro vs q hq
  unfold PutCut.loadResult at hq
  repeat' (first | (cases hq; done) | split at hq)
  cases hq
  exact hag _ (fun r h => toScalar_not_region ‹_› r (Option.some.inj h))

theorem putStep_good {a : Agent} {P : PutCut.Plan} {lane k : Nat} {value : Option Expr.Scalar}
    {again : Nat → Option Expr.Scalar → Cursor} {done : Cursor}
    (hag : ∀ k v, (∀ r, v ≠ some (.region r)) → Expr.Scoped a (again k v).names)
    (hd : Expr.Scoped a done.names) : GoodRes a (PutCut.step a P lane k value again done) := by
  intro n hn
  unfold PutCut.step at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn)
  all_goals first
    | exact goodNext_single (loadResult_good (hag _))
    | exact goodNext_single (fun vs q' hq => by cases hq; exact hag _ _ (fun r h => by cases h))
    | exact goodNext_single (fun vs q' hq => by cases hq; exact hd)
    | (refine goodNext_single (fun vs q' hq => ?_); cases hq; split
       · exact hag _ _ (fun r h => by cases h)
       · exact hd)

theorem putVecStep_good {a : Agent} {P : PutCut.Plan} {c lane k : Nat} {value : Option Expr.Scalar}
    {again : Nat → Option Expr.Scalar → Cursor} {done : Cursor}
    (hag : ∀ k v, (∀ r, v ≠ some (.region r)) → Expr.Scoped a (again k v).names)
    (hd : Expr.Scoped a done.names) : GoodRes a (PutVec.step a P c lane k value again done) := by
  intro n hn
  unfold PutVec.step at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn)
  all_goals first
    | exact goodNext_single (loadResult_good (hag _))
    | exact goodNext_single (fun vs q' hq => by cases hq; exact hag _ _ (fun r h => by cases h))
    | exact goodNext_single (fun vs q' hq => by cases hq; exact hd)
    | (refine goodNext_single (fun vs q' hq => ?_); cases hq; split
       · exact hag _ _ (fun r h => by cases h)
       · exact hd)

theorem put_good {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    (hs : Expr.Scoped a q.names) : GoodRes a (q.resolvePutWarp s a args) := by
  intro n hn
  unfold Cursor.resolvePutWarp at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals exact putStep_good (putNext_scoped hs) (scoped_clear hs) n hn

theorem putVec_good {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    (hs : Expr.Scoped a q.names) : GoodRes a (q.resolvePutWarpVec s a args) := by
  intro n hn
  unfold Cursor.resolvePutWarpVec at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals exact putVecStep_good (putNext_scoped hs) (scoped_clear hs) n hn

set_option maxHeartbeats 4000000 in
/-- UNSIGNED. **Every resolved cut is good**: a singleton group of the acting agent, whose
continuations keep the names scoped. -/
theorem resolveCut_good {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} (hs : Expr.Scoped a q.names) :
    GoodRes a (q.resolveCut s a layout) := by
  intro n hn
  unfold Cursor.resolveCut at hn
  split at hn
  all_goals first
    | (cases hn; done)
    | exact atom_good hs n hn
    | exact guard_good hs n hn
    | exact st_good hs n hn
    | exact ld_good hs n hn
    | exact wait_good hs n hn
    | exact barrier_good hs n hn
    | exact rendezvous_good hs n hn
    | (split at hn
       · exact putVec_good hs n hn
       · exact put_good hs n hn)

theorem emitActions_good (a : Agent) (ops : List Cursor.Action) :
    GoodNext a (Cursor.emitActions a ops) := by
  cases ops with
  | nil => exact goodNext_finish a
  | cons op tail =>
    cases op with
    | issue e v => exact goodNext_single (fun vs q hq => by cases hq; exact scoped_nil a)
    | copy p q =>
      refine goodNext_single (fun vs q' hq => ?_)
      repeat' (first | (cases hq; done) | split at hq)
      all_goals (cases hq; exact scoped_nil a)

/-- UNSIGNED. The cut after a walk is good when the walked frame's names are scoped. -/
theorem cutAfter_good {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame}
    (hs : Expr.Scoped ctx.agent f.names) : GoodRes ctx.agent (p.cutAfter ctx layout f) := by
  intro n hn
  unfold Cursor.cutAfter at hn
  split at hn
  · cases hn; exact goodNext_finish _
  · exact resolveCut_good hs n hn
  · cases hn
  · simp only [bind, Except.bind, pure, Except.pure] at hn
    split at hn
    · cases hn
    · cases hn; exact emitActions_good _ _

/-! ## The cut of a unit iteration -/

/-- Leaving an iteration's scope restores the names of the frame the iteration entered from. -/
theorem exitAt_names {f g : Expr.Frame} {i : Name} {v : Nat} {Rb ss : List Statement}
    {c q : Cursor} (h : Unroll.exitAt f g i v Rb ss c = .ok q) : q.names = f.names := by
  unfold Unroll.exitAt at h
  split at h
  · cases h; rfl
  · cases h

private theorem sizeOf_append_right_reach {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih =>
    simp only [List.cons_append, List.cons.sizeOf_spec]
    omega

/-- UNSIGNED. **The cut of a stop of the loop walk is good** when the walked frame's names are
scoped. At a unit iteration the site (or nested unit iteration, #2804 P5 option 1A) is resolved in
the iteration's scope, whose names stay scoped (`enter` binds the integer binder, `stmtsFx` keeps
scope), and every continuation leaves the scope with the names of the walked frame (`exitAt`). Any
other stop is `cutAfter_good`. -/
theorem cutIn_good {ctx : Worker} (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f : Expr.Frame}
    (hs : Expr.Scoped ctx.agent f.names) : GoodRes ctx.agent (Unroll.cutIn ctx layout p f) := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ sz ih =>
  intro n hn
  rw [Unroll.cutIn] at hn
  split at hn
  · rename_i s ss _ htodo
    split at hn
    · rename_i i v Rb t S hu
      split at hn
      · cases hn
      · split at hn
        · rename_i g hg
          have hgs : Expr.Scoped ctx.agent g.names :=
            (stmtsFx_sound_lib ctx (contractsSoundAt_libraryAt ctx) ha _).keeps _ _
              (scoped_int hs) hg
          by_cases ht : (Unroll.unitHead? p.signals t).isSome = Bool.true
          · simp only [ht, ↓reduceIte] at hn
            have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < sz := by
              have hspec := (Unroll.unitHead_spec hu).1
              have hle := sizeOf_append_right_reach Rb (t :: S)
              show sizeOf (t :: S) < sz
              rw [← hsz, htodo, hspec]
              have h1 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
                unfold Unroll.unit
                simp only [Statement.loop.sizeOf_spec]
                omega
              have h2 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) <
                  sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
                simp only [List.cons.sizeOf_spec]
                omega
              omega
            revert hn
            cases hr : Unroll.cutIn ctx layout (Cursor.start g (t :: S) p.signals) g with
            | error e => intro hn; cases hn
            | ok m =>
              intro hn; cases hn
              cases m with
              | finish => exact goodNext_finish _
              | emitGroup h t k =>
                obtain ⟨h1, h2, -⟩ := ih _ hlt hgs rfl _ hr h t k rfl
                intro h' t' k' he
                cases he
                refine ⟨h1, h2, fun vs q hq => ?_⟩
                change k vs >>= _ = _ at hq
                cases hkv : k vs with
                | error e => rw [hkv] at hq; cases hq
                | ok c =>
                  rw [hkv] at hq
                  rw [exitAt_names (show Unroll.exitAt _ _ _ _ _ _ c = .ok q from hq)]
                  exact hs
          · simp only [ht] at hn
            revert hn
            cases hr : (Cursor.start g S p.signals).resolveCut t ctx.agent layout with
            | error e => intro hn; cases hn
            | ok m =>
              intro hn; cases hn
              cases m with
              | finish => exact goodNext_finish _
              | emitGroup h t k =>
                obtain ⟨h1, h2, -⟩ := resolveCut_good hgs _ hr h t k rfl
                intro h' t' k' he
                cases he
                refine ⟨h1, h2, fun vs q hq => ?_⟩
                change k vs >>= _ = _ at hq
                cases hkv : k vs with
                | error e => rw [hkv] at hq; cases hq
                | ok c =>
                  rw [hkv] at hq
                  rw [exitAt_names (show Unroll.exitAt _ _ _ _ _ _ c = .ok q from hq)]
                  exact hs
        · cases hn
    · exact cutAfter_good hs n hn
  · exact cutAfter_good hs n hn

/-- UNSIGNED. **One step of the loop-walk program keeps the names scoped** and issues a singleton
group of the thread's own agent, at every cursor (`Unroll.walk_sound_lib`, field `keeps`). -/
theorem next_good {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (σ : DistState) (hs : Expr.Scoped ctx.agent p.names) :
    GoodNext ctx.agent ((Unroll.program ctx layout lib).next (.ok p) σ) := by
  show GoodNext ctx.agent (((Unroll.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walk ctx layout p lib).run (p.frame σ) with
  | error e => exact goodNext_finish _
  | ok fr =>
    obtain ⟨f, r⟩ := fr
    have hf : Expr.Scoped ctx.agent f.names :=
      (Unroll.walk_sound_lib hk ha layout p).fx.keeps (p.frame σ) f hs
        (by show Prod.fst <$> _ = _; rw [hr]; rfl)
    show GoodNext _ ((Unroll.cutIn ctx layout (Nested.resume p r) f).toOption.getD .finish)
    cases hc : Unroll.cutIn ctx layout (Nested.resume p r) f with
    | error e => exact goodNext_finish _
    | ok n => exact cutIn_good ha hf n hc

/-! ## Reachable program states of a loop-walk launch -/

/-- The invariant of a reachable program state of agent `a`: a ready cursor has scoped names, and
a waiting one holds a singleton group of `a` whose continuations have scoped names. -/
def CurGood (a : Agent) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → Expr.Scoped a p.names
  | .waiting h t k => t = [] ∧ h.actor = a ∧ ∀ vs p, k vs = .ok p → Expr.Scoped a p.names

/-- UNSIGNED. **Reachable states of a loop-walk program.** If agent `a` runs `Unroll.program` of a
worker acting as `a`, with a sound library, from a start whose names are scoped, every program
state it reaches satisfies `CurGood`, including the states inside a loop that hides a site. -/
theorem reach_good {l : Launch (Except String Cursor)} {a : Agent} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {lib : Ops.Library}
    (hprog : l.program a = Unroll.program ctx layout lib) (hag : ctx.agent = a)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (hst : ∀ pc, l.start a = some pc → ∀ p, pc = .ok p → Expr.Scoped a p.names)
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : PCReach l a c) : CurGood a c := by
  subst hag
  induction h with
  | start h => exact hst _ h
  | @next pc σ c _ hc ih =>
    rw [hprog] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := next_good hk ha layout σ (ih p rfl)
      revert hc hg
      generalize (Unroll.program ctx layout lib).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg h t k rfl
  | fire _ _ ih => exact fun p hp => ih.2.2 _ _ hp

/-- Every started agent of `l` runs `Unroll.program` of a worker acting as itself, with a sound
library, from a start whose names are scoped. -/
def UnrollStarts (l : Launch (Except String Cursor)) : Prop :=
  ∀ a pc, l.start a = some pc → (∀ p, pc = .ok p → Expr.Scoped a p.names) ∧
    ∃ ctx layout lib, l.program a = Unroll.program ctx layout lib ∧ ctx.agent = a ∧
      ContractsSoundAt ctx lib ∧ AllocsScoped ctx

/-- UNSIGNED. `reach_good` for every agent of a launch whose started agents run loop-walk
programs. -/
theorem unroll_reach_good {l : Launch (Except String Cursor)} (hall : UnrollStarts l) {a : Agent}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : PCReach l a c) : CurGood a c := by
  obtain ⟨pc, hs⟩ := pcReach_started h
  obtain ⟨-, ctx, layout, lib, hp, hag, hk, ha⟩ := hall a pc hs
  exact reach_good hp hag hk ha (fun pc' h' => (hall a pc' h').1) h

/-- UNSIGNED. **`SoundLaunch.footprints` at every reachable program state** of a launch whose
started agents run loop-walk programs (`Unroll.program_sound_lib`). -/
theorem unroll_footprints {l : Launch (Except String Cursor)} (hall : UnrollStarts l) :
    ∀ a pc, PCReach l a (.ready pc) → ((l.program a).segment pc).FootprintSound := by
  intro a pc h
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨-, ctx, layout, lib, hp, hag, hk, ha⟩ := hall a pc0 hs
  rw [hp]
  exact Unroll.program_sound_lib hk ha layout pc
    (fun p hp' => hag ▸ unroll_reach_good hall h p hp')

/-- UNSIGNED. **The group shape at every reachable program state**: every group is a singleton of
the waiting agent, so a `CASGroup` whose members act within that agent. -/
theorem unroll_groups {l : Launch (Except String Cursor)} (hall : UnrollStarts l) :
    ∀ a h t k, PCReach l a (.waiting h t k) → CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a h t k hr
  obtain ⟨h1, h2, -⟩ := unroll_reach_good hall hr
  subst h1
  refine ⟨.inl rfl, fun x hx => ?_⟩
  rw [List.mem_singleton] at hx
  subst hx
  rw [h2]
  exact within_self' a

/-- UNSIGNED. **`OwnActor`** for a launch whose started agents run loop-walk programs; the
`nestedPath` and `uniqueThreadPath` facts follow by `nestedPath_of_ownActor` and
`uniqueThreadPath_of_ownActor`. -/
theorem unroll_ownActor {l : Launch (Except String Cursor)} (hall : UnrollStarts l) :
    OwnActor l := by
  intro a h t k hr x hx
  obtain ⟨h1, h2, -⟩ := unroll_reach_good hall hr
  subst h1
  rw [List.mem_singleton] at hx
  subst hx
  exact h2

/-! ## Probe: a cursor inside the K23 `DD:67` loop

`loop67` is the `DD:67` loop of the generated K23 body after the F16 hoist, transcribed from
`GeneratedK23.if65 true` of the K23 pull request (#2918, not on main): it hides the `DD:68` store.
`q66` is the cursor at the loop and `q67` a cursor inside its iteration 0, before the hoisted
`DD:68` value. At both, the two disjuncts of the hypothesis of `Unroll.program_eq_nested` are
false (`#guard`), so the `Nested.program` reachability lemmas reach neither without assuming that
the two programs agree there; `probe_q67` applies `reach_good` from `q67`. -/

private abbrev vi (n : Name) : Value := .ident n
private abbrev bin (o : Binary) (a b : Value) : Value := .binary o a b
private def rd (n : Name) (is : List Value) : Value := .index n (is.map Index.atIndex)

/-- The hoisted `DD:68` value. -/
def v68 : Value :=
  rd `num_tokens_per_expert [bin .add (bin .mul (vi `tx) (vi `num_local_experts)) (vi `i)]
/-- `DD:68` after the hoist. -/
def st68 : Statement := .invoke `T.st [.pos (rd `per_expert_buffer [vi `rank, vi `i]),
  .pos (vi MemCut.valueName), .keyword `dst_pe (vi `tx)]
/-- `DD:67`, the loop over the local experts. -/
def loop67 : Statement :=
  .loop [`i] `T.serial [.pos (vi `num_local_experts)] [.assign (.variable MemCut.valueName) v68, st68]

/-- The cursor at the `DD:67` loop. -/
def q66 : Cursor := { names := [], fixed := [], floats := none, todo := [loop67] }
/-- A cursor inside iteration 0 of the `DD:67` loop. -/
def q67 : Cursor :=
  { names := [], fixed := [], floats := none,
    todo := [Unroll.unit `i 0 [.assign (.variable MemCut.valueName) v68, st68]] }

#guard Unroll.loopHides [] loop67
#guard Macro.anyNestedList (Unroll.loopHides q66.signals) q66.todo
#guard Macro.anyNestedList (Cursor.site q66.signals) q66.code
#guard Macro.anyNestedList (Unroll.loopHides q67.signals) q67.todo
#guard Macro.anyNestedList (Cursor.site q67.signals) q67.code

/-- UNSIGNED. **Probe.** An agent that runs `Unroll.program` and starts inside the `DD:67` loop
satisfies `CurGood` at every state it reaches. -/
theorem probe_q67 {l : Launch (Except String Cursor)} {a : Agent} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {lib : Ops.Library}
    (hprog : l.program a = Unroll.program ctx layout lib) (hag : ctx.agent = a)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (hst : ∀ pc, l.start a = some pc → pc = .ok q67)
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : PCReach l a c) : CurGood a c :=
  reach_good hprog hag hk ha (fun pc hpc p hp => by
    rw [hst pc hpc] at hp; cases hp; exact scoped_nil a) h

#axiomsClean resolveCut_good
#axiomsClean cutIn_good
#axiomsClean next_good
#axiomsClean reach_good
#axiomsClean unroll_footprints
#axiomsClean unroll_groups
#axiomsClean unroll_ownActor

#print axioms cutIn_good
#print axioms next_good
#print axioms reach_good
#print axioms unroll_reach_good
#print axioms unroll_footprints
#print axioms unroll_groups
#print axioms unroll_ownActor
#print axioms probe_q67

/-! ## Resolver-parametrized reachability and `T.put_block` arm (#2774 Phase 1 PR 1)

Extends `UnrollScopedReach` additively to any `res : CutResolver` whose resolved cuts keep names
scoped (`GoodRes`), and instantiates it for `Cursor.resolveCutWithPutBlock`. All existing
definitions and theorems above are untouched. -/

theorem putBlockStep_good {a : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → Cursor} {done : Cursor}
    (hag : ∀ k v, (∀ r, v ≠ some (.region r)) → Expr.Scoped a (again k v).names)
    (hd : Expr.Scoped a done.names) : GoodRes a (PutBlockCut.step a P es k value again done) := by
  intro n hn
  unfold PutBlockCut.step at hn
  simp only [pure, Except.pure] at hn
  repeat' (first | (cases hn; done) | split at hn)
  all_goals (cases hn)
  all_goals first
    | exact goodNext_single (loadResult_good (hag _))
    | exact goodNext_single (fun _ _ hq => by cases hq; exact hag _ _ (fun _ h => by cases h))
    | exact goodNext_single (fun _ _ hq => by cases hq; exact hd)

theorem putBlock_good {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    (hs : Expr.Scoped a q.names) : GoodRes a (q.resolvePutBlock s a args) := by
  intro n hn
  unfold Cursor.resolvePutBlock at hn
  simp only [bind, Except.bind, pure, Except.pure] at hn
  repeat' (first | cases hn | split at hn)
  all_goals exact putBlockStep_good (putNext_scoped hs) (scoped_clear hs) n hn

/-- UNSIGNED (#2774). `Cursor.resolveCutWithPutBlock` is good at every scoped cursor. -/
theorem resolveCutWithPutBlock_good {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} (hs : Expr.Scoped a q.names) :
    GoodRes a (q.resolveCutWithPutBlock s a layout) := by
  cases s with
  | invoke fn args =>
    by_cases hfn : fn = `T.put_block
    · subst hfn; exact putBlock_good hs
    · rw [Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by cases h; exact hfn rfl)]
      exact resolveCut_good hs
  | _ =>
    rw [Cursor.resolveCutWithPutBlock_other _ _ _ _ (fun _ h => by cases h)]
    exact resolveCut_good hs

/-- UNSIGNED (#2774). `cutAfterWith` is good for any good `res : CutResolver`. -/
theorem cutAfterWith_good {res : CutResolver}
    (hres : ∀ q s a layout, Expr.Scoped a q.names → GoodRes a (res q s a layout))
    {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} (hs : Expr.Scoped ctx.agent f.names) :
    GoodRes ctx.agent (p.cutAfterWith res ctx layout f) := by
  intro n hn
  unfold Cursor.cutAfterWith at hn
  split at hn
  · cases hn; exact goodNext_finish _
  · exact hres _ _ _ _ hs n hn
  · cases hn
  · simp only [bind, Except.bind, pure, Except.pure] at hn
    split at hn
    · cases hn
    · cases hn; exact emitActions_good _ _

/-- UNSIGNED (#2774). `cutInWith` is good for any good `res : CutResolver`. -/
theorem cutInWith_good {res : CutResolver}
    (hres : ∀ q s a layout, Expr.Scoped a q.names → GoodRes a (res q s a layout))
    {ctx : Worker} (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f : Expr.Frame}
    (hs : Expr.Scoped ctx.agent f.names) :
    GoodRes ctx.agent (Unroll.cutInWith res ctx layout p f) := by
  induction hsz : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ sz ih =>
  intro n hn
  rw [Unroll.cutInWith] at hn
  split at hn
  · rename_i s ss _ htodo
    split at hn
    · rename_i i v Rb t S hu
      split at hn
      · cases hn
      · split at hn
        · rename_i g hg
          have hgs : Expr.Scoped ctx.agent g.names :=
            (stmtsFx_sound_lib ctx (contractsSoundAt_libraryAt ctx) ha _).keeps _ _
              (scoped_int hs) hg
          by_cases ht : (Unroll.unitHead? p.signals t).isSome = Bool.true
          · simp only [ht, ↓reduceIte] at hn
            have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < sz := by
              have hspec := (Unroll.unitHead_spec hu).1
              have hle := sizeOf_append_right_reach Rb (t :: S)
              show sizeOf (t :: S) < sz
              rw [← hsz, htodo, hspec]
              have h1 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
                unfold Unroll.unit; simp only [Statement.loop.sizeOf_spec]; omega
              have h2 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) <
                  sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
                simp only [List.cons.sizeOf_spec]; omega
              omega
            revert hn
            cases hr : Unroll.cutInWith res ctx layout (Cursor.start g (t :: S) p.signals) g with
            | error e => intro hn; cases hn
            | ok m =>
              intro hn; cases hn
              cases m with
              | finish => exact goodNext_finish _
              | emitGroup h t k =>
                obtain ⟨h1, h2, -⟩ := ih _ hlt hgs rfl _ hr h t k rfl
                intro h' t' k' he; cases he
                refine ⟨h1, h2, fun vs q hq => ?_⟩
                change k vs >>= _ = _ at hq
                cases hkv : k vs with
                | error e => rw [hkv] at hq; cases hq
                | ok c =>
                  rw [hkv] at hq
                  rw [exitAt_names (show Unroll.exitAt _ _ _ _ _ _ c = .ok q from hq)]
                  exact hs
          · simp only [ht] at hn
            revert hn
            cases hr : res (Cursor.start g S p.signals) t ctx.agent layout with
            | error e => intro hn; cases hn
            | ok m =>
              intro hn; cases hn
              cases m with
              | finish => exact goodNext_finish _
              | emitGroup h t k =>
                obtain ⟨h1, h2, -⟩ := hres _ _ _ _ hgs _ hr h t k rfl
                intro h' t' k' he; cases he
                refine ⟨h1, h2, fun vs q hq => ?_⟩
                change k vs >>= _ = _ at hq
                cases hkv : k vs with
                | error e => rw [hkv] at hq; cases hq
                | ok c =>
                  rw [hkv] at hq
                  rw [exitAt_names (show Unroll.exitAt _ _ _ _ _ _ c = .ok q from hq)]
                  exact hs
        · cases hn
    · exact cutAfterWith_good hres hs n hn
  · exact cutAfterWith_good hres hs n hn

/-- UNSIGNED (#2774). One step of `Unroll.programWith res` keeps names scoped. -/
theorem nextWith_good {res : CutResolver}
    (hres : ∀ q s a layout, Expr.Scoped a q.names → GoodRes a (res q s a layout))
    {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (σ : DistState) (hs : Expr.Scoped ctx.agent p.names) :
    GoodNext ctx.agent ((Unroll.programWith res ctx layout lib).next (.ok p) σ) := by
  show GoodNext ctx.agent (((Unroll.walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
      Unroll.cutInWith res ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  cases hr : (Unroll.walkWith res ctx layout p lib).run (p.frame σ) with
  | error e => exact goodNext_finish _
  | ok fr =>
    obtain ⟨f, r⟩ := fr
    have hf : Expr.Scoped ctx.agent f.names :=
      (Unroll.walkWith_sound_lib res hk ha layout p).fx.keeps (p.frame σ) f hs
        (by show Prod.fst <$> _ = _; rw [hr]; rfl)
    show GoodNext _ ((Unroll.cutInWith res ctx layout (Nested.resume p r) f).toOption.getD .finish)
    cases hc : Unroll.cutInWith res ctx layout (Nested.resume p r) f with
    | error e => exact goodNext_finish _
    | ok n => exact cutInWith_good hres ha hf n hc

/-- UNSIGNED (#2774). Reachable states of `Unroll.programWith res`. -/
theorem reachWith_good {res : CutResolver}
    (hres : ∀ q s a layout, Expr.Scoped a q.names → GoodRes a (res q s a layout))
    {l : Launch (Except String Cursor)} {a : Agent} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {lib : Ops.Library}
    (hprog : l.program a = Unroll.programWith res ctx layout lib) (hag : ctx.agent = a)
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (hst : ∀ pc, l.start a = some pc → ∀ p, pc = .ok p → Expr.Scoped a p.names)
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : PCReach l a c) : CurGood a c := by
  subst hag
  induction h with
  | start h => exact hst _ h
  | @next pc σ c _ hc ih =>
    rw [hprog] at hc
    cases pc with
    | error e =>
      change Next.cursor (Next.finish : Next (Except String Cursor)) = some c at hc
      cases hc
    | ok p =>
      have hg := nextWith_good hres hk ha layout σ (ih p rfl)
      revert hc hg
      generalize (Unroll.programWith res ctx layout lib).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc; exact hg h t k rfl
  | fire _ _ ih => exact fun p hp => ih.2.2 _ _ hp

/-- Every started agent of `l` runs `Unroll.programWith res` of a worker acting as itself. -/
def UnrollStartsWith (res : CutResolver) (l : Launch (Except String Cursor)) : Prop :=
  ∀ a pc, l.start a = some pc → (∀ p, pc = .ok p → Expr.Scoped a p.names) ∧
    ∃ ctx layout lib, l.program a = Unroll.programWith res ctx layout lib ∧ ctx.agent = a ∧
      ContractsSoundAt ctx lib ∧ AllocsScoped ctx

theorem unrollWith_reach_good {res : CutResolver}
    (hres : ∀ q s a layout, Expr.Scoped a q.names → GoodRes a (res q s a layout))
    {l : Launch (Except String Cursor)} (hall : UnrollStartsWith res l) {a : Agent}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : PCReach l a c) : CurGood a c := by
  obtain ⟨pc, hs⟩ := pcReach_started h
  obtain ⟨-, ctx, layout, lib, hp, hag, hk, ha⟩ := hall a pc hs
  exact reachWith_good hres hp hag hk ha (fun pc' h' => (hall a pc' h').1) h

theorem unrollWith_footprints {res : CutResolver}
    (hres : ∀ q s a layout, Expr.Scoped a q.names → GoodRes a (res q s a layout))
    {l : Launch (Except String Cursor)} (hall : UnrollStartsWith res l) :
    ∀ a pc, PCReach l a (.ready pc) → ((l.program a).segment pc).FootprintSound := by
  intro a pc h
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨-, ctx, layout, lib, hp, hag, hk, ha⟩ := hall a pc0 hs
  rw [hp]
  exact Unroll.programWith_sound_lib res hk ha layout pc
    (fun p hp' => hag ▸ unrollWith_reach_good hres hall h p hp')

theorem unrollWith_groups {res : CutResolver}
    (hres : ∀ q s a layout, Expr.Scoped a q.names → GoodRes a (res q s a layout))
    {l : Launch (Except String Cursor)} (hall : UnrollStartsWith res l) :
    ∀ a h t k, PCReach l a (.waiting h t k) → CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a h t k hr
  obtain ⟨h1, h2, -⟩ := unrollWith_reach_good hres hall hr
  subst h1
  refine ⟨.inl rfl, fun x hx => ?_⟩
  rw [List.mem_singleton] at hx; subst hx; rw [h2]; exact within_self' a

theorem unrollWith_ownActor {res : CutResolver}
    (hres : ∀ q s a layout, Expr.Scoped a q.names → GoodRes a (res q s a layout))
    {l : Launch (Except String Cursor)} (hall : UnrollStartsWith res l) : OwnActor l := by
  intro a h t k hr x hx
  obtain ⟨h1, h2, -⟩ := unrollWith_reach_good hres hall hr
  subst h1
  rw [List.mem_singleton] at hx; subst hx; exact h2

/-! ### `PutBlock` 1-line corollaries -/

theorem cutInWithPutBlock_good {ctx : Worker} (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f : Expr.Frame}
    (hs : Expr.Scoped ctx.agent f.names) :
    GoodRes ctx.agent (Unroll.cutInWithPutBlock ctx layout p f) :=
  cutInWith_good (fun _ _ _ _ hs => resolveCutWithPutBlock_good hs) ha hs

theorem unrollWithPutBlock_footprints {l : Launch (Except String Cursor)}
    (hall : UnrollStartsWith Cursor.resolveCutWithPutBlock l) :
    ∀ a pc, PCReach l a (.ready pc) → ((l.program a).segment pc).FootprintSound :=
  unrollWith_footprints (fun _ _ _ _ hs => resolveCutWithPutBlock_good hs) hall

theorem unrollWithPutBlock_groups {l : Launch (Except String Cursor)}
    (hall : UnrollStartsWith Cursor.resolveCutWithPutBlock l) :
    ∀ a h t k, PCReach l a (.waiting h t k) → CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a :=
  unrollWith_groups (fun _ _ _ _ hs => resolveCutWithPutBlock_good hs) hall

theorem unrollWithPutBlock_ownActor {l : Launch (Except String Cursor)}
    (hall : UnrollStartsWith Cursor.resolveCutWithPutBlock l) : OwnActor l :=
  unrollWith_ownActor (fun _ _ _ _ hs => resolveCutWithPutBlock_good hs) hall

#axiomsClean resolveCutWithPutBlock_good
#axiomsClean cutInWithPutBlock_good
#axiomsClean unrollWithPutBlock_footprints
#axiomsClean unrollWithPutBlock_groups
#axiomsClean unrollWithPutBlock_ownActor

end VeriTile.Bench.DeepEP.UnrollScopedReach
