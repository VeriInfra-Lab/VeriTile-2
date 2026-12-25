import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.SoundAt
import bench.tilelang.deepep_v1.ReachWrap
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.DeepEP.NestedScopedReach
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
theorem cutAfter_good {ctx : Worker} {p : Cursor} {r : List Statement}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame}
    (hs : Expr.Scoped ctx.agent f.names) :
    GoodRes ctx.agent ((Nested.resume p r).cutAfter ctx layout f) := by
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

/-- UNSIGNED. **One step of the nested-site program keeps the names scoped** and issues a
singleton group of the thread's own agent (`Nested.walk_sound_lib`, field `keeps`). -/
theorem next_good {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) {p : Cursor}
    (σ : DistState) (hs : Expr.Scoped ctx.agent p.names) :
    GoodNext ctx.agent ((Nested.program ctx layout lib).next (.ok p) σ) := by
  show GoodNext ctx.agent (((Nested.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (Nested.resume p fr.2).cutAfter ctx layout fr.1).toOption.getD .finish)
  cases hr : (Nested.walk ctx layout p lib).run (p.frame σ) with
  | error e => exact goodNext_finish _
  | ok fr =>
    obtain ⟨f, r⟩ := fr
    have hf : Expr.Scoped ctx.agent f.names :=
      (Nested.walk_sound_lib hk ha layout p).fx.keeps (p.frame σ) f hs
        (by show Prod.fst <$> _ = _; rw [hr]; rfl)
    cases hc : (Nested.resume p r).cutAfter ctx layout f with
    | error e =>
      show GoodNext _ (((Nested.resume p r).cutAfter ctx layout f).toOption.getD .finish)
      rw [hc]; exact goodNext_finish _
    | ok n =>
      show GoodNext _ (((Nested.resume p r).cutAfter ctx layout f).toOption.getD .finish)
      rw [hc]; exact cutAfter_good hf n hc

/-! ## Reachable program states of a nested-site launch -/

/-- The invariant of a reachable program state of agent `a`: a ready cursor has scoped names, and
a waiting one holds a singleton group of `a` whose continuations have scoped names. -/
def CurGood (a : Agent) : VeriTile.Dist.Cursor (Except String Cursor) → Prop
  | .ready pc => ∀ p, pc = .ok p → Expr.Scoped a p.names
  | .waiting h t k => t = [] ∧ h.actor = a ∧ ∀ vs p, k vs = .ok p → Expr.Scoped a p.names

/-- UNSIGNED. **Reachable states of a nested-site program.** If agent `a` runs the nested-site
program of a worker acting as `a`, with a sound library, from a start whose names are scoped,
every program state it reaches satisfies `CurGood`. -/
theorem reach_good {l : Launch (Except String Cursor)} {a : Agent} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {lib : Ops.Library}
    (hprog : l.program a = Nested.program ctx layout lib) (hag : ctx.agent = a)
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
      generalize (Nested.program ctx layout lib).next (.ok p) σ = n
      intro hc hg
      cases n with
      | finish => cases hc
      | emitGroup h t k =>
        cases hc
        exact hg h t k rfl
  | fire _ _ ih => exact fun p hp => ih.2.2 _ _ hp

/-- Every started agent of `l` runs a nested-site program of a worker acting as itself, with a
sound library, from a start whose names are scoped.

Reuse caveat: this fails for a launch whose thread map also starts agents under the wrong warp
index (for example the unpatched K24 `genThreads`, which admits `.thread ⟨r, [0]⟩ _ tx`): such an
agent starts at a TileScale thread-identity error and runs the blocked program, not
`Nested.program`. Launches built with `Nested.threadLaunchAtCells` meet it by `rfl`; launches
built with `WarpOps.threadLaunch` need their own `program` equation. -/
def NestedStarts (l : Launch (Except String Cursor)) : Prop :=
  ∀ a pc, l.start a = some pc → (∀ p, pc = .ok p → Expr.Scoped a p.names) ∧
    ∃ ctx layout lib, l.program a = Nested.program ctx layout lib ∧ ctx.agent = a ∧
      ContractsSoundAt ctx lib ∧ AllocsScoped ctx

theorem nested_reach_good {l : Launch (Except String Cursor)} (hall : NestedStarts l) {a : Agent}
    {c : VeriTile.Dist.Cursor (Except String Cursor)} (h : PCReach l a c) : CurGood a c := by
  obtain ⟨pc, hs⟩ := pcReach_started h
  obtain ⟨-, ctx, layout, lib, hp, hag, hk, ha⟩ := hall a pc hs
  exact reach_good hp hag hk ha (fun pc' h' => (hall a pc' h').1) h

/-- UNSIGNED. **`SoundLaunch.footprints` at every reachable program state** of a launch whose
started agents run nested-site programs (`Nested.program_sound_lib`). -/
theorem nested_footprints {l : Launch (Except String Cursor)} (hall : NestedStarts l) :
    ∀ a pc, PCReach l a (.ready pc) → ((l.program a).segment pc).FootprintSound := by
  intro a pc h
  obtain ⟨pc0, hs⟩ := pcReach_started h
  obtain ⟨-, ctx, layout, lib, hp, hag, hk, ha⟩ := hall a pc0 hs
  rw [hp]
  exact Nested.program_sound_lib hk ha layout pc (fun p hp' => hag ▸ nested_reach_good hall h p hp')

theorem within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- UNSIGNED. **`SoundLaunch.groups` at every reachable program state**: every group is a
singleton of the waiting agent. -/
theorem nested_groups {l : Launch (Except String Cursor)} (hall : NestedStarts l) :
    ∀ a h t k, PCReach l a (.waiting h t k) → CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a := by
  intro a h t k hr
  obtain ⟨h1, h2, -⟩ := nested_reach_good hall hr
  subst h1
  refine ⟨.inl rfl, fun x hx => ?_⟩
  rw [List.mem_singleton] at hx
  subst hx
  rw [h2]
  exact within_self a

/-- Every occurrence of a run is on the source path of its own owner. -/
theorem nested_program_owner {l : Launch (Except String Cursor)} (hall : NestedStarts l)
    {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run l (l.initial σ) sched f) {o : Occurrence} (ho : o ∈ f.history) {a : Agent}
    (ha : o.program? = some a) : a = o.owner := by
  cases o with
  | segment b rd wr =>
    simp only [Occurrence.program?, Option.some.injEq] at ha
    exact ha.symm
  | issued b x =>
    simp only [Occurrence.program?, Option.some.injEq] at ha
    subst ha
    obtain ⟨h, t, k, hr, hx⟩ := (run_reach run).2 _ ho
    obtain ⟨h1, h2, -⟩ := nested_reach_good hall hr
    subst h1
    rw [List.mem_singleton] at hx
    subst hx
    exact h2.symm
  | delivered => simp [Occurrence.program?] at ha

/-- UNSIGNED. **`SoundLaunch.nestedPath`** for a launch whose started agents run nested-site
programs. -/
theorem nested_nestedPath {l : Launch (Except String Cursor)} (hall : NestedStarts l) :
    ∀ s sched f, Run l (l.initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner := by
  intro s sched f run x hx y hy a h1 h2
  rw [← nested_program_owner hall run hx h1, ← nested_program_owner hall run hy h2]
  exact .inl (within_self a)

/-- UNSIGNED. **`SoundLaunch.uniqueThreadPath`** for a launch whose started agents run
nested-site programs. -/
theorem nested_uniqueThreadPath {l : Launch (Except String Cursor)} (hall : NestedStarts l) :
    ∀ s sched f, Run l (l.initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b := by
  intro s sched f run x hx y hy c g t hxo hyo a b h1 h2
  rw [nested_program_owner hall run hx h1, nested_program_owner hall run hy h2, hxo, hyo]

#axiomsClean resolveCut_good
#axiomsClean next_good
#axiomsClean reach_good
#axiomsClean nested_footprints
#axiomsClean nested_groups
#axiomsClean nested_nestedPath
#axiomsClean nested_uniqueThreadPath

#print axioms resolveCut_good
#print axioms next_good
#print axioms reach_good
#print axioms nested_footprints
#print axioms nested_groups
#print axioms nested_nestedPath
#print axioms nested_uniqueThreadPath

end VeriTile.Bench.DeepEP.NestedScopedReach
