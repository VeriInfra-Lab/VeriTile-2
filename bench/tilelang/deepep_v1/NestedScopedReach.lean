import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.SoundAt
import bench.tilelang.deepep_v1.ReachWrap
import bench.tilelang.deepep_v1.UnrollScopedReach
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.DeepEP.NestedScopedReach
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.DeepEP.UnrollScopedReach (GoodNext GoodRes goodNext_finish scoped_cons scoped_int
  scoped_clear scoped_nil resolveCut_good emitActions_good cutAfter_good)
open private resolveAtom resolveGuard from VeriTile.TileLang.Scale.Cursor
open private result from VeriTile.TileLang.Scale.CursorEvent
open private assign from VeriTile.TileLang.DSL.Expr

/-! ## Resolved cuts

The program-independent resolver lemmas (`GoodNext` through `cutAfter_good`) are imported from
`UnrollScopedReach` (#2957 follow-up F1); this module keeps only the `Nested.program` part. -/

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

#axiomsClean next_good
#axiomsClean reach_good
#axiomsClean nested_footprints
#axiomsClean nested_groups
#axiomsClean nested_nestedPath
#axiomsClean nested_uniqueThreadPath

#print axioms next_good
#print axioms reach_good
#print axioms nested_footprints
#print axioms nested_groups
#print axioms nested_nestedPath
#print axioms nested_uniqueThreadPath

end VeriTile.Bench.DeepEP.NestedScopedReach
