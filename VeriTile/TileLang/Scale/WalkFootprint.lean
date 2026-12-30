import VeriTile.TileLang.Scale.CursorLoop

/-! UNSIGNED (#2804, for K27 #2597). Footprint scoping of the TileScale walk.

`Fx.Sound` and `Segment.FootprintSound` constrain a segment's runs, not where its footprints
lie. The S4 segment step (`Dist.step.segment`) needs `AccessibleAt l.symm a p` for every
footprint cell `p`. This module bounds the footprints from above. It adds lemmas only; no
definition changes.

- `Home symm a names`: every buffer bound in `names` is `AccessibleAt symm a`. A selected
  cell keeps its view's space and region (`select_base`), and `AccessibleAt` depends on
  nothing else (`accessibleAt_of_base`), so every cell an expression may load in such a frame
  is accessible (`evalReads_home`).
- `FxHome symm a F`: `F` keeps `Home`, and in a `Home` frame its read and write footprints
  are accessible. It holds of every combinator of the executor (`ok_home`, `seq_home`,
  `cond_home`, `scope_home`, `iter_home`, `counterFx_home`), of expression statements
  (`stepFx_home`), of local allocations of a thread (`allocFx_home`, from `AllocsScoped`;
  allocations are never global), and of tile calls whose contracts have accessible
  footprints (`invokeFx_home`, under the named premise `ContractsHome`).
- **(a)** `stmtFx_home`, `stmtsFx_home`: every statement. `Unroll.walk_home`: the walk of
  `Unroll.walk` (every walk combinator: leaf, fail, seq, branch, evaluated-header loop
  `dynK`/`scopeW`/`iterCont`, the pending write-back, and `Nested.flat`).
  `Unroll.program_segment_home`: every footprint cell of the program's segment at a cursor
  whose names are `Home` is `AccessibleAt`.
- **(b)** `toExecFrame_home`: every region of `ScaleArgs.toExecFrame` is `AccessibleAt symm`
  for an agent of the launch's rank when every tensor is a global region at that rank or on
  `symm` (`ScaleArgs.TensorsHome symm`, decided by `tensorsHomeB`). `ScaleArgs.Valid` does not
  constrain tensor spaces, so this premise is needed. `bindings_home`: the warp exchange cells
  are thread-local.

Scope: `ContractsHome` is a premise; `contractsHome_of_builders` reduces it to one
`BuilderHome` fact per library entry. No builder of `libraryAt` or `threadLibraryAt` is shown
to satisfy `BuilderHome` here. -/

namespace VeriTile.TileLang.Expr
open Lean VeriTile.Dist
open private lookupView from VeriTile.TileLang.DSL.Expr

/-- UNSIGNED (#2804). Every buffer bound in `names` is accessible to `a` under `symm`. -/
def Home (symm : Triton.RegionName → Bool) (a : Agent) (names : List (Name × Scalar)) : Prop :=
  ∀ n r, (n, Scalar.region r) ∈ names → AccessibleAt symm a r.base

/-- UNSIGNED (#2804). `AccessibleAt` depends only on the space and the region of a cell. -/
theorem accessibleAt_of_base {symm : Triton.RegionName → Bool} {a : Agent} {p q : Addr}
    (hs : q.space = p.space) (hr : q.region = p.region) (h : AccessibleAt symm a p) :
    AccessibleAt symm a q := by
  obtain ⟨qs, qr, qo⟩ := q
  obtain ⟨ps, pr, po⟩ := p
  simp only at hs hr
  subst hs hr
  exact h

/-- UNSIGNED (#2804). A selected view keeps its base's space and region. -/
theorem select_base {v d : Region} {subs : List Subscript} (h : v.select subs = .ok d) :
    d.base.space = v.base.space ∧ d.base.region = v.base.region := by
  unfold Region.select at h
  simp only [pure_bind] at h
  split at h
  · obtain ⟨r, -, h⟩ := bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨rfl, rfl⟩
  · cases h

theorem home_append {symm : Triton.RegionName → Bool} {a : Agent} {xs ys : List (Name × Scalar)}
    (hx : Home symm a xs) (hy : Home symm a ys) : Home symm a (xs ++ ys) := by
  intro n r hm
  rcases List.mem_append.1 hm with hm | hm
  · exact hx n r hm
  · exact hy n r hm

/-- UNSIGNED (#2804). A computable check of `Home`. -/
def homeB (symm : Triton.RegionName → Bool) (a : Agent) (names : List (Name × Scalar)) : Bool :=
  names.all fun e => match e.2 with
    | .region r => decide (AccessibleAt symm a r.base)
    | _ => Bool.true

theorem home_of_homeB {symm : Triton.RegionName → Bool} {a : Agent} {names : List (Name × Scalar)}
    (h : homeB symm a names = Bool.true) : Home symm a names := by
  intro n r hm
  have := List.all_eq_true.1 h _ hm
  simpa using this

section
variable {symm : Triton.RegionName → Bool} {a : Agent} {f : Frame}

private theorem lookupView_mem {n : Name} {r : Region} (h : lookupView f n = .ok r) :
    ∃ m, (m, Scalar.region r) ∈ f.names := by
  have hl : f.names.lookup n = some (.region r) := by
    revert h
    unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
    split <;> intro h <;> cases h; assumption
  clear h
  generalize f.names = l at hl
  induction l with
  | nil => simp at hl
  | cons x xs ih =>
    obtain ⟨k, w⟩ := x
    simp only [List.lookup] at hl
    split at hl
    · cases hl; exact ⟨k, by simp⟩
    · obtain ⟨m, hm⟩ := ih hl; exact ⟨m, by simp [hm]⟩

/-- UNSIGNED (#2804). In a `Home` frame, the cell `n[coords]` selects is accessible. -/
theorem indexCell_home (hs : Home symm a f.names) {n : Name} {coords : List Index} {p : Addr}
    (hp : p ∈ indexCell f n coords) : AccessibleAt symm a p := by
  unfold indexCell at hp
  split at hp
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hp
    subst hp
    simp only [bind, Except.bind] at hd
    split at hd
    · cases hd
    · rename_i view hv
      split at hd
      · cases hd
      · obtain ⟨m, hm⟩ := lookupView_mem hv
        obtain ⟨h1, h2⟩ := select_base hd
        exact accessibleAt_of_base h1 h2 (hs m view hm)
  · simp at hp

private theorem argReads_home {Q : Addr → Prop} : ∀ (args : List Argument),
    (∀ x : Value, sizeOf x < sizeOf args → ∀ p ∈ evalReads f x, Q p) →
    ∀ p ∈ argReads f args, Q p
  | [], _, p, hp => by simp [argReads] at hp
  | .pos x :: as, ih, p, hp => by
    simp only [argReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact ih x (by simp; omega) p hp
    · exact argReads_home as (fun y hy => ih y (by simp; omega)) p hp
  | .keyword k x :: as, ih, p, hp => by
    simp only [argReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact ih x (by simp; omega) p hp
    · exact argReads_home as (fun y hy => ih y (by simp; omega)) p hp

private theorem indexReads_home {Q : Addr → Prop} : ∀ (coords : List Index),
    (∀ x : Value, sizeOf x < sizeOf coords → ∀ p ∈ evalReads f x, Q p) →
    ∀ p ∈ indexReads f coords, Q p
  | [], _, p, hp => by simp [indexReads] at hp
  | .atIndex x :: xs, ih, p, hp => by
    simp only [indexReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact ih x (by simp; omega) p hp
    · exact indexReads_home xs (fun y hy => ih y (by simp; omega)) p hp
  | .slice lo hi :: xs, ih, p, hp => by
    simp only [indexReads, Set.mem_union] at hp
    rcases hp with (hp | hp) | hp
    · cases lo with
      | none => simp [optReads] at hp
      | some x => exact ih x (by simp; omega) p hp
    · cases hi with
      | none => simp [optReads] at hp
      | some x => exact ih x (by simp; omega) p hp
    · exact indexReads_home xs (fun y hy => ih y (by simp; omega)) p hp

/-- UNSIGNED (#2804). In a `Home` frame, every cell an expression may load is accessible. -/
theorem evalReads_home (hs : Home symm a f.names) :
    ∀ (v : Value), ∀ p ∈ evalReads f v, AccessibleAt symm a p := by
  intro v
  induction hn : sizeOf v using Nat.strong_induction_on generalizing v with
  | _ n ih =>
  have ih' : ∀ w, sizeOf w < sizeOf v → ∀ p ∈ evalReads f w, AccessibleAt symm a p :=
    fun w hw => ih _ (hn ▸ hw) w rfl
  clear ih hn
  intro p hp
  cases v
  case index m coords =>
    simp only [evalReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact indexReads_home coords (fun x hx => ih' x (by simp; omega)) p hp
    · exact indexCell_home hs hp
  case neg x => exact ih' x (by simp) p hp
  case «not» x => exact ih' x (by simp) p hp
  case binary o x y =>
    simp only [evalReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact ih' x (by simp; omega) p hp
    · exact ih' y (by simp) p hp
  case conditional x y z =>
    simp only [evalReads, Set.mem_union] at hp
    rcases hp with (hp | hp) | hp
    · exact ih' x (by simp; omega) p hp
    · exact ih' y (by simp; omega) p hp
    · exact ih' z (by simp) p hp
  case call c args => exact argReads_home args (fun x hx => ih' x (by simp; omega)) p hp
  all_goals simp [evalReads] at hp

private theorem indexReads_sub {n : Name} {coords : List Index} {p : Addr}
    (hp : p ∈ indexReads f coords) : p ∈ evalReads f (.index n coords) := by
  simp only [evalReads, Set.mem_union]; exact Or.inl hp

private theorem argReads_sub {c : Name} {args : List Argument} {p : Addr}
    (hp : p ∈ argReads f args) : p ∈ evalReads f (.call c args) := by
  simp only [evalReads]; exact hp

/-- UNSIGNED (#2804). The read footprint of an expression statement in a `Home` frame. -/
theorem stepReads_home (hs : Home symm a f.names) (s : Statement) :
    ∀ p ∈ stepReads f s, AccessibleAt symm a p := by
  intro p hp
  have hE := evalReads_home hs
  unfold stepReads at hp
  split at hp
  all_goals
    try simp only [Set.mem_union] at hp
    try rcases hp with hp | hp
  all_goals first
    | exact hE _ p hp
    | exact hE _ p (indexReads_sub (n := .anonymous) hp)
    | exact hE _ p (argReads_sub (c := .anonymous) hp)

/-- UNSIGNED (#2804). The write footprint of an expression statement in a `Home` frame. -/
theorem stepWrites_home (hs : Home symm a f.names) (s : Statement) :
    ∀ p ∈ stepWrites f s, AccessibleAt symm a p := by
  intro p hp
  unfold stepWrites at hp
  split at hp
  · exact indexCell_home hs hp
  · exact indexCell_home hs hp
  · simp at hp

end
end VeriTile.TileLang.Expr

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist Expr

/-- UNSIGNED (#2804). The cells a loop header may load in a `Home` frame. -/
theorem planReads_home {symm : Triton.RegionName → Bool} {a : Agent} {f : Frame}
    (hs : Home symm a f.names) (l : LoopForm) : ∀ p ∈ planReads f l, AccessibleAt symm a p := by
  intro p hp
  obtain ⟨v, -, hv⟩ := hp
  exact evalReads_home hs v p hv

/-- UNSIGNED (#2804). `F` keeps `Home`, and in a `Home` frame its footprints are accessible. -/
structure FxHome (symm : Triton.RegionName → Bool) (a : Agent) (F : Fx) : Prop where
  keeps : ∀ f f', Home symm a f.names → F.run f = .ok f' → Home symm a f'.names
  reads : ∀ f, Home symm a f.names → ∀ p ∈ F.reads f, AccessibleAt symm a p
  writes : ∀ f, Home symm a f.names → ∀ p ∈ F.writes f, AccessibleAt symm a p

namespace FxHome
variable {symm : Triton.RegionName → Bool} {a : Agent}

theorem ok_home : FxHome symm a Fx.ok :=
  ⟨fun f f' h hr => (by cases hr; exact h), fun _ _ p hp => (by simp [Fx.ok] at hp),
    fun _ _ p hp => (by simp [Fx.ok] at hp)⟩

theorem fail_home (e : String) : FxHome symm a (Fx.fail e) :=
  ⟨fun _ _ _ hr => (by cases hr), fun _ _ p hp => (by simp [Fx.fail] at hp),
    fun _ _ p hp => (by simp [Fx.fail] at hp)⟩

theorem seq_home {A B : Fx} (hA : FxHome symm a A) (hB : FxHome symm a B) :
    FxHome symm a (Fx.seq A B) where
  keeps f f' h hr := by
    obtain ⟨g, hg, hr⟩ := bind_ok hr
    exact hB.keeps g f' (hA.keeps f g h hg) hr
  reads f h p hp := by
    simp only [Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hA.reads f h p hp
    · split at hp
      · rename_i g hg; exact hB.reads g (hA.keeps f g h hg) p hp
      · simp at hp
  writes f h p hp := by
    simp only [Fx.seq, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hA.writes f h p hp
    · split at hp
      · rename_i g hg; exact hB.writes g (hA.keeps f g h hg) p hp
      · simp at hp

theorem cond_home {α : Type} {g : Frame → Except String α} {G : Frame → Set Addr}
    {k : α → Fx} (hG : ∀ f, Home symm a f.names → ∀ p ∈ G f, AccessibleAt symm a p)
    (hk : ∀ x, (∃ f, g f = .ok x) → FxHome symm a (k x)) : FxHome symm a (Fx.cond g G k) where
  keeps f f' h hr := by
    obtain ⟨x, hx, hr⟩ := bind_ok hr
    exact (hk x ⟨f, hx⟩).keeps f f' h hr
  reads f h p hp := by
    simp only [Fx.cond, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hG f h p hp
    · split at hp
      · rename_i x hx; exact (hk x ⟨f, hx⟩).reads f h p hp
      · simp at hp
  writes f h p hp := by
    simp only [Fx.cond] at hp
    split at hp
    · rename_i x hx; exact (hk x ⟨f, hx⟩).writes f h p hp
    · simp at hp

theorem scope_home {bs : List (Name × Scalar)} {body : Fx}
    (hbs : ∀ n r, (n, Scalar.region r) ∉ bs) (hb : FxHome symm a body) :
    FxHome symm a (Fx.scope bs body) where
  keeps f f' h hr := by
    obtain ⟨g, -, hr⟩ := bind_ok hr
    cases hr; exact h
  reads f h p hp := hb.reads _ (home_append (fun n r hm => absurd hm (hbs n r)) h) p hp
  writes f h p hp := hb.writes _ (home_append (fun n r hm => absurd hm (hbs n r)) h) p hp

theorem iter_home {β : Type} {k : β → Fx} :
    ∀ xs, (∀ x ∈ xs, FxHome symm a (k x)) → FxHome symm a (Fx.iter k xs)
  | [], _ => ok_home
  | x :: xs, hk => seq_home (hk x (by simp)) (iter_home xs fun y hy => hk y (by simp [hy]))

theorem counterFx_home {body : Fx} (h : FxHome symm a body) (cond : Value)
    (code : List Statement) : FxHome symm a (counterFx cond code body) := by
  unfold counterFx
  split
  · exact fail_home _
  · rename_i i bound _
    exact cond_home (fun f hs p hp => evalReads_home hs bound p hp) fun start _ =>
      iter_home _ fun k _ => seq_home h
        (cond_home (fun f hs p hp => evalReads_home hs bound p hp) fun _ _ => ok_home)

theorem stepFx_home (s : Statement) : FxHome symm a (stepFx s) where
  keeps f f' h hr := by
    obtain ⟨ns, w, rfl, -, -, hn⟩ := (step_congr f f.memory s (fun _ _ => rfl)).2.2 f' hr
    exact fun n r hm => h n r (hn n r hm)
  reads f h p hp := stepReads_home h s p hp
  writes f h p hp := stepWrites_home h s p hp

end FxHome

open FxHome

open private allocate_shape from VeriTile.TileLang.Exec.Footprint in
/-- UNSIGNED (#2804). A local allocation of an `AllocsScoped` worker binds an accessible,
non-global region and writes only accessible non-global cells of that region. -/
theorem allocFx_home {symm : Triton.RegionName → Bool} {ctx : Worker} (ha : AllocsScoped ctx)
    {alloc : Allocation} (hm : alloc ∈ ctx.allocs) (havocLocal : Bool := Bool.true) :
    FxHome symm ctx.agent (allocFx ctx alloc havocLocal) where
  keeps f f' h hr := by
    obtain ⟨-, hn⟩ := allocate_shape ctx f f' alloc havocLocal hr
    intro n r hmr
    rcases hn n r hmr with hmr | hb
    · exact h n r hmr
    · rw [hb]
      have hv := (ViewName.visible_iff_accessible _ _).1 (ha alloc hm)
      unfold AccessibleAt
      refine ⟨hv, ?_⟩
      simp only [Allocation.addr]
      cases alloc.form <;> trivial
  reads _ _ p hp := by
    simp only [allocFx] at hp
    have hs := allocWrites_space ctx alloc havocLocal hp
    have hv := (ViewName.visible_iff_accessible _ _).1 (ha alloc hm)
    unfold AccessibleAt
    refine ⟨?_, ?_⟩
    · show Accessible ctx.agent p.space
      rw [hs]; exact hv
    · rw [hs]
      simp only [Allocation.addr]
      cases alloc.form <;> trivial
  writes _ _ p hp := by
    simp only [allocFx] at hp
    have hs := allocWrites_space ctx alloc havocLocal hp
    have hv := (ViewName.visible_iff_accessible _ _).1 (ha alloc hm)
    unfold AccessibleAt
    refine ⟨?_, ?_⟩
    · show Accessible ctx.agent p.space
      rw [hs]; exact hv
    · rw [hs]
      simp only [Allocation.addr]
      cases alloc.form <;> trivial

/-- UNSIGNED (#2804). Named premise: every contract the executor builds with `lib` in a `Home`
frame has accessible footprints in every state. -/
def ContractsHome (symm : Triton.RegionName → Bool) (ctx : Worker) (lib : Ops.Library) : Prop :=
  ∀ f s k, Home symm ctx.agent f.names → contractFor ctx.toContext f s ctx.agent lib = .ok k →
    ∀ σ, ∀ p ∈ k.reads σ ∪ k.writes σ, AccessibleAt symm ctx.agent p

/-- UNSIGNED (#2804). A builder whose contracts, built from `Home` names, have accessible
footprints in every state. -/
def BuilderHome (symm : Triton.RegionName → Bool) (a : Agent) (B : Ops.Builder) : Prop :=
  ∀ names c k, Home symm a names → B a names c = .ok k →
    ∀ σ, ∀ p ∈ k.reads σ ∪ k.writes σ, AccessibleAt symm a p

/-- UNSIGNED (#2804). `ContractsHome` from one `BuilderHome` fact per library entry. -/
theorem contractsHome_of_builders {symm : Triton.RegionName → Bool} {ctx : Worker}
    {lib : Ops.Library}
    (h : ∀ n B, lib n = some B → BuilderHome symm ctx.agent B) : ContractsHome symm ctx lib := by
  intro f s k hs hk
  simp only [contractFor] at hk
  obtain ⟨call, -, hk⟩ := bind_ok hk
  split at hk
  · rename_i B hB
    exact h _ B hB f.names call k hs hk
  · cases hk

/-- UNSIGNED (#2804). A tile call: its contract's footprints, under `ContractsHome`. -/
theorem invokeFx_home {symm : Triton.RegionName → Bool} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (n : Name) (args : List Argument) :
    FxHome symm ctx.agent (invokeFx ctx (.invoke n args) lib) where
  keeps f f' h hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, -, hr⟩ := bind_ok hr
    split at hr <;> cases hr
    exact h
  reads f h p hp := by
    simp only [invokeFx] at hp
    split at hp
    · rename_i k hkb; exact hk f _ k h hkb f.memory p (Or.inl hp)
    · simp at hp
  writes f h p hp := by
    simp only [invokeFx] at hp
    split at hp
    · rename_i k hkb; exact hk f _ k h hkb f.memory p (Or.inr hp)
    · simp at hp

mutual
/-- UNSIGNED (#2804). **(a), statements.** Every statement keeps `Home`, and its footprints in
a `Home` frame are accessible, for a thread whose allocations are scoped and whose library's
contracts have accessible footprints. -/
theorem stmtFx_home {symm : Triton.RegionName → Bool} (ctx : Worker) {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (ha : AllocsScoped ctx) :
    ∀ (s : Statement), FxHome symm ctx.agent (stmtFx ctx s lib)
  | .assign dst x => by
    cases dst <;> cases x
    all_goals first
      | exact stepFx_home _
      | (simp only [stmtFx]
         split
         · rename_i al hfind
           exact allocFx_home ha (List.mem_of_find?_eq_some hfind) _
         · exact stepFx_home _)
  | .annotate .. => stepFx_home _
  | .update .. => stepFx_home _
  | .invoke n args => invokeFx_home hk n args
  | .ret .. => stepFx_home _
  | .kernel .. => stepFx_home _
  | .role .. => stepFx_home _
  | .assertStatic .. => stepFx_home _
  | .breakLoop => stepFx_home _
  | .continueLoop => stepFx_home _
  | .whileLoop cond code => counterFx_home (stmtsFx_home ctx hk ha code) cond code
  | .branch cond yes no => by
    refine cond_home (fun f hs p hp => evalReads_home hs cond p hp) fun r _ => ?_
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_home ctx hk ha no
      · exact stmtsFx_home ctx hk ha yes
    | _ => exact fail_home _
  | .loop bs iter args code => by
    simp only [stmtFx]
    split
    · rename_i l _
      refine cond_home (fun f hs p hp => planReads_home hs l p hp) fun plan ⟨f, hf⟩ => ?_
      exact iter_home plan fun b hb =>
        scope_home (loopPlan_integer hf b hb) (stmtsFx_home ctx hk ha code)
    · exact fail_home _

/-- UNSIGNED (#2804). **(a), statement lists.** -/
theorem stmtsFx_home {symm : Triton.RegionName → Bool} (ctx : Worker) {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (ha : AllocsScoped ctx) :
    ∀ (ss : List Statement), FxHome symm ctx.agent (stmtsFx ctx ss lib)
  | [] => ok_home
  | s :: ss => seq_home (stmtFx_home ctx hk ha s) (stmtsFx_home ctx hk ha ss)
end

end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec Expr FxHome

/-- UNSIGNED (#2804). The frame part of a walk keeps `Home` and has accessible footprints. -/
def WalkHome (symm : Triton.RegionName → Bool) (a : Agent) (W : Walk) : Prop := FxHome symm a W.fx

namespace WalkHome
variable {symm : Triton.RegionName → Bool} {a : Agent}

theorem leaf (chk : Frame → Except String Unit) (r : List Statement) :
    WalkHome symm a (Walk.leaf chk r) := by
  unfold WalkHome; rw [Walk.leaf_fx]
  exact cond_home (fun _ _ p hp => by simp at hp) fun _ _ => ok_home

theorem fail (e : String) : WalkHome symm a (Walk.fail e) := by
  unfold WalkHome; rw [Walk.fail_fx]; exact fail_home e

theorem seq {A : Fx} {W : Walk} (hA : FxHome symm a A) (hW : WalkHome symm a W) :
    WalkHome symm a (Walk.seq A W) := by
  unfold WalkHome; rw [Walk.seq_fx]; exact seq_home hA hW

theorem cond {α : Type} {g : Frame → Except String α} {G : Frame → Set Addr} {k : α → Walk}
    (hG : ∀ f, Home symm a f.names → ∀ p ∈ G f, AccessibleAt symm a p)
    (hk : ∀ x, (∃ f, g f = .ok x) → WalkHome symm a (k x)) :
    WalkHome symm a (Walk.cond g G k) := by
  unfold WalkHome; rw [Walk.cond_fx]; exact cond_home hG hk

end WalkHome

namespace LocalWord
open private store from VeriTile.TileLang.Scale.Cursor in
/-- UNSIGNED (#2804). The pending write-back stores only into the thread's own local cell. -/
theorem writeback_home {symm : Triton.RegionName → Bool} (ctx : Worker)
    (pending : Option LocalWord) :
    FxHome symm ctx.agent (writeback ctx pending) := by
  unfold writeback
  split
  · exact ok_home
  split
  · split
    · rename_i hth hsp
      refine ⟨fun f f' h hr => (by cases hr; exact h), fun _ _ p hp => (by simp [store] at hp),
        fun _ _ p hp => ?_⟩
      simp only [store, Set.mem_singleton_iff] at hp
      subst hp
      unfold AccessibleAt
      rw [hsp]
      simp [Accessible, Worker.agent, hth]
    · exact fail_home _
  · exact fail_home _
end LocalWord

/-- UNSIGNED (#2804). A cursor's own checked segment has accessible footprints. -/
theorem checkedEffect_home {symm : Triton.RegionName → Bool} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    FxHome symm ctx.agent (p.checkedEffect ctx layout lib) := by
  unfold Cursor.checkedEffect Cursor.effect
  refine seq_home ?_ (cond_home (fun _ _ q hq => by simp at hq) fun _ _ => ok_home)
  split
  · exact fail_home _
  · exact seq_home (LocalWord.writeback_home _ _) (stmtsFx_home ctx hk ha _)

/-- UNSIGNED (#2804). `Nested.flat` has accessible footprints. -/
theorem flat_home {symm : Triton.RegionName → Bool} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    WalkHome symm ctx.agent (Nested.flat ctx layout p lib) := by
  have h := checkedEffect_home (symm := symm) hk ha layout p
  refine ⟨fun f f' hs hr => ?_, h.reads, h.writes⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.keeps f g₀ hs hg₀

namespace Unroll

theorem home_enter {symm : Triton.RegionName → Bool} {a : Agent} {f : Frame}
    (h : Home symm a f.names)
    (i : Name) (v : Nat) : Home symm a (enter f i v).names := by
  intro n r hm
  simp only [enter, List.mem_cons] at hm
  rcases hm with hm | hm
  · simp at hm
  · exact h n r hm

/-- UNSIGNED (#2804). One iteration's scope walk. -/
theorem scopeW_home {symm : Triton.RegionName → Bool} {a : Agent} {i : Name} {v : Nat} {W : Walk}
    {κ : Frame → List Statement → Walk} (hW : WalkHome symm a W)
    (hκ : ∀ g r, WalkHome symm a (κ g r)) : WalkHome symm a (scopeW i v W κ) where
  keeps f f' h hr := by
    obtain ⟨fr, hfr, rfl⟩ := Walk.map_ok hr
    obtain ⟨gr, -, hk⟩ := bind_ok hfr
    exact (hκ gr.1 gr.2).keeps { f with memory := gr.1.memory } fr.1 h
      (by show Prod.fst <$> _ = _; rw [hk]; rfl)
  reads f h p hp := by
    simp only [Walk.fx, scopeW, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hW.reads _ (home_enter h i v) p hp
    · split at hp
      · rename_i gr _
        exact (hκ gr.1 gr.2).reads { f with memory := gr.1.memory } h p hp
      · simp at hp
  writes f h p hp := by
    simp only [Walk.fx, scopeW, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hW.writes _ (home_enter h i v) p hp
    · split at hp
      · rename_i gr _
        exact (hκ gr.1 gr.2).writes { f with memory := gr.1.memory } h p hp
      · simp at hp

/-- UNSIGNED (#2804). Every iteration walk of an evaluated-header loop. -/
theorem dynK_home {symm : Triton.RegionName → Bool} {a : Agent} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkHome symm a K)
    (hB : WalkHome symm a Wb) : ∀ vs, WalkHome symm a (dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => scopeW_home hB fun g r => by
      cases r with
      | nil => exact dynK_home hK hB vs
      | cons t S =>
        simp only [iterCont]
        split
        · exact WalkHome.cond (fun _ _ p hp => by simp at hp) fun _ _ => WalkHome.leaf _ _
        · exact WalkHome.fail _

/-- UNSIGNED (#2804). **(a), the walk.** The walk of a cursor keeps `Home`, and its footprints
in a `Home` frame are accessible. -/
theorem walk_home {symm : Triton.RegionName → Bool} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    WalkHome symm ctx.agent (walk ctx layout p lib) := by
  unfold walk
  split
  · refine WalkHome.seq (LocalWord.writeback_home _ _) ?_
    refine walkL_rec ctx p.signals (check ctx layout p) lib
      (fun W _ => WalkHome symm ctx.agent W)
      (fun s after _ => WalkHome.leaf _ _)
      (fun e _ => WalkHome.fail e)
      (fun s _ _ hK => WalkHome.seq (stmtFx_home ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK hB => WalkHome.cond (fun f hs q hq => planReads_home hs l q hq)
        fun vs _ => dynK_home hK hB vs)
      (WalkHome.leaf _ _) p.todo [] _ (WalkHome.leaf _ _)
    refine WalkHome.cond (fun f hs q hq => evalReads_home hs c q hq) fun v _ => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkHome.fail _
  · exact flat_home hk ha layout p

/-- UNSIGNED (#2804). **(a), the segment.** At a cursor whose names are `Home`, every cell of
the program segment's read and write footprints is `AccessibleAt symm`, in every state. With
`symm` the launch's `l.symm`, this is the accessibility half of `Dist.step.segment`'s `access`
premise. -/
theorem program_segment_home {symm : Triton.RegionName → Bool} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsHome symm ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hs : Home symm ctx.agent p.names) (σ : DistState) :
    ∀ q ∈ ((program ctx layout lib).segment (.ok p)).reads σ ∪
        ((program ctx layout lib).segment (.ok p)).writes σ, AccessibleAt symm ctx.agent q := by
  intro q hq
  have h := walk_home hk ha layout p
  rcases hq with hq | hq
  · exact h.reads { p.frame (.single default) with memory := σ } hs q hq
  · exact h.writes { p.frame (.single default) with memory := σ } hs q hq

end Unroll

/-! ## (b) The launch frame -/

namespace ScaleArgs

/-- UNSIGNED (#2804). Every tensor of `args` is a global region at `args.rank` or on the
symmetric heap `symm` (for a launch, its `l.symm`). -/
def TensorsHome (symm : Triton.RegionName → Bool) (args : ScaleArgs) : Prop :=
  ∀ n r, (n, Scalar.region r) ∈ args.tensors →
    ∃ q, r.base.space = .global q ∧ (q = args.rank ∨ symm r.base.region = Bool.true)

/-- UNSIGNED (#2804). A computable check of `TensorsHome`. -/
def tensorsHomeB (symm : Triton.RegionName → Bool) (args : ScaleArgs) : Bool :=
  args.tensors.all fun e => match e.2 with
    | .region r => match r.base.space with
      | .global q => q == args.rank || symm r.base.region
      | _ => Bool.false
    | _ => Bool.true

theorem tensorsHome_of_B {symm : Triton.RegionName → Bool} {args : ScaleArgs}
    (h : args.tensorsHomeB symm = Bool.true) : args.TensorsHome symm := by
  intro n r hm
  have := List.all_eq_true.1 h _ hm
  simp only at this
  revert this
  cases hsp : r.base.space <;> simp

/-- UNSIGNED (#2804). **(b).** Every region of `toExecFrame` is `AccessibleAt symm` for every
agent of the launch's rank, when the tensors are at that rank or on the symmetric heap `symm`. -/
theorem toExecFrame_home {symm : Triton.RegionName → Bool} {args : ScaleArgs}
    {s : DistState} {fl : Option Expr.Floats} {f : Frame} (h : args.toExecFrame s fl = .ok f)
    (ht : args.TensorsHome symm) {a : Agent} (hra : a.rankOf = args.rank) :
    Home symm a f.names := by
  unfold toExecFrame at h
  split at h
  · cases h
  split at h
  · cases h
  cases h
  intro n r hm
  rcases List.mem_append.1 hm with hm | hm
  · have := (List.of_mem_zip hm).2
    simp at this
  · obtain ⟨q, hsp, hq⟩ := ht n r hm
    unfold AccessibleAt
    rw [hsp]
    refine ⟨accessible_global a q, ?_⟩
    rcases hq with rfl | hq
    · exact .inl hra.symm
    · exact .inr hq

end ScaleArgs

/-- UNSIGNED (#2804). The warp exchange cells (`WarpShuffle.bindings`) of thread `t` of CTA `c`
are its own local cells. -/
theorem bindings_home (symm : Triton.RegionName → Bool) (c : Cta) (g t sites bound : Nat) :
    Home symm (.thread c g t) (WarpShuffle.bindings c t sites bound) := by
  intro n r hm
  simp only [WarpShuffle.bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq,
    List.not_mem_nil, or_false] at hm
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> simp [AccessibleAt, Accessible]

end VeriTile.TileLang.Scale
