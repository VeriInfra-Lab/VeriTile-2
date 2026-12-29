import VeriTile.TileLang.Scale.CursorLoop
import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.PutBlockCut

/-! UNSIGNED (#2774 Phase 1 PR 1, Option B). Resolver-parametrized cursor, nested-branch,
loop-unrolling, and per-thread launch entry points, plus 1-line `*WithPutBlock` instantiations
extending `Cursor.resolveCut` with `T.put_block` (`Cursor.resolveCutWithPutBlock`).

Leaves `Cursor.lean`, `CursorNested.lean`, `CursorLoop.lean`, `SoundAt.lean`, `ThreadLaunch.lean`,
`NestedLaunchAt.lean`, `UniformCells.lean`, `SyncCut.lean`, `PutCut.lean`, `PutVecCut.lean`, and
`Params.lean` completely untouched (0 overlap with `FrozenDefinitions.tsv` or `#2887`'s 548 names). -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-- A cut resolver takes a cursor at the site's remainder, the site statement, the acting agent,
and the signal layout, and returns the next distributed event (without reading `DistState`). -/
abbrev CutResolver :=
  Cursor → Statement → Agent → (Addr → Option Frontend.SignalRegion.Reading) →
    Except String (Next (Except String Cursor))

private theorem fx_ext' {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private def blocked' (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

private theorem resume_rest' (p : Cursor) : (Nested.resume p p.rest).rest = p.rest := by
  cases h : p.rest with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.site p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [Cursor.rest_head h])

private theorem leaf_ok' {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok' {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem sizeOf_append_right' {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

/-! ## 1. `Cursor` layer -/

namespace Cursor

/-- `Cursor.cutAfter` parametrized by a cut resolver `res`. -/
noncomputable def cutAfterWith (res : CutResolver) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.rest with
  | none, [] => .ok .finish
  | none, s :: ss => res (start f ss p.signals) s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return emitActions ctx.agent ops

/-- Resolving a cut reads no memory, for any `res`. -/
theorem cutAfterWith_memory (res : CutResolver) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    p.cutAfterWith res ctx layout { f with memory := σ } = p.cutAfterWith res ctx layout f := rfl

/-- At `res := Cursor.resolveCut`, `cutAfterWith` is definitionally `Cursor.cutAfter`. -/
theorem cutAfterWith_resolveCut (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    p.cutAfterWith Cursor.resolveCut ctx layout f = p.cutAfter ctx layout f := rfl

/-- `Cursor.checkedEffect` parametrized by `res`. -/
noncomputable def checkedEffectWith (res : CutResolver) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx :=
  Fx.seq (p.effect ctx lib) (Fx.cond (p.cutAfterWith res ctx layout) (fun _ => ∅) (fun _ => Fx.ok))

theorem checkedEffectWith_sound_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (p.checkedEffectWith res ctx layout lib).Sound ctx :=
  Fx.seq_sound (p.effect_sound_lib hk ha) (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩)
    (fun _ _ => Fx.ok_sound _))

/-- `Cursor.program` parametrized by `res`. -/
noncomputable def programWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (p.checkedEffectWith res ctx layout lib).segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (p.effect ctx lib).run (p.frame σ) >>= p.cutAfterWith res ctx layout).toOption.getD .finish

theorem programWith_resolveCut (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    programWith Cursor.resolveCut ctx layout = Cursor.program ctx layout := rfl

theorem programWith_sound_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWith res ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWith]
  | ok p => exact (p.checkedEffectWith_sound_lib res hk ha layout).segment _ (hs p rfl)

theorem programWith_run (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWith res ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ (p.effect ctx lib).run (p.frame σ) = .ok f ∧ f.memory = τ ∧
      p.cutAfterWith res ctx layout f = .ok ((programWith res ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((p.checkedEffectWith res ctx layout lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hc : (p.checkedEffectWith res ctx layout lib).run (p.frame σ) with
    | error _ => rw [hc] at h; cases h
    | ok f =>
      rw [hc] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨x, hx, h1⟩ := Expr.bind_ok hc
      obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
      have hxf : x = f := Except.ok.inj h2
      subst hxf
      refine ⟨p, x, rfl, hx, hm, ?_⟩
      show p.cutAfterWith res ctx layout x = Except.ok
        (((p.effect ctx lib).run (p.frame σ) >>= p.cutAfterWith res ctx layout).toOption.getD .finish)
      rw [hx]
      show p.cutAfterWith res ctx layout x = Except.ok ((p.cutAfterWith res ctx layout x).toOption.getD .finish)
      rw [he]; rfl

/-! ### `Cursor` `PutBlock` instantiations -/

noncomputable abbrev cutAfterWithPutBlock (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :=
  p.cutAfterWith Cursor.resolveCutWithPutBlock ctx layout f

noncomputable abbrev checkedEffectWithPutBlock (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  p.checkedEffectWith Cursor.resolveCutWithPutBlock ctx layout lib

noncomputable abbrev programWithPutBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithPutBlock ctx layout lib

theorem programWithPutBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithPutBlock ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithPutBlock hk ha layout pc hs

end Cursor

/-! ## 2. `Nested` layer -/

namespace Nested

/-- `Nested.check` parametrized by `res`. -/
noncomputable def checkWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> (resume p r).cutAfterWith res ctx layout f

private theorem checkWith_memory (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWith res ctx layout p r { f with memory := σ } = checkWith res ctx layout p r f := rfl

/-- `Nested.flat` parametrized by `res`. -/
noncomputable def flatWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  ⟨fun f => (·, p.rest) <$> (p.checkedEffectWith res ctx layout lib).run f,
    (p.checkedEffectWith res ctx layout lib).reads,
    (p.checkedEffectWith res ctx layout lib).writes⟩

private theorem flatWith_fx_lib (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library) :
    (flatWith res ctx layout p lib).fx = p.checkedEffectWith res ctx layout lib :=
  fx_ext' (fun f => by
    simp only [Walk.fx, flatWith]
    cases (p.checkedEffectWith res ctx layout lib).run f <;> rfl) rfl rfl

/-- `Nested.flatWith Cursor.resolveCut` agrees with `Nested.flat` for every library `lib`. -/
theorem flatWith_resolveCut (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    flatWith Cursor.resolveCut ctx layout p lib = Nested.flat ctx layout p lib := rfl

/-- `Nested.walk` parametrized by `res` (reuses public `Nested.walkL`). -/
noncomputable def walkWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.site p.signals) p.code then
    .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (checkWith res ctx layout p) p.todo []
        (.leaf (checkWith res ctx layout p []) []) lib)
  else flatWith res ctx layout p lib

private theorem walkWith_nested_lib (res : CutResolver) {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true) :
    walkWith res ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (checkWith res ctx layout p) p.todo []
        (.leaf (checkWith res ctx layout p []) []) lib) := by
  unfold walkWith; exact if_pos h

private theorem walkWith_flat_lib (res : CutResolver) {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    walkWith res ctx layout p lib = flatWith res ctx layout p lib := by
  unfold walkWith; exact if_neg (by rw [h]; decide)

/-- `Nested.program` parametrized by `res`. -/
noncomputable def programWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWith res ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWith res ctx layout fr.1).toOption.getD .finish

theorem programWith_resolveCut (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    programWith Cursor.resolveCut ctx layout lib = Nested.program ctx layout lib := rfl

private theorem checkedWith_ok (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    (h : (p.checkedEffectWith res ctx layout lib).run f = .ok g) :
    (p.effect ctx lib).run f = .ok g ∧ ∃ e, p.cutAfterWith res ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

private theorem resume_cutWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    (resume p p.rest).cutAfterWith res ctx layout f = p.cutAfterWith res ctx layout f := by
  unfold Cursor.cutAfterWith
  rw [resume_rest']
  rfl

theorem walkWith_sound_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWith res ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walkWith_flat_lib res lib hb]
    have hs := p.checkedEffectWith_sound_lib res hk ha layout
    refine ⟨by rw [flatWith_fx_lib]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.rest) <$> (p.checkedEffectWith res ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWith_nested_lib res lib hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkL_rec_lib ctx p.signals (checkWith res ctx layout p) lib (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWith_memory res ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_) p.todo [] _
      (Walk.leaf_sound (checkWith_memory res ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWith_sound_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWith res ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWith]
  | ok p => exact (walkWith_sound_lib res hk ha layout p).fx.segment _ (hs p rfl)

theorem walkWith_cut_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (h : (walkWith res ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfterWith res ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walkWith_flat_lib res lib hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWith_ok res hrun
    exact ⟨⟨e, by rw [resume_cutWith]; exact he⟩, fun s ss h => Cursor.rest_head h⟩
  · rw [walkWith_nested_lib res lib hb] at h
    have key := walkL_rec_lib ctx p.signals (checkWith res ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfterWith res ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok' h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok' hv h
        rw [hb] at h; exact hP b f g r h)
      p.todo [] (.leaf (checkWith res ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok' h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem walkWith_rest_site_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {s : Statement} {ss : List Statement}
    (h : (walkWith res ctx layout p lib).run f = .ok (g, s :: ss)) :
    Cursor.site p.signals s = Bool.true :=
  (walkWith_cut_lib res h).2 s ss rfl

theorem programWith_run_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWith res ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWith res ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      (resume p r).cutAfterWith res ctx layout f = .ok ((programWith res ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWith res ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWith res ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWith_cut_lib res hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWith res ctx layout fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfterWith res ctx layout f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWith_determine_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWith res ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWith res ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWith res ctx layout lib).next (.ok p) τ =
      (programWith res ctx layout lib).next (.ok p) σ := by
  have hs := walkWith_sound_lib res hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWith res ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWith res ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWith res ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWith res ctx layout fr.1).toOption.getD .finish =
    ((walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWith res ctx layout fr.1).toOption.getD .finish
  rw [hτ, h, hg]; rfl

/-- `Nested.threadLaunch` parametrized by `res`. -/
noncomputable def threadLaunchWith (res : CutResolver) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a => Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :
    Dist.Launch (Except String Cursor) :=
  { Nested.threadLaunch env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWith res a.worker a.signalRegion (lib a)
        else blocked' actor
      | none => blocked' actor }

theorem threadLaunchWith_sound_lib (res : CutResolver) {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    {pc : Except String Cursor} (h : threads a.threadAgent = some a)
    (hk : ContractsSoundAt a.worker (lib a)) (ha : AllocsScoped a.worker)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWith res env σ threads body signals floats lib).program a.threadAgent).segment
      pc).FootprintSound := by
  simp only [threadLaunchWith, h, if_true]
  exact programWith_sound_lib res hk ha a.signalRegion pc hs

theorem threadLaunchWith_footprints_lib (res : CutResolver) {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWith res env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWith]
  cases h : threads actor with
  | none => constructor <;> simp [blocked']
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWith_sound_lib res (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blocked']

/-! ### `Nested` `PutBlock` instantiations -/

noncomputable abbrev walkWithPutBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  walkWith Cursor.resolveCutWithPutBlock ctx layout p lib

noncomputable abbrev programWithPutBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithPutBlock ctx layout lib

noncomputable abbrev threadLaunchWithPutBlock (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none)
    (lib : ScaleArgs → Ops.Library := fun a => Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding) :=
  threadLaunchWith Cursor.resolveCutWithPutBlock env σ threads body signals floats lib

theorem programWithPutBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithPutBlock ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithPutBlock hk ha layout pc hs

theorem nextWithPutBlock_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithPutBlock ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithPutBlock ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithPutBlock ctx layout lib).next (.ok p) τ =
      (programWithPutBlock ctx layout lib).next (.ok p) σ :=
  nextWith_determine_lib Cursor.resolveCutWithPutBlock hk ha hag hl h

end Nested

/-! ## 3. `Unroll` layer -/

namespace Unroll

open private mapNext from VeriTile.TileLang.Scale.CursorLoop

/-- `Unroll.cutIn` parametrized by `res`. Calls `res` at `unitHead?` stops and
`p.cutAfterWith res` at other stops. -/
noncomputable def cutInWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) : Except String (Next (Except String Cursor)) :=
  match p.terminal, htodo : p.todo with
  | none, s :: ss => match hu : unitHead? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (enter f i v) with
        | .ok g => mapNext (fun c => c >>= exitAt f g i v Rb ss) <$>
            if (unitHead? p.signals t).isSome then
              cutInWith res ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              res (Cursor.start g S p.signals) t ctx.agent layout
        | .error e => .error e
    | none => p.cutAfterWith res ctx layout f
  | _, _ => p.cutAfterWith res ctx layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (unitHead_spec hu).1
  have hle := sizeOf_append_right' Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]; omega
  omega

theorem cutInWith_memory (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutInWith res ctx layout p { f with memory := σ } = cutInWith res ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutInWith, cutInWith]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHead? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hR := hspec.2.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          rw [show enter { f with memory := σ } i v = { enter f i v with memory := σ } from rfl,
            (replay_run ctx _ Rb hR (enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right' Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]; rfl

theorem cutInWith_rest (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWith res ctx layout (Nested.resume p p.rest) f = p.cutAfterWith res ctx layout f := by
  have hc : (Nested.resume p p.rest).cutAfterWith res ctx layout f =
      p.cutAfterWith res ctx layout f := by
    unfold Cursor.cutAfterWith; rw [resume_rest']; rfl
  rw [cutInWith]
  split
  · rename_i s ss _ hs
    have hs' : p.rest = s :: ss := hs
    have hu : unitHead? (Nested.resume p p.rest).signals s = none :=
      unitHead_site (Cursor.rest_head ((resume_rest' p).trans hs'))
    rw [hu]; exact hc
  · exact hc

theorem cutInWith_unit (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    {p : Cursor} {f g : Expr.Frame} {s : Statement} {ss : List Statement} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hp : p.terminal = none)
    (hs : p.todo = s :: ss) (hu : unitHead? p.signals s = some (i, v, Rb, t, S))
    (ht : unitHead? p.signals t = none)
    (hi : f.fixed.contains i = Bool.false) (hg : (stmtsFx ctx Rb).run (enter f i v) = .ok g) :
    cutInWith res ctx layout p f = mapNext (fun c => c >>= exitAt f g i v Rb ss) <$>
      res (Cursor.start g S p.signals) t ctx.agent layout := by
  rw [cutInWith]
  cases p
  simp only at hp hs hu
  subst hp; subst hs
  dsimp only
  split
  · rename_i i' v' Rb' t' S' hu'
    rw [hu] at hu'; cases hu'
    simp only [hi, hg, ht, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
  · rename_i hu'; rw [hu] at hu'; cases hu'

/-- `Unroll.check` parametrized by `res`. -/
noncomputable def checkWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWith res ctx layout (Nested.resume p r) f

private theorem checkWith_memory (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWith res ctx layout p r { f with memory := σ } = checkWith res ctx layout p r f := by
  unfold checkWith; rw [cutInWith_memory]

/-- `Unroll.walk` parametrized by `res` (reuses public `Unroll.walkL` and `Nested.flatWith`). -/
noncomputable def walkWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  if Macro.anyNestedList (Cursor.site p.signals) p.code then
    .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (checkWith res ctx layout p) p.todo []
        (.leaf (checkWith res ctx layout p []) []) lib)
  else Nested.flatWith res ctx layout p lib

private theorem walkWith_nested (res : CutResolver) {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.true) :
    walkWith res ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkL ctx p.signals (checkWith res ctx layout p) p.todo []
        (.leaf (checkWith res ctx layout p []) []) lib) := by
  unfold walkWith; exact if_pos h

private theorem walkWith_flat (res : CutResolver) {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    walkWith res ctx layout p lib = Nested.flatWith res ctx layout p lib := by
  unfold walkWith; exact if_neg (by rw [h]; decide)

/-- `Unroll.program` parametrized by `res`. -/
noncomputable def programWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWith res ctx layout p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWith res ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

theorem walkWith_sound_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWith res ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walkWith_flat res hb]
    have hs := p.checkedEffectWith_sound_lib res hk ha layout
    refine ⟨by
      have hfx : (Nested.flatWith res ctx layout p lib).fx =
          p.checkedEffectWith res ctx layout lib :=
        fx_ext' (fun f => by
          simp only [Walk.fx, Nested.flatWith]
          cases (p.checkedEffectWith res ctx layout lib).run f <;> rfl) rfl rfl
      rw [hfx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.rest) <$> (p.checkedEffectWith res ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWith_nested res hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkL_rec ctx p.signals (checkWith res ctx layout p) lib (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWith_memory res ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK hB => Walk.cond_sound (fun f σ h => dynPlan_congr l i f σ h)
        (dynK_sound (fun r f σ => checkWith_memory res ctx layout p r f σ) hK hB))
      (Walk.leaf_sound (checkWith_memory res ctx layout p _) _) p.todo [] _
      (Walk.leaf_sound (checkWith_memory res ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWith_sound_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWith res ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWith]
  | ok p => exact (walkWith_sound_lib res hk ha layout p).fx.segment _ (hs p rfl)

private theorem dynKWith_cut (res : CutResolver) {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      (∃ e, cutInWith res ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stop p.signals s = Bool.true) :
    ∀ vs, (∀ v ∈ vs, v + 1 < 2^31) → ∀ f g r,
      (dynK ctx p.signals (checkWith res ctx layout p) i B Wb after K vs).run f = .ok (g, r) →
      (∃ e, cutInWith res ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stop p.signals s = Bool.true
  | [], _, f, g, r, h => hK f g r h
  | v :: vs, hv, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, -, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynKWith_cut res hK vs (fun w hw => hv w (by simp [hw])) { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterCont] at h
      split at h
      · rename_i hc
        simp only [Bool.or_eq_true, Bool.and_eq_true] at hc
        obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok' h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        obtain ⟨Rb, g', rfl, hR, -⟩ := scopeStop_spec hB'
        refine ⟨⟨e, he⟩, fun s' ss h => ?_⟩
        cases h
        rcases hc with ⟨hts, hre⟩ | htn
        · simp [stop, unit_stop (hv v (by simp)) hR hts hre]
        · simp [stop, unit_stop_nested (hv v (by simp)) hR htn]
      · cases h

theorem walkWith_cut (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walkWith res ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, cutInWith res ctx layout (Nested.resume p r) g = .ok e) ∧
      ∀ s ss, r = s :: ss → stop p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.site p.signals) p.code
  · rw [walkWith_flat res hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.rest) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := Nested.checkedWith_ok res hrun
    exact ⟨⟨e, by rw [cutInWith_rest]; exact he⟩,
      fun s ss h => by simp [stop, Cursor.rest_head h]⟩
  · rw [walkWith_nested res hb] at h
    have key := walkL_rec ctx p.signals (checkWith res ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, cutInWith res ctx layout (Nested.resume p r) g = .ok e) ∧
          ∀ s ss, r = s :: ss → stop p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok' h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok' hv h
        rw [hb] at h; exact hP b f g r h)
      (fun s after K l i B hd hK _ f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        exact dynKWith_cut res hK vs (dynPlan_ok hvs).2.2 f g r h)
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok' h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
      p.todo [] (.leaf (checkWith res ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok' h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWith_run (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWith res ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWith res ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      cutInWith res ctx layout (Nested.resume p r) f = .ok ((programWith res ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWith res ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWith res ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWith_cut res hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWith res ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok ((cutInWith res ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWith_determine_lib (res : CutResolver) {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWith res ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWith res ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWith res ctx layout lib).next (.ok p) τ =
      (programWith res ctx layout lib).next (.ok p) σ := by
  have hs := walkWith_sound_lib res hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWith res ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWith res ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWith res ctx layout p lib).run (p.frame τ) >>= fun fr =>
      cutInWith res ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWith res ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (cutInWith res ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD .finish =
    (cutInWith res ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [cutInWith_memory]

theorem cutInWith_resume (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (hr : ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true) (f : Expr.Frame) :
    cutInWith res ctx layout (Nested.resume p r) f = (Nested.resume p r).cutAfterWith res ctx layout f := by
  rw [cutInWith]
  split
  · rename_i s ss _ hs
    have hu : unitHead? (Nested.resume p r).signals s = none := unitHead_site (hr s ss hs)
    rw [hu]
  · rfl

private theorem checkWith_nested (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (hr : ∀ s ss, r = s :: ss → Cursor.site p.signals s = Bool.true) :
    checkWith res ctx layout p r = Nested.checkWith res ctx layout p r := by
  funext f
  simp only [checkWith, Nested.checkWith, cutInWith_resume res ctx layout p r hr]

theorem walkWith_eq_nestedWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList (loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    walkWith res ctx layout p lib = Nested.walkWith res ctx layout p lib := by
  unfold walkWith Nested.walkWith
  split
  · rename_i hs
    have h := h.resolve_right (by rw [hs]; decide)
    rw [checkWith_nested res ctx layout p [] (fun _ _ h => by cases h),
      walkL_nested ctx p.signals (checkWith res ctx layout p) (Nested.checkWith res ctx layout p) lib
        (fun s r hs => checkWith_nested res ctx layout p (s :: r) fun _ _ he => by
          cases he; exact hs) p.todo [] _ h]
  · rfl

theorem programWith_eq_nestedWith (res : CutResolver) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) {p : Cursor}
    (h : Macro.anyNestedList (loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    (programWith res ctx layout lib).segment (.ok p) =
        (Nested.programWith res ctx layout lib).segment (.ok p) ∧
      ∀ σ, (programWith res ctx layout lib).next (.ok p) σ =
        (Nested.programWith res ctx layout lib).next (.ok p) σ := by
  refine ⟨?_, fun σ => ?_⟩
  · show (walkWith res ctx layout p lib).fx.segment ctx (p.frame (.single default)) =
      (Nested.walkWith res ctx layout p lib).fx.segment ctx (p.frame (.single default))
    rw [walkWith_eq_nestedWith res ctx layout lib h]
  · show ((walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWith res ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
      ((Nested.walkWith res ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (Nested.resume p fr.2).cutAfterWith res ctx layout fr.1).toOption.getD .finish
    rw [walkWith_eq_nestedWith res ctx layout lib h]
    cases hw : (Nested.walkWith res ctx layout p lib).run (p.frame σ) with
    | error => rfl
    | ok fr =>
      obtain ⟨g, r⟩ := fr
      show (cutInWith res ctx layout (Nested.resume p r) g).toOption.getD _ =
        ((Nested.resume p r).cutAfterWith res ctx layout g).toOption.getD _
      rw [cutInWith_resume res ctx layout p r fun s ss he => by
        subst he; exact Nested.walkWith_rest_site_lib res hw]

/-- `Unroll.threadLaunch` parametrized by `res`. -/
noncomputable def threadLaunchWith (res : CutResolver) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunch env σ threads body signals floats with
    program := fun actor => match threads actor with
      | some a => if actor = a.threadAgent then programWith res a.worker a.signalRegion else blocked' actor
      | none => blocked' actor }

/-- `Unroll.threadLaunchLib` parametrized by `res`. -/
noncomputable def threadLaunchLibWith (res : CutResolver) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    Dist.Launch (Except String Cursor) :=
  { Unroll.threadLaunchLib env σ threads body signals floats lib with
    program := fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWith res a.worker a.signalRegion (lib a)
        else blocked' actor
      | none => blocked' actor }

theorem threadLaunchLibWith_start (res : CutResolver) {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library}
    (hr : ThreadReturn.hasReturn body = Bool.false)
    (hw : (WarpShuffle.rewrite body).2 = 0) :
    (threadLaunchLibWith res env σ threads body signals floats lib).start =
      (Nested.threadLaunch env σ threads body signals floats lib).start :=
  threadLaunchLib_start hr hw

theorem threadLaunchLibWith_program (res : CutResolver) {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchLibWith res env σ threads body signals floats lib).program a.threadAgent =
      programWith res a.worker a.signalRegion (lib a) := by
  simp only [threadLaunchLibWith, h, if_true]

theorem threadLaunchLibWith_footprints (res : CutResolver) {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchLibWith res env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchLibWith]
  cases h : threads actor with
  | none => constructor <;> simp [blocked']
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWith_sound_lib res (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blocked']

/-! ### `Unroll` `PutBlock` instantiations -/

noncomputable abbrev cutInWithPutBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :=
  cutInWith Cursor.resolveCutWithPutBlock ctx layout p f

noncomputable abbrev walkWithPutBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  walkWith Cursor.resolveCutWithPutBlock ctx layout p lib

noncomputable abbrev programWithPutBlock (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :=
  programWith Cursor.resolveCutWithPutBlock ctx layout lib

noncomputable abbrev threadLaunchWithPutBlock (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) :=
  threadLaunchWith Cursor.resolveCutWithPutBlock env σ threads body signals floats

noncomputable abbrev threadLaunchLibWithPutBlock (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :=
  threadLaunchLibWith Cursor.resolveCutWithPutBlock env σ threads body signals floats lib

theorem programWithPutBlock_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithPutBlock ctx layout lib).segment pc).FootprintSound :=
  programWith_sound_lib Cursor.resolveCutWithPutBlock hk ha layout pc hs

theorem nextWithPutBlock_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithPutBlock ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithPutBlock ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithPutBlock ctx layout lib).next (.ok p) τ =
      (programWithPutBlock ctx layout lib).next (.ok p) σ :=
  nextWith_determine_lib Cursor.resolveCutWithPutBlock hk ha hag hl h

/-- `Unroll.cutInWith Cursor.resolveCut` agrees with `Unroll.cutIn` (Item F1 of `#3036` review). -/
theorem cutInWith_resolveCut (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) :
    cutInWith Cursor.resolveCut ctx layout p f = Unroll.cutIn ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f with
  | _ n ih =>
  rw [cutInWith, Unroll.cutIn]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHead? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            by_cases ht : (unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right' Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              rw [ih _ hlt (Cursor.start g (t :: S) p.signals) g rfl]
            · simp only [ht, Bool.false_eq_true, ↓reduceIte]

/-- `Unroll.programWith Cursor.resolveCut` agrees with `Unroll.program` for every library `lib`
(Item F1 of `#3036` review). -/
theorem programWith_resolveCut (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    programWith Cursor.resolveCut ctx layout lib = Unroll.program ctx layout lib := by
  have hCheck : ∀ p r f, checkWith Cursor.resolveCut ctx layout p r f = Unroll.check ctx layout p r f := by
    intro p r f
    simp only [checkWith, Unroll.check, cutInWith_resolveCut]
  have hWalk : ∀ p, walkWith Cursor.resolveCut ctx layout p lib = Unroll.walk ctx layout p lib := by
    intro p
    simp only [walkWith, Unroll.walk, funext (fun r => funext (hCheck p r)), Nested.flatWith_resolveCut]
  unfold programWith Unroll.program
  congr 1
  · funext pc
    cases pc with
    | error _ => rfl
    | ok p => simp only [hWalk]
  · funext pc σ
    cases pc with
    | error _ => rfl
    | ok p => simp only [hWalk, cutInWith_resolveCut]

/-- `Unroll.threadLaunchLibWith Cursor.resolveCut` agrees with `Unroll.threadLaunchLib` (Item F1). -/
theorem threadLaunchLibWith_resolveCut (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) (lib : ScaleArgs → Ops.Library) :
    threadLaunchLibWith Cursor.resolveCut env σ threads body signals floats lib =
      Unroll.threadLaunchLib env σ threads body signals floats lib := by
  have hprog : (fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWith Cursor.resolveCut a.worker a.signalRegion (lib a)
        else blocked' actor
      | none => blocked' actor) =
    (Unroll.threadLaunchLib env σ threads body signals floats lib).program := by
    funext actor
    simp only [Unroll.threadLaunchLib]
    cases threads actor with
    | none => rfl
    | some a => simp only [programWith_resolveCut]; rfl
  cases h : Unroll.threadLaunchLib env σ threads body signals floats lib
  simp only [threadLaunchLibWith, h]
  congr 1
  rw [hprog, h]

/-- `Unroll.threadLaunchWith Cursor.resolveCut` agrees with `Unroll.threadLaunch` (Item F1). -/
theorem threadLaunchWith_resolveCut (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) :
    threadLaunchWith Cursor.resolveCut env σ threads body signals floats =
      Unroll.threadLaunch env σ threads body signals floats := by
  have hprog : (fun actor => match threads actor with
      | some a =>
        if actor = a.threadAgent then programWith Cursor.resolveCut a.worker a.signalRegion
        else blocked' actor
      | none => blocked' actor) =
    (Unroll.threadLaunch env σ threads body signals floats).program := by
    funext actor
    simp only [Unroll.threadLaunch]
    cases threads actor with
    | none => rfl
    | some a => simp only [programWith_resolveCut]; rfl
  cases h : Unroll.threadLaunch env σ threads body signals floats
  simp only [threadLaunchWith, h]
  congr 1
  rw [hprog, h]

end Unroll

/-! ## 4. Per-thread launch wrapper (`Nested.threadLaunchAtWith`) -/

namespace Nested

/-- UNSIGNED (#2774). `Nested.threadLaunchAt` parametrized by `res`. -/
noncomputable def threadLaunchAtWith (res : CutResolver) (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := Unroll.threadLaunchLibWith res env σ threads body signals floats fun a =>
    Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan
  { base with
    start := fun actor => match ThreadReturn.uniformCheck body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok () => (threads actor).map fun a =>
          if actor = a.threadAgent then generatedStart a σ body signals floats
          else .error "TileScale thread identity mismatch" }

theorem threadLaunchAtWith_program (res : CutResolver) {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWith res plan env σ threads body signals floats).program a.threadAgent =
      Unroll.programWith res a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Unroll.threadLaunchLibWith_program res (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) h

theorem threadLaunchAtWith_footprints (res : CutResolver) {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWith res plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  Unroll.threadLaunchLibWith_footprints res (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) actor pc
    (fun a _ => contractsSoundAt_threadLibraryAt a.worker plan) hs

/-- `Nested.threadLaunchAtWith Cursor.resolveCut` agrees with `Nested.threadLaunchAt` (Item F1). -/
theorem threadLaunchAtWith_resolveCut (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    threadLaunchAtWith Cursor.resolveCut plan env σ threads body signals floats =
      Nested.threadLaunchAt plan env σ threads body signals floats := by
  unfold threadLaunchAtWith Nested.threadLaunchAt
  rw [Unroll.threadLaunchLibWith_resolveCut]
  rfl

noncomputable abbrev threadLaunchAtWithPutBlock (plan : Ops.FillPlan)
    (env : Dist.Launch Unit) (σ : DistState) (threads : Agent → Option ScaleArgs)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :=
  threadLaunchAtWith Cursor.resolveCutWithPutBlock plan env σ threads body signals floats

theorem threadLaunchAtWithPutBlock_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithPutBlock plan env σ threads body signals floats).program a.threadAgent =
      Unroll.programWithPutBlock a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  threadLaunchAtWith_program Cursor.resolveCutWithPutBlock h

theorem threadLaunchAtWithPutBlock_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithPutBlock plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  threadLaunchAtWith_footprints Cursor.resolveCutWithPutBlock actor pc hs

end Nested
end VeriTile.TileLang.Scale
