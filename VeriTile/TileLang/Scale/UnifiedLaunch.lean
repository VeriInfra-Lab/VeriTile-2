import VeriTile.TileLang.Scale.CursorWhile
import VeriTile.TileLang.Scale.LoopControl
import VeriTile.TileLang.Scale.ShuffleElect
import VeriTile.TileLang.Scale.WarpSyncCut

/-! UNSIGNED (#2804). Unified TileScale launch entrypoint composing the zero-move front-end passes
on top of `CursorWhile` (#3006 = #3002 `ScalarRewrite`/`VectorizedDesugar` + #2994 `constantStep` +
#2995 `CursorWhile` + #2996 nested unit stack + #2998 `ScalarAlloc` + #2999 `Unroll.dynamicCells?`):

1. **P1' `rank` tensor drop (`dropRankTensor`):** strips a `.tensor `rank ..` parameter from a
   patched DeepEP `Program` so `rank` is supplied as a scalar launch binding (`args.rank`).
2. **#2991 `LoopControl` (`elimContinueL`):** recursively eliminates loop-local `continue` inside
   `.loop` and `.whileLoop` bodies before downstream lowering, keeping bodies without `continue`
   unchanged (`elimContinueL_of_not_hasContinue`).
3. **#3005 P18 storage-label guard (`ScaleArgs.execContextChecked`):** fails closed when any
   allocation name is not a plain storage identifier.
4. **#3006 `CursorWhile.generatedStart`:** runs `ScalarRewrite`, `VectorizedDesugar`,
   `ThreadReturn.elim`, `WarpShuffle.generatedStart` (including DL-159 `WarpShuffle.check` while
   `T.shuffle_elect` is still unlowered), and `CursorWhile.elimBreakL 0`.
5. **#2988 `ShuffleElect.lowerL`:** lowers `T.shuffle_elect` per thread at elected lane `ℓ`
   after `WarpShuffle.generatedStart`.
6. **#2916 `WarpSyncCut` + named `#2887` `NamedSyncCut` slot (`CutSlot`):** resolves
   `T.sync_warp()` via `WarpSyncCut.resolveWarpBarrier slot.named` and exposes an explicit
   `CutSlot.resolveNamed` hook for named `T.sync_threads(id, n)` (defaulting to `none`, which
   retains `Cursor.resolveCut`'s DL-110 refusal `"named sync_threads has no signed reading"` until
   `#2887` lands).

Zero frozen-table moves: no existing frozen statement or definition is modified. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec

namespace UnifiedLaunch

/-! ## 1. P1' `rank` tensor drop (`DL-166`) -/

/-- Whether `ps` declares a `.tensor `rank ..` parameter. -/
def hasRankTensorParams (ps : List Parameter) : Bool :=
  ps.any fun
    | .tensor `rank _ _ => Bool.true
    | _ => Bool.false

/-- Drop any `.tensor `rank ..` parameter from `ps` (P1' `rank` tensor drop). -/
def dropRankTensorParams (ps : List Parameter) : List Parameter :=
  ps.filter fun
    | .tensor `rank _ _ => Bool.false
    | _ => Bool.true

theorem dropRankTensorParams_of_not_hasRankTensor :
    ∀ {ps : List Parameter}, hasRankTensorParams ps = Bool.false →
      dropRankTensorParams ps = ps
  | [], _ => rfl
  | p :: ps, h => by
    simp only [hasRankTensorParams, List.any_cons, Bool.or_eq_false_iff] at h
    cases p with
    | tensor n sh ty =>
      by_cases hn : n = `rank
      · subst hn; simp at h
      · unfold dropRankTensorParams
        simp only [List.filter_cons]
        have hf : (match Parameter.tensor n sh ty with | .tensor `rank _ _ => Bool.false | _ => Bool.true) = Bool.true := by
          split <;> simp_all
        rw [hf]
        simp only [↓reduceIte]
        exact congrArg (Parameter.tensor n sh ty :: ·) (dropRankTensorParams_of_not_hasRankTensor h.2)
    | required n =>
      unfold dropRankTensorParams
      simp only [List.filter_cons, ↓reduceIte]
      exact congrArg (Parameter.required n :: ·) (dropRankTensorParams_of_not_hasRankTensor h.2)
    | optional n v =>
      unfold dropRankTensorParams
      simp only [List.filter_cons, ↓reduceIte]
      exact congrArg (Parameter.optional n v :: ·) (dropRankTensorParams_of_not_hasRankTensor h.2)

/-- Whether `p`'s primary `prim_func` declares a `.tensor `rank ..` parameter. -/
def hasRankTensor (p : Program) : Bool :=
  match p.definition with
  | .factory _ _ prim _ => hasRankTensorParams prim.params
  | .direct fn => hasRankTensorParams fn.params

/-- Drop a `.tensor `rank ..` parameter from `p`'s primary `prim_func` (P1' normalization). -/
def dropRankTensor (p : Program) : Program :=
  match p.definition with
  | .factory fn pre prim ret =>
    { p with definition := .factory fn pre { prim with params := dropRankTensorParams prim.params } ret }
  | .direct fn =>
    { p with definition := .direct { fn with params := dropRankTensorParams fn.params } }

theorem dropRankTensor_of_not_hasRankTensor {p : Program} (h : hasRankTensor p = Bool.false) :
    dropRankTensor p = p := by
  unfold hasRankTensor at h
  unfold dropRankTensor
  cases hd : p.definition with
  | factory fn pre prim ret =>
    simp only [hd] at h ⊢
    simp [dropRankTensorParams_of_not_hasRankTensor h, ← hd]
  | direct fn =>
    simp only [hd] at h ⊢
    simp [dropRankTensorParams_of_not_hasRankTensor h, ← hd]

/-- Launch fact binding `rank` to `a.rank` after P1' drops the `.tensor `rank` parameter. -/
def declareRank (a : ScaleArgs) : Statement :=
  .assign (.variable `rank) (.integer a.rank)

/-! ## 2. Recursive loop-local `continue` elimination (#2991 `LoopControl`) -/

mutual
/-- Recursively apply `LoopControl.elimLoop` to every loop/while containing `continue`
(innermost first). When `inLoop` is `true`, a direct `.continueLoop` belongs to the enclosing loop
and is kept for that loop's `LoopControl.elimLoop` call; when `inLoop` is `false`, `.continueLoop`
is refused with `LoopControl.outsideLoopRefusal`. Every statement without `continue` is unchanged. -/
def elimContinueAtS (inLoop : Bool) : Statement → Except String Statement
  | .loop bs it args body => do
    let body' ← elimContinueAtL Bool.true body
    let s := Statement.loop bs it args body'
    if LoopControl.hasContinue body' then LoopControl.elimLoop s else .ok s
  | .whileLoop c body => do
    let body' ← elimContinueAtL Bool.true body
    let s := Statement.whileLoop c body'
    if LoopControl.hasContinue body' then LoopControl.elimLoop s else .ok s
  | .branch c y n => do
    return .branch c (← elimContinueAtL inLoop y) (← elimContinueAtL inLoop n)
  | .role r body => do
    return .role r (← elimContinueAtL Bool.false body)
  | .kernel g bs body => do
    return .kernel g bs (← elimContinueAtL Bool.false body)
  | .continueLoop =>
    if inLoop then .ok .continueLoop else .error LoopControl.outsideLoopRefusal
  | s => .ok s

def elimContinueAtL (inLoop : Bool) : List Statement → Except String (List Statement)
  | [] => .ok []
  | s :: ss => do
    return (← elimContinueAtS inLoop s) :: (← elimContinueAtL inLoop ss)
end

/-- Top-level recursive `continue` elimination (`inLoop := false`). -/
def elimContinueS : Statement → Except String Statement := elimContinueAtS Bool.false

/-- Top-level recursive `continue` elimination over a statement list (`inLoop := false`). -/
def elimContinueL : List Statement → Except String (List Statement) := elimContinueAtL Bool.false

mutual
theorem elimContinueAtS_of_not_hasContinue (inLoop : Bool) :
    (s : Statement) → Macro.anyNested LoopControl.isContinue s = Bool.false →
      elimContinueAtS inLoop s = .ok s
  | .loop bs it args body, h => by
    simp only [Macro.anyNested, LoopControl.isContinue, Bool.false_or] at h
    have ih := elimContinueAtL_of_not_hasContinue Bool.true body h
    simp only [elimContinueAtS, ih, LoopControl.hasContinue, h, Bool.false_eq_true, ↓reduceIte,
      bind, Except.bind]
  | .whileLoop c body, h => by
    simp only [Macro.anyNested, LoopControl.isContinue, Bool.false_or] at h
    have ih := elimContinueAtL_of_not_hasContinue Bool.true body h
    simp only [elimContinueAtS, ih, LoopControl.hasContinue, h, Bool.false_eq_true, ↓reduceIte,
      bind, Except.bind]
  | .branch c y n, h => by
    simp only [Macro.anyNested, LoopControl.isContinue, Bool.false_or, Bool.or_eq_false_iff] at h
    simp only [elimContinueAtS, elimContinueAtL_of_not_hasContinue inLoop y h.1,
      elimContinueAtL_of_not_hasContinue inLoop n h.2, bind, Except.bind, pure, Except.pure]
  | .role r body, h => by
    simp only [Macro.anyNested, LoopControl.isContinue, Bool.false_or] at h
    simp only [elimContinueAtS, elimContinueAtL_of_not_hasContinue Bool.false body h,
      bind, Except.bind, pure, Except.pure]
  | .kernel g bs body, h => by
    simp only [Macro.anyNested, LoopControl.isContinue, Bool.false_or] at h
    simp only [elimContinueAtS, elimContinueAtL_of_not_hasContinue Bool.false body h,
      bind, Except.bind, pure, Except.pure]
  | .continueLoop, h => by
    simp [Macro.anyNested, LoopControl.isContinue] at h
  | .assign .., _ | .annotate .., _ | .update .., _ | .invoke .., _ | .ret _, _
  | .assertStatic .., _ | .breakLoop, _ => rfl

theorem elimContinueAtL_of_not_hasContinue (inLoop : Bool) :
    (ss : List Statement) → LoopControl.hasContinue ss = Bool.false →
      elimContinueAtL inLoop ss = .ok ss
  | [], _ => rfl
  | s :: ss, h => by
    simp only [LoopControl.hasContinue, Macro.anyNestedList, Bool.or_eq_false_iff] at h
    simp only [elimContinueAtL, elimContinueAtS_of_not_hasContinue inLoop s h.1,
      elimContinueAtL_of_not_hasContinue inLoop ss h.2, bind, Except.bind, pure, Except.pure]
end

theorem elimContinueS_of_not_hasContinue (s : Statement)
    (h : Macro.anyNested LoopControl.isContinue s = Bool.false) :
    elimContinueS s = .ok s :=
  elimContinueAtS_of_not_hasContinue Bool.false s h

theorem elimContinueL_of_not_hasContinue (ss : List Statement)
    (h : LoopControl.hasContinue ss = Bool.false) :
    elimContinueL ss = .ok ss :=
  elimContinueAtL_of_not_hasContinue Bool.false ss h

/-! ## 3. Cut slot (#2916 `WarpSyncCut` + named `#2887` `NamedSyncCut` slot) -/

/-- Additive cut-resolution configuration for the unified launch:
- `T.sync_warp()` is resolved via `#2916` `Cursor.resolveWarpBarrier slot.named`.
- Named `T.sync_threads(id, n)` is exposed as the explicit `resolveNamed` slot, defaulting to
  `none` (retaining `Cursor.resolveCut`'s DL-110 refusal `"named sync_threads has no signed reading"`
  until `#2887` lands and plugs in `Cursor.resolveNamedBarrier`). -/
structure CutSlot where
  /-- Declared named barrier IDs (`[]` until `#2887` lands, matching `WarpSyncCut.resolveCutWithWarp`). -/
  named : List Nat := []
  /-- Optional named-barrier cut hook (`none` keeps the DL-110 refusal). -/
  resolveNamed :
    Option (Cursor → Statement → Agent → Except String (Next (Except String Cursor))) := none

/-- Cut resolver combining `#2916` `WarpSyncCut` with the optional `#2887` `NamedSyncCut` slot
and falling back to `Cursor.resolveCut` for all other communication sites. -/
noncomputable def resolveCut (slot : CutSlot) (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    Except String (Next (Except String Cursor)) :=
  match s with
  | .invoke `T.sync_warp [] => q.resolveWarpBarrier slot.named s a
  | .invoke `T.sync_warp (_ :: _) => .error "sync_warp with a mask has no reading"
  | .invoke `T.sync_threads (_ :: _) =>
    match slot.resolveNamed with
    | some fn => fn q s a
    | none => q.resolveCut s a layout
  | _ => q.resolveCut s a layout

theorem resolveCut_default_eq_warp (q : Cursor) (s : Statement) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    resolveCut {} q s a layout = q.resolveCutWithWarp s a layout := by
  unfold resolveCut Cursor.resolveCutWithWarp
  cases s with
  | invoke n args =>
    by_cases hw : n = `T.sync_warp
    · subst hw; cases args <;> rfl
    · by_cases ht : n = `T.sync_threads
      · subst ht; cases args <;> simp [hw]
      · simp [hw, ht]
  | _ => rfl

theorem resolveCut_sync_warp (slot : CutSlot) (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    resolveCut slot q (.invoke `T.sync_warp []) a layout =
      q.resolveWarpBarrier slot.named (.invoke `T.sync_warp []) a := rfl

theorem resolveCut_named_default (q : Cursor) (x : Argument) (xs : List Argument) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    resolveCut {} q (.invoke `T.sync_threads (x :: xs)) a layout =
      .error "named sync_threads has no signed reading" := rfl

theorem resolveCut_named_slot (slot : CutSlot)
    {fn : Cursor → Statement → Agent → Except String (Next (Except String Cursor))}
    (h : slot.resolveNamed = some fn) (q : Cursor) (x : Argument) (xs : List Argument)
    (a : Agent) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    resolveCut slot q (.invoke `T.sync_threads (x :: xs)) a layout =
      fn q (.invoke `T.sync_threads (x :: xs)) a := by
  simp [resolveCut, h]

/-! ## 4. Unified `launchBody`, `generatedStart`, and launch entrypoints -/

/-- Unified launch-body preparation: runs `#2991` `elimContinueL` before `Nested.launchBody`
(`#3002` `ScalarRewrite` + `VectorizedDesugar` + `Scale.scopedBody` + arm hoists). -/
def launchBody (outer : List Name) (body : List Statement) :
    Except String (Option (List Allocation) × List Statement) := do
  let body1 ← elimContinueL body
  Nested.launchBody outer body1

theorem launchBody_of_not_hasContinue {outer : List Name} {body : List Statement}
    (hc : LoopControl.hasContinue body = Bool.false) :
    launchBody outer body = Nested.launchBody outer body := by
  simp [launchBody, elimContinueL_of_not_hasContinue body hc, bind, Except.bind]

/-- Unified per-thread `generatedStart` at elected lane `ℓ`:
1. `#3005` P18 fail-closed storage-label check (`ScaleArgs.execContextChecked`),
2. `#2991` loop-local `continue` elimination (`elimContinueL`),
3. `#3006` `CursorWhile.generatedStart` (`ScalarRewrite` + `VectorizedDesugar` + `ThreadReturn` +
   `WarpShuffle` with DL-159 check + `CursorWhile.elimBreakL 0`),
4. `#2988` `ShuffleElect.lowerL ℓ` (run after `WarpShuffle.check` so DL-159 still sees
   unlowered `T.shuffle_elect`; note that `WarpShuffle.generatedStart` runs its DL-159 check at
   lane `0` since `#elect_lane` is unbound, so for `ℓ ≠ 0` the literal-lane check runs at `0`
   while `T.shuffle_elect` lowers at `ℓ`, matching `#2988` review `8112739737` N2). -/
def generatedStartAt (ℓ : Nat) (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor := do
  let _ ← a.execContextChecked
  let body1 ← elimContinueL body
  let p ← CursorWhile.generatedStart a σ body1 signals floats
  if ShuffleElect.hasElectL p.todo then
    let todo ← ShuffleElect.lowerL ℓ a.threads a.linearThreadIdx p.todo
    return { p with todo }
  else
    return p

/-- Default unified `generatedStart` at elected lane `0` (matching CUDA/DeepEP `DL-152`). -/
def generatedStart (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor :=
  generatedStartAt 0 a σ body signals floats

theorem generatedStartAt_refused_storage {ℓ : Nat} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {e : String}
    (hs : a.execContextChecked = .error e) :
    generatedStartAt ℓ a σ body signals floats = .error e := by
  simp [generatedStartAt, hs, bind, Except.bind]

theorem generatedStartAt_of_clean {ℓ : Nat} {a : ScaleArgs} {σ : DistState}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {p : Cursor}
    (hs : a.execContextChecked = .ok a.execContext)
    (hc : LoopControl.hasContinue body = Bool.false)
    (hp : CursorWhile.generatedStart a σ body signals floats = .ok p)
    (he : ShuffleElect.hasElectL p.todo = Bool.false) :
    generatedStartAt ℓ a σ body signals floats = .ok p := by
  simp [generatedStartAt, hs, elimContinueL_of_not_hasContinue body hc, hp, he,
    bind, Except.bind, pure, Except.pure]

/-- Unified thread launch composing `CursorWhile.threadLaunchAt` (`#3006`) with
`UnifiedLaunch.generatedStartAt ℓ` (`#3005` + `#2991` + `#3006` + `#2988`). -/
noncomputable def threadLaunchAt (ℓ fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  let base := CursorWhile.threadLaunchAt fuel plan env σ threads body signals floats
  { base with
    start := fun actor => match elimContinueL body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok body1 => match ThreadReturn.uniformCheck body1 with
        | .ok _ => (threads actor).map fun a =>
            if actor = a.threadAgent then generatedStartAt ℓ a σ body signals floats
            else .error "TileScale thread identity mismatch"
        | .error e => (threads actor).map fun _ => .error e }

theorem threadLaunchAt_program {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAt ℓ fuel plan env σ threads body signals floats).program a.threadAgent =
      CursorWhile.program a.worker a.signalRegion fuel
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  CursorWhile.threadLaunchAt_program (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) h

theorem threadLaunchAt_start {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body body1 : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (hc : elimContinueL body = .ok body1) (hu : ThreadReturn.uniformCheck body1 = .ok ())
    (h : threads a.threadAgent = some a) :
    (threadLaunchAt ℓ fuel plan env σ threads body signals floats).start a.threadAgent =
      some (generatedStartAt ℓ a σ body signals floats) := by
  simp only [threadLaunchAt, hc, hu, h, Option.map_some, ↓reduceIte]

theorem threadLaunchAt_footprints {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} (actor : Agent)
    (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt ℓ fuel plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  CursorWhile.threadLaunchAt_footprints (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) actor pc hs

/-- Unified rewritten launch composing `UnifiedLaunch.launchBody` (`#2991` + `#3002` +
`Scale.scopedBody` + arm hoists), `Nested.withAllocs` (`#2998` `ScalarAlloc`),
`UnifiedLaunch.generatedStartAt ℓ` (`#3005` + `#2991` + `#3006` + `#2988`), and
`CursorWhile.program ... fuel` (`#2994` + `#2995` + `#2996` + `#2999`). -/
noncomputable def rewrittenLaunchAt (ℓ fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  match launchBody outer body with
  | .ok (allocs, code) =>
    threadLaunchAt ℓ fuel plan env σ (Nested.withAllocs allocs threads) code signals floats
  | .error e =>
    { CursorWhile.threadLaunchAt fuel plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

theorem rewrittenLaunchAt_program {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats).program a.threadAgent =
      CursorWhile.program (Nested.entry allocs a).worker a.signalRegion fuel
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← Nested.entry_agent allocs a, threadLaunchAt_program (Nested.withAllocs_entry h)]
  cases allocs <;> simp [Nested.entry, ScaleArgs.worker, ScaleArgs.execContext]

theorem rewrittenLaunchAt_start {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code code1 : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code))
    (hc : elimContinueL code = .ok code1)
    (hu : ThreadReturn.uniformCheck code1 = .ok ())
    (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats).start a.threadAgent =
      some (generatedStartAt ℓ (Nested.entry allocs a) σ code signals floats) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← Nested.entry_agent allocs a]
  exact threadLaunchAt_start hc hu (Nested.withAllocs_entry h)

theorem rewrittenLaunchAt_refused {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {e : String}
    (hb : launchBody outer body = .error e) :
    (rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats).start =
      fun actor => (threads actor).map fun _ => .error e := by
  simp only [rewrittenLaunchAt, hb]

theorem rewrittenLaunchAt_footprints {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : launchBody outer body = .ok (allocs, code)) (actor : Agent)
    (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [rewrittenLaunchAt, hb]
  refine threadLaunchAt_footprints actor pc fun a' p hth hp => ?_
  cases allocs with
  | none =>
    simp only [Nested.withAllocs] at hth
    exact hs a' p hth hp
  | some l =>
    simp only [Nested.withAllocs, Option.map_eq_some_iff] at hth
    obtain ⟨a, ha, rfl⟩ := hth
    exact hs a p ha hp

end UnifiedLaunch
end VeriTile.TileLang.Scale
