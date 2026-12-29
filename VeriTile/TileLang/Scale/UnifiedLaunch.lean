import VeriTile.TileLang.Scale.CursorWhile
import VeriTile.TileLang.Scale.LoopControl
import VeriTile.TileLang.Scale.ShuffleElect
import VeriTile.TileLang.Scale.WarpSyncCut

/-! UNSIGNED (#2804). Unified TileScale launch entrypoint composing the zero-move front-end passes
and cut resolvers on top of `CursorWhile` (#3006 = #3002 `ScalarRewrite`/`VectorizedDesugar` +
#2994 `constantStep` + #2995 `CursorWhile` + #2996 nested unit stack + #2998 `ScalarAlloc` +
#2999 `Unroll.dynamicCells?`):

**Caller-applied `Program` helper (not part of the statement-body launch entrypoints):**
- **P1' `rank` tensor drop (`dropRankTensor`, `declareRank`):** strips a `.tensor `rank ..`
  parameter from a patched DeepEP `Program` so the caller supplies `rank` as a scalar launch
  binding (`args.rank`).

**Composed inside `launchBody`, `generatedStartAt`, `programWith`, `threadLaunchAt`, and
`rewrittenLaunchAt`:**
1. **#2991 `LoopControl` (`elimContinueL`):** recursively eliminates loop-local `continue` inside
   `.loop` and `.whileLoop` bodies before downstream lowering, keeping bodies without `continue`
   unchanged (`elimContinueL_of_not_hasContinue`). `generatedStartAt` runs `elimContinueL` again
   so callers entering `threadLaunchAt` directly also clear `continue`; after `launchBody`, this
   second pass is idempotent (`elimContinueL_of_not_hasContinue`).
2. **#3005 P18 storage-label guard (`ScaleArgs.execContextChecked`):** fails closed when any
   allocation name is not a plain storage identifier.
3. **#3006 + #2988 `CursorWhile.generatedStartAt ℓ`:** runs `Nested.preLowerBody`
   (`ScalarRewrite` + `VectorizedDesugar`), `ShuffleElect.generatedStartAt ℓ`
   (`WarpShuffle.generatedStart` — including `ThreadReturn.elim` and DL-159 `WarpShuffle.check`
   while `T.shuffle_elect` is still unlowered — followed by `ShuffleElect.lowerL ℓ`), and
   `CursorWhile.elimBreakL 0`.
4. **#2916 `WarpSyncCut` + named `#2887` `NamedSyncCut` slot (`CutSlot`, `programWith`):**
   wired into the launch program itself (`programWith slot`, via `cutInWith slot` and
   `cutAfterWith slot`). `T.sync_warp()` resolves via `WarpSyncCut.resolveWarpBarrier slot.named`,
   and named `T.sync_threads(id, n)` routes through `CutSlot.resolveNamed` under the named
   premise `CutSlot.Sound` (defaulting to `none` with `named = []`, which retains
   `Cursor.resolveCut`'s DL-110 refusal `"named sync_threads has no signed reading"` until
   `#2887` lands and plugs in `Cursor.resolveNamedBarrier`).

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
    | scalar n d =>
      unfold dropRankTensorParams
      simp only [List.filter_cons, ↓reduceIte]
      exact congrArg (Parameter.scalar n d :: ·) (dropRankTensorParams_of_not_hasRankTensor h.2)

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

/-! ## 1b. Faithful scalar `rank` parameter (`#2880` Option (a)) -/

/-- Whether `ps` declares an admitted scalar `rank` parameter (`rank: T.int32` or `rank: "int32"`). -/
def hasScalarRankParams (ps : List Parameter) : Bool :=
  ps.any fun
    | .scalar `rank (.ident `T.int32) | .scalar `rank (.string "int32") => Bool.true
    | _ => Bool.false

/-- Whether `p`'s entry procedure declares an admitted scalar `rank` parameter. -/
def hasScalarRank (p : Program) : Bool :=
  match p.definition with
  | .factory _ _ prim _ => hasScalarRankParams prim.params
  | .direct fn => hasScalarRankParams fn.params

/-- Entry parameter list of `p` (`prim_func` for a factory, `fn` for a direct kernel). -/
def entryParams (p : Program) : List Parameter :=
  match p.definition with
  | .factory _ _ prim _ => prim.params
  | .direct fn => fn.params

/-- Fail-closed scalar parameter validation and rank binding for `p` (`#2880` Option (a)):
binds `rank` to `a.rank` under the same declared host premise as P1′ (`DB:53`,
`DD:168`/`799`/`858`/`895`, `DC:398`), without rewriting `Parameter.scalar` to a tensor. -/
def scalarRankBindings (p : Program) (a : ScaleArgs) :
    Except String (List (Name × Expr.Scalar)) :=
  ScaleArgs.scaleScalarParamsAt a.rank (entryParams p)

theorem scalarRankBindings_eq_singleton {p : Program} {a : ScaleArgs} {ty : Value}
    {cs : List (Name × Expr.Scalar)}
    (hmem : Parameter.scalar `rank ty ∈ entryParams p)
    (hok : scalarRankBindings p a = .ok cs) :
    Params.dtypeOf ty = .ok .int32 ∧ a.rank < int32Limit ∧
      cs = [(`rank, .integer (Int.ofNat a.rank))] := by
  obtain ⟨_, hdt, hlt, hcs⟩ := ScaleArgs.scaleScalarParamsAt_eq_singleton hmem hok
  exact ⟨hdt, hlt, hcs⟩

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
  until `#2887` lands and plugs in `Cursor.resolveNamedBarrier`).
- Callers plugging a slot into `programWith` / `threadLaunchAt` / `rewrittenLaunchAt` must supply
  the named premise `CutSlot.Sound slot`. -/
structure CutSlot where
  /-- Declared named barrier IDs (`[]` until `#2887` lands, matching `WarpSyncCut.resolveCutWithWarp`). -/
  named : List Nat := []
  /-- Optional named-barrier cut hook (`none` keeps the DL-110 refusal). -/
  resolveNamed :
    Option (Cursor → Statement → Agent → Except String (Next (Except String Cursor))) := none

/-- Named soundness premise for `CutSlot`:
1. When `slot.resolveNamed = none` (default), `slot.named = []`, matching `Cursor.resolveCut`'s
   block-barrier phase object (`WarpSyncCut.phaseObject_ne_syncCut`: a non-empty `named` list
   against `Cursor.resolveCut` would alias warp and block counters).
2. When `slot.resolveNamed = some fn`, every successful named-barrier cut emitted by `fn` for
   agent `a` issues a single barrier-like emission by `a` (`tail = []`, `data = .noValue`) on a
   `.phase c id` counter with `id ∈ slot.named` (disjoint from warp counters by
   `WarpSyncCut.phaseObject_ne_named`), and every continuation cursor preserves `Expr.Scoped a` on
   its names. -/
def CutSlot.Sound (slot : CutSlot) : Prop :=
  match slot.resolveNamed with
  | none => slot.named = []
  | some fn =>
    ∀ (q : Cursor) (s : Statement) (a : Agent) (n : Next (Except String Cursor)),
      fn q s a = .ok n →
      match n with
      | .finish => False
      | .emitGroup head tail k =>
        head.actor = a ∧
        head.data = .noValue ∧
        tail = [] ∧
        (∃ c id, id ∈ slot.named ∧
          ((∃ op d mo, head.event = .bump ⟨.phase c id, op, d, mo⟩) ∨
           (∃ cmp th mo, head.event = .wait (.phase c id) cmp th mo))) ∧
        (∀ rs p', Expr.Scoped a q.names → k rs = .ok p' → Expr.Scoped a p'.names)

/-- The default `CutSlot` (`named := []`, `resolveNamed := none`) satisfies `CutSlot.Sound`. -/
theorem CutSlot.Sound.default : ({} : CutSlot).Sound := rfl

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

/-- Under `CutSlot.Sound`, any successful named `T.sync_threads(x, ...)` cut from `resolveCut slot`
is a single barrier-like emission by `a` on a declared `id ∈ slot.named` phase counter (disjoint
from every warp barrier counter of `slot.named`) whose continuation preserves `Expr.Scoped a`. -/
theorem resolveCut_named_sound {slot : CutSlot} (hslot : slot.Sound)
    {q : Cursor} {x : Argument} {xs : List Argument} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (h : resolveCut slot q (.invoke `T.sync_threads (x :: xs)) a layout = .ok n) :
    ∃ head k c id, n = .emitGroup head [] k ∧
      head.actor = a ∧
      head.data = .noValue ∧
      id ∈ slot.named ∧
      (∀ w, WarpSyncCut.phaseObject slot.named c w ≠ .phase c id) ∧
      ((∃ op d mo, head.event = .bump ⟨.phase c id, op, d, mo⟩) ∨
       (∃ cmp th mo, head.event = .wait (.phase c id) cmp th mo)) ∧
      (∀ rs p', Expr.Scoped a q.names → k rs = .ok p' → Expr.Scoped a p'.names) := by
  unfold CutSlot.Sound at hslot
  cases hr : slot.resolveNamed with
  | none =>
    have hdef : resolveCut slot q (.invoke `T.sync_threads (x :: xs)) a layout =
        .error "named sync_threads has no signed reading" := by
      simp only [resolveCut, hr]
      rfl
    rw [hdef] at h
    cases h
  | some fn =>
    rw [hr] at hslot
    rw [resolveCut_named_slot slot hr] at h
    have hs := hslot q (.invoke `T.sync_threads (x :: xs)) a n h
    cases n with
    | finish => exact False.elim hs
    | emitGroup head tail k =>
      obtain ⟨hact, hdata, htail, ⟨c, id, hid, hev⟩, hsc⟩ := hs
      subst htail
      exact ⟨head, k, c, id, rfl, hact, hdata, hid,
        fun w => WarpSyncCut.phaseObject_ne_named hid c w, hev, hsc⟩

/-! ## 3b. Cut-wired `CursorWhile` program (`cutAfterWith`, `cutInWith`, `walkWith`, `programWith`) -/

private def mapNext {P Q : Type} (g : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (g ∘ k)

private theorem sizeOf_append_right {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ _ ih =>
    simp only [List.cons_append, List.cons.sizeOf_spec]
    omega

/-- `Cursor.cutAfter` parameterized by `UnifiedLaunch.resolveCut slot`. -/
noncomputable def cutAfterWith (slot : CutSlot) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, p.rest with
  | none, [] => .ok .finish
  | none, s :: ss => resolveCut slot (Cursor.start f ss p.signals) s ctx.agent layout
  | some _, _ :: _ => .error "terminal actions require a local prefix"
  | some resolve, [] => do
    let ops ← resolve { f with memory := .single default }
    return Cursor.emitActions ctx.agent ops

theorem cutAfterWith_memory (slot : CutSlot) (ctx : Worker) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame) (σ : DistState) :
    cutAfterWith slot ctx p layout { f with memory := σ } = cutAfterWith slot ctx p layout f := rfl

/-- `Unroll.cutIn` parameterized by `UnifiedLaunch.resolveCut slot` (resolving `T.sync_warp()` via
`#2916` `WarpSyncCut` and named `T.sync_threads` via `slot.resolveNamed`, including inside nested
unrolled loop iterations). -/
noncomputable def cutInWith (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    Except String (Next (Except String Cursor)) :=
  match p.terminal, htodo : p.todo with
  | none, s :: ss => match hu : Unroll.unitHead? p.signals s with
    | some (i, v, Rb, t, S) =>
      if f.fixed.contains i then .error "duplicate or shadowed loop binder"
      else match (stmtsFx ctx Rb).run (Unroll.enter f i v) with
        | .ok g => mapNext (fun c => c >>= Unroll.exitAt f g i v Rb ss) <$>
            if (Unroll.unitHead? p.signals t).isSome then
              cutInWith slot ctx layout (Cursor.start g (t :: S) p.signals) g
            else
              resolveCut slot (Cursor.start g S p.signals) t ctx.agent layout
        | .error e => .error e
    | none => cutAfterWith slot ctx p layout f
  | _, _ => cutAfterWith slot ctx p layout f
termination_by sizeOf p.todo
decreasing_by
  have hs := (Unroll.unitHead_spec hu).1
  have hle := sizeOf_append_right Rb (t :: S)
  show sizeOf (t :: S) < sizeOf p.todo
  rw [htodo, hs]
  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
    unfold Unroll.unit
    simp only [Statement.loop.sizeOf_spec]
    omega
  have h2 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) <
      sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
    simp only [List.cons.sizeOf_spec]
    omega
  omega

/-- Resolving a cut with `cutInWith slot` reads no memory. -/
theorem cutInWith_memory (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    (σ : DistState) :
    cutInWith slot ctx layout p { f with memory := σ } = cutInWith slot ctx layout p f := by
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
      cases hu : Unroll.unitHead? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := Unroll.unitHead_spec hu
        have hR := hspec.2.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · simp only [hi]
          rw [show Unroll.enter { f with memory := σ } i v = { Unroll.enter f i v with memory := σ } from rfl,
            (Unroll.replay_run ctx _ Rb hR (Unroll.enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (Unroll.enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (Unroll.unitHead? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
                  unfold Unroll.unit
                  simp only [Statement.loop.sizeOf_spec]
                  omega
                have h2 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) <
                    sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]
                  omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]
              rfl

/-- At a cursor headed by `T.sync_warp()` (with no terminal action), `cutInWith slot` resolves via
`WarpSyncCut.resolveWarpBarrier slot.named`. -/
theorem cutInWith_sync_warp (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame)
    {ss : List Statement} (hterm : p.terminal = none)
    (htodo : p.todo = .invoke `T.sync_warp [] :: ss) :
    cutInWith slot ctx layout p f =
      (Cursor.start f ss p.signals).resolveWarpBarrier slot.named (.invoke `T.sync_warp [])
        ctx.agent := by
  cases p with
  | mk names fixed floats todo signals pending terminal =>
    dsimp only at hterm htodo
    subst hterm htodo
    have hsite : Cursor.site signals (.invoke `T.sync_warp []) = Bool.true := by
      simp [Cursor.site]
    have hunit : Unroll.unitHead? signals (.invoke `T.sync_warp []) = none :=
      Unroll.unitHead_site hsite
    have hrest : (Cursor.mk names fixed floats (.invoke `T.sync_warp [] :: ss) signals pending none).rest =
        .invoke `T.sync_warp [] :: ss := by
      simp [Cursor.rest, hsite]
    rw [cutInWith]
    dsimp only
    split
    · rename_i _ _ _ _ _ hu
      rw [hunit] at hu
      cases hu
    · simp only [cutAfterWith, hrest, resolveCut]

/-- A stop succeeds only if `cutInWith slot` resolves its cut. -/
noncomputable def checkWith (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (f : Expr.Frame) : Except String Unit :=
  (fun _ => ()) <$> cutInWith slot ctx layout (Nested.resume p r) f

theorem checkWith_memory (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (r : List Statement)
    (f : Expr.Frame) (σ : DistState) :
    checkWith slot ctx layout p r { f with memory := σ } = checkWith slot ctx layout p r f := by
  unfold checkWith
  rw [cutInWith_memory]

/-- `CursorWhile.walk` wired with `checkWith slot`. -/
noncomputable def walkWith (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (p : Cursor)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Walk :=
  .seq (LocalWord.writeback ctx p.pending)
    (CursorWhile.walkL ctx p.signals (checkWith slot ctx layout p) lib fuel none none
      p.todo [] (.leaf (checkWith slot ctx layout p []) []))

/-- Unified per-thread `AgentProgram` composing `CursorWhile.walkL` with `UnifiedLaunch.cutInWith slot`
(wiring `#2916` `WarpSyncCut` and the `#2887` `CutSlot` directly into the launch's `segment` check
and `next` event resolver). -/
noncomputable def programWith (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) :
    AgentProgram (Except String Cursor) where
  segment
    | .error _ => ⟨ctx.agent, fun _ => none, fun _ => ∅, fun _ => ∅⟩
    | .ok p => (walkWith slot ctx layout fuel p lib).fx.segment ctx (p.frame (.single default))
  next pc σ :=
    (pc >>= fun p => (walkWith slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWith slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish

theorem walkWith_sound {slot : CutSlot} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (p : Cursor) :
    (walkWith slot ctx layout fuel p lib).Sound ctx :=
  Walk.seq_sound (LocalWord.writeback_sound _ _)
    (CursorWhile.walkL_sound ctx p.signals (checkWith slot ctx layout p) lib
      (hk := hk) (ha := ha) (checkWith_memory slot ctx layout p) fuel none none
      (fun _ hw => by cases hw) (fun _ hw => by cases hw)
      p.todo [] _ (Walk.leaf_sound (checkWith_memory slot ctx layout p []) []))

/-- Footprint soundness of `UnifiedLaunch.programWith slot` (holds for any `CutSlot`; `CutSlot.Sound`
is used for the named-barrier emission invariant in `resolveCut_named_sound`). -/
theorem programWith_sound {slot : CutSlot} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWith slot ctx layout fuel lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWith]
  | ok p => exact (walkWith_sound hk ha layout fuel p).fx.segment _ (hs p rfl)

/-- Next-event determinism of `UnifiedLaunch.programWith slot`. -/
theorem programWith_next_determine {slot : CutSlot} {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat}
    {p : Cursor} {σ τ : DistState} {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWith slot ctx layout fuel p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWith slot ctx layout fuel p lib).run (p.frame σ) = .ok (f, r)) :
    (programWith slot ctx layout fuel lib).next (.ok p) τ =
      (programWith slot ctx layout fuel lib).next (.ok p) σ := by
  have hs := walkWith_sound (slot := slot) hk ha layout fuel p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWith slot ctx layout fuel p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWith slot ctx layout fuel p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWith slot ctx layout fuel p lib).run (p.frame τ) >>= fun fr =>
      cutInWith slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWith slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWith slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (cutInWith slot ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD .finish =
    (cutInWith slot ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [cutInWith_memory]

/-- Direct launch-program witness for `T.sync_warp()`: at a clean cursor headed by `T.sync_warp()`,
`(programWith slot ctx layout fuel lib).next (.ok p) σ` emits the `WarpSyncCut` barrier event
rather than returning `.finish` / refusing the site. -/
theorem programWith_next_sync_warp {slot : CutSlot} {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {fuel : Nat} {lib : Ops.Library}
    {p : Cursor} {ss : List Statement} {σ : DistState} {ev : Next (Except String Cursor)}
    (hpend : p.pending = none) (hterm : p.terminal = none)
    (htodo : p.todo = .invoke `T.sync_warp [] :: ss)
    (hw : (Cursor.start (p.frame σ) ss p.signals).resolveWarpBarrier slot.named
        (.invoke `T.sync_warp []) ctx.agent = .ok ev) :
    (programWith slot ctx layout fuel lib).next (.ok p) σ = ev := by
  have hsite : Cursor.site p.signals (.invoke `T.sync_warp []) = Bool.true := by
    simp [Cursor.site]
  have hstop : Unroll.stop p.signals (.invoke `T.sync_warp []) = Bool.true := by
    simp [Unroll.stop, hsite]
  have hcut : cutInWith slot ctx layout (Nested.resume p (.invoke `T.sync_warp [] :: ss))
      (p.frame σ) = .ok ev := by
    rw [cutInWith_sync_warp slot ctx layout (Nested.resume p (.invoke `T.sync_warp [] :: ss))
      (p.frame σ) (ss := ss) (by simp [Nested.resume, hterm]) (by simp [Nested.resume])]
    exact hw
  have hchk : checkWith slot ctx layout p (.invoke `T.sync_warp [] :: ss) (p.frame σ) = .ok () := by
    simp [checkWith, hcut]
  have hwalk : (walkWith slot ctx layout fuel p lib).run (p.frame σ) =
      .ok (p.frame σ, .invoke `T.sync_warp [] :: ss) := by
    simp [walkWith, hpend, htodo, LocalWord.writeback, Walk.seq, Fx.ok, CursorWhile.walkL,
      CursorWhile.walkLWith, CursorWhile.walkSWith, hstop, Walk.leaf, hchk,
      bind, Except.bind]
  show ((walkWith slot ctx layout fuel p lib).run (p.frame σ) >>= fun fr =>
      cutInWith slot ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish = ev
  rw [hwalk]
  simp [hcut, bind, Except.bind, Except.toOption]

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
2. `#2991` loop-local `continue` elimination (`elimContinueL`; idempotent via
   `elimContinueL_of_not_hasContinue` when called after `launchBody`),
3. `#3006` + `#2988` `CursorWhile.generatedStartAt ℓ` (`Nested.preLowerBody` [`ScalarRewrite` +
   `VectorizedDesugar`], `ShuffleElect.generatedStartAt ℓ` [`WarpShuffle.generatedStart` with
   `ThreadReturn.elim` and DL-159 `WarpShuffle.check` while `T.shuffle_elect` is still unlowered,
   followed by `ShuffleElect.lowerL ℓ`], and `CursorWhile.elimBreakL 0`). Note that
   `WarpShuffle.generatedStart` runs its literal-lane check at `ℓ = 0`, so for `ℓ ≠ 0` the
   literal-lane check runs at `0` while `T.shuffle_elect` lowers at `ℓ`. -/
def generatedStartAt (ℓ : Nat) (a : ScaleArgs) (σ : DistState) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) : Except String Cursor := do
  let _ ← a.execContextChecked
  let body1 ← elimContinueL body
  CursorWhile.generatedStartAt ℓ a σ body1 signals floats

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
    (hp : CursorWhile.generatedStartAt ℓ a σ body signals floats = .ok p) :
    generatedStartAt ℓ a σ body signals floats = .ok p := by
  simp [generatedStartAt, hs, elimContinueL_of_not_hasContinue body hc, hp,
    bind, Except.bind]

private def blocked (actor : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨actor, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

/-- Unified thread launch composing `UnifiedLaunch.programWith slot` (`#2916` `WarpSyncCut` +
`#2887` `CutSlot` + `#3006` `CursorWhile`) with `UnifiedLaunch.generatedStartAt ℓ`
(`#3005` + `#2991` + `#3006` + `#2988`). -/
noncomputable def threadLaunchAt (ℓ fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (body : List Statement)
    (signals : List Name) (floats : Option Expr.Floats := none) (slot : CutSlot := {}) :
    Dist.Launch (Except String Cursor) :=
  let base := CursorWhile.threadLaunchAt fuel plan env σ threads body signals floats
  { base with
    program := fun actor => match threads actor with
      | some a => if actor = a.threadAgent then
          programWith slot a.worker a.signalRegion fuel
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)
        else blocked actor
      | none => blocked actor
    start := fun actor => match elimContinueL body with
      | .error e => (threads actor).map fun _ => .error e
      | .ok body1 => match ThreadReturn.uniformCheck body1 with
        | .ok _ => (threads actor).map fun a =>
            if actor = a.threadAgent then generatedStartAt ℓ a σ body signals floats
            else .error "TileScale thread identity mismatch"
        | .error e => (threads actor).map fun _ => .error e }

theorem threadLaunchAt_program {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {slot : CutSlot} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAt ℓ fuel plan env σ threads body signals floats slot).program a.threadAgent =
      programWith slot a.worker a.signalRegion fuel
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [threadLaunchAt, h, ↓reduceIte]

theorem threadLaunchAt_start {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body body1 : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {slot : CutSlot} {a : ScaleArgs}
    (hc : elimContinueL body = .ok body1) (hu : ThreadReturn.uniformCheck body1 = .ok ())
    (h : threads a.threadAgent = some a) :
    (threadLaunchAt ℓ fuel plan env σ threads body signals floats slot).start a.threadAgent =
      some (generatedStartAt ℓ a σ body signals floats) := by
  simp only [threadLaunchAt, hc, hu, h, Option.map_some, ↓reduceIte]

theorem threadLaunchAt_footprints {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {slot : CutSlot}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAt ℓ fuel plan env σ threads body signals floats slot).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchAt]
  cases hth : threads actor with
  | none => constructor <;> simp [blocked]
  | some a =>
    by_cases heq : actor = a.threadAgent
    · simp only [heq, ↓reduceIte]
      exact programWith_sound (contractsSoundAt_threadLibraryAt a.worker plan)
        (thread_allocsScoped _ _ _) a.signalRegion fuel pc (fun p hp => hs a p hth hp)
    · simp only [heq, ↓reduceIte]
      constructor <;> simp [blocked]

/-- Unified rewritten launch composing `UnifiedLaunch.launchBody` (`#2991` + `#3002` +
`Scale.scopedBody` + arm hoists), `Nested.withAllocs` (`#2998` `ScalarAlloc`),
`UnifiedLaunch.generatedStartAt ℓ` (`#3005` + `#2991` + `#3006` + `#2988`), and
`UnifiedLaunch.programWith slot ... fuel` (`#2916` `WarpSyncCut` + `#2887` `CutSlot` + `#2994` +
`#2995` + `#2996` + `#2999`). -/
noncomputable def rewrittenLaunchAt (ℓ fuel : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none)
    (slot : CutSlot := {}) :
    Dist.Launch (Except String Cursor) :=
  match launchBody outer body with
  | .ok (allocs, code) =>
    threadLaunchAt ℓ fuel plan env σ (Nested.withAllocs allocs threads) code signals floats slot
  | .error e =>
    { threadLaunchAt ℓ fuel plan env σ threads [] signals floats slot with
      start := fun actor => (threads actor).map fun _ => .error e }

theorem rewrittenLaunchAt_program {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {slot : CutSlot}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).program a.threadAgent =
      programWith slot (Nested.entry allocs a).worker a.signalRegion fuel
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← Nested.entry_agent allocs a, threadLaunchAt_program (Nested.withAllocs_entry h)]
  cases allocs <;> simp [Nested.entry, ScaleArgs.worker, ScaleArgs.execContext]

theorem rewrittenLaunchAt_start {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {slot : CutSlot}
    {allocs : Option (List Allocation)} {code code1 : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code))
    (hc : elimContinueL code = .ok code1)
    (hu : ThreadReturn.uniformCheck code1 = .ok ())
    (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).start a.threadAgent =
      some (generatedStartAt ℓ (Nested.entry allocs a) σ code signals floats) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← Nested.entry_agent allocs a]
  exact threadLaunchAt_start hc hu (Nested.withAllocs_entry h)

theorem rewrittenLaunchAt_refused {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {slot : CutSlot}
    {e : String} (hb : launchBody outer body = .error e) :
    (rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).start =
      fun actor => (threads actor).map fun _ => .error e := by
  simp only [rewrittenLaunchAt, hb]

theorem rewrittenLaunchAt_footprints {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {slot : CutSlot}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : launchBody outer body = .ok (allocs, code)) (actor : Agent)
    (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot).program actor).segment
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
