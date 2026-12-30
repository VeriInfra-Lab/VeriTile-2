import VeriTile.TileLang.Scale.NestedLaunchAt
import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Scale.ScalarAlloc
import VeriTile.TileLang.Scale.WaitCut
import VeriTile.TileLang.Scale.PutVecCut

/-! UNSIGNED (F16, #2804). The combined launch applies the front-end rewrites.

`Nested.rewrittenLaunchAt` takes the source launch body, not a rewritten one. Before lowering
it applies, in this order:
1. the Scoped rewrite of `Program.threadBody` (#2657), when the body has a `T.alloc_var`: the
   scalar becomes the cell `x[0]` of the thread's own allocation;
2. `MemCut.hoistStores` (F1): a memory-reading `T.st` value is bound in the segment first;
3. `WaitCut.hoistThresholds` (F2b): a memory-reading `T.wait_*` threshold is bound first.
   Both are top-level rewrites; `Arm.apply` runs each at the top level and in every branch arm,
   loop body and `while` body, because the DeepEP sites (`DD:334`, `DD:603`, `DC:175`) sit inside
   `while` and `if T.shuffle_elect(32)`;
4. `PutVec.hoistList` (F3b): each cell read `x[0]` in a `T.put_warp` address is bound first.
It then runs `Nested.threadLaunchAt` (F15) on the rewritten code, with the thread's allocations
set to those of the Scoped rewrite.

**Preservation** (`rewrittenLaunchAt_of_preserved`). Each rewrite is the identity on the bodies
that pass `Nested.preserved`: a body with no `T.alloc_var` is kept with the threads' allocations, and
each hoist keeps a body whose sites read no memory at the operand it binds (`hoistStores_id`,
`hoistThresholds_id`, `hoistList_id`), at every depth (`Arm.apply_id`). Without the rewrite such a
site is refused ("st value reads memory", "wait threshold reads memory", the unhoisted
`put_warp` index), so these bodies already lower. They are strictly fewer than the bodies that
lower without the rewrites: a body with a `T.alloc_var` that lowers without the Scoped rewrite
(K22, patched K24) fails `Nested.preserved` and stays on `Nested.threadLaunchAt`. On the bodies that pass
`Nested.preserved` the launch is `Nested.threadLaunchAt` itself, so every start, segment and event
is the same. Where a rewrite fires, no equivalence with the unrewritten body is claimed (DL-160).
 -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

/-! ## Each hoist is the identity where it is not needed -/

namespace MemCut
open private valueOf from VeriTile.TileLang.Scale.MemCut

/-- The `T.st` value reads no memory, so `resolveSt` does not refuse it as "st value reads
memory". Other statements are kept by `hoistStores`. -/
def storeLexical : Statement → Bool
  | .invoke `T.st args => match valueOf args with
    | some v => (Params.valueNames v).isEmpty
    | none => Bool.true
  | _ => Bool.true

theorem hoistStoresAt_keep (k : Nat) {s : Statement} (ss : List Statement)
    (h : storeLexical s = Bool.true) :
    hoistStoresAt k (s :: ss) = ((hoistStoresAt k ss).1, s :: (hoistStoresAt k ss).2) := by
  rw [hoistStoresAt.eq_def]
  split
  · rename_i heq; cases heq
  · rename_i heq
    injection heq with h1 h2
    subst h1 h2
    unfold storeLexical at h
    split
    · rename_i v hv
      simp only [hv] at h
      simp [h]
    · rfl
  · rename_i heq
    injection heq with h1 h2
    subst h1 h2
    rfl

theorem hoistStoresAt_id (k : Nat) : ∀ ss : List Statement, ss.all storeLexical = Bool.true →
    hoistStoresAt k ss = (k, ss)
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [hoistStoresAt_keep k ss h.1, hoistStoresAt_id k ss h.2]

theorem hoistStores_keep {s : Statement} (ss : List Statement) (h : storeLexical s = Bool.true) :
    hoistStores (s :: ss) = s :: hoistStores ss := by
  simp only [hoistStores, hoistStoresAt_keep 0 ss h]

theorem hoistStores_id : ∀ ss : List Statement, ss.all storeLexical = Bool.true → hoistStores ss = ss
  | ss, h => by simp only [hoistStores, hoistStoresAt_id 0 ss h]

end MemCut

namespace WaitCut

/-- The `T.wait_*` threshold reads no memory, so `resolveWait` does not refuse it as "wait
threshold reads memory". Other statements are kept by `hoistThresholds`. -/
def thresholdLexical : Statement → Bool
  | .invoke n args => !(waitNames.contains n) || match expectedOf args with
    | some e => (Params.valueNames e).isEmpty
    | none => Bool.true
  | _ => Bool.true

theorem hoistThresholds_id :
    ∀ ss : List Statement, ss.all thresholdLexical = Bool.true → hoistThresholds ss = ss
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [hoistThresholds_keep ss ?_, hoistThresholds_id ss h.2]
    intro n args e hs hn he
    have h1 := h.1
    subst hs
    simp only [thresholdLexical, hn, he, Bool.not_true, Bool.false_or] at h1
    exact h1

end WaitCut

namespace PutVec

mutual
/-- No `T.put_warp` address, at any depth `hoistList` reaches, reads a cell `x[0]`. -/
def cellFreeS : Statement → Bool
  | .invoke `T.put_warp args => ((args.map argument).flatMap (·.2)).isEmpty
  | .branch _ y n => cellFreeL y && cellFreeL n
  | .loop _ _ _ body => cellFreeL body
  | .whileLoop _ body => cellFreeL body
  | _ => Bool.true
def cellFreeL : List Statement → Bool
  | [] => Bool.true
  | s :: ss => cellFreeS s && cellFreeL ss
end

theorem cells_nil : ∀ v : Value, (cells v).2 = [] → (cells v).1 = v := by
  intro v
  induction v using cells.induct <;> intro h <;> simp_all [cells]

theorem coords_nil : ∀ cs : List Index, (coords cs).2 = [] → (coords cs).1 = cs
  | [], _ => rfl
  | .atIndex v :: cs, h => by
    simp only [coords, List.append_eq_nil_iff] at h ⊢
    rw [cells_nil v h.1, coords_nil cs h.2]
  | .slice .. :: cs, h => by
    simp only [coords] at h ⊢
    rw [coords_nil cs h]

theorem address_nil (v : Value) (h : (address v).2 = []) : (address v).1 = v := by
  unfold address at h ⊢
  split
  · rename_i b cs
    simp only at h ⊢
    rw [coords_nil cs h]
  · rfl

theorem argument_nil (a : Argument) (h : (argument a).2 = []) : (argument a).1 = a := by
  cases a <;> simp only [argument] at h ⊢ <;> rw [address_nil _ h]

theorem args_nil {args : List Argument} (h : (args.map argument).flatMap (·.2) = []) :
    args.map (fun a => (argument a).1) = args := by
  induction args with
  | nil => rfl
  | cons a as ih =>
    simp only [List.map_cons, List.flatMap_cons, List.append_eq_nil_iff] at h ⊢
    rw [argument_nil a h.1, ih h.2]

mutual
theorem hoistStmt_id : (s : Statement) → cellFreeS s = Bool.true → hoistStmt s = [s]
  | .branch c y n, h => by
    simp only [cellFreeS, Bool.and_eq_true] at h
    simp only [hoistStmt, hoistList_id y h.1, hoistList_id n h.2]
  | .loop bs it args body, h => by
    simp only [cellFreeS] at h
    simp only [hoistStmt, hoistList_id body h]
  | .whileLoop c body, h => by
    simp only [cellFreeS] at h
    simp only [hoistStmt, hoistList_id body h]
  | .invoke n args, h => by
    by_cases hn : n = `T.put_warp
    · subst hn
      simp only [cellFreeS] at h
      have h0 := List.isEmpty_iff.mp h
      simp only [hoistStmt]
      exact hoistPut_of_nil h0 (args_nil h0)
    · unfold hoistStmt
      split <;> simp_all
  | .assign .., _ | .annotate .., _ | .update .., _ | .ret _, _ | .kernel .., _ | .role .., _
  | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => by simp only [hoistStmt]
theorem hoistList_id : (ss : List Statement) → cellFreeL ss = Bool.true → hoistList ss = ss
  | [], _ => rfl
  | s :: ss, h => by
    simp only [cellFreeL, Bool.and_eq_true] at h
    simp only [hoistList, hoistStmt_id s h.1, hoistList_id ss h.2, List.singleton_append]
end

end PutVec

/-! ## The top-level hoists in every arm -/

namespace Arm

mutual
/-- Apply `h` to every statement list inside `s`: branch arms, loop and `while` bodies, the
statements `PutVec.hoistList` also enters. -/
def stmt (h : List Statement → List Statement) : Statement → Statement
  | .branch c y n => .branch c (h (list h y)) (h (list h n))
  | .loop bs it args body => .loop bs it args (h (list h body))
  | .whileLoop c body => .whileLoop c (h (list h body))
  | s => s
def list (h : List Statement → List Statement) : List Statement → List Statement
  | [] => []
  | s :: ss => stmt h s :: list h ss
end

/-- UNSIGNED (F16, #2804). `h` at the top level and in every arm, innermost first. -/
def apply (h : List Statement → List Statement) (ss : List Statement) : List Statement :=
  h (list h ss)

mutual
/-- `p` holds at every statement inside `s`. -/
def deepS (p : Statement → Bool) : Statement → Bool
  | .branch _ y n => deepL p y && deepL p n
  | .loop _ _ _ body => deepL p body
  | .whileLoop _ body => deepL p body
  | _ => Bool.true
/-- `p` holds at every statement of the list, at every depth `stmt` reaches. -/
def deepL (p : Statement → Bool) : List Statement → Bool
  | [] => Bool.true
  | s :: ss => p s && deepS p s && deepL p ss
end

theorem deepL_all {p : Statement → Bool} : ∀ {ss : List Statement}, deepL p ss = Bool.true →
    ss.all p = Bool.true
  | [], _ => rfl
  | s :: ss, h => by
    simp only [deepL, Bool.and_eq_true] at h
    simp only [List.all_cons, h.1.1, deepL_all h.2, Bool.and_self]

variable {h : List Statement → List Statement} {p : Statement → Bool}

mutual
theorem stmt_id (hid : ∀ l, l.all p = Bool.true → h l = l) :
    (s : Statement) → deepS p s = Bool.true → stmt h s = s
  | .branch c y n, hs => by
    simp only [deepS, Bool.and_eq_true] at hs
    simp only [stmt, list_id hid y hs.1, list_id hid n hs.2, hid y (deepL_all hs.1), hid n (deepL_all hs.2)]
  | .loop bs it args body, hs => by
    simp only [deepS] at hs
    simp only [stmt, list_id hid body hs, hid body (deepL_all hs)]
  | .whileLoop c body, hs => by
    simp only [deepS] at hs
    simp only [stmt, list_id hid body hs, hid body (deepL_all hs)]
  | .assign .., _ | .annotate .., _ | .update .., _ | .invoke .., _ | .ret _, _ | .kernel .., _
  | .role .., _ | .assertStatic .., _ | .breakLoop, _ | .continueLoop, _ => by simp only [stmt]
theorem list_id (hid : ∀ l, l.all p = Bool.true → h l = l) :
    (ss : List Statement) → deepL p ss = Bool.true → list h ss = ss
  | [], _ => rfl
  | s :: ss, hs => by
    simp only [deepL, Bool.and_eq_true] at hs
    simp only [list, stmt_id hid s hs.1.2, list_id hid ss hs.2]
end

/-- **Preservation in every arm.** If `h` keeps every list on which `p` holds, then `apply h`
keeps every body on which `p` holds at every depth. -/
theorem apply_id (hid : ∀ l, l.all p = Bool.true → h l = l) {ss : List Statement}
    (hs : deepL p ss = Bool.true) : apply h ss = ss := by
  simp only [apply, list_id hid ss hs, hid ss (deepL_all hs)]

end Arm

namespace MemCut
open private valueOf from VeriTile.TileLang.Scale.MemCut

mutual
theorem hoistStoresDeepS_id (k : Nat) :
    (s : Statement) → storeLexical s = Bool.true → Arm.deepS storeLexical s = Bool.true →
    hoistStoresDeepS k s = (k, [s])
  | .branch c y n, _, hs => by
    simp only [Arm.deepS, Bool.and_eq_true] at hs
    simp only [hoistStoresDeepS, hoistStoresDeepL_id k y hs.1, hoistStoresDeepL_id k n hs.2]
  | .loop bs it args body, _, hs => by
    simp only [Arm.deepS] at hs
    simp only [hoistStoresDeepS, hoistStoresDeepL_id k body hs]
  | .whileLoop c body, _, hs => by
    simp only [Arm.deepS] at hs
    simp only [hoistStoresDeepS, hoistStoresDeepL_id k body hs]
  | .invoke n args, h, _ => by
    by_cases hn : n = `T.st
    · subst hn
      unfold storeLexical at h
      simp only [hoistStoresDeepS, ↓reduceIte]
      cases hv : valueOf args with
      | none => rfl
      | some v =>
        simp only [hv] at h
        simp [h]
    · simp only [hoistStoresDeepS, hn, ↓reduceIte]
  | .assign .., _, _ | .annotate .., _, _ | .update .., _, _ | .ret _, _, _ | .kernel .., _, _
  | .role .., _, _ | .assertStatic .., _, _ | .breakLoop, _, _ | .continueLoop, _, _ => by
    simp only [hoistStoresDeepS]

theorem hoistStoresDeepL_id (k : Nat) :
    (ss : List Statement) → Arm.deepL storeLexical ss = Bool.true →
    hoistStoresDeepL k ss = (k, ss)
  | [], _ => rfl
  | s :: ss, h => by
    simp only [Arm.deepL, Bool.and_eq_true] at h
    simp only [hoistStoresDeepL, hoistStoresDeepS_id k s h.1.1 h.1.2,
      hoistStoresDeepL_id k ss h.2, List.singleton_append]
end

theorem hoistStoresDeep_id {ss : List Statement} (hs : Arm.deepL storeLexical ss = Bool.true) :
    hoistStoresDeep ss = ss := by
  simp only [hoistStoresDeep, hoistStoresDeepL_id 0 ss hs]

end MemCut

/-! ## The launch -/

namespace Nested

/-- The hoists of F1, F2b and F3b, in that order, after the Scoped rewrite, each in every arm
(`hoistStoresDeep` and `hoistList` enter the arms themselves; `hoistStoresDeep` assigns a fresh
per-site temporary `#st_value`, `#st_value_1`, ... so distinct stores never clash in dtype). -/
def hoists (ss : List Statement) : List Statement :=
  PutVec.hoistList (Arm.apply WaitCut.hoistThresholds (MemCut.hoistStoresDeep ss))

/-- UNSIGNED (F16, #2804). The launch input. A body with a `T.alloc_var` goes through the Scoped
rewrite of `Program.threadBody` (`outer` holds the names bound outside the launch body, which no
allocation may shadow); it also gives the body's allocations. A body without one is kept, and the
threads keep their own allocations. Then the hoists apply. Unlike `Program.threadBody`, the
whole-program allocation pass is not run, so a body with nested non-scalar allocations and no
`T.alloc_var` (K22) is admitted, as `Nested.threadLaunchAt` admits it. -/
def launchBody (outer : List Name) (body : List Statement) :
    Except String (Option (List Allocation) × List Statement) := do
  let body0 ←
    if noPowStmts body && !VectorizedDesugar.hasVectorized body then .ok body
    else VectorizedDesugar.desugarStmts (ScalarRewrite.foldPowStmts body)
  if (Params.statementsNames body0).contains `T.alloc_var then
    let b ← scopedBody .tileScale outer body0
    return (some b.allocs, hoists b.code)
  else
    checkArmBindings outer body0
    return (none, hoists body0)

/-- Each thread runs with the allocations of the Scoped rewrite, if it gave any, with non-`int32`
uninitialized `T.alloc_var` records normalized to 1-element thread-local allocations
(`ScalarAlloc.execAllocs`, #2804 P1/P2 gap 1) so `Exec.allocate` admits `"int64"`, `"float32"`,
and `"bool"` without modifying `Exec/Stmt.lean`. `int32` `.var` records and all other forms are
unchanged. -/
def withAllocs : Option (List Allocation) → (Agent → Option ScaleArgs) → Agent → Option ScaleArgs
  | none, threads => threads
  | some allocs, threads => fun t => (threads t).map fun a => {a with allocs := ScalarAlloc.execAllocs allocs}

/-- The thread entry after `withAllocs`. -/
def entry (allocs : Option (List Allocation)) (a : ScaleArgs) : ScaleArgs :=
  match allocs with
  | none => a
  | some allocs => {a with allocs := ScalarAlloc.execAllocs allocs}

/-- UNSIGNED (F16, #2804). `Nested.threadLaunchAt` (F15) on the rewritten body. A body that the
Scoped rewrite refuses starts no participant: each starts with the refusal. -/
noncomputable def rewrittenLaunchAt (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  match launchBody outer body with
  | .ok (allocs, code) => threadLaunchAt plan env σ (withAllocs allocs threads) code signals floats
  | .error e => { threadLaunchAt plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

theorem withAllocs_entry {allocs : Option (List Allocation)} {threads : Agent → Option ScaleArgs}
    {a : ScaleArgs} (h : threads a.threadAgent = some a) :
    withAllocs allocs threads (entry allocs a).threadAgent = some (entry allocs a) := by
  cases allocs with
  | none => exact h
  | some l =>
    simp [withAllocs, entry, ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx]
      at h ⊢
    simp [h]

theorem entry_agent (allocs : Option (List Allocation)) (a : ScaleArgs) :
    (entry allocs a).threadAgent = a.threadAgent := by cases allocs <;> rfl

/-! ### Preservation -/

theorem hoists_id {ss : List Statement} (hs : Arm.deepL MemCut.storeLexical ss = Bool.true)
    (hw : Arm.deepL WaitCut.thresholdLexical ss = Bool.true) (hc : PutVec.cellFreeL ss = Bool.true) :
    hoists ss = ss := by
  simp only [hoists, MemCut.hoistStoresDeep_id hs, Arm.apply_id WaitCut.hoistThresholds_id hw,
    PutVec.hoistList_id ss hc]

/-- The executable premise of preservation: no `T.alloc_var`, no memory-reading `T.st` value or
wait threshold at any depth the hoists reach, and no cell read in a `T.put_warp` address. Without the rewrites
each of these is refused ("st value reads memory", "wait threshold reads memory", the
unhoisted `put_warp` index), and the Scoped rewrite is the identity exactly on the bodies with
no `T.alloc_var`. -/
def preserved (body : List Statement) : Bool :=
  !(Params.statementsNames body).contains `T.alloc_var && Arm.deepL MemCut.storeLexical body &&
    Arm.deepL WaitCut.thresholdLexical body && PutVec.cellFreeL body &&
    noPowStmts body && !VectorizedDesugar.hasVectorized body &&
    noBranchPlainBindsL body

/-- **Preservation.** Each rewrite is the identity on a body that passes `preserved`, and the
launch is then `Nested.threadLaunchAt` on the body itself: every start, segment and next event is
the same, for every `outer`. -/
theorem rewrittenLaunchAt_of_preserved {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : preserved body = Bool.true) :
    rewrittenLaunchAt plan env σ threads outer body signals floats =
      threadLaunchAt plan env σ threads body signals floats := by
  simp only [preserved, Bool.and_eq_true, Bool.not_eq_true'] at h
  obtain ⟨⟨⟨⟨⟨⟨hv, hs⟩, hw⟩, hc⟩, hp⟩, hvec⟩, harm⟩ := h
  have hb : launchBody outer body = .ok (none, body) := by
    simp only [launchBody, hp, hvec, Bool.not_false, Bool.and_self, ↓reduceIte, bind, Except.bind,
      hv, Bool.false_eq_true, checkArmBindings_of_noBranchPlainBinds outer harm,
      hoists_id hs hw hc]; rfl
  simp only [rewrittenLaunchAt, hb, withAllocs]

/-! ### Where the rewrites fire -/

/-- Each participating thread runs the loop-walk program `Unroll.program` (#2804 P5b) with the per-thread library and the
rewritten body's allocations. -/
theorem rewrittenLaunchAt_program {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {allocs : Option (List Allocation)}
    {code : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAt plan env σ threads outer body signals floats).program a.threadAgent =
      Unroll.program (entry allocs a).worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← entry_agent allocs a, threadLaunchAt_program (withAllocs_entry h)]
  cases allocs <;> rfl

/-- UNSIGNED (#2804 P5b). The bridge to the F16 definition: at a cursor with no loop hiding a
site (`Unroll.loopHides`), or whose local prefix hides no site, a participating thread has the segment and next event of
`Nested.program` on the rewritten body's allocations. -/
theorem rewrittenLaunchAt_program_nested {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    {p : Cursor} (hp : Macro.anyNestedList (Unroll.loopHides p.signals) p.todo = Bool.false ∨
      Macro.anyNestedList (Cursor.site p.signals) p.code = Bool.false) :
    ((rewrittenLaunchAt plan env σ threads outer body signals floats).program
        a.threadAgent).segment (.ok p) = (program (entry allocs a).worker a.signalRegion
          (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).segment
        (.ok p) ∧
      ∀ τ, ((rewrittenLaunchAt plan env σ threads outer body signals floats).program
          a.threadAgent).next (.ok p) τ = (program (entry allocs a).worker a.signalRegion
            (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).next
          (.ok p) τ := by
  rw [rewrittenLaunchAt_program hb h]
  exact Unroll.program_eq_nested _ _ _ hp

/-- A rewritten body that passes `uniformCheck` and is unaffected by `preLowerBody`,
`ThreadReturn`, `WarpShuffle`, and `ShuffleElect` starts each thread at the rewritten code. -/
theorem rewrittenLaunchAt_start {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {allocs : Option (List Allocation)}
    {code : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : uniformCheck code = .ok ()) (hr : ThreadReturn.hasReturn code = Bool.false)
    (hw : (WarpShuffle.rewrite code).2 = 0)
    (he : ShuffleElect.hasElectL code = Bool.false)
    (hpre : preLowerBody (entry allocs a) code = .ok code) :
    (rewrittenLaunchAt plan env σ threads outer body signals floats).start a.threadAgent =
      some ((entry allocs a).initialCursor σ code signals floats) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← entry_agent allocs a,
    threadLaunchAt_start_pre (withAllocs_entry h) (by rw [ThreadReturn.uniformCheck_of_not_hasReturn hr]; exact hu),
    generatedStart_none hpre hr hw he]

/-- UNSIGNED (#2804 P3 / P4 / P5(3A)). A rewritten body passing `ThreadReturn.uniformCheck` starts
each participating thread at `Nested.generatedStart` (`ScalarRewrite` + `VectorizedDesugar` +
`ShuffleElect.generatedStartAt 0`). -/
theorem rewrittenLaunchAt_start_pre {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {allocs : Option (List Allocation)}
    {code : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : ThreadReturn.uniformCheck code = .ok ()) :
    (rewrittenLaunchAt plan env σ threads outer body signals floats).start a.threadAgent =
      some (generatedStart (entry allocs a) σ code signals floats) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← entry_agent allocs a]
  exact threadLaunchAt_start_pre (withAllocs_entry h) hu

/-- UNSIGNED (#2804 P4). A rewritten body unaffected by `preLowerBody` passing
`ThreadReturn.uniformCheck` starts each participating thread at `ShuffleElect.generatedStartAt 0`,
which runs `WarpShuffle.generatedStart` (including DL-159 `WarpShuffle.check` on the unlowered
body) before lowering `T.shuffle_elect`. -/
theorem rewrittenLaunchAt_start_elect {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : ThreadReturn.uniformCheck code = .ok ())
    (hpre : preLowerBody (entry allocs a) code = .ok code) :
    (rewrittenLaunchAt plan env σ threads outer body signals floats).start a.threadAgent =
      some (ShuffleElect.generatedStartAt 0 (entry allocs a) σ code signals floats) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← entry_agent allocs a]
  exact threadLaunchAt_start_elect (withAllocs_entry h) hu hpre

/-- A body the Scoped rewrite refuses starts no participant. -/
theorem rewrittenLaunchAt_refused {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {outer : List Name} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats} {e : String}
    (hb : launchBody outer body = .error e) (actor : Agent) :
    (rewrittenLaunchAt plan env σ threads outer body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  simp only [rewrittenLaunchAt, hb]

/-- Footprint soundness of the launch at scoped cursors, for every actor. -/
theorem rewrittenLaunchAt_footprints {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : launchBody outer body = .ok (allocs, code)) (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAt plan env σ threads outer body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [rewrittenLaunchAt, hb]
  refine threadLaunchAt_footprints actor pc fun a' q ha' hq => ?_
  cases allocs with
  | none => exact hs a' q ha' hq
  | some l =>
    simp only [withAllocs, Option.map_eq_some_iff] at ha'
    obtain ⟨a, ha, rfl⟩ := ha'
    exact hs a q ha hq

end Nested

namespace ShuffleElect

/-- `Nested.rewrittenLaunchAt` parameterized by the elected lane `ℓ` (DL-152, DL-159).
`ThreadReturn.uniformCheck` and `WarpShuffle.generatedStart` (including `WarpShuffle.check`) run
on the unlowered source body before `lowerL`, so a CTA collective or a warp exchange inside a
`T.shuffle_elect` branch is refused. Note that `WarpShuffle.generatedStart` runs its literal-lane
`WarpShuffle.check` at `ℓ = 0`, so for `ℓ ≠ 0` the literal-lane check evaluates at `0` while
`lowerL` lowers `T.shuffle_elect` at `ℓ`. On bodies unaffected by `Nested.preLowerBody`, `ℓ = 0`
agrees with `Nested.rewrittenLaunchAt`. -/
noncomputable def rewrittenLaunchAt (ℓ : Nat) (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  match Nested.launchBody outer body with
  | .ok (allocs, code) =>
    let base := Nested.threadLaunchAt plan env σ (Nested.withAllocs allocs threads) code signals floats
    { base with
      start := fun actor => match ThreadReturn.uniformCheck code with
        | .error e => (threads actor).map fun _ => .error e
        | .ok () => (Nested.withAllocs allocs threads actor).map fun a =>
            if actor = a.threadAgent then generatedStartAt ℓ a σ code signals floats
            else .error "TileScale thread identity mismatch" }
  | .error e =>
    { Nested.threadLaunchAt plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

theorem rewrittenLaunchAt_program {ℓ : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a) :
    (rewrittenLaunchAt ℓ plan env σ threads outer body signals floats).program a.threadAgent =
      Unroll.program (Nested.entry allocs a).worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) := by
  simp only [rewrittenLaunchAt, hb]
  rw [← Nested.entry_agent allocs a, Nested.threadLaunchAt_program (Nested.withAllocs_entry h)]
  cases allocs <;> rfl

theorem rewrittenLaunchAt_start {ℓ : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : ThreadReturn.uniformCheck code = .ok ()) :
    (rewrittenLaunchAt ℓ plan env σ threads outer body signals floats).start a.threadAgent =
      some (generatedStartAt ℓ (Nested.entry allocs a) σ code signals floats) := by
  simp only [rewrittenLaunchAt, hb, hu]
  rw [← Nested.entry_agent allocs a, Nested.withAllocs_entry h]
  simp

theorem rewrittenLaunchAt_refused_elect {ℓ : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    {p : Cursor} {e : String}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : ThreadReturn.uniformCheck code = .ok ())
    (hw : WarpShuffle.generatedStart (Nested.entry allocs a) σ code signals floats = .ok p)
    (he : hasElectL code = Bool.true)
    (hl : lowerL ℓ (Nested.entry allocs a).threads (Nested.entry allocs a).linearThreadIdx p.todo = .error e) :
    (rewrittenLaunchAt ℓ plan env σ threads outer body signals floats).start a.threadAgent =
      some (.error e) := by
  rw [rewrittenLaunchAt_start hb h hu, generatedStartAt_refused_elect hw he hl]

theorem rewrittenLaunchAt_footprints {ℓ : Nat} {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : Nested.launchBody outer body = .ok (allocs, code)) (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAt ℓ plan env σ threads outer body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [rewrittenLaunchAt, hb]
  refine Nested.threadLaunchAt_footprints actor pc fun a' q ha' hq => ?_
  cases allocs with
  | none => exact hs a' q ha' hq
  | some l =>
    simp only [Nested.withAllocs, Option.map_eq_some_iff] at ha'
    obtain ⟨a, ha, rfl⟩ := ha'
    exact hs a q ha hq

end ShuffleElect

end VeriTile.TileLang.Scale
