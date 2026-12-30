import VeriTile.TileLang.Scale.ThreadReturnLaunch
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596, DL-154). Witnesses and negative controls for `F11` `T.thread_return()`
composition into `Nested.rewrittenLaunchAt` (`ThreadReturn.rewrittenLaunchAtWithReturn`) and
`Unroll.threadLaunchLib` / `Unroll.threadLaunch` (`ThreadReturn.unrollThreadLaunchLibWithReturn`,
`ThreadReturn.unrollThreadLaunchWithReturn`):

1. **Positive witness — early-return branch through `rewrittenLaunchAtWithReturn` with hoisted
   store (`MemCut.hoistStoresDeep`) and `plan0`:** `if tx == 0: T.thread_return(); T.st(dst[tx], src[tx])`.
   `tx = 0` finishes without executing the trailing store, while `tx = 1` reads `src[1] = 99` and
   emits the plain store of `99` to `dst[1]`.
2. **Positive witness — early-return branch with trailing `T.serial(0, 2)` loop through
   `unrollThreadLaunchLibWithReturn`:** `if tx == 0: T.thread_return(); for i in T.serial(0, 2): T.st(dst[i], 7)`.
   `tx = 0` finishes without executing the trailing loop, while `tx = 1` steps both iterations
   (`dst[0] := 7`, `dst[1] := 7`) and then finishes.
3. **Positive witness — return-free programs:** exact equality of `rewrittenLaunchAtWithReturn`,
   `unrollThreadLaunchLibWithReturn`, and `unrollThreadLaunchWithReturn` with
   `Nested.rewrittenLaunchAt`, `Unroll.threadLaunchLib`, and `Unroll.threadLaunch`.
4. **Positive witness — dead-tail elimination & hoisting:** statements after an unconditional
   `T.thread_return()` (including a store and CTA barrier) are dropped before hoisting and
   uniformity checking.
5. **Positive witness — concrete soundness (`FootprintSound`) and `program_frame`:**
   instantiations for both `rewrittenLaunchAtWithReturn` and `unrollThreadLaunchLibWithReturn`.
6. **Negative controls (5):**
   - `T.thread_return()` inside a `T.serial` loop refused with `ThreadReturn.loopRefusal` on both
     `rewrittenLaunchAtWithReturn` and `unrollThreadLaunchLibWithReturn` (and `unrollThreadLaunchWithReturn`);
   - `T.thread_return()` inside a `while` loop refused with `ThreadReturn.loopRefusal`;
   - `T.thread_return()` inside a `.role` body refused with `ThreadReturn.loopRefusal`;
   - divergent `T.sync_threads()` after a thread-dependent early return refused with
     `Nested.divergentRefusal` by `Nested.uniformCheck` after `elim` on both launches;
   - `T.thread_return()` inside a loop nested under a branch refused with `ThreadReturn.loopRefusal`. -/

namespace TileScaleThreadReturnLaunchTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

/-! ## Shared test fixture -/

private def ret : Statement := .invoke `T.thread_return []
private def sync : Statement := .invoke `T.sync_threads []
private def tid : Statement := .assign (.variable `tx) (.call `T.get_thread_binding [])
private def txEq0 : Value := .binary .eq (.ident `tx) (.integer 0)

private def dstAddr (i : Nat) : Addr := ⟨.global 0, ⟨"dst"⟩, i⟩
private def srcAddr (i : Nat) : Addr := ⟨.global 0, ⟨"src"⟩, i⟩

private def denseView (shape : List Nat) (region : String) : Expr.Region :=
  { base := ⟨.global 0, ⟨region⟩, 0⟩, axes := Expr.denseAxes shape, dtype := .int }

private def trTensors : List (Name × Expr.Scalar) :=
  [(`dst, .region (denseView [2] "dst")),
   (`src, .region (denseView [2] "src"))]

private def trArgs (tx : Nat) : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := ⟨0, [0]⟩
  grid := [1]
  binders := [`bx]
  threads := [2, 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := trTensors
  allocs := []
  support := Ops.supportConservative

private def trAgent (tx : Nat) : Agent := .thread ⟨0, [0]⟩ 0 tx

private def trThreads : Agent → Option ScaleArgs
  | .thread ⟨0, [0]⟩ 0 tx => if tx < 2 then some (trArgs tx) else none
  | _ => none

private def plan0 : Ops.FillPlan := fun _ => (0, 0, 0)

private noncomputable def trLib (a : ScaleArgs) : Ops.Library :=
  Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan0

private def σ0 : DistState :=
  ⟨1,
   fun p =>
     if p == srcAddr 1 then VeriTile.Triton.MemCell.of .int (99 : Int)
     else if p == srcAddr 0 then VeriTile.Triton.MemCell.of .int (42 : Int)
     else VeriTile.Triton.MemCell.of .int (0 : Int),
   (DistState.single default).context⟩

private def trFrame (σ : DistState) : Expr.Frame :=
  ⟨σ, [(`bx, .integer 0)] ++ trTensors, trTensors.map Prod.fst ++ [`bx], none⟩

private theorem trArgs_agent (tx : Nat) (htx : tx < 2) :
    (trArgs tx).threadAgent = trAgent tx := by
  have hw : tx / 32 = 0 := by omega
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, warpSize, trArgs,
    trAgent, hw]

private theorem trThreads_eq (tx : Nat) (htx : tx < 2) :
    trThreads (trArgs tx).threadAgent = some (trArgs tx) := by
  rw [trArgs_agent tx htx]
  simp [trThreads, trAgent, htx]

private theorem trArgs_toExecFrame (tx : Nat) (htx : tx < 2) (σ : DistState)
    (hσ : σ.numRanks = 1) :
    (trArgs tx).toExecFrame σ none = .ok (trFrame σ) := by
  have hv : (trArgs tx).valid = Bool.true := by
    interval_cases tx <;> decide +kernel
  unfold ScaleArgs.toExecFrame
  rw [hv]
  simp [trArgs, trFrame, hσ]

private theorem trFrame_scoped (tx : Nat) (htx : tx < 2) (σ : DistState) :
    Expr.Scoped (trArgs tx).threadAgent (trFrame σ).names := by
  intro n r hmem
  simp only [trFrame, trTensors, List.cons_append, List.nil_append, List.mem_cons,
    List.not_mem_nil, or_false] at hmem
  rcases hmem with h | h | h
  · cases h
  · cases h
    rw [trArgs_agent tx htx]
    rfl
  · cases h
    rw [trArgs_agent tx htx]
    rfl

/-! ## 1. Positive witness: early-return branch through `rewrittenLaunchAtWithReturn` (hoisted `T.st`) -/

/-- Trailing memory-reading store `T.st(dst[tx], src[tx])` hoisted by `MemCut.hoistStoresDeep`. -/
private def stTrailing : Statement :=
  .invoke `T.st [.pos (.index `dst [.atIndex (.ident `tx)]),
    .pos (.index `src [.atIndex (.ident `tx)])]

private def stHoistedArm : List Statement :=
  [.assign (.variable MemCut.valueName) (.index `src [.atIndex (.ident `tx)]),
   .invoke `T.st [.pos (.index `dst [.atIndex (.ident `tx)]),
     .pos (.ident MemCut.valueName)]]

/-- Source body: `tx = T.get_thread_binding(); if tx == 0: T.thread_return(); T.st(dst[tx], src[tx])`. -/
private def bodyStore : List Statement :=
  [tid, .branch txEq0 [ret] [], stTrailing]

private def bodyStoreElim : List Statement :=
  [tid, .branch txEq0 [] [stTrailing]]

private def bodyStoreCode : List Statement :=
  [tid, .branch txEq0 [] stHoistedArm]

private def cursorStore (tx : Nat) (σ : DistState) : Cursor :=
  Cursor.start (trFrame σ)
    [.assign (.variable `tx) (.integer tx), .branch txEq0 [] stHoistedArm] []

/-- `ThreadReturn.elim` moves `T.st(dst[tx], src[tx])` solely into the `else` arm. -/
theorem bodyStore_elim : ThreadReturn.elim bodyStore [] = .ok bodyStoreElim := by
  unfold bodyStore bodyStoreElim ret
  rw [ThreadReturn.elim.eq_def]
  simp only [ThreadReturn.isReturn, ThreadReturn.hasReturn, Macro.anyNestedList, Macro.anyNested,
    tid, Bool.or_false, Bool.false_eq_true, ↓reduceIte]
  rw [ThreadReturn.elim_branch_early_return txEq0 [] (tail := [stTrailing]) (by decide +kernel)]
  rfl

/-- `launchBodyWithReturn` eliminates the return and then hoists `T.st` inside the `else` arm. -/
theorem bodyStore_launchBody :
    ThreadReturn.launchBodyWithReturn [] bodyStore = .ok (none, bodyStoreCode) := by
  rw [ThreadReturn.launchBodyWithReturn_eq bodyStore_elim]
  rfl

private theorem bodyStore_initialCursor (tx : Nat) (htx : tx < 2) (σ : DistState)
    (hσ : σ.numRanks = 1) :
    (trArgs tx).initialCursor σ bodyStoreCode [] none = .ok (cursorStore tx σ) := by
  interval_cases tx
  · unfold ScaleArgs.initialCursor
    rw [trArgs_toExecFrame 0 (by decide) σ hσ]
    rfl'
  · unfold ScaleArgs.initialCursor
    rw [trArgs_toExecFrame 1 (by decide) σ hσ]
    rfl'

/-- Both `tx = 0` and `tx = 1` start cleanly under `rewrittenLaunchAtWithReturn` on the
return-eliminated, hoisted body. -/
theorem bodyStore_rewrittenLaunch_start (env : Launch Unit) (σ : DistState)
    (hσ : σ.numRanks = 1) (tx : Nat) (htx : tx < 2) :
    (ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ trThreads [] bodyStore []).start
        (trAgent tx) =
      some (.ok (cursorStore tx σ)) := by
  rw [← trArgs_agent tx htx]
  rw [ThreadReturn.rewrittenLaunchAtWithReturn_start bodyStore_launchBody (trThreads_eq tx htx)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (Nested.preLowerBody_id_of_empty _ (by decide +kernel) (by decide +kernel) (by decide +kernel))]
  simp only [Nested.entry, bodyStore_initialCursor tx htx σ hσ]

/-- **Positive witness (1a):** `tx = 0` takes the early-return branch and finishes without
executing the trailing hoisted store. -/
theorem bodyStore_tx0_finishes (env : Launch Unit) :
    ((ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ0 trThreads [] bodyStore []).program
        (trAgent 0)).next (.ok (cursorStore 0 σ0)) σ0 = .finish := by
  rw [← trArgs_agent 0 (by decide),
    ThreadReturn.rewrittenLaunchAtWithReturn_program bodyStore_launchBody (trThreads_eq 0 (by decide))]
  rfl'

/-- **Positive witness (1b):** `tx = 1` bypasses the early return, runs the hoisted read
`#st_value = src[1]` (`99`), and emits the plain store of `99` to `dst[1]`. -/
theorem bodyStore_tx1_emits_store (env : Launch Unit) :
    (match ((ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ0 trThreads [] bodyStore []).program
        (trAgent 1)).next (.ok (cursorStore 1 σ0)) σ0 with
      | .emitGroup ⟨a, e, v⟩ [] k =>
        some (a, e, v, (k [none]).toOption.map (·.todo))
      | _ => none) =
    some (trAgent 1, .access .store (dstAddr 1) .plain,
      .store (VeriTile.Triton.MemCell.of .int (99 : Int)), some []) := by
  rw [← trArgs_agent 1 (by decide),
    ThreadReturn.rewrittenLaunchAtWithReturn_program bodyStore_launchBody (trThreads_eq 1 (by decide))]
  rfl'

/-! ## 2. Positive witness: early-return branch + trailing `T.serial` loop through `unrollThreadLaunchLibWithReturn` -/

private def stLoopBody : Statement :=
  .invoke `T.st [.pos (.index `dst [.atIndex (.ident `i)]), .pos (.integer 7)]

private def trailingSerialLoop : Statement :=
  .loop [`i] `T.serial [.pos (.integer 0), .pos (.integer 2)] [stLoopBody]

/-- Source body: `tx = T.get_thread_binding(); if tx == 0: T.thread_return(); for i in T.serial(0, 2): T.st(dst[i], 7)`. -/
private def bodyLoop : List Statement :=
  [tid, .branch txEq0 [ret] [], trailingSerialLoop]

private def bodyLoopElim : List Statement :=
  [tid, .branch txEq0 [] [trailingSerialLoop]]

private def cursorLoop (tx : Nat) (σ : DistState) : Cursor :=
  Cursor.start (trFrame σ)
    [.assign (.variable `tx) (.integer tx), .branch txEq0 [] [trailingSerialLoop]] []

/-- `ThreadReturn.elim` places the trailing `T.serial` loop solely inside the `else` arm. -/
theorem bodyLoop_elim : ThreadReturn.elim bodyLoop [] = .ok bodyLoopElim := by
  unfold bodyLoop bodyLoopElim ret
  rw [ThreadReturn.elim.eq_def]
  simp only [ThreadReturn.isReturn, ThreadReturn.hasReturn, Macro.anyNestedList, Macro.anyNested,
    tid, Bool.or_false, Bool.false_eq_true, ↓reduceIte]
  rw [ThreadReturn.elim_branch_early_return txEq0 [] (tail := [trailingSerialLoop]) (by decide +kernel)]
  rfl

private theorem bodyLoop_initialCursor (tx : Nat) (htx : tx < 2) (σ : DistState)
    (hσ : σ.numRanks = 1) :
    (trArgs tx).initialCursor σ bodyLoopElim [] none = .ok (cursorLoop tx σ) := by
  interval_cases tx
  · unfold ScaleArgs.initialCursor
    rw [trArgs_toExecFrame 0 (by decide) σ hσ]
    rfl'
  · unfold ScaleArgs.initialCursor
    rw [trArgs_toExecFrame 1 (by decide) σ hσ]
    rfl'

/-- Both `tx = 0` and `tx = 1` start cleanly under `unrollThreadLaunchLibWithReturn`. -/
theorem bodyLoop_unrollLaunchLib_start (env : Launch Unit) (σ : DistState)
    (hσ : σ.numRanks = 1) (tx : Nat) (htx : tx < 2) :
    (ThreadReturn.unrollThreadLaunchLibWithReturn env σ trThreads bodyLoop [] none trLib).start
        (trAgent tx) =
      some (.ok (cursorLoop tx σ)) := by
  rw [← trArgs_agent tx htx]
  rw [ThreadReturn.unrollThreadLaunchLibWithReturn_start bodyLoop_elim (trThreads_eq tx htx)
    (by decide +kernel) (by decide +kernel)]
  simp only [bodyLoop_initialCursor tx htx σ hσ]

/-- **Positive witness (2a):** `tx = 0` takes the early-return branch and finishes without
entering the trailing `T.serial(0, 2)` loop. -/
theorem bodyLoop_tx0_finishes (env : Launch Unit) :
    ((ThreadReturn.unrollThreadLaunchLibWithReturn env σ0 trThreads bodyLoop [] none trLib).program
        (trAgent 0)).next (.ok (cursorLoop 0 σ0)) σ0 = .finish := by
  rw [← trArgs_agent 0 (by decide),
    ThreadReturn.unrollThreadLaunchLibWithReturn_program (trThreads_eq 0 (by decide))]
  rfl'

/-- **Positive witness (2b):** `tx = 1` bypasses the early return and executes both iterations of
the trailing `T.serial(0, 2)` loop (`dst[0] := 7`, then `dst[1] := 7`), finishing afterwards. -/
theorem bodyLoop_tx1_executes_loop (env : Launch Unit) :
    let prog := (ThreadReturn.unrollThreadLaunchLibWithReturn env σ0 trThreads bodyLoop [] none trLib).program
      (trAgent 1)
    (match prog.next (.ok (cursorLoop 1 σ0)) σ0 with
      | .emitGroup ⟨a0, e0, v0⟩ [] k0 =>
        match k0 [none] with
        | .ok c1 =>
          match prog.next (.ok c1) σ0 with
          | .emitGroup ⟨a1, e1, v1⟩ [] k1 =>
            match k1 [none] with
            | .ok c2 => some (a0, e0, v0, a1, e1, v1, prog.next (.ok c2) σ0)
            | .error _ => none
          | _ => none
        | .error _ => none
      | _ => none) =
    some (trAgent 1, .access .store (dstAddr 0) .plain,
        .store (VeriTile.Triton.MemCell.of .int (7 : Int)),
      trAgent 1, .access .store (dstAddr 1) .plain,
        .store (VeriTile.Triton.MemCell.of .int (7 : Int)),
      .finish) := by
  dsimp only
  rw [← trArgs_agent 1 (by decide),
    ThreadReturn.unrollThreadLaunchLibWithReturn_program (trThreads_eq 1 (by decide))]
  rfl'

/-! ## 3. Positive witness: return-free program exact equality -/

private def bodyNoRetStore : List Statement := [tid, stTrailing]
private def bodyNoRetLoop : List Statement := [tid, trailingSerialLoop]

/-- On a return-free body, `rewrittenLaunchAtWithReturn` equals `Nested.rewrittenLaunchAt`. -/
theorem returnFree_rewrittenLaunch_eq (env : Launch Unit) (σ : DistState) :
    ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ trThreads [] bodyNoRetStore [] =
      Nested.rewrittenLaunchAt plan0 env σ trThreads [] bodyNoRetStore [] :=
  ThreadReturn.rewrittenLaunchAtWithReturn_of_not_hasReturn (by decide +kernel)

/-- On a return-free body, `unrollThreadLaunchLibWithReturn` equals `Unroll.threadLaunchLib` and
`unrollThreadLaunchWithReturn` equals `Unroll.threadLaunch`. -/
theorem returnFree_unrollLaunch_eq (env : Launch Unit) (σ : DistState) :
    ThreadReturn.unrollThreadLaunchLibWithReturn env σ trThreads bodyNoRetLoop [] none trLib =
      Unroll.threadLaunchLib env σ trThreads bodyNoRetLoop [] none trLib ∧
    ThreadReturn.unrollThreadLaunchWithReturn env σ trThreads bodyNoRetLoop [] =
      Unroll.threadLaunch env σ trThreads bodyNoRetLoop [] :=
  ⟨ThreadReturn.unrollThreadLaunchLibWithReturn_of_not_hasReturn (by decide +kernel),
   ThreadReturn.unrollThreadLaunchWithReturn_of_not_hasReturn (by decide +kernel)⟩

/-! ## 4. Positive witness: dead-tail dropping before hoisting & uniformity -/

private def bodyDeadTail : List Statement := [tid, ret, stTrailing, sync]

/-- Trailing store and barrier after an unconditional `T.thread_return()` are dropped before
hoisting and uniformity checks. -/
theorem deadTail_dropped_before_hoist :
    ThreadReturn.elim bodyDeadTail [] = .ok [tid] ∧
    ThreadReturn.launchBodyWithReturn [] bodyDeadTail = .ok (none, [tid]) ∧
    ThreadReturn.uniformCheckWithReturn [] bodyDeadTail = .ok () := by
  have he : ThreadReturn.elim bodyDeadTail [] = .ok [tid] :=
    ThreadReturn.elim_early_return_of_not_hasReturn (pre := [tid]) (by decide +kernel) []
      [stTrailing, sync] []
  have hlb : ThreadReturn.launchBodyWithReturn [] bodyDeadTail = .ok (none, [tid]) := by
    rw [ThreadReturn.launchBodyWithReturn_eq he]
    rfl
  refine ⟨he, hlb, ?_⟩
  simp only [ThreadReturn.uniformCheckWithReturn, hlb, bind, Except.bind]
  decide +kernel

/-! ## 5. Positive witness: concrete `FootprintSound` and `program_frame` instantiations -/

/-- Concrete `FootprintSound` for `rewrittenLaunchAtWithReturn` on `bodyStore` at `cursorStore 1 σ0`. -/
theorem bodyStore_rewritten_footprintSound (env : Launch Unit) :
    (((ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ0 trThreads [] bodyStore []).program
        (trAgent 1)).segment (.ok (cursorStore 1 σ0))).FootprintSound := by
  rw [← trArgs_agent 1 (by decide)]
  exact ThreadReturn.rewrittenLaunchAtWithReturn_sound_lib (trThreads_eq 1 (by decide))
    fun p hp => by cases hp; exact trFrame_scoped 1 (by decide) σ0

/-- Concrete `FootprintSound` for `unrollThreadLaunchLibWithReturn` on `bodyLoop` at `cursorLoop 1 σ0`. -/
theorem bodyLoop_unroll_footprintSound (env : Launch Unit) :
    (((ThreadReturn.unrollThreadLaunchLibWithReturn env σ0 trThreads bodyLoop [] none trLib).program
        (trAgent 1)).segment (.ok (cursorLoop 1 σ0))).FootprintSound := by
  rw [← trArgs_agent 1 (by decide)]
  exact ThreadReturn.unrollThreadLaunchLibWithReturn_sound_lib (trThreads_eq 1 (by decide))
    (contractsSoundAt_threadLibraryAt (trArgs 1).worker plan0)
    fun p hp => by cases hp; exact trFrame_scoped 1 (by decide) σ0

/-- Concrete `program_frame` instantiation for `rewrittenLaunchAtWithReturn` on `bodyStore`. -/
theorem bodyStore_rewritten_program_frame (env : Launch Unit) {s τ s' : DistState}
    (hrun : (((ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ0 trThreads [] bodyStore []).program
        (trAgent 1)).segment (.ok (cursorStore 1 σ0))).run s = some s')
    (hag : DistState.AgreesOn
        ((((ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ0 trThreads [] bodyStore []).program
          (trAgent 1)).segment (.ok (cursorStore 1 σ0))).reads s) s τ)
    (hl : DistState.SameLocal (trAgent 1) s τ) :
    (∀ q, q ∉ (((ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ0 trThreads [] bodyStore []).program
        (trAgent 1)).segment (.ok (cursorStore 1 σ0))).writes s → s'.cell q = s.cell q) ∧
    ((ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ0 trThreads [] bodyStore []).program
        (trAgent 1)).next (.ok (cursorStore 1 σ0)) τ =
      ((ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ0 trThreads [] bodyStore []).program
        (trAgent 1)).next (.ok (cursorStore 1 σ0)) s := by
  rw [← trArgs_agent 1 (by decide)] at hrun hag hl ⊢
  have hf := ThreadReturn.rewrittenLaunchAtWithReturn_program_frame bodyStore_launchBody
    (trThreads_eq 1 (by decide)) (trFrame_scoped 1 (by decide) σ0) hrun hag hl
  exact ⟨hf.1, hf.2.2.2.2⟩

/-- Concrete `program_frame` instantiation for `unrollThreadLaunchLibWithReturn` on `bodyLoop`. -/
theorem bodyLoop_unroll_program_frame (env : Launch Unit) {s τ s' : DistState}
    (hrun : (((ThreadReturn.unrollThreadLaunchLibWithReturn env σ0 trThreads bodyLoop [] none trLib).program
        (trAgent 1)).segment (.ok (cursorLoop 1 σ0))).run s = some s')
    (hag : DistState.AgreesOn
        ((((ThreadReturn.unrollThreadLaunchLibWithReturn env σ0 trThreads bodyLoop [] none trLib).program
          (trAgent 1)).segment (.ok (cursorLoop 1 σ0))).reads s) s τ)
    (hl : DistState.SameLocal (trAgent 1) s τ) :
    (∀ q, q ∉ (((ThreadReturn.unrollThreadLaunchLibWithReturn env σ0 trThreads bodyLoop [] none trLib).program
        (trAgent 1)).segment (.ok (cursorLoop 1 σ0))).writes s → s'.cell q = s.cell q) ∧
    ((ThreadReturn.unrollThreadLaunchLibWithReturn env σ0 trThreads bodyLoop [] none trLib).program
        (trAgent 1)).next (.ok (cursorLoop 1 σ0)) τ =
      ((ThreadReturn.unrollThreadLaunchLibWithReturn env σ0 trThreads bodyLoop [] none trLib).program
        (trAgent 1)).next (.ok (cursorLoop 1 σ0)) s := by
  rw [← trArgs_agent 1 (by decide)] at hrun hag hl ⊢
  have hf := ThreadReturn.unrollThreadLaunchLibWithReturn_program_frame
    (trThreads_eq 1 (by decide)) (contractsSoundAt_threadLibraryAt (trArgs 1).worker plan0)
    (trFrame_scoped 1 (by decide) σ0) hrun hag hl
  exact ⟨hf.1, hf.2.2.2.2⟩

/-! ## 6. Negative controls (DL-154 refusal boundaries) -/

private def bodySerialReturn : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 4)] [ret]]

private def bodyWhileReturn : List Statement :=
  [.whileLoop (.binary .lt (.ident `i) (.integer 4)) [ret]]

private def bodyRoleReturn : List Statement :=
  [.role (.integer 0) [ret]]

private def bodyDivergentBarrier : List Statement :=
  [tid, .branch txEq0 [ret] [], sync]

private def bodyBranchLoopReturn : List Statement :=
  [.branch (.binary .eq (.ident `bx) (.integer 0)) bodySerialReturn []]

/-- **Negative control (1):** `T.thread_return()` inside a `T.serial` loop is refused with
`ThreadReturn.loopRefusal` on `rewrittenLaunchAtWithReturn`, `unrollThreadLaunchLibWithReturn`,
and `unrollThreadLaunchWithReturn`. -/
theorem neg_serial_loop_return_refused (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ threads [] bodySerialReturn []).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) ∧
    (ThreadReturn.unrollThreadLaunchLibWithReturn env σ threads bodySerialReturn [] none trLib).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) ∧
    (ThreadReturn.unrollThreadLaunchWithReturn env σ threads bodySerialReturn []).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) := by
  have he : ThreadReturn.elim bodySerialReturn [] = .error ThreadReturn.loopRefusal :=
    ThreadReturn.elim_loop_refused (by decide +kernel)
  exact ⟨ThreadReturn.rewrittenLaunchAtWithReturn_refused he actor,
         ThreadReturn.unrollThreadLaunchLibWithReturn_refused he actor,
         ThreadReturn.unrollThreadLaunchWithReturn_refused he actor⟩

/-- **Negative control (2):** `T.thread_return()` inside a `while` loop is refused with
`ThreadReturn.loopRefusal` on both `rewrittenLaunchAtWithReturn` and
`unrollThreadLaunchLibWithReturn`. -/
theorem neg_while_loop_return_refused (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ threads [] bodyWhileReturn []).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) ∧
    (ThreadReturn.unrollThreadLaunchLibWithReturn env σ threads bodyWhileReturn [] none trLib).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) := by
  have he : ThreadReturn.elim bodyWhileReturn [] = .error ThreadReturn.loopRefusal :=
    ThreadReturn.elim_while_refused (by decide +kernel)
  exact ⟨ThreadReturn.rewrittenLaunchAtWithReturn_refused he actor,
         ThreadReturn.unrollThreadLaunchLibWithReturn_refused he actor⟩

/-- **Negative control (3):** `T.thread_return()` inside a `.role` body is refused with
`ThreadReturn.loopRefusal` on both `rewrittenLaunchAtWithReturn` and
`unrollThreadLaunchLibWithReturn`. -/
theorem neg_role_return_refused (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ threads [] bodyRoleReturn []).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) ∧
    (ThreadReturn.unrollThreadLaunchLibWithReturn env σ threads bodyRoleReturn [] none trLib).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) := by
  have he : ThreadReturn.elim bodyRoleReturn [] = .error ThreadReturn.loopRefusal :=
    ThreadReturn.elim_role_refused (by decide +kernel)
  exact ⟨ThreadReturn.rewrittenLaunchAtWithReturn_refused he actor,
         ThreadReturn.unrollThreadLaunchLibWithReturn_refused he actor⟩

/-- **Negative control (4):** a CTA barrier (`T.sync_threads()`) after a thread-dependent early
return (`if tx == 0: T.thread_return()`) is refused with `Nested.divergentRefusal` by
`Nested.uniformCheck` after `elim`, and refused fail-closed on both `rewrittenLaunchAtWithReturn`
and `unrollThreadLaunchLibWithReturn` (DL-154). -/
theorem neg_divergent_barrier_after_return_refused (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (actor : Agent) :
    Nested.uniformCheck [tid, .branch txEq0 [] [sync]] = .error Nested.divergentRefusal ∧
    (ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ threads [] bodyDivergentBarrier []).start actor =
      (threads actor).map (fun _ => .error Nested.divergentRefusal) ∧
    (ThreadReturn.unrollThreadLaunchLibWithReturn env σ threads bodyDivergentBarrier [] none trLib).start actor =
      (threads actor).map (fun _ => .error Nested.divergentRefusal) := by
  have he : ThreadReturn.elim bodyDivergentBarrier [] = .ok [tid, .branch txEq0 [] [sync]] := by
    unfold bodyDivergentBarrier ret
    rw [ThreadReturn.elim.eq_def]
    simp only [ThreadReturn.isReturn, ThreadReturn.hasReturn, Macro.anyNestedList, Macro.anyNested,
      tid, Bool.or_false, Bool.false_eq_true, ↓reduceIte]
    rw [ThreadReturn.elim_branch_early_return txEq0 [] (tail := [sync]) (by decide +kernel)]
    rfl
  have hnu : Nested.uniformCheck [tid, .branch txEq0 [] [sync]] = .error Nested.divergentRefusal := by
    rfl
  have hu : ThreadReturn.uniformCheck bodyDivergentBarrier = .error Nested.divergentRefusal := by
    rw [ThreadReturn.uniformCheck_of_elim he, hnu]
  have huc : ThreadReturn.uniformCheckWithReturn [] bodyDivergentBarrier =
      .error Nested.divergentRefusal := by
    have hlb : ThreadReturn.launchBodyWithReturn [] bodyDivergentBarrier =
        .ok (none, [tid, .branch txEq0 [] [sync]]) := by
      rw [ThreadReturn.launchBodyWithReturn_eq he]
      rfl
    simp only [ThreadReturn.uniformCheckWithReturn, hlb, bind, Except.bind]
    rw [ThreadReturn.uniformCheck_of_not_hasReturn (ThreadReturn.elim_nil_hasReturn_false he), hnu]
  exact ⟨hnu,
         ThreadReturn.rewrittenLaunchAtWithReturn_refused_uniform huc actor,
         ThreadReturn.unrollThreadLaunchLibWithReturn_refused_uniform hu actor⟩

/-- **Negative control (5):** `T.thread_return()` inside a loop nested under a branch arm is
still refused with `ThreadReturn.loopRefusal` on both launches. -/
theorem neg_branch_nested_loop_return_refused (env : Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (ThreadReturn.rewrittenLaunchAtWithReturn plan0 env σ threads [] bodyBranchLoopReturn []).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) ∧
    (ThreadReturn.unrollThreadLaunchLibWithReturn env σ threads bodyBranchLoopReturn [] none trLib).start actor =
      (threads actor).map (fun _ => .error ThreadReturn.loopRefusal) := by
  have he : ThreadReturn.elim bodyBranchLoopReturn [] = .error ThreadReturn.loopRefusal := by
    unfold bodyBranchLoopReturn bodySerialReturn
    rw [ThreadReturn.elim_branch (by decide +kernel)]
    rw [ThreadReturn.elim_nil]
    simp only [bind, Except.bind]
    rw [ThreadReturn.elim_loop_refused (by decide +kernel)]
  exact ⟨ThreadReturn.rewrittenLaunchAtWithReturn_refused he actor,
         ThreadReturn.unrollThreadLaunchLibWithReturn_refused he actor⟩

/-! ## 7. Axiom cleanliness & trust-assumption audits -/

#axiomsClean ThreadReturn.hasReturn_append
#axiomsClean ThreadReturn.elim_hasReturn_false
#axiomsClean ThreadReturn.elim_nil_hasReturn_false
#axiomsClean ThreadReturn.elim_idempotent
#axiomsClean ThreadReturn.elim_early_return_drops_tail
#axiomsClean ThreadReturn.elim_early_return_of_not_hasReturn
#axiomsClean ThreadReturn.elim_branch_early_return
#axiomsClean ThreadReturn.elim_branch_else_early_return
#axiomsClean ThreadReturn.elim_loop_refused
#axiomsClean ThreadReturn.elim_while_refused
#axiomsClean ThreadReturn.elim_role_refused
#axiomsClean ThreadReturn.uniformCheck_of_elim
#axiomsClean ThreadReturn.uniformCheck_of_elim_error
#axiomsClean ThreadReturn.hasReturn_hoists
#axiomsClean ThreadReturn.elim_hoists_hasReturn_false
#axiomsClean ThreadReturn.elim_hoists_uniformCheck
#axiomsClean ThreadReturn.launchBodyWithReturn_of_not_hasReturn
#axiomsClean ThreadReturn.launchBodyWithReturn_eq
#axiomsClean ThreadReturn.launchBodyWithReturn_refused
#axiomsClean ThreadReturn.launchBodyWithReturn_ok
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_of_not_hasReturn
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_eq
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_of_preserved
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_program
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_start_pre
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_start
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_refused
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_refused_launchBody
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_refused_uniform
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_footprints
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_sound_lib
#axiomsClean ThreadReturn.rewrittenLaunchAtWithReturn_program_frame
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_of_not_hasReturn
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_eq
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_program
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_start_warp
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_start
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_refused
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_refused_uniform
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_footprints
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_sound_lib
#axiomsClean ThreadReturn.unrollThreadLaunchLibWithReturn_program_frame
#axiomsClean ThreadReturn.unrollThreadLaunchWithReturn_of_not_hasReturn
#axiomsClean ThreadReturn.unrollThreadLaunchWithReturn_eq
#axiomsClean ThreadReturn.unrollThreadLaunchWithReturn_program
#axiomsClean ThreadReturn.unrollThreadLaunchWithReturn_refused
#axiomsClean ThreadReturn.unrollThreadLaunchWithReturn_refused_uniform
#axiomsClean ThreadReturn.unrollThreadLaunchWithReturn_sound
#axiomsClean ThreadReturn.unrollThreadLaunchWithReturn_program_frame

#axiomsClean TileScaleThreadReturnLaunchTests.bodyStore_elim
#axiomsClean TileScaleThreadReturnLaunchTests.bodyStore_launchBody
#axiomsClean TileScaleThreadReturnLaunchTests.bodyStore_rewrittenLaunch_start
#axiomsClean TileScaleThreadReturnLaunchTests.bodyStore_tx0_finishes
#axiomsClean TileScaleThreadReturnLaunchTests.bodyStore_tx1_emits_store
#axiomsClean TileScaleThreadReturnLaunchTests.bodyLoop_elim
#axiomsClean TileScaleThreadReturnLaunchTests.bodyLoop_unrollLaunchLib_start
#axiomsClean TileScaleThreadReturnLaunchTests.bodyLoop_tx0_finishes
#axiomsClean TileScaleThreadReturnLaunchTests.bodyLoop_tx1_executes_loop
#axiomsClean TileScaleThreadReturnLaunchTests.returnFree_rewrittenLaunch_eq
#axiomsClean TileScaleThreadReturnLaunchTests.returnFree_unrollLaunch_eq
#axiomsClean TileScaleThreadReturnLaunchTests.deadTail_dropped_before_hoist
#axiomsClean TileScaleThreadReturnLaunchTests.bodyStore_rewritten_footprintSound
#axiomsClean TileScaleThreadReturnLaunchTests.bodyLoop_unroll_footprintSound
#axiomsClean TileScaleThreadReturnLaunchTests.bodyStore_rewritten_program_frame
#axiomsClean TileScaleThreadReturnLaunchTests.bodyLoop_unroll_program_frame
#axiomsClean TileScaleThreadReturnLaunchTests.neg_serial_loop_return_refused
#axiomsClean TileScaleThreadReturnLaunchTests.neg_while_loop_return_refused
#axiomsClean TileScaleThreadReturnLaunchTests.neg_role_return_refused
#axiomsClean TileScaleThreadReturnLaunchTests.neg_divergent_barrier_after_return_refused
#axiomsClean TileScaleThreadReturnLaunchTests.neg_branch_nested_loop_return_refused

/--
info: Trust assumptions used by ThreadReturn.rewrittenLaunchAtWithReturn_of_not_hasReturn:
  none
-/
#guard_msgs in #print_trust_assumptions ThreadReturn.rewrittenLaunchAtWithReturn_of_not_hasReturn

/--
info: Trust assumptions used by ThreadReturn.rewrittenLaunchAtWithReturn_program_frame:
  none
-/
#guard_msgs in #print_trust_assumptions ThreadReturn.rewrittenLaunchAtWithReturn_program_frame

/--
info: Trust assumptions used by ThreadReturn.unrollThreadLaunchLibWithReturn_of_not_hasReturn:
  none
-/
#guard_msgs in #print_trust_assumptions ThreadReturn.unrollThreadLaunchLibWithReturn_of_not_hasReturn

/--
info: Trust assumptions used by ThreadReturn.unrollThreadLaunchLibWithReturn_program_frame:
  none
-/
#guard_msgs in #print_trust_assumptions ThreadReturn.unrollThreadLaunchLibWithReturn_program_frame

/--
info: Trust assumptions used by bodyStore_tx0_finishes:
  none
-/
#guard_msgs in #print_trust_assumptions bodyStore_tx0_finishes

/--
info: Trust assumptions used by bodyStore_tx1_emits_store:
  none
-/
#guard_msgs in #print_trust_assumptions bodyStore_tx1_emits_store

/--
info: Trust assumptions used by bodyLoop_tx0_finishes:
  none
-/
#guard_msgs in #print_trust_assumptions bodyLoop_tx0_finishes

/--
info: Trust assumptions used by bodyLoop_tx1_executes_loop:
  none
-/
#guard_msgs in #print_trust_assumptions bodyLoop_tx1_executes_loop

/--
info: Trust assumptions used by neg_divergent_barrier_after_return_refused:
  none
-/
#guard_msgs in #print_trust_assumptions neg_divergent_barrier_after_return_refused

end TileScaleThreadReturnLaunchTests
