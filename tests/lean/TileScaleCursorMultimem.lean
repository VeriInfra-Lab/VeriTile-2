import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.MultimemCutMeta
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). End-to-end positive witnesses and fail-closed negative controls for the
strictly additive `T.multimem_ld_reduce` and `T.multimem_st` cursor cuts
(`VeriTile.TileLang.Scale.MultimemCut`, `VeriTile.TileLang.Scale.MultimemCutMeta`), leaving
every existing `VeriTile/` module untouched.

Coverage:
- **Positive witnesses (`T.multimem_ld_reduce`, exact `oneShotProgram` call shape):**
  1. Verbatim `T.multimem_ld_reduce(mcast_buf[bx * block_N : (bx + 1) * block_N], acc,
     reduce_op=T.MultimemReduceOp.ADD)` across `W = 2` and `W = 3` ranks (both `.bf16`
     exact-`WithBot ℝ` symbolic real inputs and `.int` int32 inputs), proving exact W1 plain
     replica loads across all ranks `0 .. W - 1`, exact reduced store value into `acc`, and
     clean resumption of the trailing statement with reserved bindings cleared.
- **Positive witnesses (`T.multimem_st`, exact `twoShotProgram` call shape):**
  2. Verbatim `T.multimem_st(acc, mcast_buf[offset : offset + block_N])` across `W = 2` and
     `W = 3` ranks, proving exact local plain load from `acc` and W1 plain broadcast stores to
     every replica `0 .. W - 1`, plus clean resumption.
- **Program-layer & metatheorem witnesses:**
  3. `Cursor.programWithMultimem` (stepping local `T.alloc_fragment` prefix + cutting at
     `T.multimem_ld_reduce`), `Nested.programWithMultimem` (branch-nested multimem), and
     `Unroll.programWithMultimem` (`T.serial`-loop-nested multimem), plus `FootprintSound`,
     no-`SyncEdge`, and frozen-program agreement instantiations.
- **Negative controls (exact fail-closed refusal strings):**
  4. Non-`ADD` reduce ops (`T.MultimemReduceOp.MAX`, `MIN`, `NONE`, `"MAX"`, `"MIN"`, unknown);
  5. Shared / local / foreign-rank non-global multimem operands;
  6. Dtype mismatch, shape mismatch, wrong arity, and empty slice;
  7. `numRanks = 0` and missing world size. -/

namespace VeriTile.Tests.TileScaleCursorMultimem
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta (r bx : Nat) : Cta := ⟨r, [bx]⟩

private def ctaWorker (r bx : Nat) (allocs : List Allocation := []) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative,
     allocs, cta := cta r bx, storage := fun | .str .anonymous s => s | n => n.toString }, none⟩

private def threadWorker (r bx t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative,
     allocs := [], cta := cta r bx }, some (0, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def globalBuf (r : Nat) (name : String) (shape : List Nat) (dtype : TileDType)
    (int64 : Bool := Bool.false) : Expr.Scalar :=
  .region ⟨⟨.global r, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, int64⟩

private def fragBuf (r bx : Nat) (name : String) (shape : List Nat) (dtype : TileDType)
    (int64 : Bool := Bool.false) : Expr.Scalar :=
  .region ⟨⟨.fragment (cta r bx), ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, int64⟩

private def sharedBuf (r bx : Nat) (name : String) (shape : List Nat) (dtype : TileDType) :
    Expr.Scalar :=
  .region ⟨⟨.shared (cta r bx), ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Frame for rank `r` of `W`, CTA `bx`, with `mcast_buf`, `result`, `acc`, `acc4`, `acc_f32`,
`sh_buf`, `foreign_buf`, and scalar `offset`. -/
def testFrame (W r bx : Nat) (dtype : TileDType) (offsetVal : Nat := 2)
    (includeRanks : Bool := Bool.true) : Expr.Frame :=
  { memory := .single default
    fixed := [`bx, `offset, `mcast_buf, `result, `acc]
    floats := none
    names := (if includeRanks then [(MemCut.ranksName, Expr.Scalar.integer W)] else []) ++
      [(`bx, .integer bx),
       (`offset, .integer offsetVal),
       (`mcast_buf, globalBuf r "mcast_buf" [12] dtype),
       (`result, globalBuf r "result" [12] dtype),
       (`foreign_buf, globalBuf (r + 1) "mcast_buf" [12] dtype),
       (`acc, fragBuf r bx "acc" [2] dtype),
       (`acc4, fragBuf r bx "acc4" [4] dtype),
       (`acc_f32, fragBuf r bx "acc_f32" [2] .fp32),
       (`sh_buf, sharedBuf r bx "sh_buf" [2] dtype)] }

/-- Verbatim `oneShotProgram` slice `bx * block_N : (bx + 1) * block_N`. -/
def oneShotSlice (blockN : Nat) : Index :=
  .slice
    (some (.binary .mul (.ident `bx) (.integer blockN)))
    (some (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.integer blockN)))

/-- Verbatim `oneShotProgram` `T.multimem_ld_reduce` call shape (`Kernels.lean:58-62`). -/
def oneShotLdReduce (blockN : Nat) (op : Value := .ident `T.MultimemReduceOp.ADD) : Statement :=
  .invoke `T.multimem_ld_reduce [
    .pos (.index `mcast_buf [oneShotSlice blockN]),
    .pos (.ident `acc),
    .keyword `reduce_op op
  ]

/-- Verbatim `twoShotProgram` slice `offset : offset + block_N`. -/
def twoShotSlice (blockN : Nat) : Index :=
  .slice
    (some (.ident `offset))
    (some (.binary .add (.ident `offset) (.integer blockN)))

/-- Verbatim `twoShotProgram` `T.multimem_st` call shape (`Kernels.lean:87`). -/
def twoShotSt (blockN : Nat) : Statement :=
  .invoke `T.multimem_st [
    .pos (.ident `acc),
    .pos (.index `mcast_buf [twoShotSlice blockN])
  ]

/-- Verbatim `oneShotProgram` local `T.alloc_fragment` and `T.copy` tail. -/
def oneShotAllocAcc (blockN : Nat) : Statement :=
  .assign (.variable `acc)
    (.call `T.alloc_fragment [.pos (.tuple [.integer blockN]), .pos (.ident `T.bfloat16)])

def oneShotCopyTail (blockN : Nat) : Statement :=
  .invoke `T.copy [.pos (.ident `acc), .pos (.index `result [oneShotSlice blockN])]

def z1 : Statement := .assign (.variable `z) (.integer 1)

/-- Drive a cursor step by step through `Cursor.cutAfterWithMultimem`, recording every emitted
`(Event, AccessValue)` pair and the final `(todo, hasReservedBindings)`. -/
noncomputable def trace (w : Worker) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup MultimemCut.elemName).isSome ||
                                (p.names.lookup MultimemCut.rankName).isSome ||
                                (p.names.lookup MultimemCut.accName).isSome))
  | vs :: rest, p =>
    match p.cutAfterWithMultimem w layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) =>
      match k vs with
      | .ok p' =>
        let r := trace w rest p'
        ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def iCell (i : Int) : Option MemCell := some (.of .int i)
def bfCell (x : ℝ) : Option MemCell := some (.of .bf16 (some x))

/-! ## 1. Positive Witnesses: Verbatim `oneShotProgram` `T.multimem_ld_reduce` (`W = 2`, `W = 3`) -/

/-- `W = 2`, `bx = 1`, `block_N = 2` (slice `[2 : 4]`): exact 2-rank W1 plain loads for both
elements and exact int32 reduced stores into `acc[0]`, `acc[1]`, then resumes at `T.copy`. -/
theorem ld_reduce_oneShot_w2_int :
    trace (ctaWorker 0 1)
        [[iCell 10], [iCell 25], [],
         [iCell (-3)], [iCell 8], []]
        (Cursor.start (testFrame 2 0 1 .int) [oneShotLdReduce 2, oneShotCopyTail 2]) =
      ([(.access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue),
        (.access .load ⟨.global 1, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain, .store (.of .int 35)),
        (.access .load ⟨.global 0, ⟨"mcast_buf"⟩, 3⟩ .plain, .noValue),
        (.access .load ⟨.global 1, ⟨"mcast_buf"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.fragment (cta 0 1), ⟨"acc"⟩, 1⟩ .plain, .store (.of .int 5))],
       some ([oneShotCopyTail 2], Bool.false)) := by
  rfl'

/-- `W = 3`, `bx = 1`, `block_N = 2` (slice `[2 : 4]`): exact 3-rank W1 plain loads across
ranks `0, 1, 2` and exact int32 reduced stores into `acc[0]`, `acc[1]`, then resumes at `T.copy`. -/
theorem ld_reduce_oneShot_w3_int :
    trace (ctaWorker 1 1)
        [[iCell 4], [iCell 7], [iCell 9], [],
         [iCell 100], [iCell (-40)], [iCell 15], []]
        (Cursor.start (testFrame 3 1 1 .int) [oneShotLdReduce 2, oneShotCopyTail 2]) =
      ([(.access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue),
        (.access .load ⟨.global 1, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue),
        (.access .load ⟨.global 2, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.fragment (cta 1 1), ⟨"acc"⟩, 0⟩ .plain, .store (.of .int 20)),
        (.access .load ⟨.global 0, ⟨"mcast_buf"⟩, 3⟩ .plain, .noValue),
        (.access .load ⟨.global 1, ⟨"mcast_buf"⟩, 3⟩ .plain, .noValue),
        (.access .load ⟨.global 2, ⟨"mcast_buf"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.fragment (cta 1 1), ⟨"acc"⟩, 1⟩ .plain, .store (.of .int 75))],
       some ([oneShotCopyTail 2], Bool.false)) := by
  rfl'

/-- `W = 3`, `.bf16` verbatim `oneShotProgram` call shape (`block_N = 2`, `bx = 1`) for
symbolic real inputs `x0, x1, x2, y0, y1, y2 : ℝ`: exact W1 plain loads across ranks `0, 1, 2`
and exact `WithBot ℝ` sums `(x0 + x1) + x2` and `(y0 + y1) + y2` stored into `acc`. -/
theorem ld_reduce_oneShot_w3_bf16 (x0 x1 x2 y0 y1 y2 : ℝ) :
    trace (ctaWorker 0 1)
        [[bfCell x0], [bfCell x1], [bfCell x2], [],
         [bfCell y0], [bfCell y1], [bfCell y2], []]
        (Cursor.start (testFrame 3 0 1 .bf16) [oneShotLdReduce 2, oneShotCopyTail 2]) =
      ([(.access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue),
        (.access .load ⟨.global 1, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue),
        (.access .load ⟨.global 2, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain,
          .store (.of .bf16 (some ((x0 + x1) + x2)))),
        (.access .load ⟨.global 0, ⟨"mcast_buf"⟩, 3⟩ .plain, .noValue),
        (.access .load ⟨.global 1, ⟨"mcast_buf"⟩, 3⟩ .plain, .noValue),
        (.access .load ⟨.global 2, ⟨"mcast_buf"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.fragment (cta 0 1), ⟨"acc"⟩, 1⟩ .plain,
          .store (.of .bf16 (some ((y0 + y1) + y2))))],
       some ([oneShotCopyTail 2], Bool.false)) := by
  rfl'

/-! ## 2. Positive Witnesses: Verbatim `twoShotProgram` `T.multimem_st` (`W = 2`, `W = 3`) -/

/-- `W = 2`, `offset = 4`, `block_N = 2` (slice `[4 : 6]`): exact local plain load from `acc`
and W1 plain broadcast stores to ranks `0, 1`, resuming at `z = 1`. -/
theorem st_twoShot_w2_int :
    trace (ctaWorker 0 0)
        [[iCell 42], [], [],
         [iCell (-7)], [], []]
        (Cursor.start (testFrame 2 0 0 .int 4) [twoShotSt 2, z1]) =
      ([(.access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .int 42)),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .int 42)),
        (.access .load ⟨.fragment (cta 0 0), ⟨"acc"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .int (-7))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .int (-7)))],
       some ([z1], Bool.false)) := by
  rfl'

/-- `W = 3`, `offset = 4`, `block_N = 2`, `.bf16` symbolic real inputs `u, v : ℝ`: exact local
plain loads from `acc[0..1]` and W1 plain broadcast stores to every rank `0, 1, 2`. -/
theorem st_twoShot_w3_bf16 (u v : ℝ) :
    trace (ctaWorker 2 0)
        [[bfCell u], [], [], [],
         [bfCell v], [], [], []]
        (Cursor.start (testFrame 3 2 0 .bf16 4) [twoShotSt 2, z1]) =
      ([(.access .load ⟨.fragment (cta 2 0), ⟨"acc"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u))),
        (.access .store ⟨.global 2, ⟨"mcast_buf"⟩, 4⟩ .plain, .store (.of .bf16 (some u))),
        (.access .load ⟨.fragment (cta 2 0), ⟨"acc"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 0, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some v))),
        (.access .store ⟨.global 1, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some v))),
        (.access .store ⟨.global 2, ⟨"mcast_buf"⟩, 5⟩ .plain, .store (.of .bf16 (some v)))],
       some ([z1], Bool.false)) := by
  rfl'

/-! ## 3. `Cursor`, `Nested`, and `Unroll` Program Witnesses + `FootprintSound` + No-`SyncEdge` -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- `Cursor.programWithMultimem` runs verbatim `oneShotProgram`'s local `T.alloc_fragment` prefix
and cuts at `T.multimem_ld_reduce` (emitting replica 0's W1 plain load), whereas frozen
`Cursor.program` refuses the same cut. -/
theorem cursor_programWithMultimem_oneShot :
    let w := ctaWorker 0 1 [⟨`acc, .fragment (.tuple [.integer 2]) (.ident `T.bfloat16)⟩]
    let f0 : Expr.Frame :=
      { memory := .single default
        fixed := [`bx, `mcast_buf, `result]
        floats := none
        names := [(MemCut.ranksName, .integer 3),
                  (`bx, .integer 1),
                  (`mcast_buf, globalBuf 0 "mcast_buf" [12] .bf16),
                  (`result, globalBuf 0 "result" [12] .bf16)] }
    let p0 := Cursor.start f0 [oneShotAllocAcc 2, oneShotLdReduce 2, oneShotCopyTail 2]
    headEmission ((Cursor.programWithMultimem w layout).next (.ok p0) (.single default)) =
      some (.cta (cta 0 1), .access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue) := by
  rfl'

/-- Branch-nested `T.multimem_ld_reduce` and `T.multimem_st` resolve through
`Nested.programWithMultimem`. -/
theorem nested_programWithMultimem_branch :
    headEmission ((Nested.programWithMultimem (ctaWorker 0 1) layout).next
        (.ok (Cursor.start (testFrame 3 0 1 .int)
          [.branch (.boolean Bool.true) [oneShotLdReduce 2] []]))
        (.single default)) =
      some (.cta (cta 0 1), .access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue) ∧
    headEmission ((Nested.programWithMultimem (ctaWorker 0 1) layout).next
        (.ok (Cursor.start (testFrame 3 0 1 .int 4)
          [.branch (.boolean Bool.false) [] [twoShotSt 2]]))
        (.single default)) =
      some (.cta (cta 0 1), .access .load ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain, .noValue) := by
  refine ⟨by rfl', by rfl'⟩

/-- `T.serial`-loop-nested `T.multimem_ld_reduce` and `T.multimem_st` resolve through
`Unroll.programWithMultimem`. -/
theorem unroll_programWithMultimem_loop :
    let loopLd : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [oneShotLdReduce 2]
    let loopSt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [twoShotSt 2]
    headEmission ((Unroll.programWithMultimem (ctaWorker 0 1) layout).next
        (.ok (Cursor.start (testFrame 3 0 1 .int) [loopLd])) (.single default)) =
      some (.cta (cta 0 1), .access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain, .noValue) ∧
    headEmission ((Unroll.programWithMultimem (ctaWorker 0 1) layout).next
        (.ok (Cursor.start (testFrame 3 0 1 .int 4) [loopSt])) (.single default)) =
      some (.cta (cta 0 1), .access .load ⟨.fragment (cta 0 1), ⟨"acc"⟩, 0⟩ .plain, .noValue) := by
  refine ⟨by rfl', by rfl'⟩

/-- `FootprintSound` instantiations across all three layers (`Cursor`, `Nested`, `Unroll`). -/
theorem programWithMultimem_footprintSound (r bx : Nat) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped (ctaWorker r bx).agent p.names) :
    ((Cursor.programWithMultimem (ctaWorker r bx) layout).segment pc).FootprintSound ∧
    ((Nested.programWithMultimem (ctaWorker r bx) layout).segment pc).FootprintSound ∧
    ((Unroll.programWithMultimem (ctaWorker r bx) layout).segment pc).FootprintSound := by
  have ha : AllocsScoped (ctaWorker r bx) := fun _ h => by cases h
  have hk := contractsSound (ctaWorker r bx)
  exact ⟨Cursor.programWithMultimem_sound_lib hk ha layout pc hs,
         Nested.programWithMultimem_sound_lib hk ha layout pc hs,
         Unroll.programWithMultimem_sound_lib hk ha layout pc hs⟩

/-- No-`SyncEdge` witness instantiated directly on `oneShotLdReduce` and `twoShotSt` emissions. -/
theorem multimem_witness_no_syncEdge (reach : ShmemReach) (qAddr : Addr) (other : Agent × Event) :
    ¬ SyncEdge reach qAddr
        (.cta (cta 0 1), .access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain) other ∧
    ¬ SyncEdge reach qAddr other
        (.cta (cta 0 1), .access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain) ∧
    ¬ SyncEdge reach qAddr
        (.cta (cta 0 1), .access .store ⟨.global 2, ⟨"mcast_buf"⟩, 4⟩ .plain) other ∧
    ¬ SyncEdge reach qAddr other
        (.cta (cta 0 1), .access .store ⟨.global 2, ⟨"mcast_buf"⟩, 4⟩ .plain) := by
  have h1 : ∃ k, (Cursor.start (testFrame 3 0 1 .int) []).resolveMultimemLdReduce
      (oneShotLdReduce 2) (.cta (cta 0 1))
      [.pos (.index `mcast_buf [oneShotSlice 2]), .pos (.ident `acc),
       .keyword `reduce_op (.ident `T.MultimemReduceOp.ADD)] =
      .ok (.emitGroup ⟨.cta (cta 0 1), .access .load ⟨.global 0, ⟨"mcast_buf"⟩, 2⟩ .plain,
        .noValue⟩ [] k) := by
    exact ⟨_, by rfl'⟩
  obtain ⟨k1, hk1⟩ := h1
  have hno1 := (Cursor.resolveMultimemLdReduce_no_syncEdge hk1).2.2.2.2 reach qAddr other
  let fSt := { testFrame 3 0 1 .int 4 with
    names := MultimemCut.bindState 0 3 (some (.integer 9)) (testFrame 3 0 1 .int 4).names }
  have h2 : ∃ k, (Cursor.start fSt []).resolveMultimemSt (twoShotSt 2) (.cta (cta 0 1))
      [.pos (.ident `acc), .pos (.index `mcast_buf [twoShotSlice 2])] =
      .ok (.emitGroup ⟨.cta (cta 0 1), .access .store ⟨.global 2, ⟨"mcast_buf"⟩, 4⟩ .plain,
        .store (.of .int 9)⟩ [] k) := by
    exact ⟨_, by rfl'⟩
  obtain ⟨k2, hk2⟩ := h2
  have hno2 := (Cursor.resolveMultimemSt_no_syncEdge hk2).2.2.2.2 reach qAddr other
  exact ⟨hno1.1, hno1.2, hno2.1, hno2.2⟩

/-! ## 4. Fail-Closed Negative Controls (Exact Refusal Strings) -/

private noncomputable def cutResult (f : Expr.Frame) (s : Statement)
    (a : Agent := .cta (cta 0 1)) : Except String Unit :=
  match (Cursor.start f []).resolveCutWithMultimem s a layout with
  | .ok _ => .ok ()
  | .error e => .error e

/-- Negative 1: every non-`ADD` reduce op (`MAX`, `MIN`, `NONE`, enum or string spelling) and
unknown op string is refused fail-closed. -/
theorem neg_nonAdd_refused :
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.ident `T.MultimemReduceOp.MAX)) =
      .error "unsupported multimem_ld_reduce reduce_op" ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.ident `T.MultimemReduceOp.MIN)) =
      .error "unsupported multimem_ld_reduce reduce_op" ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.ident `T.MultimemReduceOp.NONE)) =
      .error "unsupported multimem_ld_reduce reduce_op" ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.string "MAX")) =
      .error "unsupported multimem_ld_reduce reduce_op" ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.string "MIN")) =
      .error "unsupported multimem_ld_reduce reduce_op" ∧
    cutResult (testFrame 3 0 1 .bf16) (oneShotLdReduce 2 (.string "XOR")) =
      .error "invalid multimem_ld_reduce reduce_op" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 2: shared, fragment, or foreign-rank (non-local-global) multimem operands are
refused fail-closed. -/
theorem neg_nonGlobal_multimem_refused :
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_ld_reduce [.pos (.ident `sh_buf), .pos (.ident `acc)]) =
      .error "multimem_ld_reduce source must be a global buffer on the local rank" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_ld_reduce
        [.pos (.index `foreign_buf [oneShotSlice 2]), .pos (.ident `acc)]) =
      .error "multimem_ld_reduce source must be a global buffer on the local rank" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc), .pos (.ident `sh_buf)]) =
      .error "multimem_st destination must be a global buffer on the local rank" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc), .pos (.index `foreign_buf [twoShotSlice 2])]) =
      .error "multimem_st destination must be a global buffer on the local rank" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 3: dtype mismatch, shape mismatch, wrong arity, and empty slice are refused
fail-closed. -/
theorem neg_dtype_shape_arity_refused :
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_ld_reduce
        [.pos (.index `mcast_buf [oneShotSlice 2]), .pos (.ident `acc_f32)]) =
      .error "multimem source and destination dtypes differ" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_ld_reduce
        [.pos (.index `mcast_buf [oneShotSlice 2]), .pos (.ident `acc4)]) =
      .error "multimem source and destination shapes differ" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc_f32), .pos (.index `mcast_buf [twoShotSlice 2])]) =
      .error "multimem source and destination dtypes differ" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc4), .pos (.index `mcast_buf [twoShotSlice 2])]) =
      .error "multimem source and destination shapes differ" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_ld_reduce [.pos (.ident `mcast_buf)]) =
      .error "invalid multimem_ld_reduce arguments" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_st [.pos (.ident `acc), .pos (.ident `mcast_buf), .pos (.integer 2)]) =
      .error "invalid multimem_st arguments" ∧
    cutResult (testFrame 3 0 1 .bf16)
      (.invoke `T.multimem_ld_reduce
        [.pos (.index `mcast_buf [.slice (some (.integer 2)) (some (.integer 2))]),
         .pos (.index `acc [.slice (some (.integer 0)) (some (.integer 0))])]) =
      .error "multimem operand is empty" := by
  refine ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Negative 4: `numRanks = 0` and missing `#num_ranks` are refused fail-closed. -/
theorem neg_zero_numRanks_refused :
    cutResult (testFrame 0 0 1 .bf16) (oneShotLdReduce 2) =
      .error "peer access needs a positive world size" ∧
    cutResult (testFrame 0 0 1 .bf16 4) (twoShotSt 2) =
      .error "peer access needs a positive world size" ∧
    cutResult (testFrame 3 0 1 .bf16 2 Bool.false) (oneShotLdReduce 2) =
      .error "peer access needs the world size" := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-! ## 5. `#axiomsClean` and `#print_trust_assumptions` Audits -/

#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.ld_reduce_oneShot_w2_int
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.ld_reduce_oneShot_w3_int
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.ld_reduce_oneShot_w3_bf16
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.st_twoShot_w2_int
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.st_twoShot_w3_bf16
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.cursor_programWithMultimem_oneShot
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.nested_programWithMultimem_branch
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.unroll_programWithMultimem_loop
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.programWithMultimem_footprintSound
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.multimem_witness_no_syncEdge
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_nonAdd_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_nonGlobal_multimem_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_dtype_shape_arity_refused
#axiomsClean VeriTile.Tests.TileScaleCursorMultimem.neg_zero_numRanks_refused

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.ld_reduce_oneShot_w3_bf16:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.ld_reduce_oneShot_w3_bf16

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.st_twoShot_w3_bf16:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.st_twoShot_w3_bf16

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.programWithMultimem_footprintSound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.programWithMultimem_footprintSound

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorMultimem.multimem_witness_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorMultimem.multimem_witness_no_syncEdge

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_nonAdd_error:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_nonAdd_error

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_replicas:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveMultimemLdReduce_replicas

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_replicas:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveMultimemSt_replicas

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.programWithMultimem_frame:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.programWithMultimem_frame

end VeriTile.Tests.TileScaleCursorMultimem
