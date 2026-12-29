import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.ResolverProgram
import VeriTile.TileLang.Scale.UniformCells
import VeriTile.TileLang.Scale.WarpSyncCut
import VeriTile.Meta.StatementAudit

/-! #2774 Phase 1 PR 1. `Scale.Cursor.resolveCutWithPutBlock`, `Cursor.cutAfterWithPutBlock`,
`Nested.programWithPutBlock`, and `Unroll.programWithPutBlock` resolve the three communication
sites of the TileScale tutorial ports K1–K4 and K6 (pin `71e71457`) without editing `Cursor.lean`,
`CursorNested.lean`, `CursorLoop.lean`, or any `#2887`-frozen definition:
- **Ownership** (`elems_*`): in a 2-thread block, a 10-element fp32 copy has two whole 16-byte
  chunks (elements 0–3 to thread 0, 4–7 to thread 1) and the tail 8–9 to thread 0. The K1 reduced
  instance (`BLOCK_SIZE = 2`, fp32) has no whole chunk: thread 0 copies both elements.
- **Thread footprint** (`put_block_thread1`, `put_block_local`): thread 1 copies `a[4..7]` to
  `b[4..7]` on rank 2, each a plain load and plain store of the loaded cell, then resumes at `z = 1`;
  literal `-1` keeps the destination on rank 1.
- **Arithmetic `putBlockSize` folding** (`put_block_size_mul`, `put_block_size_add`): folds
  closed launch-bound expressions `M_PER_RANK * N` (K2) and `EXPERTS_PER_RANK + 1` (K6), while
  refusing non-fixed or negative size expressions.
- **Nested & Unroll programs** (`nested_branch_put_block`, `unroll_loop_put_block`): branch-nested
  and `T.serial` loop-nested `T.put_block` resolve through `Nested.programWithPutBlock` and
  `Unroll.programWithPutBlock`.
- **K1 forms and refusals**: `T.wait_eq` and `T.st` forms of `K1NotifyWait`, plus one refusal per
  unsupported form or `put_block` precondition. -/

namespace VeriTile.Tests.TileScaleCursorPutBlock
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

def ctx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Rank 1 of 4, a block of two threads, with launch-bound `M_PER_RANK`, `N`, `EXPERTS_PER_RANK`. -/
def frame (dtype : TileDType) (threads : Option Nat := some 2) : Expr.Frame :=
  { memory := .single default, fixed := [`M_PER_RANK, `N, `EXPERTS_PER_RANK], floats := none,
    names := (match threads with
        | some n => [(SyncCut.threadsName, Expr.Scalar.integer n)]
        | none => []) ++
      [(`M_PER_RANK, .integer 2), (`N, .integer 4), (`EXPERTS_PER_RANK, .integer 3),
       (`dyn_sz, .integer 8), (`neg_sz, .integer (-4)),
       (`peer_rank, .integer 2), (`m1, .integer (-1)), (`q, .integer 1),
       (MemCut.ranksName, .integer 4),
       (`a, global "a" [16] dtype), (`b, global "b" [16] dtype), (`y, global "y" [16] .bf16),
       (`signal_buf, global "signal_buf" [2] .int)] }

def addr (b : Name) (i : Value) : Value := .call `T.address_of [.pos (.index b [.atIndex i])]

/-- `T.put_block(T.address_of(a[s]), T.address_of(b[d]), n, dst_pe=peer_rank)`. -/
def put (s d n : Nat) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.put_block [.pos (addr `a (.integer s)), .pos (addr `b (.integer d)), .pos (.integer n),
    .keyword `dst_pe pe]

def putExpr (s d : Nat) (sz : Value) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.put_block [.pos (addr `a (.integer s)), .pos (addr `b (.integer d)), .pos sz,
    .keyword `dst_pe pe]

def z1 : Statement := .assign (.variable `z) (.integer 1)

/-- Drive the cursor of thread `t` through `Cursor.cutAfterWithPutBlock`. -/
noncomputable def trace (t : Nat) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PutCut.stepName).isSome))
  | vs :: rest, p =>
    match p.cutAfterWithPutBlock (ctx t) layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := trace t rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def int (i : Int) : Option MemCell := some (.of .int i)

/-! ## Ownership -/

theorem elems_chunks : PutBlockCut.elems 2 4 10 0 = [0, 1, 2, 3, 8, 9] ∧
    PutBlockCut.elems 2 4 10 1 = [4, 5, 6, 7] := by decide

/-- Tail-boundary regression (`#3036` review F2): 14 elements with 4-element chunks across 2 threads
gives 3 whole chunks (odd, not a multiple of `B = 2`) plus 2 tail elements `[12, 13]` on thread 0;
kills the `i < n / c * c` → `i ≤ n / c * c` off-by-one mutant. -/
theorem elems_odd_chunks : PutBlockCut.elems 2 4 14 0 = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13] ∧
    PutBlockCut.elems 2 4 14 1 = [4, 5, 6, 7] := by decide

/-- K1 reduced instance: `BLOCK_SIZE = 2` fp32 elements are 8 bytes, the tail of thread 0. -/
theorem elems_k1 : PutBlockCut.elems 128 4 2 0 = [0, 1] ∧ PutBlockCut.elems 128 4 2 1 = [] := by decide

/-! ## Thread footprint -/

/-- Thread 1 copies the second chunk of `a` to `b` on rank 2, then resumes at `z = 1`. -/
theorem put_block_thread1 :
    trace 1 [[int 4], [], [int 5], [], [int 6], [], [int 7], []]
        (Cursor.start (frame .int) [put 0 0 8, z1]) =
      ([(.access .load ⟨.global 1, ⟨"a"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 4⟩ .plain, .store (.of .int 4)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 5⟩ .plain, .store (.of .int 5)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 6⟩ .plain, .store (.of .int 6)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 7⟩ .plain, .store (.of .int 7))],
       some ([z1], Bool.false)) := by
  rfl'

/-- The literal `-1` keeps the destination on rank 1 (the K1 consumer's local copy). -/
theorem put_block_local :
    (trace 0 [[int 9], []] (Cursor.start (frame .int) [put 0 8 1 (.neg (.integer 1))])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 9))] := by
  rfl'

/-! ## Arithmetic `putBlockSize` folding (K2 `M_PER_RANK * N`, K6 `EXPERTS_PER_RANK + 1`) -/

/-- K2-style size `M_PER_RANK * N = 2 * 4 = 8` folds cleanly for thread 1. -/
theorem put_block_size_mul :
    (Cursor.start (frame .int) []).putBlockSize
      (some (.binary .mul (.ident `M_PER_RANK) (.ident `N))) = .ok 8 ∧
    (trace 1 [[int 4], [], [int 5], [], [int 6], [], [int 7], []]
        (Cursor.start (frame .int)
          [putExpr 0 0 (.binary .mul (.ident `M_PER_RANK) (.ident `N)), z1])).2 =
      some ([z1], Bool.false) := by
  refine ⟨by rfl', by rfl'⟩

/-- K6-style size `EXPERTS_PER_RANK + 1 = 3 + 1 = 4` folds cleanly for thread 0. -/
theorem put_block_size_add :
    (Cursor.start (frame .int) []).putBlockSize
      (some (.binary .add (.ident `EXPERTS_PER_RANK) (.integer 1))) = .ok 4 ∧
    (trace 0 [[int 0], [], [int 1], [], [int 2], [], [int 3], []]
        (Cursor.start (frame .int)
          [putExpr 0 0 (.binary .add (.ident `EXPERTS_PER_RANK) (.integer 1)), z1])).2 =
      some ([z1], Bool.false) := by
  refine ⟨by rfl', by rfl'⟩

/-- Non-fixed (`dyn_sz * 1`) and negative (`M_PER_RANK - N`) size expressions are refused. -/
example :
    (Cursor.start (frame .int) []).putBlockSize
      (some (.binary .mul (.ident `dyn_sz) (.integer 1))) =
        .error "expected a literal or launch-bound put_block size" ∧
    (Cursor.start (frame .int) []).putBlockSize
      (some (.binary .sub (.ident `M_PER_RANK) (.ident `N))) =
        .error "negative put_block size" := by
  refine ⟨by rfl', by rfl'⟩

/-! ## `Nested.programWithPutBlock` and `Unroll.programWithPutBlock` -/

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-- Branch-nested `T.put_block` resolves through `Nested.programWithPutBlock` (K2/K3/K4/K6 pattern). -/
theorem nested_branch_put_block :
    headEmission ((Nested.programWithPutBlock (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [.branch (.boolean Bool.true) [put 0 0 8] []]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 1, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-- `T.serial` loop-nested `T.put_block` resolves through `Unroll.programWithPutBlock` (K1/K6 pattern). -/
theorem unroll_loop_put_block :
    let loopStmt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [put 0 0 8]
    headEmission ((Unroll.programWithPutBlock (ctx 1) layout).next
        (.ok (Cursor.start (frame .int) [loopStmt]))
        (.single default)) =
      some (.thread ⟨1, [0]⟩ 0 1, .access .load ⟨.global 1, ⟨"a"⟩, 4⟩ .plain, .noValue) := by
  rfl'

/-! ## The K1 `T.wait_eq` and `T.st` forms -/

noncomputable def cutOf (f : Expr.Frame) (s : Statement) (a : Agent := .thread cta 0 1) :
    Except String Unit :=
  match (Cursor.start f [] [`signal_buf]).resolveCutWithPutBlock s a layout with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

def k1Wait : Statement :=
  .invoke `T.wait_eq [.pos (.index `signal_buf [.atIndex (.ident `q)]), .pos (.integer 2),
    .keyword `peer (.ident `peer_rank), .keyword `scope (.string "sys"),
    .keyword `semantics (.string "acquire")]

def k1St : Statement :=
  .invoke `T.st [.pos (.index `signal_buf [.atIndex (.ident `q)]), .pos (.integer 3),
    .keyword `scope (.string "sys"), .keyword `sem (.string "release"),
    .keyword `dst_pe (.ident `peer_rank)]

theorem k1_wait_st : cutOf (frame .int) k1Wait = .ok () ∧ cutOf (frame .int) k1St = .ok () := by
  refine ⟨by rfl', by rfl'⟩

/-- Unsupported forms: a positional `scope` for `T.wait_eq`, a non-literal order for `T.st`. -/
example : cutOf (frame .int) (.invoke `T.wait_eq [.pos (.index `signal_buf [.atIndex (.ident `q)]),
      .pos (.integer 2), .pos (.ident `peer_rank), .pos (.string "sys")]) = .error "invalid wait arguments" ∧
    cutOf (frame .int) (.invoke `T.st [.pos (.index `signal_buf [.atIndex (.ident `q)]),
      .pos (.integer 3), .keyword `sem (.ident `q)]) = .error "expected a literal st order" := by
  refine ⟨by rfl', by rfl'⟩

/-! ## `T.put_block` refusals -/

example : cutOf (frame .int) (put 0 0 8) (.cta cta) = .error "put_block needs a thread agent" := by
  rfl'

example : cutOf (frame .int none) (put 0 0 8) = .error "sync_threads needs the block thread count" := by
  rfl'

/-- Thread 1 owns nothing of a 2-element copy; the cursor has no event for it (#2774). -/
example : cutOf (frame .fp32) (put 0 0 2) = .error "put_block thread has no element" := by
  rfl'

example : cutOf (frame .int) (put 1 0 8) = .error "put_block range is not 16-byte aligned" := by
  rfl'

example : cutOf (frame .int) (.invoke `T.put_block [.pos (addr `a (.integer 0)),
      .pos (addr `a (.integer 4)), .pos (.integer 8)]) = .error "put_block ranges are not disjoint" := by
  rfl'

example : cutOf (frame .bf16) (.invoke `T.put_block [.pos (addr `a (.integer 0)),
      .pos (addr `y (.integer 0)), .pos (.integer 8)]) (.thread cta 0 0) = .ok () ∧
    cutOf (frame .int) (.invoke `T.put_block [.pos (addr `a (.integer 0)),
      .pos (addr `y (.integer 0)), .pos (.integer 8)]) =
      .error "put_block source and destination dtypes differ" := by
  refine ⟨by rfl', by rfl'⟩

example : cutOf (frame .int) (put 0 0 8 (.ident `m1)) = .error "non-literal peer -1" := by
  rfl'

/-! ## #2774 Phase 1 PR 2 (Q6): `T.get_rank` / `T.get_num_ranks` uniformity -/

private def syncStmt : Statement := .invoke `T.sync_threads []

private def rankGuardBody : List Statement :=
  [.branch (.binary .eq (.call `T.get_rank []) (.integer 0)) [syncStmt] []]

private def rankWorldBody : List Statement :=
  [.assign (.variable `rank) (.call `T.get_rank []),
   .assign (.variable `world) (.call `T.get_num_ranks []),
   .branch (.binary .lt (.ident `rank) (.ident `world)) [syncStmt] []]

private def rankCellBody : List Statement :=
  [.assign (.variable `rank) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `rank Nested.Cells.zero) (.call `T.get_rank []),
   .assign (.variable `world) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `world Nested.Cells.zero) (.call `T.get_num_ranks []),
   .branch (.binary .lt (.index `rank Nested.Cells.zero) (.index `world Nested.Cells.zero))
     [syncStmt] []]

private def txGuardBody : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .branch (.binary .eq (.ident `tx) (.integer 0)) [syncStmt] []]

private def txCellBody : List Statement :=
  [.assign (.variable `tx) (.call `T.alloc_var [.pos (.string "int32")]),
   .assign (.index `tx Nested.Cells.zero) (.call `T.get_thread_binding []),
   .branch (.binary .eq (.index `tx Nested.Cells.zero) (.integer 0)) [syncStmt] []]

/-- `if T.get_rank() == 0: T.sync_threads()` is CTA-uniform (K1/K2/K3/K4/K6 pattern). -/
theorem uniform_get_rank_guard :
    Nested.uniformCheck rankGuardBody = .ok () ∧
    Nested.Cells.uniformCheck [] rankGuardBody = .ok () := by
  exact ⟨by decide +kernel, by decide +kernel⟩

/-- `T.get_rank()` and `T.get_num_ranks()` assigned to scalars stay CTA-uniform. -/
theorem uniform_get_rank_and_num_ranks :
    Nested.uniformCheck rankWorldBody = .ok () ∧
    Nested.Cells.uniformCheck [] rankWorldBody = .ok () := by
  exact ⟨by decide +kernel, by decide +kernel⟩

/-- `T.alloc_var` scalar cells stored from `T.get_rank()` / `T.get_num_ranks()` stay uniform in
`Nested.Cells.uniformCells` and admit `T.sync_threads()`. -/
theorem uniform_get_rank_cells :
    Nested.Cells.uniformCells [`rank, `world] rankCellBody = .ok [`rank, `world] ∧
    Nested.Cells.uniformCheck [`rank, `world] rankCellBody = .ok () := by
  exact ⟨by decide +kernel, by decide +kernel⟩

/-- Negative regression: `if tx == 0: T.sync_threads()` using `T.get_thread_binding()` stays
refused with `Nested.divergentRefusal` in both `Nested.uniformCheck` and `Nested.Cells.uniformCheck`. -/
theorem divergent_get_thread_binding_refused :
    Nested.uniformCheck txGuardBody = .error Nested.divergentRefusal ∧
    Nested.Cells.uniformCheck [] txGuardBody = .error Nested.divergentRefusal ∧
    Nested.Cells.uniformCheck [`tx] txCellBody = .error Nested.divergentRefusal := by
  exact ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩

/-! ## #2774 Phase 1 PR 2 (Q1): `Unroll.exitAt` DL-123 option (b) lowering state -/

private def loopOuterF : Expr.Frame := frame .int
private def loopInnerG : Expr.Frame := Unroll.enter loopOuterF `i 0
private def loopInnerC : Cursor := Cursor.start loopInnerG [] []

/-- Direct `Unroll.exitAt` admits `#`-prefixed lowering state (`SyncCut.phaseName`,
`PutCut.stepName`, `PutCut.valueName`, `WarpSyncCut.phaseName`) and propagates them out while
preserving user bindings. -/
theorem exitAt_admits_lowering_names :
    (Unroll.exitAt loopOuterF loopInnerG `i 0 [] []
        { loopInnerC with names := (SyncCut.phaseName, .integer 1) :: loopInnerC.names }).map
        (fun c => (c.names.lookup SyncCut.phaseName, c.names.lookup `M_PER_RANK)) =
      .ok (some (.integer 1), some (.integer 2)) ∧
    (Unroll.exitAt loopOuterF loopInnerG `i 0 [] []
        { loopInnerC with
          names := PutCut.bind 1 (some (.integer 42)) (PutCut.clear loopInnerC.names) }).map
        (fun c => (c.names.lookup PutCut.stepName, c.names.lookup PutCut.valueName)) =
      .ok (some (.integer 1), some (.integer 42)) ∧
    (Unroll.exitAt loopOuterF loopInnerG `i 0 [] []
        { loopInnerC with names := (WarpSyncCut.phaseName, .integer 3) :: loopInnerC.names }).map
        (fun c => c.names.lookup WarpSyncCut.phaseName) =
      .ok (some (.integer 3)) := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Direct `Unroll.exitAt` also admits `PutCut.valueName` carrying a non-region float scalar
(as produced by `PutCut.toScalar` on `bf16`/`fp32` buffers) and `PutCut.clear` dropping `#put_warp_*`. -/
theorem exitAt_admits_put_float_and_clear :
    (Unroll.exitAt loopOuterF loopInnerG `i 0 [] []
        { loopInnerC with
          names := (PutCut.stepName, .integer 1) ::
            (PutCut.valueName, .float .fp32 (0 : ℝ)) :: loopInnerC.names }).isOk = Bool.true ∧
    (let f1 : Expr.Frame := { loopOuterF with
        names := (PutCut.stepName, .integer 7) :: (PutCut.valueName, .integer 9) :: loopOuterF.names }
      let g1 : Expr.Frame := Unroll.enter f1 `i 0
      let cDone : Cursor := { Cursor.start g1 [] [] with names := PutCut.clear g1.names }
      (Unroll.exitAt f1 g1 `i 0 [] [] cDone).map
        (fun c => (c.names.lookup PutCut.stepName, c.names.lookup PutCut.valueName,
          c.names.lookup SyncCut.threadsName)) =
        .ok (none, none, some (.integer 2))) := by
  refine ⟨?_, by rfl'⟩
  unfold Unroll.exitAt
  rw [if_pos]
  · rfl
  · refine ⟨rfl, rfl, Or.inr ⟨?_, ?_⟩⟩
    · decide
    · decide

/-- Negative refusal tests: non-`#`-prefixed user binding, `#`-prefixed `.region` binding,
and altered `fixed` list are ALL refused with `Unroll.scopeRefusal`. -/
theorem exitAt_refuses_user_and_region :
    Unroll.exitAt loopOuterF loopInnerG `i 0 [] []
        { loopInnerC with names := (`user_leak, .integer 1) :: loopInnerC.names } =
      .error Unroll.scopeRefusal ∧
    Unroll.exitAt loopOuterF loopInnerG `i 0 [] []
        { loopInnerC with
          names := (Name.str .anonymous "#bad_region", global "a" [16] .int) :: loopInnerC.names } =
      .error Unroll.scopeRefusal ∧
    Unroll.exitAt loopOuterF loopInnerG `i 0 [] []
        { loopInnerC with fixed := [] } =
      .error Unroll.scopeRefusal := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- Drive `Unroll.programWith res` across multiple cut events, recording each emitted event and
finishing state. -/
private noncomputable def traceUnroll (res : CutResolver) (t : Nat) :
    List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (Bool × Option Expr.Scalar × Option Expr.Scalar)
  | [], p =>
    match (Unroll.programWith res (ctx t) layout).next (.ok p) (.single default) with
    | .finish => ([], some (Bool.true, p.names.lookup SyncCut.phaseName,
        p.names.lookup PutCut.stepName))
    | _ => ([], some (Bool.false, p.names.lookup SyncCut.phaseName,
        p.names.lookup PutCut.stepName))
  | vs :: rest, p =>
    match (Unroll.programWith res (ctx t) layout).next (.ok p) (.single default) with
    | .emitGroup ⟨_, e, d⟩ [] k => match k vs with
      | .ok p' => let r := traceUnroll res t rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

/-- End-to-end `Unroll.program` / `Unroll.cutIn`: `for i in T.serial(2): T.sync_threads()`
propagates `SyncCut.phaseName` across all 4 events (epoch 1 arrival/return, epoch 2 arrival/return)
and finishes with phase `4`. -/
theorem unroll_sync_threads_loop_e2e :
    let loopSync : Statement := .loop [`i] `T.serial [.pos (.integer 2)] [syncStmt]
    traceUnroll Cursor.resolveCut 0 [[], [], [], []] (Cursor.start (frame .int) [loopSync]) =
      ([(SyncCut.half cta 2 0, .noValue),
        (SyncCut.half cta 2 1, .noValue),
        (SyncCut.half cta 2 2, .noValue),
        (SyncCut.half cta 2 3, .noValue)],
       some (Bool.true, some (.integer 4), none)) := by
  rfl'

/-- End-to-end `Unroll.programWithPutBlock` / `Unroll.cutInWith` (K1/K6 pattern):
`for i in T.serial(2): T.put_block(T.address_of(a[i * 8]), T.address_of(b[i * 8]), 8, dst_pe=peer_rank)`
runs all 4 load/store pairs of iteration 0 (`a[4..7] -> b[4..7]`) and all 4 load/store pairs of
iteration 1 (`a[12..15] -> b[12..15]`) on thread 1, propagating `#put_warp_step` / `#put_warp_value`
across `Unroll.exitAt`, clearing them at `putDone`, and finishing cleanly. -/
theorem unroll_put_block_loop_e2e :
    let offExpr : Value := .binary .mul (.ident `i) (.integer 8)
    let putIter : Statement :=
      .invoke `T.put_block [.pos (addr `a offExpr), .pos (addr `b offExpr),
        .pos (.integer 8), .keyword `dst_pe (.ident `peer_rank)]
    let loopPut : Statement := .loop [`i] `T.serial [.pos (.integer 2)] [putIter]
    traceUnroll Cursor.resolveCutWithPutBlock 1
        [[int 4], [], [int 5], [], [int 6], [], [int 7], [],
         [int 12], [], [int 13], [], [int 14], [], [int 15], []]
        (Cursor.start (frame .int) [loopPut]) =
      ([(.access .load ⟨.global 1, ⟨"a"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 4⟩ .plain, .store (.of .int 4)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 5⟩ .plain, .store (.of .int 5)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 6⟩ .plain, .store (.of .int 6)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 7⟩ .plain, .store (.of .int 7)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 12⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 12⟩ .plain, .store (.of .int 12)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 13⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 13⟩ .plain, .store (.of .int 13)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 14⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 14⟩ .plain, .store (.of .int 14)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 15⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 15⟩ .plain, .store (.of .int 15))],
       some (Bool.true, none, none)) := by
  rfl'

/-- End-to-end combined K1/K6 pattern: `T.put_block` followed by `T.sync_threads()` inside the
same `T.serial(1)` loop propagates both `#put_warp_*` and `#block_barrier_phase` cleanly. -/
theorem unroll_put_block_and_sync_loop_e2e :
    let loopBoth : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [put 0 0 8, syncStmt]
    traceUnroll Cursor.resolveCutWithPutBlock 1
        [[int 4], [], [int 5], [], [int 6], [], [int 7], [], [], []]
        (Cursor.start (frame .int) [loopBoth]) =
      ([(.access .load ⟨.global 1, ⟨"a"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 4⟩ .plain, .store (.of .int 4)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 5⟩ .plain, .store (.of .int 5)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 6⟩ .plain, .store (.of .int 6)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 7⟩ .plain, .store (.of .int 7)),
        (SyncCut.half cta 2 0, .noValue),
        (SyncCut.half cta 2 1, .noValue)],
       some (Bool.true, some (.integer 2), none)) := by
  rfl'

#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.row_args
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.owner_lt
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.mem_elems
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithPutBlock_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithPutBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithPutBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithPutBlock_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithPutBlock_footprints
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.elems_chunks
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.elems_odd_chunks
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWith_resolveCut
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWith_resolveCut
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWith_resolveCut
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchWith_resolveCut
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWith_resolveCut
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.elems_k1
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.put_block_thread1
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.put_block_local
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.put_block_size_mul
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.put_block_size_add
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.nested_branch_put_block
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.unroll_loop_put_block
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.k1_wait_st
#axiomsClean VeriTile.TileLang.Scale.Nested.uniformV_get_rank
#axiomsClean VeriTile.TileLang.Scale.Nested.uniformV_get_num_ranks
#axiomsClean VeriTile.TileLang.Scale.Nested.uniformV_get_thread_binding
#axiomsClean VeriTile.TileLang.Scale.Nested.Cells.uniformV_get_rank
#axiomsClean VeriTile.TileLang.Scale.Nested.Cells.uniformV_get_num_ranks
#axiomsClean VeriTile.TileLang.Scale.Nested.Cells.uniformV_get_thread_binding
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAt_regionsIn
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAt_scoped
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAt_userNames
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAt_lookup_user
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAt_refuses_user_change
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAt_refuses_lowering_region
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAt_run
#axiomsClean VeriTile.TileLang.Scale.Unroll.exitAt_run_lowering
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.uniform_get_rank_guard
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.uniform_get_rank_and_num_ranks
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.uniform_get_rank_cells
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.divergent_get_thread_binding_refused
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.exitAt_admits_lowering_names
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.exitAt_admits_put_float_and_clear
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.exitAt_refuses_user_and_region
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.unroll_sync_threads_loop_e2e
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.unroll_put_block_loop_e2e
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.unroll_put_block_and_sync_loop_e2e

end VeriTile.Tests.TileScaleCursorPutBlock
