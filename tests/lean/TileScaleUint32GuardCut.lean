import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.Uint32GuardCut
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Tests, end-to-end K19 and indexed-cell `T.cast` witnesses, boundary and
overflow controls, negative controls, and axiom/trust audits for
`VeriTile.TileLang.Scale.Uint32GuardCut`:

- **Positive witnesses**:
  1. End-to-end K19 producer sequence (`gemm_rs_producer.py:64`):
     `val[0] = T.atom_add(counter_signal_buf[0], 1, scope="gpu", sem="release")` followed by
     `if T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1: T.st(scatter_signal_buf[0], 1, scope="gpu", sem="release")`
     through `Nested.programWithUint32Guard` and `Nested.threadLaunchAtWithUint32Guard`, both for
     the last arriver (`old = 3`, emitting `.access .store scatter_signal_buf[0] (.atomic .gpu .release)`
     with value `1`) and a non-last arriver (`old = 2`, finishing with no `T.st`).
  2. Indexed-cell `T.cast(local_cnt[0], "int32")` spelling variant (not the pinned D4/D5
     scalar-variable shape, which binds `.integer` via `Cursor.atomCut` and belongs to
     `CastRewrite`):
     `local_cnt[0] = T.atom_add(acq_rel_counter[0], 1, scope="gpu", sem="acq_rel")` followed by
     `if T.cast(local_cnt[0], "int32") == threshold - 1: T.st(done_flag[0], 1, scope="gpu", sem="release")`,
     both `yes` and `no` arms.
  3. Global `uint32` signal-word explicit-cast guard cut (`if T.cast(sig[0], "int32") >= 2: T.st(...)`,
     flipped right-hand cast `if 2 <= T.Cast(T.int32, sig[0]): ...`, and `while T.cast(sig[0], "int32") < 2: ...`),
     emitting `.access .load sig[0] .plain` and taking the exact arm on `.of .nat 2` vs `.of .nat 1`.
  4. Positive signed `int32` upper boundary `2^31 - 1` (`2147483647`) in both local and global
     explicit-cast guards.
  5. Agreement with frozen `Cursor.program` / `Nested.program` / `Nested.threadLaunchAt` on bodies
     without `uint32` cast guards, and `FootprintSound` on the K19 program.
- **Negative controls (exact error strings)**:
  1. Upper-half `uint32` value `2^31` (`2147483648`) in both local `Nested.walkWithUint32Guard`
     (after `T.atom_add` + `LocalWord.writeback`) and global `resolveUint32GuardCut` continuation ->
     `"uint32 value outside signed int32 range"`.
  2. Bare uncast `if sig[0] == 3:` (global signal) -> `"uint32 guard requires an explicit conversion"`;
     bare uncast `if val[0] == 3:` (local `uint32` cell) -> `"unsupported buffer element dtype"`.
  3. Non-`.nat` cell in `val[0]` and in global `sig[0]` -> `"expected a uint32 cell value"`.
  4. Unsupported cast target `T.cast(val[0], "float16") == 3` -> unmatched, fails closed.
  5. Local guard on a global non-signal `uint32` buffer -> `"uint32 local guard requires a thread-private uint32 cell"`.
  6. Global `uint32` signal guard with a signed layout -> `"uint32 conflicts with a signed signal layout"`.
  7. Refused `int32`-overflowing right-hand sides: overflowing scalar arithmetic (`num_pid_n * tiled_m_size - 1`
     with `tiled_m_size = 2147483647`) -> `"signed int32 overflow"`, and out-of-range `.int64 (2^31)` RHS ->
     `"rhs int64 value outside signed int32 range"` (both local and global). -/

namespace VeriTile.Tests.TileScaleUint32GuardCut
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def thread0 : Agent := .thread cta 0 0

private def worker0 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, 0)⟩

private def counterAddr : Addr := ⟨.global 0, ⟨"counter_signal_buf"⟩, 0⟩
private def scatterAddr : Addr := ⟨.global 0, ⟨"scatter_signal_buf"⟩, 0⟩
private def valAddr : Addr := ⟨.local cta 0, ⟨"val"⟩, 0⟩
private def acqRelCounterAddr : Addr := ⟨.global 0, ⟨"acq_rel_counter"⟩, 0⟩
private def doneFlagAddr : Addr := ⟨.global 0, ⟨"done_flag"⟩, 0⟩
private def localCntAddr : Addr := ⟨.local cta 0, ⟨"local_cnt"⟩, 0⟩
private def sigAddr : Addr := ⟨.global 0, ⟨"sig"⟩, 0⟩

private def u32Reg (addr : Addr) : Expr.Scalar :=
  .region ⟨addr, Expr.denseAxes [1], .nat, Bool.false⟩

private def i32Reg (addr : Addr) : Expr.Scalar :=
  .region ⟨addr, Expr.denseAxes [1], .int, Bool.false⟩

private def u32Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def k19Names : List (Name × Expr.Scalar) :=
  [(`counter_signal_buf, u32Reg counterAddr),
   (`scatter_signal_buf, i32Reg scatterAddr),
   (`val, u32Reg valAddr),
   (`segment, .integer 0),
   (`num_pid_n, .integer 2),
   (`tiled_m_size, .integer 2)]

private def k19AtomStmt : Statement :=
  .assign (.index `val [.atIndex (.integer 0)])
    (.call `T.atom_add
      [.pos (.index `counter_signal_buf [.atIndex (.ident `segment)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "release")])

private def k19StStmt : Statement :=
  .invoke `T.st
    [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
     .pos (.integer 1),
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "release")]

private def k19Cond : Value :=
  .binary .eq
    (.call `T.Cast [.pos (.ident `T.int32), .pos (.index `val [.atIndex (.integer 0)])])
    (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1))

private def k19Body : List Statement :=
  [k19AtomStmt, .branch k19Cond [k19StStmt] []]

private def k19Frame (σ : DistState := .single default) : Expr.Frame :=
  ⟨σ, k19Names, [`counter_signal_buf, `scatter_signal_buf, `val], none⟩

private def k19Cursor : Cursor :=
  Cursor.start (k19Frame) k19Body [`counter_signal_buf]

private def indexedCastNames : List (Name × Expr.Scalar) :=
  [(`acq_rel_counter, u32Reg acqRelCounterAddr),
   (`done_flag, i32Reg doneFlagAddr),
   (`local_cnt, u32Reg localCntAddr),
   (`slot_id, .integer 0),
   (`threshold, .integer 4)]

private def indexedCastAtomStmt : Statement :=
  .assign (.index `local_cnt [.atIndex (.integer 0)])
    (.call `T.atom_add
      [.pos (.index `acq_rel_counter [.atIndex (.ident `slot_id)]),
       .pos (.integer 1),
       .keyword `scope (.string "gpu"),
       .keyword `sem (.string "acq_rel")])

private def indexedCastStStmt : Statement :=
  .invoke `T.st
    [.pos (.index `done_flag [.atIndex (.ident `slot_id)]),
     .pos (.integer 1),
     .keyword `scope (.string "gpu"),
     .keyword `sem (.string "release")]

private def indexedCastCond : Value :=
  .binary .eq
    (.call `T.cast [.pos (.index `local_cnt [.atIndex (.integer 0)]), .pos (.string "int32")])
    (.binary .sub (.ident `threshold) (.integer 1))

private def indexedCastBody : List Statement :=
  [indexedCastAtomStmt, .branch indexedCastCond [indexedCastStStmt] []]

private def indexedCastCursor : Cursor :=
  Cursor.start ⟨.single default, indexedCastNames, [`acq_rel_counter, `done_flag, `local_cnt], none⟩
    indexedCastBody [`acq_rel_counter]

/-- Helper: execute one step of `Nested.programWithUint32Guard` and feed `res` to the emitted
event's continuation. -/
private noncomputable def stepProg (prog : AgentProgram (Except String Cursor))
    (pc : Except String Cursor) (σ : DistState) (res : List (Option MemCell)) :
    Option (Event × AccessValue × Except String Cursor) :=
  match prog.next pc σ with
  | .finish => none
  | .emitGroup m [] k => some (m.event, m.data, k res)
  | .emitGroup _ (_ :: _) _ => none

/-- Helper: run a 2-step `atom_add` → conditional `T.st` sequence on `prog` starting from `pc0`
with `atom_add` returning `oldVal`. Returns `(e1, valAfterWriteback, secondEvent?, doneAfter)`. -/
private noncomputable def runTwoStep (prog : AgentProgram (Except String Cursor))
    (pc0 : Except String Cursor) (cellAddr : Addr) (oldVal : Nat) :
    Option (Event × MemCell × Option (Event × AccessValue) × Bool) :=
  let σ0 := DistState.single default
  match stepProg prog pc0 σ0 [some (.of .nat oldVal)] with
  | none => none
  | some (e1, _, pc1) =>
    match (prog.segment pc1).run σ0 with
    | none => none
    | some τ1 =>
      match prog.next pc1 σ0 with
      | .finish => some (e1, τ1.cell cellAddr, none, Bool.true)
      | .emitGroup m [] k =>
        let pc2 := k []
        let doneAfter := match prog.next pc2 τ1 with | .finish => Bool.true | _ => Bool.false
        some (e1, τ1.cell cellAddr, some (m.event, m.data), doneAfter)
      | .emitGroup _ (_ :: _) _ => none

/-! ## 1. Positive Witness: End-to-End K19 Producer Sequence -/

/-- K19 last arriver (`atom_add` returns `3 == 2 * 2 - 1`):
Step 1 emits `atom_add` on `counter_signal_buf[0]`, sets `pending = ⟨val[0], 3⟩`;
Step 2 writes back `val[0] := .of .nat 3`, evaluates `T.Cast(T.int32, val[0]) == 3` to `true`,
and emits exact `.access .store scatter_signal_buf[0] (.atomic .gpu .release)` with value `1`. -/
theorem k19_last_arriver_emits_st :
    runTwoStep (Nested.programWithUint32Guard worker0 u32Layout) (.ok k19Cursor) valAddr 3 =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 3,
        some (.access .store scatterAddr (.atomic .gpu .release), .store (.of .int 1)),
        Bool.true) := by
  rfl'

/-- K19 non-last arriver (`atom_add` returns `2 != 3`):
Step 2 writes back `val[0] := .of .nat 2`, evaluates `T.Cast(T.int32, val[0]) == 3` to `false`,
and finishes with NO `T.st` emitted. -/
theorem k19_non_last_arriver_skips_st :
    runTwoStep (Nested.programWithUint32Guard worker0 u32Layout) (.ok k19Cursor) valAddr 2 =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 2,
        none,
        Bool.true) := by
  rfl'

/-- K19 end-to-end through `Nested.threadLaunchAtWithUint32Guard`. -/
private def k19ScaleArgs : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := cta
  grid := [1]
  binders := [`bid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := [(`counter_signal_buf, u32Reg counterAddr),
              (`scatter_signal_buf, i32Reg scatterAddr),
              (`val, u32Reg valAddr)]
  signalRegion := u32Layout
  support := Ops.supportConservative

private def k19LaunchBody : List Statement :=
  [.assign (.variable `segment) (.integer 0),
   .assign (.variable `num_pid_n) (.integer 2),
   .assign (.variable `tiled_m_size) (.integer 2)] ++ k19Body

private def k19Threads : Agent → Option ScaleArgs
  | a => if a = k19ScaleArgs.threadAgent then some k19ScaleArgs else none

private def k19Plan : Ops.FillPlan := fun _ => (0, 1, 1)

theorem k19_threadLaunchAt_last_arriver (env : Dist.Launch Unit) :
    let L := Nested.threadLaunchAtWithUint32Guard k19Plan env (.single default) k19Threads
      k19LaunchBody [`counter_signal_buf]
    ((L.start k19ScaleArgs.threadAgent).bind fun pc0 =>
      runTwoStep (L.program k19ScaleArgs.threadAgent) pc0 valAddr 3) =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 3,
        some (.access .store scatterAddr (.atomic .gpu .release), .store (.of .int 1)),
        Bool.true) := by
  rfl'

/-! ## 2. Positive Witness: Indexed-Cell `T.cast(local_cnt[0], "int32")` Spelling Variant -/

/-- Indexed-cell `T.cast` spelling variant (not the pinned D4/D5 scalar-variable shape):
`local_cnt[0] = T.atom_add(...); if T.cast(local_cnt[0], "int32") == threshold - 1: T.st(...)`.
`old = 3 == 4 - 1` takes the `yes` arm and emits the release store to `done_flag[0]`. -/
theorem indexedCell_cast_last_arriver_emits_st :
    runTwoStep (Nested.programWithUint32Guard worker0 u32Layout) (.ok indexedCastCursor) localCntAddr 3 =
      some (.access .update acqRelCounterAddr (.atomic .gpu .acqRel),
        .of .nat 3,
        some (.access .store doneFlagAddr (.atomic .gpu .release), .store (.of .int 1)),
        Bool.true) := by
  rfl'

/-- Indexed-cell `T.cast` spelling variant (`old = 1 != 3`): takes the `no` arm and finishes with
no `T.st`. -/
theorem indexedCell_cast_non_last_arriver_skips_st :
    runTwoStep (Nested.programWithUint32Guard worker0 u32Layout) (.ok indexedCastCursor) localCntAddr 1 =
      some (.access .update acqRelCounterAddr (.atomic .gpu .acqRel),
        .of .nat 1,
        none,
        Bool.true) := by
  rfl'

/-! ## 3. Positive Witness: Global `uint32` Signal-Word Explicit-Cast Guard Cut -/

private def sigNames : List (Name × Expr.Scalar) :=
  [(`sig, u32Reg sigAddr),
   (`scatter_signal_buf, i32Reg scatterAddr),
   (`segment, .integer 0)]

private def sigBranchGe : Statement :=
  .branch
    (.binary .ge
      (.call `T.cast [.pos (.index `sig [.atIndex (.integer 0)]), .pos (.string "int32")])
      (.integer 2))
    [k19StStmt] []

private def sigBranchFlipped : Statement :=
  .branch
    (.binary .le
      (.integer 2)
      (.call `T.Cast [.pos (.ident `T.int32), .pos (.index `sig [.atIndex (.integer 0)])]))
    [k19StStmt] []

private def sigWhileLt : Statement :=
  .whileLoop
    (.binary .lt
      (.call `T.cast [.pos (.index `sig [.atIndex (.integer 0)]), .pos (.string "int32")])
      (.integer 2))
    []

private def sigCursor (body : List Statement) : Cursor :=
  Cursor.start ⟨.single default, sigNames, [`sig, `scatter_signal_buf], none⟩ body [`sig]

private noncomputable def probeGlobalGuard (s : Statement) (v1 v2 : MemCell) :
    Option (Emission × Except String (List Statement) × Except String (List Statement)) :=
  match (sigCursor []).resolveCutWithUint32Guard s thread0 u32Layout with
  | .ok (.emitGroup m [] k) =>
    some (m, (·.todo) <$> k [some v1], (·.todo) <$> k [some v2])
  | _ => none

/-- Global `uint32` signal guard (`if T.cast(sig[0], "int32") >= 2: T.st(...)`):
emits `.access .load sig[0] .plain`; loading `.of .nat 2` takes `yes` (`todo = [k19StStmt]`),
loading `.of .nat 1` takes `no` (`todo = []`). -/
theorem global_sig_guard_yes_and_no :
    probeGlobalGuard sigBranchGe (.of .nat 2) (.of .nat 1) =
      some (⟨thread0, .access .load sigAddr .plain, .noValue⟩,
        .ok [k19StStmt], .ok []) := by
  rfl'

/-- Flipped cast on the right-hand side (`if 2 <= T.Cast(T.int32, sig[0]): T.st(...)`):
takes `yes` on `.of .nat 2` and `no` on `.of .nat 1`. -/
theorem global_sig_guard_flipped :
    probeGlobalGuard sigBranchFlipped (.of .nat 2) (.of .nat 1) =
      some (⟨thread0, .access .load sigAddr .plain, .noValue⟩,
        .ok [k19StStmt], .ok []) := by
  rfl'

/-- Global `uint32` signal `while` guard (`while T.cast(sig[0], "int32") < 2:`):
repeats on `.of .nat 1` (`todo = [sigWhileLt]`) and exits on `.of .nat 2` (`todo = []`). -/
theorem global_sig_while_guard :
    probeGlobalGuard sigWhileLt (.of .nat 1) (.of .nat 2) =
      some (⟨thread0, .access .load sigAddr .plain, .noValue⟩,
        .ok [sigWhileLt], .ok []) := by
  rfl'

/-! ## 4. Agreement & FootprintSound Witnesses -/

private def plainBody : List Statement := [k19StStmt]
private def plainCursor : Cursor :=
  Cursor.start (k19Frame) plainBody [`counter_signal_buf]

theorem plain_cursor_agrees_with_frozen_nested :
    (Nested.programWithUint32Guard worker0 u32Layout).segment (.ok plainCursor) =
      (Nested.program worker0 u32Layout).segment (.ok plainCursor) ∧
    ∀ σ, (Nested.programWithUint32Guard worker0 u32Layout).next (.ok plainCursor) σ =
      (Nested.program worker0 u32Layout).next (.ok plainCursor) σ :=
  Nested.programWithUint32Guard_of_not_hasUint32Guard worker0 u32Layout _ (p := plainCursor)
    (by decide)

theorem k19_program_footprintSound :
    ((Nested.programWithUint32Guard worker0 u32Layout).segment (.ok k19Cursor)).FootprintSound := by
  refine Nested.programWithUint32Guard_sound (thread_allocsScoped _ _ _) u32Layout (.ok k19Cursor) ?_
  intro p hp
  cases hp
  intro n r hmem
  simp only [k19Cursor, Cursor.start, k19Frame, k19Names, u32Reg, i32Reg, List.mem_cons,
    List.not_mem_nil, or_false, Prod.mk.injEq, Expr.Scalar.region.injEq] at hmem
  rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, Worker.agent, counterAddr, cta]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, Worker.agent, scatterAddr, cta]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, Worker.agent, valAddr, cta]
  · cases h
  · cases h
  · cases h

/-! ## 5. Negative Controls (Exact Error Strings) -/

/-- Negative control 1a: upper-half `uint32` value `2^31` (`2147483648`) returned by `T.atom_add`
and written back into local `val[0]` fails closed with `"uint32 value outside signed int32 range"`. -/
theorem neg_local_uint32_upper_half :
    let pendingCur : Cursor :=
      { Cursor.start (k19Frame) [.branch k19Cond [k19StStmt] []] [`counter_signal_buf] with
        pending := some ⟨valAddr, BitVec.ofNat 32 (2^31)⟩ }
    (Nested.walkWithUint32Guard worker0 u32Layout pendingCur).run (pendingCur.frame (.single default)) =
      .error "uint32 value outside signed int32 range" := by
  rfl'

/-- Negative control 1b: upper-half `uint32` value `2^31` (`2147483648`) loaded from global
`uint32` signal `sig[0]` fails closed with `"uint32 value outside signed int32 range"`. -/
theorem neg_global_uint32_upper_half :
    match (sigCursor []).resolveCutWithUint32Guard sigBranchGe thread0 u32Layout with
    | .ok (.emitGroup _ [] k) =>
      k [some (.of .nat (2^31))] = .error "uint32 value outside signed int32 range"
    | _ => False := by
  rfl'

/-- Negative control 2a: bare uncast global `uint32` guard (`if sig[0] == 3:`) is NOT matched and
fails closed with `"uint32 guard requires an explicit conversion"`. -/
theorem neg_bare_global_uint32_guard :
    let bareStmt : Statement :=
      .branch (.binary .eq (.index `sig [.atIndex (.integer 0)]) (.integer 3)) [k19StStmt] []
    Uint32GuardCut.uint32CastGuard? (.binary .eq (.index `sig [.atIndex (.integer 0)]) (.integer 3)) =
      none ∧
    (sigCursor []).resolveCutWithUint32Guard bareStmt thread0 u32Layout =
      .error "uint32 guard requires an explicit conversion" := by
  refine ⟨rfl, ?_⟩
  rfl'

/-- Negative control 2b: bare uncast local `uint32` guard (`if val[0] == 3:`) is NOT matched and
fails closed in `Expr.read` with `"unsupported buffer element dtype"`. -/
theorem neg_bare_local_uint32_guard :
    let bareCond : Value := .binary .eq (.index `val [.atIndex (.integer 0)]) (.integer 3)
    let cur : Cursor :=
      { Cursor.start (k19Frame) [.branch bareCond [k19StStmt] []] [`counter_signal_buf] with
        pending := some ⟨valAddr, BitVec.ofNat 32 3⟩ }
    Uint32GuardCut.uint32CastGuard? bareCond = none ∧
    (Nested.walkWithUint32Guard worker0 u32Layout cur).run (cur.frame (.single default)) =
      .error "unsupported buffer element dtype" := by
  refine ⟨rfl, ?_⟩
  rfl'

/-- Negative control 3a: non-`.nat` cell stored in local `val[0]` fails closed with
`"expected a uint32 cell value"`. -/
theorem neg_local_non_nat_cell :
    let σbad := (DistState.single default).putCell valAddr (.of .int 3)
    let cur : Cursor :=
      Cursor.start (k19Frame σbad) [.branch k19Cond [k19StStmt] []] [`counter_signal_buf]
    (Nested.walkWithUint32Guard worker0 u32Layout cur).run (cur.frame σbad) =
      .error "expected a uint32 cell value" := by
  rfl'

/-- Negative control 3b: non-`.nat` cell loaded from global `sig[0]` fails closed with
`"expected a uint32 cell value"`. -/
theorem neg_global_non_nat_cell :
    match (sigCursor []).resolveCutWithUint32Guard sigBranchGe thread0 u32Layout with
    | .ok (.emitGroup _ [] k) =>
      k [some (.of .int 2)] = .error "expected a uint32 cell value"
    | _ => False := by
  rfl'

/-- Negative control 4: unsupported cast target `T.cast(val[0], "float16") == 3` is not matched
by `uint32CastGuard?` and fails closed. -/
theorem neg_unsupported_cast_target :
    let badCond : Value :=
      .binary .eq
        (.call `T.cast [.pos (.index `val [.atIndex (.integer 0)]), .pos (.string "float16")])
        (.integer 3)
    let cur : Cursor :=
      { Cursor.start (k19Frame) [.branch badCond [k19StStmt] []] [`counter_signal_buf] with
        pending := some ⟨valAddr, BitVec.ofNat 32 3⟩ }
    Uint32GuardCut.uint32CastGuard? badCond = none ∧
    (Nested.walkWithUint32Guard worker0 u32Layout cur).run (cur.frame (.single default)) =
      .error "unsupported scalar expression" := by
  refine ⟨rfl, ?_⟩
  rfl'

/-- Negative control 5: local guard on a global `uint32` buffer not declared in `signals` fails
closed with `"uint32 local guard requires a thread-private uint32 cell"`. -/
theorem neg_local_guard_on_global_buf :
    let cur : Cursor :=
      Cursor.start ⟨.single default, sigNames, [`sig, `scatter_signal_buf], none⟩ [sigBranchGe] []
    (Nested.walkWithUint32Guard worker0 u32Layout cur).run (cur.frame (.single default)) =
      .error "uint32 local guard requires a thread-private uint32 cell" := by
  rfl'

/-- Positive boundary control: maximum signed `int32` value `2^31 - 1` (`2147483647`) succeeds in
both local `Nested.walkWithUint32Guard` and global `resolveCutWithUint32Guard`, taking the `yes`
arm on exact equality (`== 2147483647`). -/
theorem pos_uint32_max_signed_boundary :
    let maxI32 : Nat := 2147483647
    let localCond : Value :=
      .binary .eq
        (.call `T.Cast [.pos (.ident `T.int32), .pos (.index `val [.atIndex (.integer 0)])])
        (.integer 2147483647)
    let localCur : Cursor :=
      { Cursor.start (k19Frame) [.branch localCond [k19StStmt] []] [`counter_signal_buf] with
        pending := some ⟨valAddr, BitVec.ofNat 32 maxI32⟩ }
    let globalStmt : Statement :=
      .branch
        (.binary .eq
          (.call `T.cast [.pos (.index `sig [.atIndex (.integer 0)]), .pos (.string "int32")])
          (.integer 2147483647))
        [k19StStmt] []
    (match (Nested.walkWithUint32Guard worker0 u32Layout localCur).run (localCur.frame (.single default)) with
     | .ok (_, rest) => rest = [k19StStmt]
     | .error _ => False) ∧
    (match (sigCursor []).resolveCutWithUint32Guard globalStmt thread0 u32Layout with
     | .ok (.emitGroup _ [] k) =>
       match k [some (.of .nat maxI32)] with
       | .ok q' => q'.todo = [k19StStmt]
       | .error _ => False
     | _ => False) := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative control 6: global `uint32` signal guard whose layout declares a signed reading fails
closed with `"uint32 conflicts with a signed signal layout"`. -/
theorem neg_global_sig_signed_layout_conflict :
    (sigCursor []).resolveCutWithUint32Guard sigBranchGe thread0 (fun _ => some .int32) =
      .error "uint32 conflicts with a signed signal layout" := by
  rfl'

/-- Negative control 7a: overflowing `int32` right-hand side (`num_pid_n = 2`,
`tiled_m_size = 2147483647` -> `num_pid_n * tiled_m_size - 1` overflows signed `int32` in
`Expr.eval`) fails closed with `"signed int32 overflow"` in both local and global guards. -/
theorem neg_rhs_int32_overflow :
    let bigNames : List (Name × Expr.Scalar) :=
      [(`counter_signal_buf, u32Reg counterAddr),
       (`scatter_signal_buf, i32Reg scatterAddr),
       (`val, u32Reg valAddr),
       (`sig, u32Reg sigAddr),
       (`segment, .integer 0),
       (`num_pid_n, .integer 2),
       (`tiled_m_size, .integer 2147483647)]
    let localCur : Cursor :=
      { Cursor.start ⟨.single default, bigNames, [`counter_signal_buf, `scatter_signal_buf, `val], none⟩
          [.branch k19Cond [k19StStmt] []] [`counter_signal_buf] with
        pending := some ⟨valAddr, BitVec.ofNat 32 3⟩ }
    let globalStmt : Statement :=
      .branch
        (.binary .eq
          (.call `T.cast [.pos (.index `sig [.atIndex (.integer 0)]), .pos (.string "int32")])
          (.binary .sub (.binary .mul (.ident `num_pid_n) (.ident `tiled_m_size)) (.integer 1)))
        [k19StStmt] []
    let globalCur : Cursor :=
      Cursor.start ⟨.single default, bigNames, [`sig, `scatter_signal_buf], none⟩ [] [`sig]
    (Nested.walkWithUint32Guard worker0 u32Layout localCur).run (localCur.frame (.single default)) =
      .error "signed int32 overflow" ∧
    globalCur.resolveCutWithUint32Guard globalStmt thread0 u32Layout =
      .error "signed int32 overflow" := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative control 7b: out-of-range `.int64 (2^31)` right-hand side fails closed with
`"rhs int64 value outside signed int32 range"` in both local and global guards. -/
theorem neg_rhs_int64_out_of_range :
    let i64Names : List (Name × Expr.Scalar) :=
      [(`val, u32Reg valAddr),
       (`sig, u32Reg sigAddr),
       (`scatter_signal_buf, i32Reg scatterAddr),
       (`segment, .integer 0),
       (`big64, .int64 2147483648)]
    let localStmt : Statement :=
      .branch
        (.binary .eq
          (.call `T.Cast [.pos (.ident `T.int32), .pos (.index `val [.atIndex (.integer 0)])])
          (.ident `big64))
        [k19StStmt] []
    let localCur : Cursor :=
      { Cursor.start ⟨.single default, i64Names, [`val, `scatter_signal_buf], none⟩ [localStmt] [] with
        pending := some ⟨valAddr, BitVec.ofNat 32 3⟩ }
    let globalStmt : Statement :=
      .branch
        (.binary .eq
          (.call `T.cast [.pos (.index `sig [.atIndex (.integer 0)]), .pos (.string "int32")])
          (.ident `big64))
        [k19StStmt] []
    let globalCur : Cursor :=
      Cursor.start ⟨.single default, i64Names, [`sig, `scatter_signal_buf], none⟩ [] [`sig]
    (Nested.walkWithUint32Guard worker0 u32Layout localCur).run (localCur.frame (.single default)) =
      .error "rhs int64 value outside signed int32 range" ∧
    globalCur.resolveCutWithUint32Guard globalStmt thread0 u32Layout =
      .error "rhs int64 value outside signed int32 range" := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-! ## 6. Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.CmpOp.eval_flip
#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.uint32CastGuard_bare_left
#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.uint32CastGuard_bare_right
#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.guardReads_eq_of_scalar
#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.evalUint32CastCond_congr
#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.evalLocalUint32CastCond_congr
#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.guardFx_sound
#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.guardSegment_sound
#axiomsClean VeriTile.TileLang.Scale.Uint32GuardCut.evalUint32CastCond_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32Guard_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32Guard_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveUint32GuardCut_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32Guard_of_not_hasUint32Guard
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithUint32Guard_of_not_hasUint32Guard
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32Guard_of_not_hasUint32Guard
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32Guard_bare_uint32_refused
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithUint32Guard_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32Guard_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32Guard_sound
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32Guard_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithUint32Guard_cut_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32Guard_run_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.nextWithUint32Guard_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithUint32Guard_of_not_hasUint32Guard
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32Guard_of_not_hasUint32Guard
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32Guard_of_not_hasUint32Guard
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.k19_last_arriver_emits_st
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.k19_non_last_arriver_skips_st
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.k19_threadLaunchAt_last_arriver
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.indexedCell_cast_last_arriver_emits_st
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.indexedCell_cast_non_last_arriver_skips_st
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.global_sig_guard_yes_and_no
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.global_sig_guard_flipped
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.global_sig_while_guard
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.plain_cursor_agrees_with_frozen_nested
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.k19_program_footprintSound
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.pos_uint32_max_signed_boundary
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_local_uint32_upper_half
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_global_uint32_upper_half
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_bare_global_uint32_guard
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_bare_local_uint32_guard
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_local_non_nat_cell
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_global_non_nat_cell
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_unsupported_cast_target
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_local_guard_on_global_buf
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_global_sig_signed_layout_conflict
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_rhs_int32_overflow
#axiomsClean VeriTile.Tests.TileScaleUint32GuardCut.neg_rhs_int64_out_of_range

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Uint32GuardCut.evalUint32CastCond_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Uint32GuardCut.evalUint32CastCond_sound
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveUint32GuardCut_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveUint32GuardCut_no_syncEdge
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32Guard_bare_uint32_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32Guard_bare_uint32_refused
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.programWithUint32Guard_sound_lib:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.programWithUint32Guard_sound_lib
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32Guard_of_not_hasUint32Guard:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32Guard_of_not_hasUint32Guard
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUint32GuardCut.k19_last_arriver_emits_st:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUint32GuardCut.k19_last_arriver_emits_st

end VeriTile.Tests.TileScaleUint32GuardCut
