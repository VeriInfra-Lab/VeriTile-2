import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.Uint32StoreCut
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Unit tests, positive witnesses, fallback/agreement checks, `FootprintSound` /
`program_frame` witnesses, fail-closed negative controls, and axiom/trust audits for
`VeriTile.TileLang.Scale.Uint32StoreCut`:

- **Positive witnesses**:
  1. Direct `T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")` on a declared global
     `T.uint32` (`.nat`) signal word through `Cursor.resolveCutWithUint32Store` and
     `Cursor.resolveCutWithUint32GuardAndStore`, emitting
     `.access .store scatterAddr (.atomic .gpu .release)` with `.store (.of .nat 1)`.
  2. Boundary `.integer` values `0` and `2^31 - 1` (`2147483647`), negative two's-complement wrap
     probes `-1 ↦ 2^32 - 1` (`4294967295`) and `-2^31 ↦ 2^31` (`2147483648`) through
     `uint32StoreCell`, `resolveCutWithUint32Store`, `resolveCutWithUint32GuardAndStore`, and
     `Nested.programWithUint32GuardAndStore`, remote peer `dst_pe=1`, and scope/order variants
     (`scope="sys", sem="release"`, default `gpu`/`weak`).
  3. Combined K19 sync-tail producer sequence with BOTH `counter_signal_buf` and
     `scatter_signal_buf` at declared `T.uint32` (`.nat`) through
     `Nested.programWithUint32GuardAndStore` and `Nested.threadLaunchAtWithUint32GuardAndStore`
     (last arriver `old = 3` and non-last arriver `old = 2`).
  4. Exact fallback/agreement with `Uint32GuardCut` and frozen `Cursor`/`Nested` for `.int` signal
     `T.st`, `.int` non-signal `T.st`, `T.atom_add`, `T.wait_eq`, `uint32` cast guards, and
     bodies without `T.st` or `uint32` guards.
  5. `FootprintSound` and `program_frame` witnesses on `Cursor.programWithUint32Store`,
     `Cursor.programWithUint32GuardAndStore`, and `Nested.programWithUint32GuardAndStore`.
- **Negative controls (exact error strings)**:
  - `.int64` values remain refused fail-closed because `tl::st` (`ldst.h:199-212`) infers `T` from
    `value` and lowers `int64` to an 8-byte `.b64` store rather than one `uint32` cell; `.integer`
    values outside `[-2^31, 2^32)` remain refused fail-closed.
  1. Below-`int32`-min `.integer` store value `-(2^31 + 1)` (`.integer (-2147483649)`) ->
     `"uint32 T.st value outside [-2^31, 2^32)"` (and blocks the nested segment).
  2. Overflowing `.integer` store value `2^32` (`.integer 4294967296`) ->
     `"uint32 T.st value outside [-2^31, 2^32)"`.
  3. `.int64` store values (`.int64 (-1)`, `.int64 7`, `.int64 4294967295` (`2^32 - 1`),
     `.int64 4294967296` (`2^32`)) -> `"int64 T.st value lowers to a 64-bit store"` (and block
     the nested segment).
  4. Non-integer store value (`true`) -> `"expected an integer uint32 T.st value"`.
  5. Signed signal layout conflict (`fun _ => some .int32`) ->
     `"uint32 conflicts with a signed signal layout"`.
  6. Non-global `.nat` signal word (`.local`) -> `"expected a global uint32 signal word"`.
  7. Non-signal `.nat` buffer (delegates to frozen `Cursor.resolveSt`) ->
     `"expected one int32 cell"`.
  8. Frozen `Cursor.resolveCut` and `Cursor.resolveCutWithUint32Guard` without `Uint32StoreCut`
     refuse `.nat` signal `T.st` -> `"expected one int32 cell"`.
  9. Unsupported store order (`sem="acquire"`) -> `"unsupported st order or scope"`.
  10. Memory-reading store value -> `"st value reads memory"`. -/

namespace VeriTile.Tests.TileScaleUint32StoreCut
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def thread0 : Agent := .thread cta 0 0

private def worker0 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, 0)⟩

private def counterAddr : Addr := ⟨.global 0, ⟨"counter_signal_buf"⟩, 0⟩
private def scatterAddr : Addr := ⟨.global 0, ⟨"scatter_signal_buf"⟩, 0⟩
private def scatterPeer1Addr : Addr := ⟨.global 1, ⟨"scatter_signal_buf"⟩, 0⟩
private def i32SigAddr : Addr := ⟨.global 0, ⟨"i32_sig"⟩, 0⟩
private def i32DataAddr : Addr := ⟨.global 0, ⟨"i32_data"⟩, 0⟩
private def valAddr : Addr := ⟨.local cta 0, ⟨"val"⟩, 0⟩

private def u32Reg (addr : Addr) : Expr.Scalar :=
  .region ⟨addr, Expr.denseAxes [1], .nat, Bool.false⟩

private def i32Reg (addr : Addr) : Expr.Scalar :=
  .region ⟨addr, Expr.denseAxes [1], .int, Bool.false⟩

private def u32Layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def k19U32Names : List (Name × Expr.Scalar) :=
  [(`counter_signal_buf, u32Reg counterAddr),
   (`scatter_signal_buf, u32Reg scatterAddr),
   (`val, u32Reg valAddr),
   (`i32_sig, i32Reg i32SigAddr),
   (`i32_data, i32Reg i32DataAddr),
   (MemCut.ranksName, .integer 2),
   (`segment, .integer 0),
   (`num_pid_n, .integer 2),
   (`tiled_m_size, .integer 2),
   (`over_u32_int, .integer 4294967296),
   (`under_i32_int, .integer (-2147483649)),
   (`min_i32_int, .integer (-2147483648)),
   (`i64_neg_one, .int64 (-1)),
   (`i64_small, .int64 7),
   (`i64_max_u32, .int64 4294967295),
   (`i64_over_u32, .int64 4294967296)]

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

private def baseFrame (σ : DistState := .single default) : Expr.Frame :=
  ⟨σ, k19U32Names, [`counter_signal_buf, `scatter_signal_buf, `val, `i32_sig, `i32_data], none⟩

private def baseCursor (body : List Statement) (sigs : List Name := [`counter_signal_buf, `scatter_signal_buf]) :
    Cursor :=
  Cursor.start (baseFrame) body sigs

private noncomputable def stepProg (prog : AgentProgram (Except String Cursor))
    (pc : Except String Cursor) (σ : DistState) (res : List (Option MemCell)) :
    Option (Event × AccessValue × Except String Cursor) :=
  match prog.next pc σ with
  | .finish => none
  | .emitGroup m [] k => some (m.event, m.data, k res)
  | .emitGroup _ (_ :: _) _ => none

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

/-! ## 1. Positive Witnesses: Global `uint32` Signal `T.st` -/

/-- Direct `T.st` on declared `.nat` `scatter_signal_buf[segment]` succeeds through both
`resolveCutWithUint32Store` and `resolveCutWithUint32GuardAndStore`, emitting exact
`.access .store scatterAddr (.atomic .gpu .release)` with `.store (.of .nat 1)`. -/
theorem uint32_st_release_direct :
    (match (baseCursor []).resolveCutWithUint32Store k19StStmt thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 1)⟩
     | _ => False) ∧
    (match (baseCursor []).resolveCutWithUint32GuardAndStore k19StStmt thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 1)⟩
     | _ => False) := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Boundary `.integer` values `0` and `2^31 - 1` (`2147483647`) succeed and store `.of .nat 0`
and `.of .nat 2147483647`. -/
theorem uint32_st_boundaries :
    let st0 : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.integer 0),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let stMaxI32 : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.integer 2147483647),
         .keyword `scope (.string "sys"),
         .keyword `sem (.string "release")]
    (match (baseCursor []).resolveCutWithUint32Store st0 thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 0)⟩
     | _ => False) ∧
    (match (baseCursor []).resolveCutWithUint32Store stMaxI32 thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .sys .release), .store (.of .nat 2147483647)⟩
     | _ => False) := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Remote peer `dst_pe=1` and default `gpu`/`weak` lowering on `.nat` signal word. -/
theorem uint32_st_remote_peer_and_weak :
    let stPeer : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.integer 1),
         .keyword `scope (.string "sys"),
         .keyword `sem (.string "release"),
         .keyword `dst_pe (.integer 1)]
    let stWeak : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.integer 7)]
    (match (baseCursor []).resolveCutWithUint32GuardAndStore stPeer thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterPeer1Addr (.atomic .sys .release), .store (.of .nat 1)⟩
     | _ => False) ∧
    (match (baseCursor []).resolveCutWithUint32GuardAndStore stWeak thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr .plain, .store (.of .nat 7)⟩
     | _ => False) := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative `int32` two's-complement wrap probes (`-1 ↦ 2^32 - 1 = 4294967295` and
`-2^31 ↦ 2^31 = 2147483648`) through `uint32StoreCell`, `resolveCutWithUint32Store`, and
`resolveCutWithUint32GuardAndStore` (matching `tl::st` `.b32` at pin `71e7145`, `ldst.h:199-212`). -/
theorem uint32_st_neg_wrap_probes :
    let stNegOne : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.neg (.integer 1)),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let stMinI32Expr : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.binary .sub (.neg (.integer 2147483647)) (.integer 1)),
         .keyword `scope (.string "sys"),
         .keyword `sem (.string "release")]
    let stMinI32Ident : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.ident `min_i32_int),
         .keyword `scope (.string "sys"),
         .keyword `sem (.string "release")]
    Uint32StoreCut.uint32StoreCell (.integer (-1)) = .ok (.of .nat 4294967295) ∧
    Uint32StoreCut.uint32StoreCell (.integer (-2147483648)) = .ok (.of .nat 2147483648) ∧
    (match (baseCursor []).resolveCutWithUint32Store stNegOne thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 4294967295)⟩
     | _ => False) ∧
    (match (baseCursor []).resolveCutWithUint32GuardAndStore stNegOne thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 4294967295)⟩
     | _ => False) ∧
    (match (baseCursor []).resolveCutWithUint32Store stMinI32Expr thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .sys .release), .store (.of .nat 2147483648)⟩
     | _ => False) ∧
    (match (baseCursor []).resolveCutWithUint32GuardAndStore stMinI32Expr thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .sys .release), .store (.of .nat 2147483648)⟩
     | _ => False) ∧
    (match (baseCursor []).resolveCutWithUint32GuardAndStore stMinI32Ident thread0 u32Layout with
     | .ok (.emitGroup m [] _) =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .sys .release), .store (.of .nat 2147483648)⟩
     | _ => False) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Negative `int32` two's-complement wrap probes (`-1 ↦ 2^32 - 1` and `-2^31 ↦ 2^31`) through
`Nested.programWithUint32GuardAndStore` (both direct cursor and guarded K19 branch). -/
theorem uint32_st_neg_wrap_nested_program :
    let stNegOne : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
         .pos (.neg (.integer 1)),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let stMinI32 : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.ident `segment)]),
         .pos (.binary .sub (.neg (.integer 2147483647)) (.integer 1)),
         .keyword `scope (.string "sys"),
         .keyword `sem (.string "release")]
    let prog := Nested.programWithUint32GuardAndStore worker0 u32Layout
    let σ0 := DistState.single default
    (match prog.next (.ok (baseCursor [stNegOne])) σ0 with
     | .emitGroup m [] _ =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 4294967295)⟩
     | _ => False) ∧
    (match prog.next (.ok (baseCursor [stMinI32])) σ0 with
     | .emitGroup m [] _ =>
       m = ⟨thread0, .access .store scatterAddr (.atomic .sys .release), .store (.of .nat 2147483648)⟩
     | _ => False) ∧
    runTwoStep prog (.ok (baseCursor [k19AtomStmt, .branch k19Cond [stNegOne] []])) valAddr 3 =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 3,
        some (.access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 4294967295)),
        Bool.true) ∧
    runTwoStep prog (.ok (baseCursor [k19AtomStmt, .branch k19Cond [stMinI32] []])) valAddr 3 =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 3,
        some (.access .store scatterAddr (.atomic .sys .release), .store (.of .nat 2147483648)),
        Bool.true) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rfl'

/-! ## 2. Positive Witness: Combined K19 Sync Tail at Native `.nat` (`T.uint32`) -/

/-- Last arriver (`old = 3 = 2 * 2 - 1`) with BOTH `counter_signal_buf` and `scatter_signal_buf`
at `.nat` emits exact `atom_add`, writes `val[0] = .of .nat 3`, emits exact `T.st` storing
`.of .nat 1`, and finishes. -/
theorem k19_u32_last_arriver_emits_st :
    runTwoStep (Nested.programWithUint32GuardAndStore worker0 u32Layout)
        (.ok (baseCursor k19Body)) valAddr 3 =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 3,
        some (.access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 1)),
        Bool.true) := by
  rfl'

/-- Non-last arriver (`old = 2 ≠ 3`) writes `val[0] = .of .nat 2` and finishes without `T.st`. -/
theorem k19_u32_non_last_arriver_skips_st :
    runTwoStep (Nested.programWithUint32GuardAndStore worker0 u32Layout)
        (.ok (baseCursor k19Body)) valAddr 2 =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 2,
        none,
        Bool.true) := by
  rfl'

private def k19ScaleArgs : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := cta
  grid := [1]
  binders := [`bid]
  threads := [1, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := [(`counter_signal_buf, u32Reg counterAddr),
              (`scatter_signal_buf, u32Reg scatterAddr),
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

/-- Sync-tail launch witness through `Nested.threadLaunchAtWithUint32GuardAndStore` with both signal
buffers at `.nat`: last arriver (`old = 3`) emits `T.st` storing `.of .nat 1`; non-last arriver
(`old = 2`) finishes with no `T.st`. -/
theorem k19_threadLaunchAtWithUint32GuardAndStore_witness (env : Dist.Launch Unit) :
    let L := Nested.threadLaunchAtWithUint32GuardAndStore k19Plan env (.single default) k19Threads
      k19LaunchBody [`counter_signal_buf, `scatter_signal_buf]
    ((L.start k19ScaleArgs.threadAgent).bind fun pc0 =>
      runTwoStep (L.program k19ScaleArgs.threadAgent) pc0 valAddr 3) =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 3,
        some (.access .store scatterAddr (.atomic .gpu .release), .store (.of .nat 1)),
        Bool.true) ∧
    ((L.start k19ScaleArgs.threadAgent).bind fun pc0 =>
      runTwoStep (L.program k19ScaleArgs.threadAgent) pc0 valAddr 2) =
      some (.access .update counterAddr (.atomic .gpu .release),
        .of .nat 2,
        none,
        Bool.true) := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-! ## 3. Exact Fallback / Agreement, `FootprintSound`, and `program_frame` -/

/-- Exact fallback for `.int` signal `T.st`, `.int` non-signal `T.st`, `T.atom_add`, and
`T.wait_eq`: `resolveCutWithUint32Store` and `resolveCutWithUint32GuardAndStore` delegate unchanged
to frozen `Cursor.resolveCut` / `Cursor.resolveCutWithUint32Guard`. -/
theorem fallback_int_st_atom_wait :
    let q := baseCursor [] [`counter_signal_buf, `scatter_signal_buf, `i32_sig]
    let stI32Sig : Statement :=
      .invoke `T.st
        [.pos (.index `i32_sig [.atIndex (.integer 0)]),
         .pos (.integer 1),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let stI32Data : Statement :=
      .invoke `T.st
        [.pos (.index `i32_data [.atIndex (.integer 0)]),
         .pos (.integer 5)]
    let waitI32 : Statement :=
      .invoke `T.wait_eq
        [.pos (.index `i32_sig [.atIndex (.integer 0)]),
         .pos (.integer 1),
         .keyword `scope (.string "gpu"),
         .keyword `semantics (.string "acquire")]
    let lay : Addr → Option Frontend.SignalRegion.Reading :=
      fun p => if p = i32SigAddr then some .int32 else none
    q.resolveCutWithUint32Store stI32Sig thread0 lay = q.resolveCut stI32Sig thread0 lay ∧
    q.resolveCutWithUint32Store stI32Data thread0 lay = q.resolveCut stI32Data thread0 lay ∧
    q.resolveCutWithUint32GuardAndStore k19AtomStmt thread0 u32Layout =
      q.resolveCutWithUint32Guard k19AtomStmt thread0 u32Layout ∧
    q.resolveCutWithUint32GuardAndStore waitI32 thread0 lay =
      q.resolveCut waitI32 thread0 lay := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact Cursor.resolveCutWithUint32Store_of_not_uint32SignalSt _ _ _ _ rfl
  · exact Cursor.resolveCutWithUint32Store_of_not_uint32SignalSt _ _ _ _ rfl
  · exact Cursor.resolveCutWithUint32GuardAndStore_of_not_hasSt _ _ _ _ rfl
  · exact Cursor.resolveCutWithUint32GuardAndStore_of_not_hasSt _ _ _ _ rfl

/-- Cursor without `T.st` or `uint32` cast guard agrees with frozen `Nested.program`. -/
theorem plain_atom_cursor_agrees_with_frozen_nested :
    let cur := baseCursor [k19AtomStmt]
    (Nested.programWithUint32GuardAndStore worker0 u32Layout).segment (.ok cur) =
      (Nested.program worker0 u32Layout).segment (.ok cur) ∧
    ∀ σ, (Nested.programWithUint32GuardAndStore worker0 u32Layout).next (.ok cur) σ =
      (Nested.program worker0 u32Layout).next (.ok cur) σ :=
  Nested.programWithUint32GuardAndStore_of_not_guard_and_st worker0 u32Layout _
    (p := baseCursor [k19AtomStmt]) (by decide) (by decide)

private theorem baseFrame_scoped : Expr.Scoped worker0.agent k19U32Names := by
  intro n r hmem
  simp only [k19U32Names, u32Reg, i32Reg, List.mem_cons, List.not_mem_nil, or_false,
    Prod.mk.injEq, Expr.Scalar.region.injEq] at hmem
  rcases hmem with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ |
      ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ |
      ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, Worker.agent, worker0, counterAddr]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, Worker.agent, worker0, scatterAddr]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, Worker.agent, worker0, valAddr]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, Worker.agent, worker0, i32SigAddr]
  · rw [ViewName.visible_iff_accessible]; simp [Accessible, Worker.agent, worker0, i32DataAddr]
  all_goals cases h

/-- Closed `FootprintSound` for `Cursor.programWithUint32Store`,
`Cursor.programWithUint32GuardAndStore`, and `Nested.programWithUint32GuardAndStore`. -/
theorem u32Store_footprintSound :
    ((Cursor.programWithUint32Store worker0 u32Layout).segment
      (.ok (baseCursor [k19StStmt]))).FootprintSound ∧
    ((Cursor.programWithUint32GuardAndStore worker0 u32Layout).segment
      (.ok (baseCursor [k19StStmt]))).FootprintSound ∧
    ((Nested.programWithUint32GuardAndStore worker0 u32Layout).segment
      (.ok (baseCursor k19Body))).FootprintSound := by
  refine ⟨?_, ?_, ?_⟩
  · exact Cursor.programWithUint32Store_sound (thread_allocsScoped _ _ _) u32Layout _
      (fun _ hp => by cases hp; exact baseFrame_scoped)
  · exact Cursor.programWithUint32GuardAndStore_sound (thread_allocsScoped _ _ _) u32Layout _
      (fun _ hp => by cases hp; exact baseFrame_scoped)
  · exact Nested.programWithUint32GuardAndStore_sound (thread_allocsScoped _ _ _) u32Layout _
      (fun _ hp => by cases hp; exact baseFrame_scoped)

/-- Concrete `program_frame` witness for `Nested.programWithUint32GuardAndStore` on `k19Body`. -/
theorem u32Store_nested_frame_witness {σ τ σ' : DistState}
    (hrun : ((Nested.programWithUint32GuardAndStore worker0 u32Layout).segment
      (.ok (baseCursor k19Body))).run σ = some σ')
    (hag : DistState.AgreesOn
      (((Nested.programWithUint32GuardAndStore worker0 u32Layout).segment
        (.ok (baseCursor k19Body))).reads σ) σ τ)
    (hl : DistState.SameLocal worker0.agent σ τ) :
    (Nested.programWithUint32GuardAndStore worker0 u32Layout).next (.ok (baseCursor k19Body)) τ =
      (Nested.programWithUint32GuardAndStore worker0 u32Layout).next (.ok (baseCursor k19Body)) σ :=
  (Nested.programWithUint32GuardAndStore_frame (contractsSound worker0) (thread_allocsScoped _ _ _)
    baseFrame_scoped hrun hag hl).2.2.2.2

/-! ## 4. Fail-Closed Negative Controls (Exact Error Strings) -/

/-- Negative control 1: `.integer` stored value below signed `int32` minimum (`-(2^31 + 1)` =
`-2147483649`) fails closed with `"uint32 T.st value outside [-2^31, 2^32)"` and blocks the nested
segment (`segment.run = none`, `next = .finish`). -/
theorem neg_uint32_st_below_int32_min :
    let stUnder : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.ident `under_i32_int),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let prog := Nested.programWithUint32GuardAndStore worker0 u32Layout
    (baseCursor []).resolveCutWithUint32Store stUnder thread0 u32Layout =
      .error "uint32 T.st value outside [-2^31, 2^32)" ∧
    (baseCursor []).resolveCutWithUint32GuardAndStore stUnder thread0 u32Layout =
      .error "uint32 T.st value outside [-2^31, 2^32)" ∧
    (prog.segment (.ok (baseCursor [stUnder]))).run (.single default) = none ∧
    prog.next (.ok (baseCursor [stUnder])) (.single default) = .finish := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Negative control 2: overflowing `.integer` stored value `2^32` (`.integer 4294967296`) fails
closed with `"uint32 T.st value outside [-2^31, 2^32)"`. -/
theorem neg_uint32_st_overflow_value :
    let stOver : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.ident `over_u32_int),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    (baseCursor []).resolveCutWithUint32Store stOver thread0 u32Layout =
      .error "uint32 T.st value outside [-2^31, 2^32)" ∧
    (baseCursor []).resolveCutWithUint32GuardAndStore stOver thread0 u32Layout =
      .error "uint32 T.st value outside [-2^31, 2^32)" := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative control 3: `.int64` stored values (`.int64 (-1)`, `.int64 7`, `.int64 4294967295`
(`2^32 - 1`), and `.int64 4294967296` (`2^32`)) fail closed with
`"int64 T.st value lowers to a 64-bit store"` through `resolveCutWithUint32GuardAndStore` and block
the nested segment (`segment.run = none`, `next = .finish`), because `tl::st` (`ldst.h:199-212`)
lowers `int64` to an 8-byte `.b64` store rather than one `uint32` cell. -/
theorem neg_uint32_st_int64_refused :
    let stI64NegOne : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.ident `i64_neg_one),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let stI64Small : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.ident `i64_small),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let stI64Max : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.ident `i64_max_u32),
         .keyword `scope (.string "sys"),
         .keyword `sem (.string "release")]
    let stI64Over : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.ident `i64_over_u32),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    let prog := Nested.programWithUint32GuardAndStore worker0 u32Layout
    (baseCursor []).resolveCutWithUint32GuardAndStore stI64NegOne thread0 u32Layout =
      .error "int64 T.st value lowers to a 64-bit store" ∧
    (baseCursor []).resolveCutWithUint32GuardAndStore stI64Small thread0 u32Layout =
      .error "int64 T.st value lowers to a 64-bit store" ∧
    (baseCursor []).resolveCutWithUint32GuardAndStore stI64Max thread0 u32Layout =
      .error "int64 T.st value lowers to a 64-bit store" ∧
    (baseCursor []).resolveCutWithUint32GuardAndStore stI64Over thread0 u32Layout =
      .error "int64 T.st value lowers to a 64-bit store" ∧
    (prog.segment (.ok (baseCursor [stI64NegOne]))).run (.single default) = none ∧
    prog.next (.ok (baseCursor [stI64NegOne])) (.single default) = .finish ∧
    (prog.segment (.ok (baseCursor [stI64Small]))).run (.single default) = none ∧
    prog.next (.ok (baseCursor [stI64Small])) (.single default) = .finish ∧
    (prog.segment (.ok (baseCursor [stI64Max]))).run (.single default) = none ∧
    prog.next (.ok (baseCursor [stI64Max])) (.single default) = .finish ∧
    (prog.segment (.ok (baseCursor [stI64Over]))).run (.single default) = none ∧
    prog.next (.ok (baseCursor [stI64Over])) (.single default) = .finish := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Negative control 4: non-integer stored value (`true`) fails closed with
`"expected an integer uint32 T.st value"`. -/
theorem neg_uint32_st_non_integer_value :
    let stBool : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.boolean Bool.true),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    (baseCursor []).resolveCutWithUint32Store stBool thread0 u32Layout =
      .error "expected an integer uint32 T.st value" := by
  rfl'

/-- Negative control 5: signed signal-region layout conflict fails closed with
`"uint32 conflicts with a signed signal layout"`. -/
theorem neg_uint32_st_signed_layout_conflict :
    (baseCursor []).resolveCutWithUint32Store k19StStmt thread0 (fun _ => some .int32) =
      .error "uint32 conflicts with a signed signal layout" := by
  rfl'

/-- Negative control 6: non-global `.nat` signal word (`.local`) fails closed with
`"expected a global uint32 signal word"`. -/
theorem neg_uint32_st_non_global :
    let stLocal : Statement :=
      .invoke `T.st
        [.pos (.index `val [.atIndex (.integer 0)]),
         .pos (.integer 1),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    (baseCursor [] [`val]).resolveCutWithUint32Store stLocal thread0 u32Layout =
      .error "expected a global uint32 signal word" := by
  rfl'

/-- Negative control 7: non-signal `.nat` buffer delegates to frozen `Cursor.resolveSt` and fails
closed with `"expected one int32 cell"`. -/
theorem neg_uint32_st_non_signal_refused :
    (baseCursor [] [`counter_signal_buf]).resolveCutWithUint32Store k19StStmt thread0 u32Layout =
      .error "expected one int32 cell" := by
  rfl'

/-- Negative control 8: frozen `Cursor.resolveCut` and `Cursor.resolveCutWithUint32Guard` WITHOUT
`Uint32StoreCut` refuse `.nat` signal `T.st` with `"expected one int32 cell"`. -/
theorem neg_without_uint32StoreCut_refuses_nat_st :
    (baseCursor []).resolveCut k19StStmt thread0 u32Layout =
      .error "expected one int32 cell" ∧
    (baseCursor []).resolveCutWithUint32Guard k19StStmt thread0 u32Layout =
      .error "expected one int32 cell" := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative control 9: unsupported store order (`sem="acquire"`) fails closed with
`"unsupported st order or scope"`. -/
theorem neg_uint32_st_bad_order :
    let stBadOrder : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.integer 1),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "acquire")]
    (baseCursor []).resolveCutWithUint32Store stBadOrder thread0 u32Layout =
      .error "unsupported st order or scope" := by
  rfl'

/-- Negative control 10: memory-reading `T.st` value fails closed with `"st value reads memory"`. -/
theorem neg_uint32_st_reads_memory :
    let stMemVal : Statement :=
      .invoke `T.st
        [.pos (.index `scatter_signal_buf [.atIndex (.integer 0)]),
         .pos (.index `i32_data [.atIndex (.integer 0)]),
         .keyword `scope (.string "gpu"),
         .keyword `sem (.string "release")]
    (baseCursor []).resolveCutWithUint32Store stMemVal thread0 u32Layout =
      .error "st value reads memory" := by
  rfl'

/-! ## 5. Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_ok_nat
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_neg_wrap
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_neg_one
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_min_int32
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_lt
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_ge
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_int64_refused
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_eq_signalCell_int32
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_eq_signalCell
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_sound
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.isUint32SignalSt_false_of_not_hasUint32Signal
#axiomsClean VeriTile.TileLang.Scale.Uint32StoreCut.hasStList_append
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveUint32St_emit
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWith_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32Store_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32Store_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32Store_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32GuardAndStore_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32GuardAndStore_sound
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32GuardAndStore_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32Store_of_not_st
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32Store_of_not_uint32SignalSt
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32GuardAndStore_of_not_st
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32GuardAndStore_of_not_uint32SignalSt
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32Store_of_not_hasSt
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithUint32GuardAndStore_of_not_hasSt
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithUint32GuardAndStore_of_not_hasUint32Signal
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithUint32Store_of_not_hasSt
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithUint32GuardAndStore_of_not_hasSt
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32Store_of_not_hasSt
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithUint32GuardAndStore_of_not_hasSt
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithUint32GuardAndStore_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32GuardAndStore_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32GuardAndStore_sound
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32GuardAndStore_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32GuardAndStore_program
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithUint32GuardAndStore_cut_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32GuardAndStore_run_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.nextWithUint32GuardAndStore_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32GuardAndStore_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithUint32GuardAndStore_of_not_hasSt
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32GuardAndStore_of_not_hasSt
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithUint32GuardAndStore_of_not_guard_and_st
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32GuardAndStore_of_not_guard_and_st
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_release_direct
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_boundaries
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_remote_peer_and_weak
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_neg_wrap_probes
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_neg_wrap_nested_program
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.k19_u32_last_arriver_emits_st
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.k19_u32_non_last_arriver_skips_st
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.k19_threadLaunchAtWithUint32GuardAndStore_witness
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.fallback_int_st_atom_wait
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.plain_atom_cursor_agrees_with_frozen_nested
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.u32Store_footprintSound
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.u32Store_nested_frame_witness
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_below_int32_min
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_overflow_value
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_int64_refused
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_non_integer_value
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_signed_layout_conflict
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_non_global
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_non_signal_refused
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_without_uint32StoreCut_refuses_nat_st
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_bad_order
#axiomsClean VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_reads_memory

/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_sound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_sound
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.resolveUint32St_emit:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.resolveUint32St_emit
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Cursor.programWithUint32Store_frame:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Cursor.programWithUint32Store_frame
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.programWithUint32GuardAndStore_frame:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.programWithUint32GuardAndStore_frame
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32GuardAndStore_of_not_guard_and_st:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Nested.threadLaunchAtWithUint32GuardAndStore_of_not_guard_and_st
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_neg_wrap:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_neg_wrap
/--
info: Trust assumptions used by VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_int64_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.TileLang.Scale.Uint32StoreCut.uint32StoreCell_int64_refused
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_neg_wrap_probes:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_neg_wrap_probes
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_neg_wrap_nested_program:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUint32StoreCut.uint32_st_neg_wrap_nested_program
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUint32StoreCut.k19_u32_last_arriver_emits_st:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUint32StoreCut.k19_u32_last_arriver_emits_st
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_below_int32_min:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_below_int32_min
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_int64_refused:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleUint32StoreCut.neg_uint32_st_int64_refused

end VeriTile.Tests.TileScaleUint32StoreCut
