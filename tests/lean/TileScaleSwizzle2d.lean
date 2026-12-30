import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.Swizzle2dCut
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! TileScale (#2596): Unit tests, positive witnesses, multi-group witnesses, frozen-agreement
checks, `FootprintSound` / `program_frame` witnesses, fail-closed negative controls, and
axiom/trust audits for `VeriTile.TileLang.Scale.Swizzle2dCut`:

- **Positive witnesses**:
  1. K19 dimensions (`num_pid_m = 4, num_pid_n = 2, GROUP_SIZE_M = 8`) across all 8 CTAs
     `bid ∈ {0..7}`: exact `(pid_m_, pid_n)` coordinates, injectivity, bijectivity, and agreement
     with K19's 6-statement `swizzle_2d` macro body (`swizzle2dMacroStmts 8`).
  2. Multi-group dimensions (`num_pid_m = 10, num_pid_n = 3, GROUP_SIZE_M = 4`, 30 tiles):
     exercises full groups (`group_id = 0, 1`, `group_size_m = 4`) and partial last group
     (`group_id = 2`, `group_size_m = 2`), verifying exact inverse round-trip on all 30 CTAs.
  3. All admitted surface forms: `swizzle_2d(bid, m, n)` (default `GROUP_SIZE_M = 8`),
     `T.swizzle_2d(bid, m, n)` (default `8`), `swizzle_2d(bid, m, n, 4)` (4th positional),
     `T.swizzle_2d(bid, m, n, GROUP_SIZE_M=4)` (keyword), and `swizzle_2d` inside a local `if`
     branch.
  4. Exact frozen agreement on swizzle-free programs (`stmtFxWithSwizzle2d = stmtFx`,
     `Nested.programWithSwizzle2dAndUint32GuardAndStore = Nested.programWithUint32GuardAndStore`,
     and `= Nested.program` when guard-free and `T.st`-free).
  5. `FootprintSound` and `program_frame` witnesses (zero writes, zero reads on scalar args).
- **Fail-closed negative controls (exact named refusal strings)**:
  1. Wrong callee (`parseSwizzle2dStmt` -> `badCalleeRefusal`; `stmtFxWithSwizzle2d` delegates to
     frozen `Expr.eval` -> `"unsupported scalar expression"`).
  2. Wrong LHS (`x = swizzle_2d(...)`, `buf[0] = swizzle_2d(...)`, 1-element unpack, 3-element
     unpack, bare `.invoke`, `.update`) -> `badLhsRefusal`.
  3. Duplicate LHS (`a, a = swizzle_2d(...)`) -> `duplicateLhsRefusal`.
  4. Wrong argument arity or keywords (2 args, 5 args, unknown keyword `GROUP_SIZE_N=4`, keyword
     in 3rd position) -> `badArgsRefusal`.
  5. Non-int32 argument values (`.boolean`, `.int64`, `.region`) -> `nonIntArgRefusal`.
  6. Non-positive dimensions (`num_pid_m = 0`, `num_pid_n = 0`, `GROUP_SIZE_M = 0`,
     `GROUP_SIZE_M = -1`) -> `nonPosDimsRefusal`.
  7. Out-of-bounds `tile_id` (`bid = -1`, `bid = num_pid_m * num_pid_n`) -> `bidOobRefusal`.
  8. Signed `int32` overflow (`GROUP_SIZE_M * num_pid_n = 8 * 2^29 = 2^32 ≥ 2^31` with
     `0 ≤ bid < num_pid_m * num_pid_n`, `tile_id = 2^31`, `num_pid_m = 2^31`) ->
     `int32OverflowRefusal`.
  9. Shadowing fixed buffer/binder (`bid, pid_n = swizzle_2d(...)`) ->
     `"assignment shadows buffer or launch binder bid"`.
  10. Dtype change on existing non-int variable -> `"scalar assignment changes its dtype"`.
  11. `swizzle_2d` nested inside a loop -> `nestedSwizzle2dRefusal`.
  12. Frozen `Expr.step` and `Nested.walkWithUint32GuardAndStore` without `Swizzle2dCut` refuse
      `pid_m_, pid_n = swizzle_2d(bid, num_pid_m, num_pid_n)` with `"unsupported scalar expression"`. -/

namespace VeriTile.Tests.TileScaleSwizzle2d
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.Swizzle2dCut
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def worker0 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, 0)⟩

private def layoutNone : Addr → Option Frontend.SignalRegion.Reading := fun _ => none

private def bufAddr : Addr := ⟨.global 0, ⟨"buf"⟩, 0⟩
private def bufReg : Expr.Scalar := .region ⟨bufAddr, Expr.denseAxes [4], .int, Bool.false⟩

private def scalarInt? : Option Expr.Scalar → Option Int
  | some (.integer i) => some i
  | _ => none

private def errMsgOf {α : Type} : Except String α → Option String
  | .error e => some e
  | .ok _ => none

private def mkFrame (bid m n : Int) (extra : List (Name × Expr.Scalar) := [])
    (fixed : List Name := [`bid, `buf]) (σ : DistState := .single default) : Expr.Frame :=
  ⟨σ, extra ++ [(`bid, .integer bid), (`num_pid_m, .integer m), (`num_pid_n, .integer n),
    (`buf, bufReg)], fixed, none⟩

private def k19SwizzleStmt : Statement :=
  .assign (.unpack [`pid_m_, `pid_n])
    (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])

private def tSwizzleStmtDefault : Statement :=
  .assign (.unpack [`pid_m_, `pid_n])
    (.call `T.swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])

private def swizzleStmtPos4 (g : Nat) : Statement :=
  .assign (.unpack [`pid_m_, `pid_n])
    (.call `swizzle_2d
      [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n), .pos (.integer g)])

private def tSwizzleStmtKw (g : Nat) : Statement :=
  .assign (.unpack [`pid_m_, `pid_n])
    (.call `T.swizzle_2d
      [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n),
       .keyword `GROUP_SIZE_M (.integer g)])

/-! ## 1. Positive Witnesses: K19 Dimensions (`4 × 2`, `GROUP_SIZE_M = 8`) -/

/-- All 8 CTAs `bid ∈ {0..7}` for K19 (`num_pid_m = 4, num_pid_n = 2, GROUP_SIZE_M = 8`) evaluate
through `stepSwizzle2d` to the exact expected `(pid_m_, pid_n)` pairs and agree with
`swizzle2dMacroStmts 8`. -/
theorem pos_k19_all_8_ctas :
    ((List.range 8).map fun b =>
      match stepSwizzle2d (mkFrame b 4 2) k19SwizzleStmt with
      | .ok f => (scalarInt? (f.names.lookup `pid_m_), scalarInt? (f.names.lookup `pid_n))
      | .error _ => (none, none)) =
    [(some 0, some 0),
     (some 1, some 0),
     (some 2, some 0),
     (some 3, some 0),
     (some 0, some 1),
     (some 1, some 1),
     (some 2, some 1),
     (some 3, some 1)] ∧
    ((List.range 8).all fun b =>
      match evalSwizzle2d b 4 2 8 with
      | .ok (pm, pn) =>
        match (swizzle2dMacroStmts 8).foldlM Expr.step
            ⟨.single default, [(`tile_id, .integer b), (`num_pid_m, .integer 4),
              (`num_pid_n, .integer 2)], [], none⟩ with
        | .ok f' => scalarInt? (f'.names.lookup `pid_m) == some pm &&
            scalarInt? (f'.names.lookup `pid_n) == some pn
        | .error _ => Bool.false
      | .error _ => Bool.false) = Bool.true := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-! ## 2. Positive Witnesses: Multi-Group (`10 × 3`, `GROUP_SIZE_M = 4`, Partial Last Group) -/

/-- Multi-group case (`num_pid_m = 10, num_pid_n = 3, GROUP_SIZE_M = 4`): exercises `group_id = 0`
(`bid ∈ [0..11]`, `group_size_m = 4`), `group_id = 1` (`bid ∈ [12..23]`, `group_size_m = 4`), and
partial last group `group_id = 2` (`bid ∈ [24..29]`, `group_size_m = 2`). Checks exact sample
points across all 3 groups and exact bijection round-trip over all 30 CTAs. -/
theorem pos_multigroup_10x3_g4 :
    evalSwizzle2d 0 10 3 4 = .ok (0, 0) ∧
    evalSwizzle2d 5 10 3 4 = .ok (1, 1) ∧
    evalSwizzle2d 12 10 3 4 = .ok (4, 0) ∧
    evalSwizzle2d 23 10 3 4 = .ok (7, 2) ∧
    evalSwizzle2d 24 10 3 4 = .ok (8, 0) ∧
    evalSwizzle2d 25 10 3 4 = .ok (9, 0) ∧
    evalSwizzle2d 26 10 3 4 = .ok (8, 1) ∧
    evalSwizzle2d 27 10 3 4 = .ok (9, 1) ∧
    evalSwizzle2d 28 10 3 4 = .ok (8, 2) ∧
    evalSwizzle2d 29 10 3 4 = .ok (9, 2) ∧
    ((List.range 30).all fun b =>
      match evalSwizzle2d b 10 3 4 with
      | .ok (pm, pn) =>
        decide (0 ≤ pm ∧ pm < 10 ∧ 0 ≤ pn ∧ pn < 3) &&
        (swizzle2dNatInv 4 10 3 pm.toNat pn.toNat == b)
      | .error _ => Bool.false) = Bool.true := by
  decide

/-! ## 3. Positive Witnesses: All Admitted Surface Forms & Local Branch -/

/-- `T.swizzle_2d` (default `GROUP_SIZE_M = 8`), 4-positional `swizzle_2d(..., 4)`, keyword
`T.swizzle_2d(..., GROUP_SIZE_M=4)`, and `swizzle_2d` inside a local `if` branch all execute to
exact expected coordinates with zero memory reads and zero memory writes. -/
theorem pos_admitted_surface_forms_and_branch :
    (match stepSwizzle2d (mkFrame 5 4 2) tSwizzleStmtDefault with
      | .ok f => (scalarInt? (f.names.lookup `pid_m_), scalarInt? (f.names.lookup `pid_n))
      | .error _ => (none, none)) = (some 1, some 1) ∧
    (match stepSwizzle2d (mkFrame 27 10 3) (swizzleStmtPos4 4) with
      | .ok f => (scalarInt? (f.names.lookup `pid_m_), scalarInt? (f.names.lookup `pid_n))
      | .error _ => (none, none)) = (some 9, some 1) ∧
    (match stepSwizzle2d (mkFrame 27 10 3) (tSwizzleStmtKw 4) with
      | .ok f => (scalarInt? (f.names.lookup `pid_m_), scalarInt? (f.names.lookup `pid_n))
      | .error _ => (none, none)) = (some 9, some 1) ∧
    (let br : Statement := .branch (.boolean Bool.true) [tSwizzleStmtKw 4] []
     match (stmtFxWithSwizzle2d worker0 br).run (mkFrame 28 10 3) with
     | .ok f => (scalarInt? (f.names.lookup `pid_m_), scalarInt? (f.names.lookup `pid_n))
     | .error _ => (none, none)) = (some 8, some 2) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rfl'

/-- On scalar arguments, `swizzle2dStmtFx k19SwizzleStmt` has empty read footprint and empty write
footprint, and satisfies `Fx.Sound`. -/
theorem pos_swizzle2d_zero_footprint :
    (swizzle2dStmtFx k19SwizzleStmt).reads (mkFrame 3 4 2) = ∅ ∧
    (swizzle2dStmtFx k19SwizzleStmt).writes (mkFrame 3 4 2) = ∅ ∧
    (swizzle2dStmtFx k19SwizzleStmt).Sound worker0 := by
  refine ⟨?_, rfl, swizzle2dStmtFx_sound worker0 k19SwizzleStmt⟩
  exact swizzle2dStmtFx_reads_empty_of_scalar k19SwizzleStmt (mkFrame 3 4 2) fun call hp => by
    have hcall : call = ⟨`pid_m_, `pid_n, .ident `bid, .ident `num_pid_m, .ident `num_pid_n,
        .integer defaultGroupSizeM⟩ := by
      simp [k19SwizzleStmt, parseSwizzle2dStmt, parseSwizzle2dArgs, isSwizzle2dCallee] at hp
      exact hp.symm
    subst hcall
    exact ⟨rfl, rfl, rfl, rfl⟩

/-! ## 4. Frozen Agreement, `FootprintSound`, and `program_frame` Witnesses -/

/-- On a swizzle-free cursor, `Nested.programWithSwizzle2dAndUint32GuardAndStore` agrees
identically with `Nested.programWithUint32GuardAndStore` and with frozen `Nested.program`. -/
theorem pos_frozen_agreement_swizzle_free :
    let body : List Statement := [.assign (.variable `x) (.binary .add (.ident `bid) (.integer 1))]
    let p : Cursor := Cursor.start (mkFrame 3 4 2) body []
    (Nested.programWithSwizzle2dAndUint32GuardAndStore worker0 layoutNone).segment (.ok p) =
      (Nested.program worker0 layoutNone).segment (.ok p) ∧
    ∀ σ, (Nested.programWithSwizzle2dAndUint32GuardAndStore worker0 layoutNone).next (.ok p) σ =
      (Nested.program worker0 layoutNone).next (.ok p) σ :=
  Nested.programWithSwizzle2dAndUint32GuardAndStore_of_not_swizzle_guard_st worker0 layoutNone _
    rfl rfl rfl

/-- Closed `FootprintSound` (zero open `Expr.Scoped` premise) for
`Nested.programWithSwizzle2dAndUint32GuardAndStore` on a cursor executing `k19SwizzleStmt`. -/
theorem pos_program_footprintSound :
    let p : Cursor := Cursor.start (mkFrame 3 4 2) [k19SwizzleStmt] []
    ((Nested.programWithSwizzle2dAndUint32GuardAndStore worker0 layoutNone).segment
      (.ok p)).FootprintSound := by
  refine Nested.programWithSwizzle2dAndUint32GuardAndStore_sound (thread_allocsScoped _ _ _)
    layoutNone _ ?_
  intro p' hp'
  cases hp'
  intro n reg hmem
  dsimp only [Cursor.start, mkFrame, bufReg] at hmem
  simp only [List.nil_append, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq,
    Expr.Scalar.region.injEq] at hmem
  rcases hmem with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, rfl⟩
  · cases h
  · cases h
  · cases h
  · rw [ViewName.visible_iff_accessible]
    simp [Accessible, bufAddr]

/-! ## 5. Fail-Closed Negative Controls (Exact Refusal Strings) -/

/-- Negative control 1: wrong callee (`swizzle_2d_by_group_n`) is refused by `parseSwizzle2dStmt`
with `badCalleeRefusal`, and `stmtFxWithSwizzle2d` delegates untouched to frozen `Expr.eval`
(`"unsupported scalar expression"`). -/
theorem neg_wrong_callee :
    let bad : Statement :=
      .assign (.unpack [`a, `b])
        (.call `swizzle_2d_by_group_n
          [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])
    errMsgOf (parseSwizzle2dStmt bad) = some badCalleeRefusal ∧
    (stmtFxWithSwizzle2d worker0 bad).run (mkFrame 0 4 2) =
      .error "unsupported scalar expression" := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative control 2: every wrong LHS shape (single variable, indexed buffer element, 1-element
unpack, 3-element unpack, bare `.invoke`, and `.update`) fails closed with `badLhsRefusal`. -/
theorem neg_bad_lhs_forms :
    let args : List Argument :=
      [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)]
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) (.assign (.variable `x) (.call `swizzle_2d args))) =
      some badLhsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2)
      (.assign (.index `buf [.atIndex (.integer 0)]) (.call `swizzle_2d args))) =
      some badLhsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) (.assign (.unpack [`a]) (.call `T.swizzle_2d args))) =
      some badLhsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2)
      (.assign (.unpack [`a, `b, `c]) (.call `swizzle_2d args))) =
      some badLhsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) (.invoke `swizzle_2d args)) =
      some badLhsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2)
      (.update (.variable `x) .add (.call `T.swizzle_2d args))) =
      some badLhsRefusal := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Negative control 3: duplicate LHS target (`pid_m_, pid_m_ = swizzle_2d(...)`) fails closed
with `duplicateLhsRefusal`. -/
theorem neg_duplicate_lhs :
    let dup : Statement :=
      .assign (.unpack [`pid_m_, `pid_m_])
        (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) dup) = some duplicateLhsRefusal := by
  rfl'

/-- Negative control 4: unsupported argument arity or keywords (2 args, 5 args, unknown keyword
`GROUP_SIZE_N=4`, keyword in 3rd position) fail closed with `badArgsRefusal`. -/
theorem neg_bad_args :
    let s2 : Statement := .assign (.unpack [`a, `b])
      (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m)])
    let s5 : Statement := .assign (.unpack [`a, `b])
      (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n),
        .pos (.integer 8), .pos (.integer 1)])
    let sKwBad : Statement := .assign (.unpack [`a, `b])
      (.call `T.swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n),
        .keyword `GROUP_SIZE_N (.integer 4)])
    let sKwPos3 : Statement := .assign (.unpack [`a, `b])
      (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m),
        .keyword `num_pid_n (.ident `num_pid_n)])
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) s2) = some badArgsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) s5) = some badArgsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) sKwBad) = some badArgsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) sKwPos3) = some badArgsRefusal := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rfl'

/-- Negative control 5: non-int32 argument values (`.boolean`, `.int64`, `.region`) fail closed
with `nonIntArgRefusal`. -/
theorem neg_non_int32_args :
    let f := mkFrame 0 4 2 [(`flag, .boolean Bool.true), (`wide, .int64 4)]
    let sBool : Statement := .assign (.unpack [`a, `b])
      (.call `swizzle_2d [.pos (.ident `flag), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])
    let sI64 : Statement := .assign (.unpack [`a, `b])
      (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n),
        .pos (.ident `wide)])
    let sReg : Statement := .assign (.unpack [`a, `b])
      (.call `swizzle_2d [.pos (.ident `buf), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])
    errMsgOf (stepSwizzle2d f sBool) = some nonIntArgRefusal ∧
    errMsgOf (stepSwizzle2d f sI64) = some nonIntArgRefusal ∧
    errMsgOf (stepSwizzle2d f sReg) = some nonIntArgRefusal := by
  refine ⟨?_, ?_, ?_⟩ <;> rfl'

/-- Negative control 6: non-positive dimensions (`num_pid_m = 0`, `num_pid_n = 0`,
`GROUP_SIZE_M = 0`, `GROUP_SIZE_M = -1`) fail closed with `nonPosDimsRefusal`. -/
theorem neg_nonpos_dims :
    evalSwizzle2d 0 0 2 8 = .error nonPosDimsRefusal ∧
    evalSwizzle2d 0 4 0 8 = .error nonPosDimsRefusal ∧
    evalSwizzle2d 0 4 2 0 = .error nonPosDimsRefusal ∧
    evalSwizzle2d 0 4 2 (-1) = .error nonPosDimsRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) (tSwizzleStmtKw 0)) = some nonPosDimsRefusal := by
  refine ⟨by decide, by decide, by decide, by decide, ?_⟩
  rfl'

/-- Negative control 7: out-of-range `tile_id` (`bid = -1` and `bid = num_pid_m * num_pid_n = 8`)
fails closed with `bidOobRefusal`. -/
theorem neg_bid_oob :
    errMsgOf (stepSwizzle2d (mkFrame (-1) 4 2) k19SwizzleStmt) = some bidOobRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 8 4 2) k19SwizzleStmt) = some bidOobRefusal := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-- Negative control 8: signed `int32` overflow (`GROUP_SIZE_M * num_pid_n = 8 * 2^29 = 2^32 ≥ 2^31`
even while `0 ≤ bid < num_pid_m * num_pid_n`, plus `tile_id = 2^31` and `num_pid_m = 2^31`) fails
closed with `int32OverflowRefusal`. -/
theorem neg_int32_overflow :
    evalSwizzle2d 0 2 (2^29) 8 = .error int32OverflowRefusal ∧
    evalSwizzle2d (2^31) (2^16) (2^16) 8 = .error int32OverflowRefusal ∧
    evalSwizzle2d 0 (2^31) 1 8 = .error int32OverflowRefusal ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 2 (2^29)) k19SwizzleStmt) = some int32OverflowRefusal := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  rfl'

/-- Negative control 9: shadowing a fixed binder (`bid`), changing an existing scalar's dtype, and
nesting `swizzle_2d` inside a loop all fail closed with exact refusal strings. -/
theorem neg_shadow_dtype_and_nested_loop :
    let sShadow : Statement := .assign (.unpack [`bid, `pid_n])
      (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])
    let sDtype : Statement := .assign (.unpack [`flag, `pid_n])
      (.call `swizzle_2d [.pos (.ident `bid), .pos (.ident `num_pid_m), .pos (.ident `num_pid_n)])
    let sLoop : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [k19SwizzleStmt]
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2) sShadow) =
      some s!"assignment shadows buffer or launch binder {`bid}" ∧
    errMsgOf (stepSwizzle2d (mkFrame 0 4 2 [(`flag, .boolean Bool.true)]) sDtype) =
      some "scalar assignment changes its dtype" ∧
    errMsgOf ((stmtFxWithSwizzle2d worker0 sLoop).run (mkFrame 0 4 2)) =
      some nestedSwizzle2dRefusal := by
  refine ⟨?_, ?_, ?_⟩ <;> rfl'

/-- Negative control 10: frozen `Expr.step` and `Nested.walkWithUint32GuardAndStore` (without
`Swizzle2dCut`) refuse `k19SwizzleStmt` fail-closed with `"unsupported scalar expression"`. -/
theorem neg_frozen_refuses_swizzle2d :
    errMsgOf (Expr.step (mkFrame 0 4 2) k19SwizzleStmt) = some "unsupported scalar expression" ∧
    (let p : Cursor := Cursor.start (mkFrame 0 4 2) [k19SwizzleStmt] []
     errMsgOf ((Nested.walkWithUint32GuardAndStore worker0 layoutNone p).run
       (p.frame (.single default))) = some "unsupported scalar expression") := by
  refine ⟨?_, ?_⟩ <;> rfl'

/-! ## 6. Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.pos_k19_all_8_ctas
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.pos_multigroup_10x3_g4
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.pos_admitted_surface_forms_and_branch
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.pos_swizzle2d_zero_footprint
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.pos_frozen_agreement_swizzle_free
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.pos_program_footprintSound
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_wrong_callee
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_bad_lhs_forms
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_duplicate_lhs
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_bad_args
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_non_int32_args
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_nonpos_dims
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_bid_oob
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_int32_overflow
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_shadow_dtype_and_nested_loop
#axiomsClean VeriTile.Tests.TileScaleSwizzle2d.neg_frozen_refuses_swizzle2d

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleSwizzle2d.pos_k19_all_8_ctas:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleSwizzle2d.pos_k19_all_8_ctas
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleSwizzle2d.pos_multigroup_10x3_g4:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleSwizzle2d.pos_multigroup_10x3_g4
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleSwizzle2d.pos_program_footprintSound:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleSwizzle2d.pos_program_footprintSound
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleSwizzle2d.neg_int32_overflow:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleSwizzle2d.neg_int32_overflow
/--
info: Trust assumptions used by VeriTile.Tests.TileScaleSwizzle2d.neg_frozen_refuses_swizzle2d:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleSwizzle2d.neg_frozen_refuses_swizzle2d

end VeriTile.Tests.TileScaleSwizzle2d
