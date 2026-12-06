-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/gemm_rs_threadblock_swizzle.py:43-51
-- Licence: MIT
-- Changes: transcribed to Lean; test the imported source binding in a short, explicitly scoped per-lane caller.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.WarpPrefixSource
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix

private def sig : CallSignature := { pointers := [("p", .i32)] }

/-- Retain the actual helper's scalar result and both runtime lane operands.
The first store exposes unequal contributions before the unspecified shuffle. -/
private def scan (p : RegionName) : Body :=
  with_local_jit_helpers in with_triton_signature sig in triton {
    with dl.simt_exec_region() as (lane, size):
      value = tl.cast(lane + 1, tl.int32)
      st(p + lane, value)
      result = warp_prefix_sum_kernel(value, lane, size)
      st(p + size + lane, result)
  }

mutual
private def shuffleCount : Node → Nat
  | .site s => match s.call with
    | .extra (.shuffle .up _ _ _) => 1
    | _ => 0
  | .loop _ _ b => shuffles b
  | .branch _ a b => shuffles a + shuffles b
  | _ => 0
private def shuffles : List Node → Nat
  | [] => 0
  | node :: rest => shuffleCount node + shuffles rest
end

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
theorem retainedShuffleSites (p : RegionName) : shuffles (scan p).nodes = unrollFuel := by rfl'

private def cta : Cta := ⟨0, [0]⟩
private def args (lane : Nat) : LaunchArgs where
  agent := .thread cta 0 lane
  numRanks := 1
  symmetric := fun _ => Bool.true
  wholeCta := Bool.false
  threadCount := 3
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  handoffWords := some ⟨Frontend.RegionHandoff.perCta, Frontend.RegionHandoff.perCta_separated⟩

/-- Observe the actual source's input contributions, then check the next cut
still has no numerical projection because M7 does not interpret shuffle. -/
private noncomputable def contribution (lane : Nat) : Option (Event × Option MemCell × Bool) := do
  let a := args lane
  let first ← (scan "p").start.prepare a default
  let (_, rest) ← first.next
  let second ← rest.prepare a first.evaluated.state
  let (store, after) ← second.next
  return (store.head.event, store.head.store, (after.prepare a second.evaluated.state).isNone)

set_option maxRecDepth 20000 in
set_option maxHeartbeats 6000000 in
theorem threeDistinctInputs (lane : Fin 3) : contribution lane = some
    (.access .store ⟨.global 0, "p", lane⟩ (.atomic .gpu .relaxed),
      some ⟨.int, (lane.val : Int) + 1⟩, Bool.true) := by
  fin_cases lane <;> rfl'

-- A block-scoped transfer remains a CTA collective, even when a lane
-- branch is syntactically inside a SIMT source scope.
private def blockPut (dst src : RegionName) : Body := triton {
  libshmem_device.putmem_nbi_block(tl.cast(dst, tl.pointer_type(tl.int8)),
    tl.cast(src, tl.pointer_type(tl.int8)), 4, 1)
}

private def divergentPut (dst src : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    if lane == 0 {
      libshmem_device.putmem_nbi_block(tl.cast(dst, tl.pointer_type(tl.int8)),
        tl.cast(src, tl.pointer_type(tl.int8)), 4, 1)
    }
  }
}

private def blockArgs (a : Agent) (wholeCta : Bool) : LaunchArgs :=
  { args 0 with
    agent := a
    numRanks := 2
    wholeCta := wholeCta
    collectiveReady := fun _ => Bool.true
    byteRange := fun _ addr offset count =>
      some ((List.range count).map fun i => {addr with offset := addr.offset + offset.getD 0 + i}) }

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
theorem divergentCollectiveStillRefused :
    ((blockPut "dst" "src").start.prepare (blockArgs (.cta cta) Bool.true) default).isSome = Bool.true ∧
    ((divergentPut "dst" "src").start.prepare (blockArgs (.thread cta 0 0) Bool.false) default).isNone
      = Bool.true := ⟨by rfl', by rfl'⟩

/-- error: local helper: missing argument -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_local_jit_helpers in with_triton_signature sig in triton {
    with dl.simt_exec_region() as (lane, size) {
      result = warp_prefix_sum_kernel(lane, size)
      st(p + lane, result)
    }
  }

/-- error: affine while requires a scalar counter < unchanged bound -/
#guard_msgs in
example (p : RegionName) : Body := with_triton_signature sig in triton {
  rank = dl.rank()
  i = 1
  while i < min(rank * 2, 64):
    i = i * 2
  tl.store(p, i)
}

-- The narrowly admitted source declaration cannot be reused to accept a
-- different unchecked non-affine loop or a different termination cap.
#check_failure (with_triton_params (value, lane_id, len) constexpr_args [] in triton {
  i = 1
  while i < min(len * 2, 64):
    val = __shfl_up_sync_i32(0xFFFFFFFF, value, i)
    if lane_id >= i:
      value += val
    i = i * 2
  return value
} : StatementJitFunction)

/-! ## Regression tests for #1177 (`WarpPrefix.boundedBody` integer literals & stepping) -/

/-- Caller matching the #1177 reproduction (bare `size : .nat` passed as `len`). -/
private def scanRepro (p : RegionName) : Body :=
  with_local_jit_helpers in with_triton_signature sig in triton {
    with dl.simt_exec_region() as (lane, size):
      value = tl.cast(lane + 1, tl.int32)
      result = warp_prefix_sum_kernel(value, lane, size)
      st(p + lane, result)
  }

/-- Caller passing a signed `tl.int32` length (the D2 call shape) so
`min(len * 2, 32)` is also checked with a signed LHS. -/
private def scanSignedLen (p : RegionName) : Body :=
  with_local_jit_helpers in with_triton_signature sig in triton {
    with dl.simt_exec_region() as (lane, size):
      value = tl.cast(lane + 1, tl.int32)
      slen = tl.cast(size, tl.int32)
      result = warp_prefix_sum_kernel(value, lane, slen)
      st(p + lane, result)
  }

/-- Caller passing signed `len = 0` so the outer guard evaluates to `false` and
`Cursor.prepare` steps past the initializer and guard to reach the final store. -/
private def scanZeroLen (p : RegionName) : Body :=
  with_local_jit_helpers in with_triton_signature sig in triton {
    with dl.simt_exec_region() as (lane, size):
      value = tl.cast(lane + 1, tl.int32)
      zlen = tl.full([], 0, dtype=tl.int32)
      result = warp_prefix_sum_kernel(value, lane, zlen)
      st(p + lane, result)
  }

private def opHasFloatToInt : {d : TileDType} → {sh : TileShape} → Op d sh → Bool
  | _, _, .floatToInt .. => Bool.true
  | _, _, .broadcast a _ => opHasFloatToInt a
  | _, _, .full _ a => opHasFloatToInt a
  | _, _, .withPrecision _ _ a => opHasFloatToInt a
  | _, _, .castFloat _ _ a => opHasFloatToInt a
  | _, _, .negFloat _ a => opHasFloatToInt a
  | _, _, .absFloat _ a => opHasFloatToInt a
  | _, _, .castNatToInt a => opHasFloatToInt a
  | _, _, .castIntToNat a => opHasFloatToInt a
  | _, _, .castRealToInt8 a => opHasFloatToInt a
  | _, _, .decodeFloat8E5 _ a => opHasFloatToInt a
  | _, _, .boolNot a => opHasFloatToInt a
  | _, _, .boolToInt a => opHasFloatToInt a
  | _, _, .natToReal a => opHasFloatToInt a
  | _, _, .intToReal a => opHasFloatToInt a
  | _, _, .floatToNat _ _ _ a => opHasFloatToInt a
  | _, _, .add _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .sub _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .mul _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .div _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .divRN _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .floorDiv _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .mod _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .lt _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .le _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .eq _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .gt _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .ge _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .ne _ _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .boolAnd _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .boolOr _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .ptrAdd _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .ptrSub _ a b => opHasFloatToInt a || opHasFloatToInt b
  | _, _, .where c a b => opHasFloatToInt c || opHasFloatToInt a || opHasFloatToInt b
  | _, _, .ite c a b => opHasFloatToInt c || opHasFloatToInt a || opHasFloatToInt b
  | _, _, _ => Bool.false

mutual
private def stmtHasFloatToInt : Stmt → Bool
  | .assign _ _ _ e => opHasFloatToInt e
  | .ifThen c b => opHasFloatToInt c || stmtsHasFloatToInt b
  | .ifThenElse c t e => opHasFloatToInt c || stmtsHasFloatToInt t || stmtsHasFloatToInt e
  | .forLoop _ _ b | .forRange _ _ _ _ b => stmtsHasFloatToInt b
  | .forRangeDyn _ s e t b | .forRangeInt _ s e t b =>
    opHasFloatToInt s || opHasFloatToInt e || opHasFloatToInt t || stmtsHasFloatToInt b
  | _ => Bool.false

private def stmtsHasFloatToInt : List Stmt → Bool
  | [] => Bool.false
  | s :: rest => stmtHasFloatToInt s || stmtsHasFloatToInt rest
end

mutual
private def nodeHasFloatToInt : Node → Bool
  | .code stmts => stmtsHasFloatToInt stmts
  | .site _ | .atomic .. => Bool.false
  | .loop _ _ b => nodesHasFloatToInt b
  | .branch _ t e => nodesHasFloatToInt t || nodesHasFloatToInt e

private def nodesHasFloatToInt : List Node → Bool
  | [] => Bool.false
  | n :: rest => nodeHasFloatToInt n || nodesHasFloatToInt rest
end

private def outerGuardCode (b : Body) : List Stmt :=
  match b.nodes with
  | [_, .branch _ (_ :: _ :: _ :: _ :: .code stmts :: _) _] => stmts
  | _ => []

private def innerIfStmts (b : Body) : List Stmt :=
  match b.nodes with
  | [_, .branch _ (_ :: _ :: _ :: _ :: _ :: .branch _ (_ :: _ :: .code stmts :: _) _ :: _) _] =>
    stmts
  | _ => []

private def hasIntCounterInit (stmts : List Stmt) : Bool :=
  stmts.any fun
    | .assign .int [] "vt_helper_3" (.constInt 1) => Bool.true
    | _ => Bool.false

private def hasRealCounterInit (stmts : List Stmt) : Bool :=
  stmts.any fun
    | .assign .real _ "vt_helper_3" _ => Bool.true
    | _ => Bool.false

set_option maxRecDepth 20000 in
set_option maxHeartbeats 4000000 in
/-- `i = 1` elaborates as `TileDType.int` (`Op.constInt 1`, not `.real`) and no
statement in either guard (outer `while i < min(len * 2, 32)` or inner
`if lane_id >= i:`) emits `Op.floatToInt`, for both unsigned `Nat` `len` and
signed `tl.int32` `len`. -/
theorem counter_init_is_int_and_no_floatToInt :
    hasIntCounterInit (outerGuardCode (scanRepro "p")) = Bool.true ∧
    hasRealCounterInit (outerGuardCode (scanRepro "p")) = Bool.false ∧
    hasIntCounterInit (outerGuardCode (scanSignedLen "p")) = Bool.true ∧
    nodesHasFloatToInt (scan "p").nodes = Bool.false ∧
    nodesHasFloatToInt (scanRepro "p").nodes = Bool.false ∧
    nodesHasFloatToInt (scanSignedLen "p").nodes = Bool.false :=
  ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- Concrete `BlockState` after `simt_exec_region` binds `lane` and `size`. -/
private noncomputable def concreteGuardState (laneVal sizeVal : Nat) (iVal : Int) : BlockState :=
  let s0 : BlockState := default
  let s1 := s0.setReg "__triton_dist_site1_result" .nat [] (Tile.scalar laneVal)
  let s2 := s1.setReg "__triton_dist_site2_result" .nat [] (Tile.scalar sizeVal)
  let s3 := s2.setReg "lane" .nat [] (Tile.scalar laneVal)
  let s4 := s3.setReg "size" .nat [] (Tile.scalar sizeVal)
  let s5 := s4.setReg "vt_helper_1" .nat [] (Tile.scalar laneVal)
  let s6 := s5.setReg "vt_helper_2" .nat [] (Tile.scalar sizeVal)
  let s7 := s6.setReg "vt_helper_3" .int [] (Tile.scalar iVal)
  s7

/-- Concrete `BlockState` with signed `vt_helper_2 : Int` for `scanSignedLen`. -/
private noncomputable def concreteSignedGuardState (laneVal : Nat) (slenVal iVal : Int) :
    BlockState :=
  let s0 := concreteGuardState laneVal slenVal.toNat iVal
  s0.setReg "vt_helper_2" .int [] (Tile.scalar slenVal)

private def condRegName (stmts : List Stmt) : Option RegName :=
  match stmts.getLast? with
  | some (.assign .bool [] name _) => some name
  | _ => none

private noncomputable def stepOuterGuardResult (b : Body) (s : BlockState) : Option Bool := do
  let st ← (outerGuardCode b).getLast?
  let name ← condRegName (outerGuardCode b)
  let s' ← stepStmt st s
  let tile ← s'.regs .bool [] name
  return tile.data PUnit.unit

set_option maxRecDepth 20000 in
set_option maxHeartbeats 4000000 in
private theorem outerGuard_scanRepro_eq :
    (outerGuardCode (scanRepro "p")).getLast? =
      some (.assign .bool [] "__triton_dist_control_10_condition"
        (.lt .int .nil (.ref .int [] "vt_helper_3")
          (.where
            (.lt .int .nil (.castNatToInt (.mul .nat .nil (.ref .nat [] "vt_helper_2") (.constNat 2)))
              (.constInt 32))
            (.castNatToInt (.mul .nat .nil (.ref .nat [] "vt_helper_2") (.constNat 2)))
            (.constInt 32)))) := by
  rfl'

set_option maxRecDepth 20000 in
set_option maxHeartbeats 4000000 in
private theorem outerGuard_scanSignedLen_eq :
    (outerGuardCode (scanSignedLen "p")).getLast? =
      some (.assign .bool [] "__triton_dist_control_11_condition"
        (.lt .int .nil (.ref .int [] "vt_helper_3")
          (.where
            (.lt .int .nil (.mul .int .nil (.ref .int [] "vt_helper_2") (.constInt 2))
              (.constInt 32))
            (.mul .int .nil (.ref .int [] "vt_helper_2") (.constInt 2))
            (.constInt 32)))) := by
  rfl'

set_option maxRecDepth 20000 in
set_option maxHeartbeats 4000000 in
private theorem innerIf_scanRepro_eq :
    ((innerIfStmts (scanRepro "p")).drop 1).take 2 =
      [.ifThen
        (.ge .int .nil (.castNatToInt (.ref .nat [] "vt_helper_1")) (.ref .int [] "vt_helper_3"))
        [.assign .int [] "vt_helper_0"
          (.add .int .nil (.ref .int [] "vt_helper_0") (.ref .int [] "vt_helper_4"))],
       .assign .int [] "vt_helper_3"
         (.mul .int .nil (.ref .int [] "vt_helper_3") (.constInt 2))] := by
  rfl'

/-- Stepping the outer `while i < min(len * 2, 32)` guard statement directly from
concrete `BlockState`s returns `some` with the expected boolean result (both
`true` and `false`, for both `Nat` `len` and signed `Int` `len`, including
negative signed `len`). -/
theorem outer_guard_steps_to_some :
    stepOuterGuardResult (scanRepro "p") (concreteGuardState 2 3 1) = some Bool.true ∧
    stepOuterGuardResult (scanRepro "p") (concreteGuardState 2 0 1) = some Bool.false ∧
    stepOuterGuardResult (scanSignedLen "p") (concreteSignedGuardState 2 3 1) = some Bool.true ∧
    stepOuterGuardResult (scanSignedLen "p") (concreteSignedGuardState 2 0 1) = some Bool.false ∧
    stepOuterGuardResult (scanSignedLen "p") (concreteSignedGuardState 2 (-1) 1) = some Bool.false := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [stepOuterGuardResult, condRegName, outerGuard_scanRepro_eq, concreteGuardState,
      stepStmt, evalOp, Tile.bop, Tile.cop, ComparableDType.lt, NumericDType.mul]
  · simp [stepOuterGuardResult, condRegName, outerGuard_scanRepro_eq, concreteGuardState,
      stepStmt, evalOp, Tile.bop, Tile.cop, ComparableDType.lt, NumericDType.mul]
  · simp [stepOuterGuardResult, condRegName, outerGuard_scanSignedLen_eq, concreteSignedGuardState,
      concreteGuardState, stepStmt, evalOp, Tile.bop, Tile.cop, ComparableDType.lt,
      NumericDType.mul]
  · simp [stepOuterGuardResult, condRegName, outerGuard_scanSignedLen_eq, concreteSignedGuardState,
      concreteGuardState, stepStmt, evalOp, Tile.bop, Tile.cop, ComparableDType.lt,
      NumericDType.mul]
  · simp [stepOuterGuardResult, condRegName, outerGuard_scanSignedLen_eq, concreteSignedGuardState,
      concreteGuardState, stepStmt, evalOp, Tile.bop, Tile.cop, ComparableDType.lt,
      NumericDType.mul]

/-- Regression against the #1177 reproduction's second theorem
(`repro_guard_stepStmt_none`): stepping the outer guard no longer returns `none`
on every `BlockState`. -/
theorem repro_guard_stepStmt_none_refuted :
    ¬ (∀ s : BlockState,
      (outerGuardCode (scanRepro "p")).getLast?.bind (fun st => stepStmt st s) = none) := by
  intro hall
  have hnone := hall (concreteGuardState 2 3 1)
  rw [outerGuard_scanRepro_eq] at hnone
  simp [stepStmt, evalOp, concreteGuardState, Tile.bop, Tile.cop, ComparableDType.lt,
    NumericDType.mul] at hnone

private noncomputable def stepInnerIfValue (laneVal : Nat) (valInit valShfl iVal : Int) :
    Option (Int × Int) := do
  let s0 := concreteGuardState laneVal 3 iVal
  let s1 := s0.setReg "vt_helper_0" .int [] (Tile.scalar valInit)
  let s2 := s1.setReg "vt_helper_4" .int [] (Tile.scalar valShfl)
  let s' ← stepStmts (((innerIfStmts (scanRepro "p")).drop 1).take 2) s2
  let valTile ← s'.regs .int [] "vt_helper_0"
  let iTile ← s'.regs .int [] "vt_helper_3"
  return (valTile.data PUnit.unit, iTile.data PUnit.unit)

/-- Stepping the inner `if lane_id >= i: value += val` (`WarpPrefix.lean:187`)
and `i = i * 2` statements from concrete `BlockState`s returns `some`, updates
`value` iff `lane_id >= i`, and doubles `i` as `TileDType.int` (no `Op.floatToInt`). -/
theorem inner_guard_steps_to_some :
    stepInnerIfValue 2 3 10 1 = some (13, 2) ∧
    stepInnerIfValue 0 1 10 1 = some (1, 2) := by
  constructor
  · dsimp only [stepInnerIfValue]
    rw [innerIf_scanRepro_eq]
    simp [concreteGuardState, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop,
      ComparableDType.ge, NumericDType.add, NumericDType.mul]
  · dsimp only [stepInnerIfValue]
    rw [innerIf_scanRepro_eq]
    simp [concreteGuardState, stepStmts, stepStmt, evalOp, Tile.bop, Tile.cop,
      ComparableDType.ge, NumericDType.mul]

private noncomputable def zeroLenStoreEvent (lane : Nat) : Option (Event × Option MemCell) := do
  let a := args lane
  let first ← (scanZeroLen "p").start.prepare a default
  let (_, rest) ← first.next
  let second ← rest.prepare a first.evaluated.state
  let (store, _) ← second.next
  return (store.head.event, store.head.store)

set_option maxRecDepth 20000 in
set_option maxHeartbeats 6000000 in
/-- End-to-end `Cursor.prepare` check: with signed `len = 0`, the cursor steps
through `i = 1` and the outer guard (`1 < min(0 * 2, 32)` = `false`), skips all
shuffle sites, and emits the trailing `st(p + lane, result)` with `value`. -/
theorem zero_len_cursor_reaches_final_store (lane : Fin 3) :
    zeroLenStoreEvent lane =
      some (.access .store ⟨.global 0, "p", lane⟩ (.atomic .gpu .relaxed),
        some ⟨.int, (lane.val : Int) + 1⟩) := by
  fin_cases lane <;> rfl'

#axiomsClean retainedShuffleSites
#axiomsClean threeDistinctInputs
#axiomsClean divergentCollectiveStillRefused
#axiomsClean exactFuel
#axiomsClean sourceLoop
#axiomsClean counterFitsInt32
#axiomsClean guardWidening
#axiomsClean counter_init_is_int_and_no_floatToInt
#axiomsClean outer_guard_steps_to_some
#axiomsClean repro_guard_stepStmt_none_refuted
#axiomsClean inner_guard_steps_to_some
#axiomsClean zero_len_cursor_reaches_final_store

end VeriTile.Tests.WarpPrefixSource
