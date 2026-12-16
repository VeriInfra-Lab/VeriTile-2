import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.V2FiniteLoopAdapter
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
Public client exercising the proven D2 V2 finite loop lowering adapter (#1139,
decision cj option (b)):
- exact fuel bounds for D2:426 binary search (`⌊log2 nsplits⌋ + 1 ≤ 31`) and
  D2:436 cursor loop (`nsplits - curr_task_idx₀`);
- concrete execution agreement against signed `VeriTile.Triton.stepStmt` on
  concrete multi-split inputs (including sparse zero-token splits and both
  `rank_in_row` routes) and the composed D2:424–457 loop sequence;
- all adapter-level and semantic refusal controls.
-/

namespace VeriTile.Tests.D2V2FiniteLoopAdapter

open VeriTile.Triton
open VeriTile.Bench.AllToAllVdev2DOffset.V2FiniteLoopAdapter

private def storeReg : Region .int := ⟨"symm_splits_workspace"⟩
private def outSplitsReg : Region .int := ⟨"output_splits"⟩
private def freshFuel : RegName := "__d2_v2_fuel"

/-! ## Concrete fuel-bound checks -/

theorem concrete_bsearch_fuel_bounds :
    bsearchFuel 1 = 1 ∧
    bsearchFuel 4 = 3 ∧
    bsearchFuel 5 = 3 ∧
    bsearchFuel 8 = 4 ∧
    bsearchFuel 1024 = 11 ∧
    bsearchFuel (2 ^ 31 - 1) = 31 ∧
    bsearchFuel (2 ^ 31 - 1) ≤ bsearchFixedCap := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by decide, by decide⟩

theorem concrete_cursor_fuel_bounds :
    cursorFuel 0 8 = 8 ∧
    cursorFuel 3 8 = 5 ∧
    cursorFuel 8 8 = 0 := by
  exact ⟨rfl, rfl, rfl⟩

/-! ## Concrete execution agreement: D2:426 binary search -/

/-- Concrete `store_offset` layout `[0, 3, 3, 7, 10]` at base offset `5`
(matching V2's `store_offset = symm_splits_workspace + nsplits` for `nsplits = 5`). -/
private def sampleBsearchMem : RegionName → Nat → MemCell
  | ⟨"symm_splits_workspace"⟩, 5 => MemCell.of .int 0
  | ⟨"symm_splits_workspace"⟩, 6 => MemCell.of .int 3
  | ⟨"symm_splits_workspace"⟩, 7 => MemCell.of .int 3
  | ⟨"symm_splits_workspace"⟩, 8 => MemCell.of .int 7
  | ⟨"symm_splits_workspace"⟩, 9 => MemCell.of .int 10
  | _, _ => MemCell.of .int 0

private def sampleBsearchState : BlockState :=
  let base : BlockState :=
    { mem := sampleBsearchMem
    , regs := fun _ _ _ => none
    , pids := fun _ => 0
    , undef := fun _ _ => 0 }
  ((base.setReg "left" .nat [] (Tile.scalar 0)).setReg "right" .nat [] (Tile.scalar 5)).setReg
    "start_token" .int [] (Tile.scalar 3)

private theorem sampleBsearch_read (k : Nat) (hk : k < 5) :
    sampleBsearchState.readMemValue .int (Region.cast storeReg) (5 + k) =
      match k with
      | 0 => 0
      | 1 => 3
      | 2 => 3
      | 3 => 7
      | 4 => 10
      | _ => 0 := by
  interval_cases k <;> rfl

private theorem sampleBsearch_mono : ∀ i j, i ≤ j → j < 5 →
    sampleBsearchState.readMemValue .int (Region.cast storeReg) (5 + i) ≤
    sampleBsearchState.readMemValue .int (Region.cast storeReg) (5 + j) := by
  intro i j hij hj
  have hi : i < 5 := by omega
  rw [sampleBsearch_read i hi, sampleBsearch_read j hj]
  interval_cases i <;> interval_cases j <;> try omega
  all_goals (dsimp only; decide)

/-- On `store_offset = [0, 3, 3, 7, 10]` and `start_token = 3`:
1. The adapter admits `fuel = 3 = bsearchFuel 5` and fixed cap `31`.
2. Both lowered signed `Stmt.forLoop` executions agree with `WhileLoop.BigStep`.
3. The final upper bound is uniquely `left = 3` (so `curr_task_idx = max(0, 3 - 1) = 2`). -/
theorem concrete_binarySearch_equiv_and_exact_index :
    ∃ stmtExact stmtCap sEnd sForExact sForCap,
      lowerV2WhileAdapter (.v2BinarySearch storeReg 5) (.binarySearchWithFuel 0 5 5 3 freshFuel) = .ok stmtExact ∧
      lowerV2WhileAdapter (.v2BinarySearch storeReg 5) (.binarySearchFixedCap 5 freshFuel) = .ok stmtCap ∧
      (binarySearchWhile storeReg 5).BigStep sampleBsearchState sEnd ∧
      stepStmt stmtExact sampleBsearchState = some sForExact ∧
      stepStmt stmtCap sampleBsearchState = some sForCap ∧
      AgreeExcept freshFuel sForExact sEnd ∧
      AgreeExcept freshFuel sForCap sEnd ∧
      sEnd.regs .nat [] "left" = some (Tile.scalar 3) ∧
      sForExact.regs .nat [] "left" = some (Tile.scalar 3) ∧
      sForCap.regs .nat [] "left" = some (Tile.scalar 3) := by
  have hOkExact : lowerBinarySearchAdapter storeReg 5 0 5 5 3 freshFuel =
      .ok ((binarySearchWhile storeReg 5).lowerForLoop freshFuel 3) := rfl
  have hOkCap : lowerBinarySearchFixedCapAdapter storeReg 5 5 freshFuel =
      .ok ((binarySearchWhile storeReg 5).lowerForLoop freshFuel bsearchFixedCap) := rfl
  have hL : sampleBsearchState.regs .nat [] "left" = some (Tile.scalar 0) := by
    simp [sampleBsearchState]
  have hR : sampleBsearchState.regs .nat [] "right" = some (Tile.scalar 5) := by
    simp [sampleBsearchState]
  have hSt : sampleBsearchState.regs .int [] "start_token" = some (Tile.scalar 3) := by
    simp [sampleBsearchState]
  obtain ⟨sEnd, sForExact, hBig, hRunExact, hAgreeExact, _⟩ :=
    lowerBinarySearchAdapter_sound storeReg 5 0 5 5 3 freshFuel _ hOkExact hL hR hSt
  obtain ⟨sEnd2, sForCap, hBig2, hRunCap, hAgreeCap, _⟩ :=
    lowerBinarySearchFixedCapAdapter_sound storeReg 5 5 freshFuel _ hOkCap hL hR hSt
  have hSameEnd : sEnd2 = sEnd := WhileLoop.BigStep.deterministic hBig2 hBig
  subst sEnd2
  obtain ⟨leftEnd, hLEnd, _, _, hLo, hHi⟩ :=
    binarySearch_monotone_postcondition storeReg 5 (by decide) sampleBsearch_mono hL hR hSt hBig
  have hLeftEq3 : leftEnd = 3 := by
    by_cases hlt3 : leftEnd < 3
    · have hHi2 := hHi 2 (by omega) (by decide)
      rw [sampleBsearch_read 2 (by decide)] at hHi2
      exact absurd hHi2 (by decide)
    · by_cases hgt3 : 3 < leftEnd
      · have hLo3 := hLo 3 hgt3
        rw [sampleBsearch_read 3 (by decide)] at hLo3
        exact absurd hLo3 (by decide)
      · omega
  subst hLeftEq3
  have hNe : "left" ≠ freshFuel := by decide
  refine ⟨_, _, sEnd, sForExact, sForCap, hOkExact, hOkCap, hBig, hRunExact, hRunCap,
    hAgreeExact, hAgreeCap, hLEnd, ?_, ?_⟩
  · rw [hAgreeExact.2.2.2.2 .nat [] "left" hNe, hLEnd]
  · rw [hAgreeCap.2.2.2.2 .nat [] "left" hNe, hLEnd]

/-! ## Concrete execution agreement: D2:436 cursor loop & sparse splits -/

/-- Concrete 4-split V2 workspace (`nsplits = 4`, `M = 2`):
- `store_offset` at `symm_splits_workspace + 4`: `[0, 3, 3, 7]`
- `source_offset` at `symm_splits_workspace + 8`: `[10, 20, 30, 40]`
- `output_splits` at `output_splits + 0`: `[3, 0, 4, 2]` (task 1 is sparse with 0 tokens!) -/
private def sampleCursorMem : RegionName → Nat → MemCell
  | ⟨"symm_splits_workspace"⟩, 4 => MemCell.of .int 0
  | ⟨"symm_splits_workspace"⟩, 5 => MemCell.of .int 3
  | ⟨"symm_splits_workspace"⟩, 6 => MemCell.of .int 3
  | ⟨"symm_splits_workspace"⟩, 7 => MemCell.of .int 7
  | ⟨"symm_splits_workspace"⟩, 8 => MemCell.of .int 10
  | ⟨"symm_splits_workspace"⟩, 9 => MemCell.of .int 20
  | ⟨"symm_splits_workspace"⟩, 10 => MemCell.of .int 30
  | ⟨"symm_splits_workspace"⟩, 11 => MemCell.of .int 40
  | ⟨"output_splits"⟩, 0 => MemCell.of .int 3
  | ⟨"output_splits"⟩, 1 => MemCell.of .int 0
  | ⟨"output_splits"⟩, 2 => MemCell.of .int 4
  | ⟨"output_splits"⟩, 3 => MemCell.of .int 2
  | _, _ => MemCell.of .int 0

/-- Initial state for the composed D2:424–457 concrete test (`start_token = 1`, `end_token = 8`,
`nsplits = 4`, `token_len_i64 = 16`, `token_len_bytes_i64 = 32`). -/
private def samplePipelineState : BlockState :=
  let base : BlockState :=
    { mem := sampleCursorMem
    , regs := fun _ _ _ => none
    , pids := fun _ => 0
    , undef := fun _ _ => 0 }
  (((((base.setReg "nsplits" .nat [] (Tile.scalar 4)).setReg
    "start_token" .int [] (Tile.scalar 1)).setReg
    "end_token" .int [] (Tile.scalar 8)).setReg
    "token_len_i64" .int [] (Tile.scalar 16)).setReg
    "token_len_bytes_i64" .int [] (Tile.scalar 32))

private def sampleCursorState : BlockState :=
  (samplePipelineState.setReg "curr_task_idx" .nat [] (Tile.scalar 0)).setReg
    "cur_token_pos" .int [] (Tile.scalar 1)

private theorem samplePipeline_regs :
    samplePipelineState.regs .nat [] "nsplits" = some (Tile.scalar 4) ∧
    samplePipelineState.regs .int [] "start_token" = some (Tile.scalar 1) ∧
    samplePipelineState.regs .int [] "end_token" = some (Tile.scalar 8) ∧
    samplePipelineState.regs .int [] "token_len_i64" = some (Tile.scalar 16) ∧
    samplePipelineState.regs .int [] "token_len_bytes_i64" = some (Tile.scalar 32) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    simp only [samplePipelineState, BlockState.setReg_same, BlockState.setReg_ne_name,
      ne_eq, String.reduceEq, not_false_eq_true]

/-- On the concrete sparse 4-split input (`rank_in_row = true` and `false`):
- Both static (`fuel = 4`) and dynamic (`Stmt.forRangeDyn`) cursor adapters admit
  and agree identically (modulo `freshFuel`) with `WhileLoop.BigStep`.
- The transfer-descriptor trace emits at most `4` descriptors matching
  `CursorWhileTrace` identically. -/
theorem concrete_cursor_both_routes_equiv (rankInRow : Bool) :
    ∃ stmtStatic stmtDyn sEnd sFor sDyn calls sTraceEnd,
      lowerV2WhileAdapter (.v2Cursor storeReg 4 outSplitsReg storeReg 8 rankInRow 2)
        (.cursorWithFuel 0 4 4 freshFuel) = .ok stmtStatic ∧
      lowerV2WhileAdapter (.v2Cursor storeReg 4 outSplitsReg storeReg 8 rankInRow 2)
        (.cursorDynamic 0 4 freshFuel) = .ok stmtDyn ∧
      (cursorWhile storeReg 4 outSplitsReg storeReg 8 rankInRow 2).BigStep sampleCursorState sEnd ∧
      stepStmt stmtStatic sampleCursorState = some sFor ∧
      stepStmt stmtDyn sampleCursorState = some sDyn ∧
      AgreeExcept freshFuel sFor sEnd ∧
      AgreeExcept freshFuel sDyn sEnd ∧
      CursorWhileTrace storeReg 4 outSplitsReg storeReg 8 rankInRow 2 8 16 32 4
        sampleCursorState calls sTraceEnd ∧
      cursorFuelTrace storeReg 4 outSplitsReg storeReg 8 rankInRow 2 8 16 32 4 4
        sampleCursorState = some (calls, sTraceEnd) ∧
      calls.length ≤ 4 := by
  have hOkStatic : lowerCursorAdapter storeReg 4 outSplitsReg storeReg 8 rankInRow 2 0 4 4 freshFuel =
      .ok ((cursorWhile storeReg 4 outSplitsReg storeReg 8 rankInRow 2).lowerForLoop freshFuel 4) := by
    cases rankInRow <;> rfl
  have hOkDyn : lowerCursorDynamicAdapter storeReg 4 outSplitsReg storeReg 8 rankInRow 2 0 4 freshFuel =
      .ok ((cursorWhile storeReg 4 outSplitsReg storeReg 8 rankInRow 2).lowerForRangeDyn freshFuel
        (.sub .nat .nil (.ref .nat [] "nsplits") (.ref .nat [] "curr_task_idx"))) := by
    cases rankInRow <;> rfl
  obtain ⟨hNP, _, hEndP, hTokP, hBytesP⟩ := samplePipeline_regs
  have hCur : sampleCursorState.regs .int [] "cur_token_pos" = some (Tile.scalar 1) := by
    simp [sampleCursorState]
  have hIdx : sampleCursorState.regs .nat [] "curr_task_idx" = some (Tile.scalar 0) := by
    simp [sampleCursorState]
  have hEnd : sampleCursorState.regs .int [] "end_token" = some (Tile.scalar 8) := by
    simp only [sampleCursorState, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hEndP]
  have hN : sampleCursorState.regs .nat [] "nsplits" = some (Tile.scalar 4) := by
    simp only [sampleCursorState, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hNP]
  have hTok : sampleCursorState.regs .int [] "token_len_i64" = some (Tile.scalar 16) := by
    simp only [sampleCursorState, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hTokP]
  have hBytes : sampleCursorState.regs .int [] "token_len_bytes_i64" = some (Tile.scalar 32) := by
    simp only [sampleCursorState, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hBytesP]
  obtain ⟨sEnd, sFor, hBig, hRunStatic, hAgreeFor, _⟩ :=
    lowerCursorAdapter_sound storeReg 4 outSplitsReg storeReg 8 rankInRow 2 0 4 4 freshFuel _
      hOkStatic hCur hEnd hIdx hN hTok hBytes
  obtain ⟨sEnd2, sDyn, hBig2, hRunDyn, hAgreeDyn, _⟩ :=
    lowerCursorDynamicAdapter_sound storeReg 4 outSplitsReg storeReg 8 rankInRow 2 0 4 freshFuel _
      hOkDyn hCur hEnd hIdx hN hTok hBytes
  have hSameEnd : sEnd2 = sEnd := WhileLoop.BigStep.deterministic hBig2 hBig
  subst sEnd2
  obtain ⟨calls, sTraceEnd, hTrace, hFuelTrace, hLen⟩ :=
    cursor_trace_equiv storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      hCur hEnd hIdx hN hTok hBytes (Nat.le_refl 4)
  exact ⟨_, _, sEnd, sFor, sDyn, calls, sTraceEnd, hOkStatic, hOkDyn, hBig, hRunStatic, hRunDyn,
    hAgreeFor, hAgreeDyn, hTrace, hFuelTrace, hLen⟩

/-- Exact expected 3-call descriptor list on the concrete 4-split sparse input
(`output_splits = [3, 0, 4, 2]`, `start_token = 1`, `end_token = 8`,
`token_len_i64 = 16`, `token_len_bytes_i64 = 32`, `M = 2`):
- task 0 (`[1, 3)`): `writePtr = 16`, `readPtr = 176`, `chunkSizeBytes = 64`, `peer = 0`;
- task 1 (`output_splits[1] = 0`): skipped (`valid_chunk_len = 0`);
- task 2 (`[3, 7)`): `writePtr = 48`, `readPtr = 480`, `chunkSizeBytes = 128`,
  `peer = 0` (`rank_in_row = true`) or `1` (`rank_in_row = false`);
- task 3 (`[7, 8)`): `writePtr = 112`, `readPtr = 640`, `chunkSizeBytes = 32`, `peer = 1`. -/
def expectedSampleCursorCalls (rankInRow : Bool) : List CursorGetMemCall :=
  [ ⟨0, 16, 176, 64, 0⟩
  , ⟨2, 48, 480, 128, if rankInRow then 0 else 1⟩
  , ⟨3, 112, 640, 32, 1⟩ ]

/-- Concrete descriptor-list proof (both `rank_in_row` routes): on the 4-split
sparse input, the cursor loop emits the exact 3-call descriptor list
`expectedSampleCursorCalls rankInRow` (skipping sparse task 1) and terminates
with `cur_token_pos = 8`, `curr_task_idx = 4`. -/
theorem concrete_cursor_exact_descriptors (rankInRow : Bool) :
    ∃ sTraceEnd,
      CursorWhileTrace storeReg 4 outSplitsReg storeReg 8 rankInRow 2 8 16 32 4
        sampleCursorState (expectedSampleCursorCalls rankInRow) sTraceEnd ∧
      cursorFuelTrace storeReg 4 outSplitsReg storeReg 8 rankInRow 2 8 16 32 4 4
        sampleCursorState = some (expectedSampleCursorCalls rankInRow, sTraceEnd) ∧
      sTraceEnd.regs .int [] "cur_token_pos" = some (Tile.scalar 8) ∧
      sTraceEnd.regs .nat [] "curr_task_idx" = some (Tile.scalar 4) := by
  obtain ⟨hNP, _, hEndP, hTokP, hBytesP⟩ := samplePipeline_regs
  have hCur0 : sampleCursorState.regs .int [] "cur_token_pos" = some (Tile.scalar 1) := by
    simp [sampleCursorState]
  have hIdx0 : sampleCursorState.regs .nat [] "curr_task_idx" = some (Tile.scalar 0) := by
    simp [sampleCursorState]
  have hEnd0 : sampleCursorState.regs .int [] "end_token" = some (Tile.scalar 8) := by
    simp only [sampleCursorState, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hEndP]
  have hN0 : sampleCursorState.regs .nat [] "nsplits" = some (Tile.scalar 4) := by
    simp only [sampleCursorState, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hNP]
  have hTok0 : sampleCursorState.regs .int [] "token_len_i64" = some (Tile.scalar 16) := by
    simp only [sampleCursorState, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hTokP]
  have hBytes0 : sampleCursorState.regs .int [] "token_len_bytes_i64" = some (Tile.scalar 32) := by
    simp only [sampleCursorState, BlockState.setReg_ne_name, ne_eq, String.reduceEq, not_false_eq_true, hBytesP]
  -- Step 0: task 0, cur_token_pos 1 -> 3, emits ⟨0, 16, 176, 64, 0⟩
  obtain ⟨s1, hStep0, hMem1, hEnd1, hN1, hTok1, hBytes1, hCur1, hIdx1, _⟩ :=
    cursor_step_exact storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      hCur0 hEnd0 hIdx0 hN0 hTok0 hBytes0
  have hReadMem1 : ∀ reg off,
      s1.readMemValue .int reg off = sampleCursorState.readMemValue .int reg off := fun reg off => by
    unfold BlockState.readMemValue BlockState.readMemTyped; rw [hMem1]
  have hCall0 : cursorIterCall? storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      sampleCursorState 1 8 16 32 0 = some ⟨0, 16, 176, 64, 0⟩ := by
    cases rankInRow <;> rfl
  have hCur1' : s1.regs .int [] "cur_token_pos" = some (Tile.scalar 3) := by
    rw [hCur1]; rfl
  -- Step 1: task 1 (sparse, 0 tokens), cur_token_pos 3 -> 3, skipped (none)
  obtain ⟨s2, hStep1, hMem2, hEnd2, hN2, hTok2, hBytes2, hCur2, hIdx2, _⟩ :=
    cursor_step_exact storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      hCur1' hEnd1 hIdx1 hN1 hTok1 hBytes1
  have hMem20 : s2.mem = sampleCursorState.mem := hMem2.trans hMem1
  have hCall1 : cursorIterCall? storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      s1 3 8 16 32 1 = none := by
    simp only [cursorIterCall?, hReadMem1]
    cases rankInRow <;> rfl
  have hCur2' : s2.regs .int [] "cur_token_pos" = some (Tile.scalar 3) := by
    rw [hCur2]; simp only [hReadMem1]; rfl
  -- Step 2: task 2, cur_token_pos 3 -> 7, emits ⟨2, 48, 480, 128, if rankInRow then 0 else 1⟩
  have hReadMem2 : ∀ reg off,
      s2.readMemValue .int reg off = sampleCursorState.readMemValue .int reg off := fun reg off => by
    unfold BlockState.readMemValue BlockState.readMemTyped; rw [hMem20]
  obtain ⟨s3, hStep2, hMem3, hEnd3, hN3, hTok3, hBytes3, hCur3, hIdx3, _⟩ :=
    cursor_step_exact storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      hCur2' hEnd2 hIdx2 hN2 hTok2 hBytes2
  have hMem30 : s3.mem = sampleCursorState.mem := hMem3.trans hMem20
  have hCall2 : cursorIterCall? storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      s2 3 8 16 32 2 = some ⟨2, 48, 480, 128, if rankInRow then 0 else 1⟩ := by
    simp only [cursorIterCall?, hReadMem2]
    cases rankInRow <;> rfl
  have hCur3' : s3.regs .int [] "cur_token_pos" = some (Tile.scalar 7) := by
    rw [hCur3]; simp only [hReadMem2]; rfl
  -- Step 3: task 3, cur_token_pos 7 -> 8, emits ⟨3, 112, 640, 32, 1⟩
  have hReadMem3 : ∀ reg off,
      s3.readMemValue .int reg off = sampleCursorState.readMemValue .int reg off := fun reg off => by
    unfold BlockState.readMemValue BlockState.readMemTyped; rw [hMem30]
  obtain ⟨s4, hStep3, _, _, _, _, _, hCur4, hIdx4, _⟩ :=
    cursor_step_exact storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      hCur3' hEnd3 hIdx3 hN3 hTok3 hBytes3
  have hCall3 : cursorIterCall? storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      s3 7 8 16 32 3 = some ⟨3, 112, 640, 32, 1⟩ := by
    simp only [cursorIterCall?, hReadMem3]
    cases rankInRow <;> rfl
  have hCur4' : s4.regs .int [] "cur_token_pos" = some (Tile.scalar 8) := by
    rw [hCur4]; simp only [hReadMem3]; rfl
  have hFuelEq : cursorFuelTrace storeReg 4 outSplitsReg storeReg 8 rankInRow 2 8 16 32 4 4
      sampleCursorState = some (expectedSampleCursorCalls rankInRow, s4) := by
    simp only [cursorFuelTrace, Bind.bind, Option.bind,
      hCur0, hIdx0, hStep0, hCall0,
      hCur1', hIdx1, hStep1, hCall1,
      hCur2', hIdx2, hStep2, hCall2,
      hCur3', hIdx3, hStep3, hCall3,
      Tile.scalar_data, Option.toList, expectedSampleCursorCalls]
    rfl
  obtain ⟨calls, sTraceEnd, hTrace, hFuelTrace, _⟩ :=
    cursor_trace_equiv storeReg 4 outSplitsReg storeReg 8 rankInRow 2
      hCur0 hEnd0 hIdx0 hN0 hTok0 hBytes0 (Nat.le_refl 4)
  rw [hFuelEq] at hFuelTrace
  injection hFuelTrace with hPair
  injection hPair with hCallsEq hStateEq
  subst hCallsEq
  subst hStateEq
  exact ⟨s4, hTrace, hFuelEq, hCur4', hIdx4⟩

/-- End-to-end composed D2:424–457 pipeline (`binarySearch` → `curr_task_idx/cur_token_pos` → `cursor`)
on `samplePipelineState` for both `rank_in_row = true` and `false`. -/
theorem concrete_v2_pipeline_equiv (rankInRow : Bool) :
    let sInit := (samplePipelineState.setReg "left" .nat [] (Tile.scalar 0)).setReg
      "right" .nat [] (Tile.scalar 4)
    ∃ sAfterBsearch sBeforeCursor sEnd sLowered,
      (binarySearchWhile storeReg 4).BigStep sInit sAfterBsearch ∧
      stepStmts v2BridgeStmts sAfterBsearch = some sBeforeCursor ∧
      (cursorWhile storeReg 4 outSplitsReg storeReg 8 rankInRow 2).BigStep sBeforeCursor sEnd ∧
      stepStmts (v2LoweredLoopSequence storeReg 4 outSplitsReg storeReg 8 rankInRow 2 freshFuel)
        samplePipelineState = some sLowered ∧
      AgreeExcept freshFuel sLowered sEnd := by
  obtain ⟨hNP, hStP, hEndP, hTokP, hBytesP⟩ := samplePipeline_regs
  exact v2LoopsPipeline_equiv storeReg 4 outSplitsReg storeReg 8 rankInRow 2 freshFuel (by decide)
    (by decide) (by decide) hNP hStP hEndP hTokP hBytesP

/-! ## Concrete refusal controls (adapter-level AND semantic non-exhaustion) -/

/-- Binary-search refusal controls:
1. `fuel = 3 < 4 = bsearchFuel 8` is refused by the adapter AND leaves `cond = true`.
2. `nsplits = 2 ^ 31` exceeds the fixed 31-step cap: refused by adapter AND `fuel = 31` leaves `cond = true`.
3. `nsplits = 0`, invalid range `5 > 3`, and colliding `fuelReg = "left"` are refused. -/
theorem concrete_binarySearch_refusals :
    lowerV2WhileAdapter (.v2BinarySearch storeReg 8) (.binarySearchWithFuel 0 8 8 3 freshFuel) =
      .error (.insufficientBinarySearchFuel 8 4 3) ∧
    (∃ sFor,
      stepStmt ((binarySearchWhile storeReg 8).lowerForLoop freshFuel 3) (worstCaseBsearchState 8) = some sFor ∧
      evalOp (binarySearchWhile storeReg 8).cond sFor = some (Tile.scalar true)) ∧
    lowerV2WhileAdapter (.v2BinarySearch storeReg 0) (.binarySearchFixedCap (2 ^ 31) freshFuel) =
      .error (.splitsExceedInt32Cap (2 ^ 31)) ∧
    (∃ sFor,
      stepStmt ((binarySearchWhile storeReg 0).lowerForLoop freshFuel bsearchFixedCap)
        (worstCaseBsearchState (2 ^ 31)) = some sFor ∧
      evalOp (binarySearchWhile storeReg 0).cond sFor = some (Tile.scalar true)) ∧
    lowerV2WhileAdapter (.v2BinarySearch storeReg 0) (.binarySearchWithFuel 0 0 0 1 freshFuel) =
      .error .zeroSplits ∧
    lowerV2WhileAdapter (.v2BinarySearch storeReg 0) (.binarySearchFixedCap 0 freshFuel) =
      .error .zeroSplits ∧
    lowerV2WhileAdapter (.v2BinarySearch storeReg 8) (.binarySearchWithFuel 5 3 8 4 freshFuel) =
      .error (.invalidInitialRange 5 3) ∧
    lowerV2WhileAdapter (.v2BinarySearch storeReg 8) (.binarySearchWithFuel 0 8 8 4 "left") =
      .error (.fuelRegCollision "left") := by
  refine ⟨rfl,
    binarySearch_insufficient_fuel_not_exhausted storeReg 8 freshFuel (by decide) (by decide) (by decide),
    rfl,
    binarySearch_cap31_insufficient_at_2pow31 storeReg 0 freshFuel (by decide),
    rfl, rfl, rfl, rfl⟩

/-- Cursor-loop refusal controls:
1. `fuel = 3 < 4 = cursorFuel 1 5` is refused by the adapter AND leaves `cond = true`.
2. `nsplits = 0`, `curr_task_idx = 6 > 4 = nsplits`, and colliding `fuelReg = "curr_task_idx"` are refused. -/
theorem concrete_cursor_refusals :
    lowerV2WhileAdapter (.v2Cursor storeReg 5 outSplitsReg storeReg 10 true 2)
      (.cursorWithFuel 1 5 3 freshFuel) =
      .error (.insufficientCursorFuel 1 5 4 3) ∧
    (∃ sFor,
      stepStmt ((cursorWhile storeReg 5 outSplitsReg storeReg 10 true 2).lowerForLoop freshFuel 3)
        (worstCaseCursorState 1 5) = some sFor ∧
      evalOp (cursorWhile storeReg 5 outSplitsReg storeReg 10 true 2).cond sFor = some (Tile.scalar true)) ∧
    lowerV2WhileAdapter (.v2Cursor storeReg 0 outSplitsReg storeReg 0 true 2)
      (.cursorWithFuel 0 0 1 freshFuel) =
      .error .zeroSplits ∧
    lowerV2WhileAdapter (.v2Cursor storeReg 4 outSplitsReg storeReg 8 false 2)
      (.cursorDynamic 6 4 freshFuel) =
      .error (.invalidInitialRange 6 4) ∧
    lowerV2WhileAdapter (.v2Cursor storeReg 4 outSplitsReg storeReg 8 true 2)
      (.cursorDynamic 0 4 "curr_task_idx") =
      .error (.fuelRegCollision "curr_task_idx") := by
  refine ⟨rfl,
    cursor_insufficient_fuel_not_exhausted storeReg 5 outSplitsReg storeReg 10 true 2
      freshFuel (by decide) (by decide) (by decide),
    rfl, rfl, rfl⟩

/-- Unsupported `while`-loop shape refusal controls:
- V2's host CPU polling loops (`D2:619/621`),
- mutated binary search (`left = mid`, which provably diverges under `BigStep`),
- mutated cursor loop missing `curr_task_idx += 1`,
- arbitrary non-monotone `while` loops, and
- mismatched loop/request pairs. -/
theorem concrete_unsupported_shape_refusals :
    lowerV2WhileAdapter (.cpuSpinPoll "base_ptr" (-1)) (.binarySearchFixedCap 8 freshFuel) =
      .error (.unsupportedWhileShape "D2 V2 CPU spin-polling loop is not a bounded computational loop") ∧
    lowerV2WhileAdapter (.mutatedBinarySearchNoPlusOne storeReg 0) (.binarySearchFixedCap 8 freshFuel) =
      .error (.unsupportedWhileShape "binary search requires left = mid + 1 to guarantee interval halving") ∧
    lowerV2WhileAdapter .mutatedCursorMissingIncrement (.cursorDynamic 0 8 freshFuel) =
      .error (.unsupportedWhileShape "cursor loop requires unconditional curr_task_idx += 1") ∧
    lowerV2WhileAdapter (.otherWhile "while x != 0: x = f(x)") (.cursorDynamic 0 8 freshFuel) =
      .error (.unsupportedWhileShape "while x != 0: x = f(x)") ∧
    lowerV2WhileAdapter (.v2BinarySearch storeReg 0) (.cursorDynamic 0 8 freshFuel) =
      .error (.unsupportedWhileShape "binary search loop requires a binary-search lowering request") ∧
    lowerV2WhileAdapter (.v2Cursor storeReg 4 outSplitsReg storeReg 8 true 2) (.binarySearchFixedCap 4 freshFuel) =
      .error (.unsupportedWhileShape "cursor loop requires a cursor lowering request") ∧
    (∀ sEnd, ¬ (mutatedBinarySearchNoPlusOneWhile storeReg 0).BigStep
      (((({ mem := fun _ _ => MemCell.of .int 0
          , regs := fun _ _ _ => none
          , pids := fun _ => 0
          , undef := fun _ _ => 0 } : BlockState).setReg "left" .nat [] (Tile.scalar 0)).setReg
          "right" .nat [] (Tile.scalar 1)).setReg "start_token" .int [] (Tile.scalar 0)) sEnd) := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, mutated_bsearch_left_eq_mid_nonterminating storeReg 0⟩

/-! ## Axiom and Trust-Assumption Audits -/

#axiomsClean concrete_bsearch_fuel_bounds
#axiomsClean concrete_cursor_fuel_bounds
#axiomsClean concrete_binarySearch_equiv_and_exact_index
#axiomsClean concrete_cursor_both_routes_equiv
#axiomsClean concrete_cursor_exact_descriptors
#axiomsClean concrete_v2_pipeline_equiv
#axiomsClean concrete_binarySearch_refusals
#axiomsClean concrete_cursor_refusals
#axiomsClean concrete_unsupported_shape_refusals

/--
info: Trust assumptions used by concrete_binarySearch_equiv_and_exact_index:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_binarySearch_equiv_and_exact_index

/--
info: Trust assumptions used by concrete_cursor_both_routes_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_cursor_both_routes_equiv

/--
info: Trust assumptions used by concrete_cursor_exact_descriptors:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_cursor_exact_descriptors

/--
info: Trust assumptions used by concrete_v2_pipeline_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_v2_pipeline_equiv

/--
info: Trust assumptions used by concrete_binarySearch_refusals:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_binarySearch_refusals

/--
info: Trust assumptions used by concrete_cursor_refusals:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_cursor_refusals

/--
info: Trust assumptions used by concrete_unsupported_shape_refusals:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_unsupported_shape_refusals

end VeriTile.Tests.D2V2FiniteLoopAdapter
