import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Tests for `VeriTile.TileLang.UseSwizzle` (#1551, #102 Q4 (b)):
* Quoted TileLang kernels calling `T.use_swizzle(10)` (matching
  `examples/fusedmoe/example_fusedmoe_tilelang.py`), `order="column"`, and `enable=False`.
* Positive erasure witnesses on `2 × 1 × 1` and `2 × 2 × 1` (where `T.use_swizzle(10)` genuinely
  swaps `(1, 0, 0)` and `(0, 1, 0)`), discharging `BlockIndependent` via `DisjointFootprints`.
* Multi-panel serpentine rasterization (`panelSize = 2` on `3 × 4 × 1` and partial last panel on
  `2 × 3 × 1`), column-major swizzle, and disabled (`enable = false`) unconditional erasure.
* Negative block-dependent witness on `2 × 2 × 1` with `T.use_swizzle(10)` producing `1` vs `2`
  and refuting `BlockIndependent`. -/
namespace TileLangUseSwizzleTests
open Lean VeriTile.TileLang VeriTile.TileLang.Erase VeriTile.TileLang.UseSwizzle

/-! ### Quoted TileLang kernel and `T.use_swizzle` decoding -/

private def swizzledKernel : Program := tilelang {
  @tilelang.jit def copy_swizzled(X, Y): {
    Out = T.empty([2, 2], T.float32);
    with T.Kernel(2, 2, threads=128) as (bx, by): {
      T.use_swizzle(10);
      T.copy(X, Y)
    }; return Out
  }
}

private def swizzleVariants : Program := tilelang {
  @tilelang.jit def variants(X, Y): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=128) as bx: {
      T.use_swizzle(10);
      T.use_swizzle(2, order="column");
      T.use_swizzle(panel_size=8, enable=False);
      T.use_swizzle(0, enable=False);
      T.use_swizzle(0);
      T.use_swizzle(4, order="mlx");
      T.copy(X, Y)
    }; return Out
  }
}

private def ops? (p : Program) : Option (List TileOpCall) :=
  match p.tileOps with | .ok cs => some cs | .error _ => none

private def swizzle10Call : TileOpCall :=
  ⟨`T.use_swizzle, [(`panel_size, some (.integer 10)), (`order, none), (`enable, none)]⟩

private def copyXYCall : TileOpCall :=
  ⟨`T.copy, [(`src, some (.ident `X)), (`dst, some (.ident `Y))]⟩

#guard swizzledKernel.accepted
#guard swizzleVariants.accepted
#guard ops? swizzledKernel == some [swizzle10Call, copyXYCall]
#guard SwizzleConfig.ofCall? swizzle10Call == some ⟨10, .row, true⟩
#guard eraseUseSwizzle [swizzle10Call, copyXYCall] == [copyXYCall]

-- Variant decoding: row default, column, disabled (including panel_size = 0), rejected enabled
-- panel_size = 0, rejected Metal-only `"mlx"`, and rejected non-swizzle call.
#guard (ops? swizzleVariants).map (·.map SwizzleConfig.ofCall?) == some [
  some ⟨10, .row, true⟩,
  some ⟨2, .column, true⟩,
  some ⟨8, .row, false⟩,
  some ⟨0, .row, false⟩,
  none,
  none,
  none
]

private theorem swizzle10Call_decodes :
    SwizzleConfig.ofCall? swizzle10Call = some ⟨10, .row, true⟩ := rfl

/-! ### Schedule geometry checks: `2 × 2 × 1` swap, serpentine panels, column order, disabled -/

private def grid2x1 : GridDim := ⟨2, 1, 1⟩
private def grid2x2 : GridDim := ⟨2, 2, 1⟩
private def grid3x4 : GridDim := ⟨3, 4, 1⟩
private def grid2x3 : GridDim := ⟨2, 3, 1⟩
private def cfg10 : SwizzleConfig := ⟨10, .row, true⟩
private def cfgCol2 : SwizzleConfig := ⟨2, .column, true⟩
private def cfgRow2 : SwizzleConfig := ⟨2, .row, true⟩
private def cfgDisabled : SwizzleConfig := ⟨10, .row, false⟩

-- On `2 × 2 × 1`, `T.use_swizzle(10)` genuinely swaps `(1, 0, 0)` and `(0, 1, 0)`.
#guard gridBlocks grid2x2 == [⟨0, 0, 0⟩, ⟨1, 0, 0⟩, ⟨0, 1, 0⟩, ⟨1, 1, 0⟩]
#guard swizzledBlocks cfg10 grid2x2 == [⟨0, 0, 0⟩, ⟨0, 1, 0⟩, ⟨1, 0, 0⟩, ⟨1, 1, 0⟩]
#guard swizzledBlocks cfg10 grid2x2 != gridBlocks grid2x2

-- Multi-panel serpentine rasterization (`panelSize = 2` on `3 × 4 × 1`):
-- Panel 0 (rows 0..1) sweeps columns left-to-right (0, 1, 2);
-- Panel 1 (rows 2..3) reverses columns right-to-left (2, 1, 0).
#guard swizzledBlocks cfgRow2 grid3x4 == [
  ⟨0, 0, 0⟩, ⟨0, 1, 0⟩, ⟨1, 0, 0⟩, ⟨1, 1, 0⟩, ⟨2, 0, 0⟩, ⟨2, 1, 0⟩,
  ⟨2, 2, 0⟩, ⟨2, 3, 0⟩, ⟨1, 2, 0⟩, ⟨1, 3, 0⟩, ⟨0, 2, 0⟩, ⟨0, 3, 0⟩
]
#guard swizzledBlocks cfgRow2 grid3x4 != gridBlocks grid3x4

-- Partial last panel (`panelSize = 2` on `2 × 3 × 1`): panel 0 has stride 2,
-- panel 1 has stride 1 and still reverses columns (1, 0).
#guard swizzledBlocks cfgRow2 grid2x3 == [
  ⟨0, 0, 0⟩, ⟨0, 1, 0⟩, ⟨1, 0, 0⟩, ⟨1, 1, 0⟩,
  ⟨1, 2, 0⟩, ⟨0, 2, 0⟩
]

-- Column-major serpentine rasterization (`panelSize = 2`, `order = .column` on `3 × 4 × 1`):
-- Panel 0 (cols 0..1) sweeps rows top-to-bottom (0..3);
-- Panel 1 (col 2, partial stride 1) reverses rows bottom-to-top (3..0).
#guard swizzledBlocks cfgCol2 grid3x4 == [
  ⟨0, 0, 0⟩, ⟨1, 0, 0⟩, ⟨0, 1, 0⟩, ⟨1, 1, 0⟩, ⟨0, 2, 0⟩, ⟨1, 2, 0⟩, ⟨0, 3, 0⟩, ⟨1, 3, 0⟩,
  ⟨2, 3, 0⟩, ⟨2, 2, 0⟩, ⟨2, 1, 0⟩, ⟨2, 0, 0⟩
]

-- Disabled swizzle keeps the exact physical grid order.
#guard swizzledBlocks cfgDisabled grid3x4 == gridBlocks grid3x4

/-! ### Positive erasure witnesses via `BlockFootprint` / `DisjointFootprints` -/

/-- A block-disjoint kernel over a cell map `BlockIdx → Nat`: each block `b` writes
`b.bx + 10 * b.by_ + 1` to its own cell `b`, leaving every other cell unchanged. -/
private def disjointBlock (b : BlockIdx) (mem : BlockIdx → Nat) : BlockIdx → Nat :=
  fun a => if a = b then b.bx + 10 * b.by_ + 1 else mem a

private def disjointFootprint : BlockFootprint disjointBlock where
  reads _ _ := False
  writes b a := a = b
  frame b s a hne := by simp [disjointBlock, hne]
  reads_determine b s₁ s₂ _ a ha := by simp [disjointBlock, ha]

private theorem disjointFootprint_ok (g : GridDim) :
    DisjointFootprints disjointFootprint g := by
  intro b₁ b₂ _ _ hne a ha
  subst ha
  exact ⟨False.elim, fun h => hne h⟩

/-- Per-call meaning for `swizzledKernel`: `T.use_swizzle` is a skip at the per-block level,
and `T.copy` performs `disjointBlock b`. -/
private def disjointCallRun (b : BlockIdx) (c : TileOpCall) :
    (BlockIdx → Nat) → (BlockIdx → Nat) :=
  if c.contract == `T.use_swizzle then id else disjointBlock b

private theorem disjointCallRun_skip (b : BlockIdx) (c : TileOpCall)
    (h : c.contract = `T.use_swizzle) : disjointCallRun b c = id := by
  simp [disjointCallRun, h]

/-- Positive two-block (`2 × 1 × 1`) witness: erasing `T.use_swizzle(10)` preserves the exact
grid result for every initial memory state. -/
theorem pos_twoBlock_erasure (mem₀ : BlockIdx → Nat) :
    runGrid disjointBlock (swizzledBlocks cfg10 grid2x1) mem₀ =
      runGrid disjointBlock (gridBlocks grid2x1) mem₀ :=
  runGrid_swizzled_eq_of_disjointFootprints disjointFootprint
    (by decide) (by decide) (disjointFootprint_ok grid2x1) mem₀

/-- Positive `2 × 2 × 1` witness where `T.use_swizzle(10)` genuinely reorders `(1, 0, 0)` and
`(0, 1, 0)`: erasing `T.use_swizzle(10)` from the quoted kernel's contract calls preserves the
exact final memory state. -/
theorem pos_2x2_quoted_erasure (mem₀ : BlockIdx → Nat) :
    runGrid (fun b => Erase.runSteps (disjointCallRun b) [swizzle10Call, copyXYCall])
        (swizzledBlocks cfg10 grid2x2) mem₀ =
      runGrid (fun b => Erase.runSteps (disjointCallRun b) (eraseUseSwizzle [swizzle10Call, copyXYCall]))
        (gridBlocks grid2x2) mem₀ := by
  refine eraseUseSwizzle_runGrid_ofCall disjointCallRun disjointCallRun_skip
    swizzle10Call_decodes (by decide) [swizzle10Call, copyXYCall] ?_ mem₀
  have heq : (fun b => Erase.runSteps (disjointCallRun b)
      (eraseUseSwizzle [swizzle10Call, copyXYCall])) = disjointBlock := by
    funext b s; rfl
  rw [heq]
  exact blockIndependent_of_disjointFootprints disjointFootprint (disjointFootprint_ok grid2x2)

/-- Concrete cell values on `2 × 2 × 1`: each block writes `bx + 10 * by_ + 1` to its own cell
under both the swizzled run and the erased run. -/
theorem pos_2x2_quoted_values (mem₀ : BlockIdx → Nat) :
    let final := runGrid (fun b => Erase.runSteps (disjointCallRun b) [swizzle10Call, copyXYCall])
      (swizzledBlocks cfg10 grid2x2) mem₀
    final ⟨0, 0, 0⟩ = 1 ∧ final ⟨1, 0, 0⟩ = 2 ∧ final ⟨0, 1, 0⟩ = 11 ∧ final ⟨1, 1, 0⟩ = 12 := by
  have hsched : swizzledBlocks cfg10 grid2x2 = [⟨0, 0, 0⟩, ⟨0, 1, 0⟩, ⟨1, 0, 0⟩, ⟨1, 1, 0⟩] := by
    decide
  simp [hsched, runGrid, disjointCallRun, disjointBlock, swizzle10Call, copyXYCall]

/-- Positive witness for column-major multi-panel serpentine swizzle (`order = .column`,
`panelSize = 2` on `3 × 4 × 1`). -/
theorem pos_column_serpentine_erasure (mem₀ : BlockIdx → Nat) :
    runGrid disjointBlock (swizzledBlocks cfgCol2 grid3x4) mem₀ =
      runGrid disjointBlock (gridBlocks grid3x4) mem₀ :=
  runGrid_swizzled_eq_of_disjointFootprints disjointFootprint
    (by decide) (by decide) (disjointFootprint_ok grid3x4) mem₀

/-- Positive witness for row-major multi-panel serpentine swizzle (`order = .row`,
`panelSize = 2` on `3 × 4 × 1`). -/
theorem pos_row_serpentine_erasure (mem₀ : BlockIdx → Nat) :
    runGrid disjointBlock (swizzledBlocks cfgRow2 grid3x4) mem₀ =
      runGrid disjointBlock (gridBlocks grid3x4) mem₀ :=
  runGrid_swizzled_eq_of_disjointFootprints disjointFootprint
    (by decide) (by decide) (disjointFootprint_ok grid3x4) mem₀

/-! ### Positive witness with a non-empty read footprint (#1551, owner list 57 item 3) -/

/-- A read-then-write kernel over cells `(isOut, b)`: block `b` reads its input cell `(false, b)`
and writes `X[b] + 1` to its output cell `(true, b)`, as in `Y[b] = X[b] + 1`. -/
private def readCopyBlock (b : BlockIdx) (mem : Bool × BlockIdx → Nat) : Bool × BlockIdx → Nat :=
  fun a => if a = (true, b) then mem (false, b) + 1 else mem a

private def readCopyFootprint : BlockFootprint readCopyBlock where
  reads b a := a = (false, b)
  writes b a := a = (true, b)
  frame b s a hne := by simp [readCopyBlock, hne]
  reads_determine b s₁ s₂ h a ha := by
    subst ha; simp [readCopyBlock, h (false, b) rfl]

private theorem readCopyFootprint_ok (g : GridDim) :
    DisjointFootprints readCopyFootprint g := by
  intro b₁ b₂ _ _ hne a ha
  subst ha
  refine ⟨fun h => ?_, fun h => hne ?_⟩
  · simp [readCopyFootprint] at h
  · simpa [readCopyFootprint] using h

/-- The read footprint is not `False`: every block reads its own input cell. -/
theorem readCopyFootprint_reads_nonempty (b : BlockIdx) : readCopyFootprint.reads b (false, b) :=
  rfl

/-- The output of a block depends on the cell it reads: changing `X[(0,0,0)]` changes `Y[(0,0,0)]`. -/
example : readCopyBlock ⟨0, 0, 0⟩ (fun _ => 0) (true, ⟨0, 0, 0⟩) ≠
    readCopyBlock ⟨0, 0, 0⟩ (fun a => if a = (false, ⟨0, 0, 0⟩) then 5 else 0) (true, ⟨0, 0, 0⟩) := by
  decide

/-- Positive witness for `runGrid_swizzled_eq_of_disjointFootprints` with non-empty reads
(`order = .column`, `panelSize = 2` on `3 × 4 × 1`, partial last panel): each block reads `X[b]`
and writes `Y[b] = X[b] + 1`; the swizzled and physical grids agree for every initial memory. -/
theorem pos_column_serpentine_reads_erasure (mem₀ : Bool × BlockIdx → Nat) :
    runGrid readCopyBlock (swizzledBlocks cfgCol2 grid3x4) mem₀ =
      runGrid readCopyBlock (gridBlocks grid3x4) mem₀ :=
  runGrid_swizzled_eq_of_disjointFootprints readCopyFootprint
    (by decide) (by decide) (readCopyFootprint_ok grid3x4) mem₀

-- Concrete run: with `X[b] = bx + 10 * by`, the swizzled grid gives `Y[(2,3,0)] = 33` and leaves `X`.
#guard runGrid readCopyBlock (swizzledBlocks cfgCol2 grid3x4)
    (fun a => if a.1 then 0 else a.2.bx + 10 * a.2.by_) (true, ⟨2, 3, 0⟩) == 33
#guard runGrid readCopyBlock (swizzledBlocks cfgCol2 grid3x4)
    (fun a => if a.1 then 0 else a.2.bx + 10 * a.2.by_) (false, ⟨2, 3, 0⟩) == 32

/-! ### Negative block-dependent witness (`2 × 2 × 1` with `T.use_swizzle(10)`) -/

/-- A block-dependent kernel on a single shared scalar cell:
block `(1, 0, 0)` writes `1`, block `(0, 1, 0)` writes `2`, and all other blocks are no-ops. -/
private def depBlock (b : BlockIdx) (cell : Nat) : Nat :=
  if b == ⟨1, 0, 0⟩ then 1
  else if b == ⟨0, 1, 0⟩ then 2
  else cell

/-- With `T.use_swizzle(10)` on `2 × 2 × 1`, `(0, 1, 0)` runs before `(1, 0, 0)`, so the final
cell value is `1`; in canonical physical grid order `(1, 0, 0)` runs before `(0, 1, 0)`, so the
final cell value is `2`. -/
theorem neg_depBlock_values :
    runGrid depBlock (swizzledBlocks cfg10 grid2x2) 0 = 1 ∧
    runGrid depBlock (gridBlocks grid2x2) 0 = 2 := by
  decide

/-- Without `BlockIndependent`, erasing `T.use_swizzle(10)` changes the grid result (`1 ≠ 2`). -/
theorem neg_depBlock_swizzled_ne_grid :
    runGrid depBlock (swizzledBlocks cfg10 grid2x2) 0 ≠
      runGrid depBlock (gridBlocks grid2x2) 0 := by
  obtain ⟨h1, h2⟩ := neg_depBlock_values
  rw [h1, h2]
  decide

/-- The block-dependent kernel fails `BlockIndependent` on `2 × 2 × 1`. -/
theorem neg_depBlock_not_independent : ¬ BlockIndependent depBlock grid2x2 := by
  intro hind
  have hcomm := hind ⟨1, 0, 0⟩ ⟨0, 1, 0⟩ (by decide) (by decide) 0
  exact absurd hcomm (by decide)

/-- Even for the block-dependent kernel, a disabled `T.use_swizzle(10, enable=False)` is
unconditionally erasable. -/
theorem pos_depBlock_disabled_erasure :
    runGrid depBlock (swizzledBlocks cfgDisabled grid2x2) 0 =
      runGrid depBlock (gridBlocks grid2x2) 0 :=
  runGrid_swizzled_of_disabled depBlock rfl grid2x2 0

/-! ### Axiom and trust-assumption audits -/

#axiomsClean SwizzleConfig.ofCall?_valid
#axiomsClean rasterization2DRow_inBounds
#axiomsClean unswizzle2DRow_inBounds
#axiomsClean unswizzle2DRow_rasterization2DRow
#axiomsClean rasterization2DRow_unswizzle2DRow
#axiomsClean rasterization2DColumn_inBounds
#axiomsClean unswizzle2DColumn_inBounds
#axiomsClean unswizzle2DColumn_rasterization2DColumn
#axiomsClean rasterization2DColumn_unswizzle2DColumn
#axiomsClean swizzleBlock_inBounds
#axiomsClean unswizzleBlock_inBounds
#axiomsClean unswizzleBlock_swizzleBlock
#axiomsClean swizzleBlock_unswizzleBlock
#axiomsClean mem_gridBlocks
#axiomsClean gridBlocks_nodup
#axiomsClean swizzledBlocks_disabled
#axiomsClean swizzledBlocks_perm
#axiomsClean runGrid_swizzled_of_disabled
#axiomsClean runGrid_swizzled_eq_of_commutes
#axiomsClean runGrid_swizzled_eq
#axiomsClean blockIndependent_of_disjointFootprints
#axiomsClean runGrid_swizzled_eq_of_disjointFootprints
#axiomsClean eraseUseSwizzle_runSteps
#axiomsClean eraseUseSwizzle_runGrid_of_disabled
#axiomsClean eraseUseSwizzle_runGrid
#axiomsClean eraseUseSwizzle_runGrid_ofCall
#axiomsClean pos_twoBlock_erasure
#axiomsClean pos_2x2_quoted_erasure
#axiomsClean pos_2x2_quoted_values
#axiomsClean pos_column_serpentine_erasure
#axiomsClean pos_row_serpentine_erasure
#axiomsClean readCopyFootprint_reads_nonempty
#axiomsClean pos_column_serpentine_reads_erasure
#axiomsClean neg_depBlock_values
#axiomsClean neg_depBlock_swizzled_ne_grid
#axiomsClean neg_depBlock_not_independent
#axiomsClean pos_depBlock_disabled_erasure

#print_trust_assumptions SwizzleConfig.ofCall?_valid
#print_trust_assumptions unswizzle2DRow_rasterization2DRow
#print_trust_assumptions rasterization2DRow_unswizzle2DRow
#print_trust_assumptions unswizzle2DColumn_rasterization2DColumn
#print_trust_assumptions rasterization2DColumn_unswizzle2DColumn
#print_trust_assumptions swizzledBlocks_perm
#print_trust_assumptions runGrid_swizzled_of_disabled
#print_trust_assumptions runGrid_swizzled_eq_of_commutes
#print_trust_assumptions runGrid_swizzled_eq
#print_trust_assumptions blockIndependent_of_disjointFootprints
#print_trust_assumptions runGrid_swizzled_eq_of_disjointFootprints
#print_trust_assumptions eraseUseSwizzle_runGrid_of_disabled
#print_trust_assumptions eraseUseSwizzle_runGrid
#print_trust_assumptions eraseUseSwizzle_runGrid_ofCall
#print_trust_assumptions pos_twoBlock_erasure
#print_trust_assumptions pos_2x2_quoted_erasure
#print_trust_assumptions pos_2x2_quoted_values
#print_trust_assumptions pos_column_serpentine_erasure
#print_trust_assumptions pos_row_serpentine_erasure
#print_trust_assumptions readCopyFootprint_reads_nonempty
#print_trust_assumptions pos_column_serpentine_reads_erasure
#print_trust_assumptions neg_depBlock_values
#print_trust_assumptions neg_depBlock_swizzled_ne_grid
#print_trust_assumptions neg_depBlock_not_independent
#print_trust_assumptions pos_depBlock_disabled_erasure

end TileLangUseSwizzleTests
