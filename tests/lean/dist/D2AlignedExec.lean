import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExec

/-! # D2:125–133, a 32×16 client of the compiled loop (#1530)

Sixteen ranks, 32 experts per rank, all split counts one. Warp zero enters
with five phase-one shuffles, five phase-two shuffles and the lane-id step
already charged. This test supplies that prefix rather than executing it. -/

namespace VeriTile.Tests.D2AlignedExec
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open VeriTile.Bench.AllToAllVdev2DOffset
open OffsetLayout ScanExtract AlignedRows AlignedExec
open private visitNodes visitWork Advance Advance.more from VeriTile.Dist.Frontend.TritonDist.Segments

abbrev route : Route := ⟨16, 32, Bool.true⟩
def ones (_ _ : Nat) := 1
abbrev batch := initial 16 (route.outSplits ones 0)
def storage := v1SourceStorage .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
def pc : Cursor := { work := [], wholeSimt := Bool.true, warpStep := 11 }

/-- At each broadcast lane k includes 16 extra cells for every earlier row. -/
def oracle (padding : Int) : WarpPremiseOracle where
  laneId := fun _ t _ => t % 32
  shuffle := fun kind id _ step =>
    match kind with
    | .index => if id = 114 then (16 + padding) * ((step - 11 : Nat) : Int) + 16 else 0
    | _ => 0

private theorem onesPrefix (r : Nat) :
    Route.exclScan (total 16 (route.outSplits ones 0)) r = 16 * r := by
  induction r with
  | zero => rfl
  | succ r ih =>
    rw [Route.exclScan, ih, Nat.mul_succ]
    rfl

private theorem value (k : Nat) (hk : k ≤ 32) (l : Fin 32) :
    rows 32 (oracle 16) 114 11 batch k l =
      16 * ((l.val + 1 : Nat) : Int) + 16 * (min k (l.val + 1) : Nat) := by
  induction k with
  | zero =>
    simp only [rows, batch, initial, onesPrefix, Nat.cast_mul]
    omega
  | succ k ih =>
    rw [rows, dif_pos (by omega : k < 32)]
    simp only [shift, majorAlignShflStep, if_true]
    rw [ih (by omega)]
    simp only [oracle, if_true, alignRowEnd, Nat.cast_ofNat]
    split <;> omega

theorem full_valid : Valid 32 (oracle 16) 114 11 batch 32 := by
  refine { count := le_rfl, range := ?_, index := ?_ }
  · intro k hk l
    rw [value k hk.le]
    unfold ScanI32.FitsI32
    omega
  · intro k hk _ l
    rw [value k hk.le]
    simp only [oracle, if_true]
    omega

def entry (l : Fin 32) : Prefix :=
  let s : BlockState := default
  let s := s.setReg (ctrl Bool.false ++ "_start") .int [] (Tile.scalar (0 : Int))
  let s := s.setReg (ctrl Bool.false ++ "_stop") .int [] (Tile.scalar (32 : Int))
  let s := s.setReg (ctrl Bool.false ++ "_step") .nat [] (Tile.scalar 1)
  let s := s.setReg (reg Bool.false "i") .int [] (Tile.scalar (0 : Int))
  let s := s.setReg (reg Bool.false "num_tiles_per_row") .int [] (Tile.scalar (1 : Int))
  let s := s.setReg (reg Bool.false "lane_id") .nat [] (Tile.scalar l.val)
  ⟨s.setReg (reg Bool.false "prefix_inclusive") .int [] (Tile.scalar (batch l)), []⟩

theorem ready (l : Fin 32) : Entry Bool.false l (batch l) (entry l).state := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩ <;>
    simp [entry, reg, ctrl, scanLayout, BlockState.setReg]

theorem batch_offsets :
    outputFits 32 16 ∧ partialFits 32 16 ∧
    ∃ ends : Fin 32 → Int,
      (∀ l, ∃ out : Prefix, visitNodes (args ⟨0, [0]⟩ 16 (oracle 16) l)
          [AlignedExtract.rowEndLoop (scanLayout Bool.false) 32 32 storage] (entry l) pc =
          some (Advance.more out { pc with warpStep := 43 }) ∧
        out.state.regs .int [] (reg Bool.false "prefix_inclusive") = some (Tile.scalar (ends l))) ∧
      ∀ j < 512, offset ends 16 (route.outSplits ones 0) j =
        (route.localOffSpec 32 ones 0 j : Int) :=
  executed_one_batch route ones 0 (b := Bool.false) (A := 32) (oracle 16) storage pc
    (by decide) (by decide) (by decide) full_valid entry ready

/-- The last lane exits with the padded 1024, not the raw 512. -/
theorem padded_end :
    ∃ out : Prefix, visitNodes (args ⟨0, [0]⟩ 16 (oracle 16) 31)
      [AlignedExtract.rowEndLoop (scanLayout Bool.false) 32 32 storage] (entry 31) pc =
      some (Advance.more out { pc with warpStep := 43 }) ∧
    out.state.regs .int [] (reg Bool.false "prefix_inclusive") = some (Tile.scalar (1024 : Int)) := by
  obtain ⟨out, hv, hl⟩ := visitNodes_rowEndLoop (b := Bool.false) (A := 32) (width := 16)
    (x := route.outSplits ones 0) (l := 31) ⟨0, [0]⟩ 16 (oracle 16) storage pc
    (by decide) full_valid (entry 31) (ready 31)
  have h := hl.val
  change out.state.regs .int [] (reg Bool.false "prefix_inclusive") =
    some (Tile.scalar (rows 32 (oracle 16) 114 11 batch 32 31)) at h
  rw [value 32 le_rfl] at h
  exact ⟨out, hv, h⟩

/-- Through the public cursor, the isolated row-end loop has no further
event. The final prefix includes all 32 padding adjustments. -/
theorem prepared_cursor :
    ∃ cut : CutResult,
      Cursor.prepare { pc with work := [.code
          [AlignedExtract.rowEndLoop (scanLayout Bool.false) 32 32 storage]] }
        (args ⟨0, [0]⟩ 16 (oracle 16) 31) (entry 31).state = some cut ∧
      cut.next = none ∧ cut.evaluated.state.regs .int [] (reg Bool.false "prefix_inclusive") =
        some (Tile.scalar (1024 : Int)) := by
  obtain ⟨out, hv, hr⟩ := padded_end
  refine ⟨⟨out, none⟩, ?_, rfl, hr⟩
  have hwork : visitWork (args ⟨0, [0]⟩ 16 (oracle 16) 31) [.code
      [AlignedExtract.rowEndLoop (scanLayout Bool.false) 32 32 storage]] (entry 31) pc =
      some ⟨out, none⟩ := by
    simp [visitWork, hv]
  simpa [Cursor.prepare, Cursor.enter, pc, entry, args, Agent.cta?, Agent.rankOf] using hwork

/-- Reusing the original second row end (32) would omit the first padding. -/
theorem stale : ¬ Valid 32 (oracle 0) 114 11 batch 32 := by
  intro bad
  have h := bad.index 1 (by decide) (bad.range 1 (by decide)) 31
  change (32 : Int) = rows 32 (oracle 0) 114 11 batch 1 1 at h
  exact (by decide : (32 : Int) ≠ rows 32 (oracle 0) 114 11 batch 1 1) h

/-- Charging one extra step before entry would read the second value first. -/
theorem wrong_step : ¬ Valid 32 (oracle 16) 114 12 batch 32 := by
  intro bad
  have h := bad.index 0 (by decide) (bad.range 0 (by decide)) 0
  change (48 : Int) = batch 0 at h
  exact (by decide : (48 : Int) ≠ batch 0) h

#axiomsClean onesPrefix
/--
info: Trust assumptions used by onesPrefix:
  none
-/
#guard_msgs in
#print_trust_assumptions onesPrefix

#axiomsClean value
/--
info: Trust assumptions used by value:
  none
-/
#guard_msgs in
#print_trust_assumptions value

#axiomsClean full_valid
/--
info: Trust assumptions used by full_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions full_valid

#axiomsClean ready
/--
info: Trust assumptions used by ready:
  none
-/
#guard_msgs in
#print_trust_assumptions ready

#axiomsClean batch_offsets
/--
info: Trust assumptions used by batch_offsets:
  none
-/
#guard_msgs in
#print_trust_assumptions batch_offsets

#axiomsClean padded_end
/--
info: Trust assumptions used by padded_end:
  none
-/
#guard_msgs in
#print_trust_assumptions padded_end

#axiomsClean prepared_cursor
/--
info: Trust assumptions used by prepared_cursor:
  none
-/
#guard_msgs in
#print_trust_assumptions prepared_cursor

#axiomsClean stale
/--
info: Trust assumptions used by stale:
  none
-/
#guard_msgs in
#print_trust_assumptions stale

#axiomsClean wrong_step
/--
info: Trust assumptions used by wrong_step:
  none
-/
#guard_msgs in
#print_trust_assumptions wrong_step

end VeriTile.Tests.D2AlignedExec
