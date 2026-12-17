import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedIndices
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBatch

/-! #1530. Match the partial sums in the actual CTA to the single-tile
row sums used by the aligned layout. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanI32 ScanExec AlignedEntry AlignedLoad AlignedRow AlignedFirstRun
open AlignedLaunch (cta lane start)
open AlignedExec (reg)
open AlignedArrival (arrival pending nextPC)

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

open OffsetLayout
open AlignedOracle (sums raw)
open AlignedBounds (Headroom SafeRows safe_rows)
open AlignedExec (site)

variable {width : Nat} {x : Input} {counts : Nat → Nat}

/-- Only the active entries are tied to the flattened counts. The first
phase's domain supplies the padding. -/
def Represents (width : Nat) (counts : Nat → Nat) (x : Input) : Prop :=
  ∀ w i : Fin 32, i.val < width → x w i = (counts (w.val * width + i.val) : Int)

theorem row_sums (h : Domain width x) (matchesCounts : Represents width counts x)
    (w : Fin 32) :
    sums x w = total (x w) width ∧
    total (x w) width = (AlignedRows.total width counts w.val : Int) := by
  constructor
  · symm
    apply Finset.sum_subset (Finset.range_mono h.range.2)
    intro j hj miss
    simp only [Finset.mem_range] at hj miss
    rw [dif_pos hj]
    exact h.pad w ⟨j,hj⟩ (Nat.le_of_not_gt miss)
  · suffices ∀ n ≤ width, total (x w) n =
        (Route.exclScan (fun j => counts (w.val * width + j)) n : Int) from
      this width le_rfl
    intro n hn
    induction n with
    | zero => simp [total, Route.exclScan]
    | succ n ih =>
      have lt : n < 32 := lt_of_lt_of_le hn h.range.2
      rw [Route.exclScan, Nat.cast_add, ← ih (by omega)]
      unfold total
      rw [Finset.sum_range_succ, dif_pos lt, matchesCounts w ⟨n,lt⟩ hn]

theorem scan_sums (h : Domain width x) (mc : Represents width counts x)
    (k : Nat) (hk : k ≤ 32) :
    total (sums x) k = (Route.exclScan (AlignedRows.total width counts) k : Int) := by
  induction k with
  | zero => simp [total, Route.exclScan]
  | succ k ih =>
    rw [Route.exclScan, Nat.cast_add, ← ih (by omega)]
    unfold total
    rw [Finset.sum_range_succ, dif_pos (show k < 32 from hk)]
    exact congrArg (fun z => total (sums x) k + z) ((row_sums h mc ⟨k,hk⟩).1.trans (row_sums h mc ⟨k,hk⟩).2)

theorem raw_eq (h : Domain width x) (mc : Represents width counts x) :
    raw x = AlignedRows.initial width counts := by
  funext l
  rw [raw, prefix_sum, AlignedRows.initial, ← scan_sums h mc _ l.isLt]
  unfold total
  rw [Finset.sum_range_succ, dif_pos l.isLt]

theorem second_bounds {A : Nat}
    [reading : AlignedOracle.Reading Bool.false A x] (ha : 1 < A) (h : Domain width x) (mc : Represents width counts x)
    (head : Headroom A width counts) :
    let o := reading.values
    (∀ i, 0 ≤ sums x i) ∧ warpTotalInt (sums x) < (2^31 : Int) ∧
    AlignedRows.Valid A o (site Bool.false) 11 (AlignedRows.initial width counts) 32 ∧
    SafeRows A o (site Bool.false) 11 width counts := by
  have keys : AlignedBounds.IndexPremise A reading.values (site Bool.false) 11 width counts := by
    intro k
    rw [← raw_eq h mc]
    exact reading.keys.adjust k
  have ready := safe_rows ha head keys
  refine ⟨?_,?_,ready⟩
  · intro i
    rw [(row_sums h mc i).1, (row_sums h mc i).2]
    exact Int.natCast_nonneg _
  · have lim := (ready.2.range 0 (by decide) (31 : Fin 32)).2
    change (Route.exclScan (AlignedRows.total width counts) 32 : Int) < _ at lim
    change total (sums x) 32 < _
    rw [scan_sums h mc _ le_rfl]
    exact lim

#axiomsClean row_sums
/--
info: Trust assumptions used by row_sums:
  none
-/
#guard_msgs in
#print_trust_assumptions row_sums

#axiomsClean scan_sums
/--
info: Trust assumptions used by scan_sums:
  none
-/
#guard_msgs in
#print_trust_assumptions scan_sums

#axiomsClean raw_eq
/--
info: Trust assumptions used by raw_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions raw_eq

#axiomsClean second_bounds
/--
info: Trust assumptions used by second_bounds:
  none
-/
#guard_msgs in
#print_trust_assumptions second_bounds

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
