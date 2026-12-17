import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedOutputStore

/-! D2 (#1530). The output operands at the compiled phase-three store
compute the aligned local offset. This value proof covers active lanes in
one batch of 32 rows. It does not assert that the store has fired. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open OffsetLayout ScanI32 AlignedRow
open AlignedBounds (Headroom)
open private scan_mono end_le from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBounds

variable {width : Nat} {x : Input} {counts : Nat → Nat}

private theorem output_prefix (h : Domain width x) (mc : Represents width counts x)
    (w : Fin 32) (n : Nat) (hn : n ≤ width) :
    total (x w) n = (Route.exclScan (fun c => counts (w.val * width + c)) n : Int) := by
  induction n with
  | zero => simp [total, Route.exclScan]
  | succ n ih =>
    have lt : n < 32 := lt_of_lt_of_le hn h.range.2
    rw [Route.exclScan, Nat.cast_add, ← ih (by omega)]
    unfold total
    rw [Finset.sum_range_succ, dif_pos lt, mc w ⟨n,lt⟩ hn]

/-- The previous row contributes its padded end. Warp zero skips the
load. The local prefix, carry and their sum all fit signed i32. -/
theorem output_layout {A : Nat} (ha : 1 < A) (h : Domain width x) (mc : Represents width counts x)
    (head : Headroom A width counts) (w i : Fin 32) (active : i.val < width) :
    let v := total (x w) i.val
    let carry := if w.val = 0 then 0 else (Route.rowStart A width counts w.val : Int)
    v + carry = (Route.alignedScan A width counts (w.val * width + i.val) : Int) ∧
      FitsI32 v ∧ FitsI32 carry ∧ FitsI32 (v + carry) := by
  have carry : (if w.val = 0 then 0 else (Route.rowStart A width counts w.val : Int)) =
      (Route.rowStart A width counts w.val : Int) := by
    split
    · next hw => simp [hw, Route.rowStart]
    · rfl
  dsimp only
  rw [carry, output_prefix h mc w i.val active.le]
  refine ⟨?_, ?_⟩
  · obtain ⟨q,r⟩ := divmod_of (q := w.val) active
    rw [Route.alignedScan, q, r, Nat.cast_add, add_comm]
  · have last := end_le ha width counts w
    have local_le := scan_mono (fun c => counts (w.val * width + c)) active.le
    unfold Headroom AlignedRows.total at head
    unfold AlignedRows.total at last
    unfold FitsI32
    omega

/-- Specialise the store value to the receiver layout for an exchange
whose output counts are represented in this batch. -/
theorem output_spec {A : Nat} (ha : 1 < A) (p : Route) (input : Nat → Nat → Nat) (d : Nat) {x : Input}
    (h : Domain p.M x) (mc : Represents p.M (p.outSplits input d) x)
    (head : Headroom A p.M (p.outSplits input d)) (w i : Fin 32) (active : i.val < p.M) :
    let v := total (x w) i.val
    let carry := if w.val = 0 then 0 else (Route.rowStart A p.M (p.outSplits input d) w.val : Int)
    v + carry = (p.localOffSpec A input d (w.val * p.M + i.val) : Int) ∧
      FitsI32 v ∧ FitsI32 carry ∧ FitsI32 (v + carry) := by
  simpa only [Route.localOffSpec, if_neg (not_le.mpr ha)] using output_layout ha h mc head w i active

/-- The active output stores have distinct destinations. -/
theorem output_addr_inj {w i w' i' : Fin 32} (a : i.val < width) (b : i'.val < width)
    (e : outputAddr width w i = outputAddr width w' i') : w = w' ∧ i = i' := by
  have eq : w.val * width + i.val = w'.val * width + i'.val := congrArg VeriTile.Dist.Addr.offset e
  obtain ⟨q,r⟩ := divmod_of (q := w.val) a
  obtain ⟨q',r'⟩ := divmod_of (q := w'.val) b
  rw [eq] at q r
  exact ⟨Fin.ext (q.symm.trans q'), Fin.ext (r.symm.trans r')⟩

#axiomsClean output_prefix
/--
info: Trust assumptions used by output_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions output_prefix

#axiomsClean output_layout
/--
info: Trust assumptions used by output_layout:
  none
-/
#guard_msgs in
#print_trust_assumptions output_layout

#axiomsClean output_spec
/--
info: Trust assumptions used by output_spec:
  none
-/
#guard_msgs in
#print_trust_assumptions output_spec

#axiomsClean output_addr_inj
/--
info: Trust assumptions used by output_addr_inj:
  none
-/
#guard_msgs in
#print_trust_assumptions output_addr_inj

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
