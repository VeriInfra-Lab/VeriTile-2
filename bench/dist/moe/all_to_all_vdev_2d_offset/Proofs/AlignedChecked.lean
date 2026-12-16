import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExec
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBounds

/-! #1530. The compiled 32-round fragment on a single batch, with a
check on the last unrounded row end. Prefix execution and stores
remain outside this cut. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBounds
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton
open OffsetLayout ScanExtract AlignedExtract AlignedRows AlignedExec
open private visitNodes Advance Advance.more from VeriTile.Dist.Frontend.TritonDist.Segments

/-- One scalar headroom check and the conditional indexed-shuffle
contract suffice for all operand ranges in the row-end adjustment.
The very same final lane values determine every mathematical offset. -/
theorem checked_batch (p : Route) (input : Nat → Nat → Nat) (d : Nat)
    {b : Bool} {A : Nat} (o : WarpPremiseOracle) (st : Storage) (pc : Cursor)
    (ha : 1 < A) (hw : 16 ≤ p.M ∧ p.M ≤ 32) (hn : p.nsplits = 32 * p.M)
    (head : Headroom A p.M (p.outSplits input d))
    (idx : IndexPremise A o (site b) pc.warpStep p.M (p.outSplits input d))
    (ev : Fin 32 → Prefix)
    (entry : ∀ l, Entry b l (initial p.M (p.outSplits input d) l) (ev l).state) :
    let x := p.outSplits input d
    let ends := rows A o (site b) pc.warpStep (initial p.M x) 32
    SafeRows A o (site b) pc.warpStep p.M x ∧ outputFits 32 p.M ∧ partialFits 32 p.M ∧
    (∀ l, ∃ out : Prefix,
      visitNodes (args ⟨d, [0]⟩ p.W o l) [rowEndLoop (scanLayout b) A 32 st] (ev l) pc =
        some (Advance.more out { pc with warpStep := pc.warpStep + 32 }) ∧
      out.state.regs .int [] (reg b "prefix_inclusive") = some (Tile.scalar (ends l))) ∧
    ∀ j < p.nsplits, offset ends p.M x j = (p.localOffSpec A input d j : Int) := by
  obtain ⟨valid, safe⟩ := safe_rows ha head idx
  obtain ⟨output, partialOK, off⟩ := one_batch p input d ha hw valid
  refine ⟨safe, output, partialOK, ?_, fun j hj => off j (hn ▸ hj)⟩
  intro l
  obtain ⟨out, result, live⟩ :=
    visitNodes_rowEndLoop ⟨d, [0]⟩ p.W o st pc ha valid (ev l) (entry l)
  exact ⟨out, result, live.val⟩

#axiomsClean checked_batch
/--
info: Trust assumptions used by checked_batch:
  none
-/
#guard_msgs in
#print_trust_assumptions checked_batch

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBounds
