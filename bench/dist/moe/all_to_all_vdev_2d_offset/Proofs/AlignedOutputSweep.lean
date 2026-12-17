import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedOutputRun
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedOutputLayout

/-! D2 #1530. Schedule phase three in thread order. Active lanes write
their aligned exclusive offsets. A masked lane retires without writing,
even if its nominal destination aliases an active lane of the next row. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open OffsetLayout AlignedRow
open AlignedLaunch (lane)
open AlignedFire (Clean)

private structure Swept (A width : Nat) (counts : Nat → Nat)
    (s f : Config Cursor) (k : Nat) : Prop where
  stopped : ∀ t < k, f.pc (lane t) = none
  future : ∀ t < 1024, k ≤ t → f.pc (lane t) = s.pc (lane t) ∧
    (f.mem.view (lane t)).regs = (s.mem.view (lane t)).regs
  stored : ∀ w i : Fin 32, i.val < width → tid w i < k →
    f.mem.cell (outputAddr width w i) = .of .int
      (Route.alignedScan A width counts (w.val * width + i.val) : Int)
  frame : ∀ q, (∀ w i : Fin 32, i.val < width → q ≠ outputAddr width w i) →
    f.mem.cell q = s.mem.cell q

set_option maxHeartbeats 1400000 in
/-- From the second barrier's released cursors, one run retires all
1024 lanes and commits every active local offset. The frame is relative
to the start of this phase, including the preceding partial sums. -/
theorem output_sweep {A width : Nat} (ha : 1 < A) {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {counts : Nat → Nat} {cw : CellWrites}
    {s : Config Cursor} (h : Domain width x) (mc : Represents width counts x)
    (head : AlignedBounds.Headroom A width counts) (clean : Clean (kernel A x cw) s 2048)
    (slots : ∀ i : Fin 32, s.mem.cell (slotAddr i) =
      .of .int (Route.rowStart A width counts (i.val + 1) : Int))
    (ready : ∀ t < 1024, s.pc (lane t) = some (.ready (released2 A t)))
    (regs : ∀ w i, OutputRegs width w i (total (x w) i.val) (s.mem.view (lane (tid w i)))) :
    ∃ cs f, Run (kernel A x cw) s cs f ∧ Clean (kernel A x cw) f 2048 ∧
      (∀ t < 1024, f.pc (lane t) = none) ∧
      (∀ w i : Fin 32, i.val < width → f.mem.cell (outputAddr width w i) =
        .of .int (Route.alignedScan A width counts (w.val * width + i.val) : Int)) ∧
      ∀ q, (∀ w i : Fin 32, i.val < width → q ≠ outputAddr width w i) →
        f.mem.cell q = s.mem.cell q := by
  suffices advance : ∀ k ≤ 1024, ∃ cs f, Run (kernel A x cw) s cs f ∧
      Clean (kernel A x cw) f 2048 ∧ Swept A width counts s f k by
    obtain ⟨cs, f, run, cf, inv⟩ := advance 1024 le_rfl
    exact ⟨cs, f, run, cf, inv.stopped, fun w i a => inv.stored w i a (by unfold tid; omega),
      inv.frame⟩
  intro k hk
  induction k with
  | zero =>
    exact ⟨[], s, .nil _, clean, fun _ lt => (Nat.not_lt_zero _ lt).elim,
      fun _ _ _ => ⟨rfl, rfl⟩, fun _ _ _ lt => (Nat.not_lt_zero _ lt).elim, fun _ _ => rfl⟩
  | succ k ih =>
    obtain ⟨_, m, run, cm, inv⟩ := ih (by omega)
    obtain ⟨w, i, rfl⟩ := split_tid k hk
    obtain ⟨pc, keep⟩ := inv.future _ hk le_rfl
    have live : OutputRegs width w i (total (x w) i.val) (m.mem.view (lane (tid w i))) := by
      have r := regs w i
      constructor <;> rw [keep]
      · exact r.lane
      · exact r.len
      · exact r.task
      · exact r.base
      · exact r.target
    have previous (pos : 0 < w.val) :
        m.mem.cell (previousSlot w) = .of .int (Route.rowStart A width counts w.val : Int) := by
      rw [inv.frame _ (by simp [previousSlot, slotAddr, outputAddr])]
      unfold previousSlot
      rw [slots]
      simp [Nat.sub_add_cancel pos]
    obtain ⟨_, f, exec, cf, halt, other, away, write, masked⟩ :=
      output_run cm (pc.trans (ready _ hk)) live _ previous
    refine ⟨_, f, append run exec, cf, ?_, ?_, ?_, ?_⟩
    · intro t lt
      by_cases eq : t = tid w i
      · exact eq.symm ▸ halt
      exact (other t eq).1.trans (inv.stopped t (by omega))
    · intro t lt ge
      have kept := other t (by omega)
      have prev := inv.future t lt (by omega)
      exact ⟨kept.1.trans prev.1, kept.2.trans prev.2⟩
    · intro a b active earlier
      by_cases eq : tid a b = tid w i
      · unfold tid at eq
        have wa : a = w := Fin.ext (by omega)
        have ib : b = i := Fin.ext (by omega)
        subst a b
        rw [write active]
        have value := (output_layout ha h mc head w i active).1
        by_cases zero : w.val = 0 <;> simp [zero] at value ⊢ <;> rw [value]
      · have old := inv.stored a b active (by omega)
        by_cases on : i.val < width
        · have ne : outputAddr width a b ≠ outputAddr width w i := by
            intro same
            obtain ⟨rfl, rfl⟩ := output_addr_inj active on same
            exact eq rfl
          exact (away _ ne).trans old
        · rw [masked (not_lt.mp on)]
          exact old
    · intro q outside
      by_cases on : i.val < width
      · exact (away q (outside w i on)).trans (inv.frame q outside)
      · rw [masked (not_lt.mp on)]
        exact inv.frame q outside

#axiomsClean output_sweep
/--
info: Trust assumptions used by output_sweep:
  none
-/
#guard_msgs in
#print_trust_assumptions output_sweep

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
