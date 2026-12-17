import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedStoreRun

/-! D2 (#1530). Cuts of the compiled first row in the two-rank launch.
The active path is conditional on returning the indicated vector element
from the load. Neither path assumes that the barrier has fired. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedCuts
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanI32 ScanExec AlignedEntry AlignedLoad AlignedRow AlignedFirstRun
open AlignedLaunch (cta lane start)
open AlignedExec (reg)
open AlignedArrival (arrival nextPC)
open AlignedStoreRun (after)

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private theorem first_mem {A : Nat} (ha : 1 < A) (width : Nat) (w i : Fin 32) (s : BlockState)
    (x : Fin 32 → WarpVec Int)
    [reading : AlignedOracle.Reading Bool.false A x] (hw : 16 ≤ width ∧ width ≤ 32)
    (regs : s.regs = (initial width).regs) (inside : i.val < width)
    {cut : Prefix} {next}
    (hit : (start 32 A).prepare (args cta 2 reading.values
      (w.val * 32 + i.val)) s = some ⟨cut,next⟩) : cut.state.mem = s.mem := by
  let t := w.val * 32 + i.val
  let o := reading.values
  have ht : t < 1024 := by unfold t; omega
  obtain ⟨ev,ready,mem,entry⟩ := compiled_entry_mem .bf16 "prof" "in" "out" "loc" "psum"
    "sig" "recv" "send" 16 32 A Bool.true Bool.false cta 2 o width t s
    (by decide) ht ha hw rfl (by rw [regs]; rfl) (by rw [regs]; rfl) (by rw [regs]; rfl)
  obtain ⟨_,first,frame,load⟩ := active_load_mem ready ⟨by omega, hw.2⟩ ht
    (by unfold t; omega) cta 2 o "loc" "psum" A storage
  have eq := Option.some.inj (hit.symm.trans (entry.trans load))
  have same : cut = first := congrArg (fun r : CutResult => r.evaluated) eq
  exact same.symm ▸ frame.trans mem

/-- Every active lane first requests its own input cell. Given that result,
only the last active lane next requests a partial store. The other active
lanes prepare the arrival directly. -/
theorem active {A : Nat} (ha : 1 < A) (width : Nat) (w i : Fin 32) (s : BlockState) (x : Fin 32 → WarpVec Int)
    [reading : AlignedOracle.Reading Bool.false A x]
    (hw : 16 ≤ width ∧ width ≤ 32) (nn : ∀ j, 0 ≤ x w j)
    (lim : warpTotalInt (x w) < (2 ^ 31 : Int))
    (pad : ∀ j : Fin 32, width ≤ j.val → x w j = 0)
    (regs : s.regs = (initial width).regs) (inside : i.val < width) :
    let t := w.val * 32 + i.val
    let a := args cta 2 reading.values t
    ∃ cut : Prefix, (start 32 A).prepare a s = some ⟨cut, some (loadSiteGroup (loadId Bool.false)
        ⟨.global 0, "out", w.val * width + i.val⟩, resumePC Bool.false "loc" "psum" A storage)⟩ ∧
      cut.state.mem = s.mem ∧
      ∃ out : Prefix, out.state.mem = cut.state.mem ∧
        out.state.regs .int [] (reg Bool.false "prefix_target") =
          some (Tile.scalar (total (x w) i.val)) ∧
        RowRegs Bool.false width t out.state ∧
        (afterRead (x w i) A).prepare a cut.state = some ⟨out, some (if i.val + 1 = width then
          (storeSiteGroup (AlignedPartial.storeId Bool.false) ⟨.global 0, "psum", w.val⟩
            (total (x w) width), after A) else
          (arrival cta, nextPC cta Bool.false "loc" "psum" A storage))⟩ := by
  intro t a
  have ht : t < 1024 := by unfold t; omega
  have runs := AlignedCompiled.row .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
    16 32 A Bool.true Bool.false cta 2 width w i s x (by decide) rfl ha hw nn lim pad
    (by rw [regs]; rfl) (by rw [regs]; rfl) (by rw [regs]; rfl)
  obtain ⟨_, cut, first, resume⟩ := runs.1 inside
  have frame := first_mem ha width w i s x hw regs inside first
  have q : address cta "out" width (w.val * 32 + i.val) =
      ⟨.global 0, "out", w.val * width + i.val⟩ := by
    unfold address offset
    rw [show (w.val * 32 + i.val) / 32 = w.val by omega,
      show (w.val * 32 + i.val) % 32 = i.val by omega]
    rfl
  rw [q] at first
  -- Specialize the universal load continuation at the specified readback
  -- value. The caller still has to show what its own machine returns.
  let cells : CellWrites := {
    put := DistState.putCell
    read_same := DistState.cell_putCell
    read_other := fun σ p q v h => σ.cell_putCell_ne h v
    local_frame := by intro σ p v a; cases a <;> rfl
    commute := fun σ p q u v h => σ.putCell_commute h u v }
  let l := launch 2 reading.sh cells A
  let m : Machine := { mem := { state 2 with cell := fun _ => .of .int (x w i) } }
  obtain ⟨out, mem, target, held, result⟩ := (resume l m rfl rfl).2
  refine ⟨cut, first, frame, out, mem.trans frame.symm, target, held, ?_⟩
  split
  · next last =>
      rw [if_pos last] at result
      exact result
  · next other =>
      rw [if_neg other, AlignedArrival.visit ht] at result
      exact result

/-- A masked lane neither loads a split nor stores the warp total. Its
first cut is the same arrival with the exclusive prefix still live. -/
theorem masked {A : Nat} (ha : 1 < A) (width : Nat) (w i : Fin 32) (s : BlockState) (x : Fin 32 → WarpVec Int)
    [reading : AlignedOracle.Reading Bool.false A x]
    (hw : 16 ≤ width ∧ width ≤ 32) (nn : ∀ j, 0 ≤ x w j)
    (lim : warpTotalInt (x w) < (2 ^ 31 : Int))
    (pad : ∀ j : Fin 32, width ≤ j.val → x w j = 0)
    (regs : s.regs = (initial width).regs) (outside : width ≤ i.val) :
    let t := w.val * 32 + i.val
    let a := args cta 2 reading.values t
    ∃ out : Prefix, out.state.mem = s.mem ∧
      out.state.regs .int [] (reg Bool.false "prefix_target") =
        some (Tile.scalar (total (x w) i.val)) ∧
      RowRegs Bool.false width t out.state ∧
      (start 32 A).prepare a s = some ⟨out, some (arrival cta,
        nextPC cta Bool.false "loc" "psum" A storage)⟩ := by
  intro t a
  have ht : t < 1024 := by unfold t; omega
  have runs := AlignedCompiled.row .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
    16 32 A Bool.true Bool.false cta 2 width w i s x (by decide) rfl ha hw nn lim pad
    (by rw [regs]; rfl) (by rw [regs]; rfl) (by rw [regs]; rfl)
  obtain ⟨out, mem, target, held, result⟩ := runs.2 outside
  rw [if_neg (show i.val + 1 ≠ width by omega), AlignedArrival.visit ht] at result
  exact ⟨out, mem, target, held, result⟩

#axiomsClean first_mem
/--
info: Trust assumptions used by first_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions first_mem

#axiomsClean active
/--
info: Trust assumptions used by active:
  none
-/
#guard_msgs in
#print_trust_assumptions active

#axiomsClean masked
/--
info: Trust assumptions used by masked:
  none
-/
#guard_msgs in
#print_trust_assumptions masked

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedCuts
