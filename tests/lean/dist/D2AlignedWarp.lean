import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedCompiled
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedFirstRun

/-! #1530. Read distinct values through the actual aligned scan entry.
The last warp's active cells contain 497–512 or 993–1024. Check the
exclusive prefix and inclusive store separately. -/

namespace VeriTile.Tests.D2AlignedWarp
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open VeriTile.Bench.AllToAllVdev2DOffset
open ScanI32 ScanExec AlignedEntry AlignedLoad AlignedRow
open AlignedExec (reg)
open AlignedFirstRun (state storage launch Observed)
open AlignedLaunch (cta lane start)
open private visitWork from VeriTile.Dist.Frontend.TritonDist.Segments

set_option maxRecDepth 16000
set_option maxHeartbeats 1800000

private def input (width : Nat) (w i : Fin 32) : Int :=
  if i.val < width then ↑(w.val * width + i.val + 1) else 0

private def o (width : Nat) := AlignedOracle.oracle Bool.false (input width) 2
private abbrev w : Fin 32 := 31

private theorem bounded (width : Nat) (hi : width ≤ 32) :
    warpTotalInt (input width w) < (2 ^ 31 : Int) := by
  unfold warpTotalInt
  apply lt_of_le_of_lt (b := ∑ _j ∈ Finset.range 32, (1024 : Int))
  · apply Finset.sum_le_sum
    intro j _
    unfold input
    split_ifs <;> norm_num [w]
    omega
  · norm_num

private theorem checksum (width k : Nat) (hw : width ≤ 32) (hk : k ≤ width) :
    2 * total (input width w) k = (k : Int) * (62 * width + k + 1) := by
  induction k with
  | zero => simp [total]
  | succ k ih =>
    have bound : k < width := hk
    specialize ih (by omega)
    unfold total at *
    rw [Finset.sum_range_succ, dif_pos (show k < 32 by omega), mul_add, ih]
    simp only [input, bound, ↓reduceIte, Nat.cast_add, Nat.cast_mul, Nat.cast_succ]
    norm_num [w]
    ring

def Store (width : Nat) (i : Fin 32) (off excl incl : Nat) (cells : CellWrites) : Prop :=
  let t := w.val * 32 + i.val
  let a := args cta width (o width) t
  let s := (state width).view (lane t)
  let q : Addr := ⟨.global 0, "out", off⟩
  let g := loadSiteGroup (loadId Bool.false) q
  let pc := resumePC Bool.false "loc" "psum" 2 storage
  Observed width t off (off+1 : Nat) (o width).shuffle cells ∧
  ∃ (cut out : Prefix) (next : Cursor),
    (start 32 2).prepare a s = some ⟨cut, some (g,pc)⟩ ∧
    (pc.resume g [some (.of .int (↑off+1))]).prepare a cut.state =
      some ⟨out, some (storeSiteGroup (AlignedPartial.storeId Bool.false)
        ⟨.global 0, "psum", 31⟩ incl, next)⟩ ∧
    out.state.regs .int [] (reg Bool.false "prefix_target") = some (Tile.scalar (excl : Int)) ∧
    out.state.mem = s.mem ∧ next.warpStep = 6

private theorem store (width : Nat) (i : Fin 32) (hw : 16 ≤ width ∧ width ≤ 32)
    (last : i.val + 1 = width) (off excl incl : Nat)
    (offsetEq : 31 * width + i.val = off)
    (pre : i.val * (62 * width + i.val + 1) = 2 * excl)
    (sum : width * (62 * width + width + 1) = 2 * incl) (cells : CellWrites) :
    Store width i off excl incl cells := by
  let t := w.val * 32 + i.val
  have active : i.val < width := by omega
  have offEq : offset width (w.val * 32 + i.val) = off := by
    unfold offset
    rw [show (w.val * 32 + i.val) / 32 = 31 by simp only [show w.val = 31 by rfl]; omega, show (w.val * 32 + i.val) % 32 = i.val by simp only [show w.val = 31 by rfl]; omega,offsetEq]
  have observed := (AlignedFirstRun.active_run (width := width) (t := w.val * 32 + i.val)
    hw (by simp only [show w.val = 31 by rfl]; omega) (by simp only [show w.val = 31 by rfl]; omega) (o width).shuffle cells).2
  rw [offEq] at observed
  let s := (state width).view (lane t)
  have runs := AlignedCompiled.row .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
    16 32 2 Bool.true Bool.false cta width width w i s (input width)
    (show 0 < width by omega) rfl (by decide) hw
    (fun j => by unfold input; split <;> omega) (bounded _ hw.2)
    (fun j h => by simp [input, Nat.not_lt.mpr h]) rfl rfl rfl
  obtain ⟨_, cut, first, resume⟩ := runs.1 active
  let m := ((launch width (o width).shuffle cells 2).initial (state width)).toMachine
  have q : address cta "out" width (w.val * 32 + i.val) = ⟨.global 0,"out",off⟩ := by
    unfold address
    rw [offEq]
    rfl
  have read : m.mem.cell (address cta "out" width (w.val * 32 + i.val)) = .of .int (↑off+1) := by
    rw [q, ← Nat.cast_one (R := Int), ← Nat.cast_add]; rfl
  have value : input width w i = ↑off + 1 := by
    simp only [input, if_pos active, show w.val = 31 by rfl, offsetEq, Nat.cast_add, Nat.cast_one]
  have endRow := (resume (launch width (o width).shuffle cells 2) m (by rw [read]; rfl)
    (by rw [read, value]; rfl)).2
  obtain ⟨out, mem, target, _, result⟩ := endRow
  rw [if_pos last, read, q] at result
  have sums : total (input width w) i.val = excl ∧ total (input width w) width = incl := by
    have h₁ := checksum width i.val hw.2 (by omega)
    have h₂ := checksum width width hw.2 le_rfl
    have h₃ : (i.val : Int) * (62 * width + i.val + 1) = 2 * excl := by exact_mod_cast pre
    have h₄ : (width : Int) * (62 * width + width + 1) = 2 * incl := by exact_mod_cast sum
    omega
  rw [sums.1] at target
  rw [sums.2] at result
  rw [q] at first
  exact ⟨observed, cut, out, _, first, result, target, mem, rfl⟩

theorem half (cells : CellWrites) : Store 16 15 511 7560 8072 cells :=
  store 16 15 (by decide) rfl 511 7560 8072 rfl rfl rfl cells

theorem full_warp (cells : CellWrites) : Store 32 31 1023 31248 32272 cells :=
  store 32 31 (by decide) rfl 1023 31248 32272 rfl rfl rfl cells

theorem masked :
    let a := args cta 16 (o 16) 1008
    let s := (state 16).view (lane 1008)
    ∃ out : Prefix, out.state.regs .int [] (reg Bool.false "prefix_target") =
      some (Tile.scalar (8072 : Int)) ∧
      (start 32 2).prepare a s = visitWork a (tailWork Bool.false "loc" "psum" 2 storage)
        out AlignedPartial.pc := by
  intro a s
  have both := AlignedCompiled.row .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
    16 32 2 Bool.true Bool.false cta 16 16 w 16 s (input 16)
    (by decide) rfl (by decide) (by decide)
    (fun j => by unfold input; split <;> omega) (bounded _ (by decide))
    (fun j h => by simp [input, Nat.not_lt.mpr h]) rfl rfl rfl
  obtain ⟨out,_,excl,_,skip⟩ := both.2 (by decide)
  rw [if_neg (by decide)] at skip
  have result : total (input 16 w) (16 : Fin 32).val = 8072 := by
    have h := checksum 16 16 (by decide) le_rfl
    change total (input 16 w) 16 = 8072
    omega
  rw [result] at excl
  exact ⟨out,excl,skip⟩

#axiomsClean bounded
/--
info: Trust assumptions used by bounded:
  none
-/
#guard_msgs in
#print_trust_assumptions bounded

#axiomsClean checksum
/--
info: Trust assumptions used by checksum:
  none
-/
#guard_msgs in
#print_trust_assumptions checksum

#axiomsClean store
/--
info: Trust assumptions used by store:
  none
-/
#guard_msgs in
#print_trust_assumptions store

#axiomsClean half
/--
info: Trust assumptions used by half:
  none
-/
#guard_msgs in
#print_trust_assumptions half

#axiomsClean full_warp
/--
info: Trust assumptions used by full_warp:
  none
-/
#guard_msgs in
#print_trust_assumptions full_warp

#axiomsClean masked
/--
info: Trust assumptions used by masked:
  none
-/
#guard_msgs in
#print_trust_assumptions masked

end VeriTile.Tests.D2AlignedWarp
