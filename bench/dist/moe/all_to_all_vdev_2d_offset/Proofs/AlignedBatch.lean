import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedStoreRun

/-! #1530. A 32-warp aligned scan at rank 0 of a two-rank launch.
The row width varies independently of rank count. Each warp owns one
row, and its last active lane owns the partial-sum store. -/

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

abbrev Input := Fin 32 → WarpVec Int

noncomputable def kernel (A : Nat) (x : Input) (cells : CellWrites)
    [reading : AlignedOracle.Reading Bool.false A x] : Launch Cursor :=
  AlignedLaunch.launch 32 reading.sh cells A

def barrier (A : Nat) : Cursor := nextPC cta Bool.false "loc" "psum" A storage
def slotAddr (r : Fin 32) : Addr := ⟨.global 0,"psum",r.val⟩
def source (width : Nat) (w i : Fin 32) : Addr := ⟨.global 0,"out",w.val * width + i.val⟩
def tid (w i : Fin 32) := w.val * 32 + i.val
def dest := reg Bool.false "prefix_target"

structure Domain (width : Nat) (x : Input) : Prop where
  range : 16 ≤ width ∧ width ≤ 32
  nonneg : ∀ w j, 0 ≤ x w j
  fits : ∀ w, warpTotalInt (x w) < (2^31 : Int)
  pad : ∀ w j : Fin 32, width ≤ j.val → x w j = 0

def Inputs (width : Nat) (x : Input) (m : DistState) : Prop :=
  ∀ w i : Fin 32, i.val < width → m.cell (source width w i) = .of .int (x w i)

def Fresh (A width : Nat) (s : Config Cursor) (t : Nat) : Prop :=
  s.pc (lane t) = some (.ready (start 32 A)) ∧
  (s.mem.view (lane t)).regs = (initial width).regs

def Parked (A width : Nat) (x : Input) (s : Config Cursor) (w i : Fin 32) : Prop :=
  s.pc (lane (tid w i)) = some (.ready (barrier A)) ∧
  (s.mem.view (lane (tid w i))).regs .int [] dest = some (Tile.scalar (total (x w) i.val)) ∧
  ∃ b : BlockState, (s.mem.view (lane (tid w i))).regs = b.regs ∧ RowRegs Bool.false width (tid w i) b

def Others (t : Nat) (s f : Config Cursor) : Prop :=
  ∀ j, j ≠ t → f.pc (lane j) = s.pc (lane j) ∧
    (f.mem.view (lane j)).regs = (s.mem.view (lane j)).regs

theorem Others.trans {t : Nat} {s m f : Config Cursor} (h : Others t s m)
    (k : Others t m f) : Others t s f :=
  fun j ne => ⟨(k j ne).1.trans (h j ne).1, (k j ne).2.trans (h j ne).2⟩

def Effect (width : Nat) (x : Input) (w i : Fin 32) (s f : Config Cursor) : Prop :=
  (∀ p, p ≠ slotAddr w → f.mem.cell p = s.mem.cell p) ∧
  (i.val + 1 = width → f.mem.cell (slotAddr w) = .of .int (total (x w) width)) ∧
  (i.val + 1 ≠ width → f.mem.cell = s.mem.cell)

structure Inv (A width : Nat) (x : Input) (j : Nat) (s : Config Cursor) : Prop where
  inputs : Inputs width x s.mem
  future : ∀ t < 1024, j ≤ t → Fresh A width s t
  passed : ∀ w i, tid w i < j → Parked A width x s w i
  stored : ∀ w : Fin 32, w.val * 32 + width ≤ j →
    s.mem.cell (slotAddr w) = .of .int (total (x w) width)

theorem Inv.advance {A width : Nat} {x : Input} {w i : Fin 32} {s f : Config Cursor}
    (hw : 16 ≤ width ∧ width ≤ 32) (prev : Inv A width x (tid w i) s) (park : Parked A width x f w i)
    (other : Others (tid w i) s f) (mem : Effect width x w i s f) :
    Inv A width x (tid w i + 1) f := by
  constructor
  · intro a b h
    rw [mem.1 _ (by simp [source,slotAddr])]
    exact prev.inputs a b h
  · intro t ht late
    have eq := other t (by omega)
    unfold Fresh
    rw [eq.1,eq.2]
    exact prev.future t ht (by omega)
  · intro a b earlier
    by_cases e : tid a b = tid w i
    · unfold tid at e
      have ha : a = w := Fin.ext (by omega)
      have hb : b = i := Fin.ext (by omega)
      rw [ha,hb]
      exact park
    · have eq := other _ e
      unfold Parked
      rw [eq.1,eq.2]
      exact prev.passed a b (by omega)
  · intro a ha
    by_cases last : i.val + 1 = width
    · by_cases same : a = w
      · subst a
        exact mem.2.1 last
      · have diff : a.val ≠ w.val := fun e => same (Fin.ext e)
        rw [mem.1 _ (by simp [slotAddr,diff])]
        apply prev.stored
        unfold tid at *
        omega
    · rw [mem.2.2 last]
      apply prev.stored
      unfold tid at *
      omega

theorem append {l : Launch Cursor} {a b c : Config Cursor} {u v : Schedule}
    (left : Run l a u b) (right : Run l b v c) : Run l a (u ++ v) c := by
  induction left with
  | nil => exact right
  | cons mv _ ih => exact .cons mv (ih right)

#axiomsClean Others.trans
/--
info: Trust assumptions used by Others.trans:
  none
-/
#guard_msgs in
#print_trust_assumptions Others.trans

#axiomsClean Inv.advance
/--
info: Trust assumptions used by Inv.advance:
  none
-/
#guard_msgs in
#print_trust_assumptions Inv.advance

#axiomsClean append
/--
info: Trust assumptions used by append:
  none
-/
#guard_msgs in
#print_trust_assumptions append

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
