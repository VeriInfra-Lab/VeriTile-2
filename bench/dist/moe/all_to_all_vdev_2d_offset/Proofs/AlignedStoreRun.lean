import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedCompiled
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedCommit
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedArrival

/-! #1530. Four scheduler choices for one last active lane, starting at
the compiled V1 scan at A = 2. Its load, shuffle segment and partial-sum write are
in the same run. The next arrival is prepared, not issued. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedStoreRun
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanI32 ScanExec AlignedEntry AlignedLoad AlignedRow AlignedFirstRun
open AlignedLaunch (cta lane start Shuffle)
open AlignedExec (reg)
open AlignedArrival (arrival nextPC)

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

def vector (width : Nat) (w j : Fin 32) : Int :=
  if j.val < width then ↑(w.val * width + j.val + 1) else 0

def sh (width : Nat) : Shuffle := (AlignedOracle.oracle Bool.false (vector width) 2).shuffle

def after (A : Nat) : Cursor :=
  { AlignedPartial.pc with work := [.code [], .code []] ++ tailWork Bool.false "loc" "psum" A storage }

def Committed (width t off warp : Nat) (excl incl : Int) (cells : CellWrites) : Prop :=
  let l := launch width (sh width) cells 2
  let a := lane t
  ∃ f rs ws rs' ws',
    Run l (l.initial (state width)) [.agent a, .agent a, .agent a, .agent a] f ∧
    f.history = [.segment a rs ws, .issued a (readAt t off), .segment a rs' ws',
      .issued a (AlignedCommit.storeAt t warp incl)] ∧
    f.mem.cell ⟨.global 0, "psum", warp⟩ = .of .int incl ∧
    (f.mem.view a).regs .int [] (reg Bool.false "prefix_target") = some (Tile.scalar excl) ∧
    f.pending = [] ∧ f.pc a = some (.ready (after 2)) ∧
    (after 2).prepare (args cta width (oracle (sh width)) t) (f.mem.view a) =
      some ⟨⟨f.mem.view a, []⟩, some (arrival cta, nextPC cta Bool.false "loc" "psum" 2 storage)⟩

private theorem cut_mem {width t off : Nat} {out : Prefix} (hw : 16 ≤ width ∧ width ≤ 32)
    (ht : t < 1024) (active : t % 32 < width)
    (hit : (start 32 2).prepare (args cta width (oracle (sh width)) t) ((state width).view (lane t)) =
      some ⟨out, some (loadSiteGroup (loadId Bool.false) ⟨.global 0, "out", off⟩,
        resumePC Bool.false "loc" "psum" 2 storage)⟩) :
    out.state.mem = ((state width).view (lane t)).mem := by
  obtain ⟨ev,ready,mem,entry⟩ := compiled_entry_mem .bf16 "prof" "in" "out" "loc" "psum"
    "sig" "recv" "send" 16 32 2 Bool.true Bool.false cta width (oracle (sh width)) width t
    ((state width).view (lane t)) (show 0 < width by omega) ht (by decide) hw rfl rfl rfl rfl
  obtain ⟨_,first,frame,load⟩ := active_load_mem ready ⟨by omega,hw.2⟩ ht active
    cta width (oracle (sh width)) "loc" "psum" 2 storage
  have eq := Option.some.inj (hit.symm.trans (entry.trans load))
  have same : out = first := congrArg (fun r : CutResult => r.evaluated) eq
  exact same.symm ▸ frame.trans mem

private theorem append_two {P} {l : Launch P} {s m f : Config P} {a : Agent}
    (left : Run l s [.agent a,.agent a] m) (right : Run l m [.agent a,.agent a] f) :
    Run l s [.agent a,.agent a,.agent a,.agent a] f := by
  cases left with
  | cons first rest =>
    cases rest with
    | cons second stop =>
      cases stop
      exact .cons first (.cons second right)

private theorem lift {width t off warp : Nat} {excl incl : Int}
    (hw : 16 ≤ width ∧ width ≤ 32) (ht : t < 1024) (active : t % 32 < width)
    (cells : CellWrites) (cut out : Prefix)
    (first : (start 32 2).prepare (args cta width (oracle (sh width)) t) ((state width).view (lane t)) =
      some ⟨cut, some (loadSiteGroup (loadId Bool.false) ⟨.global 0, "out", off⟩,
        resumePC Bool.false "loc" "psum" 2 storage)⟩)
    (second : (afterRead (Int.ofNat (off+1)) 2).prepare
      (args cta width (oracle (sh width)) t) cut.state = some ⟨out,
        some (storeSiteGroup (AlignedPartial.storeId Bool.false) ⟨.global 0, "psum", warp⟩ incl, after 2)⟩)
    (target : out.state.regs .int [] (reg Bool.false "prefix_target") = some (Tile.scalar excl)) :
    Committed width t off warp excl incl cells := by
  obtain ⟨s,rs,ws,left,hist,_,pc,empty,view⟩ :=
    run_loaded (A := 2) ht (sh width) cells cut first (cut_mem hw ht active first)
  have clear : ∀ q, ¬ InFlight s.trace q := by
    rintro q ⟨tr,htr,_⟩
    simp [Machine.trace,hist,Occurrence.event?,Transfer.pending,readAt] at htr
  rw [← view] at second
  obtain ⟨f,rs',ws',right,hist',value,empty',pc',regs⟩ :=
    AlignedCommit.run_cut (A := 2) (cells := cells) pc empty clear second
  refine ⟨f,rs,ws,rs',ws',append_two left right,?_,value,?_,empty',pc',?_⟩
  · rw [hist',hist]; rfl
  · rw [regs]; exact target
  · exact AlignedArrival.after_store (cta := cta) (n := width) (show 0 < width by omega)
      ht Bool.false "loc" "psum" 2 storage (oracle (sh width)) ⟨.global 0,"psum",warp⟩
      incl [] _

private theorem fits (width : Nat) (hi : width ≤ 32) (w : Fin 32) :
    warpTotalInt (vector width w) < (2 ^ 31 : Int) := by
  unfold warpTotalInt
  apply lt_of_le_of_lt (b := ∑ _j ∈ Finset.range 32, (1024 : Int))
  · apply Finset.sum_le_sum
    intro j _
    have bound : w.val * width ≤ 31 * 32 := Nat.mul_le_mul (by omega) hi
    unfold vector
    split_ifs <;> omega
  · norm_num

/-- Each warp can issue the last valid lane's load and commit its own
partial. These runs start separately. No simultaneous arrival or
progress through the barrier is assumed. -/
theorem last (width : Nat) (w i : Fin 32) (hw : 16 ≤ width ∧ width ≤ 32)
    (isLast : i.val + 1 = width) (cells : CellWrites) :
    Committed width (w.val * 32 + i.val) (w.val * width + i.val) w.val
      (total (vector width w) i.val) (total (vector width w) width) cells := by
  let t := w.val * 32 + i.val
  let off := w.val * width + i.val
  let s := (state width).view (lane t)
  have ht : t < 1024 := by unfold t; omega
  have active : i.val < width := by omega
  have runs := AlignedCompiled.row .bf16 "prof" "in" "out" "loc" "psum" "sig" "recv" "send"
    16 32 2 Bool.true Bool.false cta width width w i s (vector width)
    (show 0 < width by omega) rfl (by decide) hw
    (fun j => by unfold vector; split <;> omega) (fits _ hw.2 _)
    (fun j h => by simp [vector, Nat.not_lt.mpr h]) rfl rfl rfl
  obtain ⟨_, cut, first, resume⟩ := runs.1 active
  let l := launch width (sh width) cells 2
  let m := (l.initial (state width)).toMachine
  have q : address cta "out" width (w.val * 32 + i.val) = ⟨.global 0,"out",off⟩ := by
    unfold address offset
    rw [show (w.val * 32 + i.val) / 32 = w.val by omega,
      show (w.val * 32 + i.val) % 32 = i.val by omega]
    rfl
  have read : m.mem.cell (address cta "out" width (w.val * 32 + i.val)) =
      .of .int (Int.ofNat (off+1)) := by rw [q]; rfl
  have value : vector width w i = Int.ofNat (off+1) := if_pos active
  have endRow := (resume l m (by rw [read]; rfl) (by rw [read, value]; rfl)).2
  obtain ⟨out, _, target, _, result⟩ := endRow
  rw [if_pos isLast, read, q] at result
  rw [q] at first
  exact lift hw ht (by unfold t; omega) cells cut out first result target

#axiomsClean cut_mem
/--
info: Trust assumptions used by cut_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions cut_mem

#axiomsClean append_two
/--
info: Trust assumptions used by append_two:
  none
-/
#guard_msgs in
#print_trust_assumptions append_two

#axiomsClean lift
/--
info: Trust assumptions used by lift:
  none
-/
#guard_msgs in
#print_trust_assumptions lift

#axiomsClean fits
/--
info: Trust assumptions used by fits:
  none
-/
#guard_msgs in
#print_trust_assumptions fits

#axiomsClean last
/--
info: Trust assumptions used by last:
  none
-/
#guard_msgs in
#print_trust_assumptions last

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedStoreRun
