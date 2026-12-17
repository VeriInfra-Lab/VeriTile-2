import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedPartial
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedOracle

/-! #1530. Run the five up-shuffles of the aligned first batch. The
register names, condition and site numbers are those of the aligned arm.
The common shuffle interpreter is independent of the alignment amount. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedWarp
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanExtract ScanBridge ScanI32 ScanExec AlignedExtract AlignedEntry AlignedLoad
open AlignedExec (reg Storage)
open private visitNodes visitNode Prefix.run stepPrefixCode Advance Advance.more
  startsWith_iff_append from VeriTile.Dist.Frontend.TritonDist.Segments
open private helper_ne_proc siteReg_ne_proc from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter

variable {b : Bool} {width n : Nat} {cta : Cta} {warp lane : Fin 32} {ev : Prefix}

/-- Only the common lane arguments, register layout and storage are used
by visitNodes_warpPrefixArm. Never use this adapter's flat body. -/
private def adapter (rank : cta.rank < n) (pid : cta.pid.length = 1)
    (b : Bool) (st : Storage) : ScanConfig where
  cta := cta
  numRanks := n
  rankLt := rank
  pidLen := pid
  outs := "out"
  loc := "loc"
  psum := "psum"
  outsGlobal := fun _ _ _ => rfl
  locGlobal := fun _ _ _ => rfl
  psumGlobal := fun _ _ _ => rfl
  disjoint_outs_psum := by decide
  disjoint_outs_loc := by decide
  disjoint_psum_loc := by decide
  hasInputOff := b
  align := 1
  alignLe := by decide
  numWarps := 32
  warpsPos := by decide
  warpsLe := by decide
  M := 32
  N := 32
  storage := st

private def base (b : Bool) := (scanLayout b).helperBase + 10
private def key (b : Bool) := control b ++ "_0_5"

private theorem distinct (b : Bool) :
    let h := base b
    helper h ≠ helper (h + 1) ∧ helper h ≠ helper (h + 2) ∧
    helper h ≠ helper (h + 3) ∧ helper h ≠ helper (h + 4) ∧
    helper (h + 1) ≠ helper (h + 2) ∧ helper (h + 1) ≠ helper (h + 3) ∧
    helper (h + 1) ≠ helper (h + 4) ∧ helper (h + 2) ≠ helper (h + 3) ∧
    helper (h + 2) ≠ helper (h + 4) ∧ helper (h + 3) ≠ helper (h + 4) := by
  cases b <;> decide

private theorem site_fresh (s k : Nat) (suf : String) : siteReg s suf ≠ helper k := by
  intro heq
  have := congrArg String.toList heq
  simp [siteReg, helper, String.toList_append] at this

private theorem key_fresh {c : String} (hc : c.startsWith (key b)) (k : Nat) : c ≠ helper k := by
  obtain ⟨rest,rfl⟩ := (startsWith_iff_append c _ (by cases b <;> decide)).mp hc
  intro heq
  have := congrArg String.toList heq
  cases b <;> simp [key, AlignedLoad.control, scanLayout, helper, String.toList_append] at this

private theorem keep (b : Bool) (r : String) : ¬ (reg b r).startsWith (key b) := by
  intro hc
  obtain ⟨rest,heq⟩ := (startsWith_iff_append _ _ (by cases b <;> decide)).mp hc
  have := congrArg String.toList heq
  cases b <;> simp [key, AlignedLoad.control, scanLayout, reg, String.toList_append] at this

private def setup (b : Bool) : List Stmt :=
  let h := base b
  [.assign .int [] (helper h) (.ref .int [] (reg b "val")),
   .assign .nat [] (helper (h + 1)) (.ref .nat [] (reg b "lane_id")),
   .assign .int [] (helper (h + 2)) (.ref .int [] (reg b "valid_len")),
   .assign .int [] (helper (h + 3)) (.constInt 1),
   .assign .bool [] (key b ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))]

private def arm (b : Bool) (st : Storage) :=
  let h := base b
  let s := (scanLayout b).siteBase + 19 + 5
  warpPrefixArmNodes st (helper h) (helper (h + 1)) (helper (h + 2))
    (helper (h + 3)) (helper (h + 4)) (key b) [s, s + 1, s + 2, s + 3, s + 4]

private theorem split (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) :
    (rowRest b loc psum A st).take 2 =
      [.code (setup b), .branch (key b ++ "_condition") (arm b st) []] := rfl

private theorem five (lo : 16 ≤ width) : warpPrefixStages width = 5 := by
  have eq : min ((width : Int) * 2) 32 = 32 := by omega
  simp [warpPrefixStages, eq]

/- Execute the setup and the guard-selected arm on the actual live
register file. The source's 16–32 column range takes all five stages. -/
set_option maxHeartbeats 2400000 in
theorem advance (rank : cta.rank < n) (pid : cta.pid.length = 1)
    (loc psum : RegionName) (A : Nat) (st : Storage) (o : WarpPremiseOracle)
    (lo : 16 ≤ width) (hi : width ≤ 32)
    (x : WarpVec Int) (nn : ∀ j, 0 ≤ x j) (lim : warpTotalInt x < (2 ^ 31 : Int))
    (oracle : ∀ j < 5, CudaShflUpWarpStepI32 warp.val
      ((scanLayout b).siteBase + 19 + 5 + j) (1+j) (2^j) (windowSumInt j x) o)
    (live : Live b width (warp.val * 32 + lane.val) (x lane) ev.state) :
    ∃ out : Prefix,
      visitNodes (args cta n o (warp.val * 32 + lane.val))
        ((rowRest b loc psum A st).take 2) ev bodyPC =
        some (Advance.more out AlignedPartial.pc) ∧
      AlignedPartial.Ready b width warp lane (windowSumInt 5 x lane) (x lane) out.state := by
  let cfg := adapter rank pid b st
  let h := base b
  have ds := distinct b
  have guard : (1 : Int) < min ((width : Int) * 2) 32 := by omega
  have lh : ev.state.regs .nat [] (reg b "lane_id") = some (Tile.scalar lane.val) := by
    rw [live.lane, show (warp.val * 32 + lane.val) % 32 = lane.val by omega]
  have wh : ev.state.regs .int [] (reg b "warp_task_id") = some (Tile.scalar (warp.val : Int)) := by
    rw [live.task, show (warp.val * 32 + lane.val) / 32 = warp.val by omega]
  have rh : ∀ k r, reg b r ≠ helper k := fun k r => Ne.symm (helper_ne_proc cfg k r)
  have kf : ∀ k, helper k ≠ key b ++ "_condition" :=
    fun k => Ne.symm (key_fresh (b := b)
      (string_startsWith_of_eq_append (by cases b <;> decide) rfl) k)
  let s := (((((ev.state.setReg (helper h) .int [] (Tile.scalar (x lane))).setReg
      (helper (h + 1)) .nat [] (Tile.scalar lane.val)).setReg
      (helper (h + 2)) .int [] (Tile.scalar (width : Int))).setReg
      (helper (h + 3)) .int [] (Tile.scalar (1 : Int))).setReg
      (key b ++ "_condition") .bool [] (Tile.scalar Bool.true))
  have step : stepPrefixCode (setup b) ev.state = some s := by
    unfold setup
    dsimp only
    rw [stepPrefixCode_assign (by simp [live.val]; rfl)]
    rw [stepPrefixCode_assign (by simp [BlockState.setReg, rh, lh]; rfl)]
    rw [stepPrefixCode_assign (by simp [BlockState.setReg, rh, live.len]; rfl)]
    rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      rw [evalOp_guardOp (vl := (width : Int)) (vc := 1)
        (by simp [BlockState.setReg, ds.2.2.2.2.2.2.2.1])
        (by simp [BlockState.setReg])]
      rw [decide_eq_true guard])]
    rfl
  let start : Prefix := ⟨s, ev.code ++ setup b⟩
  have run : Prefix.run ev (setup b) = some start := prefixRun_eq rfl step
  have yes : start.state.regs .bool [] (key b ++ "_condition") =
      some (Tile.scalar Bool.true) := by simp [start,s,BlockState.setReg]
  have armRun := visitNodes_warpPrefixArm (cfg := cfg) (oracle := o)
    (w := warp.val) warp.isLt (l := lane) (sBase := (scanLayout b).siteBase + 19 + 5)
    (cond := key b) ds
    (fun j _ s => ⟨site_fresh _ _ s, site_fresh _ _ s, site_fresh _ _ s,
      site_fresh _ _ s, site_fresh _ _ s⟩)
    (by cases b <;> decide)
    (fun c hc => ⟨key_fresh hc _, key_fresh hc _, key_fresh hc _, key_fresh hc _, key_fresh hc _⟩)
    hi nn lim (ws0 := 1) (fun j hj _ => oracle j hj) (ev := start) (pc := bodyPC)
    (by simp [start,s,h,BlockState.setReg,kf,ds.1,ds.2.1,ds.2.2.1,windowSumInt_zero])
    (by simp [start,s,h,BlockState.setReg,kf,ds.2.2.2.2.1,ds.2.2.2.2.2.1])
    (by simp [start,s,h,BlockState.setReg,kf,ds.2.2.2.2.2.2.2.1])
    (by simp [start,s,h,BlockState.setReg,kf]) rfl guard
  obtain ⟨out,hit,inc,frame⟩ := armRun
  rw [five lo] at hit inc
  have same (d sh) (r : String) :
      out.state.regs d sh (reg b r) = ev.state.regs d sh (reg b r) := by
    have ne : reg b r ≠ key b ++ "_condition" := fun e =>
      keep b r (string_startsWith_of_eq_append (by cases b <;> decide) e)
    rw [frame d sh _ (rh _ _) (rh _ _) (rh _ _)
      (fun j _ suf => Ne.symm (siteReg_ne_proc cfg _ suf r)) (keep b r)]
    simp [start,s,BlockState.setReg,rh,ne]
  change visitNodes (args cta n o (warp.val * 32 + lane.val)) (arm b st) start bodyPC =
    some (Advance.more out AlignedPartial.pc) at hit
  refine ⟨out, ?_, inc, (same _ _ _).trans live.val, (same _ _ _).trans lh,
    (same _ _ _).trans live.len, (same _ _ _).trans wh,
    ⟨(same _ _ _).trans live.lane, (same _ _ _).trans live.len,
     (same _ _ _).trans live.task, (same _ _ _).trans live.warp,
     (same _ _ _).trans live.tiles, (same _ _ _).trans live.total,
     (same _ _ _).trans live.batch, (same _ _ _).trans live.start⟩⟩
  rw [split]
  simp [visitNodes, visitNode, run, yes, hit]

#axiomsClean distinct
/--
info: Trust assumptions used by distinct:
  none
-/
#guard_msgs in
#print_trust_assumptions distinct

#axiomsClean site_fresh
/--
info: Trust assumptions used by site_fresh:
  none
-/
#guard_msgs in
#print_trust_assumptions site_fresh

#axiomsClean key_fresh
/--
info: Trust assumptions used by key_fresh:
  none
-/
#guard_msgs in
#print_trust_assumptions key_fresh

#axiomsClean keep
/--
info: Trust assumptions used by keep:
  none
-/
#guard_msgs in
#print_trust_assumptions keep

#axiomsClean split
/--
info: Trust assumptions used by split:
  none
-/
#guard_msgs in
#print_trust_assumptions split

#axiomsClean five
/--
info: Trust assumptions used by five:
  none
-/
#guard_msgs in
#print_trust_assumptions five

#axiomsClean advance
/--
info: Trust assumptions used by advance:
  none
-/
#guard_msgs in
#print_trust_assumptions advance

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedWarp
