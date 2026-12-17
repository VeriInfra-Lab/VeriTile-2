import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRow

/-! #1530. Warp zero scans a full batch of partial sums at the compiled
second-phase sites. Batch zero skips the prior-batch load and enters
the row-end loop with the inclusive sum and its original row target. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanExtract ScanBridge ScanI32 ScanExec AlignedExtract AlignedEntry AlignedLoad
open AlignedExec (reg Storage)
open private visitNodes visitNode Prefix.run stepPrefixCode Advance Advance.more
  startsWith_iff_append from VeriTile.Dist.Frontend.TritonDist.Segments
open private helper_ne_proc siteReg_ne_proc from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter

open private adapter site_fresh five from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedWarp
open private Safe arm_safe from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedShuffleMem
open private append_more from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRow
open private reg_eq reg_ctrl from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExec

variable {b : Bool} {n : Nat} {cta : Cta} {i : Fin 32} {ev : Prefix}

def upStartPC : Cursor := { AlignedPartial.pc with ctaPhase := 1 }
def rowEndPC : Cursor := { upStartPC with warpStep := 11 }

def secondRest (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) : List Node :=
  match alignedLoopBody (scanLayout b) loc psum A 32 st with
  | _ :: _ :: _ :: _ :: .branch _ yes _ :: _ => yes.drop 2
  | _ => []

private def phaseCtrl (b : Bool) := ((scanLayout b).ctrl ++ "_1_3") ++ "_0_9"
private def base (b : Bool) := (scanLayout b).helperBase + 10 + 5
private def key (b : Bool) := phaseCtrl b ++ "_0_5"

private theorem distinct (b : Bool) :
    let h := base b
    helper h ≠ helper (h + 1) ∧ helper h ≠ helper (h + 2) ∧
    helper h ≠ helper (h + 3) ∧ helper h ≠ helper (h + 4) ∧
    helper (h + 1) ≠ helper (h + 2) ∧ helper (h + 1) ≠ helper (h + 3) ∧
    helper (h + 1) ≠ helper (h + 4) ∧ helper (h + 2) ≠ helper (h + 3) ∧
    helper (h + 2) ≠ helper (h + 4) ∧ helper (h + 3) ≠ helper (h + 4) := by
  cases b <;> decide

private theorem key_fresh {c : String} (hc : c.startsWith (key b)) (k : Nat) : c ≠ helper k := by
  obtain ⟨rest,rfl⟩ := (startsWith_iff_append c _ (by cases b <;> decide)).mp hc
  intro heq
  have := congrArg String.toList heq
  cases b <;> simp [key, phaseCtrl, scanLayout, helper, String.toList_append] at this

private theorem keep (b : Bool) (r : String) : ¬ (reg b r).startsWith (key b) := by
  intro hc
  obtain ⟨rest,heq⟩ := (startsWith_iff_append _ _ (by cases b <;> decide)).mp hc
  have := congrArg String.toList heq
  cases b <;> simp [key, phaseCtrl, scanLayout, reg, String.toList_append] at this

private def setup (b : Bool) : List Stmt :=
  let h := base b
  [.assign .int [] (helper h) (.ref .int [] (reg b "val")),
   .assign .nat [] (helper (h + 1)) (.ref .nat [] (reg b "lane_id")),
   .assign .int [] (helper (h + 2)) (.ref .int [] (reg b "num_tiles_this_iter")),
   .assign .int [] (helper (h + 3)) (.constInt 1),
   .assign .bool [] (key b ++ "_condition") (guardOp (helper (h + 2)) (helper (h + 3)))]

private def arm (b : Bool) (st : Storage) :=
  let h := base b
  let s := (scanLayout b).siteBase + 19 + 13
  warpPrefixArmNodes st (helper h) (helper (h + 1)) (helper (h + 2))
    (helper (h + 3)) (helper (h + 4)) (key b) [s, s + 1, s + 2, s + 3, s + 4]

set_option maxHeartbeats 2400000 in
private theorem second_arm (rank : cta.rank < n) (pid : cta.pid.length = 1)
    (st : Storage) (o : WarpPremiseOracle)
    (x : WarpVec Int) (nn : ∀ j, 0 ≤ x j) (lim : warpTotalInt x < (2 ^ 31 : Int))
    (oracle : ∀ j < 5, CudaShflUpWarpStepI32 0
      ((scanLayout b).siteBase + 19 + 13 + j) (6+j) (2^j) (windowSumInt j x) o)
    (val : ev.state.regs .int [] (reg b "val") = some (Tile.scalar (x i)))
    (len : ev.state.regs .int [] (reg b "num_tiles_this_iter") = some (Tile.scalar (32 : Int)))
    (lane : ev.state.regs .nat [] (reg b "lane_id") = some (Tile.scalar i.val)) :
    ∃ out : Prefix,
      visitNodes (args cta n o i.val) [.code (setup b), .branch (key b ++ "_condition")
        (arm b st) []] ev upStartPC = some (Advance.more out rowEndPC) ∧
      out.state.regs .int [] (helper (base b)) = some (Tile.scalar (windowSumInt 5 x i)) ∧
      out.state.mem = ev.state.mem ∧
      ∀ d sh r, out.state.regs d sh (reg b r) = ev.state.regs d sh (reg b r) := by
  let cfg := adapter rank pid b st
  let h := base b
  have ds := distinct b
  have guard : (1 : Int) < min ((32 : Int) * 2) 32 := by decide
  have rh : ∀ k r, reg b r ≠ helper k := fun k r => Ne.symm (helper_ne_proc cfg k r)
  have kf : ∀ k, helper k ≠ key b ++ "_condition" :=
    fun k => Ne.symm (key_fresh (b := b)
      (string_startsWith_of_eq_append (by cases b <;> decide) rfl) k)
  let s := (((((ev.state.setReg (helper h) .int [] (Tile.scalar (x i))).setReg
      (helper (h + 1)) .nat [] (Tile.scalar i.val)).setReg
      (helper (h + 2)) .int [] (Tile.scalar (32 : Int))).setReg
      (helper (h + 3)) .int [] (Tile.scalar (1 : Int))).setReg
      (key b ++ "_condition") .bool [] (Tile.scalar Bool.true))
  have step : stepPrefixCode (setup b) ev.state = some s := by
    unfold setup
    dsimp only
    rw [stepPrefixCode_assign (by simp [val]; rfl)]
    rw [stepPrefixCode_assign (by simp [BlockState.setReg, rh, lane]; rfl)]
    rw [stepPrefixCode_assign (by simp [BlockState.setReg, rh, len]; rfl)]
    rw [stepPrefixCode_assign (by simp [evalOp]; rfl)]
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      rw [evalOp_guardOp (vl := (32 : Int)) (vc := 1)
        (by simp [BlockState.setReg, ds.2.2.2.2.2.2.2.1])
        (by simp [BlockState.setReg])]
      rw [decide_eq_true guard])]
    rfl
  let start : Prefix := ⟨s, ev.code ++ setup b⟩
  have run : Prefix.run ev (setup b) = some start := prefixRun_eq rfl step
  have yes : start.state.regs .bool [] (key b ++ "_condition") =
      some (Tile.scalar Bool.true) := by simp [start,s,BlockState.setReg]
  have armRun := visitNodes_warpPrefixArm (cfg := cfg) (oracle := o)
    (w := 0) (by change 0 < 32; decide) (l := i) (sBase := (scanLayout b).siteBase + 19 + 13)
    (cond := key b) ds
    (fun j _ s => ⟨site_fresh _ _ s, site_fresh _ _ s, site_fresh _ _ s,
      site_fresh _ _ s, site_fresh _ _ s⟩)
    (by cases b <;> decide)
    (fun c hc => ⟨key_fresh hc _, key_fresh hc _, key_fresh hc _, key_fresh hc _, key_fresh hc _⟩)
    (lenVal := 32) (by decide) nn lim (ws0 := 6) (fun j hj _ => oracle j hj) (ev := start) (pc := upStartPC)
    (by simp [start,s,h,BlockState.setReg,kf,ds.1,ds.2.1,ds.2.2.1,windowSumInt_zero])
    (by simp [start,s,h,BlockState.setReg,kf,ds.2.2.2.2.1,ds.2.2.2.2.2.1])
    (by simp [start,s,h,BlockState.setReg,kf,ds.2.2.2.2.2.2.2.1])
    (by simp [start,s,h,BlockState.setReg,kf]) rfl guard
  obtain ⟨out,hit,inc,frame⟩ := armRun
  rw [five (width := 32) (by decide)] at hit inc
  have same (d sh) (r : String) :
      out.state.regs d sh (reg b r) = ev.state.regs d sh (reg b r) := by
    have ne : reg b r ≠ key b ++ "_condition" := fun e =>
      keep b r (string_startsWith_of_eq_append (by cases b <;> decide) e)
    rw [frame d sh _ (rh _ _) (rh _ _) (rh _ _)
      (fun j _ suf => Ne.symm (siteReg_ne_proc cfg _ suf r)) (keep b r)]
    simp [start,s,BlockState.setReg,rh,ne]
  simp only [Nat.zero_mul,Nat.zero_add] at hit
  change visitNodes (args cta n o i.val) (arm b st) start upStartPC =
    some (Advance.more out rowEndPC) at hit
  have safe : Safe (arm b st) := by
    unfold arm
    apply arm_safe
  have mem : out.state.mem = start.state.mem := safe hit
  refine ⟨out, ?_, inc, mem, same⟩
  simp [visitNodes, visitNode, run, yes, hit]

private def consume (b : Bool) : List Stmt :=
  [.assign .int [] (reg b "prefix_inclusive") (.ref .int [] (helper (base b))),
   .assign .bool [] (phaseCtrl b ++ "_0_7_condition")
     (.gt .int .nil (.ref .int [] (reg b "i")) (.constInt 0))]

private def bounds (b : Bool) : List Stmt :=
  [.assign .int [] (AlignedExec.ctrl b ++ "_start") (.constInt 0),
   .assign .int [] (AlignedExec.ctrl b ++ "_stop") (.ref .int [] (reg b "num_tiles_this_iter")),
   .assign .nat [] (AlignedExec.ctrl b ++ "_step") (.constNat 1)]

private def previous (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) : List Node :=
  match (secondRest b loc psum A st).drop 3 with
  | .branch _ yes _ :: _ => yes
  | _ => []

private theorem split_warp (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) :
    (secondRest b loc psum A st).take 5 =
      [.code (setup b), .branch (key b ++ "_condition") (arm b st) []] ++
      [.code (consume b), .branch (phaseCtrl b ++ "_0_7_condition") (previous b loc psum A st) [],
       .code (bounds b)] := by
  cases b <;> rfl

private theorem reg_phase (b : Bool) (r : String) :
    reg b r ≠ phaseCtrl b ++ "_0_7_condition" := by
  intro e
  have := congrArg String.toList e
  cases b <;> simp [reg, phaseCtrl, scanLayout, String.toList_append] at this

attribute [local simp] reg_eq reg_ctrl reg_phase

set_option maxHeartbeats 1600000 in
/-- Execute the five compiled nodes after the partial-sum load in batch
zero. The shuffle oracle is constrained at the second arm's five sites.
The result stops before the row-end loop. -/
theorem second_warp (rank : cta.rank < n) (pid : cta.pid.length = 1)
    (loc psum : RegionName) (A : Nat) (st : Storage) (o : WarpPremiseOracle)
    (x : WarpVec Int) (nn : ∀ j, 0 ≤ x j) (lim : warpTotalInt x < (2 ^ 31 : Int))
    (oracle : ∀ j < 5, CudaShflUpWarpStepI32 0
      ((scanLayout b).siteBase + 19 + 13 + j) (6+j) (2^j) (windowSumInt j x) o)
    (val : ev.state.regs .int [] (reg b "val") = some (Tile.scalar (x i)))
    (batch : ev.state.regs .int [] (reg b "i") = some (Tile.scalar (0 : Int)))
    (tiles : ev.state.regs .int [] (reg b "num_tiles_per_row") = some (Tile.scalar (1 : Int)))
    (len : ev.state.regs .int [] (reg b "num_tiles_this_iter") = some (Tile.scalar (32 : Int)))
    (lane : ev.state.regs .nat [] (reg b "lane_id") = some (Tile.scalar i.val)) :
    ∃ out : Prefix,
      visitNodes (args cta n o i.val) ((secondRest b loc psum A st).take 5) ev upStartPC =
        some (Advance.more out rowEndPC) ∧
      AlignedExec.Entry b i (AlignedRow.total x (i.val + 1)) out.state ∧
      out.state.regs .int [] (reg b "num_tiles_this_iter") = some (Tile.scalar (32 : Int)) ∧
      out.state.regs .int [] (reg b "prefix_target") = ev.state.regs .int [] (reg b "prefix_target") ∧
      out.state.mem = ev.state.mem := by
  obtain ⟨mid, hit, inc, mem, same⟩ := second_arm (ev := ev) (i := i) rank pid st o x nn lim oracle val len lane
  have sum : windowSumInt 5 x i = AlignedRow.total x (i.val + 1) := by
    rw [AlignedRow.prefix_sum]
    unfold AlignedRow.total
    rw [Finset.sum_range_succ, dif_pos i.isLt]
  rw [sum] at inc
  let s1 := mid.state.setReg (reg b "prefix_inclusive") .int []
    (Tile.scalar (AlignedRow.total x (i.val + 1)))
  let s2 := s1.setReg (phaseCtrl b ++ "_0_7_condition") .bool [] (Tile.scalar Bool.false)
  let skip : Prefix := ⟨s2, mid.code ++ consume b⟩
  have first : Prefix.run mid (consume b) = some skip := by
    apply prefixRun_eq rfl
    unfold consume
    rw [stepPrefixCode_assign (v := Tile.scalar (AlignedRow.total x (i.val + 1))) (by simp [inc])]
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.false) (by
      simp [evalOp, BlockState.setReg, same, batch, Tile.cop, ComparableDType.gt,
        -Tile.scalar_eta, Tile.scalar])]
    rfl
  have no : skip.state.regs .bool [] (phaseCtrl b ++ "_0_7_condition") =
      some (Tile.scalar Bool.false) := by simp [skip, s2, BlockState.setReg]
  let s3 := s2.setReg (AlignedExec.ctrl b ++ "_start") .int [] (Tile.scalar (0 : Int))
  let s4 := s3.setReg (AlignedExec.ctrl b ++ "_stop") .int [] (Tile.scalar (32 : Int))
  let s5 := s4.setReg (AlignedExec.ctrl b ++ "_step") .nat [] (Tile.scalar 1)
  let out : Prefix := ⟨s5, skip.code ++ bounds b⟩
  have last : Prefix.run skip (bounds b) = some out := by
    apply prefixRun_eq rfl
    unfold bounds
    rw [stepPrefixCode_assign (v := Tile.scalar (0 : Int)) (by simp [evalOp])]
    rw [stepPrefixCode_assign (v := Tile.scalar (32 : Int)) (by
      simp [skip, s2, s1, BlockState.setReg, same, len])]
    rw [stepPrefixCode_assign (v := Tile.scalar 1) (by simp)]
    rfl
  refine ⟨out, ?_, ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩, ?_, ?_, mem⟩
  · rw [split_warp, append_more hit]
    simp [visitNodes, visitNode, first, no, last]
  all_goals simp [out, s5, s4, s3, s2, s1, BlockState.setReg, same, batch, tiles, len, lane]

#axiomsClean distinct
/--
info: Trust assumptions used by distinct:
  none
-/
#guard_msgs in
#print_trust_assumptions distinct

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

#axiomsClean second_arm
/--
info: Trust assumptions used by second_arm:
  none
-/
#guard_msgs in
#print_trust_assumptions second_arm

#axiomsClean split_warp
/--
info: Trust assumptions used by split_warp:
  none
-/
#guard_msgs in
#print_trust_assumptions split_warp

#axiomsClean reg_phase
/--
info: Trust assumptions used by reg_phase:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_phase

#axiomsClean second_warp
/--
info: Trust assumptions used by second_warp:
  none
-/
#guard_msgs in
#print_trust_assumptions second_warp

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
