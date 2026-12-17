import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad

/-! #1530. D2 phase-one suffix after the row shuffle.
The inclusive result is an input register. The compiled branch computes the
exclusive target and emits a partial-sum store only on the last valid lane.
The cut precedes the memory effect and the next synchronization site. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedPartial
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec AlignedExtract
open AlignedExec (reg Storage)
open AlignedEntry (args bodyPC)
open AlignedLoad (control rowRest RowRegs)
open private visitNodes visitNode visitSite lowerSite lowerExtra
  Prefix.run stepPrefixCode Advance Advance.more Advance.cut
  projectAccess seedInactive operandName CallSite.operandType readOperand operandValue
  operandAddress pointerAddr CallSite.checkedReading reordered
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private le_evalAddr_eq le_evalOp_store
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec
open private tile_ptrAdd_scalar from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter
open private reg_eq reg_ctrl from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad

def pc : Cursor := { bodyPC with warpStep := 6 }
def storeId (b : Bool) := (scanLayout b).siteBase + 19 + 10

structure Ready (b : Bool) (width : Nat) (w l : Fin 32) (inclusive value : Int)
    (s : BlockState) : Prop where
  inclusive : s.regs .int [] (helper ((scanLayout b).helperBase + 10)) = some (Tile.scalar inclusive)
  value : s.regs .int [] (reg b "val") = some (Tile.scalar value)
  lane : s.regs .nat [] (reg b "lane_id") = some (Tile.scalar l.val)
  len : s.regs .int [] (reg b "valid_len") = some (Tile.scalar (width : Int))
  warp : s.regs .int [] (reg b "warp_task_id") = some (Tile.scalar (w.val : Int))
  regs : RowRegs b width (w.val * 32 + l.val) s

variable {b : Bool} {width : Nat} {warp lane : Fin 32} {inclusive value : Int} {ev : Prefix}

private def targets (b : Bool) : List Stmt :=
  [.assign .int [] (reg b "prefix_inclusive") (.ref .int [] (helper ((scanLayout b).helperBase + 10))),
   .assign .int [] (reg b "prefix_target")
     (.sub .int .nil (.ref .int [] (reg b "prefix_inclusive")) (.ref .int [] (reg b "val"))),
   .assign .bool [] (control b ++ "_0_8_condition")
     (.eq .int .nil (.castNatToInt (.ref .nat [] (reg b "lane_id")))
       (.sub .int .nil (.ref .int [] (reg b "valid_len")) (.constInt 1)))]

private def operands (b : Bool) (psum : RegionName) : List Stmt :=
  [.assign .ptr [] (siteReg (storeId b) "_arg0")
     (.ptrAdd .nil (.ptrBase psum) (.castIntToNat (.ref .int [] (reg b "warp_task_id")))),
   .assign .int [] (siteReg (storeId b) "_arg1") (.ref .int [] (reg b "prefix_inclusive"))]

private theorem split_suffix (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) :
    (rowRest b loc psum A st).drop 2 =
      [.code (targets b), .branch (control b ++ "_0_8_condition")
        [.code (operands b psum), .site (mkStoreSite (storeId b) st)] []] := by
  rfl

private theorem reg_site (b : Bool) (r s : String) : reg b r ≠ siteReg (storeId b) s := by
  intro eq
  have := congrArg String.toList eq
  cases b <;> simp [reg, siteReg, scanLayout, String.toList_append] at this

attribute [local simp] reg_eq reg_ctrl reg_site

private theorem run_targets (h : Ready b width warp lane inclusive value ev.state) :
    ∃ out, Prefix.run ev (targets b) = some out ∧ out.state.mem = ev.state.mem ∧
      out.state.regs .int [] (reg b "prefix_target") = some (Tile.scalar (inclusive - value)) ∧
      RowRegs b width (warp.val * 32 + lane.val) out.state ∧
      out.state.regs .int [] (reg b "prefix_inclusive") = some (Tile.scalar inclusive) ∧
      out.state.regs .int [] (reg b "warp_task_id") = some (Tile.scalar (warp.val : Int)) ∧
      out.state.regs .bool [] (control b ++ "_0_8_condition") =
        some (Tile.scalar (decide (lane.val + 1 = width))) := by
  let s1 := ev.state.setReg (reg b "prefix_inclusive") .int [] (Tile.scalar inclusive)
  let s2 := s1.setReg (reg b "prefix_target") .int [] (Tile.scalar (inclusive - value))
  let s3 := s2.setReg (control b ++ "_0_8_condition") .bool []
    (Tile.scalar (decide (lane.val + 1 = width)))
  refine ⟨⟨s3, ev.code ++ targets b⟩, ?_, rfl, ?_, ?_, ?_⟩
  · apply prefixRun_eq (by rfl)
    unfold targets
    rw [stepPrefixCode_assign (v := Tile.scalar inclusive) (by simp [h.inclusive])]
    rw [stepPrefixCode_assign (v := Tile.scalar (inclusive - value)) (by
      simp [BlockState.setReg, h.value, Tile.bop, NumericDType.sub,
        -Tile.scalar_eta, Tile.scalar])]
    rw [stepPrefixCode_assign (v := Tile.scalar (decide (lane.val + 1 = width))) (by
      have same : decide ((lane.val : Int) = (width : Int) - 1) =
          decide (lane.val + 1 = width) := by apply decide_eq_decide.mpr; omega
      simp [evalOp, BlockState.setReg, h.lane, h.len, Tile.bop, Tile.cop, NumericDType.sub,
        ComparableDType.eq, -Tile.scalar_eta, Tile.scalar, same])]
    rfl
  · simp [s3, s2, s1, BlockState.setReg]
  · constructor <;> simp [s3, s2, s1, BlockState.setReg, h.regs.lane, h.regs.len, h.regs.task,
      h.regs.warp, h.regs.tiles, h.regs.total, h.regs.batch, h.regs.start]
  · simp [s3, s2, s1, BlockState.setReg, h.warp]

private theorem run_operands (psum : RegionName)
    (target : ev.state.regs .int [] (reg b "prefix_target") = some (Tile.scalar (inclusive - value)))
    (inc : ev.state.regs .int [] (reg b "prefix_inclusive") = some (Tile.scalar inclusive))
    (regs : RowRegs b width (warp.val * 32 + lane.val) ev.state)
    (task : ev.state.regs .int [] (reg b "warp_task_id") = some (Tile.scalar (warp.val : Int))) :
    ∃ out, Prefix.run ev (operands b psum) = some out ∧ out.state.mem = ev.state.mem ∧
      out.state.regs .int [] (reg b "prefix_target") = some (Tile.scalar (inclusive - value)) ∧
      RowRegs b width (warp.val * 32 + lane.val) out.state ∧
      out.state.regs .ptr [] (siteReg (storeId b) "_arg0") = some (Tile.scalar (psum, warp.val)) ∧
      out.state.regs .int [] (siteReg (storeId b) "_arg1") = some (Tile.scalar inclusive) := by
  let s1 := ev.state.setReg (siteReg (storeId b) "_arg0") .ptr [] (Tile.scalar (psum, warp.val))
  let s2 := s1.setReg (siteReg (storeId b) "_arg1") .int [] (Tile.scalar inclusive)
  refine ⟨⟨s2, ev.code ++ operands b psum⟩, ?_, rfl, ?_, ?_, ?_, ?_⟩
  · apply prefixRun_eq (by rfl)
    unfold operands
    rw [stepPrefixCode_assign (v := Tile.scalar (psum, warp.val)) (by
      simp [evalOp, task, tile_ptrAdd_scalar])]
    rw [stepPrefixCode_assign (v := Tile.scalar inclusive) (by
      simp [BlockState.setReg, inc])]
    rfl
  · simp [s2, s1, BlockState.setReg, target]
  · constructor <;> simp [s2, s1, BlockState.setReg, regs.lane, regs.len, regs.task, regs.warp,
      regs.tiles, regs.total, regs.batch, regs.start]
  · simp [s2, s1, BlockState.setReg, siteReg]
  · simp [s2, BlockState.setReg]

private theorem lower_store {cta : Cta} {n t : Nat} {o : WarpPremiseOracle}
    {state : BlockState} {id : Nat} {st : Storage} {r : RegionName} {off : Nat} {v : Int}
    (hptr : state.regs .ptr [] (siteReg id "_arg0") = some (Tile.scalar (r, off)))
    (hval : state.regs .int [] (siteReg id "_arg1") = some (Tile.scalar v)) :
    lowerSite (args cta n o t) pc state (mkStoreSite id st) =
      some (pc, [.emit (storeSiteGroup id (ViewName.address (.thread cta 0 t) r off) v)]) := by
  have hacc : AccessibleAt (fun _ => Bool.true) (.thread cta 0 t)
      (ViewName.address (.thread cta 0 t) r off) := accessibleAt_global_symmAll
  have hne01 : siteReg id "_arg0" ≠ siteReg id "_arg1" := by simp [siteReg]
  simp [lowerSite, lowerExtra, mkStoreSite, args, LanguageExtra.Call.lower,
    CallSite.operandType, operandName_mkArgSyntax, hne01, TileShape.allIndices,
    le_evalAddr_eq, le_evalOp_store, operandAddress, operandValue, readOperand, hptr, hval, pointerAddr,
    MemCell.readAs, MemCell.of, -Tile.scalar_eta, Tile.scalar, hacc, bindingHasActiveLane,
    reordered, List.finRange, projectAccess, CallSite.checkedReading, storeSiteGroup, seedInactive]

/-- Visit the actual remainder of the phase-one row after its shuffle.
The branch guard depends only on the lane and valid length. Both paths
compute the exclusive target and preserve the row registers. The cut
retains the two empty node tails. -/
theorem suffix (h : Ready b width warp lane inclusive value ev.state)
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (loc psum : RegionName) (A : Nat) (st : Storage) :
    ∃ out : Prefix, out.state.mem = ev.state.mem ∧
      out.state.regs .int [] (reg b "prefix_target") = some (Tile.scalar (inclusive - value)) ∧
      RowRegs b width (warp.val * 32 + lane.val) out.state ∧
      visitNodes (args cta n o (warp.val * 32 + lane.val)) ((rowRest b loc psum A st).drop 2) ev pc =
        some (if lane.val + 1 = width then
          Advance.cut out (storeSiteGroup (storeId b)
            (ViewName.address (.thread cta 0 (warp.val * 32 + lane.val)) psum warp.val) inclusive)
            { pc with work := [.code [], .code []] }
          else Advance.more out pc) := by
  obtain ⟨mid, hmid, mem, target, regs, inc, task, cond⟩ := run_targets h
  rw [split_suffix]
  by_cases last : lane.val + 1 = width
  · rw [decide_eq_true last] at cond
    obtain ⟨out, hout, mem', result, kept, ptr, val⟩ := run_operands psum target inc regs task
    have cut := lower_store (cta := cta) (n := n) (o := o) (t := warp.val * 32 + lane.val)
      (st := st) ptr val
    refine ⟨out, mem'.trans mem, result, kept, ?_⟩
    simp [visitNodes, visitNode, visitSite, hmid, cond, hout, cut, last]
  · rw [decide_eq_false last] at cond
    refine ⟨mid, mem, target, regs, ?_⟩
    simp [visitNodes, visitNode, hmid, cond, last]

#axiomsClean split_suffix
/--
info: Trust assumptions used by split_suffix:
  none
-/
#guard_msgs in
#print_trust_assumptions split_suffix

#axiomsClean reg_site
/--
info: Trust assumptions used by reg_site:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_site

#axiomsClean run_targets
/--
info: Trust assumptions used by run_targets:
  none
-/
#guard_msgs in
#print_trust_assumptions run_targets

#axiomsClean run_operands
/--
info: Trust assumptions used by run_operands:
  none
-/
#guard_msgs in
#print_trust_assumptions run_operands

#axiomsClean lower_store
/--
info: Trust assumptions used by lower_store:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_store

#axiomsClean suffix
/--
info: Trust assumptions used by suffix:
  none
-/
#guard_msgs in
#print_trust_assumptions suffix

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedPartial
