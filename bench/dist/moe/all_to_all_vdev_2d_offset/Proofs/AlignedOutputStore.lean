import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedOutputCut

/-! D2 (#1530), phase three. Warp zero stores its local exclusive prefix
directly. Other warps resume the previous-row load and add its returned
integer before the store. These are cuts before the memory update. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec
open AlignedLaunch (cta)
open AlignedExec (reg)
open AlignedEntry (args)
open AlignedFirstRun (storage)
open private visitWork visitNodes visitNode visitSite lowerSite lowerExtra
  Prefix.run stepPrefixCode Advance Advance.more Advance.cut
  projectAccess seedInactive operandName CallSite.operandType readOperand operandValue
  operandAddress pointerAddr CallSite.checkedReading reordered
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private le_evalAddr_eq le_evalOp_store
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec
open private tile_ptrAdd_raw0 from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter
open private reg_eq from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

def outputStoreId := (scanLayout Bool.false).siteBase + 19 + 23
def outputAddr (width : Nat) (w i : Fin 32) : Addr :=
  ⟨.global 0, "loc", w.val * width + i.val⟩
def outputNext (A t : Nat) : Cursor := { outputPC t with work := .code [] :: outputTail A }
def outputLoaded (A : Nat) (w i : Fin 32) (add : Int) : Cursor :=
  (outputResume A (tid w i)).resume (loadSiteGroup outputId (previousSlot w)) [some (.of .int add)]

private def outputArgs : List Stmt :=
  [.assign .ptr [] (siteReg outputStoreId "_arg0")
     (.ptrAdd .nil (.ptrBase ("loc" : RegionName)) (.castIntToNat
       (.add .int .nil (.ref .int [] (reg Bool.false "tile_start_flat"))
         (.castNatToInt (.ref .nat [] (reg Bool.false "lane_id")))))),
   .assign .int [] (siteReg outputStoreId "_arg1") (.ref .int [] (reg Bool.false "prefix_target"))]

variable {A width : Nat} {w i : Fin 32} {s : BlockState} {v : Int}

private theorem lower_output {o : WarpPremiseOracle} {t : Nat}
    (hptr : s.regs .ptr [] (siteReg outputStoreId "_arg0") =
      some (Tile.scalar (("loc" : RegionName), w.val * width + i.val)))
    (hval : s.regs .int [] (siteReg outputStoreId "_arg1") = some (Tile.scalar v)) :
    lowerSite (args cta 2 o t) (outputPC t) s (mkStoreSite outputStoreId storage) =
      some (outputPC t, [.emit (storeSiteGroup outputStoreId (outputAddr width w i) v)]) := by
  have hacc : AccessibleAt (fun _ => Bool.true) (.thread cta 0 t)
      (ViewName.address (.thread cta 0 t) "loc" (w.val * width + i.val)) :=
    accessibleAt_global_symmAll
  have sep : siteReg outputStoreId "_arg0" ≠ siteReg outputStoreId "_arg1" := by simp [siteReg]
  simp [lowerSite, lowerExtra, mkStoreSite, args, LanguageExtra.Call.lower,
    CallSite.operandType, operandName_mkArgSyntax, sep, TileShape.allIndices,
    le_evalAddr_eq, le_evalOp_store, operandAddress, operandValue, readOperand, hptr, hval, pointerAddr,
    MemCell.readAs, MemCell.of, -Tile.scalar_eta, Tile.scalar, hacc, bindingHasActiveLane,
    reordered, List.finRange, projectAccess, CallSite.checkedReading, storeSiteGroup, seedInactive]
  rfl

private theorem visit_output {ev : Prefix} (o : WarpPremiseOracle)
    (h : OutputRegs width w i v ev.state) :
    ∃ out : Prefix, visitWork (args cta 2 o (tid w i)) (outputWork A) ev (outputPC (tid w i)) =
      some ⟨out, some (storeSiteGroup outputStoreId (outputAddr width w i) v, outputNext A (tid w i))⟩ ∧
      out.state.mem = ev.state.mem := by
  let ptr : Tile .ptr [] := Tile.scalar (("loc" : RegionName), w.val * width + i.val)
  let a := ev.state.setReg (siteReg outputStoreId "_arg0") .ptr [] ptr
  let b := a.setReg (siteReg outputStoreId "_arg1") .int [] (Tile.scalar v)
  let out : Prefix := ⟨b, ev.code ++ outputArgs⟩
  have fill : Prefix.run ev outputArgs = some out := by
    apply prefixRun_eq (by rfl)
    unfold outputArgs
    rw [stepPrefixCode_assign (v := ptr) (by
      have cast : (w.val : Int) * width + i.val = ((w.val * width + i.val : Nat) : Int) := by simp
      simp [ptr, evalOp, h.base, h.lane, Tile.bop, NumericDType.add,
        -Tile.scalar_eta, Tile.scalar, tile_ptrAdd_raw0]
      rw [cast, Int.toNat_natCast])]
    rw [stepPrefixCode_assign (v := Tile.scalar v) (by
      simp [BlockState.setReg, h.target,
        show reg Bool.false "prefix_target" ≠ siteReg outputStoreId "_arg0" by decide])]
    rfl
  have hp : out.state.regs .ptr [] (siteReg outputStoreId "_arg0") = some ptr := by
    simp [out, b, a, BlockState.setReg, siteReg]
  have hv : out.state.regs .int [] (siteReg outputStoreId "_arg1") = some (Tile.scalar v) := by
    simp [out, b, BlockState.setReg]
  have cut := lower_output (o := o) (t := tid w i) (width := width) (w := w) (i := i) hp hv
  have split : outputStore A = [.code outputArgs, .site (mkStoreSite outputStoreId storage)] := rfl
  refine ⟨out, ?_, rfl⟩
  unfold outputWork
  rw [split]
  simp [visitWork, visitNodes, visitNode, visitSite, fill, cut, outputNext]

/-- Given the previous-row load's continuation and its integer result,
the compiled addition and store operands select the local output cell.
The preceding load cut establishes which active warps take this path. -/
theorem output_store (o : WarpPremiseOracle) (h : OutputRegs width w i v s) (add : Int) :
    ∃ out : Prefix, (outputLoaded A w i add).prepare (args cta 2 o (tid w i)) s =
      some ⟨out, some (storeSiteGroup outputStoreId (outputAddr width w i) (v + add),
        outputNext A (tid w i))⟩ ∧ out.state.mem = s.mem := by
  let a := s.setReg (siteReg outputId "_result") .int [] (Tile.scalar add)
  let b := a.setReg (reg Bool.false "prefix_target") .int [] (Tile.scalar (v + add))
  let ev : Prefix := ⟨b, outputResult⟩
  have enter : (outputLoaded A w i add).enter s = some a := by
    unfold outputLoaded
    rw [ScanIter.cursor_resume_loadSiteGroup (pc := outputResume A (tid w i)) rfl]
    exact ScanIter.cursor_enter_int_scalar (v := add) (r := siteReg outputId "_result") rfl rfl
  have sep : ∀ r, reg Bool.false r ≠ siteReg outputId "_result" := by
    intro r eq
    have := congrArg String.toList eq
    simp [reg, siteReg, scanLayout, String.toList_append] at this
  have run : Prefix.run ⟨a, []⟩ outputResult = some ev := by
    apply prefixRun_eq (by rfl)
    unfold outputResult
    rw [stepPrefixCode_assign (v := Tile.scalar (v + add)) (by
      simp [a, BlockState.setReg, sep, h.target, Tile.bop, NumericDType.add,
        -Tile.scalar_eta, Tile.scalar])]
    rfl
  have live : OutputRegs width w i (v + add) ev.state := by
    constructor <;> simp [ev, b, a, BlockState.setReg, reg_eq, sep, h.lane, h.len, h.task, h.base]
  obtain ⟨out, cut, keep⟩ := visit_output (A := A) o live
  refine ⟨out, ?_, keep⟩
  have ht : tid w i < 1024 := by unfold tid; omega
  simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, cta, ht, enter]
  change visitWork (args cta 2 o (tid w i)) (.code [.code outputResult] ::
    outputWork A) ⟨a, []⟩ (outputPC (tid w i)) = _
  simp [visitWork, visitNodes, visitNode, run, cut]

/-- The first warp skips the previous-row read and stores its unmodified
local exclusive prefix. -/
theorem output_store_zero (o : WarpPremiseOracle) (h : OutputRegs width 0 i v s)
    (active : i.val < width) :
    ∃ out : Prefix, (released2 A (tid 0 i)).prepare (args cta 2 o (tid 0 i)) s =
      some ⟨out, some (storeSiteGroup outputStoreId (outputAddr width 0 i) v,
        outputNext A (tid 0 i))⟩ ∧ out.state.mem = s.mem := by
  obtain ⟨ev, start, mem, live⟩ := output_zero (A := A) o h active
  obtain ⟨out, cut, keep⟩ := visit_output (A := A) o live
  exact ⟨out, start.trans cut, keep.trans mem⟩

/-- The store continuation has no further events or sequential effects. -/
theorem output_finish {t : Nat} (o : WarpPremiseOracle) (ht : t < 1024) (s : BlockState) :
    (outputNext A t).prepare (args cta 2 o t) s = some ⟨⟨s, []⟩, none⟩ := by
  have enter : (outputNext A t).enter s = some s := rfl
  simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, cta, ht, enter]
  change visitWork (args cta 2 o t) (.code [] :: outputTail A) ⟨s, []⟩ (outputPC t) = _
  simp [visitWork, visitNodes, visit_output_tail]

#axiomsClean lower_output
/--
info: Trust assumptions used by lower_output:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_output

#axiomsClean visit_output
/--
info: Trust assumptions used by visit_output:
  none
-/
#guard_msgs in
#print_trust_assumptions visit_output

#axiomsClean output_store
/--
info: Trust assumptions used by output_store:
  none
-/
#guard_msgs in
#print_trust_assumptions output_store

#axiomsClean output_store_zero
/--
info: Trust assumptions used by output_store_zero:
  none
-/
#guard_msgs in
#print_trust_assumptions output_store_zero

#axiomsClean output_finish
/--
info: Trust assumptions used by output_finish:
  none
-/
#guard_msgs in
#print_trust_assumptions output_finish

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
