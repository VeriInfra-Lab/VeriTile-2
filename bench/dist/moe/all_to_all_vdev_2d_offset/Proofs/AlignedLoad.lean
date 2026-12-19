import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedEntry
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter

/-! D2 (#1530). In the one-batch aligned scan, each warp reads its own
row. Stop before the first shuffle. The event address and mask come from
the compiled body, and the resumed value comes from the addressed cell. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedLoad
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec AlignedExtract AlignedEntry
open AlignedExec (reg Storage)
open private visitNodes visitNode visitSite visitWork lowerSite lowerExtra
  Prefix.run stepPrefixCode Advance Advance.more Advance.cut
  projectAccess seedInactive operandName CallSite.operandType readOperand operandValue
  operandAddress pointerAddr CallSite.checkedReading reordered
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private le_evalAddr_eq le_evalOp_load
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec
open private tile_ptrAdd_raw from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter

variable {b : Bool} {t width : Nat} {outs : RegionName} {ev : Prefix}

def control (b : Bool) := ((scanLayout b).ctrl ++ "_1_3") ++ "_0_6"
def loadId (b : Bool) := (scanLayout b).siteBase + 19 + 4
def offset (width t : Nat) := t / 32 * width + t % 32

def header (b : Bool) : List Stmt :=
  let task : Op .int [] := .ref .int [] (reg b "warp_task_id")
  let tiles : Op .int [] := .ref .int [] (reg b "num_tiles_per_row")
  let size : Op .int [] := .castNatToInt (.constNat 32)
  let row : Op .int [] := .ref .int [] (reg b "row_idx")
  let col : Op .int [] := .ref .int [] (reg b "col_tile_idx")
  let n : Op .int [] := .ref .int [] (reg b "N")
  [.assign .int [] (reg b "warp_task_id")
      (.add .int .nil (.mul .int .nil (.ref .int [] (reg b "i")) size)
        (.castNatToInt (.ref .nat [] (reg b "warp_id")))),
   .assign .int [] (reg b "row_idx") (quotOp task tiles),
   .assign .int [] (reg b "col_tile_idx") (remOp task tiles),
   .assign .int [] (reg b "tile_start_flat")
      (.add .int .nil (.mul .int .nil row n) (.mul .int .nil col size)),
   .assign .int [] (reg b "valid_len")
      (minIntOp size (.sub .int .nil n (.mul .int .nil col size))),
   .assign .bool [] (reg b "is_valid_tile")
      (.boolAnd .nil (.lt .int .nil task (.ref .int [] (reg b "total_tiles")))
        (.gt .int .nil (.ref .int [] (reg b "valid_len")) (.constInt 0))),
   .assign .bool [] (control b ++ "_condition") (.ref .bool [] (reg b "is_valid_tile"))]

def mask (b : Bool) : List Stmt :=
  [.assign .bool [] (control b ++ "_0_0_condition") (.lt .int .nil
    (.castNatToInt (.ref .nat [] (reg b "lane_id"))) (.ref .int [] (reg b "valid_len")))]

def addressCode (b : Bool) : List Stmt :=
  [.assign .ptr [] (siteReg (loadId b) "_arg0")
    (.ptrAdd .nil (.ptrAdd .nil (.ref .ptr [] "out_splits")
      (.castIntToNat (.ref .int [] (reg b "tile_start_flat")))) (.ref .nat [] (reg b "lane_id")))]

def resultCode (b : Bool) : List Stmt :=
  [.assign .int [] (reg b "val") (.ref .int [] (siteReg (loadId b) "_result"))]

def maskedCode (b : Bool) : List Stmt :=
  [.assign .int [] (reg b "val") cast0Int32Op]

private theorem reg_eq {r s : String} : reg b r = reg b s ↔ r = s := by simp [reg]

private theorem reg_ctrl (b : Bool) (r s : String) : reg b r ≠ control b ++ s := by
  intro e
  have := congrArg String.toList e
  cases b <;> simp [reg, control, scanLayout, String.toList_append] at this

private theorem ptr_ctrl (b : Bool) (s : String) : "out_splits" ≠ control b ++ s := by
  intro e
  have := congrArg String.toList e
  cases b <;> simp [control, scanLayout, String.toList_append] at this

private theorem ptr_reg (b : Bool) (s : String) : "out_splits" ≠ reg b s := by
  intro e
  have := congrArg String.toList e
  cases b <;> simp [reg, scanLayout, String.toList_append] at this

private theorem reg_site (b : Bool) (r s : String) : reg b r ≠ siteReg (loadId b) s := by
  intro e
  have := congrArg String.toList e
  cases b <;> simp [reg, siteReg, scanLayout, String.toList_append] at this

attribute [local simp] reg_eq reg_ctrl ptr_ctrl ptr_reg reg_site

/-- Per-row registers preserved across address calculation, load and masking. -/
structure RowRegs (b : Bool) (width t : Nat) (s : BlockState) : Prop where
  lane : s.regs .nat [] (reg b "lane_id") = some (Tile.scalar (t % 32))
  len : s.regs .int [] (reg b "valid_len") = some (Tile.scalar (width : Int))
  task : s.regs .int [] (reg b "warp_task_id") = some (Tile.scalar ((t / 32 : Nat) : Int))
  warp : s.regs .nat [] (reg b "warp_id") = some (Tile.scalar (t / 32))
  tiles : s.regs .int [] (reg b "num_tiles_per_row") = some (Tile.scalar 1)
  total : s.regs .int [] (reg b "total_tiles") = some (Tile.scalar 32)
  batch : s.regs .int [] (reg b "i") = some (Tile.scalar 0)
  start : s.regs .int [] (reg b "tile_start_flat") = some (Tile.scalar ((t / 32 * width : Nat) : Int))

/-- Live registers at the start of the compiled shuffle suffix. -/
structure Live (b : Bool) (width t : Nat) (v : Int) (s : BlockState) : Prop
    extends RowRegs b width t s where
  val : s.regs .int [] (reg b "val") = some (Tile.scalar v)

private structure Selected (b : Bool) (width t : Nat) (outs : RegionName) (s : BlockState) : Prop
    extends RowRegs b width t s where
  ptr : s.regs .ptr [] "out_splits" = some (Tile.scalar (outs, 0))

set_option maxHeartbeats 1600000 in
private theorem run_header (h : Ready b width t outs ev.state)
    (hw : 0 < width ∧ width ≤ 32) (ht : t < 1024) :
    ∃ out, Prefix.run ev (header b) = some out ∧
      out.state.regs .bool [] (control b ++ "_condition") = some (Tile.scalar Bool.true) ∧
      Selected b width t outs out.state ∧ out.state.mem = ev.state.mem := by
  let s1 := ev.state.setReg (reg b "warp_task_id") .int [] (Tile.scalar ((t / 32 : Nat) : Int))
  let s2 := s1.setReg (reg b "row_idx") .int [] (Tile.scalar ((t / 32 : Nat) : Int))
  let s3 := s2.setReg (reg b "col_tile_idx") .int [] (Tile.scalar (0 : Int))
  let s4 := s3.setReg (reg b "tile_start_flat") .int [] (Tile.scalar ((t / 32 * width : Nat) : Int))
  let s5 := s4.setReg (reg b "valid_len") .int [] (Tile.scalar (width : Int))
  let s6 := s5.setReg (reg b "is_valid_tile") .bool [] (Tile.scalar Bool.true)
  let s7 := s6.setReg (control b ++ "_condition") .bool [] (Tile.scalar Bool.true)
  refine ⟨⟨s7, ev.code ++ header b⟩, ?_, by simp [s7, BlockState.setReg], ?_, rfl⟩
  · apply prefixRun_eq (by rfl)
    unfold header
    rw [stepPrefixCode_assign (v := Tile.scalar ((t / 32 : Nat) : Int)) (by
      simp [evalOp, h.batch, h.warp, Tile.bop, NumericDType.mul, NumericDType.add,
        -Tile.scalar_eta, Tile.scalar])]
    change stepPrefixCode _ s1 = some s7
    rw [stepPrefixCode_assign (v := Tile.scalar ((t / 32 : Nat) : Int)) (by
      simp [s1, BlockState.setReg, h.tiles, evalOp, quotOp, ComparableDType.ne,
        TileShape.allIndices, Broadcast.leftIndex, Broadcast.rightIndex, Tile.bop, Tile.cop, Tile.select,
        NumericDType.add, NumericDType.sub, ComparableDType.lt, IntegralDType.floorDiv,
        -Tile.scalar_eta, Tile.scalar])]
    change stepPrefixCode _ s2 = some s7
    rw [stepPrefixCode_assign (v := Tile.scalar (0 : Int)) (by
      simp [s2, s1, BlockState.setReg, h.tiles, evalOp, remOp, quotOp, ComparableDType.ne,
        TileShape.allIndices, Broadcast.leftIndex, Broadcast.rightIndex, Tile.bop, Tile.cop,
        Tile.select, NumericDType.add, NumericDType.mul, NumericDType.sub,
        ComparableDType.lt, IntegralDType.floorDiv, -Tile.scalar_eta, Tile.scalar])]
    change stepPrefixCode _ s3 = some s7
    rw [stepPrefixCode_assign (v := Tile.scalar ((t / 32 * width : Nat) : Int)) (by
      simp [s3, s2, s1, BlockState.setReg, h.widthReg, evalOp, Tile.bop,
        NumericDType.add, NumericDType.mul, -Tile.scalar_eta, Tile.scalar])]
    change stepPrefixCode _ s4 = some s7
    have hle : (width : Int) ≤ 32 := by omega
    rw [stepPrefixCode_assign (v := Tile.scalar (width : Int)) (by
      rw [← min_eq_right hle]
      apply evalOp_minIntOp
      · simp [evalOp, -Tile.scalar_eta, Tile.scalar]
      · simp [s4, s3, s2, s1, BlockState.setReg, h.widthReg, evalOp, Tile.bop,
          NumericDType.sub, NumericDType.mul, -Tile.scalar_eta, Tile.scalar])]
    change stepPrefixCode _ s5 = some s7
    have hrow : (t : Int) / 32 < 32 := by omega
    have hp := hw.1
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      simp [s5, s4, s3, s2, s1, BlockState.setReg, h.total, evalOp, Tile.bop, Tile.cop,
        ComparableDType.lt, ComparableDType.gt, hrow, hp, -Tile.scalar_eta, Tile.scalar])]
    change stepPrefixCode _ s6 = some s7
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      simp [s6, BlockState.setReg])]
    rfl
  · refine ⟨?_, by simp [s7,s6,s5,s4,s3,s2,s1,BlockState.setReg,h.ptr]⟩
    constructor <;> simp [s7,s6,s5,s4,s3,s2,s1,BlockState.setReg,h.lane,h.warp,h.tiles,h.total,h.batch]

private theorem run_mask {entered : Prefix} (sel : Selected b width t outs entered.state) :
    ∃ out, Prefix.run entered (mask b) = some out ∧
      out.state.regs .bool [] (control b ++ "_0_0_condition") =
        some (Tile.scalar (decide (t % 32 < width))) ∧ Selected b width t outs out.state ∧
      out.state.mem = entered.state.mem := by
  let s := entered.state.setReg (control b ++ "_0_0_condition") .bool []
    (Tile.scalar (decide (t % 32 < width)))
  refine ⟨⟨s,entered.code ++ mask b⟩, ?_, by simp [s,BlockState.setReg], ?_, rfl⟩
  · apply prefixRun_eq (by rfl)
    unfold mask
    rw [stepPrefixCode_assign (v := Tile.scalar (decide (t % 32 < width))) (by
      simp [evalOp, sel.lane, sel.len, Tile.cop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar]
      funext _
      by_cases hc : t % 32 < width
      · have hi : (t : Int) % 32 < (width : Int) := by omega
        rw [decide_eq_true hc, decide_eq_true hi]
      · have hi : ¬ ((t : Int) % 32 < (width : Int)) := by omega
        rw [decide_eq_false hc, decide_eq_false hi])]
    rfl
  · refine ⟨?_, by simp [s, BlockState.setReg, sel.ptr]⟩
    constructor <;> simp [s, BlockState.setReg, sel.lane, sel.len, sel.task, sel.warp,
      sel.tiles, sel.total, sel.batch, sel.start]

private theorem run_address {m : Prefix} (sel : Selected b width t outs m.state) :
    ∃ out, Prefix.run m (addressCode b) = some out ∧
      out.state.regs .ptr [] (siteReg (loadId b) "_arg0") =
        some (Tile.scalar (outs,offset width t)) ∧ out.state.mem = m.state.mem ∧
      RowRegs b width t out.state := by
  let v : Tile .ptr [] := Tile.scalar (outs,offset width t)
  let s := m.state.setReg (siteReg (loadId b) "_arg0") .ptr [] v
  refine ⟨⟨s,m.code ++ addressCode b⟩, ?_, by simp [s,v,BlockState.setReg], rfl, ?_⟩
  case refine_2 =>
    constructor <;> simp [s, BlockState.setReg, sel.lane, sel.len, sel.task, sel.warp,
      sel.tiles, sel.total, sel.batch, sel.start]
  apply prefixRun_eq (by rfl)
  unfold addressCode
  rw [stepPrefixCode_assign (v := v) (by
    simp [v, offset, evalOp, sel.ptr, sel.start, sel.lane, tile_ptrAdd_raw,
      -Tile.scalar_eta, Tile.scalar]
    have he : (t : Int) / 32 * width = ((t / 32 * width : Nat) : Int) := by simp
    rw [he, Int.toNat_natCast])]
  rfl

private theorem lower_load {cta : Cta} {numRanks : Nat} {o : WarpPremiseOracle}
    {pc : Cursor} {s : BlockState} {id : Nat} {st : Storage} {off : Nat}
    (hptr : s.regs .ptr [] (siteReg id "_arg0") = some (Tile.scalar (outs, off))) :
    lowerSite (args cta numRanks o t) pc s (mkLoadSite id st) =
      some (pc, [.emit (loadSiteGroup id (ViewName.address (.thread cta 0 t) outs off))]) := by
  have hacc : AccessibleAt (fun _ => Bool.true) (.thread cta 0 t)
      (ViewName.address (.thread cta 0 t) outs off) := accessibleAt_global_symmAll
  simp [lowerSite, lowerExtra, mkLoadSite, args, LanguageExtra.Call.lower,
    CallSite.operandType, operandName_mkArgSyntax, TileShape.allIndices,
    le_evalAddr_eq, le_evalOp_load, operandAddress, operandValue, readOperand, hptr, pointerAddr,
    MemCell.readAs, MemCell.of, -Tile.scalar_eta, Tile.scalar, hacc, bindingHasActiveLane,
    reordered, List.finRange, projectAccess, CallSite.checkedReading, loadSiteGroup, seedInactive]

def beginRow (b : Bool) (st : Storage) (afterMask : List Node) : List Node :=
  .code (mask b) :: .branch (control b ++ "_0_0_condition")
    [.code (addressCode b), .site (mkLoadSite (loadId b) st), .code (resultCode b)]
    [.code (maskedCode b)] :: afterMask

def rowRest (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) : List Node :=
  match alignedLoopBody (scanLayout b) loc psum A 32 st with
  | _ :: .branch _ yes _ :: _ => yes.drop 2
  | _ => []

def afterRow (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) : List Node :=
  (alignedLoopBody (scanLayout b) loc psum A 32 st).drop 2

/-- The mask, pointer expression and load site are taken from the actual
compiled loop. Both continuations retain the unmodified source suffixes. -/
theorem split_body (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) :
    alignedLoopBody (scanLayout b) loc psum A 32 st =
      .code (header b) :: .branch (control b ++ "_condition")
        (beginRow b st (rowRest b loc psum A st)) [] :: afterRow b loc psum A st := by
  rfl

def shuffleWork (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) : List Work :=
  .code (rowRest b loc psum A st) :: .code (afterRow b loc psum A st) ::
    (bodyWork b loc psum A st).tail

def resumePC (b : Bool) (loc psum : RegionName) (A : Nat) (st : Storage) : Cursor :=
  { bodyPC with work := .code [.code (resultCode b)] :: shuffleWork b loc psum A st }

def address (cta : Cta) (outs : RegionName) (width t : Nat) :=
  ViewName.address (.thread cta 0 t) outs (offset width t)

theorem offset_lt (ht : t < 1024) (active : t % 32 < width) :
    offset width t < 32 * width := by
  unfold offset
  calc
    _ < (t / 32 + 1) * width := by rw [Nat.succ_mul]; omega
    _ ≤ 32 * width := Nat.mul_le_mul_right width (by omega)

/-- First cut of the actual loop body for a lane inside its row. The
returned cursor retains the assignment, shuffle and later phases. -/
theorem active_load_regs (h : Ready b width t outs ev.state)
    (hw : 0 < width ∧ width ≤ 32) (ht : t < 1024) (active : t % 32 < width)
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (loc psum : RegionName) (A : Nat) (st : Storage) :
    offset width t < 32 * width ∧
    ∃ out : Prefix, out.state.mem = ev.state.mem ∧ RowRegs b width t out.state ∧
    visitWork (args cta n o t) (bodyWork b loc psum A st) ev bodyPC =
      some ⟨out, some (loadSiteGroup (loadId b) (address cta outs width t),
        resumePC b loc psum A st)⟩ := by
  obtain ⟨row,hrow,valid,sel,rowmem⟩ := run_header h hw ht
  obtain ⟨m,hm,hmval,next,mmem⟩ := run_mask sel
  rw [decide_eq_true active] at hmval
  obtain ⟨out,hout,ptr,outmem,regs⟩ := run_address next
  have cut := lower_load (cta := cta) (numRanks := n) (o := o) (t := t)
    (pc := bodyPC) (st := st) ptr
  refine ⟨offset_lt ht active,out,outmem.trans (mmem.trans rowmem),regs,?_⟩
  change visitWork _ (.code (alignedLoopBody (scanLayout b) loc psum A 32 st) ::
    (bodyWork b loc psum A st).tail) ev bodyPC = _
  rw [split_body]
  simp [beginRow, visitWork, visitNodes, visitNode, visitSite, hrow, valid, hm,
    hmval, hout, cut, resumePC, shuffleWork, address]

theorem active_load_mem (h : Ready b width t outs ev.state)
    (hw : 0 < width ∧ width ≤ 32) (ht : t < 1024) (active : t % 32 < width)
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (loc psum : RegionName) (A : Nat) (st : Storage) :
    offset width t < 32 * width ∧
    ∃ out : Prefix, out.state.mem = ev.state.mem ∧
    visitWork (args cta n o t) (bodyWork b loc psum A st) ev bodyPC =
      some ⟨out, some (loadSiteGroup (loadId b) (address cta outs width t),
        resumePC b loc psum A st)⟩ := by
  obtain ⟨lt,out,mem,_,cut⟩ := active_load_regs h hw ht active cta n o loc psum A st
  exact ⟨lt,out,mem,cut⟩

theorem active_load (h : Ready b width t outs ev.state)
    (hw : 0 < width ∧ width ≤ 32) (ht : t < 1024) (active : t % 32 < width)
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (loc psum : RegionName) (A : Nat) (st : Storage) :
    offset width t < 32 * width ∧
    ∃ out, visitWork (args cta n o t) (bodyWork b loc psum A st) ev bodyPC =
      some ⟨out, some (loadSiteGroup (loadId b) (address cta outs width t),
        resumePC b loc psum A st)⟩ := by
  obtain ⟨lt,out,_,eq⟩ := active_load_mem h hw ht active cta n o loc psum A st
  exact ⟨lt,out,eq⟩

/-- The inactive branch consumes the compiled mask and zero assignment
without emitting an event. All later nodes are left to the continuation. -/
private theorem inactive_live (h : Ready b width t outs ev.state)
    (hw : 0 < width ∧ width ≤ 32) (ht : t < 1024) (inactive : width ≤ t % 32)
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (st : Storage) :
    ∃ row out, Prefix.run ev (header b) = some row ∧
      row.state.regs .bool [] (control b ++ "_condition") = some (Tile.scalar Bool.true) ∧
      Live b width t 0 out.state ∧ out.state.mem = ev.state.mem ∧
      ∀ later, visitNodes (args cta n o t) (beginRow b st later) row bodyPC =
        visitNodes (args cta n o t) later out bodyPC := by
  obtain ⟨row,hrow,valid,sel,rmem⟩ := run_header h hw ht
  obtain ⟨m,hm,hmval,regs,mmem⟩ := run_mask sel
  rw [decide_eq_false (Nat.not_lt_of_le inactive)] at hmval
  let out : Prefix := ⟨m.state.setReg (reg b "val") .int [] (Tile.scalar (0 : Int)),
    m.code ++ maskedCode b⟩
  have zero : Prefix.run m (maskedCode b) = some out := by
    apply prefixRun_eq (by rfl)
    unfold maskedCode
    rw [stepPrefixCode_assign (evalOp_cast0Int32Op m.state)]
    rfl
  refine ⟨row,out,hrow,valid,?_,mmem.trans rmem,?_⟩
  · refine ⟨?_, by simp [out, BlockState.setReg]⟩
    constructor <;> simp [out, BlockState.setReg, regs.lane, regs.len, regs.task, regs.warp,
      regs.tiles, regs.total, regs.batch, regs.start]
  intro later
  simp [beginRow, visitNodes, visitNode, hm, hmval, zero]

theorem inactive_zero (h : Ready b width t outs ev.state)
    (hw : 0 < width ∧ width ≤ 32) (ht : t < 1024) (inactive : width ≤ t % 32)
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (st : Storage) :
    ∃ row out, Prefix.run ev (header b) = some row ∧
      row.state.regs .bool [] (control b ++ "_condition") = some (Tile.scalar Bool.true) ∧
      out.state.regs .int [] (reg b "val") = some (Tile.scalar 0) ∧
      ∀ later, visitNodes (args cta n o t) (beginRow b st later) row bodyPC =
        visitNodes (args cta n o t) later out bodyPC := by
  obtain ⟨row,out,hr,valid,live,_,skip⟩ := inactive_live h hw ht inactive cta n o st
  exact ⟨row,out,hr,valid,live.val,skip⟩

/-- Inactive lanes reach the remaining work with val = 0 and no load cut.
The equality retains the full continuation, including a possible failure
in the shuffle or subsequent phases. -/
theorem inactive_work_live (h : Ready b width t outs ev.state)
    (hw : 0 < width ∧ width ≤ 32) (ht : t < 1024) (inactive : width ≤ t % 32)
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (loc psum : RegionName) (A : Nat) (st : Storage) :
    ∃ out : Prefix, Live b width t 0 out.state ∧ out.state.mem = ev.state.mem ∧
      visitWork (args cta n o t) (bodyWork b loc psum A st) ev bodyPC =
      visitWork (args cta n o t) (shuffleWork b loc psum A st) out bodyPC := by
  obtain ⟨row,out,hr,valid,live,mem,skip⟩ := inactive_live h hw ht inactive cta n o st
  refine ⟨out,live,mem,?_⟩
  change visitWork _ (.code (alignedLoopBody (scanLayout b) loc psum A 32 st) ::
    (bodyWork b loc psum A st).tail) ev bodyPC = _
  rw [split_body]
  cases hv : visitNodes (args cta n o t) (rowRest b loc psum A st) out bodyPC with
  | none =>
    simp [shuffleWork, visitWork, visitNodes, visitNode, hr, valid, skip, hv]
  | some v =>
    cases v <;> simp [shuffleWork, visitWork, visitNodes, visitNode, hr, valid, skip, hv]

theorem inactive_work (h : Ready b width t outs ev.state)
    (hw : 0 < width ∧ width ≤ 32) (ht : t < 1024) (inactive : width ≤ t % 32)
    (cta : Cta) (n : Nat) (o : WarpPremiseOracle) (loc psum : RegionName) (A : Nat) (st : Storage) :
    ∃ out : Prefix, out.state.regs .int [] (reg b "val") = some (Tile.scalar 0) ∧
      visitWork (args cta n o t) (bodyWork b loc psum A st) ev bodyPC =
      visitWork (args cta n o t) (shuffleWork b loc psum A st) out bodyPC := by
  obtain ⟨out,live,_,eq⟩ := inactive_work_live h hw ht inactive cta n o loc psum A st
  exact ⟨out,live.val,eq⟩

/-- Consume the actual load result at an integer-tagged cell. This step
does not assume a particular input value or that the scheduler fires. -/
private theorem read_cell_frame {P} (l : Launch P) (m : Machine) (a : Agent) (q : Addr)
    (typed : (m.mem.cell q).1 = .int) (b : Bool)
    (loc psum : RegionName) (A : Nat) (st : Storage) (s : BlockState) :
    let g := loadSiteGroup (loadId b) q
    let c := resumePC b loc psum A st
    Fire l m ⟨a,g.head.event,.noValue⟩ m.mem m.pending (some (m.mem.cell q)) ∧
    ∃ v : Int, (m.mem.cell q).readAs .int = some v ∧
      ∃ entered out, (c.resume g [some (m.mem.cell q)]).enter s = some entered ∧
        Prefix.run ⟨entered,[]⟩ (resultCode b) = some out ∧
        out.state.regs .int [] (reg b "val") = some (Tile.scalar v) ∧ out.state.mem = s.mem ∧
        ∀ width t, RowRegs b width t s → RowRegs b width t out.state := by
  refine ⟨.load _ _ _, ?_⟩
  generalize m.mem.cell q = cell at typed ⊢
  obtain ⟨d,v⟩ := cell
  change d = .int at typed
  subst d
  let s' := s.setReg (siteReg (loadId b) "_result") .int [] (Tile.scalar v)
  let out : Prefix := ⟨s'.setReg (reg b "val") .int [] (Tile.scalar v), resultCode b⟩
  refine ⟨v,rfl,s',out,?_,?_,by simp [out,BlockState.setReg],rfl,?_⟩
  · change ((resumePC b loc psum A st).resume (loadSiteGroup (loadId b) q)
      [some (.of .int v)]).enter s = some s'
    rw [ScanIter.cursor_resume_loadSiteGroup (pc := resumePC b loc psum A st) rfl]
    exact ScanIter.cursor_enter_int_scalar (v := v) (r := siteReg (loadId b) "_result") rfl rfl
  · apply prefixRun_eq (by rfl)
    unfold resultCode
    rw [stepPrefixCode_assign (v := Tile.scalar v) (by simp [s',BlockState.setReg])]
    rfl
  · intro width t regs
    constructor <;> simp [out, s', BlockState.setReg, regs.lane, regs.len, regs.task, regs.warp,
      regs.tiles, regs.total, regs.batch, regs.start]

theorem read_cell {P} (l : Launch P) (m : Machine) (a : Agent) (q : Addr)
    (typed : (m.mem.cell q).1 = .int) (b : Bool)
    (loc psum : RegionName) (A : Nat) (st : Storage) (s : BlockState) :
    let g := loadSiteGroup (loadId b) q
    let c := resumePC b loc psum A st
    Fire l m ⟨a,g.head.event,.noValue⟩ m.mem m.pending (some (m.mem.cell q)) ∧
    ∃ v : Int, (m.mem.cell q).readAs .int = some v ∧
      ∃ entered out, (c.resume g [some (m.mem.cell q)]).enter s = some entered ∧
        Prefix.run ⟨entered,[]⟩ (resultCode b) = some out ∧
        out.state.regs .int [] (reg b "val") = some (Tile.scalar v) := by
  obtain ⟨fire,v,get,entered,out,enter,run,val,_⟩ :=
    read_cell_frame l m a q typed b loc psum A st s
  exact ⟨fire,v,get,entered,out,enter,run,val⟩

/-- Resume the active lane and retain both the cell value and row geometry. -/
theorem read_cell_live {P} (l : Launch P) (m : Machine) (a : Agent) (q : Addr)
    (typed : (m.mem.cell q).1 = .int) (b : Bool)
    (loc psum : RegionName) (A : Nat) (st : Storage) (s : BlockState)
    (regs : RowRegs b width t s) :
    let g := loadSiteGroup (loadId b) q
    let c := resumePC b loc psum A st
    Fire l m ⟨a,g.head.event,.noValue⟩ m.mem m.pending (some (m.mem.cell q)) ∧
    ∃ v : Int, (m.mem.cell q).readAs .int = some v ∧
      ∃ entered out, (c.resume g [some (m.mem.cell q)]).enter s = some entered ∧
        Prefix.run ⟨entered,[]⟩ (resultCode b) = some out ∧
        Live b width t v out.state ∧ out.state.mem = s.mem := by
  obtain ⟨fire,v,get,entered,out,enter,run,val,mem,frame⟩ :=
    read_cell_frame l m a q typed b loc psum A st s
  exact ⟨fire,v,get,entered,out,enter,run,⟨frame width t regs,val⟩,mem⟩

#axiomsClean reg_eq
/--
info: Trust assumptions used by reg_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_eq

#axiomsClean reg_ctrl
/--
info: Trust assumptions used by reg_ctrl:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_ctrl

#axiomsClean ptr_ctrl
/--
info: Trust assumptions used by ptr_ctrl:
  none
-/
#guard_msgs in
#print_trust_assumptions ptr_ctrl

#axiomsClean ptr_reg
/--
info: Trust assumptions used by ptr_reg:
  none
-/
#guard_msgs in
#print_trust_assumptions ptr_reg

#axiomsClean run_header
/--
info: Trust assumptions used by run_header:
  none
-/
#guard_msgs in
#print_trust_assumptions run_header

#axiomsClean run_mask
/--
info: Trust assumptions used by run_mask:
  none
-/
#guard_msgs in
#print_trust_assumptions run_mask

#axiomsClean run_address
/--
info: Trust assumptions used by run_address:
  none
-/
#guard_msgs in
#print_trust_assumptions run_address

#axiomsClean lower_load
/--
info: Trust assumptions used by lower_load:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_load

#axiomsClean split_body
/--
info: Trust assumptions used by split_body:
  none
-/
#guard_msgs in
#print_trust_assumptions split_body

#axiomsClean offset_lt
/--
info: Trust assumptions used by offset_lt:
  none
-/
#guard_msgs in
#print_trust_assumptions offset_lt

#axiomsClean active_load_mem
/--
info: Trust assumptions used by active_load_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions active_load_mem

#axiomsClean active_load
/--
info: Trust assumptions used by active_load:
  none
-/
#guard_msgs in
#print_trust_assumptions active_load

#axiomsClean inactive_zero
/--
info: Trust assumptions used by inactive_zero:
  none
-/
#guard_msgs in
#print_trust_assumptions inactive_zero

#axiomsClean inactive_work
/--
info: Trust assumptions used by inactive_work:
  none
-/
#guard_msgs in
#print_trust_assumptions inactive_work

#axiomsClean read_cell
/--
info: Trust assumptions used by read_cell:
  none
-/
#guard_msgs in
#print_trust_assumptions read_cell

#axiomsClean reg_site
/--
info: Trust assumptions used by reg_site:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_site

#axiomsClean active_load_regs
/--
info: Trust assumptions used by active_load_regs:
  none
-/
#guard_msgs in
#print_trust_assumptions active_load_regs

#axiomsClean inactive_live
/--
info: Trust assumptions used by inactive_live:
  none
-/
#guard_msgs in
#print_trust_assumptions inactive_live

#axiomsClean inactive_work_live
/--
info: Trust assumptions used by inactive_work_live:
  none
-/
#guard_msgs in
#print_trust_assumptions inactive_work_live

#axiomsClean read_cell_frame
/--
info: Trust assumptions used by read_cell_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions read_cell_frame

#axiomsClean read_cell_live
/--
info: Trust assumptions used by read_cell_live:
  none
-/
#guard_msgs in
#print_trust_assumptions read_cell_live

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedLoad
