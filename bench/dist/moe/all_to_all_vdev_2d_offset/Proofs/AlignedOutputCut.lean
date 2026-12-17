import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBoth

/-! D2 (#1530). From the second CTA wait to the first output-phase
cut of a single batch. Active lanes outside warp zero load the preceding
row's aligned end. Warp zero skips the load, and masked lanes finish. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec
open AlignedEntry (args bodyWork)
open AlignedExec (reg)
open AlignedFirstRun (storage)
open AlignedLaunch (cta)
open private visitWork visitNodes visitNode visitSite visitIterations Prefix.run
  Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private lower_load from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad
open private tile_ptrAdd_raw0 from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter

set_option maxRecDepth 16000
set_option maxHeartbeats 1200000

structure OutputRegs (width : Nat) (w i : Fin 32) (v : Int) (s : BlockState) : Prop where
  lane : s.regs .nat [] (reg Bool.false "lane_id") = some (Tile.scalar i.val)
  len : s.regs .int [] (reg Bool.false "valid_len") = some (Tile.scalar (width : Int))
  task : s.regs .int [] (reg Bool.false "warp_task_id") = some (Tile.scalar (w.val : Int))
  base : s.regs .int [] (reg Bool.false "tile_start_flat") =
    some (Tile.scalar ((w.val * width : Nat) : Int))
  target : s.regs .int [] (reg Bool.false "prefix_target") = some (Tile.scalar v)

def outputPC (t : Nat) : Cursor :=
  {secondPC with ctaPhase := 2, warpStep := if t < 32 then 43 else 6}

def outputId := (scanLayout Bool.false).siteBase + 19 + 22

def previousSlot (w : Fin 32) := slotAddr ⟨w.val - 1, by omega⟩

def outputResult : List Stmt :=
  [.assign .int [] (reg Bool.false "prefix_target") (.add .int .nil
    (.ref .int [] (reg Bool.false "prefix_target")) (.ref .int [] (siteReg outputId "_result")))]

def outputStore : List Node :=
  match secondBody.drop 3 with
  | _ :: .branch _ yes _ :: _ => yes.drop 2
  | _ => []

def outputTail : List Work := .code [] :: (bodyWork Bool.false "loc" "psum" 2 storage).tail
def outputWork : List Work := .code outputStore :: outputTail

def outputResume (t : Nat) : Cursor :=
  {outputPC t with work := .code [.code outputResult] :: outputWork}

private def outCtrl := ((scanLayout Bool.false).ctrl ++ "_1_3") ++ "_0_11"

private def validity : List Stmt :=
  [.assign .bool [] (outCtrl ++ "_condition") (.lt .int .nil
    (.castNatToInt (.ref .nat [] (reg Bool.false "lane_id"))) (.ref .int [] (reg Bool.false "valid_len")))]

private def positive : List Stmt :=
  [.assign .bool [] (outCtrl ++ "_0_0_condition") (.gt .int .nil
    (.ref .int [] (reg Bool.false "warp_task_id")) (.constInt 0))]

private def address : List Stmt :=
  [.assign .ptr [] (siteReg outputId "_arg0")
    (.ptrAdd .nil (.ptrBase ("psum" : RegionName)) (.castIntToNat
      (.sub .int .nil (.ref .int [] (reg Bool.false "warp_task_id")) (.constInt 1))))]

private def previous : List Node :=
  [.code address, .site (mkLoadSite outputId storage), .code outputResult]

private theorem split_output : secondBody.drop 3 =
    [.code validity,.branch (outCtrl ++ "_condition")
      (.code positive :: .branch (outCtrl ++ "_0_0_condition") previous [] :: outputStore) []] := rfl

private theorem reg_ctrl (r suffix : String) : reg Bool.false r ≠ outCtrl ++ suffix := by
  intro e
  have := congrArg String.toList e
  simp [reg,outCtrl,scanLayout,String.toList_append] at this

private theorem reg_site (r : String) : reg Bool.false r ≠ siteReg outputId "_arg0" := by
  intro e
  have := congrArg String.toList e
  simp [reg,siteReg,scanLayout,String.toList_append] at this

attribute [local simp] reg_ctrl reg_site

variable {width : Nat} {w i : Fin 32} {v : Int} {s : BlockState} {ev : Prefix}

private theorem valid_lane (h : OutputRegs width w i v s) :
    ∃ out, Prefix.run ⟨s, []⟩ validity = some out ∧
      out.state.regs .bool [] (outCtrl ++ "_condition") = some (Tile.scalar (decide (i.val < width))) ∧
      out.state.mem = s.mem ∧ OutputRegs width w i v out.state := by
  let a := s.setReg (outCtrl ++ "_condition") .bool [] (Tile.scalar (decide (i.val < width)))
  refine ⟨⟨a,validity⟩,?_,by simp [a,BlockState.setReg],rfl,?_⟩
  · apply prefixRun_eq (by rfl)
    unfold validity
    rw [stepPrefixCode_assign (v := Tile.scalar (decide (i.val < width))) (by
      simp [evalOp,h.lane,h.len,Tile.cop,ComparableDType.lt,-Tile.scalar_eta,Tile.scalar])]
    rfl
  · constructor <;> simp [a,BlockState.setReg,h.lane,h.len,h.task,h.base,h.target]

private theorem positive_row (h : OutputRegs width w i v ev.state) :
    ∃ out, Prefix.run ev positive = some out ∧
      out.state.regs .bool [] (outCtrl ++ "_0_0_condition") =
        some (Tile.scalar (decide (0 < w.val))) ∧
      out.state.mem = ev.state.mem ∧ OutputRegs width w i v out.state := by
  let a := ev.state.setReg (outCtrl ++ "_0_0_condition") .bool [] (Tile.scalar (decide (0 < w.val)))
  refine ⟨⟨a,ev.code ++ positive⟩,?_,by simp [a,BlockState.setReg],rfl,?_⟩
  · apply prefixRun_eq (by rfl)
    unfold positive
    rw [stepPrefixCode_assign (v := Tile.scalar (decide (0 < w.val))) (by
      simp [evalOp,h.task,Tile.cop,ComparableDType.gt,-Tile.scalar_eta,Tile.scalar])]
    rfl
  · constructor <;> simp [a,BlockState.setReg,h.lane,h.len,h.task,h.base,h.target]

private theorem address_row (h : OutputRegs width w i v ev.state) :
    ∃ out, Prefix.run ev address = some out ∧
      out.state.regs .ptr [] (siteReg outputId "_arg0") =
        some (Tile.scalar (("psum" : RegionName),w.val-1)) ∧
      out.state.mem = ev.state.mem ∧ OutputRegs width w i v out.state := by
  let ptr := (("psum" : RegionName),w.val-1)
  let a := ev.state.setReg (siteReg outputId "_arg0") .ptr [] (Tile.scalar ptr)
  refine ⟨⟨a,ev.code ++ address⟩,?_,by simp [a,ptr,BlockState.setReg],rfl,?_⟩
  · apply prefixRun_eq (by rfl)
    unfold address
    rw [stepPrefixCode_assign (v := Tile.scalar ptr) (by
      simp [ptr,evalOp,h.task,Tile.bop,NumericDType.sub,-Tile.scalar_eta,Tile.scalar,tile_ptrAdd_raw0])]
    rfl
  · constructor <;> simp [a,BlockState.setReg,h.lane,h.len,h.task,h.base,h.target]

private theorem enter_output (o : WarpPremiseOracle) {t : Nat} (ht : t < 1024) :
    (released2 t).prepare (args cta 2 o t) s = visitWork (args cta 2 o t)
      (.code (secondBody.drop 3) :: (bodyWork Bool.false "loc" "psum" 2 storage).tail)
      ⟨s,[]⟩ (outputPC t) := by
  have enter : (released2 t).enter s = some s := rfl
  simp [Cursor.prepare,args,Agent.cta?,Agent.rankOf,cta,ht,enter]
  rfl

/-- The loop has no remaining iterations or nodes outside the output arm. -/
theorem visit_output_tail (a : LaunchArgs) (ev : Prefix) (pc : Cursor) :
    visitWork a outputTail ev pc = some ⟨ev,none⟩ := by
  simp [outputTail,bodyWork,visitWork,visitNodes,visitIterations]

/-- An active lane in a later row first requests the preceding slot.
This cut precedes the read and makes no assumption on its result. -/
theorem output_load (o : WarpPremiseOracle) (h : OutputRegs width w i v s)
    (hw : 0 < w.val) (active : i.val < width) :
    ∃ out : Prefix, (released2 (tid w i)).prepare (args cta 2 o (tid w i)) s =
        some ⟨out,some (loadSiteGroup outputId (previousSlot w),outputResume (tid w i))⟩ ∧
      out.state.mem = s.mem ∧ OutputRegs width w i v out.state := by
  obtain ⟨a,first,yes,m1,ha⟩ := valid_lane h
  obtain ⟨b,test,prior,m2,hb⟩ := positive_row ha
  obtain ⟨out,fill,ptr,m3,live⟩ := address_row hb
  rw [decide_eq_true active] at yes
  rw [decide_eq_true hw] at prior
  have cut := lower_load (cta := cta) (numRanks := 2) (o := o) (t := tid w i)
    (pc := outputPC (tid w i)) (st := storage) ptr
  refine ⟨out,?_,m3.trans (m2.trans m1),live⟩
  rw [enter_output o (by unfold tid; omega),split_output]
  simp [visitWork,visitNodes,visitNode,visitSite,first,yes,test,prior,previous,fill,cut,
    outputResume,outputWork,outputTail]
  rfl

/-- The first row needs no preceding slot and proceeds directly to the store. -/
theorem output_zero (o : WarpPremiseOracle) (h : OutputRegs width 0 i v s)
    (active : i.val < width) :
    ∃ out : Prefix, (released2 (tid 0 i)).prepare (args cta 2 o (tid 0 i)) s =
        visitWork (args cta 2 o (tid 0 i)) outputWork out (outputPC (tid 0 i)) ∧
      out.state.mem = s.mem ∧ OutputRegs width 0 i v out.state := by
  obtain ⟨a,first,yes,m1,ha⟩ := valid_lane h
  obtain ⟨b,test,prior,m2,hb⟩ := positive_row ha
  rw [decide_eq_true active] at yes
  rw [decide_eq_false (by decide : ¬ 0 < (0 : Fin 32).val)] at prior
  refine ⟨b,?_,m2.trans m1,hb⟩
  rw [enter_output o (by unfold tid; omega),split_output]
  cases result : visitNodes (args cta 2 o (tid 0 i)) outputStore b (outputPC (tid 0 i)) with
  | none => simp [visitWork,visitNodes,visitNode,first,yes,test,prior,outputWork,result]
  | some action =>
    cases action <;> simp [visitWork,visitNodes,visitNode,first,yes,test,prior,outputWork,
      outputTail,result]

/-- A masked lane finishes without requesting a load or store. -/
theorem output_masked (o : WarpPremiseOracle) (h : OutputRegs width w i v s)
    (outside : width ≤ i.val) :
    ∃ out : Prefix, (released2 (tid w i)).prepare (args cta 2 o (tid w i)) s =
        some ⟨out,none⟩ ∧ out.state.mem = s.mem ∧ OutputRegs width w i v out.state := by
  obtain ⟨out,first,yes,mem,live⟩ := valid_lane h
  rw [decide_eq_false (not_lt.mpr outside)] at yes
  refine ⟨out,?_,mem,live⟩
  rw [enter_output o (by unfold tid; omega),split_output]
  simp [visitWork,visitNodes,visitNode,visitIterations,first,yes,bodyWork]

#axiomsClean split_output
/--
info: Trust assumptions used by split_output:
  none
-/
#guard_msgs in
#print_trust_assumptions split_output

#axiomsClean reg_ctrl
/--
info: Trust assumptions used by reg_ctrl:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_ctrl

#axiomsClean reg_site
/--
info: Trust assumptions used by reg_site:
  none
-/
#guard_msgs in
#print_trust_assumptions reg_site

#axiomsClean valid_lane
/--
info: Trust assumptions used by valid_lane:
  none
-/
#guard_msgs in
#print_trust_assumptions valid_lane

#axiomsClean positive_row
/--
info: Trust assumptions used by positive_row:
  none
-/
#guard_msgs in
#print_trust_assumptions positive_row

#axiomsClean address_row
/--
info: Trust assumptions used by address_row:
  none
-/
#guard_msgs in
#print_trust_assumptions address_row

#axiomsClean enter_output
/--
info: Trust assumptions used by enter_output:
  none
-/
#guard_msgs in
#print_trust_assumptions enter_output

#axiomsClean visit_output_tail
/--
info: Trust assumptions used by visit_output_tail:
  none
-/
#guard_msgs in
#print_trust_assumptions visit_output_tail

#axiomsClean output_load
/--
info: Trust assumptions used by output_load:
  none
-/
#guard_msgs in
#print_trust_assumptions output_load

#axiomsClean output_zero
/--
info: Trust assumptions used by output_zero:
  none
-/
#guard_msgs in
#print_trust_assumptions output_zero

#axiomsClean output_masked
/--
info: Trust assumptions used by output_masked:
  none
-/
#guard_msgs in
#print_trust_assumptions output_masked

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
