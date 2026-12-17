import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedCarry
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBatch

/-! D2 (#1530). Warp zero executes the 32 indexed row adjustments
at steps 11 through 42. The following cut is the aligned row-end store,
before the write itself and the second barrier. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec AlignedExtract AlignedExec AlignedRows
open AlignedLaunch (cta)
open AlignedFirstRun (storage)
open private visitNodes visitNode visitSite visitIterations lowerSite lowerExtra
  Prefix.run stepPrefixCode writeCode Advance Advance.more Advance.cut
  projectAccess seedInactive operandName CallSite.operandType readOperand operandValue
  operandAddress pointerAddr CallSite.checkedReading reordered
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private bindings from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExec
open private append_more from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRow
open private le_evalAddr_eq le_evalOp_store
  from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec
open private tile_ptrAdd_raw0 from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter

set_option maxRecDepth 16000
set_option maxHeartbeats 1400000

def endStart : Cursor := { AlignedPartial.pc with ctaPhase := 1, warpStep := 11 }
def secondStoreId := (scanLayout Bool.false).siteBase + 19 + 20

private def countReg := reg Bool.false "num_tiles_this_iter"

private def saved (s : BlockState) := (s.mem, carried Bool.false s.regs, s.regs .int [] countReg)

private def away (r : RegName) := decide
  (dest ≠ r ∧ countReg ≠ r ∧ reg Bool.false "lane_id" ≠ r ∧ reg Bool.false "valid_len" ≠ r ∧
    reg Bool.false "warp_task_id" ≠ r ∧ reg Bool.false "tile_start_flat" ≠ r)

private def keeps : Stmt → Bool
  | .assign _ _ r _ => away r
  | .ifThen _ [.assign _ _ r _] => away r
  | _ => Bool.false

private theorem keep_one {stmt : Stmt} {s t : BlockState}
    (free : keeps stmt = Bool.true) (run : stepStmt stmt s = some t) :
    saved t = saved s := by
  have assign {d sh} {r : RegName} {e : Op d sh}
      (ok : away r = Bool.true) (hit : stepStmt (.assign d sh r e) s = some t) :
      saved t = saved s := by
    obtain ⟨h₁,h₂,h₃,h₄,h₅,h₆⟩ := of_decide_eq_true ok
    unfold dest at h₁
    rw [stepStmt] at hit
    obtain ⟨v,_,last⟩ := Option.bind_eq_some_iff.mp hit
    cases last
    simp [saved,carried,BlockState.setReg,h₁,h₂,h₃,h₄,h₅,h₆]
  unfold keeps at free
  split at free
  · exact assign free run
  · rw [stepStmt] at run
    obtain ⟨v,_,body⟩ := Option.bind_eq_some_iff.mp run
    split at body
    · rw [stepStmts] at body
      split at body
      · rename_i hit
        rw [stepStmts] at body
        cases body
        exact assign free hit
      · contradiction
    · cases body
      rfl
  · contradiction

private theorem keep_code {ev out : Prefix} {ss : List Stmt}
    (free : ss.all keeps = Bool.true) (run : Prefix.run ev ss = some out) :
    saved out.state = saved ev.state := by
  unfold Prefix.run at run
  obtain ⟨_,_,run⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨s,hit,last⟩ := Option.bind_eq_some_iff.mp run
  cases last
  rw [stepPrefixCode_eq] at hit
  suffices ∀ (xs : List Stmt), xs.all keeps = Bool.true →
      ∀ (a : BlockState), stepStmts xs a = some s → saved s = saved a from
    this ss free ev.state hit
  intro xs
  induction xs with
  | nil =>
    intro _ a run
    rw [stepStmts] at run
    cases run
    rfl
  | cons stmt rest ih =>
    intro good a run
    rw [stepStmts] at run
    obtain ⟨one,more⟩ := Bool.and_eq_true_iff.mp good
    split at run
    · rename_i b first
      exact (ih more b run).trans (keep_one one first)
    · contradiction

private theorem inner_frame {A : Nat} {i k : Fin 32} {ev out : Prefix} {v : Int}
    (o : WarpPremiseOracle) (pc : Cursor)
    (h : Live Bool.false i v ev.state)
    (run : visitIterations (visitNodes (args cta 2 o i) (body Bool.false A storage))
      (body Bool.false A storage) [bindK Bool.false k.val] ev pc =
        some (Advance.more out {pc with warpStep := pc.warpStep + 1})) :
    saved out.state = saved ev.state := by
  obtain ⟨bound,tested,ready,hb,ht,hc,hi,hp⟩ := prepare_index (k := k) h
  let x := o.shuffle .index (site Bool.false) i.val pc.warpStep
  let r := siteReg (site Bool.false) "_result"
  let write := [Stmt.assign .int [] r (.constInt x)]
  let mid : Prefix := ⟨ready.state.setReg r .int [] (Tile.scalar x),ready.code ++ write⟩
  have fill : Prefix.run ready write = some mid := by
    apply prefixRun_eq (by rfl)
    unfold write
    rw [stepPrefixCode_assign (v := Tile.scalar x) (by simp [evalOp])]
    rfl
  have frame : saved mid.state = saved ev.state :=
    (keep_code (by rfl) fill).trans ((keep_code (by rfl) hi).trans
      ((keep_code (by rfl) ht).trans (keep_code (by rfl) hb)))
  dsimp only [write,r,x] at fill
  cases ha : Prefix.run mid (adjust Bool.false A) with
  | none =>
    simp [visitIterations,hb,body,visitNodes,visitNode,ht,hc,hi,
      lowerSite_index hp.mask hp.data hp.src,writeCode,visitSite,fill,ha] at run
  | some p =>
    simp [visitIterations,hb,body,visitNodes,visitNode,ht,hc,hi,
      lowerSite_index hp.mask hp.data hp.src,writeCode,visitSite,fill,ha] at run
    subst out
    exact (keep_code (by rfl) ha).trans frame

private theorem loop_frame {A : Nat} (ha : 1 < A) {i : Fin 32} {width : Nat} {x : Nat → Nat}
    (o : WarpPremiseOracle)
    (valid : Valid A o (site Bool.false) endStart.warpStep (initial width x) 32)
    (remaining k : Nat) (count : k + remaining = 32) (ev out : Prefix)
    (h : Live Bool.false i
      (rows A o (site Bool.false) endStart.warpStep (initial width x) k i) ev.state)
    (run : visitIterations (visitNodes (args cta 2 o i) (body Bool.false A storage))
      (body Bool.false A storage) ((List.range' k remaining).map (bindK Bool.false))
      ev {endStart with warpStep := endStart.warpStep + k} =
        some (Advance.more out {endStart with warpStep := endStart.warpStep + 32})) :
    saved out.state = saved ev.state := by
  induction remaining generalizing k ev with
  | zero =>
    have eq : k = 32 := by omega
    subst k
    simp only [List.range'_zero,List.map_nil,visitIterations] at run
    cases run
    rfl
  | succ m ih =>
    have hk : k < 32 := by omega
    obtain ⟨bound,next,hb,hv,live,_⟩ :=
      visit_round (k := ⟨k,hk⟩) cta 2 o storage endStart ha valid h
    have step := inner_frame (A := A) (k := ⟨k,hk⟩) (out := next) o
      {endStart with warpStep := endStart.warpStep + k} h (by
        rw [visitIterations,hb]
        simp only [Bind.bind, Option.bind_some, hv]
        rw [visitIterations]
        rfl)
    rw [List.range'_succ,List.map_cons,visitIterations,hb] at run
    simp only [Bind.bind,Option.bind_some,hv] at run
    exact (ih (k+1) (by omega) next live run).trans step

private theorem row_end {A : Nat} (ha : 1 < A) {i : Fin 32} {width : Nat} {x : Nat → Nat}
    (o : WarpPremiseOracle)
    (valid : Valid A o (site Bool.false) endStart.warpStep (initial width x) 32)
    (ev : Prefix) (h : Entry Bool.false i (initial width x i) ev.state) :
    ∃ out, visitNodes (args cta 2 o i)
      [rowEndLoop (scanLayout Bool.false) A 32 storage] ev endStart =
        some (Advance.more out {endStart with warpStep := 43}) ∧
      saved out.state = saved ev.state ∧
      Live Bool.false i (rows A o (site Bool.false) 11 (initial width x) 32 i) out.state := by
  obtain ⟨out,done,live⟩ := visitNodes_rowEndLoop cta 2 o storage endStart ha valid ev h
  refine ⟨out,done,?_,live⟩
  apply loop_frame ha o valid 32 0 rfl ev out h.toLive
  have he : rowEndLoop (scanLayout Bool.false) A 32 storage =
      .loop (reg Bool.false "k")
        (.intRange (ctrl Bool.false ++ "_start") (ctrl Bool.false ++ "_stop")
          (ctrl Bool.false ++ "_step")) (body Bool.false A storage) := rfl
  rw [he,visitNodes,visitNode,bindings h] at done
  simp only [Bind.bind,Option.bind_some] at done
  obtain ⟨step,run,rest⟩ := Option.bind_eq_some_iff.mp done
  cases step with
  | cut => cases rest
  | more p pc =>
    change visitNodes _ [] p pc = _ at rest
    rw [visitNodes] at rest
    cases rest
    exact run

private def check := (scanLayout Bool.false).ctrl ++ "_1_3_0_9_0_9_condition"

private def enabled : List Stmt :=
  [.assign .bool [] check
    (.lt .int .nil (.castNatToInt (.ref .nat [] (reg Bool.false "lane_id")))
      (.ref .int [] countReg))]

private def writeArgs : List Stmt :=
  [.assign .ptr [] (siteReg secondStoreId "_arg0")
     (.ptrAdd .nil (.ptrBase ("psum" : RegionName)) (.castIntToNat
       (.add .int .nil (.mul .int .nil (.ref .int [] (reg Bool.false "i"))
          (.castNatToInt (.constNat 32))) (.castNatToInt (.ref .nat [] (reg Bool.false "lane_id")))))),
   .assign .int [] (siteReg secondStoreId "_arg1") (.ref .int [] (reg Bool.false "prefix_inclusive"))]

/-- The suffix of warp zero's phase-two branch after the second inclusive scan. -/
def storeRest (A : Nat) : List Node :=
  match alignedLoopBody (scanLayout Bool.false) "loc" "psum" A 32 storage with
  | _ :: _ :: _ :: _ :: .branch _ yes _ :: _ => (yes.drop 2).drop 5
  | _ => []

private theorem lower_end {i : Fin 32} {o : WarpPremiseOracle} {s : BlockState}
    {pc : Cursor} {v : Int}
    (hptr : s.regs .ptr [] (siteReg secondStoreId "_arg0") =
      some (Tile.scalar (("psum" : RegionName),i.val)))
    (hval : s.regs .int [] (siteReg secondStoreId "_arg1") = some (Tile.scalar v)) :
    lowerSite (AlignedEntry.args cta 2 o i.val) pc s (mkStoreSite secondStoreId storage) =
      some (pc, [.emit (storeSiteGroup secondStoreId (slotAddr i) v)]) := by
  have hacc : AccessibleAt (fun _ => Bool.true) (.thread cta 0 i.val)
      (ViewName.address (.thread cta 0 i.val) "psum" i.val) := accessibleAt_global_symmAll
  have hne01 : siteReg secondStoreId "_arg0" ≠ siteReg secondStoreId "_arg1" := by simp [siteReg]
  simp [lowerSite, lowerExtra, mkStoreSite, AlignedEntry.args, LanguageExtra.Call.lower,
    CallSite.operandType, operandName_mkArgSyntax, hne01, TileShape.allIndices,
    le_evalAddr_eq, le_evalOp_store, operandAddress, operandValue, readOperand, hptr, hval, pointerAddr,
    MemCell.readAs, MemCell.of, -Tile.scalar_eta, Tile.scalar, hacc, bindingHasActiveLane,
    reordered, List.finRange, projectAccess, CallSite.checkedReading, storeSiteGroup, seedInactive]
  rfl

private theorem operands {i : Fin 32} {v : Int} {ev : Prefix}
    (live : Live Bool.false i v ev.state)
    (tiles : ev.state.regs .int [] countReg = some (Tile.scalar (32 : Int))) :
    ∃ tested out, Prefix.run ev enabled = some tested ∧
      tested.state.regs .bool [] check = some (Tile.scalar Bool.true) ∧
      Prefix.run tested writeArgs = some out ∧ saved out.state = saved ev.state ∧
      out.state.regs .ptr [] (siteReg secondStoreId "_arg0") =
        some (Tile.scalar (("psum" : RegionName),i.val)) ∧
      out.state.regs .int [] (siteReg secondStoreId "_arg1") = some (Tile.scalar v) := by
  let a := ev.state.setReg check .bool [] (Tile.scalar Bool.true)
  let tested : Prefix := ⟨a,ev.code ++ enabled⟩
  let b := a.setReg (siteReg secondStoreId "_arg0") .ptr [] (Tile.scalar (("psum" : RegionName),i.val))
  let c := b.setReg (siteReg secondStoreId "_arg1") .int [] (Tile.scalar v)
  let out : Prefix := ⟨c,tested.code ++ writeArgs⟩
  have test : Prefix.run ev enabled = some tested := by
    apply prefixRun_eq (by rfl)
    unfold enabled
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      have pos : (i.val : Int) < 32 := by omega
      simp [evalOp, live.lane, tiles, Tile.cop, ComparableDType.lt, -Tile.scalar_eta,
        Tile.scalar, pos])]
    rfl
  have fill : Prefix.run tested writeArgs = some out := by
    apply prefixRun_eq (by rfl)
    unfold writeArgs
    change stepPrefixCode _ a = some c
    have lane : a.regs .nat [] (reg Bool.false "lane_id") = some (Tile.scalar i.val) := by
      simp [a,BlockState.setReg,live.lane,show reg Bool.false "lane_id" ≠ check by decide]
    have batch : a.regs .int [] (reg Bool.false "i") = some (Tile.scalar (0 : Int)) := by
      simp [a,BlockState.setReg,live.batch,show reg Bool.false "i" ≠ check by decide]
    rw [stepPrefixCode_assign (v := Tile.scalar (("psum" : RegionName), i.val)) (by
      simp [evalOp,lane,batch,Tile.bop,NumericDType.add,NumericDType.mul,
        -Tile.scalar_eta,Tile.scalar,tile_ptrAdd_raw0])]
    change stepPrefixCode _ b = some c
    rw [stepPrefixCode_assign (v := Tile.scalar v) (by
      simp [b,a,BlockState.setReg,live.val,show reg Bool.false "prefix_inclusive" ≠ check by decide,
        show reg Bool.false "prefix_inclusive" ≠ siteReg secondStoreId "_arg0" by decide])]
    rfl
  refine ⟨tested,out,test,?_,fill,(keep_code (by rfl) fill).trans (keep_code (by rfl) test),?_,?_⟩
  · simp [tested,a,BlockState.setReg]
  · simp [out,c,b,BlockState.setReg,siteReg]
  · simp [out,c,BlockState.setReg]

/-- A warp-zero lane requests its aligned row end in its own partial
slot at the next compiled cut. No delivery is assumed here. -/
theorem second_store {A : Nat} (ha : 1 < A) (o : WarpPremiseOracle) (i : Fin 32) (width : Nat) (x : Nat → Nat)
    (valid : Valid A o (site Bool.false) 11 (initial width x) 32)
    (ev : Prefix) (h : Entry Bool.false i (initial width x i) ev.state)
    (tiles : ev.state.regs .int [] (reg Bool.false "num_tiles_this_iter") =
      some (Tile.scalar (32 : Int))) :
    ∃ out : Prefix, out.state.mem = ev.state.mem ∧
      carried Bool.false out.state.regs = carried Bool.false ev.state.regs ∧
      visitNodes (AlignedEntry.args cta 2 o i.val) (storeRest A) ev endStart =
        some (Advance.cut out (storeSiteGroup secondStoreId (slotAddr i)
          (rows A o (site Bool.false) 11 (initial width x) 32 i))
            {endStart with warpStep := 43, work := [.code [],.code []]}) := by
  obtain ⟨mid,done,frame,live⟩ := row_end ha o valid ev h
  obtain ⟨tested,out,test,cond,fill,same,ptr,val⟩ :=
    operands live ((congrArg (fun p => p.2.2) frame).trans tiles)
  have preserved := same.trans frame
  refine ⟨out,congrArg Prod.fst preserved,congrArg (fun p => p.2.1) preserved,?_⟩
  let tail : List Node := [.code enabled,.branch check
    [.code writeArgs,.site (mkStoreSite secondStoreId storage)] []]
  have split : storeRest A = [rowEndLoop (scanLayout Bool.false) A 32 storage] ++ tail := rfl
  have cut := lower_end (o := o) (pc := {endStart with warpStep := 43}) ptr val
  rw [split]
  change visitNodes (args cta 2 o i) _ _ _ = _
  rw [append_more done]
  change visitNodes (AlignedEntry.args cta 2 o i.val) tail mid _ = _
  simp [tail,visitNodes,visitNode,visitSite,test,cond,fill,cut]

#axiomsClean keep_one
/--
info: Trust assumptions used by keep_one:
  none
-/
#guard_msgs in
#print_trust_assumptions keep_one

#axiomsClean keep_code
/--
info: Trust assumptions used by keep_code:
  none
-/
#guard_msgs in
#print_trust_assumptions keep_code

#axiomsClean inner_frame
/--
info: Trust assumptions used by inner_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions inner_frame

#axiomsClean loop_frame
/--
info: Trust assumptions used by loop_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions loop_frame

#axiomsClean row_end
/--
info: Trust assumptions used by row_end:
  none
-/
#guard_msgs in
#print_trust_assumptions row_end

#axiomsClean lower_end
/--
info: Trust assumptions used by lower_end:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_end

#axiomsClean operands
/--
info: Trust assumptions used by operands:
  none
-/
#guard_msgs in
#print_trust_assumptions operands

#axiomsClean second_store
/--
info: Trust assumptions used by second_store:
  none
-/
#guard_msgs in
#print_trust_assumptions second_store

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
