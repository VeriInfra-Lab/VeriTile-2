import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedCarry
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedPass

/-! D2 (#1530). The next cut of the compiled one-batch scan after the
first barrier. Warp zero addresses the 32 partial sums directly. The
other warps skip the scan and reach the next barrier arrival. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
open VeriTile VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Triton hiding cdiv
open ScanExtract ScanBridge ScanExec AlignedExtract
open AlignedExec (reg)
open AlignedEntry (args bodyWork bodyPC)
open AlignedLoad (afterRow)
open AlignedFirstRun (storage)
open AlignedLaunch (cta)
open private visitWork visitNodes visitNode visitSite lowerSite lowerExtra
  Prefix.run stepPrefixCode Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private lower_load reg_eq from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad
open private tile_ptrAdd_raw0 from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

structure SecondInput (w i : Fin 32) (s : BlockState) : Prop where
  lane : s.regs .nat [] (reg Bool.false "lane_id") = some (Tile.scalar i.val)
  warp : s.regs .nat [] (reg Bool.false "warp_id") = some (Tile.scalar w.val)
  batch : s.regs .int [] (reg Bool.false "i") = some (Tile.scalar 0)
  total : s.regs .int [] (reg Bool.false "total_tiles") = some (Tile.scalar 32)
  tiles : s.regs .int [] (reg Bool.false "num_tiles_per_row") = some (Tile.scalar 1)

structure SecondReady (i : Fin 32) (s : BlockState) : Prop where
  lane : s.regs .nat [] (reg Bool.false "lane_id") = some (Tile.scalar i.val)
  batch : s.regs .int [] (reg Bool.false "i") = some (Tile.scalar 0)
  num : s.regs .int [] (reg Bool.false "num_tiles_this_iter") = some (Tile.scalar 32)
  tiles : s.regs .int [] (reg Bool.false "num_tiles_per_row") = some (Tile.scalar 1)

def secondPC : Cursor := { AlignedPartial.pc with ctaPhase := 1 }
def secondId := (scanLayout Bool.false).siteBase + 19 + 12
def secondBody (A : Nat) := (afterRow Bool.false "loc" "psum" A storage).tail
def secondBodyYes (A : Nat) : List Node :=
  match secondBody A with
  | _ :: .branch _ yes _ :: _ => yes
  | _ => []

def secondResult : List Stmt :=
  [.assign .int [] (reg Bool.false "val") (.ref .int [] (siteReg secondId "_result"))]
def secondTail (A : Nat) : List Work :=
  .code ((secondBody A).drop 2) :: (bodyWork Bool.false "loc" "psum" A storage).tail
def secondWork (A : Nat) : List Work := .code ((secondBodyYes A).drop 2) :: secondTail A
def secondResume (A : Nat) : Cursor := { secondPC with work := .code [.code secondResult] :: secondWork A }

private def ctrl := ((scanLayout Bool.false).ctrl ++ "_1_3") ++ "_0_9"
private def header : List Stmt :=
  let size : Op .int [] := .castNatToInt (.constNat 32)
  [.assign .int [] (reg Bool.false "num_tiles_this_iter")
    (minIntOp size (.sub .int .nil (.ref .int [] (reg Bool.false "total_tiles"))
      (.mul .int .nil (.ref .int [] (reg Bool.false "i")) size))),
   .assign .bool [] (ctrl ++ "_condition")
     (.eq .nat .nil (.ref .nat [] (reg Bool.false "warp_id")) (.constNat 0))]

private def guardCode : List Stmt :=
  [.assign .bool [] (ctrl ++ "_0_0_condition") (.lt .int .nil
    (.castNatToInt (.ref .nat [] (reg Bool.false "lane_id")))
    (.ref .int [] (reg Bool.false "num_tiles_this_iter")))]

private def pointerCode : List Stmt :=
  [.assign .ptr [] (siteReg secondId "_arg0")
    (.ptrAdd .nil (.ptrBase ("psum" : RegionName))
      (.castIntToNat (.add .int .nil
        (.mul .int .nil (.ref .int [] (reg Bool.false "i")) (.castNatToInt (.constNat 32)))
        (.castNatToInt (.ref .nat [] (reg Bool.false "lane_id"))))))]

private theorem split_second {A : Nat} : secondBody A =
    .code header :: .branch (ctrl ++ "_condition")
      (.code guardCode :: .branch (ctrl ++ "_0_0_condition")
        [.code pointerCode, .site (mkLoadSite secondId storage), .code secondResult]
        [.code (AlignedLoad.maskedCode Bool.false)] :: (secondBodyYes A).drop 2)
      [] :: (secondBody A).drop 2 := by rfl

private theorem second_ctrl (r s : String) : reg Bool.false r ≠ ctrl ++ s := by
  intro e
  have := congrArg String.toList e
  simp [reg, ctrl, scanLayout, String.toList_append] at this

private theorem second_site (r s : String) : reg Bool.false r ≠ siteReg secondId s := by
  intro e
  have := congrArg String.toList e
  simp [reg, siteReg, scanLayout, String.toList_append] at this

attribute [local simp] reg_eq second_ctrl second_site

variable {w i : Fin 32} {s : BlockState} {ev : Prefix}

private theorem run_header (h : SecondInput w i s) :
    ∃ out, Prefix.run ⟨s, []⟩ header = some out ∧
      out.state.regs .bool [] (ctrl ++ "_condition") = some (Tile.scalar (decide (w.val = 0))) ∧
      SecondReady i out.state ∧ out.state.mem = s.mem ∧
      carried Bool.false out.state.regs = carried Bool.false s.regs := by
  let a := s.setReg (reg Bool.false "num_tiles_this_iter") .int [] (Tile.scalar 32)
  let b := a.setReg (ctrl ++ "_condition") .bool [] (Tile.scalar (decide (w.val = 0)))
  refine ⟨⟨b, header⟩, ?_, by simp [b, BlockState.setReg], ?_, rfl, ?_⟩
  · apply prefixRun_eq (by rfl)
    unfold header
    rw [stepPrefixCode_assign (v := Tile.scalar (min (32 : Int) 32)) (by
      apply evalOp_minIntOp
      · simp [evalOp, -Tile.scalar_eta, Tile.scalar]
      · simp [evalOp, h.total, h.batch, Tile.bop, NumericDType.mul, NumericDType.sub,
          -Tile.scalar_eta, Tile.scalar])]
    rw [stepPrefixCode_assign (v := Tile.scalar (decide (w.val = 0))) (by
      simp [evalOp, h.warp, BlockState.setReg, Tile.cop, ComparableDType.eq,
        -Tile.scalar_eta, Tile.scalar])]
    rfl
  · constructor <;> simp [b, a, BlockState.setReg, h.lane, h.batch, h.tiles]
  · simp [b, a, BlockState.setReg, carried]

private theorem run_guard (h : SecondReady i ev.state) :
    ∃ out, Prefix.run ev guardCode = some out ∧
      out.state.regs .bool [] (ctrl ++ "_0_0_condition") = some (Tile.scalar Bool.true) ∧
      SecondReady i out.state ∧ out.state.mem = ev.state.mem ∧
      carried Bool.false out.state.regs = carried Bool.false ev.state.regs := by
  let a := ev.state.setReg (ctrl ++ "_0_0_condition") .bool [] (Tile.scalar Bool.true)
  refine ⟨⟨a, ev.code ++ guardCode⟩, ?_, by simp [a, BlockState.setReg], ?_, rfl, ?_⟩
  · apply prefixRun_eq (by rfl)
    unfold guardCode
    have hi : (i.val : Int) < 32 := by omega
    rw [stepPrefixCode_assign (v := Tile.scalar Bool.true) (by
      simp [evalOp, h.lane, h.num, Tile.cop, ComparableDType.lt, -Tile.scalar_eta, Tile.scalar, hi])]
    rfl
  · constructor <;> simp [a, BlockState.setReg, h.lane, h.batch, h.tiles, h.num]
  · simp [a, BlockState.setReg, carried]

private theorem run_pointer (h : SecondReady i ev.state) :
    ∃ out, Prefix.run ev pointerCode = some out ∧
      out.state.regs .ptr [] (siteReg secondId "_arg0") = some (Tile.scalar (("psum" : RegionName), i.val)) ∧
      SecondReady i out.state ∧ out.state.mem = ev.state.mem ∧
      carried Bool.false out.state.regs = carried Bool.false ev.state.regs := by
  let a := ev.state.setReg (siteReg secondId "_arg0") .ptr [] (Tile.scalar (("psum" : RegionName), i.val))
  refine ⟨⟨a, ev.code ++ pointerCode⟩, ?_, by simp [a, BlockState.setReg], ?_, rfl, ?_⟩
  · apply prefixRun_eq (by rfl)
    unfold pointerCode
    rw [stepPrefixCode_assign (v := Tile.scalar (("psum" : RegionName), i.val)) (by
      simp [evalOp, h.batch, h.lane, Tile.bop, NumericDType.mul, NumericDType.add,
        -Tile.scalar_eta, Tile.scalar, tile_ptrAdd_raw0])]
    rfl
  · constructor <;> simp [a, BlockState.setReg, h.lane, h.batch, h.tiles, h.num]
  · simp [a, BlockState.setReg, carried]

private theorem enter_second {A : Nat} {t : Nat} (o : WarpPremiseOracle) (ht : t < 1024) :
    (released A).prepare (args cta 2 o t) s = visitWork (args cta 2 o t)
      (.code (secondBody A) :: (bodyWork Bool.false "loc" "psum" A storage).tail) ⟨s, []⟩ secondPC := by
  have enter : (released A).enter s = some s := rfl
  simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, cta, ht, enter]
  rfl

/-- Warp zero reads one partial sum per lane. The load has not fired at
this cut. Its continuation retains the assignment and the whole scan. -/
theorem second_load {A : Nat} (o : WarpPremiseOracle) (h : SecondInput 0 i s) :
    ∃ out : Prefix, (released A).prepare (args cta 2 o i.val) s =
      some ⟨out, some (loadSiteGroup secondId (slotAddr i), secondResume A)⟩ ∧
      out.state.mem = s.mem ∧ SecondReady i out.state ∧
      carried Bool.false out.state.regs = carried Bool.false s.regs := by
  obtain ⟨r, hr, valid, live, mr, tr⟩ := run_header h
  have enabled : r.state.regs .bool [] (ctrl ++ "_condition") = some (Tile.scalar Bool.true) := valid
  obtain ⟨m, hm, active, ready, mm, tm⟩ := run_guard live
  obtain ⟨out, hout, ptr, regs, mo, tgt⟩ := run_pointer ready
  have cut := lower_load (cta := cta) (numRanks := 2) (o := o) (t := i.val)
    (pc := secondPC) (st := storage) ptr
  refine ⟨out, ?_, mo.trans (mm.trans mr), regs, tgt.trans (tm.trans tr)⟩
  rw [enter_second o (by omega), split_second]
  simp [visitWork, visitNodes, visitNode, visitSite, hr, enabled, hm, active, hout, cut,
    secondResume, secondWork, secondTail]
  rfl

/-- Phase index 1 reuses the CTA counter. Its threshold is now 2048. -/
def secondArrival : SiteGroup :=
  { head := .mk (.bump ⟨.phase cta 0, .add, 1, .atomic .cta .release⟩) none
    tail := [], readLane := none }

def secondPending : SiteGroup :=
  { head := .mk (.wait (.phase cta 0) .ge 2048 (.atomic .cta .acquire)) none
    tail := [], readLane := none }

/-- Warps that skip the second scan have not advanced their shuffle index. -/
def secondBarrier (A : Nat) : Cursor :=
  { secondPC with
    ctaPhase := 2
    work := .emit secondPending :: .code ((secondBody A).drop 3) ::
      (bodyWork Bool.false "loc" "psum" A storage).tail }

private theorem lower_second_sync {t : Nat} (o : WarpPremiseOracle)
    (ht : t < 1024) (id : Nat) (state : BlockState) :
    lowerSite (args cta 2 o t) secondPC state (mkSyncSite id storage) =
      some ({ secondPC with ctaPhase := 2 }, [.emit secondArrival, .emit secondPending]) := by
  simp [lowerSite, lowerExtra, mkSyncSite, args, secondPC, AlignedPartial.pc, bodyPC,
    LanguageExtra.Call.lower, LanguageExtra.Barrier.events, ht, secondArrival, secondPending]
  exact ⟨rfl, rfl⟩

/-- The inactive warps reach the next barrier without a partial-sum read. -/
theorem second_skip {A : Nat} (o : WarpPremiseOracle) (h : SecondInput w i s) (hw : w.val ≠ 0) :
    ∃ out : Prefix, (released A).prepare (args cta 2 o (tid w i)) s =
      some ⟨out, some (secondArrival, secondBarrier A)⟩ ∧
      out.state.mem = s.mem ∧ SecondReady i out.state ∧
      carried Bool.false out.state.regs = carried Bool.false s.regs := by
  obtain ⟨r, hr, valid, live, mr, tr⟩ := run_header h
  rw [decide_eq_false hw] at valid
  have ht : tid w i < 1024 := by unfold tid; omega
  let id := (scanLayout Bool.false).siteBase + 19 + 21
  have split : (secondBody A).drop 2 = .site (mkSyncSite id storage) :: (secondBody A).drop 3 := rfl
  have cut := lower_second_sync o ht id r.state
  refine ⟨r, ?_, mr, live, tr⟩
  rw [enter_second o ht, split_second, split]
  simp [visitWork, visitNodes, visitNode, visitSite, hr, valid, cut, secondBarrier]

#axiomsClean split_second
/--
info: Trust assumptions used by split_second:
  none
-/
#guard_msgs in
#print_trust_assumptions split_second

#axiomsClean second_ctrl
/--
info: Trust assumptions used by second_ctrl:
  none
-/
#guard_msgs in
#print_trust_assumptions second_ctrl

#axiomsClean second_site
/--
info: Trust assumptions used by second_site:
  none
-/
#guard_msgs in
#print_trust_assumptions second_site

#axiomsClean run_header
/--
info: Trust assumptions used by run_header:
  none
-/
#guard_msgs in
#print_trust_assumptions run_header

#axiomsClean run_guard
/--
info: Trust assumptions used by run_guard:
  none
-/
#guard_msgs in
#print_trust_assumptions run_guard

#axiomsClean run_pointer
/--
info: Trust assumptions used by run_pointer:
  none
-/
#guard_msgs in
#print_trust_assumptions run_pointer

#axiomsClean enter_second
/--
info: Trust assumptions used by enter_second:
  none
-/
#guard_msgs in
#print_trust_assumptions enter_second

#axiomsClean second_load
/--
info: Trust assumptions used by second_load:
  none
-/
#guard_msgs in
#print_trust_assumptions second_load

#axiomsClean lower_second_sync
/--
info: Trust assumptions used by lower_second_sync:
  none
-/
#guard_msgs in
#print_trust_assumptions lower_second_sync

#axiomsClean second_skip
/--
info: Trust assumptions used by second_skip:
  none
-/
#guard_msgs in
#print_trust_assumptions second_skip

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
