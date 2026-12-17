import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSecondLoad

/-! #1530. Consume the actual scalar returned by the phase-two partial-sum
load. Ties the saved continuation to the code at the second scan. -/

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

open ScanExtract ScanBridge
open private visitWork visitNodes visitNode Prefix.run
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private reg_eq from bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLoad

def loaded (A : Nat) (i : Fin 32) (v : Int) :=
  (secondResume A).resume (loadSiteGroup secondId (slotAddr i)) [some (.of .int v)]

theorem second_enter {A : Nat} {i : Fin 32} {s : BlockState} (ready : SecondReady i s)
    (o : WarpPremiseOracle) (v : Int) :
    ∃ out : Prefix, (loaded A i v).prepare (args cta 2 o i.val) s =
        visitWork (args cta 2 o i.val) (secondWork A) out secondPC ∧
      SecondReady i out.state ∧ carried Bool.false out.state.regs = carried Bool.false s.regs ∧
      out.state.mem = s.mem ∧
      out.state.regs .int [] (reg Bool.false "val") = some (Tile.scalar v) := by
  let s' := s.setReg (siteReg secondId "_result") .int [] (Tile.scalar v)
  let out : Prefix := ⟨s'.setReg (reg Bool.false "val") .int [] (Tile.scalar v),secondResult⟩
  have enter : (loaded A i v).enter s = some s' := by
    unfold loaded
    rw [ScanIter.cursor_resume_loadSiteGroup (pc := secondResume A) rfl]
    exact ScanIter.cursor_enter_int_scalar (v := v) (r := siteReg secondId "_result") rfl rfl
  have run : Prefix.run ⟨s',[]⟩ secondResult = some out := by
    apply prefixRun_eq (by rfl)
    unfold secondResult
    rw [stepPrefixCode_assign (v := Tile.scalar v) (by simp [s',BlockState.setReg])]
    rfl
  have sep : ∀ r, reg Bool.false r ≠ siteReg secondId "_result" := by
    intro r e
    have := congrArg String.toList e
    simp [reg,siteReg,scanLayout,String.toList_append] at this
  refine ⟨out,?_,?_,?_,rfl,by simp [out,BlockState.setReg]⟩
  · have ht : i.val < 1024 := by omega
    simp [Cursor.prepare, args, Agent.cta?, Agent.rankOf, cta, ht, enter]
    change visitWork (args cta 2 o i.val) (.code [.code secondResult] ::
      secondWork A) ⟨s', []⟩ secondPC = _
    simp [visitWork, visitNodes, visitNode, run, args]
  · constructor <;> simp [out,s',BlockState.setReg,reg_eq,sep,ready.lane,ready.batch,
      ready.num,ready.tiles]
  · simp [carried,out,s',BlockState.setReg,reg_eq,sep]

#axiomsClean second_enter
/--
info: Trust assumptions used by second_enter:
  none
-/
#guard_msgs in
#print_trust_assumptions second_enter

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
