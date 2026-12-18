import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedBatch
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedSegment
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedFire

/-! #1530. Commit the CTA arrival of one lane in an existing schedule.
The bump resumes the exact cursor returned by the prepared cut. -/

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

open AlignedFire (Clean)

def Returned (pc : Cursor) : Prop :=
  pc.returned = none ∨ ∃ (r : RegName) (v : Int),
    pc.returned = some (⟨r,.int,[]⟩, [(0,.of .int v)])

theorem arrive {A : Nat} {x : Input}
    [reading : AlignedOracle.Reading Bool.false A x] {cells : CellWrites} {s : Config Cursor} {t j : Nat}
    {pc next : Cursor} {out : Prefix} (clean : Clean (kernel A x cells) s j)
    (ready : s.pc (lane t) = some (.ready pc)) (ret : Returned pc)
    (cut : pc.prepare (args cta 2 reading.values t)
      (s.mem.view (lane t)) = some ⟨out,some (arrival cta,next)⟩)
    (mem : out.state.mem = (s.mem.view (lane t)).mem) :
    ∃ f, Run (kernel A x cells) s [.agent (lane t),.agent (lane t)] f ∧
      Clean (kernel A x cells) f (j+1) ∧ f.pc (lane t) = some (.ready next) ∧
      (f.mem.view (lane t)).regs = out.state.regs ∧ Others t s f ∧ f.mem.cell = s.mem.cell := by
  let l := kernel A x cells
  obtain ⟨m,rs,ws,issue,hist,pend,wait,same,view,other⟩ := AlignedSegment.issue
    (l := l) rfl (fun _ => rfl) ready clean.2.1 ret rfl cut mem
  have eq : m.trace = s.trace := by simp [Machine.trace,hist,Occurrence.event?]
  have cleared : ∀ q, ¬ InFlight m.trace q := eq.symm ▸ clean.2.1
  let e := (arrival cta).head.emission (lane t)
  have access : e.event.AccessibleBy l.symm e.actor := by
    intro kind p mode h
    cases h
  have fired : Fire l m.toMachine e m.mem m.pending none := by
    refine Fire.bump (lane t) ⟨.phase cta 0,.add,1,.atomic .cta .release⟩ j ?_
    intro _
    change some (Counter.value l.initialCount m.trace (.phase cta 0)) = some j
    rw [eq,clean.2.2]
  obtain ⟨f,fire,hist',empty,atPC,post,rest⟩ :=
    AlignedFire.one wait rfl (pend.trans clean.1) cleared access fired
  refine ⟨f,.cons issue (.cons fire (.nil _)),?_,atPC,?_,?_,post ▸ same⟩
  · apply AlignedFire.advance (t := t) (rs := rs) (ws := ws) (e := e) clean _ empty .arrive
    rw [hist',hist,List.append_assoc]
    rfl
  · rw [post,view]
  · intro u ne
    rw [post,rest u ne]
    exact other u ne

#axiomsClean arrive
/--
info: Trust assumptions used by arrive:
  none
-/
#guard_msgs in
#print_trust_assumptions arrive

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedBatch
