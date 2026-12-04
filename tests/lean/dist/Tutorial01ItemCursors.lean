import bench.dist.tutorials.T01.Proofs.ItemCursors
import bench.dist.tutorials.T01.Proofs.Execution

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Fixed.ItemCursorClient
open Iteration Execution
open private waitCut from bench.dist.tutorials.T01.Proofs.ItemCursors
set_option maxRecDepth 75000
set_option maxHeartbeats 900000
noncomputable section

private abbrev wrap : Fin inputItems := ⟨33, by decide⟩
private def address : Addr := ⟨.global 0,"signal",1⟩

/-- The second generation of slot one, sent by CTA 1 on PE1 and received by
CTA 17 on PE0. The quoted wait events name the same physical slot at 2/3. -/
theorem wrap_waits :
    emitted Bool.true 1 wrap = some (firstWait .eq 0 1 2) ∧
    emitted Bool.false 0 wrap = some (firstWait .eq 0 1 3) := by
  constructor <;> unfold emitted waitCut <;> rw [source_item] <;> rfl'

private def mark (word : Nat) : DistState := hostState.putCell address (.of .nat word)

private abbrev FrontCursor := VeriTile.Dist.Frontend.TritonDist.Cursor

private def crossing (prod : Bool) := if prod then 2 else 3
private def rankAt (prod : Bool) : Fin 2 := if prod then 1 else 0
private def waitActor (prod : Bool) := Agent.cta (actor prod (rankAt prod) wrap)
private def waitEmission (prod : Bool) : Emission :=
  ⟨waitActor prod, firstWait .eq 0 1 (crossing prod),.noValue⟩

private def waitContinue (prod : Bool) (values : List (Option MemCell)) : FrontCursor :=
  let p := (do let c ← waitCut prod (rankAt prod) wrap; let (g,k) ← c.next; return k.resume g values)
  p.getD (body 2 (rankAt prod)).start

private def atWait (prod : Bool) : Config FrontCursor :=
  {mem := mark (crossing prod), pc := fun a => if a = waitActor prod
    then some (.waiting (waitEmission prod) [] (waitContinue prod)) else none}

/-- A committed S4 one-choice run at each source-emitted wrapped-item wait
cut. The controls start at the returned wait continuation; reaching the cuts
from the very first host instruction remains a separate scheduling property. -/
theorem wrap_run (w : CellWrites) (prod : Bool) :
    emitted prod (rankAt prod) wrap = some (waitEmission prod).event ∧
    ∃ f, Run (hostLaunch .eq w) (atWait prod) [.agent (waitActor prod)] f ∧
      f.history = [.issued (waitActor prod) (waitEmission prod)] ∧
      f.pc (waitActor prod) = some (.ready (waitContinue prod [some (.of .nat (crossing prod))])) := by
  classical
  constructor
  · cases prod
    · exact wrap_waits.2
    · exact wrap_waits.1
  let a := waitActor prod
  let e := waitEmission prod
  let m := (atWait prod).toMachine
  have fire : Fire (hostLaunch .eq w) m e m.mem [] (some (.of .nat (crossing prod))) := by
    exact Fire.wait _ _ _ _ _ _ (by cases prod <;> rfl') (by cases prod <;> rfl')
  have group : FireGroup (hostLaunch .eq w) a m [e] ⟨m.mem,[.issued a e],[]⟩
      [some (.of .nat (crossing prod))] := by
    refine .cons ?_ ?_ ?_ fire (.nil _)
    · intro kind p mode h
      change (kind,p,mode) ∈ [(_,address,_)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h
      rw [h.2.1]
      change AccessibleAt (fun region => region = "signal" || region = "queue") (waitActor prod) address
      cases prod <;> decide
    · intro _ _ _ _; simp [m,atWait,Machine.trace,Occurrence.event?,InFlight,Transfer.pending]
    · simp [m,atWait,PendingFence]
  refine ⟨_,.cons (.fire (k := waitContinue prod) ?_ ?_ group) (.nil _),rfl,?_⟩
  · simp [atWait,e]
  · intro x h; simp only [List.mem_singleton] at h; subst x; rfl
  · exact Function.update_self _ _ _

private def distinct := hostState.putCell ⟨.global 1,"input",33*128+127⟩ (.real 73)

/-- PE1 input word 4,351 differs from its neighboring word. The producer
writes that value to PE0 queue word 255, originally −1. The consumer reads
the same state and writes PE0 output word 4,351, originally zero. -/
theorem wrap_output :
    distinct.cell ⟨.global 1,"input",33*128+126⟩ = .real 29 ∧
    distinct.cell ⟨.global 0,"queue",128+127⟩ = .real (-1) ∧
    distinct.cell ⟨.global 0,"output",33*128+127⟩ = .real 0 ∧
    (runPayload Bool.true 1 wrap distinct).map
      (fun q => q.cell ⟨.global 0,"queue",128+127⟩) = some (.real 73) ∧
    ((runPayload Bool.true 1 wrap distinct).bind (runPayload Bool.false 0 wrap)).map
      (fun f => f.cell ⟨.global 0,"output",33*128+127⟩) = some (.real 73) := by
  refine ⟨by rfl',by rfl',by rfl',?_,?_⟩
  · exact producer_lane 1 wrap distinct ⟨127,by decide⟩
  · exact delivery 1 wrap distinct ⟨127,by decide⟩

#axiomsClean wrap_run
#axiomsClean wrap_output
end
end VeriTile.Bench.T01.Fixed.ItemCursorClient
