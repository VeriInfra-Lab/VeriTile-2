import bench.dist.tutorials.T01.Proofs.Signal

/-! Project the fixed source loop on its CTA barriers through the first reuse of queue slot zero. -/

namespace VeriTile.Bench.T01.Fixed.AppendixRounds
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
private abbrev PC := VeriTile.Dist.Frontend.TritonDist.Cursor

private def loopWork : List Work → Option (List Stmt × List Node)
  | [] => none
  | .iterations bindings nodes :: _ => some (bindings,nodes)
  | _ :: rest => loopWork rest

private def signedIndex : Stmt → Option Int
  | .assign .int [] "i" (.constInt i) => some i
  | _ => none

private def barrier (nodes : List Node) : Option CallSite := do
  let sites ← nodes.mapM fun n => match n with
    | .code _ => some []
    | .site s => match s.call with
      | .extra .barrier => some [s]
      | .dl (.wait ..) | .dl (.consumeToken ..) | .dl (.symmAt ..)
      | .dl (.notify _ _ _ .intraNode .set) | .shmem .fence | .extra .membar => some []
      | _ => none
    | _ => none
  let [site] := sites.flatten | none
  return site

private noncomputable def isolated (args : LaunchArgs) (k : PC) (s : BlockState) (site : CallSite) :
    Option (Event × Event × PC) := do
  let start := {k with work := [.code [.site site]]}
  let a ← start.prepare args s
  let (g,u) ← a.next
  guard g.tail.isEmpty
  let b ← (u.resume g [none]).prepare args a.evaluated.state
  let (h,v) ← b.next
  guard h.tail.isEmpty
  return (g.head.event,h.head.event,v.resume h [none])

/-- The signed loop index and the two events emitted at its source barrier. -/
structure Visit where
  item : Int
  arrive : Event
  waitFor : Event
  deriving DecidableEq

private noncomputable def barriers (args : LaunchArgs) (site : CallSite) (s : BlockState) :
    List Int → PC → Option (List Visit)
  | [], _ => some []
  | i :: rest, pc => do
    let (a,b,next) ← isolated args pc s site
    return ⟨i,a,b⟩ :: (← barriers args site s rest next)

/-- Source-derived projection onto one CTA's phase counter. It starts at the actual prepared
first word wait, reads the pending source loop bindings, requires exactly one barrier in
the loop's flat body, and runs that source barrier through prepare/resume twice per item.
The projection omits payload statements, fences and word operations. It preserves the CTA
phase across all visited items, including work for other signal slots. -/
noncomputable def sourceVisits (reading : DL.WaitReading) (rank pid : Nat) (extra : Nat) : Option (List Visit) := do
  let args := launchArgs reading 2 rank pid
  let c ← (body 2 rank).start.prepare args (entryState pid)
  let (firstGroup,k) ← c.next
  guard firstGroup.tail.isEmpty
  let .wait (.word _) _ _ (.atomic .sys .acquire) := firstGroup.head.event | none
  let first ← (c.evaluated.state.regs .int [] "i").map (·.data PUnit.unit)
  let (bindings,nodes) ← loopWork k.work
  guard (extra ≤ bindings.length)
  let items ← (bindings.take extra).mapM signedIndex
  barriers args (← barrier nodes) c.evaluated.state (first :: items) k

/-- One phase arrival and its corresponding CTA wait at a source item. -/
def phaseVisit (cta : Cta) (item : Int) (phase : Nat) : Visit :=
  ⟨item,.bump ⟨.phase cta 0,.add,1,.atomic .cta .release⟩,
    .wait (.phase cta 0) .ge phase (.atomic .cta .acquire)⟩

set_option maxRecDepth 75000 in
set_option maxHeartbeats 2000000 in
/-- PE0 producer CTA0 visits one other item before reusing physical slot zero. -/
theorem producer_reuse (reading : DL.WaitReading) :
    let cta : Cta := ⟨0, [0]⟩
    sourceVisits reading 0 0 2 = some [phaseVisit cta 0 1,
      phaseVisit cta 16 2, phaseVisit cta 32 3] := by cases reading <;> rfl'

set_option maxRecDepth 75000 in
set_option maxHeartbeats 2000000 in
/-- PE1 consumer CTA16 visits seven other items before reusing physical slot zero. -/
theorem consumer_reuse (reading : DL.WaitReading) :
    let cta : Cta := ⟨1, [16]⟩
    sourceVisits reading 1 16 8 = some [phaseVisit cta 0 1,
      phaseVisit cta 4 2, phaseVisit cta 8 3, phaseVisit cta 12 4,
      phaseVisit cta 16 5, phaseVisit cta 20 6, phaseVisit cta 24 7,
      phaseVisit cta 28 8, phaseVisit cta 32 9] := by cases reading <;> rfl'

#axiomsClean producer_reuse
#axiomsClean consumer_reuse

end VeriTile.Bench.T01.Fixed.AppendixRounds
