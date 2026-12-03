import bench.dist.tutorials.T01.Proofs.Signal
import tests.lean.dist.ScopeCheckTutorial01

/-! Compare the fixed T01 source with the hand-modelled Appendix A scope trace. -/
namespace VeriTile.Bench.T01.Fixed.AppendixScope
open VeriTile.Dist VeriTile.Dist.Frontend.TritonDist VeriTile.Tests

private def appendixCmp : DL.WaitReading → Cmp
  | .eq => .eq
  | .ge => .ge

/-- Keep the hand trace's synchronization events for one actor. Payload accesses
are separate from the scope checks in #59. -/
def appendixSync (reading : DL.WaitReading) (actor : Agent) : Trace :=
  (ScopeCheckTutorial01.variant .sys .sys (ScopeCheckTutorial01.original (appendixCmp reading))).filter fun item =>
    decide (item.1 = actor) && (match item.2 with | .access .. => Bool.false | _ => Bool.true)

/-- At two ranks with the host CTA, slot and input counts, each initial issued
wait agrees with the corresponding
actor in the Appendix A trace, including the address, scope and threshold. -/
theorem appendix_waits_at_host (reading : DL.WaitReading) :
    firstEvent reading 2 0 0 = (appendixSync reading Tutorial01.producer).head?.map (·.2) ∧
    firstEvent reading 2 1 16 = (appendixSync reading Tutorial01.consumer).head?.map (·.2) := by
  obtain ⟨p, c⟩ := same_word_at_source reading
  rw [p, c]
  cases reading <;> exact ⟨rfl, rfl⟩
#axiomsClean appendix_waits_at_host

/-- Scope-relevant observations. The structural comparison forgets dynamic
addresses, thresholds and computed payloads. -/
inductive SyncKind
  | wordWait (mode : Mode)
  | phaseArrival (mode : Mode)
  | phaseWait (mode : Mode)
  | fence (mode : Mode)
  | wordSet (mode : Mode)
  deriving DecidableEq

private def siteKinds (s : CallSite) : Option (List SyncKind) :=
  match s.call with
  | .dl (.wait _ _ _ scope order) => some [.wordWait (.atomic scope order)]
  | .extra .barrier => some [.phaseArrival (.atomic .cta .release), .phaseWait (.atomic .cta .acquire)]
  | .shmem .fence => some [.fence (.shmem .release)]
  | .extra .membar => some [.fence .plain]
  | .dl (.notify _ _ _ .intraNode .set) => some [.wordSet (.atomic .sys .release)]
  | .dl (.consumeToken ..) | .dl (.symmAt ..) => some []
  | _ => none

/-- Each source loop contributes one ordered sequence of synchronization sites.
Only plain code and the recognized sites are admitted in a loop. The bound
limits traversal of the outer syntax. Exhausting it rejects the projection. -/
def loopSites : Nat → List Node → Option (List (List SyncKind))
  | _, [] => some []
  | 0, _ :: _ => none
  | n+1, node :: rest => do
    let tail ← loopSites n rest
    match node with
    | .branch _ yes no => return (← loopSites n yes) ++ (← loopSites n no) ++ tail
    | .loop _ _ nodes =>
      let observations ← nodes.mapM fun
        | .site site => siteKinds site
        | .code _ => some []
        | _ => none
      return observations.flatten :: tail
    | .code _ => return tail
    | _ => none

private def modelKinds (t : Trace) : List SyncKind := t.filterMap fun (_,e) =>
  match e with
  | .wait (.word _) _ _ m => some (.wordWait m)
  | .bump ⟨.phase .., .add, _, m⟩ => some (.phaseArrival m)
  | .wait (.phase ..) _ _ m => some (.phaseWait m)
  | .fence m => some (.fence m)
  | .bump ⟨.word _, .set, _, m⟩ => some (.wordSet m)
  | _ => none

def roundKinds (source : List Emission) := modelKinds
  (ScopeCheckTutorial01.variant .sys .sys (source.map fun e => (e.actor,e.event)))

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1000000 in
/-- For both complete source branches, compare every sync site, in source
order, with one round from the hand variant. Each word wait contributes its
source scope and order. The other synchronization modes come from siteKinds.
This structural theorem exercises
the weak W2 fence representation. It makes no execution or data-flow claim. -/
theorem appendix_loop_sync_kinds (ranks rank : Nat) (reading : Cmp) (q : Nat) :
    loopSites 30 (body ranks rank).nodes =
      some [roundKinds (Tutorial01.produce reading (fun _ => 0) q),
       roundKinds (Tutorial01.consume reading q)] := by rfl'
#axiomsClean appendix_loop_sync_kinds

end VeriTile.Bench.T01.Fixed.AppendixScope
