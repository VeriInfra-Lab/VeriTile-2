import bench.dist.moe.moe_reduce_rs.Proofs.RepairedProducers
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.MoeReduceRS.CounterRepair
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 20000

private def address (rank : Nat) (region : RegionName) : Addr := ⟨.global rank,region,0⟩
private def issuer (pid : Nat) := Agent.thread ⟨0,[pid]⟩ 0 0

/-- The producer counter and ready words use the host's int32 allocations.
The ring SET uses the peer's int64 NVSHMEM word. -/
private def args (pid : Nat) : LaunchArgs where
  agent := issuer pid
  numRanks := 2
  symmetric := fun region => region == "signal"
  signalRegion := fun p =>
    if p.region = "counter" ∨ p.region = "ready" then some .int32
    else if p.region = "signal" then some (.nvshmem Bool.true) else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

private def locals : BlockState :=
  let s := (default : BlockState).setReg "group_id" .int [] (Tile.scalar 0)
  let s := (s.setReg "num_block_m" .int [] (Tile.scalar 1)).setReg "tiles_n_this_group" .int [] (Tile.scalar 2)
  let s := (s.setReg "segment" .int [] (Tile.scalar 0)).setReg "npid" .int [] (Tile.scalar 6)
  (s.setReg "peer" .int [] (Tile.scalar 1)).writeMemTyped .int "counter" 0 97

private def originalRing : Option Body := do
  let b := ringPublish "signal" "counter"
  let .branch _ yes [] ← b.nodes[2]? | none
  return {b with nodes := yes}

private def rmw (scope : Scope) (order : MemOrder) : Event :=
  .access .update (address 0 "counter") (.atomic scope order)
private def localSet (keep : Bool) : Event :=
  .access .store (address 0 "ready") (.atomic (if keep then .sys else .gpu) .release)
private def remoteSet : Event := .bump ⟨.word (address 1 "signal"), .set, 1, .shmem .release⟩
private def shmemFence : Event := .fence (.shmem .release)

private def inspect (body : Body) (pid old : Nat) : Option (Event × MemCell × Option Event) := do
  let launch := args pid
  let cut ← body.start.prepare launch locals
  let (g,k) ← cut.next
  let .update f := (g.head.emission launch.agent).data | none
  let after ← (k.resume g [some (.of .nat old)]).prepare launch cut.evaluated.state
  return (g.head.event, f (.of .nat old), after.next.map (·.1.head.event))

private def inspectFenceSet (body : Body) (pid old : Nat) :
    Option (Event × MemCell × Option Event × Option Event) := do
  let launch := args pid
  let cut ← body.start.prepare launch locals
  let (g,k) ← cut.next
  let .update f := (g.head.emission launch.agent).data | none
  let after1 ← (k.resume g [some (.of .nat old)]).prepare launch cut.evaluated.state
  let some (g1, k1) := after1.next | return (g.head.event, f (.of .nat old), none, none)
  let after2 ← (k1.resume g1 [none]).prepare launch after1.evaluated.state
  return (g.head.event, f (.of .nat old), some g1.head.event, after2.next.map (·.1.head.event))

/-- On the original ring, the last of six CTAs gets 5 from its *local* release
ADD and issues a separate NVSHMEM SET to rank 1. The preceding CTA gets 4 and
does not issue that SET. These old words are supplied to the source cursor. -/
theorem original_ring_roles :
    originalRing.bind (inspect · 4 4) = some (rmw .sys .release,.of .nat 5,none) ∧
    originalRing.bind (inspect · 5 5) = some (rmw .sys .release,.of .nat 6,some remoteSet) := by
  exact ⟨by rfl',by rfl'⟩

/-- The same missing direct edge applies at the GPU producer and system ring
counters, independently of the later local store or remote SET. -/
theorem release_has_no_direct_edge (scope : Scope) (reach : ShmemReach) (p : Addr)
    (prior : Agent × Event) (last : Agent) : ¬ SyncEdge reach p prior (last,rmw scope .release) := by
  rintro ⟨c,m,n,_,read,pair⟩
  change some (.word (address 0 "counter"), Mode.atomic scope .release) = some (c,n) at read
  cases Option.some.inj read
  cases m <;> simp [Mode.Pairs, MemOrder.acquires] at pair

private def producer (keep : Bool) := (if keep then persistent else ordinary) "counter" "ready"

/-- Either CTA may arrive last in either producer. The ring's final two CTAs
keep their original old-value branches with the repaired RMW, and the last
arriver emits `libshmem_device.fence()` directly before the NVSHMEM SET. -/
theorem repaired_roles (keep swap : Bool) :
    inspect (producer keep) (if swap then 1 else 0) 0 = some (rmw .gpu .acqRel,.of .nat 1,none) ∧
    inspect (producer keep) (if swap then 0 else 1) 1 = some (rmw .gpu .acqRel,.of .nat 2,some (localSet keep)) ∧
    inspectFenceSet (ring "signal" "counter") 4 4 = some (rmw .sys .acqRel,.of .nat 5,none,none) ∧
    inspectFenceSet (ring "signal" "counter") 5 5 = some (rmw .sys .acqRel,.of .nat 6,some shmemFence,some remoteSet) := by
  cases keep <;> cases swap <;> exact ⟨by rfl',by rfl',by rfl',by rfl'⟩


/-- Run two contributors at the elected source boundary. The first RMW reads
the supplied int32 backing word and the last gets the counted result of the
first update. After the typed SET, read back the plain reset from the actual
segment and retain that backing cell for the next invocation. -/
private def round (keep swap : Bool) (backing : MemCell) :
    Option (Nat × Nat × MemCell × Option MemCell × MemCell) := do
  let b := producer keep
  let oldFirst ← (Frontend.SignalRegion.Reading.int32.fromStorage "D4 first counter" backing).toOption
  let (_, nextWord, none) ← inspect b (if swap then 1 else 0) oldFirst | none
  let oldLast ← nextWord.readAs .nat
  let launch := args (if swap then 0 else 1)
  let cut ← b.start.prepare launch locals
  let (g,k) ← cut.next
  let .update f := (g.head.emission launch.agent).data | none
  let counted := f nextWord
  let lastValue ← counted.readAs .nat
  let physical := cut.evaluated.state.writeMemTyped .int "counter" 0 (lastValue : Int)
  let set ← (k.resume g [some nextWord]).prepare launch physical
  let (pub,rest) ← set.next
  let done ← (rest.resume pub [none]).prepare launch set.evaluated.state
  guard done.next.isNone
  return (oldFirst,oldLast,counted,pub.head.store,done.evaluated.state.mem "counter" 0)

private def expectedRound : Nat × Nat × MemCell × Option MemCell × MemCell :=
  (0,1,.of .nat 2,some (.of .nat 1),.of .int 0)

/-- In the two-tile fixture the first call starts at the host's signed zero.
The second starts from the first call's actual reset, with the two CTA roles
reversed. A stale initial count of one cannot follow the non-last first path. -/
theorem reset_across_calls (keep swap : Bool) :
    round keep swap (.of .int 0) = some expectedRound ∧
    ((round keep swap (.of .int 0)).bind fun result => round keep (!swap) result.2.2.2.2)
      = some expectedRound ∧ round keep swap (.of .int 1) = none := by
  cases keep <;> cases swap <;> exact ⟨by rfl', by rfl', by rfl'⟩

/-- Project the complete persistent producer's actual tid and branch after the
tile-end barrier. Used by the public repaired-source probe on two different lanes. -/
def persistentElection (body : Body) (worker : Agent) : Option (Option Event) := do
  let .loop _ _ tile ← body.nodes[1]? | none
  let .site tid ← tile[2]? | none
  let .extra (.tid .x) := tid.call | none
  let suffix := {body with nodes := tile.drop 2}
  let cut ← suffix.start.prepare {args 0 with agent := worker} locals
  return cut.next.map (·.1.head.event)

/-- The source event labels for the adjacent two-CTA release sequence.
The history positions are hypotheses, so this result can also be applied
inside a longer same-rank launch when its observed reads-from chain is known. -/
theorem paired_updates {P} (l : Launch P) (h : History) (payload : Addr)
    (ringPath : Bool) (first last i j : Nat)
    (atFirst : (h[i]? >>= Occurrence.event?) = some (issuer first,rmw (if ringPath then .sys else .gpu) .acqRel))
    (atLast : (h[j]? >>= Occurrence.event?) = some (issuer last,rmw (if ringPath then .sys else .gpu) .acqRel))
    (sequence : ReadsFrom h i j (.word (address 0 "counter"))) : HB l h payload i j := by
  let scope := if ringPath then Scope.sys else Scope.gpu
  apply SyncEdge.hb_of_readsFrom (m := .atomic scope .acqRel) _ atFirst atLast rfl sequence
  refine ⟨_,.atomic scope .acqRel,.atomic scope .acqRel,rfl,rfl,rfl,rfl,?_,?_⟩ <;>
    cases ringPath <;> first | rfl | trivial

private def issued (body : Body) (pid : Nat) : Option Occurrence := do
  let launch := args pid
  let cut ← body.start.prepare launch locals
  let (g,_) ← cut.next
  return .issued launch.agent (g.head.emission launch.agent)

private def history (ringPath keep swap : Bool) : History := Id.run do
  let b := if ringPath then ring "signal" "counter" else producer keep
  return [issued b (if swap then 1 else 0),issued b (if swap then 0 else 1)].reduceOption

/-- In either arrival order the two adjacent source emissions have a signed
HB on the supplied payload address. The history is a projection of source
elections; scheduling whole CTAs and their payload stores remains separate. -/
theorem pair_history {P} (l : Launch P) (payload : Addr) (ringPath keep swap : Bool) :
    HB l (history ringPath keep swap) payload 0 1 := by
  apply paired_updates l _ _ ringPath (if swap then 1 else 0) (if swap then 0 else 1)
  · cases ringPath <;> cases keep <;> cases swap <;> rfl'
  · cases ringPath <;> cases keep <;> cases swap <;> rfl'
  · exact ⟨by decide, by intro k _ a b; omega, by simp [Counter.IsBarrier]⟩

#axiomsClean original_ring_roles
#axiomsClean release_has_no_direct_edge
#axiomsClean repaired_roles
#axiomsClean paired_updates
#axiomsClean pair_history
#axiomsClean reset_across_calls
#print_trust_assumptions pair_history
#print_trust_assumptions reset_across_calls

end
end VeriTile.Bench.MoeReduceRS.CounterRepair
