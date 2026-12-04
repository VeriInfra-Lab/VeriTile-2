import bench.dist.tutorials.T06.TransferHandoff
import tests.lean.dist.HostBarrier

/-! T06:366 → 376 → 398, two nodes with two ranks apiece and one BF16
element per shard. The b′ barrier counts unsignalled puts in the joined
stream prefixes. The source interpretation requires a constructed context,
a fresh barrier round, one K12 CTA per rank, one call on every world rank,
and B3(b) for each checked stream join. The single-invocation launch starts
the abstract counters at zero. Its S4 proofs quantify over that launch. -/
namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.HostBarrier
open VeriTile.Dist.Frontend.TritonDist.Shmem (TeamRound)
open VeriTile.Bench.T06.TransferHandoff
open private args set from bench.dist.tutorials.T06.TransferHandoff

def issuer (r : Rank) : Agent := .cta ⟨r,[0]⟩
/-- Barrier bookkeeping uses the first PID outside the 16-CTA K14 grid.
The source K12 and bound one-tile K13 use PID 0. -/
def proxy (r : Rank) : Agent := .cta ⟨r,[16]⟩

theorem final_cta_distinct (r : Rank) (pid : Fin 16) : proxy r ≠ .cta ⟨r,[pid.val]⟩ := by
  intro same
  have eq := congrArg (fun a => (a.cta?.map (·.pid))) same
  change some [16] = some [pid.val] at eq
  have v : 16 = pid.val := (List.cons.inj (Option.some.inj eq)).1
  omega
def transfer (r : Rank) := Tests.T06Put.k12 r 4 2 0 1

/-- Bind the K12 ABI and ask its quoted public cursor for the emitted event. -/
noncomputable def sourceEvent (r : Rank) : Option (Option Event) := do
  let body := kernel_inter_node_p2p_for_same_local_rank "rs_per_node" "p2p"
  let initial := set (set (set (set default "offset" 0) "local_world_size" 2) "M_per_rank" 1) "N" 1
  let cut ← body.start.prepare {args 4 with agent := issuer r} initial
  return cut.next.map (fun pair => pair.1.head.event)

set_option maxRecDepth 16000 in
theorem source_issues (r : Fin 4) : sourceEvent r = some (some (.initiate (transfer r))) := by
  fin_cases r <;> rfl'

-- Use the host-barrier module's pinned two-node stream timeline, once at
-- each of the four ranks. Its smaller two-PE test roster is not reused.
open VeriTile.Tests.HostBarrier
open private act trace unjoined stream from tests.lean.dist.HostBarrier

def issued : Issued := fun x =>
  if x.site = "T06:366" then [(issuer x.issuer.rankOf, 1)] else []

private def barrierAt (r : Rank) (h : List VeriTile.Dist.StreamJoinOrder.HostStep) (pos : Nat) : VeriTile.Dist.HostBarrier.Call :=
  ⟨r, stream r 0, "T06:398", h, pos, proxy r⟩
def round : TeamRound := ⟨0, 1⟩

def call (joined : Bool) (r : Rank) : VeriTile.Dist.HostBarrier.Call :=
  if joined then barrierAt r (trace r) 15 else barrierAt r (unjoined r) 14
def ranks : List Rank := [0,1,2,3]
def world (joined : Bool) := ranks.map (call joined)
def waitFor (r : Rank) : Event := .wait (.delivered (issuer r)) .ge 1 (.shmem .acquire)
def arrive : Event := .bump ⟨.rendezvous 1,.add,1,.shmem .release⟩
def waitAll : Event := .wait (.rendezvous 1) .ge 4 (.shmem .acquire)
def plan (joined : Bool) (r : Rank) := (call joined r).plan (world joined) issued round

theorem plans (r : Fin 4) :
    plan Bool.true r = ranks.map waitFor ++ [arrive, waitAll] ∧
    plan Bool.false r = [arrive, waitAll] := by fin_cases r <;> decide

/-- All four ranks take part once. Each issuing CTA contributes its one
unsignalled transfer to the prefix at its home rank. -/
theorem roster (r : Fin 4) : (world Bool.true).map (·.rank) = ranks ∧
    (call Bool.true r).issuers issued = [issuer r] ∧ (call Bool.true r).count issued (issuer r) = 1 ∧
    (call Bool.false r).count issued (issuer r) = 0 := by fin_cases r <;> decide

theorem admitted (r : Fin 4)
    (joins : ∀ k ∈ world Bool.true, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call Bool.true r).TeamAdmitted (world Bool.true) issued := by
  have localCall (q : Fin 4) : (call Bool.true q).Admitted issued := by
    have mem : call Bool.true q ∈ world Bool.true := by fin_cases q <;> simp [world, ranks]
    refine ⟨rfl, ⟨[16],rfl⟩, ⟨act q "T06:398", ?_⟩, joins _ mem, ?_, ?_⟩
    all_goals fin_cases q <;> decide
  refine ⟨?_,by decide,?_⟩
  · fin_cases r <;> simp [world,ranks]
  · intro k hk
    simp only [world,ranks,List.map_cons,List.map_nil,List.mem_cons,List.not_mem_nil,or_false] at hk
    rcases hk with rfl | rfl | rfl | rfl
    exacts [localCall 0,localCall 1,localCall 2,localCall 3]

#axiomsClean final_cta_distinct
#axiomsClean source_issues
#axiomsClean roster
#axiomsClean plans
#axiomsClean admitted
end VeriTile.Bench.T06.WorldBarrier
