import bench.dist.tutorials.T03.Proofs.Waiting

namespace VeriTile.Bench.T03.WaitingCta
open VeriTile VeriTile.Triton VeriTile.Dist Frontend.TritonDist Frontend.RegionHandoff
open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 1400000

def cta := Waiting.cta 0
def parent := Agent.cta cta
def lane (i : Nat) := Waiting.laneActor 0 i
def flag (i : Nat) : Addr := ⟨.global 0,"flag",i⟩
def poll (i : Nat) := Event.wait (.word (flag i)) .eq 11 (.shmem .acquire)

def parentArgs (r : Fin 4) : LaunchArgs :=
  { (typedArgs r r) with
    threadCount := 128
    wholeCta := Bool.true
    handoffWords := some ⟨perCta,perCta_separated⟩ }
def parentEvents (r : Fin 4) :=
  let state := (typedState r).setReg "rank" .int [] (Tile.scalar (r.val : Int))
  collectEvents (parentArgs r) (SourceCases.all_gather_push_1d_kernel "buf" "flag" 4).start state 12

/-- Each rank's K3 self CTA enters once and waits for all 128 participants at the
same private exit word; this is the A14 region surrounding the source peer waits. -/
theorem source_parent (r : Fin 4) :
    parentEvents r = some [ctaEntry perCta (Waiting.cta r), ctaExit perCta (Waiting.cta r) 1 128] := by
  fin_cases r <;> rfl'

def laneEvents (i : Nat) : List Event :=
  [threadEntry perCta cta 1] ++ (if 0 < i ∧ i < 4 then [poll i] else []) ++ [threadExit perCta cta]

/-- Every physical thread in PE0/PID0 is accounted for; exactly the nonself
peer lanes 1, 2 and 3 wait for a global flag before contributing their exit. -/
theorem source_lanes (i : Fin 128) :
    Waiting.stream 0 i = some ((laneEvents i).map fun e => SiteEvent.mk e none) := by
  have low (j : Fin 4) : Waiting.stream 0 j.val = some ((laneEvents j.val).map fun e => SiteEvent.mk e none) := by
    rw [Waiting.peer_lanes]; fin_cases j <;> rfl
  by_cases lt : i.val < 4
  · exact low ⟨i.val,lt⟩
  · let k : Fin 124 := ⟨i.val-4, by omega⟩
    have eq : i.val = 4+k.val := by dsimp [k]; omega
    rw [eq,Waiting.remaining_lanes]
    simp [laneEvents,cta]

#axiomsClean source_parent
#axiomsClean source_lanes
end
end VeriTile.Bench.T03.WaitingCta
