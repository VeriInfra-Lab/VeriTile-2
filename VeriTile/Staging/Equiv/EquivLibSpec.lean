import VeriTile.Staging.Equiv.EquivSpec
import VeriTile.Staging.Dist.ProtocolSpec

/-! Pipeline (#243) is the remaining unsigned optimization contract.
The signed fusion and tiling results live in VeriTile.Equiv.Fusion,
chunk overlap in VeriTile.Equiv.Chunked and reduction reordering in
VeriTile.Equiv.Reorder. The ring fixture uses ten items over three stages
and rejects stage modulus with a racing execution. -/

namespace VeriTile.Equiv.Optimization
open Triton Dist
noncomputable section

open Dist.Protocol

/-- Sequential source loop: finish each item's owned output tile before the
next item. Only public output cells are compared to the pipelined execution. -/
def sequentialLoop (q : RingQueue) (a : Agent) : Option (List Instr) :=
  if a = q.consumer then some ((List.finRange q.items).flatMap fun i =>
    (List.finRange q.width).map fun k => store (q.address (.output i k)) (q.value i k))
  else none

def ringOutputs (q : RingQueue) (m : Addr → MemCell) (i : Fin q.items) (k : Fin q.width) :
    MemCell := m (q.address (.output i k))

/-- #243. Every positive stage count is permitted. The source front end owes
the `Realizes` link to the concrete ring, including both handshakes. Width
and trip count must be positive so the observation contains a real cell. -/
theorem pipeline (q : RingQueue) (l : Launch P) (s : DistState)
    (items : 0 < q.items) (width : 0 < q.width) (sound : SoundLaunch l)
    (code : Realizes l q.body) (accessible : q.AccessibleIn l.symm)
    (init : q.Initialized s) (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) :
    let sequential := launch l (sequentialLoop q)
    Safe l s ∧ Completes l s ∧ Safe sequential s ∧ Completes sequential s ∧
      DistEquiv l sequential s (ringOutputs q) := by
  sorry

/-- Every premise of the ring statement holds together for ten items, three
stages, one output cell per item and the actual two-agent protocol program. -/
theorem pipelinePremises :
    let q := RingQueue.threeStage
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let s := RingQueue.threeStageInitial
    0 < q.items ∧ 0 < q.width ∧ SoundLaunch l ∧ Realizes l q.body ∧ q.AccessibleIn l.symm ∧
      q.Initialized s ∧ q.WaitsOnReuse ∧ q.UsesEpochBit ∧
      ringOutputs q (q.sequential l.cells s).cell ⟨9, by decide⟩ ⟨0, by decide⟩ = .of .nat 19 := by
  refine ⟨by decide, by decide, launch_sound _ _ ?_ (launch_rosters _ _ ?_), launch_realizes _ _,
    RingQueue.threeStage_accessible _, fun _ => ⟨rfl, rfl⟩, RingQueue.threeStage_reuse,
    RingQueue.threeStage_bits, ?_⟩
  · intro a c active hc
    simp only [RingQueue.body] at active
    split at active <;> rename_i h
    · subst a; cases hc; rfl
    · split at active
      · rename_i he; subst a; cases hc; rfl
      · cases active
  · intro a entry active
    simp only [RingQueue.body] at active
    split at active
    · cases active; rfl
    · split at active
      · cases active; rfl
      · cases active
  · rfl

/-- With stage modulus in place of epoch parity there is a reachable race,
even though all three slots are distinct. The witness comes from a real Run. -/
example :
    let l := launch (Examples.exampleEnv Examples.writes) RingQueue.stageModulus.body
    ∃ sched final, Run l (l.initial RingQueue.threeStageInitial) sched final ∧ DataRace l final.history :=
  @RingQueue.ParityRace.stageModulus_races

end
end VeriTile.Equiv.Optimization
