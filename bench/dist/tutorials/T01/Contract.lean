import bench.dist.tutorials.T01.Kernels
import VeriTile.Dist.Exec

/-! Host launch from the fixed T01 listing, with its FP32 data regions and signed
64-bit signal allocation. One rank produces into the next rank's queue. -/
namespace VeriTile.Bench.T01.Fixed
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

def inputItems := 2025
def slots := 32
def tileWidth := 128
def producers := 16
def consumers := 4

def slot (i : Nat) := i % slots
def generation (i : Nat) := i / slots
def emptyWord (i : Nat) := 2 * generation i
def fullWord (i : Nat) := emptyWord i + 1

def launchArgs (reading : DL.WaitReading) (ranks rank pid : Nat) : LaunchArgs where
  agent := .cta ⟨rank, [pid]⟩
  numRanks := ranks
  symmetric := fun region => region = "signal" || region = "queue"
  signalRegion := fun p => if p.region == "signal" then some .int64 else none
  waitReading := reading
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true

def body (ranks rank : Nat) : Body :=
  producer_consumer_kernel_fixed rank ranks slots tileWidth producers consumers "input" "output" "queue" "signal"

def entryState (pid : Nat) : BlockState :=
  { (default : BlockState) with pids := fun _ => pid }.setReg
    "num_inputs" .int [] ⟨fun _ => Int.ofNat inputItems⟩

noncomputable def firstEvent (reading : DL.WaitReading) (ranks rank pid : Nat) : Option Event := do
  let cut ← (body ranks rank).start.prepare (launchArgs reading ranks rank pid) (entryState pid)
  return (← cut.next).1.head.event

/-- The previous rank is the source of the physical output on this rank, as in
the host's all-gather golden. Each cell refers to the same scalar in the two tiles. -/
def OutputMatches (ranks : Nat) (initial final : DistState) : Prop :=
  ∀ r : Fin ranks, ∀ i : Fin inputItems, ∀ k : Fin tileWidth,
    final.cell ⟨.global r.val, "output", i.val * tileWidth + k.val⟩ =
      initial.cell ⟨.global ((r.val + ranks - 1) % ranks), "input", i.val * tileWidth + k.val⟩

end VeriTile.Bench.T01.Fixed
