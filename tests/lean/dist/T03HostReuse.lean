import bench.dist.tutorials.T03.Proofs.HostRaceReuse
import bench.dist.tutorials.T03.Proofs.Waiting

/-! #1433. Two PEs on two nodes. Calls 0 and 2 use the same remote
destination. Check the signature-wrapped sender at its source PID, then
the distinct logical CTAs in the overlapped launch. This test excludes
a race-free completion. It does not construct a completed schedule. -/
namespace VeriTile.Tests.T03HostReuse
open VeriTile VeriTile.Bench.T03 VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open private typedArgs typedState collectEvents from bench.dist.tutorials.T03.Kernels
open RoundOrder RoundOrder.Grid
noncomputable section

def peer : Pair 2 1 := ⟨((0,0),(1,0)),by decide⟩
def first : Fin 3 := 0
def third : Fin 3 := 2
def roster (k4 : Bool) := if k4 then 1024 else 128

private def source (k4 : Bool) (q : Fin 3) :=
  let args := { (typedArgs 0 1) with
    numRanks := 2
    threadCount := roster k4
    signalRegion := fun p => if p.region = bankName Bool.true (count q) ∧ p.offset < 2
      then some (.nvshmem Bool.true) else none }
  let st := (((typedState 1).setReg "rank" .int [] (Tile.scalar (0:Int))).setReg
    "signal_value" .int [] (Tile.scalar (count q:Int))).setReg
    "bytes_per_rank" .int [] (Tile.scalar 4)
  let buf := bankName Bool.false (11+q.val)
  let flag := bankName Bool.true (count q)
  let kernel := if k4 then SourceCases.all_gather_push_2d_kernel buf flag 2 2
    else SourceCases.all_gather_push_1d_kernel buf flag 2
  collectEvents args kernel.start st 4

set_option maxRecDepth 24000 in
set_option maxHeartbeats 1500000 in
theorem source_packets (k4 : Bool) :
    source k4 first = some [.initiate (packet k4 4 first peer)] ∧
    source k4 third = some [.initiate (packet k4 4 third peer)] := by
  cases k4 <;> exact ⟨by rfl', by rfl'⟩

theorem sender_script (k4 : Bool) (q : Fin 3) :
    ∃ xs, script 2 1 3 k4 4 (roster k4) (sender k4 q peer) = some xs ∧
      .initiate (packet k4 4 q peer) ∈ xs.map Emission.event := by
  refine ⟨_,script_actor k4 4 (Role.put (threads:=roster k4) q peer),?_⟩
  simp [emits]

theorem geometry (k4 : Bool) :
    2*1 ≤ roster k4 ∧ issuer k4 peer ≠ dst peer ∧
    sender k4 first peer = .cta ⟨0,[1]⟩ ∧ sender k4 third peer = .cta ⟨0,[5]⟩ ∧
    (packet k4 4 first peer).dst = [⟨.global 1,"buf1",0⟩,⟨.global 1,"buf1",1⟩,
        ⟨.global 1,"buf1",2⟩,⟨.global 1,"buf1",3⟩] ∧
    (packet k4 4 third peer).dst = (packet k4 4 first peer).dst ∧
    word first peer = ⟨.global 1,"flag0",0⟩ ∧ word third peer = word first peer ∧
    count first = 12 ∧ count third = 14 := by
  cases k4 <;> decide

theorem no_race_free_completion (k4 : Bool) (w : CellWrites) (m : DistState) :
    ¬ Completes (launch 2 1 3 k4 4 (roster k4) .ownRank w) m :=
  reuse_not_completes (by decide) (by decide) peer (geometry k4).2.1

#axiomsClean source_packets
#print_trust_assumptions source_packets
#axiomsClean sender_script
#print_trust_assumptions sender_script
#axiomsClean geometry
#print_trust_assumptions geometry
#axiomsClean no_race_free_completion
#print_trust_assumptions no_race_free_completion
end
end VeriTile.Tests.T03HostReuse
