import bench.dist.tutorials.T02.Proofs.Launch

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist VeriTile.Triton
open VeriTile.Dist.Frontend.TritonDist

/-- The preset strings are the five launch parameters in the transcribed
signature. FP16 has two bytes per physical payload cell, the signal is one
eight-byte word, and both contiguous allocations are symmetric. -/
def sourceArgs (n r p width : Nat) : LaunchArgs where
  agent := .cta ⟨r, [p]⟩
  numRanks := n
  signalRegion := fun p => if p.region == "ready" then some (.nvshmem Bool.true) else none
  symmetric s := s == "payload" || s == "ready"
  wholeCta := Bool.true
  collectiveReady := fun _ => Bool.true
  order := fun _ _ => Equiv.refl _
  waitReading := .eq
  byteRange := fun _ addr extra bytes => do
    guard extra.isNone
    if addr.region == "payload" then
      guard (bytes % 2 == 0 && addr.offset + bytes/2 ≤ n*width)
      return (List.range (bytes/2)).map (fun i => {addr with offset := addr.offset+i})
    else
      guard (addr.region == "ready" && bytes == 8 && addr.offset < n)
      return [addr]

def scalarArg (s : BlockState) (name : RegName) (value : Nat) : BlockState :=
  s.setReg name .int [] (Tile.scalar (value : Int))
def sourceState (n r p width : Nat) : BlockState :=
  let s := { (default : BlockState) with pids := fun _ => p }
  scalarArg (scalarArg (scalarArg (scalarArg (scalarArg s "local_rank" r)
    "world_size" n) "elem_per_rank" width) "size_per_elem" 2) "signal_target" 1

noncomputable def firstCut (n r p width bound : Nat) : Option (Option Event) := do
  let body := nvshmem_device_producer_all_gather_2d_put_block_kernel "payload" "ready" bound
  let cut ← body.start.prepare (sourceArgs n r p width) (sourceState n r p width)
  return cut.next.map (fun pair => pair.1.head.event)

set_option maxRecDepth 10000 in
theorem twoRankSource : firstCut 2 0 0 2 1 = some (some (.initiate (transfer 0 1 2))) ∧
    firstCut 2 1 0 2 1 = some (some (.initiate (transfer 1 0 2))) ∧
    firstCut 2 0 1 2 1 = some none ∧
    firstCut 2 0 1 2 2 = some (some (.initiate (transfer 0 0 2))) :=
  ⟨by rfl', by rfl', by rfl', by rfl'⟩

#axiomsClean twoRankSource
end VeriTile.Bench.T02.RouteB
