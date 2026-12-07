import bench.dist.moe.moe_reduce_rs.Proofs.Producer
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! The source branch returns the old counter value, stores the counted one in
the host's int32 ready word, and retires. Explicitly mistyped payloads stay rejected. -/
namespace VeriTile.Tests.D4ReadyStore
open VeriTile.Triton VeriTile.Triton.DSL VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS.Producer
noncomputable section

theorem release_and_readback (persistent swapped : Bool) (l : Launch P) (s : Machine) :
    let pid := if swapped then 0 else 1
    let cell : Addr := ⟨.global 0, "ready", 0⟩
    ∃ e mem, afterReady persistent pid = some (e, .done) ∧
      Fire l s e mem s.pending none ∧ mem.cell cell = .of .nat 1 ∧
      ∀ other, other ≠ cell → mem.cell other = s.mem.cell other := by
  dsimp only
  refine ⟨_, _, after_ready persistent swapped, .store _ _ _ _, ?_, ?_⟩
  · exact l.cells.read_same _ _ _
  · exact fun _ h => l.cells.read_other _ _ _ _ h

/-- A nonzero physical count is cleared with the signed storage tag after publication.
The next counter word retains its different, nonzero sentinel. -/
theorem reset_backing (persistent swapped : Bool) :
    resetWords persistent (if swapped then 0 else 1) 97 19 = some (0,19) :=
  reset_words persistent swapped

private def arg (typed : Bool) : LaunchArgs :=
  { agent := .cta ⟨0,[0]⟩, numRanks := 1, symmetric := fun _ => Bool.false,
    signalRegion := fun p => if typed && p.region == "ready" then some .int32 else none,
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

private def arg64 (typed : Bool) : LaunchArgs :=
  { agent := .cta ⟨0,[0]⟩, numRanks := 1, symmetric := fun _ => Bool.false,
    signalRegion := fun p => if typed && p.region == "ready" then some .int64 else none,
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

private def unsignedStore (ready : RegionName) : Body := triton {
  tl.region ready = tl.int32
  st(ready, $((1 : Nat)), scope="gpu", semantic="release")
}
private def floatStore (ready : RegionName) : Body := triton {
  tl.region ready = tl.int32
  st(ready, 1.0, semantic="release", scope="gpu")
}

private def fp32RegionStore (ready : RegionName) : Body := triton {
  tl.region ready = tl.float32
  st(ready, 1, scope="gpu", semantic="release")
}

private def largestInt32Store (ready : RegionName) : Body := triton {
  tl.region ready = tl.int32
  st(ready, 2147483647, scope="gpu", semantic="release")
}

private def oversizedStore (ready : RegionName) : Body := triton {
  tl.region ready = tl.int32
  st(ready, 2147483648, scope="gpu", semantic="release")
}

private def int64OneStore (ready : RegionName) : Body := triton {
  tl.region ready = tl.int64
  st(ready, 1, scope="sys", semantic="release")
}

private def largestInt64Store (ready : RegionName) : Body := triton {
  tl.region ready = tl.int64
  st(ready, 9223372036854775807, scope="sys", semantic="release")
}

private def oversizedInt64Store (ready : RegionName) : Body := triton {
  tl.region ready = tl.int64
  st(ready, 9223372036854775808, scope="sys", semantic="release")
}

private def firstStore (b : Body) (typed : Bool) : Option MemCell := do
  let cut ← b.start.prepare (arg typed) default
  let (g, _) ← cut.next
  g.head.store

private def firstStore64 (b : Body) (typed : Bool) : Option MemCell := do
  let cut ← b.start.prepare (arg64 typed) default
  let (g, _) ← cut.next
  g.head.store

/-- Each source value is observed before projection. The same signed call with
the int32 layout cannot prepare its site, and the storage checker explains why. -/
theorem mistyped_rejected :
    let wrong := "typed flag store: expected a signed flag cell"
    firstStore (unsignedStore "ready") Bool.false = some (.of .nat 1) ∧
    firstStore (unsignedStore "ready") Bool.true = none ∧
    Frontend.SignalRegion.Reading.fromStorage .int32 "typed flag store" (.of .nat 1) = .error wrong ∧
    (firstStore (floatStore "ready") Bool.false).map Sigma.fst = some .real ∧
    firstStore (floatStore "ready") Bool.true = none ∧
    (firstStore (floatStore "ready") Bool.false).map
      (Frontend.SignalRegion.Reading.fromStorage .int32 "typed flag store") = some (.error wrong) := by
  exact ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

/-- A bare integer stored through a float32 pointer keeps its real tag. Projecting
the same store through the signed int32 signal layout refuses that payload. -/
theorem float_region_guard :
    (firstStore (fp32RegionStore "ready") Bool.false).map Sigma.fst = some .real ∧
    firstStore (fp32RegionStore "ready") Bool.true = none := ⟨by rfl', by rfl'⟩

/-- The greatest signed int32 is accepted. The next integer retains its real
tag on the plain path and is refused by the signed signal projection. -/
theorem literal_range_guard :
    firstStore (largestInt32Store "ready") Bool.true = some (.of .nat 2147483647) ∧
    (firstStore (oversizedStore "ready") Bool.false).map Sigma.fst = some .real ∧
    firstStore (oversizedStore "ready") Bool.true = none := ⟨by rfl', by rfl', by rfl'⟩

/-- Signed `int64` flag stores (`D5:617`, `NVSHMEM_SIGNAL_DTYPE`) accept bare
integer literals below `2^63` and reject oversized literals at `2^63`. -/
theorem int64_literal_range_guard :
    firstStore64 (int64OneStore "ready") Bool.true = some (.of .nat 1) ∧
    firstStore64 (largestInt64Store "ready") Bool.true = some (.of .nat 9223372036854775807) ∧
    (firstStore64 (oversizedInt64Store "ready") Bool.false).map Sigma.fst = some .real ∧
    firstStore64 (oversizedInt64Store "ready") Bool.true = none :=
  ⟨by rfl', by rfl', by rfl', by rfl'⟩

#axiomsClean float_region_guard
#axiomsClean literal_range_guard
#axiomsClean int64_literal_range_guard
#print_trust_assumptions float_region_guard
#print_trust_assumptions literal_range_guard
#print_trust_assumptions int64_literal_range_guard
#axiomsClean release_and_readback
#axiomsClean reset_backing
#axiomsClean mistyped_rejected
#print_trust_assumptions release_and_readback
#print_trust_assumptions reset_backing
#print_trust_assumptions mistyped_rejected
end
end VeriTile.Tests.D4ReadyStore
