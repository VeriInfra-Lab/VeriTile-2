import bench.dist.tutorials.T03.Proofs.Relay

namespace VeriTile.Tests.T03Relay
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T03 Relay

private def inputs (r : Fin 4) (i : Fin 2) : Byte :=
  if r = 2 then if i = 0 then 249 else 42 else 5

private theorem owner_bytes : Inputs inputs memory := by
  intro r i; fin_cases r <;> fin_cases i <;> rfl

/-- The two positions read from PE1 after its incoming transfer are the S7
rows owned by PE2. The preceding branch waits and the physical engine's
source ticket are checked in precisely this run. -/
theorem third_pe_readback :
    Inputs inputs memory ∧
    ∃ f, Run native (native.initial memory) nativeSchedule f ∧
      f.history[4]? = some (.issued forwarding (emission acquiring (waitAt 0))) ∧
      f.history[8]? = some (.issued forwarding (emission forwarding barrier)) ∧
      f.history[11]? = some (.delivered forwarding (put 0 1 Bool.false) 10) ∧
      f.mem.cell (flag 1) = .of .nat 11 ∧
      ∀ i : Fin 2, ((f.mem.cell (byteAt 1 (4+i))).readAs .int).map (fun z => (z : ℝ)) =
        some (allGather (tensor inputs) 1 (finProdFinEquiv ((2 : Fin 4),i),())) := by
  obtain ⟨f,run,_,eq,_,ge,_,delivered,signal,first,last⟩ := native_relay
  refine ⟨owner_bytes,f,run,eq,ge,delivered,signal,?_⟩
  intro i; rw [allGather_apply]; fin_cases i
  · change ((f.mem.cell (byteAt 1 4)).readAs .int).map _ = _
    rw [first]; rfl
  · change ((f.mem.cell (byteAt 1 5)).readAs .int).map _ = _
    rw [last]; rfl

theorem delayed_blocks :
    ∃ s, Run native (native.initial memory) [.agent incoming,.agent incoming,.agent forwarding] s ∧
      InFlight s.trace (byteAt 0 4) ∧ s.mem.cell (byteAt 0 4) = .of .int 5 ∧
      (s.mem.cell (flag 0)).readAs .nat = some 0 ∧ ¬ ∃ u, step native s (.agent forwarding) u :=
  before_incoming_delivery

#axiomsClean third_pe_readback
#axiomsClean delayed_blocks
#print_trust_assumptions third_pe_readback
end VeriTile.Tests.T03Relay
