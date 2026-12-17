import tests.lean.dist.D3SplitRange
import tests.lean.dist.D3LoweredSim

/-! #1792. Test the signed rows' own non-vacuity instance, then give
the same traffic sufficient physical storage on each host route. -/

namespace VeriTile.Tests.Dist.D3SplitRangeClient
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode
open ForwardingModel RepairedSourceLaunch RepairedLoweredSim SplitRange
open D3WholeLaunch (sampleParams sampleHostLaunch dirtySampleInit dirtySampleInit_valid)
open D3LoweredSim (callerSampleInit callerSampleInit_valid callerSampleInit_prefix)

/-- The four receive totals are 4, 4, 7, 3 tokens, each of length 2. -/
def sizes (d : Fin 4) : Nat := if d = 2 then 14 else if d = 3 then 6 else 8

/-- At the original model witness, rank 0 sends [1,2,1,2]. Each relay
fits, but the last send begins at the end of the four-token send slice.
This concerns buffer capacity only. The signed model rows omit P11. -/
theorem model_witness_exceeds_send :
    TokenBounds sampleParams ∧
    sampleParams.sendOffset 0 3 = 4 ∧ sampleParams.count 0 3 = 2 ∧
    ¬ Buffers sampleParams 56 sizes := by
  obtain ⟨_,bounds,iff⟩ := scan_ranges sampleHostLaunch dirtySampleInit_valid sizes
  refine ⟨bounds,rfl,rfl,fun h => ?_⟩
  exact (by decide : ¬ (sampleParams.sendOffset 0 3 + sampleParams.count 0 3 ≤
    sampleParams.maxNumToken)) ((iff.mp h).1 0)

def sized : Params := { sampleParams with maxNumToken := 6 }

private theorem enough : TotalsFit sized sizes := by
  constructor
  · intro s
    fin_cases s <;> decide
  · intro d
    fin_cases d <;> decide

private theorem host : D3HostLaunch2x2 sized 40 8 84 :=
  D3HostLaunch2x2.canonical sized (by decide) (by
    intro s n
    exact le_trans (sampleHostLaunch.fitsRelay s n) (by decide : sampleParams.maxNumToken ≤ 6))
    (by decide)

private theorem caller : D3HostLaunch2x2Caller sized 40 8 84 :=
  ⟨host.host.posTokenLen,host.host.splitMetaBound,host.host.signalBufBound,
    host.host.dataMetaBound,host.host.offsetsFitI32,host.fitsRelay⟩

/-- Both paths use exactly the same signed sample counts. One send
ends on the boundary. Rank 1's forward slot is 2, with a nonzero
per-node offset of 3. Its payload occupies elements [66,68). -/
theorem both_routes :
    Metadata sized dirtySampleInit buildMetaState ∧
    Metadata sized callerSampleInit callerBuildMetaState ∧
    TokenBounds sized ∧ Buffers sized 84 sizes ∧
    sized.sendOffset 0 3 + sized.count 0 3 = sized.maxNumToken ∧
    forwardSlot 1 = 2 ∧ sized.perNodeOffset 1 3 = 3 ∧
    3 * (sized.maxNumToken * sized.H) +
      (forwardSlot 1 * sized.maxNumToken + sized.perNodeOffset 1 3) * sized.H = 66 ∧
    sized.count 1 3 * sized.H = 2 ∧ Inside 60 72 84 66 2 ∧
    66 + 1 < 72 ∧
    (Int32.ofNat (forwardSlot 1) * Int32.ofNat sized.maxNumToken +
      Int32.ofNat (sized.perNodeOffset 1 3)).toInt = 15 ∧
    (Int32.ofNat (sized.recvOffset 2 3) + Int32.ofNat (sized.count 3 2)).toInt = 7 := by
  have scan := scan_ranges host dirtySampleInit_valid sizes
  have given := caller_ranges caller callerSampleInit_valid callerSampleInit_prefix sizes
  have ranges := given.2.2.mpr enough
  have segment : Inside 60 72 84 66 2 := ranges.forward 1 3
  exact ⟨scan.1,given.1,scan.2.1,ranges,rfl,rfl,rfl,rfl,rfl,segment,
    (element_inside segment (by decide : 1 < 2)).2.1,
    (slot_words (scan.2.1.forward 1 3)).2,(span_words (given.2.1.receive 3 2)).2.2.2⟩

/-- Send, relay and int32 bounds all hold. Shorten the separate
output of rank 2 by one element and the last nonempty split no longer fits. -/
theorem short_output : ¬ Buffers sized 84 (fun d => if d = 2 then 13 else sizes d) := by
  intro h
  have end_le := h.output 3 2
  exact (by decide : ¬ ((sized.recvOffset 2 3 + sized.count 3 2) * sized.H ≤ 13)) end_le

/-- At 2^29 tokens per slot the last start can overflow int32 even for
a zero-length split. This input obeys the capacities but violates the
signed host field. The cast to int64 comes after the addition. -/
def large : Params where
  H := 1
  maxNumToken := 2^29
  count s d := if s = 3 ∧ d = 2 then 2^29 else 0

theorem offset_overflow :
    large.FitsRelay ∧ TotalsFit large (fun _ => 2^29) ∧
    large.count 3 3 = 0 ∧
    forwardSlot 3 * large.maxNumToken + large.perNodeOffset 3 3 = 2^31 ∧
    (Int32.ofNat (forwardSlot 3) * Int32.ofNat large.maxNumToken +
      Int32.ofNat (large.perNodeOffset 3 3)).toInt = -(2^31 : Int) ∧
    ¬ TokenBounds large := by
  refine ⟨?_,⟨?_,?_⟩,by decide,by decide,by decide,fun h => ?_⟩
  · intro s n
    fin_cases s <;> fin_cases n <;> decide
  · intro s
    fin_cases s <;> decide
  · intro d
    fin_cases d <;> decide
  · have bad := (h.forward 3 3).2.2
    exact (by decide : ¬ ((2^31 : Int) + 0 < 2^31)) bad

#axiomsClean model_witness_exceeds_send
/-- info: Trust assumptions used by model_witness_exceeds_send:
  none -/
#guard_msgs in
#print_trust_assumptions model_witness_exceeds_send

#axiomsClean enough
/-- info: Trust assumptions used by enough:
  none -/
#guard_msgs in
#print_trust_assumptions enough

#axiomsClean host
/-- info: Trust assumptions used by host:
  none -/
#guard_msgs in
#print_trust_assumptions host

#axiomsClean caller
/-- info: Trust assumptions used by caller:
  none -/
#guard_msgs in
#print_trust_assumptions caller

#axiomsClean both_routes
/-- info: Trust assumptions used by both_routes:
  none -/
#guard_msgs in
#print_trust_assumptions both_routes

#axiomsClean short_output
/-- info: Trust assumptions used by short_output:
  none -/
#guard_msgs in
#print_trust_assumptions short_output

#axiomsClean offset_overflow
/-- info: Trust assumptions used by offset_overflow:
  none -/
#guard_msgs in
#print_trust_assumptions offset_overflow

end VeriTile.Tests.Dist.D3SplitRangeClient
