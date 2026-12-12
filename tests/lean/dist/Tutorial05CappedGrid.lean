import bench.dist.tutorials.T05.Proofs.CappedGridLaunch
import bench.dist.tutorials.T05.Proofs.PhysicalHistory

/-! Two PEs, two full 256×128 rounds in a single CTA per PE. The S4 client
checks all four slice waits per rank in one completing schedule. The raw
BF16 client separately checks both sides of the round boundary. -/
namespace VeriTile.Tests.T05CappedClient
open VeriTile.Bench.T05 VeriTile.Bench.T05.BF16
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.FetchAddObservation (putCellWrites)

def integralValue (q : Fin 2) (_ : Fin (2*256) × Fin 256) : Rat :=
  if q.val = 0 then 1 else 2

private def integralWord (q : Fin 2) (coord : Fin (2*256) × Fin 256) : Word :=
  FP.round .bf16 .ieeeValue (integralValue q coord)

def integralState : CompiledWordState := {
  init := fun region offset => .mk .bf16 (some (FP.round .bf16 .ieeeValue
    (if region == "scatter" then if offset < 256*256 then 1 else 2 else 19)))
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => FP.Structural.defaultValue d }

private theorem integral_finite (q : Fin 2) (xy : Fin (2*256) × Fin 256) :
    (integralWord q xy).toRat? = some (integralValue q xy) := by fin_cases q <;> unfold integralWord integralValue <;> decide +kernel

private theorem integral_exact (r : Fin 2) (u : Coordinate 256 256) :
    ExactOrder ((senders r).map (fun q => integralValue q (finProdFinEquiv (r,u.1),u.2))) := by
  fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> unfold integralValue <;> decide +kernel)

noncomputable def integralHost : DistState := {
  numRanks := 2, context := (DistState.single default).context,
  cell := fun p => if p.region = "input" then match p.space with
    | .global 0 => finiteCell 1 | _ => finiteCell 2
    else if p.region = "scatter" then finiteCell 0 else MemCell.of .nat 0 }

private theorem integral_init : @Initial 2 256 256 (fun q xy => (integralValue q xy : ℝ)) integralHost := by
  refine ⟨?_,?_,?_⟩
  · intro q dst u
    fin_cases q
    · change some (((1 : ℝ) : WithBot ℝ)) = some ((((1 : Rat) : ℝ) : WithBot ℝ))
      norm_num
    · change some (((2 : ℝ) : WithBot ℝ)) = some ((((2 : Rat) : ℝ) : WithBot ℝ))
      norm_num
  · intro r peer; rfl
  · intro r stage; rfl

private theorem integral_spec (r : Fin 2) (u : Coordinate 256 256) :
    reduceScatter (fun dst _ => shapeOrder (senders dst))
      (fun q xy => (integralValue q xy : ℝ)) r u = 3 := by
  fin_cases r
  · change ((2 : Rat) : ℝ) + ((1 : Rat) : ℝ) = 3
    norm_num
  · change ((1 : Rat) : ℝ) + ((2 : Rat) : ℝ) = 3
    norm_num

private def decoded (rank : Fin 2) (stride : Nat) : Option (List (Option Rat)) := do
  let f ← interp (FPValue.partialAlgebra .bf16) (Capped.kernel rank)
    {integralState with numPids := fun _ => stride}
  return [0,127,128,65535,65536].map fun k => ((f.read "output" k).read .bf16).bind FP.Value.toRat?

#guard decoded 0 1 == some [some 3,some 3,some 3,some 3,some 19]
#guard decoded 1 1 == some [some 3,some 3,some 3,some 3,some 19]
-- Changing the stride to two skips the second tile and leaves 19 at its first and last word.
#guard decoded 0 2 == some [some 3,some 3,some 19,some 19,some 19]
#guard Capped.Persistent.visits 0 2 1 == [0,1]
#guard [0,1,2,3].map (Capped.tileOf 256) == [0,0,1,1]
#guard [0,1,2,3,4,5].map (Capped.tileOf 129) == [0,0,1,2,2,3]

/-- The S4 completion includes all payloads after their GE128 acquires
and all 131072 destination cells hold the finite sum 3. -/
theorem completed :
    let l := Capped.sourceLaunch 1 2 128 256 256 putCellWrites
    ∃ cs f, Run l (l.initial integralHost) cs f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      (∀ (r : Fin 2) (u : Coordinate 256 256), f.mem.cell (outputSlot r u.1 u.2) = finiteCell 3) ∧
      ∀ (r : Fin 2) (b : Fin (tiles 256 256)), ∃ k j : Nat, k < j ∧
        f.history[k]? = some (.issued (Stream.tile r b)
          (take (Stream.tile r b) (Stream.streamCounter r Bool.true) .gpu 128)) ∧
        f.history[j]? = some (.segment (Stream.tile r b) (Capped.sliceReads r b) (Capped.sliceWrites r b)) := by
  obtain ⟨spec,cs,f,ran,done,drf⟩ :=
    Capped.source_model (sms := 1) (w := putCellWrites) (by decide) integral_init (by decide : 2 ≤ 128)
  refine ⟨cs,f,ran,done,drf,?_,?_⟩
  · intro r u
    have out := spec.2 cs f ran done r u
    rw [integral_spec r u] at out
    exact out
  · intro r b
    rw [Capped.sourceLaunch_eq (by decide : 0 < 1)] at ran
    rw [Capped.sliceReads_eq, Capped.sliceWrites_eq]
    exact Aligned.Physical.completed_payload ran done r b

/-- The public ordered judgment admits the same input values and exact
prefix sums under the four T05 invocation assumptions. -/
theorem ordered (spin : Assumption.spin_wait_one_blocking_event)
    (peer : Assumption.p2p_native_atomic_supported) (stream : Assumption.t05_current_stream_order)
    (copy : Assumption.t05_host_scatter_copy) :
    let l := Capped.sourceLaunch 1 2 128 256 256 putCellWrites
    ImplementsAll l integralHost (fun f => Output (fun q xy => (integralValue q xy : ℝ)) f.mem ∧
      WordOutput integralWord f.mem) ∧ Completes l integralHost :=
  Capped.source_ordered_launch (by decide) integralWord integralValue spin peer stream copy
    integral_init (by decide) integral_finite integral_exact

#axiomsClean completed
#axiomsClean ordered
#print_trust_assumptions completed
#print_trust_assumptions ordered
end VeriTile.Tests.T05CappedClient
