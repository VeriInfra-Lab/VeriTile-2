import bench.dist.moe.moe_reduce_ar.Proofs.Producer
import bench.dist.moe.moe_reduce_ar.Proofs.CounterRepair
import bench.dist.moe.moe_reduce_ar.Proofs.RepairedSourceConsumer
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 `moe_reduce_ar` Compiled Repaired Source Proofs (`#188`)

Exercises only public exports (zero `open private`) of `Producer`, `CounterRepair`,
and `RepairedSourceConsumer`:

1. **Repaired producer counter synchronization & reset (`CounterRepair`)**:
   - Instantiates `repaired_typed_counter`, `repaired_reset_words`,
     `repaired_reset_across_calls`, `repaired_counter_syncEdge`,
     `pair_history_counter`, and `pair_history_to_barrier` for both the
     non-persistent (`moe_reduce_ar_fixed.py:401-404`) and persistent
     (`moe_reduce_ar_fixed.py:482-485`) producers in both CTA arrival orders.
   - Directly contrasts the repaired `acq_rel` GPU-scope `SyncEdge` against
     the original release-only `Producer.no_counter_acquire`.

2. **Compiled repaired consumer body (`RepairedSourceConsumer`) under the
   frontend's single-counter two-phase `barrier_on_this_grid` lowering**:
   - Concrete asymmetric 2-rank × 2-expert × 2-column fixture (`sampleInputs`)
     with nonzero initial sentinels on `symm_reduce_buffer`, `symm_output_buffer`,
     and an unrelated exterior frame cell `otherAddr`.
   - Instantiates unconditional 7-field `SoundLaunch` (`repairedLocal_sound`),
     zero-`CountingEdge` `DRF`, `Safe`, `CanCompleteFromEveryPrefix`,
     `Completes`, `ImplementsAll`, explicit numeric readback (`outCell dst 0 = 9`,
     `outCell dst 1 = 19`, `reduceCell 0 0 = 4`, `reduceCell 0 1 = 7`,
     `reduceCell 1 0 = 5`, `reduceCell 1 1 = 12`), and exterior frame preservation
     (`otherAddr = 73`).
   - Also instantiates the transferred `DRF`, `¬ Fault`,
     `CanCompleteFromEveryPrefix`, `Completes`, and `consumerPost` theorems on
     the raw `agentProgram` launch `repairedSourceLaunch`. -/

namespace VeriTile.Tests.Dist.D5RepairedSource

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.CounterRepair
open VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ### Part 1: Repaired producer counter (`CounterRepair`) vs. original `Producer` -/

/-- Side-by-side producer counter repair contrast for both non-persistent and
persistent producers and both CTA arrival orders:
- Original release-only `Producer.counterEvent` admits NO signed `SyncEdge`
  into the last CTA's counter update (`Producer.no_counter_acquire`);
- Repaired `acq_rel` `repairedCounterEvent` emits `.atomic .gpu .acqRel` (`0 → 1 → 2`),
  publishes `barrier_ptr[0]` at `.sys .release`, resets `counter_ptr[0] := 0`
  preserving `counter_ptr[1]`, and forms a signed GPU-scope `SyncEdge` and `HB`
  chain from the first CTA's counter update to the last CTA's `barrier_ptr[0]`
  publication. -/
theorem d5_producer_counter_repair_vs_original (persistent swapped : Bool)
    (reach : ShmemReach) (payload : Addr) :
    (¬ SyncEdge reach payload
        (issuer 0, VeriTile.Bench.MoeReduceAR.Producer.counterEvent 0)
        (issuer 1, VeriTile.Bench.MoeReduceAR.Producer.counterEvent 0)) ∧
    SyncEdge reach payload
      (issuer 0, repairedCounterEvent 0)
      (issuer 1, repairedCounterEvent 0) ∧
    (inspect persistent (if swapped then 1 else 0) (.of .nat 0) =
      some (repairedCounterEvent 0, .of .nat 1, .done) ∧
     inspect persistent (if swapped then 0 else 1) (.of .nat 1) =
      some (repairedCounterEvent 0, .of .nat 2, .emitted (barrierEvent 0) (some (.of .nat 1)))) ∧
    resetWords persistent (if swapped then 0 else 1) 97 19 = some (0, 19) ∧
    HB (repairedLocalLaunch putCellWrites) (history persistent swapped) payload 0 2 :=
  ⟨VeriTile.Bench.MoeReduceAR.Producer.no_counter_acquire reach payload _ (issuer 1) 0,
   repaired_counter_syncEdge reach payload 0 1 0,
   repaired_typed_counter persistent swapped,
   repaired_reset_words persistent swapped,
   pair_history_to_barrier (repairedLocalLaunch putCellWrites) payload persistent swapped⟩

/-- Repaired producer counter reset enables a second call with swapped CTA roles
and refuses a stale count of `1`. -/
theorem d5_producer_counter_reset_across_calls (persistent swapped : Bool) :
    round persistent swapped (.of .int 0) = some expectedRound ∧
    ((round persistent swapped (.of .int 0)).bind fun r =>
      round persistent (!swapped) r.2.2.2.2) = some expectedRound ∧
    round persistent swapped (.of .int 1) = none :=
  repaired_reset_across_calls persistent swapped

/-! ### Part 2: Compiled repaired consumer under frontend single-counter barrier semantics -/

/-- Concrete asymmetric inputs (`inp r k c`):
- rank 0: expert 0 `(1, 2)`, expert 1 `(3, 5)` -> local top-k sums `(4, 7)`
- rank 1: expert 0 `(7, 11)`, expert 1 `(-2, 1)` -> local top-k sums `(5, 12)`
- cross-rank allreduce expected output on both ranks: `(9, 19)`. -/
def sampleRats : Fin 2 → Fin 2 → Fin 2 → Rat :=
  ![ ![ ![1, 2], ![3, 5] ],
     ![ ![7, 11], ![-2, 1] ] ]

noncomputable def sampleInputs : Inputs := fun r k c => (sampleRats r k c : ℝ)

/-- Unrelated exterior address used to verify memory framing. -/
def otherAddr : Addr := ⟨.global 0, "unrelated_buf", 0⟩

theorem otherAddr_not_written : ¬ ConsumerWritten otherAddr := by
  intro h
  rcases h with ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h; simp [otherAddr, reduceCell, topkDoneCell, outCell] at hr)

/-- Concrete initial `DistState` satisfying `ValidInit sampleInputs sampleInit`:
- `numRanks = 2`;
- each launched CTA `cta r p` initialized with `initRegs r` and grid width `2`;
- `gemm_done_flag_ptr[0] = 1` and `topk_done_ptr[0] = 0` on both ranks;
- `grouped_gemm_out_ptr[2 * k + c] = .of .bf16 (some (sampleInputs r k c))`;
- nonzero initial sentinels `99` on `reduceCell 0 1`, `77` on `outCell 1 1`,
  and `73` on exterior `otherAddr`. -/
noncomputable def sampleInit : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, _⟩ => ⟨initRegs r, fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      if q = gemmDoneCell 0 ∨ q = gemmDoneCell 1 then .of .nat 1
      else if q = topkDoneCell 0 ∨ q = topkDoneCell 1 then .of .nat 0
      else if q = gemmCell 0 0 0 then .of .bf16 (some (sampleInputs 0 0 0))
      else if q = gemmCell 0 0 1 then .of .bf16 (some (sampleInputs 0 0 1))
      else if q = gemmCell 0 1 0 then .of .bf16 (some (sampleInputs 0 1 0))
      else if q = gemmCell 0 1 1 then .of .bf16 (some (sampleInputs 0 1 1))
      else if q = gemmCell 1 0 0 then .of .bf16 (some (sampleInputs 1 0 0))
      else if q = gemmCell 1 0 1 then .of .bf16 (some (sampleInputs 1 0 1))
      else if q = gemmCell 1 1 0 then .of .bf16 (some (sampleInputs 1 1 0))
      else if q = gemmCell 1 1 1 then .of .bf16 (some (sampleInputs 1 1 1))
      else if q = reduceCell 0 1 then .of .bf16 (some 99)
      else if q = outCell 1 1 then .of .bf16 (some 77)
      else if q = otherAddr then .of .bf16 (some 73)
      else .of .nat 0 }

theorem sampleInit_valid : ValidInit sampleInputs sampleInit := by
  refine ⟨rfl, fun r p => by fin_cases r <;> fin_cases p <;> rfl,
    fun r => by fin_cases r <;> simp [sampleInit, gemmDoneCell],
    fun r => by fin_cases r <;> simp [sampleInit, gemmDoneCell, topkDoneCell],
    fun r k c => by
      fin_cases r <;> fin_cases k <;> fin_cases c <;>
        simp [sampleInit, gemmDoneCell, topkDoneCell, gemmCell]⟩

theorem d5_compiled_consumer_sound : SoundLaunch (repairedLocalLaunch putCellWrites) :=
  repairedLocal_sound putCellWrites

theorem d5_compiled_consumer_drf : DRF (repairedLocalLaunch putCellWrites) sampleInit :=
  repairedLocal_drf putCellWrites sampleInit_valid

theorem d5_compiled_consumer_safe : Safe (repairedLocalLaunch putCellWrites) sampleInit :=
  repairedLocal_safe putCellWrites sampleInit_valid

theorem d5_compiled_consumer_can_complete :
    CanCompleteFromEveryPrefix (repairedLocalLaunch putCellWrites) sampleInit :=
  repairedLocal_can_complete_from_every_prefix putCellWrites sampleInit_valid

theorem d5_compiled_consumer_completes :
    Completes (repairedLocalLaunch putCellWrites) sampleInit :=
  repairedLocal_completes putCellWrites sampleInit_valid

theorem d5_compiled_consumer_implements_all :
    ImplementsAll (repairedLocalLaunch putCellWrites) sampleInit
      (fun f => consumerPost sampleInputs sampleInit f.mem) :=
  repairedLocal_implements_all putCellWrites sampleInit_valid

/-- Explicit numeric readback on every completed schedule of the compiled
`agentProgramLocal` launch:
- `symm_output_buffer[0] = 9` and `symm_output_buffer[1] = 19` on both ranks
  (overwriting initial sentinel `77`);
- `symm_reduce_buffer` holds rank-local sums `(4, 7)` on rank 0 (overwriting
  sentinel `99`) and `(5, 12)` on rank 1;
- exterior `otherAddr` preserves its sentinel `73`. -/
theorem d5_compiled_consumer_numeric_readback
    {sched : Schedule} {final : Config RepPC}
    (hrun : Run (repairedLocalLaunch putCellWrites)
      ((repairedLocalLaunch putCellWrites).initial sampleInit) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (9 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (19 : ℝ))) ∧
    final.mem.cell (reduceCell 0 0) = .of .bf16 (some (4 : ℝ)) ∧
    final.mem.cell (reduceCell 0 1) = .of .bf16 (some (7 : ℝ)) ∧
    final.mem.cell (reduceCell 1 0) = .of .bf16 (some (5 : ℝ)) ∧
    final.mem.cell (reduceCell 1 1) = .of .bf16 (some (12 : ℝ)) ∧
    final.mem.cell otherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, hred, hframe⟩ := d5_compiled_consumer_implements_all.2 sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_⟩, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hout dst 0; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sampleInputs, sampleRats]
  · have h := hout dst 1; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sampleInputs, sampleRats]
  · have h := hred 0 0; dsimp at h; rw [h]; norm_num [sampleInputs, sampleRats]
  · have h := hred 0 1; dsimp at h; rw [h]; norm_num [sampleInputs, sampleRats]
  · have h := hred 1 0; dsimp at h; rw [h]; norm_num [sampleInputs, sampleRats]
  · have h := hred 1 1; dsimp at h; rw [h]; norm_num [sampleInputs, sampleRats]
  · rw [hframe otherAddr otherAddr_not_written]
    simp [sampleInit, otherAddr, gemmDoneCell, topkDoneCell, gemmCell, reduceCell, outCell]

/-- Transferred `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`,
and universal postcondition on the raw `agentProgram` launch `repairedSourceLaunch`. -/
theorem d5_compiled_source_raw_transfer :
    DRF (repairedSourceLaunch putCellWrites) sampleInit ∧
    (∀ sched final,
      Run (repairedSourceLaunch putCellWrites)
        ((repairedSourceLaunch putCellWrites).initial sampleInit) sched final →
      ¬ Fault (repairedSourceLaunch putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (repairedSourceLaunch putCellWrites) sampleInit ∧
    Completes (repairedSourceLaunch putCellWrites) sampleInit ∧
    (∀ sched final,
      Run (repairedSourceLaunch putCellWrites)
        ((repairedSourceLaunch putCellWrites).initial sampleInit) sched final →
      Complete final → consumerPost sampleInputs sampleInit final.mem) :=
  ⟨repairedSource_drf (fun _ _ _ => rfl) sampleInit_valid,
   repairedSource_no_fault (fun _ _ _ => rfl) sampleInit_valid,
   repairedSource_can_complete_from_every_prefix (fun _ _ _ => rfl) sampleInit_valid,
   repairedSource_completes (fun _ _ _ => rfl) sampleInit_valid,
   repairedSource_post (fun _ _ _ => rfl) sampleInit_valid⟩

#axiomsClean d5_producer_counter_repair_vs_original
#axiomsClean d5_producer_counter_reset_across_calls
#axiomsClean d5_compiled_consumer_sound
#axiomsClean d5_compiled_consumer_drf
#axiomsClean d5_compiled_consumer_safe
#axiomsClean d5_compiled_consumer_can_complete
#axiomsClean d5_compiled_consumer_completes
#axiomsClean d5_compiled_consumer_implements_all
#axiomsClean d5_compiled_consumer_numeric_readback
#axiomsClean d5_compiled_source_raw_transfer

#print_trust_assumptions d5_producer_counter_repair_vs_original
#print_trust_assumptions d5_producer_counter_reset_across_calls
#print_trust_assumptions d5_compiled_consumer_sound
#print_trust_assumptions d5_compiled_consumer_drf
#print_trust_assumptions d5_compiled_consumer_safe
#print_trust_assumptions d5_compiled_consumer_can_complete
#print_trust_assumptions d5_compiled_consumer_completes
#print_trust_assumptions d5_compiled_consumer_implements_all
#print_trust_assumptions d5_compiled_consumer_numeric_readback
#print_trust_assumptions d5_compiled_source_raw_transfer

end VeriTile.Tests.Dist.D5RepairedSource
