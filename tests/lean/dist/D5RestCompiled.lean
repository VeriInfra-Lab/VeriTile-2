import bench.dist.moe.moe_reduce_ar.Proofs.RawSoundBarrier
import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer
import bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumerProofs
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 `moe_reduce_ar` Remaining Compiled Proofs (`#188`, D5-REST)

Exercises only public exports (zero `open private`) of `UnifiedCompiled`,
`RawSoundBarrier`, `ScaledConsumer`, and `ScaledConsumerProofs`:

1. **Item 1 (`UnifiedCompiled` — one launch, compiled producers + compiled consumer):**
   - Instantiates `unified_sound`, `unified_drf` (zero `CountingEdge`s),
     `unified_no_fault`, `unified_safe`, `unified_can_complete_from_every_prefix`,
     `unified_completes`, `unified_completes_both_orders`, and `unified_implements_all`
     for BOTH `persistent = false` (`CounterRepair.nonPersistentElected`) and
     `persistent = true` (`CounterRepair.persistentElected`), and BOTH producer CTA
     arrival orders (`swapped = false` and `swapped = true`).
   - Concrete numeric S7.3 `Reference.output` readback on all output/reduce/GEMM cells,
     exact `gemm_counter = 0` reset, `gemm_done_flag_ptr = 1`, and exterior frame
     preservation (`otherAddr = 73`).

2. **Item 2 (`RawSoundBarrier` — why `SoundLaunch` fails on raw `Cursor` launches):**
   - Instantiates all 8 concrete counterexample theorems proving why unconditional
     7-field `SoundLaunch` is provably false on `repairedSourceLaunch`
     (`repairedSource_next_differs`, `repairedSource_not_nextLocal`,
     `repairedSource_not_footprintSound`, `repairedSource_not_groups`,
     `repairedSource_not_sound`) AND on a raw `agentProgramLocal` `Cursor` launch
     (`rawLocalCursor_not_groups`, `rawLocalCursor_not_actor_within`,
     `rawLocalCursor_not_sound`) under frozen `VeriTile/`.

3. **Item 4 (`ScaledConsumer` / `ScaledConsumerProofs` — parametric `P ≥ 1` × `N_CHUNKS ∈ {1, 2}`):**
   - Instantiates `scaled_sound`, `scaled_drf` (zero `CountingEdge`s), `scaled_no_fault`,
     `scaled_safe`, `scaled_can_complete_from_every_prefix`, `scaled_completes`, and
     `scaled_implements_all` on three concrete geometries:
     * `P = 2, N_CHUNKS = 2` (`N = 4`, 4 single-counter barrier phases `2, 4, 6, 8`,
       chunk-0 and chunk-1 flags `gemm_done_flag_ptr[0..1]` and `topk_done_ptr[0..1]`,
       with concrete asymmetric 4-column numeric S7.3 readback + exterior frame `89`);
     * `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = N_per_chunk = 32` with `16 ∣ 32`,
       2 single-counter barrier phases `32, 64`, with concrete 32-column S7.3 readback);
     * `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N_CHUNKS = 2`, `N = 64`,
       `N_per_chunk = 32` with `16 ∣ 32`, 4 single-counter barrier phases `32, 64, 96, 128`,
       with concrete 64-column S7.3 readback). -/

namespace VeriTile.Tests.Dist.D5RestCompiled

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ### Part 1: Item 1 — Unified compiled producers + compiled consumer in ONE `Dist.Launch` -/

section Unified

open VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer
open VeriTile.Bench.MoeReduceAR.UnifiedCompiled

/-- Concrete asymmetric 2-rank × 2-expert × 2-column inputs:
- rank 0: expert 0 `(1, 2)`, expert 1 `(3, 5)` → local sums `(4, 7)`
- rank 1: expert 0 `(7, 11)`, expert 1 `(-2, 1)` → local sums `(5, 12)`
- cross-rank S7.3 allreduce output on both ranks: `(9, 19)`. -/
def uniSampleRats : Fin 2 → Fin 2 → Fin 2 → Rat :=
  ![ ![ ![1, 2], ![3, 5] ],
     ![ ![7, 11], ![-2, 1] ] ]

noncomputable def uniSampleInputs : Inputs := fun r k c => (uniSampleRats r k c : ℝ)

/-- Exterior frame address outside all D5 producer/consumer buffers. -/
def uniOtherAddr : Addr := ⟨.global 0, "unrelated_unified_buf", 0⟩

theorem uniOtherAddr_not_written : ¬ UnifiedWritten uniOtherAddr := by
  intro h
  rcases h with ⟨_, _, _, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h
     simp [uniOtherAddr, gemmCell, cntCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at hr)

/-- Concrete initial `DistState` satisfying `UnifiedValidInit`:
- `numRanks = 2`;
- all 4 consumer CTAs `cta r p` initialized with `initRegs r` and grid width `2`;
- all 4 producer agents `prod r k` initialized with `prodInitRegs` and grid width `1`;
- `gemm_counter[r] = 0`, `gemm_done_flag_ptr[r] = 0`, `topk_done_ptr[r] = 0` on both ranks;
- nonzero stale sentinels `99` on `reduceCell 0 1`, `77` on `outCell 1 1`, and `73` on `uniOtherAddr`. -/
noncomputable def uniSampleInit : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, _⟩ => ⟨initRegs r, fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩
      | .thread ⟨_, _⟩ 0 0 => ⟨prodInitRegs, fun _ _ => 0, fun _ => 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      if q = cntCell 0 ∨ q = cntCell 1 then .of .nat 0
      else if q = gemmDoneCell 0 ∨ q = gemmDoneCell 1 then .of .nat 0
      else if q = topkDoneCell 0 ∨ q = topkDoneCell 1 then .of .nat 0
      else if q = reduceCell 0 1 then .of .bf16 (some 99)
      else if q = outCell 1 1 then .of .bf16 (some 77)
      else if q = uniOtherAddr then .of .bf16 (some 73)
      else .of .nat 0 }

theorem uniSampleInit_valid : UnifiedValidInit uniSampleInit := by
  refine ⟨rfl,
    fun r p => by fin_cases r <;> fin_cases p <;> rfl,
    fun r k => by fin_cases r <;> fin_cases k <;> rfl,
    fun r => by fin_cases r <;> simp [uniSampleInit, cntCell],
    fun r => by fin_cases r <;> simp [uniSampleInit, cntCell, gemmDoneCell],
    fun r => by fin_cases r <;> simp [uniSampleInit, cntCell, gemmDoneCell, topkDoneCell]⟩

theorem d5_unified_all_properties (persistent swapped : Bool) :
    SoundLaunch (unifiedLaunch persistent uniSampleInputs putCellWrites) ∧
    DRF (unifiedLaunch persistent uniSampleInputs putCellWrites) uniSampleInit ∧
    (∀ sched final,
      Run (unifiedLaunch persistent uniSampleInputs putCellWrites)
        ((unifiedLaunch persistent uniSampleInputs putCellWrites).initial uniSampleInit) sched final →
      ¬ Fault (unifiedLaunch persistent uniSampleInputs putCellWrites) final) ∧
    Safe (unifiedLaunch persistent uniSampleInputs putCellWrites) uniSampleInit ∧
    CanCompleteFromEveryPrefix (unifiedLaunch persistent uniSampleInputs putCellWrites) uniSampleInit ∧
    Completes (unifiedLaunch persistent uniSampleInputs putCellWrites) uniSampleInit ∧
    ImplementsAll (unifiedLaunch persistent uniSampleInputs putCellWrites) uniSampleInit
      (fun f => unifiedPost uniSampleInputs uniSampleInit f.mem) ∧
    (∃ sched final,
      Run (unifiedLaunch persistent uniSampleInputs putCellWrites)
        ((unifiedLaunch persistent uniSampleInputs putCellWrites).initial uniSampleInit) sched final ∧
      Complete final ∧
      ¬ DataRace (unifiedLaunch persistent uniSampleInputs putCellWrites) final.history ∧
      unifiedPost uniSampleInputs uniSampleInit final.mem ∧
      (∀ r : Fin 2, ∃ iFirst iLast iBar iRst,
        iFirst < iLast ∧ iLast < iBar ∧ iBar < iRst ∧ iRst < final.history.length ∧
        final.history[iFirst]? = some (.issued (prod r (if swapped then 1 else 0))
          ((gProdCounter r).head.emission (prod r (if swapped then 1 else 0)))) ∧
        final.history[iLast]? = some (.issued (prod r (if swapped then 0 else 1))
          ((gProdCounter r).head.emission (prod r (if swapped then 0 else 1)))) ∧
        final.history[iBar]? = some (.issued (prod r (if swapped then 0 else 1))
          ((gProdBarrier r).head.emission (prod r (if swapped then 0 else 1)))) ∧
        final.history[iRst]? = some (.segment (prod r (if swapped then 0 else 1)) ∅ {cntCell r.val}))) :=
  ⟨unified_sound persistent uniSampleInputs putCellWrites,
   unified_drf persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_no_fault persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_safe persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_can_complete_from_every_prefix persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_completes persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_implements_all persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_completes_both_orders persistent swapped uniSampleInputs putCellWrites uniSampleInit_valid⟩

/-- Concrete numeric S7.3 readback, producer counter reset, GEMM flag, and exterior frame
on every completed schedule of `unifiedLaunch persistent` (both `persistent = false` and `true`). -/
theorem d5_unified_numeric_readback (persistent : Bool)
    {sched : Schedule} {final : Config UnifiedPC}
    (hrun : Run (unifiedLaunch persistent uniSampleInputs putCellWrites)
      ((unifiedLaunch persistent uniSampleInputs putCellWrites).initial uniSampleInit) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (9 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (19 : ℝ))) ∧
    final.mem.cell (reduceCell 0 0) = .of .bf16 (some (4 : ℝ)) ∧
    final.mem.cell (reduceCell 0 1) = .of .bf16 (some (7 : ℝ)) ∧
    final.mem.cell (reduceCell 1 0) = .of .bf16 (some (5 : ℝ)) ∧
    final.mem.cell (reduceCell 1 1) = .of .bf16 (some (12 : ℝ)) ∧
    (∀ r : Fin 2,
      final.mem.cell (cntCell r.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val) = .of .nat 1) ∧
    final.mem.cell uniOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, hred, _, hflags, hframe⟩ :=
    (unified_implements_all persistent uniSampleInputs putCellWrites uniSampleInit_valid).2 sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_⟩, ?_, ?_, ?_, ?_, hflags, ?_⟩
  · have h := hout dst 0; dsimp at h; rw [h, expectedOutput_eq]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hout dst 1; dsimp at h; rw [h, expectedOutput_eq]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hred 0 0; dsimp at h; rw [h]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hred 0 1; dsimp at h; rw [h]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hred 1 0; dsimp at h; rw [h]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hred 1 1; dsimp at h; rw [h]; norm_num [uniSampleInputs, uniSampleRats]
  · rw [hframe uniOtherAddr uniOtherAddr_not_written]
    simp [uniSampleInit, uniOtherAddr, cntCell, gemmDoneCell, topkDoneCell, reduceCell, outCell]

end Unified

/-! ### Part 2: Item 2 — Concrete counterexamples refuting `SoundLaunch` on raw `Cursor` launches -/

section RawSound

open VeriTile.Bench.MoeReduceAR.RawSoundBarrier
open VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer

theorem d5_raw_sound_obstructions :
    (¬ ((repairedSourceLaunch putCellWrites).program (cta 0 0)).NextLocal) ∧
    (¬ (((repairedSourceLaunch putCellWrites).program (cta 0 0)).segment arFixedBody.start).FootprintSound) ∧
    (∃ pc s h t k,
      ((repairedSourceLaunch putCellWrites).program (cta 0 0)).next pc s = .emitGroup h t k ∧
      ¬ CASGroup h t) ∧
    (¬ SoundLaunch (repairedSourceLaunch putCellWrites)) ∧
    (∃ pc s h t k,
      ((rawLocalCursorLaunch putCellWrites).program (cta 0 0)).next pc s = .emitGroup h t k ∧
      ¬ CASGroup h t) ∧
    (∃ pc s h t k,
      ((rawLocalCursorLaunch putCellWrites).program (cta 0 0)).next pc s = .emitGroup h t k ∧
      ¬ (∀ x ∈ h :: t, x.actor.within (cta 0 0))) ∧
    (¬ SoundLaunch (rawLocalCursorLaunch putCellWrites)) :=
  ⟨repairedSource_not_nextLocal putCellWrites,
   repairedSource_not_footprintSound putCellWrites,
   repairedSource_not_groups putCellWrites,
   repairedSource_not_sound putCellWrites,
   rawLocalCursor_not_groups putCellWrites,
   rawLocalCursor_not_actor_within putCellWrites,
   rawLocalCursor_not_sound putCellWrites⟩

end RawSound

/-! ### Part 3: Item 4 — Scaled compiled consumer (`P = 2, N_CHUNKS = 2` and `P = 32, N_CHUNKS ∈ {1, 2}`) -/

section Scaled

open VeriTile.Bench.MoeReduceAR.ScaledConsumer

/-- Exterior frame address outside all scaled consumer buffers. -/
def scaledOtherAddr : Addr := ⟨.global 0, "unrelated_scaled_buf", 0⟩

theorem scaledOtherAddr_not_written (P : Nat) (twoChunks : Bool) :
    ¬ ScaledWritten P twoChunks scaledOtherAddr := by
  intro h
  rcases h with ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h
     simp [scaledOtherAddr, reduceCell, topkDoneCell, outCell] at hr)

/-- Generic constructor of a valid `ScaledValidInit` `DistState` for any `(P, twoChunks, inp)`,
carrying exterior sentinel `89` at `scaledOtherAddr`. -/
noncomputable def mkScaledInit (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, _⟩ => ⟨scaledInitRegs P twoChunks r, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      match q with
      | ⟨.global _, ⟨"gemm_done_flag_ptr"⟩, _⟩ => .of .nat 1
      | ⟨.global _, ⟨"topk_done_ptr"⟩, _⟩ => .of .nat 0
      | ⟨.global r, ⟨"grouped_gemm_out_ptr"⟩, off⟩ =>
        if hr : r < 2 then
          if htc : off < 2 * totalCols P twoChunks then
            if hpos : 0 < totalCols P twoChunks then
              let k : Fin 2 := ⟨off / totalCols P twoChunks, (Nat.div_lt_iff_lt_mul hpos).mpr htc⟩
              let c : Fin (totalCols P twoChunks) := ⟨off % totalCols P twoChunks, Nat.mod_lt off hpos⟩
              .of .bf16 (some (inp ⟨r, hr⟩ k c))
            else .of .nat 0
          else .of .nat 0
        else .of .nat 0
      | ⟨.global 0, ⟨"unrelated_scaled_buf"⟩, 0⟩ => .of .bf16 (some 89)
      | _ => .of .nat 0 }

theorem mkScaledInit_valid {P : Nat} (hP : 0 < P) (twoChunks : Bool) (inp : Inputs P twoChunks) :
    ScaledValidInit P twoChunks inp (mkScaledInit P twoChunks inp) := by
  have hNpos : 0 < totalCols P twoChunks := by
    unfold totalCols chunkCount; split_ifs <;> omega
  refine ⟨rfl,
    fun r p => rfl,
    fun r ch => rfl,
    fun r ch => rfl,
    fun r k c => ?_⟩
  have hlt : k.val * totalCols P twoChunks + c.val < 2 * totalCols P twoChunks := by
    have hk := k.isLt; have hc := c.isLt
    have h1 : (k.val + 1) * totalCols P twoChunks ≤ 2 * totalCols P twoChunks :=
      Nat.mul_le_mul_right _ hk
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  simp only [mkScaledInit, gemmCell, r.isLt, hlt, hNpos, ↓reduceDIte]
  have hkEq : (⟨(k.val * totalCols P twoChunks + c.val) / totalCols P twoChunks,
      (Nat.div_lt_iff_lt_mul hNpos).mpr hlt⟩ : Fin 2) = k := by
    apply Fin.ext; dsimp only
    rw [Nat.mul_comm, Nat.mul_add_div hNpos, Nat.div_eq_of_lt c.isLt, Nat.add_zero]
  have hcEq : (⟨(k.val * totalCols P twoChunks + c.val) % totalCols P twoChunks,
      Nat.mod_lt _ hNpos⟩ : Fin (totalCols P twoChunks)) = c := by
    apply Fin.ext; dsimp only
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt]
  rw [hkEq, hcEq]

/-- Concrete 4-column (`P = 2, N_CHUNKS = 2`) asymmetric inputs:
- rank 0, expert 0: `(1, 2, 3, 4)`; rank 0, expert 1: `(5, 6, 7, 8)` → local sums `(6, 8, 10, 12)`
- rank 1, expert 0: `(10, 20, 30, 40)`; rank 1, expert 1: `(-1, -2, -3, -4)` → local sums `(9, 18, 27, 36)`
- expected allreduce outputs across both chunks (cols 0..3): `(15, 26, 37, 48)`. -/
def mc2x2Rats (r k : Fin 2) (c : Fin 4) : Rat :=
  match r.val, k.val, c.val with
  | 0, 0, n => (n + 1 : Nat)
  | 0, 1, n => (n + 5 : Nat)
  | 1, 0, n => (10 * (n + 1) : Nat)
  | _, _, n => -((n + 1 : Nat) : Rat)

noncomputable def mc2x2Inputs : Inputs 2 Bool.true :=
  fun r k c => (mc2x2Rats r k c : ℝ)

noncomputable def mc2x2Init : DistState := mkScaledInit 2 Bool.true mc2x2Inputs

theorem mc2x2Init_valid : ScaledValidInit 2 Bool.true mc2x2Inputs mc2x2Init :=
  mkScaledInit_valid (by decide) Bool.true mc2x2Inputs

/-- Full `P = 2, N_CHUNKS = 2` (4 barrier phases `2, 4, 6, 8`, chunk 0 & chunk 1 flags)
safety, liveness, and functional correctness instantiation. -/
theorem d5_multiChunk2x2_all :
    SoundLaunch (scaledLaunch 2 (by decide) Bool.true putCellWrites) ∧
    Safe (scaledLaunch 2 (by decide) Bool.true putCellWrites) mc2x2Init ∧
    CanCompleteFromEveryPrefix (scaledLaunch 2 (by decide) Bool.true putCellWrites) mc2x2Init ∧
    Completes (scaledLaunch 2 (by decide) Bool.true putCellWrites) mc2x2Init ∧
    ImplementsAll (scaledLaunch 2 (by decide) Bool.true putCellWrites) mc2x2Init
      (fun f => scaledPost 2 Bool.true mc2x2Inputs mc2x2Init f.mem) :=
  ⟨scaled_sound 2 (by decide) Bool.true putCellWrites,
   multiChunk2x2_safe putCellWrites mc2x2Init_valid,
   multiChunk2x2_can_complete putCellWrites mc2x2Init_valid,
   multiChunk2x2_completes putCellWrites mc2x2Init_valid,
   multiChunk2x2_implements_all putCellWrites mc2x2Init_valid⟩

/-- Concrete numeric S7.3 readback across BOTH chunks (`col 0, 1` in chunk 0 and
`col 2, 3` in chunk 1) plus exterior frame `89` on every completed schedule of `P = 2, N_CHUNKS = 2`. -/
theorem d5_multiChunk2x2_numeric_readback
    {sched : Schedule} {final : Config (ScaledPC Bool.true)}
    (hrun : Run (scaledLaunch 2 (by decide) Bool.true putCellWrites)
      ((scaledLaunch 2 (by decide) Bool.true putCellWrites).initial mc2x2Init) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (15 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (26 : ℝ)) ∧
      final.mem.cell (outCell dst.val 2) = .of .bf16 (some (37 : ℝ)) ∧
      final.mem.cell (outCell dst.val 3) = .of .bf16 (some (48 : ℝ))) ∧
    final.mem.cell scaledOtherAddr = .of .bf16 (some (89 : ℝ)) := by
  obtain ⟨hout, _, hframe⟩ :=
    (multiChunk2x2_implements_all putCellWrites mc2x2Init_valid).2 sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [mc2x2Inputs, mc2x2Rats]; norm_num
  · have h := hout dst ⟨1, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [mc2x2Inputs, mc2x2Rats]; norm_num
  · have h := hout dst ⟨2, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [mc2x2Inputs, mc2x2Rats]; norm_num
  · have h := hout dst ⟨3, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [mc2x2Inputs, mc2x2Rats]; norm_num
  · rw [hframe scaledOtherAddr (scaledOtherAddr_not_written 2 Bool.true)]
    rfl

/-- Concrete `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = N_per_chunk = 32` with `16 ∣ 32`,
2 barrier phases `32, 64`) input tensor: `inp r k c = (r + 1) * (k + 1) + c`. -/
noncomputable def sm32C1Inputs : Inputs 32 Bool.false :=
  fun r k c => (((r.val + 1) * (k.val + 1) + c.val : Nat) : ℝ)

noncomputable def sm32C1Init : DistState := mkScaledInit 32 Bool.false sm32C1Inputs

theorem sm32C1Init_valid : ScaledValidInit 32 Bool.false sm32C1Inputs sm32C1Init :=
  mkScaledInit_valid (by decide) Bool.false sm32C1Inputs

theorem d5_commSM32_1chunk_all :
    SoundLaunch (scaledLaunch 32 (by decide) Bool.false putCellWrites) ∧
    Safe (scaledLaunch 32 (by decide) Bool.false putCellWrites) sm32C1Init ∧
    CanCompleteFromEveryPrefix (scaledLaunch 32 (by decide) Bool.false putCellWrites) sm32C1Init ∧
    Completes (scaledLaunch 32 (by decide) Bool.false putCellWrites) sm32C1Init ∧
    ImplementsAll (scaledLaunch 32 (by decide) Bool.false putCellWrites) sm32C1Init
      (fun f => scaledPost 32 Bool.false sm32C1Inputs sm32C1Init f.mem) :=
  ⟨scaled_sound 32 (by decide) Bool.false putCellWrites,
   commSM32_1chunk_safe putCellWrites sm32C1Init_valid,
   commSM32_1chunk_can_complete putCellWrites sm32C1Init_valid,
   commSM32_1chunk_completes putCellWrites sm32C1Init_valid,
   commSM32_1chunk_implements_all putCellWrites sm32C1Init_valid⟩

/-- Concrete `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N = 64`, `N_per_chunk = 32` with `16 ∣ 32`,
4 barrier phases `32, 64, 96, 128`) input tensor: `inp r k c = 2 * (r + 1) * (k + 1) + c`
(every input, partial sum, and all-reduce output `18 + 4 * c` across all 64 columns is BF16-representable). -/
noncomputable def sm32C2Inputs : Inputs 32 Bool.true :=
  fun r k c => ((2 * (r.val + 1) * (k.val + 1) + c.val : Nat) : ℝ)

noncomputable def sm32C2Init : DistState := mkScaledInit 32 Bool.true sm32C2Inputs

theorem sm32C2Init_valid : ScaledValidInit 32 Bool.true sm32C2Inputs sm32C2Init :=
  mkScaledInit_valid (by decide) Bool.true sm32C2Inputs

theorem d5_commSM32_2chunk_all :
    SoundLaunch (scaledLaunch 32 (by decide) Bool.true putCellWrites) ∧
    Safe (scaledLaunch 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    CanCompleteFromEveryPrefix (scaledLaunch 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    Completes (scaledLaunch 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    ImplementsAll (scaledLaunch 32 (by decide) Bool.true putCellWrites) sm32C2Init
      (fun f => scaledPost 32 Bool.true sm32C2Inputs sm32C2Init f.mem) :=
  ⟨scaled_sound 32 (by decide) Bool.true putCellWrites,
   commSM32_2chunk_safe putCellWrites sm32C2Init_valid,
   commSM32_2chunk_can_complete putCellWrites sm32C2Init_valid,
   commSM32_2chunk_completes putCellWrites sm32C2Init_valid,
   commSM32_2chunk_implements_all putCellWrites sm32C2Init_valid⟩

/-- Spot-check numeric readback on `P = 32, N_CHUNKS = 2` (col 0 in chunk 0, col 31 end of chunk 0,
col 32 start of chunk 1, col 63 end of chunk 1, plus exterior frame `89`).
For `inp r k c = 2*(r+1)*(k+1) + c`, sum over `r ∈ {0,1}, k ∈ {0,1}` is `(2+4+4+8) + 4*c = 18 + 4*c`
(all BF16-representable across `c ∈ 0..63`). -/
theorem d5_commSM32_2chunk_numeric_readback
    {sched : Schedule} {final : Config (ScaledPC Bool.true)}
    (hrun : Run (scaledLaunch 32 (by decide) Bool.true putCellWrites)
      ((scaledLaunch 32 (by decide) Bool.true putCellWrites).initial sm32C2Init) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (18 : ℝ)) ∧
      final.mem.cell (outCell dst.val 31) = .of .bf16 (some (142 : ℝ)) ∧
      final.mem.cell (outCell dst.val 32) = .of .bf16 (some (146 : ℝ)) ∧
      final.mem.cell (outCell dst.val 63) = .of .bf16 (some (270 : ℝ))) ∧
    final.mem.cell scaledOtherAddr = .of .bf16 (some (89 : ℝ)) := by
  obtain ⟨hout, _, hframe⟩ :=
    (commSM32_2chunk_implements_all putCellWrites sm32C2Init_valid).2 sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨31, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨32, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨63, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · rw [hframe scaledOtherAddr (scaledOtherAddr_not_written 32 Bool.true)]
    rfl

end Scaled

#axiomsClean d5_unified_all_properties
#axiomsClean d5_unified_numeric_readback
#axiomsClean d5_raw_sound_obstructions
#axiomsClean d5_multiChunk2x2_all
#axiomsClean d5_multiChunk2x2_numeric_readback
#axiomsClean d5_commSM32_1chunk_all
#axiomsClean d5_commSM32_2chunk_all
#axiomsClean d5_commSM32_2chunk_numeric_readback

#print_trust_assumptions d5_unified_all_properties
#print_trust_assumptions d5_unified_numeric_readback
#print_trust_assumptions d5_raw_sound_obstructions
#print_trust_assumptions d5_multiChunk2x2_all
#print_trust_assumptions d5_multiChunk2x2_numeric_readback
#print_trust_assumptions d5_commSM32_1chunk_all
#print_trust_assumptions d5_commSM32_2chunk_all
#print_trust_assumptions d5_commSM32_2chunk_numeric_readback

end VeriTile.Tests.Dist.D5RestCompiled
