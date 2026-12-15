import bench.dist.moe.moe_reduce_ar.Proofs.ScaledRawTransfer
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 Scaled Raw `agentProgram` Lockstep Transfer (`#188`)

Exercises only public exports (zero `open private`) of `ScaledRawTransfer` and `ScaledConsumer`
directly on the raw `agentProgram` launch `scaledSourceLaunch P hP twoChunks putCellWrites`:

1. **`P = 2, N_CHUNKS = 2`** (`mc2x2Init`): instantiates `multiChunk2x2_source_{drf,no_fault,
   can_complete,completes,post}` and verifies concrete numeric S7.3 readback across both chunks
   (`cols 0, 1, 2, 3 = 15, 26, 37, 48`) plus exterior sentinel `89` on every completed run of
   raw `scaledSourceLaunch 2`.
2. **`P = 32, N_CHUNKS = 1`** (`sm32C1Init`, `NUM_COMM_SM = 32`, `N = 32`): instantiates
   `commSM32_1chunk_source_{drf,no_fault,can_complete,completes,post}` and verifies concrete
   numeric S7.3 readback (`cols 0, 31 = 9, 133`) plus exterior sentinel `89` on every completed
   run of raw `scaledSourceLaunch 32 (by decide) Bool.false`.
3. **`P = 32, N_CHUNKS = 2`** (`sm32C2Init`, `NUM_COMM_SM = 32`, `N = 64`): instantiates
   `commSM32_2chunk_source_{drf,no_fault,can_complete,completes,post}` and verifies concrete
   numeric S7.3 readback across both chunks (`cols 0, 31, 32, 63 = 9, 133, 137, 261`) plus
   exterior sentinel `89` on every completed run of raw `scaledSourceLaunch 32 (by decide) Bool.true`. -/

namespace VeriTile.Tests.Dist.D5ScaledRawTransfer

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.ScaledRawTransfer
open VeriTile.Tests.FetchAddObservation (putCellWrites)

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

/-! ### Part 1: `P = 2, N_CHUNKS = 2` on raw `scaledSourceLaunch` -/

/-- Concrete 4-column (`P = 2, N_CHUNKS = 2`) asymmetric inputs:
expected allreduce outputs across both chunks (cols 0..3): `(15, 26, 37, 48)`. -/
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

theorem d5_multiChunk2x2_source_all :
    DRF (scaledSourceLaunch 2 (by decide) Bool.true putCellWrites) mc2x2Init ∧
    (∀ sched final,
      Run (scaledSourceLaunch 2 (by decide) Bool.true putCellWrites)
        ((scaledSourceLaunch 2 (by decide) Bool.true putCellWrites).initial mc2x2Init) sched final →
      ¬ Fault (scaledSourceLaunch 2 (by decide) Bool.true putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (scaledSourceLaunch 2 (by decide) Bool.true putCellWrites) mc2x2Init ∧
    Completes (scaledSourceLaunch 2 (by decide) Bool.true putCellWrites) mc2x2Init ∧
    (∀ sched final,
      Run (scaledSourceLaunch 2 (by decide) Bool.true putCellWrites)
        ((scaledSourceLaunch 2 (by decide) Bool.true putCellWrites).initial mc2x2Init) sched final →
      Complete final → scaledPost 2 Bool.true mc2x2Inputs mc2x2Init final.mem) :=
  ⟨multiChunk2x2_source_drf putCellWrites (fun _ _ _ => rfl) mc2x2Init_valid,
   multiChunk2x2_source_no_fault putCellWrites (fun _ _ _ => rfl) mc2x2Init_valid,
   multiChunk2x2_source_can_complete putCellWrites (fun _ _ _ => rfl) mc2x2Init_valid,
   multiChunk2x2_source_completes putCellWrites (fun _ _ _ => rfl) mc2x2Init_valid,
   multiChunk2x2_source_post putCellWrites (fun _ _ _ => rfl) mc2x2Init_valid⟩

/-- Concrete numeric S7.3 readback across BOTH chunks (`cols 0..3 = 15, 26, 37, 48`) plus
exterior sentinel `89` directly on every completed run of raw `scaledSourceLaunch 2`. -/
theorem d5_multiChunk2x2_source_numeric_readback
    {sched : Schedule} {final : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (hrun : Run (scaledSourceLaunch 2 (by decide) Bool.true putCellWrites)
      ((scaledSourceLaunch 2 (by decide) Bool.true putCellWrites).initial mc2x2Init) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (15 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (26 : ℝ)) ∧
      final.mem.cell (outCell dst.val 2) = .of .bf16 (some (37 : ℝ)) ∧
      final.mem.cell (outCell dst.val 3) = .of .bf16 (some (48 : ℝ))) ∧
    final.mem.cell scaledOtherAddr = .of .bf16 (some (89 : ℝ)) := by
  obtain ⟨hout, _, hframe⟩ :=
    multiChunk2x2_source_post putCellWrites (fun _ _ _ => rfl) mc2x2Init_valid sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [mc2x2Inputs, mc2x2Rats]; norm_num
  · have h := hout dst ⟨1, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [mc2x2Inputs, mc2x2Rats]; norm_num
  · have h := hout dst ⟨2, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [mc2x2Inputs, mc2x2Rats]; norm_num
  · have h := hout dst ⟨3, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [mc2x2Inputs, mc2x2Rats]; norm_num
  · rw [hframe scaledOtherAddr (scaledOtherAddr_not_written 2 Bool.true)]
    rfl

/-! ### Part 2: `P = 32, N_CHUNKS = 1` on raw `scaledSourceLaunch` -/

noncomputable def sm32C1Inputs : Inputs 32 Bool.false :=
  fun r k c => (((r.val + 1) * (k.val + 1) + c.val : Nat) : ℝ)

noncomputable def sm32C1Init : DistState := mkScaledInit 32 Bool.false sm32C1Inputs

theorem sm32C1Init_valid : ScaledValidInit 32 Bool.false sm32C1Inputs sm32C1Init :=
  mkScaledInit_valid (by decide) Bool.false sm32C1Inputs

theorem d5_commSM32_1chunk_source_all :
    DRF (scaledSourceLaunch 32 (by decide) Bool.false putCellWrites) sm32C1Init ∧
    (∀ sched final,
      Run (scaledSourceLaunch 32 (by decide) Bool.false putCellWrites)
        ((scaledSourceLaunch 32 (by decide) Bool.false putCellWrites).initial sm32C1Init) sched final →
      ¬ Fault (scaledSourceLaunch 32 (by decide) Bool.false putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (scaledSourceLaunch 32 (by decide) Bool.false putCellWrites) sm32C1Init ∧
    Completes (scaledSourceLaunch 32 (by decide) Bool.false putCellWrites) sm32C1Init ∧
    (∀ sched final,
      Run (scaledSourceLaunch 32 (by decide) Bool.false putCellWrites)
        ((scaledSourceLaunch 32 (by decide) Bool.false putCellWrites).initial sm32C1Init) sched final →
      Complete final → scaledPost 32 Bool.false sm32C1Inputs sm32C1Init final.mem) :=
  ⟨commSM32_1chunk_source_drf putCellWrites (fun _ _ _ => rfl) sm32C1Init_valid,
   commSM32_1chunk_source_no_fault putCellWrites (fun _ _ _ => rfl) sm32C1Init_valid,
   commSM32_1chunk_source_can_complete putCellWrites (fun _ _ _ => rfl) sm32C1Init_valid,
   commSM32_1chunk_source_completes putCellWrites (fun _ _ _ => rfl) sm32C1Init_valid,
   commSM32_1chunk_source_post putCellWrites (fun _ _ _ => rfl) sm32C1Init_valid⟩

/-- Concrete numeric S7.3 readback on `P = 32, N_CHUNKS = 1` (`cols 0, 31 = 9, 133`) plus
exterior sentinel `89` directly on every completed run of raw `scaledSourceLaunch 32`. -/
theorem d5_commSM32_1chunk_source_numeric_readback
    {sched : Schedule} {final : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (hrun : Run (scaledSourceLaunch 32 (by decide) Bool.false putCellWrites)
      ((scaledSourceLaunch 32 (by decide) Bool.false putCellWrites).initial sm32C1Init) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (9 : ℝ)) ∧
      final.mem.cell (outCell dst.val 31) = .of .bf16 (some (133 : ℝ))) ∧
    final.mem.cell scaledOtherAddr = .of .bf16 (some (89 : ℝ)) := by
  obtain ⟨hout, _, hframe⟩ :=
    commSM32_1chunk_source_post putCellWrites (fun _ _ _ => rfl) sm32C1Init_valid sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_⟩, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C1Inputs]
  · have h := hout dst ⟨31, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C1Inputs]
  · rw [hframe scaledOtherAddr (scaledOtherAddr_not_written 32 Bool.false)]
    rfl

/-! ### Part 3: `P = 32, N_CHUNKS = 2` on raw `scaledSourceLaunch` -/

noncomputable def sm32C2Inputs : Inputs 32 Bool.true :=
  fun r k c => ((2 * (r.val + 1) * (k.val + 1) + c.val : Nat) : ℝ)

noncomputable def sm32C2Init : DistState := mkScaledInit 32 Bool.true sm32C2Inputs

theorem sm32C2Init_valid : ScaledValidInit 32 Bool.true sm32C2Inputs sm32C2Init :=
  mkScaledInit_valid (by decide) Bool.true sm32C2Inputs

theorem d5_commSM32_2chunk_source_all :
    DRF (scaledSourceLaunch 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    (∀ sched final,
      Run (scaledSourceLaunch 32 (by decide) Bool.true putCellWrites)
        ((scaledSourceLaunch 32 (by decide) Bool.true putCellWrites).initial sm32C2Init) sched final →
      ¬ Fault (scaledSourceLaunch 32 (by decide) Bool.true putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (scaledSourceLaunch 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    Completes (scaledSourceLaunch 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    (∀ sched final,
      Run (scaledSourceLaunch 32 (by decide) Bool.true putCellWrites)
        ((scaledSourceLaunch 32 (by decide) Bool.true putCellWrites).initial sm32C2Init) sched final →
      Complete final → scaledPost 32 Bool.true sm32C2Inputs sm32C2Init final.mem) :=
  ⟨commSM32_2chunk_source_drf putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid,
   commSM32_2chunk_source_no_fault putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid,
   commSM32_2chunk_source_can_complete putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid,
   commSM32_2chunk_source_completes putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid,
   commSM32_2chunk_source_post putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid⟩

/-- Concrete numeric S7.3 readback across BOTH chunks on `P = 32, N_CHUNKS = 2`
(`cols 0, 31, 32, 63 = 18, 142, 146, 270`, all BF16-representable) plus exterior sentinel `89`
directly on every completed run of raw `scaledSourceLaunch 32`. -/
theorem d5_commSM32_2chunk_source_numeric_readback
    {sched : Schedule} {final : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (hrun : Run (scaledSourceLaunch 32 (by decide) Bool.true putCellWrites)
      ((scaledSourceLaunch 32 (by decide) Bool.true putCellWrites).initial sm32C2Init) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (18 : ℝ)) ∧
      final.mem.cell (outCell dst.val 31) = .of .bf16 (some (142 : ℝ)) ∧
      final.mem.cell (outCell dst.val 32) = .of .bf16 (some (146 : ℝ)) ∧
      final.mem.cell (outCell dst.val 63) = .of .bf16 (some (270 : ℝ))) ∧
    final.mem.cell scaledOtherAddr = .of .bf16 (some (89 : ℝ)) := by
  obtain ⟨hout, _, hframe⟩ :=
    commSM32_2chunk_source_post putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨31, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨32, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨63, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · rw [hframe scaledOtherAddr (scaledOtherAddr_not_written 32 Bool.true)]
    rfl

#axiomsClean d5_multiChunk2x2_source_all
#axiomsClean d5_multiChunk2x2_source_numeric_readback
#axiomsClean d5_commSM32_1chunk_source_all
#axiomsClean d5_commSM32_1chunk_source_numeric_readback
#axiomsClean d5_commSM32_2chunk_source_all
#axiomsClean d5_commSM32_2chunk_source_numeric_readback

#print_trust_assumptions d5_multiChunk2x2_source_all
#print_trust_assumptions d5_multiChunk2x2_source_numeric_readback
#print_trust_assumptions d5_commSM32_1chunk_source_all
#print_trust_assumptions d5_commSM32_1chunk_source_numeric_readback
#print_trust_assumptions d5_commSM32_2chunk_source_all
#print_trust_assumptions d5_commSM32_2chunk_source_numeric_readback

end VeriTile.Tests.Dist.D5ScaledRawTransfer
