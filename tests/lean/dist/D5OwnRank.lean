import bench.dist.moe.moe_reduce_ar.Proofs.OwnRank
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Concrete Client for D5 (`moe_reduce_ar`) `ownRank` Companion (`#1794`)

Exercises only public exports (zero `open private`) of
`bench.dist.moe.moe_reduce_ar.Proofs.OwnRank` across all eleven candidate companion
theorems sitting beside unchanged signed `.global` rows `228–238`:

1. **Unified compiled launch (`rows 228–230` companion):** `unifiedLaunchOwnRank`
   (`reach = .ownRank`, both `persistent = false` and `persistent = true`) on concrete
   `uniSampleInputs` / `uniSampleInit` (`gemm_counter = 0`, `gemm_done_flag = 0`,
   `topk_done_flag = 0`, exterior sentinel `73`), instantiating
   `unified_ownRank_implements_all`, `unified_ownRank_completes`, and
   `unified_ownRank_can_complete_from_every_prefix`, and witnessing an actual race-free
   completed run with concrete numeric readback (`out = 9, 19` on both ranks,
   `reduce = 4, 7, 5, 12`, `gemm_counter = 0`, `gemm_done_flag = 1`, sentinel `73`).
2. **Scaled compiled consumer (`rows 231–233` companion):** `scaledLaunchOwnRank`
   (`reach = .ownRank`) at `P = 32, N_CHUNKS = 2` (`N = 64`, `N_per_chunk = 32`,
   `inp r k c = 2 * (r + 1) * (k + 1) + c`, exterior sentinel `89`), instantiating
   `scaled_ownRank_implements_all`, `scaled_ownRank_completes`, and
   `scaled_ownRank_can_complete_from_every_prefix`, and witnessing an actual race-free
   completed run with concrete readback (`cols 0, 31, 32, 63 = 18, 142, 146, 270`,
   sentinel `89`).
3. **Raw `agentProgram` scaled consumer (`rows 234–238` companion):**
   `scaledSourceLaunchOwnRank` (`reach = .ownRank`) at `P = 32, N_CHUNKS = 2` on the
   same concrete `sm32C2Init` with `hw := fun _ _ _ => rfl`, instantiating
   `scaledSource_ownRank_drf`, `scaledSource_ownRank_no_fault`,
   `scaledSource_ownRank_can_complete_from_every_prefix`,
   `scaledSource_ownRank_completes`, and `scaledSource_ownRank_post`, and witnessing an
   actual race-free completed run with concrete readback (`18, 142, 146, 270`,
   sentinel `89`). -/

namespace VeriTile.Tests.D5OwnRank

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.OwnRank
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ### Part 1: Unified compiled launch at `reach := .ownRank` (rows 228–230 companion) -/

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
def uniOtherAddr : Addr := ⟨.global 0, "unrelated_unified_ownrank_buf", 0⟩

theorem uniOtherAddr_not_written : ¬ UnifiedWritten uniOtherAddr := by
  intro h
  rcases h with ⟨_, _, _, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h
     simp [uniOtherAddr, gemmCell, cntCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at hr)

/-- Concrete initial `DistState` satisfying `UnifiedValidInit` with stale sentinels `99`, `77`
and untouched exterior sentinel `73`. -/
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

theorem d5_unified_ownRank_reach (persistent : Bool) :
    (unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites).reach = .ownRank := rfl

theorem d5_unified_ownRank_all (persistent : Bool) :
    SoundLaunch (unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites) ∧
    DRF (unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites) uniSampleInit ∧
    ImplementsAll (unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites) uniSampleInit
      (fun f => unifiedPost uniSampleInputs uniSampleInit f.mem) ∧
    Completes (unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites) uniSampleInit ∧
    CanCompleteFromEveryPrefix (unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites) uniSampleInit :=
  ⟨unified_ownRank_sound persistent uniSampleInputs putCellWrites,
   unified_ownRank_drf persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_ownRank_implements_all persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_ownRank_completes persistent uniSampleInputs putCellWrites uniSampleInit_valid,
   unified_ownRank_can_complete_from_every_prefix persistent uniSampleInputs putCellWrites uniSampleInit_valid⟩

/-- Exhibits an actual race-free completed run of `unifiedLaunchOwnRank` realizing all outputs
`(9, 19)` on both ranks, `symm_reduce_buffer` `(4, 7)` and `(5, 12)`, `gemm_counter = 0`,
`gemm_done_flag_ptr = 1`, and untouched exterior sentinel `73`. -/
theorem d5_unified_ownRank_completed_readback (persistent : Bool) :
    ∃ sched final,
      Run (unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites)
        ((unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites).initial uniSampleInit)
        sched final ∧
      Complete final ∧
      ¬ DataRace (unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites) final.history ∧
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
  obtain ⟨sched, final, hrun, hcomp, hnr⟩ :=
    unified_ownRank_completes persistent uniSampleInputs putCellWrites uniSampleInit_valid
  obtain ⟨hout, hred, _, hflags, hframe⟩ :=
    (unified_ownRank_implements_all persistent uniSampleInputs putCellWrites uniSampleInit_valid).2
      sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnr, fun dst => ⟨?_, ?_⟩, ?_, ?_, ?_, ?_, hflags, ?_⟩
  · have h := hout dst 0; dsimp at h; rw [h, expectedOutput_eq]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hout dst 1; dsimp at h; rw [h, expectedOutput_eq]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hred 0 0; dsimp at h; rw [h]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hred 0 1; dsimp at h; rw [h]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hred 1 0; dsimp at h; rw [h]; norm_num [uniSampleInputs, uniSampleRats]
  · have h := hred 1 1; dsimp at h; rw [h]; norm_num [uniSampleInputs, uniSampleRats]
  · rw [hframe uniOtherAddr uniOtherAddr_not_written]
    simp [uniSampleInit, uniOtherAddr, cntCell, gemmDoneCell, topkDoneCell, reduceCell, outCell]

end Unified

/-! ### Part 2: Scaled compiled & raw `agentProgram` launches at `reach := .ownRank` (rows 231–238) -/

section Scaled

open VeriTile.Bench.MoeReduceAR.ScaledConsumer

/-- Exterior frame address outside all scaled consumer buffers. -/
def scaledOtherAddr : Addr := ⟨.global 0, "unrelated_scaled_ownrank_buf", 0⟩

theorem scaledOtherAddr_not_written (P : Nat) (twoChunks : Bool) :
    ¬ ScaledWritten P twoChunks scaledOtherAddr := by
  intro h
  rcases h with ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h
     simp [scaledOtherAddr, reduceCell, topkDoneCell, outCell] at hr)

/-- Generic valid `ScaledValidInit` constructor with exterior sentinel `89`. -/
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
      | ⟨.global 0, ⟨"unrelated_scaled_ownrank_buf"⟩, 0⟩ => .of .bf16 (some 89)
      | _ => .of .nat 0 }

theorem mkScaledInit_valid {P : Nat} (hP : 0 < P) (twoChunks : Bool) (inp : Inputs P twoChunks) :
    ScaledValidInit P twoChunks inp (mkScaledInit P twoChunks inp) := by
  have hNpos : 0 < totalCols P twoChunks := by
    unfold totalCols chunkCount; split_ifs <;> omega
  refine ⟨rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun r k c => ?_⟩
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

/-- Concrete `P = 32, N_CHUNKS = 2` (`N = 64`, `N_per_chunk = 32`, `16 ∣ 32`) input tensor:
`inp r k c = 2 * (r + 1) * (k + 1) + c` (matching the signed D5 witnesses). -/
noncomputable def sm32C2Inputs : Inputs 32 Bool.true :=
  fun r k c => ((2 * (r.val + 1) * (k.val + 1) + c.val : Nat) : ℝ)

noncomputable def sm32C2Init : DistState := mkScaledInit 32 Bool.true sm32C2Inputs

theorem sm32C2Init_valid : ScaledValidInit 32 Bool.true sm32C2Inputs sm32C2Init :=
  mkScaledInit_valid (by decide) Bool.true sm32C2Inputs

theorem d5_scaled_ownRank_reach :
    (scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites).reach = .ownRank ∧
    (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites).reach = .ownRank :=
  ⟨rfl, rfl⟩

/-- Instantiates all three scaled compiled `ownRank` companion theorems (rows `231–233`)
at `P = 32, N_CHUNKS = 2`. -/
theorem d5_commSM32_2chunk_ownRank_all :
    SoundLaunch (scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites) ∧
    DRF (scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    ImplementsAll (scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites) sm32C2Init
      (fun f => scaledPost 32 Bool.true sm32C2Inputs sm32C2Init f.mem) ∧
    Completes (scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    CanCompleteFromEveryPrefix (scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites) sm32C2Init :=
  ⟨scaled_ownRank_sound 32 (by decide) Bool.true putCellWrites,
   scaled_ownRank_drf 32 (by decide) Bool.true putCellWrites sm32C2Init_valid,
   scaled_ownRank_implements_all 32 (by decide) Bool.true putCellWrites sm32C2Init_valid,
   scaled_ownRank_completes 32 (by decide) Bool.true putCellWrites sm32C2Init_valid,
   scaled_ownRank_can_complete_from_every_prefix 32 (by decide) Bool.true putCellWrites sm32C2Init_valid⟩

/-- Exhibits an actual race-free completed run of `scaledLaunchOwnRank 32 Bool.true` realizing
columns `0, 31, 32, 63 = 18, 142, 146, 270` on both ranks and untouched exterior sentinel `89`. -/
theorem d5_commSM32_2chunk_ownRank_completed_readback :
    ∃ sched final,
      Run (scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites)
        ((scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites).initial sm32C2Init)
        sched final ∧
      Complete final ∧
      ¬ DataRace (scaledLaunchOwnRank 32 (by decide) Bool.true putCellWrites) final.history ∧
      (∀ dst : Fin 2,
        final.mem.cell (outCell dst.val 0) = .of .bf16 (some (18 : ℝ)) ∧
        final.mem.cell (outCell dst.val 31) = .of .bf16 (some (142 : ℝ)) ∧
        final.mem.cell (outCell dst.val 32) = .of .bf16 (some (146 : ℝ)) ∧
        final.mem.cell (outCell dst.val 63) = .of .bf16 (some (270 : ℝ))) ∧
      final.mem.cell scaledOtherAddr = .of .bf16 (some (89 : ℝ)) := by
  obtain ⟨sched, final, hrun, hcomp, hnr⟩ :=
    scaled_ownRank_completes 32 (by decide) Bool.true putCellWrites sm32C2Init_valid
  obtain ⟨hout, _, hframe⟩ :=
    (scaled_ownRank_implements_all 32 (by decide) Bool.true putCellWrites sm32C2Init_valid).2
      sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnr, fun dst => ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨31, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨32, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨63, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · rw [hframe scaledOtherAddr (scaledOtherAddr_not_written 32 Bool.true)]; rfl

/-- Instantiates all five raw `agentProgram` scaled `ownRank` companion theorems (rows `234–238`)
at `P = 32, N_CHUNKS = 2`. -/
theorem d5_commSM32_2chunk_source_ownRank_all :
    DRF (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    (∀ sched final,
      Run (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites)
        ((scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites).initial sm32C2Init)
        sched final →
      ¬ Fault (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    Completes (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites) sm32C2Init ∧
    (∀ sched final,
      Run (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites)
        ((scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites).initial sm32C2Init)
        sched final →
      Complete final → scaledPost 32 Bool.true sm32C2Inputs sm32C2Init final.mem) :=
  ⟨scaledSource_ownRank_drf 32 (by decide) Bool.true putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid,
   scaledSource_ownRank_no_fault 32 (by decide) Bool.true putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid,
   scaledSource_ownRank_can_complete_from_every_prefix 32 (by decide) Bool.true putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid,
   scaledSource_ownRank_completes 32 (by decide) Bool.true putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid,
   scaledSource_ownRank_post 32 (by decide) Bool.true putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid⟩

/-- Exhibits an actual race-free completed run of raw `scaledSourceLaunchOwnRank 32 Bool.true`
realizing columns `0, 31, 32, 63 = 18, 142, 146, 270` on both ranks and untouched exterior sentinel `89`. -/
theorem d5_commSM32_2chunk_source_ownRank_completed_readback :
    ∃ sched final,
      Run (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites)
        ((scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites).initial sm32C2Init)
        sched final ∧
      Complete final ∧
      ¬ DataRace (scaledSourceLaunchOwnRank 32 (by decide) Bool.true putCellWrites) final.history ∧
      (∀ dst : Fin 2,
        final.mem.cell (outCell dst.val 0) = .of .bf16 (some (18 : ℝ)) ∧
        final.mem.cell (outCell dst.val 31) = .of .bf16 (some (142 : ℝ)) ∧
        final.mem.cell (outCell dst.val 32) = .of .bf16 (some (146 : ℝ)) ∧
        final.mem.cell (outCell dst.val 63) = .of .bf16 (some (270 : ℝ))) ∧
      final.mem.cell scaledOtherAddr = .of .bf16 (some (89 : ℝ)) := by
  obtain ⟨sched, final, hrun, hcomp, hnr⟩ :=
    scaledSource_ownRank_completes 32 (by decide) Bool.true putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid
  obtain ⟨hout, _, hframe⟩ :=
    scaledSource_ownRank_post 32 (by decide) Bool.true putCellWrites (fun _ _ _ => rfl) sm32C2Init_valid
      sched final hrun hcomp
  refine ⟨sched, final, hrun, hcomp, hnr, fun dst => ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨31, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨32, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · have h := hout dst ⟨63, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [sm32C2Inputs]
  · rw [hframe scaledOtherAddr (scaledOtherAddr_not_written 32 Bool.true)]; rfl

end Scaled

/-! ### Axiom audits on all client theorems -/

#axiomsClean d5_unified_ownRank_reach
#axiomsClean d5_unified_ownRank_all
#axiomsClean d5_unified_ownRank_completed_readback
#axiomsClean d5_scaled_ownRank_reach
#axiomsClean d5_commSM32_2chunk_ownRank_all
#axiomsClean d5_commSM32_2chunk_ownRank_completed_readback
#axiomsClean d5_commSM32_2chunk_source_ownRank_all
#axiomsClean d5_commSM32_2chunk_source_ownRank_completed_readback

end VeriTile.Tests.D5OwnRank

/-! ### Pinned trust prints on all client theorems -/

/--
info: Trust assumptions used by VeriTile.Tests.D5OwnRank.d5_unified_ownRank_reach:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D5OwnRank.d5_unified_ownRank_reach

/--
info: Trust assumptions used by VeriTile.Tests.D5OwnRank.d5_unified_ownRank_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D5OwnRank.d5_unified_ownRank_all

/--
info: Trust assumptions used by VeriTile.Tests.D5OwnRank.d5_unified_ownRank_completed_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D5OwnRank.d5_unified_ownRank_completed_readback

/--
info: Trust assumptions used by VeriTile.Tests.D5OwnRank.d5_scaled_ownRank_reach:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D5OwnRank.d5_scaled_ownRank_reach

/--
info: Trust assumptions used by VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_ownRank_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_ownRank_all

/--
info: Trust assumptions used by VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_ownRank_completed_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_ownRank_completed_readback

/--
info: Trust assumptions used by VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_all

/--
info: Trust assumptions used by VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_completed_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_completed_readback

/-! ### Pinned trust prints on all eleven qualified candidate theorems -/

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post
