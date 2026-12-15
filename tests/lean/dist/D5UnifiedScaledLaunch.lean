import bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledRawTransfer
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 Unified Parametric `P`-CTA Producer + Consumer Launch (`Refs #1517`)

Exercises ONLY public exports (zero `open private`) of `UnifiedScaledLaunch`, `UnifiedScaledProofs`,
and `UnifiedScaledRawTransfer` where initial **`gemm_done_flag_ptr` is `0`** (NOT preset to `1`):

1. **`P = 2, N_CHUNKS = 2`** (`u2x2Init`, `N = 4`, `persistent ∈ {false, true}`): guarded 6-part
   judgment (`Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`) + raw `agentProgram`
   lockstep transfer (`DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, `unifiedScaledPost`)
   + concrete BF16-exact numeric readbacks (`cols 0..3 = 18, 32, 46, 60`, `gemm_counter = 0`,
   `gemm_done_flag_ptr = 1`, exterior sentinel `73`).
2. **`P = 32, N_CHUNKS = 1`** (`u32C1Init`, `NUM_COMM_SM = 32`, `N = 32`): guarded + raw transfer
   + concrete BF16-exact numeric readbacks (`cols 0, 31 = 9, 133`, `gemm_counter = 0`,
   `gemm_done_flag_ptr = 1`, exterior sentinel `73`).
3. **`P = 32, N_CHUNKS = 2`** (`u32C2Init`, `NUM_COMM_SM = 32`, `N = 64`, `persistent ∈ {false, true}`):
   explicit proof that `gemm_done_flag_ptr` starts at `0`, guarded 6-part judgment, raw `agentProgram`
   transfer, and concrete BF16-exact numeric readbacks across both chunks (`cols 0, 31, 32, 63 =
   9, 133, 13, 137`, local sums, producer GEMM tiles, `gemm_counter = 0`, `gemm_done_flag_ptr = 1`,
   exterior sentinel `73`). Every input, intermediate sum, and output is an exact integer in `[1, 137]`.
4. **Must-fail negatives at `P = 32, N_CHUNKS = 2`** on `u32C2Init`:
   - `d5_unified32_2chunk_dropped_notify_blocks`: dropping producer `gemm_done_flag_ptr` release
     prevents completion (`¬ Completes`) from `gemm_done_flag_ptr = 0`.
   - `d5_unified32_2chunk_unrepaired_counter_races`: reverting producer `gemm_counter` from `.gpu .acqRel`
     to release-only `.gpu .release` breaks `DRF` via an explicit 9-step `DataRace`. -/

namespace VeriTile.Tests.Dist.D5UnifiedScaledLaunch

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
open VeriTile.Bench.MoeReduceAR.UnifiedScaledRawTransfer
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-- Exterior frame address outside all unified producer + consumer buffers. -/
def unifiedOtherAddr : Addr := ⟨.global 0, "unrelated_unified_buf", 0⟩

theorem unifiedOtherAddr_not_written (P : Nat) (twoChunks : Bool) :
    ¬ UnifiedScaledWritten P twoChunks unifiedOtherAddr := by
  intro h
  rcases h with ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ |
      ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h
     simp [unifiedOtherAddr, gemmCell, cntCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at hr)

/-- Generic constructor of a valid `UnifiedScaledValidInit` `DistState` for any `(P, twoChunks, inp)`:
- `gemm_done_flag_ptr[ch]` starts at **`0`** (NOT preset to `1`);
- `gemm_counter[ch] = 0` and `topk_done_ptr[ch] = 0`;
- `grouped_gemm_out_ptr`, `symm_reduce_buffer`, `symm_output_buffer` hold stale BF16 sentinels (`17`, `23`, `31`);
- `unrelated_unified_buf` holds exterior BF16 sentinel `73`. -/
noncomputable def mkUnifiedScaledInit (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, _⟩ => ⟨scaledInitRegs P twoChunks r, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩
      | .thread ⟨r, [pid]⟩ 0 0 =>
        if hr : r < 2 then
          match decodeProdPid P twoChunks pid with
          | some (ch, k) => ⟨prodInitRegs P twoChunks inp ⟨r, hr⟩ ch k, fun _ _ => 0, fun _ => 1⟩
          | none => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
        else ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      match q with
      | ⟨.global _, ⟨"gemm_counter"⟩, _⟩ => .of .nat 0
      | ⟨.global _, ⟨"gemm_done_flag_ptr"⟩, _⟩ => .of .nat 0
      | ⟨.global _, ⟨"topk_done_ptr"⟩, _⟩ => .of .nat 0
      | ⟨.global _, ⟨"grouped_gemm_out_ptr"⟩, _⟩ => .of .bf16 (some 17)
      | ⟨.global _, ⟨"symm_reduce_buffer"⟩, _⟩ => .of .bf16 (some 23)
      | ⟨.global _, ⟨"symm_output_buffer"⟩, _⟩ => .of .bf16 (some 31)
      | ⟨.global 0, ⟨"unrelated_unified_buf"⟩, 0⟩ => .of .bf16 (some 73)
      | _ => .of .nat 0 }

theorem mkUnifiedScaledInit_valid (P : Nat) (twoChunks : Bool) (inp : Inputs P twoChunks) :
    UnifiedScaledValidInit P twoChunks inp (mkUnifiedScaledInit P twoChunks inp) := by
  refine ⟨rfl, fun r p => rfl, fun r ch k => ?_, fun r ch => rfl, fun r ch => rfl, fun r ch => rfl⟩
  unfold mkUnifiedScaledInit prod
  dsimp only
  rw [dif_pos r.isLt, decodeProdPid_spec]

/-! ### Part 1: `P = 2, N_CHUNKS = 2` (`N = 4`), guarded + raw transfer -/

/-- Concrete BF16-exact 4-column (`P = 2, N_CHUNKS = 2`) inputs:
all inputs ∈ `[1, 40]`, local sums ∈ `[6, 48]`, final outputs = `(18, 32, 46, 60)` ⊆ `[0, 256]`. -/
def u2x2Nats (r k : Fin 2) (c : Fin 4) : Nat :=
  match r.val, k.val, c.val with
  | 0, 0, n => n + 1
  | 0, 1, n => n + 5
  | 1, 0, n => 10 * (n + 1)
  | _, _, n => 2 * (n + 1)

noncomputable def u2x2Inputs : Inputs 2 Bool.true :=
  fun r k c => (u2x2Nats r k c : ℝ)

noncomputable def u2x2Init : DistState := mkUnifiedScaledInit 2 Bool.true u2x2Inputs

theorem u2x2Init_valid : UnifiedScaledValidInit 2 Bool.true u2x2Inputs u2x2Init :=
  mkUnifiedScaledInit_valid 2 Bool.true u2x2Inputs

theorem d5_unified2x2_2chunk_guarded_all (persistent : Bool) :
    Safe (unifiedScaledLaunch 2 (by decide) Bool.true persistent putCellWrites) u2x2Init ∧
    CanCompleteFromEveryPrefix (unifiedScaledLaunch 2 (by decide) Bool.true persistent putCellWrites) u2x2Init ∧
    Completes (unifiedScaledLaunch 2 (by decide) Bool.true persistent putCellWrites) u2x2Init ∧
    ImplementsAll (unifiedScaledLaunch 2 (by decide) Bool.true persistent putCellWrites) u2x2Init
      (fun f => unifiedScaledPost 2 Bool.true u2x2Inputs u2x2Init f.mem) :=
  ⟨unified2x2_2chunk_safe persistent putCellWrites u2x2Init_valid,
   unified2x2_2chunk_can_complete persistent putCellWrites u2x2Init_valid,
   unified2x2_2chunk_completes persistent putCellWrites u2x2Init_valid,
   unified2x2_2chunk_implements_all persistent putCellWrites u2x2Init_valid⟩

theorem d5_unified2x2_2chunk_source_all (persistent : Bool) :
    DRF (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites) u2x2Init ∧
    (∀ sched final,
      Run (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites)
        ((unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites).initial u2x2Init) sched final →
      ¬ Fault (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites) u2x2Init ∧
    Completes (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites) u2x2Init ∧
    (∀ sched final,
      Run (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites)
        ((unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites).initial u2x2Init) sched final →
      Complete final → unifiedScaledPost 2 Bool.true u2x2Inputs u2x2Init final.mem) :=
  ⟨unified2x2_2chunk_source_drf persistent putCellWrites (fun _ _ _ => rfl) u2x2Init_valid,
   unifiedScaledSource_no_fault 2 (by decide) Bool.true persistent putCellWrites (fun _ _ _ => rfl) u2x2Init_valid,
   unifiedScaledSource_can_complete_from_every_prefix 2 (by decide) Bool.true persistent putCellWrites
     (fun _ _ _ => rfl) u2x2Init_valid,
   unified2x2_2chunk_source_completes persistent putCellWrites (fun _ _ _ => rfl) u2x2Init_valid,
   unified2x2_2chunk_source_post persistent putCellWrites (fun _ _ _ => rfl) u2x2Init_valid⟩

/-- Concrete numeric readback across BOTH chunks (`cols 0..3 = 18, 32, 46, 60`), producer counter
reset (`0`), producer notification (`1` from initial `0`), and exterior sentinel `73` on every
completed run of raw `unifiedScaledSourceLaunch 2`. -/
theorem d5_unified2x2_2chunk_source_numeric_readback (persistent : Bool)
    {sched : Schedule} {final : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (hrun : Run (unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites)
      ((unifiedScaledSourceLaunch 2 (by decide) Bool.true persistent putCellWrites).initial u2x2Init) sched final)
    (hcomp : Complete final) :
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)), u2x2Init.cell (gemmDoneCell r.val ch.val) = .of .nat 0) ∧
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (18 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (32 : ℝ)) ∧
      final.mem.cell (outCell dst.val 2) = .of .bf16 (some (46 : ℝ)) ∧
      final.mem.cell (outCell dst.val 3) = .of .bf16 (some (60 : ℝ))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      final.mem.cell (cntCell r.val ch.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell unifiedOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, _, _, hflags, hframe⟩ :=
    unified2x2_2chunk_source_post persistent putCellWrites (fun _ _ _ => rfl) u2x2Init_valid sched final hrun hcomp
  refine ⟨fun r ch => rfl, fun dst => ⟨?_, ?_, ?_, ?_⟩, hflags, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [u2x2Inputs, u2x2Nats]; norm_num
  · have h := hout dst ⟨1, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [u2x2Inputs, u2x2Nats]; norm_num
  · have h := hout dst ⟨2, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [u2x2Inputs, u2x2Nats]; norm_num
  · have h := hout dst ⟨3, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; simp [u2x2Inputs, u2x2Nats]; norm_num
  · rw [hframe unifiedOtherAddr (unifiedOtherAddr_not_written 2 Bool.true)]; rfl

/-! ### Part 2: `P = 32, N_CHUNKS = 1` (`NUM_COMM_SM = 32`, `N = 32`), guarded + raw transfer -/

/-- Concrete BF16-exact 32-column inputs: all inputs ∈ `[1, 35]`, local sums ∈ `[3, 68]`,
final outputs ∈ `[9, 133]` ⊆ `[0, 256]`. -/
noncomputable def u32C1Inputs : Inputs 32 Bool.false :=
  fun r k c => (((r.val + 1) * (k.val + 1) + c.val : Nat) : ℝ)

noncomputable def u32C1Init : DistState := mkUnifiedScaledInit 32 Bool.false u32C1Inputs

theorem u32C1Init_valid : UnifiedScaledValidInit 32 Bool.false u32C1Inputs u32C1Init :=
  mkUnifiedScaledInit_valid 32 Bool.false u32C1Inputs

theorem d5_unified32_1chunk_guarded_all (persistent : Bool) :
    Safe (unifiedScaledLaunch 32 (by decide) Bool.false persistent putCellWrites) u32C1Init ∧
    CanCompleteFromEveryPrefix (unifiedScaledLaunch 32 (by decide) Bool.false persistent putCellWrites) u32C1Init ∧
    Completes (unifiedScaledLaunch 32 (by decide) Bool.false persistent putCellWrites) u32C1Init ∧
    ImplementsAll (unifiedScaledLaunch 32 (by decide) Bool.false persistent putCellWrites) u32C1Init
      (fun f => unifiedScaledPost 32 Bool.false u32C1Inputs u32C1Init f.mem) :=
  ⟨unified32_1chunk_safe persistent putCellWrites u32C1Init_valid,
   unified32_1chunk_can_complete persistent putCellWrites u32C1Init_valid,
   unified32_1chunk_completes persistent putCellWrites u32C1Init_valid,
   unified32_1chunk_implements_all persistent putCellWrites u32C1Init_valid⟩

theorem d5_unified32_1chunk_source_all (persistent : Bool) :
    DRF (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites) u32C1Init ∧
    (∀ sched final,
      Run (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites)
        ((unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites).initial u32C1Init) sched final →
      ¬ Fault (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites) u32C1Init ∧
    Completes (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites) u32C1Init ∧
    (∀ sched final,
      Run (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites)
        ((unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites).initial u32C1Init) sched final →
      Complete final → unifiedScaledPost 32 Bool.false u32C1Inputs u32C1Init final.mem) :=
  ⟨unified32_1chunk_source_drf persistent putCellWrites (fun _ _ _ => rfl) u32C1Init_valid,
   unifiedScaledSource_no_fault 32 (by decide) Bool.false persistent putCellWrites (fun _ _ _ => rfl) u32C1Init_valid,
   unifiedScaledSource_can_complete_from_every_prefix 32 (by decide) Bool.false persistent putCellWrites
     (fun _ _ _ => rfl) u32C1Init_valid,
   unified32_1chunk_source_completes persistent putCellWrites (fun _ _ _ => rfl) u32C1Init_valid,
   unified32_1chunk_source_post persistent putCellWrites (fun _ _ _ => rfl) u32C1Init_valid⟩

theorem d5_unified32_1chunk_source_numeric_readback (persistent : Bool)
    {sched : Schedule} {final : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (hrun : Run (unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites)
      ((unifiedScaledSourceLaunch 32 (by decide) Bool.false persistent putCellWrites).initial u32C1Init) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (9 : ℝ)) ∧
      final.mem.cell (outCell dst.val 31) = .of .bf16 (some (133 : ℝ))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.false)),
      final.mem.cell (cntCell r.val ch.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell unifiedOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, _, _, hflags, hframe⟩ :=
    unified32_1chunk_source_post persistent putCellWrites (fun _ _ _ => rfl) u32C1Init_valid sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_⟩, hflags, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [u32C1Inputs]
  · have h := hout dst ⟨31, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [u32C1Inputs]
  · rw [hframe unifiedOtherAddr (unifiedOtherAddr_not_written 32 Bool.false)]; rfl

/-! ### Part 3: `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32`, `N = 64`), guarded + raw transfer -/

/-- Concrete BF16-exact 64-column (`P = 32, N_CHUNKS = 2`) inputs:
- all inputs ∈ `[1, 36]`,
- all local top-k sums ∈ `[3, 70]`,
- all final allreduce outputs ∈ `[9, 137]` ⊆ `[0, 256]` (100% exact BF16 integers),
- chunk 0 (`cols 0..31`: outputs `9..133`) and chunk 1 (`cols 32..63`: outputs `13..137`) are distinct. -/
noncomputable def u32C2Inputs : Inputs 32 Bool.true :=
  fun r k c => (((r.val + 1) * (k.val + 1) + c.val % 32 + c.val / 32 : Nat) : ℝ)

noncomputable def u32C2Init : DistState := mkUnifiedScaledInit 32 Bool.true u32C2Inputs

theorem u32C2Init_valid : UnifiedScaledValidInit 32 Bool.true u32C2Inputs u32C2Init :=
  mkUnifiedScaledInit_valid 32 Bool.true u32C2Inputs

/-- Witness that initial `gemm_done_flag_ptr` is `0` (NOT preset to `1`) across all ranks and chunks. -/
theorem d5_unified32_2chunk_init_flag_zero :
    ∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      u32C2Init.cell (gemmDoneCell r.val ch.val) = .of .nat 0 ∧
      u32C2Init.cell (cntCell r.val ch.val) = .of .nat 0 ∧
      u32C2Init.cell (topkDoneCell r.val ch.val) = .of .nat 0 :=
  fun _ _ => ⟨rfl, rfl, rfl⟩

theorem d5_unified32_2chunk_guarded_all (persistent : Bool) :
    Safe (unifiedScaledLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init ∧
    CanCompleteFromEveryPrefix (unifiedScaledLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init ∧
    Completes (unifiedScaledLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init ∧
    ImplementsAll (unifiedScaledLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init
      (fun f => unifiedScaledPost 32 Bool.true u32C2Inputs u32C2Init f.mem) :=
  ⟨unified32_2chunk_safe persistent putCellWrites u32C2Init_valid,
   unified32_2chunk_can_complete persistent putCellWrites u32C2Init_valid,
   unified32_2chunk_completes persistent putCellWrites u32C2Init_valid,
   unified32_2chunk_implements_all persistent putCellWrites u32C2Init_valid⟩

theorem d5_unified32_2chunk_source_all (persistent : Bool) :
    DRF (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init ∧
    (∀ sched final,
      Run (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites)
        ((unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites).initial u32C2Init) sched final →
      ¬ Fault (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites) final) ∧
    CanCompleteFromEveryPrefix (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init ∧
    Completes (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init ∧
    (∀ sched final,
      Run (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites)
        ((unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites).initial u32C2Init) sched final →
      Complete final → unifiedScaledPost 32 Bool.true u32C2Inputs u32C2Init final.mem) :=
  ⟨unified32_2chunk_source_drf persistent putCellWrites (fun _ _ _ => rfl) u32C2Init_valid,
   unified32_2chunk_source_no_fault persistent putCellWrites (fun _ _ _ => rfl) u32C2Init_valid,
   unified32_2chunk_source_can_complete persistent putCellWrites (fun _ _ _ => rfl) u32C2Init_valid,
   unified32_2chunk_source_completes persistent putCellWrites (fun _ _ _ => rfl) u32C2Init_valid,
   unified32_2chunk_source_post persistent putCellWrites (fun _ _ _ => rfl) u32C2Init_valid⟩

/-- Concrete BF16-exact numeric readback across BOTH chunks on `P = 32, N_CHUNKS = 2`
(`cols 0, 31, 32, 63 = 9, 133, 13, 137`), local sums, producer GEMM tiles, `gemm_counter = 0`,
`gemm_done_flag_ptr = 1` (progressed from `0`), and exterior sentinel `73` directly on every
completed run of raw `unifiedScaledSourceLaunch 32`. -/
theorem d5_unified32_2chunk_source_numeric_readback (persistent : Bool)
    {sched : Schedule} {final : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (hrun : Run (unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites)
      ((unifiedScaledSourceLaunch 32 (by decide) Bool.true persistent putCellWrites).initial u32C2Init) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (9 : ℝ)) ∧
      final.mem.cell (outCell dst.val 31) = .of .bf16 (some (133 : ℝ)) ∧
      final.mem.cell (outCell dst.val 32) = .of .bf16 (some (13 : ℝ)) ∧
      final.mem.cell (outCell dst.val 63) = .of .bf16 (some (137 : ℝ))) ∧
    final.mem.cell (reduceCell 0 0) = .of .bf16 (some (3 : ℝ)) ∧
    final.mem.cell (reduceCell 1 63) = .of .bf16 (some (70 : ℝ)) ∧
    final.mem.cell (gemmCell 32 Bool.true 0 0 0) = .of .bf16 (some (1 : ℝ)) ∧
    final.mem.cell (gemmCell 32 Bool.true 1 1 63) = .of .bf16 (some (36 : ℝ)) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      final.mem.cell (cntCell r.val ch.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell unifiedOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, hred, hgemm, hflags, hframe⟩ :=
    unified32_2chunk_source_post persistent putCellWrites (fun _ _ _ => rfl) u32C2Init_valid sched final hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, hflags, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [u32C2Inputs]
  · have h := hout dst ⟨31, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [u32C2Inputs]
  · have h := hout dst ⟨32, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [u32C2Inputs]
  · have h := hout dst ⟨63, by decide⟩; dsimp at h; rw [h, expectedOutput_eq]; norm_num [u32C2Inputs]
  · have h := hred 0 ⟨0, by decide⟩; dsimp at h; rw [h]; norm_num [u32C2Inputs]
  · have h := hred 1 ⟨63, by decide⟩; dsimp at h; rw [h]; norm_num [u32C2Inputs]
  · have h := hgemm 0 0 ⟨0, by decide⟩; dsimp at h; rw [h]; norm_num [u32C2Inputs]
  · have h := hgemm 1 1 ⟨63, by decide⟩; dsimp at h; rw [h]; norm_num [u32C2Inputs]
  · rw [hframe unifiedOtherAddr (unifiedOtherAddr_not_written 32 Bool.true)]; rfl

/-! ### Part 4: Concrete `P = 32, N_CHUNKS = 2` Must-Fail Negative Theorems -/

/-- Must-fail negative 1 at `P = 32, N_CHUNKS = 2`: dropping the producer `gemm_done_flag_ptr`
release blocks completion (`¬ Completes`) from `u32C2Init` (where `gemm_done_flag_ptr = 0`). -/
theorem d5_unified32_2chunk_dropped_notify_blocks (persistent : Bool) :
    ¬ Completes (unifiedScaledNoNotifyLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init :=
  dropped_notify_32_2chunk_not_completes persistent putCellWrites u32C2Init_valid

/-- Must-fail negative 2 at `P = 32, N_CHUNKS = 2`: reverting producer `gemm_counter` from repaired
`.gpu .acqRel` to pinned release-only `.gpu .release` breaks `DRF` on `u32C2Init`. -/
theorem d5_unified32_2chunk_unrepaired_counter_races (persistent : Bool) :
    ¬ DRF (unifiedScaledBuggyCounterLaunch 32 (by decide) Bool.true persistent putCellWrites) u32C2Init :=
  unrepaired_counter_32_2chunk_not_drf persistent putCellWrites u32C2Init_valid

#axiomsClean d5_unified2x2_2chunk_guarded_all
#axiomsClean d5_unified2x2_2chunk_source_all
#axiomsClean d5_unified2x2_2chunk_source_numeric_readback
#axiomsClean d5_unified32_1chunk_guarded_all
#axiomsClean d5_unified32_1chunk_source_all
#axiomsClean d5_unified32_1chunk_source_numeric_readback
#axiomsClean d5_unified32_2chunk_init_flag_zero
#axiomsClean d5_unified32_2chunk_guarded_all
#axiomsClean d5_unified32_2chunk_source_all
#axiomsClean d5_unified32_2chunk_source_numeric_readback
#axiomsClean d5_unified32_2chunk_dropped_notify_blocks
#axiomsClean d5_unified32_2chunk_unrepaired_counter_races

#print_trust_assumptions d5_unified2x2_2chunk_guarded_all
#print_trust_assumptions d5_unified2x2_2chunk_source_all
#print_trust_assumptions d5_unified2x2_2chunk_source_numeric_readback
#print_trust_assumptions d5_unified32_1chunk_guarded_all
#print_trust_assumptions d5_unified32_1chunk_source_all
#print_trust_assumptions d5_unified32_1chunk_source_numeric_readback
#print_trust_assumptions d5_unified32_2chunk_guarded_all
#print_trust_assumptions d5_unified32_2chunk_source_all
#print_trust_assumptions d5_unified32_2chunk_source_numeric_readback
#print_trust_assumptions d5_unified32_2chunk_dropped_notify_blocks
#print_trust_assumptions d5_unified32_2chunk_unrepaired_counter_races

end VeriTile.Tests.Dist.D5UnifiedScaledLaunch
