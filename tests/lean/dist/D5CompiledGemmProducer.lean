import bench.dist.moe.moe_reduce_ar.Proofs.CompiledGemmLaunch
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 Compiled GEMM Producer + Consumer Launch (`#1517` Part 3)

Exercises ONLY public exports (**zero `open private`**) of `CompiledGemmProducer` and
`CompiledGemmLaunch`, where producers start with **empty registers** (`fun _ _ _ => none`) and
**`gemm_done_flag_ptr = 0`** (NOT preset to `1`), and compute every `grouped_gemm_out_ptr` tile by
executing the compiled `moe_gather_ar_grouped_gemm_kernel` body (`d5GemmProdBody cfg`):

1. **Instance 1 (`P = 2, N_CHUNKS = 2, N = 4, K = 4, BK = 2`, unscaled, non-identity `gather_index`,
   distinct experts)**: full judgment suite (`SoundLaunch`, `DRF`, `Safe`,
   `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`) + concrete nonzero numeric readbacks
   for `grouped_gemm_out_ptr`, `symm_reduce_buffer`, `symm_output_buffer` (`cols 0..3 = 130, 190,
   250, 310`), `gemm_counter = 0`, `gemm_done_flag_ptr = 1`, read-only inputs, and exterior sentinel
   `73`.
2. **Instance 2 (`P = 2, N_CHUNKS = 1, N = 2, K = 2, BK = 2`, scaled `if A_scale_ptr:` path)**:
   full judgment suite + concrete nonzero scaled `A * B * A_scale` numeric readbacks (`cols 0, 1 =
   189, 272`) and exterior sentinel `73`.
3. **Instance 3 (`P = 32, N_CHUNKS = 2, NUM_COMM_SM = 32, N = 64, K = 4, BK = 2`)**: full judgment
   suite + concrete nonzero numeric readbacks (`cols 0, 63 = 52, 84`) and exterior sentinel `73`.
4. **Three concrete load-bearing negative controls**:
   - `d5_compiledGemm_kTail_corrupts`: `K = 3, BK = 2` (`¬ 2 ∣ 3`) masked `tl.load` without
     `other=0.0` injects `undef = 1` and refutes `ImplementsAll ... compiledGemmPost` on the live
     `compiledGemmUnifiedLaunch`.
   - `d5_compiledGemm_dropped_notify_blocks`: dropping the compiled producer's `gemm_done_flag_ptr`
     release refutes `Completes ∧ CanCompleteFromEveryPrefix`.
   - `d5_compiledGemm_relOnly_counter_races`: compiled pinned release-only `gemm_counter`
     (`compiledGemmRelOnlyLaunch`) satisfies `SoundLaunch` and refutes `DRF`. -/

namespace VeriTile.Tests.Dist.D5CompiledGemmProducer

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
open VeriTile.Bench.MoeReduceAR.CompiledGemmProducer
open VeriTile.Bench.MoeReduceAR.CompiledGemmLaunch
open VeriTile.Tests.FetchAddObservation (putCellWrites)

set_option linter.unusedVariables false

/-- Exterior frame address outside all D5 producer/consumer/GEMM-input buffers. -/
def compiledGemmOtherAddr : Addr := ⟨.global 0, "unrelated_compiled_gemm_buf", 0⟩

theorem compiledGemmOtherAddr_not_written (P : Nat) (twoChunks : Bool) :
    ¬ UnifiedScaledWritten P twoChunks compiledGemmOtherAddr := by
  intro h
  rcases h with ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ |
      ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h
     simp [compiledGemmOtherAddr, gemmCell, cntCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at hr)

/-- Contiguous row-major `GemmConfig` constructor (`sam = K, sak = 1, sbe = K * N, sbk = N, sbn = 1`). -/
def mkGemmCfg (P : Nat) (hP : 0 < P) (twoChunks : Bool) (K BK : Nat) (hBK : 0 < BK)
    (hK32 : K + BK ≤ 2147483648) (hN32 : totalCols P twoChunks < 2147483648)
    (hasScale : Bool) : GemmConfig where
  P := P
  hP := hP
  twoChunks := twoChunks
  K := K
  BK := BK
  hBK := hBK
  hK32 := hK32
  hN32 := hN32
  E := 2
  sam := K
  sak := 1
  sbe := K * totalCols P twoChunks
  sbk := totalCols P twoChunks
  sbn := 1
  addressOf := fun reg => if hasScale && reg == "A_scale_ptr" then 1 else 0

/-- Generic constructor of a `CompiledGemmValidInit` `DistState` for contiguous row-major `A_ptr`
and `B_ptr` with **empty initial producer registers** (`fun _ _ _ => none`),
`gemm_done_flag_ptr = 0`, stale sentinels (`17, 23, 31`) in output buffers, and exterior sentinel
`73` at `compiledGemmOtherAddr`. -/
noncomputable def mkCompiledGemmInit (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat)
    (aVal : Fin 2 → Nat → Nat → ℝ)
    (bVal : Fin 2 → Nat → Nat → Nat → ℝ)
    (sVal : Fin 2 → Nat → ℝ)
    (undefVal : ℝ := 0) : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, _⟩ => ⟨scaledInitRegs cfg.P cfg.twoChunks r, fun _ _ => 0, fun ax => if ax = 0 then cfg.P else 1⟩
      | .thread _ 0 0 => ⟨fun _ _ _ => none, fun _ _ => undefVal, fun _ => 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      match q with
      | ⟨.global _, ⟨"M_ptr"⟩, 0⟩ => .of .int 2
      | ⟨.global r, ⟨"gather_index_ptr"⟩, k⟩ =>
        if hr : r < 2 then if hk : k < 2 then .of .int (gather ⟨r, hr⟩ ⟨k, hk⟩).val else .of .int 0
        else .of .int 0
      | ⟨.global r, ⟨"expert_index_ptr"⟩, k⟩ =>
        if hr : r < 2 then if hk : k < 2 then .of .int (expertOf ⟨r, hr⟩ ⟨k, hk⟩) else .of .int 0
        else .of .int 0
      | ⟨.global r, ⟨"A_ptr"⟩, off⟩ =>
        if hr : r < 2 then .of .bf16 (some (aVal ⟨r, hr⟩ (off / cfg.K) (off % cfg.K)))
        else .of .bf16 (some 0)
      | ⟨.global r, ⟨"B_ptr"⟩, off⟩ =>
        if hr : r < 2 then
          .of .bf16 (some (bVal ⟨r, hr⟩ (off / (cfg.K * cfg.N)) ((off % (cfg.K * cfg.N)) / cfg.N) (off % cfg.N)))
        else .of .bf16 (some 0)
      | ⟨.global r, ⟨"A_scale_ptr"⟩, row⟩ =>
        if hr : r < 2 then .of .real (some (sVal ⟨r, hr⟩ row))
        else .of .real (some 0)
      | ⟨.global _, ⟨"gemm_counter"⟩, _⟩ => .of .nat 0
      | ⟨.global _, ⟨"gemm_done_flag_ptr"⟩, _⟩ => .of .nat 0
      | ⟨.global _, ⟨"topk_done_ptr"⟩, _⟩ => .of .nat 0
      | ⟨.global _, ⟨"grouped_gemm_out_ptr"⟩, _⟩ => .of .bf16 (some 17)
      | ⟨.global _, ⟨"symm_reduce_buffer"⟩, _⟩ => .of .bf16 (some 23)
      | ⟨.global _, ⟨"symm_output_buffer"⟩, _⟩ => .of .bf16 (some 31)
      | ⟨.global 0, ⟨"unrelated_compiled_gemm_buf"⟩, 0⟩ => .of .bf16 (some 73)
      | _ => .of .nat 0 }

theorem mkCompiledGemmInit_valid (cfg : GemmConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat)
    (aVal : Fin 2 → Nat → Nat → ℝ) (bVal : Fin 2 → Nat → Nat → Nat → ℝ)
    (sVal : Fin 2 → Nat → ℝ) (undefVal : ℝ := 0) :
    CompiledGemmValidInit cfg gather expertOf
      (mkCompiledGemmInit cfg gather expertOf aVal bVal sVal undefVal) := by
  refine ⟨rfl, fun r p => rfl, fun r ch k => rfl, fun r ch => rfl, fun r ch => rfl,
    fun r ch => rfl, fun r => rfl, fun r k => ?_, fun r k => ?_⟩
  · unfold mkCompiledGemmInit gatherCell; simp [r.isLt, k.isLt]
  · unfold mkCompiledGemmInit expertCell; simp [r.isLt, k.isLt]

private theorem initAVal_mk {P : Nat} {hP : 0 < P} {twoChunks : Bool} {K BK : Nat} {hBK : 0 < BK}
    {hK32 : K + BK ≤ 2147483648} {hN32 : totalCols P twoChunks < 2147483648}
    {hasScale : Bool} {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (row kIdx : Nat) (hk : kIdx < K) :
    initAVal (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal)
      (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r row kIdx = aVal r row kIdx := by
  have hKpos : 0 < K := Nat.lt_of_le_of_lt (Nat.zero_le _) hk
  have hdiv : (row * K + kIdx * 1) / K = row := by
    rw [Nat.mul_one, Nat.mul_comm, Nat.mul_add_div hKpos, Nat.div_eq_of_lt hk, Nat.add_zero]
  have hmod : (row * K + kIdx * 1) % K = kIdx := by
    rw [Nat.mul_one, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk]
  have hview : ((mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).view
      (gemmProd (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r ⟨0, by cases twoChunks <;> exact Nat.zero_lt_succ _⟩ 0)).mem "A_ptr"
      (row * K + kIdx * 1) =
      (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
        ⟨.global r.val, "A_ptr", row * K + kIdx * 1⟩ := by
    fin_cases r <;> cases twoChunks <;> rfl
  have hcell : (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
      ⟨.global r.val, "A_ptr", row * K + kIdx * 1⟩ = .of .bf16 (some (aVal r row kIdx)) := by
    simp only [mkCompiledGemmInit, mkGemmCfg, r.isLt, ↓reduceDIte, hdiv, hmod]
  unfold initAVal bf16MemVal BlockState.readMemValue BlockState.readMemAs
  rw [show (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sam = K from rfl,
      show (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sak = 1 from rfl, hview, hcell]
  rfl

private theorem initBVal_mk {P : Nat} {hP : 0 < P} {twoChunks : Bool} {K BK : Nat} {hBK : 0 < BK}
    {hK32 : K + BK ≤ 2147483648} {hN32 : totalCols P twoChunks < 2147483648}
    {hasScale : Bool} {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (e kIdx col : Nat) (hk : kIdx < K) (hc : col < totalCols P twoChunks) :
    initBVal (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal)
      (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r e kIdx col = bVal r e kIdx col := by
  set N := totalCols P twoChunks
  have hNpos : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hc
  have hKpos : 0 < K := Nat.lt_of_le_of_lt (Nat.zero_le _) hk
  have hKNpos : 0 < K * N := Nat.mul_pos hKpos hNpos
  have hlt : kIdx * N + col < K * N :=
    calc kIdx * N + col < kIdx * N + N := Nat.add_lt_add_left hc _
    _ = (kIdx + 1) * N := by rw [Nat.succ_mul]
    _ ≤ K * N := Nat.mul_le_mul_right N hk
  have hoff : e * (K * N) + kIdx * N + col * 1 = e * (K * N) + (kIdx * N + col) := by omega
  have hdiv1 : (e * (K * N) + kIdx * N + col * 1) / (K * N) = e := by
    rw [hoff, Nat.mul_comm e (K * N), Nat.mul_add_div hKNpos, Nat.div_eq_of_lt hlt, Nat.add_zero]
  have hmod1 : (e * (K * N) + kIdx * N + col * 1) % (K * N) = kIdx * N + col := by
    rw [hoff, Nat.mul_comm e (K * N), Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
  have hdiv2 : (kIdx * N + col) / N = kIdx := by
    rw [Nat.mul_comm kIdx N, Nat.mul_add_div hNpos, Nat.div_eq_of_lt hc, Nat.add_zero]
  have hmod2 : (e * (K * N) + kIdx * N + col * 1) % N = col := by
    have h2 : e * (K * N) + kIdx * N + col * 1 = N * (e * K + kIdx) + col := by ring
    rw [h2, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]
  have hview : ((mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).view
      (gemmProd (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r ⟨0, by cases twoChunks <;> exact Nat.zero_lt_succ _⟩ 0)).mem "B_ptr"
      (e * (K * N) + kIdx * N + col * 1) =
      (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
        ⟨.global r.val, "B_ptr", e * (K * N) + kIdx * N + col * 1⟩ := by
    fin_cases r <;> cases twoChunks <;> rfl
  have hcell : (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
      ⟨.global r.val, "B_ptr", e * (K * N) + kIdx * N + col * 1⟩ = .of .bf16 (some (bVal r e kIdx col)) := by
    simp only [mkCompiledGemmInit, mkGemmCfg, GemmConfig.N, r.isLt, ↓reduceDIte]
    change MemCell.of .bf16 (some (bVal r ((e * (K * N) + kIdx * N + col * 1) / (K * N))
      (((e * (K * N) + kIdx * N + col * 1) % (K * N)) / N)
      ((e * (K * N) + kIdx * N + col * 1) % N))) = _
    rw [hdiv1, hmod1, hdiv2, hmod2]
  unfold initBVal bf16MemVal BlockState.readMemValue BlockState.readMemAs
  rw [show (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sbe = K * N from rfl,
      show (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sbk = N from rfl,
      show (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sbn = 1 from rfl, hview, hcell]
  rfl

private theorem initScaleVal_mk {P : Nat} {hP : 0 < P} {twoChunks : Bool} {K BK : Nat} {hBK : 0 < BK}
    {hK32 : K + BK ≤ 2147483648} {hN32 : totalCols P twoChunks < 2147483648}
    {hasScale : Bool} {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (row : Nat) :
    initScaleVal (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal)
      (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r row = sVal r row := by
  have hview : ((mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).view
      (gemmProd (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r ⟨0, by cases twoChunks <;> exact Nat.zero_lt_succ _⟩ 0)).mem "A_scale_ptr" row =
      (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
        ⟨.global r.val, "A_scale_ptr", row⟩ := by
    fin_cases r <;> cases twoChunks <;> rfl
  have hcell : (mkCompiledGemmInit (mkGemmCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
      ⟨.global r.val, "A_scale_ptr", row⟩ = .of .real (some (sVal r row)) := by
    simp only [mkCompiledGemmInit, r.isLt, ↓reduceDIte]
  unfold initScaleVal fp32MemVal BlockState.readMemValue BlockState.readMemAs
  rw [hview, hcell]
  rfl

/-! ### Instance 1: `P = 2, N_CHUNKS = 2, K = 4, BK = 2` (unscaled, non-identity `gather_index`, 2 experts) -/

def cfg1 : GemmConfig :=
  mkGemmCfg 2 (by decide) Bool.true 4 2 (by decide) (by decide) (by decide) Bool.false

def swapFin2 : Fin 2 ≃ Fin 2 where
  toFun := fun x => ⟨1 - x.val, by omega⟩
  invFun := fun x => ⟨1 - x.val, by omega⟩
  left_inv := fun x => by fin_cases x <;> rfl
  right_inv := fun x => by fin_cases x <;> rfl

def gather1 : Fin 2 → Fin 2 ≃ Fin 2
  | ⟨0, _⟩ => Equiv.refl _
  | ⟨1, _⟩ => swapFin2

def expertOf1 : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, k => k.val
  | ⟨1, _⟩, k => 1 - k.val

noncomputable def aVal1 (r : Fin 2) (row kIdx : Nat) : ℝ :=
  (((r.val + 1) * (row + 1) + kIdx : Nat) : ℝ)

noncomputable def bVal1 (_r : Fin 2) (e kIdx col : Nat) : ℝ :=
  (((e + 1) + (kIdx % 2) + col : Nat) : ℝ)

noncomputable def init1 : DistState :=
  mkCompiledGemmInit cfg1 gather1 expertOf1 aVal1 bVal1 (fun _ _ => 1) 0

theorem init1_valid : CompiledGemmValidInit cfg1 gather1 expertOf1 init1 :=
  mkCompiledGemmInit_valid cfg1 gather1 expertOf1 aVal1 bVal1 (fun _ _ => 1) 0

/-- Witness that producers start with empty registers and `gemm_done_flag_ptr = 0`. -/
theorem d5_compiledGemm1_empty_regs_and_zero_flags :
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)) (k : Fin 2),
      (init1.context (gemmProd cfg1 r ch k)).regs = fun _ _ _ => none) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      init1.cell (gemmDoneCell r.val ch.val) = .of .nat 0 ∧
      init1.cell (cntCell r.val ch.val) = .of .nat 0) :=
  ⟨fun _ _ _ => rfl, fun _ _ => ⟨rfl, rfl⟩⟩

theorem d5_compiledGemm1_all_judgments :
    SoundLaunch (compiledGemmUnifiedLaunch cfg1 putCellWrites) ∧
    DRF (compiledGemmUnifiedLaunch cfg1 putCellWrites) init1 ∧
    Safe (compiledGemmUnifiedLaunch cfg1 putCellWrites) init1 ∧
    CanCompleteFromEveryPrefix (compiledGemmUnifiedLaunch cfg1 putCellWrites) init1 ∧
    Completes (compiledGemmUnifiedLaunch cfg1 putCellWrites) init1 ∧
    ImplementsAll (compiledGemmUnifiedLaunch cfg1 putCellWrites) init1
      (fun f => compiledGemmPost cfg1 gather1 expertOf1 init1 f.mem) :=
  ⟨compiledGemm_sound cfg1 putCellWrites,
   compiledGemm_drf cfg1 gather1 expertOf1 putCellWrites init1_valid,
   compiledGemm_safe cfg1 gather1 expertOf1 putCellWrites init1_valid,
   compiledGemm_can_complete_from_every_prefix cfg1 gather1 expertOf1 putCellWrites init1_valid,
   compiledGemm_completes cfg1 gather1 expertOf1 putCellWrites init1_valid,
   compiledGemm_implements_all cfg1 gather1 expertOf1 putCellWrites init1_valid (by decide)⟩

/-- End-to-end concrete numeric readbacks on every completed execution of `compiledGemmUnifiedLaunch cfg1`:
verifies exact `A * B` in `grouped_gemm_out_ptr`, local sums in `symm_reduce_buffer`, cross-rank
allreduce outputs `130, 190, 250, 310` in `symm_output_buffer`, reset `gemm_counter = 0`,
published `gemm_done_flag_ptr = 1`, preserved `gather_index_ptr`, and exterior sentinel `73`. -/
theorem d5_compiledGemm1_numeric_readback
    {sched : Schedule} {final : Config (CompiledGemmPC Bool.true)}
    (hrun : Run (compiledGemmUnifiedLaunch cfg1 putCellWrites)
      ((compiledGemmUnifiedLaunch cfg1 putCellWrites).initial init1) sched final)
    (hcomp : Complete final) :
    final.mem.cell (gemmCell 2 Bool.true 0 0 0) = .of .bf16 (some (16 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.true 0 1 0) = .of .bf16 (some (36 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.true 1 0 0) = .of .bf16 (some (22 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.true 1 1 0) = .of .bf16 (some (56 : ℝ)) ∧
    final.mem.cell (reduceCell 0 0) = .of .bf16 (some (52 : ℝ)) ∧
    final.mem.cell (reduceCell 1 0) = .of .bf16 (some (78 : ℝ)) ∧
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (130 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (190 : ℝ)) ∧
      final.mem.cell (outCell dst.val 2) = .of .bf16 (some (250 : ℝ)) ∧
      final.mem.cell (outCell dst.val 3) = .of .bf16 (some (310 : ℝ))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      final.mem.cell (cntCell r.val ch.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell (gatherCell 1 0) = .of .int 1 ∧
    final.mem.cell compiledGemmOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, hred, hgemm, hflags, hframe⟩ :=
    (compiledGemm_implements_all cfg1 gather1 expertOf1 putCellWrites init1_valid (by decide)).2
      sched final hrun hcomp
  have hexpVal : ∀ (r s : Fin 2) (c : Fin (totalCols 2 Bool.true)),
      gemmExpectedInputs cfg1 gather1 expertOf1 init1 r s c =
        ∑ kIdx ∈ Finset.range 4, aVal1 r s.val kIdx * bVal1 r (expertOf1 r ((gather1 r).symm s)) kIdx c.val := by
    intro r s c
    unfold gemmExpectedInputs
    rw [show cfg1.hasScale = Bool.false from rfl, show cfg1.K = 4 from rfl]
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine Finset.sum_congr rfl fun kIdx hk => ?_
    have hk4 : kIdx < 4 := Finset.mem_range.mp hk
    dsimp only [init1, cfg1]
    rw [initAVal_mk r s.val kIdx hk4, initBVal_mk r _ kIdx c.val hk4 c.isLt]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun dst => ⟨?_, ?_, ?_, ?_⟩, hflags, ?_, ?_⟩
  · have h := hgemm 0 0 ⟨0, by decide⟩; change final.mem.cell (gemmCell 2 Bool.true 0 0 0) = _ at h
    rw [h, hexpVal]; simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1]; norm_num
  · have h := hgemm 0 1 ⟨0, by decide⟩; change final.mem.cell (gemmCell 2 Bool.true 0 1 0) = _ at h
    rw [h, hexpVal]; simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1]; norm_num
  · have h := hgemm 1 0 ⟨0, by decide⟩; change final.mem.cell (gemmCell 2 Bool.true 1 0 0) = _ at h
    rw [h, hexpVal]; simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  · have h := hgemm 1 1 ⟨0, by decide⟩; change final.mem.cell (gemmCell 2 Bool.true 1 1 0) = _ at h
    rw [h, hexpVal]; simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  · have h := hred 0 ⟨0, by decide⟩; dsimp at h
    rw [h, hexpVal, hexpVal]; simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1]; norm_num
  · have h := hred 1 ⟨0, by decide⟩; dsimp at h
    rw [h, hexpVal, hexpVal]; simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  · have h := hout dst ⟨0, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  · have h := hout dst ⟨1, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  · have h := hout dst ⟨2, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  · have h := hout dst ⟨3, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  · rw [hframe (gatherCell 1 0) (isGemmInputAddr_not_written 2 Bool.true (Or.inr (Or.inl rfl)))]; rfl
  · rw [hframe compiledGemmOtherAddr (compiledGemmOtherAddr_not_written 2 Bool.true)]; rfl

/-! ### Instance 2: `P = 2, N_CHUNKS = 1, K = 2, BK = 2` (scaled `if A_scale_ptr:` path) -/

def cfg2 : GemmConfig :=
  mkGemmCfg 2 (by decide) Bool.false 2 2 (by decide) (by decide) (by decide) Bool.true

def gather2 : Fin 2 → Fin 2 ≃ Fin 2 := fun _ => Equiv.refl _
def expertOf2 : Fin 2 → Fin 2 → Nat := fun _ k => k.val

noncomputable def aVal2 (r : Fin 2) (row kIdx : Nat) : ℝ := (((r.val + 1) + row + kIdx : Nat) : ℝ)
noncomputable def bVal2 (_r : Fin 2) (e kIdx col : Nat) : ℝ := (((e + 1) + col + kIdx : Nat) : ℝ)
noncomputable def sVal2 (r : Fin 2) (row : Nat) : ℝ := (((r.val + 1) * (row + 2) : Nat) : ℝ)

noncomputable def init2 : DistState :=
  mkCompiledGemmInit cfg2 gather2 expertOf2 aVal2 bVal2 sVal2 0

theorem init2_valid : CompiledGemmValidInit cfg2 gather2 expertOf2 init2 :=
  mkCompiledGemmInit_valid cfg2 gather2 expertOf2 aVal2 bVal2 sVal2 0

theorem d5_compiledGemm2_scaled_all_judgments :
    SoundLaunch (compiledGemmUnifiedLaunch cfg2 putCellWrites) ∧
    Safe (compiledGemmUnifiedLaunch cfg2 putCellWrites) init2 ∧
    CanCompleteFromEveryPrefix (compiledGemmUnifiedLaunch cfg2 putCellWrites) init2 ∧
    Completes (compiledGemmUnifiedLaunch cfg2 putCellWrites) init2 ∧
    ImplementsAll (compiledGemmUnifiedLaunch cfg2 putCellWrites) init2
      (fun f => compiledGemmPost cfg2 gather2 expertOf2 init2 f.mem) :=
  ⟨compiledGemm_sound cfg2 putCellWrites,
   compiledGemm_safe cfg2 gather2 expertOf2 putCellWrites init2_valid,
   compiledGemm_can_complete_from_every_prefix cfg2 gather2 expertOf2 putCellWrites init2_valid,
   compiledGemm_completes cfg2 gather2 expertOf2 putCellWrites init2_valid,
   compiledGemm_implements_all cfg2 gather2 expertOf2 putCellWrites init2_valid (by decide)⟩

theorem d5_compiledGemm2_scaled_numeric_readback
    {sched : Schedule} {final : Config (CompiledGemmPC Bool.false)}
    (hrun : Run (compiledGemmUnifiedLaunch cfg2 putCellWrites)
      ((compiledGemmUnifiedLaunch cfg2 putCellWrites).initial init2) sched final)
    (hcomp : Complete final) :
    final.mem.cell (gemmCell 2 Bool.false 0 0 0) = .of .bf16 (some (10 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.false 0 1 0) = .of .bf16 (some (39 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.false 1 0 0) = .of .bf16 (some (32 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.false 1 1 0) = .of .bf16 (some (108 : ℝ)) ∧
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (189 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (272 : ℝ))) ∧
    final.mem.cell compiledGemmOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, _, hgemm, _, hframe⟩ :=
    (compiledGemm_implements_all cfg2 gather2 expertOf2 putCellWrites init2_valid (by decide)).2
      sched final hrun hcomp
  have hexpVal : ∀ (r s : Fin 2) (c : Fin (totalCols 2 Bool.false)),
      gemmExpectedInputs cfg2 gather2 expertOf2 init2 r s c =
        (∑ kIdx ∈ Finset.range 2, aVal2 r s.val kIdx * bVal2 r (expertOf2 r ((gather2 r).symm s)) kIdx c.val) *
          sVal2 r s.val := by
    intro r s c
    unfold gemmExpectedInputs
    rw [show cfg2.hasScale = Bool.true from rfl, show cfg2.K = 2 from rfl]
    simp only [↓reduceIte]
    dsimp only [init2, cfg2]
    rw [initScaleVal_mk r s.val]
    congr 1
    refine Finset.sum_congr rfl fun kIdx hk => ?_
    have hk2 : kIdx < 2 := Finset.mem_range.mp hk
    rw [initAVal_mk r s.val kIdx hk2, initBVal_mk r _ kIdx c.val hk2 c.isLt]
  refine ⟨?_, ?_, ?_, ?_, fun dst => ⟨?_, ?_⟩, ?_⟩
  · have h := hgemm 0 0 ⟨0, by decide⟩; change final.mem.cell (gemmCell 2 Bool.false 0 0 0) = _ at h
    rw [h, hexpVal]; simp [Finset.sum_range_succ, aVal2, bVal2, sVal2, expertOf2, gather2]; norm_num
  · have h := hgemm 0 1 ⟨0, by decide⟩; change final.mem.cell (gemmCell 2 Bool.false 0 1 0) = _ at h
    rw [h, hexpVal]; simp [Finset.sum_range_succ, aVal2, bVal2, sVal2, expertOf2, gather2]; norm_num
  · have h := hgemm 1 0 ⟨0, by decide⟩; change final.mem.cell (gemmCell 2 Bool.false 1 0 0) = _ at h
    rw [h, hexpVal]; simp [Finset.sum_range_succ, aVal2, bVal2, sVal2, expertOf2, gather2]; norm_num
  · have h := hgemm 1 1 ⟨0, by decide⟩; change final.mem.cell (gemmCell 2 Bool.false 1 1 0) = _ at h
    rw [h, hexpVal]; simp [Finset.sum_range_succ, aVal2, bVal2, sVal2, expertOf2, gather2]; norm_num
  · have h := hout dst ⟨0, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal2, bVal2, sVal2, expertOf2, gather2]; norm_num
  · have h := hout dst ⟨1, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal2, bVal2, sVal2, expertOf2, gather2]; norm_num
  · rw [hframe compiledGemmOtherAddr (compiledGemmOtherAddr_not_written 2 Bool.false)]; rfl

/-! ### Instance 3: `P = 32, N_CHUNKS = 2, NUM_COMM_SM = 32, N = 64, K = 4, BK = 2` -/

def cfg32 : GemmConfig :=
  mkGemmCfg 32 (by decide) Bool.true 4 2 (by decide) (by decide) (by decide) Bool.false

noncomputable def aVal32 (r : Fin 2) (row _kIdx : Nat) : ℝ := (((r.val + row + 1) : Nat) : ℝ)
noncomputable def bVal32 (_r : Fin 2) (e _kIdx col : Nat) : ℝ := (((e + 1 + col % 2) : Nat) : ℝ)

noncomputable def init32 : DistState :=
  mkCompiledGemmInit cfg32 gather2 expertOf2 aVal32 bVal32 (fun _ _ => 1) 0

theorem init32_valid : CompiledGemmValidInit cfg32 gather2 expertOf2 init32 :=
  mkCompiledGemmInit_valid cfg32 gather2 expertOf2 aVal32 bVal32 (fun _ _ => 1) 0

theorem d5_compiledGemm32_2chunk_all_judgments :
    SoundLaunch (compiledGemmUnifiedLaunch cfg32 putCellWrites) ∧
    Safe (compiledGemmUnifiedLaunch cfg32 putCellWrites) init32 ∧
    CanCompleteFromEveryPrefix (compiledGemmUnifiedLaunch cfg32 putCellWrites) init32 ∧
    Completes (compiledGemmUnifiedLaunch cfg32 putCellWrites) init32 ∧
    ImplementsAll (compiledGemmUnifiedLaunch cfg32 putCellWrites) init32
      (fun f => compiledGemmPost cfg32 gather2 expertOf2 init32 f.mem) :=
  ⟨compiledGemm_sound cfg32 putCellWrites,
   compiledGemm_safe cfg32 gather2 expertOf2 putCellWrites init32_valid,
   compiledGemm_can_complete_from_every_prefix cfg32 gather2 expertOf2 putCellWrites init32_valid,
   compiledGemm_completes cfg32 gather2 expertOf2 putCellWrites init32_valid,
   compiledGemm_implements_all cfg32 gather2 expertOf2 putCellWrites init32_valid (by decide)⟩

theorem d5_compiledGemm32_2chunk_numeric_readback
    {sched : Schedule} {final : Config (CompiledGemmPC Bool.true)}
    (hrun : Run (compiledGemmUnifiedLaunch cfg32 putCellWrites)
      ((compiledGemmUnifiedLaunch cfg32 putCellWrites).initial init32) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (52 : ℝ)) ∧
      final.mem.cell (outCell dst.val 63) = .of .bf16 (some (84 : ℝ))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      final.mem.cell (cntCell r.val ch.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell compiledGemmOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, _, _, hflags, hframe⟩ :=
    (compiledGemm_implements_all cfg32 gather2 expertOf2 putCellWrites init32_valid (by decide)).2
      sched final hrun hcomp
  have hexpVal : ∀ (r s : Fin 2) (c : Fin (totalCols 32 Bool.true)),
      gemmExpectedInputs cfg32 gather2 expertOf2 init32 r s c =
        ∑ kIdx ∈ Finset.range 4, aVal32 r s.val kIdx * bVal32 r (expertOf2 r ((gather2 r).symm s)) kIdx c.val := by
    intro r s c
    unfold gemmExpectedInputs
    rw [show cfg32.hasScale = Bool.false from rfl, show cfg32.K = 4 from rfl]
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine Finset.sum_congr rfl fun kIdx hk => ?_
    have hk4 : kIdx < 4 := Finset.mem_range.mp hk
    dsimp only [init32, cfg32]
    rw [initAVal_mk r s.val kIdx hk4, initBVal_mk r _ kIdx c.val hk4 c.isLt]
  refine ⟨fun dst => ⟨?_, ?_⟩, hflags, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [aVal32, bVal32, expertOf2, gather2]; norm_num
  · have h := hout dst ⟨63, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [aVal32, bVal32, expertOf2, gather2]; norm_num
  · rw [hframe compiledGemmOtherAddr (compiledGemmOtherAddr_not_written 32 Bool.true)]; rfl

/-! ### Three Concrete Load-Bearing Negative Controls -/

/-- Negative Control 1 (`K = 3, BK = 2`, `¬ 2 ∣ 3`): masked `tl.load` without `other=0.0` injects
`undef = 1` into the K-tail and refutes `ImplementsAll ... compiledGemmPost` on the exact same
`compiledGemmUnifiedLaunch`. -/
def cfgKTail : GemmConfig :=
  mkGemmCfg 2 (by decide) Bool.false 3 2 (by decide) (by decide) (by decide) Bool.false

noncomputable def initKTail : DistState :=
  mkCompiledGemmInit cfgKTail gather2 expertOf2 aVal2 bVal2 (fun _ _ => 1) 1

theorem d5_compiledGemm_kTail_corrupts :
    ¬ ImplementsAll (compiledGemmUnifiedLaunch cfgKTail putCellWrites) initKTail
        (fun f => compiledGemmPost cfgKTail gather2 expertOf2 initKTail f.mem) :=
  compiledGemm_kTail_corrupts_output cfgKTail gather2 expertOf2 putCellWrites
    (mkCompiledGemmInit_valid cfgKTail gather2 expertOf2 aVal2 bVal2 (fun _ _ => 1) 1)
    (by decide) rfl (fun _ _ _ _ _ => rfl)

/-- Negative Control 2: dropping the compiled producer's `gemm_done_flag_ptr` release breaks both
`Completes` and `CanCompleteFromEveryPrefix`. -/
theorem d5_compiledGemm_dropped_notify_blocks :
    ¬ Completes (compiledGemmDroppedNotifyLaunch cfg1 putCellWrites) init1 ∧
    ¬ CanCompleteFromEveryPrefix (compiledGemmDroppedNotifyLaunch cfg1 putCellWrites) init1 :=
  compiledGemm_dropped_notify_not_completes cfg1 gather1 expertOf1 putCellWrites init1_valid

/-- Negative Control 3: compiled pinned release-only `gemm_counter` (`compiledGemmRelOnlyLaunch`)
is `SoundLaunch` and violates `DRF`. -/
theorem d5_compiledGemm_relOnly_counter_races :
    SoundLaunch (compiledGemmRelOnlyLaunch cfg1 putCellWrites) ∧
    ¬ DRF (compiledGemmRelOnlyLaunch cfg1 putCellWrites) init1 :=
  ⟨compiledGemm_release_only_counter_sound cfg1 putCellWrites,
   compiledGemm_release_only_counter_not_drf cfg1 gather1 expertOf1 putCellWrites init1_valid⟩

/-! ### Audit Pins -/

#axiomsClean d5_compiledGemm1_empty_regs_and_zero_flags
#axiomsClean d5_compiledGemm1_all_judgments
#axiomsClean d5_compiledGemm1_numeric_readback
#axiomsClean d5_compiledGemm2_scaled_all_judgments
#axiomsClean d5_compiledGemm2_scaled_numeric_readback
#axiomsClean d5_compiledGemm32_2chunk_all_judgments
#axiomsClean d5_compiledGemm32_2chunk_numeric_readback
#axiomsClean d5_compiledGemm_kTail_corrupts
#axiomsClean d5_compiledGemm_dropped_notify_blocks
#axiomsClean d5_compiledGemm_relOnly_counter_races

/-- info: Trust assumptions used by d5_compiledGemm1_empty_regs_and_zero_flags:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm1_empty_regs_and_zero_flags
/-- info: Trust assumptions used by d5_compiledGemm1_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm1_all_judgments
/-- info: Trust assumptions used by d5_compiledGemm1_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm1_numeric_readback
/-- info: Trust assumptions used by d5_compiledGemm2_scaled_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm2_scaled_all_judgments
/-- info: Trust assumptions used by d5_compiledGemm2_scaled_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm2_scaled_numeric_readback
/-- info: Trust assumptions used by d5_compiledGemm32_2chunk_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm32_2chunk_all_judgments
/-- info: Trust assumptions used by d5_compiledGemm32_2chunk_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm32_2chunk_numeric_readback
/-- info: Trust assumptions used by d5_compiledGemm_kTail_corrupts:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm_kTail_corrupts
/-- info: Trust assumptions used by d5_compiledGemm_dropped_notify_blocks:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm_dropped_notify_blocks
/-- info: Trust assumptions used by d5_compiledGemm_relOnly_counter_races:
  none -/
#guard_msgs in #print_trust_assumptions d5_compiledGemm_relOnly_counter_races

end VeriTile.Tests.Dist.D5CompiledGemmProducer
