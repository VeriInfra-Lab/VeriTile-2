import bench.dist.moe.moe_reduce_ar.Proofs.PersistentLaunch
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 Compiled Persistent GEMM Producer + Consumer Launch (`#1517` Part 4)

Exercises ONLY public exports (**zero `open private`**) of `PersistentProducer` and
`PersistentLaunch`, sitting **beside** the 11 unchanged signed D5 rows (leaving A14 exception E4
untouched and source-correspondence-only). Every persistent producer SM starts with **empty
registers** (`fun _ _ _ => none`) and **`gemm_done_flag_ptr = 0`** (NOT preset to `1`), and
executes the compiled `moe_gather_ar_grouped_gemm_persistent_kernel` body (`d5PersistBody cfg`,
`D5:408-486`, with `other=0.0` masked A/B/scale loads and explicit persistent SM stride loop
`for pid in range(sm_id, total_blocks, NUM_SMS)`):

1. **Instance 1 (`P = 2, N_CHUNKS = 2, N = 4, NUM_SMS = 2, total_blocks = 4, K = 3, BK = 2`,
   unscaled, non-identity `gather_index`, distinct experts, `undefVal = 999`)**:
   - Proves multi-tile persistent SM execution (2 SMs covering 2 chunks / 4 tiles, 2 tiles per SM)
     AND **arbitrary `K` exactness for non-divisible `¬ (2 ∣ 3)`** via `other=0.0` (even with
     `undefVal = 999`, zero K-tail corruption!).
   - Full judgment suite (`SoundLaunch`, `DRF`, `¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`,
     `Completes`, `ImplementsAll`) + exact nonzero numeric readbacks for `grouped_gemm_out_ptr`,
     `symm_reduce_buffer`, `symm_output_buffer` (`cols 0..3 = 67, 106, 145, 184`),
     `gemm_counter = 0`, `gemm_done_flag_ptr = 1`, read-only inputs, and exterior sentinel `73`.
2. **Instance 2 (`P = 2, N_CHUNKS = 2, N = 4, K = 3, BK = 2`, scaled `hasScale = Bool.true`,
   `undefVal = 999`)**:
   - Full judgment suite + exact nonzero scaled `A * B * A_scale` numeric readbacks
     (`cols 0..3 = 239, 389, 539, 689`) and exterior sentinel `73`.
3. **Instance 3 (`P = 32, N_CHUNKS = 2, NUM_COMM_SM = 32, N = 64, K = 3, BK = 2`,
   `undefVal = 999`)**:
   - Full judgment suite + exact nonzero numeric readbacks (`cols 0, 63 = 95, 167`) and exterior
     sentinel `73`.
4. **Three concrete load-bearing negative controls on the exact same persistent launch family**:
   - `d5_persist_unclosed_backedge_races`: missing closing `__syncthreads()` at the persistent loop
     tail (`persistentUnclosedBackedgeLaunch`) satisfies `SoundLaunch` and refutes `DRF`.
   - `d5_persist_dropped_notify_blocks`: dropping the compiled persistent producer's
     `gemm_done_flag_ptr` release (`persistentDroppedNotifyLaunch`) refutes
     `Completes ∧ CanCompleteFromEveryPrefix`.
   - `d5_persist_relOnly_counter_races`: compiled pinned release-only `gemm_counter`
     (`persistentRelOnlyLaunch`) satisfies `SoundLaunch` and refutes `DRF`. -/

namespace VeriTile.Tests.Dist.D5PersistentProducer

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.UnifiedScaledLaunch
open VeriTile.Bench.MoeReduceAR.PersistentProducer
open VeriTile.Bench.MoeReduceAR.PersistentLaunch
open VeriTile.Tests.FetchAddObservation (putCellWrites)

set_option linter.unusedVariables false

/-- Exterior frame address outside all D5 persistent producer/consumer/GEMM-input buffers. -/
def persistOtherAddr : Addr := ⟨.global 0, "unrelated_persistent_gemm_buf", 0⟩

theorem persistOtherAddr_not_written (P : Nat) (twoChunks : Bool) :
    ¬ UnifiedScaledWritten P twoChunks persistOtherAddr := by
  intro h
  rcases h with ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ |
      ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ <;>
    (have hr := congrArg Addr.region h
     simp [persistOtherAddr, gemmCell, cntCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at hr)

/-- Contiguous row-major `PersistConfig` constructor (`sam = K, sak = 1, sbe = K * N, sbk = N, sbn = 1`). -/
def mkPersistCfg (P : Nat) (hP : 0 < P) (twoChunks : Bool) (K BK : Nat) (hBK : 0 < BK)
    (_hK32 : K + BK ≤ 2147483648) (_hN32 : totalCols P twoChunks < 2147483648)
    (hasScale : Bool) : PersistConfig where
  P := P
  hP := hP
  twoChunks := twoChunks
  K := K
  BK := BK
  hBK := hBK
  E := 2
  sam := K
  sak := 1
  sbe := K * totalCols P twoChunks
  sbk := totalCols P twoChunks
  sbn := 1
  addressOf := fun reg => if hasScale && reg == "A_scale_ptr" then 1 else 0

/-- Generic constructor of a `PersistValidInit` `DistState` for contiguous row-major `A_ptr` and
`B_ptr` with **empty initial producer registers** (`fun _ _ _ => none`), `gemm_done_flag_ptr = 0`,
`gemm_counter = 0`, stale sentinels (`17, 23, 31`) in output buffers, nonzero undefined-memory
oracle `undefVal`, and exterior sentinel `73` at `persistOtherAddr`. -/
noncomputable def mkPersistInit (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat)
    (aVal : Fin 2 → Nat → Nat → ℝ)
    (bVal : Fin 2 → Nat → Nat → Nat → ℝ)
    (sVal : Fin 2 → Nat → ℝ)
    (undefVal : ℝ := 999) : DistState :=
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
      | ⟨.global r, ⟨"gather_index_ptr"⟩, sm⟩ =>
        if hr : r < 2 then if hsm : sm < 2 then .of .int (gather ⟨r, hr⟩ ⟨sm, hsm⟩).val else .of .int 0
        else .of .int 0
      | ⟨.global r, ⟨"expert_index_ptr"⟩, sm⟩ =>
        if hr : r < 2 then if hsm : sm < 2 then .of .int (expertOf ⟨r, hr⟩ ⟨sm, hsm⟩) else .of .int 0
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
      | ⟨.global 0, ⟨"unrelated_persistent_gemm_buf"⟩, 0⟩ => .of .bf16 (some 73)
      | _ => .of .nat 0 }

theorem mkPersistInit_valid (cfg : PersistConfig) (gather : Fin 2 → Fin 2 ≃ Fin 2)
    (expertOf : Fin 2 → Fin 2 → Nat)
    (aVal : Fin 2 → Nat → Nat → ℝ) (bVal : Fin 2 → Nat → Nat → Nat → ℝ)
    (sVal : Fin 2 → Nat → ℝ) (undefVal : ℝ := 999) :
    PersistValidInit cfg gather expertOf
      (mkPersistInit cfg gather expertOf aVal bVal sVal undefVal) := by
  refine ⟨rfl, fun r p => rfl, fun r sm => rfl, fun r ch => rfl, fun r ch => rfl,
    fun r ch => rfl, fun r => rfl, fun r sm => ?_, fun r sm => ?_⟩
  · unfold mkPersistInit pGatherCell; simp [r.isLt, sm.isLt]
  · unfold mkPersistInit pExpertCell; simp [r.isLt, sm.isLt]

private theorem pInitAVal_mk {P : Nat} {hP : 0 < P} {twoChunks : Bool} {K BK : Nat} {hBK : 0 < BK}
    {hK32 : K + BK ≤ 2147483648} {hN32 : totalCols P twoChunks < 2147483648}
    {hasScale : Bool} {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (row kIdx : Nat) (hk : kIdx < K) :
    pInitAVal (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal)
      (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r row kIdx = aVal r row kIdx := by
  have hKpos : 0 < K := Nat.lt_of_le_of_lt (Nat.zero_le _) hk
  have hdiv : (row * K + kIdx * 1) / K = row := by
    rw [Nat.mul_one, Nat.mul_comm, Nat.mul_add_div hKpos, Nat.div_eq_of_lt hk, Nat.add_zero]
  have hmod : (row * K + kIdx * 1) % K = kIdx := by
    rw [Nat.mul_one, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk]
  have hview : ((mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).view
      (persistProd r 0)).mem "A_ptr" (row * K + kIdx * 1) =
      (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
        ⟨.global r.val, "A_ptr", row * K + kIdx * 1⟩ := by
    fin_cases r <;> rfl
  have hcell : (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
      ⟨.global r.val, "A_ptr", row * K + kIdx * 1⟩ = .of .bf16 (some (aVal r row kIdx)) := by
    simp only [mkPersistInit, mkPersistCfg, r.isLt, ↓reduceDIte, hdiv, hmod]
  unfold pInitAVal pBf16MemVal BlockState.readMemValue BlockState.readMemAs
  rw [show (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sam = K from rfl,
      show (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sak = 1 from rfl, hview, hcell]
  rfl

private theorem pInitBVal_mk {P : Nat} {hP : 0 < P} {twoChunks : Bool} {K BK : Nat} {hBK : 0 < BK}
    {hK32 : K + BK ≤ 2147483648} {hN32 : totalCols P twoChunks < 2147483648}
    {hasScale : Bool} {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (e kIdx col : Nat) (hk : kIdx < K) (hc : col < totalCols P twoChunks) :
    pInitBVal (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal)
      (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r e kIdx col = bVal r e kIdx col := by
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
  have hview : ((mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).view
      (persistProd r 0)).mem "B_ptr" (e * (K * N) + kIdx * N + col * 1) =
      (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
        ⟨.global r.val, "B_ptr", e * (K * N) + kIdx * N + col * 1⟩ := by
    fin_cases r <;> rfl
  have hcell : (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
      ⟨.global r.val, "B_ptr", e * (K * N) + kIdx * N + col * 1⟩ = .of .bf16 (some (bVal r e kIdx col)) := by
    simp only [mkPersistInit, mkPersistCfg, PersistConfig.N, r.isLt, ↓reduceDIte]
    change MemCell.of .bf16 (some (bVal r ((e * (K * N) + kIdx * N + col * 1) / (K * N))
      (((e * (K * N) + kIdx * N + col * 1) % (K * N)) / N)
      ((e * (K * N) + kIdx * N + col * 1) % N))) = _
    rw [hdiv1, hmod1, hdiv2, hmod2]
  unfold pInitBVal pBf16MemVal BlockState.readMemValue BlockState.readMemAs
  rw [show (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sbe = K * N from rfl,
      show (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sbk = N from rfl,
      show (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale).sbn = 1 from rfl, hview, hcell]
  rfl

private theorem pInitScaleVal_mk {P : Nat} {hP : 0 < P} {twoChunks : Bool} {K BK : Nat} {hBK : 0 < BK}
    {hK32 : K + BK ≤ 2147483648} {hN32 : totalCols P twoChunks < 2147483648}
    {hasScale : Bool} {gather : Fin 2 → Fin 2 ≃ Fin 2} {expertOf : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (row : Nat) :
    pInitScaleVal (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal)
      (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) r row = sVal r row := by
  have hview : ((mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).view
      (persistProd r 0)).mem "A_scale_ptr" row =
      (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
        ⟨.global r.val, "A_scale_ptr", row⟩ := by
    fin_cases r <;> rfl
  have hcell : (mkPersistInit (mkPersistCfg P hP twoChunks K BK hBK hK32 hN32 hasScale) gather expertOf aVal bVal sVal undefVal).cell
      ⟨.global r.val, "A_scale_ptr", row⟩ = .of .real (some (sVal r row)) := by
    simp only [mkPersistInit, r.isLt, ↓reduceDIte]
  unfold pInitScaleVal pFp32MemVal BlockState.readMemValue BlockState.readMemAs
  rw [hview, hcell]
  rfl

/-! ### Instance 1: Multi-Tile `NUM_SMS = 2`, `N_CHUNKS = 2` (4 Tiles / 2 per SM), Non-Divisible `K = 3, BK = 2` (`other=0.0`) -/

def cfg1 : PersistConfig :=
  mkPersistCfg 2 (by decide) Bool.true 3 2 (by decide) (by decide) (by decide) Bool.false

def swapFin2 : Fin 2 ≃ Fin 2 where
  toFun := fun x => ⟨1 - x.val, by omega⟩
  invFun := fun x => ⟨1 - x.val, by omega⟩
  left_inv := fun x => by fin_cases x <;> rfl
  right_inv := fun x => by fin_cases x <;> rfl

def gather1 : Fin 2 → Fin 2 ≃ Fin 2
  | ⟨0, _⟩ => swapFin2
  | ⟨1, _⟩ => Equiv.refl _

def expertOf1 : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, sm => sm.val
  | ⟨1, _⟩, sm => 1 - sm.val

noncomputable def aVal1 (r : Fin 2) (row kIdx : Nat) : ℝ :=
  (((r.val + 1) * (row + 1) + kIdx : Nat) : ℝ)

noncomputable def bVal1 (_r : Fin 2) (e kIdx col : Nat) : ℝ :=
  (((e + 1) + (kIdx % 2) + col : Nat) : ℝ)

/-- Initial state with **empty producer registers**, **`gemm_done_flag_ptr = 0`**,
**`gemm_counter = 0`**, and **nonzero `undefVal = 999`** on **non-divisible `K = 3, BK = 2`**. -/
noncomputable def init1 : DistState :=
  mkPersistInit cfg1 gather1 expertOf1 aVal1 bVal1 (fun _ _ => 1) 999

theorem init1_valid : PersistValidInit cfg1 gather1 expertOf1 init1 :=
  mkPersistInit_valid cfg1 gather1 expertOf1 aVal1 bVal1 (fun _ _ => 1) 999

/-- Witness that persistent SMs start with empty registers, `gemm_done_flag_ptr = 0`,
`gemm_counter = 0`, non-divisible `¬ (cfg1.BK ∣ cfg1.K)`, and multi-tile `chunkCount = 2`
(4 total tiles across 2 persistent SMs). -/
theorem d5_persist1_empty_regs_zero_flags_and_nondiv_k :
    ¬ (cfg1.BK ∣ cfg1.K) ∧
    chunkCount cfg1.twoChunks = 2 ∧
    (∀ r sm : Fin 2, (init1.context (persistProd r sm)).regs = fun _ _ _ => none) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      init1.cell (gemmDoneCell r.val ch.val) = .of .nat 0 ∧
      init1.cell (cntCell r.val ch.val) = .of .nat 0) :=
  ⟨by decide, rfl, fun _ _ => rfl, fun _ _ => ⟨rfl, rfl⟩⟩

theorem d5_persist1_all_judgments :
    SoundLaunch (persistentUnifiedLaunch cfg1 putCellWrites) ∧
    DRF (persistentUnifiedLaunch cfg1 putCellWrites) init1 ∧
    (∀ sched final,
      Run (persistentUnifiedLaunch cfg1 putCellWrites)
        ((persistentUnifiedLaunch cfg1 putCellWrites).initial init1) sched final →
      ¬ Fault (persistentUnifiedLaunch cfg1 putCellWrites) final) ∧
    Safe (persistentUnifiedLaunch cfg1 putCellWrites) init1 ∧
    CanCompleteFromEveryPrefix (persistentUnifiedLaunch cfg1 putCellWrites) init1 ∧
    Completes (persistentUnifiedLaunch cfg1 putCellWrites) init1 ∧
    ImplementsAll (persistentUnifiedLaunch cfg1 putCellWrites) init1
      (fun f => persistPost cfg1 gather1 expertOf1 init1 f.mem) :=
  ⟨persistent_sound cfg1 putCellWrites,
   persistent_drf cfg1 putCellWrites init1_valid,
   persistent_no_fault cfg1 putCellWrites init1_valid,
   persistent_safe cfg1 putCellWrites init1_valid,
   persistent_can_complete_from_every_prefix cfg1 putCellWrites init1_valid,
   persistent_completes cfg1 putCellWrites init1_valid,
   persistent_implements_all cfg1 putCellWrites init1_valid⟩

/-- End-to-end concrete numeric readbacks on every completed execution of
`persistentUnifiedLaunch cfg1` (`K = 3, BK = 2, undefVal = 999`, 2 chunks / 4 tiles across 2 SMs):
verifies exact `other=0.0` `A * B` in `grouped_gemm_out_ptr`, local sums in `symm_reduce_buffer`,
cross-rank allreduce outputs `67, 106, 145, 184` in `symm_output_buffer`, reset `gemm_counter = 0`,
published `gemm_done_flag_ptr = 1`, preserved `gather_index_ptr`, and exterior sentinel `73`. -/
theorem d5_persist1_numeric_readback
    {sched : Schedule} {final : Config (PersistentPC Bool.true)}
    (hrun : Run (persistentUnifiedLaunch cfg1 putCellWrites)
      ((persistentUnifiedLaunch cfg1 putCellWrites).initial init1) sched final)
    (hcomp : Complete final) :
    final.mem.cell (gemmCell 2 Bool.true 0 0 0) = .of .bf16 (some (14 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.true 0 1 0) = .of .bf16 (some (12 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.true 1 0 0) = .of .bf16 (some (21 : ℝ)) ∧
    final.mem.cell (gemmCell 2 Bool.true 1 1 0) = .of .bf16 (some (20 : ℝ)) ∧
    final.mem.cell (reduceCell 0 0) = .of .bf16 (some (26 : ℝ)) ∧
    final.mem.cell (reduceCell 1 0) = .of .bf16 (some (41 : ℝ)) ∧
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (67 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (106 : ℝ)) ∧
      final.mem.cell (outCell dst.val 2) = .of .bf16 (some (145 : ℝ)) ∧
      final.mem.cell (outCell dst.val 3) = .of .bf16 (some (184 : ℝ))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      final.mem.cell (cntCell r.val ch.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell (pGatherCell 0 0) = .of .int 1 ∧
    final.mem.cell persistOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, hred, hgemm, hflags, hframe⟩ :=
    (persistent_implements_all cfg1 putCellWrites init1_valid).2 sched final hrun hcomp
  have hexpVal : ∀ (r s : Fin 2) (c : Fin (totalCols 2 Bool.true)),
      persistExpectedInputs cfg1 gather1 expertOf1 init1 r s c =
        ∑ kIdx ∈ Finset.range 3, aVal1 r s.val kIdx * bVal1 r (expertOf1 r ((gather1 r).symm s)) kIdx c.val := by
    intro r s c
    unfold persistExpectedInputs
    rw [show cfg1.hasScale = Bool.false from rfl, show cfg1.K = 3 from rfl]
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine Finset.sum_congr rfl fun kIdx hk => ?_
    have hk3 : kIdx < 3 := Finset.mem_range.mp hk
    dsimp only [init1, cfg1]
    rw [pInitAVal_mk r s.val kIdx hk3, pInitBVal_mk r _ kIdx c.val hk3 c.isLt]
  have hG00 : final.mem.cell (gemmCell 2 Bool.true 0 0 0) = .of .bf16 (some (14 : ℝ)) := by
    have h := hgemm 0 0 ⟨0, by decide⟩
    rw [show gemmCell 2 Bool.true 0 0 0 = gemmCell cfg1.P cfg1.twoChunks (0 : Fin 2).val (0 : Fin 2).val (⟨0, by decide⟩ : Fin (totalCols cfg1.P cfg1.twoChunks)).val from rfl, h, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  have hG01 : final.mem.cell (gemmCell 2 Bool.true 0 1 0) = .of .bf16 (some (12 : ℝ)) := by
    have h := hgemm 0 1 ⟨0, by decide⟩
    rw [show gemmCell 2 Bool.true 0 1 0 = gemmCell cfg1.P cfg1.twoChunks (0 : Fin 2).val (1 : Fin 2).val (⟨0, by decide⟩ : Fin (totalCols cfg1.P cfg1.twoChunks)).val from rfl, h, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  have hG10 : final.mem.cell (gemmCell 2 Bool.true 1 0 0) = .of .bf16 (some (21 : ℝ)) := by
    have h := hgemm 1 0 ⟨0, by decide⟩
    rw [show gemmCell 2 Bool.true 1 0 0 = gemmCell cfg1.P cfg1.twoChunks (1 : Fin 2).val (0 : Fin 2).val (⟨0, by decide⟩ : Fin (totalCols cfg1.P cfg1.twoChunks)).val from rfl, h, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1]; norm_num
  have hG11 : final.mem.cell (gemmCell 2 Bool.true 1 1 0) = .of .bf16 (some (20 : ℝ)) := by
    have h := hgemm 1 1 ⟨0, by decide⟩
    rw [show gemmCell 2 Bool.true 1 1 0 = gemmCell cfg1.P cfg1.twoChunks (1 : Fin 2).val (1 : Fin 2).val (⟨0, by decide⟩ : Fin (totalCols cfg1.P cfg1.twoChunks)).val from rfl, h, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1]; norm_num
  have hR0 : final.mem.cell (reduceCell 0 0) = .of .bf16 (some (26 : ℝ)) := by
    have h := hred 0 ⟨0, by decide⟩; dsimp at h; rw [h, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1, swapFin2]; norm_num
  have hR1 : final.mem.cell (reduceCell 1 0) = .of .bf16 (some (41 : ℝ)) := by
    have h := hred 1 ⟨0, by decide⟩; dsimp at h; rw [h, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, expertOf1, gather1]; norm_num
  refine ⟨hG00, hG01, hG10, hG11, hR0, hR1, fun dst => ⟨?_, ?_, ?_, ?_⟩, hflags, ?_, ?_⟩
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
  · have hnotW : ¬ UnifiedScaledWritten 2 Bool.true (pGatherCell 0 0) :=
      isPersistInputAddr_not_written 2 Bool.true (by simp [IsPersistInputAddr, IsPersistInputRegion, pGatherCell])
    rw [hframe (pGatherCell 0 0) hnotW]; rfl
  · rw [hframe persistOtherAddr (persistOtherAddr_not_written 2 Bool.true)]; rfl

/-! ### Instance 2: Scaled Path (`hasScale = Bool.true`, `K = 3, BK = 2`, `N_CHUNKS = 2`, `undefVal = 999`) -/

def cfg2 : PersistConfig :=
  mkPersistCfg 2 (by decide) Bool.true 3 2 (by decide) (by decide) (by decide) Bool.true

noncomputable def sVal2 (r : Fin 2) (row : Nat) : ℝ :=
  ((r.val + 2 * row + 2 : Nat) : ℝ)

noncomputable def init2 : DistState :=
  mkPersistInit cfg2 gather1 expertOf1 aVal1 bVal1 sVal2 999

theorem init2_valid : PersistValidInit cfg2 gather1 expertOf1 init2 :=
  mkPersistInit_valid cfg2 gather1 expertOf1 aVal1 bVal1 sVal2 999

theorem d5_persist2_scaled_all_judgments :
    SoundLaunch (persistentUnifiedLaunch cfg2 putCellWrites) ∧
    DRF (persistentUnifiedLaunch cfg2 putCellWrites) init2 ∧
    Safe (persistentUnifiedLaunch cfg2 putCellWrites) init2 ∧
    CanCompleteFromEveryPrefix (persistentUnifiedLaunch cfg2 putCellWrites) init2 ∧
    Completes (persistentUnifiedLaunch cfg2 putCellWrites) init2 ∧
    ImplementsAll (persistentUnifiedLaunch cfg2 putCellWrites) init2
      (fun f => persistPost cfg2 gather1 expertOf1 init2 f.mem) :=
  ⟨persistent_sound cfg2 putCellWrites,
   persistent_drf cfg2 putCellWrites init2_valid,
   persistent_safe cfg2 putCellWrites init2_valid,
   persistent_can_complete_from_every_prefix cfg2 putCellWrites init2_valid,
   persistent_completes cfg2 putCellWrites init2_valid,
   persistent_implements_all cfg2 putCellWrites init2_valid⟩

theorem d5_persist2_scaled_numeric_readback
    {sched : Schedule} {final : Config (PersistentPC Bool.true)}
    (hrun : Run (persistentUnifiedLaunch cfg2 putCellWrites)
      ((persistentUnifiedLaunch cfg2 putCellWrites).initial init2) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (239 : ℝ)) ∧
      final.mem.cell (outCell dst.val 1) = .of .bf16 (some (389 : ℝ)) ∧
      final.mem.cell (outCell dst.val 2) = .of .bf16 (some (539 : ℝ)) ∧
      final.mem.cell (outCell dst.val 3) = .of .bf16 (some (689 : ℝ))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      final.mem.cell (cntCell r.val ch.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell persistOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, _, _, hflags, hframe⟩ :=
    (persistent_implements_all cfg2 putCellWrites init2_valid).2 sched final hrun hcomp
  have hexpVal : ∀ (r s : Fin 2) (c : Fin (totalCols 2 Bool.true)),
      persistExpectedInputs cfg2 gather1 expertOf1 init2 r s c =
        (∑ kIdx ∈ Finset.range 3, aVal1 r s.val kIdx * bVal1 r (expertOf1 r ((gather1 r).symm s)) kIdx c.val) *
          sVal2 r s.val := by
    intro r s c
    unfold persistExpectedInputs
    rw [show cfg2.hasScale = Bool.true from rfl, show cfg2.K = 3 from rfl]
    simp only [↓reduceIte]
    dsimp only [init2, cfg2]
    rw [pInitScaleVal_mk r s.val]
    congr 1
    refine Finset.sum_congr rfl fun kIdx hk => ?_
    have hk3 : kIdx < 3 := Finset.mem_range.mp hk
    rw [pInitAVal_mk r s.val kIdx hk3, pInitBVal_mk r _ kIdx c.val hk3 c.isLt]
  refine ⟨fun dst => ⟨?_, ?_, ?_, ?_⟩, hflags, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, sVal2, expertOf1, gather1, swapFin2]; norm_num
  · have h := hout dst ⟨1, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, sVal2, expertOf1, gather1, swapFin2]; norm_num
  · have h := hout dst ⟨2, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, sVal2, expertOf1, gather1, swapFin2]; norm_num
  · have h := hout dst ⟨3, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal1, bVal1, sVal2, expertOf1, gather1, swapFin2]; norm_num
  · rw [hframe persistOtherAddr (persistOtherAddr_not_written 2 Bool.true)]; rfl

/-! ### Instance 3: `P = 32, N_CHUNKS = 2` (`NUM_COMM_SM = 32, N = 64, K = 3, BK = 2`) -/

def cfg32 : PersistConfig :=
  mkPersistCfg 32 (by decide) Bool.true 3 2 (by decide) (by decide) (by decide) Bool.false

noncomputable def aVal32 (r : Fin 2) (row kIdx : Nat) : ℝ :=
  (((r.val + 1) + row + kIdx : Nat) : ℝ)

noncomputable def bVal32 (_r : Fin 2) (e kIdx col : Nat) : ℝ :=
  (((e + 1) + (if col = 63 then 2 else col % 2) + kIdx : Nat) : ℝ)

noncomputable def init32 : DistState :=
  mkPersistInit cfg32 gather1 expertOf1 aVal32 bVal32 (fun _ _ => 1) 999

theorem init32_valid : PersistValidInit cfg32 gather1 expertOf1 init32 :=
  mkPersistInit_valid cfg32 gather1 expertOf1 aVal32 bVal32 (fun _ _ => 1) 999

theorem d5_persist32_2chunk_all_judgments :
    SoundLaunch (persistentUnifiedLaunch cfg32 putCellWrites) ∧
    DRF (persistentUnifiedLaunch cfg32 putCellWrites) init32 ∧
    Safe (persistentUnifiedLaunch cfg32 putCellWrites) init32 ∧
    CanCompleteFromEveryPrefix (persistentUnifiedLaunch cfg32 putCellWrites) init32 ∧
    Completes (persistentUnifiedLaunch cfg32 putCellWrites) init32 ∧
    ImplementsAll (persistentUnifiedLaunch cfg32 putCellWrites) init32
      (fun f => persistPost cfg32 gather1 expertOf1 init32 f.mem) :=
  ⟨persistent_sound cfg32 putCellWrites,
   persistent_drf cfg32 putCellWrites init32_valid,
   persistent_safe cfg32 putCellWrites init32_valid,
   persistent_can_complete_from_every_prefix cfg32 putCellWrites init32_valid,
   persistent_completes cfg32 putCellWrites init32_valid,
   persistent_implements_all cfg32 putCellWrites init32_valid⟩

theorem d5_persist32_2chunk_numeric_readback
    {sched : Schedule} {final : Config (PersistentPC Bool.true)}
    (hrun : Run (persistentUnifiedLaunch cfg32 putCellWrites)
      ((persistentUnifiedLaunch cfg32 putCellWrites).initial init32) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 2,
      final.mem.cell (outCell dst.val 0) = .of .bf16 (some (95 : ℝ)) ∧
      final.mem.cell (outCell dst.val 63) = .of .bf16 (some (167 : ℝ))) ∧
    (∀ (r : Fin 2) (ch : Fin (chunkCount Bool.true)),
      final.mem.cell (cntCell r.val ch.val) = .of .int 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell persistOtherAddr = .of .bf16 (some (73 : ℝ)) := by
  obtain ⟨hout, _, _, hflags, hframe⟩ :=
    (persistent_implements_all cfg32 putCellWrites init32_valid).2 sched final hrun hcomp
  have hexpVal : ∀ (r s : Fin 2) (c : Fin (totalCols 32 Bool.true)),
      persistExpectedInputs cfg32 gather1 expertOf1 init32 r s c =
        ∑ kIdx ∈ Finset.range 3, aVal32 r s.val kIdx * bVal32 r (expertOf1 r ((gather1 r).symm s)) kIdx c.val := by
    intro r s c
    unfold persistExpectedInputs
    rw [show cfg32.hasScale = Bool.false from rfl, show cfg32.K = 3 from rfl]
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine Finset.sum_congr rfl fun kIdx hk => ?_
    have hk3 : kIdx < 3 := Finset.mem_range.mp hk
    dsimp only [init32, cfg32]
    rw [pInitAVal_mk r s.val kIdx hk3, pInitBVal_mk r _ kIdx c.val hk3 c.isLt]
  refine ⟨fun dst => ⟨?_, ?_⟩, hflags, ?_⟩
  · have h := hout dst ⟨0, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal32, bVal32, expertOf1, gather1, swapFin2]; norm_num
  · have h := hout dst ⟨63, by decide⟩; dsimp at h
    rw [h, expectedOutput_eq, hexpVal, hexpVal, hexpVal, hexpVal]
    simp [Finset.sum_range_succ, aVal32, bVal32, expertOf1, gather1, swapFin2]; norm_num
  · rw [hframe persistOtherAddr (persistOtherAddr_not_written 32 Bool.true)]; rfl

/-! ### Three Concrete Load-Bearing Negative Controls -/

/-- Negative Control 1: missing closing `__syncthreads()` at the persistent loop tail
(`persistentUnclosedBackedgeLaunch`) satisfies `SoundLaunch` and refutes `DRF` via an explicit
`DataRace` on `cntCell 0 0`. -/
theorem d5_persist_unclosed_backedge_races :
    SoundLaunch (persistentUnclosedBackedgeLaunch cfg1 putCellWrites) ∧
    ¬ DRF (persistentUnclosedBackedgeLaunch cfg1 putCellWrites) init1 :=
  ⟨persistent_unclosed_backedge_sound cfg1 putCellWrites,
   persistent_unclosed_backedge_not_drf cfg1 putCellWrites init1_valid⟩

/-- Negative Control 2: dropping the compiled persistent producer's `gemm_done_flag_ptr` release
(`persistentDroppedNotifyLaunch`) refutes both `Completes` and `CanCompleteFromEveryPrefix`. -/
theorem d5_persist_dropped_notify_blocks :
    ¬ Completes (persistentDroppedNotifyLaunch cfg1 putCellWrites) init1 ∧
    ¬ CanCompleteFromEveryPrefix (persistentDroppedNotifyLaunch cfg1 putCellWrites) init1 :=
  persistent_dropped_notify_not_completes cfg1 putCellWrites init1_valid

/-- Negative Control 3: compiled pinned release-only `gemm_counter` (`persistentRelOnlyLaunch`)
satisfies `SoundLaunch` and refutes `DRF` via an explicit `DataRace` on `cntCell 0 0`. -/
theorem d5_persist_relOnly_counter_races :
    SoundLaunch (persistentRelOnlyLaunch cfg1 putCellWrites) ∧
    ¬ DRF (persistentRelOnlyLaunch cfg1 putCellWrites) init1 :=
  ⟨persistent_release_only_counter_sound cfg1 putCellWrites,
   persistent_release_only_counter_not_drf cfg1 putCellWrites init1_valid⟩

/-! ### Audit Pins (100% N/N Parity) -/

#axiomsClean d5_persist1_empty_regs_zero_flags_and_nondiv_k
#axiomsClean d5_persist1_all_judgments
#axiomsClean d5_persist1_numeric_readback
#axiomsClean d5_persist2_scaled_all_judgments
#axiomsClean d5_persist2_scaled_numeric_readback
#axiomsClean d5_persist32_2chunk_all_judgments
#axiomsClean d5_persist32_2chunk_numeric_readback
#axiomsClean d5_persist_unclosed_backedge_races
#axiomsClean d5_persist_dropped_notify_blocks
#axiomsClean d5_persist_relOnly_counter_races

/-- info: Trust assumptions used by d5_persist1_empty_regs_zero_flags_and_nondiv_k:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist1_empty_regs_zero_flags_and_nondiv_k

/-- info: Trust assumptions used by d5_persist1_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist1_all_judgments

/-- info: Trust assumptions used by d5_persist1_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist1_numeric_readback

/-- info: Trust assumptions used by d5_persist2_scaled_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist2_scaled_all_judgments

/-- info: Trust assumptions used by d5_persist2_scaled_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist2_scaled_numeric_readback

/-- info: Trust assumptions used by d5_persist32_2chunk_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist32_2chunk_all_judgments

/-- info: Trust assumptions used by d5_persist32_2chunk_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist32_2chunk_numeric_readback

/-- info: Trust assumptions used by d5_persist_unclosed_backedge_races:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist_unclosed_backedge_races

/-- info: Trust assumptions used by d5_persist_dropped_notify_blocks:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist_dropped_notify_blocks

/-- info: Trust assumptions used by d5_persist_relOnly_counter_races:
  none -/
#guard_msgs in #print_trust_assumptions d5_persist_relOnly_counter_races

end VeriTile.Tests.Dist.D5PersistentProducer
