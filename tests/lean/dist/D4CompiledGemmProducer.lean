import bench.dist.moe.moe_reduce_rs.Proofs.CompiledGemmLaunch
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D4 Compiled GEMM Producer + A2A Consumer Launch (`#1590` Part 3)

Exercises ONLY public exports (**zero `open private`**) of `CompiledGemmProducer` and
`CompiledGemmLaunch`, sitting **beside** the six unchanged signed D4 rows. Producers start with
**empty registers** (`fun _ _ _ => none`), **`counter = 0`**, and **`ready = 0`**, and compute
every `input` row by executing the compiled D4 GEMM producer body (`d4GemmProdBody keep cfg`,
compiled under default `tritonDist.inferImplicitRegions = true`):

1. **Instance 1 (`keep = false`, nonpersistent, unscaled, `K = 4, BK = 2`, non-identity `gather`
   block permutation + intra-block row swaps, distinct experts):** full judgment suite
   (`SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`) plus
   concrete nonzero numeric readbacks extracted from `Completes` for `input` (`[30, 40, 86, 104]`
   on rank 0; `[54, 82, 170, 214]` on rank 1), `symm` (`70, 136, 190, 384`), `hostSum` (`206, 574`),
   `ready = 1`, `counter = 0`, read-only GEMM inputs, and exterior sentinel `73`.
2. **Instance 2 (`keep = false`, nonpersistent, scaled `if A_scale_ptr:` path, `K = 2, BK = 2`):**
   full judgment suite plus concrete nonzero scaled `A * B * A_scale` numeric readbacks (`input`
   `[10, 24, 100, 160]` and `[39, 72, 205, 300]`, `symm` `34, 111, 260, 505`, `hostSum` `145, 765`)
   and exterior sentinel `73`.
3. **Instance 3 (`keep = true`, persistent `other=0.0`, `K = 3, BK = 2` (`¬ 2 ∣ 3`), `undef = 1`):**
   full judgment suite plus exact numeric readbacks (`input` `[14, 20, 50, 62]` and
   `[29, 38, 77, 92]`, `symm` `34, 67, 112, 169`, `hostSum` `101, 281`) proving persistent
   `other=0.0` eliminates K-tail corruption on non-divisible `K`.
4. **Three concrete load-bearing negative controls:**
   - `d4_compiledGemm_kTail_corrupts`: on the exact same `cfgKTail` and `initKTail` (`K = 3, BK = 2,
     undef = 1`) as Instance 3, nonpersistent `keep = false` (`moe_reduce_rs_fixed.py:227-228` without
     `other=0.0`) refutes `ImplementsAll ... compiledGemmPost`.
   - `d4_compiledGemm_dropped_notify_blocks`: dropping the compiled producer's `ready` release store
     refutes `Completes ∧ CanCompleteFromEveryPrefix`.
   - `d4_compiledGemm_relOnly_counter_races`: compiled pinned release-only `counter`
     (`compiledGemmRelOnlyLaunch`, `moe_reduce_rs.py:243` `semantic="release"`) satisfies
     `SoundLaunch` and refutes `DRF`. -/

namespace VeriTile.Tests.Dist.D4CompiledGemmProducer

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerWords
open VeriTile.Bench.MoeReduceRS.A2AConsumerComplete
open VeriTile.Bench.MoeReduceRS.A2AConsumerPayload
open VeriTile.Bench.MoeReduceRS.CompiledGemmProducer
open VeriTile.Bench.MoeReduceRS.CompiledGemmLaunch
open VeriTile.Tests.FetchAddObservation (putCellWrites)

set_option linter.unusedVariables false

/-- Exterior frame address outside all D4 producer/consumer/GEMM-input regions. -/
def d4CompiledGemmOtherAddr : Addr := ⟨.global 0, "unrelated_d4_gemm_buf", 0⟩

private theorem d4CompiledGemmOtherAddr_not_written :
    ¬ IsCompiledWrittenRegion d4CompiledGemmOtherAddr.region := by
  intro hw
  rcases hw with hw | hw | hw | hw | hw | hw <;>
    simp [d4CompiledGemmOtherAddr] at hw

/-- Contiguous row-major `D4GemmConfig` constructor (`sam = K, sak = 1, sbe = K, sbk = 1, sbn = 1`). -/
def mkD4GemmCfg (K BK : Nat) (hBK : 0 < BK) (hK32 : K + BK ≤ 2147483648) (hasScale : Bool) :
    D4GemmConfig where
  K := K
  BK := BK
  hBK := hBK
  hK32 := hK32
  E := 2
  sam := K
  sak := 1
  sbe := K
  sbk := 1
  sbn := 1
  addressOf := fun reg => if hasScale && reg == "A_scale_ptr" then 1 else 0

/-- Generic constructor of a `CompiledGemmValidInit` `DistState` for contiguous row-major `A_ptr`
and `B_ptr` with **empty initial producer registers** (`fun _ _ _ => none`), `counter = 0`,
`ready = 0`, stale sentinels (`17, 23`) in `input`/`symm`, and exterior sentinel `73` at
`d4CompiledGemmOtherAddr`. -/
noncomputable def mkD4CompiledGemmInit (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (expertOf : Fin 2 → Fin 2 → Nat)
    (aVal : Fin 2 → Nat → Nat → ℝ)
    (bVal : Fin 2 → Nat → Nat → ℝ)
    (sVal : Fin 2 → Nat → ℝ)
    (undefVal : ℝ := 0) : DistState where
  numRanks := 2
  context := fun a =>
    match a with
    | .thread ⟨_, [_]⟩ 1 0 => ⟨fun _ _ _ => none, fun _ _ => undefVal, fun _ => 1⟩
    | _ => (symmInstalled firstCall).context a
  cell := fun q =>
    match q with
    | ⟨.global _, ⟨"M_ptr"⟩, 0⟩ => .of .int 4
    | ⟨.global r, ⟨"gather_index_ptr"⟩, off⟩ =>
      if hr : r < 2 then
        if off = 0 then .of .int (gatherRow blockPerm rowSwap ⟨r, hr⟩ 0 0).val
        else if off = 1 then .of .int (gatherRow blockPerm rowSwap ⟨r, hr⟩ 0 1).val
        else if off = 2 then .of .int (gatherRow blockPerm rowSwap ⟨r, hr⟩ 1 0).val
        else if off = 3 then .of .int (gatherRow blockPerm rowSwap ⟨r, hr⟩ 1 1).val
        else .of .int 0
      else .of .int 0
    | ⟨.global r, ⟨"expert_index_ptr"⟩, j⟩ =>
      if hr : r < 2 then if hj : j < 2 then .of .int (expertOf ⟨r, hr⟩ ⟨j, hj⟩) else .of .int 0
      else .of .int 0
    | ⟨.global r, ⟨"A_ptr"⟩, off⟩ =>
      if hr : r < 2 then fp16Cell (aVal ⟨r, hr⟩ (off / cfg.K) (off % cfg.K))
      else fp16Cell 0
    | ⟨.global r, ⟨"B_ptr"⟩, off⟩ =>
      if hr : r < 2 then fp16Cell (bVal ⟨r, hr⟩ (off / cfg.K) (off % cfg.K))
      else fp16Cell 0
    | ⟨.global r, ⟨"A_scale_ptr"⟩, row⟩ =>
      if hr : r < 2 then .of .real (some (sVal ⟨r, hr⟩ row))
      else .of .real (some 0)
    | ⟨.global _, ⟨"counter"⟩, _⟩ => .of .nat 0
    | ⟨.global _, ⟨"ready"⟩, _⟩ => .of .nat 0
    | ⟨.global _, ⟨"input"⟩, _⟩ => fp16Cell 17
    | ⟨.global _, ⟨"symm"⟩, _⟩ => fp16Cell 23
    | ⟨.global 0, ⟨"unrelated_d4_gemm_buf"⟩, 0⟩ => fp16Cell 73
    | q => (symmInstalled firstCall).cell q

private theorem mkD4CompiledGemmInit_valid (keep : Bool) (cfg : D4GemmConfig)
    (blockPerm : Fin 2 → Fin 2 ≃ Fin 2) (rowSwap : Fin 2 → Fin 2 → Bool)
    (expertOf : Fin 2 → Fin 2 → Nat)
    (aVal : Fin 2 → Nat → Nat → ℝ) (bVal : Fin 2 → Nat → Nat → ℝ)
    (sVal : Fin 2 → Nat → ℝ) (undefVal : ℝ := 0) :
    CompiledGemmValidInit keep cfg blockPerm rowSwap expertOf
      (mkD4CompiledGemmInit cfg blockPerm rowSwap expertOf aVal bVal sVal undefVal) := by
  refine ⟨rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r
    have hsame : DistState.SameLocal (ctaAgent r) (symmInstalled firstCall)
        (mkD4CompiledGemmInit cfg blockPerm rowSwap expertOf aVal bVal sVal undefVal) := by
      unfold DistState.SameLocal; fin_cases r <;> rfl
    exact (inv_memFree keep (.cta r) (startOf (.cta r))).sameLocal hsame (firstCall_start keep (.cta r))
  · intro r t
    have hsame : DistState.SameLocal (laneAgent r t) (symmInstalled firstCall)
        (mkD4CompiledGemmInit cfg blockPerm rowSwap expertOf aVal bVal sVal undefVal) := by
      unfold DistState.SameLocal; fin_cases r <;> fin_cases t <;> rfl
    exact (inv_memFree keep (.lane r t) (startOf (.lane r t))).sameLocal hsame (firstCall_start keep (.lane r t))
  · intro r j; fin_cases r <;> fin_cases j <;> rfl
  · intro r; fin_cases r <;> rfl
  · intro r; fin_cases r <;> rfl
  · refine ⟨fun r => ?_, fun q i => ?_⟩
    · have h1 : (mkD4CompiledGemmInit cfg blockPerm rowSwap expertOf aVal bVal sVal undefVal).cell (entryW r) =
          (symmInstalled firstCall).cell (entryW r) := by simp [mkD4CompiledGemmInit, entryW, Frontend.RegionHandoff.perCta]
      have h2 : (mkD4CompiledGemmInit cfg blockPerm rowSwap expertOf aVal bVal sVal undefVal).cell (exitW r) =
          (symmInstalled firstCall).cell (exitW r) := by simp [mkD4CompiledGemmInit, exitW, Frontend.RegionHandoff.perCta]
      rw [h1, h2]; exact firstCall_wordsZero.1 r
    · have h3 : (mkD4CompiledGemmInit cfg blockPerm rowSwap expertOf aVal bVal sVal undefVal).cell (symmBarrier q i) =
          (symmInstalled firstCall).cell (symmBarrier q i) := by simp [mkD4CompiledGemmInit, symmBarrier]
      rw [h3]; exact firstCall_wordsZero.2 q i
  · intro r; fin_cases r <;> rfl
  · intro r j i
    fin_cases r <;> fin_cases j <;> fin_cases i <;>
      simp [mkD4CompiledGemmInit, gatherCell]
  · intro r j
    fin_cases r <;> fin_cases j <;>
      simp [mkD4CompiledGemmInit, expertCell]

private theorem initAVal_mk {K BK : Nat} {hBK : 0 < BK} {hK32 : K + BK ≤ 2147483648}
    {hasScale : Bool} {bp : Fin 2 → Fin 2 ≃ Fin 2} {rs : Fin 2 → Fin 2 → Bool}
    {exp : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (row kIdx : Nat) (hk : kIdx < K) :
    initAVal (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal)
      (mkD4GemmCfg K BK hBK hK32 hasScale) r row kIdx = aVal r row kIdx := by
  have hKpos : 0 < K := Nat.lt_of_le_of_lt (Nat.zero_le _) hk
  have hdiv : (row * K + kIdx * 1) / K = row := by
    rw [Nat.mul_one, Nat.mul_comm, Nat.mul_add_div hKpos, Nat.div_eq_of_lt hk, Nat.add_zero]
  have hmod : (row * K + kIdx * 1) % K = kIdx := by
    rw [Nat.mul_one, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk]
  have hview : ((mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).view
      (gemmProd r 0)).mem "A_ptr" (row * K + kIdx * 1) =
      (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).cell
        ⟨.global r.val, "A_ptr", row * K + kIdx * 1⟩ := by
    fin_cases r <;> rfl
  have hcell : (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).cell
      ⟨.global r.val, "A_ptr", row * K + kIdx * 1⟩ = fp16Cell (aVal r row kIdx) := by
    simp only [mkD4CompiledGemmInit, mkD4GemmCfg, r.isLt, ↓reduceDIte, hdiv, hmod]
  unfold initAVal fp16MemVal BlockState.readMemValue BlockState.readMemAs
  rw [show (mkD4GemmCfg K BK hBK hK32 hasScale).sam = K from rfl,
      show (mkD4GemmCfg K BK hBK hK32 hasScale).sak = 1 from rfl, hview, hcell]
  rfl

private theorem initBVal_mk {K BK : Nat} {hBK : 0 < BK} {hK32 : K + BK ≤ 2147483648}
    {hasScale : Bool} {bp : Fin 2 → Fin 2 ≃ Fin 2} {rs : Fin 2 → Fin 2 → Bool}
    {exp : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (e kIdx : Nat) (hk : kIdx < K) :
    initBVal (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal)
      (mkD4GemmCfg K BK hBK hK32 hasScale) r e kIdx = bVal r e kIdx := by
  have hKpos : 0 < K := Nat.lt_of_le_of_lt (Nat.zero_le _) hk
  have hdiv : (e * K + kIdx * 1) / K = e := by
    rw [Nat.mul_one, Nat.mul_comm, Nat.mul_add_div hKpos, Nat.div_eq_of_lt hk, Nat.add_zero]
  have hmod : (e * K + kIdx * 1) % K = kIdx := by
    rw [Nat.mul_one, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hk]
  have hview : ((mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).view
      (gemmProd r 0)).mem "B_ptr" (e * K + kIdx * 1) =
      (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).cell
        ⟨.global r.val, "B_ptr", e * K + kIdx * 1⟩ := by
    fin_cases r <;> rfl
  have hcell : (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).cell
      ⟨.global r.val, "B_ptr", e * K + kIdx * 1⟩ = fp16Cell (bVal r e kIdx) := by
    simp only [mkD4CompiledGemmInit, mkD4GemmCfg, r.isLt, ↓reduceDIte, hdiv, hmod]
  unfold initBVal fp16MemVal BlockState.readMemValue BlockState.readMemAs
  rw [show (mkD4GemmCfg K BK hBK hK32 hasScale).sbe = K from rfl,
      show (mkD4GemmCfg K BK hBK hK32 hasScale).sbk = 1 from rfl, hview, hcell]
  rfl

private theorem initScaleVal_mk {K BK : Nat} {hBK : 0 < BK} {hK32 : K + BK ≤ 2147483648}
    {hasScale : Bool} {bp : Fin 2 → Fin 2 ≃ Fin 2} {rs : Fin 2 → Fin 2 → Bool}
    {exp : Fin 2 → Fin 2 → Nat}
    {aVal : Fin 2 → Nat → Nat → ℝ} {bVal : Fin 2 → Nat → Nat → ℝ}
    {sVal : Fin 2 → Nat → ℝ} {undefVal : ℝ}
    (r : Fin 2) (row : Nat) :
    initScaleVal (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal)
      (mkD4GemmCfg K BK hBK hK32 hasScale) r row = sVal r row := by
  have hview : ((mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).view
      (gemmProd r 0)).mem "A_scale_ptr" row =
      (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).cell
        ⟨.global r.val, "A_scale_ptr", row⟩ := by
    fin_cases r <;> rfl
  have hcell : (mkD4CompiledGemmInit (mkD4GemmCfg K BK hBK hK32 hasScale) bp rs exp aVal bVal sVal undefVal).cell
      ⟨.global r.val, "A_scale_ptr", row⟩ = .of .real (some (sVal r row)) := by
    simp only [mkD4CompiledGemmInit, r.isLt, ↓reduceDIte]
  unfold initScaleVal fp32MemVal BlockState.readMemValue BlockState.readMemAs
  rw [hview, hcell]
  rfl

/-! ### Shared Non-Identity Gather Routing & Distinct Experts -/

/-- Non-identity block permutation: rank 0 keeps blocks `(0, 1)`; rank 1 swaps blocks `(1, 0)`. -/
def blockPerm1 : Fin 2 → Fin 2 ≃ Fin 2
  | ⟨0, _⟩ => Equiv.refl _
  | ⟨1, _⟩ => Equiv.swap 0 1

/-- Intra-block row swaps on both ranks. -/
def rowSwap1 : Fin 2 → Fin 2 → Bool
  | ⟨0, _⟩, ⟨0, _⟩ => Bool.false
  | ⟨0, _⟩, ⟨1, _⟩ => Bool.true
  | ⟨1, _⟩, ⟨0, _⟩ => Bool.true
  | ⟨1, _⟩, ⟨1, _⟩ => Bool.false

/-- Distinct experts per block and per rank (`rank 0: [0, 1]`, `rank 1: [1, 0]`). -/
def expertOf1 : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 0
  | ⟨0, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => 0

/-! ### Instance 1: Nonpersistent (`keep = false`), Unscaled, `K = 4, BK = 2` -/

def cfg1 : D4GemmConfig := mkD4GemmCfg 4 2 (by decide) (by decide) Bool.false

def aVal1 (r : Fin 2) (row k : Nat) : ℝ := (((r.val + 1) * (row + 1) + k : Nat) : ℝ)

def bVal1 (r : Fin 2) (e k : Nat) : ℝ := (((r.val + 1) + 2 * e + k : Nat) : ℝ)

noncomputable def init1 : DistState :=
  mkD4CompiledGemmInit cfg1 blockPerm1 rowSwap1 expertOf1 aVal1 bVal1 (fun _ _ => 1) 0

private theorem init1_valid : CompiledGemmValidInit Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 init1 :=
  mkD4CompiledGemmInit_valid Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 aVal1 bVal1 (fun _ _ => 1) 0

theorem d4_compiledGemm1_empty_regs_and_zero_flags :
    (∀ r j : Fin 2, (init1.context (gemmProd r j)).regs = fun _ _ _ => none) ∧
    (∀ r : Fin 2, init1.cell (counterAddr r.val) = .of .nat 0 ∧ init1.cell (readyAddr r.val) = .of .nat 0) :=
  ⟨init1_valid.2.2.2.1, fun r => ⟨init1_valid.2.2.2.2.1 r, init1_valid.2.2.2.2.2.1 r⟩⟩

theorem d4_compiledGemm1_all_judgments :
    SoundLaunch (compiledGemmLaunch Bool.false cfg1 putCellWrites) ∧
    DRF (compiledGemmLaunch Bool.false cfg1 putCellWrites) init1 ∧
    Safe (compiledGemmLaunch Bool.false cfg1 putCellWrites) init1 ∧
    CanCompleteFromEveryPrefix (compiledGemmLaunch Bool.false cfg1 putCellWrites) init1 ∧
    Completes (compiledGemmLaunch Bool.false cfg1 putCellWrites) init1 ∧
    ImplementsAll (compiledGemmLaunch Bool.false cfg1 putCellWrites) init1
      (compiledGemmPost cfg1 blockPerm1 expertOf1 init1) :=
  ⟨compiledGemm_sound Bool.false cfg1 putCellWrites,
   compiledGemm_drf Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites init1_valid,
   compiledGemm_safe Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites init1_valid,
   compiledGemm_can_complete_from_every_prefix Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites init1_valid,
   compiledGemm_completes Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites init1_valid,
   compiledGemm_implements_all Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites init1_valid
     (Or.inr (by decide))⟩

theorem d4_compiledGemm1_numeric_readback :
    ∃ sched f,
      Run (compiledGemmLaunch Bool.false cfg1 putCellWrites)
        ((compiledGemmLaunch Bool.false cfg1 putCellWrites).initial init1) sched f ∧
      Complete f ∧
      f.mem.cell (inAddr 0 0) = fp16Cell 30 ∧
      f.mem.cell (inAddr 0 1) = fp16Cell 40 ∧
      f.mem.cell (inAddr 0 2) = fp16Cell 86 ∧
      f.mem.cell (inAddr 0 3) = fp16Cell 104 ∧
      f.mem.cell (inAddr 1 0) = fp16Cell 54 ∧
      f.mem.cell (inAddr 1 1) = fp16Cell 82 ∧
      f.mem.cell (inAddr 1 2) = fp16Cell 170 ∧
      f.mem.cell (inAddr 1 3) = fp16Cell 214 ∧
      f.mem.cell (symAddr 0 0) = fp16Cell 70 ∧
      f.mem.cell (symAddr 0 1) = fp16Cell 136 ∧
      f.mem.cell (symAddr 1 0) = fp16Cell 190 ∧
      f.mem.cell (symAddr 1 1) = fp16Cell 384 ∧
      hostSum f.mem 0 = 206 ∧
      hostSum f.mem 1 = 574 ∧
      (∀ r : Fin 2, f.mem.cell (readyAddr r.val) = .of .nat 1 ∧
        f.mem.cell (counterAddr r.val) = .of .int 0) ∧
      f.mem.cell d4CompiledGemmOtherAddr = fp16Cell 73 := by
  obtain ⟨sched, f, hrun, hfin, _⟩ :=
    compiledGemm_completes Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites init1_valid
  have hpost := (compiledGemm_implements_all Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites
    init1_valid (Or.inr (by decide))).2 sched f hrun hfin
  obtain ⟨hsym, hhost, hin, hflags, hframe⟩ := hpost
  have hexp : ∀ r : Fin 2, ∀ row : Nat,
      gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 r row =
      ∑ kIdx ∈ Finset.range 4, aVal1 r row kIdx * bVal1 r (expertOf1 r (ownerBlock blockPerm1 r row)) kIdx := by
    intro r row
    unfold gemmExpectedRow
    rw [show cfg1.hasScale = Bool.false from rfl, show cfg1.K = 4 from rfl]
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine Finset.sum_congr rfl fun kIdx hk => ?_
    have hk4 : kIdx < 4 := Finset.mem_range.mp hk
    dsimp only [init1, cfg1]
    rw [initAVal_mk r row kIdx hk4, initBVal_mk r _ kIdx hk4]
  have h00 : gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 0 0 = 30 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal1, bVal1]; norm_num
  have h01 : gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 0 1 = 40 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal1, bVal1]; norm_num
  have h02 : gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 0 2 = 86 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal1, bVal1]; norm_num
  have h03 : gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 0 3 = 104 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal1, bVal1]; norm_num
  have h10 : gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 1 0 = 54 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_left, expertOf1, aVal1, bVal1]; norm_num
  have h11 : gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 1 1 = 82 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_left, expertOf1, aVal1, bVal1]; norm_num
  have h12 : gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 1 2 = 170 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_right, expertOf1, aVal1, bVal1]; norm_num
  have h13 : gemmExpectedRow cfg1 blockPerm1 expertOf1 init1 1 3 = 214 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_right, expertOf1, aVal1, bVal1]; norm_num
  have hs00 : f.mem.cell (symAddr 0 0) = fp16Cell 70 := by
    have h := hsym 0 0; simp only [Fin.val_zero] at h; rw [h00, h01] at h; norm_num at h; exact h
  have hs01 : f.mem.cell (symAddr 0 1) = fp16Cell 136 := by
    have h := hsym 0 1; simp only [Fin.val_zero, Fin.val_one] at h; rw [h10, h11] at h; norm_num at h; exact h
  have hs10 : f.mem.cell (symAddr 1 0) = fp16Cell 190 := by
    have h := hsym 1 0; simp only [Fin.val_zero, Fin.val_one] at h; rw [h02, h03] at h; norm_num at h; exact h
  have hs11 : f.mem.cell (symAddr 1 1) = fp16Cell 384 := by
    have h := hsym 1 1; simp only [Fin.val_one] at h; rw [h12, h13] at h; norm_num at h; exact h
  refine ⟨sched, f, hrun, hfin, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hs00, hs01, hs10, hs11, ?_, ?_, hflags, ?_⟩
  · simpa [h00] using hin 0 ⟨0, by decide⟩
  · simpa [h01] using hin 0 ⟨1, by decide⟩
  · simpa [h02] using hin 0 ⟨2, by decide⟩
  · simpa [h03] using hin 0 ⟨3, by decide⟩
  · simpa [h10] using hin 1 ⟨0, by decide⟩
  · simpa [h11] using hin 1 ⟨1, by decide⟩
  · simpa [h12] using hin 1 ⟨2, by decide⟩
  · simpa [h13] using hin 1 ⟨3, by decide⟩
  · rw [hostSum, hs00, hs01, fp16Val_cell, fp16Val_cell]; norm_num
  · rw [hostSum, hs10, hs11, fp16Val_cell, fp16Val_cell]; norm_num
  · rw [hframe d4CompiledGemmOtherAddr d4CompiledGemmOtherAddr_not_written]; rfl

/-! ### Instance 2: Nonpersistent (`keep = false`), Scaled (`hasScale = true`), `K = 2, BK = 2` -/

def cfg2 : D4GemmConfig := mkD4GemmCfg 2 2 (by decide) (by decide) Bool.true

def aVal2 (r : Fin 2) (row k : Nat) : ℝ := (((r.val + 1) + row + k : Nat) : ℝ)

def bVal2 (r : Fin 2) (e k : Nat) : ℝ := ((1 + 2 * e + r.val + k : Nat) : ℝ)

def sVal2 (r : Fin 2) (row : Nat) : ℝ := (((r.val + 2) + row : Nat) : ℝ)

noncomputable def init2 : DistState :=
  mkD4CompiledGemmInit cfg2 blockPerm1 rowSwap1 expertOf1 aVal2 bVal2 sVal2 0

private theorem init2_valid : CompiledGemmValidInit Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 init2 :=
  mkD4CompiledGemmInit_valid Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 aVal2 bVal2 sVal2 0

theorem d4_compiledGemm2_scaled_all_judgments :
    SoundLaunch (compiledGemmLaunch Bool.false cfg2 putCellWrites) ∧
    DRF (compiledGemmLaunch Bool.false cfg2 putCellWrites) init2 ∧
    Safe (compiledGemmLaunch Bool.false cfg2 putCellWrites) init2 ∧
    CanCompleteFromEveryPrefix (compiledGemmLaunch Bool.false cfg2 putCellWrites) init2 ∧
    Completes (compiledGemmLaunch Bool.false cfg2 putCellWrites) init2 ∧
    ImplementsAll (compiledGemmLaunch Bool.false cfg2 putCellWrites) init2
      (compiledGemmPost cfg2 blockPerm1 expertOf1 init2) :=
  ⟨compiledGemm_sound Bool.false cfg2 putCellWrites,
   compiledGemm_drf Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 putCellWrites init2_valid,
   compiledGemm_safe Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 putCellWrites init2_valid,
   compiledGemm_can_complete_from_every_prefix Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 putCellWrites init2_valid,
   compiledGemm_completes Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 putCellWrites init2_valid,
   compiledGemm_implements_all Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 putCellWrites init2_valid
     (Or.inr (by decide))⟩

theorem d4_compiledGemm2_scaled_numeric_readback :
    ∃ sched f,
      Run (compiledGemmLaunch Bool.false cfg2 putCellWrites)
        ((compiledGemmLaunch Bool.false cfg2 putCellWrites).initial init2) sched f ∧
      Complete f ∧
      f.mem.cell (inAddr 0 0) = fp16Cell 10 ∧
      f.mem.cell (inAddr 0 1) = fp16Cell 24 ∧
      f.mem.cell (inAddr 0 2) = fp16Cell 100 ∧
      f.mem.cell (inAddr 0 3) = fp16Cell 160 ∧
      f.mem.cell (inAddr 1 0) = fp16Cell 39 ∧
      f.mem.cell (inAddr 1 1) = fp16Cell 72 ∧
      f.mem.cell (inAddr 1 2) = fp16Cell 205 ∧
      f.mem.cell (inAddr 1 3) = fp16Cell 300 ∧
      hostSum f.mem 0 = 145 ∧
      hostSum f.mem 1 = 765 ∧
      f.mem.cell d4CompiledGemmOtherAddr = fp16Cell 73 := by
  obtain ⟨sched, f, hrun, hfin, _⟩ :=
    compiledGemm_completes Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 putCellWrites init2_valid
  have hpost := (compiledGemm_implements_all Bool.false cfg2 blockPerm1 rowSwap1 expertOf1 putCellWrites
    init2_valid (Or.inr (by decide))).2 sched f hrun hfin
  obtain ⟨hsym, _, hin, _, hframe⟩ := hpost
  have hexp : ∀ r : Fin 2, ∀ row : Nat,
      gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 r row =
      (∑ kIdx ∈ Finset.range 2, aVal2 r row kIdx * bVal2 r (expertOf1 r (ownerBlock blockPerm1 r row)) kIdx) *
        sVal2 r row := by
    intro r row
    unfold gemmExpectedRow
    rw [show cfg2.hasScale = Bool.true from rfl, show cfg2.K = 2 from rfl]
    simp only [↓reduceIte]
    congr 1
    · refine Finset.sum_congr rfl fun kIdx hk => ?_
      have hk2 : kIdx < 2 := Finset.mem_range.mp hk
      dsimp only [init2, cfg2]
      rw [initAVal_mk r row kIdx hk2, initBVal_mk r _ kIdx hk2]
    · exact initScaleVal_mk r row
  have h00 : gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 0 0 = 10 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal2, bVal2, sVal2]; norm_num
  have h01 : gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 0 1 = 24 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal2, bVal2, sVal2]; norm_num
  have h02 : gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 0 2 = 100 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal2, bVal2, sVal2]; norm_num
  have h03 : gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 0 3 = 160 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal2, bVal2, sVal2]; norm_num
  have h10 : gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 1 0 = 39 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_left, expertOf1, aVal2, bVal2, sVal2]; norm_num
  have h11 : gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 1 1 = 72 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_left, expertOf1, aVal2, bVal2, sVal2]; norm_num
  have h12 : gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 1 2 = 205 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_right, expertOf1, aVal2, bVal2, sVal2]; norm_num
  have h13 : gemmExpectedRow cfg2 blockPerm1 expertOf1 init2 1 3 = 300 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_right, expertOf1, aVal2, bVal2, sVal2]; norm_num
  have hs00 : f.mem.cell (symAddr 0 0) = fp16Cell 34 := by
    have h := hsym 0 0; simp only [Fin.val_zero] at h; rw [h00, h01] at h; norm_num at h; exact h
  have hs01 : f.mem.cell (symAddr 0 1) = fp16Cell 111 := by
    have h := hsym 0 1; simp only [Fin.val_zero, Fin.val_one] at h; rw [h10, h11] at h; norm_num at h; exact h
  have hs10 : f.mem.cell (symAddr 1 0) = fp16Cell 260 := by
    have h := hsym 1 0; simp only [Fin.val_zero, Fin.val_one] at h; rw [h02, h03] at h; norm_num at h; exact h
  have hs11 : f.mem.cell (symAddr 1 1) = fp16Cell 505 := by
    have h := hsym 1 1; simp only [Fin.val_one] at h; rw [h12, h13] at h; norm_num at h; exact h
  refine ⟨sched, f, hrun, hfin, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [h00] using hin 0 ⟨0, by decide⟩
  · simpa [h01] using hin 0 ⟨1, by decide⟩
  · simpa [h02] using hin 0 ⟨2, by decide⟩
  · simpa [h03] using hin 0 ⟨3, by decide⟩
  · simpa [h10] using hin 1 ⟨0, by decide⟩
  · simpa [h11] using hin 1 ⟨1, by decide⟩
  · simpa [h12] using hin 1 ⟨2, by decide⟩
  · simpa [h13] using hin 1 ⟨3, by decide⟩
  · rw [hostSum, hs00, hs01, fp16Val_cell, fp16Val_cell]; norm_num
  · rw [hostSum, hs10, hs11, fp16Val_cell, fp16Val_cell]; norm_num
  · rw [hframe d4CompiledGemmOtherAddr d4CompiledGemmOtherAddr_not_written]; rfl

/-! ### Instance 3: Persistent (`keep = true`, `other=0.0`), `K = 3, BK = 2` (`¬ 2 ∣ 3`), `undef = 1` -/

def cfgKTail : D4GemmConfig := mkD4GemmCfg 3 2 (by decide) (by decide) Bool.false

noncomputable def initKTail : DistState :=
  mkD4CompiledGemmInit cfgKTail blockPerm1 rowSwap1 expertOf1 aVal2 bVal2 (fun _ _ => 1) 1

private theorem initKTail_valid_persist :
    CompiledGemmValidInit Bool.true cfgKTail blockPerm1 rowSwap1 expertOf1 initKTail :=
  mkD4CompiledGemmInit_valid Bool.true cfgKTail blockPerm1 rowSwap1 expertOf1 aVal2 bVal2 (fun _ _ => 1) 1

private theorem initKTail_valid_nonpersist :
    CompiledGemmValidInit Bool.false cfgKTail blockPerm1 rowSwap1 expertOf1 initKTail :=
  mkD4CompiledGemmInit_valid Bool.false cfgKTail blockPerm1 rowSwap1 expertOf1 aVal2 bVal2 (fun _ _ => 1) 1

theorem d4_compiledGemm3_persist_kTail_all_judgments :
    SoundLaunch (compiledGemmLaunch Bool.true cfgKTail putCellWrites) ∧
    DRF (compiledGemmLaunch Bool.true cfgKTail putCellWrites) initKTail ∧
    Safe (compiledGemmLaunch Bool.true cfgKTail putCellWrites) initKTail ∧
    CanCompleteFromEveryPrefix (compiledGemmLaunch Bool.true cfgKTail putCellWrites) initKTail ∧
    Completes (compiledGemmLaunch Bool.true cfgKTail putCellWrites) initKTail ∧
    ImplementsAll (compiledGemmLaunch Bool.true cfgKTail putCellWrites) initKTail
      (compiledGemmPost cfgKTail blockPerm1 expertOf1 initKTail) :=
  ⟨compiledGemm_sound Bool.true cfgKTail putCellWrites,
   compiledGemm_drf Bool.true cfgKTail blockPerm1 rowSwap1 expertOf1 putCellWrites initKTail_valid_persist,
   compiledGemm_safe Bool.true cfgKTail blockPerm1 rowSwap1 expertOf1 putCellWrites initKTail_valid_persist,
   compiledGemm_can_complete_from_every_prefix Bool.true cfgKTail blockPerm1 rowSwap1 expertOf1 putCellWrites initKTail_valid_persist,
   compiledGemm_completes Bool.true cfgKTail blockPerm1 rowSwap1 expertOf1 putCellWrites initKTail_valid_persist,
   compiledGemm_persistent_implements_all cfgKTail blockPerm1 rowSwap1 expertOf1 putCellWrites initKTail_valid_persist⟩

theorem d4_compiledGemm3_persist_kTail_numeric_readback :
    ∃ sched f,
      Run (compiledGemmLaunch Bool.true cfgKTail putCellWrites)
        ((compiledGemmLaunch Bool.true cfgKTail putCellWrites).initial initKTail) sched f ∧
      Complete f ∧
      f.mem.cell (inAddr 0 0) = fp16Cell 14 ∧
      f.mem.cell (inAddr 0 1) = fp16Cell 20 ∧
      f.mem.cell (inAddr 0 2) = fp16Cell 50 ∧
      f.mem.cell (inAddr 0 3) = fp16Cell 62 ∧
      f.mem.cell (inAddr 1 0) = fp16Cell 29 ∧
      f.mem.cell (inAddr 1 1) = fp16Cell 38 ∧
      f.mem.cell (inAddr 1 2) = fp16Cell 77 ∧
      f.mem.cell (inAddr 1 3) = fp16Cell 92 ∧
      hostSum f.mem 0 = 101 ∧
      hostSum f.mem 1 = 281 ∧
      f.mem.cell d4CompiledGemmOtherAddr = fp16Cell 73 := by
  obtain ⟨sched, f, hrun, hfin, _⟩ :=
    compiledGemm_completes Bool.true cfgKTail blockPerm1 rowSwap1 expertOf1 putCellWrites initKTail_valid_persist
  have hpost := (compiledGemm_persistent_implements_all cfgKTail blockPerm1 rowSwap1 expertOf1 putCellWrites
    initKTail_valid_persist).2 sched f hrun hfin
  obtain ⟨hsym, _, hin, _, hframe⟩ := hpost
  have hexp : ∀ r : Fin 2, ∀ row : Nat,
      gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail r row =
      ∑ kIdx ∈ Finset.range 3, aVal2 r row kIdx * bVal2 r (expertOf1 r (ownerBlock blockPerm1 r row)) kIdx := by
    intro r row
    unfold gemmExpectedRow
    rw [show cfgKTail.hasScale = Bool.false from rfl, show cfgKTail.K = 3 from rfl]
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine Finset.sum_congr rfl fun kIdx hk => ?_
    have hk3 : kIdx < 3 := Finset.mem_range.mp hk
    dsimp only [initKTail, cfgKTail]
    rw [initAVal_mk r row kIdx hk3, initBVal_mk r _ kIdx hk3]
  have h00 : gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail 0 0 = 14 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal2, bVal2]; norm_num
  have h01 : gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail 0 1 = 20 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal2, bVal2]; norm_num
  have h02 : gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail 0 2 = 50 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal2, bVal2]; norm_num
  have h03 : gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail 0 3 = 62 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, expertOf1, aVal2, bVal2]; norm_num
  have h10 : gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail 1 0 = 29 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_left, expertOf1, aVal2, bVal2]; norm_num
  have h11 : gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail 1 1 = 38 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_left, expertOf1, aVal2, bVal2]; norm_num
  have h12 : gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail 1 2 = 77 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_right, expertOf1, aVal2, bVal2]; norm_num
  have h13 : gemmExpectedRow cfgKTail blockPerm1 expertOf1 initKTail 1 3 = 92 := by
    rw [hexp]; simp [Finset.sum_range_succ, ownerBlock, blockPerm1, Equiv.symm_swap, Equiv.swap_apply_right, expertOf1, aVal2, bVal2]; norm_num
  have hs00 : f.mem.cell (symAddr 0 0) = fp16Cell 34 := by
    have h := hsym 0 0; simp only [Fin.val_zero] at h; rw [h00, h01] at h; norm_num at h; exact h
  have hs01 : f.mem.cell (symAddr 0 1) = fp16Cell 67 := by
    have h := hsym 0 1; simp only [Fin.val_zero, Fin.val_one] at h; rw [h10, h11] at h; norm_num at h; exact h
  have hs10 : f.mem.cell (symAddr 1 0) = fp16Cell 112 := by
    have h := hsym 1 0; simp only [Fin.val_zero, Fin.val_one] at h; rw [h02, h03] at h; norm_num at h; exact h
  have hs11 : f.mem.cell (symAddr 1 1) = fp16Cell 169 := by
    have h := hsym 1 1; simp only [Fin.val_one] at h; rw [h12, h13] at h; norm_num at h; exact h
  refine ⟨sched, f, hrun, hfin, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [h00] using hin 0 ⟨0, by decide⟩
  · simpa [h01] using hin 0 ⟨1, by decide⟩
  · simpa [h02] using hin 0 ⟨2, by decide⟩
  · simpa [h03] using hin 0 ⟨3, by decide⟩
  · simpa [h10] using hin 1 ⟨0, by decide⟩
  · simpa [h11] using hin 1 ⟨1, by decide⟩
  · simpa [h12] using hin 1 ⟨2, by decide⟩
  · simpa [h13] using hin 1 ⟨3, by decide⟩
  · rw [hostSum, hs00, hs01, fp16Val_cell, fp16Val_cell]; norm_num
  · rw [hostSum, hs10, hs11, fp16Val_cell, fp16Val_cell]; norm_num
  · rw [hframe d4CompiledGemmOtherAddr d4CompiledGemmOtherAddr_not_written]; rfl

/-! ### Three Concrete Load-Bearing Negative Controls -/

/-- Negative Control 1 (`K = 3, BK = 2`, `¬ 2 ∣ 3`, `undef = 1`): on the exact same `cfgKTail` and
`initKTail` as Instance 3, nonpersistent `keep = false` (`moe_reduce_rs_fixed.py:227-228` without
`other=0.0`) injects `undef = 1` into the K-tail and refutes `ImplementsAll ... compiledGemmPost`. -/
theorem d4_compiledGemm_kTail_corrupts :
    ¬ ImplementsAll (compiledGemmLaunch Bool.false cfgKTail putCellWrites) initKTail
        (compiledGemmPost cfgKTail blockPerm1 expertOf1 initKTail) :=
  compiledGemm_kTail_corrupts_output cfgKTail blockPerm1 rowSwap1 expertOf1 putCellWrites
    initKTail_valid_nonpersist (by decide) rfl (fun _ _ => rfl)

/-- Negative Control 2: dropping the compiled producer's `ready` release store refutes both
`Completes` and `CanCompleteFromEveryPrefix`. -/
theorem d4_compiledGemm_dropped_notify_blocks :
    ¬ Completes (compiledGemmDroppedNotifyLaunch Bool.false cfg1 putCellWrites) init1 ∧
    ¬ CanCompleteFromEveryPrefix (compiledGemmDroppedNotifyLaunch Bool.false cfg1 putCellWrites) init1 :=
  compiledGemm_dropped_notify_not_completes Bool.false cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites init1_valid

/-- Negative Control 3: compiled pinned release-only `counter` (`compiledGemmRelOnlyLaunch`,
`moe_reduce_rs.py:243` `semantic="release"`) satisfies `SoundLaunch` and refutes `DRF`. -/
theorem d4_compiledGemm_relOnly_counter_races :
    SoundLaunch (compiledGemmRelOnlyLaunch cfg1 putCellWrites) ∧
    ¬ DRF (compiledGemmRelOnlyLaunch cfg1 putCellWrites) init1 :=
  ⟨compiledGemm_release_only_counter_sound cfg1 putCellWrites,
   compiledGemm_release_only_counter_not_drf cfg1 blockPerm1 rowSwap1 expertOf1 putCellWrites init1_valid⟩

/-! ### Audit Pins (100% matched `#axiomsClean` and `#guard_msgs in #print_trust_assumptions`) -/

#axiomsClean d4_compiledGemm1_empty_regs_and_zero_flags
#axiomsClean d4_compiledGemm1_all_judgments
#axiomsClean d4_compiledGemm1_numeric_readback
#axiomsClean d4_compiledGemm2_scaled_all_judgments
#axiomsClean d4_compiledGemm2_scaled_numeric_readback
#axiomsClean d4_compiledGemm3_persist_kTail_all_judgments
#axiomsClean d4_compiledGemm3_persist_kTail_numeric_readback
#axiomsClean d4_compiledGemm_kTail_corrupts
#axiomsClean d4_compiledGemm_dropped_notify_blocks
#axiomsClean d4_compiledGemm_relOnly_counter_races

/-- info: Trust assumptions used by d4_compiledGemm1_empty_regs_and_zero_flags:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm1_empty_regs_and_zero_flags
/-- info: Trust assumptions used by d4_compiledGemm1_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm1_all_judgments
/-- info: Trust assumptions used by d4_compiledGemm1_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm1_numeric_readback
/-- info: Trust assumptions used by d4_compiledGemm2_scaled_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm2_scaled_all_judgments
/-- info: Trust assumptions used by d4_compiledGemm2_scaled_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm2_scaled_numeric_readback
/-- info: Trust assumptions used by d4_compiledGemm3_persist_kTail_all_judgments:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm3_persist_kTail_all_judgments
/-- info: Trust assumptions used by d4_compiledGemm3_persist_kTail_numeric_readback:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm3_persist_kTail_numeric_readback
/-- info: Trust assumptions used by d4_compiledGemm_kTail_corrupts:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm_kTail_corrupts
/-- info: Trust assumptions used by d4_compiledGemm_dropped_notify_blocks:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm_dropped_notify_blocks
/-- info: Trust assumptions used by d4_compiledGemm_relOnly_counter_races:
  none -/
#guard_msgs in #print_trust_assumptions d4_compiledGemm_relOnly_counter_races

end VeriTile.Tests.Dist.D4CompiledGemmProducer
