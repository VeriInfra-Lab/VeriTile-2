-- Source: bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py:566-647 (repo-local repaired variant of ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_ar.py:563-642; full body lines 585-647, sync slice lines 619-628; 1b hand transcription, not AST-checked by check_sources.py)
-- Licence: MIT
-- Changes: 1b hand transcription of the non-cooperative (`use_cooperative=False`) specialization of the repo-local repaired `reduce_topk_allreduce_kernel` (`bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py:566-647`, full body lines 585-647) and its synchronization slice (`moe_reduce_ar_fixed.py:619-628`), proving the W1+W4 model race (`¬ DRF`, not a `#1709` finding) and solo-CTA projection
import bench.dist.moe.moe_reduce_ar.Kernels
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Judgment
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Compiled W1 + W4 Model Race for D5 Non-Cooperative Fallback (`use_cooperative=False`, `#1517` Part 8)

Sits **beside** the 11 unchanged signed D5 rows (`228–238`) and the signed `#1788` parametric D5 rows.

Under VeriTile's signed W4 + W1 frontend projection (`lowerW4` in
`VeriTile/Dist/Frontend/TritonDist/Segments.lean`), `barrier_on_this_grid(grid_barrier_ptr, use_cooperative=False)`
lowers `unsafe_barrier_on_this_grid(grid_barrier_ptr)` (nvidia `common_ops.py:61–85`, TD `7908e4ea`) to:
1. opening `__syncthreads()` (`.phase` counter bump + wait on the CTA's own phase counter);
2. `.access .update grid_barrier_ptr (.atomic .gpu .release)` adding
   `nb = 2^31 - (P - 1)` on CTA `pid = 0` and `nb = 1` on every CTA `pid > 0` (`w4Addend`);
3. polling reads `.access .load grid_barrier_ptr .plain` under W1 (which lowers `ld_acquire`
   as a plain load) until bit 31 of `old ^^^ current` is set (`w4Polling old current = false`);
4. closing `__syncthreads()`.

## Main results
- **Bit-31 flip arithmetic across both barriers:** `w4Addend_master`, `w4Addend_worker`,
  `w4Polling_barrier1_partial`, `w4Polling_barrier1_done`, `w4Polling_barrier2_partial`,
  `w4Polling_barrier2_done`, and `bit31_flip_2pow31_to_2pow32` (`(2^31 ^^^ 2^32) &&& 2^31 ≠ 0`).
- **Positive solo-CTA and 2-CTA W4 projection:** `w4_solo_projection` and `w4_two_cta_projection`
  confirm `arFixedNonCoopSyncBody` lowers via `lowerW4` with `nb = 2^31 - (P - 1)` on pid `0`
  and `nb = 1` on pid `> 0`, and terminates polling once bit 31 flips.
- **W1+W4 model race (not a `#1709` finding; `¬ DRF`, parametric for all `2 ≤ P ≤ 2^31`):**
  On `nonCoopSourceLaunch P` (`agentProgram`, `reach := .ownRank`, `cooperativeGrid := none`,
  `wholeCta := true`, `handoffWords := none`), `compiled_w4_grid_barrier_race` exhibits a concrete
  14-step reachable `Run` of compiled `arFixedNonCoopSyncBody` with a signed `DataRace` on
  `⟨.global 0, "grid_barrier_ptr", 0⟩` between CTA `0`'s W1 plain load
  `.access .load gridWord .plain` and CTA `1`'s atomic release update
  `.access .update gridWord (.atomic .gpu .release)`, yielding `compiled_w4_not_drf` (`¬ DRF`).
  W1+W4 model race (not a `#1709` finding): on a hand transcription of the repaired slice at
  `use_cooperative=False`, a configuration the pinned host does not launch (`D5:690` passes
  `True`), the W1 reading of `ld_acquire` as a plain load makes the master's poll race with
  another CTA's atomic arrival on `grid_barrier_ptr[0]`. The race follows from the reading, not
  from D5; no hardware claim.
- Also transcribes `reduceTopkAllreduceFixedNonCoopBody` (repo-local repaired variant
  `bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py:566–647`, full body lines `585–647`,
  specialized to `dtype=tl.bfloat16` and `use_cooperative=False`; 1b hand transcription, not
  AST-checked by `check_sources.py`) verifying full-body elaboration. -/

namespace VeriTile.Bench.MoeReduceAR.NonCooperative

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Bench.MoeReduceAR

set_option linter.unusedVariables false

/-! ### Section 1: Compiled `use_cooperative=False` Triton-distributed bodies -/

section
open scoped VeriTile.Dist.Frontend.TritonDist

/-- Call signature for the repo-local repaired D5 synchronization slice
(`bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py:619–628`; 1b hand transcription, not
AST-checked by `check_sources.py`) specialized to `use_cooperative=False`. -/
def arFixedNonCoopSyncSig : CallSignature where
  pointers := [("topk_done_ptr", .i64), ("grid_barrier_ptr", .i32)]
  scalars := [("pid", .integer), ("n_chunk", .integer), ("num_ranks", .integer)]

/-- Repo-local repaired D5 synchronization slice
(`bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py:619–628`; 1b hand transcription, not
AST-checked by `check_sources.py`) specialized to `use_cooperative=False` at both
`barrier_on_this_grid` calls (pre-publish and post-poll). -/
def arFixedNonCoopSyncBody (topk_done_ptr grid_barrier_ptr : RegionName) : Body :=
  with_triton_signature arFixedNonCoopSyncSig in triton {
  barrier_on_this_grid(grid_barrier_ptr, use_cooperative=False)
  if pid == 0:
      st(topk_done_ptr + n_chunk, 1, scope="sys", semantic="release")

      for peer in range(num_ranks):
          peer_topk_done_ptr = dl.symm_at(topk_done_ptr, peer)
          while ld(peer_topk_done_ptr + n_chunk, scope="sys", semantic="acquire") != 1:
              pass

  barrier_on_this_grid(grid_barrier_ptr, use_cooperative=False)
}

/-- Complete repo-local repaired `reduce_topk_allreduce_kernel` body
(`bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py:566–647`, full body lines `585–647`;
1b hand transcription, not AST-checked by `check_sources.py`) specialized to `dtype=tl.bfloat16`
and `use_cooperative=False` at both `barrier_on_this_grid` sites, confirming full-kernel
elaboration under the non-cooperative fallback. -/
def reduceTopkAllreduceFixedNonCoopBody
    (grouped_gemm_out_ptr symm_reduce_buffer symm_output_buffer
     gemm_done_flag_ptr topk_done_ptr grid_barrier_ptr : RegionName)
    (TOPK BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : Body :=
  with_triton_signature reduceTopkAllreduceCoopSig in triton {
  pid = tl.program_id(axis=0)
  npid = tl.num_programs(axis=0)
  N_per_chunk = N // N_CHUNKS
  N_per_chunk = tl.multiple_of(N_per_chunk, 16)
  blocks_n_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)
  blocks_m = tl.cdiv(ntokens, BLOCK_SIZE_M)

  for n_chunk in tl.range(0, N_CHUNKS, step=1, loop_unroll_factor=1):
      token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)
      offs_n_chunk = n_chunk * N_per_chunk * stride_n
      input_this_chunk_ptr = dl.consume_token(grouped_gemm_out_ptr + offs_n_chunk, token)
      reduced_topk_this_chunk_ptr = dl.consume_token(symm_reduce_buffer + offs_n_chunk, token)

      for tile_id in range(pid, blocks_m * blocks_n_per_chunk, npid):
          tid_m = tile_id // blocks_n_per_chunk
          tid_n = tile_id % blocks_n_per_chunk

          offs_m = tid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
          offs_n = tid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

          mask_m = offs_m < ntokens
          mask_n = offs_n < N_per_chunk

          reduced_vals = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
          for k in range(TOPK):
              expert_offset = offs_m * TOPK + k
              expert_vals = tl.load(input_this_chunk_ptr + expert_offset[:, None] * N + offs_n[None, :],
                                    mask=mask_m[:, None] & mask_n[None, :])
              reduced_vals += expert_vals
          local_offset = offs_m[:, None] * N + offs_n[None, :]
          tl.store(reduced_topk_this_chunk_ptr + local_offset, reduced_vals, mask=mask_m[:, None] & mask_n[None, :])

      barrier_on_this_grid(grid_barrier_ptr, use_cooperative=False)
      if pid == 0:
          st(topk_done_ptr + n_chunk, 1, scope="sys", semantic="release")

          for peer in range(num_ranks):
              peer_topk_done_ptr = dl.symm_at(topk_done_ptr, peer)
              while ld(peer_topk_done_ptr + n_chunk, scope="sys", semantic="acquire") != 1:
                  pass

      barrier_on_this_grid(grid_barrier_ptr, use_cooperative=False)
      for tile_id in range(pid, blocks_m * blocks_n_per_chunk, npid):
          tid_m = tile_id // blocks_n_per_chunk
          tid_n = tile_id % blocks_n_per_chunk

          offs_m = tid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
          offs_n = tid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
          mask_m = offs_m < ntokens
          mask_n = offs_n < N_per_chunk
          mask = mask_m[:, None] & mask_n[None, :]

          offset = offs_m[:, None] * N + n_chunk * N_per_chunk + offs_n[None, :]

          final_vals = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.bfloat16)
          for r in range(num_ranks):
              peer_ptr = dl.symm_at(symm_reduce_buffer, r)
              peer_vals = tl.load(peer_ptr + offset, mask=mask, other=0.0)
              final_vals += peer_vals
          tl.store(symm_output_buffer + offset, final_vals, mask=mask)
}

end

/-- Concrete `arFixedNonCoopSyncBody` instantiated with `topk_done_ptr` and `grid_barrier_ptr`. -/
def arSyncNonCoop : Body :=
  arFixedNonCoopSyncBody "topk_done_ptr" "grid_barrier_ptr"

/-! ### Section 2: W4 addend and bit-31 flip arithmetic across both barriers -/

/-- Exact W4 addend for CTA `p` in a 1-D `P`-CTA grid (`1 ≤ P ≤ 2^31`):
`2^31 - (P - 1)` on master CTA `0`, and `1` on every worker CTA `p > 0`. -/
def w4AddendVal (P p : Nat) : Nat :=
  if p = 0 then w4HighBit - (P - 1) else 1

theorem w4AddendVal_pos {P p : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit) :
    1 ≤ w4AddendVal P p := by
  unfold w4AddendVal w4HighBit at *
  split <;> omega

theorem w4Addend_master {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit) :
    w4Addend (DistState.programIds [0]) (fun ax => if ax = 0 then P else 1) =
      some (w4HighBit - (P - 1)) := by
  unfold w4Addend
  have h1 : 0 < P ∧ P ≤ w4HighBit := ⟨by omega, hPmax⟩
  simp [DistState.programIds, guard, pure, h1]

theorem w4Addend_worker {P p : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit) (hp : 0 < p) :
    w4Addend (DistState.programIds [p]) (fun ax => if ax = 0 then P else 1) = some 1 := by
  unfold w4Addend
  have h1 : 0 < P ∧ P ≤ w4HighBit := ⟨by omega, hPmax⟩
  have hne : p ≠ 0 := by omega
  simp [DistState.programIds, guard, pure, h1, hne]

theorem w4Addend_eq_w4AddendVal {P p : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit) :
    w4Addend (DistState.programIds [p]) (fun ax => if ax = 0 then P else 1) =
      some (w4AddendVal P p) := by
  by_cases hp : p = 0
  · subst hp; simp [w4AddendVal, w4Addend_master hP hPmax]
  · simp [w4AddendVal, hp, w4Addend_worker hP hPmax (Nat.pos_of_ne_zero hp)]

/-- Sum of `w4AddendVal P p` over all `p : Fin P` equals `w4HighBit = 2^31`. -/
theorem sum_w4AddendVal {P : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit) :
    (∑ p : Fin P, w4AddendVal P p.val) = w4HighBit := by
  have h0 : (⟨0, hP⟩ : Fin P) ∈ Finset.univ := Finset.mem_univ _
  rw [← Finset.add_sum_erase _ _ h0]
  have hrest : ∀ p ∈ Finset.univ.erase (⟨0, hP⟩ : Fin P), w4AddendVal P p.val = 1 := by
    intro p hp
    have hne : p ≠ ⟨0, hP⟩ := (Finset.mem_erase.mp hp).1
    have hval : p.val ≠ 0 := fun hv => hne (Fin.ext hv)
    simp [w4AddendVal, hval]
  rw [Finset.sum_congr rfl hrest, Finset.sum_const, Finset.card_erase_of_mem h0,
      Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_one]
  simp only [w4AddendVal, ite_true]
  omega

/-- Bit 31 of `n` is `false` for `0 ≤ n < 2^31`, `true` for `2^31 ≤ n < 2^32`,
and `false` at `n = 2^32`. -/
theorem testBit31_of_lt_highBit {n : Nat} (h : n < w4HighBit) :
    n.testBit 31 = Bool.false := by
  unfold w4HighBit at h
  rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt h]
  rfl

theorem testBit31_of_between {n : Nat} (hlo : w4HighBit ≤ n) (hhi : n < 2 * w4HighBit) :
    n.testBit 31 = Bool.true := by
  rw [Nat.testBit, Nat.shiftRight_eq_div_pow]
  have hdiv : n / 2 ^ 31 = 1 := by
    unfold w4HighBit at hlo hhi
    omega
  rw [hdiv]
  rfl

theorem testBit31_two_highBit : (2 * w4HighBit).testBit 31 = Bool.false := by
  decide

/-- Characterize `w4Polling old cur` via bit 31 equality: polling stops iff bit 31 flipped. -/
theorem w4Polling_eq_beq_testBit31 (old cur : Nat) :
    w4Polling old cur = (old.testBit 31 == cur.testBit 31) := by
  unfold w4Polling w4HighBit
  have hbit : ((old ^^^ cur) &&& 2 ^ 31 == 0) = !((old ^^^ cur).testBit 31) := by
    have h1 : (old ^^^ cur) &&& 2 ^ 31 = if (old ^^^ cur).testBit 31 then 2 ^ 31 else 0 := by
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and, Nat.testBit_two_pow]
      by_cases hi : 31 = i
      · subst hi
        cases hb : (old ^^^ cur).testBit 31
        · simp
        · rw [if_pos rfl, Nat.testBit_two_pow]; simp
      · cases hb : (old ^^^ cur).testBit 31
        · simp [hi]
        · rw [if_pos rfl, Nat.testBit_two_pow]; simp [hi]
    rw [h1]
    cases (old ^^^ cur).testBit 31 <;> decide
  rw [hbit, Nat.testBit_xor]
  cases old.testBit 31 <;> cases cur.testBit 31 <;> rfl

/-- Barrier 1 partial sum (`0 ≤ old, cur < 2^31`) keeps polling (`w4Polling = true`). -/
theorem w4Polling_barrier1_partial {old cur : Nat} (ho : old < w4HighBit) (hc : cur < w4HighBit) :
    w4Polling old cur = Bool.true := by
  rw [w4Polling_eq_beq_testBit31, testBit31_of_lt_highBit ho, testBit31_of_lt_highBit hc]
  rfl

/-- Barrier 1 completion (`0 ≤ old < 2^31`, `2^31 ≤ cur < 2^32`) exits polling (`w4Polling = false`). -/
theorem w4Polling_barrier1_done {old cur : Nat} (ho : old < w4HighBit)
    (hlo : w4HighBit ≤ cur) (hhi : cur < 2 * w4HighBit) :
    w4Polling old cur = Bool.false := by
  rw [w4Polling_eq_beq_testBit31, testBit31_of_lt_highBit ho, testBit31_of_between hlo hhi]
  rfl

/-- Barrier 2 partial sum (`2^31 ≤ old, cur < 2^32`) keeps polling (`w4Polling = true`). -/
theorem w4Polling_barrier2_partial {old cur : Nat}
    (ho1 : w4HighBit ≤ old) (ho2 : old < 2 * w4HighBit)
    (hc1 : w4HighBit ≤ cur) (hc2 : cur < 2 * w4HighBit) :
    w4Polling old cur = Bool.true := by
  rw [w4Polling_eq_beq_testBit31, testBit31_of_between ho1 ho2, testBit31_of_between hc1 hc2]
  rfl

/-- Barrier 2 completion (`2^31 ≤ old < 2^32`, `cur = 2^32`) exits polling (`w4Polling = false`). -/
theorem w4Polling_barrier2_done {old : Nat} (ho1 : w4HighBit ≤ old) (ho2 : old < 2 * w4HighBit) :
    w4Polling old (2 * w4HighBit) = Bool.false := by
  rw [w4Polling_eq_beq_testBit31, testBit31_of_between ho1 ho2, testBit31_two_highBit]
  rfl

/-- Concrete bit-31 flip across Barrier 2 (`2^31 → 2^32`): `(2^31 ^^^ 2^32) &&& 2^31 ≠ 0`
and `w4Polling (2^31) (2^32) = false`. -/
theorem bit31_flip_2pow31_to_2pow32 :
    (2 ^ 31 ^^^ 2 ^ 32) &&& 2 ^ 31 ≠ 0 ∧ w4Polling (2 ^ 31) (2 ^ 32) = Bool.false := by
  constructor <;> decide

/-! ### Section 3: Positive solo-CTA and 2-CTA W4 projection lemmas -/

/-- Symmetric regions matching `MoEReduceARContext.__post_init__` (`D5:297–301`). -/
def isSymm : RegionName → Bool
  | "symm_reduce_buffer" | "topk_done_ptr" | "symm_output_buffer" => Bool.true
  | _ => Bool.false

/-- CTA `p` on rank `r` (1-D grid coordinate `[p]`). -/
def ctaOf (r p : Nat) : Agent := .cta ⟨r, [p]⟩

/-- Scalar grid barrier word `grid_barrier_ptr[0]` on rank `r`. -/
def gridWord (r : Nat) : Addr := ⟨.global r, "grid_barrier_ptr", 0⟩

/-- Non-cooperative `LaunchArgs` for `agent`:
- `cooperativeGrid := none` (A9 does not apply when `use_cooperative=False`);
- `wholeCta := Bool.true`, `handoffWords := none`;
- `signalRegion` returns `none` on `"grid_barrier_ptr"` (required by `w4Word`, since W4 updates
  it as a raw `nat` word rather than a typed signal word). -/
def nonCoopArgs (a : Agent) : LaunchArgs where
  agent := a
  numRanks := 2
  symmetric := isSymm
  signalRegion := fun addr =>
    if addr.region == "gemm_done_flag_ptr" then some .int32
    else if addr.region == "topk_done_ptr" then some .int64
    else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  cooperativeGrid := none

/-- Register file for `arSyncNonCoop` on CTA `p`. -/
def syncInitRegs (p : Nat) : RegFile :=
  let s : BlockState := default
  let s := s.setReg "pid" .int [] (Tile.scalar (p : Int))
  let s := s.setReg "n_chunk" .int [] (Tile.scalar 0)
  let s := s.setReg "num_ranks" .int [] (Tile.scalar 2)
  s.regs

/-- Block state for driving `arSyncNonCoop` with `P` CTAs on axis 0 and program id `p`. -/
def w4BlockState (P p : Nat) : BlockState :=
  { (default : BlockState) with
    regs := syncInitRegs p
    pids := DistState.programIds [p]
    numPids := fun ax => if ax = 0 then P else 1 }

/-- Drive a compiled `Cursor` for up to `fuel` cuts, answering memory reads in order and
returning the emitted `Emission` list. -/
noncomputable def drivePrefix (args : LaunchArgs) :
    Nat → Cursor → BlockState → List MemCell → Option (List Emission)
  | 0, _, _, _ => some []
  | fuel + 1, pc, state, answers => do
    let cut ← pc.prepare args state
    match cut.next with
    | none => return []
    | some (g, rest) =>
      let e := g.head.emission args.agent
      match g.readLane, answers with
      | none, _ => return e :: (← drivePrefix args fuel (rest.resume g []) cut.evaluated.state answers)
      | some _, v :: more => return e :: (← drivePrefix args fuel (rest.resume g [some v]) cut.evaluated.state more)
      | some _, [] => none

/-- The exact 6-emission trace of one W4 barrier call with addend `nb` and `loads` poll reads
on CTA `c`. -/
def w4BarrierEmissions (c : Cta) (nb loads : Nat) : List Emission :=
  [⟨.cta c, .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
   ⟨.cta c, .wait (.phase c 0) .ge 1 (.atomic .cta .acquire), .noValue⟩,
   ⟨.cta c, .access .update (gridWord c.rank) (.atomic .gpu .release), (AtomicOp.add .nat nb).toValue⟩] ++
  List.replicate loads ⟨.cta c, .access .load (gridWord c.rank) .plain, .noValue⟩ ++
  [⟨.cta c, .bump ⟨.phase c 0, .add, 1, .atomic .cta .release⟩, .noValue⟩,
   ⟨.cta c, .wait (.phase c 0) .ge 2 (.atomic .cta .acquire), .noValue⟩]

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
/-- **Positive solo-CTA W4 projection lemma:** for `P = 1`, `arSyncNonCoop`'s first
`barrier_on_this_grid(grid_barrier_ptr, use_cooperative=False)` lowers via `lowerW4` with
`nb = 2^31`, emits opening `__syncthreads()`, `.access .update gridWord (.atomic .gpu .release)`
with `add 2^31`, one W1 plain load reading `2^31` (bit 31 flipped), and closing `__syncthreads()`. -/
theorem w4_solo_projection :
    drivePrefix (nonCoopArgs (ctaOf 0 0)) 6 arSyncNonCoop.start (w4BlockState 1 0)
      [.of .nat 0, .of .nat (2 ^ 31)] =
      some (w4BarrierEmissions ⟨0, [0]⟩ (2 ^ 31) 1) := by
  rfl'

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
/-- **Positive 2-CTA W4 projection lemma:** for `P = 2`, CTA `0` lowers with `nb = 2^31 - 1`
and CTA `1` lowers with `nb = 1`; both poll with W1 plain load while bit 31 matches and exit
with closing `__syncthreads()` once bit 31 flips at `2^31`. -/
theorem w4_two_cta_projection :
    drivePrefix (nonCoopArgs (ctaOf 0 0)) 7 arSyncNonCoop.start (w4BlockState 2 0)
      [.of .nat 0, .of .nat (2 ^ 31 - 1), .of .nat (2 ^ 31)] =
      some (w4BarrierEmissions ⟨0, [0]⟩ (2 ^ 31 - 1) 2) ∧
    drivePrefix (nonCoopArgs (ctaOf 0 1)) 7 arSyncNonCoop.start (w4BlockState 2 1)
      [.of .nat 0, .of .nat 1, .of .nat (2 ^ 31)] =
      some (w4BarrierEmissions ⟨0, [1]⟩ 1 2) := by
  constructor <;> rfl'

/-! ### Section 4: Compiled W1 + W4 model race (`¬ DRF`, not a `#1709` finding; parametric `2 ≤ P ≤ 2^31`) -/

/-- Direct `CellWrites` updating `DistState.cell` directly. -/
def physWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := s.cell_putCell_ne h v
  local_frame _ _ _ a := by cases a <;> rfl
  commute s _ _ u v h := s.putCell_commute h u v

/-- Direct `agentProgram` launch of compiled `arSyncNonCoop` on rank `0` with `P` CTAs
(`reach := .ownRank`, `cooperativeGrid := none`, `roster := none`). -/
noncomputable def nonCoopSourceLaunch (P : Nat) : Launch Cursor where
  program a := agentProgram (nonCoopArgs a)
  start
    | .cta ⟨r, [p]⟩ => if r = 0 ∧ p < P then some arSyncNonCoop.start else none
    | _ => none
  symm := isSymm
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := physWrites

/-- Initial distributed state for `nonCoopSourceLaunch P`: `numRanks = 2`, cleared
`grid_barrier_ptr[0] = 0` and `topk_done_ptr[0] = 0`, and 1-D grid width `P`. -/
noncomputable def w4InitState (P : Nat) : DistState where
  numRanks := 2
  cell _ := .of .nat 0
  context a :=
    let p := match a.cta? with | some c => c.pid.headD 0 | none => 0
    ⟨syncInitRegs p, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩

section SymbolicW4

open private lowerSite lowerW4 w4Word w4Load w4Old w4Cur gridFlag singleton
  stepPrefixCode stepPrefixStmt readOperand pointerAddr CallSite.operandType
  visitWork visitNodes visitNode visitSite Prefix.run Advance Advance.more Advance.cut
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private ViewName.unpack ViewName.splitPrefix DistState.write DistState.project from VeriTile.Dist.State

local instance : Inhabited Node := ⟨.code []⟩

private def syncSite0 : CallSite :=
  match (arSyncNonCoop.nodes[1]? : Option Node) with
  | some (.site s) => s
  | _ => ⟨0, .selectRole "", [], none, none, [], none, Bool.false, []⟩

private def syncPreamble : List Stmt :=
  match (arSyncNonCoop.nodes[0]? : Option Node) with
  | some (.code ss) => ss
  | _ => []

private def syncTailNodes : List Node :=
  arSyncNonCoop.nodes.drop 2

private theorem arSyncNonCoop_nodes_eq :
    arSyncNonCoop.nodes = .code syncPreamble :: .site syncSite0 :: syncTailNodes := by
  rfl'

private def w4PhaseBump (p : Nat) : SiteGroup :=
  { head := .mk (.bump ⟨.phase ⟨0, [p]⟩ 0, .add, 1, .atomic .cta .release⟩) none }

private def w4PhaseWait (p : Nat) : SiteGroup :=
  { head := .mk (.wait (.phase ⟨0, [p]⟩ 0) .ge 1 (.atomic .cta .acquire)) none }

private def w4AtomicAdd (P p : Nat) : SiteGroup :=
  { head := .atomic (gridWord 0) (.atomic .gpu .release) (.add .nat (w4AddendVal P p))
    readLane := some ⟨w4Old syncSite0, 0, Bool.true, none⟩ }

private def w4PlainLoad : SiteGroup :=
  { head := .mk (.access .load (gridWord 0) .plain) none
    readLane := some ⟨w4Cur syncSite0, 0, Bool.true, none⟩ }

private def w4Cursor1 (P p : Nat) : Cursor :=
  { ctaPhase := 1
    gridPoll := Bool.true
    work := [.emit (w4PhaseWait p), .emit (w4AtomicAdd P p), .emit w4PlainLoad,
             .code [.site syncSite0], .code syncTailNodes] }

private def w4Cursor2 (P p : Nat) : Cursor :=
  { ctaPhase := 1
    gridPoll := Bool.true
    work := [.emit (w4AtomicAdd P p), .emit w4PlainLoad,
             .code [.site syncSite0], .code syncTailNodes] }

private def w4Cursor3 : Cursor :=
  { ctaPhase := 1
    gridPoll := Bool.true
    work := [.emit w4PlainLoad, .code [.site syncSite0], .code syncTailNodes] }

private def w4Cursor4 : Cursor :=
  { ctaPhase := 1
    gridPoll := Bool.true
    work := [.code [.site syncSite0], .code syncTailNodes] }

private theorem stepPrefixCode_preamble (s : BlockState) :
    ∃ s1, stepPrefixCode syncPreamble s = some s1 ∧
      s1.pids = s.pids ∧ s1.numPids = s.numPids ∧ s1.mem = s.mem ∧
      s1.regs .ptr [] "__triton_dist_site0_arg0" = some (Tile.scalar (("grid_barrier_ptr" : RegionName), 0)) ∧
      s1.regs .bool [] "__triton_dist_site0_arg1" = some (Tile.scalar Bool.false) := by
  have hcode : syncPreamble =
      [Stmt.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase (d := .real) ⟨"grid_barrier_ptr"⟩) (.constNat 0)),
       Stmt.assign .bool [] "__triton_dist_site0_arg1" (.constBool Bool.false)] := by rfl'
  rw [hcode]
  simp only [stepPrefixCode, stepPrefixStmt, evalOp]
  refine ⟨_, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · simp [BlockState.setReg]; rfl
  · simp [BlockState.setReg]

private theorem stmtsFoot_preamble (s : BlockState) :
    stmtsFoot syncPreamble s = (∅, ∅) := by
  have hcode : syncPreamble =
      [Stmt.assign .ptr [] "__triton_dist_site0_arg0"
          (.ptrAdd .nil (.ptrBase (d := .real) ⟨"grid_barrier_ptr"⟩) (.constNat 0)),
       Stmt.assign .bool [] "__triton_dist_site0_arg1" (.constBool Bool.false)] := by rfl'
  rw [hcode]
  simp [stmtsFoot, stmtFoot, stepStmt, evalOp, opReads, Foot.seq]

private theorem noAtomicStmts_preamble : noAtomicStmts syncPreamble = Bool.true := by rfl'

private theorem prepare_start {P p : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (s : BlockState) (hpids : s.pids = DistState.programIds [p])
    (hnpids : s.numPids = fun ax => if ax = 0 then P else 1) :
    ∃ s1, arSyncNonCoop.start.prepare (nonCoopArgs (ctaOf 0 p)) s =
      some ⟨⟨s1, syncPreamble⟩, some (w4PhaseBump p, w4Cursor1 P p)⟩ ∧
      stepPrefixCode syncPreamble s = some s1 := by
  obtain ⟨s1, hs1, hp1, hn1, _, hptr, harg⟩ := stepPrefixCode_preamble s
  refine ⟨s1, ?_, hs1⟩
  have hlow : lowerSite (nonCoopArgs (ctaOf 0 p)) { work := [] } s1 syncSite0 =
      some ({ ctaPhase := 1, gridPoll := Bool.true, work := [] },
        [.emit (w4PhaseBump p), .emit (w4PhaseWait p), .emit (w4AtomicAdd P p),
         .emit w4PlainLoad, .code [.site syncSite0]]) := by
    have hcall : syncSite0.call = .gridBarrier (match syncSite0.call with | .gridBarrier f => f | _ => default) := by
      rfl'
    have hflag : gridFlag s1 syncSite0 (match syncSite0.call with | .gridBarrier f => f | _ => default) =
        some Bool.false := by
      have hop : CallSite.operandType syncSite0 (match syncSite0.call with | .gridBarrier f => f | _ => default) =
          some ⟨"__triton_dist_site0_arg1", .bool, []⟩ := by rfl'
      simp [gridFlag, hop, harg]
    have hword : w4Word (nonCoopArgs (ctaOf 0 p)) s1 syncSite0 = some (gridWord 0) := by
      have hfind : syncSite0.operandTypes.find? (·.dtype == .ptr) =
          some ⟨"__triton_dist_site0_arg0", .ptr, []⟩ := by rfl'
      have hag : (nonCoopArgs (ctaOf 0 p)).agent = ctaOf 0 p := rfl
      have hsy : (nonCoopArgs (ctaOf 0 p)).symmetric = isSymm := rfl
      have haddr : ViewName.address (ctaOf 0 p) "grid_barrier_ptr" 0 = gridWord 0 := by
        rfl
      have hacc : AccessibleAt isSymm (ctaOf 0 p) (gridWord 0) := by
        simp [AccessibleAt, Accessible, ctaOf, gridWord, Agent.rankOf]
      have hsr : (nonCoopArgs (ctaOf 0 p)).signalRegion (gridWord 0) = none := by
        simp [nonCoopArgs, gridWord]
      simp [w4Word, hfind, readOperand, hptr, pointerAddr, hag, hsy, haddr, hacc, hsr, guard, pure]
    have hadd : w4Addend s1.pids s1.numPids = some (w4AddendVal P p) := by
      rw [hp1, hn1, hpids, hnpids]; exact w4Addend_eq_w4AddendVal hP hPmax
    unfold lowerSite
    rw [hcall]
    simp only [hflag, Bool.false_or, beq_self_eq_true, ↓reduceIte]
    unfold lowerW4
    rw [hword, hadd]
    dsimp [ctaOf, nonCoopArgs, guard, pure, w4Load, LanguageExtra.Barrier.events]
    rfl
  have hsimt : arSyncNonCoop.wholeSimt = Bool.false := rfl
  have hcta : (nonCoopArgs (ctaOf 0 p)).agent.cta?.isSome = Bool.true := rfl
  have hrank : (nonCoopArgs (ctaOf 0 p)).agent.rankOf < (nonCoopArgs (ctaOf 0 p)).numRanks := by
    simp [nonCoopArgs, ctaOf, Agent.rankOf]
  unfold Cursor.prepare Body.start
  simp only [Cursor.enter, hcta, hrank, hsimt, decide_true, Bool.not_false, Bool.true_or,
    Bool.true_and, guard, pure, Bind.bind, Option.bind, ↓reduceIte]
  rw [arSyncNonCoop_nodes_eq]
  simp only [visitWork, visitNodes, visitNode, Prefix.run, noAtomicStmts_preamble, hs1,
    guard, pure, Bind.bind, Option.bind, List.nil_append, ↓reduceIte]
  rw [hlow]
  rfl

private theorem prepare_emit (args : LaunchArgs) (pc : Cursor) (g : SiteGroup) (rest : List Work)
    (s : BlockState) (hcta : args.agent.cta?.isSome = Bool.true)
    (hrank : args.agent.rankOf < args.numRanks) (hsimt : pc.wholeSimt = Bool.false)
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false)
    (hwork : pc.work = .emit g :: rest) :
    pc.prepare args s = some ⟨⟨s, []⟩, some (g, { pc with work := rest })⟩ := by
  unfold Cursor.prepare
  simp [Cursor.enter, hcta, hrank, hsimt, hinv, hret, hwork, guard, pure, visitWork]

private theorem prepare_emit_returned (args : LaunchArgs) (pc : Cursor) (g : SiteGroup)
    (rest : List Work) (reg : ResultRegister) (v : MemCell) (s s' : BlockState)
    (hcta : args.agent.cta?.isSome = Bool.true)
    (hrank : args.agent.rankOf < args.numRanks) (hsimt : pc.wholeSimt = Bool.false)
    (hret : pc.returned = some (reg, [(0, v)]))
    (hwork : pc.work = .emit g :: rest)
    (henter : pc.enter s = some s') :
    pc.prepare args s = some ⟨⟨s', []⟩, some (g, { pc with work := rest, returned := none })⟩ := by
  unfold Cursor.prepare
  simp [hcta, hrank, hsimt, henter, hwork, guard, pure, visitWork]

private theorem enter_w4Old (P p : Nat) (v : Nat) (s : BlockState) :
    ((w4Cursor3).resume (w4AtomicAdd P p) [some (.of .nat v)]).enter s =
      some (s.setReg (w4Old syncSite0).name .nat [] (Tile.scalar v)) := by
  simp only [Cursor.resume, w4AtomicAdd, w4Old, Cursor.enter, guard, pure,
    MemCell.readAs]
  rfl

private theorem enterDist_none {args : LaunchArgs} {pc : Cursor} {σ : DistState}
    (h : pc.returned = none) : enterDist args pc σ = some σ := by
  simp [enterDist, h]

private theorem enterDist_some {args : LaunchArgs} {pc : Cursor} {σ : DistState} {b : BlockState}
    (h : pc.returned.isNone = Bool.false) (he : pc.enter (σ.view args.agent) = some b) :
    enterDist args pc σ = some (σ.setView args.agent b) := by
  simp [enterDist, h, he]

private theorem ofStmts_empty_run (a : Agent) (σ : DistState) :
    (Segment.ofStmts a []).run σ = some σ := by
  simp [Segment.ofStmts, DistState.setView_view]

private theorem ofStmts_empty_reads (a : Agent) (σ : DistState) :
    (Segment.ofStmts a []).reads σ = ∅ := by
  simp [Segment.ofStmts, stmtsFoot]

private theorem ofStmts_empty_writes (a : Agent) (σ : DistState) :
    (Segment.ofStmts a []).writes σ = ∅ := by
  simp [Segment.ofStmts, stmtsFoot]

private theorem cell_setView_cta_of_mem_eq (σ : DistState) (r p : Nat) (b : BlockState)
    (hmem : b.mem = (σ.view (ctaOf r p)).mem) (q : Addr) :
    (σ.setView (ctaOf r p) b).cell q = σ.cell q := by
  simp only [DistState.setView, DistState.setBlock, DistState.write, ctaOf]
  split_ifs with h
  · rw [hmem]; simp [DistState.view, DistState.block, DistState.project, ctaOf]
  · rfl

private theorem context_setView_cta_ne (σ : DistState) (r p : Nat) (b : BlockState)
    {a : Agent} (hne : a ≠ ctaOf r p) : (σ.setView (ctaOf r p) b).context a = σ.context a := by
  unfold ctaOf at hne ⊢
  simp [DistState.setView, DistState.setBlock, DistState.write, Function.update_of_ne hne]

private theorem prepareIn_of_prepare {args : LaunchArgs} {pc : Cursor} {σ : DistState} {res : CutResult}
    (hcta : args.agent.cta?.isSome = Bool.true) (hnum : σ.numRanks = args.numRanks)
    (hprep : pc.prepare args (σ.view args.agent) = some res) :
    prepareIn args pc σ = some res := by
  unfold prepareIn
  simp [hcta, hnum, hprep, guard, pure]

private theorem step_preamble {P p : Nat} (hP : 1 ≤ P) (hPmax : P ≤ w4HighBit)
    (s : Config Cursor) (hnum : s.mem.numRanks = 2)
    (hpc : s.pc (ctaOf 0 p) = some (.ready arSyncNonCoop.start))
    (hpids : (s.mem.view (ctaOf 0 p)).pids = DistState.programIds [p])
    (hnpids : (s.mem.view (ctaOf 0 p)).numPids = fun ax => if ax = 0 then P else 1) :
    ∃ s1,
      step (nonCoopSourceLaunch P) s (.agent (ctaOf 0 p))
        { s with
          mem := s.mem.setView (ctaOf 0 p) s1
          history := s.history ++ [.segment (ctaOf 0 p) ∅ ∅]
          pc := Function.update s.pc (ctaOf 0 p)
            (some (.waiting ((w4PhaseBump p).head.emission (ctaOf 0 p)) []
              ((w4Cursor1 P p).resume (w4PhaseBump p)))) } ∧
      (∀ q, (s.mem.setView (ctaOf 0 p) s1).cell q = s.mem.cell q) ∧
      (s.mem.setView (ctaOf 0 p) s1).numRanks = 2 ∧
      (∀ a, a ≠ ctaOf 0 p → (s.mem.setView (ctaOf 0 p) s1).context a = s.mem.context a) := by
  obtain ⟨s1, hprep, hs1⟩ := prepare_start hP hPmax (s.mem.view (ctaOf 0 p)) hpids hnpids
  have hag : (nonCoopArgs (ctaOf 0 p)).agent = ctaOf 0 p := rfl
  have hprepin : prepareIn (nonCoopArgs (ctaOf 0 p)) arSyncNonCoop.start s.mem =
      some ⟨⟨s1, syncPreamble⟩, some (w4PhaseBump p, w4Cursor1 P p)⟩ :=
    prepareIn_of_prepare rfl hnum hprep
  have hcode_eq : stepStmts syncPreamble (s.mem.view (ctaOf 0 p)) = some s1 := by
    rw [← stepPrefixCode_eq]; exact hs1
  have hrd : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment arSyncNonCoop.start).reads s.mem = ∅ := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, enterDist_none (pc := arSyncNonCoop.start) rfl,
      Segment.ofStmts, stmtsFoot_preamble]
  have hwr : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment arSyncNonCoop.start).writes s.mem = ∅ := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, enterDist_none (pc := arSyncNonCoop.start) rfl,
      Segment.ofStmts, stmtsFoot_preamble]
  have hrun : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment arSyncNonCoop.start).run s.mem =
      some (s.mem.setView (ctaOf 0 p) s1) := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, enterDist_none (pc := arSyncNonCoop.start) rfl,
      Segment.ofStmts, hcode_eq]
  have hnext : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).next arSyncNonCoop.start s.mem).cursor =
      some (.waiting ((w4PhaseBump p).head.emission (ctaOf 0 p)) []
        ((w4Cursor1 P p).resume (w4PhaseBump p))) := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, Next.cursor, w4PhaseBump]
  have hmem_eq : s1.mem = (s.mem.view (ctaOf 0 p)).mem := by
    obtain ⟨s1', hs1', _, _, hm, _, _⟩ := stepPrefixCode_preamble (s.mem.view (ctaOf 0 p))
    rw [hs1] at hs1'; cases hs1'; exact hm
  refine ⟨s1, ?_, ?_, hnum, ?_⟩
  · have h1 := step.segment (l := nonCoopSourceLaunch P) (s := s) (a := ctaOf 0 p)
      (pc := arSyncNonCoop.start) hpc rfl rfl
      (by intro q hq; simp [hrd, hwr] at hq) hrun
    simpa only [hrd, hwr, hnext] using h1
  · intro q
    exact cell_setView_cta_of_mem_eq s.mem 0 p s1 hmem_eq q
  · intro a hne
    exact context_setView_cta_ne s.mem 0 p s1 hne

private theorem step_emit_empty {P p : Nat} (s : Config Cursor) (pc : Cursor)
    (g : SiteGroup) (rest : List Work)
    (hnum : s.mem.numRanks = 2)
    (hpc : s.pc (ctaOf 0 p) = some (.ready pc))
    (hsimt : pc.wholeSimt = Bool.false)
    (hret : pc.returned = none) (hinv : pc.invalid = Bool.false)
    (hwork : pc.work = .emit g :: rest) (htail : g.tail = []) :
    step (nonCoopSourceLaunch P) s (.agent (ctaOf 0 p))
      { s with
        history := s.history ++ [.segment (ctaOf 0 p) ∅ ∅]
        pc := Function.update s.pc (ctaOf 0 p)
          (some (.waiting (g.head.emission (ctaOf 0 p)) []
            (({ pc with work := rest }).resume g))) } := by
  have hag : (nonCoopArgs (ctaOf 0 p)).agent = ctaOf 0 p := rfl
  have hrank : (nonCoopArgs (ctaOf 0 p)).agent.rankOf < (nonCoopArgs (ctaOf 0 p)).numRanks := by
    simp [nonCoopArgs, ctaOf, Agent.rankOf]
  have hprep := prepare_emit (nonCoopArgs (ctaOf 0 p)) pc g rest (s.mem.view (ctaOf 0 p))
    rfl hrank hsimt hret hinv hwork
  have hprepin : prepareIn (nonCoopArgs (ctaOf 0 p)) pc s.mem =
      some ⟨⟨s.mem.view (ctaOf 0 p), []⟩, some (g, { pc with work := rest })⟩ :=
    prepareIn_of_prepare rfl hnum hprep
  have hrd : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment pc).reads s.mem = ∅ := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, enterDist_none hret, ofStmts_empty_reads]
  have hwr : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment pc).writes s.mem = ∅ := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, enterDist_none hret, ofStmts_empty_writes]
  have hrun : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment pc).run s.mem = some s.mem := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, enterDist_none hret, ofStmts_empty_run]
  have hnext : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).next pc s.mem).cursor =
      some (.waiting (g.head.emission (ctaOf 0 p)) [] (({ pc with work := rest }).resume g)) := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, Next.cursor, htail]
  have h1 := step.segment (l := nonCoopSourceLaunch P) (s := s) (a := ctaOf 0 p) (pc := pc)
    hpc rfl rfl (by intro q hq; simp [hrd, hwr] at hq) hrun
  simpa only [hrd, hwr, hnext] using h1

private theorem step_emit_after_w4Old {P p v : Nat} (s : Config Cursor)
    (hnum : s.mem.numRanks = 2)
    (hpc : s.pc (ctaOf 0 p) = some (.ready (w4Cursor3.resume (w4AtomicAdd P p) [some (.of .nat v)]))) :
    let pc := w4Cursor3.resume (w4AtomicAdd P p) [some (.of .nat v)]
    let b' := (s.mem.view (ctaOf 0 p)).setReg (w4Old syncSite0).name .nat [] (Tile.scalar v)
    step (nonCoopSourceLaunch P) s (.agent (ctaOf 0 p))
      { s with
        mem := s.mem.setView (ctaOf 0 p) b'
        history := s.history ++ [.segment (ctaOf 0 p) ∅ ∅]
        pc := Function.update s.pc (ctaOf 0 p)
          (some (.waiting (w4PlainLoad.head.emission (ctaOf 0 p)) []
            (w4Cursor4.resume w4PlainLoad))) } := by
  intro pc b'
  have hag : (nonCoopArgs (ctaOf 0 p)).agent = ctaOf 0 p := rfl
  have hrank : (nonCoopArgs (ctaOf 0 p)).agent.rankOf < (nonCoopArgs (ctaOf 0 p)).numRanks := by
    simp [nonCoopArgs, ctaOf, Agent.rankOf]
  have henter : pc.enter (s.mem.view (ctaOf 0 p)) = some b' := enter_w4Old P p v _
  have hprep : pc.prepare (nonCoopArgs (ctaOf 0 p)) (s.mem.view (ctaOf 0 p)) =
      some ⟨⟨b', []⟩, some (w4PlainLoad, w4Cursor4)⟩ := by
    have h1 := prepare_emit_returned (nonCoopArgs (ctaOf 0 p)) pc w4PlainLoad
      [.code [.site syncSite0], .code syncTailNodes] (w4Old syncSite0) (.of .nat v)
      (s.mem.view (ctaOf 0 p)) b' rfl hrank rfl rfl rfl henter
    simpa [w4Cursor4, pc, Cursor.resume, w4AtomicAdd, w4Cursor3] using h1
  have hprepin : prepareIn (nonCoopArgs (ctaOf 0 p)) pc s.mem =
      some ⟨⟨b', []⟩, some (w4PlainLoad, w4Cursor4)⟩ :=
    prepareIn_of_prepare rfl hnum hprep
  have hed : enterDist (nonCoopArgs (ctaOf 0 p)) pc s.mem = some (s.mem.setView (ctaOf 0 p) b') :=
    enterDist_some rfl henter
  have hrd : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment pc).reads s.mem = ∅ := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, hed, ofStmts_empty_reads]
  have hwr : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment pc).writes s.mem = ∅ := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, hed, ofStmts_empty_writes]
  have hrun : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).segment pc).run s.mem =
      some (s.mem.setView (ctaOf 0 p) b') := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, hed, ofStmts_empty_run]
  have hnext : (((nonCoopSourceLaunch P).program (ctaOf 0 p)).next pc s.mem).cursor =
      some (.waiting (w4PlainLoad.head.emission (ctaOf 0 p)) [] (w4Cursor4.resume w4PlainLoad)) := by
    simp [nonCoopSourceLaunch, agentProgram, hprepin, hag, Next.cursor, w4PlainLoad]
  have h1 := step.segment (l := nonCoopSourceLaunch P) (s := s) (a := ctaOf 0 p) (pc := pc)
    hpc rfl rfl (by intro q hq; simp [hrd, hwr] at hq) hrun
  simpa only [hrd, hwr, hnext] using h1

private def isDirectEvent : Event → Bool
  | .access .. | .bump .. | .wait .. | .fence .. => Bool.true
  | _ => Bool.false

private theorem not_inFlight_of_direct {tr : Trace}
    (h : ∀ ae ∈ tr, isDirectEvent ae.2 = Bool.true) (q : Addr) :
    ¬ InFlight tr q := by
  rw [← VeriTile.Dist.Explore.inFlightB_iff]
  unfold VeriTile.Dist.Explore.inFlightB
  simp only [List.any_eq_true, not_exists, not_and]
  intro x hx
  have hd := h x hx
  cases he : x.2 <;> simp [he, isDirectEvent] at hd ⊢

private theorem fire_single {P p : Nat} {s : Config Cursor} {x : Emission}
    {k : List (Option MemCell) → Cursor} {mem' : DistState} {val : Option MemCell}
    (hpc : s.pc (ctaOf 0 p) = some (.waiting x [] k))
    (hact : x.actor = ctaOf 0 p)
    (hacc : x.event.AccessibleBy isSymm (ctaOf 0 p))
    (hni : ∀ ae ∈ s.trace, isDirectEvent ae.2 = Bool.true)
    (hpend : s.pending = [])
    (hfire : Fire (nonCoopSourceLaunch P) s.toMachine x mem' s.pending val) :
    step (nonCoopSourceLaunch P) s (.agent (ctaOf 0 p))
      { mem := mem'
        history := s.history ++ [.issued (ctaOf 0 p) x]
        pending := []
        pc := Function.update s.pc (ctaOf 0 p) (some (.ready (k [val]))) } := by
  have hnf : ∀ q, ¬ InFlight s.trace q := not_inFlight_of_direct hni
  have hord : ¬ PendingFence s.toMachine x := by
    rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hpend] at ho
  have hfg : FireGroup (nonCoopSourceLaunch P) (ctaOf 0 p) s.toMachine [x]
      ⟨mem', s.history ++ [.issued (ctaOf 0 p) x], []⟩ [val] := by
    have hfire' : Fire (nonCoopSourceLaunch P) s.toMachine x mem' [] val := by
      simpa [hpend] using hfire
    exact FireGroup.cons (by simpa [hact, nonCoopSourceLaunch] using hacc)
      (fun _ q _ _ => hnf q) hord hfire' (FireGroup.nil _)
  exact step.fire hpc (by intro y hy; simp at hy; subst hy; rw [hact]; rfl) hfg

private theorem atomicAdd_nat_apply (nb v : Nat) :
    (AtomicOp.add .nat nb).apply (.of .nat v) = .of .nat (v + nb) := by
  rfl

private theorem trace_direct_append {h : History} {x : Occurrence}
    (hni : ∀ ae ∈ h.filterMap Occurrence.event?, isDirectEvent ae.2 = Bool.true)
    (hx : ∀ ae ∈ x.event?, isDirectEvent ae.2 = Bool.true) :
    ∀ ae ∈ (h ++ [x]).filterMap Occurrence.event?, isDirectEvent ae.2 = Bool.true := by
  intro ae hae
  rw [List.filterMap_append] at hae
  rcases List.mem_append.mp hae with h1 | h2
  · exact hni ae h1
  · simp only [List.filterMap_cons, List.filterMap_nil] at h2
    cases he : x.event? with
    | none => simp [he] at h2
    | some e =>
      simp only [he, List.mem_singleton] at h2
      subst h2
      exact hx ae he

private theorem run_append {P : Nat} {a b c : Config Cursor} {l1 l2 : Schedule}
    (h1 : Run (nonCoopSourceLaunch P) a l1 b) (h2 : Run (nonCoopSourceLaunch P) b l2 c) :
    Run (nonCoopSourceLaunch P) a (l1 ++ l2) c := by
  induction h1 with
  | nil => exact h2
  | cons st _ ih => exact Run.cons st (ih h2)

private theorem w4_race_of_history (P : Nat) :
    let em_add0 : Emission := ⟨ctaOf 0 0, .access .update (gridWord 0) (.atomic .gpu .release),
        (AtomicOp.add .nat (w4AddendVal P 0)).toValue⟩
    let em_add1 : Emission := ⟨ctaOf 0 1, .access .update (gridWord 0) (.atomic .gpu .release),
        (AtomicOp.add .nat (w4AddendVal P 1)).toValue⟩
    let em_ld0 : Emission := ⟨ctaOf 0 0, .access .load (gridWord 0) .plain, .noValue⟩
    let hist : History :=
      [.segment (ctaOf 0 0) ∅ ∅,
       .issued (ctaOf 0 0) ((w4PhaseBump 0).head.emission (ctaOf 0 0)),
       .segment (ctaOf 0 0) ∅ ∅,
       .issued (ctaOf 0 0) ((w4PhaseWait 0).head.emission (ctaOf 0 0)),
       .segment (ctaOf 0 0) ∅ ∅,
       .issued (ctaOf 0 0) em_add0,
       .segment (ctaOf 0 0) ∅ ∅,
       .issued (ctaOf 0 0) em_ld0,
       .segment (ctaOf 0 1) ∅ ∅,
       .issued (ctaOf 0 1) ((w4PhaseBump 1).head.emission (ctaOf 0 1)),
       .segment (ctaOf 0 1) ∅ ∅,
       .issued (ctaOf 0 1) ((w4PhaseWait 1).head.emission (ctaOf 0 1)),
       .segment (ctaOf 0 1) ∅ ∅,
       .issued (ctaOf 0 1) em_add1]
    DataRace (nonCoopSourceLaunch P) hist := by
  intro em_add0 em_add1 em_ld0 hist
  have hne01 : ctaOf 0 1 ≠ ctaOf 0 0 := by simp [ctaOf]
  have h7 : hist[7]? = some (.issued (ctaOf 0 0) em_ld0) := rfl
  have h13 : hist[13]? = some (.issued (ctaOf 0 1) em_add1) := rfl
  have hno_cross : ∀ a b, DirectHB (nonCoopSourceLaunch P) hist (gridWord 0) a b → 8 ≤ b → 8 ≤ a := by
    intro a b hdir hb
    obtain ⟨x, y, hx, hy, _, hkind⟩ := hdir
    by_contra ha_lt
    push Not at ha_lt
    have hx_prog : x.program? = some (ctaOf 0 0) := by
      interval_cases a <;> (simp only [hist, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hx; subst hx; rfl)
    have hy_cases :
        y = .segment (ctaOf 0 1) ∅ ∅ ∨
        y = .issued (ctaOf 0 1) ((w4PhaseBump 1).head.emission (ctaOf 0 1)) ∨
        y = .issued (ctaOf 0 1) ((w4PhaseWait 1).head.emission (ctaOf 0 1)) ∨
        y = .issued (ctaOf 0 1) em_add1 := by
      have hb_lt : b < 14 := (List.getElem?_eq_some_iff.mp hy).1
      interval_cases b <;> (simp only [hist, List.getElem?_cons_zero, List.getElem?_cons_succ,
        Option.some.injEq] at hy; subst hy; tauto)
    rcases hkind with ⟨ag, hpx, hpy⟩ | hround | ⟨ag, t, _, hyd⟩ |
        ⟨ex, ey, c, m, hex, hey, hrel, hrf, hsync⟩ | hcnt | hm6 | hquiet
    · rw [hx_prog] at hpx; injection hpx with hpx; subst hpx
      rcases hy_cases with rfl | rfl | rfl | rfl <;>
        (simp [Occurrence.program?] at hpy; exact hne01 hpy)
    · obtain ⟨_, _, _, _, _, _, _, _, hros, _⟩ := hround
      simp [nonCoopSourceLaunch] at hros
    · rcases hy_cases with rfl | rfl | rfl | rfl <;> cases hyd
    · rcases hy_cases with rfl | rfl | rfl | rfl
      · simp [Occurrence.event?] at hey
      · simp [Occurrence.event?, w4PhaseBump, SiteEvent.emission] at hey; subst hey
        obtain ⟨c', m1, m2, hrel', hacq', _⟩ := hsync
        simp [Event.acquireOf?] at hacq'
        rcases hacq' with ⟨rfl, rfl⟩
        rw [hrel] at hrel'; cases hrel'
        exact hrf.2.2 trivial
      · simp [Occurrence.event?, w4PhaseWait, SiteEvent.emission] at hey; subst hey
        obtain ⟨c', m1, m2, hrel', hacq', _⟩ := hsync
        simp [Event.acquireOf?] at hacq'
        rcases hacq' with ⟨rfl, rfl⟩
        rw [hrel] at hrel'; cases hrel'
        exact hrf.2.2 trivial
      · simp [Occurrence.event?, em_add1] at hey; subst hey
        obtain ⟨c', m1, m2, _, hacq', hpairs⟩ := hsync
        simp [Event.acquireOf?] at hacq'
        rcases hacq' with ⟨_, rfl, rfl⟩
        cases m1 <;> simp [Mode.Pairs, MemOrder.acquires] at hpairs
    · obtain ⟨_, _, _, c, _, _, _, _, _, _, _, _, hwait, _, hnb, _⟩ := hcnt
      rw [hy] at hwait
      rcases hy_cases with rfl | rfl | rfl | rfl <;>
        simp [Occurrence.event?, w4PhaseBump, w4PhaseWait, em_add1, SiteEvent.emission] at hwait
      obtain ⟨_, rfl, _, _, _⟩ := hwait
      exact hnb trivial
    · obtain ⟨_, _, _, hd⟩ := hm6.delivered
      rw [hx] at hd; cases hd; simp [Occurrence.program?] at hx_prog
    · obtain ⟨_, _, _, hd⟩ := hquiet.delivered
      rw [hx] at hd; cases hd; simp [Occurrence.program?] at hx_prog
  have hno_hb : ¬ HB (nonCoopSourceLaunch P) hist (gridWord 0) 7 13 := by
    have hmono : ∀ a b, HB (nonCoopSourceLaunch P) hist (gridWord 0) a b → 8 ≤ b → 8 ≤ a := by
      intro a b h
      induction h with
      | single e => exact hno_cross _ _ e
      | tail _ e ih => intro hb; exact ih (hno_cross _ _ e hb)
    intro hhb
    have := hmono 7 13 hhb (by omega)
    omega
  refine ⟨7, 13, _, _, gridWord 0, .load, .update, .plain, .atomic .gpu .release,
    by omega, h7, h13, ?_, ?_, Or.inr rfl, ?_, hno_hb⟩
  · simp [Occurrence.access, em_ld0, Event.accesses]
  · simp [Occurrence.access, em_add1, Event.accesses]
  · simp [Mode.AtomicFor]

/-- **W1+W4 model race (not a `#1709` finding; `DataRace`, parametric for all `2 ≤ P ≤ 2^31`):**
Under VeriTile's signed W4 + W1 frontend projection (`agentProgram` / `lowerW4`), a multi-CTA
launch (`P ≥ 2` CTAs on rank `0`, `reach := .ownRank`, `cooperativeGrid := none`) of compiled
`arSyncNonCoop` (1b hand transcription of repo-local repaired `moe_reduce_ar_fixed.py:619–628`
specialized to `use_cooperative=False`, not AST-checked by `check_sources.py`) reaches a 14-step
`Run` exhibiting a signed `DataRace` on `grid_barrier_ptr[0]` between:
- CTA `0`'s W1 plain load `.access .load (gridWord 0) .plain` (history index `7`), and
- CTA `1`'s atomic release update `.access .update (gridWord 0) (.atomic .gpu .release)` (index `13`).

W1+W4 model race (not a `#1709` finding): on a hand transcription of the repaired slice at
`use_cooperative=False`, a configuration the pinned host does not launch (`D5:690` passes `True`),
the W1 reading of `ld_acquire` as a plain load makes the master's poll race with another CTA's
atomic arrival on `grid_barrier_ptr[0]`. The race follows from the reading, not from D5; no
hardware claim. -/
theorem compiled_w4_grid_barrier_race {P : Nat} (hP : 2 ≤ P) (hPmax : P ≤ w4HighBit) :
    ∃ sched final,
      Run (nonCoopSourceLaunch P) ((nonCoopSourceLaunch P).initial (w4InitState P)) sched final ∧
      DataRace (nonCoopSourceLaunch P) final.history := by
  have hP1 : 1 ≤ P := by omega
  let L := nonCoopSourceLaunch P
  let s0 : Config Cursor := L.initial (w4InitState P)
  have hni0 : ∀ ae ∈ s0.trace, isDirectEvent ae.2 = Bool.true := by
    simp [s0, Launch.initial, Machine.trace]
  -- === CTA 0: preamble + bump phase + wait phase + atomic add + W1 plain load (8 steps) ===
  have hpc0 : s0.pc (ctaOf 0 0) = some (.ready arSyncNonCoop.start) := by
    simp [s0, Launch.initial, L, nonCoopSourceLaunch, ctaOf, show 0 < P by omega]
  have hpids0 : (s0.mem.view (ctaOf 0 0)).pids = DistState.programIds [0] := rfl
  have hnpids0 : (s0.mem.view (ctaOf 0 0)).numPids = fun ax => if ax = 0 then P else 1 := rfl
  obtain ⟨b0_1, hst1, hcell1, hnum1, hctx1⟩ := step_preamble hP1 hPmax s0 rfl hpc0 hpids0 hnpids0
  let s1 : Config Cursor :=
    { s0 with
      mem := s0.mem.setView (ctaOf 0 0) b0_1
      history := s0.history ++ [.segment (ctaOf 0 0) ∅ ∅]
      pc := Function.update s0.pc (ctaOf 0 0)
        (some (.waiting ((w4PhaseBump 0).head.emission (ctaOf 0 0)) []
          ((w4Cursor1 P 0).resume (w4PhaseBump 0)))) }
  have hni1 : ∀ ae ∈ s1.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni0 (by simp [Occurrence.event?])
  -- Step 2: fire phase bump for CTA 0
  have hf2 : Fire L s1.toMachine ((w4PhaseBump 0).head.emission (ctaOf 0 0)) s1.mem [] none := by
    simpa [w4PhaseBump, SiteEvent.emission] using
      Fire.bump (l := L) (s := s1.toMachine) (ctaOf 0 0)
        ⟨.phase ⟨0, [0]⟩ 0, .add, 1, .atomic .cta .release⟩ 0
        (by intro _; simp [Machine.count?, s1, s0, Launch.initial, Machine.trace, Occurrence.event?,
          Counter.value, Launch.initialCount, L, nonCoopSourceLaunch])
  have hst2 := fire_single (s := s1) (p := 0) (k := (w4Cursor1 P 0).resume (w4PhaseBump 0))
    (by simp only [s1, Function.update_self]) rfl
    (by intro _ _ _ hq; simp [w4PhaseBump, SiteEvent.emission, Event.accesses, Bump.accesses] at hq)
    hni1 rfl hf2
  let s2 : Config Cursor :=
    { mem := s1.mem
      history := s1.history ++ [.issued (ctaOf 0 0) ((w4PhaseBump 0).head.emission (ctaOf 0 0))]
      pending := []
      pc := Function.update s1.pc (ctaOf 0 0) (some (.ready (((w4Cursor1 P 0).resume (w4PhaseBump 0)) [none]))) }
  have hni2 : ∀ ae ∈ s2.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni1 (by simp [Occurrence.event?, w4PhaseBump, SiteEvent.emission, isDirectEvent])
  -- Step 3: segment for phase wait on CTA 0
  have hst3 := step_emit_empty (P := P) (p := 0) s2 (w4Cursor1 P 0) (w4PhaseWait 0)
    [.emit (w4AtomicAdd P 0), .emit w4PlainLoad, .code [.site syncSite0], .code syncTailNodes]
    hnum1 (by simp [s2, Cursor.resume, w4PhaseBump]) rfl rfl rfl rfl rfl
  let s3 : Config Cursor :=
    { s2 with
      history := s2.history ++ [.segment (ctaOf 0 0) ∅ ∅]
      pc := Function.update s2.pc (ctaOf 0 0)
        (some (.waiting ((w4PhaseWait 0).head.emission (ctaOf 0 0)) []
          ((w4Cursor2 P 0).resume (w4PhaseWait 0)))) }
  have hni3 : ∀ ae ∈ s3.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni2 (by simp [Occurrence.event?])
  -- Step 4: fire phase wait for CTA 0 (count = 1 ≥ 1)
  have hcnt3 : Counter.value L.initialCount s3.trace (.phase ⟨0, [0]⟩ 0) = 1 := by
    simp [s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?,
      w4PhaseBump, SiteEvent.emission, Counter.value, Event.bump?, SignalOp.apply,
      Launch.initialCount, L, nonCoopSourceLaunch]
  have hf4 : Fire L s3.toMachine ((w4PhaseWait 0).head.emission (ctaOf 0 0)) s3.mem [] none := by
    simpa [w4PhaseWait, SiteEvent.emission] using
      Fire.wait (l := L) (s := s3.toMachine) (ctaOf 0 0) (.phase ⟨0, [0]⟩ 0) .ge 1
        (.atomic .cta .acquire) 1 (by simp [Machine.count?, hcnt3]) (Nat.le_refl 1)
  have hst4 := fire_single (s := s3) (p := 0) (k := (w4Cursor2 P 0).resume (w4PhaseWait 0))
    (by simp only [s3, Function.update_self]) rfl
    (by intro _ _ _ hq; simp [w4PhaseWait, SiteEvent.emission, Event.accesses] at hq)
    hni3 rfl hf4
  let s4 : Config Cursor :=
    { mem := s3.mem
      history := s3.history ++ [.issued (ctaOf 0 0) ((w4PhaseWait 0).head.emission (ctaOf 0 0))]
      pending := []
      pc := Function.update s3.pc (ctaOf 0 0) (some (.ready (((w4Cursor2 P 0).resume (w4PhaseWait 0)) [none]))) }
  have hni4 : ∀ ae ∈ s4.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni3 (by simp [Occurrence.event?, w4PhaseWait, SiteEvent.emission, isDirectEvent])
  -- Step 5: segment for atomic add on CTA 0
  have hst5 := step_emit_empty (P := P) (p := 0) s4 (w4Cursor2 P 0) (w4AtomicAdd P 0)
    [.emit w4PlainLoad, .code [.site syncSite0], .code syncTailNodes]
    hnum1 (by simp [s4, Cursor.resume, w4PhaseWait, w4Cursor2]) rfl rfl rfl rfl rfl
  let s5 : Config Cursor :=
    { s4 with
      history := s4.history ++ [.segment (ctaOf 0 0) ∅ ∅]
      pc := Function.update s4.pc (ctaOf 0 0)
        (some (.waiting ((w4AtomicAdd P 0).head.emission (ctaOf 0 0)) []
          (w4Cursor3.resume (w4AtomicAdd P 0)))) }
  have hni5 : ∀ ae ∈ s5.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni4 (by simp [Occurrence.event?])
  -- Step 6: fire atomic add on gridWord 0 for CTA 0 (0 -> 2^31 - (P - 1))
  have hgw5 : s5.mem.cell (gridWord 0) = .of .nat 0 := by
    change s1.mem.cell (gridWord 0) = .of .nat 0
    rw [hcell1]; rfl
  have hacc_gw0 : ((w4AtomicAdd P 0).head.emission (ctaOf 0 0)).event.AccessibleBy isSymm (ctaOf 0 0) := by
    intro _ q _ hq
    simp [w4AtomicAdd, SiteEvent.emission, Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    simp [AccessibleAt, Accessible, ctaOf, gridWord, Agent.rankOf]
  have hf6 : Fire L s5.toMachine ((w4AtomicAdd P 0).head.emission (ctaOf 0 0))
      (physWrites.put s5.mem (gridWord 0) (.of .nat (w4AddendVal P 0))) [] (some (.of .nat 0)) := by
    have hupd := Fire.update (l := L) (s := s5.toMachine) (ctaOf 0 0) (gridWord 0)
      (.atomic .gpu .release) (AtomicOp.add .nat (w4AddendVal P 0)).apply
    rw [hgw5, atomicAdd_nat_apply, Nat.zero_add] at hupd
    simpa [w4AtomicAdd, SiteEvent.emission, AtomicOp.toValue, L, nonCoopSourceLaunch] using hupd
  have hst6 := fire_single (s := s5) (p := 0) (k := w4Cursor3.resume (w4AtomicAdd P 0))
    (by simp only [s5, Function.update_self]) rfl
    hacc_gw0 hni5 rfl hf6
  let s6 : Config Cursor :=
    { mem := physWrites.put s5.mem (gridWord 0) (.of .nat (w4AddendVal P 0))
      history := s5.history ++ [.issued (ctaOf 0 0) ((w4AtomicAdd P 0).head.emission (ctaOf 0 0))]
      pending := []
      pc := Function.update s5.pc (ctaOf 0 0)
        (some (.ready (w4Cursor3.resume (w4AtomicAdd P 0) [some (.of .nat 0)]))) }
  have hni6 : ∀ ae ∈ s6.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni5 (by simp [Occurrence.event?, w4AtomicAdd, SiteEvent.emission, isDirectEvent])
  have hnum6 : s6.mem.numRanks = 2 := hnum1
  -- Step 7: segment after w4Old for CTA 0 (emits W1 plain load!)
  have hst7 := step_emit_after_w4Old (P := P) (p := 0) (v := 0) s6 hnum6 (by simp [s6])
  let s7 : Config Cursor :=
    { s6 with
      mem := s6.mem.setView (ctaOf 0 0)
        ((s6.mem.view (ctaOf 0 0)).setReg (w4Old syncSite0).name .nat [] (Tile.scalar 0))
      history := s6.history ++ [.segment (ctaOf 0 0) ∅ ∅]
      pc := Function.update s6.pc (ctaOf 0 0)
        (some (.waiting (w4PlainLoad.head.emission (ctaOf 0 0)) []
          (w4Cursor4.resume w4PlainLoad))) }
  have hni7 : ∀ ae ∈ s7.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni6 (by simp [Occurrence.event?])
  -- Step 8: fire W1 plain load on gridWord 0 for CTA 0! (History index 7!)
  have hacc_ld0 : (w4PlainLoad.head.emission (ctaOf 0 0)).event.AccessibleBy isSymm (ctaOf 0 0) := by
    intro _ q _ hq
    simp [w4PlainLoad, SiteEvent.emission, Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    simp [AccessibleAt, Accessible, ctaOf, gridWord, Agent.rankOf]
  have hf8 : Fire L s7.toMachine (w4PlainLoad.head.emission (ctaOf 0 0)) s7.mem []
      (some (s7.mem.cell (gridWord 0))) := by
    simpa [w4PlainLoad, SiteEvent.emission] using
      Fire.load (l := L) (s := s7.toMachine) (ctaOf 0 0) (gridWord 0) .plain
  have hst8 := fire_single (s := s7) (p := 0) (k := w4Cursor4.resume w4PlainLoad)
    (by simp only [s7, Function.update_self]) rfl
    hacc_ld0 hni7 rfl hf8
  let s8 : Config Cursor :=
    { mem := s7.mem
      history := s7.history ++ [.issued (ctaOf 0 0) (w4PlainLoad.head.emission (ctaOf 0 0))]
      pending := []
      pc := Function.update s7.pc (ctaOf 0 0)
        (some (.ready (w4Cursor4.resume w4PlainLoad [some (s7.mem.cell (gridWord 0))]))) }
  have hni8 : ∀ ae ∈ s8.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni7 (by simp [Occurrence.event?, w4PlainLoad, SiteEvent.emission, isDirectEvent])
  -- === CTA 1: preamble + bump phase + wait phase + atomic add (6 steps, indices 8..13) ===
  have hne01 : ctaOf 0 1 ≠ ctaOf 0 0 := by simp [ctaOf]
  have hpc8_1 : s8.pc (ctaOf 0 1) = some (.ready arSyncNonCoop.start) := by
    simp [s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, L, nonCoopSourceLaunch, ctaOf,
      show 1 < P by omega]
  have hctx8_1 : s8.mem.context (ctaOf 0 1) = (w4InitState P).context (ctaOf 0 1) := by
    change (s6.mem.setView (ctaOf 0 0) _).context (ctaOf 0 1) = _
    rw [context_setView_cta_ne _ 0 0 _ hne01]
    change (physWrites.put s5.mem (gridWord 0) (.of .nat (w4AddendVal P 0))).context (ctaOf 0 1) = _
    have hput : ∀ σ q v, (physWrites.put σ q v).context (ctaOf 0 1) = σ.context (ctaOf 0 1) := fun _ _ _ => rfl
    rw [hput]
    exact hctx1 (ctaOf 0 1) hne01
  have hpids8_1 : (s8.mem.view (ctaOf 0 1)).pids = DistState.programIds [1] := by
    change (s8.mem.block 0 [1]).pids = _; rfl
  have hnpids8_1 : (s8.mem.view (ctaOf 0 1)).numPids = fun ax => if ax = 0 then P else 1 := by
    change (s8.mem.context (ctaOf 0 1)).numPids = _
    rw [hctx8_1]; rfl
  have hnum8 : s8.mem.numRanks = 2 := hnum6
  -- Step 9: preamble for CTA 1
  obtain ⟨b1_1, hst9, hcell9, hnum9, _⟩ := step_preamble hP1 hPmax s8 hnum8 hpc8_1 hpids8_1 hnpids8_1
  let s9 : Config Cursor :=
    { s8 with
      mem := s8.mem.setView (ctaOf 0 1) b1_1
      history := s8.history ++ [.segment (ctaOf 0 1) ∅ ∅]
      pc := Function.update s8.pc (ctaOf 0 1)
        (some (.waiting ((w4PhaseBump 1).head.emission (ctaOf 0 1)) []
          ((w4Cursor1 P 1).resume (w4PhaseBump 1)))) }
  have hni9 : ∀ ae ∈ s9.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni8 (by simp [Occurrence.event?])
  -- Step 10: fire phase bump for CTA 1
  have hcnt9 : Counter.value L.initialCount s9.trace (.phase ⟨0, [1]⟩ 0) = 0 := by
    simp [s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?,
      w4PhaseBump, w4PhaseWait, w4AtomicAdd, w4PlainLoad, SiteEvent.emission, Counter.value,
      Event.bump?, SignalOp.apply, Launch.initialCount, L, nonCoopSourceLaunch]
  have hf10 : Fire L s9.toMachine ((w4PhaseBump 1).head.emission (ctaOf 0 1)) s9.mem [] none := by
    simpa [w4PhaseBump, SiteEvent.emission] using
      Fire.bump (l := L) (s := s9.toMachine) (ctaOf 0 1)
        ⟨.phase ⟨0, [1]⟩ 0, .add, 1, .atomic .cta .release⟩ 0
        (by intro _; simp [Machine.count?, hcnt9])
  have hst10 := fire_single (s := s9) (p := 1) (k := (w4Cursor1 P 1).resume (w4PhaseBump 1))
    (by simp only [s9, Function.update_self]) rfl
    (by intro _ _ _ hq; simp [w4PhaseBump, SiteEvent.emission, Event.accesses, Bump.accesses] at hq)
    hni9 rfl hf10
  let s10 : Config Cursor :=
    { mem := s9.mem
      history := s9.history ++ [.issued (ctaOf 0 1) ((w4PhaseBump 1).head.emission (ctaOf 0 1))]
      pending := []
      pc := Function.update s9.pc (ctaOf 0 1) (some (.ready (((w4Cursor1 P 1).resume (w4PhaseBump 1)) [none]))) }
  have hni10 : ∀ ae ∈ s10.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni9 (by simp [Occurrence.event?, w4PhaseBump, SiteEvent.emission, isDirectEvent])
  -- Step 11: segment for phase wait on CTA 1
  have hst11 := step_emit_empty (P := P) (p := 1) s10 (w4Cursor1 P 1) (w4PhaseWait 1)
    [.emit (w4AtomicAdd P 1), .emit w4PlainLoad, .code [.site syncSite0], .code syncTailNodes]
    hnum9 (by simp [s10, Cursor.resume, w4PhaseBump]) rfl rfl rfl rfl rfl
  let s11 : Config Cursor :=
    { s10 with
      history := s10.history ++ [.segment (ctaOf 0 1) ∅ ∅]
      pc := Function.update s10.pc (ctaOf 0 1)
        (some (.waiting ((w4PhaseWait 1).head.emission (ctaOf 0 1)) []
          ((w4Cursor2 P 1).resume (w4PhaseWait 1)))) }
  have hni11 : ∀ ae ∈ s11.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni10 (by simp [Occurrence.event?])
  -- Step 12: fire phase wait for CTA 1
  have hcnt11 : Counter.value L.initialCount s11.trace (.phase ⟨0, [1]⟩ 0) = 1 := by
    simp [s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial, Machine.trace,
      Occurrence.event?, w4PhaseBump, w4PhaseWait, w4AtomicAdd, w4PlainLoad, SiteEvent.emission,
      Counter.value, Event.bump?, SignalOp.apply, Launch.initialCount, L, nonCoopSourceLaunch]
  have hf12 : Fire L s11.toMachine ((w4PhaseWait 1).head.emission (ctaOf 0 1)) s11.mem [] none := by
    simpa [w4PhaseWait, SiteEvent.emission] using
      Fire.wait (l := L) (s := s11.toMachine) (ctaOf 0 1) (.phase ⟨0, [1]⟩ 0) .ge 1
        (.atomic .cta .acquire) 1 (by simp [Machine.count?, hcnt11]) (Nat.le_refl 1)
  have hst12 := fire_single (s := s11) (p := 1) (k := (w4Cursor2 P 1).resume (w4PhaseWait 1))
    (by simp only [s11, Function.update_self]) rfl
    (by intro _ _ _ hq; simp [w4PhaseWait, SiteEvent.emission, Event.accesses] at hq)
    hni11 rfl hf12
  let s12 : Config Cursor :=
    { mem := s11.mem
      history := s11.history ++ [.issued (ctaOf 0 1) ((w4PhaseWait 1).head.emission (ctaOf 0 1))]
      pending := []
      pc := Function.update s11.pc (ctaOf 0 1) (some (.ready (((w4Cursor2 P 1).resume (w4PhaseWait 1)) [none]))) }
  have hni12 : ∀ ae ∈ s12.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni11 (by simp [Occurrence.event?, w4PhaseWait, SiteEvent.emission, isDirectEvent])
  -- Step 13: segment for atomic add on CTA 1
  have hst13 := step_emit_empty (P := P) (p := 1) s12 (w4Cursor2 P 1) (w4AtomicAdd P 1)
    [.emit w4PlainLoad, .code [.site syncSite0], .code syncTailNodes]
    hnum9 (by simp [s12, Cursor.resume, w4PhaseWait, w4Cursor2]) rfl rfl rfl rfl rfl
  let s13 : Config Cursor :=
    { s12 with
      history := s12.history ++ [.segment (ctaOf 0 1) ∅ ∅]
      pc := Function.update s12.pc (ctaOf 0 1)
        (some (.waiting ((w4AtomicAdd P 1).head.emission (ctaOf 0 1)) []
          (w4Cursor3.resume (w4AtomicAdd P 1)))) }
  have hni13 : ∀ ae ∈ s13.trace, isDirectEvent ae.2 = Bool.true :=
    trace_direct_append hni12 (by simp [Occurrence.event?])
  -- Step 14: fire atomic add on gridWord 0 for CTA 1! (History index 13!)
  have hacc_gw1 : ((w4AtomicAdd P 1).head.emission (ctaOf 0 1)).event.AccessibleBy isSymm (ctaOf 0 1) := by
    intro _ q _ hq
    simp [w4AtomicAdd, SiteEvent.emission, Event.accesses] at hq
    rcases hq with ⟨_, rfl, _⟩
    simp [AccessibleAt, Accessible, ctaOf, gridWord, Agent.rankOf]
  have hf14 : Fire L s13.toMachine ((w4AtomicAdd P 1).head.emission (ctaOf 0 1))
      (physWrites.put s13.mem (gridWord 0)
        ((AtomicOp.add .nat (w4AddendVal P 1)).apply (s13.mem.cell (gridWord 0))))
      [] (some (s13.mem.cell (gridWord 0))) := by
    simpa [w4AtomicAdd, SiteEvent.emission, AtomicOp.toValue, L, nonCoopSourceLaunch] using
      Fire.update (l := L) (s := s13.toMachine) (ctaOf 0 1) (gridWord 0)
        (.atomic .gpu .release) (AtomicOp.add .nat (w4AddendVal P 1)).apply
  have hst14 := fire_single (s := s13) (p := 1) (k := w4Cursor3.resume (w4AtomicAdd P 1))
    (by simp only [s13, Function.update_self]) rfl
    hacc_gw1 hni13 rfl hf14
  let s14 : Config Cursor :=
    { mem := physWrites.put s13.mem (gridWord 0)
        ((AtomicOp.add .nat (w4AddendVal P 1)).apply (s13.mem.cell (gridWord 0)))
      history := s13.history ++ [.issued (ctaOf 0 1) ((w4AtomicAdd P 1).head.emission (ctaOf 0 1))]
      pending := []
      pc := Function.update s13.pc (ctaOf 0 1)
        (some (.ready (w4Cursor3.resume (w4AtomicAdd P 1) [some (s13.mem.cell (gridWord 0))]))) }
  -- Assemble the 14-step Run
  have hrun : Run L s0
      [.agent (ctaOf 0 0), .agent (ctaOf 0 0), .agent (ctaOf 0 0), .agent (ctaOf 0 0),
       .agent (ctaOf 0 0), .agent (ctaOf 0 0), .agent (ctaOf 0 0), .agent (ctaOf 0 0),
       .agent (ctaOf 0 1), .agent (ctaOf 0 1), .agent (ctaOf 0 1), .agent (ctaOf 0 1),
       .agent (ctaOf 0 1), .agent (ctaOf 0 1)] s14 :=
    Run.cons hst1 (Run.cons hst2 (Run.cons hst3 (Run.cons hst4
      (Run.cons hst5 (Run.cons hst6 (Run.cons hst7 (Run.cons hst8
        (Run.cons hst9 (Run.cons hst10 (Run.cons hst11 (Run.cons hst12
          (Run.cons hst13 (Run.cons hst14 (Run.nil _))))))))))))))
  -- Exact 14-element history using concrete emissions (avoiding `syncSite0` unfolding).
  have he_add0 : (w4AtomicAdd P 0).head.emission (ctaOf 0 0) =
      ⟨ctaOf 0 0, .access .update (gridWord 0) (.atomic .gpu .release),
        (AtomicOp.add .nat (w4AddendVal P 0)).toValue⟩ := rfl
  have he_add1 : (w4AtomicAdd P 1).head.emission (ctaOf 0 1) =
      ⟨ctaOf 0 1, .access .update (gridWord 0) (.atomic .gpu .release),
        (AtomicOp.add .nat (w4AddendVal P 1)).toValue⟩ := rfl
  have he_ld0 : w4PlainLoad.head.emission (ctaOf 0 0) =
      ⟨ctaOf 0 0, .access .load (gridWord 0) .plain, .noValue⟩ := rfl
  have hhist : s14.history =
      [.segment (ctaOf 0 0) ∅ ∅,
       .issued (ctaOf 0 0) ((w4PhaseBump 0).head.emission (ctaOf 0 0)),
       .segment (ctaOf 0 0) ∅ ∅,
       .issued (ctaOf 0 0) ((w4PhaseWait 0).head.emission (ctaOf 0 0)),
       .segment (ctaOf 0 0) ∅ ∅,
       .issued (ctaOf 0 0) ⟨ctaOf 0 0, .access .update (gridWord 0) (.atomic .gpu .release),
         (AtomicOp.add .nat (w4AddendVal P 0)).toValue⟩,
       .segment (ctaOf 0 0) ∅ ∅,
       .issued (ctaOf 0 0) ⟨ctaOf 0 0, .access .load (gridWord 0) .plain, .noValue⟩,
       .segment (ctaOf 0 1) ∅ ∅,
       .issued (ctaOf 0 1) ((w4PhaseBump 1).head.emission (ctaOf 0 1)),
       .segment (ctaOf 0 1) ∅ ∅,
       .issued (ctaOf 0 1) ((w4PhaseWait 1).head.emission (ctaOf 0 1)),
       .segment (ctaOf 0 1) ∅ ∅,
       .issued (ctaOf 0 1) ⟨ctaOf 0 1, .access .update (gridWord 0) (.atomic .gpu .release),
         (AtomicOp.add .nat (w4AddendVal P 1)).toValue⟩] := by
    simp only [s14, s13, s12, s11, s10, s9, s8, s7, s6, s5, s4, s3, s2, s1, s0, Launch.initial,
      List.nil_append, List.cons_append, he_add0, he_add1, he_ld0]
  refine ⟨_, s14, hrun, ?_⟩
  rw [hhist]
  exact w4_race_of_history P

/-- **W1+W4 model race (not a `#1709` finding; `¬ DRF`, parametric `2 ≤ P ≤ 2^31`):**
under VeriTile's signed W1 + W4 projection, `arSyncNonCoop` (`use_cooperative=False`)
violates `DRF` on `grid_barrier_ptr[0]` for every multi-CTA launch (`2 ≤ P ≤ 2^31`);
the race follows from the W1 plain-load reading of `ld_acquire`, not from D5 (no hardware claim). -/
theorem compiled_w4_not_drf {P : Nat} (hP : 2 ≤ P) (hPmax : P ≤ w4HighBit) :
    ¬ DRF (nonCoopSourceLaunch P) (w4InitState P) := by
  intro hdrf
  obtain ⟨sched, final, hrun, hrace⟩ := compiled_w4_grid_barrier_race hP hPmax
  exact hdrf sched final hrun hrace

/-- Concrete `P = 2` corollary of the W1+W4 model race (not a `#1709` finding). -/
theorem compiled_w4_not_drf_p2 :
    ¬ DRF (nonCoopSourceLaunch 2) (w4InitState 2) :=
  compiled_w4_not_drf (by omega) (by decide)

end SymbolicW4

/-! ### Section 5: Axiom and trust-assumption pins -/

#axiomsClean w4Addend_master
#axiomsClean w4Addend_worker
#axiomsClean sum_w4AddendVal
#axiomsClean w4Polling_barrier1_partial
#axiomsClean w4Polling_barrier1_done
#axiomsClean w4Polling_barrier2_partial
#axiomsClean w4Polling_barrier2_done
#axiomsClean bit31_flip_2pow31_to_2pow32
#axiomsClean w4_solo_projection
#axiomsClean w4_two_cta_projection
#axiomsClean compiled_w4_grid_barrier_race
#axiomsClean compiled_w4_not_drf
#axiomsClean compiled_w4_not_drf_p2

/--
info: Trust assumptions used by w4Addend_master:
  none
-/
#guard_msgs in #print_trust_assumptions w4Addend_master
/--
info: Trust assumptions used by w4Addend_worker:
  none
-/
#guard_msgs in #print_trust_assumptions w4Addend_worker
/--
info: Trust assumptions used by sum_w4AddendVal:
  none
-/
#guard_msgs in #print_trust_assumptions sum_w4AddendVal
/--
info: Trust assumptions used by w4Polling_barrier1_partial:
  none
-/
#guard_msgs in #print_trust_assumptions w4Polling_barrier1_partial
/--
info: Trust assumptions used by w4Polling_barrier1_done:
  none
-/
#guard_msgs in #print_trust_assumptions w4Polling_barrier1_done
/--
info: Trust assumptions used by w4Polling_barrier2_partial:
  none
-/
#guard_msgs in #print_trust_assumptions w4Polling_barrier2_partial
/--
info: Trust assumptions used by w4Polling_barrier2_done:
  none
-/
#guard_msgs in #print_trust_assumptions w4Polling_barrier2_done
/--
info: Trust assumptions used by bit31_flip_2pow31_to_2pow32:
  none
-/
#guard_msgs in #print_trust_assumptions bit31_flip_2pow31_to_2pow32
/--
info: Trust assumptions used by w4_solo_projection:
  none
-/
#guard_msgs in #print_trust_assumptions w4_solo_projection
/--
info: Trust assumptions used by w4_two_cta_projection:
  none
-/
#guard_msgs in #print_trust_assumptions w4_two_cta_projection
/--
info: Trust assumptions used by compiled_w4_grid_barrier_race:
  none
-/
#guard_msgs in #print_trust_assumptions compiled_w4_grid_barrier_race
/--
info: Trust assumptions used by compiled_w4_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions compiled_w4_not_drf
/--
info: Trust assumptions used by compiled_w4_not_drf_p2:
  none
-/
#guard_msgs in #print_trust_assumptions compiled_w4_not_drf_p2

end VeriTile.Bench.MoeReduceAR.NonCooperative
