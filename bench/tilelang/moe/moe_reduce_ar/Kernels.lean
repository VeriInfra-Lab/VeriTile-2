import VeriTile.TileLang.Scale.Mem
import VeriTile.TileLang.Scale.Comm
import VeriTile.Interp.Reflect
import VeriTile.Interp.Carrier.Float
import VeriTile.Interp.Run.Grid
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.moe_reduce_ar.Proofs.Reference

/-!
# K-M.22 (`#287`): TileScale `moe_reduce_ar` — Hand-Written Transcription (`Kernels.lean`)

**Transcription status:** Because TileScale front-end admission (`#1606`, landed 2026-12-20 via
#2375) has no lowering from an admitted program to a `Dist.Launch`,
this module is a **hand-written Lean transcription** checked against the authored TileScale
source `bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py` (targeting pinned API
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; no upstream TileScale
`moe_reduce_ar` source exists; does not run at DeepEP v1 pin `9ba8a605`, and
`deepep_v1_calls_read_by_main_rows` does not cover these calls) by `check_sources.py`
(it is NOT front-end admitted through a `tilescale { }` elaborator).

Contents:
1. **TileScale primitive-lowering correspondence** via `VeriTile.TileLang.Scale.Mem` and
   `VeriTile.TileLang.Scale.Comm` for every distributed/synchronization call in
   `moe_reduce_ar.py` (`T.get_rank`, `T.get_num_ranks`, `T.atom_add`, `T.st`, `T.wait_eq`,
   `T.get_block`), plus positive cross-rank `SyncEdge` and negative scope/order controls.
2. **Hand-written local tile arithmetic kernels** (`reduceTopkTileKernel`,
   `allReduceTileKernel`) transcribed from Phases 1 and 3 of `reduce_topk_allreduce_kernel`,
   reflected via `reflect_kernel`, and executed on the concrete two-rank fixture
   (`TWO_RANK_AR_FIXTURE`) through `VeriTile.Interp.Run.runGrid`.
3. **Explicit reduction order, reference & BF16 exactness bridge** tying the two-rank fixture
   outputs (`[[13, 19], [13, 19]]`) directly to `VeriTile.Bench.MoeReduceAR.Reference.output`
   (`VeriTile.Dist.allReduce`) and software nearest-even BF16 arithmetic.
-/

namespace VeriTile.Bench.TileScale.MoeReduceAR.Kernels

open VeriTile VeriTile.Triton VeriTile.Triton.FP
open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.Dist.Frontend.TritonDist
open VeriTile.TileLang.Scale
open VeriTile.Interp VeriTile.Interp.Run VeriTile.Interp.Binary64

/-! ## 1. TileScale Primitive Lowering Correspondence (`moe_reduce_ar.py`) -/

/-- Anchor `ts.ar.rank_query`: `T.get_rank()` and `T.get_num_ranks()` in
`reduce_topk_allreduce_kernel.main` emit no distributed event and match
`dl.rank` / `dl.num_ranks`. -/
theorem rankQuery_eq_dl (x : Args) :
    Rows.TileScale.«get_rank».instantiate x = some (.events []) ∧
    Rows.TileScale.«get_num_ranks».instantiate x = some (.events []) ∧
    Rows.TileScale.«get_rank».instantiate x = Rows.DL.«rank».instantiate x ∧
    Rows.TileScale.«get_num_ranks».instantiate x = Rows.DL.«num_ranks».instantiate x := by
  have hr := Comm.get_rank_eq_dl x
  have hn := Comm.get_num_ranks_eq_dl x
  exact ⟨hr.1.trans hr.2, hn.1.trans hn.2, hr.1, hn.1⟩

/-- Anchor `ts.ar.prod_counter_add`: repaired producer counter increment
`T.atom_add(gemm_counter[group_id], 1, scope="gpu", sem="acq_rel")` in
`moe_gather_ar_grouped_gemm_kernel.main`. -/
theorem prodCounterAdd_lower (x : Args) (p : Addr) :
    Mem.lower .tileScale71e7145 .atomAdd "gpu" "acq_rel" { x with cells := [p] } =
      some (.lanes [[.access .update p (.atomic .gpu .acqRel)]]) :=
  rfl

/-- Anchor `ts.ar.prod_flag_publish`: last-arriver ready-flag store
`T.st(gemm_done_flag[group_id], 1, scope="gpu", sem="release")` in
`moe_gather_ar_grouped_gemm_kernel.main`. -/
theorem prodFlagPublish_lower (x : Args) (p : Addr) :
    Mem.lower .tileScale71e7145 .st "gpu" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .gpu .release)]]) :=
  rfl

/-- Anchor `ts.ar.prod_counter_reset`: last-arriver counter reset
`T.st(gemm_counter[group_id], 0, scope="gpu", sem="relaxed")` in
`moe_gather_ar_grouped_gemm_kernel.main`. -/
theorem prodCounterReset_lower (x : Args) (p : Addr) :
    Mem.lower .tileScale71e7145 .st "gpu" "relaxed" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .gpu .relaxed)]]) :=
  rfl

/-- Anchor `ts.ar.cons_flag_wait`: consumer chunk-ready wait
`T.wait_eq(gemm_done_flag[n_chunk], 1, scope="gpu", semantics="acquire")` in
`reduce_topk_allreduce_kernel.main`, matching `dl.wait(..., scope="gpu", semantic="acquire")`. -/
theorem consFlagWait_lower (x : Args) (p : Addr) :
    Comm.lowerWait .eq "gpu" "acquire" { x with word := p, value := 1 } =
      some (.events [.wait (.word p) .eq 1 (.atomic .gpu .acquire)]) ∧
    Comm.lowerWait .eq "gpu" "acquire" { x with word := p, value := 1 } =
      some (.events [(DL.Wait.mk p 1 1 .gpu .acquire).event .eq 0]) := by
  have hm : Comm.waitMode "gpu" "acquire" = some (.atomic .gpu .acquire) := rfl
  exact ⟨Comm.lowerWait_eq hm .eq _, (Comm.wait_eq_dl (rel := .eq) (reading := .eq) rfl hm _).1⟩

/-- Anchor `ts.ar.cons_peer_ready_publish`: cross-rank ready store
`T.st(topk_done_flag[peer, rank], 1, scope="sys", sem="release", dst_pe=peer)` in
`reduce_topk_allreduce_kernel.main`. -/
theorem consPeerReadyPublish_lower (x : Args) (p : Addr) :
    Mem.lower .tileScale71e7145 .st "sys" "release" { x with cells := [p] } =
      some (.lanes [[.access .store p (.atomic .sys .release)]]) :=
  rfl

/-- Anchor `ts.ar.cons_peer_ready_wait`: cross-rank ready wait
`T.wait_eq(topk_done_flag[rank, src_rank], 1, scope="sys", semantics="acquire")` in
`reduce_topk_allreduce_kernel.main`. -/
theorem consPeerReadyWait_lower (x : Args) (p : Addr) :
    Comm.lowerWait .eq "sys" "acquire" { x with word := p, value := 1 } =
      some (.events [.wait (.word p) .eq 1 (.atomic .sys .acquire)]) := by
  have hm : Comm.waitMode "sys" "acquire" = some (.atomic .sys .acquire) := rfl
  exact Comm.lowerWait_eq hm .eq _

/-- Anchor `ts.ar.cons_get_block`: peer symmetric buffer pull
`T.get_block(T.address_of(symm_reduce_buffer[...]), T.address_of(peer_stage[0, 0]), BLOCK_M * BLOCK_N, src_rank)`
in `reduce_topk_allreduce_kernel.main` lowers to plain per-cell load + store on remapped
addresses (W1, E-TS1/E-TS3). -/
theorem consGetBlock_lower (x : Args) (h : x.src.length = x.dst.length) :
    Rows.TileScale.«get_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st _ (by simp [Comm.copyRows]) x h).1

/-- Positive sync-edge control: system-scope `T.st(sys, release)` and `T.wait_eq(sys, acquire)`
on `topk_done_flag` form a signed `SyncEdge` across arbitrary ranks and arbitrary `reach`. -/
theorem sys_peerReady_syncEdge (writer reader : Agent) (flag payload : Addr) (reach : ShmemReach) :
    Mode.Pairs reach payload writer reader (.atomic .sys .release) (.atomic .sys .acquire) ∧
    SyncEdge reach payload
      (writer, .access .store flag (.atomic .sys .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) := by
  refine ⟨by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers], ?_⟩
  exact ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- Negative control (scope): GPU-scope `T.st(gpu, release)` and `T.wait_eq(gpu, acquire)`
form NO cross-rank `Mode.Pairs` or `SyncEdge` between distinct ranks. -/
theorem gpu_peerReady_no_crossRank_syncEdge {writer reader : Agent}
    (hne : writer.rankOf ≠ reader.rankOf) (flag payload : Addr) (reach : ShmemReach) :
    ¬ Mode.Pairs reach payload writer reader (.atomic .gpu .release) (.atomic .gpu .acquire) ∧
    ¬ SyncEdge reach payload
      (writer, .access .store flag (.atomic .gpu .release))
      (reader, .wait (.word flag) .eq 1 (.atomic .gpu .acquire)) := by
  refine ⟨by simp [Mode.Pairs, Scope.covers, hne], ?_⟩
  exact not_syncEdge_of_acquire_gpu (c := .word flag) (o := .acquire) rfl hne

/-- Negative control (counter repair): unrepaired GPU-release `T.atom_add` has
`acquires = false` (no incoming counter `SyncEdge` from an earlier producer CTA), whereas
the repaired GPU `acq_rel` `T.atom_add` has both `acquires = true` and `releases = true`. -/
theorem unrepaired_release_counter_no_acquire (x : Args) (p : Addr)
    (earlier later : Agent) (payload : Addr) (reach : ShmemReach) :
    Mem.lower .tileScale71e7145 .atomAdd "gpu" "release" { x with cells := [p] } =
      some (.lanes [[.access .update p (.atomic .gpu .release)]]) ∧
    MemOrder.acquires .release = Bool.false ∧
    MemOrder.acquires .acqRel = Bool.true ∧
    MemOrder.releases .acqRel = Bool.true ∧
    ¬ SyncEdge reach payload
      (earlier, .access .update p (.atomic .gpu .release))
      (later, .access .update p (.atomic .gpu .release)) := by
  refine ⟨rfl, rfl, rfl, rfl, ?_⟩
  rintro ⟨_, m1, _, _, ha, hp⟩
  simp [Event.acquireOf?, AccessKind.reads] at ha
  rcases ha with ⟨rfl, rfl⟩
  cases m1 <;> simp [Mode.Pairs, MemOrder.acquires] at hp

/-! ## 2. Hand-Written Local Tile Arithmetic Kernels (`VeriTile.Interp`) -/

/-- Hand-written `ComputeKernel` transcription of Phase 1's top-k slot summation in
`reduce_topk_allreduce_kernel.main` for `TOPK = 2`, `BLOCK_M = 1`, `BLOCK_N = cols`:
loads expert slot 0 (`gemm_in[0 .. cols-1]`) and slot 1 (`gemm_in[cols .. 2*cols-1]`) as BF16,
accumulates in FP32 in explicit slot order (`0 + 1`), casts back to BF16, and stores to
`local_out[0 .. cols-1]`. -/
def reduceTopkTileKernel (cols : Nat) : ComputeKernel :=
  let offs : ComputeStmt := .alg (.assign .nat [cols] "offs" (.arange cols))
  let s1Offs : ComputeStmt := .alg (.assign .nat [cols] "offs1"
    (.add .nat (.consSame .nil) (.ref .nat [cols] "offs") (.full [cols] (.constNat cols))))
  let load0 : ComputeStmt := .alg (.assign .bf16 [cols] "v0"
    (.load .bf16 (.region ("gemm_in" : RegionName) (.ref .nat [cols] "offs")) .none))
  let load1 : ComputeStmt := .alg (.assign .bf16 [cols] "v1"
    (.load .bf16 (.region ("gemm_in" : RegionName) (.ref .nat [cols] "offs1")) .none))
  let acc0 : ComputeStmt := .alg (.assign .real [cols] "acc0"
    (.castFloat .bf16 .real (.ref .bf16 [cols] "v0")))
  let acc1 : ComputeStmt := .alg (.assign .real [cols] "acc1"
    (.castFloat .bf16 .real (.ref .bf16 [cols] "v1")))
  let sumAcc : ComputeStmt := .alg (.assign .real [cols] "local_acc"
    (.add .real (.consSame .nil) (.ref .real [cols] "acc0") (.ref .real [cols] "acc1")))
  let castOut : ComputeStmt := .alg (.assign .bf16 [cols] "local_stage"
    (.castFloat .real .bf16 (.ref .real [cols] "local_acc")))
  let storeOut : ComputeStmt := .alg (.store .bf16 [cols]
    (.region ("local_out" : RegionName) (.ref .nat [cols] "offs"))
    (.ref .bf16 [cols] "local_stage") .none)
  .mk ["gemm_in"] ["local_out"]
    [offs, s1Offs, load0, load1, acc0, acc1, sumAcc, castOut, storeOut]

reflect_kernel reduceTopkTileKernel

/-- Hand-written `ComputeKernel` transcription of Phase 3's cross-rank all-reduce summation in
`reduce_topk_allreduce_kernel.main` for `WORLD_SIZE = 2`, `BLOCK_M = 1`, `BLOCK_N = cols`:
loads rank 0's `symm_reduce_buffer` (`symm_in[0 .. cols-1]`) and rank 1's `symm_reduce_buffer`
(`symm_in[cols .. 2*cols-1]`) as BF16, accumulates in FP32 in explicit rank order (`0 + 1`),
casts back to BF16, and stores to `output[0 .. cols-1]`. -/
def allReduceTileKernel (cols : Nat) : ComputeKernel :=
  let offs : ComputeStmt := .alg (.assign .nat [cols] "offs" (.arange cols))
  let r1Offs : ComputeStmt := .alg (.assign .nat [cols] "offs1"
    (.add .nat (.consSame .nil) (.ref .nat [cols] "offs") (.full [cols] (.constNat cols))))
  let load0 : ComputeStmt := .alg (.assign .bf16 [cols] "s0"
    (.load .bf16 (.region ("symm_in" : RegionName) (.ref .nat [cols] "offs")) .none))
  let load1 : ComputeStmt := .alg (.assign .bf16 [cols] "s1"
    (.load .bf16 (.region ("symm_in" : RegionName) (.ref .nat [cols] "offs1")) .none))
  let acc0 : ComputeStmt := .alg (.assign .real [cols] "acc0"
    (.castFloat .bf16 .real (.ref .bf16 [cols] "s0")))
  let acc1 : ComputeStmt := .alg (.assign .real [cols] "acc1"
    (.castFloat .bf16 .real (.ref .bf16 [cols] "s1")))
  let sumAcc : ComputeStmt := .alg (.assign .real [cols] "final_acc"
    (.add .real (.consSame .nil) (.ref .real [cols] "acc0") (.ref .real [cols] "acc1")))
  let castOut : ComputeStmt := .alg (.assign .bf16 [cols] "final_stage"
    (.castFloat .real .bf16 (.ref .real [cols] "final_acc")))
  let storeOut : ComputeStmt := .alg (.store .bf16 [cols]
    (.region ("output" : RegionName) (.ref .nat [cols] "offs"))
    (.ref .bf16 [cols] "final_stage") .none)
  .mk ["symm_in"] ["output"]
    [offs, r1Offs, load0, load1, acc0, acc1, sumAcc, castOut, storeOut]

reflect_kernel allReduceTileKernel

/-! ## 3. Concrete Two-Rank Fixture, Sequential Tile Interpreter Run & BF16/Spec Match -/

/-- Shared concrete two-rank fixture `[rank][slot][col]` matching `TWO_RANK_AR_FIXTURE`
in `moe_reduce_ar.py` (1 token, 2 expert slots, 2 columns). Every input, intermediate subtotal,
and all-reduce output is a small positive integer exact in BF16, FP16, FP32, and Nat. -/
def fixtureRows : Fin 2 → Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨0, _⟩, ⟨1, _⟩, ⟨0, _⟩ => 3
  | ⟨0, _⟩, ⟨1, _⟩, ⟨1, _⟩ => 5
  | ⟨1, _⟩, ⟨0, _⟩, ⟨0, _⟩ => 7
  | ⟨1, _⟩, ⟨0, _⟩, ⟨1, _⟩ => 11
  | ⟨1, _⟩, ⟨1, _⟩, ⟨0, _⟩ => 2
  | ⟨1, _⟩, ⟨1, _⟩, ⟨1, _⟩ => 1

/-- Expected all-reduce output `[rank][col]` matching `TWO_RANK_AR_EXPECTED` in
`moe_reduce_ar.py`: both rank 0 and rank 1 receive `[13, 19]`. -/
def fixtureExpected : Fin 2 → Fin 2 → Nat
  | ⟨0, _⟩, ⟨0, _⟩ => 13
  | ⟨0, _⟩, ⟨1, _⟩ => 19
  | ⟨1, _⟩, ⟨0, _⟩ => 13
  | ⟨1, _⟩, ⟨1, _⟩ => 19

/-- Execute `reduceTopkTileKernel.mirror 2` on one rank's 2 expert slots via
`VeriTile.Interp.Run.runGrid Binary64.algebra`. -/
def runReduceTopkTile (slot0 slot1 : Array Float) : Option (Array Float) := do
  let initMem : RegionName → Nat → Structural.Cell Float := fun reg off =>
    if reg == "gemm_in" then
      if off < 2 then .mk .bf16 (slot0.getD off 0.0)
      else .mk .bf16 (slot1.getD (off - 2) 0.0)
    else .mk .bf16 0.0
  let s0 : State Float := {
    init := initMem
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => Structural.defaultValue d
  }
  let sf ← runGrid Binary64.algebra (reduceTopkTileKernel.mirror 2) [1] s0
  pure #[(sf.read "local_out" 0).read .bf16, (sf.read "local_out" 1).read .bf16]

/-- Execute `allReduceTileKernel.mirror 2` on the two ranks' reduced buffers via
`VeriTile.Interp.Run.runGrid Binary64.algebra`. -/
def runAllReduceTile (r0Buf r1Buf : Array Float) : Option (Array Float) := do
  let initMem : RegionName → Nat → Structural.Cell Float := fun reg off =>
    if reg == "symm_in" then
      if off < 2 then .mk .bf16 (r0Buf.getD off 0.0)
      else .mk .bf16 (r1Buf.getD (off - 2) 0.0)
    else .mk .bf16 0.0
  let s0 : State Float := {
    init := initMem
    pids := fun _ => 0
    numPids := fun _ => 1
    undef := fun d _ _ => Structural.defaultValue d
  }
  let sf ← runGrid Binary64.algebra (allReduceTileKernel.mirror 2) [1] s0
  pure #[(sf.read "output" 0).read .bf16, (sf.read "output" 1).read .bf16]

/-- End-to-end sequential two-rank tile interpreter run on `fixtureRows`:
runs `reduceTopkTileKernel.mirror` on both ranks, then `allReduceTileKernel.mirror` on both ranks. -/
def runTwoRankTileInterp : Option (Array (Array Float)) := do
  let r0_red ← runReduceTopkTile #[1.0, 2.0] #[3.0, 5.0]
  let r1_red ← runReduceTopkTile #[7.0, 11.0] #[2.0, 1.0]
  let out0 ← runAllReduceTile r0_red r1_red
  let out1 ← runAllReduceTile r0_red r1_red
  pure #[out0, out1]

-- Verified directly by VeriTile.Interp.Run.runGrid Binary64.algebra:
#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[13.0, 19.0]]

/-- Tie the concrete two-rank fixture expected outputs directly to the signed
`VeriTile.Dist.allReduce` / `Bench.MoeReduceAR.Reference.output` specification. -/
theorem fixture_matches_reference (dst col : Fin 2) :
    VeriTile.Bench.MoeReduceAR.Reference.output (tokens := 1)
      (fun _ _ => .add (.input 0) (.input 1))
      (fun q (_ : Fin 1) k c => (fixtureRows q k c : ℝ)) dst (0, col) =
      (fixtureExpected dst col : ℝ) := by
  unfold VeriTile.Bench.MoeReduceAR.Reference.output allReduce
  fin_cases dst <;> fin_cases col <;>
    norm_num [ReduceOrder.eval, Fin.sum_univ_two, fixtureRows, fixtureExpected]

private def bf16LocalSum (q col : Fin 2) : FP.Value .bf16 :=
  FP.add .ieeeValue
    (FP.round .bf16 .ieeeValue ((fixtureRows q 0 col : Nat) : Rat) Bool.false)
    (FP.round .bf16 .ieeeValue ((fixtureRows q 1 col : Nat) : Rat) Bool.false)

/-- Under software nearest-even BF16 arithmetic, every local top-k subtotal and every
cross-rank all-reduce output of the two-rank fixture is exact and nonzero. -/
theorem fixture_bf16_exact : ∀ (dst c : Fin 2),
    (∀ q : Fin 2,
      (bf16LocalSum q c).toRat? = some ((fixtureRows q 0 c + fixtureRows q 1 c : Nat) : Rat) ∧
      fixtureRows q 0 c + fixtureRows q 1 c ≠ 0) ∧
    (FP.add .ieeeValue (bf16LocalSum 0 c) (bf16LocalSum 1 c)).toRat? =
      some (fixtureExpected dst c : Rat) := by
  decide +kernel

#axiomsClean rankQuery_eq_dl
#axiomsClean prodCounterAdd_lower
#axiomsClean prodFlagPublish_lower
#axiomsClean prodCounterReset_lower
#axiomsClean consFlagWait_lower
#axiomsClean consPeerReadyPublish_lower
#axiomsClean consPeerReadyWait_lower
#axiomsClean consGetBlock_lower
#axiomsClean sys_peerReady_syncEdge
#axiomsClean gpu_peerReady_no_crossRank_syncEdge
#axiomsClean unrepaired_release_counter_no_acquire
#axiomsClean reduceTopkTileKernel.toReal_mirror
#axiomsClean allReduceTileKernel.toReal_mirror
#axiomsClean fixture_matches_reference
#axiomsClean fixture_bf16_exact

/--
info: Trust assumptions used by rankQuery_eq_dl:
  none
-/
#guard_msgs in
#print_trust_assumptions rankQuery_eq_dl

/--
info: Trust assumptions used by prodCounterAdd_lower:
  none
-/
#guard_msgs in
#print_trust_assumptions prodCounterAdd_lower

/--
info: Trust assumptions used by prodFlagPublish_lower:
  none
-/
#guard_msgs in
#print_trust_assumptions prodFlagPublish_lower

/--
info: Trust assumptions used by prodCounterReset_lower:
  none
-/
#guard_msgs in
#print_trust_assumptions prodCounterReset_lower

/--
info: Trust assumptions used by consFlagWait_lower:
  none
-/
#guard_msgs in
#print_trust_assumptions consFlagWait_lower

/--
info: Trust assumptions used by consPeerReadyPublish_lower:
  none
-/
#guard_msgs in
#print_trust_assumptions consPeerReadyPublish_lower

/--
info: Trust assumptions used by consPeerReadyWait_lower:
  none
-/
#guard_msgs in
#print_trust_assumptions consPeerReadyWait_lower

/--
info: Trust assumptions used by consGetBlock_lower:
  none
-/
#guard_msgs in
#print_trust_assumptions consGetBlock_lower

/--
info: Trust assumptions used by fixture_matches_reference:
  none
-/
#guard_msgs in
#print_trust_assumptions fixture_matches_reference

/--
info: Trust assumptions used by fixture_bf16_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions fixture_bf16_exact

end VeriTile.Bench.TileScale.MoeReduceAR.Kernels
