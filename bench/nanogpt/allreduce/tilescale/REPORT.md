# TileScale DDP Gradient AllReduce (K-N.24, `#221`)

This directory contains the pinned upstream TileScale multimem allreduce source, verbatim `tilescale { ... }` quotations covering every call site across all three kernels, AST-checked §5.5 `Scale.Mem` lowering ties, hand-written S4 distributed launches and correctness proofs reusing [AllReduce.lean](../../../../VeriTile/Dist/Spec/AllReduce.lean) and [Contract.lean](../triton_dist/Contract.lean) unchanged, concrete negative controls / model counterexamples, and closed zero-binder witnesses.

- **Pinned upstream source (`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, blob `42acdb1167c584848622fe168c0d4acaceb6b6d2`):** [example_multimem_allreduce.py](example_multimem_allreduce.py)
- **Verbatim quotations, §5.5 lowering ties, S7/Contract bridge, and S4 launches:** [Kernels.lean](Kernels.lean)
- **Symbolic S4 + S7 correctness proofs (`one_shot`, `two_shot`):** [Correct.lean](Correct.lean)
- **Negative controls & model counterexamples:** [Negatives.lean](Negatives.lean)
- **Closed zero-binder witnesses & trust/axiom audits:** [Check.lean](Check.lean)
- **Cursor pilot (`#2595` sub-step 2.7) & lockstep equivalence to `oneShotLaunch`:** [CursorPilot.lean](CursorPilot.lean)
- **Source correspondence checker & unittest suite:** [check_sources.py](check_sources.py), [test_sources.py](test_sources.py)

## 1. Pinned Kernels & Verbatim `tilescale { ... }` Call-Site Coverage

Per owner decision d4 (2026-12-08, `#94`): *`TileScale examples/distributed/allreduce call sites parse`*. All three `@tilelang.jit` kernel factories in [example_multimem_allreduce.py](example_multimem_allreduce.py) (lines 48–126) are quoted verbatim via `tilescale { ... }` in [Kernels.lean](Kernels.lean), pass the E-TS5 noncoherent-load check (`programs_noncoherent_ok`), and are checked for exact Python AST and call-site correspondence by [check_sources.py](check_sources.py):

| Kernel (`example_multimem_allreduce.py`) | Quotation (`Kernels.lean`) | Statement-level `T.*` call sites | Expression-level `T.*` call sites |
| --- | --- | --- | --- |
| `multimem_allreduce_one_shot_kernel` (L48–63) | `oneShotProgram` | `T.multimem_ld_reduce(..., reduce_op=T.MultimemReduceOp.ADD)`, `T.copy` | `T.ceildiv`, `T.alloc_fragment` |
| `multimem_allreduce_two_shot_kernel` (L73–91) | `twoShotProgram` | `T.multimem_ld_reduce(..., reduce_op=T.MultimemReduceOp.ADD)`, `T.multimem_st` | `T.ceildiv`, `T.get_rank`, `T.alloc_fragment` |
| `multimem_allreduce_two_shot_tma_copy_kernel` (L101–125) | `twoShotTmaCopyProgram` | `T.multimem_ld_reduce(..., reduce_op=T.MultimemReduceOp.ADD)`, `T.copy`, `T.sync_threads`, `T.tma_copy`, `T.tma_store_wait(0, False)` | `T.ceildiv`, `T.get_rank`, `T.alloc_fragment`, `T.alloc_shared` |

The theorems `oneShotProgram_calls`, `twoShotProgram_calls`, and `twoShotTmaCopyProgram_calls` prove the exact call-site inventories by kernel reduction (`decide +kernel`), and `parsed_multimem_calls_lower` lowers every parsed `T.multimem_ld_reduce` (`MultimemReduceOp.ADD`) and `T.multimem_st` call directly from the quoted ASTs through [VeriTile.TileLang.Scale.Mem](../../../../VeriTile/TileLang/Scale/Mem.lean) (`Mem.lowerMultimem`) to `Rows.TileScale.«multimem_ld_reduce»` (W1 plain per-replica loads) and `Rows.TileScale.«multimem_st»` (W1 plain per-replica stores).

## 2. Semantic Boundaries (`#65`, `#1606`, Host Barriers, and TMA Experimental Path)

- **`#65` S6 boundary on `multimem_ld_reduce` vs `multimem_st`:** As proved in `multimemLdReduce_no_s6_collective`, `Mem.lowerMultimemCollective (.ldReduce .add) ... = none`: `T.multimem_ld_reduce` has no S6 collective and lowers only to W1 plain per-replica loads (`Rows.TileScale.«multimem_ld_reduce»`). Consequently, the hardware sum-reduction over the loaded replicas is modeled explicitly at the CTA-continuation / real-arithmetic level (`prefixRealSum` / `cellReal` accumulation), matching S7.3 `allReduce_eq_sum_of_covers` (`multimemOrder_allReduce_eq_sum`) and `Contract.ring_allReduce_eq_sum` / `Contract.ddpMean_eq` (`multimemOrder_eq_ringOrder`). By contrast, `T.multimem_st` lowers to W1 plain per-replica stores (`Rows.TileScale.«multimem_st»`) and connects to S6.6 sys-scope release/acquire (`multimemSt_s6_sys_syncEdge`) with its GPU-scope cross-rank reverse control (`multimemSt_s6_gpu_crossRank_no_syncEdge`).
- **TileScale admission (`#1606`) and `#2595` sub-step 2.7 `one_shot` Cursor pilot (`DL-98`):** admission landed on 2026-12-20 via #2375; generic step-2.5 `Cursor.resolveCut` / `Cursor.program` still refuses `T.multimem_ld_reduce` (`oneShot_cursorProgram_refused`, see Section 5 and [DL-98](../../../../documents/LimitsRegister.md#dl-98)). [CursorPilot.lean](CursorPilot.lean) generates `oneShotPilotLaunch oneShotProgram` directly from the verbatim `oneShotProgram` AST via `Program.bind` → `ScaleArgs.ofSpecializedKernel` → `Scale.Cursor.next` (instantiating all four `#2736` `CursorMeta` metatheorems) → `evalRegionOperand` → `ScaleArgs.multimemArgs` → `Scale.Mem.lowerMultimem` → A5.2 `Ops.copyAdmits`, and proves symbolic lockstep bisimulation and full S4/S7 correctness equivalence with `oneShotLaunch`. `twoShotLaunch` remains a hand-written S4 transcription tied to the quoted ASTs by `parsed_multimem_calls_lower` and [check_sources.py](check_sources.py) (9 live mutation rejection controls).
- **Host-barrier boundary:** In [example_multimem_allreduce.py](example_multimem_allreduce.py) (lines 221–222, 241–245, 279–280), the host executes `torch.cuda.synchronize(); dist.barrier(group)` before and after each launch. Pre-launch visibility of `mcast_buf` is an explicit precondition of `oneShot_correct` and `twoShot_correct`; post-launch host synchronization is required before any rank reads peer-written shards of `local_buf` after `two_shot`. Both barrier boundaries are backed by explicit `DataRace` / `¬ DRF` negative controls in [Negatives.lean](Negatives.lean).
- **Experimental `two_shot_tma_copy`:** All call sites (`T.multimem_ld_reduce`, `T.copy`, `T.sync_threads`, `T.tma_copy`, `T.tma_store_wait(0, False)`) parse via `twoShotTmaCopyProgram` and share the exact `N_per_rank = N // num_ranks` and `offset = local_rank * N_per_rank + bx * block_N` sharding arithmetic as `two_shot` (inheriting its divisibility findings); TMA multicast store hardware execution semantics are not modeled in S4 beyond the parsed quotation and W1 `multimem_ld_reduce` lowering.
- **No floating-point or live TIR export claim:** Correctness is over dtype-erased real arithmetic (`ℝ`); DDP division by `W` occurs outside the device kernel (`ddpMean`). On CPU-only hosts without `tvm`/`tilelang`, [check_sources.py](check_sources.py) reports that live TVM/TileScale TIR export is unavailable and verifies the pinned blob SHA and static Python AST correspondence.

## 3. Proved Theorems ([Correct.lean](Correct.lean), [Check.lean](Check.lean))

For arbitrary `G : Geom` (`W > 0`, `numCtas > 0`, `blockN > 0`, `nElems > 0`), arbitrary `w : CellWrites`, and arbitrary `init : DistState` (under `reach := .global`, E-TS1, zero `CountingEdge`s, zero staging imports, `#print_trust_assumptions: none`):

- **`oneShot_correct`** (under `OneShotValid G`: `G.blockN ∣ G.nElems ∧ G.numCtas = G.nElems / G.blockN`): proves `SoundLaunch`, `NoFault`, `CanCompleteFromEveryPrefix`, `DRF`, `Safe`, `Completes`, and `ImplementsAll` against `OneShotPost G init` — every rank `r` and element `e < N` receives `∑ q, mcastTensor init q e` in `result[e]` (agreeing with `allReduce`, `ringOrder`, and `ddpMean` upon dividing by `W`) while preserving `mcast_buf` and all untouched addresses.
- **`twoShot_correct`** (under `TwoShotValid G`: `G.W ∣ G.nElems ∧ G.blockN ∣ (G.nElems / G.W) ∧ G.numCtas = (G.nElems / G.W) / G.blockN`): proves `SoundLaunch`, `NoFault`, `CanCompleteFromEveryPrefix`, `DRF` (no in-kernel cross-rank barrier needed because shards are disjoint and each CTA's `multimem_ld_reduce` loads precede its `multimem_st` stores in PO), `Safe`, `Completes`, and `ImplementsAll` against `TwoShotPost G init` — every replica `mcast_buf` on every rank `q` and every element `e < N` receives the full `allReduce` sum (and `ddpMean` upon dividing by `W`), preserving all untouched addresses.
- **Closed zero-binder witnesses ([Check.lean](Check.lean)):**
  - `oneShot_concrete_witness` (`W = 2, numCtas = 2, blockN = 2, nElems = 4`, inputs `(1, 3)` → `result = 4`, DDP mean `2`, `mcast_buf` preserved).
  - `twoShot_concrete_witness` (`W = 2, numCtas = 2, blockN = 1, nElems = 4`, inputs `(1, 3)` → all replicas `mcast_buf = 4`, DDP mean `2`).

## 4. Proved Negative Controls & Model Counterexamples ([Negatives.lean](Negatives.lean), [Check.lean](Check.lean))

1. **Non-divisible `N % W ≠ 0` dropped tail (`two_shot` & `two_shot_tma_copy`):**
   - `twoShot_nondiv_rank_dropped_tail` (parametric): when `N % W ≠ 0` and `blockN ∣ (N / W)`, every accessed index is `< W * (N / W) < N`, silently dropping tail elements `[W * (N / W), N)`.
   - `twoShot_nondiv_rank_dropped_tail_run` / `twoShot_dropped_tail_witness`: on unmodified `twoShotLaunch` at `W = 2, N = 5, blockN = 2, numCtas = 1`, `twoShotLaunch` completes yet leaves `mcastAddr 0 4` unchanged (`1 ≠ 4`), proving `¬ ImplementsAll`.
2. **Non-divisible `(N / W) % blockN ≠ 0` cross-rank shard overlap, W1 `DataRace`, and OOB (`two_shot` & `two_shot_tma_copy`):**
   - `twoShot_nondiv_block_overlap_and_oob` (parametric): when `W ≥ 2`, `0 < N / W`, and `(N / W) % blockN ≠ 0`, rank 0's last CTA writes into rank 1's shard start (`N / W`), and rank `W - 1`'s last CTA writes at `≥ W * (N / W)` (`≥ N` when `W ∣ N`).
   - `twoShot_nondiv_block_dataRace` / `twoShot_overlap_race_witness`: on unmodified `twoShotLaunch` at `W = 2, N = 6, blockN = 2, numCtas = 2`, rank 0 CTA 1 (`multimem_st`) and rank 1 CTA 0 (`multimem_ld_reduce`) race on `mcastAddr 0 3` (`DataRace`, `¬ DRF`), and rank 1 CTA 1 accesses OOB index `6 ≥ 6`.
   - `oneShot_nondiv_block_oob` (parametric): in `one_shot`, `N % blockN ≠ 0` makes the last CTA access `≥ N`.
3. **Missing post-launch / pre-launch host barrier & GPU-scope sync (`multimem_st`, `multimem_ld_reduce`):**
   - `multimemSt_noBarrier_dataRace_and_stale`: omitting the post-launch barrier between rank 0's `multimem_st` and rank 1's peer read yields a completed run with `DataRace` (`¬ DRF`) and stale read `0 ≠ 4`.
   - `multimemSt_gpuScope_dataRace`: weakening synchronization to `scope="gpu"` (`T.st("gpu", "release")` + `T.wait_eq("gpu", "acquire")`) yields a completed sequential run with a cross-rank `DataRace` (`¬ DRF`) because `.gpu` scope creates no cross-rank `SyncEdge` (`multimemSt_s6_gpu_crossRank_no_syncEdge`).
   - `multimemLdReduce_noPreBarrier_dataRace`: omitting the pre-launch host barrier between rank 0's local input write and rank 1's `multimem_ld_reduce` yields a completed run with a cross-rank W1 `DataRace` (`¬ DRF`).
   - All three are bundled in the closed zero-binder witness `multimem_barrier_negatives_witness`.

## 5. TileScale Cursor Pilot for `one_shot` (`#2595` sub-step 2.7, [CursorPilot.lean](CursorPilot.lean), `DL-98`)

[CursorPilot.lean](CursorPilot.lean) implements sub-step 2.7 of `#2595` directly on the verbatim `oneShotProgram` quotation in [Kernels.lean](Kernels.lean) (without modifying [Kernels.lean](Kernels.lean), [Correct.lean](Correct.lean), or any file under `VeriTile/`):

- **Reference specialization, `ScaleArgs`, and `#2736` `CursorMeta` instantiation (symbolic over `OneShotPilotValid G threads`):**
  - `boundOneShot_oneShotProgram` specializes verbatim `oneShotProgram` via `Program.bind` (`N := G.nElems`, `block_N := G.blockN`, `threads := threads`).
  - `pilotScaleArgs_oneShotProgram` lowers the specialized program through `ScaleArgs.ofSpecializedKernel` (with `bindStorage plainName` storage normalization; see `DL-98`) and proves `ScaleArgs.Valid`.
  - `oneShotCursor0_split`, `oneShotCursor0_after`, `oneShotCursor0_segment_eq_idle`, and `oneShotCursor0_next` prove that the verbatim 3-statement `one_shot` body is flat (no nested communication sites — it does not hit `#2596`/`DL-89`): `acc = T.alloc_fragment((block_N,), T.bfloat16)` forms the local prefix (`segment = idleSegment (ctaAgent r bx)` with `FootprintSound`), `T.multimem_ld_reduce` is the cut site, and `T.copy(acc, result[...])` is the local tail (`Ops.copyAdmits = true`, proved symbolically in `oneShot_copyAdmits_from_ast`).
  - `oneShotCursor0_meta_frame`, `oneShotCursor0_meta_workRuns`, `oneShotCursor0_meta_validWork`, and `oneShotCursor0_prefix_meta_readFree` instantiate all four `#2736` `CursorMeta` metatheorems (`next_frame`, `next_workRuns`, `next_validWork`, `next_readFree`) on `oneShotProgram`.
- **Machine-checked step-2.5 `Cursor.resolveCut` / `Cursor.program` refusal (`DL-98`):**
  - `oneShot_cursorProgram_refused` proves symbolically that step-2.5 `Cursor.resolveCut` returns `.error "unsupported communication site"` on `oneShotProgram`'s `T.multimem_ld_reduce` cut, so `Cursor.cutAfter` returns `.error "unsupported communication site"` and `(Cursor.program ctx (fun _ => none)).segment (.ok c0)` fails closed (`run τ = none`).
- **AST-driven S4 launch generation, lockstep bisimulation, and full S4/S7 correctness transfer:**
  - `lowerOneShotCta_oneShotProgram` lowers every active CTA `(r, bx)` of verbatim `oneShotProgram` through `Program.bind` → `ScaleArgs.ofSpecializedKernel` → `Scale.Cursor.next` → `evalRegionOperand` → `Ops.copyAdmits` → `ScaleArgs.multimemArgs` → `Scale.Mem.lowerMultimem (.ldReduce .add)` to `canonicalElems G r bx`.
  - `pilotLaunch_start_eq`, `pilotLaunch_step_eq`, `pilotLaunch_fields_eq`, and `pilotLaunch_bisim_oneShotLaunch` prove exact 1-to-1 lockstep bisimulation between `oneShotPilotLaunch oneShotProgram G threads w` and `oneShotLaunch G w` (identical `mem`, `history`, `pending`, `Complete`, and `Fault` on every schedule).
  - `pilotLaunch_sound` and `pilotLaunch_correct` establish `SoundLaunch`, `NoFault`, `CanCompleteFromEveryPrefix`, `DRF`, `Safe`, `Completes`, and `ImplementsAll` (`PilotPost G init`) for every symbolic `OneShotPilotValid G threads`, `w : CellWrites`, and `init : DistState`.
- **Zero-binder witness, 4 negative controls, and trust audit:**
  - `oneShot_cursorPilot_concrete_witness` instantiates the full pipeline at `W = 2, numCtas = 2, blockN = 2, nElems = 4, threads = 32` (`(1, 3) ↦ 4`, DDP mean `2`, `mcast_buf` preserved).
  - Four machine-checked negative controls prove refusal on mutated programs: `neg_mutated_reduceOp_refused` (`reduce_op=MIN`), `neg_nonSymm_mcast_refused` (non-symmetric `result` passed to `multimem_ld_reduce`), `neg_oob_slice_refused` (shifted out-of-bounds slice `[4:6]` in `N = 4`), and `neg_nested_comm_site_refused` (`T.multimem_ld_reduce` nested inside `if bx == 0:`, hitting the `#2596`/`DL-89` `Cursor.localPrefix` refusal).
  - All 31 public theorems pass `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`).
