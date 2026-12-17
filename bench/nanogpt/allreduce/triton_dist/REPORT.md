# DDP gradient allreduce, Triton-distributed (K-N.23)

Ticket [#220](https://github.com/VeriInfra-Lab/VeriTile-2/issues/220). Pinned source: `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a`, [`python/triton_dist/kernels/nvidia/allreduce.py`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/allreduce.py) (1209 lines; SHA-256 `8e1c869d83acdbcdbd2ed75bbe091105e9e955a9dd8271e87789eae614c45b56`), copied unmodified in [allreduce.py](allreduce.py) below a three-line attribution header. `AR:n` is line `n` of the pin; `RS:n` is line `n` of the pinned [`reduce_scatter.py`](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/reduce_scatter.py).

**State.** Value contract ([Contract.lean](Contract.lean)), Q1(a) repaired source ([allreduce_repaired.py](allreduce_repaired.py)), Route B CTA-level S4 distributed-judgment proofs ([Proofs/Launch.lean](Proofs/Launch.lean), [Proofs/Invariant.lean](Proofs/Invariant.lean), [Proofs/Step.lean](Proofs/Step.lean), [Proofs/Correct.lean](Proofs/Correct.lean), [Correct.lean](Correct.lean)), operational negative examples ([Proofs/Negatives.lean](Proofs/Negatives.lean)), and machine-checked witnesses for counted findings 1, 2, and 4 (owner list 45 item 18, option (a); not auto-selected on two H800s) and uncounted candidate finding 3 ([Proofs/Findings.lean](Proofs/Findings.lean)) alongside the two Q2(b) auto-selected methods on two H800 PCIe GPUs (`OneShot` and `OneShot_TMA`). All theorems are `#axiomsClean` with `#print_trust_assumptions: none`. Multimem kernels remain blocked on [#65](https://github.com/VeriInfra-Lab/VeriTile-2/issues/65); TileScale ([#221](https://github.com/VeriInfra-Lab/VeriTile-2/issues/221)) is separate.

## Owner decisions (list 31 item 5)

- **Q1(a) — Repaired source variant; unmodified original is a refused source `(I)`.** The fork front end refuses the verbatim `allreduce_one_shot_push_intra_node_kernel` (`AR:373`) and `allreduce_one_shot_tma_push_intra_node_kernel` (`AR:430`) under A14 condition 1 because the block-level `putmem_signal(_nbi)_block` loop precedes the thread-guarded `if thread_idx < world_size: signal_wait_until(...)` without a separating `__syncthreads()`. Under Q1(a), A14 condition 1 is **not** relaxed: [allreduce_repaired.py](allreduce_repaired.py) adds exactly one `__syncthreads()` immediately before `if thread_idx < world_size:` in each of those two kernels (`AR:373` and `AR:430`), while [allreduce.py](allreduce.py) remains unmodified and pinned and is recorded as a refused source with no defect found `(I)` (as for K6 bm (B)).
- **Q2(b) — Two-H800 PCIe auto-selected scope.** `get_auto_allreduce_method(nbytes)` (`AR:1102-1127`) checks `is_nvshmem_multimem_supported()` first, then `has_tma()`. On the project's two H800 PCIe GPUs (Hopper `sm_90`, NVLink pairs, no third-generation NVSwitch; [MultimemSources.md](../../../../documents/dist/MultimemSources.md) NV-PTR requires Hopper+ and third-generation NVSwitch/NVLink4), `is_nvshmem_multimem_supported()` is `False` and `has_tma()` is `True`. Auto-selection therefore dispatches exclusively to:
  1. **`OneShot_TMA`** (`allreduce_one_shot_tma_push_intra_node_kernel`, `AR:388-444`) for `nbytes < 16 KiB` (`putmem_signal_nbi_block` + `kernel_ring_reduce_tma`, 2D block tiling);
  2. **`OneShot`** (`allreduce_one_shot_push_intra_node_kernel`, `AR:333-384`) for `nbytes >= 16 KiB` (`putmem_signal_block` + `kernel_ring_reduce_non_tma`, 1D block tiling).

## Target and value contract

nanoGPT wraps the model in `DDP`, which averages gradients over ranks ([KernelMap part 10](../../../../documents/nanogpt/KernelMap.md#10-ddp-gradient-allreduce)). `all_reduce` (`AR:1130-1209`) returns the **sum**; the division by the world size is not in this file. [Contract.lean](Contract.lean) transcribes the reduction order of `kernel_ring_reduce_non_tma` (`RS:639-662`) — and [check_sources.py](check_sources.py) checks that `kernel_ring_reduce_tma` (`RS:585-636`) uses the identical ring step `(i + begin_idx + 1) % NUM_SPLITS` over `range(1, NUM_SPLITS)` starting from `(begin_idx + 1) % NUM_SPLITS` — as a signed S7.3 `ReduceOrder` and proves:

- `ringOrder_leaves`: rank `r` of `n` adds segments `(i + r + 1) % n` for `i = 0, …, n − 1`, starting from segment `(r + 1) % n` without a leading zero (`RS:651-659`, `RS:609-630`);
- `ringOrder_covers`: that order visits every rank exactly once;
- `ring_allReduce_eq_sum`: with that order on every rank and element, the S7.3 `allReduce` is the sum over ranks;
- `ddpMean_eq`: the DDP target `ddpMean` (the sum divided by `n`) is `(∑ q, x q i) / n`.

All four are `#axiomsClean`; `#print_trust_assumptions` prints `none`. `Example.shortRing_wrong` shows that a ring stopping one step early (`range(1, NUM_SPLITS - 1)`) omits the rank's own segment and gives a different sum on two ranks. The statements are over real numbers: no floating-point claim, and none about order-dependent BF16 or FP16 rounding of `accum += data`.

## Kernels, Q2(b) scope, and reasons for excluded methods

All seven kernels in `allreduce.py` are intra-node; inputs larger than the workspace are cut into chunks, one launch per chunk (`AR:1192-1207`).

| Method | Host wrapper | Kernel | Q2(b) status | Reason / disposition |
| --- | --- | --- | --- | --- |
| `OneShot` | `AR:686-731` | `allreduce_one_shot_push_intra_node_kernel` `AR:333-384` | **Proved (Q1(a) repaired, Route B)** | Auto-selected on two H800 PCIe GPUs for `nbytes >= 16 KiB` (`nbi = false`, 1D tiling). Original refused under A14 condition 1 (no defect found `(I)`). |
| `OneShot_TMA` | `AR:798-845` | `allreduce_one_shot_tma_push_intra_node_kernel` `AR:388-444` | **Proved (Q1(a) repaired, Route B)** | Auto-selected on two H800 PCIe GPUs for `nbytes < 16 KiB` (`nbi = true`, 2D tiling). Original refused under A14 condition 1 (no defect found `(I)`). |
| `OneShot_Multimem` | `AR:848-892` | `allreduce_one_shot_multimem_intra_node_kernel` `AR:603-657` | **Excluded (Q2(b)) & blocked on #65** | Requires `is_nvshmem_multimem_supported() == True` (NVSwitch/NVLS, absent on two H800 PCIe GPUs); also blocked on S6.6 multimem pattern ([#65](https://github.com/VeriInfra-Lab/VeriTile-2/issues/65)). Finding 1 witnessed in `Proofs/Findings.lean`. |
| `TwoShot_Multimem` | `AR:969-1028` | `allreduce_two_shot_multimem_intra_node_kernel` `AR:661-683` | **Excluded (Q2(b)) & blocked on #65** | Requires `is_nvshmem_multimem_supported() == True` (NVSwitch/NVLS, absent on two H800 PCIe GPUs); also blocked on [#65](https://github.com/VeriInfra-Lab/VeriTile-2/issues/65). |
| `TwoShot_Multimem_ST` | `AR:1031-1099` | `allreduce_two_shot_multimem_st_intra_node_kernel` `AR:529-598` | **Excluded (Q2(b)), deprecated & blocked on #65** | Never selected by `get_auto_allreduce_method`, explicitly deprecated in source (`AR:1041`, `AR:1065`), and requires multimem ([#65](https://github.com/VeriInfra-Lab/VeriTile-2/issues/65)). Finding 3 witnessed in `Proofs/Findings.lean`. |
| `TwoShot` | `AR:734-795` | `allreduce_two_shot_push_intra_node_kernel` `AR:448-525` | **Excluded (Q2(b))** | Never selected by `get_auto_allreduce_method` (`AR:1102-1127`); only reachable by explicit manual `method=AllReduceMethod.TwoShot`. Finding 2 witnessed in `Proofs/Findings.lean`. |
| `DoubleTree` | `AR:895-966` | `allreduce_double_tree_intra_node_kernel` `AR:216-330` | **Excluded (Q2(b)), prototype** | Never selected by `get_auto_allreduce_method` (`AR:1102-1127`); explicitly marked prototype in source (`AR:917`). Finding 4 witnessed in `Proofs/Findings.lean`. |

## Synchronization inventory and source checks

[check_sources.py](check_sources.py) checks:
- the unmodified SHA-256 and line count of [allreduce.py](allreduce.py);
- that [allreduce_repaired.py](allreduce_repaired.py) differs from [allreduce.py](allreduce.py) solely by the attribution header and the two Q1(a) `__syncthreads()` insertions right before `if thread_idx < world_size:` in `OneShot` and `OneShot_TMA`;
- the seven JIT roots, 68 synchronization call sites, and dispatch table (`AR:1102-1127`);
- that `OneShot` calls `kernel_ring_reduce_non_tma` (`begin_idx = rank`) and `OneShot_TMA` calls `kernel_ring_reduce_tma` (`begin_idx = rank`), and that both helpers in [reduce_scatter_final.py](../../../dist/tutorials/T06/reduce_scatter_final.py) use the ring order transcribed in [Contract.lean](Contract.lean);
- `--self-test` applies six mutations (pin hash, `allreduce_repaired.py` diff, `begin_idx`, non-TMA ring step, non-TMA ring bound, TMA ring step) and confirms every mutation is rejected.

| Kernel | Sites (line, call) |
| --- | --- |
| one-shot push | 357 `barrier_all_block` (CTA 0, after zeroing `world_size` signal words); 359 `barrier_on_this_grid`; 363 `putmem_signal_block` SET 1 on `signal[rank]` of each peer; *(Q1(a) repair adds `__syncthreads` here)*; 374 `signal_wait_until` EQ 1 by threads `< world_size`; 375 `__syncthreads`; 377 ring reduce |
| one-shot TMA | 415, 416, 420 (`_nbi`), *(Q1(a) repair adds `__syncthreads` here)*, 431, 432 as one-shot push; 435 `kernel_ring_reduce_tma` |
| two-shot push | 472 `barrier_all_block` (CTA 0, after zeroing `2 * world_size` words); 473 grid barrier; 478 put of chunk `peer`; 489 wait on all `world_size` first-shot signals; 490; 491 `fence`; 494 ring reduce into the own chunk of `symm_out`; 502 grid barrier; 508 put of the reduced own chunk; 519 wait on the `world_size − 1` peer signals; 520; 521 `fence`; 525 `copy_continuous_kernel` |
| two-shot multimem st | 555, 556; 561 put; 572 wait; 574; 587 `__syncthreads` per tile; 590 `remote_mc_ptr`; 593, 594 `multimem_st_b64`; 596 grid barrier; 598 `barrier_all_block` |
| one-shot multimem | 634 or 636 intra-node barrier (CTA 0, by `HAS_ATOMIC_CAS`); 639 grid barrier when `num_pid != 1`; 641 `remote_mc_ptr`; 646 `multimem_ld_reduce_v4`; 651 grid barrier; 655 `signal_op` SET `phase`; 656 wait EQ `phase`; 657 |
| two-shot multimem | 667 `remote_mc_ptr`; 671 `barrier_all_block`; 672 grid barrier; 677 `multimem_ld_reduce_v4`; 678, 679 `multimem_st_b64`; 681 grid barrier; 683 `barrier_all_block` |
| double tree | 248, 253, 258 `remote_ptr`; 267, 272 waits on children; 269, 274; 295, 297 `signal_op` to parent; 303 wait on parent; 305; 322, 324, 327, 329 `signal_op` to children |

## Route B distributed-judgment proofs (`OneShot` and `OneShot_TMA`)

`Proofs/Launch.lean` defines a single parametric Route B (per-cell) CTA-level launch `launch G nbi w` covering arbitrary rank count `W > 0`, arbitrary CTA count `numCtas > 0`, arbitrary element count `nElems > 0`, arbitrary total element ownership map `ownerCta : Fin nElems → Fin numCtas`, both `nbi = false` (`OneShot`, 1D block tiling `Geom.oneShot1D`) and `nbi = true` (`OneShot_TMA`, 2D block tiling `Geom.oneShotTMA2D`), and any signed `CellWrites`:

1. CTA 0 on each rank `r` zeros `symmSigAddr G r src` for all `src : Fin W`, then executes `barrier_all_block` (`barAllCounter`, `.shmem .release`/`.acquire`, roster of all rank CTA 0s).
2. All CTAs on rank `r` synchronize via `barrier_on_this_grid` (`gridBarCounter r`, `.atomic .gpu .release`/`.acquire`).
3. Each CTA `pid` initiates `putTransfer G nbi r peer` (`.set 1` `.shmem .release` on `symmSigAddr G peer r`) for its assigned strided peers `peer % numCtas == pid` (`AR:360`, `AR:418`).
4. Each CTA executes the Q1(a) pre-wait `__syncthreads()` (`preWaitPhaseCounter G r pid`), waits `signal_wait_until(..., EQ, 1)` on every `symmSigAddr G r src` (`src : Fin W`), and executes the post-wait `__syncthreads()` (`postWaitPhaseCounter G r pid`).
5. Each CTA runs `reduceSeg G r pid`, evaluating `ringOrder G.W r` over `symmBufAddr G r src e` into `outputAddr G r e` for every element `e` with `G.ownerCta e = pid`.

### Proved theorems (`Proofs/Correct.lean`, re-exported in `Correct.lean`, client in `tests/lean/dist/NanoGPTAllReduceTritonDist.lean`)

Every headline theorem below is `#axiomsClean` with `#print_trust_assumptions: none`, uses **zero `CountingEdge`s** and **zero `.atomic .sys` transfers** (all `HB` chains use only PO, `RoundEdge`, delivery, and `SyncEdge.hb_of_readsFrom`), and carries zero `open private`:

- `Proofs.soundLaunch`: `SoundLaunch (launch G nbi w)` (all 7 fields, including `RosterDiscipline` on every reachable trace).
- `Proofs.noFault`: no reachable configuration satisfies `Fault` (including all four `PendingFault` cases).
- `Proofs.canComplete`: `CanCompleteFromEveryPrefix (launch G nbi w) init` (proved via `canComplete_of_bounded` using a strictly decreasing ghost budget and ruling out incomplete terminal states).
- `Proofs.drf`: `DRF (launch G nbi w) init` across every reachable finite prefix and interleaving.
- `Proofs.safe` and `Proofs.completes`: `Safe` and `Completes`.
- `Proofs.implementsAll`: `ImplementsAll (launch G nbi w) init (OutputSumSpec G init)`, proving that in every completed schedule, for every rank `r` and element `e`, `outputAddr G r e` equals `MemCell.real (allReduce (fun q _ => ringOrder G.W q) (inputTensor G init) r e) = MemCell.real (∑ q, inputTensor G init q e)` (via `ring_allReduce_eq_sum`), and dividing by `G.W` yields `ddpMean` (via `ddpMean_eq`).
- `Proofs.oneShot_repaired_implementsAll` & `Proofs.oneShotTMA_repaired_implementsAll`: specialized headline theorems for `Geom.oneShot1D W numCtas nElems blockSize` (`nbi = false`) and `Geom.oneShotTMA2D W numCtas M N blockM blockN` (`nbi = true`).
- `Proofs.oneShot_twoH800_witness` & `Proofs.oneShotTMA_twoH800_witness`: concrete non-vacuous multi-CTA 2-H800 witnesses (`Geom.oneShot1D 2 2 4 2` with `W = 2, numCtas = 2, nElems = 4, blockSize = 2`, and `Geom.oneShotTMA2D 2 2 2 2 1 2` with `W = 2, numCtas = 2, M = 2, N = 2, blockM = 1, blockN = 2`), machine-checking `G.nElems = 4` and element-to-CTA ownership `[0, 0, 1, 1]` (so both CTA 0 and CTA 1 own output elements) with inputs `(1, 3)` producing sum `4` and DDP mean `2` on every output cell of both ranks.

### Operational negative examples (`Proofs/Negatives.lean`)

In addition to `Example.shortRing_wrong` in `Contract.lean`:

- **Dropped `signal_wait_until` (`noWaitLaunch`):** `noWait_race_and_wrong_output`, `noWait_not_drf`, `noWait_not_implementsAll` exhibit a concrete 2-rank completing run where rank 0 reduces `symmBufAddr 0 1 0` before rank 1's put delivers, creating a `DataRace` and writing the wrong output `1 ≠ 3` on inputs `(1, 2)`.
- **Dropped `barrier_all_block` (`noBarAllLaunch`):** `noBarAll_dataRace`, `noBarAll_not_drf` exhibit a concrete 2-rank run where rank 0's plain `resetSigSeg` races with rank 1's `.shmem .release` put signal delivery on `symmSigAddr 0 1`.

### Model scope, readings, and limits

- **Hand-written Route B abstract model (DL-30, DL-33, DL-35):** `launch G nbi w` is a hand-written CTA-level Route B model of `allreduce_repaired.py`, not compiled from the Python AST through the front end (the front end still lacks `dtype.element_ty.primitive_bitwidth`, generic `tl.cast`, and inlined `kernel_ring_reduce_*` lowering). It models one single launch (DL-28), abstracts each CTA as a single agent (DL-31; intra-CTA thread interleavings around `__syncthreads` are not modeled), and evaluates real arithmetic (no floating-point rounding claim). At CTA granularity, the Q1(a) `__syncthreads()` is a single-agent phase barrier, so the CTA-level proof does not depend on the repair; the repair matters only for the front end's A14 refusal and is not evidence of a defect in the original kernel.
- **D2 intra-node visibility (`reach := .global`):** The kernel resets `symm_signal_ptr` in-kernel with a plain store (`AR:355`, `AR:413`) followed by `barrier_all_block()`. Under `Mode.Pairs`, the `RoundEdge` on `barrier_all_block` orders rank `dst`'s plain reset of `symmSigAddr dst src` before rank `src`'s delivery to `symmSigAddr dst src` under `reach = .global` (the D2 NVLink-only intra-node reading matching `intra_node` in the kernel name). By contrast, the post-barrier payload edge (`putTransfer` delivery → `signal_wait_until` → `reduce`) orders `symmBufAddr dst src e` in `.global dst` for observer `dst`, which holds under both `.global` and `.ownRank` (subject to D9 / DL-20, NVSHMEM 3.6.5 vs 3.8.0 wrapper visibility in [PrimitiveSources.md](../../../../documents/dist/PrimitiveSources.md#10-still-open)).
- **Chunking & DDP division:** Host workspace chunking (`AR:1192-1207`) and PyTorch DDP's division by `world_size` are outside the device kernel (connected arithmetically by `ddpMean_eq`).

## Findings 1, 2, and 4 (counted) and candidate finding 3 (all in Q2(b)-excluded methods, not auto-selected on two H800s)

All four items from the initial source inventory lie in methods excluded by Q2(b) (not auto-selected on two H800s) and are backed by machine-checked Lean theorems in [Proofs/Findings.lean](Proofs/Findings.lean) (`#axiomsClean`, `#print_trust_assumptions: none`). Per **owner list 45 item 18 (option (a))**, Findings 1, 2, and 4 are counted in [TargetLedger.md](../../../../documents/TargetLedger.md) as `model counterexample` (1b) findings with the `#1709` sentences below and the note **not auto-selected on two H800s**; Finding 3 (`TwoShot_Multimem_ST`, deprecated) remains an uncounted arithmetic candidate:

1. **`OneShot_Multimem` (`AR:603-657`, excluded by Q2(b), blocked on #65, not auto-selected on two H800s) — counted `model counterexample` (1b; W1 plain replica access, arbitrary `reach`):** In the Lean model of the pinned source (1b: hand-written model, `oneShotMMLaunch`), `oneShotMultimem_missing_preBarrier_dataRace` (`oneShotMultimem_missing_preBarrier_not_drf`) exhibits a reachable 8-step S4 run on a 2-rank × 2-CTA model that violates race freedom: CTA 0 on rank 0 enters `barrier_all` before CTA 1 copies its tile to `symm_in_ptr` (`AR:623-639` places `barrier_on_this_grid` after `barrier_all`), allowing rank 1 CTA 0 to read `symm_in` concurrently with rank 0 CTA 1's plain store (`num_pid == 1` has no multi-CTA race). The result depends on reading W1 (plain replica access; holds for both `.global` and `.ownRank`); it is not a hardware observation (DL-59). Not auto-selected on two H800s.
2. **`TwoShot` (`AR:448-525`, excluded by Q2(b), never auto-selected on two H800s) — counted `model counterexample` (1b; no registered reading, arbitrary `reach`):** `twoShot_cdiv_oob_and_overlap` proves for every `W ≥ 2` and `¬ (W ∣ n)` that `s = cdiv n W` (`AR:464`) satisfies `n < W * s` (rank `W - 1`'s `putmem_signal_block` reads past `input_ptr[0..n)`) and `n ≤ W * s - 1` (rank `W - 1`'s `symm_out` slice overlaps `symm_recv = symm_out + n`, `AR:466`), instantiated at `W = 2, n = 3` by `twoShot_w2_n3_witness` (`s = 2`, offset `3` aliases `symm_recv[0]`). In the Lean model of the pinned source (1b: hand-written model, `twoShotOverlapLaunch`), `twoShot_overlap_dataRace` (`twoShot_overlap_not_drf`) exhibits a 2-CTA S4 run that violates race freedom on that aliased cell inside `kernel_ring_reduce_non_tma` (`AR:494`). The result depends on no registered reading (holds for arbitrary `reach`); it is not a hardware observation (DL-59). Not auto-selected on two H800s.
3. **`TwoShot_Multimem_ST` (`AR:529-598`, excluded by Q2(b), deprecated `AR:1041,1065`, blocked on #65, not auto-selected on two H800s) — uncounted arithmetic candidate:** `twoShotMultimemSt_dropped_tiles` proves for every `W ≥ 2` and `¬ (W ∣ totalTiles)` that `tiles_per_rank = totalTiles // W` (`AR:545`) satisfies `W * tiles_per_rank < totalTiles` and leaves tile `totalTiles - 1` visited by no rank (`twoShotMultimemSt_w2_t3_witness` for `W = 2, totalTiles = 3`). Not counted in `Findings`.
4. **`DoubleTree` (`AR:216-330`, excluded by Q2(b), prototype `AR:917`, never auto-selected on two H800s) — counted `model counterexample` (1b; D9, E-NV10, `reach = .ownRank`):** `doubleTree_ownRank_no_syncEdge` (from `SyncEdge.shmem_ownRank`) proves that under `reach = .ownRank`, a child's `signal_op` (`.shmem .release`) to a parent's `signal_wait_until` (`.shmem .acquire`) provides no `SyncEdge` for the child's remote buffer (`.global child`) pulled via `remote_ptr` (`AR:287,289`). In the Lean model of the pinned source (1b: hand-written model, `doubleTreeOwnRankLaunch`), `doubleTree_ownRank_dataRace` (`doubleTree_ownRank_not_drf`) exhibits a 5-step S4 run that violates race freedom at `reach = .ownRank`. The result depends on the `.ownRank` visibility reading (D9, E-NV10, undocumented reliance on remote-memory visibility without `fence`/`quiet`, [PrimitiveSources.md](../../../../documents/dist/PrimitiveSources.md)); it is not a hardware observation (DL-59). Not auto-selected on two H800s.

## Front-end status

A probe of the verbatim one-shot push body with the fork front end (on `main` at `97d72bffc`; not part of the gate) stopped at, in order: `tl.constexpr(input_ptr.dtype.element_ty.primitive_bitwidth) // 8` (`AR:349`); `tl.cast(symm_buffer_ptr, input_ptr.dtype)` (`AR:351`; the opt-in PayloadForms cast accepts only `tl.float8e4nv`); and, with those two specialized away, the guarded wait `if thread_idx < world_size:` (`AR:373`), refused under A14 condition 1 ("implicit region requires a separating `__syncthreads` after CTA work") because the block put precedes it without a barrier. The Q1(a) repair in [allreduce_repaired.py](allreduce_repaired.py) resolves that barrier check; full front-end lowering of the helper calls and `tl.cast` remains outside the current Route B model. The multimem kernels remain blocked on [#65](https://github.com/VeriInfra-Lab/VeriTile-2/issues/65).

## Reproduction

```bash
python3 -B bench/nanogpt/allreduce/triton_dist/check_sources.py --self-test
lake build NanoGPTAllReduceTritonDist tests.lean.dist.NanoGPTAllReduceTritonDist
```
