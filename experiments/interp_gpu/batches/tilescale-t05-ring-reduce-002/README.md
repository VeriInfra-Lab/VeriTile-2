# GPU Batch `tilescale-t05-ring-reduce-002` (Refs #2587, K10)

Protocol-1 distributed GPU batch for the project-authored TileScale port of Tutorial 05 K10 (`bench/tilelang/tutorials/T05/k10_ring_reduce.py`), mirroring repaired Triton-distributed `kernel_ring_reduce` (`bench/dist/tutorials/T05/05-intra-node-reduce-scatter-fixed.py`). Pinned TileScale `71e71457d40ed6e6a2dad297936bfdbff21d104b` has no Tutorial 05 ring-reduce tutorial.

## Why `-002` supersedes `tilescale-t05-ring-reduce-001` (`#2814`)

`tilescale-t05-ring-reduce-001` ended before the kernel launch (`"supersedes": "tilescale-t05-ring-reduce-001"`). In all 3 tests rank 0 raised `RuntimeError: NCCL Error 1: unhandled cuda error` in `dist.all_to_all_single` (the host scatter in `harness.py`), and rank 1 then failed in the allocator `close()`. The selected pair had a foreign process on each GPU, leaving 1.25 GiB (GPU 0) and 2.6 GiB (GPU 1) free; the request asked for 1 GiB. The coordinator judged this an infrastructure failure with no verdict on the kernel.

This batch changes only the batch id, `supersedes` and `free_memory_per_gpu_gib` (1 -> 8). The kernel source, the pinned modules, the tests, inputs, outputs and predictions are the same as in `-001`. The value 8 GiB is chosen from what the batch needs: its tensors are below 1 MiB and the TileScale allocator is 16 MiB, so the per-GPU footprint is the CUDA and TileScale runtime context plus the NCCL communicator and `all_to_all` peer buffers, which is about 1 to 3 GiB. GPU 0 failed at 1.25 GiB, and 2.6 GiB is not shown to be enough, because rank 1 never got past the failed collective. 8 GiB is about three times the high end of that estimate and stays far below a shared H800 (80 GiB), so the batch still runs shared (exclusive pair: no).

`NCCL_DEBUG=INFO` is not set: the protocol passes operator settings to `gpurun` only through the environment (section 4 of the exchange protocol), and `batch.json` has no field for a run environment.

## Environment and resource requirements

- **Target:** `sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` (`71e71457d40ed6e6a2dad297936bfdbff21d104b`), `launcher: tilescale`, `repeats: 5`
- **Free memory per GPU:** `free_memory_per_gpu_gib: 8`
- **Exclusive pair:** `no` (no timing measurements, small tensors)
- **Assumptions checked:** `A8` (`p2p_native_atomic_supported` via `platform_facts.a8_link_failures` in `judge.py`)
- **Pinned runtime modules:** `modules.json` (15 TileScale `71e71457` modules verified via `importlib.import_module` + `verify_pinned_module`)

## Proved Lean theorems vs GPU batch geometry

> **Note (#3092):** PR #3092 superseded the `Common.lean` proofs listed below, migrating `K10Correct.lean` onto the shared per-agent front end (`Scale.Nested.threadLaunchAt` + `ReachWrap.wrapLaunch`) with symbolic bounded `int32` inputs, real S4 read+write footprints, `k10_soundLaunch`, and `k10_post` linked to `k10_ringAccum_eq_sum` (see `bench/tilelang/tutorials/T05/REPORT.md`).

The AST-derived S4 proofs live in `bench/tilelang/tutorials/T05/K10Correct.lean` (built on the verbatim quotation in `bench/tilelang/tutorials/T05/References/K10RingReduce.lean`):

- **Standalone arithmetic lemmas (not linked to the AST/quotation):** `k10_ringShard_bijective`, `k10_ringAccum_eq_sum` (about the Lean function `k10RingAccum` for arbitrary `num_splits >= 1`; they do not cover the lowered port).
- **AST-derived S4 theorems (one fixed 36-value input, loads folded at lowering):** `k10Spec_valid`, `k10_body_eq`, `k10_launch_eq`, `k10_drf`, `k10_no_fault`, `k10_post`, `k10_implementsAll_completes`, `k10_concrete_witness`. `K10Pre` fixes every `c_buf` cell to one concrete 36-value vector, and `Common.lean` evaluates `c_buf`/`out_buf` reads at lowering time against `init`, so the S4 launch holds only plain stores of constants with **no load events** (`k10_drf` says nothing about reads).
- **Single-change AST negative controls:** `k10_neg_dropped_iter`, `k10_neg_wrong_ring_index`, `k10_neg_tile_collision_race`.

**Geometry boundary:** **This GPU batch does NOT run the proved Lean instance.** `K10Correct.lean` proves a reduced 3-rank `int32` instance (`NUM_SPLITS=3, M_PER_RANK=2, N=2, BLOCK_M=1, BLOCK_N=2, THREADS=2, BEGIN_OFFSET=0`, 12 thread actors, exact integer arithmetic). This GPU batch runs 2-rank `bfloat16` geometries (`M_PER_RANK=256/64, N=64, BLOCK_M=16, BLOCK_N=64, THREADS=128`) on two H800 GPUs.


## Port deviations from Triton-distributed T05 (`kernel_ring_reduce`)

- (a) Persistent grid-stride loop and `num_sms`-capped second launch branch become one tile per CTA.
- (b) `tl.cdiv` tile counts with descriptor boundary handling become floor division (`M_PER_RANK % BLOCK_M == 0` and `N % BLOCK_N == 0` required; tail tiles are silently dropped otherwise).
- (c) Register-tile accumulator with a single store becomes an in-place read-modify-write on global `out_buf` (`NUM_SPLITS` stores per element).
- (d) Runtime `begin_idx` is recomputed as `(T.get_rank() + BEGIN_OFFSET) % NUM_SPLITS` (matches T05's `local_rank` only on a single node with `BEGIN_OFFSET = 0`).
- (e) TMA descriptor tile loads become per-thread scalar accesses.
- (f) Default block shape is `16x64` instead of `256x64` or `256x128`.

## Test cases and negative control

1. **`k10_ring_reduce/exact_aligned`** (positive, exact 0 ULP):
   - Uses the exact byte-identical input tensor `x` (`int8 [2, 512, 64]`, seed 5001, SHA-256 `0dc2a0be47182757459fb964961f76e483d68142f7d5438d1952b7c5e309fb6c`, cast to `bf16`) and output spec `reduced` (`bf16 [256, 64]`, sentinel `0x7fcd`) as `dist-tutorials-002` `t05/exact_aligned` (#1863).
   - Host scatters `x[rank]` via `dist.all_to_all_single`, synchronizes, and runs unmodified `kernel_ring_reduce` with `NUM_SPLITS=2`.
   - Predicted outcome: `pass` bit-for-bit (`0 ULP`) against pure-Python reference and `agree` bit-for-bit (`0 ULP`) against `dist-tutorials-002` `t05/exact_aligned`.
2. **`k10_ring_reduce/bf16_normal`** (positive, BF16 ULP `<= 2`):
   - Normal `bf16` input (`[2, 128, 64]`, seed 5102, scaled by `0.25`, `M_per_rank=64, N=64, NUM_SPLITS=2`).
   - Predicted outcome: `pass` (expected bit-identical, gated at `<= 2` BF16 ULP).
3. **`k10_ring_reduce/negative_single_split`** (deterministic negative control):
   - Launch-parameter change (`NUM_SPLITS=1` on `scatter_buf[:256, :]`) on the **unmodified** `kernel_ring_reduce` source (NOT the Lean AST source mutants in `K10Correct.lean`).
   - Drops rank 1's shard deterministically; predicted outcome: `expected_mismatch` on 5/5 repeats (matches the single-split reference and disagrees with both the 2-rank reference and `dist-tutorials-002` `t05/exact_aligned`).

## Rule 10.6 cross-front-end comparison

Pass `--triton-bundle <path/to/results/dist-tutorials-002> --triton-request-commit <40-hex>` to `judge.py` to compare `k10_ring_reduce/exact_aligned` (`agree`, `0 ULP`) and `k10_ring_reduce/negative_single_split` (`expected_mismatch`) directly against `dist-tutorials-002` `t05/exact_aligned` without re-running Triton-distributed.

## Regenerating and verifying `batch.json`

```bash
python3 -B experiments/interp_gpu/batches/tilescale-t05-ring-reduce-002/harness.py --write --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t05-ring-reduce-002 -p 'test_*.py'
```
