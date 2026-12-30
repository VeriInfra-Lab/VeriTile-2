# Candidate GPU Litmus Prep: TileScale P2P Tail CTA (`M = block_M + 1`)

> **Status: CANDIDATE (prep only — `#1709`, `#2596`, `#3162`).**
> No GPU run has been performed and no `gpu:request` issue has been opened.
> The owner decides whether to authorize a GPU run.
>
> Under the `#1709` finding-classification vocabulary (`model counterexample`, `undocumented reliance`, `observed failure`, `source-read defect`), everything in this directory is a **candidate** litmus for a model-side candidate hypothesis (`#3162`). It is **not** an observed failure on hardware and stays outside the counted ledger findings.

## Purpose and pinned upstream source

This directory prepares a self-contained litmus kernel and host-side guard check for the pinned TileScale P2P block-get kernel `_kernel_get_block` when the 1D tensor extent `M` is not divisible by `block_M` (`M = block_M + 1`):

- **Pinned upstream source**: [`testing/python/distributed/primitives/comm/test_put_get.py:35-49`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/testing/python/distributed/primitives/comm/test_put_get.py#L35-L49) at `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, vendored unmodified at [`../test_put_get.py`](../test_put_get.py) (SHA-256 `b733e63bde186e150f4fb8db2407a07a640ffcae28b71d8b19ddb2c38bef73a6`; see [`../REPORT.md`](../REPORT.md) and [`../References/P2PGetBlock.lean`](../References/P2PGetBlock.lean)).
- **Kernel structure**: `_kernel_get_block(M, num_rank, block_M, threads)` declares 1D tensors `dst: T.Tensor((M), "float32")` and `src: T.Tensor((M), "float32")`, launches a 1D grid `with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx):`, and invokes `T.get_block(src=T.address_of(src[bx * block_M]), dst=T.address_of(dst[bx * block_M]), size=block_M, src_pe=rank[0] ^ 1)` followed by `T.fence_sys()`.
- **Upstream test gap**: `test_put_get.py:25-27` only exercises divisible `_M = 65536, _BLOCK_M = 4096, _THREADS = 128` (`M % block_M == 0`).
- **Pinned lowering chain modeled by `#3162`**:
  1. `tilelang/language/distributed/comm.py:62-66` (`get_block`) lowers `T.get_block` to `tl.tileop.get` with `size=block_M`.
  2. `src/op/remote_copy.cc:180-206` (`GetOpNode::Lower`) requires a compile-time constant copy size (`RequireConstantCopySize`) and emits `call_extern("tl::cp_block<block_M>", ...)` without clamping `block_M` to `min(block_M, M - bx * block_M)`.
  3. `src/tl_templates/cuda/distributed/copy.h:75-159` (`cp_block<N>` / `threadgroup_cp<N>`) copies `N = block_M` `float32` elements in 16-byte (`int4`, 4-`float32`) chunks striped across threads without receiving `M`.
  4. `src/transform/legalize_safe_memory_access.cc:165-228, 496-499, 613-621` (`LegalizeSafeMemoryAccess`) collects a start-index predicate `bx * block_M < M` from the `BufferLoad` arguments `src[bx * block_M]` and `dst[bx * block_M]`, which evaluates to `true` on every launched CTA `bx < ceildiv(M, block_M)` including the tail CTA `bx = 1`.

## Expected outcome under the `#3162` candidate model

This litmus pairs two sibling `#2596` analyses of non-divisible `M`:

- **PR `#3155`** (`bench/tilelang/p2p/NonDivisibleM.lean`, commit `78824c5ea`): characterizes the fail-closed model coverage gap (`ceildiv_blockM_plus_one`, `nonDiv_tail_getBlock_refused` refusing tail CTA `bx = M / block_M` with `"slice outside region"`).
- **PR `#3162`** (`bench/tilelang/p2p/TailCtaCandidate.lean`, commit `fd7c44de5`): models the pinned TileScale unclipped `tl::cp_block<block_M>` tail CTA (`pinGrid`, `backingExtent`, `startIndexGuard`, `pin_tail_cta_touches_oob_indices`, `pin_tail_cta_thread_touches_oob`, `pin_tail_launch_emits_oob_events`, `pin_tail_launch_s4_run_overwrites_dst_M`, `pin_launch_no_oob_iff_mod_eq_zero`).

For `M = block_M + 1` (with `block_M >= 2`, `num_ranks = 2`, partner `rank ^ 1`):

1. **Grid**: `pinGrid (block_M + 1) block_M = T.ceildiv(block_M + 1, block_M) = 2` CTAs (`bx = 0` and tail `bx = 1`).
2. **CTA 0 (`bx = 0`)**: base `0 < M`, copies valid interior slice `[0, block_M)` from `peer.src[0 : block_M]` into `dst[0 : block_M]`.
3. **Tail CTA 1 (`bx = 1`)**: base `block_M < block_M + 1 = M`, so `startIndexGuard` evaluates to `true`.
   - It copies the single valid tail element `dst[block_M] <- peer.src[block_M]`.
   - **Under the `#3162` unclipped candidate model**, it also executes the remaining `block_M - 1` elements of `tl::cp_block<block_M>`, reading `peer.src[block_M + 1 .. 2 * block_M - 1]` and **overwriting all `block_M - 1` guard words `dst[block_M + 1 .. 2 * block_M - 1]`** (first out-of-bounds index `M = block_M + 1`, last out-of-bounds index `2 * block_M - 1`).
   - No index `>= 2 * block_M` (`backingExtent`) is touched, so far canary words `[2 * block_M, backing_len)` remain untouched.

### Concrete `#3162` probe geometries

| Geometry | `M` | `block_M` | `threads` | `pinGrid` | `backingExtent` | Predicted guard writes `[M, backingExtent)` | `#3162` / upstream anchor |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Minimal candidate probe | `5` | `4` | `1` | `2` | `8` | `3` elements (`[5..7]`, thread `0`) | `probe_candidate_block4_M5` |
| Default candidate probe | `129` | `128` | `32` or `128` | `2` | `256` | `127` elements (`[129..255]`, thread `0` owns `129`, thread `31` owns `255`) | `probe_candidate_block128_M129` |
| Upstream `_BLOCK_M` probe | `4097` | `4096` | `128` | `2` | `8192` | `4095` elements (`[4097..8191]`, thread `0` owns `4097`, thread `127` owns `8191`) | Upstream `_BLOCK_M = 4096`, `_THREADS = 128` |
| Divisible control | `8` | `4` | `1` | `2` | `8` | `0` elements (`[]`) | `probe_candidate_divisible_block4_M8` |

## Destination and source buffer layout with guard words

Both `dst_backing` and `src_backing` are allocated on the TileScale symmetric heap (`tilelang.tensor((backing_len,), torch.float32, allocator=allocator)`) with `backing_len = backingExtent + extra_guard` (`2 * block_M + 16` by default for `M = block_M + 1`). The kernel receives zero-offset contiguous 1D views `dst_view = dst_backing[:M]` and `src_view = src_backing[:M]` (`storage_offset() == 0`, `data_ptr()` identical to the backing tensor, `shape == (M,)`):

```text
index:  0           block_M - 1 | block_M | block_M + 1      2*block_M - 1 | 2*block_M      backing_len - 1
        |<--- CTA 0 valid ----->|<tail 1->|<--- guard words past M ------->|<----- far guard canary ------>|
        |<---------- logical view [:M] -------->|
                                (M = block_M + 1)

dst_backing initial:
        DST_INIT (-1e6)         | -1e6    | DST_GUARD (-2e6)               | DST_FAR_GUARD (-3e6)

src_backing (rank r):
        src_valid(r, i)         | valid   | src_oob(r, i)                  | src_far(r, i)
        ((1+r)*1e6 + i + 1)     |         | ((5+r)*1e6 + i + 1)            | ((9+r)*1e6 + i + 1)
```

All sentinel and payload values are integers with magnitude `< 2^24` (exact in IEEE-754 `float32`) and pairwise disjoint from each other and from `0.0`:

- **Why contiguous backing views**: keeping guard words immediately after `dst_view[M - 1]` in the same symmetric-heap allocation ensures any write past `M` at `[M, 2 * block_M)` lands in inspectable memory rather than corrupting unrelated allocator metadata.
- **Why `src_backing` is padded with distinct `src_oob` sentinels**: padding `src_backing` to `backing_len` prevents a remote read fault on `peer.src[M .. 2 * block_M - 1]` before destination writes can be observed, and filling `[M, 2 * block_M)` with distinct `src_oob(peer, i)` values distinguishes an exact unclipped P2P copy from zero-fill or unrelated corruption.

## Outcome classification (`#1709` candidate discipline)

**Current status: UNEXECUTED (candidate prep only).** If the owner authorizes a GPU run on pinned `tile-ai/tilescale@71e71457`, the host check in [`p2p_tail_cta_litmus.py`](p2p_tail_cta_litmus.py) classifies each rank into one of three candidate outcomes:

| Outcome | Host-check condition | Interpretation relative to `#3162` and `#1709` |
| --- | --- | --- |
| **Outcome A** (`outcome_a_matches_3162_candidate_model` or `outcome_a_partial_or_non_peer_guard_overwrite`) | Valid `[0, M)` matches `peer.src[0 : M]`, far canaries `[2*block_M, backing_len)` remain `DST_FAR_GUARD_SENTINEL`, and `>= 1` guard words in `[M, 2*block_M)` change (full exact match: all `block_M - 1` words equal `peer.src_oob[M : 2*block_M]`). | **Matches `#3162` unclipped tail-CTA candidate prediction** (tail CTA wrote past `M`). If observed on pinned hardware, provides hardware evidence for owner triage toward `#1709` `observed failure`. |
| **Outcome B** (`outcome_b_guards_intact_refutes_3162_unclipped_candidate`) | Valid `[0, M)` matches `peer.src[0 : M]` (including tail element `dst[block_M]`), and **all** guard words in `[M, 2*block_M)` remain `DST_GUARD_SENTINEL` (plus far canaries intact). | **Refutes `#3162` unclipped-copy candidate** on that hardware/compiler stack (tail transfer was clipped to `M`). |
| **Outcome C** (`outcome_c_compile_or_runtime_refusal`) | TileScale/TileLang rejects `M % block_M != 0` at compile/init time, or launch/runtime traps with an exception. | **Explicit refusal or runtime fault** rather than silent out-of-bounds overwrite. |

Any valid-slice mismatch or write past `2 * block_M` into the far canary region is flagged as `anomalous_or_corrupted`.

## Files

- [`p2p_tail_cta_litmus.py`](p2p_tail_cta_litmus.py): candidate TileScale `_kernel_get_block` litmus kernel builder, AST check against [`../test_put_get.py`](../test_put_get.py), pure-Python host buffer builder and guard-word checker, CPU dry-run simulator (`dry-run-sim`), and owner-gated GPU rank entrypoint (`run-gpu`).
- [`test_host_check.py`](test_host_check.py): stdlib-only CPU unit tests covering `#3162` geometries, exact `float32` disjointness, AST match against vendored `_kernel_get_block`, Outcomes A/B/C, corruption detection, divisible control, and the GPU authorization guard.

## Local CPU-only checks (no GPU)

```sh
python3 -B -m py_compile bench/tilelang/p2p/litmus/p2p_tail_cta_litmus.py bench/tilelang/p2p/litmus/test_host_check.py
python3 -B -m unittest discover -s bench/tilelang/p2p/litmus -p "test_*.py" -v
python3 -B bench/tilelang/p2p/litmus/p2p_tail_cta_litmus.py check-source
python3 -B bench/tilelang/p2p/litmus/p2p_tail_cta_litmus.py dry-run-sim --block-m 128 --mode unclipped_3162
python3 -B bench/tilelang/p2p/litmus/p2p_tail_cta_litmus.py dry-run-sim --block-m 128 --mode clipped
```

## Non-executing GPU invocation reference (owner-authorized only)

Do **not** open a `gpu:request` issue or execute on a GPU without explicit owner approval. If the owner later authorizes a 2-GPU run in a pinned `tile-ai/tilescale@71e71457` (`sm_90`, CUDA P2P) environment:

```sh
torchrun --nproc_per_node=2 bench/tilelang/p2p/litmus/p2p_tail_cta_litmus.py \
  run-gpu --i-acknowledge-owner-authorized-gpu-run --block-m 128 --threads 128
```

To probe upstream's `_BLOCK_M = 4096` (`M = 4097`), pass `--block-m 4096 --threads 128`. To run the divisible control (`M = 2 * block_M`), pass `--block-m 128 --m 256 --threads 128`.
