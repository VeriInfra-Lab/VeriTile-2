# DeepEP named-barrier ids in the generated CUDA (`deepep-namedbar-id-001`)

Owner list 81 item 11c, [#1557](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1557). Ids 1 and 2 are reserved
for compiler-inserted reduction barriers. K25 and K26 (`DD:410`, `DD:461`, `DD:509`, `DD:652`, `DD:703`, `DD:738`) and
K28 (`DC:216`) call `T.sync_threads(rank, n)` with a rank number as the named-barrier id. The question is whether, on
the generated CUDA, the rank-numbered ids 1 and 2 (or any other rank-numbered id) are also used by a barrier the
compiler inserts. The method is the one of `deepep-k22-clear-barrier-001` (#2902): the batch compiles the kernels with
the pinned TileScale `9ba8a605` JIT and exports the generated CUDA. It launches no kernel. The result goes into the
#1557 sign package.

## Sources read

TileScale `9ba8a605` (pinned by SHA-256 in [modules.json](modules.json)):

- `T.sync_threads(id, n)` is `tir.tvm_storage_sync("shared", id, n)` (`tilelang/language/builtin.py:702`).
  `PrintStorageSync` (`src/target/codegen_cuda.cc`) prints it as `tl::__sync_thread_partial(id, n);` with a runtime id.
  That is `bar.sync id, n` (`src/tl_templates/cuda/common.h:507`–`511`).
- `ReservedNamedBarriers` (`src/transform/common/thread_sync_types.h:27`–`32`): `kSyncThreads = 0`, `kReduce_0 = 1`,
  `kReduce_1 = 2`, `kFirstUsedBarrier = 3`.
- `tl::AllReduce<R, threads, ...>::run_hopper` (`src/tl_templates/cuda/reduce.h:89`, `:92`) executes `bar.sync 1` and
  `bar.sync 2` when `threads >= 64`. `src/op/reduce.cc` emits it for `T.reduce_*` on Hopper.
- `ThreadPartialSyncRewriter` (`src/transform/thread_storage_sync.cc`) rewrites a one-argument shared sync whose thread
  bounds are not the whole block into `tl::__sync_thread_partial(K, n)`, with constant `K` counted from 3. It leaves
  two- and three-argument syncs unchanged.

In the CUDA templates at this pin, only `common.h`, `reduce.h` and `gemm_sm90.h` name a barrier id. K25, K26 and K28
call no `T.reduce_*`, `T.cumsum` or `T.gemm`.

## Tests

One H800 (`sm_90`), `env: tilescale-deepep`, `mode: compare`, shared occupancy, untimed, 1 GiB free memory per GPU.
Twelve tests: K25 (`dispatch_kernel`), K26 (`cached_dispatch_kernel`) and K28 (`combine_kernel`), each at four
geometries. `num_sms = 20` and the chunk sizes are those of `deepep_utils.py:14`, `:46`–`48` and `:76`–`78` for the
rank count. The kernels launch 768 threads.

| Geometry | `num_ranks` | `hidden` | `num_topk` | `num_experts` | `num_tokens` (K26) | Rank-numbered ids |
| --- | --- | --- | --- | --- | --- | --- |
| `r2` | 2 | 64 | 2 | 8 | 40 | 0, 1 (geometry of `deepep-v1-intranode-001`) |
| `r4` | 4 | 64 | 4 | 16 | 40 | 0 to 3 |
| `r8` | 8 | 64 | 8 | 64 | 40 | 0 to 7 |
| `r8_h7168` | 8 | 7168 | 8 | 256 | 4096 | 0 to 7 |

The kernel argument `rank` is a runtime value, so one compile covers every rank id. The barrier id is the peer rank
(`responsible_rank = tx // num_threads_per_rank`, `send_rank_id = (responsible_channel + warp_id) % num_ranks`).
`r4` and `r8` therefore exercise ids 0, 1 and 2.

Outputs: `cuda_source` (`uint8[262144]`, the text of `kernel.get_kernel_source()`, zero-padded) and `meta`
(`int32[8]`: source length, kernel row, `num_ranks`, `hidden`, `num_topk`, `num_experts`, `num_tokens`, 1). The harness
checks the SHA-256 of the repository copies of `dispatch.py` and `combine.py`. It also checks the same files in the
TileScale checkout, `deepep_utils.py`, the four TileScale modules of #2902 and the five TileScale sources listed above.

## Judge

[judge.py](judge.py) lists every barrier of the kernel body with its id and its line in the generated source:

| Kind | Generated code | Ids |
| --- | --- | --- |
| `rank-numbered` | `tl::__sync_thread_partial(e, n)`, `e` not a constant | values of `e` over every `threadIdx.x` < 768 and `blockIdx.x` < 20, with single-assignment locals and straight-line `+=`, `-=`, `++`, `--` updates resolved (any other write: id not evaluated); mapped in order to the source sites |
| `ordinary` | `__syncthreads()` | 0 |
| `compiler-partial` | `tl::__sync_thread_partial(K, n)`, `K` constant | `K` |
| `compiler-reduce` | `tl::AllReduce<R, t, ...>::run_hopper` / `::run` | 1 and 2 / 0, when `t >= 64` |
| `inline`, `cutlass` | inline PTX `bar`/`barrier` `.sync`/`.arrive`/`.red`, `cutlass::arch::NamedBarrier` | the literal id |

Each barrier carries its thread count (`count`: the second argument, the `all_threads` template argument of
`run_hopper`, or "all threads of the CTA") and the CTAs (`blockIdx.x` < 20) it can run in. The CTAs come from the
enclosing `if` / `else if` / `else` conditions that read only `blockIdx.x`, such as the sender/receiver split
`bx % 2`; any other condition restricts nothing, so the CTA sets can only over-approximate.

A **collision** is an id used in the same CTA both by a rank-numbered barrier and by a `compiler-*`, `inline` or
`cutlass` barrier. Id 0 shared in the same CTA with `__syncthreads()` (`bar.sync 0`) is reported apart
(`id0_with_ordinary`), with line, count and shared CTAs. Owner list 81 item 11 (c) builds id 0 and the ordinary
barrier as one counter. The #2887 pre-review found no plain `T.sync_threads()` in the source of K25 and K26, so every
`__syncthreads()` there is compiler-inserted. K28's `DC:216` (sender CTAs) and `DC:237` (receiver CTAs) run in
different CTAs. An id used only in other CTAs is listed in `same_id_other_ctas`.

| Class | Meaning |
| --- | --- |
| `reported` | every barrier classified, every rank-numbered id evaluated, one rank-numbered barrier per source site |
| `unrecognized` | kernel not found, conditional preprocessor directive, a barrier token outside the kernel body or not matched, an id not evaluated, or a site-count mismatch; read the source by hand |
| `compile-failed` | status `compile_error` |
| `unavailable` | any other non-`ok` status |

**PASS** (exit 0): every test is `reported`, so the ids are reported. The top-level `collisions` list, with
`ids_1_2_collision`, is the finding, whether it is empty or not. Exit 1 when a test is not `reported`, 2 on a malformed
bundle.

## Prediction

Every test is `reported`. There is no collision at ids 1 and 2, because the three kernels emit no `AllReduce`. The
rank-numbered ids are `0..num_ranks-1`. Id 0 meets `__syncthreads()` in the same CTA wherever the compiler inserts
one there; K28's own `DC:237` lands in `same_id_other_ctas`. Which kernels get such an insert is not predicted. No
`compiler-partial` barrier is expected; if the rewriter allocates one, ids from 3 can collide at `r4` and `r8`. All
of this is an inference from the TileScale sources, not an observation. No generated K25, K26 or K28 source has been
seen; the self-tests use synthetic sources.

## Commands

```sh
PYTHONPATH=scripts python -m gpurun run experiments/interp_gpu/batches/deepep-namedbar-id-001 --out <work>/results/deepep-namedbar-id-001
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/deepep-namedbar-id-001 <bundle>
python3 -B experiments/interp_gpu/batches/deepep-namedbar-id-001/judge.py <bundle> --request-commit <40-hex>
python3 -B experiments/interp_gpu/batches/deepep-namedbar-id-001/judge.py --source <file.cu> --kernel 25
python3 -B experiments/interp_gpu/batches/deepep-namedbar-id-001/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-namedbar-id-001 -p 'test_*.py'
```

This is evidence for the named geometries and the pinned compiler only. No ledger or limits row changes until the
result is judged.
