# `litmus-tilescale-002` (Refs #2507, #281)

Protocol-1 two-rank GPU litmus batch for the S8.3 TileScale entries runnable on
one NVLink pair in `env: tilescale` (`TS-01`, `TS-02`, `TS-04`–`TS-10` from
[LitmusTileLang.md](../../../../documents/dist/LitmusTileLang.md)), judged under
the `#2289` offline litmus contract.

- **Supersedes:** [litmus-tilescale-001](../litmus-tilescale-001/README.md) (`#2471`).
- **Environment:** `env: tilescale` (TileScale `71e71457d40ed6e6a2dad297936bfdbff21d104b`), 2 H800s (`sm_90`, 1 NVLink pair), `mode: dist`, `launcher: tilescale-a07`.
- **Exclusive pair:** no (no timing measurements; may run on a partially occupied NVLink pair per owner list 63 item 5).
- **Companion single-GPU batch:** [litmus-tilelang-001](../litmus-tilelang-001/README.md) (`env: tilelang`, 1 H800, `mode: compare`).
- **Shared implementation:** [experiments/interp_gpu/litmus/tilelang/](../../litmus/tilelang/README.md).

## Why `litmus-tilescale-002` supersedes `litmus-tilescale-001`

`litmus-tilescale-001` (`#2471`, results commit `56c600537` on `fork/gpu-results`)
was rejected by its own judge (`exit 2`, judgment `7901842107`) because `TS-09`
failed at compile time (`compile_error`): its kernel called
`T.atom_add(acc[0], 3, scope="sys", sem="acq_rel", dst_pe=1)` at
[tilescale_kernels.py](../../litmus/tilelang/tilescale_kernels.py), and
TileScale `71e71457d40ed6e6a2dad297936bfdbff21d104b` rejects `dst_pe` with
`TypeError: atom_add() got an unexpected keyword argument 'dst_pe'`.

On `litmus-tilescale-001` (`56c600537`), all 8 other runnable rows executed cleanly
(31.0–34.5s wall time per row), and the three completed DRF rows all passed
96/96 trials under A8 P-ATOM (`cudaDevP2PAttrNativeAtomicSupported == true`, 8
NVLink links in both directions):

- `TS-01`: `42 × 96` (PASS)
- `TS-04`: `[77, 42] × 96` (PASS)
- `TS-07`: `42 × 96` (PASS)

### Exact TileScale `71e71457` remote-atomic fix for `TS-09`

Primary TileScale `71e71457d40ed6e6a2dad297936bfdbff21d104b` sources and docs:

1. **`T.atom_add` signature and lowering (no `dst_pe`):**
   - `tilelang/language/distributed/comm.py:122-126` and
     `docs/distributed_api_reference.md:216,219-221` define
     `T.atom_add(target, value, scope="gpu", sem="relaxed")` as the distributed
     `uint32` atomic-add intrinsic supporting `gpu` or `sys` scope with
     `relaxed`, `acquire`, `release`, or `acq_rel` semantics (returning
     `uint32`, with no `dst_pe` parameter).
   - `src/op/builtin.cc:598-599` registers `tl.atom_add` with 4 inputs
     (`address_of(target)`, `value`, `sem`, `scope`) and `CallEffectKind::kOpaque`.
   - `src/cuda/codegen/codegen_cuda.cc:2678-2686` and
     `src/tl_templates/cuda/distributed/atomic.h:74-81` lower
     `T.atom_add(acc[0], delta, scope="sys", sem="acq_rel")` directly to
     `tl::ptx_atom_add_acq_rel_sys` (`atom.add.acq_rel.sys.global.u32`).
   - By contrast, `T.atomic_add(..., dst_pe=1)` (`tilelang/language/atomic.py:185-195,249-269`,
     `src/tl_templates/cuda/atomic.h:384-471`) has no `scope` parameter and lowers
     to device-scope `atomicAdd` / `cuda::thread_scope_device` / `atom.*.gpu.global.add`
     (W6 in [PrimitiveSources.md](../../../../documents/dist/PrimitiveSources.md)),
     which would not preserve `TS-09`'s `scope="sys", sem="acq_rel"` semantics.
2. **Documented peer addressing for `T.atom_add` (`return_peers=True`):**
   - `docs/distributed_api_reference.md:155-161`,
     `tilelang/distributed/tensor.py:8-34`, and
     `tilelang/distributed/allocator.py:670-686` document
     `tilelang.tensor(shape, dtype, allocator=allocator, return_peers=True)`,
     which returns one zero-copy CUDA tensor view per rank (`peer_ts[i]` at
     `self._buffer_ptrs[i] + current_offset`, mapped into the current process's
     CUDA VA space on the current device so kernel adapters validate all
     arguments cleanly; `uint32` is supported in `allocator.py:48` and
     `tilelang/distributed/shared_memory/__init__.py:88,161-178`).
   - TileScale's own distributed examples allocate symmetric `torch.uint32`
     buffers with `return_peers=True`
     (`examples/distributed/gemm_reducescatter/reduce_scatter_utils.py:138,142`)
     and store `T.atom_add(...)` into a 1-element `T.alloc_local` buffer
     (`examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:42,70`).
3. **Applied fix (TS-09 only):**
   - [tilescale_kernels.py](../../litmus/tilelang/tilescale_kernels.py) (`build_ts09`)
     removes `dst_pe=1` and executes `prev[0] = T.atom_add(acc[0], 3, scope="sys", sem="acq_rel")`
     on rank 0 and `prev[0] = T.atom_add(acc[0], 7, scope="sys", sem="acq_rel")`
     on rank 1.
   - [harness.py](../../litmus/tilelang/harness.py) (`acc_atom_add_u32`) allocates
     `acc_peers = tilelang.tensor((1,), torch.uint32, allocator=allocator, return_peers=True)`,
     initializes each rank's own local `acc_peers[rank].view(torch.int32).fill_(2)`,
     synchronizes across ranks, launches `kernel(acc_peers[1])` on both ranks
     (targeting rank 1's physical `acc[0]` via CUDA IPC/VMM peer mapping on rank 0
     and locally on rank 1), and records `acc_peers[1].view(torch.int32)` on rank 1.
   - This preserves `TS-09`'s exact Lean model (`ts09Cut` in
     [LitmusTileLang.lean](../../../../tests/lean/dist/LitmusTileLang.lean):
     `atomicAdd tsAcc1 3 sysAcqRel` on rank 0, `atomicAdd tsAcc1 7 sysAcqRel` on
     rank 1, initial `2`, allowed `{12}`, lost updates `5`/`9` forbidden).
   - Every other row (`TS-01`, `TS-02`, `TS-04`, `TS-05`, `TS-06`, `TS-07`,
     `TS-08`, `TS-10`) keeps byte-identical kernel code and launch specs from
     `litmus-tilescale-001`.

## Pre-run predictions and deferral boundary

Each runnable row executes 3 fresh 2-rank repeats × 32 synchronized trials
(96 trials total) with per-test `timeout_s: 300` (batch `timeout_s: 1800`,
giving >8.5× margin over the 31.0–34.5s observed wall time per row in `-001`),
and verifies all 15 installed TileScale modules against [modules.json](modules.json)
before initializing `torch.distributed` or compiling:

| Row | Mark | Classification | A8 required | Pre-run prediction (`observed ⊆ allowed` for DRF) | `-001` (`56c600537`) note |
| --- | --- | --- | --- | --- | --- |
| `TS-01` | `R(A1 c, A8)` | DRF | Yes | `{42}` (PASS; stale `0` ⇒ `MODEL_FINDING`) | Passed `42 × 96` (31.0s) |
| `TS-02` | `Q` | UB / racing | No | `race, observations only` (full histogram; stale `0` reachable) | Observed `0 × 31, 42 × 65` (32.2s) |
| `TS-03` | `D2` | Deferred | No | Deferred (`.global` `{42}` / `.ownRank` UB; requires 3 ranks + NVSHMEM) | Deferred |
| `TS-04` | `Q` | DRF | No | `{[77, 42]}` across both ranks (PASS; stale `0` ⇒ `MODEL_FINDING`) | Passed `[77, 42] × 96` (34.5s) |
| `TS-05` | `Q` | UB / racing | No | `race, observations only` (unordered `T.sync_blocks`) | Observed `42 × 96` (32.7s) |
| `TS-06` | `Q` | UB / racing | No | `race, observations only` (missing reuse barrier; `99` reachable) | Observed `99 × 96` (33.4s) |
| `TS-07` | `R(A1 c, A3, A8)` | DRF | Yes | `{42}` (PASS; stale `0` ⇒ `MODEL_FINDING`) | Passed `42 × 96` (33.3s) |
| `TS-08` | `R(A1 c)` | UB / racing | No | `race, observations only` (weakened relaxed flag store) | Observed `0 × 1, 42 × 95` (34.2s) |
| `TS-09` | `R(A1 c, A8)` | DRF | Yes | `{12}` (PASS; lost updates `5`/`9` or `2` ⇒ `MODEL_FINDING`) | Fixed here (was `compile_error`) |
| `TS-10` | `Q` | UB / racing | No | `race, observations only` (plain weak remote RMW; `5`/`9` reachable) | Observed `12 × 96` (31.7s) |

- **Deferred row (`TS-03`, Mark `D2`):** remains excluded from this 2-GPU batch
  because it requires 3 ranks and NVSHMEM `put`/`quiet`/signal semantics
  (exceeds the Protocol-1 2-GPU pair default in
  [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md),
  TileScale `71e7145` disables NVSHMEM per `E-TS1`, and
  `scripts/gpurun/dist.py` has no 3-rank NVSHMEM TileScale launcher on `main`).
- **DL-03 + A8 checks:** [judge.py](judge.py) is pure-Python stdlib and enforces
  `gpurun.platform_facts.require_platform` (DL-03) on every test plus A8 P-ATOM
  (`cudaDevP2PAttrNativeAtomicSupported == true`) and NVLink (`> 0`) in both
  directions (`0->1` and `1->0`) on `TS-01`, `TS-07`, and `TS-09`.

## Verification and offline judging

CPU-only self-test (no GPU required):

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilescale-002 -p 'test_*.py' -v
```

Offline judging (once GPU results produce `BUNDLE`):

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/litmus-tilescale-002 BUNDLE
python3 -B experiments/interp_gpu/batches/litmus-tilescale-002/judge.py BUNDLE --request-commit SHA
```
