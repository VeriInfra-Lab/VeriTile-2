# TileScale DDP gradient allreduce compile-only batch (`tilescale-ddp-allreduce-compile-001`)

Refs [#2601](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2601) (K-N.24). This batch compiles the two
in-scope TileScale multimem allreduce kernels from the pinned source
[example_multimem_allreduce.py](../../../../bench/nanogpt/allreduce/tilescale/example_multimem_allreduce.py)
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, git blob
`42acdb1167c584848622fe168c0d4acaceb6b6d2`, SHA-256
`5b5db69fc13ad18cf5e796164e842e282a42db09636ec29701808141bb763c7a`) and exports the generated CUDA via
`kernel.get_kernel_source()`. No device kernel is launched and no multicast buffer is allocated.

- `multimem_allreduce_one_shot_kernel` (`example_multimem_allreduce.py:48-63`; `compile_group`/`initialize` at lines `193-194`)
- `multimem_allreduce_two_shot_kernel` (`example_multimem_allreduce.py:73-91`; `compile_group`/`initialize` at lines `197-198`)
- Out of scope: `multimem_allreduce_two_shot_tma_copy_kernel` (`example_multimem_allreduce.py:101-125`; `compile_group`/`initialize` at lines `203-204`)

## Hardware boundary and held run batch

- [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) §9 describes the available server as
  **H800 GPUs (sm_90), NVLink-connected in pairs**.
- The **PCIe** and **without NVSwitch** hardware characterization comes from
  [Launch.lean](../../../../bench/nanogpt/allreduce/triton_dist/Proofs/Launch.lean) line 13
  (`is_nvshmem_multimem_supported()` is false without NVSwitch).
- Because NVSwitch multicast hardware is absent on this server, the runtime execution batch is **held pending
  NVSwitch hardware**, and **no `[gpu]` announcement issue is opened** for either the compile batch or the
  held run batch in this change.

### Held run-batch design invariants (for future NVSwitch execution)

- **Distributed run fields:** When NVSwitch hardware is available, the held run batch uses `mode: "dist"`,
  `ranks: 2`, `launcher: "tilescale"`, and `repeats: 5` (matching the design note for multi-rank execution).
- **Input classes:** Integer inputs in the held run batch use `dtype: "int32"` with
  `gen: { "class": "normal", "seed": <k>, "low": -32, "high": 32 }` (or `low: -16, high: 16` for `bf16`),
  matching `scripts/interp/gen_inputs.py` (`CLASSES = ('normal', 'boundary', 'special')`).
- **Negative control (`two_shot/negative_stale_rank1`):** The harness must write zeros explicitly into the
  buffer (never relying on zero-initialized allocator memory) and must ensure at least one element of rank 1's
  input is non-zero so stale-read divergence is deterministic.

## Tests and fallback mode

One H800 (`sm_90`), `env: tilescale` (`71e71457`), `mode: compare`, `reference: { "kind": "none" }` on every
test, shared occupancy, untimed, `free_memory_per_gpu_gib: 1`.

| Test | Kernel | `W` | `N` | `block_N` | `threads` | `dtype` | `expected_grid_x` |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `one_shot/w2_n4096_b512_bf16` | `multimem_allreduce_one_shot_kernel` | 2 | 4096 | 512 | 256 | `bf16` | 8 |
| `one_shot/w2_n4096_b512_fp32` | `multimem_allreduce_one_shot_kernel` | 2 | 4096 | 512 | 256 | `fp32` | 8 |
| `one_shot/w4_n8192_b512_bf16` | `multimem_allreduce_one_shot_kernel` | 4 | 8192 | 512 | 256 | `bf16` | 16 |
| `two_shot/w2_n4096_b512_bf16` | `multimem_allreduce_two_shot_kernel` | 2 | 4096 | 512 | 256 | `bf16` | 4 |
| `two_shot/w2_n4096_b512_fp32` | `multimem_allreduce_two_shot_kernel` | 2 | 4096 | 512 | 256 | `fp32` | 4 |
| `two_shot/w4_n8192_b512_bf16` | `multimem_allreduce_two_shot_kernel` | 4 | 8192 | 512 | 256 | `bf16` | 4 |

Every geometry satisfies `OneShotValid` ([Kernels.lean](../../../../bench/nanogpt/allreduce/tilescale/Kernels.lean)
lines `327-328`), `TwoShotValid` ([Kernels.lean](../../../../bench/nanogpt/allreduce/tilescale/Kernels.lean)
lines `332-333`), and the host divisibility assertions in `example_multimem_allreduce.py:166-170`.

**Two-rank compile fallback:** If TileScale `71e71457` distributed JIT requires an initialized process group
even for `.get_kernel_source()`, a superseding two-rank compile batch must switch to `mode: "dist"` with
`requires.gpus: 2`, `ranks: 2`, and `launcher: "tilescale"` (not `mode: "compare"`).

## Outputs and judge

Outputs per test:

- `cuda_source` (`uint8[65536]`, sentinel `0xad`): UTF-8 text of `kernel.get_kernel_source()`, zero-padded.
- `meta` (`int32[8]`, sentinel `0x80000000` / `-2147483648`):
  `[compile_status, source_bytes, truncated_flag, W, N, block_N, threads, expected_grid_x]`.

[judge.py](judge.py) enforces:

1. DL-03 platform evidence first via `gpurun.platform_facts.require_platform(batch, folder)` (protocol §7).
2. Pinned `source_sha256` / git blob SHA-1 of `example_multimem_allreduce.py`, `modules.json` digest, and
   bundle envelope (`DONE`, `request_commit`, `env.json`).
3. `compile_status == 0`, `truncated_flag == 0`, zero sentinel residue in `meta` and `cuda_source`, and exact
   geometry / `expected_grid_x` match.
4. CUDA structural checks on the generated kernel body:
   - `multimem.ld_reduce` or `tl::multimem_ld_reduce` with ADD reduction;
   - `threads == 256` (`__launch_bounds__(256...)` or `blockDim.x == 256`);
   - `one_shot`: writes `result`, emits no `multimem.st` / `multimem_st`, grid `N / block_N`;
   - `two_shot`: uses rank-sharded offset `local_rank * (N // W) + bx * block_N`, emits `multimem.st` /
     `tl::multimem_st`, grid `(N / W) / block_N`.

**Evidence boundary:** Compile-only evidence verifies compilation and generated CUDA structure for the named
geometries on pinned TileScale `71e71457` only. It does **not** launch device kernels and does **not**
establish runtime execution of:

- `OneShotPost` ([Correct.lean](../../../../bench/nanogpt/allreduce/tilescale/Correct.lean) lines `115-126`:
  value clause `116-124`, frame clause `125-126`; bundled in `oneShot_correct`, lines `793-804`);
- `TwoShotPost` ([Correct.lean](../../../../bench/nanogpt/allreduce/tilescale/Correct.lean) lines `812-823`:
  value clause `813-821`, frame clause `822-823`; bundled in `twoShot_correct`, lines `1538-1549`).

## Commands

```sh
python3 -B experiments/interp_gpu/batches/tilescale-ddp-allreduce-compile-001/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-ddp-allreduce-compile-001 -p 'test_*.py'
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/tilescale-ddp-allreduce-compile-001 <bundle>
python3 -B experiments/interp_gpu/batches/tilescale-ddp-allreduce-compile-001/judge.py <bundle> --request-commit <40-hex>
```
