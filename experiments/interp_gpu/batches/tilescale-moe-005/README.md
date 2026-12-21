# TileScale MoE GPU comparison batch (`tilescale-moe-005`)

Protocol-1 distributed GPU request for [K-M.18 (#197)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197), [#2481](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2481), and [#2508](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2508) retrying ONLY the 7 rows that failed compilation in `tilescale-moe-004` (`#2481`, results commit `fd60c3896`) on one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` at `tile-ai/tilescale@71e71457`, `launcher: tilescale`, `repeats: 5` fresh launches per test; **Exclusive pair: no**):

1. **K-M.16 / K-M.17 `moe_reduce_rs` (4 rows):** [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) (paired with Triton-distributed D4).
2. **K-M.19 / K-M.20 `all_to_all_vdev_2d_offset` (3 rows, `#285`):** [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) (paired with Triton-distributed D2).

The 4 `all_to_all_single_2d` rows already passed and matched predictions in [tilescale-moe-004](../tilescale-moe-004/README.md) (`fd60c3896`) and are not repeated here.

## Root-cause ownership and direct port fixes (`#2508`)

Neither `moe_reduce_rs` nor `all_to_all_vdev_2d_offset` exists in upstream `tile-ai/tilescale@71e71457`; both files under `bench/tilelang/moe/` are project-authored TileScale ports. Both `tilescale-moe-004` compile errors were owned by our ports and fixed directly in place (preserving exact file line counts and `REPORT.md` line citations, with zero harness source adapters):

1. **`all_to_all_vdev_2d_offset` (`int *` vs `const uint32_t *` in `tl::ptx_atom_add_release_gpu`):** TileScale `71e71457` documents and enforces `uint32` for `T.atom_add` (`tilelang/language/distributed/comm.py:122-126`, `src/tl_templates/cuda/distributed/atomic.h:29-36`, `examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:33,70`). [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) line 89 changed `grid_barrier: T.Tensor((2,), "int32")` to `grid_barrier: T.Tensor((2,), "uint32")`, and [harness.py](harness.py) allocates `grid_barrier` with `torch.uint32`.
2. **`moe_reduce_rs` (`Cannot find role for stmt: tirx.Bind` and `gemm_counter` `int32` vs `uint32`):**
   - [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) lines 155–163 mixed a SIMT `T.Parallel` gather with a local variable binding (`row_idx = gather_index[pid_m * BLOCK_M + i]`, emitting `tirx.Bind` inside `T.Pipelined(..., num_stages=2)`) alongside a TMA `T.copy(B[...], B_shared)` without disabling warp specialization (`src/cuda/transform/producer_consumer_ws.cc:16-17,3008-3011`; `examples/fusedmoe/example_fusedmoe_tilelang.py:11,91`). Inlining `gather_index[pid_m * BLOCK_M + i]` at line 158 eliminates the `tirx.Bind` inside `T.Pipelined`, and [harness.py](harness.py) passes `pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}` to `tilelang.compile(...)`.
   - Line-by-line audit also found the same `T.atom_add` `int32` vs `uint32` mismatch on `gemm_counter`: [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) lines 83, 136, and 179 changed `gemm_counter` to `uint32` / `torch.uint32` with `T.cast(old_cnt, "int32") == tiles_per_group - 1`, and [harness.py](harness.py) allocates `gemm_counter` with `torch.uint32`.

## Why paired `mode: dist` batches instead of `mode: agree`

Protocol-1 `mode: "agree"` ([scripts/gpurun/agree.py](../../../../scripts/gpurun/agree.py), [GpuExchangeProtocol.md §5](../../../../documents/GpuExchangeProtocol.md#agreement-requests-and-results)) executes both kernels sequentially inside one single-GPU process (`torch.cuda.set_device(0)`), refuses `ranks` and `launcher`, and requires one Python environment. Cross-front-end agreement therefore pairs this batch with completed [tilescale-moe-xfe-001](../tilescale-moe-xfe-001/README.md) (`#2355`) on byte-identical inputs and judges offline via [judge.py](judge.py) with `--triton-dist-bundle` and `--triton-dist-request-commit`.

## Runtime notes

- Every installed `tilelang.*` module is verified against [modules.json](modules.json) (`71e71457`), and every repository kernel source (and explicit negative control mutation) is verified by exact SHA-256 before loading or launch.
- Both [moe_reduce_rs.py](../../../../bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py) and [all_to_all_vdev_2d_offset.py](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py) are loaded directly with zero source adapters.
- All 7 tests rely on cross-GPU system-scope `T.st` / `T.wait_eq` on peer-visible symmetric memory and therefore declare `"assumptions": ["A8"]`; [judge.py](judge.py) enforces DL-03 platform evidence and `platform_facts.a8_link_failures` (`p2p_native_atomic_supported`).
- **Exclusive pair:** `no` (no timing measured; functional/agreement correctness batch with small tensors — may run on a partially occupied NVLink pair per owner list 63 item 5).

## Tests and pre-run predictions

| Test ID | Paired XFE test | Mode | Inputs / Role | Prediction |
| --- | --- | --- | --- | --- |
| `moe_reduce_rs/exact` | `d4_moe_reduce_rs/exact` | `exact` | `M=1024, ntokens=512, topk=2, E=4, K=64, N=128`, `int8 ∈ [-1,1]` → `bf16` (seeds `19711`/`19712`), 2 rounds | Expected `pass` bit-for-bit (every sum in `[-256, 256]`) and `agree` with D4. |
| `moe_reduce_rs/normal` | `d4_moe_reduce_rs/normal` | `bf16-ulp` | Same shape, `bf16` normal × `0.125` (seeds `19713`/`19714`), 2 rounds | Expected `pass` and `agree` within protocol gate & BF16 ULP bound (`<= 2 ULP`). |
| `moe_reduce_rs/negative_wrong_expert` | `d4_moe_reduce_rs/exact` (mismatch control) | `exact` | Shifts `expert_index` by `(e + 1) % 4` | Deterministic negative control: expected `expected_mismatch` against reference & D4 on 100% of repeats. |
| `moe_reduce_rs/negative_drop_peer_wait` | — | `exact` | Drops `T.wait_eq(symm_ready[rank, src_rank], 1, ...)` | Observational sync negative control: `expected_mismatch` or `no_trigger` (0/5 does not prove race freedom). |
| `all_to_all_vdev_2d_offset/exact_flat` | `d2_all_to_all_vdev_2d_offset/exact_flat` | `exact` | `ne=2, stride=64, major_align=1`, splits `[[1,2,0,1],[2,0,1,1]]`, `int8 ∈ [-64,64]` → `bf16` (seed `19721`) | Expected `pass` bit-for-bit on `recv_data`, `local_split_offset`, `out_splits` and `agree` with D2. |
| `all_to_all_vdev_2d_offset/aligned4_normal` | `d2_all_to_all_vdev_2d_offset/aligned4_normal` | `exact` | Same splits, `major_align=4`, `bf16` normal (seed `19722`) | Expected `pass` bit-for-bit (aligned offsets `[0,1,4,6]` / `[0,0,4,5]`) and `agree` with D2. |
| `all_to_all_vdev_2d_offset/negative_wrong_splits` | `d2_all_to_all_vdev_2d_offset/exact_flat` (mismatch control) | `exact` | Permuted splits `[[2,1,1,0],[0,2,1,1]]` | Deterministic negative control: expected `expected_mismatch` against reference & D2 on 100% of repeats. |

## Judge reference provenance

`reference_outputs` in [judge.py](judge.py) is a **pure-Python re-implementation of the kernel specifications** (not derived mechanically from Lean). Its exact outputs are tied by committed unit tests (`test_reference_matches_lean_witnesses` in [test_tilescale_moe_005.py](test_tilescale_moe_005.py)) to concrete Lean theorem instances and `#guard` witnesses:

1. **`moe_reduce_rs`**: [Kernels.lean](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L219-L243) (`fixtureRows`, `fixtureExpected` `[[13, 19], [17, 21]]`), `#guard runTwoRankTileInterp == some #[#[13.0, 19.0], #[17.0, 21.0]]` at [Kernels.lean:295](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L295), `fixture_matches_reference` and `fixture_bf16_exact` at [Kernels.lean:299-322](../../../../bench/tilelang/moe/moe_reduce_rs/Kernels.lean#L299-L322), and cross-front-end [Check.lean](../../../../bench/equiv/moe_reduce_rs/Check.lean#L56-L74).
2. **`all_to_all_vdev_2d_offset`**: [Kernels.lean](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean#L211-L269) (`fixtureInSplits`, `fixtureSendData`, `expectedOutSplits`, `expectedLocalOffsets`, `expectedLocalOffsetsAlign4`, `expectedRecvData`, theorems `ref_outSplits_eq` / `ref_localOffsets_eq` / `ref_localOffsets_align4_eq` / `ref_empty_row_align4`) and `ref_recvData_eq` + interpreter `#guard` readbacks at [Kernels.lean:474-492](../../../../bench/tilelang/moe/all_to_all_vdev_2d_offset/Kernels.lean#L474-L492).

## Validation and offline judging

```sh
# CPU-only batch self-tests (including port-invariant/regression proofs and paired judging):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-005 -p 'test_*.py'

# Offline dev-side judgement (standalone):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-005/judge.py \
  <path-to-results/tilescale-moe-005> --request-commit <ts-commit>

# Offline cross-front-end pair judgement against completed tilescale-moe-xfe-001 (#2355):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-moe-005/judge.py \
  <path-to-results/tilescale-moe-005> --request-commit <ts-commit> \
  --triton-dist-bundle <path-to-results/tilescale-moe-xfe-001> --triton-dist-request-commit <td-commit>
```

## Superseded gate suite

Following the PR `#2413` precedent, announced [tilescale-moe-004](../tilescale-moe-004/README.md) (`#2481`) is immutable after GPU publication and pins pre-`#2508` `moe_reduce_rs.py` / `all_to_all_vdev_2d_offset.py` SHAs. [scripts/local_gate.sh](../../../../scripts/local_gate.sh) runs [test_tilescale_moe_005.py](test_tilescale_moe_005.py) in its place, preserving all decorator-order, `tilescale-moe-xfe-001` parity, and Lean-witness checks while adding `#2508` `uint32` `T.atom_add` and `T.Pipelined` `Bind`-free regression proofs.
