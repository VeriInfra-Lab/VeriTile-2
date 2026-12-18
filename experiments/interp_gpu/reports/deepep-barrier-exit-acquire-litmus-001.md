# DeepEP `T.barrier_blocks` Exit-Acquire GPU Litmus (`LIT-b11`) on sm_90 (`deepep-barrier-exit-acquire-litmus-001`)

[GPU Issue #2149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2149) · [Batch Issue #2132](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2132) · [Batch PR #2133](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2133) · [Batch manifest](../batches/deepep-barrier-exit-acquire-litmus-001/batch.json) · [Batch README](../batches/deepep-barrier-exit-acquire-litmus-001/README.md) · [Harness](../batches/deepep-barrier-exit-acquire-litmus-001/harness.py) · [Kernels](../batches/deepep-barrier-exit-acquire-litmus-001/kernels.py) · [Judge](../batches/deepep-barrier-exit-acquire-litmus-001/judge.py) · [Unit tests](../batches/deepep-barrier-exit-acquire-litmus-001/test_deepep_barrier_exit_acquire_litmus_001.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: `observed_inconsistent` (reproduction of the `LIT-b11` weak outcome on this hardware; judge exit `1`, which the judge defines as a reproduction, not a failed run). Accepted as a GPU result** ([GPU issue #2149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2149#issuecomment-7836055884), coordinator GPU judgement (delegated), 2026-12-18). The bundle [`results/deepep-barrier-exit-acquire-litmus-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/52cd430fed55a5c17893a40dc293f3cb6c1e2cde/results/deepep-barrier-exit-acquire-litmus-001) is on `gpu-results` commit `52cd430fed55a5c17893a40dc293f3cb6c1e2cde`, request commit `8b6b3a44c6d5589c23b1b1205eb0da82459250f7` (`8b6b3a44c`, merge of `#2148`). In the L1-stress family, the plain-exit variant (`T.barrier_blocks` with no exit acquire) read the stale initial value in **40,319 of 49,152** handoff trials (**9,013,396 of 11,010,048** payload cells, 82.0 % of trials). Its paired acquire-exit control (identical except for `T.fence_sys()` + `T.sync_threads()` after the handoff barrier) read **0 stale values** across the same 49,152 trials and 11,010,048 payload cells. Every other invariant counter (`other`, `warm-up`, `anchor`) is `0` in every test. The direct family (one CTA per rank, no co-resident helper load) is `observed_consistent` for both variants (`0` stale reads out of 49,152 trials each). The sensitivity control (`T.sync_blocks`) is `observed_inconsistent` as predicted (47,102 of 49,152 stale trials). Every test has status `ok`, `gpurun check-platform` passes (exit `0`), and A8 holds on both used links.

**Scope.** These results come from one node and one NVLink pair of two H800 GPUs (`sm_90`, named `NVIDIA H800 PCIe`), with driver `565.57.01`, TileScale/TileLang `0.1.7.post1+cuda.git9ba8a605` at the pinned commit `9ba8a605`, torch `2.9.1+cu126`, Triton `3.5.1`, CUDA compiler `12.8.61`, and PyTorch CUDA runtime `12.6`. The batch ran 5 tests with 3 fresh 2-rank repeats each (4 alternating-direction rounds of 4,096 trials per repeat, 32 sectors × 7 payload words per trial = 49,152 trials and 11,010,048 payload cells per test). The litmus kernels use `int32` payloads stored with `T.st(..., dst_pe=peer)` and the two-rank loopback launcher. It is not established that the same outcome occurs on other GPUs, drivers, TileScale versions, or in the DeepEP kernels themselves. **Nothing here is called a DeepEP or TileScale bug.** Owner list 48 item 2 ([#2132](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2132#issuecomment-7841112406)) classified K23 `DD:70` as class 甲 (`undocumented reliance`) with the exit acquire-fence fix, and added a separate K23-shaped GPU batch in [#2164](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2164) rather than running K23 itself.

## `deepep-barrier-exit-acquire-litmus-001` GPU result

- **Result bundle:** [`results/deepep-barrier-exit-acquire-litmus-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/52cd430fed55a5c17893a40dc293f3cb6c1e2cde/results/deepep-barrier-exit-acquire-litmus-001) on `gpu-results` commit `52cd430fed55a5c17893a40dc293f3cb6c1e2cde` (parent `a3f773bd2`): 71 files, 47,253 bytes, `DONE` present, manifest SHA-256 `9ad13377497323fa81a3fbe886ecdab1e505791491fc4ad72584038cb57472c4`. All 53 tensor files are named by the SHA-256 of their contents (53 of 53 re-hashed on the development side and matched), and every output hash recorded in `meta.json` (`runs[].outputs`, 5 tests × 3 repeats × 8 outputs) names an existing file with that digest (0 mismatches).
- **Request:** commit `8b6b3a44c6d5589c23b1b1205eb0da82459250f7` (`8b6b3a44c`, merge of `#2148`), reachable from fork `main` (which contains the batch from `#2133`). The issue body carries the three machine-read lines (`protocol: 1`, `commit`, `batch`) and has never been edited. `judge.build_batch_spec()` regenerates `batch.json` exactly, and the 18 batch unit tests (`test_deepep_barrier_exit_acquire_litmus_001.py`, registered in `scripts/local_gate.sh`) pass.
- **Run and timing:** 2026-12-18, `08:53:55` to `08:57:26` UTC; `protocol: 1`, `mode: "dist"`, `ranks: 2`, 3 fresh repeats per test, on one NVLink pair of one physical node. 5 of 5 required cases are present, each with `meta.json`, both logs, and `topology`, `config`, `stats`, and `first_witness` outputs for both ranks; every repeat has `exit_code: 0` and `rank_status: ["ok", "ok"]`, with `env_mismatch: []` and `limits_exceeded: []`. Each repeat took `9.1 s` to `32.9 s` against `timeout_s: 900` (single outlier `32.9 s` on repeat 1 of `lit_b11_l1_stress/acquire_exit_control`, with clean stats), with no timeout or hang. `stderr.log` has no errors or tracebacks.
- **Environment (`env.json`, SHA-256 `fc524e28…`):** 2 visible GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes: 1`, `tilelang` `0.1.7.post1+cuda.git9ba8a605` (pin `9ba8a605`), torch `2.9.1+cu126`, Triton `3.5.1`, NVSHMEM library `3.3.20` (unused; two-rank loopback launcher), CUDA runtime `12.6`, driver `565.57.01`. The GPU side reports CUDA compiler `12.8.61`, and `gpurun check-env` exited `0`.
- **Platform record (DL-03, `meta.json.platform`) and A8:** present in all 5 tests, no `platform_error`. `devices` `[0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`, `nvlink` is `8` for `0->1` and `1->0`, and `nvshmem_transport` is `null` (two-rank loopback launcher). `gpurun check-platform` passes (**exit 0**, no output). Both used links `0->1` and `1->0` satisfy A8 and the judge reports no A8 failure.
- **Physical GPU pair:** the GPU operator set `CUDA_VISIBLE_DEVICES=0,1` and `GPURUN_NODES=1`, with no compute processes on either GPU at launch. The bundle records only CUDA-visible indices `[0, 1]`.
- **Lowered CUDA verification (`kernels.verify_generated_cuda`):** checked at run time on every compiled kernel (`harness.py` L356; every repeat exited `0`): plain exit = 2 `tl::barrier_blocks`, 1 `tl::memory_fence_sys`, and no fence after the handoff barrier; acquire control = a second `memory_fence_sys` after the handoff barrier; sensitivity control = `tl::barrier_blocks<false>` for the handoff. (The load kind used after exit is not checked by `verify_generated_cuda`.)
- **Judge:** `PYTHONPATH=scripts python3 experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001/judge.py <bundle> --request-commit 8b6b3a44c6d5589c23b1b1205eb0da82459250f7` exits **1** (`batch_verdict == "observed_inconsistent"`, `candidate_reproduced: true`, both with `--json` and without `--request-commit`; exit `2` would indicate a missing or corrupt bundle).

## Per-test verdicts

A test is classified `observed_inconsistent` only when its stale initial-sentinel count is `> 0`, its `other`/`warm-up`/`anchor` mismatch counts are all `0`, no A8 or protocol error occurs, and (for a plain-exit test) its paired acquire-exit control has `0` stale reads. A stale read on a control would make the comparison `unavailable`.

| Test | Role | Exit fence | L1 stress | Trials | Stale trials (per repeat and reader rank) | Stale initial-sentinel cells | Other / warm-up / anchor | Judge verdict |
| --- | --- | --- | --- | ---: | --- | ---: | --- | --- |
| `lit_b11_direct/plain_exit` | candidate | none | off (1 CTA) | 49,152 | 0 (0 in each of 6) | 0 | 0 / 0 / 0 | **`observed_consistent`** |
| `lit_b11_direct/acquire_exit_control` | strong control | `T.fence_sys()` + `T.sync_threads()` | off (1 CTA) | 49,152 | 0 (0 in each of 6) | 0 | 0 / 0 / 0 | **`observed_consistent`** |
| `lit_b11_l1_stress/plain_exit` | candidate | none | on (264 CTAs) | 49,152 | **40,319** (82.0 %): rank 0 reading 7,073 / 7,040 / 6,895, rank 1 reading 6,362 / 6,488 / 6,461 of 8,192 each | **9,013,396** of 11,010,048 | 0 / 0 / 0 | **`observed_inconsistent`** (`candidate_stale_observed`) |
| `lit_b11_l1_stress/acquire_exit_control` | strong control | `T.fence_sys()` + `T.sync_threads()` | on (264 CTAs) | 49,152 | 0 (0 in each of 6) | 0 | 0 / 0 / 0 | **`observed_consistent`** |
| `lit_b11_l1_stress/sync_blocks_control` | negative (sensitivity) control | none, and no entry fence (`T.sync_blocks`) | on (264 CTAs) | 49,152 | 47,102 (95.8 %): rank 0 reading 7,988 / 7,968 / 7,949, rank 1 reading 7,701 / 7,741 / 7,755 | 10,529,596 | 0 / 0 / 0 | **`observed_inconsistent`** (`sensitivity_triggered`) |

| Family or batch | Verdict |
| --- | --- |
| `lit_b11_direct` (plain exit vs. acquire control) | `observed_consistent`: no reproduction in this shape |
| `lit_b11_l1_stress` (plain exit vs. acquire control) | `observed_inconsistent`: candidate reproduced, control clean |
| Sensitivity control | `observed_inconsistent`: harness observes stale reads on this platform |
| Batch | `observed_inconsistent` (judge exit `1`, `candidate_reproduced: true`) |

- **First witnesses (judge):** Every recorded witness in both inconsistent tests has `observed == init_sentinel` (exact initial sentinel value, not a corrupted or partly written value). Examples from `lit_b11_l1_stress/plain_exit`:
  - repeat 0, `1->0`, round 1, trial 0, word 129: expected `553648257`, observed `285212801`;
  - repeat 1, `0->1`, round 0, trial 0, word 1: expected `536870913`, observed `268435457`.
  Witnesses occur in both directions and in all 3 repeats; when a trial is stale, 223.5 of its 224 payload cells are stale on average.
- **Run-to-run variation:** The three repeats of the inconsistent tests produce different `stats` and `first_witness` tensors (expected for a race outcome); `topology` and `config` are identical across repeats.

## Pinned sources

Before compiling, [harness.py](../batches/deepep-barrier-exit-acquire-litmus-001/harness.py) verifies the SHA-256 of the repository litmus files, the 3 TileScale `9ba8a605` checkout files, the 10 TileScale Python modules in [modules.json](../batches/deepep-barrier-exit-acquire-litmus-001/modules.json), and TileScale `HEAD`, raising on any mismatch (`harness.py` L130, L259). Every repeat exited `0` and the GPU side independently reported matching digests for `sync.h`, `ldst.h`, and `intranode/dispatch.py`.

| Role | Source | SHA-256 |
| --- | --- | --- |
| TileScale `9ba8a605` barrier template | `src/tl_templates/cuda/sync.h` (GPU checkout) | `2e582f954447acefdedacabeffe035f859c55e4ed2210e093f421e054009edbf` |
| TileScale `9ba8a605` load/store template | `src/tl_templates/cuda/ldst.h` (GPU checkout) | `0f0a0d5d9a964422b7c22e5333234fd6737cd0fd20524c1c5bd226b18a78da2e` |
| TileScale `9ba8a605` DeepEP K23/K24 source | `examples/distributed/deepseek_deepep/intranode/dispatch.py` (GPU checkout) | `39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb` |
| Repository litmus reference | [`b11_barrier_blocks_then_load.py`](../../../tests/dist_litmus/b11_barrier_blocks_then_load.py) | `f277cf7028a3755987264ef528f4eb3638bcb4230cd2728cc39ba3f41dc6fc29` |
| DeepEP v1 pin digest table | [`source-sha256.json`](../deepep_v1/source-sha256.json) | `f10042f188de45a5670ab97010eaeb66147eec1f54aca7b7bdd3f7f29f8079cf` |

## Comparison with the predicted verdicts (README, committed before the run)

| Test | Predicted | Observed | Agrees |
| --- | --- | --- | --- |
| `lit_b11_direct/plain_exit` | stale reads possible (`observed_inconsistent` or `observed_consistent`) | `observed_consistent` (0 stale) | yes (allowed outcome) |
| `lit_b11_direct/acquire_exit_control` | 0 stale reads (`observed_consistent`) | `observed_consistent` | yes |
| `lit_b11_l1_stress/plain_exit` | stale reads possible (`observed_inconsistent` or `observed_consistent`) | `observed_inconsistent` (40,319 stale trials) | yes (allowed outcome) |
| `lit_b11_l1_stress/acquire_exit_control` | 0 stale reads (`observed_consistent`) | `observed_consistent` | yes (**control behaved as predicted**) |
| `lit_b11_l1_stress/sync_blocks_control` | stale reads expected (`observed_inconsistent`) | `observed_inconsistent` | yes |

No test landed outside its predicted set, and neither strong control showed a stale read (`control_anomaly: false` for both pairs).

## How to read the reproduction

- **Evidence (bundle):** The two L1-stress kernels are identical except for `T.fence_sys()` + `T.sync_threads()` after the handoff `T.barrier_blocks`, and `verify_generated_cuda` checked that difference in the lowered CUDA. The writer side is identical in both (payload `T.st`, then the barrier's entry `memory_fence_sys()` and arrival atomic). Thus the stale reads in the plain-exit variant are attributed to the missing reader-side exit acquire, not a missing writer-side release.
- **Inference (mechanism, not measured):** The batch is designed so co-resident helper CTAs pull the payload sectors into the reader SM's L1 after the reader's entry fence. Without an exit acquire, the reader's later loads can hit those stale L1 lines; the exit `fence.acq_rel.sys` prevents that. While the extra fence also adds a brief delay that cannot be fully separated within this batch, a short delay alone would not replace a stale L1 line. The judge does not inspect whether the lowered post-exit load is L1-cached; the design assumes plain global loads.
- **Relevance to DeepEP K23 `DD:70` (inference) and boundaries:**
  - The reproduction required co-resident helper CTAs loading the same sectors during the barrier wait; the direct shape (`0` of 49,152 stale trials) is closer to K23's own block 0.
  - In K23, the other blocks operate on `channel_prefix_matrix`, not `per_rank_buffer` or `per_expert_buffer` ([EventControlFlow.md](../../../documents/dist/EventControlFlow.md) sections 3 and 4.2). Nothing in the source is known to pull those buffers into L1 during the wait (`dispatch.py` was not re-read for the judgement).
  - Under the pre-committed batch boundary, this is a confirmed inconsistency **of the litmus program** showing that the in-kernel handoff of **K23 at `DD:70`** relies on an exit acquire that the pinned `tl::barrier_blocks<true>` template does not provide, and that this hardware reorders when that acquire is missing. It is **not** an observed failure of DeepEP (DeepEP K23 itself did not run).
  - **K23 `DD:99` → K25** and **K24 `DD:208` → K26** cross a kernel boundary, were not exercised, and remain stated boundaries. K22 and K25–K28 are unchanged.
  - **Owner decision (`#2132`, owner list 48 item 2):** Owner list 48 item 2 ([#2132](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2132#issuecomment-7841112406)) classified K23 `DD:70` as class 甲 (`undocumented reliance`), scoped to `DD:70`, with the fix stated as an acquire fence after the `barrier_blocks` exit (`acquire_exit_control` showed 0 of 49,152 stale reads), and tracked a separate K23-shaped GPU batch in [#2164](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2164) rather than running K23 itself; ledger and DL-48 wording is updated in [TargetLedger.md](../../../documents/TargetLedger.md).

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, CUDA checks, and judge (18 unit tests):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 -p 'test_*.py'

# Replay the judgement of deepep-barrier-exit-acquire-litmus-001 (#2149): check out request commit 8b6b3a44c,
# extract results/deepep-barrier-exit-acquire-litmus-001 from gpu-results commit 52cd430fe, then:
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 \
  <path-to-results/deepep-barrier-exit-acquire-litmus-001>
# Judge exits 1 (documented exit code for batch_verdict == "observed_inconsistent"):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001/judge.py \
  <path-to-results/deepep-barrier-exit-acquire-litmus-001> \
  --request-commit 8b6b3a44c6d5589c23b1b1205eb0da82459250f7
```
