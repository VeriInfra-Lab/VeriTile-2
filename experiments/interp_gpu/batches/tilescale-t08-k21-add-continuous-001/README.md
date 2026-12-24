# `tilescale-t08-k21-add-continuous-001`

Refs `#2587` (K21, owner list 79 item 3c). Project-written (项目自写) source; not an upstream
TileScale kernel.

## Scope

Protocol-1 distributed GPU batch for the project-written TileScale source
[`bench/tilelang/tutorials/T08/k21_add_continuous.py`](../../../../bench/tilelang/tutorials/T08/k21_add_continuous.py)
(`add_continuous_kernel`). It targets one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`,
`env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`, `launcher: tilescale`, `repeats: 5`
fresh launches per test, `assumptions: ["A8"]`). Exclusive pair: no. Suggested `[gpu]` request
`free_memory_per_gpu_gib`: `1`.

K21 issues no communication; each rank adds its own operands. The pair and the TileScale launcher
are kept so that the run uses the runtime path that the TileScale K2 batch (#2794) passed on.

## Origin and evidence boundary

- **Why project-written:** neither pinned TileScale tree (`71e71457`, `9ba8a605`) has a ring-mesh
  reduce-scatter (#2683). The source mirrors Triton-distributed `add_continuous_kernel` in
  [`reduce_scatter_mesh_fixed.py`](../../../../bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py)
  (RS:185-195); its docstring lists the deviations (per-thread scalar loop for the `tl.arange`
  block; `BLOCK_SIZE` as a parameter).
- **No Lean proof.** The cell stays unproved; the proof waits for the #2597 approach. This batch is
  runtime evidence for the source in the pinned TileScale environment only.
- **Not covered:** the T08 ring handoff that delivers the segment K21 adds (K19/K20); the batch
  stages both operands from generated inputs.
- **Mask and grid stride:** `out` has 24 elements past `N`. The harness fills the whole buffer with
  the sentinel `0x7fcd` and passes the first `N` elements to the kernel, so the judge sees both a
  write past `N` and an element that the grid-stride loop misses.
- **Rounding:** the reference rounds the exact sum of two BF16 values once to nearest-even. An add
  through binary32 can round twice; a unit test checks that on these inputs both orders give the
  same bits, so positives must be bit-identical whichever the generated code does.

## Rule 10.6 cross-front-end comparison

Reference-only scope: the judge compares against the source's pure-Python reference
(`reference_add_continuous`). It does not compare against the Triton-distributed T08 GPU evidence
([#1894](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1894)), which runs K21 inside the ring
at another geometry.

## Tests and pre-run predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `k21_add/aligned` | `N=4096, BLOCK_SIZE=512, NUM_CTAS=4` (8 blocks, 2 per CTA), exact integer `int8` -> `bf16` | Bit-identical `pass`, tail still sentinel (5/5 repeats) |
| `k21_add/ragged` | `N=1000, BLOCK_SIZE=256, NUM_CTAS=3` (4 blocks, 232-element tail block), normal `bf16` | Bit-identical `pass`, tail still sentinel (5/5 repeats) |
| `k21_add/negative_zero_rhs` | control: unmodified kernel with `rhs` zeroed, ragged geometry, exact inputs | Deterministic `expected_mismatch` on 5/5 repeats (matches `lhs + 0`, rejects flaky) |

The control is a launch-input change, not a source mutant. The source mutants (dropped grid stride,
widened mask, dropped operand, floor block count) are in
[`check_sources.py`](../../../../bench/tilelang/tutorials/T08/check_sources.py) `--self-test`.

## Verification commands

- Regenerate or check the request: `python3 -B experiments/interp_gpu/batches/tilescale-t08-k21-add-continuous-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t08-k21-add-continuous-001 -p 'test_*.py'`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t08-k21-add-continuous-001/judge.py <bundle> --request-commit <40-hex>`
