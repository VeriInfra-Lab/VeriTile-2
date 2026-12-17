# TileLang E.1 controls and mutants (#2075)

This protocol 1 `compare` request uses one visible sm_90 GPU and the
`tilelang` environment at `35850c06875bcc84751417982bf7b4d662bafdbc`.
Only the coordinator announces a merged request. No GPU result is attached.

| E.1 operator | Control | Mutant | Launch and reference |
| --- | --- | --- | --- |
| `stage-modulus` | Consumer parity uses `% 2` | Consumer parity uses `% num_stages`, as in the pinned file | M=N=128, K=256, blocks 128×128×64, 256 threads. Four iterations reuse both stages and exercise both parities. Torch FP16 matrix product. |
| `global-operand` | Tail GEMM consumes the shared `b_tile` | It consumes the same-shaped global `b` | The smoke case M=63, N=128, K=32, block M=64, 128 threads keeps a predicated row. FP16 accumulation, Torch FP32 product copied to FP16. |

## Predictions before the run

- `stage-modulus` should give `no_trigger`. The Python constant `num_stages`
  is 2, so both expressions compute the same parity. Investigate any mismatch
  as a harness or platform problem before drawing a kernel conclusion.
- `global-operand` violates the GEMM storage contract. Expect `compile_rejected`,
  or `no_trigger` if TileLang accepts global B. The global and shared copies
  hold the same values, so neither outcome establishes a numerical error.

## Source pins

The pinned [stage example](../../../../scripts/fixtures/tilelang_roots/example_warp_specialize_gemm_barrierpipe_stage2.py.txt)
comes from [TileLang under MIT](../../../../THIRD_PARTY_NOTICES.md).
The [tail example](../../smoke/tilelang_gemm.py) is a VeriTile probe.
[Signed E.1 proposals](../../../eval/mutants/proposals.json) define the two edits.
The generator checks their bytes and digest. Each test pins the original and adapted
SHA-256 digests in `batch.json`. [entries.diff](entries.diff) compares each adapted
Python file directly to its pinned input. The harness writes the selected source
to a temporary module for TileLang inspection. The module uses the runner’s
explicit submodule import to avoid parent-package attribute shadowing. It never executes a supplied patch.

[TileLang's eager path](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/tilelang/jit/__init__.py#L562-L577)
compiles the call and invokes the result with tensor arguments. The stage
adapter separates those calls and copies the returned `T.empty` output into
the protocol buffer. Its sentinel tracks that copy only. The tail kernel writes
the sentinel-filled output directly. `gpurun` synchronizes before serializing
each tensor. Each control and mutant uses a fresh process with one launch and
identical inputs within its pair. There is no repeated-trial rate estimate.

## Reproduction

Run at the request commit from the repository root. The generator rewrites
only the request and its diff. The unit test uses CPU stand-ins for Torch and
TileLang. It executes the tail body and checks the stage launch arguments and
selected source. It does not model TMA or barriers.

```sh
B=experiments/interp_gpu/batches/tilelang-mutants-001
PYTHONPATH=scripts python3 -B "$B/tile_request.py"
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

On the development host set `BUNDLE` to the returned directory and
`REQUEST_COMMIT` to the full request SHA in the announcement.

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT"
```

The judge checks the request, platform, commit, input and output hashes.
The control must pass the [protocol comparison](../../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only)
against Torch. Both Torch outputs must agree byte for byte. A numerical trigger
requires the mutant to fail against both the control and Torch. If only one
comparison fails, the row is ambiguous. An unwritten output detected
by the sentinel is a separate `footprint_trigger`. The JSON reports footprint and
nonfinite differences separately from finite tolerance violations.

A tagged exception during kernel preparation or compilation becomes
`compile_error` on the wire and `compile_rejected` in the report. This records
the failing phase only. Inspect the exception chain before attributing it to
the operand. Untagged compile failures, runtime errors, timeouts and an invalid
control also leave `triggers` null and `compared` zero. A successful numerical
comparison cannot discharge the operand storage contract. The CLI exits 0 if
both pairs show no trigger, 1 for any other observation, and 2 for invalid
evidence.
