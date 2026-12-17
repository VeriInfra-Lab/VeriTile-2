# Floating-point controls on H800

These are the three GPU requests for [#1676](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1676).
All three have accepted H800 returns at request commit `9841961a8` (see the linked reports below).

| Request | Cases | Comparison | Report |
| --- | ---: | --- | --- |
| [fp-fusion-001](../fp-fusion-001/batch.json) | 1,012 | Every GPU case from [seq-full-001](../seq-full-001/batch.json), once with the Triton default and once with `enable_fp_fusion=False`. | [fp-fusion-001.md](../../reports/fp-fusion-001.md) ([#2021](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2021)) |
| [fp-dot-001](../fp-dot-001/batch.json) | 4 | Both normal and boundary inputs of `C2/chunk_bwd_dqkg`, each with default precision and explicit `input_precision="ieee"`. | [fp-dot-001.md](../../reports/fp-dot-001.md) ([#2022](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2022)) |
| [fp-subnormal-001](../fp-subnormal-001/batch.json) | 1 | FP32 add, multiply, exponential and two dot precisions in the same launch. | [fp-subnormal-001.md](../../reports/fp-subnormal-001.md) ([#2023](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2023)) |

The fusion sweep covers the 506 inputs of 170 GPU-bound specializations. The
55 unbound entries in [the binding inventory](../seq-full-001/bindings.json)
remain interpreter-only. The two paired requests preserve the original launch
arguments and seeds. The wrapper removes any adapter-level fusion override
before applying the selected setting at every stage. For the IEEE arm only,
it adds the keyword to the five active dot calls at lines 74–76 and 89–90
of the pinned kernel in a temporary file. The child uses the per-test work
directory for temporary files. The runner removes that directory even if it
kills the child on timeout. The regression checks the rest of
the syntax tree. Neither sweep attributes a discrepancy to a particular instruction.

## Execution and evidence

From the repository root, `python3 experiments/interp_gpu/batches/fp-controls/controls.py --check`
regenerates all three requests in memory and verifies their tracked copies.
Dispatch each request separately under the [GPU exchange protocol](../../../../documents/GpuExchangeProtocol.md).
Use the standalone `triton-3.7.1` environment on one H800 and leave
`TRITON_F32_DEFAULT` unset. The original `seq-full-001` evidence remains on
Triton 3.5.1. The
[backend options](https://github.com/triton-lang/triton/blob/f797708c0626e5f9840ca5b0a98790e2c7cb09ad/third_party/nvidia/backend/compiler.py#L117-L123)
and [dot keyword](https://github.com/triton-lang/triton/blob/f797708c0626e5f9840ca5b0a98790e2c7cb09ad/python/triton/language/core.py#L2028-L2052)
control different parts of compilation.

- `env.json` records the Triton version. Each `meta.json` carries the requested
  compile options and DL-03 platform facts. An empty options object requests defaults.
- A successful stage prints an `FP_CONTROL` record to `stdout.log` with kernel
  name, setting, effective fusion flag, default dot precision, warps and stages.
  An explicit IEEE dot still has a compiler **default** of TF32. Its override
  is checked in the source and request. These records do not attest to generated machine code.
- A compile failure has no successful kernel metadata. The judge lists unavailable
  cases separately and never treats them as numerical agreement.

## Development-side replay

Check out the exact request commit. Set `RETURNS` to the directory containing
the three unpacked bundles and `REFS` to a fresh directory for interpreter outputs.
Reusing a replay with the pinned reference digests is also possible.

```sh
B=experiments/interp_gpu/batches
lake build veritile-run
python3 "$B/seq-full-001/matrix.py" "$REFS"
python3 "$B/fp-controls/judge.py" fp-fusion-001 "$RETURNS/fp-fusion-001" --refs "$REFS"
python3 "$B/fp-controls/judge.py" fp-dot-001 "$RETURNS/fp-dot-001" --refs "$REFS"
python3 "$B/fp-controls/judge.py" fp-subnormal-001 "$RETURNS/fp-subnormal-001"
```

Run each judge even if another reports a mismatch. For each setting report
`cases`, `unavailable`, `mismatches`, `failed_tensors` and `failed_cells`.
A mismatching case has at least one failing output against the same interpreter
reference. Exit 0 means all comparisons passed or the probe gave classified
observations. Exit 1 reports mismatches, unavailable comparisons or unexpected
observations. Exit 2 rejects an invalid bundle or probe.

The probe records raw words, including replicated zero and normal controls.
For add, multiply and dot, two rows put a subnormal on opposite sides and
expect a normal result. Another uses normal operands to produce a subnormal.
Report observed zeros separately from the smallest-input and rounding controls.
For `exp`, either tiny input rounds to 1 even if preserved, so input flushing
is indistinguishable. The result at −88 distinguishes zero from a subnormal
subject to the probe's sanity window. No conclusion extends beyond the tested
device, compiler settings, inputs and operations.
