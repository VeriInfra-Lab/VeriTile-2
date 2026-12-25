# nanoGPT TileLang `T.sqrt` restatements and `**` rejection (`tilelang-nanogpt-sqrt-001`, #2782)

This protocol 1 `compare` request uses one visible `sm_90` GPU in the pinned
`tilelang` environment (`35850c06875bcc84751417982bf7b4d662bafdbc`). No GPU request
issue is opened here and no GPU result is attached.

## Why

Batch `tilelang-l71-fused-layernorm-001` (#2710) showed that the pinned eager IR
builder rejects `**` on a TIR operand with
`TypeError: unsupported operand type(s) for ** or pow()`. Four project-written
nanoGPT TileLang sources use it and never ran on a GPU: AdamW, GELU backward,
the grad_clip coefficient and the LayerNorm forward. Owner decision (a) of #2782:
restate them with `T.sqrt`, keep the originals and their theorems, and run this
batch before the front end refuses `**`.

## Tests (12)

| Test | Source | Expected |
| --- | --- | --- |
| `<family>/<kernel>/restated` | `bench/nanogpt/<family>/tilelang/kernels_sqrt.py` | passes the protocol comparison against a Torch reference of the same arithmetic, on every output |
| `<family>/<kernel>/original` | `bench/nanogpt/<family>/tilelang/kernels.py` | compile rejected with the pin's `**` TypeError |

The kernels are `adamw_step`, `adamw_coupled_l2_step`, `gelu_backward`,
`coefficient`, `layernorm_forward_bias` and `layernorm_forward_nobias`. Every
source is pinned by SHA-256 in `batch.json`. The unit test checks that each
restated kernel is its original with `e ** 0.5` written `T.sqrt(e)` and nothing
else changed. `2.0 ** 0.5` on two Python numbers stays; the pin evaluates it in
Python.

The harness squares the generated second moments (AdamW) and the generated total
(grad_clip), so `T.sqrt` sees nonnegative operands. On a negative operand the
Lean layer gives 0 where hardware gives NaN; this batch does not exercise that.

An `original` test raises the tagged `SqrtBatchCompileRejected` only when the
exception chain holds the pin's `**` TypeError. `gpurun` records an exception whose
module or class name contains `compil` as a `compile_error`, and any other as a
`runtime_error`. So an original that compiles, for which the runner raises
`SqrtBatchOriginalCompiled`, is recorded as a `compile_error`. An original that fails
for another reason is recorded by the class of its exception. In either case the
stderr has no `SqrtBatchCompileRejected: <kernel>: TypeError` line, and the judge
reports FAIL.

## Free memory per GPU

`requires.free_memory_per_gpu_gib: 1` is an estimate from the tensor sizes, rounded up. The largest tests are the
AdamW `restated` cases:

- inputs `p`, `g`, `m`, `v`: 4·256·4 = 4,096 B;
- outputs `p_out`, `m_out`, `v_out`: 3·256·4 = 3,072 B;
- the float32 Torch reference of a `restated` case on the same GPU adds at most as much again: 7,168 B.

That is 14,336 B. Every other test is smaller. The rest is the CUDA context, torch and the TileLang JIT, well under 1 GiB,
so the figure is 1 GiB. Shared occupancy, untimed, one GPU.

## Reproduction and judging

```sh
B=experiments/interp_gpu/batches/tilelang-nanogpt-sqrt-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT"
```

The judge checks the request, commit, platform, environment, input hashes and
output hashes. It reports PASS (exit 0) only if every `restated` test passes on
every output and every `original` test is a tagged rejection that names the
`**` TypeError; FAIL exits 1 and invalid evidence exits 2. The unit test includes
a wrong restated output, which must fail.

## What this does not show

No claim about IEEE-754 rounding: the Lean theorems use real arithmetic with
rounding abstracted at store. The `**` refusal in the front end is wired only
after this batch passes.
