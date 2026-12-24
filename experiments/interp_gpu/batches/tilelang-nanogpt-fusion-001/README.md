# TileLang nanoGPT fusion compare batch (`tilelang-nanogpt-fusion-001`, #2673)

The batch runs the two project-written (项目自写) fused TileLang kernels of
[kernels.py](../../../../bench/equiv/nanogpt_fusion/tilelang/kernels.py) on one sm_90 GPU in the
`tilelang` environment (TileLang `35850c06`, fast math off). They are not upstream TileLang
kernels: TileLang `35850c06` has no fused linear+GELU or linear+residual entry. The owner chose a
project-written kernel with its own GPU batch (owner list 78 item 5d, option (b)).

- `fused_linear_gelu`: `Y = GELU(X @ W^T + Bias)`, exact erf (`MLP.c_fc` then `nn.GELU()`).
- `fused_linear_residual`: `Y = Res + (X @ W^T + Bias)` (`c_proj` then the residual add at dropout 0).

Each test compares `Y` with a float64 Torch reference on the same generated FP32 inputs
(`reference.kind: torch`). The source is pinned by sha256 in every launch.

| Test | Shape `(M, N, K)` | Expected |
| --- | --- | --- |
| `linear_gelu/normal` | 32, 48, 64 | agree (gate 1e-2) |
| `linear_gelu/ragged` | 13, 19, 37 | agree |
| `linear_residual/normal` | 32, 48, 64 | agree |
| `linear_residual/ragged` | 13, 19, 37 | agree |
| `linear_gelu/zero_bias` | 13, 19, 37 | control: kernel gets a zero bias, the reference keeps it; must disagree |
| `linear_residual/zero_residual` | 13, 19, 37 | control: kernel gets a zero residual, the reference keeps it; must disagree |

The Lean results are `tilelang_fused_linear_gelu` and `tilelang_fused_linear_residual` in
[Correct.lean](../../../../bench/equiv/nanogpt_fusion/tilelang/Correct.lean), over exact reals with
abstract store rounding. This batch is separate evidence and proves nothing in Lean.

## Free memory per GPU

`requires.free_memory_per_gpu_gib: 1` is an estimate from the tensor sizes, rounded up. The largest test is
`linear_residual/normal` (`M = 32`, `N = 48`, `K = 64`, FP32):

- inputs `x` 32·64·4 + `w` 48·64·4 + `b` 48·4 + `res` 32·48·4 = 26,816 B;
- output `y` 32·48·4 = 6,144 B;
- the float64 Torch reference on the same GPU adds at most twice that: (26,816 + 6,144)·2 = 65,920 B.

That is under 0.1 MiB. The rest is the CUDA context, torch and the TileLang JIT, well under 1 GiB, so the figure is
1 GiB. Shared occupancy, untimed, one GPU.

## Reproduction

CPU checks, from the repository root:

```sh
B=experiments/interp_gpu/batches/tilelang-nanogpt-fusion-001
python3 -B "$B/runner.py"
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

Judging a returned bundle, with the merged request commit:

```sh
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT" --format markdown
```

The judge requires the four positive cases to pass `interp.compare` against the Torch reference,
and both controls to write every cell and fail its 1e-2 gate.
