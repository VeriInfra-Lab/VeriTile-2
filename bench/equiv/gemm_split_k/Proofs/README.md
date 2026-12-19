# GEMM and split-K GEMM (V3.3, #251)

## The compared launches

[Kernels.lean](../Kernels.lean) transcribes the three FP32 Triton functions in
[gemm_split_k.py](../gemm_split_k.py). We use contiguous row-major arrays
`A[M,4]`, `B[4,N]` and `C[M,N]` in separate regions. Each launch starts with
the same C. For positive M and N, program coordinate j names row `j // N`
and column `j % N`. Both programs compute C ← C + A B. The GPU cases zero
C before each launch.

| Kernel | Grid | Updates per C element |
| --- | --- | --- |
| `gemmKernel` | (M N, 1) | One store after four additions to the initial C |
| `splitKernel` | (M N, 2) | Two atomic adds, for K lanes (0,1) and (2,3) |
| `nonAtomicKernel` | (M N, 2) | Two plain load/add/store sequences |

[Orders.lean](Orders.lean) projects an arbitrary legal order to each output
address. Each program uses the memory left by the previous program. The
projection proves that exactly the two orders of the two partials are
possible at a split output. It assumes no independence between those writes.

## Results and limits

- [RealCorrect.lean](../RealCorrect.lean). `gemm_grid_equiv` proves
  [GridEquiv](../../../../VeriTile/Equiv/Judgment.lean) and successful execution
  for every legal block order. The observation is the complete array of M N
  real C values after the launch. `split_is_gemm` connects this result to the
  sum over `Fin 4`. The algorithm erasure computes in exact reals. Its
  FP32 arithmetic has no explicit narrowing site.
- [FPEquiv.lean](../FPEquiv.lean). `gemm_splitK_fp32` executes both
  ComputeKernels with the structural interpreter in arbitrary legal orders.
  It derives `TermEq rules` at every output using the collaborator's
  [reported rules](../../../../VeriTile/Triton/Float/ReportedAdmission.lean)
  `fp32_add_assoc` and `fp32_add_commute`. The latter exchanges whole partials
  in the reverse order. Each needs its own `EvidenceValidated` premise.
  `fp32_cell` exposes this dependence to the FP auditor. The explicit backend
  reads existing FP32 values unchanged and selects ordinary FP32 addition for
  the arithmetic part of the discarded-result atomic. This is a model choice.
  The conclusion gives no claim of bitwise identity, actual atomic rounding,
  absence of flush-to-zero, global error bound or measured speedup. The
  reduction order is represented here only by the term tree of this fixed
  K = 4 two-partial split; this does not answer #17.
- [Interleaving.lean](Interleaving.lean). The signed block evaluator runs
  one complete block at a time. `serial_nonAtomic` proves it cannot detect
  lost updates here. `LostUpdate.not_distEquiv` instead uses the signed
  [distributed execution](../../../../VeriTile/Dist/Exec.lean). On the 1×1
  output with A = (1,1,3,3), B all ones and C zero, each of the two actors
  completes a plain load of C before either stores. The store segment runs
  the actual non-atomic kernel with the captured C value and immutable A and B.
  This fixture-specific embedding delays the input reads to that replay.
  It refutes equivalence at completion, with C first 2 then 6, versus the
  one-actor original's 8. `atomic_control` reads 8 under either atomic block
  order. There is no claim of a general concurrent lowering or hardware run.

## Reproduction

From the repository root, build the registered library target and run the
compiled sorry and local correspondence/judge checks:

```bash
lake build EquivGemmSplitK
python3 -B scripts/check_test_sorry.py --compiled bench.equiv.gemm_split_k.{Kernels,Proofs.Orders,RealCorrect,Proofs.Interleaving,FPEquiv}
PYTHONPATH=.:scripts python3 -B bench/equiv/gemm_split_k/judge.py
```

The last command compares the three bodies and call signatures, checks that
removing the RMW breaks correspondence, regenerates all six input hashes and
checks that returning only initialized zeros fails on each shape.

## GPU agreement pending (#260)

The [protocol-v1 request](../../../../experiments/interp_gpu/batches/v3-split-k-001/batch.json) prepares one pair for
each of 1×1, 3×5 and 32×17, with K = 4. It disables FP fusion. Both harnesses zero C before launching. We predict all 560 cells will agree with their peers and the CPU dot products within the repository tolerance `0.01 + 0.01 * abs(reference)`. Atomic accumulation can round differently from left-to-right addition. Bit identity is diagnostic only. The coordinator
announces the merged request and evaluates the returned bundle with

```bash
PYTHONPATH=.:scripts python3 -B bench/equiv/gemm_split_k/judge.py BUNDLE --request-commit MERGED_SHA
```

[The judge](../judge.py) uses the repository's agreement comparator, then
compares against an independent CPU dot product rounded to FP32 at output.
That cross-check can catch both kernels returning their initialized zeros.
A separate interpreter reference and actual GPU results are still missing.
