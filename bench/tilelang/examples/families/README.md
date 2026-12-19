# TileLang originals by I10.1 family

[Selection](../SELECTION.md) and [assignment](../../../../experiments/interp_gpu/specs/ASSIGNMENT.tsv)
agree for all six original entrypoints. The assignment has 183 rows. The
comparison kernels are outside [#233](https://github.com/VeriInfra-Lab/VeriTile-2/issues/233).
The independent contract references below are from
[VeriTileBench at 39f6669cd](https://github.com/VeriInfra-Lab/VeriTileBench/tree/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g),
inspected 2026-12-19. See the [binding report](REPORT.md) for the checked restatements and gaps.

## What the statements cover

| Family and original | Specialization and mathematical target | Evidence and remaining boundary |
| --- | --- | --- |
| A1 [vector_addition](../../../tritonbench_g/vector_addition/vector_addition.py) | Flat contiguous FP32. Intersect each original 1024-lane window with the active interval before dispatch. An empty input launches nothing. | [MaskedAdd](MaskedAdd.lean) proves mask equivalence, coverage, success, sums and the frame for the existing [tiled implementation](../elementwise/Correct.lean) at each window, for arbitrary thread assignment and loop permutation. [Schedules](Schedules.lean) composes those CTA runs over any permutation of the full grid and proves the sum and global frame, including empty inputs. It models the sliced output directly. The host copy from the temporary is separate. |
| A2 [softmax_triton3](../../../tritonbench_g/softmax_triton3/softmax_triton3.py) | FP32 last-axis rows with positive width when launched. With no mask, bind the input also to the unused mask slot. Scan only active columns. Apply the additive mask after subtracting the row maximum. Supply exact 1/log(2) under real semantics. | [Reduction](Reduction.lean) proves the serial denominator positive and the output equal to the unshifted normalized exponential, for either mask choice. No bottom-valued padding is reduced. |
| B1 [matmul_triton1](../../../tritonbench_g/matmul_triton1/matmul_triton1.py) | FP32 rectangular inputs. The host binds all six strides, spans and the 32-wide block geometry. K may be zero. Input padding is zero and both output bounds are checked. | [Gemm](Gemm.lean) uses the signed admission test and read theorem to propagate a partial dot through one staged tile. [Arithmetic](Arithmetic.lean) proves that the final padded sum equals the full K dot. [Product](Product.lean) proves admission for every CTA, models staging pointwise and runs the signed clear and GEMM contracts through all K tiles. Each output has a unique logical writer whose accumulator holds the full strided dot. Physical output strides, the final store and the transition from the source loops to staging remain separate. |
| B2 [matrix_transpose](../../../tritonbench_g/matrix_transpose/matrix_transpose.py) | One FP16 tile. Both dimensions are powers of two and the product is at most 2²⁰ in the original host. | [Check](Check.lean) recovers the store from the actual parallel loop. [Layout](Layout.lean) proves the expression step at every coordinate, flat address inversion, bounds and the aggregate write contract with frame. [Schedules](Schedules.lean) executes that store in any covering order and proves the same output and frame. The host must supply the index frames. |
| C1 [attention_fwd_triton2](../../../tritonbench_g/attention_fwd_triton2/attention_fwd_triton2.py) | Flatten batch and head, keep 96 active dimensions, packed scales every 128 queries and 64 keys, FP16 weight, value and partial accumulators and BF16 output. Skip padding. | [Reduction](Reduction.lean) proves the serial 96-term score and first-block initialization followed by the online block invariant give normalized base-2 attention. Rounding is erased. No empty launch reads a first key. |
| C2 [rotary_transform](../../../tritonbench_g/rotary_transform/rotary_transform.py) | Fixed or cumulative starts, scalar or per-batch offsets, int32 or int64 metadata, both pair layouts, either sign, FP32 and identity fallback. The caller preserves the suffix in place or copies it before dispatch. | [Rotary](Rotary.lean) proves the in-place and separate-output sequential updates read fresh pairs and reduce to the same row result under the alias condition. [Layout](Layout.lean) proves pair inverses and the suffix result. Metadata is already decoded. |

## Reproduce and interpret

From the repository root, run
`python3 -B bench/tilelang/examples/families/test_sources.py` for source identity,
AST round trips, six mutations and active-window edges. The Python sources
are [kernels.py](kernels.py) and [the reused A1 implementation](../elementwise/kernels.py).
The Lean entrypoints are in [Kernels](Kernels.lean) and
[the A1 quotations](../elementwise/Kernels.lean). The executable checks
inspect binding, signatures, launch contexts, loops and tile operators at
concrete sizes. These checks do not turn an arithmetic lemma into a
whole-program proof.

The proofs use real values. They give no device result, timing, precision
agreement, or rounding-error bound. The independent host checks and full
source-to-IO execution connections are still open. In particular, no claim
is made that a masked access is safe solely because its contribution to a
sum is zero, or that every admitted call can be compiled for a GPU.
