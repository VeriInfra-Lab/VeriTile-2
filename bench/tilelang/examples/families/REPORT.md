# Six TileLang real-result bindings

These are **restatements checked against the originals**. None of the
external contracts is imported. The [binding file](Bindings.lean) uses
logical, decoded inputs. The [offline checker](check_bindings.py) compares
its target expressions and selected input and output conditions to the
[VeriTileBench sources](https://github.com/VeriInfra-Lab/VeriTileBench/tree/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g).
Each family has the original IO and RealCorrect blobs in `reference/`.
The checker removes the three attribution lines and verifies each Git
blob ID. It specializes coordinate names, finite active columns and
per-head indexing before comparing the expressions. For each port the
checker also requires the corresponding source and local IO clauses.
It checks these specific mappings syntactically. It cannot prove
equivalence of two host validators or detect changes outside the mappings.

| Task | Proved in the real model | Gap to the full original contract |
| --- | --- | --- |
| A1 vector addition | `add_output` runs tiled windows in any CTA permutation, with arbitrary legal inner orders. It establishes every sum and the exterior frame on rank 0. | The host slice and copy into the result and the regional binding of potentially aliased input views are outside the proof. |
| A2 softmax | [`Softmax.outputs`](SoftmaxExecution.lean) executes the `row_softmaxProgram` statements for a nonempty row. It establishes all the FP32 output cells against the restated real targets, with and without the additive mask. `masked_pair` overwrites two negative sentinels. | The caller supplies decoded, dense FP32 views, both input rows and the real value of log₂(e). Host metadata, launch scheduling, other rows and the full memory frame are outside the result. |
| B1 matrix product | `product_output` specializes both input strides to the original contiguous layout. The unique logical writer's accumulator holds the full inner product after signed clear and GEMM calls. | Staging models the two load loops pointwise. Source execution of those loops, output stores, physical separation and tensor bounds are open. |
| B2 transpose | `transpose_output` executes the FP16 store from the quoted loop in any covering order and proves the transposed result and exterior frame. | The caller supplies the index frames and coverage. The wrapper's dimension checks and the compiler's iteration assignment are open. |
| C1 attention | [`AttentionExec.stored`](AttentionExecution.lean) computes one logical BF16 cell from the projected statements of `attentionProgram` in the real model. The proof covers all 96 dot terms, both packed scales and the online update across 64-key blocks, including a short tail. | The caller supplies a decoded head and tensor elements. Address binding to physical memory, full-grid safety and frame, and finite-precision conversions remain outside the proof. |
| C2 rotary | [`RotaryExec.outputs`](RotaryExecution.lean) executes the quoted inner loop at a decoded row and proves both column updates, including aliased views, conjugation, both layouts and cache fallback. It also covers the unrotated suffix. | The host supplies in-range decoded indices, the fixed or variable-length row selection, the input alias condition and suffix agreement. The outer metadata loads, other rows, the batch schedule and the complete tensor frame are open. |

For A2, `Softmax.code` takes the one-thread launch from `Alloc.parts`,
checks its two singleton fragment allocations and extracts its statements.
`Softmax.source` checks the entire extracted body, including the three
serial loop headers. `Softmax.execute` rebinds the column for each iteration
and runs the assignments with `Expr.step` and `Floats.real .triv`. Memory
persists across iterations. The two scalar temporaries in each body
are assigned before use and discarded at the iteration boundary.
`Softmax.row` connects the resulting cells to `runSoftmax` for every
active column. This is a row execution after host binding, with exact real
arithmetic. It does not invoke a compiler or model finite precision.

For C2, `RotaryExec.code` checks the grid and both loop headers. The
execution starts at a selected row after decoding the three metadata
assignments. `RotaryExec.step` runs all nine statements of a pair in
order with `Expr.step`. Both values come from the pre-store state.
`RotaryExec.row` links the full inner loop to `runPairs`. The in-place
example changes (1, 2, 3, 4, 5) to (2, −1, 4, −3, 5).

For C1, `AttentionExec.source` checks the launch, eight fragments,
guards, loops and copies. The projection binds tensor elements at the
matched indices to scalar names. It interprets clear as zero and runs
the ten arithmetic assignments with `Expr.step` under real semantics,
including first-key and first-block selection. `active_keys` relates
each active flattened key to its tile and lane. `online` connects the
projected reduction to `runOnline`. `stored` applies the BF16 store
conversion to the logical result. It does not execute a memory write.
In `tail_key` only the 65th key contributes, giving one in column 95.

Run `python3 -B bench/tilelang/examples/families/test_sources.py` and
`lake build TileLangFamilyExamples`. The CPU checks include a changed
target and a changed IO clause for each family, separate from the six
factory mutations. The [implementation notes](README.md) identify the
original Python sources and entrypoints. The Lean proofs above use exact
real arithmetic and establish no general floating-point equivalence or
performance claim; empirical `sm_90` GPU comparison evidence for the
landed Wave 1 kernels is recorded below.

## Wave 1 GPU evidence (`#2353`, `#2357`, `#2361`)

Three judged Protocol 1 `sm_90` (one NVIDIA H800 PCIe, CUDA 12.6, driver
`565.57.01`, Torch `2.9.1+cu126`) result bundles at request commit
`6e0da2bc70b106325a0993a20ca61a6a7db51425` (`6e0da2bc7`) provide
empirical evidence for the landed K-L.2 (`elementwise`) and K-L.6
(`families`) Wave 1 kernels (evidence only, with no ledger row change):

| Issue / Batch | Environment | `gpu-results` bundle | Judged verdict | Counts |
| --- | --- | --- | --- | --- |
| [#2353](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2353#issuecomment-7879328436) · [`tilelang-examples-001`](../../../../experiments/interp_gpu/batches/tilelang-examples-001/README.md) | `tilelang` (`35850c06875bcc84751417982bf7b4d662bafdbc`) | [`a2e46b8dc`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/a2e46b8dc0624a4c8601260d75a28783e955f4c9/results/tilelang-examples-001) (156 files, 373,709 bytes, 60 tensors) | `judge.py` exit 1 (`all_passed: False`); `check-platform` exit 0 | 31 entries: 30 agree with GPU Torch reference (21 `match_bit_identical` [all 15 K-L.2 including 3 negative controls, A1 x3, B2 x3], 9 `match_within_tolerance` [B1 x2, A2 x3, C1 x2, C2 `fixed_interleaved_conj_suffix` and `varlen_perbatch_int64`]), 1 `compile_rejected` (`families/rotary_transform/fixed_normal`, exit code 3); 0 value disagreements, 0 forbidden outcomes, 1 candidate under `#1709`. |
| [#2357](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2357#issuecomment-7879331212) · [`tilelang-examples-agree-001`](../../../../experiments/interp_gpu/batches/tilelang-examples-agree-001/README.md) | `tilelang` (`35850c06875bcc84751417982bf7b4d662bafdbc`) | [`9f93267bc`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/9f93267bc62e4b926e6bf03aacbc85adbf1f59ea/results/tilelang-examples-agree-001) (38 files, 18,803 bytes, 14 tensors) | `judge.py` exit 0 (`Passed: True`, `reference_requested: False`); `check-platform` exit 0 | 7/7 K-L.2 original-vs-variant TileLang pairs agree bit-identically with 0 footprint differences, 0 value disagreements, 0 forbidden outcomes, 0 candidates. |
| [#2361](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2361#issuecomment-7879332504) · [`tilelang-examples-triton-001`](../../../../experiments/interp_gpu/batches/tilelang-examples-triton-001/README.md) | `triton` (`3.5.1`) | [`bcecc98a1`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/bcecc98a1d9f7fde99d344c920f8bba467a318bd/results/tilelang-examples-triton-001) (143 files, 337,619 bytes, 56 tensors) | `judge.py` exit 0 (`All passed: True`); `check-platform` exit 0 | 28/28 entries agree with GPU Torch reference (21 `match_bit_identical`, 7 `match_within_tolerance`, including Triton `families/rotary_transform/fixed_normal`); 0 value disagreements, 0 forbidden outcomes, 0 candidates. |

**Cross-front-end pair (Triton `#2361` vs TileLang `#2353`, 28 paired
entries on byte-identical inputs):** the paired judge exits 1 (`All agreed:
False`) with 18 `agree_bit_identical` (all 12 K-L.2 pairs, A1 x3, B2 x3),
9 `agree_within_tolerance` (B1 x2, A2 x3, C1 x2, C2
`fixed_interleaved_conj_suffix` and `varlen_perbatch_int64`), and 1
`tilelang_compile_rejected` (`families/rotary_transform/fixed_normal`),
with 0 value disagreements between Triton and TileLang.

## Candidate compile refusal: `families/rotary_transform/fixed_normal` (`#2363`, `#1709`)

- **Status under `#1709`:** **candidate** (not self-confirmed; no `#1709`
  finding class assigned; no ledger row change).
- **Classification:** **TileLang compiler limitation on CUDA C++ code
  generation** (omitted C/C++ keyword reservation for `signed` in the
  pinned TileLang/TVM backend), with the companion **front-end admission
  boundary** that `VeriTile.TileLang.sourceIdentifier` checks Python/TileLang
  identifiers rather than C/C++ keywords unescaped by TileLang's CUDA
  emitter. It is **not** a harness or quotation defect, and **not** a
  numerical disagreement, so no superseding `tilelang-examples-002` batch
  is issued.
- **Recorded TileLang / `nvcc` error text** (verbatim from `gpu-results`
  [`a2e46b8dc:results/tilelang-examples-001/families/rotary_transform/fixed_normal/stderr.log`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/a2e46b8dc0624a4c8601260d75a28783e955f4c9/results/tilelang-examples-001/families/rotary_transform/fixed_normal/stderr.log),
  with temporary build paths omitted):

```cuda
extern "C" __global__ void main_kernel(const float* __restrict__ Cos, float* __restrict__ Out, const float* __restrict__ Sin, const float* __restrict__ X) {
  for (int row = 0; row < 8; ++row) {
    for (int left = 0; left < 16; ++left) {
      float a = X[((((((int)blockIdx.x) * 512) + (row * 64)) + (((int)blockIdx.y) * 32)) + left)];
      float b = X[(((((((int)blockIdx.x) * 512) + (row * 64)) + (((int)blockIdx.y) * 32)) + left) + 16)];
      float co = Cos[((row * 16) + left)];
      float signed = Sin[((row * 16) + left)];
      Out[((((((int)blockIdx.x) * 512) + (row * 64)) + (((int)blockIdx.y) * 32)) + left)] = ((a * co) - (b * signed));
      Out[(((((((int)blockIdx.x) * 512) + (row * 64)) + (((int)blockIdx.y) * 32)) + left) + 16)] = ((a * signed) + (b * co));
    }
  }
}
```

```text
tvm_kernels.cu(24): error: invalid combination of type specifiers
        float signed = Sin[((row * 16) + left)];
        ^

tvm_kernels.cu(24): error: expected an identifier
        float signed = Sin[((row * 16) + left)];
                     ^

tvm_kernels.cu(25): error: type name is not allowed
        Out[((((((int)blockIdx.x) * 512) + (row * 64)) + (((int)blockIdx.y) * 32)) + left)] = ((a * co) - (b * signed));
                                                                                                               ^

tvm_kernels.cu(26): error: type name is not allowed
        Out[(((((((int)blockIdx.x) * 512) + (row * 64)) + (((int)blockIdx.y) * 32)) + left) + 16)] = ((a * signed) + (b * co));
                                                                                                           ^

4 errors detected in the compilation of ".../tvm_kernels.cu".
```

- **Root-cause trace and offline reproduction:**
  1. [kernels.py](kernels.py)`#L150` (and its AST-verified Lean quotation
     [Kernels.lean](Kernels.lean)`#L165`, executed by
     [RotaryExecution.lean](RotaryExecution.lean)`#L60`) binds the valid
     Python local variable `signed = T.if_then_else(Conjugate, -sn, sn)`.
     `runner.py` invokes `fam_mod.rotary(...)` with the exact pinned
     signature and arguments, so neither the harness nor the quotation
     deviates from the verified source.
  2. In `fixed_normal` (`varlen=False`, `per_batch=False`,
     `interleaved=False`, `conjugate=False`, `fixed=8`, `shift=0`,
     `rows=16`), `row + shift < Rows` folds statically to true and
     `T.if_then_else(False, -sn, sn)` folds to `Sin[(row * 16) + left]`,
     which is used twice and retained as a TIR `BindNode` with `name_hint`
     `"signed"`. In the two passing rotary cases
     (`fixed_interleaved_conj_suffix` and `varlen_perbatch_int64`), both
     have `conjugate=True` and `per_batch=True` (inferred: `-sn` does not
     materialize a `float signed` declaration in the emitted CUDA; their
     generated CUDA is not included in the bundle).
  3. At pinned `tile-ai/tilelang@35850c06` (`3rdparty/tvm` submodule
     `TileLang/tvm@0215a96c`),
     [`CodeGenC::ReserveKeywordsAsUnique()`](https://github.com/TileLang/tvm/blob/0215a96cba91eabac903afa4ec1e42c99257e4c3/src/target/source/codegen_c.cc#L49-L78)
     reserves `"unsigned"` (line 58) and 25 other C keywords (26 keywords in
     total, plus `"_"`) but omits `"signed"`, and
     [`CodeGenTileLangCUDA::ReserveKeywordsAsUnique_()`](https://github.com/tile-ai/tilelang/blob/35850c06875bcc84751417982bf7b4d662bafdbc/src/cuda/codegen/codegen_cuda.cc#L422-L602)
     adds only CUDA math symbols. Consequently
     [`CodeGenC::VisitStmt_(const BindNode*)`](https://github.com/TileLang/tvm/blob/0215a96cba91eabac903afa4ec1e42c99257e4c3/src/target/source/codegen_c.cc#L1066-L1081)
     calls `AllocVarID` and emits `float signed = ...;`, which `nvcc
     -arch=sm_90a -std=c++20` rejects.
  4. Offline reproduction without a GPU or local `tilelang` installation:
     compiling the emitted `main_kernel` body above (with stub definitions
     for `__global__`, `__restrict__`, and `blockIdx`) with
     `g++ -x c++ -std=c++20 -fsyntax-only` reproduces the C++20 parse
     rejection on `float signed = Sin[((row * 16) + left)];` (`expected
     unqualified-id before '=' token`), whereas renaming only `signed` to
     a non-keyword identifier compiles cleanly with exit 0.
- **Stated boundary:** `VeriTile.TileLang.Program.accepted`
  ([Accepted.lean](../../../../VeriTile/TileLang/DSL/Accepted.lean)`#L19-L26`)
  checks Python/TileLang source syntax only and does not reject valid
  Python local names (such as `signed`) that collide with C/C++ keywords
  omitted from `tile-ai/tilelang@35850c06`'s CUDA code generator. Under
  the pinned toolchain, compiling C2 `rotary` with `Conjugate=False` and
  statically in-range rows hits this codegen keyword-reservation limit on
  `sm_90`; this boundary does not affect the real-arithmetic proof in
  [RotaryExecution.lean](RotaryExecution.lean) or the two other C2 GPU
  cases (`fixed_interleaved_conj_suffix` and `varlen_perbatch_int64`),
  which compiled and matched the GPU Torch reference and Triton on H800.
