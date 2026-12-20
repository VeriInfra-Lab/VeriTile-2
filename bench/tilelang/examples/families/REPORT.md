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
original Python sources and entrypoints. No GPU execution, native
floating-point equivalence or performance result is claimed.
