# DL-72 removal plan for the upstream port

[#2262](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2262) tracks the inventory for
[#1752](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1752). The owner grouped these
changes into **one sign round before the FP redo**. The steps below describe the order
within that round. This inventory makes no change to the interpreter or signatures.

## Dispatch and client changes

Compare the two numerical pairs of Git blobs in [the deviation register](UpstreamTritonDeviations.tsv).
The fork and upstream columns below describe the actual bodies. The affected root sets
S and I are listed below.

| Order | File and site | Fork dispatch | Upstream form to restore | Impact |
| --- | --- | --- | --- | --- |
| 1 | [Structural.lean](../../VeriTile/Triton/Float/Structural.lean), `FP.Structural.numeric`, FP16 and BF16 branches | Direct `M.binary p d op` | `narrowBinary M p d op` widens both operands to FP32, applies the FP32 operation, then casts back to d | S. `numeric_fp16`, `numeric_bf16`, `source_product` |
| 1 | Same file, `numericLt`, `numericLe`, `numericEq`, both narrow branches of each | Direct comparison at d | `narrowCompare M p d` with `M.compareLt`, `M.compareLe` or `M.compareEq` at `.real` (FP32) | S. `compare_narrow` |
| 1 | Same file, `evalOp` on `.negFloat` | `M.unary p (.neg dtype)` | `floatNegate` computes literal zero minus the operand, via `narrowBinary` at narrow types. A sign-bit flip gives a different answer at positive zero. | S. `typed_neg_execution`, `single_runtime_negation`, `negates_positive_zero`, `negates_negative_zero` |
| 1 | Same file, `evalOp` on `.maximumFloat` | Direct `M.binary p dtype .max` | `floatMaximum` uses narrow binary lowering for the two narrow types and direct maximum otherwise | S. `maximum_narrow` and the maximum clients below |
| 1 | Same file, `evalOp` on `.minimumFloat` | Direct `M.minimum p dtype` | `floatMinimum` maps the optional FP32 minimum over widened operands and narrows the result at FP16 and BF16. Preserve absence of a minimum implementation. | S. `minimum_bf16` |
| 2 | [MaximumPrimitive.lean](../../VeriTile/Triton/Float/MaximumPrimitive.lean), `FP.Structural.evalOp_maximumFloat` | Statement exposes the direct maximum | Restore the upstream right-hand side using `floatMaximum` | Unsigned statement. Restore `typed_source_execution` and recheck `source_handles_both_nan_positions` in [FPMaximumPrimitive](../../tests/lean/FPMaximumPrimitive.lean). |

Restore the exact upstream blobs for steps 1 and 2 together. The Structural pair is
`83113e0e1` → `2f359e1ab` and the MaximumPrimitive pair is `1a1f10836` → `745c69cbe`.
Use the full IDs from the register for the comparison. Retire those two exceptions
only when the files match upstream.

3. Mirror all five dispatch changes in the executable interpreter. These are fork
   clients, with no independent upstream blob. Update [Numeric.lean](../../VeriTile/Interp/Numeric.lean)
   (`numeric`, `numericLt`, `numericLe`, `numericEq` and their `_lift` proofs) and
   [EvalOp.lean](../../VeriTile/Interp/EvalOp.lean) (`evalOp` on negation, maximum and
   minimum). This affects I. Reprove [evalOp_eq](../../VeriTile/Interp/Adequacy/EvalOp.lean)
   for arbitrary `CAlgebra` and [evalOp_bridge](../../VeriTile/Interp/Bridge/EvalOp.lean)
   for the real interpretation, including bottom. Direct and widened operations
   need not coincide for arbitrary algebras.
4. Restore [NarrowFloatLowering](../../tests/lean/NarrowFloatLowering.lean),
   [FloatNegativeScalar](../../tests/lean/FloatNegativeScalar.lean) and
   [FPIntegerConversionNeg](../../tests/lean/FPIntegerConversionNeg.lean) in both
   `FPFrontendRegressions` and `FinalRegressions` in both [root](../../lakefile.toml)
   and [library](../../library/lakefile.toml) builds. Keep their upstream expectations.
   Check the FP32 control `numeric_fp32` and both NaN argument positions as well.
5. Recount the full dependency closure on the proposed removal head, compare each
   changed definition and statement with the owner's package, and send any changed
   statement text back for approval. The coordinator handles signing and the gate.
   Keep DL-73's low-precision restrictions separate.

## Temporary TopK deviation

The [owner approved](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2262#issuecomment-7881120560)
the [TopK change](https://github.com/VeriInfra-Lab/VeriTile-2/commit/84e8541d03e01e91eb920148de1a4ab313318a17)
for `Compute.lean` alone. The upstream port refused a kernel that the pinned Triton 3.7.1 accepts.

| Site | Evidence | Revert condition |
| --- | --- | --- |
| TopK comparison at `above < top_k` | CPU compilation to PTX with pinned Triton 3.7.1 at three sizes. No GPU run. | Restore the exact port once upstream fixes the comparison check. |

Track this case in [the fork's collection #1705](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1705).
The [owner decision](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1752#issuecomment-7881120390)
holds upstream submission, so there is no upstream issue linked for this case.
Watch [the comparison check at revision `738ec345`](https://github.com/VeriInfra-Lab/VeriTile/blob/738ec345b9a4f0af176cb37884dfef992fa443a5/VeriTile/Triton/DSL/Expansion/Compute.lean#L1135-L1145).
Before reverting, test the exact proposed port on the original quotation and
the positive and negative controls below.

The temporary deviation changes
`expandCmp` in [Compute.lean](../../VeriTile/Triton/DSL/Expansion/Compute.lean)
from upstream blob `5ebc904b77d643b28220f9cc7dbe4079e1aa2240` to
`b207c81a71c9c380caaea310922df156ac619d81`. In either operand order,
a typed FP32 value and a real carrier with explicit FP32 compute precision
are compared at FP32. The original TopK quotation otherwise fails to
elaborate at `above < top_k`.

The [comparison control](../../tests/lean/dist/TopKComparisonControl.lean)
checks both operand orders, the resulting cast in the forward order, and
the pointer and FP64 refusals. Its FP64 cases bound the current exception.
Triton promotes those operands. Reassess the refusal expectations if an
upstream fix adds promotion beyond FP32.

Before the dependency recount in step 5, check an exact upstream replacement
against both operand orders, confirm rejection of a genuine type mismatch,
and rebuild `NanoGPTGenerateTopK`, including
`filter_grid` and the tie cases. Compare with [the Triton 3.7.1 compilation](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1752#issuecomment-7871759500)
at (V, BLOCK_V) = (1, 1), (7, 8), (50257, 65536). The evidence is FP32
comparison in TTIR and successful PTX generation on CPU. GPU execution is
unverified. Return the file to the exact-port register only once the
replacement passes those checks. This is a change to quotation expansion,
so compare regenerated client declarations separately from the S and I
runtime dependencies below.

## Family A1 fixture impact of the port

[Main.lean:5068](../../VeriTile/Triton/DSL/Expansion/Main.lean#L5068) calls
[`fp32AssignedLiteral` at Common.lean:976](../../VeriTile/Triton/DSL/Expansion/Common.lean#L976).
It materializes `sqrt_2_over_pi` as the FP32 value
0.7978845834732056 before the binary64 carrier runs. The former fixture
used 0.7978845608028654 directly. This is intended source elaboration,
independent of the temporary narrow-operation exceptions above. Keep
this rounding when retiring those exceptions.

For [GEGLU forward](../../experiments/interp_gpu/specs/A1/geglu_tanh_triton.json),
the first difference at `c[0]` is −0.20085684955120087 (`0xbe4dad6b`) →
−0.20085683465003967 (`0xbe4dad6a`). The second word changes from
`0x3e1dfd26` to `0x3e1dfd25`. The other three words are unchanged.
For [GEGLU backward](../../experiments/interp_gpu/specs/A1/geglu_tanh_triton_bwd.json),
`b[0]` changes from −0.05021421238780022 (`0xbd4dad6b`) to
−0.05021420866250992 (`0xbd4dad6a`). Index 1 changes from `0x3e1dfd26`
to `0x3e1dfd25` as in the forward result. No other word changes, including
all of backward `a`. An in-memory probe of the
[independent generator](../../tests/interp/fixtures/family_a1.py) rounding
only the assigned constant reproduced every byte of the interpreter outputs.
See the [scope decision](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1752#issuecomment-7871244492).

## NanoGPT fusion negative control 1B

Both bias branches of [the quoted kernel](../../bench/equiv/nanogpt_fusion/Kernels.lean#L129)
assign the two [Python ratios](../../bench/equiv/nanogpt_fusion/kernels.py#L17)
before the cubic tanh calculation. The port folds each ratio to FP32 at
assignment. The exact values of those rounded coefficients are

| Assignment | Python expression | FP32 value as a rational |
| --- | --- | --- |
| `cConst` | `7978845608028654.0 / 10000000000000000.0` | `6693141 / 8388608` |
| `kConst` | `44715.0 / 1000000.0` | `12003091 / 268435456` |

The previous decimal formula disagrees already at input 1. The unsigned
[execution formula](../../bench/equiv/nanogpt_fusion/Exec.lean) uses the
rounded pair. Keep these constants when removing the dispatch deviations.
Recheck `fusedLinearTanhGelu_exec` and the input-7 non-equivalence witness
`neg_pair1_tanh_gelu_not_equiv` in `EquivNanoGPTFusion`. The positive
fusion claims and the final non-equivalence statement stay unchanged.

## Affected signed roots

Line numbers refer to [FrozenStatements.tsv](FrozenStatements.tsv) at
`77b6008fe`. The ordered keys are unchanged since the inventory at
`01e4ecbbc`. A changed definition fingerprint can affect multiple roots without
changing their statement hashes. Exposure does not imply a different result on a
particular input. Each set is shared by all four numeric dispatchers and the
corresponding `evalOp`.

| Set | Frozen lines | Root family |
| --- | --- | --- |
| S and I | 9 | `Interp.interp_eq_structural_exec` |
| S | 10 | `Interp.bridge_exec` |
| S | 108–109, 116–117, 158 | Grid and distributed single-rule judgments and cell variants, reduction reorder |
| S | 163, 166, 377–378 | T05 BF16 source model and ordered launch, both reaches |
| I | 191–194, 197–200 | T06 full host and shard barrier, including negative controls |
| I | 241–246 | T06 admitted shard and whole grid, including negative controls |
| I | 353–356, 395 | T06 node-grid admission, delivery, implementation, S7 and ordered admission |

S has 11 roots and I has 20. The union has 30. This tally combines the
[405-row port inventory](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1752#issuecomment-7861435692)
with a read-only check of the 31 later registrations (lines 414–444) at
`01e4ecbbc`. None of those 31 reached any of the ten definitions. The first
inventory spans multiple port commits. Repeat on the final removal base before
signing. To reproduce, use the read-only
`elaborate` result from [check_frozen_statements.py](../../scripts/check_frozen_statements.py).
For each namespace `VeriTile.Triton.FP.Structural` and `VeriTile.Interp`, look up
`numeric`, `numericLt`, `numericLe`, `numericEq` and `evalOp` in the returned
definition-to-root map, then join each root by qualified name to the table.
These are current dependencies. The restored helpers can add new dependencies
when the change is actually made.
