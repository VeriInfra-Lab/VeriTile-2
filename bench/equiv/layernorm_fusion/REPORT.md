# LayerNorm fusion (V3.2, #250)

## What is compared

Each program launches one block per row. [FusedLayerNorm](../../examples/FusedLayerNorm/Kernels.lean)
supplies both complete sources. The baseline `twoPassLayerNormKernel` sums a
row and then sums squared residuals. `fusedLayerNormKernel` updates both
statistics in one Welford loop, then rereads the row to apply the affine
transform. The shared scalar count uses the source's explicit uint64
conversion. Both kernels use the same ε, feature vectors and BF16 store.

## Whole-grid result

[Exec.lean](Exec.lean) reuses the existing [per-block refinement](../../examples/FusedLayerNorm/Proofs/LegacyRealEquiv.lean).
`run_row` gives termination, a typed BF16 cell equation and a frame from
every initial state. For row values x, mean μ and population variance v, the
cell at feature j contains the model's BF16 rounding of
`(x[j] − μ) / sqrt(v + ε) * γ[j] + β[j]`. The proof collapses the explicit
cast and store using the rounding model's idempotence.

[Frames.lean](Frames.lean) checks the signed footprint inputs on the source
syntax and bounds the accesses through the actual rounded successor states,
including all iterations of the online loop. Each block reads only outside
`y` and writes only its own active row. The model uses distinct region names
for `x`, `γ`, `β` and `y`.

[Equiv.lean](Equiv.lean) proves `layernorm_grid` for any row count M,
`0 < N < 2^64`, `N ≤ stride`, any real ε and any `RoundingModel`. It includes
`BlocksIndependent` and `AllOrdersSucceed` for both launches and compares
**all** active typed cells with `GridEquiv.of_tiles`. `grid_readback` also
frames every gap between rows for every legal order. The judgment uses the
total memory and real arithmetic operations of `execR`. The two algorithms
compute their statistics in real arithmetic here. IEEE arithmetic can round
the intermediate results of the two passes and Welford's recurrence
differently. The quantifier over `RoundingModel` concerns only the BF16
output rounding. Hardware address bounds, speedup and compiler conformance
are outside this result.

## Witness and negative control

[Client.lean](Client.lean) applies the result to the original kernel
definitions. With width 2, stride 3, rows [−1, 1] and [2, 0], non-constant
per-column γ = [2, 4] and β = [3, 5], ε = 3 and exact rounding, both launches
write [2, 7] and [4, 3] and preserve the sentinel 9 at offset 2.
`missing_epsilon` substitutes ε = 0 in the fused source only. The first cell
becomes 1 instead of 2, ruling out whole-grid equivalence on that input. The
exact model and positive variance make this a numerical mismatch independent
of division by zero or rounding.

## Reproduction and GPU boundary

From the repository root, build the registered library target:

```sh
lake build EquivLayerNormFusion
```

The [V3.12 request](../../../experiments/interp_gpu/batches/v3-layernorm-001/batch.json)
runs the two [Python kernels](../../examples/FusedLayerNorm/FusedLayerNorm.py)
on the padded witness. The [harness](launch.py) converts the generated small
integers exactly to FP32 on the supplied device, launches two blocks with
`enable_fp_fusion=False` and leaves the BF16 output prefilled with 9.
We predict [2, 7, 9, 4, 3, 9] for both sides, including both padding cells.
[Client.lean](Client.lean) checks offsets 0–4. Offset 5 lies outside both
rows' write sets, so the frame in [grid_readback](Equiv.lean) preserves
its initial value. The [judge](judge.py) checks the BF16 sentinel and
compares both outputs to the exact bits copied by hand from the witness.
This is a CPU cross-check of pair agreement without an interpreter reference.
GPU execution is pending.

```sh
PYTHONPATH=scripts python3 -B bench/equiv/layernorm_fusion/judge.py BUNDLE --request-commit MERGED_SHA
```
