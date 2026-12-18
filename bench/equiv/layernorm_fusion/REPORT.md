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
definitions. With width 2, stride 3, rows [−1, 1] and [2, 0], constant γ = 2,
β = 3, ε = 3 and exact rounding, both launches write [2, 4] and [4, 2] and
preserve the sentinel 9 at offset 2. `missing_epsilon` substitutes ε = 0
in the fused source only. The first cell becomes 1 instead of 2, ruling out
whole-grid equivalence on that input. The exact model and positive variance
make this a numerical mismatch independent of division by zero or rounding.

## Reproduction and GPU boundary

From the repository root, build the reused proofs and run the four modules
in dependency order.

```sh
lake build bench.examples.FusedLayerNorm.Proofs.LegacyRealEquiv VeriTile.Equiv.Grid VeriTile.Dist.Meta.PrintTrustAssumptions
dir=bench/equiv/layernorm_fusion
mkdir -p ".lake/build/lib/lean/$dir"
for part in Exec Frames Equiv Client; do
  lake env lean -o ".lake/build/lib/lean/$dir/$part.olean" "$dir/$part.lean" || exit 1
done
```

The V3.12 agreement run is pending in the separate GPU batch. It should use
the two matching [Python kernels](../../examples/FusedLayerNorm/FusedLayerNorm.py)
with FP32 inputs, BF16 output, `enable_fp_fusion=False`, a two-block grid and
the padded witness above. Compare every active cell with both the peer and
the expected value, and check the padding separately. This run will be
empirical evidence for that concrete case.
