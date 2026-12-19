# K-L.4 · Softmax rows

These [TileLang kernels](kernels.py) follow the [selection](../SELECTION.md)
of [SoftmaxStable](https://github.com/VeriInfra-Lab/VeriTile/blob/3a0d07615a31b28e46ceff9660ce44351c425a73/bench/examples/SoftmaxStable/SoftmaxStable.py#L13-L33)
and [OnlineSoftmax](https://github.com/VeriInfra-Lab/VeriTile/blob/3a0d07615a31b28e46ceff9660ce44351c425a73/bench/examples/OnlineSoftmax/OnlineSoftmax.py#L14-L43).
Each of the four [native quotations](Kernels.lean) runs one serial CTA per
row. [Source.lean](Proofs/Source.lean) checks admission, fast math off,
complete specialization for symbolic M and B, and A3.6 tile calls in order.

## Results

[RealCorrect.lean](RealCorrect.lean) proves that every output lane j holds
the destination rounding of `exp(x[j]) / sum_k exp(x[k])`. The input is a
complete FP32 row of B elements starting at offset `i*B`. The output is a
distinct tensor at the same row offset. In each theorem the CTA completes
and every other global cell of rank zero is preserved.

| Source | Theorem | Operations | Output |
| --- | --- | --- | --- |
| `naive_softmax` | `naive_softmax` | exponentiate, sum, divide | BF16 |
| `stable_softmax` | `stable_softmax` | subtract the maximum before exponentiating | BF16 |
| `stableSoftmaxKernel` | `batch_softmax` | same maximum and sum as the shifted BF16 form | FP32 |
| `onlineSoftmaxKernel` | `online_softmax` | update local maximum and total, reread X and normalize | FP32 |

The [batch proof](Proofs/Batch.lean) executes the quotations' calls with
`TileOpCall.run reduceLibrary`. It uses [K-L.3 fragment_run](../reduce/Proofs/Fragment.lean)
to read back the A5.5 row maximum and exponential sum from their FP32
accumulators. Each reduction starts at lane zero, folds left over axis 1 of
the 1×B fragment, and clears the previous accumulator.

The [online proof](Proofs/Online.lean) identifies the local scalar pair after
every prefix with the Triton recurrence. The maximum updates to the larger
of the old maximum and the next input. The new total multiplies the old total
by the exponential of the change in shift, then adds the newly shifted term.
The proof uses [online_softmax_recurrence_eq_batch](../../../examples/OnlineSoftmax/Proofs/Real.lean)
at length B. All three shifted paths use
[naive_eq_stable](../../../../VeriTile/Triton/Math/Softmax.lean)
to cancel the shift before output rounding. Both mathematical denominators
and the final local denominator are strictly positive.

## Domain and limits

- The [per-CTA model](IO.lean) assumes a live rank zero, `i < M ≤ 2^31`,
  `0 < B < 2^31` and exactly the indicated FP32 input cells. The admitted
  TileLang [exponential primitive](../../../../VeriTile/TileLang/DSL/Expr.lean)
  is `T.exp2`. All four programs need an FP32-tagged model cell
  `Consts[0] = 1 / Real.log 2` to represent the exact real base conversion.
  Only the online form additionally reads `Consts[1] = ⊥` for the initial
  negative infinity. Its local total starts at zero.
- The semantics are exact on the real carrier with an arbitrary
  `RoundingModel` at the final BF16 or FP32 store. The exact base conversion
  constant need not be representable in IEEE FP32. No floating-point
  reassociation, compiler or GPU equivalence follows.
- `runCTA` checks the bound program against the complete expected form,
  including both online loops, the rescaling expression and the output store.
  It models local scalar
  storage by a pair and serial stores using their disjoint pre-loop sources.
  It proves neither a general loop interpreter nor a grid scheduling theorem.

## Controls

[Check.lean](Check.lean) exercises all four forms on the nonconstant second
row `[0,1]` with previous outputs of 41. The final online total is strictly
less than two, while omitting rescaling would keep two unit contributions.
The admitted `missingRescale` quotation retains the empty tile-call list but
omits the multiplication. It fails the bound-program check and cannot satisfy
`Writes` on that same row. Zero width fails the launch guard. This file audits the axioms and reports
the trust dependencies of all four public results.

Run `python3 -B bench/tilelang/examples/softmax/check_correspondence.py`
to compare each complete Python function AST with its quotation. Twelve
mutations are applied separately to each side, covering dtype, reduction
operands, normalization, both input passes and local updates. The test
parses the source without importing TileLang.

## Proof reuse for E.4

Run `lake env lean bench/tilelang/examples/softmax/Reuse.lean` after
building the examples. [Reuse.lean](Reuse.lean) follows theorem bodies
from the four real-output results on each side. It checks that both
dependency sets actually reach `naive_eq_stable` and
`online_softmax_recurrence_eq_batch`. Dropping the TileLang online
result from the roots makes the second check fail.

The build output gives the authoritative counts for the current proof bodies.
The unit is a module and source line from a
theorem name through the end of its proof, counted once even if multiple
roots reach it. This includes intermediate lines within a proof. The
traversal is restricted to the two Triton softmax examples, the TileLang
softmax and reduction examples, and `VeriTile.Triton.Math`. Definitions,
imports alone, declarations without source ranges and general framework
lemmas outside those modules do not contribute. This is the local input
for [#267](https://github.com/VeriInfra-Lab/VeriTile-2/issues/267).
It does not measure project-wide reuse.
