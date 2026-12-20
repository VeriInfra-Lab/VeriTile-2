# When does an ordinary grid merge agree with execution?

Decision requested in [#2](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2).
Keep the signed snapshot relation and add a separate certificate for execution
in any serial order of whole programs. A client claiming order independence
should supply that certificate or a direct execution proof.

## What a launch proves today

[GridFrames and GridLaunchedOrdinary](../VeriTile/Triton/Launch/Composition.lean)
execute each program independently from the same initial memory, with its own
grid index. Pairwise disjoint writes let `mergeFrames` select one final cell
per owner and retain the initial memory elsewhere.
[ExecFrame](../VeriTile/Triton/Memory/Frame/Kernel.lean) bounds the cells
that **change**. Its frame equation alone cannot detect a store of the
original value. There is no obligation to preserve another program's inputs.

`Kernel.LaunchCorrect` gives an ordinary merge witness with the requested
output values. Even an assertion about **every** such merge leaves open
whether a serial execution can produce it. Read the
[Adam update](../bench/examples/AdamUpdateGridLaunch/Proofs/Real.lean)
and [four linear grids](../bench/nanogpt/linear/triton/Grid.lean) in this
sense. The same qualification follows an ordinary witness through
[AlgorithmStage.Runs](../VeriTile/Triton/Memory/AlgorithmProgramIO.lean).
A separate order-independence proof can justify a stronger claim.

## Two cells and two programs

Start with `x = y = 0`. Program 0 sets `x := y + 1`. Program 1 sets
`y := x + 1`. Their write sets are disjoint. The snapshot merge returns
`(1, 1)`. Neither serial order yields it. The following executable arithmetic
model checks both orders and a control with independent reads.

```python
def outcomes(p, q):
    s = (0, 0)
    merged = (p(s)[0], q(s)[1])
    return merged, q(p(s)), p(q(s))

p = lambda s: (s[1] + 1, s[1])
q = lambda s: (s[0], s[0] + 1)
assert outcomes(p, q) == ((1, 1), (1, 2), (2, 1))
assert outcomes(lambda s: (1, s[1]), q) == ((1, 1), (1, 2), (1, 1))
assert outcomes(lambda s: (1, s[1]), lambda s: (s[0], 1)) == ((1, 1),) * 3
```

The middle test isolates a single read-after-write dependency. One order
matches and one does not. This model concerns serial whole-program orders.
It makes no assertion about a GPU interleaving.

## Proposed certificate

For each index `i`, let `Rᵢ` and `Wᵢ` be conservative read and write sets.
Use a common memory address space after alias resolution. Require the
following facts alongside the ordinary witness.

1. Its frame for `i` uses `Wᵢ`. For every memory agreeing with the initial
   memory on `Rᵢ`, execute with the original program-local inputs and index.
   The run must succeed, preserve all cells outside `Wᵢ`, and reproduce
   the initial run's values on `Wᵢ`. Cover actual reads and stores, including
   address, mask and control dependencies and stores of unchanged values.
2. For every ordered pair of distinct indices, require
   `Wᵢ ∩ (Rⱼ ∪ Wⱼ) = ∅`. This permits shared reads and a program's own
   in-place updates. Mere disjointness of output names cannot replace the
   cell test when buffers may alias.
3. Conclude that each permutation visiting every index once succeeds and
   its **memory** equals the merge. By induction, unvisited programs still
   see their initial read cells. The next replay therefore succeeds. Its
   frame preserves the earlier writes and leaves all remaining read cells
   unchanged. At the end, each written cell agrees with its unique owner,
   and every other cell agrees with the start.

The conclusion excludes arbitrary ordering of individual instructions,
atomic reductions and synchronization protocols. A kernel requiring ordered
communication needs a separate scheduling argument.

## Choices and reuse

| Option | Consequence |
| --- | --- |
| Extend `GridLaunchedOrdinary` in place | All constructors and clients would need a migration and a frozen dependency recount. Even the negative statements would refer to a changed relation. |
| Add the certificate beside it (recommended) | Preserve the existing claims. Forget the certificate to apply a snapshot theorem, and prove the serial bridge once. Each positive client still owes a certificate. |
| Infer disjointness from existing frames | Insufficient. The two-cell example already has valid frames. A future access collector can supply coverage evidence if it also handles control inputs and failed execution. |

For static footprints, [GridAccessFrame](../VeriTile/Equiv/Judgment.lean)
already supplies coverage, framing and successful replay across agreeing
memories. Use [Independent and final_cells](../VeriTile/Equiv/Grid.lean)
with success for every order, matching writes and the
[execR_triv](../VeriTile/Triton/Float/StepR.lean) bridge. The proposed
certificate only needs coverage on memories agreeing on the initial read
cells. This matters when the destination depends on input data.

[The #1551 swizzle result](../VeriTile/TileLang/UseSwizzle.lean)
`runGrid_swizzled_eq_of_disjointFootprints` uses the same cross-block
disjointness to commute total transitions. It compares two folds.
[Draft #2321](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2321)
proposes signing that result. It does not supply success for partial
execution or connect a fold to `mergeFrames`.

## Signed surface

[Statement keys](dist/FrozenStatements.tsv) at `05ef67588`. The scope here is
the transitive statement dependency on `Kernel.GridLaunchedOrdinary`.
A read-only walk of all 436 elaborated statement roots found these five
users. It follows types, definition bodies and inductive constructors,
excluding theorem proof bodies. It does not classify independent schedule
arguments in those bodies.

| Line | Declaration | Effect of a stronger witness |
| --- | --- | --- |
| 143 | [Embedding.forward_correct](../bench/nanogpt/embedding/triton/Forward.lean) | Proves existence and output for every merge. Use `_hOut` to separate output from the indices and both tables, then show read coverage and replay. |
| 144 | [Embedding.forward_fails_without_block](../bench/nanogpt/embedding/triton/Forward.lean) | The omitted lane retains its original value under any such witness. Forget the extra fields. |
| 146 | [Embedding.storeScatter_fails](../bench/nanogpt/embedding/triton/Negative.lean) | Its no-ordinary-launch conjunct also rules out the stronger witness. |
| 205 | [LocalHelpers.k7_grid_correct](../bench/dist/tutorials/T04/Proofs/LocalHelpers.lean) | Existence and output for every merge. Keep the bounded scatter inputs fixed via `hScatter`, use `_hDistinct` to exclude gather aliases, then reuse the destination permutation. |
| 206 | [LocalHelpers.k7_host_launch_correct](../bench/dist/tutorials/T04/Proofs/LocalHelpers.lean) | Carry that certificate through the host geometry specialization. |

K7 reads a scatter index to compute an output address. An arbitrary memory
can collapse distinct outputs onto one address, so an all-memory bound may
lose disjointness. Preserve the input-relative invariant instead.
Line 145 uses the atomic relation and line 204 is per program.
`Kernel.LaunchCorrect` itself has no frozen root in this census.
The existing [definition keys](dist/FrozenDefinitions.tsv) for
`ExecFrame`, `GridFrames`, `GridLaunchedOrdinary`, its constructor,
`GridWritesDisjoint` and `mergeFrames` stay unchanged.
