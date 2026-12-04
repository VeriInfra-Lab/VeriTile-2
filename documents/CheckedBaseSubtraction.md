# Base Triton natural subtraction

Use `import VeriTile.Interp.CheckedQuotation` and `checked_base_triton` around a
base source quotation at the point where a fork client accepts a kernel.
The original elaborator still resolves casts, pointer operands and dtypes.
The check visits the resulting typed kernel, including compute-only nodes,
loop bounds, masks, offsets and nested bodies. It returns the same kernel
when the check succeeds. An open or opaque operand that prevents inspection
produces a diagnostic.

The check accepts natural subtraction in two circumstances.

- For a scalar subtraction of two natural constants or parameters, the
  local context must contain a proof of the exact operand ordering
  `right ≤ left`. For the natural address `x + (blockSize - 3)` in
  `naturalOffset`, `3 ≤ blockSize` supplies this evidence. For the scalar
  arithmetic fixture, the public builder requires `b ≤ a`. The two unrestricted counterexamples,
  count zero and operands 2 and 5, fail at the original builder calls.
- For the complete broadcast expression `B - 1 - arange(0, B)`,
  `reversedIndices_exact` proves that evaluation agrees with signed
  subtraction on every active lane. `Fin 0` has no lanes. Both production
  RowWiseSum builders use the checked entry. Changing the offset to two
  removes the exemption.

The check refuses three kinds of node wherever they occur, because the
evaluator maps a negative value to 0 at each of them
([#953](https://github.com/VeriInfra-Lab/VeriTile-2/issues/953)):

- signed-to-natural conversion (`castIntToNat`, `Int.toNat`);
- natural pointer subtraction (`ptrSub`);
- block-pointer advance (`advanceBlockPtr` and `advanceBlockPtrDyn`), whose
  per-axis offset is `((offset : Int) + delta).toNat`.

For example, the source address `x + blockSize - 3` at `blockSize = 2`
would read `x[0]` instead of the out-of-bounds `x - 1`, and
`tl.advance(ptr, [-1, 1])` from `(0, 0)` would pass the boundary check and
read `X[1]` where Triton pads. Write a signed offset as a natural
expression, for example `x + (blockSize - 3)`, so the scalar ordering
evidence `3 ≤ blockSize` applies. Write a pointer-register subtraction such
as `p - 2` as the base plus a natural offset, for example
`x + (B - 3) + tl.arange(0, 4)` with `3 ≤ B` in scope. Both advance nodes
are refused outright, including non-negative deltas, until a checked site
needs them.

A signed loop counter or a loaded value used as an address has no static
evidence form. The cast reverse-range fixture and the pointer subtraction
execution fixture therefore use the raw entry, and the checked entry
refuses their sources.

The refusal of `castIntToNat` also rejects exact conversions that contain
one. `Op.intToUnsigned` takes a Euclidean remainder before the conversion,
so these never clamp. They stay refused until a checked site needs them:

- unsigned casts such as `tl.cast(x, tl.uint8)`;
- signed narrowing such as `tl.cast(i, tl.int8)`;
- fixed-width signed bitwise operations;
- a signed `range` step such as `tl.cast(2, tl.int64)`.

The raw upstream `triton` and `with_triton_signature` elaborators remain
available to code importing only upstream modules. The low-level interpreter
and `reflect_kernel` still evaluate a deliberately constructed typed AST,
including natural subtraction. The source check concerns `Op.sub .nat`,
`castIntToNat`, `ptrSub` and the two block-pointer advances; an arbitrary
computation performed in an antiquoted Lean term is outside this check. A distributed or TileLang adapter has its own source rules.

The [audit PR](https://github.com/VeriInfra-Lab/VeriTile-2/pull/914) records
the historical unrestricted fixtures and their concrete observable results.
Replay that historical client at the audit revision. The corrected public
clients and the near-miss case run with
`lake build tests.lean.InterpBaseNatSub`.
