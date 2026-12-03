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
  `right ≤ left`. For the cast reverse-range source, `0 < count` supplies
  this evidence for `count - 1`. For the scalar arithmetic fixture, the
  public builder requires `b ≤ a`. The two unrestricted counterexamples,
  count zero and operands 2 and 5, fail at the original builder calls.
- For the complete broadcast expression `B - 1 - arange(0, B)`,
  `reversedIndices_exact` proves that evaluation agrees with signed
  subtraction on every active lane. `Fin 0` has no lanes. Both production
  RowWiseSum builders use the checked entry. Changing the offset to two
  removes the exemption.

The check refuses every signed-to-natural conversion (`castIntToNat`) and
every natural pointer subtraction (`ptrSub`), wherever they occur. The
evaluator maps a negative value to 0 at both nodes, so a source address
such as `x + blockSize - 3` with `blockSize = 2` would read `x[0]` instead
of the out-of-bounds `x - 1`
([#953](https://github.com/VeriInfra-Lab/VeriTile-2/issues/953)). Write the
offset as a natural expression, for example `x + (blockSize - 3)`, so the
scalar ordering evidence `3 ≤ blockSize` applies. A signed loop counter or
a loaded value used as an address has no static evidence form. The
cast reverse-range fixture and the pointer subtraction execution fixture
therefore use the raw entry, and the checked entry refuses their sources.
The unsigned machine cast `tl.cast(x, tl.uintN)` is also refused until a
checked site needs it.

The raw upstream `triton` and `with_triton_signature` elaborators remain
available to code importing only upstream modules. The low-level interpreter
and `reflect_kernel` still evaluate a deliberately constructed typed AST,
including natural subtraction. The source check concerns `Op.sub .nat`,
`castIntToNat` and `ptrSub`; an arbitrary computation performed in an antiquoted Lean term is outside
this check. A distributed or TileLang adapter has its own source rules.

The [audit PR](https://github.com/VeriInfra-Lab/VeriTile-2/pull/914) records
the historical unrestricted fixtures and their concrete observable results.
Replay that historical client at the audit revision. The corrected public
clients and the near-miss case run with
`lake build tests.lean.InterpBaseNatSub`.
