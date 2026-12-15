---
title: "Supported Triton Subset and Semantic Gaps"
---

This document records the Triton-like surface syntax currently embedded in
Lean by VeriTile, the semantic model behind it, and the gaps that are not yet
modeled. It is an artifact-facing contract: if a kernel uses syntax outside
this subset, either the DSL rejects it or the proof is not claiming Triton
semantic fidelity for that feature.

## Reference Triton version

The source language follows **Triton 3.7.1**
(`experiments/floating_point/triton-reference.txt`). Where this document says
"as in Triton", the claim was checked by compiling source with that release
for an NVIDIA target; the scripts and their recorded output are in
`experiments/floating_point/triton_source_facts/` and
`experiments/floating_point/narrow_float_lowering/`, and they refuse to run on
another release. The checks compare result types, accepted and rejected
source, and emitted PTX. No kernel was executed on a GPU, and other Triton
releases may differ.

### Compilation premises for floating-point results

The floating-point reading of a kernel is one correctly rounded operation per
source operation, with `a * b + c` as a rounded product followed by a rounded
sum and `tl.fma` as the only fused form. Triton 3.7.1 produces that code only
under these premises, which a claim about a compiled kernel must state:

- **`enable_fp_fusion=False`.** With the default (`True`) the compiler fuses
  `a * b + c`, `c - a * b`, a product assigned to a name and added later, and
  the product inside a `tl.sum` step into one `fma`, and emits the remaining
  `mul.f32` / `add.f32` without a rounding modifier, which lets the PTX
  backend fuse further. The fused pattern is chosen by the compiler, so it has
  no source-level description. With the option off every operation is
  `mul.rn` / `add.rn` / `sub.rn`.
- **fp32 `/` is `div.full.f32` on NVIDIA targets** under either setting. That
  instruction is not the correctly rounded quotient; `tl.div_rn` is. Likewise
  `tl.exp`, `tl.sqrt`, `tl.rsqrt` and `tl.exp2` lower to approximate
  instructions and `tl.sqrt_rn` is the rounded root. Theorems that use the
  correctly rounded quotient describe `tl.div_rn`, or `/` on a backend with
  IEEE division.

- **The order of a `tl.sum` is fixed by the launch layout, not by the source.**
  For up to 32 lanes on one warp it is a butterfly tree with the widest
  stride first: with lane `i` holding element `i`, 8 lanes give
  `((x0+x4)+(x2+x6)) + ((x1+x5)+(x3+x7))` (read off the shuffle strides; the
  lane assignment itself was not observed). More lanes first add within a
  thread, and with several warps the per-warp results are combined through
  shared memory, so the tree changes with the lane count and `num_warps`.
  Floating-point theorems therefore take the reduction schedule as an
  explicit parameter; a claim about a compiled kernel has to supply the
  schedule of its layout.

- **`tl.dot` on fp32 operands defaults to TF32 input precision**
  (`inputPrecision = tf32` in the IR); `input_precision="ieee"` selects fp32
  inputs. `acc += tl.dot(a, b)` becomes a dot with `acc` as its accumulator
  operand, with no separate addition. The DSL keeps the written options on
  the dot node and leaves its arithmetic to the model's `dot`, so a model of a
  default fp32 dot has to describe the TF32 form.

The recorded instructions are in
`experiments/floating_point/triton_source_facts/report.txt`.


## Unsigned integers

The DSL keeps unsigned values on the natural numbers. Triton 3.7.1 converts
an int32 operand beside a uint32 operand to uint32 (`i + u`, `i - u`,
`tl.maximum(i, u)`, `i < u`), wraps unsigned arithmetic modulo 2^32, and
rejects `i // u` and `i % u`.

- A variable assigned from a load of a region declared `tl.uint32`, directly
  or through a pointer variable into that region, is recorded as unsigned
  32-bit. The record follows the value: an expression with a uint32 operand
  in `+ - * // % & | ^ << >>`, unary `-` and `~`, `tl.where`, `tl.maximum`,
  `tl.minimum`, or a conversion to `tl.uint32`, is uint32, and so is a
  variable assigned or updated (`+=`, `-=`, `*=`) from one.
- uint32 `+`, `*` and `<<` are reduced modulo 2^32, and `u - v` is
  `(u + 2^32 - v) mod 2^32`, as the 32-bit instructions leave them. `~u` is
  `2^32 - 1 - u`, `-u` is `(2^32 - u) mod 2^32`, and a uint32 value converts
  to bf16 or fp16 with one rounding.
- A signed integer beside a uint32 expression in arithmetic, `//`, `%`, a
  comparison or `tl.maximum`/`tl.minimum` is rejected: Triton converts it to
  uint32, where a negative value wraps, and the DSL does not model that
  conversion.
- A load used inline in an expression (`tl.load(U) + 1`) reads the declared
  integer type of its region: `tl.uint32` as above, `tl.uint64` as a natural
  number, `tl.int64` and `tl.int8` as signed integers. `tl.load(P).to(dt)` on
  integer storage reads the integer and then converts it; `dt` does not
  retype the storage.
- A negative Python integer beside a nonnegative integer value (`pid + -1`,
  `pid > -1`, `tl.maximum(pid, -1)`, `tl.where(c, pid, -1)`) is a signed
  integer and the operation is signed, as in Triton. It is not a real number.
  Beside a uint32 value it is rejected in arithmetic and as a `tl.where`
  branch, as Triton rejects it; in a comparison, `tl.maximum` and
  `tl.minimum` it is the uint32 value `2^32 - n`, compared unsigned, as in
  Triton.
- A shift count of a uint32 value outside `[0, 32)` has no value.
- Premise that remains: signed integer arithmetic does not leave its type's
  range. The DSL computes signed values on mathematical integers.

Evidence: `experiments/floating_point/triton_source_facts/report.txt`,
"int32 beside uint32" and "uint32 arithmetic".

## Scope Summary

VeriTile models a typed Triton-style kernel language, not Python execution and
not full Triton IR. Kernels are written inside Lean using `triton { ... }` and
lower to typed AST nodes:

```lean
Op   : TileDType → TileShape → Type
Stmt : Type
```

The current shape model is ND tiles with outermost-first shape lists. Scalar
values have shape `[]`; a matrix `[M, D]` has index shape
`TileIndex [M, D]`.

## Supported Surface Syntax

### Control and Program IDs

- `tl.program_id(axis)` and `tl.program_id(axis=axis)` where `axis` is a
  numeric literal or `$(n)`. The runtime state stores `pids : Nat → Nat`,
  so every axis is total.
- `tl.num_programs(axis)` and `tl.num_programs(axis=axis)`: the
  launch-grid dimension along `axis`. The runtime state stores
  `numPids : Nat → Nat` (default `1` on every axis — one program per
  unspanned axis); `BlockState.withGridIndex` sets it to the actual grid
  dimensions when instantiating per-program states, so under an ND launch
  (#1 / `Launch.Grid`) `tl.num_programs` reads the true grid extent.
- `tl.for i in $(n) { ... }` and `tl.for i in N { ... }`.
  The loop is operationally modeled and proved through `forLoop_inv`.
- `tl.static_range i in $(n) { ... }` and `tl.static_range i in N { ... }`
  are surface aliases for the same bounded-loop AST. Unroll and pipeline
  attributes are not modeled.
- Block conditional, in two equivalent surface spellings:
  - `if cond { ... }` and `if cond { ... } else { ... }` (Python-style; the
    `if` token here is the DSL conditional, distinct from Lean's term-level `if`).
  - `tl.if cond { ... }` and `tl.if cond { ... } else { ... }` (explicit
    `tl.` prefix, also accepted).

  The condition must be a scalar boolean (`Op .bool []`). There is no
  `break` or `continue`; Triton block-skipping patterns should be written
  by negating the skip condition and wrapping the useful body.
  Elementwise conditional selection remains `tl.where`.
- Register assignment:
  - `x = expr` and `x := expr` (single binding)
  - `x, y = e1, e2` and `x, y := e1, e2` (parallel multi-assign);
    the comma-list lengths must match
  - `value, index = tl.max(..., return_indices=True)`
    (tuple-returning op binding)

### Constants and Dtypes

- Real literals: `0`, `1`, `3.5`, etc. lower to the `.real` channel.
- Lean antiquotation: `$(x)` is context-sensitive. Address/shape/index contexts
  lower it to `.nat`; data/scalar contexts lower it to the algorithm data channel.
- `-inf` and the Lean-source spelling `-float("inf")` lower to `Op.negInf`,
  represented internally by `⊥ : WithBot ℝ`.
- `tl.toReal(x)` converts a `.nat` scalar/tile to `.real`.
- `tl.cast(x, tl.float64|tl.float32|tl.float16|tl.bfloat16)` changes the
  floating dtype index. In the current semantic model this preserves the
  underlying `WithBot ℝ` value; it does not model rounding.
- `(x).to(tl.float64|tl.float32|tl.float16|tl.bfloat16)` is accepted as the
  method-style cast spelling. Parentheses around bare identifiers avoid
  Lean's hierarchical-name parser treating `x.to` as one identifier.
- `tl.bitcast(x, tl.uint32|tl.int32|tl.float32)` is modeled in the compute AST
  for 32-bit payload reinterpretation. Constant uint32 bit patterns can project
  to the algorithm layer (`.nat`, `.int`, or finite `.real`, including zeros
  and subnormals); runtime
  bitcasts remain compute-only and make `ComputeKernel.toAlgorithm?` fail.

Supported channels:

- `.real`: modeled as `WithBot ℝ`, mainly to represent `-inf`.
- `.fp32`, `.fp16`, `.bf16`: explicit floating dtype channels, currently
  backed by the same `WithBot ℝ` mathematical carrier as `.real`.
- `.int`: AST-level signed mathematical-integer channel with
  arithmetic/comparison semantics. `tl.int8`, `tl.int16`, `tl.int32`, and
  `tl.int64` all map here. Ordinary arithmetic does not imply fixed-width
  overflow semantics. Explicit signed narrowing to `tl.int32` lowers through
  `Op.intToSigned 32`, whose result is `(BitVec.ofInt 32 value).toInt` in the
  mathematical, rounded and structural evaluators. Same-width i32 casts and
  int8 widening retain their source representability contracts. Bool-to-i32
  conversion produces 0/1. Other signed narrowing and float-to-integer cases
  require their own supported paths and contracts.
- `.nat`: used for offsets, loop counters, sizes, and address arithmetic.
- `.bool`: produced by comparisons and consumed by masks / `tl.where`.

### Tile Construction and Shape Operations

- `tl.arange(n)` and `tl.arange(start, end)`.
  The two-argument form lowers to `start + tl.arange(end - start)`;
  `tl.arange(0, end)` collapses to `tl.arange(end)`.
  Numeric literals and `$(...)` Lean `Nat` meta-expressions are accepted for
  both bounds.
- `tl.full([dims...], value)`.
- `tl.zeros([dims...])`, sugar for `tl.full([dims...], 0)`.
- `e[:, None]` and `e[None, :]` for rank-1 inputs only.
  These lower to `Op.expandDim`.
- `tl.expand_dims(e, axis=N)` and `tl.expand_dims(e, N)` insert a unit axis
  at a literal position for any macro-known rank.
- `tl.trans(e)` swaps the trailing two axes, with any leading axes treated as
  a batch prefix.

### Arithmetic, Comparisons, and Broadcasting

- Arithmetic: `+`, `-`, `*`, `/` on numeric values.
- `/` is true division, as in Triton: on two integer operands (or an integer
  operand and an integer literal) both are converted to fp32 and the quotient
  is an fp32 value.
  Mixed-channel arithmetic is rejected by the DSL.
- A comparison's result is Bool and carries no precision, so an operand
  computed in fp32 or fp64 keeps its own: `x * x < 2.5` compares the fp32
  product. The same holds for the operand of `tl.argmin` and `tl.argmax`,
  whose result is an index.
- An integer beside a Python float or an fp32 value in a comparison,
  `tl.maximum`, `tl.minimum` or `tl.where` is converted to fp32, and the
  extremum or selected value is fp32 (`i < 2.5`, `i < x`,
  `tl.maximum(i, 2.5)`, `tl.where(c, i, 0.5)`).
- A Bool tensor times a Python float (`mask * 0.1`) is an fp32 product: the
  float is an fp32 constant, as in Triton. A Bool tensor times an integer
  literal is a signed integer tensor (int32 in Triton).
- A difference on the natural carrier exists only when it is nonnegative.
  The carrier holds Triton's signed integers that are known nonnegative
  (`tl.program_id`, `tl.arange`, a constexpr count). `1 - pid` is negative in
  Triton when `pid > 1`, and `N - 1` is -1 in Python for `N = 0`; the carrier
  cannot hold either, so `x - y` is `Op.natRequire (x ≥ y) (x - y)` and has no
  value otherwise. A theorem about a kernel with such a difference has to
  establish the order (for example `0 < N` for `N - 1`). Two literals in order
  carry no condition. uint32 differences wrap instead; see "Unsigned
  integers".
- Integer floor division and remainder: `//` and `%` on `.nat` / `.int`.
  Triton's division instructions are undefined for a zero divisor (`x // 0`
  stores `poison`), so the divisor is `Op.natRequire` / `Op.intRequire`: the
  division has no value for a zero divisor, and a theorem has to establish
  that it is nonzero (for example `0 < BLOCK` for `pid // BLOCK`). This covers
  `//`, `%`, `tl.cdiv` and `_div_up`. A nonzero literal divisor carries no
  condition, and neither does a division of two values Python computes before
  compilation, where a zero divisor is a Python error and no kernel exists.
- `tl.cdiv(x, y)` on `.nat`, lowered as `(x + y - 1) / y` with the current
  mathematical `Nat` semantics.
- Pointwise comparisons: `<`, `<=`, `==`, `>`, `>=`, `!=` on `.real` or
  `.nat`, producing `.bool`.
- Boolean ops: `tl.logical_and`, `tl.logical_or`, `tl.logical_not`, plus mask
  operator spellings `a & b`, `a | b`, and `~a` on `.bool` values.
- Nat bitwise ops: `&`, `|`, `^`, `<<`, `>>` on the `.nat` channel. `~` is
  not modeled for `.nat`, because mathematical naturals do not have a finite
  width; signed/fixed-width bitwise semantics is deferred to the fixed-width
  integer model.
- Two-argument `tl.max(a, b)` as pointwise max on `.real`.
- `tl.maximum(a, b)` and `tl.minimum(a, b)` as pointwise select-based sugar
  over comparable channels. Branch broadcasting is currently limited to
  scalar-to-tile lifting, matching `tl.where`.
  Signed integer operands stay signed through min/max, `tl.multiple_of`,
  `tl.max_contiguous` and row/column broadcast views. Compiler-hint arguments
  do not change the value's signedness.
  As in Triton, a Python float beside a bf16, fp16 or fp8 operand makes the
  result fp32, and two bf16 operands also give fp32; operators such as
  `x + 1` keep the operand type.
- fp8 operands: arithmetic, negation, comparison of two values, `tl.maximum`
  of two values and `tl.sum` are rejected, because Triton cannot compile
  them. Widen with `.to(tl.float16)` or `.to(tl.float32)` first.
- `tl.minimum(a, float("inf"))` retains a distinct `Op.minPosInf` operation.
  The operand must use fp32/fp64 computation; lower-precision operands need
  an explicit cast. The DSL rejects an uncast operand instead of silently
  widening the minimum operation.
  Its real projection is identity on `WithBot ℝ`; FP execution calls the
  backend's opaque `minPosInf` unary operation at the expression's compute
  precision. This spelling does not introduce a standalone positive-infinity
  value into the real carrier, or assume an FP identity for the operation.
- Directed scans: `tl.cumsum`, `tl.cumprod`, and `tl.associative_scan(x, op,
  axis=N)` on `.real` tiles, each accepting `reverse=True/False`:
  `forward` is the prefix fold, `reverse` the suffix fold along the scanned
  axis. The supported associative op names are the closed enum `sum`, `prod`,
  `max`, `min`; arbitrary user functions are not embedded in the AST.
- Index/order ops: `tl.argmax`, `tl.argmin`, and `tl.sort` on `.real` tiles
  with static `axis=N`. Arg ties return the smallest axis index; sort is
  ascending along the selected axis.
- Shape/view ops: `tl.reshape`, `tl.view`, `tl.ravel`, `tl.permute`,
  `tl.flip`, `tl.join`, and projection-form `tl.split(x, 0|1)`. Views are
  modeled as row-major reshape or typed index remaps. `tl.split` is exposed
  as two projections because the Lean DSL does not yet have tuple
  destructuring syntax for `a, b = tl.split(x)`.
- Broadcasting is ND and follows the current `Broadcast` witness:
  same dimension, scalar-to-tile, or dimension `1` expanded to the other side.
  The DSL constructs the broadcast proof syntactically, so equivalent but
  non-identical dimension expressions may still need to be written in a
  matching form.
- Elementwise selection: `tl.where(cond, a, b)`.
  The condition must be `.bool`, the branches must have the same dtype, and
  scalar-to-tile lifting is accepted. Non-scalar operands must already have
  the same surface shape; use the supported unit-axis slicers to make shapes
  agree before calling `tl.where`.

### Unary Math

- `tl.exp`
- `tl.log`
- `tl.sigmoid`
- `tl.sqrt`
- `libdevice.tanh`
- `tl.sin`, `tl.math.sin`
- `tl.cos`
- `libdevice.tan`, `libdevice.atan`, `libdevice.cosh`, `libdevice.sinh`
  (the `tl.` spellings do not exist in Triton and are rejected)
- `tl.erf`
- `tl.extra.cuda.libdevice.erf`
- `tl.log2` (Real semantics: `tl.log(x) / log(2)`)
- `tl.exp2` (Real semantics: `tl.exp(x * log(2))`)
- `tl.abs`

These operate on the `.real` channel. `tl.abs(x)` is desugared to
`tl.where(x < 0, 0 - x, x)` in the current real-valued semantics.
The `tl.math.*` namespace and `tl.extra.cuda.libdevice.*` aliases lower to
the same mathematical operator at the algorithm layer; they are not proofs
of CUDA libdevice's bit-level approximation, which belongs to the
ComputeCorrect gap contract path (#1).

### Reductions

- `tl.sum(x)`
- `tl.max(x)`
- `tl.sum(x, axis=N)` and the positional spelling `tl.sum(x, N)`
- `tl.max(x, axis=N)` and the positional spelling `tl.max(x, N)`
- `keep_dims=true|false`
- `tl.max(x, axis=N, return_indices=True)` returns a (value, index) tuple
  consumable only via the multi-assign binding form
  `vmax, imax = tl.max(x, axis=N, return_indices=True)`. Use
  [`ComputeCorrect.OutputPairWhere`](/VeriTile/proofs/correctness-surfaces/) for the
  paired-channel correctness surface.

Omitted `axis` follows Triton's `axis=None` behavior: reduce over all
dimensions. Explicit `axis=N` reduces one axis. Reductions are currently over
`.real` tiles.

### Matrix Operations

- `tl.dot(a, b)`.
  It operates on the trailing two dimensions:
  `[..., M, K] × [..., K, N] → [..., M, N]`.
- `tl.dot(a, b, acc)` is accepted as the Triton accumulator form and lowers to
  `acc + tl.dot(a, b)`.
- `tl.trans(e)` is the trailing-two-axis transpose used by `tl.dot(Q, Kᵀ)`.

The current `tl.dot` model is mathematical real matrix multiplication over the
`.real` abstraction, not Triton's hardware-specific dot instruction semantics.

### Memory Operations

Supported loads:

- `tl.load($(region))`
- `tl.load($(region) + offset)`
- `ptrs := $(region) + offset; tl.load(ptrs)`
- `tl.load(ptr, mask=mask)`
- `tl.load(ptr, mask=mask, other=other)`
- `tl.load(ptr, other=other, mask=mask)`
- `tl.load(ptr, dtype=tl.float32|tl.float16|tl.bfloat16|tl.int8|tl.int16|tl.int32|tl.int64|tl.uint8|tl.uint16|tl.uint32|tl.uint64)`
- `tl.load(ptr, mask=mask, other=other, dtype=...)`
- `bp := tl.make_block_ptr($(region), base=$(base), shape=[...],
  strides=[...], offsets=[...], block_shape=[...])`
- `bp2 := tl.advance(bp, [deltas...])`
- `tl.load(bp, boundary_check=([axes...] : List Nat), padding_option="zero")`

Supported stores:

- `tl.store($(region), value)`
- `tl.store($(region) + offset, value)`
- `ptrs := $(region) + offset; tl.store(ptrs, value)`
- `tl.store(ptr, value, mask=mask)`
- `tl.store(ptr, value)` converts `value` to the element type declared for the
  destination region, as Triton does: a floating value is rounded to a
  narrower floating element type, a floating value stored through an integer
  pointer is truncated, and an integer stored through an fp32 pointer is
  converted to fp32. Integer widths are not modelled, so an integer value in
  an integer region keeps its value. Its carrier follows the region: a
  nonnegative value (a program id, a `tl.arange` index) stored to signed
  storage is written as a signed cell, which a load of that region reads
  back; a signed value stored to unsigned storage is rejected, because
  Triton converts it and it wraps when negative (convert it explicitly with
  `.to(tl.uint32)`). Further, an integer stored through a
  narrow floating pointer is rejected (write the conversion via fp32). A
  Bool stored through an integer pointer is stored as 0 or 1, and through a
  floating pointer as 1.0 or 0.0. A pointer with no declared element type
  takes the value's dtype.
- `.to(tl.uint*)` on a Bool gives the integer 0 or 1.
- `tl.clamp(x, lo, hi)` is `tl.minimum(tl.maximum(x, lo), hi)` with that
  composition's result type, as in Triton. An integer operand is rejected; convert it first.
- `tl.abs` accepts integers (on the mathematical integer carrier).
- `tl.sqrt_rn` on fp32 is the correctly rounded root, a different operation
  from `tl.sqrt` (an unspecified function, since Triton's instruction is
  approximate). Its floating-point value comes from the model's rounded-root
  field, as `tl.div_rn` uses the rounded-quotient field; a model without one
  gives it no value. Other operand types are rejected, as in Triton.
- `tl.floor` and `tl.ceil` on fp32 follow the conversions Triton emits
  (`cvt.rmi.ftz.f32.f32`, `cvt.rpi.ftz.f32.f32`): exact rounding to an integer,
  with a subnormal input flushed to zero first, so the floor of a negative
  subnormal is 0. They are expressed through truncation toward zero and one
  correction step. The truncation goes through a 64-bit integer, so a value
  outside that range has no floating-point value here. bf16 and fp16 operands
  are rejected, as in Triton.
- On int32 values, `<<` and `>>` take a literal, natural or signed count (the
  left shift is reduced to the signed 32-bit range, the right shift is
  arithmetic) and `~x` is `-x - 1`. Triton's result is poison for a count
  that is negative or at least 32, so the count is `Op.natRequire`: the shift
  has no value outside `[0, 32)`, and a theorem about the kernel has to
  establish the range. A literal count below 32 carries no condition. The
  same holds for a shift of a uint32 value. A shift of an integer whose width
  is not retained (a 64-bit value, a Python integer) carries no condition.
  `~u` on a variable read from `tl.uint32` storage is
  `2^32 - 1 - u`.
- An int32 value converts to bf16 or fp16 with one rounding, by `.to` or by a
  store through a narrow pointer. Integers whose width is not retained
  (results of integer arithmetic, 64-bit values) are rejected there.
- fp32 `%` is `fma(-trunc(x / y), y, x)`, as Triton lowers it: the quotient is
  rounded, truncated toward zero, and one fused operation follows. This is not
  the exact remainder. The truncation is modeled through a 64-bit integer, so
  a kernel whose quotient leaves that range has no floating-point value here.
  Triton returns `x` when `y` is infinite; infinities are outside the model.
  bf16 and fp16 operands are widened to fp32 and the result is fp32, as for
  `/`. An integer beside a floating operand is converted to fp32.
- `tl.fma` on three bf16 or three fp16 operands is one fused operation at that
  type, as in Triton. Operands of different types are converted to their
  common type first: fp32 when any operand is fp32, fp16 for bf16 beside fp16.
- An integer tensor (any non-scalar integer value, or a signed integer
  register) combined with a Python float is converted to fp32 and the result
  is fp32. `tl.where` on two Python literals of which one is a float builds an
  fp32 tensor, and on two integer literals an integer tensor.
- **A Python float literal reaches a tensor through a double and fp32.**
  Python reads the decimal as a double; Triton rounds that double to fp32, and
  beside a bf16 or fp16 tensor rounds the fp32 value again to the tensor's
  type. The model rounds a literal once. The DSL computes these roundings at
  expansion time: where the narrow result differs it writes the fp32 value in
  place of the decimal (`1.00390626` beside bf16 becomes `1.00390625`), in
  arithmetic, `tl.where`, `tl.full`, `tl.cast`, `other=` and a stored value, and it
  rejects a literal whose fp32 value depends on the intermediate double. fp8
  literals within the normal range are treated the same way, in the
  positions Triton compiles: `tl.cast`, `other=` and a stored value. An fp8
  fill value of `tl.full` is accepted only when fp8 represents its fp32 value
  exactly, which is when Triton compiles it. A value that is not written out
  (a Lean value `$(c)`, standing for a constexpr float) cannot be rounded at
  expansion time. Beside a bf16, fp16 or fp8 tensor it is a number like a
  literal, on either side of the operator: in `+`, `-`, `*`, `tl.where`,
  `tl.full` and `tl.cast` its term is the fp32 rounding followed by the
  conversion to the narrow type; in `/`, a comparison, `tl.maximum` and
  `tl.minimum` it is an fp32 constant and the tensor is widened.
- **Arithmetic on literals is Python arithmetic.** `x * (0.1 + 0.2)` gives
  Triton one float, the double sum. Before expansion the DSL replaces every
  `+`, `-`, `*`, `/` on literals with a Python float value (a decimal literal
  involved, or `/`) by one literal, wherever it stands in the body. The
  literal is the exact value of the expression where Python's double is the
  double nearest that value and it is a finite decimal (`0.1 * 0.3` reads
  `0.03`), and the double otherwise (`0.1 + 0.2` is `0.30000000000000004`;
  `1 / 3`). An integer operand of a float operation is converted to a double
  first, which rounds it from 2^53 on, as in Python. `+`, `-`, `*`, `//` and
  `%` on integer literals give one integer literal the same way: `h * (1 + 2)`
  is `h * 3`, a bf16 product, and `r = 2 * 3` assigns the integer 6. The DSL
  used to read `1 + 2` as a sum of two real constants, which widened a bf16
  tensor beside it to fp32 and left the product unrounded. `//` and `%`
  round toward minus infinity (`-7 // 2` is `-4`).
- **A float assigned to a variable must lie in the normal fp32 range.**
  Triton 3.7.1 makes `r = 1e-45`, `r = 3e-39` or `r = 1e40` an fp64 tensor,
  and `x * r` is then fp64 arithmetic. The DSL rejects such an assignment;
  zero is accepted. Written inline (`x * 1e40`) the literal is an fp32
  constant and is accepted as before.
- **A bf16 or fp16 tensor is compared in fp32** with a Python number or an
  fp32 tensor: Triton makes the number an fp32 constant and widens the
  tensor.
- **A Python float in a comparison is an fp32 constant.** `x <= 0.3`
  compares with the fp32 value of `0.3`, for an fp32 tensor, a widened bf16
  or fp16 tensor, and an fp64 tensor, where that fp32 value is widened. The
  constant carries the fp32 rounding in the term, so a comparison assigned
  to a variable is the same comparison. `tl.maximum` and `tl.minimum` beside
  an fp64 tensor use the fp32 value too; arithmetic and a `tl.where` branch
  beside an fp64 tensor use the double.
- **`tl.program_id`, `tl.num_programs` and the index of a `range` loop are
  int32 tensors.** Triton keeps a `range` loop as a loop even over
  compile-time bounds, so `j * 0.1` converts `j` to fp32 and multiplies in
  fp32, and likewise `tl.program_id(0) * 0.1`. The DSL records a variable
  assigned from one of these (or copied from such a variable) and expands its
  arithmetic with a Python float that way.
- **A numeric scalar as an `if` condition is compared with zero.** Triton
  3.7.1 emits `cmpi ne` against 0 for an integer and `cmpf une` against 0.0
  for a float; the DSL expands `if x` as `if x != 0`. A tensor with more than
  one element is rejected by both.
- **A variable assigned under a runtime `if` has one type on both paths.**
  Triton 3.7.1 rejects a variable whose dtype or shape differs between the
  two branches, or between a branch and the value from before the `if`. The
  DSL rejects the same programs. A variable assigned on one path only is not
  defined after the `if`. A condition that is a compile-time constant selects
  one branch and is not subject to this.
- **`tl.min` and `tl.max` of integer tiles.** Triton 3.7.1 gives int32 for
  int8 and int32 values and keeps int64 and unsigned values. The integer
  channels have a maximum reduction only, so `tl.min` is the negated maximum
  of the negated values; model integers are unbounded, so this is the
  minimum.
- **`tl.sum` of an integer tile** stays on the integer channel
  (`Op.reduceSumInt`): int32 for int8 and int32 values, int64 kept. Model
  integers are unbounded, so a sum that leaves the storage width is outside
  the model. The sum of `tl.uint32` values wraps modulo 2^32: the exact sum
  is reduced once, which equals Triton's result because modular addition does
  not depend on the order. The sum, maximum and minimum of uint32 values are
  uint32, so later arithmetic on them wraps.
- **A uint32 value stays uint32 through operations that keep its element
  type**: indexing, `tl.abs`, `tl.flip`, `tl.trans`, `tl.expand_dims`,
  reshapes, broadcasts and `tl.zeros_like`. Later arithmetic on the result
  wraps modulo 2^32. A comparison, `tl.argmax`, `tl.argmin` and a conversion
  to another type do not give uint32.
- **uint8, uint16 and uint64 values wrap at their own width**, like uint32:
  `+`, `-`, `*`, `<<`, unary `-` and `~` reduce modulo 2^8, 2^16 or 2^64.
  The width of a result follows Triton 3.7.1: two unsigned operands give the
  wider one; a Python integer takes the tensor's width in arithmetic and
  `tl.where`; an int32 tensor beside uint8 or uint16 gives int32, which does
  not wrap in the model; `tl.sum` of uint8 or uint16 is uint32 and their
  `tl.max`, `tl.min` and `tl.maximum` with a Python integer are int32. A
  signed tensor beside a uint64 value is rejected, as beside uint32.
- **A Python integer must fit the integer tensor beside it** in arithmetic,
  a bitwise operation, a shift and `tl.where`, as in Triton 3.7.1: `b + 256`
  on uint8, `u + -1` on an unsigned value, `i + 2147483648` on int32 and
  `c + 200` on int8 are rejected. The check applies to a literal beside an
  unsigned value or an int8 or int32 variable; a named constant's value is
  not known to the DSL and is not checked. Comparisons and `tl.maximum`
  accept any integer.
- **The operand of an atomic is converted to the pointer's element type**,
  as Triton 3.7.1 does. `tl.atomic_add(X + o, i)` on an fp32 region converts
  the int32 value to fp32 and adds in fp32; on an int32 region a float
  operand is truncated to an integer (`tl.atomic_add(I + o, 1.5)` adds 1);
  on a bf16 region an fp32 operand is rounded to bf16. The DSL used to take
  the type of the atomic from the operand, which added an integer into
  float memory and a real number into integer memory. The same holds for
  `tl.atomic_xchg` and both operands of `tl.atomic_cas`. Element types
  Triton rejects are rejected: 8-bit and 16-bit integers and Bool for every
  atomic, and bf16, fp16 and the 8-bit floats for every atomic but
  `tl.atomic_add`.
- **A bf16 or fp16 tensor beside an integer tensor follows Triton 3.7.1.**
  An integer tensor is a variable or a value with a shape; a literal or a
  named constant is a Python number and keeps the literal rules, so
  `a = 3; h * a` and `h * 3` differ. With bf16, both operands are converted
  to fp32 in `+ - * / %`, comparisons, `tl.maximum`, `tl.minimum` and
  `tl.where`. With fp16, the integer is converted to fp16 and the operation
  is an fp16 one, except in `/` and `%`, where both are converted to fp32.
  The conversion to fp16 needs an integer whose type the DSL has recorded
  (a value loaded from int8, int32 or an unsigned region); beside fp16 a
  variable assigned a literal or a `tl.arange` is rejected: convert it
  explicitly.
- **A variable assigned an integer literal is an int32 tensor**, as in
  Triton 3.7.1, where an assignment converts a Python number to a tensor. A
  use reads the variable: after `a = 1`, `a + i` is integer arithmetic,
  `u8 + a` widens the uint8 value and adds as signed integers, `a * 2.5` and
  `a / 7` convert `a` to fp32 and compute there, and `a = 300; u8 + a` is
  accepted. An earlier version of the DSL read each use as the literal
  itself, which gave `u8 + a` the type uint8 and folded `a * 2.5` as Python
  arithmetic; both were wrong. A use where Triton needs a Python constant
  (`tl.arange(0, a)`, a shape entry) is rejected. Where a runtime `if` or a
  `range` loop carries the variable, Triton rejects a float assigned on the
  other path or in the body (`acc = 0` then `acc += x` in a `range` loop);
  the DSL rejects the same programs. One difference remains: the DSL
  rejects `a = pid` followed by a branch that assigns a literal where the
  types differ.
  The index of a `tl.static_range` loop is different: it is a Python
  integer, and each use is the literal.
- **`tl.full` with an integer type keeps the low bits of its fill value.**
  As in Triton 3.7.1, `tl.full([], 300, dtype=tl.uint8)` is 44. A negative
  fill value with an unsigned type is rejected, as Triton rejects it. A
  fill value that wraps to a negative number in a signed type
  (`tl.full([], 200, dtype=tl.int8)`, which is -56 in Triton) is rejected.
- **An integer literal on one path through `if` joins a program index on
  the other.** After `a = 1`, a branch that assigns `tl.program_id(0)` or
  another natural int32 value is accepted, as in Triton 3.7.1, and `a` is a
  signed integer after the `if`. The other order, `a = tl.program_id(0)`
  followed by a branch that assigns a literal, is rejected although Triton
  accepts it; write the first assignment with `tl.cast(..., tl.int32)`.
- **A load inside a stored value or `other` reads its own region's type.**
  In `tl.store(X + o, tl.load(I + o) + 1)` with `I` declared int32 and `X`
  fp32, the load is an int32 load, the sum is integer, and the result is
  converted to fp32 for the store, as in Triton 3.7.1. The same holds for
  `other=tl.load(...)`. Beside fp32 storage, an `other` of a narrow float or
  integer type is converted to fp32. Beside unsigned storage, an integer
  literal `other` keeps its low bits.
- **`tl.arange` with literal bounds must have a power-of-two length.**
  Triton 3.7.1 rejects other lengths and an end not above the start; so does
  the DSL when both bounds are literals. A symbolic length is not checked.
- **`tl.dot` takes operands of one floating type, or int8.** As Triton
  3.7.1 does, the DSL rejects two operands of different declared floating
  types and an operand loaded from int32 storage. An operand on the default
  carrier with no declared precision is not compared. Triton's CUDA backend
  also requires an inner dimension of at least 16 (32 for int8). That limit
  is not enforced: it restricts which shapes can be launched, not what the
  product is, and the small concrete tiles in the tests depend on it.
- **A variable assigned a Python float is an fp32 value.** After `r = 0.1`
  Triton 3.7.1 holds an fp32 constant in `r`. The DSL gives the variable the
  literal's fp32 value (the decimal rounded to a double, then to fp32; `0.1`
  becomes `0.100000001490116119384765625`) and computes later arithmetic on
  it in fp32: `r * 2.5`, `r += 0.2`, `i * r` with an integer `i`, and
  `r + 1.0` after a loop that updates `r`. All of these used to be exact. A
  literal that fp32 represents exactly, such as `0.0` or `0.5`, is written as
  it stands. A literal outside the normal fp32 range is left unrounded.
  `a if c else b` on two float literals is an fp32 value in the same way.
  This differs from a literal written in place: beside a bf16 tensor
  `h * 0.1` is a bf16 product, and `r = 0.1; h * r` is an fp32 product.
- **An operation that only moves elements keeps the floating precision.**
  After `tl.flip`, `tl.sort`, `tl.join`, `tl.split`, `tl.trans`,
  `tl.permute`, `tl.broadcast_to`, `tl.ravel` or `tl.zeros_like` of an fp32
  value, later arithmetic is fp32 arithmetic, and fp32 arithmetic written
  inside the argument is rounded. Both used to be exact. `tl.cumsum` and
  `tl.cumprod` accumulate in fp32; the order in which Triton combines the
  elements is a compilation result and is not fixed here. On bf16 or fp16,
  `tl.sort` keeps the type, and `tl.cumsum` and `tl.cumprod` widen to fp32
  first, as Triton 3.7.1 does.
- **An extremum of a signed integer and an integer literal is an integer.**
  `tl.minimum(i, 3)`, `tl.maximum(0, i)` and the builtin `min(i, 3)` on a
  signed integer tensor give a signed integer, as Triton 3.7.1's
  `minsi` and `maxsi` do. They used to give a real value.
- **The branches of `a if c else b` are computed at their own precision.**
  With fp32 branches the arithmetic inside them is fp32 arithmetic, as in
  `tl.where`. It used to be exact.
- **`return` inside a `for` or `while` loop is rejected**, as Triton
  rejects it.
- **An update of a variable follows the expression rules.** `v += e`,
  `v -= e`, `v *= e`, `v /= e` and `v = v + e` are the assignment of the
  expression `v + e` and so on, as in Triton 3.7.1. On an integer variable,
  signed or unsigned, an integer literal keeps the type, a Python float or a
  float tensor makes the result fp32, and `/=` is the true division in fp32.
  On a bf16 or fp16 variable a Python number takes the variable's type, so
  `h += 1` is bf16 arithmetic. A parenthesized integer literal is a literal
  in a true division. A value of an unsigned type beside a Python float is
  converted to fp32 and the arithmetic is fp32.
- **A variable assigned an integer literal has an integer register**, read
  at every use: after `a = 1; if c: a = 2`, `a + i` is integer arithmetic
  and `a / 2` is an fp32 division. An int32 tensor on the other path of the
  `if` is the same type and is accepted. One case keeps a floating
  register: a literal of magnitude at most 8 whose next assignment is in a
  `tl.static_range` loop that gives it a floating type in its first
  iteration (`acc = 0`, then `acc += x` in the loop). Triton unrolls that
  loop, so the variable is a float from the first iteration on, and a
  floating register holding the literal exactly lets the loop stay a loop.
- **A signed integer beside a uint32 or uint64 value is converted, as in
  Triton 3.7.1.** Beside uint64 the signed operand becomes uint64; beside
  uint32 an operand recorded as int8 or int32 becomes uint32. A negative
  value wraps, and the operation is the unsigned one: `s < u` compares
  unsigned, `s + u` wraps at the unsigned width, `tl.where` and `tl.maximum`
  give the unsigned type. `s >> u` shifts the signed value arithmetically and
  converts the result. `/`, `//` and `%` between a signed and an unsigned
  integer of any width are rejected, as Triton rejects them. The result of
  integer arithmetic does not record its signed width, and beside uint32
  Triton treats int64 differently (the uint32 is widened), so such an
  operand beside uint32 is rejected until one side is converted explicitly.
- **A `while` counter is defined after the loop; a `range` index is not.**
  The DSL turns `while i < n: ...; i += step` into a `range` loop that starts
  at the counter, and `i` may be read afterwards, as in Triton 3.7.1. The
  same loop written in the source as `for i in range(i, n): ...; i += step`
  is an ordinary `range` loop: Triton leaves `i` undefined after it, and the
  DSL rejects a read of `i` until it is assigned again. The lowering records
  its loops with the internal statement `tl.lowered_while`, which source
  kernels do not write.
- **Bool values in arithmetic follow Triton 3.7.1.** Two Bool values are
  added and subtracted in one bit, which is exclusive or; their product is
  conjunction and the negation of a Bool is itself. A Bool beside an integer
  or a float is converted to it, 1 for true and 0 for false, and the
  operation is the ordinary one. In particular `mask * x` is a product: a
  false mask times an infinity or a NaN is NaN, and times a negative number
  is -0. `x.to(tl.int1)` is `x != 0`, and a Bool converts to any integer or
  floating type as 0 or 1. Comparisons between Bool values compare 0 and 1.
  A Bool beside a value of an unsigned type becomes that type. `True` and
  `False` are Bool constants and follow the same rules, so `i + True` adds 1
  and `c & True` is `c`. `tl.maximum` of two Bool values is disjunction and
  `tl.minimum` conjunction. `tl.max` of a Bool tensor is the int32 maximum of
  its 0 and 1 values. Bool floor division and remainder, and `tl.min` of a
  Bool tensor, are rejected.
- **`tl.static_range` is unrolled in Triton.** The DSL keeps a
  `tl.static_range` loop as a loop over typed registers when every variable
  keeps its type and nothing first assigned in the body, nor the index, is
  read after it. Otherwise, for a literal count of at most 64, it expands
  the iterations one after another with the index bound to 0, 1, ...: a
  variable may then change dtype or shape between iterations and stays
  defined after the loop, as in Triton 3.7.1. A count given by a named
  constant cannot be expanded this way and such a loop is rejected.
- **A loop-carried variable keeps one type.** Triton 3.7.1 rejects a
  variable that enters a `range` loop and leaves its body with another dtype
  or shape; the DSL rejects the same programs. Triton unrolls a
  `tl.static_range` loop and accepts the change there; the DSL then expands
  the iterations when the count is a literal, and rejects the loop when the
  count is a named constant.
- **After a `range` loop its index is undefined.** Triton 3.7.1 leaves the
  name `ub.poison` after the loop, whatever it held before. The DSL rejects a
  read of it until it is assigned again. A `while` loop is different: its
  counter is advanced by the body and keeps its final value. The DSL
  recognises a `while` by its lowered shape (the range starts at the counter
  and the body ends by incrementing it), so a `for` loop written in that
  shape by hand is not rejected.
- **A loop whose step is 0 has no value.** Triton compiles `range(a, b, 0)`
  as it stands and the loop does not terminate. Loop lemmas therefore take a
  nonzero step.
- **A `tl.static_range` index is a Python integer.** Triton unrolls the
  loop, so `j * 0.1`, `j + 0.5` and `j / 3` are Python double arithmetic and
  the result is a Python float. The DSL computes it in double precision and
  then treats it as Triton treats any Python float: an fp32 constant, which
  a bf16 or fp16 tensor beside it in `+ - *` or `tl.where` takes converted to
  its own type, while `/`, `tl.maximum`, `tl.minimum` and a comparison widen
  that tensor to fp32. In arithmetic with an fp64 tensor, as the other
  branch of its `tl.where` and as the fill of an fp64 `tl.full`, the constant
  is the double itself; in a comparison, `tl.maximum`, `tl.minimum` and
  `tl.cast` it is the fp32 constant widened. Such a float assigned to a
  variable (`r = j * 0.1`) is an fp32 tensor in Triton, as any assigned
  float is: the variable holds the fp32 value of the double. Double division is modelled as the
  correctly rounded quotient, which is what Python computes.
- An unsigned scalar whose origin the DSL has not recorded (a `tl.for`
  index, for example) is accepted beside dyadic float literals only (`0.5`,
  `2.0`), and the result is the fp32 tensor reading.
- `tl.store(ptr, value, dtype=...)`, where `dtype` must match the stored dtype.
- `tl.store(bp, value, boundary_check=([axes...] : List Nat))`

Unknown kwargs are rejected. For block pointers, `boundary_check` is supported
only on block-pointer `tl.load` / `tl.store`; it cannot be mixed with `mask` or
`other`. The only modeled `padding_option` is `"zero"`.

The executable checker rejects block-pointer metadata rank mismatches
(`parentShape`, `blockShape`, `strides`, and `offsets` must have the same
rank) and statically visible `tl.advance` underflow. Runtime execution remains
total for unchecked terms; theorem statements should use `BlockPtr.WellFormed`,
`BlockPtr.CheckedAxesValid`, and `BlockPtr.AdvanceNonnegative` when they rely
on Triton-style well-formed block pointers.

Masked load semantics:

- If `mask` is true, read memory.
- If `mask` is false and `other` is supplied, return `other`.
- If `mask` is false and `other` is omitted, Triton leaves the value
  undefined; VeriTile models this through `BlockState.undef`.

Masked store semantics:

- If `mask` is true, write the lane.
- If `mask` is false, leave memory unchanged.

## Memory Model

VeriTile models a limited first-class pointer value as:

```lean
RegionName × Nat
```

The runtime memory model is typed at the cell boundary:

```lean
RegionName → Nat → MemCell
```

The proof-facing Real compatibility API remains `BlockState.readMem` /
`BlockState.writeMem`, so existing mathematical correctness theorems keep their
Real-valued observation surface. In other words, the old theorem-facing
`RegionName → Nat → ℝ` view still exists as an API layer, but it is no longer
the runtime storage representation.

Region dtype contracts are modeled separately in `VeriTile.Triton.Memory.Typing`:

```lean
RegionTyping := RegionName → TileDType
Kernel.RespectsRegionTyping Γ k
```

This is a lightweight static layer. It checks that named-region loads/stores
use the dtype declared by `Γ`, while execution stores typed `MemCell`s. For
pointer-valued loads/stores, statically visible `$(region)` pointer bases are
checked against `Γ`; pointer registers are treated as dynamic/external values
in this layer.

The optional executable checker adds diagnostics and pointer provenance
tracking without replacing the proof-side contract:

```lean
RegionEnv := RegionName → Option TileDType
Kernel.check Γ k
Kernel.checkStrict Γ k
```

`Kernel.check` runs in lax mode and skips undeclared regions; `checkStrict`
reports undeclared regions. The checker tracks register dtype/shape
consistency, pointer and block-pointer provenance through assignments, direct
and pointer-derived load/store dtype mismatches, and basic block-pointer
metadata sanity, including rank equality and static block-pointer advance
underflow. A unified `BlockPtrSummary` carries block-pointer region, optional
parent rank, and optional static offsets through simple expressions and
registers, so checks continue across simple assignment and `tl.advance`
chains. It deliberately does not prove bounds, aliasing,
launch coverage, page ownership, or IEEE/hardware dtype fidelity.
The first proof-facing bridges are available as
`checkBlockPtrMetadata_ok`, `checkBoundaryAxes_ok`, and
`checkStaticAdvanceNonnegative_ok`; summary-level bridges
`BlockPtrSummary.ofStaticChecked_ok`,
`BlockPtrSummary.ofDynamicOffsetsChecked_ok`,
`BlockPtrSummary.checkedAdvance_ok`, and
`BlockPtrSummary.checkBoundary_ok` cover construction and propagation. These
lemmas turn successful local checker calls into the corresponding theorem-side
block-pointer contracts.
The convention for these local obligations is: checker code and decidable
contracts share executable `BlockPtr.*Valid` / axis-level Bool helpers,
theorem statements expose Prop wrappers such as `BlockPtr.WellFormed` and
`BlockPtr.AdvanceNonnegative`, and `_ok` lemmas bridge successful checker
results to those Prop contracts.

Pointer values can be used inline, assigned, and reused:

```lean
ptrs := $(xReg) + offs
x := tl.load(ptrs)
ptrs2 := ptrs + stride
```

This is intentionally narrower than CUDA/Triton pointers: VeriTile supports
pointer base creation from a `RegionName`, pointer plus `.nat` offsets, and
load/store through pointer-valued registers. It also models block pointers as
first-class `.blockPtr` tile values carrying base region, base offset, parent
shape, block shape, strides, and logical offsets. Block-pointer load/store
computes each lane address from that layout; out-of-bounds checked load lanes
return zero, and out-of-bounds checked store lanes leave memory unchanged. It
does not yet model pointer casts, pointer comparison, hardware/TMA block-pointer
behavior, or a typed address space. For proof-facing contracts, use
`BlockPtr.WellFormed` for metadata rank equality, `BlockPtr.CheckedAxesValid`
for `boundary_check` axes, and `BlockPtr.AdvanceNonnegative` for signed
`tl.advance` deltas.

Offsets are explicit `.nat` expressions. For higher-dimensional tensors, the
user supplies strided offset formulas such as:

```lean
b * stride_b + h * stride_h + i * stride_s + d * stride_d
```

Public theorem surfaces use `TensorView.loaded` / `TensorView.observe` to
connect those formulas to mathematical tensor slices. Internally, proofs may
still use the lower-level `InputAt` escape hatch for arbitrary offset maps and
then package the result as a `TensorView`. Aliasing is represented by choosing
equal or distinct `RegionName`s; arbitrary pointer alias analysis beyond those
named regions is not modeled. See
[`GpuMemoryModel.md`](/VeriTile/architecture/gpu-memory-model/) for the GPU memory hierarchy scope
and the sequential-consistency assumptions. See
[`SemanticCaveats.md`](/VeriTile/architecture/semantic-caveats/) for the semantic assumptions that
affect theorem interpretation.

## Floating-Point Model

Arithmetic is currently an `ℝ` abstraction:

- Real data is modeled as `WithBot ℝ`.
- `-inf` is modeled exactly as `⊥`.
- `exp ⊥ = 0` and `sigmoid ⊥ = 0` are built into the semantics.
- Memory stores demote `⊥` with a default value; well-formed kernels should not
  store `⊥`.

What this means: theorems prove real-valued mathematical correctness, not
bit-level IEEE-754 equivalence. Concrete IEEE rounding, NaNs, signed zeros,
overflow, underflow, denormals, exception flags, hardware dot precision, and
fast-math rewrites are not fully modeled. The separate `RoundingModel` layer
applies abstract rounding at explicit float casts and stores, with real-channel
identity (`round_real`) and idempotence (`round_idem`). These contracts do not
establish hardware numerical error bounds. See
[`SemanticCaveats.md`](/VeriTile/architecture/semantic-caveats/) for the review checklist around
partial math functions, fixed-width integers, pointer offsets, and total
memory reads.

The core AST uses one dtype-indexed memory form:

```lean
Op.load    : TileDType → MemAccess shape → MaskOpt dtype shape → Op ...
Stmt.store : TileDType → MemAccess shape → Op ... → MaskOpt dtype shape → Stmt
```

The public DSL defaults `tl.load` to `.real`, but accepts `dtype=...` with
`tl.float32`, `tl.float16`, `tl.bfloat16`, `tl.int32`, `tl.int64`, `tl.uint32`,
or `tl.uint64` to produce typed memory nodes. The narrower spellings
`tl.int8`, `tl.int16`, `tl.uint8`, and `tl.uint16` are also accepted.
All `tl.uint*` spellings map to VeriTile's `.nat` channel for nonnegative
index/block-table values. All `tl.int*` spellings map to VeriTile's `.int`
channel, a mathematical signed-integer abstraction with no bit-width or
overflow semantics. `tl.store`
converts the value to the declared element type of its destination and
otherwise takes the dtype of the value being stored, with optional matching
`dtype=` syntax for Triton-like surface spelling.

Float theorem policy: exact algorithm contracts use mathematical values.
Rounding contracts use `execR` and retain representable cast/store events in
the projected kernel. The compute-facing DSL surface is
`ComputeKernel`; `ComputeKernel.ComputeCorrect` and
`ComputeKernel.ComputeRefine` project successful compute kernels to the
algorithm layer through `toAlgorithm?`, with an optional `GapPolicy` for
recording externally checked compute-to-algorithm gap contracts. Existing
float-facing theorems can still use erasure equations such as
`k.eraseDType = realK` to reuse Real proofs for dtype-annotated algorithm
kernels. Lean proofs do not establish bit-level IEEE-754 equivalence:
`GapPolicy` is an optional theorem-level hook for recording externally
checked compute-to-algorithm contracts, not an automated test runner. For
empirical validation against real GPU runs, the repository currently provides
the executable interpreter (`VeriTileInterp` / `veritile-run`, proved adequate
against `FP.Structural.exec` via `VeriTile.Interp.interp_eq_structural_exec`
and bridged to `exec ∘ toAlgorithm?` via `VeriTile.Interp.bridge_exec`; see
`documents/InterpInterface.md`), the dev/GPU exchange harness (`scripts/interp/`,
`scripts/gpurun/`, `documents/GpuExchangeProtocol.md`), CPU interpreter
regression and family checks (`tests/interp/`), and completed sm_90 smoke
comparisons (`experiments/interp_gpu/reports/seq-smoke-001.md`, [#137]/[#1532];
`experiments/interp_gpu/reports/tilelang-gemm-sm90.md`, [#137]/[#1533]). No
general automated differential-testing pipeline extracts Triton source from
arbitrary `ComputeKernel` definitions (syntactic Python-to-Lean body
correspondence for selected benchmarks is checked separately by
`scripts/bench/generate_jit_correspondence.py`). Full sequential GPU
comparison across the registered benchmark corpus (`seq-full-001`,
`experiments/interp_gpu/reports/seq-full-001.md`) has its request and CPU
reference hashes committed and is awaiting sm_90 GPU results and mismatch
classification ([#138], [#139], [#1597]; epic [#313]); verified-pair GPU
agreement and timing runs are tracked in [#260] and [#258]. These
definitions live in `VeriTile.Triton.Correctness` and `VeriTile.Triton.Float`; see [`EraseDType.md`](/VeriTile/architecture/erase-dtype/) for
the compute/algorithm split and bitcast
policy.

## Deterministic random values

`tl.rand(seed, offsets)` lowers to an explicit `Op.rand` carrying the source
seed/offset integer types and the Philox round count. Supported source types
are int32, int64, uint32 and uint64. The default is ten rounds; a positional
third argument or `n_rounds=` can select a nonnegative constexpr, including
zero. Both operands are evaluated and checked against their declared source
ranges, including the seed when the offset tile is empty.

The primitive computes the actual Philox bits and the canonical binary32
conversion, retaining both the integer-to-float rounding and the subsequent
rounded multiplication. Its finite real projection lies in `[0, 1-2^-24]`.
Both `evalOp` and `evalOpR` use that projection; ambient rounding does not
replace the generator's intrinsic binary32 conversion. Structural FP
evaluation injects the same result bits through `fp32Bits`. A surrounding
cast to fp64 retains the inner binary32 random value.

External scalar seeds require a direct typed binding, for example
`seed_arg = $((seed : Int))`, followed by
`tl.source_integer seed_arg = tl.int32`. This metadata records source
provenance; it does not prove native overflow safety. Symbolic block sizes
use the fully rooted `_root_.VeriTile.Triton.Random.i32ArangeSize` adapter
with an `ArangeSizeDomain` proof: positive, power of two and at most 2^20.
The corresponding rooted `i32NatConstexpr` and `roundsConstexpr` adapters
preserve explicit constexpr values. Unknown source widths or unproved
symbolic arange sizes are rejected. Intermediate source-index arithmetic,
native launch validity and source-to-Lean correspondence require separate
proofs or evidence.

This deterministic primitive supplies the values needed for seeded dropout.
It does not establish dropout's complete execution, IO/frame, source fidelity
or native numerical behavior, and it does not certify probability
distributions, mutable RNG state or a general stochastic program model.

## Operator and Syntax Coverage Checklist

This table is the current operator-coverage contract for GitHub issue #1.
`Supported` means the syntax has a Lean AST constructor or accepted DSL
lowering, operational semantics, and at least the proof surface needed by the
current examples. `Limited` means VeriTile has a deliberately narrow version
of the Triton feature. `Gap` means kernels using the feature are outside the
current semantic contract.

| Area | Status | Coverage |
| --- | --- | --- |
| Scalar/tile constants | Supported | Real literals, context-sensitive `$(x)`, `-inf` / `-float("inf")`, register refs |
| Program IDs | Limited | `tl.program_id(axis)` and `tl.program_id(axis=axis)` for literal or antiquoted `Nat` axes; ND grid quantification is available through `GridIndex` / `Kernel.ForAllPrograms`, but no launch executor is modeled |
| Grid dims | Limited | `tl.num_programs(axis)` / `tl.num_programs(axis=axis)` reading `BlockState.numPids` (default `1`); `withGridIndex` sets it from the launch grid |
| Loops | Supported | Bounded `tl.for`; `tl.static_range` alias backed by the same loop AST |
| Conditionals | Limited | Scalar `if cond { ... }` and `tl.if cond { ... }` (and `... else { ... }`); no `break` or `continue` |
| Multi-assign | Supported | `x, y = e1, e2` parallel binding; `value, index = tl.max(..., return_indices=True)` tuple-op binding |
| Arithmetic | Supported | `+`, `-`, `*`, `/` on same-channel numeric operands; `//`, `%` on integer channels; `tl.cdiv` on `.nat`; `ptr + nat` for pointer offsets |
| Comparisons | Supported | `<`, `<=`, `==`, `>`, `>=`, `!=` on `.real` or `.nat` |
| Boolean ops | Supported | `tl.logical_and`, `tl.logical_or`, `tl.logical_not`, plus `&`, `|`, `~` mask spellings |
| Nat bitwise ops | Limited | `&`, `|`, `^`, `<<`, `>>` on `.nat`; no `.nat ~` and no signed fixed-width bitwise semantics yet |
| Pointwise select | Supported | `tl.where(cond, a, b)` with scalar lifting and matching non-scalar shapes |
| Unary math | Supported | `tl.exp`, `tl.exp2`, `tl.log`, `tl.log2`, `tl.sigmoid`, `tl.sqrt`, `libdevice.tanh`, `tl.sin`, `tl.cos`, `libdevice.tan`, `libdevice.atan`, `libdevice.cosh`, `libdevice.sinh`, `tl.erf`, `tl.extra.cuda.libdevice.erf`; floating dtype tags project to `.real` for algorithm proofs |
| Reductions | Supported | `tl.sum`, `tl.max` with optional `axis=` (or positional axis) and `keep_dims` over `.real` or floating-tagged tiles; floating tags project to `.real`; `tl.max(..., return_indices=True)` returns a value/index tuple via multi-assign |
| Directed scans | Limited | `tl.cumsum`, `tl.cumprod`, `tl.associative_scan(x, sum/prod/max/min, axis=N)` with optional `reverse=True/False` (prefix/suffix fold) over `.real` or floating-tagged tiles; no arbitrary combine functions |
| Index/order ops | Limited | `tl.argmax`, `tl.argmin`, `tl.sort` over `.real` or floating-tagged tiles with static `axis=N`; arg ties return the smallest axis index, sort is ascending |
| Broadcast | Supported | ND same-dim, scalar-to-tile, and dimension-`1` expansion |
| Shape construction | Limited | `tl.arange`, `tl.full`, `tl.zeros`, rank-1 `[:, None]` / `[None, :]`, literal-axis `tl.expand_dims` |
| Shape/view ops | Limited | `tl.reshape`, `tl.view`, `tl.ravel`, `tl.permute`, `tl.flip`, `tl.join`, projection-form `tl.split(x, 0|1)` |
| Transpose | Supported | `tl.trans(e)` swaps trailing two axes; arbitrary static permutations use `tl.permute(e, [axes])` |
| Matrix multiply | Supported | `tl.dot(a, b)` and accumulator form `tl.dot(a, b, acc)` over mathematical `ℝ` |
| Bitcast | Limited | 32-bit compute payloads `tl.uint32` / `tl.int32` / `tl.float32`; constant uint32 patterns project to algorithm values, runtime bitcast is expressible but compute-only |
| Loads | Limited | Pointer-expression load, optional `mask`, optional `other`, optional `dtype=` for float/int*/uint* spelling-only integer channels; block-pointer load with `boundary_check` and `padding_option="zero"` |
| Stores | Limited | Pointer-expression store, optional `mask`, value converted to the declared element type of the destination (else dtype inferred from value), optional matching `dtype=`; block-pointer store with `boundary_check` |
| Memory bounds safety | Limited | `Kernel.MemorySafe` / `ComputeKernel.MemorySafe` prove active-lane region bounds for direct, pointer, and block-pointer memory operations; no alias, race, frame, or permission model |
| Memory frame contracts | Limited | Predicate-level `WriteFootprint`, `BlockState.WriteWithin`, `Stmt.StoreAddressesWithin`, and `Kernel.ExecFrame` surface for single-program write-frame reasoning; `tileImage` / `activeTileImage` helpers cover common store footprints, and unrelated-region preservation helpers cover common frame readback goals |
| Disjoint grid composition | Limited | `Kernel.GridFrames`, `GridWritesDisjoint`, and `mergeFrames` merge explicit per-program frames with pairwise-disjoint write footprints; no overlapping writes or scheduling semantics |
| Tensor views | Supported | Strided `TensorView.loaded` / `TensorView.observe` wrappers for theorem statements |
| Integer memory | Limited | Typed cells plus typed load/store support Nat/index and mathematical signed-Int HBM values; no richer signed/unsigned width lattice yet |
| Randomness | Limited | Deterministic `tl.rand` with explicit source integer profiles, Philox rounds and canonical binary32 conversion; no mutable RNG or probabilistic model |
| Indirection | Limited | Typed index loads can feed pointer arithmetic for gather/paged-KV style data-dependent addresses (#1); no alias/bounds/page-ownership proof layer yet |
| Block pointers | Limited | `tl.make_block_ptr`, `tl.advance`, block-pointer load/store with checked-axis zero padding / store skip; no hardware/TMA behavior |
| Atomics / async / barriers | Limited | `tl.atomic_add` has an AlgKernel `Stmt.atomicAdd` marker, sequential single-program semantics, trace payload vocabulary, and a Real grid-merge sum theorem. `tl.atomic_xchg` / `tl.atomic_cas` now project to return-valued `Stmt.atomicRMW` markers and have single-cell RMW fold semantics, executable statement semantics, stateful trace emission, and a single-cell grid launcher relation with an explicit linearization witness. The generic atomic grid theorems have no instance for kernels whose atomics change the cell ([#790]). Other `tl.atomic_*`, `tl.async_copy`, `tl.async_wait`, and `tl.debug_barrier` lower to compute-facing failure markers only; async/TMA discipline remains documented but not implemented; no full scheduler, executable barriers, executable async copy semantics, TMA AST, or IEEE atomic semantics (#1) |
| Floating point fidelity | Limited | Mathematical values and abstract cast/store rounding models; no full IEEE-754 hardware semantics (#1) |

## Expressiveness Matrix

This matrix answers a different question from the operator checklist: if a
user starts with a real Triton kernel, what kind of gap would block writing it
faithfully in the current Lean DSL?

| Pattern | Status | Gap type | Practical impact |
| --- | --- | --- | --- |
| Dense elementwise kernels | Mostly supported | Proof/theorem surface | Pointwise arithmetic, masks, casts, pointer values, and TensorView observation are available; richer dtype/memory claims still use the real abstraction. |
| Softmax / reductions / LayerNorm / Welford | Supported for current examples | Proof engineering | Core reductions, loops, masks, and TensorView wrappers exist; new kernels mainly need invariants and theorem packaging. |
| FlashAttention-style dense tiled kernels | Supported for FA-1 forward and FA-1 backward core surfaces | Proof engineering + limited semantics | Dot, transpose, causal/boundary masks, D-tail, 4D views, Real backward math, strided stripped backward, and a 4D full-sequence backward wrapper are covered. The concrete atomic-`dQ` launcher results are vacuous for nonzero atomic contributions ([#790]); async/shared-memory/hardware dot fidelity remain out of scope. |
| First-class pointer expressions | Limited | Surface + lightweight semantics | `ptrs := $(r) + offs`, pointer registers, pointer load/store, and pointer offset updates work for `RegionName × Nat`; no pointer casts/comparison/alias analysis. |
| Block pointers / `boundary_check` | Limited | Surface + sequential semantics | `tl.make_block_ptr`, `tl.advance`, zero-padded checked loads, and checked store-skip work; no `order`, non-zero padding, TMA, or hardware behavior. |
| Typed floating memory | Limited | Semantic abstraction | `dtype=tl.float32/fp16/bf16` creates typed floating nodes and erases to real for algorithm proofs; IEEE rounding is not modeled. |
| Integer / bool tensor memory | Limited | Dtype coverage | Typed cells plus typed load/store support Nat/index and mathematical signed-Int HBM values; no complete Triton integer-width lattice yet. |
| Indirect / gather addressing | Limited | Surface + view semantics (#1) | Typed index tensor loads can drive pointer arithmetic and ordinary masked loads; alias analysis, bounds proof, page ownership, and paged FA-1 equivalence are not modeled yet. |
| Active-lane memory bounds | Limited | Lean proof predicate (#1) | `Kernel.MemorySafe` checks direct region offsets, dynamic pointer addresses, mask activeness, and `boundary_check` block-pointer lanes against `RegionBounds`; no race freedom, frame theorem, or permission accounting. |
| Single-program write footprint/frame | Limited | Predicate-level frame contract + extraction helpers | `WriteFootprint := (RegionName × Nat) → Prop` and `BlockState.WriteWithin` state that an execution only modified cells inside a supplied footprint; `tileImage` / `activeTileImage` helpers extract direct, masked, and checked block-pointer store footprints. |
| RNG / dropout | Limited | Deterministic value semantics | Profiled `tl.rand` is modeled; complete dropout source/IO/FP proofs and state/probabilistic semantics remain separate obligations. |
| Atomics / async / shared memory / barriers | Limited | Atomic-add slice + concurrency boundary (#1) | `tl.atomic_add` has a proof-facing marker and Real trace/grid-sum theorem; `tl.atomic_xchg` / `tl.atomic_cas` have return-valued algorithm markers, single-cell RMW fold semantics, executable statement/trace integration, and a single-cell grid launcher relation. The generic atomic grid theorems have no instance for kernels whose atomics change the cell ([#790]); remaining unsupported atomic family members and async/barrier surfaces fail projection explicitly; async/TMA, shared memory, barriers, full scheduling, and IEEE atomic behavior remain gaps. |
| Whole-grid launch semantics | Limited | ND grid theorem surface + disjoint/atomic merge (#1) | `GridIndex`, `BlockState.withGridIndex`, `Kernel.ForAllPrograms`, and `ForAllProgramsSome` quantify per-program correctness; `Kernel.mergeFrames` handles pairwise-disjoint footprints, `Kernel.mergeFramesWithAtomic` handles selected Real atomic-add contributions, and `Kernel.GridLaunchedRMW` handles one order-sensitive RMW cell with an explicit linearization witness. These generic atomic launch results have no instance for kernels whose atomics change the cell ([#790]). No full race/scheduler/interleaved executor. |
| Python/Triton source ingestion | Gap | Front-end/lifter (#1) | Users must write Lean `triton { ... }`; decorators, Python-side constexpr execution, and general Python control flow are not parsed. |
| Type checking / pointer provenance | Limited | Optional checker (#1) | `Kernel.check` / `checkStrict` track register dtype/shape, pointer and block-pointer provenance, dtype mismatches, and basic block-pointer metadata; no bounds, alias, launch, or page-ownership proof. |

Recommended near-term priority for expressiveness is to remove core semantic
gaps before building a full Python lifter: stateful/probabilistic RNG and dropout integration (#1),
atomics/async/concurrency (#1), and bounds/memory-safety assumptions (#1).
A lifter is only useful for kernels whose operations are already representable.

## Unsupported or Not Yet Faithfully Modeled

- Full IEEE-754 floating-point semantics.
- Block-pointer hardware/TMA behavior and unsupported padding options beyond
  `"zero"`.
- Full CUDA/Triton pointer semantics beyond `RegionName × Nat` pointer values.
- Arbitrary pointer alias analysis beyond named-region equality.
- General Python/Triton JIT semantics, decorators, meta-parameter execution,
  and Python control flow outside the embedded `triton { ... }` block.
- Atomic-family members beyond the current limited `atomic_add` /
  `atomic_xchg` / `atomic_cas` algorithm slices.
- Async copy / TMA / shared-memory staging.
- Barriers and inter-program or inter-warp synchronization.
- Full grid launch execution. `GridIndex` / `Kernel.ForAllPrograms` provide a
  theorem surface for quantifying over every program instance in an ND grid,
  but VeriTile still does not model a sequential or concurrent launch executor,
  overlapping ordinary writes, races, full CUDA atomic memory ordering, or
  scheduling.
- Caches and performance hints such as `cache_modifier`, `eviction_policy`,
  `volatile`, or `is_volatile`.
- Higher-rank bracket slicing beyond the currently supported rank-1
  `[:, None]` / `[None, :]` forms. Use `tl.expand_dims(e, axis=N)` for
  explicit unit-axis insertion.
- Integer widths, overflow, signedness, and signed bitwise behavior. The `.nat`
  channel is mathematical `Nat`.

## Documentation Generation

There is no automatic documentation generator for this subset yet. A useful
future tool would extract the raw DSL syntax / `Op` constructors into a table,
then compare it against this document. That would catch drift such as
"implemented but undocumented" or "documented but no longer accepted".

For now this document is manually maintained because the important artifact
claim is semantic, not just syntactic: the gaps above require human judgment.

<!-- generated by scripts/census/triton_coverage.py: begin; do not edit up to the end marker -->

## Triton 3.5.1 Coverage Matrix (generated, unreviewed)

Ticket A1.1 (issue #75 of the fork `VeriInfra-Lab/VeriTile-2`; every issue number in this section is an issue of that fork). **This section is generated and has not been reviewed.** It is written by `scripts/census/triton_coverage.py`; edit the generator, not the text between the two marker comments. The sections above it are maintained by hand and are not changed by the generator.

The matrix compares the public surface of Triton 3.5.1 with the `syntax` declarations of the `triton { }` macro. It is a comparison of source text: the macro was not run, and a rule says that a spelling parses, not that its meaning is modelled.

### Regenerating

The generator reads one checkout per pin, in a directory of your choice, each named `<repository>@<full commit hash>`: the pins of `scripts/census/targets.tsv` (the loop in `documents/census/MinimalSyntax.md` fetches them) and the two below. From the root of this repository:

```sh
sources=/path/to/the/directory/of/checkouts
for pin in \
  https://github.com/triton-lang/triton@0add68262ab0a2e33b84524346cb27cbb2787356 \
  https://github.com/VeriInfra-Lab/VeriTileBench@750a79190dfb33539e4868a51629f6db5303d91d; do
  url=${pin%@*}; commit=${pin##*@}; d="$sources/$(basename "$url")@$commit"
  git init -q "$d" && git -C "$d" fetch -q --depth 1 "$url" "$commit" && git -C "$d" checkout -q FETCH_HEAD
done
python3 scripts/census/triton_coverage.py scripts/census/targets.tsv "$sources" --update documents/TritonSubset.md
python3 site/scripts/sync-docs.py
```

The second command rewrites this section; the third refreshes the copy of this page under `site/`, which `scripts/check_docs.py` compares. The checkouts are data: Python files are parsed with `ast`, Lean files are read as text, and nothing is imported or run. Equal inputs give equal bytes.

### Inputs

- Triton: `0add68262ab0a2e33b84524346cb27cbb2787356`, the tag `v3.5.1`. The rows are the names of `triton.language.__all__` in `python/triton/language/__init__.py`. A function has one more row per optional parameter of its signature (a class: of its `__init__`; names starting with `_` are left out) and per keyword that a scanned kernel passes.
- The macro: the `syntax` declarations in the 143 Lean files under `VeriTile/Triton/DSL/` of this repository, 454 declarations. File names in the table are relative to that directory.
- Target kernels: the files that `scripts/census/targets.tsv` lists for the front ends Triton (23 kernels) and Triton-distributed (78 kernels), scanned by `scripts/census/scan.py` as in `documents/census/MinimalSyntax.md`. A kernel is charged with the constructs of the functions of its own file that it reaches.
- Benchmark kernels: the 183 files `bench/tritonbench_g/*/*.py` of `VeriInfra-Lab/VeriTileBench` at `750a79190dfb33539e4868a51629f6db5303d91d`; a file counts when a kernel in it uses the construct. The map (#1) names no commit of that repository. It says the benchmark requires VeriTile at `3bf30ea`, and this is the one commit whose `lake-manifest.json` pins that revision.

### How a row is decided

Each declaration is read as a form: its atoms as written, with a placeholder for each non-terminal. Only declarations of the categories `tritonExpr`, `tritonStmt`, `tritonDType` count, which are the ones a `triton { }` block is parsed with.

- **rule**: a form spells the construct. For a call, the form contains `tl.name(`; for a dtype or another value, the bare `tl.name`; for a statement kind, the form has the shape of the statement. The basis column gives the category and the lines of the declarations.
- **no rule**: no form spells it.
- **partial**: a rule exists and the generator found a limit: the expander lowers the call to a failure marker (`effectMarker "tl.name"`), a keyword row of the call has no rule, or only some spellings of a statement kind have a declaration.
- A keyword row `tl.name(k=)` has a rule when a form of the call spells `k=`. When the form has a keyword position that takes any name (`<ident>=`, directly or through a keyword category), the syntax accepts the keyword and the expander decides. Then: if the word `k` occurs in no file of the directory outside comments, nothing can recognise it, and the row is **no rule**; otherwise the row is decided **by reading** or is **not determined**.
- **by reading**: the basis contains "by reading" and names the file and line relied on. The generator holds these entries and checks that the line still contains the text that was read; if it does not, the row becomes "not determined".
- **never (PTX boundary)**: excluded by the map (#1), whatever the macro accepts.
- **not determined**: neither the test nor a reading settles it.

The ticket column names the ticket of epic A1 (#299) that owns a gap, for rows whose status is not "rule".

- #76 (A1.2): the tensor-descriptor names, and `.load` and `.store` when every target kernel that calls them also calls `tl.make_tensor_descriptor`.
- #77 (A1.3): every other row that a target kernel uses, because A1.3 covers `tl.range` and "any other name the census shows a target kernel needs". "if it is a gap" is added when the status is not "no rule". The assignment applies that sentence of the ticket and nothing else, so it also takes in statement kinds, builtins and methods, which are not names of Triton.
- No ticket: a row that no target kernel uses, which A1.3 leaves as a parse failure; `With`, when every target kernel that uses it calls `dl.simt_exec_region`; a value whose uses the census does not count. Benchmark counts do not assign a ticket.
- A row whose status comes from other rows points to them.

### Where the decisions can be wrong

- A rule is evidence that a spelling parses. The expander behind it can still reject an argument form, a dtype or a shape, and only the failure markers and the entries read by hand are looked at. "rule" is not "supported" in the sense of the checklist above.
- Only the call name and the keyword names are compared: not the number of positional arguments, not the values of keywords (the macro writes `true` where Python writes `True`), not operators, subscripts, conditional expressions or the targets of assignments. The census does not report those.
- "no rule" means that no declaration names the construct. A declaration that takes any name, the call of a bound helper `<ident>(...)`, can still parse such a call; it is accepted only for helpers bound outside the block. Whether Lean reports a construct without a rule as a parse error or as an elaboration error was not determined.
- The word test for keywords assumes that an expander recognises a keyword by naming it. An expander that ignores every keyword would be missed; the ones found by reading are the failure markers.
- The census resolves imports, so the spelling a kernel uses is not known. A call has a rule when a declaration spells its full name or its last two components (`libdevice.exp(`); the basis says which.
- For a statement kind the census gives the kind, not the operator of an augmented assignment or the annotation of an annotated one. Where only some spellings have a declaration, it is not known whether the kernels use the others; the ticket column then says "if it is a gap".
- Counts are of kernels whose source uses the construct by that name. A method call (`x.sum()`) and the function (`tl.sum(x)`) are different rows. A parameter passed by position is counted in the row of the call, not in its keyword row. Values that are not called (dtypes, modules, `tl.constexpr` as an annotation) are not counted by the census: their count is `-`.
- Whole files are scanned, so kernels that no target reaches are counted, and helpers imported from another file are not followed (see `documents/census/MinimalSyntax.md`).

### Totals

341 rows.

| status | rows | decided mechanically | decided by reading |
| --- | --- | --- | --- |
| never (PTX boundary) | 7 | 6 | 1 |
| no rule | 149 | 138 | 11 |
| not determined | 2 | 1 | 1 |
| partial | 54 | 45 | 9 |
| rule | 129 | 94 | 35 |

### `triton.language.__all__` (139 names)

| construct | status | basis | Triton (23) | Triton-distributed (78) | bench (183 files) | ticket |
| --- | --- | --- | --- | --- | --- | --- |
| `tl.PropagateNan` | no rule | no declaration spells `tl.PropagateNan` | - | - | - | not determined: uses are not counted |
| `tl.TRITON_MAX_TENSOR_NUMEL` | no rule | no declaration spells `tl.TRITON_MAX_TENSOR_NUMEL` | - | - | - | not determined: uses are not counted |
| `tl.abs(...)` | rule | `tritonExpr` `Syntax.lean:98` | 1 | 2 | 6 |  |
| `tl.add(...)` | no rule | no declaration spells `tl.add(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.add(sanitize_overflow=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.advance(...)` | rule | `tritonExpr` `Syntax.lean:247-249` | 0 | 0 | 9 |  |
| `tl.advance(offsets=)` | rule | a keyword position exists (`Syntax.lean:249`), so the expander decides; by reading `Expansion/Main.lean:1927` | 0 | 0 | 1 |  |
| `tl.arange(...)` | rule | `tritonExpr` `Syntax.lean:45-46` | 22 | 40 | 178 |  |
| `tl.argmax(...)` | partial | `tritonExpr` `Syntax.lean:226`; a keyword below has no rule | 0 | 0 | 2 | see its keyword rows |
| `tl.argmax(tie_break_left=)` | partial | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:743`: only the literal `True` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.argmax(keep_dims=)` | no rule | a keyword position exists (`Syntax.lean:203-204, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:715`: rejected | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.argmax(axis=)` | rule | a keyword position exists (`Syntax.lean:200-201, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:705`: a numeric literal | 0 | 0 | 1 |  |
| `tl.argmin(...)` | partial | `tritonExpr` `Syntax.lean:227`; a keyword below has no rule | 0 | 0 | 0 | see its keyword rows |
| `tl.argmin(tie_break_left=)` | no rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:720`: rejected: only `tl.argmax` takes the keyword (`Expansion/Compute.lean:729-732`) | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.argmin(keep_dims=)` | no rule | a keyword position exists (`Syntax.lean:203-204, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:715`: rejected | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.associative_scan(...)` | rule | `tritonExpr` `Syntax.lean:225` | 0 | 0 | 0 |  |
| `tl.associative_scan(reverse=)` | rule | a keyword position exists (`Syntax.lean:207-208, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:654` | 0 | 0 | 0 |  |
| `tl.assume(...)` | no rule | no declaration spells `tl.assume(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.async_task(...)` | no rule | no declaration spells `tl.async_task(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_add(...)` | partial | `tritonStmt` `Syntax.lean:407`; a keyword below has no rule | 0 | 2 | 6 | see its keyword rows |
| `tl.atomic_add(mask=)` | rule | a keyword position exists (`Syntax.lean:186-187, 190`), so the expander decides; by reading `Expansion/Memory.lean:517` | 0 | 1 | 6 |  |
| `tl.atomic_add(sem=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`) and no file mentions `sem` | 0 | 2 | 0 | #77 |
| `tl.atomic_add(scope=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`), so the expander decides; by reading `Expansion/Memory.lean:527`: rejected as an unknown keyword | 0 | 2 | 0 | #77 |
| `tl.atomic_and(...)` | partial | `tritonStmt` `Syntax.lean:410`; lowers to a failure marker only (`Expansion/Main.lean:3974`) | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_and(mask=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_and(sem=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_and(scope=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_cas(...)` | partial | `tritonExpr` `Syntax.lean:319`; `tritonStmt` `Syntax.lean:414`; a keyword below has no rule | 0 | 0 | 1 | see its keyword rows |
| `tl.atomic_cas(sem=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`) and no file mentions `sem` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_cas(scope=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`), so the expander decides; by reading `Expansion/Main.lean:2770`: any keyword is rejected | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_max(...)` | partial | `tritonStmt` `Syntax.lean:408`; lowers to a failure marker only (`Expansion/Main.lean:3970`) | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_max(mask=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_max(sem=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_max(scope=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_min(...)` | partial | `tritonStmt` `Syntax.lean:409`; lowers to a failure marker only (`Expansion/Main.lean:3972`) | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_min(mask=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_min(sem=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_min(scope=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_or(...)` | partial | `tritonStmt` `Syntax.lean:411`; lowers to a failure marker only (`Expansion/Main.lean:3976`) | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_or(mask=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_or(sem=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_or(scope=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_xchg(...)` | partial | `tritonExpr` `Syntax.lean:318`; `tritonStmt` `Syntax.lean:413`; a keyword below has no rule | 0 | 0 | 1 | see its keyword rows |
| `tl.atomic_xchg(mask=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`), so the expander decides; by reading `Expansion/Main.lean:2770`: any keyword is rejected | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_xchg(sem=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`) and no file mentions `sem` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_xchg(scope=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`), so the expander decides; by reading `Expansion/Main.lean:2770`: any keyword is rejected | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_xor(...)` | partial | `tritonStmt` `Syntax.lean:412`; lowers to a failure marker only (`Expansion/Main.lean:3978`) | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_xor(mask=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_xor(sem=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.atomic_xor(scope=)` | partial | the call lowers to a failure marker only | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.bfloat16` | rule | `tritonDType` `Syntax.lean:164`; `tritonExpr` `Syntax.lean:34` | - | - | - |  |
| `tl.bitonic_merge(...)` | no rule | no declaration spells `tl.bitonic_merge(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.bitonic_merge(dim=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.bitonic_merge(descending=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.block_type(...)` | no rule | no declaration spells `tl.block_type(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.broadcast(...)` | rule | `tritonExpr` `Syntax.lean:274`; `tritonStmt` `Syntax.lean:379-382` | 0 | 0 | 1 |  |
| `tl.broadcast_to(...)` | rule | `tritonExpr` `RegisterShapeBroadcast.lean:9`, `Syntax.lean:278` | 0 | 0 | 3 |  |
| `tl.cast(...)` | partial | `tritonExpr` `Syntax.lean:115`; a keyword below has no rule | 0 | 21 | 50 | see its keyword rows |
| `tl.cast(fp_downcast_rounding=)` | no rule | no declaration of `tl.cast(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.cast(bitcast=)` | no rule | no declaration of `tl.cast(` has a position for this keyword | 0 | 6 | 0 | #77 |
| `tl.cat(...)` | no rule | no declaration spells `tl.cat(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.cat(can_reorder=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.cdiv(...)` | rule | `tritonExpr` `Syntax.lean:102` | 0 | 39 | 45 |  |
| `tl.ceil(...)` | no rule | no declaration spells `tl.ceil(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.clamp(...)` | no rule | no declaration spells `tl.clamp(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.clamp(propagate_nan=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.condition(...)` | no rule | no declaration spells `tl.condition(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.condition(disable_licm=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.const(...)` | no rule | no declaration spells `tl.const(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.constexpr(...)` | no rule | no declaration spells `tl.constexpr(`; the bare name has one: `tritonStmt` `SourceDType.lean:16` | 0 | 18 | 1 | #77 |
| `tl.constexpr_type(...)` | no rule | no declaration spells `tl.constexpr_type(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.cos(...)` | rule | `tritonExpr` `Syntax.lean:91` | 0 | 0 | 4 |  |
| `tl.cumprod(...)` | rule | `tritonExpr` `Syntax.lean:224` | 0 | 0 | 0 |  |
| `tl.cumprod(axis=)` | rule | a keyword position exists (`Syntax.lean:200-201, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:667`: a numeric literal | 0 | 0 | 0 |  |
| `tl.cumprod(reverse=)` | rule | a keyword position exists (`Syntax.lean:207-208, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:654` | 0 | 0 | 0 |  |
| `tl.cumsum(...)` | partial | `tritonExpr` `Syntax.lean:223`; a keyword below has no rule | 0 | 3 | 4 | see its keyword rows |
| `tl.cumsum(axis=)` | rule | a keyword position exists (`Syntax.lean:200-201, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:667`: a numeric literal | 0 | 3 | 3 |  |
| `tl.cumsum(reverse=)` | rule | a keyword position exists (`Syntax.lean:207-208, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:654` | 0 | 0 | 0 |  |
| `tl.cumsum(dtype=)` | no rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:682`: rejected | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.debug_barrier(...)` | partial | `tritonStmt` `Syntax.lean:419`; lowers to a failure marker only (`Expansion/Main.lean:3995`) | 0 | 0 | 10 | none: no target kernel uses it |
| `tl.device_assert(...)` | no rule | no declaration spells `tl.device_assert(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.device_assert(msg=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.device_assert(mask=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.device_print(...)` | no rule | no declaration spells `tl.device_print(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.device_print(hex=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.div_rn(...)` | rule | `tritonExpr` `Syntax.lean:60` | 0 | 0 | 1 |  |
| `tl.dot(...)` | partial | `tritonExpr` `Syntax.lean:181-184`; a keyword below has no rule | 0 | 15 | 60 | see its keyword rows |
| `tl.dot(acc=)` | no rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:1214`: rejected as a keyword; a third positional argument has a declaration | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.dot(input_precision=)` | rule | a keyword position exists (`Syntax.lean:210-212`), so the expander decides; by reading `Expansion/Compute.lean:1198` | 0 | 0 | 0 |  |
| `tl.dot(allow_tf32=)` | rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:1210` | 0 | 0 | 15 |  |
| `tl.dot(max_num_imprecise_acc=)` | rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:1212` | 0 | 0 | 0 |  |
| `tl.dot(out_dtype=)` | rule | a keyword position exists (`Syntax.lean:209-210, 212`), so the expander decides; by reading `Expansion/Compute.lean:1193` | 0 | 0 | 6 |  |
| `tl.dot_scaled(...)` | no rule | no declaration spells `tl.dot_scaled(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.dot_scaled(acc=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.dot_scaled(fast_math=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.dot_scaled(lhs_k_pack=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.dot_scaled(rhs_k_pack=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.dot_scaled(out_dtype=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.dtype(...)` | no rule | no declaration spells `tl.dtype(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.erf(...)` | rule | `tritonExpr` `Syntax.lean:96` | 0 | 0 | 0 |  |
| `tl.exp(...)` | rule | `tritonExpr` `Syntax.lean:61` | 0 | 0 | 32 |  |
| `tl.exp2(...)` | rule | `tritonExpr` `Syntax.lean:70` | 0 | 0 | 0 |  |
| `tl.expand_dims(...)` | rule | `tritonExpr` `Syntax.lean:261-262` | 0 | 0 | 0 |  |
| `tl.extra` (module) | rule | a declaration spells a name under it: `tritonExpr` `Syntax.lean:63, 65, 67, 69, 72, 83, 87, 97, 125, 128-129` | - | - | - |  |
| `tl.extra.cuda.libdevice.erf(...)` | rule | `tritonExpr` `Syntax.lean:97` | 0 | 0 | 1 |  |
| `tl.extra.cuda.libdevice.exp(...)` | rule | `tritonExpr` `Syntax.lean:63` | 6 | 0 | 0 |  |
| `tl.extra.cuda.libdevice.expm1(...)` | rule | `tritonExpr` `Syntax.lean:67` | 0 | 0 | 0 |  |
| `tl.extra.cuda.libdevice.finitef(...)` | rule | `tritonExpr` `Syntax.lean:128` | 0 | 0 | 2 |  |
| `tl.extra.cuda.libdevice.isfinited(...)` | rule | `tritonExpr` `Syntax.lean:129` | 0 | 0 | 0 |  |
| `tl.extra.cuda.libdevice.llrint(...)` | rule | `tritonExpr` `Syntax.lean:125` | 0 | 0 | 3 |  |
| `tl.extra.cuda.libdevice.log(...)` | rule | `tritonExpr` `Syntax.lean:65` | 0 | 0 | 0 |  |
| `tl.extra.cuda.libdevice.log1p(...)` | rule | `tritonExpr` `Syntax.lean:69` | 0 | 0 | 0 |  |
| `tl.extra.cuda.libdevice.pow(...)` | rule | `tritonExpr` `Syntax.lean:72` | 0 | 0 | 5 |  |
| `tl.extra.cuda.libdevice.rsqrt(...)` | rule | `tritonExpr` `Syntax.lean:83` | 0 | 0 | 0 |  |
| `tl.extra.cuda.libdevice.tanh(...)` | rule | `tritonExpr` `Syntax.lean:87` | 0 | 0 | 1 |  |
| `tl.extra.cuda.utils.num_warps(...)` | no rule | no declaration spells `tl.extra.cuda.utils.num_warps(` | 0 | 2 | 0 | #77 |
| `tl.extra.libdevice.tanh(...)` | rule | under the spelling `libdevice.tanh(`: `tritonExpr` `Syntax.lean:86` | 0 | 0 | 1 |  |
| `tl.fdiv(...)` | no rule | no declaration spells `tl.fdiv(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.fdiv(ieee_rounding=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.flip(...)` | rule | `tritonExpr` `Syntax.lean:269-270` | 0 | 0 | 0 |  |
| `tl.flip(dim=)` | rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:1448`: a numeric literal | 0 | 0 | 0 |  |
| `tl.float16` | rule | `tritonDType` `Syntax.lean:163`; `tritonExpr` `Syntax.lean:33` | - | - | - |  |
| `tl.float32` | rule | `tritonDType` `Syntax.lean:162`; `tritonExpr` `Syntax.lean:35` | - | - | - |  |
| `tl.float64` | rule | `tritonDType` `Syntax.lean:161`; `tritonExpr` `Syntax.lean:36` | - | - | - |  |
| `tl.float8e4b15` | no rule | no declaration spells `tl.float8e4b15` | - | - | - | not determined: uses are not counted |
| `tl.float8e4b8` | no rule | no declaration spells `tl.float8e4b8` | - | - | - | not determined: uses are not counted |
| `tl.float8e4nv` | rule | `tritonDType` `Syntax.lean:165`; `tritonExpr` `Syntax.lean:37` | - | - | - |  |
| `tl.float8e5` | rule | `tritonDType` `Syntax.lean:166`; `tritonExpr` `Syntax.lean:38` | - | - | - |  |
| `tl.float8e5b16` | no rule | no declaration spells `tl.float8e5b16` | - | - | - | not determined: uses are not counted |
| `tl.floor(...)` | no rule | no declaration spells `tl.floor(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.fma(...)` | rule | `tritonExpr` `Syntax.lean:109` | 0 | 0 | 2 |  |
| `tl.full(...)` | rule | `tritonExpr` `ControlSource.lean:64`, `FloatDTypeConstants.lean:11`, `PythonFullConstructors.lean:9`, `RawBodyControl.lean:4`, `Syntax.lean:280-289` | 5 | 4 | 14 |  |
| `tl.full(dtype=)` | rule | a keyword position exists (`Syntax.lean:281-289`), so the expander decides; by reading `Expansion/Main.lean:2197` | 0 | 4 | 4 |  |
| `tl.full(value=)` | rule | a keyword position exists (`Syntax.lean:281-289`), so the expander decides; by reading `Expansion/Main.lean:2212`: only together with `dtype=` | 0 | 0 | 3 |  |
| `tl.gather(...)` | no rule | no declaration spells `tl.gather(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.histogram(...)` | no rule | no declaration spells `tl.histogram(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.histogram(mask=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.inline_asm_elementwise(...)` | never (PTX boundary) | `tritonExpr` `InlineAsmWordAdd.lean:10`; by reading `InlineAsmWordAdd.lean:26`: the map (#1) keeps everything at or below PTX out of scope. The one declaration takes a single fixed form, a pure `add.u32` of two inputs, and rejects any other assembly | 0 | 5 | 2 |  |
| `tl.inline_asm_elementwise(args=)` | never (PTX boundary) | as the call | 0 | 5 | 2 |  |
| `tl.inline_asm_elementwise(asm=)` | never (PTX boundary) | as the call | 0 | 5 | 0 |  |
| `tl.inline_asm_elementwise(constraints=)` | never (PTX boundary) | as the call | 0 | 5 | 2 |  |
| `tl.inline_asm_elementwise(dtype=)` | never (PTX boundary) | as the call | 0 | 5 | 2 |  |
| `tl.inline_asm_elementwise(is_pure=)` | never (PTX boundary) | as the call | 0 | 5 | 2 |  |
| `tl.inline_asm_elementwise(pack=)` | never (PTX boundary) | as the call | 0 | 5 | 2 |  |
| `tl.int1` | rule | `tritonDType` `Syntax.lean:167` | - | - | - |  |
| `tl.int16` | rule | `tritonDType` `Syntax.lean:169` | - | - | - |  |
| `tl.int32` | rule | `tritonDType` `Syntax.lean:170` | - | - | - |  |
| `tl.int64` | rule | `tritonDType` `Syntax.lean:171` | - | - | - |  |
| `tl.int8` | rule | `tritonDType` `Syntax.lean:168` | - | - | - |  |
| `tl.interleave(...)` | rule | `tritonExpr` `Syntax.lean:272` | 0 | 0 | 1 |  |
| `tl.join(...)` | rule | `tritonExpr` `Syntax.lean:271` | 0 | 0 | 2 |  |
| `tl.load(...)` | partial | `tritonExpr` `PositionalLoadOther.lean:9`, `Syntax.lean:230-237`; a keyword below has no rule | 23 | 41 | 182 | see its keyword rows |
| `tl.load(mask=)` | rule | a keyword position exists (`Syntax.lean:186-187, 190`), so the expander decides; by reading `Expansion/Memory.lean:168` | 3 | 28 | 153 |  |
| `tl.load(other=)` | rule | a keyword position exists (`Syntax.lean:186-187, 190`), so the expander decides; by reading `Expansion/Memory.lean:175` | 3 | 13 | 134 |  |
| `tl.load(boundary_check=)` | rule | a keyword position exists (`SignedRankOneBlockPointers.lean:13`, `Syntax.lean:186-187, 190-194`), so the expander decides; by reading `Expansion/Memory.lean:132` | 0 | 0 | 19 |  |
| `tl.load(padding_option=)` | rule | a keyword position exists (`Syntax.lean:186-187, 190, 195`), so the expander decides; by reading `Expansion/Memory.lean:148` | 0 | 0 | 15 |  |
| `tl.load(cache_modifier=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`) and no file mentions `cache_modifier` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.load(eviction_policy=)` | rule | a keyword position exists (`Syntax.lean:186-187, 190, 196-198`), so the expander decides; by reading `Expansion/Memory.lean:153`: only the literals `"evict_last"` and `"evict_first"`, which are dropped as hints | 0 | 0 | 5 |  |
| `tl.load(volatile=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`) and no file mentions `volatile` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.load_tensor_descriptor(...)` | no rule | no declaration spells `tl.load_tensor_descriptor(` | 0 | 0 | 0 | #76 |
| `tl.log(...)` | rule | `tritonExpr` `Syntax.lean:73` | 2 | 0 | 11 |  |
| `tl.log2(...)` | rule | `tritonExpr` `Syntax.lean:74` | 0 | 0 | 0 |  |
| `tl.make_block_ptr(...)` | rule | `tritonExpr` `PositionalBlockPointer.lean:4`, `SignedRankOneBlockPointers.lean:10`, `Syntax.lean:238, 241, 244` | 0 | 0 | 21 |  |
| `tl.make_block_ptr(base=)` | rule | a keyword position exists (`SignedRankOneBlockPointers.lean:10`, `Syntax.lean:238, 241, 244`), so the expander decides; by reading `Expansion/Main.lean:1818`: only with the keywords `base`, `shape`, `strides`, `offsets`, `block_shape` all given, in that order | 0 | 0 | 9 |  |
| `tl.make_block_ptr(block_shape=)` | rule | a keyword position exists (`SignedRankOneBlockPointers.lean:10`, `Syntax.lean:238, 241, 244`), so the expander decides; by reading `Expansion/Main.lean:1822`: only with the keywords `base`, `shape`, `strides`, `offsets`, `block_shape` all given, in that order | 0 | 0 | 9 |  |
| `tl.make_block_ptr(offsets=)` | rule | a keyword position exists (`SignedRankOneBlockPointers.lean:10`, `Syntax.lean:238, 241, 244`), so the expander decides; by reading `Expansion/Main.lean:1821`: only with the keywords `base`, `shape`, `strides`, `offsets`, `block_shape` all given, in that order | 0 | 0 | 9 |  |
| `tl.make_block_ptr(order=)` | rule | a keyword position exists (`SignedRankOneBlockPointers.lean:10`, `Syntax.lean:238, 241, 244`), so the expander decides; by reading `Expansion/Main.lean:1869`: only after the other five keywords; its value is dropped | 0 | 0 | 11 |  |
| `tl.make_block_ptr(shape=)` | rule | a keyword position exists (`SignedRankOneBlockPointers.lean:10`, `Syntax.lean:238, 241, 244`), so the expander decides; by reading `Expansion/Main.lean:1819`: only with the keywords `base`, `shape`, `strides`, `offsets`, `block_shape` all given, in that order | 0 | 0 | 9 |  |
| `tl.make_block_ptr(strides=)` | rule | a keyword position exists (`SignedRankOneBlockPointers.lean:10`, `Syntax.lean:238, 241, 244`), so the expander decides; by reading `Expansion/Main.lean:1820`: only with the keywords `base`, `shape`, `strides`, `offsets`, `block_shape` all given, in that order | 0 | 0 | 9 |  |
| `tl.make_tensor_descriptor(...)` | no rule | no declaration spells `tl.make_tensor_descriptor(` | 0 | 5 | 0 | #76 |
| `tl.make_tensor_descriptor(padding_option=)` | no rule | the call has no rule | 0 | 0 | 0 | #76 |
| `tl.make_tensor_descriptor(block_shape=)` | no rule | the call has no rule | 0 | 5 | 0 | #76 |
| `tl.make_tensor_descriptor(shape=)` | no rule | the call has no rule | 0 | 5 | 0 | #76 |
| `tl.make_tensor_descriptor(strides=)` | no rule | the call has no rule | 0 | 5 | 0 | #76 |
| `tl.map_elementwise(...)` | no rule | no declaration spells `tl.map_elementwise(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.map_elementwise(pack=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.math` (module) | rule | a declaration spells a name under it: `tritonExpr` `Syntax.lean:71, 75, 80, 90` | - | - | - |  |
| `tl.math.exp2(...)` | rule | `tritonExpr` `Syntax.lean:71` | 0 | 0 | 17 |  |
| `tl.math.log2(...)` | rule | `tritonExpr` `Syntax.lean:75` | 0 | 0 | 5 |  |
| `tl.math.rsqrt(...)` | rule | `tritonExpr` `Syntax.lean:80` | 0 | 0 | 6 |  |
| `tl.math.sin(...)` | rule | `tritonExpr` `Syntax.lean:90` | 0 | 0 | 1 |  |
| `tl.max(...)` | rule | `tritonExpr` `Syntax.lean:219, 221`; `tritonStmt` `Syntax.lean:396-397, 415-416` | 5 | 2 | 44 |  |
| `tl.max(axis=)` | rule | a keyword position exists (`Syntax.lean:200-201, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:965`: a numeric literal | 5 | 0 | 16 |  |
| `tl.max(return_indices=)` | partial | a keyword position exists (`Syntax.lean:205-206, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:984`: `return_indices=True` is rejected in an expression; the tuple statement `v, i = tl.max(...)` has a declaration of its own | 0 | 0 | 2 | none: no target kernel uses it |
| `tl.max(return_indices_tie_break_left=)` | partial | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Main.lean:142`: only in the tuple statement `v, i = tl.max(...)`, and only the literal `True` | 0 | 0 | 1 | none: no target kernel uses it |
| `tl.max(keep_dims=)` | rule | a keyword position exists (`Syntax.lean:203-204, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:978` | 0 | 2 | 0 |  |
| `tl.max_constancy(...)` | no rule | no declaration spells `tl.max_constancy(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.max_contiguous(...)` | rule | `tritonExpr` `Syntax.lean:152` | 0 | 0 | 3 |  |
| `tl.maximum(...)` | partial | `tritonExpr` `Syntax.lean:105`; a keyword below has no rule | 1 | 4 | 31 | see its keyword rows |
| `tl.maximum(propagate_nan=)` | no rule | no declaration of `tl.maximum(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.min(...)` | partial | `tritonExpr` `Syntax.lean:220`; a keyword below has no rule | 0 | 0 | 1 | see its keyword rows |
| `tl.min(axis=)` | rule | a keyword position exists (`Syntax.lean:200-201, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:817`: a numeric literal or `None` | 0 | 0 | 0 |  |
| `tl.min(return_indices=)` | partial | a keyword position exists (`Syntax.lean:205-206, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:833`: `return_indices=True` is rejected; `False` is accepted | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.min(return_indices_tie_break_left=)` | no rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:856`: rejected | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.min(keep_dims=)` | rule | a keyword position exists (`Syntax.lean:203-204, 210, 212`), so the expander decides; by reading `Expansion/Compute.lean:828` | 0 | 0 | 0 |  |
| `tl.minimum(...)` | partial | `tritonExpr` `Syntax.lean:106`; a keyword below has no rule | 0 | 6 | 16 | see its keyword rows |
| `tl.minimum(propagate_nan=)` | no rule | no declaration of `tl.minimum(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.multiple_of(...)` | rule | `tritonExpr` `Syntax.lean:151` | 0 | 6 | 16 |  |
| `tl.num_programs(...)` | rule | `tritonExpr` `Syntax.lean:43-44` | 0 | 30 | 8 |  |
| `tl.num_programs(axis=)` | rule | `axis=` is spelled in `Syntax.lean:44` | 0 | 22 | 0 |  |
| `tl.pair_uniform_to_normal(...)` | no rule | no declaration spells `tl.pair_uniform_to_normal(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.permute(...)` | rule | `tritonExpr` `Syntax.lean:265` | 0 | 2 | 0 |  |
| `tl.philox(...)` | partial | `tritonStmt` `Syntax.lean:373`; a keyword below has no rule | 0 | 0 | 1 | see its keyword rows |
| `tl.philox(n_rounds=)` | no rule | no declaration of `tl.philox(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.philox_impl(...)` | no rule | no declaration spells `tl.philox_impl(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.philox_impl(n_rounds=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.pi32_t` | no rule | no declaration spells `tl.pi32_t` | - | - | - | not determined: uses are not counted |
| `tl.pointer_type(...)` | no rule | no declaration spells `tl.pointer_type(` | 0 | 14 | 0 | #77 |
| `tl.pointer_type(address_space=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.pointer_type(const=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.program_id(...)` | rule | `tritonExpr` `Syntax.lean:41-42` | 23 | 57 | 178 |  |
| `tl.program_id(axis=)` | rule | `axis=` is spelled in `Syntax.lean:42` | 0 | 32 | 47 |  |
| `tl.rand(...)` | rule | `tritonExpr` `Syntax.lean:48-50` | 0 | 0 | 3 |  |
| `tl.rand(n_rounds=)` | rule | `n_rounds=` is spelled in `Syntax.lean:50` | 0 | 0 | 1 |  |
| `tl.rand4x(...)` | no rule | no declaration spells `tl.rand4x(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.rand4x(n_rounds=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.randint(...)` | no rule | no declaration spells `tl.randint(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.randint(n_rounds=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.randint4x(...)` | no rule | no declaration spells `tl.randint4x(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.randint4x(n_rounds=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.randn(...)` | no rule | no declaration spells `tl.randn(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.randn(n_rounds=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.randn4x(...)` | no rule | no declaration spells `tl.randn4x(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.randn4x(n_rounds=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.range(...)` | no rule | no declaration spells `tl.range(` | 0 | 9 | 0 | #77 |
| `tl.range(arg2=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.range(step=)` | no rule | the call has no rule | 0 | 3 | 0 | #77 |
| `tl.range(num_stages=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.range(loop_unroll_factor=)` | no rule | the call has no rule | 0 | 3 | 0 | #77 |
| `tl.range(disallow_acc_multi_buffer=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.range(flatten=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.range(warp_specialize=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.range(disable_licm=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.ravel(...)` | partial | `tritonExpr` `Syntax.lean:268`; a keyword below has no rule | 0 | 0 | 0 | see its keyword rows |
| `tl.ravel(can_reorder=)` | no rule | no declaration of `tl.ravel(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.reduce(...)` | no rule | no declaration spells `tl.reduce(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.reduce(keep_dims=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.reduce_or(...)` | no rule | no declaration spells `tl.reduce_or(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.reduce_or(keep_dims=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.reshape(...)` | partial | `tritonExpr` `PythonTensorTuples.lean:12`, `Syntax.lean:266`, `WelfordCallMetadata.lean:15`; a keyword below has no rule | 0 | 5 | 3 | see its keyword rows |
| `tl.reshape(can_reorder=)` | no rule | no declaration of `tl.reshape(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.rsqrt(...)` | rule | `tritonExpr` `Syntax.lean:81` | 0 | 0 | 1 |  |
| `tl.sigmoid(...)` | rule | `tritonExpr` `Syntax.lean:76` | 4 | 0 | 5 |  |
| `tl.sin(...)` | rule | `tritonExpr` `Syntax.lean:89` | 0 | 0 | 4 |  |
| `tl.slice(...)` | no rule | no declaration spells `tl.slice(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.softmax(...)` | no rule | no declaration spells `tl.softmax(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.softmax(dim=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.softmax(keep_dims=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.softmax(ieee_rounding=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.sort(...)` | partial | `tritonExpr` `Syntax.lean:228`; a keyword below has no rule | 0 | 0 | 0 | see its keyword rows |
| `tl.sort(dim=)` | no rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:720`: rejected: the macro spells the axis of `tl.sort` `axis`, Triton spells it `dim` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.sort(descending=)` | no rule | a keyword position exists (`Syntax.lean:210, 212`) and no file mentions `descending` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.split(...)` | rule | `tritonExpr` `Syntax.lean:273`; `tritonStmt` `PythonTensorTuples.lean:13` | 0 | 2 | 2 |  |
| `tl.sqrt(...)` | rule | `tritonExpr` `Syntax.lean:79` | 2 | 0 | 11 |  |
| `tl.sqrt_rn(...)` | no rule | no declaration spells `tl.sqrt_rn(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.static_assert(...)` | partial | `tritonStmt` `Syntax.lean:421`; a keyword below has no rule | 0 | 10 | 6 | see its keyword rows |
| `tl.static_assert(msg=)` | no rule | no declaration of `tl.static_assert(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.static_print(...)` | partial | `tritonStmt` `Syntax.lean:420`; a keyword below has no rule | 0 | 0 | 0 | see its keyword rows |
| `tl.static_print(sep=)` | no rule | no declaration of `tl.static_print(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.static_print(end=)` | no rule | no declaration of `tl.static_print(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.static_print(file=)` | no rule | no declaration of `tl.static_print(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.static_print(flush=)` | no rule | no declaration of `tl.static_print(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.static_range(...)` | partial | `tritonStmt` `StaticRanges.lean:10`, `Syntax.lean:430-431`; a keyword below has no rule | 0 | 3 | 3 | see its keyword rows |
| `tl.static_range(arg2=)` | no rule | no declaration of `tl.static_range(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.static_range(step=)` | no rule | no declaration of `tl.static_range(` has a position for this keyword | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.store(...)` | partial | `tritonStmt` `Syntax.lean:404-406`; a keyword below has no rule | 23 | 39 | 183 | see its keyword rows |
| `tl.store(mask=)` | rule | a keyword position exists (`Syntax.lean:186-187, 190`), so the expander decides; by reading `Expansion/Memory.lean:371` | 3 | 29 | 149 |  |
| `tl.store(boundary_check=)` | rule | a keyword position exists (`SignedRankOneBlockPointers.lean:13`, `Syntax.lean:186-187, 190-194`), so the expander decides; by reading `Expansion/Memory.lean:343` | 0 | 0 | 17 |  |
| `tl.store(cache_modifier=)` | no rule | a keyword position exists (`Syntax.lean:186-187, 190`) and no file mentions `cache_modifier` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.store(eviction_policy=)` | rule | a keyword position exists (`Syntax.lean:186-187, 190, 196-198`), so the expander decides; by reading `Expansion/Memory.lean:338`: only the literals `"evict_first"` and `"evict_last"`, which are dropped as hints | 0 | 0 | 1 |  |
| `tl.store_tensor_descriptor(...)` | no rule | no declaration spells `tl.store_tensor_descriptor(` | 0 | 0 | 0 | #76 |
| `tl.sum(...)` | rule | `tritonExpr` `Syntax.lean:214, 217` | 9 | 4 | 76 |  |
| `tl.sum(axis=)` | rule | `axis=` is spelled in `Syntax.lean:217` | 9 | 1 | 40 |  |
| `tl.sum(keep_dims=)` | rule | `keep_dims=` is spelled in `Syntax.lean:217` | 0 | 0 | 0 |  |
| `tl.sum(dtype=)` | rule | a keyword position exists (`Syntax.lean:210, 212`), so the expander decides; by reading `Expansion/Compute.lean:836` | 0 | 0 | 0 |  |
| `tl.swizzle2d(...)` | no rule | no declaration spells `tl.swizzle2d(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.target_info` (module) | no rule | no declaration spells a name under it | - | - | - | not determined: uses are not counted |
| `tl.tensor(...)` | no rule | no declaration spells `tl.tensor(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.tensor_descriptor(...)` | no rule | no declaration spells `tl.tensor_descriptor(` | 0 | 0 | 0 | #76 |
| `tl.topk(...)` | no rule | no declaration spells `tl.topk(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.topk(dim=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.trans(...)` | rule | `tritonExpr` `Syntax.lean:264` | 0 | 2 | 10 |  |
| `tl.tuple(...)` | no rule | no declaration spells `tl.tuple(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.tuple(type=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.uint16` | rule | `tritonDType` `Syntax.lean:173` | - | - | - |  |
| `tl.uint32` | rule | `tritonDType` `Syntax.lean:174` | - | - | - |  |
| `tl.uint64` | rule | `tritonDType` `Syntax.lean:175` | - | - | - |  |
| `tl.uint8` | rule | `tritonDType` `Syntax.lean:172` | - | - | - |  |
| `tl.uint_to_uniform_float(...)` | no rule | no declaration spells `tl.uint_to_uniform_float(`; the bare name has one: `tritonStmt` `Syntax.lean:358` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.umulhi(...)` | no rule | no declaration spells `tl.umulhi(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.view(...)` | rule | `tritonExpr` `Syntax.lean:267` | 0 | 0 | 0 |  |
| `tl.void` | no rule | no declaration spells `tl.void` | - | - | - | not determined: uses are not counted |
| `tl.where(...)` | rule | `tritonExpr` `Syntax.lean:112` | 1 | 16 | 85 |  |
| `tl.xor_sum(...)` | no rule | no declaration spells `tl.xor_sum(` | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.xor_sum(axis=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.xor_sum(keep_dims=)` | no rule | the call has no rule | 0 | 0 | 0 | none: no target kernel uses it |
| `tl.zeros(...)` | rule | `tritonExpr` `CallSignature.lean:65-67`, `Syntax.lean:290-293` | 0 | 16 | 88 |  |
| `tl.zeros(dtype=)` | rule | a keyword position exists (`CallSignature.lean:67`, `Syntax.lean:292-293`), so the expander decides; by reading `Expansion/Main.lean:2257` | 0 | 16 | 85 |  |
| `tl.zeros_like(...)` | rule | `tritonExpr` `Syntax.lean:294` | 0 | 0 | 1 |  |

### Python forms

The statement kinds of Python that a kernel body can hold, and the calls in the scanned kernels that are not names of `triton.language`: builtins, methods (a leading dot) and functions of the same file. Keyword rows are the keywords the kernels pass.

| construct | status | basis | Triton (23) | Triton-distributed (78) | bench (183 files) | ticket |
| --- | --- | --- | --- | --- | --- | --- |
| `Assign` | rule | `Syntax.lean:399` | 23 | 75 | 183 |  |
| `AugAssign` | partial | `+=` `-=` `*=` `/=`: `Syntax.lean:400-403`; no declaration for `//=` `%=` `**=` `<<=` `>>=` `&=` `\|=` `^=` `@=` | 0 | 30 | 106 | #77 if it is a gap |
| `AnnAssign` | partial | only with the annotation `tl.constexpr`: `SourceDType.lean:16` | 0 | 14 | 8 | #77 if it is a gap |
| `Expr` | partial | follows the call: a call stands as a statement only through a `tritonStmt` declaration, which its row then cites | 23 | 68 | 183 | see the calls |
| `For` | rule | over `range(...)`, `tl.static_range(...)`: `CallSignature.lean:68-70`, `StaticRanges.lean:10`, `Syntax.lean:425-431` | 3 | 51 | 105 |  |
| `While` | rule | `RawBodyControl.lean:5` | 0 | 12 | 5 |  |
| `If` | rule | `Syntax.lean:439, 441, 443, 446-447, 449, 451-452` | 0 | 47 | 87 |  |
| `With` | no rule | no `tritonStmt` declaration has this form; by reading `RawSourceText.lean:230`: pasted Python source is rejected for any compound statement other than `if`, `for` and `while` | 0 | 8 | 0 | none in A1: every target kernel that uses it calls `dl.simt_exec_region` (epic A2, #300) |
| `Return` | rule | `StatementJitFunctions.lean:26`, `Syntax.lean:422` | 0 | 32 | 49 |  |
| `Pass` | no rule | no `tritonStmt` declaration has this form; other categories have one: `controlSourceStmt` `ControlSource.lean:61` | 0 | 9 | 1 | #77 |
| `Break` | no rule | no `tritonStmt` declaration has this form | 0 | 0 | 0 | none: no target kernel uses it |
| `Continue` | no rule | no `tritonStmt` declaration has this form | 0 | 0 | 0 | none: no target kernel uses it |
| `Assert` | no rule | no `tritonStmt` declaration has this form | 0 | 0 | 0 | none: no target kernel uses it |
| call of a local function decorated `triton.constexpr_function` | not determined | no mechanical test for the call of a function of the same file | 0 | 1 | 0 | #77 if it is a gap |
| call of a local function decorated `triton.jit` | not determined | no mechanical test for the call of a function of the same file; by reading `StatementJitFunctions.lean:23`: a call of a named helper has a declaration, and the helper must be bound outside the block; whether the calls of the kernels fit was not checked | 0 | 25 | 24 | #77 if it is a gap |
| `.bit_length(...)` | no rule | no declaration spells `.bit_length(` | 0 | 1 | 0 | #77 |
| `.is_floating(...)` | partial | no declaration spells `.is_floating(`; by reading `SourceDType.lean:57`: recognised only in the dotted name `<pointer>.dtype.element_ty.is_floating` | 0 | 0 | 1 | none: no target kernel uses it |
| `.is_fp64(...)` | partial | no declaration spells `.is_fp64(`; by reading `FiniteHelperSource.lean:57`: `x.dtype.is_fp64()` parses as one dotted identifier (`Syntax.lean:368`) and is accepted only inside a checked source helper | 0 | 0 | 1 | none: no target kernel uses it |
| `.is_int(...)` | partial | no declaration spells `.is_int(`; by reading `SourceDType.lean:54`: recognised only in the dotted name `<pointer>.dtype.element_ty.is_int` | 0 | 0 | 1 | none: no target kernel uses it |
| `.is_int1(...)` | partial | no declaration spells `.is_int1(`; by reading `SourceDType.lean:55`: recognised only in the dotted name `<pointer>.dtype.element_ty.is_int1` | 0 | 0 | 1 | none: no target kernel uses it |
| `.is_int_signed(...)` | partial | no declaration spells `.is_int_signed(`; by reading `SourceDType.lean:56`: recognised only in the dotted name `<pointer>.dtype.element_ty.is_int_signed` | 0 | 0 | 1 | none: no target kernel uses it |
| `.load(...)` | no rule | no declaration spells `.load(` | 0 | 5 | 0 | #76 |
| `.record(...)` | no rule | no declaration spells `.record(` | 0 | 3 | 0 | #77 |
| `.record(is_start=)` | no rule | the call has no rule | 0 | 3 | 0 | #77 |
| `.record(task_type=)` | no rule | the call has no rule | 0 | 3 | 0 | #77 |
| `.store(...)` | no rule | no declaration spells `.store(` | 0 | 4 | 0 | #76 |
| `.to(...)` | rule | `tritonExpr` `ChainedSourceCasts.lean:9-10`, `MutableScalarCalls.lean:11`, `PastedControlSource.lean:20-22`, `PythonBitcastBooleans.lean:10`, `Syntax.lean:120-122, 132-137, 147-150, 232-237` | 13 | 25 | 154 |  |
| `.to(bitcast=)` | rule | `bitcast=` is spelled in `MutableScalarCalls.lean:11`, `PastedControlSource.lean:20-22`, `PythonBitcastBooleans.lean:10`, `Syntax.lean:120-122` | 0 | 0 | 7 |  |
| `bin(...)` | no rule | no declaration spells `bin(` | 0 | 1 | 0 | #77 |
| `float(...)` | rule | `tritonExpr` `Syntax.lean:154-155, 159` | 1 | 0 | 38 |  |
| `len(...)` | no rule | no declaration spells `len(` | 0 | 4 | 0 | #77 |
| `min(...)` | rule | `tritonExpr` `Syntax.lean:104` | 0 | 13 | 28 |  |
| `range(...)` | partial | `tritonStmt` `CallSignature.lean:68-70`, `Syntax.lean:425-429`; a keyword below has no rule | 3 | 43 | 104 | see its keyword rows |
| `range(step=)` | no rule | no declaration of `range(` has a position for this keyword | 0 | 1 | 0 | #77 |
| `torch._inductor.runtime.triton_helpers.libdevice.rsqrt(...)` | rule | under the spelling `libdevice.rsqrt(`: `tritonExpr` `Syntax.lean:82` | 0 | 0 | 2 |  |
| `torch._inductor.runtime.triton_helpers.welford(...)` | rule | under the spelling `triton_helpers.welford(`: `tritonStmt` `Syntax.lean:388`, `WelfordCallMetadata.lean:13` | 0 | 0 | 1 |  |
| `torch._inductor.runtime.triton_helpers.welford_reduce(...)` | rule | under the spelling `triton_helpers.welford_reduce(`: `tritonStmt` `Syntax.lean:386` | 0 | 0 | 1 |  |
| `triton.cdiv(...)` | rule | `tritonExpr` `PackedIntegerPromotion.lean:12` | 0 | 0 | 2 |  |
| `tl.libdevice.finitef(...)` | rule | under the spelling `libdevice.finitef(`: `tritonExpr` `Syntax.lean:130` | 0 | 0 | 1 |  |
| `tl.libdevice.isfinited(...)` | rule | under the spelling `libdevice.isfinited(`: `tritonExpr` `Syntax.lean:131` | 0 | 0 | 1 |  |
| `tl.libdevice.pow(...)` | no rule | no declaration spells `tl.libdevice.pow(` | 0 | 0 | 1 | none: no target kernel uses it |
| `triton_tanh(...)` | rule | `tritonExpr` `Syntax.lean:85` | 0 | 0 | 1 |  |

53 further call names of the scanned kernels are not rows: names under `triton_dist` and names from relative imports. They are the requirement for the Triton-distributed front end (epic A2, #300) and are listed in `documents/census/MinimalSyntax.md`.

### Rules for names outside `__all__`

30 names after `tl.` occur in a declaration and are not in `triton.language.__all__` at v3.5.1. They are spellings of the macro itself, internal forms, or names of other Triton versions: `tl.__finite_helper_resolved`, `tl.__philox_profiled`, `tl.__rand_profiled`, `tl.__signed_and64_profiled`, `tl.__signed_shift64_profiled`, `tl.__uniform32_profiled`, `tl.__unsigned_add_profiled`, `tl.__unsigned_mul_profiled`, `tl.async_copy`, `tl.async_wait`, `tl.atan`, `tl.bitcast`, `tl.call_signature`, `tl.cosh`, `tl.for`, `tl.if`, `tl.implicit_store_cast`, `tl.logical_and`, `tl.logical_not`, `tl.logical_or`, `tl.param`, `tl.ports`, `tl.region`, `tl.sinh`, `tl.source_alias`, `tl.source_helper`, `tl.source_integer`, `tl.tan`, `tl.tanh`, `tl.toReal`.

<!-- generated by scripts/census/triton_coverage.py: end -->

[#137]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/137
[#138]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/138
[#139]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/139
[#258]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/258
[#260]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/260
[#313]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/313
[#790]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/790
[#1532]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/1532
[#1533]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/1533
[#1597]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/1597
