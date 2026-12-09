import VeriTile.TileLang.Ops.Contract

/-! A5.1 (#95). Statements of the tile-operator contracts A5.2 to A5.6 prove, as stubs.

UNSIGNED: every declaration of this file awaits the A5.1 sign-off. Each sits in its final
namespace under its final name; the ticket named in its docstring moves it to the module
named there, with its real definition or proof, and deletes the stub.

The contracts are stated on resolved operands (regions and flags). The builder that resolves
the operands of a `TileOpCall` for the library (`Ops.Library`) belongs to the same ticket as
the contract. The worked examples of the acceptance criteria (copy then read on one example,
ss and rs satisfying the GEMM precondition, a partial fragment region, each reduce operator on
one example) are each ticket's own and are not frozen here.

Not stubbed here:
- A5.4 (#98): its support predicate is defined by the first GPU batch.
- A5.6 (#100): `T.atomic_*` are S3 communication events (atomic updates, #696), not
  sequential segments, so they are not `Contract`s; their statements are stated over the S2
  scoped atomic pattern. The reducer epochs need the reducer allocation, deferred to #1323. -/
namespace VeriTile.TileLang.Ops
open VeriTile.Dist VeriTile.Triton

/-! ## A5.2 (#96): `T.copy` -/

/-- UNSIGNED. A5.2 (#96), moves to `VeriTile.TileLang.Ops.Copy`. The contract of
`T.copy(src, dst)` on resolved regions. -/
def copyContract (agent : Agent) (src dst : Expr.Region) : Contract := sorry

/-- UNSIGNED. A5.2 (#96). The copy contract has sound footprints. -/
theorem copyContract_sound (agent : Agent) (src dst : Expr.Region) :
    (copyContract agent src dst).Sound := sorry

/-- UNSIGNED. A5.2 (#96). After a copy between regions of one dtype, each element of the
destination holds the element of the source at the same index. -/
theorem copyContract_read (agent : Agent) {src dst : Expr.Region} (hty : src.dtype = dst.dtype)
    {σ σ' : DistState} (h : (copyContract agent src dst).run σ = some σ')
    {idx : List Nat} {s d : Expr.Region}
    (hs : src.select (idx.map fun i => .point (Int.ofNat i)) = .ok s)
    (hd : dst.select (idx.map fun i => .point (Int.ofNat i)) = .ok d) :
    σ'.cell d.base = σ.cell s.base := sorry

/-- UNSIGNED. A5.2 (#96). A copy whose source and destination share a cell fails. -/
theorem copyContract_overlap_fails (agent : Agent) {src dst : Expr.Region}
    (h : (src.cells ∩ dst.cells).Nonempty) (σ : DistState) :
    (copyContract agent src dst).run σ = none := sorry

/-- UNSIGNED. A5.2 (#96). A fragment-to-fragment copy whose regions have different layouts
(axes) fails until A5.4 (#98) reports. The model has no thread layout of a fragment: its
layout here is the region's axes, so a fragment copy with equal axes is admitted on the
logical model, and A5.4's GPU batch decides thread-layout differences. -/
theorem copyContract_fragment_layout_fails (agent : Agent) {src dst : Expr.Region} {c c' : Cta}
    (hs : src.base.space = .fragment c) (hd : dst.base.space = .fragment c')
    (h : src.axes ≠ dst.axes) (σ : DistState) :
    (copyContract agent src dst).run σ = none := sorry

/-! ## A5.3 (#97): `T.gemm` -/

/-- UNSIGNED. A5.3 (#97), moves to `VeriTile.TileLang.Ops.Gemm`. A GEMM support predicate on
the spaces of `A` and `B`, `transpose_A` and `transpose_B`. -/
abbrev GemmSupport := Space → Space → Bool → Bool → Bool

/-- UNSIGNED. A5.3 (#97), moves to `VeriTile.TileLang.Ops.Gemm`. A shared or fragment space. -/
def tileSpace : Space → Bool
  | .shared _ | .fragment _ => true
  | _ => false

/-- UNSIGNED. A5.3 (#97), moves to `VeriTile.TileLang.Ops.Gemm`. A fragment space. -/
def fragmentSpace : Space → Bool
  | .fragment _ => true
  | _ => false

/-- UNSIGNED. A5.3 (#97), moves to `VeriTile.TileLang.Ops.GemmSupportConservative`. -/
def supportConservative : GemmSupport := sorry

/-- UNSIGNED. A5.3 (#97), moves to `VeriTile.TileLang.Ops.Gemm`. The contract of
`T.gemm(A, B, C, transpose_A, transpose_B, policy, clear_accum)` on resolved operands,
parametric in the support predicate. `policy` selects an instruction and is not an operand of
the contract. -/
def gemmContract (support : GemmSupport) (agent : Agent) (A B C : Expr.Region)
    (transA transB clearAccum : Bool) : Contract := sorry

/-- UNSIGNED. A5.3 (#97). The GEMM contract has sound footprints for every support predicate. -/
theorem gemmContract_sound (support : GemmSupport) (agent : Agent) (A B C : Expr.Region)
    (transA transB clearAccum : Bool) :
    (gemmContract support agent A B C transA transB clearAccum).Sound := sorry

/-- UNSIGNED. A5.3 (#97). The conservative predicate admits ss, and rs without `transpose_A`;
it rejects sr, rr and rs with `transpose_A` (s: shared, r: fragment; `A` first). -/
theorem supportConservative_iff (sa sb : Space) (transA transB : Bool) :
    supportConservative sa sb transA transB = true ↔
      (∃ c c', sa = .shared c ∧ sb = .shared c') ∨
        (∃ c c', sa = .fragment c ∧ sb = .shared c' ∧ transA = false) := sorry

/-- UNSIGNED. A5.3 (#97). A GEMM the support predicate rejects fails. -/
theorem gemmContract_unsupported_fails {support : GemmSupport} (agent : Agent)
    {A B : Expr.Region} (C : Expr.Region) {transA transB : Bool} (clearAccum : Bool)
    (h : support A.base.space B.base.space transA transB = false) (σ : DistState) :
    (gemmContract support agent A B C transA transB clearAccum).run σ = none := sorry

/-- UNSIGNED. A5.3 (#97). A GEMM with `A` or `B` outside shared and fragment memory, or `C`
outside fragment memory, fails. -/
theorem gemmContract_space_fails (support : GemmSupport) (agent : Agent) {A B C : Expr.Region}
    (transA transB clearAccum : Bool)
    (h : (tileSpace A.base.space && tileSpace B.base.space && fragmentSpace C.base.space) = false)
    (σ : DistState) :
    (gemmContract support agent A B C transA transB clearAccum).run σ = none := sorry

/-! ## A5.5 (#99): reduce, cumsum, clear and fill -/

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The admitted reductions.
`absmax` is beyond #99's list because A3.6 (#88) admits `T.reduce_absmax`. -/
inductive ReduceKind where
  | sum | max | min | abssum | absmax
  deriving DecidableEq, Repr

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The contract of
`T.reduce_<kind>(buffer, out, dim, clear)` on resolved operands, with an explicit order. -/
def reduceContract (kind : ReduceKind) (agent : Agent) (src dst : Expr.Region) (dim : Nat)
    (clear : Bool) : Contract := sorry

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The contract of
`T.cumsum(src, dst, dim, reverse)` on resolved operands. -/
def cumsumContract (agent : Agent) (src dst : Expr.Region) (dim : Nat) (reverse : Bool) :
    Contract := sorry

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The contract of
`T.fill(buffer, value)` with the value converted to the buffer's dtype. -/
def fillContract (agent : Agent) (buffer : Expr.Region) (value : MemCell) : Contract := sorry

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The contract of
`T.clear(buffer)`. -/
def clearContract (agent : Agent) (buffer : Expr.Region) : Contract := sorry

/-- UNSIGNED. A5.5 (#99). -/
theorem reduceContract_sound (kind : ReduceKind) (agent : Agent) (src dst : Expr.Region)
    (dim : Nat) (clear : Bool) : (reduceContract kind agent src dst dim clear).Sound := sorry

/-- UNSIGNED. A5.5 (#99). -/
theorem cumsumContract_sound (agent : Agent) (src dst : Expr.Region) (dim : Nat)
    (reverse : Bool) : (cumsumContract agent src dst dim reverse).Sound := sorry

/-- UNSIGNED. A5.5 (#99). -/
theorem fillContract_sound (agent : Agent) (buffer : Expr.Region) (value : MemCell) :
    (fillContract agent buffer value).Sound := sorry

/-- UNSIGNED. A5.5 (#99). -/
theorem clearContract_sound (agent : Agent) (buffer : Expr.Region) :
    (clearContract agent buffer).Sound := sorry

/-- UNSIGNED. A5.5 (#99). A reduction whose output shape is neither the input shape without
`dim` nor the input shape with `dim` set to 1 fails (pinned `tilelang/language/reduce_op.py`
L74–75), for `dim` below the rank; the builder normalises a negative `dim` (L13–16). -/
theorem reduceContract_shape_fails (kind : ReduceKind) (agent : Agent) {src dst : Expr.Region}
    {dim : Nat} (clear : Bool)
    (h₁ : dst.axes.map (·.extent) ≠ (src.axes.map (·.extent)).eraseIdx dim)
    (h₂ : dst.axes.map (·.extent) ≠ (src.axes.map (·.extent)).set dim 1) (σ : DistState) :
    (reduceContract kind agent src dst dim clear).run σ = none := sorry

/-- UNSIGNED. A5.5 (#99). After a fill, every cell of the buffer holds the value. -/
theorem fillContract_read (agent : Agent) {buffer : Expr.Region} {value : MemCell}
    {σ σ' : DistState} (h : (fillContract agent buffer value).run σ = some σ')
    {p : Addr} (hp : p ∈ buffer.cells) : σ'.cell p = value := sorry

/-- UNSIGNED. A5.5 (#99). After a clear, every cell of the buffer holds the zero of its dtype
(`BlockState.defaultCarrier`: 0, `false` for `bool`). -/
theorem clearContract_read (agent : Agent) {buffer : Expr.Region} {σ σ' : DistState}
    (h : (clearContract agent buffer).run σ = some σ') {p : Addr} (hp : p ∈ buffer.cells) :
    σ'.cell p = MemCell.of buffer.dtype (BlockState.defaultCarrier buffer.dtype) := sorry

end VeriTile.TileLang.Ops
