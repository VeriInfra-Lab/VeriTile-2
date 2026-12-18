import VeriTile.TileLang.Ops.Gemm

/-! A5.3 (#97). The conservative GEMM support predicate.

Signed by the owner on 2026-12-18 (A5.3, #97, owner list 48 item 3): `supportConservative_iff`,
and `supportConservative` through its definition closure.

`supportConservative` admits `A` and `B` both in shared memory (ss), and `A` in a fragment
with `B` in shared memory without `transpose_A` (rs). It rejects sr, rr and rs with
`transpose_A` (s: shared, r: fragment; `A` first). It looks only at the spaces of `A` and `B`
and at `transpose_A`; the dtype, the shapes and `transpose_B` are left to the contract's own
precondition. A5.4 (#98) defines the second predicate from the first GPU batch. -/
namespace VeriTile.TileLang.Ops
open VeriTile.Dist Expr

/-- Frozen (A5.3, #97). The conservative support predicate: ss, and rs without
`transpose_A`. -/
def supportConservative : GemmSupport := fun A B _ transA _ =>
  (sharedSpace A.base.space && sharedSpace B.base.space) ||
    (fragmentSpace A.base.space && sharedSpace B.base.space && !transA)

/-- Signed (A5.3, #97). The conservative predicate admits ss, and rs without `transpose_A`;
it rejects sr, rr and rs with `transpose_A` (s: shared, r: fragment; `A` first). -/
theorem supportConservative_iff (A B C : Region) (transA transB : Bool) :
    supportConservative A B C transA transB = true ↔
      (∃ c c', A.base.space = .shared c ∧ B.base.space = .shared c') ∨
        (∃ c c', A.base.space = .fragment c ∧ B.base.space = .shared c' ∧ transA = false) := by
  cases hA : A.base.space <;> cases hB : B.base.space <;> cases transA <;>
    simp [supportConservative, hA, hB, sharedSpace, fragmentSpace]

end VeriTile.TileLang.Ops
