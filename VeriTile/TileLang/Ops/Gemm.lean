import VeriTile.TileLang.Ops.Cells

/-! A5.3 (#97). The contract of `T.gemm`, parametric in a support predicate.

UNSIGNED: the declarations of this file await the A5.3 sign-off (#97; owner decision of
2026-12-10 on #95: P95-2 (b), S2 (a)).

`gemmContract support agent A B C transA transB clearAccum` is the meaning of
`T.gemm(A, B, C, transpose_A, transpose_B, policy, clear_accum)` on resolved operands, run by
one CTA, group or thread (`agent`). `policy` selects an instruction and is not an operand of the
contract; no statement here mentions instruction selection.

The precondition (`gemmAdmits`):
- the support predicate admits the operands (S2 (a): it sees the operand regions, so it can
  depend on their spaces, dtypes and shapes, and on the two transpose flags);
- `A` and `B` are in the shared memory or the fragments of the agent's CTA, and `C` is a
  fragment of that CTA (`shared.dyn` is shared memory in the model);
- the dtypes are a row of `gemmDTypes`;
- the three regions have rank 2 and their shapes agree with `transpose_A` and `transpose_B`
  as in the pinned `_gemm_dense_slots` (`gemmDims?`);
- every fragment operand is dense at offset 0 (`Region.isDense`). This is weaker than the
  pinned `is_full_region` (`tilelang/utils/language.py:528`; Q97-1 (a) on #97): a resolved
  region does not record its buffer, so the model admits a prefix slice `X[0:k, :]` of the first
  axis of a fragment. Every pinned CUDA path that takes a fragment operand refuses that slice
  with `is_full_region` (files under `tilelang/cuda/`): MMA
  (`op/gemm/gemm_mma.py:106/143/173/200-201`), sm75 (`GemmMMASm75` inherits the MMA checks),
  FMA (`op/gemm/gemm_fma.py:90-94`), sm70 (`op/gemm/gemm_mma_sm70.py:104/141`), sm120
  (`op/gemm/gemm_mma_sm120.py:51/133`) and WGMMA, whose `lower`
  (`op/gemm/gemm_wgmma.py:147/161`) calls the emitter that asserts it
  (`intrinsics/macro/wgmma_macro_generator.py:383` on `C` for ss, `:420-421` on `A` and `C`
  for rs). tcgen05 takes no fragment operand (`op/gemm/gemm_tcgen05.py:162-167`). So the
  contract over-admits: it states results for calls that the pin refuses. The exact test is #1548;
- no cell of `C` is a cell of `A` or `B`, and the cells of `C` are distinct.

The effect writes each element of `C`: `C[m, n] := A[m, :] · B[:, n]` when `clear_accum`, and
`C[m, n] := C[m, n] + A[m, :] · B[:, n]` otherwise, with `A[m, k]` read at `[k, m]` under
`transpose_A` and `B[k, n]` at `[n, k]` under `transpose_B` (`gemmContract_read`). Values are
real numbers (`WithBot ℝ`, the carrier of every float dtype in the model): the model abstracts
rounding and the summation order, and claims no IEEE or GPU behaviour. `⊥` propagates through
products and sums, as in Triton's `Tile.dot`. `⊥` is the model's −∞
(`VeriTile/Triton/Semantics/EvalOp.lean:28`), but its arithmetic is not IEEE: `⊥ * 0` and
`⊥ * (-1)` are `⊥` here, where IEEE gives NaN and +∞. -/
namespace VeriTile.TileLang
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell TileDType)

namespace Ops
open Expr

/-- UNSIGNED. A5.3 (#97). A GEMM support predicate on the operand regions `A`, `B` and `C`
and on `transpose_A` and `transpose_B` (S2 (a)). -/
abbrev GemmSupport := Region → Region → Region → Bool → Bool → Bool

/-- UNSIGNED. A5.3 (#97). A shared or fragment space. -/
def tileSpace : Space → Bool
  | .shared _ | .fragment _ => true
  | _ => false

/-- UNSIGNED. A5.3 (#97). A fragment space. -/
def fragmentSpace : Space → Bool
  | .fragment _ => true
  | _ => false

/-- UNSIGNED. A5.3 (#97). A shared space. -/
def sharedSpace : Space → Bool
  | .shared _ => true
  | _ => false

/-- UNSIGNED. A5.3 (#97). The dtype rows `(A, B, C)` the contract admits: `float16` inputs with
a `float16` or `float32` accumulator, `bfloat16` inputs with a `float32` accumulator, and
`float32` inputs with a `float32` accumulator. They are a subset of the dtypes of the pinned
MMA generator (`tilelang/cuda/intrinsics/macro/mma_macro_generator.py:57-74`), which runs
`float32` inputs as TF32 (`:158-161`); the model claims no TF32 precision. -/
def gemmDTypes : TileDType → TileDType → TileDType → Bool
  | .fp16, .fp16, .fp16 | .fp16, .fp16, .fp32 | .bf16, .bf16, .fp32 | .fp32, .fp32, .fp32 => true
  | _, _, _ => false

/-- UNSIGNED. A5.3 (#97). `(M, N, K)` of rank-2 operands whose shapes agree: `A` is `M × K`
(`K × M` under `transpose_A`), `B` is `K × N` (`N × K` under `transpose_B`) and `C` is
`M × N`. -/
def gemmDims? (A B C : Region) (transA transB : Bool) : Option (Nat × Nat × Nat) :=
  match A.extents, B.extents, C.extents with
  | [a₀, a₁], [b₀, b₁], [m, n] =>
    if (if transA then a₁ else a₀) = m ∧
        (if transA then a₀ else a₁) = (if transB then b₁ else b₀) ∧
        (if transB then b₀ else b₁) = n
    then some (m, n, if transA then a₀ else a₁) else none
  | _, _, _ => none

/-- UNSIGNED. A5.3 (#97). The cell of `A[m, k]`. -/
def gemmA (A : Region) (transA : Bool) (m k : Nat) : Addr :=
  if transA then A.addrAt [k, m] else A.addrAt [m, k]

/-- UNSIGNED. A5.3 (#97). The cell of `B[k, n]`. -/
def gemmB (B : Region) (transB : Bool) (k n : Nat) : Addr :=
  if transB then B.addrAt [n, k] else B.addrAt [k, n]

/-- UNSIGNED. A5.3 (#97). The real value of a float cell; `⊥` for every other cell. -/
def realValue : MemCell → WithBot ℝ
  | ⟨.real, v⟩ | ⟨.fp32, v⟩ | ⟨.fp16, v⟩ | ⟨.bf16, v⟩ | ⟨.f8e4, v⟩ | ⟨.f8e5, v⟩ => v
  | _ => ⊥

/-- UNSIGNED. A5.3 (#97). The cell of float dtype `d` holding `v` (`real` for a dtype that is
not a GEMM accumulator). -/
def accumCell : TileDType → WithBot ℝ → MemCell
  | .fp16, v => ⟨.fp16, v⟩
  | .bf16, v => ⟨.bf16, v⟩
  | .fp32, v => ⟨.fp32, v⟩
  | _, v => ⟨.real, v⟩

/-- UNSIGNED. A5.3 (#97). The product of two values; `⊥` if either is `⊥`. -/
def wmul (x y : WithBot ℝ) : WithBot ℝ := Option.map₂ (· * ·) x y

/-- UNSIGNED. A5.3 (#97). `Σ k < K, A[m, k] * B[k, n]` in state `σ`, in the order `k = 0, 1, …`
(the order does not matter for real numbers; `⊥` in any summand gives `⊥`). -/
noncomputable def gemmDot (A B : Region) (transA transB : Bool) (K m n : Nat) (σ : DistState) :
    WithBot ℝ :=
  ((List.range K).map fun k =>
    wmul (realValue (σ.cell (gemmA A transA m k))) (realValue (σ.cell (gemmB B transB k n)))).sum

/-- UNSIGNED. A5.3 (#97). The new content of `C[m, n]`. -/
noncomputable def gemmValue (A B C : Region) (transA transB clearAccum : Bool) (K m n : Nat)
    (σ : DistState) : MemCell :=
  accumCell C.dtype
    ((if clearAccum then 0 else realValue (σ.cell (C.addrAt [m, n]))) +
      gemmDot A B transA transB K m n σ)

/-- UNSIGNED. A5.3 (#97). The CTA owning a GEMM operand: the shared memory or the fragments
of CTA `c`. -/
def ownTile (c : Cta) : Space → Bool
  | .shared c' | .fragment c' => c' == c
  | _ => false

/-- UNSIGNED. A5.3 (#97). The precondition of a GEMM, as a decidable test (see the module
docstring). -/
def gemmAdmits (support : GemmSupport) (agent : Agent) (A B C : Region)
    (transA transB : Bool) : Bool :=
  support A B C transA transB &&
  (tileSpace A.base.space && tileSpace B.base.space && fragmentSpace C.base.space) &&
  (match agent.cta? with
    | some c => ownTile c A.base.space && ownTile c B.base.space && ownTile c C.base.space
    | none => false) &&
  gemmDTypes A.dtype B.dtype C.dtype &&
  (gemmDims? A B C transA transB).isSome &&
  (!fragmentSpace A.base.space || A.isDense) && (!fragmentSpace B.base.space || B.isDense) &&
  C.isDense &&
  C.addrs.all (fun p => !A.addrs.contains p && !B.addrs.contains p) &&
  decide C.addrs.Nodup

/-- UNSIGNED. A5.3 (#97). `K` of admitted operands. -/
def gemmK (A B C : Region) (transA transB : Bool) : Nat :=
  ((gemmDims? A B C transA transB).map (·.2.2)).getD 0

/-- UNSIGNED. A5.3 (#97). The contract of
`T.gemm(A, B, C, transpose_A, transpose_B, policy, clear_accum)` on resolved operands,
parametric in the support predicate. `policy` selects an instruction and is not an operand of
the contract. It reads the cells of `A`, `B` and `C` and writes each element of `C`. -/
noncomputable def gemmContract (support : GemmSupport) (agent : Agent) (A B C : Region)
    (transA transB clearAccum : Bool) : Contract :=
  Contract.update agent (gemmAdmits support agent A B C transA transB = true)
    (A.cells ∪ B.cells ∪ C.cells) (indices C.extents) C.addrAt
    (fun σ j => gemmValue A B C transA transB clearAccum (gemmK A B C transA transB)
      (j.headD 0) ((j.drop 1).headD 0) σ)

private theorem admits_spec {support : GemmSupport} {agent : Agent} {A B C : Region}
    {transA transB : Bool} (h : gemmAdmits support agent A B C transA transB = true) :
    support A B C transA transB = true ∧
    (tileSpace A.base.space && tileSpace B.base.space && fragmentSpace C.base.space) = true ∧
    (∃ c, agent.cta? = some c ∧ ownTile c A.base.space = true ∧
      ownTile c B.base.space = true ∧ ownTile c C.base.space = true) ∧
    gemmDTypes A.dtype B.dtype C.dtype = true ∧
    (gemmDims? A B C transA transB).isSome = true ∧
    (fragmentSpace A.base.space = true → A.isDense = true) ∧
    (fragmentSpace B.base.space = true → B.isDense = true) ∧
    C.isDense = true ∧
    (∀ p ∈ C.addrs, p ∉ A.addrs ∧ p ∉ B.addrs) ∧
    C.addrs.Nodup := by
  unfold gemmAdmits at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨hs, ⟨⟨htA, htB⟩, hfC⟩⟩, hown⟩, hty⟩, hdim⟩, hfa⟩, hfb⟩, hfc⟩, hdis⟩, hnd⟩ := h
  refine ⟨hs, by simp [htA, htB, hfC], ?_, hty, hdim,
    fun hf => by simpa [hf] using hfa, fun hf => by simpa [hf] using hfb, hfc,
    fun p hp => ?_, by simpa using hnd⟩
  · cases hc : agent.cta? with
    | none => simp [hc] at hown
    | some c =>
      rw [hc] at hown; simp only [Bool.and_eq_true] at hown
      exact ⟨c, rfl, hown.1.1, hown.1.2, hown.2⟩
  · have := List.all_eq_true.1 hdis p hp
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at this
    constructor <;> intro hq <;> simp_all

private theorem ownTile_visible {agent : Agent} {c : Cta} (ha : agent.cta? = some c)
    {p : Addr} (h : ownTile c p.space = true) : ViewName.Visible agent p := by
  rw [ViewName.visible_iff_accessible]
  cases hs : p.space with
  | shared c' | fragment c' =>
    rw [hs] at h
    simp only [ownTile, beq_iff_eq] at h
    subst h
    cases agent <;> simp_all [Accessible, Agent.within, Agent.cta?]
  | _ => rw [hs] at h; simp [ownTile] at h

private theorem mem_cells_of {r : Region} {idx : List Nat} (h : inBounds idx r.extents = true) :
    r.addrAt idx ∈ r.cells :=
  mem_cells.2 (List.mem_map.2 ⟨idx, mem_indices.2 h, rfl⟩)

/-- UNSIGNED. A5.3 (#97). The shapes `gemmDims?` accepts. -/
theorem gemmDims?_eq_some {A B C : Region} {transA transB : Bool} {M N K : Nat} :
    gemmDims? A B C transA transB = some (M, N, K) ↔
      C.extents = [M, N] ∧ A.extents = (if transA then [K, M] else [M, K]) ∧
        B.extents = (if transB then [N, K] else [K, N]) := by
  constructor
  · intro h
    unfold gemmDims? at h
    split at h
    · rename_i a₀ a₁ b₀ b₁ m n hA hB hC
      rw [hA, hB, hC]
      split_ifs at h <;> simp only [reduceCtorEq, Option.some.injEq, Prod.mk.injEq] at h <;>
        obtain ⟨rfl, rfl, rfl⟩ := h <;> simp_all
    · cases h
  · rintro ⟨hC, hA, hB⟩
    unfold gemmDims?
    rw [hC, hA, hB]
    cases transA <;> cases transB <;> simp

private theorem gemmK_eq {A B C : Region} {transA transB : Bool} {M N K : Nat}
    (h : gemmDims? A B C transA transB = some (M, N, K)) : gemmK A B C transA transB = K := by
  simp [gemmK, h]

private theorem mem_indices_two {M N : Nat} {j : List Nat} (h : j ∈ indices [M, N]) :
    ∃ m n, j = [m, n] ∧ m < M ∧ n < N := by
  have hb := mem_indices.1 h
  rcases j with _ | ⟨m, _ | ⟨n, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hb
  exact ⟨m, n, rfl, hb.1, hb.2⟩

private theorem gemmValue_congr {A B C : Region} {transA transB clearAccum : Bool} {K m n : Nat}
    {σ₁ σ₂ : DistState} (hC : σ₁.cell (C.addrAt [m, n]) = σ₂.cell (C.addrAt [m, n]))
    (hA : ∀ k < K, σ₁.cell (gemmA A transA m k) = σ₂.cell (gemmA A transA m k))
    (hB : ∀ k < K, σ₁.cell (gemmB B transB k n) = σ₂.cell (gemmB B transB k n)) :
    gemmValue A B C transA transB clearAccum K m n σ₁ =
      gemmValue A B C transA transB clearAccum K m n σ₂ := by
  have hsum : ((List.range K).map fun k =>
      wmul (realValue (σ₁.cell (gemmA A transA m k))) (realValue (σ₁.cell (gemmB B transB k n)))) =
      ((List.range K).map fun k =>
      wmul (realValue (σ₂.cell (gemmA A transA m k))) (realValue (σ₂.cell (gemmB B transB k n)))) :=
    List.map_congr_left fun k hk => by
      rw [hA k (List.mem_range.1 hk), hB k (List.mem_range.1 hk)]
  simp only [gemmValue, gemmDot, hC, hsum]

/-- UNSIGNED. A5.3 (#97). The GEMM contract has sound footprints for every support predicate. -/
theorem gemmContract_sound (support : GemmSupport) (agent : Agent) (A B C : Region)
    (transA transB clearAccum : Bool) :
    (gemmContract support agent A B C transA transB clearAccum).Sound := by
  refine Contract.update_sound fun h => ?_
  obtain ⟨-, -, ⟨c, hc, -, -, hC⟩, -, hdim, -, -, -, -, hnd⟩ := admits_spec h
  obtain ⟨⟨M, N, K⟩, hd⟩ := Option.isSome_iff_exists.1 hdim
  obtain ⟨hCe, hAe, hBe⟩ := gemmDims?_eq_some.1 hd
  refine ⟨⟨c, hc⟩, fun j _ => ownTile_visible hc hC, hnd, fun σ₁ σ₂ hag j hj => ?_⟩
  rw [hCe] at hj
  obtain ⟨m, n, rfl, hm, hn⟩ := mem_indices_two hj
  have hCm : C.addrAt [m, n] ∈ A.cells ∪ B.cells ∪ C.cells :=
    Or.inr (mem_cells_of (by simp [hCe, inBounds, hm, hn]))
  have hAk : ∀ k < K, gemmA A transA m k ∈ A.cells ∪ B.cells ∪ C.cells := fun k hk =>
    Or.inl (Or.inl (by
      unfold gemmA; cases transA <;> simp only [Bool.false_eq_true, ↓reduceIte] <;>
        exact mem_cells_of (by simp_all [inBounds])))
  have hBk : ∀ k < K, gemmB B transB k n ∈ A.cells ∪ B.cells ∪ C.cells := fun k hk =>
    Or.inl (Or.inr (by
      unfold gemmB; cases transB <;> simp only [Bool.false_eq_true, ↓reduceIte] <;>
        exact mem_cells_of (by simp_all [inBounds])))
  show gemmValue A B C transA transB clearAccum (gemmK A B C transA transB) m n σ₁ =
    gemmValue A B C transA transB clearAccum (gemmK A B C transA transB) m n σ₂
  rw [gemmK_eq hd]
  exact gemmValue_congr (hag _ hCm) (fun k hk => hag _ (hAk k hk)) (fun k hk => hag _ (hBk k hk))

/-- UNSIGNED. A5.3 (#97). A GEMM succeeds exactly when its precondition holds. -/
theorem gemmContract_run_isSome (support : GemmSupport) (agent : Agent) (A B C : Region)
    (transA transB clearAccum : Bool) (σ : DistState) :
    ((gemmContract support agent A B C transA transB clearAccum).run σ).isSome =
      gemmAdmits support agent A B C transA transB := by
  cases h : gemmAdmits support agent A B C transA transB <;>
    simp [Contract.run, gemmContract, Contract.update, h]

/-- UNSIGNED. A5.3 (#97). After a GEMM with dimensions `(M, N, K)`, each element `C[m, n]`
holds `Σ k < K, A[m, k] * B[k, n]` (`gemmDot`), plus its old content unless `clear_accum`, as a
real number in a cell of `C`'s dtype. -/
theorem gemmContract_read {support : GemmSupport} {agent : Agent} {A B C : Region}
    {transA transB clearAccum : Bool} {σ σ' : DistState}
    (h : (gemmContract support agent A B C transA transB clearAccum).run σ = some σ')
    {M N K : Nat} (hd : gemmDims? A B C transA transB = some (M, N, K)) {m n : Nat}
    (hm : m < M) (hn : n < N) :
    σ'.cell (C.addrAt [m, n]) =
      accumCell C.dtype
        ((if clearAccum then 0 else realValue (σ.cell (C.addrAt [m, n]))) +
          gemmDot A B transA transB K m n σ) := by
  have hpre := (Contract.run_eq_some_iff _).1 h |>.1
  obtain ⟨-, -, -, -, -, -, -, -, -, hnd⟩ := admits_spec hpre
  have hj : [m, n] ∈ indices C.extents := by
    rw [(gemmDims?_eq_some.1 hd).1]; exact mem_indices.2 (by simp [inBounds, hm, hn])
  rw [Contract.update_read h hnd hj]
  show gemmValue A B C transA transB clearAccum (gemmK A B C transA transB) m n σ = _
  rw [gemmK_eq hd]
  rfl

/-- UNSIGNED. A5.3 (#97). A GEMM the support predicate rejects fails. -/
theorem gemmContract_unsupported_fails {support : GemmSupport} (agent : Agent)
    {A B C : Region} {transA transB : Bool} (clearAccum : Bool)
    (h : support A B C transA transB = false) (σ : DistState) :
    (gemmContract support agent A B C transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  simp [(admits_spec hpre).1] at h

/-- UNSIGNED. A5.3 (#97). A GEMM with `A` or `B` outside shared and fragment memory, or `C`
outside fragment memory, fails. -/
theorem gemmContract_space_fails (support : GemmSupport) (agent : Agent) {A B C : Region}
    (transA transB clearAccum : Bool)
    (h : (tileSpace A.base.space && tileSpace B.base.space && fragmentSpace C.base.space) = false)
    (σ : DistState) :
    (gemmContract support agent A B C transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  simp [(admits_spec hpre).2.1] at h

/-- UNSIGNED. A5.3 (#97). A GEMM writes only cells of `C`. -/
theorem gemmContract_writes_subset (support : GemmSupport) (agent : Agent) (A B C : Region)
    (transA transB clearAccum : Bool) (σ : DistState) :
    (gemmContract support agent A B C transA transB clearAccum).writes σ ⊆ C.cells := by
  intro p hp
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
  exact mem_cells_of (mem_indices.1 hj)

/-- UNSIGNED. A5.3 (#97). A GEMM run by an agent that is not in a CTA (a whole rank), or with
`A`, `B` or `C` outside the shared memory and fragments of the agent's CTA, fails. -/
theorem gemmContract_foreign_fails (support : GemmSupport) (agent : Agent) {A B C : Region}
    (transA transB clearAccum : Bool)
    (h : ∀ c, agent.cta? = some c → ownTile c A.base.space = false ∨
      ownTile c B.base.space = false ∨ ownTile c C.base.space = false)
    (σ : DistState) :
    (gemmContract support agent A B C transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, ⟨c, hc, ha, hb, hC⟩, -⟩ := admits_spec hpre
  rcases h c hc with h | h | h <;> simp_all

/-- UNSIGNED. A5.3 (#97). A GEMM with a fragment operand that is not a dense region at offset 0
fails (`Region.isDense`). A prefix slice `X[0:k, :]` of the first axis is dense at offset 0, so
this statement does not refuse it (see the module docstring). -/
theorem gemmContract_partial_fragment_fails (support : GemmSupport) (agent : Agent)
    {A B C : Region} (transA transB clearAccum : Bool)
    (h : (fragmentSpace A.base.space && !A.isDense) || (fragmentSpace B.base.space && !B.isDense) ||
      !C.isDense) (σ : DistState) :
    (gemmContract support agent A B C transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, -, -, -, ha, hb, hc, -, -⟩ := admits_spec hpre
  cases hA : fragmentSpace A.base.space <;> cases hB : fragmentSpace B.base.space <;>
    simp_all

/-- UNSIGNED. A5.3 (#97). A GEMM whose `C` shares a cell with `A` or `B` fails. -/
theorem gemmContract_overlap_fails (support : GemmSupport) (agent : Agent) {A B C : Region}
    (transA transB clearAccum : Bool) (h : (C.cells ∩ (A.cells ∪ B.cells)).Nonempty)
    (σ : DistState) :
    (gemmContract support agent A B C transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, -, -, -, -, -, -, hdis, -⟩ := admits_spec hpre
  obtain ⟨p, hc, ha | hb⟩ := h
  · exact (hdis p (mem_cells.1 hc)).1 (mem_cells.1 ha)
  · exact (hdis p (mem_cells.1 hc)).2 (mem_cells.1 hb)

end Ops
end VeriTile.TileLang
