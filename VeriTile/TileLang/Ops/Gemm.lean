import VeriTile.TileLang.Ops.Cells

/-! A5.3 (#97) and A5.3-b (#1548). The contract and builder of `T.gemm`, parametric in a support
predicate.

Signed by the owner on 2026-12-18 (A5.3, #97, owner list 48 item 3; owner decision of
2026-12-10 on #95: P95-2 (b), S2 (a); Option (b) of Q97-1 in #1548): the ten theorems whose
docstrings begin "Signed", and the definitions from `GemmSupport` to `gemmContract` through
their definition closure (docstrings beginning "Frozen"). Not signed: the builder section, from
`evalIndexInt` to `gemmBuilder_ok`, so the allocated shapes that `gemmBuilder` passes to the
contract are not signed either.

`gemmContract support agent A B C allocA allocB allocC transA transB clearAccum` is the meaning of
`T.gemm(A, B, C, transpose_A, transpose_B, policy, clear_accum)` on resolved operands, run by
one CTA, group or thread (`agent`), where `allocA`, `allocB` and `allocC` are the allocated
buffer shapes of the backing buffers of `A`, `B` and `C`. `policy` selects an instruction and is
not an operand of the contract; no statement here mentions instruction selection.

The precondition (`gemmAdmits`):
- the support predicate admits the operands (S2 (a): it sees the operand regions, so it can
  depend on their spaces, dtypes and shapes, and on the two transpose flags);
- `A` and `B` are in the shared memory or the fragments of the agent's CTA, and `C` is a
  fragment of that CTA (`shared.dyn` is shared memory in the model);
- the dtypes are a row of `gemmDTypes`;
- the three regions have rank 2 and their shapes agree with `transpose_A` and `transpose_B`
  as in the pinned `_gemm_dense_slots` (`gemmDims?`);
- every fragment operand is a full region of its allocated buffer (`Region.isFull`, matching
  `is_full_region` at `tilelang/utils/language.py:528`; Option (b) of Q97-1 in #1548): offset 0
  and dense row-major axes matching `allocA` / `allocB` / `allocC`. Unlike `Region.isDense`, this
  refuses a prefix slice `X[0:k, :]` with `k < allocShape[0]`. Every pinned CUDA path that takes
  a fragment operand refuses a non-full fragment via `is_full_region` (files under
  `tilelang/cuda/`): MMA (`op/gemm/gemm_mma.py:106/143/173/200-201`), sm75 (`GemmMMASm75`
  inherits the MMA checks), FMA (`op/gemm/gemm_fma.py:90-94`), sm70
  (`op/gemm/gemm_mma_sm70.py:104/141`), sm120 (`op/gemm/gemm_mma_sm120.py:51/133`) and WGMMA,
  whose `lower` (`op/gemm/gemm_wgmma.py:147/161`) calls the emitter that asserts it
  (`intrinsics/macro/wgmma_macro_generator.py:383` on `C` for ss, `:420-421` on `A` and `C`
  for rs; `B` is always shared per `gemm_wgmma.py:85,:166`), while tcgen05 takes no fragment
  operand (`op/gemm/gemm_tcgen05.py:162-167`). Shared slices (`A`/`B` in `.shared c`) remain
  admitted;
- no cell of `C` is a cell of `A` or `B`, and the cells of `C` are distinct.

`gemmBuilder` and `gemmLibrary` resolve `T.gemm` calls against buffer and scalar bindings in scope:
a buffer name `X` resolves to `(buf, buf.extents)`, and a slice `X[...]` resolves purely against
scalar bindings (no memory reads) via `Region.select` to `(sliced, gemmAllocShape buf.axes subs)`,
dropping point-indexed axes of extent 1 (so a `[1, 2, 2]` fragment indexed as `C3[0, :, :]` is
admitted as at the pin, while a point index on an axis of extent `> 1` or a prefix slice
`C_big[0:2, :]` still fails `Region.isFull`; a point index on a non-leading unit axis is
admitted, although the pinned `_gemm_dense_slots` refuses it). A valid slice of a fragment
therefore builds `ok (gemmContract ...)` and reaches `gemmContract`, where
`gemmContract_partial_fragment_fails` refuses it.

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

/-- Frozen (A5.3, #97). A GEMM support predicate on the operand regions `A`, `B` and `C`
and on `transpose_A` and `transpose_B` (S2 (a)). -/
abbrev GemmSupport := Region → Region → Region → Bool → Bool → Bool

/-- Frozen (A5.3, #97). A shared or fragment space. -/
def tileSpace : Space → Bool
  | .shared _ | .fragment _ => true
  | _ => false

/-- Frozen (A5.3, #97). A fragment space. -/
def fragmentSpace : Space → Bool
  | .fragment _ => true
  | _ => false

/-- Frozen (A5.3, #97). A shared space. -/
def sharedSpace : Space → Bool
  | .shared _ => true
  | _ => false

/-- Frozen (A5.3, #97). The dtype rows `(A, B, C)` the contract admits: `float16` inputs with
a `float16` or `float32` accumulator, `bfloat16` inputs with a `float32` accumulator, and
`float32` inputs with a `float32` accumulator. They are a subset of the dtypes of the pinned
MMA generator (`tilelang/cuda/intrinsics/macro/mma_macro_generator.py:57-74`), which runs
`float32` inputs as TF32 (`:158-161`); the model claims no TF32 precision. -/
def gemmDTypes : TileDType → TileDType → TileDType → Bool
  | .fp16, .fp16, .fp16 | .fp16, .fp16, .fp32 | .bf16, .bf16, .fp32 | .fp32, .fp32, .fp32 => true
  | _, _, _ => false

/-- Frozen (A5.3, #97). `(M, N, K)` of rank-2 operands whose shapes agree: `A` is `M × K`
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

/-- Frozen (A5.3, #97). The cell of `A[m, k]`. -/
def gemmA (A : Region) (transA : Bool) (m k : Nat) : Addr :=
  if transA then A.addrAt [k, m] else A.addrAt [m, k]

/-- Frozen (A5.3, #97). The cell of `B[k, n]`. -/
def gemmB (B : Region) (transB : Bool) (k n : Nat) : Addr :=
  if transB then B.addrAt [n, k] else B.addrAt [k, n]

/-- Frozen (A5.3, #97). The real value of a float cell; `⊥` for every other cell. -/
def realValue : MemCell → WithBot ℝ
  | ⟨.real, v⟩ | ⟨.fp32, v⟩ | ⟨.fp16, v⟩ | ⟨.bf16, v⟩ | ⟨.f8e4, v⟩ | ⟨.f8e5, v⟩ => v
  | _ => ⊥

/-- Frozen (A5.3, #97). The cell of float dtype `d` holding `v` (`real` for a dtype that is
not a GEMM accumulator). -/
def accumCell : TileDType → WithBot ℝ → MemCell
  | .fp16, v => ⟨.fp16, v⟩
  | .bf16, v => ⟨.bf16, v⟩
  | .fp32, v => ⟨.fp32, v⟩
  | _, v => ⟨.real, v⟩

/-- Frozen (A5.3, #97). The product of two values; `⊥` if either is `⊥`. -/
def wmul (x y : WithBot ℝ) : WithBot ℝ := Option.map₂ (· * ·) x y

/-- Frozen (A5.3, #97). `Σ k < K, A[m, k] * B[k, n]` in state `σ`, in the order `k = 0, 1, …`
(the order does not matter for real numbers; `⊥` in any summand gives `⊥`). -/
noncomputable def gemmDot (A B : Region) (transA transB : Bool) (K m n : Nat) (σ : DistState) :
    WithBot ℝ :=
  ((List.range K).map fun k =>
    wmul (realValue (σ.cell (gemmA A transA m k))) (realValue (σ.cell (gemmB B transB k n)))).sum

/-- Frozen (A5.3, #97). The new content of `C[m, n]`. -/
noncomputable def gemmValue (A B C : Region) (transA transB clearAccum : Bool) (K m n : Nat)
    (σ : DistState) : MemCell :=
  accumCell C.dtype
    ((if clearAccum then 0 else realValue (σ.cell (C.addrAt [m, n]))) +
      gemmDot A B transA transB K m n σ)

/-- Frozen (A5.3, #97). The CTA owning a GEMM operand: the shared memory or the fragments
of CTA `c`. -/
def ownTile (c : Cta) : Space → Bool
  | .shared c' | .fragment c' => c' == c
  | _ => false

/-- Frozen (A5.3, #97; A5.3-b, #1548). The precondition of a GEMM, as a decidable test
(see the module docstring). `allocA`, `allocB` and `allocC` are the allocated buffer shapes of the
backing buffers of `A`, `B` and `C`. -/
def gemmAdmits (support : GemmSupport) (agent : Agent) (A B C : Region)
    (allocA allocB allocC : List Nat) (transA transB : Bool) : Bool :=
  support A B C transA transB &&
  (tileSpace A.base.space && tileSpace B.base.space && fragmentSpace C.base.space) &&
  (match agent.cta? with
    | some c => ownTile c A.base.space && ownTile c B.base.space && ownTile c C.base.space
    | none => false) &&
  gemmDTypes A.dtype B.dtype C.dtype &&
  (gemmDims? A B C transA transB).isSome &&
  (!fragmentSpace A.base.space || A.isFull allocA) &&
  (!fragmentSpace B.base.space || B.isFull allocB) &&
  C.isFull allocC &&
  C.addrs.all (fun p => !A.addrs.contains p && !B.addrs.contains p) &&
  decide C.addrs.Nodup

/-- Frozen (A5.3, #97). `K` of admitted operands. -/
def gemmK (A B C : Region) (transA transB : Bool) : Nat :=
  ((gemmDims? A B C transA transB).map (·.2.2)).getD 0

/-- Frozen (A5.3, #97; A5.3-b, #1548). The contract of
`T.gemm(A, B, C, transpose_A, transpose_B, policy, clear_accum)` on resolved operands,
parametric in the support predicate. `allocA`, `allocB` and `allocC` are the allocated shapes of
the backing buffers of `A`, `B` and `C`. `policy` selects an instruction and is not an operand of
the contract. It reads the cells of `A`, `B` and `C` and writes each element of `C`. -/
noncomputable def gemmContract (support : GemmSupport) (agent : Agent) (A B C : Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool) : Contract :=
  Contract.update agent (gemmAdmits support agent A B C allocA allocB allocC transA transB = true)
    (A.cells ∪ B.cells ∪ C.cells) (indices C.extents) C.addrAt
    (fun σ j => gemmValue A B C transA transB clearAccum (gemmK A B C transA transB)
      (j.headD 0) ((j.drop 1).headD 0) σ)

private theorem admits_spec {support : GemmSupport} {agent : Agent} {A B C : Region}
    {allocA allocB allocC : List Nat} {transA transB : Bool}
    (h : gemmAdmits support agent A B C allocA allocB allocC transA transB = true) :
    support A B C transA transB = true ∧
    (tileSpace A.base.space && tileSpace B.base.space && fragmentSpace C.base.space) = true ∧
    (∃ c, agent.cta? = some c ∧ ownTile c A.base.space = true ∧
      ownTile c B.base.space = true ∧ ownTile c C.base.space = true) ∧
    gemmDTypes A.dtype B.dtype C.dtype = true ∧
    (gemmDims? A B C transA transB).isSome = true ∧
    (fragmentSpace A.base.space = true → A.isFull allocA = true) ∧
    (fragmentSpace B.base.space = true → B.isFull allocB = true) ∧
    C.isFull allocC = true ∧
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

/-- Signed (A5.3, #97). The shapes `gemmDims?` accepts. -/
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
      split_ifs at h <;> simp only [Option.some.injEq, Prod.mk.injEq] at h <;>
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

/-- Signed (A5.3, #97; A5.3-b, #1548). The GEMM contract has sound footprints for every support
predicate. -/
theorem gemmContract_sound (support : GemmSupport) (agent : Agent) (A B C : Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool) :
    (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).Sound := by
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

/-- Signed (A5.3, #97; A5.3-b, #1548). A GEMM succeeds exactly when its precondition holds. -/
theorem gemmContract_run_isSome (support : GemmSupport) (agent : Agent) (A B C : Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool) (σ : DistState) :
    ((gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).run σ).isSome =
      gemmAdmits support agent A B C allocA allocB allocC transA transB := by
  cases h : gemmAdmits support agent A B C allocA allocB allocC transA transB <;>
    simp [Contract.run, gemmContract, Contract.update, h]

/-- Signed (A5.3, #97; A5.3-b, #1548). After a GEMM with dimensions `(M, N, K)`, each element
`C[m, n]` holds `Σ k < K, A[m, k] * B[k, n]` (`gemmDot`), plus its old content unless
`clear_accum`, as a real number in a cell of `C`'s dtype. -/
theorem gemmContract_read {support : GemmSupport} {agent : Agent} {A B C : Region}
    {allocA allocB allocC : List Nat} {transA transB clearAccum : Bool} {σ σ' : DistState}
    (h : (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).run σ =
      some σ')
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

/-- Signed (A5.3, #97; A5.3-b, #1548). A GEMM the support predicate rejects fails. -/
theorem gemmContract_unsupported_fails {support : GemmSupport} (agent : Agent)
    {A B C : Region} (allocA allocB allocC : List Nat) {transA transB : Bool} (clearAccum : Bool)
    (h : support A B C transA transB = false) (σ : DistState) :
    (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  simp [(admits_spec hpre).1] at h

/-- Signed (A5.3, #97; A5.3-b, #1548). A GEMM with `A` or `B` outside shared and fragment
memory, or `C` outside fragment memory, fails. -/
theorem gemmContract_space_fails (support : GemmSupport) (agent : Agent) {A B C : Region}
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool)
    (h : (tileSpace A.base.space && tileSpace B.base.space && fragmentSpace C.base.space) = false)
    (σ : DistState) :
    (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  simp [(admits_spec hpre).2.1] at h

/-- Signed (A5.3, #97; A5.3-b, #1548). A GEMM writes only cells of `C`. -/
theorem gemmContract_writes_subset (support : GemmSupport) (agent : Agent) (A B C : Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool) (σ : DistState) :
    (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).writes σ ⊆
      C.cells := by
  intro p hp
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
  exact mem_cells_of (mem_indices.1 hj)

/-- Signed (A5.3, #97; A5.3-b, #1548). A GEMM run by an agent that is not in a CTA (a whole
rank), or with `A`, `B` or `C` outside the shared memory and fragments of the agent's CTA,
fails. -/
theorem gemmContract_foreign_fails (support : GemmSupport) (agent : Agent) {A B C : Region}
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool)
    (h : ∀ c, agent.cta? = some c → ownTile c A.base.space = false ∨
      ownTile c B.base.space = false ∨ ownTile c C.base.space = false)
    (σ : DistState) :
    (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, ⟨c, hc, ha, hb, hC⟩, -⟩ := admits_spec hpre
  rcases h c hc with h | h | h <;> simp_all

/-- Signed (A5.3, #97; A5.3-b, #1548). A GEMM with a fragment operand that is not a full region
of its allocated buffer (`Region.isFull`, matching pinned `is_full_region`) fails, including
prefix slices `X[0:k, :]` with `k < allocShape[0]`. Shared slices are not refused by this check. -/
theorem gemmContract_partial_fragment_fails (support : GemmSupport) (agent : Agent)
    {A B C : Region} {allocA allocB allocC : List Nat} (transA transB clearAccum : Bool)
    (h : (fragmentSpace A.base.space && !A.isFull allocA) ||
      (fragmentSpace B.base.space && !B.isFull allocB) || !C.isFull allocC) (σ : DistState) :
    (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, -, -, -, ha, hb, hc, -, -⟩ := admits_spec hpre
  cases hA : fragmentSpace A.base.space <;> cases hB : fragmentSpace B.base.space <;>
    simp_all

/-- Signed (A5.3, #97; A5.3-b, #1548). A GEMM whose `C` shares a cell with `A` or `B` fails. -/
theorem gemmContract_overlap_fails (support : GemmSupport) (agent : Agent) {A B C : Region}
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool)
    (h : (C.cells ∩ (A.cells ∪ B.cells)).Nonempty) (σ : DistState) :
    (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, -, -, -, -, -, -, hdis, -⟩ := admits_spec hpre
  obtain ⟨p, hc, ha | hb⟩ := h
  · exact (hdis p (mem_cells.1 hc)).1 (mem_cells.1 ha)
  · exact (hdis p (mem_cells.1 hc)).2 (mem_cells.1 hb)

/-! ## Builder -/

/-- UNSIGNED. A5.3-b (#1548). Pure evaluation of an integer index expression against scalar
bindings in scope (no memory reads). -/
def evalIndexInt (names : List (Name × Scalar)) : Value → Except String Int
  | .integer n => .ok (Int.ofNat n)
  | .ident n => match names.lookup n with
    | some (.integer i) | some (.int64 i) => .ok i
    | _ => .error s!"{n} is not an integer in scope"
  | .neg x => (fun i => -i) <$> evalIndexInt names x
  | .binary op x y => do
    let a ← evalIndexInt names x
    let b ← evalIndexInt names y
    match op with
    | .add => .ok (a + b)
    | .sub => .ok (a - b)
    | .mul => .ok (a * b)
    | .floorDiv =>
      if b == 0 then .error "integer division by zero"
      else .ok (if b > 0 then a / b else (-a) / (-b))
    | .mod =>
      if b == 0 then .error "integer division by zero"
      else
        let q := if b > 0 then a / b else (-a) / (-b)
        .ok (a - b * q)
    | _ => .error "unsupported integer index operator"
  | _ => .error "expected an integer index expression"

/-- UNSIGNED. A5.3-b (#1548). Pure evaluation of point and slice subscripts against scalar
bindings in scope (no memory reads). -/
def evalSubscripts (names : List (Name × Scalar)) : List Index → Except String (List Subscript)
  | [] => .ok []
  | .atIndex x :: xs => do
    return .point (← evalIndexInt names x) :: (← evalSubscripts names xs)
  | .slice lo hi :: xs => do
    let i ← match lo with
      | none => pure none
      | some x => some <$> evalIndexInt names x
    let j ← match hi with
      | none => pure none
      | some x => some <$> evalIndexInt names x
    return .range i j :: (← evalSubscripts names xs)

/-- UNSIGNED. A5.3-b (#1548). Effective allocated shape after a subscript list: drops axes
point-indexed at extent 1 and keeps all other axes, so a point index on an axis of extent `> 1`
fails `Region.isFull`. For fullness this matches pinned `is_full_region`, where a unit axis
indexed at `0` covers `[0:1]` of extent `1`. It does not model the rank rule of pinned
`_gemm_dense_slots` (`tilelang/language/gemm_op.py:70-75`), which requires every axis but the
last two of the operand's region to have extent 1: the two rules differ in both directions. A
point index on a non-leading unit axis (`C_mid[:, 0, :]` of a `[2, 1, 2]` fragment) is dropped
here and the call is admitted, while the pin refuses it; a range on a leading unit axis
(`C_unit[0:1, :, :]` of a `[1, 2, 2]` fragment) is kept, so the operand has rank 3 and the call
is refused, while the pin admits it. -/
def gemmAllocShape (axes : List Axis) (subs : List Subscript) : List Nat :=
  (axes.zip subs).filterMap fun (ax, sub) =>
    match sub with
    | .point _ => if ax.extent == 1 then none else some ax.extent
    | .range _ _ => some ax.extent

/-- UNSIGNED. A5.3-b (#1548). Resolve a `T.gemm` matrix operand (a buffer name or a slice of a
buffer in scope) to `(resolvedRegion, effectiveAllocShape)`. A valid slice of a fragment succeeds
here and carries `gemmAllocShape buf.axes subs` (dropping point-indexed extent-1 axes and keeping
all others) so non-full slices reach `gemmContract` and are refused via
`gemmContract_partial_fragment_fails`. -/
def gemmOperand (names : List (Name × Scalar)) : Option Value → Except String (Region × List Nat)
  | some (.ident n) => match names.lookup n with
    | some (.region buf) => .ok (buf, buf.extents)
    | _ => .error s!"{n} is not a buffer in scope"
  | some (.index n idxs) => match names.lookup n with
    | some (.region buf) => do
      let subs ← evalSubscripts names idxs
      let sliced ← buf.select subs
      return (sliced, gemmAllocShape buf.axes subs)
    | _ => .error s!"{n} is not a buffer in scope"
  | _ => .error "a GEMM operand must be a buffer name or slice"

/-- UNSIGNED. A5.3-b (#1548). Resolve an optional boolean flag of `T.gemm` from a boolean literal
or a bound boolean name in scope. -/
def gemmBoolOperand (names : List (Name × Scalar)) (default : Bool) :
    Option Value → Except String Bool
  | none => .ok default
  | some (.boolean b) => .ok b
  | some (.ident n) => match names.lookup n with
    | some (.boolean b) => .ok b
    | _ => .error s!"{n} is not a boolean in scope"
  | some _ => .error "expected a boolean operand"

/-- UNSIGNED. A5.3-b (#1548). Validate the optional `policy` argument of `T.gemm`: omitted, or a
`T.GemmWarpPolicy.*` value (ignored by contract semantics). -/
def gemmPolicyOperand : Option Value → Except String Unit
  | none => .ok ()
  | some (.ident (.str `T.GemmWarpPolicy _)) => .ok ()
  | some _ => .error "policy must be a T.GemmWarpPolicy value"

/-- UNSIGNED. A5.3-b (#1548). The contract builder of
`T.gemm(A, B, C, transpose_A, transpose_B, policy, clear_accum)`. -/
noncomputable def gemmBuilder (support : GemmSupport) : Builder := fun agent names c => do
  let (A, allocA) ← gemmOperand names (c.operand? `A)
  let (B, allocB) ← gemmOperand names (c.operand? `B)
  let (C, allocC) ← gemmOperand names (c.operand? `C)
  let transA ← gemmBoolOperand names false (c.operand? `transpose_A)
  let transB ← gemmBoolOperand names false (c.operand? `transpose_B)
  let _ ← gemmPolicyOperand (c.operand? `policy)
  let clearAccum ← gemmBoolOperand names false (c.operand? `clear_accum)
  return gemmContract support agent A B C allocA allocB allocC transA transB clearAccum

/-- UNSIGNED. A5.3-b (#1548). The library entry for `T.gemm`, parametric in `support`. -/
noncomputable def gemmLibrary (support : GemmSupport) : Library
  | `T.gemm => some (gemmBuilder support)
  | _ => none

/-- UNSIGNED. A5.3-b (#1548). Resolving a buffer name yields the buffer and its own extents. -/
theorem gemmOperand_ident {names : List (Name × Scalar)} {n : Name} {buf : Region}
    (h : names.lookup n = some (.region buf)) :
    gemmOperand names (some (.ident n)) = .ok (buf, buf.extents) := by
  simp [gemmOperand, h]

/-- UNSIGNED. A5.3-b (#1548). Resolving a valid slice yields the sliced region paired with the
backing buffer's effective allocated shape (dropping point-indexed extent-1 axes). -/
theorem gemmOperand_index {names : List (Name × Scalar)} {n : Name} {idxs : List Index}
    {buf sliced : Region} {subs : List Subscript}
    (h : names.lookup n = some (.region buf))
    (hs : evalSubscripts names idxs = .ok subs)
    (hl : buf.select subs = .ok sliced) :
    gemmOperand names (some (.index n idxs)) = .ok (sliced, gemmAllocShape buf.axes subs) := by
  simp [gemmOperand, h, hs, hl, bind, Except.bind, pure, Except.pure]

/-- UNSIGNED. A5.3-b (#1548). When every operand resolves, `gemmBuilder` returns the
corresponding `gemmContract` carrying each backing buffer's allocated shape. -/
theorem gemmBuilder_ok {support : GemmSupport} {agent : Agent}
    {names : List (Name × Scalar)} {c : TileOpCall}
    {A B C : Region} {allocA allocB allocC : List Nat}
    {transA transB clearAccum : Bool}
    (hA : gemmOperand names (c.operand? `A) = .ok (A, allocA))
    (hB : gemmOperand names (c.operand? `B) = .ok (B, allocB))
    (hC : gemmOperand names (c.operand? `C) = .ok (C, allocC))
    (htA : gemmBoolOperand names false (c.operand? `transpose_A) = .ok transA)
    (htB : gemmBoolOperand names false (c.operand? `transpose_B) = .ok transB)
    (hp : gemmPolicyOperand (c.operand? `policy) = .ok ())
    (hca : gemmBoolOperand names false (c.operand? `clear_accum) = .ok clearAccum) :
    gemmBuilder support agent names c =
      .ok (gemmContract support agent A B C allocA allocB allocC transA transB clearAccum) := by
  simp [gemmBuilder, hA, hB, hC, htA, htB, hp, hca, bind, Except.bind, pure, Except.pure]

end Ops
end VeriTile.TileLang
