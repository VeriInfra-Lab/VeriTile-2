import VeriTile.TileLang.Ops.Gemm
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Copy

/-! A5.4 (#98). The sm_90 GEMM and fragment-to-fragment copy support predicates from the first
GPU batch (`tilelang-gemm-sm90-001`, #2270).

UNSIGNED (awaiting owner sign-off on A5.4, #98).

Under Protocol 1 section 7 (`documents/GpuExchangeProtocol.md`), GPU results are empirical
evidence only and never define Lean semantics. This module encodes the owner decision on #98
(owner list 56 item 7, option (a)): every combination that passed in `tilelang-gemm-sm90-001`
(request commit `5b2a412cf05798589b6cb7a2e5cffed5d69314ac`, `gpu-results` commit
`e94de6c55d59ac23fefff3b4f5303d976f3c3955`, judged with exit 0: 23 `ok`, 1 `compile_rejected`,
TileLang `35850c06875bcc84751417982bf7b4d662bafdbc`, one NVIDIA H800 PCIe `sm_90`) enters the
support predicate as an explicit row citing its exact batch test ID and commits:

- `supportSm90 : GemmSupport` enumerates the 19 passing GEMM rows (`sm90GemmRows`):
  `sr` (3 rows), `rr` (3 rows), `rs` without and with `transpose_A` (6 rows), and `ss` (7 rows),
  across the batch's tested `(transA, transB, inDType, outDType)` combinations (`fp16→fp32`,
  `fp16→fp16`, `bf16→fp32`). Untested combinations (such as `fp32→fp32` GEMM, `sr`/`rr` with
  `transpose_A` or `transpose_B`, `rs` with `transpose_B`, or untested `ss` transpose/dtype pairs)
  remain rejected (`false`).
- `copySupportSm90 : FragmentCopyMode → Region → Region → Bool` enumerates the 4 passing
  fragment-to-fragment copy rows (`sm90FragmentCopyRows`): `same` (`fp32→fp32`, `fp16→fp16`),
  `cast` (`fp32→fp16`), and `remapReg` (`fp16→fp16`). For `remapThread`, a compile-time rejection
  was observed in the batch (`frag-copy-remap-thread-fp16`: `compile_rejected`, TileLang layout
  check, not round-tripping). It is not a finding; `copySupportSm90 .remapThread` returns `false`.

See `documents/tilelang/GemmSm90Findings.md` for the full 24-row findings table and kernel list. -/
namespace VeriTile.TileLang.Ops
open VeriTile.Dist Expr
open VeriTile.Triton (TileDType)

/-! ## GEMM support table (`supportSm90`) -/

/-- UNSIGNED. A5.4 (#98). Operand memory space for an sm_90 GEMM support row: CTA shared memory
(`s`) or CTA fragment registers (`r`). -/
inductive Sm90OperandSpace where
  | shared
  | fragment
  deriving DecidableEq, Repr

/-- UNSIGNED. A5.4 (#98). Whether a Dist memory space matches an sm_90 GEMM operand space. -/
def Sm90OperandSpace.matches : Sm90OperandSpace → Space → Bool
  | .shared, .shared _ => true
  | .fragment, .fragment _ => true
  | _, _ => false

/-- UNSIGNED. A5.4 (#98). One admitted GEMM combination from GPU batch `tilelang-gemm-sm90-001`
(#2270), recording its exact batch test ID, operand spaces, transpose flags, input/accumulator
dtypes, and provenance commits (`e94de6c55` on `gpu-results`, `5b2a412cf` on `main`). -/
structure Sm90GemmRow where
  testId : String
  aSpace : Sm90OperandSpace
  bSpace : Sm90OperandSpace
  transA : Bool
  transB : Bool
  inDType : TileDType
  outDType : TileDType
  resultCommit : String := "e94de6c55"
  requestCommit : String := "5b2a412cf"
  deriving DecidableEq, Repr

/-- UNSIGNED. A5.4 (#98). Whether a single `Sm90GemmRow` admits the given GEMM operands and
transpose flags. CTA ownership, fragment `C` space, rank-2 shape agreement, fragment fullness,
and cell disjointness remain enforced by `gemmAdmits`. -/
def Sm90GemmRow.admits (row : Sm90GemmRow) (A B C : Region) (transA transB : Bool) : Bool :=
  row.aSpace.matches A.base.space &&
  row.bSpace.matches B.base.space &&
  (transA == row.transA) &&
  (transB == row.transB) &&
  (A.dtype == row.inDType) &&
  (B.dtype == row.inDType) &&
  (C.dtype == row.outDType)

/-- UNSIGNED. A5.4 (#98). The 19 GEMM combinations that passed in `tilelang-gemm-sm90-001`
(#2270, result commit `e94de6c55`, request commit `5b2a412cf`), one row per batch test case,
admitted under owner list 56 item 7 option (a). -/
def sm90GemmRows : List Sm90GemmRow := [
  -- baseline_control (1 row)
  { testId := "ss-nn-fp16-fp32", aSpace := .shared, bSpace := .shared,
    transA := false, transB := false, inDType := .fp16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  -- sr (3 rows)
  { testId := "sr-nn-fp16-fp32", aSpace := .shared, bSpace := .fragment,
    transA := false, transB := false, inDType := .fp16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "sr-nn-fp16-fp16", aSpace := .shared, bSpace := .fragment,
    transA := false, transB := false, inDType := .fp16, outDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "sr-nn-bf16-fp32", aSpace := .shared, bSpace := .fragment,
    transA := false, transB := false, inDType := .bf16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  -- rr (3 rows)
  { testId := "rr-nn-fp16-fp32", aSpace := .fragment, bSpace := .fragment,
    transA := false, transB := false, inDType := .fp16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "rr-nn-fp16-fp16", aSpace := .fragment, bSpace := .fragment,
    transA := false, transB := false, inDType := .fp16, outDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "rr-nn-bf16-fp32", aSpace := .fragment, bSpace := .fragment,
    transA := false, transB := false, inDType := .bf16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  -- rs_control and rs_trans_a (6 rows)
  { testId := "rs-nn-fp16-fp32", aSpace := .fragment, bSpace := .shared,
    transA := false, transB := false, inDType := .fp16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "rs-tn-fp16-fp32", aSpace := .fragment, bSpace := .shared,
    transA := true, transB := false, inDType := .fp16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "rs-nn-fp16-fp16", aSpace := .fragment, bSpace := .shared,
    transA := false, transB := false, inDType := .fp16, outDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "rs-tn-fp16-fp16", aSpace := .fragment, bSpace := .shared,
    transA := true, transB := false, inDType := .fp16, outDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "rs-nn-bf16-fp32", aSpace := .fragment, bSpace := .shared,
    transA := false, transB := false, inDType := .bf16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "rs-tn-bf16-fp32", aSpace := .fragment, bSpace := .shared,
    transA := true, transB := false, inDType := .bf16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  -- ss_variants (6 rows)
  { testId := "ss-nn-fp16-fp16", aSpace := .shared, bSpace := .shared,
    transA := false, transB := false, inDType := .fp16, outDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "ss-nn-bf16-fp32", aSpace := .shared, bSpace := .shared,
    transA := false, transB := false, inDType := .bf16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "ss-nt-fp16-fp32", aSpace := .shared, bSpace := .shared,
    transA := false, transB := true, inDType := .fp16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "ss-tn-fp16-fp32", aSpace := .shared, bSpace := .shared,
    transA := true, transB := false, inDType := .fp16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "ss-tt-fp16-fp16", aSpace := .shared, bSpace := .shared,
    transA := true, transB := true, inDType := .fp16, outDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "ss-nt-bf16-fp32", aSpace := .shared, bSpace := .shared,
    transA := false, transB := true, inDType := .bf16, outDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" }
]

/-- UNSIGNED. A5.4 (#98). The sm_90 GEMM support predicate: admits exactly the 19 combinations
recorded in `sm90GemmRows` from `tilelang-gemm-sm90-001` (`e94de6c55`, request `5b2a412cf`). -/
def supportSm90 : GemmSupport := fun A B C transA transB =>
  sm90GemmRows.any fun row => row.admits A B C transA transB

/-- UNSIGNED. A5.4 (#98). The batch's 3 tested `(inDType, outDType)` pairs: `fp16→fp32`,
`fp16→fp16`, and `bf16→fp32`. -/
def sm90GemmDTypePairs : List (TileDType × TileDType) :=
  [(.fp16, .fp32), (.fp16, .fp16), (.bf16, .fp32)]

/-- UNSIGNED. A5.4 (#98). The 7 `(transA, transB, inDType, outDType)` tuples tested for `ss`
in `tilelang-gemm-sm90-001`. -/
def sm90SsConfigs : List (Bool × Bool × TileDType × TileDType) :=
  [ (false, false, .fp16, .fp32),
    (false, false, .fp16, .fp16),
    (false, false, .bf16, .fp32),
    (false, true,  .fp16, .fp32),
    (true,  false, .fp16, .fp32),
    (true,  true,  .fp16, .fp16),
    (false, true,  .bf16, .fp32) ]

/-! ## Fragment-to-fragment copy support table (`copySupportSm90`) -/

/-- UNSIGNED. A5.4 (#98). Fragment-to-fragment `T.copy` layout/dtype mode classified by
`tilelang-gemm-sm90-001`:
- `same`: identical fragment layout and dtype (`frag-copy-same-fp32-fp32`,
  `frag-copy-same-fp16-fp16`);
- `cast`: identical fragment layout with floating-point dtype cast (`frag-copy-cast-fp32-fp16`);
- `remapReg`: same thread ownership per element with intra-thread register permutation
  (`frag-copy-remap-reg-fp16`);
- `remapThread`: cross-thread fragment layout remapping (`frag-copy-remap-thread-fp16`), where
  a compile-time rejection was observed in the batch (`frag-copy-remap-thread-fp16`:
  `compile_rejected`, TileLang layout check, not round-tripping). It is not a finding. -/
inductive FragmentCopyMode where
  | same
  | cast
  | remapReg
  | remapThread
  deriving DecidableEq, Repr

/-- UNSIGNED. A5.4 (#98). One admitted fragment-to-fragment copy combination from GPU batch
`tilelang-gemm-sm90-001` (#2270), citing its exact batch test ID and provenance commits. -/
structure Sm90FragmentCopyRow where
  testId : String
  mode : FragmentCopyMode
  srcDType : TileDType
  dstDType : TileDType
  resultCommit : String := "e94de6c55"
  requestCommit : String := "5b2a412cf"
  deriving DecidableEq, Repr

/-- UNSIGNED. A5.4 (#98). Whether a single `Sm90FragmentCopyRow` admits a fragment-to-fragment
copy of the given mode and source/destination regions. -/
def Sm90FragmentCopyRow.admits (row : Sm90FragmentCopyRow) (mode : FragmentCopyMode)
    (src dst : Region) : Bool :=
  isFragment src.base.space &&
  isFragment dst.base.space &&
  (mode == row.mode) &&
  (src.dtype == row.srcDType) &&
  (dst.dtype == row.dstDType)

/-- UNSIGNED. A5.4 (#98). The 4 fragment-to-fragment copy combinations that passed
bit-identically in `tilelang-gemm-sm90-001` (#2270, `e94de6c55`, request `5b2a412cf`), admitted
under owner list 56 item 7 option (a). `remapThread` is omitted because a compile-time rejection
was observed in the batch (`frag-copy-remap-thread-fp16`: `compile_rejected`, TileLang layout
check, not round-tripping); it is not a finding. -/
def sm90FragmentCopyRows : List Sm90FragmentCopyRow := [
  { testId := "frag-copy-same-fp32-fp32", mode := .same, srcDType := .fp32, dstDType := .fp32,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "frag-copy-same-fp16-fp16", mode := .same, srcDType := .fp16, dstDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "frag-copy-cast-fp32-fp16", mode := .cast, srcDType := .fp32, dstDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" },
  { testId := "frag-copy-remap-reg-fp16", mode := .remapReg, srcDType := .fp16, dstDType := .fp16,
    resultCommit := "e94de6c55", requestCommit := "5b2a412cf" }
]

/-- UNSIGNED. A5.4 (#98). The sm_90 fragment-to-fragment copy support predicate: admits `same`,
`cast`, and `remapReg` on the 4 passing combinations of `tilelang-gemm-sm90-001`
(`sm90FragmentCopyRows`), and rejects `remapThread` (`frag-copy-remap-thread-fp16`: a
compile-time rejection was observed in the batch — `compile_rejected`, TileLang layout check,
not round-tripping; it is not a finding). -/
def copySupportSm90 (mode : FragmentCopyMode) (src dst : Region) : Bool :=
  sm90FragmentCopyRows.any fun row => row.admits mode src dst

/-! ## Table invariants -/

/-- UNSIGNED. A5.4 (#98). `sm90GemmRows` records all 19 passing GEMM cases from
`tilelang-gemm-sm90-001`. -/
theorem sm90GemmRows_length : sm90GemmRows.length = 19 := rfl

/-- UNSIGNED. A5.4 (#98). Every row of `sm90GemmRows` has a distinct batch test ID. -/
theorem sm90GemmRows_nodup : (sm90GemmRows.map (·.testId)).Nodup := by decide

/-- UNSIGNED. A5.4 (#98). Every row of `sm90GemmRows` cites `gpu-results` commit `e94de6c55`
and request commit `5b2a412cf`. -/
theorem sm90GemmRows_commits :
    ∀ row ∈ sm90GemmRows, row.resultCommit = "e94de6c55" ∧ row.requestCommit = "5b2a412cf" := by
  decide

/-- UNSIGNED. A5.4 (#98). `sm90FragmentCopyRows` records all 4 passing fragment-copy cases from
`tilelang-gemm-sm90-001`. -/
theorem sm90FragmentCopyRows_length : sm90FragmentCopyRows.length = 4 := rfl

/-- UNSIGNED. A5.4 (#98). Every row of `sm90FragmentCopyRows` has a distinct batch test ID. -/
theorem sm90FragmentCopyRows_nodup : (sm90FragmentCopyRows.map (·.testId)).Nodup := by decide

/-- UNSIGNED. A5.4 (#98). Every row of `sm90FragmentCopyRows` cites `gpu-results` commit
`e94de6c55` and request commit `5b2a412cf`. -/
theorem sm90FragmentCopyRows_commits :
    ∀ row ∈ sm90FragmentCopyRows,
      row.resultCommit = "e94de6c55" ∧ row.requestCommit = "5b2a412cf" := by
  decide

/-! ## Characterization of `supportSm90` -/

/-- UNSIGNED. A5.4 (#98). `Sm90OperandSpace.matches` matches CTA shared or fragment spaces. -/
theorem Sm90OperandSpace.matches_iff (sp : Sm90OperandSpace) (s : Space) :
    sp.matches s = true ↔
      (sp = .shared ∧ ∃ c, s = .shared c) ∨ (sp = .fragment ∧ ∃ c, s = .fragment c) := by
  cases sp <;> cases s <;> simp [Sm90OperandSpace.matches]

/-- UNSIGNED. A5.4 (#98). Exact row-table characterization of `supportSm90`: it holds if and only
if the operands and transpose flags match one of the 19 passing rows in `sm90GemmRows`. -/
theorem supportSm90_iff (A B C : Region) (transA transB : Bool) :
    supportSm90 A B C transA transB = true ↔
      ∃ row ∈ sm90GemmRows,
        row.aSpace.matches A.base.space = true ∧
        row.bSpace.matches B.base.space = true ∧
        transA = row.transA ∧
        transB = row.transB ∧
        A.dtype = row.inDType ∧
        B.dtype = row.inDType ∧
        C.dtype = row.outDType := by
  simp [supportSm90, Sm90GemmRow.admits, List.any_eq_true, Bool.and_eq_true, and_assoc]

/-- UNSIGNED. A5.4 (#98). Exact characterization of `supportSm90` on `sr` operands (`A` shared,
`B` fragment): admits `transA = false`, `transB = false` on `fp16→fp32`, `fp16→fp16`, and
`bf16→fp32`. -/
theorem supportSm90_sr_iff {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .shared cA) (hB : B.base.space = .fragment cB)
    (transA transB : Bool) :
    supportSm90 A B C transA transB = true ↔
      transA = false ∧ transB = false ∧
        A.dtype = B.dtype ∧ (A.dtype, C.dtype) ∈ sm90GemmDTypePairs := by
  simp only [supportSm90_iff, sm90GemmRows, List.mem_cons, List.not_mem_nil, or_false,
    exists_eq_or_imp, exists_eq_left, Sm90OperandSpace.matches, hA, hB,
    Bool.false_eq_true, false_and, or_false, false_or, true_and, sm90GemmDTypePairs,
    Prod.mk.injEq]
  constructor
  · rintro (⟨h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3, h4, h5⟩) <;>
      simp [h1, h2, h3, h4, h5]
  · rintro ⟨rfl, rfl, hEq, ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩⟩ <;>
      simp [← hEq, h1, h2]

/-- UNSIGNED. A5.4 (#98). Exact characterization of `supportSm90` on `rr` operands (`A` fragment,
`B` fragment): admits `transA = false`, `transB = false` on `fp16→fp32`, `fp16→fp16`, and
`bf16→fp32`. -/
theorem supportSm90_rr_iff {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .fragment cA) (hB : B.base.space = .fragment cB)
    (transA transB : Bool) :
    supportSm90 A B C transA transB = true ↔
      transA = false ∧ transB = false ∧
        A.dtype = B.dtype ∧ (A.dtype, C.dtype) ∈ sm90GemmDTypePairs := by
  simp only [supportSm90_iff, sm90GemmRows, List.mem_cons, List.not_mem_nil, or_false,
    exists_eq_or_imp, exists_eq_left, Sm90OperandSpace.matches, hA, hB,
    Bool.false_eq_true, false_and, or_false, false_or, true_and, sm90GemmDTypePairs,
    Prod.mk.injEq]
  constructor
  · rintro (⟨h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3, h4, h5⟩) <;>
      simp [h1, h2, h3, h4, h5]
  · rintro ⟨rfl, rfl, hEq, ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩⟩ <;>
      simp [← hEq, h1, h2]

/-- UNSIGNED. A5.4 (#98). Exact characterization of `supportSm90` on `rs` operands (`A` fragment,
`B` shared): admits both `transA = false` and `transA = true` with `transB = false` on
`fp16→fp32`, `fp16→fp16`, and `bf16→fp32`. -/
theorem supportSm90_rs_iff {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .fragment cA) (hB : B.base.space = .shared cB)
    (transA transB : Bool) :
    supportSm90 A B C transA transB = true ↔
      transB = false ∧ A.dtype = B.dtype ∧ (A.dtype, C.dtype) ∈ sm90GemmDTypePairs := by
  simp only [supportSm90_iff, sm90GemmRows, List.mem_cons, List.not_mem_nil, or_false,
    exists_eq_or_imp, exists_eq_left, Sm90OperandSpace.matches, hA, hB,
    Bool.false_eq_true, false_and, or_false, false_or, true_and, sm90GemmDTypePairs,
    Prod.mk.injEq]
  constructor
  · rintro (⟨_, h2, h3, h4, h5⟩ | ⟨_, h2, h3, h4, h5⟩ | ⟨_, h2, h3, h4, h5⟩ |
      ⟨_, h2, h3, h4, h5⟩ | ⟨_, h2, h3, h4, h5⟩ | ⟨_, h2, h3, h4, h5⟩) <;>
      simp [h2, h3, h4, h5]
  · rintro ⟨rfl, hEq, ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩⟩ <;> cases transA <;>
      simp [← hEq, h1, h2]

/-- UNSIGNED. A5.4 (#98). Exact characterization of `supportSm90` on `ss` operands (`A` shared,
`B` shared): admits exactly the 7 `(transA, transB, inDType, outDType)` tuples in
`sm90SsConfigs`. -/
theorem supportSm90_ss_iff {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .shared cA) (hB : B.base.space = .shared cB)
    (transA transB : Bool) :
    supportSm90 A B C transA transB = true ↔
      A.dtype = B.dtype ∧ (transA, transB, A.dtype, C.dtype) ∈ sm90SsConfigs := by
  simp only [supportSm90_iff, sm90GemmRows, List.mem_cons, List.not_mem_nil, or_false,
    exists_eq_or_imp, exists_eq_left, Sm90OperandSpace.matches, hA, hB,
    Bool.false_eq_true, false_and, or_false, false_or, true_and, sm90SsConfigs,
    Prod.mk.injEq]
  constructor
  · rintro (⟨h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3, h4, h5⟩ |
      ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3, h4, h5⟩ |
      ⟨h1, h2, h3, h4, h5⟩) <;>
      simp [h1, h2, h3, h4, h5]
  · rintro ⟨hEq, ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩ |
      ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩ | ⟨h1, h2, h3, h4⟩⟩ <;>
      simp [← hEq, h1, h2, h3, h4]

/-! ## Relationship with `supportConservative` and negative boundaries -/

/-- UNSIGNED. A5.4 (#98). On every batch-tested `ss` configuration (`sm90SsConfigs`),
`supportConservative` implies `supportSm90`. Untested `ss` combinations (such as `fp32→fp32` or
`ss-tt-fp16-fp32`) stay rejected by `supportSm90` because they were not in
`tilelang-gemm-sm90-001`. -/
theorem supportSm90_of_conservative_ss {A B C : Region} {cA cB : Cta} {transA transB : Bool}
    (hA : A.base.space = .shared cA) (hB : B.base.space = .shared cB)
    (hEq : A.dtype = B.dtype) (hCfg : (transA, transB, A.dtype, C.dtype) ∈ sm90SsConfigs) :
    supportConservative A B C transA transB = true ∧ supportSm90 A B C transA transB = true :=
  ⟨(supportConservative_iff A B C transA transB).2 (.inl ⟨cA, cB, hA, hB⟩),
   (supportSm90_ss_iff hA hB transA transB).2 ⟨hEq, hCfg⟩⟩

/-- UNSIGNED. A5.4 (#98). On every batch-tested `rs` configuration with `transA = false` and
`transB = false` (`sm90GemmDTypePairs`), `supportConservative` implies `supportSm90`. -/
theorem supportSm90_of_conservative_rs {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .fragment cA) (hB : B.base.space = .shared cB)
    (hEq : A.dtype = B.dtype) (hDt : (A.dtype, C.dtype) ∈ sm90GemmDTypePairs) :
    supportConservative A B C false false = true ∧ supportSm90 A B C false false = true :=
  ⟨(supportConservative_iff A B C false false).2 (.inr ⟨cA, cB, hA, hB, rfl⟩),
   (supportSm90_rs_iff hA hB false false).2 ⟨rfl, hEq, hDt⟩⟩

/-- UNSIGNED. A5.4 (#98). `supportSm90` admits `sr` (`transA = false`, `transB = false`) on
`sm90GemmDTypePairs`, whereas `supportConservative` rejects every `sr` call. -/
theorem supportSm90_sr_extends_conservative {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .shared cA) (hB : B.base.space = .fragment cB)
    (hEq : A.dtype = B.dtype) (hDt : (A.dtype, C.dtype) ∈ sm90GemmDTypePairs) :
    supportConservative A B C false false = false ∧ supportSm90 A B C false false = true := by
  refine ⟨by simp [supportConservative, sharedSpace, fragmentSpace, hA, hB],
    (supportSm90_sr_iff hA hB false false).2 ⟨rfl, rfl, hEq, hDt⟩⟩

/-- UNSIGNED. A5.4 (#98). `supportSm90` admits `rr` (`transA = false`, `transB = false`) on
`sm90GemmDTypePairs`, whereas `supportConservative` rejects every `rr` call. -/
theorem supportSm90_rr_extends_conservative {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .fragment cA) (hB : B.base.space = .fragment cB)
    (hEq : A.dtype = B.dtype) (hDt : (A.dtype, C.dtype) ∈ sm90GemmDTypePairs) :
    supportConservative A B C false false = false ∧ supportSm90 A B C false false = true := by
  refine ⟨by simp [supportConservative, sharedSpace, fragmentSpace, hA, hB],
    (supportSm90_rr_iff hA hB false false).2 ⟨rfl, rfl, hEq, hDt⟩⟩

/-- UNSIGNED. A5.4 (#98). `supportSm90` admits `rs` with `transA = true` and `transB = false` on
`sm90GemmDTypePairs`, whereas `supportConservative` rejects every `rs` call with
`transA = true`. -/
theorem supportSm90_rs_transA_extends_conservative {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .fragment cA) (hB : B.base.space = .shared cB)
    (hEq : A.dtype = B.dtype) (hDt : (A.dtype, C.dtype) ∈ sm90GemmDTypePairs) :
    supportConservative A B C true false = false ∧ supportSm90 A B C true false = true := by
  refine ⟨by simp [supportConservative, sharedSpace, fragmentSpace, hA, hB],
    (supportSm90_rs_iff hA hB true false).2 ⟨rfl, hEq, hDt⟩⟩

/-- UNSIGNED. A5.4 (#98). `fp32` GEMM inputs were not tested in `tilelang-gemm-sm90-001` and
remain rejected by `supportSm90`. -/
theorem supportSm90_fp32_false (A B C : Region) (transA transB : Bool)
    (h : A.dtype = .fp32 ∨ B.dtype = .fp32) :
    supportSm90 A B C transA transB = false := by
  rcases h with hA | hB
  · simp [supportSm90, sm90GemmRows, Sm90GemmRow.admits, hA]
  · simp [supportSm90, sm90GemmRows, Sm90GemmRow.admits, hB]

/-- UNSIGNED. A5.4 (#98). `sr` with `transA = true` or `transB = true` was not tested in
`tilelang-gemm-sm90-001` and stays rejected by `supportSm90`. -/
theorem supportSm90_sr_trans_false {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .shared cA) (hB : B.base.space = .fragment cB)
    {transA transB : Bool} (h : transA = true ∨ transB = true) :
    supportSm90 A B C transA transB = false := by
  cases hs : supportSm90 A B C transA transB
  · rfl
  · obtain ⟨h1, h2, -, -⟩ := (supportSm90_sr_iff hA hB transA transB).1 hs
    rcases h with rfl | rfl <;> simp_all

/-- UNSIGNED. A5.4 (#98). `rr` with `transA = true` or `transB = true` was not tested in
`tilelang-gemm-sm90-001` and stays rejected by `supportSm90`. -/
theorem supportSm90_rr_trans_false {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .fragment cA) (hB : B.base.space = .fragment cB)
    {transA transB : Bool} (h : transA = true ∨ transB = true) :
    supportSm90 A B C transA transB = false := by
  cases hs : supportSm90 A B C transA transB
  · rfl
  · obtain ⟨h1, h2, -, -⟩ := (supportSm90_rr_iff hA hB transA transB).1 hs
    rcases h with rfl | rfl <;> simp_all

/-- UNSIGNED. A5.4 (#98). `rs` with `transB = true` was not tested in `tilelang-gemm-sm90-001`
and stays rejected by `supportSm90`. -/
theorem supportSm90_rs_transB_false {A B C : Region} {cA cB : Cta}
    (hA : A.base.space = .fragment cA) (hB : B.base.space = .shared cB) (transA : Bool) :
    supportSm90 A B C transA true = false := by
  cases hs : supportSm90 A B C transA true
  · rfl
  · obtain ⟨h, -, -⟩ := (supportSm90_rs_iff hA hB transA true).1 hs
    cases h

/-- UNSIGNED. A5.4 (#98). Operands outside shared and fragment memory are rejected by
`supportSm90`. -/
theorem supportSm90_nonTile_false (A B C : Region) (transA transB : Bool)
    (h : tileSpace A.base.space = false ∨ tileSpace B.base.space = false) :
    supportSm90 A B C transA transB = false := by
  rcases h with hA | hB
  · cases hs : A.base.space <;> rw [hs] at hA <;> simp [tileSpace] at hA
    all_goals simp [supportSm90, sm90GemmRows, Sm90GemmRow.admits, Sm90OperandSpace.matches, hs]
  · cases hs : B.base.space <;> rw [hs] at hB <;> simp [tileSpace] at hB
    all_goals simp [supportSm90, sm90GemmRows, Sm90GemmRow.admits, Sm90OperandSpace.matches, hs]

/-! ## `gemmContract supportSm90` integration -/

/-- UNSIGNED. A5.4 (#98). The GEMM contract instantiated with `supportSm90` has sound footprints. -/
theorem gemmContract_supportSm90_sound (agent : Agent) (A B C : Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool) :
    (gemmContract supportSm90 agent A B C allocA allocB allocC transA transB clearAccum).Sound :=
  gemmContract_sound supportSm90 agent A B C allocA allocB allocC transA transB clearAccum

/-- UNSIGNED. A5.4 (#98). A GEMM under `supportSm90` succeeds exactly when `gemmAdmits supportSm90`
holds. -/
theorem gemmContract_supportSm90_run_isSome (agent : Agent) (A B C : Region)
    (allocA allocB allocC : List Nat) (transA transB clearAccum : Bool) (σ : DistState) :
    ((gemmContract supportSm90 agent A B C allocA allocB allocC transA transB clearAccum).run σ).isSome =
      gemmAdmits supportSm90 agent A B C allocA allocB allocC transA transB :=
  gemmContract_run_isSome supportSm90 agent A B C allocA allocB allocC transA transB clearAccum σ

/-! ## Characterization of `copySupportSm90` -/

/-- UNSIGNED. A5.4 (#98). Exact row-table characterization of `copySupportSm90`: it holds if and
only if both regions are fragments and `(mode, src.dtype, dst.dtype)` matches one of the 4
passing rows in `sm90FragmentCopyRows`. -/
theorem copySupportSm90_iff (mode : FragmentCopyMode) (src dst : Region) :
    copySupportSm90 mode src dst = true ↔
      ∃ row ∈ sm90FragmentCopyRows,
        isFragment src.base.space = true ∧
        isFragment dst.base.space = true ∧
        mode = row.mode ∧
        src.dtype = row.srcDType ∧
        dst.dtype = row.dstDType := by
  simp [copySupportSm90, Sm90FragmentCopyRow.admits, List.any_eq_true, Bool.and_eq_true, and_assoc]

/-- UNSIGNED. A5.4 (#98). Explicit mode/dtype characterization of `copySupportSm90` on fragment
regions: admits `same` (`fp32→fp32`, `fp16→fp16`), `cast` (`fp32→fp16`), and `remapReg`
(`fp16→fp16`), and rejects every other combination including `remapThread`. -/
theorem copySupportSm90_mode_iff {src dst : Region} {c₁ c₂ : Cta}
    (hs : src.base.space = .fragment c₁) (hd : dst.base.space = .fragment c₂)
    (mode : FragmentCopyMode) :
    copySupportSm90 mode src dst = true ↔
      (mode, src.dtype, dst.dtype) ∈
        [ (.same, .fp32, .fp32),
          (.same, .fp16, .fp16),
          (.cast, .fp32, .fp16),
          (.remapReg, .fp16, .fp16) ] := by
  simp only [copySupportSm90_iff, sm90FragmentCopyRows, List.mem_cons, List.not_mem_nil, or_false,
    exists_eq_or_imp, exists_eq_left, isFragment, hs, hd, true_and, Prod.mk.injEq]

/-- UNSIGNED. A5.4 (#98). `copySupportSm90` rejects `remapThread` for every region pair: a
compile-time rejection was observed in the batch (`frag-copy-remap-thread-fp16`:
`compile_rejected`, TileLang layout check, not round-tripping). It is not a finding. -/
theorem copySupportSm90_remapThread_false (src dst : Region) :
    copySupportSm90 .remapThread src dst = false := by
  simp [copySupportSm90, sm90FragmentCopyRows, Sm90FragmentCopyRow.admits]

/-- UNSIGNED. A5.4 (#98). `copySupportSm90` rejects any copy where either operand is not a
fragment. -/
theorem copySupportSm90_nonFragment_false (mode : FragmentCopyMode) (src dst : Region)
    (h : isFragment src.base.space = false ∨ isFragment dst.base.space = false) :
    copySupportSm90 mode src dst = false := by
  rcases h with hs | hd
  · simp [copySupportSm90, sm90FragmentCopyRows, Sm90FragmentCopyRow.admits, hs]
  · simp [copySupportSm90, sm90FragmentCopyRows, Sm90FragmentCopyRow.admits, hd]

/-- UNSIGNED. A5.4 (#98). Untested `bf16` fragment-to-fragment copy combinations remain rejected
by `copySupportSm90`. -/
theorem copySupportSm90_bf16_false (mode : FragmentCopyMode) (src dst : Region)
    (h : src.dtype = .bf16 ∨ dst.dtype = .bf16) :
    copySupportSm90 mode src dst = false := by
  rcases h with hs | hd
  · simp [copySupportSm90, sm90FragmentCopyRows, Sm90FragmentCopyRow.admits, hs]
  · simp [copySupportSm90, sm90FragmentCopyRows, Sm90FragmentCopyRow.admits, hd]

end VeriTile.TileLang.Ops
