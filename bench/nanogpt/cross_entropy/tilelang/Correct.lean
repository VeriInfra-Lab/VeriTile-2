import bench.nanogpt.cross_entropy.Spec
import bench.nanogpt.cross_entropy.tilelang.Kernels
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Parallel
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Real-semantics correctness for nanoGPT cross-entropy forward and backward in
TileLang (#215) against the shared signed specification
`bench/nanogpt/cross_entropy/Spec.lean`, together with the mandatory negative
example proving that counting ignored rows in the mean strictly disagrees with
both `Spec.forward` and `Spec.backward`.

Every kernel operation is bridged directly to the signed VeriTile contracts and
scalar evaluator:
- `T.copy` -> signed A5.2 `Ops.copyContract` (`copyContract_sound`,
  `copyContract_read`, `copyContract_read_store`).
- `T.reduce_max`, `T.reduce_sum`, `T.fill` -> signed A5.5 `Ops.reduceContract`
  and `Ops.fillContract` (`reduceContract_sound`, `reduceContract_read`,
  `fillContract_sound`, `fillContract_read`), invoked through `TileOpCall.run
  reduceLibrary` on the exact `TileOpCall`s extracted from `Kernels.lean`.
- `for c in T.Parallel(V)` -> signed A5.7 `ParallelObligation` and
  `ParallelObligation.parallel_eq_sequential`, with every iteration executing
  the exact quoted loop body statements via `Expr.step`.
- Scalar prelude/epilogue statements -> `Expr.step` on `Expr.Frame`.
- Region-name distinctness -> discharged completely in-kernel via
  `name_str_toString_ne` with zero `#guard`-only premises.

Model boundary: real-number arithmetic with abstract store rounding
(`Expr.storeCell R`); `Consts[0..1]` supplies exact `[1 / Real.log 2, Real.log 2]`.
Per-stage theorems (`rowFwd_*`, `mean_*`, `bwd_*`, `meanCountAll_*`) hold for
every `RoundingModel R`. Composed multi-stage theorems (`full_active_correct`,
`full_allIgnored_correct`, and end-to-end negative controls) hold for any
`RoundingModel R` satisfying `R.round .fp32 = id` (in particular
`RoundingModel.triv`). No claim is made about IEEE-754 rounding or GPU execution. -/
namespace VeriTile.Bench.NanoGPT.CrossEntropy.TileLang
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.NanoGPT.CrossEntropy
noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ### Constants, addresses, regions, and in-kernel region-name disjointness -/

/-- Base-2 logarithm of Euler's constant `e`: `log₂(e) = 1 / ln(2)`. -/
def log2e : ℝ := 1 / Real.log 2

/-- Natural logarithm of `2`: `ln(2)`. -/
def ln2 : ℝ := Real.log 2

/-- Global memory address on rank 0 at region `n` and element offset `off`. -/
def globalAddr (n : Lean.Name) (off : Nat) : Addr := ⟨.global 0, ⟨n.toString⟩, off⟩

/-- CTA-local fragment memory address at region `n` and element offset `off`. -/
def fragAddr (cta : Cta) (n : Lean.Name) (off : Nat) : Addr := ⟨.fragment cta, ⟨n.toString⟩, off⟩

/-- 1D global tensor region on rank 0. -/
def globalVecRegion (n : Lean.Name) (len : Nat) (dt : TileDType := .fp32)
    (i64 : Bool := false) : Expr.Region :=
  { base := globalAddr n 0, axes := [⟨len, 1⟩], dtype := dt, int64 := i64 }

/-- 2D row-major global tensor region on rank 0. -/
def globalMatRegion (n : Lean.Name) (rows cols : Nat) : Expr.Region :=
  { base := globalAddr n 0, axes := [⟨rows, cols⟩, ⟨cols, 1⟩], dtype := .fp32 }

/-- Row slice `n[row, 0:cols]` of a 2D row-major global fp32 tensor on rank 0. -/
def globalRowRegion (n : Lean.Name) (cols row : Nat) : Expr.Region :=
  { base := globalAddr n (row * cols), axes := [⟨cols, 1⟩], dtype := .fp32 }

/-- 1D CTA-local fp32 fragment region. -/
def fragVecRegion (cta : Cta) (n : Lean.Name) (len : Nat) : Expr.Region :=
  { base := fragAddr cta n 0, axes := [⟨len, 1⟩], dtype := .fp32 }

open private Lean.Name.escape Lean.Name.toStringWithSep.maybeEscape from Init.Data.ToString.Name in
/-- In-kernel case split on `Lean.Name.toString` for any simple name `.str .anonymous s`:
either unescaped `s` or escaped with `«...»`. -/
private theorem name_str_toString_cases (s : String) :
    (Lean.Name.str .anonymous s).toString = s ∨
    (Lean.Name.str .anonymous s).toString =
      Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString := by
  unfold Lean.Name.toString Lean.Name.toStringWithToken Lean.Name.toStringWithSep
  simp only [Lean.Name.toStringWithSep.maybeEscape, Lean.Name.escapePart, Lean.Name.escape]
  split
  · split
    · split
      · exact Or.inl rfl
      · split
        · exact Or.inl rfl
        · exact Or.inr rfl
    · exact Or.inr rfl
  · exact Or.inl rfl

/-- In-kernel proof of `(`s1).toString ≠ (`s2).toString` from 4 decidable string inequalities. -/
theorem name_str_toString_ne {s1 s2 : String}
    (h1 : s1 ≠ s2)
    (h2 : s1 ≠ Lean.idBeginEscape.toString ++ s2 ++ Lean.idEndEscape.toString)
    (h3 : Lean.idBeginEscape.toString ++ s1 ++ Lean.idEndEscape.toString ≠ s2)
    (h4 : Lean.idBeginEscape.toString ++ s1 ++ Lean.idEndEscape.toString ≠
          Lean.idBeginEscape.toString ++ s2 ++ Lean.idEndEscape.toString) :
    (Lean.Name.str .anonymous s1).toString ≠ (Lean.Name.str .anonymous s2).toString := by
  rcases name_str_toString_cases s1 with e1 | e1 <;>
  rcases name_str_toString_cases s2 with e2 | e2 <;>
  rw [e1, e2] <;> assumption

macro "discharge_name_ne" : tactic =>
  `(tactic| exact name_str_toString_ne (by decide) (by decide) (by decide) (by decide))

theorem globalAddr_ne_of_name {s1 s2 : String} {o1 o2 : Nat}
    (h : (Lean.Name.str .anonymous s1).toString ≠ (Lean.Name.str .anonymous s2).toString) :
    globalAddr (.str .anonymous s1) o1 ≠ globalAddr (.str .anonymous s2) o2 := by
  intro heq
  exact h (congrArg (fun a => a.region.name) heq)

theorem fragAddr_ne_of_name {cta : Cta} {s1 s2 : String} {o1 o2 : Nat}
    (h : (Lean.Name.str .anonymous s1).toString ≠ (Lean.Name.str .anonymous s2).toString) :
    fragAddr cta (.str .anonymous s1) o1 ≠ fragAddr cta (.str .anonymous s2) o2 := by
  intro heq
  exact h (congrArg (fun a => a.region.name) heq)

theorem globalAddr_ne_fragAddr (cta : Cta) (n1 n2 : Lean.Name) (o1 o2 : Nat) :
    globalAddr n1 o1 ≠ fragAddr cta n2 o2 := by
  intro heq
  have := congrArg Addr.space heq
  cases this

theorem fragAddr_ne_globalAddr (cta : Cta) (n1 n2 : Lean.Name) (o1 o2 : Nat) :
    fragAddr cta n1 o1 ≠ globalAddr n2 o2 :=
  (globalAddr_ne_fragAddr cta n2 n1 o2 o1).symm

theorem globalAddr_ne_of_offset {n : Lean.Name} {o1 o2 : Nat} (h : o1 ≠ o2) :
    globalAddr n o1 ≠ globalAddr n o2 := by
  intro heq
  exact h (congrArg Addr.offset heq)

theorem fragAddr_ne_of_offset {cta : Cta} {n : Lean.Name} {o1 o2 : Nat} (h : o1 ≠ o2) :
    fragAddr cta n o1 ≠ fragAddr cta n o2 := by
  intro heq
  exact h (congrArg Addr.offset heq)

theorem fragAddr_ne_of_cta {c1 c2 : Cta} {n1 n2 : Lean.Name} {o1 o2 : Nat} (h : c1 ≠ c2) :
    fragAddr c1 n1 o1 ≠ fragAddr c2 n2 o2 := by
  intro heq
  have := congrArg Addr.space heq
  simp [fragAddr] at this
  exact h this

/-! ### Input state predicates -/

/-- `Consts[0..1]` holds exact `[1 / Real.log 2, Real.log 2]`. -/
def ConstsMatches (s : DistState) : Prop :=
  s.cell (globalAddr `Consts 0) = .of .fp32 (some log2e) ∧
  s.cell (globalAddr `Consts 1) = .of .fp32 (some ln2)

/-- `Logits[i, c]` holds `logits i c` in row-major global fp32 layout. -/
def LogitsMatches (s : DistState) {N V : Nat} (logits : Logits N V) : Prop :=
  ∀ (i : Fin N) (c : Fin V),
    s.cell (globalAddr `Logits (i.val * V + c.val)) = .of .fp32 (some (logits i c))

/-- `Targets[i]` holds `targets i` in global int64 layout. -/
def TargetsMatches (s : DistState) {N : Nat} (targets : Targets N) : Prop :=
  ∀ i : Fin N, s.cell (globalAddr `Targets i.val) = .of .int (targets i)

/-! ### Mathematical and scalar-representation helpers -/

private theorem ofSci_0_0 : (OfScientific.ofScientific 0 Bool.true 1 : ℝ) = 0 := by norm_num
private theorem ofSci_1_0 : (OfScientific.ofScientific 10 Bool.true 1 : ℝ) = 1 := by norm_num

private theorem exp2_mul_log2e (u : ℝ) : Real.exp (u * log2e * Real.log 2) = Real.exp u := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  unfold log2e
  congr 1
  field_simp [hlog]

private theorem log2_mul_ln2 (u : ℝ) : (Real.log u / Real.log 2) * ln2 = Real.log u := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  unfold ln2
  field_simp [hlog]

private theorem exp_sub_logSumExp {V : Nat} (hV : 0 < V) (x : Row V) (c : Fin V) :
    Real.exp (x c - logSumExp x) = softmax x c := by
  unfold logSumExp softmax
  rw [Real.exp_sub, Real.exp_log (sumExp_pos hV x)]

private theorem int64_toInt_ofInt (y : Int) (hlo : -(2 ^ 63 : Int) ≤ y) (hhi : y < 2 ^ 63) :
    (Int64.ofInt y).toInt = y := by
  rw [Int64.toInt_ofInt, Int.bmod_def]
  have hsize : (Int64.size : Int) = 2 ^ 64 := rfl
  rw [hsize]
  have hmod : y % (2 ^ 64 : Int) = if y < 0 then y + 2 ^ 64 else y := by
    by_cases hy : y < 0
    · rw [if_pos hy]
      have h1 : 0 ≤ y + 2 ^ 64 := by omega
      have h2 : y + 2 ^ 64 < 2 ^ 64 := by omega
      have h3 : (y + 2 ^ 64) % (2 ^ 64 : Int) = y + 2 ^ 64 := Int.emod_eq_of_lt h1 h2
      rw [Int.add_emod_right] at h3
      exact h3
    · rw [if_neg hy]
      exact Int.emod_eq_of_lt (by omega) (by omega)
  rw [hmod]
  split_ifs <;> omega

private theorem target_in_int64 {N V : Nat} {targets : Targets N} (hV : V < 2 ^ 31)
    (hvalid : TargetsValid V ignoreIndex targets) (i : Fin N) :
    -(2 ^ 63 : Int) ≤ targets i ∧ targets i < 2 ^ 63 := by
  by_cases hact : targets i = ignoreIndex
  · rw [hact, ignoreIndex]; decide
  · have hr := hvalid i hact
    omega

private theorem sum_indicator_target {V : Nat} (x : Row V) (k : Fin V) :
    (∑ c : Fin V, if (c.val : Int) = (k.val : Int) then x c else 0) = x k := by
  rw [Finset.sum_eq_single k]
  · simp
  · intro c _ hck
    have hval : (c.val : Int) ≠ (k.val : Int) := by
      intro heq
      exact hck (Fin.ext (Int.ofNat.inj heq))
    simp [hval]
  · intro hk; exact absurd (Finset.mem_univ k) hk

private theorem sum_active_indicator {N : Nat} (ignore : Int) (targets : Targets N) :
    (∑ i : Fin N, if targets i ≠ ignore then (1 : ℝ) else 0) =
      (activeCount ignore targets : ℝ) := by
  unfold activeCount
  rw [Finset.sum_boole]

private theorem storeCell_fp32_of_round_id (R : RoundingModel)
    (hR : ∀ x, R.round .fp32 x = x) (x : ℝ) :
    Expr.storeCell R (.global 0) .fp32 .fp32 (some x) = .of .fp32 (some x) := by
  change MemCell.of .fp32 (some (R.round .fp32 x)) = MemCell.of .fp32 (some x)
  rw [hR x]

/-! ### Signed A5.2 (`copyContract`) and A5.5 (`reduceContract` / `fillContract`) bridge lemmas -/

/-- `globalRowRegion n cols row` is the exact `Expr.Region.select` of `Logits[row, 0:cols]`. -/
theorem globalMatRegion_select_row (n : Lean.Name) {rows cols row : Nat} (hrow : row < rows) :
    (globalMatRegion n rows cols).select
      [.point (row : Int), .range (some 0) (some (cols : Int))] =
      .ok (globalRowRegion n cols row) := by
  unfold Expr.Region.select globalMatRegion globalRowRegion
  have h0 : (0 : Int) ≤ (row : Int) := Int.natCast_nonneg row
  have hlt : (row : Int) < (rows : Int) := Int.ofNat_lt.mpr hrow
  have hc0 : (0 : Int) ≤ (cols : Int) := Int.natCast_nonneg cols
  simp [h0, hlt, hc0, Int.toNat_natCast, globalAddr]
  rfl

private theorem region_select_1d (base : Addr) (len idx : Nat) (dt : TileDType) (i64 : Bool)
    (hidx : idx < len) :
    Expr.Region.select { base := base, axes := [⟨len, 1⟩], dtype := dt, int64 := i64 }
      [.point (idx : Int)] =
      .ok { base := { base with offset := base.offset + idx }, axes := [], dtype := dt, int64 := i64 } := by
  unfold Expr.Region.select
  have h0 : (0 : Int) ≤ (idx : Int) := Int.natCast_nonneg idx
  have hlt : (idx : Int) < (len : Int) := Int.ofNat_lt.mpr hidx
  simp [h0, hlt, Int.toNat_natCast]
  rfl

private theorem region_select_1d_addr (r : Expr.Region) (len idx : Nat)
    (hax : r.axes = [⟨len, 1⟩]) (hidx : idx < len) :
    r.select [.point (idx : Int)] =
      .ok { r with base := { r.base with offset := r.base.offset + idx }, axes := [] } := by
  cases r with
  | mk base axes dt i64 =>
    dsimp only at hax
    subst hax
    exact region_select_1d base len idx dt i64 hidx

private theorem nodup_copyIndices_1d (r : Expr.Region) (len : Nat) (hax : r.axes = [⟨len, 1⟩]) :
    ((copyIndices r).map (fun j => r.addrAt (Expr.expand r.extents j))).Nodup := by
  have hext : r.extents = [len] := by simp [Expr.Region.extents, hax]
  unfold copyIndices
  rw [hext]
  by_cases h1 : len = 1
  · subst h1
    simp [Expr.squeeze, Expr.indices]
  · have hsq : Expr.squeeze [len] = [len] := by simp [Expr.squeeze, h1]
    rw [hsq]
    have hind : Expr.indices [len] = (List.range len).map fun j => [j] := by
      have hgen : ∀ l : List Nat, (l.flatMap fun i => [[i]]) = l.map fun j => [j] := by
        intro l; induction l with
        | nil => rfl
        | cons a t ih => simp [ih]
      simpa [Expr.indices] using hgen (List.range len)
    rw [hind, List.map_map]
    refine List.Nodup.map ?_ List.nodup_range
    intro a b hab
    dsimp only [Function.comp] at hab
    have hstep : ∀ x : Nat, (r.addrAt (Expr.expand [len] [x])).offset = r.base.offset + x := by
      intro x
      simp [Expr.expand, h1, Expr.Region.addrAt, Expr.offsetOf, hax]
    have hoff := congrArg Addr.offset hab
    rw [hstep a, hstep b] at hoff
    omega

private theorem addrs_space_of_mem {r : Expr.Region} {p : Addr} (hp : p ∈ r.addrs) :
    p.space = r.base.space := by
  unfold Expr.Region.addrs at hp
  obtain ⟨idx, _, rfl⟩ := List.mem_map.1 hp
  rfl

private theorem copyAdmits_1d_disjoint_space {cta : Cta} (hRank : cta.rank = 0)
    (src dst : Expr.Region) (len : Nat)
    (hsrc_ax : src.axes = [⟨len, 1⟩]) (hdst_ax : dst.axes = [⟨len, 1⟩])
    (hsrc_dt : src.dtype = .fp32) (hdst_dt : dst.dtype = .fp32)
    (hsrc_i64 : src.int64 = false) (hdst_i64 : dst.int64 = false)
    (hsp : (src.base.space = .global 0 ∧ dst.base.space = .fragment cta) ∨
           (src.base.space = .fragment cta ∧ dst.base.space = .global 0)) :
    copyAdmits (.cta cta) src dst = true := by
  unfold copyAdmits
  have hcs : copySpace cta src.base.space = true ∧ copySpace cta dst.base.space = true := by
    rcases hsp with ⟨hs, hd⟩ | ⟨hs, hd⟩ <;> simp [hs, hd, copySpace, hRank]
  have hdt : copyDTypes src dst = true := by
    simp [copyDTypes, hsrc_dt, hdst_dt, hsrc_i64, hdst_i64]
  have hext : (src.extents == dst.extents) = true := by
    simp [Expr.Region.extents, hsrc_ax, hdst_ax]
  have hfr : !(isFragment src.base.space && isFragment dst.base.space) = true := by
    rcases hsp with ⟨hs, hd⟩ | ⟨hs, hd⟩ <;> simp [hs, hd, isFragment]
  have hdis : src.addrs.all (fun p => !dst.addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    cases hcont : dst.addrs.contains p with
    | false => rfl
    | true =>
      exfalso
      have hq : p ∈ dst.addrs := List.contains_iff_mem.1 hcont
      have hs1 := addrs_space_of_mem hp
      have hs2 := addrs_space_of_mem hq
      have hne : src.base.space ≠ dst.base.space := by
        rcases hsp with ⟨hs, hd⟩ | ⟨hs, hd⟩ <;> rw [hs, hd] <;> simp
      exact hne (hs1.symm.trans hs2)
  have hnd := decide_eq_true (nodup_copyIndices_1d dst len hdst_ax)
  rw [hdt, hext, hdis, hnd]
  rcases hsp with ⟨hs, hd⟩ | ⟨hs, hd⟩ <;>
    simp [Agent.cta?, hs, hd, copySpace, hRank, isFragment]

/-- Signed A5.2 `copyContract` from global row/vector to CTA fragment succeeds and copies
every fp32 cell unchanged, preserving all cells outside the destination fragment. -/
theorem copy_global_to_frag_spec (R : RoundingModel) (cta : Cta) (hRank : cta.rank = 0)
    (src dst : Expr.Region) (len : Nat)
    (hsrc_ax : src.axes = [⟨len, 1⟩]) (hdst_ax : dst.axes = [⟨len, 1⟩])
    (hsrc_dt : src.dtype = .fp32) (hdst_dt : dst.dtype = .fp32)
    (hsrc_i64 : src.int64 = false) (hdst_i64 : dst.int64 = false)
    (hsrc_sp : src.base.space = .global 0) (hdst_sp : dst.base.space = .fragment cta)
    (σ : DistState) :
    ∃ σ', (copyContract R (.cta cta) src dst).run σ = some σ' ∧
      (∀ j < len,
        (σ.cell { src.base with offset := src.base.offset + j }).1 = .fp32 →
        σ'.cell { dst.base with offset := dst.base.offset + j } =
          σ.cell { src.base with offset := src.base.offset + j }) ∧
      (∀ p, p ∉ dst.cells → σ'.cell p = σ.cell p) := by
  have hadm := copyAdmits_1d_disjoint_space hRank src dst len hsrc_ax hdst_ax hsrc_dt hdst_dt
    hsrc_i64 hdst_i64 (Or.inl ⟨hsrc_sp, hdst_sp⟩)
  have hisSome : ((copyContract R (.cta cta) src dst).run σ).isSome = true := by
    rw [copyContract_run_isSome]; exact hadm
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1 hisSome
  refine ⟨σ', hrun, ?_, ?_⟩
  · intro j hj hcell
    have hs := region_select_1d_addr src len j hsrc_ax hj
    have hd := region_select_1d_addr dst len j hdst_ax hj
    exact copyContract_read R (.cta cta) (hsrc_dt.trans hdst_dt.symm)
      (Or.inl (by simp [hdst_sp, isFragment])) hrun (idx := [j]) hs hd (by simpa [hsrc_dt] using hcell)
  · intro p hp
    exact (copyContract_sound R (.cta cta) src dst).frame hrun fun hw =>
      hp (copyContract_writes_subset R (.cta cta) src dst σ hw)

/-- Signed A5.2 `copyContract` from CTA fragment to global row succeeds and stores each
cell via `R.round .fp32`, preserving all cells outside the global destination slice. -/
theorem copy_frag_to_global_spec (R : RoundingModel) (cta : Cta) (hRank : cta.rank = 0)
    (src dst : Expr.Region) (len : Nat)
    (hsrc_ax : src.axes = [⟨len, 1⟩]) (hdst_ax : dst.axes = [⟨len, 1⟩])
    (hsrc_dt : src.dtype = .fp32) (hdst_dt : dst.dtype = .fp32)
    (hsrc_i64 : src.int64 = false) (hdst_i64 : dst.int64 = false)
    (hsrc_sp : src.base.space = .fragment cta) (hdst_sp : dst.base.space = .global 0)
    (σ : DistState) :
    ∃ σ', (copyContract R (.cta cta) src dst).run σ = some σ' ∧
      (∀ j < len, ∀ (v : ℝ),
        σ.cell { src.base with offset := src.base.offset + j } = .of .fp32 (some v) →
        σ'.cell { dst.base with offset := dst.base.offset + j } =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some v)) ∧
      (∀ p, p ∉ dst.cells → σ'.cell p = σ.cell p) := by
  have hadm := copyAdmits_1d_disjoint_space hRank src dst len hsrc_ax hdst_ax hsrc_dt hdst_dt
    hsrc_i64 hdst_i64 (Or.inr ⟨hsrc_sp, hdst_sp⟩)
  have hisSome : ((copyContract R (.cta cta) src dst).run σ).isSome = true := by
    rw [copyContract_run_isSome]; exact hadm
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1 hisSome
  refine ⟨σ', hrun, ?_, ?_⟩
  · intro j hj v hcell
    have hs := region_select_1d_addr src len j hsrc_ax hj
    have hd := region_select_1d_addr dst len j hdst_ax hj
    have hr := copyContract_read_store R (.cta cta) (sf := .fp32) (df := .fp32)
      (by simp [hsrc_dt, floatDType?]) (by simp [hdst_dt, floatDType?])
      (by simp [hdst_sp, isFragment]) hrun (idx := [j]) hs hd
    dsimp only at hr
    rw [hcell] at hr
    simpa [floatCell, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot,
      FloatDType.ofWithBot, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
      FloatDType.ofReal] using hr
  · intro p hp
    exact (copyContract_sound R (.cta cta) src dst).frame hrun fun hw =>
      hp (copyContract_writes_subset R (.cta cta) src dst σ hw)

/-- Membership characterization for 1D region cells (`axes = [⟨len, 1⟩]`). -/
theorem mem_cells_1d_iff (r : Expr.Region) (len : Nat) (hax : r.axes = [⟨len, 1⟩]) (p : Addr) :
    p ∈ r.cells ↔ ∃ j < len, p = { r.base with offset := r.base.offset + j } := by
  constructor
  · rintro ⟨idx, d, hsel, rfl⟩
    cases idx with
    | nil =>
      simp [Expr.Region.select, hax, Bind.bind, Except.bind] at hsel
    | cons j rest =>
      cases rest with
      | cons _ _ =>
        simp [Expr.Region.select, hax, Bind.bind, Except.bind] at hsel
      | nil =>
        cases r with
        | mk base axes dt i64 =>
          dsimp only at hax; subst hax
          simp only [List.map_cons, List.map_nil, Int.ofNat_eq_natCast] at hsel
          by_cases hlt : j < len
          · have hsel' := region_select_1d base len j dt i64 hlt
            rw [hsel'] at hsel
            cases hsel
            exact ⟨j, hlt, rfl⟩
          · exfalso
            unfold Expr.Region.select at hsel
            have h0 : (0 : Int) ≤ (j : Int) := Int.natCast_nonneg j
            have hnot : ¬((j : Int) < (len : Int)) := by omega
            simp [h0, hnot, Bind.bind, Except.bind, Pure.pure, Except.pure] at hsel
  · rintro ⟨j, hj, rfl⟩
    exact ⟨[j], _, region_select_1d_addr r len j hax hj, rfl⟩

private theorem foldl_lift₂_add (init : ℝ) (l : List ℝ) :
    (l.map fun x => ((x : ℝ) : WithBot ℝ)).foldl
      (fun acc y => lift₂ (· + ·) acc (y.map id)) (some init) =
    some (init + l.sum) := by
  induction l generalizing init with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.foldl_cons, List.sum_cons]
    have hstep : lift₂ (· + ·) (some init) (((a : ℝ) : WithBot ℝ).map id) = some (init + a) := rfl
    rw [hstep, ih (init + a)]
    congr 1
    ring

private theorem list_sum_range_eq_fin {m : Nat} (f : Nat → ℝ) :
    ((List.range m).map f).sum = ∑ j : Fin m, f j.val := by
  induction m with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.map_append, List.map_singleton, List.sum_append, List.sum_singleton,
      ih, Fin.sum_univ_castSucc]
    rfl

private theorem range_succ_cons (k : Nat) :
    List.range (k + 1) = 0 :: (List.range k).map (· + 1) :=
  List.range_succ_eq_map

private theorem reduceFold_sum_range {m : Nat} (hm : 0 < m) (f : Nat → ℝ) :
    ReduceKind.sum.fold ((List.range m).map fun j => ((f j : ℝ) : WithBot ℝ)) =
      some (∑ j : Fin m, f j.val) := by
  cases m with
  | zero => omega
  | succ k =>
    rw [range_succ_cons, List.map_cons, ReduceKind.fold]
    have hmap : ((List.range k).map (· + 1)).map (fun j => ((f j : ℝ) : WithBot ℝ)) =
        ((List.range k).map (fun j => f (j + 1))).map (fun x : ℝ => ((x : ℝ) : WithBot ℝ)) := by
      simp [List.map_map]
    have hid : (((f 0 : ℝ) : WithBot ℝ).map ReduceKind.sum.pre) = some (f 0) := rfl
    rw [hmap, hid]
    change (((List.range k).map fun j => f (j + 1)).map fun x : ℝ => ((x : ℝ) : WithBot ℝ)).foldl
      (fun acc y => lift₂ (· + ·) acc (y.map id)) (some (f 0)) = _
    rw [foldl_lift₂_add]
    congr 1
    rw [← list_sum_range_eq_fin (m := k + 1) f, range_succ_cons, List.map_cons, List.sum_cons,
      List.map_map]
    rfl

private theorem foldl_lift₂_max_isSome (init : ℝ) (l : List ℝ) :
    ∃ m : ℝ, (l.map fun x => ((x : ℝ) : WithBot ℝ)).foldl
      (fun acc y => lift₂ Max.max acc (y.map id)) (some init) = some m := by
  induction l generalizing init with
  | nil => exact ⟨init, rfl⟩
  | cons a t ih =>
    simp only [List.map_cons, List.foldl_cons]
    have hstep : lift₂ Max.max (some init) (((a : ℝ) : WithBot ℝ).map id) =
        some (max init a) := rfl
    rw [hstep]
    exact ih (max init a)

private theorem reduceFold_max_range_isSome {m : Nat} (hm : 0 < m) (f : Nat → ℝ) :
    ∃ mval : ℝ, ReduceKind.max.fold ((List.range m).map fun j => ((f j : ℝ) : WithBot ℝ)) =
      some mval := by
  cases m with
  | zero => omega
  | succ k =>
    rw [range_succ_cons, List.map_cons, ReduceKind.fold]
    have hmap : ((List.range k).map (· + 1)).map (fun j => ((f j : ℝ) : WithBot ℝ)) =
        ((List.range k).map (fun j => f (j + 1))).map (fun x : ℝ => ((x : ℝ) : WithBot ℝ)) := by
      simp [List.map_map]
    have hid : (((f 0 : ℝ) : WithBot ℝ).map ReduceKind.max.pre) = some (f 0) := rfl
    rw [hmap, hid]
    exact foldl_lift₂_max_isSome (f 0) ((List.range k).map fun j => f (j + 1))

/-- Signed A5.5 `ReduceOk` for a 1D fragment reduction `[len] -> [1]` along `dim = 0`. -/
theorem reduceOk_frag_1d (cta : Cta) (srcName dstName : Lean.Name) {len : Nat} (hlen : 0 < len) :
    ReduceOk (.cta cta) (fragVecRegion cta srcName len) (fragVecRegion cta dstName 1) 0 := by
  unfold ReduceOk
  refine ⟨Nat.zero_lt_one, Or.inr rfl, hlen, rfl, rfl, rfl, rfl, ?_, ?_, ?_⟩
  · rw [ViewName.visible_iff_accessible]; exact rfl
  · rw [ViewName.visible_iff_accessible]; exact rfl
  · simp [fragVecRegion, Expr.Region.extents, Expr.indices]

/-- Signed A5.5 `FillOk` for filling a 1D fragment with `floatCell .fp32 (some 1)`. -/
theorem fillOk_frag_1d (cta : Cta) (dstName : Lean.Name) (len : Nat) :
    FillOk (.cta cta) (fragVecRegion cta dstName len) (floatCell .fp32 (some 1)) := by
  refine ⟨rfl, rfl, ?_⟩
  rw [ViewName.visible_iff_accessible]; exact rfl

open private regionOperand dimOperand boolOperand from VeriTile.TileLang.Ops.Reduce in
/-- Signed A5.5 `reduceContract .sum` on a 1D fragment `[len] -> [1]` via `TileOpCall.run
reduceLibrary` succeeds, writes `∑ j : Fin len, f j` to `dst[0]`, and preserves every cell
outside `dst[0]`. -/
theorem reduceSum_frag_spec (cta : Cta) (srcName dstName : Lean.Name)
    {len : Nat} (hlen : 0 < len) (names : List (Lean.Name × Expr.Scalar))
    (hsrc : names.lookup srcName = some (.region (fragVecRegion cta srcName len)))
    (hdst : names.lookup dstName = some (.region (fragVecRegion cta dstName 1)))
    (σ : DistState) (f : Nat → ℝ)
    (hvals : ∀ j < len, σ.cell (fragAddr cta srcName j) = .of .fp32 (some (f j))) :
    let call : TileOpCall :=
      ⟨`T.reduce_sum, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
        (`dim, some (.integer 0)), (`clear, none)]⟩
    ∃ σ', call.run reduceLibrary (.cta cta) names σ = some σ' ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some (∑ j : Fin len, f j.val)) ∧
      (∀ p, p ≠ fragAddr cta dstName 0 → σ'.cell p = σ.cell p) := by
  intro call
  have hbuild : reduceBuilder .sum (.cta cta) names call =
      .ok (reduceContract .sum (.cta cta) (fragVecRegion cta srcName len)
        (fragVecRegion cta dstName 1) 0 true) := by
    have hb1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hb2 : call.operand? `out = some (.ident dstName) := rfl
    have hb3 : call.operand? `dim = some (.integer 0) := rfl
    have hb4 : call.operand? `clear = none := rfl
    unfold reduceBuilder
    rw [hb1, hb2, hb3, hb4]
    simp only [regionOperand, dimOperand, boolOperand, hsrc, hdst, fragVecRegion,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    with_unfolding_all rfl
  have hrun_eq := TileOpCall.run_of_build (lib := reduceLibrary) (c := call) rfl hbuild σ
  have hok := reduceOk_frag_1d cta srcName dstName hlen
  have hcon := (reduceContract .sum (.cta cta) (fragVecRegion cta srcName len)
    (fragVecRegion cta dstName 1) 0 true).run_eq_some_of_pre (σ := σ) hok
  refine ⟨_, hrun_eq.trans hcon, ?_, ?_⟩
  · have hmem : ([0] : List Nat) ∈ Expr.indices (fragVecRegion cta dstName 1).extents := by
      simp [fragVecRegion, Expr.Region.extents, Expr.indices]
    have hread := reduceContract_read .sum (.cta cta) hcon hmem
    have hpt : (fragVecRegion cta dstName 1).pointAddr [0] = fragAddr cta dstName 0 := by
      simp [Expr.Region.pointAddr, fragVecRegion, fragAddr]
    rw [hpt] at hread
    rw [hread]
    unfold reduceValue reduceInputs
    have hmap : ((List.range len).map fun j =>
        readFloat .fp32 (σ.cell ((fragVecRegion cta srcName len).pointAddr
          (reduceSrcIdx (fragVecRegion cta srcName len) (fragVecRegion cta dstName 1) 0 [0] j)))) =
        (List.range len).map fun j => ((f j : ℝ) : WithBot ℝ) := by
      refine List.map_congr_left fun j hj => ?_
      have hj' : j < len := List.mem_range.1 hj
      have hsrcpt : (fragVecRegion cta srcName len).pointAddr
          (reduceSrcIdx (fragVecRegion cta srcName len) (fragVecRegion cta dstName 1) 0 [0] j) =
          fragAddr cta srcName j := by
        simp [reduceSrcIdx, Expr.Region.pointAddr, fragVecRegion, fragAddr]
      rw [hsrcpt, hvals j hj']
      rfl
    have hext : (fragVecRegion cta srcName len).extents.getD 0 0 = len := rfl
    simp only [fragVecRegion, floatDType?, Option.getD_some]
    change floatCell FloatDType.fp32 (ReduceKind.sum.fold
      ((List.range len).map fun j => readFloat .fp32 (σ.cell ((fragVecRegion cta srcName len).pointAddr
        (reduceSrcIdx (fragVecRegion cta srcName len) (fragVecRegion cta dstName 1) 0 [0] j))))) = _
    rw [hmap, reduceFold_sum_range hlen f]
    rfl
  · intro p hp
    refine (reduceContract_sound .sum (.cta cta) (fragVecRegion cta srcName len)
      (fragVecRegion cta dstName 1) 0 true).frame hcon ?_
    rintro ⟨o, ho, rfl⟩
    simp [fragVecRegion, Expr.Region.extents, Expr.indices] at ho
    subst ho
    exact hp (by simp [Expr.Region.pointAddr, fragVecRegion, fragAddr])

open private regionOperand dimOperand boolOperand from VeriTile.TileLang.Ops.Reduce in
/-- Signed A5.5 `reduceContract .max` on a 1D fragment `[len] -> [1]` via `TileOpCall.run
reduceLibrary` succeeds, writes a finite real `m` to `dst[0]`, and preserves every cell
outside `dst[0]`. -/
theorem reduceMax_frag_spec (cta : Cta) (srcName dstName : Lean.Name)
    {len : Nat} (hlen : 0 < len) (names : List (Lean.Name × Expr.Scalar))
    (hsrc : names.lookup srcName = some (.region (fragVecRegion cta srcName len)))
    (hdst : names.lookup dstName = some (.region (fragVecRegion cta dstName 1)))
    (σ : DistState) (f : Nat → ℝ)
    (hvals : ∀ j < len, σ.cell (fragAddr cta srcName j) = .of .fp32 (some (f j))) :
    let call : TileOpCall :=
      ⟨`T.reduce_max, [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
        (`dim, some (.integer 0)), (`clear, none)]⟩
    ∃ σ', ∃ m : ℝ, call.run reduceLibrary (.cta cta) names σ = some σ' ∧
      σ'.cell (fragAddr cta dstName 0) = .of .fp32 (some m) ∧
      (∀ p, p ≠ fragAddr cta dstName 0 → σ'.cell p = σ.cell p) := by
  intro call
  have hbuild : reduceBuilder .max (.cta cta) names call =
      .ok (reduceContract .max (.cta cta) (fragVecRegion cta srcName len)
        (fragVecRegion cta dstName 1) 0 true) := by
    have hb1 : call.operand? `buffer = some (.ident srcName) := rfl
    have hb2 : call.operand? `out = some (.ident dstName) := rfl
    have hb3 : call.operand? `dim = some (.integer 0) := rfl
    have hb4 : call.operand? `clear = none := rfl
    unfold reduceBuilder
    rw [hb1, hb2, hb3, hb4]
    simp only [regionOperand, dimOperand, boolOperand, hsrc, hdst, fragVecRegion,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    with_unfolding_all rfl
  have hrun_eq := TileOpCall.run_of_build (lib := reduceLibrary) (c := call) rfl hbuild σ
  have hok := reduceOk_frag_1d cta srcName dstName hlen
  have hcon := (reduceContract .max (.cta cta) (fragVecRegion cta srcName len)
    (fragVecRegion cta dstName 1) 0 true).run_eq_some_of_pre (σ := σ) hok
  obtain ⟨m, hm⟩ := reduceFold_max_range_isSome hlen f
  refine ⟨_, m, hrun_eq.trans hcon, ?_, ?_⟩
  · have hmem : ([0] : List Nat) ∈ Expr.indices (fragVecRegion cta dstName 1).extents := by
      simp [fragVecRegion, Expr.Region.extents, Expr.indices]
    have hread := reduceContract_read .max (.cta cta) hcon hmem
    have hpt : (fragVecRegion cta dstName 1).pointAddr [0] = fragAddr cta dstName 0 := by
      simp [Expr.Region.pointAddr, fragVecRegion, fragAddr]
    rw [hpt] at hread
    rw [hread]
    unfold reduceValue reduceInputs
    have hmap : ((List.range len).map fun j =>
        readFloat .fp32 (σ.cell ((fragVecRegion cta srcName len).pointAddr
          (reduceSrcIdx (fragVecRegion cta srcName len) (fragVecRegion cta dstName 1) 0 [0] j)))) =
        (List.range len).map fun j => ((f j : ℝ) : WithBot ℝ) := by
      refine List.map_congr_left fun j hj => ?_
      have hj' : j < len := List.mem_range.1 hj
      have hsrcpt : (fragVecRegion cta srcName len).pointAddr
          (reduceSrcIdx (fragVecRegion cta srcName len) (fragVecRegion cta dstName 1) 0 [0] j) =
          fragAddr cta srcName j := by
        simp [reduceSrcIdx, Expr.Region.pointAddr, fragVecRegion, fragAddr]
      rw [hsrcpt, hvals j hj']
      rfl
    have hext : (fragVecRegion cta srcName len).extents.getD 0 0 = len := rfl
    simp only [fragVecRegion, floatDType?, Option.getD_some]
    change floatCell FloatDType.fp32 (ReduceKind.max.fold
      ((List.range len).map fun j => readFloat .fp32 (σ.cell ((fragVecRegion cta srcName len).pointAddr
        (reduceSrcIdx (fragVecRegion cta srcName len) (fragVecRegion cta dstName 1) 0 [0] j))))) = _
    rw [hmap, hm]
    rfl
  · intro p hp
    refine (reduceContract_sound .max (.cta cta) (fragVecRegion cta srcName len)
      (fragVecRegion cta dstName 1) 0 true).frame hcon ?_
    rintro ⟨o, ho, rfl⟩
    simp [fragVecRegion, Expr.Region.extents, Expr.indices] at ho
    subst ho
    exact hp (by simp [Expr.Region.pointAddr, fragVecRegion, fragAddr])

open private regionOperand fillValue floatFillMax from VeriTile.TileLang.Ops.Reduce in
/-- Signed A5.5 `fillContract` for `T.fill(ones_f, 1)` via `TileOpCall.run reduceLibrary`
succeeds, writes `1` into every cell `ones_f[0..len-1]`, and preserves all other cells. -/
theorem fillOne_frag_spec (cta : Cta) (dstName : Lean.Name) (len : Nat)
    (names : List (Lean.Name × Expr.Scalar))
    (hdst : names.lookup dstName = some (.region (fragVecRegion cta dstName len)))
    (σ : DistState) :
    let call : TileOpCall :=
      ⟨`T.fill, [(`buffer, some (.ident dstName)), (`value, some (.integer 1))]⟩
    ∃ σ', call.run reduceLibrary (.cta cta) names σ = some σ' ∧
      (∀ j < len, σ'.cell (fragAddr cta dstName j) = .of .fp32 (some 1)) ∧
      (∀ p, p ∉ (fragVecRegion cta dstName len).cells → σ'.cell p = σ.cell p) := by
  intro call
  have hbuild : fillBuilder (.cta cta) names call =
      .ok (fillContract (.cta cta) (fragVecRegion cta dstName len) (floatCell .fp32 (some 1))) := by
    have hb1 : call.operand? `buffer = some (.ident dstName) := rfl
    have hb2 : call.operand? `value = some (.integer 1) := rfl
    unfold fillBuilder
    rw [hb1, hb2]
    simp only [regionOperand, fillValue, floatFillMax, hdst, fragVecRegion,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    change Except.ok (fillContract (.cta cta) (fragVecRegion cta dstName len)
      (floatCell .fp32 (some ((1 : Int) : ℝ)))) = _
    simp only [Int.cast_one]
    rfl
  have hrun_eq := TileOpCall.run_of_build (lib := reduceLibrary) (c := call) rfl hbuild σ
  have hok := fillOk_frag_1d cta dstName len
  have hcon := (fillContract (.cta cta) (fragVecRegion cta dstName len)
    (floatCell .fp32 (some 1))).run_eq_some_of_pre (σ := σ) hok
  refine ⟨_, hrun_eq.trans hcon, ?_, ?_⟩
  · intro j hj
    have hmem : fragAddr cta dstName j ∈ (fragVecRegion cta dstName len).cells := by
      rw [mem_cells_1d_iff _ len rfl]
      exact ⟨j, hj, by simp [fragVecRegion, fragAddr]⟩
    simpa [floatCell, MemCell.of, FloatDType.ofWithBot] using fillContract_read (.cta cta) hcon hmem
  · intro p hp
    exact (fillContract_sound (.cta cta) (fragVecRegion cta dstName len) _).frame hcon hp

/-! ### Generic `Expr.step` helper lemmas -/

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_1d_fp32 (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (base : Addr) (len idx : Nat) (v : ℝ)
    (hidx : idx < len) (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup name = some (.region { base := base, axes := [⟨len, 1⟩], dtype := .fp32 }))
    (hcoord : Expr.eval f idxVal = .ok (.integer idx))
    (hcell : f.memory.cell { base with offset := base.offset + idx } = .of .fp32 (some v)) :
    Expr.eval f (.index name [.atIndex idxVal]) = .ok (.float .fp32 (some v)) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.integer, hreg, hcoord,
    region_select_1d base len idx .fp32 false hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  unfold Expr.read
  simp only [Expr.floats, hcell, hfl, List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure,
    Except.pure]
  with_unfolding_all rfl

open private Expr.read Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_1d_int64 (f : Expr.Frame)
    (name : Lean.Name) (base : Addr) (len idx : Nat) (y : Int)
    (hidx : idx < len)
    (hreg : f.names.lookup name =
      some (.region { base := base, axes := [⟨len, 1⟩], dtype := .int, int64 := true }))
    (hcoord : Expr.eval f idxVal = .ok (.integer idx))
    (hcell : f.memory.cell { base with offset := base.offset + idx } = .of .int y)
    (hlo : -(2 ^ 63 : Int) ≤ y) (hhi : y < 2 ^ 63) :
    Expr.eval f (.index name [.atIndex idxVal]) = .ok (.int64 y) := by
  rw [Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.integer, hreg, hcoord,
    region_select_1d base len idx .int true hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  unfold Expr.read
  change (do
    unless ([] : List Expr.Axis).isEmpty do throw "vector-valued slice load is unsupported"
    let cell := f.memory.cell { base with offset := base.offset + idx }
    let some i := cell.readAs .int | throw "buffer cell is not an integer"
    return .int64 (Int64.ofInt i).toInt : Except String Expr.Scalar) = .ok (.int64 y)
  rw [hcell]
  simp only [List.isEmpty_nil, MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq,
    Bind.bind, Except.bind, Pure.pure, Except.pure, int64_toInt_ofInt y hlo hhi]
  rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_dec_0_0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "0.0") = .ok (.float .real (some 0)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_0_0]
  with_unfolding_all rfl

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_dec_1_0 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) :
    Expr.eval f (.decimal "1.0") = .ok (.float .real (some 1)) := by
  rw [Expr.eval]
  simp only [Expr.floats, hfl, Bind.bind, Except.bind, Pure.pure, Except.pure]
  rw [← ofSci_1_0]
  with_unfolding_all rfl

private theorem eval_int_lit (f : Expr.Frame) (k : Nat) (hk : k < 2 ^ 31) :
    Expr.eval f (.integer k) = .ok (.integer k) := by
  rw [Expr.eval]
  simp only [hk, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem step_store_1d_fp32 (f : Expr.Frame) (R : RoundingModel)
    (name : Lean.Name) (base : Addr) (len idx : Nat) (srcD : FloatDType) (v : ℝ)
    (hidx : idx < len) (hfl : f.floats = some (.real R))
    (hreg : f.names.lookup name = some (.region { base := base, axes := [⟨len, 1⟩], dtype := .fp32 }))
    (hcoord : Expr.eval f idxVal = .ok (.integer idx))
    (hrhs : Expr.eval f rhs = .ok (.float srcD (some v))) :
    Expr.step f (.assign (.index name [.atIndex idxVal]) rhs) =
      .ok { f with
        memory := f.memory.putCell { base with offset := base.offset + idx }
          (Expr.storeCell R base.space .fp32 srcD (some v)) } := by
  unfold Expr.step
  dsimp only
  rw [hrhs]
  simp only [Bind.bind, Except.bind]
  unfold Expr.assign
  simp only [Expr.lookupView, Expr.subscripts, Expr.integer, Expr.floats, hreg, hcoord, hfl,
    region_select_1d base len idx .fp32 false hidx, List.isEmpty_nil,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  with_unfolding_all rfl

private theorem storeCell_frag_exact (R : RoundingModel) (cta : Cta) (srcD : FloatDType)
    (hsrc : srcD = .fp32 ∨ srcD = .real) (x : ℝ) :
    Expr.storeCell R (.fragment cta) .fp32 srcD (some x) = .of .fp32 (some x) := by
  rcases hsrc with rfl | rfl <;> rfl

/-! ### Signed A5.7 (`ParallelObligation`) bridge for the three `T.Parallel(V)` loops -/

/-- Exact iteration list produced by `ParallelObligation.iterations` for a 1D `T.Parallel(v)` loop. -/
theorem parallel_iterations_1d (v : Nat) (body : List Statement) :
    (ParallelObligation.mk [⟨`c, .integer 0, .integer v, .integer 1⟩] body).iterations =
      some ((List.range v).map fun c => [c]) := by
  have hgen : ∀ l : List Nat, (l.flatMap fun i => [[i]]) = l.map fun c => [c] := by
    intro l; induction l with
    | nil => rfl
    | cons a t ih => simp [ih]
  simp [ParallelObligation.iterations, hgen]

/-- Generic segment running a single-cell-writing loop body via `List.foldlM Expr.step`.
Every iteration modifies only `dstCell` in `.fragment cta`, keeping all local state
(`Parallel.KeepsLocal`) and depending only on `readSet`, so it is unconditionally
`Segment.FootprintSound`. -/
private def putCellSegment (a : Agent) (readSet : Set Addr) (dst : Addr)
    (compute : DistState → Option MemCell) : Segment where
  agent := a
  run σ := (compute σ).map fun v => σ.putCell dst v
  reads _ := readSet
  writes _ := {dst}

private theorem putCellSegment_keepsLocal (a : Agent) (readSet : Set Addr) (dst : Addr)
    (compute : DistState → Option MemCell) :
    Parallel.KeepsLocal (putCellSegment a readSet dst compute) := by
  intro σ σ' h
  unfold putCellSegment at h
  cases hc : compute σ with
  | none => simp [hc] at h
  | some v => simp [hc] at h; subst h; rfl

open private setView_putCell sameLocal_symm sameLocal_trans from VeriTile.TileLang.Parallel in
private theorem putCellSegment_footprintSound {a : Agent} {cta : Cta} (ha : a.cta? = some cta)
    (readSet : Set Addr) {dst : Addr} (hv : ViewName.Visible a dst)
    (compute : DistState → Option MemCell)
    (hdet : ∀ σ₁ σ₂, DistState.AgreesOn readSet σ₁ σ₂ → compute σ₁ = compute σ₂) :
    (putCellSegment a readSet dst compute).FootprintSound where
  frame σ σ' h p hp := by
    unfold putCellSegment at h
    cases hc : compute σ with
    | none => simp [hc] at h
    | some v =>
      simp [hc] at h; subst h
      exact DistState.cell_putCell_ne σ hp v
  confined σ σ' h := by
    unfold putCellSegment at h
    cases hc : compute σ with
    | none => simp [hc] at h
    | some v =>
      simp [hc] at h; subst h
      exact ⟨⟨_, (setView_putCell ha hv σ v).symm⟩,
        fun b _ _ => DistState.sameLocal_putCell σ _ _ b⟩
  reads_determine σ₁ σ₂ hag hl := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    simp only [putCellSegment] at h ⊢
    rw [← hdet σ₁ σ₂ hag]
    cases hc : compute σ₁ with
    | none => simp [hc] at h
    | some v =>
      simp [hc] at h; subst h
      refine ⟨σ₂.putCell dst v, rfl, fun p hp => ?_, ?_⟩
      · have hp' : p = dst := hp
        subst hp'
        simp [DistState.cell_putCell]
      · exact sameLocal_trans (sameLocal_symm (DistState.sameLocal_putCell σ₁ _ _ a))
          (sameLocal_trans hl (DistState.sameLocal_putCell σ₂ _ _ a))

/-! #### Loop 1: `for c in T.Parallel(V): e_f[c] = T.exp2((x_f[c] - m_f[0]) * Consts[0])` -/

private def rowExpFrame (R : RoundingModel) (cta : Cta) (v c : Nat) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`c, .integer c),
      (`x_f, .region (fragVecRegion cta `x_f v)),
      (`e_f, .region (fragVecRegion cta `e_f v)),
      (`m_f, .region (fragVecRegion cta `m_f 1)),
      (`Consts, .region (globalVecRegion `Consts 2))]
    fixed := [`x_f, `e_f, `m_f, `Consts, `c]
    floats := some (.real R) }

/-- Direct `Expr.step` evaluation of `rowExpBody` at iteration `c < v`. -/
theorem rowExpBody_step (R : RoundingModel) (cta : Cta) {v c : Nat} (hc : c < v)
    (s : DistState) (xVal mVal : ℝ)
    (hx : s.cell (fragAddr cta `x_f c) = .of .fp32 (some xVal))
    (hm : s.cell (fragAddr cta `m_f 0) = .of .fp32 (some mVal))
    (hc0 : s.cell (globalAddr `Consts 0) = .of .fp32 (some log2e)) :
    rowExpBody.foldlM Expr.step (rowExpFrame R cta v c s) =
      .ok { rowExpFrame R cta v c s with
        memory := s.putCell (fragAddr cta `e_f c) (.of .fp32 (some (Real.exp (xVal - mVal)))) } := by
  let f := rowExpFrame R cta v c s
  have hfl : f.floats = some (.real R) := rfl
  have hc_eval : Expr.eval f (.ident `c) = .ok (.integer c) := by
    rw [Expr.eval]; rfl
  have hx_eval : Expr.eval f (.index `x_f [.atIndex (.ident `c)]) = .ok (.float .fp32 (some xVal)) :=
    eval_1d_fp32 f R `x_f (fragAddr cta `x_f 0) v c xVal hc hfl rfl hc_eval
      (by simpa [fragAddr] using hx)
  have hm_eval : Expr.eval f (.index `m_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some mVal)) :=
    eval_1d_fp32 f R `m_f (fragAddr cta `m_f 0) 1 0 mVal (by decide) hfl rfl
      (eval_int_lit f 0 (by decide)) (by simpa [fragAddr] using hm)
  have hc0_eval : Expr.eval f (.index `Consts [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some log2e)) :=
    eval_1d_fp32 f R `Consts (globalAddr `Consts 0) 2 0 log2e (by decide) hfl rfl
      (eval_int_lit f 0 (by decide)) (by simpa [globalAddr] using hc0)
  have hsub : Expr.eval f (.binary .sub (.index `x_f [.atIndex (.ident `c)])
      (.index `m_f [.atIndex (.integer 0)])) = .ok (.float .fp32 (some (xVal - mVal))) := by
    rw [Expr.eval]
    · rw [hx_eval, hm_eval]; with_unfolding_all rfl
    all_goals intro h; cases h
  have hmul : Expr.eval f (.binary .mul
      (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)]))
      (.index `Consts [.atIndex (.integer 0)])) =
      .ok (.float .fp32 (some ((xVal - mVal) * log2e))) := by
    rw [Expr.eval]
    · rw [hsub, hc0_eval]; with_unfolding_all rfl
    all_goals intro h; cases h
  have hexp : Expr.eval f (.call `T.exp2 [.pos (.binary .mul
      (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)]))
      (.index `Consts [.atIndex (.integer 0)]))]) =
      .ok (.float .fp32 (some (Real.exp (xVal - mVal)))) := by
    rw [Expr.eval]
    · rw [hmul]
      simp only [Bind.bind, Except.bind]
      change Except.ok (Expr.Scalar.float .fp32 (WithBot.realExp2 (some ((xVal - mVal) * log2e)))) = _
      rw [WithBot.realExp2_some, exp2_mul_log2e]
  have hstep := step_store_1d_fp32 f R `e_f (fragAddr cta `e_f 0) v c .fp32
    (Real.exp (xVal - mVal)) hc hfl rfl hc_eval hexp
  have haddr : ({ fragAddr cta `e_f 0 with offset := (fragAddr cta `e_f 0).offset + c } : Addr) =
      fragAddr cta `e_f c := by simp [fragAddr]
  have hsp : (fragAddr cta `e_f 0).space = .fragment cta := rfl
  rw [haddr, hsp, storeCell_frag_exact R cta .fp32 (Or.inl rfl)] at hstep
  change rowExpBody.foldlM Expr.step f = _
  simp only [rowExpBody, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
    Pure.pure, Except.pure, hstep]
  rfl

/-- A5.7 `Segment` for iteration `is = [c]` of `rowExpLoop v`, running `rowExpBody` via `Expr.step`. -/
def rowExpIter (R : RoundingModel) (cta : Cta) (v : Nat) (a : Agent) (is : List Nat) : Segment :=
  let c := is.headD 0
  putCellSegment a
    {fragAddr cta `x_f c, fragAddr cta `m_f 0, globalAddr `Consts 0}
    (fragAddr cta `e_f c)
    (fun σ =>
      match rowExpBody.foldlM Expr.step (rowExpFrame R cta v c σ) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `e_f c))
      | .error _ => none)

private theorem visible_frag_of_cta {a : Agent} {cta : Cta} (ha : a.cta? = some cta)
    (nm : Lean.Name) (off : Nat) : ViewName.Visible a (fragAddr cta nm off) := by
  rw [ViewName.visible_iff_accessible]
  cases a with
  | rank _ => simp [Agent.cta?] at ha
  | cta c =>
    simp only [Agent.cta?, Option.some.injEq] at ha
    subst ha; exact rfl
  | group c _ =>
    simp only [Agent.cta?, Option.some.injEq] at ha
    subst ha; exact rfl
  | thread c _ _ =>
    simp only [Agent.cta?, Option.some.injEq] at ha
    subst ha; exact rfl

open private Expr.read Expr.assign Expr.lookupView Expr.integer Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_1d_mem_congr (f1 f2 : Expr.Frame) (name : Lean.Name)
    (base : Addr) (len idx : Nat) (dt : TileDType) (i64 : Bool) (idxVal : Value)
    (hnames : f1.names = f2.names) (hfl : f1.floats = f2.floats)
    (hidx : idx < len)
    (hreg : f2.names.lookup name =
      some (.region { base := base, axes := [⟨len, 1⟩], dtype := dt, int64 := i64 }))
    (hcoord1 : Expr.eval f1 idxVal = .ok (.integer idx))
    (hcoord2 : Expr.eval f2 idxVal = .ok (.integer idx))
    (hmem : f1.memory.cell { base with offset := base.offset + idx } =
      f2.memory.cell { base with offset := base.offset + idx }) :
    Expr.eval f1 (.index name [.atIndex idxVal]) = Expr.eval f2 (.index name [.atIndex idxVal]) := by
  rw [Expr.eval, Expr.eval]
  simp only [Expr.lookupView, Expr.subscripts, Expr.integer, hnames, hreg, hcoord1, hcoord2,
    region_select_1d base len idx dt i64 hidx,
    Bind.bind, Except.bind, Pure.pure, Except.pure]
  unfold Expr.read
  simp only [Expr.floats, hfl, hmem]

private theorem eval_ident_congr {f1 f2 : Expr.Frame} (nm : Lean.Name)
    (hnames : f1.names = f2.names) :
    Expr.eval f1 (.ident nm) = Expr.eval f2 (.ident nm) := by
  rw [Expr.eval, Expr.eval, hnames]

open private Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_decimal_congr {f1 f2 : Expr.Frame} (s : String)
    (hfl : f1.floats = f2.floats) :
    Expr.eval f1 (.decimal s) = Expr.eval f2 (.decimal s) := by
  rw [Expr.eval, Expr.eval]
  simp only [Expr.floats, hfl]

private theorem eval_binary_congr {f1 f2 : Expr.Frame} {op : Binary} {x y : Value}
    (h1 : op ≠ .and) (h2 : op ≠ .or) (hfl : f1.floats = f2.floats)
    (hx : Expr.eval f1 x = Expr.eval f2 x) (hy : Expr.eval f1 y = Expr.eval f2 y) :
    Expr.eval f1 (.binary op x y) = Expr.eval f2 (.binary op x y) := by
  rw [Expr.eval, Expr.eval]
  · rw [hfl, hx, hy]
  all_goals assumption

open private Expr.unary Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem eval_exp2_congr {f1 f2 : Expr.Frame} {x : Value}
    (hfl : f1.floats = f2.floats) (hx : Expr.eval f1 x = Expr.eval f2 x) :
    Expr.eval f1 (.call `T.exp2 [.pos x]) = Expr.eval f2 (.call `T.exp2 [.pos x]) := by
  rw [Expr.eval, Expr.eval]
  simp only [Expr.unary, Expr.floats, hfl, hx]

open private Expr.boolean from VeriTile.TileLang.DSL.Expr in
private theorem eval_cond_congr {f1 f2 : Expr.Frame} {t c e : Value}
    (ht : Expr.eval f1 t = Expr.eval f2 t)
    (hc : Expr.eval f1 c = Expr.eval f2 c)
    (he : Expr.eval f1 e = Expr.eval f2 e) :
    Expr.eval f1 (.conditional t c e) = Expr.eval f2 (.conditional t c e) := by
  rw [Expr.eval, Expr.eval, hc]
  cases Expr.eval f2 c with
  | error _ => rfl
  | ok b =>
    cases b with
    | boolean flag =>
      cases flag
      · simp only [Expr.boolean, Bind.bind, Except.bind, he]; rfl
      · simp only [Expr.boolean, Bind.bind, Except.bind, ht]; rfl
    | integer _ | int64 _ | region _ | float _ _ => rfl

open private Expr.assign from VeriTile.TileLang.DSL.Expr in
private theorem assign_var_cases {f1 f2 : Expr.Frame} (nm : Lean.Name) (val : Expr.Scalar)
    (hnames : f1.names = f2.names) (hfixed : f1.fixed = f2.fixed)
    (hnotfixed : nm ∉ f2.fixed) (hfresh : f2.names.lookup nm = none) :
    (∃ err, Expr.assign f1 (.variable nm) val = .error err ∧
            Expr.assign f2 (.variable nm) val = .error err) ∨
    (∃ v', Expr.assign f1 (.variable nm) val = .ok { f1 with names := (nm, v') :: f1.names } ∧
           Expr.assign f2 (.variable nm) val = .ok { f2 with names := (nm, v') :: f2.names }) := by
  unfold Expr.assign
  rw [hfixed, hnames]
  simp only [hnotfixed, hfresh, ↓reduceIte, Bind.bind, Except.bind, Pure.pure, Except.pure]
  cases val with
  | region _ => exact Or.inl ⟨_, rfl, rfl⟩
  | integer _ | int64 _ | boolean _ => exact Or.inr ⟨_, rfl, rfl⟩
  | float d _ => cases d <;> exact Or.inr ⟨_, rfl, rfl⟩

open private Expr.assign Expr.lookupView Expr.integer Expr.floats Expr.floatOfTile from VeriTile.TileLang.DSL.Expr in
private theorem assign_1d_fp32_mem_congr (f1 f2 : Expr.Frame) (name : Lean.Name)
    (base : Addr) (len idx : Nat) (idxVal : Value) (val : Expr.Scalar)
    (hnames : f1.names = f2.names) (hfl : f1.floats = f2.floats)
    (hidx : idx < len)
    (hreg : f2.names.lookup name =
      some (.region { base := base, axes := [⟨len, 1⟩], dtype := .fp32, int64 := false }))
    (hcoord1 : Expr.eval f1 idxVal = .ok (.integer idx))
    (hcoord2 : Expr.eval f2 idxVal = .ok (.integer idx)) :
    (match Expr.assign f1 (.index name [.atIndex idxVal]) val with
      | .ok f' => some (f'.memory.cell { base with offset := base.offset + idx })
      | .error _ => none) =
    (match Expr.assign f2 (.index name [.atIndex idxVal]) val with
      | .ok f' => some (f'.memory.cell { base with offset := base.offset + idx })
      | .error _ => none) := by
  unfold Expr.assign
  simp only [Expr.lookupView, Expr.subscripts, Expr.integer, Expr.floats, Expr.floatOfTile,
    hnames, hfl, hreg, hcoord1, hcoord2, region_select_1d base len idx .fp32 false hidx,
    List.isEmpty_nil, Bind.bind, Except.bind, Pure.pure, Except.pure]
  cases f2.floats with
  | none => rfl
  | some F =>
    cases F
    cases val with
    | float _ _ | integer _ | int64 _ => simp [DistState.cell_putCell]
    | boolean _ | region _ => rfl

open private Expr.assign Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem rowExpIter_compute_eq (R : RoundingModel) (cta : Cta) (v c : Nat)
    (σ₁ σ₂ : DistState)
    (hag : DistState.AgreesOn {fragAddr cta `x_f c, fragAddr cta `m_f 0, globalAddr `Consts 0} σ₁ σ₂) :
    (match rowExpBody.foldlM Expr.step (rowExpFrame R cta v c σ₁) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `e_f c))
      | .error _ => none) =
    (match rowExpBody.foldlM Expr.step (rowExpFrame R cta v c σ₂) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `e_f c))
      | .error _ => none) := by
  have hx : σ₁.cell (fragAddr cta `x_f c) = σ₂.cell (fragAddr cta `x_f c) := hag _ (by simp)
  have hm : σ₁.cell (fragAddr cta `m_f 0) = σ₂.cell (fragAddr cta `m_f 0) := hag _ (by simp)
  have hc0 : σ₁.cell (globalAddr `Consts 0) = σ₂.cell (globalAddr `Consts 0) := hag _ (by simp)
  let f1 := rowExpFrame R cta v c σ₁
  let f2 := rowExpFrame R cta v c σ₂
  have hc1 : Expr.eval f1 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  have hc2 : Expr.eval f2 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  by_cases hc : c < v
  · have hsub_x := eval_1d_mem_congr f1 f2 `x_f (fragAddr cta `x_f 0) v c .fp32 false (.ident `c)
      rfl rfl hc rfl hc1 hc2 (by simpa [f1, f2, rowExpFrame, fragAddr] using hx)
    have hsub_m := eval_1d_mem_congr f1 f2 `m_f (fragAddr cta `m_f 0) 1 0 .fp32 false (.integer 0)
      rfl rfl (by decide) rfl (eval_int_lit f1 0 (by decide)) (eval_int_lit f2 0 (by decide))
      (by simpa [f1, f2, rowExpFrame, fragAddr] using hm)
    have hsub_c := eval_1d_mem_congr f1 f2 `Consts (globalAddr `Consts 0) 2 0 .fp32 false (.integer 0)
      rfl rfl (by decide) rfl (eval_int_lit f1 0 (by decide)) (eval_int_lit f2 0 (by decide))
      (by simpa [f1, f2, rowExpFrame, globalAddr] using hc0)
    have heval : Expr.eval f1 (.call `T.exp2 [.pos (.binary .mul
        (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)]))
        (.index `Consts [.atIndex (.integer 0)]))]) =
      Expr.eval f2 (.call `T.exp2 [.pos (.binary .mul
        (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)]))
        (.index `Consts [.atIndex (.integer 0)]))]) :=
      eval_exp2_congr rfl (eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl
        (eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl hsub_x hsub_m) hsub_c)
    change (match rowExpBody.foldlM Expr.step f1 with | .ok f' => _ | .error _ => none) =
      (match rowExpBody.foldlM Expr.step f2 with | .ok f' => _ | .error _ => none)
    simp only [rowExpBody, List.foldlM_cons, List.foldlM_nil, Expr.step, heval,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    cases Expr.eval f2 (.call `T.exp2 [.pos (.binary .mul
        (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)]))
        (.index `Consts [.atIndex (.integer 0)]))]) with
    | error _ => rfl
    | ok val =>
      dsimp only
      have haddr : ({ fragAddr cta `e_f 0 with offset := (fragAddr cta `e_f 0).offset + c } : Addr) =
          fragAddr cta `e_f c := by simp [fragAddr]
      have hcon := assign_1d_fp32_mem_congr f1 f2 `e_f (fragAddr cta `e_f 0) v c
        (.ident `c) val rfl rfl hc rfl hc1 hc2
      rw [haddr] at hcon
      cases h1 : Expr.assign f1 (.index `e_f [.atIndex (.ident `c)]) val <;>
        cases h2 : Expr.assign f2 (.index `e_f [.atIndex (.ident `c)]) val <;>
        simp_all
  · have hfail : ∀ σ, rowExpBody.foldlM Expr.step (rowExpFrame R cta v c σ) =
        .error "element index outside region" := by
      intro σ
      have hnot : ¬((c : Int) < (v : Int)) := by omega
      have hsel : (fragVecRegion cta `x_f v).select [.point (c : Int)] =
          .error "element index outside region" := by
        unfold Expr.Region.select fragVecRegion
        simp [hnot, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hx_err : Expr.eval (rowExpFrame R cta v c σ) (.index `x_f [.atIndex (.ident `c)]) =
          .error "element index outside region" := by
        rw [Expr.eval]
        have hc_ev : Expr.eval (rowExpFrame R cta v c σ) (.ident `c) = .ok (.integer c) := by
          rw [Expr.eval]; rfl
        simp only [Expr.lookupView, Expr.subscripts, Expr.integer, hc_ev,
          show (rowExpFrame R cta v c σ).names.lookup `x_f = some (.region (fragVecRegion cta `x_f v)) from rfl,
          hsel, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hsub_err : Expr.eval (rowExpFrame R cta v c σ)
          (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)])) =
          .error "element index outside region" := by
        rw [Expr.eval, hx_err]; rfl
        all_goals intro h; cases h
      have hmul_err : Expr.eval (rowExpFrame R cta v c σ)
          (.binary .mul (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)]))
            (.index `Consts [.atIndex (.integer 0)])) =
          .error "element index outside region" := by
        rw [Expr.eval, hsub_err]; rfl
        all_goals intro h; cases h
      have hexp_err : Expr.eval (rowExpFrame R cta v c σ)
          (.call `T.exp2 [.pos (.binary .mul
            (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.index `m_f [.atIndex (.integer 0)]))
            (.index `Consts [.atIndex (.integer 0)]))]) =
          .error "element index outside region" := by
        rw [Expr.eval, hmul_err]; rfl
      simp only [rowExpBody, List.foldlM_cons, Expr.step, hexp_err, Bind.bind, Except.bind]
    rw [hfail σ₁, hfail σ₂]

/-- Signed A5.7 `ParallelObligation.Holds` for `rowExpLoop v` under ANY thread assignment
`assign : List Nat → Agent` within `cta` and ANY initial state `σ`. -/
theorem rowExpLoop_holds (R : RoundingModel) (cta : Cta) (v : Nat)
    (assign : List Nat → Agent) (hAssign : ∀ is, (assign is).cta? = some cta) (σ : DistState) :
    (rowExpLoop v).Holds (fun is => rowExpIter R cta v (assign is) is) σ := by
  refine ⟨(List.range v).map fun c => [c], parallel_iterations_1d v rowExpBody, ?_⟩
  refine ⟨List.Nodup.map (fun _ _ h => List.cons.inj h |>.1) List.nodup_range, ?_, ?_, ?_⟩
  · intro is _
    exact putCellSegment_footprintSound (hAssign is) _
      (visible_frag_of_cta (hAssign is) `e_f (is.headD 0)) _
      (rowExpIter_compute_eq R cta v (is.headD 0))
  · intro is₁ h₁ is₂ h₂ hne
    obtain ⟨c₁, _, rfl⟩ := List.mem_map.1 h₁
    obtain ⟨c₂, _, rfl⟩ := List.mem_map.1 h₂
    have hcne : c₁ ≠ c₂ := fun h => hne (by rw [h])
    show Disjoint {fragAddr cta `e_f c₁}
      ({fragAddr cta `x_f c₂, fragAddr cta `m_f 0, globalAddr `Consts 0} ∪ {fragAddr cta `e_f c₂})
    have h1 : fragAddr cta `e_f c₁ ≠ fragAddr cta `x_f c₂ :=
      fragAddr_ne_of_name (by discharge_name_ne)
    have h2 : fragAddr cta `e_f c₁ ≠ fragAddr cta `m_f 0 :=
      fragAddr_ne_of_name (by discharge_name_ne)
    have h3 : fragAddr cta `e_f c₁ ≠ globalAddr `Consts 0 :=
      fragAddr_ne_globalAddr cta `e_f `Consts c₁ 0
    have h4 : fragAddr cta `e_f c₁ ≠ fragAddr cta `e_f c₂ :=
      fragAddr_ne_of_offset hcne
    simp [h1, h2, h3, h4]
  · intro _ _ _ _ _
    exact Or.inr ⟨putCellSegment_keepsLocal _ _ _ _, putCellSegment_keepsLocal _ _ _ _⟩

/-- Applying signed A5.7 `ParallelObligation.parallel_eq_sequential`: running `rowExpLoop v`
under ANY thread assignment and ANY permutation `order` of `[[0], ..., [v-1]]` writes
`e_f[c] = exp(x c - m)` for every `c : Fin v` and preserves all other cells. -/
theorem rowExpLoop_perm_correct (R : RoundingModel) (cta : Cta) {v : Nat}
    (assign : List Nat → Agent) (hAssign : ∀ is, (assign is).cta? = some cta)
    (order : List (List Nat)) (hperm : order.Perm ((List.range v).map fun c => [c]))
    (σ : DistState) (x : Row v) (m : ℝ)
    (hx : ∀ c : Fin v, σ.cell (fragAddr cta `x_f c.val) = .of .fp32 (some (x c)))
    (hm : σ.cell (fragAddr cta `m_f 0) = .of .fp32 (some m))
    (hc0 : σ.cell (globalAddr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σ', Parallel.runAll (order.map fun is => rowExpIter R cta v (assign is) is) σ = some σ' ∧
      (∀ c : Fin v, σ'.cell (fragAddr cta `e_f c.val) = .of .fp32 (some (Real.exp (x c - m)))) ∧
      (∀ p, (∀ c : Fin v, p ≠ fragAddr cta `e_f c.val) → σ'.cell p = σ.cell p) := by
  obtain ⟨idx, hidx, hpar⟩ := ParallelObligation.parallel_eq_sequential (rowExpLoop v)
    (rowExpIter R cta v) assign (.cta cta) (rowExpLoop_holds R cta v assign hAssign σ)
  rw [rowExpLoop, parallel_iterations_1d, Option.some.injEq] at hidx
  subst hidx
  rw [hpar (fun _ _ => rfl) order hperm]
  -- Evaluate the sequential canonical order `0..v-1` by induction on prefix `k ≤ v`
  suffices hpref : ∀ (k : Nat) (hk : k ≤ v),
      ∃ σ', Parallel.runAll (((List.range k).map fun c => [c]).map (rowExpIter R cta v (.cta cta))) σ =
          some σ' ∧
        (∀ (c : Fin v), c.val < k →
          σ'.cell (fragAddr cta `e_f c.val) = .of .fp32 (some (Real.exp (x c - m)))) ∧
        (∀ p, (∀ (c : Fin v), c.val < k → p ≠ fragAddr cta `e_f c.val) → σ'.cell p = σ.cell p) by
    obtain ⟨σ', hrun, he, hfr⟩ := hpref v le_rfl
    exact ⟨σ', hrun, fun c => he c c.isLt, fun p hp => hfr p fun c _ => hp c⟩
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨σ, rfl, fun c hc => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hrun_k, he_k, hfr_k⟩ := ih (Nat.le_of_succ_le hk)
    have hrun_append : ∀ l₁ l₂ s,
        Parallel.runAll (l₁ ++ l₂) s = (Parallel.runAll l₁ s).bind (Parallel.runAll l₂) := by
      intro l₁ l₂
      induction l₁ with
      | nil => intro s; rfl
      | cons a t ihl =>
        intro s
        simp only [List.cons_append, Parallel.runAll]
        cases a.run s with
        | none => rfl
        | some s' => exact ihl s'
    rw [List.range_succ, List.map_append, List.map_singleton, List.map_append, List.map_singleton,
      hrun_append, hrun_k, Option.bind_some]
    have hxk : σk.cell (fragAddr cta `x_f k) = .of .fp32 (some (x ⟨k, hk⟩)) := by
      rw [hfr_k _ fun c _ => fragAddr_ne_of_name (by discharge_name_ne)]
      exact hx ⟨k, hk⟩
    have hmk : σk.cell (fragAddr cta `m_f 0) = .of .fp32 (some m) := by
      rw [hfr_k _ fun c _ => fragAddr_ne_of_name (by discharge_name_ne)]
      exact hm
    have hc0k : σk.cell (globalAddr `Consts 0) = .of .fp32 (some log2e) := by
      rw [hfr_k _ fun c _ => globalAddr_ne_fragAddr cta `Consts `e_f 0 c.val]
      exact hc0
    have hstep := rowExpBody_step R cta hk σk (x ⟨k, hk⟩) m hxk hmk hc0k
    have hiter : (rowExpIter R cta v (.cta cta) [k]).run σk =
        some (σk.putCell (fragAddr cta `e_f k) (.of .fp32 (some (Real.exp (x ⟨k, hk⟩ - m))))) := by
      simp [rowExpIter, putCellSegment, hstep, DistState.cell_putCell]
    refine ⟨σk.putCell (fragAddr cta `e_f k) (.of .fp32 (some (Real.exp (x ⟨k, hk⟩ - m)))),
      by simp [Parallel.runAll, hiter], ?_, ?_⟩
    · intro c hc
      by_cases hck : c.val = k
      · have hceq : c = ⟨k, hk⟩ := Fin.ext hck
        subst hceq
        simp [DistState.cell_putCell]
      · have hlt : c.val < k := by omega
        rw [DistState.cell_putCell_ne _ (fragAddr_ne_of_offset hck)]
        exact he_k c hlt
    · intro p hp
      rw [DistState.cell_putCell_ne _ (hp ⟨k, hk⟩ (Nat.lt_succ_self k))]
      exact hfr_k p fun c hc => hp c (Nat.lt_succ_of_lt hc)

/-! #### Loop 2: `for c in T.Parallel(V): y_f[c] = x_f[c] if c == Targets[i] else 0.0` -/

private def rowTargetFrame (R : RoundingModel) (cta : Cta) (n v i c : Nat)
    (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`c, .integer c), (`i, .integer i),
      (`x_f, .region (fragVecRegion cta `x_f v)),
      (`y_f, .region (fragVecRegion cta `y_f v)),
      (`Targets, .region (globalVecRegion `Targets n .int true))]
    fixed := [`x_f, `y_f, `Targets, `i, `c]
    floats := some (.real R) }

/-- Direct `Expr.step` evaluation of `rowTargetBody` at iteration `c < v`. -/
theorem rowTargetBody_step (R : RoundingModel) (cta : Cta) {n v i c : Nat}
    (hi : i < n) (hc : c < v) (s : DistState) (xVal : ℝ) (yVal : Int)
    (hx : s.cell (fragAddr cta `x_f c) = .of .fp32 (some xVal))
    (hy : s.cell (globalAddr `Targets i) = .of .int yVal)
    (hlo : -(2 ^ 63 : Int) ≤ yVal) (hhi : yVal < 2 ^ 63) :
    rowTargetBody.foldlM Expr.step (rowTargetFrame R cta n v i c s) =
      .ok { rowTargetFrame R cta n v i c s with
        memory := s.putCell (fragAddr cta `y_f c)
          (.of .fp32 (some (if (c : Int) = yVal then xVal else 0))) } := by
  let f := rowTargetFrame R cta n v i c s
  have hfl : f.floats = some (.real R) := rfl
  have hc_eval : Expr.eval f (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  have hi_eval : Expr.eval f (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  have hx_eval : Expr.eval f (.index `x_f [.atIndex (.ident `c)]) = .ok (.float .fp32 (some xVal)) :=
    eval_1d_fp32 f R `x_f (fragAddr cta `x_f 0) v c xVal hc hfl rfl hc_eval
      (by simpa [fragAddr] using hx)
  have ht_eval : Expr.eval f (.index `Targets [.atIndex (.ident `i)]) = .ok (.int64 yVal) :=
    eval_1d_int64 f `Targets (globalAddr `Targets 0) n i yVal hi rfl hi_eval
      (by simpa [globalAddr] using hy) hlo hhi
  have hcmp : Expr.eval f (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) =
      .ok (.boolean ((c : Int) == yVal)) := by
    rw [Expr.eval]
    · rw [hc_eval, ht_eval]; with_unfolding_all rfl
    all_goals intro h; cases h
  have h0_eval := eval_dec_0_0 f R hfl
  have haddr : ({ fragAddr cta `y_f 0 with offset := (fragAddr cta `y_f 0).offset + c } : Addr) =
      fragAddr cta `y_f c := by simp [fragAddr]
  by_cases heq : (c : Int) = yVal
  · have hcond : Expr.eval f (.conditional (.index `x_f [.atIndex (.ident `c)])
        (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) =
        .ok (.float .fp32 (some xVal)) := by
      rw [Expr.eval, hcmp]
      simp only [heq, beq_self_eq_true, hx_eval]
      with_unfolding_all rfl
    have hstep := step_store_1d_fp32 f R `y_f (fragAddr cta `y_f 0) v c .fp32 xVal hc hfl rfl
      hc_eval hcond
    have hsp : (fragAddr cta `y_f 0).space = .fragment cta := rfl
    rw [haddr, hsp, storeCell_frag_exact R cta .fp32 (Or.inl rfl)] at hstep
    change rowTargetBody.foldlM Expr.step f = _
    simp only [rowTargetBody, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
      Pure.pure, Except.pure, heq, ↓reduceIte, hstep]
    rfl
  · have hcond : Expr.eval f (.conditional (.index `x_f [.atIndex (.ident `c)])
        (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) =
        .ok (.float .real (some 0)) := by
      rw [Expr.eval, hcmp]
      have hbeq : ((c : Int) == yVal) = false := beq_false_of_ne heq
      simp only [hbeq, h0_eval]
      with_unfolding_all rfl
    have hstep := step_store_1d_fp32 f R `y_f (fragAddr cta `y_f 0) v c .real 0 hc hfl rfl
      hc_eval hcond
    have hsp : (fragAddr cta `y_f 0).space = .fragment cta := rfl
    rw [haddr, hsp, storeCell_frag_exact R cta .real (Or.inr rfl)] at hstep
    change rowTargetBody.foldlM Expr.step f = _
    simp only [rowTargetBody, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
      Pure.pure, Except.pure, heq, ↓reduceIte, hstep]
    rfl

/-- A5.7 `Segment` for iteration `is = [c]` of `rowTargetLoop v`, running `rowTargetBody`. -/
def rowTargetIter (R : RoundingModel) (cta : Cta) (n v i : Nat) (a : Agent)
    (is : List Nat) : Segment :=
  let c := is.headD 0
  putCellSegment a
    {fragAddr cta `x_f c, globalAddr `Targets i}
    (fragAddr cta `y_f c)
    (fun σ =>
      match rowTargetBody.foldlM Expr.step (rowTargetFrame R cta n v i c σ) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `y_f c))
      | .error _ => none)

open private Expr.assign Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem rowTargetIter_compute_eq (R : RoundingModel) (cta : Cta) (n v i c : Nat)
    (σ₁ σ₂ : DistState)
    (hag : DistState.AgreesOn {fragAddr cta `x_f c, globalAddr `Targets i} σ₁ σ₂) :
    (match rowTargetBody.foldlM Expr.step (rowTargetFrame R cta n v i c σ₁) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `y_f c))
      | .error _ => none) =
    (match rowTargetBody.foldlM Expr.step (rowTargetFrame R cta n v i c σ₂) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `y_f c))
      | .error _ => none) := by
  have hx : σ₁.cell (fragAddr cta `x_f c) = σ₂.cell (fragAddr cta `x_f c) := hag _ (by simp)
  have ht : σ₁.cell (globalAddr `Targets i) = σ₂.cell (globalAddr `Targets i) := hag _ (by simp)
  let f1 := rowTargetFrame R cta n v i c σ₁
  let f2 := rowTargetFrame R cta n v i c σ₂
  have hc1 : Expr.eval f1 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  have hc2 : Expr.eval f2 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  have hi1 : Expr.eval f1 (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  have hi2 : Expr.eval f2 (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  by_cases hci : c < v ∧ i < n
  · obtain ⟨hc, hi⟩ := hci
    have hsub_x := eval_1d_mem_congr f1 f2 `x_f (fragAddr cta `x_f 0) v c .fp32 false (.ident `c)
      rfl rfl hc rfl hc1 hc2 (by simpa [f1, f2, rowTargetFrame, fragAddr] using hx)
    have hsub_t := eval_1d_mem_congr f1 f2 `Targets (globalAddr `Targets 0) n i .int true (.ident `i)
      rfl rfl hi rfl hi1 hi2 (by simpa [f1, f2, rowTargetFrame, globalAddr] using ht)
    have hcmp : Expr.eval f1 (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) =
        Expr.eval f2 (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) :=
      eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl (eval_ident_congr `c rfl) hsub_t
    have heval : Expr.eval f1 (.conditional (.index `x_f [.atIndex (.ident `c)])
        (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) =
      Expr.eval f2 (.conditional (.index `x_f [.atIndex (.ident `c)])
        (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) :=
      eval_cond_congr hsub_x hcmp (eval_decimal_congr "0.0" rfl)
    change (match rowTargetBody.foldlM Expr.step f1 with | .ok f' => _ | .error _ => none) =
      (match rowTargetBody.foldlM Expr.step f2 with | .ok f' => _ | .error _ => none)
    simp only [rowTargetBody, List.foldlM_cons, List.foldlM_nil, Expr.step, heval,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    cases Expr.eval f2 (.conditional (.index `x_f [.atIndex (.ident `c)])
        (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) with
    | error _ => rfl
    | ok val =>
      dsimp only
      have haddr : ({ fragAddr cta `y_f 0 with offset := (fragAddr cta `y_f 0).offset + c } : Addr) =
          fragAddr cta `y_f c := by simp [fragAddr]
      have hcon := assign_1d_fp32_mem_congr f1 f2 `y_f (fragAddr cta `y_f 0) v c
        (.ident `c) val rfl rfl hc rfl hc1 hc2
      rw [haddr] at hcon
      cases h1 : Expr.assign f1 (.index `y_f [.atIndex (.ident `c)]) val <;>
        cases h2 : Expr.assign f2 (.index `y_f [.atIndex (.ident `c)]) val <;>
        simp_all
  · by_cases hi : i < n
    · have hnotc : ¬((c : Int) < (v : Int)) := by omega
      have hsub_t := eval_1d_mem_congr f1 f2 `Targets (globalAddr `Targets 0) n i .int true (.ident `i)
        rfl rfl hi rfl hi1 hi2 (by simpa [f1, f2, rowTargetFrame, globalAddr] using ht)
      have hcmp : Expr.eval f1 (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) =
          Expr.eval f2 (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) :=
        eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl (eval_ident_congr `c rfl) hsub_t
      have hsel_x : (fragVecRegion cta `x_f v).select [.point (c : Int)] =
          .error "element index outside region" := by
        unfold Expr.Region.select fragVecRegion
        simp [hnotc, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hsel_y : (fragVecRegion cta `y_f v).select [.point (c : Int)] =
          .error "element index outside region" := by
        unfold Expr.Region.select fragVecRegion
        simp [hnotc, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hfail_x : ∀ σ, Expr.eval (rowTargetFrame R cta n v i c σ)
          (.index `x_f [.atIndex (.ident `c)]) = .error "element index outside region" := by
        intro σ
        rw [Expr.eval]
        have hc_ev : Expr.eval (rowTargetFrame R cta n v i c σ) (.ident `c) = .ok (.integer c) := by
          rw [Expr.eval]; rfl
        simp only [Expr.lookupView, Expr.subscripts, Expr.integer, hc_ev,
          show (rowTargetFrame R cta n v i c σ).names.lookup `x_f = some (.region (fragVecRegion cta `x_f v)) from rfl,
          hsel_x, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hfail_y : ∀ σ val, Expr.assign (rowTargetFrame R cta n v i c σ)
          (.index `y_f [.atIndex (.ident `c)]) val = .error "element index outside region" := by
        intro σ val
        unfold Expr.assign
        have hc_ev : Expr.eval (rowTargetFrame R cta n v i c σ) (.ident `c) = .ok (.integer c) := by
          rw [Expr.eval]; rfl
        simp only [Expr.lookupView, Expr.subscripts, Expr.integer, hc_ev,
          show (rowTargetFrame R cta n v i c σ).names.lookup `y_f = some (.region (fragVecRegion cta `y_f v)) from rfl,
          hsel_y, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have heval_err : Expr.eval f1 (.conditional (.index `x_f [.atIndex (.ident `c)])
            (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) =
          Expr.eval f2 (.conditional (.index `x_f [.atIndex (.ident `c)])
            (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) :=
        eval_cond_congr (by rw [hfail_x σ₁, hfail_x σ₂]) hcmp (eval_decimal_congr "0.0" rfl)
      change (match rowTargetBody.foldlM Expr.step f1 with | .ok f' => _ | .error _ => none) =
        (match rowTargetBody.foldlM Expr.step f2 with | .ok f' => _ | .error _ => none)
      simp only [rowTargetBody, List.foldlM_cons, List.foldlM_nil, Expr.step, heval_err,
        Bind.bind, Except.bind, Pure.pure, Except.pure]
      cases Expr.eval f2 (.conditional (.index `x_f [.atIndex (.ident `c)])
          (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) with
      | error _ => rfl
      | ok val => simp [f1, f2, hfail_y]
    · have hfail : ∀ σ, rowTargetBody.foldlM Expr.step (rowTargetFrame R cta n v i c σ) =
          .error "element index outside region" := by
        intro σ
        have hnoti : ¬((i : Int) < (n : Int)) := by omega
        have hsel_t : (globalVecRegion `Targets n .int true).select [.point (i : Int)] =
            .error "element index outside region" := by
          unfold Expr.Region.select globalVecRegion
          simp [hnoti, Bind.bind, Except.bind, Pure.pure, Except.pure]
        have ht_err : Expr.eval (rowTargetFrame R cta n v i c σ)
            (.index `Targets [.atIndex (.ident `i)]) = .error "element index outside region" := by
          rw [Expr.eval]
          have hi_ev : Expr.eval (rowTargetFrame R cta n v i c σ) (.ident `i) = .ok (.integer i) := by
            rw [Expr.eval]; rfl
          simp only [Expr.lookupView, Expr.subscripts, Expr.integer, hi_ev,
            show (rowTargetFrame R cta n v i c σ).names.lookup `Targets =
              some (.region (globalVecRegion `Targets n .int true)) from rfl,
            hsel_t, Bind.bind, Except.bind, Pure.pure, Except.pure]
        have hc_ev : Expr.eval (rowTargetFrame R cta n v i c σ) (.ident `c) = .ok (.integer c) := by
          rw [Expr.eval]; rfl
        have hcmp_err : Expr.eval (rowTargetFrame R cta n v i c σ)
            (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) =
            .error "element index outside region" := by
          rw [Expr.eval, hc_ev, ht_err]; rfl
          all_goals intro h; cases h
        have hcond_err : Expr.eval (rowTargetFrame R cta n v i c σ)
            (.conditional (.index `x_f [.atIndex (.ident `c)])
              (.binary .eq (.ident `c) (.index `Targets [.atIndex (.ident `i)])) (.decimal "0.0")) =
            .error "element index outside region" := by
          rw [Expr.eval, hcmp_err]; rfl
        simp only [rowTargetBody, List.foldlM_cons, Expr.step, hcond_err, Bind.bind, Except.bind]
      rw [hfail σ₁, hfail σ₂]

/-- Signed A5.7 `ParallelObligation.Holds` for `rowTargetLoop v` under ANY thread assignment. -/
theorem rowTargetLoop_holds (R : RoundingModel) (cta : Cta) (n v i : Nat)
    (assign : List Nat → Agent) (hAssign : ∀ is, (assign is).cta? = some cta) (σ : DistState) :
    (rowTargetLoop v).Holds (fun is => rowTargetIter R cta n v i (assign is) is) σ := by
  refine ⟨(List.range v).map fun c => [c], parallel_iterations_1d v rowTargetBody, ?_⟩
  refine ⟨List.Nodup.map (fun _ _ h => List.cons.inj h |>.1) List.nodup_range, ?_, ?_, ?_⟩
  · intro is _
    exact putCellSegment_footprintSound (hAssign is) _
      (visible_frag_of_cta (hAssign is) `y_f (is.headD 0)) _
      (rowTargetIter_compute_eq R cta n v i (is.headD 0))
  · intro is₁ h₁ is₂ h₂ hne
    obtain ⟨c₁, _, rfl⟩ := List.mem_map.1 h₁
    obtain ⟨c₂, _, rfl⟩ := List.mem_map.1 h₂
    have hcne : c₁ ≠ c₂ := fun h => hne (by rw [h])
    show Disjoint {fragAddr cta `y_f c₁}
      ({fragAddr cta `x_f c₂, globalAddr `Targets i} ∪ {fragAddr cta `y_f c₂})
    have h1 : fragAddr cta `y_f c₁ ≠ fragAddr cta `x_f c₂ :=
      fragAddr_ne_of_name (by discharge_name_ne)
    have h2 : fragAddr cta `y_f c₁ ≠ globalAddr `Targets i :=
      fragAddr_ne_globalAddr cta `y_f `Targets c₁ i
    have h3 : fragAddr cta `y_f c₁ ≠ fragAddr cta `y_f c₂ :=
      fragAddr_ne_of_offset hcne
    simp [h1, h2, h3]
  · intro _ _ _ _ _
    exact Or.inr ⟨putCellSegment_keepsLocal _ _ _ _, putCellSegment_keepsLocal _ _ _ _⟩

/-- Applying signed A5.7 `ParallelObligation.parallel_eq_sequential`: running `rowTargetLoop v`
in ANY permutation `order` writes `y_f[c] = if c = target then x c else 0` and preserves all
other cells. -/
theorem rowTargetLoop_perm_correct (R : RoundingModel) (cta : Cta) {n v i : Nat} (hi : i < n)
    (assign : List Nat → Agent) (hAssign : ∀ is, (assign is).cta? = some cta)
    (order : List (List Nat)) (hperm : order.Perm ((List.range v).map fun c => [c]))
    (σ : DistState) (x : Row v) (y : Int)
    (hlo : -(2 ^ 63 : Int) ≤ y) (hhi : y < 2 ^ 63)
    (hx : ∀ c : Fin v, σ.cell (fragAddr cta `x_f c.val) = .of .fp32 (some (x c)))
    (hy : σ.cell (globalAddr `Targets i) = .of .int y) :
    ∃ σ', Parallel.runAll (order.map fun is => rowTargetIter R cta n v i (assign is) is) σ = some σ' ∧
      (∀ c : Fin v, σ'.cell (fragAddr cta `y_f c.val) =
        .of .fp32 (some (if (c.val : Int) = y then x c else 0))) ∧
      (∀ p, (∀ c : Fin v, p ≠ fragAddr cta `y_f c.val) → σ'.cell p = σ.cell p) := by
  obtain ⟨idx, hidx, hpar⟩ := ParallelObligation.parallel_eq_sequential (rowTargetLoop v)
    (rowTargetIter R cta n v i) assign (.cta cta) (rowTargetLoop_holds R cta n v i assign hAssign σ)
  rw [rowTargetLoop, parallel_iterations_1d, Option.some.injEq] at hidx
  subst hidx
  rw [hpar (fun _ _ => rfl) order hperm]
  suffices hpref : ∀ (k : Nat) (hk : k ≤ v),
      ∃ σ', Parallel.runAll (((List.range k).map fun c => [c]).map
          (rowTargetIter R cta n v i (.cta cta))) σ = some σ' ∧
        (∀ (c : Fin v), c.val < k →
          σ'.cell (fragAddr cta `y_f c.val) =
            .of .fp32 (some (if (c.val : Int) = y then x c else 0))) ∧
        (∀ p, (∀ (c : Fin v), c.val < k → p ≠ fragAddr cta `y_f c.val) → σ'.cell p = σ.cell p) by
    obtain ⟨σ', hrun, hyf, hfr⟩ := hpref v le_rfl
    exact ⟨σ', hrun, fun c => hyf c c.isLt, fun p hp => hfr p fun c _ => hp c⟩
  intro k
  induction k with
  | zero => intro _; exact ⟨σ, rfl, fun c hc => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hrun_k, hyf_k, hfr_k⟩ := ih (Nat.le_of_succ_le hk)
    have hrun_append : ∀ l₁ l₂ s,
        Parallel.runAll (l₁ ++ l₂) s = (Parallel.runAll l₁ s).bind (Parallel.runAll l₂) := by
      intro l₁ l₂
      induction l₁ with
      | nil => intro s; rfl
      | cons a t ihl =>
        intro s
        simp only [List.cons_append, Parallel.runAll]
        cases a.run s with
        | none => rfl
        | some s' => exact ihl s'
    rw [List.range_succ, List.map_append, List.map_singleton, List.map_append, List.map_singleton,
      hrun_append, hrun_k, Option.bind_some]
    have hxk : σk.cell (fragAddr cta `x_f k) = .of .fp32 (some (x ⟨k, hk⟩)) := by
      rw [hfr_k _ fun c _ => fragAddr_ne_of_name (by discharge_name_ne)]
      exact hx ⟨k, hk⟩
    have hyk : σk.cell (globalAddr `Targets i) = .of .int y := by
      rw [hfr_k _ fun c _ => globalAddr_ne_fragAddr cta `Targets `y_f i c.val]
      exact hy
    have hstep := rowTargetBody_step R cta hi hk σk (x ⟨k, hk⟩) y hxk hyk hlo hhi
    have hiter : (rowTargetIter R cta n v i (.cta cta) [k]).run σk =
        some (σk.putCell (fragAddr cta `y_f k)
          (.of .fp32 (some (if (k : Int) = y then x ⟨k, hk⟩ else 0)))) := by
      simp [rowTargetIter, putCellSegment, hstep, DistState.cell_putCell]
    refine ⟨σk.putCell (fragAddr cta `y_f k)
        (.of .fp32 (some (if (k : Int) = y then x ⟨k, hk⟩ else 0))),
      by simp [Parallel.runAll, hiter], ?_, ?_⟩
    · intro c hc
      by_cases hck : c.val = k
      · have hceq : c = ⟨k, hk⟩ := Fin.ext hck
        subst hceq
        simp [DistState.cell_putCell]
      · have hlt : c.val < k := by omega
        rw [DistState.cell_putCell_ne _ (fragAddr_ne_of_offset hck)]
        exact hyf_k c hlt
    · intro p hp
      rw [DistState.cell_putCell_ne _ (hp ⟨k, hk⟩ (Nat.lt_succ_self k))]
      exact hfr_k p fun c hc => hp c (Nat.lt_succ_of_lt hc)

/-! #### Loop 3: `bwdLoopBody` inside `cross_entropy_bwd` -/

private def bwdLoopFrame (R : RoundingModel) (cta : Cta) (v c : Nat)
    (target : Int) (lse scale : ℝ) (isActive : Bool) (s : DistState) : Expr.Frame :=
  { memory := s
    names := [(`c, .integer c),
      (`target, .int64 target),
      (`lse, .float .fp32 (some lse)),
      (`is_active, .boolean isActive),
      (`scale, .float .fp32 (some scale)),
      (`x_f, .region (fragVecRegion cta `x_f v)),
      (`dx_f, .region (fragVecRegion cta `dx_f v)),
      (`Consts, .region (globalVecRegion `Consts 2))]
    fixed := [`x_f, `dx_f, `Consts, `c]
    floats := some (.real R) }

/-- Direct `Expr.step` evaluation of the 3-statement `bwdLoopBody` at iteration `c < v`. -/
theorem bwdLoopBody_step (R : RoundingModel) (cta : Cta) {v c : Nat} (hc : c < v)
    (target : Int) (lse scale : ℝ) (isActive : Bool) (s : DistState) (xVal : ℝ)
    (hx : s.cell (fragAddr cta `x_f c) = .of .fp32 (some xVal))
    (hc0 : s.cell (globalAddr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ f', bwdLoopBody.foldlM Expr.step (bwdLoopFrame R cta v c target lse scale isActive s) = .ok f' ∧
      f'.memory = s.putCell (fragAddr cta `dx_f c)
        (.of .fp32 (some (if isActive then
          (Real.exp (xVal - lse) - if (c : Int) = target then 1 else 0) * scale else 0))) := by
  let f0 := bwdLoopFrame R cta v c target lse scale isActive s
  have hfl0 : f0.floats = some (.real R) := rfl
  have hc_eval : Expr.eval f0 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  have hx_eval : Expr.eval f0 (.index `x_f [.atIndex (.ident `c)]) = .ok (.float .fp32 (some xVal)) :=
    eval_1d_fp32 f0 R `x_f (fragAddr cta `x_f 0) v c xVal hc hfl0 rfl hc_eval
      (by simpa [fragAddr] using hx)
  have hlse_eval : Expr.eval f0 (.ident `lse) = .ok (.float .fp32 (some lse)) := by
    rw [Expr.eval]; rfl
  have hc0_eval : Expr.eval f0 (.index `Consts [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some log2e)) :=
    eval_1d_fp32 f0 R `Consts (globalAddr `Consts 0) 2 0 log2e (by decide) hfl0 rfl
      (eval_int_lit f0 0 (by decide)) (by simpa [globalAddr] using hc0)
  have hsub : Expr.eval f0 (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse)) =
      .ok (.float .fp32 (some (xVal - lse))) := by
    rw [Expr.eval]
    · rw [hx_eval, hlse_eval]; with_unfolding_all rfl
    all_goals intro h; cases h
  have hmul : Expr.eval f0 (.binary .mul
      (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
      (.index `Consts [.atIndex (.integer 0)])) =
      .ok (.float .fp32 (some ((xVal - lse) * log2e))) := by
    rw [Expr.eval]
    · rw [hsub, hc0_eval]; with_unfolding_all rfl
    all_goals intro h; cases h
  have hprob : Expr.eval f0 (.call `T.exp2 [.pos (.binary .mul
      (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
      (.index `Consts [.atIndex (.integer 0)]))]) =
      .ok (.float .fp32 (some (Real.exp (xVal - lse)))) := by
    rw [Expr.eval]
    · rw [hmul]
      simp only [Bind.bind, Except.bind]
      change Except.ok (Expr.Scalar.float .fp32 (WithBot.realExp2 (some ((xVal - lse) * log2e)))) = _
      rw [WithBot.realExp2_some, exp2_mul_log2e]
  let f1 : Expr.Frame := { f0 with names := (`prob, .float .fp32 (some (Real.exp (xVal - lse)))) :: f0.names }
  have hstep1 : Expr.step f0 (.assign (.variable `prob)
      (.call `T.exp2 [.pos (.binary .mul
        (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
        (.index `Consts [.atIndex (.integer 0)]))])) = .ok f1 := by
    unfold Expr.step; dsimp only; rw [hprob]; with_unfolding_all rfl
  -- Step 2: one_hot = 1.0 if c == target else 0.0
  have hfl1 : f1.floats = some (.real R) := rfl
  have hc1 : Expr.eval f1 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  have ht1 : Expr.eval f1 (.ident `target) = .ok (.int64 target) := by rw [Expr.eval]; rfl
  have hcmp : Expr.eval f1 (.binary .eq (.ident `c) (.ident `target)) =
      .ok (.boolean ((c : Int) == target)) := by
    rw [Expr.eval]
    · rw [hc1, ht1]; with_unfolding_all rfl
    all_goals intro h; cases h
  let oh : ℝ := if (c : Int) = target then 1 else 0
  have hoh_eval : Expr.eval f1 (.conditional (.decimal "1.0")
      (.binary .eq (.ident `c) (.ident `target)) (.decimal "0.0")) =
      .ok (.float .real (some oh)) := by
    rw [Expr.eval, hcmp]
    by_cases heq : (c : Int) = target
    · simp only [heq, beq_self_eq_true, oh, ↓reduceIte, eval_dec_1_0 f1 R hfl1]
      with_unfolding_all rfl
    · have hbeq : ((c : Int) == target) = false := beq_false_of_ne heq
      simp only [hbeq, heq, oh, ↓reduceIte, eval_dec_0_0 f1 R hfl1]
      with_unfolding_all rfl
  let f2 : Expr.Frame := { f1 with names := (`one_hot, .float .fp32 (some oh)) :: f1.names }
  have hstep2 : Expr.step f1 (.assign (.variable `one_hot)
      (.conditional (.decimal "1.0") (.binary .eq (.ident `c) (.ident `target)) (.decimal "0.0"))) =
      .ok f2 := by
    unfold Expr.step; dsimp only; rw [hoh_eval]; with_unfolding_all rfl
  -- Step 3: dx_f[c] = ((prob - one_hot) * scale) if is_active else 0.0
  have hfl2 : f2.floats = some (.real R) := rfl
  have hc2 : Expr.eval f2 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  have haddr : ({ fragAddr cta `dx_f 0 with offset := (fragAddr cta `dx_f 0).offset + c } : Addr) =
      fragAddr cta `dx_f c := by simp [fragAddr]
  cases isActive with
  | false =>
    have hrhs : Expr.eval f2 (.conditional
        (.binary .mul (.binary .sub (.ident `prob) (.ident `one_hot)) (.ident `scale))
        (.ident `is_active) (.decimal "0.0")) = .ok (.float .real (some 0)) := by
      rw [Expr.eval]
      have hact : Expr.eval f2 (.ident `is_active) = .ok (.boolean false) := by
        rw [Expr.eval]; rfl
      rw [hact]
      have h0 := eval_dec_0_0 f2 R hfl2
      simp only [Bind.bind, Except.bind, h0]
      with_unfolding_all rfl
    have hstep3 := step_store_1d_fp32 f2 R `dx_f (fragAddr cta `dx_f 0) v c .real 0 hc hfl2 rfl
      hc2 hrhs
    have hsp : (fragAddr cta `dx_f 0).space = .fragment cta := rfl
    rw [haddr, hsp, storeCell_frag_exact R cta .real (Or.inr rfl)] at hstep3
    refine ⟨{ f2 with memory := s.putCell (fragAddr cta `dx_f c) (.of .fp32 (some 0)) }, ?_, by simp⟩
    change bwdLoopBody.foldlM Expr.step f0 = _
    simp only [bwdLoopBody, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
      Pure.pure, Except.pure, hstep1, hstep2, hstep3]
    rfl
  | true =>
    have hprob2 : Expr.eval f2 (.ident `prob) = .ok (.float .fp32 (some (Real.exp (xVal - lse)))) := by
      rw [Expr.eval]; rfl
    have hoh2 : Expr.eval f2 (.ident `one_hot) = .ok (.float .fp32 (some oh)) := by
      rw [Expr.eval]; rfl
    have hsc2 : Expr.eval f2 (.ident `scale) = .ok (.float .fp32 (some scale)) := by
      rw [Expr.eval]; rfl
    have hdiff : Expr.eval f2 (.binary .sub (.ident `prob) (.ident `one_hot)) =
        .ok (.float .fp32 (some (Real.exp (xVal - lse) - oh))) := by
      rw [Expr.eval]
      · rw [hprob2, hoh2]; with_unfolding_all rfl
      all_goals intro h; cases h
    have hprod : Expr.eval f2 (.binary .mul (.binary .sub (.ident `prob) (.ident `one_hot))
        (.ident `scale)) = .ok (.float .fp32 (some ((Real.exp (xVal - lse) - oh) * scale))) := by
      rw [Expr.eval]
      · rw [hdiff, hsc2]; with_unfolding_all rfl
      all_goals intro h; cases h
    have hrhs : Expr.eval f2 (.conditional
        (.binary .mul (.binary .sub (.ident `prob) (.ident `one_hot)) (.ident `scale))
        (.ident `is_active) (.decimal "0.0")) =
        .ok (.float .fp32 (some ((Real.exp (xVal - lse) - oh) * scale))) := by
      rw [Expr.eval]
      have hact : Expr.eval f2 (.ident `is_active) = .ok (.boolean true) := by
        rw [Expr.eval]; rfl
      rw [hact]
      simp only [Bind.bind, Except.bind, hprod]
      with_unfolding_all rfl
    have hstep3 := step_store_1d_fp32 f2 R `dx_f (fragAddr cta `dx_f 0) v c .fp32
      ((Real.exp (xVal - lse) - oh) * scale) hc hfl2 rfl hc2 hrhs
    have hsp : (fragAddr cta `dx_f 0).space = .fragment cta := rfl
    rw [haddr, hsp, storeCell_frag_exact R cta .fp32 (Or.inl rfl)] at hstep3
    refine ⟨{ f2 with memory := (s.putCell (fragAddr cta `dx_f c)
        (.of .fp32 (some ((Real.exp (xVal - lse) - oh) * scale)))) }, ?_, by simp [oh]⟩
    change bwdLoopBody.foldlM Expr.step f0 = _
    simp only [bwdLoopBody, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
      Pure.pure, Except.pure, hstep1, hstep2, hstep3]
    rfl

/-- A5.7 `Segment` for iteration `is = [c]` of `bwdParallelLoop v`, running `bwdLoopBody`. -/
def bwdIter (R : RoundingModel) (cta : Cta) (v : Nat)
    (target : Int) (lse scale : ℝ) (isActive : Bool) (a : Agent) (is : List Nat) : Segment :=
  let c := is.headD 0
  putCellSegment a
    {fragAddr cta `x_f c, globalAddr `Consts 0}
    (fragAddr cta `dx_f c)
    (fun σ =>
      match bwdLoopBody.foldlM Expr.step (bwdLoopFrame R cta v c target lse scale isActive σ) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `dx_f c))
      | .error _ => none)

open private Expr.assign Expr.lookupView Expr.integer from VeriTile.TileLang.DSL.Expr in
private theorem bwdIter_compute_eq (R : RoundingModel) (cta : Cta) (v c : Nat)
    (target : Int) (lse scale : ℝ) (isActive : Bool) (σ₁ σ₂ : DistState)
    (hag : DistState.AgreesOn {fragAddr cta `x_f c, globalAddr `Consts 0} σ₁ σ₂) :
    (match bwdLoopBody.foldlM Expr.step (bwdLoopFrame R cta v c target lse scale isActive σ₁) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `dx_f c))
      | .error _ => none) =
    (match bwdLoopBody.foldlM Expr.step (bwdLoopFrame R cta v c target lse scale isActive σ₂) with
      | .ok f' => some (f'.memory.cell (fragAddr cta `dx_f c))
      | .error _ => none) := by
  have hx : σ₁.cell (fragAddr cta `x_f c) = σ₂.cell (fragAddr cta `x_f c) := hag _ (by simp)
  have hc0 : σ₁.cell (globalAddr `Consts 0) = σ₂.cell (globalAddr `Consts 0) := hag _ (by simp)
  let f1 := bwdLoopFrame R cta v c target lse scale isActive σ₁
  let f2 := bwdLoopFrame R cta v c target lse scale isActive σ₂
  have hc1 : Expr.eval f1 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  have hc2 : Expr.eval f2 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
  by_cases hc : c < v
  · have hsub_x := eval_1d_mem_congr f1 f2 `x_f (fragAddr cta `x_f 0) v c .fp32 false (.ident `c)
      rfl rfl hc rfl hc1 hc2 (by simpa [f1, f2, bwdLoopFrame, fragAddr] using hx)
    have hsub_c := eval_1d_mem_congr f1 f2 `Consts (globalAddr `Consts 0) 2 0 .fp32 false (.integer 0)
      rfl rfl (by decide) rfl (eval_int_lit f1 0 (by decide)) (eval_int_lit f2 0 (by decide))
      (by simpa [f1, f2, bwdLoopFrame, globalAddr] using hc0)
    have hlse_eq : Expr.eval f1 (.ident `lse) = Expr.eval f2 (.ident `lse) :=
      eval_ident_congr `lse rfl
    have hprob_eq : Expr.eval f1 (.call `T.exp2 [.pos (.binary .mul
        (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
        (.index `Consts [.atIndex (.integer 0)]))]) =
      Expr.eval f2 (.call `T.exp2 [.pos (.binary .mul
        (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
        (.index `Consts [.atIndex (.integer 0)]))]) :=
      eval_exp2_congr rfl (eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl
        (eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl hsub_x hlse_eq) hsub_c)
    change (match bwdLoopBody.foldlM Expr.step f1 with | .ok f' => _ | .error _ => none) =
      (match bwdLoopBody.foldlM Expr.step f2 with | .ok f' => _ | .error _ => none)
    simp only [bwdLoopBody, List.foldlM_cons, List.foldlM_nil, Expr.step, hprob_eq,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
    cases Expr.eval f2 (.call `T.exp2 [.pos (.binary .mul
        (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
        (.index `Consts [.atIndex (.integer 0)]))]) with
    | error _ => rfl
    | ok pv =>
      dsimp only
      rcases assign_var_cases (f1 := f1) (f2 := f2) `prob pv rfl rfl
          (by simp [f2, bwdLoopFrame]) rfl with
        ⟨err, he1, he2⟩ | ⟨v1, ha1, ha2⟩
      · rw [he1, he2]
      · rw [ha1, ha2]
        dsimp only
        have hoh_mem : Expr.eval { f2 with names := (`prob, v1) :: f2.names }
            (.conditional (.decimal "1.0") (.binary .eq (.ident `c) (.ident `target)) (.decimal "0.0")) =
          Expr.eval { f1 with names := (`prob, v1) :: f1.names }
            (.conditional (.decimal "1.0") (.binary .eq (.ident `c) (.ident `target)) (.decimal "0.0")) :=
          eval_cond_congr (eval_decimal_congr "1.0" rfl)
            (eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl
              (eval_ident_congr `c rfl) (eval_ident_congr `target rfl))
            (eval_decimal_congr "0.0" rfl)
        rw [hoh_mem]
        cases Expr.eval { f1 with names := (`prob, v1) :: f1.names }
            (.conditional (.decimal "1.0") (.binary .eq (.ident `c) (.ident `target)) (.decimal "0.0")) with
        | error _ => rfl
        | ok ov =>
          dsimp only
          let m1 : Expr.Frame := { f1 with names := (`prob, v1) :: f1.names }
          let m2 : Expr.Frame := { f2 with names := (`prob, v1) :: f2.names }
          rcases assign_var_cases (f1 := m1) (f2 := m2) `one_hot ov rfl rfl
              (by simp [m2, f2, bwdLoopFrame]) rfl with
            ⟨err, he1', he2'⟩ | ⟨v2, ha1', ha2'⟩
          · dsimp only [m1, m2] at he1' he2'; rw [he1', he2']
          · dsimp only [m1, m2] at ha1' ha2'; rw [ha1', ha2']
            dsimp only
            let g1 : Expr.Frame := { m1 with names := (`one_hot, v2) :: m1.names }
            let g2 : Expr.Frame := { m2 with names := (`one_hot, v2) :: m2.names }
            have hrhs_mem : Expr.eval g2
                (.conditional
                  (.binary .mul (.binary .sub (.ident `prob) (.ident `one_hot)) (.ident `scale))
                  (.ident `is_active) (.decimal "0.0")) =
              Expr.eval g1
                (.conditional
                  (.binary .mul (.binary .sub (.ident `prob) (.ident `one_hot)) (.ident `scale))
                  (.ident `is_active) (.decimal "0.0")) :=
              eval_cond_congr
                (eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl
                  (eval_binary_congr (by intro h; cases h) (by intro h; cases h) rfl
                    (eval_ident_congr `prob rfl) (eval_ident_congr `one_hot rfl))
                  (eval_ident_congr `scale rfl))
                (eval_ident_congr `is_active rfl)
                (eval_decimal_congr "0.0" rfl)
            dsimp only [g1, g2, m1, m2] at hrhs_mem
            rw [hrhs_mem]
            cases Expr.eval { f1 with names := (`one_hot, v2) :: (`prob, v1) :: f1.names }
                (.conditional
                  (.binary .mul (.binary .sub (.ident `prob) (.ident `one_hot)) (.ident `scale))
                  (.ident `is_active) (.decimal "0.0")) with
            | error _ => rfl
            | ok rv =>
              dsimp only
              have haddr : ({ fragAddr cta `dx_f 0 with offset := (fragAddr cta `dx_f 0).offset + c } : Addr) =
                  fragAddr cta `dx_f c := by simp [fragAddr]
              have hgc1 : Expr.eval g1 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
              have hgc2 : Expr.eval g2 (.ident `c) = .ok (.integer c) := by rw [Expr.eval]; rfl
              have hcon := assign_1d_fp32_mem_congr g1 g2 `dx_f (fragAddr cta `dx_f 0) v c
                (.ident `c) rv rfl rfl hc rfl hgc1 hgc2
              rw [haddr] at hcon
              dsimp only [g1, g2, m1, m2] at hcon
              cases h1 : Expr.assign { f1 with names := (`one_hot, v2) :: (`prob, v1) :: f1.names }
                  (.index `dx_f [.atIndex (.ident `c)]) rv <;>
                cases h2 : Expr.assign { f2 with names := (`one_hot, v2) :: (`prob, v1) :: f2.names }
                  (.index `dx_f [.atIndex (.ident `c)]) rv <;>
                simp_all
  · have hfail : ∀ σ, bwdLoopBody.foldlM Expr.step
        (bwdLoopFrame R cta v c target lse scale isActive σ) =
        .error "element index outside region" := by
      intro σ
      have hnot : ¬((c : Int) < (v : Int)) := by omega
      have hsel : (fragVecRegion cta `x_f v).select [.point (c : Int)] =
          .error "element index outside region" := by
        unfold Expr.Region.select fragVecRegion
        simp [hnot, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hx_err : Expr.eval (bwdLoopFrame R cta v c target lse scale isActive σ)
          (.index `x_f [.atIndex (.ident `c)]) = .error "element index outside region" := by
        rw [Expr.eval]
        have hc_ev : Expr.eval (bwdLoopFrame R cta v c target lse scale isActive σ) (.ident `c) =
            .ok (.integer c) := by rw [Expr.eval]; rfl
        simp only [Expr.lookupView, Expr.subscripts, Expr.integer, hc_ev,
          show (bwdLoopFrame R cta v c target lse scale isActive σ).names.lookup `x_f =
            some (.region (fragVecRegion cta `x_f v)) from rfl,
          hsel, Bind.bind, Except.bind, Pure.pure, Except.pure]
      have hsub_err : Expr.eval (bwdLoopFrame R cta v c target lse scale isActive σ)
          (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse)) =
          .error "element index outside region" := by
        rw [Expr.eval, hx_err]; rfl
        all_goals intro h; cases h
      have hmul_err : Expr.eval (bwdLoopFrame R cta v c target lse scale isActive σ)
          (.binary .mul (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
            (.index `Consts [.atIndex (.integer 0)])) =
          .error "element index outside region" := by
        rw [Expr.eval, hsub_err]; rfl
        all_goals intro h; cases h
      have hexp_err : Expr.eval (bwdLoopFrame R cta v c target lse scale isActive σ)
          (.call `T.exp2 [.pos (.binary .mul
            (.binary .sub (.index `x_f [.atIndex (.ident `c)]) (.ident `lse))
            (.index `Consts [.atIndex (.integer 0)]))]) =
          .error "element index outside region" := by
        rw [Expr.eval, hmul_err]; rfl
      simp only [bwdLoopBody, List.foldlM_cons, Expr.step, hexp_err, Bind.bind, Except.bind]
    rw [hfail σ₁, hfail σ₂]

/-- Signed A5.7 `ParallelObligation.Holds` for `bwdParallelLoop v`. -/
theorem bwdParallelLoop_holds (R : RoundingModel) (cta : Cta) (v : Nat)
    (target : Int) (lse scale : ℝ) (isActive : Bool)
    (assign : List Nat → Agent) (hAssign : ∀ is, (assign is).cta? = some cta) (σ : DistState) :
    (bwdParallelLoop v).Holds (fun is => bwdIter R cta v target lse scale isActive (assign is) is) σ := by
  refine ⟨(List.range v).map fun c => [c], parallel_iterations_1d v bwdLoopBody, ?_⟩
  refine ⟨List.Nodup.map (fun _ _ h => List.cons.inj h |>.1) List.nodup_range, ?_, ?_, ?_⟩
  · intro is _
    exact putCellSegment_footprintSound (hAssign is) _
      (visible_frag_of_cta (hAssign is) `dx_f (is.headD 0)) _
      (bwdIter_compute_eq R cta v (is.headD 0) target lse scale isActive)
  · intro is₁ h₁ is₂ h₂ hne
    obtain ⟨c₁, _, rfl⟩ := List.mem_map.1 h₁
    obtain ⟨c₂, _, rfl⟩ := List.mem_map.1 h₂
    have hcne : c₁ ≠ c₂ := fun h => hne (by rw [h])
    show Disjoint {fragAddr cta `dx_f c₁}
      ({fragAddr cta `x_f c₂, globalAddr `Consts 0} ∪ {fragAddr cta `dx_f c₂})
    have h1 : fragAddr cta `dx_f c₁ ≠ fragAddr cta `x_f c₂ :=
      fragAddr_ne_of_name (by discharge_name_ne)
    have h2 : fragAddr cta `dx_f c₁ ≠ globalAddr `Consts 0 :=
      fragAddr_ne_globalAddr cta `dx_f `Consts c₁ 0
    have h3 : fragAddr cta `dx_f c₁ ≠ fragAddr cta `dx_f c₂ :=
      fragAddr_ne_of_offset hcne
    simp [h1, h2, h3]
  · intro _ _ _ _ _
    exact Or.inr ⟨putCellSegment_keepsLocal _ _ _ _, putCellSegment_keepsLocal _ _ _ _⟩

/-- Applying signed A5.7 `ParallelObligation.parallel_eq_sequential`: running `bwdParallelLoop v`
in ANY permutation `order` writes `dx_f[c]` for every `c : Fin v` and preserves all other cells. -/
theorem bwdParallelLoop_perm_correct (R : RoundingModel) (cta : Cta) {v : Nat}
    (target : Int) (lse scale : ℝ) (isActive : Bool)
    (assign : List Nat → Agent) (hAssign : ∀ is, (assign is).cta? = some cta)
    (order : List (List Nat)) (hperm : order.Perm ((List.range v).map fun c => [c]))
    (σ : DistState) (x : Row v)
    (hx : ∀ c : Fin v, σ.cell (fragAddr cta `x_f c.val) = .of .fp32 (some (x c)))
    (hc0 : σ.cell (globalAddr `Consts 0) = .of .fp32 (some log2e)) :
    ∃ σ', Parallel.runAll
        (order.map fun is => bwdIter R cta v target lse scale isActive (assign is) is) σ = some σ' ∧
      (∀ c : Fin v, σ'.cell (fragAddr cta `dx_f c.val) =
        .of .fp32 (some (if isActive then
          (Real.exp (x c - lse) - if (c.val : Int) = target then 1 else 0) * scale else 0))) ∧
      (∀ p, (∀ c : Fin v, p ≠ fragAddr cta `dx_f c.val) → σ'.cell p = σ.cell p) := by
  obtain ⟨idx, hidx, hpar⟩ := ParallelObligation.parallel_eq_sequential (bwdParallelLoop v)
    (bwdIter R cta v target lse scale isActive) assign (.cta cta)
    (bwdParallelLoop_holds R cta v target lse scale isActive assign hAssign σ)
  rw [bwdParallelLoop, parallel_iterations_1d, Option.some.injEq] at hidx
  subst hidx
  rw [hpar (fun _ _ => rfl) order hperm]
  suffices hpref : ∀ (k : Nat) (hk : k ≤ v),
      ∃ σ', Parallel.runAll (((List.range k).map fun c => [c]).map
          (bwdIter R cta v target lse scale isActive (.cta cta))) σ = some σ' ∧
        (∀ (c : Fin v), c.val < k →
          σ'.cell (fragAddr cta `dx_f c.val) =
            .of .fp32 (some (if isActive then
              (Real.exp (x c - lse) - if (c.val : Int) = target then 1 else 0) * scale else 0))) ∧
        (∀ p, (∀ (c : Fin v), c.val < k → p ≠ fragAddr cta `dx_f c.val) → σ'.cell p = σ.cell p) by
    obtain ⟨σ', hrun, hdx, hfr⟩ := hpref v le_rfl
    exact ⟨σ', hrun, fun c => hdx c c.isLt, fun p hp => hfr p fun c _ => hp c⟩
  intro k
  induction k with
  | zero => intro _; exact ⟨σ, rfl, fun c hc => by omega, fun _ _ => rfl⟩
  | succ k ih =>
    intro hk
    obtain ⟨σk, hrun_k, hdx_k, hfr_k⟩ := ih (Nat.le_of_succ_le hk)
    have hrun_append : ∀ l₁ l₂ s,
        Parallel.runAll (l₁ ++ l₂) s = (Parallel.runAll l₁ s).bind (Parallel.runAll l₂) := by
      intro l₁ l₂
      induction l₁ with
      | nil => intro s; rfl
      | cons a t ihl =>
        intro s
        simp only [List.cons_append, Parallel.runAll]
        cases a.run s with
        | none => rfl
        | some s' => exact ihl s'
    rw [List.range_succ, List.map_append, List.map_singleton, List.map_append, List.map_singleton,
      hrun_append, hrun_k, Option.bind_some]
    have hxk : σk.cell (fragAddr cta `x_f k) = .of .fp32 (some (x ⟨k, hk⟩)) := by
      rw [hfr_k _ fun c _ => fragAddr_ne_of_name (by discharge_name_ne)]
      exact hx ⟨k, hk⟩
    have hc0k : σk.cell (globalAddr `Consts 0) = .of .fp32 (some log2e) := by
      rw [hfr_k _ fun c _ => globalAddr_ne_fragAddr cta `Consts `dx_f 0 c.val]
      exact hc0
    obtain ⟨f', hstep, hfmem⟩ := bwdLoopBody_step R cta hk target lse scale isActive σk
      (x ⟨k, hk⟩) hxk hc0k
    have hiter : (bwdIter R cta v target lse scale isActive (.cta cta) [k]).run σk =
        some (σk.putCell (fragAddr cta `dx_f k)
          (.of .fp32 (some (if isActive then
            (Real.exp (x ⟨k, hk⟩ - lse) - if (k : Int) = target then 1 else 0) * scale else 0)))) := by
      simp [bwdIter, putCellSegment, hstep, hfmem, DistState.cell_putCell]
    refine ⟨σk.putCell (fragAddr cta `dx_f k)
        (.of .fp32 (some (if isActive then
          (Real.exp (x ⟨k, hk⟩ - lse) - if (k : Int) = target then 1 else 0) * scale else 0))),
      by simp [Parallel.runAll, hiter], ?_, ?_⟩
    · intro c hc
      by_cases hck : c.val = k
      · have hceq : c = ⟨k, hk⟩ := Fin.ext hck
        subst hceq
        simp [DistState.cell_putCell]
      · have hlt : c.val < k := by omega
        rw [DistState.cell_putCell_ne _ (fragAddr_ne_of_offset hck)]
        exact hdx_k c hlt
    · intro p hp
      rw [DistState.cell_putCell_ne _ (hp ⟨k, hk⟩ (Nat.lt_succ_self k))]
      exact hfr_k p fun c hc => hp c (Nat.lt_succ_of_lt hc)

/-! ### Stage 1 (`cross_entropy_row_fwd`): per-CTA and whole-grid correctness -/

/-- Exact buffer environment of CTA `i` in `rowFwdBound n v`. -/
def rowFwdNames (cta : Cta) (n v i : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`i, .integer i),
   (`Logits, .region (globalMatRegion `Logits n v)),
   (`Targets, .region (globalVecRegion `Targets n .int true)),
   (`Consts, .region (globalVecRegion `Consts 2)),
   (`Active, .region (globalVecRegion `Active n)),
   (`Lse, .region (globalVecRegion `Lse n)),
   (`RowLoss, .region (globalVecRegion `RowLoss n)),
   (`x_f, .region (fragVecRegion cta `x_f v)),
   (`e_f, .region (fragVecRegion cta `e_f v)),
   (`y_f, .region (fragVecRegion cta `y_f v)),
   (`m_f, .region (fragVecRegion cta `m_f 1)),
   (`s_f, .region (fragVecRegion cta `s_f 1)),
   (`yv_f, .region (fragVecRegion cta `yv_f 1))]

/-- Exact `Expr.step` execution of `rowFwdEpilogue` for CTA `i`. -/
theorem rowFwdEpilogue_eval (R : RoundingModel) (cta : Cta) {n v i : Nat} (hi : i < n)
    (s : DistState) (sVal mVal yvVal : ℝ) (target : Int)
    (hlo : -(2 ^ 63 : Int) ≤ target) (hhi : target < 2 ^ 63)
    (hs : s.cell (fragAddr cta `s_f 0) = .of .fp32 (some sVal))
    (hm : s.cell (fragAddr cta `m_f 0) = .of .fp32 (some mVal))
    (hyv : s.cell (fragAddr cta `yv_f 0) = .of .fp32 (some yvVal))
    (hc1 : s.cell (globalAddr `Consts 1) = .of .fp32 (some ln2))
    (ht : s.cell (globalAddr `Targets i) = .of .int target) :
    let f0 : Expr.Frame :=
      { memory := s, names := rowFwdNames cta n v i,
        fixed := [`Logits, `Targets, `Consts, `Active, `Lse, `RowLoss,
          `x_f, `e_f, `y_f, `m_f, `s_f, `yv_f, `i],
        floats := some (.real R) }
    let lseVal := Real.log sVal + mVal
    let isAct : Bool := decide (target ≠ -1)
    let s1 := s.putCell (globalAddr `Lse i) (Expr.storeCell R (.global 0) .fp32 .fp32 (some lseVal))
    let s2 := s1.putCell (globalAddr `RowLoss i)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (if isAct then lseVal - yvVal else 0)))
    let s3 := s2.putCell (globalAddr `Active i)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (if isAct then 1 else 0)))
    ∃ f', rowFwdEpilogue.foldlM Expr.step f0 = .ok f' ∧ f'.memory = s3 := by
  intro f0 lseVal isAct s1 s2 s3
  have hfl0 : f0.floats = some (.real R) := rfl
  -- Step 1: lse = T.log2(s_f[0]) * Consts[1] + m_f[0]
  have hs_eval : Expr.eval f0 (.index `s_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some sVal)) :=
    eval_1d_fp32 f0 R `s_f (fragAddr cta `s_f 0) 1 0 sVal (by decide) hfl0 rfl
      (eval_int_lit f0 0 (by decide)) (by simpa [fragAddr] using hs)
  have hc1_eval : Expr.eval f0 (.index `Consts [.atIndex (.integer 1)]) = .ok (.float .fp32 (some ln2)) :=
    eval_1d_fp32 f0 R `Consts (globalAddr `Consts 0) 2 1 ln2 (by decide) hfl0 rfl
      (eval_int_lit f0 1 (by decide)) (by simpa [globalAddr] using hc1)
  have hm_eval : Expr.eval f0 (.index `m_f [.atIndex (.integer 0)]) = .ok (.float .fp32 (some mVal)) :=
    eval_1d_fp32 f0 R `m_f (fragAddr cta `m_f 0) 1 0 mVal (by decide) hfl0 rfl
      (eval_int_lit f0 0 (by decide)) (by simpa [fragAddr] using hm)
  have hlog2 : Expr.eval f0 (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])]) =
      .ok (.float .fp32 (some (Real.log sVal / Real.log 2))) := by
    rw [Expr.eval]
    rw [hs_eval]; with_unfolding_all rfl
  have hmul : Expr.eval f0 (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])])
      (.index `Consts [.atIndex (.integer 1)])) = .ok (.float .fp32 (some (Real.log sVal))) := by
    rw [Expr.eval]
    · rw [hlog2, hc1_eval]
      simp only [hfl0, Bind.bind, Except.bind]
      change Except.ok (Expr.Scalar.float .fp32 (some ((Real.log sVal / Real.log 2) * ln2))) = _
      rw [log2_mul_ln2]
    all_goals intro h; cases h
  have hlse : Expr.eval f0 (.binary .add
      (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])])
        (.index `Consts [.atIndex (.integer 1)]))
      (.index `m_f [.atIndex (.integer 0)])) = .ok (.float .fp32 (some lseVal)) := by
    rw [Expr.eval]
    · rw [hmul, hm_eval]; with_unfolding_all rfl
    all_goals intro h; cases h
  let f1 : Expr.Frame := { f0 with names := (`lse, .float .fp32 (some lseVal)) :: f0.names }
  have hst1 : Expr.step f0 (.assign (.variable `lse)
      (.binary .add
        (.binary .mul (.call `T.log2 [.pos (.index `s_f [.atIndex (.integer 0)])])
          (.index `Consts [.atIndex (.integer 1)]))
        (.index `m_f [.atIndex (.integer 0)]))) = .ok f1 := by
    unfold Expr.step; dsimp only; rw [hlse]; with_unfolding_all rfl
  -- Step 2: is_active = Targets[i] != -1
  have hi1 : Expr.eval f1 (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  have ht1 : Expr.eval f1 (.index `Targets [.atIndex (.ident `i)]) = .ok (.int64 target) :=
    eval_1d_int64 f1 `Targets (globalAddr `Targets 0) n i target hi rfl hi1
      (by simpa [globalAddr] using ht) hlo hhi
  have hneg1 : Expr.eval f1 (.neg (.integer 1)) = .ok (.integer (-1)) := by
    rw [Expr.eval]
    · rw [eval_int_lit f1 1 (by decide)]; with_unfolding_all rfl
    · intro d h; cases h
  have hne1 : Expr.eval f1 (.binary .ne (.index `Targets [.atIndex (.ident `i)]) (.neg (.integer 1))) =
      .ok (.boolean isAct) := by
    rw [Expr.eval]
    · rw [ht1, hneg1]
      change Except.ok (Expr.Scalar.boolean (target != -1)) = Except.ok (.boolean (decide (target ≠ -1)))
      by_cases h : target = -1 <;> simp [h]
    all_goals intro h; cases h
  let f2 : Expr.Frame := { f1 with names := (`is_active, .boolean isAct) :: f1.names }
  have hst2 : Expr.step f1 (.assign (.variable `is_active)
      (.binary .ne (.index `Targets [.atIndex (.ident `i)]) (.neg (.integer 1)))) = .ok f2 := by
    unfold Expr.step; dsimp only; rw [hne1]; with_unfolding_all rfl
  -- Step 3: Lse[i] = lse
  have hfl2 : f2.floats = some (.real R) := rfl
  have hi2 : Expr.eval f2 (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  have hlse2 : Expr.eval f2 (.ident `lse) = .ok (.float .fp32 (some lseVal)) := by
    rw [Expr.eval]; rfl
  have haddr_lse : ({ globalAddr `Lse 0 with offset := (globalAddr `Lse 0).offset + i } : Addr) =
      globalAddr `Lse i := by simp [globalAddr]
  let f3 : Expr.Frame := { f2 with memory := s1 }
  have hst3 : Expr.step f2 (.assign (.index `Lse [.atIndex (.ident `i)]) (.ident `lse)) =
      .ok f3 := by
    simpa [haddr_lse, f3, s1] using
      step_store_1d_fp32 f2 R `Lse (globalAddr `Lse 0) n i .fp32 lseVal hi hfl2 rfl hi2 hlse2
  -- Step 4: RowLoss[i] = (lse - yv_f[0]) if is_active else 0.0
  have hfl3 : f3.floats = some (.real R) := rfl
  have hi3 : Expr.eval f3 (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  have haddr_rl : ({ globalAddr `RowLoss 0 with offset := (globalAddr `RowLoss 0).offset + i } : Addr) =
      globalAddr `RowLoss i := by simp [globalAddr]
  have hyv3 : s1.cell (fragAddr cta `yv_f 0) = .of .fp32 (some yvVal) := by
    rw [DistState.cell_putCell_ne _ (fragAddr_ne_globalAddr cta `yv_f `Lse 0 i)]
    exact hyv
  let f4 : Expr.Frame := { f3 with memory := s2 }
  have hst4 : Expr.step f3 (.assign (.index `RowLoss [.atIndex (.ident `i)])
      (.conditional (.binary .sub (.ident `lse) (.index `yv_f [.atIndex (.integer 0)]))
        (.ident `is_active) (.decimal "0.0"))) = .ok f4 := by
    cases hact : isAct with
    | false =>
      have hrhs : Expr.eval f3 (.conditional
          (.binary .sub (.ident `lse) (.index `yv_f [.atIndex (.integer 0)]))
          (.ident `is_active) (.decimal "0.0")) = .ok (.float .real (some 0)) := by
        rw [Expr.eval]
        have ha : Expr.eval f3 (.ident `is_active) = .ok (.boolean false) := by
          rw [Expr.eval]; simp [f3, f2, hact]; rfl
        rw [ha]
        have h0 := eval_dec_0_0 f3 R hfl3
        simp only [Bind.bind, Except.bind, h0]; with_unfolding_all rfl
      have h := step_store_1d_fp32 f3 R `RowLoss (globalAddr `RowLoss 0) n i .real 0 hi hfl3 rfl hi3 hrhs
      simpa [haddr_rl, f4, s2, hact, Expr.storeCell] using h
    | true =>
      have hlse3 : Expr.eval f3 (.ident `lse) = .ok (.float .fp32 (some lseVal)) := by
        rw [Expr.eval]; rfl
      have hyv_eval : Expr.eval f3 (.index `yv_f [.atIndex (.integer 0)]) =
          .ok (.float .fp32 (some yvVal)) :=
        eval_1d_fp32 f3 R `yv_f (fragAddr cta `yv_f 0) 1 0 yvVal (by decide) hfl3 rfl
          (eval_int_lit f3 0 (by decide)) (by simpa [fragAddr] using hyv3)
      have hdiff : Expr.eval f3 (.binary .sub (.ident `lse) (.index `yv_f [.atIndex (.integer 0)])) =
          .ok (.float .fp32 (some (lseVal - yvVal))) := by
        rw [Expr.eval]
        · rw [hlse3, hyv_eval]; with_unfolding_all rfl
        all_goals intro h; cases h
      have hrhs : Expr.eval f3 (.conditional
          (.binary .sub (.ident `lse) (.index `yv_f [.atIndex (.integer 0)]))
          (.ident `is_active) (.decimal "0.0")) = .ok (.float .fp32 (some (lseVal - yvVal))) := by
        rw [Expr.eval]
        have ha : Expr.eval f3 (.ident `is_active) = .ok (.boolean true) := by
          rw [Expr.eval]; simp [f3, f2, hact]; rfl
        rw [ha]
        simp only [Bind.bind, Except.bind, hdiff]; with_unfolding_all rfl
      have h := step_store_1d_fp32 f3 R `RowLoss (globalAddr `RowLoss 0) n i .fp32 (lseVal - yvVal)
        hi hfl3 rfl hi3 hrhs
      simpa [haddr_rl, f4, s2, hact] using h
  -- Step 5: Active[i] = 1.0 if is_active else 0.0
  have hfl4 : f4.floats = some (.real R) := rfl
  have hi4 : Expr.eval f4 (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  have haddr_act : ({ globalAddr `Active 0 with offset := (globalAddr `Active 0).offset + i } : Addr) =
      globalAddr `Active i := by simp [globalAddr]
  let f5 : Expr.Frame := { f4 with memory := s3 }
  have hst5 : Expr.step f4 (.assign (.index `Active [.atIndex (.ident `i)])
      (.conditional (.decimal "1.0") (.ident `is_active) (.decimal "0.0"))) =
      .ok f5 := by
    cases hact : isAct with
    | false =>
      have hrhs : Expr.eval f4 (.conditional (.decimal "1.0") (.ident `is_active) (.decimal "0.0")) =
          .ok (.float .real (some 0)) := by
        rw [Expr.eval]
        have ha : Expr.eval f4 (.ident `is_active) = .ok (.boolean false) := by
          rw [Expr.eval]; simp [f4, f3, f2, hact]; rfl
        rw [ha]
        have h0 := eval_dec_0_0 f4 R hfl4
        simp only [Bind.bind, Except.bind, h0]; with_unfolding_all rfl
      have h := step_store_1d_fp32 f4 R `Active (globalAddr `Active 0) n i .real 0 hi hfl4 rfl hi4 hrhs
      simpa [haddr_act, f5, s3, hact, Expr.storeCell] using h
    | true =>
      have hrhs : Expr.eval f4 (.conditional (.decimal "1.0") (.ident `is_active) (.decimal "0.0")) =
          .ok (.float .real (some 1)) := by
        rw [Expr.eval]
        have ha : Expr.eval f4 (.ident `is_active) = .ok (.boolean true) := by
          rw [Expr.eval]; simp [f4, f3, f2, hact]; rfl
        rw [ha]
        have h1 := eval_dec_1_0 f4 R hfl4
        simp only [Bind.bind, Except.bind, h1]; with_unfolding_all rfl
      have h := step_store_1d_fp32 f4 R `Active (globalAddr `Active 0) n i .real 1 hi hfl4 rfl hi4 hrhs
      simpa [haddr_act, f5, s3, hact, Expr.storeCell] using h
  refine ⟨f5, ?_, rfl⟩
  simp only [rowFwdEpilogue, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
    Pure.pure, Except.pure, hst1, hst2, hst3, hst4, hst5]

/-- Per-CTA Stage 1 (`rowFwdBound n v`) execution composing the exact quoted steps:
1. A5.2 `copyContract` (`T.copy(Logits[i, 0:V], x_f)`),
2. A5.5 `TileOpCall.run reduceLibrary` (`T.reduce_max(x_f, m_f, dim=0)`),
3. A5.7 `Parallel.runAll` (`for c in T.Parallel(V): e_f[c] = ...`) in order `ordExp`,
4. A5.5 `TileOpCall.run reduceLibrary` (`T.reduce_sum(e_f, s_f, dim=0)`),
5. A5.7 `Parallel.runAll` (`for c in T.Parallel(V): y_f[c] = ...`) in order `ordTgt`,
6. A5.5 `TileOpCall.run reduceLibrary` (`T.reduce_sum(y_f, yv_f, dim=0)`),
7. `rowFwdEpilogue.foldlM Expr.step` (writing `Lse[i]`, `RowLoss[i]`, `Active[i]`). -/
def execRowFwdCta (R : RoundingModel) (n v i : Nat)
    (assignExp assignTgt : List Nat → Agent)
    (ordExp ordTgt : List (List Nat)) (σ : DistState) : Option DistState :=
  let cta : Cta := ⟨0, [i]⟩
  let names := rowFwdNames cta n v i
  let callMax : TileOpCall :=
    ⟨`T.reduce_max, [(`buffer, some (.ident `x_f)), (`out, some (.ident `m_f)),
      (`dim, some (.integer 0)), (`clear, none)]⟩
  let callSumE : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident `e_f)), (`out, some (.ident `s_f)),
      (`dim, some (.integer 0)), (`clear, none)]⟩
  let callSumY : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident `y_f)), (`out, some (.ident `yv_f)),
      (`dim, some (.integer 0)), (`clear, none)]⟩
  do
    let s1 ← (copyContract R (.cta cta) (globalRowRegion `Logits v i)
      (fragVecRegion cta `x_f v)).run σ
    let s2 ← callMax.run reduceLibrary (.cta cta) names s1
    let s3 ← Parallel.runAll (ordExp.map fun is => rowExpIter R cta v (assignExp is) is) s2
    let s4 ← callSumE.run reduceLibrary (.cta cta) names s3
    let s5 ← Parallel.runAll (ordTgt.map fun is => rowTargetIter R cta n v i (assignTgt is) is) s4
    let s6 ← callSumY.run reduceLibrary (.cta cta) names s5
    let f0 : Expr.Frame :=
      { memory := s6, names := names,
        fixed := [`Logits, `Targets, `Consts, `Active, `Lse, `RowLoss,
          `x_f, `e_f, `y_f, `m_f, `s_f, `yv_f, `i],
        floats := some (.real R) }
    match rowFwdEpilogue.foldlM Expr.step f0 with
    | .ok f' => some f'.memory
    | .error _ => none

/-- **Headline Stage 1 (per-CTA).** For every `RoundingModel R`, `0 < v < 2^31`,
`TargetsValid v ignoreIndex targets`, any thread assignments within CTA `i`, and any
permutations `ordExp`, `ordTgt` of the two `T.Parallel(V)` loops, `execRowFwdCta`
succeeds, writes exact `Lse[i]`, `RowLoss[i]` (`maskedRowLoss`), and `Active[i]`,
and preserves every global cell outside `{Lse[i], RowLoss[i], Active[i]}` and every
other CTA's private memory. -/
theorem rowFwd_cta_eval (R : RoundingModel) {n v : Nat} (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (i : Fin n) (logits : Logits n v) (targets : Targets n)
    (hvalid : TargetsValid v ignoreIndex targets)
    (assignExp assignTgt : List Nat → Agent)
    (hAE : ∀ is, (assignExp is).cta? = some ⟨0, [i.val]⟩)
    (hAT : ∀ is, (assignTgt is).cta? = some ⟨0, [i.val]⟩)
    (ordExp ordTgt : List (List Nat))
    (hPExp : ordExp.Perm ((List.range v).map fun c => [c]))
    (hPTgt : ordTgt.Perm ((List.range v).map fun c => [c]))
    (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hConsts : ConstsMatches σ) :
    ∃ σ', execRowFwdCta R n v i.val assignExp assignTgt ordExp ordTgt σ = some σ' ∧
      σ'.cell (globalAddr `Lse i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (logSumExp (logits i))) ∧
      σ'.cell (globalAddr `RowLoss i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (maskedRowLoss ignoreIndex (logits i) (targets i))) ∧
      σ'.cell (globalAddr `Active i.val) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (if targets i ≠ ignoreIndex then 1 else 0)) ∧
      (∀ p, p ≠ globalAddr `Lse i.val → p ≠ globalAddr `RowLoss i.val →
        p ≠ globalAddr `Active i.val → p.space ≠ .fragment ⟨0, [i.val]⟩ →
        σ'.cell p = σ.cell p) := by
  let cta : Cta := ⟨0, [i.val]⟩
  -- Step 1: T.copy(Logits[i, 0:V], x_f)
  obtain ⟨s1, h1, hx1_raw, hfr1⟩ := copy_global_to_frag_spec R cta rfl
    (globalRowRegion `Logits v i.val) (fragVecRegion cta `x_f v) v
    rfl rfl rfl rfl rfl rfl rfl rfl σ
  have hx1 : ∀ c : Fin v, s1.cell (fragAddr cta `x_f c.val) = .of .fp32 (some (logits i c)) := by
    intro c
    have hcell := hLogits i c
    have hsrc : { (globalRowRegion `Logits v i.val).base with
        offset := (globalRowRegion `Logits v i.val).base.offset + c.val } =
        globalAddr `Logits (i.val * v + c.val) := rfl
    have hdst : { (fragVecRegion cta `x_f v).base with
        offset := (fragVecRegion cta `x_f v).base.offset + c.val } =
        fragAddr cta `x_f c.val := by simp [fragVecRegion, fragAddr]
    have hcopy := hx1_raw c.val c.isLt (by rw [hsrc, hcell]; rfl)
    rw [hdst, hsrc, hcell] at hcopy
    exact hcopy
  have hfr1' : ∀ p, p.space ≠ .fragment cta → s1.cell p = σ.cell p := fun p hp =>
    hfr1 p fun hm => hp (by
      rw [mem_cells_1d_iff _ v rfl] at hm
      obtain ⟨_, _, rfl⟩ := hm; rfl)
  -- Step 2: T.reduce_max(x_f, m_f, dim=0)
  let xFn : Nat → ℝ := fun j => if h : j < v then logits i ⟨j, h⟩ else 0
  obtain ⟨s2, mVal, h2, hm2, hfr2⟩ := reduceMax_frag_spec cta `x_f `m_f hv
    (rowFwdNames cta n v i.val) rfl rfl s1 xFn
    (fun j hj => by simpa [xFn, hj] using hx1 ⟨j, hj⟩)
  have hx2 : ∀ c : Fin v, s2.cell (fragAddr cta `x_f c.val) = .of .fp32 (some (logits i c)) := by
    intro c
    rw [hfr2 _ (fragAddr_ne_of_name (by discharge_name_ne))]
    exact hx1 c
  have hc0_2 : s2.cell (globalAddr `Consts 0) = .of .fp32 (some log2e) := by
    rw [hfr2 _ (globalAddr_ne_fragAddr cta `Consts `m_f 0 0), hfr1' _ (by simp [globalAddr])]
    exact hConsts.1
  -- Step 3: for c in T.Parallel(V): e_f[c] = exp(x_f[c] - m_f[0])
  obtain ⟨s3, h3, he3, hfr3⟩ := rowExpLoop_perm_correct R cta assignExp hAE ordExp hPExp s2
    (logits i) mVal hx2 hm2 hc0_2
  -- Step 4: T.reduce_sum(e_f, s_f, dim=0)
  let eFn : Nat → ℝ := fun j => if h : j < v then Real.exp (logits i ⟨j, h⟩ - mVal) else 0
  obtain ⟨s4, h4, hs4, hfr4⟩ := reduceSum_frag_spec cta `e_f `s_f hv
    (rowFwdNames cta n v i.val) rfl rfl s3 eFn
    (fun j hj => by simpa [eFn, hj] using he3 ⟨j, hj⟩)
  have hs4_val : (∑ j : Fin v, eFn j.val) = sumExp (fun c => logits i c - mVal) := by
    unfold sumExp
    refine Finset.sum_congr rfl fun c _ => ?_
    simp [eFn, c.isLt]
  rw [hs4_val] at hs4
  -- Step 5: for c in T.Parallel(V): y_f[c] = x_f[c] if c == Targets[i] else 0.0
  have hx4 : ∀ c : Fin v, s4.cell (fragAddr cta `x_f c.val) = .of .fp32 (some (logits i c)) := by
    intro c
    rw [hfr4 _ (fragAddr_ne_of_name (by discharge_name_ne)),
      hfr3 _ fun _ => fragAddr_ne_of_name (by discharge_name_ne)]
    exact hx2 c
  have ht4 : s4.cell (globalAddr `Targets i.val) = .of .int (targets i) := by
    rw [hfr4 _ (globalAddr_ne_fragAddr cta `Targets `s_f i.val 0),
      hfr3 _ fun c => globalAddr_ne_fragAddr cta `Targets `e_f i.val c.val,
      hfr2 _ (globalAddr_ne_fragAddr cta `Targets `m_f i.val 0),
      hfr1' _ (by simp [globalAddr])]
    exact hTargets i
  obtain ⟨hlo, hhi⟩ := target_in_int64 hv31 hvalid i
  obtain ⟨s5, h5, hy5, hfr5⟩ := rowTargetLoop_perm_correct R cta i.isLt assignTgt hAT ordTgt hPTgt
    s4 (logits i) (targets i) hlo hhi hx4 ht4
  -- Step 6: T.reduce_sum(y_f, yv_f, dim=0)
  let yFn : Nat → ℝ := fun j =>
    if h : j < v then (if (j : Int) = targets i then logits i ⟨j, h⟩ else 0) else 0
  obtain ⟨s6, h6, hyv6, hfr6⟩ := reduceSum_frag_spec cta `y_f `yv_f hv
    (rowFwdNames cta n v i.val) rfl rfl s5 yFn
    (fun j hj => by simpa [yFn, hj] using hy5 ⟨j, hj⟩)
  -- Gather cells for Step 7 (epilogue)
  have hs6 : s6.cell (fragAddr cta `s_f 0) = .of .fp32 (some (sumExp (fun c => logits i c - mVal))) := by
    rw [hfr6 _ (fragAddr_ne_of_name (by discharge_name_ne)),
      hfr5 _ fun _ => fragAddr_ne_of_name (by discharge_name_ne)]
    exact hs4
  have hm6 : s6.cell (fragAddr cta `m_f 0) = .of .fp32 (some mVal) := by
    rw [hfr6 _ (fragAddr_ne_of_name (by discharge_name_ne)),
      hfr5 _ fun _ => fragAddr_ne_of_name (by discharge_name_ne),
      hfr4 _ (fragAddr_ne_of_name (by discharge_name_ne)),
      hfr3 _ fun _ => fragAddr_ne_of_name (by discharge_name_ne)]
    exact hm2
  have hc1_6 : s6.cell (globalAddr `Consts 1) = .of .fp32 (some ln2) := by
    rw [hfr6 _ (globalAddr_ne_fragAddr cta `Consts `yv_f 1 0),
      hfr5 _ fun c => globalAddr_ne_fragAddr cta `Consts `y_f 1 c.val,
      hfr4 _ (globalAddr_ne_fragAddr cta `Consts `s_f 1 0),
      hfr3 _ fun c => globalAddr_ne_fragAddr cta `Consts `e_f 1 c.val,
      hfr2 _ (globalAddr_ne_fragAddr cta `Consts `m_f 1 0),
      hfr1' _ (by simp [globalAddr])]
    exact hConsts.2
  have ht6 : s6.cell (globalAddr `Targets i.val) = .of .int (targets i) := by
    rw [hfr6 _ (globalAddr_ne_fragAddr cta `Targets `yv_f i.val 0),
      hfr5 _ fun c => globalAddr_ne_fragAddr cta `Targets `y_f i.val c.val]
    exact ht4
  obtain ⟨f', h7, hfmem⟩ := rowFwdEpilogue_eval R cta (v := v) i.isLt s6
    (sumExp (fun c => logits i c - mVal)) mVal (∑ j : Fin v, yFn j.val) (targets i)
    hlo hhi hs6 hm6 hyv6 hc1_6 ht6
  -- Mathematical identities tying epilogue values to `Spec.lean`
  have hlse_eq : Real.log (sumExp (fun c => logits i c - mVal)) + mVal = logSumExp (logits i) :=
    logSumExp_shift hv (logits i) mVal
  have hrl_eq :
      (if decide (targets i ≠ -1) then
        (Real.log (sumExp (fun c => logits i c - mVal)) + mVal) - ∑ j : Fin v, yFn j.val
      else 0) = maskedRowLoss ignoreIndex (logits i) (targets i) := by
    rw [hlse_eq]
    by_cases hact : targets i = ignoreIndex
    · simp [hact, ignoreIndex, maskedRowLoss, targetIndex?_eq_none_of_ignore]
    · obtain ⟨k, hk_some, hk_eq⟩ := targetIndex?_isSome_of_valid hvalid hact
      have hsum_y : (∑ j : Fin v, yFn j.val) = logits i k := by
        have hcongr : (∑ j : Fin v, yFn j.val) =
            ∑ c : Fin v, if (c.val : Int) = (k.val : Int) then logits i c else 0 := by
          refine Finset.sum_congr rfl fun c _ => ?_
          simp [yFn, c.isLt, hk_eq]
        rw [hcongr, sum_indicator_target]
      have hact' : targets i ≠ -1 := hact
      simp [hact', hsum_y, maskedRowLoss, hk_some, rowLoss]
  have hact_eq : (if decide (targets i ≠ -1) then (1 : ℝ) else 0) =
      if targets i ≠ ignoreIndex then 1 else 0 := by
    by_cases h : targets i = -1 <;> simp [h, ignoreIndex]
  refine ⟨f'.memory, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [cta] at h1 h2 h3 h4 h5 h6 h7
    simp [execRowFwdCta, h1, h2, h3, h4, h5, h6, h7]
  · rw [hfmem]
    rw [DistState.cell_putCell_ne _ (globalAddr_ne_of_name (by discharge_name_ne)),
      DistState.cell_putCell_ne _ (globalAddr_ne_of_name (by discharge_name_ne)),
      DistState.cell_putCell, hlse_eq]
  · rw [hfmem]
    rw [DistState.cell_putCell_ne _ (globalAddr_ne_of_name (by discharge_name_ne)),
      DistState.cell_putCell, hrl_eq]
  · rw [hfmem, DistState.cell_putCell, hact_eq]
  · intro p hpL hpR hpA hpF
    rw [hfmem, DistState.cell_putCell_ne _ hpA, DistState.cell_putCell_ne _ hpR,
      DistState.cell_putCell_ne _ hpL]
    have hnf : ∀ (nm : Lean.Name) (off : Nat), p ≠ fragAddr cta nm off := fun nm off h =>
      hpF (by rw [h]; rfl)
    rw [hfr6 _ (hnf _ _), hfr5 _ (fun c => hnf _ _), hfr4 _ (hnf _ _),
      hfr3 _ (fun c => hnf _ _), hfr2 _ (hnf _ _), hfr1' _ hpF]

/-- Multi-CTA Stage 1 schedule execution over an arbitrary list of CTA indices `sched`. -/
def runRowFwdSchedule (R : RoundingModel) (n v : Nat)
    (assignExp assignTgt : Fin n → List Nat → Agent)
    (ordExp ordTgt : Fin n → List (List Nat)) :
    List (Fin n) → DistState → Option DistState
  | [], σ => some σ
  | i :: rest, σ =>
    (execRowFwdCta R n v i.val (assignExp i) (assignTgt i) (ordExp i) (ordTgt i) σ).bind
      (runRowFwdSchedule R n v assignExp assignTgt ordExp ordTgt rest)

private theorem runRowFwdSchedule_prefix (R : RoundingModel) {n v : Nat} (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (logits : Logits n v) (targets : Targets n) (hvalid : TargetsValid v ignoreIndex targets)
    (assignExp assignTgt : Fin n → List Nat → Agent)
    (hAE : ∀ i is, (assignExp i is).cta? = some ⟨0, [i.val]⟩)
    (hAT : ∀ i is, (assignTgt i is).cta? = some ⟨0, [i.val]⟩)
    (ordExp ordTgt : Fin n → List (List Nat))
    (hPExp : ∀ i, (ordExp i).Perm ((List.range v).map fun c => [c]))
    (hPTgt : ∀ i, (ordTgt i).Perm ((List.range v).map fun c => [c]))
    (sched : List (Fin n)) (hnd : sched.Nodup) (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hConsts : ConstsMatches σ) :
    ∃ σ', runRowFwdSchedule R n v assignExp assignTgt ordExp ordTgt sched σ = some σ' ∧
      (∀ i ∈ sched,
        σ'.cell (globalAddr `Lse i.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some (logSumExp (logits i))) ∧
        σ'.cell (globalAddr `RowLoss i.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (maskedRowLoss ignoreIndex (logits i) (targets i))) ∧
        σ'.cell (globalAddr `Active i.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (if targets i ≠ ignoreIndex then 1 else 0))) ∧
      (∀ p, (∀ i ∈ sched, p ≠ globalAddr `Lse i.val ∧ p ≠ globalAddr `RowLoss i.val ∧
        p ≠ globalAddr `Active i.val ∧ p.space ≠ .fragment ⟨0, [i.val]⟩) →
        σ'.cell p = σ.cell p) := by
  induction sched generalizing σ with
  | nil => exact ⟨σ, rfl, (fun _ h => by cases h), (fun _ _ => rfl)⟩
  | cons i rest ih =>
    obtain ⟨hnotmem, hnd_rest⟩ := List.nodup_cons.1 hnd
    obtain ⟨σ₁, hrun₁, hL₁, hR₁, hA₁, hfr₁⟩ := rowFwd_cta_eval R hv hv31 i logits targets hvalid
      (assignExp i) (assignTgt i) (hAE i) (hAT i) (ordExp i) (ordTgt i) (hPExp i) (hPTgt i)
      σ hLogits hTargets hConsts
    have hLogits₁ : LogitsMatches σ₁ logits := fun r c => by
      rw [hfr₁ _ (globalAddr_ne_of_name (by discharge_name_ne))
        (globalAddr_ne_of_name (by discharge_name_ne))
        (globalAddr_ne_of_name (by discharge_name_ne)) (by simp [globalAddr])]
      exact hLogits r c
    have hTargets₁ : TargetsMatches σ₁ targets := fun r => by
      rw [hfr₁ _ (globalAddr_ne_of_name (by discharge_name_ne))
        (globalAddr_ne_of_name (by discharge_name_ne))
        (globalAddr_ne_of_name (by discharge_name_ne)) (by simp [globalAddr])]
      exact hTargets r
    have hConsts₁ : ConstsMatches σ₁ :=
      ⟨by rw [hfr₁ _ (globalAddr_ne_of_name (by discharge_name_ne))
            (globalAddr_ne_of_name (by discharge_name_ne))
            (globalAddr_ne_of_name (by discharge_name_ne)) (by simp [globalAddr])]; exact hConsts.1,
       by rw [hfr₁ _ (globalAddr_ne_of_name (by discharge_name_ne))
            (globalAddr_ne_of_name (by discharge_name_ne))
            (globalAddr_ne_of_name (by discharge_name_ne)) (by simp [globalAddr])]; exact hConsts.2⟩
    obtain ⟨σ', hrun_rest, hout_rest, hfr_rest⟩ := ih hnd_rest σ₁ hLogits₁ hTargets₁ hConsts₁
    refine ⟨σ', by simp [runRowFwdSchedule, hrun₁, hrun_rest], ?_, ?_⟩
    · intro j hj
      rcases List.mem_cons.1 hj with rfl | hjrest
      · have hne : ∀ k ∈ rest, j.val ≠ k.val := fun k hk heq =>
          hnotmem (Fin.ext heq ▸ hk)
        refine ⟨?_, ?_, ?_⟩
        · rw [hfr_rest _ fun k hk => ⟨globalAddr_ne_of_offset (hne k hk),
            globalAddr_ne_of_name (by discharge_name_ne),
            globalAddr_ne_of_name (by discharge_name_ne), by simp [globalAddr]⟩]
          exact hL₁
        · rw [hfr_rest _ fun k hk => ⟨globalAddr_ne_of_name (by discharge_name_ne),
            globalAddr_ne_of_offset (hne k hk),
            globalAddr_ne_of_name (by discharge_name_ne), by simp [globalAddr]⟩]
          exact hR₁
        · rw [hfr_rest _ fun k hk => ⟨globalAddr_ne_of_name (by discharge_name_ne),
            globalAddr_ne_of_name (by discharge_name_ne),
            globalAddr_ne_of_offset (hne k hk), by simp [globalAddr]⟩]
          exact hA₁
      · exact hout_rest j hjrest
    · intro p hp
      have hp_i := hp i List.mem_cons_self
      rw [hfr_rest p fun k hk => hp k (List.mem_cons_of_mem i hk),
        hfr₁ p hp_i.1 hp_i.2.1 hp_i.2.2.1 hp_i.2.2.2]

/-- **Headline Stage 1 (whole-grid, schedule-independent).** For ANY `RoundingModel R`,
ANY duplicate-free covering CTA schedule `sched : List (Fin n)`, and ANY per-CTA
permutations of the two `T.Parallel(V)` loops, Stage 1 writes exact `Lse[0..n-1]`,
`RowLoss[0..n-1]`, `Active[0..n-1]` and preserves every global cell outside those three
regions. -/
theorem rowFwd_grid_schedule (R : RoundingModel) {n v : Nat} (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (logits : Logits n v) (targets : Targets n) (hvalid : TargetsValid v ignoreIndex targets)
    (assignExp assignTgt : Fin n → List Nat → Agent)
    (hAE : ∀ i is, (assignExp i is).cta? = some ⟨0, [i.val]⟩)
    (hAT : ∀ i is, (assignTgt i is).cta? = some ⟨0, [i.val]⟩)
    (ordExp ordTgt : Fin n → List (List Nat))
    (hPExp : ∀ i, (ordExp i).Perm ((List.range v).map fun c => [c]))
    (hPTgt : ∀ i, (ordTgt i).Perm ((List.range v).map fun c => [c]))
    (sched : List (Fin n)) (hnd : sched.Nodup) (hcov : ∀ i : Fin n, i ∈ sched)
    (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hConsts : ConstsMatches σ) :
    ∃ σ', runRowFwdSchedule R n v assignExp assignTgt ordExp ordTgt sched σ = some σ' ∧
      (∀ i : Fin n,
        σ'.cell (globalAddr `Lse i.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some (logSumExp (logits i))) ∧
        σ'.cell (globalAddr `RowLoss i.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (maskedRowLoss ignoreIndex (logits i) (targets i))) ∧
        σ'.cell (globalAddr `Active i.val) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (if targets i ≠ ignoreIndex then 1 else 0))) ∧
      (∀ p, (∀ i : Fin n, p ≠ globalAddr `Lse i.val ∧ p ≠ globalAddr `RowLoss i.val ∧
        p ≠ globalAddr `Active i.val ∧ p.space ≠ .fragment ⟨0, [i.val]⟩) →
        σ'.cell p = σ.cell p) := by
  obtain ⟨σ', hrun, hout, hfr⟩ := runRowFwdSchedule_prefix R hv hv31 logits targets hvalid
    assignExp assignTgt hAE hAT ordExp ordTgt hPExp hPTgt sched hnd σ hLogits hTargets hConsts
  exact ⟨σ', hrun, fun i => hout i (hcov i), fun p hp => hfr p fun i _ => hp i⟩

/-! ### Stage 2 (`cross_entropy_mean`): active and all-ignored batches -/

def meanNames (cta : Cta) (n : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`bx, .integer 0),
   (`RowLoss, .region (globalVecRegion `RowLoss n)),
   (`Active, .region (globalVecRegion `Active n)),
   (`ActiveCount, .region (globalVecRegion `ActiveCount 1)),
   (`Out, .region (globalVecRegion `Out 1)),
   (`loss_f, .region (fragVecRegion cta `loss_f n)),
   (`cnt_f, .region (fragVecRegion cta `cnt_f n)),
   (`total_loss, .region (fragVecRegion cta `total_loss 1)),
   (`total_cnt, .region (fragVecRegion cta `total_cnt 1))]

/-- Exact `Expr.step` execution of `meanEpilogue`. -/
theorem meanEpilogue_eval (R : RoundingModel) (cta : Cta) (n : Nat)
    (s : DistState) (totLoss totCnt : ℝ)
    (hL : s.cell (fragAddr cta `total_loss 0) = .of .fp32 (some totLoss))
    (hC : s.cell (fragAddr cta `total_cnt 0) = .of .fp32 (some totCnt)) :
    let f0 : Expr.Frame :=
      { memory := s, names := meanNames cta n,
        fixed := [`RowLoss, `Active, `ActiveCount, `Out, `loss_f, `cnt_f, `total_loss, `total_cnt, `bx],
        floats := some (.real R) }
    let s1 := s.putCell (globalAddr `ActiveCount 0)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some totCnt))
    let s2 := s1.putCell (globalAddr `Out 0)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (if 0 < totCnt then totLoss / totCnt else 0)))
    ∃ f', meanEpilogue.foldlM Expr.step f0 = .ok f' ∧ f'.memory = s2 := by
  intro f0 s1 s2
  have hfl0 : f0.floats = some (.real R) := rfl
  have h0_lit := eval_int_lit f0 0 (by decide)
  have hcnt0 : Expr.eval f0 (.index `total_cnt [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some totCnt)) :=
    eval_1d_fp32 f0 R `total_cnt (fragAddr cta `total_cnt 0) 1 0 totCnt (by decide) hfl0 rfl
      h0_lit (by simpa [fragAddr] using hC)
  have haddr_ac : ({ globalAddr `ActiveCount 0 with offset := (globalAddr `ActiveCount 0).offset + 0 } : Addr) =
      globalAddr `ActiveCount 0 := by simp [globalAddr]
  let f1 : Expr.Frame := { f0 with memory := s1 }
  have hst1 : Expr.step f0 (.assign (.index `ActiveCount [.atIndex (.integer 0)])
      (.index `total_cnt [.atIndex (.integer 0)])) = .ok f1 := by
    simpa [haddr_ac, f1, s1] using
      step_store_1d_fp32 f0 R `ActiveCount (globalAddr `ActiveCount 0) 1 0 .fp32 totCnt
        (by decide) hfl0 rfl h0_lit hcnt0
  have hfl1 : f1.floats = some (.real R) := rfl
  have h0_lit1 := eval_int_lit f1 0 (by decide)
  have hL1 : s1.cell (fragAddr cta `total_loss 0) = .of .fp32 (some totLoss) := by
    rw [DistState.cell_putCell_ne _ (fragAddr_ne_globalAddr cta `total_loss `ActiveCount 0 0)]
    exact hL
  have hC1 : s1.cell (fragAddr cta `total_cnt 0) = .of .fp32 (some totCnt) := by
    rw [DistState.cell_putCell_ne _ (fragAddr_ne_globalAddr cta `total_cnt `ActiveCount 0 0)]
    exact hC
  have htotL_eval : Expr.eval f1 (.index `total_loss [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some totLoss)) :=
    eval_1d_fp32 f1 R `total_loss (fragAddr cta `total_loss 0) 1 0 totLoss (by decide) hfl1 rfl
      h0_lit1 (by simpa [fragAddr] using hL1)
  have htotC_eval : Expr.eval f1 (.index `total_cnt [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some totCnt)) :=
    eval_1d_fp32 f1 R `total_cnt (fragAddr cta `total_cnt 0) 1 0 totCnt (by decide) hfl1 rfl
      h0_lit1 (by simpa [fragAddr] using hC1)
  have hcmp : Expr.eval f1 (.binary .gt (.index `total_cnt [.atIndex (.integer 0)]) (.decimal "0.0")) =
      .ok (.boolean (decide (0 < totCnt))) := by
    rw [Expr.eval]
    · rw [htotC_eval, eval_dec_0_0 f1 R hfl1]
      simp only [hfl1, Bind.bind, Except.bind]
      change Except.ok (Expr.Scalar.boolean (decide (((0 : ℝ) : WithBot ℝ) < (totCnt : WithBot ℝ)))) = _
      simp
    all_goals intro h; cases h
  have haddr_out : ({ globalAddr `Out 0 with offset := (globalAddr `Out 0).offset + 0 } : Addr) =
      globalAddr `Out 0 := by simp [globalAddr]
  have hst2 : Expr.step f1 (.assign (.index `Out [.atIndex (.integer 0)])
      (.conditional
        (.binary .div (.index `total_loss [.atIndex (.integer 0)])
          (.index `total_cnt [.atIndex (.integer 0)]))
        (.binary .gt (.index `total_cnt [.atIndex (.integer 0)]) (.decimal "0.0"))
        (.decimal "0.0"))) = .ok { f1 with memory := s2 } := by
    by_cases hpos : 0 < totCnt
    · have hdiv : Expr.eval f1 (.binary .div (.index `total_loss [.atIndex (.integer 0)])
          (.index `total_cnt [.atIndex (.integer 0)])) = .ok (.float .fp32 (some (totLoss / totCnt))) := by
        rw [Expr.eval]
        · rw [htotL_eval, htotC_eval]
          simp only [hfl1, Bind.bind, Except.bind]
          change Except.ok (Expr.Scalar.float .fp32 (WithBot.realDiv (some totLoss) (some totCnt))) = _
          simp [WithBot.realDiv]
        all_goals intro h; cases h
      have hrhs : Expr.eval f1 (.conditional
          (.binary .div (.index `total_loss [.atIndex (.integer 0)])
            (.index `total_cnt [.atIndex (.integer 0)]))
          (.binary .gt (.index `total_cnt [.atIndex (.integer 0)]) (.decimal "0.0"))
          (.decimal "0.0")) = .ok (.float .fp32 (some (totLoss / totCnt))) := by
        rw [Expr.eval, hcmp]
        simp only [hpos, decide_true, Bind.bind, Except.bind, hdiv]
        with_unfolding_all rfl
      simpa [haddr_out, s2, hpos] using
        step_store_1d_fp32 f1 R `Out (globalAddr `Out 0) 1 0 .fp32 (totLoss / totCnt)
          (by decide) hfl1 rfl h0_lit1 hrhs
    · have hrhs : Expr.eval f1 (.conditional
          (.binary .div (.index `total_loss [.atIndex (.integer 0)])
            (.index `total_cnt [.atIndex (.integer 0)]))
          (.binary .gt (.index `total_cnt [.atIndex (.integer 0)]) (.decimal "0.0"))
          (.decimal "0.0")) = .ok (.float .real (some 0)) := by
        rw [Expr.eval, hcmp]
        have h0 := eval_dec_0_0 f1 R hfl1
        simp only [hpos, decide_false, Bind.bind, Except.bind, h0]
        with_unfolding_all rfl
      simpa [haddr_out, s2, hpos, Expr.storeCell] using
        step_store_1d_fp32 f1 R `Out (globalAddr `Out 0) 1 0 .real 0
          (by decide) hfl1 rfl h0_lit1 hrhs
  refine ⟨{ f1 with memory := s2 }, ?_, rfl⟩
  simp only [meanEpilogue, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
    Pure.pure, Except.pure, hst1, hst2]

/-- Stage 2 (`meanBound n`) execution composing the exact quoted steps:
1. A5.2 `copyContract` (`T.copy(RowLoss, loss_f)`),
2. A5.2 `copyContract` (`T.copy(Active, cnt_f)`),
3. A5.5 `TileOpCall.run reduceLibrary` (`T.reduce_sum(loss_f, total_loss, dim=0)`),
4. A5.5 `TileOpCall.run reduceLibrary` (`T.reduce_sum(cnt_f, total_cnt, dim=0)`),
5. `meanEpilogue.foldlM Expr.step` (writing `ActiveCount[0]` and `Out[0]`). -/
def execMean (R : RoundingModel) (n : Nat) (σ : DistState) : Option DistState :=
  let cta : Cta := ⟨0, [0]⟩
  let names := meanNames cta n
  let callSumL : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident `loss_f)), (`out, some (.ident `total_loss)),
      (`dim, some (.integer 0)), (`clear, none)]⟩
  let callSumC : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident `cnt_f)), (`out, some (.ident `total_cnt)),
      (`dim, some (.integer 0)), (`clear, none)]⟩
  do
    let s1 ← (copyContract R (.cta cta) (globalVecRegion `RowLoss n)
      (fragVecRegion cta `loss_f n)).run σ
    let s2 ← (copyContract R (.cta cta) (globalVecRegion `Active n)
      (fragVecRegion cta `cnt_f n)).run s1
    let s3 ← callSumL.run reduceLibrary (.cta cta) names s2
    let s4 ← callSumC.run reduceLibrary (.cta cta) names s3
    let f0 : Expr.Frame :=
      { memory := s4, names := names,
        fixed := [`RowLoss, `Active, `ActiveCount, `Out, `loss_f, `cnt_f, `total_loss, `total_cnt, `bx],
        floats := some (.real R) }
    match meanEpilogue.foldlM Expr.step f0 with
    | .ok f' => some f'.memory
    | .error _ => none

/-- General Stage 2 (`execMean`) evaluation for arbitrary `RoundingModel R` and `0 < n`. -/
theorem mean_eval (R : RoundingModel) {n : Nat} (hn : 0 < n) (σ : DistState)
    (rowLoss active : Fin n → ℝ)
    (hRL : ∀ i : Fin n, σ.cell (globalAddr `RowLoss i.val) = .of .fp32 (some (rowLoss i)))
    (hAct : ∀ i : Fin n, σ.cell (globalAddr `Active i.val) = .of .fp32 (some (active i))) :
    let totLoss := ∑ i : Fin n, rowLoss i
    let totCnt := ∑ i : Fin n, active i
    ∃ σ', execMean R n σ = some σ' ∧
      σ'.cell (globalAddr `ActiveCount 0) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some totCnt) ∧
      σ'.cell (globalAddr `Out 0) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (if 0 < totCnt then totLoss / totCnt else 0)) ∧
      (∀ p, p ≠ globalAddr `ActiveCount 0 → p ≠ globalAddr `Out 0 →
        p.space ≠ .fragment ⟨0, [0]⟩ → σ'.cell p = σ.cell p) := by
  intro totLoss totCnt
  let cta : Cta := ⟨0, [0]⟩
  obtain ⟨s1, h1, hL1_raw, hfr1⟩ := copy_global_to_frag_spec R cta rfl
    (globalVecRegion `RowLoss n) (fragVecRegion cta `loss_f n) n
    rfl rfl rfl rfl rfl rfl rfl rfl σ
  have hfr1' : ∀ p, p.space ≠ .fragment cta → s1.cell p = σ.cell p := fun p hp =>
    hfr1 p fun hm => hp (by rw [mem_cells_1d_iff _ n rfl] at hm; obtain ⟨_, _, rfl⟩ := hm; rfl)
  obtain ⟨s2, h2, hA2_raw, hfr2⟩ := copy_global_to_frag_spec R cta rfl
    (globalVecRegion `Active n) (fragVecRegion cta `cnt_f n) n
    rfl rfl rfl rfl rfl rfl rfl rfl s1
  have hfr2' : ∀ p, p.space ≠ .fragment cta → s2.cell p = s1.cell p := fun p hp =>
    hfr2 p fun hm => hp (by rw [mem_cells_1d_iff _ n rfl] at hm; obtain ⟨_, _, rfl⟩ := hm; rfl)
  have hL2 : ∀ j < n, s2.cell (fragAddr cta `loss_f j) =
      .of .fp32 (some (if h : j < n then rowLoss ⟨j, h⟩ else 0)) := by
    intro j hj
    have hnotmem : fragAddr cta `loss_f j ∉ (fragVecRegion cta `cnt_f n).cells := by
      rw [mem_cells_1d_iff _ n rfl]
      rintro ⟨k, _, heq⟩
      have heq' : fragAddr cta `loss_f j = fragAddr cta `cnt_f k := by
        simpa [fragVecRegion, fragAddr] using heq
      exact fragAddr_ne_of_name (by discharge_name_ne) heq'
    rw [hfr2 _ hnotmem]
    have hcell := hRL ⟨j, hj⟩
    have hsrc : { (globalVecRegion `RowLoss n).base with
        offset := (globalVecRegion `RowLoss n).base.offset + j } = globalAddr `RowLoss j := by
      simp [globalVecRegion, globalAddr]
    have hdst : { (fragVecRegion cta `loss_f n).base with
        offset := (fragVecRegion cta `loss_f n).base.offset + j } = fragAddr cta `loss_f j := by
      simp [fragVecRegion, fragAddr]
    have hc := hL1_raw j hj (by rw [hsrc, hcell]; rfl)
    rw [hdst, hsrc, hcell] at hc
    simpa [hj] using hc
  have hA2 : ∀ j < n, s2.cell (fragAddr cta `cnt_f j) =
      .of .fp32 (some (if h : j < n then active ⟨j, h⟩ else 0)) := by
    intro j hj
    have hcell : s1.cell (globalAddr `Active j) = .of .fp32 (some (active ⟨j, hj⟩)) := by
      rw [hfr1' _ (by simp [globalAddr])]; exact hAct ⟨j, hj⟩
    have hsrc : { (globalVecRegion `Active n).base with
        offset := (globalVecRegion `Active n).base.offset + j } = globalAddr `Active j := by
      simp [globalVecRegion, globalAddr]
    have hdst : { (fragVecRegion cta `cnt_f n).base with
        offset := (fragVecRegion cta `cnt_f n).base.offset + j } = fragAddr cta `cnt_f j := by
      simp [fragVecRegion, fragAddr]
    have hc := hA2_raw j hj (by rw [hsrc, hcell]; rfl)
    rw [hdst, hsrc, hcell] at hc
    simpa [hj] using hc
  let rlFn : Nat → ℝ := fun j => if h : j < n then rowLoss ⟨j, h⟩ else 0
  let actFn : Nat → ℝ := fun j => if h : j < n then active ⟨j, h⟩ else 0
  obtain ⟨s3, h3, hs3, hfr3⟩ := reduceSum_frag_spec cta `loss_f `total_loss hn (meanNames cta n)
    rfl rfl s2 rlFn hL2
  have hA3 : ∀ j < n, s3.cell (fragAddr cta `cnt_f j) = .of .fp32 (some (actFn j)) := fun j hj => by
    rw [hfr3 _ (fragAddr_ne_of_name (by discharge_name_ne))]; exact hA2 j hj
  obtain ⟨s4, h4, hs4, hfr4⟩ := reduceSum_frag_spec cta `cnt_f `total_cnt hn (meanNames cta n)
    rfl rfl s3 actFn hA3
  have hL4 : s4.cell (fragAddr cta `total_loss 0) = .of .fp32 (some totLoss) := by
    rw [hfr4 _ (fragAddr_ne_of_name (by discharge_name_ne)), hs3]
    congr 2; exact Finset.sum_congr rfl fun i _ => by simp [rlFn, i.isLt]
  have hC4 : s4.cell (fragAddr cta `total_cnt 0) = .of .fp32 (some totCnt) := by
    rw [hs4]
    congr 2; exact Finset.sum_congr rfl fun i _ => by simp [actFn, i.isLt]
  obtain ⟨f', h5, hfmem⟩ := meanEpilogue_eval R cta n s4 totLoss totCnt hL4 hC4
  refine ⟨f'.memory, by simp [execMean, cta, h1, h2, h3, h4, h5], ?_, ?_, ?_⟩
  · rw [hfmem, DistState.cell_putCell_ne _ (globalAddr_ne_of_name (by discharge_name_ne)),
      DistState.cell_putCell]
  · rw [hfmem, DistState.cell_putCell]
  · intro p hpA hpO hpF
    rw [hfmem, DistState.cell_putCell_ne _ hpO, DistState.cell_putCell_ne _ hpA]
    have hnf : ∀ (nm : Lean.Name) (off : Nat), p ≠ fragAddr cta nm off := fun nm off h =>
      hpF (by rw [h]; rfl)
    rw [hfr4 _ (hnf _ _), hfr3 _ (hnf _ _), hfr2' _ hpF, hfr1' _ hpF]

/-- **Headline Stage 2 (active batch `0 < activeCount`).** `execMean` matches `Spec.forward`. -/
theorem mean_eval_active (R : RoundingModel) {n v : Nat} (hn : 0 < n)
    (logits : Logits n v) (targets : Targets n)
    (hpos : 0 < activeCount ignoreIndex targets) (σ : DistState)
    (hRL : ∀ i : Fin n, σ.cell (globalAddr `RowLoss i.val) =
      .of .fp32 (some (maskedRowLoss ignoreIndex (logits i) (targets i))))
    (hAct : ∀ i : Fin n, σ.cell (globalAddr `Active i.val) =
      .of .fp32 (some (if targets i ≠ ignoreIndex then 1 else 0))) :
    ∃ σ', ∃ val : ℝ, execMean R n σ = some σ' ∧
      forward logits targets = some val ∧
      σ'.cell (globalAddr `Out 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some val) ∧
      σ'.cell (globalAddr `ActiveCount 0) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (activeCount ignoreIndex targets : ℝ)) ∧
      (∀ p, p ≠ globalAddr `ActiveCount 0 → p ≠ globalAddr `Out 0 →
        p.space ≠ .fragment ⟨0, [0]⟩ → σ'.cell p = σ.cell p) := by
  obtain ⟨σ', hrun, hAC, hOut, hfr⟩ := mean_eval R hn σ
    (fun i => maskedRowLoss ignoreIndex (logits i) (targets i))
    (fun i => if targets i ≠ ignoreIndex then 1 else 0) hRL hAct
  have hsum : (∑ i : Fin n, if targets i ≠ ignoreIndex then (1 : ℝ) else 0) =
      (activeCount ignoreIndex targets : ℝ) := sum_active_indicator ignoreIndex targets
  have hposR : (0 : ℝ) < (activeCount ignoreIndex targets : ℝ) := Nat.cast_pos.mpr hpos
  rw [hsum] at hAC hOut
  rw [if_pos hposR] at hOut
  exact ⟨σ', _, hrun, forwardWith_of_activeCount_pos ignoreIndex logits targets hpos,
    hOut, hAC, hfr⟩

/-- **Headline Stage 2 (all-ignored batch `activeCount = 0`).** `Spec.forward = none`,
`ActiveCount[0] = 0`, and `Out[0] = 0` (no `⊥`). -/
theorem mean_eval_allIgnored (R : RoundingModel) {n v : Nat} (hn : 0 < n)
    (logits : Logits n v) (targets : Targets n)
    (hzero : activeCount ignoreIndex targets = 0) (σ : DistState)
    (hRL : ∀ i : Fin n, σ.cell (globalAddr `RowLoss i.val) =
      .of .fp32 (some (maskedRowLoss ignoreIndex (logits i) (targets i))))
    (hAct : ∀ i : Fin n, σ.cell (globalAddr `Active i.val) =
      .of .fp32 (some (if targets i ≠ ignoreIndex then 1 else 0))) :
    ∃ σ', execMean R n σ = some σ' ∧
      forward logits targets = none ∧
      σ'.cell (globalAddr `ActiveCount 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      σ'.cell (globalAddr `Out 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some 0) ∧
      (∀ p, p ≠ globalAddr `ActiveCount 0 → p ≠ globalAddr `Out 0 →
        p.space ≠ .fragment ⟨0, [0]⟩ → σ'.cell p = σ.cell p) := by
  obtain ⟨σ', hrun, hAC, hOut, hfr⟩ := mean_eval R hn σ
    (fun i => maskedRowLoss ignoreIndex (logits i) (targets i))
    (fun i => if targets i ≠ ignoreIndex then 1 else 0) hRL hAct
  have hsum : (∑ i : Fin n, if targets i ≠ ignoreIndex then (1 : ℝ) else 0) = 0 := by
    rw [sum_active_indicator, hzero]; simp
  rw [hsum] at hAC hOut
  have hnotpos : ¬((0 : ℝ) < 0) := lt_irrefl 0
  rw [if_neg hnotpos] at hOut
  exact ⟨σ', hrun, (forward_eq_none_iff logits targets).mpr hzero, hAC, hOut, hfr⟩

/-! ### Stage 3 (`cross_entropy_bwd`): per-CTA and whole-grid correctness -/

def bwdNames (cta : Cta) (n v i : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`i, .integer i),
   (`Logits, .region (globalMatRegion `Logits n v)),
   (`Targets, .region (globalVecRegion `Targets n .int true)),
   (`Lse, .region (globalVecRegion `Lse n)),
   (`DLoss, .region (globalVecRegion `DLoss 1)),
   (`ActiveCount, .region (globalVecRegion `ActiveCount 1)),
   (`Consts, .region (globalVecRegion `Consts 2)),
   (`DLogits, .region (globalMatRegion `DLogits n v)),
   (`x_f, .region (fragVecRegion cta `x_f v)),
   (`dx_f, .region (fragVecRegion cta `dx_f v))]

/-- Exact `Expr.step` execution of `bwdPrelude`, extracting `(target, lse, is_active, scale)`
without mutating memory. -/
theorem bwdPrelude_eval (R : RoundingModel) (cta : Cta) {n v i : Nat} (hi : i < n)
    (s : DistState) (target : Int) (lseVal cntVal dLoss : ℝ)
    (hlo : -(2 ^ 63 : Int) ≤ target) (hhi : target < 2 ^ 63)
    (ht : s.cell (globalAddr `Targets i) = .of .int target)
    (hlse : s.cell (globalAddr `Lse i) = .of .fp32 (some lseVal))
    (hcnt : s.cell (globalAddr `ActiveCount 0) = .of .fp32 (some cntVal))
    (hdloss : s.cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss)) :
    let f0 : Expr.Frame :=
      { memory := s, names := bwdNames cta n v i,
        fixed := [`Logits, `Targets, `Lse, `DLoss, `ActiveCount, `Consts, `DLogits, `x_f, `dx_f, `i],
        floats := some (.real R) }
    ∃ f', bwdPrelude.foldlM Expr.step f0 = .ok f' ∧
      f'.memory = s ∧
      f'.names.lookup `target = some (.int64 target) ∧
      f'.names.lookup `lse = some (.float .fp32 (some lseVal)) ∧
      f'.names.lookup `is_active = some (.boolean (decide (target ≠ -1))) ∧
      f'.names.lookup `scale = some (.float .fp32 (some (if 0 < cntVal then dLoss / cntVal else 0))) := by
  intro f0
  have hfl0 : f0.floats = some (.real R) := rfl
  have hi0 : Expr.eval f0 (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  have ht0 := eval_1d_int64 f0 `Targets (globalAddr `Targets 0) n i target hi rfl hi0
    (by simpa [globalAddr] using ht) hlo hhi
  let f1 : Expr.Frame := { f0 with names := (`target, .int64 target) :: f0.names }
  have hst1 : Expr.step f0 (.assign (.variable `target) (.index `Targets [.atIndex (.ident `i)])) =
      .ok f1 := by unfold Expr.step; dsimp only; rw [ht0]; with_unfolding_all rfl
  have hi1 : Expr.eval f1 (.ident `i) = .ok (.integer i) := by rw [Expr.eval]; rfl
  have hlse1 := eval_1d_fp32 f1 R `Lse (globalAddr `Lse 0) n i lseVal hi rfl rfl hi1
    (by simpa [globalAddr] using hlse)
  let f2 : Expr.Frame := { f1 with names := (`lse, .float .fp32 (some lseVal)) :: f1.names }
  have hst2 : Expr.step f1 (.assign (.variable `lse) (.index `Lse [.atIndex (.ident `i)])) =
      .ok f2 := by unfold Expr.step; dsimp only; rw [hlse1]; with_unfolding_all rfl
  have hcnt2 := eval_1d_fp32 f2 R `ActiveCount (globalAddr `ActiveCount 0) 1 0 cntVal
    (by decide) rfl rfl (eval_int_lit f2 0 (by decide)) (by simpa [globalAddr] using hcnt)
  let f3 : Expr.Frame := { f2 with names := (`cnt, .float .fp32 (some cntVal)) :: f2.names }
  have hst3 : Expr.step f2 (.assign (.variable `cnt) (.index `ActiveCount [.atIndex (.integer 0)])) =
      .ok f3 := by unfold Expr.step; dsimp only; rw [hcnt2]; with_unfolding_all rfl
  have hdl3 := eval_1d_fp32 f3 R `DLoss (globalAddr `DLoss 0) 1 0 dLoss
    (by decide) rfl rfl (eval_int_lit f3 0 (by decide)) (by simpa [globalAddr] using hdloss)
  let f4 : Expr.Frame := { f3 with names := (`dloss, .float .fp32 (some dLoss)) :: f3.names }
  have hst4 : Expr.step f3 (.assign (.variable `dloss) (.index `DLoss [.atIndex (.integer 0)])) =
      .ok f4 := by unfold Expr.step; dsimp only; rw [hdl3]; with_unfolding_all rfl
  have ht4 : Expr.eval f4 (.ident `target) = .ok (.int64 target) := by rw [Expr.eval]; rfl
  have hneg1 : Expr.eval f4 (.neg (.integer 1)) = .ok (.integer (-1)) := by
    rw [Expr.eval]
    · rw [eval_int_lit f4 1 (by decide)]; with_unfolding_all rfl
    · intro d h; cases h
  have hact4 : Expr.eval f4 (.binary .ne (.ident `target) (.neg (.integer 1))) =
      .ok (.boolean (decide (target ≠ -1))) := by
    rw [Expr.eval]
    · rw [ht4, hneg1]
      change Except.ok (Expr.Scalar.boolean (target != -1)) = _
      by_cases h : target = -1 <;> simp [h]
    all_goals intro h; cases h
  let f5 : Expr.Frame := { f4 with names := (`is_active, .boolean (decide (target ≠ -1))) :: f4.names }
  have hst5 : Expr.step f4 (.assign (.variable `is_active)
      (.binary .ne (.ident `target) (.neg (.integer 1)))) = .ok f5 := by
    unfold Expr.step; dsimp only; rw [hact4]; with_unfolding_all rfl
  have hfl5 : f5.floats = some (.real R) := rfl
  have hcnt5 : Expr.eval f5 (.ident `cnt) = .ok (.float .fp32 (some cntVal)) := by
    rw [Expr.eval]; rfl
  have hdl5 : Expr.eval f5 (.ident `dloss) = .ok (.float .fp32 (some dLoss)) := by
    rw [Expr.eval]; rfl
  have hcmp5 : Expr.eval f5 (.binary .gt (.ident `cnt) (.decimal "0.0")) =
      .ok (.boolean (decide (0 < cntVal))) := by
    rw [Expr.eval]
    · rw [hcnt5, eval_dec_0_0 f5 R hfl5]
      simp only [hfl5, Bind.bind, Except.bind]
      change Except.ok (Expr.Scalar.boolean (decide (((0 : ℝ) : WithBot ℝ) < (cntVal : WithBot ℝ)))) = _
      simp
    all_goals intro h; cases h
  let scVal : ℝ := if 0 < cntVal then dLoss / cntVal else 0
  let f6 : Expr.Frame := { f5 with names := (`scale, .float .fp32 (some scVal)) :: f5.names }
  have hst6 : Expr.step f5 (.assign (.variable `scale)
      (.conditional (.binary .div (.ident `dloss) (.ident `cnt))
        (.binary .gt (.ident `cnt) (.decimal "0.0")) (.decimal "0.0"))) = .ok f6 := by
    by_cases hpos : 0 < cntVal
    · have hdiv : Expr.eval f5 (.binary .div (.ident `dloss) (.ident `cnt)) =
          .ok (.float .fp32 (some (dLoss / cntVal))) := by
        rw [Expr.eval]
        · rw [hdl5, hcnt5]
          simp only [hfl5, Bind.bind, Except.bind]
          change Except.ok (Expr.Scalar.float .fp32 (WithBot.realDiv (some dLoss) (some cntVal))) = _
          simp [WithBot.realDiv]
        all_goals intro h; cases h
      have hrhs : Expr.eval f5 (.conditional (.binary .div (.ident `dloss) (.ident `cnt))
          (.binary .gt (.ident `cnt) (.decimal "0.0")) (.decimal "0.0")) =
          .ok (.float .fp32 (some scVal)) := by
        rw [Expr.eval, hcmp5]
        simp only [hpos, decide_true, scVal, ↓reduceIte, Bind.bind, Except.bind, hdiv]
        with_unfolding_all rfl
      unfold Expr.step; dsimp only; rw [hrhs]; with_unfolding_all rfl
    · have hrhs : Expr.eval f5 (.conditional (.binary .div (.ident `dloss) (.ident `cnt))
          (.binary .gt (.ident `cnt) (.decimal "0.0")) (.decimal "0.0")) =
          .ok (.float .real (some scVal)) := by
        rw [Expr.eval, hcmp5]
        have h0 := eval_dec_0_0 f5 R hfl5
        simp only [hpos, decide_false, scVal, ↓reduceIte, Bind.bind, Except.bind, h0]
        with_unfolding_all rfl
      unfold Expr.step; dsimp only; rw [hrhs]; with_unfolding_all rfl
  refine ⟨f6, ?_, rfl, rfl, rfl, rfl, rfl⟩
  simp only [bwdPrelude, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
    Pure.pure, Except.pure, hst1, hst2, hst3, hst4, hst5, hst6]

/-- Per-CTA Stage 3 (`bwdBound n v`) execution composing the exact quoted steps:
1. A5.2 `copyContract` (`T.copy(Logits[i, 0:V], x_f)`),
2. `bwdPrelude.foldlM Expr.step` (reading `Targets[i]`, `Lse[i]`, `ActiveCount[0]`, `DLoss[0]`),
3. A5.7 `Parallel.runAll` (`for c in T.Parallel(V): ...`) in permutation order `ordBwd`,
4. A5.2 `copyContract` (`T.copy(dx_f, DLogits[i, 0:V])`). -/
def execBwdCta (R : RoundingModel) (n v i : Nat)
    (assignBwd : List Nat → Agent) (ordBwd : List (List Nat)) (σ : DistState) : Option DistState :=
  let cta : Cta := ⟨0, [i]⟩
  let names := bwdNames cta n v i
  do
    let s1 ← (copyContract R (.cta cta) (globalRowRegion `Logits v i)
      (fragVecRegion cta `x_f v)).run σ
    let f0 : Expr.Frame :=
      { memory := s1, names := names,
        fixed := [`Logits, `Targets, `Lse, `DLoss, `ActiveCount, `Consts, `DLogits, `x_f, `dx_f, `i],
        floats := some (.real R) }
    match bwdPrelude.foldlM Expr.step f0 with
    | .error _ => none
    | .ok f1 =>
      match f1.names.lookup `target, f1.names.lookup `lse,
            f1.names.lookup `is_active, f1.names.lookup `scale with
      | some (.int64 target), some (.float .fp32 (some lseVal)),
        some (.boolean isAct), some (.float .fp32 (some scVal)) =>
        let s2 ← Parallel.runAll
          (ordBwd.map fun is => bwdIter R cta v target lseVal scVal isAct (assignBwd is) is)
          f1.memory
        (copyContract R (.cta cta) (fragVecRegion cta `dx_f v)
          (globalRowRegion `DLogits v i)).run s2
      | _, _, _, _ => none

/-- General per-CTA Stage 3 (`execBwdCta`) evaluation for arbitrary `RoundingModel R` and
arbitrary `cntVal : ℝ` (handles BOTH active batches `cntVal = activeCount`, all-ignored
batches `cntVal = 0`, AND the negative control `cntVal = N`!). -/
theorem bwd_cta_eval_general (R : RoundingModel) {n v : Nat} (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (i : Fin n) (logits : Logits n v) (targets : Targets n)
    (hvalid : TargetsValid v ignoreIndex targets) (dLoss cntVal : ℝ)
    (assignBwd : List Nat → Agent) (hAB : ∀ is, (assignBwd is).cta? = some ⟨0, [i.val]⟩)
    (ordBwd : List (List Nat)) (hPB : ordBwd.Perm ((List.range v).map fun c => [c]))
    (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hLse : σ.cell (globalAddr `Lse i.val) = .of .fp32 (some (logSumExp (logits i))))
    (hDLoss : σ.cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss))
    (hAC : σ.cell (globalAddr `ActiveCount 0) = .of .fp32 (some cntVal))
    (hConsts : ConstsMatches σ) :
    let scVal : ℝ := if 0 < cntVal then dLoss / cntVal else 0
    ∃ σ', execBwdCta R n v i.val assignBwd ordBwd σ = some σ' ∧
      (∀ c : Fin v,
        σ'.cell (globalAddr `DLogits (i.val * v + c.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (match targetIndex? v ignoreIndex (targets i) with
              | none => 0
              | some k => rowGrad (logits i) k c * scVal))) ∧
      (∀ p, (∀ c : Fin v, p ≠ globalAddr `DLogits (i.val * v + c.val)) →
        p.space ≠ .fragment ⟨0, [i.val]⟩ → σ'.cell p = σ.cell p) := by
  intro scVal
  let cta : Cta := ⟨0, [i.val]⟩
  -- Step 1: T.copy(Logits[i, 0:V], x_f)
  obtain ⟨s1, h1, hx1_raw, hfr1⟩ := copy_global_to_frag_spec R cta rfl
    (globalRowRegion `Logits v i.val) (fragVecRegion cta `x_f v) v
    rfl rfl rfl rfl rfl rfl rfl rfl σ
  have hfr1' : ∀ p, p.space ≠ .fragment cta → s1.cell p = σ.cell p := fun p hp =>
    hfr1 p fun hm => hp (by rw [mem_cells_1d_iff _ v rfl] at hm; obtain ⟨_, _, rfl⟩ := hm; rfl)
  have hx1 : ∀ c : Fin v, s1.cell (fragAddr cta `x_f c.val) = .of .fp32 (some (logits i c)) := by
    intro c
    have hcell := hLogits i c
    have hsrc : { (globalRowRegion `Logits v i.val).base with
        offset := (globalRowRegion `Logits v i.val).base.offset + c.val } =
        globalAddr `Logits (i.val * v + c.val) := rfl
    have hdst : { (fragVecRegion cta `x_f v).base with
        offset := (fragVecRegion cta `x_f v).base.offset + c.val } =
        fragAddr cta `x_f c.val := by simp [fragVecRegion, fragAddr]
    have hc := hx1_raw c.val c.isLt (by rw [hsrc, hcell]; rfl)
    rw [hdst, hsrc, hcell] at hc
    exact hc
  -- Step 2: bwdPrelude
  obtain ⟨hlo, hhi⟩ := target_in_int64 hv31 hvalid i
  obtain ⟨f1, h2, hf1mem, hlt, hllse, hlact, hlsc⟩ := bwdPrelude_eval R cta (v := v) i.isLt s1
    (targets i) (logSumExp (logits i)) cntVal dLoss hlo hhi
    (by rw [hfr1' _ (by simp [globalAddr])]; exact hTargets i)
    (by rw [hfr1' _ (by simp [globalAddr])]; exact hLse)
    (by rw [hfr1' _ (by simp [globalAddr])]; exact hAC)
    (by rw [hfr1' _ (by simp [globalAddr])]; exact hDLoss)
  -- Step 3: for c in T.Parallel(V)
  have hc0_1 : s1.cell (globalAddr `Consts 0) = .of .fp32 (some log2e) := by
    rw [hfr1' _ (by simp [globalAddr])]; exact hConsts.1
  obtain ⟨s2, h3, hdx2, hfr2⟩ := bwdParallelLoop_perm_correct R cta
    (targets i) (logSumExp (logits i)) scVal (decide (targets i ≠ -1))
    assignBwd hAB ordBwd hPB s1 (logits i) hx1 hc0_1
  -- Step 4: T.copy(dx_f, DLogits[i, 0:V])
  obtain ⟨s3, h4, hdl3_raw, hfr3⟩ := copy_frag_to_global_spec R cta rfl
    (fragVecRegion cta `dx_f v) (globalRowRegion `DLogits v i.val) v
    rfl rfl rfl rfl rfl rfl rfl rfl s2
  refine ⟨s3, ?_, ?_, ?_⟩
  · dsimp only [cta] at h1 h2 h3 h4
    unfold execBwdCta
    simp only [h1, h2, hlt, hllse, hlact, hlsc, hf1mem, Bind.bind, Option.bind]
    change (Parallel.runAll
      (ordBwd.map fun is => bwdIter R ⟨0, [i.val]⟩ v (targets i) (logSumExp (logits i)) scVal
        (decide (targets i ≠ -1)) (assignBwd is) is) s1).bind _ = some s3
    rw [h3, Option.bind_some, h4]
  · intro c
    have hcell := hdx2 c
    have hst := hdl3_raw c.val c.isLt _ (by simpa [fragVecRegion, fragAddr] using hcell)
    have hval_eq :
        (if targets i = -1 then (0 : ℝ)
        else (Real.exp (logits i c - logSumExp (logits i)) -
          if (c.val : Int) = targets i then 1 else 0) * scVal) =
        (match targetIndex? v ignoreIndex (targets i) with
          | none => 0
          | some k => rowGrad (logits i) k c * scVal) := by
      rw [exp_sub_logSumExp hv (logits i) c]
      by_cases hact : targets i = ignoreIndex
      · simp [hact, ignoreIndex, targetIndex?_eq_none_of_ignore]
      · obtain ⟨k, hk_some, hk_eq⟩ := targetIndex?_isSome_of_valid hvalid hact
        have hact' : targets i ≠ -1 := hact
        have hce : ((c.val : Int) = targets i) ↔ (c = k) := by
          rw [← hk_eq]
          exact ⟨fun h => Fin.ext (Int.ofNat.inj h), fun h => by rw [h]⟩
        simp [hact', hk_some, rowGrad, hce]
    rw [hval_eq] at hst
    simpa [globalRowRegion, globalAddr] using hst
  · intro p hpD hpF
    have hnotmem : p ∉ (globalRowRegion `DLogits v i.val).cells := by
      rw [mem_cells_1d_iff _ v rfl]
      rintro ⟨c, hc, rfl⟩
      exact hpD ⟨c, hc⟩ (by simp [globalRowRegion, globalAddr])
    rw [hfr3 _ hnotmem, hfr2 _ (fun c h => hpF (by rw [h]; rfl)), hfr1' _ hpF]

/-- **Headline Stage 3 (per-CTA).** Matches `Spec.backward` for EVERY `RoundingModel R`
on both active batches (`0 < activeCount`) and all-ignored batches (`activeCount = 0`). -/
theorem bwd_cta_eval (R : RoundingModel) {n v : Nat} (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (i : Fin n) (logits : Logits n v) (targets : Targets n)
    (hvalid : TargetsValid v ignoreIndex targets) (dLoss : ℝ)
    (assignBwd : List Nat → Agent) (hAB : ∀ is, (assignBwd is).cta? = some ⟨0, [i.val]⟩)
    (ordBwd : List (List Nat)) (hPB : ordBwd.Perm ((List.range v).map fun c => [c]))
    (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hLse : σ.cell (globalAddr `Lse i.val) = .of .fp32 (some (logSumExp (logits i))))
    (hDLoss : σ.cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss))
    (hAC : σ.cell (globalAddr `ActiveCount 0) =
      .of .fp32 (some (activeCount ignoreIndex targets : ℝ)))
    (hConsts : ConstsMatches σ) :
    ∃ σ', execBwdCta R n v i.val assignBwd ordBwd σ = some σ' ∧
      (∀ c : Fin v,
        σ'.cell (globalAddr `DLogits (i.val * v + c.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward logits targets dLoss i c))) ∧
      (∀ p, (∀ c : Fin v, p ≠ globalAddr `DLogits (i.val * v + c.val)) →
        p.space ≠ .fragment ⟨0, [i.val]⟩ → σ'.cell p = σ.cell p) := by
  obtain ⟨σ', hrun, hdl, hfr⟩ := bwd_cta_eval_general R hv hv31 i logits targets hvalid dLoss
    (activeCount ignoreIndex targets : ℝ) assignBwd hAB ordBwd hPB σ
    hLogits hTargets hLse hDLoss hAC hConsts
  refine ⟨σ', hrun, fun c => ?_, hfr⟩
  rw [hdl c]
  congr 2
  unfold backward backwardWith
  by_cases hc : activeCount ignoreIndex targets = 0
  · simp [hc]
    cases targetIndex? v ignoreIndex (targets i) <;> simp
  · have hpos : (0 : ℝ) < (activeCount ignoreIndex targets : ℝ) :=
      Nat.cast_pos.mpr (Nat.pos_of_ne_zero hc)
    simp only [hc, ↓reduceIte, hpos]
    cases targetIndex? v ignoreIndex (targets i) with
    | none => rfl
    | some k => dsimp only; ring

/-- Multi-CTA Stage 3 schedule execution over an arbitrary list of CTA indices `sched`. -/
def runBwdSchedule (R : RoundingModel) (n v : Nat)
    (assignBwd : Fin n → List Nat → Agent) (ordBwd : Fin n → List (List Nat)) :
    List (Fin n) → DistState → Option DistState
  | [], σ => some σ
  | i :: rest, σ =>
    (execBwdCta R n v i.val (assignBwd i) (ordBwd i) σ).bind
      (runBwdSchedule R n v assignBwd ordBwd rest)

private theorem runBwdSchedule_prefix_general (R : RoundingModel) {n v : Nat}
    (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (logits : Logits n v) (targets : Targets n) (hvalid : TargetsValid v ignoreIndex targets)
    (dLoss cntVal : ℝ)
    (assignBwd : Fin n → List Nat → Agent)
    (hAB : ∀ i is, (assignBwd i is).cta? = some ⟨0, [i.val]⟩)
    (ordBwd : Fin n → List (List Nat))
    (hPB : ∀ i, (ordBwd i).Perm ((List.range v).map fun c => [c]))
    (sched : List (Fin n)) (hnd : sched.Nodup) (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hLse : ∀ i : Fin n, σ.cell (globalAddr `Lse i.val) = .of .fp32 (some (logSumExp (logits i))))
    (hDLoss : σ.cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss))
    (hAC : σ.cell (globalAddr `ActiveCount 0) = .of .fp32 (some cntVal))
    (hConsts : ConstsMatches σ) :
    let scVal : ℝ := if 0 < cntVal then dLoss / cntVal else 0
    ∃ σ', runBwdSchedule R n v assignBwd ordBwd sched σ = some σ' ∧
      (∀ i ∈ sched, ∀ c : Fin v,
        σ'.cell (globalAddr `DLogits (i.val * v + c.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32
            (some (match targetIndex? v ignoreIndex (targets i) with
              | none => 0
              | some k => rowGrad (logits i) k c * scVal))) ∧
      (∀ p, (∀ i ∈ sched, (∀ c : Fin v, p ≠ globalAddr `DLogits (i.val * v + c.val)) ∧
        p.space ≠ .fragment ⟨0, [i.val]⟩) → σ'.cell p = σ.cell p) := by
  intro scVal
  induction sched generalizing σ with
  | nil => exact ⟨σ, rfl, (fun _ h => by cases h), (fun _ _ => rfl)⟩
  | cons i rest ih =>
    obtain ⟨hnotmem, hnd_rest⟩ := List.nodup_cons.1 hnd
    obtain ⟨σ₁, hrun₁, hdl₁, hfr₁⟩ := bwd_cta_eval_general R hv hv31 i logits targets hvalid
      dLoss cntVal (assignBwd i) (hAB i) (ordBwd i) (hPB i) σ
      hLogits hTargets (hLse i) hDLoss hAC hConsts
    have hpres : ∀ (s1 : String) (off : Nat),
        (Lean.Name.str .anonymous s1).toString ≠ (`DLogits).toString →
        σ₁.cell (globalAddr (.str .anonymous s1) off) = σ.cell (globalAddr (.str .anonymous s1) off) :=
      fun s1 off hne => hfr₁ _ (fun _ => globalAddr_ne_of_name hne) (by simp [globalAddr])
    obtain ⟨σ', hrun_rest, hdl_rest, hfr_rest⟩ := ih hnd_rest σ₁
      (fun r c => by rw [hpres _ _ (by discharge_name_ne)]; exact hLogits r c)
      (fun r => by rw [hpres _ _ (by discharge_name_ne)]; exact hTargets r)
      (fun r => by rw [hpres _ _ (by discharge_name_ne)]; exact hLse r)
      (by rw [hpres _ _ (by discharge_name_ne)]; exact hDLoss)
      (by rw [hpres _ _ (by discharge_name_ne)]; exact hAC)
      ⟨by rw [hpres _ _ (by discharge_name_ne)]; exact hConsts.1,
       by rw [hpres _ _ (by discharge_name_ne)]; exact hConsts.2⟩
    refine ⟨σ', by simp [runBwdSchedule, hrun₁, hrun_rest], ?_, ?_⟩
    · intro j hj c
      rcases List.mem_cons.1 hj with rfl | hjrest
      · rw [hfr_rest _ fun k hk => ⟨fun c' => globalAddr_ne_of_offset (by
            intro heq
            have hjk : j.val ≠ k.val := fun h => hnotmem (Fin.ext h ▸ hk)
            have hdiv : (j.val * v + c.val) / v = (k.val * v + c'.val) / v := congrArg (· / v) heq
            rw [Nat.mul_comm j.val v, Nat.mul_comm k.val v,
              Nat.mul_add_div hv, Nat.mul_add_div hv,
              Nat.div_eq_of_lt c.isLt, Nat.div_eq_of_lt c'.isLt] at hdiv
            omega), by simp [globalAddr]⟩]
        exact hdl₁ c
      · exact hdl_rest j hjrest c
    · intro p hp
      have hp_i := hp i List.mem_cons_self
      rw [hfr_rest p fun k hk => hp k (List.mem_cons_of_mem i hk), hfr₁ p hp_i.1 hp_i.2]

/-- **Headline Stage 3 (whole-grid, schedule-independent).** For ANY `RoundingModel R`,
ANY `Nodup` covering CTA schedule `sched : List (Fin n)`, and ANY per-CTA loop permutations,
Stage 3 writes exact `Spec.backward` into `DLogits[i, c]` for all `i, c` (both active and
all-ignored batches) and preserves all cells outside `DLogits`. -/
theorem bwd_grid_schedule (R : RoundingModel) {n v : Nat} (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (logits : Logits n v) (targets : Targets n) (hvalid : TargetsValid v ignoreIndex targets)
    (dLoss : ℝ)
    (assignBwd : Fin n → List Nat → Agent)
    (hAB : ∀ i is, (assignBwd i is).cta? = some ⟨0, [i.val]⟩)
    (ordBwd : Fin n → List (List Nat))
    (hPB : ∀ i, (ordBwd i).Perm ((List.range v).map fun c => [c]))
    (sched : List (Fin n)) (hnd : sched.Nodup) (hcov : ∀ i : Fin n, i ∈ sched)
    (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hLse : ∀ i : Fin n, σ.cell (globalAddr `Lse i.val) = .of .fp32 (some (logSumExp (logits i))))
    (hDLoss : σ.cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss))
    (hAC : σ.cell (globalAddr `ActiveCount 0) =
      .of .fp32 (some (activeCount ignoreIndex targets : ℝ)))
    (hConsts : ConstsMatches σ) :
    ∃ σ', runBwdSchedule R n v assignBwd ordBwd sched σ = some σ' ∧
      (∀ (i : Fin n) (c : Fin v),
        σ'.cell (globalAddr `DLogits (i.val * v + c.val)) =
          Expr.storeCell R (.global 0) .fp32 .fp32 (some (backward logits targets dLoss i c))) ∧
      (∀ p, (∀ (i : Fin n) (c : Fin v), p ≠ globalAddr `DLogits (i.val * v + c.val)) →
        (∀ i : Fin n, p.space ≠ .fragment ⟨0, [i.val]⟩) → σ'.cell p = σ.cell p) := by
  obtain ⟨σ', hrun, hdl, hfr⟩ := runBwdSchedule_prefix_general R hv hv31 logits targets hvalid
    dLoss (activeCount ignoreIndex targets : ℝ) assignBwd hAB ordBwd hPB sched hnd σ
    hLogits hTargets hLse hDLoss hAC hConsts
  refine ⟨σ', hrun, fun i c => ?_, fun p hpD hpF => hfr p fun i _ => ⟨hpD i, hpF i⟩⟩
  rw [hdl i (hcov i) c]
  congr 2
  unfold backward backwardWith
  by_cases hc : activeCount ignoreIndex targets = 0
  · simp [hc]
    cases targetIndex? v ignoreIndex (targets i) <;> simp
  · have hpos : (0 : ℝ) < (activeCount ignoreIndex targets : ℝ) :=
      Nat.cast_pos.mpr (Nat.pos_of_ne_zero hc)
    simp only [hc, ↓reduceIte, hpos]
    cases targetIndex? v ignoreIndex (targets i) with
    | none => rfl
    | some k => dsimp only; ring

/-! ### Composed End-to-End Forward + Backward Execution -/

/-- Full 3-stage composed execution: Stage 1 (`rowFwd`) -> Stage 2 (`mean`) -> Stage 3 (`bwd`). -/
def execFull (R : RoundingModel) (n v : Nat)
    (assignExp assignTgt assignBwd : Fin n → List Nat → Agent)
    (ordExp ordTgt ordBwd : Fin n → List (List Nat))
    (schedFwd schedBwd : List (Fin n)) (σ : DistState) : Option DistState := do
  let s1 ← runRowFwdSchedule R n v assignExp assignTgt ordExp ordTgt schedFwd σ
  let s2 ← execMean R n s1
  runBwdSchedule R n v assignBwd ordBwd schedBwd s2

/-- **Headline End-to-End (active batch `0 < activeCount`).** Composing Stage 1 -> Stage 2 ->
Stage 3 under any `Nodup` covering schedules, any thread assignments, any `T.Parallel(V)`
permutations, and any exact-fp32 `RoundingModel R` (in particular `RoundingModel.triv`)
succeeds and writes exact `Spec.forward`, `activeCount`, and `Spec.backward`, preserving all
unrelated global memory. -/
theorem full_active_correct (R : RoundingModel) (hR : ∀ x, R.round .fp32 x = x)
    {n v : Nat} (hn : 0 < n) (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (logits : Logits n v) (targets : Targets n)
    (hvalid : TargetsValid v ignoreIndex targets)
    (hpos : 0 < activeCount ignoreIndex targets) (dLoss : ℝ)
    (assignExp assignTgt assignBwd : Fin n → List Nat → Agent)
    (hAE : ∀ i is, (assignExp i is).cta? = some ⟨0, [i.val]⟩)
    (hAT : ∀ i is, (assignTgt i is).cta? = some ⟨0, [i.val]⟩)
    (hAB : ∀ i is, (assignBwd i is).cta? = some ⟨0, [i.val]⟩)
    (ordExp ordTgt ordBwd : Fin n → List (List Nat))
    (hPExp : ∀ i, (ordExp i).Perm ((List.range v).map fun c => [c]))
    (hPTgt : ∀ i, (ordTgt i).Perm ((List.range v).map fun c => [c]))
    (hPB : ∀ i, (ordBwd i).Perm ((List.range v).map fun c => [c]))
    (schedFwd schedBwd : List (Fin n))
    (hndF : schedFwd.Nodup) (hcovF : ∀ i : Fin n, i ∈ schedFwd)
    (hndB : schedBwd.Nodup) (hcovB : ∀ i : Fin n, i ∈ schedBwd)
    (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hDLoss : σ.cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss))
    (hConsts : ConstsMatches σ) :
    ∃ σ', ∃ val : ℝ,
      execFull R n v assignExp assignTgt assignBwd ordExp ordTgt ordBwd schedFwd schedBwd σ =
        some σ' ∧
      forward logits targets = some val ∧
      σ'.cell (globalAddr `Out 0) = .of .fp32 (some val) ∧
      σ'.cell (globalAddr `ActiveCount 0) = .of .fp32 (some (activeCount ignoreIndex targets : ℝ)) ∧
      (∀ (i : Fin n) (c : Fin v),
        σ'.cell (globalAddr `DLogits (i.val * v + c.val)) =
          .of .fp32 (some (backward logits targets dLoss i c))) ∧
      (∀ p,
        (∀ i : Fin n, p ≠ globalAddr `Lse i.val ∧ p ≠ globalAddr `RowLoss i.val ∧
          p ≠ globalAddr `Active i.val ∧ p.space ≠ .fragment ⟨0, [i.val]⟩) →
        p ≠ globalAddr `Out 0 → p ≠ globalAddr `ActiveCount 0 →
        (∀ (i : Fin n) (c : Fin v), p ≠ globalAddr `DLogits (i.val * v + c.val)) →
        σ'.cell p = σ.cell p) := by
  obtain ⟨s1, h1, hout1, hfr1⟩ := rowFwd_grid_schedule R hv hv31 logits targets hvalid
    assignExp assignTgt hAE hAT ordExp ordTgt hPExp hPTgt schedFwd hndF hcovF σ
    hLogits hTargets hConsts
  have hRL1 : ∀ i : Fin n, s1.cell (globalAddr `RowLoss i.val) =
      .of .fp32 (some (maskedRowLoss ignoreIndex (logits i) (targets i))) := fun i => by
    rw [(hout1 i).2.1, storeCell_fp32_of_round_id R hR]
  have hAct1 : ∀ i : Fin n, s1.cell (globalAddr `Active i.val) =
      .of .fp32 (some (if targets i ≠ ignoreIndex then 1 else 0)) := fun i => by
    rw [(hout1 i).2.2, storeCell_fp32_of_round_id R hR]
  obtain ⟨s2, val, h2, hfwd, hOut2, hAC2, hfr2⟩ :=
    mean_eval_active R hn logits targets hpos s1 hRL1 hAct1
  have hpres12 : ∀ (nm : String) (off : Nat),
      (Lean.Name.str .anonymous nm).toString ≠ (`Lse).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`RowLoss).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`Active).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`ActiveCount).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`Out).toString →
      s2.cell (globalAddr (.str .anonymous nm) off) = σ.cell (globalAddr (.str .anonymous nm) off) := by
    intro nm off hL hR' hA hAC hO
    rw [hfr2 _ (globalAddr_ne_of_name hAC) (globalAddr_ne_of_name hO) (by simp [globalAddr]),
      hfr1 _ fun _ => ⟨globalAddr_ne_of_name hL, globalAddr_ne_of_name hR',
        globalAddr_ne_of_name hA, by simp [globalAddr]⟩]
  have hLse2 : ∀ i : Fin n, s2.cell (globalAddr `Lse i.val) = .of .fp32 (some (logSumExp (logits i))) := by
    intro i
    rw [hfr2 _ (globalAddr_ne_of_name (by discharge_name_ne))
      (globalAddr_ne_of_name (by discharge_name_ne)) (by simp [globalAddr]),
      (hout1 i).1, storeCell_fp32_of_round_id R hR]
  have hAC2' : s2.cell (globalAddr `ActiveCount 0) =
      .of .fp32 (some (activeCount ignoreIndex targets : ℝ)) := by
    rw [hAC2, storeCell_fp32_of_round_id R hR]
  obtain ⟨s3, h3, hdl3, hfr3⟩ := bwd_grid_schedule R hv hv31 logits targets hvalid dLoss
    assignBwd hAB ordBwd hPB schedBwd hndB hcovB s2
    (fun r c => by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hLogits r c)
    (fun r => by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hTargets r)
    hLse2
    (by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hDLoss)
    hAC2'
    ⟨by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
        (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hConsts.1,
     by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
        (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hConsts.2⟩
  refine ⟨s3, val, by simp [execFull, h1, h2, h3], hfwd, ?_, ?_, ?_, ?_⟩
  · rw [hfr3 _ (fun _ _ => globalAddr_ne_of_name (by discharge_name_ne)) (fun _ => by simp [globalAddr]),
      hOut2, storeCell_fp32_of_round_id R hR]
  · rw [hfr3 _ (fun _ _ => globalAddr_ne_of_name (by discharge_name_ne)) (fun _ => by simp [globalAddr]),
      hAC2']
  · intro i c
    rw [hdl3 i c, storeCell_fp32_of_round_id R hR]
  · intro p hp1 hpO hpAC hpD
    rw [hfr3 p hpD (fun i => (hp1 i).2.2.2),
      hfr2 p hpAC hpO (hp1 ⟨0, hn⟩).2.2.2,
      hfr1 p hp1]

/-- **Headline End-to-End (all-ignored batch `activeCount = 0`).** `Spec.forward = none`,
`ActiveCount[0] = 0`, `Out[0] = 0`, and every gradient cell `DLogits[i, c] = 0` matches
`Spec.backward`. -/
theorem full_allIgnored_correct (R : RoundingModel) (hR : ∀ x, R.round .fp32 x = x)
    {n v : Nat} (hn : 0 < n) (hv : 0 < v) (hv31 : v < 2 ^ 31)
    (logits : Logits n v) (targets : Targets n)
    (hzero : activeCount ignoreIndex targets = 0) (dLoss : ℝ)
    (assignExp assignTgt assignBwd : Fin n → List Nat → Agent)
    (hAE : ∀ i is, (assignExp i is).cta? = some ⟨0, [i.val]⟩)
    (hAT : ∀ i is, (assignTgt i is).cta? = some ⟨0, [i.val]⟩)
    (hAB : ∀ i is, (assignBwd i is).cta? = some ⟨0, [i.val]⟩)
    (ordExp ordTgt ordBwd : Fin n → List (List Nat))
    (hPExp : ∀ i, (ordExp i).Perm ((List.range v).map fun c => [c]))
    (hPTgt : ∀ i, (ordTgt i).Perm ((List.range v).map fun c => [c]))
    (hPB : ∀ i, (ordBwd i).Perm ((List.range v).map fun c => [c]))
    (schedFwd schedBwd : List (Fin n))
    (hndF : schedFwd.Nodup) (hcovF : ∀ i : Fin n, i ∈ schedFwd)
    (hndB : schedBwd.Nodup) (hcovB : ∀ i : Fin n, i ∈ schedBwd)
    (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hDLoss : σ.cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss))
    (hConsts : ConstsMatches σ) :
    ∃ σ',
      execFull R n v assignExp assignTgt assignBwd ordExp ordTgt ordBwd schedFwd schedBwd σ =
        some σ' ∧
      forward logits targets = none ∧
      σ'.cell (globalAddr `Out 0) = .of .fp32 (some 0) ∧
      σ'.cell (globalAddr `ActiveCount 0) = .of .fp32 (some 0) ∧
      (∀ (i : Fin n) (c : Fin v),
        σ'.cell (globalAddr `DLogits (i.val * v + c.val)) = .of .fp32 (some 0) ∧
        backward logits targets dLoss i c = 0) ∧
      (∀ p,
        (∀ i : Fin n, p ≠ globalAddr `Lse i.val ∧ p ≠ globalAddr `RowLoss i.val ∧
          p ≠ globalAddr `Active i.val ∧ p.space ≠ .fragment ⟨0, [i.val]⟩) →
        p ≠ globalAddr `Out 0 → p ≠ globalAddr `ActiveCount 0 →
        (∀ (i : Fin n) (c : Fin v), p ≠ globalAddr `DLogits (i.val * v + c.val)) →
        σ'.cell p = σ.cell p) := by
  have hall : ∀ i : Fin n, targets i = ignoreIndex := (activeCount_eq_zero_iff _ _).1 hzero
  have hvalid : TargetsValid v ignoreIndex targets := fun i hact => absurd (hall i) hact
  obtain ⟨s1, h1, hout1, hfr1⟩ := rowFwd_grid_schedule R hv hv31 logits targets hvalid
    assignExp assignTgt hAE hAT ordExp ordTgt hPExp hPTgt schedFwd hndF hcovF σ
    hLogits hTargets hConsts
  have hRL1 : ∀ i : Fin n, s1.cell (globalAddr `RowLoss i.val) =
      .of .fp32 (some (maskedRowLoss ignoreIndex (logits i) (targets i))) := fun i => by
    rw [(hout1 i).2.1, storeCell_fp32_of_round_id R hR]
  have hAct1 : ∀ i : Fin n, s1.cell (globalAddr `Active i.val) =
      .of .fp32 (some (if targets i ≠ ignoreIndex then 1 else 0)) := fun i => by
    rw [(hout1 i).2.2, storeCell_fp32_of_round_id R hR]
  obtain ⟨s2, h2, hfwd, hAC2, hOut2, hfr2⟩ :=
    mean_eval_allIgnored R hn logits targets hzero s1 hRL1 hAct1
  have hpres12 : ∀ (nm : String) (off : Nat),
      (Lean.Name.str .anonymous nm).toString ≠ (`Lse).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`RowLoss).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`Active).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`ActiveCount).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`Out).toString →
      s2.cell (globalAddr (.str .anonymous nm) off) = σ.cell (globalAddr (.str .anonymous nm) off) := by
    intro nm off hL hR' hA hAC hO
    rw [hfr2 _ (globalAddr_ne_of_name hAC) (globalAddr_ne_of_name hO) (by simp [globalAddr]),
      hfr1 _ fun _ => ⟨globalAddr_ne_of_name hL, globalAddr_ne_of_name hR',
        globalAddr_ne_of_name hA, by simp [globalAddr]⟩]
  have hLse2 : ∀ i : Fin n, s2.cell (globalAddr `Lse i.val) = .of .fp32 (some (logSumExp (logits i))) := by
    intro i
    rw [hfr2 _ (globalAddr_ne_of_name (by discharge_name_ne))
      (globalAddr_ne_of_name (by discharge_name_ne)) (by simp [globalAddr]),
      (hout1 i).1, storeCell_fp32_of_round_id R hR]
  have hAC2' : s2.cell (globalAddr `ActiveCount 0) =
      .of .fp32 (some (activeCount ignoreIndex targets : ℝ)) := by
    rw [hAC2, storeCell_fp32_of_round_id R hR, hzero]; simp
  obtain ⟨s3, h3, hdl3, hfr3⟩ := bwd_grid_schedule R hv hv31 logits targets hvalid dLoss
    assignBwd hAB ordBwd hPB schedBwd hndB hcovB s2
    (fun r c => by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hLogits r c)
    (fun r => by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hTargets r)
    hLse2
    (by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hDLoss)
    hAC2'
    ⟨by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
        (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hConsts.1,
     by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
        (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hConsts.2⟩
  refine ⟨s3, by simp [execFull, h1, h2, h3], hfwd, ?_, ?_, ?_, ?_⟩
  · rw [hfr3 _ (fun _ _ => globalAddr_ne_of_name (by discharge_name_ne)) (fun _ => by simp [globalAddr]),
      hOut2, storeCell_fp32_of_round_id R hR]
  · rw [hfr3 _ (fun _ _ => globalAddr_ne_of_name (by discharge_name_ne)) (fun _ => by simp [globalAddr]),
      hAC2, storeCell_fp32_of_round_id R hR]
  · intro i c
    have hb0 : backward logits targets dLoss i c = 0 := backward_allIgnored logits targets dLoss hall i c
    rw [hdl3 i c, hb0, storeCell_fp32_of_round_id R hR]
    exact ⟨rfl, rfl⟩
  · intro p hp1 hpO hpAC hpD
    rw [hfr3 p hpD (fun i => (hp1 i).2.2.2),
      hfr2 p hpAC hpO (hp1 ⟨0, hn⟩).2.2.2,
      hfr1 p hp1]

/-! ### Mandatory Negative Example: Counting Ignored Rows in the Mean Fails -/

def meanCountAllNames (cta : Cta) (n : Nat) : List (Lean.Name × Expr.Scalar) :=
  [(`bx, .integer 0),
   (`RowLoss, .region (globalVecRegion `RowLoss n)),
   (`ActiveCount, .region (globalVecRegion `ActiveCount 1)),
   (`Out, .region (globalVecRegion `Out 1)),
   (`loss_f, .region (fragVecRegion cta `loss_f n)),
   (`ones_f, .region (fragVecRegion cta `ones_f n)),
   (`total_loss, .region (fragVecRegion cta `total_loss 1)),
   (`total_cnt, .region (fragVecRegion cta `total_cnt 1))]

/-- Exact `Expr.step` execution of `meanCountAllEpilogue` (dividing by total `N`). -/
theorem meanCountAllEpilogue_eval (R : RoundingModel) (cta : Cta) (n : Nat)
    (s : DistState) (totLoss totCnt : ℝ) (_hpos : 0 < totCnt)
    (hL : s.cell (fragAddr cta `total_loss 0) = .of .fp32 (some totLoss))
    (hC : s.cell (fragAddr cta `total_cnt 0) = .of .fp32 (some totCnt)) :
    let f0 : Expr.Frame :=
      { memory := s, names := meanCountAllNames cta n,
        fixed := [`RowLoss, `ActiveCount, `Out, `loss_f, `ones_f, `total_loss, `total_cnt, `bx],
        floats := some (.real R) }
    let s1 := s.putCell (globalAddr `ActiveCount 0)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some totCnt))
    let s2 := s1.putCell (globalAddr `Out 0)
      (Expr.storeCell R (.global 0) .fp32 .fp32 (some (totLoss / totCnt)))
    ∃ f', meanCountAllEpilogue.foldlM Expr.step f0 = .ok f' ∧ f'.memory = s2 := by
  intro f0 s1 s2
  have hfl0 : f0.floats = some (.real R) := rfl
  have h0_lit := eval_int_lit f0 0 (by decide)
  have hcnt0 : Expr.eval f0 (.index `total_cnt [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some totCnt)) :=
    eval_1d_fp32 f0 R `total_cnt (fragAddr cta `total_cnt 0) 1 0 totCnt (by decide) hfl0 rfl
      h0_lit (by simpa [fragAddr] using hC)
  have haddr_ac : ({ globalAddr `ActiveCount 0 with offset := (globalAddr `ActiveCount 0).offset + 0 } : Addr) =
      globalAddr `ActiveCount 0 := by simp [globalAddr]
  let f1 : Expr.Frame := { f0 with memory := s1 }
  have hst1 : Expr.step f0 (.assign (.index `ActiveCount [.atIndex (.integer 0)])
      (.index `total_cnt [.atIndex (.integer 0)])) = .ok f1 := by
    simpa [haddr_ac, f1, s1] using
      step_store_1d_fp32 f0 R `ActiveCount (globalAddr `ActiveCount 0) 1 0 .fp32 totCnt
        (by decide) hfl0 rfl h0_lit hcnt0
  have hfl1 : f1.floats = some (.real R) := rfl
  have h0_lit1 := eval_int_lit f1 0 (by decide)
  have hL1 : s1.cell (fragAddr cta `total_loss 0) = .of .fp32 (some totLoss) := by
    rw [DistState.cell_putCell_ne _ (fragAddr_ne_globalAddr cta `total_loss `ActiveCount 0 0)]; exact hL
  have hC1 : s1.cell (fragAddr cta `total_cnt 0) = .of .fp32 (some totCnt) := by
    rw [DistState.cell_putCell_ne _ (fragAddr_ne_globalAddr cta `total_cnt `ActiveCount 0 0)]; exact hC
  have htotL_eval : Expr.eval f1 (.index `total_loss [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some totLoss)) :=
    eval_1d_fp32 f1 R `total_loss (fragAddr cta `total_loss 0) 1 0 totLoss (by decide) hfl1 rfl
      h0_lit1 (by simpa [fragAddr] using hL1)
  have htotC_eval : Expr.eval f1 (.index `total_cnt [.atIndex (.integer 0)]) =
      .ok (.float .fp32 (some totCnt)) :=
    eval_1d_fp32 f1 R `total_cnt (fragAddr cta `total_cnt 0) 1 0 totCnt (by decide) hfl1 rfl
      h0_lit1 (by simpa [fragAddr] using hC1)
  have hdiv : Expr.eval f1 (.binary .div (.index `total_loss [.atIndex (.integer 0)])
      (.index `total_cnt [.atIndex (.integer 0)])) = .ok (.float .fp32 (some (totLoss / totCnt))) := by
    rw [Expr.eval]
    · rw [htotL_eval, htotC_eval]
      simp only [hfl1, Bind.bind, Except.bind]
      change Except.ok (Expr.Scalar.float .fp32 (WithBot.realDiv (some totLoss) (some totCnt))) = _
      simp [WithBot.realDiv]
    all_goals intro h; cases h
  have haddr_out : ({ globalAddr `Out 0 with offset := (globalAddr `Out 0).offset + 0 } : Addr) =
      globalAddr `Out 0 := by simp [globalAddr]
  have hst2 : Expr.step f1 (.assign (.index `Out [.atIndex (.integer 0)])
      (.binary .div (.index `total_loss [.atIndex (.integer 0)])
        (.index `total_cnt [.atIndex (.integer 0)]))) = .ok { f1 with memory := s2 } := by
    simpa [haddr_out, s2] using
      step_store_1d_fp32 f1 R `Out (globalAddr `Out 0) 1 0 .fp32 (totLoss / totCnt)
        (by decide) hfl1 rfl h0_lit1 hdiv
  refine ⟨{ f1 with memory := s2 }, ?_, rfl⟩
  simp only [meanCountAllEpilogue, List.foldlM_cons, List.foldlM_nil, Bind.bind, Except.bind,
    Pure.pure, Except.pure, hst1, hst2]

/-- Negative-control Stage 2 (`meanCountAllBound n`) execution: uses A5.5 `T.fill(ones_f, 1)`
+ `T.reduce_sum` to count ALL `N` rows (including ignored rows) in the denominator. -/
def execMeanCountAll (R : RoundingModel) (n : Nat) (σ : DistState) : Option DistState :=
  let cta : Cta := ⟨0, [0]⟩
  let names := meanCountAllNames cta n
  let callFill : TileOpCall :=
    ⟨`T.fill, [(`buffer, some (.ident `ones_f)), (`value, some (.integer 1))]⟩
  let callSumL : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident `loss_f)), (`out, some (.ident `total_loss)),
      (`dim, some (.integer 0)), (`clear, none)]⟩
  let callSumC : TileOpCall :=
    ⟨`T.reduce_sum, [(`buffer, some (.ident `ones_f)), (`out, some (.ident `total_cnt)),
      (`dim, some (.integer 0)), (`clear, none)]⟩
  do
    let s1 ← (copyContract R (.cta cta) (globalVecRegion `RowLoss n)
      (fragVecRegion cta `loss_f n)).run σ
    let s2 ← callFill.run reduceLibrary (.cta cta) names s1
    let s3 ← callSumL.run reduceLibrary (.cta cta) names s2
    let s4 ← callSumC.run reduceLibrary (.cta cta) names s3
    let f0 : Expr.Frame :=
      { memory := s4, names := names,
        fixed := [`RowLoss, `ActiveCount, `Out, `loss_f, `ones_f, `total_loss, `total_cnt, `bx],
        floats := some (.real R) }
    match meanCountAllEpilogue.foldlM Expr.step f0 with
    | .ok f' => some f'.memory
    | .error _ => none

/-- Exact evaluation of the count-all negative control for every `RoundingModel R` and `0 < n`:
stores `ActiveCount[0] = n` and `Out[0] = (∑ i, rowLoss i) / n`. -/
theorem meanCountAll_eval (R : RoundingModel) {n : Nat} (hn : 0 < n) (σ : DistState)
    (rowLoss : Fin n → ℝ)
    (hRL : ∀ i : Fin n, σ.cell (globalAddr `RowLoss i.val) = .of .fp32 (some (rowLoss i))) :
    let totLoss := ∑ i : Fin n, rowLoss i
    ∃ σ', execMeanCountAll R n σ = some σ' ∧
      σ'.cell (globalAddr `ActiveCount 0) = Expr.storeCell R (.global 0) .fp32 .fp32 (some (n : ℝ)) ∧
      σ'.cell (globalAddr `Out 0) =
        Expr.storeCell R (.global 0) .fp32 .fp32 (some (totLoss / (n : ℝ))) ∧
      (∀ p, p ≠ globalAddr `ActiveCount 0 → p ≠ globalAddr `Out 0 →
        p.space ≠ .fragment ⟨0, [0]⟩ → σ'.cell p = σ.cell p) := by
  intro totLoss
  let cta : Cta := ⟨0, [0]⟩
  obtain ⟨s1, h1, hL1_raw, hfr1⟩ := copy_global_to_frag_spec R cta rfl
    (globalVecRegion `RowLoss n) (fragVecRegion cta `loss_f n) n
    rfl rfl rfl rfl rfl rfl rfl rfl σ
  have hfr1' : ∀ p, p.space ≠ .fragment cta → s1.cell p = σ.cell p := fun p hp =>
    hfr1 p fun hm => hp (by rw [mem_cells_1d_iff _ n rfl] at hm; obtain ⟨_, _, rfl⟩ := hm; rfl)
  obtain ⟨s2, h2, hones2, hfr2⟩ := fillOne_frag_spec cta `ones_f n (meanCountAllNames cta n) rfl s1
  have hfr2' : ∀ p, p.space ≠ .fragment cta → s2.cell p = s1.cell p := fun p hp =>
    hfr2 p fun hm => hp (by rw [mem_cells_1d_iff _ n rfl] at hm; obtain ⟨_, _, rfl⟩ := hm; rfl)
  let rlFn : Nat → ℝ := fun j => if h : j < n then rowLoss ⟨j, h⟩ else 0
  have hL2 : ∀ j < n, s2.cell (fragAddr cta `loss_f j) = .of .fp32 (some (rlFn j)) := by
    intro j hj
    have hnotmem : fragAddr cta `loss_f j ∉ (fragVecRegion cta `ones_f n).cells := by
      rw [mem_cells_1d_iff _ n rfl]
      rintro ⟨k, _, heq⟩
      have heq' : fragAddr cta `loss_f j = fragAddr cta `ones_f k := by
        simpa [fragVecRegion, fragAddr] using heq
      exact fragAddr_ne_of_name (by discharge_name_ne) heq'
    rw [hfr2 _ hnotmem]
    have hcell := hRL ⟨j, hj⟩
    have hsrc : { (globalVecRegion `RowLoss n).base with
        offset := (globalVecRegion `RowLoss n).base.offset + j } = globalAddr `RowLoss j := by
      simp [globalVecRegion, globalAddr]
    have hdst : { (fragVecRegion cta `loss_f n).base with
        offset := (fragVecRegion cta `loss_f n).base.offset + j } = fragAddr cta `loss_f j := by
      simp [fragVecRegion, fragAddr]
    have hc := hL1_raw j hj (by rw [hsrc, hcell]; rfl)
    rw [hdst, hsrc, hcell] at hc
    simpa [rlFn, hj] using hc
  obtain ⟨s3, h3, hs3, hfr3⟩ := reduceSum_frag_spec cta `loss_f `total_loss hn
    (meanCountAllNames cta n) rfl rfl s2 rlFn hL2
  have hones3 : ∀ j < n, s3.cell (fragAddr cta `ones_f j) = .of .fp32 (some 1) := fun j hj => by
    rw [hfr3 _ (fragAddr_ne_of_name (by discharge_name_ne))]; exact hones2 j hj
  obtain ⟨s4, h4, hs4, hfr4⟩ := reduceSum_frag_spec cta `ones_f `total_cnt hn
    (meanCountAllNames cta n) rfl rfl s3 (fun _ => 1) hones3
  have hL4 : s4.cell (fragAddr cta `total_loss 0) = .of .fp32 (some totLoss) := by
    rw [hfr4 _ (fragAddr_ne_of_name (by discharge_name_ne)), hs3]
    congr 2; exact Finset.sum_congr rfl fun i _ => by simp [rlFn, i.isLt]
  have hC4 : s4.cell (fragAddr cta `total_cnt 0) = .of .fp32 (some (n : ℝ)) := by
    simpa using hs4
  obtain ⟨f', h5, hfmem⟩ := meanCountAllEpilogue_eval R cta n s4 totLoss (n : ℝ)
    (Nat.cast_pos.mpr hn) hL4 hC4
  refine ⟨f'.memory, by simp [execMeanCountAll, cta, h1, h2, h3, h4, h5], ?_, ?_, ?_⟩
  · rw [hfmem, DistState.cell_putCell_ne _ (globalAddr_ne_of_name (by discharge_name_ne)),
      DistState.cell_putCell]
  · rw [hfmem, DistState.cell_putCell]
  · intro p hpA hpO hpF
    rw [hfmem, DistState.cell_putCell_ne _ hpO, DistState.cell_putCell_ne _ hpA]
    have hnf : ∀ (nm : Lean.Name) (off : Nat), p ≠ fragAddr cta nm off := fun nm off h =>
      hpF (by rw [h]; rfl)
    rw [hfr4 _ (hnf _ _), hfr3 _ (hnf _ _), hfr2' _ hpF, hfr1' _ hpF]

/-- For every vocabulary size `V ≥ 2`, every logit row `x`, and every target class `y : Fin V`,
`rowLoss x y > 0` strictly (because the other `V - 1 ≥ 1` classes carry strictly positive mass). -/
theorem rowLoss_pos_of_two_le {V : Nat} (hV : 2 ≤ V) (x : Row V) (y : Fin V) :
    0 < rowLoss x y := by
  unfold rowLoss logSumExp sumExp
  have hother : ∃ c : Fin V, c ≠ y := by
    by_cases hy : y.val = 0
    · exact ⟨⟨1, by omega⟩, fun h => by have hv1 := congrArg Fin.val h; dsimp only at hv1; omega⟩
    · exact ⟨⟨0, by omega⟩, fun h => by have hv0 := congrArg Fin.val h; dsimp only at hv0; omega⟩
  obtain ⟨c, hcy⟩ := hother
  have hlt : Real.exp (x y) < ∑ j : Fin V, Real.exp (x j) := by
    have hpair : Real.exp (x y) + Real.exp (x c) ≤ ∑ j : Fin V, Real.exp (x j) := by
      have hsub : ({y, c} : Finset (Fin V)) ⊆ Finset.univ := Finset.subset_univ _
      have hsum := Finset.sum_le_sum_of_subset_of_nonneg hsub fun j _ _ => (Real.exp_pos (x j)).le
      rwa [Finset.sum_pair (Ne.symm hcy)] at hsum
    linarith [Real.exp_pos (x c)]
  have hlog := (Real.lt_log_iff_exp_lt (sumExp_pos (by omega) x)).mpr hlt
  unfold sumExp at hlog
  linarith

/-- For every `V ≥ 2`, `rowGrad x y y < 0` strictly (because `softmax x y < 1`). -/
theorem rowGrad_target_neg_of_two_le {V : Nat} (hV : 2 ≤ V) (x : Row V) (y : Fin V) :
    rowGrad x y y < 0 := by
  unfold rowGrad softmax
  simp only [↓reduceIte]
  have hother : ∃ c : Fin V, c ≠ y := by
    by_cases hy : y.val = 0
    · exact ⟨⟨1, by omega⟩, fun h => by have hv1 := congrArg Fin.val h; dsimp only at hv1; omega⟩
    · exact ⟨⟨0, by omega⟩, fun h => by have hv0 := congrArg Fin.val h; dsimp only at hv0; omega⟩
  obtain ⟨c, hcy⟩ := hother
  have hlt : Real.exp (x y) < sumExp x := by
    unfold sumExp
    have hsub : ({y, c} : Finset (Fin V)) ⊆ Finset.univ := Finset.subset_univ _
    have hsum := Finset.sum_le_sum_of_subset_of_nonneg hsub fun j _ _ => (Real.exp_pos (x j)).le
    rw [Finset.sum_pair (Ne.symm hcy)] at hsum
    linarith [Real.exp_pos (x c)]
  have hdiv : Real.exp (x y) / sumExp x < 1 := (div_lt_one (sumExp_pos (by omega) x)).mpr hlt
  linarith

/-- Buggy end-to-end execution that replaces Stage 2 (`execMean`) with `execMeanCountAll`
(counting ignored rows in the mean denominator `N`). -/
def execFullCountAll (R : RoundingModel) (n v : Nat)
    (assignExp assignTgt assignBwd : Fin n → List Nat → Agent)
    (ordExp ordTgt ordBwd : Fin n → List (List Nat))
    (schedFwd schedBwd : List (Fin n)) (σ : DistState) : Option DistState := do
  let s1 ← runRowFwdSchedule R n v assignExp assignTgt ordExp ordTgt schedFwd σ
  let s2 ← execMeanCountAll R n s1
  runBwdSchedule R n v assignBwd ordBwd schedBwd s2

/-- **Headline Negative Theorem (Mandatory: counting ignored rows in the mean fails).**
For ANY batch with `0 < activeCount < n` (at least one active row and at least one ignored row),
ANY vocabulary size `2 ≤ v < 2^31`, ANY logits, ANY valid targets, and ANY nonzero upstream
`dLoss`, executing Stage 1 -> `execMeanCountAll` -> Stage 3 succeeds and strictly disagrees
with BOTH `Spec.forward` (storing `badLoss < goodLoss`) AND `Spec.backward` (storing
`badGrad ≠ backward logits targets dLoss i k` on every active row `i` at its target class `k`). -/
theorem meanCountAll_disagrees_forward_and_backward (R : RoundingModel)
    (hR : ∀ x, R.round .fp32 x = x)
    {n v : Nat} (hv2 : 2 ≤ v) (hv31 : v < 2 ^ 31)
    (logits : Logits n v) (targets : Targets n)
    (hvalid : TargetsValid v ignoreIndex targets)
    (hpos : 0 < activeCount ignoreIndex targets)
    (hign : activeCount ignoreIndex targets < n)
    (dLoss : ℝ) (hdLoss : dLoss ≠ 0)
    (assignExp assignTgt assignBwd : Fin n → List Nat → Agent)
    (hAE : ∀ i is, (assignExp i is).cta? = some ⟨0, [i.val]⟩)
    (hAT : ∀ i is, (assignTgt i is).cta? = some ⟨0, [i.val]⟩)
    (hAB : ∀ i is, (assignBwd i is).cta? = some ⟨0, [i.val]⟩)
    (ordExp ordTgt ordBwd : Fin n → List (List Nat))
    (hPExp : ∀ i, (ordExp i).Perm ((List.range v).map fun c => [c]))
    (hPTgt : ∀ i, (ordTgt i).Perm ((List.range v).map fun c => [c]))
    (hPB : ∀ i, (ordBwd i).Perm ((List.range v).map fun c => [c]))
    (schedFwd schedBwd : List (Fin n))
    (hndF : schedFwd.Nodup) (hcovF : ∀ i : Fin n, i ∈ schedFwd)
    (hndB : schedBwd.Nodup) (hcovB : ∀ i : Fin n, i ∈ schedBwd)
    (σ : DistState)
    (hLogits : LogitsMatches σ logits) (hTargets : TargetsMatches σ targets)
    (hDLoss : σ.cell (globalAddr `DLoss 0) = .of .fp32 (some dLoss))
    (hConsts : ConstsMatches σ) :
    ∃ σ', ∃ badLoss goodLoss : ℝ,
      execFullCountAll R n v assignExp assignTgt assignBwd ordExp ordTgt ordBwd schedFwd schedBwd σ =
        some σ' ∧
      forward logits targets = some goodLoss ∧
      σ'.cell (globalAddr `Out 0) = .of .fp32 (some badLoss) ∧
      badLoss < goodLoss ∧
      some badLoss ≠ forward logits targets ∧
      (∀ i : Fin n, targets i ≠ ignoreIndex →
        ∃ k : Fin v, ∃ badGrad : ℝ,
          targetIndex? v ignoreIndex (targets i) = some k ∧
          σ'.cell (globalAddr `DLogits (i.val * v + k.val)) = .of .fp32 (some badGrad) ∧
          badGrad ≠ backward logits targets dLoss i k) := by
  have hn : 0 < n := lt_trans hpos hign
  have hv : 0 < v := by omega
  obtain ⟨s1, h1, hout1, hfr1⟩ := rowFwd_grid_schedule R hv hv31 logits targets hvalid
    assignExp assignTgt hAE hAT ordExp ordTgt hPExp hPTgt schedFwd hndF hcovF σ
    hLogits hTargets hConsts
  have hRL1 : ∀ i : Fin n, s1.cell (globalAddr `RowLoss i.val) =
      .of .fp32 (some (maskedRowLoss ignoreIndex (logits i) (targets i))) := fun i => by
    rw [(hout1 i).2.1, storeCell_fp32_of_round_id R hR]
  obtain ⟨s2, h2, hAC2, hOut2, hfr2⟩ := meanCountAll_eval R hn s1
    (fun i => maskedRowLoss ignoreIndex (logits i) (targets i)) hRL1
  have hpres12 : ∀ (nm : String) (off : Nat),
      (Lean.Name.str .anonymous nm).toString ≠ (`Lse).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`RowLoss).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`Active).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`ActiveCount).toString →
      (Lean.Name.str .anonymous nm).toString ≠ (`Out).toString →
      s2.cell (globalAddr (.str .anonymous nm) off) = σ.cell (globalAddr (.str .anonymous nm) off) := by
    intro nm off hL hR' hA hAC hO
    rw [hfr2 _ (globalAddr_ne_of_name hAC) (globalAddr_ne_of_name hO) (by simp [globalAddr]),
      hfr1 _ fun _ => ⟨globalAddr_ne_of_name hL, globalAddr_ne_of_name hR',
        globalAddr_ne_of_name hA, by simp [globalAddr]⟩]
  have hLse2 : ∀ i : Fin n, s2.cell (globalAddr `Lse i.val) = .of .fp32 (some (logSumExp (logits i))) := by
    intro i
    rw [hfr2 _ (globalAddr_ne_of_name (by discharge_name_ne))
      (globalAddr_ne_of_name (by discharge_name_ne)) (by simp [globalAddr]),
      (hout1 i).1, storeCell_fp32_of_round_id R hR]
  have hAC2' : s2.cell (globalAddr `ActiveCount 0) = .of .fp32 (some (n : ℝ)) := by
    rw [hAC2, storeCell_fp32_of_round_id R hR]
  obtain ⟨s3, h3, hdl3, hfr3⟩ := runBwdSchedule_prefix_general R hv hv31 logits targets hvalid
    dLoss (n : ℝ) assignBwd hAB ordBwd hPB schedBwd hndB s2
    (fun r c => by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hLogits r c)
    (fun r => by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hTargets r)
    hLse2
    (by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
      (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hDLoss)
    hAC2'
    ⟨by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
        (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hConsts.1,
     by rw [hpres12 _ _ (by discharge_name_ne) (by discharge_name_ne)
        (by discharge_name_ne) (by discharge_name_ne) (by discharge_name_ne)]; exact hConsts.2⟩
  -- Total masked loss is strictly positive because `activeCount > 0` and `V ≥ 2`.
  let totLoss := ∑ i : Fin n, maskedRowLoss ignoreIndex (logits i) (targets i)
  have htotPos : 0 < totLoss := by
    have hnonneg : ∀ i ∈ (Finset.univ : Finset (Fin n)),
        0 ≤ maskedRowLoss ignoreIndex (logits i) (targets i) := by
      intro i _
      unfold maskedRowLoss
      cases targetIndex? v ignoreIndex (targets i) with
      | none => exact le_rfl
      | some k => exact (rowLoss_pos_of_two_le hv2 (logits i) k).le
    have hex : ∃ i ∈ (Finset.univ : Finset (Fin n)),
        0 < maskedRowLoss ignoreIndex (logits i) (targets i) := by
      have hne : (Finset.univ.filter fun i : Fin n => targets i ≠ ignoreIndex).Nonempty :=
        Finset.card_pos.mp hpos
      obtain ⟨i, hi⟩ := hne
      have hact : targets i ≠ ignoreIndex := (Finset.mem_filter.mp hi).2
      obtain ⟨k, hk_some, _⟩ := targetIndex?_isSome_of_valid hvalid hact
      refine ⟨i, Finset.mem_univ i, ?_⟩
      simpa [maskedRowLoss, hk_some] using rowLoss_pos_of_two_le hv2 (logits i) k
    exact Finset.sum_pos' hnonneg hex
  have hcPosR : (0 : ℝ) < (activeCount ignoreIndex targets : ℝ) := Nat.cast_pos.mpr hpos
  have hnPosR : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hltR : (activeCount ignoreIndex targets : ℝ) < (n : ℝ) := Nat.cast_lt.mpr hign
  have hbadLtGood : totLoss / (n : ℝ) < totLoss / (activeCount ignoreIndex targets : ℝ) :=
    div_lt_div_of_pos_left htotPos hcPosR hltR
  refine ⟨s3, totLoss / (n : ℝ), totLoss / (activeCount ignoreIndex targets : ℝ),
    by simp [execFullCountAll, h1, h2, h3],
    forwardWith_of_activeCount_pos ignoreIndex logits targets hpos, ?_, hbadLtGood, ?_, ?_⟩
  · rw [hfr3 _ (fun _ _ => ⟨fun _ => globalAddr_ne_of_name (by discharge_name_ne), by simp [globalAddr]⟩),
      hOut2, storeCell_fp32_of_round_id R hR]
  · unfold forward
    rw [forwardWith_of_activeCount_pos ignoreIndex logits targets hpos]
    intro heq
    exact hbadLtGood.ne (Option.some.inj heq)
  · intro i hact
    obtain ⟨k, hk_some, _⟩ := targetIndex?_isSome_of_valid hvalid hact
    have hcell := hdl3 i (hcovB i) k
    rw [hk_some, if_pos hnPosR, storeCell_fp32_of_round_id R hR] at hcell
    refine ⟨k, rowGrad (logits i) k k * (dLoss / (n : ℝ)), hk_some, hcell, ?_⟩
    unfold backward backwardWith
    have hcne : activeCount ignoreIndex targets ≠ 0 := Nat.ne_of_gt hpos
    simp only [hcne, ↓reduceIte, hk_some]
    intro heq
    have hrg : rowGrad (logits i) k k ≠ 0 := (rowGrad_target_neg_of_two_le hv2 (logits i) k).ne
    have hmul_eq : rowGrad (logits i) k k * dLoss * (n : ℝ)⁻¹ =
        rowGrad (logits i) k k * dLoss * (activeCount ignoreIndex targets : ℝ)⁻¹ := by
      linarith [show rowGrad (logits i) k k * (dLoss / (n : ℝ)) =
          rowGrad (logits i) k k * dLoss * (n : ℝ)⁻¹ by ring,
        show dLoss * rowGrad (logits i) k k / (activeCount ignoreIndex targets : ℝ) =
          rowGrad (logits i) k k * dLoss * (activeCount ignoreIndex targets : ℝ)⁻¹ by ring]
    have hprod_ne : rowGrad (logits i) k k * dLoss ≠ 0 := mul_ne_zero hrg hdLoss
    have hinv_eq : ((n : ℝ)⁻¹ : ℝ) = ((activeCount ignoreIndex targets : ℝ)⁻¹ : ℝ) :=
      mul_left_cancel₀ hprod_ne hmul_eq
    have hneq : (n : ℝ) = (activeCount ignoreIndex targets : ℝ) := inv_injective hinv_eq
    linarith

/-! ### Axiom and trust audits on all headline theorems -/

#axiomsClean name_str_toString_ne
#axiomsClean copy_global_to_frag_spec
#axiomsClean copy_frag_to_global_spec
#axiomsClean reduceSum_frag_spec
#axiomsClean reduceMax_frag_spec
#axiomsClean fillOne_frag_spec
#axiomsClean rowExpLoop_holds
#axiomsClean rowExpLoop_perm_correct
#axiomsClean rowTargetLoop_holds
#axiomsClean rowTargetLoop_perm_correct
#axiomsClean bwdParallelLoop_holds
#axiomsClean bwdParallelLoop_perm_correct
#axiomsClean rowFwd_cta_eval
#axiomsClean rowFwd_grid_schedule
#axiomsClean mean_eval_active
#axiomsClean mean_eval_allIgnored
#axiomsClean bwd_cta_eval
#axiomsClean bwd_grid_schedule
#axiomsClean full_active_correct
#axiomsClean full_allIgnored_correct
#axiomsClean meanCountAll_eval
#axiomsClean meanCountAll_disagrees_forward_and_backward

#print_trust_assumptions rowFwd_grid_schedule
#print_trust_assumptions mean_eval_active
#print_trust_assumptions mean_eval_allIgnored
#print_trust_assumptions bwd_grid_schedule
#print_trust_assumptions full_active_correct
#print_trust_assumptions full_allIgnored_correct
#print_trust_assumptions meanCountAll_disagrees_forward_and_backward

end
end VeriTile.Bench.NanoGPT.CrossEntropy.TileLang
