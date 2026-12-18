import VeriTile.TileLang.EraseGemm
import VeriTile.Equiv.Judgment

/-!
# V3.4 (#252): Parametric TileLang GEMM Configuration, A5.8 Surface Link, and Admission

Defines the parametric problem shape `GemmShape` (`0 < M, 0 < N, 0 < K`), admitted
configuration `GemmConfig sh` quantifying over block sizes `(blockM, blockN, blockK)` with
positivity and divisibility preconditions (`blockM ∣ M`, `blockN ∣ N`, `blockK ∣ K`) AND
pipeline depth `numStages : Nat`, and proves:

1. Direct A5.8 quoted TileLang GEMM link (`quotedGemmPipelined` / `quotedGemmSerial` from
   `VeriTile.TileLang.EraseGemm`): admission, `LoopForm.erasePipelining` erasure to serial,
   `[T.copy, T.copy, T.gemm]` body elaboration, and Q5c checked pipeline schedule for every
   `cfg : GemmConfig sh`.
2. Parametric admission of every A5 contract step (`clearContract`, `copyContract`,
   `gemmContract` under `supportConservative`) for every CTA `(bx, by_)` in the
   `(N / blockN) × (M / blockM)` grid, every K-tile `kt < K / blockK`, and every
   multi-version shared-buffer slot `v : Nat`.
3. Exact mathematical GEMM specification `gemmSpecReal` / `gemmSpecCell` for an arbitrary
   `RoundingModel R`.
-/

namespace VeriTile.Bench.Equiv.GemmParams

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Erase VeriTile.TileLang.EraseGemm
open VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel RegionName)
open scoped BigOperators

/-! ## Problem shape and admitted TileLang GEMM configuration -/

/-- Problem dimensions `(M, N, K)` for `C[M, N] = A[M, K] * B[K, N]`. -/
structure GemmShape where
  M : Nat
  N : Nat
  K : Nat
  hM : 0 < M
  hN : 0 < N
  hK : 0 < K

/-- Admitted TileLang GEMM tiling and pipelining configuration for problem shape `sh`:
quantifies over arbitrary positive block sizes `(blockM, blockN, blockK)` dividing `(M, N, K)`
and arbitrary pipeline stage depth `numStages : Nat`. -/
structure GemmConfig (sh : GemmShape) where
  blockM : Nat
  blockN : Nat
  blockK : Nat
  numStages : Nat
  hBM_pos : 0 < blockM
  hBN_pos : 0 < blockN
  hBK_pos : 0 < blockK
  hBM_div : blockM ∣ sh.M
  hBN_div : blockN ∣ sh.N
  hBK_div : blockK ∣ sh.K

namespace GemmConfig

variable {sh : GemmShape} (cfg : GemmConfig sh)

/-- Number of CTAs along the `M` dimension (`M / blockM`). -/
def gridM : Nat := sh.M / cfg.blockM

/-- Number of CTAs along the `N` dimension (`N / blockN`). -/
def gridN : Nat := sh.N / cfg.blockN

/-- Number of `K`-reduction tiles (`K / blockK`). -/
def numKTiles : Nat := sh.K / cfg.blockK

theorem gridM_mul_blockM : cfg.gridM * cfg.blockM = sh.M :=
  Nat.div_mul_cancel cfg.hBM_div

theorem gridN_mul_blockN : cfg.gridN * cfg.blockN = sh.N :=
  Nat.div_mul_cancel cfg.hBN_div

theorem numKTiles_mul_blockK : cfg.numKTiles * cfg.blockK = sh.K :=
  Nat.div_mul_cancel cfg.hBK_div

theorem gridM_pos : 0 < cfg.gridM :=
  Nat.div_pos (Nat.le_of_dvd sh.hM cfg.hBM_div) cfg.hBM_pos

theorem gridN_pos : 0 < cfg.gridN :=
  Nat.div_pos (Nat.le_of_dvd sh.hN cfg.hBN_div) cfg.hBN_pos

theorem numKTiles_pos : 0 < cfg.numKTiles :=
  Nat.div_pos (Nat.le_of_dvd sh.hK cfg.hBK_div) cfg.hBK_pos

theorem blockM_le_M : cfg.blockM ≤ sh.M := Nat.le_of_dvd sh.hM cfg.hBM_div
theorem blockN_le_N : cfg.blockN ≤ sh.N := Nat.le_of_dvd sh.hN cfg.hBN_div
theorem blockK_le_K : cfg.blockK ≤ sh.K := Nat.le_of_dvd sh.hK cfg.hBK_div

/-! ### Direct A5.8 quoted TileLang GEMM surface connection -/

/-- A5.8 quoted surface admission, pipelining erasure to serial, `[T.copy, T.copy, T.gemm]`
body elaboration, and Q5c checked pipeline schedule for every admitted configuration `cfg`. -/
theorem a58_surface_erasure :
    quotedGemmPipelined.accepted = true ∧
    quotedGemmSerial.accepted = true ∧
    ((quotedGemmPipelinedAt cfg.numStages cfg.blockM cfg.blockN cfg.blockK).bind
        directKernelLoopForms).map (List.map LoopForm.erasePipelining) =
      (quotedGemmSerialAt cfg.blockM cfg.blockN cfg.blockK).bind directKernelLoopForms ∧
    (((quotedGemmPipelinedAt cfg.numStages cfg.blockM cfg.blockN cfg.blockK).bind
        directKernelLoopForms).bind (fun ls => (ls.flatMap (·.body)).mapM Statement.tileOp)).map
        (List.map (·.contract)) =
      .ok [`T.copy, `T.copy, `T.gemm] ∧
    GemmTileConfig.scheduleChecked cfg.numKTiles cfg.numStages =
      some (pipelineSteps cfg.numKTiles 3 GemmTileConfig.gemmOrder
        (GemmTileConfig.gemmStage cfg.numStages)) :=
  ⟨quotedGemmPipelined_accepted,
   quotedGemmSerial_accepted,
   quotedGemm_erasePipelining_eq_serial cfg.numStages cfg.blockM cfg.blockN cfg.blockK,
   quotedGemm_body_tileOps cfg.numStages cfg.blockM cfg.blockN cfg.blockK,
   GemmTileConfig.scheduleChecked_eq_some cfg.numKTiles cfg.numStages⟩

/-! ### Per-CTA `GemmTileConfig` matching `with T.Kernel(gridN, gridM) as (bx, by)` -/

/-- CTA identifier for grid coordinates `(bx, by_)` on rank 0. -/
def ctaOf (bx by_ : Nat) : Cta := ⟨0, [bx, by_]⟩

/-- Per-CTA A5 tiled GEMM configuration for CTA `(bx, by_)` of `cfg`, matching the
sub-tile offsets `A[by * blockM, kt * blockK]`, `B[kt * blockK, bx * blockN]`, and
`C[by * blockM, bx * blockN]` in row-major global tensors `A[M, K]`, `B[K, N]`, `C[M, N]`. -/
def tileConfig (bx by_ : Nat) : GemmTileConfig where
  cta := ctaOf bx by_
  blockM := cfg.blockM
  blockN := cfg.blockN
  blockK := cfg.blockK
  inputDType := .fp16
  accumDType := .fp32
  transA := false
  transB := false
  tileA kt :=
    { base := ⟨.global 0, ⟨"A"⟩, by_ * cfg.blockM * sh.K + kt * cfg.blockK⟩
      axes := [⟨cfg.blockM, sh.K⟩, ⟨cfg.blockK, 1⟩]
      dtype := .fp16 }
  tileB kt :=
    { base := ⟨.global 0, ⟨"B"⟩, kt * cfg.blockK * sh.N + bx * cfg.blockN⟩
      axes := [⟨cfg.blockK, sh.N⟩, ⟨cfg.blockN, 1⟩]
      dtype := .fp16 }
  accumName := ⟨"C_local"⟩
  tileC :=
    { base := ⟨.global 0, ⟨"C"⟩, by_ * cfg.blockM * sh.N + bx * cfg.blockN⟩
      axes := [⟨cfg.blockM, sh.N⟩, ⟨cfg.blockN, 1⟩]
      dtype := .fp16 }
  tileA_global _ := rfl
  tileB_global _ := rfl
  tileC_global := rfl

end GemmConfig

/-! ## Global matrix addresses, observer, and exact mathematical specification -/

/-- Global address of `A[r, k]` in row-major `M × K` storage on rank 0. -/
def addrA (sh : GemmShape) (r k : Nat) : Addr :=
  ⟨.global 0, ⟨"A"⟩, r * sh.K + k⟩

/-- Global address of `B[k, c]` in row-major `K × N` storage on rank 0. -/
def addrB (sh : GemmShape) (k c : Nat) : Addr :=
  ⟨.global 0, ⟨"B"⟩, k * sh.N + c⟩

/-- Global address of `C[r, c]` in row-major `M × N` storage on rank 0. -/
def addrC (sh : GemmShape) (r c : Nat) : Addr :=
  ⟨.global 0, ⟨"C"⟩, r * sh.N + c⟩

/-- The set of all `M × N` global output addresses of `C`. -/
def matCSet (sh : GemmShape) : Set Addr :=
  {p | ∃ r < sh.M, ∃ c < sh.N, p = addrC sh r c}

/-- Whole-matrix observation of `C[0..M, 0..N)` from a distributed cell map. -/
def observeC (sh : GemmShape) (cells : Addr → MemCell) : Fin sh.M → Fin sh.N → MemCell :=
  fun r c => cells (addrC sh r.val c.val)

/-- A global-memory observer that depends only on `.global 0` cells (ignoring CTA-private
`.shared` and `.fragment` scratch spaces). -/
def GlobalObserver {O : Type} (obs : (Addr → MemCell) → O) : Prop :=
  ∀ c₁ c₂ : Addr → MemCell,
    (∀ p : Addr, p.space = .global 0 → c₁ p = c₂ p) → obs c₁ = obs c₂

theorem observeC_globalObserver (sh : GemmShape) : GlobalObserver (observeC sh) := by
  intro c₁ c₂ h
  funext r c
  exact h (addrC sh r.val c.val) rfl

noncomputable section

/-- Value read from global `A[r, k]` and stored into FP16 shared memory under `R`. -/
def aVal (R : RoundingModel) (sh : GemmShape) (σ : DistState) (r k : Nat) : ℝ :=
  R.round .fp16 ((readFloat .fp16 (σ.cell (addrA sh r k))).unbotD 0)

/-- Value read from global `B[k, c]` and stored into FP16 shared memory under `R`. -/
def bVal (R : RoundingModel) (sh : GemmShape) (σ : DistState) (k c : Nat) : ℝ :=
  R.round .fp16 ((readFloat .fp16 (σ.cell (addrB sh k c))).unbotD 0)

/-- Exact real matrix product `Σ_{k < K} aVal(r, k) * bVal(k, c)` (accumulated in `C_local`). -/
def gemmSpecReal (R : RoundingModel) (sh : GemmShape) (σ : DistState) (r c : Nat) : ℝ :=
  ∑ k ∈ Finset.range sh.K, aVal R sh σ r k * bVal R sh σ k c

/-- Final global FP16 output cell written to `C[r, c]` after the epilogue copy under `R`. -/
def gemmSpecCell (R : RoundingModel) (sh : GemmShape) (σ : DistState) (r c : Nat) : MemCell :=
  ⟨.fp16, some (R.round .fp16 (gemmSpecReal R sh σ r c))⟩

end

/-! ## Address arithmetic lemmas for `tileConfig` -/

theorem tileA_addrAt {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ kt m k : Nat) :
    ((cfg.tileConfig bx by_).tileA kt).addrAt [m, k] =
      addrA sh (by_ * cfg.blockM + m) (kt * cfg.blockK + k) := by
  simp only [GemmConfig.tileConfig, Region.addrAt, offsetOf, addrA, Nat.mul_one, Nat.add_zero]
  congr 1
  rw [Nat.add_mul]
  omega

theorem tileB_addrAt {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ kt k n : Nat) :
    ((cfg.tileConfig bx by_).tileB kt).addrAt [k, n] =
      addrB sh (kt * cfg.blockK + k) (bx * cfg.blockN + n) := by
  simp only [GemmConfig.tileConfig, Region.addrAt, offsetOf, addrB, Nat.mul_one, Nat.add_zero]
  congr 1
  rw [Nat.add_mul]
  omega

theorem tileC_addrAt {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ m n : Nat) :
    (cfg.tileConfig bx by_).tileC.addrAt [m, n] =
      addrC sh (by_ * cfg.blockM + m) (bx * cfg.blockN + n) := by
  simp only [GemmConfig.tileConfig, Region.addrAt, offsetOf, addrC, Nat.mul_one, Nat.add_zero]
  congr 1
  rw [Nat.add_mul]
  omega

theorem mem_tileC_cells_iff {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ : Nat) {p : Addr} :
    p ∈ (cfg.tileConfig bx by_).tileC.cells ↔
      ∃ m < cfg.blockM, ∃ n < cfg.blockN,
        p = addrC sh (by_ * cfg.blockM + m) (bx * cfg.blockN + n) := by
  rw [mem_cells, Region.addrs, List.mem_map]
  constructor
  · rintro ⟨idx, hidx, rfl⟩
    have hb := mem_indices.1 hidx
    simp only [GemmConfig.tileConfig, Region.extents, List.map] at hb
    rcases idx with _ | ⟨m, _ | ⟨n, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hb
    exact ⟨m, hb.1, n, hb.2, tileC_addrAt cfg bx by_ m n⟩
  · rintro ⟨m, hm, n, hn, rfl⟩
    refine ⟨[m, n], mem_indices.2 ?_, tileC_addrAt cfg bx by_ m n⟩
    simp [GemmConfig.tileConfig, Region.extents, inBounds, hm, hn]

theorem tileC_cells_subset_matCSet {sh : GemmShape} (cfg : GemmConfig sh)
    {bx by_ : Nat} (hbx : bx < cfg.gridN) (hby : by_ < cfg.gridM) :
    (cfg.tileConfig bx by_).tileC.cells ⊆ matCSet sh := by
  intro p hp
  obtain ⟨m, hm, n, hn, rfl⟩ := (mem_tileC_cells_iff cfg bx by_).1 hp
  have hr : by_ * cfg.blockM + m < sh.M := by
    have h1 : (by_ + 1) * cfg.blockM ≤ cfg.gridM * cfg.blockM :=
      Nat.mul_le_mul_right cfg.blockM hby
    rw [cfg.gridM_mul_blockM] at h1
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hc : bx * cfg.blockN + n < sh.N := by
    have h1 : (bx + 1) * cfg.blockN ≤ cfg.gridN * cfg.blockN :=
      Nat.mul_le_mul_right cfg.blockN hbx
    rw [cfg.gridN_mul_blockN] at h1
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  exact ⟨by_ * cfg.blockM + m, hr, bx * cfg.blockN + n, hc, rfl⟩

/-! ## Parametric `Nodup` and A5 admission lemmas for arbitrary `(blockM, blockN, blockK)` -/

private theorem indices_nodup : ∀ ns : List Nat, (indices ns).Nodup
  | [] => by simp [indices]
  | n :: ns => by
    simp only [indices]
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => (indices_nodup ns).map (fun _ _ h => List.cons.inj h |>.2), ?_⟩
    exact List.pairwise_lt_range.imp fun {a b} hab => by
      intro x hx hy
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
      obtain ⟨_, _, hEq⟩ := List.mem_map.1 hy
      have := (List.cons.inj hEq).1
      omega

private theorem expand_inj_on_squeeze (ns : List Nat) :
    ∀ {j₁ j₂ : List Nat}, inBounds j₁ (squeeze ns) = true → inBounds j₂ (squeeze ns) = true →
      expand ns j₁ = expand ns j₂ → j₁ = j₂ := by
  induction ns with
  | nil =>
    intro j₁ j₂ h₁ h₂ _
    cases j₁ <;> cases j₂ <;> simp [squeeze, inBounds] at h₁ h₂ ⊢
  | cons n ns ih =>
    intro j₁ j₂ h₁ h₂ heq
    by_cases hn : n = 1
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_true_eq_false, decide_false,
        Bool.false_eq_true, ↓reduceIte] at h₁ h₂
      simp only [expand, hn, ↓reduceIte, List.cons.injEq, true_and] at heq
      exact ih h₁ h₂ heq
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_false_eq_true, decide_true,
        ↓reduceIte] at h₁ h₂
      cases j₁ with
      | nil => simp [inBounds] at h₁
      | cons a₁ rest₁ =>
        cases j₂ with
        | nil => simp [inBounds] at h₂
        | cons a₂ rest₂ =>
          simp only [inBounds, Bool.and_eq_true, decide_eq_true_eq] at h₁ h₂
          simp only [expand, hn, ↓reduceIte, List.headD_cons, List.tail_cons, List.cons.injEq] at heq
          exact congrArg₂ List.cons heq.1 (ih h₁.2 h₂.2 heq.2)

private theorem nodup_addrAt_2d (r : Region) (d₀ d₁ s₀ : Nat)
    (haxes : r.axes = [⟨d₀, s₀⟩, ⟨d₁, 1⟩]) (hle : d₁ ≤ s₀) :
    ((indices r.extents).map r.addrAt).Nodup := by
  have hext : r.extents = [d₀, d₁] := by simp [Region.extents, haxes]
  rw [List.nodup_map_iff_inj_on (indices_nodup r.extents)]
  intro x hx y hy haddr
  have hbx := mem_indices.1 hx
  have hby := mem_indices.1 hy
  rw [hext] at hbx hby
  rcases x with _ | ⟨m₁, _ | ⟨n₁, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hbx
  rcases y with _ | ⟨m₂, _ | ⟨n₂, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at hby
  have hoff := congrArg Addr.offset haddr
  simp only [Region.addrAt, haxes, offsetOf, Nat.mul_one, Nat.add_zero] at hoff
  have hlin : m₁ * s₀ + n₁ = m₂ * s₀ + n₂ := by omega
  have hm : m₁ = m₂ := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (m₁ + 1) * s₀ ≤ m₂ * s₀ := Nat.mul_le_mul_right s₀ hlt
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    · have : (m₂ + 1) * s₀ ≤ m₁ * s₀ := Nat.mul_le_mul_right s₀ hgt
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
  subst hm
  have hn : n₁ = n₂ := by omega
  subst hn
  rfl

private theorem nodup_copyIndices_2d (r : Region) (d₀ d₁ s₀ : Nat)
    (haxes : r.axes = [⟨d₀, s₀⟩, ⟨d₁, 1⟩]) (hle : d₁ ≤ s₀) :
    ((copyIndices r).map (fun j => r.addrAt (expand r.extents j))).Nodup := by
  have hnd := nodup_addrAt_2d r d₀ d₁ s₀ haxes hle
  unfold copyIndices
  rw [List.nodup_map_iff_inj_on (indices_nodup (squeeze r.extents))]
  intro j₁ hj₁ j₂ hj₂ haddr
  have hb₁ := mem_indices.1 hj₁
  have hb₂ := mem_indices.1 hj₂
  have hexp₁ : expand r.extents j₁ ∈ indices r.extents := mem_indices.2 (inBounds_expand hb₁)
  have hexp₂ : expand r.extents j₂ ∈ indices r.extents := mem_indices.2 (inBounds_expand hb₂)
  have heq_exp : expand r.extents j₁ = expand r.extents j₂ :=
    List.inj_on_of_nodup_map hnd hexp₁ hexp₂ haddr
  exact expand_inj_on_squeeze r.extents hb₁ hb₂ heq_exp

private theorem addrs_disjoint_of_space_ne {r₁ r₂ : Region}
    (h : r₁.base.space ≠ r₂.base.space) :
    r₁.addrs.all (fun p => !r₂.addrs.contains p) = true := by
  rw [List.all_eq_true]
  intro p hp
  cases hc : r₂.addrs.contains p with
  | false => rfl
  | true =>
    have h1 : p.space = r₁.base.space := space_of_mem_addrs hp
    have h2 : p.space = r₂.base.space := space_of_mem_addrs (List.contains_iff_mem.mp hc)
    exact absurd (h1.symm.trans h2) h

/-- Parametric A5.5 admission of `T.clear(C_local)` for every configuration and CTA. -/
theorem clear_pre_holds {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ : Nat) :
    let tc := cfg.tileConfig bx by_
    FillOk (.cta tc.cta) tc.accumC
      (MemCell.of tc.accumC.dtype (VeriTile.Triton.BlockState.defaultCarrier tc.accumC.dtype)) := by
  refine ⟨rfl, rfl, ?_⟩
  rw [ViewName.visible_iff_accessible]
  simp [GemmConfig.tileConfig, GemmTileConfig.accumC, Accessible, Agent.within, Agent.cta?]

theorem clear_runs {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ : Nat) (σ : DistState) :
    let tc := cfg.tileConfig bx by_
    ((clearContract (.cta tc.cta) tc.accumC).run σ).isSome = true := by
  have hpre := clear_pre_holds cfg bx by_
  simp [clearContract, fillContract, writeContract, Contract.run, hpre]

/-- Parametric A5.2 admission of `T.copy(tileA kt, A_shared[v])` for every configuration,
CTA, K-tile, and version slot. -/
theorem copyA_admits {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ kt v : Nat) :
    let tc := cfg.tileConfig bx by_
    copyAdmits (.cta tc.cta) (tc.tileA kt) (tc.sharedA v) = true := by
  intro tc
  have hdisj : (tc.tileA kt).addrs.all (fun p => !(tc.sharedA v).addrs.contains p) = true :=
    addrs_disjoint_of_space_ne (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA])
  have hnd : ((copyIndices (tc.sharedA v)).map
      (fun j => (tc.sharedA v).addrAt (expand (tc.sharedA v).extents j))).Nodup :=
    nodup_copyIndices_2d (tc.sharedA v) cfg.blockM cfg.blockK cfg.blockK
      (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, denseAxes]) (Nat.le_refl _)
  unfold copyAdmits
  rw [hdisj, decide_eq_true hnd]
  simp [tc, GemmConfig.tileConfig, GemmConfig.ctaOf, GemmTileConfig.sharedA,
    Agent.cta?, copySpace, copyDTypes, isFragment, Region.extents, denseAxes_extents]

/-- Parametric A5.2 admission of `T.copy(tileB kt, B_shared[v])` for every configuration,
CTA, K-tile, and version slot. -/
theorem copyB_admits {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ kt v : Nat) :
    let tc := cfg.tileConfig bx by_
    copyAdmits (.cta tc.cta) (tc.tileB kt) (tc.sharedB v) = true := by
  intro tc
  have hdisj : (tc.tileB kt).addrs.all (fun p => !(tc.sharedB v).addrs.contains p) = true :=
    addrs_disjoint_of_space_ne (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedB])
  have hnd : ((copyIndices (tc.sharedB v)).map
      (fun j => (tc.sharedB v).addrAt (expand (tc.sharedB v).extents j))).Nodup :=
    nodup_copyIndices_2d (tc.sharedB v) cfg.blockK cfg.blockN cfg.blockN
      (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedB, denseAxes]) (Nat.le_refl _)
  unfold copyAdmits
  rw [hdisj, decide_eq_true hnd]
  simp [tc, GemmConfig.tileConfig, GemmConfig.ctaOf, GemmTileConfig.sharedB,
    Agent.cta?, copySpace, copyDTypes, isFragment, Region.extents, denseAxes_extents]

/-- Parametric A5.3 admission of `T.gemm(A_shared[v], B_shared[v], C_local)` under
`supportConservative` for every configuration, CTA, and version slot. -/
theorem gemm_admits {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ v : Nat) :
    let tc := cfg.tileConfig bx by_
    gemmAdmits supportConservative (.cta tc.cta) (tc.sharedA v) (tc.sharedB v) tc.accumC
      (tc.sharedA v).extents (tc.sharedB v).extents tc.accumC.extents tc.transA tc.transB = true := by
  intro tc
  have hsup : supportConservative (tc.sharedA v) (tc.sharedB v) tc.accumC tc.transA tc.transB =
      true :=
    (supportConservative_iff _ _ _ _ _).2 (.inl ⟨tc.cta, tc.cta, rfl, rfl⟩)
  have hdims : gemmDims? (tc.sharedA v) (tc.sharedB v) tc.accumC tc.transA tc.transB =
      some (cfg.blockM, cfg.blockN, cfg.blockK) := by
    rw [gemmDims?_eq_some]
    simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, GemmTileConfig.sharedB,
      GemmTileConfig.accumC, Region.extents, denseAxes_extents]
  have hdisj : tc.accumC.addrs.all
      (fun p => !(tc.sharedA v).addrs.contains p && !(tc.sharedB v).addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    have h1 : p.space = .fragment tc.cta := space_of_mem_addrs hp
    have hA : (tc.sharedA v).addrs.contains p = false := by
      cases hc : (tc.sharedA v).addrs.contains p with
      | false => rfl
      | true =>
        have h2 : p.space = .shared tc.cta := space_of_mem_addrs (List.contains_iff_mem.mp hc)
        rw [h1] at h2; cases h2
    have hB : (tc.sharedB v).addrs.contains p = false := by
      cases hc : (tc.sharedB v).addrs.contains p with
      | false => rfl
      | true =>
        have h2 : p.space = .shared tc.cta := space_of_mem_addrs (List.contains_iff_mem.mp hc)
        rw [h1] at h2; cases h2
    rw [hA, hB]; rfl
  have hnd : tc.accumC.addrs.Nodup :=
    nodup_addrAt_2d tc.accumC cfg.blockM cfg.blockN cfg.blockN
      (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, denseAxes]) (Nat.le_refl _)
  have hfull : tc.accumC.isFull tc.accumC.extents = true := by
    rw [Region.isFull_iff]
    simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC, Region.layout, Region.extents,
      denseAxes_extents]
  unfold gemmAdmits
  rw [hsup, hdims, hdisj, hfull, decide_eq_true hnd]
  simp [tc, GemmConfig.tileConfig, GemmTileConfig.sharedA, GemmTileConfig.sharedB,
    GemmTileConfig.accumC, Agent.cta?, tileSpace, fragmentSpace, ownTile, gemmDTypes]

/-- Parametric A5.2 admission of epilogue `T.copy(C_local, tileC)` for every configuration
and CTA (uses `blockN ≤ N` from `blockN ∣ N` to prove destination addresses are `Nodup`). -/
theorem epilogue_copy_admits {sh : GemmShape} (cfg : GemmConfig sh) (bx by_ : Nat) :
    let tc := cfg.tileConfig bx by_
    copyAdmits (.cta tc.cta) tc.accumC tc.tileC = true := by
  intro tc
  have hdisj : tc.accumC.addrs.all (fun p => !tc.tileC.addrs.contains p) = true :=
    addrs_disjoint_of_space_ne (by simp [tc, GemmConfig.tileConfig, GemmTileConfig.accumC])
  have hnd : ((copyIndices tc.tileC).map
      (fun j => tc.tileC.addrAt (expand tc.tileC.extents j))).Nodup :=
    nodup_copyIndices_2d tc.tileC cfg.blockM cfg.blockN sh.N rfl cfg.blockN_le_N
  unfold copyAdmits
  rw [hdisj, decide_eq_true hnd]
  simp [tc, GemmConfig.tileConfig, GemmConfig.ctaOf, GemmTileConfig.accumC,
    Agent.cta?, copySpace, copyDTypes, castDType, isFragment, Region.extents, denseAxes_extents]

end VeriTile.Bench.Equiv.GemmParams
