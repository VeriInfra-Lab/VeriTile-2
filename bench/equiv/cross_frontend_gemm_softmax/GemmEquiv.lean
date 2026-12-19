import bench.equiv.cross_frontend_gemm_softmax.Kernels
import bench.equiv.gemm_params.Launch
import VeriTile.Equiv.CrossFrontend
import VeriTile.Equiv.Grid
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Cross-Frontend Tiled GEMM Equivalence: Triton ≡ TileLang (V3.6 / #254)

Proves cross-frontend semantic equivalence between genuine tiled Triton GEMM
(`tritonGemmKernel`, using `tl.dot` over a `K`-tile loop) and genuine tiled
TileLang GEMM (`tilelangGemmTemplate`, using `TL_ENABLE_FAST_MATH: False`,
`T.clear`, `T.copy`, and `T.gemm` admitted by `supportConservative`), **outside
nanoGPT**, by projecting **both** sides onto the shared VeriTile semantic base
before comparison:

1. **V2.1 Frozen `CrossFrontendEquiv` (`gemm_crossFrontend_equiv`):**
   - Triton side: projects `tritonGemmKernel` via the public
     `VeriTile.Equiv.CrossFrontend.tritonProjection` (`ComputeKernel.toAlgorithm?`
     → `AlgKernel`).
   - TileLang side: defines `tilelangGemmSingleFrontend` whose source execution
     runs the real signed A5 TileLang contract pipeline (`clearContract`,
     `copyContract`, `gemmContract supportConservative`, `copyContract`, via
     `GemmTileConfig.runPipelinedKernel`), and proves a non-vacuous
     `Projection.adequate` theorem against its lowered `AlgKernel`
     (`tilelangStagedGemmAlg`) for **every** `RoundingModel R` and **every**
     `BlockState s`.
   - Proves frozen `CrossFrontendEquiv` on the shared `AlgKernel` base at
     `R = .triv` for every `BlockState s` via `crossFrontend_of_segmentAgree`.

2. **V2.2 Multi-CTA `DistCrossFrontendEquiv` (`gemm_distCrossFrontend_equiv`):**
   - Projects Triton `tritonGemmKernel` (at arbitrary admitted tiling `cfgT`)
     onto multi-CTA `tritonGemmLaunch : Launch Unit` (`SoundLaunch`, `DRF`,
     `Safe`, `Completes`, plus Triton `GridAccessFrame` / `BlocksIndependent` /
     `AllOrdersSucceed`).
   - Projects TileLang `tilelangGemmTemplate` (at arbitrary admitted tiling
     `cfgL` and arbitrary `cfgL.numStages`) onto multi-CTA `gemmLaunch`
     (`bench/equiv/gemm_params/Launch.lean`).
   - Proves `DistCrossFrontendEquiv` and `DistEquiv` across **arbitrary
     different** tile configurations `cfgT cfgL : GemmConfig sh`, agreeing
     cell-for-cell on every `C[r, c]` with `gemmSpecCell .triv sh init r c`
     and preserving every global cell outside `matCSet sh`.

3. **Negative Controls:**
   - `neg_gemm_wrong_transpose`: transposing `B` (`tritonGemmWrongTransKernel`)
     breaks both `CrossFrontendEquiv` and `DistCrossFrontendEquiv` on an
     asymmetric 2×2×2 witness.
   - `neg_gemm_dropped_ktile`: dropping the last K-tile
     (`tritonGemmDroppedKTileKernel`) breaks both `CrossFrontendEquiv` and
     `DistCrossFrontendEquiv` on a 2×2×4 two-K-tile witness.

Model boundary: exact real arithmetic (`RoundingModel.triv`) for cross-frontend
agreement; no IEEE-754 rounding bound or GPU execution is claimed here.
-/

namespace VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax

open Lean VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.EraseGemm VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton
open VeriTile.Bench.Equiv.GemmParams
open scoped BigOperators

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

/-! ## Section 1: Memory-reading, tile-writing, and mathematical dot helpers -/

/-- FP16 real read from Triton `BlockState` memory (`⊥` and mismatched dtypes fall back to `0`). -/
def tritonRdFp16 (m : RegionName → Nat → MemCell) (reg : RegionName) (off : Nat) : ℝ :=
  (readFloat .fp16 (m reg off)).unbotD 0

theorem readMemValue_fp16_eq (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .fp16 reg off = some (tritonRdFp16 s.mem reg off) := by
  unfold BlockState.readMemValue BlockState.readMemAs tritonRdFp16 readFloat
  cases hc : (s.mem reg off).readAs .fp16 with
  | none =>
    simp [hc, FloatDType.ofReal, FloatDType.ofWithBot]
  | some v =>
    cases v with
    | none =>
      simp [hc, FloatDType.storeValue, FloatDType.toWithBot, FloatDType.ofReal, FloatDType.ofWithBot]
    | some x =>
      simp [hc, FloatDType.storeValue, FloatDType.toWithBot, FloatDType.ofReal, FloatDType.ofWithBot]

theorem tritonRdFp16_rankZero_eq_aVal_triv (sh : GemmShape) (σ : DistState) (r k : Nat) :
    tritonRdFp16 (rankZeroMemory σ.cell) ⟨"A"⟩ (r * sh.K + k) = aVal .triv sh σ r k := by
  rfl

theorem tritonRdFp16_rankZero_eq_bVal_triv (sh : GemmShape) (σ : DistState) (k c : Nat) :
    tritonRdFp16 (rankZeroMemory σ.cell) ⟨"B"⟩ (k * sh.N + c) = bVal .triv sh σ k c := by
  rfl

/-- Exact real dot product over the first `kt` K-tiles of width `BK`, optionally rounding
loaded inputs via `R` (`roundInputs = true` models TileLang's `T.copy` to FP16 shared memory). -/
def tiledDotReal (R : RoundingModel) (roundInputs : Bool) (N K BK : Nat)
    (m : RegionName → Nat → MemCell) (kt r c : Nat) : ℝ :=
  ∑ t ∈ Finset.range kt, ∑ ki : Fin BK,
    let av := tritonRdFp16 m ⟨"A"⟩ (r * K + (t * BK + ki.val))
    let bv := tritonRdFp16 m ⟨"B"⟩ ((t * BK + ki.val) * N + c)
    (if roundInputs then R.round .fp16 av else av) *
      (if roundInputs then R.round .fp16 bv else bv)

/-- Wrong-transpose dot product (`B` read at `c * K + k` instead of `k * N + c`). -/
def tiledDotWrongTransReal (K BK : Nat) (m : RegionName → Nat → MemCell)
    (kt r c : Nat) : ℝ :=
  ∑ t ∈ Finset.range kt, ∑ ki : Fin BK,
    tritonRdFp16 m ⟨"A"⟩ (r * K + (t * BK + ki.val)) *
      tritonRdFp16 m ⟨"B"⟩ (c * K + (t * BK + ki.val))

theorem tiledDotReal_zero (R : RoundingModel) (roundInputs : Bool) (N K BK : Nat)
    (m : RegionName → Nat → MemCell) (r c : Nat) :
    tiledDotReal R roundInputs N K BK m 0 r c = 0 := by
  simp [tiledDotReal]

theorem tiledDotReal_succ (R : RoundingModel) (roundInputs : Bool) (N K BK : Nat)
    (m : RegionName → Nat → MemCell) (kt r c : Nat) :
    tiledDotReal R roundInputs N K BK m (kt + 1) r c =
      tiledDotReal R roundInputs N K BK m kt r c +
        ∑ ki : Fin BK,
          let av := tritonRdFp16 m ⟨"A"⟩ (r * K + (kt * BK + ki.val))
          let bv := tritonRdFp16 m ⟨"B"⟩ ((kt * BK + ki.val) * N + c)
          (if roundInputs then R.round .fp16 av else av) *
            (if roundInputs then R.round .fp16 bv else bv) := by
  unfold tiledDotReal
  rw [Finset.sum_range_succ]

theorem tiledDotReal_eq_range_sum (R : RoundingModel) (roundInputs : Bool) (N K BK : Nat)
    (m : RegionName → Nat → MemCell) (kt r c : Nat) :
    tiledDotReal R roundInputs N K BK m kt r c =
      ∑ k ∈ Finset.range (kt * BK),
        let av := tritonRdFp16 m ⟨"A"⟩ (r * K + k)
        let bv := tritonRdFp16 m ⟨"B"⟩ (k * N + c)
        (if roundInputs then R.round .fp16 av else av) *
          (if roundInputs then R.round .fp16 bv else bv) := by
  induction kt with
  | zero => simp [tiledDotReal]
  | succ t ih =>
    rw [tiledDotReal_succ, ih, Nat.succ_mul, Finset.sum_range_add]
    congr 1
    exact Fin.sum_univ_eq_sum_range (fun x =>
      let av := tritonRdFp16 m ⟨"A"⟩ (r * K + (t * BK + x))
      let bv := tritonRdFp16 m ⟨"B"⟩ ((t * BK + x) * N + c)
      (if roundInputs then R.round .fp16 av else av) *
        (if roundInputs then R.round .fp16 bv else bv)) BK

theorem tiledDotReal_staged_eq_gemmSpecReal {sh : GemmShape} (cfg : GemmConfig sh)
    (R : RoundingModel) (σ : DistState) (r c : Nat) :
    tiledDotReal R Bool.true sh.N sh.K cfg.blockK (rankZeroMemory σ.cell) cfg.numKTiles r c =
      gemmSpecReal R sh σ r c := by
  rw [tiledDotReal_eq_range_sum, cfg.numKTiles_mul_blockK]
  rfl

theorem tiledDotReal_triv_eq_gemmSpecReal {sh : GemmShape} (cfg : GemmConfig sh)
    (σ : DistState) (r c : Nat) :
    tiledDotReal .triv Bool.false sh.N sh.K cfg.blockK (rankZeroMemory σ.cell) cfg.numKTiles r c =
      gemmSpecReal .triv sh σ r c := by
  rw [tiledDotReal_eq_range_sum, cfg.numKTiles_mul_blockK]
  rfl

theorem tiledDotReal_triv_false_eq_true (N K BK : Nat)
    (m : RegionName → Nat → MemCell) (kt r c : Nat) :
    tiledDotReal .triv Bool.false N K BK m kt r c = tiledDotReal .triv Bool.true N K BK m kt r c := by
  simp [tiledDotReal]

/-- Functional update of a 2D `BM × BN` FP16 tile at grid coordinates `(bx, by_)` inside
row-major buffer `reg` with row stride `N`. -/
def wrTileFp16 (m : RegionName → Nat → MemCell) (reg : RegionName)
    (N BM BN bx by_ : Nat) (vals : Fin BM → Fin BN → ℝ) :
    RegionName → Nat → MemCell := fun r o =>
  open Classical in
  if h : r = reg ∧ ∃ (mi : Fin BM) (ni : Fin BN), o = (by_ * BM + mi.val) * N + (bx * BN + ni.val)
  then
    let mi := Classical.choose h.2
    let ni := Classical.choose (Classical.choose_spec h.2)
    MemCell.of .fp16 (FloatDType.fp16.ofReal (vals mi ni))
  else m r o

private theorem tileOffset_inj {N BM BN bx by_ : Nat} (hBN : BN ≤ N)
    {m₁ m₂ : Fin BM} {n₁ n₂ : Fin BN}
    (heq : (by_ * BM + m₁.val) * N + (bx * BN + n₁.val) =
      (by_ * BM + m₂.val) * N + (bx * BN + n₂.val)) :
    m₁ = m₂ ∧ n₁ = n₂ := by
  have h1 : m₁.val * N + n₁.val = m₂.val * N + n₂.val := by
    simp only [Nat.add_mul] at heq
    omega
  have hn1 : n₁.val < N := Nat.lt_of_lt_of_le n₁.isLt hBN
  have hn2 : n₂.val < N := Nat.lt_of_lt_of_le n₂.isLt hBN
  have hm : m₁.val = m₂.val := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have := Nat.mul_le_mul_right N hlt
      rw [Nat.succ_mul] at this; omega
    · have := Nat.mul_le_mul_right N hgt
      rw [Nat.succ_mul] at this; omega
  have hn : n₁.val = n₂.val := by rw [hm] at h1; omega
  exact ⟨Fin.ext hm, Fin.ext hn⟩

theorem wrTileFp16_at {N BM BN bx by_ : Nat} (hBN : BN ≤ N)
    (m : RegionName → Nat → MemCell) (reg : RegionName) (vals : Fin BM → Fin BN → ℝ)
    (mi : Fin BM) (ni : Fin BN) :
    wrTileFp16 m reg N BM BN bx by_ vals reg ((by_ * BM + mi.val) * N + (bx * BN + ni.val)) =
      MemCell.of .fp16 (FloatDType.fp16.ofReal (vals mi ni)) := by
  unfold wrTileFp16
  have hex : reg = reg ∧ ∃ (mi' : Fin BM) (ni' : Fin BN),
      (by_ * BM + mi.val) * N + (bx * BN + ni.val) =
        (by_ * BM + mi'.val) * N + (bx * BN + ni'.val) := ⟨rfl, mi, ni, rfl⟩
  rw [dif_pos hex]
  have hspec := Classical.choose_spec (Classical.choose_spec hex.2)
  obtain ⟨hm, hn⟩ := tileOffset_inj hBN hspec
  dsimp only
  congr 2
  exact congrArg₂ vals hm.symm hn.symm

theorem wrTileFp16_other (m : RegionName → Nat → MemCell) (reg : RegionName)
    (N BM BN bx by_ : Nat) (vals : Fin BM → Fin BN → ℝ) (r : RegionName) (o : Nat)
    (h : ¬ (r = reg ∧ ∃ (mi : Fin BM) (ni : Fin BN),
      o = (by_ * BM + mi.val) * N + (bx * BN + ni.val))) :
    wrTileFp16 m reg N BM BN bx by_ vals r o = m r o := by
  unfold wrTileFp16
  rw [dif_neg h]

private theorem foldl_writeMemAsR_fp16_tile (R : RoundingModel) {N BM BN bx by_ : Nat}
    (hBN : BN ≤ N) (s : BlockState) (reg : RegionName) (vals : Fin BM → Fin BN → ℝ) :
    ((TileShape.allIndices [BM, BN]).foldl
      (fun acc (idx : TileIndex [BM, BN]) =>
        acc.writeMemAsR R .fp16 reg
          ((by_ * BM + idx.1.val) * N + (bx * BN + idx.2.1.val))
          (FloatDType.fp16.ofReal (vals idx.1 idx.2.1))) s).mem =
    wrTileFp16 s.mem reg N BM BN bx by_ (fun mi ni => R.round .fp16 (vals mi ni)) := by
  funext r o
  by_cases h : r = reg ∧ ∃ (mi : Fin BM) (ni : Fin BN),
      o = (by_ * BM + mi.val) * N + (bx * BN + ni.val)
  · obtain ⟨rfl, mi, ni, rfl⟩ := h
    rw [wrTileFp16_at hBN]
    have hgo : ∀ (l : List (TileIndex [BM, BN])) (acc : BlockState),
        ((mi, ni, PUnit.unit) ∈ l ∨
          acc.mem r ((by_ * BM + mi.val) * N + (bx * BN + ni.val)) =
            MemCell.of .fp16 (FloatDType.fp16.ofReal (R.round .fp16 (vals mi ni)))) →
        (l.foldl (fun a idx =>
            a.writeMemAsR R .fp16 r
              ((by_ * BM + idx.1.val) * N + (bx * BN + idx.2.1.val))
              (FloatDType.fp16.ofReal (vals idx.1 idx.2.1))) acc).mem
          r ((by_ * BM + mi.val) * N + (bx * BN + ni.val)) =
        MemCell.of .fp16 (FloatDType.fp16.ofReal (R.round .fp16 (vals mi ni))) := by
      intro l
      induction l with
      | nil =>
        intro acc hc
        rcases hc with hm | heq
        · cases hm
        · exact heq
      | cons hd tl ih =>
        intro acc hc
        rw [List.foldl_cons]
        apply ih
        by_cases hhd : hd.1 = mi ∧ hd.2.1 = ni
        · right
          obtain ⟨h1, h2⟩ := hhd
          simp [BlockState.writeMemAsR, h1, h2, RoundingModel.storeValue, FloatDType.storeValue,
            FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]
        · have hne : (by_ * BM + mi.val) * N + (bx * BN + ni.val) ≠
              (by_ * BM + hd.1.val) * N + (bx * BN + hd.2.1.val) := fun eq => by
            obtain ⟨h1, h2⟩ := tileOffset_inj hBN eq
            exact hhd ⟨h1.symm, h2.symm⟩
          rcases hc with hm | heq
          · rcases List.mem_cons.mp hm with hEq | htl
            · exfalso
              have h1 := congrArg Prod.fst hEq
              have h2 := congrArg (fun x : TileIndex [BM, BN] => x.2.1) hEq
              exact hhd ⟨h1.symm, h2.symm⟩
            · exact Or.inl htl
          · right
            have hmem' : (acc.writeMemAsR R .fp16 r
                ((by_ * BM + hd.1.val) * N + (bx * BN + hd.2.1.val))
                (FloatDType.fp16.ofReal (vals hd.1 hd.2.1))).mem
                r ((by_ * BM + mi.val) * N + (bx * BN + ni.val)) =
                acc.mem r ((by_ * BM + mi.val) * N + (bx * BN + ni.val)) := by
              simp [BlockState.writeMemAsR, hne]
            rw [hmem', heq]
    exact hgo _ s (Or.inl (TileShape.mem_allIndices [BM, BN] (mi, ni, PUnit.unit)))
  · rw [wrTileFp16_other s.mem reg N BM BN bx by_ _ r o h]
    have hpres : ∀ (l : List (TileIndex [BM, BN])) (acc : BlockState),
        (l.foldl (fun a idx =>
            a.writeMemAsR R .fp16 reg
              ((by_ * BM + idx.1.val) * N + (bx * BN + idx.2.1.val))
              (FloatDType.fp16.ofReal (vals idx.1 idx.2.1))) acc).mem r o = acc.mem r o := by
      intro l
      induction l with
      | nil => intro acc; rfl
      | cons hd tl ih =>
        intro acc
        rw [List.foldl_cons, ih]
        have hne : ¬ (r = reg ∧ o = (by_ * BM + hd.1.val) * N + (bx * BN + hd.2.1.val)) := by
          rintro ⟨rfl, rfl⟩
          exact h ⟨rfl, hd.1, hd.2.1, rfl⟩
        simp [BlockState.writeMemAsR, hne]
    exact hpres _ s

/-! ## Section 2: Tile.dot helper & closed-form `execR` for Triton GEMM and negative controls -/

private theorem tileDot_of_some {M K N : Nat} (a : Fin M → Fin K → ℝ) (b : Fin K → Fin N → ℝ)
    (mi : Fin M) (ni : Fin N) :
    (Tile.dot [] (M := M) (K := K) (N := N)
      ⟨fun i => some (a i.1 i.2.1)⟩ ⟨fun i => some (b i.1 i.2.1)⟩).data (mi, ni, PUnit.unit) =
    some (∑ k : Fin K, a mi k * b k ni) := by
  rw [Tile.dot_nil_data]
  rw [show (@Finset.sum (Fin K) (WithBot ℝ) _ Finset.univ
        (fun k => Option.map₂ (· * ·) (some (a mi k) : WithBot ℝ) (some (b k ni) : WithBot ℝ)))
      = @Finset.sum (Fin K) (WithBot ℝ) _ Finset.univ (fun k => ((a mi k * b k ni : ℝ) : WithBot ℝ))
      from Finset.sum_congr rfl (fun _ _ => rfl)]
  rw [← WithBot.coe_sum]; rfl

/-- Staged TileLang-lowered `AlgKernel` for one GEMM CTA: identical to `tritonGemmKernel`
except that the `A` and `B` tile loads carry explicit `.to(tl.float16)` casts matching
TileLang's `T.copy` into FP16 shared memory under arbitrary `RoundingModel R`. -/
def tilelangStagedGemmKernelOn (A B C : RegionName) (N K BM BN BK numKTiles : Nat) :
    ComputeKernel :=
  with_triton_signature tritonGemmSignature in triton {
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kt in range(0, numKTiles):
      offs_k = kt * BK + rk
      a = tl.load(A + rm[:, None] * K + offs_k[None, :]).to(tl.float16)
      b = tl.load(B + offs_k[:, None] * N + rn[None, :]).to(tl.float16)
      acc = tl.dot(a, b, acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(tl.float16))
  }

abbrev tilelangStagedGemmAlg (N K BM BN BK numKTiles : Nat) : AlgKernel :=
  (tilelangStagedGemmKernelOn ⟨"A"⟩ ⟨"B"⟩ ⟨"C"⟩ N K BM BN BK numKTiles).toAlgKernel

/-- Explicit `forRange` loop body for `tritonGemmAlg` (`roundInputs = false`)
and `tilelangStagedGemmAlg` (`roundInputs = true`). -/
private def gemmLoopBody (roundInputs : Bool) (N K BM BN BK : Nat) : List Stmt :=
  let aLoad : Op .fp16 [BM, BK] :=
    .load .fp16 (MemAccess.region (⟨"A"⟩ : RegionName).cast
      (.add .nat (.consR (.consL .nil))
        (.mul .nat .scalarR (.expandDim 1 (.ref .nat [BM] "rm")) (.constNat K))
        (.expandDim 0 (.ref .nat [BK] "offs_k")))) .none
  let bLoad : Op .fp16 [BK, BN] :=
    .load .fp16 (MemAccess.region (⟨"B"⟩ : RegionName).cast
      (.add .nat (.consR (.consL .nil))
        (.mul .nat .scalarR (.expandDim 1 (.ref .nat [BK] "offs_k")) (.constNat N))
        (.expandDim 0 (.ref .nat [BN] "rn")))) .none
  if roundInputs then
    [ .assign .nat [BK] "offs_k"
        (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "kt") (.constNat BK)) (.ref .nat [BK] "rk")),
      .assign .fp16 [BM, BK] "__veritile_load_0" aLoad,
      .assign .fp16 [BM, BK] "a"
        (.castFloat .fp16 .fp16 (.withPrecision .fp16 .fp32 (.ref .fp16 [BM, BK] "__veritile_load_0"))),
      .assign .fp16 [BK, BN] "__veritile_load_1" bLoad,
      .assign .fp16 [BK, BN] "b"
        (.castFloat .fp16 .fp16 (.withPrecision .fp16 .fp32 (.ref .fp16 [BK, BN] "__veritile_load_1"))),
      .assign .real [BM, BN] "acc"
        (.dotAcc (batch := []) .fp16 .fp16 .real (.ref .fp16 [BM, BK] "a") (.ref .fp16 [BK, BN] "b")
          (.ref .real [BM, BN] "acc")) ]
  else
    [ .assign .nat [BK] "offs_k"
        (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "kt") (.constNat BK)) (.ref .nat [BK] "rk")),
      .assign .fp16 [BM, BK] "a" aLoad,
      .assign .fp16 [BK, BN] "b" bLoad,
      .assign .real [BM, BN] "acc"
        (.dotAcc (batch := []) .fp16 .fp16 .real (.ref .fp16 [BM, BK] "a") (.ref .fp16 [BK, BN] "b")
          (.ref .real [BM, BN] "acc")) ]

private theorem tritonGemmAlg_body_eq (N K BM BN BK numKTiles : Nat) :
    (tritonGemmAlg N K BM BN BK numKTiles).body =
      [ .assign .nat [] "pid_n" (.programId 0),
        .assign .nat [] "pid_m" (.programId 1),
        .assign .nat [BM] "rm"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid_m") (.constNat BM)) (.arange BM)),
        .assign .nat [BN] "rn"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid_n") (.constNat BN)) (.arange BN)),
        .assign .nat [BK] "rk" (.arange BK),
        .assign .real [BM, BN] "acc" (.full [BM, BN] (.const 0)),
        .forRange "kt" 0 numKTiles 1 (gemmLoopBody Bool.false N K BM BN BK),
        .store .fp16 [BM, BN]
          (MemAccess.region (⟨"C"⟩ : RegionName).cast
            (.add .nat (.consR (.consL .nil))
              (.mul .nat .scalarR (.expandDim 1 (.ref .nat [BM] "rm")) (.constNat N))
              (.expandDim 0 (.ref .nat [BN] "rn"))))
          (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "acc")))
          .none ] := rfl

private theorem tilelangStagedGemmAlg_body_eq (N K BM BN BK numKTiles : Nat) :
    (tilelangStagedGemmAlg N K BM BN BK numKTiles).body =
      [ .assign .nat [] "pid_n" (.programId 0),
        .assign .nat [] "pid_m" (.programId 1),
        .assign .nat [BM] "rm"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid_m") (.constNat BM)) (.arange BM)),
        .assign .nat [BN] "rn"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid_n") (.constNat BN)) (.arange BN)),
        .assign .nat [BK] "rk" (.arange BK),
        .assign .real [BM, BN] "acc" (.full [BM, BN] (.const 0)),
        .forRange "kt" 0 numKTiles 1 (gemmLoopBody Bool.true N K BM BN BK),
        .store .fp16 [BM, BN]
          (MemAccess.region (⟨"C"⟩ : RegionName).cast
            (.add .nat (.consR (.consL .nil))
              (.mul .nat .scalarR (.expandDim 1 (.ref .nat [BM] "rm")) (.constNat N))
              (.expandDim 0 (.ref .nat [BN] "rn"))))
          (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "acc")))
          .none ] := rfl

private theorem evalOpR_expandDim_0 (R : RoundingModel) {dtype : TileDType} {n : Nat}
    (a : Op dtype [n]) (s : BlockState) :
    @evalOpR dtype [1, n] R (.expandDim 0 a) s = (evalOpR R a s).map (Tile.expandDim 0) := by
  change evalOpR R (.expandDim 0 a) s = _
  simp only [evalOpR, bind, pure, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem evalOpR_expandDim_1 (R : RoundingModel) {dtype : TileDType} {n : Nat}
    (a : Op dtype [n]) (s : BlockState) :
    @evalOpR dtype [n, 1] R (.expandDim 1 a) s = (evalOpR R a s).map (Tile.expandDim 1) := by
  change evalOpR R (.expandDim 1 a) s = _
  simp only [evalOpR, bind, pure, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem evalOpR_ref (R : RoundingModel) {dtype : TileDType} {shape : TileShape}
    (name : RegName) (s : BlockState) :
    evalOpR R (.ref dtype shape name) s = s.regs dtype shape name := by
  simp [evalOpR]

private theorem evalOpR_withPrecision_real (R : RoundingModel)
    (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .real shape) (s : BlockState) :
    @evalOpR .real shape R (.withPrecision .real prec a) s = evalOpR R a s := by
  change evalOpR R (.withPrecision .real prec a) s = _
  conv_lhs => unfold evalOpR
  rfl

private theorem evalOpR_withPrecision_fp16 (R : RoundingModel)
    (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .fp16 shape) (s : BlockState) :
    @evalOpR .fp16 shape R (.withPrecision .fp16 prec a) s = evalOpR R a s := by
  change evalOpR R (.withPrecision .fp16 prec a) s = _
  conv_lhs => unfold evalOpR
  rfl

private theorem dropInsertedIndex_0 {n : Nat} (idx : TileIndex (TileShape.insertAxis [n] 0 1)) :
    (TileShape.dropInsertedIndex [n] 0 1 idx).1 = idx.2.1 := by
  rcases idx with ⟨_, i, ⟨⟩⟩; rfl

private theorem dropInsertedIndex_1 {n : Nat} (idx : TileIndex (TileShape.insertAxis [n] 1 1)) :
    (TileShape.dropInsertedIndex [n] 1 1 idx).1 = idx.1 := by
  rcases idx with ⟨i, _, ⟨⟩⟩; rfl

private theorem evalOpR_castFloat_fp16 (R : RoundingModel) {src : FloatDType} {shape : TileShape}
    (a : Op src.toTileDType shape) (s : BlockState) :
    @evalOpR .fp16 shape R (.castFloat src .fp16 a) s =
      (evalOpR R a s).map fun va => ⟨fun i => R.cast src .fp16 (va.data i)⟩ := by
  change evalOpR R (.castFloat src .fp16 a) s = _
  simp only [evalOpR, bind, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem evalOpR_dotAcc_2d (R : RoundingModel) {BM BK BN : Nat}
    (a : Op .fp16 [BM, BK]) (b : Op .fp16 [BK, BN]) (acc : Op .real [BM, BN]) (s : BlockState) :
    @evalOpR .real [BM, BN] R (.dotAcc (batch := []) .fp16 .fp16 .real a b acc) s =
      (evalOpR R a s).bind fun va =>
      (evalOpR R b s).bind fun vb =>
      (evalOpR R acc s).bind fun vc =>
        let product := Tile.dot [] (M := BM) (K := BK) (N := BN)
          ⟨fun i => FloatDType.cast .fp16 .real (va.data i)⟩
          ⟨fun i => FloatDType.cast .fp16 .real (vb.data i)⟩
        some ⟨fun i => WithBot.realAdd (product.data i) (vc.data i)⟩ := by
  change evalOpR R (.dotAcc (batch := []) .fp16 .fp16 .real a b acc) s = _
  simp only [evalOpR, bind, Option.bind]
  cases ha : evalOpR R a s with
  | none => simp [ha]
  | some va =>
    cases hb : evalOpR R b s with
    | none => simp [ha, hb]
    | some vb =>
      cases hc : evalOpR R acc s with
      | none => simp [ha, hb, hc]
      | some vc =>
        simp [ha, hb, hc, FloatDType.cast, FloatDType.toWithBot, FloatDType.ofWithBot]

/-- Generic K-loop stepping lemma covering BOTH `tritonGemmAlg` (`roundInputs = false`) and
`tilelangStagedGemmAlg` (`roundInputs = true`). -/
private theorem gemmLoop_step (R : RoundingModel) (roundInputs : Bool)
    (N K BM BN BK : Nat) :
    ∀ (total start : Nat), start ≤ total → ∀ (s : BlockState) (bx by_ : Nat),
      s.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩ →
      s.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩ →
      s.regs .nat [BK] "rk" = some ⟨fun i => i.1.val⟩ →
      s.regs .real [BM, BN] "acc" =
        some ⟨fun i => some
          (tiledDotReal R roundInputs N K BK s.mem start (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩ →
      ∃ f, stepForRangeAuxR R "kt" start total 1 (gemmLoopBody roundInputs N K BM BN BK) s = some f ∧
        f.mem = s.mem ∧
        f.pids = s.pids ∧
        f.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩ ∧
        f.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩ ∧
        f.regs .real [BM, BN] "acc" =
          some ⟨fun i => some
            (tiledDotReal R roundInputs N K BK s.mem total (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩ := by
  intro total
  suffices ∀ (rem start : Nat), start + rem = total → ∀ (s : BlockState) (bx by_ : Nat)
      (hrm : s.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩)
      (hrn : s.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩)
      (hrk : s.regs .nat [BK] "rk" = some ⟨fun i => i.1.val⟩)
      (hacc : s.regs .real [BM, BN] "acc" =
        some ⟨fun i => some
          (tiledDotReal R roundInputs N K BK s.mem start (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩),
      ∃ f, stepForRangeAuxR R "kt" start total 1 (gemmLoopBody roundInputs N K BM BN BK) s = some f ∧
        f.mem = s.mem ∧
        f.pids = s.pids ∧
        f.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩ ∧
        f.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩ ∧
        f.regs .real [BM, BN] "acc" =
          some ⟨fun i => some
            (tiledDotReal R roundInputs N K BK s.mem total (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩ by
    intro start hstart
    exact this (total - start) start (Nat.add_sub_of_le hstart)
  intro rem
  induction rem with
  | zero =>
    intro start hsum s bx by_ hrm hrn _ hacc
    have hst : start = total := by omega
    subst hst
    refine ⟨s, ?_, rfl, rfl, hrm, hrn, hacc⟩
    unfold stepForRangeAuxR
    simp
  | succ rem ih =>
    intro start hsum s bx by_ hrm hrn hrk hacc
    have hlt : start < total := by omega
    unfold stepForRangeAuxR
    rw [if_neg (by decide : (1 : Nat) ≠ 0), if_pos hlt]
    have hstep : ∃ s', stepStmtsR R (gemmLoopBody roundInputs N K BM BN BK)
          (s.setReg "kt" .nat [] (Tile.scalar start)) = some s' ∧
        s'.mem = s.mem ∧ s'.pids = s.pids ∧
        s'.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩ ∧
        s'.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩ ∧
        s'.regs .nat [BK] "rk" = some ⟨fun i => i.1.val⟩ ∧
        s'.regs .real [BM, BN] "acc" =
          some ⟨fun i => some
            (tiledDotReal R roundInputs N K BK s.mem (start + 1)
              (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩ := by
      by_cases hri : roundInputs = Bool.true
      · subst hri
        simp only [gemmLoopBody, ↓reduceIte,
          stepStmtsR, stepStmtR, FloatDType.toTileDType,
          evalOpR, evalOpR_ref, evalOpR_withPrecision_fp16,
          evalOpR_expandDim_0, evalOpR_expandDim_1, evalOpR_castFloat_fp16,
          evalOpR_dotAcc_2d, BlockState.setReg, hrm, hrn, hrk, hacc,
          readMemValue_fp16_eq, Tile.bop, Tile.expandDim, dropInsertedIndex_0, dropInsertedIndex_1,
          Tile.scalar, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
          Region.cast, castTile, bind, Option.bind, Option.map, ↓reduceDIte, String.reduceEq]
        refine ⟨_, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
        · simp only [↓reduceDIte, String.reduceEq, hrm]
        · simp only [↓reduceDIte, String.reduceEq, hrn]
        · simp only [↓reduceDIte, String.reduceEq, hrk]
        · simp only [↓reduceDIte, Option.some.injEq]
          ext ⟨mi, ni, u⟩
          cases u
          simp only [FloatDType.cast, FloatDType.toWithBot, FloatDType.ofWithBot,
            RoundingModel.cast, RoundingModel.roundW, WithBot.map, Option.map_some,
            WithBot.realAdd, Option.map₂]
          rw [tileDot_of_some
            (a := fun m k => R.round .fp16 (tritonRdFp16 s.mem ⟨"A"⟩ ((by_ * BM + m.val) * K + (start * BK + k.val))))
            (b := fun k n => R.round .fp16 (tritonRdFp16 s.mem ⟨"B"⟩ ((start * BK + k.val) * N + (bx * BN + n.val))))]
          change some ((∑ k : Fin BK, _) + tiledDotReal R Bool.true N K BK s.mem start _ _) =
            some (tiledDotReal R Bool.true N K BK s.mem (start + 1) _ _)
          rw [tiledDotReal_succ, add_comm]
          simp
      · have hrf : roundInputs = Bool.false := Bool.eq_false_iff.mpr hri
        subst hrf
        simp only [gemmLoopBody, Bool.false_eq_true, ↓reduceIte,
          stepStmtsR, stepStmtR,
          evalOpR, evalOpR_ref, evalOpR_expandDim_0, evalOpR_expandDim_1, evalOpR_dotAcc_2d,
          BlockState.setReg, hrm, hrn, hrk, hacc, readMemValue_fp16_eq,
          Tile.bop, Tile.expandDim, dropInsertedIndex_0, dropInsertedIndex_1,
          Tile.scalar, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
          Region.cast, castTile, bind, Option.bind, Option.map, ↓reduceDIte, String.reduceEq]
        refine ⟨_, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
        · simp only [↓reduceDIte, String.reduceEq, hrm]
        · simp only [↓reduceDIte, String.reduceEq, hrn]
        · simp only [↓reduceDIte, String.reduceEq, hrk]
        · simp only [↓reduceDIte, Option.some.injEq]
          ext ⟨mi, ni, u⟩
          cases u
          simp only [FloatDType.cast, FloatDType.toWithBot, FloatDType.ofWithBot,
            WithBot.realAdd, Option.map₂]
          rw [tileDot_of_some
            (a := fun m k => tritonRdFp16 s.mem ⟨"A"⟩ ((by_ * BM + m.val) * K + (start * BK + k.val)))
            (b := fun k n => tritonRdFp16 s.mem ⟨"B"⟩ ((start * BK + k.val) * N + (bx * BN + n.val)))]
          change some ((∑ k : Fin BK, _) + tiledDotReal R Bool.false N K BK s.mem start _ _) =
            some (tiledDotReal R Bool.false N K BK s.mem (start + 1) _ _)
          rw [tiledDotReal_succ, add_comm]
          simp
    obtain ⟨s', hs', hmem', hpids', hrm', hrn', hrk', hacc'⟩ := hstep
    rw [hs']
    rw [← hmem'] at hacc'
    obtain ⟨f, hf, hfmem, hfpids, hfrm, hfrn, hfacc⟩ :=
      ih (start + 1) (by omega) s' bx by_ hrm' hrn' hrk' hacc'
    exact ⟨f, hf, hfmem.trans hmem', hfpids.trans hpids', hfrm, hfrn, by rwa [hmem'] at hfacc⟩

/-- Exact per-block closed-form execution of `tritonGemmAlg` for EVERY `R : RoundingModel`
and EVERY `BlockState s` (whenever `BN ≤ N`). -/
theorem tritonGemmAlg_execR (R : RoundingModel) {N K BM BN BK numKTiles : Nat}
    (hBN : BN ≤ N) (s : BlockState) :
    ∃ f, execR R (tritonGemmAlg N K BM BN BK numKTiles) s = some f ∧
      f.mem = wrTileFp16 s.mem ⟨"C"⟩ N BM BN (s.pids 0) (s.pids 1)
        (fun mi ni => R.round .fp16
          (tiledDotReal R Bool.false N K BK s.mem numKTiles
            (s.pids 1 * BM + mi.val) (s.pids 0 * BN + ni.val))) ∧
      f.pids = s.pids := by
  have hloop := gemmLoop_step R Bool.false N K BM BN BK numKTiles 0 (Nat.zero_le _)
  unfold execR
  rw [tritonGemmAlg_body_eq]
  simp only [stepStmtsR, stepStmtR, evalOpR, Tile.bop, Tile.vec, Tile.scalar,
    NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
    bind, Option.bind, castTile, BlockState.setReg, ↓reduceDIte, String.reduceEq]
  have hstep := hloop
    (((s.setReg "pid_n" .nat [] (Tile.scalar (s.pids 0))).setReg "pid_m" .nat [] (Tile.scalar (s.pids 1))).setReg
      "rm" .nat [BM] ⟨fun i => s.pids 1 * BM + i.1.val⟩ |>.setReg
      "rn" .nat [BN] ⟨fun i => s.pids 0 * BN + i.1.val⟩ |>.setReg
      "rk" .nat [BK] ⟨fun i => i.1.val⟩ |>.setReg
      "acc" .real [BM, BN] ⟨fun _ => some 0⟩)
    (s.pids 0) (s.pids 1)
    (by simp [BlockState.setReg])
    (by simp [BlockState.setReg])
    (by simp [BlockState.setReg])
    (by
      simp only [BlockState.setReg, ↓reduceDIte, Option.some.injEq]
      ext ⟨mi, ni, u⟩
      cases u
      simp [tiledDotReal_zero])
  obtain ⟨fl, hfl, hfl_mem, hfl_pids, hfl_rm, hfl_rn, hfl_acc⟩ := hstep
  simp only [BlockState.setReg, castTile, Tile.scalar] at hfl
  rw [hfl]
  simp only [FloatDType.toTileDType, evalOpR_ref, evalOpR_withPrecision_real,
    evalOpR_expandDim_0, evalOpR_expandDim_1, evalOpR_castFloat_fp16,
    hfl_rm, hfl_rn, hfl_acc, Tile.expandDim, dropInsertedIndex_0, dropInsertedIndex_1,
    Tile.scalar, Region.cast, BlockState.writeMemTypedR, Option.map, ↓reduceIte]
  refine ⟨_, rfl, ?_, ?_⟩
  · have hfold := foldl_writeMemAsR_fp16_tile R (BM := BM) hBN fl ⟨"C"⟩
      (bx := s.pids 0) (by_ := s.pids 1)
      (fun (mi : Fin BM) (ni : Fin BN) => R.round .fp16
        (tiledDotReal R Bool.false N K BK s.mem numKTiles
          (s.pids 1 * BM + mi.val) (s.pids 0 * BN + ni.val)))
    have hmem : fl.mem = s.mem := hfl_mem
    rw [hmem] at hfold
    refine hfold.trans ?_
    congr 1
    funext mi ni
    exact R.round_idem .fp16 _
  · have hp : ∀ (l : List (TileIndex [BM, BN])) (acc : BlockState)
        (g : TileIndex [BM, BN] → TileCarrier .fp16),
        (l.foldl (fun a idx => a.writeMemAsR R .fp16 ⟨"C"⟩
          ((s.pids 1 * BM + idx.1.val) * N + (s.pids 0 * BN + idx.2.1.val)) (g idx)) acc).pids =
        acc.pids := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih => intro acc g; rw [List.foldl_cons, ih]; rfl
    rw [hp, hfl_pids]; rfl

/-- Exact per-block closed-form execution of `tilelangStagedGemmAlg` for EVERY `R : RoundingModel`
and EVERY `BlockState s` (whenever `BN ≤ N`). -/
theorem tilelangStagedGemmAlg_execR (R : RoundingModel) {N K BM BN BK numKTiles : Nat}
    (hBN : BN ≤ N) (s : BlockState) :
    ∃ f, execR R (tilelangStagedGemmAlg N K BM BN BK numKTiles) s = some f ∧
      f.mem = wrTileFp16 s.mem ⟨"C"⟩ N BM BN (s.pids 0) (s.pids 1)
        (fun mi ni => R.round .fp16
          (tiledDotReal R Bool.true N K BK s.mem numKTiles
            (s.pids 1 * BM + mi.val) (s.pids 0 * BN + ni.val))) ∧
      f.pids = s.pids := by
  have hloop := gemmLoop_step R Bool.true N K BM BN BK numKTiles 0 (Nat.zero_le _)
  unfold execR
  rw [tilelangStagedGemmAlg_body_eq]
  simp only [stepStmtsR, stepStmtR, evalOpR, Tile.bop, Tile.vec, Tile.scalar,
    NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
    bind, Option.bind, castTile, BlockState.setReg, ↓reduceDIte, String.reduceEq]
  have hstep := hloop
    (((s.setReg "pid_n" .nat [] (Tile.scalar (s.pids 0))).setReg "pid_m" .nat [] (Tile.scalar (s.pids 1))).setReg
      "rm" .nat [BM] ⟨fun i => s.pids 1 * BM + i.1.val⟩ |>.setReg
      "rn" .nat [BN] ⟨fun i => s.pids 0 * BN + i.1.val⟩ |>.setReg
      "rk" .nat [BK] ⟨fun i => i.1.val⟩ |>.setReg
      "acc" .real [BM, BN] ⟨fun _ => some 0⟩)
    (s.pids 0) (s.pids 1)
    (by simp [BlockState.setReg])
    (by simp [BlockState.setReg])
    (by simp [BlockState.setReg])
    (by
      simp only [BlockState.setReg, ↓reduceDIte, Option.some.injEq]
      ext ⟨mi, ni, u⟩
      cases u
      simp [tiledDotReal_zero])
  obtain ⟨fl, hfl, hfl_mem, hfl_pids, hfl_rm, hfl_rn, hfl_acc⟩ := hstep
  simp only [BlockState.setReg, castTile, Tile.scalar] at hfl
  rw [hfl]
  simp only [FloatDType.toTileDType, evalOpR_ref, evalOpR_withPrecision_real,
    evalOpR_expandDim_0, evalOpR_expandDim_1, evalOpR_castFloat_fp16,
    hfl_rm, hfl_rn, hfl_acc, Tile.expandDim, dropInsertedIndex_0, dropInsertedIndex_1,
    Tile.scalar, Region.cast, BlockState.writeMemTypedR, Option.map, ↓reduceIte]
  refine ⟨_, rfl, ?_, ?_⟩
  · have hfold := foldl_writeMemAsR_fp16_tile R (BM := BM) hBN fl ⟨"C"⟩
      (bx := s.pids 0) (by_ := s.pids 1)
      (fun (mi : Fin BM) (ni : Fin BN) => R.round .fp16
        (tiledDotReal R Bool.true N K BK s.mem numKTiles
          (s.pids 1 * BM + mi.val) (s.pids 0 * BN + ni.val)))
    have hmem : fl.mem = s.mem := hfl_mem
    rw [hmem] at hfold
    refine hfold.trans ?_
    congr 1
    funext mi ni
    exact R.round_idem .fp16 _
  · have hp : ∀ (l : List (TileIndex [BM, BN])) (acc : BlockState)
        (g : TileIndex [BM, BN] → TileCarrier .fp16),
        (l.foldl (fun a idx => a.writeMemAsR R .fp16 ⟨"C"⟩
          ((s.pids 1 * BM + idx.1.val) * N + (s.pids 0 * BN + idx.2.1.val)) (g idx)) acc).pids =
        acc.pids := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih => intro acc g; rw [List.foldl_cons, ih]; rfl
    rw [hp, hfl_pids]; rfl

/-- Exact per-block closed-form execution of `tritonGemmDroppedKTileAlg` (runs `numKTiles - 1`
iterations). -/
theorem tritonGemmDroppedKTileAlg_execR (R : RoundingModel) {N K BM BN BK numKTiles : Nat}
    (hBN : BN ≤ N) (s : BlockState) :
    ∃ f, execR R (tritonGemmDroppedKTileAlg N K BM BN BK numKTiles) s = some f ∧
      f.mem = wrTileFp16 s.mem ⟨"C"⟩ N BM BN (s.pids 0) (s.pids 1)
        (fun mi ni => R.round .fp16
          (tiledDotReal R Bool.false N K BK s.mem (numKTiles - 1)
            (s.pids 1 * BM + mi.val) (s.pids 0 * BN + ni.val))) ∧
      f.pids = s.pids := by
  have heq : tritonGemmDroppedKTileAlg N K BM BN BK numKTiles =
      tritonGemmAlg N K BM BN BK (numKTiles - 1) := rfl
  rw [heq]
  exact tritonGemmAlg_execR R hBN s

/-- Explicit loop body for negative control 1A (`tritonGemmWrongTransAlg`). -/
private def gemmWrongTransLoopBody (K BM BN BK : Nat) : List Stmt :=
  [ .assign .nat [BK] "offs_k"
      (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "kt") (.constNat BK)) (.ref .nat [BK] "rk")),
    .assign .fp16 [BM, BK] "a"
      (.load .fp16 (MemAccess.region (⟨"A"⟩ : RegionName).cast
        (.add .nat (.consR (.consL .nil))
          (.mul .nat .scalarR (.expandDim 1 (.ref .nat [BM] "rm")) (.constNat K))
          (.expandDim 0 (.ref .nat [BK] "offs_k")))) .none),
    .assign .fp16 [BK, BN] "b"
      (.load .fp16 (MemAccess.region (⟨"B"⟩ : RegionName).cast
        (.add .nat (.consL (.consR .nil))
          (.mul .nat .scalarR (.expandDim 0 (.ref .nat [BN] "rn")) (.constNat K))
          (.expandDim 1 (.ref .nat [BK] "offs_k")))) .none),
    .assign .real [BM, BN] "acc"
      (.dotAcc (batch := []) .fp16 .fp16 .real (.ref .fp16 [BM, BK] "a") (.ref .fp16 [BK, BN] "b")
        (.ref .real [BM, BN] "acc")) ]

private theorem tritonGemmWrongTransAlg_body_eq (N K BM BN BK numKTiles : Nat) :
    (tritonGemmWrongTransAlg N K BM BN BK numKTiles).body =
      [ .assign .nat [] "pid_n" (.programId 0),
        .assign .nat [] "pid_m" (.programId 1),
        .assign .nat [BM] "rm"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid_m") (.constNat BM)) (.arange BM)),
        .assign .nat [BN] "rn"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid_n") (.constNat BN)) (.arange BN)),
        .assign .nat [BK] "rk" (.arange BK),
        .assign .real [BM, BN] "acc" (.full [BM, BN] (.const 0)),
        .forRange "kt" 0 numKTiles 1 (gemmWrongTransLoopBody K BM BN BK),
        .store .fp16 [BM, BN]
          (MemAccess.region (⟨"C"⟩ : RegionName).cast
            (.add .nat (.consR (.consL .nil))
              (.mul .nat .scalarR (.expandDim 1 (.ref .nat [BM] "rm")) (.constNat N))
              (.expandDim 0 (.ref .nat [BN] "rn"))))
          (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "acc")))
          .none ] := rfl

/-- Loop-body stepping helper for negative control 1A (`tritonGemmWrongTransAlg`). -/
private theorem gemmWrongTransLoop_step (R : RoundingModel) (K BM BN BK : Nat) :
    ∀ (total start : Nat), start ≤ total → ∀ (s : BlockState) (bx by_ : Nat),
      s.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩ →
      s.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩ →
      s.regs .nat [BK] "rk" = some ⟨fun i => i.1.val⟩ →
      s.regs .real [BM, BN] "acc" =
        some ⟨fun i => some
          (tiledDotWrongTransReal K BK s.mem start (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩ →
      ∃ f, stepForRangeAuxR R "kt" start total 1 (gemmWrongTransLoopBody K BM BN BK) s = some f ∧
        f.mem = s.mem ∧
        f.pids = s.pids ∧
        f.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩ ∧
        f.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩ ∧
        f.regs .real [BM, BN] "acc" =
          some ⟨fun i => some
            (tiledDotWrongTransReal K BK s.mem total (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩ := by
  intro total
  suffices ∀ (rem start : Nat), start + rem = total → ∀ (s : BlockState) (bx by_ : Nat)
      (hrm : s.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩)
      (hrn : s.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩)
      (hrk : s.regs .nat [BK] "rk" = some ⟨fun i => i.1.val⟩)
      (hacc : s.regs .real [BM, BN] "acc" =
        some ⟨fun i => some
          (tiledDotWrongTransReal K BK s.mem start (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩),
      ∃ f, stepForRangeAuxR R "kt" start total 1 (gemmWrongTransLoopBody K BM BN BK) s = some f ∧
        f.mem = s.mem ∧
        f.pids = s.pids ∧
        f.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩ ∧
        f.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩ ∧
        f.regs .real [BM, BN] "acc" =
          some ⟨fun i => some
            (tiledDotWrongTransReal K BK s.mem total (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩ by
    intro start hstart
    exact this (total - start) start (Nat.add_sub_of_le hstart)
  intro rem
  induction rem with
  | zero =>
    intro start hsum s bx by_ hrm hrn _ hacc
    have hst : start = total := by omega
    subst hst
    refine ⟨s, ?_, rfl, rfl, hrm, hrn, hacc⟩
    unfold stepForRangeAuxR; simp
  | succ rem ih =>
    intro start hsum s bx by_ hrm hrn hrk hacc
    have hlt : start < total := by omega
    unfold stepForRangeAuxR
    rw [if_neg (by decide : (1 : Nat) ≠ 0), if_pos hlt]
    have hstep : ∃ s', stepStmtsR R (gemmWrongTransLoopBody K BM BN BK)
          (s.setReg "kt" .nat [] (Tile.scalar start)) = some s' ∧
        s'.mem = s.mem ∧ s'.pids = s.pids ∧
        s'.regs .nat [BM] "rm" = some ⟨fun i => by_ * BM + i.1.val⟩ ∧
        s'.regs .nat [BN] "rn" = some ⟨fun i => bx * BN + i.1.val⟩ ∧
        s'.regs .nat [BK] "rk" = some ⟨fun i => i.1.val⟩ ∧
        s'.regs .real [BM, BN] "acc" =
          some ⟨fun i => some
            (tiledDotWrongTransReal K BK s.mem (start + 1)
              (by_ * BM + i.1.val) (bx * BN + i.2.1.val))⟩ := by
      simp only [gemmWrongTransLoopBody,
        stepStmtsR, stepStmtR,
        evalOpR, evalOpR_ref, evalOpR_expandDim_0, evalOpR_expandDim_1, evalOpR_dotAcc_2d,
        BlockState.setReg, hrm, hrn, hrk, hacc, readMemValue_fp16_eq,
        Tile.bop, Tile.expandDim, dropInsertedIndex_0, dropInsertedIndex_1,
        Tile.scalar, NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
        Region.cast, castTile, bind, Option.bind, Option.map, ↓reduceDIte, String.reduceEq]
      refine ⟨_, rfl, rfl, rfl, ?_, ?_, ?_, ?_⟩
      · simp only [↓reduceDIte, String.reduceEq, hrm]
      · simp only [↓reduceDIte, String.reduceEq, hrn]
      · simp only [↓reduceDIte, String.reduceEq, hrk]
      · simp only [↓reduceDIte, Option.some.injEq]
        ext ⟨mi, ni, u⟩
        cases u
        simp only [FloatDType.cast, FloatDType.toWithBot, FloatDType.ofWithBot,
          WithBot.realAdd, Option.map₂, ↓reduceIte]
        rw [tileDot_of_some
          (a := fun m k => tritonRdFp16 s.mem ⟨"A"⟩ ((by_ * BM + m.val) * K + (start * BK + k.val)))
          (b := fun k n => tritonRdFp16 s.mem ⟨"B"⟩ ((bx * BN + n.val) * K + (start * BK + k.val)))]
        change some ((∑ k : Fin BK, _) + tiledDotWrongTransReal K BK s.mem start _ _) =
          some (tiledDotWrongTransReal K BK s.mem (start + 1) _ _)
        simp [tiledDotWrongTransReal, Finset.sum_range_succ, add_comm]
    obtain ⟨s', hs', hmem', hpids', hrm', hrn', hrk', hacc'⟩ := hstep
    rw [hs']
    rw [← hmem'] at hacc'
    obtain ⟨f, hf, hfmem, hfpids, hfrm, hfrn, hfacc⟩ :=
      ih (start + 1) (by omega) s' bx by_ hrm' hrn' hrk' hacc'
    exact ⟨f, hf, hfmem.trans hmem', hfpids.trans hpids', hfrm, hfrn, by rwa [hmem'] at hfacc⟩

/-- Exact per-block closed-form execution of negative control 1A (`tritonGemmWrongTransAlg`). -/
theorem tritonGemmWrongTransAlg_execR (R : RoundingModel) {N K BM BN BK numKTiles : Nat}
    (hBN : BN ≤ N) (s : BlockState) :
    ∃ f, execR R (tritonGemmWrongTransAlg N K BM BN BK numKTiles) s = some f ∧
      f.mem = wrTileFp16 s.mem ⟨"C"⟩ N BM BN (s.pids 0) (s.pids 1)
        (fun mi ni => R.round .fp16
          (tiledDotWrongTransReal K BK s.mem numKTiles
            (s.pids 1 * BM + mi.val) (s.pids 0 * BN + ni.val))) ∧
      f.pids = s.pids := by
  have hloop := gemmWrongTransLoop_step R K BM BN BK numKTiles 0 (Nat.zero_le _)
  unfold execR
  rw [tritonGemmWrongTransAlg_body_eq]
  simp only [stepStmtsR, stepStmtR, evalOpR, Tile.bop, Tile.vec, Tile.scalar,
    NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex,
    bind, Option.bind, castTile, BlockState.setReg, ↓reduceDIte, String.reduceEq]
  have hstep := hloop
    (((s.setReg "pid_n" .nat [] (Tile.scalar (s.pids 0))).setReg "pid_m" .nat [] (Tile.scalar (s.pids 1))).setReg
      "rm" .nat [BM] ⟨fun i => s.pids 1 * BM + i.1.val⟩ |>.setReg
      "rn" .nat [BN] ⟨fun i => s.pids 0 * BN + i.1.val⟩ |>.setReg
      "rk" .nat [BK] ⟨fun i => i.1.val⟩ |>.setReg
      "acc" .real [BM, BN] ⟨fun _ => some 0⟩)
    (s.pids 0) (s.pids 1)
    (by simp [BlockState.setReg])
    (by simp [BlockState.setReg])
    (by simp [BlockState.setReg])
    (by
      simp only [BlockState.setReg, ↓reduceDIte, Option.some.injEq]
      ext ⟨mi, ni, u⟩
      cases u
      simp [tiledDotWrongTransReal])
  obtain ⟨fl, hfl, hfl_mem, hfl_pids, hfl_rm, hfl_rn, hfl_acc⟩ := hstep
  simp only [BlockState.setReg, castTile, Tile.scalar] at hfl
  rw [hfl]
  simp only [FloatDType.toTileDType, evalOpR_ref, evalOpR_withPrecision_real,
    evalOpR_expandDim_0, evalOpR_expandDim_1, evalOpR_castFloat_fp16,
    hfl_rm, hfl_rn, hfl_acc, Tile.expandDim, dropInsertedIndex_0, dropInsertedIndex_1,
    Tile.scalar, Region.cast, BlockState.writeMemTypedR, Option.map, ↓reduceIte]
  refine ⟨_, rfl, ?_, ?_⟩
  · have hfold := foldl_writeMemAsR_fp16_tile R (BM := BM) hBN fl ⟨"C"⟩
      (bx := s.pids 0) (by_ := s.pids 1)
      (fun (mi : Fin BM) (ni : Fin BN) => R.round .fp16
        (tiledDotWrongTransReal K BK s.mem numKTiles
          (s.pids 1 * BM + mi.val) (s.pids 0 * BN + ni.val)))
    have hmem : fl.mem = s.mem := hfl_mem
    rw [hmem] at hfold
    refine hfold.trans ?_
    congr 1
    funext mi ni
    exact R.round_idem .fp16 _
  · have hp : ∀ (l : List (TileIndex [BM, BN])) (acc : BlockState)
        (g : TileIndex [BM, BN] → TileCarrier .fp16),
        (l.foldl (fun a idx => a.writeMemAsR R .fp16 ⟨"C"⟩
          ((s.pids 1 * BM + idx.1.val) * N + (s.pids 0 * BN + idx.2.1.val)) (g idx)) acc).pids =
        acc.pids := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih => intro acc g; rw [List.foldl_cons, ih]; rfl
    rw [hp, hfl_pids]; rfl

/-! ## Section 3: V2.1 Frozen `CrossFrontendEquiv` (Shared `AlgKernel` Base)

Projects BOTH:
- Triton `tritonGemmKernel` via the public `VeriTile.Equiv.CrossFrontend.tritonProjection`, AND
- TileLang `tilelangGemmAt` (whose source semantics runs the real signed A5
  `GemmTileConfig.runPipelinedKernel` via `clearContract`, `copyContract`, and
  `gemmContract supportConservative`) via `tilelangGemmSingleProjection`, with a
  genuine non-vacuous `Projection.adequate` theorem across ALL `RoundingModel R`
  and ALL `BlockState s`! -/

/-- Single-CTA TileLang GEMM frontend semantics: for the admitted TileLang GEMM
program specialized at `cfg`, source execution runs the REAL signed A5 contract
pipeline (`T.clear`, `T.copy`, `T.gemm` under `supportConservative`, `T.copy`)
on `singleInitial s` and projects rank-0 global memory back to `BlockState`. -/
def tilelangGemmSingleFrontend {sh : GemmShape} (cfg : GemmConfig sh) :
    FrontendSemantics (Except String Program) where
  inputs _ := [⟨"A"⟩, ⟨"B"⟩]
  outputs _ := [⟨"C"⟩]
  run p R s :=
    open Classical in
    if p = tilelangGemmAt sh.M sh.N sh.K cfg.blockM cfg.blockN cfg.blockK then
      ((cfg.tileConfig (s.pids 0) (s.pids 1)).runPipelinedKernel R supportConservative
        cfg.numKTiles cfg.numStages (singleInitial s)).map fun σ' =>
          { s with mem := rankZeroMemory σ'.cell }
    else none

/-- Genuine non-vacuous `Projection` from the A5 TileLang GEMM source semantics to
the shared `AlgKernel` base (`tilelangStagedGemmAlg`). Adequacy is PROVED against
`cta_pipelined_spec` (the real A5 `clearContract`/`copyContract`/`gemmContract`
execution) for EVERY `RoundingModel R` and EVERY `BlockState s`. -/
def tilelangGemmSingleProjection {sh : GemmShape} (cfg : GemmConfig sh) :
    Projection (tilelangGemmSingleFrontend cfg) where
  lower p :=
    open Classical in
    if p = tilelangGemmAt sh.M sh.N sh.K cfg.blockM cfg.blockN cfg.blockK then
      some (tilelangStagedGemmAlg sh.N sh.K cfg.blockM cfg.blockN cfg.blockK cfg.numKTiles)
    else none
  ports p k h := by
    by_cases hp : p = tilelangGemmAt sh.M sh.N sh.K cfg.blockM cfg.blockN cfg.blockK
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = tilelangGemmAt sh.M sh.N sh.K cfg.blockM cfg.blockN cfg.blockK
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h
      obtain ⟨f, hf, hfmem, _⟩ :=
        tilelangStagedGemmAlg_execR R cfg.blockN_le_N (K := sh.K) (BM := cfg.blockM)
          (BK := cfg.blockK) (numKTiles := cfg.numKTiles) s
      obtain ⟨σ_p, hpip, _, _, hfr, hout⟩ :=
        cta_pipelined_spec cfg R (s.pids 0) (s.pids 1) (singleInitial s)
      simp only [tilelangGemmSingleFrontend, hp, ↓reduceIte, hf, hpip, Option.map_some,
        Option.some.injEq]
      rw [hfmem]
      funext reg off
      by_cases hc : reg = ⟨"C"⟩ ∧ ∃ (mi : Fin cfg.blockM) (ni : Fin cfg.blockN),
          off = (s.pids 1 * cfg.blockM + mi.val) * sh.N + (s.pids 0 * cfg.blockN + ni.val)
      · obtain ⟨rfl, mi, ni, rfl⟩ := hc
        rw [wrTileFp16_at cfg.blockN_le_N]
        have ho := hout mi.val mi.isLt ni.val ni.isLt
        change MemCell.of .fp16 (FloatDType.fp16.ofReal _) =
          σ_p.cell (addrC sh (s.pids 1 * cfg.blockM + mi.val) (s.pids 0 * cfg.blockN + ni.val))
        rw [ho]
        have hdot := tiledDotReal_staged_eq_gemmSpecReal cfg R (singleInitial s)
          (s.pids 1 * cfg.blockM + mi.val) (s.pids 0 * cfg.blockN + ni.val)
        have hmemEq : rankZeroMemory (singleInitial s).cell = s.mem := rfl
        rw [hmemEq] at hdot
        rw [hdot]
        rfl
      · rw [wrTileFp16_other s.mem ⟨"C"⟩ sh.N cfg.blockM cfg.blockN (s.pids 0) (s.pids 1) _ reg off hc]
        have hnotC : (⟨.global 0, reg, off⟩ : Addr) ∉
            (cfg.tileConfig (s.pids 0) (s.pids 1)).tileC.cells := by
          intro hmem
          obtain ⟨m, hm, n, hn, heq⟩ := (mem_tileC_cells_iff cfg (s.pids 0) (s.pids 1)).1 hmem
          have hreg : reg = ⟨"C"⟩ := congrArg Addr.region heq
          have hoff : off = (s.pids 1 * cfg.blockM + m) * sh.N + (s.pids 0 * cfg.blockN + n) :=
            congrArg Addr.offset heq
          exact hc ⟨hreg, ⟨m, hm⟩, ⟨n, hn⟩, hoff⟩
        have hfr' := hfr ⟨.global 0, reg, off⟩ (by simp) (by simp) hnotC
        exact hfr'.symm
    · simp [hp] at h

/-- **V2.1 Headline Theorem (GEMM, Shared `AlgKernel` Base):**
For EVERY `sh : GemmShape`, EVERY admitted `cfg : GemmConfig sh`, and EVERY `BlockState s`,
the quoted Triton GEMM (`tritonGemmKernel`, projected via public `tritonProjection`) and the
quoted TileLang GEMM (`tilelangGemmAt`, projected via `tilelangGemmSingleProjection` with
real A5 `runPipelinedKernel` adequacy) satisfy frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem gemm_crossFrontend_equiv {sh : GemmShape} (cfg : GemmConfig sh) (s : BlockState) :
    CrossFrontendEquiv tritonProjection (tilelangGemmSingleProjection cfg)
      (tritonGemmKernel sh.N sh.K cfg.blockM cfg.blockN cfg.blockK cfg.numKTiles)
      (tilelangGemmAt sh.M sh.N sh.K cfg.blockM cfg.blockN cfg.blockK)
      .triv s := by
  let kT := tritonGemmAlg sh.N sh.K cfg.blockM cfg.blockN cfg.blockK cfg.numKTiles
  let kL := tilelangStagedGemmAlg sh.N sh.K cfg.blockM cfg.blockN cfg.blockK cfg.numKTiles
  have hT_low : tritonProjection.lower
      (tritonGemmKernel sh.N sh.K cfg.blockM cfg.blockN cfg.blockK cfg.numKTiles) = some kT := by
    change (tritonGemmKernel sh.N sh.K cfg.blockM cfg.blockN cfg.blockK cfg.numKTiles).toAlgorithm?.toOption = some kT
    rw [tritonGemmKernel_projects]; rfl
  have hL_low : (tilelangGemmSingleProjection cfg).lower
      (tilelangGemmAt sh.M sh.N sh.K cfg.blockM cfg.blockN cfg.blockK) = some kL := by
    simp [tilelangGemmSingleProjection, kL]
  obtain ⟨fT, hfT, hfT_mem, _⟩ := tritonGemmAlg_execR .triv cfg.blockN_le_N
    (K := sh.K) (BM := cfg.blockM) (BK := cfg.blockK) (numKTiles := cfg.numKTiles) s
  obtain ⟨fL, hfL, hfL_mem, _⟩ := tilelangStagedGemmAlg_execR .triv cfg.blockN_le_N
    (K := sh.K) (BM := cfg.blockM) (BK := cfg.blockK) (numKTiles := cfg.numKTiles) s
  have hmemEq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem]
    rfl
  refine ⟨kT, kL, hT_low, hL_low, ?_, ?_, ?_, ?_, ?_⟩
  · have h1 := (tritonProjection.ports _ _ hT_low).1
    have h2 := ((tilelangGemmSingleProjection cfg).ports _ _ hL_low).1
    exact h1.symm.trans h2
  · have h1 := (tritonProjection.ports _ _ hT_low).2
    have h2 := ((tilelangGemmSingleProjection cfg).ports _ _ hL_low).2
    exact h1.symm.trans h2
  · exact ⟨fT, by
      simp only [tritonFrontend, tritonGemmKernel_projects]
      exact hfT⟩
  · have had := (tilelangGemmSingleProjection cfg).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangGemmSingleFrontend cfg).run _ .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput]
    dsimp only [kT, kL]
    simp only [hfT, hfL, Option.some.injEq, exists_eq_left', hmemEq]

/-! ## Section 4: Multi-CTA Triton GEMM `Launch` & V2.2 `DistCrossFrontendEquiv`

Lifts `tritonGemmAlg` to a genuine multi-CTA `Launch Unit` (`tritonGemmLaunch w R cfgT`)
where each CTA `(bx, by_)` runs `execR R (tritonGemmAlg ...)` on rank-0 global memory,
proves `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and
`DistCrossFrontendEquiv` against TileLang's `gemmLaunch w R cfgL` across **arbitrary
different** tile configurations `cfgT cfgL : GemmConfig sh`! -/

/-- `BlockState` representing CTA `(bx, by_)` reading rank-0 global memory of `σ`. -/
def tritonGemmBlockState (bx by_ : Nat) (σ : DistState) : BlockState :=
  { (default : BlockState) with
    mem := rankZeroMemory σ.cell
    pids := fun ax => if ax = 0 then bx else if ax = 1 then by_ else 0 }

/-- Rank-0 global read set of Triton CTA `(bx, by_)`: all `A` and `B` cells read across
the `K` loop (`tileGlobalReads cfg bx by_`). -/
def tritonGemmCtaSegment {sh : GemmShape} (R : RoundingModel) (cfg : GemmConfig sh)
    (bx by_ : Nat) : Segment where
  agent := .cta (GemmConfig.ctaOf bx by_)
  run σ :=
    (execR R (tritonGemmAlg sh.N sh.K cfg.blockM cfg.blockN cfg.blockK cfg.numKTiles)
      (tritonGemmBlockState bx by_ σ)).map fun f =>
        { σ with cell := fun p =>
            if p.space = .global 0 then f.mem p.region p.offset else σ.cell p }
  reads _ := tileGlobalReads cfg bx by_
  writes _ := (cfg.tileConfig bx by_).tileC.cells

theorem tritonGemmCtaSegment_run_exact {sh : GemmShape} (R : RoundingModel) (cfg : GemmConfig sh)
    (bx by_ : Nat) (σ : DistState) :
    ∃ σ', (tritonGemmCtaSegment R cfg bx by_).run σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.context = σ.context ∧
      (∀ p, p ∉ (cfg.tileConfig bx by_).tileC.cells → σ'.cell p = σ.cell p) ∧
      (∀ m < cfg.blockM, ∀ n < cfg.blockN,
        σ'.cell (addrC sh (by_ * cfg.blockM + m) (bx * cfg.blockN + n)) =
          ⟨.fp16, some (R.round .fp16
            (tiledDotReal R Bool.false sh.N sh.K cfg.blockK (rankZeroMemory σ.cell) cfg.numKTiles
              (by_ * cfg.blockM + m) (bx * cfg.blockN + n)))⟩) := by
  obtain ⟨f, hf, hfmem, _⟩ := tritonGemmAlg_execR R cfg.blockN_le_N
    (K := sh.K) (BM := cfg.blockM) (BK := cfg.blockK) (numKTiles := cfg.numKTiles)
    (tritonGemmBlockState bx by_ σ)
  have hpid0 : (tritonGemmBlockState bx by_ σ).pids 0 = bx := rfl
  have hpid1 : (tritonGemmBlockState bx by_ σ).pids 1 = by_ := rfl
  rw [hpid0, hpid1] at hfmem
  refine ⟨{ σ with cell := fun p =>
      if p.space = .global 0 then f.mem p.region p.offset else σ.cell p },
    by simp [tritonGemmCtaSegment, hf], rfl, rfl, ?_, ?_⟩
  · intro p hp
    dsimp only
    split_ifs with hsp
    · rw [hfmem, wrTileFp16_other]
      · cases p with | mk sp reg off =>
        dsimp only at hsp; subst hsp; rfl
      · rintro ⟨hreg, mi, ni, hoff⟩
        apply hp
        rw [mem_tileC_cells_iff]
        refine ⟨mi.val, mi.isLt, ni.val, ni.isLt, ?_⟩
        cases p with | mk sp reg off =>
        dsimp only at hsp hreg hoff
        subst hsp; subst hreg; subst hoff
        rfl
    · rfl
  · intro m hm n hn
    dsimp only [addrC]
    rw [if_pos rfl, hfmem]
    exact wrTileFp16_at cfg.blockN_le_N (rankZeroMemory σ.cell) ⟨"C"⟩ _ ⟨m, hm⟩ ⟨n, hn⟩

private theorem tiledDotReal_congr_on_reads {sh : GemmShape} (cfg : GemmConfig sh)
    (R : RoundingModel) (bx by_ : Nat) {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn (tileGlobalReads cfg bx by_) σ₁ σ₂)
    {m n : Nat} (hm : m < cfg.blockM) (hn : n < cfg.blockN) :
    tiledDotReal R Bool.false sh.N sh.K cfg.blockK (rankZeroMemory σ₁.cell) cfg.numKTiles
      (by_ * cfg.blockM + m) (bx * cfg.blockN + n) =
    tiledDotReal R Bool.false sh.N sh.K cfg.blockK (rankZeroMemory σ₂.cell) cfg.numKTiles
      (by_ * cfg.blockM + m) (bx * cfg.blockN + n) := by
  unfold tiledDotReal
  apply Finset.sum_congr rfl
  intro t ht
  have ht' : t < cfg.numKTiles := Finset.mem_range.1 ht
  apply Finset.sum_congr rfl
  intro ki _
  have hA_in : addrA sh (by_ * cfg.blockM + m) (t * cfg.blockK + ki.val) ∈
      tileGlobalReads cfg bx by_ := by
    refine ⟨t, ht', Or.inl ?_⟩
    rw [← tileA_addrAt cfg bx by_ t m ki.val, mem_cells, Region.addrs]
    exact List.mem_map.2 ⟨[m, ki.val], mem_indices.2 (by
      simp [GemmConfig.tileConfig, Region.extents, inBounds, hm, ki.isLt]), rfl⟩
  have hB_in : addrB sh (t * cfg.blockK + ki.val) (bx * cfg.blockN + n) ∈
      tileGlobalReads cfg bx by_ := by
    refine ⟨t, ht', Or.inr ?_⟩
    rw [← tileB_addrAt cfg bx by_ t ki.val n, mem_cells, Region.addrs]
    exact List.mem_map.2 ⟨[ki.val, n], mem_indices.2 (by
      simp [GemmConfig.tileConfig, Region.extents, inBounds, ki.isLt, hn]), rfl⟩
  have hAeq : σ₁.cell (addrA sh (by_ * cfg.blockM + m) (t * cfg.blockK + ki.val)) =
      σ₂.cell (addrA sh (by_ * cfg.blockM + m) (t * cfg.blockK + ki.val)) := hag _ hA_in
  have hBeq : σ₁.cell (addrB sh (t * cfg.blockK + ki.val) (bx * cfg.blockN + n)) =
      σ₂.cell (addrB sh (t * cfg.blockK + ki.val) (bx * cfg.blockN + n)) := hag _ hB_in
  simp only [Bool.false_eq_true, ↓reduceIte, tritonRdFp16, rankZeroMemory]
  rw [show (⟨.global 0, ⟨"A"⟩, (by_ * cfg.blockM + m) * sh.K + (t * cfg.blockK + ki.val)⟩ : Addr) =
      addrA sh (by_ * cfg.blockM + m) (t * cfg.blockK + ki.val) from rfl,
      show (⟨.global 0, ⟨"B"⟩, (t * cfg.blockK + ki.val) * sh.N + (bx * cfg.blockN + n)⟩ : Addr) =
      addrB sh (t * cfg.blockK + ki.val) (bx * cfg.blockN + n) from rfl,
      hAeq, hBeq]

theorem tritonGemmCtaSegment_footprintSound {sh : GemmShape} (R : RoundingModel)
    (cfg : GemmConfig sh) (bx by_ : Nat) :
    (tritonGemmCtaSegment R cfg bx by_).FootprintSound where
  frame σ σ' hrun p hp := by
    obtain ⟨σ₁, h1, _, _, hfr, _⟩ := tritonGemmCtaSegment_run_exact R cfg bx by_ σ
    rw [h1] at hrun; cases hrun
    exact hfr p hp
  confined σ σ' hrun := by
    obtain ⟨σ₁, h1, hnr, hctx, hfr, _⟩ := tritonGemmCtaSegment_run_exact R cfg bx by_ σ
    rw [h1] at hrun; cases hrun
    have hvis : ∀ p, ¬ ViewName.Visible (.cta (GemmConfig.ctaOf bx by_)) p →
        σ'.cell p = σ.cell p := fun p hnv => by
      apply hfr p
      intro hm
      apply hnv
      rw [ViewName.visible_iff_accessible]
      have hsp : p.space = .global 0 := Region.space_of_mem_cells hm
      rw [hsp]; trivial
    refine ⟨⟨σ'.view (.cta (GemmConfig.ctaOf bx by_)), ?_⟩, ?_⟩
    · have hcell : (σ.setView (.cta (GemmConfig.ctaOf bx by_))
          (σ'.view (.cta (GemmConfig.ctaOf bx by_)))).cell = σ'.cell := by
        funext p
        rw [DistState.setView_eq_setSubView]
        by_cases hp : ViewName.Visible (.cta (GemmConfig.ctaOf bx by_)) p
        · rw [DistState.cell_setSubView_of_visible _ rfl _ _ hp,
              DistState.view_eq_subView, DistState.subView_mem_visible _ rfl _ hp]
        · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
          exact (hvis p hp).symm
      have hnr' : (σ.setView (.cta (GemmConfig.ctaOf bx by_))
          (σ'.view (.cta (GemmConfig.ctaOf bx by_)))).numRanks = σ'.numRanks := hnr.symm
      have hctx' : (σ.setView (.cta (GemmConfig.ctaOf bx by_))
          (σ'.view (.cta (GemmConfig.ctaOf bx by_)))).context = σ'.context := by
        cases σ with | mk n1 c1 x1 =>
        cases σ' with | mk n2 c2 x2 =>
        dsimp only at hnr hctx
        subst hnr; subst hctx
        have hsame :
            (({ numRanks := n2, cell := c1, context := x2 } : DistState).setView
              (.cta (GemmConfig.ctaOf bx by_))
              (({ numRanks := n2, cell := c2, context := x2 } : DistState).view
                (.cta (GemmConfig.ctaOf bx by_)))).context =
            (({ numRanks := n2, cell := c2, context := x2 } : DistState).setView
              (.cta (GemmConfig.ctaOf bx by_))
              (({ numRanks := n2, cell := c2, context := x2 } : DistState).view
                (.cta (GemmConfig.ctaOf bx by_)))).context := rfl
        rw [hsame]
        exact congrArg DistState.context
          (DistState.setView_view ⟨n2, c2, x2⟩ (.cta (GemmConfig.ctaOf bx by_)))
      cases hs : σ.setView (.cta (GemmConfig.ctaOf bx by_))
          (σ'.view (.cta (GemmConfig.ctaOf bx by_)))
      cases σ'
      simp only [hs] at hnr' hcell hctx'
      subst hnr'; subst hcell; subst hctx'
      exact hs.symm
    · intro a _ _
      cases σ with | mk n1 c1 x1 =>
      cases σ' with | mk n2 c2 x2 =>
      dsimp only at hnr hctx
      subst hnr; subst hctx
      cases a <;> rfl
  reads_determine σ₁ σ₂ hag hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun₁ => ?_⟩
    obtain ⟨σ₁'', h1, hnr1, hctx1, _, hout1⟩ := tritonGemmCtaSegment_run_exact R cfg bx by_ σ₁
    rw [h1] at hrun₁; cases hrun₁
    obtain ⟨σ₂', h2, hnr2, hctx2, _, hout2⟩ := tritonGemmCtaSegment_run_exact R cfg bx by_ σ₂
    refine ⟨σ₂', h2, ?_, ?_⟩
    · intro p hp
      obtain ⟨m, hm, n, hn, rfl⟩ := (mem_tileC_cells_iff cfg bx by_).1 hp
      rw [hout1 m hm n hn, hout2 m hm n hn, tiledDotReal_congr_on_reads cfg R bx by_ hag hm hn]
    · cases σ₁; cases σ₂; cases σ₁'; cases σ₂'
      dsimp only at hnr1 hctx1 hnr2 hctx2
      subst hnr1; subst hctx1; subst hnr2; subst hctx2
      apply BlockState.ext
      · intro _ _; rfl
      · intro dt sh nm; exact congrFun (congrFun (congrFun (congrArg BlockState.regs hloc) dt) sh) nm
      · intro ax; exact congrFun (congrArg BlockState.pids hloc) ax
      · intro rg o; exact congrFun (congrFun (congrArg BlockState.undef hloc) rg) o
      · intro ax; exact congrFun (congrArg BlockState.numPids hloc) ax

theorem tritonGemmCtaSegment_disjoint {sh : GemmShape} (cfg : GemmConfig sh)
    {bx₁ by₁ bx₂ by₂ : Nat} (hbx₁ : bx₁ < cfg.gridN) (hbx₂ : bx₂ < cfg.gridN)
    (hne : (bx₁, by₁) ≠ (bx₂, by₂)) :
    Disjoint (cfg.tileConfig bx₁ by₁).tileC.cells
      (tileGlobalReads cfg bx₂ by₂ ∪ (cfg.tileConfig bx₂ by₂).tileC.cells) := by
  rw [Set.disjoint_left]
  intro p hp₁ hp₂
  have hrg1 : p.region = ⟨"C"⟩ := region_of_mem_cells hp₁
  rcases hp₂ with ⟨_, _, hA | hB⟩ | hc₂
  · have hrg2 : p.region = ⟨"A"⟩ := region_of_mem_cells hA
    rw [hrg1] at hrg2; exact (by decide : (⟨"C"⟩ : RegionName) ≠ ⟨"A"⟩) hrg2
  · have hrg2 : p.region = ⟨"B"⟩ := region_of_mem_cells hB
    rw [hrg1] at hrg2; exact (by decide : (⟨"C"⟩ : RegionName) ≠ ⟨"B"⟩) hrg2
  · exact Set.disjoint_left.1 (tileC_cells_disjoint cfg hbx₁ hbx₂ hne) hp₁ hc₂

/-- Multi-CTA `Launch Unit` for tiled Triton GEMM (`tritonGemmKernel` lowered via `toAlgorithm?`). -/
def tritonGemmLaunch {sh : GemmShape} (w : CellWrites) (R : RoundingModel) (cfg : GemmConfig sh) :
    Launch Unit where
  program a :=
    ⟨fun _ =>
      match ctaCoords? cfg.gridN cfg.gridM a with
      | some (bx, by_) => tritonGemmCtaSegment R cfg bx by_
      | none => noopSegment a,
     fun _ _ => .finish⟩
  start a := (ctaCoords? cfg.gridN cfg.gridM a).map fun _ => ()
  symm _ := Bool.false
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := w

private structure TritonGemmInv {sh : GemmShape} (R : RoundingModel) (cfg : GemmConfig sh)
    (init : DistState) (c : Config Unit) : Prop where
  pendingEmpty : c.pending = []
  pcReady : ∀ a cur, c.pc a = some cur →
    cur = .ready () ∧ (ctaCoords? cfg.gridN cfg.gridM a).isSome = Bool.true
  histOk : ∀ (k : Nat) (occ : Occurrence), c.history[k]? = some occ →
    ∃ bx by_, bx < cfg.gridN ∧ by_ < cfg.gridM ∧
      occ = Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
        (tileGlobalReads cfg bx by_) (cfg.tileConfig bx by_).tileC.cells ∧
      c.pc (.cta (GemmConfig.ctaOf bx by_)) = none
  histUnique : ∀ (i j : Nat) (bx by_ : Nat),
    c.history[i]? = some (Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
      (tileGlobalReads cfg bx by_) (cfg.tileConfig bx by_).tileC.cells) →
    c.history[j]? = some (Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
      (tileGlobalReads cfg bx by_) (cfg.tileConfig bx by_).tileC.cells) →
    i = j
  globalFrame : ∀ p : Addr, p.space = .global 0 → p ∉ matCSet sh → c.mem.cell p = init.cell p
  tileDone : ∀ bx by_, bx < cfg.gridN → by_ < cfg.gridM →
    c.pc (.cta (GemmConfig.ctaOf bx by_)) = none →
    ∀ m < cfg.blockM, ∀ n < cfg.blockN,
      c.mem.cell (addrC sh (by_ * cfg.blockM + m) (bx * cfg.blockN + n)) =
        ⟨.fp16, some (R.round .fp16
          (tiledDotReal R Bool.false sh.N sh.K cfg.blockK (rankZeroMemory init.cell) cfg.numKTiles
            (by_ * cfg.blockM + m) (bx * cfg.blockN + n)))⟩

private theorem tritonGemmInv_initial {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) :
    TritonGemmInv R cfg init ((tritonGemmLaunch w R cfg).initial init) where
  pendingEmpty := rfl
  pcReady a cur h := by
    simp only [Launch.initial, tritonGemmLaunch] at h
    cases hc : ctaCoords? cfg.gridN cfg.gridM a with
    | none => simp [hc] at h
    | some xy =>
      simp only [hc, Option.map_some, Option.some.injEq] at h
      exact ⟨h.symm, rfl⟩
  histOk _ _ h := by simp [Launch.initial] at h
  histUnique _ _ _ _ h _ := by simp [Launch.initial] at h
  globalFrame _ _ _ := rfl
  tileDone bx by_ hbx hby hpc := by
    simp [Launch.initial, tritonGemmLaunch, ctaCoords?_ctaOf hbx hby] at hpc

private theorem tritonGemmInv_step {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {c c' : Config Unit} {ch : Choice}
    (inv : TritonGemmInv R cfg init c) (st : step (tritonGemmLaunch w R cfg) c ch c') :
    TritonGemmInv R cfg init c' := by
  cases st with
  | @segment a pc seg mem atPC code owner _ success =>
    obtain ⟨hpc, hsome⟩ := inv.pcReady a (.ready pc) atPC
    cases pc
    obtain ⟨⟨bx, by_⟩, hcoords⟩ := Option.isSome_iff_exists.1 hsome
    obtain ⟨rfl, hbx, hby⟩ := ctaCoords?_eq_some_iff.1 hcoords
    have hseg : seg = tritonGemmCtaSegment R cfg bx by_ := by
      simpa [tritonGemmLaunch, ctaCoords?_ctaOf hbx hby] using code
    subst hseg
    obtain ⟨σ', hrun, _, _, hfr, hout⟩ := tritonGemmCtaSegment_run_exact R cfg bx by_ c.mem
    rw [hrun] at success; cases success
    have hagReads : DistState.AgreesOn (tileGlobalReads cfg bx by_) c.mem init := by
      intro p hp
      obtain ⟨_, _, hA | hB⟩ := hp
      · have hsp : p.space = .global 0 := Region.space_of_mem_cells hA
        have hrg : p.region = ⟨"A"⟩ := region_of_mem_cells hA
        exact inv.globalFrame p hsp (fun ⟨_, _, _, _, heq⟩ => by
          rw [heq] at hrg; exact (by decide : (⟨"C"⟩ : RegionName) ≠ ⟨"A"⟩) hrg)
      · have hsp : p.space = .global 0 := Region.space_of_mem_cells hB
        have hrg : p.region = ⟨"B"⟩ := region_of_mem_cells hB
        exact inv.globalFrame p hsp (fun ⟨_, _, _, _, heq⟩ => by
          rw [heq] at hrg; exact (by decide : (⟨"C"⟩ : RegionName) ≠ ⟨"B"⟩) hrg)
    have hnext : Next.cursor (((tritonGemmLaunch w R cfg).program
        (.cta (GemmConfig.ctaOf bx by_))).next () c.mem) = none := rfl
    have hnotPrev : ∀ k : Nat, c.history[k]? ≠
        some (Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
          (tileGlobalReads cfg bx by_) (cfg.tileConfig bx by_).tileC.cells) := by
      intro k hk
      obtain ⟨bx', by', _, _, heq, hnone⟩ := inv.histOk k _ hk
      have hpid := congrArg (fun o => match o with | .segment (.cta ct) _ _ => ct.pid | _ => []) heq
      simp only [GemmConfig.ctaOf, List.cons.injEq, and_true] at hpid
      obtain ⟨rfl, rfl⟩ := hpid
      rw [hnone] at atPC; cases atPC
    refine {
      pendingEmpty := inv.pendingEmpty
      pcReady := fun a' cur' h' => by
        dsimp only at h'
        rw [hnext] at h'
        by_cases hEq : a' = .cta (GemmConfig.ctaOf bx by_)
        · subst hEq; simp at h'
        · rw [Function.update_of_ne hEq] at h'
          exact inv.pcReady a' cur' h'
      histOk := fun k occ hk => by
        by_cases hlt : k < c.history.length
        · rw [List.getElem?_append_left hlt] at hk
          obtain ⟨bx', by', hbx', hby', hocc, hnone⟩ := inv.histOk k occ hk
          refine ⟨bx', by', hbx', hby', hocc, ?_⟩
          dsimp only
          rw [hnext]
          by_cases hEq : Agent.cta (GemmConfig.ctaOf bx' by') = .cta (GemmConfig.ctaOf bx by_)
          · rw [hEq]; simp
          · rw [Function.update_of_ne hEq]; exact hnone
        · have hk' : k = c.history.length := by
            have hlt' := (List.getElem?_eq_some_iff.1 hk).1
            simp only [List.length_append, List.length_singleton] at hlt'; omega
          subst hk'
          simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
            List.getElem?_cons_zero, Option.some.injEq] at hk
          exact ⟨bx, by_, hbx, hby, hk.symm, by rw [hnext]; simp⟩
      histUnique := fun i j bx' by' hi hj => by
        have hcase : ∀ idx, (c.history ++ [Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
              (tileGlobalReads cfg bx by_) (cfg.tileConfig bx by_).tileC.cells])[idx]? =
            some (.segment (.cta (GemmConfig.ctaOf bx' by'))
              (tileGlobalReads cfg bx' by') (cfg.tileConfig bx' by').tileC.cells) →
            (idx < c.history.length ∧ c.history[idx]? =
              some (.segment (.cta (GemmConfig.ctaOf bx' by'))
                (tileGlobalReads cfg bx' by') (cfg.tileConfig bx' by').tileC.cells)) ∨
            (idx = c.history.length ∧ bx' = bx ∧ by' = by_) := by
          intro idx hidx
          by_cases hlt : idx < c.history.length
          · rw [List.getElem?_append_left hlt] at hidx
            exact Or.inl ⟨hlt, hidx⟩
          · have hidx' : idx = c.history.length := by
              have hlt' := (List.getElem?_eq_some_iff.1 hidx).1
              simp only [List.length_append, List.length_singleton] at hlt'; omega
            subst hidx'
            simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
              List.getElem?_cons_zero, Option.some.injEq, Occurrence.segment.injEq] at hidx
            have hpid := congrArg (fun a => match a with | .cta ct => ct.pid | _ => []) hidx.1
            simp only [GemmConfig.ctaOf, List.cons.injEq, and_true] at hpid
            exact Or.inr ⟨rfl, hpid.1.symm, hpid.2.symm⟩
        rcases hcase i hi with ⟨_, hi'⟩ | ⟨rfl, rfl, rfl⟩
        · rcases hcase j hj with ⟨_, hj'⟩ | ⟨rfl, rfl, rfl⟩
          · exact inv.histUnique i j bx' by' hi' hj'
          · exact absurd hi' (hnotPrev i)
        · rcases hcase j hj with ⟨_, hj'⟩ | ⟨rfl, _, _⟩
          · exact absurd hj' (hnotPrev j)
          · rfl
      globalFrame := fun p hsp hout => by
        rw [hfr p (fun hm => hout (tileC_cells_subset_matCSet cfg hbx hby hm))]
        exact inv.globalFrame p hsp hout
      tileDone := fun bx' by' hbx' hby' hpc' m hm n hn => by
        dsimp only at hpc'
        rw [hnext] at hpc'
        by_cases hsame : (bx', by') = (bx, by_)
        · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsame.symm
          rw [hout m hm n hn, tiledDotReal_congr_on_reads cfg R bx by_ hagReads hm hn]
        · have hcta_ne : Agent.cta (GemmConfig.ctaOf bx' by') ≠ .cta (GemmConfig.ctaOf bx by_) := by
            intro h
            have hpid := congrArg (fun a => match a with | .cta ct => ct.pid | _ => []) h
            simp only [GemmConfig.ctaOf, List.cons.injEq, and_true] at hpid
            exact hsame (Prod.ext hpid.1 hpid.2)
          rw [Function.update_of_ne hcta_ne] at hpc'
          have hmem' : addrC sh (by' * cfg.blockM + m) (bx' * cfg.blockN + n) ∈
              (cfg.tileConfig bx' by').tileC.cells :=
            (mem_tileC_cells_iff cfg bx' by').2 ⟨m, hm, n, hn, rfl⟩
          have hnt : addrC sh (by' * cfg.blockM + m) (bx' * cfg.blockN + n) ∉
              (cfg.tileConfig bx by_).tileC.cells := fun hm' =>
            Set.disjoint_left.1 (tileC_cells_disjoint cfg hbx hbx' (Ne.symm hsame)) hm' hmem'
          rw [hfr _ hnt]
          exact inv.tileDone bx' by' hbx' hby' hpc' m hm n hn
    }
  | fire atPC _ _ =>
    obtain ⟨hcur, _⟩ := inv.pcReady _ _ atPC; cases hcur
  | deliver outstanding _ _ _ _ _ _ =>
    rw [inv.pendingEmpty] at outstanding; simp at outstanding

private theorem tritonGemmInv_run {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {sched : Schedule} {final : Config Unit}
    (run : Run (tritonGemmLaunch w R cfg) ((tritonGemmLaunch w R cfg).initial init) sched final) :
    TritonGemmInv R cfg init final := by
  have go : ∀ {s t : Config Unit} {cs}, Run (tritonGemmLaunch w R cfg) s cs t →
      TritonGemmInv R cfg init s → TritonGemmInv R cfg init t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (tritonGemmInv_step w R cfg init inv st)
  exact go run (tritonGemmInv_initial w R cfg init)

theorem tritonGemmLaunch_soundLaunch {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) : SoundLaunch (tritonGemmLaunch w R cfg) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    simp only [tritonGemmLaunch]
    cases hc : ctaCoords? cfg.gridN cfg.gridM a with
    | none => exact noopSegment_footprintSound a
    | some xy => exact tritonGemmCtaSegment_footprintSound R cfg xy.1 xy.2
  pidLength a c hstart hcta := by
    simp only [tritonGemmLaunch, Option.isSome_map] at hstart
    obtain ⟨⟨bx, by_⟩, hcoords⟩ := Option.isSome_iff_exists.1 hstart
    obtain ⟨rfl, _, _⟩ := ctaCoords?_eq_some_iff.1 hcoords
    simp only [Agent.cta?, Option.some.injEq] at hcta
    subst hcta; rfl
  groups _ _ _ _ _ _ h := by cases h
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have inv := tritonGemmInv_run w R cfg s run
    obtain ⟨ix, hix, hgetX⟩ := List.getElem_of_mem hx
    obtain ⟨iy, hiy, hgetY⟩ := List.getElem_of_mem hy
    obtain ⟨bx₁, by₁, _, _, rfl, _⟩ := inv.histOk ix x (by rw [List.getElem?_eq_getElem hix, hgetX])
    obtain ⟨bx₂, by₂, _, _, rfl, _⟩ := inv.histOk iy y (by rw [List.getElem?_eq_getElem hiy, hgetY])
    simp only [Occurrence.program?, Option.some.injEq] at hpx hpy
    simp only [Occurrence.owner, hpx, hpy]
    exact Or.inl (by cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?])
  uniqueThreadPath s sched f run x hx _ _ c g t hown _ _ _ _ _ := by
    have inv := tritonGemmInv_run w R cfg s run
    obtain ⟨ix, hix, hgetX⟩ := List.getElem_of_mem hx
    obtain ⟨bx₁, by₁, _, _, rfl, _⟩ := inv.histOk ix x (by rw [List.getElem?_eq_getElem hix, hgetX])
    simp [Occurrence.owner] at hown
  rosters s sched f run pre x post htr := by
    have inv := tritonGemmInv_run w R cfg s run
    have htrEmpty : f.trace = [] := by
      unfold Machine.trace
      rw [List.filterMap_eq_nil_iff]
      intro occ hocc
      obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hocc
      obtain ⟨_, _, _, _, rfl, _⟩ := inv.histOk k occ (by rw [List.getElem?_eq_getElem hk, hget])
      rfl
    rw [htrEmpty] at htr
    cases pre <;> simp at htr

theorem tritonGemmLaunch_drf {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) : DRF (tritonGemmLaunch w R cfg) init := by
  intro sched final run
  have inv := tritonGemmInv_run w R cfg init run
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, _, _⟩
  obtain ⟨bx₁, by₁, hbx₁, _, rfl, _⟩ := inv.histOk i x hi
  obtain ⟨bx₂, by₂, hbx₂, _, rfl, _⟩ := inv.histOk j y hj
  have hne : (bx₁, by₁) ≠ (bx₂, by₂) := by
    intro heq; obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
    have := inv.histUnique i j bx₁ by₁ hi hj; omega
  rcases hwr with hw₁ | hw₂
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hax hw₁
    cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    · exact Set.disjoint_left.1 (tritonGemmCtaSegment_disjoint cfg hbx₁ hbx₂ hne) hax (Or.inl hay)
    · exact Set.disjoint_left.1 (tritonGemmCtaSegment_disjoint cfg hbx₁ hbx₂ hne) hax (Or.inr hay)
  · cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hw₂
    cases k <;> cases m <;> simp [Occurrence.access] at hax
    · exact Set.disjoint_left.1 (tritonGemmCtaSegment_disjoint cfg hbx₂ hbx₁ (Ne.symm hne)) hay (Or.inl hax)
    · exact Set.disjoint_left.1 (tritonGemmCtaSegment_disjoint cfg hbx₂ hbx₁ (Ne.symm hne)) hay (Or.inr hax)

private theorem triton_cta_step_exists {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {c : Config Unit}
    (inv : TritonGemmInv R cfg init c) {bx by_ : Nat}
    (hbx : bx < cfg.gridN) (hby : by_ < cfg.gridM)
    (hpc : c.pc (.cta (GemmConfig.ctaOf bx by_)) = some (.ready ())) :
    ∃ next, step (tritonGemmLaunch w R cfg) c (.agent (.cta (GemmConfig.ctaOf bx by_))) next ∧
      next.pc = Function.update c.pc (.cta (GemmConfig.ctaOf bx by_)) none := by
  obtain ⟨σ', hrunSeg, _⟩ := tritonGemmCtaSegment_run_exact R cfg bx by_ c.mem
  have htrEmpty : c.trace = [] := by
    unfold Machine.trace
    rw [List.filterMap_eq_nil_iff]
    intro occ hocc
    obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hocc
    obtain ⟨_, _, _, _, rfl, _⟩ := inv.histOk k occ (by rw [List.getElem?_eq_getElem hk, hget])
    rfl
  refine ⟨_, step.segment (a := .cta (GemmConfig.ctaOf bx by_)) (pc := ())
      (seg := tritonGemmCtaSegment R cfg bx by_) (mem := σ')
      hpc (by simp [tritonGemmLaunch, ctaCoords?_ctaOf hbx hby]) rfl
      (fun p hp => ?_) hrunSeg, rfl⟩
  refine ⟨?_, ?_⟩
  · simp only [AccessibleAt, Accessible]
    rcases hp with ⟨_, _, hA | hB⟩ | hC
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hA
      rw [hsp]; exact ⟨trivial, Or.inl rfl⟩
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hB
      rw [hsp]; exact ⟨trivial, Or.inl rfl⟩
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hC
      rw [hsp]; exact ⟨trivial, Or.inl rfl⟩
  · simp [InFlight, htrEmpty, Transfer.pending]

theorem tritonGemmLaunch_safe {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) : Safe (tritonGemmLaunch w R cfg) init := by
  refine ⟨tritonGemmLaunch_soundLaunch w R cfg, tritonGemmLaunch_drf w R cfg init, ?_⟩
  intro sched final run
  have inv := tritonGemmInv_run w R cfg init run
  rintro (⟨a, cursor, hpc, hnoStep, _⟩ | ⟨o, ho, _⟩)
  · obtain ⟨rfl, hsome⟩ := inv.pcReady a cursor hpc
    obtain ⟨⟨bx, by_⟩, hcoords⟩ := Option.isSome_iff_exists.1 hsome
    obtain ⟨rfl, hbx, hby⟩ := ctaCoords?_eq_some_iff.1 hcoords
    obtain ⟨next, hst, _⟩ := triton_cta_step_exists w R cfg init inv hbx hby hpc
    exact hnoStep ⟨next, hst⟩
  · rw [inv.pendingEmpty] at ho; cases ho

private theorem triton_drain_coords {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) :
    ∀ (coords : List (Nat × Nat)) (c : Config Unit),
      TritonGemmInv R cfg init c →
      (∀ xy ∈ coords, xy.1 < cfg.gridN ∧ xy.2 < cfg.gridM) →
      ∃ rest g, Run (tritonGemmLaunch w R cfg) c rest g ∧
        TritonGemmInv R cfg init g ∧
        (∀ a, c.pc a = none → g.pc a = none) ∧
        (∀ xy ∈ coords, g.pc (.cta (GemmConfig.ctaOf xy.1 xy.2)) = none) := by
  intro coords
  induction coords with
  | nil =>
    intro c inv _
    exact ⟨[], c, .nil _, inv, fun _ h => h, fun _ h => by cases h⟩
  | cons xy rest ih =>
    intro c inv hbounds
    obtain ⟨hbx, hby⟩ := hbounds xy (List.mem_cons_self ..)
    have hrest_bounds : ∀ z ∈ rest, z.1 < cfg.gridN ∧ z.2 < cfg.gridM :=
      fun z hz => hbounds z (List.mem_cons_of_mem xy hz)
    cases hpc : c.pc (.cta (GemmConfig.ctaOf xy.1 xy.2)) with
    | none =>
      obtain ⟨cs, g, hrun, invG, hkeep, hdone⟩ := ih c inv hrest_bounds
      refine ⟨cs, g, hrun, invG, hkeep, fun z hz => ?_⟩
      rcases List.mem_cons.1 hz with rfl | hz'
      · exact hkeep _ hpc
      · exact hdone z hz'
    | some cur =>
      obtain ⟨rfl, _⟩ := inv.pcReady _ cur hpc
      obtain ⟨next, hst, hpcNext⟩ := triton_cta_step_exists w R cfg init inv hbx hby hpc
      have invNext := tritonGemmInv_step w R cfg init inv hst
      obtain ⟨cs, g, hrun, invG, hkeep, hdone⟩ := ih next invNext hrest_bounds
      refine ⟨.agent (.cta (GemmConfig.ctaOf xy.1 xy.2)) :: cs, g, .cons hst hrun, invG, ?_, ?_⟩
      · intro a ha
        apply hkeep a
        rw [hpcNext]
        by_cases hEq : a = .cta (GemmConfig.ctaOf xy.1 xy.2)
        · subst hEq; simp
        · simp [Function.update_of_ne hEq, ha]
      · intro z hz
        rcases List.mem_cons.1 hz with rfl | hz'
        · apply hkeep; rw [hpcNext]; simp
        · exact hdone z hz'

theorem tritonGemmLaunch_canCompleteFromEveryPrefix {sh : GemmShape} (w : CellWrites)
    (R : RoundingModel) (cfg : GemmConfig sh) (init : DistState) :
    CanCompleteFromEveryPrefix (tritonGemmLaunch w R cfg) init := by
  intro sched f run
  have inv := tritonGemmInv_run w R cfg init run
  let allCoords : List (Nat × Nat) :=
    (List.range cfg.gridN).flatMap fun bx => (List.range cfg.gridM).map (bx, ·)
  have hbounds : ∀ xy ∈ allCoords, xy.1 < cfg.gridN ∧ xy.2 < cfg.gridM := by
    intro xy hxy
    simp only [allCoords, List.mem_flatMap, List.mem_map, List.mem_range] at hxy
    obtain ⟨bx, hbx, by_, hby, rfl⟩ := hxy
    exact ⟨hbx, hby⟩
  obtain ⟨rest, g, hrun, invG, _, hdone⟩ := triton_drain_coords w R cfg init allCoords f inv hbounds
  refine ⟨rest, g, hrun, ?_, fun _ ho => by rw [invG.pendingEmpty] at ho; cases ho⟩
  intro a
  cases hpc : g.pc a with
  | none => rfl
  | some cur =>
    obtain ⟨_, hsome⟩ := invG.pcReady a cur hpc
    obtain ⟨⟨bx, by_⟩, hcoords⟩ := Option.isSome_iff_exists.1 hsome
    obtain ⟨rfl, hbx, hby⟩ := ctaCoords?_eq_some_iff.1 hcoords
    have hmem : (bx, by_) ∈ allCoords := by
      simp only [allCoords, List.mem_flatMap, List.mem_map, List.mem_range]
      exact ⟨bx, hbx, by_, hby, rfl⟩
    rw [hdone (bx, by_) hmem] at hpc; cases hpc

theorem tritonGemmLaunch_completes {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) : Completes (tritonGemmLaunch w R cfg) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    tritonGemmLaunch_canCompleteFromEveryPrefix w R cfg init [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, tritonGemmLaunch_drf w R cfg init sched final hrun⟩

/-- Every complete execution of `tritonGemmLaunch w .triv cfg` agrees identically with
`expectedGlobalCell .triv sh init` on EVERY `.global 0` cell (exact `gemmSpecCell .triv`
on all `M × N` cells of `C` and full frame preservation outside `matCSet sh`). -/
theorem tritonGemmLaunch_complete_global_triv {sh : GemmShape} (w : CellWrites)
    (cfg : GemmConfig sh) (init : DistState) {sched : Schedule} {final : Config Unit}
    (run : Run (tritonGemmLaunch w .triv cfg) ((tritonGemmLaunch w .triv cfg).initial init) sched final)
    (comp : Complete final) :
    (∀ r : Fin sh.M, ∀ c : Fin sh.N,
      final.mem.cell (addrC sh r.val c.val) = gemmSpecCell .triv sh init r.val c.val) ∧
    (∀ p : Addr, p.space = .global 0 → p ∉ matCSet sh → final.mem.cell p = init.cell p) ∧
    (∀ p : Addr, p.space = .global 0 →
      final.mem.cell p = expectedGlobalCell .triv sh init p) := by
  have inv := tritonGemmInv_run w .triv cfg init run
  have hC : ∀ r : Fin sh.M, ∀ c : Fin sh.N,
      final.mem.cell (addrC sh r.val c.val) = gemmSpecCell .triv sh init r.val c.val := by
    intro r c
    let by_ := r.val / cfg.blockM
    let m := r.val % cfg.blockM
    let bx := c.val / cfg.blockN
    let n := c.val % cfg.blockN
    have hby : by_ < cfg.gridM := by
      have hr : r.val < cfg.gridM * cfg.blockM := by rw [cfg.gridM_mul_blockM]; exact r.isLt
      exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hbx : bx < cfg.gridN := by
      have hc : c.val < cfg.gridN * cfg.blockN := by rw [cfg.gridN_mul_blockN]; exact c.isLt
      exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hm : m < cfg.blockM := Nat.mod_lt r.val cfg.hBM_pos
    have hn : n < cfg.blockN := Nat.mod_lt c.val cfg.hBN_pos
    have hr_eq : by_ * cfg.blockM + m = r.val := by
      have := Nat.div_add_mod r.val cfg.blockM; rw [Nat.mul_comm] at this; exact this
    have hc_eq : bx * cfg.blockN + n = c.val := by
      have := Nat.div_add_mod c.val cfg.blockN; rw [Nat.mul_comm] at this; exact this
    have htd := inv.tileDone bx by_ hbx hby (comp.1 (.cta (GemmConfig.ctaOf bx by_))) m hm n hn
    rw [hr_eq, hc_eq] at htd
    rw [htd, tiledDotReal_triv_eq_gemmSpecReal cfg init r.val c.val]
    rfl
  refine ⟨hC, inv.globalFrame, fun p hsp => ?_⟩
  by_cases hmem : p ∈ matCSet sh
  · obtain ⟨r, hr, c, hc, rfl⟩ := hmem
    rw [hC ⟨r, hr⟩ ⟨c, hc⟩, expectedGlobalCell_at_C .triv sh init hr hc]
  · rw [inv.globalFrame p hsp hmem, expectedGlobalCell_outside_C .triv sh init hsp hmem]

theorem tritonGemmLaunch_completeOutput_iff_triv {sh : GemmShape} (w : CellWrites)
    (cfg : GemmConfig sh) (init : DistState) {O : Type} (obs : (Addr → MemCell) → O)
    (hobs : GlobalObserver obs) (out : O) :
    CompleteOutput (tritonGemmLaunch w .triv cfg) init obs out ↔
      out = obs (expectedGlobalCell .triv sh init) := by
  constructor
  · rintro ⟨sched, final, hrun, hcomp, rfl⟩
    exact hobs final.mem.cell (expectedGlobalCell .triv sh init)
      (tritonGemmLaunch_complete_global_triv w cfg init hrun hcomp).2.2
  · rintro rfl
    obtain ⟨sched, final, hrun, hcomp, _⟩ := tritonGemmLaunch_completes w .triv cfg init
    exact ⟨sched, final, hrun, hcomp,
      hobs final.mem.cell (expectedGlobalCell .triv sh init)
        (tritonGemmLaunch_complete_global_triv w cfg init hrun hcomp).2.2⟩

/-- Ordered list of all `M * N` global output addresses of `C[M, N]` for `DistCrossFrontendEquiv`. -/
def allCAddrs (sh : GemmShape) : List Addr :=
  (List.range sh.M).flatMap fun r => (List.range sh.N).map fun c => addrC sh r c

theorem allCAddrs_space (sh : GemmShape) {p : Addr} (hp : p ∈ allCAddrs sh) :
    p.space = .global 0 := by
  simp only [allCAddrs, List.mem_flatMap, List.mem_map, List.mem_range] at hp
  obtain ⟨r, _, c, _, rfl⟩ := hp
  rfl

/-- Multi-CTA Triton GEMM `DistFrontendSemantics` for arbitrary tiling `cfgT : GemmConfig sh`.
Source semantics lowers `ComputeKernel` via `ComputeKernel.toAlgorithm?` and executes the
`(gridN × gridM)` multi-CTA launch on `DistState`. -/
def tritonGemmDistFrontend {sh : GemmShape} (w : CellWrites) (cfgT : GemmConfig sh) :
    DistFrontendSemantics ComputeKernel where
  outputs _ := allCAddrs sh
  complete p s mem :=
    match p.toAlgorithm?.toOption with
    | none => False
    | some k =>
      let seg : Nat → Nat → Segment := fun bx by_ =>
        { agent := .cta (GemmConfig.ctaOf bx by_)
          run σ := (execR .triv k (tritonGemmBlockState bx by_ σ)).map fun f =>
            { σ with cell := fun a =>
                if a.space = .global 0 then f.mem a.region a.offset else σ.cell a }
          reads _ := tileGlobalReads cfgT bx by_
          writes _ := (cfgT.tileConfig bx by_).tileC.cells }
      let l : Launch Unit :=
        { program a := ⟨fun _ => match ctaCoords? cfgT.gridN cfgT.gridM a with
              | some (bx, by_) => seg bx by_
              | none => noopSegment a, fun _ _ => .finish⟩
          start a := (ctaCoords? cfgT.gridN cfgT.gridM a).map fun _ => ()
          symm _ := Bool.false
          reach := .global
          gridRank _ := 2
          abstractInitial _ := 0
          roster _ := none
          cells := w }
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- `DistSegmentProjection` projecting any Triton `ComputeKernel` via `toAlgorithm?` onto
its multi-CTA `Launch Unit` on the shared `DistState` base. -/
def tritonGemmDistProjection {sh : GemmShape} (w : CellWrites) (cfgT : GemmConfig sh) :
    DistSegmentProjection (P := Unit) (tritonGemmDistFrontend w cfgT) where
  lower p := p.toAlgorithm?.toOption.map fun k =>
    let seg : Nat → Nat → Segment := fun bx by_ =>
      { agent := .cta (GemmConfig.ctaOf bx by_)
        run σ := (execR .triv k (tritonGemmBlockState bx by_ σ)).map fun f =>
          { σ with cell := fun a =>
              if a.space = .global 0 then f.mem a.region a.offset else σ.cell a }
        reads _ := tileGlobalReads cfgT bx by_
        writes _ := (cfgT.tileConfig bx by_).tileC.cells }
    { program a := ⟨fun _ => match ctaCoords? cfgT.gridN cfgT.gridM a with
            | some (bx, by_) => seg bx by_
            | none => noopSegment a, fun _ _ => .finish⟩
      start a := (ctaCoords? cfgT.gridN cfgT.gridM a).map fun _ => ()
      symm _ := Bool.false
      reach := .global
      gridRank _ := 2
      abstractInitial _ := 0
      roster _ := none
      cells := w }
  adequate p l hl s mem := by
    cases hk : p.toAlgorithm?.toOption with
    | none => simp [hk] at hl
    | some k =>
      simp only [hk, Option.map_some, Option.some.injEq] at hl
      subst hl
      simp [tritonGemmDistFrontend, hk]

theorem tritonGemmDistProjection_gemm {sh : GemmShape} (w : CellWrites) (cfgT : GemmConfig sh) :
    (tritonGemmDistProjection w cfgT).lower
      (tritonGemmKernel sh.N sh.K cfgT.blockM cfgT.blockN cfgT.blockK cfgT.numKTiles) =
      some (tritonGemmLaunch w .triv cfgT) := by
  unfold tritonGemmDistProjection
  dsimp only
  rw [tritonGemmKernel_projects]
  rfl

/-- Multi-CTA TileLang GEMM `DistFrontendSemantics` for arbitrary tiling `cfgL : GemmConfig sh`
and arbitrary `cfgL.numStages`. Source semantics runs the A5 multi-CTA `gemmLaunch`. -/
def tilelangGemmDistFrontend {sh : GemmShape} (w : CellWrites) (cfgL : GemmConfig sh) :
    DistFrontendSemantics (Except String Program) where
  outputs _ := allCAddrs sh
  complete p s mem :=
    open Classical in
    if p = tilelangGemmAt sh.M sh.N sh.K cfgL.blockM cfgL.blockN cfgL.blockK then
      let l := gemmLaunch w .triv cfgL
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem
    else False

/-- `DistSegmentProjection` projecting the admitted TileLang GEMM `Program` onto its A5
multi-CTA `gemmLaunch w .triv cfgL` on the shared `DistState` base. -/
def tilelangGemmDistProjection {sh : GemmShape} (w : CellWrites) (cfgL : GemmConfig sh) :
    DistSegmentProjection (P := Unit) (tilelangGemmDistFrontend w cfgL) where
  lower p :=
    open Classical in
    if p = tilelangGemmAt sh.M sh.N sh.K cfgL.blockM cfgL.blockN cfgL.blockK then
      some (gemmLaunch w .triv cfgL)
    else none
  adequate p l hl s mem := by
    by_cases hp : p = tilelangGemmAt sh.M sh.N sh.K cfgL.blockM cfgL.blockN cfgL.blockK
    · simp only [hp, ↓reduceIte, Option.some.injEq] at hl
      subst hl
      simp [tilelangGemmDistFrontend, hp]
    · simp [hp] at hl

/-- **V2.2 Headline Theorem (GEMM, Shared Multi-CTA `Launch` Base, Arbitrary Cross-Tiling):**
For EVERY problem shape `sh : GemmShape`, ANY TWO independent admitted tile configurations
`cfgT cfgL : GemmConfig sh` (Triton tile `(BM₁, BN₁, BK₁)` vs TileLang tile `(BM₂, BN₂, BK₂)`
and arbitrary `cfgL.numStages`), EVERY `CellWrites w`, and EVERY `init : DistState`:
1. Both frontends pass admission/projection onto the shared `Dist.Launch` base.
2. Both multi-CTA launches are `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`,
   and `Completes`.
3. **V2.2 `DistCrossFrontendEquiv`** holds on all `M * N` output cells of `C` (`allCAddrs sh`).
4. **V1 `DistEquiv`** holds on `observeC sh` and on **every `GlobalObserver`**.
5. Across **every** pair of complete schedules of Triton and TileLang, every `C[r, c]` agrees
   cell-for-cell with `gemmSpecCell .triv sh init r c`, and every global cell outside
   `matCSet sh` is preserved verbatim. -/
theorem gemm_distCrossFrontend_equiv {sh : GemmShape} (w : CellWrites)
    (cfgT cfgL : GemmConfig sh) (init : DistState) :
    let LT := tritonGemmLaunch w .triv cfgT
    let LL := gemmLaunch w .triv cfgL
    -- (1) Source admission & projection on both frontends
    (tilelangGemmTemplate.accepted = Bool.true ∧
      tilelangGemmTemplate.fastMath = some Bool.false ∧
      (tritonGemmKernel sh.N sh.K cfgT.blockM cfgT.blockN cfgT.blockK cfgT.numKTiles).toAlgorithm? =
        .ok (tritonGemmAlg sh.N sh.K cfgT.blockM cfgT.blockN cfgT.blockK cfgT.numKTiles)) ∧
    -- (2) Safety, DRF, and completion for both launches
    (SoundLaunch LT ∧ DRF LT init ∧ Safe LT init ∧
      CanCompleteFromEveryPrefix LT init ∧ Completes LT init) ∧
    (SoundLaunch LL ∧ DRF LL init ∧ Safe LL init ∧
      CanCompleteFromEveryPrefix LL init ∧ Completes LL init) ∧
    -- (3) V2.2 DistCrossFrontendEquiv on all M * N output cells of C
    DistCrossFrontendEquiv (tritonGemmDistProjection w cfgT) (tilelangGemmDistProjection w cfgL)
      (tritonGemmKernel sh.N sh.K cfgT.blockM cfgT.blockN cfgT.blockK cfgT.numKTiles)
      (tilelangGemmAt sh.M sh.N sh.K cfgL.blockM cfgL.blockN cfgL.blockK) init ∧
    -- (4) V1 DistEquiv on observeC and every GlobalObserver
    DistEquiv LT LL init (observeC sh) ∧
    (∀ {O : Type} (obs : (Addr → MemCell) → O), GlobalObserver obs → DistEquiv LT LL init obs) ∧
    -- (5) All-schedules cell-by-cell output and global frame agreement
    (∀ schedT fT schedL fL,
      Run LT (LT.initial init) schedT fT → Complete fT →
      Run LL (LL.initial init) schedL fL → Complete fL →
      (∀ (r : Fin sh.M) (c : Fin sh.N),
        fT.mem.cell (addrC sh r.val c.val) = fL.mem.cell (addrC sh r.val c.val) ∧
        fT.mem.cell (addrC sh r.val c.val) = gemmSpecCell .triv sh init r.val c.val) ∧
      (∀ p : Addr, p.space = .global 0 → p ∉ matCSet sh →
        fT.mem.cell p = init.cell p ∧ fL.mem.cell p = init.cell p)) := by
  intro LT LL
  have hDistAny : ∀ {O : Type} (obs : (Addr → MemCell) → O), GlobalObserver obs →
      DistEquiv LT LL init obs := fun obs hobs out => by
    rw [tritonGemmLaunch_completeOutput_iff_triv w cfgT init obs hobs out,
        gemmLaunch_completeOutput_iff w .triv cfgL init obs hobs out]
  have hAllCObs : GlobalObserver
      (fun (mem : Addr → MemCell) (i : Fin (allCAddrs sh).length) => mem ((allCAddrs sh).get i)) := by
    intro c₁ c₂ h
    funext i
    exact h _ (allCAddrs_space sh (List.get_mem _ i))
  obtain ⟨schedT, fT, hrunT, hcompT, _⟩ := tritonGemmLaunch_completes w .triv cfgT init
  obtain ⟨schedL, fL, hrunL, hcompL, _⟩ := gemmLaunch_completes w .triv cfgL init
  have hLowT := tritonGemmDistProjection_gemm w cfgT
  have hLowL : (tilelangGemmDistProjection w cfgL).lower
      (tilelangGemmAt sh.M sh.N sh.K cfgL.blockM cfgL.blockN cfgL.blockK) = some LL := by
    simp [tilelangGemmDistProjection, LL]
  have hCompT_src : (tritonGemmDistFrontend w cfgT).complete
      (tritonGemmKernel sh.N sh.K cfgT.blockM cfgT.blockN cfgT.blockK cfgT.numKTiles)
      init fT.mem.cell :=
    ((tritonGemmDistProjection w cfgT).adequate _ _ hLowT init fT.mem.cell).mp
      ⟨schedT, fT, hrunT, hcompT, rfl⟩
  have hCompL_src : (tilelangGemmDistFrontend w cfgL).complete
      (tilelangGemmAt sh.M sh.N sh.K cfgL.blockM cfgL.blockN cfgL.blockK)
      init fL.mem.cell :=
    ((tilelangGemmDistProjection w cfgL).adequate _ _ hLowL init fL.mem.cell).mp
      ⟨schedL, fL, hrunL, hcompL, rfl⟩
  refine ⟨⟨tilelangGemmTemplate_accepted, tilelangGemmTemplate_fastMath_false,
      tritonGemmKernel_projects ..⟩,
    ⟨tritonGemmLaunch_soundLaunch w .triv cfgT, tritonGemmLaunch_drf w .triv cfgT init,
     tritonGemmLaunch_safe w .triv cfgT init,
     tritonGemmLaunch_canCompleteFromEveryPrefix w .triv cfgT init,
     tritonGemmLaunch_completes w .triv cfgT init⟩,
    ⟨gemmLaunch_soundLaunch w .triv cfgL, gemmLaunch_drf w .triv cfgL init,
     gemmLaunch_safe w .triv cfgL init,
     gemmLaunch_canCompleteFromEveryPrefix w .triv cfgL init,
     gemmLaunch_completes w .triv cfgL init⟩,
    ⟨LT, LL, hLowT, hLowL, rfl, ⟨fT.mem.cell, hCompT_src⟩, ⟨fL.mem.cell, hCompL_src⟩,
      hDistAny _ hAllCObs⟩,
    hDistAny (observeC sh) (observeC_globalObserver sh),
    hDistAny,
    fun sT f1 sL f2 r1 c1 r2 c2 => ?_⟩
  have hg1 := tritonGemmLaunch_complete_global_triv w cfgT init r1 c1
  have hg2 := gemmLaunch_complete_global w .triv cfgL init r2 c2
  refine ⟨fun r c => ⟨(hg1.1 r c).trans (hg2.1 r c).symm, hg1.1 r c⟩,
    fun p hsp hout => ⟨hg1.2.1 p hsp hout, hg2.2.1 p hsp hout⟩⟩

/-! ## Section 5: GEMM Negative Controls (Wrong Transpose & Dropped K-Tile) -/

/-- Concrete 2×2×2 shape for the asymmetric wrong-transpose negative control. -/
def negGemmShape2 : GemmShape where
  M := 2
  N := 2
  K := 2
  hM := by decide
  hN := by decide
  hK := by decide

/-- Concrete 2×2×2 single-tile configuration (`blockM = blockN = blockK = 2`). -/
def negGemmCfg2 : GemmConfig negGemmShape2 where
  blockM := 2
  blockN := 2
  blockK := 2
  numStages := 1
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := dvd_refl 2
  hBN_div := dvd_refl 2
  hBK_div := dvd_refl 2

/-- Concrete asymmetric 2×2×2 `BlockState`:
`A = [[1, 2], [3, 4]]`, `B = [[1, 0], [5, 1]]`, `C = 0`.
Then `(A @ B)[0, 0] = 1*1 + 2*5 = 11`, whereas `(A @ Bᵀ)[0, 0] = 1*1 + 2*0 = 1`. -/
def negGemmWrongTransState : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = ⟨"A"⟩ then
        match o with
        | 0 => ⟨.fp16, some 1⟩ | 1 => ⟨.fp16, some 2⟩
        | 2 => ⟨.fp16, some 3⟩ | 3 => ⟨.fp16, some 4⟩
        | _ => ⟨.fp16, some 0⟩
      else if r = ⟨"B"⟩ then
        match o with
        | 0 => ⟨.fp16, some 1⟩ | 1 => ⟨.fp16, some 0⟩
        | 2 => ⟨.fp16, some 5⟩ | 3 => ⟨.fp16, some 1⟩
        | _ => ⟨.fp16, some 0⟩
      else ⟨.fp16, some 0⟩ }

/-- **Negative Control 1A (Wrong Transpose):**
Loading `B` transposed (`tritonGemmWrongTransKernel`) breaks frozen V2.1 `CrossFrontendEquiv`
against TileLang GEMM on `negGemmWrongTransState` (`1 ≠ 11` at `C[0, 0]`). -/
theorem neg_gemm_wrong_transpose_not_crossFrontend :
    ¬ CrossFrontendEquiv tritonProjection (tilelangGemmSingleProjection negGemmCfg2)
        (tritonGemmWrongTransKernel 2 2 2 2 2 1)
        (tilelangGemmAt 2 2 2 2 2 2)
        .triv negGemmWrongTransState := by
  rintro ⟨kT, kL, hT, hL, -, -, -, -, hgrid⟩
  have hT_eq : tritonProjection.lower (tritonGemmWrongTransKernel 2 2 2 2 2 1) =
      some (tritonGemmWrongTransAlg 2 2 2 2 2 1) := by
    change (tritonGemmWrongTransKernel 2 2 2 2 2 1).toAlgorithm?.toOption = _
    rw [tritonGemmWrongTransKernel_projects]; rfl
  have hL_eq : (tilelangGemmSingleProjection negGemmCfg2).lower (tilelangGemmAt 2 2 2 2 2 2) =
      some (tilelangStagedGemmAlg 2 2 2 2 2 1) := by
    simp [tilelangGemmSingleProjection, negGemmCfg2, negGemmShape2, GemmConfig.numKTiles]
  rw [hT_eq] at hT; cases hT
  rw [hL_eq] at hL; cases hL
  obtain ⟨fT, hfT, hfT_mem, _⟩ := tritonGemmWrongTransAlg_execR .triv (by decide : 2 ≤ 2)
    (K := 2) (BM := 2) (BK := 2) (numKTiles := 1) negGemmWrongTransState
  obtain ⟨fL, hfL, hfL_mem, _⟩ := tilelangStagedGemmAlg_execR .triv (by decide : 2 ≤ 2)
    (K := 2) (BM := 2) (BK := 2) (numKTiles := 1) negGemmWrongTransState
  have hout := (hgrid (fun i n => fT.mem ((tritonFrontend.outputs _).get i) n)).mp
    ((ambientOutput .triv _ _ _).mpr ⟨fT, hfT, rfl⟩)
  obtain ⟨fL', hfL', hobs⟩ := (ambientOutput .triv _ _ _).mp hout
  rw [hfL] at hfL'; cases hfL'
  have hcell := congrArg (fun g => (g ⟨0, by decide⟩ 0).readAs .fp16) hobs
  have hpid0 : negGemmWrongTransState.pids 0 = 0 := rfl
  have hpid1 : negGemmWrongTransState.pids 1 = 0 := rfl
  have hT0 : fT.mem ⟨"C"⟩ 0 = MemCell.of .fp16 (some 1) := by
    rw [hfT_mem, hpid0, hpid1]
    have h := wrTileFp16_at (bx := 0) (by_ := 0) (by decide : 2 ≤ 2) negGemmWrongTransState.mem ⟨"C"⟩
      (fun mi ni => RoundingModel.triv.round .fp16
        (tiledDotWrongTransReal 2 2 negGemmWrongTransState.mem 1 (0 * 2 + mi.val) (0 * 2 + ni.val)))
      (⟨0, by decide⟩ : Fin 2) (⟨0, by decide⟩ : Fin 2)
    simp only [Nat.zero_mul, Nat.zero_add] at h ⊢
    rw [h]
    simp only [RoundingModel.triv_round, id, FloatDType.ofReal, FloatDType.ofWithBot]
    congr 2
    simp [tiledDotWrongTransReal, Fin.sum_univ_two, tritonRdFp16, readFloat,
      negGemmWrongTransState, MemCell.readAs, FloatDType.toWithBot]
  have hL0 : fL.mem ⟨"C"⟩ 0 = MemCell.of .fp16 (some 11) := by
    rw [hfL_mem, hpid0, hpid1]
    have h := wrTileFp16_at (bx := 0) (by_ := 0) (by decide : 2 ≤ 2) negGemmWrongTransState.mem ⟨"C"⟩
      (fun mi ni => RoundingModel.triv.round .fp16
        (tiledDotReal .triv Bool.true 2 2 2 negGemmWrongTransState.mem 1 (0 * 2 + mi.val) (0 * 2 + ni.val)))
      (⟨0, by decide⟩ : Fin 2) (⟨0, by decide⟩ : Fin 2)
    simp only [Nat.zero_mul, Nat.zero_add] at h ⊢
    rw [h]
    simp only [RoundingModel.triv_round, id, FloatDType.ofReal, FloatDType.ofWithBot]
    congr 2
    simp [tiledDotReal, Fin.sum_univ_two, tritonRdFp16, readFloat,
      negGemmWrongTransState, MemCell.readAs, FloatDType.toWithBot]
    norm_num
  have hget : (tritonFrontend.outputs (tritonGemmWrongTransKernel 2 2 2 2 2 1)).get ⟨0, by decide⟩ =
      ⟨"C"⟩ := rfl
  dsimp only at hcell
  rw [hget, hT0, hL0] at hcell
  simp only [MemCell.readAs, MemCell.of, ↓reduceDIte] at hcell
  have h11 : (11 : ℝ) = 1 := Option.some.inj (Option.some.inj hcell)
  norm_num at h11

/-- Concrete 2×2×4 shape (`BK = 2`, 2 K-tiles) for the dropped-K-tile negative control. -/
def negGemmShape2x2x4 : GemmShape where
  M := 2
  N := 2
  K := 4
  hM := by decide
  hN := by decide
  hK := by decide

def negGemmCfg2x2x4 : GemmConfig negGemmShape2x2x4 where
  blockM := 2
  blockN := 2
  blockK := 2
  numStages := 1
  hBM_pos := by decide
  hBN_pos := by decide
  hBK_pos := by decide
  hBM_div := dvd_refl 2
  hBN_div := dvd_refl 2
  hBK_div := ⟨2, rfl⟩

/-- All-ones 2×2×4 `BlockState`: full 2-K-tile GEMM writes `4`, dropped-K-tile writes `2`. -/
def negGemmOnesState : BlockState :=
  { (default : BlockState) with
    mem := fun r _ =>
      if r = ⟨"A"⟩ ∨ r = ⟨"B"⟩ then ⟨.fp16, some 1⟩ else ⟨.fp16, some 0⟩ }

/-- **Negative Control 1B (Dropped K-Tile):**
Dropping the second K-tile (`tritonGemmDroppedKTileKernel`) breaks frozen V2.1
`CrossFrontendEquiv` against TileLang GEMM on `negGemmOnesState` (`2 ≠ 4` at `C[0, 0]`). -/
theorem neg_gemm_dropped_ktile_not_crossFrontend :
    ¬ CrossFrontendEquiv tritonProjection (tilelangGemmSingleProjection negGemmCfg2x2x4)
        (tritonGemmDroppedKTileKernel 2 4 2 2 2 2)
        (tilelangGemmAt 2 2 4 2 2 2)
        .triv negGemmOnesState := by
  rintro ⟨kT, kL, hT, hL, -, -, -, -, hgrid⟩
  have hT_eq : tritonProjection.lower (tritonGemmDroppedKTileKernel 2 4 2 2 2 2) =
      some (tritonGemmDroppedKTileAlg 2 4 2 2 2 2) := by
    change (tritonGemmDroppedKTileKernel 2 4 2 2 2 2).toAlgorithm?.toOption = _
    rw [tritonGemmDroppedKTileKernel_projects]; rfl
  have hL_eq : (tilelangGemmSingleProjection negGemmCfg2x2x4).lower (tilelangGemmAt 2 2 4 2 2 2) =
      some (tilelangStagedGemmAlg 2 4 2 2 2 2) := by
    simp [tilelangGemmSingleProjection, negGemmCfg2x2x4, negGemmShape2x2x4, GemmConfig.numKTiles]
  rw [hT_eq] at hT; cases hT
  rw [hL_eq] at hL; cases hL
  obtain ⟨fT, hfT, hfT_mem, _⟩ := tritonGemmDroppedKTileAlg_execR .triv (by decide : 2 ≤ 2)
    (K := 4) (BM := 2) (BK := 2) (numKTiles := 2) negGemmOnesState
  obtain ⟨fL, hfL, hfL_mem, _⟩ := tilelangStagedGemmAlg_execR .triv (by decide : 2 ≤ 2)
    (K := 4) (BM := 2) (BK := 2) (numKTiles := 2) negGemmOnesState
  have hout := (hgrid (fun i n => fT.mem ((tritonFrontend.outputs _).get i) n)).mp
    ((ambientOutput .triv _ _ _).mpr ⟨fT, hfT, rfl⟩)
  obtain ⟨fL', hfL', hobs⟩ := (ambientOutput .triv _ _ _).mp hout
  rw [hfL] at hfL'; cases hfL'
  have hcell := congrArg (fun g => (g ⟨0, by decide⟩ 0).readAs .fp16) hobs
  have hpid0 : negGemmOnesState.pids 0 = 0 := rfl
  have hpid1 : negGemmOnesState.pids 1 = 0 := rfl
  have hT0 : fT.mem ⟨"C"⟩ 0 = MemCell.of .fp16 (some 2) := by
    rw [hfT_mem, hpid0, hpid1]
    have h := wrTileFp16_at (bx := 0) (by_ := 0) (by decide : 2 ≤ 2) negGemmOnesState.mem ⟨"C"⟩
      (fun mi ni => RoundingModel.triv.round .fp16
        (tiledDotReal .triv Bool.false 2 4 2 negGemmOnesState.mem 1 (0 * 2 + mi.val) (0 * 2 + ni.val)))
      (⟨0, by decide⟩ : Fin 2) (⟨0, by decide⟩ : Fin 2)
    simp only [Nat.zero_mul, Nat.zero_add] at h ⊢
    rw [h]
    simp only [RoundingModel.triv_round, id, FloatDType.ofReal, FloatDType.ofWithBot]
    congr 2
    simp [tiledDotReal, tritonRdFp16, readFloat,
      negGemmOnesState, MemCell.readAs, FloatDType.toWithBot]
  have hL0 : fL.mem ⟨"C"⟩ 0 = MemCell.of .fp16 (some 4) := by
    rw [hfL_mem, hpid0, hpid1]
    have h := wrTileFp16_at (bx := 0) (by_ := 0) (by decide : 2 ≤ 2) negGemmOnesState.mem ⟨"C"⟩
      (fun mi ni => RoundingModel.triv.round .fp16
        (tiledDotReal .triv Bool.true 2 4 2 negGemmOnesState.mem 2 (0 * 2 + mi.val) (0 * 2 + ni.val)))
      (⟨0, by decide⟩ : Fin 2) (⟨0, by decide⟩ : Fin 2)
    simp only [Nat.zero_mul, Nat.zero_add] at h ⊢
    rw [h]
    simp only [RoundingModel.triv_round, id, FloatDType.ofReal, FloatDType.ofWithBot]
    congr 2
    simp [tiledDotReal, tritonRdFp16, readFloat,
      negGemmOnesState, MemCell.readAs, FloatDType.toWithBot]
    norm_num
  have hget : (tritonFrontend.outputs (tritonGemmDroppedKTileKernel 2 4 2 2 2 2)).get ⟨0, by decide⟩ =
      ⟨"C"⟩ := rfl
  dsimp only at hcell
  rw [hget, hT0, hL0] at hcell
  simp only [MemCell.readAs, MemCell.of, ↓reduceDIte] at hcell
  have h42 : (4 : ℝ) = 2 := Option.some.inj (Option.some.inj hcell)
  norm_num at h42

/-! ## Section 6: Axiom and trust-assumption audits -/

#axiomsClean tilelangGemmSingleProjection
#axiomsClean gemm_crossFrontend_equiv
#axiomsClean tritonGemmLaunch_soundLaunch
#axiomsClean tritonGemmLaunch_drf
#axiomsClean tritonGemmLaunch_safe
#axiomsClean tritonGemmLaunch_completes
#axiomsClean gemm_distCrossFrontend_equiv
#axiomsClean neg_gemm_wrong_transpose_not_crossFrontend
#axiomsClean neg_gemm_dropped_ktile_not_crossFrontend

/--
info: Trust assumptions used by gemm_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions gemm_crossFrontend_equiv

/--
info: Trust assumptions used by gemm_distCrossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions gemm_distCrossFrontend_equiv

/--
info: Trust assumptions used by neg_gemm_wrong_transpose_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_gemm_wrong_transpose_not_crossFrontend

/--
info: Trust assumptions used by neg_gemm_dropped_ktile_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_gemm_dropped_ktile_not_crossFrontend

end
end VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax
