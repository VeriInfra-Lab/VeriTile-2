import VeriTile.TileLang.Exec.Stmt
import bench.tilelang.fusedmoe.Contract
import bench.tilelang.fusedmoe.Kernels
import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.DSL.Expr
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Gemm
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.UseSwizzle
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic

/-! # AST-Driven TileLang Executor for Fused MoE (`#192`)

This module specializes the shared statement traversal and operator execution
for a factory with dynamic dimensions. The resulting AST executor (`execProgramCta`,
`execProgramGrid`, `execProgramGridSwizzled`) directly interprets quoted
`VeriTile.TileLang.Program` ASTs from `Kernels.lean` (and any mutated negative-control
`Program`) using the repository's signed A5 operator contracts, A3.4-f expression semantics,
and `#1551` `T.use_swizzle` block rasterization:

- `T.alloc_fragment` / `T.alloc_shared` allocate CTA-private `Expr.Region`s and record
  their backing shapes for `T.gemm`'s `Region.isFull` check.
- `T.use_swizzle` is decoded via `UseSwizzle.SwizzleConfig.ofCall?`, verified valid, and
  applied at the grid level via `UseSwizzle.swizzledBlocks`.
- `T.clear` executes via signed A5.5 `Ops.clearContract`.
- `T.copy` resolves point-origin (`buf[r0, c0]`) and 2D/3D slice (`buf[g, r0:r1, c0:c1]`)
  regions directly from the AST and executes via signed A5.2 `Ops.copyContract R`.
- `T.gemm` parses `A`, `B`, `C`, `transpose_A`, `transpose_B`, `clear_accum` directly from
  the AST and executes via signed A5.3 `Ops.gemmContract Ops.supportConservative`.
- `T.Pipelined` loops execute over the AST trip count (after checking `num_stages`).
- `T.Parallel` loops, `if` branches, and scalar/element assignments execute directly via
  A3.4-f `Expr.eval` and `Expr.step` (`Expr.Floats.real R`).

Because execution reads every statement, buffer name, index expression, transpose flag,
swizzle argument, and scaling expression directly from the quoted `Program`, mutating
`Kernels.lean` immediately changes execution and breaks the correctness proofs.

Honest boundaries:
- Real-number arithmetic with rounding abstracted via `RoundingModel R` (`RoundingModel.triv`
  for exact real proofs); no IEEE-754 rounding error bound or GPU execution is claimed.
- Specialized AST-to-contract executor for the single-launch TileLang subset (pipelined K-loop
  erased to serial loop order; whole-language concurrent `T.Pipelined`+`T.Parallel` operational
  semantics is not claimed).
- `T.use_swizzle` semantics uses unsigned `#1551` definitions (`swizzledBlocks`,
  `swizzleBlock`, `rasterization2DRow`, `rasterization2DColumn`, `SwizzleConfig.ofCall?`,
  `runGrid`) and theorems (`swizzledBlocks_perm`, `gridBlocks_nodup`, `mem_gridBlocks`,
  `runGrid_swizzled_eq_of_disjointFootprints`); merges after the `#1551` signature.
- Placement premise: `extractProgramSwizzle` inspects only the leading `TileOpCall` in
  `p.tileOps`; the single-call-before-`bx`/`by`-reads premise holds on all four quoted
  stages by inspection (`example_fusedmoe_tilelang.py` L55, L80, L153, L198). -/
namespace VeriTile.Bench.TileLang.FusedMoE.AstExec

open Lean BigOperators
open VeriTile.Dist VeriTile.Triton VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.TileLang.Expr VeriTile.TileLang.UseSwizzle
open VeriTile.Bench.TileLang.FusedMoE.Contract

noncomputable section
set_option maxHeartbeats 1200000

/-! ## 1. Floating Storage DTypes, Addresses, and Cell Helpers -/

/-- Supported floating-point storage dtypes for TileLang Fused MoE (`fp32` accumulation). -/
inductive MoEDType where
  | fp16
  | bf16
  | fp32
  deriving DecidableEq, Repr

def MoEDType.toTileDType : MoEDType → TileDType
  | .fp16 => .fp16
  | .bf16 => .bf16
  | .fp32 => .fp32

def MoEDType.toFloatDType : MoEDType → FloatDType
  | .fp16 => .fp16
  | .bf16 => .bf16
  | .fp32 => .fp32

def MoEDType.toValue : MoEDType → Value
  | .fp16 => .ident `T.float16
  | .bf16 => .ident `T.bfloat16
  | .fp32 => .ident `T.float32

/-- Global memory address for buffer `name` at flat offset `off` on rank 0. -/
def addr (name : Name) (off : Nat := 0) : Addr :=
  ⟨.global 0, ⟨name.toString⟩, off⟩

/-- CTA-private fragment address for buffer `name` at flat offset `off`. -/
def fragAddr (cta : Cta) (name : Name) (off : Nat := 0) : Addr :=
  ⟨.fragment cta, ⟨name.toString⟩, off⟩

/-- CTA-private shared address for buffer `name` at flat offset `off`. -/
def sharedAddr (cta : Cta) (name : Name) (off : Nat := 0) : Addr :=
  ⟨.shared cta, ⟨name.toString⟩, off⟩

/-- CTA identifier for block `b` on rank 0. -/
def blockCta (_g : GridDim) (b : BlockIdx) : Cta :=
  ⟨0, [b.bx, b.by_]⟩

/-- Typed floating-point `MemCell` for `d : MoEDType` holding finite real `v`. -/
def cellOf : MoEDType → ℝ → MemCell
  | .fp16, v => ⟨.fp16, some v⟩
  | .bf16, v => ⟨.bf16, some v⟩
  | .fp32, v => ⟨.fp32, some v⟩

/-- Typed signed `int32` `MemCell` holding `i`. -/
def intCellOf (i : Int) : MemCell :=
  MemCell.of .int i

theorem cellOf_realValue (d : MoEDType) (v : ℝ) :
    realValue (cellOf d v) = some v := by
  cases d <;> rfl

theorem cellOf_readFloat (d : MoEDType) (v : ℝ) :
    readFloat d.toFloatDType (cellOf d v) = some v := by
  cases d <;> rfl

theorem cellOf_readAs (d : MoEDType) (v : ℝ) :
    (cellOf d v).readAs d.toFloatDType.toTileDType = some (d.toFloatDType.ofWithBot (some v)) := by
  cases d <;> rfl

theorem moeDType_gemmDTypes (d : MoEDType) :
    gemmDTypes d.toTileDType d.toTileDType .fp32 = true := by
  cases d <;> rfl

theorem moeDType_copyDTypes_self (d : MoEDType) (r₁ r₂ : Expr.Region)
    (h1 : r₁.dtype = d.toTileDType) (h2 : r₂.dtype = d.toTileDType)
    (hi1 : r₁.int64 = false) (hi2 : r₂.int64 = false) :
    copyDTypes r₁ r₂ = true := by
  cases d <;> simp [copyDTypes, MoEDType.toTileDType, h1, h2, hi1, hi2]

theorem moeDType_copyDTypes_fp32_to (d : MoEDType) (r₁ r₂ : Expr.Region)
    (h1 : r₁.dtype = .fp32) (h2 : r₂.dtype = d.toTileDType)
    (hi1 : r₁.int64 = false) (hi2 : r₂.int64 = false) :
    copyDTypes r₁ r₂ = true := by
  cases d <;> simp [copyDTypes, castDType, MoEDType.toTileDType, h1, h2, hi1, hi2]

theorem copyCell_triv_shared (cta : Cta) (d : MoEDType) (v : ℝ) :
    copyCell .triv (.shared cta) d.toTileDType d.toTileDType (cellOf d v) = cellOf d v := by
  cases d <;>
    simp [copyCell, cellOf, MoEDType.toTileDType, floatDType?, readFloat, Expr.storeCell,
      MemCell.readAs, MemCell.of, FloatDType.ofReal, FloatDType.toWithBot, FloatDType.ofWithBot,
      RoundingModel.triv, RoundingModel.storeValue, FloatDType.storeValue]

theorem copyCell_triv_fragment (cta : Cta) (d : MoEDType) (v : ℝ) :
    copyCell .triv (.fragment cta) d.toTileDType d.toTileDType (cellOf d v) = cellOf d v := by
  cases d <;>
    simp [copyCell, cellOf, MoEDType.toTileDType, floatDType?, readFloat, Expr.storeCell,
      MemCell.readAs, MemCell.of, FloatDType.toWithBot, FloatDType.ofWithBot]

theorem copyCell_triv_global_from_fp32 (d : MoEDType) (v : ℝ) :
    copyCell .triv (.global 0) .fp32 d.toTileDType ⟨.fp32, some v⟩ = cellOf d v := by
  cases d <;>
    simp [copyCell, cellOf, MoEDType.toTileDType, floatDType?, readFloat, Expr.storeCell,
      MemCell.readAs, MemCell.of, FloatDType.ofReal, FloatDType.toWithBot, FloatDType.ofWithBot,
      RoundingModel.triv, RoundingModel.storeValue, FloatDType.storeValue]

theorem storeCell_triv_global (d : MoEDType) (src : FloatDType) (v : ℝ) :
    Expr.storeCell .triv (.global 0) d.toFloatDType src (some v) = cellOf d v := by
  cases d <;>
    simp [cellOf, MoEDType.toFloatDType, Expr.storeCell, RoundingModel.triv,
      RoundingModel.storeValue, FloatDType.storeValue, FloatDType.ofWithBot,
      MemCell.of, FloatDType.ofReal]

theorem storeCell_triv_frag_fp32 (cta : Cta) (v : ℝ) :
    Expr.storeCell .triv (.fragment cta) .fp32 .fp32 (some v) = ⟨.fp32, some v⟩ := by
  simp [Expr.storeCell, MemCell.of, FloatDType.ofWithBot]

theorem addr_ne_of_region {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : addr a i ≠ addr b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

theorem addr_ne_of_offset {a : Name} {i j : Nat}
    (h : i ≠ j) : addr a i ≠ addr a j :=
  fun heq => h (congrArg Addr.offset heq)

theorem global_ne_frag {cta : Cta} {a b : Name} {i j : Nat} :
    addr a i ≠ fragAddr cta b j := by
  intro heq; cases congrArg Addr.space heq

theorem global_ne_shared {cta : Cta} {a b : Name} {i j : Nat} :
    addr a i ≠ sharedAddr cta b j := by
  intro heq; cases congrArg Addr.space heq

theorem frag_ne_shared {cta : Cta} {a b : Name} {i j : Nat} :
    fragAddr cta a i ≠ sharedAddr cta b j := by
  intro heq; cases congrArg Addr.space heq

theorem frag_ne_of_region {cta : Cta} {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : fragAddr cta a i ≠ fragAddr cta b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

theorem shared_ne_of_region {cta : Cta} {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : sharedAddr cta a i ≠ sharedAddr cta b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

/-! ## 2. Parametric Rank-2 `Nodup`, `copyAdmits`, `clearContract`, and `gemmContract` Helpers -/

theorem indices_nodup (ns : List Nat) : (indices ns).Nodup := by
  induction ns with
  | nil => simp [indices]
  | cons n ns ih =>
    simp only [indices]
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => ?_, ?_⟩
    · exact ih.map fun a b h => List.cons.inj h |>.2
    · exact (List.nodup_range : (List.range n).Nodup).imp fun {a b} hne => by
        dsimp [Function.onFun]
        rw [List.disjoint_left]
        intro xs hx hy
        obtain ⟨as, _, rfl⟩ := List.mem_map.1 hx
        obtain ⟨bs, _, heq⟩ := List.mem_map.1 hy
        exact hne (List.cons.inj heq).1.symm

theorem rank2_addrAt_inj {r : Expr.Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride)
    {idx₁ idx₂ : List Nat}
    (h1 : inBounds idx₁ r.extents = true)
    (h2 : inBounds idx₂ r.extents = true)
    (heq : r.addrAt idx₁ = r.addrAt idx₂) : idx₁ = idx₂ := by
  have hext : r.extents = [rows, cols] := by simp [Region.extents, hax]
  rw [hext] at h1 h2
  rcases idx₁ with _ | ⟨i₁, _ | ⟨j₁, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at h1
  rcases idx₂ with _ | ⟨i₂, _ | ⟨j₂, _ | ⟨_, _⟩⟩⟩ <;> simp [inBounds] at h2
  have hoff := congrArg Addr.offset heq
  simp only [Region.addrAt, hax, offsetOf, Nat.mul_one, Nat.add_zero] at hoff
  have hlin : i₁ * stride + j₁ = i₂ * stride + j₂ := by omega
  have hstr : 0 < stride := by omega
  have hi : i₁ = i₂ := by
    have hdiv := congrArg (· / stride) hlin
    simpa [Nat.mul_comm _ stride, Nat.mul_add_div hstr,
      Nat.div_eq_of_lt (Nat.lt_of_lt_of_le h1.2 hcs),
      Nat.div_eq_of_lt (Nat.lt_of_lt_of_le h2.2 hcs)] using hdiv
  subst hi
  have hj : j₁ = j₂ := by omega
  rw [hj]

theorem rank2_addrs_nodup {r : Expr.Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride) :
    r.addrs.Nodup := by
  unfold Region.addrs
  rw [List.nodup_map_iff_inj_on (indices_nodup r.extents)]
  intro a ha b hb heq
  exact rank2_addrAt_inj hax hcs (mem_indices.1 ha) (mem_indices.1 hb) heq

private theorem expand_inj_on {ns : List Nat} {j₁ j₂ : List Nat}
    (h1 : inBounds j₁ (squeeze ns) = true)
    (h2 : inBounds j₂ (squeeze ns) = true)
    (heq : expand ns j₁ = expand ns j₂) : j₁ = j₂ := by
  induction ns generalizing j₁ j₂ with
  | nil =>
    simp only [squeeze, List.filter_nil] at h1 h2
    cases j₁ <;> cases j₂ <;> simp [inBounds] at h1 h2 ⊢
  | cons n ns ih =>
    by_cases hn : n = 1
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_true_eq_false, decide_false,
        Bool.false_eq_true, ↓reduceIte] at h1 h2
      simp only [expand, hn, ↓reduceIte, List.cons.injEq, true_and] at heq
      exact ih h1 h2 heq
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_false_eq_true, decide_true,
        ↓reduceIte] at h1 h2
      cases j₁ with
      | nil => simp [inBounds] at h1
      | cons a as =>
        cases j₂ with
        | nil => simp [inBounds] at h2
        | cons b bs =>
          simp only [inBounds, Bool.and_eq_true, decide_eq_true_eq] at h1 h2
          simp only [expand, hn, ↓reduceIte, List.headD_cons, List.tail_cons,
            List.cons.injEq] at heq
          rw [heq.1, ih h1.2 h2.2 heq.2]

theorem rank2_copyIndices_nodup {r : Expr.Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) (hcs : cols ≤ stride) :
    ((copyIndices r).map (fun j => r.addrAt (expand r.extents j))).Nodup := by
  unfold copyIndices
  rw [List.nodup_map_iff_inj_on (indices_nodup (squeeze r.extents))]
  intro j₁ hj₁ j₂ hj₂ heq
  have hb1 := mem_indices.1 hj₁
  have hb2 := mem_indices.1 hj₂
  have hexpEq := rank2_addrAt_inj hax hcs (inBounds_expand hb1) (inBounds_expand hb2) heq
  exact expand_inj_on hb1 hb2 hexpEq

theorem region_isFull_dense2 {base : Addr} {rows cols : Nat} {dt : TileDType} {i64 : Bool}
    (hoff : base.offset = 0) :
    ({ base := base, axes := denseAxes [rows, cols], dtype := dt, int64 := i64 } : Expr.Region).isFull
      [rows, cols] = true := by
  simp [Region.isFull, Region.layout, denseAxes, hoff]

theorem dense2_addrAt (base : Addr) (rows cols : Nat) (dt : TileDType) (i64 : Bool) (i j : Nat) :
    ({ base := base, axes := denseAxes [rows, cols], dtype := dt, int64 := i64 } : Expr.Region).addrAt [i, j] =
      { base with offset := base.offset + (i * cols + j) } := by
  simp [Region.addrAt, denseAxes, offsetOf]

theorem rank2_addrAt_eq (base : Addr) (rows cols stride : Nat) (dt : TileDType) (i64 : Bool)
    (i j : Nat) :
    ({ base := base, axes := [⟨rows, stride⟩, ⟨cols, 1⟩], dtype := dt, int64 := i64 } : Expr.Region).addrAt [i, j] =
      { base with offset := base.offset + (i * stride + j) } := by
  simp [Region.addrAt, offsetOf]

theorem mem_cells_rank2 {r : Expr.Region} {rows cols stride : Nat}
    (hax : r.axes = [⟨rows, stride⟩, ⟨cols, 1⟩]) {i j : Nat} (hi : i < rows) (hj : j < cols) :
    r.addrAt [i, j] ∈ r.cells := by
  rw [mem_cells, Region.addrs]
  exact List.mem_map.2 ⟨[i, j], mem_indices.2 (by simp [Region.extents, hax, inBounds, hi, hj]), rfl⟩

theorem mem_cells_space {r : Expr.Region} {p : Addr} (hp : p ∈ r.cells) :
    p.space = r.base.space ∧ p.region = r.base.region := by
  rw [mem_cells, Region.addrs] at hp
  obtain ⟨idx, _, rfl⟩ := List.mem_map.1 hp
  exact ⟨rfl, rfl⟩

/-- Signed A5.5 `clearContract` succeeds on any CTA-private fragment buffer of `cta`. -/
theorem clearContract_frag_run (cta : Cta) (buf : Expr.Region)
    (hsp : buf.base.space = .fragment cta) (σ : DistState) :
    ∃ σ', (clearContract (.cta cta) buf).run σ = some σ' ∧
      (∀ p ∈ buf.cells, σ'.cell p = MemCell.of buf.dtype (BlockState.defaultCarrier buf.dtype)) ∧
      (∀ p, p ∉ buf.cells → σ'.cell p = σ.cell p) := by
  have hok : FillOk (.cta cta) buf (MemCell.of buf.dtype (BlockState.defaultCarrier buf.dtype)) := by
    refine ⟨rfl, rfl, ?_⟩
    rw [ViewName.visible_iff_accessible, hsp]
    simp [Accessible, Agent.within, Agent.cta?]
  have hrun : (clearContract (.cta cta) buf).run σ =
      some ((clearContract (.cta cta) buf).effect σ) :=
    Contract.run_eq_some_of_pre (clearContract (.cta cta) buf) hok
  refine ⟨_, hrun, fun p hp => clearContract_read (.cta cta) hrun hp,
    fun p hp => (clearContract_sound (.cta cta) buf).frame hrun hp⟩

/-- Signed A5.2 `copyContract` succeeds when `copyAdmits = true`, returning exact readback and frame. -/
theorem copyContract_rank2_run (R : RoundingModel) (cta : Cta) (src dst : Expr.Region)
    {rows cols sStride dStride : Nat}
    (hsrcSp : copySpace cta src.base.space = true)
    (hdstSp : copySpace cta dst.base.space = true)
    (hdt : copyDTypes src dst = true)
    (hsAx : src.axes = [⟨rows, sStride⟩, ⟨cols, 1⟩])
    (hdAx : dst.axes = [⟨rows, dStride⟩, ⟨cols, 1⟩])
    (hdStride : cols ≤ dStride)
    (hdisj : src.base.space ≠ dst.base.space ∨ src.base.region ≠ dst.base.region)
    (hnotFragFrag : (!(isFragment src.base.space && isFragment dst.base.space)) = true)
    (σ : DistState) :
    ∃ σ', (copyContract R (.cta cta) src dst).run σ = some σ' ∧
      (∀ i < rows, ∀ j < cols,
        σ'.cell (dst.addrAt [i, j]) =
          copyCell R dst.base.space src.dtype dst.dtype (σ.cell (src.addrAt [i, j]))) ∧
      (∀ p, p ∉ dst.cells → σ'.cell p = σ.cell p) := by
  have hext : src.extents = dst.extents := by simp [Region.extents, hsAx, hdAx]
  have hnd : ((copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup :=
    rank2_copyIndices_nodup hdAx hdStride
  have hdisjAddrs : src.addrs.all (fun p => !dst.addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    cases hc : dst.addrs.contains p with
    | false => rfl
    | true =>
      exfalso
      have hq : p ∈ dst.addrs := List.contains_iff_mem.1 hc
      have hs := mem_cells_space (mem_cells.2 hp)
      have hd := mem_cells_space (mem_cells.2 hq)
      rcases hdisj with hsp | hreg
      · exact hsp (hs.1.symm.trans hd.1)
      · exact hreg (hs.2.symm.trans hd.2)
  have hadm : copyAdmits (.cta cta) src dst = true := by
    unfold copyAdmits
    simp only [Agent.cta?, hsrcSp, hdstSp, hdt, hext, hnotFragFrag, hdisjAddrs, hnd,
      beq_self_eq_true, Bool.true_or, decide_true, Bool.and_self]
  have hrun : (copyContract R (.cta cta) src dst).run σ =
      some ((copyContract R (.cta cta) src dst).effect σ) :=
    Contract.run_eq_some_of_pre (copyContract R (.cta cta) src dst) hadm
  refine ⟨_, hrun, fun i hi j hj => ?_, fun p hp => ?_⟩
  · have hb : inBounds [i, j] dst.extents = true := by
      simp [Region.extents, hdAx, inBounds, hi, hj]
    obtain ⟨hsq, hexp⟩ := squeezeIdx_spec hb
    have hr := copyContract_read_expand (.cta cta) hrun hsq
    rw [hexp] at hr
    rw [hext, hexp] at hr
    exact hr
  · exact (copyContract_sound R (.cta cta) src dst).frame hrun
      (fun hmem => hp (copyContract_writes_subset R (.cta cta) src dst σ hmem))

/-- Signed A5.3 `gemmContract supportConservative` succeeds for `rs` (`A` fragment, `B` shared,
`C` fragment, `transpose_A = false`, `transpose_B = true`, `clear_accum = false`) and returns
exact elementwise accumulation + frame. -/
theorem gemmContract_rs_transB_run (cta : Cta) (A B C : Expr.Region)
    {M N K : Nat} {d : MoEDType}
    (hAs : A.base.space = .fragment cta) (hAo : A.base.offset = 0)
    (hBs : B.base.space = .shared cta)
    (hCs : C.base.space = .fragment cta) (hCo : C.base.offset = 0)
    (hAdt : A.dtype = d.toTileDType) (hBdt : B.dtype = d.toTileDType) (hCdt : C.dtype = .fp32)
    (hAax : A.axes = denseAxes [M, K])
    (hBax : B.axes = denseAxes [N, K])
    (hCax : C.axes = denseAxes [M, N])
    (hAC : A.base.region ≠ C.base.region)
    (σ : DistState) :
    ∃ σ', (gemmContract supportConservative (.cta cta) A B C [M, K] [N, K] [M, N]
        false true false).run σ = some σ' ∧
      (∀ m < M, ∀ n < N,
        σ'.cell (C.addrAt [m, n]) =
          accumCell .fp32
            (realValue (σ.cell (C.addrAt [m, n])) +
              ((List.range K).map fun k =>
                wmul (realValue (σ.cell (A.addrAt [m, k])))
                     (realValue (σ.cell (B.addrAt [n, k])))).sum)) ∧
      (∀ p, p ∉ C.cells → σ'.cell p = σ.cell p) := by
  have hsupp : supportConservative A B C false true = true := by
    simp [supportConservative, fragmentSpace, sharedSpace, hAs, hBs]
  have hdims : gemmDims? A B C false true = some (M, N, K) :=
    gemmDims?_eq_some.2 ⟨by simp [Region.extents, hCax, denseAxes],
      by simp [Region.extents, hAax, denseAxes],
      by simp [Region.extents, hBax, denseAxes]⟩
  have hAf : A.isFull [M, K] = true := by
    simp [Region.isFull, Region.layout, hAo, hAax, denseAxes]
  have hCf : C.isFull [M, N] = true := by
    simp [Region.isFull, Region.layout, hCo, hCax, denseAxes]
  have hCnd : C.addrs.Nodup :=
    rank2_addrs_nodup (by simpa [denseAxes] using hCax) le_rfl
  have hdisj : ∀ p ∈ C.addrs, p ∉ A.addrs ∧ p ∉ B.addrs := by
    intro p hp
    have hCp := mem_cells_space (mem_cells.2 hp)
    refine ⟨fun hA => ?_, fun hB => ?_⟩
    · have hAp := mem_cells_space (mem_cells.2 hA)
      exact hAC (hAp.2.symm.trans hCp.2)
    · have hBp := mem_cells_space (mem_cells.2 hB)
      have hsp : B.base.space = C.base.space := hBp.1.symm.trans hCp.1
      rw [hBs, hCs] at hsp
      cases hsp
  have hadm : gemmAdmits supportConservative (.cta cta) A B C [M, K] [N, K] [M, N] false true = true := by
    unfold gemmAdmits
    simp [hsupp, tileSpace, fragmentSpace, ownTile, Agent.cta?, hAs, hBs, hCs,
      hAdt, hBdt, hCdt, moeDType_gemmDTypes, hdims, hAf, hCf, hCnd]
    exact hdisj
  have hrun : (gemmContract supportConservative (.cta cta) A B C [M, K] [N, K] [M, N]
      false true false).run σ =
      some ((gemmContract supportConservative (.cta cta) A B C [M, K] [N, K] [M, N]
        false true false).effect σ) :=
    Contract.run_eq_some_of_pre _ hadm
  refine ⟨_, hrun, fun m hm n hn => ?_, fun p hp => ?_⟩
  · have hmem : [m, n] ∈ indices C.extents :=
      mem_indices.2 (by simp [Region.extents, hCax, denseAxes, inBounds, hm, hn])
    have hr := Contract.update_read hrun hCnd hmem
    simpa [gemmContract, gemmValue, gemmDot, gemmA, gemmB, gemmK, hdims, hCdt] using hr
  · exact (gemmContract_sound supportConservative (.cta cta) A B C [M, K] [N, K] [M, N]
      false true false).frame hrun (by
        intro hmem
        exact hp (mem_cells.2 hmem))

/-! ## 3. Real Dot-Product Tiling Helper -/

theorem list_range_map_some_sum (K : Nat) (f : Nat → ℝ) :
    ((List.range K).map fun k => ((f k : ℝ) : WithBot ℝ)).sum =
      ((∑ k : Fin K, f k.val : ℝ) : WithBot ℝ) := by
  induction K with
  | zero => rfl
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, List.map_singleton,
      List.sum_singleton, Fin.sum_univ_castSucc]
    rfl

theorem gemmDot_sum_tiles (numTiles blockK : Nat) (f : Nat → ℝ) :
    ∑ kt : Fin numTiles, ∑ k : Fin blockK, f (kt.val * blockK + k.val) =
      ∑ k : Fin (numTiles * blockK), f k.val := by
  induction numTiles with
  | zero =>
    rw [Fin.sum_univ_zero]
    symm
    exact Finset.sum_eq_zero fun k _ => absurd k.isLt (by simp)
  | succ m ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih]
    have hsplit : (m + 1) * blockK = m * blockK + blockK := by ring
    have heq := Fin.sum_univ_add (a := m * blockK) (b := blockK)
      (f := fun k : Fin (m * blockK + blockK) => f k.val)
    have hcast :
        ∑ k : Fin ((m + 1) * blockK), f k.val =
          ∑ k : Fin (m * blockK + blockK), f k.val := by
      refine Fintype.sum_equiv (finCongr hsplit) _ _ (fun x => rfl)
    rw [hcast, heq]
    rfl

/-! ## 4. AST Expression, Shape, and Region Resolution -/

/-- Evaluate a static/grid `Nat` expression from the AST against `dimEnv`. -/
def evalNatVal (dimEnv : List (Name × Nat)) : Value → Except String Nat
  | .integer n => .ok n
  | .ident n =>
    match dimEnv.lookup n with
    | some v => .ok v
    | none => .error s!"unbound dimension {n}"
  | .binary .add x y => return (← evalNatVal dimEnv x) + (← evalNatVal dimEnv y)
  | .binary .sub x y => do
    let a ← evalNatVal dimEnv x
    let b ← evalNatVal dimEnv y
    if b ≤ a then return a - b else throw "negative natural subtraction"
  | .binary .mul x y => return (← evalNatVal dimEnv x) * (← evalNatVal dimEnv y)
  | .call `T.ceildiv [.pos x, .pos y] => do
    let a ← evalNatVal dimEnv x
    let b ← evalNatVal dimEnv y
    if 0 < b then return moeCeilDiv a b else throw "ceildiv by zero"
  | .call `math.ceil [.pos (.binary .div x y)] => do
    let a ← evalNatVal dimEnv x
    let b ← evalNatVal dimEnv y
    if 0 < b then return moeCeilDiv a b else throw "math.ceil division by zero"
  | _ => .error "unsupported natural dimension expression"

/-- Evaluate a tensor or allocation shape (`tuple`, `list`, or rank-1 scalar). -/
def evalShape (dimEnv : List (Name × Nat)) : Value → Except String (List Nat)
  | .tuple xs | .list xs => xs.mapM (evalNatVal dimEnv)
  | v => return [← evalNatVal dimEnv v]

/-- Decode a TileLang dtype identifier into `(TileDType, int64)`. -/
def evalTileDType : Value → Except String (TileDType × Bool)
  | .ident `T.float16 => .ok (.fp16, false)
  | .ident `T.bfloat16 => .ok (.bf16, false)
  | .ident `T.float32 => .ok (.fp32, false)
  | .ident `T.int32 => .ok (.int, false)
  | .ident `T.int64 => .ok (.int, true)
  | .ident `T.bool => .ok (.bool, false)
  | _ => .error "unsupported tensor dtype"

/-- Lookup a buffer `Region` in an `Expr.Frame`. -/
def lookupBuf (frame : Expr.Frame) (name : Name) : Except String Expr.Region :=
  match frame.names.lookup name with
  | some (.region r) => .ok r
  | _ => .error s!"unknown buffer {name}"

/-- Extract a signed integer from an evaluated `Expr.Scalar`. -/
def scalarToInt : Expr.Scalar → Except String Int
  | .integer i | .int64 i => .ok i
  | _ => .error "expected integer scalar"

/-- Evaluate a `Nat` index from an `Expr.Frame` (requiring `≥ 0`). -/
def evalNonnegInt (frame : Expr.Frame) (v : Value) : Except String Nat := do
  let i ← scalarToInt (← Expr.eval frame v)
  if 0 ≤ i then return i.toNat else throw "negative index"

/-- Resolve a `T.copy` slice expression `buf[idxs...]` into a `Region`:
- Point indices `.atIndex e` are strictly bounds-checked against `0 ≤ idx < ax.extent`.
- Explicit slices `.slice (some lo) (some hi)` advance `offset` by `lo * ax.stride` and keep
  extent `hi - lo` at `ax.stride` (matching TileLang `T.copy` tiled loads where trailing
  rows beyond `group_sum` are guarded at store time by `if i < actual_rows`). -/
def resolveSliceRegion (frame : Expr.Frame) (buf : Expr.Region) (idxs : List Index) :
    Except String Expr.Region := do
  unless idxs.length == buf.axes.length do
    throw "copy slice rank mismatch"
  let mut offset := buf.base.offset
  let mut axes : List Expr.Axis := []
  for (ax, idx) in buf.axes.zip idxs do
    match idx with
    | .atIndex e =>
      let v ← evalNonnegInt frame e
      unless v < ax.extent do throw "copy point index out of bounds"
      offset := offset + v * ax.stride
    | .slice lo? hi? =>
      let lo ← match lo? with | none => pure 0 | some e => evalNonnegInt frame e
      let hi ← match hi? with | none => pure ax.extent | some e => evalNonnegInt frame e
      unless lo ≤ hi do throw "copy slice lower bound exceeds upper bound"
      offset := offset + lo * ax.stride
      axes := axes ++ [⟨hi - lo, ax.stride⟩]
  return { buf with base := { buf.base with offset := offset }, axes := axes }

/-- Resolve a point-origin 2D `T.copy` expression `buf[r0, c0]` using the companion tile's
extents `tileExtents`. -/
def resolveOriginRegion (frame : Expr.Frame) (buf : Expr.Region) (idxs : List Index)
    (tileExtents : List Nat) : Except String Expr.Region := do
  unless idxs.length == buf.axes.length && tileExtents.length == buf.axes.length do
    throw "copy origin rank mismatch"
  let mut offset := buf.base.offset
  let mut axes : List Expr.Axis := []
  for ((ax, idx), ext) in (buf.axes.zip idxs).zip tileExtents do
    match idx with
    | .atIndex e =>
      let lo ← evalNonnegInt frame e
      offset := offset + lo * ax.stride
      axes := axes ++ [⟨ext, ax.stride⟩]
    | .slice _ _ => throw "mixed origin and slice in point-origin copy"
  return { buf with base := { buf.base with offset := offset }, axes := axes }

/-- True when every coordinate in `idxs` is a point index (TileLang point-origin `T.copy`). -/
def allPointIndices (idxs : List Index) : Bool :=
  idxs.all fun | .atIndex _ => true | .slice _ _ => false

/-- Resolve both operands `(src, dst)` of `T.copy(src, dst)` directly from the AST. -/
def resolveCopyRegions (frame : Expr.Frame) (srcVal dstVal : Value) :
    Except String (Expr.Region × Expr.Region) := do
  match srcVal, dstVal with
  | .ident s, .ident d =>
    return (← lookupBuf frame s, ← lookupBuf frame d)
  | .index s idxs, .ident d =>
    let dst ← lookupBuf frame d
    let srcBuf ← lookupBuf frame s
    if allPointIndices idxs then
      return (← resolveOriginRegion frame srcBuf idxs dst.extents, dst)
    else
      return (← resolveSliceRegion frame srcBuf idxs, dst)
  | .ident s, .index d idxs =>
    let src ← lookupBuf frame s
    let dstBuf ← lookupBuf frame d
    if allPointIndices idxs then
      return (src, ← resolveOriginRegion frame dstBuf idxs src.extents)
    else
      return (src, ← resolveSliceRegion frame dstBuf idxs)
  | _, _ => throw "unsupported T.copy operand form"

/-! ## 5. AST Statement & Grid Executor -/

/-- Execution frame for one CTA: `Expr.Frame` plus allocated backing shapes for `T.gemm`. -/
structure ExecFrame where
  frame : Expr.Frame
  allocShapes : List (Name × List Nat)

/-- Find a keyword argument in an `Argument` list. -/
def findKwArg (args : List Argument) (k : Name) : Option Value :=
  args.findSome? fun | .keyword k' v => if k' == k then some v else none | _ => none

/-- Extract positional arguments from an `Argument` list. -/
def posArgs (args : List Argument) : List Value :=
  args.filterMap fun | .pos v => some v | _ => none

/-- Build a `TileOpCall` for `T.use_swizzle` directly from AST arguments. -/
def swizzleCallOfArgs (args : List Argument) : TileOpCall :=
  let ps := posArgs args
  let panel := ps[0]?.orElse (fun _ => findKwArg args `panel_size)
  let order := ps[1]?.orElse (fun _ => findKwArg args `order)
  let enable := ps[2]?.orElse (fun _ => findKwArg args `enable)
  ⟨`T.use_swizzle, [(`panel_size, panel), (`order, order), (`enable, enable)]⟩

/-- Decode an optional boolean keyword argument with default `dflt`. -/
def boolKwArg (args : List Argument) (k : Name) (dflt : Bool) : Except String Bool :=
  match findKwArg args k with
  | none => .ok dflt
  | some (.boolean b) => .ok b
  | some _ => .error s!"expected boolean for {k}"

/-- Execute one `Statement.invoke` TileLang intrinsic via signed A5 contracts. -/
def execInvoke (R : RoundingModel) (cta : Cta) (ef : ExecFrame)
    (callee : Name) (args : List Argument) : Except String ExecFrame := do
  match callee with
  | `T.use_swizzle =>
    match SwizzleConfig.ofCall? (swizzleCallOfArgs args) with
    | some _ => return ef
    | none => throw "invalid T.use_swizzle arguments"
  | `T.clear =>
    match posArgs args with
    | [.ident buf] =>
      let reg ← lookupBuf ef.frame buf
      let frame ← Exec.applyContract ef.frame (clearContract (.cta cta) reg)
        s!"T.clear contract rejected for {buf}"
      return { ef with frame }
    | _ => throw "invalid T.clear arguments"
  | `T.copy =>
    match posArgs args with
    | [srcVal, dstVal] =>
      let (srcReg, dstReg) ← resolveCopyRegions ef.frame srcVal dstVal
      let frame ← Exec.applyContract ef.frame (copyContract R (.cta cta) srcReg dstReg)
        "T.copy contract rejected"
      return { ef with frame }
    | _ => throw "invalid T.copy arguments"
  | `T.gemm =>
    match posArgs args with
    | [.ident aName, .ident bName, .ident cName] =>
      let regA ← lookupBuf ef.frame aName
      let regB ← lookupBuf ef.frame bName
      let regC ← lookupBuf ef.frame cName
      let some allocA := ef.allocShapes.lookup aName | throw s!"missing alloc shape for {aName}"
      let some allocB := ef.allocShapes.lookup bName | throw s!"missing alloc shape for {bName}"
      let some allocC := ef.allocShapes.lookup cName | throw s!"missing alloc shape for {cName}"
      let transA ← boolKwArg args `transpose_A false
      let transB ← boolKwArg args `transpose_B false
      let clearAcc ← boolKwArg args `clear_accum false
      let frame ← Exec.applyContract ef.frame (gemmContract supportConservative (.cta cta) regA regB regC
          allocA allocB allocC transA transB clearAcc)
        "T.gemm contract rejected"
      return { ef with frame }
    | _ => throw "invalid T.gemm arguments"
  | _ => throw s!"unsupported intrinsic {callee}"

/-- Execute an allocation statement `name = T.alloc_fragment(shape, dtype)` or
`name = T.alloc_shared(shape, dtype)`. -/
def execAlloc (cta : Cta) (dimEnv : List (Name × Nat)) (ef : ExecFrame)
    (name : Name) (isShared : Bool) (args : List Argument) : Except String ExecFrame := do
  let ps := posArgs args
  let some shapeVal := ps[0]? | throw s!"missing shape for allocation {name}"
  let some dtVal := ps[1]?.orElse (fun _ => findKwArg args `dtype)
    | throw s!"missing dtype for allocation {name}"
  let shape ← evalShape dimEnv shapeVal
  let (dt, i64) ← evalTileDType dtVal
  let base := if isShared then sharedAddr cta name 0 else fragAddr cta name 0
  let reg : Expr.Region := ⟨base, denseAxes shape, dt, i64⟩
  return {
    frame := { ef.frame with names := (name, .region reg) :: ef.frame.names, fixed := name :: ef.frame.fixed }
    allocShapes := (name, shape) :: ef.allocShapes
  }

/-- Fold a body step over `k = 0, 1, ..., n - 1`, binding `var := k` on each iteration and
restoring outer scalar bindings while preserving memory updates. -/
def execLoopRange (var : Name) (stepBody : ExecFrame → Except String ExecFrame) :
    Nat → Nat → ExecFrame → Except String ExecFrame
  | 0, _, ef => .ok ef
  | n + 1, k, ef => do
    unless k < 2^31 do throw "loop index exceeds signed int32"
    let savedNames := ef.frame.names
    let savedFixed := ef.frame.fixed
    let efIter := { ef with frame := { ef.frame with names := (var, .integer k) :: savedNames } }
    let efAfter ← stepBody efIter
    let efRestored := { ef with frame := { efAfter.frame with names := savedNames, fixed := savedFixed } }
    execLoopRange var stepBody n (k + 1) efRestored

/-- Fold a 2D parallel body step over `pairs : List (List Nat)`, binding `v0, v1`. -/
def execParallel2D (v0 v1 : Name) (stepBody : ExecFrame → Except String ExecFrame) :
    List (List Nat) → ExecFrame → Except String ExecFrame
  | [], ef => .ok ef
  | [i, j] :: rest, ef => do
    unless i < 2^31 && j < 2^31 do throw "parallel index exceeds signed int32"
    let savedNames := ef.frame.names
    let savedFixed := ef.frame.fixed
    let efIter := { ef with frame := { ef.frame with
      names := (v0, .integer i) :: (v1, .integer j) :: savedNames } }
    let efAfter ← stepBody efIter
    let efRestored := { ef with frame := { efAfter.frame with names := savedNames, fixed := savedFixed } }
    execParallel2D v0 v1 stepBody rest efRestored
  | _ :: _, _ => .error "malformed 2D parallel index"

/-- Dynamic dimensions and swizzling belong to this factory adapter. The
statement list and branch interpreter are shared with Program.execCta. -/
def factoryLeaf (R : RoundingModel) (cta : Cta) (dimEnv : List (Name × Nat))
    (ef : ExecFrame) : Statement → Except String ExecFrame
  | .assign (.variable name) (.call `T.alloc_fragment args) =>
    execAlloc cta dimEnv ef name false args
  | .assign (.variable name) (.call `T.alloc_shared args) =>
    execAlloc cta dimEnv ef name true args
  | .invoke callee args => execInvoke R cta ef callee args
  | s@(.assign _ _) | s@(.update _ _ _) => do
    let f' ← Expr.step ef.frame s
    return { ef with frame := f' }
  | _ => .error "unsupported statement in FusedMoE AST executor"

def factoryLoop (dimEnv : List (Name × Nat)) (ef : ExecFrame) :
    Statement → (ExecFrame → Except String ExecFrame) → Except String ExecFrame
  | .loop [kVar] `T.Pipelined args _, body => do
    let ps := posArgs args
    let some tripVal := ps[0]? | throw "missing T.Pipelined trip count"
    let n ← evalNatVal dimEnv tripVal
    if let some nsVal := findKwArg args `num_stages then
      let _ ← evalNatVal dimEnv nsVal
    execLoopRange kVar body n 0 ef
  | .loop [v0, v1] `T.Parallel args _, body => do
    match posArgs args with
    | [e0, e1] =>
      let n0 ← evalNatVal dimEnv e0
      let n1 ← evalNatVal dimEnv e1
      execParallel2D v0 v1 body (indices [n0, n1]) ef
    | _ => throw "invalid T.Parallel bounds"
  | _, _ => .error "unsupported statement in FusedMoE AST executor"

private def factoryRuntime (R : RoundingModel) (cta : Cta) (dimEnv : List (Name × Nat)) :
    VeriTile.TileLang.Exec.Runtime ExecFrame where
  frame := ExecFrame.frame
  branchError := "branch condition must be boolean"
  leaf := factoryLeaf R cta dimEnv
  loop := factoryLoop dimEnv
  counter _ _ _ _ := .error "unsupported statement in FusedMoE AST executor"

def execStmt (R : RoundingModel) (cta : Cta) (dimEnv : List (Name × Nat)) :=
  (factoryRuntime R cta dimEnv).runStmt

def execStmts (R : RoundingModel) (cta : Cta) (dimEnv : List (Name × Nat)) :=
  (factoryRuntime R cta dimEnv).runStmts

theorem execStmts_nil (R : RoundingModel) (cta : Cta) (dims : List (Name × Nat)) (f : ExecFrame) :
    execStmts R cta dims f [] = .ok f := by
  unfold execStmts
  rw [VeriTile.TileLang.Exec.Runtime.runStmts]

theorem execStmts_cons (R : RoundingModel) (cta : Cta) (dims : List (Name × Nat)) (f : ExecFrame)
    (s : Statement) (ss : List Statement) :
    execStmts R cta dims f (s :: ss) =
      (do execStmts R cta dims (← execStmt R cta dims f s) ss) := by
  unfold execStmts execStmt
  rw [VeriTile.TileLang.Exec.Runtime.runStmts]

attribute [eqns execStmts_nil execStmts_cons] execStmts

theorem execStmts_append (R : RoundingModel) (cta : Cta) (dims : List (Name × Nat))
    (f : ExecFrame) (xs ys : List Statement) :
    execStmts R cta dims f (xs ++ ys) =
      (execStmts R cta dims f xs >>= fun g => execStmts R cta dims g ys) := by
  induction xs generalizing f with
  | nil => simp [execStmts_nil, bind, Except.bind]
  | cons a as ih =>
    simp only [List.cons_append, execStmts_cons, bind, Except.bind]
    cases execStmt R cta dims f a <;> simp [ih, bind, Except.bind]

theorem execStmt_loop (R : RoundingModel) (cta : Cta) (dims : List (Name × Nat)) (f : ExecFrame)
    (ns n args code) :
    execStmt R cta dims f (.loop ns n args code) =
      factoryLoop dims f (.loop ns n args code) (execStmts R cta dims · code) := by
  unfold execStmt
  rw [VeriTile.TileLang.Exec.Runtime.runStmt]
  rfl

theorem execStmt_branch (R : RoundingModel) (cta : Cta) (dims : List (Name × Nat)) (f : ExecFrame)
    (cond yes no) :
    execStmt R cta dims f (.branch cond yes no) = (do
      let .boolean b ← Expr.eval f.frame cond | throw "branch condition must be boolean"
      if b then execStmts R cta dims f yes else execStmts R cta dims f no) := by
  unfold execStmt
  rw [VeriTile.TileLang.Exec.Runtime.runStmt]
  rfl

theorem execStmt_assign (R : RoundingModel) (cta : Cta) (dims : List (Name × Nat)) (f : ExecFrame)
    (dst v) :
    execStmt R cta dims f (.assign dst v) = factoryLeaf R cta dims f (.assign dst v) := by
  unfold execStmt
  rw [VeriTile.TileLang.Exec.Runtime.runStmt] <;> try (intros; contradiction)
  rfl

theorem execStmt_update (R : RoundingModel) (cta : Cta) (dims : List (Name × Nat)) (f : ExecFrame)
    (dst op v) :
    execStmt R cta dims f (.update dst op v) = factoryLeaf R cta dims f (.update dst op v) := by
  unfold execStmt
  rw [VeriTile.TileLang.Exec.Runtime.runStmt] <;> try (intros; contradiction)
  rfl

theorem execStmt_invoke (R : RoundingModel) (cta : Cta) (dims : List (Name × Nat)) (f : ExecFrame)
    (name args) :
    execStmt R cta dims f (.invoke name args) = factoryLeaf R cta dims f (.invoke name args) := by
  unfold execStmt
  rw [VeriTile.TileLang.Exec.Runtime.runStmt] <;> try (intros; contradiction)
  rfl

attribute [eqns execStmt_loop execStmt_branch execStmt_assign execStmt_update execStmt_invoke] execStmt

/-- Build global tensor `Region` bindings directly from the bound `prim_func` parameter list. -/
def buildGlobalParams (dimEnv : List (Name × Nat)) :
    List Parameter → Except String (List (Name × Expr.Scalar))
  | [] => .ok []
  | .tensor name shapeVal dtVal :: ps => do
    let shape ← evalShape dimEnv shapeVal
    let (dt, i64) ← evalTileDType dtVal
    let reg : Expr.Region := ⟨addr name 0, denseAxes shape, dt, i64⟩
    let rest ← buildGlobalParams dimEnv ps
    return (name, .region reg) :: rest
  | _ :: _ => .error "expected tensor parameter in prim_func"

/-- Execute a single CTA `b` of a quoted `Program` directly from its AST. -/
def execProgramCta (R : RoundingModel) (prog : Program) (bindings : Bindings)
    (dimEnv : List (Name × Nat)) (grid : GridDim) (b : BlockIdx) (σ : DistState) :
    Except String DistState := do
  unless prog.accepted do throw "program is not admitted"
  let bp ← prog.bind bindings
  let .factory _ _ prim _ := bp.definition | throw "expected single-launch factory program"
  let [.kernel gridArgs [`bx, `by] body] := prim.body | throw "expected single 2D T.Kernel launch"
  let [gxVal, gyVal] := posArgs gridArgs | throw "expected 2D grid extents"
  let gx ← evalNatVal dimEnv gxVal
  let gy ← evalNatVal dimEnv gyVal
  unless gx == grid.gx && gy == grid.gy && grid.gz == 1 do
    throw "launch grid does not match kernel grid"
  unless b.bx < grid.gx && b.by_ < grid.gy && b.bz == 0 do
    throw "block index out of grid bounds"
  unless b.bx < 2^31 && b.by_ < 2^31 do
    throw "block index exceeds signed int32"
  let globalParams ← buildGlobalParams dimEnv prim.params
  let dimScalars ← dimEnv.mapM fun (n, v) => do
    unless v < 2^31 do throw s!"dimension {n} exceeds signed int32"
    return (n, Expr.Scalar.integer v)
  let initNames : List (Name × Expr.Scalar) :=
    [(`bx, .integer b.bx), (`by, .integer b.by_)] ++ globalParams ++ dimScalars
  let initFixed : List Name := [`bx, `by] ++ globalParams.map Prod.fst
  let ef0 : ExecFrame := {
    frame := { memory := σ, names := initNames, fixed := initFixed, floats := some (Expr.Floats.real R) }
    allocShapes := []
  }
  let ef1 ← execStmts R (blockCta grid b) dimEnv ef0 body
  return ef1.frame.memory

/-- Extract and validate the leading `T.use_swizzle` config from a `Program`'s elaborated `tileOps`. -/
def extractProgramSwizzle (prog : Program) : Except String SwizzleConfig := do
  let ops ← prog.tileOps
  match ops.head?.bind SwizzleConfig.ofCall? with
  | some cfg => return cfg
  | none => throw "missing or invalid leading T.use_swizzle call"

/-- Execute a list of CTAs `blocks` sequentially on a quoted `Program`. -/
def execProgramGrid (R : RoundingModel) (prog : Program) (bindings : Bindings)
    (dimEnv : List (Name × Nat)) (grid : GridDim) (blocks : List BlockIdx) (σ : DistState) :
    Except String DistState :=
  UseSwizzle.runGrid (fun b res => res >>= execProgramCta R prog bindings dimEnv grid b)
    blocks (.ok σ)

/-- Execute a quoted `Program` over the `T.use_swizzle`-rasterized block schedule
`UseSwizzle.swizzledBlocks cfg grid` decoded directly from the program's AST. -/
def execProgramGridSwizzled (R : RoundingModel) (prog : Program) (bindings : Bindings)
    (dimEnv : List (Name × Nat)) (grid : GridDim) (σ : DistState) :
    Except String DistState := do
  let cfg ← extractProgramSwizzle prog
  unless grid.gx > 0 && grid.gy > 0 && grid.gz > 0 do
    throw "empty launch grid"
  execProgramGrid R prog bindings dimEnv grid (swizzledBlocks cfg grid) σ

/-! ## 6. Generic Disjoint-CTA Grid Composition & `T.use_swizzle` Erasure Theorems -/

/-- General grid-execution induction over any `Nodup` list of in-bounds CTAs whose writes
lie in disjoint sets `writes b` and depend only on the initial state `σ₀`. -/
theorem execProgramGrid_of_disjoint
    (R : RoundingModel) (prog : Program) (bindings : Bindings)
    (dimEnv : List (Name × Nat)) (grid : GridDim)
    (Inv : DistState → Prop)
    (writes : BlockIdx → Addr → Prop)
    (outVal : BlockIdx → Addr → MemCell)
    (hcta : ∀ b, grid.InBounds b → ∀ σ, Inv σ →
      ∃ σ', execProgramCta R prog bindings dimEnv grid b σ = .ok σ' ∧
        Inv σ' ∧
        (∀ p, writes b p → σ'.cell p = outVal b p) ∧
        (∀ p, ¬ writes b p → σ'.cell p = σ.cell p))
    (hdisj : ∀ b₁ b₂, grid.InBounds b₁ → grid.InBounds b₂ → b₁ ≠ b₂ →
      ∀ p, writes b₁ p → ¬ writes b₂ p)
    (blocks : List BlockIdx)
    (hin : ∀ b ∈ blocks, grid.InBounds b)
    (hnd : blocks.Nodup)
    {σ₀ : DistState} (hInv : Inv σ₀) :
    ∃ σ', execProgramGrid R prog bindings dimEnv grid blocks σ₀ = .ok σ' ∧
      Inv σ' ∧
      (∀ b ∈ blocks, ∀ p, writes b p → σ'.cell p = outVal b p) ∧
      (∀ p, (∀ b ∈ blocks, ¬ writes b p) → σ'.cell p = σ₀.cell p) := by
  induction blocks generalizing σ₀ with
  | nil =>
    exact ⟨σ₀, rfl, hInv, fun _ h => absurd h List.not_mem_nil, fun _ _ => rfl⟩
  | cons b bs ih =>
    rw [List.nodup_cons] at hnd
    have hbIn : grid.InBounds b := hin b List.mem_cons_self
    obtain ⟨σ₁, hrun₁, hInv₁, hw₁, hf₁⟩ := hcta b hbIn σ₀ hInv
    obtain ⟨σ₂, hrun₂, hInv₂, hw₂, hf₂⟩ := ih (fun x hx => hin x (List.mem_cons_of_mem _ hx)) hnd.2 hInv₁
    refine ⟨σ₂, ?_, hInv₂, ?_, ?_⟩
    · simp only [execProgramGrid, UseSwizzle.runGrid, Erase.runSteps_cons, bind, Except.bind, hrun₁]
      exact hrun₂
    · intro b' hb' p hp
      rcases List.mem_cons.1 hb' with rfl | hmem
      · rw [hf₂ p (fun x hx hwx =>
          hdisj b' x hbIn (hin x (List.mem_cons_of_mem _ hx)) (fun heq => hnd.1 (heq ▸ hx)) p hp hwx)]
        exact hw₁ p hp
      · exact hw₂ b' hmem p hp
    · intro p hp
      rw [hf₂ p (fun x hx => hp x (List.mem_cons_of_mem _ hx)),
          hf₁ p (hp b List.mem_cons_self)]

/-- Swizzled grid execution (`execProgramGridSwizzled`) via `#1551` `UseSwizzle.swizzledBlocks_perm`:
produces the exact same cell values as every covering `Nodup` block schedule (including canonical
`gridBlocks grid`) and satisfies `UseSwizzle.runGrid_swizzled_eq` on the totalized per-CTA map. -/
theorem execProgramGridSwizzled_of_disjoint
    (R : RoundingModel) (prog : Program) (bindings : Bindings)
    (dimEnv : List (Name × Nat)) (grid : GridDim)
    (hg : grid.NonEmpty)
    {cfg : SwizzleConfig} (hsw : extractProgramSwizzle prog = .ok cfg)
    (hcfg : cfg.Valid)
    (Inv : DistState → Prop)
    (writes : BlockIdx → Addr → Prop)
    (outVal : BlockIdx → Addr → MemCell)
    (hcta : ∀ b, grid.InBounds b → ∀ σ, Inv σ →
      ∃ σ', execProgramCta R prog bindings dimEnv grid b σ = .ok σ' ∧
        Inv σ' ∧
        (∀ p, writes b p → σ'.cell p = outVal b p) ∧
        (∀ p, ¬ writes b p → σ'.cell p = σ.cell p))
    (hdisj : ∀ b₁ b₂, grid.InBounds b₁ → grid.InBounds b₂ → b₁ ≠ b₂ →
      ∀ p, writes b₁ p → ¬ writes b₂ p)
    {σ₀ : DistState} (hInv : Inv σ₀) :
    ∃ σ', execProgramGridSwizzled R prog bindings dimEnv grid σ₀ = .ok σ' ∧
      Inv σ' ∧
      (∀ b, grid.InBounds b → ∀ p, writes b p → σ'.cell p = outVal b p) ∧
      (∀ p, (∀ b, grid.InBounds b → ¬ writes b p) → σ'.cell p = σ₀.cell p) := by
  have hperm : (swizzledBlocks cfg grid).Perm (gridBlocks grid) :=
    UseSwizzle.swizzledBlocks_perm hg hcfg
  have hnd : (swizzledBlocks cfg grid).Nodup :=
    hperm.nodup_iff.mpr (UseSwizzle.gridBlocks_nodup grid)
  have hin : ∀ b ∈ swizzledBlocks cfg grid, grid.InBounds b := fun b hb =>
    UseSwizzle.mem_gridBlocks.mp (hperm.subset hb)
  obtain ⟨σ', hrun, hInv', hw, hf⟩ :=
    execProgramGrid_of_disjoint R prog bindings dimEnv grid Inv writes outVal hcta hdisj
      (swizzledBlocks cfg grid) hin hnd hInv
  refine ⟨σ', ?_, hInv', fun b hb p hp => hw b (hperm.symm.subset (UseSwizzle.mem_gridBlocks.mpr hb)) p hp,
    fun p hp => hf p (fun b hb => hp b (hin b hb))⟩
  unfold execProgramGridSwizzled
  simp only [bind, Except.bind, hsw, hg.1, hg.2.1, hg.2.2, decide_true, Bool.and_self, ↓reduceIte]
  exact hrun

/-- Direct `#1551` `UseSwizzle.runGrid_swizzled_eq` equality on the cell-map level:
for any disjoint-write per-block cell update, running `swizzledBlocks cfg grid` equals
running canonical `gridBlocks grid`. -/
theorem swizzled_cellUpdate_eq_canonical
    {cfg : SwizzleConfig} {grid : GridDim} (hg : grid.NonEmpty) (hcfg : cfg.Valid)
    (writes : BlockIdx → Addr → Prop) [∀ b p, Decidable (writes b p)]
    (outVal : BlockIdx → Addr → MemCell)
    (hdisj : ∀ b₁ b₂, grid.InBounds b₁ → grid.InBounds b₂ → b₁ ≠ b₂ →
      ∀ p, writes b₁ p → ¬ writes b₂ p)
    (s : Addr → MemCell) :
    let runBlock : BlockIdx → (Addr → MemCell) → (Addr → MemCell) :=
      fun b f p => if writes b p then outVal b p else f p
    UseSwizzle.runGrid runBlock (swizzledBlocks cfg grid) s =
      UseSwizzle.runGrid runBlock (gridBlocks grid) s := by
  intro runBlock
  let fp : UseSwizzle.BlockFootprint runBlock := {
    reads := fun _ _ => False
    writes := writes
    frame := fun b f a ha => by simp [runBlock, ha]
    reads_determine := fun b f₁ f₂ _ a ha => by simp [runBlock, ha]
  }
  exact UseSwizzle.runGrid_swizzled_eq_of_disjointFootprints fp hg hcfg
    (fun b₁ b₂ hb₁ hb₂ hne a ha => ⟨False.elim, hdisj b₁ b₂ hb₁ hb₂ hne a ha⟩) s

/-! ## 7. Axiom & Trust-Assumption Audits -/

#axiomsClean clearContract_frag_run
#axiomsClean copyContract_rank2_run
#axiomsClean gemmContract_rs_transB_run
#axiomsClean gemmDot_sum_tiles
#axiomsClean execProgramGrid_of_disjoint
#axiomsClean execProgramGridSwizzled_of_disjoint
#axiomsClean swizzled_cellUpdate_eq_canonical

#print_trust_assumptions clearContract_frag_run
#print_trust_assumptions copyContract_rank2_run
#print_trust_assumptions gemmContract_rs_transB_run
#print_trust_assumptions execProgramGridSwizzled_of_disjoint
#print_trust_assumptions swizzled_cellUpdate_eq_canonical

end
end VeriTile.Bench.TileLang.FusedMoE.AstExec
