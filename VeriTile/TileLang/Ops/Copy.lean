import VeriTile.TileLang.Ops.Cells
import VeriTile.TileLang.Ops.Reduce

/-! A5.2 (#96). The contract of `T.copy` across spaces.

Signed by the owner on 2026-12-19 (A5.2, #96, owner list 52 item 8; owner decision of
2026-12-10 on #95: S1 (a), S3 (a), P95-2 (b); owner answers of 2026-12-12 on #96: Q96-1 (b),
Q96-2 (a), O3 (ii)): the theorems whose docstrings begin "Signed", and the definitions in
their definition closure (docstrings beginning "Frozen"). Not signed: `squeezeIdx` and the
lemmas without a "Signed" docstring.

`copyContract R agent src dst` copies the region `src` into the region `dst` as one CTA, group
or thread (`agent`). It follows the pinned lowering of `T.copy` (`src/op/copy.cc`,
`CopyNode::MakeIterVars` and `CopyNode::MakeIndices`): the loop runs over the extents that are
not 1 of the side at the lower memory level (fragment below shared below global; the source on
a tie; `copy.cc:336-349`, loop variables at `:413-422`). `copyAdmits` requires both sides to
have the same extents that are not 1, so the model loops over the destination's (`squeeze`).
Each side places the loop index on its own axes that are not 1, in order, with index 0 on an
axis of extent 1 (`expand`, `copy.cc:428-446`). Element `j` of the loop copies the source
cell at `expand src.extents j` into the destination cell at `expand dst.extents j`.

The written cell is the TileLang store of the source value (`copyCell`, `Expr.storeCell` of
#1296, with the rounding model `R`; Q96-1 (b), O3 (ii)). The pinned lowering casts each element
to the destination dtype (`Cast(dst->dtype, value)`, `copy.cc:511-512`). A global or shared
destination rounds at its dtype, `float32` included, and stores `⊥` as 0. A fragment
destination keeps the value, and rounds only when the dtype changes. A cell of a dtype that is
not floating is copied unchanged.

The precondition (`copyAdmits`) is conservative:
- spaces: both regions in global memory of the agent's rank, or in the shared memory or the
  fragments of the agent's CTA (`copySpace`); no peer-rank memory, which is a communication
  event, and no local, barrier or tensor memory;
- dtype: the same dtype and integer width on both sides, or two of `float32`, `float16` and
  `bfloat16`, the dtypes of the scalar evaluator's casts (`copyDTypes`). Other conversions,
  including int32 to int64, fail;
- shape: equal extents, or ranks that differ with equal extents once the axes of extent 1 are
  dropped. A copy of equal rank whose axes of extent 1 sit at different positions fails;
- a fragment-to-fragment copy needs the same layout on both sides: the model has no thread
  layout of a fragment, so its layout here is the extent and stride of each axis, and A5.4
  (#98) decides thread-layout differences;
- no cell is both a source cell and a destination cell, and the destination cells of the
  loop are distinct, so the loop's order does not matter.

A successful copy changes only the destination cells (`Contract.Sound.frame`). Each holds the
`copyCell` of its source cell (`copyContract_read_expand`). At the same index, a fragment
destination of the source's dtype holds the source cell unchanged (`copyContract_read`). A
global or shared destination holds the source value rounded at its dtype, with `⊥` stored as 0
(`copyContract_read_store`). A fragment destination of another dtype holds the source value
rounded at its dtype (`copyContract_read_cast`). -/
namespace VeriTile.TileLang
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel)

namespace Expr

/-- Frozen (A5.2, #96). The extents that are not 1, in order. -/
def squeeze (ns : List Nat) : List Nat := ns.filter (· ≠ 1)

/-- Frozen (A5.2, #96). Places the coordinates of `js` on the extents of `ns` that are not 1, in order,
and index 0 on each extent 1 (`CopyNode::MakeIndices`). -/
def expand : List Nat → List Nat → List Nat
  | [], _ => []
  | n :: ns, js => if n = 1 then 0 :: expand ns js else js.headD 0 :: expand ns js.tail

/-- UNSIGNED. Drops the coordinates of `idx` on the extents of `ns` that are 1. -/
def squeezeIdx : List Nat → List Nat → List Nat
  | n :: ns, i :: is => if n = 1 then squeezeIdx ns is else i :: squeezeIdx ns is
  | _, _ => []

theorem inBounds_expand {ns js : List Nat} (h : inBounds js (squeeze ns) = true) :
    inBounds (expand ns js) ns = true := by
  induction ns generalizing js with
  | nil => rfl
  | cons n ns ih =>
    by_cases hn : n = 1
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_true_eq_false, decide_false,
        Bool.false_eq_true, ↓reduceIte] at h
      simp [expand, inBounds, hn, ih h]
    · simp only [squeeze, List.filter_cons, hn, ne_eq, not_false_eq_true, decide_true,
        ↓reduceIte] at h
      cases js with
      | nil => simp [inBounds] at h
      | cons j js =>
        simp only [inBounds, Bool.and_eq_true, decide_eq_true_eq] at h
        simp [expand, inBounds, hn, h.1, ih h.2]

theorem squeezeIdx_spec {ns idx : List Nat} (h : inBounds idx ns = true) :
    inBounds (squeezeIdx ns idx) (squeeze ns) = true ∧ expand ns (squeezeIdx ns idx) = idx := by
  induction ns generalizing idx with
  | nil => cases idx <;> simp_all [inBounds, squeezeIdx, expand, squeeze]
  | cons n ns ih =>
    cases idx with
    | nil => simp [inBounds] at h
    | cons i is =>
      simp only [inBounds, Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨hs, he⟩ := ih h.2
      by_cases hn : n = 1
      · have hi : i = 0 := by omega
        simp only [squeezeIdx, hn, ↓reduceIte, expand, hi]
        refine ⟨?_, by rw [he]⟩
        simpa [squeeze, List.filter_cons] using hs
      · simp only [squeezeIdx, hn, ↓reduceIte, expand]
        refine ⟨?_, by simp [he]⟩
        simpa [squeeze, List.filter_cons, hn, inBounds, h.1] using hs

end Expr

namespace Ops
open Expr

/-- Frozen (A5.2, #96). The spaces a copy of CTA `c`'s agents reads and writes: global memory of `c`'s
rank, and `c`'s shared memory and fragments. -/
def copySpace (c : Cta) : Space → Bool
  | .global r => r == c.rank
  | .shared c' | .fragment c' => c' == c
  | _ => false

/-- Frozen (A5.2, #96). A fragment space. -/
def isFragment : Space → Bool
  | .fragment _ => true
  | _ => false

/-- Frozen (A5.2, #96). The dtypes a copy converts between: those of the scalar evaluator's
casts (#1296). -/
def castDType : TileDType → Bool
  | .fp32 | .fp16 | .bf16 => true
  | _ => false

/-- Frozen (A5.2, #96). The dtypes of a copy: one dtype and one integer width on both sides,
or two dtypes of `castDType`. -/
def copyDTypes (src dst : Region) : Bool :=
  (src.dtype == dst.dtype && src.int64 == dst.int64) || (castDType src.dtype && castDType dst.dtype)

/-- Frozen (A5.2, #96). The cell a copy writes into a buffer of dtype `dst` in `space` for a
source cell `x` of a buffer of dtype `src`. Between floating dtypes it is the TileLang store
`Expr.storeCell` (#1296) of the source value: rounded at `dst` and `⊥` stored as 0 in global
or shared memory; in a fragment the value is kept, and rounded at `dst` only when the dtype
changes. A cell of another dtype is copied unchanged. -/
def copyCell (R : RoundingModel) (space : Space) (src dst : TileDType) (x : MemCell) : MemCell :=
  match floatDType? src, floatDType? dst with
  | some s, some d => storeCell R space d s (readFloat s x)
  | _, _ => x

/-- Frozen (A5.2, #96). The loop of a copy into `dst`: every in-bounds index of `dst`'s extents that
are not 1, in row-major order. -/
def copyIndices (dst : Region) : List (List Nat) := indices (squeeze dst.extents)

/-- Frozen (A5.2, #96). The precondition of a copy, as a decidable test (see the module docstring). -/
def copyAdmits (agent : Agent) (src dst : Region) : Bool :=
  (match agent.cta? with
    | some c => copySpace c src.base.space && copySpace c dst.base.space
    | none => false) &&
  copyDTypes src dst &&
  (src.extents == dst.extents ||
    (src.axes.length != dst.axes.length && squeeze src.extents == squeeze dst.extents)) &&
  (!(isFragment src.base.space && isFragment dst.base.space) || src.layout == dst.layout) &&
  src.addrs.all (fun p => !dst.addrs.contains p) &&
  decide ((copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup

/-- Frozen (A5.2, #96). The contract of `T.copy(src, dst)` on resolved regions, with the
rounding model `R`: element `j` of the copy loop writes the `copyCell` of the source cell at
`expand src.extents j` into the destination cell at `expand dst.extents j`. It reads the source
cells. -/
def copyContract (R : RoundingModel) (agent : Agent) (src dst : Region) : Contract :=
  Contract.update agent (copyAdmits agent src dst = true) src.cells (copyIndices dst)
    (fun j => dst.addrAt (expand dst.extents j))
    (fun σ j => copyCell R dst.base.space src.dtype dst.dtype
      (σ.cell (src.addrAt (expand src.extents j))))

private theorem admits_spec {agent : Agent} {src dst : Region}
    (h : copyAdmits agent src dst = true) :
    (∃ c, agent.cta? = some c ∧ copySpace c src.base.space = true ∧
      copySpace c dst.base.space = true) ∧
    copyDTypes src dst = true ∧
    (src.extents = dst.extents ∨
      (src.axes.length ≠ dst.axes.length ∧ squeeze src.extents = squeeze dst.extents)) ∧
    (isFragment src.base.space = true → isFragment dst.base.space = true →
      src.layout = dst.layout) ∧
    (∀ p ∈ src.addrs, p ∉ dst.addrs) ∧
    ((copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup := by
  unfold copyAdmits at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨hsp, hty⟩, hsh⟩, hfr⟩, hdis⟩, hnd⟩ := h
  refine ⟨?_, by simpa using hty, by simpa using hsh, fun hs hd => by simpa [hs, hd] using hfr,
    fun p hp hq => ?_, by simpa using hnd⟩
  · cases hc : agent.cta? with
    | none => simp [hc] at hsp
    | some c => rw [hc] at hsp; simp only [Bool.and_eq_true] at hsp; exact ⟨c, rfl, hsp⟩
  · have := List.all_eq_true.1 hdis p hp
    simp_all

private theorem copySpace_visible {agent : Agent} {c : Cta} (ha : agent.cta? = some c)
    {p : Addr} (h : copySpace c p.space = true) : ViewName.Visible agent p := by
  rw [ViewName.visible_iff_accessible]
  cases hs : p.space with
  | global r => exact accessible_global _ _
  | shared c' | fragment c' =>
    rw [hs] at h
    simp only [copySpace, beq_iff_eq] at h
    subst h
    cases agent <;> simp_all [Accessible, Agent.within, Agent.cta?]
  | _ => rw [hs] at h; simp [copySpace] at h

/-- Signed (A5.2, #96). The copy contract has sound footprints. -/
theorem copyContract_sound (R : RoundingModel) (agent : Agent) (src dst : Region) :
    (copyContract R agent src dst).Sound := by
  refine Contract.update_sound fun h => ?_
  obtain ⟨⟨c, hc, -, hd⟩, -, hsh, -, -, hnd⟩ := admits_spec h
  refine ⟨⟨c, hc⟩, fun j _ => copySpace_visible hc hd, hnd, fun σ₁ σ₂ hag j hj => ?_⟩
  refine congrArg (copyCell R dst.base.space src.dtype dst.dtype) (hag _ ?_)
  rw [mem_cells, Region.addrs]
  refine List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand ?_), rfl⟩
  have hj := mem_indices.1 hj
  rcases hsh with hsh | ⟨-, hsh⟩
  · rwa [hsh]
  · rwa [hsh]

/-- Signed (A5.2, #96). A copy writes only cells of the destination. -/
theorem copyContract_writes_subset (R : RoundingModel) (agent : Agent) (src dst : Region)
    (σ : DistState) : (copyContract R agent src dst).writes σ ⊆ dst.cells := by
  intro p hp
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
  rw [mem_cells, Region.addrs]
  exact List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand (mem_indices.1 hj)), rfl⟩

/-- Signed (A5.2, #96). A copy succeeds exactly when its precondition holds. -/
theorem copyContract_run_isSome (R : RoundingModel) (agent : Agent) (src dst : Region)
    (σ : DistState) : ((copyContract R agent src dst).run σ).isSome = copyAdmits agent src dst := by
  cases h : copyAdmits agent src dst <;>
    simp [Contract.run, copyContract, Contract.update, h]

/-- Signed (A5.2, #96). After a copy, element `j` of the copy loop of the destination holds
the `copyCell` of the source cell of element `j`: the destination cell at `expand dst.extents j`
holds the store of the source cell at `expand src.extents j`. This is the read statement for
copies that drop or add axes of extent 1 (#95, S3). -/
theorem copyContract_read_expand {R : RoundingModel} (agent : Agent) {src dst : Region}
    {σ σ' : DistState} (h : (copyContract R agent src dst).run σ = some σ') {j : List Nat}
    (hj : inBounds j (squeeze dst.extents) = true) :
    σ'.cell (dst.addrAt (expand dst.extents j)) =
      copyCell R dst.base.space src.dtype dst.dtype (σ.cell (src.addrAt (expand src.extents j))) := by
  have hpre := ((Contract.run_eq_some_iff _).1 h).1
  obtain ⟨-, -, -, -, -, hnd⟩ := admits_spec hpre
  exact Contract.update_read h hnd (mem_indices.2 hj)

/-- The read at one index of two regions of equal extents. -/
private theorem read_at {R : RoundingModel} {agent : Agent} {src dst : Region}
    {σ σ' : DistState} (h : (copyContract R agent src dst).run σ = some σ')
    {idx : List Nat} {s d : Region}
    (hs : src.select (idx.map fun i => .point (Int.ofNat i)) = .ok s)
    (hd : dst.select (idx.map fun i => .point (Int.ofNat i)) = .ok d) :
    σ'.cell d.base = copyCell R dst.base.space src.dtype dst.dtype (σ.cell s.base) := by
  have hpre := ((Contract.run_eq_some_iff _).1 h).1
  obtain ⟨-, -, hsh, -, -, -⟩ := admits_spec hpre
  obtain ⟨hbs, rfl⟩ := select_points.1 hs
  obtain ⟨hbd, rfl⟩ := select_points.1 hd
  have hext : src.extents = dst.extents := by
    rcases hsh with hsh | ⟨hlen, -⟩
    · exact hsh
    · exfalso; apply hlen
      have h₁ := inBounds_length hbs
      have h₂ := inBounds_length hbd
      simp only [Region.extents, List.length_map] at h₁ h₂
      omega
  obtain ⟨hj, he⟩ := squeezeIdx_spec hbd
  have he' : expand src.extents (squeezeIdx dst.extents idx) = idx := by rw [hext]; exact he
  have hr := copyContract_read_expand agent h hj
  rw [he, he'] at hr
  exact hr

/-- A fragment keeps a cell of its own dtype, and a cell that is not floating is copied as is. -/
private theorem copyCell_same (R : RoundingModel) {space : Space} {t : TileDType}
    (hsp : isFragment space = true ∨ floatDType? t = none) (v : Triton.TileCarrier t) :
    copyCell R space t t ⟨t, v⟩ = ⟨t, v⟩ := by
  unfold copyCell
  rcases hsp with hf | hn
  · obtain ⟨c, rfl⟩ : ∃ c, space = .fragment c := by
      cases space <;> simp_all [isFragment]
    cases t <;>
      simp [floatDType?, readFloat, Expr.storeCell, MemCell.readAs, MemCell.of,
        FloatDType.ofWithBot, FloatDType.toWithBot]
  · rw [hn]

/-- Signed (A5.2, #96). After a copy between regions of one dtype into a fragment, or of a
dtype that is not floating, each element of the destination holds the element of the source at
the same index, when the source cell holds the source dtype. The staged statement of #95,
restated for O3 (ii): a global or shared destination of a floating dtype rounds
(`copyContract_read_store`). -/
theorem copyContract_read (R : RoundingModel) (agent : Agent) {src dst : Expr.Region}
    (hty : src.dtype = dst.dtype)
    (hdst : isFragment dst.base.space = true ∨ floatDType? dst.dtype = none)
    {σ σ' : DistState} (h : (copyContract R agent src dst).run σ = some σ')
    {idx : List Nat} {s d : Expr.Region}
    (hs : src.select (idx.map fun i => .point (Int.ofNat i)) = .ok s)
    (hd : dst.select (idx.map fun i => .point (Int.ofNat i)) = .ok d)
    (hcell : (σ.cell s.base).1 = src.dtype) :
    σ'.cell d.base = σ.cell s.base := by
  rw [read_at h hs hd, ← hty]
  rw [← hty] at hdst
  generalize σ.cell s.base = x at hcell ⊢
  obtain ⟨t, v⟩ := x
  dsimp only at hcell
  subst hcell
  exact copyCell_same R hdst v

/-- Signed (A5.2, #96). After a copy between floating dtypes `s` and `d` into global or
shared memory, each element of the destination holds the source value at the same index
(`readFloat s`), with `⊥` stored as 0, rounded at `d` (O3 (ii): the TileLang store of #1296). -/
theorem copyContract_read_store (R : RoundingModel) (agent : Agent) {src dst : Expr.Region}
    {sf df : FloatDType} (hsf : floatDType? src.dtype = some sf) (hdf : floatDType? dst.dtype = some df)
    (hdst : isFragment dst.base.space = false)
    {σ σ' : DistState} (h : (copyContract R agent src dst).run σ = some σ')
    {idx : List Nat} {s d : Expr.Region}
    (hs : src.select (idx.map fun i => .point (Int.ofNat i)) = .ok s)
    (hd : dst.select (idx.map fun i => .point (Int.ofNat i)) = .ok d) :
    σ'.cell d.base = floatCell df (some (R.round df ((readFloat sf (σ.cell s.base)).unbotD 0))) := by
  have hpre := ((Contract.run_eq_some_iff _).1 h).1
  obtain ⟨⟨c, -, -, hsp⟩, -⟩ := admits_spec hpre
  rw [read_at h hs hd]
  unfold copyCell
  rw [hsf, hdf]
  cases hds : dst.base.space <;> rw [hds] at hsp hdst <;> simp [copySpace, isFragment] at hsp hdst <;>
    cases df <;>
      simp [Expr.storeCell, floatCell, RoundingModel.storeValue, FloatDType.storeValue,
        FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]

/-- Signed (A5.2, #96). After a copy into a fragment that converts from floating dtype `s`
to floating dtype `d`, each element of the destination holds the source value at the same
index (`readFloat s`), rounded at `d`; `⊥` stays `⊥` (Q96-1 (b): the cast of #1296). This is
the pinned FA root's `T.copy(acc_s, acc_s_cast)`. -/
theorem copyContract_read_cast (R : RoundingModel) (agent : Agent) {src dst : Expr.Region}
    {sf df : FloatDType} (hsf : floatDType? src.dtype = some sf) (hdf : floatDType? dst.dtype = some df)
    (hty : src.dtype ≠ dst.dtype) (hdst : isFragment dst.base.space = true)
    {σ σ' : DistState} (h : (copyContract R agent src dst).run σ = some σ')
    {idx : List Nat} {s d : Expr.Region}
    (hs : src.select (idx.map fun i => .point (Int.ofNat i)) = .ok s)
    (hd : dst.select (idx.map fun i => .point (Int.ofNat i)) = .ok d) :
    σ'.cell d.base = floatCell df (R.roundW df (readFloat sf (σ.cell s.base))) := by
  have hpre := ((Contract.run_eq_some_iff _).1 h).1
  obtain ⟨-, hdt, -⟩ := admits_spec hpre
  rw [read_at h hs hd]
  unfold copyCell
  rw [hsf, hdf]
  cases hds : dst.base.space <;> rw [hds] at hdst <;> simp [isFragment] at hdst
  unfold copyDTypes at hdt
  cases hS : src.dtype <;> cases hD : dst.dtype <;> rw [hS, hD] at hdt hty <;>
    rw [hS] at hsf <;> rw [hD] at hdf <;>
    simp [castDType, floatDType?] at hdt hty hsf hdf <;> subst hsf <;> subst hdf <;>
    simp [Expr.storeCell, floatCell]

/-- Signed (A5.2, #96). A copy whose source and destination share a cell fails. -/
theorem copyContract_overlap_fails (R : RoundingModel) (agent : Agent) {src dst : Region}
    (h : (src.cells ∩ dst.cells).Nonempty) (σ : DistState) :
    (copyContract R agent src dst).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, -, -, hdis, -⟩ := admits_spec hpre
  obtain ⟨p, hs, hd⟩ := h
  exact hdis p (mem_cells.1 hs) (mem_cells.1 hd)

/-- Signed (A5.2, #96). A fragment-to-fragment copy whose regions have different layouts
(axes) fails until A5.4 (#98) reports. The model has no thread layout of a fragment: its
layout here is the region's axes, so a fragment copy with equal axes is admitted on the
logical model, and A5.4's GPU batch decides thread-layout differences. -/
theorem copyContract_fragment_layout_fails (R : RoundingModel) (agent : Agent) {src dst : Region} {c c' : Cta}
    (hs : src.base.space = .fragment c) (hd : dst.base.space = .fragment c')
    (h : src.axes ≠ dst.axes) (σ : DistState) :
    (copyContract R agent src dst).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, -, hfr, -, -⟩ := admits_spec hpre
  apply h
  have hl := hfr (by simp [hs, isFragment]) (by simp [hd, isFragment])
  unfold Region.layout at hl
  exact List.map_injective_iff.2 (fun a b hab => by
    cases a; cases b; simp only [Prod.mk.injEq] at hab; simp [hab]) hl

/-- Signed (A5.2, #96). A copy between dtypes that `copyDTypes` rejects fails: a conversion
other than between `float32`, `float16` and `bfloat16`, or between integer widths. -/
theorem copyContract_dtype_fails (R : RoundingModel) (agent : Agent) {src dst : Region}
    (h : copyDTypes src dst = false) (σ : DistState) : (copyContract R agent src dst).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  simp [(admits_spec hpre).2.1] at h

/-- Signed (A5.2, #96). A copy run by a whole rank, or reading or writing outside global
memory of the agent's rank and the shared memory and fragments of the agent's CTA, fails. -/
theorem copyContract_space_fails (R : RoundingModel) (agent : Agent) {src dst : Region}
    (h : ∀ c, agent.cta? = some c →
      copySpace c src.base.space = false ∨ copySpace c dst.base.space = false)
    (σ : DistState) : (copyContract R agent src dst).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨⟨c, hc, hs, hd⟩, -⟩ := admits_spec hpre
  rcases h c hc with h | h <;> simp_all

end Ops
end VeriTile.TileLang
