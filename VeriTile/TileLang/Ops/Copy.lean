import VeriTile.TileLang.Ops.Cells

/-! A5.2 (#96). The contract of `T.copy` across spaces.

UNSIGNED: the declarations of this file await the A5.2 sign-off (#96, owner decision of
2026-12-10 on #95: S1 (a), S3 (a), P95-2 (b)).

`copyContract agent src dst` copies the region `src` into the region `dst` as one CTA, group
or thread (`agent`). It follows the pinned lowering of `T.copy` (`src/op/copy.cc`,
`CopyNode::MakeIterVars` and `CopyNode::MakeIndices`): the loop runs over the extents that are
not 1 of the side at the lower memory level (fragment below shared below global; the source on
a tie; `copy.cc:336-349`, loop variables at `:413-422`). `copyAdmits` requires both sides to
have the same extents that are not 1, so the model loops over the destination's (`squeeze`).
Each side places the loop index on its own axes that are not 1, in order, with index 0 on an
axis of extent 1 (`expand`, `copy.cc:428-446`). Element `j` of the loop copies the source
cell at `expand src.extents j` into the destination cell at `expand dst.extents j`.

The precondition (`copyAdmits`) is conservative:
- spaces: both regions in global memory of the agent's rank, or in the shared memory or the
  fragments of the agent's CTA (`copySpace`); no peer-rank memory, which is a communication
  event, and no local, barrier or tensor memory;
- dtype: the same dtype on both sides. A copy that converts dtypes fails until its rounding
  convention is decided (#96, S3);
- shape: equal extents, or ranks that differ with equal extents once the axes of extent 1 are
  dropped. A copy of equal rank whose axes of extent 1 sit at different positions fails;
- a fragment-to-fragment copy needs the same layout on both sides: the model has no thread
  layout of a fragment, so its layout here is the extent and stride of each axis, and A5.4
  (#98) decides thread-layout differences;
- no cell is both a source cell and a destination cell, and the destination cells of the
  loop are distinct, so the loop's order does not matter.

A successful copy changes only the destination cells (`Contract.Sound.frame`), and each holds
the source cell's content unchanged (`copyContract_read_expand`, `copyContract_read`). -/
namespace VeriTile.TileLang
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell)

namespace Expr

/-- UNSIGNED. The extents that are not 1, in order. -/
def squeeze (ns : List Nat) : List Nat := ns.filter (· ≠ 1)

/-- UNSIGNED. Places the coordinates of `js` on the extents of `ns` that are not 1, in order,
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

/-- UNSIGNED. The spaces a copy of CTA `c`'s agents reads and writes: global memory of `c`'s
rank, and `c`'s shared memory and fragments. -/
def copySpace (c : Cta) : Space → Bool
  | .global r => r == c.rank
  | .shared c' | .fragment c' => c' == c
  | _ => false

/-- UNSIGNED. A fragment space. -/
def isFragment : Space → Bool
  | .fragment _ => true
  | _ => false

/-- UNSIGNED. The loop of a copy into `dst`: every in-bounds index of `dst`'s extents that
are not 1, in row-major order. -/
def copyIndices (dst : Region) : List (List Nat) := indices (squeeze dst.extents)

/-- UNSIGNED. The precondition of a copy, as a decidable test (see the module docstring). -/
def copyAdmits (agent : Agent) (src dst : Region) : Bool :=
  (match agent.cta? with
    | some c => copySpace c src.base.space && copySpace c dst.base.space
    | none => false) &&
  src.dtype == dst.dtype &&
  (src.extents == dst.extents ||
    (src.axes.length != dst.axes.length && squeeze src.extents == squeeze dst.extents)) &&
  (!(isFragment src.base.space && isFragment dst.base.space) || src.layout == dst.layout) &&
  src.addrs.all (fun p => !dst.addrs.contains p) &&
  decide ((copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup

/-- UNSIGNED. A5.2 (#96). The contract of `T.copy(src, dst)` on resolved regions: element `j`
of the copy loop writes the source cell at `expand src.extents j` into the destination cell at
`expand dst.extents j`. It reads the source cells. -/
def copyContract (agent : Agent) (src dst : Region) : Contract :=
  Contract.update agent (copyAdmits agent src dst = true) src.cells (copyIndices dst)
    (fun j => dst.addrAt (expand dst.extents j))
    (fun σ j => σ.cell (src.addrAt (expand src.extents j)))

private theorem admits_spec {agent : Agent} {src dst : Region}
    (h : copyAdmits agent src dst = true) :
    (∃ c, agent.cta? = some c ∧ copySpace c src.base.space = true ∧
      copySpace c dst.base.space = true) ∧
    src.dtype = dst.dtype ∧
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

/-- UNSIGNED. A5.2 (#96). The copy contract has sound footprints. -/
theorem copyContract_sound (agent : Agent) (src dst : Region) :
    (copyContract agent src dst).Sound := by
  refine Contract.update_sound fun h => ?_
  obtain ⟨⟨c, hc, -, hd⟩, -, hsh, -, -, hnd⟩ := admits_spec h
  refine ⟨⟨c, hc⟩, fun j _ => copySpace_visible hc hd, hnd, fun σ₁ σ₂ hag j hj => ?_⟩
  apply hag
  rw [mem_cells, Region.addrs]
  refine List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand ?_), rfl⟩
  have hj := mem_indices.1 hj
  rcases hsh with hsh | ⟨-, hsh⟩
  · rwa [hsh]
  · rwa [hsh]

/-- UNSIGNED. A5.2 (#96). A copy writes only cells of the destination. -/
theorem copyContract_writes_subset (agent : Agent) (src dst : Region) (σ : DistState) :
    (copyContract agent src dst).writes σ ⊆ dst.cells := by
  intro p hp
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
  rw [mem_cells, Region.addrs]
  exact List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand (mem_indices.1 hj)), rfl⟩

/-- UNSIGNED. A5.2 (#96). A copy succeeds exactly when its precondition holds. -/
theorem copyContract_run_isSome (agent : Agent) (src dst : Region) (σ : DistState) :
    ((copyContract agent src dst).run σ).isSome = copyAdmits agent src dst := by
  cases h : copyAdmits agent src dst <;>
    simp [Contract.run, copyContract, Contract.update, h]

/-- UNSIGNED. A5.2 (#96). After a copy, element `j` of the copy loop of the destination holds
the source cell of element `j`: the destination cell at `expand dst.extents j` holds the source
cell at `expand src.extents j`. This is the read statement for copies that drop or add axes of
extent 1 (#95, S3). -/
theorem copyContract_read_expand (agent : Agent) {src dst : Region} {σ σ' : DistState}
    (h : (copyContract agent src dst).run σ = some σ') {j : List Nat}
    (hj : inBounds j (squeeze dst.extents) = true) :
    σ'.cell (dst.addrAt (expand dst.extents j)) =
      σ.cell (src.addrAt (expand src.extents j)) := by
  have hpre := ((Contract.run_eq_some_iff _).1 h).1
  obtain ⟨-, -, -, -, -, hnd⟩ := admits_spec hpre
  exact Contract.update_read h hnd (mem_indices.2 hj)

-- `hty` is unused by the proof; the name keeps the statement text as staged on #95.
set_option linter.unusedVariables false in
/-- UNSIGNED. A5.2 (#96). After a copy between regions of one dtype, each element of the
destination holds the element of the source at the same index. -/
theorem copyContract_read (agent : Agent) {src dst : Expr.Region} (hty : src.dtype = dst.dtype)
    {σ σ' : DistState} (h : (copyContract agent src dst).run σ = some σ')
    {idx : List Nat} {s d : Expr.Region}
    (hs : src.select (idx.map fun i => .point (Int.ofNat i)) = .ok s)
    (hd : dst.select (idx.map fun i => .point (Int.ofNat i)) = .ok d) :
    σ'.cell d.base = σ.cell s.base := by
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

/-- UNSIGNED. A5.2 (#96). A copy whose source and destination share a cell fails. -/
theorem copyContract_overlap_fails (agent : Agent) {src dst : Region}
    (h : (src.cells ∩ dst.cells).Nonempty) (σ : DistState) :
    (copyContract agent src dst).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, -, -, hdis, -⟩ := admits_spec hpre
  obtain ⟨p, hs, hd⟩ := h
  exact hdis p (mem_cells.1 hs) (mem_cells.1 hd)

/-- UNSIGNED. A5.2 (#96). A fragment-to-fragment copy whose regions have different layouts
(axes) fails until A5.4 (#98) reports. The model has no thread layout of a fragment: its
layout here is the region's axes, so a fragment copy with equal axes is admitted on the
logical model, and A5.4's GPU batch decides thread-layout differences. -/
theorem copyContract_fragment_layout_fails (agent : Agent) {src dst : Region} {c c' : Cta}
    (hs : src.base.space = .fragment c) (hd : dst.base.space = .fragment c')
    (h : src.axes ≠ dst.axes) (σ : DistState) :
    (copyContract agent src dst).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨-, -, -, hfr, -, -⟩ := admits_spec hpre
  apply h
  have hl := hfr (by simp [hs, isFragment]) (by simp [hd, isFragment])
  unfold Region.layout at hl
  exact List.map_injective_iff.2 (fun a b hab => by
    cases a; cases b; simp only [Prod.mk.injEq] at hab; simp [hab]) hl

/-- UNSIGNED. A5.2 (#96). A copy between different dtypes fails: the rounding convention of a
converting copy is not decided yet (#96, S3). -/
theorem copyContract_dtype_fails (agent : Agent) {src dst : Region} (h : src.dtype ≠ dst.dtype)
    (σ : DistState) : (copyContract agent src dst).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  exact h (admits_spec hpre).2.1

/-- UNSIGNED. A5.2 (#96). A copy run by a whole rank, or reading or writing outside global
memory of the agent's rank and the shared memory and fragments of the agent's CTA, fails. -/
theorem copyContract_space_fails (agent : Agent) {src dst : Region}
    (h : ∀ c, agent.cta? = some c →
      copySpace c src.base.space = false ∨ copySpace c dst.base.space = false)
    (σ : DistState) : (copyContract agent src dst).run σ = none := by
  apply Contract.run_eq_none_of_not_pre
  intro hpre
  obtain ⟨⟨c, hc, hs, hd⟩, -⟩ := admits_spec hpre
  rcases h c hc with h | h <;> simp_all

end Ops
end VeriTile.TileLang
