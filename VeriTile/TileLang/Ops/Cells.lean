import VeriTile.TileLang.Ops.Write

/-! A5.2 (#96) and A5.3 (#97). Element indices of a region and contracts that update cells.

Signed with A5.3 by the owner on 2026-12-18 (#97, owner list 48 item 3): the four theorems
whose docstrings begin "Signed" (`select_points`, `mem_cells`, `Contract.update_sound` and
`Contract.update_read`), and through their definition closure the definitions whose
docstrings begin "Frozen". Not signed: `Region.isDense`, the `Region.isFull` and
`denseAxes_extents` lemmas and the other helpers; A5.2 (#96) signs its own rows over the same
helpers.

`Expr.Region.select` with one point subscript per axis reaches the element at
`Region.addrAt`: the base offset plus each index times its axis stride, for an index inside
the extents (`Expr.select_points`). So the cells of a region (`Region.cells`) are the
addresses of its in-bounds indices, which `Region.addrs` lists in row-major order.

`Ops.Contract.update` is a contract whose effect rewrites cells only: each index `j` of a list
writes `val σ j` into the cell `dst j`. `Contract.update_sound` proves it sound when the
written cells are distinct, visible to a CTA, group or thread, and each written value depends
only on the read footprint. -/
namespace VeriTile.TileLang
open Lean VeriTile.Dist
open VeriTile.Triton (BlockState MemCell)

namespace Expr

/-- Frozen (A5.3, #97). An index lies inside the extents: one coordinate per axis, each below its
extent. -/
def inBounds : List Nat → List Nat → Bool
  | [], [] => true
  | i :: is, n :: ns => decide (i < n) && inBounds is ns
  | _, _ => false

/-- Frozen (A5.3, #97). The element offset of an index: each coordinate times its axis stride. -/
def offsetOf : List Nat → List Axis → Nat
  | i :: is, ax :: axs => i * ax.stride + offsetOf is axs
  | _, _ => 0

-- `indices` and `Region.extents` are A5.5's, in `VeriTile.TileLang.Ops.Write`.

/-- Frozen (A5.3, #97). The address of the element of `r` at `idx`. -/
def Region.addrAt (r : Region) (idx : List Nat) : Addr :=
  { r.base with offset := r.base.offset + offsetOf idx r.axes }

/-- Frozen (A5.3, #97). The address of every element of `r`, in row-major order. -/
def Region.addrs (r : Region) : List Addr := (indices r.extents).map r.addrAt

/-- Frozen (A5.3, #97). The layout of a region in the model: the extent and stride of each axis. -/
def Region.layout (r : Region) : List (Nat × Nat) := r.axes.map fun ax => (ax.extent, ax.stride)

/-- UNSIGNED. A dense region at offset 0: its axes are the row-major dense axes of its extents,
as `T.alloc_fragment` and `T.alloc_shared` make them. The model has no allocation size, so a
slice `X[0:k, :]` of the first axis of a dense allocation is also dense at offset 0. -/
def Region.isDense (r : Region) : Bool :=
  r.base.offset == 0 && r.layout == (denseAxes r.extents).map fun ax => (ax.extent, ax.stride)

/-- Frozen (A5.3, #97). Exact full-region check against an allocated buffer shape (`is_full_region`,
`tilelang/utils/language.py:528`): offset 0 and axes equal to the dense row-major axes of
`allocShape`. Unlike `Region.isDense`, a prefix slice `X[0:k, :]` with `k < allocShape[0]`
returns `false`. -/
def Region.isFull (allocShape : List Nat) (r : Region) : Bool :=
  r.base.offset == 0 && r.layout == (denseAxes allocShape).map fun ax => (ax.extent, ax.stride)

/-- UNSIGNED. The extents of `denseAxes shape` recover `shape`. -/
theorem denseAxes_extents (shape : List Nat) : (denseAxes shape).map (·.extent) = shape := by
  induction shape with
  | nil => rfl
  | cons n ns ih => simp [denseAxes, ih]

/-- UNSIGNED. Specification of `Region.isFull`: zero offset and dense row-major layout of
`allocShape`. -/
theorem Region.isFull_iff {allocShape : List Nat} {r : Region} :
    r.isFull allocShape = true ↔
      r.base.offset = 0 ∧ r.layout = (denseAxes allocShape).map fun ax => (ax.extent, ax.stride) := by
  simp [Region.isFull]

/-- UNSIGNED. A full region of `allocShape` has extents equal to `allocShape`. -/
theorem Region.extents_of_isFull {allocShape : List Nat} {r : Region}
    (h : r.isFull allocShape = true) : r.extents = allocShape := by
  have hl := (Region.isFull_iff.1 h).2
  have := congrArg (List.map Prod.fst) hl
  simpa [Region.layout, Region.extents, List.map_map, Function.comp_def, denseAxes_extents] using this

/-- UNSIGNED. Every full region is dense at offset 0. -/
theorem Region.isFull_implies_isDense {allocShape : List Nat} {r : Region}
    (h : r.isFull allocShape = true) : r.isDense = true := by
  have he := Region.extents_of_isFull h
  obtain ⟨ho, hl⟩ := Region.isFull_iff.1 h
  simp [Region.isDense, ho, hl, he]

/-- UNSIGNED. A dense region at offset 0 is full with respect to its own extents. -/
theorem Region.isFull_self_of_isDense {r : Region} (h : r.isDense = true) :
    r.isFull r.extents = true := by
  simpa [Region.isFull, Region.isDense] using h

theorem mem_indices {idx ns : List Nat} : idx ∈ indices ns ↔ inBounds idx ns = true := by
  induction ns generalizing idx with
  | nil => cases idx <;> simp [indices, inBounds]
  | cons n ns ih =>
    cases idx with
    | nil => simp [indices, inBounds]
    | cons i is => simp [indices, inBounds, ih, and_comm]

theorem inBounds_length {idx ns : List Nat} (h : inBounds idx ns = true) :
    idx.length = ns.length := by
  induction ns generalizing idx with
  | nil => cases idx <;> simp_all [inBounds]
  | cons n ns ih =>
    cases idx with
    | nil => simp [inBounds] at h
    | cons i is => simp only [inBounds, Bool.and_eq_true] at h; simp [ih h.2]

private theorem select_cons_point (v : Region) (ax : Axis) (axs : List Axis) (i : Nat)
    (rest : List Nat) (hv : v.axes = ax :: axs) (hi : i < ax.extent) :
    v.select (Subscript.point (Int.ofNat i) :: rest.map fun j => .point (Int.ofNat j)) =
      ({ v with base := { v.base with offset := v.base.offset + i * ax.stride },
                axes := axs } : Region).select (rest.map fun j => .point (Int.ofNat j)) := by
  have hi' : (i : Int) < ax.extent := by exact_mod_cast hi
  simp [Region.select, hv, List.forIn_cons, hi']

/-- The element `idx` of `v` as a region of rank 0. -/
private def elemOf (v : Region) (idx : List Nat) : Region :=
  { v with base := v.addrAt idx, axes := [] }

private theorem select_nil (v : Region) (hv : v.axes = []) :
    (v.select []).toOption = some (elemOf v []) := by
  simp [Region.select, hv, elemOf, Region.addrAt, offsetOf]
  rfl

private theorem select_rank (v : Region) (subs : List Subscript)
    (h : subs.length ≠ v.axes.length) : (v.select subs).toOption = none := by
  simp [Region.select, h]
  rfl

private theorem select_cons_out (v : Region) (ax : Axis) (axs : List Axis) (i : Nat)
    (rest : List Nat) (hv : v.axes = ax :: axs) (hi : ¬ i < ax.extent) :
    (v.select (Subscript.point (Int.ofNat i) :: rest.map fun j => .point (Int.ofNat j))).toOption =
      none := by
  have hi' : ¬ ((i : Int) < ax.extent) := by exact_mod_cast hi
  simp [Region.select, hv, List.forIn_cons, hi']
  split <;> rfl

private theorem inBounds_cons_false {i : Nat} {rest : List Nat} {n : Nat} {ns : List Nat}
    (h : rest.length ≠ ns.length) : inBounds (i :: rest) (n :: ns) = false := by
  cases hb : inBounds (i :: rest) (n :: ns)
  · rfl
  · exact absurd (by simpa using inBounds_length hb) h

private theorem select_points_opt (idx : List Nat) :
    ∀ v : Region, (v.select (idx.map fun i => .point (Int.ofNat i))).toOption =
      if inBounds idx v.extents then some (elemOf v idx) else none := by
  induction idx with
  | nil =>
    intro v
    cases hv : v.axes with
    | nil => rw [List.map_nil, select_nil v hv]; simp [Region.extents, hv, inBounds]
    | cons ax axs =>
      rw [List.map_nil, select_rank v [] (by simp [hv])]
      simp [Region.extents, hv, inBounds]
  | cons i rest ih =>
    intro v
    cases hv : v.axes with
    | nil =>
      rw [select_rank v ((i :: rest).map fun i => .point (Int.ofNat i)) (by simp [hv])]
      simp [Region.extents, hv, inBounds]
    | cons ax axs =>
      by_cases hlen : rest.length = axs.length
      · by_cases hi : i < ax.extent
        · rw [List.map_cons, select_cons_point v ax axs i rest hv hi, ih]
          simp [Region.extents, hv, inBounds, hi, elemOf, Region.addrAt, offsetOf, Nat.add_assoc]
        · rw [List.map_cons, select_cons_out v ax axs i rest hv hi]
          simp [Region.extents, hv, inBounds, hi]
      · rw [select_rank v ((i :: rest).map fun i => .point (Int.ofNat i)) (by simp [hv, hlen])]
        have : inBounds (i :: rest) v.extents = false := by
          simp only [Region.extents, hv, List.map_cons]
          exact inBounds_cons_false (by simpa using hlen)
        simp [this]

/-- Signed (A5.3, #97). A selection with one point subscript per axis succeeds exactly for an
in-bounds index, and reaches the element at `Region.addrAt`. -/
theorem select_points {v d : Region} {idx : List Nat} :
    v.select (idx.map fun i => .point (Int.ofNat i)) = .ok d ↔
      inBounds idx v.extents = true ∧
        d = { v with base := v.addrAt idx, axes := [] } := by
  have h := select_points_opt idx v
  cases hs : v.select (idx.map fun i => .point (Int.ofNat i)) with
  | error e =>
    rw [hs] at h
    cases hb : inBounds idx v.extents <;> simp_all [Except.toOption]
  | ok d' =>
    rw [hs] at h
    cases hb : inBounds idx v.extents
    · simp_all [Except.toOption]
    · simp only [hb, ↓reduceIte, Except.toOption, Option.some.injEq] at h
      subst h
      simp only [Except.ok.injEq, true_and, elemOf]
      exact eq_comm

/-- Signed (A5.3, #97). The cells of a region are the addresses of its in-bounds indices. -/
theorem mem_cells {r : Region} {p : Addr} : p ∈ r.cells ↔ p ∈ r.addrs := by
  simp only [Region.cells, Set.mem_setOf_eq, Region.addrs, List.mem_map, mem_indices]
  constructor
  · rintro ⟨idx, d, h, rfl⟩
    obtain ⟨hb, rfl⟩ := select_points.1 h
    exact ⟨idx, hb, rfl⟩
  · rintro ⟨idx, hb, rfl⟩
    exact ⟨idx, _, select_points.2 ⟨hb, rfl⟩, rfl⟩

theorem addrAt_space (r : Region) (idx : List Nat) : (r.addrAt idx).space = r.base.space := rfl

theorem space_of_mem_addrs {r : Region} {p : Addr} (h : p ∈ r.addrs) :
    p.space = r.base.space := by
  obtain ⟨_, _, rfl⟩ := List.mem_map.1 h
  rfl

end Expr

namespace Ops

/-- Frozen (A5.3, #97). The value of cell `p` after writing `val j` into `dst j` for each `j`
of `js`; the first `j` whose destination is `p` decides, and a cell no `j` writes keeps `old p`. -/
def writeAt {ι : Type} (js : List ι) (dst : ι → Addr) (val : ι → MemCell)
    (old : Addr → MemCell) (p : Addr) : MemCell :=
  match js.find? (fun j => dst j == p) with
  | some j => val j
  | none => old p

theorem writeAt_of_not_mem {ι : Type} {js : List ι} {dst : ι → Addr} (val : ι → MemCell)
    (old : Addr → MemCell) {p : Addr} (h : p ∉ js.map dst) : writeAt js dst val old p = old p := by
  unfold writeAt
  cases hf : js.find? (fun j => dst j == p) with
  | none => rfl
  | some j =>
    have hj := List.mem_of_find?_eq_some hf
    have hp := List.find?_some hf
    exact absurd (List.mem_map.2 ⟨j, hj, by simpa using hp⟩) h

theorem writeAt_dst {ι : Type} {js : List ι} {dst : ι → Addr} (val : ι → MemCell)
    (old : Addr → MemCell) (hnd : (js.map dst).Nodup) {j : ι} (hj : j ∈ js) :
    writeAt js dst val old (dst j) = val j := by
  unfold writeAt
  cases hf : js.find? (fun k => dst k == dst j) with
  | none =>
    have := List.find?_eq_none.1 hf j hj
    simp at this
  | some k =>
    have hk := List.mem_of_find?_eq_some hf
    have he : dst k = dst j := by simpa using List.find?_some hf
    have : k = j := List.inj_on_of_nodup_map hnd hk hj he
    simp [this]

theorem writeAt_congr {ι : Type} {js : List ι} {dst : ι → Addr} {val₁ val₂ : ι → MemCell}
    (old₁ old₂ : Addr → MemCell) (hv : ∀ j ∈ js, val₁ j = val₂ j) {p : Addr}
    (hp : p ∈ js.map dst) : writeAt js dst val₁ old₁ p = writeAt js dst val₂ old₂ p := by
  unfold writeAt
  cases hf : js.find? (fun j => dst j == p) with
  | none =>
    obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
    have := List.find?_eq_none.1 hf j hj
    simp at this
  | some j => exact hv j (List.mem_of_find?_eq_some hf)

/-- Frozen (A5.3, #97). A contract with a state-independent precondition whose effect writes
`val σ j` into the cell `dst j` for each `j` of `js` and changes nothing else. Its
footprints are `reads` and the written cells. -/
def Contract.update {ι : Type} (agent : Agent) (pre : Prop) [Decidable pre] (reads : Set Addr)
    (js : List ι) (dst : ι → Addr) (val : DistState → ι → MemCell) : Contract where
  agent := agent
  pre _ := pre
  reads _ := reads
  writes _ := {p | p ∈ js.map dst}
  effect σ := { σ with cell := writeAt js dst (val σ) σ.cell }

private theorem withMem_eq_iff {x y : BlockState} :
    { x with mem := y.mem } = y ↔
      x.regs = y.regs ∧ x.pids = y.pids ∧ x.undef = y.undef ∧ x.numPids = y.numPids := by
  cases x; cases y; simp

private theorem sameLocal_cells {a : Agent} {σ₁ σ₂ : DistState} (c₁ c₂ : Addr → MemCell)
    (h : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a { σ₁ with cell := c₁ } { σ₂ with cell := c₂ } := by
  unfold DistState.SameLocal at *
  rw [withMem_eq_iff] at *
  cases a <;> exact h

private theorem state_ext {σ τ : DistState} (hn : σ.numRanks = τ.numRanks)
    (hc : σ.cell = τ.cell) (hx : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ
  simp only at hn hc hx
  subst hn hc hx
  rfl

/-- Rewriting cells that agent `a` sees is a write back of `a`'s view. -/
private theorem setView_cells {a : Agent} {c : Cta} (ha : a.cta? = some c) (σ : DistState)
    (cell : Addr → MemCell) (hv : ∀ p, ¬ ViewName.Visible a p → cell p = σ.cell p) :
    σ.setView a ({ σ with cell := cell }.view a) = { σ with cell := cell } := by
  conv => rhs; rw [← DistState.setView_view { σ with cell := cell } a]
  apply state_ext
  · cases a <;> rfl
  · funext p
    rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
    by_cases hp : ViewName.Visible a p
    · rw [DistState.cell_setSubView_of_visible _ ha _ _ hp,
        DistState.cell_setSubView_of_visible _ ha _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
        DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
      exact (hv p hp).symm
  · cases a <;> rfl

/-- Signed (A5.3, #97). An update contract is sound when, under its precondition, its agent is
a CTA, group or thread that sees every written cell, the written cells are distinct, and each
written value depends only on the cells of `reads`. -/
theorem Contract.update_sound {ι : Type} {agent : Agent} {pre : Prop} [Decidable pre]
    {reads : Set Addr} {js : List ι} {dst : ι → Addr} {val : DistState → ι → MemCell}
    (h : pre → (∃ c, agent.cta? = some c) ∧ (∀ j ∈ js, ViewName.Visible agent (dst j)) ∧
      (js.map dst).Nodup ∧
      ∀ σ₁ σ₂, DistState.AgreesOn reads σ₁ σ₂ → ∀ j ∈ js, val σ₁ j = val σ₂ j) :
    (Contract.update agent pre reads js dst val).Sound where
  frame σ σ' hr p hp := by
    obtain ⟨-, rfl⟩ := (Contract.run_eq_some_iff _).1 hr
    exact writeAt_of_not_mem _ _ hp
  confined σ σ' hr := by
    obtain ⟨hpre, rfl⟩ := (Contract.run_eq_some_iff _).1 hr
    obtain ⟨⟨c, hc⟩, hvis, -, -⟩ := h hpre
    refine ⟨⟨_, (setView_cells hc σ _ fun p hp => writeAt_of_not_mem _ _ fun hm => ?_).symm⟩,
      fun b _ _ => sameLocal_cells σ.cell _ (by cases b <;> rfl)⟩
    obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hm
    exact hp (hvis j hj)
  reads_determine σ₁ σ₂ hag hl := by
    refine ⟨rfl, rfl, fun σ₁' hr => ?_⟩
    obtain ⟨hpre, rfl⟩ := (Contract.run_eq_some_iff _).1 hr
    obtain ⟨-, -, -, hval⟩ := h hpre
    refine ⟨_, Contract.run_eq_some_of_pre _ hpre, fun p hp => ?_, sameLocal_cells _ _ hl⟩
    exact writeAt_congr _ _ (hval σ₁ σ₂ hag) hp

/-- Signed (A5.3, #97). After a successful update, the cell `dst j` holds `val σ j`. -/
theorem Contract.update_read {ι : Type} {agent : Agent} {pre : Prop} [Decidable pre]
    {reads : Set Addr} {js : List ι} {dst : ι → Addr} {val : DistState → ι → MemCell}
    {σ σ' : DistState} (hr : (Contract.update agent pre reads js dst val).run σ = some σ')
    (hnd : (js.map dst).Nodup) {j : ι} (hj : j ∈ js) : σ'.cell (dst j) = val σ j := by
  obtain ⟨-, rfl⟩ := (Contract.run_eq_some_iff _).1 hr
  exact writeAt_dst _ _ hnd hj

end Ops
end VeriTile.TileLang
