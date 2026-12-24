import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.FillPartition

/-! F10c (#2804). The per-thread partition of `T.copy` between global buffers and between
shared buffers.

UNSIGNED. New statements beside A5.2: `copyContract` keeps its signed statements and stays the
tile-level contract of one CTA agent. Run per thread, it makes every thread of a CTA write every
destination cell, a write-write race that the pinned lowering does not have.

Pinned lowering (TileScale `9ba8a605`, the DeepEP pin):
- `CopyNode::GetCopyInst` (`src/op/copy.cc` L688–717) picks a bulk TMA copy only when one side is
  global and the other shared (`CheckBulkLoad`, `CheckBulkStore`, and their 1-D forms),
  `ldmatrix`/`stmatrix` only with a fragment side, and tensor-memory copies only with a
  `shared.tmem` side. A global-to-global or shared-to-shared copy is therefore `kNormal` on every
  target, and `CopyNode::Lower` runs `LowerNormalCopy` (L750–751).
- `LowerNormalCopy` (L758–797) builds `MakeSIMTLoop` (L281–327), one parallel loop per axis that is
  not 1 of the source (`MakeIterVars`, L132–226), fuses it row-major (`ParallelLoopFuser`,
  `src/transform/common/loop_fusion_utils.h` L179–219, `index_i = (f / stride_i) % extent_i`),
  and leaves it unchanged in `ParallelLoopTransformer::Substitute`, which collects fragment
  accesses only (`loop_parallel_transform_utils.h`). With no local side it runs
  `ParallelOp::InferLayout` at `kCommon`, `kStrict` and `kFree` and lowers with
  `LowerParallelLoop` (`src/transform/loop_partition.cc` L273–297), which is `PartitionLoop` on
  the loop layout.
- The parallel op indexes fragment buffers only (`src/op/parallel.cc` L169–189), so a copy with
  no fragment side has no source buffer, and `kFree` takes `ComputePlanCandidate` (L427–493 and
  L686–726): `PlanLoopPartition(root_, vector_size, T.thread_bounds)`, the partition of F10.

So thread `lo + (flat j / v) % n` copies loop element `j`, where `flat` is the row-major flattened
index over the destination's extents that are not 1 (equal to the flattened index over all its
extents, `flatIndex_expand`), `n` is the thread count of the range `[lo, lo + n)` and `v` the
planned vector width. As in F10, `lo`, `n` and `v` are parameters stated by each use (DL-134).

What is proved:
- each thread's contract is sound (`threadCopyContract_sound`); it reads only the source cells of
  its share;
- after a thread's share, each destination cell it owns holds the A5.2 `copyCell` of its source
  cell, and every other cell is unchanged (`threadCopyContract_read_at`,
  `threadCopyContract_frame`);
- two threads write no common cell (`threadCopy_writes_disjoint`);
- the threads of the range, run in any order and with repeats, end where the signed
  `copyContract` ends (`threadCopy_all`).

A copy between global and shared memory, one with a fragment or local side, and a copy with a
peer operand stay outside this file (DL-131, DL-133). -/
namespace VeriTile.TileLang.Ops
open Lean VeriTile.Dist Expr
open VeriTile.Triton (MemCell RoundingModel)

/-! ## The partition -/

/-- UNSIGNED. The space pairs whose copy is `kNormal` on every target with no fragment or local
side, so that the pinned lowering partitions it by `PlanLoopPartition`: global to global and shared
to shared (copy.cc L688–717). -/
def copyPartitionSpaces : Space → Space → Bool
  | .global _, .global _ | .shared _, .shared _ => true
  | _, _ => false

/-- UNSIGNED. The copy-loop elements that thread `t` of the range `[lo, lo + n)` copies, with
vector width `v`, in row-major order. -/
def copyShare (dst : Region) (lo n v t : Nat) : List (List Nat) :=
  (copyIndices dst).filter fun j => lo + fillOwner v n (flatIndex (squeeze dst.extents) j) == t

/-- UNSIGNED. The precondition of one thread's share of a copy: the A5.2 `copyAdmits`, a
global-to-global or shared-to-shared copy, and a thread agent inside the range `[lo, lo + n)`. -/
def ThreadCopyOk (agent : Agent) (src dst : Region) (lo n : Nat) : Prop :=
  copyAdmits agent src dst = true ∧ copyPartitionSpaces src.base.space dst.base.space = true ∧
    (agentThread? agent).any (fun t => lo ≤ t && t < lo + n) = true

instance (agent : Agent) (src dst : Region) (lo n : Nat) :
    Decidable (ThreadCopyOk agent src dst lo n) := by
  unfold ThreadCopyOk; infer_instance

/-- UNSIGNED. Thread `agent`'s share of `T.copy(src, dst)`: element `j` of its share writes the A5.2
`copyCell` of the source cell at `expand src.extents j` into the destination cell at
`expand dst.extents j`. It reads the source cells of its share. -/
def threadCopyContract (R : RoundingModel) (agent : Agent) (src dst : Region) (lo n v : Nat) :
    Contract :=
  Contract.update agent (ThreadCopyOk agent src dst lo n)
    {p | ∃ j ∈ copyShare dst lo n v ((agentThread? agent).getD 0),
      src.addrAt (expand src.extents j) = p}
    (copyShare dst lo n v ((agentThread? agent).getD 0))
    (fun j => dst.addrAt (expand dst.extents j))
    (fun σ j => copyCell R dst.base.space src.dtype dst.dtype
      (σ.cell (src.addrAt (expand src.extents j))))

/-! ## Index lemmas -/

private theorem foldl_expand (ns js : List Nat) (acc : Nat)
    (h : inBounds js (squeeze ns) = true) :
    ((expand ns js).zip ns).foldl (fun acc x => acc * x.2 + x.1) acc =
      (js.zip (squeeze ns)).foldl (fun acc x => acc * x.2 + x.1) acc := by
  induction ns generalizing js acc with
  | nil =>
    cases js with
    | nil => rfl
    | cons _ _ => simp [squeeze, inBounds] at h
  | cons n ns ih =>
    by_cases hn : n = 1
    · subst hn
      have h' : inBounds js (squeeze ns) = true := by simpa [squeeze] using h
      simpa [expand, squeeze] using ih js acc h'
    · have hs : squeeze (n :: ns) = n :: squeeze ns := by simp [squeeze, hn]
      rw [hs] at h
      cases js with
      | nil => simp [inBounds] at h
      | cons j js =>
        simp only [inBounds, Bool.and_eq_true] at h
        simp only [expand, hn, ↓reduceIte, List.headD_cons, List.tail_cons, List.zip_cons_cons,
          List.foldl_cons, hs]
        exact ih js _ h.2

/-- Flattening ignores the axes of extent 1: the flattened index of a copy-loop element over the
extents that are not 1 is the flattened index of its destination index over all extents. -/
theorem flatIndex_expand {ns js : List Nat} (h : inBounds js (squeeze ns) = true) :
    flatIndex ns (expand ns js) = flatIndex (squeeze ns) js :=
  foldl_expand ns js 0 h

theorem squeezeIdx_expand {ns js : List Nat} (h : inBounds js (squeeze ns) = true) :
    squeezeIdx ns (expand ns js) = js := by
  induction ns generalizing js with
  | nil =>
    cases js with
    | nil => rfl
    | cons _ _ => simp [squeeze, inBounds] at h
  | cons n ns ih =>
    by_cases hn : n = 1
    · subst hn
      simpa [expand, squeezeIdx] using ih (by simpa [squeeze] using h)
    · have hs : squeeze (n :: ns) = n :: squeeze ns := by simp [squeeze, hn]
      rw [hs] at h
      cases js with
      | nil => simp [inBounds] at h
      | cons j js =>
        simp only [inBounds, Bool.and_eq_true] at h
        simp [expand, squeezeIdx, hn, ih h.2]

private theorem indices_nodup' (shape : List Nat) : (indices shape).Nodup := by
  induction shape with
  | nil => simp [indices]
  | cons n ns ih =>
    rw [indices, List.nodup_flatMap]
    refine ⟨fun _ _ => ih.map (fun _ _ h => (List.cons.inj h).2), ?_⟩
    apply List.nodup_range.imp
    intro a b ne p ha hb
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp ha
    obtain ⟨_, _, eq⟩ := List.mem_map.mp hb
    exact ne (List.cons.inj eq).1.symm

private theorem expand_mem_addrs {r : Region} {j : List Nat} (hj : j ∈ copyIndices r) :
    r.addrAt (expand r.extents j) ∈ r.addrs :=
  List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand (mem_indices.1 hj)), rfl⟩

/-- A region that reaches a distinct cell at each index reaches a distinct cell at each element
of its copy loop. -/
theorem copyIndices_map_nodup {r : Region} (h : r.addrs.Nodup) :
    ((copyIndices r).map fun j => r.addrAt (expand r.extents j)).Nodup := by
  refine (indices_nodup' _).map_on fun x hx y hy he => ?_
  have hx' := inBounds_expand (mem_indices.1 hx)
  have hy' := inBounds_expand (mem_indices.1 hy)
  have : expand r.extents x = expand r.extents y :=
    List.inj_on_of_nodup_map h (mem_indices.2 hx') (mem_indices.2 hy') he
  rw [← squeezeIdx_expand (mem_indices.1 hx), ← squeezeIdx_expand (mem_indices.1 hy), this]

/-! ## Shares -/

theorem mem_copyShare {dst : Region} {lo n v t : Nat} {j : List Nat} :
    j ∈ copyShare dst lo n v t ↔
      j ∈ copyIndices dst ∧ lo + fillOwner v n (flatIndex (squeeze dst.extents) j) = t := by
  simp [copyShare]

theorem copyShare_sublist (dst : Region) (lo n v t : Nat) :
    (copyShare dst lo n v t).Sublist (copyIndices dst) :=
  List.filter_sublist

/-- The shares of the thread range cover the copy loop. -/
theorem copyShare_cover {dst : Region} {lo n : Nat} (v : Nat) (hn : 0 < n) {j : List Nat}
    (hj : j ∈ copyIndices dst) : ∃ t, lo ≤ t ∧ t < lo + n ∧ j ∈ copyShare dst lo n v t :=
  ⟨_, Nat.le_add_right _ _, Nat.add_lt_add_left (Nat.mod_lt _ hn) _, mem_copyShare.2 ⟨hj, rfl⟩⟩

private theorem admits_parts {agent : Agent} {src dst : Region}
    (h : copyAdmits agent src dst = true) :
    (∃ c, agent.cta? = some c ∧ copySpace c dst.base.space = true) ∧
    (src.extents = dst.extents ∨
      (src.axes.length ≠ dst.axes.length ∧ squeeze src.extents = squeeze dst.extents)) ∧
    (∀ p ∈ src.addrs, p ∉ dst.addrs) ∧
    ((copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup := by
  unfold copyAdmits at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨hsp, -⟩, hsh⟩, -⟩, hdis⟩, hnd⟩ := h
  refine ⟨?_, by simpa using hsh, fun p hp hq => ?_, by simpa using hnd⟩
  · cases hc : agent.cta? with
    | none => simp [hc] at hsp
    | some c => rw [hc] at hsp; simp only [Bool.and_eq_true] at hsp; exact ⟨c, rfl, hsp.2⟩
  · have := List.all_eq_true.1 hdis p hp
    simp_all

private theorem src_mem_addrs {src dst : Region}
    (hsh : src.extents = dst.extents ∨
      (src.axes.length ≠ dst.axes.length ∧ squeeze src.extents = squeeze dst.extents))
    {j : List Nat} (hj : j ∈ copyIndices dst) : src.addrAt (expand src.extents j) ∈ src.addrs := by
  refine List.mem_map.2 ⟨_, mem_indices.2 (inBounds_expand ?_), rfl⟩
  have hj := mem_indices.1 hj
  rcases hsh with hsh | ⟨-, hsh⟩
  · rwa [hsh]
  · rwa [hsh]

private theorem copySpace_visible' {agent : Agent} {c : Cta} (ha : agent.cta? = some c)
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

/-- Two threads copy no common destination cell. -/
theorem threadCopy_writes_disjoint {agent : Agent} {src dst : Region} {lo n v t t' : Nat}
    (h : copyAdmits agent src dst = true) (hne : t ≠ t') {p : Addr}
    (hp : p ∈ (copyShare dst lo n v t).map fun j => dst.addrAt (expand dst.extents j))
    (hp' : p ∈ (copyShare dst lo n v t').map fun j => dst.addrAt (expand dst.extents j)) :
    False := by
  obtain ⟨-, -, -, hnd⟩ := admits_parts h
  obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
  obtain ⟨j', hj', he⟩ := List.mem_map.1 hp'
  have hj₁ := mem_copyShare.1 hj
  have hj₂ := mem_copyShare.1 hj'
  rw [List.inj_on_of_nodup_map hnd hj₂.1 hj₁.1 he] at hj₂
  exact hne (hj₁.2.symm.trans hj₂.2)

/-! ## Contracts -/

theorem threadCopyContract_sound (R : RoundingModel) (agent : Agent) (src dst : Region)
    (lo n v : Nat) : (threadCopyContract R agent src dst lo n v).Sound := by
  refine Contract.update_sound fun h => ?_
  obtain ⟨⟨c, hc, hd⟩, -, -, hnd⟩ := admits_parts h.1
  refine ⟨⟨c, hc⟩, fun j _ => copySpace_visible' hc hd,
    hnd.sublist ((copyShare_sublist dst lo n v _).map _), fun σ₁ σ₂ hag j hj => ?_⟩
  exact congrArg (copyCell R dst.base.space src.dtype dst.dtype) (hag _ ⟨j, hj, rfl⟩)

/-- After a thread's share, each destination cell that the partition gives the thread holds the
`copyCell` of the source cell at the same index. -/
theorem threadCopyContract_read_at {R : RoundingModel} {agent : Agent} {src dst : Region}
    {lo n v : Nat} {σ σ' : DistState} (h : (threadCopyContract R agent src dst lo n v).run σ = some σ')
    (hext : src.extents = dst.extents) {idx : List Nat} (hidx : inBounds idx dst.extents = true)
    (ht : lo + fillOwner v n (flatIndex dst.extents idx) = (agentThread? agent).getD 0) :
    σ'.cell (dst.addrAt idx) =
      copyCell R dst.base.space src.dtype dst.dtype (σ.cell (src.addrAt idx)) := by
  have hpre := ((Contract.run_eq_some_iff _).1 h).1
  obtain ⟨-, -, -, hnd⟩ := admits_parts hpre.1
  obtain ⟨hj, he⟩ := squeezeIdx_spec hidx
  have hmem : squeezeIdx dst.extents idx ∈ copyShare dst lo n v ((agentThread? agent).getD 0) :=
    mem_copyShare.2 ⟨mem_indices.2 hj, by rw [← flatIndex_expand hj, he]; exact ht⟩
  have hr := Contract.update_read h (hnd.sublist ((copyShare_sublist dst lo n v _).map _)) hmem
  simp only [he] at hr
  rw [hext, he] at hr
  exact hr

/-- A thread's share changes no cell outside the destination cells that the partition gives it. -/
theorem threadCopyContract_frame {R : RoundingModel} {agent : Agent} {src dst : Region}
    {lo n v : Nat} {σ σ' : DistState} (h : (threadCopyContract R agent src dst lo n v).run σ = some σ')
    {p : Addr} (hp : ∀ idx, inBounds idx dst.extents = true →
      lo + fillOwner v n (flatIndex dst.extents idx) = (agentThread? agent).getD 0 →
        dst.addrAt idx ≠ p) :
    σ'.cell p = σ.cell p := by
  obtain ⟨-, rfl⟩ := (Contract.run_eq_some_iff _).1 h
  refine writeAt_of_not_mem _ _ fun hm => ?_
  obtain ⟨j, hj, he⟩ := List.mem_map.1 hm
  obtain ⟨hj, ht⟩ := mem_copyShare.1 hj
  have hb := mem_indices.1 hj
  exact hp _ (inBounds_expand hb) (by rw [flatIndex_expand hb]; exact ht) he

private theorem overlay_empty' (σ : DistState) (g : Addr → MemCell) :
    overlay σ {_p | False} g = σ := by
  unfold overlay
  cases σ
  simp

private theorem overlay_congr' (σ : DistState) {A B : Set Addr} (h : A = B) (g : Addr → MemCell) :
    overlay σ A g = overlay σ B g := by rw [h]

/-- One thread's share, run where the cells of `A` (destination cells) already hold the tile-level
copy's values, adds its own destination cells to `A`. -/
private theorem threadCopy_step {R : RoundingModel} {src dst : Region} {lo n v : Nat}
    {agent a : Agent} (hagent : copyAdmits agent src dst = true)
    (hok : ThreadCopyOk a src dst lo n) (σ : DistState) (A : Set Addr)
    (hA : ∀ p ∈ A, p ∈ dst.addrs) :
    (threadCopyContract R a src dst lo n v).run
        (overlay σ A ((copyContract R agent src dst).effect σ).cell) =
      some (overlay σ (A ∪ {p | p ∈ (copyShare dst lo n v ((agentThread? a).getD 0)).map
        fun j => dst.addrAt (expand dst.extents j)})
        ((copyContract R agent src dst).effect σ).cell) := by
  obtain ⟨-, hsh, hdis, hnd⟩ := admits_parts hagent
  rw [Contract.run_eq_some_of_pre _ hok]
  congr 1
  simp only [threadCopyContract, copyContract, Contract.update, overlay]
  congr 1
  funext p
  by_cases hp : p ∈ (copyShare dst lo n v ((agentThread? a).getD 0)).map
      fun j => dst.addrAt (expand dst.extents j)
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
    have hjI := (mem_copyShare.1 hj).1
    have hs : src.addrAt (expand src.extents j) ∉ A := fun hm =>
      hdis _ (src_mem_addrs hsh hjI) (hA _ hm)
    rw [writeAt_dst _ _ (hnd.sublist ((copyShare_sublist dst lo n v _).map _)) hj,
      if_neg hs]
    simp only [Set.mem_union, Set.mem_setOf_eq, hp, or_true, if_true]
    rw [writeAt_dst _ _ hnd hjI]
  · rw [writeAt_of_not_mem _ _ hp]
    have hu : p ∈ A ∪ {p | p ∈ (copyShare dst lo n v ((agentThread? a).getD 0)).map
        fun j => dst.addrAt (expand dst.extents j)} ↔ p ∈ A :=
      ⟨fun h => h.elim id fun h => absurd h hp, Or.inl⟩
    by_cases hA' : p ∈ A
    · rw [if_pos hA', if_pos (hu.2 hA')]
    · rw [if_neg hA', if_neg (mt hu.1 hA')]

private theorem threadCopy_foldlM {R : RoundingModel} {src dst : Region} {lo n v : Nat}
    {agent : Agent} (hagent : copyAdmits agent src dst = true) (σ : DistState) (as : List Agent)
    (hok : ∀ a ∈ as, ThreadCopyOk a src dst lo n) (A : Set Addr) (hA : ∀ p ∈ A, p ∈ dst.addrs) :
    as.foldlM (fun σ a => (threadCopyContract R a src dst lo n v).run σ)
        (overlay σ A ((copyContract R agent src dst).effect σ).cell) =
      some (overlay σ {p | p ∈ A ∨ ∃ a ∈ as, p ∈ (copyShare dst lo n v ((agentThread? a).getD 0)).map
        fun j => dst.addrAt (expand dst.extents j)} ((copyContract R agent src dst).effect σ).cell) := by
  induction as generalizing A with
  | nil =>
    simp only [List.foldlM_nil, List.not_mem_nil, false_and, exists_false, or_false]
    rfl
  | cons a as ih =>
    obtain ⟨-, -, -, hnd⟩ := admits_parts hagent
    rw [List.foldlM_cons, threadCopy_step hagent (hok a (by simp)) σ A hA]
    change as.foldlM _ _ = _
    rw [ih (fun b hb => hok b (List.mem_cons_of_mem a hb))]
    · congr 2
      ext p
      simp only [Set.mem_union, Set.mem_setOf_eq, List.mem_cons, exists_eq_or_imp]
      tauto
    · rintro p (hp | hp)
      · exact hA p hp
      · obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
        exact expand_mem_addrs (mem_copyShare.1 hj).1

/-- The threads of the range, run in any order and with repeats, end where the signed
`copyContract` ends. -/
theorem threadCopy_all {R : RoundingModel} {src dst : Region} {lo n v : Nat} (hn : 0 < n)
    (as : List Agent) (hok : ∀ a ∈ as, ThreadCopyOk a src dst lo n)
    (hcover : ∀ t, lo ≤ t → t < lo + n → ∃ a ∈ as, agentThread? a = some t)
    {agent : Agent} (hagent : copyAdmits agent src dst = true) (σ : DistState) :
    as.foldlM (fun σ a => (threadCopyContract R a src dst lo n v).run σ) σ =
      (copyContract R agent src dst).run σ := by
  have h0 := threadCopy_foldlM (R := R) (v := v) hagent σ as hok {_p | False} (fun _ h => h.elim)
  rw [overlay_empty'] at h0
  rw [h0, Contract.run_eq_some_of_pre (copyContract R agent src dst) hagent]
  congr 1
  simp only [copyContract, Contract.update, overlay]
  congr 1
  funext p
  by_cases hp : p ∈ (copyIndices dst).map fun j => dst.addrAt (expand dst.extents j)
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hp
    obtain ⟨t, h₁, h₂, ht⟩ := copyShare_cover (lo := lo) v hn hj
    obtain ⟨a, ha, hat⟩ := hcover t h₁ h₂
    have hW : ∃ a ∈ as, dst.addrAt (expand dst.extents j) ∈
        (copyShare dst lo n v ((agentThread? a).getD 0)).map fun j => dst.addrAt (expand dst.extents j) :=
      ⟨a, ha, List.mem_map.2 ⟨j, by rw [hat]; exact ht, rfl⟩⟩
    simp only [Set.mem_setOf_eq, hW, or_true, if_true]
  · rw [writeAt_of_not_mem _ _ hp]
    split <;> rfl

end VeriTile.TileLang.Ops
