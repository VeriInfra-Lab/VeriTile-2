import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Ops.Cells

/-! F10 (#2804). The per-thread partition of `T.fill` and `T.clear` on shared and global buffers.

UNSIGNED. New statements beside A5.5: `fillContract` and `clearContract` keep their signed
statements and stay the tile-level contracts of one CTA agent. Run per thread, as
`Scale.threadLaunch` runs a body, they make every thread of a CTA write every cell of a shared
buffer. That is a write-write race that the pinned lowering does not have.

Pinned lowering (TileScale `9ba8a605`, the DeepEP pin):
- `src/op/fill.cc` L181–198, the `IsSharedBuffer(dst) || IsGlobalBuffer(dst)` branch of
  `FillNode::Lower`, builds `ParallelOp(MakeSIMTLoop(analyzer))`, which is one parallel loop per
  axis around `BufferStore(dst, value, region[i]->min + var)` (L122–138). It runs
  `par_op->InferLayout(..., InferLevel::kFree)`, then
  `PartitionLoop(par_op->GetRoot(), T.thread_var, analyzer, par_op->GetLoopLayout())`. A local
  buffer is filled whole by its own thread (L177–180). A fragment buffer follows its inferred
  fragment layout (L159–176), which this file does not state.
- A store-only shared or global loop has no fragment buffer, so `ParallelOpNode::InferLayout` at
  `kFree` takes `ComputePlanCandidate` (`src/op/parallel.cc` L427–493 and L686–726), which is
  `PlanLoopPartition(root_, vector_size, T.thread_bounds)`.
- `LoopPartitioner::Partition` (`src/transform/loop_partition.cc` L192–213) computes
  `flattened = flattened * extent + var` over the loop variables,
  `access_idx = FloorDiv(flattened, vector_extent)` and
  `thd = FloorMod(access_idx, thread_extent_const)`. With no fragment buffer it does not
  replicate. `BindThreadRange` (L259–264) offsets `thd` by the thread range's minimum.
  `PartitionLoop` (L64–165) gives thread `thread_var` exactly the loop points that the layout
  maps to it, and guards the points outside the extents.

So thread `lo + (flat o / v) % n` writes the cell of index `o`, where `flat` is the row-major
flattened index (`flatIndex`), `n` is the thread count of the thread range `[lo, lo + n)`, and `v`
is the vector width that `ComputePlanCandidate` picks: `GetVectorizeSize`
(`src/transform/loop_vectorize.cc` L74–244), halved until the loop size is a multiple of `n * v`.
This file takes `lo`, `n` and `v` as parameters and does not compute them. Limits row DL-130
records this.

What is proved:
- each thread's contract is sound (`threadFillContract_sound`);
- the shares lie in the buffer (`fillShare_subset_cells`) and cover it (`fillShare_cover`);
- two threads write no common cell when the buffer reaches distinct cells (`fillShare_disjoint`);
- the threads of the range, run in any order, end where the tile-level `fillContract` and the
  signed `clearContract` end (`threadFill_all` and `threadClear_all`);
- the K22 shapes: a `[n, v]` buffer gives thread `lo + t` row `t` (`mem_fillShare_rows`), and a
  `[n, 2·v]` buffer gives cell `[a, b]` to thread `lo + (2a + b / v) % n` (`fillOwner_twoVectors`).

The ordering between a thread's share of the clear and later accesses by other threads is not
part of this file. The pinned `ThreadSync("shared")` pass supplies it (DL-85). -/
namespace VeriTile.TileLang.Ops
open Lean VeriTile.Dist Expr
open VeriTile.Triton (MemCell BlockState)

/-! ## The partition -/

/-- UNSIGNED. The row-major flattened index of `idx` in `extents`, as `LoopPartitioner::Partition`
computes it (`flattened = flattened * extent + var`, loop_partition.cc L201–204). -/
def flatIndex (extents idx : List Nat) : Nat :=
  (idx.zip extents).foldl (fun acc x => acc * x.2 + x.1) 0

/-- UNSIGNED. The offset in the thread range of the thread that writes flattened index `f`, with
vector width `v` and `n` threads (`thd = FloorMod(FloorDiv(flattened, v), n)`, loop_partition.cc
L205–206). -/
def fillOwner (v n f : Nat) : Nat := f / v % n

/-- UNSIGNED. The cells that thread `t` of the range `[lo, lo + n)` writes in a fill of `r`, in
row-major order. -/
def fillShare (r : Region) (lo n v t : Nat) : List Addr :=
  ((indices r.extents).filter fun o => lo + fillOwner v n (flatIndex r.extents o) == t).map r.addrAt

/-- UNSIGNED. The CTA-linear thread index of a thread agent. -/
def agentThread? : Agent → Option Nat
  | .thread _ _ t => some t
  | _ => none

/-- UNSIGNED. The spaces whose fill the pinned lowering partitions over the threads
(fill.cc L181). -/
def partitionSpace : Space → Bool
  | .shared _ | .global _ => true
  | _ => false

/-- UNSIGNED. The precondition of one thread's share of a fill: the A5.5 `FillOk`, a shared or
global buffer, and a thread agent inside the thread range `[lo, lo + n)`. -/
def ThreadFillOk (agent : Agent) (buffer : Region) (value : MemCell) (lo n : Nat) : Prop :=
  FillOk agent buffer value ∧ partitionSpace buffer.base.space = true ∧
    (agentThread? agent).any (fun t => lo ≤ t && t < lo + n) = true

instance (agent : Agent) (buffer : Region) (value : MemCell) (lo n : Nat) :
    Decidable (ThreadFillOk agent buffer value lo n) := by
  unfold ThreadFillOk; infer_instance

/-- UNSIGNED. Thread `agent`'s share of `T.fill(buffer, value)` on a shared or global buffer: it
writes `value` into its cells of the partition. -/
noncomputable def threadFillContract (agent : Agent) (buffer : Region) (value : MemCell)
    (lo n v : Nat) : Contract :=
  writeContract agent (ThreadFillOk agent buffer value lo n) ∅
    {p | p ∈ fillShare buffer lo n v ((agentThread? agent).getD 0)} fun _ _ => value

/-- UNSIGNED. Thread `agent`'s share of `T.clear(buffer)`: the share of the fill with the zero of
the buffer's dtype, as `clearContract` is the fill with it. -/
noncomputable def threadClearContract (agent : Agent) (buffer : Region) (lo n v : Nat) :
    Contract :=
  threadFillContract agent buffer (MemCell.of buffer.dtype (BlockState.defaultCarrier buffer.dtype))
    lo n v

/-! ## Shares -/

theorem mem_fillShare {r : Region} {lo n v t : Nat} {p : Addr} :
    p ∈ fillShare r lo n v t ↔
      ∃ o ∈ indices r.extents, lo + fillOwner v n (flatIndex r.extents o) = t ∧ r.addrAt o = p := by
  simp only [fillShare, List.mem_map, List.mem_filter, beq_iff_eq, and_assoc]

/-- A share lies in the buffer. -/
theorem fillShare_subset_cells {r : Region} {lo n v t : Nat} {p : Addr}
    (h : p ∈ fillShare r lo n v t) : p ∈ r.cells := by
  obtain ⟨o, ho, -, rfl⟩ := mem_fillShare.1 h
  exact mem_cells.2 (List.mem_map.2 ⟨o, ho, rfl⟩)

/-- The shares of the thread range cover the buffer. -/
theorem fillShare_cover {r : Region} {lo n : Nat} (v : Nat) (hn : 0 < n) {p : Addr}
    (hp : p ∈ r.cells) : ∃ t, lo ≤ t ∧ t < lo + n ∧ p ∈ fillShare r lo n v t := by
  obtain ⟨o, ho, rfl⟩ := List.mem_map.1 (mem_cells.1 hp)
  exact ⟨lo + fillOwner v n (flatIndex r.extents o), Nat.le_add_right _ _,
    Nat.add_lt_add_left (Nat.mod_lt _ hn) _, mem_fillShare.2 ⟨o, ho, rfl, rfl⟩⟩

/-- Two threads write no common cell when the buffer reaches a distinct cell at each index. -/
theorem fillShare_disjoint {r : Region} {lo n v t t' : Nat} (hnd : r.addrs.Nodup) (hne : t ≠ t')
    {p : Addr} (h : p ∈ fillShare r lo n v t) (h' : p ∈ fillShare r lo n v t') : False := by
  obtain ⟨o, ho, rfl, rfl⟩ := mem_fillShare.1 h
  obtain ⟨o', ho', rfl, he⟩ := mem_fillShare.1 h'
  exact hne (by rw [List.inj_on_of_nodup_map hnd ho ho' he.symm])

/-! ## Contracts -/

theorem threadFillContract_sound (agent : Agent) (buffer : Region) (value : MemCell)
    (lo n v : Nat) : (threadFillContract agent buffer value lo n v).Sound :=
  writeContract_sound
    (fun h => ⟨Option.isSome_iff_exists.1 h.1.2.1, fun p hp =>
      (ViewName.visible_iff_accessible agent p).2
        ((Region.space_of_mem_cells (fillShare_subset_cells hp)) ▸
          (ViewName.visible_iff_accessible agent _).1 h.1.2.2)⟩)
    (fun _ _ _ _ _ => rfl)

theorem threadClearContract_sound (agent : Agent) (buffer : Region) (lo n v : Nat) :
    (threadClearContract agent buffer lo n v).Sound :=
  threadFillContract_sound agent buffer _ lo n v

/-- After a thread's share, its cells hold the value and every other cell is unchanged. -/
theorem threadFillContract_read {agent : Agent} {buffer : Region} {value : MemCell}
    {lo n v : Nat} {σ σ' : DistState} (h : (threadFillContract agent buffer value lo n v).run σ = some σ')
    (p : Addr) :
    σ'.cell p = if p ∈ fillShare buffer lo n v ((agentThread? agent).getD 0) then value
      else σ.cell p := by
  obtain ⟨-, rfl⟩ := writeContract_run h
  by_cases hp : p ∈ fillShare buffer lo n v ((agentThread? agent).getD 0)
  · rw [if_pos hp]; exact overlay_cell_of_mem σ _ hp
  · rw [if_neg hp]; exact overlay_cell_of_not_mem σ _ hp

private theorem overlay_empty (σ : DistState) (g : Addr → MemCell) :
    overlay σ {_p | False} g = σ := by
  unfold overlay
  cases σ
  simp

private theorem overlay_overlay (σ : DistState) (A B : Set Addr) (c : MemCell) :
    overlay (overlay σ A fun _ => c) B (fun _ => c) = overlay σ (A ∪ B) fun _ => c := by
  unfold overlay
  congr 1
  funext p
  by_cases ha : p ∈ A <;> by_cases hb : p ∈ B <;> simp [ha, hb]

private theorem overlay_congr (σ : DistState) {A B : Set Addr} (h : A = B) (g : Addr → MemCell) :
    overlay σ A g = overlay σ B g := by rw [h]

/-- Running the shares of a list of threads writes the union of their shares. -/
theorem threadFill_foldlM {buffer : Region} {value : MemCell} {lo n v : Nat} (as : List Agent)
    (hok : ∀ a ∈ as, ThreadFillOk a buffer value lo n) (σ : DistState) :
    as.foldlM (fun σ a => (threadFillContract a buffer value lo n v).run σ) σ =
      some (overlay σ {p | ∃ a ∈ as, p ∈ fillShare buffer lo n v ((agentThread? a).getD 0)}
        fun _ => value) := by
  induction as generalizing σ with
  | nil => simp only [List.foldlM_nil, List.not_mem_nil, false_and, exists_false]; rw [overlay_empty]; rfl
  | cons a as ih =>
    have hok' : ∀ b ∈ as, ThreadFillOk b buffer value lo n :=
      fun b hb => hok b (List.mem_cons_of_mem a hb)
    rw [List.foldlM_cons,
      Contract.run_eq_some_of_pre (threadFillContract a buffer value lo n v) (hok a (by simp))]
    change as.foldlM _ ((threadFillContract a buffer value lo n v).effect σ) = _
    rw [ih hok']
    change some (overlay (overlay σ _ fun _ => value) _ fun _ => value) = _
    rw [overlay_overlay]
    congr 1
    apply overlay_congr
    ext p
    simp only [Set.mem_union, Set.mem_setOf_eq, List.mem_cons, exists_eq_or_imp]

/-- The threads of the range, run in any order and with repeats, end where the tile-level fill
ends. -/
theorem threadFill_all {buffer : Region} {value : MemCell} {lo n v : Nat} (hn : 0 < n)
    (as : List Agent) (hok : ∀ a ∈ as, ThreadFillOk a buffer value lo n)
    (hcover : ∀ t, lo ≤ t → t < lo + n → ∃ a ∈ as, agentThread? a = some t)
    (agent : Agent) (σ : DistState) :
    as.foldlM (fun σ a => (threadFillContract a buffer value lo n v).run σ) σ =
      some ((fillContract agent buffer value).effect σ) := by
  rw [threadFill_foldlM as hok σ]
  change some (overlay σ _ _) = some (overlay σ buffer.cells _)
  congr 1
  apply overlay_congr
  ext p
  constructor
  · rintro ⟨a, -, hp⟩
    exact fillShare_subset_cells hp
  · intro hp
    obtain ⟨t, h₁, h₂, ht⟩ := fillShare_cover (lo := lo) v hn hp
    obtain ⟨a, ha, hat⟩ := hcover t h₁ h₂
    exact ⟨a, ha, by rw [hat]; exact ht⟩

/-- The threads of the range, run in any order and with repeats, end where the signed
`clearContract` ends. -/
theorem threadClear_all {buffer : Region} {lo n v : Nat} (hn : 0 < n) (as : List Agent)
    (hok : ∀ a ∈ as, ThreadFillOk a buffer
      (MemCell.of buffer.dtype (BlockState.defaultCarrier buffer.dtype)) lo n)
    (hcover : ∀ t, lo ≤ t → t < lo + n → ∃ a ∈ as, agentThread? a = some t)
    {agent : Agent} (hagent : FillOk agent buffer
      (MemCell.of buffer.dtype (BlockState.defaultCarrier buffer.dtype))) (σ : DistState) :
    as.foldlM (fun σ a => (threadClearContract a buffer lo n v).run σ) σ =
      (clearContract agent buffer).run σ := by
  rw [Contract.run_eq_some_of_pre (clearContract agent buffer) hagent]
  exact threadFill_all hn as hok hcover agent σ

/-! ## The K22 shapes -/

theorem flatIndex_two (m k a b : Nat) : flatIndex [m, k] [a, b] = a * k + b := by
  simp [flatIndex]

private theorem mem_indices_two {o : List Nat} {m k : Nat} :
    o ∈ indices [m, k] ↔ ∃ a b, o = [a, b] ∧ a < m ∧ b < k := by
  rw [mem_indices]
  match o with
  | [a, b] => simp [inBounds]
  | [] | [_] | _ :: _ :: _ :: _ => simp [inBounds]

/-- A `[n, v]` buffer, with as many rows as threads and the vector width as its row length, gives
thread `lo + t` row `t`. -/
theorem mem_fillShare_rows {r : Region} {lo n v t : Nat} (hext : r.extents = [n, v]) (hv : 0 < v)
    {p : Addr} :
    p ∈ fillShare r lo n v t ↔ lo ≤ t ∧ t < lo + n ∧ ∃ c < v, r.addrAt [t - lo, c] = p := by
  rw [mem_fillShare, hext]
  constructor
  · rintro ⟨o, ho, ht, rfl⟩
    obtain ⟨a, b, rfl, ha, hb⟩ := mem_indices_two.1 ho
    have hown : fillOwner v n (flatIndex [n, v] [a, b]) = a := by
      rw [fillOwner, flatIndex_two, Nat.mul_comm, Nat.mul_add_div hv, Nat.div_eq_of_lt hb,
        Nat.add_zero, Nat.mod_eq_of_lt ha]
    rw [hown] at ht
    subst ht
    exact ⟨Nat.le_add_right _ _, Nat.add_lt_add_left ha _, b, hb, by rw [Nat.add_sub_cancel_left]⟩
  · rintro ⟨h₁, h₂, c, hc, rfl⟩
    have ha : t - lo < n := by omega
    refine ⟨[t - lo, c], mem_indices_two.2 ⟨_, _, rfl, ha, hc⟩, ?_, rfl⟩
    rw [fillOwner, flatIndex_two, Nat.mul_comm, Nat.mul_add_div hv, Nat.div_eq_of_lt hc,
      Nat.add_zero, Nat.mod_eq_of_lt ha]
    omega

/-- A `[n, 2·v]` buffer gives cell `[a, b]` to thread `lo + (2a + b / v) % n`: two threads share
each row. -/
theorem fillOwner_twoVectors (n v a b : Nat) (hv : 0 < v) :
    fillOwner v n (flatIndex [n, 2 * v] [a, b]) = (2 * a + b / v) % n := by
  rw [fillOwner, flatIndex_two, show a * (2 * v) = v * (2 * a) by ring, Nat.add_comm,
    Nat.add_mul_div_left _ _ hv, Nat.add_comm]

private theorem indices_nodup (shape : List Nat) : (indices shape).Nodup := by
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

/-- A two-axis buffer with row-major dense axes reaches a distinct cell at each index. -/
theorem addrs_nodup_dense2 {r : Region} {m k : Nat} (hax : r.axes = denseAxes [m, k]) :
    r.addrs.Nodup := by
  have hext : r.extents = [m, k] := by simp [Region.extents, hax, denseAxes]
  unfold Region.addrs
  rw [hext]
  apply (indices_nodup _).map_on
  intro x hx y hy eq
  obtain ⟨a, b, rfl, -, hb⟩ := mem_indices_two.1 hx
  obtain ⟨a', b', rfl, -, hb'⟩ := mem_indices_two.1 hy
  have off : a * k + b = a' * k + b' := by
    have := congrArg Addr.offset eq
    simpa [Region.addrAt, offsetOf, hax, denseAxes] using this
  have hk : 0 < k := by omega
  have e1 : (a * k + b) / k = a := by
    rw [Nat.mul_comm, Nat.mul_add_div hk, Nat.div_eq_of_lt hb, Nat.add_zero]
  have e2 : (a' * k + b') / k = a' := by
    rw [Nat.mul_comm, Nat.mul_add_div hk, Nat.div_eq_of_lt hb', Nat.add_zero]
  have h₁ : a = a' := by rw [← e1, ← e2, off]
  subst h₁
  rw [Nat.add_left_cancel off]

end VeriTile.TileLang.Ops
