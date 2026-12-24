import VeriTile.TileLang
import VeriTile.TileLang.Ops.FillPartition
import VeriTile.TileLang.Exec.ThreadFill

/-! F10 (#2804) tests: the per-thread partition of `T.clear` on the K22 shared buffers.

Sites (plan `documents/deepep-simulation-plan/K22.md`, source `get_dispatch_layout.py` at TileScale
`9ba8a605`):
- DL:88 `tokens_per_expert_per_thread = T.alloc_shared([threads, experts_per_sm], "int32")` and
  DL:89 `T.clear(tokens_per_expert_per_thread)`, with `threads = 256` and `experts_per_sm = 4`;
- DL:119 `tokens_per_rank_per_thread = T.alloc_shared([threads, ranks_per_sm], "int32")` and
  DL:120 `T.clear(tokens_per_rank_per_thread)`, with `ranks_per_sm = 8`.

Both clears run over the whole CTA, so the thread range is `[0, 256)`. The vector width is 4 at
both sites. The planner starts at 128 bits; the inner extent is 4 (DL:89) or 8 (DL:120); the store
offset `i * extent + j` varies within a vector, so the width drops to `128 / 32 = 4`. Both loop
sizes, 1024 and 2048, are multiples of `256 * 4`, so `ComputePlanCandidate` keeps 4. This is the
DL-130 premise. The generated CUDA of `gpu-results` `3c42cd52` agrees with it: an own-row `int4`
store at DL:89, and rows of other threads at DL:120 (limits row DL-85).

Positive: at DL:89 thread `tx` clears row `tx` and no other cell; the 256 shares are disjoint and
together end where the signed `clearContract` ends. At DL:120 thread 1 clears the second half of
row 0, which thread 0 increments at DL:143, so that site needs the CTA barrier after the clear
(DL-85). Controls: the signed `clearContract` run per thread makes threads 0 and 1 both write that
cell, which is the modelling-only race of main. A thread outside the range, and a CTA agent, fail
the precondition. Refusals: a per-thread fill of a fragment buffer, and a per-thread `T.copy` into
shared memory. -/
namespace TileLangFillPartitionTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell TileDType BlockState)

private def cta : Cta := ⟨0, [0]⟩

/-- The thread agent of CTA-linear thread `tx`, as `ScaleArgs.threadAgent` names it. -/
private def thread (tx : Nat) : Agent := .thread cta (tx / 32) tx

private def zero : MemCell := MemCell.of .int (BlockState.defaultCarrier .int)

/-- DL:88, as the executor allocates it. -/
private def expertCounts : Expr.Region :=
  { base := ⟨.shared cta, ⟨"tokens_per_expert_per_thread"⟩, 0⟩, axes := Expr.denseAxes [256, 4],
    dtype := .int }

/-- DL:119, as the executor allocates it. -/
private def rankCounts : Expr.Region :=
  { base := ⟨.shared cta, ⟨"tokens_per_rank_per_thread"⟩, 0⟩, axes := Expr.denseAxes [256, 8],
    dtype := .int }

example : Exec.region ⟨.shared cta, ⟨"tokens_per_expert_per_thread"⟩, 0⟩
    (.list [.integer 256, .integer 4]) (.ident `T.int32) = .ok expertCounts := rfl

example : Exec.region ⟨.shared cta, ⟨"tokens_per_rank_per_thread"⟩, 0⟩
    (.list [.integer 256, .integer 8]) (.ident `T.int32) = .ok rankCounts := rfl

private theorem threadOk {r : Expr.Region} (hs : r.base.space = .shared cta) (hd : r.dtype = .int)
    {tx : Nat} (h : tx < 256) : ThreadFillOk (thread tx) r zero 0 256 := by
  refine ⟨⟨by rw [hd]; rfl, rfl, ?_⟩, by simp [hs, partitionSpace], ?_⟩
  · rw [ViewName.visible_iff_accessible, hs]
    simp [Accessible, Agent.within, Agent.cta?, thread]
  · simp [agentThread?, thread, h]

/-! ## DL:89: thread `tx` clears row `tx` -/

theorem dl89_share (tx : Nat) (p : Addr) :
    p ∈ fillShare expertCounts 0 256 4 tx ↔ tx < 256 ∧ ∃ c < 4, expertCounts.addrAt [tx, c] = p := by
  rw [mem_fillShare_rows (by rfl) (by decide)]
  simp

theorem dl89_thread_run (tx : Nat) (h : tx < 256) (σ : DistState) :
    ∃ σ', (threadClearContract (thread tx) expertCounts 0 256 4).run σ = some σ' ∧
      (∀ c < 4, σ'.cell (expertCounts.addrAt [tx, c]) = zero) ∧
      ∀ p, (∀ c < 4, expertCounts.addrAt [tx, c] ≠ p) → σ'.cell p = σ.cell p := by
  have hrun := Contract.run_eq_some_of_pre (σ := σ)
    (threadClearContract (thread tx) expertCounts 0 256 4) (threadOk rfl rfl h)
  refine ⟨_, hrun, fun c hc => ?_, fun p hp => ?_⟩
  · rw [threadFillContract_read hrun]
    show (if _ ∈ fillShare expertCounts 0 256 4 tx then _ else _) = _
    rw [if_pos ((dl89_share tx _).2 ⟨h, c, hc, rfl⟩)]
    rfl
  · rw [threadFillContract_read hrun]
    show (if p ∈ fillShare expertCounts 0 256 4 tx then _ else _) = _
    rw [if_neg fun hm => ?_]
    obtain ⟨-, c, hc, he⟩ := (dl89_share tx p).1 hm
    exact hp c hc he

theorem dl89_disjoint {tx tx' : Nat} (hne : tx ≠ tx') {p : Addr}
    (h : p ∈ fillShare expertCounts 0 256 4 tx) (h' : p ∈ fillShare expertCounts 0 256 4 tx') :
    False :=
  fillShare_disjoint (addrs_nodup_dense2 rfl) hne h h'

/-- The 256 threads, in launch order, end where the signed tile-level clear ends. -/
theorem dl89_all (σ : DistState) :
    ((List.range 256).map thread).foldlM
        (fun σ a => (threadClearContract a expertCounts 0 256 4).run σ) σ =
      (clearContract (.cta cta) expertCounts).run σ := by
  refine threadClear_all (by decide) _ ?_ ?_ (by decide) σ
  · intro a ha
    obtain ⟨tx, htx, rfl⟩ := List.mem_map.1 ha
    exact threadOk rfl rfl (List.mem_range.1 htx)
  · intro t _ ht
    exact ⟨thread t, List.mem_map.2 ⟨t, List.mem_range.2 ht, rfl⟩, rfl⟩

/-! ## DL:120: row `a` is cleared by threads `2a` and `2a + 1` (mod 256), in general not its own -/

theorem dl120_owner (a b : Nat) :
    fillOwner 4 256 (flatIndex [256, 2 * 4] [a, b]) = (2 * a + b / 4) % 256 :=
  fillOwner_twoVectors 256 4 a b (by decide)

theorem dl120_row0_by_thread1 : rankCounts.addrAt [0, 4] ∈ fillShare rankCounts 0 256 4 1 :=
  mem_fillShare.2 ⟨[0, 4], Expr.mem_indices.2 (by decide), by decide, rfl⟩

theorem dl120_row0_not_by_thread0 : rankCounts.addrAt [0, 4] ∉ fillShare rankCounts 0 256 4 0 :=
  fun h => fillShare_disjoint (addrs_nodup_dense2 rfl) (by decide) h dl120_row0_by_thread1

/-! ## Controls -/

/-- On main, the signed clear run per thread makes threads 0 and 1 both write cell `[0, 4]` of
DL:120: the modelling-only write-write race that the partition removes. -/
theorem main_per_thread_clear_overlaps (σ : DistState) :
    rankCounts.addrAt [0, 4] ∈ (clearContract (thread 0) rankCounts).writes σ ∧
      rankCounts.addrAt [0, 4] ∈ (clearContract (thread 1) rankCounts).writes σ :=
  ⟨Expr.mem_cells.2 (List.mem_map.2 ⟨[0, 4], Expr.mem_indices.2 (by decide), rfl⟩),
    Expr.mem_cells.2 (List.mem_map.2 ⟨[0, 4], Expr.mem_indices.2 (by decide), rfl⟩)⟩

theorem outside_range_fails (σ : DistState) :
    (threadClearContract (thread 256) expertCounts 0 256 4).run σ = none :=
  Contract.run_eq_none_of_not_pre _ fun h => absurd h.2.2 (by decide)

theorem cta_agent_fails (σ : DistState) :
    (threadClearContract (.cta cta) expertCounts 0 256 4).run σ = none :=
  Contract.run_eq_none_of_not_pre _ fun h => absurd h.2.2 (by decide)

/-! ## Builders and refusals -/

private def plan : FillPlan := fun _ => (0, 256, 4)

private def names : List (Name × Expr.Scalar) :=
  [(`tokens_per_expert_per_thread, .region expertCounts), (`acc, .region
    { expertCounts with base := ⟨.fragment cta, ⟨"acc"⟩, 0⟩ })]

private def clearCall (n : Name) : TileOpCall := ⟨`T.clear, [(`buffer, some (.ident n))]⟩

/-- DL:89 through the per-thread library builds thread `tx`'s share. -/
example (tx : Nat) :
    threadClearBuilder plan (thread tx) names (clearCall `tokens_per_expert_per_thread) =
      .ok (threadClearContract (thread tx) expertCounts 0 256 4) := rfl

example (tx : Nat) :
    threadClearBuilder plan (thread tx) names (clearCall `acc) =
      .error fillPartitionFragmentRefusal := rfl

private def copyCall : TileOpCall :=
  ⟨`T.copy, [(`src, some (.ident `acc)), (`dst, some (.ident `tokens_per_expert_per_thread))]⟩

example (tx : Nat) (R : VeriTile.Triton.RoundingModel) :
    threadCopyBuilder plan .tileScale R (thread tx) names copyCall = .error threadCopyRefusal := rfl

end TileLangFillPartitionTests
