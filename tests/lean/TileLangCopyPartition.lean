import VeriTile.TileLang.Scale.ThreadLaunchAt
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! F10c (#2804) tests: K23 `DD:91` through `threadLaunchAt`.

Site (plan `documents/deepep-simulation-plan/K23-K24-K27.md`, source `dispatch.py` at TileScale
`9ba8a605`): DD:91 `T.copy(per_rank_buffer, rank_prefix_matrix)` in CTA `bx = 0` of
`notify_dispatch_main`, after DD:87 `T.sync_threads()`. Both tensors are `[num_ranks, num_ranks]`
`int32` kernel parameters in global memory (DD:44 and DD:47), and the kernel has `threads = 128`
(DD:30, DD:55). DD:91 is the only writer of `rank_prefix_matrix`.

Partition parameters `(0, 128, 1)`: the thread range is the CTA's 128 threads. The width is 1
whenever `num_ranks * num_ranks ≤ 128`, by `ComputePlanCandidate` (`src/op/parallel.cc` L697–699)
alone: it halves the width while `128 * v` does not divide the loop size and `v > 1`, and DD:91
has no `coalesced_width` annotation. A loop size of 128 also halves to width 1, since
`128 * 2 = 256` does not divide 128, so the width is 1 for every `num_ranks * num_ranks < 256`.
`num_ranks * num_ranks ≤ 128` is the theorem's premise (DL-134), for thread `tx` to own index `tx`.

Positive: in the launch with the per-thread library, thread `tx` copies exactly the element of
row-major index `tx`, `rank_prefix_matrix[tx / num_ranks, tx % num_ranks]`, and writes no other
cell. Control: in `threadLaunch`, which keeps `libraryAt`, thread 0 writes `[0, 1]` too.
Refusal: a copy from global into shared memory, which the pinned lowering may lower to a bulk TMA
load by target, stays refused by name (DL-131). -/
namespace TileLangCopyPartitionTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Scale Expr
open VeriTile.Triton (MemCell RoundingModel)

variable (r N : Nat)

/-- CTA `bx = 0` of rank `r`. -/
private def cta : Cta := ⟨r, [0]⟩

/-- The thread agent of CTA-linear thread `tx`. -/
private def thread (tx : Nat) : Agent := .thread (cta r) (tx / 32) tx

/-- Thread `tx` of the 128-thread CTA `bx = 0` on rank `r` of `N`. -/
private def args (tx : Nat) : ScaleArgs where
  rank := r
  numRanks := N
  cta := cta r
  grid := [N + 1]
  threads := [128, 1, 1]
  threadCoord := [tx, 0, 0]
  support := Ops.supportConservative

private theorem args_agent (tx : Nat) : (args r N tx).threadAgent = thread r tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx, args, thread,
    warpSize]

/-- DD:44 `per_rank_buffer`. -/
private def perRank : Expr.Region :=
  { base := ⟨.global r, ⟨"per_rank_buffer"⟩, 0⟩, axes := Expr.denseAxes [N, N], dtype := .int }

/-- DD:47 `rank_prefix_matrix`. -/
private def prefixMatrix : Expr.Region :=
  { base := ⟨.global r, ⟨"rank_prefix_matrix"⟩, 0⟩, axes := Expr.denseAxes [N, N],
    dtype := .int }

/-- DD:91. -/
private def copy : Statement :=
  .invoke `T.copy [.pos (.ident `per_rank_buffer), .pos (.ident `rank_prefix_matrix)]

/-- The cursor at DD:91. -/
private def cursor : Cursor :=
  { names := [(`per_rank_buffer, .region (perRank r N)),
      (`rank_prefix_matrix, .region (prefixMatrix r N))], fixed := [], floats := none,
    todo := [copy] }

private def plan : FillPlan := fun _ => (0, 128, 1)

private def threads (tx : Nat) (t : Agent) : Option ScaleArgs :=
  if t = thread r tx then some (args r N tx) else none

/-- The per-thread library builds thread `tx`'s share at DD:91, in any frame of the cursor's
bindings. -/
theorem dd91_contract (tx : Nat) (f : Expr.Frame) (hf : f.names = (cursor r N).names) :
    Exec.contractFor (args r N tx).worker.toContext f copy (args r N tx).worker.agent
        (threadLibraryAt (args r N tx).worker.mode (args r N tx).worker.support
          (args r N tx).worker.rounding plan) =
      .ok (threadCopyContract (args r N tx).worker.rounding (thread r tx) (perRank r N)
        (prefixMatrix r N) 0 128 1) := by
  rw [ScaleArgs.worker_agent, args_agent]
  simp only [Exec.contractFor, hf]
  rfl

private theorem cursor_prefix : (cursor r N).localPrefix = .ok [copy] := rfl

private theorem cursor_cut (ctx : Exec.Worker) (layout) (f : Expr.Frame) :
    (cursor r N).cutAfter ctx layout f = .ok .finish := rfl

/-- Thread `tx`'s DD:91 segment in `threadLaunchAt` runs its share of the copy. -/
theorem dd91_launch_run (env : VeriTile.Dist.Launch Unit) (σ₀ : DistState) (tx : Nat)
    (σ : DistState) :
    (((threadLaunchAt plan env σ₀ (threads r N tx) [copy] []).program (thread r tx)).segment
        (.ok (cursor r N))).run σ =
      (threadCopyContract (args r N tx).worker.rounding (thread r tx) (perRank r N)
        (prefixMatrix r N) 0 128 1).run σ := by
  have hs : ∀ lib, Exec.stmtFx (args r N tx).worker copy lib =
      Exec.invokeFx (args r N tx).worker copy lib := fun _ => rfl
  simp only [threadLaunchAt, threadLaunch, threads, args_agent, if_true, ScaleArgs.agentProgram,
    Cursor.program, Cursor.checkedEffect, Cursor.effect, Exec.Fx.segment, cursor_prefix,
    show (cursor r N).pending = none from rfl, LocalWord.writeback, Exec.stmtsFx, hs,
    Exec.invokeFx, Exec.Fx.seq, Exec.Fx.cond, Exec.Fx.ok, bind, Except.bind, Cursor.frame,
    dd91_contract r N tx, Exec.applyContract, cursor_cut]
  cases (threadCopyContract (args r N tx).worker.rounding (thread r tx) (perRank r N)
    (prefixMatrix r N) 0 128 1).run σ <;> rfl

private theorem region_of_mem {x : Expr.Region} {p : Addr} (hp : p ∈ x.addrs) :
    p.region = x.base.region := by
  obtain ⟨_, -, rfl⟩ := List.mem_map.1 hp
  rfl

theorem dd91_admits (tx : Nat) : copyAdmits (thread r tx) (perRank r N) (prefixMatrix r N) =
    Bool.true := by
  unfold copyAdmits
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨⟨⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩, ?_⟩, copyIndices_map_nodup (addrs_nodup_dense2 rfl)⟩
  · simp [thread, cta, Agent.cta?, copySpace, perRank, prefixMatrix]
  · simp [copyDTypes, perRank, prefixMatrix]
  · simp [perRank, prefixMatrix, Region.extents]
  · simp [isFragment, perRank]
  · refine List.all_eq_true.2 fun p hp => ?_
    cases hq : (prefixMatrix r N).addrs.contains p
    · rfl
    · exfalso
      have h₁ := region_of_mem hp
      have h₂ := region_of_mem (List.contains_iff_mem.1 hq)
      rw [h₁] at h₂
      simp [perRank, prefixMatrix] at h₂

private theorem extents_eq : (prefixMatrix r N).extents = [N, N] := rfl

/-- At DD:91 with the width 1, thread `tx` copies exactly the element of row-major index `tx`. -/
theorem dd91_share (R : RoundingModel) (tx : Nat) (hN : N * N ≤ 128) (htx : tx < 128)
    (σ : DistState) :
    ∃ σ', (threadCopyContract R (thread r tx) (perRank r N) (prefixMatrix r N) 0 128 1).run σ =
        some σ' ∧
      (∀ s < N, ∀ c < N, s * N + c = tx →
        σ'.cell ((prefixMatrix r N).addrAt [s, c]) = σ.cell ((perRank r N).addrAt [s, c])) ∧
      ∀ p, (∀ s < N, ∀ c < N, s * N + c = tx → (prefixMatrix r N).addrAt [s, c] ≠ p) →
        σ'.cell p = σ.cell p := by
  have hok : ThreadCopyOk (thread r tx) (perRank r N) (prefixMatrix r N) 0 128 :=
    ⟨dd91_admits r N tx, rfl, by simp [agentThread?, thread, htx]⟩
  have hrun := Contract.run_eq_some_of_pre (σ := σ)
    (threadCopyContract R (thread r tx) (perRank r N) (prefixMatrix r N) 0 128 1) hok
  refine ⟨_, hrun, fun s hs c hc he => ?_, fun p hp => threadCopyContract_frame hrun ?_⟩
  · rw [threadCopyContract_read_at hrun rfl (by simp [extents_eq, inBounds, hs, hc])
      (by simp [extents_eq, flatIndex_two, fillOwner, agentThread?, thread, he, htx,
        Nat.mod_eq_of_lt])]
    simp [copyCell, floatDType?, prefixMatrix, perRank]
  · intro idx hidx ht
    rw [extents_eq] at hidx ht
    match idx, hidx with
    | [s, c], hidx =>
      simp only [inBounds, Bool.and_eq_true, decide_eq_true_eq] at hidx
      have hlt : s * N + c < 128 := by nlinarith
      simp only [flatIndex_two, fillOwner, Nat.div_one, Nat.mod_eq_of_lt hlt, Nat.zero_add,
        agentThread?, thread, Option.getD_some] at ht
      exact hp s hidx.1 c hidx.2.1 ht
    | [], h | [_], h | _ :: _ :: _ :: _, h => simp [inBounds] at h

private theorem squeeze_eq (hN : 2 ≤ N) : squeeze (prefixMatrix r N).extents = [N, N] := by
  rw [extents_eq]; simp [squeeze]; omega

/-- Control: the tile-level `copyContract`, which `libraryAt` builds for every thread, makes thread
0 write `rank_prefix_matrix[0, 1]`; its share in the partition does not, since thread 1 owns it. -/
theorem dd91_default_overlaps (R : RoundingModel) (hN : 2 ≤ N) (σ : DistState) :
    (prefixMatrix r N).addrAt [0, 1] ∈
        (copyContract R (thread r 0) (perRank r N) (prefixMatrix r N)).writes σ ∧
      (prefixMatrix r N).addrAt [0, 1] ∉
        (threadCopyContract R (thread r 0) (perRank r N) (prefixMatrix r N) 0 128 1).writes σ := by
  have hj : [0, 1] ∈ copyIndices (prefixMatrix r N) := by
    rw [copyIndices, squeeze_eq r N hN, mem_indices]
    simp [inBounds]; omega
  have he : expand (prefixMatrix r N).extents [0, 1] = [0, 1] := by
    have hN1 : N ≠ 1 := by omega
    rw [extents_eq]; simp [expand, hN1]
  refine ⟨List.mem_map.2 ⟨[0, 1], hj, by rw [he]⟩, fun hm => ?_⟩
  have h1 : (prefixMatrix r N).addrAt [0, 1] ∈ (copyShare (prefixMatrix r N) 0 128 1 1).map
      fun j => (prefixMatrix r N).addrAt (expand (prefixMatrix r N).extents j) :=
    List.mem_map.2 ⟨[0, 1], mem_copyShare.2 ⟨hj, by
      rw [squeeze_eq r N hN, flatIndex_two]; simp [fillOwner]⟩, by rw [he]⟩
  exact threadCopy_writes_disjoint (dd91_admits r N 0) (by decide : (0 : Nat) ≠ 1) hm h1

/-- Thread `tx`'s DD:91 segment in `threadLaunchAt` copies exactly the element of row-major index
`tx` of `rank_prefix_matrix` from `per_rank_buffer`, and leaves every other cell. -/
theorem dd91_launch_own_element (env : VeriTile.Dist.Launch Unit) (σ₀ : DistState) (tx : Nat)
    (hN : N * N ≤ 128) (htx : tx < 128) (σ : DistState) :
    ∃ σ', (((threadLaunchAt plan env σ₀ (threads r N tx) [copy] []).program (thread r tx)).segment
        (.ok (cursor r N))).run σ = some σ' ∧
      (∀ s < N, ∀ c < N, s * N + c = tx →
        σ'.cell ((prefixMatrix r N).addrAt [s, c]) = σ.cell ((perRank r N).addrAt [s, c])) ∧
      ∀ p, (∀ s < N, ∀ c < N, s * N + c = tx → (prefixMatrix r N).addrAt [s, c] ≠ p) →
        σ'.cell p = σ.cell p := by
  rw [dd91_launch_run]
  exact dd91_share r N _ tx hN htx σ

/-- Control: `libraryAt`, which `threadLaunch` keeps, builds the tile-level copy at DD:91 for every
thread. -/
theorem dd91_default_contract (tx : Nat) (f : Expr.Frame) (hf : f.names = (cursor r N).names) :
    Exec.contractFor (args r N tx).worker.toContext f copy (args r N tx).worker.agent =
      .ok (copyContract (args r N tx).worker.rounding (thread r tx) (perRank r N)
        (prefixMatrix r N)) := by
  rw [ScaleArgs.worker_agent, args_agent]
  simp only [Exec.contractFor, hf]
  rfl

/-! ## Refusal: a copy from global into shared memory (DL-131) -/

/-- A shared buffer of the DD:91 shape. -/
private def smem : Expr.Region :=
  { base := ⟨.shared (cta r), ⟨"smem"⟩, 0⟩, axes := Expr.denseAxes [N, N], dtype := .int }

private def loadFrame (σ : DistState) : Expr.Frame :=
  ⟨σ, [(`per_rank_buffer, .region (perRank r N)), (`smem, .region (smem r N))], [], none⟩

/-- `T.copy(per_rank_buffer, smem)`: global into shared memory, which the pinned lowering may lower
to a bulk TMA load, depending on the target. -/
private def copyIntoShared : Statement :=
  .invoke `T.copy [.pos (.ident `per_rank_buffer), .pos (.ident `smem)]

/-- The per-thread library refuses it by name. -/
theorem copy_into_shared_refused (tx : Nat) (σ : DistState) :
    Exec.contractFor (args r N tx).worker.toContext (loadFrame r N σ) copyIntoShared
        (args r N tx).worker.agent
        (threadLibraryAt (args r N tx).worker.mode (args r N tx).worker.support
          (args r N tx).worker.rounding plan) =
      .error threadCopyRefusal := rfl

end TileLangCopyPartitionTests

open VeriTile.TileLang in
section
#axiomsClean Ops.flatIndex_expand
#axiomsClean Ops.squeezeIdx_expand
#axiomsClean Ops.copyIndices_map_nodup
#axiomsClean Ops.copyShare_cover
#axiomsClean Ops.threadCopy_writes_disjoint
#axiomsClean Ops.threadCopyContract_sound
#axiomsClean Ops.threadCopyContract_read_at
#axiomsClean Ops.threadCopyContract_frame
#axiomsClean Ops.threadCopy_all
#axiomsClean Exec.threadCopyBuilder_sound
#axiomsClean Exec.threadLibraryAt_sound
#axiomsClean TileLangCopyPartitionTests.dd91_contract
#axiomsClean TileLangCopyPartitionTests.dd91_launch_run
#axiomsClean TileLangCopyPartitionTests.dd91_admits
#axiomsClean TileLangCopyPartitionTests.dd91_share
#axiomsClean TileLangCopyPartitionTests.dd91_launch_own_element
#axiomsClean TileLangCopyPartitionTests.dd91_default_overlaps
#axiomsClean TileLangCopyPartitionTests.dd91_default_contract
#axiomsClean TileLangCopyPartitionTests.copy_into_shared_refused
end
