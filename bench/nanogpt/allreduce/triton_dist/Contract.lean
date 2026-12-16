-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/reduce_scatter.py:639-662; ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/allreduce.py:333-384
-- Licence: MIT
-- Changes: transcribed to Lean; the reduction order of `kernel_ring_reduce_non_tma` as an S7 `ReduceOrder`
import VeriTile.Dist.Spec.AllReduce
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Value contract for the DDP gradient allreduce of K-N.23 (#220).

`allreduce_one_shot_push_intra_node_kernel` (`AR:333-384`) gathers every rank's
input into the symmetric buffer and then calls `kernel_ring_reduce_non_tma`
(`RS:639-662`) with `begin_idx = rank` and `NUM_SPLITS = world_size`. That helper
loads segment `(rank + 1) % n` and then adds segments `(i + rank + 1) % n` for
`i = 1, …, n - 1` (`RS:651-659`). `ringOrder` is that order as a signed S7.3
`ReduceOrder`, and `ring_allReduce_eq_sum` shows that it gives the S7.3 sum on every
rank. DDP divides that sum by the world size (`ddpMean`); the division is not in
`allreduce.py`.

This file states the value target only. No theorem here relates it to a launch,
a schedule or memory; the all-schedules proof is open on #220. -/

namespace VeriTile.Bench.NanoGPT.AllReduceTritonDist
open VeriTile.Dist
open scoped BigOperators

/-- Segment `(i + begin_idx + 1) % NUM_SPLITS` at ring step `i` (`RS:651`, `RS:656`). -/
def ringSegment (n : Nat) (r : Fin n) (i : Nat) : Fin n :=
  ⟨(i + r.val + 1) % n, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt)⟩

/-- `accum = load(segment 0)`, then `accum += load(segment i)` for
`i in range(1, NUM_SPLITS)` (`RS:651-659`). There is no leading zero. -/
def ringOrder (n : Nat) (r : Fin n) : ReduceOrder (Fin n) :=
  (List.range' 1 (n - 1)).foldl (fun acc i => .add acc (.input (ringSegment n r i)))
    (.input (ringSegment n r 0))

theorem ringOrder_leaves (n : Nat) (r : Fin n) :
    (ringOrder n r).leaves = (List.range n).map (ringSegment n r) := by
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt
  suffices h : ∀ (l : List Nat) (acc : ReduceOrder (Fin n)),
      (l.foldl (fun acc i => ReduceOrder.add acc (.input (ringSegment n r i))) acc).leaves =
        acc.leaves ++ l.map (ringSegment n r) by
    rw [ringOrder, h]
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    simp [ReduceOrder.leaves, List.range_succ_eq_map, List.range'_eq_map_range, Function.comp_def,
      Nat.add_comm]
  intro l
  induction l with
  | nil => intro acc; simp
  | cons i rest ih => intro acc; simp [ih, ReduceOrder.leaves]

theorem ringSegment_injOn (n : Nat) (r : Fin n) {i j : Nat} (hi : i < n) (hj : j < n)
    (h : ringSegment n r i = ringSegment n r j) : i = j := by
  have hv := congrArg Fin.val h
  simp only [ringSegment] at hv
  have hr := r.isLt
  -- each of `i + r + 1` and `j + r + 1` lies in `[1, 2n)`, so `% n` subtracts 0 or n
  have red (k : Nat) (hk : k < n) :
      (k + r.val + 1) % n = if k + r.val + 1 < n then k + r.val + 1 else k + r.val + 1 - n := by
    split
    · exact Nat.mod_eq_of_lt (by omega)
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  rw [red i hi, red j hj] at hv
  split at hv <;> split at hv <;> omega

/-- The ring visits every rank exactly once. -/
theorem ringOrder_covers (n : Nat) (r : Fin n) : (ringOrder n r).Covers := by
  rw [ReduceOrder.covers_iff_perm_finRange, ringOrder_leaves]
  apply List.perm_of_nodup_nodup_toFinset_eq _ (List.nodup_finRange n)
  · ext q
    simp only [List.mem_toFinset, List.mem_map, List.mem_range, List.mem_finRange, iff_true]
    -- step `(q + n - r - 1) % n` reaches `q`
    have hq := q.isLt
    have hr := r.isLt
    refine ⟨if r.val < q.val then q.val - r.val - 1 else q.val + n - r.val - 1, by split <;> omega, ?_⟩
    apply Fin.ext
    simp only [ringSegment]
    split
    · rw [show q.val - r.val - 1 + r.val + 1 = q.val by omega, Nat.mod_eq_of_lt hq]
    · rw [show q.val + n - r.val - 1 + r.val + 1 = q.val + n by omega, Nat.add_mod_right,
        Nat.mod_eq_of_lt hq]
  · rw [List.nodup_map_iff_inj_on List.nodup_range]
    intro i hi j hj h
    exact ringSegment_injOn n r (List.mem_range.mp hi) (List.mem_range.mp hj) h

/-- With the ring order of `kernel_ring_reduce_non_tma` on every rank and every
element, the S7.3 allreduce returns the sum over ranks on every rank. -/
theorem ring_allReduce_eq_sum {n : Nat} {ι : Type} (x : RankTensor n ι) (r : Fin n) (i : ι) :
    allReduce (fun r _ => ringOrder n r) x r i = ∑ q, x q i :=
  allReduce_eq_sum_of_covers _ x r i (ringOrder_covers n r)

/-- DDP's target: the mean of the gradients over ranks (KernelMap part 10). -/
noncomputable def ddpMean {n : Nat} {ι : Type} (x : RankTensor n ι) : RankTensor n ι :=
  fun r i => allReduce (fun r _ => ringOrder n r) x r i / n

theorem ddpMean_eq {n : Nat} {ι : Type} (x : RankTensor n ι) (r : Fin n) (i : ι) :
    ddpMean x r i = (∑ q, x q i) / n := by
  rw [ddpMean, ring_allReduce_eq_sum]

#axiomsClean ringOrder_leaves
#axiomsClean ringOrder_covers
#axiomsClean ring_allReduce_eq_sum
#axiomsClean ddpMean_eq
#print_trust_assumptions ring_allReduce_eq_sum
#print_trust_assumptions ddpMean_eq

namespace Example

/-- Rank 1 of 3 adds segments 2, 0, 1 in that order. -/
example : (ringOrder 3 1).leaves = [2, 0, 1] := by decide

/-- Non-vacuous witness: three ranks with gradients 1, 2 and 6 average to 3 on rank 1. -/
example : ddpMean (n := 3) (ι := Unit) (fun q _ => ([1, 2, 6] : List ℝ)[q.val]!) 1 () = 3 := by
  rw [ddpMean_eq, Fin.sum_univ_three]
  norm_num

/-- Negative: a ring that stops one step early (`range(1, NUM_SPLITS - 1)`) omits the
rank's own segment, and the sum differs. -/
def shortRing (n : Nat) (r : Fin n) : ReduceOrder (Fin n) :=
  (List.range' 1 (n - 2)).foldl (fun acc i => .add acc (.input (ringSegment n r i)))
    (.input (ringSegment n r 0))

theorem shortRing_wrong :
    allReduce (fun r _ => shortRing 2 r) (fun q (_ : Unit) => if q = 0 then (1 : ℝ) else 0) 0 () ≠
      ∑ q : Fin 2, (if q = 0 then (1 : ℝ) else 0) := by
  rw [Fin.sum_univ_two]
  norm_num [allReduce, shortRing, ringSegment, ReduceOrder.eval]

#axiomsClean shortRing_wrong

end Example
end VeriTile.Bench.NanoGPT.AllReduceTritonDist
