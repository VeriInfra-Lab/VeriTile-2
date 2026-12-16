-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py:125-133,180-197,230-234,260-268,283-291 and the cw candidate all_to_all_vdev_2d_offset_fixed.py:292-295
-- Licence: MIT
-- Changes: index arithmetic transcribed to Lean functions on natural numbers; the quoted lines below are byte-checked by check_sources.py.
import VeriTile.Dist.Spec.AllToAll
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D2 (#184), part 1: the all-to-all statement with the offset layout

This module states what V1 (`all_to_all_v_2d_kernel`, both public routes) computes, as one
signed S7 `AllToAllV` per local expert, and proves the index and offset part of it:

1. **Exchange (`exchange_writes_exactly_once`).** The SIMT loop of
   `exchange_split_offset_2d_intra_node` (pinned D2:180–197), run by every sender rank,
   writes each cell `k < nsplits` of each receiver's `out_splits`/`source_offset` exactly once,
   from sender `taskPeer k`, with the value that sender holds at `sendIdx d (taskExpert k)`.
   The theorem ranges over loop indices `idx < nsplits`; `exchange_thread_split` adds that the
   SIMT split `range(thread_idx, nsplits, threads_per_block)` of the single CTA `pid == 0`
   (D2:242) runs every such `idx` on exactly one thread.
2. **Task partition (`v1_partition`, `mem_v1Order`).** The CTA loop
   `for idx in range(pid, nsplits, num_pid)` with the round-robin shift (D2:283–285; the same
   loop heads the cw writeback loop, fixed D2:293–294) hands every task `k < nsplits` to
   exactly one `(pid, idx)`.
3. **Offset tables (`exclScan_gap`, `alignedScan_gap`).** The intended local offset table of
   D2:260–268 (flat exclusive scan for `MAJOR_ALIGN ≤ 1`; per-row aligned scan with
   `max(⌈·⌉_A, A)` row starts, D2:129–130, otherwise) leaves each task's receive interval
   before the next one (`ScanGap`).
4. **Statement (`pull_allToAllV`, `v1_offset_layout_allToAllV`).** Under `ScanGap`, the
   completed gets of D2:291 (`peer` decoded as at D2:290), applied in any order that covers
   every task, satisfy `AllToAllV (layout e)` for every expert `e`: rank `s`'s rows for
   expert `e` of rank `d` land at `local_split_offset[recvIdx s e]` of rank `d`.
5. **Negative (`off_by_one_fails`).** With a local offset table whose second entry is one too
   small, `ScanGap` fails, the layout is not `WellFormed`, no receive buffer satisfies its
   `AllToAllV`, and the pull of V1 itself violates the correct statement.

**Named premises and scope (not proved here; see the remaining steps in the PR).**
- `ScanGap` is a hypothesis of `pull_allToAllV`. That the compiled scan computes
  `exclScan`/`alignedScan` is not proved here: it rests on the warp scan (D2:71, 82, 111, 121
  and the `__shfl_sync_i32` at D2:128), which needs the A16 warp-shuffle premise; per #1137,
  a ledger row citing A16 first needs the clause-by-clause review.
- The gets are modeled as completed row copies applied one after another. NBI completion,
  the visibility of the exchanged metadata (rank CAS, A14 handoff), the cooperative grid
  barrier (A9), races and progress are not covered. Token rows are rows; the byte
  scaling by `token_stride` and the int32/int64 casts are not modeled (no overflow claim).
  Send and receive buffers are unbounded here: no claim that the rows fit the source's
  `max_num_token` buffers (D2:697–698).
- `inOff` is arbitrary: the rank-major route computes it by a flat exclusive scan of
  `in_splits` (D2:165–173), the expert-major route takes it from the caller.

Pinned lines, byte-checked against the pinned source by `check_sources.py`:

pinned D2:125-133
```python
                for k in range(num_tiles_this_iter):
                    g_tile_id = i * num_warps + k
                    if (g_tile_id + 1) % num_tiles_per_row == 0:
                        row_end_sum = __shfl_sync_i32(0xFFFFFFFF, prefix_inclusive, k)
                        aligned_val = (row_end_sum + MAJOR_ALIGN - 1) // MAJOR_ALIGN * MAJOR_ALIGN
                        aligned_val = tl.maximum(aligned_val, MAJOR_ALIGN)
                        delta = aligned_val - row_end_sum
                        if lane_id >= k:
                            prefix_inclusive += delta
```

pinned D2:180-197
```python
        for idx in range(thread_idx, nsplits, threads_per_block):
            if rank_in_row:
                peer_off = idx // num_expert_per_rank
                peer = (rank + peer_off) % world_size
                e = idx % num_expert_per_rank
                dst_offset = e * world_size + rank
                ld_idx = peer * num_expert_per_rank + e
            else:
                peer = idx % world_size
                e = idx // world_size
                dst_offset = rank * num_expert_per_rank + e
                ld_idx = idx
            split_val = ld(in_splits + ld_idx)
            offset_val = ld(in_offset + ld_idx)
            remote_out_splits = dl.symm_at(out_splits, peer)
            remote_source_offset = dl.symm_at(source_offset, peer)
            st(remote_out_splits + dst_offset, split_val)
            st(remote_source_offset + dst_offset, offset_val)
```

pinned D2:230-234
```python
    nsplits = world_size * num_expert_per_rank
    if rank_in_row:
        M, N = world_size, num_expert_per_rank
    else:
        M, N = num_expert_per_rank, world_size
```

pinned D2:260-268
```python
        single_block_prefix_sum_kernel_scan_scan(
            out_splits,
            partial_sum_ptr,
            local_split_offset,  # as the output
            N,
            M,  # important: now `M` is the minor size after transpose
            num_warps=num_warps,
            MAJOR_ALIGN=MAJOR_ALIGN,
        )
```

pinned D2:283-291
```python
    rr_shift = rank if rank_in_row else rank * num_expert_per_rank  # round-robin
    for idx in range(pid, nsplits, num_pid):
        task_id = (idx + rr_shift) % nsplits
        chunk_size_bytes = tl.cast(tl.load(out_splits + task_id), tl.int64) * token_stride_bytes_i64
        read_offset = tl.cast(tl.load(source_offset + task_id), tl.int64) * token_stride_i64
        local_off = tl.load(local_split_offset + task_id)
        write_offset = tl.cast(local_off, tl.int64) * token_stride_i64
        peer = task_id % M if rank_in_row else task_id // M  # important: splits/offs are transposed, using `M` instead of `N` to compute peer
        libshmem_device.getmem_nbi_block(recv_data + write_offset, send_data + read_offset, chunk_size_bytes, peer)
```

fixed D2:292-295
```python
    barrier_on_this_grid(grid_barrier, launch_cooperative_grid)
    for idx in range(pid, nsplits, num_pid):
        task_id = (idx + rr_shift) % nsplits
        tl.store(source_offset + task_id, tl.load(local_split_offset + task_id))
```
-/

namespace VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
open VeriTile.Dist

/-! ## Arithmetic helpers -/

theorem divmod_of {b q r : Nat} (hr : r < b) : (q * b + r) / b = q ∧ (q * b + r) % b = r :=
  (Nat.div_mod_unique (by omega)).mpr ⟨by rw [Nat.add_comm, Nat.mul_comm], hr⟩

theorem mod_cancel_right {n a b c : Nat} (ha : a < n) (hb : b < n)
    (h : (a + c) % n = (b + c) % n) : a = b := by
  have h' : a ≡ b [MOD n] := Nat.ModEq.add_right_cancel' c h
  unfold Nat.ModEq at h'
  rwa [Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at h'

theorem mod_shift_surj {n c k : Nat} (hk : k < n) :
    ((k + (n - c % n)) % n + c) % n = k := by
  have hn : 0 < n := by omega
  have hc := Nat.mod_lt c hn
  have hdec := Nat.mod_add_div c n
  rw [Nat.mod_add_mod]
  have e : k + (n - c % n) + c = k + n * (c / n + 1) := by
    rw [Nat.mul_succ]; generalize n * (c / n) = t at hdec ⊢; omega
  rw [e, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hk]

theorem lt_mul_of {q b r n : Nat} (hq : q < n) (hr : r < b) : q * b + r < n * b :=
  calc q * b + r < q * b + b := by omega
    _ = (q + 1) * b := by rw [Nat.succ_mul]
    _ ≤ n * b := Nat.mul_le_mul_right _ hq

/-- Python `range(start, stop, step)` for `0 < step`. -/
def pyRange (start stop step : Nat) : List Nat :=
  List.range' start ((stop - start + step - 1) / step) step

theorem mem_pyRange {start stop step idx : Nat} (hstep : 0 < step) (hstart : start < step) :
    idx ∈ pyRange start stop step ↔ idx < stop ∧ idx % step = start := by
  unfold pyRange
  rw [List.mem_range']
  constructor
  · rintro ⟨i, hi, rfl⟩
    refine ⟨?_, ?_⟩
    · have h1 := (Nat.le_div_iff_mul_le hstep).mp (Nat.lt_iff_add_one_le.mp hi)
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm i step] at h1
      generalize step * i = t at h1 ⊢
      omega
    · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hstart]
  · rintro ⟨hlt, hmod⟩
    have hdec := Nat.mod_add_div idx step
    refine ⟨idx / step, ?_, ?_⟩
    · apply Nat.lt_iff_add_one_le.mpr
      apply (Nat.le_div_iff_mul_le hstep).mpr
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
      generalize step * (idx / step) = t at hdec ⊢
      omega
    · omega

/-! ## Routes and the transcribed index arithmetic -/

/-- One V1 call: `world_size = W`, `num_expert_per_rank = E`, and the route
(`rank_in_row = True` for the rank-major public wrapper D2:717–733,
`False` for the expert-major one D2:736–752). -/
structure Route where
  W : Nat
  E : Nat
  rankInRow : Bool

namespace Route
variable (p : Route)

/-- D2:230 `nsplits = world_size * num_expert_per_rank`. -/
def nsplits : Nat := p.W * p.E

/-- D2:182–183, 188: the exchange's `peer`. -/
def exPeer (rank idx : Nat) : Nat :=
  if p.rankInRow then (rank + idx / p.E) % p.W else idx % p.W

/-- D2:184, 189: the exchange's `e`. -/
def exExpert (idx : Nat) : Nat :=
  if p.rankInRow then idx % p.E else idx / p.W

/-- D2:185, 190: the exchange's `dst_offset`. -/
def exDst (rank idx : Nat) : Nat :=
  if p.rankInRow then p.exExpert idx * p.W + rank else rank * p.E + p.exExpert idx

/-- D2:186, 191: the exchange's `ld_idx`. -/
def exLd (rank idx : Nat) : Nat :=
  if p.rankInRow then p.exPeer rank idx * p.E + p.exExpert idx else idx

/-- Index in a sender's `in_splits`/`in_offset` of its rows for expert `e` of rank `d`. -/
def sendIdx (d e : Nat) : Nat := if p.rankInRow then d * p.E + e else e * p.W + d

/-- Index in a receiver's `out_splits`/`source_offset`/`local_split_offset` of the rows
from rank `s` for its expert `e` (the exchange's `dst_offset` for sender `s`). -/
def recvIdx (s e : Nat) : Nat := if p.rankInRow then e * p.W + s else s * p.E + e

/-- D2:231–234 `M`. -/
def M : Nat := if p.rankInRow then p.W else p.E

/-- D2:290 `peer = task_id % M if rank_in_row else task_id // M`. -/
def taskPeer (k : Nat) : Nat := if p.rankInRow then k % p.M else k / p.M

/-- The expert of task `k` (inverse of `recvIdx` together with `taskPeer`). -/
def taskExpert (k : Nat) : Nat := if p.rankInRow then k / p.W else k % p.E

/-- D2:283 `rr_shift`. -/
def rrShift (rank : Nat) : Nat := if p.rankInRow then rank else rank * p.E

theorem recvIdx_decode {s e : Nat} (hs : s < p.W) (he : e < p.E) :
    p.recvIdx s e < p.nsplits ∧ p.taskPeer (p.recvIdx s e) = s ∧
      p.taskExpert (p.recvIdx s e) = e := by
  obtain ⟨W, E, r⟩ := p
  try dsimp only [nsplits] at *
  cases r
  · simp only [recvIdx, taskPeer, taskExpert, M, Bool.false_eq_true, if_false]
    exact ⟨lt_mul_of hs he, (divmod_of he).1, (divmod_of he).2⟩
  · simp only [recvIdx, taskPeer, taskExpert, M, if_true]
    exact ⟨by rw [Nat.mul_comm W E]; exact lt_mul_of he hs, (divmod_of hs).2, (divmod_of hs).1⟩

theorem task_decode {k : Nat} (hk : k < p.nsplits) :
    p.taskPeer k < p.W ∧ p.taskExpert k < p.E ∧ p.recvIdx (p.taskPeer k) (p.taskExpert k) = k := by
  obtain ⟨W, E, r⟩ := p
  try dsimp only [nsplits] at *
  have hW : 0 < W := Nat.pos_of_ne_zero (by rintro rfl; simp at hk)
  have hE : 0 < E := Nat.pos_of_ne_zero (by rintro rfl; simp at hk)
  cases r
  · simp only [recvIdx, taskPeer, taskExpert, M, Bool.false_eq_true, if_false]
    exact ⟨(Nat.div_lt_iff_lt_mul hE).mpr hk, Nat.mod_lt _ hE, Nat.div_add_mod' k E⟩
  · simp only [recvIdx, taskPeer, taskExpert, M, if_true]
    exact ⟨Nat.mod_lt _ hW, (Nat.div_lt_iff_lt_mul hW).mpr (by rw [Nat.mul_comm]; exact hk),
      Nat.div_add_mod' k W⟩

theorem ex_bounds {rank idx : Nat} (hr : rank < p.W) (hi : idx < p.nsplits) :
    p.exPeer rank idx < p.W ∧ p.exExpert idx < p.E := by
  obtain ⟨W, E, r⟩ := p
  try dsimp only [nsplits] at *
  have hW : 0 < W := by omega
  have hE : 0 < E := Nat.pos_of_ne_zero (by rintro rfl; simp at hi)
  cases r
  · simp only [exPeer, exExpert, Bool.false_eq_true, if_false]
    exact ⟨Nat.mod_lt _ hW, (Nat.div_lt_iff_lt_mul hW).mpr (by rw [Nat.mul_comm]; exact hi)⟩
  · simp only [exPeer, exExpert, if_true]
    exact ⟨Nat.mod_lt _ hW, Nat.mod_lt _ hE⟩

theorem ex_ld (rank idx : Nat) : p.exLd rank idx = p.sendIdx (p.exPeer rank idx) (p.exExpert idx) := by
  obtain ⟨W, E, r⟩ := p
  try dsimp only [nsplits] at *
  cases r
  · simp only [exLd, sendIdx, exPeer, exExpert, Bool.false_eq_true, if_false]
    exact (Nat.div_add_mod' idx W).symm
  · simp only [exLd, sendIdx, if_true]

theorem ex_dst (rank idx : Nat) : p.exDst rank idx = p.recvIdx rank (p.exExpert idx) := by
  obtain ⟨W, E, r⟩ := p
  try dsimp only [nsplits] at *
  cases r <;> simp only [exDst, recvIdx, Bool.false_eq_true, if_false, if_true]

theorem ex_unique {rank i₁ i₂ : Nat} (hr : rank < p.W) (h₁ : i₁ < p.nsplits) (h₂ : i₂ < p.nsplits)
    (hp : p.exPeer rank i₁ = p.exPeer rank i₂) (he : p.exExpert i₁ = p.exExpert i₂) : i₁ = i₂ := by
  obtain ⟨W, E, r⟩ := p
  try dsimp only [nsplits] at *
  have hW : 0 < W := by omega
  have hE : 0 < E := Nat.pos_of_ne_zero (by rintro rfl; simp at h₁)
  cases r
  · simp only [exPeer, exExpert, Bool.false_eq_true, if_false] at hp he
    rw [← Nat.div_add_mod' i₁ W, ← Nat.div_add_mod' i₂ W, hp, he]
  · simp only [exPeer, exExpert, if_true] at hp he
    have q₁ : i₁ / E < W := (Nat.div_lt_iff_lt_mul hE).mpr h₁
    have q₂ : i₂ / E < W := (Nat.div_lt_iff_lt_mul hE).mpr h₂
    rw [Nat.add_comm rank, Nat.add_comm rank] at hp
    have hq := mod_cancel_right q₁ q₂ hp
    rw [← Nat.div_add_mod' i₁ E, ← Nat.div_add_mod' i₂ E, hq, he]

theorem ex_exists {rank d e : Nat} (hr : rank < p.W) (hd : d < p.W) (he : e < p.E) :
    ∃ idx, idx < p.nsplits ∧ p.exPeer rank idx = d ∧ p.exExpert idx = e := by
  obtain ⟨W, E, r⟩ := p
  try dsimp only [nsplits] at *
  cases r
  · refine ⟨e * W + d, by rw [Nat.mul_comm W E]; exact lt_mul_of he hd, ?_, ?_⟩
    · simp only [exPeer, Bool.false_eq_true, if_false]; exact (divmod_of hd).2
    · simp only [exExpert, Bool.false_eq_true, if_false]; exact (divmod_of hd).1
  · have hq : (d + (W - rank % W)) % W < W := Nat.mod_lt _ (by omega)
    refine ⟨(d + (W - rank % W)) % W * E + e, lt_mul_of hq he, ?_, ?_⟩
    · simp only [exPeer, if_true]
      rw [(divmod_of he).1, Nat.add_comm rank]
      exact mod_shift_surj hd
    · simp only [exExpert, if_true]; exact (divmod_of he).2

/-! ## 1. The split/offset exchange writes each receiver cell exactly once -/

/-- **Headline 1 (exchange, D2:180–197).** For every receiver `d` and cell `k < nsplits`,
exactly one pair (sender rank `s`, loop index `idx`) of the exchange loops of all ranks stores to
cell `k` of rank `d` (`dst_offset` on `peer`), and that writer is rank `taskPeer k` loading its
own entry `sendIdx d (taskExpert k)` (`ld_idx`). -/
theorem exchange_writes_exactly_once {d k : Nat} (hd : d < p.W) (hk : k < p.nsplits) :
    (∃! w : Nat × Nat, w.1 < p.W ∧ w.2 < p.nsplits ∧ p.exPeer w.1 w.2 = d ∧ p.exDst w.1 w.2 = k) ∧
    (∀ s idx, s < p.W → idx < p.nsplits → p.exPeer s idx = d → p.exDst s idx = k →
      s = p.taskPeer k ∧ p.exLd s idx = p.sendIdx d (p.taskExpert k)) := by
  have writer : ∀ s idx, s < p.W → idx < p.nsplits → p.exPeer s idx = d → p.exDst s idx = k →
      s = p.taskPeer k ∧ p.exExpert idx = p.taskExpert k := by
    intro s idx hs hidx hp hdst
    obtain ⟨_, he⟩ := p.ex_bounds hs hidx
    rw [ex_dst] at hdst
    obtain ⟨_, h1, h2⟩ := p.recvIdx_decode hs he
    rw [hdst] at h1 h2
    exact ⟨h1.symm, h2.symm⟩
  refine ⟨?_, ?_⟩
  · obtain ⟨hs, he, hrec⟩ := p.task_decode hk
    obtain ⟨idx, hidx, hp, hex⟩ := p.ex_exists hs hd he
    refine ⟨(p.taskPeer k, idx), ⟨hs, hidx, hp, by rw [ex_dst, hex, hrec]⟩, ?_⟩
    rintro ⟨s', idx'⟩ ⟨hs', hidx', hp', hdst'⟩
    obtain ⟨rfl, he'⟩ := writer s' idx' hs' hidx' hp' hdst'
    exact Prod.ext rfl (p.ex_unique hs hidx' hidx (hp'.trans hp.symm) (he'.trans hex.symm))
  · intro s idx hs hidx hp hdst
    obtain ⟨h1, h2⟩ := writer s idx hs hidx hp hdst
    exact ⟨h1, by rw [ex_ld, hp, h2]⟩

/-- The exchange runs in the single CTA `pid == 0` (D2:242). Its SIMT loop
`for idx in range(thread_idx, nsplits, threads_per_block)` (D2:180) gives every `idx < nsplits`
to exactly one thread `thread_idx < threads_per_block`. -/
theorem exchange_thread_split (tpb : Nat) (htpb : 0 < tpb) {idx : Nat} (hidx : idx < p.nsplits) :
    ∃! t, t < tpb ∧ idx ∈ pyRange t p.nsplits tpb := by
  refine ⟨idx % tpb, ⟨Nat.mod_lt _ htpb, (mem_pyRange htpb (Nat.mod_lt _ htpb)).mpr ⟨hidx, rfl⟩⟩, ?_⟩
  rintro t ⟨ht, hm⟩
  exact ((mem_pyRange htpb ht).mp hm).2.symm

/-! ## 2. The V1 CTA loop partitions the tasks -/

/-- Tasks visited by all CTAs of rank `rank` in the get loop D2:284–285 (and in the cw
writeback loop, fixed D2:293–294), CTA by CTA. -/
def v1Order (rank numPid : Nat) : List Nat :=
  (List.range numPid).flatMap fun pid =>
    (pyRange pid p.nsplits numPid).map fun idx => (idx + p.rrShift rank) % p.nsplits

/-- **Headline 2 (task partition, D2:283–285).** For `0 < num_pid`, every task `k < nsplits`
is visited by exactly one `(pid, idx)` with `pid < num_pid` and `idx ∈ range(pid, nsplits, num_pid)`. -/
theorem v1_partition (rank numPid : Nat) (hnp : 0 < numPid) {k : Nat} (hk : k < p.nsplits) :
    ∃! q : Nat × Nat, q.1 < numPid ∧ q.2 ∈ pyRange q.1 p.nsplits numPid ∧
      (q.2 + p.rrShift rank) % p.nsplits = k := by
  have hn : 0 < p.nsplits := by omega
  let idx := (k + (p.nsplits - p.rrShift rank % p.nsplits)) % p.nsplits
  have hidx : idx < p.nsplits := Nat.mod_lt _ hn
  refine ⟨(idx % numPid, idx), ⟨Nat.mod_lt _ hnp, (mem_pyRange hnp (Nat.mod_lt _ hnp)).mpr
    ⟨hidx, rfl⟩, mod_shift_surj hk⟩, ?_⟩
  rintro ⟨pid, i⟩ ⟨hpid, hi, hk'⟩
  obtain ⟨hilt, hmod⟩ := (mem_pyRange hnp hpid).mp hi
  have : i = idx := mod_cancel_right hilt hidx (hk'.trans (mod_shift_surj hk).symm)
  subst this
  simp only [hmod]

theorem mem_v1Order (rank numPid : Nat) (hnp : 0 < numPid) (k : Nat) :
    k ∈ p.v1Order rank numPid ↔ k < p.nsplits := by
  constructor
  · intro h
    simp only [v1Order, List.mem_flatMap, List.mem_map] at h
    obtain ⟨_, _, idx, hi, rfl⟩ := h
    have hn : 0 < p.nsplits := by
      rcases Nat.eq_zero_or_pos p.nsplits with h0 | h0
      · simp only [pyRange, h0, Nat.zero_sub, Nat.zero_add] at hi
        rw [Nat.div_eq_of_lt (by omega)] at hi
        simp at hi
      · exact h0
    exact Nat.mod_lt _ hn
  · intro hk
    obtain ⟨⟨pid, idx⟩, ⟨hpid, hi, hk'⟩, _⟩ := p.v1_partition rank numPid hnp hk
    simp only [v1Order, List.mem_flatMap, List.mem_map, List.mem_range]
    exact ⟨pid, hpid, idx, hi, hk'⟩

/-! ## 3. Offset tables -/

/-- Each task's receive interval ends before the next task's begins. -/
def ScanGap (off x : Nat → Nat) (n : Nat) : Prop :=
  ∀ k < n, k + 1 < n → off k + x k ≤ off (k + 1)

theorem ScanGap.le {off x : Nat → Nat} {n : Nat} (h : ScanGap off x n) {a b : Nat}
    (hab : a < b) (hb : b < n) : off a + x a ≤ off b := by
  induction b, hab using Nat.le_induction with
  | base => exact h a (by omega) hb
  | succ b hab ih =>
    have := ih (by omega)
    have := h b (by omega) hb
    omega

/-- Flat exclusive prefix sum (the `MAJOR_ALIGN <= 1` branch, D2:56–93). -/
def exclScan (x : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => exclScan x k + x k

theorem exclScan_gap (x : Nat → Nat) (n : Nat) : ScanGap (exclScan x) x n :=
  fun _ _ _ => Nat.le_refl _

/-- D2:129–130: `max(⌈v / A⌉ · A, A)`. -/
def alignUp (A v : Nat) : Nat := max ((v + A - 1) / A * A) A

theorem le_alignUp {A : Nat} (hA : 0 < A) (v : Nat) : v ≤ alignUp A v := by
  unfold alignUp
  have h := Nat.div_add_mod (v + A - 1) A
  have hr := Nat.mod_lt (v + A - 1) hA
  rw [Nat.mul_comm] at h
  refine le_max_of_le_left ?_
  generalize (v + A - 1) / A * A = t at h ⊢
  omega

/-- Start of row `r` in the aligned scan of an `R × N` table (rows of length `N`):
the next row starts at `alignUp A` of the current row's end (D2:125–133). -/
def rowStart (A N : Nat) (x : Nat → Nat) : Nat → Nat
  | 0 => 0
  | r + 1 => alignUp A (rowStart A N x r + exclScan (fun c => x (r * N + c)) N)

/-- The aligned exclusive scan (the `MAJOR_ALIGN > 1` branch, D2:95–142). -/
def alignedScan (A N : Nat) (x : Nat → Nat) (k : Nat) : Nat :=
  rowStart A N x (k / N) + exclScan (fun c => x (k / N * N + c)) (k % N)

/-- **Headline 3 (aligned offsets).** Row alignment only inserts gaps. -/
theorem alignedScan_gap {A N : Nat} (hA : 0 < A) (hN : 0 < N) (x : Nat → Nat) (n : Nat) :
    ScanGap (alignedScan A N x) x n := by
  intro k _ _
  have hk := Nat.div_add_mod' k N
  have hc := Nat.mod_lt k hN
  unfold alignedScan
  generalize k / N = r at hk ⊢
  generalize k % N = c at hk hc ⊢
  subst hk
  by_cases hlast : c + 1 < N
  · obtain ⟨h1, h2⟩ := divmod_of (q := r) hlast
    have e : r * N + c + 1 = r * N + (c + 1) := by omega
    rw [e, h1, h2]
    exact Nat.le_of_eq (Nat.add_assoc _ _ _)
  · have hcN : c + 1 = N := by omega
    have e : r * N + c + 1 = (r + 1) * N + 0 := by rw [Nat.succ_mul]; omega
    obtain ⟨h1, h2⟩ := divmod_of (q := r + 1) hN
    rw [e, h1, h2]
    simp only [rowStart, exclScan, Nat.add_zero]
    refine le_trans ?_ (le_alignUp hA _)
    subst hcN
    exact Nat.le_of_eq (Nat.add_assoc _ _ _)

/-! ## 4. The all-to-all statement with the offset layout -/

/-- Receiver `d`'s `out_splits` after the exchange (Headline 1). -/
def outSplits (inSplits : Nat → Nat → Nat) (d k : Nat) : Nat :=
  inSplits (p.taskPeer k) (p.sendIdx d (p.taskExpert k))

/-- Receiver `d`'s `source_offset` after the exchange (Headline 1). -/
def srcOff (inOff : Nat → Nat → Nat) (d k : Nat) : Nat :=
  inOff (p.taskPeer k) (p.sendIdx d (p.taskExpert k))

/-- The intended `local_split_offset` of receiver `d` (D2:260–268): the scan has
`N` rows and `M` columns, so for `MAJOR_ALIGN > 1` each of the `N` rows has length `M`. -/
def localOffSpec (A : Nat) (inSplits : Nat → Nat → Nat) (d : Nat) : Nat → Nat :=
  if A ≤ 1 then exclScan (p.outSplits inSplits d) else alignedScan A p.M (p.outSplits inSplits d)

/-- The signed S7 layout of expert `e`: rank `s` sends `in_splits_s[sendIdx d e]` rows,
starting at `in_offset_s[sendIdx d e]`, to rank `d`, where they land at
`local_split_offset_d[recvIdx s e]`. -/
def layout (inSplits inOff localOff : Nat → Nat → Nat) (e : Nat) : AllToAllLayout p.W where
  count s d := inSplits s.val (p.sendIdx d.val e)
  sendOffset s d := inOff s.val (p.sendIdx d.val e)
  recvOffset d s := localOff d.val (p.recvIdx s.val e)

variable {ι : Type}

/-- Row `row` of receiver `d` is written by the completed get of task `k` (D2:291). -/
def Touch (inSplits localOff : Nat → Nat → Nat) (d k : Nat) (row : Nat × ι) : Prop :=
  p.taskPeer k < p.W ∧ localOff d k ≤ row.1 ∧ row.1 < localOff d k + p.outSplits inSplits d k

instance (inSplits localOff : Nat → Nat → Nat) (d k : Nat) (row : Nat × ι) :
    Decidable (p.Touch inSplits localOff d k row) := by
  unfold Touch; infer_instance

/-- The value that get of task `k` writes there. -/
noncomputable def getVal (inOff localOff : Nat → Nat → Nat) (send : RankTensor p.W (Nat × ι))
    (d k : Nat) (row : Nat × ι) : ℝ :=
  if h : p.taskPeer k < p.W then send ⟨p.taskPeer k, h⟩ (p.srcOff inOff d k + (row.1 - localOff d k), row.2)
  else 0

/-- Receive buffers after the completed gets of each rank, applied in the order `order d`. -/
noncomputable def pull (inSplits inOff localOff : Nat → Nat → Nat) (order : Nat → List Nat)
    (send init : RankTensor p.W (Nat × ι)) : RankTensor p.W (Nat × ι) :=
  fun d => (order d.val).foldl
    (fun b k => fun row => if p.Touch inSplits localOff d.val k row then
      p.getVal inOff localOff send d.val k row else b row) (init d)

theorem foldl_overwrite {κ ρ : Type} (T : κ → ρ → Prop) [∀ k r, Decidable (T k r)]
    (V : κ → ρ → ℝ) (l : List κ) (buf : ρ → ℝ) (row : ρ) (v : ℝ)
    (hall : ∀ k ∈ l, T k row → V k row = v) (hstart : buf row = v ∨ ∃ k ∈ l, T k row) :
    l.foldl (fun b k => fun r => if T k r then V k r else b r) buf row = v := by
  induction l generalizing buf with
  | nil => simpa using hstart
  | cons a l ih =>
    simp only [List.foldl_cons]
    apply ih _ (fun k hk => hall k (List.mem_cons_of_mem a hk))
    by_cases ha : T a row
    · exact Or.inl (by simp only [ha, if_true]; exact hall a List.mem_cons_self ha)
    · simp only [ha, if_false]
      rcases hstart with h | ⟨k, hk, hT⟩
      · exact Or.inl h
      · rcases List.mem_cons.mp hk with rfl | hk
        · exact absurd hT ha
        · exact Or.inr ⟨k, hk, hT⟩

/-- Distinct tasks of one receiver have disjoint receive intervals. -/
theorem tasks_disjoint {x off : Nat → Nat} (hgap : ScanGap off x p.nsplits) {k k' row : Nat}
    (hk : k < p.nsplits) (hk' : k' < p.nsplits) (hne : k ≠ k')
    (h : off k ≤ row ∧ row < off k + x k) (h' : off k' ≤ row ∧ row < off k' + x k') : False := by
  rcases Nat.lt_or_gt_of_ne hne with hlt | hlt
  · have := hgap.le hlt hk'; omega
  · have := hgap.le hlt hk; omega

/-- **Headline 4 (the statement).** If each receiver's local offset table leaves gaps
(`ScanGap`, a named premise), the completed gets of D2:291 applied in any order that covers
every task satisfy the signed S7 `AllToAllV` of every expert's layout. -/
theorem pull_allToAllV (inSplits inOff localOff : Nat → Nat → Nat)
    (hgap : ∀ d < p.W, ScanGap (localOff d) (p.outSplits inSplits d) p.nsplits)
    (order : Nat → List Nat) (hcover : ∀ d < p.W, ∀ k < p.nsplits, k ∈ order d)
    (hrange : ∀ d < p.W, ∀ k ∈ order d, k < p.nsplits)
    (send init : RankTensor p.W (Nat × ι)) {e : Nat} (he : e < p.E) :
    AllToAllV (p.layout inSplits inOff localOff e) send
      (p.pull inSplits inOff localOff order send init) := by
  intro s d i hi j
  obtain ⟨hkn, hps, hpe⟩ := p.recvIdx_decode s.isLt he
  have hcnt : p.outSplits inSplits d.val (p.recvIdx s.val e) = inSplits s.val (p.sendIdx d.val e) := by
    simp only [outSplits, hps, hpe]
  have hsrc : p.srcOff inOff d.val (p.recvIdx s.val e) = inOff s.val (p.sendIdx d.val e) := by
    simp only [srcOff, hps, hpe]
  simp only [layout] at hi ⊢
  apply foldl_overwrite
  · intro k' hk' hT
    by_cases hkk : k' = p.recvIdx s.val e
    · subst hkk
      simp only [getVal, hps, s.isLt, dif_pos, hsrc, Nat.add_sub_cancel_left]
    · exfalso
      refine p.tasks_disjoint (hgap d.val d.isLt) (hrange d.val d.isLt k' hk') hkn hkk
        ⟨hT.2.1, hT.2.2⟩ ⟨Nat.le_add_right _ _, ?_⟩
      rw [hcnt]; omega
  · refine Or.inr ⟨p.recvIdx s.val e, hcover d.val d.isLt _ hkn, ?_, Nat.le_add_right _ _, ?_⟩
    · rw [hps]; exact s.isLt
    · rw [hcnt]; omega

/-- Under the same premise, each expert's layout is signed-S7 `WellFormed`. -/
theorem layout_wellFormed (inSplits inOff localOff : Nat → Nat → Nat)
    (hgap : ∀ d < p.W, ScanGap (localOff d) (p.outSplits inSplits d) p.nsplits)
    {e : Nat} (he : e < p.E) : (p.layout inSplits inOff localOff e).WellFormed := by
  intro d s₁ s₂ row h₁ h₂
  obtain ⟨hk₁, hp₁, he₁⟩ := p.recvIdx_decode s₁.isLt he
  obtain ⟨hk₂, hp₂, he₂⟩ := p.recvIdx_decode s₂.isLt he
  by_cases hkk : p.recvIdx s₁.val e = p.recvIdx s₂.val e
  · apply Fin.ext; rw [← hp₁, ← hp₂, hkk]
  · exfalso
    simp only [AllToAllLayout.Receives, layout] at h₁ h₂
    refine p.tasks_disjoint (x := p.outSplits inSplits d.val) (row := row) (hgap d.val d.isLt) hk₁ hk₂ hkk ?_ ?_
    · simp only [outSplits, hp₁, he₁]; exact h₁
    · simp only [outSplits, hp₂, he₂]; exact h₂

/-- **Headline 4′ (V1 with its own tables and its own order).** With the intended local
offset table (`localOffSpec`, either alignment branch) and the CTA order of D2:283–285 for
any `0 < num_pid`, V1's completed gets satisfy `AllToAllV` for every expert. -/
theorem v1_offset_layout_allToAllV (A : Nat) (inSplits inOff : Nat → Nat → Nat)
    (numPid : Nat) (hnp : 0 < numPid) (hW : 0 < p.W) (hE : 0 < p.E)
    (send init : RankTensor p.W (Nat × ι)) {e : Nat} (he : e < p.E) :
    AllToAllV (p.layout inSplits inOff (p.localOffSpec A inSplits) e) send
      (p.pull inSplits inOff (p.localOffSpec A inSplits) (fun d => p.v1Order d numPid) send init) := by
  apply p.pull_allToAllV
  · intro d _
    unfold localOffSpec
    split
    · exact exclScan_gap _ _
    · have hM : 0 < p.M := by unfold M; split <;> assumption
      exact alignedScan_gap (by omega) hM _ _
  · intro d _ k hk; exact (p.mem_v1Order d numPid hnp k).mpr hk
  · intro d _ k hk; exact (p.mem_v1Order d numPid hnp k).mp hk
  · exact he

end Route

/-! ## 5. Concrete instance and the off-by-one negative -/

/-- Two ranks, two experts per rank, rank-major route. -/
abbrev p1 : Route := ⟨2, 2, true⟩
/-- Rank `s` sends `s + k + 1` rows for its `k`-th (destination, expert) entry. -/
def inSplits1 (s k : Nat) : Nat := s + k + 1
def inOff1 (s : Nat) : Nat → Nat := Route.exclScan (inSplits1 s)

/-- With `MAJOR_ALIGN = 4`, receiver 0's table is `[0, 1, 4, 6]`: expert 1 starts at the
aligned row 4, row 3 is padding. -/
theorem instance_offsets :
    (List.range 4).map (p1.localOffSpec 4 inSplits1 0) = [0, 1, 4, 6] ∧
    (List.range 4).map (p1.outSplits inSplits1 0) = [1, 2, 2, 3] := by
  decide

/-- The headline statement at this instance; every count is positive. -/
theorem instance_allToAllV (send init : RankTensor 2 (Nat × Unit)) :
    (∀ e < 2, AllToAllV (p1.layout inSplits1 inOff1 (p1.localOffSpec 4 inSplits1) e) send
      (p1.pull inSplits1 inOff1 (p1.localOffSpec 4 inSplits1) (fun d => p1.v1Order d 3) send init)) ∧
    (∀ e < 2, ∀ s d : Fin 2, 0 < (p1.layout inSplits1 inOff1 (p1.localOffSpec 4 inSplits1) e).count s d) :=
  ⟨fun _ he => p1.v1_offset_layout_allToAllV 4 inSplits1 inOff1 3 (by decide) (by decide) (by decide)
      send init he,
   fun _ _ _ _ => by simp [Route.layout, inSplits1]⟩

/-- Every rank sends nothing for expert 0 and one row for expert 1. -/
def inSplits2 (_ k : Nat) : Nat := k % 2

/-- An empty row still reserves `MAJOR_ALIGN` rows (D2:130, `tl.maximum(aligned_val, MAJOR_ALIGN)`):
receiver 0's counts are `[0, 0, 1, 1]` and its table is `[0, 0, 4, 5]`. -/
theorem instance_empty_row :
    (List.range 4).map (p1.outSplits inSplits2 0) = [0, 0, 1, 1] ∧
    (List.range 4).map (p1.localOffSpec 4 inSplits2 0) = [0, 0, 4, 5] := by
  decide

/-- One rank-major call on two ranks with one expert, two rows per pair. -/
abbrev p0 : Route := ⟨2, 1, true⟩
def inSplits0 (_ _ : Nat) : Nat := 2
def inOff0 (_ k : Nat) : Nat := 2 * k
/-- The off-by-one local offset table: entry 1 is `1` instead of the exclusive scan's `2`. -/
def offByOne (_ k : Nat) : Nat := if k = 0 then 0 else 1
noncomputable def send0 : RankTensor 2 (Nat × Unit) := fun s _ => (s.val : ℝ)
noncomputable def init0 : RankTensor 2 (Nat × Unit) := fun _ _ => 0

/-- **Headline 5 (negative).** With the off-by-one table, the gap premise fails, the layout is
not `WellFormed`, no receive buffer satisfies its `AllToAllV`, and V1's own pull (one CTA)
violates the correct statement: receiver 0's row 1 holds rank 1's row instead of rank 0's. -/
theorem off_by_one_fails :
    ¬ Route.ScanGap (offByOne 0) (p0.outSplits inSplits0 0) p0.nsplits ∧
    ¬ (p0.layout inSplits0 inOff0 offByOne 0).WellFormed ∧
    (¬ ∃ recv, AllToAllV (p0.layout inSplits0 inOff0 offByOne 0) send0 recv) ∧
    ¬ AllToAllV (p0.layout inSplits0 inOff0 (p0.localOffSpec 1 inSplits0) 0) send0
      (p0.pull inSplits0 inOff0 offByOne (fun d => p0.v1Order d 1) send0 init0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h
    have := h 0 (by decide) (by decide)
    revert this; decide
  · intro h
    have := h 0 0 1 1
      (by simp [AllToAllLayout.Receives, Route.layout, offByOne, Route.recvIdx, Route.sendIdx, inSplits0])
      (by simp [AllToAllLayout.Receives, Route.layout, offByOne, Route.recvIdx, Route.sendIdx, inSplits0])
    exact absurd this (by decide)
  · rintro ⟨recv, h⟩
    have h₀ := h 0 0 1 (by decide) ()
    have h₁ := h 1 0 0 (by decide) ()
    simp [Route.layout, offByOne, inOff0, send0, Route.recvIdx, Route.sendIdx, p0] at h₀ h₁
    rw [h₀] at h₁
    norm_num at h₁
  · intro h
    have h₁ := h 0 0 1 (by decide) ()
    simp [Route.layout, Route.localOffSpec, Route.pull, Route.v1Order, pyRange, Route.Touch,
      Route.getVal, Route.outSplits, Route.taskPeer, Route.M,
      Route.recvIdx, Route.sendIdx, Route.rrShift, Route.nsplits, Route.exclScan, p0, offByOne,
      inSplits0, inOff0, send0, init0, List.range'] at h₁

#axiomsClean Route.exchange_writes_exactly_once
#axiomsClean Route.exchange_thread_split
#axiomsClean Route.v1_partition
#axiomsClean Route.mem_v1Order
#axiomsClean Route.alignedScan_gap
#axiomsClean Route.pull_allToAllV
#axiomsClean Route.layout_wellFormed
#axiomsClean Route.v1_offset_layout_allToAllV
#axiomsClean instance_offsets
#axiomsClean instance_allToAllV
#axiomsClean instance_empty_row
#axiomsClean off_by_one_fails
#print_trust_assumptions Route.exchange_writes_exactly_once
#print_trust_assumptions Route.v1_partition
#print_trust_assumptions Route.pull_allToAllV
#print_trust_assumptions Route.v1_offset_layout_allToAllV
#print_trust_assumptions instance_allToAllV
#print_trust_assumptions off_by_one_fails

end VeriTile.Bench.AllToAllVdev2DOffset.OffsetLayout
