import bench.dist.tutorials.T08.Proofs.RingHandoffN
import tests.lean.dist.FetchAddObservation

/-!
# Tutorial 08: Symbolic Rank-Count (`2 ≤ N`) Repaired Ring Client

Public client (no `open private`) instantiating the symbolic-rank-count
(`hN : 2 ≤ N`) single-node repaired ring handoff (`RingHandoffN`, sitting beside
the signed fixed-configuration `N = 4` statements in `RingHandoff`) at four
concrete configurations:

- **`N = 4`** (matching the signed rank count, `K = 2`): verifies `SoundLaunch`,
  `ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`, signed S7
  `gemmReduceScatter` readback (`98, 126, 122, 158, 146, 190, 170, 222`),
  untouched-cell frame (`42`), cross-rank `HB`, early-start blocking
  (`no_early_ringN_before_counter`, `no_early_k21N_before_delivery`), and the
  stale-flag negative witness (`stale_inFlagN_allows_early_ring`, sentinels `99`
  and `101` copied to rank `3 = toRank 0`).
- **`N = 2`** (minimum ring size, `K = 2`, boundary `N - 2 = 0`): verifies
  `ImplementsAll`, `Completes`, `CanCompleteFromEveryPrefix`, exact S7
  `gemmReduceScatter` readback (`23, 33, 31, 45`), untouched-cell frame (`42`),
  both early-start blocking theorems, and the stale-flag negative witness
  (sentinels `77`, `88` copied to rank `1 = toRank 0`).
- **`N = 3`** (odd ring size, `K = 2`, exercising both intermediate `redReg`
  writeback and final `outReg` writeback): proves `n3_readback_and_frame`
  (a completed run with exact S7 `gemmReduceScatter` readback
  `52, 70, 67, 91, 82, 112` and untouched-cell frame `42`) and
  `n3_stale_flag_witness` (sentinels `55`, `66` copied to rank `2 = toRank 0`).
- **`N = 8`** (8-rank intra-node ring, `K = 2`): proves
  `n8_completes_and_readback` (a completed run with concrete S7
  `gemmReduceScatter` readback on rank `0` column `0` (`532`) and rank `4`
  column `1` (`1004`), plus untouched-cell frame `42`).
-/

namespace VeriTile.Tests.T08RingHandoffN

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoffN
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section

/-- Parametric `N`-rank LHS tensor `A` of shape `[N * 1, 2]`:
`A p (r, k) = 1 + p + r + 2 * k`. -/
def concreteA (N : Nat) : RankTensor N (TileIndex [N * 1, 2]) := fun p idx =>
  let r : Fin N := (finProdFinEquiv.symm idx.1).1
  let k : Fin 2 := idx.2.1
  ((1 + p.val + r.val + 2 * k.val : Nat) : ℝ)

/-- Parametric `N`-rank RHS tensor `B` of shape `[2, 2]`:
`B p (k, c) = 1 + p + k + c`. -/
def concreteB (N : Nat) : RankTensor N (TileIndex [2, 2]) := fun p idx =>
  let k : Fin 2 := idx.1
  let c : Fin 2 := idx.2.1
  ((1 + p.val + k.val + c.val : Nat) : ℝ)

/-- Producer post-GEMM shard values derived from `concreteA N` and `concreteB N`. -/
def concreteVals (N : Nat) : Fin N → Fin N → Bool → ℝ :=
  fun p s q => gemm (concreteA N p) (concreteB N p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)

/-- Untouched neighbor cell outside `WrittenByRing N` for every `N`. -/
def neighborAddr : Addr := ⟨.global 0, "untouched_guard", 7⟩

theorem neighbor_not_written (N : Nat) : ¬ WrittenByRing N neighborAddr := by
  rintro (⟨r, s, q, h⟩ | ⟨r, s, q, h⟩ | ⟨r, q, h⟩ | ⟨r, s, h⟩ | ⟨r, s, h⟩ | ⟨r, s, h⟩)
  · have h1 := congrArg (fun a : Addr => a.region.name.toList) h
    simp [neighborAddr, inAddr, inReg] at h1
  · have h1 := congrArg (fun a : Addr => a.region.name.toList) h
    simp [neighborAddr, redAddr, redReg] at h1
  · have h1 := congrArg Addr.region h; simp [neighborAddr, outAddr, outReg] at h1
  · have h1 := congrArg Addr.region h; simp [neighborAddr, cntAddr] at h1
  · have h1 := congrArg Addr.region h; simp [neighborAddr, inFlagAddr] at h1
  · have h1 := congrArg Addr.region h; simp [neighborAddr, redFlagAddr] at h1

/-- Ring K21 CTA context (`num_pid = 1`, scalar int register `N = 2`). -/
def ringCtx : AgentContext where
  regs := fun dt sh name =>
    if h1 : dt = .int then
      if h2 : sh = [] then
        if name = "N" then some (h1 ▸ h2 ▸ Tile.scalar (2 : Int)) else none
      else none
    else none
  undef := fun _ _ => 0
  numPids := fun _ => 1

/-- Clean initial state for `N` ranks: all counters and both flag halves cleared to `0`,
K21 launch registers initialized on all `N` ranks, and `neighborAddr = 42`. -/
def cleanInit (N : Nat) : DistState where
  numRanks := N
  cell := fun p =>
    if p = neighborAddr then .of .nat 42
    else .of .nat 0
  context := fun _ => ringCtx

theorem cleanInit_cleared (N : Nat) : ClearedRingFlags N (cleanInit N) := by
  refine ⟨fun r s => ?_, fun r s => ?_, fun r s => ?_⟩
  · have hne : cntAddr r s ≠ neighborAddr := fun h =>
      neighbor_not_written N (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, s, h.symm⟩))))
    simp [cleanInit, hne]
  · have hne : inFlagAddr r s ≠ neighborAddr := fun h =>
      neighbor_not_written N (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, s, h.symm⟩)))))
    simp [cleanInit, hne]
  · have hne : redFlagAddr r s ≠ neighborAddr := fun h =>
      neighbor_not_written N (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r, s, h.symm⟩)))))
    simp [cleanInit, hne]

theorem cleanInit_k21Env (N : Nat) : RingK21Env N (cleanInit N) :=
  ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩

/-! ## Concrete instance 1: `N = 4` (signed configuration size, beside signed `RingHandoff`) -/

def expectedOut4 (r : Fin 4) (q : Bool) : ℝ :=
  match r.val, q with
  | 0, Bool.false => 98
  | 0, Bool.true  => 126
  | 1, Bool.false => 122
  | 1, Bool.true  => 158
  | 2, Bool.false => 146
  | 2, Bool.true  => 190
  | _, Bool.false => 170
  | _, Bool.true  => 222

theorem n4_implements_all (hA24 : Assumption.t08_ring_wait_acquire) :
    ImplementsAll (launch (N := 4) (by decide) putCellWrites (concreteVals 4)) (cleanInit 4)
      (fun f =>
        (∀ (r : Fin 4) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder (N := 4) (by decide) r).eval (fun p => concreteVals 4 p r q)))) ∧
        (∀ p, ¬ WrittenByRing 4 p → f.mem.cell p = (cleanInit 4).cell p) ∧
        (∀ (s r' : Fin 4) (q : Bool),
          ∃ (iProd iOut : Nat), iProd < iOut ∧
            f.history[iProd]? = some (.segment (prod r' s q) ∅ {inAddr r' s q}) ∧
            f.history[iOut]? = some (.segment (ring s)
              {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true}
              {outAddr s Bool.false, outAddr s Bool.true}) ∧
            ∀ p : Addr, HB (launch (N := 4) (by decide) putCellWrites (concreteVals 4)) f.history p iProd iOut)) :=
  ringN_implements_all (cleanInit_cleared 4) (cleanInit_k21Env 4) hA24

theorem n4_completes (hA24 : Assumption.t08_ring_wait_acquire) :
    Completes (launch (N := 4) (by decide) putCellWrites (concreteVals 4)) (cleanInit 4) :=
  ringN_completes (cleanInit_cleared 4) (cleanInit_k21Env 4) hA24

theorem n4_can_complete_from_every_prefix :
    CanCompleteFromEveryPrefix (launch (N := 4) (by decide) putCellWrites (concreteVals 4)) (cleanInit 4) :=
  ringN_can_complete_from_every_prefix (cleanInit_cleared 4) (cleanInit_k21Env 4)

theorem n4_readback_and_frame :
    ∃ sched final,
      Run (launch (N := 4) (by decide) putCellWrites (concreteVals 4))
        ((launch (N := 4) (by decide) putCellWrites (concreteVals 4)).initial (cleanInit 4)) sched final ∧
      Complete final ∧
      (∀ (r : Fin 4) (q : Bool), final.mem.cell (outAddr r q) = .of .bf16 (some (expectedOut4 r q))) ∧
      final.mem.cell neighborAddr = .of .nat 42 := by
  obtain ⟨sched, final, hrun, hdone⟩ := n4_can_complete_from_every_prefix [] _ (.nil _)
  obtain ⟨hOut, hFrame⟩ := ringN_gemm_reduce_scatter (N := 4) (K := 2) (by decide) putCellWrites
    (concreteA 4) (concreteB 4) (cleanInit 4) (cleanInit_cleared 4) (cleanInit_k21Env 4) hrun hdone
  refine ⟨sched, final, hrun, hdone, fun r q => ?_, ?_⟩
  · rw [(hOut r q).2]
    congr 2
    fin_cases r <;> cases q <;>
      simp [concreteA, concreteB, colFin, expectedOut4, Fin.sum_univ_four, Fin.sum_univ_two] <;> norm_num
  · rw [hFrame neighborAddr (neighbor_not_written 4)]; simp [cleanInit]

theorem n4_early_counter_blocked :
    let l := launch (N := 4) (by decide) putCellWrites (concreteVals 4)
    let c0 := l.initial (cleanInit 4)
    c0.mem.cell (inFlagAddr (⟨0, by decide⟩ : Fin 4) (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 0 ∧
    (¬ ∃ mem' pend' v, Fire l c0.toMachine (waitInEmit (⟨0, by decide⟩ : Fin 4) (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) mem' pend' v) := by
  have h := no_early_ringN_before_counter (N := 4) (hN := by decide) (w := putCellWrites)
    (vals := concreteVals 4) (cleanInit_cleared 4) (cleanInit_k21Env 4)
    (.nil _) ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) (n := 0)
    (by simp [Launch.initial, (cleanInit_cleared 4).cntZero]) (by decide)
  exact ⟨h.1, h.2.1⟩

theorem n4_early_k21_blocked :
    let l := launch (N := 4) (by decide) putCellWrites (concreteVals 4)
    let c0 := l.initial (cleanInit 4)
    ¬ ∃ mem' pend' v, Fire l c0.toMachine
      (waitRedEmit (⟨0, by decide⟩ : Fin 4) (segOf ⟨0, by decide⟩ ⟨1, by decide⟩)) mem' pend' v := by
  have h := no_early_k21N_before_delivery (N := 4) (hN := by decide) (w := putCellWrites)
    (vals := concreteVals 4) (cleanInit_cleared 4) (cleanInit_k21Env 4)
    (.nil _) ⟨0, by decide⟩ ⟨0, by decide⟩
    ((cleanInit_cleared 4).redFlagZero ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨1, by decide⟩))
  exact h.1

def staleInit (N : Nat) (hN : 2 ≤ N) (sentinel0 sentinel1 : ℝ) : DistState where
  numRanks := N
  cell := fun p =>
    let r0 : Fin N := ⟨0, by omega⟩
    let s0 : Fin N := segOf r0 ⟨0, by omega⟩
    if p = inFlagAddr r0 s0 then .of .nat 1
    else if p = inAddr r0 s0 Bool.false then .of .bf16 (some sentinel0)
    else if p = inAddr r0 s0 Bool.true then .of .bf16 (some sentinel1)
    else .of .nat 0
  context := fun _ => ringCtx

theorem n4_stale_flag_witness :
    let r0 : Fin 4 := ⟨0, by decide⟩
    let s0 : Fin 4 := segOf r0 ⟨0, by decide⟩
    ∃ sched final,
      Run (launch (N := 4) (by decide) putCellWrites (concreteVals 4))
        ((launch (N := 4) (by decide) putCellWrites (concreteVals 4)).initial (staleInit 4 (by decide) 99 101)) sched final ∧
      (∀ (r s : Fin 4) (q : Bool), final.pc (prod r s q) = some (.ready .prodStore)) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ s0 Bool.false) = .of .bf16 (some 99) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ s0 Bool.true) = .of .bf16 (some 101) ∧
      final.mem.cell (redFlagAddr ⟨3, by decide⟩ s0) = .of .nat 1 := by
  have h := stale_inFlagN_allows_early_ring (N := 4) (by decide) putCellWrites (concreteVals 4)
    (staleInit 4 (by decide) 99 101) ⟨0, by decide⟩ 99 101
    (by simp [staleInit])
    (by simp [staleInit, inAddr_ne_inFlagAddr])
    (by simp [staleInit, inAddr_ne_inFlagAddr]; intro h; cases (inAddr_inj h).2.2)
  simpa [show toRank (⟨0, by decide⟩ : Fin 4) = ⟨3, by decide⟩ from rfl] using h

/-! ## Concrete instance 2: `N = 2` (minimum valid ring size `2 ≤ N`) -/

def expectedOut2 (r : Fin 2) (q : Bool) : ℝ :=
  match r.val, q with
  | 0, Bool.false => 23
  | 0, Bool.true  => 33
  | _, Bool.false => 31
  | _, Bool.true  => 45

theorem n2_implements_all (hA24 : Assumption.t08_ring_wait_acquire) :
    ImplementsAll (launch (N := 2) (by decide) putCellWrites (concreteVals 2)) (cleanInit 2)
      (fun f =>
        (∀ (r : Fin 2) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder (N := 2) (by decide) r).eval (fun p => concreteVals 2 p r q)))) ∧
        (∀ p, ¬ WrittenByRing 2 p → f.mem.cell p = (cleanInit 2).cell p) ∧
        (∀ (s r' : Fin 2) (q : Bool),
          ∃ (iProd iOut : Nat), iProd < iOut ∧
            f.history[iProd]? = some (.segment (prod r' s q) ∅ {inAddr r' s q}) ∧
            f.history[iOut]? = some (.segment (ring s)
              {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true}
              {outAddr s Bool.false, outAddr s Bool.true}) ∧
            ∀ p : Addr, HB (launch (N := 2) (by decide) putCellWrites (concreteVals 2)) f.history p iProd iOut)) :=
  ringN_implements_all (cleanInit_cleared 2) (cleanInit_k21Env 2) hA24

theorem n2_completes (hA24 : Assumption.t08_ring_wait_acquire) :
    Completes (launch (N := 2) (by decide) putCellWrites (concreteVals 2)) (cleanInit 2) :=
  ringN_completes (cleanInit_cleared 2) (cleanInit_k21Env 2) hA24

theorem n2_can_complete_from_every_prefix :
    CanCompleteFromEveryPrefix (launch (N := 2) (by decide) putCellWrites (concreteVals 2)) (cleanInit 2) :=
  ringN_can_complete_from_every_prefix (cleanInit_cleared 2) (cleanInit_k21Env 2)

theorem n2_readback_and_frame :
    ∃ sched final,
      Run (launch (N := 2) (by decide) putCellWrites (concreteVals 2))
        ((launch (N := 2) (by decide) putCellWrites (concreteVals 2)).initial (cleanInit 2)) sched final ∧
      Complete final ∧
      (∀ (r : Fin 2) (q : Bool), final.mem.cell (outAddr r q) = .of .bf16 (some (expectedOut2 r q))) ∧
      final.mem.cell neighborAddr = .of .nat 42 := by
  obtain ⟨sched, final, hrun, hdone⟩ := n2_can_complete_from_every_prefix [] _ (.nil _)
  obtain ⟨hOut, hFrame⟩ := ringN_gemm_reduce_scatter (N := 2) (K := 2) (by decide) putCellWrites
    (concreteA 2) (concreteB 2) (cleanInit 2) (cleanInit_cleared 2) (cleanInit_k21Env 2) hrun hdone
  refine ⟨sched, final, hrun, hdone, fun r q => ?_, ?_⟩
  · rw [(hOut r q).2]
    congr 2
    fin_cases r <;> cases q <;>
      simp [concreteA, concreteB, colFin, expectedOut2, Fin.sum_univ_two] <;> norm_num
  · rw [hFrame neighborAddr (neighbor_not_written 2)]; simp [cleanInit]

theorem n2_early_counter_blocked :
    let l := launch (N := 2) (by decide) putCellWrites (concreteVals 2)
    let c0 := l.initial (cleanInit 2)
    c0.mem.cell (inFlagAddr (⟨0, by decide⟩ : Fin 2) (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 0 ∧
    (¬ ∃ mem' pend' v, Fire l c0.toMachine (waitInEmit (⟨0, by decide⟩ : Fin 2) (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) mem' pend' v) := by
  have h := no_early_ringN_before_counter (N := 2) (hN := by decide) (w := putCellWrites)
    (vals := concreteVals 2) (cleanInit_cleared 2) (cleanInit_k21Env 2)
    (.nil _) ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) (n := 0)
    (by simp [Launch.initial, (cleanInit_cleared 2).cntZero]) (by decide)
  exact ⟨h.1, h.2.1⟩

theorem n2_early_k21_blocked :
    let l := launch (N := 2) (by decide) putCellWrites (concreteVals 2)
    let c0 := l.initial (cleanInit 2)
    ¬ ∃ mem' pend' v, Fire l c0.toMachine
      (waitRedEmit (⟨0, by decide⟩ : Fin 2) (segOf ⟨0, by decide⟩ ⟨1, by decide⟩)) mem' pend' v := by
  have h := no_early_k21N_before_delivery (N := 2) (hN := by decide) (w := putCellWrites)
    (vals := concreteVals 2) (cleanInit_cleared 2) (cleanInit_k21Env 2)
    (.nil _) ⟨0, by decide⟩ ⟨0, by decide⟩
    ((cleanInit_cleared 2).redFlagZero ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨1, by decide⟩))
  exact h.1

theorem n2_stale_flag_witness :
    let r0 : Fin 2 := ⟨0, by decide⟩
    let s0 : Fin 2 := segOf r0 ⟨0, by decide⟩
    ∃ sched final,
      Run (launch (N := 2) (by decide) putCellWrites (concreteVals 2))
        ((launch (N := 2) (by decide) putCellWrites (concreteVals 2)).initial (staleInit 2 (by decide) 77 88)) sched final ∧
      (∀ (r s : Fin 2) (q : Bool), final.pc (prod r s q) = some (.ready .prodStore)) ∧
      final.mem.cell (redAddr ⟨1, by decide⟩ s0 Bool.false) = .of .bf16 (some 77) ∧
      final.mem.cell (redAddr ⟨1, by decide⟩ s0 Bool.true) = .of .bf16 (some 88) ∧
      final.mem.cell (redFlagAddr ⟨1, by decide⟩ s0) = .of .nat 1 := by
  have h := stale_inFlagN_allows_early_ring (N := 2) (by decide) putCellWrites (concreteVals 2)
    (staleInit 2 (by decide) 77 88) ⟨0, by decide⟩ 77 88
    (by simp [staleInit])
    (by simp [staleInit, inAddr_ne_inFlagAddr])
    (by simp [staleInit, inAddr_ne_inFlagAddr]; intro h; cases (inAddr_inj h).2.2)
  simpa [show toRank (⟨0, by decide⟩ : Fin 2) = ⟨1, by decide⟩ from rfl] using h

/-! ## Concrete instance 3: `N = 3` (odd rank count with intermediate `redReg` K21 stage) -/

def expectedOut3 (r : Fin 3) (q : Bool) : ℝ :=
  match r.val, q with
  | 0, Bool.false => 52
  | 0, Bool.true  => 70
  | 1, Bool.false => 67
  | 1, Bool.true  => 91
  | _, Bool.false => 82
  | _, Bool.true  => 112

theorem n3_readback_and_frame :
    ∃ sched final,
      Run (launch (N := 3) (by decide) putCellWrites (concreteVals 3))
        ((launch (N := 3) (by decide) putCellWrites (concreteVals 3)).initial (cleanInit 3)) sched final ∧
      Complete final ∧
      (∀ (r : Fin 3) (q : Bool), final.mem.cell (outAddr r q) = .of .bf16 (some (expectedOut3 r q))) ∧
      final.mem.cell neighborAddr = .of .nat 42 := by
  obtain ⟨sched, final, hrun, hdone⟩ := ringN_can_complete_from_every_prefix (N := 3) (hN := by decide)
    (w := putCellWrites) (vals := concreteVals 3) (cleanInit_cleared 3) (cleanInit_k21Env 3) [] _ (.nil _)
  obtain ⟨hOut, hFrame⟩ := ringN_gemm_reduce_scatter (N := 3) (K := 2) (by decide) putCellWrites
    (concreteA 3) (concreteB 3) (cleanInit 3) (cleanInit_cleared 3) (cleanInit_k21Env 3) hrun hdone
  refine ⟨sched, final, hrun, hdone, fun r q => ?_, ?_⟩
  · rw [(hOut r q).2]
    congr 2
    fin_cases r <;> cases q <;>
      simp [concreteA, concreteB, colFin, expectedOut3, Fin.sum_univ_three, Fin.sum_univ_two] <;> norm_num
  · rw [hFrame neighborAddr (neighbor_not_written 3)]; simp [cleanInit]

theorem n3_stale_flag_witness :
    let r0 : Fin 3 := ⟨0, by decide⟩
    let s0 : Fin 3 := segOf r0 ⟨0, by decide⟩
    ∃ sched final,
      Run (launch (N := 3) (by decide) putCellWrites (concreteVals 3))
        ((launch (N := 3) (by decide) putCellWrites (concreteVals 3)).initial (staleInit 3 (by decide) 55 66)) sched final ∧
      (∀ (r s : Fin 3) (q : Bool), final.pc (prod r s q) = some (.ready .prodStore)) ∧
      final.mem.cell (redAddr ⟨2, by decide⟩ s0 Bool.false) = .of .bf16 (some 55) ∧
      final.mem.cell (redAddr ⟨2, by decide⟩ s0 Bool.true) = .of .bf16 (some 66) ∧
      final.mem.cell (redFlagAddr ⟨2, by decide⟩ s0) = .of .nat 1 := by
  have h := stale_inFlagN_allows_early_ring (N := 3) (by decide) putCellWrites (concreteVals 3)
    (staleInit 3 (by decide) 55 66) ⟨0, by decide⟩ 55 66
    (by simp [staleInit])
    (by simp [staleInit, inAddr_ne_inFlagAddr])
    (by simp [staleInit, inAddr_ne_inFlagAddr]; intro h; cases (inAddr_inj h).2.2)
  simpa [show toRank (⟨0, by decide⟩ : Fin 3) = ⟨2, by decide⟩ from rfl] using h

/-! ## Concrete instance 4: `N = 8` (8-rank intra-node ring) -/

theorem n8_completes_and_readback :
    ∃ sched final,
      Run (launch (N := 8) (by decide) putCellWrites (concreteVals 8))
        ((launch (N := 8) (by decide) putCellWrites (concreteVals 8)).initial (cleanInit 8)) sched final ∧
      Complete final ∧
      final.mem.cell (outAddr (⟨0, by decide⟩ : Fin 8) Bool.false) = .of .bf16 (some 532) ∧
      final.mem.cell (outAddr (⟨4, by decide⟩ : Fin 8) Bool.true) = .of .bf16 (some 1004) ∧
      final.mem.cell neighborAddr = .of .nat 42 := by
  obtain ⟨sched, final, hrun, hdone⟩ := ringN_can_complete_from_every_prefix (N := 8) (hN := by decide)
    (w := putCellWrites) (vals := concreteVals 8) (cleanInit_cleared 8) (cleanInit_k21Env 8) [] _ (.nil _)
  obtain ⟨hOut, hFrame⟩ := ringN_gemm_reduce_scatter (N := 8) (K := 2) (by decide) putCellWrites
    (concreteA 8) (concreteB 8) (cleanInit 8) (cleanInit_cleared 8) (cleanInit_k21Env 8) hrun hdone
  refine ⟨sched, final, hrun, hdone, ?_, ?_, ?_⟩
  · rw [(hOut ⟨0, by decide⟩ Bool.false).2]
    congr 2
    simp [concreteA, concreteB, colFin, Fin.sum_univ_eight, Fin.sum_univ_two]
    norm_num
  · rw [(hOut ⟨4, by decide⟩ Bool.true).2]
    congr 2
    simp [concreteA, concreteB, colFin, Fin.sum_univ_eight, Fin.sum_univ_two]
    norm_num
  · rw [hFrame neighborAddr (neighbor_not_written 8)]; simp [cleanInit]

#axiomsClean n4_implements_all
#axiomsClean n4_completes
#axiomsClean n4_can_complete_from_every_prefix
#axiomsClean n4_readback_and_frame
#axiomsClean n4_early_counter_blocked
#axiomsClean n4_early_k21_blocked
#axiomsClean n4_stale_flag_witness
#axiomsClean n2_implements_all
#axiomsClean n2_completes
#axiomsClean n2_can_complete_from_every_prefix
#axiomsClean n2_readback_and_frame
#axiomsClean n2_early_counter_blocked
#axiomsClean n2_early_k21_blocked
#axiomsClean n2_stale_flag_witness
#axiomsClean n3_readback_and_frame
#axiomsClean n3_stale_flag_witness
#axiomsClean n8_completes_and_readback

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n4_implements_all:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions n4_implements_all

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n4_completes:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions n4_completes

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n4_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions n4_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n4_readback_and_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions n4_readback_and_frame

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n4_early_counter_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions n4_early_counter_blocked

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n4_early_k21_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions n4_early_k21_blocked

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n4_stale_flag_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions n4_stale_flag_witness

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n2_implements_all:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions n2_implements_all

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n2_completes:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions n2_completes

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n2_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions n2_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n2_readback_and_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions n2_readback_and_frame

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n2_early_counter_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions n2_early_counter_blocked

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n2_early_k21_blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions n2_early_k21_blocked

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n2_stale_flag_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions n2_stale_flag_witness

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n3_readback_and_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions n3_readback_and_frame

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n3_stale_flag_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions n3_stale_flag_witness

/--
info: Trust assumptions used by VeriTile.Tests.T08RingHandoffN.n8_completes_and_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions n8_completes_and_readback

/-! ### Pinned trust prints of the seven symbolic-`N` candidate statements (`#1813`) -/

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffN.ringN_gemm_reduce_scatter:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffN.ringN_gemm_reduce_scatter

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffN.ringN_implements_all:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffN.ringN_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffN.ringN_completes:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffN.ringN_completes

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffN.ringN_can_complete_from_every_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffN.ringN_can_complete_from_every_prefix

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffN.no_early_ringN_before_counter:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffN.no_early_ringN_before_counter

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffN.no_early_k21N_before_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffN.no_early_k21N_before_delivery

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffN.stale_inFlagN_allows_early_ring:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffN.stale_inFlagN_allows_early_ring

end
end VeriTile.Tests.T08RingHandoffN
