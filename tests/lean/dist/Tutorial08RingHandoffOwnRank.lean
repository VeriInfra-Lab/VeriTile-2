import bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank
import tests.lean.dist.FetchAddObservation

/-!
# Tutorial 08: Single-Node `N = 4` Repaired Ring Client at `reach := .ownRank`

Public client (no `open private`) instantiating all seven `reach := .ownRank`
companion theorems of `VeriTile.Bench.T08.RingHandoffOwnRank` (sitting beside
signed `.global` rows `179–185`, `#1794` Option (a)) on a concrete 4-rank ×
4-row × 2-column GEMM fixture (`K = 2`) with distinct nonzero contributions from
every rank and both contraction lanes:

- Checks `(launchOwnRank putCellWrites concreteVals).reach = .ownRank`.
- Verifies `ImplementsAll` (`SoundLaunch`, `DRF`, `noFault`, S7 `ringOrder`
  outputs, untouched-cell frame, and same-rank `HB` via
  `ring_implements_all_ownRank`, carrying widened A24 `t08_ring_wait_acquire`),
  S7 `gemmReduceScatter` (`ring_gemm_reduce_scatter_ownRank`, closed A24-free
  witness `concrete_ring_gemm_reduce_scatter_ownRank`), `Completes`
  (`ring_completes_ownRank`, carrying widened A24 `t08_ring_wait_acquire`), and
  `CanCompleteFromEveryPrefix` (`ring_can_complete_from_every_prefix_ownRank`,
  closed A24-free witness `concrete_ring_can_complete_ownRank`).
- Reads back all 8 final S3 `bf16` output cells (`98, 126, 122, 158, 146, 190,
  170, 222`, every input, product, partial sum, and readback exact in BF16;
  dtype-erased S3 real semantics with no floating-point rounding claim) plus
  untouched neighbor preservation (`42`).
- Exhibits concrete own-rank `HB` witnesses on every completed schedule:
  same-rank producer store (`prod 3 3 false`) to `ring 3`'s final K21 output
  write (extracted directly from the 3rd conjunct of `ring_implements_all_ownRank`)
  and incoming stage-2 ring delivery (`ring 0 → ring 3`) to `ring 3`'s final K21
  output write for every rank-3 cell (`ring_hop_hb_ownRank`).
- Instantiates all three negative/impossibility companions at `reach := .ownRank`:
  `no_early_ring_before_counter_ownRank` (at the initial state, across all
  reachable prefixes with counter `< 2`, and on a closed two-step counter-1 run),
  `no_early_k21_before_delivery_ownRank` (initial blocked incoming wait), and
  `stale_inFlag_allows_early_ring_ownRank` (stale `inFlag = 1` forwarding
  pre-store sentinels `99` and `101` into rank `3`'s reduction buffer before any
  producer CTA steps).
-/

namespace VeriTile.Tests.T08RingHandoffOwnRank

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Bench.T08.RingHandoffOwnRank
open VeriTile.Tests.FetchAddObservation (putCellWrites)

noncomputable section

/-- Concrete 4-rank LHS tensor `A` of shape `[4 * 1, 2]`:
`A p (r, k) = 1 + p + r + 2 * k`. Every input, product, GEMM sum, ring partial sum,
and final readback lies in `[1, 222]` and is exact in BF16, and all 8 products per
output cell are strictly distinct and nonzero. -/
def concreteA : RankTensor 4 (TileIndex [4 * 1, 2]) := fun p idx =>
  let r : Fin 4 := (finProdFinEquiv.symm idx.1).1
  let k : Fin 2 := idx.2.1
  ((1 + p.val + r.val + 2 * k.val : Nat) : ℝ)

/-- Concrete 4-rank RHS tensor `B` of shape `[2, 2]`:
`B p (k, c) = 1 + p + k + c`. -/
def concreteB : RankTensor 4 (TileIndex [2, 2]) := fun p idx =>
  let k : Fin 2 := idx.1
  let c : Fin 2 := idx.2.1
  ((1 + p.val + k.val + c.val : Nat) : ℝ)

/-- Producer post-GEMM shard values derived from `concreteA` and `concreteB`. -/
def concreteVals : Fin 4 → Fin 4 → Bool → ℝ :=
  fun p s q => gemm (concreteA p) (concreteB p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)

/-- Untouched neighbor cell outside `WrittenByRing`. -/
def neighborAddr : Addr := ⟨.global 0, "untouched_guard", 7⟩

theorem neighbor_not_written : ¬ WrittenByRing neighborAddr := by
  rintro (⟨r, s, q, h⟩ | ⟨r, s, q, h⟩ | ⟨r, q, h⟩ | ⟨r, s, h⟩ | ⟨r, s, h⟩ | ⟨r, s, h⟩)
  · have hr := congrArg Addr.region h; fin_cases s <;> simp [neighborAddr, inAddr, inReg] at hr
  · have hr := congrArg Addr.region h; fin_cases s <;> simp [neighborAddr, redAddr, redReg] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, outAddr, outReg] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, cntAddr] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, inFlagAddr] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, redFlagAddr] at hr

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

/-- Clean initial state: all counters and both flag halves cleared to `0`,
K21 launch registers initialized on all 4 ranks, and `neighborAddr = 42`. -/
def cleanInit : DistState where
  numRanks := 4
  cell := fun p =>
    if p = neighborAddr then .of .nat 42
    else .of .nat 0
  context := fun _ => ringCtx

theorem cleanInit_cleared : ClearedRingFlags cleanInit := by
  refine ⟨fun r s => ?_, fun r s => ?_, fun r s => ?_⟩
  · have hne : cntAddr r s ≠ neighborAddr := fun h => neighbor_not_written (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, s, h.symm⟩))))
    simp [cleanInit, hne]
  · have hne : inFlagAddr r s ≠ neighborAddr := fun h => neighbor_not_written (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, s, h.symm⟩)))))
    simp [cleanInit, hne]
  · have hne : redFlagAddr r s ≠ neighborAddr := fun h => neighbor_not_written (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r, s, h.symm⟩)))))
    simp [cleanInit, hne]

theorem cleanInit_k21Env : RingK21Env cleanInit :=
  ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩

/-- Expected S3 real-valued sum for each `(r : Fin 4, q : Bool)` on `(concreteA, concreteB)`
(every input, intermediate, and output is BF16-representable; dtype-erased S3 semantics,
no hardware floating-point rounding claim). -/
def expectedOut (r : Fin 4) (q : Bool) : ℝ :=
  match r.val, q with
  | 0, Bool.false => 98
  | 0, Bool.true  => 126
  | 1, Bool.false => 122
  | 1, Bool.true  => 158
  | 2, Bool.false => 146
  | 2, Bool.true  => 190
  | _, Bool.false => 170
  | _, Bool.true  => 222

private theorem concrete_sum_eq (r : Fin 4) (q : Bool) :
    (∑ p : Fin 4, ∑ k : Fin 2,
      concreteA p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
        concreteB p (k, colFin q, PUnit.unit)) = expectedOut r q := by
  fin_cases r <;> cases q <;>
    simp [Fin.sum_univ_four, Fin.sum_univ_two, concreteA, concreteB, colFin, expectedOut] <;>
    norm_num

/-- Concrete full distributed judgment (`reach = .ownRank`, `ImplementsAll`, `Completes`,
and `CanCompleteFromEveryPrefix`, plus same-rank `HB` extracted directly from the 3rd conjunct
of `ring_implements_all_ownRank` and per-hop own-rank `HB` witness) for the 4-rank × 2-column
fixture at `reach := .ownRank`, carrying widened A24 (`t08_ring_wait_acquire`) shared with
`ring_implements_all_ownRank` and `ring_completes_ownRank`. -/
theorem concrete_ring_judgments_ownRank (hA24 : Assumption.t08_ring_wait_acquire) :
    (launchOwnRank putCellWrites concreteVals).reach = .ownRank ∧
    ImplementsAll (launchOwnRank putCellWrites concreteVals) cleanInit
      (fun f =>
        (∀ (r : Fin 4) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some (expectedOut r q))) ∧
        f.mem.cell neighborAddr = .of .nat 42 ∧
        (∃ (iProd iOut : Nat), iProd < iOut ∧
          f.history[iProd]? = some (.segment (prod ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.false) ∅
            {inAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.false}) ∧
          f.history[iOut]? = some (.segment (ring ⟨3, by decide⟩)
            {inAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.false,
             inAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.true,
             redAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.false,
             redAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.true}
            {outAddr ⟨3, by decide⟩ Bool.false, outAddr ⟨3, by decide⟩ Bool.true}) ∧
          ∀ p : Addr, HB (launchOwnRank putCellWrites concreteVals) f.history p iProd iOut) ∧
        (∃ (sIdx dIdx jK : Nat), dIdx < jK ∧
          f.history[dIdx]? = some (.delivered (ring (fromRank ⟨3, by decide⟩))
            (ringTransfer (fromRank ⟨3, by decide⟩) ⟨2, by decide⟩) sIdx) ∧
          f.history[jK]? = some (.segment (ring ⟨3, by decide⟩)
            {inAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.false,
             inAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.true,
             redAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.false,
             redAddr ⟨3, by decide⟩ ⟨3, by decide⟩ Bool.true}
            {outAddr ⟨3, by decide⟩ Bool.false, outAddr ⟨3, by decide⟩ Bool.true}) ∧
          ∀ p : Addr, p.space = .global 3 →
            HB (launchOwnRank putCellWrites concreteVals) f.history p dIdx jK)) ∧
    Completes (launchOwnRank putCellWrites concreteVals) cleanInit ∧
    CanCompleteFromEveryPrefix (launchOwnRank putCellWrites concreteVals) cleanInit := by
  have hImp := ring_implements_all_ownRank (w := putCellWrites) (vals := concreteVals)
    cleanInit_cleared cleanInit_k21Env hA24
  refine ⟨launchOwnRank_reach putCellWrites concreteVals,
    ⟨hImp.1, fun sched final run done_ => ?_⟩,
    ring_completes_ownRank cleanInit_cleared cleanInit_k21Env hA24,
    ring_can_complete_from_every_prefix_ownRank cleanInit_cleared cleanInit_k21Env⟩
  obtain ⟨_, _, hSameHBAll⟩ := hImp.2 sched final run done_
  obtain ⟨hOut, hFrame⟩ := ring_gemm_reduce_scatter_ownRank putCellWrites concreteA concreteB cleanInit
    cleanInit_cleared cleanInit_k21Env run done_
  have hSameHB := hSameHBAll ⟨3, by decide⟩ Bool.false
  have hHopHB := ring_hop_hb_ownRank cleanInit_cleared cleanInit_k21Env run done_ ⟨3, by decide⟩ ⟨2, by decide⟩
  have hs3 : segOf ⟨3, by decide⟩ ⟨3, by decide⟩ = ⟨3, by decide⟩ := by decide
  simp only [hs3, ↓reduceIte] at hHopHB
  refine ⟨fun r q => ?_, ?_, hSameHB, hHopHB⟩
  · rw [(hOut r q).2, concrete_sum_eq r q]
  · rw [hFrame neighborAddr neighbor_not_written]; simp [cleanInit]

/-- Closed (zero-premise, no A24) concrete witness for `ring_gemm_reduce_scatter_ownRank`
(companion of row 179): exhibits a completed run of `launchOwnRank` from cleared flags (via
`ring_can_complete_from_every_prefix_ownRank`) on which `ring_gemm_reduce_scatter_ownRank`
yields all 8 final S3 `bf16` output cells equal to `expectedOut r q` (`98, 126, 122, 158,
146, 190, 170, 222`) and preserves the untouched neighbor cell at `42`. -/
theorem concrete_ring_gemm_reduce_scatter_ownRank :
    ∃ sched final,
      Run (launchOwnRank putCellWrites concreteVals)
        ((launchOwnRank putCellWrites concreteVals).initial cleanInit) sched final ∧
      Complete final ∧
      (∀ (r : Fin 4) (q : Bool),
        final.mem.cell (outAddr r q) = .of .bf16 (some (expectedOut r q))) ∧
      final.mem.cell neighborAddr = .of .nat 42 := by
  obtain ⟨sched, final, run, done_⟩ :=
    ring_can_complete_from_every_prefix_ownRank (w := putCellWrites) (vals := concreteVals)
      cleanInit_cleared cleanInit_k21Env [] _ (.nil _)
  obtain ⟨hOut, hFrame⟩ := ring_gemm_reduce_scatter_ownRank putCellWrites concreteA concreteB cleanInit
    cleanInit_cleared cleanInit_k21Env run done_
  refine ⟨sched, final, run, done_, fun r q => ?_, ?_⟩
  · rw [(hOut r q).2, concrete_sum_eq r q]
  · rw [hFrame neighborAddr neighbor_not_written]; simp [cleanInit]

/-- Closed (zero-premise, no A24) concrete witness for `ring_can_complete_from_every_prefix_ownRank`
(companion of row 182): every reachable prefix of `launchOwnRank` can complete. -/
theorem concrete_ring_can_complete_ownRank :
    CanCompleteFromEveryPrefix (launchOwnRank putCellWrites concreteVals) cleanInit :=
  ring_can_complete_from_every_prefix_ownRank cleanInit_cleared cleanInit_k21Env

/-- Concrete witness of a completed run at `reach := .ownRank` whose 8 final S3 `bf16` output cells
hold the S7 real-valued sums (`98, 126, 122, 158, 146, 190, 170, 222`, all BF16-representable;
dtype-erased S3 real semantics, no floating-point rounding claim) and whose untouched neighbor
stays `42`, carrying widened A24 (`t08_ring_wait_acquire`) shared with `ring_completes_ownRank`. -/
theorem concrete_completed_readback_ownRank (hA24 : Assumption.t08_ring_wait_acquire) :
    ∃ sched final,
      Run (launchOwnRank putCellWrites concreteVals)
        ((launchOwnRank putCellWrites concreteVals).initial cleanInit) sched final ∧
      Complete final ∧
      final.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) ∧
      final.mem.cell (outAddr ⟨0, by decide⟩ Bool.true)  = .of .bf16 (some 126) ∧
      final.mem.cell (outAddr ⟨1, by decide⟩ Bool.false) = .of .bf16 (some 122) ∧
      final.mem.cell (outAddr ⟨1, by decide⟩ Bool.true)  = .of .bf16 (some 158) ∧
      final.mem.cell (outAddr ⟨2, by decide⟩ Bool.false) = .of .bf16 (some 146) ∧
      final.mem.cell (outAddr ⟨2, by decide⟩ Bool.true)  = .of .bf16 (some 190) ∧
      final.mem.cell (outAddr ⟨3, by decide⟩ Bool.false) = .of .bf16 (some 170) ∧
      final.mem.cell (outAddr ⟨3, by decide⟩ Bool.true)  = .of .bf16 (some 222) ∧
      final.mem.cell neighborAddr = .of .nat 42 := by
  obtain ⟨_, hImp, ⟨sched, final, run, done_, _⟩, _⟩ := concrete_ring_judgments_ownRank hA24
  obtain ⟨hOut, hFrame, _, _⟩ := hImp.2 sched final run done_
  exact ⟨sched, final, run, done_,
    by simpa [expectedOut] using hOut ⟨0, by decide⟩ Bool.false,
    by simpa [expectedOut] using hOut ⟨0, by decide⟩ Bool.true,
    by simpa [expectedOut] using hOut ⟨1, by decide⟩ Bool.false,
    by simpa [expectedOut] using hOut ⟨1, by decide⟩ Bool.true,
    by simpa [expectedOut] using hOut ⟨2, by decide⟩ Bool.false,
    by simpa [expectedOut] using hOut ⟨2, by decide⟩ Bool.true,
    by simpa [expectedOut] using hOut ⟨3, by decide⟩ Bool.false,
    by simpa [expectedOut] using hOut ⟨3, by decide⟩ Bool.true,
    hFrame⟩

/-- Concrete early-start impossibility at the initial cleared state under `reach := .ownRank`:
neither `waitInEmit` nor `waitRedEmit` can fire before counter publication / ring delivery. -/
theorem concrete_initial_blocked_ownRank :
    let c0 := (launchOwnRank putCellWrites concreteVals).initial cleanInit
    (¬ ∃ mem' pend' v, Fire (launchOwnRank putCellWrites concreteVals) c0.toMachine
      (waitInEmit ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) mem' pend' v) ∧
    (¬ ∃ mem' pend' v, Fire (launchOwnRank putCellWrites concreteVals) c0.toMachine
      (waitRedEmit ⟨1, by decide⟩ (segOf ⟨1, by decide⟩ ⟨1, by decide⟩)) mem' pend' v) := by
  have h1 := no_early_ring_before_counter_ownRank (w := putCellWrites) (vals := concreteVals)
    cleanInit_cleared cleanInit_k21Env (.nil _) ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)
    (n := 0) (by rw [Launch.initial, cleanInit_cleared.cntZero]; rfl) (by decide)
  have h2 := no_early_k21_before_delivery_ownRank (w := putCellWrites) (vals := concreteVals)
    cleanInit_cleared cleanInit_k21Env (.nil _) ⟨1, by decide⟩ ⟨0, by decide⟩
    (by rw [Launch.initial, cleanInit_cleared.redFlagZero])
  exact ⟨h1.2.1, h2.1⟩

/-- Concrete stage-0 instantiation of `no_early_ring_before_counter_ownRank` for `r = 0`,
`s = segOf 0 0` across every reachable prefix where `cntAddr 0 (segOf 0 0) < 2`. -/
theorem concrete_stage0_no_early_initiate_ownRank {sched final}
    (run : Run (launchOwnRank putCellWrites concreteVals)
      ((launchOwnRank putCellWrites concreteVals).initial cleanInit) sched final)
    {n : Nat}
    (hcnt : (final.mem.cell (cntAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩))).readAs .nat = some n)
    (hlt : n < 2) :
    (∀ x ∈ final.history,
      x.event? ≠ some (ring ⟨0, by decide⟩, .initiate (ringTransfer ⟨0, by decide⟩ ⟨0, by decide⟩))) ∧
    (final.pc (ring ⟨0, by decide⟩) = some (.ready (.ringWaitIn ⟨0, by decide⟩)) ∨
     final.pc (ring ⟨0, by decide⟩) = some (.waiting (waitInEmit ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) [] (fun _ => .ringPut0))) := by
  have h := no_early_ring_before_counter_ownRank (w := putCellWrites) (vals := concreteVals)
    cleanInit_cleared cleanInit_k21Env run ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) hcnt hlt
  exact ⟨h.2.2.2.1 ⟨0, by decide⟩ rfl, h.2.2.2.2 rfl⟩

private theorem accessibleAt_own_rank (a : Agent) (p : Addr) (hr : p.space = .global a.rankOf) :
    AccessibleAt isSymm a p :=
  ⟨by rw [hr]; trivial, by rw [hr]; exact Or.inl rfl⟩

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

/-- Closed counter-1 witness for `no_early_ring_before_counter_ownRank`: on a concrete two-step
run from `cleanInit`, producer `prod 0 (segOf 0 0) false` stores and runs its `acq_rel` add, so
`cntAddr 0 (segOf 0 0)` reads `1`; the root with `n = 1` confirms `inFlag = 0`, `waitInEmit`
cannot fire, and `ring 0` has not left stage 0's wait. -/
theorem concrete_counter1_blocked_ownRank :
    ∃ sched final,
      Run (launchOwnRank putCellWrites concreteVals)
        ((launchOwnRank putCellWrites concreteVals).initial cleanInit) sched final ∧
      final.mem.cell (cntAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1 ∧
      final.mem.cell (inFlagAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 0 ∧
      (¬ ∃ mem' pend' v, Fire (launchOwnRank putCellWrites concreteVals) final.toMachine
        (waitInEmit ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) mem' pend' v) ∧
      (final.pc (ring ⟨0, by decide⟩) = some (.ready (.ringWaitIn ⟨0, by decide⟩)) ∨
       final.pc (ring ⟨0, by decide⟩) = some (.waiting (waitInEmit ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) [] (fun _ => .ringPut0))) := by
  let r0 : Fin 4 := ⟨0, by decide⟩
  let s0 : Fin 4 := segOf r0 ⟨0, by decide⟩
  let a : Agent := prod r0 s0 Bool.false
  let seg := prodStoreSeg r0 s0 Bool.false (concreteVals r0 s0 Bool.false)
  let c0 := (launchOwnRank putCellWrites concreteVals).initial cleanInit
  obtain ⟨σ1, hrun, hreads, hwrites, _, hframe, _⟩ :=
    prodStoreSeg_run r0 s0 Bool.false (concreteVals r0 s0 Bool.false) cleanInit
  have hpc0 : c0.pc a = some (.ready .prodStore) := by
    simp [c0, a, Launch.initial, launchOwnRank, launch_start_prod]
  let c1 : Config PC := { c0 with
    mem := σ1
    history := c0.history ++ [.segment a (seg.reads c0.mem) (seg.writes c0.mem)]
    pc := Function.update c0.pc a (some (.waiting (prodRmwEmit r0 s0 Bool.false) [] prodAfterRmw)) }
  have stp1 : step (launchOwnRank putCellWrites concreteVals) c0 (.agent a) c1 :=
    step.segment (l := launchOwnRank putCellWrites concreteVals) hpc0
      (by simp [launchOwnRank]; rfl) rfl
      (fun p hp => by
        change p ∈ seg.reads cleanInit ∪ seg.writes cleanInit at hp
        rw [hreads, hwrites] at hp
        simp only [Set.empty_union, Set.mem_singleton_iff] at hp
        subst hp
        refine ⟨accessibleAt_own_rank _ _ rfl, ?_⟩
        rintro ⟨t, hpos, _⟩
        simp [c0, Launch.initial, Machine.trace, Transfer.pending] at hpos)
      hrun
  let cnt := cntAddr r0 s0
  let c2 : Config PC := { c1 with
    mem := putCellWrites.put σ1 cnt (addOne (σ1.cell cnt))
    history := c1.history ++ [.issued a (prodRmwEmit r0 s0 Bool.false)]
    pc := Function.update c1.pc a (some (.ready (prodAfterRmw [some (σ1.cell cnt)]))) }
  have hpc1 : c1.pc a = some (.waiting (prodRmwEmit r0 s0 Bool.false) [] prodAfterRmw) := by
    simp [c1]
  have hnotInF1 : ∀ p, ¬ InFlight c1.trace p := by
    intro p ⟨t, hpos, _⟩
    simp [c1, c0, Launch.initial, Machine.trace, Transfer.pending, Occurrence.event?] at hpos
  have stp2 : step (launchOwnRank putCellWrites concreteVals) c1 (.agent a) c2 :=
    step.fire (l := launchOwnRank putCellWrites concreteVals) hpc1
      (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
      (.cons (fun _ p _ hm => by
          simp [prodRmwEmit, Event.accesses] at hm
          obtain ⟨_, rfl, _⟩ := hm
          exact accessibleAt_own_rank _ _ rfl)
        (fun _ p _ _ => hnotInF1 p)
        (by simp [PendingFence, prodRmwEmit])
        (Fire.update a cnt (.atomic .gpu .acqRel) addOne)
        (.nil _))
  have hcnt1 : c2.mem.cell cnt = .of .nat 1 := by
    have h0 : σ1.cell cnt = .of .nat 0 := by
      rw [hframe cnt (fun h => inAddr_ne_cntAddr _ _ _ _ _ h.symm)]
      exact cleanInit_cleared.cntZero r0 s0
    change (putCellWrites.put σ1 cnt (addOne (σ1.cell cnt))).cell cnt = _
    rw [putCellWrites.read_same, h0]; rfl
  have run : Run (launchOwnRank putCellWrites concreteVals) c0 [.agent a, .agent a] c2 :=
    .cons stp1 (.cons stp2 (.nil _))
  have h := no_early_ring_before_counter_ownRank (w := putCellWrites) (vals := concreteVals)
    cleanInit_cleared cleanInit_k21Env run r0 s0 (n := 1) (by rw [hcnt1]; rfl) (by decide)
  exact ⟨_, c2, run, hcnt1, h.1, h.2.1, h.2.2.2.2 rfl⟩

/-- Concrete stale-flag negative state: `inFlagAddr 0 (segOf 0 0) = 1` and
pre-store sentinels `99`, `101` in `inAddr 0 (segOf 0 0)`. -/
def staleInit : DistState :=
  let s0 := segOf ⟨0, by decide⟩ ⟨0, by decide⟩
  (((cleanInit.putCell (inFlagAddr ⟨0, by decide⟩ s0) (.of .nat 1))
    |>.putCell (inAddr ⟨0, by decide⟩ s0 Bool.false) (.of .bf16 (some 99)))
    |>.putCell (inAddr ⟨0, by decide⟩ s0 Bool.true) (.of .bf16 (some 101)))

/-- Concrete negative witness at `reach := .ownRank`: violating `ClearedRingFlags` with a stale
`inFlag = 1` allows `ring 0` to forward pre-store sentinels `99` and `101` to rank `3` (`toRank 0`)
before any producer CTA steps. -/
theorem concrete_stale_flag_negative_ownRank :
    ∃ sched final,
      Run (launchOwnRank putCellWrites concreteVals)
        ((launchOwnRank putCellWrites concreteVals).initial staleInit) sched final ∧
      (∀ r s q, final.pc (prod r s q) = some (.ready .prodStore)) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.false) = .of .bf16 (some 99) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.true) = .of .bf16 (some 101) ∧
      final.mem.cell (redFlagAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1 := by
  have hFlag : staleInit.cell (inFlagAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1 := by
    dsimp only [staleInit, DistState.putCell]
    rw [Function.update_of_ne (fun h => inAddr_ne_inFlagAddr _ _ _ _ _ h.symm),
        Function.update_of_ne (fun h => inAddr_ne_inFlagAddr _ _ _ _ _ h.symm),
        Function.update_self]
  have hS0 : staleInit.cell (inAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.false) = .of .bf16 (some 99) := by
    dsimp only [staleInit, DistState.putCell]
    rw [Function.update_of_ne (fun h => by cases (inAddr_inj h).2.2), Function.update_self]
  have hS1 : staleInit.cell (inAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.true) = .of .bf16 (some 101) := by
    dsimp only [staleInit, DistState.putCell]
    exact Function.update_self _ _ _
  exact stale_inFlag_allows_early_ring_ownRank putCellWrites concreteVals staleInit 99 101 hFlag hS0 hS1

#axiomsClean concrete_ring_judgments_ownRank
#axiomsClean concrete_ring_gemm_reduce_scatter_ownRank
#axiomsClean concrete_ring_can_complete_ownRank
#axiomsClean concrete_completed_readback_ownRank
#axiomsClean concrete_initial_blocked_ownRank
#axiomsClean concrete_stage0_no_early_initiate_ownRank
#axiomsClean concrete_counter1_blocked_ownRank
#axiomsClean concrete_stale_flag_negative_ownRank

/--
info: Trust assumptions used by concrete_ring_judgments_ownRank:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions concrete_ring_judgments_ownRank

/--
info: Trust assumptions used by concrete_ring_gemm_reduce_scatter_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_ring_gemm_reduce_scatter_ownRank

/--
info: Trust assumptions used by concrete_ring_can_complete_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_ring_can_complete_ownRank

/--
info: Trust assumptions used by concrete_completed_readback_ownRank:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions concrete_completed_readback_ownRank

/--
info: Trust assumptions used by concrete_initial_blocked_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_initial_blocked_ownRank

/--
info: Trust assumptions used by concrete_stage0_no_early_initiate_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_stage0_no_early_initiate_ownRank

/--
info: Trust assumptions used by concrete_counter1_blocked_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_counter1_blocked_ownRank

/--
info: Trust assumptions used by concrete_stale_flag_negative_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions concrete_stale_flag_negative_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank

/--
info: Trust assumptions used by VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank

end
end VeriTile.Tests.T08RingHandoffOwnRank
