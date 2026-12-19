import VeriTile.Dist.FiniteRuns
import bench.dist.moe.allgather_group_gemm.Proofs.BarrierSite

/-! #1967 (#1786 / #1446). Run-length step bounds on the D6 barrier-site launches
`barrierLaunch` and `rawFrontendLaunch`, sitting beside the unchanged signed D6 rows
(`consumer_launch`, `source_launch_body`) and the gate-checked barrier-site theorems in
`Proofs/BarrierSite.lean`.

Every launched CTA `gridAgent rank p` (`p < gridSize`) starts at `.ready .start` and executes:
- 1 scheduler step on the early-return path (`topCond = false`: `.start → none`), or
- 5 scheduler steps on the active path (`topCond = true`: `.start` segment → `arriveEmission`
  fire → `.barrierWait` segment → `waitEmission` fire → `.post` segment → `none`).

No `.initiate` event is ever emitted, so `s.pending = []` is invariant and there are zero
delivery steps. Consequently:
1. `barrierLaunch_run_length_le` and `rawFrontendLaunch_run_length_le`: unconditionally
   (zero extra premises, zero trust assumptions), every run prefix satisfies
   `cs.length ≤ 5 * gridSize`.
2. `barrierLaunch_exact_steps` and `rawFrontendLaunch_exact_steps`: under only the grid/buffer
   non-aliasing premises (`0 < N`, `0 < BN`, `0 < G`, `PlainRegion c`, `PlainRegion ntiles`,
   `c ≠ ntiles`, `hgrid`, `hntp` — strictly fewer premises than `consumer_barrier_launch`, zero
   trust assumptions), every run prefix satisfies
   `cs.length ≤ nbm * nbn + 4 * (min ntp nbm * nbn)` (with `nbn := (N + BN - 1) / BN`) and every
   completed run satisfies the exact equality `cs.length = nbm * nbn + 4 * (min ntp nbm * nbn)`.
   When `ntp = nbm`, every completed run has exact length `5 * gridSize`.
3. `barrierLaunch_exists_complete_exact` and `rawFrontendLaunch_exists_complete_exact`: under
   `HostLaunch`, `LaunchBuffers`, `hgrid`, `hntp`, and `RoutingTables` (no `Gathered`, no A20),
   both launches admit a completed run attaining exact length `gridSize + 4 * (ntp * nbn)`.
4. `barrierLaunch_step_bound_sharp` and `rawFrontendLaunch_step_bound_sharp`: concrete sharpness
   on `valState` (`gridSize = 2`, `nbm = 2`, `nbn = 1`, `ntp = 2`) attaining `10 = 5 * 2` on a
   completed run and formally refuting `cs.length ≤ 5 * 2 - 1` for both launches, with zero
   trust assumptions (`#print_trust_assumptions`: `none`). -/

namespace VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T04.Proofs.QuantFinalMemory

open private SoundTraceInv soundTraceInv_step soundTraceInv_run cursorSteps sum_range_update_lt
  start_next_cases prepare_pre_none barrierCta_start_none
  barrierLaunch_program_active barrierCta_start_false barrierCta_start_true
  barrierCta_barrierWait barrierCta_post_none barrierCta_post_some gridAgent_eq_iff
  rawFrontendLaunch_bisim run_append liftDistCursor_none liftDistCursor_ready
  liftDistCursor_waiting ofStmts_top_writes_empty ofStmts_pre_writes_empty
  ofStmts_top_pre_writes_empty ofStmts_nil_writes_empty ofStmts_nil_reads_empty
  sameLocal_refl sameLocal_trans gridAgent_not_within_ne counter_value_append_one
  inFlight_false_of_no_initiate
  from bench.dist.moe.allgather_group_gemm.Proofs.BarrierSite

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-! ## Unconditional upper bound (`5 * gridSize`) on `barrierLaunch` -/

private def barrierBudget (rank : Rank) (gridSize : Nat) (s : Config BarrierPC) : Nat :=
  ∑ p ∈ Finset.range gridSize, cursorSteps (s.pc (gridAgent rank p))

private theorem barrierBudget_initial
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState) :
    barrierBudget rank gridSize
      ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀) = 5 * gridSize := by
  unfold barrierBudget
  have heq : ∀ p ∈ Finset.range gridSize,
      cursorSteps (((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀).pc
          (gridAgent rank p)) = 5 := by
    intro p hp
    have hlt : p < gridSize := Finset.mem_range.mp hp
    simp [Launch.initial, barrierLaunch, gridAgent, gridCta, hlt, cursorSteps]
  rw [Finset.sum_congr rfl heq, Finset.sum_const, Finset.card_range, smul_eq_mul, Nat.mul_comm]

private theorem barrierBudget_step
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    {s u : Config BarrierPC} {ch : Choice}
    (hinv : SoundTraceInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w s)
    (hst : step (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w) s ch u) :
    barrierBudget rank gridSize u < barrierBudget rank gridSize s := by
  obtain ⟨hpending, -, hidle, hpc, -⟩ := hinv
  cases hst with
  | deliver outstanding =>
    rw [hpending] at outstanding; simp at outstanding
  | @segment ag pc seg mem atPC code _ _ _ =>
    have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
      by_contra hnot; push Not at hnot; rw [hidle ag hnot] at atPC; cases atPC
    obtain ⟨p, hp, rfl⟩ := hactive
    unfold barrierBudget
    apply sum_range_update_lt hp
    · intro q _ hqp
      have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
      simp only [Function.update_of_ne hne]
    · simp only [Function.update_self, atPC,
        barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles BM BN BK G
          TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hp]
      cases pc with
      | start =>
        rcases start_next_cases a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
            M N K sam sak sbe sbk sbn scm scn rank p symm s.mem with hf | he
        · rw [hf]; decide
        · rw [he]
          simp [Next.cursor, cursorSteps, arriveEmission, ctaBarrierArriveEvent,
            SiteEvent.emission, Event.bump?]
      | barrierWait =>
        rw [(barrierCta_barrierWait a b c bar sorted experts tiled segS segE ntiles BM BN BK G
          TOPK M N K sam sak sbe sbk sbn scm scn rank p symm s.mem).2.2.2]
        simp [Next.cursor, cursorSteps, waitEmission, ctaBarrierWaitEvent,
          SiteEvent.emission, Event.bump?]
      | post =>
        cases hpost : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)
            (s.mem.view (gridAgent rank p)) with
        | none =>
          rw [(barrierCta_post_none a b c bar sorted experts tiled segS segE ntiles BM BN BK G
            TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hpost).2.2.2]
          decide
        | some _ =>
          rw [(barrierCta_post_some a b c bar sorted experts tiled segS segE ntiles BM BN BK G
            TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hpost).2.2.2]
          decide
  | @fire ag h t k final values atPC _ _ =>
    have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
      by_contra hnot; push Not at hnot; rw [hidle ag hnot] at atPC; cases atPC
    obtain ⟨p, hp, rfl⟩ := hactive
    have hpc_p := hpc p hp
    rw [atPC] at hpc_p
    unfold barrierBudget
    apply sum_range_update_lt hp
    · intro q _ hqp
      have hne : gridAgent rank q ≠ gridAgent rank p := fun h => hqp ((gridAgent_eq_iff ..).mp h).2
      simp only [Function.update_of_ne hne]
    · simp only [Function.update_self, atPC]
      rcases hpc_p with ⟨rfl, rfl, hk, -⟩ | ⟨rfl, rfl, hk, -⟩
      · rw [hk values]
        simp [cursorSteps, arriveEmission, ctaBarrierArriveEvent, SiteEvent.emission, Event.bump?]
      · rw [hk values]
        simp [cursorSteps, waitEmission, ctaBarrierWaitEvent, SiteEvent.emission, Event.bump?]

/-- **Unconditional step bound on `barrierLaunch`:** Every execution prefix of `barrierLaunch`
(with the `__syncthreads()` CTA barrier arrival and wait present) takes at most `5 * gridSize`
scheduler choices (at most 5 per launched CTA: start segment, arrival fire, barrier-wait segment,
wait fire, post segment; zero deliveries). Holds for arbitrary initial state and parameters with
zero extra premises and zero trust assumptions. -/
theorem barrierLaunch_run_length_le
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    {cs : Schedule} {f : Config BarrierPC}
    (hrun : Run (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w)
      ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀) cs f) :
    cs.length ≤ 5 * gridSize := by
  let lB := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
  let I : Config BarrierPC → Nat → Prop := fun s n =>
    SoundTraceInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w s ∧
    n = barrierBudget rank gridSize s
  have hbase : I (lB.initial σ₀) (5 * gridSize) :=
    ⟨soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ (Run.nil _),
     (barrierBudget_initial a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀).symm⟩
  refine Run.length_le_of_decreasing I ?_ hrun hbase
  rintro s n ch u ⟨hinv, rfl⟩ hst
  exact ⟨barrierBudget rank gridSize u,
    barrierBudget_step a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w hinv hst,
    soundTraceInv_step a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank gridSize symm reach w hinv hst, rfl⟩

#axiomsClean barrierLaunch_run_length_le

/--
info: Trust assumptions used by barrierLaunch_run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions barrierLaunch_run_length_le

/-! ## Lockstep bisimulation run transfer between `barrierLaunch` and `rawFrontendLaunch` -/

private theorem rawFrontendLaunch_complete_iff
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (s : Config BarrierPC)
    (hidle : ∀ ag, (∀ p < gridSize, ag ≠ gridAgent rank p) → s.pc ag = none) :
    Complete (liftConfig a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn s) ↔ Complete s := by
  refine ⟨fun ⟨hpc, hpend⟩ => ⟨fun ag => ?_, hpend⟩, fun ⟨hpc, hpend⟩ => ⟨fun ag => ?_, hpend⟩⟩
  · by_cases hact : ∃ p < gridSize, ag = gridAgent rank p
    · obtain ⟨p, _, rfl⟩ := hact
      have h := hpc (gridAgent rank p)
      cases hpcB : s.pc (gridAgent rank p) with
      | none => rfl
      | some cur =>
        dsimp only [liftConfig] at h
        cases cur with
        | ready pc => rw [hpcB, liftDistCursor_ready] at h; cases h
        | waiting _ _ _ => rw [hpcB, liftDistCursor_waiting] at h; cases h
    · push Not at hact; exact hidle ag hact
  · simp [liftConfig, liftDistCursor, hpc ag]

private theorem rawFrontendLaunch_run_backward
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    {cs : Schedule} {u : Config Cursor}
    (hrun : Run (rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w)
      ((rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀) cs u) :
    ∃ s, Run (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w)
      ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀) cs s ∧
      u = liftConfig a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn s := by
  let lB := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
  let lR := rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
  let lift := liftConfig a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
    sam sak sbe sbk sbn scm scn
  obtain ⟨hInitEq, -, hBwd⟩ := rawFrontendLaunch_bisim a b c bar sorted experts tiled segS segE
    ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀
  have go : ∀ {u1 u2 cs}, Run lR u1 cs u2 → ∀ s1,
      (∃ cs0, Run lB (lB.initial σ₀) cs0 s1) → u1 = lift s1 →
      ∃ s2, Run lB s1 cs s2 ∧ u2 = lift s2 := by
    intro u1 u2 cs hr
    induction hr with
    | nil => intro s1 _ heq; exact ⟨s1, .nil s1, heq⟩
    | @cons u1 u2 u3 ch cs st rest ih =>
      intro s1 ⟨cs0, hcs0⟩ heq
      subst heq
      have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G
        TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hcs0
      obtain ⟨s2, hstB, rfl⟩ := hBwd s1 ch u2 hinv.2.2.1 hinv.1 st
      have hcs1 : Run lB (lB.initial σ₀) (cs0 ++ [ch]) s2 := run_append hcs0 (.cons hstB (.nil _))
      obtain ⟨s3, hrestB, rfl⟩ := ih s2 ⟨cs0 ++ [ch], hcs1⟩ rfl
      exact ⟨s3, .cons hstB hrestB, rfl⟩
  exact go hrun (lB.initial σ₀) ⟨[], .nil _⟩ hInitEq.symm

private theorem rawFrontendLaunch_run_forward
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    {cs : Schedule} {s : Config BarrierPC}
    (hrun : Run (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w)
      ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀) cs s) :
    Run (rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w)
      ((rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀) cs
      (liftConfig a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn s) := by
  let lB := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
  let lR := rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w
  let lift := liftConfig a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
    sam sak sbe sbk sbn scm scn
  obtain ⟨hInitEq, hFwd, -⟩ := rawFrontendLaunch_bisim a b c bar sorted experts tiled segS segE
    ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀
  have go : ∀ {s1 s2 cs}, (∃ cs0, Run lB (lB.initial σ₀) cs0 s1) →
      Run lB s1 cs s2 → Run lR (lift s1) cs (lift s2) := by
    intro s1 s2 cs hreach hr
    induction hr with
    | nil => exact .nil _
    | @cons s1 s2 s3 ch cs st rest ih =>
      obtain ⟨cs0, hcs0⟩ := hreach
      have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G
        TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hcs0
      have hstR := hFwd s1 ch s2 hinv.2.2.1 hinv.1 st
      have hcs1 : Run lB (lB.initial σ₀) (cs0 ++ [ch]) s2 := run_append hcs0 (.cons st (.nil _))
      exact .cons hstR (ih ⟨cs0 ++ [ch], hcs1⟩)
  rw [← hInitEq]
  exact go ⟨[], .nil _⟩ hrun

/-- **Unconditional step bound on `rawFrontendLaunch`:** Transferred directly from
`barrierLaunch_run_length_le` through the exact 1-to-1 lockstep bisimulation
`rawFrontendLaunch_bisim`. Every run prefix of `rawFrontendLaunch : Launch Cursor` takes at most
`5 * gridSize` scheduler choices, with zero extra premises and zero trust assumptions. -/
theorem rawFrontendLaunch_run_length_le
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (gridSize : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    {cs : Schedule} {f : Config Cursor}
    (hrun : Run (rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w)
      ((rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).initial σ₀) cs f) :
    cs.length ≤ 5 * gridSize := by
  obtain ⟨s, hs, -⟩ := rawFrontendLaunch_run_backward a b c bar sorted experts tiled segS segE
    ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hrun
  exact barrierLaunch_run_length_le a b c bar sorted experts tiled segS segE ntiles BM BN BK G
    TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w σ₀ hs

#axiomsClean rawFrontendLaunch_run_length_le

/--
info: Trust assumptions used by rawFrontendLaunch_run_length_le:
  none
-/
#guard_msgs in
#print_trust_assumptions rawFrontendLaunch_run_length_le

/-! ## Exact closed-form step count (`gridSize + 4 * (min ntp nbm * nbn)`) -/

private theorem postStmts_writes_only_c (b c : RegionName) (BM BN BK : Nat)
    (N K sak sbe sbk sbn scm scn : Int) (s : BlockState) :
    (stmtsFoot (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) s).2 ⊆ {x | x.1 = c} := by
  have hloop_empty : ∀ t : BlockState,
      (stmtFoot (.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt (kStop BK K)
        (.constNat 1) (loopBody BM BN BK K sak sbk)) t).2 = ∅ := by
    intro t
    simp only [stmtFoot, Foot.seq_snd, Set.empty_union]
    cases evalOp (Op.constNat 0).castNatToInt t with
    | none => rfl
    | some va =>
      cases evalOp (kStop BK K) t with
      | none => rfl
      | some vb =>
        cases evalOp (.constNat 1) t with
        | none => rfl
        | some vc =>
          have hbody : ∀ u : BlockState, True →
              (stmtsFoot (loopBody BM BN BK K sak sbk) u).1 ⊆ Set.univ ∧
              (stmtsFoot (loopBody BM BN BK K sak sbk) u).2 = ∅ ∧
              ∀ u', stepStmts (loopBody BM BN BK K sak sbk) u = some u' → True := by
            intro u _
            apply stmtsFoot_inv (Q := Set.univ) (I := fun _ => True)
            · intro st hst w _
              simp only [loopBody, loadA, loadB, accumulate, List.mem_cons,
                List.not_mem_nil, or_false] at hst
              rcases hst with rfl | rfl | rfl | rfl | rfl | rfl <;>
                exact ⟨Set.subset_univ _, by simp [stmtFoot], fun _ _ => trivial⟩
            · trivial
          exact (rangeIntFoot_inv (Q := Set.univ) (I := fun _ => True) "vt_range_index0"
            (loopBody BM BN BK K sak sbk) (fun _ _ _ => trivial) hbody
            (vb.data PUnit.unit) (vc.data PUnit.unit)
            ((vb.data PUnit.unit - va.data PUnit.unit).toNat)
            (va.data PUnit.unit) t le_rfl trivial).2
  unfold postStmts
  -- Step through the first 5 write-free statements
  rw [stmtsFoot.eq_def]; simp only [stmtFoot, Foot.seq_snd, Set.empty_union]
  cases h1 : stepStmt _ s with
  | none => exact Set.empty_subset _
  | some s1 =>
    dsimp only; rw [stmtsFoot.eq_def]; simp only [stmtFoot, Foot.seq_snd, Set.empty_union]
    cases h2 : stepStmt _ s1 with
    | none => exact Set.empty_subset _
    | some s2 =>
      dsimp only; rw [stmtsFoot.eq_def]; simp only [Foot.seq_snd, hloop_empty s2, Set.empty_union]
      cases h3 : stepStmt _ s2 with
      | none => exact Set.empty_subset _
      | some s3 =>
        dsimp only; rw [stmtsFoot.eq_def]; simp only [stmtFoot, Foot.seq_snd, Set.empty_union]
        cases h4 : stepStmt _ s3 with
        | none => exact Set.empty_subset _
        | some s4 =>
          dsimp only; rw [stmtsFoot.eq_def]; simp only [stmtFoot, Foot.seq_snd, Set.empty_union]
          cases h5 : stepStmt _ s4 with
          | none => exact Set.empty_subset _
          | some s5 =>
            -- Statement 6: assign `c_ptrs` with base `ptrBase c`
            dsimp only; rw [stmtsFoot.eq_def]; simp only [stmtFoot, Foot.seq_snd, Set.empty_union]
            cases h6 : stepStmt _ s5 with
            | none => exact Set.empty_subset _
            | some s6 =>
              -- Extract the `c_ptrs` tile and show every pointer has region `c`
              have hcptrs : ∃ t : Tile .ptr [BM, BN],
                  s6.regs .ptr [BM, BN] "c_ptrs" = some t ∧ ∀ idx, (t.data idx).1 = c := by
                rw [stepStmt] at h6
                cases hev : evalOp
                    (.ptrAdd .scalarL (.ptrBase c)
                      (Op.add .int Broadcast.nil.consL.consR
                        (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) (.constInt scm))
                        (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn"))
                          (.constInt scn))).castIntToNat) s5 with
                | none => rw [hev] at h6; cases h6
                | some t =>
                  rw [hev] at h6
                  cases Option.some.inj h6
                  refine ⟨t, by simp [BlockState.setReg], ?_⟩
                  rw [evalOp_ptrAdd, evalOp_ptrBase] at hev
                  cases hoff : evalOp
                      (Op.add .int Broadcast.nil.consL.consR
                        (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) (.constInt scm))
                        (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn"))
                          (.constInt scn))).castIntToNat s5 with
                  | none => rw [hoff] at hev; cases hev
                  | some voff =>
                    rw [hoff] at hev
                    cases Option.some.inj hev
                    intro idx
                    rfl
              obtain ⟨t, ht6, hregc⟩ := hcptrs
              -- Statement 7: assign `c_mask` (`.bool`), preserves `.ptr` register `"c_ptrs"`
              dsimp only; rw [stmtsFoot.eq_def]; simp only [stmtFoot, Foot.seq_snd, Set.empty_union]
              cases h7 : stepStmt _ s6 with
              | none => exact Set.empty_subset _
              | some s7 =>
                have ht7 : s7.regs .ptr [BM, BN] "c_ptrs" = some t := by
                  rw [stepStmt] at h7
                  cases hev7 : evalOp _ s6 with
                  | none => rw [hev7] at h7; cases h7
                  | some vm =>
                    rw [hev7] at h7
                    cases Option.some.inj h7
                    simpa [BlockState.setReg] using ht6
                -- Statement 8: store to `c_ptrs`
                dsimp only; rw [stmtsFoot.eq_def]; simp only [stmtFoot, Foot.seq_snd]
                intro x hx
                rcases hx with hx | hx
                · simp only [accessCells, evalOp_ref, ht7, Set.mem_setOf_eq] at hx
                  obtain ⟨pt, hpt, i, -, rfl⟩ := hx
                  cases Option.some.inj hpt
                  exact hregc i
                · split at hx <;> simp [stmtsFoot.eq_def] at hx

/-- Exact remaining scheduler steps for a CTA whose early-return flag is `active`. -/
def exactCursorSteps (active : Bool) : Option (Dist.Cursor BarrierPC) → Nat
  | none => 0
  | some (.ready .post) => 1
  | some (.waiting h _ _) => if h.event.bump?.isSome then 4 else 2
  | some (.ready .barrierWait) => 3
  | some (.ready .start) => if active then 5 else 1

private def exactBudget (nbm nbn G ntp : Nat) (rank : Rank) (s : Config BarrierPC) : Nat :=
  ∑ p ∈ Finset.range (nbm * nbn),
    exactCursorSteps (decide ((swizzle nbm nbn G p).1 < ntp)) (s.pc (gridAgent rank p))

private theorem sum_range_update_sub_one {gridSize p : Nat} (hp : p < gridSize) (f g : Nat → Nat)
    (heq : ∀ q < gridSize, q ≠ p → g q = f q) (hdrop : g p + 1 = f p) :
    (∑ q ∈ Finset.range gridSize, g q) + 1 = ∑ q ∈ Finset.range gridSize, f q := by
  have hp_mem : p ∈ Finset.range gridSize := Finset.mem_range.mpr hp
  rw [← Finset.add_sum_erase _ g hp_mem, ← Finset.add_sum_erase _ f hp_mem]
  have hrest : ∑ q ∈ (Finset.range gridSize).erase p, g q =
      ∑ q ∈ (Finset.range gridSize).erase p, f q := by
    apply Finset.sum_congr rfl
    intro q hq
    exact heq q (Finset.mem_range.mp (Finset.mem_of_mem_erase hq)) (Finset.ne_of_mem_erase hq)
  rw [hrest]
  omega

private theorem exactBudget_initial_eq
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (nbm ntp : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    (hN : 0 < N) (hBN : 0 < BN) (hG : 0 < G) :
    let nbn := (N + BN - 1) / BN
    exactBudget nbm nbn G ntp rank
      ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w).initial σ₀) =
      nbm * nbn + 4 * (min ntp nbm * nbn) := by
  intro nbn
  have hnbnPos : 0 < nbn := Nat.div_pos (by omega) hBN
  obtain ⟨perm, hperm⟩ := swizzle_perm (nbm := nbm) hnbnPos hG
  unfold exactBudget
  have hstep1 : ∑ p ∈ Finset.range (nbm * nbn),
      exactCursorSteps (decide ((swizzle nbm nbn G p).1 < ntp))
        (((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w).initial σ₀).pc
            (gridAgent rank p)) =
      ∑ p : Fin (nbm * nbn), (if (perm p).1.val < ntp then 5 else 1) := by
    rw [← Fin.sum_univ_eq_sum_range (fun p =>
      exactCursorSteps (decide ((swizzle nbm nbn G p).1 < ntp))
        (((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
          sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w).initial σ₀).pc
            (gridAgent rank p)))]
    apply Finset.sum_congr rfl
    intro p _
    have hpc : ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w).initial σ₀).pc
          (gridAgent rank p.val) = some (.ready .start) := by
      simp [Launch.initial, barrierLaunch, gridAgent, gridCta, p.isLt]
    rw [hpc]
    have hfst : (swizzle nbm nbn G p.val).1 = (perm p).1.val :=
      (congrArg Prod.fst (hperm p)).symm
    rw [hfst]
    by_cases hlt : (perm p).1.val < ntp <;> simp [exactCursorSteps, hlt]
  rw [hstep1]
  rw [Fintype.sum_equiv perm _ (fun xy : Fin nbm × Fin nbn => if xy.1.val < ntp then 5 else 1)
    (fun _ => rfl)]
  rw [Fintype.sum_prod_type]
  have hinner : ∀ x : Fin nbm,
      ∑ _ : Fin nbn, (if x.val < ntp then (5 : Nat) else 1) =
        nbn * (if x.val < ntp then 5 else 1) := fun x => by
    simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  simp_rw [hinner, ← Finset.mul_sum]
  have hsplit : ∑ x : Fin nbm, (if x.val < ntp then (5 : Nat) else 1) =
      nbm + 4 * min ntp nbm := by
    rw [Fin.sum_univ_eq_sum_range (fun k => if k < ntp then (5 : Nat) else 1)]
    clear hinner hstep1 perm hperm hnbnPos nbn
    induction nbm with
    | zero => simp
    | succ m ih =>
      rw [Finset.sum_range_succ, ih]
      by_cases h : m < ntp
      · rw [if_pos h]
        have hmin1 : min ntp m = m := Nat.min_eq_right (Nat.le_of_lt h)
        have hmin2 : min ntp (m + 1) = m + 1 := Nat.min_eq_right h
        omega
      · rw [if_neg h]
        have hmin1 : min ntp m = ntp := Nat.min_eq_left (by omega)
        have hmin2 : min ntp (m + 1) = ntp := Nat.min_eq_left (by omega)
        omega
  rw [hsplit]
  ring

private def ExactStepInv (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (nbm : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    (s : Config BarrierPC) : Prop :=
  let nbn := (N + BN - 1) / BN
  let gridSize := nbm * nbn
  SoundTraceInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
    sam sak sbe sbk sbn scm scn rank gridSize symm reach w s ∧
  s.mem.cell ⟨.global rank, ntiles, 0⟩ = σ₀.cell ⟨.global rank, ntiles, 0⟩ ∧
  ∀ p < gridSize, s.pc (gridAgent rank p) = some (.ready .start) →
    DistState.SameLocal (gridAgent rank p) σ₀ s.mem

private theorem exactStepInv_step
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (nbm ntp : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    (hN : 0 < N) (hBN : 0 < BN) (hG : 0 < G)
    (hc_plain : PlainRegion c) (hnt_plain : PlainRegion ntiles) (hc_ne : c ≠ ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    {s u : Config BarrierPC} {ch : Choice}
    (hinv : ExactStepInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank nbm symm reach w σ₀ s)
    (hst : step (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w) s ch u) :
    ExactStepInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank nbm symm reach w σ₀ u ∧
    exactBudget nbm ((N + BN - 1) / BN) G ntp rank u + 1 =
      exactBudget nbm ((N + BN - 1) / BN) G ntp rank s := by
  set nbn := (N + BN - 1) / BN
  set gridSize := nbm * nbn
  have hsound' := soundTraceInv_step a b c bar sorted experts tiled segS segE ntiles BM BN BK G
    TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hinv.1 hst
  obtain ⟨⟨hpending, -, hidle, hpc, -⟩, hnt_cell, hloc_start⟩ := hinv
  cases hst with
  | deliver outstanding =>
    rw [hpending] at outstanding; simp at outstanding
  | @segment ag pc seg mem atPC code _ _ success =>
    have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
      by_contra hnot; push Not at hnot; rw [hidle ag hnot] at atPC; cases atPC
    obtain ⟨p, hp, rfl⟩ := hactive
    have hprog := barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles
      BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hp
    cases pc with
    | start =>
      have hloc_p := hloc_start p hp atPC
      have hnp_s : (s.mem.view (gridAgent rank p)).numPids 0 = gridSize := by
        rw [← hgrid p hp]; exact (congrArg (fun st => st.numPids 0) hloc_p).symm
      have hnt_s : tbl (s.mem.view (gridAgent rank p)) ntiles 0 = ntp := by
        have hmem_nt : (s.mem.view (gridAgent rank p)).mem ntiles 0 =
            (σ₀.view (gridAgent rank 0)).mem ntiles 0 := by
          rw [view_mem_plain s.mem rank p hnt_plain, view_mem_plain σ₀ rank 0 hnt_plain, hnt_cell]
        rw [← hntp]
        simp only [tbl, BlockState.readMemValue, BlockState.readMemTyped, hmem_nt]
      obtain ⟨s0, htop, -, -, hpm0, hpn0, hcond0⟩ :=
        top_run (s.mem.view (gridAgent rank p)) ntiles BN G N nbm p hN hBN hG rfl hnp_s hp
      have hcond0' : s0.regs .bool [] topCond =
          some (Tile.scalar (decide ((swizzle nbm nbn G p).1 < ntp))) := by
        rw [hcond0, hnt_s]; congr 1; congr 1
        exact decide_eq_decide.mpr Int.ofNat_lt
      by_cases hact : (swizzle nbm nbn G p).1 < ntp
      · have hcond_t : s0.regs .bool [] topCond = some (Tile.scalar Bool.true) := by
          rw [hcond0']; simp [hact]
        obtain ⟨s1, hpre⟩ : ∃ s1,
            stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s0 = some s1 := by
          cases hr : stepStmts (preStmts a sorted experts tiled BM BN BK TOPK M N sam sak) s0 with
          | some v => exact ⟨v, rfl⟩
          | none =>
            have bad := prepare_pre_none a b c bar sorted experts tiled segS segE ntiles BM BN BK
              G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond_t hr
            have fail := (barrierCta_start_none a b c bar sorted experts tiled segS segE ntiles
              BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm (σ := s.mem) bad).1
            rw [code, hprog, fail] at success
            cases success
        obtain ⟨hR, -, -, hNx⟩ := barrierCta_start_true a b c bar sorted experts tiled segS segE
          ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond_t hpre
        have hrun_tp : (Segment.ofStmts (gridAgent rank p)
            (topStmts ntiles BN G N ++
              preStmts a sorted experts tiled BM BN BK TOPK M N sam sak)).run s.mem = some mem := by
          rw [code, hprog, hR] at success; exact success
        have hfs := Segment.ofStmts_footprintSound (gridCta rank p)
          (topStmts ntiles BN G N ++ preStmts a sorted experts tiled BM BN BK TOPK M N sam sak)
        have hnt_eq : mem.cell ⟨.global rank, ntiles, 0⟩ = σ₀.cell ⟨.global rank, ntiles, 0⟩ := by
          have hf := hfs.frame s.mem mem hrun_tp ⟨.global rank, ntiles, 0⟩ (by
            change ⟨.global rank, ntiles, 0⟩ ∉ (Segment.ofStmts (gridAgent rank p) _).writes s.mem
            rw [ofStmts_top_pre_writes_empty]; simp)
          exact hf.trans hnt_cell
        have hloc' : ∀ q < gridSize,
            (Function.update s.pc (gridAgent rank p)
              (((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
                M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).program
                  (gridAgent rank p)).next .start s.mem).cursor) (gridAgent rank q) =
              some (.ready .start) →
            DistState.SameLocal (gridAgent rank q) σ₀ mem := by
          intro q hq hpcq
          by_cases hqp : q = p
          · subst hqp
            simp only [Function.update_self, hprog, hNx, Next.cursor] at hpcq
            cases hpcq
          · have hne : gridAgent rank q ≠ gridAgent rank p :=
              fun h => hqp ((gridAgent_eq_iff ..).mp h).2
            rw [Function.update_of_ne hne] at hpcq
            obtain ⟨h1, h2⟩ := gridAgent_not_within_ne (Ne.symm hqp)
            exact sameLocal_trans (hloc_start q hq hpcq)
              ((hfs.confined s.mem mem hrun_tp).2 (gridAgent rank q) h1 h2)
        refine ⟨⟨hsound', hnt_eq, hloc'⟩, ?_⟩
        unfold exactBudget
        apply sum_range_update_sub_one hp
        · intro q _ hqp
          have hne : gridAgent rank q ≠ gridAgent rank p :=
            fun h => hqp ((gridAgent_eq_iff ..).mp h).2
          simp only [Function.update_of_ne hne]
        · simp only [Function.update_self, atPC, hprog, hNx, Next.cursor, exactCursorSteps,
            hact, decide_true, arriveEmission, ctaBarrierArriveEvent, SiteEvent.emission,
            Event.bump?]
          rfl
      · have hcond_f : s0.regs .bool [] topCond = some (Tile.scalar Bool.false) := by
          rw [hcond0']; simp [hact]
        obtain ⟨hR, -, -, hNx⟩ := barrierCta_start_false a b c bar sorted experts tiled segS segE
          ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm htop hcond_f
        have hrun_t : (Segment.ofStmts (gridAgent rank p) (topStmts ntiles BN G N)).run s.mem =
            some mem := by
          rw [code, hprog, hR] at success; exact success
        have hfs := Segment.ofStmts_footprintSound (gridCta rank p) (topStmts ntiles BN G N)
        have hnt_eq : mem.cell ⟨.global rank, ntiles, 0⟩ = σ₀.cell ⟨.global rank, ntiles, 0⟩ := by
          have hf := hfs.frame s.mem mem hrun_t ⟨.global rank, ntiles, 0⟩ (by
            change ⟨.global rank, ntiles, 0⟩ ∉ (Segment.ofStmts (gridAgent rank p) _).writes s.mem
            rw [ofStmts_top_writes_empty]; simp)
          exact hf.trans hnt_cell
        have hloc' : ∀ q < gridSize,
            (Function.update s.pc (gridAgent rank p)
              (((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
                M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).program
                  (gridAgent rank p)).next .start s.mem).cursor) (gridAgent rank q) =
              some (.ready .start) →
            DistState.SameLocal (gridAgent rank q) σ₀ mem := by
          intro q hq hpcq
          by_cases hqp : q = p
          · subst hqp
            simp only [Function.update_self, hprog, hNx, Next.cursor] at hpcq
            cases hpcq
          · have hne : gridAgent rank q ≠ gridAgent rank p :=
              fun h => hqp ((gridAgent_eq_iff ..).mp h).2
            rw [Function.update_of_ne hne] at hpcq
            obtain ⟨h1, h2⟩ := gridAgent_not_within_ne (Ne.symm hqp)
            exact sameLocal_trans (hloc_start q hq hpcq)
              ((hfs.confined s.mem mem hrun_t).2 (gridAgent rank q) h1 h2)
        refine ⟨⟨hsound', hnt_eq, hloc'⟩, ?_⟩
        unfold exactBudget
        apply sum_range_update_sub_one hp
        · intro q _ hqp
          have hne : gridAgent rank q ≠ gridAgent rank p :=
            fun h => hqp ((gridAgent_eq_iff ..).mp h).2
          simp only [Function.update_of_ne hne]
        · simp only [Function.update_self, atPC, hprog, hNx, Next.cursor, exactCursorSteps,
            hact, decide_false]
          rfl
    | barrierWait =>
      obtain ⟨hR, -, -, hNx⟩ := barrierCta_barrierWait a b c bar sorted experts tiled segS segE
        ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm s.mem
      have hrun_nil : (Segment.ofStmts (gridAgent rank p) []).run s.mem = some mem := by
        rw [code, hprog, hR] at success; exact success
      have hfs := Segment.ofStmts_footprintSound (gridCta rank p) []
      have hnt_eq : mem.cell ⟨.global rank, ntiles, 0⟩ = σ₀.cell ⟨.global rank, ntiles, 0⟩ := by
        have hf := hfs.frame s.mem mem hrun_nil ⟨.global rank, ntiles, 0⟩ (by
          change ⟨.global rank, ntiles, 0⟩ ∉ (Segment.ofStmts (gridAgent rank p) []).writes s.mem
          rw [ofStmts_nil_writes_empty]; simp)
        exact hf.trans hnt_cell
      have hloc' : ∀ q < gridSize,
          (Function.update s.pc (gridAgent rank p)
            (((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
              M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).program
                (gridAgent rank p)).next .barrierWait s.mem).cursor) (gridAgent rank q) =
            some (.ready .start) →
          DistState.SameLocal (gridAgent rank q) σ₀ mem := by
        intro q hq hpcq
        by_cases hqp : q = p
        · subst hqp
          simp only [Function.update_self, hprog, hNx, Next.cursor] at hpcq
          cases hpcq
        · have hne : gridAgent rank q ≠ gridAgent rank p :=
            fun h => hqp ((gridAgent_eq_iff ..).mp h).2
          rw [Function.update_of_ne hne] at hpcq
          obtain ⟨h1, h2⟩ := gridAgent_not_within_ne (Ne.symm hqp)
          exact sameLocal_trans (hloc_start q hq hpcq)
            ((hfs.confined s.mem mem hrun_nil).2 (gridAgent rank q) h1 h2)
      refine ⟨⟨hsound', hnt_eq, hloc'⟩, ?_⟩
      unfold exactBudget
      apply sum_range_update_sub_one hp
      · intro q _ hqp
        have hne : gridAgent rank q ≠ gridAgent rank p :=
          fun h => hqp ((gridAgent_eq_iff ..).mp h).2
        simp only [Function.update_of_ne hne]
      · simp only [Function.update_self, atPC, hprog, hNx, Next.cursor, exactCursorSteps,
          waitEmission, ctaBarrierWaitEvent, SiteEvent.emission, Event.bump?]
        rfl
    | post =>
      cases hpost : stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)
          (s.mem.view (gridAgent rank p)) with
      | none =>
        obtain ⟨hR, -, -, -⟩ := barrierCta_post_none a b c bar sorted experts tiled segS segE
          ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hpost
        rw [code, hprog, hR] at success; cases success
      | some s2 =>
        obtain ⟨hR, -, -, hNx⟩ := barrierCta_post_some a b c bar sorted experts tiled segS segE
          ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank p symm hpost
        have hrun_post : (Segment.ofStmts (gridAgent rank p)
            (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)).run s.mem = some mem := by
          rw [code, hprog, hR] at success; exact success
        have hfs := Segment.ofStmts_footprintSound (gridCta rank p)
          (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)
        have hnt_not_w : ⟨.global rank, ntiles, 0⟩ ∉
            (Segment.ofStmts (gridAgent rank p)
              (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)).writes s.mem := by
          rintro ⟨x, hx, haddr⟩
          have hxc : x.1 = c := postStmts_writes_only_c b c BM BN BK N K sak sbe sbk sbn scm scn
            (s.mem.view (gridAgent rank p)) hx
          rw [address_plain_gridAgent rank p (by rw [hxc]; exact hc_plain)] at haddr
          exact hc_ne (hxc.symm.trans (congrArg Addr.region haddr))
        have hnt_eq : mem.cell ⟨.global rank, ntiles, 0⟩ = σ₀.cell ⟨.global rank, ntiles, 0⟩ :=
          (hfs.frame s.mem mem hrun_post ⟨.global rank, ntiles, 0⟩ hnt_not_w).trans hnt_cell
        have hloc' : ∀ q < gridSize,
            (Function.update s.pc (gridAgent rank p)
              (((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
                M N K sam sak sbe sbk sbn scm scn rank gridSize symm reach w).program
                  (gridAgent rank p)).next .post s.mem).cursor) (gridAgent rank q) =
              some (.ready .start) →
            DistState.SameLocal (gridAgent rank q) σ₀ mem := by
          intro q hq hpcq
          by_cases hqp : q = p
          · subst hqp
            simp only [Function.update_self, hprog, hNx, Next.cursor] at hpcq
            cases hpcq
          · have hne : gridAgent rank q ≠ gridAgent rank p :=
              fun h => hqp ((gridAgent_eq_iff ..).mp h).2
            rw [Function.update_of_ne hne] at hpcq
            obtain ⟨h1, h2⟩ := gridAgent_not_within_ne (Ne.symm hqp)
            exact sameLocal_trans (hloc_start q hq hpcq)
              ((hfs.confined s.mem mem hrun_post).2 (gridAgent rank q) h1 h2)
        refine ⟨⟨hsound', hnt_eq, hloc'⟩, ?_⟩
        unfold exactBudget
        apply sum_range_update_sub_one hp
        · intro q _ hqp
          have hne : gridAgent rank q ≠ gridAgent rank p :=
            fun h => hqp ((gridAgent_eq_iff ..).mp h).2
          simp only [Function.update_of_ne hne]
        · simp only [Function.update_self, atPC, hprog, hNx, Next.cursor, exactCursorSteps]
  | @fire ag h t k final values atPC _ events =>
    have hactive : ∃ p < gridSize, ag = gridAgent rank p := by
      by_contra hnot; push Not at hnot; rw [hidle ag hnot] at atPC; cases atPC
    obtain ⟨p, hp, rfl⟩ := hactive
    have hpc_p := hpc p hp
    rw [atPC] at hpc_p
    rcases hpc_p with ⟨rfl, rfl, hk, -⟩ | ⟨rfl, rfl, hk, -⟩
    · cases events with
      | cons _ _ _ fire rest =>
        cases rest
        cases fire with
        | bump _ _ _ _ =>
          have hloc' : ∀ q < gridSize,
              (Function.update s.pc (gridAgent rank p) (some (.ready (k [none]))))
                (gridAgent rank q) = some (.ready .start) →
              DistState.SameLocal (gridAgent rank q) σ₀ s.mem := by
            intro q hq hpcq
            by_cases hqp : q = p
            · subst hqp
              simp only [Function.update_self, hk] at hpcq
              cases hpcq
            · have hne : gridAgent rank q ≠ gridAgent rank p :=
                fun h => hqp ((gridAgent_eq_iff ..).mp h).2
              rw [Function.update_of_ne hne] at hpcq
              exact hloc_start q hq hpcq
          refine ⟨⟨hsound', hnt_cell, hloc'⟩, ?_⟩
          unfold exactBudget
          apply sum_range_update_sub_one hp
          · intro q _ hqp
            have hne : gridAgent rank q ≠ gridAgent rank p :=
              fun h => hqp ((gridAgent_eq_iff ..).mp h).2
            simp only [Function.update_of_ne hne]
          · simp only [Function.update_self, atPC, hk, exactCursorSteps, arriveEmission,
              ctaBarrierArriveEvent, SiteEvent.emission, Event.bump?]
            rfl
    · cases events with
      | cons _ _ _ fire rest =>
        cases rest
        cases fire with
        | wait _ _ _ _ _ _ _ _ =>
          have hloc' : ∀ q < gridSize,
              (Function.update s.pc (gridAgent rank p) (some (.ready (k [none]))))
                (gridAgent rank q) = some (.ready .start) →
              DistState.SameLocal (gridAgent rank q) σ₀ s.mem := by
            intro q hq hpcq
            by_cases hqp : q = p
            · subst hqp
              simp only [Function.update_self, hk] at hpcq
              cases hpcq
            · have hne : gridAgent rank q ≠ gridAgent rank p :=
                fun h => hqp ((gridAgent_eq_iff ..).mp h).2
              rw [Function.update_of_ne hne] at hpcq
              exact hloc_start q hq hpcq
          refine ⟨⟨hsound', hnt_cell, hloc'⟩, ?_⟩
          unfold exactBudget
          apply sum_range_update_sub_one hp
          · intro q _ hqp
            have hne : gridAgent rank q ≠ gridAgent rank p :=
              fun h => hqp ((gridAgent_eq_iff ..).mp h).2
            simp only [Function.update_of_ne hne]
          · simp only [Function.update_self, atPC, hk, exactCursorSteps, waitEmission,
              ctaBarrierWaitEvent, SiteEvent.emission, Event.bump?]
            rfl

private theorem exactStepInv_run
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (nbm ntp : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    (hN : 0 < N) (hBN : 0 < BN) (hG : 0 < G)
    (hc_plain : PlainRegion c) (hnt_plain : PlainRegion ntiles) (hc_ne : c ≠ ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    {s f : Config BarrierPC} {cs : Schedule}
    (hinv : ExactStepInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank nbm symm reach w σ₀ s)
    (hrun : Run (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w) s cs f) :
    ExactStepInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank nbm symm reach w σ₀ f ∧
    cs.length + exactBudget nbm ((N + BN - 1) / BN) G ntp rank f =
      exactBudget nbm ((N + BN - 1) / BN) G ntp rank s := by
  induction hrun with
  | nil => exact ⟨hinv, by simp⟩
  | cons st _ ih =>
    obtain ⟨hinv', hdrop⟩ := exactStepInv_step a b c bar sorted experts tiled segS segE ntiles
      BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank nbm ntp symm reach w σ₀
      hN hBN hG hc_plain hnt_plain hc_ne hgrid hntp hinv st
    obtain ⟨hinvf, hlen⟩ := ih hinv'
    exact ⟨hinvf, by simp only [List.length_cons]; omega⟩

/-- **Exact step count on `barrierLaunch`:** Under only the minimal grid and `ntiles`/`c`
non-aliasing premises (strictly fewer than `consumer_barrier_launch`, zero trust assumptions),
let `nbn := (N + BN - 1) / BN` and `gridSize := nbm * nbn`. Then:
1. Every run prefix satisfies `cs.length ≤ gridSize + 4 * (min ntp nbm * nbn)` (and `≤ 5 * gridSize`).
2. Every **completed** run satisfies the exact equality
   `cs.length = gridSize + 4 * (min ntp nbm * nbn)` (5 steps for each of the `min ntp nbm * nbn`
   active CTAs, plus 1 step for each of the `(nbm - min ntp nbm) * nbn` early-return CTAs). -/
theorem barrierLaunch_exact_steps
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (nbm ntp : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    (hN : 0 < N) (hBN : 0 < BN) (hG : 0 < G)
    (hc_plain : PlainRegion c) (hnt_plain : PlainRegion ntiles) (hc_ne : c ≠ ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    {cs : Schedule} {f : Config BarrierPC}
    (hrun : Run (barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w)
      ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w).initial σ₀)
      cs f) :
    let nbn := (N + BN - 1) / BN
    cs.length ≤ nbm * nbn + 4 * (min ntp nbm * nbn) ∧
    (Complete f → cs.length = nbm * nbn + 4 * (min ntp nbm * nbn)) := by
  intro nbn
  have hinv0 : ExactStepInv a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank nbm symm reach w σ₀
      ((barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
        sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w).initial σ₀) :=
    ⟨soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK M N K
      sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w σ₀ (Run.nil _),
     rfl, fun p _ _ => sameLocal_refl _ _⟩
  obtain ⟨-, hsum⟩ := exactStepInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G
    TOPK M N K sam sak sbe sbk sbn scm scn rank nbm ntp symm reach w σ₀
    hN hBN hG hc_plain hnt_plain hc_ne hgrid hntp hinv0 hrun
  rw [exactBudget_initial_eq a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank nbm ntp symm reach w σ₀ hN hBN hG] at hsum
  change cs.length + exactBudget nbm nbn G ntp rank f =
    nbm * nbn + 4 * (min ntp nbm * nbn) at hsum
  refine ⟨by omega, fun hdone => ?_⟩
  have hzero : exactBudget nbm nbn G ntp rank f = 0 := by
    unfold exactBudget
    apply Finset.sum_eq_zero
    intro p _
    rw [hdone.1 (gridAgent rank p)]
    rfl
  omega

#axiomsClean barrierLaunch_exact_steps

/--
info: Trust assumptions used by barrierLaunch_exact_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions barrierLaunch_exact_steps

/-- **Exact step count on `rawFrontendLaunch`:** Transferred directly from
`barrierLaunch_exact_steps` through the exact 1-to-1 lockstep bisimulation
`rawFrontendLaunch_bisim`. Under the same minimal premises (zero trust assumptions), every run
prefix takes at most `nbm * nbn + 4 * (min ntp nbm * nbn)` steps and every completed run takes
exact length `nbm * nbn + 4 * (min ntp nbm * nbn)`. -/
theorem rawFrontendLaunch_exact_steps
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn : Nat) (rank : Rank) (nbm ntp : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) (σ₀ : DistState)
    (hN : 0 < N) (hBN : 0 < BN) (hG : 0 < G)
    (hc_plain : PlainRegion c) (hnt_plain : PlainRegion ntiles) (hc_ne : c ≠ ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    {cs : Schedule} {f : Config Cursor}
    (hrun : Run (rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
      M N K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w)
      ((rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
        M N K sam sak sbe sbk sbn scm scn rank (nbm * ((N + BN - 1) / BN)) symm reach w).initial σ₀)
      cs f) :
    let nbn := (N + BN - 1) / BN
    cs.length ≤ nbm * nbn + 4 * (min ntp nbm * nbn) ∧
    (Complete f → cs.length = nbm * nbn + 4 * (min ntp nbm * nbn)) := by
  set nbn := (N + BN - 1) / BN
  obtain ⟨s, hs, rfl⟩ := rawFrontendLaunch_run_backward a b c bar sorted experts tiled segS segE
    ntiles BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w σ₀ hrun
  obtain ⟨hle, heq⟩ := barrierLaunch_exact_steps a b c bar sorted experts tiled segS segE ntiles
    BM BN BK G TOPK M N K sam sak sbe sbk sbn scm scn rank nbm ntp symm reach w σ₀
    hN hBN hG hc_plain hnt_plain hc_ne hgrid hntp hs
  have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN BK G TOPK
    M N K sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w σ₀ hs
  exact ⟨hle, fun hdone =>
    heq ((rawFrontendLaunch_complete_iff a b c bar sorted experts tiled segS segE ntiles BM BN BK
      G TOPK M N K sam sak sbe sbk sbn scm scn rank (nbm * nbn) s hinv.2.2.1).mp hdone)⟩

#axiomsClean rawFrontendLaunch_exact_steps

/--
info: Trust assumptions used by rawFrontendLaunch_exact_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions rawFrontendLaunch_exact_steps

/-! ## Existence of a completed run attaining the exact bound (zero A20 / zero `Gathered`) -/

/-- Under `HostLaunch`, `LaunchBuffers`, `hgrid`, `hntp`, and `RoutingTables` (strictly fewer
premises than `consumer_barrier_launch`: no `Gathered` and no A20 trust assumption),
`barrierLaunch` admits a completed run of exact length `gridSize + 4 * (ntp * nbn)`. -/
theorem barrierLaunch_exists_complete_exact
    (σ₀ : DistState) (rank : Rank) (g : Shape)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm ntp : Nat) (expertOf : Nat → Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (host : HostLaunch g BN G N scm scn) (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ₀.view (gridAgent rank 0)) tiled)
      (tbl (σ₀.view (gridAgent rank 0)) sorted) (tbl (σ₀.view (gridAgent rank 0)) experts) expertOf) :
    let nbn := (N + BN - 1) / BN
    let lB := barrierLaunch a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk
      g.M N g.K sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w
    ∃ cs f, Run lB (lB.initial σ₀) cs f ∧ Complete f ∧
      cs.length = nbm * nbn + 4 * (ntp * nbn) := by
  intro nbn lB
  set gridSize := nbm * nbn
  set v₀ := σ₀.view (gridAgent rank 0)
  have hplain := bufs.plain
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hplain
  obtain ⟨pa, pb, pc_plain, ps, pe, pt, pn_plain⟩ := hplain
  have hout := bufs.out_ne
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hout
  obtain ⟨ca, cb, cs_ne, ce, ct, cn⟩ := hout
  have hInPlain : ∀ q, Inputs a b sorted experts tiled ntiles q → PlainRegion q := by
    rintro q (rfl | rfl | rfl | rfl | rfl | rfl) <;> assumption
  have hInNe : ∀ q, Inputs a b sorted experts tiled ntiles q → q ≠ c := by
    rintro q (rfl | rfl | rfl | rfl | rfl | rfl) <;> exact Ne.symm (by assumption)
  let R : Set Addr := {y | y.space = .global rank ∧ Inputs a b sorted experts tiled ntiles y.region}
  have hAccR : ∀ p, ∀ y ∈ R, AccessibleAt symm (gridAgent rank p) y := by
    rintro p ⟨sp, rg, o⟩ ⟨hsp, _⟩; simp only at hsp; subst hsp; exact ⟨trivial, Or.inl rfl⟩
  have hAccC : ∀ p o, AccessibleAt symm (gridAgent rank p) ⟨.global rank, c, o⟩ :=
    fun _ _ => ⟨trivial, Or.inl rfl⟩
  let SerialInv (k : Nat) (s : Config BarrierPC) : Prop :=
    s.pending = [] ∧
    (∀ ag, (∀ p < gridSize, ag ≠ gridAgent rank p) → s.pc ag = none) ∧
    (∀ p < gridSize, s.pc (gridAgent rank p) = if p < k then none else some (.ready .start)) ∧
    (∀ p < gridSize, k ≤ p → DistState.SameLocal (gridAgent rank p) σ₀ s.mem) ∧
    (∀ p < gridSize, k ≤ p →
      Counter.value lB.initialCount s.trace (.phase (gridCta rank p) 0) = 0) ∧
    DistState.AgreesOn R σ₀ s.mem ∧
    (∀ ev ∈ s.trace, ∀ tr, ev.2 ≠ .initiate tr)
  have hmemIn : ∀ (σ : DistState) p, DistState.AgreesOn R σ₀ σ →
      ∀ q, Inputs a b sorted experts tiled ntiles q → (σ.view (gridAgent rank p)).mem q = v₀.mem q := by
    intro σ p hag q hq
    funext o
    rw [view_mem_plain σ rank p (hInPlain q hq), view_mem_plain σ₀ rank 0 (hInPlain q hq)]
    exact (hag _ ⟨rfl, hq⟩).symm
  have hSerialStep : ∀ k < gridSize, ∀ s, SerialInv k s →
      ∃ ds s', Run lB s ds s' ∧ SerialInv (k + 1) s' := by
    intro k hk s ⟨hpend, hidle, hpc, hloc, hctr, hag, hnoinit⟩
    have hprog : lB.program (gridAgent rank k) = barrierCtaProgram a b c bar sorted experts tiled
        segS segE ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank k symm :=
      barrierLaunch_program_active a b c bar sorted experts tiled segS segE ntiles
        BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank gridSize symm reach w hk
    have hpc_k : s.pc (gridAgent rank k) = some (.ready .start) := by
      rw [hpc k hk, if_neg (Nat.lt_irrefl k)]
    have hloc_k : DistState.SameLocal (gridAgent rank k) σ₀ s.mem := hloc k hk le_rfl
    have hctr_k : Counter.value lB.initialCount s.trace (.phase (gridCta rank k) 0) = 0 :=
      hctr k hk le_rfl
    have hnp_s : (s.mem.view (gridAgent rank k)).numPids 0 = gridSize := by
      rw [← hgrid k hk]; exact (congrArg (fun st => st.numPids 0) hloc_k).symm
    have hm_s := hmemIn s.mem k hag
    have hN_s : tbl (s.mem.view (gridAgent rank k)) ntiles 0 = ntp := by
      rw [tbl_region (hm_s _ (by simp [Inputs])), hntp]
    obtain ⟨s0, htop, hmem0, -, hpm0, hpn0, hcond0⟩ :=
      top_run (s.mem.view (gridAgent rank k)) ntiles BN G N nbm k
        host.posN host.posBN host.posG rfl hnp_s hk
    have hcond0' : s0.regs .bool [] topCond =
        some (Tile.scalar (decide ((swizzle nbm nbn G k).1 < ntp))) := by
      rw [hcond0, hN_s]; congr 1; congr 1
      exact decide_eq_decide.mpr Int.ofNat_lt
    have hT_reads : (Segment.ofStmts (gridAgent rank k) (topStmts ntiles BN G N)).reads s.mem ⊆ R := by
      rintro y ⟨q, hq, rfl⟩
      have hq' := (top_foot ntiles BN G N (s.mem.view (gridAgent rank k))).1 hq
      simp only [Set.mem_setOf_eq] at hq'
      have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by simp [Inputs, hq']
      exact ⟨by rw [address_plain_gridAgent rank k (hInPlain _ hqIn)],
        by rw [address_plain_gridAgent rank k (hInPlain _ hqIn)]; exact hqIn⟩
    by_cases hact : (swizzle nbm nbn G k).1 < ntp
    · -- Active CTA: 5 steps (`.start` → fire arrive → `.barrierWait` → fire wait → `.post`)
      have hcond_t : s0.regs .bool [] topCond = some (Tile.scalar Bool.true) := by
        rw [hcond0']; simp [hact]
      have htile_s : 0 ≤ tbl s0 tiled (swizzle nbm nbn G k).1 := by
        rw [tbl_congr hmem0, tbl_region (hm_s _ (by simp [Inputs]))]
        exact hroute.tiled_nonneg _ hact
      obtain ⟨s1, hpre, hmem1, -, hfr1, hbe1, hok1, hbn1, htok1, htm1, aP, haPr1, haReg, haP1⟩ :=
        pre_run s0 a sorted experts tiled BM BN g.bk g.topk g.M N sam sak
          (swizzle nbm nbn G k).1 (swizzle nbm nbn G k).2 hpm0 hpn0 htile_s g.posTopk host.posN
      obtain ⟨hR1, hRd1, hW1, hNx1⟩ := barrierCta_start_true a b c bar sorted experts tiled segS segE
        ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank k symm htop hcond_t hpre
      -- Step 1: `.start` segment
      let mem1 := s.mem.setView (gridAgent rank k) s1
      have hrun_tp : (Segment.ofStmts (gridAgent rank k)
          (topStmts ntiles BN G N ++
            preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).run s.mem =
          some mem1 := by
        rw [Segment.ofStmts_run_view, stepStmts.append_some htop, hpre]; rfl
      have hTP_reads : (Segment.ofStmts (gridAgent rank k)
          (topStmts ntiles BN G N ++
            preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)).reads s.mem ⊆ R := by
        rintro y ⟨q, hq, rfl⟩
        rw [stmtsFoot_append _ _ htop] at hq
        rcases hq with hq | hq
        · exact hT_reads ⟨q, hq, rfl⟩
        · have hq' := (pre_foot a sorted experts tiled BM BN g.bk g.topk g.M N sam sak s0).1 hq
          simp only [Set.mem_setOf_eq] at hq'
          have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by
            rcases hq' with h | h | h <;> simp [Inputs, h]
          exact ⟨by rw [address_plain_gridAgent rank k (hInPlain _ hqIn)],
            by rw [address_plain_gridAgent rank k (hInPlain _ hqIn)]; exact hqIn⟩
      have hTP_writes := ofStmts_top_pre_writes_empty (gridAgent rank k) a sorted experts tiled
        ntiles BM BN g.bk G g.topk g.M N sam sak s.mem
      have hacc1 : ∀ y ∈ ((lB.program (gridAgent rank k)).segment .start).reads s.mem ∪
          ((lB.program (gridAgent rank k)).segment .start).writes s.mem,
          AccessibleAt lB.symm (gridAgent rank k) y ∧ ¬ InFlight s.trace y := by
        rintro y (hy | hy)
        · rw [hprog, hRd1] at hy
          exact ⟨hAccR k y (hTP_reads hy), inFlight_false_of_no_initiate hnoinit y⟩
        · rw [hprog, hW1, hTP_writes] at hy; cases hy
      let cfg1 : Config BarrierPC := { s with
        mem := mem1
        history := s.history ++ [.segment (gridAgent rank k)
          (((lB.program (gridAgent rank k)).segment .start).reads s.mem)
          (((lB.program (gridAgent rank k)).segment .start).writes s.mem)]
        pc := Function.update s.pc (gridAgent rank k)
          (((lB.program (gridAgent rank k)).next .start s.mem).cursor) }
      have hst1 : step lB s (.agent (gridAgent rank k)) cfg1 :=
        step.segment (l := lB) (s := s) hpc_k rfl
          (by rw [hprog]; rfl) hacc1 (by rw [hprog, hR1]; exact hrun_tp)
      have hpc1_k : cfg1.pc (gridAgent rank k) =
          some (.waiting (arriveEmission rank k) [] (fun _ => .barrierWait)) := by
        dsimp only [cfg1]; rw [Function.update_self, hprog, hNx1]; rfl
      have htr1 : cfg1.trace = s.trace := by
        simp [cfg1, Machine.trace, List.filterMap_append, Occurrence.event?]
      have hfs1 := Segment.ofStmts_footprintSound (gridCta rank k)
        (topStmts ntiles BN G N ++ preStmts a sorted experts tiled BM BN g.bk g.topk g.M N sam sak)
      have hmem1_eq : ∀ y, mem1.cell y = s.mem.cell y := fun y =>
        hfs1.frame s.mem mem1 hrun_tp y (by
          change y ∉ (Segment.ofStmts (gridAgent rank k) _).writes s.mem
          rw [hTP_writes]; simp)
      -- Step 2: fire `arriveEmission rank k`
      have hfire2 : Fire lB cfg1.toMachine (arriveEmission rank k) cfg1.mem cfg1.pending none := by
        have hread : cfg1.toMachine.count? lB.initialCount (.phase (gridCta rank k) 0) = some 0 := by
          simp [Machine.count?, htr1, hctr_k]
        exact Fire.bump (gridAgent rank k)
          ⟨.phase (gridCta rank k) 0, .add, 1, .atomic .cta .release⟩ 0 (fun _ => hread)
      have hfg2 : FireGroup lB (gridAgent rank k) cfg1.toMachine [arriveEmission rank k]
          ⟨cfg1.mem, cfg1.history ++ [.issued (gridAgent rank k) (arriveEmission rank k)], cfg1.pending⟩
          [none] := by
        refine FireGroup.cons ?_ ?_ ?_ hfire2 (FireGroup.nil _)
        · intro _ _ _ h; cases h
        · intro _ _ _ h; cases h
        · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
            simp only [cfg1, hpend, List.not_mem_nil] at hold
      let cfg2 : Config BarrierPC :=
        { toMachine := ⟨cfg1.mem, cfg1.history ++ [.issued (gridAgent rank k) (arriveEmission rank k)], cfg1.pending⟩
          pc := Function.update cfg1.pc (gridAgent rank k) (some (.ready .barrierWait)) }
      have hst2 : step lB cfg1 (.agent (gridAgent rank k)) cfg2 :=
        step.fire (l := lB) (s := cfg1) hpc1_k
          (fun y hy => by simp at hy; subst hy; rfl) hfg2
      have hpc2_k : cfg2.pc (gridAgent rank k) = some (.ready .barrierWait) := by
        dsimp only [cfg2]; rw [Function.update_self]
      have htr2 : cfg2.trace = s.trace ++
          [(gridAgent rank k, .bump ⟨.phase (gridCta rank k) 0, .add, 1, .atomic .cta .release⟩)] := by
        have : cfg2.trace = cfg1.trace ++
            [(gridAgent rank k, .bump ⟨.phase (gridCta rank k) 0, .add, 1, .atomic .cta .release⟩)] := by
          simp [cfg2, Machine.trace, List.filterMap_append, Occurrence.event?, arriveEmission,
            ctaBarrierArriveEvent, SiteEvent.emission]
        rw [this, htr1]
      have hnoinit2 : ∀ ev ∈ cfg2.trace, ∀ tr, ev.2 ≠ .initiate tr := by
        intro ev hev tr
        rw [htr2, List.mem_append, List.mem_singleton] at hev
        rcases hev with hev | rfl
        · exact hnoinit ev hev tr
        · intro h; cases h
      -- Step 3: `.barrierWait` noop segment
      obtain ⟨hR3, hRd3, hW3, hNx3⟩ := barrierCta_barrierWait a b c bar sorted experts tiled segS segE
        ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank k symm cfg2.mem
      let mem3 := cfg2.mem.setView (gridAgent rank k) (cfg2.mem.view (gridAgent rank k))
      have hrun_nil : (Segment.ofStmts (gridAgent rank k) []).run cfg2.mem = some mem3 := by
        rw [Segment.ofStmts_run_view, stepStmts.nil]; rfl
      have hfs3 := Segment.ofStmts_footprintSound (gridCta rank k) []
      have hmem3_eq : ∀ y, mem3.cell y = cfg2.mem.cell y := fun y =>
        hfs3.frame cfg2.mem mem3 hrun_nil y (by
          change y ∉ (Segment.ofStmts (gridAgent rank k) []).writes cfg2.mem
          rw [ofStmts_nil_writes_empty]; simp)
      have hacc3 : ∀ y ∈ ((lB.program (gridAgent rank k)).segment .barrierWait).reads cfg2.mem ∪
          ((lB.program (gridAgent rank k)).segment .barrierWait).writes cfg2.mem,
          AccessibleAt lB.symm (gridAgent rank k) y ∧ ¬ InFlight cfg2.trace y := by
        rintro y (hy | hy)
        · rw [hprog, hRd3, ofStmts_nil_reads_empty] at hy; cases hy
        · rw [hprog, hW3, ofStmts_nil_writes_empty] at hy; cases hy
      let cfg3 : Config BarrierPC := { cfg2 with
        mem := mem3
        history := cfg2.history ++ [.segment (gridAgent rank k)
          (((lB.program (gridAgent rank k)).segment .barrierWait).reads cfg2.mem)
          (((lB.program (gridAgent rank k)).segment .barrierWait).writes cfg2.mem)]
        pc := Function.update cfg2.pc (gridAgent rank k)
          (((lB.program (gridAgent rank k)).next .barrierWait cfg2.mem).cursor) }
      have hst3 : step lB cfg2 (.agent (gridAgent rank k)) cfg3 :=
        step.segment (l := lB) (s := cfg2) hpc2_k rfl
          (by rw [hprog]; rfl) hacc3 (by rw [hprog, hR3]; exact hrun_nil)
      have hpc3_k : cfg3.pc (gridAgent rank k) =
          some (.waiting (waitEmission rank k) [] (fun _ => .post)) := by
        dsimp only [cfg3]; rw [Function.update_self, hprog, hNx3]; rfl
      have htr3 : cfg3.trace = cfg2.trace := by
        simp [cfg3, Machine.trace, List.filterMap_append, Occurrence.event?]
      -- Step 4: fire `waitEmission rank k`
      have hctr3_k : Counter.value lB.initialCount cfg3.trace (.phase (gridCta rank k) 0) = 1 := by
        rw [htr3, htr2, counter_value_append_one]
        simp [Event.bump?, hctr_k, SignalOp.apply]
      have hfire4 : Fire lB cfg3.toMachine (waitEmission rank k) cfg3.mem cfg3.pending none := by
        have hread : cfg3.toMachine.count? lB.initialCount (.phase (gridCta rank k) 0) = some 1 := by
          simp [Machine.count?, hctr3_k]
        exact Fire.wait (gridAgent rank k) (.phase (gridCta rank k) 0) .ge 1
          (.atomic .cta .acquire) 1 hread (Nat.le_refl 1)
      have hfg4 : FireGroup lB (gridAgent rank k) cfg3.toMachine [waitEmission rank k]
          ⟨cfg3.mem, cfg3.history ++ [.issued (gridAgent rank k) (waitEmission rank k)], cfg3.pending⟩
          [none] := by
        refine FireGroup.cons ?_ ?_ ?_ hfire4 (FireGroup.nil _)
        · intro _ _ _ h; cases h
        · intro _ _ _ h; cases h
        · rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
            simp only [cfg3, cfg2, cfg1, hpend, List.not_mem_nil] at hold
      let cfg4 : Config BarrierPC :=
        { toMachine := ⟨cfg3.mem, cfg3.history ++ [.issued (gridAgent rank k) (waitEmission rank k)], cfg3.pending⟩
          pc := Function.update cfg3.pc (gridAgent rank k) (some (.ready .post)) }
      have hst4 : step lB cfg3 (.agent (gridAgent rank k)) cfg4 :=
        step.fire (l := lB) (s := cfg3) hpc3_k
          (fun y hy => by simp at hy; subst hy; rfl) hfg4
      have hpc4_k : cfg4.pc (gridAgent rank k) = some (.ready .post) := by
        dsimp only [cfg4]; rw [Function.update_self]
      have htr4 : cfg4.trace = cfg2.trace ++
          [(gridAgent rank k, .wait (.phase (gridCta rank k) 0) .ge 1 (.atomic .cta .acquire))] := by
        have : cfg4.trace = cfg3.trace ++
            [(gridAgent rank k, .wait (.phase (gridCta rank k) 0) .ge 1 (.atomic .cta .acquire))] := by
          simp [cfg4, Machine.trace, List.filterMap_append, Occurrence.event?, waitEmission,
            ctaBarrierWaitEvent, SiteEvent.emission]
        rw [this, htr3]
      have hnoinit4 : ∀ ev ∈ cfg4.trace, ∀ tr, ev.2 ≠ .initiate tr := by
        intro ev hev tr
        rw [htr4, List.mem_append, List.mem_singleton] at hev
        rcases hev with hev | rfl
        · exact hnoinit2 ev hev tr
        · intro h; cases h
      have hcfg4_mem : cfg4.mem = mem3 := rfl
      have hview4 : cfg4.mem.view (gridAgent rank k) = s1 := by
        have hv3 : mem3.view (gridAgent rank k) = cfg2.mem.view (gridAgent rank k) :=
          DistState.view_setView_after_stepStmts (c := gridCta rank k) rfl cfg2.mem _ stepStmts.nil
        have hv1 : cfg2.mem.view (gridAgent rank k) = s1 :=
          DistState.view_setView_after_stepStmts (c := gridCta rank k) rfl s.mem _
            (by rw [stepStmts.append_some htop, hpre])
        rw [hcfg4_mem, hv3, hv1]
      -- Step 5: `.post` segment using `post_run` (no `Gathered`, no A20!)
      have hbe : s1.regs .int [] "offs_be" =
          some (Tile.scalar (((tbl s0 experts (swizzle nbm nbn G k).1).toNat : Nat) : Int)) := by
        rw [hbe1, Int.toNat_of_nonneg (by
          rw [tbl_congr hmem0, tbl_region (hm_s _ (by simp [Inputs]))]
          exact hroute.expert_nonneg _ hact)]
      obtain ⟨s2, hpost_s1, -, -, hpR, hpW⟩ :=
        post_run s1 a b c BM BN g.bk g.K N sam sak sbe sbk sbn scm scn
          (tbl s0 experts (swizzle nbm nbn G k).1).toNat (swizzle nbm nbn G k).2
          (fun i => ((tokTile s0 sorted tiled BM (swizzle nbm nbn G k).1).data (i, PUnit.unit)).toNat / g.topk)
          (fun j => ((swizzle nbm nbn G k).2 * BN + j.val) % N)
          (maskTile g.M (tokTile s0 sorted tiled BM (swizzle nbm nbn G k).1))
          (tokTile s0 sorted tiled BM (swizzle nbm nbn G k).1)
          aP hbe hok1 hbn1 haPr1
          (fun i idx hi => haP1 i idx ((maskTile_true _ i).mp hi).1)
          htm1 htok1 ((hfr1 _ _ _ (by simp [preRegs])).trans hpn0) host.sizeBound g.posBk
      have hpost_cfg4 : stepStmts (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)
          (cfg4.mem.view (gridAgent rank k)) = some s2 := by
        rw [hview4]; exact hpost_s1
      obtain ⟨hR5, hRd5, hW5, hNx5⟩ := barrierCta_post_some a b c bar sorted experts tiled segS segE
        ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank k symm hpost_cfg4
      let mem5 := cfg4.mem.setView (gridAgent rank k) s2
      have hrun_post : (Segment.ofStmts (gridAgent rank k)
          (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).run cfg4.mem = some mem5 := by
        rw [Segment.ofStmts_run_view, hpost_cfg4]; rfl
      have hacc5 : ∀ y ∈ ((lB.program (gridAgent rank k)).segment .post).reads cfg4.mem ∪
          ((lB.program (gridAgent rank k)).segment .post).writes cfg4.mem,
          AccessibleAt lB.symm (gridAgent rank k) y ∧ ¬ InFlight cfg4.trace y := by
        rintro y (hy | hy)
        · rw [hprog, hRd5] at hy
          obtain ⟨q, hq, rfl⟩ := hy
          rw [hview4] at hq
          have hqIn : Inputs a b sorted experts tiled ntiles q.1 := by
            rcases hpR q hq with h | ⟨_, h⟩
            · simp [Inputs, h]
            · simp [Inputs, h, haReg]
          exact ⟨hAccR k _ ⟨by rw [address_plain_gridAgent rank k (hInPlain _ hqIn)],
            by rw [address_plain_gridAgent rank k (hInPlain _ hqIn)]; exact hqIn⟩,
            inFlight_false_of_no_initiate hnoinit4 _⟩
        · rw [hprog, hW5] at hy
          obtain ⟨q, hq, rfl⟩ := hy
          have hqc : q.1 = c :=
            postStmts_writes_only_c b c BM BN g.bk N g.K sak sbe sbk sbn scm scn _ hq
          refine ⟨?_, inFlight_false_of_no_initiate hnoinit4 _⟩
          rw [address_plain_gridAgent rank k (by rw [hqc]; exact pc_plain)]
          exact hqc ▸ hAccC k q.2
      let cfg5 : Config BarrierPC := { cfg4 with
        mem := mem5
        history := cfg4.history ++ [.segment (gridAgent rank k)
          (((lB.program (gridAgent rank k)).segment .post).reads cfg4.mem)
          (((lB.program (gridAgent rank k)).segment .post).writes cfg4.mem)]
        pc := Function.update cfg4.pc (gridAgent rank k)
          (((lB.program (gridAgent rank k)).next .post cfg4.mem).cursor) }
      have hst5 : step lB cfg4 (.agent (gridAgent rank k)) cfg5 :=
        step.segment (l := lB) (s := cfg4) hpc4_k rfl
          (by rw [hprog]; rfl) hacc5 (by rw [hprog, hR5]; exact hrun_post)
      have hfs5 := Segment.ofStmts_footprintSound (gridCta rank k)
        (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)
      have htr5 : cfg5.trace = cfg4.trace := by
        simp [cfg5, Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨[_, _, _, _, _], cfg5,
        .cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.cons hst5 (.nil _))))),
        hpend, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro ag hag
        have hne : ag ≠ gridAgent rank k := hag k hk
        simp only [cfg5, cfg4, cfg3, cfg2, cfg1, Function.update_of_ne hne]
        exact hidle ag hag
      · intro p hp
        by_cases hpk : p = k
        · subst hpk
          simp [cfg5, hprog, hNx5, Next.cursor]
        · have hne : gridAgent rank p ≠ gridAgent rank k :=
            fun h => hpk ((gridAgent_eq_iff ..).mp h).2
          simp only [cfg5, cfg4, cfg3, cfg2, cfg1, Function.update_of_ne hne]
          rw [hpc p hp]
          by_cases hlt : p < k
          · rw [if_pos hlt, if_pos (Nat.lt_succ_of_lt hlt)]
          · rw [if_neg hlt, if_neg (by omega)]
      · intro p hp hkp
        have hne : k ≠ p := by omega
        obtain ⟨h1, h2⟩ := gridAgent_not_within_ne hne
        have hl1 := (hfs1.confined s.mem mem1 hrun_tp).2 (gridAgent rank p) h1 h2
        have hl3 := (hfs3.confined cfg2.mem mem3 hrun_nil).2 (gridAgent rank p) h1 h2
        have hl5 := (hfs5.confined cfg4.mem mem5 hrun_post).2 (gridAgent rank p) h1 h2
        exact sameLocal_trans (hloc p hp (by omega))
          (sameLocal_trans hl1 (sameLocal_trans hl3 hl5))
      · intro p hp hkp
        have hne_pk : p ≠ k := by omega
        have hne_cta : gridCta rank k ≠ gridCta rank p := fun h => by
          have := (gridAgent_eq_iff rank rank k p).mp (congrArg Agent.cta h)
          exact hne_pk this.2.symm
        rw [htr5, htr4, counter_value_append_one]
        simp only [Event.bump?]
        rw [htr2, counter_value_append_one]
        simp only [Event.bump?, hne_cta, Counter.phase.injEq, false_and, ↓reduceIte]
        exact hctr p hp (by omega)
      · intro y hy
        have hnotw : y ∉ (Segment.ofStmts (gridAgent rank k)
            (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).writes cfg4.mem := by
          rintro ⟨q, hq, rfl⟩
          have hqc : q.1 = c :=
            postStmts_writes_only_c b c BM BN g.bk N g.K sak sbe sbk sbn scm scn _ hq
          rw [address_plain_gridAgent rank k (by rw [hqc]; exact pc_plain)] at hy
          exact hInNe q.1 hy.2 hqc
        have h5 := hfs5.frame cfg4.mem mem5 hrun_post y hnotw
        have h3 := hmem3_eq y
        exact (hag y hy).trans ((hmem1_eq y).symm.trans (h3.symm.trans h5.symm))
      · rw [htr5]; exact hnoinit4
    · -- Early-return CTA: 1 step (`.start` → `none`)
      have hcond_f : s0.regs .bool [] topCond = some (Tile.scalar Bool.false) := by
        rw [hcond0']; simp [hact]
      obtain ⟨hR1, hRd1, hW1, hNx1⟩ := barrierCta_start_false a b c bar sorted experts tiled segS segE
        ntiles BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank k symm htop hcond_f
      let mem1 := s.mem.setView (gridAgent rank k) s0
      have hrun_t : (Segment.ofStmts (gridAgent rank k) (topStmts ntiles BN G N)).run s.mem =
          some mem1 := by
        rw [Segment.ofStmts_run_view, htop]; rfl
      have hT_writes := ofStmts_top_writes_empty (gridAgent rank k) ntiles BN G N s.mem
      have hacc1 : ∀ y ∈ ((lB.program (gridAgent rank k)).segment .start).reads s.mem ∪
          ((lB.program (gridAgent rank k)).segment .start).writes s.mem,
          AccessibleAt lB.symm (gridAgent rank k) y ∧ ¬ InFlight s.trace y := by
        rintro y (hy | hy)
        · rw [hprog, hRd1] at hy
          exact ⟨hAccR k y (hT_reads hy), inFlight_false_of_no_initiate hnoinit y⟩
        · rw [hprog, hW1, hT_writes] at hy; cases hy
      let cfg1 : Config BarrierPC := { s with
        mem := mem1
        history := s.history ++ [.segment (gridAgent rank k)
          (((lB.program (gridAgent rank k)).segment .start).reads s.mem)
          (((lB.program (gridAgent rank k)).segment .start).writes s.mem)]
        pc := Function.update s.pc (gridAgent rank k)
          (((lB.program (gridAgent rank k)).next .start s.mem).cursor) }
      have hst1 : step lB s (.agent (gridAgent rank k)) cfg1 :=
        step.segment (l := lB) (s := s) hpc_k rfl
          (by rw [hprog]; rfl) hacc1 (by rw [hprog, hR1]; exact hrun_t)
      have hfs1 := Segment.ofStmts_footprintSound (gridCta rank k) (topStmts ntiles BN G N)
      have htr1 : cfg1.trace = s.trace := by
        simp [cfg1, Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨[_], cfg1, .cons hst1 (.nil _), hpend, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro ag hag
        have hne : ag ≠ gridAgent rank k := hag k hk
        simp only [cfg1, Function.update_of_ne hne]
        exact hidle ag hag
      · intro p hp
        by_cases hpk : p = k
        · subst hpk; simp [cfg1, hprog, hNx1, Next.cursor]
        · have hne : gridAgent rank p ≠ gridAgent rank k :=
            fun h => hpk ((gridAgent_eq_iff ..).mp h).2
          simp only [cfg1, Function.update_of_ne hne]
          rw [hpc p hp]
          by_cases hlt : p < k
          · rw [if_pos hlt, if_pos (Nat.lt_succ_of_lt hlt)]
          · rw [if_neg hlt, if_neg (by omega)]
      · intro p hp hkp
        have hne : k ≠ p := by omega
        obtain ⟨h1, h2⟩ := gridAgent_not_within_ne hne
        exact sameLocal_trans (hloc p hp (by omega))
          ((hfs1.confined s.mem mem1 hrun_t).2 (gridAgent rank p) h1 h2)
      · intro p hp hkp
        rw [htr1]; exact hctr p hp (by omega)
      · intro y hy
        have hf := hfs1.frame s.mem mem1 hrun_t y (by
          change y ∉ (Segment.ofStmts (gridAgent rank k) _).writes s.mem
          rw [hT_writes]; simp)
        exact (hag y hy).trans hf.symm
      · rw [htr1]; exact hnoinit
  -- Build a run from `k = 0` to `k = gridSize`
  have hInitSerial : SerialInv 0 (lB.initial σ₀) := by
    refine ⟨rfl, ?_, ?_, fun _ _ _ => sameLocal_refl _ _, fun _ _ _ => rfl, fun _ _ => rfl,
      by simp [Launch.initial, Machine.trace]⟩
    · intro ag hag
      cases ag with
      | rank _ | group _ _ | thread _ _ _ => rfl
      | cta cta =>
        rcases cta with ⟨r', pids⟩
        cases pids with
        | nil => rfl
        | cons p rest =>
          cases rest with
          | cons _ _ => rfl
          | nil =>
            by_cases h : r' = rank ∧ p < gridSize
            · obtain ⟨rfl, hp⟩ := h; exact absurd rfl (hag p hp)
            · simp [Launch.initial, lB, barrierLaunch, gridSize, h]
    · intro p hp
      simp [Launch.initial, lB, barrierLaunch, gridAgent, gridCta, gridSize, hp]
  have hReach : ∀ k ≤ gridSize, ∃ cs s, Run lB (lB.initial σ₀) cs s ∧ SerialInv k s := by
    intro k
    induction k with
    | zero => intro _; exact ⟨[], lB.initial σ₀, .nil _, hInitSerial⟩
    | succ k ih =>
      intro hk
      obtain ⟨cs1, s1, hr1, hinv1⟩ := ih (Nat.le_of_succ_le hk)
      obtain ⟨cs2, s2, hr2, hinv2⟩ := hSerialStep k hk s1 hinv1
      exact ⟨cs1 ++ cs2, s2, run_append hr1 hr2, hinv2⟩
  obtain ⟨cs, f, hrun, hpend, hidle, hpc, -, -, -, -⟩ := hReach gridSize le_rfl
  have hdone : Complete f := by
    refine ⟨fun ag => ?_, fun o ho => by rw [hpend] at ho; cases ho⟩
    by_cases hact : ∃ p < gridSize, ag = gridAgent rank p
    · obtain ⟨p, hp, rfl⟩ := hact
      rw [hpc p hp, if_pos hp]
    · push Not at hact; exact hidle ag hact
  have hlen := (barrierLaunch_exact_steps a b c bar sorted experts tiled segS segE ntiles
    BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank nbm ntp symm reach w σ₀
    host.posN host.posBN host.posG pc_plain pn_plain cn hgrid hntp hrun).2 hdone
  rw [Nat.min_eq_left hroute.pad_le] at hlen
  exact ⟨cs, f, hrun, hdone, hlen⟩

#axiomsClean barrierLaunch_exists_complete_exact

/--
info: Trust assumptions used by barrierLaunch_exists_complete_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions barrierLaunch_exists_complete_exact

/-- Under `HostLaunch`, `LaunchBuffers`, `hgrid`, `hntp`, and `RoutingTables` (zero `Gathered`,
zero A20), `rawFrontendLaunch : Launch Cursor` admits a completed run of exact length
`gridSize + 4 * (ntp * nbn)`, transferred directly via `rawFrontendLaunch_bisim`. -/
theorem rawFrontendLaunch_exists_complete_exact
    (σ₀ : DistState) (rank : Rank) (g : Shape)
    (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN G N sam sak sbe sbk sbn scm scn nbm ntp : Nat) (expertOf : Nat → Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (host : HostLaunch g BN G N scm scn) (bufs : LaunchBuffers a b c sorted experts tiled ntiles)
    (hgrid : ∀ p < nbm * ((N + BN - 1) / BN),
      (σ₀.view (gridAgent rank p)).numPids 0 = nbm * ((N + BN - 1) / BN))
    (hntp : tbl (σ₀.view (gridAgent rank 0)) ntiles 0 = ntp)
    (hroute : RoutingTables g.M BM ntp nbm (tbl (σ₀.view (gridAgent rank 0)) tiled)
      (tbl (σ₀.view (gridAgent rank 0)) sorted) (tbl (σ₀.view (gridAgent rank 0)) experts) expertOf) :
    let nbn := (N + BN - 1) / BN
    let lR := rawFrontendLaunch a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G g.topk
      g.M N g.K sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w
    ∃ cs f, Run lR (lR.initial σ₀) cs f ∧ Complete f ∧
      cs.length = nbm * nbn + 4 * (ntp * nbn) := by
  intro nbn lR
  obtain ⟨cs, fB, hrunB, hdoneB, hlen⟩ := barrierLaunch_exists_complete_exact σ₀ rank g a b c bar
    sorted experts tiled segS segE ntiles BM BN G N sam sak sbe sbk sbn scm scn nbm ntp expertOf
    symm reach w host bufs hgrid hntp hroute
  have hrunR := rawFrontendLaunch_run_forward a b c bar sorted experts tiled segS segE ntiles
    BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w σ₀ hrunB
  have hinv := soundTraceInv_run a b c bar sorted experts tiled segS segE ntiles BM BN g.bk G
    g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank (nbm * nbn) symm reach w σ₀ hrunB
  have hdoneR := (rawFrontendLaunch_complete_iff a b c bar sorted experts tiled segS segE ntiles
    BM BN g.bk G g.topk g.M N g.K sam sak sbe sbk sbn scm scn rank (nbm * nbn) fB hinv.2.2.1).mpr
    hdoneB
  exact ⟨cs, _, hrunR, hdoneR, hlen⟩

#axiomsClean rawFrontendLaunch_exists_complete_exact

/--
info: Trust assumptions used by rawFrontendLaunch_exists_complete_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions rawFrontendLaunch_exists_complete_exact

/-! ## Concrete sharpness and formal `bound - 1` refutation on `valState` (`gridSize = 2`) -/

private theorem valState_step_premises :
    HostLaunch fixture 1 1 1 1 1 ∧
    LaunchBuffers ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ sortedR expertsR tiledR ntilesR ∧
    (∀ p < 2 * ((1 + 1 - 1) / 1),
      ((DistState.single valState).view (gridAgent 0 p)).numPids 0 = 2 * ((1 + 1 - 1) / 1)) ∧
    tbl ((DistState.single valState).view (gridAgent 0 0)) ntilesR 0 = 2 ∧
    RoutingTables fixture.M 1 2 2
      (tbl ((DistState.single valState).view (gridAgent 0 0)) tiledR)
      (tbl ((DistState.single valState).view (gridAgent 0 0)) sortedR)
      (tbl ((DistState.single valState).view (gridAgent 0 0)) expertsR) (fun _ => 0) := by
  have hv : ∀ p, ((DistState.single valState).view (gridAgent 0 p)).mem = valState.mem :=
    view_single_mem valState
  have htbl : tbl ((DistState.single valState).view (gridAgent 0 0)) = tbl valState :=
    tbl_congr (hv 0)
  have hs : tbl valState sortedR = tbl tileState sortedR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have ht : tbl valState tiledR = tbl tileState tiledR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  have he : tbl valState expertsR = tbl tileState expertsR := by
    rw [tbl_valState (by decide) (by decide)]; exact tbl_gridState_ne (by decide)
  refine ⟨⟨by decide, by decide, by decide, by decide, by decide, ⟨by decide, by decide⟩⟩,
    ⟨by
      intro r hr
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> (unfold PlainRegion; decide),
     by decide⟩,
    fun _ _ => rfl,
    by rw [htbl, tbl_valState (by decide) (by decide), tbl_gridState,
      if_pos (⟨rfl, rfl⟩ : ntilesR = ntilesR ∧ 0 = 0)],
    by rw [htbl, hs, ht, he]; exact tileState_routing⟩

/-- **Concrete sharpness and refutation on `barrierLaunch` (`valState`, `gridSize = 2`):**
At `gridSize = 2` (`nbm = 2`, `nbn = 1`, `ntp = 2`), every run takes at most `5 * 2 = 10` steps,
every completed run takes exact length `10`, a completed run of length `10` exists, and the
tightened bound `5 * 2 - 1 = 9` is formally refuted, with zero trust assumptions. -/
theorem barrierLaunch_step_bound_sharp
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let lB := barrierLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    (∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → cs.length ≤ 5 * 2) ∧
    (∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → Complete f → cs.length = 5 * 2) ∧
    (∃ cs f, Run lB (lB.initial (DistState.single valState)) cs f ∧ Complete f ∧ cs.length = 5 * 2) ∧
    ¬ (∀ cs f, Run lB (lB.initial (DistState.single valState)) cs f → cs.length ≤ 5 * 2 - 1) := by
  intro lB
  obtain ⟨hhost, hbufs, hgrid, hntp, hroute⟩ := valState_step_premises
  have hplain := hbufs.plain
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hplain
  obtain ⟨-, -, pc_plain, -, -, -, pn_plain⟩ := hplain
  have hout := hbufs.out_ne
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hout
  obtain ⟨-, -, -, -, -, cn⟩ := hout
  have hex := barrierLaunch_exists_complete_exact (DistState.single valState) 0 fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 2 (fun _ => 0) symm reach w hhost hbufs hgrid hntp hroute
  refine ⟨fun cs f hrun => barrierLaunch_run_length_le ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
      tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 0 (2 * ((1 + 1 - 1) / 1)) symm reach w (DistState.single valState) hrun,
    fun cs f hrun hdone => ?_, ?_, ?_⟩
  · have h := (barrierLaunch_exact_steps ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR
      ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 0 2 2 symm reach w (DistState.single valState)
      hhost.posN hhost.posBN hhost.posG pc_plain pn_plain cn hgrid hntp hrun).2 hdone
    simpa using h
  · obtain ⟨cs, f, hrun, hdone, hlen⟩ := hex
    exact ⟨cs, f, hrun, hdone, by simpa using hlen⟩
  · intro htight
    obtain ⟨cs, f, hrun, -, hlen⟩ := hex
    have hle := htight cs f hrun
    omega

#axiomsClean barrierLaunch_step_bound_sharp

/--
info: Trust assumptions used by barrierLaunch_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions barrierLaunch_step_bound_sharp

/-- **Concrete sharpness and refutation on `rawFrontendLaunch` (`valState`, `gridSize = 2`):**
At `gridSize = 2` (`nbm = 2`, `nbn = 1`, `ntp = 2`), every run of `rawFrontendLaunch` takes at
most `5 * 2 = 10` steps, every completed run takes exact length `10`, a completed run of length
`10` exists, and `cs.length ≤ 5 * 2 - 1` is formally refuted, with zero trust assumptions. -/
theorem rawFrontendLaunch_step_bound_sharp
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) :
    let lR := rawFrontendLaunch ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩
      ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K 1 1 1 1 1 1 1 0
      (2 * ((1 + 1 - 1) / 1)) symm reach w
    (∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → cs.length ≤ 5 * 2) ∧
    (∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → Complete f → cs.length = 5 * 2) ∧
    (∃ cs f, Run lR (lR.initial (DistState.single valState)) cs f ∧ Complete f ∧ cs.length = 5 * 2) ∧
    ¬ (∀ cs f, Run lR (lR.initial (DistState.single valState)) cs f → cs.length ≤ 5 * 2 - 1) := by
  intro lR
  obtain ⟨hhost, hbufs, hgrid, hntp, hroute⟩ := valState_step_premises
  have hplain := hbufs.plain
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at hplain
  obtain ⟨-, -, pc_plain, -, -, -, pn_plain⟩ := hplain
  have hout := hbufs.out_ne
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hout
  obtain ⟨-, -, -, -, -, cn⟩ := hout
  have hex := rawFrontendLaunch_exists_complete_exact (DistState.single valState) 0 fixture
    ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR
    1 1 1 1 1 1 1 1 1 1 1 2 2 (fun _ => 0) symm reach w hhost hbufs hgrid hntp hroute
  refine ⟨fun cs f hrun => rawFrontendLaunch_run_length_le ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR
      tiledR ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 0 (2 * ((1 + 1 - 1) / 1)) symm reach w (DistState.single valState) hrun,
    fun cs f hrun hdone => ?_, ?_, ?_⟩
  · have h := (rawFrontendLaunch_exact_steps ⟨"a"⟩ ⟨"b"⟩ ⟨"c"⟩ ⟨"bar"⟩ sortedR expertsR tiledR
      ⟨"segS"⟩ ⟨"segE"⟩ ntilesR 1 1 fixture.bk 1 fixture.topk fixture.M 1 fixture.K
      1 1 1 1 1 1 1 0 2 2 symm reach w (DistState.single valState)
      hhost.posN hhost.posBN hhost.posG pc_plain pn_plain cn hgrid hntp hrun).2 hdone
    simpa using h
  · obtain ⟨cs, f, hrun, hdone, hlen⟩ := hex
    exact ⟨cs, f, hrun, hdone, by simpa using hlen⟩
  · intro htight
    obtain ⟨cs, f, hrun, -, hlen⟩ := hex
    have hle := htight cs f hrun
    omega

#axiomsClean rawFrontendLaunch_step_bound_sharp

/--
info: Trust assumptions used by rawFrontendLaunch_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions rawFrontendLaunch_step_bound_sharp

end VeriTile.Bench.MoeAGGroupGemm.Consumer

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch_run_length_le ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.BarrierPC,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice, VeriTile.Dist.Config, VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Rank, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch_run_length_le ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice, VeriTile.Dist.Config, VeriTile.Dist.DistState,
   VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Launch.initial, VeriTile.Dist.Rank,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch_exact_steps ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.BarrierPC,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tbl,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.PlainRegion,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.gridAgent, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice, VeriTile.Dist.Complete, VeriTile.Dist.Config, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.view, VeriTile.Dist.Launch.initial, VeriTile.Dist.Rank,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach,
   VeriTile.Triton.BlockState.numPids, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch_exact_steps ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tbl,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.PlainRegion,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.gridAgent, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice, VeriTile.Dist.Complete, VeriTile.Dist.Config, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.view, VeriTile.Dist.Frontend.TritonDist.Cursor,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Rank, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.BlockState.numPids, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch_exists_complete_exact ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.BarrierPC,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.HostLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.LaunchBuffers,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tbl, VeriTile.Bench.MoeAGGroupGemm.RoutingTables,
   VeriTile.Bench.MoeAGGroupGemm.Shape, VeriTile.Bench.MoeAGGroupGemm.Shape.K,
   VeriTile.Bench.MoeAGGroupGemm.Shape.M, VeriTile.Bench.MoeAGGroupGemm.Shape.bk,
   VeriTile.Bench.MoeAGGroupGemm.Shape.topk,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.gridAgent, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice, VeriTile.Dist.Complete, VeriTile.Dist.Config, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.view, VeriTile.Dist.Launch, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Rank, VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach,
   VeriTile.Triton.BlockState.numPids, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch_exists_complete_exact ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.HostLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.LaunchBuffers,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tbl, VeriTile.Bench.MoeAGGroupGemm.RoutingTables,
   VeriTile.Bench.MoeAGGroupGemm.Shape, VeriTile.Bench.MoeAGGroupGemm.Shape.K,
   VeriTile.Bench.MoeAGGroupGemm.Shape.M, VeriTile.Bench.MoeAGGroupGemm.Shape.bk,
   VeriTile.Bench.MoeAGGroupGemm.Shape.topk,
   VeriTile.Bench.T04.Proofs.QuantFinalMemory.gridAgent, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice, VeriTile.Dist.Complete, VeriTile.Dist.Config, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.view, VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Rank, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.BlockState.numPids, VeriTile.Triton.RegionName]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch_step_bound_sharp ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.BarrierPC,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.barrierLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.expertsR,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.ntilesR,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.sortedR,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tiledR,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.valState, VeriTile.Bench.MoeAGGroupGemm.Shape.K,
   VeriTile.Bench.MoeAGGroupGemm.Shape.M, VeriTile.Bench.MoeAGGroupGemm.Shape.bk,
   VeriTile.Bench.MoeAGGroupGemm.Shape.topk, VeriTile.Bench.MoeAGGroupGemm.fixture,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Choice, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.DistState.single, VeriTile.Dist.Launch, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Rank, VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.ShmemReach,
   VeriTile.Triton.Region.mk, VeriTile.Triton.RegionName, VeriTile.Triton.TileDType.real]

#stmtSurfaceSubset VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch_step_bound_sharp ⊆
  [VeriTile.Bench.MoeAGGroupGemm.Consumer.expertsR,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.ntilesR,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.rawFrontendLaunch,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.sortedR,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.tiledR,
   VeriTile.Bench.MoeAGGroupGemm.Consumer.valState, VeriTile.Bench.MoeAGGroupGemm.Shape.K,
   VeriTile.Bench.MoeAGGroupGemm.Shape.M, VeriTile.Bench.MoeAGGroupGemm.Shape.bk,
   VeriTile.Bench.MoeAGGroupGemm.Shape.topk, VeriTile.Bench.MoeAGGroupGemm.fixture,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Choice, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.DistState.single, VeriTile.Dist.Frontend.TritonDist.Cursor, VeriTile.Dist.Launch,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Rank, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach, VeriTile.Triton.Region.mk, VeriTile.Triton.RegionName,
   VeriTile.Triton.TileDType.real]
