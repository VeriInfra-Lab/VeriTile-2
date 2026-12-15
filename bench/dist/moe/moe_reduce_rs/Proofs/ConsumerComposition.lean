-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:731-793,873-961
-- Licence: MIT
-- Changes: compose the compiled D4 a2a and ring consumer proofs under the host topology dispatch (`run_moe_reduce_rs` / `reduce_topk_reduce_scatter_intra_node`), proving unified SoundLaunch/DRF/NoFault/ImplementsAll/Completes/CanCompleteFromEveryPrefix, exact A2A↔Ring output agreement, sequential two-phase composition, and must-fail negatives (#1590, Part 6)
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerImplements
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerNegative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # D4 (`moe_reduce_rs`) Host-Call Consumer Composition (`#1590`, Part 6)

The two signed compiled D4 consumers — the all-to-all full-mesh consumer
(`A2AConsumerSound.launch`, `A2AConsumerImplements`, `A2AConsumerComplete`) and the
ring consumer (`RingConsumerSound.launch`, `RingConsumerImplements`,
`RingConsumerComplete`) — remain separate launches. In `moe_reduce_rs_fixed.py`, a host
call runs exactly one of them, chosen by `has_fullmesh_nvlink`; this module proves that
host-call dispatch (`d4_host_call_composed`) and output agreement on equal inputs
(`d4_a2a_ring_completed_runs_agree`, `d4_a2a_ring_agreement`) under the host-call
structure of `moe_reduce_rs_fixed.py`:

- **DL-32 scope and what stays open:** For DL-32, this settles only the D4 sentence
  "the two consumers are not composed", and only at host-dispatch level: no launch
  contains both consumers, and in the source none does. Still open for D4: the model
  GEMM-store segment ahead of the compiled producer branches (the stage hand-over named
  in DL-32's claim boundary), cross-call reuse (`#1274`), and `#1590` Parts 1–5.

- **Host dispatch structure (`moe_reduce_rs_fixed.py:792–796, 876–965`):**
  In a single `run_moe_reduce_rs` invocation on a shared `MoEReduceRSContext`,
  `reduce_topk_reduce_scatter_intra_node` dispatches on `has_fullmesh_nvlink : Bool`:
  - `fullmesh = true`: runs `reduce_topk_reduce_scatter_a2a_intra_node_kernel`
    (`A2AConsumerSound.launch keep w`, `reach = .global`) followed on `reduce_stream`
    by `torch.sum(ctx.symm_reduce_scatter_buffer.view(num_ranks, -1, N), dim=0, out=out)`
    (`moe_reduce_rs_fixed.py:762`, modelled here by `hostOutputMem true`).
  - `fullmesh = false`: runs `reduce_topk_reduce_scatter_ring_intra_node_kernel`
    (`RingConsumerSound.launch keep w`, `reach = .ownRank`), writing `out` directly
    in-kernel in round `rid = 1` (`reduceTopkBiasBody`, no post-kernel `torch.sum`).
  Both branches share the same repaired producer variants (`keep = false` ordinary,
  `keep = true` persistent), the same `gemm_out` / `input` / `counter` / `ready` /
  `symm` buffers, and the host prologue clears (`:924–929`, `:945` moved before `:920`
  in `moe_reduce_rs_fixed.py`).

- **What this module proves (zero edits to frozen definitions/statements, zero new
  `CountingEdge`s):**
  1. **Exact PC-embedding functor (`mapLaunch`):** embeds `A2AConsumerSound.launch` and
     `RingConsumerSound.launch` into one uniform `Launch HostPC` (`hostLaunch fullmesh keep w`)
     with exact lockstep run correspondence and transfers for `SoundLaunch`, `DRF`, `¬ DRF`,
     `Fault`, `Safe`, `CanCompleteFromEveryPrefix`, `¬ CanCompleteFromEveryPrefix`,
     `Completes`, and `ImplementsAll`.
  2. **Unified host-call theorem (`d4_host_call_composed`):** from ONE shared first-call
     host state `hostMem` (`HostFirstCall hostMem`, unconstrained FP16 `gemm_out` cells),
     for ALL `(fullmesh, keep) ∈ {true, false} × {false, true}` and arbitrary `w : CellWrites`,
     proves chained signed `SignalRegion.Reading.install` (`hostInstall`), `SoundLaunch`,
     `DRF`, `¬ Fault`, `ImplementsAll` against unified `HostPost`, `Completes`, and
     `CanCompleteFromEveryPrefix`. Branch-specific corollaries `d4_host_call_a2a` (trust:
     `none`) and `d4_host_call_ring` (trust: A21 + A22) keep assumption attribution exact.
  3. **Exact A2A ↔ Ring output equivalence (`d4_a2a_ring_completed_runs_agree`,
     `d4_a2a_ring_agreement`):** on the exact same `gemm_out` inputs in `hostMem`, for ANY
     completed A2A run `fA` and ANY completed Ring run `fR` (arbitrary schedules, arbitrary
     producer variants `keepA, keepR`), the A2A post-kernel host sum `hostSum fA.mem r`
     equals the Ring kernel's direct output `fp16Val (fR.mem.cell (outAddr r 0))`, the
     resulting FP16 output cells `(hostOutputMem true fA.mem).cell (outAddr r 0)` and
     `(hostOutputMem false fR.mem).cell (outAddr r 0)` are identical, and both equal
     `Reference.output canonOrder (rowsOf hostMem) r (0, 0)`.
     Boundary on `d4_a2a_ring_completed_runs_agree` (which prints `none` because its Ring
     side comes from `vinv_run`, a model-level value invariant on completed runs):
     trust-free as a statement about model runs; its Ring side is meaningful for the kernel
     only together with ring `DRF`, which carries A21 + A22 (`d4_host_call_ring`,
     `d4_a2a_ring_agreement`).
  4. **Model-only sequential two-phase scenario (`d4_sequential_a2a_then_ring_reinit`):**
     starting from `hostMem`, runs Phase 1 (A2A branch) to completion (preserving `gemm_out`),
     applies an assumed host reset `reinitForRing`, runs Phase 2 (Ring branch) to completion,
     and proves both phases satisfy `ImplementsAll`/`Completes` and produce cell-for-cell
     identical `outAddr r 0` outputs. This is strictly a **model-only scenario**, for two
     reasons: (a) `has_fullmesh_nvlink` is fixed for a node, so an A2A call followed by a
     Ring call on one context does not occur in `moe_reduce_rs_fixed.py`; (b) `reinitForRing`
     re-zeros `counter`, `ready`, `symm_barrier`, `symm_signal`, `rs_counter`, and the four
     A14 handoff words, whereas `moe_reduce_rs_fixed.py:924–929` clears per call only
     `gemm_done_flag` (the moved `ready` reset), `symm_barrier`, and `rs_counter`, with no
     source per-call clear for `symm_signal`, `counter`, or the four handoff words (the
     assumed host reset is the `#1274` cross-call reuse question, A17/A18).
  5. **Must-fail negative controls:**
     - `stale_ready_breaks_host_install` & `stale_ready_a2a_not_drf`: omitting the host
       ready reset (`ready[0] = .of .int 1`, modelling unrepaired `:920` before `:945`)
       causes `hostInstall` to diverge from `hostInstalled` and admits a concrete 4-step
       compiled-consumer `DataRace` on `inAddr 0 0` (`¬ DRF`) on `hostLaunch true keep w`.
     - `dropped_ring_wait_breaks_host_drf` & `unrepaired_ring_counter_breaks_host_drf`:
       ring synchronization defects break `DRF` on the unified `HostPC` launch.
     - `mismatched_gemm_breaks_agreement`: perturbing `gemm_out` between the two branches
       breaks A2A ↔ Ring output agreement.

- **Scope & transparency:** inherits the signed D4 abstract-model limits (fixed 2 ranks,
  1 token/rank, `TOPK = 2`, `N = 1`, `N_CHUNKS = 1`; model GEMM-store segment ahead of
  compiled producer branches; real-valued FP16 reads; A13 whole-CTA ring agents; A21/A22
  on the ring DRF/ImplementsAll/Completes branch). On the A2A branch, `hostOutputMem true`
  applies `moe_reduce_rs_fixed.py:762`'s post-kernel `torch.sum` functionally to the
  completed kernel state `f.mem` (same-stream sequencing after kernel completion is the
  host post-processing step, matching `A2AConsumerImplements`). -/

namespace VeriTile.Bench.MoeReduceRS.ConsumerComposition
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
noncomputable section

/-! ### Part 1: Exact Launch PC-Embedding Functor (`mapLaunch`) -/

section MapLaunch

variable {P Q : Type}

/-- Lift a distributed cursor along a PC map `f : P → Q`. -/
def mapCursor (f : P → Q) : VeriTile.Dist.Cursor P → VeriTile.Dist.Cursor Q
  | .ready p => .ready (f p)
  | .waiting h t k => .waiting h t (fun vs => f (k vs))

/-- Lift a `Next` transition along `f : P → Q`. -/
def mapNext (f : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (fun vs => f (k vs))

/-- Lift an `AgentProgram P` into `AgentProgram Q` via `(f, g)` with `g (f p) = some p`. -/
def mapProgram (f : P → Q) (g : Q → Option P) (a : Agent) (prog : AgentProgram P) : AgentProgram Q where
  segment q := match g q with
    | some p => prog.segment p
    | none => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
  next q σ := match g q with
    | some p => mapNext f (prog.next p σ)
    | none => .finish

/-- Lift a `Launch P` into `Launch Q` preserving every machine/memory/roster field identically. -/
def mapLaunch (f : P → Q) (g : Q → Option P) (l : Launch P) : Launch Q where
  program a := mapProgram f g a (l.program a)
  start a := (l.start a).map f
  symm := l.symm
  reach := l.reach
  gridRank := l.gridRank
  abstractInitial := l.abstractInitial
  roster := l.roster
  cells := l.cells

/-- Lift a configuration `Config P` to `Config Q` keeping `mem`, `history`, and `pending` identical. -/
def mapConfig (f : P → Q) (s : Config P) : Config Q :=
  { s with pc := fun a => (s.pc a).map (mapCursor f) }

private theorem mapCursor_next_cursor (f : P → Q) (nx : Next P) :
    (mapNext f nx).cursor = nx.cursor.map (mapCursor f) := by
  cases nx <;> rfl

private theorem mapConfig_initial (f : P → Q) (g : Q → Option P) (l : Launch P) (init : DistState) :
    (mapLaunch f g l).initial init = mapConfig f (l.initial init) := by
  unfold Launch.initial mapLaunch mapConfig
  congr 1
  funext a
  cases h : l.start a <;> simp [h, mapCursor]

private theorem mapConfig_update (f : P → Q) (pc : Agent → Option (VeriTile.Dist.Cursor P))
    (a : Agent) (c : Option (VeriTile.Dist.Cursor P)) :
    Function.update (fun b => (pc b).map (mapCursor f)) a (c.map (mapCursor f)) =
      fun b => (Function.update pc a c b).map (mapCursor f) := by
  funext b
  by_cases h : b = a
  · subst h; simp
  · simp [h]

private theorem mapConfig_complete_iff (f : P → Q) (s : Config P) :
    Complete (mapConfig f s) ↔ Complete s := by
  constructor
  · intro ⟨hpc, hpend⟩
    refine ⟨fun a => ?_, hpend⟩
    have ha := hpc a
    simp only [mapConfig, Option.map_eq_none_iff] at ha
    exact ha
  · intro ⟨hpc, hpend⟩
    refine ⟨fun a => ?_, hpend⟩
    simp only [mapConfig, hpc a, Option.map_none]

private theorem mapConfig_running_iff (f : P → Q) (s : Config P) (c : Cta) (t : Nat) :
    (mapConfig f s).Running c t ↔ s.Running c t := by
  simp only [Config.Running, mapConfig, ne_eq, Option.map_eq_none_iff]

private theorem mapLaunch_fire_iff (f : P → Q) (g : Q → Option P) (l : Launch P)
    (m : Machine) (e : Emission) (mem : DistState) (pend : List Outstanding) (v : Option MemCell) :
    Fire (mapLaunch f g l) m e mem pend v ↔ Fire l m e mem pend v := by
  constructor <;> intro hf <;> cases hf with
  | store => exact .store _ _ _ _
  | load => exact .load _ _ _
  | update => exact .update _ _ _ _
  | bump _ _ _ h => exact .bump _ _ _ h
  | discardAdd _ _ _ _ _ h => exact .discardAdd _ _ _ _ _ h
  | wait _ _ _ _ _ _ h1 h2 => exact .wait _ _ _ _ _ _ h1 h2
  | fence => exact .fence _ _
  | initiate _ _ h => exact .initiate _ _ h

private theorem mapLaunch_fireGroup_iff (f : P → Q) (g : Q → Option P) (l : Launch P)
    (a : Agent) (m final : Machine) (es : List Emission) (vs : List (Option MemCell)) :
    FireGroup (mapLaunch f g l) a m es final vs ↔ FireGroup l a m es final vs := by
  constructor
  · intro fg
    induction fg with
    | nil => exact .nil _
    | cons hacc hnf hnp hf _ ih =>
      exact .cons hacc hnf hnp ((mapLaunch_fire_iff f g l _ _ _ _ _).mp hf) ih
  · intro fg
    induction fg with
    | nil => exact .nil _
    | cons hacc hnf hnp hf _ ih =>
      exact .cons hacc hnf hnp ((mapLaunch_fire_iff f g l _ _ _ _ _).mpr hf) ih

private theorem mapLaunch_blockedGroup_iff (f : P → Q) (g : Q → Option P) (l : Launch P)
    (a : Agent) (m : Machine) (es : List Emission) :
    BlockedGroup (mapLaunch f g l) a m es ↔ BlockedGroup l a m es := by
  constructor
  · rintro ⟨pre, h, post, mid, vs, heq, fg, hbl⟩
    exact ⟨pre, h, post, mid, vs, heq, (mapLaunch_fireGroup_iff f g l _ _ _ _ _).mp fg, hbl⟩
  · rintro ⟨pre, h, post, mid, vs, heq, fg, hbl⟩
    exact ⟨pre, h, post, mid, vs, heq, (mapLaunch_fireGroup_iff f g l _ _ _ _ _).mpr fg, hbl⟩

private theorem mapLaunch_pendingFault_iff (f : P → Q) (g : Q → Option P) (l : Launch P)
    (s : Config P) (o : Outstanding) :
    PendingFault (mapLaunch f g l) (mapConfig f s) o ↔ PendingFault l s o := by
  have hlive : ∀ sp : Space, sp.live (mapConfig f s).Running ↔ sp.live s.Running := fun sp => by
    cases sp <;> simp [Space.live, mapConfig_running_iff]
  unfold PendingFault
  simp only [hlive]
  rfl

private theorem mapLaunch_step_fwd {f : P → Q} {g : Q → Option P} (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {s u : Config P} {ch : Choice}
    (st : step l s ch u) : step (mapLaunch f g l) (mapConfig f s) ch (mapConfig f u) := by
  cases st with
  | @segment a p seg mem atPC hseg hown hacc hrun =>
    subst hseg
    have hpc : (mapConfig f s).pc a = some (.ready (f p)) := by
      simp [mapConfig, atPC, mapCursor]
    have hseg' : ((mapLaunch f g l).program a).segment (f p) = (l.program a).segment p := by
      simp [mapLaunch, mapProgram, hfg]
    have hnext' : (((mapLaunch f g l).program a).next (f p) s.mem).cursor =
        (((l.program a).next p s.mem).cursor).map (mapCursor f) := by
      simp [mapLaunch, mapProgram, hfg, mapCursor_next_cursor]
    have hst : step (mapLaunch f g l) (mapConfig f s) (.agent a)
        { (mapConfig f s) with
          mem := mem
          history := (mapConfig f s).history ++ [.segment a (((mapLaunch f g l).program a).segment (f p) |>.reads s.mem)
            (((mapLaunch f g l).program a).segment (f p) |>.writes s.mem)]
          pc := Function.update (mapConfig f s).pc a (((mapLaunch f g l).program a).next (f p) s.mem).cursor } :=
      .segment hpc rfl (by rw [hseg']; exact hown) (by rw [hseg']; exact hacc) (by rw [hseg']; exact hrun)
    have hupd : Function.update (mapConfig f s).pc a (((mapLaunch f g l).program a).next (f p) s.mem).cursor =
        fun b => (Function.update s.pc a (((l.program a).next p s.mem).cursor) b).map (mapCursor f) := by
      rw [hnext']; exact mapConfig_update f s.pc a (((l.program a).next p s.mem).cursor)
    rw [hseg', hupd] at hst
    exact hst
  | @fire a h t k final vs atPC hown hfg' =>
    have hpc : (mapConfig f s).pc a = some (.waiting h t (fun vs => f (k vs))) := by
      simp [mapConfig, atPC, mapCursor]
    have hst := step.fire (l := mapLaunch f g l) (s := mapConfig f s) hpc hown
      ((mapLaunch_fireGroup_iff f g l a s.toMachine final (h :: t) vs).mpr hfg')
    have hupd : Function.update (mapConfig f s).pc a (some (.ready (f (k vs)))) =
        fun b => (Function.update s.pc a (some (.ready (k vs))) b).map (mapCursor f) := by
      simpa [mapCursor] using mapConfig_update f s.pc a (some (.ready (k vs)))
    rw [hupd] at hst
    exact hst
  | @deliver pre post o b old hout hcomp hacc hord hcnt hdisj hfree =>
    have hst := step.deliver (l := mapLaunch f g l) (s := mapConfig f s)
      (pre := pre) (post := post) (o := o) (b := b) (old := old)
      hout hcomp hacc hord hcnt hdisj hfree
    simpa [mapConfig] using hst

private theorem mapLaunch_step_bwd {f : P → Q} {g : Q → Option P} (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {s : Config P} {u' : Config Q} {ch : Choice}
    (st : step (mapLaunch f g l) (mapConfig f s) ch u') :
    ∃ u : Config P, u' = mapConfig f u ∧ step l s ch u := by
  cases st with
  | @segment a q seg mem atPC hseg hown hacc hrun =>
    subst hseg
    simp only [mapConfig, Option.map_eq_some_iff] at atPC
    obtain ⟨c, hc, hmc⟩ := atPC
    cases c with
    | waiting _ _ _ => cases hmc
    | ready p =>
      cases hmc
      have hseg' : ((mapLaunch f g l).program a).segment (f p) = (l.program a).segment p := by
        simp [mapLaunch, mapProgram, hfg]
      have hnext' : (((mapLaunch f g l).program a).next (f p) s.mem).cursor =
          (((l.program a).next p s.mem).cursor).map (mapCursor f) := by
        simp [mapLaunch, mapProgram, hfg, mapCursor_next_cursor]
      rw [hseg'] at hown hacc hrun
      refine ⟨{ s with
        mem := mem
        history := s.history ++ [.segment a ((l.program a).segment p |>.reads s.mem) ((l.program a).segment p |>.writes s.mem)]
        pc := Function.update s.pc a (((l.program a).next p s.mem).cursor) }, ?_,
        .segment hc rfl hown hacc hrun⟩
      simp [mapConfig, hseg', hnext', mapConfig_update]
  | @fire a h t k' final vs atPC hown hfg' =>
    simp only [mapConfig, Option.map_eq_some_iff] at atPC
    obtain ⟨c, hc, hmc⟩ := atPC
    cases c with
    | ready _ => cases hmc
    | waiting h₀ t₀ k =>
      cases hmc
      have hupd : Function.update (mapConfig f s).pc a (some (.ready (f (k vs)))) =
          fun b => (Function.update s.pc a (some (.ready (k vs))) b).map (mapCursor f) := by
        simpa [mapCursor] using mapConfig_update f s.pc a (some (.ready (k vs)))
      refine ⟨{ final with pc := Function.update s.pc a (some (.ready (k vs))) }, ?_,
        .fire hc hown ((mapLaunch_fireGroup_iff f g l a s.toMachine final (h :: t) vs).mp hfg')⟩
      unfold mapConfig at hupd ⊢
      simp only [hupd]
  | @deliver pre post o b old hout hcomp hacc hord hcnt hdisj hfree =>
    refine ⟨_, ?_, .deliver (l := l) (s := s) hout hcomp hacc hord hcnt hdisj hfree⟩
    rfl

theorem mapLaunch_run_fwd {f : P → Q} {g : Q → Option P} (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {s t : Config P} {sched : Schedule}
    (r : Run l s sched t) : Run (mapLaunch f g l) (mapConfig f s) sched (mapConfig f t) := by
  induction r with
  | nil => exact .nil _
  | cons st _ ih => exact .cons (mapLaunch_step_fwd hfg st) ih

theorem mapLaunch_run_bwd {f : P → Q} {g : Q → Option P} (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {s : Config P} {t' : Config Q} {sched : Schedule}
    (r : Run (mapLaunch f g l) (mapConfig f s) sched t') :
    ∃ t : Config P, t' = mapConfig f t ∧ Run l s sched t := by
  generalize hs' : mapConfig f s = s' at r
  induction r generalizing s with
  | nil => exact ⟨s, hs'.symm, .nil _⟩
  | cons st _ ih =>
    subst hs'
    obtain ⟨mid, rfl, st'⟩ := mapLaunch_step_bwd hfg st
    obtain ⟨t, rfl, rest'⟩ := ih rfl
    exact ⟨t, rfl, .cons st' rest'⟩

private theorem mapLaunch_hb_iff (f : P → Q) (g : Q → Option P) (l : Launch P)
    (h : History) (p : Addr) (i j : Nat) :
    HB (mapLaunch f g l) h p i j ↔ HB l h p i j := by
  rfl

private theorem mapLaunch_dataRace_iff (f : P → Q) (g : Q → Option P) (l : Launch P)
    (h : History) : DataRace (mapLaunch f g l) h ↔ DataRace l h := by
  rfl

theorem mapLaunch_sound (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} (hs : SoundLaunch l) : SoundLaunch (mapLaunch f g l) where
  localNext a q σ τ hag hloc := by
    change (mapProgram f g a (l.program a)).next q σ = (mapProgram f g a (l.program a)).next q τ
    simp only [mapProgram]
    cases hg : g q with
    | none => rfl
    | some p =>
      dsimp only
      simp only [mapLaunch, mapProgram, hg] at hag hloc
      rw [hs.localNext a p σ τ hag hloc]
  footprints a q := by
    change ((mapProgram f g a (l.program a)).segment q).FootprintSound
    simp only [mapProgram]
    cases g q with
    | none =>
      refine ⟨fun _ _ h => (by cases h), fun _ _ h => (by cases h),
        fun _ _ _ _ => ⟨rfl, rfl, fun _ h => (by cases h)⟩⟩
    | some p => exact hs.footprints a p
  pidLength a c hst hc := by
    simp only [mapLaunch, Option.isSome_map] at hst
    exact hs.pidLength a c hst hc
  groups a q σ h t k hn := by
    simp only [mapLaunch, mapProgram] at hn
    cases hg : g q with
    | none => rw [hg] at hn; cases hn
    | some p =>
      rw [hg] at hn; dsimp only at hn
      cases hnx : (l.program a).next p σ with
      | finish => rw [hnx] at hn; cases hn
      | emitGroup h₀ t₀ k₀ =>
        rw [hnx] at hn
        simp only [mapNext, Next.emitGroup.injEq] at hn
        obtain ⟨rfl, rfl, -⟩ := hn
        exact hs.groups a p σ h₀ t₀ k₀ hnx
  nestedPath init sched cfg' run := by
    rw [mapConfig_initial] at run
    obtain ⟨cfg, rfl, run'⟩ := mapLaunch_run_bwd hfg run
    exact hs.nestedPath init sched cfg run'
  uniqueThreadPath init sched cfg' run := by
    rw [mapConfig_initial] at run
    obtain ⟨cfg, rfl, run'⟩ := mapLaunch_run_bwd hfg run
    exact hs.uniqueThreadPath init sched cfg run'
  rosters init sched cfg' run := by
    rw [mapConfig_initial] at run
    obtain ⟨cfg, rfl, run'⟩ := mapLaunch_run_bwd hfg run
    exact hs.rosters init sched cfg run'

theorem mapLaunch_drf (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {init : DistState} (hdrf : DRF l init) : DRF (mapLaunch f g l) init := by
  intro sched cfg' run
  rw [mapConfig_initial] at run
  obtain ⟨cfg, rfl, run'⟩ := mapLaunch_run_bwd hfg run
  exact hdrf sched cfg run'

theorem mapLaunch_not_drf (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {init : DistState} (hndrf : ¬ DRF l init) : ¬ DRF (mapLaunch f g l) init := by
  intro hdrf
  apply hndrf
  intro sched cfg run
  exact hdrf sched (mapConfig f cfg) (by rw [mapConfig_initial]; exact mapLaunch_run_fwd hfg run)

theorem mapLaunch_no_fault (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {s : Config P} (hnf : ¬ Fault l s) :
    ¬ Fault (mapLaunch f g l) (mapConfig f s) := by
  rintro (⟨a, cur', hpc', hns', hbl'⟩ | ⟨o, ho, hpf⟩)
  · simp only [mapConfig, Option.map_eq_some_iff] at hpc'
    obtain ⟨cur, hpc, rfl⟩ := hpc'
    apply hnf
    left
    refine ⟨a, cur, hpc, fun ⟨u, st⟩ => hns' ⟨mapConfig f u, mapLaunch_step_fwd hfg st⟩, ?_⟩
    cases cur with
    | ready _ => trivial
    | waiting h t k =>
      intro ⟨hown, hbl⟩
      exact hbl' ⟨hown, (mapLaunch_blockedGroup_iff f g l a s.toMachine (h :: t)).mpr hbl⟩
  · exact hnf (.inr ⟨o, ho, (mapLaunch_pendingFault_iff f g l s o).mp hpf⟩)

theorem mapLaunch_safe (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {init : DistState} (hs : Safe l init) : Safe (mapLaunch f g l) init := by
  refine ⟨mapLaunch_sound f g hfg hs.1, mapLaunch_drf f g hfg hs.2.1, fun sched cfg' run => ?_⟩
  rw [mapConfig_initial] at run
  obtain ⟨cfg, rfl, run'⟩ := mapLaunch_run_bwd hfg run
  exact mapLaunch_no_fault f g hfg (hs.2.2 sched cfg run')

theorem mapLaunch_can_complete (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {init : DistState} (hcc : CanCompleteFromEveryPrefix l init) :
    CanCompleteFromEveryPrefix (mapLaunch f g l) init := by
  intro sched cfg' run
  rw [mapConfig_initial] at run
  obtain ⟨cfg, rfl, run'⟩ := mapLaunch_run_bwd hfg run
  obtain ⟨rest, g0, rrest, hdone⟩ := hcc sched cfg run'
  exact ⟨rest, mapConfig f g0, mapLaunch_run_fwd hfg rrest, (mapConfig_complete_iff f g0).mpr hdone⟩

theorem mapLaunch_not_can_complete (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {init : DistState} (hncc : ¬ CanCompleteFromEveryPrefix l init) :
    ¬ CanCompleteFromEveryPrefix (mapLaunch f g l) init := by
  intro hcc
  apply hncc
  intro sched cfg run
  obtain ⟨rest, g', rrest, hdone⟩ :=
    hcc sched (mapConfig f cfg) (by rw [mapConfig_initial]; exact mapLaunch_run_fwd hfg run)
  obtain ⟨g0, rfl, rrest'⟩ := mapLaunch_run_bwd hfg rrest
  exact ⟨rest, g0, rrest', (mapConfig_complete_iff f g0).mp hdone⟩

theorem mapLaunch_completes (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {init : DistState} (hc : Completes l init) : Completes (mapLaunch f g l) init := by
  obtain ⟨sched, cfg, run, hdone, hnr⟩ := hc
  exact ⟨sched, mapConfig f cfg, by rw [mapConfig_initial]; exact mapLaunch_run_fwd hfg run,
    (mapConfig_complete_iff f cfg).mpr hdone, hnr⟩

theorem mapLaunch_implements_all (f : P → Q) (g : Q → Option P) (hfg : ∀ p, g (f p) = some p)
    {l : Launch P} {init : DistState} {PostP : Config P → Prop} {PostQ : Config Q → Prop}
    (himp : ImplementsAll l init PostP)
    (hpost : ∀ cfg, Complete cfg → PostP cfg → PostQ (mapConfig f cfg)) :
    ImplementsAll (mapLaunch f g l) init PostQ := by
  refine ⟨mapLaunch_safe f g hfg himp.1, fun sched cfg' run hdone' => ?_⟩
  rw [mapConfig_initial] at run
  obtain ⟨cfg, rfl, run'⟩ := mapLaunch_run_bwd hfg run
  have hdone : Complete cfg := (mapConfig_complete_iff f cfg).mp hdone'
  exact hpost cfg hdone (himp.2 sched cfg run' hdone)

end MapLaunch

/-! ### Part 2: Unified D4 Host-Dispatched Launch (`hostLaunch`), Host Install, and `HostPost` -/

/-- Unified program-counter space for the host-dispatched D4 consumer launch
(`reduce_topk_reduce_scatter_intra_node`, `moe_reduce_rs_fixed.py:792–796`). -/
inductive HostPC
  | a2a (p : A2AConsumerSound.PC)
  | ring (p : RingConsumerSound.PC)

def HostPC.a2a? : HostPC → Option A2AConsumerSound.PC
  | .a2a p => some p
  | .ring _ => none

def HostPC.ring? : HostPC → Option RingConsumerSound.PC
  | .ring p => some p
  | .a2a _ => none

/-- Unified D4 host launch matching `run_moe_reduce_rs` / `reduce_topk_reduce_scatter_intra_node`
(`moe_reduce_rs_fixed.py:792–796, 951–963`):
- `fullmesh = true` dispatches to the compiled A2A consumer launch (`reach = .global`).
- `fullmesh = false` dispatches to the compiled 2-CTA/rank Ring consumer launch (`reach = .ownRank`).
- `keep = false` selects the ordinary repaired producer; `keep = true` selects persistent. -/
def hostLaunch (fullmesh keep : Bool) (w : CellWrites) : Launch HostPC :=
  if fullmesh then
    mapLaunch HostPC.a2a HostPC.a2a? (A2AConsumerSound.launch keep w)
  else
    mapLaunch HostPC.ring HostPC.ring? (RingConsumerSound.launch keep w)

/-- Shared first-call host-memory precondition (`moe_reduce_rs_fixed.py:115–123, 923–929`)
covering both consumer branches on the same GEMM input cells (`gemm_out` is unconstrained). -/
structure HostFirstCall (hostMem : DistState) : Prop where
  ranks : hostMem.numRanks = 2
  counter : ∀ r : Fin 2, hostMem.cell (RingConsumerSound.counterAddr r) = .of .int 0
  ready : ∀ r : Fin 2, hostMem.cell (RingConsumerSound.readyAddr r) = .of .int 0
  symmBarrier : ∀ q i : Fin 2, hostMem.cell (A2AConsumerRun.symmBarrier q i) = .of .int 0
  symmSignal : ∀ r seg : Fin 2, hostMem.cell (RingConsumerSound.symmSignalAddr r seg) = .of .int 0
  rsCounter : ∀ r seg : Fin 2, hostMem.cell (RingConsumerSound.rsCounterAddr r seg) = .of .int 0
  handoff : ∀ r : Fin 2,
    (hostMem.cell (A2AConsumerWords.entryW r)).readAs .nat = some 0 ∧
    (hostMem.cell (A2AConsumerWords.exitW r)).readAs .nat = some 0

/-- Attach the selected consumer branch's launch registers to a shared host memory state
without modifying any memory cell. -/
def branchHostState (fullmesh : Bool) (hostMem : DistState) : DistState where
  numRanks := 2
  cell := hostMem.cell
  context a :=
    let b := if fullmesh then A2AConsumerComplete.firstCallRegs a else RingConsumerComplete.firstCallRegs a
    ⟨b.regs, b.undef, b.numPids⟩

/-- Chained signed `SignalRegion.Reading.install` for the A2A branch (`symm_barrier` int64,
`counter` int32, `ready` int32; `moe_reduce_rs_fixed.py:117–118, 924, 927`). -/
def a2aHostInstall (s : DistState) : Except String DistState :=
  ([A2AConsumerRun.symmBarrier 0 0, A2AConsumerRun.symmBarrier 0 1,
    A2AConsumerRun.symmBarrier 1 0, A2AConsumerRun.symmBarrier 1 1].foldlM
      (Frontend.SignalRegion.Reading.int64.install "symm_barrier") s).bind fun s1 =>
    ((Frontend.SignalRegion.Reading.int32.install "counter" s1 (A2AConsumerCounter.counterAddr 0)).bind fun s2 =>
      Frontend.SignalRegion.Reading.int32.install "counter" s2 (A2AConsumerCounter.counterAddr 1)).bind fun s3 =>
      (Frontend.SignalRegion.Reading.int32.install "ready" s3 (A2AConsumer.readyAddr 0)).bind fun s4 =>
        Frontend.SignalRegion.Reading.int32.install "ready" s4 (A2AConsumer.readyAddr 1)

/-- Unified signed host signal-region install for `run_moe_reduce_rs`, dispatching on `fullmesh`. -/
def hostInstall (fullmesh : Bool) (hostMem : DistState) : Except String DistState :=
  if fullmesh then
    a2aHostInstall (branchHostState Bool.true hostMem)
  else
    RingConsumerComplete.ringHostInstall (branchHostState Bool.false hostMem)

/-- Unified installed launch state produced by `hostInstall`. -/
def hostInstalled (fullmesh : Bool) (hostMem : DistState) : DistState :=
  if fullmesh then
    A2AConsumerComplete.installed (A2AConsumerComplete.symmInstalled (branchHostState Bool.true hostMem))
  else
    RingConsumerComplete.ringInstalled (branchHostState Bool.false hostMem)

/-- Post-call host output memory (`moe_reduce_rs_fixed.py:762, 789`):
- On `fullmesh = true`, applies `torch.sum(symm.view(num_ranks, -1, N), dim=0, out=out)` on
  each rank `r : Fin 2`, storing `fp16Cell (A2AConsumerPayload.hostSum m r)` into `outAddr r 0`.
- On `fullmesh = false`, the ring kernel wrote `outAddr r 0` directly in round 1 (`m` unchanged). -/
def hostOutputMem (fullmesh : Bool) (m : DistState) : DistState :=
  if fullmesh then
    (m.putCell (RingConsumerFoot.outAddr 0 0) (RingConsumerImplements.fp16Cell (A2AConsumerPayload.hostSum m 0))).putCell
      (RingConsumerFoot.outAddr 1 0) (RingConsumerImplements.fp16Cell (A2AConsumerPayload.hostSum m 1))
  else
    m

/-- Shared FP16 reading of a memory cell (definitionally identical in A2A and Ring). -/
abbrev fp16Val := RingConsumerImplements.fp16Val
abbrev fp16Cell := RingConsumerImplements.fp16Cell

/-- Unified postcondition for `run_moe_reduce_rs` across both `fullmesh = true` (A2A + host sum)
and `fullmesh = false` (Ring direct output):
1. On every rank `r : Fin 2`, the returned `out[0]` FP16 cell equals `fp16Cell (Reference.output canonOrder ...)`.
2. Its real FP16 reading equals `Reference.output canonOrder (rowsOf hostMem) r (0, 0)`.
3. The branch-specific kernel postcondition holds on `f.mem` (A2A `symm` + `hostSum`; Ring `outAddr`). -/
def HostPost (fullmesh : Bool) (hostMem : DistState) (f : Config HostPC) : Prop :=
  (∀ r : Fin 2, (hostOutputMem fullmesh f.mem).cell (RingConsumerFoot.outAddr r 0) =
    fp16Cell (Reference.output RingConsumerImplements.canonOrder (RingConsumerImplements.rowsOf hostMem) r (0, 0))) ∧
  (∀ r : Fin 2, fp16Val ((hostOutputMem fullmesh f.mem).cell (RingConsumerFoot.outAddr r 0)) =
    Reference.output RingConsumerImplements.canonOrder (RingConsumerImplements.rowsOf hostMem) r (0, 0)) ∧
  if fullmesh then
    (∀ p r : Fin 2, f.mem.cell (A2AConsumerPayload.symAddr p r) =
      A2AConsumerPayload.fp16Cell
        (A2AConsumerPayload.gv hostMem r (2 * p) + A2AConsumerPayload.gv hostMem r (2 * p + 1))) ∧
    (∀ p : Fin 2, A2AConsumerPayload.hostSum f.mem p =
      Reference.output A2AConsumerPayload.hostOrder (A2AConsumerPayload.rowsOf hostMem) p (0, 0))
  else
    (∀ r : Fin 2, f.mem.cell (RingConsumerFoot.outAddr r 0) =
      fp16Cell ((RingConsumerImplements.gv hostMem r (2 * r) + RingConsumerImplements.gv hostMem r (2 * r + 1)) +
                (RingConsumerImplements.gv hostMem (RingConsumerHist.peerFin r) (2 * r) +
                 RingConsumerImplements.gv hostMem (RingConsumerHist.peerFin r) (2 * r + 1)))) ∧
    (∀ r : Fin 2, fp16Val (f.mem.cell (RingConsumerFoot.outAddr r 0)) =
      Reference.output RingConsumerImplements.ringOrder (RingConsumerImplements.rowsOf hostMem) r (0, 0))

/-! ### Helper lemmas connecting `branchHostState`, `hostInstall`, and reference orders -/

private theorem ref_hostOrder_eq_canonOrder (s : DistState) (r : Fin 2) :
    Reference.output A2AConsumerPayload.hostOrder (A2AConsumerPayload.rowsOf s) r (0, 0) =
    Reference.output RingConsumerImplements.canonOrder (RingConsumerImplements.rowsOf s) r (0, 0) := by
  rfl

private theorem branchHostState_gv_a2a (s : DistState) (r i : Nat) :
    A2AConsumerPayload.gv (branchHostState Bool.true s) r i = A2AConsumerPayload.gv s r i := rfl

private theorem branchHostState_gv_ring (s : DistState) (r i : Nat) :
    RingConsumerImplements.gv (branchHostState Bool.false s) r i = RingConsumerImplements.gv s r i := rfl

private theorem branchHostState_a2a_start (keep : Bool) (hostMem : DistState) :
    ∀ x : A2AConsumerSound.Who,
      A2AConsumerGuards.Inv keep x (A2AConsumerSound.startOf x)
        ((A2AConsumerComplete.symmInstalled (branchHostState Bool.true hostMem)).view x.agent) := by
  intro x
  have hsame : DistState.SameLocal x.agent
      (A2AConsumerComplete.symmInstalled A2AConsumerComplete.firstCall)
      (A2AConsumerComplete.symmInstalled (branchHostState Bool.true hostMem)) := by
    unfold DistState.SameLocal
    cases x <;> rfl
  exact (A2AConsumerGuards.inv_memFree keep x (A2AConsumerSound.startOf x)).sameLocal hsame
    (A2AConsumerComplete.firstCall_start keep x)

private theorem branchHostState_ring_start (keep : Bool) (hostMem : DistState) :
    ∀ x : RingConsumerSound.Who,
      RingConsumerGuards.Inv keep x (RingConsumerSound.startOf x)
        ((branchHostState Bool.false hostMem).view x.agent) := by
  intro x
  have hsame : DistState.SameLocal x.agent
      RingConsumerComplete.firstCall
      (branchHostState Bool.false hostMem) := by
    unfold DistState.SameLocal
    cases x <;> rfl
  exact (RingConsumerGuards.inv_memFree keep x (RingConsumerSound.startOf x)).sameLocal hsame
    (RingConsumerComplete.firstCall_hstart keep x)

private theorem branchHostState_a2a_wordsZero {hostMem : DistState} (h : HostFirstCall hostMem) :
    A2AConsumerWords.WordsZero (A2AConsumerComplete.symmInstalled (branchHostState Bool.true hostMem)) := by
  have hsym := (A2AConsumerComplete.symmZero_install (branchHostState Bool.true hostMem) h.symmBarrier).2
  refine ⟨fun r => ?_, hsym⟩
  have keepH : ∀ q : Addr, q.region ≠ "symm_barrier" →
      (A2AConsumerComplete.symmInstalled (branchHostState Bool.true hostMem)).cell q = hostMem.cell q := by
    intro q hq
    have hne : ∀ a b : Nat, q ≠ A2AConsumerRun.symmBarrier a b := fun a b he => hq (by rw [he]; rfl)
    simp only [A2AConsumerComplete.symmInstalled]
    rw [DistState.cell_putCell_ne _ (hne 1 1), DistState.cell_putCell_ne _ (hne 1 0),
      DistState.cell_putCell_ne _ (hne 0 1), DistState.cell_putCell_ne _ (hne 0 0)]
    rfl
  rw [keepH _ (by simp [A2AConsumerWords.entryW, Frontend.RegionHandoff.perCta]),
      keepH _ (by simp [A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta])]
  exact h.handoff r

private theorem symmInstalled_cell_counter (s : DistState) (r : Nat) :
    (A2AConsumerComplete.symmInstalled s).cell (A2AConsumerCounter.counterAddr r) =
      s.cell (A2AConsumerCounter.counterAddr r) := by
  have hne : ∀ a b : Nat, A2AConsumerCounter.counterAddr r ≠ A2AConsumerRun.symmBarrier a b :=
    fun a b he => by simp [A2AConsumerCounter.counterAddr, A2AConsumerRun.symmBarrier] at he
  simp only [A2AConsumerComplete.symmInstalled]
  rw [DistState.cell_putCell_ne _ (hne 1 1), DistState.cell_putCell_ne _ (hne 1 0),
    DistState.cell_putCell_ne _ (hne 0 1), DistState.cell_putCell_ne _ (hne 0 0)]

private theorem symmInstalled_cell_ready (s : DistState) (r : Nat) :
    (A2AConsumerComplete.symmInstalled s).cell (A2AConsumer.readyAddr r) =
      s.cell (A2AConsumer.readyAddr r) := by
  have hne : ∀ a b : Nat, A2AConsumer.readyAddr r ≠ A2AConsumerRun.symmBarrier a b :=
    fun a b he => by simp [A2AConsumer.readyAddr, A2AConsumerRun.symmBarrier] at he
  simp only [A2AConsumerComplete.symmInstalled]
  rw [DistState.cell_putCell_ne _ (hne 1 1), DistState.cell_putCell_ne _ (hne 1 0),
    DistState.cell_putCell_ne _ (hne 0 1), DistState.cell_putCell_ne _ (hne 0 0)]

private theorem symmInstalled_gv (s : DistState) (r i : Nat) :
    A2AConsumerPayload.gv (A2AConsumerComplete.symmInstalled s) r i = A2AConsumerPayload.gv s r i := by
  have hne : ∀ a b : Nat, A2AConsumerPayload.gemmAddr r i ≠ A2AConsumerRun.symmBarrier a b :=
    fun a b he => by simp [A2AConsumerPayload.gemmAddr, A2AConsumerRun.symmBarrier] at he
  simp only [A2AConsumerPayload.gv, A2AConsumerComplete.symmInstalled]
  rw [DistState.cell_putCell_ne _ (hne 1 1), DistState.cell_putCell_ne _ (hne 1 0),
    DistState.cell_putCell_ne _ (hne 0 1), DistState.cell_putCell_ne _ (hne 0 0)]

/-- Chained signed host installs succeed on both `fullmesh = true` (A2A) and `fullmesh = false` (Ring). -/
theorem hostInstall_eq (fullmesh : Bool) {hostMem : DistState} (h : HostFirstCall hostMem) :
    hostInstall fullmesh hostMem = .ok (hostInstalled fullmesh hostMem) := by
  cases fullmesh
  · exact RingConsumerComplete.ringHostInstall_eq (branchHostState Bool.false hostMem)
      h.counter h.ready h.symmSignal h.rsCounter
  · simp only [hostInstall, hostInstalled, ↓reduceIte, a2aHostInstall]
    let b := branchHostState Bool.true hostMem
    let s1 := A2AConsumerComplete.symmInstalled b
    have h1 := (A2AConsumerComplete.symmZero_install b h.symmBarrier).1
    have hc0 : s1.cell (A2AConsumerCounter.counterAddr 0) = .of .int 0 := by
      rw [symmInstalled_cell_counter]; exact h.counter 0
    have hc1 : s1.cell (A2AConsumerCounter.counterAddr 1) = .of .int 0 := by
      rw [symmInstalled_cell_counter]; exact h.counter 1
    have h2 := (A2AConsumerCounter.counterZero_install s1 hc0 hc1).1
    let t := (s1.putCell (A2AConsumerCounter.counterAddr 0) (.of .nat 0)).putCell
      (A2AConsumerCounter.counterAddr 1) (.of .nat 0)
    have hr0 : t.cell (A2AConsumer.readyAddr 0) = .of .int 0 := by
      rw [DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
          DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
          symmInstalled_cell_ready]
      exact h.ready 0
    have hr1 : t.cell (A2AConsumer.readyAddr 1) = .of .int 0 := by
      rw [DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
          DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
          symmInstalled_cell_ready]
      exact h.ready 1
    have h3 := (A2AConsumerHist.readyClear_install t hr0 hr1).1
    have bind_ok : ∀ {α β : Type} (x : α) (f : α → Except String β),
        (Except.ok x : Except String α).bind f = f x := fun _ _ => rfl
    rw [h1, bind_ok, h2, bind_ok]
    exact h3

private theorem hostOutputMem_a2a_cell (m : DistState) (r : Fin 2) :
    (hostOutputMem Bool.true m).cell (RingConsumerFoot.outAddr r 0) =
      fp16Cell (A2AConsumerPayload.hostSum m r) := by
  fin_cases r
  · simp [hostOutputMem, DistState.cell_putCell_ne, RingConsumerFoot.outAddr]
  · simp [hostOutputMem, DistState.cell_putCell]

/-! ### Part 3: Headline Composed Host-Call Theorems -/

/-- Unconditional `SoundLaunch` for the unified host-dispatched D4 launch
across both topologies (`fullmesh ∈ {true, false}`) and both producer variants (`keep ∈ {false, true}`). -/
theorem d4_host_sound (fullmesh keep : Bool) (w : CellWrites) :
    SoundLaunch (hostLaunch fullmesh keep w) := by
  cases fullmesh
  · exact mapLaunch_sound HostPC.ring HostPC.ring? (fun _ => rfl) (RingConsumerSound.launch_sound keep w)
  · exact mapLaunch_sound HostPC.a2a HostPC.a2a? (fun _ => rfl) (A2AConsumerSound.launch_sound keep w)

/-- All-prefixes liveness (`CanCompleteFromEveryPrefix`) for the unified host-dispatched D4 launch
across both topologies and both producer variants (requires zero ring NVSHMEM trust assumptions). -/
theorem d4_host_can_complete (fullmesh keep : Bool) (w : CellWrites)
    {hostMem : DistState} (h : HostFirstCall hostMem) :
    CanCompleteFromEveryPrefix (hostLaunch fullmesh keep w) (hostInstalled fullmesh hostMem) := by
  cases fullmesh
  · obtain ⟨hst, hcz, _, _, hrsz⟩ :=
      RingConsumerComplete.ringInstalled_premises (keep := keep) (branchHostState Bool.false hostMem)
        (branchHostState_ring_start keep hostMem)
    exact mapLaunch_can_complete HostPC.ring HostPC.ring? (fun _ => rfl) (RingConsumerComplete.ring_can_complete hst hcz hrsz)
  · have hcc := (A2AConsumerComplete.a2a_completes_installed (keep := keep) (w := w)
      (A2AConsumerComplete.symmInstalled (branchHostState Bool.true hostMem))
      (by rw [symmInstalled_cell_counter]; exact h.counter 0)
      (by rw [symmInstalled_cell_counter]; exact h.counter 1)
      (by rw [symmInstalled_cell_ready]; exact h.ready 0)
      (by rw [symmInstalled_cell_ready]; exact h.ready 1)
      (branchHostState_a2a_start keep hostMem)
      (branchHostState_a2a_wordsZero h)).1
    exact mapLaunch_can_complete HostPC.a2a HostPC.a2a? (fun _ => rfl) hcc

/-- **A2A host-call branch (`fullmesh = true`):** full host install, `SoundLaunch`, `DRF`,
`¬ Fault`, `ImplementsAll` against `HostPost true`, `Completes`, and `CanCompleteFromEveryPrefix`
with ZERO A21/A22 trust assumptions (`#print_trust_assumptions`: `none`). -/
theorem d4_host_call_a2a (keep : Bool) (w : CellWrites)
    {hostMem : DistState} (h : HostFirstCall hostMem) :
    hostInstall Bool.true hostMem = .ok (hostInstalled Bool.true hostMem) ∧
    ImplementsAll (hostLaunch Bool.true keep w) (hostInstalled Bool.true hostMem) (HostPost Bool.true hostMem) ∧
    Completes (hostLaunch Bool.true keep w) (hostInstalled Bool.true hostMem) ∧
    CanCompleteFromEveryPrefix (hostLaunch Bool.true keep w) (hostInstalled Bool.true hostMem) := by
  let s1 := A2AConsumerComplete.symmInstalled (branchHostState Bool.true hostMem)
  obtain ⟨_, himp, hcomp⟩ := A2AConsumerImplements.a2a_implements_all_host (keep := keep) (w := w) s1
    (by rw [symmInstalled_cell_counter]; exact h.counter 0)
    (by rw [symmInstalled_cell_counter]; exact h.counter 1)
    (by rw [symmInstalled_cell_ready]; exact h.ready 0)
    (by rw [symmInstalled_cell_ready]; exact h.ready 1)
    (branchHostState_a2a_start keep hostMem)
    (branchHostState_a2a_wordsZero h)
  have hgv : A2AConsumerPayload.gv s1 = A2AConsumerPayload.gv hostMem :=
    funext fun r => funext fun i => by rw [symmInstalled_gv]; rfl
  have himp' : ImplementsAll (hostLaunch Bool.true keep w) (hostInstalled Bool.true hostMem) (HostPost Bool.true hostMem) := by
    refine mapLaunch_implements_all HostPC.a2a HostPC.a2a? (fun _ => rfl) himp ?_
    intro cfg _ hpost
    have hs1 : ∀ p r : Fin 2, cfg.mem.cell (A2AConsumerPayload.symAddr p r) =
        A2AConsumerPayload.fp16Cell
          (A2AConsumerPayload.gv hostMem r (2 * p) + A2AConsumerPayload.gv hostMem r (2 * p + 1)) := by
      intro p r; have := hpost.1 p r; rw [hgv] at this; exact this
    have hh1 : ∀ p : Fin 2, A2AConsumerPayload.hostSum cfg.mem p =
        Reference.output A2AConsumerPayload.hostOrder (A2AConsumerPayload.rowsOf hostMem) p (0, 0) := by
      intro p
      have := hpost.2 p
      unfold A2AConsumerPayload.rowsOf at this ⊢
      rw [hgv] at this
      exact this
    refine ⟨fun r => ?_, fun r => ?_, hs1, hh1⟩
    · change (hostOutputMem Bool.true cfg.mem).cell (RingConsumerFoot.outAddr r 0) = _
      rw [hostOutputMem_a2a_cell, hh1 r, ref_hostOrder_eq_canonOrder]
    · change fp16Val ((hostOutputMem Bool.true cfg.mem).cell (RingConsumerFoot.outAddr r 0)) = _
      rw [hostOutputMem_a2a_cell]
      exact (hh1 r).trans (ref_hostOrder_eq_canonOrder hostMem r)
  exact ⟨hostInstall_eq Bool.true h, himp', mapLaunch_completes HostPC.a2a HostPC.a2a? (fun _ => rfl) hcomp,
    d4_host_can_complete Bool.true keep w h⟩

/-- **Ring host-call branch (`fullmesh = false`):** full host install, `SoundLaunch`, `DRF`,
`¬ Fault`, `ImplementsAll` against `HostPost false`, `Completes`, and `CanCompleteFromEveryPrefix`
(carrying the signed ring assumptions A21 `d4_ring_signal_fence_cumulative` and
A22 `d4_ring_signal_wait_acquire`). -/
theorem d4_host_call_ring (keep : Bool) (w : CellWrites)
    {hostMem : DistState} (h : HostFirstCall hostMem)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    hostInstall Bool.false hostMem = .ok (hostInstalled Bool.false hostMem) ∧
    ImplementsAll (hostLaunch Bool.false keep w) (hostInstalled Bool.false hostMem) (HostPost Bool.false hostMem) ∧
    Completes (hostLaunch Bool.false keep w) (hostInstalled Bool.false hostMem) ∧
    CanCompleteFromEveryPrefix (hostLaunch Bool.false keep w) (hostInstalled Bool.false hostMem) := by
  let b := branchHostState Bool.false hostMem
  obtain ⟨_, himp, hcomp⟩ := RingConsumerImplements.ring_implements_all_host (keep := keep) (w := w) b
    h.counter h.ready h.symmSignal h.rsCounter
    (branchHostState_ring_start keep hostMem) fsrc wsrc
  have himp' : ImplementsAll (hostLaunch Bool.false keep w) (hostInstalled Bool.false hostMem) (HostPost Bool.false hostMem) := by
    refine mapLaunch_implements_all HostPC.ring HostPC.ring? (fun _ => rfl) himp ?_
    intro cfg _ ⟨hout, hring, hcanon⟩
    refine ⟨fun r => ?_, fun r => ?_, hout, hring⟩
    · change cfg.mem.cell (RingConsumerFoot.outAddr r 0) = _
      rw [hout r, RingConsumerImplements.ref_canonOrder_eq]
      rfl
    · change fp16Val (cfg.mem.cell (RingConsumerFoot.outAddr r 0)) = _
      exact hcanon r
  exact ⟨hostInstall_eq Bool.false h, himp', mapLaunch_completes HostPC.ring HostPC.ring? (fun _ => rfl) hcomp,
    d4_host_can_complete Bool.false keep w h⟩

/-- **Unified D4 host-call composition theorem (`d4_host_call_composed`):**
Models `run_moe_reduce_rs` / `reduce_topk_reduce_scatter_intra_node` (`moe_reduce_rs_fixed.py:792–796, 876–965`)
across BOTH topology branches (`fullmesh ∈ {true, false}`) and BOTH repaired producer variants
(`keep ∈ {false, true}`), from ONE shared first-call host state `hostMem`:
- Chained signed `SignalRegion.Reading.install` succeeds (`hostInstall`).
- Unconditional `SoundLaunch`, all-interleavings `DRF`, fault freedom `¬ Fault`.
- `ImplementsAll` against unified `HostPost fullmesh hostMem`.
- `Completes` (a race-free completed run exists) and `CanCompleteFromEveryPrefix`. -/
theorem d4_host_call_composed (fullmesh keep : Bool) (w : CellWrites)
    {hostMem : DistState} (h : HostFirstCall hostMem)
    (fsrc : fullmesh = Bool.false → Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : fullmesh = Bool.false → Assumption.d4_ring_signal_wait_acquire) :
    hostInstall fullmesh hostMem = .ok (hostInstalled fullmesh hostMem) ∧
    SoundLaunch (hostLaunch fullmesh keep w) ∧
    DRF (hostLaunch fullmesh keep w) (hostInstalled fullmesh hostMem) ∧
    (∀ sched f, Run (hostLaunch fullmesh keep w)
        ((hostLaunch fullmesh keep w).initial (hostInstalled fullmesh hostMem)) sched f →
      ¬ Fault (hostLaunch fullmesh keep w) f) ∧
    ImplementsAll (hostLaunch fullmesh keep w) (hostInstalled fullmesh hostMem) (HostPost fullmesh hostMem) ∧
    Completes (hostLaunch fullmesh keep w) (hostInstalled fullmesh hostMem) ∧
    CanCompleteFromEveryPrefix (hostLaunch fullmesh keep w) (hostInstalled fullmesh hostMem) := by
  cases fullmesh
  · obtain ⟨hinst, himp, hcomp, hcc⟩ := d4_host_call_ring keep w h (fsrc rfl) (wsrc rfl)
    exact ⟨hinst, himp.1.1, himp.1.2.1, himp.1.2.2, himp, hcomp, hcc⟩
  · obtain ⟨hinst, himp, hcomp, hcc⟩ := d4_host_call_a2a keep w h
    exact ⟨hinst, himp.1.1, himp.1.2.1, himp.1.2.2, himp, hcomp, hcc⟩

/-! ### Part 4: Exact A2A ↔ Ring Output Equivalence & Sequential Two-Phase Composition -/

/-- **Model-level postcondition agreement on completed runs:**
For ANY completed run `fA` of the A2A branch and ANY completed run `fR` of the Ring branch
starting from the exact same `hostMem` (`HostFirstCall hostMem`), with arbitrary producer
variants `keepA, keepR` and arbitrary `wA, wR`:
- A2A's post-kernel `torch.sum` (`hostSum fA.mem r`) equals Ring's direct `output[0]` reading.
- Their returned `out[0]` FP16 cells (`hostOutputMem`) are cell-for-cell identical.
- Both equal `Reference.output canonOrder (rowsOf hostMem) r (0, 0)`.

**Trust-assumption boundary:** `#print_trust_assumptions` prints `none` because the Ring
output comes from `vinv_run`, a model-level value invariant on completed runs. This theorem
is trust-free as a statement about model runs; its Ring side is meaningful for the kernel
only together with ring `DRF`, which carries A21 + A22 (`d4_host_call_ring`,
`d4_a2a_ring_agreement`). -/
theorem d4_a2a_ring_completed_runs_agree {keepA keepR : Bool} {wA wR : CellWrites}
    {hostMem : DistState} (h : HostFirstCall hostMem)
    {schedA schedR : Schedule} {fA fR : Config HostPC}
    (runA : Run (hostLaunch Bool.true keepA wA)
      ((hostLaunch Bool.true keepA wA).initial (hostInstalled Bool.true hostMem)) schedA fA)
    (doneA : Complete fA)
    (runR : Run (hostLaunch Bool.false keepR wR)
      ((hostLaunch Bool.false keepR wR).initial (hostInstalled Bool.false hostMem)) schedR fR)
    (doneR : Complete fR) :
    (∀ r : Fin 2, A2AConsumerPayload.hostSum fA.mem r =
      fp16Val (fR.mem.cell (RingConsumerFoot.outAddr r 0))) ∧
    (∀ r : Fin 2, (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr r 0) =
      (hostOutputMem Bool.false fR.mem).cell (RingConsumerFoot.outAddr r 0)) ∧
    (∀ r : Fin 2, A2AConsumerPayload.hostSum fA.mem r =
      Reference.output RingConsumerImplements.canonOrder (RingConsumerImplements.rowsOf hostMem) r (0, 0)) := by
  have ⟨_, himpA, _, _⟩ := d4_host_call_a2a keepA wA h
  have hpA := himpA.2 schedA fA runA doneA
  -- For Ring, use `vinv_run` directly so this theorem requires zero A21/A22 premises.
  rw [hostLaunch, if_neg Bool.false_ne_true, mapConfig_initial] at runR
  obtain ⟨cfgR, rfl, runR'⟩ := mapLaunch_run_bwd (f := HostPC.ring) (g := HostPC.ring?) (fun _ => rfl) runR
  have doneR' : Complete cfgR := (mapConfig_complete_iff HostPC.ring cfgR).mp doneR
  obtain ⟨hst, hcz, hrz, hsz, hrsz⟩ :=
    RingConsumerComplete.ringInstalled_premises (keep := keepR) (branchHostState Bool.false hostMem)
      (branchHostState_ring_start keepR hostMem)
  have hvR := RingConsumerImplements.vinv_run hst hcz hrsz
    (RingConsumerHist.readyClear_of_zero hrz) (RingConsumerHist.symmSignalClear_of_zero hsz) runR'
  have hgvR : RingConsumerImplements.gv (RingConsumerComplete.ringInstalled (branchHostState Bool.false hostMem)) =
      RingConsumerImplements.gv hostMem := by
    funext r i
    simp only [RingConsumerImplements.gv, RingConsumerComplete.ringInstalled,
      RingConsumerSound.rsCounterInstalled, RingConsumerSound.symmSignalInstalled]
    repeat rw [DistState.cell_putCell_ne _ (by simp [RingConsumerFoot.gemmAddr,
      RingConsumerSound.counterAddr, RingConsumerSound.readyAddr,
      RingConsumerSound.symmSignalAddr, RingConsumerSound.rsCounterAddr])]
    rfl
  have houtR : ∀ r : Fin 2, cfgR.mem.cell (RingConsumerFoot.outAddr r 0) =
      fp16Cell (Reference.output RingConsumerImplements.canonOrder (RingConsumerImplements.rowsOf hostMem) r (0, 0)) := by
    intro r
    have h1 := hvR.out r (by rw [doneR'.1 (RingConsumerCuts.ringAgent r 0)]; intro hc; exact hc)
    rw [h1, hgvR, RingConsumerImplements.ref_canonOrder_eq]
  have hsumA : ∀ r : Fin 2, A2AConsumerPayload.hostSum fA.mem r =
      Reference.output RingConsumerImplements.canonOrder (RingConsumerImplements.rowsOf hostMem) r (0, 0) := by
    intro r
    have := hpA.2.2.2 r
    rw [ref_hostOrder_eq_canonOrder] at this
    exact this
  refine ⟨fun r => ?_, fun r => ?_, hsumA⟩
  · change A2AConsumerPayload.hostSum fA.mem r = fp16Val (cfgR.mem.cell (RingConsumerFoot.outAddr r 0))
    rw [houtR r]
    exact hsumA r
  · change (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr r 0) =
      cfgR.mem.cell (RingConsumerFoot.outAddr r 0)
    rw [hpA.1 r, houtR r]

/-- **Full end-to-end A2A + Ring composed host-call agreement theorem (`d4_a2a_ring_agreement`):**
Combines BOTH consumers' full distributed judgments (`ImplementsAll`, `Completes`,
`CanCompleteFromEveryPrefix`) AND proves that ANY completed run of A2A and ANY completed
run of Ring on the exact same `hostMem` yield identical reduced scatter outputs (both
real FP16 values and physical FP16 `out[0]` cells). -/
theorem d4_a2a_ring_agreement (keepA keepR : Bool) (wA wR : CellWrites)
    {hostMem : DistState} (h : HostFirstCall hostMem)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (hostLaunch Bool.true keepA wA) (hostInstalled Bool.true hostMem) (HostPost Bool.true hostMem) ∧
    Completes (hostLaunch Bool.true keepA wA) (hostInstalled Bool.true hostMem) ∧
    CanCompleteFromEveryPrefix (hostLaunch Bool.true keepA wA) (hostInstalled Bool.true hostMem) ∧
    ImplementsAll (hostLaunch Bool.false keepR wR) (hostInstalled Bool.false hostMem) (HostPost Bool.false hostMem) ∧
    Completes (hostLaunch Bool.false keepR wR) (hostInstalled Bool.false hostMem) ∧
    CanCompleteFromEveryPrefix (hostLaunch Bool.false keepR wR) (hostInstalled Bool.false hostMem) ∧
    (∀ schedA fA schedR fR,
      Run (hostLaunch Bool.true keepA wA) ((hostLaunch Bool.true keepA wA).initial (hostInstalled Bool.true hostMem)) schedA fA →
      Complete fA →
      Run (hostLaunch Bool.false keepR wR) ((hostLaunch Bool.false keepR wR).initial (hostInstalled Bool.false hostMem)) schedR fR →
      Complete fR →
      (∀ r : Fin 2, A2AConsumerPayload.hostSum fA.mem r =
        fp16Val (fR.mem.cell (RingConsumerFoot.outAddr r 0))) ∧
      (∀ r : Fin 2, (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr r 0) =
        (hostOutputMem Bool.false fR.mem).cell (RingConsumerFoot.outAddr r 0))) := by
  obtain ⟨_, himpA, hcompA, hccA⟩ := d4_host_call_a2a keepA wA h
  obtain ⟨_, himpR, hcompR, hccR⟩ := d4_host_call_ring keepR wR h fsrc wsrc
  refine ⟨himpA, hcompA, hccA, himpR, hcompR, hccR, fun _ _ _ _ runA doneA runR doneR => ?_⟩
  obtain ⟨h1, h2, _⟩ := d4_a2a_ring_completed_runs_agree h runA doneA runR doneR
  exact ⟨h1, h2⟩

/-- Model-only assumed host reset between Phase 1 (completed A2A call) and Phase 2 (Ring call)
under an external quiescent boundary: re-zeros `counter`, `ready`, `symm_barrier`,
`symm_signal`, `rs_counter`, and the four A14 handoff words (`entryW 0`, `entryW 1`,
`exitW 0`, `exitW 1`), leaving Phase 1's `gemm_out` cells untouched in place.
In `moe_reduce_rs_fixed.py:924–929`, the host clears per call only `gemm_done_flag` (the moved
`ready` reset), `symm_barrier`, and `rs_counter`; `symm_signal`, `counter`, and the four
handoff words have no source per-call clear counterpart. -/
def reinitForRing (m : DistState) : DistState where
  numRanks := 2
  cell q :=
    if q.region = "counter" ∨ q.region = "ready" ∨ q.region = "symm_barrier" ∨
       q.region = "symm_signal" ∨ q.region = "rs_counter" then
      .of .int 0
    else if q = A2AConsumerWords.entryW 0 ∨ q = A2AConsumerWords.entryW 1 ∨
            q = A2AConsumerWords.exitW 0 ∨ q = A2AConsumerWords.exitW 1 then
      .of .nat 0
    else
      m.cell q
  context := m.context

private theorem reinitForRing_firstCall (m : DistState) : HostFirstCall (reinitForRing m) where
  ranks := rfl
  counter r := by fin_cases r <;> rfl
  ready r := by fin_cases r <;> rfl
  symmBarrier q i := by fin_cases q <;> fin_cases i <;> rfl
  symmSignal r seg := by fin_cases r <;> fin_cases seg <;> rfl
  rsCounter r seg := by fin_cases r <;> fin_cases seg <;> rfl
  handoff r := by
    fin_cases r <;> constructor <;>
      simp [reinitForRing, A2AConsumerWords.entryW, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta]

private theorem reinitForRing_gemm (m : DistState) (r i : Nat) :
    (reinitForRing m).cell (RingConsumerFoot.gemmAddr r i) = m.cell (RingConsumerFoot.gemmAddr r i) := by
  have h1 : (RingConsumerFoot.gemmAddr r i).region ≠ "counter" := by simp [RingConsumerFoot.gemmAddr]
  have h2 : (RingConsumerFoot.gemmAddr r i).region ≠ "ready" := by simp [RingConsumerFoot.gemmAddr]
  have h3 : (RingConsumerFoot.gemmAddr r i).region ≠ "symm_barrier" := by simp [RingConsumerFoot.gemmAddr]
  have h4 : (RingConsumerFoot.gemmAddr r i).region ≠ "symm_signal" := by simp [RingConsumerFoot.gemmAddr]
  have h5 : (RingConsumerFoot.gemmAddr r i).region ≠ "rs_counter" := by simp [RingConsumerFoot.gemmAddr]
  have h6 : RingConsumerFoot.gemmAddr r i ≠ A2AConsumerWords.entryW 0 := by
    intro e; have := congrArg Addr.region e
    simp [RingConsumerFoot.gemmAddr, A2AConsumerWords.entryW, Frontend.RegionHandoff.perCta] at this
  have h7 : RingConsumerFoot.gemmAddr r i ≠ A2AConsumerWords.entryW 1 := by
    intro e; have := congrArg Addr.region e
    simp [RingConsumerFoot.gemmAddr, A2AConsumerWords.entryW, Frontend.RegionHandoff.perCta] at this
  have h8 : RingConsumerFoot.gemmAddr r i ≠ A2AConsumerWords.exitW 0 := by
    intro e; have := congrArg Addr.region e
    simp [RingConsumerFoot.gemmAddr, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta] at this
  have h9 : RingConsumerFoot.gemmAddr r i ≠ A2AConsumerWords.exitW 1 := by
    intro e; have := congrArg Addr.region e
    simp [RingConsumerFoot.gemmAddr, A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta] at this
  simp [reinitForRing, h1, h2, h3, h4, h5, h6, h7, h8, h9]

/-- **Model-only sequential two-phase scenario (`d4_sequential_a2a_then_ring_reinit`):**
Starting from `hostMem`:
1. Phase 1 (`hostLaunch true keepA wA`) runs to any completed state `fA`, preserving every
   `gemm_out` cell unchanged (`VInv.gemm`) and yielding `a2aOut := hostOutputMem true fA.mem`.
2. Under an assumed external quiescent host reset (`reinitForRing fA.mem`), re-zeroing
   `counter`, `ready`, `symm_barrier`, `symm_signal`, `rs_counter`, and the four A14 handoff
   words re-establishes `HostFirstCall` on `fA.mem`'s preserved `gemm_out` cells (no fresh
   GEMM copy needed).
3. Phase 2 (`hostLaunch false keepR wR`) starts from `hostInstalled false (reinitForRing fA.mem)`,
   satisfies `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix`, and on every
   completed run `fR` its direct `outAddr r 0` FP16 cell is **cell-for-cell equal** to
   Phase 1's `a2aOut.cell (outAddr r 0)` and `Reference.output canonOrder (rowsOf hostMem)`.

**Model-only scenario (does NOT occur in `moe_reduce_rs_fixed.py` and does NOT prove `#1274`):**
This is strictly a model-only scenario for two reasons:
1. `has_fullmesh_nvlink` is fixed for a node, so an A2A call followed by a Ring call on one
   context does not occur in `moe_reduce_rs_fixed.py`.
2. `reinitForRing` re-zeros `counter`, `ready`, `symm_barrier`, `symm_signal`, `rs_counter`,
   and the four A14 handoff words (`entryW 0`, `entryW 1`, `exitW 0`, `exitW 1`). The fixed
   host clears per call only `gemm_done_flag` (the moved `ready` reset), `symm_barrier`, and
   `rs_counter` (`moe_reduce_rs_fixed.py:924–929`); `symm_signal`, `counter`, and the four
   handoff words have no source per-call clear counterpart. The re-zero is therefore an
   assumed host reset — the `#1274` cross-call reuse question (A17/A18) — not a source-level
   reuse proof. -/
theorem d4_sequential_a2a_then_ring_reinit (keepA keepR : Bool) (wA wR : CellWrites)
    {hostMem : DistState} (h : HostFirstCall hostMem)
    {schedA : Schedule} {fA : Config HostPC}
    (runA : Run (hostLaunch Bool.true keepA wA)
      ((hostLaunch Bool.true keepA wA).initial (hostInstalled Bool.true hostMem)) schedA fA)
    (doneA : Complete fA)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    let mid := reinitForRing fA.mem
    (∀ r i : Nat, fA.mem.cell (RingConsumerFoot.gemmAddr r i) = hostMem.cell (RingConsumerFoot.gemmAddr r i)) ∧
    hostInstall Bool.false mid = .ok (hostInstalled Bool.false mid) ∧
    ImplementsAll (hostLaunch Bool.false keepR wR) (hostInstalled Bool.false mid) (HostPost Bool.false hostMem) ∧
    Completes (hostLaunch Bool.false keepR wR) (hostInstalled Bool.false mid) ∧
    CanCompleteFromEveryPrefix (hostLaunch Bool.false keepR wR) (hostInstalled Bool.false mid) ∧
    (∀ schedR fR,
      Run (hostLaunch Bool.false keepR wR) ((hostLaunch Bool.false keepR wR).initial (hostInstalled Bool.false mid)) schedR fR →
      Complete fR →
      ∀ r : Fin 2, (hostOutputMem Bool.false fR.mem).cell (RingConsumerFoot.outAddr r 0) =
        (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr r 0)) := by
  intro mid
  -- Phase 1 preserves `gemm_out` via A2A's `VInv.gemm`.
  have runA_raw := runA
  rw [hostLaunch, if_pos rfl, mapConfig_initial] at runA_raw
  obtain ⟨cfgA, rfl, runA'⟩ := mapLaunch_run_bwd (f := HostPC.a2a) (g := HostPC.a2a?) (fun _ => rfl) runA_raw
  have hmid_fc : HostFirstCall mid := reinitForRing_firstCall cfgA.mem
  have hgemmA : ∀ r i : Nat, cfgA.mem.cell (RingConsumerFoot.gemmAddr r i) =
      hostMem.cell (RingConsumerFoot.gemmAddr r i) := by
    intro r i
    let s1 := A2AConsumerComplete.symmInstalled (branchHostState Bool.true hostMem)
    have hcz : A2AConsumerCounter.CounterZero (A2AConsumerComplete.installed s1) := by
      intro r0
      have h0 := (A2AConsumerCounter.counterZero_install s1
        (by rw [symmInstalled_cell_counter]; exact h.counter 0)
        (by rw [symmInstalled_cell_counter]; exact h.counter 1)).2 r0
      simp only [A2AConsumerComplete.installed]
      rw [DistState.cell_putCell_ne _ (by fin_cases r0 <;> simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
          DistState.cell_putCell_ne _ (by fin_cases r0 <;> simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr])]
      exact h0
    have hrc : A2AConsumerHist.ReadyClear (A2AConsumerComplete.installed s1) := by
      intro r0
      fin_cases r0
      · simp [A2AConsumerComplete.installed, A2AConsumer.readyAddr, DistState.cell_putCell_ne]
      · simp [A2AConsumerComplete.installed, A2AConsumer.readyAddr, DistState.cell_putCell]
    have hstA : ∀ x : A2AConsumerSound.Who,
        A2AConsumerGuards.Inv keepA x (A2AConsumerSound.startOf x)
          ((A2AConsumerComplete.installed s1).view x.agent) := by
      intro x
      have m := A2AConsumerGuards.inv_memFree keepA x (A2AConsumerSound.startOf x)
      exact m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
        (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
        (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
        (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
          (branchHostState_a2a_start keepA hostMem x))))
    have hvA := A2AConsumerPayload.vinv_run hstA hcz hrc runA'
    have hg := hvA.gemm r i
    change cfgA.mem.cell (A2AConsumerPayload.gemmAddr r i) = _
    rw [hg]
    simp only [A2AConsumerComplete.installed, s1, A2AConsumerComplete.symmInstalled]
    repeat rw [DistState.cell_putCell_ne _ (by simp [A2AConsumerPayload.gemmAddr,
      A2AConsumerCounter.counterAddr, A2AConsumer.readyAddr, A2AConsumerRun.symmBarrier])]
    rfl
  have hmid_gv : RingConsumerImplements.gv mid = RingConsumerImplements.gv hostMem := by
    funext r i
    unfold RingConsumerImplements.gv
    change fp16Val ((reinitForRing cfgA.mem).cell (RingConsumerFoot.gemmAddr r i)) = _
    rw [reinitForRing_gemm, hgemmA]
  have hpost_eq : HostPost Bool.false mid = HostPost Bool.false hostMem := by
    funext cfg
    unfold HostPost RingConsumerImplements.rowsOf
    simp only [Bool.false_eq_true, ↓reduceIte, hmid_gv]
  obtain ⟨hinstR, himpR, hcompR, hccR⟩ := d4_host_call_ring keepR wR hmid_fc fsrc wsrc
  rw [hpost_eq] at himpR
  obtain ⟨_, himpA, _, _⟩ := d4_host_call_a2a keepA wA h
  have hpA := himpA.2 schedA (mapConfig HostPC.a2a cfgA) runA doneA
  refine ⟨hgemmA, hinstR, himpR, hcompR, hccR, fun schedR fR runR doneR r => ?_⟩
  have hpR := himpR.2 schedR fR runR doneR
  rw [hpR.1 r, hpA.1 r]

/-! ### Part 5: Must-Fail Negative Controls -/

/-- Negative 1a (host initialization violation, unrepaired `moe_reduce_rs.py:920` before `:945`):
if `ready[0]` still holds a stale `.of .int 1` from a prior invocation, `hostInstall` does NOT
produce `hostInstalled` on either branch (installing `.of .int 1` yields `.of .nat 1 ≠ .of .nat 0`). -/
theorem stale_ready_breaks_host_install (fullmesh : Bool) {hostMem : DistState}
    (h : HostFirstCall hostMem) :
    let staleMem := hostMem.putCell (RingConsumerSound.readyAddr 0) (.of .int 1)
    hostInstall fullmesh staleMem ≠ .ok (hostInstalled fullmesh staleMem) := by
  intro staleMem heq
  cases fullmesh
  · -- Ring branch: `ringHostInstall` installs `ready[0] := .of .nat 1`, whereas `ringInstalled` sets `.of .nat 0`.
    have hcell : ∀ st, RingConsumerComplete.ringHostInstall (branchHostState Bool.false staleMem) = .ok st →
        st.cell (RingConsumerSound.readyAddr 0) = .of .nat 1 := by
      intro st hst
      let b := branchHostState Bool.false staleMem
      let t1 := (b.putCell (RingConsumerSound.counterAddr 0) (.of .nat 0)).putCell
        (RingConsumerSound.counterAddr 1) (.of .nat 0)
      have h1 : ((Frontend.SignalRegion.Reading.int32.install "counter" b (RingConsumerSound.counterAddr 0)).bind fun s0 =>
          Frontend.SignalRegion.Reading.int32.install "counter" s0 (RingConsumerSound.counterAddr 1)) = .ok t1 :=
        (A2AConsumerCounter.counterZero_install b
          (by simp [b, branchHostState, staleMem, RingConsumerSound.readyAddr]; exact h.counter 0)
          (by simp [b, branchHostState, staleMem, RingConsumerSound.readyAddr]; exact h.counter 1)).1
      have hr0 : t1.cell (RingConsumerSound.readyAddr 0) = .of .int 1 := by
        simp [t1, b, branchHostState, staleMem, DistState.cell_putCell_ne, DistState.cell_putCell,
          RingConsumerSound.counterAddr, RingConsumerSound.readyAddr]
      have hr1 : t1.cell (RingConsumerSound.readyAddr 1) = .of .int 0 := by
        simp [t1, b, branchHostState, staleMem, DistState.cell_putCell_ne,
          RingConsumerSound.counterAddr, RingConsumerSound.readyAddr]
        exact h.ready 1
      let t2 := (t1.putCell (RingConsumerSound.readyAddr 0) (.of .nat 1)).putCell
        (RingConsumerSound.readyAddr 1) (.of .nat 0)
      have h2 : ((Frontend.SignalRegion.Reading.int32.install "ready" t1 (RingConsumerSound.readyAddr 0)).bind fun s2 =>
          Frontend.SignalRegion.Reading.int32.install "ready" s2 (RingConsumerSound.readyAddr 1)) = .ok t2 := by
        have hi0 : Frontend.SignalRegion.Reading.int32.install "ready" t1 (RingConsumerSound.readyAddr 0) =
            .ok (t1.putCell (RingConsumerSound.readyAddr 0) (.of .nat 1)) := by
          unfold Frontend.SignalRegion.Reading.install; rw [hr0]; rfl
        have hi1 : Frontend.SignalRegion.Reading.int32.install "ready"
            (t1.putCell (RingConsumerSound.readyAddr 0) (.of .nat 1)) (RingConsumerSound.readyAddr 1) = .ok t2 := by
          unfold Frontend.SignalRegion.Reading.install
          rw [DistState.cell_putCell_ne _ (by simp [RingConsumerSound.readyAddr]), hr1]; rfl
        rw [hi0]; exact hi1
      have hsym : ∀ r seg : Fin 2, t2.cell (RingConsumerSound.symmSignalAddr r seg) = .of .int 0 := fun r seg => by
        have hbase := h.symmSignal r seg
        fin_cases r <;> fin_cases seg <;>
          simpa [t2, t1, b, branchHostState, staleMem, DistState.cell_putCell_ne,
            RingConsumerSound.counterAddr, RingConsumerSound.readyAddr, RingConsumerSound.symmSignalAddr] using hbase
      have h3 := (RingConsumerSound.symmSignalZero_install t2 hsym).1
      have hrs : ∀ r seg : Fin 2, (RingConsumerSound.symmSignalInstalled t2).cell (RingConsumerSound.rsCounterAddr r seg) = .of .int 0 := fun r seg => by
        have hbase := h.rsCounter r seg
        fin_cases r <;> fin_cases seg <;>
          simpa [RingConsumerSound.symmSignalInstalled, t2, t1, b, branchHostState, staleMem, DistState.cell_putCell_ne,
            RingConsumerSound.counterAddr, RingConsumerSound.readyAddr, RingConsumerSound.symmSignalAddr, RingConsumerSound.rsCounterAddr] using hbase
      have h4 := (RingConsumerSound.rsCounterZero_install (RingConsumerSound.symmSignalInstalled t2) hrs).1
      have bind_ok : ∀ {α β : Type} (x : α) (f : α → Except String β),
          (Except.ok x : Except String α).bind f = f x := fun _ _ => rfl
      unfold RingConsumerComplete.ringHostInstall at hst
      rw [h1, bind_ok, h2, bind_ok, h3, bind_ok, h4] at hst
      cases Option.some.inj (congrArg Except.toOption hst)
      simp [RingConsumerSound.rsCounterInstalled, RingConsumerSound.symmSignalInstalled, t2,
        DistState.cell_putCell_ne, DistState.cell_putCell,
        RingConsumerSound.rsCounterAddr, RingConsumerSound.symmSignalAddr, RingConsumerSound.readyAddr]
    have h1 := hcell _ heq
    have h0 : (hostInstalled Bool.false staleMem).cell (RingConsumerSound.readyAddr 0) = .of .nat 0 := by
      simp [hostInstalled, RingConsumerComplete.ringInstalled,
        RingConsumerSound.rsCounterInstalled, RingConsumerSound.symmSignalInstalled,
        DistState.cell_putCell_ne, DistState.cell_putCell,
        RingConsumerSound.rsCounterAddr, RingConsumerSound.symmSignalAddr, RingConsumerSound.readyAddr]
    rw [h0] at h1
    cases h1
  · -- A2A branch: `a2aHostInstall` installs `ready[0] := .of .nat 1`, whereas `installed` sets `.of .nat 0`.
    have hcell : ∀ st, a2aHostInstall (branchHostState Bool.true staleMem) = .ok st →
        st.cell (A2AConsumer.readyAddr 0) = .of .nat 1 := by
      intro st hst
      let b := branchHostState Bool.true staleMem
      let s1 := A2AConsumerComplete.symmInstalled b
      have h1 := (A2AConsumerComplete.symmZero_install b (fun q i => by
        simp [b, branchHostState, staleMem, DistState.cell_putCell_ne,
          A2AConsumerRun.symmBarrier, RingConsumerSound.readyAddr]
        exact h.symmBarrier q i)).1
      have hc0 : s1.cell (A2AConsumerCounter.counterAddr 0) = .of .int 0 := by
        rw [symmInstalled_cell_counter]
        simp [b, branchHostState, staleMem, DistState.cell_putCell_ne,
          A2AConsumerCounter.counterAddr, RingConsumerSound.readyAddr]
        exact h.counter 0
      have hc1 : s1.cell (A2AConsumerCounter.counterAddr 1) = .of .int 0 := by
        rw [symmInstalled_cell_counter]
        simp [b, branchHostState, staleMem, DistState.cell_putCell_ne,
          A2AConsumerCounter.counterAddr, RingConsumerSound.readyAddr]
        exact h.counter 1
      have h2 := (A2AConsumerCounter.counterZero_install s1 hc0 hc1).1
      let t := (s1.putCell (A2AConsumerCounter.counterAddr 0) (.of .nat 0)).putCell
        (A2AConsumerCounter.counterAddr 1) (.of .nat 0)
      have hr0 : t.cell (A2AConsumer.readyAddr 0) = .of .int 1 := by
        rw [DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
            DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
            symmInstalled_cell_ready]
        simp [b, branchHostState, staleMem, DistState.cell_putCell, A2AConsumer.readyAddr, RingConsumerSound.readyAddr]
      have hr1 : t.cell (A2AConsumer.readyAddr 1) = .of .int 0 := by
        rw [DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
            DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr, A2AConsumerCounter.counterAddr]),
            symmInstalled_cell_ready]
        simp [b, branchHostState, staleMem, DistState.cell_putCell_ne, A2AConsumer.readyAddr, RingConsumerSound.readyAddr]
        exact h.ready 1
      have hi0 : Frontend.SignalRegion.Reading.int32.install "ready" t (A2AConsumer.readyAddr 0) =
          .ok (t.putCell (A2AConsumer.readyAddr 0) (.of .nat 1)) := by
        unfold Frontend.SignalRegion.Reading.install; rw [hr0]; rfl
      have hi1 : Frontend.SignalRegion.Reading.int32.install "ready"
          (t.putCell (A2AConsumer.readyAddr 0) (.of .nat 1)) (A2AConsumer.readyAddr 1) =
          .ok ((t.putCell (A2AConsumer.readyAddr 0) (.of .nat 1)).putCell (A2AConsumer.readyAddr 1) (.of .nat 0)) := by
        unfold Frontend.SignalRegion.Reading.install
        rw [DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr]), hr1]; rfl
      have bind_ok : ∀ {α β : Type} (x : α) (f : α → Except String β),
          (Except.ok x : Except String α).bind f = f x := fun _ _ => rfl
      unfold a2aHostInstall at hst
      rw [h1, bind_ok, h2, bind_ok, hi0, bind_ok, hi1] at hst
      cases Option.some.inj (congrArg Except.toOption hst)
      simp [DistState.cell_putCell_ne, DistState.cell_putCell, A2AConsumer.readyAddr]
    have h1 := hcell _ heq
    have h0 : (hostInstalled Bool.true staleMem).cell (A2AConsumer.readyAddr 0) = .of .nat 0 := by
      simp [hostInstalled, A2AConsumerComplete.installed, DistState.cell_putCell_ne,
        DistState.cell_putCell, A2AConsumer.readyAddr]
    rw [h0] at h1
    cases h1

/-- Helper: a single `.segment` occurrence with no later occurrence of the same agent has zero
outgoing `HB` edges. -/
private theorem not_hb_from_last_seg {P : Type} {l : Launch P} {h : History} {p : Addr}
    {i j : Nat} {a : Agent} {R W : Set Addr}
    (hi : h[i]? = some (.segment a R W))
    (hnoLater : ∀ k, i < k → ∀ y, h[k]? = some y → y.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hb
  have hstep : ∀ k, DirectHB l h p i k → False := by
    intro k ⟨x, y, hx, hy, hlt, hedge⟩
    rw [hi] at hx; cases Option.some.inj hx
    rcases hedge with ⟨a', ha1, ha2⟩ | hre | ⟨_, _, hev, _⟩ | ⟨_, _, _, _, hev, _⟩ | hce | hbc | hqc
    · simp [Occurrence.program?] at ha1; subst ha1
      exact hnoLater k hlt y hy ha2
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, -⟩ := hre
      simp [hi, Occurrence.event?] at hsrc
    · simp [Occurrence.event?] at hev
    · simp [Occurrence.event?] at hev
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, -⟩ := hce
      simp [hi, Occurrence.event?] at hsrc
    · obtain ⟨_, _, _, _, _, _, hsrc, -⟩ := hbc
      rw [hi] at hsrc; cases hsrc
    · obtain ⟨_, _, _, _, _, _, _, _, hsrc, -⟩ := hqc
      rw [hi] at hsrc; cases hsrc
  have hwalk : ∀ m, Relation.TransGen (DirectHB l h p) i m → False := by
    intro m hm
    induction hm using Relation.TransGen.head_induction_on with
    | single d => exact hstep _ d
    | head d _ _ => exact hstep _ d
  exact hwalk j hb

/-- **Negative 1b (compiled A2A stale-flag race, `¬ DRF`):**
Starting the compiled A2A host launch (`hostLaunch true keep w`) with a stale ready flag
`ready[0] = .of .nat 1` (the exact state produced by installing unrepaired `:920`-before-`:945`
`ready[0] = .of .int 1`) and `input[0] = .of .int 0`, `symm[0, 0] = .of .int 0` admits a 4-step
run (`cta0` start → `cta0` readyWait fires early → `cta0` reads `input[0]` and scatters →
`prod00` writes `input[0]`) with a concrete `DataRace` on `inAddr 0 0`, proving `¬ DRF`. -/
theorem stale_ready_a2a_not_drf (keep : Bool) (w : CellWrites)
    {hostMem : DistState}
    (hin0 : hostMem.cell (A2AConsumerPayload.inAddr 0 0) = .of .int 0)
    (hsym0 : hostMem.cell (A2AConsumerPayload.symAddr 0 0) = .of .int 0) :
    let staleInit := (hostInstalled Bool.true hostMem).putCell (A2AConsumer.readyAddr 0) (.of .nat 1)
    ¬ DRF (hostLaunch Bool.true keep w) staleInit := by
  intro staleInit
  apply mapLaunch_not_drf HostPC.a2a HostPC.a2a? (fun _ => rfl)
  intro hdrf
  let L := A2AConsumerSound.launch keep w
  let s0 := L.initial staleInit
  have hInv_init : ∀ x : A2AConsumerSound.Who,
      A2AConsumerGuards.Inv keep x (A2AConsumerSound.startOf x) (staleInit.view x.agent) := by
    intro x
    have m := A2AConsumerGuards.inv_memFree keep x (A2AConsumerSound.startOf x)
    exact m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
        (branchHostState_a2a_start keep hostMem x)))))
  have hnoInit0 : ∀ x ∈ s0.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    simp [s0, Launch.initial]
  have hpc_cta0 : s0.pc (A2AConsumerLaunch.ctaAgent 0) = some (.ready (.cta .start)) := by
    simp [s0, Launch.initial, L, A2AConsumerSound.launch, A2AConsumerSound.who?,
      A2AConsumerLaunch.ctaAgent, A2AConsumerSound.startOf]
  have hpc_prod00 : s0.pc (A2AConsumerProducer.prodAgent 0 0) = some (.ready (.prod .start)) := by
    simp [s0, Launch.initial, L, A2AConsumerSound.launch, A2AConsumerSound.who?,
      A2AConsumerProducer.prodAgent, A2AConsumerSound.startOf]
  -- Step 1: ctaAgent 0 runs `.cta .start` (pure segment `codeA`).
  obtain ⟨m1, hrun1⟩ := A2AConsumerProgress.seg_run_some keep (.cta 0) (.cta .start) s0.mem (hInv_init (.cta 0))
  have hacc1 : ∀ q ∈ ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start)).reads s0.mem ∪
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start)).writes s0.mem,
      AccessibleAt L.symm (A2AConsumerLaunch.ctaAgent 0) q ∧ ¬ InFlight s0.trace q := by
    have hprog : L.program (A2AConsumerLaunch.ctaAgent 0) = (A2AConsumerSound.stagesOf keep (.cta 0)).program :=
      A2AConsumerSound.launch_program keep w (.cta 0)
    rw [hprog]
    exact A2AConsumerProgress.seg_access keep w (.cta 0) (.cta .start) s0 (hInv_init (.cta 0)) hnoInit0
  have hst1 : step L s0 (.agent (A2AConsumerLaunch.ctaAgent 0))
      { s0 with
        mem := m1
        history := s0.history ++ [.segment (A2AConsumerLaunch.ctaAgent 0)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start) |>.reads s0.mem)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start) |>.writes s0.mem)]
        pc := Function.update s0.pc (A2AConsumerLaunch.ctaAgent 0)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).next (.cta .start) s0.mem).cursor } :=
    .segment hpc_cta0 rfl (by rw [show A2AConsumerLaunch.ctaAgent 0 = (A2AConsumerSound.Who.cta 0).agent from rfl,
      A2AConsumerSound.launch_program]; rfl) hacc1
      (by rw [show A2AConsumerLaunch.ctaAgent 0 = (A2AConsumerSound.Who.cta 0).agent from rfl,
        A2AConsumerSound.launch_program]; exact hrun1)
  set s1 : Config A2AConsumerSound.PC := { s0 with
    mem := m1
    history := s0.history ++ [Occurrence.segment (A2AConsumerLaunch.ctaAgent 0)
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start) |>.reads s0.mem)
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start) |>.writes s0.mem)]
    pc := Function.update s0.pc (A2AConsumerLaunch.ctaAgent 0)
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).next (.cta .start) s0.mem).cursor }
  have hu1 := A2AConsumerSound.uinv_step (A2AConsumerSound.uinv_init keep w staleInit) hst1
  have hg1 := A2AConsumerGuards.ginv_step (A2AConsumerSound.uinv_init keep w staleInit)
    (A2AConsumerGuards.ginv_init keep w staleInit hInv_init) hst1
  have hm1_eq : ∀ q : Addr, m1.cell q = staleInit.cell q := fun q =>
    A2AConsumerPayload.seg_keep (hInv_init (.cta 0)) hrun1 rfl
  have hnx1 : (L.program (A2AConsumerLaunch.ctaAgent 0)).next (.cta .start) s0.mem =
      A2AConsumerLaunch.fixedNext ((A2AConsumerSound.stagesOf keep (.cta 0)).cont (.cta .start))
        (A2AConsumerSound.grpOf keep (.cta 0) (.cta .start)) := by
    rw [show A2AConsumerLaunch.ctaAgent 0 = (A2AConsumerSound.Who.cta 0).agent from rfl, A2AConsumerSound.launch_program]
    exact (A2AConsumerSound.stagesOf_good keep (.cta 0)).next (.cta .start) s0.mem
      (A2AConsumerGuards.inv_guard (hInv_init (.cta 0)))
  have hpc1_cta0 : s1.pc (A2AConsumerLaunch.ctaAgent 0) =
      some (.waiting ⟨A2AConsumerLaunch.ctaAgent 0, A2AConsumer.readyWait 0, .noValue⟩ []
        ((A2AConsumerSound.stagesOf keep (.cta 0)).cont (.cta .start))) := by
    simp [s1, hnx1, A2AConsumerLaunch.fixedNext, Next.cursor, A2AConsumerSound.grpOf,
      A2AConsumerSound.PC.cta?, A2AConsumerLaunch.cpcGroup, A2AConsumerLaunch.oneEvent]
  -- Step 2: ctaAgent 0 fires readyWait immediately because staleInit has ready[0] = .of .nat 1!
  have hrdy1 : (s1.mem.cell (A2AConsumer.readyAddr 0)).readAs .nat = some 1 := by
    change (m1.cell (A2AConsumer.readyAddr 0)).readAs .nat = some 1
    rw [hm1_eq]
    simp [staleInit, DistState.cell_putCell]
  have hnoInit1 : ∀ x ∈ s1.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t
    have hx' : x = .segment (A2AConsumerLaunch.ctaAgent 0)
        (((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start)).reads s0.mem)
        (((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start)).writes s0.mem) := by
      simpa [s1, s0, Launch.initial] using hx
    subst hx'; simp [Occurrence.event?]
  have hfire2 : Fire L s1.toMachine ⟨A2AConsumerLaunch.ctaAgent 0, A2AConsumer.readyWait 0, .noValue⟩
      s1.mem s1.pending (some (.of .nat 1)) :=
    .wait (A2AConsumerLaunch.ctaAgent 0) (.word (A2AConsumer.readyAddr 0)) .eq 1 (.atomic .gpu .acquire) 1 hrdy1 rfl
  have hacc2 : (A2AConsumer.readyWait 0).AccessibleBy L.symm (A2AConsumerLaunch.ctaAgent 0) := by
    intro kind p mode hmem
    simp [A2AConsumer.readyWait, Event.accesses] at hmem
    rcases hmem with ⟨_, rfl, _⟩
    exact ⟨trivial, Or.inl rfl⟩
  have hnpf2 : ¬ PendingFence s1.toMachine ⟨A2AConsumerLaunch.ctaAgent 0, A2AConsumer.readyWait 0, .noValue⟩ := by
    rintro (⟨_, ho, -⟩ | ⟨-, _, ho, -⟩) <;> (change _ ∈ s1.pending at ho; simp [s1, s0, Launch.initial] at ho)
  have hfg2 : FireGroup L (A2AConsumerLaunch.ctaAgent 0) s1.toMachine
      [⟨A2AConsumerLaunch.ctaAgent 0, A2AConsumer.readyWait 0, .noValue⟩]
      { mem := s1.mem
        history := s1.history ++ [.issued (A2AConsumerLaunch.ctaAgent 0) ⟨A2AConsumerLaunch.ctaAgent 0, A2AConsumer.readyWait 0, .noValue⟩]
        pending := s1.pending } [some (.of .nat 1)] :=
    .cons hacc2 (fun _ q _ _ => A2AConsumerProgress.not_inFlight_of_noInit hnoInit1 q) hnpf2 hfire2 (.nil _)
  have hst2 : step L s1 (.agent (A2AConsumerLaunch.ctaAgent 0))
      { s1 with
        history := s1.history ++ [.issued (A2AConsumerLaunch.ctaAgent 0) ⟨A2AConsumerLaunch.ctaAgent 0, A2AConsumer.readyWait 0, .noValue⟩]
        pc := Function.update s1.pc (A2AConsumerLaunch.ctaAgent 0)
          (some (.ready (((A2AConsumerSound.stagesOf keep (.cta 0)).cont (.cta .start)) [some (.of .nat 1)]))) } :=
    .fire hpc1_cta0 (by intro e he; simp only [List.mem_singleton] at he; subst he; exact A2AConsumerSound.within_refl _) hfg2
  set s2 : Config A2AConsumerSound.PC := { s1 with
    history := s1.history ++ [.issued (A2AConsumerLaunch.ctaAgent 0) ⟨A2AConsumerLaunch.ctaAgent 0, A2AConsumer.readyWait 0, .noValue⟩]
    pc := Function.update s1.pc (A2AConsumerLaunch.ctaAgent 0)
      (some (.ready (((A2AConsumerSound.stagesOf keep (.cta 0)).cont (.cta .start)) [some (.of .nat 1)]))) }
  have hu2 := A2AConsumerSound.uinv_step hu1 hst2
  have hg2 := A2AConsumerGuards.ginv_step hu1 hg1 hst2
  have hpc2_cta0 : s2.pc (A2AConsumerLaunch.ctaAgent 0) = some (.ready (.cta .afterReady)) := by
    simp only [s2, Function.update_self]; rfl
  have hInv2_cta0 : A2AConsumerGuards.Inv keep (.cta 0) (.cta .afterReady) (s2.mem.view (A2AConsumerLaunch.ctaAgent 0)) := by
    have := hg2 (.cta 0)
    change match s2.pc (A2AConsumerLaunch.ctaAgent 0) with | _ => _ at this
    rw [hpc2_cta0] at this
    exact this.resolve_right (by intro hc; cases hc)
  have hnoInit2 : ∀ x ∈ s2.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t
    simp only [s2, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hnoInit1 x hx a t
    · simp [Occurrence.event?, A2AConsumer.readyWait]
  -- Step 3: ctaAgent 0 runs `.cta .afterReady` (loads `inAddr 0 0` and stores `symAddr 0 0`).
  obtain ⟨m3, hrun3⟩ := A2AConsumerProgress.seg_run_some keep (.cta 0) (.cta .afterReady) s2.mem hInv2_cta0
  have hacc3 : ∀ q ∈ ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady)).reads s2.mem ∪
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady)).writes s2.mem,
      AccessibleAt L.symm (A2AConsumerLaunch.ctaAgent 0) q ∧ ¬ InFlight s2.trace q := by
    have hprog : L.program (A2AConsumerLaunch.ctaAgent 0) = (A2AConsumerSound.stagesOf keep (.cta 0)).program :=
      A2AConsumerSound.launch_program keep w (.cta 0)
    rw [hprog]
    exact A2AConsumerProgress.seg_access keep w (.cta 0) (.cta .afterReady) s2 hInv2_cta0 hnoInit2
  have hst3 : step L s2 (.agent (A2AConsumerLaunch.ctaAgent 0))
      { s2 with
        mem := m3
        history := s2.history ++ [.segment (A2AConsumerLaunch.ctaAgent 0)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady) |>.reads s2.mem)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady) |>.writes s2.mem)]
        pc := Function.update s2.pc (A2AConsumerLaunch.ctaAgent 0)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).next (.cta .afterReady) s2.mem).cursor } :=
    .segment hpc2_cta0 rfl (by rw [show A2AConsumerLaunch.ctaAgent 0 = (A2AConsumerSound.Who.cta 0).agent from rfl,
      A2AConsumerSound.launch_program]; rfl) hacc3
      (by rw [show A2AConsumerLaunch.ctaAgent 0 = (A2AConsumerSound.Who.cta 0).agent from rfl,
        A2AConsumerSound.launch_program]; exact hrun3)
  set s3 : Config A2AConsumerSound.PC := { s2 with
    mem := m3
    history := s2.history ++ [Occurrence.segment (A2AConsumerLaunch.ctaAgent 0)
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady) |>.reads s2.mem)
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady) |>.writes s2.mem)]
    pc := Function.update s2.pc (A2AConsumerLaunch.ctaAgent 0)
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).next (.cta .afterReady) s2.mem).cursor }
  have hu3 := A2AConsumerSound.uinv_step hu2 hst3
  have hg3 := A2AConsumerGuards.ginv_step hu2 hg2 hst3
  have hpc3_prod00 : s3.pc (A2AConsumerProducer.prodAgent 0 0) = some (.ready (.prod .start)) := by
    have hne : A2AConsumerProducer.prodAgent 0 0 ≠ A2AConsumerLaunch.ctaAgent 0 := by
      simp [A2AConsumerProducer.prodAgent, A2AConsumerLaunch.ctaAgent]
    simp [s3, s2, s1, hne, hpc_prod00]
  have hInv3_prod00 : A2AConsumerGuards.Inv keep (.prod 0 0) (.prod .start) (s3.mem.view (A2AConsumerProducer.prodAgent 0 0)) := by
    have := hg3 (.prod 0 0)
    change match s3.pc (A2AConsumerProducer.prodAgent 0 0) with | _ => _ at this
    rw [hpc3_prod00] at this
    exact this.resolve_right (by intro hc; cases hc)
  have hnoInit3 : ∀ x ∈ s3.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t
    simp only [s3, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hnoInit2 x hx a t
    · simp [Occurrence.event?]
  -- Step 4: prodAgent 0 0 runs `.prod .start` (writes `inAddr 0 0`).
  obtain ⟨m4, hrun4⟩ := A2AConsumerProgress.seg_run_some keep (.prod 0 0) (.prod .start) s3.mem hInv3_prod00
  have hacc4 : ∀ q ∈ ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start)).reads s3.mem ∪
      ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start)).writes s3.mem,
      AccessibleAt L.symm (A2AConsumerProducer.prodAgent 0 0) q ∧ ¬ InFlight s3.trace q := by
    have hprog : L.program (A2AConsumerProducer.prodAgent 0 0) = (A2AConsumerSound.stagesOf keep (.prod 0 0)).program :=
      A2AConsumerSound.launch_program keep w (.prod 0 0)
    rw [hprog]
    exact A2AConsumerProgress.seg_access keep w (.prod 0 0) (.prod .start) s3 hInv3_prod00 hnoInit3
  have hst4 : step L s3 (.agent (A2AConsumerProducer.prodAgent 0 0))
      { s3 with
        mem := m4
        history := s3.history ++ [.segment (A2AConsumerProducer.prodAgent 0 0)
          ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start) |>.reads s3.mem)
          ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start) |>.writes s3.mem)]
        pc := Function.update s3.pc (A2AConsumerProducer.prodAgent 0 0)
          ((L.program (A2AConsumerProducer.prodAgent 0 0)).next (.prod .start) s3.mem).cursor } :=
    .segment hpc3_prod00 rfl (by rw [show A2AConsumerProducer.prodAgent 0 0 = (A2AConsumerSound.Who.prod 0 0).agent from rfl,
      A2AConsumerSound.launch_program]; rfl) hacc4
      (by rw [show A2AConsumerProducer.prodAgent 0 0 = (A2AConsumerSound.Who.prod 0 0).agent from rfl,
        A2AConsumerSound.launch_program]; exact hrun4)
  set s4 : Config A2AConsumerSound.PC := { s3 with
    mem := m4
    history := s3.history ++ [Occurrence.segment (A2AConsumerProducer.prodAgent 0 0)
      ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start) |>.reads s3.mem)
      ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start) |>.writes s3.mem)]
    pc := Function.update s3.pc (A2AConsumerProducer.prodAgent 0 0)
      ((L.program (A2AConsumerProducer.prodAgent 0 0)).next (.prod .start) s3.mem).cursor }
  have hRun4 : Run L s0 [.agent (A2AConsumerLaunch.ctaAgent 0), .agent (A2AConsumerLaunch.ctaAgent 0),
      .agent (A2AConsumerLaunch.ctaAgent 0), .agent (A2AConsumerProducer.prodAgent 0 0)] s4 :=
    .cons hst1 (.cons hst2 (.cons hst3 (.cons hst4 (.nil _))))
  -- Show `inAddr 0 0 ∈ reads` of step 3 (by `FootprintSound.reads_determine` + `cta_store`).
  have hcell_in0_s2 : s2.mem.cell (A2AConsumerPayload.inAddr 0 0) = .of .int 0 := by
    change m1.cell (A2AConsumerPayload.inAddr 0 0) = .of .int 0
    rw [hm1_eq]
    simp only [staleInit, hostInstalled, ↓reduceIte, A2AConsumerComplete.installed, A2AConsumerComplete.symmInstalled]
    repeat rw [DistState.cell_putCell_ne _ (by simp [A2AConsumerPayload.inAddr,
      A2AConsumerCounter.counterAddr, A2AConsumer.readyAddr, A2AConsumerRun.symmBarrier])]
    exact hin0
  have hcell_sym0_s2 : s2.mem.cell (A2AConsumerPayload.symAddr 0 0) = .of .int 0 := by
    change m1.cell (A2AConsumerPayload.symAddr 0 0) = .of .int 0
    rw [hm1_eq]
    simp only [staleInit, hostInstalled, ↓reduceIte, A2AConsumerComplete.installed, A2AConsumerComplete.symmInstalled]
    repeat rw [DistState.cell_putCell_ne _ (by simp [A2AConsumerPayload.symAddr,
      A2AConsumerCounter.counterAddr, A2AConsumer.readyAddr, A2AConsumerRun.symmBarrier])]
    exact hsym0
  have hR3 : A2AConsumerPayload.inAddr 0 0 ∈
      ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady)).reads s2.mem := by
    have hprog : L.program (A2AConsumerLaunch.ctaAgent 0) = (A2AConsumerSound.stagesOf keep (.cta 0)).program :=
      A2AConsumerSound.launch_program keep w (.cta 0)
    rw [hprog]
    set seg := (A2AConsumerSound.stagesOf keep (.cta 0)).program.segment (.cta .afterReady)
    have hfs : seg.FootprintSound := (A2AConsumerSound.stagesOf_good keep (.cta 0)).footprints (.cta .afterReady)
    by_contra hnotR
    let τ := s2.mem.putCell (A2AConsumerPayload.inAddr 0 0) (A2AConsumerPayload.fp16Cell 1)
    have hag : DistState.AgreesOn (seg.reads s2.mem) s2.mem τ := fun q hq => by
      have hne : q ≠ A2AConsumerPayload.inAddr 0 0 := fun e => hnotR (e ▸ hq)
      exact (DistState.cell_putCell_ne s2.mem hne _).symm
    have hloc : DistState.SameLocal seg.agent s2.mem τ := DistState.sameLocal_putCell _ _ _ _
    obtain ⟨_, _, hdet⟩ := hfs.reads_determine s2.mem τ hag hloc
    obtain ⟨m3', hrun3', hagW, _⟩ := hdet m3 hrun3
    have hsym_inW : A2AConsumerPayload.symAddr 0 0 ∈ seg.writes s2.mem := by
      by_contra hnotW
      have heq := hfs.frame s2.mem m3 hrun3 (A2AConsumerPayload.symAddr 0 0) hnotW
      have hst := A2AConsumerPayload.cta_store keep 0 hInv2_cta0 hrun3 0
      rw [A2AConsumerPayload.topkCell_eq] at hst
      simp only [Fin.val_zero] at hst
      rw [hst, hcell_sym0_s2] at heq
      cases heq
    have hsame_sym : m3.cell (A2AConsumerPayload.symAddr 0 0) = m3'.cell (A2AConsumerPayload.symAddr 0 0) :=
      hagW _ hsym_inW
    have hInv2_τ : A2AConsumerGuards.Inv keep (.cta 0) (.cta .afterReady) (τ.view (A2AConsumerLaunch.ctaAgent 0)) :=
      (A2AConsumerGuards.inv_memFree keep (.cta 0) (.cta .afterReady)).sameLocal
        (DistState.sameLocal_putCell _ _ _ _) hInv2_cta0
    have hst_orig := A2AConsumerPayload.cta_store keep 0 hInv2_cta0 hrun3 0
    have hst_alt := A2AConsumerPayload.cta_store keep 0 hInv2_τ hrun3' 0
    rw [A2AConsumerPayload.topkCell_eq, A2AConsumerPayload.cta_input, A2AConsumerPayload.cta_input] at hst_orig hst_alt
    simp only [Fin.val_zero] at hst_orig hst_alt
    rw [hst_orig, hst_alt] at hsame_sym
    have hval := congrArg A2AConsumerPayload.fp16Val hsame_sym
    simp only [A2AConsumerPayload.fp16Val_cell] at hval
    have h0a : A2AConsumerPayload.fp16Val (s2.mem.cell (A2AConsumerPayload.inAddr 0 0)) = 0 := by
      rw [hcell_in0_s2]; rfl
    have h0b : A2AConsumerPayload.fp16Val (τ.cell (A2AConsumerPayload.inAddr 0 0)) = 1 := by
      simp [τ, DistState.cell_putCell, A2AConsumerPayload.fp16Val_cell]
    have h1eq : τ.cell (A2AConsumerPayload.inAddr 0 1) = s2.mem.cell (A2AConsumerPayload.inAddr 0 1) :=
      DistState.cell_putCell_ne s2.mem (by simp [A2AConsumerPayload.inAddr]) _
    simp only [Nat.mul_zero, Nat.zero_add] at hval
    rw [h0a, h0b, h1eq] at hval
    linarith
  -- Show `inAddr 0 0 ∈ writes` of step 4 (by `FootprintSound.frame` + `prod_store`).
  have hW4 : A2AConsumerPayload.inAddr 0 0 ∈
      ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start)).writes s3.mem := by
    have hprog : L.program (A2AConsumerProducer.prodAgent 0 0) = (A2AConsumerSound.stagesOf keep (.prod 0 0)).program :=
      A2AConsumerSound.launch_program keep w (.prod 0 0)
    rw [hprog]
    set seg := (A2AConsumerSound.stagesOf keep (.prod 0 0)).program.segment (.prod .start)
    have hfs : seg.FootprintSound := (A2AConsumerSound.stagesOf_good keep (.prod 0 0)).footprints (.prod .start)
    by_contra hnotW
    have hframe := hfs.frame s3.mem m4 hrun4 (A2AConsumerPayload.inAddr 0 0) hnotW
    have hstore := A2AConsumerPayload.prod_store keep 0 0 hInv3_prod00 hrun4 0 (by omega)
    have hkeep3 : s3.mem.cell (A2AConsumerPayload.inAddr 0 0) = .of .int 0 := by
      change m3.cell (A2AConsumerPayload.inAddr 0 0) = .of .int 0
      rw [A2AConsumerPayload.seg_keep hInv2_cta0 hrun3 (by simp [A2AConsumerFoot.footW, A2AConsumerFoot.ctaW, A2AConsumerPayload.inAddr])]
      exact hcell_in0_s2
    simp only [Fin.val_zero, Nat.mul_zero, Nat.add_zero] at hstore
    rw [hstore, hkeep3] at hframe
    cases hframe
  -- Derive `DataRace L s4.history` at indices (2, 3) on `inAddr 0 0`.
  apply hdrf _ s4 hRun4
  have hhist : s4.history =
      [.segment (A2AConsumerLaunch.ctaAgent 0)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start) |>.reads s0.mem)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .start) |>.writes s0.mem),
       .issued (A2AConsumerLaunch.ctaAgent 0) ⟨A2AConsumerLaunch.ctaAgent 0, A2AConsumer.readyWait 0, .noValue⟩,
       .segment (A2AConsumerLaunch.ctaAgent 0)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady) |>.reads s2.mem)
          ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady) |>.writes s2.mem),
       .segment (A2AConsumerProducer.prodAgent 0 0)
          ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start) |>.reads s3.mem)
          ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start) |>.writes s3.mem)] := by
    simp [s4, s3, s2, s1, s0, Launch.initial]
  let occ2 : Occurrence := .segment (A2AConsumerLaunch.ctaAgent 0)
    ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady) |>.reads s2.mem)
    ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady) |>.writes s2.mem)
  let occ3 : Occurrence := .segment (A2AConsumerProducer.prodAgent 0 0)
    ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start) |>.reads s3.mem)
    ((L.program (A2AConsumerProducer.prodAgent 0 0)).segment (.prod .start) |>.writes s3.mem)
  refine ⟨2, 3, occ2, occ3, A2AConsumerPayload.inAddr 0 0, .load, .store, .plain, .plain,
    by omega, by simp [hhist, occ2], by simp [hhist, occ3],
    hR3, hW4, .inr rfl, ?_, ?_⟩
  · simp [Mode.AtomicFor]
  · apply not_hb_from_last_seg (a := A2AConsumerLaunch.ctaAgent 0)
      (R := ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady)).reads s2.mem)
      (W := ((L.program (A2AConsumerLaunch.ctaAgent 0)).segment (.cta .afterReady)).writes s2.mem)
      (by simp [hhist])
    intro k hk y hy
    rw [hhist] at hy
    have hk3 : k = 3 := by
      rcases k with _ | _ | _ | _ | k
      · omega
      · omega
      · omega
      · rfl
      · simp at hy
    subst hk3
    simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hy
    subst hy
    simp [Occurrence.program?, A2AConsumerProducer.prodAgent, A2AConsumerLaunch.ctaAgent]

/-- Negative 2a: dropping the ring consumer's round-1 `signal_wait_until` (`moe_reduce_rs_fixed.py:689`)
breaks `DRF` on the unified `HostPC` launch (`SoundLaunch` still holds). -/
theorem dropped_ring_wait_breaks_host_drf (keep : Bool) (w : CellWrites) :
    let badLaunch := mapLaunch HostPC.ring HostPC.ring? (RingConsumerNegative.negNoWaitLaunch keep w)
    SoundLaunch badLaunch ∧
    ¬ DRF badLaunch (RingConsumerComplete.ringInstalled RingConsumerComplete.firstCall) :=
  ⟨mapLaunch_sound HostPC.ring HostPC.ring? (fun _ => rfl) (RingConsumerNegative.negNoWaitLaunch_sound keep w),
   mapLaunch_not_drf HostPC.ring HostPC.ring? (fun _ => rfl) (RingConsumerNegative.dropped_ring_wait_not_drf keep w)⟩

/-- Negative 2b: reverting the ring `rs_counter` RMW to release-only (`moe_reduce_rs.py:723`)
breaks `DRF` on the unified `HostPC` launch (`SoundLaunch` still holds). -/
theorem unrepaired_ring_counter_breaks_host_drf (keep : Bool) (w : CellWrites) :
    let badLaunch := mapLaunch HostPC.ring HostPC.ring? (RingConsumerNegative.negRelLaunch keep w)
    SoundLaunch badLaunch ∧
    ¬ DRF badLaunch (RingConsumerComplete.ringInstalled RingConsumerComplete.firstCall) :=
  ⟨mapLaunch_sound HostPC.ring HostPC.ring? (fun _ => rfl) (RingConsumerNegative.negRelLaunch_sound keep w),
   mapLaunch_not_drf HostPC.ring HostPC.ring? (fun _ => rfl) (RingConsumerNegative.unrepaired_ring_counter_not_drf keep w)⟩

/-- Negative 3 (unsynchronized / mismatched GEMM handoff breaks A2A ↔ Ring output agreement):
if the Ring branch observes a perturbed `gemm_out[0, 0]` (`+ 1` over `hostMem`), then ANY
completed A2A run and ANY completed Ring run disagree strictly on rank 0's reduced scatter output. -/
theorem mismatched_gemm_breaks_agreement {keepA keepR : Bool} {wA wR : CellWrites}
    {hostMem : DistState} (h : HostFirstCall hostMem)
    {schedA schedR : Schedule} {fA fR : Config HostPC}
    (runA : Run (hostLaunch Bool.true keepA wA)
      ((hostLaunch Bool.true keepA wA).initial (hostInstalled Bool.true hostMem)) schedA fA)
    (doneA : Complete fA)
    (badMem : DistState)
    (hdiff : RingConsumerImplements.gv badMem 0 0 = RingConsumerImplements.gv hostMem 0 0 + 1)
    (hsame : ∀ r i, (r ≠ 0 ∨ i ≠ 0) → RingConsumerImplements.gv badMem r i = RingConsumerImplements.gv hostMem r i)
    (runR : Run (hostLaunch Bool.false keepR wR)
      ((hostLaunch Bool.false keepR wR).initial (hostInstalled Bool.false badMem)) schedR fR)
    (doneR : Complete fR) :
    A2AConsumerPayload.hostSum fA.mem 0 ≠ fp16Val (fR.mem.cell (RingConsumerFoot.outAddr 0 0)) ∧
    (hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 0 0) ≠
      (hostOutputMem Bool.false fR.mem).cell (RingConsumerFoot.outAddr 0 0) := by
  have ⟨_, himpA, _, _⟩ := d4_host_call_a2a keepA wA h
  have hpA := himpA.2 schedA fA runA doneA
  have hsumA : A2AConsumerPayload.hostSum fA.mem 0 =
      Reference.output RingConsumerImplements.canonOrder (RingConsumerImplements.rowsOf hostMem) 0 (0, 0) := by
    have := hpA.2.2.2 0; rw [ref_hostOrder_eq_canonOrder] at this; exact this
  -- Compute Ring's output on `badMem` directly via `vinv_run` (zero A21/A22 needed).
  rw [hostLaunch, if_neg Bool.false_ne_true, mapConfig_initial] at runR
  obtain ⟨cfgR, rfl, runR'⟩ := mapLaunch_run_bwd (f := HostPC.ring) (g := HostPC.ring?) (fun _ => rfl) runR
  have doneR' : Complete cfgR := (mapConfig_complete_iff HostPC.ring cfgR).mp doneR
  obtain ⟨hst, hcz, hrz, hsz, hrsz⟩ :=
    RingConsumerComplete.ringInstalled_premises (keep := keepR) (branchHostState Bool.false badMem)
      (branchHostState_ring_start keepR badMem)
  have hvR := RingConsumerImplements.vinv_run hst hcz hrsz
    (RingConsumerHist.readyClear_of_zero hrz) (RingConsumerHist.symmSignalClear_of_zero hsz) runR'
  have hgvB : RingConsumerImplements.gv (RingConsumerComplete.ringInstalled (branchHostState Bool.false badMem)) =
      RingConsumerImplements.gv badMem := by
    funext r i
    simp only [RingConsumerImplements.gv, RingConsumerComplete.ringInstalled,
      RingConsumerSound.rsCounterInstalled, RingConsumerSound.symmSignalInstalled]
    repeat rw [DistState.cell_putCell_ne _ (by simp [RingConsumerFoot.gemmAddr,
      RingConsumerSound.counterAddr, RingConsumerSound.readyAddr,
      RingConsumerSound.symmSignalAddr, RingConsumerSound.rsCounterAddr])]
    rfl
  have houtR : fp16Val (cfgR.mem.cell (RingConsumerFoot.outAddr 0 0)) =
      Reference.output RingConsumerImplements.canonOrder (RingConsumerImplements.rowsOf badMem) 0 (0, 0) := by
    have h1 := hvR.out 0 (by rw [doneR'.1 (RingConsumerCuts.ringAgent (0 : Fin 2) 0)]; intro hc; exact hc)
    simp only [Fin.val_zero] at h1
    rw [h1, hgvB]
    exact (RingConsumerImplements.ref_canonOrder_eq badMem 0).symm
  have hneVal : A2AConsumerPayload.hostSum fA.mem 0 ≠ fp16Val (cfgR.mem.cell (RingConsumerFoot.outAddr 0 0)) := by
    rw [hsumA, houtR, RingConsumerImplements.ref_canonOrder_eq, RingConsumerImplements.ref_canonOrder_eq]
    simp only [Fin.val_zero, Nat.mul_zero, Nat.zero_add, RingConsumerHist.peerFin]
    rw [hdiff, hsame 0 1 (.inr (by omega)), hsame 1 0 (.inl (by omega)), hsame 1 1 (.inl (by omega))]
    linarith
  refine ⟨hneVal, fun hcell => hneVal ?_⟩
  have hval := congrArg fp16Val hcell
  change fp16Val ((hostOutputMem Bool.true fA.mem).cell (RingConsumerFoot.outAddr 0 0)) =
    fp16Val (cfgR.mem.cell (RingConsumerFoot.outAddr 0 0)) at hval
  have hc0 := hostOutputMem_a2a_cell fA.mem 0
  simp only [Fin.val_zero] at hc0
  rw [hc0] at hval
  exact hval

/-! ### Audits (`#axiomsClean` and `#print_trust_assumptions`) -/

#axiomsClean mapLaunch_sound
#axiomsClean mapLaunch_drf
#axiomsClean mapLaunch_safe
#axiomsClean mapLaunch_can_complete
#axiomsClean mapLaunch_completes
#axiomsClean mapLaunch_implements_all
#axiomsClean hostInstall_eq
#axiomsClean d4_host_sound
#axiomsClean d4_host_can_complete
#axiomsClean d4_host_call_a2a
#axiomsClean d4_host_call_ring
#axiomsClean d4_host_call_composed
#axiomsClean d4_a2a_ring_completed_runs_agree
#axiomsClean d4_a2a_ring_agreement
#axiomsClean d4_sequential_a2a_then_ring_reinit
#axiomsClean stale_ready_breaks_host_install
#axiomsClean stale_ready_a2a_not_drf
#axiomsClean dropped_ring_wait_breaks_host_drf
#axiomsClean unrepaired_ring_counter_breaks_host_drf
#axiomsClean mismatched_gemm_breaks_agreement

#print_trust_assumptions d4_host_sound
#print_trust_assumptions d4_host_can_complete
#print_trust_assumptions d4_host_call_a2a
#print_trust_assumptions d4_host_call_ring
#print_trust_assumptions d4_host_call_composed
#print_trust_assumptions d4_a2a_ring_completed_runs_agree
#print_trust_assumptions d4_a2a_ring_agreement
#print_trust_assumptions d4_sequential_a2a_then_ring_reinit
#print_trust_assumptions stale_ready_breaks_host_install
#print_trust_assumptions stale_ready_a2a_not_drf
#print_trust_assumptions dropped_ring_wait_breaks_host_drf
#print_trust_assumptions unrepaired_ring_counter_breaks_host_drf
#print_trust_assumptions mismatched_gemm_breaks_agreement

end
end VeriTile.Bench.MoeReduceRS.ConsumerComposition
