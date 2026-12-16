-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,573-619
-- Licence: MIT
-- Changes: every run of the launch can finish, and a race-free finished run exists
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProgress

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 3
(`Completes`), last step.

- `a2a_can_complete`: from every reachable state some schedule finishes the launch
  (`CanCompleteFromEveryPrefix`): every step decreases `meas` (`meas_step`) and every
  unfinished reachable state has a step (`progress`).
- `a2a_completes`: a finished run exists, and it is race-free (`a2a_drf`). In it every wait
  fires: the chunk-ready wait, the grid barrier, both CAS waits of every lane, the
  `__syncthreads` wait and the region-handoff waits, and every agent finishes. This is the
  witness run for W1: the premises of `guard_reachable_all`, `hseg_run` and `a2a_drf` hold on
  a run that reaches past every wait.
- `a2a_completes_installed`: the same from the host's first-call state, installed through
  the int32 readings of the counters and the ready words (`counterZero_install`,
  `readyClear_install`).
- `firstCall_completes`: the same on a concrete first-call state (`firstCall`, every
  allocation the host's `.of .int 0`), with `symm_barrier` installed through its int64
  reading (`symmZero_install`). This is the committed W1 instance.

Premises: the launch registers (`hstart`), and the named premise `WordsZero` (the handoff
words and `symm_barrier` read as the natural 0; `symmZero_install` ties its
`symm_barrier` half to the host's int64 zero).
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerComplete
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerSound VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter VeriTile.Bench.MoeReduceRS.A2AConsumerHist
open VeriTile.Bench.MoeReduceRS.A2AConsumerRace VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure
open VeriTile.Bench.MoeReduceRS.A2AConsumerWords VeriTile.Bench.MoeReduceRS.A2AConsumerProgress
noncomputable section

theorem run_snoc {P : Type} {l : Launch P} {s t u : Config P} {cs : Schedule} {ch : Choice}
    (r : Run l s cs t) (st : step l t ch u) : Run l s (cs ++ [ch]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons st0 _ ih => exact .cons st0 (ih st)

/-- **Every prefix can finish.** -/
theorem a2a_can_complete {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hwz : WordsZero init) : CanCompleteFromEveryPrefix (launch keep w) init := by
  have key : ∀ n sched f, Run (launch keep w) ((launch keep w).initial init) sched f → meas f = n →
      ∃ rest g, Run (launch keep w) f rest g ∧ Complete g := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
      intro sched f run hn
      by_cases hc : Complete f
      · exact ⟨[], f, .nil _, hc⟩
      obtain ⟨hu, hg, hcc, hw⟩ := winv_run hstart hz hwz run
      obtain ⟨a, u, st⟩ := progress ⟨hu, hg, hcc, hw⟩ hc
      obtain ⟨rest, g, hr, hcg⟩ := ih (meas u) (hn ▸ meas_step hu hg st) _ u (run_snoc run st) rfl
      exact ⟨.agent a :: rest, g, .cons st hr, hcg⟩
  intro sched f run
  exact key _ sched f run rfl

/-- **A race-free finished run exists** (the W1 witness). -/
theorem a2a_completes {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyClear init) (hwz : WordsZero init) : Completes (launch keep w) init := by
  obtain ⟨rest, g, run, hc⟩ := a2a_can_complete (w := w) hstart hz hwz [] _ (.nil _)
  exact ⟨rest, g, run, hc, a2a_drf hstart hz hr rest g run⟩

/-- The host's first-call state, with the counters and the ready words installed through
their int32 readings. -/
def installed (s : DistState) : DistState :=
  (((s.putCell (counterAddr 0) (.of .nat 0)).putCell (counterAddr 1) (.of .nat 0)).putCell
    (readyAddr 0) (.of .nat 0)).putCell (readyAddr 1) (.of .nat 0)

/-- **From the host's first-call state.** If the counters and the ready words hold the
host's signed zero `.of .int 0`, the launch from the installed state can finish from every
prefix and has a race-free finished run. -/
theorem a2a_completes_installed {keep : Bool} {w : CellWrites} (s : DistState)
    (hc0 : s.cell (counterAddr 0) = .of .int 0) (hc1 : s.cell (counterAddr 1) = .of .int 0)
    (hr0 : s.cell (readyAddr 0) = .of .int 0) (hr1 : s.cell (readyAddr 1) = .of .int 0)
    (hstart : ∀ x : Who, Inv keep x (startOf x) (s.view x.agent)) (hwz : WordsZero s) :
    CanCompleteFromEveryPrefix (launch keep w) (installed s) ∧ Completes (launch keep w) (installed s) := by
  have rc : ∀ r : Nat, readyAddr r ≠ counterAddr 0 ∧ readyAddr r ≠ counterAddr 1 := fun r =>
    ⟨by simp [readyAddr, counterAddr], by simp [readyAddr, counterAddr]⟩
  set t := (s.putCell (counterAddr 0) (.of .nat 0)).putCell (counterAddr 1) (.of .nat 0) with ht
  have tR : ∀ r : Nat, t.cell (readyAddr r) = s.cell (readyAddr r) := fun r => by
    rw [ht, DistState.cell_putCell_ne _ (rc r).2, DistState.cell_putCell_ne _ (rc r).1]
  have hz : CounterZero (installed s) := by
    intro r
    have := (counterZero_install s hc0 hc1).2 r
    change ((t.putCell (readyAddr 0) _).putCell (readyAddr 1) _).cell _ = _
    rw [DistState.cell_putCell_ne _ (fun e => by fin_cases r <;> simp [readyAddr, counterAddr] at e),
      DistState.cell_putCell_ne _ (fun e => by fin_cases r <;> simp [readyAddr, counterAddr] at e)]
    exact this
  have hr : ReadyClear (installed s) := (readyClear_install t (by rw [tR]; exact hr0) (by rw [tR]; exact hr1)).2
  have hw' : WordsZero (installed s) := by
    have keepW : ∀ q : Addr, q.region ≠ "counter" → q.region ≠ "ready" → (installed s).cell q = s.cell q := by
      intro q h1 h2
      have n1 : ∀ r : Nat, q ≠ counterAddr r := fun r e => h1 (by rw [e]; rfl)
      have n2 : ∀ r : Nat, q ≠ readyAddr r := fun r e => h2 (by rw [e]; rfl)
      simp only [installed]
      rw [DistState.cell_putCell_ne _ (n2 1), DistState.cell_putCell_ne _ (n2 0),
        DistState.cell_putCell_ne _ (n1 1), DistState.cell_putCell_ne _ (n1 0)]
    refine ⟨fun r => ?_, fun q i => ?_⟩
    · rw [keepW _ (by simp [entryW, Frontend.RegionHandoff.perCta]) (by simp [entryW, Frontend.RegionHandoff.perCta]),
        keepW _ (by simp [exitW, Frontend.RegionHandoff.perCta]) (by simp [exitW, Frontend.RegionHandoff.perCta])]
      exact hwz.1 r
    · rw [keepW _ (by simp [A2AConsumerRun.symmBarrier]) (by simp [A2AConsumerRun.symmBarrier])]
      exact hwz.2 q i
  have hs : ∀ x : Who, Inv keep x (startOf x) ((installed s).view x.agent) := by
    intro x
    have m := inv_memFree keep x (startOf x)
    exact m.sameLocal (DistState.sameLocal_putCell _ _ _ _) (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _) (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
        (hstart x))))
  exact ⟨a2a_can_complete hs hz hw', a2a_completes hs hz hr hw'⟩

#axiomsClean a2a_can_complete
#axiomsClean a2a_completes
#axiomsClean a2a_completes_installed
#print_trust_assumptions a2a_can_complete
#print_trust_assumptions a2a_completes
#print_trust_assumptions a2a_completes_installed

/-! ### The concrete first-call state (W1 witness instance) -/

open VeriTile.Bench.MoeReduceRS.A2AConsumerCta VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun

/-- The launch reads `symm_barrier` with the int64 reading of #897 (`NVSHMEM_SIGNAL_DTYPE`). -/
theorem symm_reading (r q i : Nat) : (consumerArgs r).signalRegion (symmBarrier q i) = some .int64 := by
  simp [consumerArgs, symmBarrier]

/-- The state with the four `symm_barrier` words set to the int64 counting view of 0. -/
def symmInstalled (s : DistState) : DistState :=
  (((s.putCell (symmBarrier 0 0) (.of .nat 0)).putCell (symmBarrier 0 1) (.of .nat 0)).putCell
    (symmBarrier 1 0) (.of .nat 0)).putCell (symmBarrier 1 1) (.of .nat 0)

/-- **The `symm_barrier` part of `WordsZero` is the host's zero.** Installing a state whose four
`symm_barrier` words hold the host's `.of .int 0` (`symm_barrier.zero_()`, pin 77 and 922)
through the int64 reading is exactly `symmInstalled s`, where they read as the natural 0. -/
theorem symmZero_install (s : DistState) (h : ∀ q i : Fin 2, s.cell (symmBarrier q i) = .of .int 0) :
    [symmBarrier 0 0, symmBarrier 0 1, symmBarrier 1 0, symmBarrier 1 1].foldlM
        (Frontend.SignalRegion.Reading.int64.install "symm_barrier") s = .ok (symmInstalled s) ∧
      ∀ q i : Fin 2, ((symmInstalled s).cell (symmBarrier q i)).readAs .nat = some 0 := by
  have inst : ∀ (t : DistState) (a : Addr), t.cell a = .of .int 0 →
      Frontend.SignalRegion.Reading.int64.install "symm_barrier" t a = .ok (t.putCell a (.of .nat 0)) := by
    intro t a h; unfold Frontend.SignalRegion.Reading.install; rw [h]; rfl
  have c0 : s.cell (symmBarrier 0 0) = .of .int 0 := h 0 0
  have c1 : (s.putCell (symmBarrier 0 0) (.of .nat 0)).cell (symmBarrier 0 1) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [symmBarrier])]; exact (h 0 1 :)
  have c2 : ((s.putCell (symmBarrier 0 0) (.of .nat 0)).putCell (symmBarrier 0 1) (.of .nat 0)).cell
      (symmBarrier 1 0) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [symmBarrier]), DistState.cell_putCell_ne _ (by simp [symmBarrier])]
    exact h 1 0
  have c3 : (((s.putCell (symmBarrier 0 0) (.of .nat 0)).putCell (symmBarrier 0 1) (.of .nat 0)).putCell
      (symmBarrier 1 0) (.of .nat 0)).cell (symmBarrier 1 1) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ (by simp [symmBarrier]), DistState.cell_putCell_ne _ (by simp [symmBarrier]),
      DistState.cell_putCell_ne _ (by simp [symmBarrier])]
    exact h 1 1
  refine ⟨?_, fun q i => ?_⟩
  · have ok_bind : ∀ (a : DistState) (f : DistState → Except String DistState), (Except.ok a >>= f) = f a :=
      fun _ _ => rfl
    simp only [List.foldlM_cons, List.foldlM_nil, inst _ _ c0, ok_bind, inst _ _ c1, inst _ _ c2, inst _ _ c3]
    rfl
  · fin_cases q <;> fin_cases i <;> simp [symmInstalled, DistState.cell_putCell_ne, symmBarrier]

/-- The launch registers of each launched agent. -/
def firstCallRegs (a : Agent) : BlockState :=
  match who? a with
  | some (.cta r) => consumerRegs r
  | some (.lane r _) => consumerRegs r
  | some (.prod _ j) => prodRegs j
  | none => default

/-- The host's first call: every allocation holds the signed zero `.of .int 0` (`zero_()` at
pin 77, 922 and 945, `torch.zeros` at pin 113 and 115), the frontend's region-handoff words
read the natural 0 (`Words.Valid.zero`), and every agent is on its launch registers. -/
def firstCall : DistState :=
  let host : DistState :=
    { numRanks := 2, cell := fun _ => .of .int 0,
      context := fun a => ⟨(firstCallRegs a).regs, (firstCallRegs a).undef, (firstCallRegs a).numPids⟩ }
  (((host.putCell (entryW 0) (.of .nat 0)).putCell (entryW 1) (.of .nat 0)).putCell
    (exitW 0) (.of .nat 0)).putCell (exitW 1) (.of .nat 0)

theorem firstCall_wordsZero : WordsZero (symmInstalled firstCall) :=
  ⟨fun r => by fin_cases r <;> exact ⟨rfl, rfl⟩, (symmZero_install firstCall (fun q i => by
    fin_cases q <;> fin_cases i <;> rfl)).2⟩

theorem firstCall_start (keep : Bool) : ∀ x : Who, Inv keep x (startOf x) ((symmInstalled firstCall).view x.agent) := by
  intro x
  rcases x with r | ⟨r, t⟩ | ⟨r, j⟩
  · show (symmInstalled firstCall).view (ctaAgent r) = ctaInit r ((symmInstalled firstCall).view (ctaAgent r)).mem
    fin_cases r <;> (apply BlockState.ext <;> intros <;> first | rfl | (rename_i ax; rcases ax with _ | _ | ax <;> rfl))
  · refine ⟨by omega, ?_⟩
    show (symmInstalled firstCall).view (laneAgent r t) =
      { laneState r t 0 with mem := ((symmInstalled firstCall).view (laneAgent r t)).mem }
    fin_cases r <;> fin_cases t <;> (apply BlockState.ext <;> intros <;> first | rfl | (rename_i ax; rcases ax with _ | _ | ax <;> rfl))
  · show (symmInstalled firstCall).view (prodAgent r j) =
      { prodRegs j with mem := ((symmInstalled firstCall).view (prodAgent r j)).mem }
    fin_cases r <;> fin_cases j <;> (apply BlockState.ext <;> intros <;> rfl)

/-- **The W1 witness on a concrete state.** From the host's first call, with `symm_barrier`
installed through its int64 reading and the counters and ready words through their int32
readings, every prefix of the launch can finish and a race-free finished run exists. -/
theorem firstCall_completes (keep : Bool) (w : CellWrites) :
    CanCompleteFromEveryPrefix (launch keep w) (installed (symmInstalled firstCall)) ∧
      Completes (launch keep w) (installed (symmInstalled firstCall)) :=
  a2a_completes_installed (symmInstalled firstCall) rfl rfl rfl rfl (firstCall_start keep) firstCall_wordsZero

#axiomsClean symmZero_install
#axiomsClean firstCall_completes
#print_trust_assumptions firstCall_completes

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerComplete

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.A2AConsumerComplete.a2a_completes ⊆
  [VeriTile.Bench.MoeReduceRS.A2AConsumerCounter.CounterZero,
   VeriTile.Bench.MoeReduceRS.A2AConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.A2AConsumerHist.ReadyClear,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.PC, VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.launch,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.startOf,
   VeriTile.Bench.MoeReduceRS.A2AConsumerWords.WordsZero, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState, VeriTile.Dist.DistState.view]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.A2AConsumerComplete.a2a_can_complete ⊆
  [VeriTile.Bench.MoeReduceRS.A2AConsumerCounter.CounterZero,
   VeriTile.Bench.MoeReduceRS.A2AConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.PC, VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.launch,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.startOf,
   VeriTile.Bench.MoeReduceRS.A2AConsumerWords.WordsZero, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState, VeriTile.Dist.DistState.view]
