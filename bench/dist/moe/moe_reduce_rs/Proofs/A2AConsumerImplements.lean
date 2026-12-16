-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,573-619,758
-- Licence: MIT
-- Changes: no reachable state of the launch faults, and every finished run implements the D4 reference
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerPayload

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 4
(`ImplementsAll`), second step.

- `no_fault`: no reachable state faults. A ready agent runs its segment (`seg_step`); a
  waiting agent fires its group, or the group's first member is a wait whose counter reads
  a value that does not satisfy it (`BlockedGroup`); no transfer is pending.
- A wait on a memory word reads the word as a natural (`Machine.count?`). Every word the
  launch waits on reads as a natural on every run (`WInv`), except the ready word, whose
  launch value `ReadyClear` leaves open: a ready word that does not read as a natural makes
  the consumer's wait neither fire nor block, which is a `Fault`. Hence the named premise
  `ReadyZero` (both ready words read as the natural 0), which implies `ReadyClear`; the
  ready store stores a natural 1 (`rdy_group`), so the ready words read as naturals on
  every run (`RNat`).
- `a2a_implements_all`: `ImplementsAll` of the launch against `Post`: every finished run
  leaves in each peer's `symm[r]` the FP16 cell of rank `r`'s top-k sum, and the host
  reduction (`hostSum`, pin 758) equals `Reference.output` (unsigned: the per-rank top-k
  sum followed by the signed `reduceScatter`), on the model `gemm_out` cells as the GEMM
  results; the GEMM itself and its FP16 conversion are not executed.
- `a2a_implements_all_installed`: the same from the host's first-call state, with the
  counters and the ready words installed from the host's `.of .int 0` through their int32
  readings (`installed`), where `ReadyZero` holds; `a2a_implements_all_host` takes the
  ready words' `.of .int 0` as premises and states the install. Neither covers reuse with a
  stale ready word.
- `firstCall_implements_all`: the same on the concrete first-call state of
  `firstCall_completes`.

Premises: the launch registers (`hstart`), `CounterZero`, `ReadyZero` and `WordsZero`. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerImplements
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.A2AConsumerSound VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter VeriTile.Bench.MoeReduceRS.A2AConsumerEvents
open VeriTile.Bench.MoeReduceRS.A2AConsumerHist VeriTile.Bench.MoeReduceRS.A2AConsumerRace
open VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure VeriTile.Bench.MoeReduceRS.A2AConsumerWords
open VeriTile.Bench.MoeReduceRS.A2AConsumerProgress VeriTile.Bench.MoeReduceRS.A2AConsumerComplete
open VeriTile.Bench.MoeReduceRS.A2AConsumerPayload
noncomputable section

/-! ### The ready words read as naturals -/

/-- **Named premise `ReadyZero`:** both ready words read as the natural 0 at launch. -/
def ReadyZero (init : DistState) : Prop := ∀ r : Fin 2, (init.cell (readyAddr r)).readAs .nat = some 0

theorem readyClear_of_zero {init : DistState} (h : ReadyZero init) : ReadyClear init := by
  intro r e; rw [h r] at e; cases e

/-- Both ready words read as naturals. -/
def RNat (s : Config PC) : Prop := ∀ r : Fin 2, ∃ n, (s.mem.cell (readyAddr r)).readAs .nat = some n

theorem rnat_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hu : UInv keep w s)
    (hi : GInv keep s) (hc : CInv keep s) (hn : RNat s) (st : step (launch keep w) s ch u) : RNat u := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := by
      rcases hx with hx | rfl
      · exact hx
      · exact (hc.2.2 x atPC).elim
    rw [launch_program] at success
    intro r
    change ∃ n, (mem.cell (readyAddr r)).readAs .nat = some n
    rw [(seg_frame_entry keep x p hI success r).2.2.1]
    exact hn r
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur : ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this
    obtain ⟨p, hg, rfl, -⟩ := hcur
    intro r
    change ∃ n, (final.mem.cell (readyAddr r)).readAs .nat = some n
    by_cases hW : WrQ x p (readyAddr r)
    · obtain ⟨j, rfl, rfl⟩ := wrq_ready hW
      obtain ⟨v, hv, hv1⟩ := rdy_group keep r j
      rw [hv] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
      obtain ⟨_, f, -⟩ := fg_one events
      exact ⟨1, by rw [fire_store f, (launch keep w).cells.read_same]; exact hv1⟩
    · rw [fireGroup_cell_ro events (fun e he => ldOnly_spec ((grp_keep keep x p hg).1 _ (ready_mem r) hW e he))]
      exact hn r
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

/-- The run invariants of `progress`, and `RNat`, on every run. -/
theorem ctx_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyZero init) (hwz : WordsZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : Ctx keep w f ∧ RNat f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → GInv keep s → CInv keep s →
      RNat s → RNat f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ _ _ hn => hn
    | cons st _ ih =>
      exact fun hu hg hc hn => ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st) (rnat_step hu hg hc hn st)
  obtain ⟨hu, hg, hc, hw⟩ := winv_run hstart hz hwz run
  exact ⟨⟨hu, hg, hc, hw⟩, key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart)
    (cinv_init keep w init hz) (fun r => ⟨0, hr r⟩)⟩

/-! ### No fault -/

/-- A group whose first member is a wait on a counter that has a value fires, when the
wait holds and the group then fires, or is blocked. -/
theorem wait_or_block {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) {x : Who} {p : PC}
    {h : Emission} {t : List Emission} (hg : grpOf keep x p = some (h, t)) {a : Agent} {c : Counter} {cmp : Cmp}
    {n : Nat} {md : Mode} {t' : List Emission} (he : grpOf keep x p = some (⟨a, .wait c cmp n md, .noValue⟩, t'))
    {actual : Nat} (hr : s.count? (launch keep w).initialCount c = some actual)
    (hfire : cmp.holds actual n → ∃ u, step (launch keep w) s (.agent x.agent) u) :
    (∃ u, step (launch keep w) s (.agent x.agent) u) ∨
      BlockedGroup (launch keep w) x.agent s.toMachine (h :: t) := by
  by_cases hc : cmp.holds actual n
  · exact .inl (hfire hc)
  · rw [he] at hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
    exact .inr ⟨[], _, t', s.toMachine, [], rfl, .nil _,
      ⟨grp_acc keep x p he _ (by simp), fun _ q _ _ => not_inFlight_of_noInit C.w.noInit q,
        .inr ⟨c, cmp, n, md, actual, rfl, rfl, hr, hc⟩⟩⟩

/-- **A waiting agent fires or is blocked.** -/
theorem waiting_ok {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) (hn : RNat s)
    {x : Who} {p : PC} {h : Emission} {t : List Emission}
    (atPC : s.pc x.agent = some (.waiting h t ((stagesOf keep x).cont p))) (hg : grpOf keep x p = some (h, t)) :
    (∃ u, step (launch keep w) s (.agent x.agent) u) ∨
      BlockedGroup (launch keep w) x.agent s.toMachine (h :: t) := by
  have hs : (grpOf keep x p).isSome := by rw [hg]; rfl
  have hW : Wt keep s x p := ⟨h, t, atPC, hg⟩
  have px := wt_pos hW
  cases x with
  | prod r j =>
    obtain ⟨s0, rfl⟩ := prod_stage' hs
    have G := prod_groups keep r j
    left
    cases s0 with
    | start =>
      obtain ⟨f, hf, -⟩ := rmw_group keep r j
      exact fire1 C hW hf ⟨_, _, _, Fire.update _ _ _ _⟩
    | rmw last =>
      cases last
      · simp [grpOf, G.2.2.1] at hs
      · obtain ⟨v, hv, -⟩ := rdy_group keep r j
        exact fire1 C hW hv ⟨_, _, _, Fire.store _ _ _ _⟩
    | ready => simp [grpOf, G.2.2.2.1] at hs
    | stuck => simp [grpOf, G.2.2.2.2] at hs
  | cta r =>
    obtain ⟨s0, rfl⟩ := cta_stage hs
    cases s0 with
    | start =>
      obtain ⟨v, hv⟩ := hn r
      exact wait_or_block C hg (cta_grp keep r .start) hv
        (fun hc => fireWait C hW (cta_grp keep r .start) hv hc)
    | afterReady =>
      exact .inl (fireAdd C hW (cta_grp keep r .afterReady) (old := Counter.value _ s.trace _) rfl)
    | afterArrive =>
      have hv := C.w.rdv r
      rw [px] at hv
      exact .inl (fireWait C hW (cta_grp keep r .afterArrive) (old := Counter.value _ s.trace _) rfl
        (by change 1 ≤ _; rw [hv]; simp [ind, ord, ordC]))
    | afterGridWait =>
      exact .inl (fireAdd C hW (cta_grp keep r .afterGridWait) (C.w.entry r))
    | afterEntry =>
      exact wait_or_block C hg (cta_grp keep r .afterEntry) (C.w.exit r)
        (fun hc => fireWait C hW (cta_grp keep r .afterEntry) (C.w.exit r) hc)
    | done => cases hg
  | lane r t' =>
    obtain ⟨i, rfl, hi⟩ := lane_stage hs
    have hcases : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 := by omega
    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl
    · exact wait_or_block C hg rfl (C.w.entry r) (fun hc => fireWait C hW rfl (C.w.entry r) hc)
    · exact wait_or_block C hg rfl (C.w.bar t' r) (fun hc => fire2 C hW rfl ((show _ = _ from hc) ▸ C.w.bar t' r))
    · exact wait_or_block C hg rfl (C.w.bar r t') (fun hc => fire2 C hW rfl ((show _ = _ from hc) ▸ C.w.bar r t'))
    · exact .inl (fireAdd C hW rfl (old := Counter.value _ s.trace _) rfl)
    · exact wait_or_block C hg rfl (actual := Counter.value _ s.trace _) rfl
        (fun hc => fireWait C hW rfl (old := Counter.value _ s.trace _) rfl hc)
    · exact .inl (fireAdd C hW rfl (C.w.exit r))

/-- **No reachable state faults.** -/
theorem no_fault {keep : Bool} {w : CellWrites} {s : Config PC} (C : Ctx keep w s) (hn : RNat s) :
    ¬ Fault (launch keep w) s := by
  rintro (⟨a, cur, hpc, hns, hb⟩ | ⟨o, ho, -⟩)
  · obtain ⟨x, rfl⟩ := C.u.2.1 a (by rw [hpc]; exact Option.some_ne_none _)
    cases cur with
    | ready p => exact hns (seg_step C.g C.c C.w hpc)
    | waiting h t k =>
      have hx := C.u.2.2.2.2 x
      rw [hpc] at hx
      obtain ⟨p, hg, rfl, -⟩ := hx
      rcases waiting_ok C hn hpc hg with hst | hbl
      · exact hns hst
      · exact hb ⟨fun e he => by rw [(groupOf_ok keep x p hg []).actor e he]; exact within_refl _, hbl⟩
  · rw [C.pend] at ho; cases ho

/-! ### `ImplementsAll` -/

/-- The postcondition: every peer's `symm[r]` holds the FP16 cell of rank `r`'s top-k sum,
and the host reduction on every rank is the reference. -/
def Post (init : DistState) (f : Config PC) : Prop :=
  (∀ p r : Fin 2, f.mem.cell (symAddr p r) = fp16Cell (gv init r (2 * p) + gv init r (2 * p + 1))) ∧
  ∀ p : Fin 2, hostSum f.mem p = Reference.output hostOrder (rowsOf init) p (0, 0)

/-- **`Safe`:** `SoundLaunch`, DRF and no fault on any run. -/
theorem a2a_safe {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyZero init) (hwz : WordsZero init) : Safe (launch keep w) init := by
  refine ⟨launch_sound keep w, a2a_drf hstart hz (readyClear_of_zero hr), fun sched f run => ?_⟩
  obtain ⟨C, hn⟩ := ctx_run hstart hz hr hwz run
  exact no_fault C hn

/-- **`ImplementsAll` against the D4 reference.** -/
theorem a2a_implements_all {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyZero init) (hwz : WordsZero init) : ImplementsAll (launch keep w) init (Post init) :=
  ⟨a2a_safe hstart hz hr hwz, fun _ _ run hdone =>
    ⟨a2a_symm hstart hz (readyClear_of_zero hr) run hdone,
      host_output hstart hz (readyClear_of_zero hr) run hdone⟩⟩

/-- Installing the counters and the ready words changes no GEMM row. -/
theorem gv_installed (s : DistState) (r i : Nat) : gv (installed s) r i = gv s r i := by
  have n1 : ∀ r' : Nat, gemmAddr r i ≠ counterAddr r' := fun r' e => by simp [gemmAddr, counterAddr] at e
  have n2 : ∀ r' : Nat, gemmAddr r i ≠ readyAddr r' := fun r' e => by simp [gemmAddr, readyAddr] at e
  simp only [gv, installed]
  rw [DistState.cell_putCell_ne _ (n2 1), DistState.cell_putCell_ne _ (n2 0),
    DistState.cell_putCell_ne _ (n1 1), DistState.cell_putCell_ne _ (n1 0)]

/-- **From the host's first-call state.** If the counters hold the host's signed zero
`.of .int 0`, the launch from `installed s` implements the reference of the GEMM rows of
`s`, and has a race-free finished run. `installed s` writes the natural 0 to the counters
and the ready words whatever they held, so it is the host's int32 install only on a first
call, where the ready words hold `.of .int 0` (`a2a_implements_all_host`). It does not cover
reuse: a stale ready 1 installs as `.of .nat 1`, not as `installed s` (the `ReadyClear`
stale-flag caveat). -/
theorem a2a_implements_all_installed {keep : Bool} {w : CellWrites} (s : DistState)
    (hc0 : s.cell (counterAddr 0) = .of .int 0) (hc1 : s.cell (counterAddr 1) = .of .int 0)
    (hstart : ∀ x : Who, Inv keep x (startOf x) (s.view x.agent)) (hwz : WordsZero s) :
    ImplementsAll (launch keep w) (installed s) (Post s) ∧ Completes (launch keep w) (installed s) := by
  have rc : ∀ r : Nat, readyAddr r ≠ counterAddr 0 ∧ readyAddr r ≠ counterAddr 1 := fun r =>
    ⟨by simp [readyAddr, counterAddr], by simp [readyAddr, counterAddr]⟩
  set t := (s.putCell (counterAddr 0) (.of .nat 0)).putCell (counterAddr 1) (.of .nat 0) with ht
  have hz : CounterZero (installed s) := by
    intro r
    have := (counterZero_install s hc0 hc1).2 r
    change ((t.putCell (readyAddr 0) _).putCell (readyAddr 1) _).cell _ = _
    rw [DistState.cell_putCell_ne _ (fun e => by fin_cases r <;> simp [readyAddr, counterAddr] at e),
      DistState.cell_putCell_ne _ (fun e => by fin_cases r <;> simp [readyAddr, counterAddr] at e)]
    exact this
  have hr : ReadyZero (installed s) := by
    intro r
    fin_cases r
    · show (((t.putCell (readyAddr 0) (.of .nat 0)).putCell (readyAddr 1) (.of .nat 0)).cell (readyAddr 0)).readAs .nat = some 0
      rw [DistState.cell_putCell_ne _ (by simp [readyAddr]), DistState.cell_putCell]; rfl
    · show (((t.putCell (readyAddr 0) (.of .nat 0)).putCell (readyAddr 1) (.of .nat 0)).cell (readyAddr 1)).readAs .nat = some 0
      rw [DistState.cell_putCell]; rfl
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
  have hpost : Post (installed s) = Post s := by
    have e1 : gv (installed s) = gv s := funext fun r => funext fun i => gv_installed s r i
    unfold Post rowsOf
    rw [e1]
  refine ⟨hpost ▸ a2a_implements_all hs hz hr hw', a2a_completes hs hz (readyClear_of_zero hr) hw'⟩

/-- **On a general host state.** If the counters and the ready words hold the host's
`.of .int 0`, the host's int32 install of the ready words (after the counters) gives
exactly `installed s`, and the launch from it implements the reference. With a stale ready
word the install does not give `installed s`, and this theorem does not apply. -/
theorem a2a_implements_all_host {keep : Bool} {w : CellWrites} (s : DistState)
    (hc0 : s.cell (counterAddr 0) = .of .int 0) (hc1 : s.cell (counterAddr 1) = .of .int 0)
    (hr0 : s.cell (readyAddr 0) = .of .int 0) (hr1 : s.cell (readyAddr 1) = .of .int 0)
    (hstart : ∀ x : Who, Inv keep x (startOf x) (s.view x.agent)) (hwz : WordsZero s) :
    let t := (s.putCell (counterAddr 0) (.of .nat 0)).putCell (counterAddr 1) (.of .nat 0)
    ((Frontend.SignalRegion.Reading.int32.install "ready" t (readyAddr 0)).bind fun s₀ =>
      Frontend.SignalRegion.Reading.int32.install "ready" s₀ (readyAddr 1)) = .ok (installed s) ∧
    ImplementsAll (launch keep w) (installed s) (Post s) ∧ Completes (launch keep w) (installed s) := by
  intro t
  have rc : ∀ r : Nat, t.cell (readyAddr r) = s.cell (readyAddr r) := fun r => by
    rw [DistState.cell_putCell_ne _ (by simp [readyAddr, counterAddr]),
      DistState.cell_putCell_ne _ (by simp [readyAddr, counterAddr])]
  exact ⟨(readyClear_install t (by rw [rc]; exact hr0) (by rw [rc]; exact hr1)).1,
    a2a_implements_all_installed s hc0 hc1 hstart hwz⟩

/-- **`ImplementsAll` on the concrete first-call state** of `firstCall_completes`. Its
GEMM rows all read 0 (every `firstCall` cell is `.of .int 0`), so this instance shows that
the five premises hold together and that every wait fires, not a non-zero payload. The
general theorem does not constrain `gemm_out`, and its payload equations are not trivial:
storing the GEMM rows swapped in the producer turns it red (mutation (a) of the
`ImplementsAll` review). -/
theorem firstCall_implements_all (keep : Bool) (w : CellWrites) :
    ImplementsAll (launch keep w) (installed (symmInstalled firstCall)) (Post (symmInstalled firstCall)) ∧
      Completes (launch keep w) (installed (symmInstalled firstCall)) :=
  (a2a_implements_all_host (symmInstalled firstCall) rfl rfl rfl rfl (firstCall_start keep) firstCall_wordsZero).2

#axiomsClean rnat_step
#axiomsClean ctx_run
#axiomsClean waiting_ok
#axiomsClean no_fault
#axiomsClean a2a_safe
#axiomsClean a2a_implements_all
#axiomsClean a2a_implements_all_installed
#print_trust_assumptions no_fault
#print_trust_assumptions a2a_safe
#print_trust_assumptions a2a_implements_all
#print_trust_assumptions a2a_implements_all_installed
#axiomsClean a2a_implements_all_host
#axiomsClean firstCall_implements_all
#print_trust_assumptions a2a_implements_all_host
#print_trust_assumptions firstCall_implements_all

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerImplements

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.A2AConsumerImplements.a2a_implements_all ⊆
  [VeriTile.Bench.MoeReduceRS.A2AConsumerCounter.CounterZero,
   VeriTile.Bench.MoeReduceRS.A2AConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.A2AConsumerImplements.Post,
   VeriTile.Bench.MoeReduceRS.A2AConsumerImplements.ReadyZero,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.PC, VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.launch,
   VeriTile.Bench.MoeReduceRS.A2AConsumerSound.startOf,
   VeriTile.Bench.MoeReduceRS.A2AConsumerWords.WordsZero, VeriTile.Dist.CellWrites,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.view, VeriTile.Dist.ImplementsAll]
