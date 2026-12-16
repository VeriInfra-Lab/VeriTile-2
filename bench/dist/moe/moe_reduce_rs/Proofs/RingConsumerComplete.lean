-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,324-327,623-727,922-924
-- Licence: MIT
-- Changes: liveness (`ring_can_complete`, `ring_completes`) and concrete first-call witness (`firstCall_completes`) for the 2-CTA/rank D4 ring consumer launch (using `moe_utils.py:396-435` at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerDRF
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerHist

/-! Step 2 of the D4 ring consumer (#187, Option A2): liveness (`CanCompleteFromEveryPrefix`,
`Completes`) and concrete first-call completion witness (`firstCall_completes`) for the
2-CTA/rank D4 ring consumer launch (`RingConsumerSound.launch`, both `keep = false` ordinary
and `keep = true` persistent producers, under `reach := .ownRank`).

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- **Strictly decreasing measure (`meas`, `meas_step`):** every step (segment or group fire)
  strictly decreases the sum of remaining steps across the 8 launched agents.
- **Word & barrier invariant (`WInv`, `winv_run`):** tracks `noInit` (no transfer ever
  initiated), `rdyDone` (once both producers of rank `r` are past their RMW and ready
  store, `ready[r]` reads as natural `1`), `sig0Done` (once both consumer CTAs of rank
  `peerFin dst` are past round-0 RMW and `signal_op`, `symm_signal[dst, dst]` reads as
  natural `1`), and `phaseVal` (CTA barrier `.phase ⟨r, [pid]⟩ 0` equals `1` after
  `r1PhaseArr` fires).
- **4-priority progress (`progress`):**
  1. Any ready agent runs its segment (`seg_run_some`, `seg_access`).
  2. Any waiting producer fires (`rmwEvent` or `readyEvent`, never blocks).
  3. Any ring CTA waiting on a group other than `r1WaitEvent` fires (`readyWaitEvent`
     enabled by `rdyDone`, `r1PhaseWait` enabled by `phaseVal`, RMWs/`signal_op`/`r1PhaseArr`
     always enabled).
  4. Any ring CTA waiting on `r1WaitEvent` fires (enabled by `sig0Done`).
- **`ring_can_complete`, `ring_completes`, `ring_completes_installed`, `firstCall_completes`:**
  proves non-vacuity and all-prefix completion, including from the host's `.of .int 0`
  first-call state installed through `counterZero_install`, `readyClear_install`,
  `symmSignalZero_install`, and `rsCounterZero_install` (`moe_reduce_rs.py:922–924`).
- **Question B:** as in `RingConsumerDRF`, the DRF half of `Completes` relies on
  VeriTile's signed `.shmem .release` / `.shmem .acquire` reading of `signal_op` and
  `signal_wait_until` (`Mode.Pairs` under `.ownRank`), which NVSHMEM 3.6.5 does not document
  (E-NV10/E-NV27/E-NV3/E-NV8/E-NV28). `ring_completes` and the theorems built on it carry the
  premises `fsrc` (A21 `d4_ring_signal_fence_cumulative`, writer side) and `wsrc` (A22
  `d4_ring_signal_wait_acquire`, reader side) of `ring_drf`; `ring_can_complete` does not. -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerComplete
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
open VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
open VeriTile.Bench.MoeReduceRS.RingConsumerSound
open VeriTile.Bench.MoeReduceRS.RingConsumerGuards
open VeriTile.Bench.MoeReduceRS.RingConsumerFoot
open VeriTile.Bench.MoeReduceRS.RingConsumerCounter
open VeriTile.Bench.MoeReduceRS.RingConsumerHist
open VeriTile.Bench.MoeReduceRS.RingConsumerDRF
open VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
  (chk seg_chk enterDist_entered ftsL prodR prodW resetW)
open VeriTile.Bench.MoeReduceRS.A2AConsumerCounter (writeAddr rmw_fire rmwEvent)
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open VeriTile.Bench.Dist.GuardedFootprint (view_setView_of_enter)
open private bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### Ready store value and GEMM read rank (kernel-checked) -/

def rdyView : Option (Emission × List Emission) → Option (Agent × Event × List Emission × Option Nat)
  | some (⟨a, e, .store v⟩, t) => some (a, e, t, v.readAs .nat)
  | some (⟨a, e, _⟩, t) => some (a, e, t, none)
  | none => none

@[irreducible] def RdyView (keep : Bool) (r j : Nat) : Prop :=
  rdyView (prodGroup keep r j (.rmw Bool.true)) = some (prodAgent r j, readyEvent keep r, [], some 1)

private theorem rdyView_false_0_0 : RdyView Bool.false 0 0 := by unfold RdyView; kernel_rfl
private theorem rdyView_false_0_1 : RdyView Bool.false 0 1 := by unfold RdyView; kernel_rfl
private theorem rdyView_false_1_0 : RdyView Bool.false 1 0 := by unfold RdyView; kernel_rfl
private theorem rdyView_false_1_1 : RdyView Bool.false 1 1 := by unfold RdyView; kernel_rfl
private theorem rdyView_true_0_0 : RdyView Bool.true 0 0 := by unfold RdyView; kernel_rfl
private theorem rdyView_true_0_1 : RdyView Bool.true 0 1 := by unfold RdyView; kernel_rfl
private theorem rdyView_true_1_0 : RdyView Bool.true 1 0 := by unfold RdyView; kernel_rfl
private theorem rdyView_true_1_1 : RdyView Bool.true 1 1 := by unfold RdyView; kernel_rfl

/-- The last producer's ready store stores a cell that reads as natural `1`. -/
theorem rdy_group (keep : Bool) (r j : Fin 2) : ∃ v : MemCell,
    grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (⟨prodAgent r j, readyEvent keep r, .store v⟩, []) ∧
      v.readAs .nat = some 1 := by
  have h : RdyView keep r j := by
    cases keep <;> fin_cases r <;> fin_cases j
    exacts [rdyView_false_0_0, rdyView_false_0_1, rdyView_false_1_0, rdyView_false_1_1,
      rdyView_true_0_0, rdyView_true_0_1, rdyView_true_1_0, rdyView_true_1_1]
  unfold RdyView at h
  show ∃ v, prodGroup keep r j (.rmw Bool.true) = _ ∧ _
  rcases hg : prodGroup keep r j (.rmw Bool.true) with _ | ⟨⟨a, e, d⟩, t⟩
  · rw [hg] at h; cases h
  · rw [hg] at h
    cases d with
    | store v =>
      simp only [rdyView, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl, h1⟩ := h
      exact ⟨v, rfl, h1⟩
    | _ => simp [rdyView] at h

/-- The producer's GEMM store reads `gemm_out` of its own rank only. -/
@[irreducible] def GemmFoot (keep : Bool) (r j : Fin 2) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  ((prodCursor keep r j .start).prepare (prodArgs r j) (prodView keep r j m₀ m .start)).bind (fun cut =>
    ((prodCursor keep r j .start).enter (prodView keep r j m₀ m .start)).bind (fun s' =>
      (ftsL cut.evaluated.code s').map
        (chk (prodAgent r j) (fun p => decide (p.space = .global r)) (fun _ => Bool.true)))) =
    some Bool.true

private theorem gemmFoot_false_0_0 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.false 0 0 m₀ m := by
  unfold GemmFoot; kernel_rfl
private theorem gemmFoot_false_0_1 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.false 0 1 m₀ m := by
  unfold GemmFoot; kernel_rfl
private theorem gemmFoot_false_1_0 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.false 1 0 m₀ m := by
  unfold GemmFoot; kernel_rfl
private theorem gemmFoot_false_1_1 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.false 1 1 m₀ m := by
  unfold GemmFoot; kernel_rfl
private theorem gemmFoot_true_0_0 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.true 0 0 m₀ m := by
  unfold GemmFoot; kernel_rfl
private theorem gemmFoot_true_0_1 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.true 0 1 m₀ m := by
  unfold GemmFoot; kernel_rfl
private theorem gemmFoot_true_1_0 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.true 1 0 m₀ m := by
  unfold GemmFoot; kernel_rfl
private theorem gemmFoot_true_1_1 (m₀ m : RegionName → Nat → MemCell) : GemmFoot Bool.true 1 1 m₀ m := by
  unfold GemmFoot; kernel_rfl

theorem gemm_read (keep : Bool) (r j : Fin 2) (σ : DistState)
    (hI : prodGuard keep r j .start (σ.view (prodAgent r j))) :
    ∀ q ∈ ((prodPC keep r j).base.segment ((prodPC keep r j).cursorOf (.prod .start))).reads σ,
      q.space = .global r := by
  obtain ⟨m₀, hv⟩ : ∃ m₀, σ.view (prodAgent r j) = prodView keep r j m₀ (σ.view (prodAgent r j)).mem .start :=
    ⟨(σ.view (prodAgent r j)).mem, hI⟩
  have hk : GemmFoot keep r j m₀ (σ.view (prodAgent r j)).mem := by
    cases keep <;> fin_cases r <;> fin_cases j
    exacts [gemmFoot_false_0_0 _ _, gemmFoot_false_0_1 _ _, gemmFoot_false_1_0 _ _, gemmFoot_false_1_1 _ _,
      gemmFoot_true_0_0 _ _, gemmFoot_true_0_1 _ _, gemmFoot_true_1_0 _ _, gemmFoot_true_1_1 _ _]
  unfold GemmFoot at hk
  rw [← hv] at hk
  obtain ⟨cut, hc, hk⟩ := Option.bind_eq_some_iff.mp hk
  obtain ⟨s', he, hk⟩ := Option.bind_eq_some_iff.mp hk
  obtain ⟨F, hF, hk⟩ := Option.map_eq_some_iff.mp hk
  obtain ⟨start, hd, hsv⟩ := enterDist_entered (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl he
  intro q hq
  have := (seg_chk (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hc hd (by rw [hsv]; exact hF) hk).1 q hq
  simpa using this

/-! ### Measure (`meas`) and strict decrease on every step -/

def rpcRem : RPC → Nat
  | .ready => 22
  | .r0ComputePub => 20
  | .r0Fence => 18
  | .r0Branch Bool.true => 16
  | .r0Branch Bool.false => 14
  | .r1Wait => 14
  | .r1PhaseArr => 12
  | .r1PhaseWait => 10
  | .r1ComputePub => 8
  | .r1Fence => 6
  | .r1Branch Bool.true => 4
  | .r1Branch Bool.false => 2
  | .done => 2
  | .stuck => 1

def ppcRem : PPC → Nat
  | .start => 8
  | .rmw Bool.true => 6
  | .rmw Bool.false => 4
  | .ready => 4
  | .stuck => 1

def pcRem : PC → Nat
  | .ring s => rpcRem s
  | .prod s => ppcRem s

/-- Remaining steps when waiting on head event `ev` with next stage `nextPc` for agent `x`.
(`.r0Fence` and `.r1Fence` share `.fence (.shmem .release)` and are distinguished by `nextPc`.) -/
def waitRem : Who → Event → PC → Nat
  | .ring r _, ev, nextPc =>
    if ev = readyWaitEvent r then 21
    else if ev = rsRmwEvent r (peerOf r) then 19
    else if ev = .fence (.shmem .release) then
      match nextPc with
      | .ring (.r0Branch Bool.true) => 17
      | _ => 5
    else if ev = sig0Event r then 15
    else if ev = r1WaitEvent r then 13
    else if ev = .bump ⟨.phase ⟨r, [0]⟩ 0, .add, 1, .atomic .cta .release⟩ ∨
            ev = .bump ⟨.phase ⟨r, [1]⟩ 0, .add, 1, .atomic .cta .release⟩ then 11
    else if ev = .wait (.phase ⟨r, [0]⟩ 0) .ge 1 (.atomic .cta .acquire) ∨
            ev = .wait (.phase ⟨r, [1]⟩ 0) .ge 1 (.atomic .cta .acquire) then 9
    else if ev = rsRmwEvent r r then 7
    else if ev = sig1Event r then 3
    else 1
  | .prod r _, ev, _ =>
    if ev = rmwEvent r then 7
    else if ev = readyEvent Bool.false r ∨ ev = readyEvent Bool.true r then 5
    else 1

def curRem (x : Who) : Option (VeriTile.Dist.Cursor PC) → Nat
  | none => 0
  | some (.ready p) => pcRem p
  | some (.waiting h _ k) => waitRem x h.event (k [])

/-- All 8 launched agents in a fixed list. -/
def allWho : List Who :=
  [.prod 0 0, .prod 0 1, .prod 1 0, .prod 1 1, .ring 0 0, .ring 0 1, .ring 1 0, .ring 1 1]

theorem mem_allWho (x : Who) : x ∈ allWho := by
  rcases x with ⟨r, pid⟩ | ⟨r, j⟩ <;> fin_cases r <;> (try fin_cases pid) <;> (try fin_cases j) <;>
    simp [allWho]

theorem allWho_nodup : allWho.Nodup := by decide

def meas (s : Config PC) : Nat :=
  (allWho.map fun x => curRem x (s.pc x.agent)).sum

private theorem list_sum_upd_lt {l : List Who} (hnd : l.Nodup) {x : Who} (hmem : x ∈ l)
    {f g : Who → Nat} (hlt : g x < f x) (hoth : ∀ y, y ≠ x → g y = f y) :
    (l.map g).sum < (l.map f).sum := by
  induction l with
  | nil => cases hmem
  | cons a t ih =>
    simp only [List.nodup_cons] at hnd
    simp only [List.mem_cons] at hmem
    simp only [List.map_cons, List.sum_cons]
    rcases hmem with rfl | ht
    · have htail : t.map g = t.map f :=
        List.map_congr_left fun y hy => hoth y (fun e => hnd.1 (e ▸ hy))
      rw [htail]; omega
    · have hne : a ≠ x := fun e => hnd.1 (e ▸ ht)
      rw [hoth a hne]
      have := ih hnd.2 ht
      omega

private theorem waitRem_ring_eq (keep : Bool) (r pid : Fin 2) (sr : RPC) {h : Emission} {t : List Emission}
    (hg : grpOf keep (.ring r pid) (.ring sr) = some (h, t)) :
    waitRem (.ring r pid) h.event ((stagesOf keep (.ring r pid)).cont (.ring sr) []) = rpcRem sr - 1 := by
  have hne_peer : peerOf r.1 ≠ r.1 := fun e => peerFin_ne r (Fin.ext ((peerFin_val r).trans e))
  cases sr with
  | ready =>
    simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
    simp [waitRem, rpcRem, readyWaitEvent, readyAddr]
  | r0ComputePub =>
    obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid
    rw [hf] at hg; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hg)
    simp [waitRem, rpcRem, rsRmwEvent, readyWaitEvent]
  | r0Fence =>
    simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
    simp [waitRem, rpcRem, readyWaitEvent, rsRmwEvent, stagesOf, ringPC, localStages, ringCont]
  | r0Branch b =>
    cases b
    · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
      simp [waitRem, rpcRem, r1WaitEvent, readyWaitEvent, rsRmwEvent, sig0Event, readyAddr, symmSignalAddr]
    · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
      simp [waitRem, rpcRem, sig0Event, readyWaitEvent, rsRmwEvent, symmSignalAddr]
  | r1Wait =>
    simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
    simp [waitRem, rpcRem, r1WaitEvent, readyWaitEvent, rsRmwEvent, sig0Event, readyAddr, symmSignalAddr]
  | r1PhaseArr =>
    simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
    fin_cases pid <;> simp [waitRem, rpcRem, readyWaitEvent, rsRmwEvent, sig0Event, r1WaitEvent]
  | r1PhaseWait =>
    simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
    fin_cases pid <;> simp [waitRem, rpcRem, readyWaitEvent, rsRmwEvent, sig0Event, r1WaitEvent]
  | r1ComputePub =>
    obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep r pid
    rw [hf] at hg; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hg)
    simp [waitRem, rpcRem, rsRmwEvent, readyWaitEvent, sig0Event, r1WaitEvent, rsCounterAddr, hne_peer.symm]
  | r1Fence =>
    simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
    simp [waitRem, rpcRem, readyWaitEvent, rsRmwEvent, stagesOf, ringPC, localStages, ringCont]
  | r1Branch b =>
    cases b
    · cases hg
    · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hg; rw [← hg.1]
      simp [waitRem, rpcRem, sig1Event, sig0Event, readyWaitEvent, rsRmwEvent, r1WaitEvent,
        symmSignalAddr, hne_peer.symm]
  | done => cases hg
  | stuck => cases hg

private theorem waitRem_prod_eq (keep : Bool) (r j : Fin 2) (sp : PPC) {h : Emission} {t : List Emission}
    (hg : grpOf keep (.prod r j) (.prod sp) = some (h, t)) :
    waitRem (.prod r j) h.event ((stagesOf keep (.prod r j)).cont (.prod sp) []) = ppcRem sp - 1 := by
  have G := prod_groups keep r j
  cases sp with
  | start =>
    obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
    rw [hf] at hg; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hg)
    simp [waitRem, ppcRem]
  | rmw b =>
    cases b
    · change prodGroup keep r j (.rmw Bool.false) = _ at hg; rw [G.2.2.1] at hg; cases hg
    · obtain ⟨v, hv, -⟩ := rdy_group keep r j
      rw [hv] at hg; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hg)
      cases keep <;> simp [waitRem, ppcRem, readyEvent, rmwEvent]
  | ready => change prodGroup keep r j .ready = _ at hg; rw [G.2.2.2.1] at hg; cases hg
  | stuck => change prodGroup keep r j .stuck = _ at hg; rw [G.2.2.2.2] at hg; cases hg

theorem meas_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice}
    (hu : UInv keep w s) (hg : GInv keep s) (hc : CInv keep s)
    (st : step (launch keep w) s ch u) : meas u < meas s := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hg x; rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := hx.resolve_right (hc.noStuck x p atPC)
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have hgd : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem hgd
    refine list_sum_upd_lt allWho_nodup (mem_allWho x) ?_ (fun y hy => ?_)
    · change curRem x (Function.update s.pc x.agent _ x.agent) < curRem x (s.pc x.agent)
      rw [Function.update_self, hnx, atPC]
      cases hgrp : grpOf keep x p with
      | none =>
        simp only [fixedNext, Next.cursor, curRem]
        cases x with
        | ring r pid =>
          cases p with
          | prod _ => exact hI.elim
          | ring sr =>
            cases sr with
            | r0Branch b => cases b <;> simp [pcRem, rpcRem]
            | r1Branch b => cases b <;> simp [pcRem, rpcRem]
            | _ => simp [pcRem, rpcRem]
        | prod r j =>
          cases p with
          | ring _ => exact hI.elim
          | prod sp =>
            cases sp with
            | rmw b => cases b <;> simp [pcRem, ppcRem]
            | _ => simp [pcRem, ppcRem]
      | some ht =>
        rcases ht with ⟨h', t'⟩
        simp only [fixedNext, Next.cursor, curRem]
        cases x with
        | ring r pid =>
          cases p with
          | prod _ => exact hI.elim
          | ring sr =>
            rw [waitRem_ring_eq keep r pid sr hgrp]
            cases sr with
            | r0Branch b => cases b <;> simp [pcRem, rpcRem]
            | r1Branch b => cases b <;> simp [pcRem, rpcRem]
            | _ => simp [pcRem, rpcRem]
        | prod r j =>
          cases p with
          | ring _ => exact hI.elim
          | prod sp =>
            rw [waitRem_prod_eq keep r j sp hgrp]
            cases sp with
            | rmw b => cases b <;> simp [pcRem, ppcRem]
            | _ => simp [pcRem, ppcRem]
    · change curRem y (Function.update s.pc x.agent _ y.agent) = curRem y (s.pc y.agent)
      rw [Function.update_of_ne (fun e => hy (Who.agent_inj e))]
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur := harr x; rw [atPC] at hcur
    obtain ⟨p, hgp, rfl, -⟩ := hcur
    refine list_sum_upd_lt allWho_nodup (mem_allWho x) ?_ (fun y hy => ?_)
    · change curRem x (Function.update s.pc x.agent _ x.agent) < curRem x (s.pc x.agent)
      rw [Function.update_self, atPC]
      simp only [curRem]
      cases x with
      | ring r pid =>
        cases p with
        | prod _ => cases hgp
        | ring sr =>
          rw [waitRem_ring_eq keep r pid sr hgp]
          cases sr with
          | r0ComputePub =>
            simp only [stagesOf, ringPC, localStages, ringCont, pcRem]
            split <;> (try split) <;> simp [rpcRem]
          | r1ComputePub =>
            simp only [stagesOf, ringPC, localStages, ringCont, pcRem]
            split <;> (try split) <;> simp [rpcRem]
          | r0Branch b => cases b <;> simp [stagesOf, ringPC, localStages, ringCont, pcRem, rpcRem]
          | r1Branch b =>
            cases b
            · cases hgp
            · simp [stagesOf, ringPC, localStages, ringCont, pcRem, rpcRem]
          | ready | r0Fence | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence =>
            simp [stagesOf, ringPC, localStages, ringCont, pcRem, rpcRem]
          | done | stuck => cases hgp
      | prod r j =>
        cases p with
        | ring _ => cases hgp
        | prod sp =>
          rw [waitRem_prod_eq keep r j sp hgp]
          have G := prod_groups keep r j
          cases sp with
          | start =>
            simp only [stagesOf, prodPC, localStages, prodCont, pcRem]
            split <;> (try split) <;> simp [ppcRem]
          | rmw b =>
            cases b
            · change prodGroup keep r j (.rmw Bool.false) = _ at hgp; rw [G.2.2.1] at hgp; cases hgp
            · simp [stagesOf, prodPC, localStages, prodCont, pcRem, ppcRem]
          | ready => change prodGroup keep r j .ready = _ at hgp; rw [G.2.2.2.1] at hgp; cases hgp
          | stuck => change prodGroup keep r j .stuck = _ at hgp; rw [G.2.2.2.2] at hgp; cases hgp
    · change curRem y (Function.update s.pc x.agent _ y.agent) = curRem y (s.pc y.agent)
      rw [Function.update_of_ne (fun e => hy (Who.agent_inj e))]
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding; simp at outstanding

/-! ### Word and barrier invariant (`WInv`) -/

def afterPhaseCur (r pid : Fin 2) : Option (VeriTile.Dist.Cursor PC) → Prop
  | none => True
  | some (.ready (.ring s)) => afterPhaseArr s = Bool.true
  | some (.waiting h t k) =>
      ∃ s, afterPhaseArr s = Bool.true ∧ ringGroup r pid s = some (h, t) ∧
        k = (stagesOf Bool.false (.ring r pid)).cont (.ring s)
  | _ => False

/-- Values of the words and phase counters needed for progress. -/
structure WInv (keep : Bool) (w : CellWrites) (s : Config PC) : Prop where
  noInit : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)
  rdyDone : ∀ r : Fin 2, (∀ j, ¬ PendP keep s r j) →
    (∀ j, ¬ ReadyNextC keep r j (s.pc (prodAgent r j))) → (s.mem.cell (readyAddr r)).readAs .nat = some 1
  sig0Done : ∀ dst : Fin 2, (∀ pid, ¬ PendR0 s (peerFin dst) pid) →
    (∀ pid, ¬ R0LastC (peerFin dst) pid (s.pc (ringAgent (peerFin dst) pid))) →
    (s.mem.cell (symmSignalAddr dst dst)).readAs .nat = some 1
  phaseVal : ∀ r pid : Fin 2, afterPhaseCur r pid (s.pc (ringAgent r pid)) →
    ∃ k, s.toMachine.count? (launch keep w).initialCount (.phase ⟨r, [pid]⟩ 0) = some k ∧ 1 ≤ k

theorem winv_init (keep : Bool) (w : CellWrites) (init : DistState) :
    WInv keep w ((launch keep w).initial init) := by
  have hpc : ∀ x : Who, ((launch keep w).initial init).pc x.agent = some (.ready (startOf x)) := by
    intro x; simp only [Launch.initial, launch, who?_agent, Option.map_some]
  refine
    { noInit := fun o ho => by simp [Launch.initial] at ho
      rdyDone := fun r hnp _ => by
        exfalso; apply hnp 0
        change PendPC keep r 0 (((launch keep w).initial init).pc (Who.prod r 0).agent)
        rw [hpc (.prod r 0)]; trivial
      sig0Done := fun dst hnp _ => by
        exfalso; apply hnp 0
        change PendR0C (peerFin dst) 0 (((launch keep w).initial init).pc (Who.ring (peerFin dst) 0).agent)
        rw [hpc (.ring (peerFin dst) 0)]; rfl
      phaseVal := fun r pid hp => by
        change afterPhaseCur r pid (((launch keep w).initial init).pc (Who.ring r pid).agent) at hp
        rw [hpc (.ring r pid)] at hp; simp [startOf, afterPhaseCur, afterPhaseArr] at hp }

private theorem count_phase_append_none {keep : Bool} {w : CellWrites} {s : Config PC} {r pid : Fin 2}
    {o : Occurrence} (hno : o.event? = none) :
    Machine.count? { s.toMachine with history := s.history ++ [o] }
        (launch keep w).initialCount (.phase ⟨r, [pid]⟩ 0) =
      s.toMachine.count? (launch keep w).initialCount (.phase ⟨r, [pid]⟩ 0) := by
  simp [Machine.count?, Machine.trace, List.filterMap_append, hno]

private theorem count_phase_append_event {keep : Bool} {w : CellWrites} {m : Machine} {r pid : Fin 2}
    {a : Agent} {e : Emission} :
    Machine.count? { m with history := m.history ++ [.issued a e] }
        (launch keep w).initialCount (.phase ⟨r, [pid]⟩ 0) =
      some (Counter.value (launch keep w).initialCount (m.trace ++ [(e.actor, e.event)]) (.phase ⟨r, [pid]⟩ 0)) := by
  simp [Machine.count?, Machine.trace, List.filterMap_append, Occurrence.event?]

private theorem counter_value_snoc (init : Counter → Nat) (tr : Trace) (a : Agent) (ev : Event) (c : Counter) :
    Counter.value init (tr ++ [(a, ev)]) c =
      match ev.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount else Counter.value init tr c
      | none => Counter.value init tr c := by
  simp [Counter.value, List.foldl_append]
  cases ev.bump? <;> rfl

theorem winv_step_seg {keep : Bool} {w : CellWrites} {s : Config PC} {x : Who} {p : PC} {mem : DistState}
    (hw : WInv keep w s) (atPC : s.pc x.agent = some (.ready p))
    (hI : Inv keep x p (s.mem.view x.agent))
    (success : ((stagesOf keep x).program.segment p).run s.mem = some mem) :
    WInv keep w { s with
      mem := mem
      history := s.history ++ [.segment x.agent (((stagesOf keep x).program.segment p).reads s.mem)
        (((stagesOf keep x).program.segment p).writes s.mem)]
      pc := Function.update s.pc x.agent
        (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor } := by
  set c' := (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor
  set pc' := Function.update s.pc x.agent c'
  have hmem_rdy : ∀ r : Fin 2, mem.cell (readyAddr r) = s.mem.cell (readyAddr r) := fun r =>
    seg_keep hI success (footW_ready x p r)
  have hmem_sig : ∀ dst : Fin 2, mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) := fun dst =>
    seg_keep hI success (footW_symmSignal x p dst dst)
  have hPendP_mp : ∀ r j, PendP keep s r j → PendPC keep r j (pc' (prodAgent r j)) := fun r j hp => by
    change PendPC keep r j (Function.update s.pc x.agent c' (Who.prod r j).agent)
    by_cases he : (Who.prod r j).agent = x.agent
    · have hx : Who.prod r j = x := Who.agent_inj he; subst hx
      rw [Function.update_self]
      change PendPC keep r j (s.pc (Who.prod r j).agent) at hp; rw [atPC] at hp
      cases p with
      | ring _ => exact hI.elim
      | prod sp =>
        cases sp <;> (try exact hp.elim)
        obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
        simp [c', fixedNext, Next.cursor, hf, PendPC]
    · rw [Function.update_of_ne he]; exact hp
  have hRN_mp : ∀ r j, ReadyNextC keep r j (s.pc (prodAgent r j)) → ReadyNextC keep r j (pc' (prodAgent r j)) := fun r j hp => by
    change ReadyNextC keep r j (Function.update s.pc x.agent c' (Who.prod r j).agent)
    by_cases he : (Who.prod r j).agent = x.agent
    · have hx : Who.prod r j = x := Who.agent_inj he; subst hx
      rw [Function.update_self]
      change ReadyNextC keep r j (s.pc (Who.prod r j).agent) at hp; rw [atPC] at hp
      cases p with
      | ring _ => exact hI.elim
      | prod sp =>
        cases sp <;> (try rename_i b; cases b) <;> (try exact hp.elim)
        obtain ⟨v, hv, -⟩ := rdy_group keep r j
        simp [c', fixedNext, Next.cursor, hv, ReadyNextC]
    · rw [Function.update_of_ne he]; exact hp
  have hPendR0_mp : ∀ r pid, PendR0 s r pid → PendR0C r pid (pc' (ringAgent r pid)) := fun r pid hp => by
    change PendR0C r pid (Function.update s.pc x.agent c' (Who.ring r pid).agent)
    by_cases he : (Who.ring r pid).agent = x.agent
    · have hx : Who.ring r pid = x := Who.agent_inj he; subst hx
      rw [Function.update_self]
      change PendR0C r pid (s.pc (Who.ring r pid).agent) at hp; rw [atPC] at hp
      cases p with
      | prod _ => exact hI.elim
      | ring sr =>
        cases sr with
        | ready => simp only [c', fixedNext, Next.cursor, grpOf, PendR0C]; exact ⟨.ready, rfl, rfl, rfl⟩
        | r0ComputePub =>
          obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid
          simp only [c', fixedNext, Next.cursor, hf, PendR0C]; exact ⟨.r0ComputePub, rfl, hf, rfl⟩
        | r0Fence | r0Branch _ | r1Wait | r1PhaseArr | r1PhaseWait | r1ComputePub | r1Fence | r1Branch _ | done | stuck =>
          simp [PendR0C, isPreR0] at hp
    · rw [Function.update_of_ne he]; exact hp
  have hR0Last_mp : ∀ r pid, R0LastC r pid (s.pc (ringAgent r pid)) → R0LastC r pid (pc' (ringAgent r pid)) := fun r pid hp => by
    change R0LastC r pid (Function.update s.pc x.agent c' (Who.ring r pid).agent)
    by_cases he : (Who.ring r pid).agent = x.agent
    · have hx : Who.ring r pid = x := Who.agent_inj he; subst hx
      rw [Function.update_self]
      change R0LastC r pid (s.pc (Who.ring r pid).agent) at hp; rw [atPC] at hp
      cases p with
      | prod _ => exact hI.elim
      | ring sr =>
        cases sr <;> (try rename_i b; cases b) <;> (try exact hp.elim)
        · simp only [c', fixedNext, Next.cursor, grpOf, R0LastC]; exact .inl ⟨rfl, rfl⟩
        · simp only [c', fixedNext, Next.cursor, grpOf, R0LastC]; exact .inr ⟨rfl, rfl⟩
    · rw [Function.update_of_ne he]; exact hp
  have hAfter_rev : ∀ r pid, afterPhaseCur r pid (pc' (ringAgent r pid)) →
      afterPhaseCur r pid (s.pc (ringAgent r pid)) := fun r pid ha => by
    change afterPhaseCur r pid (Function.update s.pc x.agent c' (Who.ring r pid).agent) at ha
    by_cases he : (Who.ring r pid).agent = x.agent
    · have hx : Who.ring r pid = x := Who.agent_inj he; subst hx
      rw [Function.update_self] at ha
      change afterPhaseCur r pid (s.pc (Who.ring r pid).agent); rw [atPC]
      cases p with
      | prod _ => exact hI.elim
      | ring sr =>
        cases hg : grpOf keep (.ring r pid) (.ring sr) with
        | none =>
          cases sr with
          | r1Branch b =>
            cases b
            · rfl
            · simp [grpOf, ringGroup] at hg
          | done => rfl
          | stuck => exact hI.elim
          | ready | r0Fence | r1Wait | r1PhaseArr | r1PhaseWait | r1Fence =>
            simp [grpOf, ringGroup] at hg
          | r0Branch b =>
            cases b <;> simp [grpOf, ringGroup] at hg
          | r0ComputePub =>
            obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid; rw [hf] at hg; cases hg
          | r1ComputePub =>
            obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep r pid; rw [hf] at hg; cases hg
        | some ht =>
          rcases ht with ⟨h', t'⟩
          simp only [c', fixedNext, Next.cursor, hg, afterPhaseCur] at ha
          obtain ⟨s', hs', hg', hk'⟩ := ha
          rcases ringGroup_stage_inj r pid hg' hg hk'.symm with rfl | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> exact hs'
    · rw [Function.update_of_ne he] at ha; exact ha
  refine
    { noInit := fun o ho a t => by
        rcases List.mem_append.mp ho with ho | ho
        · exact hw.noInit o ho a t
        · simp only [List.mem_singleton] at ho; subst ho; simp [Occurrence.event?]
      rdyDone := fun r hnp hnr => by
        rw [hmem_rdy r]
        exact hw.rdyDone r (fun j hp => hnp j (hPendP_mp r j hp)) (fun j hr => hnr j (hRN_mp r j hr))
      sig0Done := fun dst hnp hnr => by
        rw [hmem_sig dst]
        exact hw.sig0Done dst (fun pid hp => hnp pid (hPendR0_mp (peerFin dst) pid hp))
          (fun pid hr => hnr pid (hR0Last_mp (peerFin dst) pid hr))
      phaseVal := fun r pid ha => by
        have hprev := hw.phaseVal r pid (hAfter_rev r pid ha)
        simpa [Machine.count?, Machine.trace, List.filterMap_append, Occurrence.event?] using hprev }

theorem winv_step_fire {keep : Bool} {w : CellWrites} {s u : Config PC} {x : Who} {p : PC}
    {h : Emission} {t : List Emission} {final : Machine} {vs : List (Option MemCell)}
    (hw : WInv keep w s) (hc : CInv keep s)
    (atPC : s.pc x.agent = some (.waiting h t ((stagesOf keep x).cont p)))
    (hgp : grpOf keep x p = some (h, t))
    (events : FireGroup (launch keep w) x.agent s.toMachine (h :: t) final vs)
    (hmem : u.mem = final.mem)
    (hhist : u.history = s.history ++ (h :: t).map (Occurrence.issued x.agent))
    (hpc : u.pc = Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs)))) :
    WInv keep w u := by
  have ht : t = [] := grpOf_tail_nil hgp
  subst ht
  have hhist1 : u.history = s.history ++ [.issued x.agent h] := by simpa using hhist
  have hni : ∀ (a : Agent) (tr : Transfer), h.event ≠ .initiate tr := fun _ tr =>
    (groupOf_ok keep x p hgp vs).noInit h (by simp) tr
  have hnoInit : ∀ o ∈ u.history, ∀ a tr, o.event? ≠ some (a, .initiate tr) := by
    intro o ho a tr
    rw [hhist1] at ho
    rcases List.mem_append.mp ho with ho | ho
    · exact hw.noInit o ho a tr
    · simp only [List.mem_singleton] at ho; subst ho
      intro h0; exact hni a tr (Prod.mk.inj (Option.some.inj h0)).2
  have hcell_rdy : (∀ r : Fin 2, writeAddr h.event ≠ some (readyAddr r)) →
      ∀ r : Fin 2, u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r) := fun hne r => by
    rw [hmem]; exact fireGroup_cell_ne events (by simpa using hne r)
  have hcell_sig : (∀ dst : Fin 2, writeAddr h.event ≠ some (symmSignalAddr dst dst)) →
      ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) := fun hne dst => by
    rw [hmem]; exact fireGroup_cell_ne events (by simpa using hne dst)
  have hphase_preserve : (∀ r pid : Fin 2, h.event.bump?.map Bump.counter ≠ some (.phase ⟨r, [pid]⟩ 0)) →
      ∀ r pid : Fin 2,
        (∃ k, s.toMachine.count? (launch keep w).initialCount (.phase ⟨r, [pid]⟩ 0) = some k ∧ 1 ≤ k) →
        ∃ k, u.toMachine.count? (launch keep w).initialCount (.phase ⟨r, [pid]⟩ 0) = some k ∧ 1 ≤ k := by
    intro hnb r pid ⟨k, hprev, hk⟩
    have htr : u.toMachine.trace = s.toMachine.trace ++ [(h.actor, h.event)] := by
      simp [Machine.trace, hhist1, List.filterMap_append, Occurrence.event?]
    refine ⟨k, ?_, hk⟩
    simp only [Machine.count?] at hprev ⊢
    rw [htr, counter_value_snoc]
    cases hb : h.event.bump? with
    | none => exact hprev
    | some b =>
      have hne : b.counter ≠ .phase ⟨r, [pid]⟩ 0 := by
        intro e; exact hnb r pid (by simp [hb, e])
      simp [hne]; exact Option.some.inj hprev
  cases x with
  | prod rx jx =>
    have hPR0 : ∀ r pid, PendR0 u r pid ↔ PendR0 s r pid := fun r pid => by
      rw [PendR0, hpc, Function.update_of_ne (by simp [ringAgent, Who.agent, prodAgent])]; rfl
    have hR0L : ∀ r pid, R0LastC r pid (u.pc (ringAgent r pid)) ↔ R0LastC r pid (s.pc (ringAgent r pid)) := fun r pid => by
      rw [hpc, Function.update_of_ne (by simp [ringAgent, Who.agent, prodAgent])]
    have hAfter : ∀ r pid, afterPhaseCur r pid (u.pc (ringAgent r pid)) ↔ afterPhaseCur r pid (s.pc (ringAgent r pid)) := fun r pid => by
      rw [hpc, Function.update_of_ne (by simp [ringAgent, Who.agent, prodAgent])]
    have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
      hcell_sig fun dst hw' => by
        rcases grp_writeAddr_cases hgp (by simp) hw' with
          ⟨_, _, _, _, h1⟩ | ⟨_, _, _, _, h2⟩ | ⟨_, _, h3, _, _⟩ |
          ⟨_, _, h4, _, _⟩ | ⟨_, _, h5, _, _⟩ | ⟨_, _, h6, _, _⟩
        · simp [counterAddr, symmSignalAddr] at h1
        · simp [readyAddr, symmSignalAddr] at h2
        · cases h3
        · cases h4
        · cases h5
        · cases h6
    cases p with
    | ring _ => cases hgp
    | prod sp =>
      have G := prod_groups keep rx jx
      cases sp with
      | start =>
        obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep rx jx
        rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
        have hPend_self : PendP keep s rx jx := by
          change PendPC keep rx jx (s.pc (Who.prod rx jx).agent); rw [atPC]; exact ⟨hf, rfl⟩
        have hcnt : s.mem.cell (A2AConsumerCounter.counterAddr rx) = .of .nat (countP keep s rx) :=
          hc.prodCnt rx ⟨jx, hPend_self⟩
        have hval : countP keep s rx = 0 ∨ countP keep s rx = 1 := by
          fin_cases jx
          · change PendP keep s rx 0 at hPend_self; rw [countP, if_pos hPend_self]; split <;> simp
          · change PendP keep s rx 1 at hPend_self; rw [countP, if_pos hPend_self]; split <;> simp
        obtain ⟨hvs, -, -⟩ := rmw_fire events
        have hnext_ok : (stagesOf keep (.prod rx jx)).cont (.prod .start) vs =
            .prod (.rmw (decide (countP keep s rx = 1))) := by
          rw [hvs, hcnt]
          rcases hval with h0 | h1
          · rw [h0]; simp [stagesOf, prodPC, localStages, prodCont, lastVal]
          · rw [h1]; simp [stagesOf, prodPC, localStages, prodCont, lastVal]
            intro h'; exact lastVal_ne h'
        have hmr : ∀ r : Fin 2, u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r) :=
          hcell_rdy fun r hw' => by simp [writeAddr, rmwEvent, A2AConsumerCounter.counterAddr, readyAddr] at hw'
        refine ⟨hnoInit, fun r hnp hnr => ?_, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · by_cases hr : r = rx
          · rcases hr with rfl
            rcases hval with h0 | h1
            · exfalso
              have hoth_pend : ∃ j', j' ≠ jx ∧ PendP keep s r j' := by
                fin_cases jx
                · refine ⟨1, by decide, ?_⟩
                  by_contra h1'; change PendP keep s r 0 at hPend_self
                  rw [countP, if_pos hPend_self, if_neg h1'] at h0; omega
                · refine ⟨0, by decide, ?_⟩
                  by_contra h0'; change PendP keep s r 1 at hPend_self
                  rw [countP, if_neg h0', if_pos hPend_self] at h0; omega
              obtain ⟨j', hj', hp'⟩ := hoth_pend
              apply hnp j'
              rw [PendP, hpc, show prodAgent r j' = (Who.prod r j').agent from rfl,
                Function.update_of_ne (fun e => hj' (Who.prod.inj (Who.agent_inj (w := .prod r j') e)).2)]
              exact hp'
            · exfalso; apply hnr jx
              rw [hpc, show prodAgent r jx = (Who.prod r jx).agent from rfl, Function.update_self, hnext_ok, h1]
              trivial
          · rw [hmr r]
            refine hw.rdyDone r (fun j hp => hnp j ?_) (fun j hn => hnr j ?_)
            · rw [PendP, hpc, show prodAgent r j = (Who.prod r j).agent from rfl,
                Function.update_of_ne (fun e => hr (Who.prod.inj (Who.agent_inj (w := .prod r j) e)).1)]; exact hp
            · rw [hpc, show prodAgent r j = (Who.prod r j).agent from rfl,
                Function.update_of_ne (fun e => hr (Who.prod.inj (Who.agent_inj (w := .prod r j) e)).1)]; exact hn
        · rw [hms dst]
          exact hw.sig0Done dst (fun pid hp => hnp pid ((hPR0 _ pid).mpr hp)) (fun pid hr => hnr pid ((hR0L _ pid).mpr hr))
        · exact hphase_preserve (fun _ _ => by simp [rmwEvent, Event.bump?]) r pid
            (hw.phaseVal r pid ((hAfter r pid).mp ha))
      | rmw last =>
        cases last
        · change prodGroup keep rx jx (.rmw Bool.false) = _ at hgp; rw [G.2.2.1] at hgp; cases hgp
        · obtain ⟨v, hv, hv1⟩ := rdy_group keep rx jx
          rw [hv] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
          have hwr : u.mem.cell (readyAddr rx) = v := by
            rw [hmem]
            cases events with
            | cons _ _ _ f rest =>
              cases rest with
              | nil =>
                cases f with
                | store => exact (launch keep w).cells.read_same _ _ _
          have hmr_ne : ∀ r : Fin 2, r ≠ rx → u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r) := fun r hr => by
            rw [hmem]
            exact fireGroup_cell_ne events fun e he hw' => by
              simp only [List.mem_singleton] at he; subst he
              simp [writeAddr, readyEvent, readyAddr] at hw'; exact hr (Fin.ext hw'.symm)
          refine ⟨hnoInit, fun r hnp hnr => ?_, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
          · by_cases hr : r = rx
            · subst hr; rw [hwr]; exact hv1
            · rw [hmr_ne r hr]
              refine hw.rdyDone r (fun j hp => hnp j ?_) (fun j hn => hnr j ?_)
              · rw [PendP, hpc, show prodAgent r j = (Who.prod r j).agent from rfl,
                  Function.update_of_ne (fun e => hr (Who.prod.inj (Who.agent_inj (w := .prod r j) e)).1)]; exact hp
              · rw [hpc, show prodAgent r j = (Who.prod r j).agent from rfl,
                  Function.update_of_ne (fun e => hr (Who.prod.inj (Who.agent_inj (w := .prod r j) e)).1)]; exact hn
          · rw [hms dst]
            exact hw.sig0Done dst (fun pid hp => hnp pid ((hPR0 _ pid).mpr hp)) (fun pid hr => hnr pid ((hR0L _ pid).mpr hr))
          · exact hphase_preserve (fun _ _ => by simp [readyEvent, Event.bump?]) r pid
              (hw.phaseVal r pid ((hAfter r pid).mp ha))
      | ready => change prodGroup keep rx jx .ready = _ at hgp; rw [G.2.2.2.1] at hgp; cases hgp
      | stuck => change prodGroup keep rx jx .stuck = _ at hgp; rw [G.2.2.2.2] at hgp; cases hgp
  | ring rx pidx =>
    have hprod_pc : ∀ r j, u.pc (prodAgent r j) = s.pc (prodAgent r j) := fun r j => by
      rw [hpc, Function.update_of_ne (by simp [prodAgent, Who.agent, ringAgent])]
    have hmr : ∀ r : Fin 2, u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r) :=
      hcell_rdy fun r hw' => by
        rcases grp_writeAddr_cases hgp (by simp) hw' with
          ⟨_, _, h1, _, _⟩ | ⟨_, _, h2, _, _⟩ | ⟨_, _, _, _, h3⟩ |
          ⟨_, _, _, _, h4⟩ | ⟨_, _, _, _, h5⟩ | ⟨_, _, _, _, h6⟩
        · cases h1
        · cases h2
        · simp [rsCounterAddr, readyAddr] at h3
        · simp [symmSignalAddr, readyAddr] at h4
        · simp [rsCounterAddr, readyAddr] at h5
        · simp [symmSignalAddr, readyAddr] at h6
    have hrdyDone : ∀ r : Fin 2, (∀ j, ¬ PendP keep u r j) →
        (∀ j, ¬ ReadyNextC keep r j (u.pc (prodAgent r j))) → (u.mem.cell (readyAddr r)).readAs .nat = some 1 := by
      intro r hnp hnr; rw [hmr r]
      exact hw.rdyDone r (fun j hp => hnp j (by simpa [PendP, hprod_pc] using hp))
        (fun j hr => hnr j (by simpa [hprod_pc] using hr))
    cases p with
    | prod _ => cases hgp
    | ring sr =>
      cases sr with
      | r0ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep rx pidx
        rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
        have hPend_self : PendR0 s rx pidx := by
          change PendR0C rx pidx (s.pc (Who.ring rx pidx).agent); rw [atPC]
          exact ⟨.r0ComputePub, rfl, hf, rfl⟩
        have hcnt : s.mem.cell (rsCounterAddr rx (peerOf rx)) = .of .nat (countR0 s rx) := hc.rsCnt0 rx
        have hval : countR0 s rx = 0 ∨ countR0 s rx = 1 := by
          fin_cases pidx
          · change PendR0 s rx 0 at hPend_self; rw [countR0, if_pos hPend_self]; split <;> simp
          · change PendR0 s rx 1 at hPend_self; rw [countR0, if_pos hPend_self]; split <;> simp
        obtain ⟨hvs, -, -⟩ := rmw_fire events
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r0ComputePub) vs =
            .ring (if countR0 s rx = 1 then .r0Fence else .r0Branch Bool.false) := by
          rw [hvs, hcnt]
          rcases hval with h0 | h1
          · rw [h0]; simp [stagesOf, ringPC, localStages, ringCont, lastVal]
          · rw [h1]; simp [stagesOf, ringPC, localStages, ringCont, lastVal]
            intro h'; exact lastVal_ne h'
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw' => by simp [writeAddr, rsRmwEvent, rsCounterAddr, symmSignalAddr] at hw'
        refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · by_cases hr : peerFin dst = rx
          · subst hr
            rcases hval with h0 | h1
            · exfalso
              have hoth_pend : ∃ pid', pid' ≠ pidx ∧ PendR0 s (peerFin dst) pid' := by
                fin_cases pidx
                · refine ⟨1, by decide, ?_⟩
                  by_contra h1'; change PendR0 s (peerFin dst) 0 at hPend_self
                  rw [countR0, if_pos hPend_self, if_neg h1'] at h0; omega
                · refine ⟨0, by decide, ?_⟩
                  by_contra h0'; change PendR0 s (peerFin dst) 1 at hPend_self
                  rw [countR0, if_neg h0', if_pos hPend_self] at h0; omega
              obtain ⟨pid', hpid', hp'⟩ := hoth_pend
              apply hnp pid'
              rw [PendR0, hpc, show ringAgent (peerFin dst) pid' = (Who.ring (peerFin dst) pid').agent from rfl,
                Function.update_of_ne (fun e => hpid' (Who.ring.inj (Who.agent_inj (w := .ring (peerFin dst) pid') e)).2)]
              exact hp'
            · exfalso; apply hnr pidx
              rw [hpc, show ringAgent (peerFin dst) pidx = (Who.ring (peerFin dst) pidx).agent from rfl,
                Function.update_self, hnext_ok, h1]
              trivial
          · rw [hms dst]
            refine hw.sig0Done dst (fun pid hp => hnp pid ?_) (fun pid hn => hnr pid ?_)
            · rw [PendR0, hpc, show ringAgent (peerFin dst) pid = (Who.ring (peerFin dst) pid).agent from rfl,
                Function.update_of_ne (fun e => hr (Who.ring.inj (Who.agent_inj (w := .ring (peerFin dst) pid) e)).1)]; exact hp
            · rw [hpc, show ringAgent (peerFin dst) pid = (Who.ring (peerFin dst) pid).agent from rfl,
                Function.update_of_ne (fun e => hr (Who.ring.inj (Who.agent_inj (w := .ring (peerFin dst) pid) e)).1)]; exact hn
        · apply hphase_preserve (fun _ _ => by simp [rsRmwEvent, Event.bump?])
          rw [hpc] at ha
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at ha
            split at ha <;> simp [afterPhaseCur, afterPhaseArr] at ha
          · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | r0Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r0Fence) vs = .ring (.r0Branch Bool.true) := rfl
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw' => by simp [writeAddr] at hw'
        refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · rw [hms dst]
          refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change PendR0C (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hp
              rw [atPC] at hp; obtain ⟨s', hs', hg', hk'⟩ := hp
              rcases ringGroup_stage_inj (peerFin dst) pidx hg' (show ringGroup _ _ .r0Fence = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              apply hnr pidx
              rw [hpc, show ringAgent (peerFin dst) pidx = (Who.ring (peerFin dst) pidx).agent from rfl,
                Function.update_self, hnext_ok]
              trivial
            · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
        · apply hphase_preserve (fun _ _ => by simp [Event.bump?])
          rw [hpc] at ha
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at ha
            simp [afterPhaseCur, afterPhaseArr] at ha
          · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | r0Branch b =>
        cases b
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
          obtain ⟨rfl, -⟩ := hgp
          have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring (.r0Branch Bool.false)) vs = .ring .r1PhaseArr := rfl
          have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
            hcell_sig fun dst hw' => by simp [writeAddr] at hw'
          refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
          · rw [hms dst]
            refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
            · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
                change PendR0C (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hp
                rw [atPC] at hp; obtain ⟨s', hs', hg', hk'⟩ := hp
                rcases ringGroup_stage_inj (peerFin dst) pidx hg' (show ringGroup _ _ (.r0Branch Bool.false) = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
              · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
            · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
                change R0LastC (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hr
                rw [atPC] at hr
                rcases hr with ⟨hr1, hr2⟩ | ⟨hr1, hr2⟩ <;>
                  (rcases ringGroup_stage_inj (peerFin dst) pidx hr1 (show ringGroup _ _ (.r0Branch Bool.false) = _ from rfl) hr2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
              · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
          · apply hphase_preserve (fun _ _ => by simp [Event.bump?])
            rw [hpc] at ha
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at ha
              simp [afterPhaseCur, afterPhaseArr] at ha
            · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
        · -- `.r0Branch true`: sets `symm_signal[peerOf rx, peerOf rx]` to `.of .nat 1`!
          simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
          obtain ⟨rfl, -⟩ := hgp
          have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring (.r0Branch Bool.true)) vs = .ring .r1Wait := rfl
          have hwr : u.mem.cell (symmSignalAddr (peerOf rx) (peerOf rx)) = .of .nat 1 := by
            rw [hmem]
            cases events with
            | cons _ _ _ f rest =>
              cases rest with
              | nil =>
                cases f with
                | bump _ _ old _ =>
                  simp only [bumpMem, SignalOp.apply]
                  exact (launch keep w).cells.read_same _ _ _
          have hms_ne : ∀ dst : Fin 2, peerFin dst ≠ rx →
              u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) := fun dst hne => by
            rw [hmem]
            exact fireGroup_cell_ne events fun e he hw' => by
              simp only [List.mem_singleton] at he; subst he
              simp [writeAddr, symmSignalAddr] at hw'
              exact hne (peerOf_eq_iff.mp hw').symm
          refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
          · by_cases hr : peerFin dst = rx
            · subst hr
              have hpp : peerOf (peerFin dst).1 = dst.1 := by fin_cases dst <;> rfl
              have heq : symmSignalAddr dst dst = symmSignalAddr (peerOf (peerFin dst)) (peerOf (peerFin dst)) := by
                simp [symmSignalAddr, hpp]
              rw [heq, hwr]; rfl
            · rw [hms_ne dst hr]
              refine hw.sig0Done dst (fun pid hp => hnp pid ?_) (fun pid hn => hnr pid ?_)
              · rw [PendR0, hpc, show ringAgent (peerFin dst) pid = (Who.ring (peerFin dst) pid).agent from rfl,
                  Function.update_of_ne (fun e => hr (Who.ring.inj (Who.agent_inj (w := .ring (peerFin dst) pid) e)).1)]; exact hp
              · rw [hpc, show ringAgent (peerFin dst) pid = (Who.ring (peerFin dst) pid).agent from rfl,
                  Function.update_of_ne (fun e => hr (Who.ring.inj (Who.agent_inj (w := .ring (peerFin dst) pid) e)).1)]; exact hn
          · apply hphase_preserve (fun _ _ => by simp [Event.bump?])
            rw [hpc] at ha
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at ha
              simp [afterPhaseCur, afterPhaseArr] at ha
            · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | r1PhaseArr =>
        -- Increments `.phase ⟨rx, [pidx]⟩ 0` from 0 to 1!
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r1PhaseArr) vs = .ring .r1PhaseWait := rfl
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw' => by simp [writeAddr] at hw'
        have htr : u.toMachine.trace = s.toMachine.trace ++
            [(ringAgent rx pidx, .bump ⟨.phase ⟨rx, [pidx]⟩ 0, .add, 1, .atomic .cta .release⟩)] := by
          simp [Machine.trace, hhist1, List.filterMap_append, Occurrence.event?]
        refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · rw [hms dst]
          refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change PendR0C (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hp
              rw [atPC] at hp; obtain ⟨s', hs', hg', hk'⟩ := hp
              rcases ringGroup_stage_inj (peerFin dst) pidx hg' (show ringGroup _ _ .r1PhaseArr = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change R0LastC (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hr
              rw [atPC] at hr
              rcases hr with ⟨hr1, hr2⟩ | ⟨hr1, hr2⟩ <;>
                (rcases ringGroup_stage_inj (peerFin dst) pidx hr1 (show ringGroup _ _ .r1PhaseArr = _ from rfl) hr2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
            · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
        · by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            refine ⟨Counter.value (launch keep w).initialCount s.toMachine.trace (.phase ⟨rx, [pidx]⟩ 0) + 1, ?_, by omega⟩
            simp only [Machine.count?]
            rw [htr, counter_value_snoc]
            simp [Event.bump?, SignalOp.apply]
          · have hne : Counter.phase ⟨rx, [pidx]⟩ 0 ≠ Counter.phase ⟨r, [pid]⟩ 0 := by
              intro e; simp only [Counter.phase.injEq, Cta.mk.injEq, List.cons.injEq] at e
              exact he (by rw [Who.agent, ringAgent, ringAgent, e.1.1, e.1.2.1])
            rw [hpc, Function.update_of_ne he] at ha
            obtain ⟨k, hprev, hk⟩ := hw.phaseVal r pid ha
            refine ⟨k, ?_, hk⟩
            simp only [Machine.count?] at hprev ⊢
            rw [htr, counter_value_snoc]; simp [Event.bump?, hne]; exact Option.some.inj hprev
      | ready =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .ready) vs = .ring .r0ComputePub := rfl
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw' => by simp [writeAddr] at hw'
        refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · rw [hms dst]
          refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              apply hnp pidx
              rw [PendR0, hpc, show ringAgent (peerFin dst) pidx = (Who.ring (peerFin dst) pidx).agent from rfl,
                Function.update_self, hnext_ok]; rfl
            · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change R0LastC (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hr
              rw [atPC] at hr
              rcases hr with ⟨hr1, hr2⟩ | ⟨hr1, hr2⟩ <;>
                (rcases ringGroup_stage_inj (peerFin dst) pidx hr1 (show ringGroup _ _ .ready = _ from rfl) hr2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
            · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
        · apply hphase_preserve (fun _ _ => by simp [Event.bump?])
          rw [hpc] at ha
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at ha
            simp [afterPhaseCur, afterPhaseArr] at ha
          · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | r1Wait =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hnext_ok : (stagesOf keep (.ring rx pidx)).cont (.ring .r1Wait) vs = .ring .r1PhaseArr := rfl
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw' => by simp [writeAddr] at hw'
        refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · rw [hms dst]
          refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change PendR0C (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hp
              rw [atPC] at hp; obtain ⟨s', hs', hg', hk'⟩ := hp
              rcases ringGroup_stage_inj (peerFin dst) pidx hg' (show ringGroup _ _ .r1Wait = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change R0LastC (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hr
              rw [atPC] at hr
              rcases hr with ⟨hr1, hr2⟩ | ⟨hr1, hr2⟩ <;>
                (rcases ringGroup_stage_inj (peerFin dst) pidx hr1 (show ringGroup _ _ .r1Wait = _ from rfl) hr2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
            · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
        · apply hphase_preserve (fun _ _ => by simp [Event.bump?])
          rw [hpc] at ha
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            rw [show ringAgent rx pidx = (Who.ring rx pidx).agent from rfl, Function.update_self, hnext_ok] at ha
            simp [afterPhaseCur, afterPhaseArr] at ha
          · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | r1PhaseWait =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw' => by simp [writeAddr] at hw'
        refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · rw [hms dst]
          refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change PendR0C (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hp
              rw [atPC] at hp; obtain ⟨s', hs', hg', hk'⟩ := hp
              rcases ringGroup_stage_inj (peerFin dst) pidx hg' (show ringGroup _ _ .r1PhaseWait = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change R0LastC (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hr
              rw [atPC] at hr
              rcases hr with ⟨hr1, hr2⟩ | ⟨hr1, hr2⟩ <;>
                (rcases ringGroup_stage_inj (peerFin dst) pidx hr1 (show ringGroup _ _ .r1PhaseWait = _ from rfl) hr2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
            · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
        · apply hphase_preserve (fun _ _ => by simp [Event.bump?])
          rw [hpc] at ha
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            apply hw.phaseVal rx pidx
            change afterPhaseCur rx pidx (s.pc (Who.ring rx pidx).agent); rw [atPC]
            exact ⟨.r1PhaseWait, rfl, rfl, rfl⟩
          · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | r1ComputePub =>
        obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep rx pidx
        rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
        change ringGroup rx pidx .r1ComputePub = _ at hf
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw' => by simp [writeAddr, rsRmwEvent, rsCounterAddr, symmSignalAddr] at hw'
        refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · rw [hms dst]
          refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change PendR0C (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hp
              rw [atPC] at hp; obtain ⟨s', hs', hg', hk'⟩ := hp
              rcases ringGroup_stage_inj (peerFin dst) pidx hg' hf hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change R0LastC (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hr
              rw [atPC] at hr
              rcases hr with ⟨hr1, hr2⟩ | ⟨hr1, hr2⟩ <;>
                (rcases ringGroup_stage_inj (peerFin dst) pidx hr1 hf hr2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
            · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
        · apply hphase_preserve (fun _ _ => by simp [rsRmwEvent, Event.bump?])
          rw [hpc] at ha
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            apply hw.phaseVal rx pidx
            change afterPhaseCur rx pidx (s.pc (Who.ring rx pidx).agent); rw [atPC]
            exact ⟨.r1ComputePub, rfl, hf, rfl⟩
          · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | r1Fence =>
        simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
        obtain ⟨rfl, -⟩ := hgp
        have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
          hcell_sig fun dst hw' => by simp [writeAddr] at hw'
        refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
        · rw [hms dst]
          refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change PendR0C (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hp
              rw [atPC] at hp; obtain ⟨s', hs', hg', hk'⟩ := hp
              rcases ringGroup_stage_inj (peerFin dst) pidx hg' (show ringGroup _ _ .r1Fence = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
            · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
          · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
              change R0LastC (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hr
              rw [atPC] at hr
              rcases hr with ⟨hr1, hr2⟩ | ⟨hr1, hr2⟩ <;>
                (rcases ringGroup_stage_inj (peerFin dst) pidx hr1 (show ringGroup _ _ .r1Fence = _ from rfl) hr2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
            · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
        · apply hphase_preserve (fun _ _ => by simp [Event.bump?])
          rw [hpc] at ha
          by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
          · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
            apply hw.phaseVal rx pidx
            change afterPhaseCur rx pidx (s.pc (Who.ring rx pidx).agent); rw [atPC]
            exact ⟨.r1Fence, rfl, rfl, rfl⟩
          · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | r1Branch b =>
        cases b
        · cases hgp
        · simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp
          obtain ⟨rfl, -⟩ := hgp
          have hms : ∀ dst : Fin 2, u.mem.cell (symmSignalAddr dst dst) = s.mem.cell (symmSignalAddr dst dst) :=
            hcell_sig fun dst hw' => by
              simp [writeAddr, symmSignalAddr] at hw'
              exact peerFin_ne rx (Fin.ext ((peerFin_val rx).trans (hw'.1.trans hw'.2.symm)))
          refine ⟨hnoInit, hrdyDone, fun dst hnp hnr => ?_, fun r pid ha => ?_⟩
          · rw [hms dst]
            refine hw.sig0Done dst (fun pid hp => ?_) (fun pid hr => ?_)
            · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
                change PendR0C (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hp
                rw [atPC] at hp; obtain ⟨s', hs', hg', hk'⟩ := hp
                rcases ringGroup_stage_inj (peerFin dst) pidx hg' (show ringGroup _ _ (.r1Branch Bool.true) = _ from rfl) hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs'
              · exact hnp pid (by rw [PendR0, hpc, Function.update_of_ne he]; exact hp)
            · by_cases he : ringAgent (peerFin dst) pid = (Who.ring rx pidx).agent
              · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring (peerFin dst) pid) he.symm)
                change R0LastC (peerFin dst) pidx (s.pc (Who.ring (peerFin dst) pidx).agent) at hr
                rw [atPC] at hr
                rcases hr with ⟨hr1, hr2⟩ | ⟨hr1, hr2⟩ <;>
                  (rcases ringGroup_stage_inj (peerFin dst) pidx hr1 (show ringGroup _ _ (.r1Branch Bool.true) = _ from rfl) hr2.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1)
              · exact hnr pid (by rw [hpc, Function.update_of_ne he]; exact hr)
          · apply hphase_preserve (fun _ _ => by simp [Event.bump?])
            rw [hpc] at ha
            by_cases he : ringAgent r pid = (Who.ring rx pidx).agent
            · obtain ⟨rfl, rfl⟩ := Who.ring.inj (Who.agent_inj (w := .ring rx pidx) (w' := .ring r pid) he.symm)
              apply hw.phaseVal rx pidx
              change afterPhaseCur rx pidx (s.pc (Who.ring rx pidx).agent); rw [atPC]
              exact ⟨.r1Branch Bool.true, rfl, rfl, rfl⟩
            · rw [Function.update_of_ne he] at ha; exact hw.phaseVal r pid ha
      | done => cases hgp
      | stuck => cases hgp

theorem winv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice}
    (hu : UInv keep w s) (hg : GInv keep s) (hc : CInv keep s) (hw : WInv keep w s)
    (st : step (launch keep w) s ch u) : WInv keep w u := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hg x; rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := hx.resolve_right (hc.noStuck x p atPC)
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have hgd : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem hgd
    rw [launch_program] at success
    have hres := winv_step_seg hw atPC hI success
    rw [hnx, launch_program]; exact hres
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur := harr x; rw [atPC] at hcur
    obtain ⟨p, hgp, rfl, -⟩ := hcur
    exact winv_step_fire hw hc atPC hgp events rfl (fireGroup_history events) rfl
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding; simp at outstanding

theorem winv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) :
    UInv keep w f ∧ GInv keep f ∧ CInv keep f ∧ WInv keep w f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f →
      UInv keep w s → GInv keep s → CInv keep s → WInv keep w s →
      UInv keep w f ∧ GInv keep f ∧ CInv keep f ∧ WInv keep w f := by
    intro s sched f run
    induction run with
    | nil => exact fun hu hg hc hw => ⟨hu, hg, hc, hw⟩
    | cons st _ ih =>
      exact fun hu hg hc hw =>
        ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st) (winv_step hu hg hc hw st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart)
    (cinv_init keep w init hz hrs) (winv_init keep w init)

/-! ### Progress: every unfinished reachable configuration has a step -/

theorem not_inFlight_of_noInit {h : History}
    (hni : ∀ x ∈ h, ∀ a t, x.event? ≠ some (a, .initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    obtain ⟨x, hx, heq⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]
    intro hev
    exact hni x hx ae.1 t (by rw [heq, ← hev])
  simp [Transfer.pending, hzero] at hpos

theorem local_run_some {args : LaunchArgs} {c : Cta} (ha : args.agent.cta? = some c) {pc : Cursor} {σ : DistState}
    (hp : (pc.prepare args (σ.view args.agent)).isSome = Bool.true) :
    ∃ σ', ((agentProgramLocal args).segment pc).run σ = some σ' := by
  obtain ⟨cut, hp⟩ := Option.isSome_iff_exists.mp hp
  obtain ⟨e, he⟩ := A2AConsumerGuards.enter_of_prepare hp
  have hc : prepareLocal args pc σ = some cut := by simpa [prepareLocal, ha] using hp
  have hrun : stepStmts cut.evaluated.code e = some cut.evaluated.state := Cursor.prepare_code_runs hp he
  refine ⟨(σ.setView args.agent e).setView args.agent cut.evaluated.state, ?_⟩
  simp only [agentProgramLocal, hc, enterDist_of_enter he]
  change (Segment.ofStmts args.agent cut.evaluated.code).run (σ.setView args.agent e) = _
  rw [Segment.ofStmts_run_view, view_setView_of_enter ha σ he, hrun]
  rfl

theorem seg_run_some (keep : Bool) (x : Who) (p : PC) (σ : DistState) (hI : Inv keep x p (σ.view x.agent)) :
    ∃ σ', ((stagesOf keep x).program.segment p).run σ = some σ' := by
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  have hgd := inv_guard hI
  rw [← hag] at hgd
  have hrun : ((stagesOf keep x).program.segment p).run σ =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).run σ := if_pos hgd
  rw [hrun]
  cases x with
  | ring r pid =>
    cases p with
    | ring s0 => exact local_run_some (args := ringArgs r pid) (c := ⟨r, [pid]⟩) rfl (ring_facts r pid s0 _ hgd).1
    | prod _ => exact hgd.elim
  | prod r j =>
    cases p with
    | prod s0 => exact local_run_some (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl (prod_facts keep r j s0 _ hgd).1
    | ring _ => exact hgd.elim

private theorem local_visible (args : LaunchArgs) (pc : Cursor) (σ : DistState) (q : Addr)
    (hq : q ∈ ((agentProgramLocal args).segment pc).reads σ ∪ ((agentProgramLocal args).segment pc).writes σ) :
    ViewName.Visible args.agent q := by
  simp only [agentProgramLocal] at hq
  rcases h1 : prepareLocal args pc σ with _ | cut <;> rcases h2 : enterDist args pc σ with _ | start <;>
    simp only [h1, h2, Set.mem_union] at hq
  · simp at hq
  · simp at hq
  · simp at hq
  · simp only [Segment.ofStmts, Set.mem_setOf_eq] at hq
    rcases hq with ⟨q', -, rfl⟩ | ⟨q', -, rfl⟩ <;> exact ViewName.visible_address _ _ _

private theorem accAt_of {symm : RegionName → Bool} {a : Agent} {q : Addr} (hv : ViewName.Visible a q)
    (h : ∀ r', q.space = .global r' → r' = a.rankOf ∨ symm q.region = Bool.true) : AccessibleAt symm a q := by
  refine ⟨(ViewName.visible_iff_accessible a q).1 hv, ?_⟩
  rcases q with ⟨sp, n, i⟩
  cases sp with
  | global r' => exact h r' rfl
  | _ => trivial

theorem seg_access (keep : Bool) (w : CellWrites) (x : Who) (p : PC) (s : Config PC)
    (hI : Inv keep x p (s.mem.view x.agent)) (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)) :
    ∀ q, q ∈ (((launch keep w).program x.agent).segment p).reads s.mem ∪
        (((launch keep w).program x.agent).segment p).writes s.mem →
      AccessibleAt (launch keep w).symm x.agent q ∧ ¬ InFlight s.trace q := by
  intro q hq
  refine ⟨?_, not_inFlight_of_noInit hni q⟩
  rw [launch_program] at hq
  have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
  have hgd := inv_guard hI
  rw [← hag] at hgd
  have hR : ((stagesOf keep x).program.segment p).reads s.mem =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).reads s.mem := if_pos hgd
  have hW : ((stagesOf keep x).program.segment p).writes s.mem =
      ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).writes s.mem := if_pos hgd
  have hF := seg_foot keep x p s.mem hI
  have hq' := hq; rw [hR, hW] at hq'
  have hv : ViewName.Visible x.agent q := by
    cases x with
    | ring r pid => exact local_visible (ringArgs r pid) _ _ q hq'
    | prod r j => exact local_visible (prodArgs r j) _ _ q hq'
  refine accAt_of hv (fun r' hsp => ?_)
  rcases Set.mem_union _ _ _ |>.mp hq with hr | hw
  · have hf := hF.1 q hr
    rcases foot_roleR hf with ⟨r, rfl, -, hqsp, -⟩ | ⟨r, rfl, -, rfl⟩ | _
    · rw [hqsp] at hsp; cases hsp; exact .inl rfl
    · exact .inr (by simp [launch, ringArgs, symmAddr])
    · cases x with
      | ring r pid =>
        cases p with
        | ring s0 =>
          cases s0 <;> simp [footR, ringR0R, ringR1R, inAddr, symmAddr] at hf
          · rcases hf.2 with h | h <;> (rw [h] at hsp; cases hsp; exact .inl rfl)
          · rcases hf.2 with (h | h) | h
            · rw [h] at hsp; cases hsp; exact .inl rfl
            · rw [h] at hsp; cases hsp; exact .inl rfl
            · exact .inr (by rw [h]; simp [launch, ringArgs])
        | prod _ => cases hf
      | prod r j =>
        cases p with
        | prod s0 =>
          cases s0 with
          | start =>
            rw [hR] at hr
            rw [gemm_read keep r j s.mem hI q hr] at hsp; cases hsp; exact .inl rfl
          | _ => cases hf
        | ring _ => cases hf
  · have hf := hF.2 q hw
    rcases foot_roleW hf with ⟨r, rfl, -, rfl⟩ | ⟨r, rfl, -, rfl⟩ | ⟨r, j, rfl, -, hqsp, -, -⟩ | ⟨r, j, rfl, -, rfl⟩
    · exact .inr (by simp [launch, ringArgs, symmAddr])
    · simp [outAddr] at hsp; subst hsp; exact .inl rfl
    · rw [hqsp] at hsp; cases hsp; exact .inl rfl
    · simp [counterAddr] at hsp; subst hsp; exact .inl rfl

private theorem within_refl (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private theorem ev_accessible (keep : Bool) (w : CellWrites) (x : Who) (p : PC)
    {h : Emission} {t : List Emission} (hg : grpOf keep x p = some (h, t)) :
    h.event.AccessibleBy (launch keep w).symm h.actor := by
  intro k q m hk
  have hacc := grp_access_cases hg (by simp) hk
  have hvis_own : ∀ (a : Agent) (q : Addr), q.space = .global a.rankOf → AccessibleAt (launch keep w).symm a q := by
    intro a q hsp
    rcases q with ⟨sp, reg, off⟩; cases hsp
    exact ⟨trivial, .inl rfl⟩
  have hvis_symm : ∀ (a : Agent) (r' off : Nat), AccessibleAt (launch keep w).symm a (symmSignalAddr r' off) := by
    intro a r' off
    exact ⟨trivial, .inr (by simp [launch, ringArgs, symmSignalAddr])⟩
  rcases hacc with ⟨r, j, -, -, hact, rfl, -, -⟩ | ⟨r, j, -, -, hact, rfl, -, -⟩ |
    ⟨r, pid, -, -, hact, rfl, -, -⟩ | ⟨r, pid, -, -, hact, rfl, -, -⟩ |
    ⟨r, pid, -, -, hact, rfl, -, -⟩ | ⟨r, pid, -, -, hact, rfl, -, -⟩ |
    ⟨r, pid, -, hact, rfl, -, -⟩ | ⟨r, pid, -, hact, rfl, -, -⟩
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_symm _ _ _
  · rw [hact]; exact hvis_symm _ _ _
  · rw [hact]; exact hvis_own _ _ rfl
  · rw [hact]; exact hvis_symm _ _ _

private theorem step_of_fire1 {keep : Bool} {w : CellWrites} {s : Config PC} {x : Who} {p : PC}
    {h : Emission} {mem : DistState} {pend : List Outstanding} {ret : Option MemCell}
    (atPC : s.pc x.agent = some (.waiting h [] ((stagesOf keep x).cont p)))
    (hgp : grpOf keep x p = some (h, []))
    (hpend : s.pending = [])
    (hni : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t))
    (hf : Fire (launch keep w) s.toMachine h mem pend ret) :
    ∃ a u, step (launch keep w) s (.agent a) u := by
  have hact : h.actor = x.agent := (groupOf_ok keep x p hgp []).actor h (by simp)
  have hnpf : ¬ PendingFence s.toMachine h := by
    rintro (⟨_, ho, -⟩ | ⟨-, _, ho, -⟩) <;> (change _ ∈ s.pending at ho; rw [hpend] at ho; cases ho)
  have hfg : FireGroup (launch keep w) x.agent s.toMachine [h]
      { mem := mem, history := s.history ++ [.issued x.agent h], pending := pend } [ret] :=
    .cons (ev_accessible keep w x p hgp) (fun _ q _ _ => not_inFlight_of_noInit hni q) hnpf hf (.nil _)
  exact ⟨x.agent, _, .fire atPC (by intro e he; simp only [List.mem_singleton] at he; subst he; rw [hact]; exact within_refl _) hfg⟩

/-- **Progress:** every reachable configuration that is not complete can take a step. -/
theorem progress {keep : Bool} {w : CellWrites} {s : Config PC}
    (hinv : UInv keep w s ∧ GInv keep s ∧ CInv keep s ∧ WInv keep w s)
    (hnc : ¬ Complete s) : ∃ a u, step (launch keep w) s (.agent a) u := by
  obtain ⟨hu, hg, hc, hw⟩ := hinv
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  -- Priority 1: any ready agent runs its segment
  by_cases hready : ∃ x : Who, ∃ p : PC, s.pc x.agent = some (.ready p)
  · obtain ⟨x, p, atPC⟩ := hready
    have hx := hg x; rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := hx.resolve_right (hc.noStuck x p atPC)
    obtain ⟨mem, hrun⟩ := seg_run_some keep x p s.mem hI
    have howner : (((launch keep w).program x.agent).segment p).agent = x.agent := by
      rw [launch_program]; cases x <;> rfl
    exact ⟨x.agent, _, .segment atPC rfl howner (seg_access keep w x p s hI hw.noInit)
      (by rw [launch_program]; exact hrun)⟩
  push Not at hready
  -- Priority 2: any waiting producer fires (`rmwEvent` or `readyEvent`)
  by_cases hprodW : ∃ r j : Fin 2, ∃ h t k, s.pc (prodAgent r j) = some (.waiting h t k)
  · obtain ⟨r, j, h, t, k, atPC⟩ := hprodW
    have hcur := harr (.prod r j); rw [show (Who.prod r j).agent = prodAgent r j from rfl, atPC] at hcur
    obtain ⟨p, hgp, rfl, -⟩ := hcur
    have ht : t = [] := grpOf_tail_nil hgp; subst ht
    cases p with
    | ring _ => cases hgp
    | prod sp =>
      have G := prod_groups keep r j
      cases sp with
      | start =>
        obtain ⟨f, hf, -, -⟩ := prod_rmw_group keep r j
        rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
        exact step_of_fire1 (x := .prod r j) atPC hf hpend hw.noInit (.update _ _ _ f)
      | rmw b =>
        cases b
        · change prodGroup keep r j (.rmw Bool.false) = _ at hgp; rw [G.2.2.1] at hgp; cases hgp
        · obtain ⟨v, hv, -⟩ := rdy_group keep r j
          rw [hv] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
          exact step_of_fire1 (x := .prod r j) atPC hv hpend hw.noInit (.store _ _ _ v)
      | ready => change prodGroup keep r j .ready = _ at hgp; rw [G.2.2.2.1] at hgp; cases hgp
      | stuck => change prodGroup keep r j .stuck = _ at hgp; rw [G.2.2.2.2] at hgp; cases hgp
  push Not at hprodW
  -- Now every producer is `none`, so `ready[r]` reads as natural `1` for both ranks!
  have hprod_none : ∀ r j : Fin 2, s.pc (prodAgent r j) = none := by
    intro r j
    cases hpc : s.pc (prodAgent r j) with
    | none => rfl
    | some c =>
      cases c with
      | ready p => exact (hready (.prod r j) p hpc).elim
      | waiting h t k => exact (hprodW r j h t k hpc).elim
  have hrdy1 : ∀ r : Fin 2, (s.mem.cell (readyAddr r)).readAs .nat = some 1 := fun r =>
    hw.rdyDone r (fun j hp => by rw [PendP, hprod_none] at hp; exact hp)
      (fun j hr => by rw [hprod_none] at hr; exact hr)
  -- Priority 3: any ring CTA waiting on a stage other than `r0Branch false` / `r1Wait` fires
  by_cases hringOther : ∃ r pid : Fin 2, ∃ sr : RPC, ∃ h k,
      sr ≠ .r0Branch Bool.false ∧ sr ≠ .r1Wait ∧
      s.pc (ringAgent r pid) = some (.waiting h [] k) ∧ ringGroup r pid sr = some (h, []) ∧
      k = (stagesOf Bool.false (.ring r pid)).cont (.ring sr)
  · obtain ⟨r, pid, sr, h, k, hne0, hne1, atPC, hrg, hk⟩ := hringOther
    have hcur := harr (.ring r pid); rw [show (Who.ring r pid).agent = ringAgent r pid from rfl, atPC] at hcur
    obtain ⟨p, hgp, hkeq, -⟩ := hcur
    have hp_eq : p = .ring sr := by
      cases p with
      | prod _ => cases hgp
      | ring sr' =>
        rcases ringGroup_stage_inj r pid hgp hrg (hkeq.symm.trans hk) with rfl | ⟨_, h'⟩ | ⟨_, h'⟩
        · rfl
        · exact (hne1 h').elim
        · exact (hne0 h').elim
    subst hp_eq
    subst hkeq
    cases sr with
    | ready =>
      simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hrg; obtain ⟨rfl, -⟩ := hrg
      exact step_of_fire1 (x := .ring r pid) atPC rfl hpend hw.noInit
        (.wait _ _ _ _ _ 1 (by change (s.mem.cell (readyAddr r)).readAs .nat = some 1; exact hrdy1 r) rfl)
    | r0ComputePub =>
      obtain ⟨f, hf, -, -⟩ := ring_rmw0_group keep r pid
      rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
      exact step_of_fire1 (x := .ring r pid) atPC hf hpend hw.noInit (.update _ _ _ f)
    | r0Fence =>
      simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hrg; obtain ⟨rfl, -⟩ := hrg
      exact step_of_fire1 (x := .ring r pid) atPC rfl hpend hw.noInit (.fence _ _)
    | r0Branch b =>
      cases b
      · exact (hne0 rfl).elim
      · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hrg; obtain ⟨rfl, -⟩ := hrg
        exact step_of_fire1 (x := .ring r pid) atPC rfl hpend hw.noInit (.bump _ _ 0 (fun h' => by cases h'))
    | r1Wait => exact (hne1 rfl).elim
    | r1PhaseArr =>
      simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hrg; obtain ⟨rfl, -⟩ := hrg
      exact step_of_fire1 (x := .ring r pid) atPC rfl hpend hw.noInit (.bump _ _ _ (fun _ => rfl))
    | r1PhaseWait =>
      simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hrg; obtain ⟨rfl, -⟩ := hrg
      obtain ⟨k0, hk0, hge⟩ := hw.phaseVal r pid (by rw [atPC]; exact ⟨.r1PhaseWait, rfl, rfl, rfl⟩)
      exact step_of_fire1 (x := .ring r pid) atPC rfl hpend hw.noInit (.wait _ _ _ _ _ k0 hk0 hge)
    | r1ComputePub =>
      obtain ⟨f, hf, -, -⟩ := ring_rmw1_group keep r pid
      rw [hf] at hgp; obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hgp)
      exact step_of_fire1 (x := .ring r pid) atPC hf hpend hw.noInit (.update _ _ _ f)
    | r1Fence =>
      simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hrg; obtain ⟨rfl, -⟩ := hrg
      exact step_of_fire1 (x := .ring r pid) atPC rfl hpend hw.noInit (.fence _ _)
    | r1Branch b =>
      cases b
      · cases hrg
      · simp only [ringGroup, Option.some.injEq, Prod.mk.injEq] at hrg; obtain ⟨rfl, -⟩ := hrg
        exact step_of_fire1 (x := .ring r pid) atPC rfl hpend hw.noInit (.bump _ _ 0 (fun h' => by cases h'))
    | done | stuck => cases hrg
  push Not at hringOther
  -- Priority 4: every remaining active agent is a ring CTA waiting on `r1WaitEvent`;
  -- therefore every peer CTA is past round 0 (`¬ PendR0 ∧ ¬ R0LastC`), so `sig0Done` enables the wait!
  have hnot_pre : ∀ r pid : Fin 2, ¬ PendR0 s r pid ∧ ¬ R0LastC r pid (s.pc (ringAgent r pid)) := by
    intro r pid
    cases hpc : s.pc (ringAgent r pid) with
    | none => exact ⟨by simp [PendR0, hpc, PendR0C], by simp [R0LastC]⟩
    | some c =>
      cases c with
      | ready p => exact (hready (.ring r pid) p hpc).elim
      | waiting h t k =>
        have hcur := harr (.ring r pid); rw [show (Who.ring r pid).agent = ringAgent r pid from rfl, hpc] at hcur
        obtain ⟨p, hgp, rfl, -⟩ := hcur
        have ht : t = [] := grpOf_tail_nil hgp; subst ht
        cases p with
        | prod _ => cases hgp
        | ring sr =>
          have hsr : sr = .r0Branch Bool.false ∨ sr = .r1Wait := by
            by_contra hne
            push Not at hne
            exact hringOther r pid sr h _ hne.1 hne.2 hpc hgp rfl
          have hgp' : ringGroup r pid sr = some (h, []) := hgp
          refine ⟨?_, ?_⟩
          · rw [PendR0, hpc]; rintro ⟨s', hs', hg', hk'⟩
            rcases hsr with rfl | rfl <;>
              (rcases ringGroup_stage_inj r pid hg' hgp' hk'.symm with rfl | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> cases hs')
          · rintro (⟨hg', hk'⟩ | ⟨hg', hk'⟩) <;>
              (rcases hsr with rfl | rfl <;>
                (rcases ringGroup_stage_inj r pid hg' hgp' hk'.symm with h1 | ⟨h1, _⟩ | ⟨h1, _⟩ <;> cases h1))
  have hex_active : ∃ a, s.pc a ≠ none := by
    by_contra hall; push Not at hall
    exact hnc ⟨hall, by rw [hpend]; simp⟩
  obtain ⟨a, ha⟩ := hex_active
  obtain ⟨x, rfl⟩ := hdom a ha
  cases x with
  | prod r j => exact (ha (hprod_none r j)).elim
  | ring dst pid =>
    cases hpc : s.pc (ringAgent dst pid) with
    | none => exact (ha hpc).elim
    | some c =>
      cases c with
      | ready p => exact (hready (.ring dst pid) p hpc).elim
      | waiting h t k =>
        have hcur := harr (.ring dst pid); rw [show (Who.ring dst pid).agent = ringAgent dst pid from rfl, hpc] at hcur
        obtain ⟨p, hgp, rfl, -⟩ := hcur
        have ht : t = [] := grpOf_tail_nil hgp; subst ht
        cases p with
        | prod _ => cases hgp
        | ring sr =>
          have hsr : sr = .r0Branch Bool.false ∨ sr = .r1Wait := by
            by_contra hne; push Not at hne
            exact hringOther dst pid sr h _ hne.1 hne.2 hpc hgp rfl
          have hsig1 : (s.mem.cell (symmSignalAddr dst dst)).readAs .nat = some 1 :=
            hw.sig0Done dst (fun pid' => (hnot_pre (peerFin dst) pid').1)
              (fun pid' => (hnot_pre (peerFin dst) pid').2)
          rcases hsr with rfl | rfl
          · have hgp' := hgp
            simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp'
            obtain ⟨rfl, -⟩ := hgp'
            exact step_of_fire1 (x := .ring dst pid) hpc rfl hpend hw.noInit
              (.wait _ _ _ _ _ 1 (by change (s.mem.cell (symmSignalAddr dst dst)).readAs .nat = some 1; exact hsig1) rfl)
          · have hgp' := hgp
            simp only [grpOf, ringGroup, Option.some.injEq, Prod.mk.injEq] at hgp'
            obtain ⟨rfl, -⟩ := hgp'
            exact step_of_fire1 (x := .ring dst pid) hpc rfl hpend hw.noInit
              (.wait _ _ _ _ _ 1 (by change (s.mem.cell (symmSignalAddr dst dst)).readAs .nat = some 1; exact hsig1) rfl)

/-! ### `CanCompleteFromEveryPrefix`, `Completes`, host install, and `firstCall_completes` -/

theorem run_snoc {P : Type} {l : Launch P} {s t u : Config P} {cs : Schedule} {ch : Choice}
    (r : Run l s cs t) (st : step l t ch u) : Run l s (cs ++ [ch]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons st0 _ ih => exact .cons st0 (ih st)

/-- **Every reachable prefix of the 2-CTA/rank D4 ring consumer launch can finish.** -/
theorem ring_can_complete {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init) :
    CanCompleteFromEveryPrefix (launch keep w) init := by
  have key : ∀ n sched f, Run (launch keep w) ((launch keep w).initial init) sched f → meas f = n →
      ∃ rest g, Run (launch keep w) f rest g ∧ Complete g := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
      intro sched f run hn
      by_cases hc : Complete f
      · exact ⟨[], f, .nil _, hc⟩
      obtain ⟨hu, hg, hcc, hw⟩ := winv_run hstart hz hrs run
      obtain ⟨a, u, st⟩ := progress ⟨hu, hg, hcc, hw⟩ hc
      obtain ⟨rest, g, hr, hcg⟩ := ih (meas u) (hn ▸ meas_step hu hg hcc st) _ u (run_snoc run st) rfl
      exact ⟨.agent a :: rest, g, .cons st hr, hcg⟩
  intro sched f run
  exact key _ sched f run rfl

/-- **A race-free finished run exists (`ring_completes`).**
Combines `ring_can_complete` and `ring_drf`, so it carries `ring_drf`'s premises A21
`d4_ring_signal_fence_cumulative` and A22 `d4_ring_signal_wait_acquire`. -/
theorem ring_completes {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent))
    (hz : CounterZero init) (hrs : RsCounterZero init)
    (hr : ReadyClear init) (hs : SymmSignalClear init)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Completes (launch keep w) init := by
  obtain ⟨rest, g, run, hc⟩ := ring_can_complete (w := w) hstart hz hrs [] _ (.nil _)
  exact ⟨rest, g, run, hc, ring_drf hstart hz hrs hr hs fsrc wsrc rest g run⟩

/-- Host first-call state installed through all four signal-region readings
(`counter` int32, `ready` int32, `symm_signal` nvshmem, `rs_counter` int32; host pin `922–924`). -/
def ringInstalled (s : DistState) : DistState :=
  rsCounterInstalled (symmSignalInstalled
    ((((s.putCell (counterAddr 0) (.of .nat 0)).putCell (counterAddr 1) (.of .nat 0)).putCell
      (readyAddr 0) (.of .nat 0)).putCell (readyAddr 1) (.of .nat 0)))

theorem ringInstalled_premises (s : DistState)
    (hstart : ∀ x : Who, Inv keep x (startOf x) (s.view x.agent)) :
    (∀ x : Who, Inv keep x (startOf x) ((ringInstalled s).view x.agent)) ∧
    CounterZero (ringInstalled s) ∧ ReadyZero (ringInstalled s) ∧
    SymmSignalZero (ringInstalled s) ∧ RsCounterZero (ringInstalled s) := by
  have hmem : ∀ x : Who, Inv keep x (startOf x) ((ringInstalled s).view x.agent) := fun x => by
    have m := inv_memFree keep x (startOf x)
    simp only [ringInstalled, rsCounterInstalled, symmSignalInstalled]
    exact m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _) (hstart x))))))))))))
  refine ⟨hmem, fun r => ?_, fun r => ?_, fun r seg => ?_, fun r seg => ?_⟩
  · fin_cases r <;> simp [ringInstalled, rsCounterInstalled, symmSignalInstalled,
      counterAddr, readyAddr, symmSignalAddr, rsCounterAddr, DistState.cell_putCell_ne]
  · fin_cases r <;> simp [ringInstalled, rsCounterInstalled, symmSignalInstalled,
      counterAddr, readyAddr, symmSignalAddr, rsCounterAddr, DistState.cell_putCell_ne]
  · fin_cases r <;> fin_cases seg <;> simp [ringInstalled, rsCounterInstalled, symmSignalInstalled,
      counterAddr, readyAddr, symmSignalAddr, rsCounterAddr, DistState.cell_putCell_ne]
  · fin_cases r <;> fin_cases seg <;> simp [ringInstalled, rsCounterInstalled, symmSignalInstalled,
      counterAddr, readyAddr, symmSignalAddr, rsCounterAddr, DistState.cell_putCell_ne]

/-- Chained signed host installs of all four signal/counter regions (`counter`, `ready`,
`symm_signal`, `rs_counter`) starting from a host `.of .int 0` state (`moe_reduce_rs.py:922–924`). -/
def ringHostInstall (s : DistState) : Except String DistState :=
  (((Frontend.SignalRegion.Reading.int32.install "counter" s (counterAddr 0)).bind fun s0 =>
      Frontend.SignalRegion.Reading.int32.install "counter" s0 (counterAddr 1)).bind fun s1 =>
    (Frontend.SignalRegion.Reading.int32.install "ready" s1 (readyAddr 0)).bind fun s2 =>
      Frontend.SignalRegion.Reading.int32.install "ready" s2 (readyAddr 1)).bind fun s3 =>
    ([symmSignalAddr 0 0, symmSignalAddr 0 1, symmSignalAddr 1 0, symmSignalAddr 1 1].foldlM
      ((Frontend.SignalRegion.Reading.nvshmem Bool.true).install "symm_signal") s3).bind fun s4 =>
      [rsCounterAddr 0 0, rsCounterAddr 0 1, rsCounterAddr 1 0, rsCounterAddr 1 1].foldlM
        (Frontend.SignalRegion.Reading.int32.install "rs_counter") s4

/-- Running the four signed `SignalRegion.Reading.install` steps (`counter` int32, `ready`
int32, `symm_signal` nvshmem, `rs_counter` int32) from any host state `s` whose four regions
hold `.of .int 0` succeeds with `.ok (ringInstalled s)`. -/
theorem ringHostInstall_eq (s : DistState)
    (hc : ∀ r : Fin 2, s.cell (counterAddr r) = .of .int 0)
    (hr : ∀ r : Fin 2, s.cell (readyAddr r) = .of .int 0)
    (hsym : ∀ r seg : Fin 2, s.cell (symmSignalAddr r seg) = .of .int 0)
    (hrs : ∀ r seg : Fin 2, s.cell (rsCounterAddr r seg) = .of .int 0) :
    ringHostInstall s = .ok (ringInstalled s) := by
  let t1 := (s.putCell (counterAddr 0) (.of .nat 0)).putCell (counterAddr 1) (.of .nat 0)
  let t2 := (t1.putCell (readyAddr 0) (.of .nat 0)).putCell (readyAddr 1) (.of .nat 0)
  have h1 : ((Frontend.SignalRegion.Reading.int32.install "counter" s (counterAddr 0)).bind fun s0 =>
      Frontend.SignalRegion.Reading.int32.install "counter" s0 (counterAddr 1)) = .ok t1 :=
    (A2AConsumerCounter.counterZero_install s (hc 0) (hc 1)).1
  have hr' : ∀ r : Fin 2, t1.cell (readyAddr r) = .of .int 0 := fun r => by
    have := hr r
    fin_cases r <;> simpa [t1, counterAddr, readyAddr, DistState.cell_putCell_ne] using this
  have h2 : ((Frontend.SignalRegion.Reading.int32.install "ready" t1 (readyAddr 0)).bind fun s2 =>
      Frontend.SignalRegion.Reading.int32.install "ready" s2 (readyAddr 1)) = .ok t2 :=
    (A2AConsumerHist.readyClear_install t1 (hr' 0) (hr' 1)).1
  have hsym' : ∀ r seg : Fin 2, t2.cell (symmSignalAddr r seg) = .of .int 0 := fun r seg => by
    have := hsym r seg
    fin_cases r <;> fin_cases seg <;>
      simpa [t2, t1, counterAddr, readyAddr, symmSignalAddr, DistState.cell_putCell_ne] using this
  have h3 := (symmSignalZero_install t2 hsym').1
  have hrs' : ∀ r seg : Fin 2, (symmSignalInstalled t2).cell (rsCounterAddr r seg) = .of .int 0 := fun r seg => by
    have := hrs r seg
    fin_cases r <;> fin_cases seg <;>
      simpa [symmSignalInstalled, t2, t1, counterAddr, readyAddr, symmSignalAddr, rsCounterAddr,
        DistState.cell_putCell_ne] using this
  have h4 := (rsCounterZero_install (symmSignalInstalled t2) hrs').1
  have bind_ok : ∀ {α β : Type} (x : α) (f : α → Except String β),
      (Except.ok x : Except String α).bind f = f x := fun _ _ => rfl
  unfold ringHostInstall
  rw [h1, bind_ok, h2, bind_ok, h3, bind_ok]
  exact h4

/-- **From the host's `.of .int 0` first-call state (`moe_reduce_rs.py:922–924`).**
Proves that the four signed host installs (`counter`, `ready`, `symm_signal`, `rs_counter`)
succeed with `.ok (ringInstalled s)` and that `ringInstalled s` satisfies both
`CanCompleteFromEveryPrefix` and `Completes`. -/
theorem ring_completes_installed {keep : Bool} {w : CellWrites} (s : DistState)
    (hc : ∀ r : Fin 2, s.cell (counterAddr r) = .of .int 0)
    (hr : ∀ r : Fin 2, s.cell (readyAddr r) = .of .int 0)
    (hsym : ∀ r seg : Fin 2, s.cell (symmSignalAddr r seg) = .of .int 0)
    (hrs : ∀ r seg : Fin 2, s.cell (rsCounterAddr r seg) = .of .int 0)
    (hstart : ∀ x : Who, Inv keep x (startOf x) (s.view x.agent))
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ringHostInstall s = .ok (ringInstalled s) ∧
    CanCompleteFromEveryPrefix (launch keep w) (ringInstalled s) ∧
    Completes (launch keep w) (ringInstalled s) := by
  obtain ⟨hst, hcz, hrz, hsz, hrsz⟩ := ringInstalled_premises (keep := keep) s hstart
  exact ⟨ringHostInstall_eq s hc hr hsym hrs,
    ring_can_complete hst hcz hrsz,
    ring_completes hst hcz hrsz (readyClear_of_zero hrz) (symmSignalClear_of_zero hsz) fsrc wsrc⟩

/-! ### Concrete first-call state and `firstCall_completes` -/

/-- Launch registers for every launched agent (both 2-CTA ring consumers and 2-CTA producers). -/
def firstCallRegs (a : Agent) : BlockState :=
  match who? a with
  | some (.ring r pid) => setRingRegs r pid (peerOf r) default
  | some (.prod _ j) => prodRegs j
  | none => default

/-- Concrete host first-call state: every memory cell holds `.of .int 0` and every agent
starts on its launch registers. -/
def firstCall : DistState where
  numRanks := 2
  cell _ := .of .int 0
  context a := ⟨(firstCallRegs a).regs, (firstCallRegs a).undef, (firstCallRegs a).numPids⟩

theorem firstCall_hstart (keep : Bool) :
    ∀ x : Who, Inv keep x (startOf x) (firstCall.view x.agent) := by
  intro x
  cases x with
  | ring r pid =>
    show RingRegsAt r pid (peerOf r) (firstCall.view (ringAgent r pid))
    have hview : firstCall.view (ringAgent r pid) =
        { (setRingRegs r pid (peerOf r) default) with mem := (firstCall.view (ringAgent r pid)).mem } := by
      fin_cases r <;> fin_cases pid <;>
        (apply BlockState.ext <;> intros <;> first | rfl | (rename_i ax; rcases ax with _ | _ | ax <;> rfl))
    rw [hview]
    exact ringRegsAt_memFree r pid (peerOf r) (setRingRegs r pid (peerOf r) default) _
      (ringRegsAt_setRingRegs r pid (peerOf r) default)
  | prod r j =>
    show prodGuard keep r j .start (firstCall.view (prodAgent r j))
    show firstCall.view (prodAgent r j) = { prodRegs j with mem := (firstCall.view (prodAgent r j)).mem }
    fin_cases r <;> fin_cases j <;> (apply BlockState.ext <;> intros <;> rfl)

/-- **Concrete first-call completion witness (`firstCall_completes`).**
Discharges all start premises together on `ringInstalled firstCall` for both `keep = false`
(ordinary) and `keep = true` (persistent). -/
theorem firstCall_completes (keep : Bool) (w : CellWrites)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative) (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    CanCompleteFromEveryPrefix (launch keep w) (ringInstalled firstCall) ∧
    Completes (launch keep w) (ringInstalled firstCall) :=
  (ring_completes_installed firstCall (fun _ => rfl) (fun _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
    (firstCall_hstart keep) fsrc wsrc).2

#axiomsClean meas_step
#axiomsClean winv_run
#axiomsClean progress
#axiomsClean ring_can_complete
#axiomsClean ring_completes
#axiomsClean ringHostInstall_eq
#axiomsClean ring_completes_installed
#axiomsClean firstCall_completes
#print_trust_assumptions ring_can_complete
#print_trust_assumptions ring_completes
#print_trust_assumptions firstCall_completes

end
end VeriTile.Bench.MoeReduceRS.RingConsumerComplete

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.RingConsumerComplete.ring_completes ⊆
  [VeriTile.Bench.MoeReduceRS.RingConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.RingConsumerHist.ReadyClear,
   VeriTile.Bench.MoeReduceRS.RingConsumerHist.SymmSignalClear,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.CounterZero,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.PC,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.RsCounterZero,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.launch,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.startOf,
   VeriTile.Dist.Assumption.d4_ring_signal_fence_cumulative,
   VeriTile.Dist.Assumption.d4_ring_signal_wait_acquire, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState, VeriTile.Dist.DistState.view]

#stmtSurfaceSubset VeriTile.Bench.MoeReduceRS.RingConsumerComplete.ring_can_complete ⊆
  [VeriTile.Bench.MoeReduceRS.RingConsumerGuards.Inv,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.CounterZero,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.PC,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.RsCounterZero,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.Who,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.Who.agent,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.launch,
   VeriTile.Bench.MoeReduceRS.RingConsumerSound.startOf, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState, VeriTile.Dist.DistState.view]
