-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fdb71c60a python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:69-311
-- Licence: MIT
-- Changes: Launch-level single-repair must-fail negative controls (dropping C2 Hop-1 quiet, C4 relay wait, C11 Hop-2 quiet, or C12 fwd_signal EQ 1 wait) plus positive contrast on sourceExactLaunch (#1534)
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactProofs
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Source-Exact D3 Launch-Level Single-Repair Negative Controls (`#1534`)

On the **exact same parameterized source-faithful launch**
`sourceExactLaunch 1 flags reach exactNegParams w` (unified `"signal_pad"` and
`"recv_splits_offsets"`, `SET 1` / `EQ 1` forward signal, single `exchange_meta_signal` counter
`ADD 1 × 8` / `EQ 8`, zero `intraBar`), proves for **arbitrary `reach : ShmemReach`** (including
both `.ownRank` and `.global`) and **arbitrary `w : CellWrites`** that dropping any one of four
single `#1451` repairs breaks the bundle (`¬ DRF`, `¬ Safe`, `¬ ImplementsAll`):

1. **Drop C2 Hop-1 `quiet` (`flagsNoC2 = { withHop1Quiet := false }`, `fixed.py:240`):**
   `sourceExact_no_c2_hop1_quiet_stale_and_race` — `pushCta 0` fires `relaySig 1` (`signal_pad[1]`
   `ADD 1`) while `dataPut 0 3` (`inputCell 0 0 → relayCell 2 0`) is still `InFlight` with stale
   `bf16Cell 7 ≠ bf16Cell 9`; `metaCta 2` passes both relay waits and initiates `fwdPut 0 3`
   (`relayCell 2 0 → recvCell 3 0`). Delivering `dataPut 0 3` at `i` and `fwdPut 0 3` at `i + 1`
   produces an explicit signed `DataRace` on `relayCell 2 0`, refuting `DRF`, `Safe`, and
   `ImplementsAll`.

2. **Drop C4 relay wait (`flagsNoC4 = { withC4RelayWait := false }`, `fixed.py:258`):**
   `sourceExact_no_c4_relay_wait_stale_and_race` — `metaCta 2` skips the C4 relay waits and
   initiates `fwdPut 0 3` while `dataPut 0 3` is still `InFlight` with stale `bf16Cell 7`,
   producing an explicit signed `DataRace` on `relayCell 2 0`, refuting `DRF`, `Safe`, and
   `ImplementsAll`.

3. **Drop C11 Hop-2 `quiet` (`flagsNoC11 = { withHop2Quiet := false }`, `fixed.py:303`):**
   `sourceExact_no_c11_hop2_quiet_fault_and_race` — `metaCta 2` fires `fwdSig 1` (`SET 1` on
   `fwdSigPad 3 0`) while `fwdPut 0 3` (`relayCell 2 0 → recvCell 3 0`) is still `InFlight` with
   stale `bf16Cell 7 ≠ bf16Cell 9`; `metaCta 3` passes `c12FwdWait` (`EQ 1`) and `c14MetaWait`
   (`EQ 8`) and reaches `localCopySeg 0 exactNegParams 3 0` (`pc = 37`) while `recvCell 3 0` is
   still `InFlight`, yielding a **literal `Fault`**. Delivering `fwdPut 0 3` at `i` and running
   `localCopySeg` at `i + 1` yields an explicit signed `DataRace` on `recvCell 3 0`, refuting
   `DRF`, `Safe`, and `ImplementsAll`.

4. **Drop C12 `fwd_signal` `EQ 1` wait (`flagsNoC12 = { withC12FwdWait := false }`, `fixed.py:322`):**
   `sourceExact_no_c12_fwd_wait_fault_and_race` — `metaCta 3` skips the C12 `EQ 1` waits and
   reaches `localCopySeg 0 exactNegParams 3 0` (`pc = 37`) while `fwdPut 0 3` is still `InFlight`
   with stale `recvCell 3 0 = bf16Cell 7`, yielding a **literal `Fault`** and (2 steps later) an
   explicit signed `DataRace` on `recvCell 3 0`, refuting `DRF`, `Safe`, and `ImplementsAll`.

5. **Positive contrast on the exact same `(exactNegParams, exactNegInit)`:**
   `sourceExact_neg_positive` — `sourceExactSingleLaunch reach exactNegParams w` (`flags = .repaired`)
   passes `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and
   `ImplementsAll` against `ExactPostcondition 1 exactNegParams exactNegInit`. -/

namespace VeriTile.Bench.MoeAllToAllInterNode.SourceExactNegative

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingNoIntraBar
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactInv
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactHB
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactProofs
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

/-! ## 1. Flag Presets & Minimal Single-Route Fixture -/

def flagsNoC2  : SourceExactFlags := { withHop1Quiet := false }
def flagsNoC4  : SourceExactFlags := { withC4RelayWait := false }
def flagsNoC11 : SourceExactFlags := { withHop2Quiet := false }
def flagsNoC12 : SourceExactFlags := { withC12FwdWait := false }

/-- Minimal 1-token route: `H = 1`, `maxNumToken = 2`, rank `0` (node 0, local 0) sends 1 token
row to rank `3` (node 1, local 1) via relay rank `2` (node 1, local 0). -/
def exactNegParams : Params where
  H := 1
  maxNumToken := 2
  count := fun s d => if s = 0 ∧ d = 3 then 1 else 0

theorem exactNegParams_fits : exactNegParams.FitsRelay := by
  intro s tn; fin_cases s <;> fin_cases tn <;> decide

theorem exactNegParams_hH : 0 < exactNegParams.H := by decide

/-- BF16 scalar cell helper. -/
noncomputable def exactBf16Cell (v : ℝ) : MemCell := .of .bf16 (FloatDType.bf16.ofReal v)

theorem exactBf16Cell_seven_ne_nine : exactBf16Cell 7 ≠ exactBf16Cell 9 := by
  intro h
  have h1 := congrArg (fun c => (c.readAs .bf16).bind id) h
  simp [exactBf16Cell, FloatDType.ofReal] at h1

/-- Concrete valid initial state for `exactNegParams` (`"input"` = `9`, staging/output = `7`,
`"in_splits"[0,3] = 1`, `"signal_pad"` = `0`). -/
noncomputable def exactNegInit : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      if q.region = "in_splits" then
        if q.space = .global 0 ∧ q.offset = 3 then .of .nat 1 else .of .nat 0
      else if q.region = "input" then
        exactBf16Cell 9
      else if q.region = "transfer_buffer" ∨ q.region = "fwd_buffer" ∨ q.region = "output" then
        exactBf16Cell 7
      else
        .of .nat 0 }

theorem exactNegInit_valid : ValidInit exactNegParams exactNegInit := by
  intro s d; fin_cases s <;> fin_cases d <;> simp [exactNegInit, exactNegParams, inSplitsCell]

private theorem exactNeg_send_0_3 : exactNegParams.sendDataCell 0 3 0 = inputCell 0 0 := by
  simp [Params.sendDataCell, Params.sendOffset, prefixSum, exactNegParams]

private theorem exactNeg_relay_0_3 : exactNegParams.relayDataCell 0 0 3 0 = relayCell 2 0 := by
  simp [Params.relayDataCell, Params.perNodeOffset, exactNegParams, relayOf, nodeOf, localRankOf, rankOf]

private theorem exactNeg_recv_0_3 : exactNegParams.recvDataCell 0 0 3 0 = recvCell 3 0 := by
  simp [Params.recvDataCell, exactNegParams]

private theorem exactNeg_output_0_3 : exactNegParams.outputDataCell 0 3 0 = outputCell 3 0 := by
  simp [Params.outputDataCell, Params.recvOffset, prefixSum, exactNegParams]

private theorem exactNeg_dataPut_0_3 :
    dataPut 0 exactNegParams 0 3 =
      ⟨[inputCell 0 0], [relayCell 2 0], true,
        some ⟨.delivered (pushCta 0), .add, 1, .shmem .release⟩⟩ := by
  unfold dataPut
  have h1 : exactNegParams.count 0 3 * exactNegParams.H = 1 := rfl
  rw [h1]; simp [exactNeg_send_0_3, exactNeg_relay_0_3]

private theorem exactNeg_dataPut_empty {s d : Fin 4} (hne : ¬ (s = 0 ∧ d = 3)) :
    dataPut 0 exactNegParams s d =
      ⟨[], [], true, some ⟨.delivered (pushCta s), .add, 1, .shmem .release⟩⟩ := by
  simp [dataPut, exactNegParams, hne]

private theorem exactNeg_fwdPut_0_3 :
    fwdPut 0 exactNegParams 0 3 =
      ⟨[relayCell 2 0], [recvCell 3 0], true,
        some ⟨.delivered (metaCta 2), .add, 1, .shmem .release⟩⟩ := by
  unfold fwdPut
  have h1 : exactNegParams.count 0 3 * exactNegParams.H = 1 := rfl
  rw [h1]; simp [exactNeg_relay_0_3, exactNeg_recv_0_3, relayOf, nodeOf, localRankOf, rankOf]

private theorem exactNeg_fwdPut_empty {s d : Fin 4} (hne : ¬ (s = 0 ∧ d = 3)) :
    fwdPut 0 exactNegParams s d =
      ⟨[], [], true, some ⟨.delivered (metaCta (relayOf s (nodeOf d))), .add, 1, .shmem .release⟩⟩ := by
  simp [fwdPut, exactNegParams, hne]

/-! ## 2. Pending Balance & Adjacent-Index `¬ HB` Lemmas -/

private theorem fireGroup_pending_balance {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {xs vs} (fg : FireGroup l a m xs final vs) (t : Transfer) :
    (m.trace.countP (fun x => decide (x.2 = .initiate t)) =
      m.trace.countP (fun x => decide (x.2 = .complete t)) +
      m.pending.countP (fun o => decide (o.transfer = t))) →
    (final.trace.countP (fun x => decide (x.2 = .initiate t)) =
      final.trace.countP (fun x => decide (x.2 = .complete t)) +
      final.pending.countP (fun o => decide (o.transfer = t))) := by
  induction fg with
  | nil => exact id
  | @cons s0 x mem pending v xs final vs _ _ _ fire _ ih =>
    intro hbal; apply ih
    have htr : ({ mem := mem, history := s0.history ++ [Occurrence.issued a x], pending := pending } : Machine).trace =
        s0.trace ++ [(x.actor, x.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr, List.countP_append, List.countP_append]
    cases fire with
    | load | store | update | fence | wait | bump | discardAdd =>
      simp only [List.countP_cons, List.countP_nil]; simp; omega
    | initiate act tr _ =>
      simp only [List.countP_cons, List.countP_nil]; by_cases h : tr = t <;> simp [h] <;> omega

private theorem trace_pending_balance {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) (t : Transfer) :
    s.trace.countP (fun x => decide (x.2 = .initiate t)) =
      s.trace.countP (fun x => decide (x.2 = .complete t)) +
      s.pending.countP (fun o => decide (o.transfer = t)) := by
  have hgen : ∀ {s₀ s₁ : Config P} {cs : Schedule}, Run l s₀ cs s₁ →
      (s₀.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s₀.trace.countP (fun x => decide (x.2 = .complete t)) +
        s₀.pending.countP (fun o => decide (o.transfer = t))) →
      (s₁.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s₁.trace.countP (fun x => decide (x.2 = .complete t)) +
        s₁.pending.countP (fun o => decide (o.transfer = t))) := by
    intro s₀ s₁ cs hrun; induction hrun with
    | nil _ => exact id
    | @cons s0 s1 s2 ch cs hstep _ ih =>
      intro hbal; apply ih
      cases hstep with
      | @segment a pc seg mem _ _ _ _ _ =>
        have htr : ({ mem := mem, history := s0.history ++ [.segment a (seg.reads s0.mem) (seg.writes s0.mem)], pending := s0.pending } : Machine).trace =
            s0.trace := by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        simpa [Config.toMachine, htr] using hbal
      | fire _ _ fg => exact fireGroup_pending_balance fg t hbal
      | @deliver pre post o b old hout _ _ _ _ _ _ =>
        have htr : ({ mem := deliverMemory l.cells s0.toMachine o b old, history := s0.history ++ [.delivered o.owner o.transfer o.start], pending := pre ++ post } : Machine).trace =
            s0.trace ++ [(o.owner, .complete o.transfer)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        have hp : s0.pending.countP (fun o' => decide (o'.transfer = t)) =
            (pre ++ post).countP (fun o' => decide (o'.transfer = t)) +
            (if o.transfer = t then 1 else 0) := by
          rw [hout, List.countP_append, List.countP_cons, List.countP_append]
          by_cases h : o.transfer = t
          · simp [h]; omega
          · simp [h]
        change ({ mem := deliverMemory l.cells s0.toMachine o b old, history := s0.history ++ [.delivered o.owner o.transfer o.start], pending := pre ++ post } : Machine).trace.countP (fun x => decide (x.2 = .initiate t)) =
          ({ mem := deliverMemory l.cells s0.toMachine o b old, history := s0.history ++ [.delivered o.owner o.transfer o.start], pending := pre ++ post } : Machine).trace.countP (fun x => decide (x.2 = .complete t)) +
          (pre ++ post).countP (fun o' => decide (o'.transfer = t))
        rw [htr, List.countP_append, List.countP_append]
        simp only [List.countP_cons, List.countP_nil]
        by_cases h : o.transfer = t <;> simp [h] at hp ⊢ <;> omega
  exact hgen run (by simp [Launch.initial, Machine.trace])

private theorem inFlight_iff_mem_pending {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) {q : Addr} :
    InFlight s.trace q ↔ ∃ o ∈ s.pending, q ∈ o.transfer.dst := by
  constructor
  · rintro ⟨t, hpos, hq⟩
    have hbal := trace_pending_balance run t
    have hcnt : 0 < s.pending.countP (fun o => decide (o.transfer = t)) := by
      unfold Transfer.pending at hpos
      have h1 : s.trace.countP (fun x => x.2 = .initiate t) =
          s.trace.countP (fun x => decide (x.2 = .initiate t)) := rfl
      have h2 : s.trace.countP (fun x => x.2 = .complete t) =
          s.trace.countP (fun x => decide (x.2 = .complete t)) := rfl
      omega
    obtain ⟨o, ho, heq⟩ := List.countP_pos_iff.mp hcnt
    rw [decide_eq_true_eq] at heq
    exact ⟨o, ho, heq ▸ hq⟩
  · rintro ⟨o, ho, hq⟩
    have hbal := trace_pending_balance run o.transfer
    have hpos : 0 < s.pending.countP (fun o' => decide (o'.transfer = o.transfer)) :=
      List.countP_pos_iff.mpr ⟨o, ho, by simp⟩
    refine ⟨o.transfer, ?_, hq⟩
    unfold Transfer.pending
    have h1 : s.trace.countP (fun x => x.2 = .initiate o.transfer) =
        s.trace.countP (fun x => decide (x.2 = .initiate o.transfer)) := rfl
    have h2 : s.trace.countP (fun x => x.2 = .complete o.transfer) =
        s.trace.countP (fun x => decide (x.2 = .complete o.transfer)) := rfl
    omega

private theorem directHB_of_hb_succ {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    (hhb : HB l h q i (i + 1)) : DirectHB l h q i (i + 1) := by
  cases hhb with
  | single d => exact d
  | tail h1 h2 =>
    have := HB.lt h1
    have := h2.choose_spec.choose_spec.2.2.1
    omega

private theorem not_hb_delivered_to_delivered {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    {a b : Agent} {t t' : Transfer} {st st' : Nat}
    (hi : h[i]? = some (.delivered a t st)) (hj : h[i + 1]? = some (.delivered b t' st')) :
    ¬ HB l h q i (i + 1) := by
  intro hhb
  obtain ⟨x, y, hx, hy, _, hdir⟩ := directHB_of_hb_succ hhb
  rw [hi] at hx; cases hx; rw [hj] at hy; cases hy
  rcases hdir with hpo | hround | hinit | hsync | hcnt | hbar | hquiet
  · simp [Occurrence.program?] at hpo
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hyw, _⟩ := hround
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, hx', _⟩ := hinit; cases hx'
  · obtain ⟨_, _, _, _, _, hy', _, _, ⟨_, _, _, _, haq, _⟩⟩ := hsync
    simp [Occurrence.event?] at hy'; rcases hy' with rfl; simp [Event.acquireOf?] at haq
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hyw, _⟩ := hcnt
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, _, _, hyw, _⟩ := hbar.target
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hlt1, hlt2, _⟩ := hquiet.counted; omega

private theorem not_hb_delivered_to_segment {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    {a b : Agent} {t : Transfer} {st : Nat} {R W : Set Addr}
    (hi : h[i]? = some (.delivered a t st)) (hj : h[i + 1]? = some (.segment b R W)) :
    ¬ HB l h q i (i + 1) := by
  intro hhb
  obtain ⟨x, y, hx, hy, _, hdir⟩ := directHB_of_hb_succ hhb
  rw [hi] at hx; cases hx; rw [hj] at hy; cases hy
  rcases hdir with hpo | hround | hinit | hsync | hcnt | hbar | hquiet
  · simp [Occurrence.program?] at hpo
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hyw, _⟩ := hround
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, hx', _⟩ := hinit; cases hx'
  · obtain ⟨_, _, _, _, _, hy', _⟩ := hsync; simp [Occurrence.event?] at hy'
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hyw, _⟩ := hcnt
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, _, _, hyw, _⟩ := hbar.target
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hlt1, hlt2, _⟩ := hquiet.counted; omega

/-! ## 3. Compact Reachable-Prefix Stepper (`ExactNegState`, `ExactNegInv`) -/

private structure ExactNegState where
  mPC : Fin 4 → Nat
  pPC : Fin 4 → Nat
  sig : Fin 4 → Fin 5 → Nat
  dataInit : Bool
  dataDeliv : Bool
  fwdInit : Bool
  fwdDeliv : Bool
  pushDeliv : Fin 4 → Nat
  fwdDelivCnt : Fin 4 → Nat

private def ExactNegState.init : ExactNegState where
  mPC := fun _ => 0
  pPC := fun _ => 0
  sig := fun _ _ => 0
  dataInit := false
  dataDeliv := false
  fwdInit := false
  fwdDeliv := false
  pushDeliv := fun _ => 0
  fwdDelivCnt := fun _ => 0

private def ExactNegState.peBarCnt (ns : ExactNegState) : Nat :=
  (if 6 < ns.mPC 0 then 1 else 0) + (if 6 < ns.mPC 1 then 1 else 0) +
  (if 6 < ns.mPC 2 then 1 else 0) + (if 6 < ns.mPC 3 then 1 else 0)

private def ExactNegState.gridBarCnt (ns : ExactNegState) (r : Fin 4) : Nat :=
  (if 9 < ns.mPC r then 1 else 0) + (if 31 < ns.mPC r then 1 else 0) +
  (if 1 < ns.pPC r then 1 else 0) + (if 17 < ns.pPC r then 1 else 0)

private def Reachable (l : Launch Nat) (init : DistState) (s : Config Nat) : Prop :=
  ∃ sched, Run l (l.initial init) sched s

private theorem run_append' {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem reachable_step {l : Launch Nat} {init : DistState} {s s' : Config Nat} {c : Choice}
    (hr : Reachable l init s) (hst : step l s c s') : Reachable l init s' := by
  obtain ⟨cs, r⟩ := hr; exact ⟨cs ++ [c], run_append' r (.cons hst (.nil _))⟩

private theorem counter_val_append {ic : Counter → Nat} {tr : Trace} {a : Agent} {e : Event} {c : Counter} :
    Counter.value ic (tr ++ [(a, e)]) c =
      match e.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value ic tr c) b.amount else Counter.value ic tr c
      | none => Counter.value ic tr c := by
  simp [Counter.value, List.foldl_append]; rfl

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem addr_reg_ne {a b : Addr} (h : a = b) (hne : a.region ≠ b.region) : False :=
  hne (congrArg Addr.region h)

private theorem exec_turn {l : Launch Nat} {init : DistState} {s : Config Nat} {a : Agent}
    {pc : Nat} {st : PlanStep} {mem1 mem2 : DistState} {pend2 : List Outstanding} {ret : Option MemCell}
    (hr : Reachable l init s) (atPC : s.pc a = some (.ready pc))
    (hseg : (l.program a).segment pc = st.seg)
    (hnext : (l.program a).next pc s.mem = .emitGroup st.emit [] (fun _ => pc + 1))
    (hownSeg : st.seg.agent = a) (hownEmit : st.emit.actor.within a)
    (haccSeg : ∀ q ∈ st.seg.reads s.mem ∪ st.seg.writes s.mem, AccessibleAt l.symm a q ∧ ¬ InFlight s.trace q)
    (hrunSeg : st.seg.run s.mem = some mem1)
    (haccEmit : st.emit.event.AccessibleBy l.symm st.emit.actor)
    (hfreeEmit : ∀ k q m, (k, q, m) ∈ st.emit.event.accesses → ¬ InFlight s.trace q)
    (hordEmit : ¬ PendingFence { mem := mem1, history := s.history ++ [.segment a (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit)
    (hfire : Fire l { mem := mem1, history := s.history ++ [.segment a (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit mem2 pend2 ret) :
    Reachable l init
      { mem := mem2
        history := s.history ++ [.segment a (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued a st.emit]
        pending := pend2
        pc := Function.update s.pc a (some (.ready (pc + 1))) } := by
  let s1 : Config Nat :=
    { mem := mem1
      history := s.history ++ [.segment a (st.seg.reads s.mem) (st.seg.writes s.mem)]
      pending := s.pending
      pc := Function.update s.pc a (some (.waiting st.emit [] (fun _ => pc + 1))) }
  have hstep1 : step l s (.agent a) s1 := by
    have hs := step.segment atPC hseg.symm hownSeg haccSeg hrunSeg
    simpa [s1, hnext, Next.cursor] using hs
  have htr1 : s1.trace = s.trace := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  have hstep2 : step l s1 (.agent a)
      { mem := mem2
        history := s1.history ++ [.issued a st.emit]
        pending := pend2
        pc := Function.update s1.pc a (some (.ready (pc + 1))) } :=
    step.fire (s := s1) (a := a) (h := st.emit) (t := []) (k := fun _ => pc + 1)
      (by dsimp only [s1]; exact Function.update_self _ _ _)
      (by intro x hx; simp at hx; subst hx; exact hownEmit)
      (.cons haccEmit (by simpa [htr1] using hfreeEmit) hordEmit hfire (.nil _))
  have hpcEq : Function.update s1.pc a (some (.ready (pc + 1))) = Function.update s.pc a (some (.ready (pc + 1))) := by
    funext x; by_cases h : x = a <;> simp [s1, h]
  rw [hpcEq] at hstep2
  exact reachable_step (reachable_step hr hstep1) hstep2

/-- Lightweight invariant driving ALL FOUR negative controls on `sourceExactLaunch 1 flags reach exactNegParams w`.
Empty transfers (`dataPut`/`fwdPut` for `(s,d) ≠ (0,3)`) and all `metaPut`s are delivered immediately upon
initiation, so `s.pending` holds ONLY `dataPut 0 3` (when `dataInit ∧ !dataDeliv`) and `fwdPut 0 3`
(when `fwdInit ∧ !fwdDeliv`) — at most 2 elements! -/
private structure ExactNegInv (flags : SourceExactFlags) (reach : ShmemReach) (w : CellWrites)
    (ns : ExactNegState) (s : Config Nat) : Prop where
  reachCfg : Reachable (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit s
  mBnd : ∀ r, ns.mPC r ≤ 37
  pBnd : ∀ r, ns.pPC r ≤ 18
  pcM : ∀ r, s.pc (metaCta r) = some (.ready (ns.mPC r))
  pcP : ∀ r, s.pc (pushCta r) = some (.ready (ns.pPC r))
  memInSplits : ∀ r d, s.mem.cell (inSplitsCell r d) = .of .nat (exactNegParams.count r d)
  memInput : s.mem.cell (inputCell 0 0) = exactBf16Cell 9
  memRelay : s.mem.cell (relayCell 2 0) = if ns.dataDeliv then exactBf16Cell 9 else exactBf16Cell 7
  memRecv : s.mem.cell (recvCell 3 0) = if ns.fwdDeliv then exactBf16Cell 9 else exactBf16Cell 7
  memSig : ∀ r idx, s.mem.cell (exactSigCellOf r idx) = .of .nat (ns.sig r idx)
  cntPe : Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount s.trace peBar = ns.peBarCnt
  cntGr : ∀ r, Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount s.trace (gridBar r) = ns.gridBarCnt r
  cntPushDeliv : ∀ r, Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount s.trace (.delivered (pushCta r)) = ns.pushDeliv r
  cntFwdDeliv : ∀ r, Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount s.trace (.delivered (metaCta r)) = ns.fwdDelivCnt r
  pendAll : ∀ o ∈ s.pending,
    (o.owner = pushCta 0 ∧ o.transfer = dataPut 0 exactNegParams 0 3 ∧ o.values = none) ∨
    (o.owner = metaCta 2 ∧ o.transfer = fwdPut 0 exactNegParams 0 3 ∧ o.values = none)
  pendData : ns.dataInit = true → ns.dataDeliv = false →
    ∃ o ∈ s.pending, o.owner = pushCta 0 ∧ o.transfer = dataPut 0 exactNegParams 0 3 ∧ o.values = none
  pendFwd : ns.fwdInit = true → ns.fwdDeliv = false →
    ∃ o ∈ s.pending, o.owner = metaCta 2 ∧ o.transfer = fwdPut 0 exactNegParams 0 3 ∧ o.values = none
  noPendData : (ns.dataInit = false ∨ ns.dataDeliv = true) →
    ∀ o ∈ s.pending, o.transfer ≠ dataPut 0 exactNegParams 0 3
  noPendFwd : (ns.fwdInit = false ∨ ns.fwdDeliv = true) →
    ∀ o ∈ s.pending, o.transfer ≠ fwdPut 0 exactNegParams 0 3
  pendUniq : ∀ pre o mid o' post, s.pending = pre ++ o :: mid ++ o' :: post → o.transfer ≠ o'.transfer

private theorem exactNegInv_init (flags : SourceExactFlags) (reach : ShmemReach) (w : CellWrites) :
    ExactNegInv flags reach w ExactNegState.init
      ((sourceExactLaunch 1 flags reach exactNegParams w).initial exactNegInit) where
  reachCfg := ⟨[], .nil _⟩
  mBnd _ := Nat.zero_le _
  pBnd _ := Nat.zero_le _
  pcM r := by simp [Launch.initial, sourceExactLaunch, agentRole_metaCta, ExactNegState.init]
  pcP r := by simp [Launch.initial, sourceExactLaunch, agentRole_pushCta, ExactNegState.init]
  memInSplits r d := by fin_cases r <;> fin_cases d <;> simp [Launch.initial, exactNegInit, exactNegParams, inSplitsCell]
  memInput := by simp [Launch.initial, exactNegInit, inputCell]
  memRelay := by simp [Launch.initial, exactNegInit, relayCell, ExactNegState.init]
  memRecv := by simp [Launch.initial, exactNegInit, recvCell, ExactNegState.init]
  memSig r idx := by
    have hreg := exactSigCellOf_region r idx
    simp [Launch.initial, exactNegInit, ExactNegState.init, hreg]
  cntPe := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, sourceExactLaunch, peBar, ExactNegState.peBarCnt, ExactNegState.init]
  cntGr r := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, sourceExactLaunch, gridBar, ExactNegState.gridBarCnt, ExactNegState.init]
  cntPushDeliv r := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, sourceExactLaunch, ExactNegState.init]
  cntFwdDeliv r := by simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, sourceExactLaunch, ExactNegState.init]
  pendAll _ h := by simp [Launch.initial] at h
  pendData h := by simp [ExactNegState.init] at h
  pendFwd h := by simp [ExactNegState.init] at h
  noPendData _ _ h := by simp [Launch.initial] at h
  noPendFwd _ _ h := by simp [Launch.initial] at h
  pendUniq pre o mid o' post h := by simp [Launch.initial] at h

private theorem negInv_not_inFlight_of_region {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) {q : Addr}
    (hne1 : q.region ≠ "transfer_buffer") (hne2 : q.region ≠ "fwd_buffer") :
    ¬ InFlight s.trace q := by
  obtain ⟨_, run⟩ := inv.reachCfg
  rw [inFlight_iff_mem_pending run]
  rintro ⟨o, ho, hq⟩
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩
  · rw [htr, exactNeg_dataPut_0_3] at hq; simp at hq; exact hne1 (by rw [hq]; rfl)
  · rw [htr, exactNeg_fwdPut_0_3] at hq; simp at hq; exact hne2 (by rw [hq]; rfl)

private theorem negInv_pending_empty {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s)
    (hd : ns.dataInit = false ∨ ns.dataDeliv = true)
    (hf : ns.fwdInit = false ∨ ns.fwdDeliv = true) : s.pending = [] := by
  cases hp : s.pending with
  | nil => rfl
  | cons o tl =>
    have ho : o ∈ s.pending := by rw [hp]; simp
    rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩
    · exact False.elim (inv.noPendData hd o ho htr)
    · exact False.elim (inv.noPendFwd hf o ho htr)

private theorem negInv_not_pendingFence {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (m' : DistState) (h' : History) (e : Emission)
    (harr : (∀ n o, e.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) ∨
      ((ns.dataInit = false ∨ ns.dataDeliv = true) ∧ (ns.fwdInit = false ∨ ns.fwdDeliv = true))) :
    ¬ PendingFence { mem := m', history := h', pending := s.pending } e := by
  rintro (⟨old, ho, _, _, _, _, _, hnbi, _⟩ | ⟨⟨n, o, hev⟩, old, ho, _⟩)
  · rcases inv.pendAll old ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩
    · rw [htr, exactNeg_dataPut_0_3] at hnbi; cases hnbi
    · rw [htr, exactNeg_fwdPut_0_3] at hnbi; cases hnbi
  · rcases harr with hna | ⟨hd, hf⟩
    · exact hna n o hev
    · rw [negInv_pending_empty inv hd hf] at ho; cases ho

private theorem negInv_not_fencedBefore {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) {prior o : Outstanding} (hpr : prior ∈ s.pending) :
    ¬ FencedBefore s.toMachine prior o := by
  intro ⟨hnbi, _⟩
  rcases inv.pendAll prior hpr with ⟨_, htr, _⟩ | ⟨_, htr, _⟩
  · rw [htr, exactNeg_dataPut_0_3] at hnbi; cases hnbi
  · rw [htr, exactNeg_fwdPut_0_3] at hnbi; cases hnbi

private theorem negInv_program_meta (flags : SourceExactFlags) (reach : ShmemReach) (w : CellWrites)
    (r : Fin 4) (pc : Nat) (hlt : pc < 42) :
    ((sourceExactLaunch 1 flags reach exactNegParams w).program (metaCta r)).segment pc =
      (exactMetaStep flags exactNegParams r 0 ⟨pc, hlt⟩).seg ∧
    ∀ σ, ((sourceExactLaunch 1 flags reach exactNegParams w).program (metaCta r)).next pc σ =
      .emitGroup (exactMetaStep flags exactNegParams r 0 ⟨pc, hlt⟩).emit [] (fun _ => pc + 1) := by
  have h1 : pc < 1 * 42 := by omega
  have hdiv : pc / 42 = 0 := Nat.div_eq_of_lt hlt
  have hmod : pc % 42 = pc := Nat.mod_eq_of_lt hlt
  have hplan : exactPlanOf 1 flags exactNegParams (metaCta r) = exactMetaPlan 1 flags exactNegParams r := by
    simp [exactPlanOf, agentRole_metaCta]
  have hget : (exactMetaPlan 1 flags exactNegParams r)[pc]? = some (exactMetaStep flags exactNegParams r 0 ⟨pc, hlt⟩) := by
    rw [exactMetaPlan_getElem?, if_pos h1]
    congr 1; simp only [hdiv, hmod]
  constructor
  · simp [sourceExactLaunch, hplan, hget]
  · intro σ; simp [sourceExactLaunch, hplan, hget]

private theorem negInv_program_push (flags : SourceExactFlags) (reach : ShmemReach) (w : CellWrites)
    (r : Fin 4) (pc : Nat) (hlt : pc < 26) :
    ((sourceExactLaunch 1 flags reach exactNegParams w).program (pushCta r)).segment pc =
      (exactPushStep flags exactNegParams r 0 ⟨pc, hlt⟩).seg ∧
    ∀ σ, ((sourceExactLaunch 1 flags reach exactNegParams w).program (pushCta r)).next pc σ =
      .emitGroup (exactPushStep flags exactNegParams r 0 ⟨pc, hlt⟩).emit [] (fun _ => pc + 1) := by
  have h1 : pc < 1 * 26 := by omega
  have hdiv : pc / 26 = 0 := Nat.div_eq_of_lt hlt
  have hmod : pc % 26 = pc := Nat.mod_eq_of_lt hlt
  have hplan : exactPlanOf 1 flags exactNegParams (pushCta r) = exactPushPlan 1 flags exactNegParams r := by
    simp [exactPlanOf, agentRole_pushCta]
  have hget : (exactPushPlan 1 flags exactNegParams r)[pc]? = some (exactPushStep flags exactNegParams r 0 ⟨pc, hlt⟩) := by
    rw [exactPushPlan_getElem?, if_pos h1]
    congr 1; simp only [hdiv, hmod]
  constructor
  · simp [sourceExactLaunch, hplan, hget]
  · intro σ; simp [sourceExactLaunch, hplan, hget]

private theorem neg_bumpMem_other (w : CellWrites) (σ : DistState) (b : Bump) (old : Nat) {q : Addr}
    (hne : ∀ p', b.counter = .word p' → p' ≠ q) :
    (bumpMem w σ b old).cell q = σ.cell q := by
  unfold bumpMem; cases hc : b.counter with
  | word p' => exact w.read_other _ _ _ _ (hne p' hc).symm
  | delivered _ | rendezvous _ | phase _ => rfl

private theorem neg_bumpMem_word (w : CellWrites) (σ : DistState) (q : Addr) (op : SignalOp)
    (amt : Nat) (mode : Mode) (old : Nat) :
    (bumpMem w σ ⟨.word q, op, amt, mode⟩ old).cell q =
      .of .nat (match op with | .add => old + amt | .set => amt) := by
  unfold bumpMem; cases op <;> exact w.read_same _ _ _

private theorem neg_deliverMemory_other (w : CellWrites) (s : Machine) (o : Outstanding) (b : Bump)
    (old : Nat) {q : Addr} (hnd : q ∉ o.transfer.dst) (hnb : ∀ p', b.counter = .word p' → p' ≠ q) :
    (deliverMemory w s o b old).cell q = s.mem.cell q := by
  unfold deliverMemory
  rw [neg_bumpMem_other w _ b old hnb]
  have hfold : ∀ (xs : List (Addr × MemCell)) (σ : DistState),
      (∀ kv ∈ xs, kv.1 ≠ q) →
      (xs.foldl (fun σ' (kv : Addr × MemCell) => w.put σ' kv.1 kv.2) σ).cell q = σ.cell q := by
    intro xs; induction xs with
    | nil => intro σ _; rfl
    | cons kv tl ih =>
      intro σ hne
      rw [List.foldl_cons, ih _ (fun kv' h' => hne kv' (List.mem_cons_of_mem _ h')),
          w.read_other _ _ _ _ (hne kv List.mem_cons_self).symm]
  apply hfold; intro kv hmem heq
  have hfst := List.mem_map.mpr ⟨kv, hmem, heq⟩
  have hsub : ∀ (l₁ : List Addr) (l₂ : List MemCell), ∀ x ∈ (l₁.zip l₂).map Prod.fst, x ∈ l₁ := by
    intro l₁; induction l₁ with
    | nil => intro _ _ h; simp at h
    | cons a l₁ ih =>
      intro l₂ x h; cases l₂ with
      | nil => simp at h
      | cons b l₂ =>
        simp only [List.zip_cons_cons, List.map_cons, List.mem_cons] at h
        rcases h with rfl | h'
        · exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ (ih l₂ x h')
  exact hnd (hsub _ _ q hfst)


/-! ### Generic One-Step Wrappers (Idle-Segment `metaCta` & `pushCta` Steps) -/

private theorem fin4_cases (r : Fin 4) : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by omega

private theorem neg_count?_nonword {flags reach w} {s : Config Nat} (mem' : DistState) (a : Agent) (rd wr : Set Addr)
    (c : Counter) (n : Nat) (hnotw : ∀ p, c ≠ .word p)
    (hval : Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount s.trace c = n) :
    ({ mem := mem', history := s.history ++ [.segment a rd wr], pending := s.pending } : Machine).count?
      (sourceExactLaunch 1 flags reach exactNegParams w).initialCount c = some n := by
  cases c with
  | word p => exact absurd rfl (hnotw p)
  | delivered _ | rendezvous _ | phase _ =>
    change some (Counter.value _ ({ mem := mem', history := s.history ++ [.segment a rd wr], pending := s.pending } : Machine).trace _) = some n
    have htr : ({ mem := mem', history := s.history ++ [.segment a rd wr], pending := s.pending } : Machine).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr, hval]

private theorem negInv_readMetaForPush_ok {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r d : Fin 4) :
    ∀ q ∈ (readMetaForPushSeg r d).reads s.mem ∪ (readMetaForPushSeg r d).writes s.mem,
      AccessibleAt isExactSymm (pushCta r) q ∧ ¬ InFlight s.trace q := by
  intro q hq
  simp only [readMetaForPushSeg, readOnlySeg, Set.union_empty, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
  rcases hq with rfl | rfl | rfl
  · exact ⟨by simp [AccessibleAt, Accessible, inSplitsCell, pushCta, Agent.rankOf], negInv_not_inFlight_of_region inv (by simp [inSplitsCell]) (by simp [inSplitsCell])⟩
  · exact ⟨by simp [AccessibleAt, Accessible, inOffCell, pushCta, Agent.rankOf], negInv_not_inFlight_of_region inv (by simp [inOffCell]) (by simp [inOffCell])⟩
  · exact ⟨by simp [AccessibleAt, Accessible, perNodeOffCell, pushCta, Agent.rankOf], negInv_not_inFlight_of_region inv (by simp [perNodeOffCell]) (by simp [perNodeOffCell])⟩

private theorem neg_peBarCnt_upd_meta (ns : ExactNegState) (r : Fin 4) (pc : Nat)
    (hpc : ns.mPC r = pc) (hne6 : pc ≠ 6) (sig' : Fin 4 → Fin 5 → Nat) :
    ({ ns with mPC := Function.update ns.mPC r (pc + 1), sig := sig' } : ExactNegState).peBarCnt = ns.peBarCnt := by
  unfold ExactNegState.peBarCnt
  rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
    (simp [Function.update_self, Function.update_of_ne, hpc]; split_ifs <;> omega)

private theorem exactNegState_ext {a b : ExactNegState}
    (h1 : a.mPC = b.mPC) (h2 : a.pPC = b.pPC) (h3 : a.sig = b.sig)
    (h4 : a.dataInit = b.dataInit) (h5 : a.dataDeliv = b.dataDeliv)
    (h6 : a.fwdInit = b.fwdInit) (h7 : a.fwdDeliv = b.fwdDeliv)
    (h8 : a.pushDeliv = b.pushDeliv) (h9 : a.fwdDelivCnt = b.fwdDelivCnt) : a = b := by
  cases a; cases b; simp_all

private theorem exactNegInv_cast {flags reach w ns₁ ns₂ s}
    (inv : ExactNegInv flags reach w ns₁ s)
    (h1 : ns₁.mPC = ns₂.mPC) (h2 : ns₁.pPC = ns₂.pPC) (h3 : ns₁.sig = ns₂.sig)
    (h4 : ns₁.dataInit = ns₂.dataInit) (h5 : ns₁.dataDeliv = ns₂.dataDeliv)
    (h6 : ns₁.fwdInit = ns₂.fwdInit) (h7 : ns₁.fwdDeliv = ns₂.fwdDeliv)
    (h8 : ns₁.pushDeliv = ns₂.pushDeliv) (h9 : ns₁.fwdDelivCnt = ns₂.fwdDelivCnt) :
    ExactNegInv flags reach w ns₂ s :=
  exactNegState_ext h1 h2 h3 h4 h5 h6 h7 h8 h9 ▸ inv

private theorem neg_peBarCnt_inc_meta (ns : ExactNegState) (r : Fin 4)
    (hpc : ns.mPC r = 6) (sig' : Fin 4 → Fin 5 → Nat) :
    ({ ns with mPC := Function.update ns.mPC r 7, sig := sig' } : ExactNegState).peBarCnt = ns.peBarCnt + 1 := by
  unfold ExactNegState.peBarCnt
  rcases fin4_cases r with rfl | rfl | rfl | rfl <;>
    (simp [Function.update_self, Function.update_of_ne, hpc]; try omega)

private theorem neg_gridBarCnt_upd_meta (ns : ExactNegState) (r r' : Fin 4) (pc : Nat)
    (hpc : ns.mPC r = pc) (hne9 : pc ≠ 9) (hne31 : pc ≠ 31) (sig' : Fin 4 → Fin 5 → Nat) :
    ({ ns with mPC := Function.update ns.mPC r (pc + 1), sig := sig' } : ExactNegState).gridBarCnt r' = ns.gridBarCnt r' := by
  unfold ExactNegState.gridBarCnt
  by_cases h : r' = r
  · subst h; simp only [Function.update_self, hpc]; split_ifs <;> omega
  · simp only [Function.update_of_ne h]

private theorem neg_gridBarCnt_upd_push (ns : ExactNegState) (r r' : Fin 4) (pc : Nat)
    (hpc : ns.pPC r = pc) (hne1 : pc ≠ 1) (hne17 : pc ≠ 17) (sig' : Fin 4 → Fin 5 → Nat) :
    ({ ns with pPC := Function.update ns.pPC r (pc + 1), sig := sig' } : ExactNegState).gridBarCnt r' = ns.gridBarCnt r' := by
  unfold ExactNegState.gridBarCnt
  by_cases h : r' = r
  · subst h; simp only [Function.update_self, hpc]; split_ifs <;> omega
  · simp only [Function.update_of_ne h]

private theorem neg_meta_idle_step {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (pc : Nat) (hpc : ns.mPC r = pc) (hlt : pc < 37)
    (ev : Event) (hst : exactMetaStep flags exactNegParams r 0 ⟨pc, by omega⟩ = mkStep (metaCta r) ev)
    (hord : (∀ n o, ev ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) ∨
      ((ns.dataInit = false ∨ ns.dataDeliv = true) ∧ (ns.fwdInit = false ∨ ns.fwdDeliv = true)))
    (hacc : ev.AccessibleBy isExactSymm (metaCta r))
    (hfree : ∀ k q m, (k, q, m) ∈ ev.accesses → ¬ InFlight s.trace q)
    {mem2 : DistState} {ret : Option MemCell}
    (hfire : Fire (sourceExactLaunch 1 flags reach exactNegParams w)
      { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }
      ⟨metaCta r, ev, .noValue⟩ mem2 s.pending ret)
    {sig' : Fin 4 → Fin 5 → Nat}
    (hmemIn : ∀ r' d, mem2.cell (inSplitsCell r' d) = s.mem.cell (inSplitsCell r' d))
    (hmemInp : mem2.cell (inputCell 0 0) = s.mem.cell (inputCell 0 0))
    (hmemRel : mem2.cell (relayCell 2 0) = s.mem.cell (relayCell 2 0))
    (hmemRec : mem2.cell (recvCell 3 0) = s.mem.cell (recvCell 3 0))
    (hmemSig : ∀ r' idx, mem2.cell (exactSigCellOf r' idx) = .of .nat (sig' r' idx))
    (hcntPe : Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount
      (s.trace ++ [(metaCta r, ev)]) peBar = ({ ns with mPC := Function.update ns.mPC r (pc + 1), sig := sig' } : ExactNegState).peBarCnt)
    (hcntGr : ∀ r', Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount
      (s.trace ++ [(metaCta r, ev)]) (gridBar r') = ({ ns with mPC := Function.update ns.mPC r (pc + 1), sig := sig' } : ExactNegState).gridBarCnt r')
    (hcntPD : ∀ r', Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount
      (s.trace ++ [(metaCta r, ev)]) (.delivered (pushCta r')) = ns.pushDeliv r')
    (hcntFD : ∀ r', Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount
      (s.trace ++ [(metaCta r, ev)]) (.delivered (metaCta r')) = ns.fwdDelivCnt r') :
    ∃ s', ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC r (pc + 1), sig := sig' } s' := by
  have hprog := negInv_program_meta flags reach w r pc (by omega)
  have hhr := exec_turn (a := metaCta r) (st := mkStep (metaCta r) ev)
    inv.reachCfg (by simpa [hpc] using inv.pcM r)
    (by rw [hprog.1, hst]) (by rw [hprog.2 s.mem, hst])
    rfl (agent_within_self _)
    (by simp [mkStep, idleSeg]) rfl hacc hfree
    (negInv_not_pendingFence inv _ _ _ hord)
    (by simpa [mkStep, idleSeg] using hfire)
  have htr : ({ mem := mem2, history := s.history ++ [.segment (metaCta r) ((mkStep (metaCta r) ev).seg.reads s.mem) ((mkStep (metaCta r) ev).seg.writes s.mem)] ++ [.issued (metaCta r) (mkStep (metaCta r) ev).emit], pending := s.pending } : Machine).trace =
      s.trace ++ [(metaCta r, ev)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?, mkStep]
  refine ⟨_, {
    reachCfg := hhr
    mBnd := fun r' => by
      by_cases h : r' = r
      · subst h; simp only [Function.update_self]; omega
      · simp only [Function.update_of_ne h]; exact inv.mBnd r'
    pBnd := inv.pBnd
    pcM := fun r' => by
      dsimp only; by_cases h : r' = r
      · subst h; simp
      · rw [Function.update_of_ne (fun heq => h (metaCta_inj heq)), Function.update_of_ne h]; exact inv.pcM r'
    pcP := fun r' => by dsimp only; rw [Function.update_of_ne (fun heq => metaCta_ne_pushCta r r' heq.symm)]; exact inv.pcP r'
    memInSplits := fun r' d => by rw [hmemIn]; exact inv.memInSplits r' d
    memInput := by rw [hmemInp]; exact inv.memInput
    memRelay := by rw [hmemRel]; exact inv.memRelay
    memRecv := by rw [hmemRec]; exact inv.memRecv
    memSig := hmemSig
    cntPe := by rw [htr]; exact hcntPe
    cntGr := fun r' => by rw [htr]; exact hcntGr r'
    cntPushDeliv := fun r' => by rw [htr]; exact hcntPD r'
    cntFwdDeliv := fun r' => by rw [htr]; exact hcntFD r'
    pendAll := inv.pendAll, pendData := inv.pendData, pendFwd := inv.pendFwd
    noPendData := inv.noPendData, noPendFwd := inv.noPendFwd, pendUniq := inv.pendUniq }⟩

private theorem neg_push_idle_step {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (pc : Nat) (hpc : ns.pPC r = pc) (hlt : pc < 18)
    (ev : Event) (hst : exactPushStep flags exactNegParams r 0 ⟨pc, by omega⟩ = mkStep (pushCta r) ev)
    (hord : (∀ n o, ev ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) ∨
      ((ns.dataInit = false ∨ ns.dataDeliv = true) ∧ (ns.fwdInit = false ∨ ns.fwdDeliv = true)))
    (hacc : ev.AccessibleBy isExactSymm (pushCta r))
    (hfree : ∀ k q m, (k, q, m) ∈ ev.accesses → ¬ InFlight s.trace q)
    {mem2 : DistState} {ret : Option MemCell}
    (hfire : Fire (sourceExactLaunch 1 flags reach exactNegParams w)
      { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending }
      ⟨pushCta r, ev, .noValue⟩ mem2 s.pending ret)
    {sig' : Fin 4 → Fin 5 → Nat}
    (hmemIn : ∀ r' d, mem2.cell (inSplitsCell r' d) = s.mem.cell (inSplitsCell r' d))
    (hmemInp : mem2.cell (inputCell 0 0) = s.mem.cell (inputCell 0 0))
    (hmemRel : mem2.cell (relayCell 2 0) = s.mem.cell (relayCell 2 0))
    (hmemRec : mem2.cell (recvCell 3 0) = s.mem.cell (recvCell 3 0))
    (hmemSig : ∀ r' idx, mem2.cell (exactSigCellOf r' idx) = .of .nat (sig' r' idx))
    (hcntPe : Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount
      (s.trace ++ [(pushCta r, ev)]) peBar = ns.peBarCnt)
    (hcntGr : ∀ r', Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount
      (s.trace ++ [(pushCta r, ev)]) (gridBar r') = ({ ns with pPC := Function.update ns.pPC r (pc + 1), sig := sig' } : ExactNegState).gridBarCnt r')
    (hcntPD : ∀ r', Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount
      (s.trace ++ [(pushCta r, ev)]) (.delivered (pushCta r')) = ns.pushDeliv r')
    (hcntFD : ∀ r', Counter.value (sourceExactLaunch 1 flags reach exactNegParams w).initialCount
      (s.trace ++ [(pushCta r, ev)]) (.delivered (metaCta r')) = ns.fwdDelivCnt r') :
    ∃ s', ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r (pc + 1), sig := sig' } s' := by
  have hprog := negInv_program_push flags reach w r pc (by omega)
  have hhr := exec_turn (a := pushCta r) (st := mkStep (pushCta r) ev)
    inv.reachCfg (by simpa [hpc] using inv.pcP r)
    (by rw [hprog.1, hst]) (by rw [hprog.2 s.mem, hst])
    rfl (agent_within_self _)
    (by simp [mkStep, idleSeg]) rfl hacc hfree
    (negInv_not_pendingFence inv _ _ _ hord)
    (by simpa [mkStep, idleSeg] using hfire)
  have htr : ({ mem := mem2, history := s.history ++ [.segment (pushCta r) ((mkStep (pushCta r) ev).seg.reads s.mem) ((mkStep (pushCta r) ev).seg.writes s.mem)] ++ [.issued (pushCta r) (mkStep (pushCta r) ev).emit], pending := s.pending } : Machine).trace =
      s.trace ++ [(pushCta r, ev)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?, mkStep]
  refine ⟨_, {
    reachCfg := hhr
    mBnd := inv.mBnd
    pBnd := fun r' => by
      by_cases h : r' = r
      · subst h; simp only [Function.update_self]; omega
      · simp only [Function.update_of_ne h]; exact inv.pBnd r'
    pcM := fun r' => by dsimp only; rw [Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcM r'
    pcP := fun r' => by
      dsimp only; by_cases h : r' = r
      · subst h; simp
      · rw [Function.update_of_ne (fun heq => h (pushCta_inj heq)), Function.update_of_ne h]; exact inv.pcP r'
    memInSplits := fun r' d => by rw [hmemIn]; exact inv.memInSplits r' d
    memInput := by rw [hmemInp]; exact inv.memInput
    memRelay := by rw [hmemRel]; exact inv.memRelay
    memRecv := by rw [hmemRec]; exact inv.memRecv
    memSig := hmemSig
    cntPe := by rw [htr]; exact hcntPe
    cntGr := fun r' => by rw [htr]; exact hcntGr r'
    cntPushDeliv := fun r' => by rw [htr]; exact hcntPD r'
    cntFwdDeliv := fun r' => by rw [htr]; exact hcntFD r'
    pendAll := inv.pendAll, pendData := inv.pendData, pendFwd := inv.pendFwd
    noPendData := inv.noPendData, noPendFwd := inv.noPendFwd, pendUniq := inv.pendUniq }⟩

/-- Specialized 1-liner: `metaCta r` executes a `.fence m` step (`pc ∉ {6, 9, 31}`). -/
private theorem neg_meta_fence {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (pc : Nat) (hpc : ns.mPC r = pc) (hlt : pc < 37)
    (hneBar : pc ≠ 6 ∧ pc ≠ 9 ∧ pc ≠ 31) {m : Mode}
    (hst : exactMetaStep flags exactNegParams r 0 ⟨pc, by omega⟩ = mkStep (metaCta r) (.fence m)) :
    ∃ s', ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC r (pc + 1) } s' :=
  neg_meta_idle_step inv r pc hpc hlt (.fence m) hst
    (Or.inl (by simp)) (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
    (Fire.fence _ _) (fun _ _ => rfl) rfl rfl rfl inv.memSig
    (by rw [counter_val_append]; simp only [Event.bump?, inv.cntPe]; exact (neg_peBarCnt_upd_meta ns r pc hpc hneBar.1 ns.sig).symm)
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?, inv.cntGr r']; exact (neg_gridBarCnt_upd_meta ns r r' pc hpc hneBar.2.1 hneBar.2.2 ns.sig).symm)
    (fun r' => by rw [counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r'])

/-- Specialized 1-liner: `metaCta r` executes a `.wait c cmp n m` step (`pc ∉ {6, 9, 31}`). -/
private theorem neg_meta_wait {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (pc : Nat) (hpc : ns.mPC r = pc) (hlt : pc < 37)
    (hneBar : pc ≠ 6 ∧ pc ≠ 9 ∧ pc ≠ 31)
    (c : Counter) (cmp : Cmp) (n : Nat) (m : Mode)
    (hst : exactMetaStep flags exactNegParams r 0 ⟨pc, by omega⟩ = mkStep (metaCta r) (.wait c cmp n m))
    (hacc : (Event.wait c cmp n m).AccessibleBy isExactSymm (metaCta r))
    (hfree : ∀ k q mo, (k, q, mo) ∈ (Event.wait c cmp n m).accesses → ¬ InFlight s.trace q)
    (actual : Nat)
    (hread : ({ mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending } : Machine).count?
      (sourceExactLaunch 1 flags reach exactNegParams w).initialCount c = some actual)
    (hholds : cmp.holds actual n) :
    ∃ s', ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC r (pc + 1) } s' :=
  neg_meta_idle_step inv r pc hpc hlt (.wait c cmp n m) hst
    (Or.inl (by simp)) hacc hfree
    (Fire.wait (metaCta r) c cmp n m actual hread hholds)
    (fun _ _ => rfl) rfl rfl rfl inv.memSig
    (by rw [counter_val_append]; simp only [Event.bump?, inv.cntPe]; exact (neg_peBarCnt_upd_meta ns r pc hpc hneBar.1 ns.sig).symm)
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?, inv.cntGr r']; exact (neg_gridBarCnt_upd_meta ns r r' pc hpc hneBar.2.1 hneBar.2.2 ns.sig).symm)
    (fun r' => by rw [counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r'])

/-- Specialized 1-liner: `metaCta r` executes a `.set` signal-word bump on `exactSigCellOf rTgt idxTgt`. -/
private theorem neg_meta_set_sig {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (pc : Nat) (hpc : ns.mPC r = pc) (hlt : pc < 37)
    (hneBar : pc ≠ 6 ∧ pc ≠ 9 ∧ pc ≠ 31)
    (rTgt : Fin 4) (idxTgt : Fin 5) (val : Nat)
    (hst : exactMetaStep flags exactNegParams r 0 ⟨pc, by omega⟩ =
      mkStep (metaCta r) (.bump ⟨.word (exactSigCellOf rTgt idxTgt), .set, val, .shmem .release⟩)) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        mPC := Function.update ns.mPC r (pc + 1)
        sig := fun r' idx => if r' = rTgt ∧ idx = idxTgt then val else ns.sig r' idx } s' :=
  neg_meta_idle_step inv r pc hpc hlt _ hst
    (Or.inl (by simp))
    (by intro _ p _ hacc; simp [Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, exactSigCellOf_space, exactSigCellOf_region, isExactSymm])
    (by intro _ q _ hq; simp [Event.accesses, Bump.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
        exact negInv_not_inFlight_of_region inv (by rw [exactSigCellOf_region]; decide) (by rw [exactSigCellOf_region]; decide))
    (Fire.bump (metaCta r) ⟨.word (exactSigCellOf rTgt idxTgt), .set, val, .shmem .release⟩ 0 (by simp))
    (fun r' d => neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by rw [exactSigCellOf_region]; simp [inSplitsCell])))
    (neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by rw [exactSigCellOf_region]; simp [inputCell])))
    (neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by rw [exactSigCellOf_region]; simp [relayCell])))
    (neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by rw [exactSigCellOf_region]; simp [recvCell])))
    (fun r' idx => by
      dsimp only [sourceExactLaunch]
      by_cases hhit : r' = rTgt ∧ idx = idxTgt
      · rcases hhit with ⟨rfl, rfl⟩; rw [neg_bumpMem_word]; simp
      · rw [neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj heq; exact hhit ⟨rfl, rfl⟩)]
        rw [inv.memSig r' idx]; simp [hhit])
    (by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar]), inv.cntPe]
        exact (neg_peBarCnt_upd_meta ns r pc hpc hneBar.1 _).symm)
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv.cntGr r']
                  exact (neg_gridBarCnt_upd_meta ns r r' pc hpc hneBar.2.1 hneBar.2.2 _).symm)
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp), inv.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp), inv.cntFwdDeliv r'])

/-- Specialized 1-liner: `pushCta r` executes a `.fence m` step (`pc ∉ {1, 17}`). -/
private theorem neg_push_fence {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (pc : Nat) (hpc : ns.pPC r = pc) (hlt : pc < 18)
    (hneBar : pc ≠ 1 ∧ pc ≠ 17) {m : Mode}
    (hst : exactPushStep flags exactNegParams r 0 ⟨pc, by omega⟩ = mkStep (pushCta r) (.fence m)) :
    ∃ s', ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r (pc + 1) } s' :=
  neg_push_idle_step inv r pc hpc hlt (.fence m) hst
    (Or.inl (by simp)) (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
    (Fire.fence _ _) (fun _ _ => rfl) rfl rfl rfl inv.memSig
    (by rw [counter_val_append]; simp [Event.bump?, inv.cntPe])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?, inv.cntGr r']; exact (neg_gridBarCnt_upd_push ns r r' pc hpc hneBar.1 hneBar.2 ns.sig).symm)
    (fun r' => by rw [counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r'])

/-- Specialized 1-liner: `pushCta r` executes a `.wait c cmp n m` step (`pc ∉ {1, 17}`). -/
private theorem neg_push_wait {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (pc : Nat) (hpc : ns.pPC r = pc) (hlt : pc < 18)
    (hneBar : pc ≠ 1 ∧ pc ≠ 17)
    (c : Counter) (cmp : Cmp) (n : Nat) (m : Mode)
    (hst : exactPushStep flags exactNegParams r 0 ⟨pc, by omega⟩ = mkStep (pushCta r) (.wait c cmp n m))
    (hacc : (Event.wait c cmp n m).AccessibleBy isExactSymm (pushCta r))
    (hfree : ∀ k q mo, (k, q, mo) ∈ (Event.wait c cmp n m).accesses → ¬ InFlight s.trace q)
    (actual : Nat)
    (hread : ({ mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending } : Machine).count?
      (sourceExactLaunch 1 flags reach exactNegParams w).initialCount c = some actual)
    (hholds : cmp.holds actual n) :
    ∃ s', ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r (pc + 1) } s' :=
  neg_push_idle_step inv r pc hpc hlt (.wait c cmp n m) hst
    (Or.inl (by simp)) hacc hfree
    (Fire.wait (pushCta r) c cmp n m actual hread hholds)
    (fun _ _ => rfl) rfl rfl rfl inv.memSig
    (by rw [counter_val_append]; simp [Event.bump?, inv.cntPe])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?, inv.cntGr r']; exact (neg_gridBarCnt_upd_push ns r r' pc hpc hneBar.1 hneBar.2 ns.sig).symm)
    (fun r' => by rw [counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r'])

/-- Specialized 1-liner: `pushCta r` executes an `.add 1` bump on `exactSigCellOf rTgt idxTgt`. -/
private theorem neg_push_add_sig {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (pc : Nat) (hpc : ns.pPC r = pc) (hlt : pc < 18)
    (hneBar : pc ≠ 1 ∧ pc ≠ 17) (rTgt : Fin 4) (idxTgt : Fin 5)
    (hst : exactPushStep flags exactNegParams r 0 ⟨pc, by omega⟩ =
      mkStep (pushCta r) (.bump ⟨.word (exactSigCellOf rTgt idxTgt), .add, 1, .shmem .release⟩)) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        pPC := Function.update ns.pPC r (pc + 1)
        sig := fun r' idx => if r' = rTgt ∧ idx = idxTgt then ns.sig rTgt idxTgt + 1 else ns.sig r' idx } s' :=
  neg_push_idle_step inv r pc hpc hlt _ hst
    (Or.inl (by simp))
    (by intro _ p _ hacc; simp [Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, exactSigCellOf_space, exactSigCellOf_region, isExactSymm])
    (by intro _ q _ hq; simp [Event.accesses, Bump.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
        exact negInv_not_inFlight_of_region inv (by rw [exactSigCellOf_region]; decide) (by rw [exactSigCellOf_region]; decide))
    (Fire.bump (pushCta r) ⟨.word (exactSigCellOf rTgt idxTgt), .add, 1, .shmem .release⟩ (ns.sig rTgt idxTgt)
      (fun _ => by change (s.mem.cell (exactSigCellOf rTgt idxTgt)).readAs .nat = some _; rw [inv.memSig]; rfl))
    (fun r' d => neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by rw [exactSigCellOf_region]; simp [inSplitsCell])))
    (neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by rw [exactSigCellOf_region]; simp [inputCell])))
    (neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by rw [exactSigCellOf_region]; simp [relayCell])))
    (neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by rw [exactSigCellOf_region]; simp [recvCell])))
    (fun r' idx => by
      dsimp only [sourceExactLaunch]
      by_cases hhit : r' = rTgt ∧ idx = idxTgt
      · rcases hhit with ⟨rfl, rfl⟩; rw [neg_bumpMem_word]; simp
      · rw [neg_bumpMem_other w _ _ _ (fun _ hp heq => by cases hp; obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj heq; exact hhit ⟨rfl, rfl⟩)]
        rw [inv.memSig r' idx]; simp [hhit])
    (by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar]), inv.cntPe])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv.cntGr r']
                  exact (neg_gridBarCnt_upd_push ns r r' pc hpc hneBar.1 hneBar.2 _).symm)
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp), inv.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp), inv.cntFwdDeliv r'])

/-! ### Phase Steppers Using the Concise Wrappers -/

private theorem neg_meta_0_to_7 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (hpc : ns.mPC r = 0)
    (hd : ns.dataInit = false ∨ ns.dataDeliv = true) (hf : ns.fwdInit = false ∨ ns.fwdDeliv = true) :
    ∃ s', ExactNegInv flags reach w
      { ns with mPC := Function.update ns.mPC r 7, sig := fun r' idx => if r' = r then 0 else ns.sig r' idx } s' := by
  obtain ⟨_, inv1⟩ := neg_meta_set_sig inv r 0 hpc (by decide) (by omega) r 0 0 rfl
  obtain ⟨_, inv2⟩ := neg_meta_set_sig inv1 r 1 (by simp) (by decide) (by omega) r 1 0 rfl
  obtain ⟨_, inv3⟩ := neg_meta_set_sig inv2 r 2 (by simp) (by decide) (by omega) r 2 0 rfl
  obtain ⟨_, inv4⟩ := neg_meta_set_sig inv3 r 3 (by simp) (by decide) (by omega) r 3 0 rfl
  obtain ⟨s5, inv5⟩ := neg_meta_set_sig inv4 r 4 (by simp) (by decide) (by omega) r 4 0 rfl
  let ns5 : ExactNegState :=
    { ns with mPC := Function.update ns.mPC r 5, sig := fun r' idx => if r' = r then 0 else ns.sig r' idx }
  have inv5' : ExactNegInv flags reach w ns5 s5 :=
    exactNegInv_cast inv5
      (by funext r'; by_cases h : r' = r <;> simp [h, ns5]) rfl
      (by funext r' idx; by_cases h : r' = r <;> fin_cases idx <;> simp [h, ns5])
      rfl rfl rfl rfl rfl rfl
  obtain ⟨s6, inv6⟩ := neg_meta_wait inv5' r 5 (by simp [ns5]) (by decide) (by omega)
    (.delivered (metaCta r)) .ge 0 (.shmem .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
    (ns.fwdDelivCnt r) (neg_count?_nonword _ _ _ _ _ _ (by simp) (inv5'.cntFwdDeliv r)) (Nat.zero_le _)
  obtain ⟨s7, inv7⟩ := neg_meta_idle_step inv6 r 6 (by simp) (by decide)
    (.bump ⟨peBar, .add, 1, .shmem .release⟩) rfl (Or.inr ⟨hd, hf⟩)
    (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, peBar])
    (by simp [Event.accesses, Bump.accesses, peBar])
    (Fire.bump (metaCta r) ⟨peBar, .add, 1, .shmem .release⟩ _ (fun _ => neg_count?_nonword _ _ _ _ _ _ (by simp [peBar]) inv6.cntPe))
    (fun _ _ => neg_bumpMem_other w _ _ _ (by simp [peBar]))
    (neg_bumpMem_other w _ _ _ (by simp [peBar]))
    (neg_bumpMem_other w _ _ _ (by simp [peBar]))
    (neg_bumpMem_other w _ _ _ (by simp [peBar]))
    (fun r' idx => by dsimp only [sourceExactLaunch]; rw [neg_bumpMem_other w _ _ _ (by simp [peBar])]; exact inv6.memSig r' idx)
    (by rw [counter_val_append]; simp only [Event.bump?, ↓reduceIte, SignalOp.apply, inv6.cntPe]
        exact (neg_peBarCnt_inc_meta _ r (by simp) _).symm)
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar, gridBar]; omega), inv6.cntGr r']
                  exact (neg_gridBarCnt_upd_meta _ r r' 6 (by simp) (by omega) (by omega) _).symm)
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar]), inv6.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar]), inv6.cntFwdDeliv r'])
  exact ⟨s7, exactNegInv_cast inv7 (by funext r'; by_cases h : r' = r <;> simp [h, ns5]) rfl rfl rfl rfl rfl rfl rfl rfl⟩

private theorem neg_meta_7_to_10 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4)
    (hpc : ns.mPC r = 7) (hpe : 4 ≤ ns.peBarCnt)
    (hd : ns.dataInit = false ∨ ns.dataDeliv = true) (hf : ns.fwdInit = false ∨ ns.fwdDeliv = true) :
    ∃ s', ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC r 10 } s' := by
  obtain ⟨s8, inv8⟩ := neg_meta_wait inv r 7 hpc (by decide) (by omega)
    peBar .ge 4 (.shmem .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses, peBar]) (by simp [Event.accesses, peBar])
    ns.peBarCnt (neg_count?_nonword _ _ _ _ _ _ (by simp [peBar]) inv.cntPe) hpe
  -- Step 8: buildMetaC1Quiet
  have hprog8 := negInv_program_meta flags reach w r 8 (by decide)
  have hst8 : exactMetaStep flags exactNegParams r 0 ⟨8, by decide⟩ =
      ⟨buildMetaSeg r, ⟨metaCta r, .wait (.delivered (metaCta r)) .ge 0 (.shmem .acquire), .noValue⟩⟩ := rfl
  have hhr9 := exec_turn (a := metaCta r) (st := exactMetaStep flags exactNegParams r 0 ⟨8, by decide⟩)
    inv8.reachCfg (by simpa using inv8.pcM r) hprog8.1 (hprog8.2 s8.mem)
    (by rw [hst8]; rfl) (by rw [hst8]; exact agent_within_self _)
    (by rw [hst8]; intro q hq; dsimp only [buildMetaSeg, buildMetaReads, buildMetaWrites] at hq
        rcases hq with ⟨d, rfl⟩ | ⟨d, rfl | rfl⟩
        · exact ⟨by simp [AccessibleAt, Accessible, inSplitsCell, metaCta, Agent.rankOf], negInv_not_inFlight_of_region inv8 (by simp [inSplitsCell]) (by simp [inSplitsCell])⟩
        · exact ⟨by simp [AccessibleAt, Accessible, perNodeOffCell, metaCta, Agent.rankOf], negInv_not_inFlight_of_region inv8 (by simp [perNodeOffCell]) (by simp [perNodeOffCell])⟩
        · exact ⟨by simp [AccessibleAt, Accessible, inOffCell, metaCta, Agent.rankOf], negInv_not_inFlight_of_region inv8 (by simp [inOffCell]) (by simp [inOffCell])⟩)
    (by rw [hst8]; rfl) (by rw [hst8]; simp [Event.AccessibleBy, Event.accesses])
    (by rw [hst8]; simp [Event.accesses]) (negInv_not_pendingFence inv8 _ _ _ (Or.inl (by rw [hst8]; simp)))
    (by rw [hst8]
        exact Fire.wait (metaCta r) (.delivered (metaCta r)) .ge 0 (.shmem .acquire) (ns.fwdDelivCnt r)
          (neg_count?_nonword _ _ _ _ _ _ (by simp) (inv8.cntFwdDeliv r)) (Nat.zero_le _))
  have htr9 : ({ mem := buildMetaState r s8.mem
                 history := s8.history ++ [.segment (metaCta r) ((exactMetaStep flags exactNegParams r 0 ⟨8, by decide⟩).seg.reads s8.mem) ((exactMetaStep flags exactNegParams r 0 ⟨8, by decide⟩).seg.writes s8.mem)] ++ [.issued (metaCta r) (exactMetaStep flags exactNegParams r 0 ⟨8, by decide⟩).emit]
                 pending := s8.pending } : Machine).trace =
      s8.trace ++ [(metaCta r, .wait (.delivered (metaCta r)) .ge 0 (.shmem .acquire))] := by
    simp only [Machine.trace, List.filterMap_append, Occurrence.event?, List.filterMap_cons, List.filterMap_nil, List.append_nil, hst8]
  have inv9 : ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC r 9 } _ :=
    { reachCfg := hhr9
      mBnd := fun r' => by by_cases h : r' = r; subst h; simp only [Function.update_self]; omega; simp only [Function.update_of_ne h]; exact inv.mBnd r'
      pBnd := inv.pBnd
      pcM := fun r' => by
        dsimp only; by_cases h : r' = r
        · subst h; simp
        · rw [Function.update_of_ne (fun heq => h (metaCta_inj heq)), Function.update_of_ne h]
          simpa [Function.update_of_ne h] using inv8.pcM r'
      pcP := fun r' => by dsimp only; rw [Function.update_of_ne (fun heq => metaCta_ne_pushCta r r' heq.symm)]; exact inv8.pcP r'
      memInSplits := fun r' d => by dsimp only; rw [buildMetaState_cell]; simp [inSplitsCell]; exact inv8.memInSplits r' d
      memInput := by dsimp only; rw [buildMetaState_cell]; simp [inputCell]; exact inv8.memInput
      memRelay := by dsimp only; rw [buildMetaState_cell]; simp [relayCell]; exact inv8.memRelay
      memRecv := by dsimp only; rw [buildMetaState_cell]; simp [recvCell]; exact inv8.memRecv
      memSig := fun r' idx => by dsimp only; rw [buildMetaState_cell]; simp [exactSigCellOf_region]; exact inv8.memSig r' idx
      cntPe := by
        rw [htr9, counter_val_append]; simp only [Event.bump?, inv8.cntPe]
        have hu : Function.update (Function.update ns.mPC r 8) r 9 = Function.update ns.mPC r 9 := by funext x; by_cases h : x = r <;> simp [h]
        have h9 := neg_peBarCnt_upd_meta { ns with mPC := Function.update ns.mPC r 8 } r 8 (by simp) (by omega) ns.sig
        simpa [hu] using h9.symm
      cntGr := fun r' => by
        rw [htr9, counter_val_append]; simp only [Event.bump?, inv8.cntGr r']
        have hu : Function.update (Function.update ns.mPC r 8) r 9 = Function.update ns.mPC r 9 := by funext x; by_cases h : x = r <;> simp [h]
        have h9 := neg_gridBarCnt_upd_meta { ns with mPC := Function.update ns.mPC r 8 } r r' 8 (by simp) (by omega) (by omega) ns.sig
        simpa [hu] using h9.symm
      cntPushDeliv := fun r' => by rw [htr9, counter_val_append]; simp [Event.bump?, inv8.cntPushDeliv r']
      cntFwdDeliv := fun r' => by rw [htr9, counter_val_append]; simp [Event.bump?, inv8.cntFwdDeliv r']
      pendAll := inv8.pendAll, pendData := inv8.pendData, pendFwd := inv8.pendFwd
      noPendData := inv8.noPendData, noPendFwd := inv8.noPendFwd, pendUniq := inv8.pendUniq }
  -- Step 9: gr1Bump
  obtain ⟨s10, inv10⟩ := neg_meta_idle_step inv9 r 9 (by simp) (by decide)
    (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) rfl (Or.inr ⟨hd, hf⟩)
    (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, gridBar])
    (by simp [Event.accesses, Bump.accesses, gridBar])
    (Fire.bump (metaCta r) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ _ (fun _ => neg_count?_nonword _ _ _ _ _ _ (by simp [gridBar]) (inv9.cntGr r)))
    (fun _ _ => neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (fun r' idx => by dsimp only [sourceExactLaunch]; rw [neg_bumpMem_other w _ _ _ (by simp [gridBar])]; exact inv9.memSig r' idx)
    (by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar, gridBar]), inv9.cntPe]
        exact (neg_peBarCnt_upd_meta _ r 9 (by simp) (by omega) _).symm)
    (fun r' => by
      rw [counter_val_append]; simp only [Event.bump?]
      by_cases h : r' = r
      · subst h; simp only [↓reduceIte, SignalOp.apply, inv9.cntGr r', ExactNegState.gridBarCnt]; simp [Function.update_self]; omega
      · rw [if_neg (by intro heq; simp [gridBar] at heq; exact h (Fin.ext (by omega)).symm), inv9.cntGr r']
        simp [ExactNegState.gridBarCnt, Function.update_of_ne h])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv9.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv9.cntFwdDeliv r'])
  refine ⟨s10, ?_⟩
  have hupd : Function.update (Function.update ns.mPC r 9) r 10 = Function.update ns.mPC r 10 := by
    funext r'; by_cases h : r' = r <;> simp [h]
  simpa [hupd] using inv10

private theorem neg_push_0_to_2 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (hpc : ns.pPC r = 0)
    (hd : ns.dataInit = false ∨ ns.dataDeliv = true) (hf : ns.fwdInit = false ∨ ns.fwdDeliv = true) :
    ∃ s', ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r 2 } s' := by
  obtain ⟨s1, inv1⟩ := neg_push_wait inv r 0 hpc (by decide) (by omega)
    (.delivered (pushCta r)) .ge 0 (.shmem .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
    (ns.pushDeliv r) (neg_count?_nonword _ _ _ _ _ _ (by simp) (inv.cntPushDeliv r)) (Nat.zero_le _)
  obtain ⟨s2, inv2⟩ := neg_push_idle_step inv1 r 1 (by simp) (by decide)
    (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) rfl (Or.inr ⟨hd, hf⟩)
    (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, gridBar])
    (by simp [Event.accesses, Bump.accesses, gridBar])
    (Fire.bump (pushCta r) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ _ (fun _ => neg_count?_nonword _ _ _ _ _ _ (by simp [gridBar]) (inv1.cntGr r)))
    (fun _ _ => neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (fun r' idx => by dsimp only [sourceExactLaunch]; rw [neg_bumpMem_other w _ _ _ (by simp [gridBar])]; exact inv1.memSig r' idx)
    (by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar, gridBar]), inv1.cntPe])
    (fun r' => by
      rw [counter_val_append]; simp only [Event.bump?]
      by_cases h : r' = r
      · subst h; simp only [↓reduceIte, SignalOp.apply, inv1.cntGr r', ExactNegState.gridBarCnt]; simp [Function.update_self]; try omega
      · rw [if_neg (by intro heq; simp [gridBar] at heq; exact h (Fin.ext (by omega)).symm), inv1.cntGr r']
        simp [ExactNegState.gridBarCnt, Function.update_of_ne h])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv1.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv1.cntFwdDeliv r'])
  refine ⟨s2, ?_⟩
  have hupd : Function.update (Function.update ns.pPC r 1) r 2 = Function.update ns.pPC r 2 := by
    funext r'; by_cases h : r' = r <;> simp [h]
  simpa [hupd] using inv2

private theorem neg_meta_10_to_20 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4)
    (hpc : ns.mPC r = 10) (hgr : 2 ≤ ns.gridBarCnt r) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        mPC := Function.update ns.mPC r 20
        sig := fun d idx => if idx = 0 then ns.sig d 0 + 2 else ns.sig d idx } s' := by
  obtain ⟨_, inv11⟩ := neg_meta_wait inv r 10 hpc (by decide) (by omega)
    (gridBar r) .ge 2 (.atomic .gpu .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses, gridBar]) (by simp [Event.accesses, gridBar])
    (ns.gridBarCnt r) (neg_count?_nonword _ _ _ _ _ _ (by simp [gridBar]) (inv.cntGr r)) hgr
  obtain ⟨_, inv12⟩ := neg_meta_fence inv11 r 11 (by simp) (by decide) (by omega) rfl
  have hput : ∀ {ns0 : ExactNegState} {s0 : Config Nat} (inv0 : ExactNegInv flags reach w ns0 s0)
      (d : Fin 4) (k : Fin 2) (h12 : ns0.mPC r = 12 + 2 * d.val + k.val),
      ∃ s1, ExactNegInv flags reach w
        { ns0 with
          mPC := Function.update ns0.mPC r (ns0.mPC r + 1)
          sig := fun d' idx => if d' = d ∧ idx = 0 then ns0.sig d' 0 + 1 else ns0.sig d' idx } s1 := by
    intro ns0 s0 inv0 d k h12
    let tr : Transfer := if k = 0 then exactSplitPut 0 r d else exactOffsetPut 0 r d
    have hpcLt : ns0.mPC r < 20 := by have := d.isLt; have := k.isLt; omega
    have hst : exactMetaStep flags exactNegParams r 0 ⟨ns0.mPC r, by omega⟩ = mkStep (metaCta r) (.initiate tr) := by
      fin_cases d <;> fin_cases k <;> (simp only [h12] at *; rfl)
    have hprog := negInv_program_meta flags reach w r (ns0.mPC r) (by omega)
    let sInit : Config Nat :=
      { mem := s0.mem
        history := s0.history ++ [Occurrence.segment (metaCta r) ∅ ∅] ++ [.issued (metaCta r) ⟨metaCta r, .initiate tr, .noValue⟩]
        pending := ⟨metaCta r, tr, (s0.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩ :: s0.pending
        pc := Function.update s0.pc (metaCta r) (some (.ready (ns0.mPC r + 1))) }
    have htrLen : tr.src.length = tr.dst.length := by dsimp only [tr]; split_ifs <;> rfl
    have htrNbi : tr.nbi = true := by dsimp only [tr]; split_ifs <;> rfl
    have hrInit : Reachable (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit sInit := by
      have h := exec_turn (a := metaCta r) (st := mkStep (metaCta r) (.initiate tr))
        inv0.reachCfg (inv0.pcM r) (by rw [hprog.1, hst]) (by rw [hprog.2 s0.mem, hst])
        rfl (agent_within_self _) (by simp [mkStep, idleSeg]) rfl
        (by simp [mkStep, Event.AccessibleBy, Event.accesses, htrNbi]) (by simp [mkStep, Event.accesses, htrNbi])
        (negInv_not_pendingFence inv0 _ _ _ (Or.inl (by simp [mkStep])))
        (by simp only [mkStep]; exact Fire.initiate (metaCta r) tr htrLen)
      simpa [sInit, mkStep, idleSeg, htrNbi] using h
    let oNew : Outstanding := ⟨metaCta r, tr, (s0.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩
    let bNew : Bump := ⟨.word (metaSigPad d), .add, 1, .shmem .release⟩
    have hbEq : tr.completion = some bNew := by dsimp only [tr, bNew]; split_ifs <;> rfl
    have hcnt : sInit.count? (sourceExactLaunch 1 flags reach exactNegParams w).initialCount (.word (metaSigPad d)) = some (ns0.sig d 0) := by
      change (s0.mem.cell (exactSigCellOf d 0)).readAs .nat = some _; rw [inv0.memSig d 0]; rfl
    let sDel : Config Nat :=
      { sInit with
        mem := deliverMemory w sInit.toMachine oNew bNew (ns0.sig d 0)
        pending := [] ++ s0.pending
        history := sInit.history ++ [.delivered oNew.owner oNew.transfer oNew.start] }
    have hstepDel : step (sourceExactLaunch 1 flags reach exactNegParams w) sInit (.delivery oNew.start) sDel :=
      step.deliver (pre := []) (post := s0.pending) (o := oNew) (b := bNew) (old := ns0.sig d 0)
        rfl hbEq (fun _ => hcnt)
        (fun prior hpr => by
          intro ⟨hnbi, _⟩; rcases inv0.pendAll prior hpr with ⟨_, htr', _⟩ | ⟨_, htr', _⟩
          · rw [htr', exactNeg_dataPut_0_3] at hnbi; cases hnbi
          · rw [htr', exactNeg_fwdPut_0_3] at hnbi; cases hnbi)
        (fun q hq hmem => by
          simp only [bNew, Counter.word.injEq] at hq; subst hq
          dsimp only [oNew, tr] at hmem; split_ifs at hmem <;> simp [exactSplitPut, exactOffsetPut] at hmem
          · exact addr_reg_ne hmem (by simp [metaSigPad, exactRecvSplitsCell])
          · exact addr_reg_ne hmem (by simp [metaSigPad, exactRecvOffsetsCell]))
        (by intro _ q _ hacc; dsimp only [oNew, tr] at hacc
            split_ifs at hacc <;>
              (simp [exactSplitPut, exactOffsetPut, Event.accesses, Bump.accesses] at hacc;
               rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
                 simp [AccessibleAt, Accessible, sourceExactLaunch, inSplitsCell, perNodeOffCell, exactRecvSplitsCell, exactRecvOffsetsCell, metaSigPad, isExactSymm]))
        (fun _ q _ hacc other hoth hmem => by
          have hreg : q.region ≠ "transfer_buffer" ∧ q.region ≠ "fwd_buffer" := by
            dsimp only [oNew, tr] at hacc
            split_ifs at hacc <;>
              (simp [exactSplitPut, exactOffsetPut, Event.accesses, Bump.accesses] at hacc;
               rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
                 simp [inSplitsCell, perNodeOffCell, exactRecvSplitsCell, exactRecvOffsetsCell, metaSigPad])
          rcases inv0.pendAll other hoth with ⟨_, htr', _⟩ | ⟨_, htr', _⟩
          · rw [htr', exactNeg_dataPut_0_3] at hmem; simp at hmem; exact hreg.1 (by rw [hmem]; rfl)
          · rw [htr', exactNeg_fwdPut_0_3] at hmem; simp at hmem; exact hreg.2 (by rw [hmem]; rfl))
    have hnotDst : ∀ q : Addr, q.region ≠ "recv_splits_offsets" → q ∉ oNew.transfer.dst := fun q hne hmem => by
      dsimp only [oNew, tr] at hmem; split_ifs at hmem <;> simp [exactSplitPut, exactOffsetPut] at hmem
      · exact hne (by rw [hmem]; rfl)
      · exact hne (by rw [hmem]; rfl)
    have htrDel : sDel.trace = (s0.trace ++ [(metaCta r, .initiate tr)]) ++ [(metaCta r, .complete tr)] := by
      simp [sDel, sInit, oNew, Machine.trace, List.filterMap_append, Occurrence.event?]
    have hbumpTr : (Event.complete tr).bump? = some bNew := by
      dsimp only [tr, bNew]; split_ifs <;> simp [Event.bump?, exactSplitPut, exactOffsetPut]
    refine ⟨sDel, {
      reachCfg := reachable_step hrInit hstepDel
      mBnd := fun r' => by by_cases h : r' = r; subst h; simp only [Function.update_self]; omega; simp only [Function.update_of_ne h]; exact inv0.mBnd r'
      pBnd := inv0.pBnd
      pcM := fun r' => by
        dsimp only [sDel, sInit]; by_cases h : r' = r
        · subst h; simp
        · rw [Function.update_of_ne (fun heq => h (metaCta_inj heq)), Function.update_of_ne h]; exact inv0.pcM r'
      pcP := fun r' => by dsimp only [sDel, sInit]; rw [Function.update_of_ne (fun heq => metaCta_ne_pushCta r r' heq.symm)]; exact inv0.pcP r'
      memInSplits := fun r' d' => by rw [neg_deliverMemory_other w _ _ _ _ (hnotDst _ (by simp [inSplitsCell])) (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by simp [metaSigPad, inSplitsCell]))]; exact inv0.memInSplits r' d'
      memInput := by rw [neg_deliverMemory_other w _ _ _ _ (hnotDst _ (by simp [inputCell])) (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by simp [metaSigPad, inputCell]))]; exact inv0.memInput
      memRelay := by rw [neg_deliverMemory_other w _ _ _ _ (hnotDst _ (by simp [relayCell])) (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by simp [metaSigPad, relayCell]))]; exact inv0.memRelay
      memRecv := by rw [neg_deliverMemory_other w _ _ _ _ (hnotDst _ (by simp [recvCell])) (fun _ hp heq => by cases hp; exact addr_reg_ne heq (by simp [metaSigPad, recvCell]))]; exact inv0.memRecv
      memSig := fun d' idx => by
        by_cases hhit : d' = d ∧ idx = 0
        · rcases hhit with ⟨rfl, rfl⟩
          dsimp only [sDel]; unfold deliverMemory; dsimp only [bNew]
          simpa [exactSigCellOf_0] using neg_bumpMem_word w _ (metaSigPad d') .add 1 (.shmem .release) (ns0.sig d' 0)
        · rw [neg_deliverMemory_other w _ _ _ _ (hnotDst _ (by rw [exactSigCellOf_region]; decide))
            (fun _ hp heq => by cases hp; have hsc : exactSigCellOf d 0 = metaSigPad d := rfl; rw [← hsc] at heq; obtain ⟨rfl, rfl⟩ := exactSigCellOf_inj heq; exact hhit ⟨rfl, rfl⟩)]
          rw [inv0.memSig d' idx]; simp [hhit]
      cntPe := by
        rw [htrDel, counter_val_append, hbumpTr]; dsimp only
        rw [if_neg (by simp [bNew, peBar]), counter_val_append]; simp only [Event.bump?, inv0.cntPe]
        exact (neg_peBarCnt_upd_meta ns0 r (ns0.mPC r) rfl (by have := d.isLt; have := k.isLt; omega) _).symm
      cntGr := fun r' => by
        rw [htrDel, counter_val_append, hbumpTr]; dsimp only
        rw [if_neg (by simp [bNew, gridBar]), counter_val_append]; simp only [Event.bump?, inv0.cntGr r']
        exact (neg_gridBarCnt_upd_meta ns0 r r' (ns0.mPC r) rfl (by have := d.isLt; have := k.isLt; omega) (by have := d.isLt; have := k.isLt; omega) _).symm
      cntPushDeliv := fun r' => by rw [htrDel, counter_val_append, hbumpTr]; dsimp only; rw [if_neg (by simp [bNew]), counter_val_append]; simp [Event.bump?, inv0.cntPushDeliv r']
      cntFwdDeliv := fun r' => by rw [htrDel, counter_val_append, hbumpTr]; dsimp only; rw [if_neg (by simp [bNew]), counter_val_append]; simp [Event.bump?, inv0.cntFwdDeliv r']
      pendAll := inv0.pendAll, pendData := inv0.pendData, pendFwd := inv0.pendFwd
      noPendData := inv0.noPendData, noPendFwd := inv0.noPendFwd, pendUniq := inv0.pendUniq }⟩
  obtain ⟨_, inv13⟩ := hput inv12 0 0 (by simp)
  obtain ⟨_, inv14⟩ := hput inv13 0 1 (by simp)
  obtain ⟨_, inv15⟩ := hput inv14 1 0 (by simp)
  obtain ⟨_, inv16⟩ := hput inv15 1 1 (by simp)
  obtain ⟨_, inv17⟩ := hput inv16 2 0 (by simp)
  obtain ⟨_, inv18⟩ := hput inv17 2 1 (by simp)
  obtain ⟨_, inv19⟩ := hput inv18 3 0 (by simp)
  obtain ⟨s20, inv20⟩ := hput inv19 3 1 (by simp)
  exact ⟨s20, exactNegInv_cast inv20
    (by funext r'; by_cases h : r' = r <;> simp [h]) rfl
    (by funext d' idx; fin_cases d' <;> fin_cases idx <;> simp) rfl rfl rfl rfl rfl rfl⟩

private theorem neg_meta_20_to_21 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (hpc : ns.mPC r = 20) (hsig : ns.sig r 0 = 8) :
    ∃ s', ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC r 21 } s' :=
  neg_meta_wait inv r 20 hpc (by decide) (by omega)
    (.word (metaSigPad r)) .eq 8 (.shmem .acquire) rfl
    (by intro _ p _ hacc; simp [Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigPad, isExactSymm])
    (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigPad]) (by simp [metaSigPad]))
    8 (by change (s.mem.cell (exactSigCellOf r 0)).readAs .nat = some 8; rw [inv.memSig r 0, hsig]; rfl) rfl

/-- **Shared Prefix A (works for ALL `flags : SourceExactFlags`):**
Every rank completes C8 zeroing, opening PE barrier, `buildMeta`, `gr1`, all 32 `metaPut` deliveries
(`metaSigPad r = 8` for all `r : Fin 4`), and `c3MetaWait` (`mPC r = 21`, `pPC r = 2`). -/
private theorem neg_prefix_A (flags : SourceExactFlags) (reach : ShmemReach) (w : CellWrites) :
    ∃ s, ExactNegInv flags reach w
      { mPC := fun _ => 21, pPC := fun _ => 2
        sig := fun _ idx => if idx = 0 then 8 else 0
        dataInit := false, dataDeliv := false, fwdInit := false, fwdDeliv := false
        pushDeliv := fun _ => 0, fwdDelivCnt := fun _ => 0 } s := by
  have inv0 := exactNegInv_init flags reach w
  obtain ⟨_, inv1⟩ := neg_meta_0_to_7 inv0 0 rfl (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv2⟩ := neg_meta_0_to_7 inv1 1 (by simp [ExactNegState.init]) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv3⟩ := neg_meta_0_to_7 inv2 2 (by simp [ExactNegState.init]) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv4⟩ := neg_meta_0_to_7 inv3 3 (by simp [ExactNegState.init]) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv5⟩ := neg_meta_7_to_10 inv4 0 (by simp) (by unfold ExactNegState.peBarCnt; simp) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv6⟩ := neg_meta_7_to_10 inv5 1 (by simp) (by unfold ExactNegState.peBarCnt; simp) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv7⟩ := neg_meta_7_to_10 inv6 2 (by simp) (by unfold ExactNegState.peBarCnt; simp) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv8⟩ := neg_meta_7_to_10 inv7 3 (by simp) (by unfold ExactNegState.peBarCnt; simp) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv9⟩ := neg_push_0_to_2 inv8 0 (by simp [ExactNegState.init]) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv10⟩ := neg_push_0_to_2 inv9 1 (by simp [ExactNegState.init]) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv11⟩ := neg_push_0_to_2 inv10 2 (by simp [ExactNegState.init]) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv12⟩ := neg_push_0_to_2 inv11 3 (by simp [ExactNegState.init]) (Or.inl rfl) (Or.inl rfl)
  obtain ⟨_, inv13⟩ := neg_meta_10_to_20 inv12 0 (by simp) (by unfold ExactNegState.gridBarCnt; simp)
  obtain ⟨_, inv14⟩ := neg_meta_10_to_20 inv13 1 (by simp) (by unfold ExactNegState.gridBarCnt; simp)
  obtain ⟨_, inv15⟩ := neg_meta_10_to_20 inv14 2 (by simp) (by unfold ExactNegState.gridBarCnt; simp)
  obtain ⟨_, inv16⟩ := neg_meta_10_to_20 inv15 3 (by simp) (by unfold ExactNegState.gridBarCnt; simp)
  obtain ⟨_, inv17⟩ := neg_meta_20_to_21 inv16 0 (by simp) (by simp)
  obtain ⟨_, inv18⟩ := neg_meta_20_to_21 inv17 1 (by simp) (by simp)
  obtain ⟨_, inv19⟩ := neg_meta_20_to_21 inv18 2 (by simp) (by simp)
  obtain ⟨s20, inv20⟩ := neg_meta_20_to_21 inv19 3 (by simp) (by simp)
  exact ⟨s20, exactNegInv_cast inv20
    (by funext r; fin_cases r <;> simp)
    (by funext r; fin_cases r <;> simp)
    (by funext r idx; fin_cases r <;> fin_cases idx <;> simp) rfl rfl rfl rfl rfl rfl⟩

private theorem neg_push_dataPut_empty {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (tn dLr : Fin 2)
    (hpc : ns.pPC r = if tn = 0 then 4 + dLr.val else 10 + dLr.val)
    (hne : ¬ (r = 0 ∧ rankOf tn dLr = 3)) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        pPC := Function.update ns.pPC r (ns.pPC r + 1)
        pushDeliv := Function.update ns.pushDeliv r (ns.pushDeliv r + 1) } s' := by
  have hlt : ns.pPC r < 18 := by rcases fin2_cases tn with rfl | rfl <;> (have := dLr.isLt; simp at hpc; omega)
  let tr : Transfer := dataPut 0 exactNegParams r (rankOf tn dLr)
  have htrE : tr = ⟨[], [], true, some ⟨.delivered (pushCta r), .add, 1, .shmem .release⟩⟩ := exactNeg_dataPut_empty hne
  let dTgt := rankOf tn dLr
  have hst : exactPushStep flags exactNegParams r 0 ⟨ns.pPC r, by omega⟩ =
      ⟨readMetaForPushSeg r dTgt, ⟨pushCta r, .initiate tr, .noValue⟩⟩ := by
    rcases fin2_cases tn with rfl | rfl <;> rcases fin2_cases dLr with rfl | rfl <;> (simp only [hpc] at *; rfl)
  have hprog := negInv_program_push flags reach w r (ns.pPC r) (by omega)
  let segR := readMetaForPushSeg r dTgt
  let sInit : Config Nat :=
    { mem := s.mem
      history := s.history ++ [Occurrence.segment (pushCta r) (segR.reads s.mem) (segR.writes s.mem)] ++ [.issued (pushCta r) ⟨pushCta r, .initiate tr, .noValue⟩]
      pending := ⟨pushCta r, tr, (s.history ++ [Occurrence.segment (pushCta r) (segR.reads s.mem) (segR.writes s.mem)]).length, none⟩ :: s.pending
      pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) }
  have hrInit : Reachable (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit sInit := by
    have h := exec_turn (a := pushCta r) (st := ⟨segR, ⟨pushCta r, .initiate tr, .noValue⟩⟩)
      inv.reachCfg (inv.pcP r) (by rw [hprog.1, hst]) (by rw [hprog.2 s.mem, hst])
      rfl (agent_within_self _) (negInv_readMetaForPush_ok inv r dTgt) rfl
      (by simp [Event.AccessibleBy, Event.accesses, htrE]) (by simp [Event.accesses, htrE])
      (negInv_not_pendingFence inv _ _ _ (Or.inl (by simp)))
      (Fire.initiate (pushCta r) tr (by rw [htrE]))
    simpa [sInit, segR, readMetaForPushSeg, readOnlySeg, htrE] using h
  let oNew : Outstanding := ⟨pushCta r, tr, (s.history ++ [Occurrence.segment (pushCta r) (segR.reads s.mem) (segR.writes s.mem)]).length, none⟩
  let bNew : Bump := ⟨.delivered (pushCta r), .add, 1, .shmem .release⟩
  let sDel : Config Nat :=
    { sInit with
      mem := deliverMemory w sInit.toMachine oNew bNew (ns.pushDeliv r)
      pending := [] ++ s.pending
      history := sInit.history ++ [.delivered oNew.owner oNew.transfer oNew.start] }
  have hstepDel : step (sourceExactLaunch 1 flags reach exactNegParams w) sInit (.delivery oNew.start) sDel :=
    step.deliver (pre := []) (post := s.pending) (o := oNew) (b := bNew) (old := ns.pushDeliv r)
      rfl (by simp [oNew, htrE, bNew])
      (fun _ => by
        change some (Counter.value _ sInit.trace (.delivered (pushCta r))) = some _
        have htrI : sInit.trace = s.trace ++ [(pushCta r, .initiate tr)] := by
          simp [sInit, Machine.trace, List.filterMap_append, Occurrence.event?]
        rw [htrI, counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r])
      (fun prior hpr => by
        intro ⟨hnbi, _⟩; rcases inv.pendAll prior hpr with ⟨_, htr', _⟩ | ⟨_, htr', _⟩
        · rw [htr', exactNeg_dataPut_0_3] at hnbi; cases hnbi
        · rw [htr', exactNeg_fwdPut_0_3] at hnbi; cases hnbi)
      (fun _ hq => by simp [bNew] at hq)
      (by simp [oNew, htrE, Event.AccessibleBy, Event.accesses, Bump.accesses])
      (by simp [oNew, htrE, Event.accesses, Bump.accesses])
  have hmemEq : ∀ q, sDel.mem.cell q = s.mem.cell q := fun q =>
    neg_deliverMemory_other w _ _ _ _ (by simp [oNew, htrE]) (by simp [bNew])
  have htrDel : sDel.trace = (s.trace ++ [(pushCta r, .initiate tr)]) ++ [(pushCta r, .complete tr)] := by
    simp [sDel, sInit, oNew, Machine.trace, List.filterMap_append, Occurrence.event?]
  have hbumpTr : (Event.complete tr).bump? = some bNew := by simp [htrE, Event.bump?, bNew]
  refine ⟨sDel, {
    reachCfg := reachable_step hrInit hstepDel
    mBnd := inv.mBnd
    pBnd := fun r' => by by_cases h : r' = r; subst h; simp only [Function.update_self]; omega; simp only [Function.update_of_ne h]; exact inv.pBnd r'
    pcM := fun r' => by dsimp only [sDel, sInit]; rw [Function.update_of_ne (metaCta_ne_pushCta r' r)]; exact inv.pcM r'
    pcP := fun r' => by
      dsimp only [sDel, sInit]; by_cases h : r' = r
      · subst h; simp
      · rw [Function.update_of_ne (fun heq => h (pushCta_inj heq)), Function.update_of_ne h]; exact inv.pcP r'
    memInSplits := fun r' d => by rw [hmemEq]; exact inv.memInSplits r' d
    memInput := by rw [hmemEq]; exact inv.memInput
    memRelay := by rw [hmemEq]; exact inv.memRelay
    memRecv := by rw [hmemEq]; exact inv.memRecv
    memSig := fun r' idx => by rw [hmemEq]; exact inv.memSig r' idx
    cntPe := by rw [htrDel, counter_val_append, hbumpTr]; dsimp only; rw [if_neg (by simp [bNew, peBar]), counter_val_append]; simp only [Event.bump?]; exact inv.cntPe
    cntGr := fun r' => by
      rw [htrDel, counter_val_append, hbumpTr]; dsimp only
      rw [if_neg (by simp [bNew, gridBar]), counter_val_append]; simp only [Event.bump?, inv.cntGr r']
      exact (neg_gridBarCnt_upd_push ns r r' (ns.pPC r) rfl (by rcases fin2_cases tn with rfl | rfl <;> (have := dLr.isLt; simp at hpc; omega)) (by rcases fin2_cases tn with rfl | rfl <;> (have := dLr.isLt; simp at hpc; omega)) ns.sig).symm
    cntPushDeliv := fun r' => by
      rw [htrDel, counter_val_append, hbumpTr]; dsimp only; by_cases h : r' = r
      · subst h; simp only [bNew, ↓reduceIte, SignalOp.apply, counter_val_append, Event.bump?, inv.cntPushDeliv r', Function.update_self]
      · rw [if_neg (by simp [bNew]; intro heq; exact h (pushCta_inj heq).symm), counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r', Function.update_of_ne h]
    cntFwdDeliv := fun r' => by rw [htrDel, counter_val_append, hbumpTr]; dsimp only; rw [if_neg (by simp [bNew, (metaCta_ne_pushCta r' r).symm]), counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r']
    pendAll := inv.pendAll, pendData := inv.pendData, pendFwd := inv.pendFwd
    noPendData := inv.noPendData, noPendFwd := inv.noPendFwd, pendUniq := inv.pendUniq }⟩

private theorem neg_push0_to_12_data_inflight {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s)
    (hpc : ns.pPC 0 = 2) (hgr : 2 ≤ ns.gridBarCnt 0) (hpdel : ns.pushDeliv 0 = 0)
    (hdi : ns.dataInit = false) (hdd : ns.dataDeliv = false) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        pPC := Function.update ns.pPC 0 12
        sig := fun r idx => if r = 0 ∧ idx = 1 then ns.sig 0 1 + 1 else ns.sig r idx
        dataInit := true
        pushDeliv := Function.update ns.pushDeliv 0 3 } s' := by
  obtain ⟨_, inv3⟩ := neg_push_wait inv 0 2 hpc (by decide) (by omega)
    (gridBar 0) .ge 2 (.atomic .gpu .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses, gridBar]) (by simp [Event.accesses, gridBar])
    (ns.gridBarCnt 0) (neg_count?_nonword _ _ _ _ _ _ (by simp [gridBar]) (inv.cntGr 0)) hgr
  obtain ⟨_, inv4⟩ := neg_push_fence inv3 0 3 (by simp) (by decide) (by omega) rfl
  obtain ⟨_, inv5⟩ := neg_push_dataPut_empty inv4 0 0 0 (by simp) (by decide)
  obtain ⟨_, inv6⟩ := neg_push_dataPut_empty inv5 0 0 1 (by simp) (by decide)
  obtain ⟨s7, inv7⟩ := neg_push_fence inv6 0 6 (by simp) (by decide) (by omega) rfl
  obtain ⟨s8, inv8⟩ : ∃ s8, ExactNegInv flags reach w
      { ns with pPC := Function.update ns.pPC 0 8, pushDeliv := Function.update ns.pushDeliv 0 2 } s8 := by
    have inv7' : ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC 0 7, pushDeliv := Function.update ns.pushDeliv 0 2 } s7 :=
      exactNegInv_cast inv7 rfl
        (by funext r'; by_cases h : r' = 0 <;> simp [h]) rfl rfl rfl rfl rfl
        (by funext r'; by_cases h : r' = 0 <;> simp [h, hpdel]) rfl
    cases hqf : flags.withHop1Quiet
    · obtain ⟨s8, inv8⟩ := neg_push_fence inv7' 0 7 (by simp) (by decide) (by omega) (by simp [exactPushStep, exactPushStepKind, hqf]; rfl)
      refine ⟨s8, ?_⟩; have hu : Function.update (Function.update ns.pPC 0 7) 0 8 = Function.update ns.pPC 0 8 := by funext r'; by_cases h : r' = 0 <;> simp [h]
      simpa [hu] using inv8
    · obtain ⟨s8, inv8⟩ := neg_push_wait inv7' 0 7 (by simp) (by decide) (by omega)
        (.delivered (pushCta 0)) .ge 2 (.shmem .acquire) (by simp [exactPushStep, exactPushStepKind, hqf])
        (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
        2 (neg_count?_nonword _ _ _ _ _ _ (by simp) (by simpa using inv7'.cntPushDeliv 0)) (Nat.le_refl 2)
      refine ⟨s8, ?_⟩; have hu : Function.update (Function.update ns.pPC 0 7) 0 8 = Function.update ns.pPC 0 8 := by funext r'; by_cases h : r' = 0 <;> simp [h]
      simpa [hu] using inv8
  obtain ⟨_, inv9⟩ := neg_push_fence inv8 0 8 (by simp) (by decide) (by omega) rfl
  obtain ⟨_, inv10⟩ := neg_push_add_sig inv9 0 9 (by simp) (by decide) (by omega) 0 1
    (by simp [exactPushStep, exactPushStepKind, relayOf, nodeOf, localRankOf, rankOf, relaySigPad, exactSigCellOf])
  obtain ⟨s11, inv11⟩ := neg_push_dataPut_empty inv10 0 1 0 (by simp) (by decide)
  -- Step 11: NON-EMPTY dataPut 0 3 (initiated and kept IN FLIGHT!)
  have hst11 : exactPushStep flags exactNegParams 0 0 ⟨11, by decide⟩ =
      ⟨readMetaForPushSeg 0 3, ⟨pushCta 0, .initiate (dataPut 0 exactNegParams 0 3), .noValue⟩⟩ := rfl
  have hprog11 := negInv_program_push flags reach w 0 11 (by decide)
  let trD := dataPut 0 exactNegParams 0 3
  let segD := readMetaForPushSeg 0 3
  let s12 : Config Nat :=
    { mem := s11.mem
      history := s11.history ++ [Occurrence.segment (pushCta 0) (segD.reads s11.mem) (segD.writes s11.mem)] ++ [.issued (pushCta 0) ⟨pushCta 0, .initiate trD, .noValue⟩]
      pending := ⟨pushCta 0, trD, (s11.history ++ [Occurrence.segment (pushCta 0) (segD.reads s11.mem) (segD.writes s11.mem)]).length, none⟩ :: s11.pending
      pc := Function.update s11.pc (pushCta 0) (some (.ready 12)) }
  have hr12 : Reachable (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit s12 := by
    have h := exec_turn (a := pushCta 0) (st := ⟨segD, ⟨pushCta 0, .initiate trD, .noValue⟩⟩)
      inv11.reachCfg (by simpa using inv11.pcP 0) (by rw [hprog11.1, hst11]) (by rw [hprog11.2 s11.mem, hst11])
      rfl (agent_within_self _) (negInv_readMetaForPush_ok inv11 0 3) rfl
      (by simp [Event.AccessibleBy, Event.accesses, trD, exactNeg_dataPut_0_3]) (by simp [Event.accesses, trD, exactNeg_dataPut_0_3])
      (negInv_not_pendingFence inv11 _ _ _ (Or.inl (by simp)))
      (Fire.initiate (pushCta 0) trD (by simp [trD, exactNeg_dataPut_0_3]))
    simpa [s12, segD, readMetaForPushSeg, readOnlySeg, trD, exactNeg_dataPut_0_3] using h
  have htr12 : s12.trace = s11.trace ++ [(pushCta 0, .initiate trD)] := by
    simp [s12, Machine.trace, List.filterMap_append, Occurrence.event?]
  refine ⟨s12, {
    reachCfg := hr12
    mBnd := inv11.mBnd
    pBnd := fun r' => by by_cases h : r' = 0; subst h; simp only [Function.update_self]; omega; simp only [Function.update_of_ne h]; exact inv.pBnd r'
    pcM := fun r' => by dsimp only [s12]; rw [Function.update_of_ne (metaCta_ne_pushCta r' 0)]; exact inv11.pcM r'
    pcP := fun r' => by
      dsimp only [s12]; by_cases h : r' = 0
      · subst h; simp
      · rw [Function.update_of_ne (fun heq => h (pushCta_inj heq)), Function.update_of_ne h]
        simpa [Function.update_of_ne h] using inv11.pcP r'
    memInSplits := inv11.memInSplits, memInput := inv11.memInput
    memRelay := inv11.memRelay, memRecv := inv11.memRecv, memSig := inv11.memSig
    cntPe := by rw [htr12, counter_val_append]; simp only [Event.bump?]; exact inv11.cntPe
    cntGr := fun r' => by
      rw [htr12, counter_val_append]; simp only [Event.bump?, inv11.cntGr r']
      unfold ExactNegState.gridBarCnt; by_cases h : r' = 0
      · subst h; simp
      · simp [h]
    cntPushDeliv := fun r' => by
      rw [htr12, counter_val_append]; simp only [Event.bump?, inv11.cntPushDeliv r']
      by_cases hr : r' = 0
      · subst hr; simp
      · simp [Function.update_of_ne hr]
    cntFwdDeliv := fun r' => by rw [htr12, counter_val_append]; simp only [Event.bump?]; exact inv11.cntFwdDeliv r'
    pendAll := fun o ho => by rcases List.mem_cons.mp ho with rfl | hmem; exact Or.inl ⟨rfl, rfl, rfl⟩; exact inv11.pendAll o hmem
    pendData := fun _ _ => ⟨_, List.mem_cons_self, rfl, rfl, rfl⟩
    pendFwd := fun h1 h2 => by obtain ⟨o, ho, h⟩ := inv11.pendFwd h1 h2; exact ⟨o, List.mem_cons_of_mem _ ho, h⟩
    noPendData := fun h => by simp [hdd] at h
    noPendFwd := fun h o ho => by
      rcases List.mem_cons.mp ho with rfl | hmem
      · dsimp only [trD]; rw [exactNeg_dataPut_0_3, exactNeg_fwdPut_0_3]; decide
      · exact inv11.noPendFwd h o hmem
    pendUniq := fun pre o mid o' post heq => by
      dsimp only [s12] at heq
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
        rcases heq with ⟨rfl, htail⟩
        exact (inv11.noPendData (Or.inl hdi) o' (by rw [htail]; simp)).symm
      | cons x pre' =>
        simp only [List.cons_append, List.cons.injEq] at heq
        exact inv11.pendUniq pre' o mid o' post heq.2 }⟩

private theorem pendUniq_after_remove {xs pre post : List Outstanding} {o : Outstanding}
    (hout : xs = pre ++ o :: post)
    (huniq : ∀ p1 x m y p2, xs = p1 ++ x :: m ++ y :: p2 → x.transfer ≠ y.transfer) :
    ∀ p1 x m y p2, pre ++ post = p1 ++ x :: m ++ y :: p2 → x.transfer ≠ y.transfer := by
  have hsplit : ∀ (A B C D : List Outstanding) (x : Outstanding),
      A ++ B = C ++ x :: D →
      (∃ C', A = C ++ x :: C' ∧ D = C' ++ B) ∨ (∃ C', C = A ++ C' ∧ B = C' ++ x :: D) := by
    intro A; induction A with
    | nil => intro B C D x h; exact Or.inr ⟨C, by simp, by simpa using h⟩
    | cons a A' ih =>
      intro B C D x h; cases C with
      | nil =>
        simp only [List.cons_append, List.nil_append, List.cons.injEq] at h
        exact Or.inl ⟨A', by simp [h.1], h.2.symm⟩
      | cons c C' =>
        simp only [List.cons_append, List.cons.injEq] at h
        rcases h with ⟨rfl, h'⟩
        rcases ih B C' D x h' with ⟨C'', rfl, rfl⟩ | ⟨C'', rfl, rfl⟩
        · exact Or.inl ⟨C'', rfl, rfl⟩
        · exact Or.inr ⟨C'', rfl, rfl⟩
  intro p1 x m y p2 heq
  rcases hsplit pre post p1 (m ++ y :: p2) x (by simpa [List.append_assoc] using heq) with
    ⟨C', rfl, hD⟩ | ⟨C', rfl, rfl⟩
  · rcases hsplit C' post m p2 y hD.symm with ⟨M', rfl, rfl⟩ | ⟨M', rfl, rfl⟩
    · exact huniq p1 x m y (M' ++ o :: post) (by rw [hout]; simp [List.append_assoc])
    · exact huniq p1 x (C' ++ o :: M') y p2 (by rw [hout]; simp [List.append_assoc])
  · exact huniq (pre ++ o :: C') x m y p2 (by rw [hout]; simp [List.append_assoc])

private theorem mem_after_remove_ne {xs pre post : List Outstanding} {o o' : Outstanding}
    (hout : xs = pre ++ o :: post)
    (huniq : ∀ p1 x m y p2, xs = p1 ++ x :: m ++ y :: p2 → x.transfer ≠ y.transfer)
    (hmem : o' ∈ pre ++ post) : o'.transfer ≠ o.transfer := by
  rcases List.mem_append.mp hmem with h1 | h2
  · obtain ⟨a, b, rfl⟩ := List.append_of_mem h1
    exact huniq a o' b o post (by rw [hout, List.append_assoc])
  · obtain ⟨a, b, rfl⟩ := List.append_of_mem h2
    exact (huniq pre o a o' b (by rw [hout]; simp [List.append_assoc])).symm

private theorem neg_deliver_data03 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (hdi : ns.dataInit = true) (hdd : ns.dataDeliv = false) :
    ∃ s', ExactNegInv flags reach w
      { ns with dataDeliv := true, pushDeliv := Function.update ns.pushDeliv 0 (ns.pushDeliv 0 + 1) } s' ∧
      s'.history = s.history ++ [.delivered (pushCta 0) (dataPut 0 exactNegParams 0 3) (inv.pendData hdi hdd).choose.start] := by
  let o := (inv.pendData hdi hdd).choose
  obtain ⟨ho, hown, htr, hval⟩ := (inv.pendData hdi hdd).choose_spec
  obtain ⟨pre, post, hout⟩ := List.append_of_mem ho
  let b : Bump := ⟨.delivered (pushCta 0), .add, 1, .shmem .release⟩
  let s' : Config Nat :=
    { s with
      mem := deliverMemory w s.toMachine o b (ns.pushDeliv 0)
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] }
  have hstep : step (sourceExactLaunch 1 flags reach exactNegParams w) s (.delivery o.start) s' :=
    step.deliver (pre := pre) (post := post) (o := o) (b := b) (old := ns.pushDeliv 0)
      hout (by rw [htr, exactNeg_dataPut_0_3])
      (fun _ => by simp only [Machine.count?, b, inv.cntPushDeliv 0])
      (fun prior hpr => negInv_not_fencedBefore inv (by rw [hout]; rcases List.mem_append.mp hpr with h1 | h2; exact List.mem_append_left _ h1; exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)))
      (fun _ hq => by simp [b] at hq)
      (by rw [hown, htr, exactNeg_dataPut_0_3]; intro _ q _ hacc; simp [Event.accesses, Bump.accesses] at hacc
          rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> simp [AccessibleAt, Accessible, sourceExactLaunch, inputCell, relayCell, isExactSymm])
      (fun _ q _ hacc other hoth hmem => by
        have hne := mem_after_remove_ne hout inv.pendUniq hoth
        have ho' : other ∈ s.pending := by
          rw [hout]; rcases List.mem_append.mp hoth with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        rcases inv.pendAll other ho' with ⟨_, htr', _⟩ | ⟨_, htr', _⟩
        · exact absurd (htr'.trans htr.symm) hne
        · rw [htr, exactNeg_dataPut_0_3] at hacc; simp [Event.accesses, Bump.accesses] at hacc
          rw [htr', exactNeg_fwdPut_0_3] at hmem; simp at hmem; subst hmem
          rcases hacc with ⟨_, heq, _⟩ | ⟨_, heq, _⟩
          · exact addr_reg_ne heq (by simp [recvCell, relayCell])
          · exact addr_reg_ne heq (by simp [recvCell, inputCell]))
  have hdelRel : s'.mem.cell (relayCell 2 0) = exactBf16Cell 9 := by
    dsimp only [s']; unfold deliverMemory; rw [neg_bumpMem_other w _ b _ (by simp [b])]
    rw [htr, exactNeg_dataPut_0_3, hval]
    simp only [Option.getD_none, List.map_cons, List.map_nil, List.zip_cons_cons, List.zip_nil_right, List.foldl_cons, List.foldl_nil]
    rw [w.read_same, inv.memInput]
  have hdelOther : ∀ q : Addr, q ≠ relayCell 2 0 → s'.mem.cell q = s.mem.cell q := fun q hne =>
    neg_deliverMemory_other w _ _ _ _ (by rw [htr, exactNeg_dataPut_0_3]; simp [hne]) (by simp [b])
  have htr' : s'.trace = s.trace ++ [(pushCta 0, .complete (dataPut 0 exactNegParams 0 3))] := by
    dsimp only [s']; rw [hown, htr]; simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hbump : (Event.complete (dataPut 0 exactNegParams 0 3)).bump? = some b := by simp [exactNeg_dataPut_0_3, Event.bump?, b]
  refine ⟨s', {
    reachCfg := reachable_step inv.reachCfg hstep
    mBnd := inv.mBnd, pBnd := inv.pBnd, pcM := inv.pcM, pcP := inv.pcP
    memInSplits := fun r' d => by rw [hdelOther _ (fun h => addr_reg_ne h (by simp [inSplitsCell, relayCell]))]; exact inv.memInSplits r' d
    memInput := by rw [hdelOther _ (fun h => addr_reg_ne h (by simp [inputCell, relayCell]))]; exact inv.memInput
    memRelay := by simpa using hdelRel
    memRecv := by rw [hdelOther _ (fun h => addr_reg_ne h (by simp [recvCell, relayCell]))]; exact inv.memRecv
    memSig := fun r' idx => by rw [hdelOther _ (fun h => addr_reg_ne h (by rw [exactSigCellOf_region]; simp [relayCell]))]; exact inv.memSig r' idx
    cntPe := by rw [htr', counter_val_append, hbump]; dsimp only; rw [if_neg (by simp [b, peBar])]; exact inv.cntPe
    cntGr := fun r' => by rw [htr', counter_val_append, hbump]; dsimp only; rw [if_neg (by simp [b, gridBar])]; exact inv.cntGr r'
    cntPushDeliv := fun r' => by
      rw [htr', counter_val_append, hbump]; dsimp only; by_cases h : r' = 0
      · subst h; simp [b, SignalOp.apply, inv.cntPushDeliv 0]
      · rw [if_neg (by simp [b]; intro heq; exact h (pushCta_inj heq).symm)]; simp [h, inv.cntPushDeliv r']
    cntFwdDeliv := fun r' => by rw [htr', counter_val_append, hbump]; dsimp only; rw [if_neg (by simp [b, (metaCta_ne_pushCta r' 0).symm])]; exact inv.cntFwdDeliv r'
    pendAll := fun o' ho' => inv.pendAll o' (by rw [hout]; rcases List.mem_append.mp ho' with h1 | h2; exact List.mem_append_left _ h1; exact List.mem_append_right _ (List.mem_cons_of_mem _ h2))
    pendData := fun _ h => by cases h
    pendFwd := fun h1 h2 => by
      obtain ⟨of, hof, hofOwn, hofTr, hofVal⟩ := inv.pendFwd h1 h2
      have hne : of.transfer ≠ o.transfer := by rw [hofTr, htr, exactNeg_fwdPut_0_3, exactNeg_dataPut_0_3]; decide
      have hmem : of ∈ pre ++ post := by
        rw [hout] at hof; rcases List.mem_append.mp hof with h1 | h2
        · exact List.mem_append_left _ h1
        · rcases List.mem_cons.mp h2 with rfl | h3; exact absurd rfl hne; exact List.mem_append_right _ h3
      exact ⟨of, hmem, hofOwn, hofTr, hofVal⟩
    noPendData := fun _ o' ho' => by rw [← htr]; exact mem_after_remove_ne hout inv.pendUniq ho'
    noPendFwd := fun h o' ho' => inv.noPendFwd h o' (by rw [hout]; rcases List.mem_append.mp ho' with h1 | h2; exact List.mem_append_left _ h1; exact List.mem_append_right _ (List.mem_cons_of_mem _ h2))
    pendUniq := pendUniq_after_remove hout inv.pendUniq }, by dsimp only [s']; rw [hown, htr]⟩

private theorem neg_push0_12_to_16 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (hpc : ns.pPC 0 = 12)
    (hq : flags.withHop1Quiet = false ∨ 4 ≤ ns.pushDeliv 0) :
    ∃ s', ExactNegInv flags reach w
      { ns with pPC := Function.update ns.pPC 0 16, sig := fun r idx => if r = 2 ∧ idx = 1 then ns.sig 2 1 + 1 else ns.sig r idx } s' := by
  obtain ⟨_, inv13⟩ := neg_push_fence inv 0 12 hpc (by decide) (by omega) rfl
  obtain ⟨_, inv14⟩ : ∃ s14, ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC 0 14 } s14 := by
    cases hqf : flags.withHop1Quiet
    · obtain ⟨s14, i14⟩ := neg_push_fence inv13 0 13 (by simp) (by decide) (by omega) (by simp [exactPushStep, exactPushStepKind, hqf]; rfl)
      refine ⟨s14, ?_⟩; have hu : Function.update (Function.update ns.pPC 0 13) 0 14 = Function.update ns.pPC 0 14 := by funext r'; by_cases h : r' = 0 <;> simp [h]
      simpa [hu] using i14
    · have h4 : 4 ≤ ns.pushDeliv 0 := by rcases hq with h | h; rw [hqf] at h; cases h; exact h
      obtain ⟨s14, i14⟩ := neg_push_wait inv13 0 13 (by simp) (by decide) (by omega)
        (.delivered (pushCta 0)) .ge 4 (.shmem .acquire) (by simp [exactPushStep, exactPushStepKind, hqf])
        (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
        (ns.pushDeliv 0) (neg_count?_nonword _ _ _ _ _ _ (by simp) (inv13.cntPushDeliv 0)) h4
      refine ⟨s14, ?_⟩; have hu : Function.update (Function.update ns.pPC 0 13) 0 14 = Function.update ns.pPC 0 14 := by funext r'; by_cases h : r' = 0 <;> simp [h]
      simpa [hu] using i14
  obtain ⟨_, inv15⟩ := neg_push_fence inv14 0 14 (by simp) (by decide) (by omega) rfl
  obtain ⟨s16, inv16⟩ := neg_push_add_sig inv15 0 15 (by simp) (by decide) (by omega) 2 1
    (by simp [exactPushStep, exactPushStepKind, relayOf, nodeOf, localRankOf, rankOf, relaySigPad, exactSigCellOf])
  refine ⟨s16, ?_⟩
  have hu : Function.update (Function.update (Function.update ns.pPC 0 14) 0 15) 0 16 = Function.update ns.pPC 0 16 := by funext r'; by_cases h : r' = 0 <;> simp [h]
  simpa [hu] using inv16

private theorem neg_push_nonzero_2_to_16 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (hr0 : r ≠ 0)
    (hpc : ns.pPC r = 2) (hgr : 2 ≤ ns.gridBarCnt r) (hpdel : ns.pushDeliv r = 0) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        pPC := Function.update ns.pPC r 16
        sig := fun r' idx =>
          (if r' = relayOf r 1 ∧ idx = ⟨1 + (nodeOf r).val, by have := (nodeOf r).isLt; omega⟩ then 1 else 0) +
          (if r' = relayOf r 0 ∧ idx = ⟨1 + (nodeOf r).val, by have := (nodeOf r).isLt; omega⟩ then 1 else 0) +
          ns.sig r' idx
        pushDeliv := Function.update ns.pushDeliv r 4 } s' := by
  obtain ⟨_, inv3⟩ := neg_push_wait inv r 2 hpc (by decide) (by omega)
    (gridBar r) .ge 2 (.atomic .gpu .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses, gridBar]) (by simp [Event.accesses, gridBar])
    (ns.gridBarCnt r) (neg_count?_nonword _ _ _ _ _ _ (by simp [gridBar]) (inv.cntGr r)) hgr
  obtain ⟨_, inv4⟩ := neg_push_fence inv3 r 3 (by simp) (by decide) (by omega) rfl
  let sigIdx : Fin 5 := ⟨1 + (nodeOf r).val, by have := (nodeOf r).isLt; omega⟩
  have hcell : ∀ tn : Fin 2, relaySigPad (relayOf r tn) (nodeOf r) = exactSigCellOf (relayOf r tn) sigIdx :=
    fun tn => (exactSigCellOf_relay (relayOf r tn) (nodeOf r)).symm
  -- Node 0 (steps 4..9)
  obtain ⟨_, inv5⟩ := neg_push_dataPut_empty inv4 r 0 0 (by simp) (fun h => hr0 h.1)
  obtain ⟨_, inv6⟩ := neg_push_dataPut_empty inv5 r 0 1 (by simp) (fun h => hr0 h.1)
  obtain ⟨s7, inv7⟩ := neg_push_fence inv6 r 6 (by simp) (by decide) (by omega) rfl
  obtain ⟨_, inv8⟩ : ∃ s8, ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r 8, pushDeliv := Function.update ns.pushDeliv r 2 } s8 := by
    have inv7' : ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r 7, pushDeliv := Function.update ns.pushDeliv r 2 } s7 :=
      exactNegInv_cast inv7 rfl
        (by funext r'; by_cases h : r' = r <;> simp [h]) rfl rfl rfl rfl rfl
        (by funext r'; by_cases h : r' = r <;> simp [h, hpdel]) rfl
    cases hqf : flags.withHop1Quiet
    · obtain ⟨s8, i8⟩ := neg_push_fence inv7' r 7 (by simp) (by decide) (by omega) (by simp [exactPushStep, exactPushStepKind, hqf]; rfl)
      refine ⟨s8, ?_⟩; have hu : Function.update (Function.update ns.pPC r 7) r 8 = Function.update ns.pPC r 8 := by funext r'; by_cases h : r' = r <;> simp [h]
      simpa [hu] using i8
    · obtain ⟨s8, i8⟩ := neg_push_wait inv7' r 7 (by simp) (by decide) (by omega)
        (.delivered (pushCta r)) .ge 2 (.shmem .acquire) (by simp [exactPushStep, exactPushStepKind, hqf])
        (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
        2 (neg_count?_nonword _ _ _ _ _ _ (by simp) (by simpa using inv7'.cntPushDeliv r)) (Nat.le_refl 2)
      refine ⟨s8, ?_⟩; have hu : Function.update (Function.update ns.pPC r 7) r 8 = Function.update ns.pPC r 8 := by funext r'; by_cases h : r' = r <;> simp [h]
      simpa [hu] using i8
  obtain ⟨_, inv9⟩ := neg_push_fence inv8 r 8 (by simp) (by decide) (by omega) rfl
  obtain ⟨_, inv10⟩ := neg_push_add_sig inv9 r 9 (by simp) (by decide) (by omega) (relayOf r 0) sigIdx (by rw [← hcell 0]; rfl)
  -- Node 1 (steps 10..15)
  obtain ⟨_, inv11⟩ := neg_push_dataPut_empty inv10 r 1 0 (by simp) (fun h => hr0 h.1)
  obtain ⟨_, inv12⟩ := neg_push_dataPut_empty inv11 r 1 1 (by simp) (fun h => hr0 h.1)
  obtain ⟨s13, inv13⟩ := neg_push_fence inv12 r 12 (by simp) (by decide) (by omega) rfl
  let sig10 := fun r' idx => if r' = relayOf r 0 ∧ idx = sigIdx then ns.sig (relayOf r 0) sigIdx + 1 else ns.sig r' idx
  obtain ⟨_, inv14⟩ : ∃ s14, ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r 14, sig := sig10, pushDeliv := Function.update ns.pushDeliv r 4 } s14 := by
    have inv13' : ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r 13, sig := sig10, pushDeliv := Function.update ns.pushDeliv r 4 } s13 :=
      exactNegInv_cast inv13 rfl
        (by funext r'; by_cases h : r' = r <;> simp [h]) rfl rfl rfl rfl rfl
        (by funext r'; by_cases h : r' = r <;> simp [h]) rfl
    cases hqf : flags.withHop1Quiet
    · obtain ⟨s14, i14⟩ := neg_push_fence inv13' r 13 (by simp) (by decide) (by omega) (by simp [exactPushStep, exactPushStepKind, hqf]; rfl)
      refine ⟨s14, ?_⟩; have hu : Function.update (Function.update ns.pPC r 13) r 14 = Function.update ns.pPC r 14 := by funext r'; by_cases h : r' = r <;> simp [h]
      simpa [hu] using i14
    · obtain ⟨s14, i14⟩ := neg_push_wait inv13' r 13 (by simp) (by decide) (by omega)
        (.delivered (pushCta r)) .ge 4 (.shmem .acquire) (by simp [exactPushStep, exactPushStepKind, hqf])
        (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
        4 (neg_count?_nonword _ _ _ _ _ _ (by simp) (by simpa using inv13'.cntPushDeliv r)) (Nat.le_refl 4)
      refine ⟨s14, ?_⟩; have hu : Function.update (Function.update ns.pPC r 13) r 14 = Function.update ns.pPC r 14 := by funext r'; by_cases h : r' = r <;> simp [h]
      simpa [hu] using i14
  obtain ⟨_, inv15⟩ := neg_push_fence inv14 r 14 (by simp) (by decide) (by omega) rfl
  obtain ⟨s16, inv16⟩ := neg_push_add_sig inv15 r 15 (by simp) (by decide) (by omega) (relayOf r 1) sigIdx (by rw [← hcell 1]; rfl)
  exact ⟨s16, exactNegInv_cast inv16 rfl
    (by funext r'; by_cases h : r' = r <;> simp [h])
    (by funext r' idx; dsimp only [sig10, sigIdx]
        have hneRel : relayOf r 1 ≠ relayOf r 0 := by intro h; have := congrArg nodeOf h; simp [relayOf, nodeOf_rankOf] at this
        by_cases h1 : r' = relayOf r 1 ∧ idx = ⟨1 + (nodeOf r).val, by have := (nodeOf r).isLt; omega⟩
        · rcases h1 with ⟨rfl, rfl⟩; simp [hneRel]; omega
        · by_cases h0 : r' = relayOf r 0 ∧ idx = ⟨1 + (nodeOf r).val, by have := (nodeOf r).isLt; omega⟩
          · rcases h0 with ⟨rfl, rfl⟩; simp [hneRel.symm]; omega
          · simp [h1, h0])
    rfl rfl rfl rfl rfl rfl⟩

private theorem neg_push_16_to_18 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (hpc : ns.pPC r = 16) (hpd : 4 ≤ ns.pushDeliv r)
    (hd : ns.dataInit = false ∨ ns.dataDeliv = true) (hf : ns.fwdInit = false ∨ ns.fwdDeliv = true) :
    ∃ s', ExactNegInv flags reach w { ns with pPC := Function.update ns.pPC r 18 } s' := by
  obtain ⟨_, inv17⟩ := neg_push_wait inv r 16 hpc (by decide) (by omega)
    (.delivered (pushCta r)) .ge 4 (.shmem .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
    (ns.pushDeliv r) (neg_count?_nonword _ _ _ _ _ _ (by simp) (inv.cntPushDeliv r)) hpd
  obtain ⟨s18, inv18⟩ := neg_push_idle_step inv17 r 17 (by simp) (by decide)
    (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) rfl (Or.inr ⟨hd, hf⟩)
    (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, gridBar])
    (by simp [Event.accesses, Bump.accesses, gridBar])
    (Fire.bump (pushCta r) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ _ (fun _ => neg_count?_nonword _ _ _ _ _ _ (by simp [gridBar]) (inv17.cntGr r)))
    (fun _ _ => neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (fun r' idx => by dsimp only [sourceExactLaunch]; rw [neg_bumpMem_other w _ _ _ (by simp [gridBar])]; exact inv17.memSig r' idx)
    (by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar, gridBar]), inv17.cntPe])
    (fun r' => by
      rw [counter_val_append]; simp only [Event.bump?]
      by_cases h : r' = r
      · subst h; simp only [↓reduceIte, SignalOp.apply, inv17.cntGr r', ExactNegState.gridBarCnt]; simp [Function.update_self]; try omega
      · rw [if_neg (by intro heq; simp [gridBar] at heq; exact h (Fin.ext (by omega)).symm), inv17.cntGr r']
        simp [ExactNegState.gridBarCnt, Function.update_of_ne h])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv17.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv17.cntFwdDeliv r'])
  refine ⟨s18, ?_⟩
  have hu : Function.update (Function.update ns.pPC r 17) r 18 = Function.update ns.pPC r 18 := by funext r'; by_cases h : r' = r <;> simp [h]
  simpa [hu] using inv18

private theorem neg_meta_21_to_23 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (hpc : ns.mPC r = 21)
    (hrel : flags.withC4RelayWait = false ∨ (1 ≤ ns.sig r 1 ∧ 1 ≤ ns.sig r 2)) :
    ∃ s', ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC r 23 } s' := by
  have hprog21 := negInv_program_meta flags reach w r 21 (by decide)
  have hseg21 : (exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).seg = exactComputeOutMetaSeg 0 r := rfl
  have hacc21 : ∀ q ∈ (exactComputeOutMetaSeg 0 r).reads s.mem ∪ (exactComputeOutMetaSeg 0 r).writes s.mem,
      AccessibleAt isExactSymm (metaCta r) q ∧ ¬ InFlight s.trace q := by
    intro q hq; dsimp only [exactComputeOutMetaSeg, exactComputeOutMetaReads, computeOutMetaWrites] at hq
    rcases hq with ⟨s', rfl | rfl⟩ | ⟨s', rfl | rfl⟩
    · exact ⟨by simp [AccessibleAt, Accessible, exactRecvSplitsCell, isExactSymm], negInv_not_inFlight_of_region inv (by simp [exactRecvSplitsCell]) (by simp [exactRecvSplitsCell])⟩
    · exact ⟨by simp [AccessibleAt, Accessible, exactRecvOffsetsCell, isExactSymm], negInv_not_inFlight_of_region inv (by simp [exactRecvOffsetsCell]) (by simp [exactRecvOffsetsCell])⟩
    · exact ⟨by simp [AccessibleAt, Accessible, outSplitsCell, metaCta, Agent.rankOf], negInv_not_inFlight_of_region inv (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
    · exact ⟨by simp [AccessibleAt, Accessible, outOffCell, metaCta, Agent.rankOf], negInv_not_inFlight_of_region inv (by simp [outOffCell]) (by simp [outOffCell])⟩
  have hmem21 : ∀ q : Addr, q.region ≠ "out_splits" → q.region ≠ "out_offsets" →
      (exactComputeOutMetaState 0 r s.mem).cell q = s.mem.cell q := fun q h1 h2 => by
    rw [exactComputeOutMetaState_cell]; simp [h1, h2]
  -- Step 21
  obtain ⟨s22, inv22⟩ : ∃ s22, ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC r 22 } s22 := by
    cases hc4 : flags.withC4RelayWait
    · have hev21 : (exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).emit = ⟨metaCta r, .fence .plain, .noValue⟩ := by
        simp [exactMetaStep, exactMetaStepKind, hc4]
      have hhr := exec_turn (a := metaCta r) (st := exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩)
        inv.reachCfg (by simpa [hpc] using inv.pcM r) hprog21.1 (hprog21.2 s.mem)
        (by rw [hseg21]; rfl) (by rw [hev21]; exact agent_within_self _)
        (by rw [hseg21]; exact hacc21) (by rw [hseg21]; rfl)
        (by rw [hev21]; simp [Event.AccessibleBy, Event.accesses])
        (by rw [hev21]; simp [Event.accesses]) (negInv_not_pendingFence inv _ _ _ (Or.inl (by rw [hev21]; simp)))
        (by rw [hev21]; exact Fire.fence _ _)
      have htr21 : ({ mem := exactComputeOutMetaState 0 r s.mem
                      history := s.history ++ [.segment (metaCta r) ((exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).seg.reads s.mem) ((exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).seg.writes s.mem)] ++ [.issued (metaCta r) (exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).emit]
                      pending := s.pending } : Machine).trace = s.trace ++ [(metaCta r, .fence .plain)] := by
        simp only [Machine.trace, List.filterMap_append, Occurrence.event?, List.filterMap_cons, List.filterMap_nil, List.append_nil, hev21]
      refine ⟨_, {
        reachCfg := hhr, mBnd := fun r' => by by_cases h : r' = r; subst h; simp only [Function.update_self]; omega; simp only [Function.update_of_ne h]; exact inv.mBnd r'
        pBnd := inv.pBnd
        pcM := fun r' => by dsimp only; by_cases h : r' = r; subst h; simp; rw [Function.update_of_ne (fun heq => h (metaCta_inj heq)), Function.update_of_ne h]; exact inv.pcM r'
        pcP := fun r' => by dsimp only; rw [Function.update_of_ne (fun heq => metaCta_ne_pushCta r r' heq.symm)]; exact inv.pcP r'
        memInSplits := fun r' d => by rw [hmem21 _ (by simp [inSplitsCell]) (by simp [inSplitsCell])]; exact inv.memInSplits r' d
        memInput := by rw [hmem21 _ (by simp [inputCell]) (by simp [inputCell])]; exact inv.memInput
        memRelay := by rw [hmem21 _ (by simp [relayCell]) (by simp [relayCell])]; exact inv.memRelay
        memRecv := by rw [hmem21 _ (by simp [recvCell]) (by simp [recvCell])]; exact inv.memRecv
        memSig := fun r' idx => by rw [hmem21 _ (by rw [exactSigCellOf_region]; decide) (by rw [exactSigCellOf_region]; decide)]; exact inv.memSig r' idx
        cntPe := by rw [htr21, counter_val_append]; simp only [Event.bump?, inv.cntPe]; exact (neg_peBarCnt_upd_meta ns r 21 hpc (by omega) ns.sig).symm
        cntGr := fun r' => by rw [htr21, counter_val_append]; simp only [Event.bump?, inv.cntGr r']; exact (neg_gridBarCnt_upd_meta ns r r' 21 hpc (by omega) (by omega) ns.sig).symm
        cntPushDeliv := fun r' => by rw [htr21, counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r']
        cntFwdDeliv := fun r' => by rw [htr21, counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r']
        pendAll := inv.pendAll, pendData := inv.pendData, pendFwd := inv.pendFwd, noPendData := inv.noPendData, noPendFwd := inv.noPendFwd, pendUniq := inv.pendUniq }⟩
    · have h1 : 1 ≤ ns.sig r 1 := by rcases hrel with h | h; rw [hc4] at h; cases h; exact h.1
      have hev21 : (exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).emit = ⟨metaCta r, .wait (.word (relaySigPad r 0)) .ge 1 (.shmem .acquire), .noValue⟩ := by
        simp [exactMetaStep, exactMetaStepKind, hc4]
      have hhr := exec_turn (a := metaCta r) (st := exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩)
        inv.reachCfg (by simpa [hpc] using inv.pcM r) hprog21.1 (hprog21.2 s.mem)
        (by rw [hseg21]; rfl) (by rw [hev21]; exact agent_within_self _)
        (by rw [hseg21]; exact hacc21) (by rw [hseg21]; rfl)
        (by rw [hev21]; intro _ p _ hacc; simp [Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, sourceExactLaunch, relaySigPad, isExactSymm])
        (by rw [hev21]; intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [relaySigPad]) (by simp [relaySigPad]))
        (negInv_not_pendingFence inv _ _ _ (Or.inl (by rw [hev21]; simp)))
        (by rw [hev21]
            exact Fire.wait (metaCta r) (.word (relaySigPad r 0)) .ge 1 (.shmem .acquire) (ns.sig r 1)
              (by change ((exactComputeOutMetaState 0 r s.mem).cell (exactSigCellOf r 1)).readAs .nat = some _
                  rw [hmem21 _ (by rw [exactSigCellOf_region]; decide) (by rw [exactSigCellOf_region]; decide), inv.memSig r 1]; rfl) h1)
      have htr21 : ({ mem := exactComputeOutMetaState 0 r s.mem
                      history := s.history ++ [.segment (metaCta r) ((exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).seg.reads s.mem) ((exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).seg.writes s.mem)] ++ [.issued (metaCta r) (exactMetaStep flags exactNegParams r 0 ⟨21, by decide⟩).emit]
                      pending := s.pending } : Machine).trace = s.trace ++ [(metaCta r, .wait (.word (relaySigPad r 0)) .ge 1 (.shmem .acquire))] := by
        simp only [Machine.trace, List.filterMap_append, Occurrence.event?, List.filterMap_cons, List.filterMap_nil, List.append_nil, hev21]
      refine ⟨_, {
        reachCfg := hhr, mBnd := fun r' => by by_cases h : r' = r; subst h; simp only [Function.update_self]; omega; simp only [Function.update_of_ne h]; exact inv.mBnd r'
        pBnd := inv.pBnd
        pcM := fun r' => by dsimp only; by_cases h : r' = r; subst h; simp; rw [Function.update_of_ne (fun heq => h (metaCta_inj heq)), Function.update_of_ne h]; exact inv.pcM r'
        pcP := fun r' => by dsimp only; rw [Function.update_of_ne (fun heq => metaCta_ne_pushCta r r' heq.symm)]; exact inv.pcP r'
        memInSplits := fun r' d => by rw [hmem21 _ (by simp [inSplitsCell]) (by simp [inSplitsCell])]; exact inv.memInSplits r' d
        memInput := by rw [hmem21 _ (by simp [inputCell]) (by simp [inputCell])]; exact inv.memInput
        memRelay := by rw [hmem21 _ (by simp [relayCell]) (by simp [relayCell])]; exact inv.memRelay
        memRecv := by rw [hmem21 _ (by simp [recvCell]) (by simp [recvCell])]; exact inv.memRecv
        memSig := fun r' idx => by rw [hmem21 _ (by rw [exactSigCellOf_region]; decide) (by rw [exactSigCellOf_region]; decide)]; exact inv.memSig r' idx
        cntPe := by rw [htr21, counter_val_append]; simp only [Event.bump?, inv.cntPe]; exact (neg_peBarCnt_upd_meta ns r 21 hpc (by omega) ns.sig).symm
        cntGr := fun r' => by rw [htr21, counter_val_append]; simp only [Event.bump?, inv.cntGr r']; exact (neg_gridBarCnt_upd_meta ns r r' 21 hpc (by omega) (by omega) ns.sig).symm
        cntPushDeliv := fun r' => by rw [htr21, counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r']
        cntFwdDeliv := fun r' => by rw [htr21, counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r']
        pendAll := inv.pendAll, pendData := inv.pendData, pendFwd := inv.pendFwd, noPendData := inv.noPendData, noPendFwd := inv.noPendFwd, pendUniq := inv.pendUniq }⟩
  -- Step 22
  cases hc4 : flags.withC4RelayWait
  · obtain ⟨s23, i23⟩ := neg_meta_fence inv22 r 22 (by simp) (by decide) (by omega) (by simp [exactMetaStep, exactMetaStepKind, hc4]; rfl)
    refine ⟨s23, ?_⟩; have hu : Function.update (Function.update ns.mPC r 22) r 23 = Function.update ns.mPC r 23 := by funext r'; by_cases h : r' = r <;> simp [h]
    simpa [hu] using i23
  · have h2 : 1 ≤ ns.sig r 2 := by rcases hrel with h | h; rw [hc4] at h; cases h; exact h.2
    obtain ⟨s23, i23⟩ := neg_meta_wait inv22 r 22 (by simp) (by decide) (by omega)
      (.word (relaySigPad r 1)) .ge 1 (.shmem .acquire) (by simp [exactMetaStep, exactMetaStepKind, hc4])
      (by intro _ p _ hacc; simp [Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, relaySigPad, isExactSymm])
      (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv22 (by simp [relaySigPad]) (by simp [relaySigPad]))
      (ns.sig r 2) (by change (s22.mem.cell (exactSigCellOf r 2)).readAs .nat = some _; rw [inv22.memSig r 2]; rfl) h2
    refine ⟨s23, ?_⟩; have hu : Function.update (Function.update ns.mPC r 22) r 23 = Function.update ns.mPC r 23 := by funext r'; by_cases h : r' = r <;> simp [h]
    simpa [hu] using i23

private theorem neg_meta_fwdPut_empty {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (r : Fin 4) (sn dLr : Fin 2)
    (hpc : ns.mPC r = 23 + 2 * sn.val + dLr.val)
    (hne : ¬ (rankOf sn (localRankOf r) = 0 ∧ rankOf (nodeOf r) dLr = 3)) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        mPC := Function.update ns.mPC r (ns.mPC r + 1)
        fwdDelivCnt := Function.update ns.fwdDelivCnt r (ns.fwdDelivCnt r + 1) } s' := by
  have hlt : ns.mPC r < 27 := by have := sn.isLt; have := dLr.isLt; omega
  let src := rankOf sn (localRankOf r)
  let dst := rankOf (nodeOf r) dLr
  have hrelEq : relayOf src (nodeOf dst) = r := by simp [src, dst, relayOf, localRankOf_rankOf, nodeOf_rankOf, rankOf_node_local]
  let tr : Transfer := fwdPut 0 exactNegParams src dst
  have htrE : tr = ⟨[], [], true, some ⟨.delivered (metaCta r), .add, 1, .shmem .release⟩⟩ := by
    dsimp only [tr]; rw [exactNeg_fwdPut_empty hne, hrelEq]
  have hst : exactMetaStep flags exactNegParams r 0 ⟨ns.mPC r, by omega⟩ = mkStep (metaCta r) (.initiate tr) := by
    rcases fin2_cases sn with rfl | rfl <;> rcases fin2_cases dLr with rfl | rfl <;> (simp only [hpc] at *; rfl)
  have hprog := negInv_program_meta flags reach w r (ns.mPC r) (by omega)
  let sInit : Config Nat :=
    { mem := s.mem
      history := s.history ++ [Occurrence.segment (metaCta r) ∅ ∅] ++ [.issued (metaCta r) ⟨metaCta r, .initiate tr, .noValue⟩]
      pending := ⟨metaCta r, tr, (s.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩ :: s.pending
      pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) }
  have hrInit : Reachable (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit sInit := by
    have h := exec_turn (a := metaCta r) (st := mkStep (metaCta r) (.initiate tr))
      inv.reachCfg (inv.pcM r) (by rw [hprog.1, hst]) (by rw [hprog.2 s.mem, hst])
      rfl (agent_within_self _) (by simp [mkStep, idleSeg]) rfl
      (by simp [mkStep, Event.AccessibleBy, Event.accesses, htrE]) (by simp [mkStep, Event.accesses, htrE])
      (negInv_not_pendingFence inv _ _ _ (Or.inl (by simp [mkStep])))
      (by simp only [mkStep]; exact Fire.initiate (metaCta r) tr (by rw [htrE]))
    simpa [sInit, mkStep, idleSeg, htrE] using h
  let oNew : Outstanding := ⟨metaCta r, tr, (s.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩
  let bNew : Bump := ⟨.delivered (metaCta r), .add, 1, .shmem .release⟩
  let sDel : Config Nat :=
    { sInit with
      mem := deliverMemory w sInit.toMachine oNew bNew (ns.fwdDelivCnt r)
      pending := [] ++ s.pending
      history := sInit.history ++ [.delivered oNew.owner oNew.transfer oNew.start] }
  have hstepDel : step (sourceExactLaunch 1 flags reach exactNegParams w) sInit (.delivery oNew.start) sDel :=
    step.deliver (pre := []) (post := s.pending) (o := oNew) (b := bNew) (old := ns.fwdDelivCnt r)
      rfl (by simp [oNew, htrE, bNew])
      (fun _ => by
        change some (Counter.value _ sInit.trace (.delivered (metaCta r))) = some _
        have htrI : sInit.trace = s.trace ++ [(metaCta r, .initiate tr)] := by
          simp [sInit, Machine.trace, List.filterMap_append, Occurrence.event?]
        rw [htrI, counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r])
      (fun prior hpr => by
        intro ⟨hnbi, _⟩; rcases inv.pendAll prior hpr with ⟨_, htr', _⟩ | ⟨_, htr', _⟩
        · rw [htr', exactNeg_dataPut_0_3] at hnbi; cases hnbi
        · rw [htr', exactNeg_fwdPut_0_3] at hnbi; cases hnbi)
      (fun _ hq => by simp [bNew] at hq)
      (by simp [oNew, htrE, Event.AccessibleBy, Event.accesses, Bump.accesses])
      (by simp [oNew, htrE, Event.accesses, Bump.accesses])
  have hmemEq : ∀ q, sDel.mem.cell q = s.mem.cell q := fun q =>
    neg_deliverMemory_other w _ _ _ _ (by simp [oNew, htrE]) (by simp [bNew])
  have htrDel : sDel.trace = (s.trace ++ [(metaCta r, .initiate tr)]) ++ [(metaCta r, .complete tr)] := by
    simp [sDel, sInit, oNew, Machine.trace, List.filterMap_append, Occurrence.event?]
  have hbumpTr : (Event.complete tr).bump? = some bNew := by simp [htrE, Event.bump?, bNew]
  refine ⟨sDel, {
    reachCfg := reachable_step hrInit hstepDel
    mBnd := fun r' => by by_cases h : r' = r; subst h; simp only [Function.update_self]; omega; simp only [Function.update_of_ne h]; exact inv.mBnd r'
    pBnd := inv.pBnd
    pcM := fun r' => by dsimp only [sDel, sInit]; by_cases h : r' = r; subst h; simp; rw [Function.update_of_ne (fun heq => h (metaCta_inj heq)), Function.update_of_ne h]; exact inv.pcM r'
    pcP := fun r' => by dsimp only [sDel, sInit]; rw [Function.update_of_ne (fun heq => metaCta_ne_pushCta r r' heq.symm)]; exact inv.pcP r'
    memInSplits := fun r' d => by rw [hmemEq]; exact inv.memInSplits r' d
    memInput := by rw [hmemEq]; exact inv.memInput
    memRelay := by rw [hmemEq]; exact inv.memRelay
    memRecv := by rw [hmemEq]; exact inv.memRecv
    memSig := fun r' idx => by rw [hmemEq]; exact inv.memSig r' idx
    cntPe := by
      rw [htrDel, counter_val_append, hbumpTr]; dsimp only
      rw [if_neg (by simp [bNew, peBar]), counter_val_append]; simp only [Event.bump?, inv.cntPe]
      exact (neg_peBarCnt_upd_meta ns r (ns.mPC r) rfl (by have := sn.isLt; have := dLr.isLt; omega) ns.sig).symm
    cntGr := fun r' => by
      rw [htrDel, counter_val_append, hbumpTr]; dsimp only
      rw [if_neg (by simp [bNew, gridBar]), counter_val_append]; simp only [Event.bump?, inv.cntGr r']
      exact (neg_gridBarCnt_upd_meta ns r r' (ns.mPC r) rfl (by have := sn.isLt; have := dLr.isLt; omega) (by have := sn.isLt; have := dLr.isLt; omega) ns.sig).symm
    cntPushDeliv := fun r' => by rw [htrDel, counter_val_append, hbumpTr]; dsimp only; rw [if_neg (by simp [bNew, metaCta_ne_pushCta r r']), counter_val_append]; simp [Event.bump?, inv.cntPushDeliv r']
    cntFwdDeliv := fun r' => by
      rw [htrDel, counter_val_append, hbumpTr]; dsimp only; by_cases h : r' = r
      · subst h; simp only [bNew, ↓reduceIte, SignalOp.apply, counter_val_append, Event.bump?, inv.cntFwdDeliv r', Function.update_self]
      · rw [if_neg (by simp [bNew]; intro heq; exact h (metaCta_inj heq).symm), counter_val_append]; simp [Event.bump?, inv.cntFwdDeliv r', Function.update_of_ne h]
    pendAll := inv.pendAll, pendData := inv.pendData, pendFwd := inv.pendFwd
    noPendData := inv.noPendData, noPendFwd := inv.noPendFwd, pendUniq := inv.pendUniq }⟩

private theorem neg_meta2_23_to_25_fwd03_inflight {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (hpc : ns.mPC 2 = 23)
    (hfi : ns.fwdInit = false) (hfd : ns.fwdDeliv = false) :
    ∃ s', ExactNegInv flags reach w
      { ns with mPC := Function.update ns.mPC 2 25, fwdInit := true, fwdDelivCnt := Function.update ns.fwdDelivCnt 2 (ns.fwdDelivCnt 2 + 1) } s' := by
  obtain ⟨s24, inv24⟩ := neg_meta_fwdPut_empty inv 2 0 0 (by simp [hpc]) (by decide)
  have hst24 : exactMetaStep flags exactNegParams 2 0 ⟨24, by decide⟩ = mkStep (metaCta 2) (.initiate (fwdPut 0 exactNegParams 0 3)) := by
    simp [exactMetaStep, exactMetaStepKind, rankOf, localRankOf, nodeOf]
  have hprog24 := negInv_program_meta flags reach w 2 24 (by decide)
  let trF := fwdPut 0 exactNegParams 0 3
  let s25 : Config Nat :=
    { mem := s24.mem
      history := s24.history ++ [Occurrence.segment (metaCta 2) ∅ ∅] ++ [.issued (metaCta 2) ⟨metaCta 2, .initiate trF, .noValue⟩]
      pending := ⟨metaCta 2, trF, (s24.history ++ [Occurrence.segment (metaCta 2) ∅ ∅]).length, none⟩ :: s24.pending
      pc := Function.update s24.pc (metaCta 2) (some (.ready 25)) }
  have hr25 : Reachable (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit s25 := by
    have h := exec_turn (a := metaCta 2) (st := mkStep (metaCta 2) (.initiate trF))
      inv24.reachCfg (by simpa [hpc] using inv24.pcM 2) (by rw [hprog24.1, hst24]) (by rw [hprog24.2 s24.mem, hst24])
      rfl (agent_within_self _) (by simp [mkStep, idleSeg]) rfl
      (by simp [mkStep, Event.AccessibleBy, Event.accesses, trF, exactNeg_fwdPut_0_3]) (by simp [mkStep, Event.accesses, trF, exactNeg_fwdPut_0_3])
      (negInv_not_pendingFence inv24 _ _ _ (Or.inl (by simp [mkStep])))
      (by simp only [mkStep]; exact Fire.initiate (metaCta 2) trF (by simp [trF, exactNeg_fwdPut_0_3]))
    simpa [s25, mkStep, idleSeg, trF, exactNeg_fwdPut_0_3] using h
  have htr25 : s25.trace = s24.trace ++ [(metaCta 2, .initiate trF)] := by
    simp [s25, Machine.trace, List.filterMap_append, Occurrence.event?]
  refine ⟨s25, {
    reachCfg := hr25
    mBnd := fun r' => by by_cases h : r' = 2; subst h; simp only [Function.update_self]; omega; simp only [Function.update_of_ne h]; exact inv.mBnd r'
    pBnd := inv.pBnd
    pcM := fun r' => by dsimp only [s25]; by_cases h : r' = 2; subst h; simp; rw [Function.update_of_ne (fun heq => h (metaCta_inj heq)), Function.update_of_ne h]; simpa [Function.update_of_ne h] using inv24.pcM r'
    pcP := fun r' => by dsimp only [s25]; rw [Function.update_of_ne (fun heq => metaCta_ne_pushCta 2 r' heq.symm)]; exact inv24.pcP r'
    memInSplits := inv24.memInSplits, memInput := inv24.memInput
    memRelay := inv24.memRelay, memRecv := inv24.memRecv, memSig := inv24.memSig
    cntPe := by
      rw [htr25, counter_val_append]; simp only [Event.bump?, inv24.cntPe]
      unfold ExactNegState.peBarCnt; simp [hpc]
    cntGr := fun r' => by
      rw [htr25, counter_val_append]; simp only [Event.bump?, inv24.cntGr r']
      unfold ExactNegState.gridBarCnt; by_cases h : r' = 2
      · subst h; simp [hpc]
      · simp [h]
    cntPushDeliv := fun r' => by rw [htr25, counter_val_append]; simp only [Event.bump?]; exact inv24.cntPushDeliv r'
    cntFwdDeliv := fun r' => by rw [htr25, counter_val_append]; simp only [Event.bump?]; exact inv24.cntFwdDeliv r'
    pendAll := fun o ho => by rcases List.mem_cons.mp ho with rfl | hmem; exact Or.inr ⟨rfl, rfl, rfl⟩; exact inv24.pendAll o hmem
    pendData := fun h1 h2 => by obtain ⟨o, ho, h⟩ := inv24.pendData h1 h2; exact ⟨o, List.mem_cons_of_mem _ ho, h⟩
    pendFwd := fun _ _ => ⟨_, List.mem_cons_self, rfl, rfl, rfl⟩
    noPendData := fun h o ho => by
      rcases List.mem_cons.mp ho with rfl | hmem
      · dsimp only [trF]; rw [exactNeg_dataPut_0_3, exactNeg_fwdPut_0_3]; decide
      · exact inv24.noPendData h o hmem
    noPendFwd := fun h => by simp [hfd] at h
    pendUniq := fun pre o mid o' post heq => by
      dsimp only [s25] at heq
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons_append, List.cons.injEq] at heq
        rcases heq with ⟨rfl, htail⟩
        exact (inv24.noPendFwd (Or.inl hfi) o' (by rw [htail]; simp)).symm
      | cons x pre' =>
        simp only [List.cons_append, List.cons.injEq] at heq
        exact inv24.pendUniq pre' o mid o' post heq.2 }⟩

private theorem neg_hop1_race_from_both_inflight {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s)
    (hdi : ns.dataInit = true) (hdd : ns.dataDeliv = false)
    (hfi : ns.fwdInit = true) (hfd : ns.fwdDeliv = false) :
    (∃ sched mid,
      Run (sourceExactLaunch 1 flags reach exactNegParams w)
        ((sourceExactLaunch 1 flags reach exactNegParams w).initial exactNegInit) sched mid ∧
      InFlight mid.trace (exactNegParams.relayDataCell 0 0 3 0) ∧
      mid.mem.cell (exactNegParams.relayDataCell 0 0 3 0) = exactBf16Cell 7 ∧
      exactNegInit.cell (exactNegParams.sendDataCell 0 3 0) = exactBf16Cell 9 ∧
      ∃ o ∈ mid.pending, o.transfer = fwdPut 0 exactNegParams 0 3) ∧
    (∃ sched final,
      Run (sourceExactLaunch 1 flags reach exactNegParams w)
        ((sourceExactLaunch 1 flags reach exactNegParams w).initial exactNegInit) sched final ∧
      DataRace (sourceExactLaunch 1 flags reach exactNegParams w) final.history) ∧
    ¬ DRF (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit ∧
    ¬ Safe (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit ∧
    ¬ ImplementsAll (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit
      (ExactPostcondition 1 exactNegParams exactNegInit) := by
  obtain ⟨schedMid, runMid⟩ := inv.reachCfg
  obtain ⟨oD, hoD, _, htrD, _⟩ := inv.pendData hdi hdd
  obtain ⟨oF0, hoF0, _, htrF0, _⟩ := inv.pendFwd hfi hfd
  have hInF : InFlight s.trace (exactNegParams.relayDataCell 0 0 3 0) :=
    (inFlight_iff_mem_pending runMid).mpr ⟨oD, hoD, by rw [htrD, exactNeg_dataPut_0_3, exactNeg_relay_0_3]; simp⟩
  have hStale : s.mem.cell (exactNegParams.relayDataCell 0 0 3 0) = exactBf16Cell 7 := by
    rw [exactNeg_relay_0_3, inv.memRelay, hdd]; rfl
  have hSrc : exactNegInit.cell (exactNegParams.sendDataCell 0 3 0) = exactBf16Cell 9 := by
    rw [exactNeg_send_0_3]; simp [exactNegInit, inputCell]
  obtain ⟨s1, inv1, hhist1⟩ := neg_deliver_data03 inv hdi hdd
  obtain ⟨oF, hoF, hownF, htrF, _⟩ := inv1.pendFwd hfi hfd
  obtain ⟨preF, postF, houtF⟩ := List.append_of_mem hoF
  let bF : Bump := ⟨.delivered (metaCta 2), .add, 1, .shmem .release⟩
  let s2 : Config Nat :=
    { s1 with
      mem := deliverMemory w s1.toMachine oF bF (ns.fwdDelivCnt 2)
      pending := preF ++ postF
      history := s1.history ++ [.delivered oF.owner oF.transfer oF.start] }
  have hstep2 : step (sourceExactLaunch 1 flags reach exactNegParams w) s1 (.delivery oF.start) s2 :=
    step.deliver (pre := preF) (post := postF) (o := oF) (b := bF) (old := ns.fwdDelivCnt 2)
      houtF (by rw [htrF, exactNeg_fwdPut_0_3])
      (fun _ => by simp only [Machine.count?, bF, inv1.cntFwdDeliv 2])
      (fun prior hpr => negInv_not_fencedBefore inv1 (by rw [houtF]; rcases List.mem_append.mp hpr with h1 | h2; exact List.mem_append_left _ h1; exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)))
      (fun _ hq => by simp [bF] at hq)
      (by rw [hownF, htrF, exactNeg_fwdPut_0_3]; intro _ q _ hacc; simp [Event.accesses, Bump.accesses] at hacc
          rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> simp [AccessibleAt, Accessible, sourceExactLaunch, relayCell, recvCell, isExactSymm])
      (fun _ q _ hacc other hoth _ => by
        have hne := mem_after_remove_ne houtF inv1.pendUniq hoth
        have ho' : other ∈ s1.pending := by
          rw [houtF]; rcases List.mem_append.mp hoth with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        rcases inv1.pendAll other ho' with ⟨_, htr', _⟩ | ⟨_, htr', _⟩
        · exact inv1.noPendData (Or.inr rfl) other ho' htr'
        · exact absurd (htr'.trans htrF.symm) hne)
  obtain ⟨schedFin, runFin⟩ := reachable_step inv1.reachCfg hstep2
  let i := s.history.length
  have hi : s2.history[i]? = some (.delivered (pushCta 0) (dataPut 0 exactNegParams 0 3) (inv.pendData hdi hdd).choose.start) := by
    simp only [s2, hhist1, List.append_assoc, List.cons_append, List.nil_append, i]
    rw [List.getElem?_append_right (Nat.le_refl _)]; simp
  have hj : s2.history[i + 1]? = some (.delivered (metaCta 2) (fwdPut 0 exactNegParams 0 3) oF.start) := by
    simp only [s2, hhist1, List.append_assoc, List.cons_append, List.nil_append, i, hownF, htrF]
    rw [List.getElem?_append_right (by omega)]; simp
  have hRace : DataRace (sourceExactLaunch 1 flags reach exactNegParams w) s2.history := by
    refine ⟨i, i + 1, _, _, relayCell 2 0, .store, .load, .plain, .plain, Nat.lt_succ_self i, hi, hj, ?_, ?_, Or.inl rfl, ?_, ?_⟩
    · simp [Occurrence.access, Event.accesses, exactNeg_dataPut_0_3]
    · simp [Occurrence.access, Event.accesses, exactNeg_fwdPut_0_3]
    · simp [Mode.AtomicFor]
    · exact not_hb_delivered_to_delivered hi hj
  have hNotDrf : ¬ DRF (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit := fun h => h schedFin s2 runFin hRace
  exact ⟨⟨schedMid, s, runMid, hInF, hStale, hSrc, ⟨oF0, hoF0, htrF0⟩⟩,
         ⟨schedFin, s2, runFin, hRace⟩, hNotDrf, fun h => hNotDrf h.2.1, fun h => hNotDrf h.1.2.1⟩

private theorem neg_meta2_25_to_30_no_c11 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (hpc : ns.mPC 2 = 25) (hq2 : flags.withHop2Quiet = false) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        mPC := Function.update ns.mPC 2 30
        sig := fun r' idx => if (r' = 2 ∨ r' = 3) ∧ idx = 3 then 1 else ns.sig r' idx
        fwdDelivCnt := Function.update ns.fwdDelivCnt 2 (ns.fwdDelivCnt 2 + 2) } s' := by
  obtain ⟨_, inv26⟩ := neg_meta_fwdPut_empty inv 2 1 0 (by simp [hpc]) (by decide)
  obtain ⟨_, inv27⟩ := neg_meta_fwdPut_empty inv26 2 1 1 (by simp [hpc]) (by decide)
  obtain ⟨_, inv28⟩ := neg_meta_fence inv27 2 27 (by simp [hpc]) (by decide) (by omega) (by simp [exactMetaStep, exactMetaStepKind, hq2]; rfl)
  obtain ⟨_, inv29⟩ := neg_meta_set_sig inv28 2 28 (by simp) (by decide) (by omega) 2 3 1
    (by simp [exactMetaStep, exactMetaStepKind, rankOf, nodeOf, localRankOf, fwdSigPad, exactSigCellOf])
  obtain ⟨s30, inv30⟩ := neg_meta_set_sig inv29 2 29 (by simp) (by decide) (by omega) 3 3 1
    (by simp [exactMetaStep, exactMetaStepKind, rankOf, nodeOf, localRankOf, fwdSigPad, exactSigCellOf])
  exact ⟨s30, exactNegInv_cast inv30
    (by funext r'; by_cases h : r' = 2 <;> simp [h]) rfl
    (by funext r' idx; fin_cases r' <;> fin_cases idx <;> simp)
    rfl rfl rfl rfl rfl
    (by funext r'; by_cases h : r' = 2 <;> simp [h]; try omega)⟩

private theorem neg_meta3_21_to_32 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (hpc : ns.mPC 3 = 21) (hfdel : ns.fwdDelivCnt 3 = 0)
    (hrel : flags.withC4RelayWait = false ∨ (1 ≤ ns.sig 3 1 ∧ 1 ≤ ns.sig 3 2))
    (hd : ns.dataInit = false ∨ ns.dataDeliv = true) (hf : ns.fwdInit = false ∨ ns.fwdDeliv = true) :
    ∃ s', ExactNegInv flags reach w
      { ns with
        mPC := Function.update ns.mPC 3 32
        sig := fun r' idx => if (r' = 2 ∨ r' = 3) ∧ idx = 4 then 1 else ns.sig r' idx
        fwdDelivCnt := Function.update ns.fwdDelivCnt 3 4 } s' := by
  obtain ⟨_, inv23⟩ := neg_meta_21_to_23 inv 3 hpc hrel
  obtain ⟨_, inv24⟩ := neg_meta_fwdPut_empty inv23 3 0 0 (by simp) (by decide)
  obtain ⟨_, inv25⟩ := neg_meta_fwdPut_empty inv24 3 0 1 (by simp) (by decide)
  obtain ⟨_, inv26⟩ := neg_meta_fwdPut_empty inv25 3 1 0 (by simp) (by decide)
  obtain ⟨s27, inv27⟩ := neg_meta_fwdPut_empty inv26 3 1 1 (by simp) (by decide)
  have inv27' : ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC 3 27, fwdDelivCnt := Function.update ns.fwdDelivCnt 3 4 } s27 :=
    exactNegInv_cast inv27
      (by funext r'; by_cases h : r' = 3 <;> simp [h]) rfl rfl rfl rfl rfl rfl rfl
      (by funext r'; by_cases h : r' = 3 <;> simp [h, hfdel])
  obtain ⟨_, inv28⟩ : ∃ s28, ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC 3 28, fwdDelivCnt := Function.update ns.fwdDelivCnt 3 4 } s28 := by
    cases hqf : flags.withHop2Quiet
    · obtain ⟨s28, i28⟩ := neg_meta_fence inv27' 3 27 (by simp) (by decide) (by omega) (by simp [exactMetaStep, exactMetaStepKind, hqf]; rfl)
      refine ⟨s28, ?_⟩; have hu : Function.update (Function.update ns.mPC 3 27) 3 28 = Function.update ns.mPC 3 28 := by funext r'; by_cases h : r' = 3 <;> simp [h]
      simpa [hu] using i28
    · obtain ⟨s28, i28⟩ := neg_meta_wait inv27' 3 27 (by simp) (by decide) (by omega)
        (.delivered (metaCta 3)) .ge 4 (.shmem .acquire) (by simp [exactMetaStep, exactMetaStepKind, hqf])
        (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
        4 (neg_count?_nonword _ _ _ _ _ _ (by simp) (by simpa using inv27'.cntFwdDeliv 3)) (Nat.le_refl 4)
      refine ⟨s28, ?_⟩; have hu : Function.update (Function.update ns.mPC 3 27) 3 28 = Function.update ns.mPC 3 28 := by funext r'; by_cases h : r' = 3 <;> simp [h]
      simpa [hu] using i28
  obtain ⟨_, inv29⟩ := neg_meta_set_sig inv28 3 28 (by simp) (by decide) (by omega) 2 4 1
    (by simp [exactMetaStep, exactMetaStepKind, rankOf, nodeOf, localRankOf, fwdSigPad, exactSigCellOf])
  obtain ⟨_, inv30⟩ := neg_meta_set_sig inv29 3 29 (by simp) (by decide) (by omega) 3 4 1
    (by simp [exactMetaStep, exactMetaStepKind, rankOf, nodeOf, localRankOf, fwdSigPad, exactSigCellOf])
  obtain ⟨_, inv31⟩ := neg_meta_wait inv30 3 30 (by simp) (by decide) (by omega)
    (.delivered (metaCta 3)) .ge 4 (.shmem .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses]) (by simp [Event.accesses])
    4 (neg_count?_nonword _ _ _ _ _ _ (by simp) (by simpa using inv30.cntFwdDeliv 3)) (Nat.le_refl 4)
  obtain ⟨s32, inv32⟩ := neg_meta_idle_step inv31 3 31 (by simp) (by decide)
    (.bump ⟨gridBar 3, .add, 1, .atomic .gpu .release⟩) rfl (Or.inr ⟨hd, hf⟩)
    (by simp [Event.AccessibleBy, Event.accesses, Bump.accesses, gridBar])
    (by simp [Event.accesses, Bump.accesses, gridBar])
    (Fire.bump (metaCta 3) ⟨gridBar 3, .add, 1, .atomic .gpu .release⟩ _ (fun _ => neg_count?_nonword _ _ _ _ _ _ (by simp [gridBar]) (inv31.cntGr 3)))
    (fun _ _ => neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (neg_bumpMem_other w _ _ _ (by simp [gridBar]))
    (fun r' idx => by dsimp only [sourceExactLaunch]; rw [neg_bumpMem_other w _ _ _ (by simp [gridBar])]; exact inv31.memSig r' idx)
    (by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [peBar, gridBar]), inv31.cntPe]
        exact (neg_peBarCnt_upd_meta _ 3 31 (by simp) (by omega) _).symm)
    (fun r' => by
      rw [counter_val_append]; simp only [Event.bump?]
      by_cases h : r' = 3
      · subst h; simp only [↓reduceIte, SignalOp.apply, inv31.cntGr 3, ExactNegState.gridBarCnt]; simp [Function.update_self]; try omega
      · rw [if_neg (by intro heq; simp [gridBar] at heq; exact h (Fin.ext (by omega)).symm), inv31.cntGr r']
        simp [ExactNegState.gridBarCnt, Function.update_of_ne h])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv31.cntPushDeliv r'])
    (fun r' => by rw [counter_val_append]; simp only [Event.bump?]; rw [if_neg (by simp [gridBar]), inv31.cntFwdDeliv r'])
  exact ⟨s32, exactNegInv_cast inv32
    (by funext r'; by_cases h : r' = 3 <;> simp [h]) rfl
    (by funext r' idx; fin_cases r' <;> fin_cases idx <;> simp) rfl rfl rfl rfl rfl rfl⟩

private theorem neg_meta3_32_to_37 {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s) (hpc : ns.mPC 3 = 32)
    (hgr : 4 ≤ ns.gridBarCnt 3) (hmeta : ns.sig 3 0 = 8)
    (hfwd : flags.withC12FwdWait = false ∨ (ns.sig 3 3 = 1 ∧ ns.sig 3 4 = 1)) :
    ∃ s', ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC 3 37 } s' := by
  obtain ⟨_, inv33⟩ := neg_meta_wait inv 3 32 hpc (by decide) (by omega)
    (gridBar 3) .ge 4 (.atomic .gpu .acquire) rfl
    (by simp [Event.AccessibleBy, Event.accesses, gridBar]) (by simp [Event.accesses, gridBar])
    (ns.gridBarCnt 3) (neg_count?_nonword _ _ _ _ _ _ (by simp [gridBar]) (inv.cntGr 3)) hgr
  obtain ⟨s34, inv34⟩ := neg_meta_fence inv33 3 33 (by simp) (by decide) (by omega) rfl
  obtain ⟨s36, inv36⟩ : ∃ s36, ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC 3 36 } s36 := by
    have inv34' : ExactNegInv flags reach w { ns with mPC := Function.update ns.mPC 3 34 } s34 :=
      exactNegInv_cast inv34 (by funext r'; by_cases h : r' = 3 <;> simp [h]) rfl rfl rfl rfl rfl rfl rfl rfl
    cases hc12 : flags.withC12FwdWait
    · obtain ⟨_, i35⟩ := neg_meta_fence inv34' 3 34 (by simp) (by decide) (by omega) (by simp [exactMetaStep, exactMetaStepKind, hc12]; rfl)
      obtain ⟨s36, i36⟩ := neg_meta_fence i35 3 35 (by simp) (by decide) (by omega) (by simp [exactMetaStep, exactMetaStepKind, hc12]; rfl)
      refine ⟨s36, ?_⟩; have hu : Function.update (Function.update (Function.update ns.mPC 3 34) 3 35) 3 36 = Function.update ns.mPC 3 36 := by funext r'; by_cases h : r' = 3 <;> simp [h]
      simpa [hu] using i36
    · have hsig3 : ns.sig 3 3 = 1 ∧ ns.sig 3 4 = 1 := by rcases hfwd with h | h; rw [hc12] at h; cases h; exact h
      obtain ⟨s35, i35⟩ := neg_meta_wait inv34' 3 34 (by simp) (by decide) (by omega)
        (.word (fwdSigPad 3 0)) .eq 1 (.shmem .acquire) (by simp [exactMetaStep, exactMetaStepKind, hc12])
        (by intro _ p _ hacc; simp [Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigPad, isExactSymm])
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv34' (by simp [fwdSigPad]) (by simp [fwdSigPad]))
        1 (by change (s34.mem.cell (exactSigCellOf 3 3)).readAs .nat = some 1; rw [inv34'.memSig 3 3, hsig3.1]; rfl) rfl
      obtain ⟨s36, i36⟩ := neg_meta_wait i35 3 35 (by simp) (by decide) (by omega)
        (.word (fwdSigPad 3 1)) .eq 1 (.shmem .acquire) (by simp [exactMetaStep, exactMetaStepKind, hc12])
        (by intro _ p _ hacc; simp [Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, fwdSigPad, isExactSymm])
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region i35 (by simp [fwdSigPad]) (by simp [fwdSigPad]))
        1 (by change (s35.mem.cell (exactSigCellOf 3 4)).readAs .nat = some 1; rw [i35.memSig 3 4, hsig3.2]; rfl) rfl
      refine ⟨s36, ?_⟩; have hu : Function.update (Function.update (Function.update ns.mPC 3 34) 3 35) 3 36 = Function.update ns.mPC 3 36 := by funext r'; by_cases h : r' = 3 <;> simp [h]
      simpa [hu] using i36
  obtain ⟨s37, inv37⟩ := neg_meta_wait inv36 3 36 (by simp) (by decide) (by omega)
    (.word (metaSigPad 3)) .eq 8 (.shmem .acquire) rfl
    (by intro _ p _ hacc; simp [Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, metaSigPad, isExactSymm])
    (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv36 (by simp [metaSigPad]) (by simp [metaSigPad]))
    8 (by change (s36.mem.cell (exactSigCellOf 3 0)).readAs .nat = some 8; rw [inv36.memSig 3 0, hmeta]; rfl) rfl
  refine ⟨s37, ?_⟩
  have hu : Function.update (Function.update ns.mPC 3 36) 3 37 = Function.update ns.mPC 3 37 := by funext r'; by_cases h : r' = 3 <;> simp [h]
  simpa [hu] using inv37

private theorem neg_hop2_fault_and_race {flags reach w ns s}
    (inv : ExactNegInv flags reach w ns s)
    (hdd : ns.dataDeliv = true) (hfi : ns.fwdInit = true) (hfd : ns.fwdDeliv = false)
    (hm3 : ns.mPC 3 = 37) :
    (∃ sched mid,
      Run (sourceExactLaunch 1 flags reach exactNegParams w)
        ((sourceExactLaunch 1 flags reach exactNegParams w).initial exactNegInit) sched mid ∧
      InFlight mid.trace (exactNegParams.recvDataCell 0 0 3 0) ∧
      mid.mem.cell (exactNegParams.recvDataCell 0 0 3 0) = exactBf16Cell 7 ∧
      exactNegInit.cell (exactNegParams.sendDataCell 0 3 0) = exactBf16Cell 9 ∧
      Fault (sourceExactLaunch 1 flags reach exactNegParams w) mid) ∧
    (∃ sched final,
      Run (sourceExactLaunch 1 flags reach exactNegParams w)
        ((sourceExactLaunch 1 flags reach exactNegParams w).initial exactNegInit) sched final ∧
      DataRace (sourceExactLaunch 1 flags reach exactNegParams w) final.history) ∧
    ¬ DRF (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit ∧
    ¬ Safe (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit ∧
    ¬ ImplementsAll (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit
      (ExactPostcondition 1 exactNegParams exactNegInit) := by
  obtain ⟨schedMid, runMid⟩ := inv.reachCfg
  obtain ⟨oF, hoF, hownF, htrF, _⟩ := inv.pendFwd hfi hfd
  have hInF : InFlight s.trace (exactNegParams.recvDataCell 0 0 3 0) :=
    (inFlight_iff_mem_pending runMid).mpr ⟨oF, hoF, by rw [htrF, exactNeg_fwdPut_0_3, exactNeg_recv_0_3]; simp⟩
  have hStale : s.mem.cell (exactNegParams.recvDataCell 0 0 3 0) = exactBf16Cell 7 := by
    rw [exactNeg_recv_0_3, inv.memRecv, hfd]; rfl
  have hSrc : exactNegInit.cell (exactNegParams.sendDataCell 0 3 0) = exactBf16Cell 9 := by
    rw [exactNeg_send_0_3]; simp [exactNegInit, inputCell]
  have hprog37 := negInv_program_meta flags reach w 3 37 (by decide)
  have hseg37 : (exactMetaStep flags exactNegParams 3 0 ⟨37, by decide⟩).seg = localCopySeg 0 exactNegParams 3 0 := rfl
  have hReadRecv : recvCell 3 0 ∈ (localCopySeg 0 exactNegParams 3 0).reads s.mem := by
    simp only [localCopySeg, localCopyReads, Set.mem_setOf_eq]
    exact ⟨0, Or.inr (Or.inr ⟨0, by decide, exactNeg_recv_0_3.symm⟩)⟩
  have hFault : Fault (sourceExactLaunch 1 flags reach exactNegParams w) s := by
    left; refine ⟨metaCta 3, .ready 37, by simpa [hm3] using inv.pcM 3, ?_, trivial⟩
    · rintro ⟨next, hst⟩
      cases hst with
      | segment atPC hcode _ hacc _ =>
        have hpcEq := (inv.pcM 3).symm.trans atPC; rw [hm3] at hpcEq; cases hpcEq
        rw [hprog37.1, hseg37] at hcode; subst hcode
        exact (hacc (recvCell 3 0) (Set.mem_union_left _ hReadRecv)).2 (by rwa [← exactNeg_recv_0_3])
      | fire atPC => have hpcEq := (inv.pcM 3).symm.trans atPC; rw [hm3] at hpcEq; cases hpcEq
  obtain ⟨preF, postF, houtF⟩ := List.append_of_mem hoF
  have hppNil : preF ++ postF = [] := by
    cases hpp : preF ++ postF with
    | nil => rfl
    | cons o' tl =>
      have ho' : o' ∈ s.pending := by
        rw [houtF]; rcases List.mem_append.mp (hpp ▸ List.mem_cons_self) with h1 | h2
        · exact List.mem_append_left _ h1
        · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
      rcases inv.pendAll o' ho' with ⟨_, htr', _⟩ | ⟨_, htr', _⟩
      · exact False.elim (inv.noPendData (Or.inr hdd) o' ho' htr')
      · exact False.elim (mem_after_remove_ne houtF inv.pendUniq (hpp ▸ List.mem_cons_self) (htr'.trans htrF.symm))
  let bF : Bump := ⟨.delivered (metaCta 2), .add, 1, .shmem .release⟩
  let s1 : Config Nat :=
    { s with
      mem := deliverMemory w s.toMachine oF bF (ns.fwdDelivCnt 2)
      pending := preF ++ postF
      history := s.history ++ [.delivered oF.owner oF.transfer oF.start] }
  have hstep1 : step (sourceExactLaunch 1 flags reach exactNegParams w) s (.delivery oF.start) s1 :=
    step.deliver (pre := preF) (post := postF) (o := oF) (b := bF) (old := ns.fwdDelivCnt 2)
      houtF (by rw [htrF, exactNeg_fwdPut_0_3])
      (fun _ => by simp only [Machine.count?, bF, inv.cntFwdDeliv 2])
      (fun prior hpr => negInv_not_fencedBefore inv (by rw [houtF]; rcases List.mem_append.mp hpr with h1 | h2; exact List.mem_append_left _ h1; exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)))
      (fun _ hq => by simp [bF] at hq)
      (by rw [hownF, htrF, exactNeg_fwdPut_0_3]; intro _ q _ hacc; simp [Event.accesses, Bump.accesses] at hacc
          rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> simp [AccessibleAt, Accessible, sourceExactLaunch, relayCell, recvCell, isExactSymm])
      (fun _ _ _ _ other hoth => by rw [hppNil] at hoth; cases hoth)
  have hr1 : Reachable (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit s1 := reachable_step inv.reachCfg hstep1
  have hnoIF1 : ∀ q, ¬ InFlight s1.trace q := by
    obtain ⟨_, run1⟩ := hr1; intro q; rw [inFlight_iff_mem_pending run1]; simp [s1, hppNil]
  have hacc37 : ∀ q ∈ (localCopySeg 0 exactNegParams 3 0).reads s1.mem ∪ (localCopySeg 0 exactNegParams 3 0).writes s1.mem,
      AccessibleAt isExactSymm (metaCta 3) q ∧ ¬ InFlight s1.trace q := by
    intro q hq; refine ⟨?_, hnoIF1 q⟩
    dsimp only [localCopySeg, localCopyReads, localCopyWrites] at hq
    rcases hq with ⟨sn, rfl | rfl | ⟨k, _, rfl⟩⟩ | ⟨sn, k, _, rfl⟩
    · simp [AccessibleAt, Accessible, outSplitsCell, metaCta, Agent.rankOf]
    · simp [AccessibleAt, Accessible, outOffCell, metaCta, Agent.rankOf]
    · simp [AccessibleAt, Accessible, Params.recvDataCell, recvCell, isExactSymm]
    · simp [AccessibleAt, Accessible, Params.outputDataCell, outputCell, metaCta, Agent.rankOf]
  let s2 : Config Nat :=
    { s1 with
      mem := localCopyState 0 exactNegParams 3 0 s1.mem
      history := s1.history ++ [.segment (metaCta 3) ((localCopySeg 0 exactNegParams 3 0).reads s1.mem) ((localCopySeg 0 exactNegParams 3 0).writes s1.mem)]
      pc := Function.update s1.pc (metaCta 3) ((Next.emitGroup (exactMetaStep flags exactNegParams 3 0 ⟨37, by decide⟩).emit [] (fun _ => 38)).cursor) }
  have hstep2 : step (sourceExactLaunch 1 flags reach exactNegParams w) s1 (.agent (metaCta 3)) s2 := by
    have hs := step.segment (l := sourceExactLaunch 1 flags reach exactNegParams w) (s := s1)
      (a := metaCta 3) (pc := 37) (seg := localCopySeg 0 exactNegParams 3 0)
      (mem := localCopyState 0 exactNegParams 3 0 s1.mem)
      (by simpa [s1, hm3] using inv.pcM 3) (by rw [hprog37.1, hseg37]) rfl hacc37 rfl
    simpa [s2, hprog37.2 s1.mem] using hs
  obtain ⟨schedFin, runFin⟩ := reachable_step hr1 hstep2
  let i := s.history.length
  have hi : s2.history[i]? = some (.delivered (metaCta 2) (fwdPut 0 exactNegParams 0 3) oF.start) := by
    simp only [s2, s1, List.append_assoc, List.cons_append, List.nil_append, i, hownF, htrF]
    rw [List.getElem?_append_right (Nat.le_refl _)]; simp
  have hj : s2.history[i + 1]? = some (.segment (metaCta 3)
      ((localCopySeg 0 exactNegParams 3 0).reads s1.mem)
      ((localCopySeg 0 exactNegParams 3 0).writes s1.mem)) := by
    simp only [s2, s1, List.append_assoc, List.cons_append, List.nil_append, i]
    rw [List.getElem?_append_right (by omega)]; simp
  have hRace : DataRace (sourceExactLaunch 1 flags reach exactNegParams w) s2.history := by
    refine ⟨i, i + 1, _, _, recvCell 3 0, .store, .load, .plain, .plain, Nat.lt_succ_self i, hi, hj, ?_, ?_, Or.inl rfl, ?_, ?_⟩
    · simp [Occurrence.access, Event.accesses, exactNeg_fwdPut_0_3]
    · simp only [Occurrence.access]; exact hReadRecv
    · simp [Mode.AtomicFor]
    · exact not_hb_delivered_to_segment hi hj
  have hNotDrf : ¬ DRF (sourceExactLaunch 1 flags reach exactNegParams w) exactNegInit := fun h => h schedFin s2 runFin hRace
  exact ⟨⟨schedMid, s, runMid, hInF, hStale, hSrc, hFault⟩,
         ⟨schedFin, s2, runFin, hRace⟩, hNotDrf, fun h => hNotDrf h.2.1, fun h => hNotDrf h.1.2.1⟩

/-! ## 4. Four Launch-Level Single-Repair Negative Controls + Positive Contrast -/

/-- **Negative Control 1 — Dropping C4 relay wait (`flagsNoC4 = { withC4RelayWait := false }`):**
On `sourceExactLaunch 1 flagsNoC4 reach exactNegParams w` (arbitrary `reach`, arbitrary `w`),
reaches a stale `InFlight` prefix and an explicit signed `DataRace` on `relayCell 2 0`, refuting
`DRF`, `Safe`, and `ImplementsAll`. -/
theorem sourceExact_no_c4_relay_wait_stale_and_race (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (sourceExactLaunch 1 flagsNoC4 reach exactNegParams w)
        ((sourceExactLaunch 1 flagsNoC4 reach exactNegParams w).initial exactNegInit) sched mid ∧
      InFlight mid.trace (exactNegParams.relayDataCell 0 0 3 0) ∧
      mid.mem.cell (exactNegParams.relayDataCell 0 0 3 0) = exactBf16Cell 7 ∧
      exactNegInit.cell (exactNegParams.sendDataCell 0 3 0) = exactBf16Cell 9 ∧
      ∃ o ∈ mid.pending, o.transfer = fwdPut 0 exactNegParams 0 3) ∧
    (∃ sched final,
      Run (sourceExactLaunch 1 flagsNoC4 reach exactNegParams w)
        ((sourceExactLaunch 1 flagsNoC4 reach exactNegParams w).initial exactNegInit) sched final ∧
      DataRace (sourceExactLaunch 1 flagsNoC4 reach exactNegParams w) final.history) ∧
    ¬ DRF (sourceExactLaunch 1 flagsNoC4 reach exactNegParams w) exactNegInit ∧
    ¬ Safe (sourceExactLaunch 1 flagsNoC4 reach exactNegParams w) exactNegInit ∧
    ¬ ImplementsAll (sourceExactLaunch 1 flagsNoC4 reach exactNegParams w) exactNegInit
      (ExactPostcondition 1 exactNegParams exactNegInit) := by
  obtain ⟨_, invA⟩ := neg_prefix_A flagsNoC4 reach w
  obtain ⟨_, invD⟩ := neg_push0_to_12_data_inflight invA rfl (by unfold ExactNegState.gridBarCnt; simp) rfl rfl rfl
  obtain ⟨_, invR⟩ := neg_meta_21_to_23 invD 2 (by simp) (Or.inl rfl)
  obtain ⟨_, invF⟩ := neg_meta2_23_to_25_fwd03_inflight invR (by simp) rfl rfl
  exact neg_hop1_race_from_both_inflight invF rfl rfl rfl rfl

/-- **Negative Control 2 — Dropping C2 Hop-1 `quiet` (`flagsNoC2 = { withHop1Quiet := false }`):**
On `sourceExactLaunch 1 flagsNoC2 reach exactNegParams w` (arbitrary `reach`, arbitrary `w`),
`pushCta 0` fires `relaySig 1` while `dataPut 0 3` is still `InFlight`, letting `metaCta 2` pass
both C4 relay waits and initiate `fwdPut 0 3` on stale `relayCell 2 0 = exactBf16Cell 7`,
producing an explicit signed `DataRace` and refuting `DRF`, `Safe`, and `ImplementsAll`. -/
theorem sourceExact_no_c2_hop1_quiet_stale_and_race (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (sourceExactLaunch 1 flagsNoC2 reach exactNegParams w)
        ((sourceExactLaunch 1 flagsNoC2 reach exactNegParams w).initial exactNegInit) sched mid ∧
      InFlight mid.trace (exactNegParams.relayDataCell 0 0 3 0) ∧
      mid.mem.cell (exactNegParams.relayDataCell 0 0 3 0) = exactBf16Cell 7 ∧
      exactNegInit.cell (exactNegParams.sendDataCell 0 3 0) = exactBf16Cell 9 ∧
      ∃ o ∈ mid.pending, o.transfer = fwdPut 0 exactNegParams 0 3) ∧
    (∃ sched final,
      Run (sourceExactLaunch 1 flagsNoC2 reach exactNegParams w)
        ((sourceExactLaunch 1 flagsNoC2 reach exactNegParams w).initial exactNegInit) sched final ∧
      DataRace (sourceExactLaunch 1 flagsNoC2 reach exactNegParams w) final.history) ∧
    ¬ DRF (sourceExactLaunch 1 flagsNoC2 reach exactNegParams w) exactNegInit ∧
    ¬ Safe (sourceExactLaunch 1 flagsNoC2 reach exactNegParams w) exactNegInit ∧
    ¬ ImplementsAll (sourceExactLaunch 1 flagsNoC2 reach exactNegParams w) exactNegInit
      (ExactPostcondition 1 exactNegParams exactNegInit) := by
  obtain ⟨_, invA⟩ := neg_prefix_A flagsNoC2 reach w
  obtain ⟨_, invD⟩ := neg_push0_to_12_data_inflight invA rfl (by unfold ExactNegState.gridBarCnt; simp) rfl rfl rfl
  obtain ⟨_, invP0⟩ := neg_push0_12_to_16 invD (by simp) (Or.inl rfl)
  obtain ⟨_, invP2⟩ := neg_push_nonzero_2_to_16 invP0 2 (by decide) (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp)
  obtain ⟨_, invR⟩ := neg_meta_21_to_23 invP2 2 (by simp) (Or.inr ⟨by simp [relayOf, nodeOf, localRankOf, rankOf], by simp [relayOf, nodeOf, localRankOf, rankOf]⟩)
  obtain ⟨_, invF⟩ := neg_meta2_23_to_25_fwd03_inflight invR (by simp) rfl rfl
  exact neg_hop1_race_from_both_inflight invF rfl rfl rfl rfl

/-- **Negative Control 3 — Dropping C11 Hop-2 `quiet` (`flagsNoC11 = { withHop2Quiet := false }`):**
On `sourceExactLaunch 1 flagsNoC11 reach exactNegParams w` (arbitrary `reach`, arbitrary `w`),
`metaCta 2` fires `fwdSig 1` (`SET 1`) while `fwdPut 0 3` is still `InFlight`, letting `metaCta 3`
pass C12 (`EQ 1`) and C14 (`EQ 8`) and hit a **literal `Fault`** at `localCopySeg` (`pc = 37`) on
stale `recvCell 3 0 = exactBf16Cell 7`, and 2 steps later an explicit signed `DataRace`, refuting
`DRF`, `Safe`, and `ImplementsAll`. -/
theorem sourceExact_no_c11_hop2_quiet_fault_and_race (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (sourceExactLaunch 1 flagsNoC11 reach exactNegParams w)
        ((sourceExactLaunch 1 flagsNoC11 reach exactNegParams w).initial exactNegInit) sched mid ∧
      InFlight mid.trace (exactNegParams.recvDataCell 0 0 3 0) ∧
      mid.mem.cell (exactNegParams.recvDataCell 0 0 3 0) = exactBf16Cell 7 ∧
      exactNegInit.cell (exactNegParams.sendDataCell 0 3 0) = exactBf16Cell 9 ∧
      Fault (sourceExactLaunch 1 flagsNoC11 reach exactNegParams w) mid) ∧
    (∃ sched final,
      Run (sourceExactLaunch 1 flagsNoC11 reach exactNegParams w)
        ((sourceExactLaunch 1 flagsNoC11 reach exactNegParams w).initial exactNegInit) sched final ∧
      DataRace (sourceExactLaunch 1 flagsNoC11 reach exactNegParams w) final.history) ∧
    ¬ DRF (sourceExactLaunch 1 flagsNoC11 reach exactNegParams w) exactNegInit ∧
    ¬ Safe (sourceExactLaunch 1 flagsNoC11 reach exactNegParams w) exactNegInit ∧
    ¬ ImplementsAll (sourceExactLaunch 1 flagsNoC11 reach exactNegParams w) exactNegInit
      (ExactPostcondition 1 exactNegParams exactNegInit) := by
  obtain ⟨_, invA⟩ := neg_prefix_A flagsNoC11 reach w
  obtain ⟨_, invD0⟩ := neg_push0_to_12_data_inflight invA rfl (by unfold ExactNegState.gridBarCnt; simp) rfl rfl rfl
  obtain ⟨_, invD1, _⟩ := neg_deliver_data03 invD0 rfl rfl
  obtain ⟨_, invP0⟩ := neg_push0_12_to_16 invD1 (by simp) (Or.inr (by simp))
  obtain ⟨_, invP1⟩ := neg_push_nonzero_2_to_16 invP0 1 (by decide) (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp)
  obtain ⟨_, invP2⟩ := neg_push_nonzero_2_to_16 invP1 2 (by decide) (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp)
  obtain ⟨_, invP3⟩ := neg_push_nonzero_2_to_16 invP2 3 (by decide) (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp)
  obtain ⟨_, invP3b⟩ := neg_push_16_to_18 invP3 3 (by simp) (by simp) (Or.inr rfl) (Or.inl rfl)
  obtain ⟨_, invM3a⟩ := neg_meta3_21_to_32 invP3b (by simp) (by simp)
    (Or.inr ⟨by simp [relayOf, nodeOf, localRankOf, rankOf], by simp [relayOf, nodeOf, localRankOf, rankOf]⟩)
    (Or.inr rfl) (Or.inl rfl)
  obtain ⟨_, invM2a⟩ := neg_meta_21_to_23 invM3a 2 (by simp)
    (Or.inr ⟨by simp [relayOf, nodeOf, localRankOf, rankOf], by simp [relayOf, nodeOf, localRankOf, rankOf]⟩)
  obtain ⟨_, invM2b⟩ := neg_meta2_23_to_25_fwd03_inflight invM2a (by simp) rfl rfl
  obtain ⟨_, invM2c⟩ := neg_meta2_25_to_30_no_c11 invM2b (by simp) rfl
  obtain ⟨_, invM3b⟩ := neg_meta3_32_to_37 invM2c (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp) (Or.inr ⟨by simp, by simp⟩)
  exact neg_hop2_fault_and_race invM3b rfl rfl rfl (by simp)

/-- **Negative Control 4 — Dropping C12 `fwd_signal` `EQ 1` wait (`flagsNoC12 = { withC12FwdWait := false }`):**
On `sourceExactLaunch 1 flagsNoC12 reach exactNegParams w` (arbitrary `reach`, arbitrary `w`),
`metaCta 3` skips the C12 `EQ 1` waits and hits a **literal `Fault`** at `localCopySeg` (`pc = 37`)
while `fwdPut 0 3` is still `InFlight` with stale `recvCell 3 0 = exactBf16Cell 7`, and 2 steps
later an explicit signed `DataRace`, refuting `DRF`, `Safe`, and `ImplementsAll`. -/
theorem sourceExact_no_c12_fwd_wait_fault_and_race (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (sourceExactLaunch 1 flagsNoC12 reach exactNegParams w)
        ((sourceExactLaunch 1 flagsNoC12 reach exactNegParams w).initial exactNegInit) sched mid ∧
      InFlight mid.trace (exactNegParams.recvDataCell 0 0 3 0) ∧
      mid.mem.cell (exactNegParams.recvDataCell 0 0 3 0) = exactBf16Cell 7 ∧
      exactNegInit.cell (exactNegParams.sendDataCell 0 3 0) = exactBf16Cell 9 ∧
      Fault (sourceExactLaunch 1 flagsNoC12 reach exactNegParams w) mid) ∧
    (∃ sched final,
      Run (sourceExactLaunch 1 flagsNoC12 reach exactNegParams w)
        ((sourceExactLaunch 1 flagsNoC12 reach exactNegParams w).initial exactNegInit) sched final ∧
      DataRace (sourceExactLaunch 1 flagsNoC12 reach exactNegParams w) final.history) ∧
    ¬ DRF (sourceExactLaunch 1 flagsNoC12 reach exactNegParams w) exactNegInit ∧
    ¬ Safe (sourceExactLaunch 1 flagsNoC12 reach exactNegParams w) exactNegInit ∧
    ¬ ImplementsAll (sourceExactLaunch 1 flagsNoC12 reach exactNegParams w) exactNegInit
      (ExactPostcondition 1 exactNegParams exactNegInit) := by
  obtain ⟨_, invA⟩ := neg_prefix_A flagsNoC12 reach w
  obtain ⟨_, invD0⟩ := neg_push0_to_12_data_inflight invA rfl (by unfold ExactNegState.gridBarCnt; simp) rfl rfl rfl
  obtain ⟨_, invD1, _⟩ := neg_deliver_data03 invD0 rfl rfl
  obtain ⟨_, invP0⟩ := neg_push0_12_to_16 invD1 (by simp) (Or.inr (by simp))
  obtain ⟨_, invP1⟩ := neg_push_nonzero_2_to_16 invP0 1 (by decide) (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp)
  obtain ⟨_, invP2⟩ := neg_push_nonzero_2_to_16 invP1 2 (by decide) (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp)
  obtain ⟨_, invP3⟩ := neg_push_nonzero_2_to_16 invP2 3 (by decide) (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp)
  obtain ⟨_, invP3b⟩ := neg_push_16_to_18 invP3 3 (by simp) (by simp) (Or.inr rfl) (Or.inl rfl)
  obtain ⟨_, invM3a⟩ := neg_meta3_21_to_32 invP3b (by simp) (by simp)
    (Or.inr ⟨by simp [relayOf, nodeOf, localRankOf, rankOf], by simp [relayOf, nodeOf, localRankOf, rankOf]⟩)
    (Or.inr rfl) (Or.inl rfl)
  obtain ⟨_, invM2a⟩ := neg_meta_21_to_23 invM3a 2 (by simp)
    (Or.inr ⟨by simp [relayOf, nodeOf, localRankOf, rankOf], by simp [relayOf, nodeOf, localRankOf, rankOf]⟩)
  obtain ⟨_, invM2b⟩ := neg_meta2_23_to_25_fwd03_inflight invM2a (by simp) rfl rfl
  obtain ⟨_, invM3b⟩ := neg_meta3_32_to_37 invM2b (by simp) (by unfold ExactNegState.gridBarCnt; simp) (by simp) (Or.inl rfl)
  exact neg_hop2_fault_and_race invM3b rfl rfl rfl (by simp)

/-- **Positive Contrast on the EXACT same `(exactNegParams, exactNegInit)`:**
with all four repairs enabled (`flags = .repaired`), `sourceExactSingleLaunch` passes `SoundLaunch`,
`DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll`. -/
theorem sourceExact_neg_positive (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (sourceExactSingleLaunch reach exactNegParams w) ∧
    DRF (sourceExactSingleLaunch reach exactNegParams w) exactNegInit ∧
    Safe (sourceExactSingleLaunch reach exactNegParams w) exactNegInit ∧
    CanCompleteFromEveryPrefix (sourceExactSingleLaunch reach exactNegParams w) exactNegInit ∧
    Completes (sourceExactSingleLaunch reach exactNegParams w) exactNegInit ∧
    ImplementsAll (sourceExactSingleLaunch reach exactNegParams w) exactNegInit
      (ExactPostcondition 1 exactNegParams exactNegInit) :=
  ⟨sourceExactRepLaunch_sound 1 reach exactNegParams w,
   sourceExact_single_drf reach exactNegParams w exactNegParams_fits exactNegParams_hH exactNegInit_valid,
   sourceExact_safe 1 reach exactNegParams w exactNegParams_fits exactNegParams_hH exactNegInit_valid,
   sourceExact_can_complete 1 reach exactNegParams w exactNegParams_fits exactNegParams_hH exactNegInit_valid,
   sourceExact_completes 1 reach exactNegParams w exactNegParams_fits exactNegParams_hH exactNegInit_valid,
   sourceExact_single_implements_all reach exactNegParams w exactNegParams_fits exactNegParams_hH exactNegInit_valid⟩

#axiomsClean sourceExact_no_c4_relay_wait_stale_and_race
#axiomsClean sourceExact_no_c2_hop1_quiet_stale_and_race
#axiomsClean sourceExact_no_c11_hop2_quiet_fault_and_race
#axiomsClean sourceExact_no_c12_fwd_wait_fault_and_race
#axiomsClean sourceExact_neg_positive

#print_trust_assumptions sourceExact_no_c4_relay_wait_stale_and_race
#print_trust_assumptions sourceExact_no_c2_hop1_quiet_stale_and_race
#print_trust_assumptions sourceExact_no_c11_hop2_quiet_fault_and_race
#print_trust_assumptions sourceExact_no_c12_fwd_wait_fault_and_race
#print_trust_assumptions sourceExact_neg_positive

end VeriTile.Bench.MoeAllToAllInterNode.SourceExactNegative
