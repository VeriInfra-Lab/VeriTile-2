/-
P6 — Reverted-Repair Negative Controls on the Parameterized Forwarding Model (`fwdLaunch`).

On the EXACT same parameterized launch
`fwdLaunch (K : Nat) (flags : FwdFlags) (reach : ShmemReach) (p : Params) (w : CellWrites)`
from `Proofs/ForwardingModel.lean` (so the only differences from `forwardingLaunch = fwdLaunch 1 .repaired`
are single reverted `#1451` (`db071a9c8`, C1–C14 / H1–H2) flags; a flag can switch more than one
step, as listed per item), proved for **arbitrary `reach : ShmemReach`**
(including both `ShmemReach.ownRank` and `ShmemReach.global`):

1. **Hop-1 C2 reverted (`flagsNoHop1Quiet = { withHop1Quiet := false }`, pinned L222–226 / repaired L241):**
   - `forwarding_no_hop1_quiet_stale_and_race`: omitting `pushCta`'s Hop-1 `quiet` before `relaySigCell`
     `signal_op` (the flag also turns `pushCta`'s C7 closing `quiet` into a plain fence; the race
     shown is at C2) reaches a prefix where `dataPut 0 negParams 0 3` (`inputCell 0 0 → relayCell 2 0`) is still
     `InFlight` with stale `bf16Cell 7 ≠ bf16Cell 9` while relay `metaCta 2` has already issued Hop-2
     `fwdPut 0 negParams 0 3` (`relayCell 2 0 → recvCell 3 0`); delivering `dataPut` at `i` and `fwdPut` at
     `i + 1` yields an explicit signed `DataRace` on `relayCell 2 0`, refuting `DRF`, `Safe`, and
     `ImplementsAll`.

2. **Hop-2 C11 `quiet` omitted (`flagsNoHop2Quiet = { withHop2Quiet := false }`, repaired L303):**
   - `forwarding_no_hop2_quiet_stale_inflight_fault`: omitting `metaCta`'s Hop-2 `quiet` before `fwdSigCell`
     `signal_op` (the flag also turns `metaCta`'s C7 closing `quiet` into a plain fence; the failure
     shown is at C11) lets reader `metaCta 3` pass `fwdWait` (C12) and `c14MetaWait` (C14) and reach
     `localCopySeg 0 negParams 3 0` (`step 56`) while `fwdPut 0 negParams 0 3` is still `InFlight` with stale
     `bf16Cell 7 ≠ bf16Cell 9`, producing a literal `Fault` (`¬ Safe`).
   - `forwarding_no_hop2_quiet_race_and_not_drf`: continuing two steps (deliver `fwdPut` at `i`, execute
     `localCopySeg` at `i + 1`) yields an explicit signed `DataRace` on `recvCell 3 0`, refuting `DRF` and
     `ImplementsAll` (proving Hop-2 `quiet` is load-bearing).

3. **C3 reverted (`flagsPlainWait = { shmemWaits := false }`, pinned L236–237 / repaired L255):**
   - `forwarding_plain_wait_race_and_not_drf`: replacing `.shmem .acquire` signal waits with plain CUDA
     `.atomic .sys .acquire` waits (the flag makes every signal wait plain: C3, C4, C12 and C14; the
     race shown is at C3; A3/W1 conflict) produces an explicit signed `DataRace` on
     `metaSigCell 0 0 0`, refuting `DRF`, `Safe`, and `ImplementsAll`.

4. **C8 zeroing omitted (`flagsNoC8Zero = { withC8Zero := false }`, pinned L139 / repaired L147–151,
   from `dirtyNegInit` where signal words start at `1`):**
   - `forwarding_no_c8_zero_stale_inflight_fault`: skipping L139 `signal_op SET 0` lets `metaCta 3` pass
     `metaWait` on dirty initial `= 1` signals and enter `computeOutMetaSeg 0 3` (`step 32`) while
     `splitPut 0 0 3` is still `InFlight` (stale `.of .nat 0 ≠ .of .nat 1`), producing a literal `Fault`
     (`¬ Safe`).
   - `forwarding_no_c8_zero_race_and_not_drf`: continuing two steps (deliver `splitPut 0 0 3` at `i`, execute
     `computeOutMetaSeg 0 3` at `i + 1`) yields an explicit signed `DataRace` on `recvSplitsCell 0 3 0`,
     refuting `DRF` and `ImplementsAll`.

5. **L142 opening PE barrier omitted (`flagsNoOpenPeBar = { withOpenPeBar := false }`, pinned L142 /
   repaired L155):**
   - `forwarding_no_open_pe_bar_lost_signal_deadlock`: omitting the opening all-PE NVSHMEM barrier lets
     peer `metaCta 0` deliver `splitPut 0 0 1` (`metaSigCell 1 0 0 := 1`) BEFORE `metaCta 1`'s L139 C8
     `signal_op SET 0` clobbers `metaSigCell 1 0 0` back to `0`; from that reachable prefix, no continuation
     can ever let `metaCta 1` pass `metaWait 0 0`, refuting `CanCompleteFromEveryPrefix` (lost-signal
     deadlock).

All headline theorems pass `#axiomsClean` and `#print_trust_assumptions` (`none`), with zero
direct `CountingEdge`s.
-/
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingModel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.MoeAllToAllInterNode.ForwardingNegatives

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 1. Reverted-repair flag presets & concrete 2-node × 2-local-rank fixture -/

def flagsNoHop1Quiet : FwdFlags := { withHop1Quiet := false }
def flagsNoHop2Quiet : FwdFlags := { withHop2Quiet := false }
def flagsPlainWait   : FwdFlags := { shmemWaits := false }
def flagsNoC8Zero    : FwdFlags := { withC8Zero := false }
def flagsNoOpenPeBar : FwdFlags := { withOpenPeBar := false }

/-- Minimal single-route D3 parameters: `H = 1`, `maxNumToken = 2`, rank `0` (node 0, local 0)
sends 1 token row to rank `3` (node 1, local 1) via relay rank `2` (node 1, local 0). -/
def negParams : Params where
  H := 1
  maxNumToken := 2
  count := fun s d => if s = 0 ∧ d = 3 then 1 else 0

theorem negParams_fits : negParams.FitsRelay := by
  intro s tn
  fin_cases s <;> fin_cases tn <;> decide

/-- Encode a real scalar as a BF16 `MemCell`. -/
noncomputable def bf16Cell (v : ℝ) : MemCell := .of .bf16 (FloatDType.bf16.ofReal v)

theorem bf16Cell_seven_ne_nine : bf16Cell 7 ≠ bf16Cell 9 := by
  intro h
  have h1 := congrArg (fun c => (c.readAs .bf16).bind id) h
  simp [bf16Cell, FloatDType.ofReal] at h1

/-- Concrete valid initial state for `negParams` with configurable initial signal word value
`initSig` (`0` for clean init, `1` for dirty post-launch signal reuse). -/
noncomputable def negInitWithSig (initSig : Nat) : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      if q.region = "in_splits" then
        if q.space = .global 0 ∧ q.offset = 3 then .of .nat 1 else .of .nat 0
      else if q.region = "meta_signal" ∨ q.region = "relay_signal" ∨ q.region = "fwd_signal" then
        .of .nat initSig
      else if q.region = "input" then
        bf16Cell 9
      else if q.region = "transfer_buffer" ∨ q.region = "fwd_buffer" ∨ q.region = "output" then
        bf16Cell 7
      else
        .of .nat 0 }

noncomputable abbrev negInit : DistState := negInitWithSig 0
noncomputable abbrev dirtyNegInit : DistState := negInitWithSig 1

theorem negInitWithSig_valid (initSig : Nat) : ValidInit negParams (negInitWithSig initSig) := by
  intro s d
  fin_cases s <;> fin_cases d <;> simp [negInitWithSig, negParams, inSplitsCell]

theorem negInit_valid : ValidInit negParams negInit := negInitWithSig_valid 0
theorem dirtyNegInit_valid : ValidInit negParams dirtyNegInit := negInitWithSig_valid 1

theorem negParams_sendDataCell_0_3 : negParams.sendDataCell 0 3 0 = inputCell 0 0 := by
  simp [Params.sendDataCell, Params.sendOffset, prefixSum, negParams]

theorem negParams_relayDataCell_0_3 : negParams.relayDataCell 0 0 3 0 = relayCell 2 0 := by
  simp [Params.relayDataCell, Params.perNodeOffset, negParams, relayOf, nodeOf, localRankOf, rankOf]

theorem negParams_recvDataCell_0_3 : negParams.recvDataCell 0 0 3 0 = recvCell 3 0 := by
  simp [Params.recvDataCell, negParams]

theorem negParams_outputDataCell_0_3 : negParams.outputDataCell 0 3 0 = outputCell 3 0 := by
  simp [Params.outputDataCell, Params.recvOffset, prefixSum, negParams]

private theorem negParams_dataPut_0_3 :
    dataPut 0 negParams 0 3 =
      ⟨[inputCell 0 0], [relayCell 2 0], true,
        some ⟨.delivered (pushCta 0), .add, 1, .shmem .release⟩⟩ := by
  unfold dataPut
  have h1 : negParams.count 0 3 * negParams.H = 1 := rfl
  rw [h1]
  simp [negParams_sendDataCell_0_3, negParams_relayDataCell_0_3]

private theorem negParams_dataPut_empty {s d : Fin 4} (hne : ¬ (s = 0 ∧ d = 3)) :
    dataPut 0 negParams s d =
      ⟨[], [], true, some ⟨.delivered (pushCta s), .add, 1, .shmem .release⟩⟩ := by
  simp [dataPut, negParams, hne]

private theorem negParams_fwdPut_0_3 :
    fwdPut 0 negParams 0 3 =
      ⟨[relayCell 2 0], [recvCell 3 0], true,
        some ⟨.delivered (metaCta 2), .add, 1, .shmem .release⟩⟩ := by
  unfold fwdPut
  have h1 : negParams.count 0 3 * negParams.H = 1 := rfl
  rw [h1]
  simp [negParams_relayDataCell_0_3, negParams_recvDataCell_0_3, relayOf, nodeOf, localRankOf, rankOf]

private theorem negParams_fwdPut_empty {s d : Fin 4} (hne : ¬ (s = 0 ∧ d = 3)) :
    fwdPut 0 negParams s d =
      ⟨[], [], true, some ⟨.delivered (metaCta (relayOf s (nodeOf d))), .add, 1, .shmem .release⟩⟩ := by
  simp [fwdPut, negParams, hne]

/-! ## 2. Pending-balance & adjacent-index `¬ HB` lemmas -/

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
    intro hbal
    apply ih
    have htr : ({ mem := mem, history := s0.history ++ [Occurrence.issued a x], pending := pending } : Machine).trace =
        s0.trace ++ [(x.actor, x.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr, List.countP_append, List.countP_append]
    cases fire with
    | initiate act t' _ =>
      simp only [List.countP_cons, List.countP_nil, reduceCtorEq, decide_false, Bool.false_eq_true,
        ↓reduceIte, Nat.add_zero]
      by_cases hEq : t' = t
      · subst hEq; simp only [decide_true, ↓reduceIte]; omega
      · simp only [Event.initiate.injEq, hEq, decide_false, Bool.false_eq_true, ↓reduceIte]; omega
    | load | store | update | fence | wait | bump | discardAdd =>
      simp only [List.countP_cons, List.countP_nil, reduceCtorEq, decide_false, Bool.false_eq_true,
        ↓reduceIte, Nat.add_zero]
      exact hbal

private theorem trace_pending_balance {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) (t : Transfer) :
    s.trace.countP (fun x => decide (x.2 = .initiate t)) =
      s.trace.countP (fun x => decide (x.2 = .complete t)) +
      s.pending.countP (fun o => decide (o.transfer = t)) := by
  have hgen : ∀ {s0 s1 : Config P} {cs : Schedule}, Run l s0 cs s1 →
      (s0.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s0.trace.countP (fun x => decide (x.2 = .complete t)) +
        s0.pending.countP (fun o => decide (o.transfer = t))) →
      (s1.trace.countP (fun x => decide (x.2 = .initiate t)) =
        s1.trace.countP (fun x => decide (x.2 = .complete t)) +
        s1.pending.countP (fun o => decide (o.transfer = t))) := by
    intro s0 s1 cs r
    induction r with
    | nil => exact id
    | @cons s0 s1 s2 c cs st _ ih =>
      intro hbal
      apply ih
      cases st with
      | @segment a pc seg mem _ _ _ _ _ =>
        have htr : ({ s0 with
            mem := mem
            history := s0.history ++ [Occurrence.segment a (seg.reads s0.mem) (seg.writes s0.mem)]
            pc := Function.update s0.pc a (((l.program a).next pc s0.mem).cursor) } : Config P).trace = s0.trace := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        simpa [htr] using hbal
      | fire _ _ fg => exact fireGroup_pending_balance fg t hbal
      | @deliver pre post o b old hout _ _ _ _ _ _ =>
        simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.countP_append, List.countP_cons, List.countP_nil,
          reduceCtorEq, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hbal ⊢
        rw [hout, List.countP_append, List.countP_cons] at hbal
        by_cases hEq : o.transfer = t
        · subst hEq; simp only [decide_true, ↓reduceIte] at hbal ⊢; omega
        · simp only [Event.complete.injEq, hEq, decide_false, Bool.false_eq_true, ↓reduceIte] at hbal ⊢; omega
  exact hgen run (by simp [Launch.initial, Machine.trace])

private theorem inFlight_implies_mem_pending {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) {q : Addr} (hif : InFlight s.trace q) :
    ∃ o ∈ s.pending, q ∈ o.transfer.dst := by
  obtain ⟨t, hpos, hq⟩ := hif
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

private theorem inFlight_of_mem_pending {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {s : Config P}
    (run : Run l (l.initial init) sched s) {o : Outstanding} (ho : o ∈ s.pending)
    {q : Addr} (hq : q ∈ o.transfer.dst) : InFlight s.trace q := by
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
    (hi : h[i]? = some (.delivered a t st))
    (hj : h[i + 1]? = some (.delivered b t' st')) :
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
    (hi : h[i]? = some (.delivered a t st))
    (hj : h[i + 1]? = some (.segment b R W)) :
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

private theorem not_hb_delivered_split_to_plain_wait {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    {a b : Agent} {s0 d0 : Fin 4} {st : Nat}
    (hi : h[i]? = some (.delivered a (splitPut 0 s0 d0) st))
    (hj : h[i + 1]? = some (.issued b ⟨b, .wait (.word (metaSigCell d0 s0 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩)) :
    ¬ HB l h q i (i + 1) := by
  intro hhb
  obtain ⟨x, y, hx, hy, _, hdir⟩ := directHB_of_hb_succ hhb
  rw [hi] at hx; cases hx; rw [hj] at hy; cases hy
  rcases hdir with hpo | hround | hinit | hsync | hcnt | hbar | hquiet
  · simp [Occurrence.program?] at hpo
  · obtain ⟨_, _, _, _, _, _, _, hbarC, _, _, _, _, _, _, _, _, hyw, _⟩ := hround
    rw [hj] at hyw; simp [Occurrence.event?] at hyw; rcases hyw with ⟨_, rfl, _, _, _⟩; exact hbarC
  · obtain ⟨_, _, hx', _⟩ := hinit; cases hx'
  · obtain ⟨_, _, _, _, hrx, hry, _, _, ⟨_, _, _, hrel, haq, hpairs⟩⟩ := hsync
    simp [Occurrence.event?] at hrx hry; subst hrx; subst hry
    simp [Event.releaseOf?, Event.acquireOf?, splitPut] at hrel haq
    rcases hrel with ⟨rfl, rfl⟩; rcases haq with ⟨_, rfl⟩; simp [Mode.Pairs] at hpairs
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hx', hbmp, hy', _, _, _, hpairs⟩ := hcnt
    rw [hi] at hx'; rw [hj] at hy'; simp [Occurrence.event?] at hx' hy'
    rcases hx' with ⟨rfl, rfl⟩; rcases hy' with ⟨_, _, _, _, rfl⟩
    simp [Event.bump?, splitPut] at hbmp; rcases hbmp with ⟨_, _, rfl⟩; simp [Mode.Pairs] at hpairs
  · obtain ⟨_, _, _, _, hyw, hbarC⟩ := hbar.target
    rw [hj] at hyw; simp [Occurrence.event?] at hyw; rcases hyw with ⟨_, rfl, _, _⟩; exact hbarC
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hlt1, hlt2, _⟩ := hquiet.counted; omega

/-! ## 3. Compact reachable-prefix stepper (`NegState`, `NegInv`) -/

private structure NegState where
  mPC : Fin 4 → Nat
  pPC : Fin 4 → Nat
  sig : Fin 4 → Fin 12 → Nat
  metaDeliv : Fin 4 → Fin 4 → Fin 2 → Bool
  dataInit : Bool
  dataDeliv : Bool
  fwdInit : Bool
  fwdDeliv : Bool
  pushDeliv : Fin 4 → Nat
  fwdDelivCnt : Fin 4 → Nat

private def NegState.init (initSig : Nat) : NegState where
  mPC := fun _ => 0
  pPC := fun _ => 0
  sig := fun _ _ => initSig
  metaDeliv := fun _ _ _ => false
  dataInit := false
  dataDeliv := false
  fwdInit := false
  fwdDeliv := false
  pushDeliv := fun _ => 0
  fwdDelivCnt := fun _ => 0

private def NegState.peBarCnt (openPe : Bool) (ns : NegState) : Nat :=
  if openPe then
    (if 12 < ns.mPC 0 then 1 else 0) + (if 12 < ns.mPC 1 then 1 else 0) +
    (if 12 < ns.mPC 2 then 1 else 0) + (if 12 < ns.mPC 3 then 1 else 0)
  else 0

private def NegState.gridBarCnt (ns : NegState) (r : Fin 4) : Nat :=
  (if 14 < ns.mPC r then 1 else 0) + (if 44 < ns.mPC r then 1 else 0) +
  (if 0 < ns.pPC r then 1 else 0) + (if 12 < ns.pPC r then 1 else 0)

private def NegState.intraBarCnt (ns : NegState) (n : Fin 2) : Nat :=
  (if 42 < ns.mPC (rankOf n 0) then 1 else 0) +
  (if 42 < ns.mPC (rankOf n 1) then 1 else 0)

private def Reachable (l : Launch Nat) (init : DistState) (s : Config Nat) : Prop :=
  ∃ sched, Run l (l.initial init) sched s

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs ds : Schedule}
    (r1 : Run l s cs t) (r2 : Run l t ds u) : Run l s (cs ++ ds) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem reachable_step {l : Launch Nat} {init : DistState} {s s' : Config Nat} {c : Choice}
    (hr : Reachable l init s) (hst : step l s c s') : Reachable l init s' := by
  obtain ⟨cs, r⟩ := hr
  exact ⟨cs ++ [c], run_append r (.cons hst (.nil _))⟩

private theorem counter_val_append {ic : Counter → Nat} {tr : Trace} {a : Agent} {e : Event} {c : Counter} :
    Counter.value ic (tr ++ [(a, e)]) c =
      match e.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value ic tr c) b.amount else Counter.value ic tr c
      | none => Counter.value ic tr c := by
  simp [Counter.value, List.foldl_append]; rfl

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem sigCell_region_ne {r : Fin 4} {idx : Fin 12} {q : Addr}
    (h1 : q.region ≠ "meta_signal") (h2 : q.region ≠ "relay_signal") (h3 : q.region ≠ "fwd_signal") :
    sigCellOf r idx ≠ q := by
  unfold sigCellOf; split_ifs <;> intro heq <;>
    (have hr := congrArg Addr.region heq; simp [metaSigCell, relaySigCell, fwdSigCell] at hr)
  · exact h1 hr.symm
  · exact h2 hr.symm
  · exact h3 hr.symm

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
    step.fire (a := a) (h := st.emit) (t := []) (k := fun _ => pc + 1)
      (by simp [s1]) (by simpa using hownEmit)
      (.cons haccEmit (by simpa [htr1] using hfreeEmit) hordEmit hfire (.nil _))
  have hpcEq : Function.update s1.pc a (some (.ready (pc + 1))) = Function.update s.pc a (some (.ready (pc + 1))) := by
    simp [s1]
  rw [hpcEq] at hstep2
  exact reachable_step (reachable_step hr hstep1) hstep2

/-- Unified lightweight invariant driving ALL FIVE negative controls on `fwdLaunch 1 flags reach negParams w`
from `negInitWithSig initSig` (empty transfers are delivered immediately upon initiation so `s.pending`
holds only the nonempty `dataPut 0 3`, `fwdPut 0 3`, `splitPut 0 s d`, and `offsetPut 0 s d`). -/
private structure NegInv (flags : FwdFlags) (initSig : Nat) (reach : ShmemReach)
    (w : CellWrites) (ns : NegState) (s : Config Nat) : Prop where
  reachCfg : Reachable (fwdLaunch 1 flags reach negParams w) (negInitWithSig initSig) s
  mBnd : ∀ r, ns.mPC r ≤ 56
  pBnd : ∀ r, ns.pPC r ≤ 14
  pcM : ∀ r, s.pc (metaCta r) = some (.ready (ns.mPC r))
  pcP : ∀ r, s.pc (pushCta r) = some (.ready (ns.pPC r))
  memInSplits : ∀ r d, s.mem.cell (inSplitsCell r d) = .of .nat (negParams.count r d)
  memInput0 : s.mem.cell (inputCell 0 0) = bf16Cell 9
  memRecvSplits03 : ns.metaDeliv 0 3 0 = false → s.mem.cell (recvSplitsCell 0 3 0) = .of .nat 0
  memRelay2 : ns.dataDeliv = false → s.mem.cell (relayCell 2 0) = bf16Cell 7
  memRecv3 : ns.fwdDeliv = false → s.mem.cell (recvCell 3 0) = bf16Cell 7
  memSig : ∀ r idx, s.mem.cell (sigCellOf r idx) = .of .nat (ns.sig r idx)
  cntPe : Counter.value (fwdLaunch 1 flags reach negParams w).initialCount s.trace peBar =
      ns.peBarCnt flags.withOpenPeBar
  cntGrid : ∀ r, Counter.value (fwdLaunch 1 flags reach negParams w).initialCount s.trace (gridBar r) =
      ns.gridBarCnt r
  cntIntra : ∀ n, Counter.value (fwdLaunch 1 flags reach negParams w).initialCount s.trace (intraBar n) =
      ns.intraBarCnt n
  cntPushDeliv : ∀ r, Counter.value (fwdLaunch 1 flags reach negParams w).initialCount s.trace (.delivered (pushCta r)) =
      ns.pushDeliv r
  cntFwdDeliv : ∀ r, Counter.value (fwdLaunch 1 flags reach negParams w).initialCount s.trace (.delivered (metaCta r)) =
      ns.fwdDelivCnt r
  pendAll : ∀ o ∈ s.pending,
    (o.owner = pushCta 0 ∧ o.transfer = dataPut 0 negParams 0 3 ∧ o.values = none ∧
      ns.dataInit = true ∧ ns.dataDeliv = false) ∨
    (o.owner = metaCta 2 ∧ o.transfer = fwdPut 0 negParams 0 3 ∧ o.values = none ∧
      ns.fwdInit = true ∧ ns.fwdDeliv = false) ∨
    (∃ s0 d0, o.owner = metaCta s0 ∧ o.transfer = splitPut 0 s0 d0 ∧ o.values = none ∧ ns.metaDeliv s0 d0 0 = false) ∨
    (∃ s0 d0, o.owner = metaCta s0 ∧ o.transfer = offsetPut 0 s0 d0 ∧ o.values = none ∧ ns.metaDeliv s0 d0 1 = false)
  hasData03 : ns.dataInit = true → ns.dataDeliv = false →
    ∃ o ∈ s.pending, o.owner = pushCta 0 ∧ o.transfer = dataPut 0 negParams 0 3 ∧ o.values = none
  uniqData03 : ∀ pre o post, s.pending = pre ++ o :: post → o.transfer = dataPut 0 negParams 0 3 →
    ∀ o' ∈ pre ++ post, o'.transfer ≠ dataPut 0 negParams 0 3
  hasFwd03 : ns.fwdInit = true → ns.fwdDeliv = false →
    ∃ o ∈ s.pending, o.owner = metaCta 2 ∧ o.transfer = fwdPut 0 negParams 0 3 ∧ o.values = none
  uniqFwd03 : ∀ pre o post, s.pending = pre ++ o :: post → o.transfer = fwdPut 0 negParams 0 3 →
    ∀ o' ∈ pre ++ post, o'.transfer ≠ fwdPut 0 negParams 0 3
  hasMeta : ∀ s0 d0 k0, (16 + 2 * d0.val + k0.val) < ns.mPC s0 → ns.metaDeliv s0 d0 k0 = false →
    ∃ o ∈ s.pending, o.owner = metaCta s0 ∧
      o.transfer = (if k0 = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) ∧ o.values = none
  uniqMeta : ∀ pre o post (s0 d0 : Fin 4) (k0 : Fin 2), s.pending = pre ++ o :: post →
    o.transfer = (if k0 = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) →
    ∀ o' ∈ pre ++ post, o'.transfer ≠ (if k0 = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0)
  noMetaDelivBefore : ∀ s0 d0 k0, ns.mPC s0 ≤ 16 + 2 * d0.val + k0.val → ns.metaDeliv s0 d0 k0 = false
  noMetaPendBefore : ∀ o ∈ s.pending, ∀ (s0 d0 : Fin 4) (k0 : Fin 2),
    o.transfer = (if k0 = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) →
    16 + 2 * d0.val + k0.val < ns.mPC s0
  noMetaPendAt12 : ∀ r, ns.mPC r ≤ 12 → ∀ o ∈ s.pending, o.owner ≠ metaCta r

private theorem negInv_init (flags : FwdFlags) (initSig : Nat) (reach : ShmemReach) (w : CellWrites) :
    NegInv flags initSig reach w (NegState.init initSig)
      ((fwdLaunch 1 flags reach negParams w).initial (negInitWithSig initSig)) where
  reachCfg := ⟨[], .nil _⟩
  mBnd _ := by simp [NegState.init]
  pBnd _ := by simp [NegState.init]
  pcM r := by simp [Launch.initial, fwdLaunch, NegState.init]
  pcP r := by simp [Launch.initial, fwdLaunch, NegState.init]
  memInSplits r d := negInitWithSig_valid initSig r d
  memInput0 := by simp [Launch.initial, negInitWithSig, inputCell]
  memRecvSplits03 _ := by simp [Launch.initial, negInitWithSig, recvSplitsCell]
  memRelay2 _ := by simp [Launch.initial, negInitWithSig, relayCell]
  memRecv3 _ := by simp [Launch.initial, negInitWithSig, recvCell]
  memSig r idx := by
    unfold sigCellOf; split_ifs <;> simp [Launch.initial, negInitWithSig, NegState.init, metaSigCell, relaySigCell, fwdSigCell]
  cntPe := by cases flags.withOpenPeBar <;> simp [Launch.initial, Machine.trace, Counter.value, NegState.peBarCnt, NegState.init, fwdLaunch, Launch.initialCount, peBar]
  cntGrid r := by simp [Launch.initial, Machine.trace, Counter.value, NegState.gridBarCnt, NegState.init, fwdLaunch, Launch.initialCount, gridBar]
  cntIntra n := by simp [Launch.initial, Machine.trace, Counter.value, NegState.intraBarCnt, NegState.init, fwdLaunch, Launch.initialCount, intraBar]
  cntPushDeliv r := by simp [Launch.initial, Machine.trace, Counter.value, NegState.init, fwdLaunch, Launch.initialCount]
  cntFwdDeliv r := by simp [Launch.initial, Machine.trace, Counter.value, NegState.init, fwdLaunch, Launch.initialCount]
  pendAll _ ho := by simp [Launch.initial] at ho
  hasData03 h := by simp [NegState.init] at h
  uniqData03 _ _ _ hp := by simp [Launch.initial] at hp
  hasFwd03 h := by simp [NegState.init] at h
  uniqFwd03 _ _ _ hp := by simp [Launch.initial] at hp
  hasMeta _ _ _ h := by simp [NegState.init] at h
  uniqMeta _ _ _ _ _ _ hp := by simp [Launch.initial] at hp
  noMetaDelivBefore _ _ _ _ := rfl
  noMetaPendBefore _ ho := by simp [Launch.initial] at ho
  noMetaPendAt12 _ _ _ ho := by simp [Launch.initial] at ho

private theorem negInv_no_blocking {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) :
    ∀ o ∈ s.pending, o.transfer.nbi = true := by
  intro o ho
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩ | ⟨_, _, _, htr, _⟩ | ⟨_, _, _, htr, _⟩ <;> (rw [htr]; rfl)

private theorem negInv_not_inFlight_of_region {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) {q : Addr}
    (h1 : q.region ≠ "recv_splits") (h2 : q.region ≠ "recv_offsets")
    (h3 : q.region ≠ "transfer_buffer") (h4 : q.region ≠ "fwd_buffer") :
    ¬ InFlight s.trace q := by
  intro hif
  obtain ⟨_, run⟩ := inv.reachCfg
  obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩ | ⟨_, _, _, htr, _⟩ | ⟨_, _, _, htr, _⟩
  · rw [htr, negParams_dataPut_0_3] at hq; simp at hq; exact h3 (by rw [hq]; rfl)
  · rw [htr, negParams_fwdPut_0_3] at hq; simp at hq; exact h4 (by rw [hq]; rfl)
  · rw [htr] at hq; simp [splitPut] at hq; exact h1 (by rw [hq]; rfl)
  · rw [htr] at hq; simp [offsetPut] at hq; exact h2 (by rw [hq]; rfl)

private theorem negInv_not_inFlight_sig {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) (r : Fin 4) (idx : Fin 12) :
    ¬ InFlight s.trace (sigCellOf r idx) := by
  apply negInv_not_inFlight_of_region inv <;>
    (unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])

private theorem negInv_not_inFlight_recv {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) (d0 s0 : Fin 4) (k0 : Fin 2)
    (hd : ns.metaDeliv s0 d0 k0 = true) :
    ¬ InFlight s.trace (if k0 = 0 then recvSplitsCell 0 d0 s0 else recvOffsetsCell 0 d0 s0) := by
  intro hif
  obtain ⟨_, run⟩ := inv.reachCfg
  obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, htr, _⟩ | ⟨s1, d1, _, htr, _, hdF⟩ | ⟨s1, d1, _, htr, _, hdF⟩
  · rw [htr, negParams_dataPut_0_3] at hq; split_ifs at hq <;> simp [recvSplitsCell, recvOffsetsCell, relayCell] at hq
  · rw [htr, negParams_fwdPut_0_3] at hq; split_ifs at hq <;> simp [recvSplitsCell, recvOffsetsCell, recvCell] at hq
  · rw [htr] at hq; fin_cases k0
    · simp [splitPut, recvSplitsCell] at hq hd
      obtain ⟨rfl, rfl⟩ : d0 = d1 ∧ s0 = s1 := ⟨Fin.ext hq.1, Fin.ext hq.2⟩
      rw [hd] at hdF; cases hdF
    · simp [splitPut, recvSplitsCell, recvOffsetsCell] at hq
  · rw [htr] at hq; fin_cases k0
    · simp [offsetPut, recvSplitsCell, recvOffsetsCell] at hq
    · simp [offsetPut, recvOffsetsCell] at hq hd
      obtain ⟨rfl, rfl⟩ : d0 = d1 ∧ s0 = s1 := ⟨Fin.ext hq.1, Fin.ext hq.2⟩
      rw [hd] at hdF; cases hdF

private theorem negInv_no_pending_fence_non_pe {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) {mem1 : DistState} {occ : Occurrence} {x : Emission}
    (hnotArr : ∀ n o, x.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) :
    ¬ PendingFence { mem := mem1, history := s.history ++ [occ], pending := s.pending } x := by
  rintro (⟨old, ho, _, _, _, _, _, hnbi, _⟩ | ⟨⟨n, o, hev⟩, _⟩)
  · have := negInv_no_blocking inv old ho; rw [this] at hnbi; cases hnbi
  · exact hnotArr n o hev

private theorem negInv_no_pending_fence_pe {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) {r : Fin 4} (h12 : ns.mPC r ≤ 12)
    {mem1 : DistState} {occ : Occurrence} {x : Emission} (hact : x.actor = metaCta r) :
    ¬ PendingFence { mem := mem1, history := s.history ++ [occ], pending := s.pending } x := by
  rintro (⟨old, ho, _, _, _, _, _, hnbi, _⟩ | ⟨_, old, ho, hcov⟩)
  · have := negInv_no_blocking inv old ho; rw [this] at hnbi; cases hnbi
  · have hne := inv.noMetaPendAt12 r h12 old ho
    rw [hact] at hcov
    rcases inv.pendAll old ho with ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨s0, _, h1, _⟩ | ⟨s0, _, h1, _⟩
    · rw [h1] at hcov; simp [FenceCovers, metaCta, pushCta] at hcov
    · rw [h1] at hcov hne; simp [FenceCovers, metaCta] at hcov; exact hne (by congr 1; exact Fin.ext hcov.1)
    · rw [h1] at hcov hne; simp [FenceCovers, metaCta] at hcov; exact hne (by congr 1; exact Fin.ext hcov.1)
    · rw [h1] at hcov hne; simp [FenceCovers, metaCta] at hcov; exact hne (by congr 1; exact Fin.ext hcov.1)

private theorem count?_after_seg_eq {P : Type} {l : Launch P} {s : Config P} {m : DistState}
    {a : Agent} {R W : Set Addr} {c : Counter} {n : Nat}
    (hc : ∀ q, c ≠ .word q) (hval : Counter.value l.initialCount s.trace c = n) :
    ({ mem := m, history := s.history ++ [.segment a R W], pending := s.pending } : Machine).count? l.initialCount c = some n := by
  cases c with
  | word q => exact absurd rfl (hc q)
  | delivered _ | rendezvous _ | phase _ =>
    simp only [Machine.count?]
    have htr : ({ mem := m, history := s.history ++ [.segment a R W], pending := s.pending } : Machine).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr, hval]

private theorem splitPut_inj {s0 d0 s1 d1 : Fin 4} (h : splitPut 0 s0 d0 = splitPut 0 s1 d1) :
    s0 = s1 ∧ d0 = d1 := by
  have := congrArg Transfer.dst h
  simp only [splitPut, List.cons.injEq, and_true, recvSplitsCell, Addr.mk.injEq, Space.global.injEq] at this
  exact ⟨Fin.ext (by omega), Fin.ext this.1⟩

private theorem offsetPut_inj {s0 d0 s1 d1 : Fin 4} (h : offsetPut 0 s0 d0 = offsetPut 0 s1 d1) :
    s0 = s1 ∧ d0 = d1 := by
  have := congrArg Transfer.dst h
  simp only [offsetPut, List.cons.injEq, and_true, recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at this
  exact ⟨Fin.ext (by omega), Fin.ext this.1⟩

private theorem splitPut_ne_offsetPut (s0 d0 s1 d1 : Fin 4) : splitPut 0 s0 d0 ≠ offsetPut 0 s1 d1 := by
  intro h; have := congrArg Transfer.dst h; simp [splitPut, offsetPut, recvSplitsCell, recvOffsetsCell] at this

private theorem dataPut03_ne_fwdPut03 : dataPut 0 negParams 0 3 ≠ fwdPut 0 negParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [negParams_dataPut_0_3, negParams_fwdPut_0_3, relayCell, recvCell] at this

private theorem splitPut_ne_data03 (s0 d0 : Fin 4) : splitPut 0 s0 d0 ≠ dataPut 0 negParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [splitPut, negParams_dataPut_0_3, recvSplitsCell, relayCell] at this

private theorem offsetPut_ne_data03 (s0 d0 : Fin 4) : offsetPut 0 s0 d0 ≠ dataPut 0 negParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [offsetPut, negParams_dataPut_0_3, recvOffsetsCell, relayCell] at this

private theorem splitPut_ne_fwd03 (s0 d0 : Fin 4) : splitPut 0 s0 d0 ≠ fwdPut 0 negParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [splitPut, negParams_fwdPut_0_3, recvSplitsCell, recvCell] at this

private theorem offsetPut_ne_fwd03 (s0 d0 : Fin 4) : offsetPut 0 s0 d0 ≠ fwdPut 0 negParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [offsetPut, negParams_fwdPut_0_3, recvOffsetsCell, recvCell] at this

private theorem metaPlan_step_at (flags : FwdFlags) (r : Fin 4) {pc : Nat} (hlt : pc < 56) :
    (planOf 1 flags negParams (metaCta r))[pc]? = some (metaFlagStep flags negParams r 0 ⟨pc, by omega⟩) := by
  simp only [planOf, agentRole_metaCta, ↓reduceIte, metaPlan_getElem?, if_pos (show pc < 1 * 61 by omega)]
  have hdiv : pc / 61 = 0 := Nat.div_eq_of_lt (by omega)
  have hmod : pc % 61 = pc := Nat.mod_eq_of_lt (by omega)
  simp only [hdiv, hmod]

private theorem pushPlan_step_at (flags : FwdFlags) (r : Fin 4) {pc : Nat} (hlt : pc < 14) :
    (planOf 1 flags negParams (pushCta r))[pc]? = some (pushFlagStep flags negParams r 0 ⟨pc, by omega⟩) := by
  simp only [planOf, agentRole_pushCta, Bool.false_eq_true, ↓reduceIte, pushPlan_getElem?, if_pos (show pc < 1 * 27 by omega)]
  have hdiv : pc / 27 = 0 := Nat.div_eq_of_lt (by omega)
  have hmod : pc % 27 = pc := Nat.mod_eq_of_lt (by omega)
  simp only [hdiv, hmod]

/-- Generic builder for any `metaCta r` step (`pc < 56`) that does NOT change `pending` and does NOT
change tracked memory cells (`inSplits`, `input0`, `recvSplits03`, `relay2`, `recv3`, `sig` except via `sig'`). -/
private theorem negInv_meta_noPend {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hlt : ns.mPC r < 56) (hnotPut : ns.mPC r < 16 ∨ 24 ≤ ns.mPC r)
    (st : PlanStep) (hst : metaFlagStep flags negParams r 0 ⟨ns.mPC r, by omega⟩ = st)
    (mem1 mem2 : DistState) (ret : Option MemCell) (sig' : Fin 4 → Fin 12 → Nat)
    (hownSeg : st.seg.agent = metaCta r) (hact : st.emit.actor = metaCta r)
    (haccSeg : ∀ q ∈ st.seg.reads s.mem ∪ st.seg.writes s.mem, AccessibleAt isSymm (metaCta r) q ∧ ¬ InFlight s.trace q)
    (hrunSeg : st.seg.run s.mem = some mem1)
    (haccEmit : st.emit.event.AccessibleBy isSymm (metaCta r))
    (hfreeEmit : ∀ k q m, (k, q, m) ∈ st.emit.event.accesses → ¬ InFlight s.trace q)
    (hordEmit : ¬ PendingFence { mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit)
    (hfire : Fire (fwdLaunch 1 flags reach negParams w) { mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit mem2 s.pending ret)
    (hIn : ∀ r' d, mem2.cell (inSplitsCell r' d) = .of .nat (negParams.count r' d))
    (hI0 : mem2.cell (inputCell 0 0) = bf16Cell 9)
    (hRS03 : ns.metaDeliv 0 3 0 = false → mem2.cell (recvSplitsCell 0 3 0) = .of .nat 0)
    (hR2 : ns.dataDeliv = false → mem2.cell (relayCell 2 0) = bf16Cell 7)
    (hR3 : ns.fwdDeliv = false → mem2.cell (recvCell 3 0) = bf16Cell 7)
    (hSig : ∀ r' idx', mem2.cell (sigCellOf r' idx') = .of .nat (sig' r' idx'))
    (hbmp : ∀ b, st.emit.event.bump? = some b →
      (b.counter = peBar → flags.withOpenPeBar = true ∧ ns.mPC r = 12 ∧ b.op = .add ∧ b.amount = 1) ∧
      (∀ r', b.counter = gridBar r' → r' = r ∧ (ns.mPC r = 14 ∨ ns.mPC r = 44) ∧ b.op = .add ∧ b.amount = 1) ∧
      (∀ n, b.counter = intraBar n → n = nodeOf r ∧ ns.mPC r = 42 ∧ b.op = .add ∧ b.amount = 1) ∧
      (∀ r', b.counter ≠ .delivered (pushCta r')) ∧
      (∀ r', b.counter ≠ .delivered (metaCta r')))
    (hpeReq : flags.withOpenPeBar = true → ns.mPC r = 12 → st.emit.event.bump? = some ⟨peBar, .add, 1, .shmem .release⟩)
    (hgrReq : ns.mPC r = 14 ∨ ns.mPC r = 44 → st.emit.event.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
    (hinReq : ns.mPC r = 42 → st.emit.event.bump? = some ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩) :
    NegInv flags initSig reach w
      { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1), sig := sig' }
      { mem := mem2
        history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (metaCta r) st.emit]
        pending := s.pending
        pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } := by
  let l := fwdLaunch 1 flags reach negParams w
  let ns' : NegState := { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1), sig := sig' }
  have hplan := metaPlan_step_at flags r hlt
  have hreach := exec_turn (l := l) (init := negInitWithSig initSig) (s := s) (a := metaCta r)
    (pc := ns.mPC r) (st := st) (mem1 := mem1) (mem2 := mem2) (pend2 := s.pending) (ret := ret)
    inv.reachCfg (inv.pcM r) (by simp [l, fwdLaunch, hplan, hst]) (by simp [l, fwdLaunch, hplan, hst])
    hownSeg (by rw [hact]; exact agent_within_self _) haccSeg hrunSeg (by rw [hact]; exact haccEmit)
    hfreeEmit hordEmit hfire
  have htr : ({ mem := mem2, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (metaCta r) st.emit], pending := s.pending, pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } : Config Nat).trace =
      s.trace ++ [(st.emit.actor, st.emit.event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hpe_upd : ns'.peBarCnt flags.withOpenPeBar =
      ns.peBarCnt flags.withOpenPeBar + if flags.withOpenPeBar = true ∧ ns.mPC r = 12 then 1 else 0 := by
    unfold NegState.peBarCnt; dsimp [ns']
    cases flags.withOpenPeBar
    · simp
    · simp only [true_and, ↓reduceIte]; fin_cases r <;> (simp [Function.update_apply]; split_ifs <;> omega)
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' + if r' = r ∧ (ns.mPC r = 14 ∨ ns.mPC r = 44) then 1 else 0 := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']
    by_cases hr' : r' = r
    · subst hr'; simp [Function.update_self]; split_ifs <;> omega
    · simp [Function.update_of_ne hr', hr']
  have hintra_upd : ∀ n, ns'.intraBarCnt n = ns.intraBarCnt n + if n = nodeOf r ∧ ns.mPC r = 42 then 1 else 0 := fun n => by
    unfold NegState.intraBarCnt; dsimp [ns']
    fin_cases r <;> fin_cases n <;> simp [nodeOf, rankOf, Function.update_apply] <;> split_ifs <;> omega
  exact
    { reachCfg := hreach
      mBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.mBnd r']
      pBnd := inv.pBnd
      pcM := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [ns']
        · simp [ns', Function.update_of_ne (show metaCta r' ≠ metaCta r from fun h => hr' (metaCta_inj h)), Function.update_of_ne hr', inv.pcM r']
      pcP := fun r' => by simp [ns', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r')), inv.pcP r']
      memInSplits := hIn
      memInput0 := hI0
      memRecvSplits03 := hRS03
      memRelay2 := hR2
      memRecv3 := hR3
      memSig := hSig
      cntPe := by
        rw [htr, counter_val_append, inv.cntPe, hpe_upd]
        by_cases h12 : flags.withOpenPeBar = true ∧ ns.mPC r = 12
        · rw [if_pos h12, hpeReq h12.1 h12.2]; simp [SignalOp.apply]
        · rw [if_neg h12, Nat.add_zero]
          cases hb : st.emit.event.bump? with
          | none => rfl
          | some b =>
            simp only
            by_cases hc : b.counter = peBar
            · exfalso; have := (hbmp b hb).1 hc; exact h12 ⟨this.1, this.2.1⟩
            · rw [if_neg hc]
      cntGrid := fun r' => by
        rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']
        by_cases h14 : r' = r ∧ (ns.mPC r = 14 ∨ ns.mPC r = 44)
        · rw [if_pos h14, hgrReq h14.2]; simp [h14.1, SignalOp.apply]
        · rw [if_neg h14, Nat.add_zero]
          cases hb : st.emit.event.bump? with
          | none => rfl
          | some b =>
            simp only
            by_cases hc : b.counter = gridBar r'
            · exfalso; have := (hbmp b hb).2.1 r' hc; exact h14 ⟨this.1, this.2.1⟩
            · rw [if_neg hc]
      cntIntra := fun n => by
        rw [htr, counter_val_append, inv.cntIntra n, hintra_upd n]
        by_cases h42 : n = nodeOf r ∧ ns.mPC r = 42
        · rw [if_pos h42, hinReq h42.2]; simp [h42.1, SignalOp.apply]
        · rw [if_neg h42, Nat.add_zero]
          cases hb : st.emit.event.bump? with
          | none => rfl
          | some b =>
            simp only
            by_cases hc : b.counter = intraBar n
            · exfalso; have := (hbmp b hb).2.2.1 n hc; exact h42 ⟨this.1, this.2.1⟩
            · rw [if_neg hc]
      cntPushDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntPushDeliv r']
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.2.1 r')]
      cntFwdDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntFwdDeliv r']
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.2.2 r')]
      pendAll := inv.pendAll
      hasData03 := inv.hasData03
      uniqData03 := inv.uniqData03
      hasFwd03 := inv.hasFwd03
      uniqFwd03 := inv.uniqFwd03
      hasMeta := fun s0 d0 k0 hlt' hd => inv.hasMeta s0 d0 k0 (by
        dsimp [ns'] at hlt'; by_cases hs : s0 = r
        · subst hs; simp only [Function.update_self] at hlt'; have := d0.isLt; have := k0.isLt; omega
        · simpa [Function.update_of_ne hs] using hlt') hd
      uniqMeta := inv.uniqMeta
      noMetaDelivBefore := fun s0 d0 k0 hle => inv.noMetaDelivBefore s0 d0 k0 (by
        dsimp [ns'] at hle; by_cases hs : s0 = r
        · subst hs; simp only [Function.update_self] at hle; omega
        · simpa [Function.update_of_ne hs] using hle)
      noMetaPendBefore := fun o ho s0 d0 k0 htr' => by
        have := inv.noMetaPendBefore o ho s0 d0 k0 htr'
        dsimp [ns']; by_cases hs : s0 = r
        · subst hs; simp only [Function.update_self]; omega
        · simpa [Function.update_of_ne hs] using this
      noMetaPendAt12 := fun r' hle => inv.noMetaPendAt12 r' (by
        dsimp [ns'] at hle; by_cases hr' : r' = r
        · subst hr'; simp only [Function.update_self] at hle; omega
        · simpa [Function.update_of_ne hr'] using hle) }

/-- Generic builder for any `pushCta r` step (`pc < 14`) that does NOT change `pending` and does NOT
change tracked memory cells (except `sig'`). -/
private theorem negInv_push_noPend {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hlt : ns.pPC r < 14)
    (st : PlanStep) (hst : pushFlagStep flags negParams r 0 ⟨ns.pPC r, by omega⟩ = st)
    (mem2 : DistState) (ret : Option MemCell) (sig' : Fin 4 → Fin 12 → Nat)
    (hownSeg : st.seg.agent = pushCta r) (hact : st.emit.actor = pushCta r)
    (haccSeg : ∀ q ∈ st.seg.reads s.mem ∪ st.seg.writes s.mem, AccessibleAt isSymm (pushCta r) q ∧ ¬ InFlight s.trace q)
    (hrunSeg : st.seg.run s.mem = some s.mem)
    (haccEmit : st.emit.event.AccessibleBy isSymm (pushCta r))
    (hfreeEmit : ∀ k q m, (k, q, m) ∈ st.emit.event.accesses → ¬ InFlight s.trace q)
    (hordEmit : ¬ PendingFence { mem := s.mem, history := s.history ++ [.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit)
    (hfire : Fire (fwdLaunch 1 flags reach negParams w) { mem := s.mem, history := s.history ++ [.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit mem2 s.pending ret)
    (hIn : ∀ r' d, mem2.cell (inSplitsCell r' d) = .of .nat (negParams.count r' d))
    (hI0 : mem2.cell (inputCell 0 0) = bf16Cell 9)
    (hRS03 : ns.metaDeliv 0 3 0 = false → mem2.cell (recvSplitsCell 0 3 0) = .of .nat 0)
    (hR2 : ns.dataDeliv = false → mem2.cell (relayCell 2 0) = bf16Cell 7)
    (hR3 : ns.fwdDeliv = false → mem2.cell (recvCell 3 0) = bf16Cell 7)
    (hSig : ∀ r' idx', mem2.cell (sigCellOf r' idx') = .of .nat (sig' r' idx'))
    (hbmp : ∀ b, st.emit.event.bump? = some b →
      b.counter ≠ peBar ∧
      (∀ r', b.counter = gridBar r' → r' = r ∧ (ns.pPC r = 0 ∨ ns.pPC r = 12) ∧ b.op = .add ∧ b.amount = 1) ∧
      (∀ n, b.counter ≠ intraBar n) ∧
      (∀ r', b.counter ≠ .delivered (pushCta r')) ∧
      (∀ r', b.counter ≠ .delivered (metaCta r')))
    (hgrReq : ns.pPC r = 0 ∨ ns.pPC r = 12 → st.emit.event.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩) :
    NegInv flags initSig reach w
      { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1), sig := sig' }
      { mem := mem2
        history := s.history ++ [.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (pushCta r) st.emit]
        pending := s.pending
        pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) } := by
  let l := fwdLaunch 1 flags reach negParams w
  let ns' : NegState := { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1), sig := sig' }
  have hplan := pushPlan_step_at flags r hlt
  have hreach := exec_turn (l := l) (init := negInitWithSig initSig) (s := s) (a := pushCta r)
    (pc := ns.pPC r) (st := st) (mem1 := s.mem) (mem2 := mem2) (pend2 := s.pending) (ret := ret)
    inv.reachCfg (inv.pcP r) (by simp [l, fwdLaunch, hplan, hst]) (by simp [l, fwdLaunch, hplan, hst])
    hownSeg (by rw [hact]; exact agent_within_self _) haccSeg hrunSeg (by rw [hact]; exact haccEmit)
    hfreeEmit hordEmit hfire
  have htr : ({ mem := mem2, history := s.history ++ [.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (pushCta r) st.emit], pending := s.pending, pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) } : Config Nat).trace =
      s.trace ++ [(st.emit.actor, st.emit.event)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' + if r' = r ∧ (ns.pPC r = 0 ∨ ns.pPC r = 12) then 1 else 0 := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']
    by_cases hr' : r' = r
    · subst hr'; simp [Function.update_self]; split_ifs <;> omega
    · simp [Function.update_of_ne hr', hr']
  exact
    { reachCfg := hreach
      mBnd := inv.mBnd
      pBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.pBnd r']
      pcM := fun r' => by simp [ns', Function.update_of_ne (metaCta_ne_pushCta r' r), inv.pcM r']
      pcP := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [ns']
        · simp [ns', Function.update_of_ne (show pushCta r' ≠ pushCta r from fun h => hr' (pushCta_inj h)), Function.update_of_ne hr', inv.pcP r']
      memInSplits := hIn
      memInput0 := hI0
      memRecvSplits03 := hRS03
      memRelay2 := hR2
      memRecv3 := hR3
      memSig := hSig
      cntPe := by
        rw [htr, counter_val_append, inv.cntPe]
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg (hbmp b hb).1, ns', NegState.peBarCnt]
      cntGrid := fun r' => by
        rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']
        by_cases h0 : r' = r ∧ (ns.pPC r = 0 ∨ ns.pPC r = 12)
        · rw [if_pos h0, hgrReq h0.2]; simp [h0.1, SignalOp.apply]
        · rw [if_neg h0, Nat.add_zero]
          cases hb : st.emit.event.bump? with
          | none => rfl
          | some b =>
            simp only
            by_cases hc : b.counter = gridBar r'
            · exfalso; have := (hbmp b hb).2.1 r' hc; exact h0 ⟨this.1, this.2.1⟩
            · rw [if_neg hc]
      cntIntra := fun n => by
        rw [htr, counter_val_append, inv.cntIntra n]
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.1 n), ns', NegState.intraBarCnt]
      cntPushDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntPushDeliv r']
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.2.1 r')]
      cntFwdDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntFwdDeliv r']
        cases hb : st.emit.event.bump? with
        | none => rfl
        | some b => simp only [if_neg ((hbmp b hb).2.2.2.2 r')]
      pendAll := inv.pendAll
      hasData03 := inv.hasData03
      uniqData03 := inv.uniqData03
      hasFwd03 := inv.hasFwd03
      uniqFwd03 := inv.uniqFwd03
      hasMeta := inv.hasMeta
      uniqMeta := inv.uniqMeta
      noMetaDelivBefore := inv.noMetaDelivBefore
      noMetaPendBefore := inv.noMetaPendBefore
      noMetaPendAt12 := inv.noMetaPendAt12 }

/-! ### Targeted step helpers (one concise lemma per protocol operation) -/

/-- Step `metaCta r` through C8 zeroing `0..11` (all 12 words in one lemma!). -/
private theorem stepMeta_c8Zero1 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (idx : Fin 12) (hpc : ns.mPC r = idx.val) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r (ns.mPC r + 1)
        sig := if flags.withC8Zero then Function.update ns.sig r (Function.update (ns.sig r) idx 0) else ns.sig } s' := by
  have hlt : ns.mPC r < 56 := by have := idx.isLt; omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .c8Zero idx := by
    unfold metaStepKind; rw [dif_pos (by dsimp only; have := idx.isLt; omega)]; congr 1; exact Fin.ext (by simp [hpc])
  by_cases hc8 : flags.withC8Zero
  · let b : Bump := ⟨.word (sigCellOf r idx), .set, 0, .shmem .release⟩
    let m2 := bumpMem w s.mem b 0
    have hm2 : ∀ q, m2.cell q = if q = sigCellOf r idx then .of .nat 0 else s.mem.cell q := fun q => by
      by_cases hq : q = sigCellOf r idx
      · subst hq; dsimp only [m2, bumpMem, b]; simp [SignalOp.apply, w.read_same]
      · rw [if_neg hq]; exact w.read_other _ _ _ _ hq
    refine ⟨_, negInv_meta_noPend inv r hlt (Or.inl (by omega)) (mkStep (metaCta r) (.bump b))
      (by unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_pos hc8]) s.mem m2 none _ rfl rfl
      (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
      (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [AccessibleAt, sigCellOf_space]; exact ⟨trivial, Or.inr (sigCellOf_symm r idx)⟩)
      (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact negInv_not_inFlight_sig inv r idx)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
      (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) b 0 (fun h => by simp [b] at h)))
      (fun r' d => by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])))]; exact inv.memInSplits r' d)
      (by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [inputCell]) (by simp [inputCell]) (by simp [inputCell])))]; exact inv.memInput0)
      (fun h => by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [recvSplitsCell]) (by simp [recvSplitsCell]) (by simp [recvSplitsCell])))]; exact inv.memRecvSplits03 h)
      (fun h => by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [relayCell]) (by simp [relayCell]) (by simp [relayCell])))]; exact inv.memRelay2 h)
      (fun h => by rw [hm2, if_neg (Ne.symm (sigCell_region_ne (by simp [recvCell]) (by simp [recvCell]) (by simp [recvCell])))]; exact inv.memRecv3 h)
      (fun r' idx' => by
        rw [hm2, if_pos hc8]
        by_cases hEq : sigCellOf r' idx' = sigCellOf r idx
        · obtain ⟨rfl, rfl⟩ := sigCellOf_inj hEq; simp
        · rw [if_neg hEq]; by_cases hr' : r' = r
          · subst hr'; simp [Function.update_self, Function.update_of_ne (show idx' ≠ idx from fun h => hEq (by rw [h])), inv.memSig r' idx']
          · simp [Function.update_of_ne hr', inv.memSig r' idx'])
      (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; refine ⟨by simp [peBar], fun _ h => by simp [gridBar] at h, fun _ h => by simp [intraBar] at h, fun _ => by simp, fun _ => by simp⟩)
      (fun _ h12 => by omega) (fun h14 => by omega) (fun h42 => by omega)⟩
  · refine ⟨_, negInv_meta_noPend inv r hlt (Or.inl (by omega)) (mkStep (metaCta r) (.fence .plain))
      (by unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_neg hc8]) s.mem s.mem none _ rfl rfl
      (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdLaunch 1 flags reach negParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) .plain))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3
      (fun r' idx' => by rw [if_neg hc8]; exact inv.memSig r' idx')
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun _ h12 => by omega) (fun h14 => by omega) (fun h42 => by omega)⟩

/-- Step `metaCta r` through all 12 C8 zeroing steps `0 → 12`. -/
private theorem stepMeta_c8ZeroAll {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 0) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r 12
        sig := if flags.withC8Zero then Function.update ns.sig r (fun _ => 0) else ns.sig } s' := by
  have go : ∀ (k : Nat) (hk : k ≤ 12),
      ∃ s', NegInv flags initSig reach w
        { ns with
          mPC := Function.update ns.mPC r k
          sig := if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k then 0 else ns.sig r i) else ns.sig } s' := by
    intro k
    induction k with
    | zero =>
      intro _; refine ⟨s, ?_⟩
      have h1 : Function.update ns.mPC r 0 = ns.mPC := by ext r'; by_cases h : r' = r <;> simp [Function.update_apply, h, hpc]
      have h2 : (if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < 0 then 0 else ns.sig r i) else ns.sig) = ns.sig := by
        split_ifs
        · ext r' i; by_cases h : r' = r <;> simp [Function.update_apply, h]
        · rfl
      rw [h1, h2]; exact inv
    | succ k ih =>
      intro hk
      obtain ⟨sk, invk⟩ := ih (by omega)
      obtain ⟨sk', invk'⟩ := stepMeta_c8Zero1 invk r ⟨k, by omega⟩ (by simp)
      refine ⟨sk', ?_⟩
      have hm : Function.update (Function.update ns.mPC r k) r (Function.update ns.mPC r k r + 1) = Function.update ns.mPC r (k + 1) := by
        ext r'; by_cases h : r' = r <;> simp [Function.update_apply, h]
      have hsig : (if flags.withC8Zero then
          Function.update (if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k then 0 else ns.sig r i) else ns.sig) r
            (Function.update ((if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k then 0 else ns.sig r i) else ns.sig) r) ⟨k, by omega⟩ 0)
        else if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k then 0 else ns.sig r i) else ns.sig) =
        if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < k + 1 then 0 else ns.sig r i) else ns.sig := by
        cases flags.withC8Zero
        · rfl
        · simp only [↓reduceIte]; ext r' i; by_cases hr' : r' = r
          · subst hr'; simp only [Function.update_self]; by_cases hi : i = ⟨k, by omega⟩
            · subst hi; simp
            · have hne : i.val ≠ k := fun h => hi (Fin.ext h)
              simp only [Function.update_of_ne hi]
              by_cases hlt : i.val < k
              · simp [hlt, show i.val < k + 1 by omega]
              · simp [hlt, show ¬ (i.val < k + 1) by omega]
          · simp [Function.update_of_ne hr']
      simpa [hm, hsig] using invk'
  obtain ⟨s', inv'⟩ := go 12 (le_refl 12)
  have hsig : (if flags.withC8Zero then Function.update ns.sig r (fun i => if i.val < 12 then 0 else ns.sig r i) else ns.sig) =
      if flags.withC8Zero then Function.update ns.sig r (fun _ => 0) else ns.sig := by
    cases flags.withC8Zero
    · rfl
    · simp only [↓reduceIte]; ext r' i; by_cases h : r' = r <;> simp [Function.update_apply, h, i.isLt]
  exact ⟨s', hsig ▸ inv'⟩

/-- Step `metaCta r` at `pc = 12` (`peOpenBump`) or `13` (`peOpenWait`). -/
private theorem stepMeta_peOpenBump {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 12) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 13 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .peOpenBump := by simp [metaStepKind, hpc]
  by_cases ho : flags.withOpenPeBar
  · let b : Bump := ⟨peBar, .add, 1, .shmem .release⟩
    refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                      (mkStep (metaCta r) (.bump b)) (by unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_pos ho]) s.mem s.mem none ns.sig rfl rfl
                      (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                      (by intro _ _ _ hacc; simp [mkStep, b, peBar, Event.accesses, Bump.accesses] at hacc)
                      (by intro _ _ _ hacc; simp [mkStep, b, peBar, Event.accesses, Bump.accesses] at hacc)
                      (negInv_no_pending_fence_pe inv (by omega) rfl)
                      (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
                      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                      (metaCta r) b (ns.peBarCnt flags.withOpenPeBar)
                      (fun _ => count?_after_seg_eq (fun _ h => by simp [b, peBar] at h) inv.cntPe)))
                      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                      (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; exact ⟨fun _ => ⟨ho, hpc, rfl, rfl⟩, fun _ h => by simp [peBar, gridBar] at h; omega, fun _ h => by simp [peBar, intraBar] at h; omega, fun _ => by simp [peBar], fun _ => by simp [peBar]⟩)
                      (fun _ _ => by simp [mkStep, Event.bump?, b]) (fun h => by omega) (fun h => by omega)⟩
  · refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                      (mkStep (metaCta r) (.fence .plain)) (by unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_neg ho]) s.mem s.mem none ns.sig rfl rfl
                      (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
                      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
                      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdLaunch 1 flags reach negParams w)
                      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) .plain))
                      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                      (fun h _ => absurd h ho) (fun h => by omega) (fun h => by omega)⟩

private theorem stepMeta_peOpenWait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 13) (hcnt : flags.withOpenPeBar = true → 4 ≤ ns.peBarCnt true) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 14 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .peOpenWait := by simp [metaStepKind, hpc]
  by_cases ho : flags.withOpenPeBar
  · refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                      (mkStep (metaCta r) (.wait peBar .ge 4 (.shmem .acquire))) (by unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_pos ho])
                      s.mem s.mem none ns.sig rfl rfl (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                      (by intro _ _ _ hacc; simp [mkStep, peBar, Event.accesses] at hacc)
                      (by intro _ _ _ hacc; simp [mkStep, peBar, Event.accesses] at hacc)
                      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                      (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
                      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                      (metaCta r) peBar .ge 4 (.shmem .acquire) (ns.peBarCnt flags.withOpenPeBar)
                      (count?_after_seg_eq (fun _ h => by simp [peBar] at h) inv.cntPe) (by simp [Cmp.holds, ho, hcnt ho])))
                      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                      (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩
  · refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                      (mkStep (metaCta r) (.fence .plain)) (by unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_neg ho])
                      s.mem s.mem none ns.sig rfl rfl (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
                      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
                      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdLaunch 1 flags reach negParams w)
                      (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) .plain))
                      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                      (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

/-- Step `metaCta r` at `pc = 14` (`buildMetaGr1Bump`). -/
private theorem stepMeta_buildGr1Bump {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 14) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 15 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .buildMetaGr1Bump := by simp [metaStepKind, hpc]
  let m1 := buildMetaState r s.mem
  have hm1_frame : ∀ q : Addr, q.region ≠ ("per_node_offsets" : RegionName) → q.region ≠ ("in_offsets" : RegionName) → m1.cell q = s.mem.cell q := fun q h1 h2 =>
    buildMetaState_frame r s.mem (by
      rintro ⟨d, rfl | rfl⟩
      · exact h1 rfl
      · exact h2 rfl)
  let b : Bump := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  refine ⟨_, by
    simpa [hpc] using (negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
      ⟨buildMetaSeg r, ⟨metaCta r, .bump b, .noValue⟩⟩ (by unfold metaFlagStep; rw [hmk]) m1 m1 none ns.sig rfl rfl
      (fun q hq => by
        simp only [buildMetaSeg, Set.mem_union, buildMetaReads, buildMetaWrites] at hq
        rcases hq with ⟨d, rfl⟩ | ⟨d, rfl | rfl⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell])⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell])⟩)
      rfl
      (by intro _ _ _ hacc; simp [b, gridBar, Event.accesses, Bump.accesses] at hacc)
      (by intro _ _ _ hacc; simp [b, gridBar, Event.accesses, Bump.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [b] at h))
      (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
        (s := { mem := m1, history := s.history ++ [.segment (metaCta r) (buildMetaReads r) (buildMetaWrites r)], pending := s.pending })
        (metaCta r) b (ns.gridBarCnt r)
        (fun _ => count?_after_seg_eq (fun _ h => by simp [b, gridBar] at h) (inv.cntGrid r)))
      (fun r' d => by rw [hm1_frame _ (by simp [inSplitsCell]) (by simp [inSplitsCell])]; exact inv.memInSplits r' d)
      (by rw [hm1_frame _ (by simp [inputCell]) (by simp [inputCell])]; exact inv.memInput0)
      (fun h => by rw [hm1_frame _ (by simp [recvSplitsCell]) (by simp [recvSplitsCell])]; exact inv.memRecvSplits03 h)
      (fun h => by rw [hm1_frame _ (by simp [relayCell]) (by simp [relayCell])]; exact inv.memRelay2 h)
      (fun h => by rw [hm1_frame _ (by simp [recvCell]) (by simp [recvCell])]; exact inv.memRecv3 h)
      (fun r' idx' => by rw [hm1_frame _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]) (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]; exact inv.memSig r' idx')
      (fun b' hb => by simp [Event.bump?, b] at hb; subst hb; refine ⟨by simp [gridBar, peBar], fun r' h => by simp [gridBar] at h; exact ⟨Fin.ext (by omega), Or.inl hpc, rfl, rfl⟩, fun n h => by simp [gridBar, intraBar] at h; omega, fun _ => by simp [gridBar], fun _ => by simp [gridBar]⟩)
      (fun _ h => by omega) (fun _ => by simp [Event.bump?, b]) (fun h => by omega))⟩

/-- Step `metaCta r` at `pc = 15` (`gr1Wait`), `44` (`gr2Bump`), `45` (`gr2Wait`), `42` (`intraBarBump`), `43` (`intraBarWait`). -/
private theorem stepMeta_gr1Wait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 15) (hcnt : 2 ≤ ns.gridBarCnt r) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 16 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .gr1Wait := by simp [metaStepKind, hpc]
  refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inl (by omega))
                    (mkStep (metaCta r) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire))) (by unfold metaFlagStep; rw [hmk])
                    s.mem s.mem none ns.sig rfl rfl (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                    (metaCta r) (gridBar r) .ge 2 (.atomic .gpu .acquire) (ns.gridBarCnt r)
                    (count?_after_seg_eq (fun _ h => by simp [gridBar] at h) (inv.cntGrid r)) hcnt))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                    (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

/-- Step `pushCta r` at `pc = 0` (`gr1Bump`) or `1` (`gr1Wait`) or `12` (`gr2Bump`) or `13` (`gr2Wait`). -/
private theorem stepPush_gr1Bump {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.pPC r = 0) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r 1 } s' := by
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .gr1Bump := by simp [pushStepKind, hpc]
  let b : Bump := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  refine ⟨_, by simpa [hpc] using negInv_push_noPend inv r (by omega)
                    (mkStep (pushCta r) (.bump b)) (by unfold pushFlagStep; rw [hmk]) s.mem none ns.sig rfl rfl
                    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, b, gridBar, Event.accesses, Bump.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, b, gridBar, Event.accesses, Bump.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
                    (pushCta r) b (ns.gridBarCnt r)
                    (fun _ => count?_after_seg_eq (fun _ h => by simp [b, gridBar] at h) (inv.cntGrid r))))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; refine ⟨by simp [gridBar, peBar], fun r' h => by simp [gridBar] at h; exact ⟨Fin.ext (by omega), Or.inl hpc, rfl, rfl⟩, fun n h => by simp [gridBar, intraBar] at h; omega, fun _ => by simp [gridBar], fun _ => by simp [gridBar]⟩)
                    (fun _ => by simp [mkStep, Event.bump?, b])⟩

private theorem stepPush_gr1Wait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.pPC r = 1) (hcnt : 2 ≤ ns.gridBarCnt r) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r 2 } s' := by
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .gr1Wait := by simp [pushStepKind, hpc]
  refine ⟨_, by simpa [hpc] using negInv_push_noPend inv r (by omega)
                    (mkStep (pushCta r) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire))) (by unfold pushFlagStep; rw [hmk])
                    s.mem none ns.sig rfl rfl (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
                    (pushCta r) (gridBar r) .ge 2 (.atomic .gpu .acquire) (ns.gridBarCnt r)
                    (count?_after_seg_eq (fun _ h => by simp [gridBar] at h) (inv.cntGrid r)) hcnt))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                    (fun h => by omega)⟩

/-- Initiate `metaPut d kk` at `pc = 16 + 2*d + kk` (keeping it pending). -/
private theorem stepMeta_metaPut {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r d : Fin 4) (kk : Fin 2) (hpc : ns.mPC r = 16 + 2 * d.val + kk.val) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) } s' := by
  let l := fwdLaunch 1 flags reach negParams w
  have hlt : ns.mPC r < 56 := by have := d.isLt; have := kk.isLt; omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .metaPut d kk := by
    unfold metaStepKind
    rw [dif_neg (by dsimp only; omega), dif_pos (by dsimp only; have := d.isLt; have := kk.isLt; omega)]
    congr 1 <;> exact Fin.ext (by dsimp; have := kk.isLt; omega)
  let tr := if kk = 0 then splitPut 0 r d else offsetPut 0 r d
  have hst : metaFlagStep flags negParams r 0 ⟨ns.mPC r, by omega⟩ = mkStep (metaCta r) (.initiate tr) := by
    unfold metaFlagStep; rw [hmk]; dsimp [tr]; split_ifs <;> rfl
  have hplan := metaPlan_step_at flags r hlt
  let oNew : Outstanding := ⟨metaCta r, tr, (s.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩
  have hnbi : tr.nbi = true := by dsimp [tr]; split_ifs <;> rfl
  have hlen : tr.src.length = tr.dst.length := by dsimp [tr]; split_ifs <;> rfl
  have hreach := exec_turn (l := l) (init := negInitWithSig initSig) (s := s) (a := metaCta r)
    (pc := ns.mPC r) (st := mkStep (metaCta r) (.initiate tr)) (mem1 := s.mem) (mem2 := s.mem)
    (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcM r) (by simp [l, fwdLaunch, hplan, hst]) (by simp [l, fwdLaunch, hplan, hst])
    rfl (agent_within_self _) (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, hnbi] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, hnbi] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg, oNew, hnbi] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) tr hlen))
  have htr : ({ mem := s.mem, history := s.history ++ [.segment (metaCta r) ((mkStep (metaCta r) (.initiate tr)).seg.reads s.mem) ((mkStep (metaCta r) (.initiate tr)).seg.writes s.mem)] ++ [.issued (metaCta r) (mkStep (metaCta r) (.initiate tr)).emit], pending := oNew :: s.pending, pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } : Config Nat).trace =
      s.trace ++ [(metaCta r, .initiate tr)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?, mkStep]
  have hnotIn : ∀ o' ∈ s.pending, o'.transfer ≠ tr := fun o' ho' heq => by
    have := inv.noMetaPendBefore o' ho' r d kk heq; omega
  have hmdF : ns.metaDeliv r d kk = false := inv.noMetaDelivBefore r d kk (by omega)
  let ns' : NegState := { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) }
  have hpe_upd : ns'.peBarCnt flags.withOpenPeBar = ns.peBarCnt flags.withOpenPeBar := by
    have hd := d.isLt; have hk := kk.isLt
    unfold NegState.peBarCnt; dsimp [ns']; cases flags.withOpenPeBar
    · rfl
    · have hEq : ∀ r' : Fin 4, (12 < Function.update ns.mPC r (ns.mPC r + 1) r') ↔ 12 < ns.mPC r' := fun r' => by
        by_cases hr : r' = r <;> [subst hr; skip] <;> simp [Function.update_apply, *] <;> omega
      simp only [hEq]
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    have hd := d.isLt; have hk := kk.isLt
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, hpc, *] <;> split_ifs <;> omega
  have hintra_upd : ∀ n, ns'.intraBarCnt n = ns.intraBarCnt n := fun n => by
    have hd := d.isLt; have hk := kk.isLt
    unfold NegState.intraBarCnt; dsimp [ns']
    have hEq : ∀ r' : Fin 4, (42 < Function.update ns.mPC r (ns.mPC r + 1) r') ↔ 42 < ns.mPC r' := fun r' => by
      by_cases hr : r' = r <;> [subst hr; skip] <;> simp [Function.update_apply, *] <;> omega
    simp only [hEq]
  refine ⟨_,
    { reachCfg := hreach
      mBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.mBnd r']
      pBnd := inv.pBnd
      pcM := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [ns']
        · simp [ns', Function.update_of_ne (show metaCta r' ≠ metaCta r from fun h => hr' (metaCta_inj h)), Function.update_of_ne hr', inv.pcM r']
      pcP := fun r' => by simp [ns', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r')), inv.pcP r']
      memInSplits := inv.memInSplits
      memInput0 := inv.memInput0
      memRecvSplits03 := inv.memRecvSplits03
      memRelay2 := inv.memRelay2
      memRecv3 := inv.memRecv3
      memSig := inv.memSig
      cntPe := by rw [htr, counter_val_append, inv.cntPe, hpe_upd]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']; rfl
      cntIntra := fun n => by rw [htr, counter_val_append, inv.cntIntra n, hintra_upd n]; rfl
      cntPushDeliv := fun r' => by rw [htr, counter_val_append, inv.cntPushDeliv r']; rfl
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; rfl
      pendAll := fun o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · fin_cases kk
          · right; right; left; exact ⟨r, d, rfl, by simp [oNew, tr], rfl, hmdF⟩
          · right; right; right; exact ⟨r, d, rfl, by simp [oNew, tr], rfl, hmdF⟩
        · exact inv.pendAll o ho
      hasData03 := fun h1 h2 => let ⟨o, ho, rest⟩ := inv.hasData03 h1 h2; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqData03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exfalso; dsimp [oNew, tr] at htr'; split_ifs at htr'
          · exact splitPut_ne_data03 r d htr'
          · exact offsetPut_ne_data03 r d htr'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · dsimp [oNew, tr]; split_ifs
            · exact splitPut_ne_data03 r d
            · exact offsetPut_ne_data03 r d
          · exact inv.uniqData03 xs o post htail htr' o' ho'
      hasFwd03 := fun h1 h2 => let ⟨o, ho, rest⟩ := inv.hasFwd03 h1 h2; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqFwd03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exfalso; dsimp [oNew, tr] at htr'; split_ifs at htr'
          · exact splitPut_ne_fwd03 r d htr'
          · exact offsetPut_ne_fwd03 r d htr'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · dsimp [oNew, tr]; split_ifs
            · exact splitPut_ne_fwd03 r d
            · exact offsetPut_ne_fwd03 r d
          · exact inv.uniqFwd03 xs o post htail htr' o' ho'
      hasMeta := fun s0 d0 k0 hlt' hd => by
        dsimp [ns'] at hlt'; by_cases hEq : s0 = r ∧ d0 = d ∧ k0 = kk
        · rcases hEq with ⟨rfl, rfl, rfl⟩; exact ⟨oNew, List.mem_cons_self, rfl, rfl, rfl⟩
        · have hlt0 : 16 + 2 * d0.val + k0.val < ns.mPC s0 := by
            by_cases hs : s0 = r
            · subst hs; simp only [Function.update_self] at hlt'
              by_contra hge; have heqN : 16 + 2 * d0.val + k0.val = 16 + 2 * d.val + kk.val := by omega
              have hdEq : d0 = d := Fin.ext (by have := k0.isLt; have := kk.isLt; omega)
              have hkEq : k0 = kk := Fin.ext (by omega)
              exact hEq ⟨rfl, hdEq, hkEq⟩
            · simpa [Function.update_of_ne hs] using hlt'
          obtain ⟨o, ho, rest⟩ := inv.hasMeta s0 d0 k0 hlt0 hd
          exact ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqMeta := fun pre o post s0 d0 k0 hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, rfl⟩ := hp
          rw [← htr']; exact hnotIn o' ho'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · intro hEq; exact hnotIn o (by rw [htail]; simp) (htr'.trans hEq.symm)
          · exact inv.uniqMeta xs o post s0 d0 k0 htail htr' o' ho'
      noMetaDelivBefore := fun s0 d0 k0 hle => inv.noMetaDelivBefore s0 d0 k0 (by
        dsimp [ns'] at hle; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] at hle <;> omega)
      noMetaPendBefore := fun o ho s0 d0 k0 htr' => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · dsimp [oNew, tr] at htr'; dsimp [ns']
          fin_cases kk <;> fin_cases k0
          · obtain ⟨rfl, rfl⟩ := splitPut_inj htr'; simp [hpc]
          · exact absurd htr' (splitPut_ne_offsetPut r d s0 d0)
          · exact absurd htr'.symm (splitPut_ne_offsetPut s0 d0 r d)
          · obtain ⟨rfl, rfl⟩ := offsetPut_inj htr'; simp [hpc]
        · have := inv.noMetaPendBefore o ho s0 d0 k0 htr'
          dsimp [ns']; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] <;> omega
      noMetaPendAt12 := fun r' hle o ho => by
        have hle0 : ns.mPC r' ≤ 12 := by
          dsimp [ns'] at hle; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, *] at hle <;> omega
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · intro heq; have := metaCta_inj heq; subst this; omega
        · exact inv.noMetaPendAt12 r' hle0 o ho }⟩

/-- Deliver a pending `metaPut` (`splitPut 0 s0 d0` or `offsetPut 0 s0 d0`), setting `metaDeliv s0 d0 kk := true`
and incrementing `sig d0 ⟨2*s0 + kk⟩`. -/
private theorem deliverMeta {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (s0 d0 : Fin 4) (kk : Fin 2)
    (hinit : 16 + 2 * d0.val + kk.val < ns.mPC s0) (hnot : ns.metaDeliv s0 d0 kk = false) :
    let idx12 : Fin 12 := ⟨s0.val * 2 + kk.val, by have := s0.isLt; have := kk.isLt; omega⟩
    ∃ s', NegInv flags initSig reach w
      { ns with
        metaDeliv := fun s' d' k' => if s' = s0 ∧ d' = d0 ∧ k' = kk then true else ns.metaDeliv s' d' k'
        sig := Function.update ns.sig d0 (Function.update (ns.sig d0) idx12 (ns.sig d0 idx12 + 1)) } s' ∧
      s'.history = s.history ++ [.delivered (metaCta s0) (if kk = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) s'.history.length] ∨
      ∃ st0, NegInv flags initSig reach w
        { ns with
          metaDeliv := fun s' d' k' => if s' = s0 ∧ d' = d0 ∧ k' = kk then true else ns.metaDeliv s' d' k'
          sig := Function.update ns.sig d0 (Function.update (ns.sig d0) idx12 (ns.sig d0 idx12 + 1)) } s' ∧
        s'.history = s.history ++ [.delivered (metaCta s0) (if kk = 0 then splitPut 0 s0 d0 else offsetPut 0 s0 d0) st0] := by
  intro idx12
  let l := fwdLaunch 1 flags reach negParams w
  obtain ⟨o, ho, hown, htrO, hvals⟩ := inv.hasMeta s0 d0 kk hinit hnot
  obtain ⟨pre, post, hpend⟩ := List.append_of_mem ho
  let b : Bump := ⟨.word (metaSigCell d0 s0 kk), .add, 1, .shmem .release⟩
  have hcomp : o.transfer.completion = some b := by rw [htrO]; fin_cases kk <;> rfl
  have hsc : sigCellOf d0 idx12 = metaSigCell d0 s0 kk := sigCellOf_meta d0 s0 kk
  have hcnt : s.count? l.initialCount b.counter = some (ns.sig d0 idx12) := by
    simp only [Machine.count?, b, ← hsc, inv.memSig d0 idx12]; rfl
  have hord : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o := fun prior hpr hfb => by
    have hnbi := negInv_no_blocking inv prior (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at hpr ⊢; tauto)
    exact Bool.noConfusion (hnbi.symm.trans hfb.1)
  have hdisj : ∀ q, b.counter = .word q → q ∉ o.transfer.dst := fun q hq hmem => by
    simp only [b, Counter.word.injEq] at hq; subst hq; rw [htrO] at hmem
    fin_cases kk <;> simp [splitPut, offsetPut, metaSigCell, recvSplitsCell, recvOffsetsCell] at hmem
  have hacc : (Event.complete o.transfer).AccessibleBy isSymm o.owner := by
    intro _ q _ hacc; rw [hown]; rw [htrO] at hacc
    fin_cases kk <;> simp [Event.accesses, Bump.accesses, splitPut, offsetPut] at hacc <;>
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
      first | exact ⟨trivial, Or.inl rfl⟩ | exact ⟨trivial, Or.inr (by simp [recvSplitsCell, recvOffsetsCell, metaSigCell, isSymm])⟩
  have hfree : ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → ∀ other ∈ pre ++ post, q ∉ other.transfer.dst := by
    intro _ q _ hacc other hoth hmem
    have hothIn : other ∈ s.pending := by rw [hpend]; simp only [List.mem_append, List.mem_cons] at hoth ⊢; tauto
    have huniq := inv.uniqMeta pre o post s0 d0 kk hpend htrO other hoth
    rw [htrO] at hacc
    rcases inv.pendAll other hothIn with ⟨_, htr', _⟩ | ⟨_, htr', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · rw [htr', negParams_dataPut_0_3] at hmem; simp at hmem; subst hmem
      fin_cases kk <;> simp [Event.accesses, Bump.accesses, splitPut, offsetPut, relayCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell, metaSigCell] at hacc
    · rw [htr', negParams_fwdPut_0_3] at hmem; simp at hmem; subst hmem
      fin_cases kk <;> simp [Event.accesses, Bump.accesses, splitPut, offsetPut, recvCell, recvSplitsCell, recvOffsetsCell, inSplitsCell, perNodeOffCell, metaSigCell] at hacc
    · rw [htr'] at hmem; simp [splitPut] at hmem; subst hmem
      fin_cases kk
      · simp [Event.accesses, Bump.accesses, splitPut, recvSplitsCell, inSplitsCell, metaSigCell] at hacc
        obtain ⟨rfl, rfl⟩ : d1 = d0 ∧ s1 = s0 := ⟨Fin.ext hacc.2.1.1, Fin.ext hacc.2.1.2⟩
        exact huniq (by simpa using htr')
      · simp [Event.accesses, Bump.accesses, offsetPut, recvSplitsCell, recvOffsetsCell, perNodeOffCell, metaSigCell] at hacc
    · rw [htr'] at hmem; simp [offsetPut] at hmem; subst hmem
      fin_cases kk
      · simp [Event.accesses, Bump.accesses, splitPut, recvOffsetsCell, recvSplitsCell, inSplitsCell, metaSigCell] at hacc
      · simp [Event.accesses, Bump.accesses, offsetPut, recvOffsetsCell, perNodeOffCell, metaSigCell] at hacc
        obtain ⟨rfl, rfl⟩ : d1 = d0 ∧ s1 = s0 := ⟨Fin.ext hacc.2.1.1, Fin.ext hacc.2.1.2⟩
        exact huniq (by simpa using htr')
  have hstep := step.deliver (l := l) (s := s) hpend hcomp (fun _ => hcnt) hord hdisj hacc hfree
  let m2 := deliverMemory w s.toMachine o b (ns.sig d0 idx12)
  let dstQ := if kk = 0 then recvSplitsCell 0 d0 s0 else recvOffsetsCell 0 d0 s0
  have hm2_other : ∀ q, q ≠ dstQ → q ≠ metaSigCell d0 s0 kk → m2.cell q = s.mem.cell q := fun q h1 h2 => by
    unfold m2 deliverMemory bumpMem
    have hdst : o.transfer.dst = [dstQ] := by rw [htrO]; fin_cases kk <;> rfl
    have hsrc : o.transfer.src.length = 1 := by rw [htrO]; fin_cases kk <;> rfl
    rw [hvals, hdst]
    cases hmap : o.transfer.src.map s.mem.cell with
    | nil => have := congrArg List.length hmap; simp [hsrc] at this
    | cons v vs =>
      simp only [Option.getD_none, List.zip_cons_cons, List.zip_nil_left, List.foldl_cons, List.foldl_nil, b]
      rw [w.read_other _ _ _ _ h2, w.read_other _ _ _ _ h1]
  have hm2_sig : m2.cell (metaSigCell d0 s0 kk) = .of .nat (ns.sig d0 idx12 + 1) := by
    unfold m2 deliverMemory bumpMem; simp [b, SignalOp.apply, w.read_same]
  let ns' : NegState :=
    { ns with
      metaDeliv := fun s' d' k' => if s' = s0 ∧ d' = d0 ∧ k' = kk then true else ns.metaDeliv s' d' k'
      sig := Function.update ns.sig d0 (Function.update (ns.sig d0) idx12 (ns.sig d0 idx12 + 1)) }
  have htr : ({ s with mem := m2, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      s.trace ++ [(o.owner, .complete o.transfer)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hneDst : ∀ q : Addr, q.region ≠ ("recv_splits" : RegionName) → q.region ≠ ("recv_offsets" : RegionName) → q ≠ dstQ := fun q h1 h2 heq => by
    subst heq; dsimp [dstQ] at h1 h2; split_ifs at h1 h2 <;> [exact h1 rfl; exact h2 rfl]
  refine ⟨{ s with mem := m2, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] },
    Or.inr ⟨o.start, ?_, by dsimp only; rw [hown, htrO]⟩⟩
  exact
    { reachCfg := reachable_step inv.reachCfg hstep
      mBnd := inv.mBnd
      pBnd := inv.pBnd
      pcM := inv.pcM
      pcP := inv.pcP
      memInSplits := fun r' d => by rw [hm2_other _ (hneDst _ (by simp [inSplitsCell]) (by simp [inSplitsCell])) (by intro h; have := congrArg Addr.region h; simp [inSplitsCell, metaSigCell] at this)]; exact inv.memInSplits r' d
      memInput0 := by rw [hm2_other _ (hneDst _ (by simp [inputCell]) (by simp [inputCell])) (by intro h; have := congrArg Addr.region h; simp [inputCell, metaSigCell] at this)]; exact inv.memInput0
      memRecvSplits03 := fun h => by
        dsimp [ns'] at h
        have hne : ¬ (0 = s0 ∧ 3 = d0 ∧ 0 = kk) := fun heq => by simp [heq] at h
        rw [if_neg hne] at h
        rw [hm2_other _ (by
          intro heq; dsimp [dstQ] at heq
          fin_cases kk
          · simp [recvSplitsCell] at heq; exact hne ⟨Fin.ext heq.2, Fin.ext heq.1, rfl⟩
          · simp [recvSplitsCell, recvOffsetsCell] at heq)
          (by intro heq; have := congrArg Addr.region heq; simp [recvSplitsCell, metaSigCell] at this)]
        exact inv.memRecvSplits03 h
      memRelay2 := fun h => by rw [hm2_other _ (hneDst _ (by simp [relayCell]) (by simp [relayCell])) (by intro heq; have := congrArg Addr.region heq; simp [relayCell, metaSigCell] at this)]; exact inv.memRelay2 h
      memRecv3 := fun h => by rw [hm2_other _ (hneDst _ (by simp [recvCell]) (by simp [recvCell])) (by intro heq; have := congrArg Addr.region heq; simp [recvCell, metaSigCell] at this)]; exact inv.memRecv3 h
      memSig := fun r' idx' => by
        dsimp [ns']
        by_cases hEq : sigCellOf r' idx' = metaSigCell d0 s0 kk
        · rw [← hsc] at hEq; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hEq; rw [hsc, hm2_sig]; simp
        · rw [hm2_other _ (hneDst _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]) (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])) hEq]
          by_cases hr' : r' = d0
          · subst hr'; simp only [Function.update_self]
            have hi : idx' ≠ idx12 := fun h => hEq (by rw [h, hsc])
            simp [Function.update_of_ne hi, inv.memSig r' idx']
          · simp [Function.update_of_ne hr', inv.memSig r' idx']
      cntPe := by rw [htr, counter_val_append, inv.cntPe]; simp [Event.bump?, hcomp, b, peBar]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r']; simp [Event.bump?, hcomp, b, gridBar]; rfl
      cntIntra := fun n => by rw [htr, counter_val_append, inv.cntIntra n]; simp [Event.bump?, hcomp, b, intraBar]; rfl
      cntPushDeliv := fun r' => by rw [htr, counter_val_append, inv.cntPushDeliv r']; simp [Event.bump?, hcomp, b]
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; simp [Event.bump?, hcomp, b]
      pendAll := fun o' ho' => by
        have hoIn : o' ∈ s.pending := by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto
        have hne := inv.uniqMeta pre o post s0 d0 kk hpend htrO o' ho'
        rcases inv.pendAll o' hoIn with h1 | h2 | ⟨s1, d1, hown1, htr1, hval1, hmd1⟩ | ⟨s1, d1, hown1, htr1, hval1, hmd1⟩
        · exact Or.inl h1
        · exact Or.inr (Or.inl h2)
        · right; right; left; refine ⟨s1, d1, hown1, htr1, hval1, ?_⟩
          dsimp [ns']; rw [if_neg (fun ⟨hs, hd, hk⟩ => by subst hs; subst hd; subst hk; exact hne (by simpa using htr1))]; exact hmd1
        · right; right; right; refine ⟨s1, d1, hown1, htr1, hval1, ?_⟩
          dsimp [ns']; rw [if_neg (fun ⟨hs, hd, hk⟩ => by subst hs; subst hd; subst hk; exact hne (by simpa using htr1))]; exact hmd1
      hasData03 := fun h1 h2 => by
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasData03 h1 h2
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exfalso; rw [htrO] at htr'; fin_cases kk
          · exact splitPut_ne_data03 s0 d0 htr'
          · exact offsetPut_ne_data03 s0 d0 htr'
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqData03 := fun pre' o' post' hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = dataPut 0 negParams 0 3)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = dataPut 0 negParams 0 3)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = dataPut 0 negParams 0 3
            · obtain ⟨x, hx, hxt⟩ := hex
              obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = dataPut 0 negParams 0 3)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqData03 p1 x p2 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1
          rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = dataPut 0 negParams 0 3)) = 0 := by
          rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      hasFwd03 := fun h1 h2 => by
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasFwd03 h1 h2
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exfalso; rw [htrO] at htr'; fin_cases kk
          · exact splitPut_ne_fwd03 s0 d0 htr'
          · exact offsetPut_ne_fwd03 s0 d0 htr'
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqFwd03 := fun pre' o' post' hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = fwdPut 0 negParams 0 3)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = fwdPut 0 negParams 0 3)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = fwdPut 0 negParams 0 3
            · obtain ⟨x, hx, hxt⟩ := hex
              obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = fwdPut 0 negParams 0 3)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqFwd03 p1 x p2 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1
          rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = fwdPut 0 negParams 0 3)) = 0 := by
          rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      hasMeta := fun s1 d1 k1 hlt1 hd1 => by
        dsimp [ns'] at hd1
        have hne : ¬ (s1 = s0 ∧ d1 = d0 ∧ k1 = kk) := fun h => by simp [h] at hd1
        rw [if_neg hne] at hd1
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasMeta s1 d1 k1 hlt1 hd1
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exfalso; rw [htrO] at htr'
          fin_cases kk <;> fin_cases k1
          · obtain ⟨rfl, rfl⟩ := splitPut_inj htr'; exact hne ⟨rfl, rfl, rfl⟩
          · exact splitPut_ne_offsetPut s0 d0 s1 d1 htr'
          · exact splitPut_ne_offsetPut s1 d1 s0 d0 htr'.symm
          · obtain ⟨rfl, rfl⟩ := offsetPut_inj htr'; exact hne ⟨rfl, rfl, rfl⟩
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqMeta := fun pre' o' post' s1 d1 k1 hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1
            · obtain ⟨x, hx, hxt⟩ := hex
              obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqMeta p1 x p2 s1 d1 k1 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1
          rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) = 0 := by
          rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      noMetaDelivBefore := fun s1 d1 k1 hle => by
        dsimp [ns'] at hle ⊢
        rw [if_neg (fun ⟨hs, hd, hk⟩ => by subst hs; subst hd; subst hk; omega)]
        exact inv.noMetaDelivBefore s1 d1 k1 hle
      noMetaPendBefore := fun o' ho' => inv.noMetaPendBefore o' (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto)
      noMetaPendAt12 := fun r' hle o' ho' => inv.noMetaPendAt12 r' hle o' (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto) }

/-- Step `metaCta r` through `metaPut` `16..23`, immediately delivering every transfer (so `s.pending` stays unchanged
and `metaDeliv r d k = true` for all `d, k`). -/
private theorem stepMeta_allMetaPutsDeliver {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 16) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r 24
        metaDeliv := fun s' d' k' => if s' = r then true else ns.metaDeliv s' d' k'
        sig := fun d' idx' =>
          if idx'.val < 8 ∧ idx'.val / 2 = r.val then ns.sig d' idx' + 1 else ns.sig d' idx' } s' := by
  have go1 : ∀ {ns0 s0} (inv0 : NegInv flags initSig reach w ns0 s0) (d : Fin 4) (kk : Fin 2),
      ns0.mPC r = 16 + 2 * d.val + kk.val →
      let idx12 : Fin 12 := ⟨r.val * 2 + kk.val, by have := r.isLt; have := kk.isLt; omega⟩
      ∃ s1, NegInv flags initSig reach w
        { ns0 with
          mPC := Function.update ns0.mPC r (ns0.mPC r + 1)
          metaDeliv := fun s' d' k' => if s' = r ∧ d' = d ∧ k' = kk then true else ns0.metaDeliv s' d' k'
          sig := Function.update ns0.sig d (Function.update (ns0.sig d) idx12 (ns0.sig d idx12 + 1)) } s1 := by
    intro ns0 s0 inv0 d kk h0 idx12
    obtain ⟨sm, invm⟩ := stepMeta_metaPut inv0 r d kk h0
    obtain ⟨s1, ⟨invs, _⟩ | ⟨_, invs, _⟩⟩ := deliverMeta invm r d kk (by simp [h0]) (inv0.noMetaDelivBefore r d kk (by omega))
    · exact ⟨s1, invs⟩
    · exact ⟨s1, invs⟩
  obtain ⟨s1, inv1⟩ := go1 inv 0 0 (by simpa using hpc)
  obtain ⟨s2, inv2⟩ := go1 inv1 0 1 (by simp [hpc])
  obtain ⟨s3, inv3⟩ := go1 inv2 1 0 (by simp [hpc])
  obtain ⟨s4, inv4⟩ := go1 inv3 1 1 (by simp [hpc])
  obtain ⟨s5, inv5⟩ := go1 inv4 2 0 (by simp [hpc])
  obtain ⟨s6, inv6⟩ := go1 inv5 2 1 (by simp [hpc])
  obtain ⟨s7, inv7⟩ := go1 inv6 3 0 (by simp [hpc])
  obtain ⟨s8, inv8⟩ := go1 inv7 3 1 (by simp [hpc])
  refine ⟨s8, ?_⟩
  convert inv8 using 1
  congr 1
  · ext r'; by_cases hr : r' = r <;> simp [Function.update_apply, hr, hpc]
  · ext d' idx'
    have hne : ∀ (a b : Fin 2), a ≠ b → (⟨r.val * 2 + a.val, by have := r.isLt; have := a.isLt; omega⟩ : Fin 12) ≠
        ⟨r.val * 2 + b.val, by have := r.isLt; have := b.isLt; omega⟩ := fun a b hab h =>
      hab (Fin.ext (by have := congrArg Fin.val h; dsimp at this; omega))
    fin_cases d' <;> (
      by_cases h1 : idx'.val = r.val * 2 + 1
      · have hidx : idx' = ⟨r.val * 2 + 1, by have := r.isLt; omega⟩ := Fin.ext h1
        have hlt8 : r.val * 2 + 1 < 8 := by have := r.isLt; omega
        have hdiv : (r.val * 2 + 1) / 2 = r.val := by omega
        rw [hidx]
        simp [Function.update_apply, hlt8, hdiv, Fin.ext_iff]
      · by_cases h0 : idx'.val = r.val * 2
        · have hidx : idx' = ⟨r.val * 2, by have := r.isLt; omega⟩ := Fin.ext h0
          have hlt8 : r.val * 2 < 8 := by have := r.isLt; omega
          have hdiv : (r.val * 2) / 2 = r.val := by omega
          rw [hidx]
          simp [Function.update_apply, hlt8, hdiv, Fin.ext_iff]
        · have hne0 : idx' ≠ ⟨r.val * 2, by have := r.isLt; omega⟩ := fun h => h0 (congrArg Fin.val h)
          have hne1 : idx' ≠ ⟨r.val * 2 + 1, by have := r.isLt; omega⟩ := fun h => h1 (congrArg Fin.val h)
          have hnot : ¬ (idx'.val < 8 ∧ idx'.val / 2 = r.val) := fun ⟨_, hd⟩ => by omega
          simp [Function.update_apply, hne0, hne1, hnot])
  · ext s' d' k'
    by_cases hs : s' = r
    · subst hs; fin_cases d' <;> fin_cases k' <;> simp
    · simp [hs]

/-- Step `metaCta r` through `metaWait` `24..31` (or `c14MetaWait` `48..55`) when all 8 `metaSigCell` ≥ 1. -/
private theorem stepMeta_metaWait1 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r src : Fin 4) (kk : Fin 2) (base : Nat) (hbase : base = 24 ∨ base = 48)
    (hpc : ns.mPC r = base + 2 * src.val + kk.val)
    (hsig : 1 ≤ ns.sig r ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) } s' := by
  have hlt : ns.mPC r < 56 := by have := src.isLt; have := kk.isLt; omega
  let idx12 : Fin 12 := ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩
  have hsc : sigCellOf r idx12 = metaSigCell r src kk := sigCellOf_meta r src kk
  have hst : metaFlagStep flags negParams r 0 ⟨ns.mPC r, by omega⟩ =
      mkStep (metaCta r) (.wait (.word (metaSigCell r src kk)) .ge 1 (waitMode flags.shmemWaits)) := by
    rcases hbase with rfl | rfl
    · have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .metaWait src kk := by
        unfold metaStepKind; rw [dif_neg (by dsimp only; omega), dif_neg (by dsimp only; omega), dif_pos (by dsimp only; have := src.isLt; have := kk.isLt; omega)]
        congr 1 <;> exact Fin.ext (by dsimp; have := kk.isLt; omega)
      unfold metaFlagStep; rw [hmk]
    · have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .c14MetaWait src kk := by
        unfold metaStepKind; rw [dif_neg (by dsimp only; omega), dif_neg (by dsimp only; omega), dif_neg (by dsimp only; omega), dif_pos (by dsimp only; have := src.isLt; have := kk.isLt; omega)]
        congr 1 <;> exact Fin.ext (by dsimp; have := kk.isLt; omega)
      unfold metaFlagStep; rw [hmk]
  refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by omega)) _ hst s.mem s.mem (some (.of .nat (ns.sig r idx12))) ns.sig rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [metaSigCell, isSymm])⟩)
    (by intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv r idx12)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) (.word (metaSigCell r src kk)) .ge 1 (waitMode flags.shmemWaits) (ns.sig r idx12)
            (by simp [Machine.count?, ← hsc, inv.memSig r idx12]) hsig))
    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
    (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

private theorem stepMeta_allMetaWaits {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (base : Nat) (hbase : base = 24 ∨ base = 48) (hpc : ns.mPC r = base)
    (hsig : ∀ (src : Fin 4) (kk : Fin 2), 1 ≤ ns.sig r ⟨src.val * 2 + kk.val, by have := src.isLt; have := kk.isLt; omega⟩) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (base + 8) } s' := by
  obtain ⟨s1, inv1⟩ := stepMeta_metaWait1 inv r 0 0 base hbase (by simpa using hpc) (hsig 0 0)
  obtain ⟨s2, inv2⟩ := stepMeta_metaWait1 inv1 r 0 1 base hbase (by simp [hpc]) (hsig 0 1)
  obtain ⟨s3, inv3⟩ := stepMeta_metaWait1 inv2 r 1 0 base hbase (by simp [hpc]) (hsig 1 0)
  obtain ⟨s4, inv4⟩ := stepMeta_metaWait1 inv3 r 1 1 base hbase (by simp [hpc]) (hsig 1 1)
  obtain ⟨s5, inv5⟩ := stepMeta_metaWait1 inv4 r 2 0 base hbase (by simp [hpc]) (hsig 2 0)
  obtain ⟨s6, inv6⟩ := stepMeta_metaWait1 inv5 r 2 1 base hbase (by simp [hpc]) (hsig 2 1)
  obtain ⟨s7, inv7⟩ := stepMeta_metaWait1 inv6 r 3 0 base hbase (by simp [hpc]) (hsig 3 0)
  obtain ⟨s8, inv8⟩ := stepMeta_metaWait1 inv7 r 3 1 base hbase (by simp [hpc]) (hsig 3 1)
  refine ⟨s8, ?_⟩
  convert inv8 using 1
  congr 1
  ext r'; by_cases hr : r' = r <;> simp [Function.update_apply, hr, hpc] <;> omega

/-- Step `metaCta r` at `pc = 32` (`computeOutRelayWait0`) and `pc = 33` (`relayWait1`). -/
private theorem stepMeta_computeOutRelayWait0 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 32)
    (hmd : ∀ s0 : Fin 4, ns.metaDeliv s0 r 0 = true ∧ ns.metaDeliv s0 r 1 = true)
    (hsig : 1 ≤ ns.sig r ⟨8, by decide⟩) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 33 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .computeOutRelayWait0 := by simp [metaStepKind, hpc]
  let idx12 : Fin 12 := ⟨8, by decide⟩
  have hsc : sigCellOf r idx12 = relaySigCell r 0 := sigCellOf_relay r 0
  let m1 := computeOutMetaState 0 r s.mem
  have hm1_frame : ∀ q : Addr, q.region ≠ ("out_splits" : RegionName) → q.region ≠ ("out_offsets" : RegionName) → m1.cell q = s.mem.cell q := fun q h1 h2 =>
    computeOutMetaState_frame 0 r s.mem (by rintro ⟨s0, rfl | rfl⟩; exact h1 rfl; exact h2 rfl)
  refine ⟨_, by
    simpa [hpc] using (negInv_meta_noPend inv r (by omega) (Or.inr (by omega))
      ⟨computeOutMetaSeg 0 r, ⟨metaCta r, .wait (.word (relaySigCell r 0)) .ge 1 (waitMode flags.shmemWaits), .noValue⟩⟩
      (by unfold metaFlagStep; rw [hmk]) m1 m1 (some (.of .nat (ns.sig r idx12))) ns.sig rfl rfl
      (fun q hq => by
        simp only [computeOutMetaSeg, Set.mem_union, computeOutMetaReads, computeOutMetaWrites] at hq
        rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_recv inv r s0 0 (hmd s0).1⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_recv inv r s0 1 (hmd s0).2⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
        · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩)
      rfl
      (by intro _ q _ hacc; simp [Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [relaySigCell, isSymm])⟩)
      (by intro _ q _ hacc; simp [Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv r idx12)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp at h))
      (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
        (s := { mem := m1, history := s.history ++ [.segment (metaCta r) ((computeOutMetaSeg 0 r).reads s.mem) ((computeOutMetaSeg 0 r).writes s.mem)], pending := s.pending })
        (metaCta r) (.word (relaySigCell r 0)) .ge 1 (waitMode flags.shmemWaits) (ns.sig r idx12)
        (by simp only [Machine.count?]; rw [hm1_frame _ (by simp [relaySigCell]) (by simp [relaySigCell]), ← hsc, inv.memSig r idx12]; rfl) hsig)
      (fun r' d => by rw [hm1_frame _ (by simp [inSplitsCell]) (by simp [inSplitsCell])]; exact inv.memInSplits r' d)
      (by rw [hm1_frame _ (by simp [inputCell]) (by simp [inputCell])]; exact inv.memInput0)
      (fun h => by rw [hm1_frame _ (by simp [recvSplitsCell]) (by simp [recvSplitsCell])]; exact inv.memRecvSplits03 h)
      (fun h => by rw [hm1_frame _ (by simp [relayCell]) (by simp [relayCell])]; exact inv.memRelay2 h)
      (fun h => by rw [hm1_frame _ (by simp [recvCell]) (by simp [recvCell])]; exact inv.memRecv3 h)
      (fun r' idx' => by rw [hm1_frame _ (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell]) (by unfold sigCellOf; split_ifs <;> simp [metaSigCell, relaySigCell, fwdSigCell])]; exact inv.memSig r' idx')
      (fun b' hb => by simp [Event.bump?] at hb)
      (fun _ h => by omega) (fun h => by omega) (fun h => by omega))⟩

private theorem stepMeta_relayWait1 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 33) (hsig : 1 ≤ ns.sig r ⟨9, by decide⟩) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 34 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .relayWait1 := by simp [metaStepKind, hpc]
  let idx12 : Fin 12 := ⟨9, by decide⟩
  have hsc : sigCellOf r idx12 = relaySigCell r 1 := sigCellOf_relay r 1
  refine ⟨_, by simpa [hpc] using (negInv_meta_noPend inv r (by omega) (Or.inr (by omega))
                    (mkStep (metaCta r) (.wait (.word (relaySigCell r 1)) .ge 1 (waitMode flags.shmemWaits)))
                    (by unfold metaFlagStep; rw [hmk]) s.mem s.mem (some (.of .nat (ns.sig r idx12))) ns.sig rfl rfl
                    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [relaySigCell, isSymm])⟩)
                    (by intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv r idx12)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                    (metaCta r) (.word (relaySigCell r 1)) .ge 1 (waitMode flags.shmemWaits) (ns.sig r idx12)
                    (by simp [Machine.count?, ← hsc, inv.memSig r idx12]) hsig))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                    (fun _ h => by omega) (fun h => by omega) (fun h => by omega))⟩

/-- Step `pushCta r` at an empty `dataPut` (`pc ∈ {2, 3, 7}`, or `pc = 8` with `r ≠ 0`) AND immediately deliver
it (so `s.pending` stays unchanged and `pushDeliv r` increments by `+1`). -/
private theorem stepPush_emptyData {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (tn dLr : Fin 2)
    (hpc : ns.pPC r = (if tn = 0 then 2 else 7) + dLr.val)
    (hne : ¬ (r = 0 ∧ rankOf tn dLr = 3)) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        pPC := Function.update ns.pPC r (ns.pPC r + 1)
        pushDeliv := Function.update ns.pushDeliv r (ns.pushDeliv r + 1) } s' := by
  let l := fwdLaunch 1 flags reach negParams w
  have hlt : ns.pPC r < 14 := by fin_cases tn <;> fin_cases dLr <;> simp at hpc <;> omega
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .dataPut tn dLr := by
    fin_cases tn <;> fin_cases dLr <;> simp [pushStepKind, hpc]
  let tr := dataPut 0 negParams r (rankOf tn dLr)
  have htrE : tr = ⟨[], [], true, some ⟨.delivered (pushCta r), .add, 1, .shmem .release⟩⟩ :=
    negParams_dataPut_empty hne
  have hst : pushFlagStep flags negParams r 0 ⟨ns.pPC r, by omega⟩ =
      ⟨readMetaForPushSeg r (rankOf tn dLr), ⟨pushCta r, .initiate tr, .noValue⟩⟩ := by
    unfold pushFlagStep; rw [hmk]
  have hplan := pushPlan_step_at flags r hlt
  let rdSet : Set Addr := { inSplitsCell r (rankOf tn dLr), inOffCell r (rankOf tn dLr), perNodeOffCell r (rankOf tn dLr) }
  let oNew : Outstanding := ⟨pushCta r, tr, (s.history ++ [Occurrence.segment (pushCta r) rdSet ∅]).length, none⟩
  have hreach1 := exec_turn (l := l) (init := negInitWithSig initSig) (s := s) (a := pushCta r)
    (pc := ns.pPC r) (st := ⟨readMetaForPushSeg r (rankOf tn dLr), ⟨pushCta r, .initiate tr, .noValue⟩⟩)
    (mem1 := s.mem) (mem2 := s.mem) (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcP r) (by simp [l, fwdLaunch, hplan, hst]) (by simp [l, fwdLaunch, hplan, hst])
    rfl (agent_within_self _)
    (fun q hq => by
      simp only [readMetaForPushSeg, readOnlySeg, Set.union_empty, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with rfl | rfl | rfl
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell])⟩)
    rfl
    (by intro _ _ _ hacc; simp [Event.accesses, htrE] at hacc)
    (by intro _ _ _ hacc; simp [Event.accesses, htrE] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp at h))
    (by simpa [readMetaForPushSeg, readOnlySeg, rdSet, oNew, htrE] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) rdSet ∅], pending := s.pending })
            (pushCta r) tr (by simp [htrE])))
  let s1 : Config Nat :=
    { mem := s.mem
      history := s.history ++ [.segment (pushCta r) rdSet ∅] ++ [.issued (pushCta r) ⟨pushCta r, .initiate tr, .noValue⟩]
      pending := oNew :: s.pending
      pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) }
  have htr1 : s1.trace = s.trace ++ [(pushCta r, .initiate tr)] := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  let b : Bump := ⟨.delivered (pushCta r), .add, 1, .shmem .release⟩
  have hstep2 := step.deliver (l := l) (s := s1) (pre := []) (post := s.pending) (o := oNew) (b := b) (old := ns.pushDeliv r)
    (by simp [s1]) (by simp [oNew, htrE, b])
    (fun _ => by dsimp only [l, Machine.count?, b]; rw [htr1, counter_val_append, inv.cntPushDeliv r]; rfl)
    (fun prior hpr hfb => by simp at hpr; have := negInv_no_blocking inv prior hpr; exact Bool.noConfusion (this.symm.trans hfb.1))
    (fun q hq => by simp [b] at hq)
    (by intro _ _ _ hacc; simp [Event.accesses, Bump.accesses, oNew, htrE] at hacc)
    (by intro _ _ _ hacc; simp [Event.accesses, Bump.accesses, oNew, htrE] at hacc)
  have hm2 : deliverMemory l.cells s1.toMachine oNew b (ns.pushDeliv r) = s.mem := by
    simp [deliverMemory, bumpMem, s1, oNew, htrE, b]
  have htr2 : ({ s1 with mem := deliverMemory l.cells s1.toMachine oNew b (ns.pushDeliv r), pending := [] ++ s.pending, history := s1.history ++ [.delivered oNew.owner oNew.transfer oNew.start] } : Config Nat).trace =
      s.trace ++ [(pushCta r, .initiate tr)] ++ [(pushCta r, .complete tr)] := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?, oNew]
  let ns' : NegState := { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1), pushDeliv := Function.update ns.pushDeliv r (ns.pushDeliv r + 1) }
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, *] <;> split_ifs <;> omega
  refine ⟨_,
    { reachCfg := reachable_step hreach1 hstep2
      mBnd := inv.mBnd
      pBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.pBnd r']
      pcM := fun r' => by simp [s1, ns', Function.update_of_ne (metaCta_ne_pushCta r' r), inv.pcM r']
      pcP := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [s1, ns']
        · simp [s1, ns', Function.update_of_ne (show pushCta r' ≠ pushCta r from fun h => hr' (pushCta_inj h)), Function.update_of_ne hr', inv.pcP r']
      memInSplits := by simpa [hm2] using inv.memInSplits
      memInput0 := by simpa [hm2] using inv.memInput0
      memRecvSplits03 := by simpa [hm2] using inv.memRecvSplits03
      memRelay2 := by simpa [hm2] using inv.memRelay2
      memRecv3 := by simpa [hm2] using inv.memRecv3
      memSig := by simpa [hm2] using inv.memSig
      cntPe := by rw [htr2, counter_val_append, counter_val_append, inv.cntPe]; simp [Event.bump?, htrE, peBar]; rfl
      cntGrid := fun r' => by rw [htr2, counter_val_append, counter_val_append, inv.cntGrid r', hgrid_upd r']; simp [Event.bump?, htrE, gridBar]
      cntIntra := fun n => by rw [htr2, counter_val_append, counter_val_append, inv.cntIntra n]; simp [Event.bump?, htrE, intraBar]; rfl
      cntPushDeliv := fun r' => by
        rw [htr2, counter_val_append, counter_val_append, inv.cntPushDeliv r']
        simp only [Event.bump?, htrE, Option.map_some, SignalOp.apply, ns']
        by_cases hr' : r' = r
        · subst hr'; simp
        · simp [Function.update_of_ne hr', show pushCta r ≠ pushCta r' from fun h => hr' (pushCta_inj h).symm]
      cntFwdDeliv := fun r' => by
        rw [htr2, counter_val_append, counter_val_append, inv.cntFwdDeliv r']
        simp [Event.bump?, htrE, show pushCta r ≠ metaCta r' from Ne.symm (metaCta_ne_pushCta r' r)]
      pendAll := by simpa using inv.pendAll
      hasData03 := by simpa using inv.hasData03
      uniqData03 := by simpa using inv.uniqData03
      hasFwd03 := by simpa using inv.hasFwd03
      uniqFwd03 := by simpa using inv.uniqFwd03
      hasMeta := by simpa using inv.hasMeta
      uniqMeta := by simpa using inv.uniqMeta
      noMetaDelivBefore := inv.noMetaDelivBefore
      noMetaPendBefore := by simpa using inv.noMetaPendBefore
      noMetaPendAt12 := by simpa using inv.noMetaPendAt12 }⟩

/-- Step `pushCta 0` at `pc = 8` (`dataPut 0 negParams 0 3`), keeping `dataPut 0 negParams 0 3` PENDING! -/
private theorem stepPush_data03 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (hpc : ns.pPC 0 = 8) (hnot : ns.dataInit = false) (hnd : ns.dataDeliv = false) :
    ∃ s', NegInv flags initSig reach w
      { ns with pPC := Function.update ns.pPC 0 9, dataInit := true } s' := by
  let l := fwdLaunch 1 flags reach negParams w
  have hmk : pushStepKind ⟨ns.pPC 0, by omega⟩ = .dataPut 1 1 := by simp [pushStepKind, hpc]
  let tr := dataPut 0 negParams 0 3
  have hst : pushFlagStep flags negParams 0 0 ⟨ns.pPC 0, by omega⟩ =
      ⟨readMetaForPushSeg 0 3, ⟨pushCta 0, .initiate tr, .noValue⟩⟩ := by
    unfold pushFlagStep; rw [hmk]; rfl
  have hplan := pushPlan_step_at flags 0 (pc := ns.pPC 0) (by omega)
  let rdSet : Set Addr := { inSplitsCell 0 3, inOffCell 0 3, perNodeOffCell 0 3 }
  let oNew : Outstanding := ⟨pushCta 0, tr, (s.history ++ [Occurrence.segment (pushCta 0) rdSet ∅]).length, none⟩
  have hreach := exec_turn (l := l) (init := negInitWithSig initSig) (s := s) (a := pushCta 0)
    (pc := ns.pPC 0) (st := ⟨readMetaForPushSeg 0 3, ⟨pushCta 0, .initiate tr, .noValue⟩⟩)
    (mem1 := s.mem) (mem2 := s.mem) (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcP 0) (by simp [l, fwdLaunch, hplan, hst]) (by simp [l, fwdLaunch, hplan, hst])
    rfl (agent_within_self _)
    (fun q hq => by
      simp only [readMetaForPushSeg, readOnlySeg, Set.union_empty, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
      rcases hq with rfl | rfl | rfl
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell]) (by simp [inSplitsCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell]) (by simp [inOffCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell]) (by simp [perNodeOffCell])⟩)
    rfl
    (by intro _ _ _ hacc; simp [Event.accesses, tr, negParams_dataPut_0_3] at hacc)
    (by intro _ _ _ hacc; simp [Event.accesses, tr, negParams_dataPut_0_3] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp at h))
    (by simpa [readMetaForPushSeg, readOnlySeg, rdSet, oNew, tr, negParams_dataPut_0_3] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (pushCta 0) rdSet ∅], pending := s.pending })
            (pushCta 0) tr (by simp [tr, negParams_dataPut_0_3])))
  have htr : ({ mem := s.mem, history := s.history ++ [.segment (pushCta 0) ((readMetaForPushSeg 0 3).reads s.mem) ((readMetaForPushSeg 0 3).writes s.mem)] ++ [.issued (pushCta 0) ⟨pushCta 0, .initiate tr, .noValue⟩], pending := oNew :: s.pending, pc := Function.update s.pc (pushCta 0) (some (.ready (ns.pPC 0 + 1))) } : Config Nat).trace =
      s.trace ++ [(pushCta 0, .initiate tr)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hnotIn : ∀ o' ∈ s.pending, o'.transfer ≠ tr := fun o' ho' heq => by
    rcases inv.pendAll o' ho' with ⟨_, _, _, hdi, _⟩ | ⟨_, htr', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · rw [hnot] at hdi; cases hdi
    · exact dataPut03_ne_fwdPut03 (heq.symm.trans htr')
    · exact splitPut_ne_data03 s1 d1 (htr'.symm.trans heq)
    · exact offsetPut_ne_data03 s1 d1 (htr'.symm.trans heq)
  let ns' : NegState := { ns with pPC := Function.update ns.pPC 0 9, dataInit := true }
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = 0 <;> [subst hr'; skip] <;> simp [Function.update_apply, hpc, *]
  refine ⟨_,
    { reachCfg := hreach
      mBnd := inv.mBnd
      pBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = 0
        · subst hr'; simp
        · simp [hr', inv.pBnd r']
      pcM := fun r' => by simp [ns', Function.update_of_ne (metaCta_ne_pushCta r' 0), inv.pcM r']
      pcP := fun r' => by
        by_cases hr' : r' = 0
        · subst hr'; simp [ns', hpc]
        · simp [ns', Function.update_of_ne (show pushCta r' ≠ pushCta 0 from fun h => hr' (pushCta_inj h)), Function.update_of_ne hr', inv.pcP r']
      memInSplits := inv.memInSplits
      memInput0 := inv.memInput0
      memRecvSplits03 := inv.memRecvSplits03
      memRelay2 := inv.memRelay2
      memRecv3 := inv.memRecv3
      memSig := inv.memSig
      cntPe := by rw [htr, counter_val_append, inv.cntPe]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']; rfl
      cntIntra := fun n => by rw [htr, counter_val_append, inv.cntIntra n]; rfl
      cntPushDeliv := fun r' => by rw [htr, counter_val_append, inv.cntPushDeliv r']; rfl
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; rfl
      pendAll := fun o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact Or.inl ⟨rfl, rfl, rfl, rfl, hnd⟩
        · rcases inv.pendAll o ho with ⟨h1, h2, h3, _, h5⟩ | h | h | h
          · exact Or.inl ⟨h1, h2, h3, rfl, h5⟩
          · exact Or.inr (Or.inl h)
          · exact Or.inr (Or.inr (Or.inl h))
          · exact Or.inr (Or.inr (Or.inr h))
      hasData03 := fun _ _ => ⟨oNew, List.mem_cons_self, rfl, rfl, rfl⟩
      uniqData03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, rfl⟩ := hp
          exact hnotIn o' ho'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          exfalso; exact hnotIn o (by rw [htail]; simp) htr'
      hasFwd03 := fun h1 h2 => let ⟨o, ho, rest⟩ := inv.hasFwd03 h1 h2; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqFwd03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exact absurd htr' dataPut03_ne_fwdPut03
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · exact dataPut03_ne_fwdPut03
          · exact inv.uniqFwd03 xs o post htail htr' o' ho'
      hasMeta := fun s0 d0 k0 hlt' hd => let ⟨o, ho, rest⟩ := inv.hasMeta s0 d0 k0 hlt' hd; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqMeta := fun pre o post s0 d0 k0 hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exfalso; fin_cases k0
          · exact splitPut_ne_data03 s0 d0 htr'.symm
          · exact offsetPut_ne_data03 s0 d0 htr'.symm
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · fin_cases k0
            · exact (splitPut_ne_data03 s0 d0).symm
            · exact (offsetPut_ne_data03 s0 d0).symm
          · exact inv.uniqMeta xs o post s0 d0 k0 htail htr' o' ho'
      noMetaDelivBefore := inv.noMetaDelivBefore
      noMetaPendBefore := fun o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · intro s0 d0 k0 htr'; exfalso; fin_cases k0
          · exact splitPut_ne_data03 s0 d0 htr'.symm
          · exact offsetPut_ne_data03 s0 d0 htr'.symm
        · exact inv.noMetaPendBefore o ho
      noMetaPendAt12 := fun r' hle o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact Ne.symm (metaCta_ne_pushCta r' 0)
        · exact inv.noMetaPendAt12 r' hle o ho }⟩

/-- Deliver pending `dataPut 0 negParams 0 3` (setting `dataDeliv := true`, `pushDeliv 0 += 1`). -/
private theorem deliverData03 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (hi : ns.dataInit = true) (hnd : ns.dataDeliv = false) :
    ∃ s' st0, NegInv flags initSig reach w
      { ns with dataDeliv := true, pushDeliv := Function.update ns.pushDeliv 0 (ns.pushDeliv 0 + 1) } s' ∧
      s'.history = s.history ++ [.delivered (pushCta 0) (dataPut 0 negParams 0 3) st0] := by
  let l := fwdLaunch 1 flags reach negParams w
  obtain ⟨o, ho, hown, htrO, hvals⟩ := inv.hasData03 hi hnd
  obtain ⟨pre, post, hpend⟩ := List.append_of_mem ho
  let b : Bump := ⟨.delivered (pushCta 0), .add, 1, .shmem .release⟩
  have hcomp : o.transfer.completion = some b := by rw [htrO, negParams_dataPut_0_3]
  have hcnt : s.count? l.initialCount b.counter = some (ns.pushDeliv 0) := by
    dsimp only [l, Machine.count?, b]; rw [inv.cntPushDeliv 0]
  have hord : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o := fun prior hpr hfb => by
    have := negInv_no_blocking inv prior (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at hpr ⊢; tauto)
    exact Bool.noConfusion (this.symm.trans hfb.1)
  have hdisj : ∀ q, b.counter = .word q → q ∉ o.transfer.dst := fun q hq => by simp [b] at hq
  have hacc : (Event.complete o.transfer).AccessibleBy isSymm o.owner := by
    intro _ q _ hacc; rw [hown]; rw [htrO, negParams_dataPut_0_3] at hacc
    simp [Event.accesses, Bump.accesses] at hacc
    rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    · exact ⟨trivial, Or.inr (by simp [relayCell, isSymm])⟩
    · exact ⟨trivial, Or.inl rfl⟩
  have hfree : ∀ k q m, (k, q, m) ∈ (Event.complete o.transfer).accesses → ∀ other ∈ pre ++ post, q ∉ other.transfer.dst := by
    intro _ q _ hacc other hoth hmem
    have hothIn : other ∈ s.pending := by rw [hpend]; simp only [List.mem_append, List.mem_cons] at hoth ⊢; tauto
    have huniq := inv.uniqData03 pre o post hpend htrO other hoth
    rw [htrO, negParams_dataPut_0_3] at hacc; simp [Event.accesses, Bump.accesses] at hacc
    rcases inv.pendAll other hothIn with ⟨_, htr', _⟩ | ⟨_, htr', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · exact huniq htr'
    · rw [htr', negParams_fwdPut_0_3] at hmem; simp at hmem; subst hmem
      rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvCell, relayCell, inputCell] at h1
    · rw [htr'] at hmem; simp [splitPut] at hmem; subst hmem
      rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvSplitsCell, relayCell, inputCell] at h1
    · rw [htr'] at hmem; simp [offsetPut] at hmem; subst hmem
      rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvOffsetsCell, relayCell, inputCell] at h1
  have hstep := step.deliver (l := l) (s := s) hpend hcomp (fun _ => hcnt) hord hdisj hacc hfree
  let m2 := deliverMemory w s.toMachine o b (ns.pushDeliv 0)
  have hm2_other : ∀ q, q ≠ relayCell 2 0 → m2.cell q = s.mem.cell q := fun q hq => by
    unfold m2 deliverMemory bumpMem; rw [hvals, htrO, negParams_dataPut_0_3]
    simp [b, w.read_other _ _ _ _ hq]
  have htr : ({ s with mem := m2, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      s.trace ++ [(o.owner, .complete o.transfer)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  refine ⟨{ s with mem := m2, pending := pre ++ post, history := s.history ++ [.delivered o.owner o.transfer o.start] },
    o.start, ?_, by dsimp only; rw [hown, htrO]⟩
  exact
    { reachCfg := reachable_step inv.reachCfg hstep
      mBnd := inv.mBnd
      pBnd := inv.pBnd
      pcM := inv.pcM
      pcP := inv.pcP
      memInSplits := fun r' d => by rw [hm2_other _ (by intro h; have := congrArg Addr.region h; simp [inSplitsCell, relayCell] at this)]; exact inv.memInSplits r' d
      memInput0 := by rw [hm2_other _ (by intro h; have := congrArg Addr.region h; simp [inputCell, relayCell] at this)]; exact inv.memInput0
      memRecvSplits03 := fun h => by rw [hm2_other _ (by intro h'; have := congrArg Addr.region h'; simp [recvSplitsCell, relayCell] at this)]; exact inv.memRecvSplits03 h
      memRelay2 := fun h => by simp at h
      memRecv3 := fun h => by rw [hm2_other _ (by intro h'; have := congrArg Addr.region h'; simp [recvCell, relayCell] at this)]; exact inv.memRecv3 h
      memSig := fun r' idx' => by rw [hm2_other _ (sigCell_region_ne (by simp [relayCell]) (by simp [relayCell]) (by simp [relayCell]))]; exact inv.memSig r' idx'
      cntPe := by rw [htr, counter_val_append, inv.cntPe]; simp [Event.bump?, hcomp, b, peBar]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r']; simp [Event.bump?, hcomp, b, gridBar]; rfl
      cntIntra := fun n => by rw [htr, counter_val_append, inv.cntIntra n]; simp [Event.bump?, hcomp, b, intraBar]; rfl
      cntPushDeliv := fun r' => by
        rw [htr, counter_val_append, inv.cntPushDeliv r']; simp only [Event.bump?, hcomp, b, SignalOp.apply]
        by_cases hr' : r' = 0
        · subst hr'; simp
        · simp [Function.update_of_ne hr', show pushCta 0 ≠ pushCta r' from fun h => hr' (pushCta_inj h).symm]
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; simp [Event.bump?, hcomp, b, show pushCta 0 ≠ metaCta r' from Ne.symm (metaCta_ne_pushCta r' 0)]
      pendAll := fun o' ho' => by
        have hoIn : o' ∈ s.pending := by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto
        have hne := inv.uniqData03 pre o post hpend htrO o' ho'
        rcases inv.pendAll o' hoIn with ⟨_, htr', _⟩ | h2 | h3 | h4
        · exact absurd htr' hne
        · exact Or.inr (Or.inl h2)
        · exact Or.inr (Or.inr (Or.inl h3))
        · exact Or.inr (Or.inr (Or.inr h4))
      hasData03 := fun _ h => by simp at h
      uniqData03 := fun pre' o' post' hp' htr' => by
        dsimp only at hp'; exfalso
        have hoIn : o' ∈ pre ++ post := by rw [hp']; simp
        exact inv.uniqData03 pre o post hpend htrO o' hoIn htr'
      hasFwd03 := fun h1 h2 => by
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasFwd03 h1 h2
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exact absurd (htrO.symm.trans htr') dataPut03_ne_fwdPut03
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqFwd03 := fun pre' o' post' hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = fwdPut 0 negParams 0 3)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = fwdPut 0 negParams 0 3)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = fwdPut 0 negParams 0 3
            · obtain ⟨x, hx, hxt⟩ := hex; obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = fwdPut 0 negParams 0 3)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqFwd03 p1 x p2 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1; rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = fwdPut 0 negParams 0 3)) = 0 := by rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      hasMeta := fun s1 d1 k1 hlt1 hd1 => by
        obtain ⟨o', ho', hown', htr', hv'⟩ := inv.hasMeta s1 d1 k1 hlt1 hd1
        rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
        rcases ho' with hpre | rfl | hpost
        · exact ⟨o', List.mem_append_left _ hpre, hown', htr', hv'⟩
        · exfalso; rw [htrO] at htr'; fin_cases k1
          · exact splitPut_ne_data03 s1 d1 htr'.symm
          · exact offsetPut_ne_data03 s1 d1 htr'.symm
        · exact ⟨o', List.mem_append_right _ hpost, hown', htr', hv'⟩
      uniqMeta := fun pre' o' post' s1 d1 k1 hp' htr' o'' ho'' => by
        dsimp only at hp'
        have hcnt : (pre ++ post).countP (fun x => decide (x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) ≤ 1 := by
          have h1 : s.pending.countP (fun x => decide (x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) ≤ 1 := by
            by_cases hex : ∃ x ∈ s.pending, x.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1
            · obtain ⟨x, hx, hxt⟩ := hex; obtain ⟨p1, p2, hsp⟩ := List.append_of_mem hx
              rw [hsp, List.countP_append, List.countP_cons, decide_eq_true hxt, if_pos rfl]
              have h0 : (p1 ++ p2).countP (fun y => decide (y.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) = 0 :=
                List.countP_eq_zero.mpr (fun y hy => by simp [inv.uniqMeta p1 x p2 s1 d1 k1 hsp hxt y hy])
              rw [List.countP_append] at h0; omega
            · push_neg at hex; rw [List.countP_eq_zero.mpr (fun y hy => by simp [hex y hy])]; omega
          rw [hpend, List.countP_append, List.countP_cons] at h1; rw [List.countP_append]; omega
        rw [hp', List.countP_append, List.countP_cons, decide_eq_true htr', if_pos rfl] at hcnt
        have h0 : (pre' ++ post').countP (fun y => decide (y.transfer = if k1 = 0 then splitPut 0 s1 d1 else offsetPut 0 s1 d1)) = 0 := by rw [List.countP_append]; omega
        intro heq; have := List.countP_eq_zero.mp h0 o'' ho''; simp [heq] at this
      noMetaDelivBefore := inv.noMetaDelivBefore
      noMetaPendBefore := fun o' ho' => inv.noMetaPendBefore o' (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto)
      noMetaPendAt12 := fun r' hle o' ho' => inv.noMetaPendAt12 r' hle o' (by rw [hpend]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto) }

/-- Step `pushCta r` at `fence` (`pc = 4` or `9`), `hop1Quiet` (`pc = 5` or `10`), `relaySig` (`pc = 6` or `11`),
and `gr2Bump`/`gr2Wait` (`12`/`13`). -/
private theorem stepPush_fence {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (tn : Fin 2) (hpc : ns.pPC r = if tn = 0 then 4 else 9) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1) } s' := by
  have hlt : ns.pPC r < 14 := by fin_cases tn <;> simp at hpc <;> omega
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .fence tn := by fin_cases tn <;> simp [pushStepKind, hpc]
  refine ⟨_, negInv_push_noPend inv r hlt (mkStep (pushCta r) (.fence (.shmem .release)))
    (by unfold pushFlagStep; rw [hmk]) s.mem none ns.sig rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdLaunch 1 flags reach negParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending }) (pushCta r) (.shmem .release)))
    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
    (fun h => by fin_cases tn <;> simp at hpc <;> omega)⟩

private theorem stepPush_hop1Quiet {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (tn : Fin 2) (hpc : ns.pPC r = if tn = 0 then 5 else 10)
    (hcnt : flags.withHop1Quiet = true → (if tn = 0 then 2 else 4) ≤ ns.pushDeliv r) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r (ns.pPC r + 1) } s' := by
  have hlt : ns.pPC r < 14 := by fin_cases tn <;> simp at hpc <;> omega
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .hop1Quiet tn := by fin_cases tn <;> simp [pushStepKind, hpc]
  by_cases hq : flags.withHop1Quiet
  · refine ⟨_, negInv_push_noPend inv r hlt
      (mkStep (pushCta r) (.wait (.delivered (pushCta r)) .ge (if tn = 0 then 2 else 4) (.shmem .acquire)))
      (by unfold pushFlagStep; rw [hmk]; simp [hq]) s.mem none ns.sig rfl rfl
      (fun _ hq' => by simp [mkStep, idleSeg] at hq') rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
              (pushCta r) (.delivered (pushCta r)) .ge (if tn = 0 then 2 else 4) (.shmem .acquire) (ns.pushDeliv r)
              (count?_after_seg_eq (fun _ h => by simp at h) (inv.cntPushDeliv r)) (hcnt hq)))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun h => by fin_cases tn <;> simp at hpc <;> omega)⟩
  · refine ⟨_, negInv_push_noPend inv r hlt (mkStep (pushCta r) (.fence .plain))
      (by unfold pushFlagStep; rw [hmk]; dsimp only; rw [if_neg hq]) s.mem none ns.sig rfl rfl
      (fun _ hq' => by simp [mkStep, idleSeg] at hq') rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdLaunch 1 flags reach negParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending }) (pushCta r) .plain))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun h => by fin_cases tn <;> simp at hpc <;> omega)⟩

private theorem stepPush_relaySig {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (tn : Fin 2) (hpc : ns.pPC r = if tn = 0 then 6 else 11) :
    let rl := relayOf r tn
    let idx12 : Fin 12 := ⟨8 + (nodeOf r).val, by omega⟩
    ∃ s', NegInv flags initSig reach w
      { ns with
        pPC := Function.update ns.pPC r (ns.pPC r + 1)
        sig := Function.update ns.sig rl (Function.update (ns.sig rl) idx12 (ns.sig rl idx12 + 1)) } s' := by
  intro rl idx12
  have hlt : ns.pPC r < 14 := by fin_cases tn <;> simp at hpc <;> omega
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .relaySig tn := by fin_cases tn <;> simp [pushStepKind, hpc]
  have hsc : sigCellOf rl idx12 = relaySigCell rl (nodeOf r) := sigCellOf_relay rl (nodeOf r)
  let b : Bump := ⟨.word (relaySigCell rl (nodeOf r)), .add, 1, .shmem .release⟩
  let m2 := bumpMem w s.mem b (ns.sig rl idx12)
  have hm2 : ∀ q, m2.cell q = if q = relaySigCell rl (nodeOf r) then .of .nat (ns.sig rl idx12 + 1) else s.mem.cell q := fun q => by
    by_cases hq : q = relaySigCell rl (nodeOf r)
    · subst hq; dsimp only [m2, bumpMem, b]; simp [SignalOp.apply, w.read_same]
    · rw [if_neg hq]; exact w.read_other _ _ _ _ hq
  refine ⟨_, negInv_push_noPend inv r hlt (mkStep (pushCta r) (.bump b))
    (by unfold pushFlagStep; rw [hmk]) m2 (some (.of .nat (ns.sig rl idx12))) _ rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [relaySigCell, isSymm])⟩)
    (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv rl idx12)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
    (by simpa [mkStep, idleSeg, b] using (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
            (pushCta r) b (ns.sig rl idx12) (fun _ => by simp [Machine.count?, b, ← hsc, inv.memSig rl idx12])))
    (fun r' d => by rw [hm2, if_neg (by intro h; have := congrArg Addr.region h; simp [inSplitsCell, relaySigCell] at this)]; exact inv.memInSplits r' d)
    (by rw [hm2, if_neg (by intro h; have := congrArg Addr.region h; simp [inputCell, relaySigCell] at this)]; exact inv.memInput0)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [recvSplitsCell, relaySigCell] at this)]; exact inv.memRecvSplits03 h)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [relayCell, relaySigCell] at this)]; exact inv.memRelay2 h)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [recvCell, relaySigCell] at this)]; exact inv.memRecv3 h)
    (fun r' idx' => by
      rw [hm2]
      by_cases hEq : sigCellOf r' idx' = relaySigCell rl (nodeOf r)
      · rw [if_pos hEq]; rw [← hsc] at hEq; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hEq; simp
      · rw [if_neg hEq]; by_cases hr' : r' = rl
        · subst hr'; simp [Function.update_self, Function.update_of_ne (show idx' ≠ idx12 from fun h => hEq (by rw [h, hsc])), inv.memSig rl idx']
        · simp [Function.update_of_ne hr', inv.memSig r' idx'])
    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; exact ⟨by simp [peBar], fun _ h => by simp [gridBar] at h, fun _ h => by simp [intraBar] at h, fun _ => by simp, fun _ => by simp⟩)
    (fun h => by fin_cases tn <;> simp at hpc <;> omega)⟩

private theorem stepPush_gr2 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.pPC r = 12) :
    ∃ s', NegInv flags initSig reach w { ns with pPC := Function.update ns.pPC r 13 } s' := by
  have hmk : pushStepKind ⟨ns.pPC r, by omega⟩ = .gr2Bump := by simp [pushStepKind, hpc]
  let b : Bump := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  refine ⟨_, by simpa [hpc] using negInv_push_noPend inv r (by omega)
                    (mkStep (pushCta r) (.bump b)) (by unfold pushFlagStep; rw [hmk]) s.mem none ns.sig rfl rfl
                    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, b, gridBar, Event.accesses, Bump.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, b, gridBar, Event.accesses, Bump.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (pushCta r) ∅ ∅], pending := s.pending })
                    (pushCta r) b (ns.gridBarCnt r)
                    (fun _ => count?_after_seg_eq (fun _ h => by simp [b, gridBar] at h) (inv.cntGrid r))))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; refine ⟨by simp [gridBar, peBar], fun r' h => by simp [gridBar] at h; exact ⟨Fin.ext (by omega), Or.inr hpc, rfl, rfl⟩, fun n h => by simp [gridBar, intraBar] at h; omega, fun _ => by simp [gridBar], fun _ => by simp [gridBar]⟩)
                    (fun _ => by simp [mkStep, Event.bump?, b])⟩

/-- Step `metaCta r` through an empty `fwdPut` (`pc ∈ {34, 35, 39}`, or `38` with `r ≠ 2`) AND immediately deliver! -/
private theorem stepMeta_emptyFwd {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (sn dLr : Fin 2)
    (hpc : ns.mPC r = (if dLr = 0 then 34 else 38) + sn.val)
    (hne : ¬ (rankOf sn (localRankOf r) = 0 ∧ rankOf (nodeOf r) dLr = 3)) :
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r (ns.mPC r + 1)
        fwdDelivCnt := Function.update ns.fwdDelivCnt r (ns.fwdDelivCnt r + 1) } s' := by
  let l := fwdLaunch 1 flags reach negParams w
  have hlt : ns.mPC r < 56 := by fin_cases sn <;> fin_cases dLr <;> simp at hpc <;> omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .fwdPut sn dLr := by
    fin_cases sn <;> fin_cases dLr <;> simp [metaStepKind, hpc]
  let tr := fwdPut 0 negParams (rankOf sn (localRankOf r)) (rankOf (nodeOf r) dLr)
  have hrl : relayOf (rankOf sn (localRankOf r)) (nodeOf (rankOf (nodeOf r) dLr)) = r := by
    simp [relayOf, nodeOf_rankOf, localRankOf_rankOf, rankOf_node_local]
  have htrE : tr = ⟨[], [], true, some ⟨.delivered (metaCta r), .add, 1, .shmem .release⟩⟩ := by
    dsimp [tr]; rw [negParams_fwdPut_empty hne, hrl]
  have hst : metaFlagStep flags negParams r 0 ⟨ns.mPC r, by omega⟩ = mkStep (metaCta r) (.initiate tr) := by
    unfold metaFlagStep; rw [hmk]
  have hplan := metaPlan_step_at flags r hlt
  let oNew : Outstanding := ⟨metaCta r, tr, (s.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩
  have hreach1 := exec_turn (l := l) (init := negInitWithSig initSig) (s := s) (a := metaCta r)
    (pc := ns.mPC r) (st := mkStep (metaCta r) (.initiate tr))
    (mem1 := s.mem) (mem2 := s.mem) (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcM r) (by simp [l, fwdLaunch, hplan, hst]) (by simp [l, fwdLaunch, hplan, hst])
    rfl (agent_within_self _) (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, htrE] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, htrE] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg, oNew, htrE] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) tr (by simp [htrE])))
  let s1 : Config Nat :=
    { mem := s.mem
      history := s.history ++ [.segment (metaCta r) ∅ ∅] ++ [.issued (metaCta r) ⟨metaCta r, .initiate tr, .noValue⟩]
      pending := oNew :: s.pending
      pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) }
  have htr1 : s1.trace = s.trace ++ [(metaCta r, .initiate tr)] := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?]
  let b : Bump := ⟨.delivered (metaCta r), .add, 1, .shmem .release⟩
  have hstep2 := step.deliver (l := l) (s := s1) (pre := []) (post := s.pending) (o := oNew) (b := b) (old := ns.fwdDelivCnt r)
    (by simp [s1]) (by simp [oNew, htrE, b])
    (fun _ => by dsimp only [l, Machine.count?, b]; rw [htr1, counter_val_append, inv.cntFwdDeliv r]; rfl)
    (fun prior hpr hfb => by simp at hpr; have := negInv_no_blocking inv prior hpr; exact Bool.noConfusion (this.symm.trans hfb.1))
    (fun q hq => by simp [b] at hq)
    (by intro _ _ _ hacc; simp [Event.accesses, Bump.accesses, oNew, htrE] at hacc)
    (by intro _ _ _ hacc; simp [Event.accesses, Bump.accesses, oNew, htrE] at hacc)
  have hm2 : deliverMemory l.cells s1.toMachine oNew b (ns.fwdDelivCnt r) = s.mem := by
    simp [deliverMemory, bumpMem, s1, oNew, htrE, b]
  have htr2 : ({ s1 with mem := deliverMemory l.cells s1.toMachine oNew b (ns.fwdDelivCnt r), pending := [] ++ s.pending, history := s1.history ++ [.delivered oNew.owner oNew.transfer oNew.start] } : Config Nat).trace =
      s.trace ++ [(metaCta r, .initiate tr)] ++ [(metaCta r, .complete tr)] := by
    simp [s1, Machine.trace, List.filterMap_append, Occurrence.event?, oNew]
  let ns' : NegState := { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1), fwdDelivCnt := Function.update ns.fwdDelivCnt r (ns.fwdDelivCnt r + 1) }
  have hpcBnd : 34 ≤ ns.mPC r ∧ ns.mPC r ≤ 39 := by fin_cases dLr <;> fin_cases sn <;> simp at hpc <;> omega
  have hpe_upd : ns'.peBarCnt flags.withOpenPeBar = ns.peBarCnt flags.withOpenPeBar := by
    unfold NegState.peBarCnt; dsimp [ns']; cases flags.withOpenPeBar
    · rfl
    · have hEq : ∀ r' : Fin 4, (12 < Function.update ns.mPC r (ns.mPC r + 1) r') ↔ 12 < ns.mPC r' := fun r' => by
        by_cases hr : r' = r <;> [subst hr; skip] <;> simp [Function.update_apply, *] <;> omega
      simp only [hEq]
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, *] <;> split_ifs <;> omega
  have hintra_upd : ∀ n, ns'.intraBarCnt n = ns.intraBarCnt n := fun n => by
    unfold NegState.intraBarCnt; dsimp [ns']
    have hEq : ∀ r' : Fin 4, (42 < Function.update ns.mPC r (ns.mPC r + 1) r') ↔ 42 < ns.mPC r' := fun r' => by
      by_cases hr : r' = r <;> [subst hr; skip] <;> simp [Function.update_apply, *] <;> omega
    simp only [hEq]
  refine ⟨_,
    { reachCfg := reachable_step hreach1 hstep2
      mBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = r
        · subst hr'; simp; omega
        · simp [hr', inv.mBnd r']
      pBnd := inv.pBnd
      pcM := fun r' => by
        by_cases hr' : r' = r
        · subst hr'; simp [s1, ns']
        · simp [s1, ns', Function.update_of_ne (show metaCta r' ≠ metaCta r from fun h => hr' (metaCta_inj h)), Function.update_of_ne hr', inv.pcM r']
      pcP := fun r' => by simp [s1, ns', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta r r')), inv.pcP r']
      memInSplits := by simpa [hm2] using inv.memInSplits
      memInput0 := by simpa [hm2] using inv.memInput0
      memRecvSplits03 := by simpa [hm2] using inv.memRecvSplits03
      memRelay2 := by simpa [hm2] using inv.memRelay2
      memRecv3 := by simpa [hm2] using inv.memRecv3
      memSig := by simpa [hm2] using inv.memSig
      cntPe := by rw [htr2, counter_val_append, counter_val_append, inv.cntPe, hpe_upd]; simp [Event.bump?, htrE, peBar]
      cntGrid := fun r' => by rw [htr2, counter_val_append, counter_val_append, inv.cntGrid r', hgrid_upd r']; simp [Event.bump?, htrE, gridBar]
      cntIntra := fun n => by rw [htr2, counter_val_append, counter_val_append, inv.cntIntra n, hintra_upd n]; simp [Event.bump?, htrE, intraBar]
      cntPushDeliv := fun r' => by rw [htr2, counter_val_append, counter_val_append, inv.cntPushDeliv r']; simp [Event.bump?, htrE, show metaCta r ≠ pushCta r' from metaCta_ne_pushCta r r']
      cntFwdDeliv := fun r' => by
        rw [htr2, counter_val_append, counter_val_append, inv.cntFwdDeliv r']
        simp only [Event.bump?, htrE, Option.map_some, SignalOp.apply, ns']
        by_cases hr' : r' = r
        · subst hr'; simp
        · simp [Function.update_of_ne hr', show metaCta r ≠ metaCta r' from fun h => hr' (metaCta_inj h).symm]
      pendAll := by simpa using inv.pendAll
      hasData03 := by simpa using inv.hasData03
      uniqData03 := by simpa using inv.uniqData03
      hasFwd03 := by simpa using inv.hasFwd03
      uniqFwd03 := by simpa using inv.uniqFwd03
      hasMeta := fun s0 d0 k0 hlt' hd => by
        simpa using inv.hasMeta s0 d0 k0 (by dsimp [ns'] at hlt'; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] at hlt' <;> have := d0.isLt <;> have := k0.isLt <;> omega) hd
      uniqMeta := by simpa using inv.uniqMeta
      noMetaDelivBefore := fun s0 d0 k0 hle => inv.noMetaDelivBefore s0 d0 k0 (by dsimp [ns'] at hle; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] at hle <;> omega)
      noMetaPendBefore := fun o ho s0 d0 k0 htr' => by
        simp only [List.nil_append] at ho
        have := inv.noMetaPendBefore o ho s0 d0 k0 htr'
        dsimp [ns']; by_cases hs : s0 = r <;> [subst hs; skip] <;> simp [Function.update_apply, *] <;> omega
      noMetaPendAt12 := fun r' hle o ho => by
        simp only [List.nil_append] at ho
        exact inv.noMetaPendAt12 r' (by dsimp [ns'] at hle; by_cases hr' : r' = r <;> [subst hr'; skip] <;> simp [Function.update_apply, *] at hle <;> omega) o ho }⟩

/-- Step `metaCta 2` at `pc = 38` (`fwdPut 0 negParams 0 3`), keeping `fwdPut 0 negParams 0 3` PENDING! -/
private theorem stepMeta_fwd03 {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (hpc : ns.mPC 2 = 38) (hnot : ns.fwdInit = false) (hnd : ns.fwdDeliv = false) :
    ∃ s', NegInv flags initSig reach w
      { ns with mPC := Function.update ns.mPC 2 39, fwdInit := true } s' := by
  let l := fwdLaunch 1 flags reach negParams w
  have hmk : metaStepKind ⟨ns.mPC 2, by omega⟩ = .fwdPut 0 1 := by simp [metaStepKind, hpc]
  let tr := fwdPut 0 negParams 0 3
  have hst : metaFlagStep flags negParams 2 0 ⟨ns.mPC 2, by omega⟩ = mkStep (metaCta 2) (.initiate tr) := by
    unfold metaFlagStep; rw [hmk]; rfl
  have hplan := metaPlan_step_at flags 2 (pc := ns.mPC 2) (by omega)
  let oNew : Outstanding := ⟨metaCta 2, tr, (s.history ++ [Occurrence.segment (metaCta 2) ∅ ∅]).length, none⟩
  have hreach := exec_turn (l := l) (init := negInitWithSig initSig) (s := s) (a := metaCta 2)
    (pc := ns.mPC 2) (st := mkStep (metaCta 2) (.initiate tr))
    (mem1 := s.mem) (mem2 := s.mem) (pend2 := oNew :: s.pending) (ret := none)
    inv.reachCfg (inv.pcM 2) (by simp [l, fwdLaunch, hplan, hst]) (by simp [l, fwdLaunch, hplan, hst])
    rfl (agent_within_self _) (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, tr, negParams_fwdPut_0_3] at hacc)
    (by intro _ _ _ hacc; simp [mkStep, Event.accesses, tr, negParams_fwdPut_0_3] at hacc)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg, oNew, tr, negParams_fwdPut_0_3] using (Fire.initiate (l := l)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta 2) ∅ ∅], pending := s.pending })
            (metaCta 2) tr (by simp [tr, negParams_fwdPut_0_3])))
  have htr : ({ mem := s.mem, history := s.history ++ [.segment (metaCta 2) ((mkStep (metaCta 2) (.initiate tr)).seg.reads s.mem) ((mkStep (metaCta 2) (.initiate tr)).seg.writes s.mem)] ++ [.issued (metaCta 2) (mkStep (metaCta 2) (.initiate tr)).emit], pending := oNew :: s.pending, pc := Function.update s.pc (metaCta 2) (some (.ready (ns.mPC 2 + 1))) } : Config Nat).trace =
      s.trace ++ [(metaCta 2, .initiate tr)] := by simp [Machine.trace, List.filterMap_append, Occurrence.event?, mkStep]
  have hnotIn : ∀ o' ∈ s.pending, o'.transfer ≠ tr := fun o' ho' heq => by
    rcases inv.pendAll o' ho' with ⟨_, htr', _⟩ | ⟨_, _, _, hfi, _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · exact dataPut03_ne_fwdPut03 (htr'.symm.trans heq)
    · rw [hnot] at hfi; cases hfi
    · exact splitPut_ne_fwd03 s1 d1 (htr'.symm.trans heq)
    · exact offsetPut_ne_fwd03 s1 d1 (htr'.symm.trans heq)
  let ns' : NegState := { ns with mPC := Function.update ns.mPC 2 39, fwdInit := true }
  have hpe_upd : ns'.peBarCnt flags.withOpenPeBar = ns.peBarCnt flags.withOpenPeBar := by
    unfold NegState.peBarCnt; dsimp [ns']; cases flags.withOpenPeBar
    · rfl
    · simp [Function.update_apply, hpc]
  have hgrid_upd : ∀ r', ns'.gridBarCnt r' = ns.gridBarCnt r' := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']; by_cases hr' : r' = 2 <;> [subst hr'; skip] <;> simp [Function.update_apply, hpc, *]
  have hintra_upd : ∀ n, ns'.intraBarCnt n = ns.intraBarCnt n := fun n => by
    unfold NegState.intraBarCnt; dsimp [ns']; fin_cases n <;> simp [rankOf, Function.update_apply, hpc]
  refine ⟨_,
    { reachCfg := hreach
      mBnd := fun r' => by
        dsimp [ns']
        by_cases hr' : r' = 2
        · subst hr'; simp
        · simp [hr', inv.mBnd r']
      pBnd := inv.pBnd
      pcM := fun r' => by
        by_cases hr' : r' = 2
        · subst hr'; simp [ns', hpc]
        · simp [ns', Function.update_of_ne (show metaCta r' ≠ metaCta 2 from fun h => hr' (metaCta_inj h)), Function.update_of_ne hr', inv.pcM r']
      pcP := fun r' => by simp [ns', Function.update_of_ne (Ne.symm (metaCta_ne_pushCta 2 r')), inv.pcP r']
      memInSplits := inv.memInSplits
      memInput0 := inv.memInput0
      memRecvSplits03 := inv.memRecvSplits03
      memRelay2 := inv.memRelay2
      memRecv3 := inv.memRecv3
      memSig := inv.memSig
      cntPe := by rw [htr, counter_val_append, inv.cntPe, hpe_upd]; rfl
      cntGrid := fun r' => by rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r']; rfl
      cntIntra := fun n => by rw [htr, counter_val_append, inv.cntIntra n, hintra_upd n]; rfl
      cntPushDeliv := fun r' => by rw [htr, counter_val_append, inv.cntPushDeliv r']; rfl
      cntFwdDeliv := fun r' => by rw [htr, counter_val_append, inv.cntFwdDeliv r']; rfl
      pendAll := fun o ho => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exact Or.inr (Or.inl ⟨rfl, rfl, rfl, rfl, hnd⟩)
        · rcases inv.pendAll o ho with h1 | ⟨h1, h2, h3, _, h5⟩ | h3 | h4
          · exact Or.inl h1
          · exact Or.inr (Or.inl ⟨h1, h2, h3, rfl, h5⟩)
          · exact Or.inr (Or.inr (Or.inl h3))
          · exact Or.inr (Or.inr (Or.inr h4))
      hasData03 := fun h1 h2 => let ⟨o, ho, rest⟩ := inv.hasData03 h1 h2; ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqData03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exact absurd htr'.symm dataPut03_ne_fwdPut03
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · exact dataPut03_ne_fwdPut03.symm
          · exact inv.uniqData03 xs o post htail htr' o' ho'
      hasFwd03 := fun _ _ => ⟨oNew, List.mem_cons_self, rfl, rfl, rfl⟩
      uniqFwd03 := fun pre o post hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, rfl⟩ := hp
          exact hnotIn o' ho'
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          exfalso; exact hnotIn o (by rw [htail]; simp) htr'
      hasMeta := fun s0 d0 k0 hlt' hd => by
        obtain ⟨o, ho, rest⟩ := inv.hasMeta s0 d0 k0 (by dsimp [ns'] at hlt'; by_cases hs : s0 = 2 <;> [subst hs; skip] <;> simp [Function.update_apply, hpc, *] at hlt' <;> have := d0.isLt <;> have := k0.isLt <;> omega) hd
        exact ⟨o, List.mem_cons_of_mem _ ho, rest⟩
      uniqMeta := fun pre o post s0 d0 k0 hp htr' o' ho' => by
        cases pre with
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at hp; obtain ⟨rfl, _⟩ := hp
          exfalso; fin_cases k0
          · exact splitPut_ne_fwd03 s0 d0 htr'.symm
          · exact offsetPut_ne_fwd03 s0 d0 htr'.symm
        | cons x xs =>
          simp only [List.cons_append, List.cons.injEq] at hp; obtain ⟨rfl, htail⟩ := hp
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho'
          · fin_cases k0
            · exact (splitPut_ne_fwd03 s0 d0).symm
            · exact (offsetPut_ne_fwd03 s0 d0).symm
          · exact inv.uniqMeta xs o post s0 d0 k0 htail htr' o' ho'
      noMetaDelivBefore := fun s0 d0 k0 hle => inv.noMetaDelivBefore s0 d0 k0 (by dsimp [ns'] at hle; by_cases hs : s0 = 2 <;> [subst hs; skip] <;> simp [Function.update_apply, hpc, *] at hle <;> omega)
      noMetaPendBefore := fun o ho s0 d0 k0 htr' => by
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · exfalso; fin_cases k0
          · exact splitPut_ne_fwd03 s0 d0 htr'.symm
          · exact offsetPut_ne_fwd03 s0 d0 htr'.symm
        · have := inv.noMetaPendBefore o ho s0 d0 k0 htr'
          dsimp [ns']; by_cases hs : s0 = 2 <;> [subst hs; skip] <;> simp [Function.update_apply, hpc, *] <;> omega
      noMetaPendAt12 := fun r' hle o ho => by
        have hle0 : ns.mPC r' ≤ 12 := by dsimp [ns'] at hle; by_cases hr' : r' = 2 <;> [subst hr'; skip] <;> simp [Function.update_apply, hpc, *] at hle <;> omega
        simp only [List.mem_cons] at ho
        rcases ho with rfl | ho
        · intro heq; have := metaCta_inj heq; subst this; omega
        · exact inv.noMetaPendAt12 r' hle0 o ho }⟩

/-- Step `metaCta r` at `fwdQuiet` (`36`/`40`), `fwdSig` (`37`/`41`), `intraBarBump` (`42`), `intraBarWait` (`43`),
`gr2Bump` (`44`), `gr2Wait` (`45`), `fwdWait` (`46`/`47`). -/
private theorem stepMeta_fwdQuiet {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (dLr : Fin 2) (hpc : ns.mPC r = if dLr = 0 then 36 else 40)
    (hcnt : flags.withHop2Quiet = true → (if dLr = 0 then 2 else 4) ≤ ns.fwdDelivCnt r) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) } s' := by
  have hlt : ns.mPC r < 56 := by fin_cases dLr <;> simp at hpc <;> omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .fwdQuiet dLr := by fin_cases dLr <;> simp [metaStepKind, hpc]
  by_cases hq : flags.withHop2Quiet
  · refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by fin_cases dLr <;> simp at hpc <;> omega))
      (mkStep (metaCta r) (.wait (.delivered (metaCta r)) .ge (if dLr = 0 then 2 else 4) (.shmem .acquire)))
      (by unfold metaFlagStep; rw [hmk]; simp [hq]) s.mem s.mem none ns.sig rfl rfl
      (fun _ hq' => by simp [mkStep, idleSeg] at hq') rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
              (metaCta r) (.delivered (metaCta r)) .ge (if dLr = 0 then 2 else 4) (.shmem .acquire) (ns.fwdDelivCnt r)
              (count?_after_seg_eq (fun _ h => by simp at h) (inv.cntFwdDeliv r)) (hcnt hq)))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun _ h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega)⟩
  · refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by fin_cases dLr <;> simp at hpc <;> omega))
      (mkStep (metaCta r) (.fence .plain)) (by unfold metaFlagStep; rw [hmk]; dsimp only; rw [if_neg hq])
      s.mem s.mem none ns.sig rfl rfl (fun _ hq' => by simp [mkStep, idleSeg] at hq') rfl
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (by intro _ _ _ hacc; simp [mkStep, Event.accesses] at hacc)
      (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
      (by simpa [mkStep, idleSeg] using (Fire.fence (l := fwdLaunch 1 flags reach negParams w)
              (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) .plain))
      inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
      (fun b' hb => by simp [mkStep, Event.bump?] at hb)
      (fun _ h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega)⟩

private theorem stepMeta_fwdSig {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (dLr : Fin 2) (hpc : ns.mPC r = if dLr = 0 then 37 else 41) :
    let d := rankOf (nodeOf r) dLr
    let idx12 : Fin 12 := ⟨10 + (localRankOf r).val, by omega⟩
    ∃ s', NegInv flags initSig reach w
      { ns with
        mPC := Function.update ns.mPC r (ns.mPC r + 1)
        sig := Function.update ns.sig d (Function.update (ns.sig d) idx12 (ns.sig d idx12 + 1)) } s' := by
  intro d idx12
  have hlt : ns.mPC r < 56 := by fin_cases dLr <;> simp at hpc <;> omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .fwdSig dLr := by fin_cases dLr <;> simp [metaStepKind, hpc]
  have hsc : sigCellOf d idx12 = fwdSigCell d (localRankOf r) := sigCellOf_fwd d (localRankOf r)
  let b : Bump := ⟨.word (fwdSigCell d (localRankOf r)), .add, 1, .shmem .release⟩
  let m2 := bumpMem w s.mem b (ns.sig d idx12)
  have hm2 : ∀ q, m2.cell q = if q = fwdSigCell d (localRankOf r) then .of .nat (ns.sig d idx12 + 1) else s.mem.cell q := fun q => by
    by_cases hq : q = fwdSigCell d (localRankOf r)
    · subst hq; dsimp only [m2, bumpMem, b]; simp [SignalOp.apply, w.read_same]
    · rw [if_neg hq]; exact w.read_other _ _ _ _ hq
  refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by fin_cases dLr <;> simp at hpc <;> omega))
    (mkStep (metaCta r) (.bump b)) (by unfold metaFlagStep; rw [hmk]) s.mem m2 (some (.of .nat (ns.sig d idx12))) _ rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [fwdSigCell, isSymm])⟩)
    (by intro _ q _ hacc; simp [mkStep, b, Event.accesses, Bump.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv d idx12)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
    (by simpa [mkStep, idleSeg, b] using (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) b (ns.sig d idx12) (fun _ => by simp [Machine.count?, b, ← hsc, inv.memSig d idx12])))
    (fun r' d' => by rw [hm2, if_neg (by intro h; have := congrArg Addr.region h; simp [inSplitsCell, fwdSigCell] at this)]; exact inv.memInSplits r' d')
    (by rw [hm2, if_neg (by intro h; have := congrArg Addr.region h; simp [inputCell, fwdSigCell] at this)]; exact inv.memInput0)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [recvSplitsCell, fwdSigCell] at this)]; exact inv.memRecvSplits03 h)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [relayCell, fwdSigCell] at this)]; exact inv.memRelay2 h)
    (fun h => by rw [hm2, if_neg (by intro h'; have := congrArg Addr.region h'; simp [recvCell, fwdSigCell] at this)]; exact inv.memRecv3 h)
    (fun r' idx' => by
      rw [hm2]
      by_cases hEq : sigCellOf r' idx' = fwdSigCell d (localRankOf r)
      · rw [if_pos hEq]; rw [← hsc] at hEq; obtain ⟨rfl, rfl⟩ := sigCellOf_inj hEq; simp
      · rw [if_neg hEq]; by_cases hr' : r' = d
        · subst hr'; simp [Function.update_self, Function.update_of_ne (show idx' ≠ idx12 from fun h => hEq (by rw [h, hsc])), inv.memSig d idx']
        · simp [Function.update_of_ne hr', inv.memSig r' idx'])
    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; exact ⟨by simp [peBar], fun _ h => by simp [gridBar] at h, fun _ h => by simp [intraBar] at h, fun _ => by simp, fun _ => by simp⟩)
    (fun _ h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega) (fun h => by fin_cases dLr <;> simp at hpc <;> omega)⟩

private theorem stepMeta_intraBarBump {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 42) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 43 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .intraBarBump := by simp [metaStepKind, hpc]
  let b : Bump := ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩
  refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inr (by omega))
                    (mkStep (metaCta r) (.bump b)) (by unfold metaFlagStep; rw [hmk]) s.mem s.mem none ns.sig rfl rfl
                    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, b, intraBar, Event.accesses, Bump.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, b, intraBar, Event.accesses, Bump.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                    (metaCta r) b (ns.intraBarCnt (nodeOf r))
                    (fun _ => count?_after_seg_eq (fun _ h => by simp [b, intraBar] at h) (inv.cntIntra (nodeOf r)))))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; refine ⟨by intro h; simp [intraBar, peBar] at h; omega, fun r' h => by simp [intraBar, gridBar] at h; omega, fun n h => by simp [intraBar] at h; exact ⟨Fin.ext (by omega), hpc, rfl, rfl⟩, fun _ => by simp [intraBar], fun _ => by simp [intraBar]⟩)
                    (fun _ h => by omega) (fun h => by omega) (fun _ => by simp [mkStep, Event.bump?, b])⟩

private theorem stepMeta_intraBarWait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 43) (hcnt : 2 ≤ ns.intraBarCnt (nodeOf r)) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 44 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .intraBarWait := by simp [metaStepKind, hpc]
  refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inr (by omega))
                    (mkStep (metaCta r) (.wait (intraBar (nodeOf r)) .ge 2 (.atomic .sys .acquire)))
                    (by unfold metaFlagStep; rw [hmk]) s.mem s.mem none ns.sig rfl rfl
                    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, intraBar, Event.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, intraBar, Event.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                    (metaCta r) (intraBar (nodeOf r)) .ge 2 (.atomic .sys .acquire) (ns.intraBarCnt (nodeOf r))
                    (count?_after_seg_eq (fun _ h => by simp [intraBar] at h) (inv.cntIntra (nodeOf r))) hcnt))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                    (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

private theorem stepMeta_gr2Bump {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 44) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 45 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .gr2Bump := by simp [metaStepKind, hpc]
  let b : Bump := ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
  refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inr (by omega))
                    (mkStep (metaCta r) (.bump b)) (by unfold metaFlagStep; rw [hmk]) s.mem s.mem none ns.sig rfl rfl
                    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, b, gridBar, Event.accesses, Bump.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, b, gridBar, Event.accesses, Bump.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep, b] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.bump (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                    (metaCta r) b (ns.gridBarCnt r)
                    (fun _ => count?_after_seg_eq (fun _ h => by simp [b, gridBar] at h) (inv.cntGrid r))))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?, b] at hb; subst hb; refine ⟨by simp [gridBar, peBar], fun r' h => by simp [gridBar] at h; exact ⟨Fin.ext (by omega), Or.inr hpc, rfl, rfl⟩, fun n h => by simp [gridBar, intraBar] at h; omega, fun _ => by simp [gridBar], fun _ => by simp [gridBar]⟩)
                    (fun _ h => by omega) (fun _ => by simp [mkStep, Event.bump?, b]) (fun h => by omega)⟩

private theorem stepMeta_gr2Wait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 45) (hcnt : 4 ≤ ns.gridBarCnt r) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r 46 } s' := by
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .gr2Wait := by simp [metaStepKind, hpc]
  refine ⟨_, by simpa [hpc] using negInv_meta_noPend inv r (by omega) (Or.inr (by omega))
                    (mkStep (metaCta r) (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire)))
                    (by unfold metaFlagStep; rw [hmk]) s.mem s.mem none ns.sig rfl rfl
                    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (by intro _ _ _ hacc; simp [mkStep, gridBar, Event.accesses] at hacc)
                    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
                    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
                    (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
                    (metaCta r) (gridBar r) .ge 4 (.atomic .gpu .acquire) (ns.gridBarCnt r)
                    (count?_after_seg_eq (fun _ h => by simp [gridBar] at h) (inv.cntGrid r)) hcnt))
                    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
                    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
                    (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

private theorem stepMeta_fwdWait {flags initSig reach w ns s} (inv : NegInv flags initSig reach w ns s)
    (r : Fin 4) (srcLr : Fin 2) (hpc : ns.mPC r = 46 + srcLr.val)
    (hsig : 1 ≤ ns.sig r ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩) :
    ∃ s', NegInv flags initSig reach w { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) } s' := by
  have hlt : ns.mPC r < 56 := by have := srcLr.isLt; omega
  have hmk : metaStepKind ⟨ns.mPC r, by omega⟩ = .fwdWait srcLr := by fin_cases srcLr <;> simp [metaStepKind, hpc]
  let idx12 : Fin 12 := ⟨10 + srcLr.val, by have := srcLr.isLt; omega⟩
  have hsc : sigCellOf r idx12 = fwdSigCell r srcLr := sigCellOf_fwd r srcLr
  refine ⟨_, negInv_meta_noPend inv r hlt (Or.inr (by omega))
    (mkStep (metaCta r) (.wait (.word (fwdSigCell r srcLr)) .ge 1 (waitMode flags.shmemWaits)))
    (by unfold metaFlagStep; rw [hmk]) s.mem s.mem (some (.of .nat (ns.sig r idx12))) ns.sig rfl rfl
    (fun _ hq => by simp [mkStep, idleSeg] at hq) rfl
    (by intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [fwdSigCell, isSymm])⟩)
    (by intro _ q _ hacc; simp [mkStep, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; rw [← hsc]; exact negInv_not_inFlight_sig inv r idx12)
    (negInv_no_pending_fence_non_pe inv (fun _ _ h => by simp [mkStep] at h))
    (by simpa [mkStep, idleSeg] using (Fire.wait (l := fwdLaunch 1 flags reach negParams w)
            (s := { mem := s.mem, history := s.history ++ [.segment (metaCta r) ∅ ∅], pending := s.pending })
            (metaCta r) (.word (fwdSigCell r srcLr)) .ge 1 (waitMode flags.shmemWaits) (ns.sig r idx12)
            (by simp [Machine.count?, ← hsc, inv.memSig r idx12]) hsig))
    inv.memInSplits inv.memInput0 inv.memRecvSplits03 inv.memRelay2 inv.memRecv3 inv.memSig
    (fun b' hb => by simp [mkStep, Event.bump?] at hb)
    (fun _ h => by omega) (fun h => by omega) (fun h => by omega)⟩

/-! ### Reusable Phase-0 prologue (all 4 PEs pass C8 zeroing + opening PE bar + buildMeta + GR1) -/

private theorem negInv_after_prologue (flags : FwdFlags) (initSig : Nat) (reach : ShmemReach) (w : CellWrites) :
    ∃ s, NegInv flags initSig reach w
      { NegState.init initSig with
        mPC := fun _ => 16
        pPC := fun _ => 2
        sig := fun _ _ => if flags.withC8Zero then 0 else initSig } s := by
  have inv0 := negInv_init flags initSig reach w
  -- C8 zero all 4 ranks (0 -> 12)
  obtain ⟨s1, inv1⟩ := stepMeta_c8ZeroAll inv0 0 rfl
  obtain ⟨s2, inv2⟩ := stepMeta_c8ZeroAll inv1 1 (by simp [NegState.init])
  obtain ⟨s3, inv3⟩ := stepMeta_c8ZeroAll inv2 2 (by simp [NegState.init])
  obtain ⟨s4, inv4⟩ := stepMeta_c8ZeroAll inv3 3 (by simp [NegState.init])
  -- peOpenBump all 4 ranks (12 -> 13)
  obtain ⟨s5, inv5⟩ := stepMeta_peOpenBump inv4 0 (by simp)
  obtain ⟨s6, inv6⟩ := stepMeta_peOpenBump inv5 1 (by simp)
  obtain ⟨s7, inv7⟩ := stepMeta_peOpenBump inv6 2 (by simp)
  obtain ⟨s8, inv8⟩ := stepMeta_peOpenBump inv7 3 (by simp)
  -- peOpenWait all 4 ranks (13 -> 14)
  obtain ⟨s9, inv9⟩ := stepMeta_peOpenWait inv8 0 (by simp) (by intro _; simp [NegState.peBarCnt])
  obtain ⟨s10, inv10⟩ := stepMeta_peOpenWait inv9 1 (by simp) (by intro _; simp [NegState.peBarCnt])
  obtain ⟨s11, inv11⟩ := stepMeta_peOpenWait inv10 2 (by simp) (by intro _; simp [NegState.peBarCnt])
  obtain ⟨s12, inv12⟩ := stepMeta_peOpenWait inv11 3 (by simp) (by intro _; simp [NegState.peBarCnt])
  -- buildMetaGr1Bump + push gr1Bump + gr1Wait all 4 ranks (meta 14->16, push 0->2)
  obtain ⟨s13, inv13⟩ := stepMeta_buildGr1Bump inv12 0 (by simp)
  obtain ⟨s14, inv14⟩ := stepMeta_buildGr1Bump inv13 1 (by simp)
  obtain ⟨s15, inv15⟩ := stepMeta_buildGr1Bump inv14 2 (by simp)
  obtain ⟨s16, inv16⟩ := stepMeta_buildGr1Bump inv15 3 (by simp)
  obtain ⟨s17, inv17⟩ := stepPush_gr1Bump inv16 0 (by simp [NegState.init])
  obtain ⟨s18, inv18⟩ := stepPush_gr1Bump inv17 1 (by simp [NegState.init])
  obtain ⟨s19, inv19⟩ := stepPush_gr1Bump inv18 2 (by simp [NegState.init])
  obtain ⟨s20, inv20⟩ := stepPush_gr1Bump inv19 3 (by simp [NegState.init])
  obtain ⟨s21, inv21⟩ := stepMeta_gr1Wait inv20 0 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s22, inv22⟩ := stepMeta_gr1Wait inv21 1 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s23, inv23⟩ := stepMeta_gr1Wait inv22 2 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s24, inv24⟩ := stepMeta_gr1Wait inv23 3 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s25, inv25⟩ := stepPush_gr1Wait inv24 0 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s26, inv26⟩ := stepPush_gr1Wait inv25 1 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s27, inv27⟩ := stepPush_gr1Wait inv26 2 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s28, inv28⟩ := stepPush_gr1Wait inv27 3 (by simp) (by simp [NegState.gridBarCnt])
  refine ⟨s28, ?_⟩
  convert inv28 using 1
  dsimp only [NegState.init]
  congr 1
  · ext r'; fin_cases r' <;> simp [Function.update_apply]
  · ext r'; fin_cases r' <;> simp [Function.update_apply]
  · ext r' idx'; cases hc : flags.withC8Zero <;> (fin_cases r' <;> simp [Function.update_apply, hc])

/-- Helper: advance `pushCta r` (`r ≠ 0`) through steps `2..12` (all 4 empty `dataPut`s delivered, both `relaySig`s bumped). -/
private theorem stepPush_nonZero_through_relays {flags initSig reach w ns s}
    (inv : NegInv flags initSig reach w ns s) (r : Fin 4) (hr : r ≠ 0) (hpc : ns.pPC r = 2)
    (hpd0 : ns.pushDeliv r = 0) :
    let rl0 := relayOf r 0
    let rl1 := relayOf r 1
    let idxR : Fin 12 := ⟨8 + (nodeOf r).val, by omega⟩
    ∃ s', NegInv flags initSig reach w
      { ns with
        pPC := Function.update ns.pPC r 12
        pushDeliv := Function.update ns.pushDeliv r 4
        sig := fun d' idx' =>
          if (d' = rl0 ∨ d' = rl1) ∧ idx' = idxR then ns.sig d' idx' + 1 else ns.sig d' idx' } s' := by
  intro rl0 rl1 idxR
  obtain ⟨s1, inv1⟩ := stepPush_emptyData inv r 0 0 (by simpa using hpc) (fun h => hr h.1)
  obtain ⟨s2, inv2⟩ := stepPush_emptyData inv1 r 0 1 (by simp [hpc]) (fun h => hr h.1)
  obtain ⟨s3, inv3⟩ := stepPush_fence inv2 r 0 (by simp [hpc])
  obtain ⟨s4, inv4⟩ := stepPush_hop1Quiet inv3 r 0 (by simp [hpc]) (by intro _; simp [hpd0])
  obtain ⟨s5, inv5⟩ := stepPush_relaySig inv4 r 0 (by simp [hpc])
  obtain ⟨s6, inv6⟩ := stepPush_emptyData inv5 r 1 0 (by simp [hpc]) (fun h => hr h.1)
  obtain ⟨s7, inv7⟩ := stepPush_emptyData inv6 r 1 1 (by simp [hpc]) (fun h => hr h.1)
  obtain ⟨s8, inv8⟩ := stepPush_fence inv7 r 1 (by simp [hpc])
  obtain ⟨s9, inv9⟩ := stepPush_hop1Quiet inv8 r 1 (by simp [hpc]) (by intro _; simp [hpd0])
  obtain ⟨s10, inv10⟩ := stepPush_relaySig inv9 r 1 (by simp [hpc])
  refine ⟨s10, ?_⟩
  have hrlNe : rl0 ≠ rl1 := by
    intro h; have := congrArg nodeOf h; simp [rl0, rl1, relayOf, nodeOf_rankOf] at this
  convert inv10 using 1
  congr 1
  · ext r'; by_cases h : r' = r <;> simp [Function.update_apply, h, hpc]
  · ext d' idx'
    have hrlNe' : relayOf r 0 ≠ relayOf r 1 := hrlNe
    by_cases h1 : d' = rl1
    · subst h1; by_cases hi : idx' = idxR
      · subst hi; simp [Function.update_apply, rl0, rl1, idxR, hrlNe'.symm]
      · simp [Function.update_apply, rl0, rl1, idxR, hi, hrlNe'.symm]
    · by_cases h0 : d' = rl0
      · subst h0; by_cases hi : idx' = idxR
        · subst hi; simp [Function.update_apply, rl0, rl1, idxR, hrlNe']
        · simp [Function.update_apply, rl0, rl1, idxR, hrlNe', hi]
      · simp [Function.update_apply, h0, h1, rl0, rl1]
  · ext r'; by_cases h : r' = r <;> simp [Function.update_apply, h, hpd0]

/-- Helper: advance all 4 ranks through metadata exchange (`16..24`, all delivered). -/
private theorem negInv_after_allMeta (flags : FwdFlags) (reach : ShmemReach) (w : CellWrites)
    (hc8 : flags.withC8Zero = true) :
    ∃ s, NegInv flags 0 reach w
      { NegState.init 0 with
        mPC := fun _ => 24
        pPC := fun _ => 2
        metaDeliv := fun _ _ _ => true
        sig := fun _ idx => if idx.val < 8 then 1 else 0 } s := by
  obtain ⟨s0, inv0⟩ := negInv_after_prologue flags 0 reach w
  obtain ⟨s1, inv1⟩ := stepMeta_allMetaPutsDeliver inv0 0 rfl
  obtain ⟨s2, inv2⟩ := stepMeta_allMetaPutsDeliver inv1 1 (by simp)
  obtain ⟨s3, inv3⟩ := stepMeta_allMetaPutsDeliver inv2 2 (by simp)
  obtain ⟨s4, inv4⟩ := stepMeta_allMetaPutsDeliver inv3 3 (by simp)
  refine ⟨s4, ?_⟩
  convert inv4 using 1
  dsimp only [NegState.init]
  congr 1
  · ext r'; fin_cases r' <;> simp [Function.update_apply]
  · ext d' idx'; fin_cases idx' <;> simp [hc8]
  · ext s' d' k'; fin_cases s' <;> simp

/-! ## 4. Negative 1 — Hop-1 C2 reverted (`withHop1Quiet = false`, pinned L222–226 / repaired L241) -/

/-- **P6 Negative 1 (Hop-1 C2 reverted, `flagsNoHop1Quiet`, arbitrary `reach : ShmemReach`):**
omitting `pushCta`'s Hop-1 `quiet` before `relaySigCell` `signal_op` reaches:
1. a prefix `mid` where `dataPut 0 negParams 0 3` is still `InFlight` with stale `relayCell 2 0 = bf16Cell 7`
   (`≠ bf16Cell 9 = inputCell 0 0`) while relay `metaCta 2` has already initiated Hop-2 `fwdPut 0 negParams 0 3`;
2. continuing two delivery steps (`dataPut` at `i`, `fwdPut` at `i + 1`) produces an explicit signed
   `DataRace` on `negParams.relayDataCell 0 0 3 0`, refuting `DRF`, `Safe`, and `ImplementsAll`. -/
theorem forwarding_no_hop1_quiet_stale_and_race (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (fwdLaunch 1 flagsNoHop1Quiet reach negParams w)
        ((fwdLaunch 1 flagsNoHop1Quiet reach negParams w).initial negInit) sched mid ∧
      InFlight mid.trace (negParams.relayDataCell 0 0 3 0) ∧
      mid.mem.cell (negParams.relayDataCell 0 0 3 0) = bf16Cell 7 ∧
      negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 ∧
      ∃ o ∈ mid.pending, o.transfer = fwdPut 0 negParams 0 3) ∧
    (∃ sched final,
      Run (fwdLaunch 1 flagsNoHop1Quiet reach negParams w)
        ((fwdLaunch 1 flagsNoHop1Quiet reach negParams w).initial negInit) sched final ∧
      DataRace (fwdLaunch 1 flagsNoHop1Quiet reach negParams w) final.history) ∧
    ¬ DRF (fwdLaunch 1 flagsNoHop1Quiet reach negParams w) negInit ∧
    ¬ Safe (fwdLaunch 1 flagsNoHop1Quiet reach negParams w) negInit ∧
    ¬ ImplementsAll (fwdLaunch 1 flagsNoHop1Quiet reach negParams w) negInit
      (Postcondition 1 negParams negInit) := by
  let l := fwdLaunch 1 flagsNoHop1Quiet reach negParams w
  obtain ⟨s0, inv0⟩ := negInv_after_allMeta flagsNoHop1Quiet reach w rfl
  -- pushCta 0: steps 2..11 keeping dataPut 0 3 PENDING! (withHop1Quiet = false)
  obtain ⟨s1, inv1⟩ := stepPush_emptyData inv0 0 0 0 rfl (by simp [rankOf])
  obtain ⟨s2, inv2⟩ := stepPush_emptyData inv1 0 0 1 (by simp) (by simp [rankOf])
  obtain ⟨s3, inv3⟩ := stepPush_fence inv2 0 0 (by simp)
  obtain ⟨s4, inv4⟩ := stepPush_hop1Quiet inv3 0 0 (by simp) (by intro h; simp [flagsNoHop1Quiet] at h)
  obtain ⟨s5, inv5⟩ := stepPush_relaySig inv4 0 0 (by simp)
  obtain ⟨s6, inv6⟩ := stepPush_emptyData inv5 0 1 0 (by simp) (by simp [rankOf])
  obtain ⟨s7, inv7⟩ := stepPush_data03 inv6 (by simp) rfl rfl
  obtain ⟨s8, inv8⟩ := stepPush_fence inv7 0 1 (by simp)
  obtain ⟨s9, inv9⟩ := stepPush_hop1Quiet inv8 0 1 (by simp) (by intro h; simp [flagsNoHop1Quiet] at h)
  obtain ⟨s10, inv10⟩ := stepPush_relaySig inv9 0 1 (by simp)
  -- pushCta 2: steps 2..11 (signals relaySigCell 2 1)
  obtain ⟨s11, inv11⟩ := stepPush_nonZero_through_relays inv10 2 (by decide) (by simp) (by simp [NegState.init])
  -- metaCta 2: metaWait 24..31, computeOutRelayWait0 32, relayWait1 33, empty fwdPut 34..35, fwdQuiet 36, fwdSig 37, fwdPut 0 3 at 38!
  obtain ⟨s12, inv12⟩ := stepMeta_allMetaWaits inv11 2 24 (Or.inl rfl) rfl (fun src kk => by
    have hlt : src.val * 2 + kk.val < 8 := by have := src.isLt; have := kk.isLt; omega
    simp [Function.update_apply, hlt, nodeOf, relayOf, localRankOf, rankOf]; split_ifs <;> omega)
  obtain ⟨s13, inv13⟩ := stepMeta_computeOutRelayWait0 inv12 2 (by simp) (fun _ => ⟨rfl, rfl⟩) (by
    simp [relayOf, nodeOf, localRankOf, rankOf, Function.update_apply])
  obtain ⟨s14, inv14⟩ := stepMeta_relayWait1 inv13 2 (by simp) (by
    simp [relayOf, nodeOf, localRankOf, rankOf, Function.update_apply])
  obtain ⟨s15, inv15⟩ := stepMeta_emptyFwd inv14 2 0 0 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s16, inv16⟩ := stepMeta_emptyFwd inv15 2 1 0 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s17, inv17⟩ := stepMeta_fwdQuiet inv16 2 0 (by simp) (by intro _; simp [NegState.init])
  obtain ⟨s18, inv18⟩ := stepMeta_fwdSig inv17 2 0 (by simp)
  obtain ⟨mid, invMid⟩ := stepMeta_fwd03 inv18 (by simp) rfl rfl
  -- Witness 1: stale InFlight relayCell 2 0 while fwdPut 0 3 is pending!
  obtain ⟨schedMid, runMid⟩ := invMid.reachCfg
  obtain ⟨oD, hoD, _, htrD, _⟩ := invMid.hasData03 rfl rfl
  obtain ⟨oF, hoF, _, htrF, _⟩ := invMid.hasFwd03 rfl rfl
  have hInFlight : InFlight mid.trace (negParams.relayDataCell 0 0 3 0) :=
    inFlight_of_mem_pending runMid hoD (by rw [htrD, negParams_dataPut_0_3, negParams_relayDataCell_0_3]; simp)
  have hStale : mid.mem.cell (negParams.relayDataCell 0 0 3 0) = bf16Cell 7 := by
    rw [negParams_relayDataCell_0_3]; exact invMid.memRelay2 rfl
  have hSrc : negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 := by
    rw [negParams_sendDataCell_0_3]; simp [negInit, negInitWithSig, inputCell]
  -- Witness 2: deliver dataPut 0 3 at i, then deliver fwdPut 0 3 at i + 1 -> adjacent DataRace!
  obtain ⟨sD, stD, invD, hhistD⟩ := deliverData03 invMid rfl rfl
  obtain ⟨oF', hoF', hownF', htrF', hvalsF'⟩ := invD.hasFwd03 rfl rfl
  obtain ⟨preF, postF, hpendF⟩ := List.append_of_mem hoF'
  let bF : Bump := ⟨.delivered (metaCta 2), .add, 1, .shmem .release⟩
  have hcompF : oF'.transfer.completion = some bF := by rw [htrF', negParams_fwdPut_0_3]
  let oldF := Counter.value l.initialCount sD.trace bF.counter
  have hstepF := step.deliver (l := l) (s := sD) (old := oldF) hpendF hcompF
    (fun _ => rfl)
    (fun prior hpr hfb => by
      have := negInv_no_blocking invD prior (by rw [hpendF]; simp only [List.mem_append, List.mem_cons] at hpr ⊢; tauto)
      exact Bool.noConfusion (this.symm.trans hfb.1))
    (fun q hq => by simp [bF] at hq)
    (by
      intro _ q _ hacc; rw [hownF']; rw [htrF', negParams_fwdPut_0_3] at hacc
      simp [Event.accesses, Bump.accesses] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact ⟨trivial, Or.inr (by simp [l, fwdLaunch, recvCell, isSymm])⟩
      · exact ⟨trivial, Or.inl rfl⟩)
    (by
      intro _ q _ hacc other hoth hmem
      have hothIn : other ∈ sD.pending := by rw [hpendF]; simp only [List.mem_append, List.mem_cons] at hoth ⊢; tauto
      have huniq := invD.uniqFwd03 preF oF' postF hpendF htrF' other hoth
      rw [htrF', negParams_fwdPut_0_3] at hacc; simp [Event.accesses, Bump.accesses] at hacc
      rcases invD.pendAll other hothIn with ⟨_, _, _, _, hdF⟩ | ⟨_, htr', _⟩ | ⟨_, _, _, htr', _⟩ | ⟨_, _, _, htr', _⟩
      · simp at hdF
      · exact huniq htr'
      · rw [htr'] at hmem; simp [splitPut] at hmem; subst hmem
        rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvSplitsCell, recvCell, relayCell] at h1
      · rw [htr'] at hmem; simp [offsetPut] at hmem; subst hmem
        rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvOffsetsCell, recvCell, relayCell] at h1)
  obtain ⟨schedD, runD⟩ := invD.reachCfg
  let final : Config Nat :=
    { sD with
      mem := deliverMemory w sD.toMachine oF' bF oldF
      pending := preF ++ postF
      history := sD.history ++ [.delivered oF'.owner oF'.transfer oF'.start] }
  have hrunFin : Run l (l.initial negInit) (schedD ++ [.delivery oF'.start]) final :=
    run_append runD (.cons hstepF (.nil _))
  have hRace : DataRace l final.history := by
    let idx := mid.history.length
    have hfinHist : final.history = mid.history ++ [.delivered (pushCta 0) (dataPut 0 negParams 0 3) stD, .delivered (metaCta 2) (fwdPut 0 negParams 0 3) oF'.start] := by
      simp [final, hhistD, hownF', htrF']
    have hi : final.history[idx]? = some (.delivered (pushCta 0) (dataPut 0 negParams 0 3) stD) := by
      rw [hfinHist, List.getElem?_append_right (le_refl _)]; simp [idx]
    have hj : final.history[idx + 1]? = some (.delivered (metaCta 2) (fwdPut 0 negParams 0 3) oF'.start) := by
      rw [hfinHist, List.getElem?_append_right (by omega)]; simp [idx]
    refine ⟨idx, idx + 1, _, _, relayCell 2 0, .store, .load, .plain, .plain, Nat.lt_succ_self _, hi, hj, ?_, ?_, ?_, ?_, ?_⟩
    · simp [Occurrence.access, Event.accesses, negParams_dataPut_0_3]
    · simp [Occurrence.access, Event.accesses, negParams_fwdPut_0_3]
    · simp [AccessKind.writes]
    · intro h; simp [Mode.AtomicFor] at h
    · exact not_hb_delivered_to_delivered hi hj
  have hNotDrf : ¬ DRF l negInit := fun h => h _ _ hrunFin hRace
  exact ⟨⟨schedMid, mid, runMid, hInFlight, hStale, hSrc, ⟨oF, hoF, htrF⟩⟩,
    ⟨_, final, hrunFin, hRace⟩, hNotDrf, fun h => hNotDrf h.2.1, fun h => hNotDrf h.1.2.1⟩

/-! ## 5. Negative 2 — Hop-2 C11 `quiet` omitted (`withHop2Quiet = false`, repaired L303) -/

/-- Reachable prefix on `flagsNoHop2Quiet` where `metaCta 3` is `.ready 56` (`localCopySeg 0 negParams 3 0`)
while `fwdPut 0 negParams 0 3` is still `InFlight` with stale `recvCell 3 0 = bf16Cell 7`. -/
private theorem no_hop2_quiet_prefix (reach : ShmemReach) (w : CellWrites) :
    ∃ ns mid, NegInv flagsNoHop2Quiet 0 reach w ns mid ∧
      ns.mPC 3 = 56 ∧ ns.dataDeliv = true ∧ ns.fwdInit = true ∧ ns.fwdDeliv = false := by
  obtain ⟨s0, inv0⟩ := negInv_after_allMeta flagsNoHop2Quiet reach w rfl
  -- pushCta 0: steps 2..11 WITH dataPut 0 3 DELIVERED (Hop-1 is intact!)
  obtain ⟨s1, inv1⟩ := stepPush_emptyData inv0 0 0 0 rfl (by simp [rankOf])
  obtain ⟨s2, inv2⟩ := stepPush_emptyData inv1 0 0 1 (by simp) (by simp [rankOf])
  obtain ⟨s3, inv3⟩ := stepPush_fence inv2 0 0 (by simp)
  obtain ⟨s4, inv4⟩ := stepPush_hop1Quiet inv3 0 0 (by simp) (by intro _; simp [NegState.init])
  obtain ⟨s5, inv5⟩ := stepPush_relaySig inv4 0 0 (by simp)
  obtain ⟨s6, inv6⟩ := stepPush_emptyData inv5 0 1 0 (by simp) (by simp [rankOf])
  obtain ⟨s7, inv7⟩ := stepPush_data03 inv6 (by simp) rfl rfl
  obtain ⟨s8, _, inv8, _⟩ := deliverData03 inv7 rfl rfl
  obtain ⟨s9, inv9⟩ := stepPush_fence inv8 0 1 (by simp)
  obtain ⟨s10, inv10⟩ := stepPush_hop1Quiet inv9 0 1 (by simp) (by intro _; simp [NegState.init])
  obtain ⟨s11, inv11⟩ := stepPush_relaySig inv10 0 1 (by simp)
  -- pushCta 1, 2, 3: steps 2..11 (deliver empty puts, signal relays)
  have inv11' : NegInv flagsNoHop2Quiet 0 reach w
      { NegState.init 0 with
        mPC := fun _ => 24
        pPC := Function.update (fun _ => 2) 0 12
        metaDeliv := fun _ _ _ => true
        dataInit := true
        dataDeliv := true
        pushDeliv := Function.update (fun _ => 0) 0 4
        sig := fun d' idx' =>
          if idx'.val < 8 then 1
          else if (d' = 0 ∨ d' = 2) ∧ idx'.val = 8 then 1 else 0 } s11 := by
    convert inv11 using 1
    dsimp only [NegState.init]
    congr 1
    · ext r'; fin_cases r' <;> simp [Function.update_apply]
    · ext d' idx'
      by_cases h8 : idx'.val < 8
      · have hne8 : idx' ≠ (8 : Fin 12) := fun h => by subst h; omega
        fin_cases d' <;> simp [Function.update_apply, relayOf, nodeOf, localRankOf, rankOf, h8, hne8]
      · by_cases h8e : idx'.val = 8
        · have hidx : idx' = (8 : Fin 12) := Fin.ext h8e
          rw [hidx]; fin_cases d' <;> simp [Function.update_apply, relayOf, nodeOf, localRankOf, rankOf]
        · have hne8 : idx' ≠ (8 : Fin 12) := fun h => h8e (congrArg Fin.val h)
          fin_cases d' <;> simp [Function.update_apply, relayOf, nodeOf, localRankOf, rankOf, h8, h8e, hne8]
    · ext r'; fin_cases r' <;> simp [Function.update_apply]
  obtain ⟨s12, inv12⟩ := stepPush_nonZero_through_relays inv11' 1 (by decide) (by simp) (by simp)
  obtain ⟨s13, inv13⟩ := stepPush_nonZero_through_relays inv12 2 (by decide) (by simp) (by simp)
  obtain ⟨s14, inv14⟩ := stepPush_nonZero_through_relays inv13 3 (by decide) (by simp) (by simp)
  have inv14' : NegInv flagsNoHop2Quiet 0 reach w
      { NegState.init 0 with
        mPC := fun _ => 24
        pPC := fun _ => 12
        metaDeliv := fun _ _ _ => true
        dataInit := true
        dataDeliv := true
        pushDeliv := fun _ => 4
        sig := fun _ idx' => if idx'.val < 10 then 1 else 0 } s14 := by
    convert inv14 using 1
    dsimp only [NegState.init]
    congr 1
    · ext r'; fin_cases r' <;> simp [Function.update_apply]
    · ext d' idx'
      by_cases h8 : idx'.val < 8
      · have hne8 : idx' ≠ (8 : Fin 12) := fun h => by subst h; omega
        have hne9 : idx' ≠ (9 : Fin 12) := fun h => by subst h; omega
        have h10 : idx'.val < 10 := by omega
        simp [Function.update_apply, relayOf, nodeOf, localRankOf, rankOf, h8, h10, hne8, hne9]
      · by_cases h8e : idx'.val = 8
        · have hidx : idx' = (8 : Fin 12) := Fin.ext h8e
          rw [hidx]; fin_cases d' <;> simp [Function.update_apply, relayOf, nodeOf, localRankOf, rankOf]
        · by_cases h9e : idx'.val = 9
          · have hidx : idx' = (9 : Fin 12) := Fin.ext h9e
            rw [hidx]; fin_cases d' <;> simp [Function.update_apply, relayOf, nodeOf, localRankOf, rankOf]
          · have hne8 : idx' ≠ (8 : Fin 12) := fun h => h8e (congrArg Fin.val h)
            have hne9 : idx' ≠ (9 : Fin 12) := fun h => h9e (congrArg Fin.val h)
            have hge10 : ¬ idx'.val < 10 := by omega
            simp [Function.update_apply, relayOf, nodeOf, localRankOf, rankOf, h8, h8e, hne8, hne9, hge10]
    · ext r'; fin_cases r' <;> simp [Function.update_apply]
  -- pushCta 3 bumps GR2 (step 12)
  obtain ⟨s15, inv15⟩ := stepPush_gr2 inv14' 3 (by simp)
  -- metaCta 2: steps 24..42 keeping fwdPut 0 3 PENDING (withHop2Quiet = false!), signals fwdSigCell 3 0, bumps intraBar 1
  obtain ⟨s16, inv16⟩ := stepMeta_allMetaWaits inv15 2 24 (Or.inl rfl) rfl (fun src kk => by
    have hlt : src.val * 2 + kk.val < 10 := by have := src.isLt; have := kk.isLt; omega
    simp [hlt])
  obtain ⟨s17, inv17⟩ := stepMeta_computeOutRelayWait0 inv16 2 (by simp) (fun _ => ⟨rfl, rfl⟩) (by simp)
  obtain ⟨s18, inv18⟩ := stepMeta_relayWait1 inv17 2 (by simp) (by simp)
  obtain ⟨s19, inv19⟩ := stepMeta_emptyFwd inv18 2 0 0 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s20, inv20⟩ := stepMeta_emptyFwd inv19 2 1 0 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s21, inv21⟩ := stepMeta_fwdQuiet inv20 2 0 (by simp) (by intro h; simp [flagsNoHop2Quiet] at h)
  obtain ⟨s22, inv22⟩ := stepMeta_fwdSig inv21 2 0 (by simp)
  obtain ⟨s23, inv23⟩ := stepMeta_fwd03 inv22 (by simp) rfl rfl
  obtain ⟨s24, inv24⟩ := stepMeta_emptyFwd inv23 2 1 1 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s25, inv25⟩ := stepMeta_fwdQuiet inv24 2 1 (by simp) (by intro h; simp [flagsNoHop2Quiet] at h)
  obtain ⟨s26, inv26⟩ := stepMeta_fwdSig inv25 2 1 (by simp)
  obtain ⟨s27, inv27⟩ := stepMeta_intraBarBump inv26 2 (by simp)
  -- metaCta 3: steps 24..55! (passes metaWait, relayWait 0/1, empty fwdPuts, fwdSig 1 -> fwdSigCell 3 1 = 1, intraBar, gr2, fwdWait 0/1, c14MetaWait -> lands at 56!)
  obtain ⟨s28, inv28⟩ := stepMeta_allMetaWaits inv27 3 24 (Or.inl rfl) (by simp) (fun src kk => by
    have hlt : src.val * 2 + kk.val < 10 := by have := src.isLt; have := kk.isLt; omega
    simp [Function.update_apply, hlt, rankOf, nodeOf, localRankOf])
  obtain ⟨s29, inv29⟩ := stepMeta_computeOutRelayWait0 inv28 3 (by simp) (fun _ => ⟨rfl, rfl⟩) (by
    simp [relayOf, nodeOf, localRankOf, rankOf, Function.update_apply])
  obtain ⟨s30, inv30⟩ := stepMeta_relayWait1 inv29 3 (by simp) (by
    simp [relayOf, nodeOf, localRankOf, rankOf, Function.update_apply])
  obtain ⟨s31, inv31⟩ := stepMeta_emptyFwd inv30 3 0 0 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s32, inv32⟩ := stepMeta_emptyFwd inv31 3 1 0 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s33, inv33⟩ := stepMeta_fwdQuiet inv32 3 0 (by simp) (by intro h; simp [flagsNoHop2Quiet] at h)
  obtain ⟨s34, inv34⟩ := stepMeta_fwdSig inv33 3 0 (by simp)
  obtain ⟨s35, inv35⟩ := stepMeta_emptyFwd inv34 3 0 1 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s36, inv36⟩ := stepMeta_emptyFwd inv35 3 1 1 (by simp) (by simp [rankOf, nodeOf, localRankOf])
  obtain ⟨s37, inv37⟩ := stepMeta_fwdQuiet inv36 3 1 (by simp) (by intro h; simp [flagsNoHop2Quiet] at h)
  obtain ⟨s38, inv38⟩ := stepMeta_fwdSig inv37 3 1 (by simp)
  obtain ⟨s39, inv39⟩ := stepMeta_intraBarBump inv38 3 (by simp)
  obtain ⟨s40, inv40⟩ := stepMeta_intraBarWait inv39 3 (by simp) (by simp [NegState.intraBarCnt, nodeOf, rankOf])
  obtain ⟨s41, inv41⟩ := stepMeta_gr2Bump inv40 3 (by simp)
  obtain ⟨s42, inv42⟩ := stepMeta_gr2Wait inv41 3 (by simp) (by simp [NegState.gridBarCnt])
  obtain ⟨s43, inv43⟩ := stepMeta_fwdWait inv42 3 0 (by simp) (by
    simp [relayOf, nodeOf, localRankOf, rankOf, Function.update_apply])
  obtain ⟨s44, inv44⟩ := stepMeta_fwdWait inv43 3 1 (by simp) (by
    simp [relayOf, nodeOf, localRankOf, rankOf, Function.update_apply])
  obtain ⟨s45, inv45⟩ := stepMeta_allMetaWaits inv44 3 48 (Or.inr rfl) (by simp) (fun src kk => by
    have hlt : src.val * 2 + kk.val < 10 := by have := src.isLt; have := kk.isLt; omega
    simp [Function.update_apply, hlt, rankOf, nodeOf, localRankOf])
  exact ⟨_, s45, inv45, by simp, rfl, rfl, rfl⟩

/-- **P6 Negative 2a (Hop-2 C11 `quiet` omitted, `flagsNoHop2Quiet`, arbitrary `reach`):**
reaches an `InFlight` stale `fwd_buffer` cell (`bf16Cell 7 ≠ bf16Cell 9`) and literal `Fault` (`¬ Safe`). -/
theorem forwarding_no_hop2_quiet_stale_inflight_fault (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (fwdLaunch 1 flagsNoHop2Quiet reach negParams w)
        ((fwdLaunch 1 flagsNoHop2Quiet reach negParams w).initial negInit) sched mid ∧
      InFlight mid.trace (negParams.recvDataCell 0 0 3 0) ∧
      mid.mem.cell (negParams.recvDataCell 0 0 3 0) = bf16Cell 7 ∧
      negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 ∧
      Fault (fwdLaunch 1 flagsNoHop2Quiet reach negParams w) mid) ∧
    ¬ Safe (fwdLaunch 1 flagsNoHop2Quiet reach negParams w) negInit := by
  let l := fwdLaunch 1 flagsNoHop2Quiet reach negParams w
  obtain ⟨ns, mid, invMid, hpc3, _, hfi, hfd⟩ := no_hop2_quiet_prefix reach w
  obtain ⟨sched, runMid⟩ := invMid.reachCfg
  obtain ⟨oF, hoF, _, htrF, _⟩ := invMid.hasFwd03 hfi hfd
  have hInFlight : InFlight mid.trace (negParams.recvDataCell 0 0 3 0) :=
    inFlight_of_mem_pending runMid hoF (by rw [htrF, negParams_fwdPut_0_3, negParams_recvDataCell_0_3]; simp)
  have hStale : mid.mem.cell (negParams.recvDataCell 0 0 3 0) = bf16Cell 7 := by
    rw [negParams_recvDataCell_0_3]; exact invMid.memRecv3 hfd
  have hSrc : negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 := by
    rw [negParams_sendDataCell_0_3]; simp [negInit, negInitWithSig, inputCell]
  have hFault : Fault l mid := by
    refine Or.inl ⟨metaCta 3, .ready 56, ?_, ?_, trivial⟩
    · rw [invMid.pcM 3, hpc3]
    · rintro ⟨next, hst⟩
      cases hst with
      | segment atPC code _ access _ =>
        rw [invMid.pcM 3, hpc3] at atPC; injection atPC with h1; injection h1 with hpcEq; subst hpcEq
        have hseg : (l.program (metaCta 3)).segment 56 = localCopySeg 0 negParams 3 0 := by
          simp [l, fwdLaunch, planOf, metaPlan_getElem?, metaFlagStep, metaStepKind]
        rw [hseg] at code; subst code
        have hmem : negParams.recvDataCell 0 0 3 0 ∈ (localCopySeg 0 negParams 3 0).reads mid.mem ∪ (localCopySeg 0 negParams 3 0).writes mid.mem := by
          left; exact ⟨0, Or.inr (Or.inr ⟨0, by decide, rfl⟩)⟩
        exact (access _ hmem).2 hInFlight
      | fire atPC _ _ => rw [invMid.pcM 3] at atPC; cases atPC
  exact ⟨⟨sched, mid, runMid, hInFlight, hStale, hSrc, hFault⟩, fun hSafe => hSafe.2.2 sched mid runMid hFault⟩

/-- **P6 Negative 2b (Hop-2 C11 `quiet` omitted, `flagsNoHop2Quiet`, arbitrary `reach`):**
delivering `fwdPut 0 3` at `i` and executing `localCopySeg 0 negParams 3 0` at `i + 1` yields an explicit
signed `DataRace` on `recvCell 3 0`, refuting `DRF` and `ImplementsAll`. -/
theorem forwarding_no_hop2_quiet_race_and_not_drf (reach : ShmemReach) (w : CellWrites) :
    (∃ sched final,
      Run (fwdLaunch 1 flagsNoHop2Quiet reach negParams w)
        ((fwdLaunch 1 flagsNoHop2Quiet reach negParams w).initial negInit) sched final ∧
      DataRace (fwdLaunch 1 flagsNoHop2Quiet reach negParams w) final.history) ∧
    ¬ DRF (fwdLaunch 1 flagsNoHop2Quiet reach negParams w) negInit ∧
    ¬ ImplementsAll (fwdLaunch 1 flagsNoHop2Quiet reach negParams w) negInit
      (Postcondition 1 negParams negInit) := by
  let l := fwdLaunch 1 flagsNoHop2Quiet reach negParams w
  obtain ⟨ns, mid, invMid, hpc3, hdd, hfi, hfd⟩ := no_hop2_quiet_prefix reach w
  obtain ⟨sched, runMid⟩ := invMid.reachCfg
  obtain ⟨oF, hoF, hownF, htrF, _⟩ := invMid.hasFwd03 hfi hfd
  obtain ⟨preF, postF, hpendF⟩ := List.append_of_mem hoF
  let bF : Bump := ⟨.delivered (metaCta 2), .add, 1, .shmem .release⟩
  have hcompF : oF.transfer.completion = some bF := by rw [htrF, negParams_fwdPut_0_3]
  let oldF := Counter.value l.initialCount mid.trace bF.counter
  have hstep1 := step.deliver (l := l) (s := mid) (old := oldF) hpendF hcompF
    (fun _ => rfl)
    (fun prior hpr hfb => by
      have := negInv_no_blocking invMid prior (by rw [hpendF]; simp only [List.mem_append, List.mem_cons] at hpr ⊢; tauto)
      exact Bool.noConfusion (this.symm.trans hfb.1))
    (fun q hq => by simp [bF] at hq)
    (by
      intro _ q _ hacc; rw [hownF]; rw [htrF, negParams_fwdPut_0_3] at hacc
      simp [Event.accesses, Bump.accesses] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact ⟨trivial, Or.inr (by simp [l, fwdLaunch, recvCell, isSymm])⟩
      · exact ⟨trivial, Or.inl rfl⟩)
    (by
      intro _ q _ hacc other hoth hmem
      have hothIn : other ∈ mid.pending := by rw [hpendF]; simp only [List.mem_append, List.mem_cons] at hoth ⊢; tauto
      have huniq := invMid.uniqFwd03 preF oF postF hpendF htrF other hoth
      rw [htrF, negParams_fwdPut_0_3] at hacc; simp [Event.accesses, Bump.accesses] at hacc
      rcases invMid.pendAll other hothIn with ⟨_, _, _, _, hdF⟩ | ⟨_, htr', _⟩ | ⟨_, _, _, htr', _⟩ | ⟨_, _, _, htr', _⟩
      · rw [hdd] at hdF; cases hdF
      · exact huniq htr'
      · rw [htr'] at hmem; simp [splitPut] at hmem; subst hmem
        rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvSplitsCell, recvCell, relayCell] at h1
      · rw [htr'] at hmem; simp [offsetPut] at hmem; subst hmem
        rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvOffsetsCell, recvCell, relayCell] at h1)
  let s1 : Config Nat :=
    { mid with
      mem := deliverMemory w mid.toMachine oF bF oldF
      pending := preF ++ postF
      history := mid.history ++ [.delivered oF.owner oF.transfer oF.start] }
  have hrun1 : Run l (l.initial negInit) (sched ++ [.delivery oF.start]) s1 :=
    run_append runMid (.cons hstep1 (.nil _))
  -- Step 2: execute metaCta 3's localCopySeg 0 negParams 3 0 (at pc = 56)!
  have hseg56 : (l.program (metaCta 3)).segment 56 = localCopySeg 0 negParams 3 0 := by
    simp [l, fwdLaunch, planOf, metaPlan_getElem?, metaFlagStep, metaStepKind]
  have hstep2 : step l s1 (.agent (metaCta 3))
      { s1 with
        mem := localCopyState 0 negParams 3 0 s1.mem
        history := s1.history ++ [.segment (metaCta 3) (localCopyReads 0 negParams 3 0) (localCopyWrites negParams 3 0)]
        pc := Function.update s1.pc (metaCta 3) (((l.program (metaCta 3)).next 56 s1.mem).cursor) } := by
    apply step.segment (a := metaCta 3) (pc := 56) (seg := localCopySeg 0 negParams 3 0)
    · simpa [s1, hpc3] using invMid.pcM 3
    · exact hseg56.symm
    · rfl
    · intro q hq
      have hnotIF : ¬ InFlight s1.trace q := fun hif => by
        obtain ⟨o', ho', hq'⟩ := inFlight_implies_mem_pending hrun1 hif
        have hoIn : o' ∈ mid.pending := by rw [hpendF]; simp only [s1, List.mem_append, List.mem_cons] at ho' ⊢; tauto
        have huniq := invMid.uniqFwd03 preF oF postF hpendF htrF o' ho'
        have hreg : q.region = "out_splits" ∨ q.region = "out_offsets" ∨ q.region = "fwd_buffer" ∨ q.region = "output" := by
          simp only [localCopySeg, Set.mem_union, localCopyReads, localCopyWrites] at hq
          rcases hq with ⟨sn, rfl | rfl | ⟨k, _, rfl⟩⟩ | ⟨sn, k, _, rfl⟩
          · exact Or.inl rfl
          · exact Or.inr (Or.inl rfl)
          · exact Or.inr (Or.inr (Or.inl rfl))
          · exact Or.inr (Or.inr (Or.inr rfl))
        rcases invMid.pendAll o' hoIn with ⟨_, _, _, _, hdF⟩ | ⟨_, htr', _⟩ | ⟨_, _, _, htr', _⟩ | ⟨_, _, _, htr', _⟩
        · rw [hdd] at hdF; cases hdF
        · exact huniq htr'
        · rw [htr'] at hq'; simp [splitPut] at hq'; subst hq'
          rcases hreg with h | h | h | h <;> simp [recvSplitsCell] at h
        · rw [htr'] at hq'; simp [offsetPut] at hq'; subst hq'
          rcases hreg with h | h | h | h <;> simp [recvOffsetsCell] at h
      refine ⟨?_, hnotIF⟩
      simp only [localCopySeg, Set.mem_union, localCopyReads, localCopyWrites] at hq
      rcases hq with ⟨sn, rfl | rfl | ⟨k, _, rfl⟩⟩ | ⟨sn, k, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
    · rfl
  let final : Config Nat :=
    { s1 with
      mem := localCopyState 0 negParams 3 0 s1.mem
      history := s1.history ++ [.segment (metaCta 3) (localCopyReads 0 negParams 3 0) (localCopyWrites negParams 3 0)]
      pc := Function.update s1.pc (metaCta 3) (((l.program (metaCta 3)).next 56 s1.mem).cursor) }
  have hrunFin : Run l (l.initial negInit) ((sched ++ [.delivery oF.start]) ++ [.agent (metaCta 3)]) final :=
    run_append hrun1 (.cons hstep2 (.nil _))
  have hRace : DataRace l final.history := by
    let idx := mid.history.length
    have hfinHist : final.history = mid.history ++
        [.delivered (metaCta 2) (fwdPut 0 negParams 0 3) oF.start,
         .segment (metaCta 3) (localCopyReads 0 negParams 3 0) (localCopyWrites negParams 3 0)] := by
      simp [final, s1, hownF, htrF]
    have hi : final.history[idx]? = some (.delivered (metaCta 2) (fwdPut 0 negParams 0 3) oF.start) := by
      rw [hfinHist, List.getElem?_append_right (le_refl _)]; simp [idx]
    have hj : final.history[idx + 1]? = some (.segment (metaCta 3) (localCopyReads 0 negParams 3 0) (localCopyWrites negParams 3 0)) := by
      rw [hfinHist, List.getElem?_append_right (by omega)]; simp [idx]
    refine ⟨idx, idx + 1, _, _, recvCell 3 0, .store, .load, .plain, .plain, Nat.lt_succ_self _, hi, hj, ?_, ?_, ?_, ?_, ?_⟩
    · simp [Occurrence.access, Event.accesses, negParams_fwdPut_0_3]
    · simp only [Occurrence.access]; exact ⟨0, Or.inr (Or.inr ⟨0, by decide, negParams_recvDataCell_0_3.symm⟩)⟩
    · simp [AccessKind.writes]
    · intro h; simp [Mode.AtomicFor] at h
    · exact not_hb_delivered_to_segment hi hj
  have hNotDrf : ¬ DRF l negInit := fun h => h _ _ hrunFin hRace
  exact ⟨⟨_, final, hrunFin, hRace⟩, hNotDrf, fun h => hNotDrf h.1.2.1⟩

/-! ## 6. Negative 3 — C3 reverted (`shmemWaits = false`, plain CUDA `.atomic .sys .acquire` wait, A3/W1) -/

/-- **P6 Negative 3 (C3 reverted, `flagsPlainWait`, arbitrary `reach`):**
delivering `splitPut 0 0 0` (`.shmem .release` bump on `metaSigCell 0 0 0`) at `i` and immediately firing
`metaCta 0`'s plain CUDA `.atomic .sys .acquire` wait on `metaSigCell 0 0 0` at `i + 1` produces an explicit
signed `DataRace` (A3/W1 conflict), refuting `DRF`, `Safe`, and `ImplementsAll`. -/
theorem forwarding_plain_wait_race_and_not_drf (reach : ShmemReach) (w : CellWrites) :
    (∃ sched final,
      Run (fwdLaunch 1 flagsPlainWait reach negParams w)
        ((fwdLaunch 1 flagsPlainWait reach negParams w).initial negInit) sched final ∧
      DataRace (fwdLaunch 1 flagsPlainWait reach negParams w) final.history) ∧
    ¬ DRF (fwdLaunch 1 flagsPlainWait reach negParams w) negInit ∧
    ¬ Safe (fwdLaunch 1 flagsPlainWait reach negParams w) negInit ∧
    ¬ ImplementsAll (fwdLaunch 1 flagsPlainWait reach negParams w) negInit
      (Postcondition 1 negParams negInit) := by
  let l := fwdLaunch 1 flagsPlainWait reach negParams w
  obtain ⟨s0, inv0⟩ := negInv_after_prologue flagsPlainWait 0 reach w
  -- metaCta 0 issues all 8 metaPuts 16..23 (keeping splitPut 0 0 0 pending!)
  obtain ⟨s1, inv1⟩ := stepMeta_metaPut inv0 0 0 0 rfl
  obtain ⟨s2, inv2⟩ := stepMeta_metaPut inv1 0 0 1 (by simp)
  obtain ⟨s3, inv3⟩ := stepMeta_metaPut inv2 0 1 0 (by simp)
  obtain ⟨s4, inv4⟩ := stepMeta_metaPut inv3 0 1 1 (by simp)
  obtain ⟨s5, inv5⟩ := stepMeta_metaPut inv4 0 2 0 (by simp)
  obtain ⟨s6, inv6⟩ := stepMeta_metaPut inv5 0 2 1 (by simp)
  obtain ⟨s7, inv7⟩ := stepMeta_metaPut inv6 0 3 0 (by simp)
  obtain ⟨s8, inv8⟩ := stepMeta_metaPut inv7 0 3 1 (by simp)
  -- Advance metaCta 0's segment at pc = 24 -> waiting on .wait (.word (metaSigCell 0 0 0)) .ge 1 (.atomic .sys .acquire)
  obtain ⟨sched8, run8⟩ := inv8.reachCfg
  have hpc0 : s8.pc (metaCta 0) = some (.ready 24) := by simpa using inv8.pcM 0
  have hplan24 : (planOf 1 flagsPlainWait negParams (metaCta 0))[24]? =
      some (mkStep (metaCta 0) (.wait (.word (metaSigCell 0 0 0)) .ge 1 (.atomic .sys .acquire))) := by
    rw [metaPlan_step_at flagsPlainWait 0 (pc := 24) (by omega)]; rfl
  let waitEm : Emission := ⟨metaCta 0, .wait (.word (metaSigCell 0 0 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩
  let s9 : Config Nat :=
    { s8 with
      history := s8.history ++ [.segment (metaCta 0) ∅ ∅]
      pc := Function.update s8.pc (metaCta 0) (some (.waiting waitEm [] (fun _ => 25))) }
  have hstep9 : step l s8 (.agent (metaCta 0)) s9 := by
    have hs := step.segment (l := l) (s := s8) (a := metaCta 0) (pc := 24) (seg := idleSeg (metaCta 0))
      hpc0 (by simp [l, fwdLaunch, hplan24, mkStep]) rfl (fun _ hq => by simp [idleSeg] at hq) rfl
    simpa [s9, l, fwdLaunch, hplan24, mkStep, waitEm, Next.cursor, idleSeg] using hs
  have hrun9 : Run l (l.initial negInit) (sched8 ++ [.agent (metaCta 0)]) s9 :=
    run_append run8 (.cons hstep9 (.nil _))
  -- Now deliver splitPut 0 0 0 at index i, then fire waitEm at index i + 1!
  obtain ⟨o0, ho0, hown0, htr0, hvals0⟩ := inv8.hasMeta 0 0 0 (by simp) rfl
  obtain ⟨pre0, post0, hpend0⟩ := List.append_of_mem ho0
  let b0 : Bump := ⟨.word (metaSigCell 0 0 0), .add, 1, .shmem .release⟩
  have hcomp0 : o0.transfer.completion = some b0 := by rw [htr0]; rfl
  have hsc0 : sigCellOf 0 ⟨0, by decide⟩ = metaSigCell 0 0 0 := sigCellOf_meta 0 0 0
  have hstep10 := step.deliver (l := l) (s := s9) (pre := pre0) (post := post0) (o := o0) (b := b0) (old := 0)
    (by simpa [s9] using hpend0) hcomp0
    (fun _ => by simp only [s9, Machine.count?, b0, ← hsc0, inv8.memSig 0 ⟨0, by decide⟩]; rfl)
    (fun prior hpr hfb => by
      have := negInv_no_blocking inv8 prior (by rw [hpend0]; simp only [List.mem_append, List.mem_cons] at hpr ⊢; tauto)
      exact Bool.noConfusion (this.symm.trans hfb.1))
    (fun q hq hmem => by simp only [b0, Counter.word.injEq] at hq; subst hq; rw [htr0] at hmem; simp [splitPut, metaSigCell, recvSplitsCell] at hmem)
    (by
      intro _ q _ hacc; rw [hown0]; rw [htr0] at hacc; simp [Event.accesses, Bump.accesses, splitPut] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> first | exact ⟨trivial, Or.inl rfl⟩ | exact ⟨trivial, Or.inr (by simp [recvSplitsCell, metaSigCell, isSymm])⟩)
    (by
      intro _ q _ hacc other hoth hmem
      have hothIn : other ∈ s8.pending := by rw [hpend0]; simp only [List.mem_append, List.mem_cons] at hoth ⊢; tauto
      have huniq := inv8.uniqMeta pre0 o0 post0 0 0 0 hpend0 htr0 other hoth
      rw [htr0] at hacc; simp [Event.accesses, Bump.accesses, splitPut] at hacc
      rcases inv8.pendAll other hothIn with ⟨_, _, _, hdi, _⟩ | ⟨_, _, _, hfi, _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨_, _, _, htr', _⟩
      · simp [NegState.init] at hdi
      · simp [NegState.init] at hfi
      · rw [htr'] at hmem; simp [splitPut] at hmem; subst hmem
        rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩
        · simp [recvSplitsCell] at h1; obtain ⟨rfl, rfl⟩ : d1 = 0 ∧ s1 = 0 := ⟨h1.1, h1.2⟩; exact huniq (by simpa using htr')
        · simp [recvSplitsCell, inSplitsCell] at h1
        · simp [recvSplitsCell, metaSigCell] at h1
      · rw [htr'] at hmem; simp [offsetPut] at hmem; subst hmem
        rcases hacc with ⟨_, h1, _⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩ <;> simp [recvOffsetsCell, recvSplitsCell, inSplitsCell, metaSigCell] at h1)
  let s10 : Config Nat :=
    { s9 with
      mem := deliverMemory w s9.toMachine o0 b0 0
      pending := pre0 ++ post0
      history := s9.history ++ [.delivered o0.owner o0.transfer o0.start] }
  have hrun10 : Run l (l.initial negInit) ((sched8 ++ [.agent (metaCta 0)]) ++ [.delivery o0.start]) s10 :=
    run_append hrun9 (.cons hstep10 (.nil _))
  have hm10 : s10.mem.cell (metaSigCell 0 0 0) = .of .nat 1 := by
    simp [s10, deliverMemory, bumpMem, b0, SignalOp.apply, w.read_same]
  have hstep11 : step l s10 (.agent (metaCta 0))
      { s10 with
        history := s10.history ++ [.issued (metaCta 0) waitEm]
        pc := Function.update s10.pc (metaCta 0) (some (.ready 25)) } := by
    refine step.fire (a := metaCta 0) (h := waitEm) (t := []) (k := fun _ => 25)
      (by simp [s10, s9]) (by simp [waitEm]; exact agent_within_self _)
      (.cons (by intro _ q _ hacc; simp [waitEm, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [l, fwdLaunch, metaSigCell, isSymm])⟩)
        (by
          intro _ q _ hacc hif; simp [waitEm, Event.accesses] at hacc; rcases hacc with ⟨_, rfl, _⟩
          obtain ⟨o', ho', hq'⟩ := inFlight_implies_mem_pending hrun10 hif
          have hoIn : o' ∈ s8.pending := by rw [hpend0]; simp only [s10, List.mem_append, List.mem_cons] at ho' ⊢; tauto
          rcases inv8.pendAll o' hoIn with ⟨_, _, _, hdi, _⟩ | ⟨_, _, _, hfi, _⟩ | ⟨_, _, _, htr', _⟩ | ⟨_, _, _, htr', _⟩
          · simp [NegState.init] at hdi
          · simp [NegState.init] at hfi
          · rw [htr'] at hq'; simp [splitPut, metaSigCell, recvSplitsCell] at hq'
          · rw [htr'] at hq'; simp [offsetPut, metaSigCell, recvOffsetsCell] at hq')
        (by
          rintro (⟨old, ho, _, _, _, _, _, hnbi, _⟩ | ⟨⟨_, _, hev⟩, _⟩)
          · have hoIn : old ∈ s8.pending := by rw [hpend0]; simp only [s10, List.mem_append, List.mem_cons] at ho ⊢; tauto
            have := negInv_no_blocking inv8 old hoIn; rw [this] at hnbi; cases hnbi
          · simp [waitEm] at hev)
        (Fire.wait (metaCta 0) (.word (metaSigCell 0 0 0)) .ge 1 (.atomic .sys .acquire) 1
          (by simp [Machine.count?, hm10]) (Nat.le_refl 1))
        (.nil _))
  let final : Config Nat :=
    { s10 with
      history := s10.history ++ [.issued (metaCta 0) waitEm]
      pc := Function.update s10.pc (metaCta 0) (some (.ready 25)) }
  have hrunFin : Run l (l.initial negInit) (((sched8 ++ [.agent (metaCta 0)]) ++ [.delivery o0.start]) ++ [.agent (metaCta 0)]) final :=
    run_append hrun10 (.cons hstep11 (.nil _))
  have hRace : DataRace l final.history := by
    let idx := s9.history.length
    have hfinHist : final.history = s9.history ++ [.delivered (metaCta 0) (splitPut 0 0 0) o0.start, .issued (metaCta 0) waitEm] := by
      simp [final, s10, hown0, htr0]
    have hi : final.history[idx]? = some (.delivered (metaCta 0) (splitPut 0 0 0) o0.start) := by
      rw [hfinHist, List.getElem?_append_right (le_refl _)]; simp [idx]
    have hj : final.history[idx + 1]? = some (.issued (metaCta 0) waitEm) := by
      rw [hfinHist, List.getElem?_append_right (by omega)]; simp [idx]
    refine ⟨idx, idx + 1, _, _, metaSigCell 0 0 0, .update, .load, .shmem .release, .atomic .sys .acquire, Nat.lt_succ_self _, hi, hj, ?_, ?_, ?_, ?_, ?_⟩
    · simp [Occurrence.access, Event.accesses, Bump.accesses, splitPut, SignalOp.kind]
    · simp [Occurrence.access, Event.accesses, waitEm]
    · simp [AccessKind.writes]
    · intro h; simp [Mode.AtomicFor] at h
    · exact not_hb_delivered_split_to_plain_wait hi hj
  have hNotDrf : ¬ DRF l negInit := fun h => h _ _ hrunFin hRace
  exact ⟨⟨_, final, hrunFin, hRace⟩, hNotDrf, fun h => hNotDrf h.2.1, fun h => hNotDrf h.1.2.1⟩

/-! ## 7. Negative 4 — C8 zeroing omitted (`withC8Zero = false`, pinned L139, dirty initial signals `= 1`) -/

/-- Reachable prefix on `flagsNoC8Zero` from `dirtyNegInit` (`ValidInit negParams dirtyNegInit`!) where
`metaCta 0` has initiated `splitPut 0 0 3` (putting `recvSplitsCell 0 3 0` `InFlight` with stale `0 ≠ 1`),
while `metaCta 3` blasted past `metaWait` on dirty `= 1` signals to `.ready 32` (`computeOutMetaSeg 0 3`). -/
private theorem no_c8_zero_prefix (reach : ShmemReach) (w : CellWrites) :
    ∃ ns mid, NegInv flagsNoC8Zero 1 reach w ns mid ∧
      ns.mPC 3 = 32 ∧ 22 < ns.mPC 0 ∧ ns.metaDeliv 0 3 0 = false ∧
      (∀ s0 : Fin 4, ∀ k0 : Fin 2, ¬ (s0 = 0 ∧ k0 = 0) → ns.metaDeliv s0 3 k0 = true) := by
  obtain ⟨s0, inv0⟩ := negInv_after_prologue flagsNoC8Zero 1 reach w
  -- metaCta 1, 2, 3 deliver all their metaPuts (so only splitPut 0 0 3 stays in flight at step 32!)
  obtain ⟨s1, inv1⟩ := stepMeta_allMetaPutsDeliver inv0 1 rfl
  obtain ⟨s2, inv2⟩ := stepMeta_allMetaPutsDeliver inv1 2 (by simp)
  obtain ⟨s3, inv3⟩ := stepMeta_allMetaPutsDeliver inv2 3 (by simp)
  -- metaCta 0: deliver 0..2, keep splitPut 0 0 3 (step 22) PENDING, deliver offsetPut 0 0 3 (step 23)
  obtain ⟨s4, inv4⟩ := stepMeta_metaPut inv3 0 0 0 (by simp)
  obtain ⟨s5, inv5⟩ := stepMeta_metaPut inv4 0 0 1 (by simp)
  obtain ⟨s6, inv6⟩ := stepMeta_metaPut inv5 0 1 0 (by simp)
  obtain ⟨s7, inv7⟩ := stepMeta_metaPut inv6 0 1 1 (by simp)
  obtain ⟨s8, inv8⟩ := stepMeta_metaPut inv7 0 2 0 (by simp)
  obtain ⟨s9, inv9⟩ := stepMeta_metaPut inv8 0 2 1 (by simp)
  obtain ⟨s10, inv10⟩ := stepMeta_metaPut inv9 0 3 0 (by simp) -- splitPut 0 0 3 stays PENDING!
  obtain ⟨s11, inv11⟩ := stepMeta_metaPut inv10 0 3 1 (by simp)
  obtain ⟨s12, ⟨inv12, _⟩ | ⟨_, inv12, _⟩⟩ := deliverMeta inv11 0 3 1 (by simp) (by simp [NegState.init])
  · obtain ⟨mid, invMid⟩ := stepMeta_allMetaWaits inv12 3 24 (Or.inl rfl) (by simp) (fun src kk => by
      simp [flagsNoC8Zero, Function.update_apply]; split_ifs <;> omega)
    refine ⟨_, mid, invMid, by simp, by simp, by simp [NegState.init], fun s0 k0 hne => ?_⟩
    fin_cases s0 <;> fin_cases k0 <;> simp at hne ⊢
  · obtain ⟨mid, invMid⟩ := stepMeta_allMetaWaits inv12 3 24 (Or.inl rfl) (by simp) (fun src kk => by
      simp [flagsNoC8Zero, Function.update_apply]; split_ifs <;> omega)
    refine ⟨_, mid, invMid, by simp, by simp, by simp [NegState.init], fun s0 k0 hne => ?_⟩
    fin_cases s0 <;> fin_cases k0 <;> simp at hne ⊢

/-- **P6 Negative 4a (C8 zeroing omitted, `flagsNoC8Zero`, dirty signals `dirtyNegInit`, arbitrary `reach`):**
reaches an `InFlight` stale `recvSplitsCell 0 3 0` (`.of .nat 0 ≠ .of .nat 1`) and literal `Fault` (`¬ Safe`). -/
theorem forwarding_no_c8_zero_stale_inflight_fault (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (fwdLaunch 1 flagsNoC8Zero reach negParams w)
        ((fwdLaunch 1 flagsNoC8Zero reach negParams w).initial dirtyNegInit) sched mid ∧
      InFlight mid.trace (recvSplitsCell 0 3 0) ∧
      mid.mem.cell (recvSplitsCell 0 3 0) = .of .nat 0 ∧
      dirtyNegInit.cell (inSplitsCell 0 3) = .of .nat 1 ∧
      Fault (fwdLaunch 1 flagsNoC8Zero reach negParams w) mid) ∧
    ¬ Safe (fwdLaunch 1 flagsNoC8Zero reach negParams w) dirtyNegInit := by
  let l := fwdLaunch 1 flagsNoC8Zero reach negParams w
  obtain ⟨ns, mid, invMid, hpc3, h0, hnd, _⟩ := no_c8_zero_prefix reach w
  obtain ⟨sched, runMid⟩ := invMid.reachCfg
  obtain ⟨o0, ho0, _, htr0, _⟩ := invMid.hasMeta 0 3 0 (by simpa using h0) hnd
  have hInFlight : InFlight mid.trace (recvSplitsCell 0 3 0) :=
    inFlight_of_mem_pending runMid ho0 (by rw [htr0]; simp [splitPut])
  have hStale : mid.mem.cell (recvSplitsCell 0 3 0) = .of .nat 0 := invMid.memRecvSplits03 hnd
  have hSrc : dirtyNegInit.cell (inSplitsCell 0 3) = .of .nat 1 := by simp [dirtyNegInit, negInitWithSig, inSplitsCell]
  have hFault : Fault l mid := by
    refine Or.inl ⟨metaCta 3, .ready 32, ?_, ?_, trivial⟩
    · rw [invMid.pcM 3, hpc3]
    · rintro ⟨next, hst⟩
      cases hst with
      | segment atPC code _ access _ =>
        rw [invMid.pcM 3, hpc3] at atPC; injection atPC with h1; injection h1 with hpcEq; subst hpcEq
        have hseg : (l.program (metaCta 3)).segment 32 = computeOutMetaSeg 0 3 := by
          simp [l, fwdLaunch, planOf, metaPlan_getElem?, metaFlagStep, metaStepKind]
        rw [hseg] at code; subst code
        have hmem : recvSplitsCell 0 3 0 ∈ (computeOutMetaSeg 0 3).reads mid.mem ∪ (computeOutMetaSeg 0 3).writes mid.mem := by
          left; exact ⟨0, Or.inl rfl⟩
        exact (access _ hmem).2 hInFlight
      | fire atPC _ _ => rw [invMid.pcM 3] at atPC; cases atPC
  exact ⟨⟨sched, mid, runMid, hInFlight, hStale, hSrc, hFault⟩, fun hSafe => hSafe.2.2 sched mid runMid hFault⟩

/-- **P6 Negative 4b (C8 zeroing omitted, `flagsNoC8Zero`, dirty signals `dirtyNegInit`, arbitrary `reach`):**
delivering `splitPut 0 0 3` at `i` and executing `computeOutMetaSeg 0 3` at `i + 1` produces an explicit
signed `DataRace` on `recvSplitsCell 0 3 0`, refuting `DRF` and `ImplementsAll`. -/
theorem forwarding_no_c8_zero_race_and_not_drf (reach : ShmemReach) (w : CellWrites) :
    (∃ sched final,
      Run (fwdLaunch 1 flagsNoC8Zero reach negParams w)
        ((fwdLaunch 1 flagsNoC8Zero reach negParams w).initial dirtyNegInit) sched final ∧
      DataRace (fwdLaunch 1 flagsNoC8Zero reach negParams w) final.history) ∧
    ¬ DRF (fwdLaunch 1 flagsNoC8Zero reach negParams w) dirtyNegInit ∧
    ¬ ImplementsAll (fwdLaunch 1 flagsNoC8Zero reach negParams w) dirtyNegInit
      (Postcondition 1 negParams dirtyNegInit) := by
  let l := fwdLaunch 1 flagsNoC8Zero reach negParams w
  obtain ⟨ns, mid, invMid, hpc3, h0, hnd, hother⟩ := no_c8_zero_prefix reach w
  obtain ⟨s1, h1⟩ := deliverMeta invMid 0 3 0 (by simpa using h0) hnd
  have ⟨st0, inv1, hhist1⟩ : ∃ st0, NegInv flagsNoC8Zero 1 reach w
      { ns with
        metaDeliv := fun s' d' k' => if s' = 0 ∧ d' = 3 ∧ k' = 0 then true else ns.metaDeliv s' d' k'
        sig := Function.update ns.sig 3 (Function.update (ns.sig 3) ⟨0, by decide⟩ (ns.sig 3 ⟨0, by decide⟩ + 1)) } s1 ∧
      s1.history = mid.history ++ [.delivered (metaCta 0) (splitPut 0 0 3) st0] := by
    rcases h1 with ⟨inv1, hh⟩ | ⟨st0, inv1, hh⟩
    · exact ⟨s1.history.length, inv1, by simpa using hh⟩
    · exact ⟨st0, inv1, by simpa using hh⟩
  obtain ⟨sched1, run1⟩ := inv1.reachCfg
  have hseg32 : (l.program (metaCta 3)).segment 32 = computeOutMetaSeg 0 3 := by
    simp [l, fwdLaunch, planOf, metaPlan_getElem?, metaFlagStep, metaStepKind]
  have hstep2 : step l s1 (.agent (metaCta 3))
      { s1 with
        mem := computeOutMetaState 0 3 s1.mem
        history := s1.history ++ [.segment (metaCta 3) (computeOutMetaReads 0 3) (computeOutMetaWrites 3)]
        pc := Function.update s1.pc (metaCta 3) (((l.program (metaCta 3)).next 32 s1.mem).cursor) } := by
    apply step.segment (a := metaCta 3) (pc := 32) (seg := computeOutMetaSeg 0 3)
    · simpa [hpc3] using inv1.pcM 3
    · exact hseg32.symm
    · rfl
    · intro q hq
      simp only [computeOutMetaSeg, Set.mem_union, computeOutMetaReads, computeOutMetaWrites] at hq
      rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
      · refine ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_recv inv1 3 s0 0 ?_⟩
        by_cases hs : s0 = 0
        · subst hs; simp
        · simp [hs, hother s0 0 (by simp [hs])]
      · refine ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_recv inv1 3 s0 1 ?_⟩
        simp [hother s0 1 (by simp)]
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv1 (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv1 (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
    · rfl
  let final : Config Nat :=
    { s1 with
      mem := computeOutMetaState 0 3 s1.mem
      history := s1.history ++ [.segment (metaCta 3) (computeOutMetaReads 0 3) (computeOutMetaWrites 3)]
      pc := Function.update s1.pc (metaCta 3) (((l.program (metaCta 3)).next 32 s1.mem).cursor) }
  have hrunFin : Run l (l.initial dirtyNegInit) (sched1 ++ [.agent (metaCta 3)]) final :=
    run_append run1 (.cons hstep2 (.nil _))
  have hRace : DataRace l final.history := by
    let idx := mid.history.length
    have hfinHist : final.history = mid.history ++
        [.delivered (metaCta 0) (splitPut 0 0 3) st0,
         .segment (metaCta 3) (computeOutMetaReads 0 3) (computeOutMetaWrites 3)] := by
      simp [final, hhist1]
    have hi : final.history[idx]? = some (.delivered (metaCta 0) (splitPut 0 0 3) st0) := by
      rw [hfinHist, List.getElem?_append_right (le_refl _)]; simp [idx]
    have hj : final.history[idx + 1]? = some (.segment (metaCta 3) (computeOutMetaReads 0 3) (computeOutMetaWrites 3)) := by
      rw [hfinHist, List.getElem?_append_right (by omega)]; simp [idx]
    refine ⟨idx, idx + 1, _, _, recvSplitsCell 0 3 0, .store, .load, .plain, .plain, Nat.lt_succ_self _, hi, hj, ?_, ?_, ?_, ?_, ?_⟩
    · simp [Occurrence.access, Event.accesses, splitPut]
    · simp only [Occurrence.access]; exact ⟨0, Or.inl rfl⟩
    · simp [AccessKind.writes]
    · intro h; simp [Mode.AtomicFor] at h
    · exact not_hb_delivered_to_segment hi hj
  have hNotDrf : ¬ DRF l dirtyNegInit := fun h => h _ _ hrunFin hRace
  exact ⟨⟨_, final, hrunFin, hRace⟩, hNotDrf, fun h => hNotDrf h.1.2.1⟩

/-! ## 8. Negative 5 — L142 opening PE barrier omitted (`withOpenPeBar = false`, lost-signal deadlock) -/

/-- Trapped-state invariant after peer `metaCta 0` delivers `splitPut 0 0 1` BEFORE `metaCta 1`'s L139 C8
`SET 0` clobbers `metaSigCell 1 0 0` back to `0` (when `withOpenPeBar = false`). Preserved by EVERY `step`:
`metaCta 1` can never pass `metaWait 0 0` (`pc = 24`) so no continuation can ever complete! -/
private structure LostSigInv (reach : ShmemReach) (w : CellWrites) (s : Config Nat) : Prop where
  sigZero : s.mem.cell (metaSigCell 1 0 0) = .of .nat 0
  noPend : ∀ o ∈ s.pending,
    o.transfer.completion ≠ some ⟨.word (metaSigCell 1 0 0), .add, 1, .shmem .release⟩ ∧
    metaSigCell 1 0 0 ∉ o.transfer.dst ∧
    (∀ b, o.transfer.completion = some b → b.counter ≠ .word (metaSigCell 1 0 0))
  m0Past : (∀ pc, s.pc (metaCta 0) = some (.ready pc) → 19 ≤ pc) ∧
           (∀ h tl k, s.pc (metaCta 0) = some (.waiting h tl k) →
             (∀ x ∈ h :: tl,
               (∀ ak q m, x.event ≠ .access ak q m) ∧
               (∀ b, x.event = .bump b → b.counter = .word (metaSigCell 1 0 0) → b.op = .set ∧ b.amount = 0) ∧
               (∀ tr, x.event = .initiate tr →
                 tr.completion ≠ some ⟨.word (metaSigCell 1 0 0), .add, 1, .shmem .release⟩ ∧
                 metaSigCell 1 0 0 ∉ tr.dst ∧
                 (∀ b, tr.completion = some b → b.counter ≠ .word (metaSigCell 1 0 0)))) ∧
             ∀ vs, 19 ≤ k vs)
  m1Stuck : (∃ pc ≤ 24, s.pc (metaCta 1) = some (.ready pc)) ∨
            (∃ pc < 24, ∃ h k, s.pc (metaCta 1) = some (.waiting h [] k) ∧ ∀ vs, k vs = pc + 1) ∨
            (∃ k, s.pc (metaCta 1) = some (.waiting
              ⟨metaCta 1, .wait (.word (metaSigCell 1 0 0)) .ge 1 (.shmem .acquire), .noValue⟩ [] k))
  otherSafe : ∀ a, a ≠ metaCta 0 →
    (∀ h tl k, s.pc a = some (.waiting h tl k) →
      ∀ x ∈ h :: tl,
        (∀ ak q m, x.event ≠ .access ak q m) ∧
        (∀ b, x.event = .bump b → b.counter = .word (metaSigCell 1 0 0) → b.op = .set ∧ b.amount = 0) ∧
        (∀ tr, x.event = .initiate tr →
          tr.completion ≠ some ⟨.word (metaSigCell 1 0 0), .add, 1, .shmem .release⟩ ∧
          metaSigCell 1 0 0 ∉ tr.dst ∧
          (∀ b, tr.completion = some b → b.counter ≠ .word (metaSigCell 1 0 0))))

private theorem planOf_no_metaSig100_write_except_m0_18 (a : Agent) (pc : Nat) (st : PlanStep) (σ : DistState)
    (hget : (planOf 1 flagsNoOpenPeBar negParams a)[pc]? = some st) :
    (∀ ak q m, st.emit.event ≠ .access ak q m) ∧
    (∀ b, st.emit.event = .bump b → b.counter = .word (metaSigCell 1 0 0) → b.op = .set ∧ b.amount = 0) ∧
    (∀ tr, st.emit.event = .initiate tr →
      metaSigCell 1 0 0 ∉ tr.dst ∧
      (∀ b, tr.completion = some b → b.counter = .word (metaSigCell 1 0 0) → a = metaCta 0 ∧ pc = 18)) ∧
    (metaSigCell 1 0 0 ∉ st.seg.writes σ) := by
  unfold planOf at hget
  cases hr : agentRole a with
  | none => simp [hr] at hget
  | some pair =>
    rcases pair with ⟨isMeta, r⟩
    have ha := agentRole_eq_some_iff.mp hr
    cases isMeta with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at ha hget; subst ha
      simp only [agentRole_pushCta] at hget
      rw [pushPlan_getElem?] at hget
      split_ifs at hget with hlt
      injection hget with hst; subst hst
      unfold pushFlagStep
      have hval := pushStepKind_stepVal ⟨pc % 27, Nat.mod_lt _ (by decide)⟩
      cases hk : pushStepKind ⟨pc % 27, Nat.mod_lt _ (by decide)⟩ with
      | dataPut tn dLr =>
        refine ⟨by intro _ _ _; simp, by intro _ h _; simp at h, fun tr htr => ?_, by simp [readMetaForPushSeg, readOnlySeg]⟩
        simp only [Event.initiate.injEq] at htr; subst htr
        refine ⟨?_, fun b hb => by simp [dataPut] at hb; subst hb; simp⟩
        intro hmem; simp only [dataPut, List.mem_map, List.mem_range] at hmem
        rcases hmem with ⟨x, _, h⟩
        have := congrArg Addr.region h; simp [Params.relayDataCell, relayCell, metaSigCell] at this
      | _ =>
        simp [mkStep, flagsNoOpenPeBar, waitMode, gridBar, relaySigCell, metaSigCell,
          idleSeg, readMetaForPushSeg, readOnlySeg, localCopySeg, localCopyWrites, Params.outputDataCell, outputCell]
    | true =>
      simp only [↓reduceIte] at ha hget; subst ha
      simp only [agentRole_metaCta] at hget
      rw [metaPlan_getElem?] at hget
      split_ifs at hget with hlt
      injection hget with hst; subst hst
      unfold metaFlagStep
      have hval := metaStepKind_stepVal ⟨pc % 61, Nat.mod_lt _ (by decide)⟩
      cases hk : metaStepKind ⟨pc % 61, Nat.mod_lt _ (by decide)⟩ with
      | c8Zero idx =>
        simp [mkStep, flagsNoOpenPeBar, idleSeg]
      | metaPut d kk =>
        rw [hk] at hval
        fin_cases kk
        · refine ⟨by intro _ _ _; simp [mkStep], by intro _ h _; simp [mkStep] at h, fun tr htr => ?_, by simp [mkStep, idleSeg]⟩
          simp [mkStep] at htr; subst htr
          refine ⟨by simp [splitPut, recvSplitsCell, metaSigCell], fun b hb hc => ?_⟩
          simp only [splitPut, Option.some.injEq] at hb; subst hb
          simp only [Counter.word.injEq] at hc
          obtain ⟨rfl, rfl, _⟩ := metaSigCell_inj hc
          simp only [MetaStepKind.stepVal] at hval
          have hdiv : pc / 61 = 0 := Nat.div_eq_of_lt (by omega)
          have hmod : pc % 61 = pc := Nat.mod_eq_of_lt (by omega)
          exact ⟨rfl, by omega⟩
        · refine ⟨by intro _ _ _; simp [mkStep], by intro _ h _; simp [mkStep] at h, fun tr htr => ?_, by simp [mkStep, idleSeg]⟩
          simp [mkStep] at htr; subst htr
          refine ⟨by simp [offsetPut, recvOffsetsCell, metaSigCell], fun b hb hc => ?_⟩
          simp only [offsetPut, Option.some.injEq] at hb; subst hb
          simp only [Counter.word.injEq] at hc
          obtain ⟨_, _, hne⟩ := metaSigCell_inj hc; exact absurd hne (by decide)
      | fwdPut sn dLr =>
        refine ⟨by intro _ _ _; simp [mkStep], by intro _ h _; simp [mkStep] at h, fun tr htr => ?_, by simp [mkStep, idleSeg]⟩
        simp only [mkStep, Event.initiate.injEq] at htr; subst htr
        refine ⟨?_, fun b hb => by simp [fwdPut] at hb; subst hb; simp⟩
        intro hmem; simp only [fwdPut, List.mem_map, List.mem_range] at hmem
        rcases hmem with ⟨x, _, h⟩
        have := congrArg Addr.region h; simp [Params.recvDataCell, recvCell, metaSigCell] at this
      | _ =>
        simp [mkStep, flagsNoOpenPeBar, waitMode, peBar, gridBar, intraBar, fwdSigCell, metaSigCell,
          idleSeg, buildMetaSeg, buildMetaWrites, perNodeOffCell, inOffCell,
          computeOutMetaSeg, computeOutMetaWrites, outSplitsCell, outOffCell,
          localCopySeg, localCopyWrites, Params.outputDataCell, outputCell]

private theorem lostSigInv_step {reach w s c s'}
    (inv : LostSigInv reach w s)
    (hst : step (fwdLaunch 1 flagsNoOpenPeBar reach negParams w) s c s') :
    LostSigInv reach w s' := by
  let l := fwdLaunch 1 flagsNoOpenPeBar reach negParams w
  cases hst with
  | @segment a pc seg mem atPC code _ _ success =>
    have hmem : mem.cell (metaSigCell 1 0 0) = .of .nat 0 := by
      have hns : metaSigCell 1 0 0 ∉ seg.writes s.mem := by
        rw [code]; simp only [l, fwdLaunch]
        cases hget : (planOf 1 flagsNoOpenPeBar negParams a)[pc]? with
        | none => simp [idleSeg]
        | some st => exact (planOf_no_metaSig100_write_except_m0_18 a pc st s.mem hget).2.2.2
      have hfs : seg.FootprintSound := by
        rw [code]; simp only [l, fwdLaunch]
        cases hget : (planOf 1 flagsNoOpenPeBar negParams a)[pc]? with
        | none => exact idleSeg_footprintSound a
        | some st => exact (planOf_step_props 1 flagsNoOpenPeBar negParams a (List.mem_of_getElem? hget)).1
      rw [hfs.frame s.mem mem success _ hns, inv.sigZero]
    refine ⟨hmem, inv.noPend, ?_, ?_, ?_⟩
    · constructor
      · intro pc' hpc'
        dsimp only at hpc'
        by_cases ha : a = metaCta 0
        · subst ha
          simp only [Function.update_self, l, fwdLaunch] at hpc'
          cases hget : (planOf 1 flagsNoOpenPeBar negParams (metaCta 0))[pc]? <;> simp [hget, Next.cursor] at hpc'
        · rw [Function.update_of_ne (Ne.symm ha)] at hpc'; exact inv.m0Past.1 pc' hpc'
      · intro h tl k hpc'
        dsimp only at hpc'
        by_cases ha : a = metaCta 0
        · subst ha
          have h19 := inv.m0Past.1 pc atPC
          simp only [Function.update_self, l, fwdLaunch] at hpc'
          cases hget : (planOf 1 flagsNoOpenPeBar negParams (metaCta 0))[pc]? with
          | none => simp [hget, Next.cursor] at hpc'
          | some st =>
            simp only [hget, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
            obtain ⟨rfl, rfl, rfl⟩ := hpc'
            have hprops := planOf_no_metaSig100_write_except_m0_18 (metaCta 0) pc st s.mem hget
            refine ⟨fun x hx => ?_, fun _ => by dsimp only; omega⟩
            simp only [List.mem_singleton] at hx; subst hx
            refine ⟨hprops.1, hprops.2.1, fun tr htr => ?_⟩
            have ⟨hdst, hcmp⟩ := hprops.2.2.1 tr htr
            refine ⟨fun hc => by have := hcmp _ hc rfl; omega, hdst, fun b hb hbw => by have := hcmp b hb hbw; omega⟩
        · rw [Function.update_of_ne (Ne.symm ha)] at hpc'; exact inv.m0Past.2 h tl k hpc'
    · by_cases ha : a = metaCta 1
      · subst ha
        rcases inv.m1Stuck with ⟨pc0, hle, hpc0⟩ | ⟨_, _, _, _, hpc0, _⟩ | ⟨_, hpc0⟩
        · rw [atPC] at hpc0; injection hpc0 with h1; injection h1 with h2; subst h2
          by_cases hlt : pc < 24
          · right; left
            have hget : (planOf 1 flagsNoOpenPeBar negParams (metaCta 1))[pc]? =
                some (metaFlagStep flagsNoOpenPeBar negParams 1 0 ⟨pc, by omega⟩) :=
              metaPlan_step_at flagsNoOpenPeBar 1 (pc := pc) (by omega)
            refine ⟨pc, hlt, (metaFlagStep flagsNoOpenPeBar negParams 1 0 ⟨pc, by omega⟩).emit, fun _ => pc + 1, ?_, fun _ => rfl⟩
            simp [Function.update_self, l, fwdLaunch, hget, Next.cursor]
          · have h24 : pc = 24 := by omega
            subst h24; right; right
            have hget : (planOf 1 flagsNoOpenPeBar negParams (metaCta 1))[24]? =
                some (mkStep (metaCta 1) (.wait (.word (metaSigCell 1 0 0)) .ge 1 (.shmem .acquire))) := by
              rw [metaPlan_step_at flagsNoOpenPeBar 1 (pc := 24) (by omega)]; rfl
            refine ⟨fun _ => 25, ?_⟩
            simp [Function.update_self, l, fwdLaunch, hget, mkStep, Next.cursor]
        · rw [atPC] at hpc0; cases hpc0
        · rw [atPC] at hpc0; cases hpc0
      · rcases inv.m1Stuck with ⟨pc0, hle, hpc0⟩ | ⟨pc0, hlt, h, k, hpc0, hk⟩ | ⟨k, hpc0⟩
        · left; exact ⟨pc0, hle, by dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hpc0⟩
        · right; left; exact ⟨pc0, hlt, h, k, by dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hpc0, hk⟩
        · right; right; exact ⟨k, by dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hpc0⟩
    · intro a' ha' h tl k hpc'
      dsimp only at hpc'
      by_cases hEq : a' = a
      · subst hEq; simp only [Function.update_self, l, fwdLaunch] at hpc'
        cases hget : (planOf 1 flagsNoOpenPeBar negParams a')[pc]? with
        | none => simp [hget, Next.cursor] at hpc'
        | some st =>
          simp only [hget, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
          obtain ⟨rfl, rfl, rfl⟩ := hpc'
          intro x hx; simp only [List.mem_singleton] at hx; subst hx
          have hprops := planOf_no_metaSig100_write_except_m0_18 a' pc st s.mem hget
          refine ⟨hprops.1, hprops.2.1, fun tr htr => ?_⟩
          have ⟨hdst, hcmp⟩ := hprops.2.2.1 tr htr
          exact ⟨fun hc => ha' (hcmp _ hc rfl).1, hdst, fun b hb hbw => ha' (hcmp b hb hbw).1⟩
      · rw [Function.update_of_ne hEq] at hpc'; exact inv.otherSafe a' ha' h tl k hpc'
  | @fire a h tl k final vs atPC _ fg =>
    have hxs : ∀ x ∈ h :: tl,
        (∀ ak q m, x.event ≠ .access ak q m) ∧
        (∀ b, x.event = .bump b → b.counter = .word (metaSigCell 1 0 0) → b.op = .set ∧ b.amount = 0) ∧
        (∀ tr, x.event = .initiate tr →
          tr.completion ≠ some ⟨.word (metaSigCell 1 0 0), .add, 1, .shmem .release⟩ ∧
          metaSigCell 1 0 0 ∉ tr.dst ∧
          (∀ b, tr.completion = some b → b.counter ≠ .word (metaSigCell 1 0 0))) := by
      by_cases ha : a = metaCta 0
      · subst ha; exact (inv.m0Past.2 h tl k atPC).1
      · exact inv.otherSafe a ha h tl k atPC
    have hfgProps : ∀ {m0 xs m1 vs'}, FireGroup l a m0 xs m1 vs' →
        m0.mem.cell (metaSigCell 1 0 0) = .of .nat 0 →
        (∀ o ∈ m0.pending, o.transfer.completion ≠ some ⟨.word (metaSigCell 1 0 0), .add, 1, .shmem .release⟩ ∧
          metaSigCell 1 0 0 ∉ o.transfer.dst ∧ (∀ b, o.transfer.completion = some b → b.counter ≠ .word (metaSigCell 1 0 0))) →
        (∀ x ∈ xs,
          (∀ ak q m, x.event ≠ .access ak q m) ∧
          (∀ b, x.event = .bump b → b.counter = .word (metaSigCell 1 0 0) → b.op = .set ∧ b.amount = 0) ∧
          (∀ tr, x.event = .initiate tr →
            tr.completion ≠ some ⟨.word (metaSigCell 1 0 0), .add, 1, .shmem .release⟩ ∧
            metaSigCell 1 0 0 ∉ tr.dst ∧ (∀ b, tr.completion = some b → b.counter ≠ .word (metaSigCell 1 0 0)))) →
        m1.mem.cell (metaSigCell 1 0 0) = .of .nat 0 ∧
        (∀ o ∈ m1.pending, o.transfer.completion ≠ some ⟨.word (metaSigCell 1 0 0), .add, 1, .shmem .release⟩ ∧
          metaSigCell 1 0 0 ∉ o.transfer.dst ∧ (∀ b, o.transfer.completion = some b → b.counter ≠ .word (metaSigCell 1 0 0))) := by
      intro m0 xs m1 vs' fg'
      induction fg' with
      | nil => intro h1 h2 _; exact ⟨h1, h2⟩
      | @cons s0 x mem1 pend1 v xs' fin' vs'' _ _ _ fire _ ih =>
        intro hsig0 hpend0 hxs'
        have hx := hxs' x List.mem_cons_self
        apply ih _ _ (fun y hy => hxs' y (List.mem_cons_of_mem _ hy))
        · cases fire with
          | load | fence | wait | initiate => exact hsig0
          | store _ p m => exact absurd rfl (hx.1 .store p m)
          | update _ p m _ => exact absurd rfl (hx.1 .update p m)
          | discardAdd _ p _ _ _ =>
            by_cases hc : p = metaSigCell 1 0 0
            · subst hc; exact SignalOp.noConfusion (hx.2.1 _ rfl rfl).1
            · dsimp only [l, fwdLaunch]; rw [w.read_other _ _ _ _ (Ne.symm hc)]; exact hsig0
          | bump _ b old _ =>
            by_cases hc : b.counter = .word (metaSigCell 1 0 0)
            · obtain ⟨hop, hamt⟩ := hx.2.1 b rfl hc
              dsimp only [l, fwdLaunch]; simp [bumpMem, hc, hop, hamt, SignalOp.apply, w.read_same]
            · cases hb : b.counter with
              | word q =>
                have hne : metaSigCell 1 0 0 ≠ q := fun h => hc (by rw [hb, h])
                dsimp only [l, fwdLaunch]; simp [bumpMem, hb, w.read_other _ _ _ _ hne, hsig0]
              | delivered _ | rendezvous _ | phase _ => simp [bumpMem, hb, hsig0]
        · cases fire with
          | load | store | update | fence | wait | bump | discardAdd => exact hpend0
          | initiate _ tr _ =>
            intro o ho; simp only [List.mem_cons] at ho
            rcases ho with rfl | ho
            · exact hx.2.2 tr rfl
            · exact hpend0 o ho
    obtain ⟨hsig', hpend'⟩ := hfgProps fg inv.sigZero inv.noPend hxs
    refine ⟨hsig', hpend', ?_, ?_, ?_⟩
    · constructor
      · intro pc' hpc'
        dsimp only at hpc'
        by_cases ha : a = metaCta 0
        · subst ha; simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hpc'; subst hpc'
          exact (inv.m0Past.2 h tl k atPC).2 vs
        · rw [Function.update_of_ne (Ne.symm ha)] at hpc'; exact inv.m0Past.1 pc' hpc'
      · intro h' tl' k' hpc'
        dsimp only at hpc'
        by_cases ha : a = metaCta 0
        · subst ha; simp at hpc'
        · rw [Function.update_of_ne (Ne.symm ha)] at hpc'; exact inv.m0Past.2 h' tl' k' hpc'
    · by_cases ha : a = metaCta 1
      · subst ha
        rcases inv.m1Stuck with ⟨_, _, hpc0⟩ | ⟨pc0, hlt, h', k', hpc0, hk⟩ | ⟨k', hpc0⟩
        · rw [atPC] at hpc0; cases hpc0
        · rw [atPC] at hpc0; injection hpc0 with h1; injection h1 with _ _ hkEq; subst hkEq
          left; refine ⟨pc0 + 1, by omega, ?_⟩; simp [Function.update_self, hk vs]
        · rw [atPC] at hpc0; injection hpc0 with h1; injection h1 with hh _ _
          exfalso; subst hh
          cases fg with
          | cons _ _ _ fire _ =>
            cases fire with
            | wait _ _ _ _ _ actual hread hholds =>
              simp only [Machine.count?, inv.sigZero] at hread
              have hact : actual = 0 := Option.some.inj hread.symm
              rw [hact] at hholds; simp [Cmp.holds] at hholds
      · rcases inv.m1Stuck with ⟨pc0, hle, hpc0⟩ | ⟨pc0, hlt, h', k', hpc0, hk⟩ | ⟨k', hpc0⟩
        · left; exact ⟨pc0, hle, by dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hpc0⟩
        · right; left; exact ⟨pc0, hlt, h', k', by dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hpc0, hk⟩
        · right; right; exact ⟨k', by dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hpc0⟩
    · intro a' ha' h' tl' k' hpc'
      dsimp only at hpc'
      by_cases hEq : a' = a
      · subst hEq; simp at hpc'
      · rw [Function.update_of_ne hEq] at hpc'; exact inv.otherSafe a' ha' h' tl' k' hpc'
  | @deliver pre post o b old hout hcomp _ _ _ _ _ =>
    have hoIn : o ∈ s.pending := by rw [hout]; simp
    obtain ⟨_, hnotDst, hnotCnt⟩ := inv.noPend o hoIn
    have hmem : (deliverMemory w s.toMachine o b old).cell (metaSigCell 1 0 0) = .of .nat 0 := by
      unfold deliverMemory bumpMem
      have hneB : ∀ q, b.counter = .word q → metaSigCell 1 0 0 ≠ q := fun q hq heq =>
        hnotCnt b hcomp (by rw [hq, ← heq])
      have hfold : ∀ (pairs : List (Addr × MemCell)) (m : DistState),
          (∀ p ∈ pairs.map Prod.fst, p ≠ metaSigCell 1 0 0) →
          (pairs.foldl (fun acc (p, v) => w.put acc p v) m).cell (metaSigCell 1 0 0) = m.cell (metaSigCell 1 0 0) := by
        intro pairs
        induction pairs with
        | nil => intro m _; rfl
        | cons pv ps ih =>
          intro m hne
          simp only [List.foldl_cons]
          rw [ih _ (fun p hp => hne p (List.mem_cons_of_mem _ hp)),
            w.read_other _ _ _ _ (Ne.symm (hne pv.1 List.mem_cons_self))]
      have hcopied : ((o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell))).foldl
          (fun acc (p, v) => w.put acc p v) s.mem).cell (metaSigCell 1 0 0) = .of .nat 0 := by
        rw [hfold _ s.mem (fun p hp heq => by
          subst heq
          have hmemZip : ∃ v, (metaSigCell 1 0 0, v) ∈ o.transfer.dst.zip (o.values.getD (o.transfer.src.map s.mem.cell)) := by
            simpa using hp
          obtain ⟨v, hv⟩ := hmemZip
          exact hnotDst (List.of_mem_zip hv).1), inv.sigZero]
      cases hbc : b.counter with
      | word q => rw [w.read_other _ _ _ _ (hneB q hbc)]; exact hcopied
      | delivered _ | rendezvous _ | phase _ => exact hcopied
    refine ⟨hmem, fun o' ho' => inv.noPend o' (by rw [hout]; simp only [List.mem_append, List.mem_cons] at ho' ⊢; tauto),
      inv.m0Past, inv.m1Stuck, inv.otherSafe⟩

private theorem lostSigInv_run {reach w s sched final}
    (inv : LostSigInv reach w s)
    (hrun : Run (fwdLaunch 1 flagsNoOpenPeBar reach negParams w) s sched final) :
    LostSigInv reach w final := by
  induction hrun with
  | nil => exact inv
  | cons st _ ih => exact ih (lostSigInv_step inv st)

/-- **P6 Negative 5 (L142 opening PE barrier omitted, `flagsNoOpenPeBar`, arbitrary `reach`):**
without the L142 opening PE barrier, peer `metaCta 0` delivers `splitPut 0 0 1` (`metaSigCell 1 0 0 := 1`)
BEFORE `metaCta 1`'s L139 C8 `signal_op SET 0` resets `metaSigCell 1 0 0 := 0`; no continuation from that
reachable prefix can ever complete (`metaCta 1` is permanently stuck at `metaWait 0 0`), refuting
`CanCompleteFromEveryPrefix` (lost-signal deadlock). -/
theorem forwarding_no_open_pe_bar_lost_signal_deadlock (reach : ShmemReach) (w : CellWrites) :
    (∃ sched mid,
      Run (fwdLaunch 1 flagsNoOpenPeBar reach negParams w)
        ((fwdLaunch 1 flagsNoOpenPeBar reach negParams w).initial negInit) sched mid ∧
      mid.mem.cell (metaSigCell 1 0 0) = .of .nat 0 ∧
      ∀ sched' final, Run (fwdLaunch 1 flagsNoOpenPeBar reach negParams w) mid sched' final → ¬ Complete final) ∧
    ¬ CanCompleteFromEveryPrefix (fwdLaunch 1 flagsNoOpenPeBar reach negParams w) negInit := by
  let l := fwdLaunch 1 flagsNoOpenPeBar reach negParams w
  have inv0 := negInv_init flagsNoOpenPeBar 0 reach w
  -- metaCta 0 runs 0..15 WITHOUT waiting on any other PE (withOpenPeBar = false!)
  obtain ⟨s1, inv1⟩ := stepMeta_c8ZeroAll inv0 0 rfl
  obtain ⟨s2, inv2⟩ := stepMeta_peOpenBump inv1 0 (by simp)
  obtain ⟨s3, inv3⟩ := stepMeta_peOpenWait inv2 0 (by simp) (by intro h; simp [flagsNoOpenPeBar] at h)
  obtain ⟨s4, inv4⟩ := stepMeta_buildGr1Bump inv3 0 (by simp)
  obtain ⟨s5, inv5⟩ := stepPush_gr1Bump inv4 0 (by simp [NegState.init])
  obtain ⟨s6, inv6⟩ := stepMeta_gr1Wait inv5 0 (by simp) (by simp [NegState.gridBarCnt])
  -- metaCta 0 runs 16..18 and delivers splitPut 0 0 1 (setting metaSigCell 1 0 0 := 1)
  obtain ⟨s7, inv7⟩ := stepMeta_metaPut inv6 0 0 0 (by simp)
  obtain ⟨s8, inv8⟩ := stepMeta_metaPut inv7 0 0 1 (by simp)
  obtain ⟨s9, inv9⟩ := stepMeta_metaPut inv8 0 1 0 (by simp)
  obtain ⟨s10, h10⟩ := deliverMeta inv9 0 1 0 (by simp) (by simp [NegState.init])
  have hclose : ∀ {ns0 : NegState}, NegInv flagsNoOpenPeBar 0 reach w ns0 s10 →
      ns0.mPC 0 = 19 → ns0.mPC 1 = 0 → ns0.dataInit = false → ns0.fwdInit = false →
      ns0.metaDeliv 0 1 0 = true →
      (∃ sched mid,
        Run l (l.initial negInit) sched mid ∧
        mid.mem.cell (metaSigCell 1 0 0) = .of .nat 0 ∧
        ∀ sched' final, Run l mid sched' final → ¬ Complete final) ∧
      ¬ CanCompleteFromEveryPrefix l negInit := by
    intro ns0 inv10 hm0 hm1 hdi0 hfi0 hmd01
    obtain ⟨mid, invMid⟩ := stepMeta_c8Zero1 inv10 1 ⟨0, by decide⟩ hm1
    obtain ⟨schedMid, runMid⟩ := invMid.reachCfg
    have hSig0 : mid.mem.cell (metaSigCell 1 0 0) = .of .nat 0 := by
      have hsc : sigCellOf 1 ⟨0, by decide⟩ = metaSigCell 1 0 0 := sigCellOf_meta 1 0 0
      rw [← hsc, invMid.memSig 1 ⟨0, by decide⟩]; simp [flagsNoOpenPeBar]
    have hLost : LostSigInv reach w mid := by
      refine ⟨hSig0, ?_, ?_, ?_, ?_⟩
      · intro o ho
        rcases invMid.pendAll o ho with ⟨_, _, _, hdi, _⟩ | ⟨_, _, _, hfi, _⟩ | ⟨s0, d0, _, htr, _, hmd⟩ | ⟨s0, d0, _, htr, _, _⟩
        · rw [hdi0] at hdi; cases hdi
        · rw [hfi0] at hfi; cases hfi
        · have hne : ¬ (s0 = 0 ∧ d0 = 1) := fun ⟨hs, hd⟩ => by subst hs; subst hd; rw [hmd01] at hmd; cases hmd
          refine ⟨?_, by rw [htr]; simp [splitPut, recvSplitsCell, metaSigCell], fun b hb hc => ?_⟩
          · intro hc; rw [htr] at hc; simp [splitPut] at hc
            obtain ⟨rfl, rfl, _⟩ := metaSigCell_inj hc; exact hne ⟨rfl, rfl⟩
          · rw [htr] at hb; simp [splitPut] at hb; subst hb; simp at hc
            obtain ⟨rfl, rfl, _⟩ := metaSigCell_inj hc; exact hne ⟨rfl, rfl⟩
        · refine ⟨by rw [htr]; simp [offsetPut, metaSigCell], by rw [htr]; simp [offsetPut, recvOffsetsCell, metaSigCell],
            fun b hb hc => by rw [htr] at hb; simp [offsetPut] at hb; subst hb; simp at hc; obtain ⟨_, _, hne⟩ := metaSigCell_inj hc; exact absurd hne (by decide)⟩
      · refine ⟨fun pc hpc => ?_, fun _ _ _ hpc => ?_⟩
        · have := invMid.pcM 0; rw [hpc] at this; injection this with h1; injection h1 with h2
          simp only [Function.update_of_ne (show (0 : Fin 4) ≠ 1 by decide), hm0] at h2; omega
        · have := invMid.pcM 0; rw [hpc] at this; cases this
      · left; refine ⟨1, by omega, ?_⟩; simpa [hm1] using invMid.pcM 1
      · intro a ha h tl k hpc
        cases hr : agentRole a with
        | none =>
          have hnone : mid.pc a = none := by
            have hpcNone : ∀ {s0 s1 : Config Nat} {cs : Schedule}, Run l s0 cs s1 → s0.pc a = none → s1.pc a = none := by
              intro s0 s1 cs r; induction r with
              | nil => exact id
              | cons st _ ih =>
                intro hn; apply ih; cases st with
                | @segment a' _ _ _ atPC _ _ _ _ =>
                  by_cases he : a = a'
                  · subst he; rw [hn] at atPC; cases atPC
                  · simp [Function.update_of_ne he, hn]
                | @fire a' _ _ _ _ _ atPC _ _ =>
                  by_cases he : a = a'
                  · subst he; rw [hn] at atPC; cases atPC
                  · simp [Function.update_of_ne he, hn]
                | deliver => exact hn
            exact hpcNone runMid (by simp [Launch.initial, l, fwdLaunch, hr])
          rw [hnone] at hpc; cases hpc
        | some pair =>
          rcases pair with ⟨isMeta, r⟩
          have hEq := agentRole_eq_some_iff.mp hr
          cases isMeta
          · simp at hEq; subst hEq; rw [invMid.pcP r] at hpc; cases hpc
          · simp at hEq; subst hEq; rw [invMid.pcM r] at hpc; cases hpc
    have hNever : ∀ sched' final, Run l mid sched' final → ¬ Complete final := fun sched' final hrun' hcomp => by
      have hinv := lostSigInv_run hLost hrun'
      rcases hinv.m1Stuck with ⟨_, _, hpc⟩ | ⟨_, _, _, _, hpc, _⟩ | ⟨_, hpc⟩ <;> (rw [hcomp.1 (metaCta 1)] at hpc; cases hpc)
    exact ⟨⟨schedMid, mid, runMid, hSig0, hNever⟩, fun hcan => by
      obtain ⟨sched', final, hrun', hcomp⟩ := hcan schedMid mid runMid
      exact hNever sched' final hrun' hcomp⟩
  rcases h10 with ⟨inv10, _⟩ | ⟨_, inv10, _⟩
  · exact hclose inv10 (by simp) (by simp [NegState.init]) rfl rfl (by simp)
  · exact hclose inv10 (by simp) (by simp [NegState.init]) rfl rfl (by simp)

/-! ## 9. Axiom and trust-assumption audits -/

#axiomsClean forwarding_no_hop1_quiet_stale_and_race
#axiomsClean forwarding_no_hop2_quiet_stale_inflight_fault
#axiomsClean forwarding_no_hop2_quiet_race_and_not_drf
#axiomsClean forwarding_plain_wait_race_and_not_drf
#axiomsClean forwarding_no_c8_zero_stale_inflight_fault
#axiomsClean forwarding_no_c8_zero_race_and_not_drf
#axiomsClean forwarding_no_open_pe_bar_lost_signal_deadlock

#print_trust_assumptions forwarding_no_hop1_quiet_stale_and_race
#print_trust_assumptions forwarding_no_hop2_quiet_stale_inflight_fault
#print_trust_assumptions forwarding_no_hop2_quiet_race_and_not_drf
#print_trust_assumptions forwarding_plain_wait_race_and_not_drf
#print_trust_assumptions forwarding_no_c8_zero_stale_inflight_fault
#print_trust_assumptions forwarding_no_c8_zero_race_and_not_drf
#print_trust_assumptions forwarding_no_open_pe_bar_lost_signal_deadlock

end VeriTile.Bench.MoeAllToAllInterNode.ForwardingNegatives

