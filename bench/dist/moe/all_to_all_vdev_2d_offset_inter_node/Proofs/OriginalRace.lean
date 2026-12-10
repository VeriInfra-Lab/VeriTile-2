/-
P6 — Negative Controls on the Parameterized D3 Model (`d3Launch`).

On the EXACT same parameterized launch `d3Launch (withQuiet shmemWaits : Bool)` from
`Proofs/RepairedModel.lean` (so the only differences from `repairedLaunch` are the protocol flags):

1. **Missing `quiet` before `signal_op` (`withQuiet = false, shmemWaits = true`, L224–L226):**
   - `original_no_quiet_stale_inflight_fault`: explicit reachable prefix where `pushCta 0` issues
     `dataPut negParams 0 3` (sender 0 → rank 3 via relay 2), executes `nvshmem_fence`, and signals
     `relaySigCell 2 0` without calling `quiet`; `metaCta 3` observes `relaySigCell 2 0 = 1` and
     reaches `initiate (getTransfer negParams 0 3)` while `dataPut 0 3` is still pending,
     `InFlight`, holding stale value `bf16Cell 7` (instead of sender value `bf16Cell 9`), causing
     a `Fault` (`¬ Safe`).
   - `original_no_quiet_race`, `original_no_quiet_not_drf`, `original_no_quiet_not_implements_all`:
     continuing two steps from that prefix (deliver `dataPut 0 3` at `i`, then fire `metaCta 3`'s
     `initiate (getTransfer negParams 0 3)` at `i + 1`) yields an explicit signed `DataRace` on
     `negParams.relayDataCell 0 3 0`, proving `¬ DRF` and `¬ ImplementsAll`.

2. **Plain/CUDA-atomic wait at L236 (`withQuiet = true, shmemWaits = false`, A3/W1 conflict):**
   - `original_plain_wait_race`, `original_plain_wait_not_drf`, `original_plain_wait_not_implements_all`:
     delivering `splitPut 0 0` (SHMEM `.shmem .release` write to `metaSigCell 0 0 0`) at `i` and
     firing `metaCta 0`'s plain `.atomic .sys .acquire` wait on `metaSigCell 0 0 0` at `i + 1`
     yields an explicit signed `DataRace` under A3/W1 (`Mode.AtomicFor = False` and
     `Mode.Pairs = False` for mixed SHMEM/atomic families), proving `¬ DRF` and `¬ ImplementsAll`.

All headline theorems pass `#axiomsClean` and `#print_trust_assumptions` (`none`), with zero
direct `CountingEdge`s.
-/
import bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedModel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.MoeAllToAllInterNode.OriginalRace

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.RepairedModel
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private mkStep from bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedModel

/-! ## 1. Concrete 2-node × 2-local-rank fixture (`0 → 3` cross-node relay via rank `2`) -/

/-- Minimal cross-node D3 parameters: `H = 1`, `maxNumToken = 2`, rank `0` (node 0, local rank 0)
sends 1 token row to rank `3` (node 1, local rank 1) via relay rank `2` (node 1, local rank 0). -/
def negParams : Params where
  H := 1
  maxNumToken := 2
  count := fun s d => if s = 0 ∧ d = 3 then 1 else 0

theorem negParams_fits : negParams.FitsRelay := by
  intro s tn
  fin_cases s <;> fin_cases tn <;> decide

/-- Encode a real scalar as a BF16 `MemCell` (matching T04's `SignalBeforeDelivery`). -/
noncomputable def bf16Cell (v : ℝ) : MemCell := .of .bf16 (FloatDType.bf16.ofReal v)

theorem bf16Cell_seven_ne_nine : bf16Cell 7 ≠ bf16Cell 9 := by
  intro h
  have h1 := congrArg (fun c => (c.readAs .bf16).bind id) h
  simp [bf16Cell, FloatDType.ofReal] at h1

/-- Concrete valid initial state: `in_splits` matches `negParams.count`, all signals are `0`,
sender `0`'s input cell holds `bf16Cell 9`, and relay `2`'s staging cell holds stale `bf16Cell 7`. -/
noncomputable def negInit : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      if q.region = "in_splits" then
        if q.space = .global 0 ∧ q.offset = 3 then .of .nat 1 else .of .nat 0
      else if q.region = "meta_signal" ∨ q.region = "relay_signal" then
        .of .nat 0
      else if q.region = "input" then
        bf16Cell 9
      else if q.region = "transfer_buffer" then
        bf16Cell 7
      else
        .of .nat 0 }

theorem negInit_valid : ValidInit negParams negInit := by
  refine ⟨?_, ?_, ?_⟩
  · intro s d
    fin_cases s <;> fin_cases d <;>
      simp [negInit, negParams, inSplitsCell]
  · intro d s k
    simp [negInit, metaSigCell]
  · intro rel sn
    simp [negInit, relaySigCell]

theorem negParams_relayDataCell_0_3 : negParams.relayDataCell 0 3 0 = relayCell 2 0 := by
  simp [Params.relayDataCell, Params.perNodeOffset, negParams, relayOf, nodeOf, localRankOf, rankOf]

theorem negParams_sendDataCell_0_3 : negParams.sendDataCell 0 3 0 = inputCell 0 0 := by
  simp [Params.sendDataCell, Params.sendOffset, prefixSum, negParams]

theorem negParams_outputDataCell_0_3 : negParams.outputDataCell 0 3 0 = outputCell 3 0 := by
  simp [Params.outputDataCell, Params.recvOffset, prefixSum, negParams]

theorem negParams_dataPut_0_3 :
    dataPut negParams 0 3 =
      ⟨[inputCell 0 0], [relayCell 2 0], true,
        some ⟨.delivered (pushCta 0), .add, 1, .shmem .release⟩⟩ := by
  unfold dataPut
  rw [show negParams.count 0 3 * negParams.H = 1 from rfl]
  simp [negParams_sendDataCell_0_3, negParams_relayDataCell_0_3]

theorem negParams_dataPut_empty {s d : Fin 4} (hne : ¬ (s = 0 ∧ d = 3)) :
    (dataPut negParams s d).src = [] ∧ (dataPut negParams s d).dst = [] := by
  simp [dataPut, negParams, hne]

theorem negParams_getTransfer_0_3 :
    getTransfer negParams 0 3 =
      ⟨[relayCell 2 0], [outputCell 3 0], false,
        some ⟨.delivered (metaCta 3), .add, 1, .shmem .release⟩⟩ := by
  unfold getTransfer
  rw [show negParams.count 0 3 * negParams.H = 1 from rfl]
  simp [negParams_relayDataCell_0_3, negParams_outputDataCell_0_3, pullCtaOf, localRankOf]

/-! ## 2. General pending-balance & adjacent-index `¬ HB` lemmas -/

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

/-- Any `HB` between adjacent indices `i` and `i + 1` must be a single `DirectHB` edge. -/
private theorem directHB_of_hb_succ {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    (hhb : HB l h q i (i + 1)) : DirectHB l h q i (i + 1) := by
  cases hhb with
  | single d => exact d
  | tail h1 h2 =>
    have := HB.lt h1
    have := h2.choose_spec.choose_spec.2.2.1
    omega

/-- No `DirectHB` can go from `.delivered a t st` at `i` to `.issued b ⟨b, .initiate t', .noValue⟩` at `i + 1`. -/
private theorem not_hb_delivered_to_initiate {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    {a b : Agent} {t t' : Transfer} {st : Nat}
    (hi : h[i]? = some (.delivered a t st))
    (hj : h[i + 1]? = some (.issued b ⟨b, .initiate t', .noValue⟩)) :
    ¬ HB l h q i (i + 1) := by
  intro hhb
  obtain ⟨x, y, hx, hy, _, hdir⟩ := directHB_of_hb_succ hhb
  rw [hi] at hx; cases hx
  rw [hj] at hy; cases hy
  rcases hdir with hpo | hround | hinit | hsync | hcnt | hbar | hquiet
  · simp [Occurrence.program?] at hpo
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hyw, _⟩ := hround
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, hx', _⟩ := hinit; cases hx'
  · obtain ⟨_, _, _, _, _, hy', _, _, ⟨_, _, _, _, haq, _⟩⟩ := hsync
    simp [Occurrence.event?] at hy'
    rcases hy' with rfl
    simp [Event.acquireOf?] at haq
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hyw, _⟩ := hcnt
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, _, _, hyw, _⟩ := hbar.target
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hlt1, hlt2, _⟩ := hquiet.counted
    omega

/-- No `DirectHB` can go from `.delivered a (splitPut s0 d0) st` at `i` to a plain CUDA-atomic
wait `.issued b ⟨b, .wait (.word (metaSigCell d0 s0 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩` at `i + 1`. -/
private theorem not_hb_delivered_split_to_plain_wait {P : Type} {l : Launch P} {h : History} {q : Addr} {i : Nat}
    {a b : Agent} {s0 d0 : Fin 4} {st : Nat}
    (hi : h[i]? = some (.delivered a (splitPut s0 d0) st))
    (hj : h[i + 1]? = some (.issued b ⟨b, .wait (.word (metaSigCell d0 s0 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩)) :
    ¬ HB l h q i (i + 1) := by
  intro hhb
  obtain ⟨x, y, hx, hy, _, hdir⟩ := directHB_of_hb_succ hhb
  rw [hi] at hx; cases hx
  rw [hj] at hy; cases hy
  rcases hdir with hpo | hround | hinit | hsync | hcnt | hbar | hquiet
  · simp [Occurrence.program?] at hpo
  · obtain ⟨c, _, _, _, _, _, _, hbarC, _, _, _, _, _, _, _, _, hyw, _⟩ := hround
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
    rcases hyw with ⟨_, rfl, _, _, _⟩
    exact hbarC
  · obtain ⟨_, _, hx', _⟩ := hinit; cases hx'
  · obtain ⟨rel, acq, c, m, hrx, hry, _, _, ⟨_, m1, m2, hrel, haq, hpairs⟩⟩ := hsync
    simp [Occurrence.event?] at hrx hry
    subst hrx; subst hry
    simp [Event.releaseOf?, Event.acquireOf?, splitPut] at hrel haq
    rcases hrel with ⟨rfl, rfl⟩; rcases haq with ⟨_, rfl⟩
    simp [Mode.Pairs] at hpairs
  · obtain ⟨_, _, _, _, _, m1, _, _, m2, _, hx', hbmp, hy', _, _, _, hpairs⟩ := hcnt
    rw [hi] at hx'; rw [hj] at hy'
    simp [Occurrence.event?] at hx' hy'
    rcases hx' with ⟨rfl, rfl⟩; rcases hy' with ⟨_, _, _, _, rfl⟩
    simp [Event.bump?, splitPut] at hbmp
    rcases hbmp with ⟨_, _, rfl⟩
    simp [Mode.Pairs] at hpairs
  · obtain ⟨_, c, _, _, hyw, hbarC⟩ := hbar.target
    rw [hj] at hyw; simp [Occurrence.event?] at hyw
    rcases hyw with ⟨_, rfl, _, _⟩
    exact hbarC
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hlt1, hlt2, _⟩ := hquiet.counted
    omega

/-! ## 3. Lightweight reachable-prefix stepper on `d3Launch wq sw negParams w` -/

private structure NegState where
  mPC : Fin 4 → Nat
  pPC : Fin 4 → Nat
  metaDeliv : Fin 4 → Fin 4 → Fin 2 → Bool
  relaySig : Fin 4 → Fin 2 → Bool
  data03Init : Bool
  data03Deliv : Bool

private def NegState.init : NegState where
  mPC := fun _ => 0
  pPC := fun _ => 0
  metaDeliv := fun _ _ _ => false
  relaySig := fun _ _ => false
  data03Init := false
  data03Deliv := false

private def NegState.peBarCnt (ns : NegState) : Nat :=
  (if 0 < ns.mPC 0 then 1 else 0) + (if 0 < ns.mPC 1 then 1 else 0) +
  (if 0 < ns.mPC 2 then 1 else 0) + (if 0 < ns.mPC 3 then 1 else 0)

private def NegState.gridBarCnt (ns : NegState) (r : Fin 4) : Nat :=
  (if 2 < ns.mPC r then 1 else 0) + (if 22 < ns.mPC r then 1 else 0) +
  (if 0 < ns.pPC r then 1 else 0) + (if 10 < ns.pPC r then 1 else 0)

private def NegState.intraBarCnt (ns : NegState) (n : Fin 2) : Nat :=
  (if 20 < ns.mPC (rankOf n 0) then 1 else 0) + (if 20 < ns.mPC (rankOf n 1) then 1 else 0)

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

/-- Lightweight invariant sufficient to drive BOTH negative controls (`wq = false, sw = true`
up to `mPC 3 = 25, pPC 0 = 10, pPC 3 = 11`, and `wq = true, sw = false` up to `mPC 0 = 12`). -/
private structure NegInv (wq sw : Bool) (w : CellWrites) (ns : NegState) (s : Config Nat) : Prop where
  reach : Reachable (d3Launch wq sw negParams w) negInit s
  mBnd : ∀ r, ns.mPC r ≤ 25
  pBnd : ∀ r, ns.pPC r ≤ (if wq then 1 else 11)
  pcM : ∀ r, s.pc (metaCta r) = some (.ready (ns.mPC r))
  pcP : ∀ r, s.pc (pushCta r) = some (.ready (ns.pPC r))
  memInSplits : ∀ r d, s.mem.cell (inSplitsCell r d) = .of .nat (negParams.count r d)
  memInput0 : s.mem.cell (inputCell 0 0) = bf16Cell 9
  memRelay2 : ns.data03Deliv = false → s.mem.cell (relayCell 2 0) = bf16Cell 7
  memMetaSig : ∀ d s0 k, s.mem.cell (metaSigCell d s0 k) = .of .nat (if ns.metaDeliv s0 d k then 1 else 0)
  memRelaySig : ∀ rel sn, s.mem.cell (relaySigCell rel sn) = .of .nat (if ns.relaySig rel sn then 1 else 0)
  cntPe : Counter.value (d3Launch wq sw negParams w).initialCount s.trace peBar = ns.peBarCnt
  cntGrid : ∀ r, Counter.value (d3Launch wq sw negParams w).initialCount s.trace (gridBar r) = ns.gridBarCnt r
  cntIntra : ∀ n, Counter.value (d3Launch wq sw negParams w).initialCount s.trace (intraBar n) = ns.intraBarCnt n
  pendAll : ∀ o ∈ s.pending,
    (o.owner = pushCta 0 ∧ o.transfer = dataPut negParams 0 3 ∧ o.values = none ∧
      ns.data03Init = true ∧ ns.data03Deliv = false) ∨
    ((∃ r0, o.owner = pushCta r0) ∧ o.transfer.dst = [] ∧ o.transfer.nbi = true) ∨
    (∃ s0 d0, o.owner = metaCta s0 ∧ o.transfer = splitPut s0 d0 ∧ o.values = none ∧ ns.metaDeliv s0 d0 0 = false) ∨
    (∃ s0 d0, o.owner = metaCta s0 ∧ o.transfer = offsetPut s0 d0 ∧ o.values = none ∧ ns.metaDeliv s0 d0 1 = false)
  hasData03 : ns.data03Init = true → ns.data03Deliv = false →
    ∃ o ∈ s.pending, o.owner = pushCta 0 ∧ o.transfer = dataPut negParams 0 3 ∧ o.values = none
  uniqData03 : ∀ pre o post, s.pending = pre ++ o :: post → o.transfer = dataPut negParams 0 3 →
    ∀ o' ∈ pre ++ post, o'.transfer ≠ dataPut negParams 0 3
  hasMeta : ∀ s0 d0 k0, (if k0 = 0 then 4 + 2 * d0.val else 5 + 2 * d0.val) < ns.mPC s0 →
    ns.metaDeliv s0 d0 k0 = false →
    ∃ o ∈ s.pending, o.owner = metaCta s0 ∧
      o.transfer = (if k0 = 0 then splitPut s0 d0 else offsetPut s0 d0) ∧ o.values = none
  uniqMeta : ∀ pre o post (s0 d0 : Fin 4) (k0 : Fin 2), s.pending = pre ++ o :: post →
    o.transfer = (if k0 = 0 then splitPut s0 d0 else offsetPut s0 d0) →
    ∀ o' ∈ pre ++ post, o'.transfer ≠ (if k0 = 0 then splitPut s0 d0 else offsetPut s0 d0)
  noMetaDelivBefore : ∀ s0 d0 k0, ns.mPC s0 ≤ (if k0 = 0 then 4 + 2 * d0.val else 5 + 2 * d0.val) →
    ns.metaDeliv s0 d0 k0 = false
  noMetaPendBefore : ∀ o ∈ s.pending, ∀ (s0 d0 : Fin 4) (k0 : Fin 2),
    o.transfer = (if k0 = 0 then splitPut s0 d0 else offsetPut s0 d0) →
    (if k0 = 0 then 4 + 2 * d0.val else 5 + 2 * d0.val) < ns.mPC s0

private theorem negInv_init (wq sw : Bool) (w : CellWrites) :
    NegInv wq sw w NegState.init ((d3Launch wq sw negParams w).initial negInit) where
  reach := ⟨[], .nil _⟩
  mBnd _ := by simp [NegState.init]
  pBnd _ := by simp [NegState.init]
  pcM r := by simp [Launch.initial, d3Launch, NegState.init]
  pcP r := by simp [Launch.initial, d3Launch, NegState.init]
  memInSplits r d := negInit_valid.1 r d
  memInput0 := by simp [Launch.initial, negInit, inputCell]
  memRelay2 _ := by simp [Launch.initial, negInit, relayCell]
  memMetaSig d s0 k := by simpa [NegState.init] using negInit_valid.2.1 d s0 k
  memRelaySig rel sn := by simpa [NegState.init] using negInit_valid.2.2 rel sn
  cntPe := by simp [Launch.initial, Machine.trace, Counter.value, NegState.peBarCnt, NegState.init, d3Launch, Launch.initialCount, peBar]
  cntGrid r := by simp [Launch.initial, Machine.trace, Counter.value, NegState.gridBarCnt, NegState.init, d3Launch, Launch.initialCount, gridBar]
  cntIntra n := by simp [Launch.initial, Machine.trace, Counter.value, NegState.intraBarCnt, NegState.init, d3Launch, Launch.initialCount, intraBar]
  pendAll _ ho := by simp [Launch.initial] at ho
  hasData03 h := by simp [NegState.init] at h
  uniqData03 _ _ _ hp := by simp [Launch.initial] at hp
  hasMeta _ _ _ h := by simp [NegState.init] at h
  uniqMeta _ _ _ _ _ _ hp := by simp [Launch.initial] at hp
  noMetaDelivBefore _ _ _ _ := rfl
  noMetaPendBefore _ ho := by simp [Launch.initial] at ho

private theorem negInv_not_inFlight_of_region {wq sw w ns s} (inv : NegInv wq sw w ns s)
    {q : Addr} (h1 : q.region ≠ "recv_splits") (h2 : q.region ≠ "recv_offsets")
    (h3 : q.region ≠ "transfer_buffer") : ¬ InFlight s.trace q := by
  intro hif
  obtain ⟨sched, run⟩ := inv.reach
  obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, hdst, _⟩ | ⟨s0, d0, _, htr, _⟩ | ⟨s0, d0, _, htr, _⟩
  · rw [htr, negParams_dataPut_0_3] at hq; simp at hq; exact h3 (by rw [hq]; rfl)
  · rw [hdst] at hq; cases hq
  · rw [htr] at hq; simp [splitPut] at hq; exact h1 (by rw [hq]; rfl)
  · rw [htr] at hq; simp [offsetPut] at hq; exact h2 (by rw [hq]; rfl)

private theorem negInv_not_inFlight_recv {wq sw w ns s} (inv : NegInv wq sw w ns s)
    (d0 s0 : Fin 4) (k0 : Fin 2) (hd : ns.metaDeliv s0 d0 k0 = true) :
    ¬ InFlight s.trace (if k0 = 0 then recvSplitsCell d0 s0 else recvOffsetsCell d0 s0) := by
  intro hif
  obtain ⟨sched, run⟩ := inv.reach
  obtain ⟨o, ho, hq⟩ := inFlight_implies_mem_pending run hif
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, hdst, _⟩ | ⟨s1, d1, _, htr, _, hdF⟩ | ⟨s1, d1, _, htr, _, hdF⟩
  · rw [htr, negParams_dataPut_0_3] at hq
    split_ifs at hq <;> simp [recvSplitsCell, recvOffsetsCell, relayCell] at hq
  · rw [hdst] at hq; cases hq
  · rw [htr] at hq
    fin_cases k0
    · simp [splitPut, recvSplitsCell] at hq hd
      have h1 : d0 = d1 := Fin.ext hq.1; have h2 : s0 = s1 := Fin.ext hq.2
      subst h1; subst h2; rw [hd] at hdF; cases hdF
    · simp [splitPut, recvOffsetsCell, recvSplitsCell] at hq
  · rw [htr] at hq
    fin_cases k0
    · simp [offsetPut, recvSplitsCell, recvOffsetsCell] at hq
    · simp [offsetPut, recvOffsetsCell] at hq hd
      have h1 : d0 = d1 := Fin.ext hq.1; have h2 : s0 = s1 := Fin.ext hq.2
      subst h1; subst h2; rw [hd] at hdF; cases hdF

private theorem negInv_no_pending_blocking {wq sw w ns s} (inv : NegInv wq sw w ns s) :
    ∀ o ∈ s.pending, o.transfer.nbi = true := by
  intro o ho
  rcases inv.pendAll o ho with ⟨_, htr, _⟩ | ⟨_, _, hnbi⟩ | ⟨_, _, _, htr, _⟩ | ⟨_, _, _, htr, _⟩
  · rw [htr]; rfl
  · exact hnbi
  · rw [htr]; rfl
  · rw [htr]; rfl

private theorem negInv_no_meta_pending_of_metaCta {wq sw w ns s} (inv : NegInv wq sw w ns s)
    (r : Fin 4) (hpc : ns.mPC r = 0) : ∀ o ∈ s.pending, o.owner ≠ metaCta r := by
  intro o ho hown
  rcases inv.pendAll o ho with ⟨h1, _⟩ | ⟨⟨r0, h1⟩, _, _⟩ | ⟨s0, d0, h1, htr, _⟩ | ⟨s0, d0, h1, htr, _⟩
  · rw [h1] at hown; simp [pushCta, metaCta] at hown
  · rw [h1] at hown; simp [pushCta, metaCta] at hown
  · rw [h1] at hown; have : s0 = r := by simp [metaCta] at hown; exact Fin.ext hown
    subst this; have := inv.noMetaPendBefore o ho s0 d0 0 (by simpa using htr); simp at this; omega
  · rw [h1] at hown; have : s0 = r := by simp [metaCta] at hown; exact Fin.ext hown
    subst this; have := inv.noMetaPendBefore o ho s0 d0 1 (by simpa using htr); simp at this; omega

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

private theorem counter_val_append {ic : Counter → Nat} {tr : Trace} {a : Agent} {e : Event} {c : Counter} :
    Counter.value ic (tr ++ [(a, e)]) c =
      match e.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value ic tr c) b.amount else Counter.value ic tr c
      | none => Counter.value ic tr c := by
  simp [Counter.value, List.foldl_append]; rfl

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

private theorem no_pending_fence_of_non_arrival {wq sw w ns s} (inv : NegInv wq sw w ns s)
    {mem1 : DistState} {occ : Occurrence} {x : Emission}
    (hnotArr : ∀ n o, x.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) :
    ¬ PendingFence { mem := mem1, history := s.history ++ [occ], pending := s.pending } x := by
  rintro (⟨old, ho, _, _, _, _, _, hnbi, _⟩ | ⟨⟨n, o, hev⟩, _⟩)
  · have := negInv_no_pending_blocking inv old ho; rw [this] at hnbi; cases hnbi
  · exact hnotArr n o hev

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem splitPut_ne_data03 (s0 d0 : Fin 4) : splitPut s0 d0 ≠ dataPut negParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [splitPut, negParams_dataPut_0_3, recvSplitsCell, relayCell] at this

private theorem offsetPut_ne_data03 (s0 d0 : Fin 4) : offsetPut s0 d0 ≠ dataPut negParams 0 3 := by
  intro h; have := congrArg Transfer.dst h; simp [offsetPut, negParams_dataPut_0_3, recvOffsetsCell, relayCell] at this

private theorem splitPut_ne_offsetPut (s0 d0 s1 d1 : Fin 4) : splitPut s0 d0 ≠ offsetPut s1 d1 := by
  intro h; have := congrArg Transfer.dst h; simp [splitPut, offsetPut, recvSplitsCell, recvOffsetsCell] at this

private theorem splitPut_inj {s0 d0 s1 d1 : Fin 4} (h : splitPut s0 d0 = splitPut s1 d1) :
    s0 = s1 ∧ d0 = d1 := by
  have := congrArg Transfer.dst h
  simp only [splitPut, List.cons.injEq, and_true, recvSplitsCell, Addr.mk.injEq, Space.global.injEq] at this
  exact ⟨Fin.ext this.2.2, Fin.ext this.1⟩

private theorem offsetPut_inj {s0 d0 s1 d1 : Fin 4} (h : offsetPut s0 d0 = offsetPut s1 d1) :
    s0 = s1 ∧ d0 = d1 := by
  have := congrArg Transfer.dst h
  simp only [offsetPut, List.cons.injEq, and_true, recvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at this
  exact ⟨Fin.ext this.2.2, Fin.ext this.1⟩

/-- Helper: prefix of `metaPlan wq sw negParams r` for `k < 25` is independent of `wq`. -/
private theorem metaPlan_prefix_eq (wq sw : Bool) (r : Fin 4) {k : Nat} (hk : k < 25) :
    (metaPlan wq sw negParams r)[k]? = (metaPlan false sw negParams r)[k]? := by
  interval_cases k <;> cases wq <;> rfl

/-- Advance `metaCta r` by one turn (`pc → pc + 1`, for `pc < 25`) when its guard holds. -/
private theorem advMeta {wq sw w ns s} (inv : NegInv wq sw w ns s) (r : Fin 4)
    (hlt : ns.mPC r < 25)
    (hguard :
      (ns.mPC r = 1 → 4 ≤ ns.peBarCnt) ∧
      (ns.mPC r = 3 → 2 ≤ ns.gridBarCnt r) ∧
      (∀ s0 : Fin 4, ns.mPC r = 12 + 2 * s0.val → ns.metaDeliv s0 r 0 = true) ∧
      (∀ s0 : Fin 4, ns.mPC r = 13 + 2 * s0.val → ns.metaDeliv s0 r 1 = true) ∧
      (ns.mPC r = 20 → ∀ s0 : Fin 4, ns.metaDeliv s0 r 0 = true ∧ ns.metaDeliv s0 r 1 = true) ∧
      (ns.mPC r = 21 → 2 ≤ ns.intraBarCnt (nodeOf r)) ∧
      (ns.mPC r = 23 → 4 ≤ ns.gridBarCnt r) ∧
      (ns.mPC r = 24 → ns.metaDeliv (rankOf 0 0) r 1 = true ∧ ns.relaySig (rankOf (nodeOf r) 0) 0 = true)) :
    ∃ s', NegInv wq sw w { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) } s' := by
  let l := d3Launch wq sw negParams w
  let ns' : NegState := { ns with mPC := Function.update ns.mPC r (ns.mPC r + 1) }
  have hpe_upd : ns'.peBarCnt = ns.peBarCnt + if ns.mPC r = 0 then 1 else 0 := by
    unfold NegState.peBarCnt; dsimp [ns']
    fin_cases r <;> (simp [Function.update_apply]; split_ifs <;> omega)
  have hgrid_upd : ∀ r' : Fin 4, ns'.gridBarCnt r' =
      ns.gridBarCnt r' + if r' = r ∧ (ns.mPC r = 2 ∨ ns.mPC r = 22) then 1 else 0 := fun r' => by
    unfold NegState.gridBarCnt; dsimp [ns']
    by_cases hr' : r' = r
    · subst hr'; simp only [Function.update_self, true_and]; split_ifs <;> omega
    · simp only [Function.update_of_ne hr', hr', false_and, ↓reduceIte, Nat.add_zero]
  have hintra_upd : ∀ n : Fin 2, ns'.intraBarCnt n =
      ns.intraBarCnt n + if n = nodeOf r ∧ ns.mPC r = 20 then 1 else 0 := fun n => by
    unfold NegState.intraBarCnt; dsimp [ns']
    fin_cases r <;> fin_cases n <;> simp [nodeOf, rankOf, Function.update_apply] <;> split_ifs <;> omega
  -- Helper that builds `NegInv` after any `metaCta r` turn that neither changes tracked memory cells nor `pending`
  have mkNoMemNoPend : ∀ (st : PlanStep) (mem1 : DistState) (ret : Option MemCell),
      (metaPlan false sw negParams r)[ns.mPC r]? = some st →
      st.seg.agent = metaCta r → st.emit.actor = metaCta r →
      (∀ q ∈ st.seg.reads s.mem ∪ st.seg.writes s.mem, AccessibleAt l.symm (metaCta r) q ∧ ¬ InFlight s.trace q) →
      st.seg.run s.mem = some mem1 →
      (∀ r' d, mem1.cell (inSplitsCell r' d) = s.mem.cell (inSplitsCell r' d)) →
      mem1.cell (inputCell 0 0) = s.mem.cell (inputCell 0 0) →
      mem1.cell (relayCell 2 0) = s.mem.cell (relayCell 2 0) →
      (∀ d s0 k, mem1.cell (metaSigCell d s0 k) = s.mem.cell (metaSigCell d s0 k)) →
      (∀ rel sn, mem1.cell (relaySigCell rel sn) = s.mem.cell (relaySigCell rel sn)) →
      st.emit.event.AccessibleBy l.symm (metaCta r) →
      (∀ k q m, (k, q, m) ∈ st.emit.event.accesses → ¬ InFlight s.trace q) →
      ¬ PendingFence { mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit →
      Fire l { mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending } st.emit mem1 s.pending ret →
      (st.emit.event.bump? = if ns.mPC r = 0 then some ⟨peBar, .add, 1, .shmem .release⟩
        else if ns.mPC r = 2 ∨ ns.mPC r = 22 then some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
        else if ns.mPC r = 20 then some ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩
        else none) →
      (ns.mPC r < 4 ∨ 12 ≤ ns.mPC r) →
      ∃ s', NegInv wq sw w ns' s' := by
    intro st mem1 ret hst hownSeg hact haccSeg hrunSeg hIn hI0 hR2 hMS hRS haccE hfreeE hordE hfire hbmp hnotPut
    have hstW : (metaPlan wq sw negParams r)[ns.mPC r]? = some st := by rw [metaPlan_prefix_eq wq sw r hlt]; exact hst
    have hreach := exec_turn (l := l) (init := negInit) (s := s) (a := metaCta r) (pc := ns.mPC r) (st := st)
      inv.reach (inv.pcM r) (by simp [l, d3Launch, planOf, hstW]) (by simp [l, d3Launch, planOf, hstW])
      hownSeg (by rw [hact]; exact agent_within_self _) haccSeg hrunSeg (by rw [hact]; exact haccE)
      hfreeE hordE hfire
    refine ⟨_, ⟨hreach, ?_, inv.pBnd, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.pendAll, inv.hasData03, inv.uniqData03, ?_, inv.uniqMeta, ?_, ?_⟩⟩
    · intro r'; dsimp [ns']; by_cases hr' : r' = r
      · subst hr'; simp; omega
      · simp [hr', inv.mBnd r']
    · intro r'; dsimp [ns']; by_cases hr' : r' = r
      · subst hr'; simp
      · rw [Function.update_of_ne (by intro h; simp [metaCta] at h; exact hr' (Fin.ext h)), Function.update_of_ne hr']; exact inv.pcM r'
    · intro r'; dsimp only; rw [Function.update_of_ne (by simp [pushCta, metaCta])]; exact inv.pcP r'
    · intro r' d; rw [hIn]; exact inv.memInSplits r' d
    · rw [hI0]; exact inv.memInput0
    · intro hd; rw [hR2]; exact inv.memRelay2 hd
    · intro d s0 k; rw [hMS]; exact inv.memMetaSig d s0 k
    · intro rel sn; rw [hRS]; exact inv.memRelaySig rel sn
    · have htr : ({ mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (metaCta r) st.emit], pending := s.pending, pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } : Config Nat).trace =
          s.trace ++ [(st.emit.actor, st.emit.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [htr, counter_val_append, inv.cntPe, hpe_upd, hbmp]
      split_ifs <;> simp [peBar, gridBar, intraBar, SignalOp.apply] <;> omega
    · intro r'
      have htr : ({ mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (metaCta r) st.emit], pending := s.pending, pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } : Config Nat).trace =
          s.trace ++ [(st.emit.actor, st.emit.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [htr, counter_val_append, inv.cntGrid r', hgrid_upd r', hbmp]
      split_ifs <;> simp [peBar, gridBar, intraBar, SignalOp.apply] at *
      all_goals try omega
      all_goals (rename_i hEq; try exact absurd (Fin.ext (by omega : r.val = r'.val)) (Ne.symm ‹_›))
      all_goals (exfalso; fin_cases r <;> fin_cases r' <;> simp_all [gridBar, intraBar, nodeOf])
    · intro n
      have htr : ({ mem := mem1, history := s.history ++ [.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (metaCta r) st.emit], pending := s.pending, pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } : Config Nat).trace =
          s.trace ++ [(st.emit.actor, st.emit.event)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [htr, counter_val_append, inv.cntIntra n, hintra_upd n, hbmp]
      split_ifs <;> simp [peBar, gridBar, intraBar, SignalOp.apply] at *
      all_goals try omega
      all_goals (exfalso; fin_cases r <;> fin_cases n <;> simp_all [gridBar, intraBar, nodeOf])
    · intro s0 d0 k0 hlt' hdF
      dsimp [ns'] at hlt'
      by_cases hs : s0 = r
      · subst hs; simp only [Function.update_self] at hlt'
        exact inv.hasMeta s0 d0 k0 (by split_ifs at hlt' ⊢ <;> omega) hdF
      · simp only [Function.update_of_ne hs] at hlt'; exact inv.hasMeta s0 d0 k0 hlt' hdF
    · intro s0 d0 k0 hle
      dsimp [ns'] at hle
      by_cases hs : s0 = r
      · subst hs; simp only [Function.update_self] at hle
        exact inv.noMetaDelivBefore s0 d0 k0 (by omega)
      · simp only [Function.update_of_ne hs] at hle; exact inv.noMetaDelivBefore s0 d0 k0 hle
    · intro o ho s0 d0 k0 htr'
      have h0 := inv.noMetaPendBefore o ho s0 d0 k0 htr'
      dsimp [ns']; by_cases hs : s0 = r
      · subst hs; simp only [Function.update_self]; omega
      · simp only [Function.update_of_ne hs]; exact h0
  -- Helper for `metaCta r` initiating `splitPut r d0` or `offsetPut r d0` at `k = 4..11`
  have mkMetaPut : ∀ (d0 : Fin 4) (k0 : Fin 2),
      ns.mPC r = (if k0 = 0 then 4 + 2 * d0.val else 5 + 2 * d0.val) →
      ∃ s', NegInv wq sw w ns' s' := by
    intro d0 k0 hpcEq
    let tr : Transfer := if k0 = 0 then splitPut r d0 else offsetPut r d0
    let st : PlanStep := mkStep (metaCta r) (.initiate tr)
    have hst : (metaPlan false sw negParams r)[ns.mPC r]? = some st := by
      rw [hpcEq]; fin_cases d0 <;> fin_cases k0 <;> rfl
    have hstW : (metaPlan wq sw negParams r)[ns.mPC r]? = some st := by
      rw [metaPlan_prefix_eq wq sw r hlt]; exact hst
    have hlen : tr.src.length = tr.dst.length := by fin_cases k0 <;> simp [tr, splitPut, offsetPut]
    have hnbi : tr.nbi = true := by fin_cases k0 <;> rfl
    have hfire : Fire l { mem := s.mem, history := s.history ++ [Occurrence.segment (metaCta r) ∅ ∅], pending := s.pending }
        st.emit s.mem (⟨metaCta r, tr, (s.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩ :: s.pending) none := by
      simpa [st, mkStep, hnbi] using Fire.initiate (l := l) (s := { mem := s.mem, history := s.history ++ [Occurrence.segment (metaCta r) ∅ ∅], pending := s.pending }) (metaCta r) tr hlen
    have hreach := exec_turn (l := l) (init := negInit) (s := s) (a := metaCta r) (pc := ns.mPC r) (st := st)
      inv.reach (inv.pcM r) (by simp [l, d3Launch, planOf, hstW]) (by simp [l, d3Launch, planOf, hstW])
      rfl (agent_within_self _) (by simp [st, mkStep, idleSeg]) rfl
      (by intro _ _ _ h; simp [st, mkStep, Event.accesses, hnbi] at h)
      (by intro _ _ _ h; simp [st, mkStep, Event.accesses, hnbi] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [st, mkStep] at h)) hfire
    have htrEq : ({ mem := s.mem, history := s.history ++ [Occurrence.segment (metaCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (metaCta r) st.emit], pending := ⟨metaCta r, tr, (s.history ++ [Occurrence.segment (metaCta r) ∅ ∅]).length, none⟩ :: s.pending, pc := Function.update s.pc (metaCta r) (some (.ready (ns.mPC r + 1))) } : Config Nat).trace =
        s.trace ++ [(metaCta r, .initiate tr)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?, st, mkStep]
    have hdFalse : ns.metaDeliv r d0 k0 = false := inv.noMetaDelivBefore r d0 k0 (by omega)
    have hnoOld : ∀ o ∈ s.pending, o.transfer ≠ tr := by
      intro o ho hEq
      have := inv.noMetaPendBefore o ho r d0 k0 hEq
      omega
    have htrNe03 : tr ≠ dataPut negParams 0 3 := by
      fin_cases k0
      · exact splitPut_ne_data03 r d0
      · exact offsetPut_ne_data03 r d0
    refine ⟨_, ⟨hreach, ?_, inv.pBnd, ?_, ?_, inv.memInSplits, inv.memInput0, inv.memRelay2, inv.memMetaSig, inv.memRelaySig, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩⟩
    · intro r'; dsimp [ns']; by_cases hr' : r' = r
      · subst hr'; simp; omega
      · simp [hr', inv.mBnd r']
    · intro r'; dsimp [ns']; by_cases hr' : r' = r
      · subst hr'; simp
      · rw [Function.update_of_ne (by intro h; simp [metaCta] at h; exact hr' (Fin.ext h)), Function.update_of_ne hr']; exact inv.pcM r'
    · intro r'; dsimp only; rw [Function.update_of_ne (by simp [pushCta, metaCta])]; exact inv.pcP r'
    · rw [htrEq, counter_val_append, inv.cntPe, hpe_upd]; simp [Event.bump?]; split_ifs at hpcEq ⊢ <;> omega
    · intro r'; rw [htrEq, counter_val_append, inv.cntGrid r', hgrid_upd r']
      simp [Event.bump?]; split_ifs at hpcEq ⊢ <;> omega
    · intro n; rw [htrEq, counter_val_append, inv.cntIntra n, hintra_upd n]
      simp [Event.bump?]; split_ifs at hpcEq ⊢ <;> omega
    · intro o ho; simp only [List.mem_cons] at ho
      rcases ho with rfl | ho'
      · fin_cases k0
        · exact Or.inr (Or.inr (Or.inl ⟨r, d0, rfl, rfl, rfl, hdFalse⟩))
        · exact Or.inr (Or.inr (Or.inr ⟨r, d0, rfl, rfl, rfl, hdFalse⟩))
      · exact inv.pendAll o ho'
    · intro hi hd; obtain ⟨o, ho, h⟩ := inv.hasData03 hi hd; exact ⟨o, List.mem_cons_of_mem _ ho, h⟩
    · intro pre o post hp hEq o' ho'
      cases pre with
      | nil => simp at hp; rcases hp with ⟨rfl, _⟩; exact absurd hEq htrNe03
      | cons hd tl =>
        simp only [List.cons_append, List.cons.injEq] at hp
        rcases hp with ⟨rfl, htail⟩
        simp only [List.cons_append, List.mem_cons] at ho'
        rcases ho' with rfl | ho''
        · exact htrNe03
        · exact inv.uniqData03 tl o post htail hEq o' ho''
    · intro s0 d1 k1 hlt' hdF
      dsimp [ns'] at hlt'
      by_cases hsame : s0 = r ∧ d1 = d0 ∧ k1 = k0
      · rcases hsame with ⟨rfl, rfl, rfl⟩
        exact ⟨_, List.mem_cons_self .., rfl, rfl, rfl⟩
      · have hltOld : (if k1 = 0 then 4 + 2 * d1.val else 5 + 2 * d1.val) < ns.mPC s0 := by
          by_cases hs : s0 = r
          · subst hs; simp only [Function.update_self] at hlt'
            have hneStep : (if k1 = 0 then 4 + 2 * d1.val else 5 + 2 * d1.val) ≠
                (if k0 = 0 then 4 + 2 * d0.val else 5 + 2 * d0.val) := by
              intro hEq
              apply hsame
              have hk0 := k0.isLt; have hk1 := k1.isLt
              by_cases h1 : k1 = 0 <;> by_cases h0 : k0 = 0 <;> simp only [h1, h0, ↓reduceIte] at hEq
              · exact ⟨rfl, Fin.ext (by omega), h1.trans h0.symm⟩
              · omega
              · omega
              · have hk1' : k1.val = 1 := by have : k1.val ≠ 0 := fun hz => h1 (Fin.ext hz); omega
                have hk0' : k0.val = 1 := by have : k0.val ≠ 0 := fun hz => h0 (Fin.ext hz); omega
                exact ⟨rfl, Fin.ext (by omega), Fin.ext (by omega)⟩
            omega
          · simp only [Function.update_of_ne hs] at hlt'; exact hlt'
        obtain ⟨o, ho, h⟩ := inv.hasMeta s0 d1 k1 hltOld hdF
        exact ⟨o, List.mem_cons_of_mem _ ho, h⟩
    · intro pre o post s0 d1 k1 hp hEq o' ho'
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at hp
        rcases hp with ⟨rfl, rfl⟩
        simp only [List.nil_append] at ho'
        rw [← hEq]; exact hnoOld o' ho'
      | cons hd tl =>
        simp only [List.cons_append, List.cons.injEq] at hp
        rcases hp with ⟨rfl, htail⟩
        simp only [List.cons_append, List.mem_cons] at ho'
        rcases ho' with rfl | ho''
        · intro hEq2; exact hnoOld o (by rw [htail]; simp) (hEq.trans hEq2.symm)
        · exact inv.uniqMeta tl o post s0 d1 k1 htail hEq o' ho''
    · intro s0 d1 k1 hle
      dsimp [ns'] at hle
      by_cases hs : s0 = r
      · subst hs; simp only [Function.update_self] at hle
        exact inv.noMetaDelivBefore s0 d1 k1 (by omega)
      · simp only [Function.update_of_ne hs] at hle; exact inv.noMetaDelivBefore s0 d1 k1 hle
    · intro o ho s0 d1 k1 htr'
      simp only [List.mem_cons] at ho
      rcases ho with rfl | ho'
      · have hsame : s0 = r ∧ d1 = d0 ∧ k1 = k0 := by
          dsimp only at htr'
          fin_cases k0 <;> fin_cases k1 <;> simp only [tr, ↓reduceIte, show (1 : Fin 2) ≠ 0 by decide] at htr'
          · obtain ⟨rfl, rfl⟩ := splitPut_inj htr'.symm; exact ⟨rfl, rfl, rfl⟩
          · exact absurd htr' (splitPut_ne_offsetPut _ _ _ _)
          · exact absurd htr'.symm (splitPut_ne_offsetPut _ _ _ _)
          · obtain ⟨rfl, rfl⟩ := offsetPut_inj htr'.symm; exact ⟨rfl, rfl, rfl⟩
        rcases hsame with ⟨rfl, rfl, rfl⟩
        dsimp [ns']; rw [Function.update_self]; omega
      · have h0 := inv.noMetaPendBefore o ho' s0 d1 k1 htr'
        dsimp [ns']; by_cases hs : s0 = r
        · subst hs; simp only [Function.update_self]; omega
        · simp only [Function.update_of_ne hs]; exact h0
  -- Dispatch the 25 values of `ns.mPC r`!
  change ∃ s', NegInv wq sw w ns' s'
  interval_cases hpc : ns.mPC r
  · -- 0: bump peBar
    refine mkNoMemNoPend _ s.mem none (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, Bump.accesses, peBar] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, Bump.accesses, peBar] at h)
      ?_ ?_ (by simp [mkStep, Event.bump?]) (Or.inl (by omega))
    · rintro (⟨old, ho, _, _, _, _, _, hnbi, _⟩ | ⟨_, old, ho, hown, _⟩)
      · have := negInv_no_pending_blocking inv old ho; rw [this] at hnbi; cases hnbi
      · exact negInv_no_meta_pending_of_metaCta inv r hpc old ho hown
    · simpa [mkStep, bumpMem, peBar] using
        Fire.bump (l := l) (s := { mem := s.mem, history := s.history ++ [Occurrence.segment (metaCta r) ∅ ∅], pending := s.pending })
          (metaCta r) ⟨peBar, .add, 1, .shmem .release⟩ ns.peBarCnt
          (fun _ => count?_after_seg_eq (by simp [peBar]) inv.cntPe)
  · -- 1: wait peBar >= 4
    refine mkNoMemNoPend _ s.mem none (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, peBar] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, peBar] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inl (by omega))
    exact Fire.wait (metaCta r) peBar .ge 4 (.shmem .acquire) ns.peBarCnt
      (count?_after_seg_eq (by simp [peBar]) inv.cntPe) (hguard.1 rfl)
  · -- 2: buildMetaSeg + bump gridBar
    refine mkNoMemNoPend _ (buildMetaState r s.mem) none (by rfl) rfl rfl ?_ rfl
      (fun r' d => buildMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [inSplitsCell, perNodeOffCell, inOffCell] at h))
      (buildMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [inputCell, perNodeOffCell, inOffCell] at h))
      (buildMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [relayCell, perNodeOffCell, inOffCell] at h))
      (fun d s0 k => buildMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [metaSigCell, perNodeOffCell, inOffCell] at h))
      (fun rel sn => buildMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [relaySigCell, perNodeOffCell, inOffCell] at h))
      (by intro _ _ _ h; simp [Event.accesses, Bump.accesses, gridBar] at h)
      (by intro _ _ _ h; simp [Event.accesses, Bump.accesses, gridBar] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [gridBar] at h))
      ?_ (by simp [Event.bump?]) (Or.inl (by omega))
    · intro q hq; simp only [Set.mem_union, buildMetaSeg, buildMetaReads, buildMetaWrites] at hq
      rcases hq with ⟨d, rfl⟩ | ⟨d, rfl | rfl⟩
      all_goals exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell]) (by simp [inSplitsCell, perNodeOffCell, inOffCell])⟩
    · simpa [bumpMem, gridBar] using
        Fire.bump (l := l) (s := { mem := buildMetaState r s.mem, history := s.history ++ [Occurrence.segment (metaCta r) (buildMetaReads r) (buildMetaWrites r)], pending := s.pending })
          (metaCta r) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ (ns.gridBarCnt r)
          (fun _ => count?_after_seg_eq (by simp [gridBar]) (inv.cntGrid r))
  · -- 3: wait gridBar >= 2
    refine mkNoMemNoPend _ s.mem none (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, gridBar] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, gridBar] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inl (by omega))
    exact Fire.wait (metaCta r) (gridBar r) .ge 2 (.atomic .gpu .acquire) (ns.gridBarCnt r)
      (count?_after_seg_eq (by simp [gridBar]) (inv.cntGrid r)) (hguard.2.1 rfl)
  · exact mkMetaPut 0 0 (by simp [hpc])
  · exact mkMetaPut 0 1 (by simp [hpc])
  · exact mkMetaPut 1 0 (by simp [hpc])
  · exact mkMetaPut 1 1 (by simp [hpc])
  · exact mkMetaPut 2 0 (by simp [hpc])
  · exact mkMetaPut 2 1 (by simp [hpc])
  · exact mkMetaPut 3 0 (by simp [hpc])
  · exact mkMetaPut 3 1 (by simp [hpc])
  -- 12..19: wait metaSigCell r s0 k0 >= 1
  · refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigCell]) (by simp [metaSigCell]) (by simp [metaSigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (.word (metaSigCell r 0 0)) .ge 1 (waitMode sw) 1
      (by simp [Machine.count?, inv.memMetaSig, hguard.2.2.1 0 (by simp [hpc])]) (Nat.le_refl 1)
  · refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigCell]) (by simp [metaSigCell]) (by simp [metaSigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (.word (metaSigCell r 0 1)) .ge 1 (waitMode sw) 1
      (by simp [Machine.count?, inv.memMetaSig, hguard.2.2.2.1 0 (by simp [hpc])]) (Nat.le_refl 1)
  · refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigCell]) (by simp [metaSigCell]) (by simp [metaSigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (.word (metaSigCell r 1 0)) .ge 1 (waitMode sw) 1
      (by simp [Machine.count?, inv.memMetaSig, hguard.2.2.1 1 (by simp [hpc])]) (Nat.le_refl 1)
  · refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigCell]) (by simp [metaSigCell]) (by simp [metaSigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (.word (metaSigCell r 1 1)) .ge 1 (waitMode sw) 1
      (by simp [Machine.count?, inv.memMetaSig, hguard.2.2.2.1 1 (by simp [hpc])]) (Nat.le_refl 1)
  · refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigCell]) (by simp [metaSigCell]) (by simp [metaSigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (.word (metaSigCell r 2 0)) .ge 1 (waitMode sw) 1
      (by simp [Machine.count?, inv.memMetaSig, hguard.2.2.1 2 (by simp [hpc])]) (Nat.le_refl 1)
  · refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigCell]) (by simp [metaSigCell]) (by simp [metaSigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (.word (metaSigCell r 2 1)) .ge 1 (waitMode sw) 1
      (by simp [Machine.count?, inv.memMetaSig, hguard.2.2.2.1 2 (by simp [hpc])]) (Nat.le_refl 1)
  · refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigCell]) (by simp [metaSigCell]) (by simp [metaSigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (.word (metaSigCell r 3 0)) .ge 1 (waitMode sw) 1
      (by simp [Machine.count?, inv.memMetaSig, hguard.2.2.1 3 (by simp [hpc])]) (Nat.le_refl 1)
  · refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [metaSigCell]) (by simp [metaSigCell]) (by simp [metaSigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (.word (metaSigCell r 3 1)) .ge 1 (waitMode sw) 1
      (by simp [Machine.count?, inv.memMetaSig, hguard.2.2.2.1 3 (by simp [hpc])]) (Nat.le_refl 1)
  · -- 20: computeOutMetaSeg + bump intraBar
    refine mkNoMemNoPend _ (computeOutMetaState r s.mem) none (by rfl) rfl rfl ?_ rfl
      (fun r' d => computeOutMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [inSplitsCell, outSplitsCell, outOffCell] at h))
      (computeOutMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [inputCell, outSplitsCell, outOffCell] at h))
      (computeOutMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [relayCell, outSplitsCell, outOffCell] at h))
      (fun d s0 k => computeOutMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [metaSigCell, outSplitsCell, outOffCell] at h))
      (fun rel sn => computeOutMetaState_frame r s.mem (by rintro ⟨_, h | h⟩ <;> simp [relaySigCell, outSplitsCell, outOffCell] at h))
      (by intro _ _ _ h; simp [Event.accesses, Bump.accesses, intraBar] at h)
      (by intro _ _ _ h; simp [Event.accesses, Bump.accesses, intraBar] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [intraBar] at h))
      ?_ (by simp [Event.bump?]) (Or.inr (by omega))
    · intro q hq; simp only [Set.mem_union, computeOutMetaSeg, computeOutMetaReads, computeOutMetaWrites] at hq
      rcases hq with ⟨s0, rfl | rfl⟩ | ⟨s0, rfl | rfl⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, by simpa using negInv_not_inFlight_recv inv r s0 0 (hguard.2.2.2.2.1 rfl s0).1⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, by simpa using negInv_not_inFlight_recv inv r s0 1 (hguard.2.2.2.2.1 rfl s0).2⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
    · simpa [bumpMem, intraBar] using
        Fire.bump (l := l) (s := { mem := computeOutMetaState r s.mem, history := s.history ++ [Occurrence.segment (metaCta r) (computeOutMetaReads r) (computeOutMetaWrites r)], pending := s.pending })
          (metaCta r) ⟨intraBar (nodeOf r), .add, 1, .atomic .sys .release⟩ (ns.intraBarCnt (nodeOf r))
          (fun _ => count?_after_seg_eq (by simp [intraBar]) (inv.cntIntra (nodeOf r)))
  · -- 21: wait intraBar >= 2
    refine mkNoMemNoPend _ s.mem none (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, intraBar] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, intraBar] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (intraBar (nodeOf r)) .ge 2 (.atomic .sys .acquire) (ns.intraBarCnt (nodeOf r))
      (count?_after_seg_eq (by simp [intraBar]) (inv.cntIntra (nodeOf r))) (hguard.2.2.2.2.2.1 rfl)
  · -- 22: bump gridBar
    refine mkNoMemNoPend _ s.mem none (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep, gridBar] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    simpa [mkStep, bumpMem, gridBar] using
      Fire.bump (l := l) (s := { mem := s.mem, history := s.history ++ [Occurrence.segment (metaCta r) ∅ ∅], pending := s.pending })
        (metaCta r) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ (ns.gridBarCnt r)
        (fun _ => count?_after_seg_eq (by simp [gridBar]) (inv.cntGrid r))
  · -- 23: wait gridBar >= 4
    refine mkNoMemNoPend _ s.mem none (by rfl) rfl rfl (by simp [mkStep, idleSeg]) rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, gridBar] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, gridBar] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [mkStep] at h))
      ?_ (by simp [mkStep, Event.bump?]) (Or.inr (by omega))
    exact Fire.wait (metaCta r) (gridBar r) .ge 4 (.atomic .gpu .acquire) (ns.gridBarCnt r)
      (count?_after_seg_eq (by simp [gridBar]) (inv.cntGrid r)) (hguard.2.2.2.2.2.2.1 rfl)
  · -- 24: readMetaForPullSeg + wait relaySigCell (rankOf (nodeOf r) 0) 0 >= 1
    refine mkNoMemNoPend _ s.mem (some (.of .nat 1)) (by rfl) rfl rfl ?_ rfl
      (fun _ _ => rfl) rfl rfl (fun _ _ _ => rfl) (fun _ _ => rfl)
      (by intro _ _ _ h; simp [Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [l, d3Launch, relaySigCell, isSymm])⟩)
      (by intro _ _ _ h; simp [Event.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [relaySigCell]) (by simp [relaySigCell]) (by simp [relaySigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by cases h))
      ?_ (by simp [Event.bump?]) (Or.inr (by omega))
    · intro q hq; simp [readMetaForPullSeg, readOnlySeg] at hq
      rcases hq with rfl | rfl | rfl
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [outSplitsCell]) (by simp [outSplitsCell]) (by simp [outSplitsCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [outOffCell]) (by simp [outOffCell]) (by simp [outOffCell])⟩
      · exact ⟨⟨trivial, Or.inl rfl⟩, by simpa using negInv_not_inFlight_recv inv r (rankOf 0 0) 1 (hguard.2.2.2.2.2.2.2 rfl).1⟩
    · exact Fire.wait (metaCta r) (.word (relaySigCell (rankOf (nodeOf r) 0) 0)) .ge 1 (waitMode sw) 1
        (by simp [Machine.count?, inv.memRelaySig, (hguard.2.2.2.2.2.2.2 rfl).2]) (Nat.le_refl 1)

/-- Advance `pushCta r` by one turn (`pc = 0` for any `wq`, or `pc < 11` when `wq = false`). -/
private theorem advPush0 {wq sw w ns s} (inv : NegInv wq sw w ns s) (r : Fin 4)
    (hpc : ns.pPC r = 0) :
    ∃ s', NegInv wq sw w { ns with pPC := Function.update ns.pPC r 1 } s' := by
  let l := d3Launch wq sw negParams w
  let ns' : NegState := { ns with pPC := Function.update ns.pPC r 1 }
  let st : PlanStep := mkStep (pushCta r) (.bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
  have hst : (pushPlan wq sw negParams r)[0]? = some st := by cases wq <;> rfl
  have hfirePush0 : Fire l
      { mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending }
      st.emit s.mem s.pending none := by
    simpa [st, mkStep, bumpMem, gridBar] using
      Fire.bump (l := l) (s := { mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending })
        (pushCta r) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ (ns.gridBarCnt r)
        (fun _ => count?_after_seg_eq (by simp [gridBar]) (inv.cntGrid r))
  have hreach := exec_turn (l := l) (init := negInit) (s := s) (a := pushCta r) (pc := 0) (st := st)
    inv.reach (by simpa [hpc] using inv.pcP r) (by simp [l, d3Launch, planOf, hst]) (by simp [l, d3Launch, planOf, hst])
    rfl (agent_within_self _) (by simp [st, mkStep, idleSeg]) rfl
    (by intro _ _ _ h; simp [st, mkStep, Event.accesses, Bump.accesses, gridBar] at h)
    (by intro _ _ _ h; simp [st, mkStep, Event.accesses, Bump.accesses, gridBar] at h)
    (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [st, mkStep, gridBar] at h)) hfirePush0
  have htr : ({ mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (pushCta r) st.emit], pending := s.pending, pc := Function.update s.pc (pushCta r) (some (.ready (0 + 1))) } : Config Nat).trace =
      s.trace ++ [(pushCta r, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?, st, mkStep]
  refine ⟨_, ⟨hreach, inv.mBnd, ?_, ?_, ?_, inv.memInSplits, inv.memInput0, inv.memRelay2, inv.memMetaSig, inv.memRelaySig, ?_, ?_, ?_, inv.pendAll, inv.hasData03, inv.uniqData03, inv.hasMeta, inv.uniqMeta, inv.noMetaDelivBefore, inv.noMetaPendBefore⟩⟩
  · intro r'; dsimp [ns']; by_cases hr' : r' = r
    · subst hr'; simp; cases wq <;> decide
    · simp [hr', inv.pBnd r']
  · intro r'; dsimp only; rw [Function.update_of_ne (by simp [metaCta, pushCta])]; exact inv.pcM r'
  · intro r'; dsimp [ns']; by_cases hr' : r' = r
    · subst hr'; simp
    · rw [Function.update_of_ne (by intro h; simp [pushCta] at h; exact hr' (Fin.ext h)), Function.update_of_ne hr']; exact inv.pcP r'
  · rw [htr, counter_val_append, inv.cntPe]; simp [Event.bump?, peBar, gridBar]; rfl
  · intro r'; rw [htr, counter_val_append, inv.cntGrid r']
    unfold NegState.gridBarCnt; dsimp [ns']
    by_cases hr' : r' = r
    · subst hr'; simp [Event.bump?, SignalOp.apply, Function.update_self, hpc]
    · have hne : gridBar r ≠ gridBar r' := by intro h; simp [gridBar] at h; exact hr' (Fin.ext (by omega))
      simp [Event.bump?, hne, Function.update_of_ne hr']
  · intro n; rw [htr, counter_val_append, inv.cntIntra n]
    have hne : gridBar r ≠ intraBar n := by fin_cases r <;> fin_cases n <;> decide
    simp [Event.bump?, hne]; rfl

/-- Advance `pushCta r` by one turn (`pc → pc + 1`, for `wq = false`, `1 ≤ pc < 11`). -/
private theorem advPushNoQuiet {sw w ns s} (inv : NegInv false sw w ns s) (r : Fin 4)
    (hge : 1 ≤ ns.pPC r) (hlt : ns.pPC r < 11)
    (hguard : (ns.pPC r = 1 → 2 ≤ ns.gridBarCnt r) ∧
      (ns.pPC r = 7 → r = 0 → ns.data03Init = false ∧ ns.data03Deliv = false) ∧
      (ns.pPC r = 5 → ns.relaySig (relayOf r 0) (nodeOf r) = false) ∧
      (ns.pPC r = 9 → ns.relaySig (relayOf r 1) (nodeOf r) = false)) :
    ∃ s', NegInv false sw w
      { ns with
        pPC := Function.update ns.pPC r (ns.pPC r + 1)
        relaySig := if ns.pPC r = 5 then Function.update ns.relaySig (relayOf r 0) (Function.update (ns.relaySig (relayOf r 0)) (nodeOf r) true)
                    else if ns.pPC r = 9 then Function.update ns.relaySig (relayOf r 1) (Function.update (ns.relaySig (relayOf r 1)) (nodeOf r) true)
                    else ns.relaySig
        data03Init := ns.data03Init || decide (r = 0 ∧ ns.pPC r = 7) } s' := by
  let l := d3Launch false sw negParams w
  let ns' : NegState :=
    { ns with
      pPC := Function.update ns.pPC r (ns.pPC r + 1)
      relaySig := if ns.pPC r = 5 then Function.update ns.relaySig (relayOf r 0) (Function.update (ns.relaySig (relayOf r 0)) (nodeOf r) true)
                  else if ns.pPC r = 9 then Function.update ns.relaySig (relayOf r 1) (Function.update (ns.relaySig (relayOf r 1)) (nodeOf r) true)
                  else ns.relaySig
      data03Init := ns.data03Init || decide (r = 0 ∧ ns.pPC r = 7) }
  -- Helper for non-memory/non-pending steps of `pushCta r` (1, 4, 8, 10)
  have mkSimple : ∀ (st : PlanStep),
      (pushPlan false sw negParams r)[ns.pPC r]? = some st →
      st.seg = idleSeg (pushCta r) → st.emit.actor = pushCta r →
      st.emit.event.AccessibleBy l.symm (pushCta r) →
      (∀ k q m, (k, q, m) ∈ st.emit.event.accesses → ¬ InFlight s.trace q) →
      Fire l { mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) ∅ ∅], pending := s.pending } st.emit s.mem s.pending none →
      ns.pPC r ≠ 5 → ns.pPC r ≠ 7 → ns.pPC r ≠ 9 →
      (st.emit.event.bump? = if ns.pPC r = 10 then some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ else none) →
      ∃ s', NegInv false sw w ns' s' := by
    intro st hst hsegEq hact haccE hfreeE hfire hne5 hne7 hne9 hbmp
    have hreach := exec_turn (l := l) (init := negInit) (s := s) (a := pushCta r) (pc := ns.pPC r) (st := st)
      inv.reach (inv.pcP r) (by simp [l, d3Launch, planOf, hst]) (by simp [l, d3Launch, planOf, hst])
      (by rw [hsegEq]; rfl) (by rw [hact]; exact agent_within_self _)
      (by rw [hsegEq]; simp [idleSeg]) (by rw [hsegEq]; rfl)
      (by rw [hact]; exact haccE) hfreeE
      (no_pending_fence_of_non_arrival inv (fun n o h => by
        have := congrArg Event.bump? h; rw [hbmp] at this; split_ifs at this <;> simp [Event.bump?, gridBar] at this))
      (by rw [hsegEq]; exact hfire)
    have htr : ({ mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (pushCta r) st.emit], pending := s.pending, pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) } : Config Nat).trace =
        s.trace ++ [(st.emit.actor, st.emit.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    dsimp only [ns']
    simp only [hne5, hne7, hne9, and_false, decide_false, Bool.or_false, ↓reduceIte]
    refine ⟨_, ⟨hreach, inv.mBnd, ?_, ?_, ?_, inv.memInSplits, inv.memInput0, inv.memRelay2, inv.memMetaSig, inv.memRelaySig, ?_, ?_, ?_, inv.pendAll, inv.hasData03, inv.uniqData03, inv.hasMeta, inv.uniqMeta, inv.noMetaDelivBefore, inv.noMetaPendBefore⟩⟩
    · intro r'; by_cases hr' : r' = r
      · subst hr'; simp; omega
      · simp [hr']; exact inv.pBnd r'
    · intro r'; dsimp only; rw [Function.update_of_ne (by simp [metaCta, pushCta])]; exact inv.pcM r'
    · intro r'; by_cases hr' : r' = r
      · subst hr'; simp
      · dsimp only; rw [Function.update_of_ne (by intro h; simp [pushCta] at h; exact hr' (Fin.ext h)), Function.update_of_ne hr']; exact inv.pcP r'
    · rw [htr, counter_val_append, inv.cntPe, hbmp]; split_ifs <;> simp [peBar, gridBar] <;> rfl
    · intro r'; rw [htr, counter_val_append, inv.cntGrid r', hbmp]
      unfold NegState.gridBarCnt
      by_cases hr' : r' = r
      · subst hr'; simp only [Function.update_self]
        split_ifs <;> first | omega | (simp only [SignalOp.apply, ↓reduceIte]; try omega)
      · have hne : gridBar r ≠ gridBar r' := by intro h; simp [gridBar] at h; exact hr' (Fin.ext (by omega))
        simp [Function.update_of_ne hr']; split_ifs <;> simp [hne]
    · intro n; rw [htr, counter_val_append, inv.cntIntra n, hbmp]
      have hne : gridBar r ≠ intraBar n := by fin_cases r <;> fin_cases n <;> decide
      split_ifs <;> simp [hne] <;> rfl
  -- Helper for `dataPut negParams r d0` at steps 2, 3, 6, 7
  have mkDataPut : ∀ (d0 : Fin 4),
      ns.pPC r = (if d0 = 0 then 2 else if d0 = 1 then 3 else if d0 = 2 then 6 else 7) →
      ∃ s', NegInv false sw w ns' s' := by
    intro d0 hpcEq
    let tr := dataPut negParams r d0
    let st : PlanStep := ⟨readMetaForPushSeg r d0, ⟨pushCta r, .initiate tr, .noValue⟩⟩
    have hst : (pushPlan false sw negParams r)[ns.pPC r]? = some st := by
      rw [hpcEq]; fin_cases d0 <;> rfl
    have hlen : tr.src.length = tr.dst.length := by simp [tr, dataPut]
    have hfire : Fire l { mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending }
        st.emit s.mem (⟨pushCta r, tr, (s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)]).length, none⟩ :: s.pending) none := by
      simpa [st, tr, dataPut] using Fire.initiate (l := l) (s := { mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)], pending := s.pending }) (pushCta r) tr hlen
    have hreach := exec_turn (l := l) (init := negInit) (s := s) (a := pushCta r) (pc := ns.pPC r) (st := st)
      inv.reach (inv.pcP r) (by simp [l, d3Launch, planOf, hst]) (by simp [l, d3Launch, planOf, hst])
      rfl (agent_within_self _)
      (by intro q hq; simp [st, readMetaForPushSeg, readOnlySeg] at hq
          rcases hq with rfl | rfl | rfl
          all_goals exact ⟨⟨trivial, Or.inl rfl⟩, negInv_not_inFlight_of_region inv (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell]) (by simp [inSplitsCell, inOffCell, perNodeOffCell])⟩)
      rfl
      (by intro _ _ _ h; simp [st, tr, Event.accesses, dataPut] at h)
      (by intro _ _ _ h; simp [st, tr, Event.accesses, dataPut] at h)
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [st] at h)) hfire
    have hne5 : ns.pPC r ≠ 5 := by split_ifs at hpcEq <;> omega
    have hne9 : ns.pPC r ≠ 9 := by split_ifs at hpcEq <;> omega
    have htr : ({ mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (pushCta r) st.emit], pending := ⟨pushCta r, tr, (s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)]).length, none⟩ :: s.pending, pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) } : Config Nat).trace =
        s.trace ++ [(pushCta r, .initiate tr)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?, st]
    have htrNeMeta : ∀ (s1 d1 : Fin 4) (k1 : Fin 2), tr ≠ (if k1 = 0 then splitPut s1 d1 else offsetPut s1 d1) := by
      intro s1 d1 k1 hEq
      have hdst := congrArg Transfer.dst hEq
      by_cases h03 : r = 0 ∧ d0 = 3
      · rcases h03 with ⟨rfl, rfl⟩
        rw [show tr = dataPut negParams 0 3 from rfl, negParams_dataPut_0_3] at hdst
        fin_cases k1 <;> simp [splitPut, offsetPut, relayCell, recvSplitsCell, recvOffsetsCell] at hdst
      · have hempty := (negParams_dataPut_empty h03).2
        rw [hempty] at hdst; fin_cases k1 <;> simp [splitPut, offsetPut] at hdst
    dsimp only [ns']
    simp only [hne5, hne9, ↓reduceIte]
    refine ⟨_, ⟨hreach, inv.mBnd, ?_, ?_, ?_, inv.memInSplits, inv.memInput0, inv.memRelay2, inv.memMetaSig, inv.memRelaySig, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.noMetaDelivBefore, ?_⟩⟩
    · intro r'; by_cases hr' : r' = r
      · subst hr'; simp; omega
      · simp [hr']; exact inv.pBnd r'
    · intro r'; dsimp only; rw [Function.update_of_ne (by simp [metaCta, pushCta])]; exact inv.pcM r'
    · intro r'; by_cases hr' : r' = r
      · subst hr'; simp
      · dsimp only; rw [Function.update_of_ne (by intro h; simp [pushCta] at h; exact hr' (Fin.ext h)), Function.update_of_ne hr']; exact inv.pcP r'
    · rw [htr, counter_val_append, inv.cntPe]; simp [Event.bump?]; rfl
    · intro r'; rw [htr, counter_val_append, inv.cntGrid r']
      unfold NegState.gridBarCnt
      by_cases hr' : r' = r
      · subst hr'
        have hrange : ns.pPC r' = 2 ∨ ns.pPC r' = 3 ∨ ns.pPC r' = 6 ∨ ns.pPC r' = 7 := by
          fin_cases d0 <;> simp at hpcEq <;> omega
        simp only [Event.bump?, Function.update_self]
        rcases hrange with h | h | h | h <;> simp [h]
      · simp [Event.bump?, Function.update_of_ne hr']
    · intro n; rw [htr, counter_val_append, inv.cntIntra n]; simp [Event.bump?]; rfl
    · intro o ho; simp only [List.mem_cons] at ho
      rcases ho with rfl | ho'
      · by_cases h03 : r = 0 ∧ d0 = 3
        · rcases h03 with ⟨rfl, rfl⟩
          have h7 : ns.pPC 0 = 7 := by simpa using hpcEq
          have ⟨_, hdF⟩ := hguard.2.1 h7 rfl
          exact Or.inl ⟨rfl, rfl, rfl, by simp [h7], hdF⟩
        · exact Or.inr (Or.inl ⟨⟨r, rfl⟩, (negParams_dataPut_empty h03).2, rfl⟩)
      · rcases inv.pendAll o ho' with ⟨h1, h2, h3, h4, h5⟩ | h | h | h
        · exact Or.inl ⟨h1, h2, h3, by simp [h4], h5⟩
        · exact Or.inr (Or.inl h)
        · exact Or.inr (Or.inr (Or.inl h))
        · exact Or.inr (Or.inr (Or.inr h))
    · intro hi hd
      by_cases h03 : r = 0 ∧ ns.pPC r = 7
      · rcases h03 with ⟨rfl, h7⟩
        have hd3 : d0 = 3 := by fin_cases d0 <;> simp at hpcEq <;> first | rfl | omega
        subst hd3
        exact ⟨_, List.mem_cons_self .., rfl, rfl, rfl⟩
      · simp [h03] at hi
        obtain ⟨o, ho, h⟩ := inv.hasData03 hi hd
        exact ⟨o, List.mem_cons_of_mem _ ho, h⟩
    · intro pre o post hp hEq o' ho'
      by_cases h03 : r = 0 ∧ d0 = 3
      · rcases h03 with ⟨rfl, rfl⟩
        have h7 : ns.pPC 0 = 7 := by simpa using hpcEq
        have ⟨hiF, _⟩ := hguard.2.1 h7 rfl
        have hnoOld : ∀ x ∈ s.pending, x.transfer ≠ dataPut negParams 0 3 := fun x hx hEq' => by
          rcases inv.pendAll x hx with ⟨_, _, _, hiT, _⟩ | ⟨_, hdst, _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
          · rw [hiF] at hiT; cases hiT
          · rw [hEq', negParams_dataPut_0_3] at hdst; simp at hdst
          · exact splitPut_ne_data03 s1 d1 (htr'.symm.trans hEq')
          · exact offsetPut_ne_data03 s1 d1 (htr'.symm.trans hEq')
        cases pre with
        | nil => simp at hp; rcases hp with ⟨_, rfl⟩; exact hnoOld o' ho'
        | cons hd tl =>
          simp only [List.cons_append, List.cons.injEq] at hp
          rcases hp with ⟨_, htail⟩
          exact absurd hEq (hnoOld o (by rw [htail]; simp))
      · have htrNe03 : tr ≠ dataPut negParams 0 3 := fun hEq' => by
          have := congrArg Transfer.dst hEq'
          rw [(negParams_dataPut_empty h03).2, negParams_dataPut_0_3] at this; simp at this
        cases pre with
        | nil => simp at hp; rcases hp with ⟨rfl, _⟩; exact absurd hEq htrNe03
        | cons hd tl =>
          simp only [List.cons_append, List.cons.injEq] at hp
          rcases hp with ⟨rfl, htail⟩
          simp only [List.cons_append, List.mem_cons] at ho'
          rcases ho' with rfl | ho''
          · exact htrNe03
          · exact inv.uniqData03 tl o post htail hEq o' ho''
    · intro s0 d1 k1 hlt' hdF
      obtain ⟨o, ho, h⟩ := inv.hasMeta s0 d1 k1 hlt' hdF
      exact ⟨o, List.mem_cons_of_mem _ ho, h⟩
    · intro pre o post s0 d1 k1 hp hEq o' ho'
      cases pre with
      | nil => simp at hp; rcases hp with ⟨rfl, _⟩; exact absurd hEq (htrNeMeta s0 d1 k1)
      | cons hd tl =>
        simp only [List.cons_append, List.cons.injEq] at hp
        rcases hp with ⟨rfl, htail⟩
        simp only [List.cons_append, List.mem_cons] at ho'
        rcases ho' with rfl | ho''
        · exact htrNeMeta s0 d1 k1
        · exact inv.uniqMeta tl o post s0 d1 k1 htail hEq o' ho''
    · intro o ho s0 d1 k1 htr'
      simp only [List.mem_cons] at ho
      rcases ho with rfl | ho'
      · exact absurd htr' (htrNeMeta s0 d1 k1)
      · exact inv.noMetaPendBefore o ho' s0 d1 k1 htr'
  -- Helper for `bump relaySigCell` at steps 5 and 9
  have mkRelaySig : ∀ (tn : Fin 2), ns.pPC r = (if tn = 0 then 5 else 9) →
      ∃ s', NegInv false sw w ns' s' := by
    intro tn hpcEq
    let b : Bump := ⟨.word (relaySigCell (relayOf r tn) (nodeOf r)), .add, 1, .shmem .release⟩
    let st : PlanStep := mkStep (pushCta r) (.bump b)
    have hst : (pushPlan false sw negParams r)[ns.pPC r]? = some st := by
      rw [hpcEq]; fin_cases tn <;> rfl
    let old : Nat := if ns.relaySig (relayOf r tn) (nodeOf r) then 1 else 0
    have hread : ({ mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) ∅ ∅], pending := s.pending } : Machine).count? l.initialCount b.counter = some old := by
      simp [Machine.count?, b, inv.memRelaySig, old]
    have hfire : Fire l { mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) ∅ ∅], pending := s.pending }
        st.emit (w.put s.mem (relaySigCell (relayOf r tn) (nodeOf r)) (.of .nat (old + 1))) s.pending (some (.of .nat old)) := by
      simpa [st, mkStep, b, bumpMem, SignalOp.apply, l, d3Launch] using
        Fire.bump (l := l) (s := { mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) ∅ ∅], pending := s.pending }) (pushCta r) b old (fun _ => hread)
    have hreach := exec_turn (l := l) (init := negInit) (s := s) (a := pushCta r) (pc := ns.pPC r) (st := st)
      inv.reach (inv.pcP r) (by simp [l, d3Launch, planOf, hst]) (by simp [l, d3Launch, planOf, hst])
      rfl (agent_within_self _) (by simp [st, mkStep, idleSeg]) rfl
      (by intro _ _ _ h; simp [st, mkStep, b, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [l, d3Launch, relaySigCell, isSymm])⟩)
      (by intro _ _ _ h; simp [st, mkStep, b, Event.accesses, Bump.accesses] at h; rcases h with ⟨_, rfl, _⟩; exact negInv_not_inFlight_of_region inv (by simp [relaySigCell]) (by simp [relaySigCell]) (by simp [relaySigCell]))
      (no_pending_fence_of_non_arrival inv (fun _ _ h => by simp [st, mkStep, b] at h)) hfire
    have hfresh : ns.relaySig (relayOf r tn) (nodeOf r) = false := by
      fin_cases tn
      · exact hguard.2.2.1 (by simpa using hpcEq)
      · exact hguard.2.2.2 (by simpa using hpcEq)
    have hold0 : old = 0 := by simp [old, hfresh]
    have hne7 : ns.pPC r ≠ 7 := by fin_cases tn <;> simp_all
    have htr :
        ({ mem := w.put s.mem (relaySigCell (relayOf r tn) (nodeOf r)) (.of .nat (old + 1))
           history := s.history ++ [Occurrence.segment (pushCta r) (st.seg.reads s.mem) (st.seg.writes s.mem)] ++ [.issued (pushCta r) st.emit]
           pending := s.pending
           pc := Function.update s.pc (pushCta r) (some (.ready (ns.pPC r + 1))) } : Config Nat).trace =
        s.trace ++ [(pushCta r, .bump b)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?, st, mkStep]
    have hRSupd : (if ns.pPC r = 5 then Function.update ns.relaySig (relayOf r 0) (Function.update (ns.relaySig (relayOf r 0)) (nodeOf r) true)
        else if ns.pPC r = 9 then Function.update ns.relaySig (relayOf r 1) (Function.update (ns.relaySig (relayOf r 1)) (nodeOf r) true)
        else ns.relaySig) =
        Function.update ns.relaySig (relayOf r tn) (Function.update (ns.relaySig (relayOf r tn)) (nodeOf r) true) := by
      fin_cases tn <;> simp [hpcEq]
    dsimp only [ns']
    simp only [hne7, and_false, decide_false, Bool.or_false]
    rw [hRSupd]
    refine ⟨_, ⟨hreach, inv.mBnd, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, inv.pendAll, inv.hasData03, inv.uniqData03, inv.hasMeta, inv.uniqMeta, inv.noMetaDelivBefore, inv.noMetaPendBefore⟩⟩
    · intro r'; by_cases hr' : r' = r
      · subst hr'; simp; omega
      · simp [hr']; exact inv.pBnd r'
    · intro r'; dsimp only; rw [Function.update_of_ne (by simp [metaCta, pushCta])]; exact inv.pcM r'
    · intro r'; by_cases hr' : r' = r
      · subst hr'; simp
      · dsimp only; rw [Function.update_of_ne (by intro h; simp [pushCta] at h; exact hr' (Fin.ext h)), Function.update_of_ne hr']; exact inv.pcP r'
    · intro r' d; rw [w.read_other _ _ _ _ (by simp [inSplitsCell, relaySigCell] : inSplitsCell r' d ≠ relaySigCell (relayOf r tn) (nodeOf r))]; exact inv.memInSplits r' d
    · rw [w.read_other _ _ _ _ (by simp [inputCell, relaySigCell] : inputCell 0 0 ≠ relaySigCell (relayOf r tn) (nodeOf r))]; exact inv.memInput0
    · intro hd; rw [w.read_other _ _ _ _ (by simp [relayCell, relaySigCell] : relayCell 2 0 ≠ relaySigCell (relayOf r tn) (nodeOf r))]; exact inv.memRelay2 hd
    · intro d s0 k; rw [w.read_other _ _ _ _ (by simp [metaSigCell, relaySigCell] : metaSigCell d s0 k ≠ relaySigCell (relayOf r tn) (nodeOf r))]; exact inv.memMetaSig d s0 k
    · intro rel sn
      by_cases hrel : rel = relayOf r tn
      · subst hrel
        by_cases hsn : sn = nodeOf r
        · subst hsn; simp [w.read_same, hold0]
        · have hne : relaySigCell (relayOf r tn) sn ≠ relaySigCell (relayOf r tn) (nodeOf r) := by
            intro h; simp [relaySigCell] at h; exact hsn (Fin.ext h)
          rw [w.read_other _ _ _ _ hne]
          simp [Function.update_self, Function.update_of_ne hsn, inv.memRelaySig]
      · have hne : relaySigCell rel sn ≠ relaySigCell (relayOf r tn) (nodeOf r) := by
          intro h; simp [relaySigCell] at h; exact hrel (Fin.ext h.1)
        rw [w.read_other _ _ _ _ hne]
        simp [Function.update_of_ne hrel, inv.memRelaySig]
    · rw [htr, counter_val_append, inv.cntPe]; simp [Event.bump?, b, peBar]; rfl
    · intro r'; rw [htr, counter_val_append, inv.cntGrid r']
      unfold NegState.gridBarCnt
      by_cases hr' : r' = r
      · subst hr'
        have hrange : ns.pPC r' = 5 ∨ ns.pPC r' = 9 := by fin_cases tn <;> simp at hpcEq <;> omega
        simp only [Event.bump?, b, gridBar, Function.update_self]
        rcases hrange with h | h <;> simp [h]
      · simp [Event.bump?, b, gridBar, Function.update_of_ne hr']
    · intro n; rw [htr, counter_val_append, inv.cntIntra n]; simp [Event.bump?, b, intraBar]; rfl
  change ∃ s', NegInv false sw w ns' s'
  interval_cases hpc : ns.pPC r
  · refine mkSimple _ (by rfl) rfl rfl (by intro _ _ _ h; simp [mkStep, Event.accesses, gridBar] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, gridBar] at h)
      ?_ (by omega) (by omega) (by omega) (by simp [mkStep, Event.bump?])
    exact Fire.wait (pushCta r) (gridBar r) .ge 2 (.atomic .gpu .acquire) (ns.gridBarCnt r)
      (count?_after_seg_eq (by simp [gridBar]) (inv.cntGrid r)) (hguard.1 rfl)
  · exact mkDataPut 0 (by simp [hpc])
  · exact mkDataPut 1 (by simp [hpc])
  · exact mkSimple _ (by rfl) rfl rfl (by intro _ _ _ h; simp [mkStep, Event.accesses] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h)
      (Fire.fence (pushCta r) (.shmem .release)) (by omega) (by omega) (by omega) (by simp [mkStep, Event.bump?])
  · exact mkRelaySig 0 (by simp [hpc])
  · exact mkDataPut 2 (by simp [hpc])
  · exact mkDataPut 3 (by simp [hpc])
  · exact mkSimple _ (by rfl) rfl rfl (by intro _ _ _ h; simp [mkStep, Event.accesses] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses] at h)
      (Fire.fence (pushCta r) (.shmem .release)) (by omega) (by omega) (by omega) (by simp [mkStep, Event.bump?])
  · exact mkRelaySig 1 (by simp [hpc])
  · refine mkSimple _ (by rfl) rfl rfl (by intro _ _ _ h; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at h)
      (by intro _ _ _ h; simp [mkStep, Event.accesses, Bump.accesses, gridBar] at h)
      ?_ (by omega) (by omega) (by omega) (by simp [mkStep, Event.bump?])
    simpa [mkStep, bumpMem, gridBar] using
      Fire.bump (l := l) (s := { mem := s.mem, history := s.history ++ [Occurrence.segment (pushCta r) ∅ ∅], pending := s.pending })
        (pushCta r) ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ (ns.gridBarCnt r)
        (fun _ => count?_after_seg_eq (by simp [gridBar]) (inv.cntGrid r))

/-- Deliver an initiated, undelivered metadata transfer (`splitPut s0 d0` or `offsetPut s0 d0`). -/
private theorem delivMeta {wq sw w ns s} (inv : NegInv wq sw w ns s) (s0 d0 : Fin 4) (k0 : Fin 2)
    (hinit : (if k0 = 0 then 4 + 2 * d0.val else 5 + 2 * d0.val) < ns.mPC s0)
    (hdF : ns.metaDeliv s0 d0 k0 = false) :
    ∃ s', NegInv wq sw w
      { ns with metaDeliv := (Function.update ns.metaDeliv s0 (Function.update (ns.metaDeliv s0) d0 (Function.update (ns.metaDeliv s0 d0) k0 true))) } s' := by
  let l := d3Launch wq sw negParams w
  let tr : Transfer := if k0 = 0 then splitPut s0 d0 else offsetPut s0 d0
  let b : Bump := ⟨.word (metaSigCell d0 s0 k0), .add, 1, .shmem .release⟩
  let srcAddr : Addr := if k0 = 0 then inSplitsCell s0 d0 else perNodeOffCell s0 d0
  let dstAddr : Addr := if k0 = 0 then recvSplitsCell d0 s0 else recvOffsetsCell d0 s0
  obtain ⟨o, ho, hown, htr, hvals⟩ := inv.hasMeta s0 d0 k0 hinit hdF
  obtain ⟨pre, post, hpend⟩ := List.mem_iff_append.mp ho
  have hcomp : o.transfer.completion = some b := by
    rw [htr]; fin_cases k0 <;> rfl
  have hdst : o.transfer.dst = [dstAddr] := by
    rw [htr]; fin_cases k0 <;> rfl
  have hsrc : o.transfer.src = [srcAddr] := by
    rw [htr]; fin_cases k0 <;> rfl
  have hcnt : s.count? l.initialCount b.counter = some 0 := by
    simp [Machine.count?, b, inv.memMetaSig, hdF]
  have hstep : step l s (.delivery o.start)
      { s with
        mem := deliverMemory l.cells s.toMachine o b 0
        pending := pre ++ post
        history := s.history ++ [.delivered o.owner o.transfer o.start] } := by
    refine step.deliver hpend hcomp (fun _ => hcnt) ?_ ?_ ?_ ?_
    · intro prior hprior
      rintro ⟨hnbi, _⟩
      have hmem : prior ∈ s.pending := by rw [hpend]; simp at hprior ⊢; rcases hprior with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
      rw [negInv_no_pending_blocking inv prior hmem] at hnbi; cases hnbi
    · intro p hp
      have hp' : p = metaSigCell d0 s0 k0 := Eq.symm (by simpa [b] using hp)
      subst hp'; rw [hdst]; fin_cases k0 <;> simp [dstAddr, metaSigCell, recvSplitsCell, recvOffsetsCell]
    · intro k q m hacc
      rw [hown]
      have hqCases : q = srcAddr ∨ q = dstAddr ∨ q = metaSigCell d0 s0 k0 := by
        rw [htr] at hacc
        fin_cases k0
        · simp [splitPut, Event.accesses, Bump.accesses] at hacc
          rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> simp [srcAddr, dstAddr]
        · simp [offsetPut, Event.accesses, Bump.accesses] at hacc
          rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> simp [srcAddr, dstAddr]
      rcases hqCases with rfl | rfl | rfl
      · fin_cases k0 <;> exact ⟨trivial, Or.inl rfl⟩
      · fin_cases k0 <;> exact ⟨trivial, Or.inr (by simp [l, d3Launch, dstAddr, recvSplitsCell, recvOffsetsCell, isSymm])⟩
      · exact ⟨trivial, Or.inr (by simp [l, d3Launch, metaSigCell, isSymm])⟩
    · intro k q m hacc other hother hq
      have hqCases : q = srcAddr ∨ q = dstAddr ∨ q = metaSigCell d0 s0 k0 := by
        rw [htr] at hacc
        fin_cases k0
        · simp [splitPut, Event.accesses, Bump.accesses] at hacc
          rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> simp [srcAddr, dstAddr]
        · simp [offsetPut, Event.accesses, Bump.accesses] at hacc
          rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> simp [srcAddr, dstAddr]
      have hmem : other ∈ s.pending := by rw [hpend]; simp at hother ⊢; rcases hother with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
      have hne : other.transfer ≠ tr := inv.uniqMeta pre o post s0 d0 k0 hpend htr other hother
      rcases inv.pendAll other hmem with ⟨_, htr', _⟩ | ⟨_, hdst', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
      · rw [htr', negParams_dataPut_0_3] at hq
        rcases hqCases with rfl | rfl | rfl <;> fin_cases k0 <;> simp [srcAddr, dstAddr, inSplitsCell, perNodeOffCell, recvSplitsCell, recvOffsetsCell, metaSigCell, relayCell] at hq
      · rw [hdst'] at hq; cases hq
      · rw [htr'] at hq
        rcases hqCases with rfl | rfl | rfl
        · fin_cases k0 <;> simp [srcAddr, splitPut, inSplitsCell, perNodeOffCell, recvSplitsCell] at hq
        · fin_cases k0
          · simp [dstAddr, splitPut, recvSplitsCell] at hq
            have h1 : d0 = d1 := Fin.ext hq.1; have h2 : s0 = s1 := Fin.ext hq.2
            subst h1; subst h2; exact hne (by simpa [tr] using htr')
          · simp [dstAddr, splitPut, recvOffsetsCell, recvSplitsCell] at hq
        · simp [splitPut, metaSigCell, recvSplitsCell] at hq
      · rw [htr'] at hq
        rcases hqCases with rfl | rfl | rfl
        · fin_cases k0 <;> simp [srcAddr, offsetPut, inSplitsCell, perNodeOffCell, recvOffsetsCell] at hq
        · fin_cases k0
          · simp [dstAddr, offsetPut, recvSplitsCell, recvOffsetsCell] at hq
          · simp [dstAddr, offsetPut, recvOffsetsCell] at hq
            have h1 : d0 = d1 := Fin.ext hq.1; have h2 : s0 = s1 := Fin.ext hq.2
            subst h1; subst h2; exact hne (by simpa [tr] using htr')
        · simp [offsetPut, metaSigCell, recvOffsetsCell] at hq
  let srcVal : MemCell := s.mem.cell srcAddr
  have hmemEq : deliverMemory l.cells s.toMachine o b 0 =
      w.put (w.put s.mem dstAddr srcVal) (metaSigCell d0 s0 k0) (.of .nat 1) := by
    simp [deliverMemory, hvals, hsrc, hdst, bumpMem, b, SignalOp.apply, l, d3Launch, srcVal]
  have htrTrace : ({ s with
      mem := deliverMemory l.cells s.toMachine o b 0
      pending := pre ++ post
      history := s.history ++ [.delivered o.owner o.transfer o.start] } : Config Nat).trace =
      s.trace ++ [(o.owner, .complete o.transfer)] := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  have hcellOther : ∀ q : Addr, q ≠ dstAddr → q ≠ metaSigCell d0 s0 k0 →
      (deliverMemory l.cells s.toMachine o b 0).cell q = s.mem.cell q := by
    intro q h1 h2
    rw [hmemEq, w.read_other _ _ _ _ h2, w.read_other _ _ _ _ h1]
  have hdstRegion : dstAddr.region = "recv_splits" ∨ dstAddr.region = "recv_offsets" := by
    fin_cases k0 <;> simp [dstAddr, recvSplitsCell, recvOffsetsCell]
  let ns' : NegState :=
    { ns with
      metaDeliv := Function.update ns.metaDeliv s0
        (Function.update (ns.metaDeliv s0) d0
          (Function.update (ns.metaDeliv s0 d0) k0 true)) }
  have hmdAt : ∀ s1 d1 k1, ns'.metaDeliv s1 d1 k1 =
      if s1 = s0 ∧ d1 = d0 ∧ k1 = k0 then true else ns.metaDeliv s1 d1 k1 := by
    intro s1 d1 k1; dsimp [ns']
    by_cases h1 : s1 = s0
    · subst h1; by_cases h2 : d1 = d0
      · subst h2; by_cases h3 : k1 = k0
        · subst h3; simp
        · simp [Function.update_self, Function.update_of_ne h3, h3]
      · simp [Function.update_self, Function.update_of_ne h2, h2]
    · simp [Function.update_of_ne h1, h1]
  refine ⟨_, ⟨reachable_step inv.reach hstep, inv.mBnd, inv.pBnd, inv.pcM, inv.pcP, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩⟩
  · intro r' d
    rw [hcellOther _ (by rcases hdstRegion with h | h <;> intro heq <;> rw [← heq] at h <;> simp [inSplitsCell] at h) (by simp [inSplitsCell, metaSigCell])]
    exact inv.memInSplits r' d
  · rw [hcellOther _ (by rcases hdstRegion with h | h <;> intro heq <;> rw [← heq] at h <;> simp [inputCell] at h) (by simp [inputCell, metaSigCell])]
    exact inv.memInput0
  · intro hd
    rw [hcellOther _ (by rcases hdstRegion with h | h <;> intro heq <;> rw [← heq] at h <;> simp [relayCell] at h) (by simp [relayCell, metaSigCell])]
    exact inv.memRelay2 hd
  · intro d1 s1 k1
    rw [hmdAt]
    by_cases hsame : s1 = s0 ∧ d1 = d0 ∧ k1 = k0
    · rcases hsame with ⟨rfl, rfl, rfl⟩
      rw [hmemEq, w.read_same]; simp
    · have hneMS : metaSigCell d1 s1 k1 ≠ metaSigCell d0 s0 k0 := by
        intro hEq
        simp only [metaSigCell, Addr.mk.injEq, Space.global.injEq] at hEq
        apply hsame
        have hd : d1 = d0 := Fin.ext hEq.1
        have hsk : s1 = s0 ∧ k1 = k0 := by
          have hk1 := k1.isLt; have hk0 := k0.isLt
          exact ⟨Fin.ext (by omega), Fin.ext (by omega)⟩
        exact ⟨hsk.1, hd, hsk.2⟩
      rw [hcellOther _ (by rcases hdstRegion with h | h <;> intro heq <;> rw [← heq] at h <;> simp [metaSigCell] at h) hneMS]
      simp only [hsame, ↓reduceIte]; exact inv.memMetaSig d1 s1 k1
  · intro rel sn
    rw [hcellOther _ (by rcases hdstRegion with h | h <;> intro heq <;> rw [← heq] at h <;> simp [relaySigCell] at h) (by simp [relaySigCell, metaSigCell])]
    exact inv.memRelaySig rel sn
  · rw [htrTrace, counter_val_append, inv.cntPe]; simp [Event.bump?, hcomp, b, peBar]; rfl
  · intro r'; rw [htrTrace, counter_val_append, inv.cntGrid r']; simp [Event.bump?, hcomp, b, gridBar]; rfl
  · intro n; rw [htrTrace, counter_val_append, inv.cntIntra n]; simp [Event.bump?, hcomp, b, intraBar]; rfl
  · intro o' ho'
    have hmem : o' ∈ s.pending := by rw [hpend]; simp at ho' ⊢; rcases ho' with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
    have hne : o'.transfer ≠ tr := inv.uniqMeta pre o post s0 d0 k0 hpend htr o' ho'
    rcases inv.pendAll o' hmem with h1 | h2 | ⟨s1, d1, ha, hb, hc, hd⟩ | ⟨s1, d1, ha, hb, hc, hd⟩
    · exact Or.inl h1
    · exact Or.inr (Or.inl h2)
    · refine Or.inr (Or.inr (Or.inl ⟨s1, d1, ha, hb, hc, ?_⟩))
      rw [hmdAt]; split_ifs with hsame
      · rcases hsame with ⟨rfl, rfl, rfl⟩; exact absurd (by simpa [tr] using hb) hne
      · exact hd
    · refine Or.inr (Or.inr (Or.inr ⟨s1, d1, ha, hb, hc, ?_⟩))
      rw [hmdAt]; split_ifs with hsame
      · rcases hsame with ⟨rfl, rfl, rfl⟩; exact absurd (by simpa [tr] using hb) hne
      · exact hd
  · intro hi hd
    obtain ⟨o', ho', h1, h2, h3⟩ := inv.hasData03 hi hd
    rw [hpend] at ho'
    simp only [List.mem_append, List.mem_cons] at ho'
    rcases ho' with h | rfl | h
    · exact ⟨o', List.mem_append_left _ h, h1, h2, h3⟩
    · exfalso; rw [htr] at h2; fin_cases k0
      · exact splitPut_ne_data03 s0 d0 h2
      · exact offsetPut_ne_data03 s0 d0 h2
    · exact ⟨o', List.mem_append_right _ h, h1, h2, h3⟩
  · intro pre' o' post' hp hEq x hx
    -- `pre ++ post = pre' ++ o' :: post'`, so `o'` and `x` are at distinct positions in `s.pending = pre ++ o :: post`.
    -- Actually easier: `inv.uniqData03` via list split!
    have hcnt0 : (pre ++ post).countP (fun z => decide (z.transfer = dataPut negParams 0 3)) ≤ 1 := by
      by_cases hex : ∃ z ∈ s.pending, z.transfer = dataPut negParams 0 3
      · obtain ⟨z, hz, hzEq⟩ := hex
        obtain ⟨p1, p2, hp12⟩ := List.mem_iff_append.mp hz
        have hzero : ∀ y ∈ p1 ++ p2, y.transfer ≠ dataPut negParams 0 3 :=
          inv.uniqData03 p1 z p2 hp12 hzEq
        have htot : s.pending.countP (fun y => decide (y.transfer = dataPut negParams 0 3)) = 1 := by
          have hp1 : p1.countP (fun y => decide (y.transfer = dataPut negParams 0 3)) = 0 :=
            List.countP_eq_zero.mpr (fun y hy => by simpa using hzero y (List.mem_append_left _ hy))
          have hp2 : p2.countP (fun y => decide (y.transfer = dataPut negParams 0 3)) = 0 :=
            List.countP_eq_zero.mpr (fun y hy => by simpa using hzero y (List.mem_append_right _ hy))
          simp only [hp12, List.countP_append, List.countP_cons, hzEq, decide_true, ↓reduceIte, hp1, hp2]
        rw [hpend, List.countP_append, List.countP_cons] at htot
        rw [List.countP_append]; omega
      · push_neg at hex
        have : (pre ++ post).countP (fun y => decide (y.transfer = dataPut negParams 0 3)) = 0 :=
          List.countP_eq_zero.mpr (fun y hy => by
            have hmem : y ∈ s.pending := by rw [hpend]; simp at hy ⊢; rcases hy with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
            simpa using hex y hmem)
        omega
    intro hxEq
    dsimp only at hp
    rw [hp] at hcnt0
    simp only [List.countP_append, List.countP_cons, hEq, decide_true, ↓reduceIte] at hcnt0
    have hxPos : 0 < (pre' ++ post').countP (fun y => decide (y.transfer = dataPut negParams 0 3)) :=
      List.countP_pos_iff.mpr ⟨x, hx, by simp [hxEq]⟩
    rw [List.countP_append] at hxPos; omega
  · intro s1 d1 k1 hlt' hdF'
    rw [hmdAt] at hdF'
    have hne : ¬ (s1 = s0 ∧ d1 = d0 ∧ k1 = k0) := by intro h; simp [h] at hdF'
    simp only [hne, ↓reduceIte] at hdF'
    obtain ⟨o', ho', h1, h2, h3⟩ := inv.hasMeta s1 d1 k1 hlt' hdF'
    rw [hpend] at ho'; simp only [List.mem_append, List.mem_cons] at ho'
    rcases ho' with h | rfl | h
    · exact ⟨o', List.mem_append_left _ h, h1, h2, h3⟩
    · exfalso; apply hne
      rw [htr] at h2
      fin_cases k0 <;> fin_cases k1
      · obtain ⟨rfl, rfl⟩ := splitPut_inj h2; exact ⟨rfl, rfl, rfl⟩
      · exact absurd h2 (splitPut_ne_offsetPut _ _ _ _)
      · exact absurd h2.symm (splitPut_ne_offsetPut _ _ _ _)
      · obtain ⟨rfl, rfl⟩ := offsetPut_inj h2; exact ⟨rfl, rfl, rfl⟩
    · exact ⟨o', List.mem_append_right _ h, h1, h2, h3⟩
  · intro pre' o' post' s1 d1 k1 hp hEq x hx hxEq
    let tr1 : Transfer := if k1 = 0 then splitPut s1 d1 else offsetPut s1 d1
    have hcnt0 : (pre ++ post).countP (fun z => decide (z.transfer = tr1)) ≤ 1 := by
      by_cases hex : ∃ z ∈ s.pending, z.transfer = tr1
      · obtain ⟨z, hz, hzEq⟩ := hex
        obtain ⟨p1, p2, hp12⟩ := List.mem_iff_append.mp hz
        have hzero : ∀ y ∈ p1 ++ p2, y.transfer ≠ tr1 :=
          inv.uniqMeta p1 z p2 s1 d1 k1 hp12 hzEq
        have htot : s.pending.countP (fun y => decide (y.transfer = tr1)) = 1 := by
          have hp1 : p1.countP (fun y => decide (y.transfer = tr1)) = 0 :=
            List.countP_eq_zero.mpr (fun y hy => by simpa using hzero y (List.mem_append_left _ hy))
          have hp2 : p2.countP (fun y => decide (y.transfer = tr1)) = 0 :=
            List.countP_eq_zero.mpr (fun y hy => by simpa using hzero y (List.mem_append_right _ hy))
          simp only [hp12, List.countP_append, List.countP_cons, hzEq, decide_true, ↓reduceIte, hp1, hp2]
        rw [hpend, List.countP_append, List.countP_cons] at htot
        rw [List.countP_append]; omega
      · push_neg at hex
        have : (pre ++ post).countP (fun y => decide (y.transfer = tr1)) = 0 :=
          List.countP_eq_zero.mpr (fun y hy => by
            have hmem : y ∈ s.pending := by rw [hpend]; simp at hy ⊢; rcases hy with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
            simpa using hex y hmem)
        omega
    have ho'Eq : o'.transfer = tr1 := hEq
    dsimp only at hp
    rw [hp] at hcnt0
    simp only [List.countP_append, List.countP_cons, ho'Eq, decide_true, ↓reduceIte] at hcnt0
    have hxPos : 0 < (pre' ++ post').countP (fun y => decide (y.transfer = tr1)) :=
      List.countP_pos_iff.mpr ⟨x, hx, by simp [tr1, hxEq]⟩
    rw [List.countP_append] at hxPos; omega
  · intro s1 d1 k1 hle
    rw [hmdAt]
    split_ifs with hsame
    · rcases hsame with ⟨rfl, rfl, rfl⟩; fin_cases k1 <;> simp at hinit hle <;> omega
    · exact inv.noMetaDelivBefore s1 d1 k1 hle
  · intro o' ho' s1 d1 k1 htr'
    have hmem : o' ∈ s.pending := by rw [hpend]; simp at ho' ⊢; rcases ho' with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
    exact inv.noMetaPendBefore o' hmem s1 d1 k1 htr'

/-! ## 4. Negative Control 1 — Missing `quiet` before `signal_op` (L224–L226) -/

private theorem negInv_eq {wq sw w ns1 ns2 s} (h : ns1 = ns2) (inv : NegInv wq sw w ns1 s) :
    NegInv wq sw w ns2 s := h ▸ inv

/-- Advance `metaCta r` from `pc = k` to `pc = k + 1` in `sendMeta` (`4 ≤ k < 12`). -/
private theorem advMeta_sendStep {wq sw w ns s} (inv : NegInv wq sw w ns s) (r : Fin 4) (k : Nat)
    (hk : ns.mPC r = k) (hlo : 4 ≤ k) (hhi : k < 12) :
    ∃ s', NegInv wq sw w { ns with mPC := Function.update ns.mPC r (k + 1) } s' := by
  obtain ⟨s', inv'⟩ := advMeta inv r (by omega)
    ⟨fun h => by omega, fun h => by omega, fun s0 h => by omega, fun s0 h => by omega,
     fun h => by omega, fun h => by omega, fun h => by omega, fun h => by omega⟩
  exact ⟨s', negInv_eq (by rw [hk]) inv'⟩

/-- Advance `metaCta r` through all 8 metadata puts (`4 → 12`), normalizing `mPC` cleanly. -/
private theorem advMeta_sendAll {wq sw w ns s} (inv : NegInv wq sw w ns s) (r : Fin 4)
    (h4 : ns.mPC r = 4) :
    ∃ s', NegInv wq sw w { ns with mPC := Function.update ns.mPC r 12 } s' := by
  have stepS : ∀ (k : Nat) {s1},
      NegInv wq sw w { ns with mPC := Function.update ns.mPC r k } s1 →
      4 ≤ k → k < 12 →
      ∃ s2, NegInv wq sw w { ns with mPC := Function.update ns.mPC r (k + 1) } s2 := by
    intro k s1 inv1 hlo hhi
    obtain ⟨s2, inv2⟩ := advMeta_sendStep inv1 r k (by simp) hlo hhi
    refine ⟨s2, negInv_eq ?_ inv2⟩
    congr 1; funext x; by_cases hx : x = r <;> simp [hx]
  have inv0 : NegInv wq sw w { ns with mPC := Function.update ns.mPC r 4 } s := by
    refine negInv_eq ?_ inv
    cases ns; dsimp only at h4; congr 1; funext x; by_cases hx : x = r
    · subst hx; simp [h4]
    · simp [hx]
  obtain ⟨s, inv⟩ := stepS 4 inv0 (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepS 5 inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepS 6 inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepS 7 inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepS 8 inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepS 9 inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepS 10 inv (by omega) (by omega)
  exact stepS 11 inv (by omega) (by omega)

/-- Deliver all 8 metadata puts targeted at rank `d0`, normalizing `metaDeliv` cleanly. -/
private theorem delivMeta_to {wq sw w ns s} (inv : NegInv wq sw w ns s) (d0 : Fin 4)
    (hm : ∀ s0, ns.mPC s0 = 12) (hdF : ∀ s0 k, ns.metaDeliv s0 d0 k = false) :
    ∃ s', NegInv wq sw w
      { ns with metaDeliv := fun s0 d k => if d = d0 then true else ns.metaDeliv s0 d k } s' := by
  have stepOne : ∀ {md : Fin 4 → Fin 4 → Fin 2 → Bool} {s1}
      (inv1 : NegInv wq sw w { ns with metaDeliv := md } s1) (s0 : Fin 4) (k0 : Fin 2)
      (hF : md s0 d0 k0 = false),
      ∃ s2, NegInv wq sw w
        { ns with metaDeliv := fun s' d' k' => if s' = s0 ∧ d' = d0 ∧ k' = k0 then true else md s' d' k' } s2 := by
    intro md s1 inv1 s0 k0 hF
    obtain ⟨s2, inv2⟩ := delivMeta inv1 s0 d0 k0 (by rw [hm s0]; split_ifs <;> omega) hF
    refine ⟨s2, negInv_eq ?_ inv2⟩
    congr 1; funext s' d' k'
    by_cases h1 : s' = s0
    · subst h1; by_cases h2 : d' = d0
      · subst h2; by_cases h3 : k' = k0
        · subst h3; simp
        · simp [Function.update_self, Function.update_of_ne h3, h3]
      · simp [Function.update_self, Function.update_of_ne h2, h2]
    · simp [Function.update_of_ne h1, h1]
  obtain ⟨s, inv⟩ := stepOne (by simpa using inv) 0 0 (hdF 0 0)
  obtain ⟨s, inv⟩ := stepOne inv 0 1 (by simp [hdF 0 1])
  obtain ⟨s, inv⟩ := stepOne inv 1 0 (by simp [hdF 1 0])
  obtain ⟨s, inv⟩ := stepOne inv 1 1 (by simp [hdF 1 1])
  obtain ⟨s, inv⟩ := stepOne inv 2 0 (by simp [hdF 2 0])
  obtain ⟨s, inv⟩ := stepOne inv 2 1 (by simp [hdF 2 1])
  obtain ⟨s, inv⟩ := stepOne inv 3 0 (by simp [hdF 3 0])
  obtain ⟨s, inv⟩ := stepOne inv 3 1 (by simp [hdF 3 1])
  refine ⟨s, negInv_eq ?_ inv⟩
  congr 1; funext s' d' k'
  by_cases hd : d' = d0
  · subst hd; fin_cases s' <;> fin_cases k' <;> simp
  · simp [hd]

/-- Advance `metaCta r` through all 8 metadata waits and `computeOutMeta` (`12 → 21`), normalizing `mPC`. -/
private theorem advMeta_waitAndCompute {wq sw w ns s} (inv : NegInv wq sw w ns s) (r : Fin 4)
    (h12 : ns.mPC r = 12) (hd : ∀ s0 k, ns.metaDeliv s0 r k = true) :
    ∃ s', NegInv wq sw w { ns with mPC := Function.update ns.mPC r 21 } s' := by
  have stepW : ∀ {k : Nat} {s1}
      (inv1 : NegInv wq sw w { ns with mPC := Function.update ns.mPC r k } s1)
      (hlo : 12 ≤ k) (hhi : k ≤ 20),
      ∃ s2, NegInv wq sw w { ns with mPC := Function.update ns.mPC r (k + 1) } s2 := by
    intro k s1 inv1 hlo hhi
    obtain ⟨s2, inv2⟩ := advMeta inv1 r (by simp; omega)
      ⟨fun h => by simp at h; omega, fun h => by simp at h; omega,
       fun s0 _ => hd s0 0, fun s0 _ => hd s0 1, fun _ s0 => ⟨hd s0 0, hd s0 1⟩,
       fun h => by simp at h; omega, fun h => by simp at h; omega, fun h => by simp at h; omega⟩
    refine ⟨s2, negInv_eq ?_ inv2⟩
    congr 1; funext x; by_cases hx : x = r <;> simp [hx]
  have inv0 : NegInv wq sw w { ns with mPC := Function.update ns.mPC r 12 } s := by
    refine negInv_eq ?_ inv
    cases ns; dsimp only at h12; congr 1; funext x; by_cases hx : x = r
    · subst hx; simp [h12]
    · simp [hx]
  obtain ⟨s, inv⟩ := stepW inv0 (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepW inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepW inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepW inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepW inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepW inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepW inv (by omega) (by omega)
  obtain ⟨s, inv⟩ := stepW inv (by omega) (by omega)
  exact stepW inv (by omega) (by omega)

/-- Reach the exact witness state `s` of `d3Launch false true negParams w` where:
- `metaCta 3` is at `pc = 25` (`mkStep (metaCta 3) (.initiate (getTransfer negParams 0 3))`),
- `pushCta 0` has initiated `dataPut negParams 0 3` (step 7) and signalled `relaySigCell 2 0`
  (step 9) after `nvshmem_fence` (step 8) WITHOUT calling `quiet`,
- `dataPut negParams 0 3` is STILL pending (`data03Init = true, data03Deliv = false`). -/
private theorem reach_no_quiet_pre_pull (w : CellWrites) :
    ∃ ns s, NegInv false true w ns s ∧
      ns.mPC 3 = 25 ∧ ns.data03Init = true ∧ ns.data03Deliv = false := by
  have inv := negInv_init false true w
  -- Phase 1a: all 4 `metaCta`s arrive at `peBar` (`mPC = 0 → 1`)
  obtain ⟨s, inv⟩ := advMeta inv 0 (by simp [NegState.init]) (by simp [NegState.init]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 1 (by simp [NegState.init]) (by simp [NegState.init]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 2 (by simp [NegState.init]) (by simp [NegState.init]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 3 (by simp [NegState.init]) (by simp [NegState.init]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  have inv : NegInv false true w { NegState.init with mPC := fun _ => 1 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- All 4 `metaCta`s pass `peBar >= 4` (`mPC = 1 → 2`)
  obtain ⟨s, inv⟩ := advMeta inv 0 (by decide) (by simp [NegState.peBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 1 (by decide) (by simp [NegState.peBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 2 (by decide) (by simp [NegState.peBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 3 (by decide) (by simp [NegState.peBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  have inv : NegInv false true w { NegState.init with mPC := fun _ => 2 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- Phase 1b: all 4 `metaCta`s buildMeta + arrive `gridBar` (`mPC = 2 → 3`)
  obtain ⟨s, inv⟩ := advMeta inv 0 (by decide) (by simp; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 1 (by decide) (by simp; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 2 (by decide) (by simp; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 3 (by decide) (by simp; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  have inv : NegInv false true w { NegState.init with mPC := fun _ => 3 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- All 4 `pushCta`s arrive `gridBar` (`pPC = 0 → 1`)
  obtain ⟨s, inv⟩ := advPush0 inv 0 (by rfl)
  obtain ⟨s, inv⟩ := advPush0 inv 1 (by decide)
  obtain ⟨s, inv⟩ := advPush0 inv 2 (by decide)
  obtain ⟨s, inv⟩ := advPush0 inv 3 (by decide)
  have inv : NegInv false true w { NegState.init with mPC := fun _ => 3, pPC := fun _ => 1 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- Phase 1c: all 4 `metaCta`s pass `gridBar >= 2` (`mPC = 3 → 4`)
  obtain ⟨s, inv⟩ := advMeta inv 0 (by decide) (by simp [NegState.gridBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 1 (by decide) (by simp [NegState.gridBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 2 (by decide) (by simp [NegState.gridBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 3 (by decide) (by simp [NegState.gridBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  have inv : NegInv false true w { NegState.init with mPC := fun _ => 4, pPC := fun _ => 1 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- Phase 2a: all 4 `metaCta`s issue all 8 metadata puts (`mPC = 4 → 12`)
  obtain ⟨s, inv⟩ := advMeta_sendAll inv 0 rfl
  obtain ⟨s, inv⟩ := advMeta_sendAll inv 1 (by decide)
  obtain ⟨s, inv⟩ := advMeta_sendAll inv 2 (by decide)
  obtain ⟨s, inv⟩ := advMeta_sendAll inv 3 (by decide)
  have inv : NegInv false true w { NegState.init with mPC := fun _ => 12, pPC := fun _ => 1 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- Deliver all 16 metadata puts targeted at node 1 (`d = 2, 3`)
  obtain ⟨s, inv⟩ := delivMeta_to inv 2 (fun _ => rfl) (fun _ _ => rfl)
  obtain ⟨s, inv⟩ := delivMeta_to inv 3 (fun _ => rfl) (fun _ _ => by simp [NegState.init])
  let md23 : Fin 4 → Fin 4 → Fin 2 → Bool := fun _ d _ => decide (d = 2 ∨ d = 3)
  have inv : NegInv false true w
      { NegState.init with mPC := fun _ => 12, pPC := fun _ => 1, metaDeliv := md23 } s :=
    negInv_eq (by congr 1; funext s0 d k; fin_cases d <;> simp [md23, NegState.init]) inv
  -- Phase 3a: `metaCta 2` and `metaCta 3` pass all 8 waits + computeOutMeta (`mPC = 12 → 21`)
  obtain ⟨s, inv⟩ := advMeta_waitAndCompute inv 2 rfl (fun _ _ => by simp [md23])
  obtain ⟨s, inv⟩ := advMeta_waitAndCompute inv 3 (by decide) (fun _ _ => by simp [md23])
  let mpc3a : Fin 4 → Nat := fun r => if r = 2 ∨ r = 3 then 21 else 12
  have inv : NegInv false true w
      { NegState.init with mPC := mpc3a, pPC := fun _ => 1, metaDeliv := md23 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- Phase 3b: `metaCta 3` passes `intraBar 1 >= 2` (21 → 22) and arrives at `gridBar 3` (22 → 23)
  obtain ⟨s, inv⟩ := advMeta inv 3 (by decide) (by simp [NegState.intraBarCnt, mpc3a, nodeOf, rankOf]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv 3 (by decide) (by simp [mpc3a]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  let mpc3b : Fin 4 → Nat := fun r => if r = 3 then 23 else if r = 2 then 21 else 12
  have inv : NegInv false true w
      { NegState.init with mPC := mpc3b, pPC := fun _ => 1, metaDeliv := md23 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- `pushCta 3` runs steps `1..10` (`pPC 3: 1 → 11`, setting `relaySig (1, 1)` and `(3, 1)` to `true`)
  let rsP3 : Fin 4 → Fin 2 → Bool := fun rel sn => decide ((rel = 1 ∨ rel = 3) ∧ sn = 1)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp [NegState.gridBarCnt, mpc3b])
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp [NegState.init])
  have inv : NegInv false true w
      { NegState.init with
        mPC := mpc3b
        pPC := Function.update (fun _ => 1) 3 6
        metaDeliv := md23
        relaySig := fun rel sn => decide (rel = 1 ∧ sn = 1) } s := by
    refine negInv_eq ?_ inv
    congr 1
    · funext r; fin_cases r <;> rfl
    · funext rel sn; fin_cases rel <;> fin_cases sn <;> decide
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp [relayOf, nodeOf, localRankOf, rankOf])
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 3 (by decide) (by decide) (by simp)
  let ppc3 : Fin 4 → Nat := fun r => if r = 3 then 11 else 1
  have inv : NegInv false true w
      { NegState.init with mPC := mpc3b, pPC := ppc3, metaDeliv := md23, relaySig := rsP3 } s := by
    refine negInv_eq ?_ inv
    congr 1
    · funext r; fin_cases r <;> rfl
    · funext rel sn; fin_cases rel <;> fin_cases sn <;> decide
  -- `metaCta 3` passes `gridBar 3 >= 4` (`mPC 3: 23 → 24`)
  obtain ⟨s, inv⟩ := advMeta inv 3 (by decide) (by simp [NegState.gridBarCnt, mpc3b, ppc3]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  let mpc3c : Fin 4 → Nat := fun r => if r = 3 then 24 else if r = 2 then 21 else 12
  have inv : NegInv false true w
      { NegState.init with mPC := mpc3c, pPC := ppc3, metaDeliv := md23, relaySig := rsP3 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- Phase 2b (BUGGY!): `pushCta 0` runs steps `1..9`: initiates `dataPut 0 3` at step 7,
  -- fences at step 8, and signals `relaySigCell 2 0` at step 9 WITHOUT calling `quiet`!
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp [NegState.gridBarCnt, mpc3c, ppc3])
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp [ppc3])
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp [ppc3])
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp [ppc3])
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp [ppc3, rsP3, relayOf, nodeOf, localRankOf, rankOf])
  let rsP0a : Fin 4 → Fin 2 → Bool := fun rel sn => decide (((rel = 1 ∨ rel = 3) ∧ sn = 1) ∨ (rel = 0 ∧ sn = 0))
  have inv : NegInv false true w
      { NegState.init with
        mPC := mpc3c
        pPC := Function.update ppc3 0 6
        metaDeliv := md23
        relaySig := rsP0a } s := by
    refine negInv_eq ?_ inv
    congr 1
    · funext r; fin_cases r <;> rfl
    · funext rel sn; fin_cases rel <;> fin_cases sn <;> decide
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp [NegState.init])
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp)
  obtain ⟨s, inv⟩ := advPushNoQuiet inv 0 (by decide) (by decide) (by simp [rsP0a, relayOf, nodeOf, localRankOf, rankOf])
  let rsP0b : Fin 4 → Fin 2 → Bool := fun rel sn => decide (((rel = 1 ∨ rel = 3) ∧ sn = 1) ∨ ((rel = 0 ∨ rel = 2) ∧ sn = 0))
  have inv : NegInv false true w
      { mPC := mpc3c
        pPC := Function.update ppc3 0 10
        metaDeliv := md23
        relaySig := rsP0b
        data03Init := true
        data03Deliv := false } s := by
    refine negInv_eq ?_ inv
    congr 1
    · funext r; fin_cases r <;> rfl
    · funext rel sn; fin_cases rel <;> fin_cases sn <;> decide
  -- Phase 4: `metaCta 3` passes `wait (relaySigCell 2 0) >= 1` (`mPC 3: 24 → 25`) while `dataPut 0 3` is STILL IN FLIGHT!
  obtain ⟨s, inv⟩ := advMeta inv 3 (by decide) (by simp [mpc3c, md23, rsP0b, rankOf, nodeOf])
  exact ⟨_, s, inv, by simp [mpc3c], rfl, rfl⟩

/-- **P6 Stale / In-Flight / Fault Witness (L224–L226 missing `quiet`):**
In `d3Launch false true negParams w` (same launch as `repairedLaunch`, with only `withQuiet = false`),
there is a reachable configuration `mid` where:
1. `metaCta 3` has already passed `wait (relaySigCell 2 0) >= 1` and reached its blocking pull
   `initiate (getTransfer negParams 0 3)` on `negParams.relayDataCell 0 3 0`;
2. `negParams.relayDataCell 0 3 0` is STILL `InFlight` (the NBI `dataPut negParams 0 3` has not yet
   delivered), and holds stale value `bf16Cell 7` (≠ sender value `bf16Cell 9`);
3. `Fault (d3Launch false true negParams w) mid` holds, refuting `Safe`. -/
theorem original_no_quiet_stale_inflight_fault (w : CellWrites) :
    (∃ sched mid,
      Run (d3Launch false true negParams w) ((d3Launch false true negParams w).initial negInit) sched mid ∧
      InFlight mid.trace (negParams.relayDataCell 0 3 0) ∧
      mid.mem.cell (negParams.relayDataCell 0 3 0) = bf16Cell 7 ∧
      negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 ∧
      Fault (d3Launch false true negParams w) mid) ∧
    ¬ Safe (d3Launch false true negParams w) negInit := by
  let l := d3Launch false true negParams w
  obtain ⟨ns, s, inv, hm3, hiT, hdF⟩ := reach_no_quiet_pre_pull w
  -- Step `metaCta 3` through its idle segment at `pc = 25` into `.waiting (initiate (getTransfer 0 3))`
  let st25 : PlanStep := mkStep (metaCta 3) (.initiate (getTransfer negParams 0 3))
  have hst25 : (metaPlan false true negParams 3)[25]? = some st25 := rfl
  let mid : Config Nat :=
    { s with
      history := s.history ++ [.segment (metaCta 3) ∅ ∅]
      pc := Function.update s.pc (metaCta 3) (some (.waiting st25.emit [] (fun _ => 26))) }
  have hseg : step l s (.agent (metaCta 3)) mid := by
    have hs := step.segment (l := l) (s := s) (a := metaCta 3) (pc := 25) (seg := idleSeg (metaCta 3)) (mem := s.mem)
      (by simpa [hm3] using inv.pcM 3)
      (by simp [l, d3Launch, planOf, hst25, st25, mkStep]) rfl (by simp [idleSeg]) rfl
    simpa [mid, l, d3Launch, planOf, hst25, st25, mkStep, Next.cursor, idleSeg] using hs
  obtain ⟨sched, runMid⟩ := reachable_step inv.reach hseg
  obtain ⟨o, ho, _, htr, _⟩ := inv.hasData03 hiT hdF
  have hif : InFlight mid.trace (negParams.relayDataCell 0 3 0) := by
    refine inFlight_of_mem_pending runMid (o := o) (by simpa [mid] using ho) ?_
    rw [htr, negParams_dataPut_0_3, negParams_relayDataCell_0_3]; simp
  have haccGet : (.load, negParams.relayDataCell 0 3 0, .plain) ∈ st25.emit.event.accesses := by
    simp [st25, mkStep, negParams_getTransfer_0_3, negParams_relayDataCell_0_3, Event.accesses]
  have hfault : Fault l mid := by
    refine Or.inl ⟨metaCta 3, .waiting st25.emit [] (fun _ => 26), by simp [mid], ?_, ?_⟩
    · rintro ⟨next, hst⟩
      cases hst with
      | segment atPC => simp [mid] at atPC
      | fire atPC _ fg =>
        simp [mid] at atPC
        rcases atPC with ⟨rfl, rfl, _⟩
        cases fg with
        | cons _ havail _ _ _ => exact havail _ _ _ haccGet hif
    · rintro ⟨_, pre, x, post, m0, vs, hlist, fg, hblk⟩
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at hlist
        rcases hlist with ⟨rfl, rfl⟩
        cases fg
        exact hblk.2.1 _ _ _ haccGet hif
      | cons hd tl =>
        simp only [List.cons_append, List.cons.injEq] at hlist
        rcases hlist with ⟨rfl, hnil⟩
        cases tl <;> simp at hnil
  have hstale : mid.mem.cell (negParams.relayDataCell 0 3 0) = bf16Cell 7 := by
    rw [negParams_relayDataCell_0_3]; exact inv.memRelay2 hdF
  have hsend : negInit.cell (negParams.sendDataCell 0 3 0) = bf16Cell 9 := by
    rw [negParams_sendDataCell_0_3]; simp [negInit, inputCell]
  exact ⟨⟨sched, mid, runMid, hif, hstale, hsend, hfault⟩, fun hsafe => hsafe.2.2 sched mid runMid hfault⟩

/-- **P6 Explicit Signed `DataRace` Witness (L224–L226 missing `quiet`):**
Continuing two steps from `reach_no_quiet_pre_pull` (deliver `dataPut negParams 0 3` at index `i`,
then immediately fire `metaCta 3`'s `initiate (getTransfer negParams 0 3)` at index `i + 1`) yields
an explicit signed `DataRace` on `negParams.relayDataCell 0 3 0` in `d3Launch false true negParams w`. -/
theorem original_no_quiet_race (w : CellWrites) :
    ∃ sched final,
      Run (d3Launch false true negParams w) ((d3Launch false true negParams w).initial negInit) sched final ∧
      DataRace (d3Launch false true negParams w) final.history := by
  let l := d3Launch false true negParams w
  obtain ⟨ns, s, inv, hm3, hiT, hdF⟩ := reach_no_quiet_pre_pull w
  -- Step 1: `metaCta 3` executes its idle segment at `pc = 25` → `mid`
  let st25 : PlanStep := mkStep (metaCta 3) (.initiate (getTransfer negParams 0 3))
  have hst25 : (metaPlan false true negParams 3)[25]? = some st25 := rfl
  let mid : Config Nat :=
    { s with
      history := s.history ++ [.segment (metaCta 3) ∅ ∅]
      pc := Function.update s.pc (metaCta 3) (some (.waiting st25.emit [] (fun _ => 26))) }
  have hseg : step l s (.agent (metaCta 3)) mid := by
    have hs := step.segment (l := l) (s := s) (a := metaCta 3) (pc := 25) (seg := idleSeg (metaCta 3)) (mem := s.mem)
      (by simpa [hm3] using inv.pcM 3)
      (by simp [l, d3Launch, planOf, hst25, st25, mkStep]) rfl (by simp [idleSeg]) rfl
    simpa [mid, l, d3Launch, planOf, hst25, st25, mkStep, Next.cursor, idleSeg] using hs
  -- Step 2: deliver `dataPut negParams 0 3` at `i_del = mid.history.length` → `afterDeliv`
  obtain ⟨o, ho, hown, htr, hvals⟩ := inv.hasData03 hiT hdF
  obtain ⟨pre, post, hpend⟩ := List.mem_iff_append.mp ho
  let b0 : Bump := ⟨.delivered (pushCta 0), .add, 1, .shmem .release⟩
  have hcomp : o.transfer.completion = some b0 := by rw [htr, negParams_dataPut_0_3]
  let old0 := Counter.value l.initialCount mid.trace (.delivered (pushCta 0))
  let afterDeliv : Config Nat :=
    { mid with
      mem := deliverMemory l.cells mid.toMachine o b0 old0
      pending := pre ++ post
      history := mid.history ++ [.delivered o.owner o.transfer o.start] }
  have hdeliv : step l mid (.delivery o.start) afterDeliv := by
    refine step.deliver (by simpa [mid] using hpend) hcomp (fun _ => rfl) ?_ ?_ ?_ ?_
    · intro prior hprior; rintro ⟨hnbi, _⟩
      have hmem : prior ∈ s.pending := by rw [hpend]; simp at hprior ⊢; rcases hprior with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
      rw [negInv_no_pending_blocking inv prior hmem] at hnbi; cases hnbi
    · intro p hp; simp [b0] at hp
    · intro k q m hacc
      rw [hown]
      rw [htr, negParams_dataPut_0_3] at hacc
      simp [Event.accesses, Bump.accesses] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
      · exact ⟨trivial, Or.inr (by simp [l, d3Launch, inputCell, relayCell, isSymm])⟩
      · exact ⟨trivial, Or.inr (by simp [l, d3Launch, inputCell, relayCell, isSymm])⟩
    · intro k q m hacc other hother hq
      rw [htr, negParams_dataPut_0_3] at hacc
      simp [Event.accesses, Bump.accesses] at hacc
      have hmem : other ∈ s.pending := by rw [hpend]; simp at hother ⊢; rcases hother with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
      have hne : other.transfer ≠ dataPut negParams 0 3 := inv.uniqData03 pre o post hpend htr other hother
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
        (rcases inv.pendAll other hmem with ⟨_, htr', _⟩ | ⟨_, hdst', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
         · exact hne htr'
         · rw [hdst'] at hq; cases hq
         · rw [htr'] at hq; simp [splitPut, inputCell, relayCell, recvSplitsCell] at hq
         · rw [htr'] at hq; simp [offsetPut, inputCell, relayCell, recvOffsetsCell] at hq)
  -- Step 3: fire `metaCta 3`'s `initiate (getTransfer negParams 0 3)` at `i_del + 1` → `final`
  have hreachAD := reachable_step (reachable_step inv.reach hseg) hdeliv
  obtain ⟨schedAD, runAD⟩ := hreachAD
  have hnotInFlightR2 : ¬ InFlight afterDeliv.trace (relayCell 2 0) := by
    intro hif
    obtain ⟨o', ho', hq⟩ := inFlight_implies_mem_pending runAD hif
    simp only [afterDeliv] at ho'
    have hmem : o' ∈ s.pending := by rw [hpend]; simp at ho' ⊢; rcases ho' with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
    have hne : o'.transfer ≠ dataPut negParams 0 3 := inv.uniqData03 pre o post hpend htr o' ho'
    rcases inv.pendAll o' hmem with ⟨_, htr', _⟩ | ⟨_, hdst', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · exact hne htr'
    · rw [hdst'] at hq; cases hq
    · rw [htr'] at hq; simp [splitPut, relayCell, recvSplitsCell] at hq
    · rw [htr'] at hq; simp [offsetPut, relayCell, recvOffsetsCell] at hq
  let trGet := getTransfer negParams 0 3
  have hlenGet : trGet.src.length = trGet.dst.length := by simp [trGet, negParams_getTransfer_0_3]
  have hfireGet : Fire l afterDeliv.toMachine st25.emit afterDeliv.mem
      (⟨metaCta 3, trGet, afterDeliv.history.length, some (trGet.src.map afterDeliv.mem.cell)⟩ :: afterDeliv.pending) none := by
    simpa [st25, mkStep, trGet, negParams_getTransfer_0_3] using
      Fire.initiate (l := l) (s := afterDeliv.toMachine) (metaCta 3) trGet hlenGet
  have hordGet : ¬ PendingFence afterDeliv.toMachine st25.emit := by
    rintro (⟨old, ho', _, _, _, _, _, hnbi, _⟩ | ⟨⟨_, _, hev⟩, _⟩)
    · simp only [afterDeliv] at ho'
      have hmem : old ∈ s.pending := by rw [hpend]; simp at ho' ⊢; rcases ho' with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
      rw [negInv_no_pending_blocking inv old hmem] at hnbi; cases hnbi
    · simp [st25, mkStep] at hev
  let final : Config Nat :=
    { mem := afterDeliv.mem
      history := afterDeliv.history ++ [.issued (metaCta 3) st25.emit]
      pending := ⟨metaCta 3, trGet, afterDeliv.history.length, some (trGet.src.map afterDeliv.mem.cell)⟩ :: afterDeliv.pending
      pc := Function.update afterDeliv.pc (metaCta 3) (some (.ready 26)) }
  have hstepFire : step l afterDeliv (.agent (metaCta 3)) final :=
    step.fire (a := metaCta 3) (h := st25.emit) (t := []) (k := fun _ => 26)
      (by simp [afterDeliv, mid]) (by simp [st25, mkStep, agent_within_self])
      (.cons
        (by intro k q m hacc; simp [st25, mkStep, negParams_getTransfer_0_3, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inr (by simp [l, d3Launch, relayCell, isSymm])⟩)
        (by intro k q m hacc; simp [st25, mkStep, negParams_getTransfer_0_3, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact hnotInFlightR2)
        hordGet hfireGet (.nil _))
  obtain ⟨schedF, runF⟩ := reachable_step ⟨schedAD, runAD⟩ hstepFire
  -- Assemble the signed `DataRace` at `(i = mid.history.length, j = mid.history.length + 1)` on `relayCell 2 0`
  let i := mid.history.length
  have hi : final.history[i]? = some (.delivered o.owner o.transfer o.start) := by
    simp [final, afterDeliv, i, List.getElem?_append]
  have hj : final.history[i + 1]? = some (.issued (metaCta 3) st25.emit) := by
    have hlenAD : afterDeliv.history.length = i + 1 := by simp [afterDeliv, i]
    rw [show final.history = afterDeliv.history ++ [.issued (metaCta 3) st25.emit] from rfl]
    rw [List.getElem?_append_right (by omega), hlenAD, Nat.sub_self]; rfl
  refine ⟨schedF, final, runF, i, i + 1, .delivered o.owner o.transfer o.start, .issued (metaCta 3) st25.emit,
    relayCell 2 0, .store, .load, .plain, .plain, by omega, hi, hj, ?_, ?_, Or.inl rfl, ?_, ?_⟩
  · simp [Occurrence.access, Event.accesses, htr, negParams_dataPut_0_3]
  · simp only [Occurrence.access, st25, mkStep, Event.accesses, negParams_getTransfer_0_3, Bool.false_eq_true, ↓reduceIte, List.mem_map]
    exact ⟨relayCell 2 0, List.mem_singleton_self _, rfl⟩
  · simp [Mode.AtomicFor]
  · exact not_hb_delivered_to_initiate hi hj

theorem original_no_quiet_not_drf (w : CellWrites) :
    ¬ DRF (d3Launch false true negParams w) negInit := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := original_no_quiet_race w
  exact hdrf sched final run hrace

theorem original_no_quiet_not_implements_all (w : CellWrites) :
    ¬ ImplementsAll (d3Launch false true negParams w) negInit (Postcondition negParams negInit) := by
  intro himpl
  exact original_no_quiet_not_drf w himpl.1.2.1

/-! ## 5. Negative Control 2 (Bonus) — Plain/CUDA-atomic wait at L236 (A3/W1 conflict) -/

/-- **P6 Plain-Wait Negative Control (L236, `withQuiet = true, shmemWaits = false`):**
In `d3Launch true false negParams w` (same launch with `quiet` enabled, but plain `.atomic .sys .acquire`
waits instead of `.shmem .acquire`), delivering `splitPut 0 0` (`.shmem .release` write to `metaSigCell 0 0 0`)
at `i` and firing `metaCta 0`'s plain `.atomic .sys .acquire` wait on `metaSigCell 0 0 0` at `i + 1`
produces an explicit signed `DataRace` under A3/W1 (`Mode.AtomicFor = False`, `Mode.Pairs = False`). -/
theorem original_plain_wait_race (w : CellWrites) :
    ∃ sched final,
      Run (d3Launch true false negParams w) ((d3Launch true false negParams w).initial negInit) sched final ∧
      DataRace (d3Launch true false negParams w) final.history := by
  let l := d3Launch true false negParams w
  have inv0 := negInv_init true false w
  -- Advance `metaCta 0..3` through `peBar` (steps 0–1), `metaCta 0` + `pushCta 0` through `gridBar 0` (steps 2–3 / 0),
  -- and `metaCta 0` through `sendMeta` (steps 4..11) so `mPC 0 = 12` and `splitPut 0 0` is pending!
  obtain ⟨s, inv⟩ := advMeta inv0 0 (by decide) (by simp [NegState.init]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv  1 (by decide) (by simp [NegState.init]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv  2 (by decide) (by simp [NegState.init]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv  3 (by decide) (by simp [NegState.init]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  have inv : NegInv true false w { NegState.init with mPC := fun _ => 1 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  obtain ⟨s, inv⟩ := advMeta inv  0 (by decide) (by simp [NegState.peBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advMeta inv  0 (by decide) (by simp; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  obtain ⟨s, inv⟩ := advPush0 inv 0 (by rfl)
  obtain ⟨s, inv⟩ := advMeta inv  0 (by decide) (by simp [NegState.gridBarCnt]; exact ⟨fun _ => by omega, fun _ => by omega⟩)
  have inv : NegInv true false w
      { NegState.init with mPC := fun r => if r = 0 then 4 else 1, pPC := fun r => if r = 0 then 1 else 0 } s :=
    negInv_eq (by congr 1 <;> (funext r; fin_cases r <;> rfl)) inv
  obtain ⟨s, inv⟩ := advMeta_sendAll inv 0 rfl
  have inv : NegInv true false w
      { NegState.init with mPC := fun r => if r = 0 then 12 else 1, pPC := fun r => if r = 0 then 1 else 0 } s :=
    negInv_eq (by congr 1; funext r; fin_cases r <;> rfl) inv
  -- Step 1: `metaCta 0` executes its idle segment at `pc = 12` → `mid` waiting on plain `.atomic .sys .acquire` wait
  let st12 : PlanStep := mkStep (metaCta 0) (.wait (.word (metaSigCell 0 0 0)) .ge 1 (.atomic .sys .acquire))
  have hst12 : (metaPlan true false negParams 0)[12]? = some st12 := rfl
  let mid : Config Nat :=
    { s with
      history := s.history ++ [.segment (metaCta 0) ∅ ∅]
      pc := Function.update s.pc (metaCta 0) (some (.waiting st12.emit [] (fun _ => 13))) }
  have hseg : step l s (.agent (metaCta 0)) mid := by
    have hs := step.segment (l := l) (s := s) (a := metaCta 0) (pc := 12) (seg := idleSeg (metaCta 0)) (mem := s.mem)
      (inv.pcM 0) (by simp [l, d3Launch, planOf, hst12, st12, mkStep]) rfl (by simp [idleSeg]) rfl
    simpa [mid, l, d3Launch, planOf, hst12, st12, mkStep, Next.cursor, idleSeg] using hs
  -- Step 2: deliver `splitPut 0 0` at `i = mid.history.length` → `afterDeliv`
  obtain ⟨o, ho, hown, htr, hvals⟩ := inv.hasMeta 0 0 0 (by decide) (by decide)
  simp only [↓reduceIte] at htr
  obtain ⟨pre, post, hpend⟩ := List.mem_iff_append.mp ho
  let bS : Bump := ⟨.word (metaSigCell 0 0 0), .add, 1, .shmem .release⟩
  have hcomp : o.transfer.completion = some bS := by rw [htr]; rfl
  have hcnt : mid.count? l.initialCount bS.counter = some 0 := by
    simp [mid, Machine.count?, bS, inv.memMetaSig, NegState.init]
  let afterDeliv : Config Nat :=
    { mid with
      mem := deliverMemory l.cells mid.toMachine o bS 0
      pending := pre ++ post
      history := mid.history ++ [.delivered o.owner o.transfer o.start] }
  have hdeliv : step l mid (.delivery o.start) afterDeliv := by
    refine step.deliver (by simpa [mid] using hpend) hcomp (fun _ => hcnt) ?_ ?_ ?_ ?_
    · intro prior hprior; rintro ⟨hnbi, _⟩
      have hmem : prior ∈ s.pending := by rw [hpend]; simp at hprior ⊢; rcases hprior with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
      rw [negInv_no_pending_blocking inv prior hmem] at hnbi; cases hnbi
    · intro p hp
      have hp' : p = metaSigCell 0 0 0 := Eq.symm (by simpa [bS] using hp)
      subst hp'; rw [htr]; simp [splitPut, metaSigCell, recvSplitsCell]
    · intro k q m hacc
      rw [hown]
      rw [htr] at hacc; simp [splitPut, Event.accesses, Bump.accesses] at hacc
      rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
        exact ⟨trivial, Or.inr (by simp [l, d3Launch, inSplitsCell, recvSplitsCell, metaSigCell, isSymm])⟩
    · intro k q m hacc other hother hq
      have hqCases : q = inSplitsCell 0 0 ∨ q = recvSplitsCell 0 0 ∨ q = metaSigCell 0 0 0 := by
        rw [htr] at hacc; simp [splitPut, Event.accesses, Bump.accesses] at hacc
        rcases hacc with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;> simp
      have hmem : other ∈ s.pending := by rw [hpend]; simp at hother ⊢; rcases hother with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
      have hne : other.transfer ≠ splitPut 0 0 := inv.uniqMeta pre o post 0 0 0 hpend (by simpa using htr) other hother
      rcases hqCases with rfl | rfl | rfl
      · rcases inv.pendAll other hmem with ⟨_, htr', _⟩ | ⟨_, hdst', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
        · rw [htr', negParams_dataPut_0_3] at hq; simp [inSplitsCell, relayCell] at hq
        · rw [hdst'] at hq; cases hq
        · rw [htr'] at hq; simp [splitPut, inSplitsCell, recvSplitsCell] at hq
        · rw [htr'] at hq; simp [offsetPut, inSplitsCell, recvOffsetsCell] at hq
      · rcases inv.pendAll other hmem with ⟨_, htr', _⟩ | ⟨_, hdst', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
        · rw [htr', negParams_dataPut_0_3] at hq; simp [recvSplitsCell, relayCell] at hq
        · rw [hdst'] at hq; cases hq
        · rw [htr'] at hq; simp [splitPut, recvSplitsCell] at hq
          have h1 : d1 = 0 := Fin.ext hq.1.symm; have h2 : s1 = 0 := Fin.ext hq.2.symm
          subst h1; subst h2; exact hne htr'
        · rw [htr'] at hq; simp [offsetPut, recvSplitsCell, recvOffsetsCell] at hq
      · rcases inv.pendAll other hmem with ⟨_, htr', _⟩ | ⟨_, hdst', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
        · rw [htr', negParams_dataPut_0_3] at hq; simp [metaSigCell, relayCell] at hq
        · rw [hdst'] at hq; cases hq
        · rw [htr'] at hq; simp [splitPut, metaSigCell, recvSplitsCell] at hq
        · rw [htr'] at hq; simp [offsetPut, metaSigCell, recvOffsetsCell] at hq
  -- Step 3: fire `metaCta 0`'s plain `.atomic .sys .acquire` wait at `i + 1` → `final`
  obtain ⟨schedAD, runAD⟩ := reachable_step (reachable_step inv.reach hseg) hdeliv
  have hmemMS : afterDeliv.mem.cell (metaSigCell 0 0 0) = .of .nat 1 := by
    have hEq : afterDeliv.mem = w.put (w.put s.mem (recvSplitsCell 0 0) (s.mem.cell (inSplitsCell 0 0))) (metaSigCell 0 0 0) (.of .nat 1) := by
      simp [afterDeliv, mid, deliverMemory, hvals, htr, splitPut, bumpMem, bS, SignalOp.apply, l, d3Launch]
    rw [hEq, w.read_same]
  have hnotInFlightMS : ¬ InFlight afterDeliv.trace (metaSigCell 0 0 0) := by
    intro hif
    obtain ⟨o', ho', hq⟩ := inFlight_implies_mem_pending runAD hif
    simp only [afterDeliv] at ho'
    have hmem : o' ∈ s.pending := by rw [hpend]; simp at ho' ⊢; rcases ho' with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
    rcases inv.pendAll o' hmem with ⟨_, htr', _⟩ | ⟨_, hdst', _⟩ | ⟨s1, d1, _, htr', _⟩ | ⟨s1, d1, _, htr', _⟩
    · rw [htr', negParams_dataPut_0_3] at hq; simp [metaSigCell, relayCell] at hq
    · rw [hdst'] at hq; cases hq
    · rw [htr'] at hq; simp [splitPut, metaSigCell, recvSplitsCell] at hq
    · rw [htr'] at hq; simp [offsetPut, metaSigCell, recvOffsetsCell] at hq
  have hordW : ¬ PendingFence afterDeliv.toMachine st12.emit := by
    rintro (⟨old, ho', _, _, _, _, _, hnbi, _⟩ | ⟨⟨_, _, hev⟩, _⟩)
    · simp only [afterDeliv] at ho'
      have hmem : old ∈ s.pending := by rw [hpend]; simp at ho' ⊢; rcases ho' with h | h; exact Or.inl h; exact Or.inr (Or.inr h)
      rw [negInv_no_pending_blocking inv old hmem] at hnbi; cases hnbi
    · simp [st12, mkStep] at hev
  let final : Config Nat :=
    { mem := afterDeliv.mem
      history := afterDeliv.history ++ [.issued (metaCta 0) st12.emit]
      pending := afterDeliv.pending
      pc := Function.update afterDeliv.pc (metaCta 0) (some (.ready 13)) }
  have hstepFire : step l afterDeliv (.agent (metaCta 0)) final :=
    step.fire (a := metaCta 0) (h := st12.emit) (t := []) (k := fun _ => 13)
      (by simp [afterDeliv, mid]) (by simp [st12, mkStep, agent_within_self])
      (.cons
        (by intro k q m hacc; simp [st12, mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact ⟨trivial, Or.inl rfl⟩)
        (by intro k q m hacc; simp [st12, mkStep, Event.accesses] at hacc
            rcases hacc with ⟨_, rfl, _⟩; exact hnotInFlightMS)
        hordW
        (Fire.wait (metaCta 0) (.word (metaSigCell 0 0 0)) .ge 1 (.atomic .sys .acquire) 1
          (by simp [Machine.count?, hmemMS]) (Nat.le_refl 1))
        (.nil _))
  obtain ⟨schedF, runF⟩ := reachable_step ⟨schedAD, runAD⟩ hstepFire
  let i := mid.history.length
  have hi : final.history[i]? = some (.delivered o.owner (splitPut 0 0) o.start) := by
    rw [← htr]; simp [final, afterDeliv, i, List.getElem?_append]
  have hj : final.history[i + 1]? = some (.issued (metaCta 0) st12.emit) := by
    have hlenAD : afterDeliv.history.length = i + 1 := by simp [afterDeliv, i]
    rw [show final.history = afterDeliv.history ++ [.issued (metaCta 0) st12.emit] from rfl]
    rw [List.getElem?_append_right (by omega), hlenAD, Nat.sub_self]; rfl
  refine ⟨schedF, final, runF, i, i + 1, .delivered o.owner (splitPut 0 0) o.start, .issued (metaCta 0) st12.emit,
    metaSigCell 0 0 0, .update, .load, .shmem .release, .atomic .sys .acquire, by omega, hi, hj, ?_, ?_, Or.inl rfl, ?_, ?_⟩
  · simp [Occurrence.access, Event.accesses, Bump.accesses, splitPut, SignalOp.kind]
  · simp [Occurrence.access, st12, mkStep, Event.accesses]
  · simp [Mode.AtomicFor]
  · exact not_hb_delivered_split_to_plain_wait hi hj

theorem original_plain_wait_not_drf (w : CellWrites) :
    ¬ DRF (d3Launch true false negParams w) negInit := by
  intro hdrf
  obtain ⟨sched, final, run, hrace⟩ := original_plain_wait_race w
  exact hdrf sched final run hrace

theorem original_plain_wait_not_implements_all (w : CellWrites) :
    ¬ ImplementsAll (d3Launch true false negParams w) negInit (Postcondition negParams negInit) := by
  intro himpl
  exact original_plain_wait_not_drf w himpl.1.2.1

/-! ## 6. Axiom and Trust-Assumption Audit -/

#axiomsClean original_no_quiet_stale_inflight_fault
#axiomsClean original_no_quiet_race
#axiomsClean original_no_quiet_not_drf
#axiomsClean original_no_quiet_not_implements_all
#axiomsClean original_plain_wait_race
#axiomsClean original_plain_wait_not_drf
#axiomsClean original_plain_wait_not_implements_all

#print_trust_assumptions original_no_quiet_stale_inflight_fault
#print_trust_assumptions original_no_quiet_race
#print_trust_assumptions original_no_quiet_not_drf
#print_trust_assumptions original_no_quiet_not_implements_all
#print_trust_assumptions original_plain_wait_race
#print_trust_assumptions original_plain_wait_not_drf
#print_trust_assumptions original_plain_wait_not_implements_all

end VeriTile.Bench.MoeAllToAllInterNode.OriginalRace
