import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Dist.Protocol.Basic
import VeriTile.Dist.Spec.MoE
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1.NotifyRepairContract
import bench.tilelang.deepep_v1_combine.Kernels
import bench.tilelang.deepep_v1_combine.Parametric
import Mathlib.Tactic.FinCases

/-! # DeepEP v1 Repaired K27 (`cached_notify_combine_main`) & Combined K25/K26→K27 `AfterNotify` Discharge (`#2599`)

Fully symbolic S4 contract (parametric in `numRanks`, `numTokens`, and arbitrary routing
`R : MoERouting numRanks numTokens`) for repaired K27 (`cached_notify_combine_main`,
`DC:25–71`, patched by `notify-combine-barrier-acquire.patch`) composed with the K25/K26
`send_head` writer (`DD:347–349`, `DD:616`, `DD:841`, proved in
`bench/tilelang/deepep_v1/NotifyRepairContract.lean`):

1. **Exact `#2607` `AfterNotify` interface:** defines `k27Sentinel := 2 ^ 25` (`DC:51`),
   `k27SendHead R s t d`, `CombineNotifyView`, `AfterNotifyCombine`, and S4 memory
   predicate `AfterNotifyCombineState` (with projection `AfterNotifyCombineState.toView`),
   and bridges directly to `#2607`'s merged `Parametric.AfterNotify` and
   `Parametric.parametricCombine_correct`.
2. **Symbolic backward-scan theorem (`DC:51–69`):** proves that for ANY `R : MoERouting n T`
   and ANY `send_head` table satisfying `PostDispatchSendHead R` (from K25/K26), K27's
   backward scan from `last_head := 2 ^ 25` produces `fun s t d => k27SendHead R s t d`.
3. **Repaired K27 S4 launch (`repairedK27Launch`):** zeroes combine `channel_head_idx`
   and `channel_tail_idx` (`DC:37–38`), executes the exact backward scan over `send_head`
   (`DC:51–69`), and synchronizes via repaired `T.barrier_blocks` (`DC:39` with exit mode
   `.atomic .sys .acquire`). Proves `repairedK27_correct` (`SoundLaunch`, `DRF`, `¬ Fault`,
   `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` against `AfterNotifyCombineState`
   and `AfterNotifyCombine`, plus `repairedK27_cross_rank_hb`). For every `0 < numRanks`,
   `repairedK27_barrier_matches_lower` proves that `repairedBarrierBlocksLower` in
   `NotifyRepairContract.lean` returns the exact `.bump`/`.wait` event pair emitted by
   `repairedK27Launch` at `DC:39` (the patch's per-thread acquire load and following
   `T.sync_threads()` are folded into one CTA-level acquire wait at A5(a) granularity; this
   folding is not proved and is part of the `#2610` source-link gap).
4. **Combined K25/K26 → Repaired K27 discharge (`k25_then_repairedK27_discharges_afterNotify`
   and `k25_then_repairedK27_parametricCombine_correct`):** composes `k25SendHeadLaunch`
   (which explicitly stores `pos R s d t` on routed tokens and `-1` on unrouted tokens) with
   `repairedK27Launch` from ANY initial state `σ₀` with `σ₀.numRanks = numRanks` (NO
   `PostDispatchSendHead` premise and NO `InitSendHeadNeg` premise; matches `torch.empty` at
   `DD:841`) to discharge `AfterNotifyCombine` and `#2607`'s `Parametric.AfterNotify`
   unconditionally.
5. **Three single-change negative controls:**
   - `neg_k27_droppedExitAcquire_no_cross_rank_hb` & `neg_k27_droppedExitAcquire_not_drf`:
     dropping `T.barrier_blocks` exit acquire to `.plain` loses cross-rank `HB` and breaks
     cross-rank `DRF` (`¬ DRF`) on `k27PeerProbeLaunch`. Note that
     `neg_k27_droppedExitAcquire_not_drf` is proved on `k27PeerProbeLaunch`, which appends a
     post-barrier peer load not present in K27 itself (representing the consumer in the next
     kernel); without that probe harness, K27 touches only own-rank cells, so within isolated
     K27 the barrier-exit repair matters only through that consumer harness (in contrast to
     K23's `neg_k23_droppedExitAcquire_not_drf`, whose post-`DD:70` read `readPrefix` is a
     real source read).
   - `neg_k27_without_k25_fails_afterNotify`: omitting K25/K26 `send_head` writes
     (starting K27 from all-`-1` `send_head`) fails `k27SendHead` on every routed token,
     formally showing that repaired K27 alone cannot discharge `AfterNotify`;
   - `neg_k27_droppedBackwardScan_fails_afterNotify`: dropping the backward scan
     (`runBackwardScan := false`) fails `k27SendHead` on unrouted tokens.

## Fixed in this model & modelling deviations from pinned source
- **Single-channel geometry (`num_sms = 2`):** one channel (`channel = 0`), with one CTA
  per rank (`notifyAgent r := .cta ⟨r.val, [0]⟩`, `gridRank _ := 1`) for K27 and per-peer
  warp groups (`sendHeadGroup s d`) for K25/K26 `send_head`.
- **Backward-scan CTA placement deviation (`DC:34–69`):** in pinned `combine.py` (`DC:34–69`),
  only CTA `bx == 0` clears `channel_head_idx`/`channel_tail_idx` and executes
  `T.barrier_blocks` (`DC:39`), while the backward scan (`DC:51–69`) runs in CTAs
  `bx = 1..num_channels` which never wait on `DC:39`. In `k27Next`, the backward scan is
  moved into `notifyAgent r` (CTA 0) and placed **before** `DC:39`, so the barrier orders
  the scan's `send_head` writes (which the source does not do).
- **`DC:56` `nc=True` load modelling (W1):** `DC:56` `T.ld(send_head[token_idx, rank_id], current_head, nc=True)`
  is modelled as a `.plain` load (W1).
- **Singleton S4 event steps:** every transition emits one S4 event (`t = []`) on
  `idleSegment a`, with `reach := .global` and zero asynchronous `Transfer`s (zero
  `CountingEdge`s; cross-rank barrier ordering uses `RoundEdge` exclusively).
- **Barrier counter abstraction:** `T.barrier_blocks` (`DC:39`) is modeled on rendezvous
  counter `.rendezvous 2` (`4 * 0 + 2`) with threshold `1 * numRanks`; `T.sync_blocks`
  (`DC:36`) carries no ordering and is not relied on.
- **Unbounded integer/natural cell carriers:** `Nat` cells hold zeroed `channel_head_idx`
  and `channel_tail_idx`; `Int` cells hold `send_head` entries.

## Repaired source patch & no proved link to pinned source / `#2610`
- Explicit unified diff against pinned `9ba8a605`:
  `bench/tilelang/deepep_v1_combine/notify-combine-barrier-acquire.patch`
  (SHA-256 `de9af494b1dee71e0e11e6c257fc3fa443d7bd38689cf2633f07c210b86014ca`;
  patched `intranode/combine.py` SHA-256
  `53431e616b5a1afb48890b16d94600d16870bf4496770eb5d80c62bf87a9dd15`),
  verified by `bench/tilelang/deepep_v1_combine/check_sources.py`.
- TileScale front-end admission (`#1606`) is owner-deferred, and there is **no proved
  translation link (`#2610`)** from the pinned Python source
  `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`
  (`examples/distributed/deepseek_deepep/intranode/combine.py`, `DC:25–71`, and
  `intranode/dispatch.py`, `DD:347–349`, `DD:616`, `DD:841`, or the patched variants) to the
  hand-written Lean launches in this file.
- Unrepaired K27 at `9ba8a605` remains a stated boundary under E-TS19; the positive
  theorems in this module apply to the **repaired** variant with an explicit system-scope
  acquire after `T.barrier_blocks` exit. -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.NotifyCombineContract

open VeriTile.Dist
open VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
open scoped BigOperators

/-! ## 1. Exact `#2607` `AfterNotify` Definitions & Symbolic Backward-Scan Theorem -/

/-- K27 backward-scan initial sentinel (`DC:51`: `1 << 25`). -/
def k27Sentinel : Nat := 2 ^ 25

/-- Exact `#2607` post-K27 `send_head` specification (`DC:51–69`):
- routed token (`d ∈ R.dest s t`): non-negative stream index `(pos R s d t.val : Int)`;
- unrouted token with a later routed token (`pos R s d (t.val + 1) < count R s d`):
  `-(pos R s d t.val : Int) - 1`;
- unrouted token with no later routed token: `-(k27Sentinel : Int) - 1`. -/
def k27SendHead {n T : Nat} (R : MoERouting n T) (s : Fin n) (t : Fin T) (d : Fin n) : Int :=
  if d ∈ R.dest s t then (pos R s d t.val : Int)
  else if pos R s d (t.val + 1) < count R s d then -(pos R s d t.val : Int) - 1
  else -(k27Sentinel : Int) - 1

/-- Abstract combine-notify state view matching PR `#2607`'s `AfterNotify` fields verbatim. -/
structure CombineNotifyView (n T : Nat) where
  head : Fin n × Fin n → Nat
  tail : Fin n × Fin n → Nat
  sendHead : Fin n → Fin T → Fin n → Int

/-- Exact `#2607` `AfterNotify` predicate on `CombineNotifyView`. -/
def AfterNotifyCombine {n T : Nat} (R : MoERouting n T) (st : CombineNotifyView n T) : Prop :=
  (∀ c, st.head c = 0) ∧
  (∀ c, st.tail c = 0) ∧
  st.sendHead = fun s t d => k27SendHead R s t d

/-- Project a `CombineNotifyView` out of an S4 `DistState`. -/
def combineNotifyViewOfState (numRanks numTokens : Nat) (σ : DistState) :
    CombineNotifyView numRanks numTokens where
  head c := ((σ.cell (headAddr c.1.val c.2.val)).readAs .nat).getD 0
  tail c := ((σ.cell (tailAddr c.1.val c.2.val)).readAs .nat).getD 0
  sendHead s t d := ((σ.cell (sendHeadAddr numRanks s.val t.val d.val)).readAs .int).getD 0

/-- S4 memory predicate for `AfterNotifyCombine`: `numRanks`, zeroed `headAddr`/`tailAddr`,
and `sendHeadAddr` holding `.of .int (k27SendHead R s t d)`. -/
def AfterNotifyCombineState (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ : DistState) : Prop :=
  σ.numRanks = numRanks ∧
  (∀ s d : Fin numRanks,
    σ.cell (headAddr s.val d.val) = .of .nat 0 ∧
    σ.cell (tailAddr s.val d.val) = .of .nat 0) ∧
  (∀ (s : Fin numRanks) (t : Fin numTokens) (d : Fin numRanks),
    σ.cell (sendHeadAddr numRanks s.val t.val d.val) = .of .int (k27SendHead R s t d))

theorem AfterNotifyCombineState.toView {numRanks numTokens : Nat}
    {R : MoERouting numRanks numTokens} {σ : DistState}
    (h : AfterNotifyCombineState numRanks numTokens R σ) :
    AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens σ) := by
  refine ⟨fun ⟨s, d⟩ => ?_, fun ⟨s, d⟩ => ?_, ?_⟩
  · simp [combineNotifyViewOfState, (h.2.1 s d).1]
  · simp [combineNotifyViewOfState, (h.2.1 s d).2]
  · funext s t d
    simp [combineNotifyViewOfState, h.2.2 s t d]

/-- Key backward-scan loop invariant (`DC:51–69`): after scanning tokens `T - 1` down to `k`
(so `k` tokens `0 .. k - 1` remain), `last_head` equals `pos R s d k` if another routed token
exists at `≥ k`, else `k27Sentinel`. -/
def expectedLastHead {n T : Nat} (R : MoERouting n T) (s d : Fin n) (k : Nat) : Nat :=
  if pos R s d k < count R s d then pos R s d k else k27Sentinel

theorem expectedLastHead_end {n T : Nat} (R : MoERouting n T) (s d : Fin n) :
    expectedLastHead R s d T = k27Sentinel := by
  simp [expectedLastHead, count]

theorem expectedLastHead_step_mem {n T : Nat} (R : MoERouting n T) (s d : Fin n)
    (t : Fin T) (hmem : d ∈ R.dest s t) :
    expectedLastHead R s d t.val = pos R s d t.val := by
  have h1 : pos R s d (t.val + 1) = pos R s d t.val + 1 := pos_succ_of_mem R s d t hmem
  have h2 : pos R s d (t.val + 1) ≤ count R s d := pos_le_count R s d (t.val + 1)
  simp [expectedLastHead, show pos R s d t.val < count R s d by omega]

theorem expectedLastHead_step_not_mem {n T : Nat} (R : MoERouting n T) (s d : Fin n)
    (t : Fin T) (hnd : d ∉ R.dest s t) :
    expectedLastHead R s d t.val = expectedLastHead R s d (t.val + 1) := by
  simp [expectedLastHead, pos_succ_of_not_mem R s d t hnd]

theorem k27SendHead_eq_neg_expectedLastHead {n T : Nat} (R : MoERouting n T) (s d : Fin n)
    (t : Fin T) (hnd : d ∉ R.dest s t) :
    k27SendHead R s t d = -(expectedLastHead R s d (t.val + 1) : Int) - 1 := by
  unfold k27SendHead expectedLastHead
  rw [pos_succ_of_not_mem R s d t hnd]
  simp only [hnd, ite_false]
  split_ifs <;> rfl

/-- Pure K27 backward scan (`DC:51–69`) for rank `s` and peer `d`: runs `k` backward steps
visiting `t = T - 1` down to `T - k`, returning `(last_head, sh)`. -/
def k27BackwardScanAux {T : Nat} (sh₀ : Fin T → Int) :
    (rem : Nat) → (hrem : rem ≤ T) → Nat × (Fin T → Int)
  | rem, hrem =>
    let rec go : Nat → Nat → (Fin T → Int) → Nat × (Fin T → Int)
      | 0, lh, sh => (lh, sh)
      | k + 1, lh, sh =>
        if hk : k < T then
          let tok : Fin T := ⟨k, hk⟩
          let v := sh tok
          if 0 ≤ v then
            go k v.toNat sh
          else
            go k lh (Function.update sh tok (-(lh : Int) - 1))
        else
          go k lh sh
    go rem k27Sentinel sh₀

/-- Full pure K27 backward scan over all `T` tokens (`DC:51–69`). -/
def k27BackwardScan {n T : Nat} (sh₀ : Fin n → Fin T → Fin n → Int)
    (s : Fin n) (t : Fin T) (d : Fin n) : Int :=
  (k27BackwardScanAux (fun t' => sh₀ s t' d) T (Nat.le_refl T)).2 t

private theorem k27BackwardScanAux_go_spec {n T : Nat} (R : MoERouting n T) (s d : Fin n) :
    ∀ (k : Nat) (hk : k ≤ T) (sh : Fin T → Int),
      (∀ t : Fin T, t.val < k →
        (d ∈ R.dest s t → sh t = (pos R s d t.val : Int)) ∧
        (d ∉ R.dest s t → sh t < 0)) →
      (∀ t : Fin T, k ≤ t.val → sh t = k27SendHead R s t d) →
      ∀ t : Fin T,
        (k27BackwardScanAux.go k (expectedLastHead R s d k) sh).2 t = k27SendHead R s t d := by
  intro k
  induction k with
  | zero =>
    intro _ sh _ hdone t
    simp only [k27BackwardScanAux.go]
    exact hdone t (Nat.zero_le _)
  | succ k ih =>
    intro hk sh hpre hdone t
    have hk_lt : k < T := by omega
    let tok : Fin T := ⟨k, hk_lt⟩
    simp only [k27BackwardScanAux.go, hk_lt, dite_true]
    by_cases hmem : d ∈ R.dest s tok
    · have hv : sh tok = (pos R s d k : Int) := (hpre tok (Nat.lt_succ_self k)).1 hmem
      have hge0 : (0 : Int) ≤ sh tok := by rw [hv]; exact Int.natCast_nonneg _
      change (if 0 ≤ sh tok then k27BackwardScanAux.go k (sh tok).toNat sh
        else k27BackwardScanAux.go k (expectedLastHead R s d (k + 1))
          (Function.update sh tok (-(expectedLastHead R s d (k + 1) : Int) - 1))).2 t = _
      rw [if_pos hge0]
      have htonat : (sh tok).toNat = pos R s d k := by rw [hv]; rfl
      rw [htonat, ← expectedLastHead_step_mem R s d tok hmem]
      apply ih (by omega) sh (fun t' hlt => hpre t' (by omega))
      intro t' hge
      by_cases heq : t'.val = k
      · have : t' = tok := Fin.ext heq; subst this
        rw [hv]; simp [k27SendHead, hmem, tok]
      · exact hdone t' (by omega)
    · have hv : sh tok < 0 := (hpre tok (Nat.lt_succ_self k)).2 hmem
      have hnotge0 : ¬ (0 : Int) ≤ sh tok := by omega
      change (if 0 ≤ sh tok then k27BackwardScanAux.go k (sh tok).toNat sh
        else k27BackwardScanAux.go k (expectedLastHead R s d (k + 1))
          (Function.update sh tok (-(expectedLastHead R s d (k + 1) : Int) - 1))).2 t = _
      rw [if_neg hnotge0]
      have hstep : expectedLastHead R s d k = expectedLastHead R s d (k + 1) :=
        expectedLastHead_step_not_mem R s d tok hmem
      rw [← hstep]
      apply ih (by omega) (Function.update sh tok (-(expectedLastHead R s d k : Int) - 1))
      · intro t' hlt
        have hne : t' ≠ tok := fun e => by rw [e] at hlt; simp [tok] at hlt
        rw [Function.update_of_ne hne]
        exact hpre t' (by omega)
      · intro t' hge
        by_cases heq : t'.val = k
        · have : t' = tok := Fin.ext heq; subst this
          simp only [Function.update_self, hstep]
          exact (k27SendHead_eq_neg_expectedLastHead R s d tok hmem).symm
        · have hne : t' ≠ tok := fun e => heq (congrArg Fin.val e)
          rw [Function.update_of_ne hne]
          exact hdone t' (by omega)

/-- **Symbolic backward-scan theorem (`DC:51–69`):** for ANY `R : MoERouting n T` and ANY
`sh₀` satisfying `PostDispatchSendHead R`, K27's backward scan produces `k27SendHead R`! -/
theorem k27BackwardScan_correct {n T : Nat} (R : MoERouting n T)
    (sh₀ : Fin n → Fin T → Fin n → Int) (hpost : PostDispatchSendHead R sh₀) :
    k27BackwardScan sh₀ = fun s t d => k27SendHead R s t d := by
  funext s t d
  unfold k27BackwardScan k27BackwardScanAux
  rw [← expectedLastHead_end R s d]
  exact k27BackwardScanAux_go_spec R s d T (Nat.le_refl T) (fun t' => sh₀ s t' d)
    (fun t' _ => hpost s t' d) (fun t' hge => absurd hge (by omega)) t

/-- Pure end-to-end composition: K25/K26 `k25SendHeadPass` from ANY initial `send_head` table
`sh₀` (no negative-init premise), followed by K27 `k27BackwardScan`, produces `k27SendHead R`
with no `PostDispatchSendHead` premise! -/
theorem k25_then_k27_pure_exact {n T : Nat} (R : MoERouting n T)
    (sh₀ : Fin n → Fin T → Fin n → Int) :
    k27BackwardScan (fun s t d => (k25SendHeadPass R s d (fun t' => sh₀ s t' d) T).2 t) =
      fun s t d => k27SendHead R s t d :=
  k27BackwardScan_correct R _ (k25SendHeadPass_postDispatch R sh₀).2

/-! ## 2. Repaired K27 S4 Launch (`cached_notify_combine_main`, `DC:25–71`) -/

/-- Protocol variant for K27 (`cached_notify_combine_main`, `DC:25–71`). -/
structure K27Variant where
  /-- Exit wait mode of `T.barrier_blocks` (`DC:39`):
  `.atomic .sys .acquire` (repaired E-TS19) vs `.plain` (unrepaired). -/
  barrierExitMode : Mode := .atomic .sys .acquire
  /-- Whether K27 executes the `DC:51–69` backward scan (`false` is negative control 3). -/
  runBackwardScan : Bool := Bool.true
  /-- Symmetric heap accessibility across ranks. -/
  symmetric : Bool := Bool.true
  deriving DecidableEq, Repr

def repairedK27Variant : K27Variant := {}
def unrepairedK27BarrierVariant : K27Variant := { barrierExitMode := .plain }
def droppedBackwardScanVariant : K27Variant := { runBackwardScan := Bool.false }

/-- Program counter for K27 (`cached_notify_combine_main`, `DC:25–71`).
Each rank `r` zeroes its local combine `headAddr s r` and `tailAddr s r` (`s = 0..numRanks-1`),
then (when `v.runBackwardScan = true`) scans `sendHeadAddr numRanks r t d` backward for each
`d = 0..numRanks-1` and `t = numTokens - 1` down to `0` (`DC:51–69`), then executes
`T.barrier_blocks` (`DC:39`), and optionally (`withPeerProbe = true`) performs a post-barrier
peer read of `headAddr r ((r + 1) % numRanks)`. -/
inductive K27PC where
  | zeroCtrl (s : Nat) (isTail : Bool)
  | scanLoad (d : Nat) (rem : Nat) (lastHead : Nat)
  | scanStore (d : Nat) (rem : Nat) (lastHead : Nat)
  | barrierArrive
  | barrierWait
  | peerProbe
  | done
  deriving DecidableEq

/-- Transition function of `notifyAgent r` in K27 (`DC:25–71`). -/
def k27Next (numRanks numTokens : Nat) (v : K27Variant) (withPeerProbe : Bool)
    (r : Fin numRanks) : K27PC → Next K27PC
  | .zeroCtrl s isTail =>
    let addr := if isTail then tailAddr s r.val else headAddr s r.val
    .emitGroup
      ⟨notifyAgent r, .access .store addr .plain, .store (.of .nat 0)⟩ []
      (fun _ =>
        if !isTail then .zeroCtrl s Bool.true
        else if s + 1 < numRanks then .zeroCtrl (s + 1) Bool.false
        else if v.runBackwardScan && 0 < numTokens then .scanLoad 0 numTokens k27Sentinel
        else .barrierArrive)
  | .scanLoad d rem lastHead =>
    match rem with
    | 0 => .finish
    | k + 1 =>
      .emitGroup
        ⟨notifyAgent r, .access .load (sendHeadAddr numRanks r.val k d) .plain, .noValue⟩ []
        (fun res =>
          let val : Int :=
            match res with
            | [some cell] => (cell.readAs .int).getD (-1)
            | _ => -1
          if 0 ≤ val then
            if k > 0 then .scanLoad d k val.toNat
            else if d + 1 < numRanks then .scanLoad (d + 1) numTokens k27Sentinel
            else .barrierArrive
          else
            .scanStore d k lastHead)
  | .scanStore d k lastHead =>
    .emitGroup
      ⟨notifyAgent r, .access .store (sendHeadAddr numRanks r.val k d) .plain,
        .store (.of .int (-(lastHead : Int) - 1))⟩ []
      (fun _ =>
        if k > 0 then .scanLoad d k lastHead
        else if d + 1 < numRanks then .scanLoad (d + 1) numTokens k27Sentinel
        else .barrierArrive)
  | .barrierArrive =>
    .emitGroup
      ⟨notifyAgent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩ []
      (fun _ => .barrierWait)
  | .barrierWait =>
    .emitGroup
      ⟨notifyAgent r, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode, .noValue⟩ []
      (fun _ => if withPeerProbe then .peerProbe else .done)
  | .peerProbe =>
    .emitGroup
      ⟨notifyAgent r, .access .load (headAddr r.val ((r.val + 1) % numRanks)) .plain, .noValue⟩ []
      (fun _ => .done)
  | .done => .finish

/-- Sound S4 launch for K27 (`withPeerProbe = false`) and its post-barrier peer-probe
harness (`withPeerProbe = true`). -/
def k27Launch (numRanks numTokens : Nat) (v : K27Variant := repairedK27Variant)
    (withPeerProbe : Bool := Bool.false) : Launch K27PC where
  program a :=
    ⟨fun _ => idleSegment a,
     fun pc _ =>
       match notifyRank? numRanks a with
       | some r => k27Next numRanks numTokens v withPeerProbe r pc
       | none => .finish⟩
  start a := if (notifyRank? numRanks a).isSome then some (.zeroCtrl 0 Bool.false) else none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = notifyBarrierCounter then some (notifyRoster numRanks) else none
  cells := notifyCellWrites

/-- Exact repaired K27 (`cached_notify_combine_main`, `DC:25–71`) S4 launch. -/
abbrev repairedK27Launch (numRanks numTokens : Nat) (v : K27Variant := repairedK27Variant) :
    Launch K27PC :=
  k27Launch numRanks numTokens v Bool.false

/-- K27 + post-barrier peer observation harness for cross-rank `DRF` / `¬ DRF` controls. -/
abbrev k27PeerProbeLaunch (numRanks numTokens : Nat) (v : K27Variant := repairedK27Variant) :
    Launch K27PC :=
  k27Launch numRanks numTokens v Bool.true

theorem k27_singleton (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool) :
    SingletonLaunch (k27Launch numRanks numTokens v wp) where
  seg _ _ := rfl
  next_indep _ _ _ _ := rfl
  singleton a pc _ h t k hnx := by
    simp only [k27Launch] at hnx
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hnx
    | some r =>
      have ha := (notifyRank?_eq_some_iff).mp hr
      simp only [hr] at hnx
      cases pc with
      | scanLoad d rem lh =>
        cases rem with
        | zero => simp [k27Next] at hnx
        | succ k' => simp only [k27Next] at hnx; cases hnx; exact ⟨ha.symm, rfl, fun _ hc => by cases hc⟩
      | done => simp [k27Next] at hnx
      | _ => simp only [k27Next] at hnx; cases hnx; exact ⟨ha.symm, rfl, fun _ hc => by cases hc⟩
  grid a c hstart hcta := by
    simp only [k27Launch] at hstart ⊢
    cases hr : notifyRank? numRanks a with
    | none => simp [hr] at hstart
    | some r =>
      have ha := (notifyRank?_eq_some_iff).mp hr
      rw [ha, notifyAgent, Agent.cta?] at hcta; cases hcta; rfl
  cells_eq := rfl

private theorem k27_noCompEmit (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool) :
    ∀ a pc σ h t k, (k27Launch numRanks numTokens v wp |>.program a).next pc σ = .emitGroup h t k →
      ∀ tr, h.event ≠ .complete tr := by
  intro a pc _ h t k hnx tr
  simp only [k27Launch] at hnx
  cases hr : notifyRank? numRanks a with
  | none => simp [hr] at hnx
  | some r =>
    simp only [hr] at hnx
    cases pc with
    | scanLoad d rem lh =>
      cases rem with
      | zero => simp [k27Next] at hnx
      | succ k' => simp only [k27Next] at hnx; cases hnx; intro hc; cases hc
    | done => simp [k27Next] at hnx
    | _ => simp only [k27Next] at hnx; cases hnx; intro hc; cases hc

/-- Monotone step index of a K27 PC (0 .. `2 * numRanks + 2 * numRanks * numTokens + 3`). -/
def k27Idx (numRanks numTokens : Nat) : K27PC → Nat
  | .zeroCtrl s isTail => 2 * s + (if isTail then 1 else 0)
  | .scanLoad d rem _ => 2 * numRanks + d * (2 * numTokens) + 2 * (numTokens - rem)
  | .scanStore d k _ => 2 * numRanks + d * (2 * numTokens) + 2 * (numTokens - (k + 1)) + 1
  | .barrierArrive => 2 * numRanks + numRanks * (2 * numTokens)
  | .barrierWait => 2 * numRanks + numRanks * (2 * numTokens) + 1
  | .peerProbe => 2 * numRanks + numRanks * (2 * numTokens) + 2
  | .done => 2 * numRanks + numRanks * (2 * numTokens) + 3

def k27BarStage : K27PC → Nat
  | .zeroCtrl _ _ | .scanLoad _ _ _ | .scanStore _ _ _ | .barrierArrive => 0
  | .barrierWait => 1
  | .peerProbe | .done => 2

def k27PCValid (numRanks numTokens : Nat) : K27PC → Prop
  | .zeroCtrl s _ => s < numRanks
  | .scanLoad d rem _ => d < numRanks ∧ 0 < rem ∧ rem ≤ numTokens
  | .scanStore d k _ => d < numRanks ∧ k < numTokens
  | _ => True

def k27CursorPC (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool)
    (r : Fin numRanks) (c : Option (Cursor K27PC)) : Option K27PC → Prop
  | some pc =>
    k27PCValid numRanks numTokens pc ∧
      (c = some (.ready pc) ∨
        ∃ h k, k27Next numRanks numTokens v wp r pc = .emitGroup h [] k ∧ c = some (.waiting h [] k))
  | none => c = none

private theorem headAddr_ne_tailAddr (s₁ d₁ s₂ d₂ : Nat) : headAddr s₁ d₁ ≠ tailAddr s₂ d₂ :=
  fun h => by have := (ctrlAddr_inj (slot₁ := ⟨2, by decide⟩) (slot₂ := ⟨3, by decide⟩) h).2.2; simp at this

private theorem headAddr_ne_sendHeadAddr (n s₁ d₁ s₂ t₂ d₂ : Nat) :
    headAddr s₁ d₁ ≠ sendHeadAddr n s₂ t₂ d₂ :=
  ctrlAddr_ne_sendHeadAddr n s₁ d₁ s₂ t₂ d₂ ⟨2, by decide⟩

private theorem tailAddr_ne_sendHeadAddr (n s₁ d₁ s₂ t₂ d₂ : Nat) :
    tailAddr s₁ d₁ ≠ sendHeadAddr n s₂ t₂ d₂ :=
  ctrlAddr_ne_sendHeadAddr n s₁ d₁ s₂ t₂ d₂ ⟨3, by decide⟩

private theorem headAddr_inj {s₁ d₁ s₂ d₂ : Nat} (h : headAddr s₁ d₁ = headAddr s₂ d₂) :
    s₁ = s₂ ∧ d₁ = d₂ :=
  let ⟨h1, h2, _⟩ := ctrlAddr_inj (slot₁ := ⟨2, by decide⟩) (slot₂ := ⟨2, by decide⟩) h
  ⟨h1, h2⟩

private theorem tailAddr_inj {s₁ d₁ s₂ d₂ : Nat} (h : tailAddr s₁ d₁ = tailAddr s₂ d₂) :
    s₁ = s₂ ∧ d₁ = d₂ :=
  let ⟨h1, h2, _⟩ := ctrlAddr_inj (slot₁ := ⟨3, by decide⟩) (slot₂ := ⟨3, by decide⟩) h
  ⟨h1, h2⟩

private theorem k27_cursorPC_unique {numRanks numTokens : Nat} {v : K27Variant} {wp : Bool}
    {r : Fin numRanks} {c : Option (Cursor K27PC)} {opc₁ opc₂ : Option K27PC}
    (h1 : k27CursorPC numRanks numTokens v wp r c opc₁)
    (h2 : k27CursorPC numRanks numTokens v wp r c opc₂) : opc₁ = opc₂ := by
  cases opc₁ with
  | none =>
    cases opc₂ with
    | none => rfl
    | some _ => obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := h2 <;> rw [h1] at * <;> cases ‹_›
  | some pc₁ =>
    cases opc₂ with
    | none => obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := h1 <;> rw [h2] at * <;> cases ‹_›
    | some pc₂ =>
      congr 1
      obtain ⟨hv1, hr1 | ⟨h1', k1', hnx1, hw1⟩⟩ := h1 <;>
        obtain ⟨hv2, hr2 | ⟨h2', k2', hnx2, hw2⟩⟩ := h2
      · rw [hr1] at hr2; cases hr2; rfl
      · rw [hr1] at hw2; cases hw2
      · rw [hw1] at hr2; cases hr2
      · rw [hw1] at hw2; simp only [Option.some.injEq, Cursor.waiting.injEq] at hw2
        obtain ⟨rfl, -, rfl⟩ := hw2
        have hnx : k27Next numRanks numTokens v wp r pc₁ = k27Next numRanks numTokens v wp r pc₂ :=
          hnx1.trans hnx2.symm
        cases pc₁ with
        | zeroCtrl s1 b1 =>
          cases pc₂ with
          | zeroCtrl s2 b2 =>
            cases b1 <;> cases b2 <;>
              simp only [k27Next, Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
                Bool.false_eq_true, ite_true, ite_false, true_and, and_true] at hnx
            · exact congrArg (K27PC.zeroCtrl · Bool.false) (headAddr_inj hnx.1).1
            · exact absurd hnx.1 (headAddr_ne_tailAddr _ _ _ _)
            · exact absurd hnx.1 (headAddr_ne_tailAddr _ _ _ _).symm
            · exact congrArg (K27PC.zeroCtrl · Bool.true) (tailAddr_inj hnx.1).1
          | scanLoad d2 rem2 lh2 =>
            cases rem2 with
            | zero => simp [k27PCValid] at hv2
            | succ _ => simp [k27Next] at hnx
          | scanStore d2 k2 lh2 =>
            cases b1 <;>
              simp only [k27Next, Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
                Bool.false_eq_true, ite_true, ite_false, true_and, and_true] at hnx
            · exact absurd hnx.1.1 (headAddr_ne_sendHeadAddr _ _ _ _ _ _)
            · exact absurd hnx.1.1 (tailAddr_ne_sendHeadAddr _ _ _ _ _ _)
          | barrierArrive => simp [k27Next] at hnx
          | barrierWait => simp [k27Next] at hnx
          | peerProbe => simp [k27Next] at hnx
          | done => simp [k27Next] at hnx
        | scanLoad d1 rem1 lh1 =>
          cases rem1 with
          | zero => simp [k27PCValid] at hv1
          | succ k1 =>
            cases pc₂ with
            | zeroCtrl _ _ => simp [k27Next] at hnx
            | scanLoad d2 rem2 lh2 =>
              cases rem2 with
              | zero => simp [k27PCValid] at hv2
              | succ k2 =>
                simp only [k27PCValid] at hv1 hv2
                simp only [k27Next, Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
                  true_and, and_true] at hnx
                obtain ⟨haddr, hk⟩ := hnx
                obtain ⟨-, hk_eq, hd_eq⟩ := sendHeadAddr_inj hv1.1 hv2.1 haddr
                subst hk_eq; subst hd_eq
                have hneg := congrFun hk [some (.of .int (-1))]
                simp at hneg; subst hneg; rfl
            | scanStore _ _ _ => simp [k27Next] at hnx
            | barrierArrive => simp [k27Next] at hnx
            | barrierWait => simp [k27Next] at hnx
            | peerProbe =>
              simp only [k27Next, Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
                true_and, and_true] at hnx
              exact absurd hnx.1 (headAddr_ne_sendHeadAddr _ _ _ _ _ _).symm
            | done => simp [k27Next] at hnx
        | scanStore d1 k1 lh1 =>
          cases pc₂ with
          | zeroCtrl _ b2 =>
            cases b2 <;>
              simp only [k27Next, Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
                Bool.false_eq_true, ite_true, ite_false, true_and, and_true] at hnx
            · exact absurd hnx.1.1 (headAddr_ne_sendHeadAddr _ _ _ _ _ _).symm
            · exact absurd hnx.1.1 (tailAddr_ne_sendHeadAddr _ _ _ _ _ _).symm
          | scanLoad _ rem2 _ =>
            cases rem2 with
            | zero => simp [k27PCValid] at hv2
            | succ _ => simp [k27Next] at hnx
          | scanStore d2 k2 lh2 =>
            simp only [k27PCValid] at hv1 hv2
            simp only [k27Next, Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
              AccessValue.store.injEq, MemCell.of, Sigma.mk.injEq, heq_eq_eq, true_and, and_true] at hnx
            obtain ⟨⟨haddr, hval⟩, -⟩ := hnx
            obtain ⟨-, hk_eq, hd_eq⟩ := sendHeadAddr_inj hv1.1 hv2.1 haddr
            change (-(lh1 : Int) - 1) = (-(lh2 : Int) - 1) at hval
            have hlh : lh1 = lh2 := by omega
            subst hk_eq; subst hd_eq; subst hlh; rfl
          | barrierArrive => simp [k27Next] at hnx
          | barrierWait => simp [k27Next] at hnx
          | peerProbe => simp [k27Next] at hnx
          | done => simp [k27Next] at hnx
        | barrierArrive =>
          cases pc₂ with
          | barrierArrive => rfl
          | scanLoad _ rem2 _ => cases rem2 <;> simp [k27Next] at hnx
          | _ => simp [k27Next] at hnx
        | barrierWait =>
          cases pc₂ with
          | barrierWait => rfl
          | scanLoad _ rem2 _ => cases rem2 <;> simp [k27Next] at hnx
          | _ => simp [k27Next] at hnx
        | peerProbe =>
          cases pc₂ with
          | peerProbe => rfl
          | scanLoad _ rem2 _ =>
            cases rem2 with
            | zero => simp [k27PCValid] at hv2
            | succ _ =>
              simp only [k27Next, Next.emitGroup.injEq, Emission.mk.injEq, Event.access.injEq,
                true_and, and_true] at hnx
              exact absurd hnx.1 (headAddr_ne_sendHeadAddr _ _ _ _ _ _)
          | _ => simp [k27Next] at hnx
        | done => simp [k27Next] at hnx1

/-- Structural, barrier, and access invariant for K27 (holds for ALL `v : K27Variant` and `wp`,
independent of initial memory!). -/
def K27StructInv (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool) (f : Config K27PC) : Prop :=
  (∀ a, notifyRank? numRanks a = none → f.pc a = none) ∧
  (∀ x ∈ f.trace, ∃ r : Fin numRanks, x.1 = notifyAgent r) ∧
  (∀ x ∈ f.trace,
    (∀ b, x.2.bump? = some b → b.counter.IsBarrier →
      b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩) ∧
    (∀ c cmp n m, x.2 = .wait c cmp n m →
      c = notifyBarrierCounter ∧ cmp = .ge ∧ m = v.barrierExitMode) ∧
    (∀ c m, x.2.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
    (∀ b, x.2.bump? = some b → b.counter.IsBarrier)) ∧
  (∀ r : Fin numRanks, ∃ opc : Option K27PC,
    k27CursorPC numRanks numTokens v wp r (f.pc (notifyAgent r)) opc ∧
    barrierTraceOf (notifyAgent r) f.trace =
      expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r)
        (match opc with | some pc => k27BarStage pc | none => 2)) ∧
  (∀ r : Fin numRanks,
    (∀ s isTail, k27CursorPC numRanks numTokens v wp r (f.pc (notifyAgent r)) (some (.zeroCtrl s isTail)) →
      ∀ s' : Fin numRanks,
        (s'.val < s → f.mem.cell (headAddr s'.val r.val) = .of .nat 0 ∧ f.mem.cell (tailAddr s'.val r.val) = .of .nat 0) ∧
        (s'.val = s → isTail = Bool.true → f.mem.cell (headAddr s'.val r.val) = .of .nat 0)) ∧
    (∀ pc, k27CursorPC numRanks numTokens v wp r (f.pc (notifyAgent r)) (some pc) →
      2 * numRanks ≤ k27Idx numRanks numTokens pc →
      ∀ s' : Fin numRanks, f.mem.cell (headAddr s'.val r.val) = .of .nat 0 ∧ f.mem.cell (tailAddr s'.val r.val) = .of .nat 0) ∧
    (f.pc (notifyAgent r) = none →
      ∀ s' : Fin numRanks, f.mem.cell (headAddr s'.val r.val) = .of .nat 0 ∧ f.mem.cell (tailAddr s'.val r.val) = .of .nat 0)) ∧
  (∀ i o, f.history[i]? = some o →
    (∀ k p m, o.access p k m →
      (∃ s d : Fin numRanks, (p = headAddr s.val d.val ∨ p = tailAddr s.val d.val) ∧
        o.owner = notifyAgent d ∧ k = .store ∧ m = .plain) ∨
      (∃ (s d : Fin numRanks) (t : Fin numTokens), p = sendHeadAddr numRanks s.val t.val d.val ∧
        o.owner = notifyAgent s ∧ m = .plain) ∨
      (∃ s : Fin numRanks, p = headAddr s.val ((s.val + 1) % numRanks) ∧
        o.owner = notifyAgent s ∧ k = .load ∧ m = .plain)) ∧
    (∀ s d : Fin numRanks, (o.access (headAddr s.val d.val) .store .plain ∨ o.access (tailAddr s.val d.val) .store .plain) →
      ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = notifyAgent d ∧
          ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0) ∧
    (∀ s : Fin numRanks, o.access (headAddr s.val ((s.val + 1) % numRanks)) .load .plain →
      ∃ j < i, (f.history[j]? >>= Occurrence.event?) =
        some (notifyAgent s, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode)))

private theorem k27_countP_eq_arrivals (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool)
    {f : Config K27PC} (hinv : K27StructInv numRanks numTokens v wp f) (r : Fin numRanks) :
    (f.history.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = notifyAgent r ∧
        ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) =
    Trace.arrivals f.trace (notifyAgent r) notifyBarrierCounter := by
  unfold Trace.arrivals Machine.trace
  apply List.countP_congr
  intro ae hae
  by_cases h1 : ae.1 = notifyAgent r
  · simp only [h1, true_and, decide_eq_true_eq]
    constructor
    · intro h; rw [h]; rfl
    · intro h
      obtain ⟨bm, hbm, hbc⟩ := Option.map_eq_some_iff.mp h
      rw [hbm, (hinv.2.2.1 ae hae).1 bm hbm (by rw [hbc]; trivial)]
  · simp [h1]

theorem k27StructInv_of_run (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool) (σ₀ : DistState)
    {sched : Schedule} {f : Config K27PC}
    (run : Run (k27Launch numRanks numTokens v wp)
      ((k27Launch numRanks numTokens v wp).initial σ₀) sched f) :
    K27StructInv numRanks numTokens v wp f := by
  have sl := k27_singleton numRanks numTokens v wp
  refine Run.induction_snoc (K27StructInv numRanks numTokens v wp) ?_ ?_ run
  · refine ⟨fun a ha => by simp [Launch.initial, k27Launch, ha],
      fun _ hx => by simp [Launch.initial, Machine.trace] at hx,
      fun _ hx => by simp [Launch.initial, Machine.trace] at hx,
      fun r => ⟨some (.zeroCtrl 0 Bool.false), ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, k27Launch])⟩,
        by simp [Launch.initial, Machine.trace, barrierTraceOf, expectedTwoRoundBar, k27BarStage]⟩,
      fun r => by
        have h0 : k27CursorPC numRanks numTokens v wp r
            ((k27Launch numRanks numTokens v wp).initial σ₀ |>.pc (notifyAgent r)) (some (.zeroCtrl 0 Bool.false)) :=
          ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, k27Launch])⟩
        exact ⟨fun s isTail hpc s' => by
            have := Option.some.inj (k27_cursorPC_unique hpc h0); cases this
            exact ⟨(fun h => by omega), (fun _ h => by cases h)⟩,
          fun pc hpc hge => by
            have := r.isLt
            have := Option.some.inj (k27_cursorPC_unique hpc h0); subst this; simp [k27Idx] at hge; omega,
          fun hn => by simp [Launch.initial, k27Launch] at hn⟩,
      fun _ _ hi => by simp [Launch.initial] at hi⟩
  · intro cs s u ch r₁ hinv mv
    have hp := sl.no_pending r₁
    obtain ⟨hnone, htr_rank, htr_bar, hcur, hctrl, hhist⟩ := hinv
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = idleSegment a := by rw [hcode]; rfl
      subst hseg; simp [idleSegment] at hsucc; subst hsucc
      have htr_eq : ∀ pc', ({ s with
          history := s.history ++ [Occurrence.segment a ((idleSegment a).reads s.mem) ((idleSegment a).writes s.mem)],
          pc := pc' } : Config K27PC).trace = s.trace := fun _ => by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hpc_pres : ∀ (r : Fin numRanks) (pc' : K27PC),
          k27CursorPC numRanks numTokens v wp r
            (Function.update s.pc a (((k27Launch numRanks numTokens v wp).program a).next pc s.mem).cursor (notifyAgent r))
            (some pc') →
          k27CursorPC numRanks numTokens v wp r (s.pc (notifyAgent r)) (some pc') := by
        intro r pc' hpc'
        by_cases hra : notifyAgent r = a
        · rw [hra] at hpc' ⊢; simp only [Function.update_self] at hpc'
          have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
          obtain ⟨opc_s, hpc_s, -⟩ := hcur r; rw [hra] at hpc_s
          cases opc_s with
          | none => rw [hpc_s] at atPC; cases atPC
          | some pc_s =>
            obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
            · rw [atPC] at hr_s; cases hr_s
              cases hnx : k27Next numRanks numTokens v wp r pc with
              | finish =>
                simp [k27Launch, hr_eq, hnx, Next.cursor] at hpc'
                obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc' <;> cases ‹_›
              | emitGroup h' t' k' =>
                have ht' : t' = [] := (sl.singleton a pc s.mem h' t' k' (by simp [k27Launch, hr_eq, hnx])).2.1
                subst ht'
                simp only [k27Launch, hr_eq, hnx, Next.cursor] at hpc'
                have hcur0 : k27CursorPC numRanks numTokens v wp r (some (.waiting h' [] k')) (some pc) :=
                  ⟨hval_s, Or.inr ⟨h', k', hnx, rfl⟩⟩
                have heq := Option.some.inj (k27_cursorPC_unique hpc' hcur0)
                subst heq; exact ⟨hval_s, Or.inl atPC⟩
            · rw [atPC] at hw_s; cases hw_s
        · simp only [Function.update_of_ne hra] at hpc'; exact hpc'
      have hnone_pres : ∀ (r : Fin numRanks),
          Function.update s.pc a (((k27Launch numRanks numTokens v wp).program a).next pc s.mem).cursor (notifyAgent r) = none →
          s.pc (notifyAgent r) = none ∨ k27CursorPC numRanks numTokens v wp r (s.pc (notifyAgent r)) (some .done) := by
        intro r hn
        by_cases hra : notifyAgent r = a
        · rw [hra] at hn ⊢; simp only [Function.update_self] at hn
          have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
          obtain ⟨opc_s, hpc_s, -⟩ := hcur r; rw [hra] at hpc_s
          cases opc_s with
          | none => exact Or.inl hpc_s
          | some pc_s =>
            obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
            · rw [atPC] at hr_s; cases hr_s
              cases pc with
              | done => exact Or.inr ⟨trivial, Or.inl atPC⟩
              | scanLoad _ rem _ =>
                cases rem with
                | zero => simp [k27PCValid] at hval_s
                | succ _ => simp [k27Launch, hr_eq, k27Next, Next.cursor] at hn
              | _ => simp [k27Launch, hr_eq, k27Next, Next.cursor] at hn
            · rw [atPC] at hw_s; cases hw_s
        · simp only [Function.update_of_ne hra] at hn; exact Or.inl hn
      refine ⟨fun b hb => by
          by_cases hba : b = a
          · subst hba; rw [hnone b hb] at atPC; cases atPC
          · simp [Function.update_of_ne hba, hnone b hb],
        fun x hx => htr_rank x (by rwa [htr_eq] at hx),
        fun x hx => htr_bar x (by rwa [htr_eq] at hx),
        fun r => by
          rw [htr_eq]
          obtain ⟨opc, hpc_r, hbar_r⟩ := hcur r
          by_cases hra : notifyAgent r = a
          · have ha_eq : a = notifyAgent r := hra.symm; subst ha_eq
            simp only [Function.update_self]
            have hr_eq : notifyRank? numRanks (notifyAgent r) = some r := notifyRank?_notifyAgent r
            cases opc with
            | none => rw [hpc_r] at atPC; cases atPC
            | some pc' =>
              obtain ⟨hval, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_r
              · rw [atPC] at hr_s; cases hr_s
                cases hnx : k27Next numRanks numTokens v wp r pc with
                | finish =>
                  have hdone_eq : pc = .done := by
                    cases pc with
                    | done => rfl
                    | scanLoad _ rem _ => cases rem with | zero => simp [k27PCValid] at hval | succ _ => simp [k27Next] at hnx
                    | _ => simp [k27Next] at hnx
                  subst hdone_eq
                  exact ⟨none, by simp [k27Launch, hr_eq, hnx, Next.cursor, k27CursorPC], hbar_r⟩
                | emitGroup h' t' k' =>
                  have ht' : t' = [] := (sl.singleton (notifyAgent r) pc s.mem h' t' k' (by simp [k27Launch, hr_eq, hnx])).2.1
                  subst ht'
                  exact ⟨some pc, ⟨hval, Or.inr ⟨h', k', hnx, by simp [k27Launch, hr_eq, hnx, Next.cursor]⟩⟩, hbar_r⟩
              · rw [atPC] at hw_s; cases hw_s
          · simp only [Function.update_of_ne hra]; exact ⟨opc, hpc_r, hbar_r⟩,
        fun r => ⟨fun s' b hpc' => (hctrl r).1 s' b (hpc_pres r _ hpc'),
          fun pc' hpc' hge => (hctrl r).2.1 pc' (hpc_pres r pc' hpc') hge,
          fun hn => by
            rcases hnone_pres r hn with hn' | hdone
            · exact (hctrl r).2.2 hn'
            · exact (hctrl r).2.1 .done hdone (by simp [k27Idx]; omega)⟩,
        fun i o hi => by
          by_cases hilt : i < s.history.length
          · rw [List.getElem?_append_left hilt] at hi
            have htake : (s.history ++ [Occurrence.segment a ((idleSegment a).reads s.mem) ((idleSegment a).writes s.mem)]).take (i + 1) =
                s.history.take (i + 1) :=
              List.take_append_of_le_length (by omega)
            obtain ⟨h1, h2, h3⟩ := hhist i o hi
            exact ⟨h1, fun s' d' ha => by rw [htake]; exact h2 s' d' ha,
              fun s' ha => by
                obtain ⟨j, hji, hj⟩ := h3 s' ha
                exact ⟨j, hji, by rw [List.getElem?_append_left (by omega)]; exact hj⟩⟩
          · have hi_eq : i = s.history.length := by
              have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
            subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
            simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
            exact ⟨fun k _ m ha => by cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at ha,
              fun _ _ ha => by rcases ha with ha | ha <;> simp [Occurrence.access, idleSegment] at ha,
              fun _ ha => by simp [Occurrence.access, idleSegment] at ha⟩⟩
    | @fire a h t k final vals atPC _ hevs =>
      have hr_some : ∃ r : Fin numRanks, a = notifyAgent r := by
        cases hr : notifyRank? numRanks a with
        | none => rw [hnone a hr] at atPC; cases atPC
        | some r => exact ⟨r, (notifyRank?_eq_some_iff).mp hr⟩
      obtain ⟨r₀, rfl⟩ := hr_some
      obtain ⟨opc₀, hpc₀, hbar₀⟩ := hcur r₀
      cases opc₀ with
      | none => rw [hpc₀] at atPC; cases atPC
      | some pc₀ =>
        obtain ⟨hval₀, hready | ⟨h', k', hnx₀, hwait₀⟩⟩ := hpc₀
        · rw [atPC] at hready; cases hready
        · rw [atPC] at hwait₀
          simp only [Option.some.injEq, Cursor.waiting.injEq] at hwait₀
          obtain ⟨rfl, rfl, rfl⟩ := hwait₀
          cases hevs with
          | cons _ _ _ hfire hrest =>
            cases hrest
            have htr_u : ∀ (m' : DistState) (p' : List Outstanding) (pc' : Agent → Option (Cursor K27PC)),
                ({ mem := m', history := s.history ++ [Occurrence.issued (notifyAgent r₀) h], pending := p', pc := pc' } : Config K27PC).trace =
                s.trace ++ [(h.actor, h.event)] := fun _ _ _ => by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            have hnew_pc : ∀ (pc_next pc' : K27PC),
                k27CursorPC numRanks numTokens v wp r₀ (some (.ready pc_next)) (some pc') → pc' = pc_next := by
              intro pc_next pc' hc; obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := hc
              · cases hr; rfl
              · cases hw
            have hhist_old : ∀ i o, i < s.history.length →
                (s.history ++ [Occurrence.issued (notifyAgent r₀) h])[i]? = some o →
                (∀ k p m, o.access p k m →
                  (∃ s' d' : Fin numRanks, (p = headAddr s'.val d'.val ∨ p = tailAddr s'.val d'.val) ∧
                    o.owner = notifyAgent d' ∧ k = .store ∧ m = .plain) ∨
                  (∃ (s' d' : Fin numRanks) (t' : Fin numTokens), p = sendHeadAddr numRanks s'.val t'.val d'.val ∧
                    o.owner = notifyAgent s' ∧ m = .plain) ∨
                  (∃ s' : Fin numRanks, p = headAddr s'.val ((s'.val + 1) % numRanks) ∧
                    o.owner = notifyAgent s' ∧ k = .load ∧ m = .plain)) ∧
                (∀ s' d' : Fin numRanks, (o.access (headAddr s'.val d'.val) .store .plain ∨ o.access (tailAddr s'.val d'.val) .store .plain) →
                  (((s.history ++ [Occurrence.issued (notifyAgent r₀) h]).take (i + 1)).filterMap Occurrence.event?).countP
                    (fun ae => decide (ae.1 = notifyAgent d' ∧
                      ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0) ∧
                (∀ s' : Fin numRanks, o.access (headAddr s'.val ((s'.val + 1) % numRanks)) .load .plain →
                  ∃ j < i, ((s.history ++ [Occurrence.issued (notifyAgent r₀) h])[j]? >>= Occurrence.event?) =
                    some (notifyAgent s', .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode)) := by
              intro i o hilt hi
              rw [List.getElem?_append_left hilt] at hi
              have htake : (s.history ++ [Occurrence.issued (notifyAgent r₀) h]).take (i + 1) = s.history.take (i + 1) :=
                List.take_append_of_le_length (by omega)
              obtain ⟨h1, h2, h3⟩ := hhist i o hi
              exact ⟨h1, fun s' d' ha => by rw [htake]; exact h2 s' d' ha,
                fun s' ha => by
                  obtain ⟨j, hji, hj⟩ := h3 s' ha
                  exact ⟨j, hji, by rw [List.getElem?_append_left (by omega)]; exact hj⟩⟩
            cases pc₀ with
            | zeroCtrl s' isTail =>
              simp only [k27PCValid] at hval₀
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hctrl_old := (hctrl r₀).1 s' isTail ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩
              have harr0 : (s.history.filterMap Occurrence.event?).countP
                  (fun ae => decide (ae.1 = notifyAgent r₀ ∧
                    ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0 := by
                rw [k27_countP_eq_arrivals numRanks numTokens v wp ⟨hnone, htr_rank, htr_bar, hcur, hctrl, hhist⟩ r₀,
                  arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r₀) hbar₀]
                rfl
              let waddr := if isTail then tailAddr s' r₀.val else headAddr s' r₀.val
              have hcell_r_ne : ∀ r : Fin numRanks, r ≠ r₀ → ∀ x : Fin numRanks,
                  (notifyCellWrites.put s.mem waddr (.of .nat 0)).cell (headAddr x.val r.val) = s.mem.cell (headAddr x.val r.val) ∧
                  (notifyCellWrites.put s.mem waddr (.of .nat 0)).cell (tailAddr x.val r.val) = s.mem.cell (tailAddr x.val r.val) := by
                intro r hne x
                cases isTail <;> simp only [waddr, ite_true, ite_false]
                · exact ⟨DistState.cell_putCell_ne _ (fun e => hne (Fin.ext (headAddr_inj e).2)) _,
                    DistState.cell_putCell_ne _ (headAddr_ne_tailAddr _ _ _ _).symm _⟩
                · exact ⟨DistState.cell_putCell_ne _ (headAddr_ne_tailAddr _ _ _ _) _,
                    DistState.cell_putCell_ne _ (fun e => hne (Fin.ext (tailAddr_inj e).2)) _⟩
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨fun _ hb => by simp [Event.bump?] at hb, (fun _ _ _ _ hw => by cases hw),
                      fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm,
                      fun _ hb => by simp [Event.bump?] at hb⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]
                    cases isTail
                    · exact ⟨some (.zeroCtrl s' Bool.true), ⟨hval₀, Or.inl (by simp)⟩, hbar₀⟩
                    · by_cases hs1 : s' + 1 < numRanks
                      · exact ⟨some (.zeroCtrl (s' + 1) Bool.false), ⟨hs1, Or.inl (by simp [hs1])⟩, hbar₀⟩
                      · by_cases hscan : v.runBackwardScan && 0 < numTokens
                        · simp only [Bool.and_eq_true, decide_eq_true_eq] at hscan
                          exact ⟨some (.scanLoad 0 numTokens k27Sentinel),
                            ⟨⟨Nat.zero_lt_of_lt r.isLt, hscan.2, Nat.le_refl _⟩, Or.inl (by simp [hs1, hscan.1, hscan.2])⟩, hbar₀⟩
                        · exact ⟨some .barrierArrive, ⟨trivial, Or.inl (by simp [hs1, hscan])⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    refine ⟨fun s'' b hpc' x => ?_, fun pc' hpc' hge x => ?_, fun hn => by simp at hn⟩
                    · simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'
                      cases isTail
                      · simp only [Bool.not_false, ite_true] at h; cases h
                        refine ⟨fun hlt => ?_, fun heq _ => ?_⟩
                        · have hne_h : headAddr x.val r.val ≠ headAddr s' r.val := fun e => by have := (headAddr_inj e).1; omega
                          have hne_t : tailAddr x.val r.val ≠ headAddr s' r.val := (headAddr_ne_tailAddr _ _ _ _).symm
                          exact ⟨(DistState.cell_putCell_ne _ hne_h _).trans ((hctrl_old x).1 hlt).1,
                            (DistState.cell_putCell_ne _ hne_t _).trans ((hctrl_old x).1 hlt).2⟩
                        · rw [heq]; simp [k27Launch, notifyCellWrites, Protocol.Examples.writes]
                      · simp only [Bool.not_true, Bool.false_eq_true, ite_false] at h
                        by_cases hs1 : s' + 1 < numRanks
                        · simp only [hs1, ite_true] at h; cases h
                          refine ⟨fun hlt => ?_, fun _ hb => by cases hb⟩
                          by_cases hx : x.val = s'
                          · have hprev := (hctrl_old x).2 hx rfl
                            rw [hx] at hprev ⊢
                            exact ⟨(DistState.cell_putCell_ne _ (headAddr_ne_tailAddr _ _ _ _) _).trans hprev,
                              by simp [k27Launch, notifyCellWrites, Protocol.Examples.writes]⟩
                          · have hne_h : headAddr x.val r.val ≠ tailAddr s' r.val := headAddr_ne_tailAddr _ _ _ _
                            have hne_t : tailAddr x.val r.val ≠ tailAddr s' r.val := fun e => hx (tailAddr_inj e).1
                            exact ⟨(DistState.cell_putCell_ne _ hne_h _).trans ((hctrl_old x).1 (by omega)).1,
                              (DistState.cell_putCell_ne _ hne_t _).trans ((hctrl_old x).1 (by omega)).2⟩
                        · simp only [hs1, ite_false] at h; split at h <;> cases h
                    · simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'
                      cases isTail
                      · simp only [Bool.not_false, ite_true] at h; subst h; simp [k27Idx] at hge; omega
                      · simp only [Bool.not_true, Bool.false_eq_true, ite_false] at h
                        by_cases hs1 : s' + 1 < numRanks
                        · simp only [hs1, ite_true] at h; subst h; simp [k27Idx] at hge; omega
                        · by_cases hx : x.val = s'
                          · have hprev := (hctrl_old x).2 hx rfl
                            rw [hx] at hprev ⊢
                            exact ⟨(DistState.cell_putCell_ne _ (headAddr_ne_tailAddr _ _ _ _) _).trans hprev,
                              by simp [k27Launch, notifyCellWrites, Protocol.Examples.writes]⟩
                          · have hne_h : headAddr x.val r.val ≠ tailAddr s' r.val := headAddr_ne_tailAddr _ _ _ _
                            have hne_t : tailAddr x.val r.val ≠ tailAddr s' r.val := fun e => hx (tailAddr_inj e).1
                            exact ⟨(DistState.cell_putCell_ne _ hne_h _).trans ((hctrl_old x).1 (by omega)).1,
                              (DistState.cell_putCell_ne _ hne_t _).trans ((hctrl_old x).1 (by omega)).2⟩
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    exact ⟨fun s'' b hpc' x => by
                        simp only [Function.update_of_ne hne] at hpc'
                        have hc := hcell_r_ne r hr x
                        exact ⟨fun hlt => ⟨hc.1.trans (((hctrl r).1 s'' b hpc' x).1 hlt).1,
                            hc.2.trans (((hctrl r).1 s'' b hpc' x).1 hlt).2⟩,
                          fun heq hb => hc.1.trans (((hctrl r).1 s'' b hpc' x).2 heq hb)⟩,
                      fun pc' hpc' hge x => by
                        simp only [Function.update_of_ne hne] at hpc'
                        have hc := hcell_r_ne r hr x
                        exact ⟨hc.1.trans ((hctrl r).2.1 pc' hpc' hge x).1,
                          hc.2.trans ((hctrl r).2.1 pc' hpc' hge x).2⟩,
                      fun hn x => by
                        simp only [Function.update_of_ne hne] at hn
                        have hc := hcell_r_ne r hr x
                        exact ⟨hc.1.trans ((hctrl r).2.2 hn x).1, hc.2.trans ((hctrl r).2.2 hn x).2⟩⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    refine ⟨fun k p m ha => by
                        simp [Occurrence.access, Event.accesses] at ha
                        obtain ⟨rfl, rfl, rfl⟩ := ha
                        refine Or.inl ⟨⟨s', hval₀⟩, r₀, ?_, rfl, rfl, rfl⟩
                        cases isTail <;> simp,
                      fun _ d' ha => by
                        have hd' : d' = r₀ := by
                          rcases ha with ha | ha <;> simp [Occurrence.access, Event.accesses] at ha <;>
                            cases isTail <;> simp at ha
                          · exact Fin.ext (headAddr_inj ha).2
                          · exact absurd ha (headAddr_ne_tailAddr _ _ _ _)
                          · exact absurd ha (headAddr_ne_tailAddr _ _ _ _).symm
                          · exact Fin.ext (tailAddr_inj ha).2
                        subst hd'
                        rw [List.take_of_length_le (by simp), List.filterMap_append, List.countP_append, harr0]
                        simp [Occurrence.event?, Event.bump?],
                      fun _ ha => by simp [Occurrence.access, Event.accesses] at ha⟩⟩
            | scanLoad d rem lh =>
              cases rem with
              | zero => simp [k27PCValid] at hval₀
              | succ k' =>
                simp only [k27PCValid] at hval₀
                simp only [k27Next, Next.emitGroup.injEq] at hnx₀
                obtain ⟨rfl, -, rfl⟩ := hnx₀
                cases hfire
                refine ⟨fun b hb => by
                    have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                    simp [Function.update_of_ne hne, hnone b hb],
                  fun x hx => by
                    rw [htr_u, List.mem_append, List.mem_singleton] at hx
                    rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                  fun x hx => by
                    rw [htr_u, List.mem_append, List.mem_singleton] at hx
                    rcases hx with hx | rfl
                    · exact htr_bar x hx
                    · exact ⟨fun _ hb => by simp [Event.bump?] at hb, (fun _ _ _ _ hw => by cases hw),
                        fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr,
                        fun _ hb => by simp [Event.bump?] at hb⟩,
                  fun r => by
                    rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                    by_cases hr : r = r₀
                    · subst hr; simp only [Function.update_self]
                      let val := ((s.mem.cell (sendHeadAddr numRanks r.val k' d)).readAs .int).getD (-1)
                      by_cases hv : 0 ≤ val
                      · by_cases hk0 : k' > 0
                        · exact ⟨some (.scanLoad d k' val.toNat), ⟨⟨hval₀.1, hk0, by omega⟩, Or.inl (by simp [val, hv, hk0])⟩, hbar₀⟩
                        · by_cases hd1 : d + 1 < numRanks
                          · exact ⟨some (.scanLoad (d + 1) numTokens k27Sentinel), ⟨⟨hd1, by omega, Nat.le_refl _⟩, Or.inl (by simp [val, hv, hk0, hd1])⟩, hbar₀⟩
                          · exact ⟨some .barrierArrive, ⟨trivial, Or.inl (by simp [val, hv, hk0, hd1])⟩, hbar₀⟩
                      · exact ⟨some (.scanStore d k' lh), ⟨⟨hval₀.1, by omega⟩, Or.inl (by simp [val, hv])⟩, hbar₀⟩
                    · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                  fun r => by
                    by_cases hr : r = r₀
                    · subst hr
                      refine ⟨fun _ _ hpc' => ?_,
                        fun _ _ _ x => (hctrl r).2.1 (.scanLoad d (k' + 1) lh) ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k27Idx]; omega) x,
                        fun hn => by simp at hn⟩
                      simp only [Function.update_self] at hpc'
                      have h := hnew_pc _ _ hpc'
                      split at h
                      · split at h
                        · cases h
                        · split at h <;> cases h
                      · cases h
                    · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                      exact ⟨fun s' b hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' b hpc',
                        fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                        fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩,
                  fun i o hi => by
                    by_cases hilt : i < s.history.length
                    · exact hhist_old i o hilt hi
                    · have hi_eq : i = s.history.length := by
                        have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                      subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                      simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                      refine ⟨fun k p m ha => by
                          simp [Occurrence.access, Event.accesses] at ha
                          obtain ⟨rfl, rfl, rfl⟩ := ha
                          exact Or.inr (Or.inl ⟨r₀, ⟨d, hval₀.1⟩, ⟨k', by omega⟩, rfl, rfl, rfl⟩),
                        fun _ _ ha => by rcases ha with ha | ha <;> simp [Occurrence.access, Event.accesses] at ha,
                        fun _ ha => by
                          simp [Occurrence.access, Event.accesses] at ha
                          exact absurd ha (headAddr_ne_sendHeadAddr _ _ _ _ _ _)⟩⟩
            | scanStore d k' lh =>
              simp only [k27PCValid] at hval₀
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hcell_ne_ht : ∀ s' d',
                  (notifyCellWrites.put s.mem (sendHeadAddr numRanks r₀.val k' d) (.of .int (-(lh : Int) - 1))).cell (headAddr s' d') = s.mem.cell (headAddr s' d') ∧
                  (notifyCellWrites.put s.mem (sendHeadAddr numRanks r₀.val k' d) (.of .int (-(lh : Int) - 1))).cell (tailAddr s' d') = s.mem.cell (tailAddr s' d') :=
                fun s' d' => ⟨DistState.cell_putCell_ne _ (headAddr_ne_sendHeadAddr _ _ _ _ _ _) _,
                  DistState.cell_putCell_ne _ (tailAddr_ne_sendHeadAddr _ _ _ _ _ _) _⟩
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨fun _ hb => by simp [Event.bump?] at hb, (fun _ _ _ _ hw => by cases hw),
                      fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm,
                      fun _ hb => by simp [Event.bump?] at hb⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]
                    by_cases hk0 : k' > 0
                    · exact ⟨some (.scanLoad d k' lh), ⟨⟨hval₀.1, hk0, by omega⟩, Or.inl (by simp [hk0])⟩, hbar₀⟩
                    · by_cases hd1 : d + 1 < numRanks
                      · exact ⟨some (.scanLoad (d + 1) numTokens k27Sentinel), ⟨⟨hd1, by omega, Nat.le_refl _⟩, Or.inl (by simp [hk0, hd1])⟩, hbar₀⟩
                      · exact ⟨some .barrierArrive, ⟨trivial, Or.inl (by simp [hk0, hd1])⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    refine ⟨fun _ _ hpc' => ?_,
                      fun _ _ _ x => by
                        have hc := hcell_ne_ht x.val r.val
                        have hold := (hctrl r).2.1 (.scanStore d k' lh) ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k27Idx]; omega) x
                        exact ⟨hc.1.trans hold.1, hc.2.trans hold.2⟩,
                      fun hn => by simp at hn⟩
                    simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; split at h
                    · cases h
                    · split at h <;> cases h
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    exact ⟨fun s' b hpc' x => by
                        simp only [Function.update_of_ne hne] at hpc'
                        have hc := hcell_ne_ht x.val r.val
                        exact ⟨fun hlt => ⟨hc.1.trans (((hctrl r).1 s' b hpc' x).1 hlt).1,
                            hc.2.trans (((hctrl r).1 s' b hpc' x).1 hlt).2⟩,
                          fun heq hb => hc.1.trans (((hctrl r).1 s' b hpc' x).2 heq hb)⟩,
                      fun pc' hpc' hge x => by
                        simp only [Function.update_of_ne hne] at hpc'
                        have hc := hcell_ne_ht x.val r.val
                        exact ⟨hc.1.trans ((hctrl r).2.1 pc' hpc' hge x).1, hc.2.trans ((hctrl r).2.1 pc' hpc' hge x).2⟩,
                      fun hn x => by
                        simp only [Function.update_of_ne hne] at hn
                        have hc := hcell_ne_ht x.val r.val
                        exact ⟨hc.1.trans ((hctrl r).2.2 hn x).1, hc.2.trans ((hctrl r).2.2 hn x).2⟩⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    refine ⟨fun k p m ha => by
                        simp [Occurrence.access, Event.accesses] at ha
                        obtain ⟨rfl, rfl, rfl⟩ := ha
                        exact Or.inr (Or.inl ⟨r₀, ⟨d, hval₀.1⟩, ⟨k', hval₀.2⟩, rfl, rfl, rfl⟩),
                      fun _ _ ha => by
                        rcases ha with ha | ha <;> simp [Occurrence.access, Event.accesses] at ha
                        · exact absurd ha (headAddr_ne_sendHeadAddr _ _ _ _ _ _)
                        · exact absurd ha (tailAddr_ne_sendHeadAddr _ _ _ _ _ _),
                      fun _ ha => by simp [Occurrence.access, Event.accesses] at ha⟩⟩
            | barrierArrive =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨fun b hb _ => by simp [Event.bump?] at hb; exact hb.symm,
                      (fun _ _ _ _ hw => by cases hw),
                      fun c _ hr hnb => by simp [Event.releaseOf?] at hr; exact absurd (hr.1 ▸ (trivial : notifyBarrierCounter.IsBarrier)) hnb,
                      fun b hb => by simp [Event.bump?] at hb; rw [← hb]; trivial⟩,
                fun r => by
                  rw [htr_u]
                  by_cases hr : r = r₀
                  · subst hr
                    simp only [notifyBarrierCounter]
                    rw [barrierTraceOf_snoc_bar_eq (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl⟩), hbar₀]
                    simp only [Function.update_self]
                    exact ⟨some .barrierWait, ⟨trivial, Or.inl rfl⟩, rfl⟩
                  · rw [barrierTraceOf_snoc_ne (fun e => hr (notifyAgent_injective e).symm)]
                    simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                      fun _ _ _ x => (hctrl r).2.1 .barrierArrive ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k27Idx]) x,
                      fun hn => by simp at hn⟩
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    exact ⟨fun s' b hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' b hpc',
                      fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                      fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    exact ⟨fun _ _ _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha,
                      fun _ _ ha => by rcases ha with ha | ha <;> simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha,
                      fun _ ha => by simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at ha⟩⟩
            | barrierWait =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨fun _ hb => by simp [Event.bump?] at hb,
                      fun _ _ _ _ hw => by cases hw; exact ⟨rfl, rfl, rfl⟩,
                      fun _ _ hr _ => by simp [Event.releaseOf?] at hr,
                      fun _ hb => by simp [Event.bump?] at hb⟩,
                fun r => by
                  rw [htr_u]
                  by_cases hr : r = r₀
                  · subst hr
                    simp only [notifyBarrierCounter]
                    rw [barrierTraceOf_snoc_bar_eq (Or.inr ⟨2, .ge, 1 * numRanks, v.barrierExitMode, rfl⟩), hbar₀]
                    simp only [Function.update_self]
                    cases wp
                    · exact ⟨some .done, ⟨trivial, Or.inl rfl⟩, rfl⟩
                    · exact ⟨some .peerProbe, ⟨trivial, Or.inl rfl⟩, rfl⟩
                  · rw [barrierTraceOf_snoc_ne (fun e => hr (notifyAgent_injective e).symm)]
                    simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    exact ⟨(fun _ _ hpc' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; cases wp <;> cases h),
                      fun _ _ _ x => (hctrl r).2.1 .barrierWait ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k27Idx]; omega) x,
                      fun hn => by simp at hn⟩
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    exact ⟨fun s' b hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' b hpc',
                      fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                      fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    exact ⟨fun _ _ _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha,
                      fun _ _ ha => by rcases ha with ha | ha <;> simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha,
                      fun _ ha => by simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at ha⟩⟩
            | peerProbe =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hwait_mem : (notifyAgent r₀, .wait notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode) ∈ s.trace := by
                change (notifyAgent r₀, .wait (.rendezvous 2) .ge (1 * numRanks) v.barrierExitMode) ∈ s.trace
                rw [← mem_barrierTraceOf_wait_iff, hbar₀]; simp [expectedTwoRoundBar, k27BarStage, notifyBarrierCounter]
              refine ⟨fun b hb => by
                  have hne : b ≠ notifyAgent r₀ := fun e => by rw [e, notifyRank?_notifyAgent] at hb; cases hb
                  simp [Function.update_of_ne hne, hnone b hb],
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl; exact htr_rank x hx; exact ⟨r₀, rfl⟩,
                fun x hx => by
                  rw [htr_u, List.mem_append, List.mem_singleton] at hx
                  rcases hx with hx | rfl
                  · exact htr_bar x hx
                  · exact ⟨fun _ hb => by simp [Event.bump?] at hb, (fun _ _ _ _ hw => by cases hw),
                      fun _ _ hr _ => by simp [Event.releaseOf?, AccessKind.writes] at hr,
                      fun _ hb => by simp [Event.bump?] at hb⟩,
                fun r => by
                  rw [htr_u, barrierTraceOf_snoc_nonbar ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ hw => by cases hw⟩]
                  by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self]
                    exact ⟨some .done, ⟨trivial, Or.inl rfl⟩, hbar₀⟩
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hcur r,
                fun r => by
                  by_cases hr : r = r₀
                  · subst hr
                    exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                      fun _ _ _ x => (hctrl r).2.1 .peerProbe ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k27Idx]; omega) x,
                      fun hn => by simp at hn⟩
                  · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                    exact ⟨fun s' b hpc' => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).1 s' b hpc',
                      fun pc' hpc' hge => by simp only [Function.update_of_ne hne] at hpc'; exact (hctrl r).2.1 pc' hpc' hge,
                      fun hn => by simp only [Function.update_of_ne hne] at hn; exact (hctrl r).2.2 hn⟩,
                fun i o hi => by
                  by_cases hilt : i < s.history.length
                  · exact hhist_old i o hilt hi
                  · have hi_eq : i = s.history.length := by
                      have := (List.getElem?_eq_some_iff.mp hi).1; simp at this; omega
                    subst hi_eq; rw [List.getElem?_append_right (Nat.le_refl _)] at hi
                    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
                    refine ⟨fun k p m ha => by
                        simp [Occurrence.access, Event.accesses] at ha
                        obtain ⟨rfl, rfl, rfl⟩ := ha
                        exact Or.inr (Or.inr ⟨r₀, rfl, rfl, rfl, rfl⟩),
                      fun _ _ ha => by rcases ha with ha | ha <;> simp [Occurrence.access, Event.accesses] at ha,
                      fun s' ha => by
                        simp [Occurrence.access, Event.accesses] at ha
                        have : s' = r₀ := Fin.ext (headAddr_inj ha).1
                        subst this
                        obtain ⟨j, hj_lt, hj_ev⟩ := exists_history_idx_of_trace_mem hwait_mem
                        exact ⟨j, hj_lt, by rw [List.getElem?_append_left hj_lt]; exact hj_ev⟩⟩⟩
            | done => simp [k27Next] at hnx₀
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

theorem k27_soundLaunch (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool) :
    SoundLaunch (k27Launch numRanks numTokens v wp) := by
  refine (k27_singleton numRanks numTokens v wp).soundLaunch_of_rosters ?_
  intro σ sched f run
  have hinv := k27StructInv_of_run numRanks numTokens v wp σ run
  apply RosterDiscipline.of_actors
  intro a
  cases hr : notifyRank? numRanks a with
  | none =>
    apply RosterDiscipline.of_quiet
    intro x hx
    have hmem := (List.mem_filter.mp hx).1
    have heq : x.1 = a := of_decide_eq_true (List.mem_filter.mp hx).2
    obtain ⟨r, hr'⟩ := hinv.2.1 x hmem
    rw [heq] at hr'; rw [hr', notifyRank?_notifyAgent] at hr; cases hr
  | some r =>
    have ha := (notifyRank?_eq_some_iff).mp hr; subst ha
    obtain ⟨opc, -, hbar⟩ := hinv.2.2.2.1 r
    let st := match opc with | some pc => k27BarStage pc | none => 2
    have hbar_filt : barrierTraceOf (notifyAgent r) (f.trace.filter fun y => decide (y.1 = notifyAgent r)) =
        expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) st := by
      have h1 : barrierTraceOf (notifyAgent r) (f.trace.filter fun y => decide (y.1 = notifyAgent r)) =
          barrierTraceOf (notifyAgent r) f.trace := by
        unfold barrierTraceOf; rw [List.filter_filter]
        apply List.filter_congr; intro x _; by_cases h : x.1 = notifyAgent r <;> simp [h]
      exact h1.trans hbar
    have hst : st ≤ 4 := by
      cases opc with | none => decide | some pc => cases pc <;> simp [st, k27BarStage]
    exact rosterDiscipline_of_expectedTwoRoundBar
      (by simp [k27Launch]) rfl (mem_notifyRoster r)
      (fun x hx => of_decide_eq_true (List.mem_filter.mp hx).2)
      (fun x hx => ⟨(hinv.2.2.1 x (List.mem_filter.mp hx).1).1,
        fun c cmp n m hw _ => (hinv.2.2.1 x (List.mem_filter.mp hx).1).2.1 c cmp n m hw⟩)
      hbar_filt hst

theorem repairedK27_soundLaunch (numRanks numTokens : Nat) (v : K27Variant) :
    SoundLaunch (repairedK27Launch numRanks numTokens v) := k27_soundLaunch numRanks numTokens v Bool.false

theorem k27_drf (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool)
    (hmode : v.barrierExitMode = .atomic .sys .acquire) (σ : DistState) :
    DRF (k27Launch numRanks numTokens v wp) σ := by
  intro sched f run
  have sl := k27_singleton numRanks numTokens v wp
  have hsound := k27_soundLaunch numRanks numTokens v wp
  have hinv := k27StructInv_of_run numRanks numTokens v wp σ run
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hnoComp := sl.no_complete run (k27_noCompEmit numRanks numTokens v wp)
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, haccx, haccy, -, -, hnohb⟩
  apply hnohb
  have hx_mem : x ∈ f.history := List.mem_of_getElem? hx
  have hy_mem : y ∈ f.history := List.mem_of_getElem? hy
  by_cases hown : x.owner = y.owner
  · exact hb_of_program_order hx hy hij (hrun_hist x hx_mem).1 (hown ▸ (hrun_hist y hy_mem).1)
  · have hax := (hinv.2.2.2.2.2 i x hx).1 k p m haccx
    have hay := (hinv.2.2.2.2.2 j y hy).1 k' p m' haccy
    have hhelper : ∀ (idx_st idx_ld : Nat) (o_st o_ld : Occurrence) (s d : Fin numRanks),
        f.history[idx_st]? = some o_st → f.history[idx_ld]? = some o_ld →
        o_st.owner = notifyAgent d → o_ld.owner = notifyAgent s →
        d.val = (s.val + 1) % numRanks →
        o_st.access (headAddr s.val d.val) .store .plain →
        o_ld.access (headAddr s.val d.val) .load .plain →
        HB (k27Launch numRanks numTokens v wp) f.history (headAddr s.val d.val) idx_st idx_ld := by
      intro idx_st idx_ld o_st o_ld s d hst hld host hold hd_eq hast hald
      have hcnt0 := (hinv.2.2.2.2.2 idx_st o_st hst).2.1 s d (Or.inl hast)
      obtain ⟨j_w, hj_lt, hj_ev⟩ := (hinv.2.2.2.2.2 idx_ld o_ld hld).2.2 s (hd_eq ▸ hald)
      rw [hmode] at hj_ev
      obtain ⟨yw, hyw, heyw⟩ := Option.bind_eq_some_iff.mp hj_ev
      have hwait_mem : (notifyAgent s, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ∈ f.trace :=
        List.mem_filterMap.mpr ⟨yw, List.mem_of_getElem? hyw, heyw⟩
      obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hwait_mem
      have hdisc := hsound.rosters σ sched f run pre _ post hsplit notifyBarrierCounter trivial
      have hwd := hdisc.2 .ge (1 * numRanks) (.atomic .sys .acquire) (notifyRoster numRanks) rfl (by simp [k27Launch])
      have hks : Trace.arrivals pre (notifyAgent s) notifyBarrierCounter = 1 := by
        have h := hwd.2.2.2; rw [notifyRoster_length] at h; exact Nat.eq_of_mul_eq_mul_right (Nat.zero_lt_of_lt s.isLt) h.symm
      have hnl := hsound.no_lag run (c := notifyBarrierCounter) trivial (by simp [k27Launch])
        pre (notifyAgent s) .ge (1 * numRanks) (.atomic .sys .acquire) post hsplit (notifyAgent d) (mem_notifyRoster d)
      rw [hks] at hnl
      have hd_arr : 1 ≤ Trace.arrivals f.trace (notifyAgent d) notifyBarrierCounter := by
        have hmono : Trace.arrivals pre (notifyAgent d) notifyBarrierCounter ≤
            Trace.arrivals f.trace (notifyAgent d) notifyBarrierCounter := by
          rw [hsplit]; exact (List.prefix_append pre _).sublist.countP_le
        omega
      rw [← k27_countP_eq_arrivals numRanks numTokens v wp hinv d] at hd_arr
      obtain ⟨i_arr, _, hi_ev, hi_cnt⟩ :=
        exists_kth_bump_idx_of_noDel (fun o ho => (hrun_hist o ho).2.1) hnoComp (by decide) hd_arr
      obtain ⟨xa, hxa, hexa⟩ := Option.bind_eq_some_iff.mp hi_ev
      have hre := roundEdge_of_barrier hsound run (id := 2) (k := 1) (i := i_arr) (j := j_w)
        (a := notifyAgent d) (b := notifyAgent s) (m := .atomic .sys .release) (m' := .atomic .sys .acquire)
        (members := notifyRoster numRanks) (p := headAddr s.val d.val)
        (by simp [k27Launch, notifyBarrierCounter]) (notifyRoster_nodup numRanks)
        (mem_notifyRoster d) (mem_notifyRoster s) rfl (by decide) hi_ev
        (by rw [notifyRoster_length]; exact hj_ev)
        (fun o ho ae hae bm hbm hbc => by
          have hmem_tr : ae ∈ f.trace := List.mem_filterMap.mpr ⟨o, ho, hae⟩
          obtain ⟨r, hr⟩ := hinv.2.1 ae hmem_tr
          have hbm_eq := (hinv.2.2.1 ae hmem_tr).1 bm hbm (by rw [hbc]; trivial)
          have hae_ev : ae.2 = .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩ := by
            cases hev : ae.2 with
            | bump bm' => simp [hev, Event.bump?] at hbm; rw [hbm, hbm_eq]; rfl
            | complete tr => exact absurd (by rw [hae]; congr 1; exact Prod.ext rfl hev) (hnoComp o ho ae.1 tr)
            | _ => simp [hev, Event.bump?] at hbm
          exact ⟨hr ▸ mem_notifyRoster r, hae_ev⟩)
        hi_cnt (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
      have hst_lt_arr : idx_st < i_arr := by
        by_contra hge
        have hpre : f.history.take (i_arr + 1) <+: f.history.take (idx_st + 1) := by
          refine ⟨(f.history.take (idx_st + 1)).drop (i_arr + 1), ?_⟩
          have ht : f.history.take (i_arr + 1) = (f.history.take (idx_st + 1)).take (i_arr + 1) := by
            rw [List.take_take, Nat.min_eq_left (by omega)]
          rw [ht]; exact List.take_append_drop _ _
        have hmono :
            ((f.history.take (i_arr + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent d ∧
                ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) ≤
            ((f.history.take (idx_st + 1)).filterMap Occurrence.event?).countP
              (fun ae => decide (ae.1 = notifyAgent d ∧
                ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) :=
          (hpre.sublist.filterMap _).countP_le
        dsimp only [notifyBarrierCounter] at hcnt0
        have h10 : 1 ≤ 0 := Nat.le_trans (Nat.le_of_eq hi_cnt.symm) (Nat.le_trans hmono (Nat.le_of_eq hcnt0))
        omega
      have hxa_own : xa.owner = notifyAgent d := by
        cases xa with
        | segment => simp [Occurrence.event?] at hexa
        | issued _ em => simp [Occurrence.event?] at hexa; exact hexa.1
        | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hxa)).2.1 a t st)
      have hyw_own : yw.owner = notifyAgent s := by
        cases yw with
        | segment => simp [Occurrence.event?] at heyw
        | issued _ em => simp [Occurrence.event?] at heyw; exact heyw.1
        | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hyw)).2.1 a t st)
      have hpo1 : HB (k27Launch numRanks numTokens v wp) f.history (headAddr s.val d.val) idx_st i_arr :=
        hb_of_program_order hst hxa hst_lt_arr
          (host ▸ (hrun_hist o_st (List.mem_of_getElem? hst)).1)
          (hxa_own ▸ (hrun_hist xa (List.mem_of_getElem? hxa)).1)
      have hpo2 : HB (k27Launch numRanks numTokens v wp) f.history (headAddr s.val d.val) j_w idx_ld :=
        hb_of_program_order hyw hld hj_lt
          (hyw_own ▸ (hrun_hist yw (List.mem_of_getElem? hyw)).1)
          (hold ▸ (hrun_hist o_ld (List.mem_of_getElem? hld)).1)
      exact (hpo1.trans hre.2.2).trans hpo2
    rcases hax with ⟨s₁, d₁, rfl | rfl, hxown, rfl, rfl⟩ | ⟨s₁, d₁, t₁, rfl, hxown, rfl⟩ | ⟨s₁, rfl, hxown, rfl, rfl⟩
    · rcases hay with ⟨_, d₂, hp | hp, hyown, -, -⟩ | ⟨_, _, _, hp, -, -⟩ | ⟨s₂, hp, hyown, rfl, rfl⟩
      · exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext (headAddr_inj hp).2) |>.trans hyown.symm)) hown
      · exact absurd hp (headAddr_ne_tailAddr _ _ _ _)
      · exact absurd hp (headAddr_ne_sendHeadAddr _ _ _ _ _ _)
      · obtain ⟨hs, hd⟩ := headAddr_inj hp; have : s₁ = s₂ := Fin.ext hs; subst this
        exact hhelper i j x y s₁ d₁ hx hy hxown hyown hd haccx (hd ▸ haccy)
    · rcases hay with ⟨_, d₂, hp | hp, hyown, -, -⟩ | ⟨_, _, _, hp, -, -⟩ | ⟨_, hp, -, -, -⟩
      · exact absurd hp (headAddr_ne_tailAddr _ _ _ _).symm
      · exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext (tailAddr_inj hp).2) |>.trans hyown.symm)) hown
      · exact absurd hp (tailAddr_ne_sendHeadAddr _ _ _ _ _ _)
      · exact absurd hp (headAddr_ne_tailAddr _ _ _ _).symm
    · rcases hay with ⟨_, _, hp | hp, -, -, -⟩ | ⟨s₂, d₂, _, hp, hyown, -⟩ | ⟨_, hp, -, -, -⟩
      · exact absurd hp (headAddr_ne_sendHeadAddr _ _ _ _ _ _).symm
      · exact absurd hp (tailAddr_ne_sendHeadAddr _ _ _ _ _ _).symm
      · obtain ⟨hs, -, -⟩ := sendHeadAddr_inj d₁.isLt d₂.isLt hp
        exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext hs) |>.trans hyown.symm)) hown
      · exact absurd hp (headAddr_ne_sendHeadAddr _ _ _ _ _ _).symm
    · rcases hay with ⟨s₂, d₂, hp | hp, hyown, rfl, rfl⟩ | ⟨_, _, _, hp, -, -⟩ | ⟨s₂, hp, hyown, -, -⟩
      · obtain ⟨hs, hd⟩ := headAddr_inj hp; have : s₁ = s₂ := Fin.ext hs; subst this
        have hba := hhelper j i y x s₁ d₂ hy hx hyown hxown hd.symm (hd.symm ▸ haccy) (hd.symm ▸ haccx)
        exact absurd hba.lt (by omega)
      · exact absurd hp (headAddr_ne_tailAddr _ _ _ _)
      · exact absurd hp (headAddr_ne_sendHeadAddr _ _ _ _ _ _)
      · exact absurd (hxown.trans (congrArg notifyAgent (Fin.ext (headAddr_inj hp).1) |>.trans hyown.symm)) hown

theorem repairedK27_drf (numRanks numTokens : Nat) (σ : DistState) :
    DRF (repairedK27Launch numRanks numTokens repairedK27Variant) σ :=
  k27_drf numRanks numTokens repairedK27Variant Bool.false rfl σ

theorem repairedK27PeerProbe_drf (numRanks numTokens : Nat) (σ : DistState) :
    DRF (k27PeerProbeLaunch numRanks numTokens repairedK27Variant) σ :=
  k27_drf numRanks numTokens repairedK27Variant Bool.true rfl σ

theorem k27_noFault (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool)
    (hsym : v.symmetric = Bool.true) (σ : DistState) {sched : Schedule} {f : Config K27PC}
    (run : Run (k27Launch numRanks numTokens v wp)
      ((k27Launch numRanks numTokens v wp).initial σ) sched f) :
    ¬ Fault (k27Launch numRanks numTokens v wp) f := by
  have sl := k27_singleton numRanks numTokens v wp
  have hinv := k27StructInv_of_run numRanks numTokens v wp σ run
  refine sl.noFault_of_waiting run fun a h k hat => ?_
  cases hr : notifyRank? numRanks a with
  | none => rw [hinv.1 a hr] at hat; cases hat
  | some r =>
    have ha := (notifyRank?_eq_some_iff).mp hr; subst ha
    obtain ⟨opc, hpc, -⟩ := hinv.2.2.2.1 r
    cases opc with
    | none => rw [hpc] at hat; cases hat
    | some pc =>
      obtain ⟨hval, h1 | ⟨h', k', hnx, h2⟩⟩ := hpc
      · rw [hat] at h1; cases h1
      · rw [hat] at h2; cases h2
        cases pc with
        | zeroCtrl s' b =>
          simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ p _ hm => by
              simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              cases b <;> exact ⟨trivial, Or.inr hsym⟩,
            Or.inr (Or.inl ⟨_, .plain, _, rfl, rfl⟩)⟩
        | scanLoad d rem lh =>
          cases rem with
          | zero => simp [k27PCValid] at hval
          | succ k' =>
            simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
            exact ⟨fun _ p _ hm => by
                simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
                exact ⟨trivial, Or.inl rfl⟩,
              Or.inl ⟨_, .plain, rfl, rfl⟩⟩
        | scanStore d k' lh =>
          simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ p _ hm => by
              simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              exact ⟨trivial, Or.inl rfl⟩,
            Or.inr (Or.inl ⟨_, .plain, _, rfl, rfl⟩)⟩
        | barrierArrive =>
          simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm,
            Or.inr (Or.inr (Or.inl ⟨2, .add, 1, .atomic .sys .release, rfl, rfl⟩))⟩
        | barrierWait =>
          simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm,
            Or.inr (Or.inr (Or.inr ⟨2, .ge, _, v.barrierExitMode, rfl, rfl⟩))⟩
        | peerProbe =>
          simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
          exact ⟨fun _ p _ hm => by
              simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              exact ⟨trivial, Or.inr hsym⟩,
            Or.inl ⟨_, .plain, rfl, rfl⟩⟩
        | done => simp [k27Next] at hnx

private def k27RemOne (numRanks numTokens : Nat) (c : Option (Cursor K27PC)) (opc : Option K27PC) : Nat :=
  let maxIdx := 2 * numRanks + numRanks * (2 * numTokens) + 3
  match opc, c with
  | none, _ => 0
  | some pc, some (.ready _) => 2 * (maxIdx - k27Idx numRanks numTokens pc) + 2
  | some pc, some (.waiting _ _ _) => 2 * (maxIdx - k27Idx numRanks numTokens pc) + 1
  | some _, none => 0

private theorem k27_idx_le_max (numRanks numTokens : Nat) {pc : K27PC}
    (hval : k27PCValid numRanks numTokens pc) :
    k27Idx numRanks numTokens pc ≤ 2 * numRanks + numRanks * (2 * numTokens) + 3 := by
  cases pc with
  | zeroCtrl s b => simp [k27PCValid] at hval; cases b <;> simp [k27Idx] <;> omega
  | scanLoad d rem _ =>
    simp [k27PCValid] at hval
    have hmul : (d + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
      Nat.mul_le_mul_right _ (by omega)
    simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hmul ⊢; omega
  | scanStore d k _ =>
    simp [k27PCValid] at hval
    have hmul : (d + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
      Nat.mul_le_mul_right _ (by omega)
    simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hmul ⊢; omega
  | barrierArrive => simp [k27Idx]
  | barrierWait => simp [k27Idx]
  | peerProbe => simp [k27Idx]
  | done => simp [k27Idx]

theorem k27_canCompleteFromEveryPrefix (numRanks numTokens : Nat) (v : K27Variant) (wp : Bool)
    (hsym : v.symmetric = Bool.true) (σ : DistState) :
    CanCompleteFromEveryPrefix (k27Launch numRanks numTokens v wp) σ := by
  classical
  let l := k27Launch numRanks numTokens v wp
  have sl := k27_singleton numRanks numTokens v wp
  intro sched f run
  let pcOf (s : Config K27PC) (r : Fin numRanks) : Option K27PC :=
    if h : ∃ opc, k27CursorPC numRanks numTokens v wp r (s.pc (notifyAgent r)) opc then h.choose else none
  let meas (s : Config K27PC) : Nat :=
    ∑ r : Fin numRanks, k27RemOne numRanks numTokens (s.pc (notifyAgent r)) (pcOf s r)
  have hpcOf_spec : ∀ s (r : Fin numRanks), K27StructInv numRanks numTokens v wp s →
      k27CursorPC numRanks numTokens v wp r (s.pc (notifyAgent r)) (pcOf s r) := by
    intro s r hi
    have hex : ∃ opc, k27CursorPC numRanks numTokens v wp r (s.pc (notifyAgent r)) opc := by
      obtain ⟨opc, hpc, -⟩ := hi.2.2.2.1 r; exact ⟨opc, hpc⟩
    simp only [pcOf, hex, dite_true]; exact hex.choose_spec
  suffices hgo : ∀ m cs s, Run l (l.initial σ) cs s → meas s = m → ∃ rest g, Run l s rest g ∧ Complete g by
    exact hgo (meas f) sched f run rfl
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    intro cs s rs hm
    have hinv := k27StructInv_of_run numRanks numTokens v wp σ rs
    have hp := sl.no_pending rs
    by_cases hdone : ∀ r : Fin numRanks, s.pc (notifyAgent r) = none
    · refine ⟨[], s, .nil s, ⟨fun a => ?_, by simp [hp]⟩⟩
      cases hr : notifyRank? numRanks a with
      | none => exact hinv.1 a hr
      | some r => rw [(notifyRank?_eq_some_iff).mp hr]; exact hdone r
    · push Not at hdone
      let active : Finset (Fin numRanks) := Finset.univ.filter fun r => s.pc (notifyAgent r) ≠ none
      have hact_ne : active.Nonempty := by
        obtain ⟨r, hr⟩ := hdone; exact ⟨r, Finset.mem_filter.mpr ⟨Finset.mem_univ r, hr⟩⟩
      let rankIdx (r : Fin numRanks) : Nat :=
        match pcOf s r with
        | some pc => k27Idx numRanks numTokens pc
        | none => 2 * numRanks + numRanks * (2 * numTokens) + 4
      obtain ⟨r₀, hr₀_mem, hr₀_min⟩ := active.exists_min_image rankIdx hact_ne
      have hr₀_act : s.pc (notifyAgent r₀) ≠ none := (Finset.mem_filter.mp hr₀_mem).2
      have hpc₀ := hpcOf_spec s r₀ hinv
      cases hopt₀ : pcOf s r₀ with
      | none => rw [hopt₀] at hpc₀; exact absurd hpc₀ hr₀_act
      | some pc₀ =>
        rw [hopt₀] at hpc₀
        obtain ⟨hval₀, hready₀ | ⟨h₀, k₀, hnx₀, hwait₀⟩⟩ := hpc₀
        · let s' := { s with
            history := s.history ++ [Occurrence.segment (notifyAgent r₀) ((idleSegment (notifyAgent r₀)).reads s.mem) ((idleSegment (notifyAgent r₀)).writes s.mem)],
            pc := Function.update s.pc (notifyAgent r₀) (((l.program (notifyAgent r₀)).next pc₀ s.mem).cursor) }
          have hmv : step l s (.agent (notifyAgent r₀)) s' := sl.step_segment rs hready₀
          have rs' := Run.trans rs (.cons hmv (.nil s'))
          have hinv' := k27StructInv_of_run numRanks numTokens v wp σ rs'
          have hlt_meas : meas s' < m := by
            rw [← hm]
            have hdec : k27RemOne numRanks numTokens (s'.pc (notifyAgent r₀)) (pcOf s' r₀) <
                k27RemOne numRanks numTokens (s.pc (notifyAgent r₀)) (pcOf s r₀) := by
              have hpc' := hpcOf_spec s' r₀ hinv'
              have hcur_s' : s'.pc (notifyAgent r₀) = (k27Next numRanks numTokens v wp r₀ pc₀).cursor := by
                simp [s', l, k27Launch]
              cases hnx' : k27Next numRanks numTokens v wp r₀ pc₀ with
              | finish =>
                have hn' : s'.pc (notifyAgent r₀) = none := by rw [hcur_s', hnx']; rfl
                have hopt' := k27_cursorPC_unique (opc₂ := none) hpc' hn'
                simp [k27RemOne, hopt₀, hready₀, hopt', hn']
              | emitGroup h' t' k' =>
                have ht' : t' = [] := (sl.singleton (notifyAgent r₀) pc₀ s.mem h' t' k' (by simp [k27Launch, hnx'])).2.1
                subst ht'
                have hw' : s'.pc (notifyAgent r₀) = some (.waiting h' [] k') := by
                  rw [hcur_s', hnx']; rfl
                have hopt' := k27_cursorPC_unique (opc₂ := some pc₀) hpc' ⟨hval₀, Or.inr ⟨h', k', hnx', hw'⟩⟩
                simp [k27RemOne, hopt₀, hready₀, hopt', hw']
            apply Finset.sum_lt_sum
            · intro r _
              by_cases hr : r = r₀
              · subst hr; omega
              · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                have hpc_eq : s'.pc (notifyAgent r) = s.pc (notifyAgent r) := by simp [s', Function.update_of_ne hne]
                have hopt_eq := k27_cursorPC_unique (hpc_eq ▸ hpcOf_spec s' r hinv') (hpcOf_spec s r hinv)
                rw [hpc_eq, hopt_eq]
            · exact ⟨r₀, Finset.mem_univ r₀, hdec⟩
          obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
          exact ⟨.agent (notifyAgent r₀) :: rest, g, .cons hmv rrest, hcomp⟩
        · have hacc₀ : h₀.event.AccessibleBy l.symm h₀.actor := by
            cases pc₀ with
            | zeroCtrl _ b =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm
              cases b <;> exact ⟨trivial, Or.inr hsym⟩
            | scanLoad d rem lh =>
              cases rem with
              | zero => simp [k27PCValid] at hval₀
              | succ k' =>
                simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
                intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact ⟨trivial, Or.inl rfl⟩
            | scanStore _ _ _ =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact ⟨trivial, Or.inl rfl⟩
            | barrierArrive =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ _ _ hm; simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm
            | barrierWait =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ _ _ hm; simp [Event.accesses, notifyBarrierCounter] at hm
            | peerProbe =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, -⟩ := hnx₀
              intro _ p _ hm; simp [Event.accesses] at hm; obtain ⟨-, rfl, -⟩ := hm; exact ⟨trivial, Or.inr hsym⟩
            | done => simp [k27Next] at hnx₀
          have hex_fire : ∃ mem val, Fire l s.toMachine h₀ mem s.pending val ∧
              k27Idx numRanks numTokens pc₀ < k27Idx numRanks numTokens (k₀ [val]) := by
            cases pc₀ with
            | zeroCtrl s' b =>
              simp only [k27PCValid] at hval₀; simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨_, _, Fire.store _ _ _ _, ?_⟩
              cases b
              · simp [k27Idx]
              · by_cases hs1 : s' + 1 < numRanks
                · simp [hs1, k27Idx]; omega
                · by_cases hsc : v.runBackwardScan && 0 < numTokens
                  · simp [hs1, hsc, k27Idx]; omega
                  · simp [hs1, hsc, k27Idx]; omega
            | scanLoad d rem lh =>
              cases rem with
              | zero => simp [k27PCValid] at hval₀
              | succ k' =>
                simp only [k27PCValid] at hval₀; simp only [k27Next, Next.emitGroup.injEq] at hnx₀
                obtain ⟨rfl, -, rfl⟩ := hnx₀
                refine ⟨_, _, Fire.load _ _ _, ?_⟩
                dsimp only
                split_ifs with hv hk0 hd1
                · simp only [k27Idx]; omega
                · have hmul : (d + 1) * (2 * numTokens) = d * (2 * numTokens) + 2 * numTokens := by
                    rw [Nat.add_mul, Nat.one_mul]
                  simp only [k27Idx, Nat.sub_self, Nat.mul_zero, Nat.add_zero, hmul]; omega
                · have hmul : (d + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                    Nat.mul_le_mul_right _ (by omega)
                  simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hmul ⊢; omega
                · simp only [k27Idx]; omega
            | scanStore d k' lh =>
              simp only [k27PCValid] at hval₀; simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              refine ⟨_, _, Fire.store _ _ _ _, ?_⟩
              dsimp only
              split_ifs with hk0 hd1
              · simp only [k27Idx]; omega
              · have hmul : (d + 1) * (2 * numTokens) = d * (2 * numTokens) + 2 * numTokens := by
                  rw [Nat.add_mul, Nat.one_mul]
                simp only [k27Idx, Nat.sub_self, Nat.mul_zero, Nat.add_zero, hmul]; omega
              · have hmul : (d + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                  Nat.mul_le_mul_right _ (by omega)
                simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hmul ⊢; omega
            | barrierArrive =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              exact ⟨_, _, Fire.bump _ _ (Counter.value l.initialCount s.trace notifyBarrierCounter) (fun _ => rfl),
                by simp [k27Idx]⟩
            | barrierWait =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              have hsum := counterValue_eq_sum_arrivals (init := l.initialCount)
                (c := notifyBarrierCounter) (members := notifyRoster numRanks) (notifyRoster_nodup numRanks)
                (tr := s.trace) (fun x hx b hb hc => by
                  obtain ⟨r, hr⟩ := hinv.2.1 x hx
                  have hb_eq := (hinv.2.2.1 x hx).1 b hb (hc ▸ trivial)
                  exact ⟨hr ▸ mem_notifyRoster r, by rw [hb_eq], by rw [hb_eq]⟩)
              have hge : 1 * numRanks ≤ Counter.value l.initialCount s.trace notifyBarrierCounter := by
                rw [hsum, show l.initialCount notifyBarrierCounter = 0 from rfl, Nat.zero_add]
                have h1 := sum_ge_mul_length (members := notifyRoster numRanks)
                  (f := fun z => Trace.arrivals s.trace z notifyBarrierCounter) (k := 1)
                  (fun z hz => by
                    obtain ⟨r, rfl⟩ := of_mem_notifyRoster hz
                    obtain ⟨opc_r, hpc_r, hbar_r⟩ := hinv.2.2.2.1 r
                    dsimp only
                    rw [arrivals_of_expectedTwoRoundBar numRanks v.barrierExitMode (notifyAgent r) hbar_r]
                    cases opc_r with
                    | none => simp
                    | some pc_r =>
                      have hact_r : r ∈ active := Finset.mem_filter.mpr ⟨Finset.mem_univ r, by
                        rcases hpc_r.2 with h1 | ⟨_, _, -, h2⟩
                        · simp [h1]
                        · simp [h2]⟩
                      have hle := hr₀_min r hact_r
                      have hopt_r := k27_cursorPC_unique (hpcOf_spec s r hinv) hpc_r
                      simp only [rankIdx, hopt₀, hopt_r] at hle
                      have hvr := hpc_r.1
                      cases pc_r with
                      | zeroCtrl _ b => simp [k27PCValid] at hvr; cases b <;> simp [k27Idx] at hle <;> omega
                      | scanLoad d' rem' _ =>
                        simp [k27PCValid] at hvr
                        have hmul : (d' + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                          Nat.mul_le_mul_right _ (by omega)
                        simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hle hmul; omega
                      | scanStore d' k' _ =>
                        simp [k27PCValid] at hvr
                        have hmul : (d' + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                          Nat.mul_le_mul_right _ (by omega)
                        simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hle hmul; omega
                      | barrierArrive => simp [k27Idx] at hle
                      | barrierWait => simp [k27BarStage]
                      | peerProbe => simp [k27BarStage]
                      | done => simp [k27BarStage])
                rw [notifyRoster_length] at h1; exact h1
              refine ⟨_, _, Fire.wait _ notifyBarrierCounter .ge (1 * numRanks) v.barrierExitMode _ rfl hge, ?_⟩
              cases wp <;> simp [k27Idx]
            | peerProbe =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
              exact ⟨_, _, Fire.load _ _ _, by simp [k27Idx]⟩
            | done => simp [k27Next] at hnx₀
          obtain ⟨mem', val', hfire, hidx_lt⟩ := hex_fire
          let s' : Config K27PC :=
            { mem := mem', history := s.history ++ [Occurrence.issued (notifyAgent r₀) h₀], pending := s.pending,
              pc := Function.update s.pc (notifyAgent r₀) (some (.ready (k₀ [val']))) }
          have hmv : step l s (.agent (notifyAgent r₀)) s' := sl.step_fire_singleton rs hwait₀ hacc₀ hfire
          have rs' := Run.trans rs (.cons hmv (.nil s'))
          have hinv' := k27StructInv_of_run numRanks numTokens v wp σ rs'
          have hlt_meas : meas s' < m := by
            rw [← hm]
            have hdec : k27RemOne numRanks numTokens (s'.pc (notifyAgent r₀)) (pcOf s' r₀) <
                k27RemOne numRanks numTokens (s.pc (notifyAgent r₀)) (pcOf s r₀) := by
              have hpc' := hpcOf_spec s' r₀ hinv'
              have hs'_pc : s'.pc (notifyAgent r₀) = some (.ready (k₀ [val'])) := by simp [s']
              have hopt' : pcOf s' r₀ = some (k₀ [val']) := by
                cases hq : pcOf s' r₀ with
                | none => rw [hq] at hpc'; rw [hs'_pc] at hpc'; cases hpc'
                | some pc' =>
                  rw [hq] at hpc'; obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc'
                  · rw [hs'_pc] at h1; cases h1; rfl
                  · rw [hs'_pc] at h2; cases h2
              have hmax0 := k27_idx_le_max numRanks numTokens hval₀
              have hmax' := k27_idx_le_max numRanks numTokens (by rw [hopt'] at hpc'; exact hpc'.1)
              simp only [k27RemOne, hopt₀, hwait₀, hopt', hs'_pc]; omega
            apply Finset.sum_lt_sum
            · intro r _
              by_cases hr : r = r₀
              · subst hr; omega
              · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                have hpc_eq : s'.pc (notifyAgent r) = s.pc (notifyAgent r) := by simp [s', Function.update_of_ne hne]
                have hopt_eq := k27_cursorPC_unique (hpc_eq ▸ hpcOf_spec s' r hinv') (hpcOf_spec s r hinv)
                rw [hpc_eq, hopt_eq]
            · exact ⟨r₀, Finset.mem_univ r₀, hdec⟩
          obtain ⟨rest, g, rrest, hcomp⟩ := ih (meas s') hlt_meas _ s' rs' rfl
          exact ⟨.agent (notifyAgent r₀) :: rest, g, .cons hmv rrest, hcomp⟩

theorem repairedK27_completes (numRanks numTokens : Nat) (σ : DistState) :
    Completes (repairedK27Launch numRanks numTokens repairedK27Variant) σ := by
  obtain ⟨sched, f, run, hcomp⟩ :=
    k27_canCompleteFromEveryPrefix numRanks numTokens repairedK27Variant Bool.false rfl σ [] _ (.nil _)
  exact ⟨sched, f, run, hcomp, repairedK27_drf numRanks numTokens σ sched f run⟩

/-- Backward-scan data invariant for repaired K27 (`v.runBackwardScan = true`) starting from
`PostDispatchSendHeadState numRanks numTokens R σ₀`. -/
def K27ScanInv (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : K27Variant) (wp : Bool) (σ₀ : DistState) (f : Config K27PC) : Prop :=
  ∀ r : Fin numRanks,
    (∀ s b, k27CursorPC numRanks numTokens v wp r (f.pc (notifyAgent r)) (some (.zeroCtrl s b)) →
      ∀ (t : Fin numTokens) (d : Fin numRanks),
        f.mem.cell (sendHeadAddr numRanks r.val t.val d.val) = σ₀.cell (sendHeadAddr numRanks r.val t.val d.val)) ∧
    (∀ d rem lh, (hpc : k27CursorPC numRanks numTokens v wp r (f.pc (notifyAgent r)) (some (.scanLoad d rem lh))) →
      lh = expectedLastHead R r ⟨d, hpc.1.1⟩ rem ∧
      ∀ (t : Fin numTokens) (d' : Fin numRanks),
        (d'.val < d → f.mem.cell (sendHeadAddr numRanks r.val t.val d'.val) = .of .int (k27SendHead R r t d')) ∧
        (d'.val = d → rem ≤ t.val → f.mem.cell (sendHeadAddr numRanks r.val t.val d'.val) = .of .int (k27SendHead R r t d')) ∧
        ((d'.val = d ∧ t.val < rem) ∨ d < d'.val →
          f.mem.cell (sendHeadAddr numRanks r.val t.val d'.val) = σ₀.cell (sendHeadAddr numRanks r.val t.val d'.val))) ∧
    (∀ d k' lh, (hpc : k27CursorPC numRanks numTokens v wp r (f.pc (notifyAgent r)) (some (.scanStore d k' lh))) →
      d ∉ (R.dest r ⟨k', hpc.1.2⟩).map ⟨Fin.val, Fin.val_injective⟩ ∧
      lh = expectedLastHead R r ⟨d, hpc.1.1⟩ (k' + 1) ∧
      ∀ (t : Fin numTokens) (d' : Fin numRanks),
        (d'.val < d → f.mem.cell (sendHeadAddr numRanks r.val t.val d'.val) = .of .int (k27SendHead R r t d')) ∧
        (d'.val = d → k' + 1 ≤ t.val → f.mem.cell (sendHeadAddr numRanks r.val t.val d'.val) = .of .int (k27SendHead R r t d')) ∧
        ((d'.val = d ∧ t.val < k' + 1) ∨ d < d'.val →
          f.mem.cell (sendHeadAddr numRanks r.val t.val d'.val) = σ₀.cell (sendHeadAddr numRanks r.val t.val d'.val))) ∧
    (∀ pc, k27CursorPC numRanks numTokens v wp r (f.pc (notifyAgent r)) (some pc) →
      2 * numRanks + numRanks * (2 * numTokens) ≤ k27Idx numRanks numTokens pc →
      ∀ (t : Fin numTokens) (d' : Fin numRanks),
        f.mem.cell (sendHeadAddr numRanks r.val t.val d'.val) = .of .int (k27SendHead R r t d')) ∧
    (f.pc (notifyAgent r) = none →
      ∀ (t : Fin numTokens) (d' : Fin numRanks),
        f.mem.cell (sendHeadAddr numRanks r.val t.val d'.val) = .of .int (k27SendHead R r t d'))

theorem k27ScanInv_of_run (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (v : K27Variant) (wp : Bool) (hscan : v.runBackwardScan = Bool.true)
    (σ₀ : DistState) (hpost : PostDispatchSendHeadState numRanks numTokens R σ₀)
    {sched : Schedule} {f : Config K27PC}
    (run : Run (k27Launch numRanks numTokens v wp)
      ((k27Launch numRanks numTokens v wp).initial σ₀) sched f) :
    K27ScanInv numRanks numTokens R v wp σ₀ f := by
  have sl := k27_singleton numRanks numTokens v wp
  refine Run.induction_snoc (K27ScanInv numRanks numTokens R v wp σ₀) ?_ ?_ run
  · intro r
    have h0 : k27CursorPC numRanks numTokens v wp r
        ((k27Launch numRanks numTokens v wp).initial σ₀ |>.pc (notifyAgent r)) (some (.zeroCtrl 0 Bool.false)) :=
      ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, k27Launch])⟩
    exact ⟨fun _ _ _ _ _ => rfl,
      (fun _ _ _ hpc => by have := Option.some.inj (k27_cursorPC_unique hpc h0); cases this),
      (fun _ _ _ hpc => by have := Option.some.inj (k27_cursorPC_unique hpc h0); cases this),
      fun pc hpc hge => by
        have := r.isLt
        have := Option.some.inj (k27_cursorPC_unique hpc h0); subst this; simp [k27Idx] at hge; omega,
      fun hn => by simp [Launch.initial, k27Launch] at hn⟩
  · intro cs s u ch r₁ hsc mv
    have hp := sl.no_pending r₁
    have hst := k27StructInv_of_run numRanks numTokens v wp σ₀ r₁
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have hseg : seg = idleSegment a := by rw [hcode]; rfl
      subst hseg; simp [idleSegment] at hsucc; subst hsucc
      have hpc_pres : ∀ (r : Fin numRanks) (pc' : K27PC),
          k27CursorPC numRanks numTokens v wp r
            (Function.update s.pc a (((k27Launch numRanks numTokens v wp).program a).next pc s.mem).cursor (notifyAgent r))
            (some pc') →
          k27CursorPC numRanks numTokens v wp r (s.pc (notifyAgent r)) (some pc') := by
        intro r pc' hpc'
        by_cases hra : notifyAgent r = a
        · rw [hra] at hpc' ⊢; simp only [Function.update_self] at hpc'
          have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
          obtain ⟨opc_s, hpc_s, -⟩ := hst.2.2.2.1 r; rw [hra] at hpc_s
          cases opc_s with
          | none => rw [hpc_s] at atPC; cases atPC
          | some pc_s =>
            obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
            · rw [atPC] at hr_s; cases hr_s
              cases hnx : k27Next numRanks numTokens v wp r pc with
              | finish =>
                simp [k27Launch, hr_eq, hnx, Next.cursor] at hpc'
                obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc' <;> cases ‹_›
              | emitGroup h' t' k' =>
                have ht' : t' = [] := (sl.singleton a pc s.mem h' t' k' (by simp [k27Launch, hr_eq, hnx])).2.1
                subst ht'
                simp only [k27Launch, hr_eq, hnx, Next.cursor] at hpc'
                have hcur0 : k27CursorPC numRanks numTokens v wp r (some (.waiting h' [] k')) (some pc) :=
                  ⟨hval_s, Or.inr ⟨h', k', hnx, rfl⟩⟩
                have heq := Option.some.inj (k27_cursorPC_unique hpc' hcur0)
                subst heq; exact ⟨hval_s, Or.inl atPC⟩
            · rw [atPC] at hw_s; cases hw_s
        · simp only [Function.update_of_ne hra] at hpc'; exact hpc'
      intro r
      refine ⟨fun s' b hpc' => (hsc r).1 s' b (hpc_pres r _ hpc'),
        fun d rem lh hpc' => (hsc r).2.1 d rem lh (hpc_pres r _ hpc'),
        fun d k' lh hpc' => (hsc r).2.2.1 d k' lh (hpc_pres r _ hpc'),
        fun pc' hpc' hge => (hsc r).2.2.2.1 pc' (hpc_pres r pc' hpc') hge,
        fun hn => ?_⟩
      by_cases hra : notifyAgent r = a
      · rw [hra] at hn; simp only [Function.update_self] at hn
        have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
        obtain ⟨opc_s, hpc_s, -⟩ := hst.2.2.2.1 r; rw [hra] at hpc_s
        cases opc_s with
        | none => exact (hsc r).2.2.2.2 (by rw [hra]; exact hpc_s)
        | some pc_s =>
          obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
          · rw [atPC] at hr_s; cases hr_s
            cases pc with
            | done => exact (hsc r).2.2.2.1 .done ⟨trivial, Or.inl (by rw [hra]; exact atPC)⟩ (by simp [k27Idx])
            | scanLoad _ rem _ =>
              cases rem with
              | zero => simp [k27PCValid] at hval_s
              | succ _ => simp [k27Launch, hr_eq, k27Next, Next.cursor] at hn
            | _ => simp [k27Launch, hr_eq, k27Next, Next.cursor] at hn
          · rw [atPC] at hw_s; cases hw_s
      · simp only [Function.update_of_ne hra] at hn; exact (hsc r).2.2.2.2 hn
    | @fire a h t k final vals atPC _ hevs =>
      have hr_some : ∃ r : Fin numRanks, a = notifyAgent r := by
        cases hr : notifyRank? numRanks a with
        | none => rw [hst.1 a hr] at atPC; cases atPC
        | some r => exact ⟨r, (notifyRank?_eq_some_iff).mp hr⟩
      obtain ⟨r₀, rfl⟩ := hr_some
      obtain ⟨opc₀, hpc₀, -⟩ := hst.2.2.2.1 r₀
      cases opc₀ with
      | none => rw [hpc₀] at atPC; cases atPC
      | some pc₀ =>
        obtain ⟨hval₀, hready | ⟨h', k', hnx₀, hwait₀⟩⟩ := hpc₀
        · rw [atPC] at hready; cases hready
        · rw [atPC] at hwait₀
          simp only [Option.some.injEq, Cursor.waiting.injEq] at hwait₀
          obtain ⟨rfl, rfl, rfl⟩ := hwait₀
          cases hevs with
          | cons _ _ _ hfire hrest =>
            cases hrest
            have hnew_pc : ∀ (pc_next pc' : K27PC),
                k27CursorPC numRanks numTokens v wp r₀ (some (.ready pc_next)) (some pc') → pc' = pc_next := by
              intro pc_next pc' hc; obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := hc
              · cases hr; rfl
              · cases hw
            cases pc₀ with
            | zeroCtrl s' isTail =>
              simp only [k27PCValid] at hval₀; simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              have hcell_ne_sh : ∀ (r : Fin numRanks) (tok : Fin numTokens) (d' : Fin numRanks),
                  (notifyCellWrites.put s.mem (if isTail then tailAddr s' r₀.val else headAddr s' r₀.val) (.of .nat 0)).cell
                    (sendHeadAddr numRanks r.val tok.val d'.val) =
                  s.mem.cell (sendHeadAddr numRanks r.val tok.val d'.val) := fun r tok d' => by
                cases isTail
                · exact DistState.cell_putCell_ne _ (headAddr_ne_sendHeadAddr _ _ _ _ _ _).symm _
                · exact DistState.cell_putCell_ne _ (tailAddr_ne_sendHeadAddr _ _ _ _ _ _).symm _
              have hsh_old := (hsc r₀).1 s' isTail ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩
              intro r
              by_cases hr : r = r₀
              · subst hr
                refine ⟨fun _ _ _ tok d' => (hcell_ne_sh r tok d').trans (hsh_old tok d'),
                  fun d rem lh hpc' => ?_,
                  (fun _ _ _ hpc' => by
                    simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; cases isTail
                    · cases h
                    · by_cases hs1 : s' + 1 < numRanks
                      · simp [hs1] at h
                      · by_cases hnt : 0 < numTokens <;> simp [hs1, hscan, hnt] at h),
                  fun pc' hpc' hge tok d' => ?_,
                  fun hn => by simp at hn⟩
                · simp only [Function.update_self] at hpc'
                  have h := hnew_pc _ _ hpc'
                  cases isTail
                  · cases h
                  · simp only [Bool.not_true, Bool.false_eq_true, ite_false] at h
                    by_cases hs1 : s' + 1 < numRanks
                    · simp [hs1] at h
                    · by_cases hnt : 0 < numTokens
                      · simp only [hs1, ite_false, hscan, hnt, decide_true, Bool.and_self, ite_true] at h
                        cases h
                        refine ⟨(expectedLastHead_end R r ⟨0, Nat.zero_lt_of_lt r.isLt⟩).symm, fun tok d' =>
                          ⟨fun hlt => by omega, fun _ hge => absurd hge (by omega),
                           fun _ => (hcell_ne_sh r tok d').trans (hsh_old tok d')⟩⟩
                      · simp [hs1, hscan, hnt] at h
                · simp only [Function.update_self] at hpc'
                  have h := hnew_pc _ _ hpc'
                  cases isTail
                  · simp only [Bool.not_false, ite_true] at h; subst h; simp [k27Idx] at hge; omega
                  · simp only [Bool.not_true, Bool.false_eq_true, ite_false] at h
                    by_cases hs1 : s' + 1 < numRanks
                    · simp [hs1] at h; subst h; simp [k27Idx] at hge; omega
                    · by_cases hnt : 0 < numTokens
                      · simp [hs1, hscan, hnt] at h; subst h
                        simp only [k27Idx, Nat.zero_mul, Nat.sub_self, Nat.add_zero] at hge
                        have : 1 ≤ numRanks * (2 * numTokens) := Nat.mul_pos (Nat.zero_lt_of_lt r.isLt) (by omega)
                        omega
                      · exact absurd tok.isLt (by omega)
              · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                refine ⟨fun s'' b hpc' tok d' => by
                    simp only [Function.update_of_ne hne] at hpc'
                    exact (hcell_ne_sh r tok d').trans ((hsc r).1 s'' b hpc' tok d'),
                  fun d rem lh hpc' => by
                    simp only [Function.update_of_ne hne] at hpc'
                    obtain ⟨hlh, hcells⟩ := (hsc r).2.1 d rem lh hpc'
                    exact ⟨hlh, fun tok d' => ⟨fun h1 => (hcell_ne_sh r tok d').trans ((hcells tok d').1 h1),
                      fun h1 h2 => (hcell_ne_sh r tok d').trans ((hcells tok d').2.1 h1 h2),
                      fun h1 => (hcell_ne_sh r tok d').trans ((hcells tok d').2.2 h1)⟩⟩,
                  fun d k' lh hpc' => by
                    simp only [Function.update_of_ne hne] at hpc'
                    obtain ⟨hnd, hlh, hcells⟩ := (hsc r).2.2.1 d k' lh hpc'
                    exact ⟨hnd, hlh, fun tok d' => ⟨fun h1 => (hcell_ne_sh r tok d').trans ((hcells tok d').1 h1),
                      fun h1 h2 => (hcell_ne_sh r tok d').trans ((hcells tok d').2.1 h1 h2),
                      fun h1 => (hcell_ne_sh r tok d').trans ((hcells tok d').2.2 h1)⟩⟩,
                  fun pc' hpc' hge tok d' => by
                    simp only [Function.update_of_ne hne] at hpc'
                    exact (hcell_ne_sh r tok d').trans ((hsc r).2.2.2.1 pc' hpc' hge tok d'),
                  fun hn tok d' => by
                    simp only [Function.update_of_ne hne] at hn
                    exact (hcell_ne_sh r tok d').trans ((hsc r).2.2.2.2 hn tok d')⟩
            | scanLoad d rem lh =>
              cases rem with
              | zero => simp [k27PCValid] at hval₀
              | succ k' =>
                simp only [k27PCValid] at hval₀; simp only [k27Next, Next.emitGroup.injEq] at hnx₀
                obtain ⟨rfl, -, rfl⟩ := hnx₀
                cases hfire
                obtain ⟨hlh, hcells⟩ := (hsc r₀).2.1 d (k' + 1) lh ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩
                let df : Fin numRanks := ⟨d, hval₀.1⟩
                let tk : Fin numTokens := ⟨k', by omega⟩
                have hcell_cur : s.mem.cell (sendHeadAddr numRanks r₀.val k' d) =
                    σ₀.cell (sendHeadAddr numRanks r₀.val k' d) :=
                  (hcells tk df).2.2 (Or.inl ⟨rfl, by simp [tk]⟩)
                intro r
                by_cases hr : r = r₀
                · subst hr
                  -- Case split on whether `df ∈ R.dest r tk`!
                  by_cases hmem : df ∈ R.dest r tk
                  · have hv_eq : s.mem.cell (sendHeadAddr numRanks r.val k' d) = .of .int (pos R r df k' : Int) :=
                      hcell_cur.trans ((hpost.2 r tk df).1 hmem)
                    have hval_ge : (0 : Int) ≤ (((s.mem.cell (sendHeadAddr numRanks r.val k' d)).readAs .int).getD (-1)) := by
                      rw [hv_eq, MemCell.readAs_of_same, Option.getD_some]; exact Int.natCast_nonneg _
                    have htonat : (((s.mem.cell (sendHeadAddr numRanks r.val k' d)).readAs .int).getD (-1)).toNat = pos R r df k' := by
                      rw [hv_eq, MemCell.readAs_of_same, Option.getD_some]; rfl
                    have htok_k27 : s.mem.cell (sendHeadAddr numRanks r.val k' d) = .of .int (k27SendHead R r tk df) := by
                      rw [hv_eq]; simp [k27SendHead, hmem, tk]
                    have hge_k : ∀ (tok : Fin numTokens), k' ≤ tok.val →
                        s.mem.cell (sendHeadAddr numRanks r.val tok.val d) = .of .int (k27SendHead R r tok df) := by
                      intro tok hge
                      by_cases heq : tok.val = k'
                      · have : tok = tk := Fin.ext heq; subst this; exact htok_k27
                      · exact (hcells tok df).2.1 rfl (by omega)
                    refine ⟨(fun _ _ hpc' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; simp only [hval_ge, ite_true] at h
                        split at h
                        · cases h
                        · split at h <;> cases h),
                      fun d₂ rem₂ lh₂ hpc' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; simp only [hval_ge, ite_true] at h
                        by_cases hk0 : k' > 0
                        · simp only [hk0, ite_true] at h; cases h
                          refine ⟨htonat.trans (expectedLastHead_step_mem R r df tk hmem).symm, fun tok d' =>
                            ⟨(hcells tok d').1, fun hd' hge => by
                                have : d' = df := Fin.ext hd'; subst this; exact hge_k tok hge,
                             fun h' => (hcells tok d').2.2 (h'.imp (fun ⟨h1, h2⟩ => ⟨h1, by omega⟩) id)⟩⟩
                        · simp only [hk0, ite_false] at h
                          by_cases hd1 : d + 1 < numRanks
                          · simp only [hd1, ite_true] at h; cases h
                            refine ⟨(expectedLastHead_end R r ⟨d + 1, hd1⟩).symm, fun tok d' =>
                              ⟨fun hlt => by
                                  by_cases hd' : d'.val = d
                                  · have : d' = df := Fin.ext hd'; subst this; exact hge_k tok (by omega)
                                  · exact (hcells tok d').1 (by omega),
                               fun _ hge => absurd hge (by omega),
                               fun h' => (hcells tok d').2.2 (Or.inr (by rcases h' with ⟨h1, -⟩ | h2 <;> omega))⟩⟩
                          · simp [hd1] at h,
                      (fun _ _ _ hpc' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; simp only [hval_ge, ite_true] at h
                        split at h
                        · cases h
                        · split at h <;> cases h),
                      fun pc' hpc' hge tok d' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; simp only [hval_ge, ite_true] at h
                        by_cases hk0 : k' > 0
                        · simp only [hk0, ite_true] at h; subst h
                          have hmul : (d + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                            Nat.mul_le_mul_right _ (by omega)
                          simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hge hmul; omega
                        · simp only [hk0, ite_false] at h
                          by_cases hd1 : d + 1 < numRanks
                          · simp only [hd1, ite_true] at h; subst h
                            have hmul : (d + 1 + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                              Nat.mul_le_mul_right _ (by omega)
                            simp only [k27Idx, Nat.sub_self, Nat.mul_zero, Nat.add_zero, Nat.add_mul, Nat.one_mul] at hge hmul
                            omega
                          · by_cases hd' : d'.val = d
                            · have : d' = df := Fin.ext hd'; subst this; exact hge_k tok (by omega)
                            · exact (hcells tok d').1 (by omega),
                      fun hn => by simp at hn⟩
                  · obtain ⟨z, hz, hv_eq0⟩ := (hpost.2 r tk df).2 hmem
                    have hv_eq : s.mem.cell (sendHeadAddr numRanks r.val k' d) = .of .int z := hcell_cur.trans hv_eq0
                    have hnotge : ¬ (0 : Int) ≤ (((s.mem.cell (sendHeadAddr numRanks r.val k' d)).readAs .int).getD (-1)) := by
                      rw [hv_eq, MemCell.readAs_of_same, Option.getD_some]; omega
                    refine ⟨fun _ _ hpc' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; simp [hnotge] at h,
                      fun _ _ _ hpc' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; simp [hnotge] at h,
                      fun d₂ k₂ lh₂ hpc' => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; simp only [hnotge, ite_false] at h; cases h
                        refine ⟨?_, hlh, hcells⟩
                        intro hmap
                        simp only [Finset.mem_map, Function.Embedding.coeFn_mk] at hmap
                        obtain ⟨x, hx, hxv⟩ := hmap
                        exact hmem ((Fin.ext (b := df) hxv) ▸ hx),
                      fun pc' hpc' hge => by
                        simp only [Function.update_self] at hpc'
                        have h := hnew_pc _ _ hpc'; simp only [hnotge, ite_false] at h; subst h
                        have hmul : (d + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                          Nat.mul_le_mul_right _ (by omega)
                        simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hge hmul; omega,
                      fun hn => by simp at hn⟩
                · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                  simp only [Function.update_of_ne hne]; exact hsc r
            | scanStore d k' lh =>
              simp only [k27PCValid] at hval₀; simp only [k27Next, Next.emitGroup.injEq] at hnx₀
              obtain ⟨rfl, -, rfl⟩ := hnx₀
              cases hfire
              obtain ⟨hnd_map, hlh, hcells⟩ := (hsc r₀).2.2.1 d k' lh ⟨hval₀, Or.inr ⟨_, _, rfl, atPC⟩⟩
              let df : Fin numRanks := ⟨d, hval₀.1⟩
              let tk : Fin numTokens := ⟨k', hval₀.2⟩
              have hnd : df ∉ R.dest r₀ tk := fun h =>
                hnd_map (Finset.mem_map.mpr ⟨df, h, rfl⟩)
              have hval_k27 : (-(lh : Int) - 1) = k27SendHead R r₀ tk df := by
                rw [hlh]; exact (k27SendHead_eq_neg_expectedLastHead R r₀ df tk hnd).symm
              have hge_k : ∀ (tok : Fin numTokens), k' ≤ tok.val →
                  (notifyCellWrites.put s.mem (sendHeadAddr numRanks r₀.val k' d) (.of .int (-(lh : Int) - 1))).cell
                    (sendHeadAddr numRanks r₀.val tok.val d) = .of .int (k27SendHead R r₀ tok df) := by
                intro tok hge
                by_cases heq : tok.val = k'
                · have : tok = tk := Fin.ext heq; subst this
                  simp [notifyCellWrites, Protocol.Examples.writes, hval_k27, tk]
                · have hne_a : sendHeadAddr numRanks r₀.val tok.val d ≠ sendHeadAddr numRanks r₀.val k' d :=
                    fun e => heq (sendHeadAddr_inj hval₀.1 hval₀.1 e).2.1
                  exact (DistState.cell_putCell_ne _ hne_a _).trans ((hcells tok df).2.1 rfl (by omega))
              have hcell_ne_other_d : ∀ (tok : Fin numTokens) (d' : Fin numRanks), d'.val ≠ d →
                  (notifyCellWrites.put s.mem (sendHeadAddr numRanks r₀.val k' d) (.of .int (-(lh : Int) - 1))).cell
                    (sendHeadAddr numRanks r₀.val tok.val d'.val) =
                  s.mem.cell (sendHeadAddr numRanks r₀.val tok.val d'.val) := fun tok d' hne =>
                DistState.cell_putCell_ne _ (fun e => hne (sendHeadAddr_inj d'.isLt hval₀.1 e).2.2) _
              intro r
              by_cases hr : r = r₀
              · subst hr
                refine ⟨(fun _ _ hpc' => by
                    simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; split at h
                    · cases h
                    · split at h <;> cases h),
                  fun d₂ rem₂ lh₂ hpc' => by
                    simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    by_cases hk0 : k' > 0
                    · simp only [hk0, ite_true] at h; cases h
                      refine ⟨hlh.trans (expectedLastHead_step_not_mem R r df tk hnd).symm, fun tok d' =>
                        ⟨fun hlt => (hcell_ne_other_d tok d' (by omega)).trans ((hcells tok d').1 hlt),
                         fun hd' hge => by have : d' = df := Fin.ext hd'; subst this; exact hge_k tok hge,
                         fun h' => by
                           have hne_a : sendHeadAddr numRanks r.val tok.val d'.val ≠ sendHeadAddr numRanks r.val k' d := by
                             intro e; obtain ⟨-, ht, hd'⟩ := sendHeadAddr_inj d'.isLt hval₀.1 e
                             rcases h' with ⟨-, hlt⟩ | hgt <;> omega
                           exact (DistState.cell_putCell_ne _ hne_a _).trans
                             ((hcells tok d').2.2 (h'.imp (fun ⟨h1, h2⟩ => ⟨h1, by omega⟩) id))⟩⟩
                    · simp only [hk0, ite_false] at h
                      by_cases hd1 : d + 1 < numRanks
                      · simp only [hd1, ite_true] at h; cases h
                        refine ⟨(expectedLastHead_end R r ⟨d + 1, hd1⟩).symm, fun tok d' =>
                          ⟨fun hlt => by
                              by_cases hd' : d'.val = d
                              · have : d' = df := Fin.ext hd'; subst this; exact hge_k tok (by omega)
                              · exact (hcell_ne_other_d tok d' hd').trans ((hcells tok d').1 (by omega)),
                           fun _ hge => absurd hge (by omega),
                           fun h' => (hcell_ne_other_d tok d' (by rcases h' with ⟨h1, -⟩ | h2 <;> omega)).trans
                             ((hcells tok d').2.2 (Or.inr (by rcases h' with ⟨h1, -⟩ | h2 <;> omega)))⟩⟩
                      · simp [hd1] at h,
                  (fun _ _ _ hpc' => by
                    simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'; split at h
                    · cases h
                    · split at h <;> cases h),
                  fun pc' hpc' hge tok d' => by
                    simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    by_cases hk0 : k' > 0
                    · simp only [hk0, ite_true] at h; subst h
                      have hmul : (d + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                        Nat.mul_le_mul_right _ (by omega)
                      simp only [k27Idx, Nat.add_mul, Nat.one_mul] at hge hmul; omega
                    · simp only [hk0, ite_false] at h
                      by_cases hd1 : d + 1 < numRanks
                      · simp only [hd1, ite_true] at h; subst h
                        have hmul : (d + 1 + 1) * (2 * numTokens) ≤ numRanks * (2 * numTokens) :=
                          Nat.mul_le_mul_right _ (by omega)
                        simp only [k27Idx, Nat.sub_self, Nat.mul_zero, Nat.add_zero, Nat.add_mul, Nat.one_mul] at hge hmul
                        omega
                      · by_cases hd' : d'.val = d
                        · have : d' = df := Fin.ext hd'; subst this; exact hge_k tok (by omega)
                        · exact (hcell_ne_other_d tok d' hd').trans ((hcells tok d').1 (by omega)),
                  fun hn => by simp at hn⟩
              · have hne : notifyAgent r ≠ notifyAgent r₀ := fun e => hr (notifyAgent_injective e)
                have hcell_ne_r : ∀ (tok : Fin numTokens) (d' : Fin numRanks),
                    (notifyCellWrites.put s.mem (sendHeadAddr numRanks r₀.val k' d) (.of .int (-(lh : Int) - 1))).cell
                      (sendHeadAddr numRanks r.val tok.val d'.val) =
                    s.mem.cell (sendHeadAddr numRanks r.val tok.val d'.val) := fun tok d' =>
                  DistState.cell_putCell_ne _ (fun e => hr (Fin.ext (sendHeadAddr_inj d'.isLt hval₀.1 e).1)) _
                simp only [Function.update_of_ne hne]
                exact ⟨fun s' b hpc' tok d' => (hcell_ne_r tok d').trans ((hsc r).1 s' b hpc' tok d'),
                  fun d' rem' lh' hpc' => by
                    obtain ⟨h1, h2⟩ := (hsc r).2.1 d' rem' lh' hpc'
                    exact ⟨h1, fun tok d'' => ⟨fun h => (hcell_ne_r tok d'').trans ((h2 tok d'').1 h),
                      fun h h' => (hcell_ne_r tok d'').trans ((h2 tok d'').2.1 h h'),
                      fun h => (hcell_ne_r tok d'').trans ((h2 tok d'').2.2 h)⟩⟩,
                  fun d' k'' lh' hpc' => by
                    obtain ⟨h0, h1, h2⟩ := (hsc r).2.2.1 d' k'' lh' hpc'
                    exact ⟨h0, h1, fun tok d'' => ⟨fun h => (hcell_ne_r tok d'').trans ((h2 tok d'').1 h),
                      fun h h' => (hcell_ne_r tok d'').trans ((h2 tok d'').2.1 h h'),
                      fun h => (hcell_ne_r tok d'').trans ((h2 tok d'').2.2 h)⟩⟩,
                  fun pc' hpc' hge tok d'' => (hcell_ne_r tok d'').trans ((hsc r).2.2.2.1 pc' hpc' hge tok d''),
                  fun hn tok d'' => (hcell_ne_r tok d'').trans ((hsc r).2.2.2.2 hn tok d'')⟩
            | barrierArrive =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀; cases hfire
              intro r
              by_cases hr : r = r₀
              · subst hr
                exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                  (fun _ _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                  (fun _ _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                  fun _ _ _ => (hsc r).2.2.2.1 .barrierArrive ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k27Idx]),
                  fun hn => by simp at hn⟩
              · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hsc r
            | barrierWait =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀; cases hfire
              intro r
              by_cases hr : r = r₀
              · subst hr
                exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; have h := hnew_pc _ _ hpc'; cases wp <;> cases h),
                  (fun _ _ _ hpc' => by simp only [Function.update_self] at hpc'; have h := hnew_pc _ _ hpc'; cases wp <;> cases h),
                  (fun _ _ _ hpc' => by simp only [Function.update_self] at hpc'; have h := hnew_pc _ _ hpc'; cases wp <;> cases h),
                  fun _ _ _ => (hsc r).2.2.2.1 .barrierWait ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k27Idx]),
                  fun hn => by simp at hn⟩
              · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hsc r
            | peerProbe =>
              simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀; cases hfire
              intro r
              by_cases hr : r = r₀
              · subst hr
                exact ⟨(fun _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                  (fun _ _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                  (fun _ _ _ hpc' => by simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'),
                  fun _ _ _ => (hsc r).2.2.2.1 .peerProbe ⟨trivial, Or.inr ⟨_, _, rfl, atPC⟩⟩ (by simp [k27Idx]),
                  fun hn => by simp at hn⟩
              · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))]; exact hsc r
            | done => simp [k27Next] at hnx₀
    | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout

/-- `ImplementsAll` for repaired K27: from ANY `PostDispatchSendHeadState numRanks numTokens R σ`,
EVERY complete run ends in `AfterNotifyCombineState numRanks numTokens R f.mem` (and hence
`AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f.mem)`). -/
theorem repairedK27_implementsAll (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) (hpost : PostDispatchSendHeadState numRanks numTokens R σ) :
    ImplementsAll (repairedK27Launch numRanks numTokens repairedK27Variant) σ
      (fun f => AfterNotifyCombineState numRanks numTokens R f.mem ∧
        AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f.mem)) := by
  refine ⟨⟨repairedK27_soundLaunch numRanks numTokens repairedK27Variant,
    repairedK27_drf numRanks numTokens σ,
    fun _ _ run => k27_noFault numRanks numTokens repairedK27Variant Bool.false rfl σ run⟩, ?_⟩
  intro sched f run hcomp
  have sl := k27_singleton numRanks numTokens repairedK27Variant Bool.false
  have hst := k27StructInv_of_run numRanks numTokens repairedK27Variant Bool.false σ run
  have hsc := k27ScanInv_of_run numRanks numTokens R repairedK27Variant Bool.false rfl σ hpost run
  have hstate : AfterNotifyCombineState numRanks numTokens R f.mem :=
    ⟨(sl.run_invariants run).2.1.trans hpost.1,
     fun s d => (hst.2.2.2.2.1 d).2.2 (hcomp.1 (notifyAgent d)) s,
     fun s t d => (hsc s).2.2.2.2 (hcomp.1 (notifyAgent s)) t d⟩
  exact ⟨hstate, hstate.toView⟩

/-- Cross-rank `HB` visibility for repaired K27 (`DC:39`): every combine `head`/`tail`
zeroing store on rank `d` happens-before every peer rank `peer`'s barrier exit. -/
theorem repairedK27_cross_rank_hb (numRanks numTokens : Nat) (σ : DistState)
    {sched : Schedule} {f : Config K27PC}
    (run : Run (repairedK27Launch numRanks numTokens repairedK27Variant)
      ((repairedK27Launch numRanks numTokens repairedK27Variant).initial σ) sched f)
    (hcomp : Complete f) (s d : Fin numRanks) {i : Nat} {o : Occurrence} {p : Addr}
    (hi : f.history[i]? = some o)
    (hacc : (p = headAddr s.val d.val ∧ o.access p .store .plain) ∨
            (p = tailAddr s.val d.val ∧ o.access p .store .plain)) :
    ∀ peer : Fin numRanks,
      ∃ j, (f.history[j]? >>= Occurrence.event?) =
        some (notifyAgent peer, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ∧
        HB (repairedK27Launch numRanks numTokens repairedK27Variant) f.history p i j := by
  intro peer
  have sl := k27_singleton numRanks numTokens repairedK27Variant Bool.false
  have hsound := repairedK27_soundLaunch numRanks numTokens repairedK27Variant
  have hinv := k27StructInv_of_run numRanks numTokens repairedK27Variant Bool.false σ run
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hnoComp := sl.no_complete run (k27_noCompEmit numRanks numTokens repairedK27Variant Bool.false)
  obtain ⟨opc_p, hpc_p, hbar_p⟩ := hinv.2.2.2.1 peer
  have hopt_p := k27_cursorPC_unique (opc₂ := none) hpc_p (hcomp.1 (notifyAgent peer)); subst hopt_p
  have hwait_mem : (notifyAgent peer, .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire)) ∈ f.trace := by
    change (notifyAgent peer, .wait (.rendezvous 2) .ge (1 * numRanks) repairedK27Variant.barrierExitMode) ∈ f.trace
    rw [← mem_barrierTraceOf_wait_iff, hbar_p]; simp [expectedTwoRoundBar, notifyBarrierCounter]
  obtain ⟨j, -, hj_ev⟩ := exists_history_idx_of_trace_mem hwait_mem
  obtain ⟨opc_d, hpc_d, hbar_d⟩ := hinv.2.2.2.1 d
  have hopt_d := k27_cursorPC_unique (opc₂ := none) hpc_d (hcomp.1 (notifyAgent d)); subst hopt_d
  have harr1 : 1 ≤ (f.history.filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = notifyAgent d ∧
        ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) := by
    rw [k27_countP_eq_arrivals numRanks numTokens repairedK27Variant Bool.false hinv d,
      arrivals_of_expectedTwoRoundBar numRanks (.atomic .sys .acquire) (notifyAgent d) hbar_d]
  obtain ⟨i_arr, -, hi_arr_ev, hi_arr_cnt⟩ :=
    exists_kth_bump_idx_of_noDel (fun o' ho' => (hrun_hist o' ho').2.1) hnoComp (by decide) harr1
  obtain ⟨xa, hxa, hexa⟩ := Option.bind_eq_some_iff.mp hi_arr_ev
  have hre := roundEdge_of_barrier hsound run (id := 2) (k := 1) (i := i_arr) (j := j)
    (a := notifyAgent d) (b := notifyAgent peer) (m := .atomic .sys .release) (m' := .atomic .sys .acquire)
    (members := notifyRoster numRanks) (p := p)
    (by simp [k27Launch, notifyBarrierCounter]) (notifyRoster_nodup numRanks)
    (mem_notifyRoster d) (mem_notifyRoster peer) rfl (by decide) hi_arr_ev
    (by rw [notifyRoster_length]; exact hj_ev)
    (fun o' ho' ae hae bm hbm hbc => by
      have hmem_tr : ae ∈ f.trace := List.mem_filterMap.mpr ⟨o', ho', hae⟩
      obtain ⟨r, hr⟩ := hinv.2.1 ae hmem_tr
      have hbm_eq := (hinv.2.2.1 ae hmem_tr).1 bm hbm (by rw [hbc]; trivial)
      have hae_ev : ae.2 = .bump ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩ := by
        cases hev : ae.2 with
        | bump bm' => simp [hev, Event.bump?] at hbm; rw [hbm, hbm_eq]; rfl
        | complete tr => exact absurd (by rw [hae]; congr 1; exact Prod.ext rfl hev) (hnoComp o' ho' ae.1 tr)
        | _ => simp [hev, Event.bump?] at hbm
      exact ⟨hr ▸ mem_notifyRoster r, hae_ev⟩)
    hi_arr_cnt (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
  have hcnt0 : ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
      (fun ae => decide (ae.1 = notifyAgent d ∧
        ae.2.bump? = some ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩)) = 0 := by
    rcases hacc with ⟨rfl, ha⟩ | ⟨rfl, ha⟩
    · exact (hinv.2.2.2.2.2 i o hi).2.1 s d (Or.inl ha)
    · exact (hinv.2.2.2.2.2 i o hi).2.1 s d (Or.inr ha)
  have hi_lt_arr : i < i_arr := by
    by_contra hge
    have hpre : f.history.take (i_arr + 1) <+: f.history.take (i + 1) := by
      refine ⟨(f.history.take (i + 1)).drop (i_arr + 1), ?_⟩
      have ht : f.history.take (i_arr + 1) = (f.history.take (i + 1)).take (i_arr + 1) := by
        rw [List.take_take, Nat.min_eq_left (by omega)]
      rw [ht]; exact List.take_append_drop _ _
    have hmono :
        ((f.history.take (i_arr + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent d ∧
            ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) ≤
        ((f.history.take (i + 1)).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = notifyAgent d ∧
            ae.2.bump? = some ⟨.rendezvous 2, .add, 1, .atomic .sys .release⟩)) :=
      (hpre.sublist.filterMap _).countP_le
    dsimp only [notifyBarrierCounter] at hcnt0
    have h10 : 1 ≤ 0 := Nat.le_trans (Nat.le_of_eq hi_arr_cnt.symm) (Nat.le_trans hmono (Nat.le_of_eq hcnt0))
    omega
  have ho_own : o.owner = notifyAgent d := by
    rcases hacc with ⟨rfl, ha⟩ | ⟨rfl, ha⟩
    · rcases (hinv.2.2.2.2.2 i o hi).1 .store (headAddr s.val d.val) .plain ha with
        ⟨_, d', heq | heq, hown, -, -⟩ | ⟨_, _, _, heq, -, -⟩ | ⟨_, _, -, hkl, -⟩
      · have : d = d' := Fin.ext (headAddr_inj heq).2; rw [hown, this]
      · exact absurd heq (headAddr_ne_tailAddr _ _ _ _)
      · exact absurd heq (headAddr_ne_sendHeadAddr _ _ _ _ _ _)
      · cases hkl
    · rcases (hinv.2.2.2.2.2 i o hi).1 .store (tailAddr s.val d.val) .plain ha with
        ⟨_, d', heq | heq, hown, -, -⟩ | ⟨_, _, _, heq, -, -⟩ | ⟨_, _, -, hkl, -⟩
      · exact absurd heq (headAddr_ne_tailAddr _ _ _ _).symm
      · have : d = d' := Fin.ext (tailAddr_inj heq).2; rw [hown, this]
      · exact absurd heq (tailAddr_ne_sendHeadAddr _ _ _ _ _ _)
      · cases hkl
  have hxa_own : xa.owner = notifyAgent d := by
    cases xa with
    | segment => simp [Occurrence.event?] at hexa
    | issued _ em => simp [Occurrence.event?] at hexa; exact hexa.1
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hxa)).2.1 a t st)
  have hpo : HB (repairedK27Launch numRanks numTokens repairedK27Variant) f.history p i i_arr :=
    hb_of_program_order hi hxa hi_lt_arr
      (ho_own ▸ (hrun_hist o (List.mem_of_getElem? hi)).1)
      (hxa_own ▸ (hrun_hist xa (List.mem_of_getElem? hxa)).1)
  exact ⟨j, hj_ev, hpo.trans hre.2.2⟩

/-- Bundled unconditional S4 correctness theorem for repaired K27
(`cached_notify_combine_main`, `DC:25–71`). -/
theorem repairedK27_correct (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens)
    (σ : DistState) (hpost : PostDispatchSendHeadState numRanks numTokens R σ) :
    SoundLaunch (repairedK27Launch numRanks numTokens repairedK27Variant) ∧
    DRF (repairedK27Launch numRanks numTokens repairedK27Variant) σ ∧
    (∀ sched f, Run (repairedK27Launch numRanks numTokens repairedK27Variant)
      ((repairedK27Launch numRanks numTokens repairedK27Variant).initial σ) sched f →
      ¬ Fault (repairedK27Launch numRanks numTokens repairedK27Variant) f) ∧
    CanCompleteFromEveryPrefix (repairedK27Launch numRanks numTokens repairedK27Variant) σ ∧
    Completes (repairedK27Launch numRanks numTokens repairedK27Variant) σ ∧
    ImplementsAll (repairedK27Launch numRanks numTokens repairedK27Variant) σ
      (fun f => AfterNotifyCombineState numRanks numTokens R f.mem ∧
        AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f.mem)) :=
  ⟨repairedK27_soundLaunch numRanks numTokens repairedK27Variant,
   repairedK27_drf numRanks numTokens σ,
   fun _ _ run => k27_noFault numRanks numTokens repairedK27Variant Bool.false rfl σ run,
   k27_canCompleteFromEveryPrefix numRanks numTokens repairedK27Variant Bool.false rfl σ,
   repairedK27_completes numRanks numTokens σ,
   repairedK27_implementsAll numRanks numTokens R σ hpost⟩

/-! ## 3. Combined K25/K26 + Repaired K27 `AfterNotify` Discharge (No `PostDispatchSendHead` or `InitSendHeadNeg` Premise!) -/

/-- **Combined K25/K26 → Repaired K27 `AfterNotify` Discharge:** starting from ANY initial
state `σ₀` with `σ₀.numRanks = numRanks` (NO `PostDispatchSendHead` premise and NO
`InitSendHeadNeg` premise; matches `torch.empty` at `DD:841`!), EVERY complete run of
`k25SendHeadLaunch` followed by EVERY complete run of `repairedK27Launch` is `SoundLaunch`,
`DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, and unconditionally ends in
`AfterNotifyCombineState` and `AfterNotifyCombine R`! -/
theorem k25_then_repairedK27_discharges_afterNotify (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ₀ : DistState)
    (hnum : σ₀.numRanks = numRanks) :
    SoundLaunch (k25SendHeadLaunch numRanks numTokens R) ∧
    SoundLaunch (repairedK27Launch numRanks numTokens repairedK27Variant) ∧
    Completes (k25SendHeadLaunch numRanks numTokens R) σ₀ ∧
    ∀ sched₁ f₁,
      Run (k25SendHeadLaunch numRanks numTokens R)
        ((k25SendHeadLaunch numRanks numTokens R).initial σ₀) sched₁ f₁ →
      Complete f₁ →
      Completes (repairedK27Launch numRanks numTokens repairedK27Variant) f₁.mem ∧
      ImplementsAll (repairedK27Launch numRanks numTokens repairedK27Variant) f₁.mem
        (fun f₂ => AfterNotifyCombineState numRanks numTokens R f₂.mem ∧
          AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f₂.mem)) := by
  refine ⟨k25SendHead_soundLaunch numRanks numTokens R,
    repairedK27_soundLaunch numRanks numTokens repairedK27Variant,
    k25SendHead_completes numRanks numTokens R σ₀, ?_⟩
  intro sched₁ f₁ run₁ hcomp₁
  have hpost₁ : PostDispatchSendHeadState numRanks numTokens R f₁.mem :=
    ((k25SendHead_implementsAll numRanks numTokens R σ₀ hnum).2 sched₁ f₁ run₁ hcomp₁).1
  exact ⟨repairedK27_completes numRanks numTokens f₁.mem,
    repairedK27_implementsAll numRanks numTokens R f₁.mem hpost₁⟩

/-- Existential end-to-end witness: from ANY `σ₀` with `σ₀.numRanks = numRanks` (no
`InitSendHeadNeg` premise), there exist completing, race-free runs of K25/K26 `send_head` and
repaired K27 whose final state satisfies `AfterNotifyCombineState` and `AfterNotifyCombine R`. -/
theorem k25_then_repairedK27_completes_to_afterNotify (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ₀ : DistState)
    (hnum : σ₀.numRanks = numRanks) :
    ∃ sched₁ f₁ sched₂ f₂,
      Run (k25SendHeadLaunch numRanks numTokens R)
        ((k25SendHeadLaunch numRanks numTokens R).initial σ₀) sched₁ f₁ ∧
      Complete f₁ ∧ ¬ DataRace (k25SendHeadLaunch numRanks numTokens R) f₁.history ∧
      Run (repairedK27Launch numRanks numTokens repairedK27Variant)
        ((repairedK27Launch numRanks numTokens repairedK27Variant).initial f₁.mem) sched₂ f₂ ∧
      Complete f₂ ∧ ¬ DataRace (repairedK27Launch numRanks numTokens repairedK27Variant) f₂.history ∧
      AfterNotifyCombineState numRanks numTokens R f₂.mem ∧
      AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f₂.mem) := by
  have hmain := k25_then_repairedK27_discharges_afterNotify numRanks numTokens R σ₀ hnum
  obtain ⟨sched₁, f₁, run₁, hcomp₁, hdrf₁⟩ := hmain.2.2.1
  obtain ⟨hcomp₂_ex, himpl₂⟩ := hmain.2.2.2 sched₁ f₁ run₁ hcomp₁
  obtain ⟨sched₂, f₂, run₂, hcomp₂, hdrf₂⟩ := hcomp₂_ex
  obtain ⟨hstate, hview⟩ := himpl₂.2 sched₂ f₂ run₂ hcomp₂
  exact ⟨sched₁, f₁, sched₂, f₂, run₁, hcomp₁, hdrf₁, run₂, hcomp₂, hdrf₂, hstate, hview⟩

/-! ## 4. Three Single-Change Negative Controls -/

/-- **Negative control 1a (dropped exit acquire loses cross-rank `HB`):** with
`unrepairedK27BarrierVariant` (`.plain` exit wait at `DC:39`), no `HB` edge crosses
between distinct ranks in ANY reachable K27 run. -/
theorem neg_k27_droppedExitAcquire_no_cross_rank_hb (numRanks numTokens : Nat) (σ : DistState)
    {sched : Schedule} {f : Config K27PC}
    (run : Run (repairedK27Launch numRanks numTokens unrepairedK27BarrierVariant)
      ((repairedK27Launch numRanks numTokens unrepairedK27BarrierVariant).initial σ) sched f)
    {i j : Nat} {x y : Occurrence} {p : Addr}
    (hx : f.history[i]? = some x) (hy : f.history[j]? = some y) (hne : x.owner ≠ y.owner) :
    ¬ HB (repairedK27Launch numRanks numTokens unrepairedK27BarrierVariant) f.history p i j := by
  have sl := k27_singleton numRanks numTokens unrepairedK27BarrierVariant Bool.false
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hinv := k27StructInv_of_run numRanks numTokens unrepairedK27BarrierVariant Bool.false σ run
  intro hhb
  exact hne (hb_same_owner_of_plain_barrier
    (fun o ho => (hrun_hist o ho).1) (fun o ho => (hrun_hist o ho).2.1)
    (fun o ho => (hrun_hist o ho).2.2)
    (fun o ho a c cmp n m hev =>
      (hinv.2.2.1 (a, .wait c cmp n m) (List.mem_filterMap.mpr ⟨o, ho, hev⟩)).2.1 c cmp n m rfl |>.2.2)
    (fun o ho a e hev =>
      let ht := hinv.2.2.1 (a, e) (List.mem_filterMap.mpr ⟨o, ho, hev⟩)
      ⟨ht.2.2.1, ht.2.2.2⟩)
    hhb hx hy)

/-- **Negative control 1b (dropped exit acquire breaks cross-rank `DRF`):** in
`k27PeerProbeLaunch` (K27 followed by a peer's post-barrier load of `headAddr 0 1`),
repaired exit acquire is DRF (`repairedK27PeerProbe_drf`), whereas changing ONLY
`barrierExitMode` to `.plain` (`unrepairedK27BarrierVariant`) gives `¬ DRF` for every `numRanks ≥ 2`! -/
theorem neg_k27_droppedExitAcquire_not_drf (numRanks numTokens : Nat) (h2 : 2 ≤ numRanks)
    (σ : DistState) :
    ¬ DRF (k27PeerProbeLaunch numRanks numTokens unrepairedK27BarrierVariant) σ := by
  let l := k27PeerProbeLaunch numRanks numTokens unrepairedK27BarrierVariant
  have sl := k27_singleton numRanks numTokens unrepairedK27BarrierVariant Bool.true
  obtain ⟨sched, f, run, hcomp⟩ :=
    k27_canCompleteFromEveryPrefix numRanks numTokens unrepairedK27BarrierVariant Bool.true rfl σ [] _ (.nil _)
  obtain ⟨-, -, hrun_hist, -⟩ := sl.run_invariants run
  have hinv := k27StructInv_of_run numRanks numTokens unrepairedK27BarrierVariant Bool.true σ run
  let r0 : Fin numRanks := ⟨0, by omega⟩
  let r1 : Fin numRanks := ⟨1, by omega⟩
  have hst_mem : (notifyAgent r1, .access .store (headAddr 0 1) .plain) ∈ f.trace := by
    have hgo : ∀ {cs' s'}, Run l (l.initial σ) cs' s' →
        (s'.pc (notifyAgent r1) ≠ some (.ready (.zeroCtrl 0 Bool.false)) ∧
         ∀ h k, k27Next numRanks numTokens unrepairedK27BarrierVariant Bool.true r1 (.zeroCtrl 0 Bool.false) =
           .emitGroup h [] k → s'.pc (notifyAgent r1) ≠ some (.waiting h [] k)) →
        (notifyAgent r1, .access .store (headAddr 0 1) .plain) ∈ s'.trace := by
      intro cs' s' r'
      refine Run.induction_snoc (fun s =>
          (s.pc (notifyAgent r1) ≠ some (.ready (.zeroCtrl 0 Bool.false)) ∧
           ∀ h k, k27Next numRanks numTokens unrepairedK27BarrierVariant Bool.true r1 (.zeroCtrl 0 Bool.false) =
             .emitGroup h [] k → s.pc (notifyAgent r1) ≠ some (.waiting h [] k)) →
          (notifyAgent r1, .access .store (headAddr 0 1) .plain) ∈ s.trace) ?_ ?_ r'
      · rintro ⟨hne, -⟩; exact absurd (by simp [Launch.initial, l, k27Launch]) hne
      · intro cs₁ s₁ u₁ ch r₁ ih mv hnot
        have hp₁ := sl.no_pending r₁
        cases mv with
        | @segment a pc seg mem atPC hcode _ _ hsucc =>
          have hseg : seg = idleSegment a := by rw [hcode]; rfl
          subst hseg; simp [idleSegment] at hsucc; subst hsucc
          have htr_eq : ∀ pc', ({ s₁ with
              history := s₁.history ++ [Occurrence.segment a ((idleSegment a).reads s₁.mem) ((idleSegment a).writes s₁.mem)],
              pc := pc' } : Config K27PC).trace = s₁.trace := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          rw [htr_eq]
          apply ih
          refine ⟨fun hr => ?_, fun h k hnx hw => ?_⟩
          · by_cases ha : a = notifyAgent r1
            · subst ha; rw [hr] at atPC; cases atPC
              exact hnot.2 _ _ rfl (by simp [l, k27Launch, k27Next, Next.cursor])
            · exact hnot.1 (by simp [Function.update_of_ne (Ne.symm ha), hr])
          · by_cases ha : a = notifyAgent r1
            · subst ha; rw [hw] at atPC; cases atPC
            · exact hnot.2 h k hnx (by simp [Function.update_of_ne (Ne.symm ha), hw])
        | @fire a h t k final vals atPC _ hevs =>
          obtain ⟨-, -, -, hwait₁⟩ := sl.run_invariants r₁
          obtain ⟨-, rfl, -⟩ := hwait₁ a h t k atPC
          cases hevs with
          | cons _ _ _ _ hrest =>
            cases hrest
            have htr_u : ∀ (m' : DistState) (p' : List Outstanding) (pc' : Agent → Option (Cursor K27PC)),
                ({ mem := m', history := s₁.history ++ [Occurrence.issued a h], pending := p', pc := pc' } : Config K27PC).trace =
                s₁.trace ++ [(h.actor, h.event)] := fun _ _ _ => by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            rw [htr_u, List.mem_append, List.mem_singleton]
            by_cases hhit : a = notifyAgent r1 ∧
                k27Next numRanks numTokens unrepairedK27BarrierVariant Bool.true r1 (.zeroCtrl 0 Bool.false) = .emitGroup h [] k
            · obtain ⟨rfl, hnx⟩ := hhit; right; simp [k27Next] at hnx; obtain ⟨rfl, -⟩ := hnx; rfl
            · left; apply ih
              refine ⟨fun hr => ?_, fun h' k' hnx hw => ?_⟩
              · by_cases ha : a = notifyAgent r1
                · subst ha; rw [hr] at atPC; cases atPC
                · exact hnot.1 (by simp [Function.update_of_ne (Ne.symm ha), hr])
              · by_cases ha : a = notifyAgent r1
                · subst ha; rw [hw] at atPC; cases atPC; exact hhit ⟨rfl, hnx⟩
                · exact hnot.2 h' k' hnx (by simp [Function.update_of_ne (Ne.symm ha), hw])
        | deliver hout _ _ _ _ _ _ => rw [hp₁] at hout; simp at hout
    exact hgo run ⟨by simp [hcomp.1 (notifyAgent r1)], fun _ _ _ => by simp [hcomp.1 (notifyAgent r1)]⟩
  have hld_mem : (notifyAgent r0, .access .load (headAddr 0 1) .plain) ∈ f.trace := by
    have hmod : (0 + 1) % numRanks = 1 := Nat.mod_eq_of_lt (by omega)
    have hgo : ∀ {cs' s'}, Run l (l.initial σ) cs' s' →
        (s'.pc (notifyAgent r0) = none ∨ s'.pc (notifyAgent r0) = some (.ready .done)) →
        (notifyAgent r0, .access .load (headAddr 0 1) .plain) ∈ s'.trace := by
      intro cs' s' r'
      refine Run.induction_snoc (fun s =>
          (s.pc (notifyAgent r0) = none ∨ s.pc (notifyAgent r0) = some (.ready .done)) →
          (notifyAgent r0, .access .load (headAddr 0 1) .plain) ∈ s.trace) ?_ ?_ r'
      · intro h; rcases h with h | h <;> simp [Launch.initial, l, k27Launch] at h
      · intro cs₁ s₁ u₁ ch r₁ ih mv hdone
        have hp₁ := sl.no_pending r₁
        have hinv₁ := k27StructInv_of_run numRanks numTokens unrepairedK27BarrierVariant Bool.true σ r₁
        cases mv with
        | @segment a pc seg mem atPC hcode _ _ hsucc =>
          have hseg : seg = idleSegment a := by rw [hcode]; rfl
          subst hseg; simp [idleSegment] at hsucc; subst hsucc
          have htr_eq : ∀ pc', ({ s₁ with
              history := s₁.history ++ [Occurrence.segment a ((idleSegment a).reads s₁.mem) ((idleSegment a).writes s₁.mem)],
              pc := pc' } : Config K27PC).trace = s₁.trace := fun _ => by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          rw [htr_eq]
          apply ih
          by_cases ha : a = notifyAgent r0
          · subst ha
            rcases hdone with hn | hr
            · simp only [Function.update_self] at hn
              obtain ⟨opc_s, hpc_s, -⟩ := hinv₁.2.2.2.1 r0
              cases opc_s with
              | none => rw [hpc_s] at atPC; cases atPC
              | some pc_s =>
                obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
                · rw [atPC] at hr_s; cases hr_s
                  cases pc with
                  | done => exact Or.inr atPC
                  | scanLoad _ rem _ =>
                    cases rem with
                    | zero => simp [k27PCValid] at hval_s
                    | succ _ => simp [l, k27Launch, k27Next, Next.cursor] at hn
                  | _ => simp [l, k27Launch, k27Next, Next.cursor] at hn
                · rw [atPC] at hw_s; cases hw_s
            · simp only [Function.update_self] at hr
              cases pc with
              | scanLoad _ rem _ => cases rem <;> simp [l, k27Launch, k27Next, Next.cursor] at hr
              | _ => simp [l, k27Launch, k27Next, Next.cursor] at hr
          · rcases hdone with hn | hr
            · exact Or.inl (by simp [Function.update_of_ne (Ne.symm ha)] at hn; exact hn)
            · exact Or.inr (by simp [Function.update_of_ne (Ne.symm ha)] at hr; exact hr)
        | @fire a h t k final vals atPC _ hevs =>
          obtain ⟨-, -, -, hwait₁⟩ := sl.run_invariants r₁
          obtain ⟨-, rfl, -⟩ := hwait₁ a h t k atPC
          cases hevs with
          | cons _ _ _ _ hrest =>
            cases hrest
            have htr_u : ∀ (m' : DistState) (p' : List Outstanding) (pc' : Agent → Option (Cursor K27PC)),
                ({ mem := m', history := s₁.history ++ [Occurrence.issued a h], pending := p', pc := pc' } : Config K27PC).trace =
                s₁.trace ++ [(h.actor, h.event)] := fun _ _ _ => by
              simp [Machine.trace, List.filterMap_append, Occurrence.event?]
            rw [htr_u, List.mem_append, List.mem_singleton]
            by_cases ha : a = notifyAgent r0
            · subst ha
              rcases hdone with hn | hr
              · simp at hn
              · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hr
                obtain ⟨opc, hpc, -⟩ := hinv₁.2.2.2.1 r0
                cases opc with
                | none => rw [hpc] at atPC; cases atPC
                | some pc =>
                  obtain ⟨hval, h1 | ⟨h', k', hnx, h2⟩⟩ := hpc
                  · rw [atPC] at h1; cases h1
                  · rw [atPC] at h2; cases h2
                    cases pc with
                    | zeroCtrl _ b =>
                      simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                      cases b <;> simp at hr
                      split_ifs at hr <;> cases hr
                    | scanLoad _ rem _ =>
                      cases rem with
                      | zero => simp [k27PCValid] at hval
                      | succ _ =>
                        simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                        dsimp only at hr; split_ifs at hr <;> cases hr
                    | scanStore _ _ _ =>
                      simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx
                      dsimp only at hr; split_ifs at hr <;> cases hr
                    | barrierArrive => simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx; cases hr
                    | barrierWait => simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨-, -, rfl⟩ := hnx; simp at hr
                    | peerProbe =>
                      simp only [k27Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                      right; simp [r0, hmod]
                    | done => simp [k27Next] at hnx
            · left; apply ih
              rcases hdone with hn | hr
              · exact Or.inl (by simp [Function.update_of_ne (Ne.symm ha)] at hn; exact hn)
              · exact Or.inr (by simp [Function.update_of_ne (Ne.symm ha)] at hr; exact hr)
        | deliver hout _ _ _ _ _ _ => rw [hp₁] at hout; simp at hout
    exact hgo run (Or.inl (hcomp.1 (notifyAgent r0)))
  obtain ⟨i_st, _, hi_st_ev⟩ := exists_history_idx_of_trace_mem hst_mem
  obtain ⟨i_ld, _, hi_ld_ev⟩ := exists_history_idx_of_trace_mem hld_mem
  obtain ⟨x_st, hx_st, hex_st⟩ := Option.bind_eq_some_iff.mp hi_st_ev
  obtain ⟨x_ld, hx_ld, hex_ld⟩ := Option.bind_eq_some_iff.mp hi_ld_ev
  have hx_st_own : x_st.owner = notifyAgent r1 := by
    cases x_st with
    | segment => simp [Occurrence.event?] at hex_st
    | issued _ em => simp [Occurrence.event?] at hex_st; exact hex_st.1
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hx_st)).2.1 a t st)
  have hx_ld_own : x_ld.owner = notifyAgent r0 := by
    cases x_ld with
    | segment => simp [Occurrence.event?] at hex_ld
    | issued _ em => simp [Occurrence.event?] at hex_ld; exact hex_ld.1
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hx_ld)).2.1 a t st)
  have hacc_st : x_st.access (headAddr 0 1) .store .plain := by
    cases x_st with
    | segment => simp [Occurrence.event?] at hex_st
    | issued _ em => simp [Occurrence.event?] at hex_st; simp [Occurrence.access, hex_st.2, Event.accesses]
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hx_st)).2.1 a t st)
  have hacc_ld : x_ld.access (headAddr 0 1) .load .plain := by
    cases x_ld with
    | segment => simp [Occurrence.event?] at hex_ld
    | issued _ em => simp [Occurrence.event?] at hex_ld; simp [Occurrence.access, hex_ld.2, Event.accesses]
    | delivered a t st => exact absurd rfl ((hrun_hist _ (List.mem_of_getElem? hx_ld)).2.1 a t st)
  have hne_idx : i_st ≠ i_ld := by
    intro heq; subst heq; rw [hx_st] at hx_ld; cases hx_ld
    have : notifyAgent r1 = notifyAgent r0 := hx_st_own.symm.trans hx_ld_own
    simp [notifyAgent, r0, r1] at this
  intro hdrf; apply hdrf sched f run
  have hne_own : x_st.owner ≠ x_ld.owner := by rw [hx_st_own, hx_ld_own]; simp [notifyAgent, r0, r1]
  have hpw : ∀ o ∈ f.history, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) → m = .plain :=
    fun o ho a c cmp n m hev =>
      (hinv.2.2.1 (a, .wait c cmp n m) (List.mem_filterMap.mpr ⟨o, ho, hev⟩)).2.1 c cmp n m rfl |>.2.2
  have hpnb : ∀ o ∈ f.history, ∀ a e, o.event? = some (a, e) →
      (∀ c m, e.releaseOf? = some (c, m) → ¬ c.IsBarrier → m = .plain) ∧
      (∀ b, e.bump? = some b → b.counter.IsBarrier) :=
    fun o ho a e hev =>
      let ht := hinv.2.2.1 (a, e) (List.mem_filterMap.mpr ⟨o, ho, hev⟩)
      ⟨ht.2.2.1, ht.2.2.2⟩
  rcases Nat.lt_or_gt_of_ne hne_idx with hlt | hgt
  · exact dataRace_of_plain_cross_owner (fun o ho => (hrun_hist o ho).1)
      (fun o ho => (hrun_hist o ho).2.1) (fun o ho => (hrun_hist o ho).2.2)
      hpw hpnb hlt hx_st hx_ld hacc_st hacc_ld (Or.inl rfl) hne_own
  · exact dataRace_of_plain_cross_owner (fun o ho => (hrun_hist o ho).1)
      (fun o ho => (hrun_hist o ho).2.1) (fun o ho => (hrun_hist o ho).2.2)
      hpw hpnb hgt hx_ld hx_st hacc_ld hacc_st (Or.inr rfl) hne_own.symm

/-- **Negative control 2 (omitting K25/K26 routed `send_head` writes — 12:07 UTC finding):**
starting repaired K27 from all-negative (`-1`) `send_head` (`InitSendHeadNeg`, i.e.,
without K25/K26's routed `send_head` writes) causes EVERY complete run of repaired K27 to
write `-(k27Sentinel : Int) - 1 < 0` into EVERY `send_head` slot — failing `k27SendHead`
on every routed token `(s, t, d)` (`d ∈ R.dest s t`)! Hence repaired K27 alone CANNOT
discharge `AfterNotifyCombine`! -/
theorem neg_k27_without_k25_fails_afterNotify (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ₀ : DistState)
    (hnum : σ₀.numRanks = numRanks) (hneg : InitSendHeadNeg numRanks numTokens σ₀)
    {s₀ d₀ : Fin numRanks} {t₀ : Fin numTokens} (hrouted : d₀ ∈ R.dest s₀ t₀) :
    ∀ sched f,
      Run (repairedK27Launch numRanks numTokens repairedK27Variant)
        ((repairedK27Launch numRanks numTokens repairedK27Variant).initial σ₀) sched f →
      Complete f →
      f.mem.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val) = .of .int (-(k27Sentinel : Int) - 1) ∧
      ¬ AfterNotifyCombineState numRanks numTokens R f.mem ∧
      ¬ AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f.mem) := by
  -- Notice: `σ₀` satisfies `PostDispatchSendHeadState` for the EMPTY routing `emptyR`!
  let emptyR : MoERouting numRanks numTokens := ⟨fun _ _ => ∅, fun _ _ _ => 0⟩
  have hpost_empty : PostDispatchSendHeadState numRanks numTokens emptyR σ₀ :=
    ⟨hnum, fun s t d => ⟨fun h => by simp [emptyR] at h, fun _ => hneg s t d⟩⟩
  intro sched f run hcomp
  have hempty_end :=
    ((repairedK27_implementsAll numRanks numTokens emptyR σ₀ hpost_empty).2 sched f run hcomp).1
  have hcell : f.mem.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val) = .of .int (-(k27Sentinel : Int) - 1) := by
    have h1 := hempty_end.2.2 s₀ t₀ d₀
    simp only [k27SendHead, emptyR, Finset.notMem_empty, ite_false, pos, count, and_false,
      Finset.filter_false, Finset.card_empty, lt_self_iff_false] at h1
    exact h1
  have hne_val : (-(k27Sentinel : Int) - 1) ≠ k27SendHead R s₀ t₀ d₀ := by
    simp only [k27SendHead, hrouted, ite_true]
    omega
  refine ⟨hcell, ?_, ?_⟩
  · intro hst
    have h2 := hst.2.2 s₀ t₀ d₀
    rw [hcell] at h2
    simp only [MemCell.of, Sigma.mk.injEq, heq_eq_eq, true_and] at h2
    exact hne_val h2
  · intro hv
    have h2 := congrFun (congrFun (congrFun hv.2.2 s₀) t₀) d₀
    simp only [combineNotifyViewOfState, hcell, MemCell.readAs_of_same, Option.getD_some] at h2
    exact hne_val h2

/-- **Negative control 3 (single change `runBackwardScan := false`):** dropping the
backward scan leaves every `send_head` cell unchanged; on any unrouted token `(s₀, t₀, d₀)`
initialized to `-1` where `k27SendHead R s₀ t₀ d₀ ≠ -1` (in particular, any unrouted token
with no later routed token, where `k27SendHead = -33554433`, or any unrouted token after a
routed token, where `k27SendHead ≤ -2`), EVERY complete run fails `AfterNotifyCombine`! -/
theorem neg_k27_droppedBackwardScan_fails_afterNotify (numRanks numTokens : Nat)
    (R : MoERouting numRanks numTokens) (σ₀ : DistState)
    {s₀ d₀ : Fin numRanks} {t₀ : Fin numTokens}
    (hinit_neg1 : σ₀.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val) = .of .int (-1))
    (hne : k27SendHead R s₀ t₀ d₀ ≠ -1) :
    ∀ sched f,
      Run (repairedK27Launch numRanks numTokens droppedBackwardScanVariant)
        ((repairedK27Launch numRanks numTokens droppedBackwardScanVariant).initial σ₀) sched f →
      Complete f →
      f.mem.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val) = .of .int (-1) ∧
      ¬ AfterNotifyCombineState numRanks numTokens R f.mem ∧
      ¬ AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f.mem) := by
  let l := repairedK27Launch numRanks numTokens droppedBackwardScanVariant
  have sl := k27_singleton numRanks numTokens droppedBackwardScanVariant Bool.false
  -- With `runBackwardScan = false`, no agent ever reaches `scanLoad`/`scanStore`, so `"send_head"` is never written!
  have hframe_sh : ∀ {sched f}, Run l (l.initial σ₀) sched f →
      (∀ r : Fin numRanks, ∀ d rem lh,
        ¬ k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r (f.pc (notifyAgent r)) (some (.scanLoad d rem lh))) ∧
      (∀ r : Fin numRanks, ∀ d k' lh,
        ¬ k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r (f.pc (notifyAgent r)) (some (.scanStore d k' lh))) ∧
      f.mem.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val) = σ₀.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val) := by
    intro sched f run
    refine Run.induction_snoc (fun s =>
        (∀ r : Fin numRanks, ∀ d rem lh,
          ¬ k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r (s.pc (notifyAgent r)) (some (.scanLoad d rem lh))) ∧
        (∀ r : Fin numRanks, ∀ d k' lh,
          ¬ k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r (s.pc (notifyAgent r)) (some (.scanStore d k' lh))) ∧
        s.mem.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val) = σ₀.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val)) ?_ ?_ run
    · refine ⟨fun r _ _ _ hpc => ?_, fun r _ _ _ hpc => ?_, rfl⟩
      · have h0 : k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r
            ((l.initial σ₀).pc (notifyAgent r)) (some (.zeroCtrl 0 Bool.false)) :=
          ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, l, k27Launch])⟩
        have := Option.some.inj (k27_cursorPC_unique hpc h0); cases this
      · have h0 : k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r
            ((l.initial σ₀).pc (notifyAgent r)) (some (.zeroCtrl 0 Bool.false)) :=
          ⟨Nat.zero_lt_of_lt r.isLt, Or.inl (by simp [Launch.initial, l, k27Launch])⟩
        have := Option.some.inj (k27_cursorPC_unique hpc h0); cases this
    · intro cs s u ch r₁ ⟨hnol, hnos, hcell⟩ mv
      have hp := sl.no_pending r₁
      have hst := k27StructInv_of_run numRanks numTokens droppedBackwardScanVariant Bool.false σ₀ r₁
      cases mv with
      | @segment a pc seg mem atPC hcode _ _ hsucc =>
        have hseg : seg = idleSegment a := by rw [hcode]; rfl
        subst hseg; simp [idleSegment] at hsucc; subst hsucc
        have hpc_pres : ∀ (r : Fin numRanks) (pc' : K27PC),
            k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r
              (Function.update s.pc a ((l.program a).next pc s.mem).cursor (notifyAgent r)) (some pc') →
            k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r (s.pc (notifyAgent r)) (some pc') := by
          intro r pc' hpc'
          by_cases hra : notifyAgent r = a
          · rw [hra] at hpc' ⊢; simp only [Function.update_self] at hpc'
            have hr_eq : notifyRank? numRanks a = some r := by rw [← hra]; exact notifyRank?_notifyAgent r
            obtain ⟨opc_s, hpc_s, -⟩ := hst.2.2.2.1 r; rw [hra] at hpc_s
            cases opc_s with
            | none => rw [hpc_s] at atPC; cases atPC
            | some pc_s =>
              obtain ⟨hval_s, hr_s | ⟨_, _, -, hw_s⟩⟩ := hpc_s
              · rw [atPC] at hr_s; cases hr_s
                cases hnx : k27Next numRanks numTokens droppedBackwardScanVariant Bool.false r pc with
                | finish =>
                  simp [l, k27Launch, hr_eq, hnx, Next.cursor] at hpc'
                  obtain ⟨-, h1 | ⟨_, _, -, h2⟩⟩ := hpc' <;> cases ‹_›
                | emitGroup h' t' k' =>
                  have ht' : t' = [] := (sl.singleton a pc s.mem h' t' k' (by simp [l, k27Launch, hr_eq, hnx])).2.1
                  subst ht'
                  simp only [l, k27Launch, hr_eq, hnx, Next.cursor] at hpc'
                  have hcur0 : k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r
                      (some (.waiting h' [] k')) (some pc) := ⟨hval_s, Or.inr ⟨h', k', hnx, rfl⟩⟩
                  have heq := Option.some.inj (k27_cursorPC_unique hpc' hcur0)
                  subst heq; exact ⟨hval_s, Or.inl atPC⟩
              · rw [atPC] at hw_s; cases hw_s
          · simp only [Function.update_of_ne hra] at hpc'; exact hpc'
        exact ⟨fun r d rem lh hpc' => hnol r d rem lh (hpc_pres r _ hpc'),
          fun r d k' lh hpc' => hnos r d k' lh (hpc_pres r _ hpc'), hcell⟩
      | @fire a h t k final vals atPC _ hevs =>
        have hr_some : ∃ r : Fin numRanks, a = notifyAgent r := by
          cases hr : notifyRank? numRanks a with
          | none => rw [hst.1 a hr] at atPC; cases atPC
          | some r => exact ⟨r, (notifyRank?_eq_some_iff).mp hr⟩
        obtain ⟨r₀, rfl⟩ := hr_some
        obtain ⟨opc₀, hpc₀, -⟩ := hst.2.2.2.1 r₀
        cases opc₀ with
        | none => rw [hpc₀] at atPC; cases atPC
        | some pc₀ =>
          obtain ⟨hval₀, hready | ⟨h', k', hnx₀, hwait₀⟩⟩ := hpc₀
          · rw [atPC] at hready; cases hready
          · rw [atPC] at hwait₀
            simp only [Option.some.injEq, Cursor.waiting.injEq] at hwait₀
            obtain ⟨rfl, rfl, rfl⟩ := hwait₀
            cases hevs with
            | cons _ _ _ hfire hrest =>
              cases hrest
              have hnew_pc : ∀ (pc_next pc' : K27PC),
                  k27CursorPC numRanks numTokens droppedBackwardScanVariant Bool.false r₀ (some (.ready pc_next)) (some pc') →
                  pc' = pc_next := by
                intro pc_next pc' hc; obtain ⟨-, hr | ⟨_, _, -, hw⟩⟩ := hc
                · cases hr; rfl
                · cases hw
              cases pc₀ with
              | zeroCtrl s' b =>
                simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
                cases hfire
                refine ⟨fun r d rem lh hpc' => ?_, fun r d k' lh hpc' => ?_, ?_⟩
                · by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    cases b <;> simp [droppedBackwardScanVariant] at h
                    split at h <;> cases h
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))] at hpc'
                    exact hnol r d rem lh hpc'
                · by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self] at hpc'
                    have h := hnew_pc _ _ hpc'
                    cases b <;> simp [droppedBackwardScanVariant] at h
                    split at h <;> cases h
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))] at hpc'
                    exact hnos r d k' lh hpc'
                · cases b
                  · exact (DistState.cell_putCell_ne _ (headAddr_ne_sendHeadAddr _ _ _ _ _ _).symm _).trans hcell
                  · exact (DistState.cell_putCell_ne _ (tailAddr_ne_sendHeadAddr _ _ _ _ _ _).symm _).trans hcell
              | scanLoad d rem lh => exact absurd ⟨hval₀, Or.inr ⟨_, _, hnx₀, atPC⟩⟩ (hnol r₀ d rem lh)
              | scanStore d k' lh => exact absurd ⟨hval₀, Or.inr ⟨_, _, hnx₀, atPC⟩⟩ (hnos r₀ d k' lh)
              | barrierArrive =>
                simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
                cases hfire
                refine ⟨fun r d rem lh hpc' => ?_, fun r d k' lh hpc' => ?_, hcell⟩
                · by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))] at hpc'
                    exact hnol r d rem lh hpc'
                · by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))] at hpc'
                    exact hnos r d k' lh hpc'
              | barrierWait =>
                simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
                cases hfire
                refine ⟨fun r d rem lh hpc' => ?_, fun r d k' lh hpc' => ?_, hcell⟩
                · by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))] at hpc'
                    exact hnol r d rem lh hpc'
                · by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))] at hpc'
                    exact hnos r d k' lh hpc'
              | peerProbe =>
                simp only [k27Next, Next.emitGroup.injEq] at hnx₀; obtain ⟨rfl, -, rfl⟩ := hnx₀
                cases hfire
                refine ⟨fun r d rem lh hpc' => ?_, fun r d k' lh hpc' => ?_, hcell⟩
                · by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))] at hpc'
                    exact hnol r d rem lh hpc'
                · by_cases hr : r = r₀
                  · subst hr; simp only [Function.update_self] at hpc'; cases hnew_pc _ _ hpc'
                  · simp only [Function.update_of_ne (fun e => hr (notifyAgent_injective e))] at hpc'
                    exact hnos r d k' lh hpc'
              | done => simp [k27Next] at hnx₀
      | deliver hout _ _ _ _ _ _ => rw [hp] at hout; simp at hout
  intro sched f run _
  have hcell : f.mem.cell (sendHeadAddr numRanks s₀.val t₀.val d₀.val) = .of .int (-1) :=
    (hframe_sh run).2.2.trans hinit_neg1
  refine ⟨hcell, ?_, ?_⟩
  · intro hst
    have h2 := hst.2.2 s₀ t₀ d₀
    rw [hcell] at h2
    simp only [MemCell.of, Sigma.mk.injEq, heq_eq_eq, true_and] at h2
    exact hne h2.symm
  · intro hv
    have h2 := congrFun (congrFun (congrFun hv.2.2 s₀) t₀) d₀
    simp only [combineNotifyViewOfState, hcell, MemCell.readAs_of_same, Option.getD_some] at h2
    exact hne h2.symm

/-! ## 5. Premise Satisfiability Witnesses & Concrete Examples -/

/-- Premise satisfiability witness for `k25_then_repairedK27_discharges_afterNotify`
(and `repairedK27_correct`), instantiating both stages on the 2-rank, 2-token `sampleRouting`
from uninitialized garbage (`999`) `send_head` memory (`DD:841`). -/
theorem k25_then_repairedK27_premises_satisfiable :
    ∃ (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens) (σ₀ : DistState),
      σ₀.numRanks = numRanks ∧
      ∃ sched₁ f₁ sched₂ f₂,
        Run (k25SendHeadLaunch numRanks numTokens R)
          ((k25SendHeadLaunch numRanks numTokens R).initial σ₀) sched₁ f₁ ∧
        Complete f₁ ∧
        Run (repairedK27Launch numRanks numTokens repairedK27Variant)
          ((repairedK27Launch numRanks numTokens repairedK27Variant).initial f₁.mem) sched₂ f₂ ∧
        Complete f₂ ∧
        AfterNotifyCombineState numRanks numTokens R f₂.mem ∧
        AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f₂.mem) := by
  obtain ⟨sched₁, f₁, sched₂, f₂, r₁, hc₁, -, r₂, hc₂, -, hst, hv⟩ :=
    k25_then_repairedK27_completes_to_afterNotify 2 2 sampleRouting
      (mkGarbageSendHeadState 2) rfl
  exact ⟨2, 2, sampleRouting, mkGarbageSendHeadState 2, rfl,
    sched₁, f₁, sched₂, f₂, r₁, hc₁, r₂, hc₂, hst, hv⟩

/-- Premise satisfiability witness for `repairedK27_correct` (showing `PostDispatchSendHeadState`
is directly inhabited by the post-state of `k25SendHeadLaunch` from garbage `999` `send_head`). -/
theorem repairedK27_premises_satisfiable :
    ∃ (numRanks numTokens : Nat) (R : MoERouting numRanks numTokens) (σ : DistState),
      PostDispatchSendHeadState numRanks numTokens R σ ∧
      ImplementsAll (repairedK27Launch numRanks numTokens repairedK27Variant) σ
        (fun f => AfterNotifyCombineState numRanks numTokens R f.mem ∧
          AfterNotifyCombine R (combineNotifyViewOfState numRanks numTokens f.mem)) := by
  obtain ⟨sched₁, f₁, r₁, hc₁, -⟩ :=
    k25SendHead_completes 2 2 sampleRouting (mkGarbageSendHeadState 2)
  have hpost : PostDispatchSendHeadState 2 2 sampleRouting f₁.mem :=
    ((k25SendHead_implementsAll 2 2 sampleRouting (mkGarbageSendHeadState 2) rfl).2 sched₁ f₁ r₁ hc₁).1
  exact ⟨2, 2, sampleRouting, f₁.mem, hpost,
    repairedK27_implementsAll 2 2 sampleRouting f₁.mem hpost⟩

/-- Concrete instantiation example of the combined K25/K26 → repaired K27 `AfterNotify`
discharge on `sampleRouting` starting from uninitialized garbage (`999`) `send_head`. -/
example :
    ∃ sched₁ f₁ sched₂ f₂,
      Run (k25SendHeadLaunch 2 2 sampleRouting)
        ((k25SendHeadLaunch 2 2 sampleRouting).initial (mkGarbageSendHeadState 2)) sched₁ f₁ ∧
      Complete f₁ ∧ ¬ DataRace (k25SendHeadLaunch 2 2 sampleRouting) f₁.history ∧
      Run (repairedK27Launch 2 2 repairedK27Variant)
        ((repairedK27Launch 2 2 repairedK27Variant).initial f₁.mem) sched₂ f₂ ∧
      Complete f₂ ∧ ¬ DataRace (repairedK27Launch 2 2 repairedK27Variant) f₂.history ∧
      AfterNotifyCombineState 2 2 sampleRouting f₂.mem ∧
      AfterNotifyCombine sampleRouting (combineNotifyViewOfState 2 2 f₂.mem) :=
  k25_then_repairedK27_completes_to_afterNotify 2 2 sampleRouting
    (mkGarbageSendHeadState 2) rfl

/-! ## 6. Direct `AfterNotify` Discharge for `#2607` (`Parametric.parametricCombine_correct`) -/

/-- Exact equality between `NotifyRepairContract.pos` and `#2607`'s `Parametric.pos`. -/
theorem pos_eq_parametric {n T : Nat} (R : MoERouting n T) (s d : Fin n) (t : Nat) :
    pos R s d t = Parametric.pos R s d t := by
  induction t with
  | zero => simp [pos_zero, Parametric.pos]
  | succ t ih => simp [pos_succ, Parametric.pos, ih]

/-- Exact equality between `NotifyCombineContract.k27SendHead` and `#2607`'s
`Parametric.k27SendHead`. -/
theorem k27SendHead_eq_parametric {n T : Nat} (R : MoERouting n T) (s : Fin n) (t : Fin T)
    (d : Fin n) :
    k27SendHead R s t d = Parametric.k27SendHead R s t d := by
  simp only [k27SendHead, Parametric.k27SendHead, count, Parametric.count, k27Sentinel,
    Parametric.k27Sentinel, pos_eq_parametric]

/-- Any `#2607` `Parametric.State` whose `head`, `tail`, and `sendHead` match the S4 view
`combineNotifyViewOfState numRanks numTokens σ` of an `AfterNotifyCombine` state satisfies
`Parametric.AfterNotify R st0`. -/
theorem afterNotifyCombine_to_parametric {n T cap : Nat} {ι : Type}
    (R : MoERouting n T) (σ : DistState) (st0 : Parametric.State n T cap ι)
    (hview : AfterNotifyCombine R (combineNotifyViewOfState n T σ))
    (hhead : st0.head = (combineNotifyViewOfState n T σ).head)
    (htail : st0.tail = (combineNotifyViewOfState n T σ).tail)
    (hsh : st0.sendHead = (combineNotifyViewOfState n T σ).sendHead) :
    Parametric.AfterNotify R st0 where
  head c := by rw [hhead]; exact hview.1 c
  tail c := by rw [htail]; exact hview.2.1 c
  sendHead := by
    rw [hsh, hview.2.2]
    funext s t d
    exact k27SendHead_eq_parametric R s t d

/-- **Direct premise-dropped corollary for `#2607` (`Parametric.parametricCombine_correct`):**
given any completed run of `k25SendHeadLaunch` (from ANY initial state `σ₀` with
`σ₀.numRanks = n`; no `InitSendHeadNeg` premise) followed by any completed run of
`repairedK27Launch` (with exit acquire enabled), and any `Parametric.State` `st0` whose
`head`/`tail`/`sendHead` fields read from the K27 final S4 state `f₂.mem`, the
`Parametric.AfterNotify R st0` premise is discharged unconditionally and dropped from
`Parametric.parametricCombine_correct`. -/
theorem k25_then_repairedK27_parametricCombine_correct
    {n T : Nat} (R : MoERouting n T) (cap : Nat) (hcap : 0 < cap) {ι : Type}
    (σ₀ : DistState) (hn : σ₀.numRanks = n)
    {sched₁ sched₂ : Schedule} {f₁ : Config K25SendHeadPC} {f₂ : Config K27PC}
    (hrun₁ : Run (k25SendHeadLaunch n T R) ((k25SendHeadLaunch n T R).initial σ₀) sched₁ f₁)
    (hdone₁ : Complete f₁)
    (hrun₂ : Run (repairedK27Launch n T repairedK27Variant)
      ((repairedK27Launch n T repairedK27Variant).initial f₁.mem) sched₂ f₂)
    (hdone₂ : Complete f₂)
    (off : Fin n → Fin n → Nat) (back : Fin n → RankTensor n (Fin T × ι))
    (st0 : Parametric.State n T cap ι)
    (hhead : st0.head = (combineNotifyViewOfState n T f₂.mem).head)
    (htail : st0.tail = (combineNotifyViewOfState n T f₂.mem).tail)
    (hsh : st0.sendHead = (combineNotifyViewOfState n T f₂.mem).sendHead)
    (layout : Parametric.RowLayout R off back st0) (start : Parametric.Start st0) :
    (∀ st, Parametric.Reachable R cap hcap off st0 st → ∀ s d,
      st.written (s, d) ≤ Parametric.pos R s d (st.tok s) + cap ∧
      ∀ k, Parametric.pos R s d (st.tok s) ≤ k → k < st.written (s, d) →
        st.ring (s, d) (Parametric.slot cap hcap k) = st0.x d (off d s + k)) ∧
    (∀ st, Parametric.Reachable R cap hcap off st0 st → ∀ s a, st.acc s = some a →
      ∃ t : Fin T, st.tok s = t.val ∧ a = fun j => ∑ d ∈ R.dest s t, back s d (t, j)) ∧
    (∀ st, Parametric.Reachable R cap hcap off st0 st → Parametric.Complete st →
      (∀ order : Fin n → Fin T → ReduceOrder (Fin n), (∀ s t, (order s t).CoversOn (R.dest s t)) →
        ∀ s t j, st.out s t j = moeCombine order back s (t, j)) ∧
      ∀ s d, st.tail (s, d) = Parametric.count R s d) ∧
    (∀ st, Parametric.Reachable R cap hcap off st0 st →
      ∃ st', Parametric.Reachable R cap hcap off st st' ∧ Parametric.Complete st') := by
  have hdis := (k25_then_repairedK27_discharges_afterNotify n T R σ₀ hn).2.2.2
    sched₁ f₁ hrun₁ hdone₁
  have hview : AfterNotifyCombine R (combineNotifyViewOfState n T f₂.mem) :=
    (hdis.2.2 sched₂ f₂ hrun₂ hdone₂).2
  have hnotify : Parametric.AfterNotify R st0 :=
    afterNotifyCombine_to_parametric R f₂.mem st0 hview hhead htail hsh
  exact Parametric.parametricCombine_correct R cap hcap off back st0 hnotify layout start

/-- Exact link between `repairedBarrierBlocksLower` and K27 barrier (`DC:39`, epoch 1):
for any `0 < numRanks` and `r : Fin numRanks`, `repairedBarrierBlocksLower` returns the exact
`.bump` and `.wait` events emitted by `repairedK27Launch` at `.barrierArrive` and `.barrierWait`. -/
theorem repairedK27_barrier_matches_lower (numRanks numTokens : Nat) (hpos : 0 < numRanks)
    (withPeerProbe : Bool) (r : Fin numRanks) (w : Addr) :
    ∃ (b : Event) (wt : Event),
      repairedBarrierBlocksLower
        { issuer := notifyAgent r, cells := [], src := [], dst := [], word := w,
          key := 0, epoch := 1, count := numRanks } =
        some (.barrier b wt Bool.false) ∧
      k27Next numRanks numTokens repairedK27Variant withPeerProbe r .barrierArrive =
        .emitGroup ⟨notifyAgent r, b, .noValue⟩ [] (fun _ => .barrierWait) ∧
      k27Next numRanks numTokens repairedK27Variant withPeerProbe r .barrierWait =
        .emitGroup ⟨notifyAgent r, wt, .noValue⟩ [] (fun _ => if withPeerProbe then .peerProbe else .done) :=
  ⟨.bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩,
   .wait notifyBarrierCounter .ge (1 * numRanks) (.atomic .sys .acquire),
   by simp [repairedBarrierBlocksLower, notifyBarrierCounter, hpos],
   rfl, rfl⟩

end VeriTile.Bench.TileScaleDeepEPV1Combine.NotifyCombineContract
