import bench.dist.tutorials.T08.Proofs.K21RepairedRingLaunch
import bench.dist.tutorials.T08.Proofs.RingHandoffInv

/-!
# Tutorial 08: All-Schedule Invariant & Step Preservation for Our Own Newly Written Single-CTA Fused Ring, Not the Upstream Form (#1859)

Establishes the discrete phase abstraction `RepInvState`, reachable-prefix invariant
`RepInvAt`, step preservation `rep_inv_step`, and `rep_run_inv` for the 36-actor
`repairedRingLaunch w vals` (`reach := .ownRank`), whose 4 ring consumer CTAs execute
the verbatim compiled `K21RepairedRing.compiledRingBody` (`ring_reduce_scatter_fused_kernel`,
our own newly written single-CTA fused ring, not the upstream form).

All proofs use zero `CountingEdge`s and zero trust assumptions (`none`).
-/

namespace VeriTile.Bench.T08.K21RepairedRingLaunch

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Bench.T08.K21RepairedRing
open VeriTile.Bench.Dist.GuardedFootprint

noncomputable section

/-! ## Discrete phase abstraction (`Fin 6` producers, `Fin 30` compiled ring consumers) -/

/-- Complete discrete phase state of the 36-actor `repairedRingLaunch` and 12 NBI transfers. -/
structure RepInvState where
  stP : Fin 4 → Fin 4 → Bool → Fin 6
  winner : Fin 4 → Fin 4 → Option Bool
  stR : Fin 4 → Fin 30
  xfer : Fin 4 → Fin 3 → XferStage

def repProdPC (r s : Fin 4) (q : Bool) (p : Fin 6) : Option (Dist.Cursor RPC) :=
  match p.val with
  | 0 => some (.ready .prodStore)
  | 1 => some (.waiting (prodRmwEmit r s q) [] flatProdAfterRmw)
  | 2 => some (.ready .prodSet)
  | 3 => some (.waiting (prodSetEmit r s q) [] (fun _ => .prodStop))
  | 4 => some (.ready .prodStop)
  | _ => none

def repRingPC (r : Fin 4) (p : Fin 30) : Option (Dist.Cursor RPC) :=
  match p.val with
  | 0  => some (.ready (.ring .s0WaitIn))
  | 1  => some (.waiting (waitInEmit r (segOf r ⟨0, by decide⟩)) [] (fun _ => .ring .s0Put))
  | 2  => some (.ready (.ring .s0Put))
  | 3  => some (.waiting (flatPutEmit r ⟨0, by decide⟩) [] (fun _ => .ring .s1WaitIn))
  | 4  => some (.ready (.ring .s1WaitIn))
  | 5  => some (.waiting (waitInEmit r (segOf r ⟨1, by decide⟩)) [] (fun _ => .ring .s1WaitRed))
  | 6  => some (.ready (.ring .s1WaitRed))
  | 7  => some (.waiting (waitRedEmit r (segOf r ⟨1, by decide⟩)) [] (fun _ => .ring .s1K21SyncBump))
  | 8  => some (.ready (.ring .s1K21SyncBump))
  | 9  => some (.waiting (syncBumpEmit r) [] (fun _ => .ring .s1SyncWait))
  | 10 => some (.ready (.ring .s1SyncWait))
  | 11 => some (.waiting (syncWaitEmit r 1) [] (fun _ => .ring .s1Put))
  | 12 => some (.ready (.ring .s1Put))
  | 13 => some (.waiting (flatPutEmit r ⟨1, by decide⟩) [] (fun _ => .ring .s2WaitIn))
  | 14 => some (.ready (.ring .s2WaitIn))
  | 15 => some (.waiting (waitInEmit r (segOf r ⟨2, by decide⟩)) [] (fun _ => .ring .s2WaitRed))
  | 16 => some (.ready (.ring .s2WaitRed))
  | 17 => some (.waiting (waitRedEmit r (segOf r ⟨2, by decide⟩)) [] (fun _ => .ring .s2K21SyncBump))
  | 18 => some (.ready (.ring .s2K21SyncBump))
  | 19 => some (.waiting (syncBumpEmit r) [] (fun _ => .ring .s2SyncWait))
  | 20 => some (.ready (.ring .s2SyncWait))
  | 21 => some (.waiting (syncWaitEmit r 2) [] (fun _ => .ring .s2Put))
  | 22 => some (.ready (.ring .s2Put))
  | 23 => some (.waiting (flatPutEmit r ⟨2, by decide⟩) [] (fun _ => .ring .s3WaitIn))
  | 24 => some (.ready (.ring .s3WaitIn))
  | 25 => some (.waiting (waitInEmit r (segOf r ⟨3, by decide⟩)) [] (fun _ => .ring .s3WaitRed))
  | 26 => some (.ready (.ring .s3WaitRed))
  | 27 => some (.waiting (waitRedEmit r (segOf r ⟨3, by decide⟩)) [] (fun _ => .ring .s3K21Out))
  | 28 => some (.ready (.ring .s3K21Out))
  | _  => none

/-- Active `RingStage` guard carried by `ring r` at discrete phase `p : Fin 30`. -/
def repRingGuardAt (r : Fin 4) (p : Fin 30) (b : BlockState) : Prop :=
  match p.val with
  | 0 => ringStageGuard r .s0WaitIn b
  | 1 | 2 => ringStageGuard r .s0Put b
  | 3 | 4 => ringStageGuard r .s1WaitIn b
  | 5 | 6 => ringStageGuard r .s1WaitRed b
  | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 => ringStageGuard r .s1K21SyncBump b
  | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 => ringStageGuard r .s2WaitRed b
  | 25 | 26 | 27 | 28 => ringStageGuard r .s3WaitRed b
  | _ => True

def repWaitInDonePh (k : Fin 4) : Nat :=
  match k.val with | 0 => 2 | 1 => 6 | 2 => 16 | _ => 26

def repPutDonePh (h : Fin 3) : Nat :=
  match h.val with | 0 => 4 | 1 => 14 | _ => 24

def repWaitRedDonePh (k : Fin 3) : Nat :=
  match k.val with | 0 => 8 | 1 => 18 | _ => 28

def repK21DonePh (k : Fin 3) : Nat :=
  match k.val with | 0 => 9 | 1 => 19 | _ => 29

def repProdStored (st : RepInvState) (r s : Fin 4) (q : Bool) : Prop :=
  1 ≤ (st.stP r s q).val

def repProdRmwed (st : RepInvState) (r s : Fin 4) (q : Bool) : Prop :=
  2 ≤ (st.stP r s q).val

def repPubDone (st : RepInvState) (r s : Fin 4) : Prop :=
  ∃ q, st.winner r s = some q ∧ 4 ≤ (st.stP r s q).val

def repInFlagVal (st : RepInvState) (r s : Fin 4) : Nat :=
  match st.winner r s with
  | some q => if 4 ≤ (st.stP r s q).val then 1 else 0
  | none => 0

theorem repInFlagVal_eq_one_iff {st : RepInvState} {r s : Fin 4} :
    repInFlagVal st r s = 1 ↔ repPubDone st r s := by
  unfold repInFlagVal repPubDone
  cases st.winner r s with
  | none => simp
  | some q => by_cases h4 : 4 ≤ (st.stP r s q).val <;> simp [h4]

theorem repInFlagVal_eq_zero_iff {st : RepInvState} {r s : Fin 4} :
    repInFlagVal st r s = 0 ↔ ¬ repPubDone st r s := by
  unfold repInFlagVal repPubDone
  cases st.winner r s with
  | none => simp
  | some q => by_cases h4 : 4 ≤ (st.stP r s q).val <;> simp [h4]

def repCntCount (st : RepInvState) (r s : Fin 4) : Nat :=
  (if 2 ≤ (st.stP r s Bool.false).val then 1 else 0) +
  (if 2 ≤ (st.stP r s Bool.true).val then 1 else 0)

def repPhaseCount (p : Fin 30) : Nat :=
  if 20 ≤ p.val then 2 else if 10 ≤ p.val then 1 else 0

/-! ## History classification and `RingHB` helpers under `reach := .ownRank` -/

/-- Exact set of occurrences that can ever appear in a reachable history of `repairedRingLaunch`. -/
def RepAllowedOcc (occ : Occurrence) : Prop :=
  (∃ r s q, occ = .segment (prod r s q) ∅ {flatInAddr r s q}) ∨
  (∃ r s q, occ = .segment (prod r s q) ∅ ∅) ∨
  (∃ r s q, occ = .issued (prod r s q) (prodRmwEmit r s q)) ∨
  (∃ r s q, occ = .issued (prod r s q) (prodSetEmit r s q)) ∨
  (∃ r, occ = .segment (ring r) ∅ ∅) ∨
  (∃ (r : Fin 4) (k : Fin 3), let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}
    occ = .segment (ring r) {flatInAddr r s Bool.false, flatInAddr r s Bool.true,
      flatRedAddr r s Bool.false, flatRedAddr r s Bool.true} outR) ∨
  (∃ (r : Fin 4) (k : Fin 4), occ = .issued (ring r) (waitInEmit r (segOf r k))) ∨
  (∃ (r : Fin 4) (k : Fin 3), occ = .issued (ring r) (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩))) ∨
  (∃ (r : Fin 4) (h : Fin 3), occ = .issued (ring r) (flatPutEmit r h)) ∨
  (∃ (r : Fin 4), occ = .issued (ring r) (syncBumpEmit r)) ∨
  (∃ (r : Fin 4) (round : Nat), occ = .issued (ring r) (syncWaitEmit r round)) ∨
  (∃ (r : Fin 4) (h : Fin 3) (stIdx : Nat), occ = .delivered (ring r) (flatRingTransfer r h) stIdx)

/-- Both producer stores on `(r, s)` are `RingHB`-before index `j` for every `p : Addr`
(using only same-rank GPU atomics + program order). -/
def RepHBFromBothProds (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (h : History) (r s : Fin 4) (j : Nat) : Prop :=
  ∀ q : Bool, ∃ i : Nat,
    h[i]? = some (.segment (prod r s q) ∅ {flatInAddr r s q}) ∧
    ∀ p : Addr, RingHB (repairedRingLaunch w vals) h p i j

theorem repHBFromBothProds_append {w vals h extra r s j}
    (hb : RepHBFromBothProds w vals h r s j) :
    RepHBFromBothProds w vals (h ++ extra) r s j := by
  intro q
  obtain ⟨i, hi, hHB⟩ := hb q
  exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
    fun p => hb_append (hHB p)⟩

theorem repHBFromBothProds_trans {w vals h r s j1 j2}
    (hb : RepHBFromBothProds w vals h r s j1)
    (hstep : ∀ p : Addr, RingHB (repairedRingLaunch w vals) h p j1 j2) :
    RepHBFromBothProds w vals h r s j2 := by
  intro q
  obtain ⟨i, hi, hHB⟩ := hb q
  exact ⟨i, hi, fun p => (hHB p).trans (hstep p)⟩

/-! ## Complete reachable-prefix invariant `RepInvAt` -/

structure RepInvAt (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (st : RepInvState) (c : Config RPC) : Prop where
  pcProd : ∀ r s q, c.pc (prod r s q) = repProdPC r s q (st.stP r s q)
  pcRing : ∀ r, c.pc (ring r) = repRingPC r (st.stR r)
  pcOther : ∀ a, (∀ r s q, a ≠ prod r s q) → (∀ r, a ≠ ring r) → c.pc a = none
  ringGuard : ∀ r, repRingGuardAt r (st.stR r) (c.mem.view (ring r))
  winnerSome : ∀ r s q, st.winner r s = some q →
    2 ≤ (st.stP r s q).val ∧ 4 ≤ (st.stP r s (!q)).val
  winnerNone : ∀ r s, st.winner r s = none →
    ∀ q, (st.stP r s q).val = 0 ∨ (st.stP r s q).val = 1 ∨
      (4 ≤ (st.stP r s q).val ∧ (st.stP r s (!q)).val ≤ 1)
  ringWaitIn : ∀ (r : Fin 4) (k : Fin 4), repWaitInDonePh k ≤ (st.stR r).val →
    repPubDone st r (segOf r k)
  ringWaitRed : ∀ (r : Fin 4) (k : Fin 3), repWaitRedDonePh k ≤ (st.stR r).val →
    ∃ sIdx dIdx, st.xfer (fromRank r) k = .delivered sIdx dIdx
  xferNotStarted : ∀ (r : Fin 4) (h : Fin 3), (st.stR r).val < repPutDonePh h ↔
    st.xfer r h = .notStarted
  pendingMem : ∀ o, o ∈ c.pending ↔
    ∃ (r : Fin 4) (h : Fin 3) (sIdx : Nat),
      st.xfer r h = .inFlight sIdx ∧
      o = ⟨ring r, flatRingTransfer r h, sIdx, none⟩
  pendingNodup : c.pending.Nodup
  inCell : ∀ r s q, repProdStored st r s q → c.mem.cell (flatInAddr r s q) = .of .bf16 (some (vals r s q))
  cntCell : ∀ r s, c.mem.cell (cntAddr r s) = .of .nat (repCntCount st r s)
  inFlagCell : ∀ r s, c.mem.cell (inFlagAddr r s) = .of .nat (repInFlagVal st r s)
  redFlagCell : ∀ r (k : Fin 3),
    let s := segOf r ⟨k.val + 1, by omega⟩
    c.mem.cell (redFlagAddr r s) = .of .nat
      (match st.xfer (fromRank r) k with | .delivered _ _ => 1 | _ => 0)
  redFlagZero0 : ∀ r, c.mem.cell (redFlagAddr r (segOf r ⟨0, by decide⟩)) = .of .nat 0
  redCellDeliv : ∀ (r : Fin 4) (k : Fin 3) (q : Bool),
    let s := segOf r ⟨k.val + 1, by omega⟩
    (∃ sIdx dIdx, st.xfer (fromRank r) k = .delivered sIdx dIdx) →
    (st.stR r).val < repK21DonePh k →
    c.mem.cell (flatRedAddr r s q) = .of .bf16 (some (partialSum vals s ⟨k.val, by omega⟩ q))
  redCellK21 : ∀ (r : Fin 4) (k : Fin 2) (q : Bool),
    let s := segOf r ⟨k.val + 1, by omega⟩
    repK21DonePh ⟨k.val, by omega⟩ ≤ (st.stR r).val →
    c.mem.cell (flatRedAddr r s q) = .of .bf16 (some (partialSum vals s ⟨k.val + 1, by omega⟩ q))
  outCell : ∀ (r : Fin 4) (q : Bool),
    repK21DonePh ⟨2, by decide⟩ ≤ (st.stR r).val →
    c.mem.cell (outAddr r q) = .of .bf16 (some (partialSum vals r ⟨3, by decide⟩ q))
  frameCell : ∀ p, ¬ WrittenByRepairedRing p → c.mem.cell p = init.cell p
  phaseVal : ∀ r : Fin 4,
    Counter.value (repairedRingLaunch w vals).initialCount c.trace (.phase (ringCta r) 0) =
      repPhaseCount (st.stR r)
  histAllowed : ∀ (j : Nat) occ, c.history[j]? = some occ → RepAllowedOcc occ
  histProdStore : ∀ r s q, repProdStored st r s q →
    ∃ i : Nat, c.history[i]? = some (.segment (prod r s q) ∅ {flatInAddr r s q})
  histProdRmw : ∀ r s q, repProdRmwed st r s q →
    ∃ i : Nat, c.history[i]? = some (.issued (prod r s q) (prodRmwEmit r s q)) ∧
      (∀ p, ∃ iS : Nat, c.history[iS]? = some (.segment (prod r s q) ∅ {flatInAddr r s q}) ∧
        RingHB (repairedRingLaunch w vals) c.history p iS i) ∧
      (st.winner r s = some q → RepHBFromBothProds w vals c.history r s i)
  histPubSet : ∀ r s q, st.winner r s = some q → 4 ≤ (st.stP r s q).val →
    ∃ i : Nat, c.history[i]? = some (.issued (prod r s q) (prodSetEmit r s q)) ∧
      RepHBFromBothProds w vals c.history r s i
  histWaitIn : ∀ (r k : Fin 4), repWaitInDonePh k ≤ (st.stR r).val →
    ∃ i : Nat, c.history[i]? = some (.issued (ring r) (waitInEmit r (segOf r k))) ∧
      RepHBFromBothProds w vals c.history r (segOf r k) i
  histWaitRed : ∀ (r : Fin 4) (k : Fin 3), repWaitRedDonePh k ≤ (st.stR r).val →
    ∃ (i sIdx dIdx : Nat),
      st.xfer (fromRank r) k = .delivered sIdx dIdx ∧
      c.history[i]? = some (.issued (ring r) (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩))) ∧
      (∀ p : Addr, p.space = .global r.val → RingHB (repairedRingLaunch w vals) c.history p dIdx i)
  histK21 : ∀ (r : Fin 4) (k : Fin 3), repK21DonePh k ≤ (st.stR r).val →
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}
    ∃ i : Nat, c.history[i]? = some (.segment (ring r)
      {flatInAddr r s Bool.false, flatInAddr r s Bool.true,
       flatRedAddr r s Bool.false, flatRedAddr r s Bool.true} outR)
  histXferInit : ∀ (r : Fin 4) (h : Fin 3) (sIdx : Nat),
    (st.xfer r h = .inFlight sIdx ∨ ∃ dIdx, st.xfer r h = .delivered sIdx dIdx) →
    c.history[sIdx]? = some (.issued (ring r) (flatPutEmit r h))
  histXferDeliv : ∀ (r : Fin 4) (h : Fin 3) (sIdx dIdx : Nat),
    st.xfer r h = .delivered sIdx dIdx →
    c.history[dIdx]? = some (.delivered (ring r) (flatRingTransfer r h) sIdx) ∧
    sIdx < dIdx
  -- Uniqueness / no-before-phase facts for DRF and ReadsFrom
  uniqProdStore : ∀ (j : Nat) r s q,
    c.history[j]? = some (.segment (prod r s q) ∅ {flatInAddr r s q}) →
    repProdStored st r s q
  uniqProdRmw : ∀ (j : Nat) r s q,
    c.history[j]? = some (.issued (prod r s q) (prodRmwEmit r s q)) →
    repProdRmwed st r s q
  uniqProdSet : ∀ (j : Nat) r s q,
    c.history[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) →
    st.winner r s = some q ∧ 4 ≤ (st.stP r s q).val
  uniqWaitIn : ∀ (j : Nat) (r k : Fin 4),
    c.history[j]? = some (.issued (ring r) (waitInEmit r (segOf r k))) →
    repWaitInDonePh k ≤ (st.stR r).val
  uniqWaitRed : ∀ (j : Nat) (r : Fin 4) (k : Fin 3),
    c.history[j]? = some (.issued (ring r) (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩))) →
    repWaitRedDonePh k ≤ (st.stR r).val
  uniqK21 : ∀ (j : Nat) (r : Fin 4) (k : Fin 3),
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}
    c.history[j]? = some (.segment (ring r)
      {flatInAddr r s Bool.false, flatInAddr r s Bool.true,
       flatRedAddr r s Bool.false, flatRedAddr r s Bool.true} outR) →
    repK21DonePh k ≤ (st.stR r).val
  uniqInit : ∀ (j : Nat) (r : Fin 4) (h : Fin 3),
    c.history[j]? = some (.issued (ring r) (flatPutEmit r h)) →
    st.xfer r h = .inFlight j ∨ ∃ dIdx, st.xfer r h = .delivered j dIdx
  uniqDeliv : ∀ (j : Nat) (r : Fin 4) (h : Fin 3) (sIdx : Nat),
    c.history[j]? = some (.delivered (ring r) (flatRingTransfer r h) sIdx) →
    st.xfer r h = .delivered sIdx j
  -- Exact ordering between ring occurrences (for DRF on flatIn and flatRed)
  ordWaitInBeforeInit0 : ∀ (i j : Nat) (r : Fin 4),
    c.history[i]? = some (.issued (ring r) (waitInEmit r (segOf r ⟨0, by decide⟩))) →
    c.history[j]? = some (.issued (ring r) (flatPutEmit r ⟨0, by decide⟩)) →
    i < j
  ordWaitInBeforeK21 : ∀ (i j : Nat) (r : Fin 4) (k : Fin 3),
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}
    c.history[i]? = some (.issued (ring r) (waitInEmit r s)) →
    c.history[j]? = some (.segment (ring r)
      {flatInAddr r s Bool.false, flatInAddr r s Bool.true,
       flatRedAddr r s Bool.false, flatRedAddr r s Bool.true} outR) →
    i < j
  ordWaitRedBeforeK21 : ∀ (i j : Nat) (r : Fin 4) (k : Fin 3),
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}
    c.history[i]? = some (.issued (ring r) (waitRedEmit r s)) →
    c.history[j]? = some (.segment (ring r)
      {flatInAddr r s Bool.false, flatInAddr r s Bool.true,
       flatRedAddr r s Bool.false, flatRedAddr r s Bool.true} outR) →
    i < j
  ordK21BeforeInit : ∀ (i j : Nat) (r : Fin 4) (k : Fin 2),
    let s := segOf r ⟨k.val + 1, by omega⟩
    c.history[i]? = some (.segment (ring r)
      {flatInAddr r s Bool.false, flatInAddr r s Bool.true,
       flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}
      {flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}) →
    c.history[j]? = some (.issued (ring r) (flatPutEmit r ⟨k.val + 1, by omega⟩)) →
    i < j
  ordK21Unique : ∀ (i j : Nat) (r : Fin 4) (k : Fin 3),
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {flatRedAddr r s Bool.false, flatRedAddr r s Bool.true}
    c.history[i]? = some (.segment (ring r)
      {flatInAddr r s Bool.false, flatInAddr r s Bool.true,
       flatRedAddr r s Bool.false, flatRedAddr r s Bool.true} outR) →
    c.history[j]? = some (.segment (ring r)
      {flatInAddr r s Bool.false, flatInAddr r s Bool.true,
       flatRedAddr r s Bool.false, flatRedAddr r s Bool.true} outR) →
    i = j
  ordProdStoreUnique : ∀ (i j : Nat) r s q,
    c.history[i]? = some (.segment (prod r s q) ∅ {flatInAddr r s q}) →
    c.history[j]? = some (.segment (prod r s q) ∅ {flatInAddr r s q}) →
    i = j
  ordProdSetUnique : ∀ (i j : Nat) r s q,
    c.history[i]? = some (.issued (prod r s q) (prodSetEmit r s q)) →
    c.history[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) →
    i = j

/-! ## Initial state satisfies `RepInvAt` -/

def repInitState : RepInvState where
  stP := fun _ _ _ => ⟨0, by decide⟩
  winner := fun _ _ => none
  stR := fun _ => ⟨0, by decide⟩
  xfer := fun _ _ => .notStarted

theorem rep_inv_init {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init) :
    RepInvAt w vals init repInitState ((repairedRingLaunch w vals).initial init) := by
  refine {
    pcProd := fun r s q => by simp [Launch.initial, launch_start_prod, repInitState, repProdPC]
    pcRing := fun r => by simp [Launch.initial, launch_start_ring, repInitState, repRingPC]
    pcOther := fun a hP hR => by simp [Launch.initial, launch_start_other w vals a hP hR]
    ringGuard := fun r => hEnv r
    winnerSome := fun _ _ _ h => by simp [repInitState] at h
    winnerNone := fun _ _ _ _ => Or.inl rfl
    ringWaitIn := fun _ k h => by fin_cases k <;> simp [repInitState, repWaitInDonePh] at h
    ringWaitRed := fun _ k h => by fin_cases k <;> simp [repInitState, repWaitRedDonePh] at h
    xferNotStarted := fun _ h => by fin_cases h <;> simp [repInitState, repPutDonePh]
    pendingMem := fun _ => by simp [Launch.initial, repInitState]
    pendingNodup := by simp [Launch.initial]
    inCell := fun _ _ _ h => by simp [repProdStored, repInitState] at h
    cntCell := fun r s => by simpa [Launch.initial, repCntCount, repInitState] using hClr.cntZero r s
    inFlagCell := fun r s => by simpa [Launch.initial, repInFlagVal, repInitState] using hClr.inFlagZero r s
    redFlagCell := fun r k => by simpa [Launch.initial, repInitState] using hClr.redFlagZero r (segOf r ⟨k.val + 1, by omega⟩)
    redFlagZero0 := fun r => by simpa [Launch.initial] using hClr.redFlagZero r (segOf r ⟨0, by decide⟩)
    redCellDeliv := fun _ _ _ h => by rcases h with ⟨_, _, hx⟩; simp [repInitState] at hx
    redCellK21 := fun _ k _ h => by fin_cases k <;> simp [repInitState, repK21DonePh] at h
    outCell := fun _ _ h => by simp [repInitState, repK21DonePh] at h
    frameCell := fun _ _ => rfl
    phaseVal := fun r => by simp [Launch.initial, Machine.trace, Counter.value, repPhaseCount, repInitState, Launch.initialCount, repairedRingLaunch]
    histAllowed := fun _ _ h => by simp [Launch.initial] at h
    histProdStore := fun _ _ _ h => by simp [repProdStored, repInitState] at h
    histProdRmw := fun _ _ _ h => by simp [repProdRmwed, repInitState] at h
    histPubSet := fun _ _ _ h => by simp [repInitState] at h
    histWaitIn := fun _ k h => by fin_cases k <;> simp [repInitState, repWaitInDonePh] at h
    histWaitRed := fun _ k h => by fin_cases k <;> simp [repInitState, repWaitRedDonePh] at h
    histK21 := fun _ k h => by fin_cases k <;> simp [repInitState, repK21DonePh] at h
    histXferInit := fun _ _ _ h => by rcases h with h | ⟨_, h⟩ <;> simp [repInitState] at h
    histXferDeliv := fun _ _ _ _ h => by simp [repInitState] at h
    uniqProdStore := fun _ _ _ _ h => by simp [Launch.initial] at h
    uniqProdRmw := fun _ _ _ _ h => by simp [Launch.initial] at h
    uniqProdSet := fun _ _ _ _ h => by simp [Launch.initial] at h
    uniqWaitIn := fun _ _ _ h => by simp [Launch.initial] at h
    uniqWaitRed := fun _ _ _ h => by simp [Launch.initial] at h
    uniqK21 := fun _ _ _ h => by simp [Launch.initial] at h
    uniqInit := fun _ _ _ h => by simp [Launch.initial] at h
    uniqDeliv := fun _ _ _ _ h => by simp [Launch.initial] at h
    ordWaitInBeforeInit0 := fun _ _ _ h => by simp [Launch.initial] at h
    ordWaitInBeforeK21 := fun _ _ _ _ h => by simp [Launch.initial] at h
    ordWaitRedBeforeK21 := fun _ _ _ _ h => by simp [Launch.initial] at h
    ordK21BeforeInit := fun _ _ _ _ h => by simp [Launch.initial] at h
    ordK21Unique := fun _ _ _ _ h => by simp [Launch.initial] at h
    ordProdStoreUnique := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    ordProdSetUnique := fun _ _ _ _ _ h => by simp [Launch.initial] at h
  }

/-! ## Step helpers -/

theorem sameLocal_repRingGuardAt (r : Fin 4) (p : Fin 30) {σ₁ σ₂ : DistState}
    (hl : DistState.SameLocal (ring r) σ₁ σ₂) :
    repRingGuardAt r p (σ₁.view (ring r)) ↔ repRingGuardAt r p (σ₂.view (ring r)) := by
  have hr : (σ₁.view (ring r)).regs = (σ₂.view (ring r)).regs := by simpa using congrArg BlockState.regs hl
  have hp : (σ₁.view (ring r)).pids = (σ₂.view (ring r)).pids := by simpa using congrArg BlockState.pids hl
  have hn : (σ₁.view (ring r)).numPids = (σ₂.view (ring r)).numPids := by simpa using congrArg BlockState.numPids hl
  fin_cases p <;> simp only [repRingGuardAt] <;>
    first | exact Iff.rfl | exact ringStageGuard_memFree r _ hr hp hn

theorem trace_phase_append_no_bump {w vals} (tr : Trace) (x : Agent × Event) (r : Fin 4)
    (hnb : x.2.bump?.map Bump.counter ≠ some (.phase (ringCta r) 0)) :
    Counter.value (repairedRingLaunch w vals).initialCount (tr ++ [x]) (.phase (ringCta r) 0) =
      Counter.value (repairedRingLaunch w vals).initialCount tr (.phase (ringCta r) 0) := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
  cases hb : x.2.bump? with
  | none => rfl
  | some b =>
    simp only [hb, Option.map_some, ne_eq, Option.some.injEq] at hnb
    simp [hnb]

theorem trace_phase_append_add1 {w vals} (tr : Trace) (r : Fin 4) :
    Counter.value (repairedRingLaunch w vals).initialCount
      (tr ++ [(ring r, (syncBumpEmit r).event)]) (.phase (ringCta r) 0) =
      Counter.value (repairedRingLaunch w vals).initialCount tr (.phase (ringCta r) 0) + 1 := by
  simp [Counter.value, List.foldl_append, syncBumpEmit, Event.bump?, SignalOp.apply]

theorem getElem?_append_cases {α : Type} {xs : List α} {x : α} {j : Nat} {y : α}
    (h : (xs ++ [x])[j]? = some y) :
    (j < xs.length ∧ xs[j]? = some y) ∨ (j = xs.length ∧ x = y) := by
  by_cases hlt : j < xs.length
  · rw [List.getElem?_append_left hlt] at h; exact Or.inl ⟨hlt, h⟩
  · rw [List.getElem?_append_right (Nat.le_of_not_lt hlt)] at h
    cases hd : j - xs.length with
    | zero =>
      rw [hd] at h; simp at h
      exact Or.inr ⟨by omega, h⟩
    | succ n => rw [hd] at h; simp at h

theorem getElem?_append_left_of_some {α : Type} {xs extra : List α} {j : Nat} {y : α}
    (h : xs[j]? = some y) : (xs ++ extra)[j]? = some y := by
  rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp h).1]; exact h

theorem lt_len_of_getElem?_some {α : Type} {xs : List α} {j : Nat} {y : α}
    (h : xs[j]? = some y) : j < xs.length :=
  (List.getElem?_eq_some_iff.mp h).1

theorem repCntCount_other {st : RepInvState} {r0 s0 r s : Fin 4} {q0 : Bool} {p' : Fin 6}
    (hne : ¬ (r = r0 ∧ s = s0)) :
    repCntCount { st with stP := fun r' s' q' => if r' = r0 ∧ s' = s0 ∧ q' = q0 then p' else st.stP r' s' q' }
      r s = repCntCount st r s := by
  have h1 : ¬ (r = r0 ∧ s = s0 ∧ Bool.false = q0) := fun h => hne ⟨h.1, h.2.1⟩
  have h2 : ¬ (r = r0 ∧ s = s0 ∧ Bool.true = q0) := fun h => hne ⟨h.1, h.2.1⟩
  simp only [repCntCount, h1, h2, ↓reduceIte]

theorem allowedOcc_extendsRelease_cnt {occ : Occurrence} (h : RepAllowedOcc occ) (r s : Fin 4) :
    occ.extendsRelease (.word (cntAddr r s)) := by
  intro k m hacc hw
  rcases h with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', rnd, rfl⟩ | ⟨r', h', sI, rfl⟩
  · cases k <;> simp [AccessKind.writes] at hw <;>
      cases m <;> simp [Occurrence.access] at hacc
    exact (flatInAddr_ne_cntAddr _ _ _ _ _ hacc.symm).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · simp only [Occurrence.access, prodRmwEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc; exact ⟨rfl, .gpu, .acqRel, rfl⟩
  · simp only [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    exact (cntAddr_ne_inFlagAddr _ _ _ _ hacc.2.1).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> simp [AccessKind.writes] at hw <;>
      cases m <;> simp [Occurrence.access] at hacc
    split at hacc
    · rcases hacc with hEq | hEq
      · exact (outAddr_ne_cntAddr _ _ _ _ hEq.symm).elim
      · exact (outAddr_ne_cntAddr _ _ _ _ hEq.symm).elim
    · rcases hacc with hEq | hEq
      · exact (flatRedAddr_ne_cntAddr _ _ _ _ _ hEq.symm).elim
      · exact (flatRedAddr_ne_cntAddr _ _ _ _ _ hEq.symm).elim
  · simp only [Occurrence.access, waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp only [Occurrence.access, waitRedEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp [Occurrence.access, flatPutEmit, flatRingTransfer, Event.accesses] at hacc
  · simp [Occurrence.access, syncBumpEmit, Event.accesses, Bump.accesses] at hacc
  · simp [Occurrence.access, syncWaitEmit, Event.accesses] at hacc
  · simp only [Occurrence.access, flatRingTransfer, Event.accesses, Bump.accesses,
      Option.map_some, Option.getD_some, List.map_cons, List.map_nil, List.mem_append,
      List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hacc
    rcases hacc with ((⟨_, hEq, _⟩ | ⟨_, hEq, _⟩) | hsrc) | ⟨_, hEq, _⟩
    · exact (flatRedAddr_ne_cntAddr _ _ _ _ _ hEq.symm).elim
    · exact (flatRedAddr_ne_cntAddr _ _ _ _ _ hEq.symm).elim
    · by_cases hh0 : h'.val = 0 <;>
        simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at hsrc <;>
        rcases hsrc with ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ <;> simp [AccessKind.writes] at hw
    · exact (cntAddr_ne_redFlagAddr _ _ _ _ hEq).elim

theorem allowedOcc_noWrite_inFlag {occ : Occurrence} (h : RepAllowedOcc occ) (r s : Fin 4)
    (hNotSet : ∀ q, occ ≠ .issued (prod r s q) (prodSetEmit r s q)) :
    occ.extendsRelease (.word (inFlagAddr r s)) := by
  intro k m hacc hw
  rcases h with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', rnd, rfl⟩ | ⟨r', h', sI, rfl⟩
  · cases k <;> simp [AccessKind.writes] at hw <;>
      cases m <;> simp [Occurrence.access] at hacc
    exact (flatInAddr_ne_inFlagAddr _ _ _ _ _ hacc.symm).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · simp only [Occurrence.access, prodRmwEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    exact (cntAddr_ne_inFlagAddr _ _ _ _ hacc.2.1.symm).elim
  · simp only [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl⟩ := inFlagAddr_inj hacc.2.1
    exact (hNotSet q' rfl).elim
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> simp [AccessKind.writes] at hw <;>
      cases m <;> simp [Occurrence.access] at hacc
    split at hacc
    · rcases hacc with hEq | hEq
      · exact (outAddr_ne_inFlagAddr _ _ _ _ hEq.symm).elim
      · exact (outAddr_ne_inFlagAddr _ _ _ _ hEq.symm).elim
    · rcases hacc with hEq | hEq
      · exact (flatRedAddr_ne_inFlagAddr _ _ _ _ _ hEq.symm).elim
      · exact (flatRedAddr_ne_inFlagAddr _ _ _ _ _ hEq.symm).elim
  · simp only [Occurrence.access, waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp only [Occurrence.access, waitRedEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp [Occurrence.access, flatPutEmit, flatRingTransfer, Event.accesses] at hacc
  · simp [Occurrence.access, syncBumpEmit, Event.accesses, Bump.accesses] at hacc
  · simp [Occurrence.access, syncWaitEmit, Event.accesses] at hacc
  · simp only [Occurrence.access, flatRingTransfer, Event.accesses, Bump.accesses,
      Option.map_some, Option.getD_some, List.map_cons, List.map_nil, List.mem_append,
      List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hacc
    rcases hacc with ((⟨_, hEq, _⟩ | ⟨_, hEq, _⟩) | hsrc) | ⟨_, hEq, _⟩
    · exact (flatRedAddr_ne_inFlagAddr _ _ _ _ _ hEq.symm).elim
    · exact (flatRedAddr_ne_inFlagAddr _ _ _ _ _ hEq.symm).elim
    · by_cases hh0 : h'.val = 0 <;>
        simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at hsrc <;>
        rcases hsrc with ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ <;> simp [AccessKind.writes] at hw
    · exact (inFlagAddr_ne_redFlagAddr _ _ _ _ hEq).elim

theorem allowedOcc_noWrite_redFlag {occ : Occurrence} (h : RepAllowedOcc occ) (r : Fin 4) (k : Fin 3)
    (hNotDel : ∀ sI, occ ≠ .delivered (ring (fromRank r)) (flatRingTransfer (fromRank r) k) sI) :
    occ.extendsRelease (.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) := by
  intro ak m hacc hw
  rcases h with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', rnd, rfl⟩ | ⟨r', h', sI, rfl⟩
  · cases ak <;> simp [AccessKind.writes] at hw <;>
      cases m <;> simp [Occurrence.access] at hacc
    exact (flatInAddr_ne_redFlagAddr _ _ _ _ _ hacc.symm).elim
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  · simp only [Occurrence.access, prodRmwEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    exact (cntAddr_ne_redFlagAddr _ _ _ _ hacc.2.1.symm).elim
  · simp only [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    exact (inFlagAddr_ne_redFlagAddr _ _ _ _ hacc.2.1.symm).elim
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  · cases ak <;> simp [AccessKind.writes] at hw <;>
      cases m <;> simp [Occurrence.access] at hacc
    split at hacc
    · rcases hacc with hEq | hEq
      · exact (outAddr_ne_redFlagAddr _ _ _ _ hEq.symm).elim
      · exact (outAddr_ne_redFlagAddr _ _ _ _ hEq.symm).elim
    · rcases hacc with hEq | hEq
      · exact (flatRedAddr_ne_redFlagAddr _ _ _ _ _ hEq.symm).elim
      · exact (flatRedAddr_ne_redFlagAddr _ _ _ _ _ hEq.symm).elim
  · simp only [Occurrence.access, waitInEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp only [Occurrence.access, waitRedEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hw
  · simp [Occurrence.access, flatPutEmit, flatRingTransfer, Event.accesses] at hacc
  · simp [Occurrence.access, syncBumpEmit, Event.accesses, Bump.accesses] at hacc
  · simp [Occurrence.access, syncWaitEmit, Event.accesses] at hacc
  · simp only [Occurrence.access, flatRingTransfer, Event.accesses, Bump.accesses,
      Option.map_some, Option.getD_some, List.map_cons, List.map_nil, List.mem_append,
      List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hacc
    rcases hacc with ((⟨_, hEq, _⟩ | ⟨_, hEq, _⟩) | hsrc) | ⟨_, hEq, _⟩
    · exact (flatRedAddr_ne_redFlagAddr _ _ _ _ _ hEq.symm).elim
    · exact (flatRedAddr_ne_redFlagAddr _ _ _ _ _ hEq.symm).elim
    · by_cases hh0 : h'.val = 0 <;>
        simp only [hh0, ↓reduceIte, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil,
          or_false, Prod.mk.injEq] at hsrc <;>
        rcases hsrc with ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ <;> simp [AccessKind.writes] at hw
    · obtain ⟨hrEq, hsEq⟩ := redFlagAddr_inj hEq
      have hr' : r' = fromRank r := by rw [← fromRank_toRank r', ← hrEq]
      subst hr'
      have hst : stageOf (fromRank r) (segOf (fromRank r) ⟨h'.val, by omega⟩) =
          stageOf (fromRank r) (segOf (fromRank r) ⟨k.val, by omega⟩) :=
        congrArg (stageOf (fromRank r)) (hsEq.symm.trans (segOf_fromRank r k).symm)
      rw [stageOf_segOf, stageOf_segOf] at hst
      have hkEq : h' = k := Fin.ext (by simpa using congrArg Fin.val hst)
      subst hkEq
      exact (hNotDel sI rfl).elim

end
end VeriTile.Bench.T08.K21RepairedRingLaunch
