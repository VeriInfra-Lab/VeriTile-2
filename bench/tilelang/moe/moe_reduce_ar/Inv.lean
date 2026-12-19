import bench.tilelang.moe.moe_reduce_ar.Contract
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.22 (`#287`): TileScale `moe_reduce_ar` — Invariant and Counting-Edge-Free Happens-Before (`Inv.lean`)

Defines:
1. `TSHB`: counting-edge-free happens-before relation (program order + CUDA atomic reads-from +
   transitivity) that embeds directly into signed `VeriTile.Dist.HB` for arbitrary `reach` and `p`.
2. `ProdPhase`, `ConsPhase`, `PhaseState`: finite phase abstraction for the 6 actors
   (`tsProd r s` and `tsCons r`).
3. `OccKind`: exact classification of every occurrence in a reachable history of
   `tsLaunch .sys Bool.true reach w vals`.
4. `TSInvAt`: full run invariant capturing cursors, memory state, tight frame, producer counter
   race accounting, and the `TSHB` edges needed for `DRF`, `NoFault`, `ImplementsAll`, and `Completes`.
-/

namespace VeriTile.Bench.TileScale.MoeReduceAR.Proof

open VeriTile VeriTile.Triton VeriTile.Dist

noncomputable section

/-! ## 1. Counting-Edge-Free Happens-Before `TSHB` -/

/-- Synchronizing CUDA atomic reads-from + program-order relation for `tsLaunch`,
independent of `p : Addr` and `reach : ShmemReach`. -/
inductive TSHB (h : History) : Nat → Nat → Prop
  | po {i j : Nat} {x y : Occurrence} {a : Agent}
      (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
      (hpx : x.program? = some a) (hpy : y.program? = some a) : TSHB h i j
  | rf {i j : Nat} {x y : Occurrence} {rel acq : Agent × Event}
      {c : Counter} {s s' : Scope} {o o' : MemOrder}
      (hx : h[i]? = some x) (hy : h[j]? = some y)
      (hrelEv : x.event? = some rel) (hacqEv : y.event? = some acq)
      (hrel : rel.2.releaseOf? = some (c, .atomic s o))
      (hacq : acq.2.acquireOf? = some (c, .atomic s' o'))
      (hoRel : o.releases = Bool.true) (hoAcq : o'.acquires = Bool.true)
      (hs : s.covers rel.1 acq.1) (hs' : s'.covers rel.1 acq.1)
      (hrf : ReadsFrom h i j c) : TSHB h i j
  | trans {i j k : Nat} (h1 : TSHB h i j) (h2 : TSHB h j k) : TSHB h i k

theorem TSHB.lt {h : History} {i j : Nat} (e : TSHB h i j) : i < j := by
  induction e with
  | po hlt _ _ _ _ => exact hlt
  | rf _ _ _ _ _ _ _ _ _ _ hrf => exact hrf.1
  | trans _ _ ih1 ih2 => exact Nat.lt_trans ih1 ih2

theorem TSHB.lt_len {h : History} {i j : Nat} (e : TSHB h i j) : j < h.length := by
  induction e with
  | po _ _ hy _ _ => exact (List.getElem?_eq_some_iff.mp hy).1
  | rf _ hy _ _ _ _ _ _ _ _ _ => exact (List.getElem?_eq_some_iff.mp hy).1
  | trans _ _ _ ih2 => exact ih2

theorem TSHB.mono_append {h : History} {i j : Nat} (e : TSHB h i j) (extra : List Occurrence) :
    TSHB (h ++ extra) i j := by
  induction e with
  | @po i0 j0 _ _ _ hlt hx hy hpx hpy =>
    have hi : i0 < h.length := (List.getElem?_eq_some_iff.mp hx).1
    have hj : j0 < h.length := (List.getElem?_eq_some_iff.mp hy).1
    exact .po hlt (by rw [List.getElem?_append_left hi]; exact hx)
      (by rw [List.getElem?_append_left hj]; exact hy) hpx hpy
  | @rf i0 j0 _ _ _ _ _ _ _ _ _ hx hy hrelEv hacqEv hrel hacq hoRel hoAcq hs hs' hrf =>
    have hi : i0 < h.length := (List.getElem?_eq_some_iff.mp hx).1
    have hj : j0 < h.length := (List.getElem?_eq_some_iff.mp hy).1
    refine .rf (by rw [List.getElem?_append_left hi]; exact hx)
      (by rw [List.getElem?_append_left hj]; exact hy)
      hrelEv hacqEv hrel hacq hoRel hoAcq hs hs' ⟨hrf.1, ?_, hrf.2.2⟩
    intro k z hki hkj hz
    have hk : k < h.length := Nat.lt_trans hkj hj
    rw [List.getElem?_append_left hk] at hz
    exact hrf.2.1 k z hki hkj hz
  | trans _ _ ih1 ih2 => exact .trans ih1 ih2

/-- Every `TSHB` edge embeds into signed `VeriTile.Dist.HB` for arbitrary `p : Addr` and `reach`. -/
theorem TSHB.toHB {crossScope : Scope} {prodRepair : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {h : History} {i j : Nat} (e : TSHB h i j) (p : Addr) :
    HB (tsLaunch crossScope prodRepair reach w vals) h p i j := by
  induction e with
  | po hlt hx hy hpx hpy =>
    exact .single ⟨_, _, hx, hy, hlt, Or.inl ⟨_, hpx, hpy⟩⟩
  | @rf i0 j0 _ _ rel acq _ _ _ _ _ hx hy hrelEv hacqEv hrel hacq hoRel hoAcq hs hs' hrf =>
    have hatRel : (h[i0]? >>= Occurrence.event?) = some rel := by simp [hx, hrelEv]
    have hatAcq : (h[j0]? >>= Occurrence.event?) = some acq := by simp [hy, hacqEv]
    have hsync : SyncEdge reach p rel acq :=
      ⟨_, _, _, hrel, hacq, ⟨hoRel, hoAcq, hs, hs'⟩⟩
    exact SyncEdge.hb_of_readsFrom hsync hatRel hatAcq hrel hrf
  | trans _ _ ih1 ih2 => exact HB.trans ih1 ih2

/-! ## 2. Actor Phases and State Abstraction -/

inductive ProdPhase
  | p0_store
  | p1_rmw
  | p2_loserFin
  | p3_loserDone
  | p4_winFlag
  | p5_winFlagEmit
  | p6_winReset
  | p7_winResetEmit
  | p8_winFin
  | p9_winDone
  deriving DecidableEq

def ProdPhase.cursor (r s : Fin 2) : ProdPhase → Option (Cursor PC)
  | .p0_store => some (.ready .prodStore)
  | .p1_rmw => some (.waiting (prodRmwEmit Bool.true r s) [] prodAfterRmw)
  | .p2_loserFin => some (.ready .prodFinish)
  | .p3_loserDone => none
  | .p4_winFlag => some (.ready .prodFlag)
  | .p5_winFlagEmit => some (.waiting (prodFlagEmit r s) [] (fun _ => .prodReset))
  | .p6_winReset => some (.ready .prodReset)
  | .p7_winResetEmit => some (.waiting (prodResetEmit r s) [] (fun _ => .prodFinish))
  | .p8_winFin => some (.ready .prodFinish)
  | .p9_winDone => none

def ProdPhase.isPostStore : ProdPhase → Bool
  | .p0_store => Bool.false
  | _ => Bool.true

def ProdPhase.isPostRmw : ProdPhase → Bool
  | .p0_store | .p1_rmw => Bool.false
  | _ => Bool.true

def ProdPhase.isLoser : ProdPhase → Bool
  | .p2_loserFin | .p3_loserDone => Bool.true
  | _ => Bool.false

def ProdPhase.isWinner : ProdPhase → Bool
  | .p4_winFlag | .p5_winFlagEmit | .p6_winReset | .p7_winResetEmit | .p8_winFin | .p9_winDone => Bool.true
  | _ => Bool.false

def ProdPhase.isPostFlag : ProdPhase → Bool
  | .p6_winReset | .p7_winResetEmit | .p8_winFin | .p9_winDone => Bool.true
  | _ => Bool.false

def ProdPhase.isPostReset : ProdPhase → Bool
  | .p8_winFin | .p9_winDone => Bool.true
  | _ => Bool.false

def ProdPhase.isDone : ProdPhase → Bool
  | .p3_loserDone | .p9_winDone => Bool.true
  | _ => Bool.false

def ProdPhase.rem : ProdPhase → Nat
  | .p0_store => 7
  | .p1_rmw => 6
  | .p2_loserFin => 1
  | .p3_loserDone => 0
  | .p4_winFlag => 5
  | .p5_winFlagEmit => 4
  | .p6_winReset => 3
  | .p7_winResetEmit => 2
  | .p8_winFin => 1
  | .p9_winDone => 0

inductive ConsPhase
  | c0_waitFlag
  | c1_waitFlagEmit
  | c2_localReduce
  | c3_pubReadyEmit
  | c4_waitPeer
  | c5_waitPeerEmit
  | c6_allReduce
  | c7_done
  deriving DecidableEq

def ConsPhase.cursor (r : Fin 2) : ConsPhase → Option (Cursor PC)
  | .c0_waitFlag => some (.ready .consWaitFlag)
  | .c1_waitFlagEmit => some (.waiting (consWaitFlagEmit r) [] (fun _ => .consLocalReduce))
  | .c2_localReduce => some (.ready .consLocalReduce)
  | .c3_pubReadyEmit => some (.waiting (consPubReadyEmit .sys r) [] (fun _ => .consWaitPeer))
  | .c4_waitPeer => some (.ready .consWaitPeer)
  | .c5_waitPeerEmit => some (.waiting (consWaitPeerEmit .sys r) [] (fun _ => .consAllReduce))
  | .c6_allReduce => some (.ready .consAllReduce)
  | .c7_done => none

def ConsPhase.isPostWaitFlag : ConsPhase → Bool
  | .c0_waitFlag | .c1_waitFlagEmit => Bool.false
  | _ => Bool.true

def ConsPhase.isPostLocalReduce : ConsPhase → Bool
  | .c3_pubReadyEmit | .c4_waitPeer | .c5_waitPeerEmit | .c6_allReduce | .c7_done => Bool.true
  | _ => Bool.false

def ConsPhase.isPostPubReady : ConsPhase → Bool
  | .c4_waitPeer | .c5_waitPeerEmit | .c6_allReduce | .c7_done => Bool.true
  | _ => Bool.false

def ConsPhase.isPostWaitPeer : ConsPhase → Bool
  | .c6_allReduce | .c7_done => Bool.true
  | _ => Bool.false

def ConsPhase.rem : ConsPhase → Nat
  | .c0_waitFlag => 7
  | .c1_waitFlagEmit => 6
  | .c2_localReduce => 5
  | .c3_pubReadyEmit => 4
  | .c4_waitPeer => 3
  | .c5_waitPeerEmit => 2
  | .c6_allReduce => 1
  | .c7_done => 0

structure PhaseState where
  stP : Fin 2 → Fin 2 → ProdPhase
  stC : Fin 2 → ConsPhase

def initPhase : PhaseState where
  stP _ _ := .p0_store
  stC _ := .c0_waitFlag

def expectedCnt (p0 p1 : ProdPhase) : Nat :=
  if p0.isPostReset || p1.isPostReset then 0
  else (if p0.isPostRmw then 1 else 0) + (if p1.isPostRmw then 1 else 0)

/-! ## 3. Occurrence Classification and History Positions -/

/-- Exact classification of every occurrence that can appear in a reachable history of
`tsLaunch .sys true reach w vals`. -/
inductive OccKind (ph : PhaseState) : Occurrence → Prop
  | idle (a : Agent) : OccKind ph (.segment a ∅ ∅)
  | prodStore (r s : Fin 2) (h : (ph.stP r s).isPostStore = Bool.true) :
      OccKind ph (.segment (tsProd r s) ∅ { p | p ∈ prodWriteAddrs r s })
  | prodRmw (r s : Fin 2) (h : (ph.stP r s).isPostRmw = Bool.true) :
      OccKind ph (.issued (tsProd r s) (prodRmwEmit Bool.true r s))
  | prodFlag (r s : Fin 2) (h : (ph.stP r s).isPostFlag = Bool.true) :
      OccKind ph (.issued (tsProd r s) (prodFlagEmit r s))
  | prodReset (r s : Fin 2) (h : (ph.stP r s).isPostReset = Bool.true) :
      OccKind ph (.issued (tsProd r s) (prodResetEmit r s))
  | consWaitFlag (r : Fin 2) (h : (ph.stC r).isPostWaitFlag = Bool.true) :
      OccKind ph (.issued (tsCons r) (consWaitFlagEmit r))
  | consLocalReduce (r : Fin 2) (h : (ph.stC r).isPostLocalReduce = Bool.true) :
      OccKind ph (.segment (tsCons r) { p | p ∈ consLocalReadAddrs r } { p | p ∈ consLocalWriteAddrs r })
  | consPubReady (r : Fin 2) (h : (ph.stC r).isPostPubReady = Bool.true) :
      OccKind ph (.issued (tsCons r) (consPubReadyEmit .sys r))
  | consWaitPeer (r : Fin 2) (h : (ph.stC r).isPostWaitPeer = Bool.true) :
      OccKind ph (.issued (tsCons r) (consWaitPeerEmit .sys r))
  | consAllReduce (r : Fin 2) (h : ph.stC r = .c7_done) :
      OccKind ph (.segment (tsCons r) { p | p ∈ consAllReduceReadAddrs } { p | p ∈ consAllReduceWriteAddrs r })

def atProdStore (h : History) (i : Nat) (r s : Fin 2) : Prop :=
  h[i]? = some (.segment (tsProd r s) ∅ { p | p ∈ prodWriteAddrs r s })

def atProdRmw (h : History) (i : Nat) (r s : Fin 2) : Prop :=
  h[i]? = some (.issued (tsProd r s) (prodRmwEmit Bool.true r s))

def atProdFlag (h : History) (i : Nat) (r s : Fin 2) : Prop :=
  h[i]? = some (.issued (tsProd r s) (prodFlagEmit r s))

def atConsWaitFlag (h : History) (i : Nat) (r : Fin 2) : Prop :=
  h[i]? = some (.issued (tsCons r) (consWaitFlagEmit r))

def atConsLocalReduce (h : History) (i : Nat) (r : Fin 2) : Prop :=
  h[i]? = some (.segment (tsCons r) { p | p ∈ consLocalReadAddrs r } { p | p ∈ consLocalWriteAddrs r })

def atConsPubReady (h : History) (i : Nat) (r : Fin 2) : Prop :=
  h[i]? = some (.issued (tsCons r) (consPubReadyEmit .sys r))

def atConsWaitPeer (h : History) (i : Nat) (r : Fin 2) : Prop :=
  h[i]? = some (.issued (tsCons r) (consWaitPeerEmit .sys r))

def atConsAllReduce (h : History) (i : Nat) (r : Fin 2) : Prop :=
  h[i]? = some (.segment (tsCons r) { p | p ∈ consAllReduceReadAddrs } { p | p ∈ consAllReduceWriteAddrs r })

/-! ## 4. Main Run Invariant `TSInvAt` and Initial State Proof -/

structure TSInvAt (vals : Inputs) (s₀ : DistState)
    (ph : PhaseState) (c : Config PC) : Prop where
  -- Cursors and pending transfers
  pending_nil : c.pending = []
  pc_prod : ∀ r s : Fin 2, c.pc (tsProd r s) = (ph.stP r s).cursor r s
  pc_cons : ∀ r : Fin 2, c.pc (tsCons r) = (ph.stC r).cursor r
  pc_other : ∀ a : Agent, (∀ r s, a ≠ tsProd r s) → (∀ r, a ≠ tsCons r) → c.pc a = none
  -- History classification
  hist_kind : ∀ (i : Nat) (x : Occurrence), c.history[i]? = some x → OccKind ph x
  -- Producer counter race accounting (on rank r, at most one loser and at most one winner)
  prod_not_both_loser : ∀ r : Fin 2, ¬ ((ph.stP r 0).isLoser = Bool.true ∧ (ph.stP r 1).isLoser = Bool.true)
  prod_win_other_loser : ∀ r s : Fin 2, (ph.stP r s).isWinner = Bool.true →
    (ph.stP r (otherRank s)).isLoser = Bool.true
  -- Synchronization ordering of phases
  cons_waitFlag_requires_flag : ∀ r : Fin 2, (ph.stC r).isPostWaitFlag = Bool.true →
    (ph.stP r 0).isPostFlag = Bool.true ∨ (ph.stP r 1).isPostFlag = Bool.true
  cons_waitPeer_requires_peerPub : ∀ r : Fin 2, (ph.stC r).isPostWaitPeer = Bool.true →
    (ph.stC (otherRank r)).isPostPubReady = Bool.true
  -- Memory state invariants
  mem_gemm : ∀ r s col : Fin 2, (ph.stP r s).isPostStore = Bool.true →
    c.mem.cell (gemmAddr r s col) = .of .bf16 (some (vals r s col))
  mem_cnt : ∀ r : Fin 2, c.mem.cell (cntAddr r) = .of .nat (expectedCnt (ph.stP r 0) (ph.stP r 1))
  mem_flag : ∀ r : Fin 2, c.mem.cell (flagAddr r) =
    .of .nat (if (ph.stP r 0).isPostFlag || (ph.stP r 1).isPostFlag then 1 else 0)
  mem_reduce : ∀ src col : Fin 2, (ph.stC src).isPostLocalReduce = Bool.true →
    c.mem.cell (reduceAddr src col) =
      .of .bf16 (some (tsSlotOrder.eval (fun slot => vals src slot col)))
  mem_topkDone_diag : ∀ r : Fin 2, c.mem.cell (topkDoneAddr r r) = .of .nat 0
  mem_topkDone_off : ∀ src : Fin 2, c.mem.cell (topkDoneAddr (otherRank src) src) =
    .of .nat (if (ph.stC src).isPostPubReady then 1 else 0)
  mem_out : ∀ r col : Fin 2, ph.stC r = .c7_done →
    c.mem.cell (outAddr r col) =
      .of .bf16 (some ((tsRankOrder r (0, col)).eval (fun src =>
        tsSlotOrder.eval (fun slot => vals src slot col))))
  mem_frame : ∀ p : Addr, ¬ IsTSCell p → c.mem.cell p = s₀.cell p
  -- Witnessed history positions & TSHB edges for DRF
  has_prodStore : ∀ r s : Fin 2, (ph.stP r s).isPostStore = Bool.true → ∃ i, atProdStore c.history i r s
  has_prodRmw : ∀ r s : Fin 2, (ph.stP r s).isPostRmw = Bool.true → ∃ i, atProdRmw c.history i r s
  has_prodFlag : ∀ r s : Fin 2, (ph.stP r s).isPostFlag = Bool.true → ∃ i, atProdFlag c.history i r s
  has_consWaitFlag : ∀ r : Fin 2, (ph.stC r).isPostWaitFlag = Bool.true → ∃ i, atConsWaitFlag c.history i r
  has_consLocalReduce : ∀ r : Fin 2, (ph.stC r).isPostLocalReduce = Bool.true → ∃ i, atConsLocalReduce c.history i r
  has_consPubReady : ∀ r : Fin 2, (ph.stC r).isPostPubReady = Bool.true → ∃ i, atConsPubReady c.history i r
  has_consWaitPeer : ∀ r : Fin 2, (ph.stC r).isPostWaitPeer = Bool.true → ∃ i, atConsWaitPeer c.history i r
  -- Unique history occurrences for sync writes (needed for ReadsFrom!)
  uniq_prodFlag : ∀ r s1 s2 i1 i2, atProdFlag c.history i1 r s1 → atProdFlag c.history i2 r s2 →
    s1 = s2 ∧ i1 = i2
  uniq_consPubReady : ∀ r i1 i2, atConsPubReady c.history i1 r → atConsPubReady c.history i2 r →
    i1 = i2
  -- Key HB invariants along the 4-hop chain:
  --   prodStore →po→ prodRmw(loser) →rf(acq_rel)→ prodRmw(winner) →po→ prodFlag →rf→ consWaitFlag →po→ consLocalReduce
  --   consLocalReduce(src) →po→ consPubReady(src) →rf(sys)→ consWaitPeer(dst) →po→ consAllReduce(dst)
  hb_store_rmw : ∀ r s i j, atProdStore c.history i r s → atProdRmw c.history j r s →
    TSHB c.history i j
  hb_loserRmw_winRmw : ∀ r s i j, (ph.stP r s).isWinner = Bool.true →
    atProdRmw c.history i r (otherRank s) → atProdRmw c.history j r s → TSHB c.history i j
  hb_store_flag : ∀ r w s i j, atProdStore c.history i r s → atProdFlag c.history j r w →
    TSHB c.history i j
  hb_store_waitFlag : ∀ r s i j, atProdStore c.history i r s → atConsWaitFlag c.history j r →
    TSHB c.history i j
  hb_store_localReduce : ∀ r s i j, atProdStore c.history i r s → atConsLocalReduce c.history j r →
    TSHB c.history i j
  hb_localReduce_pubReady : ∀ r i j, atConsLocalReduce c.history i r → atConsPubReady c.history j r →
    TSHB c.history i j
  hb_localReduce_waitPeer : ∀ r i j, atConsLocalReduce c.history i (otherRank r) → atConsWaitPeer c.history j r →
    TSHB c.history i j
  hb_localReduce_allReduce : ∀ src dst i j, atConsLocalReduce c.history i src → atConsAllReduce c.history j dst →
    TSHB c.history i j

/-- `TSInvAt` holds on the initial configuration `(tsLaunch .sys true reach w vals).initial s₀`
whenever `ClearedTSFlags s₀`. -/
theorem init_inv {reach : ShmemReach} {w : CellWrites}
    {vals : Inputs} {s₀ : DistState}
    (hClr : ClearedTSFlags s₀) :
    TSInvAt vals s₀ initPhase
      ((tsLaunch .sys Bool.true reach w vals).initial s₀) where
  pending_nil := rfl
  pc_prod r s := by simp [Launch.initial, tsLaunch_start_prod, initPhase, ProdPhase.cursor]
  pc_cons r := by simp [Launch.initial, tsLaunch_start_cons, initPhase, ConsPhase.cursor]
  pc_other a hP hC := by simp [Launch.initial, tsLaunch_start_other _ _ _ _ _ a hP hC]
  hist_kind i x hx := by simp [Launch.initial] at hx
  prod_not_both_loser r h := by simp [initPhase, ProdPhase.isLoser] at h
  prod_win_other_loser r s h := by simp [initPhase, ProdPhase.isWinner] at h
  cons_waitFlag_requires_flag r h := by simp [initPhase, ConsPhase.isPostWaitFlag] at h
  cons_waitPeer_requires_peerPub r h := by simp [initPhase, ConsPhase.isPostWaitPeer] at h
  mem_gemm r s col h := by simp [initPhase, ProdPhase.isPostStore] at h
  mem_cnt r := by simpa [Launch.initial, initPhase, expectedCnt, ProdPhase.isPostReset, ProdPhase.isPostRmw] using hClr.cntZero r
  mem_flag r := by simpa [Launch.initial, initPhase, ProdPhase.isPostFlag] using hClr.flagZero r
  mem_reduce src col h := by simp [initPhase, ConsPhase.isPostLocalReduce] at h
  mem_topkDone_diag r := hClr.topkDoneZero r r
  mem_topkDone_off src := by simpa [Launch.initial, initPhase, ConsPhase.isPostPubReady] using hClr.topkDoneZero (otherRank src) src
  mem_out r col h := by simp [initPhase] at h
  mem_frame _ _ := rfl
  has_prodStore r s h := by simp [initPhase, ProdPhase.isPostStore] at h
  has_prodRmw r s h := by simp [initPhase, ProdPhase.isPostRmw] at h
  has_prodFlag r s h := by simp [initPhase, ProdPhase.isPostFlag] at h
  has_consWaitFlag r h := by simp [initPhase, ConsPhase.isPostWaitFlag] at h
  has_consLocalReduce r h := by simp [initPhase, ConsPhase.isPostLocalReduce] at h
  has_consPubReady r h := by simp [initPhase, ConsPhase.isPostPubReady] at h
  has_consWaitPeer r h := by simp [initPhase, ConsPhase.isPostWaitPeer] at h
  uniq_prodFlag _ _ _ _ _ h1 _ := by simp [atProdFlag, Launch.initial] at h1
  uniq_consPubReady _ _ _ h1 _ := by simp [atConsPubReady, Launch.initial] at h1
  hb_store_rmw _ _ _ _ h1 _ := by simp [atProdStore, Launch.initial] at h1
  hb_loserRmw_winRmw _ _ _ _ _ h1 _ := by simp [atProdRmw, Launch.initial] at h1
  hb_store_flag _ _ _ _ _ h1 _ := by simp [atProdStore, Launch.initial] at h1
  hb_store_waitFlag _ _ _ _ h1 _ := by simp [atProdStore, Launch.initial] at h1
  hb_store_localReduce _ _ _ _ h1 _ := by simp [atProdStore, Launch.initial] at h1
  hb_localReduce_pubReady _ _ _ h1 _ := by simp [atConsLocalReduce, Launch.initial] at h1
  hb_localReduce_waitPeer _ _ _ h1 _ := by simp [atConsLocalReduce, Launch.initial] at h1
  hb_localReduce_allReduce _ _ _ _ h1 _ := by simp [atConsLocalReduce, Launch.initial] at h1

#axiomsClean TSHB.toHB
#axiomsClean init_inv

end
end VeriTile.Bench.TileScale.MoeReduceAR.Proof
