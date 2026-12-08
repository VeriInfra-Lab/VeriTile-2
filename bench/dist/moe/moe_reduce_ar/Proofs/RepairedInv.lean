import bench.dist.moe.moe_reduce_ar.Contract

/-! Reachable-state invariant for the repaired 8-actor D5 `moe_reduce_ar` launch
(`d5Launch true true inp reach w`, `#188`).

Tracks each producer CTA's stage (`0..7`), each consumer CTA's stage (`0..17`),
exact history indices of all emitted segments and events, cumulative `HB` edges
across:
- producer store → `acq_rel` counter RMW → last-arriver `acq_rel` counter RMW →
  `gemm_done_flag` sys/release → plain `gemm_counter` reset;
- `gemm_done_flag` sys/release → consumer `gemm_done_flag` gpu/acquire →
  local top-k reduction → single-counter `barrier_on_this_grid` phase 1
  (`RoundEdge`, `k = 1`, `thresh = 2`) → `topk_done_ptr` sys/release →
  peer `topk_done_ptr` sys/acquire → single-counter `barrier_on_this_grid` phase 2
  (`RoundEdge`, `k = 2`, `thresh = 4`) → cross-PE allreduce;

plus exact per-actor barrier arrival counts for `RosterDiscipline` and a 14-case
inductive `OccClass` classifying every history occurrence cleanly. -/

namespace VeriTile.Bench.MoeReduceAR.Repaired
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.MoeReduceAR.Contract

/-- Shorthand for the repaired 8-actor D5 launch (`repairCounter = true`, `withPreBarrier = true`). -/
noncomputable abbrev repLaunch (inp : Inputs) (reach : ShmemReach) (w : CellWrites) : Launch PC :=
  d5Launch true true inp reach w

/-- Exact cursor form of producer CTA `prod r k` at stage `0..7`:
- `0`: ready at `prodStore`
- `1`: waiting to fire `prodCounterEmit true r k` (after `prodStoreSeg`)
- `2`: ready at `prodDone` (first arriver, observed `old = 0`)
- `3`: finished as first arriver
- `4`: ready at `prodPublish` (last arriver, observed `old = 1`)
- `5`: waiting to fire `prodPublishEmit r k`
- `6`: ready at `prodReset` (after publishing `gemmDoneCell r`)
- `7`: finished as last arriver (after plain reset of `cntCell r`) -/
def ProdAt (r k : Fin 2) (cur : Option (Cursor PC)) : Nat → Prop
  | 0 => cur = some (.ready .prodStore)
  | 1 => cur = some (.waiting (prodCounterEmit true r k) [] fun vs =>
      match vs.head? with
      | some (some c) => if c.readAs .nat = some 1 then .prodPublish else .prodDone
      | _ => .prodDone)
  | 2 => cur = some (.ready .prodDone)
  | 3 => cur = none
  | 4 => cur = some (.ready .prodPublish)
  | 5 => cur = some (.waiting (prodPublishEmit r k) [] fun _ => .prodReset)
  | 6 => cur = some (.ready .prodReset)
  | 7 => cur = none
  | _ => False

/-- Exact cursor form of consumer CTA `cons r p` at stage `0..17` (`p = 1` jumps
from stage `5` directly to stage `12` at `consPostArrive`). -/
def ConsAt (r p : Fin 2) (cur : Option (Cursor PC)) : Nat → Prop
  | 0 => cur = some (.ready .consGemmWait)
  | 1 => cur = some (.waiting (consGemmWaitEmit r p) [] fun _ => .consLocalReduce)
  | 2 => cur = some (.ready .consLocalReduce)
  | 3 => cur = some (.waiting (consBarArriveEmit r p) [] fun _ => .consPreWait)
  | 4 => cur = some (.ready .consPreWait)
  | 5 => cur = some (.waiting (consBarWaitEmit r p 2) [] fun _ =>
      if p = 0 then .consPublish else .consPostArrive)
  | 6 => p = 0 ∧ cur = some (.ready .consPublish)
  | 7 => p = 0 ∧ cur = some (.waiting (consPublishEmit r) [] fun _ => .consPoll0)
  | 8 => p = 0 ∧ cur = some (.ready .consPoll0)
  | 9 => p = 0 ∧ cur = some (.waiting (consPollEmit r 0) [] fun _ => .consPoll1)
  | 10 => p = 0 ∧ cur = some (.ready .consPoll1)
  | 11 => p = 0 ∧ cur = some (.waiting (consPollEmit r 1) [] fun _ => .consPostArrive)
  | 12 => cur = some (.ready .consPostArrive)
  | 13 => cur = some (.waiting (consBarArriveEmit r p) [] fun _ => .consPostWait)
  | 14 => cur = some (.ready .consPostWait)
  | 15 => cur = some (.waiting (consBarWaitEmit r p 4) [] fun _ => .consAllReduce)
  | 16 => cur = some (.ready .consAllReduce)
  | 17 => cur = none
  | _ => False

/-- Number of counter RMWs fired on rank `r` (`0, 1, 2`). -/
def rankProdArrivals (pSt : Fin 2 → Fin 2 → Nat) (r : Fin 2) : Nat :=
  (if 2 ≤ pSt r 0 then 1 else 0) + (if 2 ≤ pSt r 1 then 1 else 0)

/-- Whether rank `r`'s last producer has fired `prodPublishEmit`. -/
def rankGemmPublished (pSt : Fin 2 → Fin 2 → Nat) (r : Fin 2) : Bool :=
  decide (6 ≤ pSt r 0) || decide (6 ≤ pSt r 1)

/-- Whether rank `r`'s last producer has executed `prodResetSeg`. -/
def rankCounterReset (pSt : Fin 2 → Fin 2 → Nat) (r : Fin 2) : Bool :=
  decide (pSt r 0 = 7) || decide (pSt r 1 = 7)

/-- Expected barrier arrival count of `cons r p` on `gridBar r` (`0, 1, 2`). -/
def consBarArrivals (cSt : Fin 2 → Fin 2 → Nat) (r p : Fin 2) : Nat :=
  (if 4 ≤ cSt r p then 1 else 0) + (if 14 ≤ cSt r p then 1 else 0)

/-- Ghost state tracking exact stages and history indices of all 8 actors. -/
structure Ghost where
  pSt : Fin 2 → Fin 2 → Nat
  cSt : Fin 2 → Fin 2 → Nat
  iProdStore : Fin 2 → Fin 2 → Nat
  iProdCnt : Fin 2 → Fin 2 → Nat
  iProdPub : Fin 2 → Nat
  iProdReset : Fin 2 → Nat
  iConsGemmWait : Fin 2 → Fin 2 → Nat
  iConsLocalRed : Fin 2 → Fin 2 → Nat
  iConsPreArr : Fin 2 → Fin 2 → Nat
  iConsPreWait : Fin 2 → Fin 2 → Nat
  iConsPub : Fin 2 → Nat
  iConsPoll0 : Fin 2 → Nat
  iConsPoll1 : Fin 2 → Nat
  iConsPostArr : Fin 2 → Fin 2 → Nat
  iConsPostWait : Fin 2 → Fin 2 → Nat
  iConsAR : Fin 2 → Fin 2 → Nat

/-- Initial ghost state before any step runs. -/
def initGhost : Ghost where
  pSt _ _ := 0
  cSt _ _ := 0
  iProdStore _ _ := 0
  iProdCnt _ _ := 0
  iProdPub _ := 0
  iProdReset _ := 0
  iConsGemmWait _ _ := 0
  iConsLocalRed _ _ := 0
  iConsPreArr _ _ := 0
  iConsPreWait _ _ := 0
  iConsPub _ := 0
  iConsPoll0 _ := 0
  iConsPoll1 _ := 0
  iConsPostArr _ _ := 0
  iConsPostWait _ _ := 0
  iConsAR _ _ := 0

/-- 14-constructor classification of every occurrence in a reachable repaired D5 history,
avoiding large nested disjunctions in `DRF` and `SoundLaunch` proofs. -/
inductive OccClass (g : Ghost) : Nat → Occurrence → Prop where
  | emptySeg (i : Nat) (a : Agent) :
      OccClass g i (.segment a ∅ ∅)
  | prodStore (r k : Fin 2) :
      1 ≤ g.pSt r k →
      OccClass g (g.iProdStore r k)
        (.segment (prod r k) ∅ {gemmCell r.val k.val 0, gemmCell r.val k.val 1})
  | prodCnt (r k : Fin 2) :
      2 ≤ g.pSt r k →
      OccClass g (g.iProdCnt r k)
        (.issued (prod r k) (prodCounterEmit true r k))
  | prodPub (r k : Fin 2) :
      6 ≤ g.pSt r k →
      OccClass g (g.iProdPub r)
        (.issued (prod r k) (prodPublishEmit r k))
  | prodReset (r k : Fin 2) :
      g.pSt r k = 7 →
      OccClass g (g.iProdReset r)
        (.segment (prod r k) ∅ {cntCell r.val})
  | consGemmWait (r p : Fin 2) :
      2 ≤ g.cSt r p →
      OccClass g (g.iConsGemmWait r p)
        (.issued (cons r p) (consGemmWaitEmit r p))
  | consLocalRed (r p : Fin 2) :
      3 ≤ g.cSt r p →
      OccClass g (g.iConsLocalRed r p)
        (.segment (cons r p) {gemmCell r.val 0 p.val, gemmCell r.val 1 p.val} {reduceCell r.val p.val})
  | consPreArr (r p : Fin 2) :
      4 ≤ g.cSt r p →
      OccClass g (g.iConsPreArr r p)
        (.issued (cons r p) (consBarArriveEmit r p))
  | consPreWait (r p : Fin 2) :
      6 ≤ g.cSt r p →
      OccClass g (g.iConsPreWait r p)
        (.issued (cons r p) (consBarWaitEmit r p 2))
  | consPub (r : Fin 2) :
      8 ≤ g.cSt r 0 →
      OccClass g (g.iConsPub r)
        (.issued (cons r 0) (consPublishEmit r))
  | consPoll (r peer : Fin 2) (i : Nat) :
      (if peer = 0 then 10 ≤ g.cSt r 0 ∧ i = g.iConsPoll0 r
       else 12 ≤ g.cSt r 0 ∧ i = g.iConsPoll1 r) →
      OccClass g i
        (.issued (cons r 0) (consPollEmit r peer))
  | consPostArr (r p : Fin 2) :
      14 ≤ g.cSt r p →
      OccClass g (g.iConsPostArr r p)
        (.issued (cons r p) (consBarArriveEmit r p))
  | consPostWait (r p : Fin 2) :
      16 ≤ g.cSt r p →
      OccClass g (g.iConsPostWait r p)
        (.issued (cons r p) (consBarWaitEmit r p 4))
  | consAR (r p : Fin 2) :
      17 ≤ g.cSt r p →
      OccClass g (g.iConsAR r p)
        (.segment (cons r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val})

/-- Arrival count of `who` on `gridBar r` in the first `n` entries of `h`. -/
def barArrivalsIn (h : History) (n : Nat) (r : Fin 2) (who : Agent) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩))

/-- Main invariant at ghost state `g` for `repLaunch inp reach w` from `init`. -/
structure D5InvAt (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (g : Ghost) (s : Config PC) : Prop where
  -- Control & pending
  pendingNil : s.pending = []
  otherNone : ∀ a, (∀ r k : Fin 2, a ≠ prod r k) → (∀ r p : Fin 2, a ≠ cons r p) → s.pc a = none
  prodAt : ∀ r k : Fin 2, ProdAt r k (s.pc (prod r k)) (g.pSt r k)
  consAt : ∀ r p : Fin 2, ConsAt r p (s.pc (cons r p)) (g.cSt r p)
  -- Producer mutual exclusion on first/last roles
  prodUniqueLast : ∀ r : Fin 2, ¬ (4 ≤ g.pSt r 0 ∧ 4 ≤ g.pSt r 1)
  prodLastNeedsBoth : ∀ r k : Fin 2, 4 ≤ g.pSt r k → 2 ≤ g.pSt r 0 ∧ 2 ≤ g.pSt r 1
  prodTwoHasLast : ∀ r : Fin 2, 2 ≤ g.pSt r 0 → 2 ≤ g.pSt r 1 → 4 ≤ g.pSt r 0 ∨ 4 ≤ g.pSt r 1
  -- Consumer prerequisites
  consNeedsGemmPub : ∀ r p : Fin 2, 2 ≤ g.cSt r p → rankGemmPublished g.pSt r = true
  consPreWaitNeedsBoth : ∀ r p : Fin 2, 6 ≤ g.cSt r p → 4 ≤ g.cSt r 0 ∧ 4 ≤ g.cSt r 1
  consPoll0NeedsPub : ∀ r : Fin 2, 10 ≤ g.cSt r 0 → 8 ≤ g.cSt 0 0
  consPoll1NeedsPub : ∀ r : Fin 2, 12 ≤ g.cSt r 0 → 8 ≤ g.cSt 1 0
  consPostWaitNeedsBoth : ∀ r p : Fin 2, 16 ≤ g.cSt r p → 14 ≤ g.cSt r 0 ∧ 14 ≤ g.cSt r 1
  -- Memory values
  cntVal : ∀ r : Fin 2,
    s.mem.cell (cntCell r.val) =
      .of .nat (if rankCounterReset g.pSt r then 0 else rankProdArrivals g.pSt r)
  gemmDoneVal : ∀ r : Fin 2,
    s.mem.cell (gemmDoneCell r.val) =
      .of .nat (if rankGemmPublished g.pSt r then 1 else 0)
  topkDoneVal : ∀ r : Fin 2,
    s.mem.cell (topkDoneCell r.val) =
      .of .nat (if 8 ≤ g.cSt r 0 then 1 else 0)
  gemmVal : ∀ r k p : Fin 2, 1 ≤ g.pSt r k →
    s.mem.cell (gemmCell r.val k.val p.val) = MemCell.real (inp r k p)
  reduceVal : ∀ r p : Fin 2, 3 ≤ g.cSt r p →
    s.mem.cell (reduceCell r.val p.val) = MemCell.real (inp r 0 p + inp r 1 p)
  outVal : ∀ r p : Fin 2, 17 ≤ g.cSt r p →
    s.mem.cell (outCell r.val p.val) = MemCell.real ((inp 0 0 p + inp 0 1 p) + (inp 1 0 p + inp 1 1 p))
  frame : ∀ q : Addr, ¬ WrittenByD5 q → s.mem.cell q = init.cell q
  -- History shape & barrier arrival counts
  histClass : ∀ i occ, s.history[i]? = some occ → OccClass g i occ
  barCount : ∀ r p : Fin 2,
    barArrivalsIn s.history s.history.length r (cons r p) = consBarArrivals g.cSt r p
  barOtherZero : ∀ r : Fin 2, ∀ a, a ≠ cons r 0 → a ≠ cons r 1 →
    barArrivalsIn s.history s.history.length r a = 0
  -- History index bounds & exact occurrences
  atProdStore : ∀ r k : Fin 2, 1 ≤ g.pSt r k →
    g.iProdStore r k < s.history.length ∧
    s.history[g.iProdStore r k]? =
      some (.segment (prod r k) ∅ {gemmCell r.val k.val 0, gemmCell r.val k.val 1})
  atProdCnt : ∀ r k : Fin 2, 2 ≤ g.pSt r k →
    g.iProdCnt r k < s.history.length ∧
    s.history[g.iProdCnt r k]? =
      some (.issued (prod r k) (prodCounterEmit true r k))
  atProdPub : ∀ r k : Fin 2, 6 ≤ g.pSt r k →
    g.iProdPub r < s.history.length ∧
    s.history[g.iProdPub r]? =
      some (.issued (prod r k) (prodPublishEmit r k))
  atProdReset : ∀ r k : Fin 2, g.pSt r k = 7 →
    g.iProdReset r < s.history.length ∧
    s.history[g.iProdReset r]? = some (.segment (prod r k) ∅ {cntCell r.val})
  atConsGemmWait : ∀ r p : Fin 2, 2 ≤ g.cSt r p →
    g.iConsGemmWait r p < s.history.length ∧
    s.history[g.iConsGemmWait r p]? =
      some (.issued (cons r p) (consGemmWaitEmit r p))
  atConsLocalRed : ∀ r p : Fin 2, 3 ≤ g.cSt r p →
    g.iConsLocalRed r p < s.history.length ∧
    s.history[g.iConsLocalRed r p]? =
      some (.segment (cons r p) {gemmCell r.val 0 p.val, gemmCell r.val 1 p.val} {reduceCell r.val p.val})
  atConsPreArr : ∀ r p : Fin 2, 4 ≤ g.cSt r p →
    g.iConsPreArr r p < s.history.length ∧
    s.history[g.iConsPreArr r p]? =
      some (.issued (cons r p) (consBarArriveEmit r p)) ∧
    barArrivalsIn s.history (g.iConsPreArr r p + 1) r (cons r p) = 1
  atConsPreWait : ∀ r p : Fin 2, 6 ≤ g.cSt r p →
    g.iConsPreWait r p < s.history.length ∧
    s.history[g.iConsPreWait r p]? =
      some (.issued (cons r p) (consBarWaitEmit r p 2))
  atConsPub : ∀ r : Fin 2, 8 ≤ g.cSt r 0 →
    g.iConsPub r < s.history.length ∧
    s.history[g.iConsPub r]? =
      some (.issued (cons r 0) (consPublishEmit r))
  atConsPoll0 : ∀ r : Fin 2, 10 ≤ g.cSt r 0 →
    g.iConsPoll0 r < s.history.length ∧
    s.history[g.iConsPoll0 r]? =
      some (.issued (cons r 0) (consPollEmit r 0))
  atConsPoll1 : ∀ r : Fin 2, 12 ≤ g.cSt r 0 →
    g.iConsPoll1 r < s.history.length ∧
    s.history[g.iConsPoll1 r]? =
      some (.issued (cons r 0) (consPollEmit r 1))
  atConsPostArr : ∀ r p : Fin 2, 14 ≤ g.cSt r p →
    g.iConsPostArr r p < s.history.length ∧
    s.history[g.iConsPostArr r p]? =
      some (.issued (cons r p) (consBarArriveEmit r p)) ∧
    barArrivalsIn s.history (g.iConsPostArr r p + 1) r (cons r p) = 2
  atConsPostWait : ∀ r p : Fin 2, 16 ≤ g.cSt r p →
    g.iConsPostWait r p < s.history.length ∧
    s.history[g.iConsPostWait r p]? =
      some (.issued (cons r p) (consBarWaitEmit r p 4))
  atConsAR : ∀ r p : Fin 2, 17 ≤ g.cSt r p →
    g.iConsAR r p < s.history.length ∧
    s.history[g.iConsAR r p]? =
      some (.segment (cons r p) {reduceCell 0 p.val, reduceCell 1 p.val} {outCell r.val p.val})
  -- Cumulative happens-before edges (preserved automatically on history append!)
  hbStoreToCnt : ∀ r k : Fin 2, 2 ≤ g.pSt r k → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iProdStore r k) (g.iProdCnt r k)
  hbCntToLastCnt : ∀ r k₁ k₂ : Fin 2, 2 ≤ g.pSt r k₁ → 4 ≤ g.pSt r k₂ → k₁ ≠ k₂ → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iProdCnt r k₁) (g.iProdCnt r k₂)
  hbLastCntToPub : ∀ r k : Fin 2, 6 ≤ g.pSt r k → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iProdCnt r k) (g.iProdPub r)
  hbPubToReset : ∀ r k : Fin 2, g.pSt r k = 7 → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iProdPub r) (g.iProdReset r)
  hbPubToGemmWait : ∀ r p : Fin 2, 2 ≤ g.cSt r p → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iProdPub r) (g.iConsGemmWait r p)
  hbGemmWaitToLocalRed : ∀ r p : Fin 2, 3 ≤ g.cSt r p → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsGemmWait r p) (g.iConsLocalRed r p)
  hbLocalRedToPreArr : ∀ r p : Fin 2, 4 ≤ g.cSt r p → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsLocalRed r p) (g.iConsPreArr r p)
  hbPreArrToPreWait : ∀ r p₁ p₂ : Fin 2, 6 ≤ g.cSt r p₂ → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsPreArr r p₁) (g.iConsPreWait r p₂)
  hbPreWaitToPub : ∀ r : Fin 2, 8 ≤ g.cSt r 0 → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsPreWait r 0) (g.iConsPub r)
  hbPubToPoll0 : ∀ r : Fin 2, 10 ≤ g.cSt r 0 → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsPub 0) (g.iConsPoll0 r)
  hbPubToPoll1 : ∀ r : Fin 2, 12 ≤ g.cSt r 0 → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsPub 1) (g.iConsPoll1 r)
  hbPoll0ToPostArr0 : ∀ r : Fin 2, 14 ≤ g.cSt r 0 → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsPoll0 r) (g.iConsPostArr r 0)
  hbPoll1ToPostArr0 : ∀ r : Fin 2, 14 ≤ g.cSt r 0 → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsPoll1 r) (g.iConsPostArr r 0)
  hbPostArrToPostWait : ∀ r p₁ p₂ : Fin 2, 16 ≤ g.cSt r p₂ → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsPostArr r p₁) (g.iConsPostWait r p₂)
  hbPostWaitToAR : ∀ r p : Fin 2, 17 ≤ g.cSt r p → ∀ q : Addr,
    HB (repLaunch inp reach w) s.history q (g.iConsPostWait r p) (g.iConsAR r p)

/-- Existential wrapper hiding the ghost witness. -/
def D5Inv (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) (s : Config PC) : Prop :=
  ∃ g : Ghost, D5InvAt inp reach w init g s

/-! ### Initial state satisfies `D5Inv` -/

theorem d5InvAt_init (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init) :
    D5InvAt inp reach w init initGhost ((repLaunch inp reach w).initial init) where
  pendingNil := rfl
  otherNone a hp hc := by
    simp only [Launch.initial, Option.map_eq_none_iff]
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      match r, pid with
      | 0, [0] => exact False.elim (hp 0 0 rfl)
      | 0, [1] => exact False.elim (hp 0 1 rfl)
      | 1, [0] => exact False.elim (hp 1 0 rfl)
      | 1, [1] => exact False.elim (hp 1 1 rfl)
      | 0, [2] => exact False.elim (hc 0 0 rfl)
      | 0, [3] => exact False.elim (hc 0 1 rfl)
      | 1, [2] => exact False.elim (hc 1 0 rfl)
      | 1, [3] => exact False.elim (hc 1 1 rfl)
      | 0, [] | 0, _ :: _ :: _ | 0, (_ + 4) :: _
      | 1, [] | 1, _ :: _ :: _ | 1, (_ + 4) :: _
      | _ + 2, _ => simp [repLaunch, d5Launch]
    | rank _ | group _ _ | thread _ _ _ => rfl
  prodAt r k := by fin_cases r <;> fin_cases k <;> rfl
  consAt r p := by fin_cases r <;> fin_cases p <;> rfl
  prodUniqueLast r := by simp [initGhost]
  prodLastNeedsBoth r k h := by simp [initGhost] at h
  prodTwoHasLast r h _ := by simp [initGhost] at h
  consNeedsGemmPub r p h := by simp [initGhost] at h
  consPreWaitNeedsBoth r p h := by simp [initGhost] at h
  consPoll0NeedsPub r h := by simp [initGhost] at h
  consPoll1NeedsPub r h := by simp [initGhost] at h
  consPostWaitNeedsBoth r p h := by simp [initGhost] at h
  cntVal r := by simp [Launch.initial, initGhost, rankCounterReset, rankProdArrivals, (hinit r).1]
  gemmDoneVal r := by simp [Launch.initial, initGhost, rankGemmPublished, (hinit r).2.1]
  topkDoneVal r := by simp [Launch.initial, initGhost, (hinit r).2.2]
  gemmVal _ _ _ h := by simp [initGhost] at h
  reduceVal _ _ h := by simp [initGhost] at h
  outVal _ _ h := by simp [initGhost] at h
  frame _ _ := rfl
  histClass i occ h := by simp [Launch.initial] at h
  barCount r p := by simp [Launch.initial, initGhost, barArrivalsIn, consBarArrivals]
  barOtherZero r a _ _ := by simp [Launch.initial, barArrivalsIn]
  atProdStore _ _ h := by simp [initGhost] at h
  atProdCnt _ _ h := by simp [initGhost] at h
  atProdPub _ _ h := by simp [initGhost] at h
  atProdReset _ _ h := by simp [initGhost] at h
  atConsGemmWait _ _ h := by simp [initGhost] at h
  atConsLocalRed _ _ h := by simp [initGhost] at h
  atConsPreArr _ _ h := by simp [initGhost] at h
  atConsPreWait _ _ h := by simp [initGhost] at h
  atConsPub _ h := by simp [initGhost] at h
  atConsPoll0 _ h := by simp [initGhost] at h
  atConsPoll1 _ h := by simp [initGhost] at h
  atConsPostArr _ _ h := by simp [initGhost] at h
  atConsPostWait _ _ h := by simp [initGhost] at h
  atConsAR _ _ h := by simp [initGhost] at h
  hbStoreToCnt _ _ h := by simp [initGhost] at h
  hbCntToLastCnt _ _ _ h := by simp [initGhost] at h
  hbLastCntToPub _ _ h := by simp [initGhost] at h
  hbPubToReset _ _ h := by simp [initGhost] at h
  hbPubToGemmWait _ _ h := by simp [initGhost] at h
  hbGemmWaitToLocalRed _ _ h := by simp [initGhost] at h
  hbLocalRedToPreArr _ _ h := by simp [initGhost] at h
  hbPreArrToPreWait _ _ _ h := by simp [initGhost] at h
  hbPreWaitToPub _ h := by simp [initGhost] at h
  hbPubToPoll0 _ h := by simp [initGhost] at h
  hbPubToPoll1 _ h := by simp [initGhost] at h
  hbPoll0ToPostArr0 _ h := by simp [initGhost] at h
  hbPoll1ToPostArr0 _ h := by simp [initGhost] at h
  hbPostArrToPostWait _ _ _ h := by simp [initGhost] at h
  hbPostWaitToAR _ _ h := by simp [initGhost] at h

theorem d5Inv_init (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init) :
    D5Inv inp reach w init ((repLaunch inp reach w).initial init) :=
  ⟨initGhost, d5InvAt_init inp reach w hinit⟩

end VeriTile.Bench.MoeReduceAR.Repaired
