import bench.dist.moe.moe_reduce_ar.Proofs.HostConfigLaunch

/-! # Reachable-State Invariant for D5 Host-Config & Multi-Token Launch (`#1517` Part 2)

Defines `ProdStage`, `ConsStage` progress ranks, `Ghost`, `OccClass`, and `HostInv`, and proves
`hostInv_init`, `hostInv_step`, and `hostInv_run` for `repHostConfigLaunch g inp w` from
`ClearedFlags g init`.
-/

namespace VeriTile.Bench.MoeReduceAR.HostConfigMultiToken

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators

/-! ### Section 1: Producer stages, consumer progress ranks, and `Ghost` -/

/-- Control-flow stage of producer CTA `prod g r ch k`. -/
inductive ProdStage where
  | storeReady
  | cntWait
  | pubReady
  | pubWait
  | resetReady
  | doneWait
  | doneNonLast
  | doneLast
  deriving DecidableEq

def ProdStage.passedStore : ProdStage → Bool
  | .storeReady => false
  | _ => true

def ProdStage.passedCnt : ProdStage → Bool
  | .storeReady | .cntWait => false
  | _ => true

def ProdStage.isLast : ProdStage → Bool
  | .pubReady | .pubWait | .resetReady | .doneLast => true
  | _ => false

def ProdStage.passedPub : ProdStage → Bool
  | .resetReady | .doneLast => true
  | _ => false

def ProdStage.rem : ProdStage → Nat
  | .storeReady => 6
  | .cntWait => 5
  | .pubReady => 4
  | .pubWait => 3
  | .resetReady => 2
  | .doneWait => 1
  | .doneNonLast => 0
  | .doneLast => 0

/-- Relation tying producer `s.pc (prod g r ch k)` to `ProdStage`. -/
def ProdAt (g : HostGeo) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    Option (Cursor (PC g)) → ProdStage → Prop
  | some (.ready (.prodStore ch')), .storeReady => ch' = ch
  | some (.waiting h [] cont), .cntWait =>
      h = prodCounterEmit true g r ch k ∧
      cont = fun vs =>
        match vs.head? with
        | some (some c) => if c.readAs .nat = some (g.K - 1) then .prodPublish ch else .prodDone
        | _ => .prodDone
  | some (.ready (.prodPublish ch')), .pubReady => ch' = ch
  | some (.waiting h [] cont), .pubWait =>
      h = prodPublishEmit g r ch k ∧ cont = fun _ => .prodReset ch
  | some (.ready (.prodReset ch')), .resetReady => ch' = ch
  | some (.ready .prodDone), .doneWait => True
  | none, .doneNonLast => True
  | none, .doneLast => True
  | _, _ => False

/-- Per-chunk rank stride for `ConsStage.rank`. -/
def chunkStride (g : HostGeo) : Nat := 2 * g.R + 15

/-- Strictly monotone numeric progress rank for `ConsStage g`. -/
def ConsStage.rank {g : HostGeo} : ConsStage g → Nat
  | .initReady => 0
  | .gemmWait ch => ch.val * chunkStride g + 1
  | .localRed ch => ch.val * chunkStride g + 2
  | .preArr ch => ch.val * chunkStride g + 3
  | .preWaitReady ch => ch.val * chunkStride g + 4
  | .preWait ch => ch.val * chunkStride g + 5
  | .pubReady ch => ch.val * chunkStride g + 6
  | .pub ch => ch.val * chunkStride g + 7
  | .pollReady ch peer => ch.val * chunkStride g + (8 + 2 * peer.val)
  | .poll ch peer => ch.val * chunkStride g + (9 + 2 * peer.val)
  | .postArrReady ch => ch.val * chunkStride g + (8 + 2 * g.R)
  | .postArr ch => ch.val * chunkStride g + (9 + 2 * g.R)
  | .postWaitReady ch => ch.val * chunkStride g + (10 + 2 * g.R)
  | .postWait ch => ch.val * chunkStride g + (11 + 2 * g.R)
  | .arReady ch => ch.val * chunkStride g + (12 + 2 * g.R)
  | .done => g.C * chunkStride g + 1

abbrev ConsStage.passedGemmWait {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) : Prop :=
  ch.val * chunkStride g + 2 ≤ st.rank

abbrev ConsStage.passedLocalRed {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) : Prop :=
  ch.val * chunkStride g + 3 ≤ st.rank

abbrev ConsStage.passedPreArr {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) : Prop :=
  ch.val * chunkStride g + 4 ≤ st.rank

abbrev ConsStage.passedPreWait {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) : Prop :=
  ch.val * chunkStride g + 6 ≤ st.rank

abbrev ConsStage.passedPub {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) : Prop :=
  ch.val * chunkStride g + 8 ≤ st.rank

abbrev ConsStage.passedPoll {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) (peer : Fin g.R) : Prop :=
  ch.val * chunkStride g + (10 + 2 * peer.val) ≤ st.rank

abbrev ConsStage.passedPostArr {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) : Prop :=
  ch.val * chunkStride g + (10 + 2 * g.R) ≤ st.rank

abbrev ConsStage.passedPostWait {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) : Prop :=
  ch.val * chunkStride g + (12 + 2 * g.R) ≤ st.rank

abbrev ConsStage.passedAR {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) : Prop :=
  ch.val * chunkStride g + (13 + 2 * g.R) ≤ st.rank

theorem ConsStage.rank_le_done {g : HostGeo} (st : ConsStage g) :
    st.rank ≤ (ConsStage.done (g := g)).rank := by
  cases st with
  | initReady | done => simp [ConsStage.rank]
  | gemmWait ch | localRed ch | preArr ch | preWaitReady ch | preWait ch
  | pubReady ch | pub ch | postArrReady ch | postArr ch | postWaitReady ch
  | postWait ch | arReady ch =>
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hm := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hm
    simp only [ConsStage.rank, chunkStride] at hm ⊢; omega
  | pollReady ch peer | poll ch peer =>
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hp : peer.val + 1 ≤ g.R := peer.isLt
    have hm := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hm
    simp only [ConsStage.rank, chunkStride] at hm ⊢; omega

theorem ConsStage.barArrivals_ge_pre_iff {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) :
    2 * ch.val + 1 ≤ st.barArrivals ↔ st.passedPreArr ch := by
  cases st with
  | initReady => simp [ConsStage.barArrivals, ConsStage.passedPreArr, ConsStage.rank]
  | done =>
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hm := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hm
    simp only [ConsStage.barArrivals, ConsStage.passedPreArr, ConsStage.rank, chunkStride] at hm ⊢
    constructor <;> intro _ <;> omega
  | gemmWait ch' | localRed ch' | preArr ch' =>
    simp only [ConsStage.barArrivals, ConsStage.passedPreArr, ConsStage.rank, chunkStride]
    constructor <;> intro h
    · have hlt : ch.val + 1 ≤ ch'.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hlt
      rw [Nat.add_mul, Nat.one_mul] at hm; omega
    · by_contra hnot
      have hle : ch'.val ≤ ch.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hle; omega
  | preWaitReady ch' | preWait ch' | pubReady ch' | pub ch' | postArrReady ch' | postArr ch' =>
    simp only [ConsStage.barArrivals, ConsStage.passedPreArr, ConsStage.rank, chunkStride]
    constructor <;> intro h
    · have hle : ch.val ≤ ch'.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hle; omega
    · by_contra hnot
      have hlt : ch'.val + 1 ≤ ch.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hlt
      rw [Nat.add_mul, Nat.one_mul] at hm; omega
  | pollReady ch' peer' | poll ch' peer' =>
    have hp := peer'.isLt
    simp only [ConsStage.barArrivals, ConsStage.passedPreArr, ConsStage.rank, chunkStride]
    constructor <;> intro h
    · have hle : ch.val ≤ ch'.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hle; omega
    · by_contra hnot
      have hlt : ch'.val + 1 ≤ ch.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hlt
      rw [Nat.add_mul, Nat.one_mul] at hm; omega
  | postWaitReady ch' | postWait ch' | arReady ch' =>
    simp only [ConsStage.barArrivals, ConsStage.passedPreArr, ConsStage.rank, chunkStride]
    constructor <;> intro h
    · have hle : ch.val ≤ ch'.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hle; omega
    · by_contra hnot
      have hlt : ch'.val + 1 ≤ ch.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hlt
      rw [Nat.add_mul, Nat.one_mul] at hm; omega

theorem ConsStage.barArrivals_ge_post_iff {g : HostGeo} (st : ConsStage g) (ch : Fin g.C) :
    2 * ch.val + 2 ≤ st.barArrivals ↔ st.passedPostArr ch := by
  cases st with
  | initReady => simp [ConsStage.barArrivals, ConsStage.passedPostArr, ConsStage.rank]
  | done =>
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hm := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hm
    simp only [ConsStage.barArrivals, ConsStage.passedPostArr, ConsStage.rank, chunkStride] at hm ⊢
    constructor <;> intro _ <;> omega
  | gemmWait ch' | localRed ch' | preArr ch' | preWaitReady ch' | preWait ch'
  | pubReady ch' | pub ch' | postArrReady ch' | postArr ch' =>
    simp only [ConsStage.barArrivals, ConsStage.passedPostArr, ConsStage.rank, chunkStride]
    constructor <;> intro h
    · have hlt : ch.val + 1 ≤ ch'.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hlt
      rw [Nat.add_mul, Nat.one_mul] at hm; omega
    · by_contra hnot
      have hle : ch'.val ≤ ch.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hle; omega
  | pollReady ch' peer' | poll ch' peer' =>
    have hp := peer'.isLt
    simp only [ConsStage.barArrivals, ConsStage.passedPostArr, ConsStage.rank, chunkStride]
    constructor <;> intro h
    · have hlt : ch.val + 1 ≤ ch'.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hlt
      rw [Nat.add_mul, Nat.one_mul] at hm; omega
    · by_contra hnot
      have hle : ch'.val ≤ ch.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hle; omega
  | postWaitReady ch' | postWait ch' | arReady ch' =>
    simp only [ConsStage.barArrivals, ConsStage.passedPostArr, ConsStage.rank, chunkStride]
    constructor <;> intro h
    · have hle : ch.val ≤ ch'.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hle; omega
    · by_contra hnot
      have hlt : ch'.val + 1 ≤ ch.val := by omega
      have hm := Nat.mul_le_mul_right (2 * g.R + 15) hlt
      rw [Nat.add_mul, Nat.one_mul] at hm; omega

theorem ConsStage.barArrivals_gt_pre_imp_passedPreWait {g : HostGeo} {st : ConsStage g}
    {ch : Fin g.C} (h : 2 * ch.val + 2 ≤ st.barArrivals) : st.passedPreWait ch := by
  have hp := (st.barArrivals_ge_post_iff ch).mp h
  unfold ConsStage.passedPostArr ConsStage.passedPreWait at *
  omega

theorem ConsStage.barArrivals_gt_post_imp_passedPostWait {g : HostGeo} {st : ConsStage g}
    {ch : Fin g.C} (h : 2 * ch.val + 3 ≤ st.barArrivals) : st.passedPostWait ch := by
  cases st with
  | initReady => simp [ConsStage.barArrivals] at h
  | done =>
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hm := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hm
    simp only [ConsStage.passedPostWait, ConsStage.rank, chunkStride] at hm ⊢; omega
  | gemmWait ch' | localRed ch' | preArr ch' | preWaitReady ch' | preWait ch'
  | pubReady ch' | pub ch' | postArrReady ch' | postArr ch' | postWaitReady ch'
  | postWait ch' | arReady ch' =>
    simp only [ConsStage.barArrivals] at h
    have hlt : ch.val + 1 ≤ ch'.val := by omega
    have hm := Nat.mul_le_mul_right (chunkStride g) hlt
    rw [Nat.add_mul, Nat.one_mul] at hm
    simp only [ConsStage.passedPostWait, ConsStage.rank, chunkStride] at hm ⊢; omega
  | pollReady ch' peer' | poll ch' peer' =>
    simp only [ConsStage.barArrivals] at h
    have hlt : ch.val + 1 ≤ ch'.val := by omega
    have hm := Nat.mul_le_mul_right (chunkStride g) hlt
    rw [Nat.add_mul, Nat.one_mul] at hm
    simp only [ConsStage.passedPostWait, ConsStage.rank, chunkStride] at hm ⊢; omega

/-- Count of barrier arrivals of `who` on `gridBar r` in the first `k` entries of `h`. -/
def barArrivalsIn (g : HostGeo) (h : History) (k : Nat) (r : Fin g.R) (who : Agent) : Nat :=
  ((h.take k).filterMap Occurrence.event?).countP fun x =>
    decide (x.1 = who ∧ x.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)

theorem barArrivalsIn_mono {g : HostGeo} {h : History} {k₁ k₂ : Nat} (hle : k₁ ≤ k₂)
    (r : Fin g.R) (who : Agent) :
    barArrivalsIn g h k₁ r who ≤ barArrivalsIn g h k₂ r who := by
  unfold barArrivalsIn
  have hsplit : h.take k₂ = h.take k₁ ++ (h.drop k₁).take (k₂ - k₁) := by
    rw [← List.take_append_drop k₁ (h.take k₂), List.take_take, Nat.min_eq_left hle, List.drop_take]
  rw [hsplit, List.filterMap_append, List.countP_append]
  exact Nat.le_add_right _ _

theorem barArrivalsIn_append_prefix {g : HostGeo} {h : History} {o : Occurrence} {k : Nat}
    (hle : k ≤ h.length) (r : Fin g.R) (who : Agent) :
    barArrivalsIn g (h ++ [o]) k r who = barArrivalsIn g h k r who := by
  unfold barArrivalsIn
  rw [List.take_append_of_le_length hle]

theorem barArrivalsIn_append_full (g : HostGeo) (h : History) (o : Occurrence)
    (r : Fin g.R) (who : Agent) :
    barArrivalsIn g (h ++ [o]) (h.length + 1) r who =
      barArrivalsIn g h h.length r who +
        match o.event? with
        | some ae =>
            if decide (ae.1 = who ∧ ae.2.bump? = some ⟨gridBar r, .add, 1, .atomic .gpu .release⟩)
            then 1 else 0
        | none => 0 := by
  unfold barArrivalsIn
  have h1 : (h ++ [o]).take (h.length + 1) = h ++ [o] := List.take_of_length_le (by simp)
  have h2 : h.take h.length = h := List.take_length
  rw [h1, h2, List.filterMap_append, List.countP_append]
  cases ho : o.event? with
  | none => simp [ho]
  | some ae => simp [ho]

/-- Ghost state tracking exact stages and history indices of all actors in `repHostConfigLaunch g`. -/
structure Ghost (g : HostGeo) where
  pSt : Fin g.R → Fin g.C → Fin g.K → ProdStage
  cSt : Fin g.R → Fin g.P → ConsStage g
  iProdStore : Fin g.R → Fin g.C → Fin g.K → Nat
  iProdCnt : Fin g.R → Fin g.C → Fin g.K → Nat
  iProdPub : Fin g.R → Fin g.C → Nat
  iProdReset : Fin g.R → Fin g.C → Nat
  iConsGemmWait : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsLocalRed : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsPreArr : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsPreWait : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsPub : Fin g.R → Fin g.C → Nat
  iConsPoll : Fin g.R → Fin g.C → Fin g.R → Nat
  iConsPostArr : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsPostWait : Fin g.R → Fin g.P → Fin g.C → Nat
  iConsAR : Fin g.R → Fin g.P → Fin g.C → Nat

/-- Initial ghost state before any step runs. -/
def initGhost (g : HostGeo) : Ghost g where
  pSt _ _ _ := .storeReady
  cSt _ _ := .initReady
  iProdStore _ _ _ := 0
  iProdCnt _ _ _ := 0
  iProdPub _ _ := 0
  iProdReset _ _ := 0
  iConsGemmWait _ _ _ := 0
  iConsLocalRed _ _ _ := 0
  iConsPreArr _ _ _ := 0
  iConsPreWait _ _ _ := 0
  iConsPub _ _ := 0
  iConsPoll _ _ _ := 0
  iConsPostArr _ _ _ := 0
  iConsPostWait _ _ _ := 0
  iConsAR _ _ _ := 0

/-- 14-constructor classification of every occurrence in a reachable `repHostConfigLaunch` history. -/
inductive OccClass (g : HostGeo) (gh : Ghost g) : Nat → Occurrence → Prop where
  | emptySeg (i : Nat) (a : Agent) :
      OccClass g gh i (.segment a ∅ ∅)
  | prodStore (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
      (gh.pSt r ch k).passedStore = true →
      OccClass g gh (gh.iProdStore r ch k)
        (.segment (prod g r ch k) ∅
          { q | ∃ (t : Fin g.ntokens) (lc : Fin g.BN), q = gemmCell g r.val t.val k.val ch.val lc.val })
  | prodCnt (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
      (gh.pSt r ch k).passedCnt = true →
      OccClass g gh (gh.iProdCnt r ch k)
        (.issued (prod g r ch k) (prodCounterEmit true g r ch k))
  | prodPub (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
      (gh.pSt r ch k).passedPub = true →
      OccClass g gh (gh.iProdPub r ch)
        (.issued (prod g r ch k) (prodPublishEmit g r ch k))
  | prodReset (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
      gh.pSt r ch k = .doneLast →
      OccClass g gh (gh.iProdReset r ch)
        (.segment (prod g r ch k) ∅ {cntCell r.val ch.val})
  | consGemmWait (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedGemmWait ch →
      OccClass g gh (gh.iConsGemmWait r p ch)
        (.issued (cons g r p) (consGemmWaitEmit g r p ch))
  | consLocalRed (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedLocalRed ch →
      OccClass g gh (gh.iConsLocalRed r p ch)
        (.segment (cons g r p)
          (consLocalReduceReads g repCfg r p ch)
          (consLocalReduceWrites g repCfg r p ch))
  | consPreArr (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedPreArr ch →
      OccClass g gh (gh.iConsPreArr r p ch)
        (.issued (cons g r p) (consBarArriveEmit g r p))
  | consPreWait (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedPreWait ch →
      OccClass g gh (gh.iConsPreWait r p ch)
        (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 1) * g.P)))
  | consPub (r : Fin g.R) (ch : Fin g.C) :
      (gh.cSt r (pZero g)).passedPub ch →
      OccClass g gh (gh.iConsPub r ch)
        (.issued (cons g r (pZero g)) (consPublishEmit g r ch))
  | consPoll (r : Fin g.R) (ch : Fin g.C) (peer : Fin g.R) :
      (gh.cSt r (pZero g)).passedPoll ch peer →
      OccClass g gh (gh.iConsPoll r ch peer)
        (.issued (cons g r (pZero g)) (consPollEmit g r ch peer))
  | consPostArr (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedPostArr ch →
      OccClass g gh (gh.iConsPostArr r p ch)
        (.issued (cons g r p) (consBarArriveEmit g r p))
  | consPostWait (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedPostWait ch →
      OccClass g gh (gh.iConsPostWait r p ch)
        (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 2) * g.P)))
  | consAR (r : Fin g.R) (p : Fin g.P) (ch : Fin g.C) :
      (gh.cSt r p).passedAR ch →
      OccClass g gh (gh.iConsAR r p ch)
        (.segment (cons g r p)
          (consAllReduceReads g repCfg p ch)
          (consAllReduceWrites g repCfg r p ch))

/-- Reachable-state invariant for `repHostConfigLaunch g inp w` from `ClearedFlags g init`. -/
structure HostInv (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    (init : DistState) (gh : Ghost g) (s : Config (PC g)) : Prop where
  pendingNil : s.pending = []
  otherNone : ∀ a, decodeAgent g a = none → s.pc a = none
  prodAt : ∀ r ch k, ProdAt g r ch k (s.pc (prod g r ch k)) (gh.pSt r ch k)
  consAt : ∀ r p, ConsAt g r p (s.pc (cons g r p)) (gh.cSt r p)
  histClass : ∀ i occ, s.history[i]? = some occ → OccClass g gh i occ
  -- Producer counter invariants
  prodUniqueLast : ∀ r ch k₁ k₂, (gh.pSt r ch k₁).isLast = true →
    (gh.pSt r ch k₂).isLast = true → k₁ = k₂
  prodLastAllArrived : ∀ r ch k, (gh.pSt r ch k).isLast = true →
    ∀ k', (gh.pSt r ch k').passedCnt = true
  prodAllArrivedHasLast : ∀ r ch, (∀ k, (gh.pSt r ch k).passedCnt = true) →
    ∃ k, (gh.pSt r ch k).isLast = true
  -- History-index occurrences & bounds
  atProdStore : ∀ r ch k, (gh.pSt r ch k).passedStore = true →
    gh.iProdStore r ch k < s.history.length ∧
    s.history[gh.iProdStore r ch k]? = some (.segment (prod g r ch k) ∅
      { q | ∃ (t : Fin g.ntokens) (lc : Fin g.BN), q = gemmCell g r.val t.val k.val ch.val lc.val })
  atProdCnt : ∀ r ch k, (gh.pSt r ch k).passedCnt = true →
    gh.iProdCnt r ch k < s.history.length ∧
    s.history[gh.iProdCnt r ch k]? = some (.issued (prod g r ch k) (prodCounterEmit true g r ch k))
  atProdPub : ∀ r ch k, (gh.pSt r ch k).passedPub = true →
    gh.iProdPub r ch < s.history.length ∧
    s.history[gh.iProdPub r ch]? = some (.issued (prod g r ch k) (prodPublishEmit g r ch k))
  atProdReset : ∀ r ch k, gh.pSt r ch k = .doneLast →
    gh.iProdReset r ch < s.history.length ∧
    s.history[gh.iProdReset r ch]? = some (.segment (prod g r ch k) ∅ {cntCell r.val ch.val})
  atConsGemmWait : ∀ r p ch, (gh.cSt r p).passedGemmWait ch →
    gh.iConsGemmWait r p ch < s.history.length ∧
    s.history[gh.iConsGemmWait r p ch]? = some (.issued (cons g r p) (consGemmWaitEmit g r p ch))
  atConsLocalRed : ∀ r p ch, (gh.cSt r p).passedLocalRed ch →
    gh.iConsLocalRed r p ch < s.history.length ∧
    s.history[gh.iConsLocalRed r p ch]? = some (.segment (cons g r p)
      (consLocalReduceReads g repCfg r p ch) (consLocalReduceWrites g repCfg r p ch))
  atConsPreArr : ∀ r p ch, (gh.cSt r p).passedPreArr ch →
    gh.iConsPreArr r p ch < s.history.length ∧
    s.history[gh.iConsPreArr r p ch]? = some (.issued (cons g r p) (consBarArriveEmit g r p)) ∧
    barArrivalsIn g s.history (gh.iConsPreArr r p ch + 1) r (cons g r p) = 2 * ch.val + 1
  atConsPreWait : ∀ r p ch, (gh.cSt r p).passedPreWait ch →
    gh.iConsPreWait r p ch < s.history.length ∧
    s.history[gh.iConsPreWait r p ch]? = some (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 1) * g.P)))
  atConsPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch →
    gh.iConsPub r ch < s.history.length ∧
    s.history[gh.iConsPub r ch]? = some (.issued (cons g r (pZero g)) (consPublishEmit g r ch))
  atConsPoll : ∀ r ch peer, (gh.cSt r (pZero g)).passedPoll ch peer →
    gh.iConsPoll r ch peer < s.history.length ∧
    s.history[gh.iConsPoll r ch peer]? = some (.issued (cons g r (pZero g)) (consPollEmit g r ch peer))
  atConsPostArr : ∀ r p ch, (gh.cSt r p).passedPostArr ch →
    gh.iConsPostArr r p ch < s.history.length ∧
    s.history[gh.iConsPostArr r p ch]? = some (.issued (cons g r p) (consBarArriveEmit g r p)) ∧
    barArrivalsIn g s.history (gh.iConsPostArr r p ch + 1) r (cons g r p) = 2 * ch.val + 2
  atConsPostWait : ∀ r p ch, (gh.cSt r p).passedPostWait ch →
    gh.iConsPostWait r p ch < s.history.length ∧
    s.history[gh.iConsPostWait r p ch]? = some (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 2) * g.P)))
  atConsAR : ∀ r p ch, (gh.cSt r p).passedAR ch →
    gh.iConsAR r p ch < s.history.length ∧
    s.history[gh.iConsAR r p ch]? = some (.segment (cons g r p)
      (consAllReduceReads g repCfg p ch) (consAllReduceWrites g repCfg r p ch))
  -- Strict ordering invariants for HB
  ltStoreToCnt : ∀ r ch k, (gh.pSt r ch k).passedCnt = true →
    gh.iProdStore r ch k < gh.iProdCnt r ch k
  ltCntToLastCnt : ∀ r ch k₁ k₂, (gh.pSt r ch k₁).passedCnt = true →
    (gh.pSt r ch k₂).isLast = true → k₁ ≠ k₂ → gh.iProdCnt r ch k₁ < gh.iProdCnt r ch k₂
  ltLastCntToPub : ∀ r ch k, (gh.pSt r ch k).passedPub = true →
    gh.iProdCnt r ch k < gh.iProdPub r ch
  ltPubToReset : ∀ r ch k, gh.pSt r ch k = .doneLast →
    gh.iProdPub r ch < gh.iProdReset r ch
  gemmWaitNeedsPub : ∀ r p ch, (gh.cSt r p).passedGemmWait ch →
    (∃ k, (gh.pSt r ch k).passedPub = true) ∧ gh.iProdPub r ch < gh.iConsGemmWait r p ch
  ltGemmWaitToLocalRed : ∀ r p ch, (gh.cSt r p).passedLocalRed ch →
    gh.iConsGemmWait r p ch < gh.iConsLocalRed r p ch
  ltLocalRedToPreArr : ∀ r p ch, (gh.cSt r p).passedPreArr ch →
    gh.iConsLocalRed r p ch < gh.iConsPreArr r p ch
  preWaitNeedsAllPreArr : ∀ r p ch, (gh.cSt r p).passedPreWait ch →
    ∀ p' : Fin g.P, (gh.cSt r p').passedPreArr ch ∧ gh.iConsPreArr r p' ch < gh.iConsPreWait r p ch
  ltPreWaitToPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch →
    gh.iConsPreWait r (pZero g) ch < gh.iConsPub r ch
  pollNeedsPeerPub : ∀ r ch peer, (gh.cSt r (pZero g)).passedPoll ch peer →
    (gh.cSt peer (pZero g)).passedPub ch ∧ gh.iConsPub peer ch < gh.iConsPoll r ch peer
  ltPollToPostArr : ∀ r ch peer, (gh.cSt r (pZero g)).passedPostArr ch →
    gh.iConsPoll r ch peer < gh.iConsPostArr r (pZero g) ch
  postWaitNeedsAllPostArr : ∀ r p ch, (gh.cSt r p).passedPostWait ch →
    ∀ p' : Fin g.P, (gh.cSt r p').passedPostArr ch ∧ gh.iConsPostArr r p' ch < gh.iConsPostWait r p ch
  ltPostWaitToAR : ∀ r p ch, (gh.cSt r p).passedAR ch →
    gh.iConsPostWait r p ch < gh.iConsAR r p ch
  -- Barrier & memory invariants
  barCount : ∀ r : Fin g.R,
    Counter.value (repHostConfigLaunch g inp w).initialCount s.trace (gridBar r) =
      ∑ p : Fin g.P, (gh.cSt r p).barArrivals
  barArrivalsEq : ∀ (r : Fin g.R) (p : Fin g.P),
    barArrivalsIn g s.history s.history.length r (cons g r p) = (gh.cSt r p).barArrivals
  cntVal : ∀ (r : Fin g.R) (ch : Fin g.C),
    s.mem.cell (cntCell r.val ch.val) =
      if ∃ k, gh.pSt r ch k = .doneLast then .of .nat 0
      else .of .nat (Finset.univ.filter fun k : Fin g.K => (gh.pSt r ch k).passedCnt = true).card
  gemmDoneVal : ∀ (r : Fin g.R) (ch : Fin g.C),
    s.mem.cell (gemmDoneCell r.val ch.val) =
      if ∃ k, (gh.pSt r ch k).passedPub = true then .of .nat 1 else .of .nat 0
  topkDoneVal : ∀ (r : Fin g.R) (ch : Fin g.C),
    s.mem.cell (topkDoneCell r.val ch.val) =
      if (gh.cSt r (pZero g)).passedPub ch then .of .nat 1 else .of .nat 0
  gemmVal : ∀ (r : Fin g.R) (t : Fin g.ntokens) (k : Fin g.K) (ch : Fin g.C) (lc : Fin g.BN),
    (gh.pSt r ch k).passedStore = true →
    s.mem.cell (gemmCell g r.val t.val k.val ch.val lc.val) = MemCell.real (inp r t k ch lc)
  reduceVal : ∀ (r : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN),
    (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch →
    s.mem.cell (reduceCell g r.val t.val ch.val lc.val) =
      MemCell.real (∑ k : Fin g.K, inp r t k ch lc)
  outVal : ∀ (r : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN),
    (gh.cSt r (ownerCTAOfTok g t)).passedAR ch →
    s.mem.cell (outCell g r.val t.val ch.val lc.val) =
      MemCell.real (∑ peer : Fin g.R, ∑ k : Fin g.K, inp peer t k ch lc)
  frame : ∀ q : Addr, ¬ WrittenByHostConfig g q → s.mem.cell q = init.cell q

/-! ### Section 2: Initial invariant & reusable monotonicity/arithmetic helpers -/

theorem hostInv_init {g : HostGeo} (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    HostInv g inp w init (initGhost g) ((repHostConfigLaunch g inp w).initial init) where
  pendingNil := rfl
  otherNone a ha := by simp [Launch.initial, repHostConfigLaunch, hostConfigLaunch, ha]
  prodAt r ch k := by simp [Launch.initial, repHostConfigLaunch, start_prod, initGhost, ProdAt]
  consAt r p := by simp [Launch.initial, repHostConfigLaunch, start_cons, initGhost, ConsAt]
  histClass i occ h := by simp [Launch.initial] at h
  prodUniqueLast _ _ _ _ h := by simp [initGhost, ProdStage.isLast] at h
  prodLastAllArrived _ _ _ h := by simp [initGhost, ProdStage.isLast] at h
  prodAllArrivedHasLast _ _ h := by
    have := h (kZero g); simp [initGhost, ProdStage.passedCnt] at this
  atProdStore _ _ _ h := by simp [initGhost, ProdStage.passedStore] at h
  atProdCnt _ _ _ h := by simp [initGhost, ProdStage.passedCnt] at h
  atProdPub _ _ _ h := by simp [initGhost, ProdStage.passedPub] at h
  atProdReset _ _ _ h := by simp [initGhost] at h
  atConsGemmWait _ _ _ h := by simp [initGhost, ConsStage.passedGemmWait, ConsStage.rank] at h
  atConsLocalRed _ _ _ h := by simp [initGhost, ConsStage.passedLocalRed, ConsStage.rank] at h
  atConsPreArr _ _ _ h := by simp [initGhost, ConsStage.passedPreArr, ConsStage.rank] at h
  atConsPreWait _ _ _ h := by simp [initGhost, ConsStage.passedPreWait, ConsStage.rank] at h
  atConsPub _ _ h := by simp [initGhost, ConsStage.passedPub, ConsStage.rank] at h
  atConsPoll _ _ _ h := by simp [initGhost, ConsStage.passedPoll, ConsStage.rank] at h
  atConsPostArr _ _ _ h := by simp [initGhost, ConsStage.passedPostArr, ConsStage.rank] at h
  atConsPostWait _ _ _ h := by simp [initGhost, ConsStage.passedPostWait, ConsStage.rank] at h
  atConsAR _ _ _ h := by simp [initGhost, ConsStage.passedAR, ConsStage.rank] at h
  ltStoreToCnt _ _ _ h := by simp [initGhost, ProdStage.passedCnt] at h
  ltCntToLastCnt _ _ _ _ h := by simp [initGhost, ProdStage.passedCnt] at h
  ltLastCntToPub _ _ _ h := by simp [initGhost, ProdStage.passedPub] at h
  ltPubToReset _ _ _ h := by simp [initGhost] at h
  gemmWaitNeedsPub _ _ _ h := by simp [initGhost, ConsStage.passedGemmWait, ConsStage.rank] at h
  ltGemmWaitToLocalRed _ _ _ h := by simp [initGhost, ConsStage.passedLocalRed, ConsStage.rank] at h
  ltLocalRedToPreArr _ _ _ h := by simp [initGhost, ConsStage.passedPreArr, ConsStage.rank] at h
  preWaitNeedsAllPreArr _ _ _ h := by simp [initGhost, ConsStage.passedPreWait, ConsStage.rank] at h
  ltPreWaitToPub _ _ h := by simp [initGhost, ConsStage.passedPub, ConsStage.rank] at h
  pollNeedsPeerPub _ _ _ h := by simp [initGhost, ConsStage.passedPoll, ConsStage.rank] at h
  ltPollToPostArr _ _ _ h := by simp [initGhost, ConsStage.passedPostArr, ConsStage.rank] at h
  postWaitNeedsAllPostArr _ _ _ h := by simp [initGhost, ConsStage.passedPostWait, ConsStage.rank] at h
  ltPostWaitToAR _ _ _ h := by simp [initGhost, ConsStage.passedAR, ConsStage.rank] at h
  barCount r := by simp [Launch.initial, Launch.initialCount, gridBar, Machine.trace, Counter.value, repHostConfigLaunch, hostConfigLaunch, initGhost, ConsStage.barArrivals, Finset.sum_const_zero]
  barArrivalsEq r p := by simp [Launch.initial, barArrivalsIn, initGhost, ConsStage.barArrivals]
  cntVal r ch := by simp [Launch.initial, initGhost, ProdStage.passedCnt, (hclr r ch).1]
  gemmDoneVal r ch := by simp [Launch.initial, initGhost, ProdStage.passedPub, (hclr r ch).2.1]
  topkDoneVal r ch := by simp [Launch.initial, initGhost, ConsStage.passedPub, ConsStage.rank, (hclr r ch).2.2]
  gemmVal _ _ _ _ _ h := by simp [initGhost, ProdStage.passedStore] at h
  reduceVal _ _ _ _ h := by simp [initGhost, ConsStage.passedLocalRed, ConsStage.rank] at h
  outVal _ _ _ _ h := by simp [initGhost, ConsStage.passedAR, ConsStage.rank] at h
  frame _ _ := rfl

/-! #### Arithmetic, Finset, and barrier pigeonhole helpers -/

private theorem counterValue_append_none (init : Counter → Nat) (tr : Trace)
    (x : Agent × Event) (c : Counter) (hb : x.2.bump? = none) :
    Counter.value init (tr ++ [x]) c = Counter.value init tr c := by
  simp [Counter.value, List.foldl_append, hb]

private theorem counterValue_append_bar {g : HostGeo} (init : Counter → Nat) (tr : Trace)
    (r₀ : Fin g.R) (p₀ : Fin g.P) (r : Fin g.R) :
    Counter.value init (tr ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)]) (gridBar r) =
      Counter.value init tr (gridBar r) + if r = r₀ then 1 else 0 := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil,
    consBarArriveEmit, Event.bump?, gridBar]
  by_cases hr : r = r₀
  · subst hr; simp [SignalOp.apply]
  · have hne : Counter.rendezvous r₀.val ≠ Counter.rendezvous r.val := fun h =>
      hr (Fin.ext (Counter.rendezvous.inj h).symm)
    simp [hr, hne]

private theorem sum_update_add_one {n : Nat} (f : Fin n → Nat) (p₀ : Fin n) :
    (∑ p : Fin n, if p = p₀ then f p₀ + 1 else f p) = (∑ p : Fin n, f p) + 1 := by
  have h1 : (∑ p : Fin n, if p = p₀ then f p₀ + 1 else f p) =
      (∑ p : Fin n, (f p + if p = p₀ then 1 else 0)) := by
    refine Finset.sum_congr rfl fun p _ => ?_
    split_ifs with h
    · subst h; rfl
    · omega
  rw [h1, Finset.sum_add_distrib]; simp

private theorem sum_le_of_forall_le {n : Nat} (f : Fin n → Nat) (M : Nat)
    (hle : ∀ p : Fin n, f p ≤ M) : (∑ p : Fin n, f p) ≤ M * n := by
  calc (∑ p : Fin n, f p) ≤ ∑ _p : Fin n, M := Finset.sum_le_sum fun p _ => hle p
    _ = n * M := by simp
    _ = M * n := Nat.mul_comm _ _

private theorem sum_ge_imp_all_eq {n : Nat} (f : Fin n → Nat) (M : Nat)
    (hle : ∀ p : Fin n, f p ≤ M) (hge : M * n ≤ ∑ p : Fin n, f p) :
    ∀ p : Fin n, f p = M := by
  intro p₀
  by_contra hne
  have hlt : f p₀ < M := Nat.lt_of_le_of_ne (hle p₀) hne
  have hsum_lt : (∑ p : Fin n, f p) < ∑ _p : Fin n, M :=
    Finset.sum_lt_sum (fun p _ => hle p) ⟨p₀, Finset.mem_univ p₀, hlt⟩
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at hsum_lt
  rw [Nat.mul_comm] at hsum_lt
  omega

private theorem card_filter_insert_fin {n : Nat} (P : Fin n → Bool) (k₀ : Fin n) (h0 : P k₀ = false) :
    (Finset.univ.filter fun k : Fin n => (if k = k₀ then true else P k) = true).card =
      (Finset.univ.filter fun k : Fin n => P k = true).card + 1 := by
  have hset : (Finset.univ.filter fun k : Fin n => (if k = k₀ then true else P k) = true) =
      insert k₀ (Finset.univ.filter fun k : Fin n => P k = true) := by
    ext k; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    by_cases hk : k = k₀
    · subst hk; simp [h0]
    · simp [hk]
  rw [hset, Finset.card_insert_of_notMem]; simp [h0]

private theorem card_filter_lt_of_false {n : Nat} (P : Fin n → Bool) (k₀ : Fin n) (h0 : P k₀ = false) :
    (Finset.univ.filter fun k : Fin n => P k = true).card < n := by
  have hss : Finset.univ.filter (fun k : Fin n => P k = true) ⊂ Finset.univ := by
    rw [Finset.ssubset_iff_of_subset (Finset.filter_subset _ _)]
    exact ⟨k₀, Finset.mem_univ k₀, by simp [h0]⟩
  simpa using Finset.card_lt_card hss

private theorem all_true_of_card_eq_sub_one {n : Nat} (P : Fin n → Bool) (k₀ : Fin n)
    (h0 : P k₀ = false)
    (hcard : (Finset.univ.filter fun k : Fin n => P k = true).card = n - 1) :
    ∀ k : Fin n, k ≠ k₀ → P k = true := by
  have h1 := card_filter_insert_fin P k₀ h0
  have hpos : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le _) k₀.isLt
  have heq : (Finset.univ.filter fun k : Fin n => (if k = k₀ then true else P k) = true).card =
      (Finset.univ : Finset (Fin n)).card := by
    rw [h1, hcard, Finset.card_univ, Fintype.card_fin]; omega
  have hfull := Finset.eq_of_subset_of_card_le (Finset.filter_subset _ _) (le_of_eq heq.symm)
  intro k hne
  have hmem : k ∈ Finset.univ.filter (fun j : Fin n => (if j = k₀ then true else P j) = true) := by
    rw [hfull]; exact Finset.mem_univ k
  simp [hne] at hmem; exact hmem

private theorem barArrivals_bound_pre {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) (r : Fin g.R) (ch : Fin g.C)
    (hnot : ∃ p₀ : Fin g.P, ¬ (gh.cSt r p₀).passedPreArr ch) :
    ∀ p : Fin g.P, (gh.cSt r p).barArrivals ≤ 2 * ch.val + 1 := by
  intro p
  by_contra hgt
  have hge : 2 * ch.val + 2 ≤ (gh.cSt r p).barArrivals := by omega
  have hpw : (gh.cSt r p).passedPreWait ch := ConsStage.barArrivals_gt_pre_imp_passedPreWait hge
  obtain ⟨p₀, hp₀⟩ := hnot
  exact hp₀ ((hi.preWaitNeedsAllPreArr r p ch hpw p₀).1)

private theorem barArrivals_bound_post {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) (r : Fin g.R) (ch : Fin g.C)
    (hnot : ∃ p₀ : Fin g.P, ¬ (gh.cSt r p₀).passedPostArr ch) :
    ∀ p : Fin g.P, (gh.cSt r p).barArrivals ≤ 2 * ch.val + 2 := by
  intro p
  by_contra hgt
  have hge : 2 * ch.val + 3 ≤ (gh.cSt r p).barArrivals := by omega
  have hpw : (gh.cSt r p).passedPostWait ch := ConsStage.barArrivals_gt_post_imp_passedPostWait hge
  obtain ⟨p₀, hp₀⟩ := hnot
  exact hp₀ ((hi.postWaitNeedsAllPostArr r p ch hpw p₀).1)

private theorem preWait_all_arrived {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) (r : Fin g.R) (ch : Fin g.C)
    (hge : (2 * ch.val + 1) * g.P ≤
      Counter.value (repHostConfigLaunch g inp w).initialCount s.trace (gridBar r)) :
    ∀ p' : Fin g.P, (gh.cSt r p').passedPreArr ch := by
  rw [hi.barCount r] at hge
  by_contra hnot
  have hex : ∃ p₀ : Fin g.P, ¬ (gh.cSt r p₀).passedPreArr ch := Classical.not_forall.mp hnot
  have hle := barArrivals_bound_pre hi r ch hex
  have hall := sum_ge_imp_all_eq (fun p' => (gh.cSt r p').barArrivals) (2 * ch.val + 1) hle hge
  obtain ⟨p₀, hp₀⟩ := hex
  exact hp₀ (((gh.cSt r p₀).barArrivals_ge_pre_iff ch).mp (le_of_eq (hall p₀).symm))

private theorem postWait_all_arrived {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) (r : Fin g.R) (ch : Fin g.C)
    (hge : (2 * ch.val + 2) * g.P ≤
      Counter.value (repHostConfigLaunch g inp w).initialCount s.trace (gridBar r)) :
    ∀ p' : Fin g.P, (gh.cSt r p').passedPostArr ch := by
  rw [hi.barCount r] at hge
  by_contra hnot
  have hex : ∃ p₀ : Fin g.P, ¬ (gh.cSt r p₀).passedPostArr ch := Classical.not_forall.mp hnot
  have hle := barArrivals_bound_post hi r ch hex
  have hall := sum_ge_imp_all_eq (fun p' => (gh.cSt r p').barArrivals) (2 * ch.val + 2) hle hge
  obtain ⟨p₀, hp₀⟩ := hex
  exact hp₀ (((gh.cSt r p₀).barArrivals_ge_post_iff ch).mp (le_of_eq (hall p₀).symm))

/-! #### Generic `OccClass` monotonicity and history-append helper -/

private theorem occClass_mono {g : HostGeo} {gh gh' : Ghost g} {i : Nat} {occ : Occurrence}
    (hc : OccClass g gh i occ)
    (hPS : ∀ r ch k, (gh.pSt r ch k).passedStore = true →
      (gh'.pSt r ch k).passedStore = true ∧ gh'.iProdStore r ch k = gh.iProdStore r ch k)
    (hPC : ∀ r ch k, (gh.pSt r ch k).passedCnt = true →
      (gh'.pSt r ch k).passedCnt = true ∧ gh'.iProdCnt r ch k = gh.iProdCnt r ch k)
    (hPP : ∀ r ch k, (gh.pSt r ch k).passedPub = true →
      (gh'.pSt r ch k).passedPub = true ∧ gh'.iProdPub r ch = gh.iProdPub r ch)
    (hPR : ∀ r ch k, gh.pSt r ch k = .doneLast →
      gh'.pSt r ch k = .doneLast ∧ gh'.iProdReset r ch = gh.iProdReset r ch)
    (hCR : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank)
    (hGW : ∀ r p ch, (gh.cSt r p).passedGemmWait ch → gh'.iConsGemmWait r p ch = gh.iConsGemmWait r p ch)
    (hLR : ∀ r p ch, (gh.cSt r p).passedLocalRed ch → gh'.iConsLocalRed r p ch = gh.iConsLocalRed r p ch)
    (hPA : ∀ r p ch, (gh.cSt r p).passedPreArr ch → gh'.iConsPreArr r p ch = gh.iConsPreArr r p ch)
    (hPW : ∀ r p ch, (gh.cSt r p).passedPreWait ch → gh'.iConsPreWait r p ch = gh.iConsPreWait r p ch)
    (hPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch → gh'.iConsPub r ch = gh.iConsPub r ch)
    (hPol : ∀ r ch peer, (gh.cSt r (pZero g)).passedPoll ch peer → gh'.iConsPoll r ch peer = gh.iConsPoll r ch peer)
    (hPoA : ∀ r p ch, (gh.cSt r p).passedPostArr ch → gh'.iConsPostArr r p ch = gh.iConsPostArr r p ch)
    (hPoW : ∀ r p ch, (gh.cSt r p).passedPostWait ch → gh'.iConsPostWait r p ch = gh.iConsPostWait r p ch)
    (hAR : ∀ r p ch, (gh.cSt r p).passedAR ch → gh'.iConsAR r p ch = gh.iConsAR r p ch) :
    OccClass g gh' i occ := by
  cases hc with
  | emptySeg i a => exact .emptySeg i a
  | prodStore r ch k hp => obtain ⟨hp', hi⟩ := hPS r ch k hp; rw [← hi]; exact .prodStore r ch k hp'
  | prodCnt r ch k hp => obtain ⟨hp', hi⟩ := hPC r ch k hp; rw [← hi]; exact .prodCnt r ch k hp'
  | prodPub r ch k hp => obtain ⟨hp', hi⟩ := hPP r ch k hp; rw [← hi]; exact .prodPub r ch k hp'
  | prodReset r ch k hp => obtain ⟨hp', hi⟩ := hPR r ch k hp; rw [← hi]; exact .prodReset r ch k hp'
  | consGemmWait r p ch hp =>
    rw [← hGW r p ch hp]; exact .consGemmWait r p ch (Nat.le_trans hp (hCR r p))
  | consLocalRed r p ch hp =>
    rw [← hLR r p ch hp]; exact .consLocalRed r p ch (Nat.le_trans hp (hCR r p))
  | consPreArr r p ch hp =>
    rw [← hPA r p ch hp]; exact .consPreArr r p ch (Nat.le_trans hp (hCR r p))
  | consPreWait r p ch hp =>
    rw [← hPW r p ch hp]; exact .consPreWait r p ch (Nat.le_trans hp (hCR r p))
  | consPub r ch hp =>
    rw [← hPub r ch hp]; exact .consPub r ch (Nat.le_trans hp (hCR r (pZero g)))
  | consPoll r ch peer hp =>
    rw [← hPol r ch peer hp]; exact .consPoll r ch peer (Nat.le_trans hp (hCR r (pZero g)))
  | consPostArr r p ch hp =>
    rw [← hPoA r p ch hp]; exact .consPostArr r p ch (Nat.le_trans hp (hCR r p))
  | consPostWait r p ch hp =>
    rw [← hPoW r p ch hp]; exact .consPostWait r p ch (Nat.le_trans hp (hCR r p))
  | consAR r p ch hp =>
    rw [← hAR r p ch hp]; exact .consAR r p ch (Nat.le_trans hp (hCR r p))

/-- Helper for appending `newOcc` to `s.history` while preserving `histClass`. -/
private theorem histClass_append {g : HostGeo} {gh' : Ghost g} {h : History} {newOcc : Occurrence}
    (hold : ∀ i occ, i < h.length → h[i]? = some occ → OccClass g gh' i occ)
    (hnew : OccClass g gh' h.length newOcc) :
    ∀ i occ, (h ++ [newOcc])[i]? = some occ → OccClass g gh' i occ := by
  intro i occ hget
  by_cases hlt : i < h.length
  · rw [List.getElem?_append_left hlt] at hget
    exact hold i occ hlt hget
  · have hle : h.length ≤ i := Nat.le_of_not_lt hlt
    rw [List.getElem?_append_right hle] at hget
    have heq : i - h.length = 0 := by
      cases hsub : i - h.length with
      | zero => rfl
      | succ m => rw [hsub] at hget; simp at hget
    have hi : i = h.length := by omega
    subst hi
    rw [Nat.sub_self] at hget
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
    subst hget; exact hnew

/-! #### Generic no-op empty-segment preservation lemmas (collapses all 8 ready→wait steps!) -/

/-- One reusable lemma covering all 6 consumer no-op empty-segment transitions (`initReady → gemmWait`,
`preWaitReady → preWait`, `pubReady → pub`, `pollReady → poll`, `postArrReady → postArr`,
`postWaitReady → postWait`). -/
private theorem hostInv_noop_cons_seg {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {st' : ConsStage g} {cur' : Option (Cursor (PC g))}
    (hi : HostInv g inp w init gh s)
    (hAt' : ConsAt g r₀ p₀ cur' st')
    (hRankLe : (gh.cSt r₀ p₀).rank ≤ st'.rank)
    (hArrEq : st'.barArrivals = (gh.cSt r₀ p₀).barArrivals)
    (hGW : ∀ ch, st'.passedGemmWait ch → (gh.cSt r₀ p₀).passedGemmWait ch)
    (hLR : ∀ ch, st'.passedLocalRed ch → (gh.cSt r₀ p₀).passedLocalRed ch)
    (hPA : ∀ ch, st'.passedPreArr ch → (gh.cSt r₀ p₀).passedPreArr ch)
    (hPW : ∀ ch, st'.passedPreWait ch → (gh.cSt r₀ p₀).passedPreWait ch)
    (hPub : p₀ = pZero g → ∀ ch, st'.passedPub ch → (gh.cSt r₀ p₀).passedPub ch)
    (hPol : p₀ = pZero g → ∀ ch peer, st'.passedPoll ch peer → (gh.cSt r₀ p₀).passedPoll ch peer)
    (hPoA : ∀ ch, st'.passedPostArr ch → (gh.cSt r₀ p₀).passedPostArr ch)
    (hPoW : ∀ ch, st'.passedPostWait ch → (gh.cSt r₀ p₀).passedPostWait ch)
    (hAR : ∀ ch, st'.passedAR ch → (gh.cSt r₀ p₀).passedAR ch) :
    ∃ gh', HostInv g inp w init gh' { s with
      history := s.history ++ [Occurrence.segment (cons g r₀ p₀) ∅ ∅]
      pc := Function.update s.pc (cons g r₀ p₀) cur' } := by
  let gh' : Ghost g := { gh with cSt := fun r p => if r = r₀ ∧ p = p₀ then st' else gh.cSt r p }
  have hCR : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := fun r p => by
    dsimp [gh']; split_ifs with h
    · rcases h with ⟨rfl, rfl⟩; exact hRankLe
    · exact le_refl _
  have htr : ({ s with
      history := s.history ++ [Occurrence.segment (cons g r₀ p₀) ∅ ∅]
      pc := Function.update s.pc (cons g r₀ p₀) cur' } : Config (PC g)).trace = s.trace := by
    simp [Machine.trace, Occurrence.event?]
  refine ⟨gh', ?_⟩
  refine
    { pendingNil := hi.pendingNil
      otherNone := fun b hb => by
        dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
        exact hi.otherNone b hb
      prodAt := fun r ch k => by
        dsimp only; rw [Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
      consAt := fun r p => by
        dsimp [gh']; by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩; simp [hAt']
        · dsimp only; rw [if_neg h, Function.update_of_ne (fun heq => h (cons_inj heq))]; exact hi.consAt r p
      histClass := histClass_append
        (fun i occ _ hget => occClass_mono (hi.histClass i occ hget)
          (fun _ _ _ h => ⟨h, rfl⟩) (fun _ _ _ h => ⟨h, rfl⟩) (fun _ _ _ h => ⟨h, rfl⟩)
          (fun _ _ _ h => ⟨h, rfl⟩) hCR (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl))
        (.emptySeg s.history.length (cons g r₀ p₀))
      prodUniqueLast := hi.prodUniqueLast
      prodLastAllArrived := hi.prodLastAllArrived
      prodAllArrivedHasLast := hi.prodAllArrivedHasLast
      atProdStore := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdStore r ch k h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdCnt := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdCnt r ch k h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdPub := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdPub r ch k h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdReset := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdReset r ch k h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsGemmWait := fun r p ch h => by
        have h' : (gh.cSt r p).passedGemmWait ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hGW ch h
          · exact h
        obtain ⟨hlt, hg⟩ := hi.atConsGemmWait r p ch h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsLocalRed := fun r p ch h => by
        have h' : (gh.cSt r p).passedLocalRed ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hLR ch h
          · exact h
        obtain ⟨hlt, hg⟩ := hi.atConsLocalRed r p ch h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPreArr := fun r p ch h => by
        have h' : (gh.cSt r p).passedPreArr ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hPA ch h
          · exact h
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPreArr r p ch h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPreWait := fun r p ch h => by
        have h' : (gh.cSt r p).passedPreWait ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hPW ch h
          · exact h
        obtain ⟨hlt, hg⟩ := hi.atConsPreWait r p ch h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPub := fun r ch h => by
        have h' : (gh.cSt r (pZero g)).passedPub ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPub hp0.symm ch h
          · exact h
        obtain ⟨hlt, hg⟩ := hi.atConsPub r ch h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPoll := fun r ch peer h => by
        have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPol hp0.symm ch peer h
          · exact h
        obtain ⟨hlt, hg⟩ := hi.atConsPoll r ch peer h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPostArr := fun r p ch h => by
        have h' : (gh.cSt r p).passedPostArr ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hPoA ch h
          · exact h
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPostArr r p ch h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPostWait := fun r p ch h => by
        have h' : (gh.cSt r p).passedPostWait ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hPoW ch h
          · exact h
        obtain ⟨hlt, hg⟩ := hi.atConsPostWait r p ch h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsAR := fun r p ch h => by
        have h' : (gh.cSt r p).passedAR ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hAR ch h
          · exact h
        obtain ⟨hlt, hg⟩ := hi.atConsAR r p ch h'
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      ltStoreToCnt := hi.ltStoreToCnt
      ltCntToLastCnt := hi.ltCntToLastCnt
      ltLastCntToPub := hi.ltLastCntToPub
      ltPubToReset := hi.ltPubToReset
      gemmWaitNeedsPub := fun r p ch h => by
        have h' : (gh.cSt r p).passedGemmWait ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hGW ch h
          · exact h
        exact hi.gemmWaitNeedsPub r p ch h'
      ltGemmWaitToLocalRed := fun r p ch h => by
        have h' : (gh.cSt r p).passedLocalRed ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hLR ch h
          · exact h
        exact hi.ltGemmWaitToLocalRed r p ch h'
      ltLocalRedToPreArr := fun r p ch h => by
        have h' : (gh.cSt r p).passedPreArr ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hPA ch h
          · exact h
        exact hi.ltLocalRedToPreArr r p ch h'
      preWaitNeedsAllPreArr := fun r p ch h p' => by
        have h' : (gh.cSt r p).passedPreWait ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hPW ch h
          · exact h
        obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
        exact ⟨Nat.le_trans h1 (hCR r p'), h2⟩
      ltPreWaitToPub := fun r ch h => by
        have h' : (gh.cSt r (pZero g)).passedPub ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPub hp0.symm ch h
          · exact h
        exact hi.ltPreWaitToPub r ch h'
      pollNeedsPeerPub := fun r ch peer h => by
        have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPol hp0.symm ch peer h
          · exact h
        obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
        exact ⟨Nat.le_trans h1 (hCR peer (pZero g)), h2⟩
      ltPollToPostArr := fun r ch peer h => by
        have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPoA ch h
          · exact h
        exact hi.ltPollToPostArr r ch peer h'
      postWaitNeedsAllPostArr := fun r p ch h p' => by
        have h' : (gh.cSt r p).passedPostWait ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hPoW ch h
          · exact h
        obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
        exact ⟨Nat.le_trans h1 (hCR r p'), h2⟩
      ltPostWaitToAR := fun r p ch h => by
        have h' : (gh.cSt r p).passedAR ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, rfl⟩; exact hAR ch h
          · exact h
        exact hi.ltPostWaitToAR r p ch h'
      barCount := fun r => by
        rw [htr, hi.barCount r]
        refine Finset.sum_congr rfl fun p _ => ?_
        dsimp [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl⟩; exact hArrEq.symm
        · rfl
      barArrivalsEq := fun r p => by
        simp only [List.length_append, List.length_singleton]
        rw [barArrivalsIn_append_full, Occurrence.event?, Nat.add_zero, hi.barArrivalsEq r p]
        dsimp [gh']; split_ifs with h
        · rcases h with ⟨rfl, rfl⟩; exact hArrEq.symm
        · rfl
      cntVal := hi.cntVal
      gemmDoneVal := hi.gemmDoneVal
      topkDoneVal := fun r ch => by
        rw [hi.topkDoneVal r ch]
        have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
          constructor
          · intro h; exact Nat.le_trans h (hCR r (pZero g))
          · intro h; dsimp [gh'] at h; split_ifs at h with heq
            · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPub hp0.symm ch h
            · exact h
        by_cases hp : (gh.cSt r (pZero g)).passedPub ch
        · rw [if_pos hp, if_pos (hiff.mp hp)]
        · rw [if_neg hp, if_neg (mt hiff.mpr hp)]
      gemmVal := hi.gemmVal
      reduceVal := fun r t ch lc h => by
        have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hLR ch h
          · exact h
        exact hi.reduceVal r t ch lc h'
      outVal := fun r t ch lc h => by
        have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
          dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hAR ch h
          · exact h
        exact hi.outVal r t ch lc h'
      frame := hi.frame }

/-- One reusable lemma covering both producer no-op empty-segment transitions
(`pubReady → pubWait` and `doneWait → doneNonLast`). -/
private theorem hostInv_noop_prod_seg {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {ch₀ : Fin g.C} {k₀ : Fin g.K} {pst' : ProdStage} {cur' : Option (Cursor (PC g))}
    (hi : HostInv g inp w init gh s)
    (hAt' : ProdAt g r₀ ch₀ k₀ cur' pst')
    (hPS : pst'.passedStore = (gh.pSt r₀ ch₀ k₀).passedStore)
    (hPC : pst'.passedCnt = (gh.pSt r₀ ch₀ k₀).passedCnt)
    (hIL : pst'.isLast = (gh.pSt r₀ ch₀ k₀).isLast)
    (hPP : pst'.passedPub = (gh.pSt r₀ ch₀ k₀).passedPub)
    (hDL : pst' ≠ .doneLast ∧ gh.pSt r₀ ch₀ k₀ ≠ .doneLast) :
    ∃ gh', HostInv g inp w init gh' { s with
      history := s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅ ∅]
      pc := Function.update s.pc (prod g r₀ ch₀ k₀) cur' } := by
  let gh' : Ghost g := { gh with pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then pst' else gh.pSt r ch k }
  have hPS_eq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; exact hPS
    · rfl
  have hPC_eq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; exact hPC
    · rfl
  have hIL_eq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; exact hIL
    · rfl
  have hPP_eq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; exact hPP
    · rfl
  have hDL_iff : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := fun r ch k => by
    dsimp [gh']; split_ifs with h
    · rcases h with ⟨rfl, rfl, rfl⟩; exact ⟨fun h1 => absurd h1 hDL.1, fun h2 => absurd h2 hDL.2⟩
    · exact Iff.rfl
  have htr : ({ s with
      history := s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅ ∅]
      pc := Function.update s.pc (prod g r₀ ch₀ k₀) cur' } : Config (PC g)).trace = s.trace := by
    simp [Machine.trace, Occurrence.event?]
  refine ⟨gh', ?_⟩
  refine
    { pendingNil := hi.pendingNil
      otherNone := fun b hb => by
        dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
        exact hi.otherNone b hb
      prodAt := fun r ch k => by
        dsimp [gh']; by_cases h : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hAt']
        · dsimp only; rw [if_neg h, Function.update_of_ne (fun heq => h (prod_inj heq))]; exact hi.prodAt r ch k
      consAt := fun r p => by
        dsimp only; rw [Function.update_of_ne (Ne.symm (prod_ne_cons r₀ ch₀ k₀ r p))]; exact hi.consAt r p
      histClass := histClass_append
        (fun i occ _ hget => occClass_mono (hi.histClass i occ hget)
          (fun r ch k h => ⟨by rw [hPS_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨by rw [hPC_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨by rw [hPP_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨(hDL_iff r ch k).mpr h, rfl⟩)
          (fun _ _ => le_refl _) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl))
        (.emptySeg s.history.length (prod g r₀ ch₀ k₀))
      prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
        hi.prodUniqueLast r ch k₁ k₂ (by rwa [hIL_eq] at h1) (by rwa [hIL_eq] at h2)
      prodLastAllArrived := fun r ch k h k' => by
        rw [hPC_eq]; exact hi.prodLastAllArrived r ch k (by rwa [hIL_eq] at h) k'
      prodAllArrivedHasLast := fun r ch hall => by
        obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hPC_eq]; exact hall k')
        exact ⟨k, by rw [hIL_eq]; exact hk⟩
      atProdStore := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdStore r ch k (by rwa [hPS_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdCnt := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdCnt r ch k (by rwa [hPC_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdPub := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdPub r ch k (by rwa [hPP_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdReset := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdReset r ch k ((hDL_iff r ch k).mp h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsGemmWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsGemmWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsLocalRed := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsLocalRed r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPreArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPreArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPreWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPreWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPub := fun r ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPub r ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPoll := fun r ch peer h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPoll r ch peer h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPostArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPostArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPostWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPostWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsAR := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsAR r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      ltStoreToCnt := fun r ch k h => hi.ltStoreToCnt r ch k (by rwa [hPC_eq] at h)
      ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 =>
        hi.ltCntToLastCnt r ch k₁ k₂ (by rwa [hPC_eq] at h1) (by rwa [hIL_eq] at h2)
      ltLastCntToPub := fun r ch k h => hi.ltLastCntToPub r ch k (by rwa [hPP_eq] at h)
      ltPubToReset := fun r ch k h => hi.ltPubToReset r ch k ((hDL_iff r ch k).mp h)
      gemmWaitNeedsPub := fun r p ch h =>
        let ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
        ⟨⟨k, by rw [hPP_eq]; exact hk⟩, hlt⟩
      ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hi.ltLocalRedToPreArr
      preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
      ltPreWaitToPub := hi.ltPreWaitToPub
      pollNeedsPeerPub := hi.pollNeedsPeerPub
      ltPollToPostArr := hi.ltPollToPostArr
      postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
      ltPostWaitToAR := hi.ltPostWaitToAR
      barCount := fun r => by rw [htr]; exact hi.barCount r
      barArrivalsEq := fun r p => by
        simp only [List.length_append, List.length_singleton]
        rw [barArrivalsIn_append_full, Occurrence.event?, Nat.add_zero]; exact hi.barArrivalsEq r p
      cntVal := fun r ch => by
        rw [hi.cntVal r ch]
        have h1 : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
          exists_congr (hDL_iff r ch)
        have h2 : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) =
            (Finset.univ.filter fun k : Fin g.K => (gh.pSt r ch k).passedCnt = true) := by
          ext k; simp [hPC_eq]
        simp only [h1, h2]
      gemmDoneVal := fun r ch => by
        rw [hi.gemmDoneVal r ch]
        have h1 : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
          exists_congr fun k => by rw [hPP_eq]
        simp only [h1]
      topkDoneVal := hi.topkDoneVal
      gemmVal := fun r t k ch lc h => hi.gemmVal r t k ch lc (by rwa [hPS_eq] at h)
      reduceVal := hi.reduceVal
      outVal := hi.outVal
      frame := hi.frame }

/-! ### Section 3: Step preservation (`hostInv_step`) and reachability (`hostInv_run`) -/

/-- Helper: memory-unchanged single-event consumer fire transition (`consGemmWait`, `consPreWait`,
`consPoll`, `consPostWait`) or barrier arrival (`consPreArr`, `consPostArr`), factored cleanly
so each step only supplies its stage transition and newly established ordering/barrier obligations. -/
private theorem hostInv_step_prodStore {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {mem' : DistState}
    {r₀ : Fin g.R} {ch₀ : Fin g.C} {k₀ : Fin g.K}
    (hi : HostInv g inp w init gh s)
    (hpst : gh.pSt r₀ ch₀ k₀ = .storeReady)
    (hrun : (prodStoreSeg g inp r₀ ch₀ k₀).run s.mem = some mem') :
    ∃ gh', HostInv g inp w init gh' { s with
      mem := mem'
      history := s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅
        { q | ∃ (t : Fin g.ntokens) (lc : Fin g.BN), q = gemmCell g r₀.val t.val k₀.val ch₀.val lc.val }]
      pc := Function.update s.pc (prod g r₀ ch₀ k₀)
        (((repHostConfigLaunch g inp w).program (prod g r₀ ch₀ k₀)).next (.prodStore ch₀) s.mem).cursor } := by
  cases Option.some.inj hrun
  let gh' : Ghost g :=
    { gh with
      pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then .cntWait else gh.pSt r ch k
      iProdStore := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then s.history.length else gh.iProdStore r ch k }
  have hPC_eq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedCnt]
    · rfl
  have hIL_eq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.isLast]
    · rfl
  have hPP_eq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedPub]
    · rfl
  have hDL_iff : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := fun r ch k => by
    dsimp [gh']; split_ifs with h
    · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst]
    · exact Iff.rfl
  have hcell := prodStoreSeg_cell g inp r₀ ch₀ k₀ s.mem
  have htr : ({ s with
      mem := writeLocalMap s.mem (prod g r₀ ch₀ k₀) "grouped_gemm_out" (prodStoreVal? g inp r₀ ch₀ k₀),
      history := s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅
        { q | ∃ (t : Fin g.ntokens) (lc : Fin g.BN), q = gemmCell g r₀.val t.val k₀.val ch₀.val lc.val }],
      pc := Function.update s.pc (prod g r₀ ch₀ k₀)
        (((repHostConfigLaunch g inp w).program (prod g r₀ ch₀ k₀)).next (.prodStore ch₀) s.mem).cursor } : Config (PC g)).trace = s.trace := by
    simp [Machine.trace, Occurrence.event?]
  refine ⟨gh', ?_⟩
  refine
    { pendingNil := hi.pendingNil
      otherNone := fun b hb => by
        dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
        exact hi.otherNone b hb
      prodAt := fun r ch k => by
        dsimp [gh']; by_cases h : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl, rfl⟩
          simp [repHostConfigLaunch, program_prod, prodProg, repCfg, Next.cursor, ProdAt]; rfl
        · dsimp only; rw [if_neg h, Function.update_of_ne (fun heq => h (prod_inj heq))]; exact hi.prodAt r ch k
      consAt := fun r p => by
        dsimp only; rw [Function.update_of_ne (Ne.symm (prod_ne_cons r₀ ch₀ k₀ r p))]; exact hi.consAt r p
      histClass := histClass_append
        (fun i occ _ hget => occClass_mono (hi.histClass i occ hget)
          (fun r ch k h => by
            dsimp [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedStore] at h
            · exact ⟨h, rfl⟩)
          (fun r ch k h => ⟨by rw [hPC_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨by rw [hPP_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨(hDL_iff r ch k).mpr h, rfl⟩)
          (fun _ _ => le_refl _) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl))
        (by
          have h1 : gh'.iProdStore r₀ ch₀ k₀ = s.history.length := by simp [gh']
          rw [← h1]
          exact .prodStore r₀ ch₀ k₀ (by simp [gh', ProdStage.passedStore]))
      prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
        hi.prodUniqueLast r ch k₁ k₂ (by rwa [hIL_eq] at h1) (by rwa [hIL_eq] at h2)
      prodLastAllArrived := fun r ch k h k' => by
        rw [hPC_eq]; exact hi.prodLastAllArrived r ch k (by rwa [hIL_eq] at h) k'
      prodAllArrivedHasLast := fun r ch hall => by
        obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hPC_eq]; exact hall k')
        exact ⟨k, by rw [hIL_eq]; exact hk⟩
      atProdStore := fun r ch k h => by
        dsimp [gh'] at h ⊢
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases heq with ⟨rfl, rfl, rfl⟩; simp
        · rw [if_neg heq] at h ⊢
          obtain ⟨hlt, hg⟩ := hi.atProdStore r ch k h
          exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdCnt := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdCnt r ch k (by rwa [hPC_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdPub := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdPub r ch k (by rwa [hPP_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdReset := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdReset r ch k ((hDL_iff r ch k).mp h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsGemmWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsGemmWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsLocalRed := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsLocalRed r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPreArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPreArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPreWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPreWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPub := fun r ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPub r ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPoll := fun r ch peer h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPoll r ch peer h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPostArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPostArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPostWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPostWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsAR := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsAR r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      ltStoreToCnt := fun r ch k h => by
        have h' : (gh.pSt r ch k).passedCnt = true := by rwa [hPC_eq] at h
        have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := by
          rintro ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedCnt] at h'
        dsimp [gh']; rw [if_neg hne]; exact hi.ltStoreToCnt r ch k h'
      ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 =>
        hi.ltCntToLastCnt r ch k₁ k₂ (by rwa [hPC_eq] at h1) (by rwa [hIL_eq] at h2)
      ltLastCntToPub := fun r ch k h => hi.ltLastCntToPub r ch k (by rwa [hPP_eq] at h)
      ltPubToReset := fun r ch k h => hi.ltPubToReset r ch k ((hDL_iff r ch k).mp h)
      gemmWaitNeedsPub := fun r p ch h =>
        let ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
        ⟨⟨k, by rw [hPP_eq]; exact hk⟩, hlt⟩
      ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hi.ltLocalRedToPreArr
      preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
      ltPreWaitToPub := hi.ltPreWaitToPub
      pollNeedsPeerPub := hi.pollNeedsPeerPub
      ltPollToPostArr := hi.ltPollToPostArr
      postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
      ltPostWaitToAR := hi.ltPostWaitToAR
      barCount := fun r => by rw [htr]; exact hi.barCount r
      barArrivalsEq := fun r p => by
        simp only [List.length_append, List.length_singleton]
        rw [barArrivalsIn_append_full, Occurrence.event?, Nat.add_zero]; exact hi.barArrivalsEq r p
      cntVal := fun r ch => by
        rw [hcell (cntCell r.val ch.val), if_neg (by simp [cntCell])]
        rw [hi.cntVal r ch]
        have h1 : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
          exists_congr (hDL_iff r ch)
        have h2 : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) =
            (Finset.univ.filter fun k : Fin g.K => (gh.pSt r ch k).passedCnt = true) := by
          ext k; simp [hPC_eq]
        simp only [h1, h2]
      gemmDoneVal := fun r ch => by
        rw [hcell (gemmDoneCell r.val ch.val), if_neg (by simp [gemmDoneCell])]
        rw [hi.gemmDoneVal r ch]
        have h1 : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
          exists_congr fun k => by rw [hPP_eq]
        simp only [h1]
      topkDoneVal := fun r ch => by
        rw [hcell (topkDoneCell r.val ch.val), if_neg (by simp [topkDoneCell])]
        exact hi.topkDoneVal r ch
      gemmVal := fun r t k ch lc h => by
        rw [hcell (gemmCell g r.val t.val k.val ch.val lc.val)]
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases heq with ⟨rfl, rfl, rfl⟩
          simp [gemmCell, prodStoreVal?_gemmOff]
        · dsimp [gh'] at h; rw [if_neg heq] at h
          have hnone : ¬ (r.val = r₀.val ∧
              (prodStoreVal? g inp r₀ ch₀ k₀ (gemmOff g t.val k.val ch.val lc.val)).isSome) := by
            rintro ⟨hr, hsome⟩
            obtain ⟨t', lc', hoff⟩ := (prodStoreVal?_isSome_iff g inp r₀ ch₀ k₀ _).mp hsome
            obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hoff
            exact heq ⟨Fin.ext hr, hch, hk⟩
          simp only [gemmCell, Space.global.injEq, and_true]
          split_ifs with hr
          · cases hv : prodStoreVal? g inp r₀ ch₀ k₀ (gemmOff g t.val k.val ch.val lc.val) with
            | none => exact hi.gemmVal r t k ch lc h
            | some _ => exact False.elim (hnone ⟨hr, by simp [hv]⟩)
          · exact hi.gemmVal r t k ch lc h
      reduceVal := fun r t ch lc h => by
        rw [hcell (reduceCell g r.val t.val ch.val lc.val), if_neg (by simp [reduceCell])]
        exact hi.reduceVal r t ch lc h
      outVal := fun r t ch lc h => by
        rw [hcell (outCell g r.val t.val ch.val lc.val), if_neg (by simp [outCell])]
        exact hi.outVal r t ch lc h
      frame := fun q hnw => by
        rw [hcell q]
        split_ifs with hcond
        · cases hv : prodStoreVal? g inp r₀ ch₀ k₀ q.offset with
          | none => exact hi.frame q hnw
          | some _ =>
            obtain ⟨t, lc, ho⟩ := (prodStoreVal?_isSome_iff g inp r₀ ch₀ k₀ q.offset).mp (by simp [hv])
            have hq : q = gemmCell g r₀.val t.val k₀.val ch₀.val lc.val := by
              cases q; cases hcond.1; cases hcond.2; cases ho; rfl
            exact False.elim (hnw (hq ▸ .gemm r₀ t k₀ ch₀ lc))
        · exact hi.frame q hnw }

private theorem hostInv_step_prodCounter {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {ch₀ : Fin g.C} {k₀ : Fin g.K}
    (hi : HostInv g inp w init gh s)
    (hpst : gh.pSt r₀ ch₀ k₀ = .cntWait) :
    let e := prodCounterEmit true g r₀ ch₀ k₀
    let old := s.mem.cell (cntCell r₀.val ch₀.val)
    let newCell := match old.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1
    let nextPC := if old.readAs .nat = some (g.K - 1) then PC.prodPublish ch₀ else PC.prodDone
    ∃ gh', HostInv g inp w init gh' {
      mem := w.put s.mem (cntCell r₀.val ch₀.val) newCell
      history := s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) e]
      pending := s.pending
      pc := Function.update s.pc (prod g r₀ ch₀ k₀) (some (.ready nextPC)) } := by
  intro e old newCell nextPC
  have hnoDone : ¬ ∃ k, gh.pSt r₀ ch₀ k = .doneLast := by
    rintro ⟨k, hk⟩
    have hcnt := hi.prodLastAllArrived r₀ ch₀ k (by simp [hk, ProdStage.isLast]) k₀
    simp [hpst, ProdStage.passedCnt] at hcnt
  have hnoLast : ∀ k, (gh.pSt r₀ ch₀ k).isLast = false := by
    intro k
    cases h : (gh.pSt r₀ ch₀ k).isLast with
    | false => rfl
    | true =>
      have hcnt := hi.prodLastAllArrived r₀ ch₀ k h k₀
      simp [hpst, ProdStage.passedCnt] at hcnt
  have hold_eq : old = .of .nat (Finset.univ.filter fun k : Fin g.K => (gh.pSt r₀ ch₀ k).passedCnt = true).card := by
    have hc := hi.cntVal r₀ ch₀; rw [if_neg hnoDone] at hc; exact hc
  set card := (Finset.univ.filter fun k : Fin g.K => (gh.pSt r₀ ch₀ k).passedCnt = true).card
  have hcard_lt : card < g.K :=
    card_filter_lt_of_false (fun k => (gh.pSt r₀ ch₀ k).passedCnt) k₀ (by simp [hpst, ProdStage.passedCnt])
  have hread : old.readAs .nat = some card := by rw [hold_eq]; simp [MemCell.readAs, MemCell.of]
  have hnewCell : newCell = .of .nat (card + 1) := by simp [newCell, hread]
  let isLastNow : Bool := decide (card = g.K - 1)
  let pst' : ProdStage := if isLastNow then .pubReady else .doneWait
  let gh' : Ghost g :=
    { gh with
      pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then pst' else gh.pSt r ch k
      iProdCnt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then s.history.length else gh.iProdCnt r ch k }
  have htr : ({
      mem := w.put s.mem (cntCell r₀.val ch₀.val) newCell
      history := s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) e]
      pending := s.pending
      pc := Function.update s.pc (prod g r₀ ch₀ k₀) (some (.ready nextPC)) } : Config (PC g)).trace =
      s.trace ++ [(prod g r₀ ch₀ k₀, e.event)] := by
    simp [Machine.trace, Occurrence.event?, e, prodCounterEmit]
  have hPS_eq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := fun r ch k => by
    dsimp [gh']; split_ifs with h
    · rcases h with ⟨rfl, rfl, rfl⟩; simp [pst', hpst]; cases isLastNow <;> rfl
    · rfl
  have hPP_eq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := fun r ch k => by
    dsimp [gh']; split_ifs with h
    · rcases h with ⟨rfl, rfl, rfl⟩; simp [pst', hpst]; cases isLastNow <;> rfl
    · rfl
  have hDL_iff : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := fun r ch k => by
    dsimp [gh']; split_ifs with h
    · rcases h with ⟨rfl, rfl, rfl⟩; simp [pst', hpst]; cases isLastNow <;> simp
    · exact Iff.rfl
  have hAt' : ProdAt g r₀ ch₀ k₀ (some (.ready nextPC)) pst' := by
    simp only [nextPC, hread, Option.some.injEq, pst', isLastNow]
    by_cases hlast : card = g.K - 1
    · simp [hlast, ProdAt]
    · simp [hlast, ProdAt]
  have hIsLast' : ∀ k, (gh'.pSt r₀ ch₀ k).isLast = true ↔ k = k₀ ∧ card = g.K - 1 := by
    intro k
    dsimp [gh']
    by_cases hk : k = k₀
    · subst hk; simp [pst', isLastNow]; cases h : decide (card = g.K - 1) <;> simp_all [ProdStage.isLast]
    · simp [hk, hnoLast k]
  refine ⟨gh', ?_⟩
  refine
    { pendingNil := hi.pendingNil
      otherNone := fun b hb => by
        dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
        exact hi.otherNone b hb
      prodAt := fun r ch k => by
        dsimp [gh']; by_cases h : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [hAt']
        · dsimp only; rw [if_neg h, Function.update_of_ne (fun heq => h (prod_inj heq))]; exact hi.prodAt r ch k
      consAt := fun r p => by
        dsimp only; rw [Function.update_of_ne (Ne.symm (prod_ne_cons r₀ ch₀ k₀ r p))]; exact hi.consAt r p
      histClass := histClass_append
        (fun i occ _ hget => occClass_mono (hi.histClass i occ hget)
          (fun r ch k h => ⟨by rw [hPS_eq]; exact h, rfl⟩)
          (fun r ch k h => by
            dsimp [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedCnt] at h
            · exact ⟨h, rfl⟩)
          (fun r ch k h => ⟨by rw [hPP_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨(hDL_iff r ch k).mpr h, rfl⟩)
          (fun _ _ => le_refl _) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl))
        (by
          have h1 : gh'.iProdCnt r₀ ch₀ k₀ = s.history.length := by simp [gh']
          rw [← h1]
          exact .prodCnt r₀ ch₀ k₀ (by simp [gh', pst']; cases isLastNow <;> rfl))
      prodUniqueLast := fun r ch k₁ k₂ h1 h2 => by
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          rw [(hIsLast' k₁).mp h1 |>.1, (hIsLast' k₂).mp h2 |>.1]
        · dsimp [gh'] at h1 h2
          rw [if_neg (fun h => hrc ⟨h.1, h.2.1⟩)] at h1
          rw [if_neg (fun h => hrc ⟨h.1, h.2.1⟩)] at h2
          exact hi.prodUniqueLast r ch k₁ k₂ h1 h2
      prodLastAllArrived := fun r ch k h k' => by
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          obtain ⟨rfl, hcard⟩ := (hIsLast' k).mp h
          dsimp [gh']; by_cases hk' : k' = k
          · subst hk'; simp [pst']; cases isLastNow <;> rfl
          · rw [if_neg (fun h => hk' h.2.2)]
            exact all_true_of_card_eq_sub_one (fun j => (gh.pSt r ch j).passedCnt) k
              (by simp [hpst, ProdStage.passedCnt]) hcard k' hk'
        · dsimp [gh'] at h ⊢
          rw [if_neg (fun h => hrc ⟨h.1, h.2.1⟩)] at h ⊢
          exact hi.prodLastAllArrived r ch k h k'
      prodAllArrivedHasLast := fun r ch hall => by
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          have hcard' : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true).card = g.K := by
            have heq : Finset.univ.filter (fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) = Finset.univ := by
              ext k; simp [hall k]
            rw [heq, Finset.card_univ, Fintype.card_fin]
          have hcard_eq : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true).card = card + 1 := by
            have hfun : (fun k : Fin g.K => (gh'.pSt r ch k).passedCnt) =
                (fun k : Fin g.K => if k = k₀ then true else (gh.pSt r ch k).passedCnt) := by
              funext k; dsimp [gh']; by_cases hk : k = k₀
              · subst hk; simp [pst']; cases isLastNow <;> rfl
              · simp [hk]
            have hfilt : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) =
                Finset.univ.filter (fun k : Fin g.K => (if k = k₀ then true else (gh.pSt r ch k).passedCnt) = true) := by
              ext k; simp [congrFun hfun k]
            rw [hfilt]
            exact card_filter_insert_fin (fun k => (gh.pSt r ch k).passedCnt) k₀ (by simp [hpst, ProdStage.passedCnt])
          have hlast : card = g.K - 1 := by omega
          exact ⟨k₀, (hIsLast' k₀).mpr ⟨rfl, hlast⟩⟩
        · have hall' : ∀ k, (gh.pSt r ch k).passedCnt = true := fun k => by
            have := hall k; dsimp [gh'] at this; rw [if_neg (fun h => hrc ⟨h.1, h.2.1⟩)] at this; exact this
          obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch hall'
          exact ⟨k, by dsimp [gh']; rw [if_neg (fun h => hrc ⟨h.1, h.2.1⟩)]; exact hk⟩
      atProdStore := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdStore r ch k (by rwa [hPS_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdCnt := fun r ch k h => by
        dsimp [gh'] at h ⊢
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases heq with ⟨rfl, rfl, rfl⟩; simp [e]
        · rw [if_neg heq] at h ⊢
          obtain ⟨hlt, hg⟩ := hi.atProdCnt r ch k h
          exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdPub := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdPub r ch k (by rwa [hPP_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdReset := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdReset r ch k ((hDL_iff r ch k).mp h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsGemmWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsGemmWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsLocalRed := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsLocalRed r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPreArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPreArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPreWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPreWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPub := fun r ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPub r ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPoll := fun r ch peer h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPoll r ch peer h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPostArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPostArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPostWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPostWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsAR := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsAR r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      ltStoreToCnt := fun r ch k h => by
        dsimp [gh'] at h ⊢
        by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases heq with ⟨rfl, rfl, rfl⟩
          simp only
          exact (hi.atProdStore r ch k (by simp [hpst, ProdStage.passedStore])).1
        · rw [if_neg heq] at h ⊢; exact hi.ltStoreToCnt r ch k h
      ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 hne => by
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          obtain ⟨rfl, _⟩ := (hIsLast' k₂).mp h2
          dsimp [gh'] at h1 ⊢
          rw [if_neg (fun h => hne h.2.2)] at h1 ⊢
          simp only
          exact (hi.atProdCnt r ch k₁ h1).1
        · dsimp [gh'] at h1 h2 ⊢
          have hne1 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k₁ = k₀) := fun h => hrc ⟨h.1, h.2.1⟩
          have hne2 : ¬ (r = r₀ ∧ ch = ch₀ ∧ k₂ = k₀) := fun h => hrc ⟨h.1, h.2.1⟩
          rw [if_neg hne1] at h1 ⊢
          rw [if_neg hne2] at h2 ⊢
          exact hi.ltCntToLastCnt r ch k₁ k₂ h1 h2 hne
      ltLastCntToPub := fun r ch k h => by
        have h' : (gh.pSt r ch k).passedPub = true := by rwa [hPP_eq] at h
        have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) := by
          rintro ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedPub] at h'
        dsimp [gh']; rw [if_neg hne]; exact hi.ltLastCntToPub r ch k h'
      ltPubToReset := fun r ch k h => hi.ltPubToReset r ch k ((hDL_iff r ch k).mp h)
      gemmWaitNeedsPub := fun r p ch h =>
        let ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
        ⟨⟨k, by rw [hPP_eq]; exact hk⟩, hlt⟩
      ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hi.ltLocalRedToPreArr
      preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
      ltPreWaitToPub := hi.ltPreWaitToPub
      pollNeedsPeerPub := hi.pollNeedsPeerPub
      ltPollToPostArr := hi.ltPollToPostArr
      postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
      ltPostWaitToAR := hi.ltPostWaitToAR
      barCount := fun r => by
        rw [htr, counterValue_append_none _ _ _ _ (by simp [e, prodCounterEmit, Event.bump?])]
        exact hi.barCount r
      barArrivalsEq := fun r p => by
        simp only [List.length_append, List.length_singleton]
        rw [barArrivalsIn_append_full]
        simp [Occurrence.event?, e, prodCounterEmit, Event.bump?]; exact hi.barArrivalsEq r p
      cntVal := fun r ch => by
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          rw [w.read_same, hnewCell]
          have hnoDone' : ¬ ∃ k, gh'.pSt r ch k = .doneLast := by
            rintro ⟨k, hk⟩; exact hnoDone ⟨k, (hDL_iff r ch k).mp hk⟩
          rw [if_neg hnoDone']
          have hfun : (fun k : Fin g.K => (gh'.pSt r ch k).passedCnt) =
              (fun k : Fin g.K => if k = k₀ then true else (gh.pSt r ch k).passedCnt) := by
            funext k; dsimp [gh']; by_cases hk : k = k₀
            · subst hk; simp [pst']; cases isLastNow <;> rfl
            · simp [hk]
          have hfilt : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) =
              Finset.univ.filter (fun k : Fin g.K => (if k = k₀ then true else (gh.pSt r ch k).passedCnt) = true) := by
            ext k; simp [congrFun hfun k]
          rw [hfilt, card_filter_insert_fin (fun k => (gh.pSt r ch k).passedCnt) k₀ (by simp [hpst, ProdStage.passedCnt])]
        · have hne : cntCell r.val ch.val ≠ cntCell r₀.val ch₀.val := by
            intro h; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at h
            exact hrc ⟨Fin.ext h.1, Fin.ext h.2.2⟩
          rw [w.read_other _ _ _ _ hne, hi.cntVal r ch]
          have h1 : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
            exists_congr (hDL_iff r ch)
          have h2 : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) =
              (Finset.univ.filter fun k : Fin g.K => (gh.pSt r ch k).passedCnt = true) := by
            ext k; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; dsimp [gh']; rw [if_neg (fun h => hrc ⟨h.1, h.2.1⟩)]
          simp only [h1, h2]
      gemmDoneVal := fun r ch => by
        rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, cntCell]), hi.gemmDoneVal r ch]
        have h1 : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
          exists_congr fun k => by rw [hPP_eq]
        simp only [h1]
      topkDoneVal := fun r ch => by
        rw [w.read_other _ _ _ _ (by simp [topkDoneCell, cntCell])]; exact hi.topkDoneVal r ch
      gemmVal := fun r t k ch lc h => by
        rw [w.read_other _ _ _ _ (by simp [gemmCell, cntCell])]
        exact hi.gemmVal r t k ch lc (by rwa [hPS_eq] at h)
      reduceVal := fun r t ch lc h => by
        rw [w.read_other _ _ _ _ (by simp [reduceCell, cntCell])]; exact hi.reduceVal r t ch lc h
      outVal := fun r t ch lc h => by
        rw [w.read_other _ _ _ _ (by simp [outCell, cntCell])]; exact hi.outVal r t ch lc h
      frame := fun q hnw => by
        rw [w.read_other _ _ _ _ (fun h => hnw (by rw [h]; exact .cnt r₀ ch₀))]; exact hi.frame q hnw }

private theorem hostInv_step_prodPublish {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {ch₀ : Fin g.C} {k₀ : Fin g.K}
    (hi : HostInv g inp w init gh s)
    (hpst : gh.pSt r₀ ch₀ k₀ = .pubWait) :
    let e := prodPublishEmit g r₀ ch₀ k₀
    let old := s.mem.cell (gemmDoneCell r₀.val ch₀.val)
    let newCell := match old.readAs .nat with | some n => .of .nat (n + 1) | none => .of .nat 1
    ∃ gh', HostInv g inp w init gh' {
      mem := w.put s.mem (gemmDoneCell r₀.val ch₀.val) newCell
      history := s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) e]
      pending := s.pending
      pc := Function.update s.pc (prod g r₀ ch₀ k₀) (some (.ready (.prodReset ch₀))) } := by
  intro e old newCell
  have hnoPub : ¬ ∃ k, (gh.pSt r₀ ch₀ k).passedPub = true := by
    rintro ⟨k, hk⟩
    have hlast : (gh.pSt r₀ ch₀ k).isLast = true := by
      cases h : gh.pSt r₀ ch₀ k <;> simp [h, ProdStage.passedPub, ProdStage.isLast] at hk ⊢
    have heq := hi.prodUniqueLast r₀ ch₀ k k₀ hlast (by simp [hpst, ProdStage.isLast])
    subst heq; simp [hpst, ProdStage.passedPub] at hk
  have hold_eq : old = .of .nat 0 := by
    have hg := hi.gemmDoneVal r₀ ch₀; rw [if_neg hnoPub] at hg; exact hg
  have hread : old.readAs .nat = some 0 := by rw [hold_eq]; simp [MemCell.readAs, MemCell.of]
  have hnewCell : newCell = .of .nat 1 := by simp [newCell, hread]
  let gh' : Ghost g :=
    { gh with
      pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then .resetReady else gh.pSt r ch k
      iProdPub := fun r ch => if r = r₀ ∧ ch = ch₀ then s.history.length else gh.iProdPub r ch }
  have htr : ({
      mem := w.put s.mem (gemmDoneCell r₀.val ch₀.val) newCell
      history := s.history ++ [Occurrence.issued (prod g r₀ ch₀ k₀) e]
      pending := s.pending
      pc := Function.update s.pc (prod g r₀ ch₀ k₀) (some (.ready (.prodReset ch₀))) } : Config (PC g)).trace =
      s.trace ++ [(prod g r₀ ch₀ k₀, e.event)] := by
    simp [Machine.trace, Occurrence.event?, e, prodPublishEmit]
  have hPS_eq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedStore]
    · rfl
  have hPC_eq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedCnt]
    · rfl
  have hIL_eq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.isLast]
    · rfl
  have hDL_iff : ∀ r ch k, gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst]
    · exact Iff.rfl
  refine ⟨gh', ?_⟩
  refine
    { pendingNil := hi.pendingNil
      otherNone := fun b hb => by
        dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
        exact hi.otherNone b hb
      prodAt := fun r ch k => by
        dsimp [gh']; by_cases h : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [ProdAt]
        · dsimp only; rw [if_neg h, Function.update_of_ne (fun heq => h (prod_inj heq))]; exact hi.prodAt r ch k
      consAt := fun r p => by
        dsimp only; rw [Function.update_of_ne (Ne.symm (prod_ne_cons r₀ ch₀ k₀ r p))]; exact hi.consAt r p
      histClass := histClass_append
        (fun i occ _ hget => occClass_mono (hi.histClass i occ hget)
          (fun r ch k h => ⟨by rw [hPS_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨by rw [hPC_eq]; exact h, rfl⟩)
          (fun r ch k h => by
            dsimp [gh']
            by_cases h1 : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases h1 with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedPub] at h
            · by_cases h2 : r = r₀ ∧ ch = ch₀
              · rcases h2 with ⟨rfl, rfl⟩; exact False.elim (hnoPub ⟨k, h⟩)
              · rw [if_neg h1, if_neg h2]; exact ⟨h, rfl⟩)
          (fun r ch k h => ⟨(hDL_iff r ch k).mpr h, rfl⟩)
          (fun _ _ => le_refl _) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl))
        (by
          have h1 : gh'.iProdPub r₀ ch₀ = s.history.length := by simp [gh']
          rw [← h1]
          exact .prodPub r₀ ch₀ k₀ (by simp [gh', ProdStage.passedPub]))
      prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
        hi.prodUniqueLast r ch k₁ k₂ (by rwa [hIL_eq] at h1) (by rwa [hIL_eq] at h2)
      prodLastAllArrived := fun r ch k h k' => by
        rw [hPC_eq]; exact hi.prodLastAllArrived r ch k (by rwa [hIL_eq] at h) k'
      prodAllArrivedHasLast := fun r ch hall => by
        obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hPC_eq]; exact hall k')
        exact ⟨k, by rw [hIL_eq]; exact hk⟩
      atProdStore := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdStore r ch k (by rwa [hPS_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdCnt := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdCnt r ch k (by rwa [hPC_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdPub := fun r ch k h => by
        dsimp [gh'] at h ⊢
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          by_cases hk : k = k₀
          · subst hk; simp [e]
          · rw [if_neg (fun h' => hk h'.2.2)] at h; exact False.elim (hnoPub ⟨k, h⟩)
        · rw [if_neg (fun h' => hrc ⟨h'.1, h'.2.1⟩)] at h
          rw [if_neg hrc]
          obtain ⟨hlt, hg⟩ := hi.atProdPub r ch k h
          exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdReset := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdReset r ch k ((hDL_iff r ch k).mp h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsGemmWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsGemmWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsLocalRed := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsLocalRed r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPreArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPreArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPreWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPreWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPub := fun r ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPub r ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPoll := fun r ch peer h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPoll r ch peer h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPostArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPostArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPostWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPostWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsAR := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsAR r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      ltStoreToCnt := fun r ch k h => hi.ltStoreToCnt r ch k (by rwa [hPC_eq] at h)
      ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 =>
        hi.ltCntToLastCnt r ch k₁ k₂ (by rwa [hPC_eq] at h1) (by rwa [hIL_eq] at h2)
      ltLastCntToPub := fun r ch k h => by
        dsimp [gh'] at h ⊢
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          by_cases hk : k = k₀
          · subst hk; simp only
            exact (hi.atProdCnt r ch k (by simp [hpst, ProdStage.passedCnt])).1
          · rw [if_neg (fun h' => hk h'.2.2)] at h; exact False.elim (hnoPub ⟨k, h⟩)
        · rw [if_neg (fun h' => hrc ⟨h'.1, h'.2.1⟩)] at h
          rw [if_neg hrc]; exact hi.ltLastCntToPub r ch k h
      ltPubToReset := fun r ch k h => by
        have h' := (hDL_iff r ch k).mp h
        have hne : ¬ (r = r₀ ∧ ch = ch₀) := by
          rintro ⟨rfl, rfl⟩; exact hnoPub ⟨k, by simp [h', ProdStage.passedPub]⟩
        dsimp [gh']; rw [if_neg hne]; exact hi.ltPubToReset r ch k h'
      gemmWaitNeedsPub := fun r p ch h => by
        obtain ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
        have hne : ¬ (r = r₀ ∧ ch = ch₀) := by
          rintro ⟨rfl, rfl⟩; exact hnoPub ⟨k, hk⟩
        exact ⟨⟨k, by dsimp [gh']; rw [if_neg (fun h' => hne ⟨h'.1, h'.2.1⟩)]; exact hk⟩,
          by dsimp [gh']; rw [if_neg hne]; exact hlt⟩
      ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hi.ltLocalRedToPreArr
      preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
      ltPreWaitToPub := hi.ltPreWaitToPub
      pollNeedsPeerPub := hi.pollNeedsPeerPub
      ltPollToPostArr := hi.ltPollToPostArr
      postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
      ltPostWaitToAR := hi.ltPostWaitToAR
      barCount := fun r => by
        rw [htr, counterValue_append_none _ _ _ _ (by simp [e, prodPublishEmit, Event.bump?])]
        exact hi.barCount r
      barArrivalsEq := fun r p => by
        simp only [List.length_append, List.length_singleton]
        rw [barArrivalsIn_append_full]
        simp [Occurrence.event?, e, prodPublishEmit, Event.bump?]; exact hi.barArrivalsEq r p
      cntVal := fun r ch => by
        rw [w.read_other _ _ _ _ (by simp [cntCell, gemmDoneCell]), hi.cntVal r ch]
        have h1 : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
          exists_congr (hDL_iff r ch)
        have h2 : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) =
            (Finset.univ.filter fun k : Fin g.K => (gh.pSt r ch k).passedCnt = true) := by
          ext k; simp [hPC_eq]
        simp only [h1, h2]
      gemmDoneVal := fun r ch => by
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          rw [w.read_same, hnewCell, if_pos ⟨k₀, by simp [gh', ProdStage.passedPub]⟩]
        · have hne : gemmDoneCell r.val ch.val ≠ gemmDoneCell r₀.val ch₀.val := by
            intro h; simp only [gemmDoneCell, Addr.mk.injEq, Space.global.injEq] at h
            exact hrc ⟨Fin.ext h.1, Fin.ext h.2.2⟩
          rw [w.read_other _ _ _ _ hne, hi.gemmDoneVal r ch]
          have hiff : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
            exists_congr fun k => by dsimp [gh']; rw [if_neg (fun h' => hrc ⟨h'.1, h'.2.1⟩)]
          simp only [hiff]
      topkDoneVal := fun r ch => by
        rw [w.read_other _ _ _ _ (by simp [topkDoneCell, gemmDoneCell])]; exact hi.topkDoneVal r ch
      gemmVal := fun r t k ch lc h => by
        rw [w.read_other _ _ _ _ (by simp [gemmCell, gemmDoneCell])]
        exact hi.gemmVal r t k ch lc (by rwa [hPS_eq] at h)
      reduceVal := fun r t ch lc h => by
        rw [w.read_other _ _ _ _ (by simp [reduceCell, gemmDoneCell])]; exact hi.reduceVal r t ch lc h
      outVal := fun r t ch lc h => by
        rw [w.read_other _ _ _ _ (by simp [outCell, gemmDoneCell])]; exact hi.outVal r t ch lc h
      frame := fun q hnw => by
        rw [w.read_other _ _ _ _ (fun h => hnw (by rw [h]; exact .gemmDone r₀ ch₀))]; exact hi.frame q hnw }

private theorem hostInv_step_prodReset {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {mem' : DistState}
    {r₀ : Fin g.R} {ch₀ : Fin g.C} {k₀ : Fin g.K}
    (hi : HostInv g inp w init gh s)
    (hpst : gh.pSt r₀ ch₀ k₀ = .resetReady)
    (hrun : (prodResetSeg g r₀ ch₀ k₀).run s.mem = some mem') :
    ∃ gh', HostInv g inp w init gh' { s with
      mem := mem'
      history := s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅ {cntCell r₀.val ch₀.val}]
      pc := Function.update s.pc (prod g r₀ ch₀ k₀) none } := by
  cases Option.some.inj hrun
  have hnoDone : ¬ ∃ k, gh.pSt r₀ ch₀ k = .doneLast := by
    rintro ⟨k, hk⟩
    have heq := hi.prodUniqueLast r₀ ch₀ k k₀ (by simp [hk, ProdStage.isLast]) (by simp [hpst, ProdStage.isLast])
    subst heq; simp [hpst] at hk
  let gh' : Ghost g :=
    { gh with
      pSt := fun r ch k => if r = r₀ ∧ ch = ch₀ ∧ k = k₀ then .doneLast else gh.pSt r ch k
      iProdReset := fun r ch => if r = r₀ ∧ ch = ch₀ then s.history.length else gh.iProdReset r ch }
  have hcell := prodResetSeg_cell g r₀ ch₀ k₀ s.mem
  have hPS_eq : ∀ r ch k, (gh'.pSt r ch k).passedStore = (gh.pSt r ch k).passedStore := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedStore]
    · rfl
  have hPC_eq : ∀ r ch k, (gh'.pSt r ch k).passedCnt = (gh.pSt r ch k).passedCnt := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedCnt]
    · rfl
  have hIL_eq : ∀ r ch k, (gh'.pSt r ch k).isLast = (gh.pSt r ch k).isLast := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.isLast]
    · rfl
  have hPP_eq : ∀ r ch k, (gh'.pSt r ch k).passedPub = (gh.pSt r ch k).passedPub := fun r ch k => by
    dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl, rfl⟩; simp [hpst, ProdStage.passedPub]
    · rfl
  have htr : ({ s with
      mem := writeLocalMap s.mem (prod g r₀ ch₀ k₀) "gemm_counter" (fun o => if o = ch₀.val then some (.of .nat 0) else none),
      history := s.history ++ [Occurrence.segment (prod g r₀ ch₀ k₀) ∅ {cntCell r₀.val ch₀.val}],
      pc := Function.update s.pc (prod g r₀ ch₀ k₀) none } : Config (PC g)).trace = s.trace := by
    simp [Machine.trace, Occurrence.event?]
  refine ⟨gh', ?_⟩
  refine
    { pendingNil := hi.pendingNil
      otherNone := fun b hb => by
        dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_prod] at hb)]
        exact hi.otherNone b hb
      prodAt := fun r ch k => by
        dsimp [gh']; by_cases h : r = r₀ ∧ ch = ch₀ ∧ k = k₀
        · rcases h with ⟨rfl, rfl, rfl⟩; simp [ProdAt]
        · dsimp only; rw [if_neg h, Function.update_of_ne (fun heq => h (prod_inj heq))]; exact hi.prodAt r ch k
      consAt := fun r p => by
        dsimp only; rw [Function.update_of_ne (Ne.symm (prod_ne_cons r₀ ch₀ k₀ r p))]; exact hi.consAt r p
      histClass := histClass_append
        (fun i occ _ hget => occClass_mono (hi.histClass i occ hget)
          (fun r ch k h => ⟨by rw [hPS_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨by rw [hPC_eq]; exact h, rfl⟩)
          (fun r ch k h => ⟨by rw [hPP_eq]; exact h, rfl⟩)
          (fun r ch k h => by
            dsimp [gh']
            by_cases h1 : r = r₀ ∧ ch = ch₀ ∧ k = k₀
            · rcases h1 with ⟨rfl, rfl, rfl⟩; simp [hpst] at h
            · by_cases h2 : r = r₀ ∧ ch = ch₀
              · rcases h2 with ⟨rfl, rfl⟩; exact False.elim (hnoDone ⟨k, h⟩)
              · rw [if_neg h1, if_neg h2]; exact ⟨h, rfl⟩)
          (fun _ _ => le_refl _) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
          (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl))
        (by
          have h1 : gh'.iProdReset r₀ ch₀ = s.history.length := by simp [gh']
          rw [← h1]
          exact .prodReset r₀ ch₀ k₀ (by simp [gh']))
      prodUniqueLast := fun r ch k₁ k₂ h1 h2 =>
        hi.prodUniqueLast r ch k₁ k₂ (by rwa [hIL_eq] at h1) (by rwa [hIL_eq] at h2)
      prodLastAllArrived := fun r ch k h k' => by
        rw [hPC_eq]; exact hi.prodLastAllArrived r ch k (by rwa [hIL_eq] at h) k'
      prodAllArrivedHasLast := fun r ch hall => by
        obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch (fun k' => by rw [← hPC_eq]; exact hall k')
        exact ⟨k, by rw [hIL_eq]; exact hk⟩
      atProdStore := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdStore r ch k (by rwa [hPS_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdCnt := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdCnt r ch k (by rwa [hPC_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdPub := fun r ch k h => by
        obtain ⟨hlt, hg⟩ := hi.atProdPub r ch k (by rwa [hPP_eq] at h)
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdReset := fun r ch k h => by
        dsimp [gh'] at h ⊢
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          by_cases hk : k = k₀
          · subst hk; simp
          · rw [if_neg (fun h' => hk h'.2.2)] at h; exact False.elim (hnoDone ⟨k, h⟩)
        · rw [if_neg (fun h' => hrc ⟨h'.1, h'.2.1⟩)] at h
          rw [if_neg hrc]
          obtain ⟨hlt, hg⟩ := hi.atProdReset r ch k h
          exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsGemmWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsGemmWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsLocalRed := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsLocalRed r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPreArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPreArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPreWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPreWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPub := fun r ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPub r ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPoll := fun r ch peer h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPoll r ch peer h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsPostArr := fun r p ch h => by
        obtain ⟨hlt, hg, hba⟩ := hi.atConsPostArr r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg,
          by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hlt)]; exact hba⟩
      atConsPostWait := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsPostWait r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsAR := fun r p ch h => by
        obtain ⟨hlt, hg⟩ := hi.atConsAR r p ch h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      ltStoreToCnt := fun r ch k h => hi.ltStoreToCnt r ch k (by rwa [hPC_eq] at h)
      ltCntToLastCnt := fun r ch k₁ k₂ h1 h2 =>
        hi.ltCntToLastCnt r ch k₁ k₂ (by rwa [hPC_eq] at h1) (by rwa [hIL_eq] at h2)
      ltLastCntToPub := fun r ch k h => hi.ltLastCntToPub r ch k (by rwa [hPP_eq] at h)
      ltPubToReset := fun r ch k h => by
        dsimp [gh'] at h ⊢
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          by_cases hk : k = k₀
          · subst hk; simp only
            exact (hi.atProdPub r ch k (by simp [hpst, ProdStage.passedPub])).1
          · rw [if_neg (fun h' => hk h'.2.2)] at h; exact False.elim (hnoDone ⟨k, h⟩)
        · rw [if_neg (fun h' => hrc ⟨h'.1, h'.2.1⟩)] at h
          rw [if_neg hrc]; exact hi.ltPubToReset r ch k h
      gemmWaitNeedsPub := fun r p ch h =>
        let ⟨⟨k, hk⟩, hlt⟩ := hi.gemmWaitNeedsPub r p ch h
        ⟨⟨k, by rw [hPP_eq]; exact hk⟩, hlt⟩
      ltGemmWaitToLocalRed := hi.ltGemmWaitToLocalRed
      ltLocalRedToPreArr := hi.ltLocalRedToPreArr
      preWaitNeedsAllPreArr := hi.preWaitNeedsAllPreArr
      ltPreWaitToPub := hi.ltPreWaitToPub
      pollNeedsPeerPub := hi.pollNeedsPeerPub
      ltPollToPostArr := hi.ltPollToPostArr
      postWaitNeedsAllPostArr := hi.postWaitNeedsAllPostArr
      ltPostWaitToAR := hi.ltPostWaitToAR
      barCount := fun r => by rw [htr]; exact hi.barCount r
      barArrivalsEq := fun r p => by
        simp only [List.length_append, List.length_singleton]
        rw [barArrivalsIn_append_full, Occurrence.event?, Nat.add_zero]; exact hi.barArrivalsEq r p
      cntVal := fun r ch => by
        rw [hcell (cntCell r.val ch.val)]
        by_cases hrc : r = r₀ ∧ ch = ch₀
        · rcases hrc with ⟨rfl, rfl⟩
          rw [if_pos rfl, if_pos ⟨k₀, by simp [gh']⟩]
        · have hne : cntCell r.val ch.val ≠ cntCell r₀.val ch₀.val := by
            intro h; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at h
            exact hrc ⟨Fin.ext h.1, Fin.ext h.2.2⟩
          rw [if_neg hne, hi.cntVal r ch]
          have h1 : (∃ k, gh'.pSt r ch k = .doneLast) ↔ (∃ k, gh.pSt r ch k = .doneLast) :=
            exists_congr fun k => by dsimp [gh']; rw [if_neg (fun h' => hrc ⟨h'.1, h'.2.1⟩)]
          have h2 : (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true) =
              (Finset.univ.filter fun k : Fin g.K => (gh.pSt r ch k).passedCnt = true) := by
            ext k; simp [hPC_eq]
          simp only [h1, h2]
      gemmDoneVal := fun r ch => by
        rw [hcell (gemmDoneCell r.val ch.val), if_neg (by simp [gemmDoneCell, cntCell]), hi.gemmDoneVal r ch]
        have h1 : (∃ k, (gh'.pSt r ch k).passedPub = true) ↔ (∃ k, (gh.pSt r ch k).passedPub = true) :=
          exists_congr fun k => by rw [hPP_eq]
        simp only [h1]
      topkDoneVal := fun r ch => by
        rw [hcell (topkDoneCell r.val ch.val), if_neg (by simp [topkDoneCell, cntCell])]
        exact hi.topkDoneVal r ch
      gemmVal := fun r t k ch lc h => by
        rw [hcell (gemmCell g r.val t.val k.val ch.val lc.val), if_neg (by simp [gemmCell, cntCell])]
        exact hi.gemmVal r t k ch lc (by rwa [hPS_eq] at h)
      reduceVal := fun r t ch lc h => by
        rw [hcell (reduceCell g r.val t.val ch.val lc.val), if_neg (by simp [reduceCell, cntCell])]
        exact hi.reduceVal r t ch lc h
      outVal := fun r t ch lc h => by
        rw [hcell (outCell g r.val t.val ch.val lc.val), if_neg (by simp [outCell, cntCell])]
        exact hi.outVal r t ch lc h
      frame := fun q hnw => by
        rw [hcell q, if_neg (fun h => hnw (by rw [h]; exact .cnt r₀ ch₀))]; exact hi.frame q hnw }

/-! #### Consumer active step preservation helpers -/

/-- Generic helper for ALL 9 active consumer steps!
Every consumer step modifies ONLY `cSt r₀ p₀`, at most ONE history-index table of `gh`,
appends ONE occurrence `newOcc`, and updates `mem` (either identity, `consLocalReduceSeg`,
`consPublishEmit`, or `consAllReduceSeg`). -/
private theorem passed_lt_of_stage_eq {g : HostGeo} {ch ch₀ : Fin g.C}
    (hlt : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + b)
    (hb : b < chunkStride g) (ha : a ≥ 1) :
    ch.val ≤ ch₀.val := by
  by_contra hnot
  have h1 : ch₀.val + 1 ≤ ch.val := by omega
  have hm := Nat.mul_le_mul_right (chunkStride g) h1
  rw [Nat.add_mul, Nat.one_mul] at hm
  omega

/-- Helper: when `cSt r₀ p₀` advances from `st` to `st'` with `rank(st) ≤ rank(st')` and
ONLY ONE `passed*` predicate flips at `ch₀` (for `p₀`), all OTHER `passed*` predicates are
unchanged! Let's prove clean arithmetic lemmas for each of the 9 active consumer transitions. -/
private theorem chunk_eq_or_lt_of_le {g : HostGeo} {ch ch₀ : Fin g.C} {a b : Nat}
    (hle : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + b)
    (hba : b < chunkStride g) :
    ch.val < ch₀.val ∨ (ch = ch₀ ∧ a ≤ b) := by
  by_cases hlt : ch.val < ch₀.val
  · exact Or.inl hlt
  · by_cases heq : ch.val = ch₀.val
    · right; refine ⟨Fin.ext heq, ?_⟩; rw [heq] at hle; omega
    · have hgt : ch₀.val + 1 ≤ ch.val := by omega
      have hm := Nat.mul_le_mul_right (chunkStride g) hgt
      rw [Nat.add_mul, Nat.one_mul] at hm
      omega

private theorem le_of_chunk_lt {g : HostGeo} {ch ch₀ : Fin g.C} {a b : Nat}
    (hlt : ch.val < ch₀.val) (ha : a ≤ chunkStride g + b) :
    ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + b := by
  have h1 : ch.val + 1 ≤ ch₀.val := hlt
  have hm := Nat.mul_le_mul_right (chunkStride g) h1
  rw [Nat.add_mul, Nat.one_mul] at hm
  omega

/-- Master consumer-step builder discharging all producer, control, and `histClass` fields
automatically for any single-occurrence step of consumer CTA `(r₀, p₀)`. -/
private theorem filterMap_trace_append {P} (s : Config P) (occ : Occurrence) :
    List.filterMap Occurrence.event? (s.history ++ [occ]) =
      s.trace ++ match occ.event? with | some x => [x] | none => [] := by
  simp only [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
  cases h : occ.event? <;> simp

private theorem hostInv_cons_core {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh gh' : Ghost g} {s : Config (PC g)} {mem' : DistState}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {newOcc : Occurrence} {cur' : Option (Cursor (PC g))}
    (hi : HostInv g inp w init gh s)
    (hpSt : gh'.pSt = gh.pSt)
    (hiPS : gh'.iProdStore = gh.iProdStore)
    (hiPC : gh'.iProdCnt = gh.iProdCnt)
    (hiPP : gh'.iProdPub = gh.iProdPub)
    (hiPR : gh'.iProdReset = gh.iProdReset)
    (hcOther : ∀ r p, ¬ (r = r₀ ∧ p = p₀) → gh'.cSt r p = gh.cSt r p)
    (hAt' : ConsAt g r₀ p₀ cur' (gh'.cSt r₀ p₀))
    (hRankLe : (gh.cSt r₀ p₀).rank ≤ (gh'.cSt r₀ p₀).rank)
    (hIGW : ∀ r p ch, (gh.cSt r p).passedGemmWait ch → gh'.iConsGemmWait r p ch = gh.iConsGemmWait r p ch)
    (hILR : ∀ r p ch, (gh.cSt r p).passedLocalRed ch → gh'.iConsLocalRed r p ch = gh.iConsLocalRed r p ch)
    (hIPA : ∀ r p ch, (gh.cSt r p).passedPreArr ch → gh'.iConsPreArr r p ch = gh.iConsPreArr r p ch)
    (hIPW : ∀ r p ch, (gh.cSt r p).passedPreWait ch → gh'.iConsPreWait r p ch = gh.iConsPreWait r p ch)
    (hIPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch → gh'.iConsPub r ch = gh.iConsPub r ch)
    (hIPol : ∀ r ch peer, (gh.cSt r (pZero g)).passedPoll ch peer → gh'.iConsPoll r ch peer = gh.iConsPoll r ch peer)
    (hIPoA : ∀ r p ch, (gh.cSt r p).passedPostArr ch → gh'.iConsPostArr r p ch = gh.iConsPostArr r p ch)
    (hIPoW : ∀ r p ch, (gh.cSt r p).passedPostWait ch → gh'.iConsPostWait r p ch = gh.iConsPostWait r p ch)
    (hIAR : ∀ r p ch, (gh.cSt r p).passedAR ch → gh'.iConsAR r p ch = gh.iConsAR r p ch)
    (hNewOcc : OccClass g gh' s.history.length newOcc)
    (hatGW : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch →
      gh'.iConsGemmWait r p ch < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsGemmWait r p ch]? = some (.issued (cons g r p) (consGemmWaitEmit g r p ch)))
    (hatLR : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch →
      gh'.iConsLocalRed r p ch < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsLocalRed r p ch]? = some (.segment (cons g r p)
        (consLocalReduceReads g repCfg r p ch) (consLocalReduceWrites g repCfg r p ch)))
    (hatPA : ∀ r p ch, (gh'.cSt r p).passedPreArr ch →
      gh'.iConsPreArr r p ch < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsPreArr r p ch]? = some (.issued (cons g r p) (consBarArriveEmit g r p)) ∧
      barArrivalsIn g (s.history ++ [newOcc]) (gh'.iConsPreArr r p ch + 1) r (cons g r p) = 2 * ch.val + 1)
    (hatPW : ∀ r p ch, (gh'.cSt r p).passedPreWait ch →
      gh'.iConsPreWait r p ch < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsPreWait r p ch]? = some (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 1) * g.P))))
    (hatPub : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch →
      gh'.iConsPub r ch < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsPub r ch]? = some (.issued (cons g r (pZero g)) (consPublishEmit g r ch)))
    (hatPol : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer →
      gh'.iConsPoll r ch peer < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsPoll r ch peer]? = some (.issued (cons g r (pZero g)) (consPollEmit g r ch peer)))
    (hatPoA : ∀ r p ch, (gh'.cSt r p).passedPostArr ch →
      gh'.iConsPostArr r p ch < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsPostArr r p ch]? = some (.issued (cons g r p) (consBarArriveEmit g r p)) ∧
      barArrivalsIn g (s.history ++ [newOcc]) (gh'.iConsPostArr r p ch + 1) r (cons g r p) = 2 * ch.val + 2)
    (hatPoW : ∀ r p ch, (gh'.cSt r p).passedPostWait ch →
      gh'.iConsPostWait r p ch < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsPostWait r p ch]? = some (.issued (cons g r p) (consBarWaitEmit g r p ((2 * ch.val + 2) * g.P))))
    (hatAR : ∀ r p ch, (gh'.cSt r p).passedAR ch →
      gh'.iConsAR r p ch < (s.history ++ [newOcc]).length ∧
      (s.history ++ [newOcc])[gh'.iConsAR r p ch]? = some (.segment (cons g r p)
        (consAllReduceReads g repCfg p ch) (consAllReduceWrites g repCfg r p ch)))
    (hGWPub : ∀ r p ch, (gh'.cSt r p).passedGemmWait ch →
      (∃ k, (gh'.pSt r ch k).passedPub = true) ∧ gh'.iProdPub r ch < gh'.iConsGemmWait r p ch)
    (hGWLR : ∀ r p ch, (gh'.cSt r p).passedLocalRed ch → gh'.iConsGemmWait r p ch < gh'.iConsLocalRed r p ch)
    (hLRPA : ∀ r p ch, (gh'.cSt r p).passedPreArr ch → gh'.iConsLocalRed r p ch < gh'.iConsPreArr r p ch)
    (hPWPA : ∀ r p ch, (gh'.cSt r p).passedPreWait ch →
      ∀ p' : Fin g.P, (gh'.cSt r p').passedPreArr ch ∧ gh'.iConsPreArr r p' ch < gh'.iConsPreWait r p ch)
    (hPWPub : ∀ r ch, (gh'.cSt r (pZero g)).passedPub ch → gh'.iConsPreWait r (pZero g) ch < gh'.iConsPub r ch)
    (hPolPub : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPoll ch peer →
      (gh'.cSt peer (pZero g)).passedPub ch ∧ gh'.iConsPub peer ch < gh'.iConsPoll r ch peer)
    (hPolPoA : ∀ r ch peer, (gh'.cSt r (pZero g)).passedPostArr ch → gh'.iConsPoll r ch peer < gh'.iConsPostArr r (pZero g) ch)
    (hPoWPoA : ∀ r p ch, (gh'.cSt r p).passedPostWait ch →
      ∀ p' : Fin g.P, (gh'.cSt r p').passedPostArr ch ∧ gh'.iConsPostArr r p' ch < gh'.iConsPostWait r p ch)
    (hPoWAR : ∀ r p ch, (gh'.cSt r p).passedAR ch → gh'.iConsPostWait r p ch < gh'.iConsAR r p ch)
    (hBarCount : ∀ r : Fin g.R,
      Counter.value (repHostConfigLaunch g inp w).initialCount
        ((s.history ++ [newOcc]).filterMap Occurrence.event?) (gridBar r) =
        ∑ p : Fin g.P, (gh'.cSt r p).barArrivals)
    (hBarArr : ∀ r p,
      barArrivalsIn g (s.history ++ [newOcc]) (s.history ++ [newOcc]).length r (cons g r p) =
        (gh'.cSt r p).barArrivals)
    (hCnt : ∀ r ch, mem'.cell (cntCell r.val ch.val) =
      if ∃ k, gh'.pSt r ch k = .doneLast then .of .nat 0
      else .of .nat (Finset.univ.filter fun k : Fin g.K => (gh'.pSt r ch k).passedCnt = true).card)
    (hGD : ∀ r ch, mem'.cell (gemmDoneCell r.val ch.val) =
      if ∃ k, (gh'.pSt r ch k).passedPub = true then .of .nat 1 else .of .nat 0)
    (hTD : ∀ r ch, mem'.cell (topkDoneCell r.val ch.val) =
      if (gh'.cSt r (pZero g)).passedPub ch then .of .nat 1 else .of .nat 0)
    (hGemm : ∀ r t k ch lc, (gh'.pSt r ch k).passedStore = true →
      mem'.cell (gemmCell g r.val t.val k.val ch.val lc.val) = MemCell.real (inp r t k ch lc))
    (hRed : ∀ r t ch lc, (gh'.cSt r (ownerCTAOfTok g t)).passedLocalRed ch →
      mem'.cell (reduceCell g r.val t.val ch.val lc.val) = MemCell.real (∑ k : Fin g.K, inp r t k ch lc))
    (hOut : ∀ r t ch lc, (gh'.cSt r (ownerCTAOfTok g t)).passedAR ch →
      mem'.cell (outCell g r.val t.val ch.val lc.val) = MemCell.real (∑ peer : Fin g.R, ∑ k : Fin g.K, inp peer t k ch lc))
    (hFrame : ∀ q, ¬ WrittenByHostConfig g q → mem'.cell q = init.cell q) :
    HostInv g inp w init gh' {
      mem := mem'
      history := s.history ++ [newOcc]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ p₀) cur' } := by
  have hCR : ∀ r p, (gh.cSt r p).rank ≤ (gh'.cSt r p).rank := fun r p => by
    by_cases h : r = r₀ ∧ p = p₀
    · rcases h with ⟨rfl, rfl⟩; exact hRankLe
    · rw [hcOther r p h]
  refine
    { pendingNil := hi.pendingNil
      otherNone := fun b hb => by
        dsimp only; rw [Function.update_of_ne (fun h => by subst h; simp [decodeAgent_cons] at hb)]
        exact hi.otherNone b hb
      prodAt := fun r ch k => by
        dsimp only; rw [hpSt, Function.update_of_ne (prod_ne_cons r ch k r₀ p₀)]; exact hi.prodAt r ch k
      consAt := fun r p => by
        by_cases h : r = r₀ ∧ p = p₀
        · rcases h with ⟨rfl, rfl⟩; simp [hAt']
        · dsimp only; rw [hcOther r p h, Function.update_of_ne (fun heq => h (cons_inj heq))]; exact hi.consAt r p
      histClass := histClass_append
        (fun i occ _ hget => occClass_mono (hi.histClass i occ hget)
          (fun _ _ _ h => ⟨by rw [hpSt]; exact h, by rw [hiPS]⟩)
          (fun _ _ _ h => ⟨by rw [hpSt]; exact h, by rw [hiPC]⟩)
          (fun _ _ _ h => ⟨by rw [hpSt]; exact h, by rw [hiPP]⟩)
          (fun _ _ _ h => ⟨by rw [hpSt]; exact h, by rw [hiPR]⟩)
          hCR hIGW hILR hIPA hIPW hIPub hIPol hIPoA hIPoW hIAR)
        hNewOcc
      prodUniqueLast := by rw [hpSt]; exact hi.prodUniqueLast
      prodLastAllArrived := by rw [hpSt]; exact hi.prodLastAllArrived
      prodAllArrivedHasLast := by rw [hpSt]; exact hi.prodAllArrivedHasLast
      atProdStore := fun r ch k h => by
        rw [hpSt] at h; rw [hiPS]
        obtain ⟨hlt, hg⟩ := hi.atProdStore r ch k h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdCnt := fun r ch k h => by
        rw [hpSt] at h; rw [hiPC]
        obtain ⟨hlt, hg⟩ := hi.atProdCnt r ch k h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdPub := fun r ch k h => by
        rw [hpSt] at h; rw [hiPP]
        obtain ⟨hlt, hg⟩ := hi.atProdPub r ch k h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atProdReset := fun r ch k h => by
        rw [hpSt] at h; rw [hiPR]
        obtain ⟨hlt, hg⟩ := hi.atProdReset r ch k h
        exact ⟨by simp only [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hlt, by rw [List.getElem?_append_left hlt]; exact hg⟩
      atConsGemmWait := hatGW
      atConsLocalRed := hatLR
      atConsPreArr := hatPA
      atConsPreWait := hatPW
      atConsPub := hatPub
      atConsPoll := hatPol
      atConsPostArr := hatPoA
      atConsPostWait := hatPoW
      atConsAR := hatAR
      ltStoreToCnt := by rw [hpSt, hiPS, hiPC]; exact hi.ltStoreToCnt
      ltCntToLastCnt := by rw [hpSt, hiPC]; exact hi.ltCntToLastCnt
      ltLastCntToPub := by rw [hpSt, hiPC, hiPP]; exact hi.ltLastCntToPub
      ltPubToReset := by rw [hpSt, hiPP, hiPR]; exact hi.ltPubToReset
      gemmWaitNeedsPub := hGWPub
      ltGemmWaitToLocalRed := hGWLR
      ltLocalRedToPreArr := hLRPA
      preWaitNeedsAllPreArr := hPWPA
      ltPreWaitToPub := hPWPub
      pollNeedsPeerPub := hPolPub
      ltPollToPostArr := hPolPoA
      postWaitNeedsAllPostArr := hPoWPoA
      ltPostWaitToAR := hPoWAR
      barCount := hBarCount
      barArrivalsEq := hBarArr
      cntVal := hCnt
      gemmDoneVal := hGD
      topkDoneVal := hTD
      gemmVal := hGemm
      reduceVal := hRed
      outVal := hOut
      frame := hFrame }

/-- Local tactic-like helper: lift an unchanged `atCons*` field across appending `newOcc`. -/
private theorem lift_at {h : History} {newOcc : Occurrence} {idx : Nat} {target : Occurrence}
    (hold : idx < h.length ∧ h[idx]? = some target) :
    idx < (h ++ [newOcc]).length ∧ (h ++ [newOcc])[idx]? = some target :=
  ⟨by simp; omega, by rw [List.getElem?_append_left hold.1]; exact hold.2⟩

private theorem lift_at_bar {g : HostGeo} {h : History} {newOcc : Occurrence}
    {idx : Nat} {target : Occurrence} {r : Fin g.R} {a : Agent} {cnt : Nat}
    (hold : idx < h.length ∧ h[idx]? = some target ∧ barArrivalsIn g h (idx + 1) r a = cnt) :
    idx < (h ++ [newOcc]).length ∧ (h ++ [newOcc])[idx]? = some target ∧
    barArrivalsIn g (h ++ [newOcc]) (idx + 1) r a = cnt :=
  ⟨by simp; omega, by rw [List.getElem?_append_left hold.1]; exact hold.2.1,
   by rw [barArrivalsIn_append_prefix (Nat.succ_le_of_lt hold.1)]; exact hold.2.2⟩

/-! #### The 9 active consumer step preservation lemmas -/

private theorem hostInv_step_consGemmWait {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ p₀ = .gemmWait ch₀)
    (hwait : s.toMachine.count? (repHostConfigLaunch g inp w).initialCount
      (.word (gemmDoneCell r₀.val ch₀.val)) = some 1) :
    ∃ gh', HostInv g inp w init gh' {
      mem := s.mem
      history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consGemmWaitEmit g r₀ p₀ ch₀)]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ p₀) (some (.ready (.consLocalReduce ch₀))) } := by
  have hpub : ∃ k, (gh.pSt r₀ ch₀ k).passedPub = true := by
    have hgd := hi.gemmDoneVal r₀ ch₀
    by_contra hno
    rw [if_neg hno] at hgd
    simp only [Machine.count?] at hwait; rw [hgd] at hwait; simp [MemCell.readAs, MemCell.of] at hwait
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = p₀ then .localRed ch₀ else gh.cSt r p
      iConsGemmWait := fun r p ch =>
        if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsGemmWait r p ch }
  have hGW_old : ∀ ch, (ConsStage.localRed ch₀).passedGemmWait ch →
      ch = ch₀ ∨ (gh.cSt r₀ p₀).passedGemmWait ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedGemmWait, ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact Or.inr (le_of_chunk_lt hlt (by simp [chunkStride]; try omega))
    · exact Or.inl rfl
  have hLR_old : ∀ ch, (ConsStage.localRed ch₀).passedLocalRed ch → (gh.cSt r₀ p₀).passedLocalRed ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedLocalRed, ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  have hother_old : ∀ {a : Nat} (ha : 3 ≤ a) (haS : a ≤ chunkStride g + 1) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.localRed ch₀).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun ha haS ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt haS
    · omega
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp [gh', ConsAt])
    (by rw [hcst]; simp [gh', ConsStage.rank])
    (fun r p ch h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl, rfl⟩; rw [hcst] at h
        simp [ConsStage.passedGemmWait, ConsStage.rank] at h
      · rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (by
      have h1 : gh'.iConsGemmWait r₀ p₀ ch₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consGemmWait r₀ p₀ ch₀ (by simp [gh', ConsStage.passedGemmWait, ConsStage.rank]))
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩
        rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hGW_old ch h with rfl | hold
        · simp
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedGemmWait, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]
          exact lift_at (hi.atConsGemmWait r p ch hold)
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact lift_at (hi.atConsGemmWait r p ch h))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hLR_old ch h
        · exact h
      exact lift_at (hi.atConsLocalRed r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPreArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPreWait r p ch h'))
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPub r ch h'))
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]
          exact hother_old (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h
        · exact h
      exact lift_at (hi.atConsPoll r ch peer h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPostArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPostWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsAR r p ch h'))
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hGW_old ch h with rfl | hold
        · simp only
          obtain ⟨k, hk⟩ := hpub
          exact ⟨⟨k, hk⟩, (hi.atProdPub r ch k hk).1⟩
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedGemmWait, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]; exact hi.gemmWaitNeedsPub r p ch hold
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact hi.gemmWaitNeedsPub r p ch h)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hLR_old ch h
        · exact h
      have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
        rintro ⟨rfl, rfl, rfl⟩; rw [hcst] at h'; simp [ConsStage.passedLocalRed, ConsStage.rank] at h'
      dsimp [gh']; rw [if_neg hne]; exact hi.ltGemmWaitToLocalRed r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltLocalRedToPreArr r p ch h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPreWaitToPub r ch h')
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]
          exact hother_old (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h1
                  exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPollToPostArr r ch peer h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPostWaitToAR r p ch h')
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?]
      rw [counterValue_append_none _ _ _ _ (by simp [consGemmWaitEmit, Event.bump?]), hi.barCount r]
      refine Finset.sum_congr rfl fun p _ => ?_
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; simp [hcst, ConsStage.barArrivals]
      · rfl)
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full]
      simp [Occurrence.event?, consGemmWaitEmit, Event.bump?]; rw [hi.barArrivalsEq r p]
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; simp [hcst, ConsStage.barArrivals]
      · rfl)
    hi.cntVal hi.gemmDoneVal
    (fun r ch => by
      rw [hi.topkDoneVal r ch]
      have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
        constructor
        · intro h; dsimp [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h
            exact Nat.le_trans h (by rw [hcst]; simp [ConsStage.rank])
          · exact h
        · intro h; dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
          · exact h
      by_cases hp : (gh.cSt r (pZero g)).passedPub ch
      · rw [if_pos hp, if_pos (hiff.mp hp)]
      · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    hi.gemmVal
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hLR_old ch h
        · exact h
      exact hi.reduceVal r t ch lc h')
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.outVal r t ch lc h')
    hi.frame⟩

private theorem hostInv_step_consLocalReduce {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {mem' : DistState}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ p₀ = .localRed ch₀)
    (hrun : (consLocalReduceSeg g repCfg r₀ p₀ ch₀).run s.mem = some mem') :
    ∃ gh', HostInv g inp w init gh' {
      mem := mem'
      history := s.history ++ [Occurrence.segment (cons g r₀ p₀)
        (consLocalReduceReads g repCfg r₀ p₀ ch₀) (consLocalReduceWrites g repCfg r₀ p₀ ch₀)]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ p₀) (some (.waiting (consBarArriveEmit g r₀ p₀) [] fun _ => .consPreWait ch₀)) } := by
  cases Option.some.inj hrun
  have hgw0 : (gh.cSt r₀ p₀).passedGemmWait ch₀ := by
    rw [hcst]; simp [ConsStage.passedGemmWait, ConsStage.rank]
  have hallProdStore : ∀ k : Fin g.K, (gh.pSt r₀ ch₀ k).passedStore = true := by
    obtain ⟨⟨k_last, hpub⟩, _⟩ := hi.gemmWaitNeedsPub r₀ p₀ ch₀ hgw0
    have hlast : (gh.pSt r₀ ch₀ k_last).isLast = true := by
      cases h : gh.pSt r₀ ch₀ k_last <;> simp [h, ProdStage.passedPub, ProdStage.isLast] at hpub ⊢
    intro k
    have hcnt := hi.prodLastAllArrived r₀ ch₀ k_last hlast k
    cases h : gh.pSt r₀ ch₀ k <;> simp [h, ProdStage.passedCnt, ProdStage.passedStore] at hcnt ⊢
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = p₀ then .preArr ch₀ else gh.cSt r p
      iConsLocalRed := fun r p ch =>
        if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsLocalRed r p ch }
  have hcell := consLocalReduceSeg_cell g repCfg r₀ p₀ ch₀ s.mem
  have hLR_old : ∀ ch, (ConsStage.preArr ch₀).passedLocalRed ch →
      ch = ch₀ ∨ (gh.cSt r₀ p₀).passedLocalRed ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedLocalRed, ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact Or.inr (le_of_chunk_lt hlt (by simp [chunkStride]; try omega))
    · exact Or.inl rfl
  have hGW_old : ∀ ch, (ConsStage.preArr ch₀).passedGemmWait ch → (gh.cSt r₀ p₀).passedGemmWait ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedGemmWait, ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  have hother_old : ∀ {a : Nat} (ha : 4 ≤ a) (haS : a ≤ chunkStride g + 2) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.preArr ch₀).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun ha haS ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt haS
    · omega
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp [gh', ConsAt])
    (by rw [hcst]; simp [gh', ConsStage.rank])
    (fun _ _ _ _ => rfl)
    (fun r p ch h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl, rfl⟩; rw [hcst] at h
        simp [ConsStage.passedLocalRed, ConsStage.rank] at h
      · rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (by
      have h1 : gh'.iConsLocalRed r₀ p₀ ch₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consLocalRed r₀ p₀ ch₀ (by simp [gh', ConsStage.passedLocalRed, ConsStage.rank]))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hGW_old ch h
        · exact h
      exact lift_at (hi.atConsGemmWait r p ch h'))
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hLR_old ch h with rfl | hold
        · simp
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedLocalRed, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]; exact lift_at (hi.atConsLocalRed r p ch hold)
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact lift_at (hi.atConsLocalRed r p ch h))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPreArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPreWait r p ch h'))
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPub r ch h'))
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]
          exact hother_old (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h
        · exact h
      exact lift_at (hi.atConsPoll r ch peer h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPostArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPostWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsAR r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hGW_old ch h
        · exact h
      exact hi.gemmWaitNeedsPub r p ch h')
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hLR_old ch h with rfl | hold
        · simp only; exact (hi.atConsGemmWait r p ch hgw0).1
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedLocalRed, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]; exact hi.ltGemmWaitToLocalRed r p ch hold
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact hi.ltGemmWaitToLocalRed r p ch h)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
        rintro ⟨rfl, rfl, rfl⟩; rw [hcst] at h'; simp [ConsStage.passedPreArr, ConsStage.rank] at h'
      dsimp [gh']; rw [if_neg hne]; exact hi.ltLocalRedToPreArr r p ch h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPreWaitToPub r ch h')
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]
          exact hother_old (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h1
                  exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPollToPostArr r ch peer h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPostWaitToAR r p ch h')
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?, List.append_nil]
      rw [hi.barCount r]
      refine Finset.sum_congr rfl fun p _ => ?_
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; simp [hcst, ConsStage.barArrivals]
      · rfl)
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full, Occurrence.event?, Nat.add_zero, hi.barArrivalsEq r p]
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; simp [hcst, ConsStage.barArrivals]
      · rfl)
    (fun r ch => by rw [hcell (cntCell r.val ch.val), if_neg (by simp [cntCell])]; exact hi.cntVal r ch)
    (fun r ch => by rw [hcell (gemmDoneCell r.val ch.val), if_neg (by simp [gemmDoneCell])]; exact hi.gemmDoneVal r ch)
    (fun r ch => by
      rw [hcell (topkDoneCell r.val ch.val), if_neg (by simp [topkDoneCell])]
      rw [hi.topkDoneVal r ch]
      have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
        constructor
        · intro h; dsimp [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h
            exact Nat.le_trans h (by rw [hcst]; simp [ConsStage.rank])
          · exact h
        · intro h; dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
          · exact h
      by_cases hp : (gh.cSt r (pZero g)).passedPub ch
      · rw [if_pos hp, if_pos (hiff.mp hp)]
      · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    (fun r t k ch lc h => by
      rw [hcell (gemmCell g r.val t.val k.val ch.val lc.val), if_neg (by simp [gemmCell])]
      exact hi.gemmVal r t k ch lc h)
    (fun r t ch lc h => by
      rw [hcell (reduceCell g r.val t.val ch.val lc.val)]
      by_cases heq : r = r₀ ∧ ownerCTAOfTok g t = p₀ ∧ ch = ch₀
      · rcases heq with ⟨rfl, hown, rfl⟩
        simp only [reduceCell, and_self, ↓reduceIte]
        have hdiv : tokColOff g t.val ch.val lc.val / g.N = t.val := by
          unfold tokColOff
          rw [Nat.mul_comm t.val g.N, Nat.mul_add_div g.N_pos, Nat.div_eq_of_lt (col_lt_N g ch lc), Nat.add_zero]
        have hmod : tokColOff g t.val ch.val lc.val % g.N = ch.val * g.BN + lc.val := by
          unfold tokColOff
          rw [Nat.mul_comm t.val g.N, Nat.mul_add_mod, Nat.mod_eq_of_lt (col_lt_N g ch lc)]
        have hrow : rowOwnedByCTABool g repCfg p₀ t.val = true :=
          (rowOwnedByCTABool_eq_true_iff g repCfg p₀ t.val).mpr ((rowOwnedByCTA_rep_iff g p₀ t.val).mpr ⟨t, rfl, hown⟩)
        have hcol : colActiveInChunkBool g repCfg ch (ch.val * g.BN + lc.val) = true :=
          (colActiveInChunkBool_eq_true_iff g repCfg ch _).mpr ((colActiveInChunk_rep_iff g ch _).mpr ⟨lc, rfl⟩)
        unfold consLocalReduceVal?
        simp only [hdiv, hmod, hrow, hcol, Bool.and_self, ↓reduceIte]
        congr 1
        refine Finset.sum_congr rfl fun k _ => ?_
        exact readReal_real s.mem (gemmCell g r.val t.val k.val ch.val lc.val) _
          (hi.gemmVal r t k ch lc (hallProdStore k))
      · have hold : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
          dsimp [gh'] at h; split_ifs at h with h1
          · rcases h1 with ⟨rfl, hown⟩
            rcases hLR_old ch h with rfl | h2
            · exact False.elim (heq ⟨rfl, hown, rfl⟩)
            · rwa [hown]
          · exact h
        simp only [reduceCell, Space.global.injEq, and_true]
        split_ifs with hr
        · cases hv : consLocalReduceVal? g repCfg r₀ p₀ ch₀ s.mem (tokColOff g t.val ch.val lc.val) with
          | none => exact hi.reduceVal r t ch lc hold
          | some _ =>
            obtain ⟨row, col, hrow, hcol, hoff⟩ :=
              (consLocalReduceVal?_isSome_iff g repCfg r₀ p₀ ch₀ s.mem _).mp (by rw [hv]; rfl)
            obtain ⟨t', rfl, hown'⟩ := (rowOwnedByCTA_rep_iff g p₀ row).mp hrow
            obtain ⟨lc', rfl⟩ := (colActiveInChunk_rep_iff g ch₀ col).mp hcol
            obtain ⟨ht, hch, _⟩ := tokColOff_inj hoff
            have ht' : t = t' := Fin.ext ht
            exact False.elim (heq ⟨Fin.ext hr, ht' ▸ hown', hch⟩)
        · exact hi.reduceVal r t ch lc hold)
    (fun r t ch lc h => by
      rw [hcell (outCell g r.val t.val ch.val lc.val), if_neg (by simp [outCell])]
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hother_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.outVal r t ch lc h')
    (fun q hnw => by
      rw [hcell q]
      split_ifs with hcond
      · cases hv : consLocalReduceVal? g repCfg r₀ p₀ ch₀ s.mem q.offset with
        | none => exact hi.frame q hnw
        | some _ =>
          obtain ⟨row, col, hrow, hcol, hoff⟩ :=
            (consLocalReduceVal?_isSome_iff g repCfg r₀ p₀ ch₀ s.mem q.offset).mp (by simp [hv])
          obtain ⟨t, rfl, _⟩ := (rowOwnedByCTA_rep_iff g p₀ row).mp hrow
          obtain ⟨lc, rfl⟩ := (colActiveInChunk_rep_iff g ch₀ col).mp hcol
          have hq : q = reduceCell g r₀.val t.val ch₀.val lc.val := by
            cases q; cases hcond.1; cases hcond.2; cases hoff; rfl
          exact False.elim (hnw (hq ▸ .reduce r₀ t ch₀ lc))
      · exact hi.frame q hnw)⟩

private theorem hostInv_step_consPreArr {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ p₀ = .preArr ch₀) :
    ∃ gh', HostInv g inp w init gh' {
      mem := s.mem
      history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ p₀) (some (.ready (.consPreWait ch₀))) } := by
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = p₀ then .preWaitReady ch₀ else gh.cSt r p
      iConsPreArr := fun r p ch =>
        if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsPreArr r p ch }
  have hPA_old : ∀ ch, (ConsStage.preWaitReady ch₀).passedPreArr ch →
      ch = ch₀ ∨ (gh.cSt r₀ p₀).passedPreArr ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedPreArr, ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact Or.inr (le_of_chunk_lt hlt (by simp [chunkStride]; try omega))
    · exact Or.inl rfl
  have hle_old : ∀ {a : Nat} (ha : a ≤ 3) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.preWaitReady ch₀).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun ha ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  have hgt_old : ∀ {a : Nat} (ha : 5 ≤ a) (haS : a ≤ chunkStride g + 3) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.preWaitReady ch₀).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun ha haS ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt haS
    · omega
  have hbaNew : barArrivalsIn g (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)])
      (s.history.length + 1) r₀ (cons g r₀ p₀) = 2 * ch₀.val + 1 := by
    rw [barArrivalsIn_append_full]
    simp only [Occurrence.event?, consBarArriveEmit, Event.bump?, and_self, decide_true, ↓reduceIte,
      hi.barArrivalsEq r₀ p₀, hcst, ConsStage.barArrivals]
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp [gh', ConsAt])
    (by rw [hcst]; simp [gh', ConsStage.rank])
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun r p ch h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl, rfl⟩; rw [hcst] at h
        simp [ConsStage.passedPreArr, ConsStage.rank] at h
      · rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (by
      have h1 : gh'.iConsPreArr r₀ p₀ ch₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consPreArr r₀ p₀ ch₀ (by simp [gh', ConsStage.passedPreArr, ConsStage.rank]))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsGemmWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsLocalRed r p ch h'))
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPA_old ch h with rfl | hold
        · exact ⟨by simp, by simp, by simp [hbaNew]⟩
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPreArr, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]
          exact lift_at_bar (hi.atConsPreArr r p ch hold)
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact lift_at_bar (hi.atConsPreArr r p ch h))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPreWait r p ch h'))
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPub r ch h'))
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]
          exact hgt_old (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h
        · exact h
      exact lift_at (hi.atConsPoll r ch peer h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPostArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPostWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsAR r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.gemmWaitNeedsPub r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltGemmWaitToLocalRed r p ch h')
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPA_old ch h with rfl | hold
        · simp only
          exact (hi.atConsLocalRed r p ch (by rw [hcst]; simp [ConsStage.passedLocalRed, ConsStage.rank])).1
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPreArr, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]; exact hi.ltLocalRedToPreArr r p ch hold
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact hi.ltLocalRedToPreArr r p ch h)
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
      have hne : ¬ (r = r₀ ∧ p' = p₀ ∧ ch = ch₀) := by
        rintro ⟨rfl, rfl, rfl⟩; rw [hcst] at h1; simp [ConsStage.passedPreArr, ConsStage.rank] at h1
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1,
             by dsimp [gh']; rw [if_neg hne]; exact h2⟩)
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPreWaitToPub r ch h')
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]
          exact hgt_old (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h1
                  exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPollToPostArr r ch peer h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPostWaitToAR r p ch h')
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?]
      change Counter.value _ (s.trace ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)]) _ = _
      rw [counterValue_append_bar _ _ r₀ p₀ r, hi.barCount r]
      by_cases hr : r = r₀
      · subst hr; simp only [↓reduceIte]
        have hfun : (fun p : Fin g.P => (gh'.cSt r p).barArrivals) =
            (fun p : Fin g.P => if p = p₀ then (gh.cSt r p₀).barArrivals + 1 else (gh.cSt r p).barArrivals) := by
          funext p; dsimp [gh']; by_cases hp : p = p₀
          · subst hp; simp [hcst, ConsStage.barArrivals]
          · simp [hp]
        rw [show (∑ p : Fin g.P, (gh'.cSt r p).barArrivals) =
              ∑ p : Fin g.P, (if p = p₀ then (gh.cSt r p₀).barArrivals + 1 else (gh.cSt r p).barArrivals) from
            Finset.sum_congr rfl fun p _ => congrFun hfun p,
          sum_update_add_one (fun p => (gh.cSt r p).barArrivals) p₀]
      · simp only [hr, ↓reduceIte, Nat.add_zero]
        refine Finset.sum_congr rfl fun p _ => ?_; dsimp [gh']; simp [hr])
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full]
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩
        simp [Occurrence.event?, consBarArriveEmit, Event.bump?, hi.barArrivalsEq r p, gh', hcst, ConsStage.barArrivals]
      · have hne : cons g r₀ p₀ ≠ cons g r p := fun h => heq ⟨(cons_inj h).1.symm, (cons_inj h).2.symm⟩
        simp only [Occurrence.event?, consBarArriveEmit, Event.bump?, hne, false_and, decide_false,
          Bool.false_eq_true, ↓reduceIte, Nat.add_zero, hi.barArrivalsEq r p, gh', if_neg heq])
    hi.cntVal hi.gemmDoneVal
    (fun r ch => by
      rw [hi.topkDoneVal r ch]
      have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
        constructor
        · intro h; dsimp [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h
            exact Nat.le_trans h (by rw [hcst]; simp [ConsStage.rank])
          · exact h
        · intro h; dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
          · exact h
      by_cases hp : (gh.cSt r (pZero g)).passedPub ch
      · rw [if_pos hp, if_pos (hiff.mp hp)]
      · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    hi.gemmVal
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hle_old (by omega) ch h
        · exact h
      exact hi.reduceVal r t ch lc h')
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.outVal r t ch lc h')
    hi.frame⟩

private theorem hostInv_step_consPreWait {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ p₀ = .preWait ch₀)
    (hge : (2 * ch₀.val + 1) * g.P ≤
      Counter.value (repHostConfigLaunch g inp w).initialCount s.trace (gridBar r₀)) :
    ∃ gh', HostInv g inp w init gh' {
      mem := s.mem
      history := s.history ++ [Occurrence.issued (cons g r₀ p₀)
        (consBarWaitEmit g r₀ p₀ ((2 * ch₀.val + 1) * g.P))]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ p₀)
        (some (.ready (if p₀ = pZero g then .consPublish ch₀ else .consPostArrive ch₀))) } := by
  have hallPre : ∀ p' : Fin g.P, (gh.cSt r₀ p').passedPreArr ch₀ := preWait_all_arrived hi r₀ ch₀ hge
  let st' : ConsStage g := if p₀ = pZero g then .pubReady ch₀ else .postArrReady ch₀
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = p₀ then st' else gh.cSt r p
      iConsPreWait := fun r p ch =>
        if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsPreWait r p ch }
  have hAt' : ConsAt g r₀ p₀
      (some (.ready (if p₀ = pZero g then .consPublish ch₀ else .consPostArrive ch₀))) st' := by
    by_cases hp0 : p₀ = pZero g <;> simp [st', hp0, ConsAt]
  have hst'_rank_le : st'.rank ≤ ch₀.val * chunkStride g + (8 + 2 * g.R) := by
    by_cases hp0 : p₀ = pZero g <;> (simp [st', hp0, ConsStage.rank]; try omega)
  have hRankLe : (gh.cSt r₀ p₀).rank ≤ st'.rank := by
    rw [hcst]; by_cases hp0 : p₀ = pZero g <;> (simp [st', hp0, ConsStage.rank]; try omega)
  have hPW_old : ∀ ch, st'.passedPreWait ch → ch = ch₀ ∨ (gh.cSt r₀ p₀).passedPreWait ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedPreWait, ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + 6 ≤ ch₀.val * chunkStride g + (8 + 2 * g.R) := Nat.le_trans h hst'_rank_le
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact Or.inr (le_of_chunk_lt hlt (by simp [chunkStride]; try omega))
    · exact Or.inl rfl
  have hle_old : ∀ {a : Nat} (ha : a ≤ 5) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ st'.rank → ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun {a} ha ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (8 + 2 * g.R) := Nat.le_trans h hst'_rank_le
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  have hgt_old : ∀ {a : Nat} (ha : 10 + 2 * g.R ≤ a) (haS : a ≤ chunkStride g + 5) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ st'.rank → ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun {a} ha haS ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (8 + 2 * g.R) := Nat.le_trans h hst'_rank_le
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt haS
    · omega
  have hPub0_old : p₀ = pZero g → ∀ ch, st'.passedPub ch → (gh.cSt r₀ p₀).passedPub ch := fun hp0 ch h => by
    rw [hcst]; simp only [st', hp0, ↓reduceIte, ConsStage.passedPub, ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  have hPol0_old : p₀ = pZero g → ∀ ch peer, st'.passedPoll ch peer → (gh.cSt r₀ p₀).passedPoll ch peer := fun hp0 ch peer h => by
    rw [hcst]; simp only [st', hp0, ↓reduceIte, ConsStage.passedPoll, ConsStage.rank] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt (by have := peer.isLt; simp [chunkStride]; omega)
    · omega
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp only [gh', and_self, ↓reduceIte]; exact hAt')
    (by simp only [gh', and_self, ↓reduceIte]; exact hRankLe)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun r p ch h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl, rfl⟩; rw [hcst] at h
        simp [ConsStage.passedPreWait, ConsStage.rank] at h
      · rfl)
    (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (by
      have h1 : gh'.iConsPreWait r₀ p₀ ch₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consPreWait r₀ p₀ ch₀ (by
        dsimp [gh']; simp only [ConsStage.passedPreWait]
        by_cases hp0 : p₀ = pZero g <;> (simp [st', hp0, ConsStage.rank]; try omega)))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsGemmWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsLocalRed r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPreArr r p ch h'))
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPW_old ch h with rfl | hold
        · simp
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPreWait, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]; exact lift_at (hi.atConsPreWait r p ch hold)
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact lift_at (hi.atConsPreWait r p ch h))
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPub0_old hp0.symm ch h
        · exact h
      exact lift_at (hi.atConsPub r ch h'))
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPol0_old hp0.symm ch peer h
        · exact h
      exact lift_at (hi.atConsPoll r ch peer h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPostArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPostWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsAR r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.gemmWaitNeedsPub r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltGemmWaitToLocalRed r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltLocalRedToPreArr r p ch h')
    (fun r p ch h p' => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPW_old ch h with rfl | hold
        · simp only
          have hpa := hallPre p'
          refine ⟨?_, (hi.atConsPreArr r p' ch hpa).1⟩
          by_cases hp' : p' = p
          · subst hp'; simp only; exact Nat.le_trans hpa hRankLe
          · simp only [hp', and_false, ↓reduceIte]; exact hpa
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPreWait, ConsStage.rank] at hold
          simp only [hne, and_false, ↓reduceIte]
          obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch hold p'
          refine ⟨?_, h2⟩
          by_cases hp' : p' = p
          · subst hp'; simp only; exact Nat.le_trans h1 hRankLe
          · simp only [hp', and_false, ↓reduceIte]; exact h1
      · rw [if_neg heq] at h
        have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := fun h' => heq ⟨h'.1, h'.2.1⟩
        rw [if_neg hne]
        obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h p'
        refine ⟨?_, h2⟩
        by_cases hp' : r = r₀ ∧ p' = p₀
        · rcases hp' with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact Nat.le_trans h1 hRankLe
        · rw [if_neg hp']; exact h1)
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPub0_old hp0.symm ch h
        · exact h
      have hne : ¬ (r = r₀ ∧ pZero g = p₀ ∧ ch = ch₀) := by
        rintro ⟨rfl, hp0, rfl⟩; rw [hp0, hcst] at h'
        simp [ConsStage.passedPub, ConsStage.rank] at h'
      dsimp [gh']; rw [if_neg hne]; exact hi.ltPreWaitToPub r ch h')
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPol0_old hp0.symm ch peer h
        · exact h
      obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h1; exact Nat.le_trans h1 hRankLe
                · exact h1, h2⟩)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPollToPostArr r ch peer h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 hRankLe
                · exact h1, h2⟩)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPostWaitToAR r p ch h')
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?]
      rw [counterValue_append_none _ _ _ _ (by simp [consBarWaitEmit, Event.bump?]), hi.barCount r]
      refine Finset.sum_congr rfl fun p _ => ?_
      dsimp [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩; dsimp only [st']; split_ifs <;> simp [hcst, ConsStage.barArrivals]
      · rfl)
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full]
      simp [Occurrence.event?, consBarWaitEmit, Event.bump?]; rw [hi.barArrivalsEq r p]
      dsimp [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩; dsimp only [st']; split_ifs <;> simp [hcst, ConsStage.barArrivals]
      · rfl)
    hi.cntVal hi.gemmDoneVal
    (fun r ch => by
      rw [hi.topkDoneVal r ch]
      have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
        constructor
        · intro h; dsimp [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h; exact Nat.le_trans h hRankLe
          · exact h
        · intro h; dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hPub0_old hp0.symm ch h
          · exact h
      by_cases hp : (gh.cSt r (pZero g)).passedPub ch
      · rw [if_pos hp, if_pos (hiff.mp hp)]
      · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    hi.gemmVal
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hle_old (by omega) ch h
        · exact h
      exact hi.reduceVal r t ch lc h')
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.outVal r t ch lc h')
    hi.frame⟩

private theorem hostInv_step_consPub {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ (pZero g) = .pub ch₀) :
    ∃ gh', HostInv g inp w init gh' {
      mem := w.put s.mem (topkDoneCell r₀.val ch₀.val) (.of .nat 1)
      history := s.history ++ [Occurrence.issued (cons g r₀ (pZero g)) (consPublishEmit g r₀ ch₀)]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ (pZero g)) (some (.ready (.consPoll ch₀ (rZero g)))) } := by
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = pZero g then .pollReady ch₀ (rZero g) else gh.cSt r p
      iConsPub := fun r ch => if r = r₀ ∧ ch = ch₀ then s.history.length else gh.iConsPub r ch }
  have hPub_old : ∀ ch, (ConsStage.pollReady ch₀ (rZero g)).passedPub ch →
      ch = ch₀ ∨ (gh.cSt r₀ (pZero g)).passedPub ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedPub, ConsStage.rank, rZero] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact Or.inr (le_of_chunk_lt hlt (by simp [chunkStride]; try omega))
    · exact Or.inl rfl
  have hle_old : ∀ {a : Nat} (ha : a ≤ 7) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.pollReady ch₀ (rZero g)).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ (pZero g)).rank := fun ha ch h => by
    rw [hcst]; simp only [ConsStage.rank, rZero] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  have hgt_old : ∀ {a : Nat} (ha : 9 ≤ a) (haS : a ≤ chunkStride g + 7) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.pollReady ch₀ (rZero g)).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ (pZero g)).rank := fun ha haS ch h => by
    rw [hcst]; simp only [ConsStage.rank, rZero] at h ⊢
    rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt haS
    · omega
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp [gh', ConsAt])
    (by rw [hcst]; simp [gh', ConsStage.rank, rZero])
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun r ch h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl⟩; rw [hcst] at h; simp [ConsStage.passedPub, ConsStage.rank] at h
      · rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (by
      have h1 : gh'.iConsPub r₀ ch₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consPub r₀ ch₀ (by simp [gh', ConsStage.passedPub, ConsStage.rank, rZero]))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsGemmWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsLocalRed r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPreArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPreWait r p ch h'))
    (fun r ch h => by
      dsimp [gh'] at h ⊢
      by_cases hr : r = r₀
      · subst hr; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPub_old ch h with rfl | hold
        · simp
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPub, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2)]; exact lift_at (hi.atConsPub r ch hold)
      · rw [if_neg (fun h' => hr h'.1)] at h ⊢; exact lift_at (hi.atConsPub r ch h))
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, _⟩; exact hgt_old (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h
        · exact h
      exact lift_at (hi.atConsPoll r ch peer h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPostArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPostWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsAR r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.gemmWaitNeedsPub r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltGemmWaitToLocalRed r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltLocalRedToPreArr r p ch h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank, rZero])
                · exact h1, h2⟩)
    (fun r ch h => by
      dsimp [gh'] at h ⊢
      by_cases hr : r = r₀
      · subst hr; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPub_old ch h with rfl | hold
        · simp only
          exact (hi.atConsPreWait r (pZero g) ch (by rw [hcst]; simp [ConsStage.passedPreWait, ConsStage.rank])).1
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPub, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2)]; exact hi.ltPreWaitToPub r ch hold
      · rw [if_neg (fun h' => hr h'.1)] at h ⊢; exact hi.ltPreWaitToPub r ch h)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, _⟩; exact hgt_old (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
      have hne : ¬ (peer = r₀ ∧ ch = ch₀) := by
        rintro ⟨rfl, rfl⟩; rw [hcst] at h1; simp [ConsStage.passedPub, ConsStage.rank] at h1
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, _⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank, rZero])
                · exact h1,
             by dsimp [gh']; rw [if_neg hne]; exact h2⟩)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, _⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPollToPostArr r ch peer h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank, rZero])
                · exact h1, h2⟩)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPostWaitToAR r p ch h')
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?]
      rw [counterValue_append_none _ _ _ _ (by simp [consPublishEmit, Event.bump?]), hi.barCount r]
      refine Finset.sum_congr rfl fun p _ => ?_
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; simp [hcst, ConsStage.barArrivals]
      · rfl)
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full]
      simp [Occurrence.event?, consPublishEmit, Event.bump?, hi.barArrivalsEq r p]
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; simp [hcst, ConsStage.barArrivals]
      · rfl)
    (fun r ch => by rw [w.read_other _ _ _ _ (by simp [cntCell, topkDoneCell])]; exact hi.cntVal r ch)
    (fun r ch => by rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, topkDoneCell])]; exact hi.gemmDoneVal r ch)
    (fun r ch => by
      by_cases hrc : r = r₀ ∧ ch = ch₀
      · rcases hrc with ⟨rfl, rfl⟩
        rw [w.read_same, if_pos (by simp [gh', ConsStage.passedPub, ConsStage.rank, rZero])]
      · have hne : topkDoneCell r.val ch.val ≠ topkDoneCell r₀.val ch₀.val := by
          intro h; simp only [topkDoneCell, Addr.mk.injEq, Space.global.injEq] at h
          exact hrc ⟨Fin.ext h.1, Fin.ext h.2.2⟩
        rw [w.read_other _ _ _ _ hne, hi.topkDoneVal r ch]
        have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
          constructor
          · intro h; dsimp [gh']; split_ifs with heq
            · rcases heq with ⟨rfl, _⟩; exact Nat.le_trans h (by rw [hcst]; simp [ConsStage.rank, rZero])
            · exact h
          · intro h; dsimp [gh'] at h; split_ifs at h with heq
            · rcases heq with ⟨rfl, _⟩
              rcases hPub_old ch h with rfl | hold
              · exact False.elim (hrc ⟨rfl, rfl⟩)
              · exact hold
            · exact h
        by_cases hp : (gh.cSt r (pZero g)).passedPub ch
        · rw [if_pos hp, if_pos (hiff.mp hp)]
        · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    (fun r t k ch lc h => by rw [w.read_other _ _ _ _ (by simp [gemmCell, topkDoneCell])]; exact hi.gemmVal r t k ch lc h)
    (fun r t ch lc h => by
      rw [w.read_other _ _ _ _ (by simp [reduceCell, topkDoneCell])]
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hle_old (by omega) ch h
        · exact h
      exact hi.reduceVal r t ch lc h')
    (fun r t ch lc h => by
      rw [w.read_other _ _ _ _ (by simp [outCell, topkDoneCell])]
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.outVal r t ch lc h')
    (fun q hnw => by rw [w.read_other _ _ _ _ (fun h => hnw (by rw [h]; exact .topkDone r₀ ch₀))]; exact hi.frame q hnw)⟩

private theorem hostInv_step_consPoll {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ peer₀ : Fin g.R} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ (pZero g) = .poll ch₀ peer₀)
    (hwait : s.toMachine.count? (repHostConfigLaunch g inp w).initialCount
      (.word (topkDoneCell peer₀.val ch₀.val)) = some 1) :
    ∃ gh', HostInv g inp w init gh' {
      mem := s.mem
      history := s.history ++ [Occurrence.issued (cons g r₀ (pZero g)) (consPollEmit g r₀ ch₀ peer₀)]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ (pZero g))
        (some (.ready (if hlt : peer₀.val + 1 < g.R then .consPoll ch₀ ⟨peer₀.val + 1, hlt⟩ else .consPostArrive ch₀))) } := by
  have hpeerPub : (gh.cSt peer₀ (pZero g)).passedPub ch₀ := by
    have htd := hi.topkDoneVal peer₀ ch₀
    by_contra hno; rw [if_neg hno] at htd
    simp only [Machine.count?] at hwait; rw [htd] at hwait; simp [MemCell.readAs, MemCell.of] at hwait
  let st' : ConsStage g :=
    if hlt : peer₀.val + 1 < g.R then .pollReady ch₀ ⟨peer₀.val + 1, hlt⟩ else .postArrReady ch₀
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = pZero g then st' else gh.cSt r p
      iConsPoll := fun r ch peer =>
        if r = r₀ ∧ ch = ch₀ ∧ peer = peer₀ then s.history.length else gh.iConsPoll r ch peer }
  have hst'_rank : st'.rank = ch₀.val * chunkStride g + (10 + 2 * peer₀.val) := by
    by_cases hlt : peer₀.val + 1 < g.R
    · simp [st', hlt, ConsStage.rank]; omega
    · have heq : peer₀.val + 1 = g.R := by have := peer₀.isLt; omega
      simp [st', hlt, ConsStage.rank]; omega
  have hAt' : ConsAt g r₀ (pZero g)
      (some (.ready (if hlt : peer₀.val + 1 < g.R then .consPoll ch₀ ⟨peer₀.val + 1, hlt⟩ else .consPostArrive ch₀))) st' := by
    by_cases hlt : peer₀.val + 1 < g.R <;> simp [st', hlt, ConsAt]
  have hRankLe : (gh.cSt r₀ (pZero g)).rank ≤ st'.rank := by
    rw [hcst, hst'_rank]; simp [ConsStage.rank]
  have hPol_old : ∀ ch peer, st'.passedPoll ch peer →
      (ch = ch₀ ∧ peer = peer₀) ∨ (gh.cSt r₀ (pZero g)).passedPoll ch peer := fun ch peer h => by
    rw [hcst]; rw [ConsStage.passedPoll, hst'_rank] at h; simp only [ConsStage.passedPoll, ConsStage.rank]
    have h1 : ch.val * chunkStride g + (10 + 2 * peer.val) ≤ ch₀.val * chunkStride g + (10 + 2 * peer₀.val) := h
    rcases chunk_eq_or_lt_of_le h1 (by have := peer₀.isLt; simp [chunkStride]; omega) with hlt | ⟨rfl, hle⟩
    · exact Or.inr (le_of_chunk_lt hlt (by have := peer.isLt; simp [chunkStride]; omega))
    · by_cases hp : peer = peer₀
      · exact Or.inl ⟨rfl, hp⟩
      · have hltp : peer.val < peer₀.val := by
          have hne : peer.val ≠ peer₀.val := fun h => hp (Fin.ext h); omega
        exact Or.inr (by omega)
  have hle_old : ∀ {a : Nat} (ha : a ≤ 9 + 2 * peer₀.val) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ st'.rank → ch.val * chunkStride g + a ≤ (gh.cSt r₀ (pZero g)).rank := fun {a} ha ch h => by
    rw [hcst]; rw [hst'_rank] at h; simp only [ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (10 + 2 * peer₀.val) := by omega
    rcases chunk_eq_or_lt_of_le h1 (by have := peer₀.isLt; simp [chunkStride]; omega) with hlt | ⟨rfl, _⟩
    · exact le_of_chunk_lt hlt (by have := peer₀.isLt; simp [chunkStride]; omega)
    · omega
  have hgt_old : ∀ {a : Nat} (ha : 10 + 2 * g.R ≤ a) (haS : a ≤ chunkStride g + 9) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ st'.rank → ch.val * chunkStride g + a ≤ (gh.cSt r₀ (pZero g)).rank := fun {a} ha haS ch h => by
    rw [hcst]; rw [hst'_rank] at h; simp only [ConsStage.rank] at h ⊢
    have hp := peer₀.isLt
    have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (10 + 2 * peer₀.val) := by omega
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt (by omega)
    · omega
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp only [gh', and_self, ↓reduceIte]; exact hAt')
    (by simp only [gh', and_self, ↓reduceIte]; exact hRankLe)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ => rfl)
    (fun r ch peer h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl, rfl⟩; rw [hcst] at h
        simp [ConsStage.passedPoll, ConsStage.rank] at h
      · rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (by
      have h1 : gh'.iConsPoll r₀ ch₀ peer₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consPoll r₀ ch₀ peer₀ (by simp [gh', ConsStage.passedPoll, hst'_rank]))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsGemmWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsLocalRed r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPreArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPreWait r p ch h'))
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, _⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPub r ch h'))
    (fun r ch peer h => by
      dsimp [gh'] at h ⊢
      by_cases hr : r = r₀
      · subst hr; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPol_old ch peer h with ⟨rfl, rfl⟩ | hold
        · simp
        · have hne : ¬ (ch = ch₀ ∧ peer = peer₀) := by
            rintro ⟨rfl, rfl⟩; rw [hcst] at hold; simp [ConsStage.passedPoll, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne ⟨h'.2.1, h'.2.2⟩)]
          exact lift_at (hi.atConsPoll r ch peer hold)
      · rw [if_neg (fun h' => hr h'.1)] at h ⊢
        exact lift_at (hi.atConsPoll r ch peer h))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPostArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPostWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsAR r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.gemmWaitNeedsPub r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltGemmWaitToLocalRed r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltLocalRedToPreArr r p ch h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (hRankLe)
                · exact h1, h2⟩)
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, _⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltPreWaitToPub r ch h')
    (fun r ch peer h => by
      dsimp [gh'] at h
      by_cases hr : r = r₀
      · subst hr; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPol_old ch peer h with ⟨rfl, rfl⟩ | hold
        · refine ⟨?_, ?_⟩
          · dsimp [gh']; by_cases hp : peer = r
            · subst hp; simp only [and_self, ↓reduceIte]; exact Nat.le_trans hpeerPub hRankLe
            · simp only [hp, false_and, ↓reduceIte]; exact hpeerPub
          · dsimp [gh']; simp only [and_self, ↓reduceIte]; exact (hi.atConsPub peer ch hpeerPub).1
        · have hne : ¬ (ch = ch₀ ∧ peer = peer₀) := by
            rintro ⟨rfl, rfl⟩; rw [hcst] at hold; simp [ConsStage.passedPoll, ConsStage.rank] at hold
          obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer hold
          refine ⟨?_, ?_⟩
          · dsimp [gh']; by_cases hp : peer = r
            · subst hp; simp only [and_self, ↓reduceIte]; exact Nat.le_trans h1 hRankLe
            · simp only [hp, false_and, ↓reduceIte]; exact h1
          · dsimp [gh']; rw [if_neg (fun h' => hne ⟨h'.2.1, h'.2.2⟩)]; exact h2
      · rw [if_neg (fun h' => hr h'.1)] at h
        obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h
        refine ⟨?_, ?_⟩
        · dsimp [gh']; by_cases hp : peer = r₀
          · subst hp; simp only [and_self, ↓reduceIte]; exact Nat.le_trans h1 hRankLe
          · simp only [hp, false_and, ↓reduceIte]; exact h1
        · dsimp [gh']; rw [if_neg (fun h' => hr h'.1)]; exact h2)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, _⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      have hne : ¬ (r = r₀ ∧ ch = ch₀ ∧ peer = peer₀) := by
        rintro ⟨rfl, rfl, rfl⟩; rw [hcst] at h'; simp [ConsStage.passedPostArr, ConsStage.rank] at h'; omega
      dsimp [gh']; rw [if_neg hne]; exact hi.ltPollToPostArr r ch peer h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (hRankLe)
                · exact h1, h2⟩)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPostWaitToAR r p ch h')
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?]
      rw [counterValue_append_none _ _ _ _ (by simp [consPollEmit, Event.bump?]), hi.barCount r]
      refine Finset.sum_congr rfl fun p _ => ?_
      dsimp [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩; by_cases hlt : peer₀.val + 1 < g.R <;> simp [st', hlt, hcst, ConsStage.barArrivals]
      · rfl)
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full]
      simp [Occurrence.event?, consPollEmit, Event.bump?]; rw [hi.barArrivalsEq r p]
      dsimp [gh']; split_ifs with h
      · rcases h with ⟨rfl, rfl⟩; by_cases hlt : peer₀.val + 1 < g.R <;> simp [st', hlt, hcst, ConsStage.barArrivals]
      · rfl)
    hi.cntVal hi.gemmDoneVal
    (fun r ch => by
      rw [hi.topkDoneVal r ch]
      have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
        constructor
        · intro h; dsimp [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, _⟩; exact Nat.le_trans h (hRankLe)
          · exact h
        · intro h; dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, _⟩; exact hle_old (by omega) ch h
          · exact h
      by_cases hp : (gh.cSt r (pZero g)).passedPub ch
      · rw [if_pos hp, if_pos (hiff.mp hp)]
      · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    hi.gemmVal
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hle_old (by omega) ch h
        · exact h
      exact hi.reduceVal r t ch lc h')
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.outVal r t ch lc h')
    hi.frame⟩

private theorem hostInv_step_consPostArr {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ p₀ = .postArr ch₀) :
    ∃ gh', HostInv g inp w init gh' {
      mem := s.mem
      history := s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ p₀) (some (.ready (.consPostWait ch₀))) } := by
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = p₀ then .postWaitReady ch₀ else gh.cSt r p
      iConsPostArr := fun r p ch =>
        if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsPostArr r p ch }
  have hPoA_old : ∀ ch, (ConsStage.postWaitReady ch₀).passedPostArr ch →
      ch = ch₀ ∨ (gh.cSt r₀ p₀).passedPostArr ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedPostArr, ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + (10 + 2 * g.R) ≤ ch₀.val * chunkStride g + (10 + 2 * g.R) := by omega
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact Or.inr (le_of_chunk_lt hlt (by simp [chunkStride]; try omega))
    · exact Or.inl rfl
  have hle_old : ∀ {a : Nat} (ha : a ≤ 9 + 2 * g.R) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.postWaitReady ch₀).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun {a} ha ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (10 + 2 * g.R) := by omega
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  have hgt_old : ∀ {a : Nat} (ha : 11 + 2 * g.R ≤ a) (haS : a ≤ chunkStride g + 9 + 2 * g.R) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.postWaitReady ch₀).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun {a} ha haS ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (10 + 2 * g.R) := by omega
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt (by omega)
    · omega
  have hbaNew : barArrivalsIn g (s.history ++ [Occurrence.issued (cons g r₀ p₀) (consBarArriveEmit g r₀ p₀)])
      (s.history.length + 1) r₀ (cons g r₀ p₀) = 2 * ch₀.val + 2 := by
    rw [barArrivalsIn_append_full]
    simp only [Occurrence.event?, consBarArriveEmit, Event.bump?, and_self, decide_true, ↓reduceIte,
      hi.barArrivalsEq r₀ p₀, hcst, ConsStage.barArrivals]
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp [gh', ConsAt])
    (by rw [hcst]; simp [gh', ConsStage.rank])
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun r p ch h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl, rfl⟩; rw [hcst] at h
        simp [ConsStage.passedPostArr, ConsStage.rank] at h
      · rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (by
      have h1 : gh'.iConsPostArr r₀ p₀ ch₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consPostArr r₀ p₀ ch₀ (by simp [gh', ConsStage.passedPostArr, ConsStage.rank]))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsGemmWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsLocalRed r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPreArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPreWait r p ch h'))
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPub r ch h'))
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]
          exact hle_old (by have := peer.isLt; omega) ch h
        · exact h
      exact lift_at (hi.atConsPoll r ch peer h'))
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPoA_old ch h with rfl | hold
        · exact ⟨by simp, by simp, by simp [hbaNew]⟩
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPostArr, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]
          exact lift_at_bar (hi.atConsPostArr r p ch hold)
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact lift_at_bar (hi.atConsPostArr r p ch h))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsPostWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact lift_at (hi.atConsAR r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.gemmWaitNeedsPub r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltGemmWaitToLocalRed r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltLocalRedToPreArr r p ch h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltPreWaitToPub r ch h')
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by have := peer.isLt; omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h1
                  exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch peer h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ pZero g = p₀
      · rcases heq with ⟨rfl, hp0⟩; rw [if_pos ⟨rfl, hp0⟩] at h
        rcases hPoA_old ch h with rfl | hold
        · rw [if_pos ⟨rfl, hp0, rfl⟩]
          have hpol : (gh.cSt r (pZero g)).passedPoll ch peer := by
            rw [hp0, hcst]; simp only [ConsStage.passedPoll, ConsStage.rank]; have := peer.isLt; omega
          exact (hi.atConsPoll r ch peer hpol).1
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPostArr, ConsStage.rank] at hold
          simp only [hne, and_false, ↓reduceIte]; exact hi.ltPollToPostArr r ch peer (by rwa [hp0])
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact hi.ltPollToPostArr r ch peer h)
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
      have hne : ¬ (r = r₀ ∧ p' = p₀ ∧ ch = ch₀) := by
        rintro ⟨rfl, rfl, rfl⟩; rw [hcst] at h1; simp [ConsStage.passedPostArr, ConsStage.rank] at h1
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1,
             by dsimp [gh']; rw [if_neg hne]; exact h2⟩)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.ltPostWaitToAR r p ch h')
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?]
      change Counter.value _ (s.trace ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)]) _ = _
      rw [counterValue_append_bar _ _ r₀ p₀ r, hi.barCount r]
      by_cases hr : r = r₀
      · subst hr; simp only [↓reduceIte]
        have hfun : (fun p : Fin g.P => (gh'.cSt r p).barArrivals) =
            (fun p : Fin g.P => if p = p₀ then (gh.cSt r p₀).barArrivals + 1 else (gh.cSt r p).barArrivals) := by
          funext p; dsimp [gh']; by_cases hp : p = p₀
          · subst hp; simp [hcst, ConsStage.barArrivals]
          · simp [hp]
        rw [show (∑ p : Fin g.P, (gh'.cSt r p).barArrivals) =
              ∑ p : Fin g.P, (if p = p₀ then (gh.cSt r p₀).barArrivals + 1 else (gh.cSt r p).barArrivals) from
            Finset.sum_congr rfl fun p _ => congrFun hfun p,
          sum_update_add_one (fun p => (gh.cSt r p).barArrivals) p₀]
      · simp only [hr, ↓reduceIte, Nat.add_zero]
        refine Finset.sum_congr rfl fun p _ => ?_; dsimp [gh']; simp [hr])
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full]
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩
        simp [Occurrence.event?, consBarArriveEmit, Event.bump?, hi.barArrivalsEq r p, gh', hcst, ConsStage.barArrivals]
      · have hne : cons g r₀ p₀ ≠ cons g r p := fun h => heq ⟨(cons_inj h).1.symm, (cons_inj h).2.symm⟩
        simp only [Occurrence.event?, consBarArriveEmit, Event.bump?, hne, false_and, decide_false,
          Bool.false_eq_true, ↓reduceIte, Nat.add_zero, hi.barArrivalsEq r p, gh', if_neg heq])
    hi.cntVal hi.gemmDoneVal
    (fun r ch => by
      rw [hi.topkDoneVal r ch]
      have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
        constructor
        · intro h; dsimp [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h
            exact Nat.le_trans h (by rw [hcst]; simp [ConsStage.rank])
          · exact h
        · intro h; dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) ch h
          · exact h
      by_cases hp : (gh.cSt r (pZero g)).passedPub ch
      · rw [if_pos hp, if_pos (hiff.mp hp)]
      · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    hi.gemmVal
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hle_old (by omega) ch h
        · exact h
      exact hi.reduceVal r t ch lc h')
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hgt_old (by omega) (by simp [chunkStride]; try omega) ch h
        · exact h
      exact hi.outVal r t ch lc h')
    hi.frame⟩

private theorem hostInv_step_consPostWait {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ p₀ = .postWait ch₀)
    (hge : (2 * ch₀.val + 2) * g.P ≤
      Counter.value (repHostConfigLaunch g inp w).initialCount s.trace (gridBar r₀)) :
    ∃ gh', HostInv g inp w init gh' {
      mem := s.mem
      history := s.history ++ [Occurrence.issued (cons g r₀ p₀)
        (consBarWaitEmit g r₀ p₀ ((2 * ch₀.val + 2) * g.P))]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ p₀) (some (.ready (.consAllReduce ch₀))) } := by
  have hallPost : ∀ p' : Fin g.P, (gh.cSt r₀ p').passedPostArr ch₀ := postWait_all_arrived hi r₀ ch₀ hge
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = p₀ then .arReady ch₀ else gh.cSt r p
      iConsPostWait := fun r p ch =>
        if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsPostWait r p ch }
  have hPoW_old : ∀ ch, (ConsStage.arReady ch₀).passedPostWait ch →
      ch = ch₀ ∨ (gh.cSt r₀ p₀).passedPostWait ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedPostWait, ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + (12 + 2 * g.R) ≤ ch₀.val * chunkStride g + (12 + 2 * g.R) := by omega
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact Or.inr (le_of_chunk_lt hlt (by simp [chunkStride]; try omega))
    · exact Or.inl rfl
  have hle_old : ∀ {a : Nat} (ha : a ≤ 11 + 2 * g.R) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ (ConsStage.arReady ch₀).rank →
      ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun {a} ha ch h => by
    rw [hcst]; simp only [ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (12 + 2 * g.R) := by omega
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨rfl, _⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  have hAR_old : ∀ ch, (ConsStage.arReady ch₀).passedAR ch → (gh.cSt r₀ p₀).passedAR ch := fun ch h => by
    rw [hcst]; simp only [ConsStage.passedAR, ConsStage.rank] at h ⊢
    have h1 : ch.val * chunkStride g + (13 + 2 * g.R) ≤ ch₀.val * chunkStride g + (12 + 2 * g.R) := by omega
    rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨_, hle⟩
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · omega
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp [gh', ConsAt])
    (by rw [hcst]; simp [gh', ConsStage.rank])
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun r p ch h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl, rfl⟩; rw [hcst] at h
        simp [ConsStage.passedPostWait, ConsStage.rank] at h
      · rfl)
    (fun _ _ _ _ => rfl)
    (by
      have h1 : gh'.iConsPostWait r₀ p₀ ch₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consPostWait r₀ p₀ ch₀ (by simp [gh', ConsStage.passedPostWait, ConsStage.rank]))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsGemmWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsLocalRed r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPreArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPreWait r p ch h'))
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPub r ch h'))
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by have := peer.isLt; omega) ch h
        · exact h
      exact lift_at (hi.atConsPoll r ch peer h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPostArr r p ch h'))
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPoW_old ch h with rfl | hold
        · simp
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPostWait, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]; exact lift_at (hi.atConsPostWait r p ch hold)
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact lift_at (hi.atConsPostWait r p ch h))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hAR_old ch h
        · exact h
      exact lift_at (hi.atConsAR r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.gemmWaitNeedsPub r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltGemmWaitToLocalRed r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltLocalRedToPreArr r p ch h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltPreWaitToPub r ch h')
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by have := peer.isLt; omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h1
                  exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
                · exact h1, h2⟩)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) ch h
        · exact h
      exact hi.ltPollToPostArr r ch peer h')
    (fun r p ch h p' => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hPoW_old ch h with rfl | hold
        · simp only [and_self, ↓reduceIte]
          have hpa := hallPost p'
          refine ⟨?_, (hi.atConsPostArr r p' ch hpa).1⟩
          by_cases hp' : p' = p
          · subst hp'; simp only [and_self, ↓reduceIte]; exact Nat.le_trans hpa (by rw [hcst]; simp [ConsStage.rank])
          · simp only [hp', and_false, ↓reduceIte]; exact hpa
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedPostWait, ConsStage.rank] at hold
          simp only [hne, and_false, ↓reduceIte]
          obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch hold p'
          refine ⟨?_, h2⟩
          by_cases hp' : p' = p
          · subst hp'; simp only [and_self, ↓reduceIte]; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
          · simp only [hp', and_false, ↓reduceIte]; exact h1
      · rw [if_neg heq] at h
        have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := fun h' => heq ⟨h'.1, h'.2.1⟩
        rw [if_neg hne]
        obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h p'
        refine ⟨?_, h2⟩
        by_cases hp' : r = r₀ ∧ p' = p₀
        · rcases hp' with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte]; exact Nat.le_trans h1 (by rw [hcst]; simp [ConsStage.rank])
        · rw [if_neg hp']; exact h1)
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hAR_old ch h
        · exact h
      have hne : ¬ (r = r₀ ∧ p = p₀ ∧ ch = ch₀) := by
        rintro ⟨rfl, rfl, rfl⟩; rw [hcst] at h'; simp [ConsStage.passedAR, ConsStage.rank] at h'
      dsimp [gh']; rw [if_neg hne]; exact hi.ltPostWaitToAR r p ch h')
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?]
      rw [counterValue_append_none _ _ _ _ (by simp [consBarWaitEmit, Event.bump?]), hi.barCount r]
      refine Finset.sum_congr rfl fun p _ => ?_
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; simp [hcst, ConsStage.barArrivals]
      · rfl)
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full]
      simp [Occurrence.event?, consBarWaitEmit, Event.bump?]; rw [hi.barArrivalsEq r p]
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; simp [hcst, ConsStage.barArrivals]
      · rfl)
    hi.cntVal hi.gemmDoneVal
    (fun r ch => by
      rw [hi.topkDoneVal r ch]
      have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
        constructor
        · intro h; dsimp [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h
            exact Nat.le_trans h (by rw [hcst]; simp [ConsStage.rank])
          · exact h
        · intro h; dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) ch h
          · exact h
      by_cases hp : (gh.cSt r (pZero g)).passedPub ch
      · rw [if_pos hp, if_pos (hiff.mp hp)]
      · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    hi.gemmVal
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hle_old (by omega) ch h
        · exact h
      exact hi.reduceVal r t ch lc h')
    (fun r t ch lc h => by
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hAR_old ch h
        · exact h
      exact hi.outVal r t ch lc h')
    hi.frame⟩

private theorem hostInv_step_consAllReduce {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {mem' : DistState}
    {r₀ : Fin g.R} {p₀ : Fin g.P} {ch₀ : Fin g.C}
    (hi : HostInv g inp w init gh s)
    (hcst : gh.cSt r₀ p₀ = .arReady ch₀)
    (hrun : (consAllReduceSeg g repCfg r₀ p₀ ch₀).run s.mem = some mem') :
    ∃ gh', HostInv g inp w init gh' {
      mem := mem'
      history := s.history ++ [Occurrence.segment (cons g r₀ p₀)
        (consAllReduceReads g repCfg p₀ ch₀) (consAllReduceWrites g repCfg r₀ p₀ ch₀)]
      pending := s.pending
      pc := Function.update s.pc (cons g r₀ p₀)
        (((repHostConfigLaunch g inp w).program (cons g r₀ p₀)).next (.consAllReduce ch₀) s.mem).cursor } := by
  cases Option.some.inj hrun
  have hpow0 : (gh.cSt r₀ p₀).passedPostWait ch₀ := by
    rw [hcst]; simp [ConsStage.passedPostWait, ConsStage.rank]
  have hallPeerRed : ∀ (peer : Fin g.R) (p' : Fin g.P), (gh.cSt peer p').passedLocalRed ch₀ := by
    intro peer p'
    have hpoa0 := (hi.postWaitNeedsAllPostArr r₀ p₀ ch₀ hpow0 (pZero g)).1
    have hpol0 : (gh.cSt r₀ (pZero g)).passedPoll ch₀ peer := by
      unfold ConsStage.passedPostArr ConsStage.passedPoll at *; have := peer.isLt; omega
    have hpub := (hi.pollNeedsPeerPub r₀ ch₀ peer hpol0).1
    have hpw : (gh.cSt peer (pZero g)).passedPreWait ch₀ := by
      unfold ConsStage.passedPub ConsStage.passedPreWait at *; omega
    have hpa := (hi.preWaitNeedsAllPreArr peer (pZero g) ch₀ hpw p').1
    unfold ConsStage.passedPreArr ConsStage.passedLocalRed at *; omega
  let st' : ConsStage g := if hlt : ch₀.val + 1 < g.C then .gemmWait ⟨ch₀.val + 1, hlt⟩ else .done
  let gh' : Ghost g :=
    { gh with
      cSt := fun r p => if r = r₀ ∧ p = p₀ then st' else gh.cSt r p
      iConsAR := fun r p ch =>
        if r = r₀ ∧ p = p₀ ∧ ch = ch₀ then s.history.length else gh.iConsAR r p ch }
  have hst'_rank : st'.rank = (ch₀.val + 1) * chunkStride g + 1 := by
    by_cases hlt : ch₀.val + 1 < g.C
    · simp [st', hlt, ConsStage.rank]
    · have hC : ch₀.val + 1 = g.C := by have := ch₀.isLt; omega
      simp [st', ConsStage.rank, hC]
  have hst'_arr : st'.barArrivals = 2 * ch₀.val + 2 := by
    by_cases hlt : ch₀.val + 1 < g.C
    · simp [st', hlt, ConsStage.barArrivals]; omega
    · have hC : ch₀.val + 1 = g.C := by have := ch₀.isLt; omega
      simp [st', hlt, ConsStage.barArrivals]; omega
  have hAt' : ConsAt g r₀ p₀
      (((repHostConfigLaunch g inp w).program (cons g r₀ p₀)).next (.consAllReduce ch₀) s.mem).cursor st' := by
    simp only [repHostConfigLaunch, program_cons, consProg]
    by_cases hlt : ch₀.val + 1 < g.C <;> simp [st', hlt, Next.cursor, ConsAt]
  have hRankLe : (gh.cSt r₀ p₀).rank ≤ st'.rank := by
    rw [hcst, hst'_rank, Nat.add_mul, Nat.one_mul]; simp [ConsStage.rank, chunkStride]; omega
  have hAR_old : ∀ ch, st'.passedAR ch → ch = ch₀ ∨ (gh.cSt r₀ p₀).passedAR ch := fun ch h => by
    rw [hcst]; rw [ConsStage.passedAR, hst'_rank] at h; simp only [ConsStage.passedAR, ConsStage.rank]
    by_cases hlt : ch.val < ch₀.val
    · exact Or.inr (le_of_chunk_lt hlt (by simp [chunkStride]; try omega))
    · by_cases heq : ch.val = ch₀.val
      · exact Or.inl (Fin.ext heq)
      · have hge : ch₀.val + 1 ≤ ch.val := by omega
        have hm := Nat.mul_le_mul_right (chunkStride g) hge
        omega
  have hle_old : ∀ {a : Nat} (ha2 : 2 ≤ a) (ha : a ≤ 12 + 2 * g.R) (ch : Fin g.C),
      ch.val * chunkStride g + a ≤ st'.rank → ch.val * chunkStride g + a ≤ (gh.cSt r₀ p₀).rank := fun {a} ha2 ha ch h => by
    rw [hst'_rank] at h; rw [hcst]; simp only [ConsStage.rank]
    by_cases hlt : ch.val < ch₀.val
    · exact le_of_chunk_lt hlt (by simp [chunkStride]; try omega)
    · by_cases heq : ch.val = ch₀.val
      · rw [heq]; omega
      · have hge : ch₀.val + 1 ≤ ch.val := by omega
        have hm := Nat.mul_le_mul_right (chunkStride g) hge
        omega
  have hcell := consAllReduceSeg_cell g repCfg r₀ p₀ ch₀ s.mem
  refine ⟨gh', hostInv_cons_core hi rfl rfl rfl rfl rfl
    (fun r p h => by dsimp [gh']; rw [if_neg h])
    (by simp only [gh', and_self, ↓reduceIte]; exact hAt')
    (by simp only [gh', and_self, ↓reduceIte]; exact hRankLe)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl)
    (fun r p ch h => by
      dsimp [gh']; split_ifs with heq
      · rcases heq with ⟨rfl, rfl, rfl⟩; rw [hcst] at h; simp [ConsStage.passedAR, ConsStage.rank] at h
      · rfl)
    (by
      have h1 : gh'.iConsAR r₀ p₀ ch₀ = s.history.length := by simp [gh']
      rw [← h1]
      exact .consAR r₀ p₀ ch₀ (by
        dsimp [gh']; rw [if_pos ⟨rfl, rfl⟩, ConsStage.passedAR, hst'_rank, Nat.add_mul, Nat.one_mul, chunkStride]; omega))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact lift_at (hi.atConsGemmWait r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact lift_at (hi.atConsLocalRed r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPreArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPreWait r p ch h'))
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPub r ch h'))
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) (by have := peer.isLt; omega) ch h
        · exact h
      exact lift_at (hi.atConsPoll r ch peer h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact lift_at_bar (hi.atConsPostArr r p ch h'))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact lift_at (hi.atConsPostWait r p ch h'))
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hAR_old ch h with rfl | hold
        · simp
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedAR, ConsStage.rank] at hold
          rw [if_neg (fun h' => hne h'.2.2)]; exact lift_at (hi.atConsAR r p ch hold)
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact lift_at (hi.atConsAR r p ch h))
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedGemmWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact hi.gemmWaitNeedsPub r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact hi.ltGemmWaitToLocalRed r p ch h')
    (fun r p ch h => by
      have h' : (gh.cSt r p).passedPreArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact hi.ltLocalRedToPreArr r p ch h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPreWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.preWaitNeedsAllPreArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 hRankLe
                · exact h1, h2⟩)
    (fun r ch h => by
      have h' : (gh.cSt r (pZero g)).passedPub ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact hi.ltPreWaitToPub r ch h')
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPoll ch peer := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) (by have := peer.isLt; omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.pollNeedsPeerPub r ch peer h'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h1; exact Nat.le_trans h1 hRankLe
                · exact h1, h2⟩)
    (fun r ch peer h => by
      have h' : (gh.cSt r (pZero g)).passedPostArr ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact hi.ltPollToPostArr r ch peer h')
    (fun r p ch h p' => by
      have h' : (gh.cSt r p).passedPostWait ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, rfl⟩; exact hle_old (by omega) (by omega) ch h
        · exact h
      obtain ⟨h1, h2⟩ := hi.postWaitNeedsAllPostArr r p ch h' p'
      exact ⟨by dsimp [gh']; split_ifs with heq
                · rcases heq with ⟨rfl, rfl⟩; exact Nat.le_trans h1 hRankLe
                · exact h1, h2⟩)
    (fun r p ch h => by
      dsimp [gh'] at h ⊢
      by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; rw [if_pos ⟨rfl, rfl⟩] at h
        rcases hAR_old ch h with rfl | hold
        · simp only; exact (hi.atConsPostWait r p ch hpow0).1
        · have hne : ch ≠ ch₀ := by
            rintro rfl; rw [hcst] at hold; simp [ConsStage.passedAR, ConsStage.rank] at hold
          simp only [hne, and_false, ↓reduceIte]; exact hi.ltPostWaitToAR r p ch hold
      · rw [if_neg heq] at h; rw [if_neg (fun h' => heq ⟨h'.1, h'.2.1⟩)]
        exact hi.ltPostWaitToAR r p ch h)
    (fun r => by
      rw [filterMap_trace_append]; simp only [Occurrence.event?, List.append_nil]
      rw [hi.barCount r]
      refine Finset.sum_congr rfl fun p _ => ?_
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; rw [hst'_arr, hcst]; simp [ConsStage.barArrivals]
      · rfl)
    (fun r p => by
      simp only [List.length_append, List.length_singleton]
      rw [barArrivalsIn_append_full, Occurrence.event?, Nat.add_zero, hi.barArrivalsEq r p]
      dsimp [gh']; split_ifs with h; · rcases h with ⟨rfl, rfl⟩; rw [hst'_arr, hcst]; simp [ConsStage.barArrivals]
      · rfl)
    (fun r ch => by rw [hcell (cntCell r.val ch.val), if_neg (by simp [cntCell])]; exact hi.cntVal r ch)
    (fun r ch => by rw [hcell (gemmDoneCell r.val ch.val), if_neg (by simp [gemmDoneCell])]; exact hi.gemmDoneVal r ch)
    (fun r ch => by
      rw [hcell (topkDoneCell r.val ch.val), if_neg (by simp [topkDoneCell])]
      rw [hi.topkDoneVal r ch]
      have hiff : (gh.cSt r (pZero g)).passedPub ch ↔ (gh'.cSt r (pZero g)).passedPub ch := by
        constructor
        · intro h; dsimp [gh']; split_ifs with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0] at h; exact Nat.le_trans h hRankLe
          · exact h
        · intro h; dsimp [gh'] at h; split_ifs at h with heq
          · rcases heq with ⟨rfl, hp0⟩; rw [hp0]; exact hle_old (by omega) (by omega) ch h
          · exact h
      by_cases hp : (gh.cSt r (pZero g)).passedPub ch
      · rw [if_pos hp, if_pos (hiff.mp hp)]
      · rw [if_neg hp, if_neg (mt hiff.mpr hp)])
    (fun r t k ch lc h => by
      rw [hcell (gemmCell g r.val t.val k.val ch.val lc.val), if_neg (by simp [gemmCell])]
      exact hi.gemmVal r t k ch lc h)
    (fun r t ch lc h => by
      rw [hcell (reduceCell g r.val t.val ch.val lc.val), if_neg (by simp [reduceCell])]
      have h' : (gh.cSt r (ownerCTAOfTok g t)).passedLocalRed ch := by
        dsimp [gh'] at h; split_ifs at h with heq
        · rcases heq with ⟨rfl, hp⟩; rw [hp]; exact hle_old (by omega) (by omega) ch h
        · exact h
      exact hi.reduceVal r t ch lc h')
    (fun r t ch lc h => by
      rw [hcell (outCell g r.val t.val ch.val lc.val)]
      by_cases heq : r = r₀ ∧ ownerCTAOfTok g t = p₀ ∧ ch = ch₀
      · rcases heq with ⟨rfl, hown, rfl⟩
        simp only [outCell, and_self, ↓reduceIte]
        have hdiv : tokColOff g t.val ch.val lc.val / g.N = t.val := by
          unfold tokColOff
          rw [Nat.mul_comm t.val g.N, Nat.mul_add_div g.N_pos, Nat.div_eq_of_lt (col_lt_N g ch lc), Nat.add_zero]
        have hmod : tokColOff g t.val ch.val lc.val % g.N = ch.val * g.BN + lc.val := by
          unfold tokColOff
          rw [Nat.mul_comm t.val g.N, Nat.mul_add_mod, Nat.mod_eq_of_lt (col_lt_N g ch lc)]
        have hrow : rowOwnedByCTABool g repCfg p₀ t.val = true :=
          (rowOwnedByCTABool_eq_true_iff g repCfg p₀ t.val).mpr ((rowOwnedByCTA_rep_iff g p₀ t.val).mpr ⟨t, rfl, hown⟩)
        have hcol : colActiveInChunkBool g repCfg ch (ch.val * g.BN + lc.val) = true :=
          (colActiveInChunkBool_eq_true_iff g repCfg ch _).mpr ((colActiveInChunk_rep_iff g ch _).mpr ⟨lc, rfl⟩)
        unfold consAllReduceVal?
        simp only [hdiv, hmod, hrow, hcol, Bool.and_self, ↓reduceIte]
        congr 1
        refine Finset.sum_congr rfl fun peer _ => ?_
        exact readReal_real s.mem (reduceCell g peer.val t.val ch.val lc.val) _
          (hi.reduceVal peer t ch lc (hallPeerRed peer (ownerCTAOfTok g t)))
      · have hold : (gh.cSt r (ownerCTAOfTok g t)).passedAR ch := by
          dsimp [gh'] at h; split_ifs at h with h1
          · rcases h1 with ⟨rfl, hown⟩
            rcases hAR_old ch h with rfl | h2
            · exact False.elim (heq ⟨rfl, hown, rfl⟩)
            · rwa [hown]
          · exact h
        simp only [outCell, Space.global.injEq, and_true]
        split_ifs with hr
        · cases hv : consAllReduceVal? g repCfg p₀ ch₀ s.mem (tokColOff g t.val ch.val lc.val) with
          | none => exact hi.outVal r t ch lc hold
          | some _ =>
            obtain ⟨row, col, hrow, hcol, hoff⟩ :=
              (consAllReduceVal?_isSome_iff g repCfg p₀ ch₀ s.mem _).mp (by rw [hv]; rfl)
            obtain ⟨t', rfl, hown'⟩ := (rowOwnedByCTA_rep_iff g p₀ row).mp hrow
            obtain ⟨lc', rfl⟩ := (colActiveInChunk_rep_iff g ch₀ col).mp hcol
            obtain ⟨ht, hch, _⟩ := tokColOff_inj hoff
            have ht' : t = t' := Fin.ext ht
            exact False.elim (heq ⟨Fin.ext hr, ht' ▸ hown', hch⟩)
        · exact hi.outVal r t ch lc hold)
    (fun q hnw => by
      rw [hcell q]
      split_ifs with hcond
      · cases hv : consAllReduceVal? g repCfg p₀ ch₀ s.mem q.offset with
        | none => exact hi.frame q hnw
        | some _ =>
          obtain ⟨row, col, hrow, hcol, hoff⟩ :=
            (consAllReduceVal?_isSome_iff g repCfg p₀ ch₀ s.mem q.offset).mp (by rw [hv]; rfl)
          obtain ⟨t, rfl, _⟩ := (rowOwnedByCTA_rep_iff g p₀ row).mp hrow
          obtain ⟨lc, rfl⟩ := (colActiveInChunk_rep_iff g ch₀ col).mp hcol
          have hq : q = outCell g r₀.val t.val ch₀.val lc.val := by
            cases q; cases hcond.1; cases hcond.2; cases hoff; rfl
          exact False.elim (hnw (hq ▸ .out r₀ t ch₀ lc))
      · exact hi.frame q hnw)⟩

/-! #### Master `hostInv_step` and `hostInv_run` -/

theorem hostInv_step {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s s' : Config (PC g)} {c : Choice}
    (hi : HostInv g inp w init gh s)
    (hs : step (repHostConfigLaunch g inp w) s c s') :
    ∃ gh', HostInv g inp w init gh' s' := by
  cases hs with
  | deliver hout _ _ _ _ _ _ =>
    rw [hi.pendingNil] at hout; simp at hout
  | @segment a pc seg mem' hpc hcode hown hacc hrun =>
    cases hdec : decodeAgent g a with
    | none => rw [hi.otherNone a hdec] at hpc; simp at hpc
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · have ha : a = cons g r p := (decodeAgent_eq_inl_iff g a r p).mp hdec
        subst ha
        have hAt := hi.consAt r p; rw [hpc] at hAt
        rw [program_cons] at hcode; subst hcode
        cases hcst : gh.cSt r p with
        | initReady =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt; rw [hAt] at hrun ⊢
          simp only [consProg, emptySeg] at hrun ⊢; cases Option.some.inj hrun
          exact hostInv_noop_cons_seg hi (r₀ := r) (p₀ := p) (st' := .gemmWait (chZero g))
            (by simp [repHostConfigLaunch, program_cons, consProg, repCfg, Next.cursor, ConsAt])
            (by rw [hcst]; simp [ConsStage.rank, chZero])
            (by rw [hcst]; simp [ConsStage.barArrivals, chZero])
            (fun ch h => by simp [ConsStage.passedGemmWait, ConsStage.rank, chZero] at h; try omega)
            (fun ch h => by simp [ConsStage.passedLocalRed, ConsStage.rank, chZero] at h; try omega)
            (fun ch h => by simp [ConsStage.passedPreArr, ConsStage.rank, chZero] at h; try omega)
            (fun ch h => by simp [ConsStage.passedPreWait, ConsStage.rank, chZero] at h; try omega)
            (fun _ ch h => by simp [ConsStage.passedPub, ConsStage.rank, chZero] at h; try omega)
            (fun _ ch _ h => by simp [ConsStage.passedPoll, ConsStage.rank, chZero] at h; try omega)
            (fun ch h => by simp [ConsStage.passedPostArr, ConsStage.rank, chZero] at h; try omega)
            (fun ch h => by simp [ConsStage.passedPostWait, ConsStage.rank, chZero] at h; try omega)
            (fun ch h => by simp [ConsStage.passedAR, ConsStage.rank, chZero] at h; try omega)
        | localRed ch₀ =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt; rw [hAt] at hrun ⊢
          simp only [repHostConfigLaunch, program_cons, consProg, repCfg, ↓reduceIte, Next.cursor] at hrun ⊢
          exact hostInv_step_consLocalReduce hi hcst hrun
        | preWaitReady ch₀ =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt; rw [hAt] at hrun ⊢
          simp only [consProg, emptySeg] at hrun ⊢; cases Option.some.inj hrun
          have hStep : ∀ {a : Nat} (ha : a ≠ 5) (haS : a ≤ chunkStride g + 4) (ch : Fin g.C),
              ch.val * chunkStride g + a ≤ (ConsStage.preWait ch₀).rank →
              ch.val * chunkStride g + a ≤ (gh.cSt r p).rank := fun {a} ha haS ch h => by
            rw [hcst]; simp only [ConsStage.rank] at h ⊢
            rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, hle⟩
            · exact le_of_chunk_lt hlt haS
            · omega
          exact hostInv_noop_cons_seg hi (r₀ := r) (p₀ := p) (st' := .preWait ch₀)
            (by simp [repHostConfigLaunch, program_cons, consProg, repCfg, Next.cursor, ConsAt])
            (by rw [hcst]; simp [ConsStage.rank])
            (by rw [hcst]; simp [ConsStage.barArrivals])
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch peer h => hStep (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
        | pubReady ch₀ =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt; rcases hAt with ⟨hch, hp0⟩; rw [hch] at hrun ⊢
          simp only [consProg, emptySeg] at hrun ⊢; cases Option.some.inj hrun
          have hStep : ∀ {a : Nat} (ha : a ≠ 7) (haS : a ≤ chunkStride g + 6) (ch : Fin g.C),
              ch.val * chunkStride g + a ≤ (ConsStage.pub ch₀).rank →
              ch.val * chunkStride g + a ≤ (gh.cSt r p).rank := fun {a} ha haS ch h => by
            rw [hcst]; simp only [ConsStage.rank] at h ⊢
            rcases chunk_eq_or_lt_of_le h (by simp [chunkStride]; try omega) with hlt | ⟨rfl, hle⟩
            · exact le_of_chunk_lt hlt haS
            · omega
          exact hostInv_noop_cons_seg hi (r₀ := r) (p₀ := p) (st' := .pub ch₀)
            (by simp [repHostConfigLaunch, program_cons, consProg, repCfg, hp0, Next.cursor, ConsAt])
            (by rw [hcst]; simp [ConsStage.rank])
            (by rw [hcst]; simp [ConsStage.barArrivals])
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch peer h => hStep (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
        | pollReady ch₀ peer₀ =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt; rcases hAt with ⟨hch, hpeer, hp0⟩; rw [hch, hpeer] at hrun ⊢
          simp only [consProg, emptySeg] at hrun ⊢; cases Option.some.inj hrun
          have hStep : ∀ {a : Nat} (ha : a ≠ 9 + 2 * peer₀.val) (haS : a ≤ chunkStride g + 8 + 2 * peer₀.val) (ch : Fin g.C),
              ch.val * chunkStride g + a ≤ (ConsStage.poll ch₀ peer₀).rank →
              ch.val * chunkStride g + a ≤ (gh.cSt r p).rank := fun {a} ha haS ch h => by
            rw [hcst]; simp only [ConsStage.rank] at h ⊢
            have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (9 + 2 * peer₀.val) := by omega
            rcases chunk_eq_or_lt_of_le h1 (by have := peer₀.isLt; simp [chunkStride]; omega) with hlt | ⟨rfl, hle⟩
            · exact le_of_chunk_lt hlt (by omega)
            · omega
          exact hostInv_noop_cons_seg hi (r₀ := r) (p₀ := p) (st' := .poll ch₀ peer₀)
            (by simp [repHostConfigLaunch, program_cons, consProg, repCfg, hp0, Next.cursor, ConsAt])
            (by rw [hcst]; simp [ConsStage.rank])
            (by rw [hcst]; simp [ConsStage.barArrivals])
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch peer h => hStep (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
        | postArrReady ch₀ =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt; rw [hAt] at hrun ⊢
          simp only [consProg, emptySeg] at hrun ⊢; cases Option.some.inj hrun
          have hStep : ∀ {a : Nat} (ha : a ≠ 9 + 2 * g.R) (haS : a ≤ chunkStride g + 8 + 2 * g.R) (ch : Fin g.C),
              ch.val * chunkStride g + a ≤ (ConsStage.postArr ch₀).rank →
              ch.val * chunkStride g + a ≤ (gh.cSt r p).rank := fun {a} ha haS ch h => by
            rw [hcst]; simp only [ConsStage.rank] at h ⊢
            have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (9 + 2 * g.R) := by omega
            rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨rfl, hle⟩
            · exact le_of_chunk_lt hlt (by omega)
            · omega
          exact hostInv_noop_cons_seg hi (r₀ := r) (p₀ := p) (st' := .postArr ch₀)
            (by simp [repHostConfigLaunch, program_cons, consProg, repCfg, Next.cursor, ConsAt])
            (by rw [hcst]; simp [ConsStage.rank])
            (by rw [hcst]; simp [ConsStage.barArrivals])
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch peer h => hStep (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
        | postWaitReady ch₀ =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt; rw [hAt] at hrun ⊢
          simp only [consProg, emptySeg] at hrun ⊢; cases Option.some.inj hrun
          have hStep : ∀ {a : Nat} (ha : a ≠ 11 + 2 * g.R) (haS : a ≤ chunkStride g + 10 + 2 * g.R) (ch : Fin g.C),
              ch.val * chunkStride g + a ≤ (ConsStage.postWait ch₀).rank →
              ch.val * chunkStride g + a ≤ (gh.cSt r p).rank := fun {a} ha haS ch h => by
            rw [hcst]; simp only [ConsStage.rank] at h ⊢
            have h1 : ch.val * chunkStride g + a ≤ ch₀.val * chunkStride g + (11 + 2 * g.R) := by omega
            rcases chunk_eq_or_lt_of_le h1 (by simp [chunkStride]; try omega) with hlt | ⟨rfl, hle⟩
            · exact le_of_chunk_lt hlt (by omega)
            · omega
          exact hostInv_noop_cons_seg hi (r₀ := r) (p₀ := p) (st' := .postWait ch₀)
            (by simp [repHostConfigLaunch, program_cons, consProg, repCfg, Next.cursor, ConsAt])
            (by rw [hcst]; simp [ConsStage.rank])
            (by rw [hcst]; simp [ConsStage.barArrivals])
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun _ ch peer h => hStep (by omega) (by have := peer.isLt; simp [chunkStride]; omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
            (fun ch h => hStep (by omega) (by simp [chunkStride]; try omega) ch h)
        | arReady ch₀ =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt; rw [hAt] at hrun ⊢
          simp only [consProg] at hrun ⊢
          exact hostInv_step_consAllReduce hi hcst hrun
        | gemmWait _ | preArr _ | preWait _ | pub _ | poll _ _ | postArr _ | postWait _ | done =>
          rw [hcst] at hAt; cases pc <;> simp [ConsAt] at hAt
      · have ha : a = prod g r ch k := (decodeAgent_eq_inr_iff g a r ch k).mp hdec
        subst ha
        have hAt := hi.prodAt r ch k; rw [hpc] at hAt
        rw [program_prod] at hcode; subst hcode
        cases hpst : gh.pSt r ch k with
        | storeReady =>
          rw [hpst] at hAt; cases pc <;> simp [ProdAt] at hAt; rw [hAt] at hrun ⊢
          simp only [prodProg, ↓reduceIte] at hrun ⊢
          exact hostInv_step_prodStore hi hpst hrun
        | pubReady =>
          rw [hpst] at hAt; cases pc <;> simp [ProdAt] at hAt; rw [hAt] at hrun ⊢
          simp only [prodProg, emptySeg] at hrun ⊢; cases Option.some.inj hrun
          exact hostInv_noop_prod_seg hi (r₀ := r) (ch₀ := ch) (k₀ := k) (pst' := .pubWait)
            (by simp [repHostConfigLaunch, program_prod, prodProg, Next.cursor, ProdAt])
            (by simp [hpst, ProdStage.passedStore]) (by simp [hpst, ProdStage.passedCnt])
            (by simp [hpst, ProdStage.isLast]) (by simp [hpst, ProdStage.passedPub])
            ⟨by simp, by simp [hpst]⟩
        | resetReady =>
          rw [hpst] at hAt; cases pc <;> simp [ProdAt] at hAt; rw [hAt] at hrun ⊢
          simp only [repHostConfigLaunch, program_prod, prodProg, ↓reduceIte, Next.cursor] at hrun ⊢
          exact hostInv_step_prodReset hi hpst hrun
        | doneWait =>
          rw [hpst] at hAt; cases pc <;> simp [ProdAt] at hAt
          simp only [prodProg, emptySeg] at hrun ⊢; cases Option.some.inj hrun
          exact hostInv_noop_prod_seg hi (r₀ := r) (ch₀ := ch) (k₀ := k) (pst' := .doneNonLast)
            (by simp [repHostConfigLaunch, program_prod, prodProg, Next.cursor, ProdAt])
            (by simp [hpst, ProdStage.passedStore]) (by simp [hpst, ProdStage.passedCnt])
            (by simp [hpst, ProdStage.isLast]) (by simp [hpst, ProdStage.passedPub])
            ⟨by simp, by simp [hpst]⟩
        | cntWait | pubWait | doneNonLast | doneLast =>
          rw [hpst] at hAt; cases pc <;> simp [ProdAt] at hAt
  | @fire a h t cont m' vs hpc hwithin hfire =>
    cases hdec : decodeAgent g a with
    | none => rw [hi.otherNone a hdec] at hpc; simp at hpc
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · have ha : a = cons g r p := (decodeAgent_eq_inl_iff g a r p).mp hdec
        subst ha
        have hAt := hi.consAt r p; rw [hpc] at hAt
        cases hcst : gh.cSt r p with
        | gemmWait ch₀ =>
          rw [hcst] at hAt; cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | wait _ _ _ _ _ old hread hena =>
              have h1 : old = 1 := by simpa [Cmp.holds] using hena
              subst h1
              exact hostInv_step_consGemmWait hi hcst hread
        | preArr ch₀ =>
          rw [hcst] at hAt; cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | bump =>
              exact hostInv_step_consPreArr hi hcst
        | preWait ch₀ =>
          rw [hcst] at hAt; cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | wait _ _ _ _ _ old hread hena =>
              have hge : (2 * ch₀.val + 1) * g.P ≤
                  Counter.value (repHostConfigLaunch g inp w).initialCount s.trace (gridBar r) := by
                simp only [Machine.count?, gridBar, Option.some.injEq] at hread
                subst hread; exact hena
              exact hostInv_step_consPreWait hi hcst hge
        | pub ch₀ =>
          rw [hcst] at hAt; cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨hp0, rfl, rfl⟩
          subst hp0
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | store =>
              exact hostInv_step_consPub hi hcst
        | poll ch₀ peer₀ =>
          rw [hcst] at hAt; cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨hp0, rfl, rfl⟩
          subst hp0
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | wait _ _ _ _ _ old hread hena =>
              have h1 : old = 1 := by simpa [Cmp.holds] using hena
              subst h1
              exact hostInv_step_consPoll hi hcst hread
        | postArr ch₀ =>
          rw [hcst] at hAt; cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | bump =>
              exact hostInv_step_consPostArr hi hcst
        | postWait ch₀ =>
          rw [hcst] at hAt; cases t with | cons _ _ => simp [ConsAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | wait _ _ _ _ _ old hread hena =>
              have hge : (2 * ch₀.val + 2) * g.P ≤
                  Counter.value (repHostConfigLaunch g inp w).initialCount s.trace (gridBar r) := by
                simp only [Machine.count?, gridBar, Option.some.injEq] at hread
                subst hread; exact hena
              exact hostInv_step_consPostWait hi hcst hge
        | initReady | localRed _ | preWaitReady _ | pubReady _ | pollReady _ _
        | postArrReady _ | postWaitReady _ | arReady _ | done =>
          rw [hcst] at hAt; simp [ConsAt] at hAt
      · have ha : a = prod g r ch k := (decodeAgent_eq_inr_iff g a r ch k).mp hdec
        subst ha
        have hAt := hi.prodAt r ch k; rw [hpc] at hAt
        cases hpst : gh.pSt r ch k with
        | cntWait =>
          rw [hpst] at hAt; cases t with | cons _ _ => simp [ProdAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | update =>
              exact hostInv_step_prodCounter hi hpst
        | pubWait =>
          rw [hpst] at hAt; cases t with | cons _ _ => simp [ProdAt] at hAt | nil =>
          rcases hAt with ⟨rfl, rfl⟩
          cases hfire with
          | cons _ _ _ hf hnil =>
            cases hnil; cases hf with
            | update =>
              exact hostInv_step_prodPublish hi hpst
        | storeReady | pubReady | resetReady | doneWait | doneNonLast | doneLast =>
          rw [hpst] at hAt; simp [ProdAt] at hAt

/-- Reachability theorem: every finite reachable configuration of `repHostConfigLaunch g inp w`
from `ClearedFlags g init` admits a ghost witness satisfying `HostInv`. -/
theorem hostInv_run {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repHostConfigLaunch g inp w) ((repHostConfigLaunch g inp w).initial init) sched final) :
    ∃ gh, HostInv g inp w init gh final := by
  have hgen : ∀ {s f : Config (PC g)} {sc : Schedule},
      (∃ gh, HostInv g inp w init gh s) →
      Run (repHostConfigLaunch g inp w) s sc f →
      ∃ gh, HostInv g inp w init gh f := by
    intro s f sc hinv hr
    induction hr with
    | nil _ => exact hinv
    | cons hs _ ih =>
      obtain ⟨gh, hi⟩ := hinv
      exact ih (hostInv_step hi hs)
  exact hgen ⟨initGhost g, hostInv_init inp w hclr⟩ hrun

end VeriTile.Bench.MoeReduceAR.HostConfigMultiToken


