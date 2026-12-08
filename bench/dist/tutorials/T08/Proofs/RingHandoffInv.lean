import bench.dist.tutorials.T08.Proofs.RingHandoffLaunch

/-!
# Tutorial 08: Parametric All-Schedule Invariant for Single-Node `N = 4` Ring

Establishes the discrete phase abstraction `InvState`, reachable-prefix
invariant `InvAt`, step preservation `inv_step`, and `run_inv` for the 36-actor
`Dist.Launch` of `RingHandoffLaunch.lean` (32 K19 producers + 4 ring consumers
executing `putmem_signal_nbi_block`, NVSHMEM acquire waits, and verbatim S3
`K21.segment`). All proofs use zero trust assumptions (`Trust assumptions: none`).
-/

namespace VeriTile.Bench.T08.RingHandoff

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08

noncomputable section

/-! ## Ring partial sums matching `ringOrder` -/

/-- Exact partial sum carried by segment `s` after ring stage `k : Fin 4`
for column `q : Bool`, matching the exact parenthesization of `ringOrder s`. -/
def partialSum (vals : Fin 4 → Fin 4 → Bool → ℝ) (s : Fin 4) (k : Fin 4) (q : Bool) : ℝ :=
  match k.val with
  | 0 => vals (rankOf s ⟨0, by decide⟩) s q
  | 1 => vals (rankOf s ⟨1, by decide⟩) s q + vals (rankOf s ⟨0, by decide⟩) s q
  | 2 => vals (rankOf s ⟨2, by decide⟩) s q +
          (vals (rankOf s ⟨1, by decide⟩) s q + vals (rankOf s ⟨0, by decide⟩) s q)
  | _ => vals (rankOf s ⟨3, by decide⟩) s q +
          (vals (rankOf s ⟨2, by decide⟩) s q +
            (vals (rankOf s ⟨1, by decide⟩) s q + vals (rankOf s ⟨0, by decide⟩) s q))

theorem partialSum_step (vals : Fin 4 → Fin 4 → Bool → ℝ) (s : Fin 4) (k : Fin 3) (q : Bool) :
    vals (rankOf s ⟨k.val + 1, by omega⟩) s q + partialSum vals s ⟨k.val, by omega⟩ q =
      partialSum vals s ⟨k.val + 1, by omega⟩ q := by
  fin_cases k <;> rfl

theorem partialSum_three_eq_ringOrder (vals : Fin 4 → Fin 4 → Bool → ℝ) (s : Fin 4) (q : Bool) :
    partialSum vals s ⟨3, by decide⟩ q = (ringOrder s).eval (fun r => vals r s q) := by
  rw [ringOrder_eval]; rfl

theorem segOf_fromRank (r : Fin 4) (k : Fin 3) :
    segOf (fromRank r) ⟨k.val, by omega⟩ = segOf r ⟨k.val + 1, by omega⟩ := by
  fin_cases r <;> fin_cases k <;> decide

theorem stageOf_toRank (r s : Fin 4) (k : Fin 3) (h : segOf r ⟨k.val, by omega⟩ = s) :
    stageOf (toRank r) s = ⟨k.val + 1, by omega⟩ := by
  subst h; fin_cases r <;> fin_cases k <;> decide

theorem segOf_three (r : Fin 4) : segOf r ⟨3, by decide⟩ = r := by
  fin_cases r <;> decide

/-! ## Address family disjointness and frame predicate -/

theorem inReg_ne_redReg (s1 s2 : Fin 4) : inReg s1 ≠ redReg s2 := by
  fin_cases s1 <;> fin_cases s2 <;> decide

theorem inReg_ne_outReg (s : Fin 4) : inReg s ≠ outReg := by
  fin_cases s <;> decide

theorem redReg_ne_outReg (s : Fin 4) : redReg s ≠ outReg := by
  fin_cases s <;> decide

theorem inReg_ne_cnt (s : Fin 4) : inReg s ≠ "cnt" := by fin_cases s <;> decide
theorem inReg_ne_inFlag (s : Fin 4) : inReg s ≠ "in_flag" := by fin_cases s <;> decide
theorem inReg_ne_redFlag (s : Fin 4) : inReg s ≠ "red_flag" := by fin_cases s <;> decide
theorem redReg_ne_cnt (s : Fin 4) : redReg s ≠ "cnt" := by fin_cases s <;> decide
theorem redReg_ne_inFlag (s : Fin 4) : redReg s ≠ "in_flag" := by fin_cases s <;> decide
theorem redReg_ne_redFlag (s : Fin 4) : redReg s ≠ "red_flag" := by fin_cases s <;> decide

theorem inAddr_ne_redAddr (r1 s1 r2 s2 : Fin 4) (q1 q2 : Bool) :
    inAddr r1 s1 q1 ≠ redAddr r2 s2 q2 := by
  intro h; exact inReg_ne_redReg s1 s2 (congrArg Addr.region h)

theorem inAddr_ne_outAddr (r1 s1 r2 : Fin 4) (q1 q2 : Bool) :
    inAddr r1 s1 q1 ≠ outAddr r2 q2 := by
  intro h; exact inReg_ne_outReg s1 (congrArg Addr.region h)

theorem inAddr_ne_cntAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    inAddr r1 s1 q1 ≠ cntAddr r2 s2 := by
  intro h; exact inReg_ne_cnt s1 (congrArg Addr.region h)

theorem inAddr_ne_inFlagAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    inAddr r1 s1 q1 ≠ inFlagAddr r2 s2 := by
  intro h; exact inReg_ne_inFlag s1 (congrArg Addr.region h)

theorem inAddr_ne_redFlagAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    inAddr r1 s1 q1 ≠ redFlagAddr r2 s2 := by
  intro h; exact inReg_ne_redFlag s1 (congrArg Addr.region h)

theorem redAddr_ne_outAddr (r1 s1 r2 : Fin 4) (q1 q2 : Bool) :
    redAddr r1 s1 q1 ≠ outAddr r2 q2 := by
  intro h; exact redReg_ne_outReg s1 (congrArg Addr.region h)

theorem redAddr_ne_cntAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    redAddr r1 s1 q1 ≠ cntAddr r2 s2 := by
  intro h; exact redReg_ne_cnt s1 (congrArg Addr.region h)

theorem redAddr_ne_inFlagAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    redAddr r1 s1 q1 ≠ inFlagAddr r2 s2 := by
  intro h; exact redReg_ne_inFlag s1 (congrArg Addr.region h)

theorem redAddr_ne_redFlagAddr (r1 s1 r2 s2 : Fin 4) (q1 : Bool) :
    redAddr r1 s1 q1 ≠ redFlagAddr r2 s2 := by
  intro h; exact redReg_ne_redFlag s1 (congrArg Addr.region h)

theorem outAddr_ne_cntAddr (r1 r2 s2 : Fin 4) (q1 : Bool) :
    outAddr r1 q1 ≠ cntAddr r2 s2 := by
  intro h; exact (by decide : outReg ≠ "cnt") (congrArg Addr.region h)

theorem outAddr_ne_inFlagAddr (r1 r2 s2 : Fin 4) (q1 : Bool) :
    outAddr r1 q1 ≠ inFlagAddr r2 s2 := by
  intro h; exact (by decide : outReg ≠ "in_flag") (congrArg Addr.region h)

theorem outAddr_ne_redFlagAddr (r1 r2 s2 : Fin 4) (q1 : Bool) :
    outAddr r1 q1 ≠ redFlagAddr r2 s2 := by
  intro h; exact (by decide : outReg ≠ "red_flag") (congrArg Addr.region h)

theorem cntAddr_ne_inFlagAddr (r1 s1 r2 s2 : Fin 4) :
    cntAddr r1 s1 ≠ inFlagAddr r2 s2 := by
  intro h; exact (by decide : ("cnt" : RegionName) ≠ "in_flag") (congrArg Addr.region h)

theorem cntAddr_ne_redFlagAddr (r1 s1 r2 s2 : Fin 4) :
    cntAddr r1 s1 ≠ redFlagAddr r2 s2 := by
  intro h; exact (by decide : ("cnt" : RegionName) ≠ "red_flag") (congrArg Addr.region h)

theorem inFlagAddr_ne_redFlagAddr (r1 s1 r2 s2 : Fin 4) :
    inFlagAddr r1 s1 ≠ redFlagAddr r2 s2 := by
  intro h; exact (by decide : ("in_flag" : RegionName) ≠ "red_flag") (congrArg Addr.region h)

/-- Every physical cell that can be modified during `launch w vals`. -/
def WrittenByRing (p : Addr) : Prop :=
  (∃ r s q, p = inAddr r s q) ∨
  (∃ r s q, p = redAddr r s q) ∨
  (∃ r q, p = outAddr r q) ∨
  (∃ r s, p = cntAddr r s) ∨
  (∃ r s, p = inFlagAddr r s) ∨
  (∃ r s, p = redFlagAddr r s)

theorem written_inFlag (r s : Fin 4) : WrittenByRing (inFlagAddr r s) := by
  simp [WrittenByRing]

/-! ## Discrete phase abstraction -/

/-- State of one of the 12 NBI ring transfers `(r : Fin 4, h : Fin 3)`. -/
inductive XferStage where
  | notStarted
  | inFlight (startIdx : Nat)
  | delivered (startIdx delIdx : Nat)
  deriving DecidableEq

/-- Complete discrete phase state of the 36-actor launch and 12 NBI transfers. -/
structure InvState where
  /-- Producer phase in `Fin 6`:
  `0 = ready .prodStore`, `1 = waiting prodRmwEmit`, `2 = ready .prodSet`,
  `3 = waiting prodSetEmit`, `4 = ready .prodStop`, `5 = none`. -/
  stP : Fin 4 → Fin 4 → Bool → Fin 6
  /-- Which producer `q` won the RMW race on `(r, s)` (observed old counter = 1). -/
  winner : Fin 4 → Fin 4 → Option Bool
  /-- Ring consumer phase in `Fin 22` (strictly linear `0 → 1 → ... → 21`). -/
  stR : Fin 4 → Fin 22
  /-- Lifecycle of each of the 12 NBI transfers `ringTransfer r h`. -/
  xfer : Fin 4 → Fin 3 → XferStage

/-- Expected `Config.pc` of producer `prod r s q` at phase `p : Fin 6`. -/
def prodPC (r s : Fin 4) (q : Bool) (p : Fin 6) : Option (Cursor PC) :=
  match p.val with
  | 0 => some (.ready .prodStore)
  | 1 => some (.waiting (prodRmwEmit r s q) [] prodAfterRmw)
  | 2 => some (.ready .prodSet)
  | 3 => some (.waiting (prodSetEmit r s q) [] (fun _ => .prodStop))
  | 4 => some (.ready .prodStop)
  | _ => none

/-- Expected `Config.pc` of ring consumer `ring r` at phase `p : Fin 22`. -/
def ringPC (r : Fin 4) (p : Fin 22) : Option (Cursor PC) :=
  match p.val with
  | 0  => some (.ready (.ringWaitIn ⟨0, by decide⟩))
  | 1  => some (.waiting (waitInEmit r (segOf r ⟨0, by decide⟩)) [] (fun _ => .ringPut0))
  | 2  => some (.ready .ringPut0)
  | 3  => some (.waiting (putEmit r ⟨0, by decide⟩) [] (fun _ => .ringWaitIn ⟨1, by decide⟩))
  | 4  => some (.ready (.ringWaitIn ⟨1, by decide⟩))
  | 5  => some (.waiting (waitInEmit r (segOf r ⟨1, by decide⟩)) [] (fun _ => .ringWaitRed ⟨0, by decide⟩))
  | 6  => some (.ready (.ringWaitRed ⟨0, by decide⟩))
  | 7  => some (.waiting (waitRedEmit r (segOf r ⟨1, by decide⟩)) [] (fun _ => .ringRunK21 ⟨0, by decide⟩))
  | 8  => some (.ready (.ringRunK21 ⟨0, by decide⟩))
  | 9  => some (.waiting (putEmit r ⟨1, by decide⟩) [] (fun _ => .ringWaitIn ⟨2, by decide⟩))
  | 10 => some (.ready (.ringWaitIn ⟨2, by decide⟩))
  | 11 => some (.waiting (waitInEmit r (segOf r ⟨2, by decide⟩)) [] (fun _ => .ringWaitRed ⟨1, by decide⟩))
  | 12 => some (.ready (.ringWaitRed ⟨1, by decide⟩))
  | 13 => some (.waiting (waitRedEmit r (segOf r ⟨2, by decide⟩)) [] (fun _ => .ringRunK21 ⟨1, by decide⟩))
  | 14 => some (.ready (.ringRunK21 ⟨1, by decide⟩))
  | 15 => some (.waiting (putEmit r ⟨2, by decide⟩) [] (fun _ => .ringWaitIn ⟨3, by decide⟩))
  | 16 => some (.ready (.ringWaitIn ⟨3, by decide⟩))
  | 17 => some (.waiting (waitInEmit r (segOf r ⟨3, by decide⟩)) [] (fun _ => .ringWaitRed ⟨2, by decide⟩))
  | 18 => some (.ready (.ringWaitRed ⟨2, by decide⟩))
  | 19 => some (.waiting (waitRedEmit r (segOf r ⟨3, by decide⟩)) [] (fun _ => .ringRunK21 ⟨2, by decide⟩))
  | 20 => some (.ready (.ringRunK21 ⟨2, by decide⟩))
  | _  => none

/-- Phase threshold at which `ring r` has fired `waitInEmit` for stage `k : Fin 4`. -/
def waitInDonePh (k : Fin 4) : Nat :=
  match k.val with
  | 0 => 2
  | 1 => 6
  | 2 => 12
  | _ => 18

/-- Phase threshold at which `ring r` has initiated `putEmit r h` (`h : Fin 3`). -/
def putDonePh (h : Fin 3) : Nat :=
  match h.val with
  | 0 => 4
  | 1 => 10
  | _ => 16

/-- Phase threshold at which `ring r` has fired `waitRedEmit` for stage `k + 1` (`k : Fin 3`). -/
def waitRedDonePh (k : Fin 3) : Nat :=
  match k.val with
  | 0 => 8
  | 1 => 14
  | _ => 20

/-- Phase threshold at which `ring r` has executed `K21` for stage `k + 1` (`k : Fin 3`). -/
def k21DonePh (k : Fin 3) : Nat :=
  match k.val with
  | 0 => 9
  | 1 => 15
  | _ => 21

/-- Producer `q` has completed its `prodStoreSeg` on `(r, s)`. -/
def prodStored (st : InvState) (r s : Fin 4) (q : Bool) : Prop :=
  1 ≤ (st.stP r s q).val

/-- Producer `q` has fired its `prodRmwEmit` on `(r, s)`. -/
def prodRmwed (st : InvState) (r s : Fin 4) (q : Bool) : Prop :=
  2 ≤ (st.stP r s q).val

/-- The winning producer on `(r, s)` has fired `prodSetEmit` (setting `inFlagAddr r s := 1`). -/
def pubDone (st : InvState) (r s : Fin 4) : Prop :=
  ∃ q, st.winner r s = some q ∧ 4 ≤ (st.stP r s q).val

/-- Computable flag value (`0` or `1`) for `inFlagAddr r s`. -/
def inFlagVal (st : InvState) (r s : Fin 4) : Nat :=
  match st.winner r s with
  | some q => if 4 ≤ (st.stP r s q).val then 1 else 0
  | none => 0

theorem inFlagVal_eq_one_iff {st : InvState} {r s : Fin 4} :
    inFlagVal st r s = 1 ↔ pubDone st r s := by
  unfold inFlagVal pubDone
  cases hw : st.winner r s with
  | none => simp
  | some q =>
    by_cases h4 : 4 ≤ (st.stP r s q).val <;> simp [h4]

theorem inFlagVal_eq_zero_iff {st : InvState} {r s : Fin 4} :
    inFlagVal st r s = 0 ↔ ¬ pubDone st r s := by
  unfold inFlagVal pubDone
  cases hw : st.winner r s with
  | none => simp
  | some q =>
    by_cases h4 : 4 ≤ (st.stP r s q).val <;> simp [h4]

/-- Count of producers on `(r, s)` that have fired `prodRmwEmit`. -/
def cntCount (st : InvState) (r s : Fin 4) : Nat :=
  (if 2 ≤ (st.stP r s Bool.false).val then 1 else 0) +
  (if 2 ≤ (st.stP r s Bool.true).val then 1 else 0)

/-! ## History HB helpers -/

/-- Prefix-stable, counting-edge-free subset of `HB` built solely from
program order, transfer delivery, and release/acquire reads-from (`SyncEdge`).
Embeds into signed `HB` via `RingHB.toHB` and never depends on `CountingEdge`
or extra `DirectHB` disjuncts. -/
inductive RingHB {P} (l : Launch P) (h : History) (p : Addr) : Nat → Nat → Prop where
  | po {i j : Nat} {a : Agent} {x y : Occurrence}
      (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
      (hx : x.program? = some a) (hy : y.program? = some a) :
      RingHB l h p i j
  | deliv {i j : Nat} {a : Agent} {t : Transfer} {x : Occurrence}
      (hi : h[i]? = some x) (hj : h[j]? = some (.delivered a t i)) (hlt : i < j)
      (hx : x.event? = some (a, .initiate t)) :
      RingHB l h p i j
  | rf {i j : Nat} {rel acq : Agent × Event} {c : Counter} {m : Mode}
      (edge : SyncEdge l.reach p rel acq)
      (atRel : (h[i]? >>= Occurrence.event?) = some rel)
      (atAcq : (h[j]? >>= Occurrence.event?) = some acq)
      (released : rel.2.releaseOf? = some (c, m)) (source : ReadsFrom h i j c) :
      RingHB l h p i j
  | trans {i j k : Nat} : RingHB l h p i j → RingHB l h p j k → RingHB l h p i k

/-- Embed `RingHB` into the signed `VeriTile.Dist.HB` relation. -/
theorem RingHB.toHB {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (e : RingHB l h p i j) : HB l h p i j := by
  induction e with
  | po hi hj hlt hx hy => exact .single ⟨_, _, hi, hj, hlt, Or.inl ⟨_, hx, hy⟩⟩
  | deliv hi hj hlt hx => exact .single ⟨_, _, hi, hj, hlt, Or.inr (Or.inr (Or.inl ⟨_, _, hx, rfl⟩))⟩
  | rf edge atRel atAcq released source => exact SyncEdge.hb_of_readsFrom edge atRel atAcq released source
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- `RingHB` preserved under appending a suffix to `History`. -/
theorem hb_append {P} {l : Launch P} {h extra : History} {p : Addr} {i j : Nat}
    (he : RingHB l h p i j) : RingHB l (h ++ extra) p i j := by
  induction he with
  | po hi hj hlt hx hy =>
    exact .po (by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi)
      (by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj) hlt hx hy
  | deliv hi hj hlt hx =>
    exact .deliv (by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi)
      (by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj) hlt hx
  | rf edge atRel atAcq released source =>
    obtain ⟨x, hx, ex⟩ := Option.bind_eq_some_iff.mp atRel
    obtain ⟨y, hy, ey⟩ := Option.bind_eq_some_iff.mp atAcq
    have hltH : _ < h.length := (List.getElem?_eq_some_iff.mp hy).1
    refine .rf edge ?_ ?_ released ⟨source.1, ?_, source.2.2⟩
    · rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hx).1, hx]; exact ex
    · rw [List.getElem?_append_left hltH, hy]; exact ey
    · intro k z h1 h2 hk
      rw [List.getElem?_append_left (Nat.lt_trans h2 hltH)] at hk
      exact source.2.1 k z h1 h2 hk
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- Program-order `RingHB` step for any cell `p`. -/
theorem hb_of_programOrder {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    {x y : Occurrence} (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    RingHB l h p i j :=
  .po hi hj hlt hx hy

/-- Initiation-to-delivery `RingHB` step for any cell `p`. -/
theorem hb_of_delivery {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    {t : Transfer} {x : Occurrence} (hi : h[i]? = some x)
    (hj : h[j]? = some (.delivered a t i)) (hlt : i < j)
    (hx : x.event? = some (a, .initiate t)) :
    RingHB l h p i j :=
  .deliv hi hj hlt hx

/-- Both producer CTAs on `(r, s)` have stored and are `RingHB`-before index `j` for every cell `p`. -/
def HBFromBothProds (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (h : History) (r s : Fin 4) (j : Nat) : Prop :=
  ∀ q : Bool, ∃ i : Nat,
    h[i]? = some (.segment (prod r s q) ∅ {inAddr r s q}) ∧
    ∀ p : Addr, RingHB (launch w vals) h p i j

/-- Every producer CTA on `(rankOf s m, s)` for all stages `m ≤ k` is `RingHB`-before index `j`. -/
def HBFromRingPrefix (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (h : History) (s : Fin 4) (k : Fin 4) (j : Nat) : Prop :=
  ∀ m : Fin 4, m.val ≤ k.val → HBFromBothProds w vals h (rankOf s m) s j

theorem hbFromBothProds_append {w vals h extra r s j}
    (hb : HBFromBothProds w vals h r s j) :
    HBFromBothProds w vals (h ++ extra) r s j := by
  intro q
  obtain ⟨i, hi, hHB⟩ := hb q
  exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
    fun p => hb_append (hHB p)⟩

theorem hbFromRingPrefix_append {w vals h extra s k j}
    (hb : HBFromRingPrefix w vals h s k j) :
    HBFromRingPrefix w vals (h ++ extra) s k j :=
  fun m hm => hbFromBothProds_append (hb m hm)

theorem hbFromBothProds_trans {w vals h r s j1 j2}
    (hb : HBFromBothProds w vals h r s j1)
    (hstep : ∀ p : Addr, RingHB (launch w vals) h p j1 j2) :
    HBFromBothProds w vals h r s j2 := by
  intro q
  obtain ⟨i, hi, hHB⟩ := hb q
  exact ⟨i, hi, fun p => (hHB p).trans (hstep p)⟩

theorem hbFromRingPrefix_trans {w vals h s k j1 j2}
    (hb : HBFromRingPrefix w vals h s k j1)
    (hstep : ∀ p : Addr, RingHB (launch w vals) h p j1 j2) :
    HBFromRingPrefix w vals h s k j2 :=
  fun m hm => hbFromBothProds_trans (hb m hm) hstep

/-! ## History classification & access uniqueness for DRF -/

/-- Exact set of occurrences that can ever appear in a reachable history of `launch w vals`. -/
def AllowedOcc (occ : Occurrence) : Prop :=
  (∃ r s q, occ = .segment (prod r s q) ∅ {inAddr r s q}) ∨
  (∃ r s q, occ = .segment (prod r s q) ∅ ∅) ∨
  (∃ r s q, occ = .issued (prod r s q) (prodRmwEmit r s q)) ∨
  (∃ r s q, occ = .issued (prod r s q) (prodSetEmit r s q)) ∨
  (∃ r, occ = .segment (ring r) ∅ ∅) ∨
  (∃ (r : Fin 4) (k : Fin 3), let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    occ = .segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
      redAddr r s Bool.false, redAddr r s Bool.true} outR) ∨
  (∃ (r : Fin 4) (k : Fin 4), occ = .issued (ring r) (waitInEmit r (segOf r k))) ∨
  (∃ (r : Fin 4) (k : Fin 3), occ = .issued (ring r) (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩))) ∨
  (∃ (r : Fin 4) (h : Fin 3), occ = .issued (ring r) (putEmit r h)) ∨
  (∃ (r : Fin 4) (h : Fin 3) (stIdx : Nat), occ = .delivered (ring r) (ringTransfer r h) stIdx)

theorem allowed_ringIdle (r : Fin 4) : AllowedOcc (.segment (ring r) ∅ ∅) := by
  simp [AllowedOcc]

/-! ## Complete reachable-prefix invariant `InvAt` -/

/-- Complete invariant relating a reachable `Config PC` to its discrete `InvState`. -/
structure InvAt (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (st : InvState) (c : Config PC) : Prop where
  /-- Program counters match `st`. -/
  pcProd : ∀ r s q, c.pc (prod r s q) = prodPC r s q (st.stP r s q)
  pcRing : ∀ r, c.pc (ring r) = ringPC r (st.stR r)
  pcOther : ∀ a, (∀ r s q, a ≠ prod r s q) → (∀ r, a ≠ ring r) → c.pc a = none
  /-- Producer winner invariants. -/
  winnerSome : ∀ r s q, st.winner r s = some q →
    2 ≤ (st.stP r s q).val ∧ 2 ≤ (st.stP r s (!q)).val ∧ 4 ≤ (st.stP r s (!q)).val
  winnerNone : ∀ r s, st.winner r s = none →
    ∀ q, (st.stP r s q).val = 0 ∨ (st.stP r s q).val = 1 ∨
      (4 ≤ (st.stP r s q).val ∧ (st.stP r s (!q)).val ≤ 1)
  /-- Ring consumer depends on producer publication and incoming delivery. -/
  ringWaitIn : ∀ (r : Fin 4) (k : Fin 4), waitInDonePh k ≤ (st.stR r).val →
    pubDone st r (segOf r k)
  ringWaitRed : ∀ (r : Fin 4) (k : Fin 3), waitRedDonePh k ≤ (st.stR r).val →
    ∃ sIdx dIdx, st.xfer (fromRank r) k = .delivered sIdx dIdx
  /-- Transfer lifecycle matches `st.stR` and `c.pending`. -/
  xferNotStarted : ∀ (r : Fin 4) (h : Fin 3), (st.stR r).val < putDonePh h ↔
    st.xfer r h = .notStarted
  pendingMem : ∀ o, o ∈ c.pending ↔
    ∃ (r : Fin 4) (h : Fin 3) (sIdx : Nat),
      st.xfer r h = .inFlight sIdx ∧
      o = ⟨ring r, ringTransfer r h, sIdx, none⟩
  pendingNodup : c.pending.Nodup
  /-- Memory values of all 6 cell families + frame on untouched cells. -/
  inCell : ∀ r s q, prodStored st r s q → c.mem.cell (inAddr r s q) = .of .bf16 (some (vals r s q))
  cntCell : ∀ r s, c.mem.cell (cntAddr r s) = .of .nat (cntCount st r s)
  inFlagCell : ∀ r s, c.mem.cell (inFlagAddr r s) = .of .nat (inFlagVal st r s)
  redFlagCell : ∀ r (k : Fin 3),
    let s := segOf r ⟨k.val + 1, by omega⟩
    c.mem.cell (redFlagAddr r s) = .of .nat
      (match st.xfer (fromRank r) k with | .delivered _ _ => 1 | _ => 0)
  redFlagZero0 : ∀ r, c.mem.cell (redFlagAddr r (segOf r ⟨0, by decide⟩)) = .of .nat 0
  redCellDeliv : ∀ (r : Fin 4) (k : Fin 3) (q : Bool),
    let s := segOf r ⟨k.val + 1, by omega⟩
    (∃ sIdx dIdx, st.xfer (fromRank r) k = .delivered sIdx dIdx) →
    (st.stR r).val < k21DonePh k →
    c.mem.cell (redAddr r s q) = .of .bf16 (some (partialSum vals s ⟨k.val, by omega⟩ q))
  redCellK21 : ∀ (r : Fin 4) (k : Fin 2) (q : Bool),
    let s := segOf r ⟨k.val + 1, by omega⟩
    k21DonePh ⟨k.val, by omega⟩ ≤ (st.stR r).val →
    c.mem.cell (redAddr r s q) = .of .bf16 (some (partialSum vals s ⟨k.val + 1, by omega⟩ q))
  outCell : ∀ (r : Fin 4) (q : Bool),
    k21DonePh ⟨2, by decide⟩ ≤ (st.stR r).val →
    c.mem.cell (outAddr r q) = .of .bf16 (some (partialSum vals r ⟨3, by decide⟩ q))
  frameCell : ∀ p, ¬ WrittenByRing p → c.mem.cell p = init.cell p
  /-- K21 CTA launch registers preserved for all 4 ring consumers. -/
  k21Env : RingK21Env c.mem
  /-- History classification and causal HB witnesses. -/
  histAllowed : ∀ (j : Nat) (occ : Occurrence), c.history[j]? = some occ → AllowedOcc occ
  /-- Every producer store has a unique witness index when `prodStored`. -/
  histProdStore : ∀ r s q, prodStored st r s q →
    ∃ i : Nat, c.history[i]? = some (.segment (prod r s q) ∅ {inAddr r s q})
  /-- Every producer RMW has an index HB-after its own store. -/
  histProdRmw : ∀ r s q, prodRmwed st r s q →
    ∃ j : Nat, c.history[j]? = some (.issued (prod r s q) (prodRmwEmit r s q)) ∧
      ∃ i : Nat, c.history[i]? = some (.segment (prod r s q) ∅ {inAddr r s q}) ∧
        ∀ p : Addr, RingHB (launch w vals) c.history p i j
  /-- Winner RMW is HB-after BOTH producers' stores. -/
  histWinnerRmw : ∀ r s q, st.winner r s = some q →
    ∃ j : Nat, c.history[j]? = some (.issued (prod r s q) (prodRmwEmit r s q)) ∧
      HBFromBothProds w vals c.history r s j
  /-- Publication SET is HB-after BOTH producers' stores. -/
  histPubSet : ∀ r s, pubDone st r s →
    ∃ (q : Bool) (j : Nat), c.history[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) ∧
      HBFromBothProds w vals c.history r s j
  /-- Ring `waitIn` is HB-after BOTH local producers' stores. -/
  histWaitIn : ∀ (r : Fin 4) (k : Fin 4), waitInDonePh k ≤ (st.stR r).val →
    ∃ j : Nat, c.history[j]? = some (.issued (ring r) (waitInEmit r (segOf r k))) ∧
      HBFromBothProds w vals c.history r (segOf r k) j
  /-- Ring `waitRed` is HB-after incoming delivery and the upstream ring prefix. -/
  histWaitRed : ∀ (r : Fin 4) (k : Fin 3), waitRedDonePh k ≤ (st.stR r).val →
    ∃ (j sIdx dIdx : Nat),
      st.xfer (fromRank r) k = .delivered sIdx dIdx ∧
      c.history[dIdx]? = some (.delivered (ring (fromRank r)) (ringTransfer (fromRank r) k) sIdx) ∧
      c.history[j]? = some (.issued (ring r) (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩))) ∧
      (∀ p : Addr, RingHB (launch w vals) c.history p dIdx j) ∧
      HBFromRingPrefix w vals c.history (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val, by omega⟩ j
  /-- Ring K21 segment is HB-after incoming delivery, `waitIn`, `waitRed`, and the extended prefix. -/
  histK21 : ∀ (r : Fin 4) (k : Fin 3), k21DonePh k ≤ (st.stR r).val →
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    ∃ (j sIdx dIdx : Nat),
      st.xfer (fromRank r) k = .delivered sIdx dIdx ∧
      c.history[j]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
        redAddr r s Bool.false, redAddr r s Bool.true} outR) ∧
      (∀ p : Addr, RingHB (launch w vals) c.history p dIdx j) ∧
      HBFromRingPrefix w vals c.history s ⟨k.val + 1, by omega⟩ j
  /-- Every initiated transfer (`inFlight` or `delivered`) has its initiation at `sIdx`,
  HB-after stage `h`'s producer/K21 prefix (and stage `h`'s K21 when `h ≥ 1`). -/
  histXferInit : ∀ (r : Fin 4) (h : Fin 3) (sIdx : Nat),
    (st.xfer r h = .inFlight sIdx ∨ ∃ dIdx, st.xfer r h = .delivered sIdx dIdx) →
    c.history[sIdx]? = some (.issued (ring r) (putEmit r h)) ∧
    HBFromRingPrefix w vals c.history (segOf r ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ sIdx ∧
    (∀ (k : Fin 2), h.val = k.val + 1 →
      let s := segOf r ⟨k.val + 1, by omega⟩
      ∃ jK : Nat,
        c.history[jK]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
          redAddr r s Bool.false, redAddr r s Bool.true}
          {redAddr r s Bool.false, redAddr r s Bool.true}) ∧
        ∀ p : Addr, RingHB (launch w vals) c.history p jK sIdx)
  /-- Every delivered transfer has its delivery at `dIdx`, HB-after `sIdx`. -/
  histXferDeliv : ∀ (r : Fin 4) (h : Fin 3) (sIdx dIdx : Nat),
    st.xfer r h = .delivered sIdx dIdx →
    c.history[dIdx]? = some (.delivered (ring r) (ringTransfer r h) sIdx) ∧
    (∀ p : Addr, RingHB (launch w vals) c.history p sIdx dIdx) ∧
    HBFromRingPrefix w vals c.history (segOf r ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ dIdx
  /-- Uniqueness of key history occurrences (for DRF without case explosion). -/
  uniqProdStore : ∀ (j : Nat) r s q,
    c.history[j]? = some (.segment (prod r s q) ∅ {inAddr r s q}) → prodStored st r s q
  uniqProdStoreEq : ∀ (j1 j2 : Nat) r s q,
    c.history[j1]? = some (.segment (prod r s q) ∅ {inAddr r s q}) →
    c.history[j2]? = some (.segment (prod r s q) ∅ {inAddr r s q}) → j1 = j2
  uniqK21 : ∀ (j : Nat) (r : Fin 4) (k : Fin 3),
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    c.history[j]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
      redAddr r s Bool.false, redAddr r s Bool.true} outR) →
    k21DonePh k ≤ (st.stR r).val
  uniqK21Eq : ∀ (j1 j2 : Nat) (r : Fin 4) (k : Fin 3),
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    c.history[j1]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
      redAddr r s Bool.false, redAddr r s Bool.true} outR) →
    c.history[j2]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
      redAddr r s Bool.false, redAddr r s Bool.true} outR) → j1 = j2
  uniqInit : ∀ (j : Nat) (r : Fin 4) (h : Fin 3),
    c.history[j]? = some (.issued (ring r) (putEmit r h)) →
    st.xfer r h = .inFlight j ∨ ∃ dIdx, st.xfer r h = .delivered j dIdx
  uniqDeliv : ∀ (j sIdx : Nat) (r : Fin 4) (h : Fin 3),
    c.history[j]? = some (.delivered (ring r) (ringTransfer r h) sIdx) →
    st.xfer r h = .delivered sIdx j
  uniqPubSet : ∀ (j : Nat) (r s : Fin 4) (q : Bool),
    c.history[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) →
    st.winner r s = some q ∧ 4 ≤ (st.stP r s q).val
  uniqPubSetEq : ∀ (j1 j2 : Nat) (r s : Fin 4) (q1 q2 : Bool),
    c.history[j1]? = some (.issued (prod r s q1) (prodSetEmit r s q1)) →
    c.history[j2]? = some (.issued (prod r s q2) (prodSetEmit r s q2)) →
    j1 = j2 ∧ q1 = q2

/-- Initial `InvState` at launch start. -/
def initInvState : InvState where
  stP _ _ _ := ⟨0, by decide⟩
  winner _ _ := none
  stR _ := ⟨0, by decide⟩
  xfer _ _ := .notStarted

/-- Initial configuration satisfies `InvAt`. -/
theorem init_inv (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (init : DistState)
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    InvAt w vals init initInvState ((launch w vals).initial init) where
  pcProd r s q := by simp [Launch.initial, launch_start_prod, initInvState, prodPC]
  pcRing r := by simp [Launch.initial, launch_start_ring, initInvState, ringPC]
  pcOther a hP hR := by simp [Launch.initial, launch_start_other w vals a hP hR]
  winnerSome _ _ _ h := by simp [initInvState] at h
  winnerNone _ _ _ _ := Or.inl rfl
  ringWaitIn _ k h := by fin_cases k <;> simp [initInvState, waitInDonePh] at h
  ringWaitRed _ k h := by fin_cases k <;> simp [initInvState, waitRedDonePh] at h
  xferNotStarted _ h := by fin_cases h <;> simp [initInvState, putDonePh]
  pendingMem o := by simp [Launch.initial, initInvState]
  pendingNodup := by simp [Launch.initial]
  inCell _ _ _ h := by simp [prodStored, initInvState] at h
  cntCell r s := by simp [Launch.initial, cntCount, initInvState, hClr.cntZero]
  inFlagCell r s := by simp [Launch.initial, inFlagVal, initInvState, hClr.inFlagZero]
  redFlagCell r k := by simp [Launch.initial, initInvState, hClr.redFlagZero]
  redFlagZero0 r := hClr.redFlagZero r _
  redCellDeliv _ _ _ h := by rcases h with ⟨_, _, h⟩; simp [initInvState] at h
  redCellK21 _ k _ h := by fin_cases k <;> simp [initInvState, k21DonePh] at h
  outCell _ _ h := by simp [initInvState, k21DonePh] at h
  frameCell _ _ := rfl
  k21Env := hEnv
  histAllowed _ _ h := by simp [Launch.initial] at h
  histProdStore _ _ _ h := by simp [prodStored, initInvState] at h
  histProdRmw _ _ _ h := by simp [prodRmwed, initInvState] at h
  histWinnerRmw _ _ _ h := by simp [initInvState] at h
  histPubSet _ _ h := by rcases h with ⟨_, h, _⟩; simp [initInvState] at h
  histWaitIn _ k h := by fin_cases k <;> simp [initInvState, waitInDonePh] at h
  histWaitRed _ k h := by fin_cases k <;> simp [initInvState, waitRedDonePh] at h
  histK21 _ k h := by fin_cases k <;> simp [initInvState, k21DonePh] at h
  histXferInit _ _ _ h := by rcases h with h | ⟨_, h⟩ <;> simp [initInvState] at h
  histXferDeliv _ _ _ _ h := by simp [initInvState] at h
  uniqProdStore _ _ _ _ h := by simp [Launch.initial] at h
  uniqProdStoreEq _ _ _ _ _ h := by simp [Launch.initial] at h
  uniqK21 _ _ _ h := by simp [Launch.initial] at h
  uniqK21Eq _ _ _ _ h := by simp [Launch.initial] at h
  uniqInit _ _ _ h := by simp [Launch.initial] at h
  uniqDeliv _ _ _ _ h := by simp [Launch.initial] at h
  uniqPubSet _ _ _ _ h := by simp [Launch.initial] at h
  uniqPubSetEq _ _ _ _ _ _ h := by simp [Launch.initial] at h

/-! ## Helper lemmas for `inv_step` -/

private theorem mem_complete_ringTransfer_accesses {r' : Fin 4} {h' : Fin 3} {ak : AccessKind}
    {p : Addr} {m : Mode} (h : (ak, p, m) ∈ (Event.complete (ringTransfer r' h')).accesses) :
    (ak = .store ∧ m = .plain ∧
      (p = redAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩) Bool.false ∨
       p = redAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩) Bool.true)) ∨
    (ak = .load ∧ m = .plain ∧
      ((h'.val = 0 ∧ (p = inAddr r' (segOf r' ⟨0, by decide⟩) Bool.false ∨
                      p = inAddr r' (segOf r' ⟨0, by decide⟩) Bool.true)) ∨
       (h'.val ≠ 0 ∧ (p = redAddr r' (segOf r' ⟨h'.val, by omega⟩) Bool.false ∨
                      p = redAddr r' (segOf r' ⟨h'.val, by omega⟩) Bool.true)))) ∨
    (ak = .store ∧ m = .shmem .release ∧
      p = redFlagAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩)) := by
  simp only [Event.accesses, ringTransfer, List.mem_append, List.mem_map,
    List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with (⟨p', hp', rfl, rfl, rfl⟩ | hsrc) | hcomp
  · exact Or.inl ⟨rfl, rfl, hp'⟩
  · simp only [↓reduceIte, List.mem_map, Prod.mk.injEq] at hsrc
    by_cases h0 : h'.val = 0
    · simp only [h0, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hsrc
      obtain ⟨p', hp', rfl, rfl, rfl⟩ := hsrc
      exact Or.inr (Or.inl ⟨rfl, rfl, Or.inl ⟨h0, by simpa [h0] using hp'⟩⟩)
    · simp only [h0, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hsrc
      obtain ⟨p', hp', rfl, rfl, rfl⟩ := hsrc
      exact Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨h0, hp'⟩⟩)
  · simp [Bump.accesses] at hcomp
    obtain ⟨rfl, rfl, rfl⟩ := hcomp
    exact Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)

/-- No occurrence in a reachable history writes `inFlagAddr r s` except `prodSetEmit`. -/
theorem allowed_extendsRelease_inFlag {occ : Occurrence} {r s : Fin 4}
    (ha : AllowedOcc occ) (hNotSet : ∀ q, occ ≠ .issued (prod r s q) (prodSetEmit r s q)) :
    occ.extendsRelease (.word (inFlagAddr r s)) := by
  intro ak m hacc hw
  rcases ha with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ | ⟨r', h', sIdx, rfl⟩
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
    exact (inAddr_ne_inFlagAddr r' s' r s q' hacc.symm).elim
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
  · simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    exact (cntAddr_ne_inFlagAddr r' s' r s hacc.2.1.symm).elim
  · simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, hEq, rfl⟩ := hacc
    obtain ⟨rfl, rfl⟩ := inFlagAddr_inj hEq.symm
    exact (hNotSet q' rfl).elim
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
  · cases ak <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    by_cases hk2 : k'.val = 2
    · rw [if_pos hk2] at hacc
      rcases hacc with h1 | h2
      · exact (outAddr_ne_inFlagAddr r' r s Bool.false h1.symm).elim
      · exact (outAddr_ne_inFlagAddr r' r s Bool.true h2.symm).elim
    · rw [if_neg hk2] at hacc
      rcases hacc with h1 | h2
      · exact (redAddr_ne_inFlagAddr r' _ r s Bool.false h1.symm).elim
      · exact (redAddr_ne_inFlagAddr r' _ r s Bool.true h2.symm).elim
  · simp [Occurrence.access, waitInEmit, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, waitRedEmit, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, putEmit, ringTransfer, Event.accesses] at hacc
  · rcases mem_complete_ringTransfer_accesses hacc with
        ⟨_, _, h1 | h2⟩ | ⟨rfl, _, _⟩ | ⟨_, _, hEq⟩
    · exact (redAddr_ne_inFlagAddr _ _ r s Bool.false h1.symm).elim
    · exact (redAddr_ne_inFlagAddr _ _ r s Bool.true h2.symm).elim
    · cases hw
    · exact (inFlagAddr_ne_redFlagAddr r s (toRank r') _ hEq).elim

/-- Every `AllowedOcc` extends a CUDA release sequence on `cntAddr r s` (only `prodRmwEmit` writes it,
and it is a CUDA atomic update). -/
theorem allowed_extendsRelease_cnt {occ : Occurrence} {r s : Fin 4} (ha : AllowedOcc occ) :
    occ.extendsRelease (.word (cntAddr r s)) := by
  intro ak m hacc hw
  rcases ha with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ | ⟨r', h', sIdx, rfl⟩
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
    exact (inAddr_ne_cntAddr r' s' r s q' hacc.symm).elim
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
  · simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc
    exact ⟨rfl, .gpu, .acqRel, rfl⟩
  · simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    exact (cntAddr_ne_inFlagAddr r s r' s' hacc.2.1).elim
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
  · cases ak <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    by_cases hk2 : k'.val = 2
    · rw [if_pos hk2] at hacc
      rcases hacc with h1 | h2
      · exact (outAddr_ne_cntAddr r' r s Bool.false h1.symm).elim
      · exact (outAddr_ne_cntAddr r' r s Bool.true h2.symm).elim
    · rw [if_neg hk2] at hacc
      rcases hacc with h1 | h2
      · exact (redAddr_ne_cntAddr r' _ r s Bool.false h1.symm).elim
      · exact (redAddr_ne_cntAddr r' _ r s Bool.true h2.symm).elim
  · simp [Occurrence.access, waitInEmit, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, waitRedEmit, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, putEmit, ringTransfer, Event.accesses] at hacc
  · rcases mem_complete_ringTransfer_accesses hacc with
        ⟨_, _, h1 | h2⟩ | ⟨rfl, _, _⟩ | ⟨_, _, hEq⟩
    · exact (redAddr_ne_cntAddr _ _ r s Bool.false h1.symm).elim
    · exact (redAddr_ne_cntAddr _ _ r s Bool.true h2.symm).elim
    · cases hw
    · exact (cntAddr_ne_redFlagAddr r s (toRank r') _ hEq).elim

/-- No occurrence in a reachable history writes `redFlagAddr r s` except the unique delivery
of `ringTransfer (fromRank r) k`. -/
theorem allowed_extendsRelease_redFlag {occ : Occurrence} {r : Fin 4} {k : Fin 3}
    (ha : AllowedOcc occ)
    (hNotDel : ∀ sIdx, occ ≠ .delivered (ring (fromRank r)) (ringTransfer (fromRank r) k) sIdx) :
    occ.extendsRelease (.word (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩))) := by
  intro ak m hacc hw
  rcases ha with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ | ⟨r', h', sIdx, rfl⟩
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
    exact (inAddr_ne_redFlagAddr r' s' r _ q' hacc.symm).elim
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
  · simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    exact (cntAddr_ne_redFlagAddr r' s' r _ hacc.2.1.symm).elim
  · simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    exact (inFlagAddr_ne_redFlagAddr r' s' r _ hacc.2.1.symm).elim
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc hw
  · cases ak <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    by_cases hk2 : k'.val = 2
    · rw [if_pos hk2] at hacc
      rcases hacc with h1 | h2
      · exact (outAddr_ne_redFlagAddr r' r _ Bool.false h1.symm).elim
      · exact (outAddr_ne_redFlagAddr r' r _ Bool.true h2.symm).elim
    · rw [if_neg hk2] at hacc
      rcases hacc with h1 | h2
      · exact (redAddr_ne_redFlagAddr r' _ r _ Bool.false h1.symm).elim
      · exact (redAddr_ne_redFlagAddr r' _ r _ Bool.true h2.symm).elim
  · simp [Occurrence.access, waitInEmit, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, waitRedEmit, Event.accesses] at hacc; obtain ⟨rfl, _, _⟩ := hacc; cases hw
  · simp [Occurrence.access, putEmit, ringTransfer, Event.accesses] at hacc
  · rcases mem_complete_ringTransfer_accesses hacc with
        ⟨_, _, h1 | h2⟩ | ⟨rfl, _, _⟩ | ⟨_, _, hEq⟩
    · exact (redAddr_ne_redFlagAddr _ _ r _ Bool.false h1.symm).elim
    · exact (redAddr_ne_redFlagAddr _ _ r _ Bool.true h2.symm).elim
    · cases hw
    · obtain ⟨hrEq, hsEq⟩ := redFlagAddr_inj hEq
      have hr' : r' = fromRank r := by
        rw [← fromRank_toRank r', ← hrEq]
      subst hr'
      have hh' : h' = k := by
        rw [← segOf_fromRank r k] at hsEq
        have h1 : stageOf (fromRank r) (segOf (fromRank r) ⟨h'.val, by omega⟩) =
                  stageOf (fromRank r) (segOf (fromRank r) ⟨k.val, by omega⟩) :=
          congrArg (stageOf (fromRank r)) hsEq.symm
        rw [stageOf_segOf, stageOf_segOf] at h1
        exact Fin.ext (by simpa using congrArg Fin.val h1)
      subst hh'
      exact (hNotDel sIdx rfl).elim

/-- `RingK21Env` is preserved when `DistState.SameLocal (ring r) s s'` for every `r`. -/
theorem ringK21Env_of_sameLocal {s s' : DistState} (h : RingK21Env s)
    (hloc : ∀ r : Fin 4, DistState.SameLocal (ring r) s s') : RingK21Env s' where
  pidZero r := by rw [← hloc r]; exact h.pidZero r
  numPidOne r := by rw [← hloc r]; exact h.numPidOne r
  nTwo r := by rw [← hloc r]; exact h.nTwo r

/-- `RingK21Env` is preserved by `CellWrites.put`. -/
theorem ringK21Env_put (w : CellWrites) {s : DistState} (h : RingK21Env s) (p : Addr) (v : MemCell) :
    RingK21Env (w.put s p v) :=
  ringK21Env_of_sameLocal h (fun r => w.local_frame s p v (ring r))

/-- Single-emission `FireGroup` inversion. -/
theorem fireGroup_singleton_inv {P} {l : Launch P} {a : Agent} {m1 m2 : Machine} {e : Emission}
    {vs : List (Option MemCell)} (fg : FireGroup l a m1 [e] m2 vs) :
    ∃ (mem' : DistState) (pend' : List Outstanding) (v : Option MemCell),
      Fire l m1 e mem' pend' v ∧
      m2 = { mem := mem', history := m1.history ++ [.issued a e], pending := pend' } ∧
      vs = [v] := by
  cases fg with
  | cons _ _ _ fire rest =>
    cases rest
    exact ⟨_, _, _, fire, rfl, rfl⟩

/-- Helper: `c.history` lookup after appending `[x]`. -/
theorem getElem?_append_singleton {α} {xs : List α} {x : α} {j : Nat} {y : α}
    (h : (xs ++ [x])[j]? = some y) :
    (j < xs.length ∧ xs[j]? = some y) ∨ (j = xs.length ∧ y = x) := by
  by_cases hj : j < xs.length
  · rw [List.getElem?_append_left hj] at h; exact Or.inl ⟨hj, h⟩
  · rw [List.getElem?_append_right (Nat.not_lt.mp hj)] at h
    rcases Nat.eq_or_lt_of_le (Nat.not_lt.mp hj) with rfl | hgt
    · simp at h; exact Or.inr ⟨rfl, h.symm⟩
    · have hle : [x].length ≤ j - xs.length := by simp; omega
      rw [List.getElem?_eq_none hle] at h; cases h

end
end VeriTile.Bench.T08.RingHandoff
