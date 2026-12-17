import bench.dist.tutorials.T08.Proofs.RingHandoffNLaunch

/-!
# Tutorial 08: Parametric All-Schedule Invariant for Symbolic-`N` (`2 ≤ N`) Single-Node Ring

Establishes the discrete phase abstraction `InvState`, reachable-prefix
invariant `InvAt`, and release-sequence/frame helpers for the `(2 * N * N + N)`-actor
`Dist.Launch` of `RingHandoffNLaunch.lean`, sitting beside the signed fixed-configuration
`N = 4` invariant in `RingHandoffInv.lean`. All proofs use zero trust assumptions.
-/

namespace VeriTile.Bench.T08.RingHandoffN

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08

noncomputable section

/-! ## Ring partial sums matching `ringOrder` -/

/-- Exact partial sum carried by segment `s` after ring stage `k : Fin N`
for column `q : Bool`, matching the exact parenthesization of `ringOrder hN s`. -/
def partialSum {N : Nat} (vals : Fin N → Fin N → Bool → ℝ) (s : Fin N) (k : Fin N) (q : Bool) : ℝ :=
  (ringOrderStep s k.val k.isLt).eval (fun r => vals r s q)

theorem partialSum_zero {N : Nat} (hN : 2 ≤ N) (vals : Fin N → Fin N → Bool → ℝ)
    (s : Fin N) (q : Bool) :
    partialSum vals s ⟨0, by omega⟩ q = vals (rankOf s ⟨0, by omega⟩) s q := rfl

theorem partialSum_step {N : Nat} (vals : Fin N → Fin N → Bool → ℝ) (s : Fin N)
    (k : Fin (N - 1)) (q : Bool) :
    vals (rankOf s ⟨k.val + 1, by omega⟩) s q + partialSum vals s ⟨k.val, by omega⟩ q =
      partialSum vals s ⟨k.val + 1, by omega⟩ q := rfl

theorem partialSum_last_eq_ringOrder {N : Nat} (hN : 2 ≤ N)
    (vals : Fin N → Fin N → Bool → ℝ) (s : Fin N) (q : Bool) :
    partialSum vals s ⟨N - 1, by omega⟩ q = (ringOrder hN s).eval (fun r => vals r s q) := rfl

/-! ## Address family disjointness and frame predicate -/

theorem inReg_ne_redReg {N : Nat} (s1 s2 : Fin N) : inReg s1 ≠ redReg s2 := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [inReg, redReg] at h1

theorem inReg_ne_outReg {N : Nat} (s : Fin N) : inReg s ≠ outReg := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [inReg, outReg] at h1

theorem redReg_ne_outReg {N : Nat} (s : Fin N) : redReg s ≠ outReg := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [redReg, outReg] at h1

theorem inReg_ne_cnt {N : Nat} (s : Fin N) : inReg s ≠ "cnt" := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [inReg] at h1

theorem inReg_ne_inFlag {N : Nat} (s : Fin N) : inReg s ≠ "in_flag" := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [inReg] at h1

theorem inReg_ne_redFlag {N : Nat} (s : Fin N) : inReg s ≠ "red_flag" := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [inReg] at h1

theorem redReg_ne_cnt {N : Nat} (s : Fin N) : redReg s ≠ "cnt" := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [redReg] at h1

theorem redReg_ne_inFlag {N : Nat} (s : Fin N) : redReg s ≠ "in_flag" := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [redReg] at h1

theorem redReg_ne_redFlag {N : Nat} (s : Fin N) : redReg s ≠ "red_flag" := by
  intro h
  have h1 := congrArg (fun r : RegionName => r.name.toList) h
  simp [redReg] at h1

theorem inAddr_ne_redAddr {N : Nat} (r1 s1 r2 s2 : Fin N) (q1 q2 : Bool) :
    inAddr r1 s1 q1 ≠ redAddr r2 s2 q2 := by
  intro h; exact inReg_ne_redReg s1 s2 (congrArg Addr.region h)

theorem inAddr_ne_outAddr {N : Nat} (r1 s1 r2 : Fin N) (q1 q2 : Bool) :
    inAddr r1 s1 q1 ≠ outAddr r2 q2 := by
  intro h; exact inReg_ne_outReg s1 (congrArg Addr.region h)

theorem inAddr_ne_cntAddr {N : Nat} (r1 s1 r2 s2 : Fin N) (q1 : Bool) :
    inAddr r1 s1 q1 ≠ cntAddr r2 s2 := by
  intro h; exact inReg_ne_cnt s1 (congrArg Addr.region h)

theorem inAddr_ne_inFlagAddr {N : Nat} (r1 s1 r2 s2 : Fin N) (q1 : Bool) :
    inAddr r1 s1 q1 ≠ inFlagAddr r2 s2 := by
  intro h; exact inReg_ne_inFlag s1 (congrArg Addr.region h)

theorem inAddr_ne_redFlagAddr {N : Nat} (r1 s1 r2 s2 : Fin N) (q1 : Bool) :
    inAddr r1 s1 q1 ≠ redFlagAddr r2 s2 := by
  intro h; exact inReg_ne_redFlag s1 (congrArg Addr.region h)

theorem redAddr_ne_outAddr {N : Nat} (r1 s1 r2 : Fin N) (q1 q2 : Bool) :
    redAddr r1 s1 q1 ≠ outAddr r2 q2 := by
  intro h; exact redReg_ne_outReg s1 (congrArg Addr.region h)

theorem redAddr_ne_cntAddr {N : Nat} (r1 s1 r2 s2 : Fin N) (q1 : Bool) :
    redAddr r1 s1 q1 ≠ cntAddr r2 s2 := by
  intro h; exact redReg_ne_cnt s1 (congrArg Addr.region h)

theorem redAddr_ne_inFlagAddr {N : Nat} (r1 s1 r2 s2 : Fin N) (q1 : Bool) :
    redAddr r1 s1 q1 ≠ inFlagAddr r2 s2 := by
  intro h; exact redReg_ne_inFlag s1 (congrArg Addr.region h)

theorem redAddr_ne_redFlagAddr {N : Nat} (r1 s1 r2 s2 : Fin N) (q1 : Bool) :
    redAddr r1 s1 q1 ≠ redFlagAddr r2 s2 := by
  intro h; exact redReg_ne_redFlag s1 (congrArg Addr.region h)

theorem outAddr_ne_cntAddr {N : Nat} (r1 r2 s2 : Fin N) (q1 : Bool) :
    outAddr r1 q1 ≠ cntAddr r2 s2 := by
  intro h; exact (by decide : outReg ≠ "cnt") (congrArg Addr.region h)

theorem outAddr_ne_inFlagAddr {N : Nat} (r1 r2 s2 : Fin N) (q1 : Bool) :
    outAddr r1 q1 ≠ inFlagAddr r2 s2 := by
  intro h; exact (by decide : outReg ≠ "in_flag") (congrArg Addr.region h)

theorem outAddr_ne_redFlagAddr {N : Nat} (r1 r2 s2 : Fin N) (q1 : Bool) :
    outAddr r1 q1 ≠ redFlagAddr r2 s2 := by
  intro h; exact (by decide : outReg ≠ "red_flag") (congrArg Addr.region h)

theorem cntAddr_ne_inFlagAddr {N : Nat} (r1 s1 r2 s2 : Fin N) :
    cntAddr r1 s1 ≠ inFlagAddr r2 s2 := by
  intro h; exact (by decide : ("cnt" : RegionName) ≠ "in_flag") (congrArg Addr.region h)

theorem cntAddr_ne_redFlagAddr {N : Nat} (r1 s1 r2 s2 : Fin N) :
    cntAddr r1 s1 ≠ redFlagAddr r2 s2 := by
  intro h; exact (by decide : ("cnt" : RegionName) ≠ "red_flag") (congrArg Addr.region h)

theorem inFlagAddr_ne_redFlagAddr {N : Nat} (r1 s1 r2 s2 : Fin N) :
    inFlagAddr r1 s1 ≠ redFlagAddr r2 s2 := by
  intro h; exact (by decide : ("in_flag" : RegionName) ≠ "red_flag") (congrArg Addr.region h)

/-- Every physical cell that can be modified during `launch hN w vals`. -/
def WrittenByRing (N : Nat) (p : Addr) : Prop :=
  (∃ r s : Fin N, ∃ q : Bool, p = inAddr r s q) ∨
  (∃ r s : Fin N, ∃ q : Bool, p = redAddr r s q) ∨
  (∃ r : Fin N, ∃ q : Bool, p = outAddr r q) ∨
  (∃ r s : Fin N, p = cntAddr r s) ∨
  (∃ r s : Fin N, p = inFlagAddr r s) ∨
  (∃ r s : Fin N, p = redFlagAddr r s)

theorem written_inFlag {N : Nat} (r s : Fin N) : WrittenByRing N (inFlagAddr r s) := by
  simp [WrittenByRing]

/-! ## Discrete phase abstraction -/

/-- State of one of the `N * (N - 1)` NBI ring transfers `(r : Fin N, h : Fin (N - 1))`. -/
inductive XferStage where
  | notStarted
  | inFlight (startIdx : Nat)
  | delivered (startIdx delIdx : Nat)
  deriving DecidableEq

/-- Complete discrete phase state of the `(2 * N * N + N)`-actor launch and
`N * (N - 1)` NBI transfers. -/
structure InvState (N : Nat) where
  /-- Producer phase in `Fin 6`:
  `0 = ready .prodStore`, `1 = waiting prodRmwEmit`, `2 = ready .prodSet`,
  `3 = waiting prodSetEmit`, `4 = ready .prodStop`, `5 = none`. -/
  stP : Fin N → Fin N → Bool → Fin 6
  /-- Which producer `q` won the RMW race on `(r, s)` (observed old counter = 1). -/
  winner : Fin N → Fin N → Option Bool
  /-- Ring consumer phase in `Fin (6 * N - 2)` (strictly linear `0 → 1 → ... → 6 * N - 3`). -/
  stR : Fin N → Fin (6 * N - 2)
  /-- Lifecycle of each of the `N * (N - 1)` NBI transfers `ringTransfer r h`. -/
  xfer : Fin N → Fin (N - 1) → XferStage

/-- Expected `Config.pc` of producer `prod r s q` at phase `p : Fin 6`. -/
def prodPC {N : Nat} (r s : Fin N) (q : Bool) (p : Fin 6) : Option (Cursor (PC N)) :=
  match p.val with
  | 0 => some (.ready .prodStore)
  | 1 => some (.waiting (prodRmwEmit r s q) [] prodAfterRmw)
  | 2 => some (.ready .prodSet)
  | 3 => some (.waiting (prodSetEmit r s q) [] (fun _ => .prodStop))
  | 4 => some (.ready .prodStop)
  | _ => none

/-- Expected `Config.pc` of ring consumer `ring r` at linear phase `p : Fin (6 * N - 2)`. -/
def ringPC {N : Nat} (hN : 2 ≤ N) (r : Fin N) (p : Fin (6 * N - 2)) : Option (Cursor (PC N)) :=
  if p.val = 0 then
    some (.ready (.ringWaitIn ⟨0, by omega⟩))
  else if p.val = 1 then
    some (.waiting (waitInEmit r (segOf r ⟨0, by omega⟩)) [] (fun _ => .ringPut0))
  else if p.val = 2 then
    some (.ready .ringPut0)
  else if p.val = 3 then
    some (.waiting (putEmit r ⟨0, by omega⟩) [] (fun _ => .ringWaitIn ⟨1, by omega⟩))
  else if p.val = 6 * N - 3 then
    none
  else
    let k : Fin (N - 1) := ⟨(p.val - 4) / 6, by omega⟩
    let s : Fin N := segOf r ⟨k.val + 1, by omega⟩
    match (p.val - 4) % 6 with
    | 0 => some (.ready (.ringWaitIn ⟨k.val + 1, by omega⟩))
    | 1 => some (.waiting (waitInEmit r s) [] (fun _ => .ringWaitRed k))
    | 2 => some (.ready (.ringWaitRed k))
    | 3 => some (.waiting (waitRedEmit r s) [] (fun _ => .ringRunK21 k))
    | 4 => some (.ready (.ringRunK21 k))
    | _ =>
      if hk : k.val + 2 < N then
        some (.waiting (putEmit r ⟨k.val + 1, by omega⟩) [] (fun _ => .ringWaitIn ⟨k.val + 2, hk⟩))
      else none

theorem ringPC_zero {N : Nat} (hN : 2 ≤ N) (r : Fin N) :
    ringPC hN r ⟨0, by omega⟩ = some (.ready (.ringWaitIn ⟨0, by omega⟩)) := by
  simp [ringPC]

theorem ringPC_one {N : Nat} (hN : 2 ≤ N) (r : Fin N) :
    ringPC hN r ⟨1, by omega⟩ =
      some (.waiting (waitInEmit r (segOf r ⟨0, by omega⟩)) [] (fun _ => .ringPut0)) := by
  simp [ringPC]

theorem ringPC_two {N : Nat} (hN : 2 ≤ N) (r : Fin N) :
    ringPC hN r ⟨2, by omega⟩ = some (.ready .ringPut0) := by
  simp [ringPC]

theorem ringPC_three {N : Nat} (hN : 2 ≤ N) (r : Fin N) :
    ringPC hN r ⟨3, by omega⟩ =
      some (.waiting (putEmit r ⟨0, by omega⟩) [] (fun _ => .ringWaitIn ⟨1, by omega⟩)) := by
  simp [ringPC]

theorem ringPC_done {N : Nat} (hN : 2 ≤ N) (r : Fin N) :
    ringPC hN r ⟨6 * N - 3, by omega⟩ = none := by
  have h0 : 6 * N - 3 ≠ 0 := by omega
  have h1 : 6 * N - 3 ≠ 1 := by omega
  have h2 : 6 * N - 3 ≠ 2 := by omega
  have h3 : 6 * N - 3 ≠ 3 := by omega
  simp [ringPC, h0, h1, h2, h3]

theorem ringPC_stage_waitIn {N : Nat} (hN : 2 ≤ N) (r : Fin N) (k : Fin (N - 1)) :
    ringPC hN r ⟨6 * k.val + 4, by omega⟩ =
      some (.ready (.ringWaitIn ⟨k.val + 1, by omega⟩)) := by
  have h0 : 6 * k.val + 4 ≠ 0 := by omega
  have h1 : 6 * k.val + 4 ≠ 1 := by omega
  have h2 : 6 * k.val + 4 ≠ 2 := by omega
  have h3 : 6 * k.val + 4 ≠ 3 := by omega
  have hd : 6 * k.val + 4 ≠ 6 * N - 3 := by omega
  have hdiv : (6 * k.val + 4 - 4) / 6 = k.val := by omega
  have hmod : (6 * k.val + 4 - 4) % 6 = 0 := by omega
  simp only [ringPC, h0, h1, h2, h3, hd, ↓reduceIte, hdiv, hmod]

theorem ringPC_stage_waitIn_wait {N : Nat} (hN : 2 ≤ N) (r : Fin N) (k : Fin (N - 1)) :
    ringPC hN r ⟨6 * k.val + 5, by omega⟩ =
      some (.waiting (waitInEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringWaitRed k)) := by
  have h0 : 6 * k.val + 5 ≠ 0 := by omega
  have h1 : 6 * k.val + 5 ≠ 1 := by omega
  have h2 : 6 * k.val + 5 ≠ 2 := by omega
  have h3 : 6 * k.val + 5 ≠ 3 := by omega
  have hd : 6 * k.val + 5 ≠ 6 * N - 3 := by omega
  have hdiv : (6 * k.val + 5 - 4) / 6 = k.val := by omega
  have hmod : (6 * k.val + 5 - 4) % 6 = 1 := by omega
  simp only [ringPC, h0, h1, h2, h3, hd, ↓reduceIte, hdiv, hmod]

theorem ringPC_stage_waitRed {N : Nat} (hN : 2 ≤ N) (r : Fin N) (k : Fin (N - 1)) :
    ringPC hN r ⟨6 * k.val + 6, by omega⟩ = some (.ready (.ringWaitRed k)) := by
  have h0 : 6 * k.val + 6 ≠ 0 := by omega
  have h1 : 6 * k.val + 6 ≠ 1 := by omega
  have h2 : 6 * k.val + 6 ≠ 2 := by omega
  have h3 : 6 * k.val + 6 ≠ 3 := by omega
  have hd : 6 * k.val + 6 ≠ 6 * N - 3 := by omega
  have hdiv : (6 * k.val + 6 - 4) / 6 = k.val := by omega
  have hmod : (6 * k.val + 6 - 4) % 6 = 2 := by omega
  simp only [ringPC, h0, h1, h2, h3, hd, ↓reduceIte, hdiv, hmod]

theorem ringPC_stage_waitRed_wait {N : Nat} (hN : 2 ≤ N) (r : Fin N) (k : Fin (N - 1)) :
    ringPC hN r ⟨6 * k.val + 7, by omega⟩ =
      some (.waiting (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) [] (fun _ => .ringRunK21 k)) := by
  have h0 : 6 * k.val + 7 ≠ 0 := by omega
  have h1 : 6 * k.val + 7 ≠ 1 := by omega
  have h2 : 6 * k.val + 7 ≠ 2 := by omega
  have h3 : 6 * k.val + 7 ≠ 3 := by omega
  have hd : 6 * k.val + 7 ≠ 6 * N - 3 := by omega
  have hdiv : (6 * k.val + 7 - 4) / 6 = k.val := by omega
  have hmod : (6 * k.val + 7 - 4) % 6 = 3 := by omega
  simp only [ringPC, h0, h1, h2, h3, hd, ↓reduceIte, hdiv, hmod]

theorem ringPC_stage_k21 {N : Nat} (hN : 2 ≤ N) (r : Fin N) (k : Fin (N - 1)) :
    ringPC hN r ⟨6 * k.val + 8, by omega⟩ = some (.ready (.ringRunK21 k)) := by
  have h0 : 6 * k.val + 8 ≠ 0 := by omega
  have h1 : 6 * k.val + 8 ≠ 1 := by omega
  have h2 : 6 * k.val + 8 ≠ 2 := by omega
  have h3 : 6 * k.val + 8 ≠ 3 := by omega
  have hd : 6 * k.val + 8 ≠ 6 * N - 3 := by omega
  have hdiv : (6 * k.val + 8 - 4) / 6 = k.val := by omega
  have hmod : (6 * k.val + 8 - 4) % 6 = 4 := by omega
  simp only [ringPC, h0, h1, h2, h3, hd, ↓reduceIte, hdiv, hmod]

theorem ringPC_stage_put {N : Nat} (hN : 2 ≤ N) (r : Fin N) (k : Fin (N - 2)) :
    ringPC hN r ⟨6 * k.val + 9, by omega⟩ =
      some (.waiting (putEmit r ⟨k.val + 1, by omega⟩) [] (fun _ => .ringWaitIn ⟨k.val + 2, by omega⟩)) := by
  have hk := k.isLt
  have h0 : 6 * k.val + 9 ≠ 0 := by omega
  have h1 : 6 * k.val + 9 ≠ 1 := by omega
  have h2 : 6 * k.val + 9 ≠ 2 := by omega
  have h3 : 6 * k.val + 9 ≠ 3 := by omega
  have hd : 6 * k.val + 9 ≠ 6 * N - 3 := by omega
  have hdiv : (6 * k.val + 9 - 4) / 6 = k.val := by omega
  have hmod : (6 * k.val + 9 - 4) % 6 = 5 := by omega
  have hlt : k.val + 2 < N := by omega
  simp only [ringPC, h0, h1, h2, h3, hd, ↓reduceIte, hdiv, hmod, hlt, ↓reduceDIte]

theorem ringPC_eq_none_iff {N : Nat} (hN : 2 ≤ N) (r : Fin N) (p : Fin (6 * N - 2)) :
    ringPC hN r p = none ↔ p.val = 6 * N - 3 := by
  constructor
  · intro h
    by_contra hne
    have hlt := p.isLt
    unfold ringPC at h
    by_cases h0 : p.val = 0
    · simp [h0] at h
    · by_cases h1 : p.val = 1
      · simp [h1] at h
      · by_cases h2 : p.val = 2
        · simp [h2] at h
        · by_cases h3 : p.val = 3
          · simp [h3] at h
          · simp only [h0, h1, h2, h3, hne, ↓reduceIte] at h
            have hrem : (p.val - 4) % 6 < 6 := Nat.mod_lt _ (by decide)
            match hm : (p.val - 4) % 6 with
            | 0 => simp [hm] at h
            | 1 => simp [hm] at h
            | 2 => simp [hm] at h
            | 3 => simp [hm] at h
            | 4 => simp [hm] at h
            | 5 =>
              have hlt2 : (p.val - 4) / 6 + 2 < N := by omega
              simp [hm, hlt2] at h
            | _ + 6 => omega
  · intro hp
    have hEq : p = ⟨6 * N - 3, by omega⟩ := Fin.ext hp
    rw [hEq]; exact ringPC_done hN r

/-- Phase threshold at which `ring r` has fired `waitInEmit` for stage `k : Fin N`. -/
def waitInDonePh {N : Nat} (k : Fin N) : Nat :=
  if k.val = 0 then 2 else 6 * k.val

/-- Phase threshold at which `ring r` has initiated `putEmit r h` (`h : Fin (N - 1)`). -/
def putDonePh {N : Nat} (h : Fin (N - 1)) : Nat :=
  6 * h.val + 4

/-- Phase threshold at which `ring r` has fired `waitRedEmit` for stage `k + 1` (`k : Fin (N - 1)`). -/
def waitRedDonePh {N : Nat} (k : Fin (N - 1)) : Nat :=
  6 * k.val + 8

/-- Phase threshold at which `ring r` has executed `K21` for stage `k + 1` (`k : Fin (N - 1)`). -/
def k21DonePh {N : Nat} (k : Fin (N - 1)) : Nat :=
  6 * k.val + 9

/-- Producer `q` has completed its `prodStoreSeg` on `(r, s)`. -/
def prodStored {N : Nat} (st : InvState N) (r s : Fin N) (q : Bool) : Prop :=
  1 ≤ (st.stP r s q).val

/-- Producer `q` has fired its `prodRmwEmit` on `(r, s)`. -/
def prodRmwed {N : Nat} (st : InvState N) (r s : Fin N) (q : Bool) : Prop :=
  2 ≤ (st.stP r s q).val

/-- The winning producer on `(r, s)` has fired `prodSetEmit` (setting `inFlagAddr r s := 1`). -/
def pubDone {N : Nat} (st : InvState N) (r s : Fin N) : Prop :=
  ∃ q, st.winner r s = some q ∧ 4 ≤ (st.stP r s q).val

/-- Computable flag value (`0` or `1`) for `inFlagAddr r s`. -/
def inFlagVal {N : Nat} (st : InvState N) (r s : Fin N) : Nat :=
  match st.winner r s with
  | some q => if 4 ≤ (st.stP r s q).val then 1 else 0
  | none => 0

theorem inFlagVal_eq_one_iff {N : Nat} {st : InvState N} {r s : Fin N} :
    inFlagVal st r s = 1 ↔ pubDone st r s := by
  unfold inFlagVal pubDone
  cases hw : st.winner r s with
  | none => simp
  | some q =>
    by_cases h4 : 4 ≤ (st.stP r s q).val <;> simp [h4]

theorem inFlagVal_eq_zero_iff {N : Nat} {st : InvState N} {r s : Fin N} :
    inFlagVal st r s = 0 ↔ ¬ pubDone st r s := by
  unfold inFlagVal pubDone
  cases hw : st.winner r s with
  | none => simp
  | some q =>
    by_cases h4 : 4 ≤ (st.stP r s q).val <;> simp [h4]

/-- Count of producers on `(r, s)` that have fired `prodRmwEmit`. -/
def cntCount {N : Nat} (st : InvState N) (r s : Fin N) : Nat :=
  (if 2 ≤ (st.stP r s Bool.false).val then 1 else 0) +
  (if 2 ≤ (st.stP r s Bool.true).val then 1 else 0)

/-! ## History HB helpers -/

/-- Prefix-stable, counting-edge-free subset of `HB` built solely from
program order, transfer delivery, and release/acquire reads-from (`SyncEdge`).
Embeds into signed `HB` via `RingHB.toHB` and never depends on `CountingEdge`. -/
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

theorem hb_of_programOrder {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    {x y : Occurrence} (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    RingHB l h p i j :=
  .po hi hj hlt hx hy

theorem hb_of_delivery {P} {l : Launch P} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    {t : Transfer} {x : Occurrence} (hi : h[i]? = some x)
    (hj : h[j]? = some (.delivered a t i)) (hlt : i < j)
    (hx : x.event? = some (a, .initiate t)) :
    RingHB l h p i j :=
  .deliv hi hj hlt hx

/-- Both producer CTAs on `(r, s)` have stored and are `RingHB`-before index `j` for every cell `p`. -/
def HBFromBothProds {N : Nat} (hN : 2 ≤ N) (w : CellWrites) (vals : Fin N → Fin N → Bool → ℝ)
    (h : History) (r s : Fin N) (j : Nat) : Prop :=
  ∀ q : Bool, ∃ i : Nat,
    h[i]? = some (.segment (prod r s q) ∅ {inAddr r s q}) ∧
    ∀ p : Addr, RingHB (launch hN w vals) h p i j

/-- Every producer CTA on `(rankOf s m, s)` for all stages `m ≤ k` is `RingHB`-before index `j`. -/
def HBFromRingPrefix {N : Nat} (hN : 2 ≤ N) (w : CellWrites) (vals : Fin N → Fin N → Bool → ℝ)
    (h : History) (s : Fin N) (k : Fin N) (j : Nat) : Prop :=
  ∀ m : Fin N, m.val ≤ k.val → HBFromBothProds hN w vals h (rankOf s m) s j

theorem hbFromBothProds_append {N : Nat} {hN : 2 ≤ N} {w vals h extra r s j}
    (hb : HBFromBothProds hN w vals h r s j) :
    HBFromBothProds hN w vals (h ++ extra) r s j := by
  intro q
  obtain ⟨i, hi, hHB⟩ := hb q
  exact ⟨i, by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hi).1]; exact hi,
    fun p => hb_append (hHB p)⟩

theorem hbFromRingPrefix_append {N : Nat} {hN : 2 ≤ N} {w vals h extra s k j}
    (hb : HBFromRingPrefix hN w vals h s k j) :
    HBFromRingPrefix hN w vals (h ++ extra) s k j :=
  fun m hm => hbFromBothProds_append (hb m hm)

theorem hbFromBothProds_trans {N : Nat} {hN : 2 ≤ N} {w vals h r s j1 j2}
    (hb : HBFromBothProds hN w vals h r s j1)
    (hstep : ∀ p : Addr, RingHB (launch hN w vals) h p j1 j2) :
    HBFromBothProds hN w vals h r s j2 := by
  intro q
  obtain ⟨i, hi, hHB⟩ := hb q
  exact ⟨i, hi, fun p => (hHB p).trans (hstep p)⟩

theorem hbFromRingPrefix_trans {N : Nat} {hN : 2 ≤ N} {w vals h s k j1 j2}
    (hb : HBFromRingPrefix hN w vals h s k j1)
    (hstep : ∀ p : Addr, RingHB (launch hN w vals) h p j1 j2) :
    HBFromRingPrefix hN w vals h s k j2 :=
  fun m hm => hbFromBothProds_trans (hb m hm) hstep

/-! ## History classification & access uniqueness for DRF -/

/-- Exact set of occurrences that can ever appear in a reachable history of `launch hN w vals`. -/
def AllowedOcc (N : Nat) (occ : Occurrence) : Prop :=
  (∃ (r s : Fin N) (q : Bool), occ = .segment (prod r s q) ∅ {inAddr r s q}) ∨
  (∃ (r s : Fin N) (q : Bool), occ = .segment (prod r s q) ∅ ∅) ∨
  (∃ (r s : Fin N) (q : Bool), occ = .issued (prod r s q) (prodRmwEmit r s q)) ∨
  (∃ (r s : Fin N) (q : Bool), occ = .issued (prod r s q) (prodSetEmit r s q)) ∨
  (∃ (r : Fin N), occ = .segment (ring r) ∅ ∅) ∨
  (∃ (r : Fin N) (k : Fin (N - 1)), let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val + 2 = N then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    occ = .segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
      redAddr r s Bool.false, redAddr r s Bool.true} outR) ∨
  (∃ (r : Fin N) (k : Fin N), occ = .issued (ring r) (waitInEmit r (segOf r k))) ∨
  (∃ (r : Fin N) (k : Fin (N - 1)), occ = .issued (ring r) (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩))) ∨
  (∃ (r : Fin N) (h : Fin (N - 1)), occ = .issued (ring r) (putEmit r h)) ∨
  (∃ (r : Fin N) (h : Fin (N - 1)) (stIdx : Nat), occ = .delivered (ring r) (ringTransfer r h) stIdx)

theorem allowed_ringIdle {N : Nat} (r : Fin N) : AllowedOcc N (.segment (ring r) ∅ ∅) := by
  simp [AllowedOcc]

/-! ## Complete reachable-prefix invariant `InvAt` -/

/-- Complete invariant relating a reachable `Config (PC N)` to its discrete `InvState N`. -/
structure InvAt {N : Nat} (hN : 2 ≤ N) (w : CellWrites) (vals : Fin N → Fin N → Bool → ℝ)
    (init : DistState) (st : InvState N) (c : Config (PC N)) : Prop where
  /-- Program counters match `st`. -/
  pcProd : ∀ (r s : Fin N) (q : Bool), c.pc (prod r s q) = prodPC r s q (st.stP r s q)
  pcRing : ∀ (r : Fin N), c.pc (ring r) = ringPC hN r (st.stR r)
  pcOther : ∀ a, (∀ (r s : Fin N) (q : Bool), a ≠ prod r s q) → (∀ (r : Fin N), a ≠ ring r) → c.pc a = none
  /-- Producer winner invariants. -/
  winnerSome : ∀ (r s : Fin N) (q : Bool), st.winner r s = some q →
    2 ≤ (st.stP r s q).val ∧ 2 ≤ (st.stP r s (!q)).val ∧ 4 ≤ (st.stP r s (!q)).val
  winnerNone : ∀ (r s : Fin N), st.winner r s = none →
    ∀ q, (st.stP r s q).val = 0 ∨ (st.stP r s q).val = 1 ∨
      (4 ≤ (st.stP r s q).val ∧ (st.stP r s (!q)).val ≤ 1)
  /-- Ring consumer depends on producer publication and incoming delivery. -/
  ringWaitIn : ∀ (r : Fin N) (k : Fin N), waitInDonePh k ≤ (st.stR r).val →
    pubDone st r (segOf r k)
  ringWaitRed : ∀ (r : Fin N) (k : Fin (N - 1)), waitRedDonePh k ≤ (st.stR r).val →
    ∃ sIdx dIdx, st.xfer (fromRank r) k = .delivered sIdx dIdx
  /-- Transfer lifecycle matches `st.stR` and `c.pending`. -/
  xferNotStarted : ∀ (r : Fin N) (h : Fin (N - 1)), (st.stR r).val < putDonePh h ↔
    st.xfer r h = .notStarted
  pendingMem : ∀ o, o ∈ c.pending ↔
    ∃ (r : Fin N) (h : Fin (N - 1)) (sIdx : Nat),
      st.xfer r h = .inFlight sIdx ∧
      o = ⟨ring r, ringTransfer r h, sIdx, none⟩
  pendingNodup : c.pending.Nodup
  /-- Memory values of all 6 cell families + frame on untouched cells. -/
  inCell : ∀ (r s : Fin N) (q : Bool), prodStored st r s q →
    c.mem.cell (inAddr r s q) = .of .bf16 (some (vals r s q))
  cntCell : ∀ (r s : Fin N), c.mem.cell (cntAddr r s) = .of .nat (cntCount st r s)
  inFlagCell : ∀ (r s : Fin N), c.mem.cell (inFlagAddr r s) = .of .nat (inFlagVal st r s)
  redFlagCell : ∀ (r : Fin N) (k : Fin (N - 1)),
    let s := segOf r ⟨k.val + 1, by omega⟩
    c.mem.cell (redFlagAddr r s) = .of .nat
      (match st.xfer (fromRank r) k with | .delivered _ _ => 1 | _ => 0)
  redFlagZero0 : ∀ (r : Fin N), c.mem.cell (redFlagAddr r (segOf r ⟨0, by omega⟩)) = .of .nat 0
  redCellDeliv : ∀ (r : Fin N) (k : Fin (N - 1)) (q : Bool),
    let s := segOf r ⟨k.val + 1, by omega⟩
    (∃ sIdx dIdx, st.xfer (fromRank r) k = .delivered sIdx dIdx) →
    (st.stR r).val < k21DonePh k →
    c.mem.cell (redAddr r s q) = .of .bf16 (some (partialSum vals s ⟨k.val, by omega⟩ q))
  redCellK21 : ∀ (r : Fin N) (k : Fin (N - 2)) (q : Bool),
    let s := segOf r ⟨k.val + 1, by omega⟩
    k21DonePh (N := N) ⟨k.val, by omega⟩ ≤ (st.stR r).val →
    c.mem.cell (redAddr r s q) = .of .bf16 (some (partialSum vals s ⟨k.val + 1, by omega⟩ q))
  outCell : ∀ (r : Fin N) (q : Bool),
    k21DonePh (N := N) ⟨N - 2, by omega⟩ ≤ (st.stR r).val →
    c.mem.cell (outAddr r q) = .of .bf16 (some (partialSum vals r ⟨N - 1, by omega⟩ q))
  frameCell : ∀ p, ¬ WrittenByRing N p → c.mem.cell p = init.cell p
  /-- K21 CTA launch registers preserved for all `N` ring consumers. -/
  k21Env : RingK21Env N c.mem
  /-- History classification and causal HB witnesses. -/
  histAllowed : ∀ (j : Nat) (occ : Occurrence), c.history[j]? = some occ → AllowedOcc N occ
  /-- Every producer store has a witness index when `prodStored`. -/
  histProdStore : ∀ (r s : Fin N) (q : Bool), prodStored st r s q →
    ∃ i : Nat, c.history[i]? = some (.segment (prod r s q) ∅ {inAddr r s q})
  /-- Every producer RMW has an index HB-after its own store. -/
  histProdRmw : ∀ (r s : Fin N) (q : Bool), prodRmwed st r s q →
    ∃ j : Nat, c.history[j]? = some (.issued (prod r s q) (prodRmwEmit r s q)) ∧
      ∃ i : Nat, c.history[i]? = some (.segment (prod r s q) ∅ {inAddr r s q}) ∧
        ∀ p : Addr, RingHB (launch hN w vals) c.history p i j
  /-- Winner RMW is HB-after BOTH producers' stores. -/
  histWinnerRmw : ∀ (r s : Fin N) (q : Bool), st.winner r s = some q →
    ∃ j : Nat, c.history[j]? = some (.issued (prod r s q) (prodRmwEmit r s q)) ∧
      HBFromBothProds hN w vals c.history r s j
  /-- Publication SET is HB-after BOTH producers' stores. -/
  histPubSet : ∀ (r s : Fin N), pubDone st r s →
    ∃ (q : Bool) (j : Nat), c.history[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) ∧
      HBFromBothProds hN w vals c.history r s j
  /-- Ring `waitIn` is HB-after BOTH local producers' stores. -/
  histWaitIn : ∀ (r : Fin N) (k : Fin N), waitInDonePh k ≤ (st.stR r).val →
    ∃ j : Nat, c.history[j]? = some (.issued (ring r) (waitInEmit r (segOf r k))) ∧
      HBFromBothProds hN w vals c.history r (segOf r k) j
  /-- Ring `waitRed` is HB-after incoming delivery and the upstream ring prefix. -/
  histWaitRed : ∀ (r : Fin N) (k : Fin (N - 1)), waitRedDonePh k ≤ (st.stR r).val →
    ∃ (j sIdx dIdx : Nat),
      st.xfer (fromRank r) k = .delivered sIdx dIdx ∧
      c.history[dIdx]? = some (.delivered (ring (fromRank r)) (ringTransfer (fromRank r) k) sIdx) ∧
      c.history[j]? = some (.issued (ring r) (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩))) ∧
      (∀ p : Addr, RingHB (launch hN w vals) c.history p dIdx j) ∧
      HBFromRingPrefix hN w vals c.history (segOf r ⟨k.val + 1, by omega⟩) ⟨k.val, by omega⟩ j
  /-- Ring K21 segment is HB-after incoming delivery, `waitIn`, `waitRed`, and the extended prefix. -/
  histK21 : ∀ (r : Fin N) (k : Fin (N - 1)), k21DonePh k ≤ (st.stR r).val →
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val + 2 = N then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    ∃ (j sIdx dIdx : Nat),
      st.xfer (fromRank r) k = .delivered sIdx dIdx ∧
      c.history[j]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
        redAddr r s Bool.false, redAddr r s Bool.true} outR) ∧
      (∀ p : Addr, RingHB (launch hN w vals) c.history p dIdx j) ∧
      HBFromRingPrefix hN w vals c.history s ⟨k.val + 1, by omega⟩ j
  /-- Every initiated transfer (`inFlight` or `delivered`) has its initiation at `sIdx`,
  HB-after stage `h`'s producer/K21 prefix (and stage `h`'s K21 when `h ≥ 1`). -/
  histXferInit : ∀ (r : Fin N) (h : Fin (N - 1)) (sIdx : Nat),
    (st.xfer r h = .inFlight sIdx ∨ ∃ dIdx, st.xfer r h = .delivered sIdx dIdx) →
    c.history[sIdx]? = some (.issued (ring r) (putEmit r h)) ∧
    HBFromRingPrefix hN w vals c.history (segOf r ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ sIdx ∧
    (∀ (k : Fin (N - 2)), h.val = k.val + 1 →
      let s := segOf r ⟨k.val + 1, by omega⟩
      ∃ jK : Nat,
        c.history[jK]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
          redAddr r s Bool.false, redAddr r s Bool.true}
          {redAddr r s Bool.false, redAddr r s Bool.true}) ∧
        ∀ p : Addr, RingHB (launch hN w vals) c.history p jK sIdx)
  /-- Every delivered transfer has its delivery at `dIdx`, HB-after `sIdx`. -/
  histXferDeliv : ∀ (r : Fin N) (h : Fin (N - 1)) (sIdx dIdx : Nat),
    st.xfer r h = .delivered sIdx dIdx →
    c.history[dIdx]? = some (.delivered (ring r) (ringTransfer r h) sIdx) ∧
    (∀ p : Addr, RingHB (launch hN w vals) c.history p sIdx dIdx) ∧
    HBFromRingPrefix hN w vals c.history (segOf r ⟨h.val, by omega⟩) ⟨h.val, by omega⟩ dIdx
  /-- Uniqueness of key history occurrences (for DRF without case explosion). -/
  uniqProdStore : ∀ (j : Nat) (r s : Fin N) (q : Bool),
    c.history[j]? = some (.segment (prod r s q) ∅ {inAddr r s q}) → prodStored st r s q
  uniqProdStoreEq : ∀ (j1 j2 : Nat) (r s : Fin N) (q : Bool),
    c.history[j1]? = some (.segment (prod r s q) ∅ {inAddr r s q}) →
    c.history[j2]? = some (.segment (prod r s q) ∅ {inAddr r s q}) → j1 = j2
  uniqK21 : ∀ (j : Nat) (r : Fin N) (k : Fin (N - 1)),
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val + 2 = N then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    c.history[j]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
      redAddr r s Bool.false, redAddr r s Bool.true} outR) →
    k21DonePh k ≤ (st.stR r).val
  uniqK21Eq : ∀ (j1 j2 : Nat) (r : Fin N) (k : Fin (N - 1)),
    let s := segOf r ⟨k.val + 1, by omega⟩
    let outR := if k.val + 2 = N then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    c.history[j1]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
      redAddr r s Bool.false, redAddr r s Bool.true} outR) →
    c.history[j2]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
      redAddr r s Bool.false, redAddr r s Bool.true} outR) → j1 = j2
  uniqInit : ∀ (j : Nat) (r : Fin N) (h : Fin (N - 1)),
    c.history[j]? = some (.issued (ring r) (putEmit r h)) →
    st.xfer r h = .inFlight j ∨ ∃ dIdx, st.xfer r h = .delivered j dIdx
  uniqDeliv : ∀ (j sIdx : Nat) (r : Fin N) (h : Fin (N - 1)),
    c.history[j]? = some (.delivered (ring r) (ringTransfer r h) sIdx) →
    st.xfer r h = .delivered sIdx j
  uniqPubSet : ∀ (j : Nat) (r s : Fin N) (q : Bool),
    c.history[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) →
    st.winner r s = some q ∧ 4 ≤ (st.stP r s q).val
  uniqPubSetEq : ∀ (j1 j2 : Nat) (r s : Fin N) (q1 q2 : Bool),
    c.history[j1]? = some (.issued (prod r s q1) (prodSetEmit r s q1)) →
    c.history[j2]? = some (.issued (prod r s q2) (prodSetEmit r s q2)) →
    j1 = j2 ∧ q1 = q2

/-- Initial `InvState N` at launch start. -/
def initInvState {N : Nat} (hN : 2 ≤ N) : InvState N where
  stP _ _ _ := ⟨0, by decide⟩
  winner _ _ := none
  stR _ := ⟨0, by omega⟩
  xfer _ _ := .notStarted

/-- Initial configuration satisfies `InvAt`. -/
theorem init_inv {N : Nat} (hN : 2 ≤ N) (w : CellWrites) (vals : Fin N → Fin N → Bool → ℝ)
    (init : DistState) (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init) :
    InvAt hN w vals init (initInvState hN) ((launch hN w vals).initial init) where
  pcProd r s q := by simp [Launch.initial, launch_start_prod, initInvState, prodPC]
  pcRing r := by simp [Launch.initial, launch_start_ring, initInvState, ringPC_zero]
  pcOther a hP hR := by simp [Launch.initial, launch_start_other hN w vals a hP hR]
  winnerSome _ _ _ h := by simp [initInvState] at h
  winnerNone _ _ _ _ := Or.inl rfl
  ringWaitIn _ k h := by
    simp only [initInvState, waitInDonePh] at h
    split_ifs at h with hk <;> omega
  ringWaitRed _ k h := by simp [initInvState, waitRedDonePh] at h
  xferNotStarted _ h := by simp [initInvState, putDonePh]
  pendingMem o := by simp [Launch.initial, initInvState]
  pendingNodup := by simp [Launch.initial]
  inCell _ _ _ h := by simp [prodStored, initInvState] at h
  cntCell r s := by simp [Launch.initial, cntCount, initInvState, hClr.cntZero]
  inFlagCell r s := by simp [Launch.initial, inFlagVal, initInvState, hClr.inFlagZero]
  redFlagCell r k := by simp [Launch.initial, initInvState, hClr.redFlagZero]
  redFlagZero0 r := hClr.redFlagZero r _
  redCellDeliv _ _ _ h := by rcases h with ⟨_, _, h⟩; simp [initInvState] at h
  redCellK21 _ k _ h := by simp [initInvState, k21DonePh] at h
  outCell _ _ h := by simp [initInvState, k21DonePh] at h
  frameCell _ _ := rfl
  k21Env := hEnv
  histAllowed _ _ h := by simp [Launch.initial] at h
  histProdStore _ _ _ h := by simp [prodStored, initInvState] at h
  histProdRmw _ _ _ h := by simp [prodRmwed, initInvState] at h
  histWinnerRmw _ _ _ h := by simp [initInvState] at h
  histPubSet _ _ h := by rcases h with ⟨_, h, _⟩; simp [initInvState] at h
  histWaitIn _ k h := by
    simp only [initInvState, waitInDonePh] at h
    split_ifs at h with hk <;> omega
  histWaitRed _ k h := by simp [initInvState, waitRedDonePh] at h
  histK21 _ k h := by simp [initInvState, k21DonePh] at h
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

theorem mem_complete_ringTransfer_accesses {N : Nat} {r' : Fin N} {h' : Fin (N - 1)}
    {ak : AccessKind} {p : Addr} {m : Mode}
    (h : (ak, p, m) ∈ (Event.complete (ringTransfer r' h')).accesses) :
    (ak = .store ∧ m = .plain ∧
      (p = redAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩) Bool.false ∨
       p = redAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩) Bool.true)) ∨
    (ak = .load ∧ m = .plain ∧
      ((h'.val = 0 ∧ (p = inAddr r' (segOf r' ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r'.isLt⟩) Bool.false ∨
                      p = inAddr r' (segOf r' ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) r'.isLt⟩) Bool.true)) ∨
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
theorem allowed_extendsRelease_inFlag {N : Nat} {occ : Occurrence} {r s : Fin N}
    (ha : AllowedOcc N occ) (hNotSet : ∀ q, occ ≠ .issued (prod r s q) (prodSetEmit r s q)) :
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
    by_cases hkLast : k'.val + 2 = N
    · rw [if_pos hkLast] at hacc
      rcases hacc with h1 | h2
      · exact (outAddr_ne_inFlagAddr r' r s Bool.false h1.symm).elim
      · exact (outAddr_ne_inFlagAddr r' r s Bool.true h2.symm).elim
    · rw [if_neg hkLast] at hacc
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
theorem allowed_extendsRelease_cnt {N : Nat} {occ : Occurrence} {r s : Fin N} (ha : AllowedOcc N occ) :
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
    by_cases hkLast : k'.val + 2 = N
    · rw [if_pos hkLast] at hacc
      rcases hacc with h1 | h2
      · exact (outAddr_ne_cntAddr r' r s Bool.false h1.symm).elim
      · exact (outAddr_ne_cntAddr r' r s Bool.true h2.symm).elim
    · rw [if_neg hkLast] at hacc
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
theorem allowed_extendsRelease_redFlag {N : Nat} {occ : Occurrence} {r : Fin N} {k : Fin (N - 1)}
    (ha : AllowedOcc N occ)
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
    by_cases hkLast : k'.val + 2 = N
    · rw [if_pos hkLast] at hacc
      rcases hacc with h1 | h2
      · exact (outAddr_ne_redFlagAddr r' r _ Bool.false h1.symm).elim
      · exact (outAddr_ne_redFlagAddr r' r _ Bool.true h2.symm).elim
    · rw [if_neg hkLast] at hacc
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
theorem ringK21Env_of_sameLocal {N : Nat} {s s' : DistState} (h : RingK21Env N s)
    (hloc : ∀ r : Fin N, DistState.SameLocal (ring r) s s') : RingK21Env N s' where
  pidZero r := by rw [← hloc r]; exact h.pidZero r
  numPidOne r := by rw [← hloc r]; exact h.numPidOne r
  nTwo r := by rw [← hloc r]; exact h.nTwo r

/-- `RingK21Env` is preserved by `CellWrites.put`. -/
theorem ringK21Env_put {N : Nat} (w : CellWrites) {s : DistState} (h : RingK21Env N s)
    (p : Addr) (v : MemCell) :
    RingK21Env N (w.put s p v) :=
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
    · have hle : 1 ≤ j - xs.length := by omega
      rw [List.getElem?_eq_none (by simp; omega)] at h
      cases h

end
end VeriTile.Bench.T08.RingHandoffN
