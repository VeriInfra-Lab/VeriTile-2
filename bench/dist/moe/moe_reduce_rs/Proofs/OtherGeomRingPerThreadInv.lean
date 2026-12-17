import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadLaunch

/-!
# D4 (`moe_reduce_rs`) Issue #1968 (#1590 Parts 2+4): Linear Stage Indexing & Inductive Invariant (`PTGeomInv`)

Defines linear stage cursors (`prodCursorAt`, `ringCursorAt`), parametric CTA barrier arrival and
wait-passed accounting (`barArrOfStep`, `barWaitPassedOfStep`, `all_arrived_of_sum_ge`),
per-occurrence causal history classification (`PTGeomHistEntry`), and the full inductive
all-interleavings invariant `PTGeomInv` (`ptGeomInv_init`).

Preservation (`ptGeomInv_step`, `ptGeomInv_run`) is proved in `OtherGeomRingPerThreadStep.lean`.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

/-- Disjunction right-step helper for multi-branch case lemmas (keeps non-`DirectHB` disjuncts concise). -/
abbrev orR2 {A B C : Prop} (h : C) : A ∨ B ∨ C := .inr (.inr h)

/-! ## 1. Arithmetic & Barrier-Round Disjointness Helpers -/

private theorem mul_add_div_eq {a b B : Nat} (hb : b < B) : (a * B + b) / B = a := by
  have hB : 0 < B := Nat.lt_of_le_of_lt (Nat.zero_le _) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, Nat.zero_add]

private theorem mul_add_mod_eq {a b B : Nat} (hb : b < B) : (a * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

private theorem mul_add_inj {B a₁ b₁ a₂ b₂ : Nat} (hb₁ : b₁ < B) (hb₂ : b₂ < B)
    (h : a₁ * B + b₁ = a₂ * B + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have hq : (a₁ * B + b₁) / B = (a₂ * B + b₂) / B := congrArg (· / B) h
  rw [mul_add_div_eq hb₁, mul_add_div_eq hb₂] at hq
  have hr : (a₁ * B + b₁) % B = (a₂ * B + b₂) % B := congrArg (· % B) h
  rw [mul_add_mod_eq hb₁, mul_add_mod_eq hb₂] at hr
  exact ⟨hq, hr⟩

theorem barriersPerChunk_pos (G : D4Geom) : 0 < barriersPerChunk G := by
  unfold barriersPerChunk; have := G.hRanks; omega

theorem barRoundA_ne_barRoundB (G : D4Geom) (ch₁ ch₂ : Fin G.nChunks)
    (rid₁ rid₂ : Fin G.numRanks) (hpos : 0 < rid₁.val) :
    barRoundA G ch₁ rid₁ ≠ barRoundB G ch₂ rid₂ := by
  intro h
  unfold barRoundA barRoundB at h
  have hsub : ch₁.val * barriersPerChunk G + (3 * rid₁.val - 1) =
      ch₂.val * barriersPerChunk G + 3 * rid₂.val := by omega
  have hb₁ : 3 * rid₁.val - 1 < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₁.isLt; omega
  have hb₂ : 3 * rid₂.val < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₂.isLt; omega
  have ⟨_, hr⟩ := mul_add_inj hb₁ hb₂ hsub
  omega

theorem barRoundA_ne_barRoundC (G : D4Geom) (ch₁ ch₂ : Fin G.nChunks)
    (rid₁ rid₂ : Fin G.numRanks) (hpos : 0 < rid₁.val) :
    barRoundA G ch₁ rid₁ ≠ barRoundC G ch₂ rid₂ := by
  intro h
  unfold barRoundA barRoundC at h
  have hsub : ch₁.val * barriersPerChunk G + (3 * rid₁.val - 1) =
      ch₂.val * barriersPerChunk G + (3 * rid₂.val + 1) := by omega
  have hb₁ : 3 * rid₁.val - 1 < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₁.isLt; omega
  have hb₂ : 3 * rid₂.val + 1 < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₂.isLt; omega
  have ⟨_, hr⟩ := mul_add_inj hb₁ hb₂ hsub
  omega

theorem barRoundB_ne_barRoundC (G : D4Geom) (ch₁ ch₂ : Fin G.nChunks)
    (rid₁ rid₂ : Fin G.numRanks) :
    barRoundB G ch₁ rid₁ ≠ barRoundC G ch₂ rid₂ := by
  intro h
  unfold barRoundB barRoundC at h
  have hsub : ch₁.val * barriersPerChunk G + 3 * rid₁.val =
      ch₂.val * barriersPerChunk G + (3 * rid₂.val + 1) := by omega
  have hb₁ : 3 * rid₁.val < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₁.isLt; omega
  have hb₂ : 3 * rid₂.val + 1 < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₂.isLt; omega
  have ⟨_, hr⟩ := mul_add_inj hb₁ hb₂ hsub
  omega

theorem barRoundA_inj {G : D4Geom} {ch₁ ch₂ : Fin G.nChunks}
    {rid₁ rid₂ : Fin G.numRanks} (hpos₁ : 0 < rid₁.val) (hpos₂ : 0 < rid₂.val)
    (h : barRoundA G ch₁ rid₁ = barRoundA G ch₂ rid₂) : ch₁ = ch₂ ∧ rid₁ = rid₂ := by
  unfold barRoundA at h
  have hsub : ch₁.val * barriersPerChunk G + (3 * rid₁.val - 1) =
      ch₂.val * barriersPerChunk G + (3 * rid₂.val - 1) := by omega
  have hb₁ : 3 * rid₁.val - 1 < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₁.isLt; omega
  have hb₂ : 3 * rid₂.val - 1 < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₂.isLt; omega
  have ⟨hc, hr⟩ := mul_add_inj hb₁ hb₂ hsub
  exact ⟨Fin.ext hc, Fin.ext (by omega)⟩

theorem barRoundB_inj {G : D4Geom} {ch₁ ch₂ : Fin G.nChunks}
    {rid₁ rid₂ : Fin G.numRanks}
    (h : barRoundB G ch₁ rid₁ = barRoundB G ch₂ rid₂) : ch₁ = ch₂ ∧ rid₁ = rid₂ := by
  unfold barRoundB at h
  have hsub : ch₁.val * barriersPerChunk G + 3 * rid₁.val =
      ch₂.val * barriersPerChunk G + 3 * rid₂.val := by omega
  have hb₁ : 3 * rid₁.val < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₁.isLt; omega
  have hb₂ : 3 * rid₂.val < barriersPerChunk G := by
    unfold barriersPerChunk; have := rid₂.isLt; omega
  have ⟨hc, hr⟩ := mul_add_inj hb₁ hb₂ hsub
  exact ⟨Fin.ext hc, Fin.ext (by omega)⟩

/-! ## 2. Linear Stage Indexing (`prodCursorAt`, `ringCursorAt`) -/

/-- Stride per chunk in the per-thread ring linear stage index (`2` for flag wait + `20 * numRanks` for rounds). -/
def chunkStride (G : D4Geom) : Nat := 2 + 20 * G.numRanks

theorem chunkStride_pos (G : D4Geom) : 0 < chunkStride G := by
  unfold chunkStride; omega

/-- Base linear stage index for round `(ch, rid)`. -/
def roundBase (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  ch.val * chunkStride G + 2 + rid.val * 20

/-- Threshold stage index at which thread 0 of ring CTA `(r, pid)` has fired `rsCntRmwEm` for `(ch, rid)`. -/
def ringRmwThresh (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  roundBase G ch rid + 12

/-- Canonical producer cursor at stage `k ∈ 0..7` (`6` = non-last finished, `7` = last finished). -/
def prodCursorAt (G : D4Geom) (persist : Bool) (r : Fin G.numRanks)
    (ch : Fin G.nChunks) (p : Fin G.numProdPerChunk) : Nat → Option (Cursor (RingPTPC G))
  | 0 => some (.ready .prodStore)
  | 1 => some (.waiting (cntRmwEm G r ch p) [] (prodCntCont G))
  | 2 => some (.ready .prodSetFlag)
  | 3 => some (.waiting (flagSetEm G persist r ch p) [] (fun _ => .prodResetCnt))
  | 4 => some (.ready .prodResetCnt)
  | 5 => some (.ready .prodDone)
  | _ => none

/-- Canonical per-thread ring cursor at linear stage `k ∈ 0 .. G.nChunks * chunkStride G + 1`. -/
def ringCursorAt (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (k : Nat) : Option (Cursor (RingPTPC G)) :=
  if hk : k < G.nChunks * chunkStride G then
    let ch : Fin G.nChunks := ⟨k / chunkStride G, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)⟩
    let rem := k % chunkStride G
    if rem = 0 then some (.ready (.rWaitFlag ch))
    else if rem = 1 then
      some (.waiting (waitFlagEm G r pid thr ch) [] (fun _ => .rCompute ch ⟨0, G.numRanks_pos⟩))
    else
      let ridVal := (rem - 2) / 20
      let sub := (rem - 2) % 20
      if hrid : ridVal < G.numRanks then
        let rid : Fin G.numRanks := ⟨ridVal, hrid⟩
        match sub with
        | 0 => some (.ready (.rWaitSig ch rid))
        | 1 => some (.waiting (waitSigEm G r pid thr ch rid) [] (fun _ => .rBarAArr ch rid))
        | 2 => some (.ready (.rBarAArr ch rid))
        | 3 => some (.waiting (barArrEm G r pid thr) [] (fun _ => .rBarAWait ch rid))
        | 4 => some (.ready (.rBarAWait ch rid))
        | 5 => some (.waiting (barWaitEm G T r pid thr (barRoundA G ch rid)) [] (fun _ => .rCompute ch rid))
        | 6 => some (.ready (.rCompute ch rid))
        | 7 => some (.waiting (barArrEm G r pid thr) [] (fun _ => .rBarBWait ch rid))
        | 8 => some (.ready (.rBarBWait ch rid))
        | 9 => some (.waiting (barWaitEm G T r pid thr (barRoundB G ch rid)) []
                 (fun _ => if thr.val == 0 then .rRsRmw ch rid else .rBarCArr ch rid))
        | 10 => some (.ready (.rRsRmw ch rid))
        | 11 => some (.waiting (rsCntRmwEm G r pid thr ch rid) [] (rsCntCont G ch rid))
        | 12 => some (.ready (.rFence ch rid))
        | 13 => some (.waiting (fenceEm G r pid thr) [] (fun _ => .rSignal ch rid))
        | 14 => some (.ready (.rSignal ch rid))
        | 15 => some (.waiting (sigSetEm G r pid thr ch rid) [] (fun _ => .rBarCArr ch rid))
        | 16 => some (.ready (.rBarCArr ch rid))
        | 17 => some (.waiting (barArrEm G r pid thr) [] (fun _ => .rBarCWait ch rid))
        | 18 => some (.ready (.rBarCWait ch rid))
        | _ => some (.waiting (barWaitEm G T r pid thr (barRoundC G ch rid)) [] (fun _ => ringNextPC G thr ch rid))
      else none
  else if k = G.nChunks * chunkStride G then
    some (.ready .rDone)
  else none

theorem ringCursorAt_waitFlag (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (ch : Fin G.nChunks) :
    ringCursorAt G T r pid thr (ch.val * chunkStride G) = some (.ready (.rWaitFlag ch)) := by
  have hlt : ch.val * chunkStride G < G.nChunks * chunkStride G :=
    Nat.mul_lt_mul_of_pos_right ch.isLt (chunkStride_pos G)
  have hq : ch.val * chunkStride G / chunkStride G = ch.val := Nat.mul_div_cancel ch.val (chunkStride_pos G)
  have hr : ch.val * chunkStride G % chunkStride G = 0 := Nat.mul_mod_left ch.val (chunkStride G)
  simp [ringCursorAt, hlt, hq, hr]

theorem ringCursorAt_waitFlagW (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (ch : Fin G.nChunks) :
    ringCursorAt G T r pid thr (ch.val * chunkStride G + 1) =
      some (.waiting (waitFlagEm G r pid thr ch) [] (fun _ => .rCompute ch ⟨0, G.numRanks_pos⟩)) := by
  have h1 : 1 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
  have hlt : ch.val * chunkStride G + 1 < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (ch.val * chunkStride G + 1) / chunkStride G = ch.val := mul_add_div_eq h1
  have hr : (ch.val * chunkStride G + 1) % chunkStride G = 1 := mul_add_mod_eq h1
  simp [ringCursorAt, hlt, hq, hr]

theorem ringCursorAt_round (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) (sub : Nat) (hsub : sub < 20) :
    ringCursorAt G T r pid thr (roundBase G ch rid + sub) =
      match sub with
      | 0 => some (.ready (.rWaitSig ch rid))
      | 1 => some (.waiting (waitSigEm G r pid thr ch rid) [] (fun _ => .rBarAArr ch rid))
      | 2 => some (.ready (.rBarAArr ch rid))
      | 3 => some (.waiting (barArrEm G r pid thr) [] (fun _ => .rBarAWait ch rid))
      | 4 => some (.ready (.rBarAWait ch rid))
      | 5 => some (.waiting (barWaitEm G T r pid thr (barRoundA G ch rid)) [] (fun _ => .rCompute ch rid))
      | 6 => some (.ready (.rCompute ch rid))
      | 7 => some (.waiting (barArrEm G r pid thr) [] (fun _ => .rBarBWait ch rid))
      | 8 => some (.ready (.rBarBWait ch rid))
      | 9 => some (.waiting (barWaitEm G T r pid thr (barRoundB G ch rid)) []
               (fun _ => if thr.val == 0 then .rRsRmw ch rid else .rBarCArr ch rid))
      | 10 => some (.ready (.rRsRmw ch rid))
      | 11 => some (.waiting (rsCntRmwEm G r pid thr ch rid) [] (rsCntCont G ch rid))
      | 12 => some (.ready (.rFence ch rid))
      | 13 => some (.waiting (fenceEm G r pid thr) [] (fun _ => .rSignal ch rid))
      | 14 => some (.ready (.rSignal ch rid))
      | 15 => some (.waiting (sigSetEm G r pid thr ch rid) [] (fun _ => .rBarCArr ch rid))
      | 16 => some (.ready (.rBarCArr ch rid))
      | 17 => some (.waiting (barArrEm G r pid thr) [] (fun _ => .rBarCWait ch rid))
      | 18 => some (.ready (.rBarCWait ch rid))
      | _ => some (.waiting (barWaitEm G T r pid thr (barRoundC G ch rid)) [] (fun _ => ringNextPC G thr ch rid)) := by
  have hrem_lt : 2 + rid.val * 20 + sub < chunkStride G := by
    unfold chunkStride; have := rid.isLt; omega
  have heq_arg : roundBase G ch rid + sub = ch.val * chunkStride G + (2 + rid.val * 20 + sub) := by
    unfold roundBase; omega
  have hlt : roundBase G ch rid + sub < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (roundBase G ch rid + sub) / chunkStride G = ch.val := by
    rw [heq_arg]; exact mul_add_div_eq hrem_lt
  have hr : (roundBase G ch rid + sub) % chunkStride G = 2 + rid.val * 20 + sub := by
    rw [heq_arg]; exact mul_add_mod_eq hrem_lt
  have hdiv20 : (2 + rid.val * 20 + sub - 2) / 20 = rid.val := by
    have : 2 + rid.val * 20 + sub - 2 = rid.val * 20 + sub := by omega
    rw [this]; exact mul_add_div_eq hsub
  have hmod20 : (2 + rid.val * 20 + sub - 2) % 20 = sub := by
    have : 2 + rid.val * 20 + sub - 2 = rid.val * 20 + sub := by omega
    rw [this]; exact mul_add_mod_eq hsub
  have hne1 : 2 + rid.val * 20 + sub ≠ 1 := by omega
  have hne0 : 2 + rid.val * 20 + sub ≠ 0 := by omega
  simp only [ringCursorAt, hlt, ↓reduceDIte, hq, hr, hne0, hne1, ↓reduceIte, hdiv20, hmod20, rid.isLt, Fin.eta]
  rcases sub with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ <;> rfl

/-- Step index landed on after firing `barWaitEm ... (barRoundC G ch rid)` at `roundBase G ch rid + 19`. -/
def ringNextStep (G : D4Geom) {T : Nat} (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) : Nat :=
  if rid.val + 1 < G.numRanks then
    if thr.val == 0 then roundBase G ch rid + 20 else roundBase G ch rid + 22
  else
    roundBase G ch rid + 20

theorem ringCursorAt_next (G : D4Geom) {T : Nat} (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    ringCursorAt G T r pid thr (ringNextStep G thr ch rid) = some (.ready (ringNextPC G thr ch rid)) := by
  unfold ringNextStep ringNextPC
  by_cases hrid : rid.val + 1 < G.numRanks
  · simp only [hrid, ↓reduceDIte, ↓reduceIte]
    cases h0 : (thr.val == 0) <;> simp only [↓reduceIte, Bool.false_eq_true]
    · have hidx : roundBase G ch rid + 22 = roundBase G ch ⟨rid.val + 1, hrid⟩ + 2 := by
        unfold roundBase; dsimp only; omega
      rw [hidx]; exact ringCursorAt_round G T r pid thr ch ⟨rid.val + 1, hrid⟩ 2 (by omega)
    · have hidx : roundBase G ch rid + 20 = roundBase G ch ⟨rid.val + 1, hrid⟩ + 0 := by
        unfold roundBase; dsimp only; omega
      rw [hidx]; exact ringCursorAt_round G T r pid thr ch ⟨rid.val + 1, hrid⟩ 0 (by omega)
  · simp only [hrid, ↓reduceDIte, ↓reduceIte]
    have hridLast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
    have hidx : roundBase G ch rid + 20 = (ch.val + 1) * chunkStride G := by
      unfold roundBase chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
    rw [hidx]
    by_cases hch : ch.val + 1 < G.nChunks
    · simp only [hch, ↓reduceDIte]
      exact ringCursorAt_waitFlag G T r pid thr ⟨ch.val + 1, hch⟩
    · simp only [hch, ↓reduceDIte]
      have hchLast : ch.val + 1 = G.nChunks := by have := ch.isLt; omega
      rw [hchLast]; unfold ringCursorAt; simp

theorem ringCursorAt_done (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) :
    ringCursorAt G T r pid thr (G.nChunks * chunkStride G) = some (.ready .rDone) := by
  unfold ringCursorAt; simp

theorem ringCursorAt_none (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) :
    ringCursorAt G T r pid thr (G.nChunks * chunkStride G + 1) = none := by
  unfold ringCursorAt; simp

theorem ringCursorAt_eq_none_iff (G : D4Geom) (T : Nat) (r : Fin G.numRanks) (pid : Fin G.numRingCtas)
    (thr : Fin T) {k : Nat} (hk : k ≤ G.nChunks * chunkStride G + 1) :
    ringCursorAt G T r pid thr k = none ↔ k = G.nChunks * chunkStride G + 1 := by
  constructor
  · intro h
    by_cases hlt : k < G.nChunks * chunkStride G
    · unfold ringCursorAt at h
      simp only [hlt, ↓reduceDIte] at h
      split at h
      · cases h
      · split at h
        · cases h
        · have hrem : k % chunkStride G < 2 + 20 * G.numRanks := Nat.mod_lt _ (chunkStride_pos G)
          have hrid : (k % chunkStride G - 2) / 20 < G.numRanks :=
            Nat.div_lt_of_lt_mul (by omega)
          simp only [hrid, ↓reduceDIte] at h
          generalize (k % chunkStride G - 2) % 20 = sub at h
          rcases sub with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ <;> cases h
    · by_cases heq : k = G.nChunks * chunkStride G
      · rw [heq, ringCursorAt_done] at h; cases h
      · omega
  · rintro rfl; exact ringCursorAt_none G T r pid thr

/-- Exhaustive case split when `ringCursorAt G T r pid thr k = some (.ready pc)`. -/
theorem ringCursorAt_ready_cases {G : D4Geom} {T : Nat} {r : Fin G.numRanks} {pid : Fin G.numRingCtas}
    {thr : Fin T} {k : Nat} {pc : RingPTPC G}
    (hk : k ≤ G.nChunks * chunkStride G + 1)
    (hno0 : ∀ ch : Fin G.nChunks, ¬ (ch.val * chunkStride G + 2 ≤ k ∧ k < ch.val * chunkStride G + 8))
    (hskip : thr.val ≠ 0 → ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      k ≠ roundBase G ch rid ∧ k ≠ roundBase G ch rid + 1 ∧
      ¬ (roundBase G ch rid + 10 ≤ k ∧ k < roundBase G ch rid + 16))
    (h : ringCursorAt G T r pid thr k = some (.ready pc)) :
    (∃ ch : Fin G.nChunks, k = ch.val * chunkStride G ∧ pc = .rWaitFlag ch) ∨
    (∃ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      (0 < rid.val ∧ thr.val = 0 ∧ k = roundBase G ch rid ∧ pc = .rWaitSig ch rid) ∨
      (0 < rid.val ∧ k = roundBase G ch rid + 2 ∧ pc = .rBarAArr ch rid) ∨
      (0 < rid.val ∧ k = roundBase G ch rid + 4 ∧ pc = .rBarAWait ch rid) ∨
      (k = roundBase G ch rid + 6 ∧ pc = .rCompute ch rid) ∨
      (k = roundBase G ch rid + 8 ∧ pc = .rBarBWait ch rid) ∨
      (thr.val = 0 ∧ k = roundBase G ch rid + 10 ∧ pc = .rRsRmw ch rid) ∨
      (thr.val = 0 ∧ k = roundBase G ch rid + 12 ∧ pc = .rFence ch rid) ∨
      (thr.val = 0 ∧ k = roundBase G ch rid + 14 ∧ pc = .rSignal ch rid) ∨
      (k = roundBase G ch rid + 16 ∧ pc = .rBarCArr ch rid) ∨
      (k = roundBase G ch rid + 18 ∧ pc = .rBarCWait ch rid)) ∨
    (k = G.nChunks * chunkStride G ∧ pc = .rDone) := by
  by_cases hlt : k < G.nChunks * chunkStride G
  · let ch : Fin G.nChunks := ⟨k / chunkStride G, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)⟩
    have hrem_lt : k % chunkStride G < chunkStride G := Nat.mod_lt _ (chunkStride_pos G)
    have hdivmod : k = ch.val * chunkStride G + k % chunkStride G := by
      dsimp only [ch]; rw [Nat.mul_comm]; exact (Nat.div_add_mod k (chunkStride G)).symm
    by_cases hr0 : k % chunkStride G = 0
    · have hk_eq : k = ch.val * chunkStride G := by omega
      rw [hk_eq, ringCursorAt_waitFlag] at h; cases h
      exact .inl ⟨ch, hk_eq, rfl⟩
    · by_cases hr1 : k % chunkStride G = 1
      · have hk_eq : k = ch.val * chunkStride G + 1 := by omega
        rw [hk_eq, ringCursorAt_waitFlagW] at h; cases h
      · have hrid_lt : (k % chunkStride G - 2) / 20 < G.numRanks := by
          have hrem2 : k % chunkStride G < 2 + 20 * G.numRanks := hrem_lt
          exact Nat.div_lt_of_lt_mul (by omega)
        let rid : Fin G.numRanks := ⟨(k % chunkStride G - 2) / 20, hrid_lt⟩
        have hsub_lt0 : (k % chunkStride G - 2) % 20 < 20 := Nat.mod_lt _ (by decide)
        have hk_eq0 : k = roundBase G ch rid + (k % chunkStride G - 2) % 20 := by
          unfold roundBase; dsimp only [rid]
          have hdm := Nat.div_add_mod (k % chunkStride G - 2) 20
          omega
        generalize (k % chunkStride G - 2) % 20 = sub at hsub_lt0 hk_eq0
        rw [hk_eq0, ringCursorAt_round G T r pid thr ch rid sub hsub_lt0] at h
        have hpos_of_lt6 : sub < 6 → 0 < rid.val := fun hs => by
          by_contra h0; have hr0' : rid.val = 0 := by omega
          apply hno0 ch; unfold roundBase at hk_eq0; rw [hr0'] at hk_eq0; omega
        have ht0_of_0 : sub = 0 → thr.val = 0 := fun hs => by
          by_contra hne; exact (hskip hne ch rid).1 (by rw [hk_eq0, hs]; omega)
        have ht0_of_10_14 : 10 ≤ sub → sub < 16 → thr.val = 0 := fun h1 h2 => by
          by_contra hne; exact (hskip hne ch rid).2.2 ⟨by rw [hk_eq0]; omega, by rw [hk_eq0]; omega⟩
        rcases sub with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ <;>
          (try (omega)) <;> (try dsimp only at h; try cases h)
        · exact .inr (.inl ⟨ch, rid, .inl ⟨hpos_of_lt6 (by omega), ht0_of_0 rfl, by rw [hk_eq0]; omega, rfl⟩⟩)
        · exact .inr (.inl ⟨ch, rid, .inr (.inl ⟨hpos_of_lt6 (by omega), hk_eq0, rfl⟩)⟩)
        · exact .inr (.inl ⟨ch, rid, .inr (.inr (.inl ⟨hpos_of_lt6 (by omega), hk_eq0, rfl⟩))⟩)
        · exact .inr (.inl ⟨ch, rid, .inr (.inr (.inr (.inl ⟨hk_eq0, rfl⟩)))⟩)
        · exact .inr (.inl ⟨ch, rid, orR2 (.inr (.inr (.inl ⟨hk_eq0, rfl⟩)))⟩)
        · exact .inr (.inl ⟨ch, rid, orR2 (.inr (.inr (.inr (.inl ⟨ht0_of_10_14 (by omega) (by omega), hk_eq0, rfl⟩))))⟩)
        · exact .inr (.inl ⟨ch, rid, orR2 (orR2 (.inr (.inr (.inl ⟨ht0_of_10_14 (by omega) (by omega), hk_eq0, rfl⟩))))⟩)
        · exact .inr (.inl ⟨ch, rid, orR2 (orR2 (.inr (.inr (.inr (.inl ⟨ht0_of_10_14 (by omega) (by omega), hk_eq0, rfl⟩)))))⟩)
        · exact .inr (.inl ⟨ch, rid, orR2 (orR2 (orR2 (.inr (.inr (.inl ⟨hk_eq0, rfl⟩)))))⟩)
        · exact .inr (.inl ⟨ch, rid, orR2 (orR2 (orR2 (.inr (.inr (.inr ⟨hk_eq0, rfl⟩)))))⟩)
  · by_cases heq : k = G.nChunks * chunkStride G
    · rw [heq, ringCursorAt_done] at h; cases h
      exact .inr (.inr ⟨heq, rfl⟩)
    · have hk1 : k = G.nChunks * chunkStride G + 1 := by omega
      rw [hk1, ringCursorAt_none] at h; cases h

/-- Exhaustive case split when `ringCursorAt G T r pid thr k = some (.waiting e es cont)`. -/
theorem ringCursorAt_waiting_cases {G : D4Geom} {T : Nat} {r : Fin G.numRanks} {pid : Fin G.numRingCtas}
    {thr : Fin T} {k : Nat} {e : Emission} {es : List Emission} {cont : List (Option MemCell) → RingPTPC G}
    (hk : k ≤ G.nChunks * chunkStride G + 1)
    (hno0 : ∀ ch : Fin G.nChunks, ¬ (ch.val * chunkStride G + 2 ≤ k ∧ k < ch.val * chunkStride G + 8))
    (hskip : thr.val ≠ 0 → ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      k ≠ roundBase G ch rid ∧ k ≠ roundBase G ch rid + 1 ∧
      ¬ (roundBase G ch rid + 10 ≤ k ∧ k < roundBase G ch rid + 16))
    (h : ringCursorAt G T r pid thr k = some (.waiting e es cont)) :
    (∃ ch : Fin G.nChunks, k = ch.val * chunkStride G + 1 ∧
      e = waitFlagEm G r pid thr ch ∧ es = [] ∧ cont = (fun _ => .rCompute ch ⟨0, G.numRanks_pos⟩)) ∨
    (∃ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      (0 < rid.val ∧ thr.val = 0 ∧ k = roundBase G ch rid + 1 ∧
        e = waitSigEm G r pid thr ch rid ∧ es = [] ∧ cont = (fun _ => .rBarAArr ch rid)) ∨
      (0 < rid.val ∧ k = roundBase G ch rid + 3 ∧
        e = barArrEm G r pid thr ∧ es = [] ∧ cont = (fun _ => .rBarAWait ch rid)) ∨
      (0 < rid.val ∧ k = roundBase G ch rid + 5 ∧
        e = barWaitEm G T r pid thr (barRoundA G ch rid) ∧ es = [] ∧ cont = (fun _ => .rCompute ch rid)) ∨
      (k = roundBase G ch rid + 7 ∧
        e = barArrEm G r pid thr ∧ es = [] ∧ cont = (fun _ => .rBarBWait ch rid)) ∨
      (k = roundBase G ch rid + 9 ∧
        e = barWaitEm G T r pid thr (barRoundB G ch rid) ∧ es = [] ∧
        cont = (fun _ => if thr.val == 0 then .rRsRmw ch rid else .rBarCArr ch rid)) ∨
      (thr.val = 0 ∧ k = roundBase G ch rid + 11 ∧
        e = rsCntRmwEm G r pid thr ch rid ∧ es = [] ∧ cont = rsCntCont G ch rid) ∨
      (thr.val = 0 ∧ k = roundBase G ch rid + 13 ∧
        e = fenceEm G r pid thr ∧ es = [] ∧ cont = (fun _ => .rSignal ch rid)) ∨
      (thr.val = 0 ∧ k = roundBase G ch rid + 15 ∧
        e = sigSetEm G r pid thr ch rid ∧ es = [] ∧ cont = (fun _ => .rBarCArr ch rid)) ∨
      (k = roundBase G ch rid + 17 ∧
        e = barArrEm G r pid thr ∧ es = [] ∧ cont = (fun _ => .rBarCWait ch rid)) ∨
      (k = roundBase G ch rid + 19 ∧
        e = barWaitEm G T r pid thr (barRoundC G ch rid) ∧ es = [] ∧ cont = (fun _ => ringNextPC G thr ch rid))) := by
  by_cases hlt : k < G.nChunks * chunkStride G
  · let ch : Fin G.nChunks := ⟨k / chunkStride G, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)⟩
    have hrem_lt : k % chunkStride G < chunkStride G := Nat.mod_lt _ (chunkStride_pos G)
    have hdivmod : k = ch.val * chunkStride G + k % chunkStride G := by
      dsimp only [ch]; rw [Nat.mul_comm]; exact (Nat.div_add_mod k (chunkStride G)).symm
    by_cases hr0 : k % chunkStride G = 0
    · have hk_eq : k = ch.val * chunkStride G := by omega
      rw [hk_eq, ringCursorAt_waitFlag] at h; cases h
    · by_cases hr1 : k % chunkStride G = 1
      · have hk_eq : k = ch.val * chunkStride G + 1 := by omega
        rw [hk_eq, ringCursorAt_waitFlagW] at h; cases h
        exact .inl ⟨ch, hk_eq, rfl, rfl, rfl⟩
      · have hrid_lt : (k % chunkStride G - 2) / 20 < G.numRanks := by
          have hrem2 : k % chunkStride G < 2 + 20 * G.numRanks := hrem_lt
          exact Nat.div_lt_of_lt_mul (by omega)
        let rid : Fin G.numRanks := ⟨(k % chunkStride G - 2) / 20, hrid_lt⟩
        have hsub_lt0 : (k % chunkStride G - 2) % 20 < 20 := Nat.mod_lt _ (by decide)
        have hk_eq0 : k = roundBase G ch rid + (k % chunkStride G - 2) % 20 := by
          unfold roundBase; dsimp only [rid]
          have hdm := Nat.div_add_mod (k % chunkStride G - 2) 20
          omega
        generalize (k % chunkStride G - 2) % 20 = sub at hsub_lt0 hk_eq0
        rw [hk_eq0, ringCursorAt_round G T r pid thr ch rid sub hsub_lt0] at h
        have hpos_of_lt6 : sub < 6 → 0 < rid.val := fun hs => by
          by_contra h0; have hr0' : rid.val = 0 := by omega
          apply hno0 ch; unfold roundBase at hk_eq0; rw [hr0'] at hk_eq0; omega
        have ht0_of_1 : sub = 1 → thr.val = 0 := fun hs => by
          by_contra hne; exact (hskip hne ch rid).2.1 (by rw [hk_eq0, hs])
        have ht0_of_10_15 : 10 ≤ sub → sub < 16 → thr.val = 0 := fun h1 h2 => by
          by_contra hne; exact (hskip hne ch rid).2.2 ⟨by rw [hk_eq0]; omega, by rw [hk_eq0]; omega⟩
        rcases sub with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ <;>
          (try (omega)) <;> (try dsimp only at h; try cases h)
        · exact .inr ⟨ch, rid, .inl ⟨hpos_of_lt6 (by omega), ht0_of_1 rfl, hk_eq0, rfl, rfl, rfl⟩⟩
        · exact .inr ⟨ch, rid, .inr (.inl ⟨hpos_of_lt6 (by omega), hk_eq0, rfl, rfl, rfl⟩)⟩
        · exact .inr ⟨ch, rid, .inr (.inr (.inl ⟨hpos_of_lt6 (by omega), hk_eq0, rfl, rfl, rfl⟩))⟩
        · exact .inr ⟨ch, rid, .inr (.inr (.inr (.inl ⟨hk_eq0, rfl, rfl, rfl⟩)))⟩
        · exact .inr ⟨ch, rid, orR2 (.inr (.inr (.inl ⟨hk_eq0, rfl, rfl, rfl⟩)))⟩
        · exact .inr ⟨ch, rid, orR2 (.inr (.inr (.inr (.inl ⟨ht0_of_10_15 (by omega) (by omega), hk_eq0, rfl, rfl, rfl⟩))))⟩
        · exact .inr ⟨ch, rid, orR2 (orR2 (.inr (.inr (.inl ⟨ht0_of_10_15 (by omega) (by omega), hk_eq0, rfl, rfl, rfl⟩))))⟩
        · exact .inr ⟨ch, rid, orR2 (orR2 (.inr (.inr (.inr (.inl ⟨ht0_of_10_15 (by omega) (by omega), hk_eq0, rfl, rfl, rfl⟩)))))⟩
        · exact .inr ⟨ch, rid, orR2 (orR2 (orR2 (.inr (.inr (.inl ⟨hk_eq0, rfl, rfl, rfl⟩)))))⟩
        · exact .inr ⟨ch, rid, orR2 (orR2 (orR2 (.inr (.inr (.inr ⟨hk_eq0, rfl, rfl, rfl⟩)))))⟩
  · by_cases heq : k = G.nChunks * chunkStride G
    · rw [heq, ringCursorAt_done] at h; cases h
    · have hk1 : k = G.nChunks * chunkStride G + 1 := by omega
      rw [hk1, ringCursorAt_none] at h; cases h

/-! ## 3. Parametric CTA Barrier Accounting (`barArrOfStep`, `barWaitPassedOfStep`, `all_arrived_of_sum_ge`) -/

/-- Intra-chunk barrier arrivals completed inside round `(rid, sub)` (`sub < 20`). -/
def barArrInRound (rid sub : Nat) : Nat :=
  if rid = 0 then
    (if 8 ≤ sub then 1 else 0) + (if 18 ≤ sub then 1 else 0)
  else
    (3 * rid - 1) + (if 4 ≤ sub then 1 else 0) + (if 8 ≤ sub then 1 else 0) + (if 18 ≤ sub then 1 else 0)

/-- Intra-chunk barrier waits passed inside round `(rid, sub)` (`sub < 20`). -/
def barWaitPassedInRound (rid sub : Nat) : Nat :=
  if rid = 0 then
    (if 10 ≤ sub then 1 else 0)
  else
    (3 * rid - 1) + (if 6 ≤ sub then 1 else 0) + (if 10 ≤ sub then 1 else 0)

/-- Total `ctaBar` arrivals fired by a thread at linear step `k`. -/
def barArrOfStep (G : D4Geom) (k : Nat) : Nat :=
  if k < G.nChunks * chunkStride G then
    let ch := k / chunkStride G
    let rem := k % chunkStride G
    ch * barriersPerChunk G +
      if rem < 2 then 0
      else barArrInRound ((rem - 2) / 20) ((rem - 2) % 20)
  else
    G.nChunks * barriersPerChunk G

/-- Total `ctaBar` waits passed by a thread at linear step `k`. -/
def barWaitPassedOfStep (G : D4Geom) (k : Nat) : Nat :=
  if k < G.nChunks * chunkStride G then
    let ch := k / chunkStride G
    let rem := k % chunkStride G
    ch * barriersPerChunk G +
      if rem < 2 then 0
      else barWaitPassedInRound ((rem - 2) / 20) ((rem - 2) % 20)
  else
    G.nChunks * barriersPerChunk G

theorem barArrInRound_le_waitPassed_succ (rid sub : Nat) :
    barArrInRound rid sub ≤ barWaitPassedInRound rid sub + 1 := by
  unfold barArrInRound barWaitPassedInRound
  split_ifs <;> omega

/-- Fundamental gap bound: a thread's barrier arrivals exceed its passed barrier waits by at most 1. -/
theorem barArrOfStep_le_waitPassed_succ (G : D4Geom) (k : Nat) :
    barArrOfStep G k ≤ barWaitPassedOfStep G k + 1 := by
  unfold barArrOfStep barWaitPassedOfStep
  by_cases hk : k < G.nChunks * chunkStride G
  · simp only [hk, ↓reduceIte]
    by_cases hr : k % chunkStride G < 2
    · simp only [hr, ↓reduceIte]; omega
    · simp only [hr, ↓reduceIte]
      have := barArrInRound_le_waitPassed_succ ((k % chunkStride G - 2) / 20) ((k % chunkStride G - 2) % 20)
      omega
  · simp only [hk, ↓reduceIte]; omega

theorem barArrInRound_le_max (G : D4Geom) {rid sub : Nat} (hrid : rid < G.numRanks) :
    barArrInRound rid sub ≤ barriersPerChunk G := by
  unfold barArrInRound barriersPerChunk
  have hR := G.hRanks
  split_ifs <;> omega

/-- Monotonicity of `barArrOfStep G` across all `k : Nat`. -/
theorem barArrOfStep_mono (G : D4Geom) {k₁ k₂ : Nat} (hle : k₁ ≤ k₂) :
    barArrOfStep G k₁ ≤ barArrOfStep G k₂ := by
  unfold barArrOfStep
  by_cases h2 : k₂ < G.nChunks * chunkStride G
  · have h1 : k₁ < G.nChunks * chunkStride G := Nat.lt_of_le_of_lt hle h2
    simp only [h1, h2, ↓reduceIte]
    have hch_le : k₁ / chunkStride G ≤ k₂ / chunkStride G := Nat.div_le_div_right hle
    by_cases hch_eq : k₁ / chunkStride G = k₂ / chunkStride G
    · rw [hch_eq]
      have hrem_le : k₁ % chunkStride G ≤ k₂ % chunkStride G := by
        have d1 := Nat.div_add_mod k₁ (chunkStride G)
        have d2 := Nat.div_add_mod k₂ (chunkStride G)
        rw [hch_eq] at d1; omega
      apply Nat.add_le_add_left
      split_ifs with hr1 hr2 hr2
      · exact le_refl 0
      · exact Nat.zero_le _
      · omega
      · have hrid_le : (k₁ % chunkStride G - 2) / 20 ≤ (k₂ % chunkStride G - 2) / 20 :=
          Nat.div_le_div_right (by omega)
        by_cases hrid_eq : (k₁ % chunkStride G - 2) / 20 = (k₂ % chunkStride G - 2) / 20
        · rw [hrid_eq]
          have hsub_le : (k₁ % chunkStride G - 2) % 20 ≤ (k₂ % chunkStride G - 2) % 20 := by
            have d1 := Nat.div_add_mod (k₁ % chunkStride G - 2) 20
            have d2 := Nat.div_add_mod (k₂ % chunkStride G - 2) 20
            rw [hrid_eq] at d1; omega
          unfold barArrInRound; split_ifs <;> omega
        · unfold barArrInRound; split_ifs <;> omega
    · have hch_lt : k₁ / chunkStride G + 1 ≤ k₂ / chunkStride G := by omega
      have hmul : (k₁ / chunkStride G + 1) * barriersPerChunk G ≤ k₂ / chunkStride G * barriersPerChunk G :=
        Nat.mul_le_mul_right _ hch_lt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      have h1_bound : (if k₁ % chunkStride G < 2 then 0
          else barArrInRound ((k₁ % chunkStride G - 2) / 20) ((k₁ % chunkStride G - 2) % 20)) ≤
          barriersPerChunk G := by
        split_ifs with hr
        · exact Nat.zero_le _
        · have hrm : k₁ % chunkStride G < 2 + 20 * G.numRanks := Nat.mod_lt _ (chunkStride_pos G)
          exact barArrInRound_le_max G (Nat.div_lt_of_lt_mul (by omega))
      omega
  · by_cases h1 : k₁ < G.nChunks * chunkStride G
    · simp only [h1, h2, ↓reduceIte]
      have hch_lt : k₁ / chunkStride G < G.nChunks :=
        Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact h1)
      have hmul : (k₁ / chunkStride G + 1) * barriersPerChunk G ≤ G.nChunks * barriersPerChunk G :=
        Nat.mul_le_mul_right _ hch_lt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      have h1_bound : (if k₁ % chunkStride G < 2 then 0
          else barArrInRound ((k₁ % chunkStride G - 2) / 20) ((k₁ % chunkStride G - 2) % 20)) ≤
          barriersPerChunk G := by
        split_ifs with hr
        · exact Nat.zero_le _
        · have hrm : k₁ % chunkStride G < 2 + 20 * G.numRanks := Nat.mod_lt _ (chunkStride_pos G)
          exact barArrInRound_le_max G (Nat.div_lt_of_lt_mul (by omega))
      omega
    · simp only [h1, h2, ↓reduceIte, le_refl]

/-- **Universal CTA barrier soundness lemma:** if every thread's arrival count exceeds its passed wait
count by at most 1, no thread has passed a wait ahead of another thread's arrival count, and the
total arrivals across all `T` threads reach `m * T`, then EVERY thread has arrived at least `m` times! -/
theorem all_arrived_of_sum_ge {T m : Nat} {a w : Fin T → Nat}
    (hgap : ∀ t, a t ≤ w t + 1)
    (hsync : ∀ t₁ t₂, w t₁ ≤ a t₂)
    (hsum : m * T ≤ ∑ t : Fin T, a t) :
    ∀ t : Fin T, m ≤ a t := by
  intro t₂
  by_contra hlt
  have ha2 : a t₂ ≤ m - 1 := by omega
  have hall : ∀ t : Fin T, a t ≤ m := fun t => by
    have h1 := hgap t
    have h2 := hsync t t₂
    omega
  have hsplit : (∑ t : Fin T, a t) = a t₂ + ∑ t ∈ Finset.univ.erase t₂, a t :=
    (Finset.add_sum_erase Finset.univ a (Finset.mem_univ t₂)).symm
  have hrest : (∑ t ∈ Finset.univ.erase t₂, a t) ≤ (Finset.univ.erase t₂).card * m := by
    calc (∑ t ∈ Finset.univ.erase t₂, a t)
        ≤ ∑ _ ∈ Finset.univ.erase t₂, m := Finset.sum_le_sum (fun t _ => hall t)
      _ = (Finset.univ.erase t₂).card * m := by simp
  have hcard : (Finset.univ.erase t₂).card = T - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ t₂), Finset.card_univ, Fintype.card_fin]
  have hTpos : 0 < T := Nat.lt_of_le_of_lt (Nat.zero_le _) t₂.isLt
  have hmul : (T - 1) * m + (m - 1) < m * T := by
    have h1 : (T - 1) * m + m = T * m := by
      rw [← Nat.add_one_mul, Nat.sub_add_cancel hTpos]
    rw [Nat.mul_comm m T]
    omega
  rw [hcard] at hrest
  omega

/-- Evaluations of `barArrOfStep` and `barWaitPassedOfStep` at key stage positions. -/
theorem barArrOfStep_waitFlag (G : D4Geom) (ch : Fin G.nChunks) :
    barArrOfStep G (ch.val * chunkStride G) = ch.val * barriersPerChunk G := by
  have hlt : ch.val * chunkStride G < G.nChunks * chunkStride G :=
    Nat.mul_lt_mul_of_pos_right ch.isLt (chunkStride_pos G)
  have hq : ch.val * chunkStride G / chunkStride G = ch.val := Nat.mul_div_cancel ch.val (chunkStride_pos G)
  have hr : ch.val * chunkStride G % chunkStride G = 0 := Nat.mul_mod_left ch.val (chunkStride G)
  simp [barArrOfStep, hlt, hq, hr]

theorem barArrOfStep_waitFlagW (G : D4Geom) (ch : Fin G.nChunks) :
    barArrOfStep G (ch.val * chunkStride G + 1) = ch.val * barriersPerChunk G := by
  have h1 : 1 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
  have hlt : ch.val * chunkStride G + 1 < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (ch.val * chunkStride G + 1) / chunkStride G = ch.val := mul_add_div_eq h1
  have hr : (ch.val * chunkStride G + 1) % chunkStride G = 1 := mul_add_mod_eq h1
  simp [barArrOfStep, hlt, hq, hr]

theorem barWaitPassedOfStep_waitFlag (G : D4Geom) (ch : Fin G.nChunks) :
    barWaitPassedOfStep G (ch.val * chunkStride G) = ch.val * barriersPerChunk G := by
  have hlt : ch.val * chunkStride G < G.nChunks * chunkStride G :=
    Nat.mul_lt_mul_of_pos_right ch.isLt (chunkStride_pos G)
  have hq : ch.val * chunkStride G / chunkStride G = ch.val := Nat.mul_div_cancel ch.val (chunkStride_pos G)
  have hr : ch.val * chunkStride G % chunkStride G = 0 := Nat.mul_mod_left ch.val (chunkStride G)
  simp [barWaitPassedOfStep, hlt, hq, hr]

theorem barWaitPassedOfStep_waitFlagW (G : D4Geom) (ch : Fin G.nChunks) :
    barWaitPassedOfStep G (ch.val * chunkStride G + 1) = ch.val * barriersPerChunk G := by
  have h1 : 1 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
  have hlt : ch.val * chunkStride G + 1 < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (ch.val * chunkStride G + 1) / chunkStride G = ch.val := mul_add_div_eq h1
  have hr : (ch.val * chunkStride G + 1) % chunkStride G = 1 := mul_add_mod_eq h1
  simp [barWaitPassedOfStep, hlt, hq, hr]

theorem barArrOfStep_round (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks)
    (sub : Nat) (hsub : sub < 20) :
    barArrOfStep G (roundBase G ch rid + sub) = ch.val * barriersPerChunk G + barArrInRound rid.val sub := by
  have hrem_lt : 2 + rid.val * 20 + sub < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
  have heq_arg : roundBase G ch rid + sub = ch.val * chunkStride G + (2 + rid.val * 20 + sub) := by
    unfold roundBase; omega
  have hlt : roundBase G ch rid + sub < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (roundBase G ch rid + sub) / chunkStride G = ch.val := by rw [heq_arg]; exact mul_add_div_eq hrem_lt
  have hr : (roundBase G ch rid + sub) % chunkStride G = 2 + rid.val * 20 + sub := by
    rw [heq_arg]; exact mul_add_mod_eq hrem_lt
  have hdiv20 : (2 + rid.val * 20 + sub - 2) / 20 = rid.val := by
    have : 2 + rid.val * 20 + sub - 2 = rid.val * 20 + sub := by omega
    rw [this]; exact mul_add_div_eq hsub
  have hmod20 : (2 + rid.val * 20 + sub - 2) % 20 = sub := by
    have : 2 + rid.val * 20 + sub - 2 = rid.val * 20 + sub := by omega
    rw [this]; exact mul_add_mod_eq hsub
  have hge2 : ¬ (2 + rid.val * 20 + sub < 2) := by omega
  simp only [barArrOfStep, hlt, ↓reduceIte, hq, hr, hge2, hdiv20, hmod20]

theorem barWaitPassedOfStep_round (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks)
    (sub : Nat) (hsub : sub < 20) :
    barWaitPassedOfStep G (roundBase G ch rid + sub) =
      ch.val * barriersPerChunk G + barWaitPassedInRound rid.val sub := by
  have hrem_lt : 2 + rid.val * 20 + sub < chunkStride G := by unfold chunkStride; have := rid.isLt; omega
  have heq_arg : roundBase G ch rid + sub = ch.val * chunkStride G + (2 + rid.val * 20 + sub) := by
    unfold roundBase; omega
  have hlt : roundBase G ch rid + sub < G.nChunks * chunkStride G := by
    have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hle; omega
  have hq : (roundBase G ch rid + sub) / chunkStride G = ch.val := by rw [heq_arg]; exact mul_add_div_eq hrem_lt
  have hr : (roundBase G ch rid + sub) % chunkStride G = 2 + rid.val * 20 + sub := by
    rw [heq_arg]; exact mul_add_mod_eq hrem_lt
  have hdiv20 : (2 + rid.val * 20 + sub - 2) / 20 = rid.val := by
    have : 2 + rid.val * 20 + sub - 2 = rid.val * 20 + sub := by omega
    rw [this]; exact mul_add_div_eq hsub
  have hmod20 : (2 + rid.val * 20 + sub - 2) % 20 = sub := by
    have : 2 + rid.val * 20 + sub - 2 = rid.val * 20 + sub := by omega
    rw [this]; exact mul_add_mod_eq hsub
  have hge2 : ¬ (2 + rid.val * 20 + sub < 2) := by omega
  simp only [barWaitPassedOfStep, hlt, ↓reduceIte, hq, hr, hge2, hdiv20, hmod20]

theorem barArrOfStep_next (G : D4Geom) {T : Nat} (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    barArrOfStep G (ringNextStep G thr ch rid) = barRoundC G ch rid := by
  unfold ringNextStep
  by_cases hrid : rid.val + 1 < G.numRanks
  · simp only [hrid, ↓reduceIte]
    cases h0 : (thr.val == 0) <;> simp only [↓reduceIte, Bool.false_eq_true]
    · have hidx : roundBase G ch rid + 22 = roundBase G ch ⟨rid.val + 1, hrid⟩ + 2 := by
        unfold roundBase; dsimp only; omega
      rw [hidx, barArrOfStep_round G ch ⟨rid.val + 1, hrid⟩ 2 (by omega)]
      unfold barArrInRound barRoundC; simp; omega
    · have hidx : roundBase G ch rid + 20 = roundBase G ch ⟨rid.val + 1, hrid⟩ + 0 := by
        unfold roundBase; dsimp only; omega
      rw [hidx, barArrOfStep_round G ch ⟨rid.val + 1, hrid⟩ 0 (by omega)]
      unfold barArrInRound barRoundC; simp; omega
  · simp only [hrid, ↓reduceIte]
    have hlast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
    have hidx : roundBase G ch rid + 20 = (ch.val + 1) * chunkStride G := by
      unfold roundBase chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
    rw [hidx]
    by_cases hch : ch.val + 1 < G.nChunks
    · rw [barArrOfStep_waitFlag G ⟨ch.val + 1, hch⟩]
      unfold barRoundC barriersPerChunk; rw [Nat.add_mul, Nat.one_mul]; have := G.hRanks; omega
    · have hclast : ch.val + 1 = G.nChunks := by have := ch.isLt; omega
      rw [hclast]
      unfold barArrOfStep barRoundC barriersPerChunk
      simp only [lt_self_iff_false, ↓reduceIte]
      have hm : G.nChunks * (3 * G.numRanks - 1) = (ch.val + 1) * (3 * G.numRanks - 1) :=
        congrArg (· * _) hclast.symm
      rw [hm, Nat.add_mul, Nat.one_mul]; have := G.hRanks; omega

theorem barWaitPassedOfStep_next (G : D4Geom) {T : Nat} (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks) :
    barWaitPassedOfStep G (ringNextStep G thr ch rid) = barRoundC G ch rid := by
  unfold ringNextStep
  by_cases hrid : rid.val + 1 < G.numRanks
  · simp only [hrid, ↓reduceIte]
    cases h0 : (thr.val == 0) <;> simp only [↓reduceIte, Bool.false_eq_true]
    · have hidx : roundBase G ch rid + 22 = roundBase G ch ⟨rid.val + 1, hrid⟩ + 2 := by
        unfold roundBase; dsimp only; omega
      rw [hidx, barWaitPassedOfStep_round G ch ⟨rid.val + 1, hrid⟩ 2 (by omega)]
      unfold barWaitPassedInRound barRoundC; simp; omega
    · have hidx : roundBase G ch rid + 20 = roundBase G ch ⟨rid.val + 1, hrid⟩ + 0 := by
        unfold roundBase; dsimp only; omega
      rw [hidx, barWaitPassedOfStep_round G ch ⟨rid.val + 1, hrid⟩ 0 (by omega)]
      unfold barWaitPassedInRound barRoundC; simp; omega
  · simp only [hrid, ↓reduceIte]
    have hlast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
    have hidx : roundBase G ch rid + 20 = (ch.val + 1) * chunkStride G := by
      unfold roundBase chunkStride; rw [Nat.add_mul, Nat.one_mul]; omega
    rw [hidx]
    by_cases hch : ch.val + 1 < G.nChunks
    · rw [barWaitPassedOfStep_waitFlag G ⟨ch.val + 1, hch⟩]
      unfold barRoundC barriersPerChunk; rw [Nat.add_mul, Nat.one_mul]; have := G.hRanks; omega
    · have hclast : ch.val + 1 = G.nChunks := by have := ch.isLt; omega
      rw [hclast]
      unfold barWaitPassedOfStep barRoundC barriersPerChunk
      simp only [lt_self_iff_false, ↓reduceIte]
      have hm : G.nChunks * (3 * G.numRanks - 1) = (ch.val + 1) * (3 * G.numRanks - 1) :=
        congrArg (· * _) hclast.symm
      rw [hm, Nat.add_mul, Nat.one_mul]; have := G.hRanks; omega

/-- Converse threshold for Barrier A (`rid > 0`): arriving at `barRoundA` implies `roundBase + 4 ≤ k`. -/
theorem roundBase_add4_of_barRoundA_le (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks)
    (hpos : 0 < rid.val) {k : Nat} (hle : barRoundA G ch rid ≤ barArrOfStep G k) :
    roundBase G ch rid + 4 ≤ k := by
  by_contra hlt
  have hle3 : k ≤ roundBase G ch rid + 3 := by omega
  have hmono := barArrOfStep_mono G hle3
  rw [barArrOfStep_round G ch rid 3 (by omega)] at hmono
  unfold barArrInRound at hmono
  unfold barRoundA at hle
  have hne : rid.val ≠ 0 := by omega
  simp [hne] at hmono; omega

/-- Converse threshold for Barrier B: arriving at `barRoundB` implies `roundBase + 8 ≤ k`. -/
theorem roundBase_add8_of_barRoundB_le (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks)
    {k : Nat} (hle : barRoundB G ch rid ≤ barArrOfStep G k) :
    roundBase G ch rid + 8 ≤ k := by
  by_contra hlt
  have hle7 : k ≤ roundBase G ch rid + 7 := by omega
  have hmono := barArrOfStep_mono G hle7
  rw [barArrOfStep_round G ch rid 7 (by omega)] at hmono
  unfold barArrInRound at hmono
  unfold barRoundB at hle
  split_ifs at hmono <;> omega

/-- Forward threshold for Barrier B: passing `roundBase + 10` implies `barRoundB ≤ barWaitPassedOfStep`. -/
theorem barRoundB_le_barWaitPassed (G : D4Geom) (ch : Fin G.nChunks) (rid : Fin G.numRanks)
    {k : Nat} (hle : roundBase G ch rid + 10 ≤ k) :
    barRoundB G ch rid ≤ barWaitPassedOfStep G k := by
  by_cases hlt : k < G.nChunks * chunkStride G
  · unfold barWaitPassedOfStep; simp only [hlt, ↓reduceIte]
    have hch_le : ch.val ≤ k / chunkStride G := by
      have h1 : ch.val * chunkStride G ≤ k := by unfold roundBase at hle; omega
      exact (Nat.le_div_iff_mul_le (chunkStride_pos G)).mpr h1
    by_cases hch_eq : ch.val = k / chunkStride G
    · rw [← hch_eq]
      have hrem_ge : 2 + rid.val * 20 + 10 ≤ k % chunkStride G := by
        have d := Nat.div_add_mod k (chunkStride G)
        rw [← hch_eq, Nat.mul_comm] at d; unfold roundBase at hle; omega
      have hge2 : ¬ (k % chunkStride G < 2) := by omega
      simp only [hge2, ↓reduceIte]
      have hrid_le : rid.val ≤ (k % chunkStride G - 2) / 20 :=
        (Nat.le_div_iff_mul_le (by decide : 0 < 20)).mpr (by omega)
      by_cases hrid_eq : rid.val = (k % chunkStride G - 2) / 20
      · rw [← hrid_eq]
        have hsub_ge : 10 ≤ (k % chunkStride G - 2) % 20 := by
          have d := Nat.div_add_mod (k % chunkStride G - 2) 20
          rw [← hrid_eq] at d; omega
        unfold barWaitPassedInRound barRoundB; split_ifs <;> omega
      · unfold barWaitPassedInRound barRoundB; split_ifs <;> omega
    · have hch_lt : ch.val + 1 ≤ k / chunkStride G := by omega
      have hmul : (ch.val + 1) * barriersPerChunk G ≤ k / chunkStride G * barriersPerChunk G :=
        Nat.mul_le_mul_right _ hch_lt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      unfold barRoundB; unfold barriersPerChunk at hmul ⊢
      have := rid.isLt; have := G.hRanks; omega
  · unfold barWaitPassedOfStep; simp only [hlt, ↓reduceIte]
    have hmul : (ch.val + 1) * barriersPerChunk G ≤ G.nChunks * barriersPerChunk G :=
      Nat.mul_le_mul_right _ ch.isLt
    rw [Nat.add_mul, Nat.one_mul] at hmul
    unfold barRoundB; unfold barriersPerChunk at hmul ⊢
    have := rid.isLt; have := G.hRanks; omega

/-! ## 4. Prefix Barrier Arrivals, History Classification, and `PTGeomInvAt` -/

/-- Number of `ctaBar G r pid` arrivals by `who` in history prefix `h.take n`. -/
def barArrivalsIn (h : History) (n : Nat) (G : D4Geom) (r : Fin G.numRanks)
    (pid : Fin G.numRingCtas) (who : Agent) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨ctaBar G r pid, .add, 1, .atomic .cta .release⟩))

theorem barArrivalsIn_append_of_le {h : History} {y : Occurrence} {n : Nat} (hle : n ≤ h.length)
    (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (who : Agent) :
    barArrivalsIn (h ++ [y]) n G r pid who = barArrivalsIn h n G r pid who := by
  unfold barArrivalsIn
  rw [List.take_append_of_le_length hle]

theorem barArrivalsIn_append_len (h : History) (y : Occurrence)
    (G : D4Geom) (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (who : Agent) :
    barArrivalsIn (h ++ [y]) (h ++ [y]).length G r pid who =
      barArrivalsIn h h.length G r pid who +
        match y.event? with
        | some ae => if ae.1 = who ∧ ae.2.bump? = some ⟨ctaBar G r pid, .add, 1, .atomic .cta .release⟩ then 1 else 0
        | none => 0 := by
  unfold barArrivalsIn
  simp only [List.take_length, List.filterMap_append, List.countP_append]
  cases hy : y.event? with
  | none => simp [List.filterMap, hy]
  | some ae => simp [List.filterMap, hy]

/-- Constant write set of `prodStoreSeg G vals r ch p`. -/
def prodWriteSet (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks)
    (p : Fin G.numProdPerChunk) : Set Addr :=
  { a | (decodeGemm G r ch p a).isSome = true }

/-- Constant write set of `prodResetSeg G r ch p`. -/
def prodResetSet (G : D4Geom) (r : Fin G.numRanks) (ch : Fin G.nChunks) : Set Addr :=
  { a | (a == G.cntAddr r ch) = true }

/-- Canonical classification of every history occurrence in a reachable `ringPTGeomLaunch` run,
carrying causal predecessor witnesses directly. -/
def PTGeomHistEntry (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (h : History) (i : Nat) (x : Occurrence) : Prop :=
  -- 1. prodStore
  (∃ r ch p, x = Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) ∨
  -- 2. cntRmw
  (∃ r ch p, x = Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p) ∧
    ∃ iSt < i, h[iSt]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∨
  -- 3. flagSet
  (∃ r ch p, x = Occurrence.issued (prodAgent G r ch p) (flagSetEm G persist r ch p) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) ∧
    (∀ k y, k ≤ iLast → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
    (∀ p', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (prodAgent G r ch p') (cntRmwEm G r ch p')))) ∨
  -- 4. prodReset
  (∃ r ch p, x = Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) ∧
    (∀ k y, k ≤ iLast → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
    (∀ p', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (prodAgent G r ch p') (cntRmwEm G r ch p')))) ∨
  -- 5. waitFlag
  (∃ (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) (ch : Fin G.nChunks),
    x = Occurrence.issued (ringThr G r pid thr) (waitFlagEm G r pid thr ch) ∧
    ∃ p iFlag, iFlag < i ∧ h[iFlag]? = some (Occurrence.issued (prodAgent G r ch p) (flagSetEm G persist r ch p))) ∨
  -- 6. waitSig (thread 0 only, rid > 0)
  (∃ r pid ch rid, 0 < rid.val ∧
    x = Occurrence.issued (ringThr G r pid (thr0 hT)) (waitSigEm G r pid (thr0 hT) ch rid) ∧
    ∃ pidLast iSig, iSig < i ∧
      h[iSig]? = some (Occurrence.issued (ringThr G (G.ringPrev r) pidLast (thr0 hT))
        (sigSetEm G (G.ringPrev r) pidLast (thr0 hT) ch ⟨rid.val - 1, by have := rid.isLt; omega⟩))) ∨
  -- 7. barArr (carries exact Barrier A and Barrier B causal predecessors!)
  (∃ (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T),
    x = Occurrence.issued (ringThr G r pid thr) (barArrEm G r pid thr) ∧
    (∀ ch rid, 0 < rid.val → thr = thr0 hT →
      barArrivalsIn h (i + 1) G r pid (ringThr G r pid thr) = barRoundA G ch rid →
      ∃ iWS < i, h[iWS]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (waitSigEm G r pid (thr0 hT) ch rid))) ∧
    (∀ ch rid,
      barArrivalsIn h (i + 1) G r pid (ringThr G r pid thr) = barRoundB G ch rid →
      ∃ iC < i, h[iC]? = some (Occurrence.segment (ringThr G r pid thr)
        (ringThrReadSet G T hT r pid thr ch rid) (ringThrWriteSet G T hT r pid thr ch rid)))) ∨
  -- 8. barWait
  (∃ (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) (k : Nat),
    0 < k ∧ x = Occurrence.issued (ringThr G r pid thr) (barWaitEm G T r pid thr k)) ∨
  -- 9. ringCompute
  (∃ (r : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T) (ch : Fin G.nChunks) (rid : Fin G.numRanks),
    x = Occurrence.segment (ringThr G r pid thr)
      (ringThrReadSet G T hT r pid thr ch rid) (ringThrWriteSet G T hT r pid thr ch rid) ∧
    (∃ iWF < i, h[iWF]? = some (Occurrence.issued (ringThr G r pid thr) (waitFlagEm G r pid thr ch))) ∧
    (0 < rid.val → ∃ iWA < i,
      h[iWA]? = some (Occurrence.issued (ringThr G r pid thr) (barWaitEm G T r pid thr (barRoundA G ch rid))))) ∨
  -- 10. rsCntRmw (thread 0 only)
  (∃ r pid ch rid,
    x = Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid) ∧
    ∃ iWB < i, h[iWB]? = some (Occurrence.issued (ringThr G r pid (thr0 hT))
      (barWaitEm G T r pid (thr0 hT) (barRoundB G ch rid)))) ∨
  -- 11. fence (thread 0 only)
  (∃ r pid, x = Occurrence.issued (ringThr G r pid (thr0 hT)) (fenceEm G r pid (thr0 hT))) ∨
  -- 12. sigSet (thread 0 only)
  (∃ r pid ch rid,
    x = Occurrence.issued (ringThr G r pid (thr0 hT)) (sigSetEm G r pid (thr0 hT) ch rid) ∧
    ∃ iLast < i, h[iLast]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid)) ∧
    (∀ pid', ∃ j ≤ iLast, h[j]? = some (Occurrence.issued (ringThr G r pid' (thr0 hT)) (rsCntRmwEm G r pid' (thr0 hT) ch rid)))) ∨
  -- 13. idle / empty segment
  (∃ a, x = Occurrence.segment a ∅ ∅)

theorem PTGeomHistEntry.append {G T hT persist h i x y}
    (hi : i < h.length)
    (he : PTGeomHistEntry G T hT persist h i x) :
    PTGeomHistEntry G T hT persist (h ++ [y]) i x := by
  have get_app : ∀ {k z}, h[k]? = some z → (h ++ [y])[k]? = some z := fun {k z} hk => by
    have hlt : k < h.length := (List.getElem?_eq_some_iff.mp hk).1
    rw [List.getElem?_append_left hlt]; exact hk
  rcases he with
    h1 | ⟨r, ch, p, hx, iSt, hlt, hSt⟩ |
    ⟨r, ch, p, hx, iLast, hlt, hL, hRel, hAll⟩ |
    ⟨r, ch, p, hx, iLast, hlt, hL, hRel, hAll⟩ |
    ⟨r, pid, thr, ch, hx, p, iF, hlt, hF⟩ |
    ⟨r, pid, ch, rid, hpos, hx, pidL, iS, hlt, hS⟩ |
    ⟨r, pid, thr, hx, hA, hB⟩ |
    h8 |
    ⟨r, pid, thr, ch, rid, hx, ⟨iWF, hlt1, hWF⟩, hWA⟩ |
    ⟨r, pid, ch, rid, hx, iWB, hlt, hWB⟩ |
    h11 |
    ⟨r, pid, ch, rid, hx, iLast, hlt, hL, hAll⟩ | h13
  · exact Or.inl h1
  · exact Or.inr (Or.inl ⟨r, ch, p, hx, iSt, hlt, get_app hSt⟩)
  · refine Or.inr (Or.inr (Or.inl ⟨r, ch, p, hx, iLast, hlt, get_app hL, ?_, fun p' => ?_⟩))
    · intro k z hkle hkz
      have hklt : k < h.length := Nat.lt_of_le_of_lt hkle (List.getElem?_eq_some_iff.mp hL).1
      rw [List.getElem?_append_left hklt] at hkz
      exact hRel k z hkle hkz
    · obtain ⟨j, hjle, hj⟩ := hAll p'; exact ⟨j, hjle, get_app hj⟩
  · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r, ch, p, hx, iLast, hlt, get_app hL, ?_, fun p' => ?_⟩)))
    · intro k z hkle hkz
      have hklt : k < h.length := Nat.lt_of_le_of_lt hkle (List.getElem?_eq_some_iff.mp hL).1
      rw [List.getElem?_append_left hklt] at hkz
      exact hRel k z hkle hkz
    · obtain ⟨j, hjle, hj⟩ := hAll p'; exact ⟨j, hjle, get_app hj⟩
  · exact orR2 (Or.inr (Or.inr (Or.inl ⟨r, pid, thr, ch, hx, p, iF, hlt, get_app hF⟩)))
  · exact orR2 (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, rid, hpos, hx, pidL, iS, hlt, get_app hS⟩))))
  · refine orR2 (orR2 (Or.inr (Or.inr (Or.inl ⟨r, pid, thr, hx, ?_, ?_⟩))))
    · intro ch rid hpos ht0 hcnt
      rw [barArrivalsIn_append_of_le (by omega)] at hcnt
      obtain ⟨iWS, hlt', hWS⟩ := hA ch rid hpos ht0 hcnt
      exact ⟨iWS, hlt', get_app hWS⟩
    · intro ch rid hcnt
      rw [barArrivalsIn_append_of_le (by omega)] at hcnt
      obtain ⟨iC, hlt', hC⟩ := hB ch rid hcnt
      exact ⟨iC, hlt', get_app hC⟩
  · exact orR2 (orR2 (Or.inr (Or.inr (Or.inr (Or.inl h8)))))
  · refine orR2 (orR2 (orR2 (Or.inr (Or.inr (Or.inl ⟨r, pid, thr, ch, rid, hx, ⟨iWF, hlt1, get_app hWF⟩, ?_⟩)))))
    intro hpos; obtain ⟨iWA, hlt2, hWA'⟩ := hWA hpos; exact ⟨iWA, hlt2, get_app hWA'⟩
  · exact orR2 (orR2 (orR2 (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, rid, hx, iWB, hlt, get_app hWB⟩))))))
  · exact orR2 (orR2 (orR2 (orR2 (Or.inr (Or.inr (Or.inl h11))))))
  · refine orR2 (orR2 (orR2 (orR2 (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, pid, ch, rid, hx, iLast, hlt, get_app hL, fun pid' => ?_⟩)))))))
    obtain ⟨j, hjle, hj⟩ := hAll pid'; exact ⟨j, hjle, get_app hj⟩
  · exact orR2 (orR2 (orR2 (orR2 (orR2 (Or.inr (Or.inr h13))))))

/-- Complete all-interleavings invariant for `ringPTGeomLaunch` at explicit stage maps `ps` and `rs`. -/
structure PTGeomInvAt (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (c : Config (RingPTPC G))
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat) : Prop where
  noPending : c.pending = []
  otherNone : ∀ a, ptGeomWho? G T a = none → c.pc a = none
  psBound : ∀ r ch p, ps r ch p ≤ 7
  rsBound : ∀ r pid thr, rs r pid thr ≤ G.nChunks * chunkStride G + 1
  prodPC : ∀ r ch p, c.pc (prodAgent G r ch p) = prodCursorAt G persist r ch p (ps r ch p)
  ringPC : ∀ r pid thr, c.pc (ringThr G r pid thr) = ringCursorAt G T r pid thr (rs r pid thr)
  /-- Ring threads skip `rWaitSig`/`rBarA*` at `rid = 0` (`rem ∉ 2..7`). -/
  ringNoWait0 : ∀ r pid thr (ch : Fin G.nChunks),
    ¬ (ch.val * chunkStride G + 2 ≤ rs r pid thr ∧ rs r pid thr < ch.val * chunkStride G + 8)
  /-- Non-zero threads skip thread-0-only stages (`rWaitSig`, `rRsRmw`, `rFence`, `rSignal`). -/
  nonZeroSkip : ∀ r pid thr (ch : Fin G.nChunks) (rid : Fin G.numRanks), thr.val ≠ 0 →
    rs r pid thr ≠ roundBase G ch rid ∧ rs r pid thr ≠ roundBase G ch rid + 1 ∧
    ¬ (roundBase G ch rid + 10 ≤ rs r pid thr ∧ rs r pid thr < roundBase G ch rid + 16)
  /-- Exact `ctaBar G r pid` counter value equals sum of thread arrivals. -/
  barCount : ∀ r pid, Counter.value (fun _ => 0) c.trace (ctaBar G r pid) =
    ∑ thr : Fin T, barArrOfStep G (rs r pid thr)
  /-- Exact per-thread arrival count in history. -/
  barArrTrace : ∀ r pid thr,
    barArrivalsIn c.history c.history.length G r pid (ringThr G r pid thr) = barArrOfStep G (rs r pid thr)
  /-- Universal intra-CTA barrier discipline: no thread passes a barrier wait ahead of any sibling's arrival. -/
  barSync : ∀ r pid (t₁ t₂ : Fin T),
    barWaitPassedOfStep G (rs r pid t₁) ≤ barArrOfStep G (rs r pid t₂)
  /-- Producer counter, election, and ready flag invariant for every `(r, ch)`. -/
  prodState : ∀ r ch,
    let doneCount := (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p).card
    (doneCount < G.numProdPerChunk ∧
      (∀ p, ps r ch p = 0 ∨ ps r ch p = 1 ∨ ps r ch p = 5 ∨ ps r ch p = 6) ∧
      c.mem.cell (G.cntAddr r ch) = .of .nat doneCount ∧
      c.mem.cell (G.flagAddr r ch) = .of .nat 0 ∧
      (∀ (k : Nat) (y : Occurrence), c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
      (∀ p (k : Nat), c.history[k]? ≠ some (Occurrence.issued (prodAgent G r ch p) (flagSetEm G persist r ch p)))) ∨
    (doneCount = G.numProdPerChunk ∧
      ∃ pLast : Fin G.numProdPerChunk,
        (ps r ch pLast = 2 ∨ ps r ch pLast = 3 ∨ ps r ch pLast = 4 ∨ ps r ch pLast = 7) ∧
        (∀ p, p ≠ pLast → ps r ch p = 5 ∨ ps r ch p = 6) ∧
        c.mem.cell (G.cntAddr r ch) = .of .nat (if ps r ch pLast = 7 then 0 else G.numProdPerChunk) ∧
        c.mem.cell (G.flagAddr r ch) = .of .nat (if ps r ch pLast = 4 ∨ ps r ch pLast = 7 then 1 else 0) ∧
        (∃ iLast : Nat, c.history[iLast]? = some (Occurrence.issued (prodAgent G r ch pLast) (cntRmwEm G r ch pLast)) ∧
          (∀ (k : Nat) (y : Occurrence), k ≤ iLast → c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
          (∀ p', ∃ j : Nat, j ≤ iLast ∧ c.history[j]? = some (Occurrence.issued (prodAgent G r ch p') (cntRmwEm G r ch p')))) ∧
        (ps r ch pLast ≠ 7 → ∀ (k : Nat) (y : Occurrence), c.history[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) ∧
        ((ps r ch pLast = 4 ∨ ps r ch pLast = 7) →
          ∃ iFlag : Nat, c.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pLast) (flagSetEm G persist r ch pLast)) ∧
            ∀ p' (k : Nat), c.history[k]? = some (Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p')) → k = iFlag) ∧
        (¬ (ps r ch pLast = 4 ∨ ps r ch pLast = 7) →
          ∀ p' (k : Nat), c.history[k]? ≠ some (Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p'))))
  /-- Producer history milestones. -/
  prodMilestones : ∀ r ch p,
    (1 ≤ ps r ch p → ∃ i : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ps r ch p = 0 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p))) ∧
    ((prodWriteSet G r ch p).Nonempty → ∀ i j : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) →
      c.history[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodWriteSet G r ch p)) → i = j) ∧
    (2 ≤ ps r ch p → ∃ i : Nat, c.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p))) ∧
    (ps r ch p < 2 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p))) ∧
    (ps r ch p ≠ 7 → ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch))) ∧
    (∀ i j : Nat, c.history[i]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) →
      c.history[j]? = some (Occurrence.segment (prodAgent G r ch p) ∅ (prodResetSet G r ch)) → i = j)
  /-- Ring `rs_counter`, last-arriver election (by thread 0 of each CTA), and `symm_signal` invariant. -/
  ringState : ∀ r ch rid,
    let seg := G.ringSegment r rid
    let th := ringRmwThresh G ch rid
    let doneCount := (Finset.univ.filter fun pid : Fin G.numRingCtas => th ≤ rs r pid (thr0 hT)).card
    (doneCount < G.numRingCtas ∧
      (∀ pid, rs r pid (thr0 hT) < th ∨ th + 4 ≤ rs r pid (thr0 hT)) ∧
      c.mem.cell (G.rsCntAddr r ch seg) = .of .nat doneCount ∧
      c.mem.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 0 ∧
      (∀ pid (k : Nat), c.history[k]? ≠ some (Occurrence.issued (ringThr G r pid (thr0 hT)) (sigSetEm G r pid (thr0 hT) ch rid)))) ∨
    (doneCount = G.numRingCtas ∧
      ∃ pidLast : Fin G.numRingCtas,
        (∀ pid, pid ≠ pidLast → th + 4 ≤ rs r pid (thr0 hT)) ∧
        c.mem.cell (G.rsCntAddr r ch seg) = .of .nat G.numRingCtas ∧
        (∃ iLast : Nat, c.history[iLast]? = some (Occurrence.issued (ringThr G r pidLast (thr0 hT)) (rsCntRmwEm G r pidLast (thr0 hT) ch rid)) ∧
          ∀ pid', ∃ j : Nat, j ≤ iLast ∧ c.history[j]? = some (Occurrence.issued (ringThr G r pid' (thr0 hT)) (rsCntRmwEm G r pid' (thr0 hT) ch rid))) ∧
        ((rs r pidLast (thr0 hT) < th + 4 ∧
          c.mem.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 0 ∧
          ∀ pid (k : Nat), c.history[k]? ≠ some (Occurrence.issued (ringThr G r pid (thr0 hT)) (sigSetEm G r pid (thr0 hT) ch rid))) ∨
         (th + 4 ≤ rs r pidLast (thr0 hT) ∧
          c.mem.cell (G.symmSigAddr (G.ringPeer r) ch seg) = .of .nat 1 ∧
          ∃ iSig : Nat, c.history[iSig]? = some (Occurrence.issued (ringThr G r pidLast (thr0 hT)) (sigSetEm G r pidLast (thr0 hT) ch rid)) ∧
            ∀ pid (k : Nat), c.history[k]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (sigSetEm G r pid (thr0 hT) ch rid)) → k = iSig)))
  /-- Per-thread ring consumer history milestones. -/
  ringMilestones : ∀ r pid thr ch rid,
    (ch.val * chunkStride G + 8 ≤ rs r pid thr →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (ringThr G r pid thr) (waitFlagEm G r pid thr ch))) ∧
    (0 < rid.val → roundBase G ch rid + 2 ≤ rs r pid (thr0 hT) →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (waitSigEm G r pid (thr0 hT) ch rid))) ∧
    (0 < rid.val → roundBase G ch rid + 6 ≤ rs r pid thr →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (ringThr G r pid thr) (barWaitEm G T r pid thr (barRoundA G ch rid)))) ∧
    (roundBase G ch rid + 7 ≤ rs r pid thr →
      ∃ i : Nat, c.history[i]? = some (Occurrence.segment (ringThr G r pid thr)
        (ringThrReadSet G T hT r pid thr ch rid) (ringThrWriteSet G T hT r pid thr ch rid))) ∧
    ((ringThrWriteSet G T hT r pid thr ch rid).Nonempty → rs r pid thr < roundBase G ch rid + 7 →
      ∀ i : Nat, c.history[i]? ≠ some (Occurrence.segment (ringThr G r pid thr)
        (ringThrReadSet G T hT r pid thr ch rid) (ringThrWriteSet G T hT r pid thr ch rid))) ∧
    ((ringThrWriteSet G T hT r pid thr ch rid).Nonempty → ∀ i j : Nat,
      c.history[i]? = some (Occurrence.segment (ringThr G r pid thr)
        (ringThrReadSet G T hT r pid thr ch rid) (ringThrWriteSet G T hT r pid thr ch rid)) →
      c.history[j]? = some (Occurrence.segment (ringThr G r pid thr)
        (ringThrReadSet G T hT r pid thr ch rid) (ringThrWriteSet G T hT r pid thr ch rid)) → i = j) ∧
    (roundBase G ch rid + 10 ≤ rs r pid thr →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (ringThr G r pid thr) (barWaitEm G T r pid thr (barRoundB G ch rid)))) ∧
    (ringRmwThresh G ch rid ≤ rs r pid (thr0 hT) →
      ∃ i : Nat, c.history[i]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid))) ∧
    (rs r pid (thr0 hT) < ringRmwThresh G ch rid →
      ∀ i : Nat, c.history[i]? ≠ some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid)))
  /-- Once any thread on `(r, ch)` passes `waitFlag`, all producers of `(r, ch)` have fired `cntRmw`. -/
  flagImpliesProd : ∀ r pid thr ch, ch.val * chunkStride G + 8 ≤ rs r pid thr → ∀ p, 2 ≤ ps r ch p
  /-- Once thread 0 of `(r, pid)` passes `waitSig` for `(ch, rid)` (`rid > 0`), all CTAs on `ringPrev r`
  have fired `rsCntRmw` for `(ch, rid - 1)`. -/
  sigImpliesPrev : ∀ r pid ch (rid : Fin G.numRanks) (hpos : 0 < rid.val),
    roundBase G ch rid + 2 ≤ rs r pid (thr0 hT) →
    ∀ pid', ringRmwThresh G ch ⟨rid.val - 1, by have := rid.isLt; omega⟩ ≤ rs (G.ringPrev r) pid' (thr0 hT)
  /-- Every history occurrence satisfies `PTGeomHistEntry`. -/
  histClass : ∀ (i : Nat) x, c.history[i]? = some x → PTGeomHistEntry G T hT persist c.history i x
  /-- Exact post-GEMM payload values once stored. -/
  gemmVal : ∀ r seg t slot ch cl,
    1 ≤ ps r ch (G.prodOwnerCta seg t slot cl) →
    c.mem.cell (G.gemmAddr r seg t slot ch cl) = .of .fp16 (some (vals r seg t slot ch cl))
  /-- Exact intermediate symmetric reduce-scatter partial sums after round `rid < numRanks - 1`. -/
  symmVal : ∀ r pid thr ch rid, rid.val + 1 < G.numRanks →
    ∀ t cl, G.ringOwnerCta t cl = pid → ringOwnerThr G T hT t cl = thr →
    roundBase G ch rid + 7 ≤ rs r pid thr →
    c.mem.cell (G.symmBufAddr (G.ringPeer r) (G.ringSegment r rid) t ch cl) =
      .of .fp16 (some (G.ringPartialSum
        (fun q => ∑ slot : Fin G.topk, vals q (G.ringSegment r rid) t slot ch cl)
        (G.ringSegment r rid) rid.val))
  /-- Exact final output values in `moe_out` after round `rid = numRanks - 1`. -/
  outVal : ∀ r pid thr ch t cl, G.ringOwnerCta t cl = pid → ringOwnerThr G T hT t cl = thr →
    roundBase G ch ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩ + 7 ≤ rs r pid thr →
    c.mem.cell (G.outAddr r t ch cl) =
      .of .fp16 (some (G.ringPartialSum
        (fun q => ∑ slot : Fin G.topk, vals q r t slot ch cl) r (G.numRanks - 1)))
  /-- Frame preservation for all non-D4 cells. -/
  frame : ∀ p, ¬ G.IsD4GeomCell p → c.mem.cell p = s₀.cell p

/-- Existential packaging of `PTGeomInvAt`. -/
def PTGeomInv (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (c : Config (RingPTPC G)) : Prop :=
  ∃ ps rs, PTGeomInvAt G T hT persist vals s₀ c ps rs

/-! ## 5. Base Case (`ptGeomInv_init`) -/

theorem ptGeomInv_init (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool) (reach : ShmemReach)
    (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀) :
    PTGeomInv G T hT persist vals s₀ ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) := by
  refine ⟨fun _ _ _ => 0, fun _ _ _ => 0, ?_⟩
  have hbar0 : barArrOfStep G 0 = 0 := by
    have := barArrOfStep_waitFlag G ⟨0, G.nChunks_pos⟩; simpa using this
  have hwp0 : barWaitPassedOfStep G 0 = 0 := by
    have := barWaitPassedOfStep_waitFlag G ⟨0, G.nChunks_pos⟩; simpa using this
  exact {
    noPending := rfl
    otherNone := fun a hnone => by simp [Launch.initial, ringPTGeomLaunch, hnone]
    psBound := fun _ _ _ => by omega
    rsBound := fun _ _ _ => by omega
    prodPC := fun r ch p => by
      show (Launch.initial (ringPTGeomLaunch G T hT persist reach w vals) s₀).pc
        (PTGeomWho.prod (T := T) r ch p).agent = _
      simp [Launch.initial, ringPTGeomLaunch, ptGeomWho?_agent, prodCursorAt]
    ringPC := fun r pid thr => by
      show (Launch.initial (ringPTGeomLaunch G T hT persist reach w vals) s₀).pc
        (PTGeomWho.ring r pid thr).agent = _
      simp [Launch.initial, ringPTGeomLaunch, ptGeomWho?_agent]
      simpa using (ringCursorAt_waitFlag G T r pid thr ⟨0, G.nChunks_pos⟩).symm
    ringNoWait0 := fun _ _ _ ch => by omega
    nonZeroSkip := fun _ _ _ ch rid _ => ⟨by unfold roundBase; omega, by unfold roundBase; omega, by unfold roundBase; omega⟩
    barCount := fun r pid => by
      simp [Launch.initial, Machine.trace, Counter.value, hbar0]
    barArrTrace := fun r pid thr => by
      simp [Launch.initial, barArrivalsIn, hbar0]
    barSync := fun _ _ _ _ => by rw [hwp0, hbar0]
    prodState := fun r ch => Or.inl ⟨by simp [G.numProd_pos], fun _ => Or.inl rfl,
      by simpa using hclr.cntZero r ch, hclr.flagZero r ch,
      fun _ _ h => by simp [Launch.initial] at h,
      fun _ _ h => by simp [Launch.initial] at h⟩
    prodMilestones := fun _ _ _ =>
      ⟨fun h => by omega, fun _ _ _ h => by simp [Launch.initial] at h,
       fun _ _ _ h => by simp [Launch.initial] at h, fun h => by omega,
       fun _ _ h => by simp [Launch.initial] at h, fun _ _ h => by simp [Launch.initial] at h,
       fun _ _ h => by simp [Launch.initial] at h⟩
    ringState := fun r ch rid => Or.inl ⟨by
        have hpos : 0 < ringRmwThresh G ch rid := by unfold ringRmwThresh roundBase; omega
        have hf : (Finset.univ.filter fun _ : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ 0) = ∅ := by
          ext x; simp [Nat.not_le.mpr hpos]
        rw [hf]; simpa using G.numRingCtas_pos,
      fun _ => Or.inl (by unfold ringRmwThresh roundBase; omega),
      by
        have hpos : 0 < ringRmwThresh G ch rid := by unfold ringRmwThresh roundBase; omega
        have hf : (Finset.univ.filter fun _ : Fin G.numRingCtas => ringRmwThresh G ch rid ≤ 0) = ∅ := by
          ext x; simp [Nat.not_le.mpr hpos]
        rw [hf]; simpa using hclr.rsCntZero r ch (G.ringSegment r rid),
      hclr.symmSigZero (G.ringPeer r) ch (G.ringSegment r rid),
      fun _ _ h => by simp [Launch.initial] at h⟩
    ringMilestones := fun _ _ _ _ _ =>
      ⟨fun h => by omega, fun _ h => by unfold roundBase at h; omega,
       fun _ h => by unfold roundBase at h; omega, fun h => by unfold roundBase at h; omega,
       fun _ _ _ h => by simp [Launch.initial] at h,
       fun _ _ _ h => by simp [Launch.initial] at h,
       fun h => by unfold roundBase at h; omega,
       fun h => by unfold ringRmwThresh roundBase at h; omega,
       fun _ _ h => by simp [Launch.initial] at h⟩
    flagImpliesProd := fun _ _ _ _ h => by omega
    sigImpliesPrev := fun _ _ _ _ _ h => by unfold roundBase at h; omega
    histClass := fun _ _ h => by simp [Launch.initial] at h
    gemmVal := fun _ _ _ _ _ _ h => by omega
    symmVal := fun _ _ _ _ _ _ _ _ _ _ h => by unfold roundBase at h; omega
    outVal := fun _ _ _ _ _ _ _ _ h => by unfold roundBase at h; omega
    frame := fun _ _ => rfl }

end
end VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread
