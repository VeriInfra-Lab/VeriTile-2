import bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadLaunch

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 2: Inductive All-Interleavings Run Invariant (`PTInv`)

Establishes the full inductive run invariant `PTInv` (`ptInv_init`, `ptInv_step`, `ptInv_run`)
for `ringPTLaunch` (`T ≥ 2` per-thread agents per ring CTA, `2` ring CTAs/rank, `2` repaired
producers/rank, explicit 5-round `T`-thread CTA barriers).
-/

namespace VeriTile.Bench.MoeReduceRS.RingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators
open private bumpMem from VeriTile.Dist.Exec

noncomputable section

/-- Thread 0 of a `T`-thread CTA (`T ≥ 2`), without invoking `omega`. -/
abbrev thr0 {T : Nat} (hT : 2 ≤ T) : Fin T := ⟨0, Nat.lt_of_lt_of_le Nat.zero_lt_two hT⟩

private theorem fin2_eq_of_ne {a b c : Fin 2} (h1 : a ≠ c) (h2 : b ≠ c) : a = b := by
  fin_cases a <;> fin_cases b <;> fin_cases c <;> first | rfl | exact (h1 rfl).elim | exact (h2 rfl).elim

/-! ## 1. Cleared Initial Flags, Progress Cursors, and Occurrence Abbreviations -/

/-- Host-cleared initial flags and counters (`moe_reduce_rs_fixed.py:924–929`, first call). -/
def ClearedPTFlags (s₀ : DistState) : Prop :=
  (∀ r : Fin 2, s₀.cell (cntAddr r) = .of .nat 0) ∧
  (∀ r : Fin 2, s₀.cell (flagAddr r) = .of .nat 0) ∧
  (∀ r seg : Fin 2, s₀.cell (rsCntAddr r seg) = .of .nat 0) ∧
  (∀ r seg : Fin 2, s₀.cell (symmSigAddr r seg) = .of .nat 0)

/-- Producer cursor as a function of step `0..7`. -/
def prodCursorAt (persist : Bool) (r j : Fin 2) : Nat → Option (Cursor PTPC)
  | 0 => some (.ready (.prod .prodStore))
  | 1 => some (.waiting (cntRmwEm r j) [] prodCntCont)
  | 2 => some (.ready (.prod .prodSetFlag))
  | 3 => some (.waiting (flagSetEm persist r j) [] (fun _ => .prod .prodResetCnt))
  | 4 => some (.ready (.prod .prodResetCnt))
  | 5 => some (.ready (.prod .prodDone))
  | _ => none

/-- Ring thread cursor as a function of step `0..37`. -/
def ringCursorAt (T : Nat) (r pid : Fin 2) (t : Fin T) : Nat → Option (Cursor PTPC)
  | 0 => some (.ready (.ring .rWaitFlag))
  | 1 => some (.waiting (waitFlagEm r pid t) [] (fun _ => .ring .r0Compute))
  | 2 => some (.ready (.ring .r0Compute))
  | 3 => some (.waiting (barArrEm r pid t) [] (fun _ => .ring .r0Bar1Wait))
  | 4 => some (.ready (.ring .r0Bar1Wait))
  | 5 => some (.waiting (barWaitEm T r pid t 1) [] (fun _ => if t.val == 0 then .ring .r0RsRmw else .ring .r0Bar2Arr))
  | 6 => some (.ready (.ring .r0RsRmw))
  | 7 => some (.waiting (rsCntRmwEm r pid t (peer r)) [] r0RsCont)
  | 8 => some (.ready (.ring .r0Fence))
  | 9 => some (.waiting (fenceEm r pid t) [] (fun _ => .ring .r0Signal))
  | 10 => some (.ready (.ring .r0Signal))
  | 11 => some (.waiting (sigSetEm r pid t (peer r)) [] (fun _ => .ring .r0Bar2Arr))
  | 12 => some (.ready (.ring .r0Bar2Arr))
  | 13 => some (.waiting (barArrEm r pid t) [] (fun _ => .ring .r0Bar2Wait))
  | 14 => some (.ready (.ring .r0Bar2Wait))
  | 15 => some (.waiting (barWaitEm T r pid t 2) [] (fun _ => if t.val == 0 then .ring .r1WaitSig else .ring .r1Bar3Arr))
  | 16 => some (.ready (.ring .r1WaitSig))
  | 17 => some (.waiting (waitSigEm r pid t) [] (fun _ => .ring .r1Bar3Arr))
  | 18 => some (.ready (.ring .r1Bar3Arr))
  | 19 => some (.waiting (barArrEm r pid t) [] (fun _ => .ring .r1Bar3Wait))
  | 20 => some (.ready (.ring .r1Bar3Wait))
  | 21 => some (.waiting (barWaitEm T r pid t 3) [] (fun _ => .ring .r1Compute))
  | 22 => some (.ready (.ring .r1Compute))
  | 23 => some (.waiting (barArrEm r pid t) [] (fun _ => .ring .r1Bar4Wait))
  | 24 => some (.ready (.ring .r1Bar4Wait))
  | 25 => some (.waiting (barWaitEm T r pid t 4) [] (fun _ => if t.val == 0 then .ring .r1RsRmw else .ring .r1Bar5Arr))
  | 26 => some (.ready (.ring .r1RsRmw))
  | 27 => some (.waiting (rsCntRmwEm r pid t r) [] r1RsCont)
  | 28 => some (.ready (.ring .r1Fence))
  | 29 => some (.waiting (fenceEm r pid t) [] (fun _ => .ring .r1Signal))
  | 30 => some (.ready (.ring .r1Signal))
  | 31 => some (.waiting (sigSetEm r pid t r) [] (fun _ => .ring .r1Bar5Arr))
  | 32 => some (.ready (.ring .r1Bar5Arr))
  | 33 => some (.waiting (barArrEm r pid t) [] (fun _ => .ring .r1Bar5Wait))
  | 34 => some (.ready (.ring .r1Bar5Wait))
  | 35 => some (.waiting (barWaitEm T r pid t 5) [] (fun _ => .ring .rDone))
  | 36 => some (.ready (.ring .rDone))
  | _ => none

/-- Barrier arrivals fired on `ctaBar r pid` by a thread at progress `k : Nat`. -/
def barArrOfStep (k : Nat) : Nat :=
  (if 4 ≤ k then 1 else 0) +
  (if 14 ≤ k then 1 else 0) +
  (if 20 ≤ k then 1 else 0) +
  (if 24 ≤ k then 1 else 0) +
  (if 34 ≤ k then 1 else 0)

/-- Number of barrier arrivals by `who` on `ctaBar r pid` in prefix `h.take n`. -/
def barArrivalsIn (h : History) (n : Nat) (r pid : Fin 2) (who : Agent) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩))

def prodStoreOcc (T : Nat) (r j : Fin 2) : Occurrence :=
  .segment (prodAgent r j) ∅ {a | (decodeProdGemm T r j a).isSome}

def prodResetOcc (r j : Fin 2) : Occurrence :=
  .segment (prodAgent r j) ∅ {a | (a == cntAddr r) = true}

def ringR0Occ (T : Nat) (r pid : Fin 2) (t : Fin T) : Occurrence :=
  .segment (ringThr r pid t)
    { gemmAddr T r (peer r) 0 pid t, gemmAddr T r (peer r) 1 pid t }
    { a | (a == symmBufAddr T (peer r) (peer r) pid t) = true }

def ringR1Occ (T : Nat) (r pid : Fin 2) (t : Fin T) : Occurrence :=
  .segment (ringThr r pid t)
    { gemmAddr T r r 0 pid t, gemmAddr T r r 1 pid t, symmBufAddr T r r pid t }
    { a | (a == outAddr T r pid t) = true }

/-- Exact classification of every history occurrence in `ringPTLaunch`. -/
def HistItem (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (ps : Fin 2 → Fin 2 → Nat) (rs : Fin 2 → Fin 2 → Fin T → Nat) (o : Occurrence) : Prop :=
  (∃ r j, o = prodStoreOcc T r j ∧ 1 ≤ ps r j) ∨
  (∃ r j, o = .issued (prodAgent r j) (cntRmwEm r j) ∧ 2 ≤ ps r j) ∨
  (∃ r j, o = .issued (prodAgent r j) (flagSetEm persist r j) ∧ (ps r j = 4 ∨ ps r j = 7)) ∨
  (∃ r j, o = prodResetOcc r j ∧ ps r j = 7) ∨
  (∃ r j, o = .segment (prodAgent r j) ∅ ∅) ∨
  (∃ r pid t, o = .issued (ringThr r pid t) (waitFlagEm r pid t) ∧ 2 ≤ rs r pid t) ∨
  (∃ r pid t, o = ringR0Occ T r pid t ∧ 3 ≤ rs r pid t) ∨
  (∃ r pid t, o = .issued (ringThr r pid t) (barArrEm r pid t) ∧ 4 ≤ rs r pid t) ∨
  (∃ r pid t k, o = .issued (ringThr r pid t) (barWaitEm T r pid t k) ∧ 1 ≤ k ∧ k ≤ 5) ∨
  (∃ r pid, o = .issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r)) ∧
    8 ≤ rs r pid (thr0 hT)) ∨
  (∃ r pid, o = .issued (ringThr r pid (thr0 hT)) (fenceEm r pid (thr0 hT))) ∨
  (∃ r pid, o = .issued (ringThr r pid (thr0 hT)) (sigSetEm r pid (thr0 hT) (peer r)) ∧
    12 ≤ rs r pid (thr0 hT)) ∨
  (∃ r pid, o = .issued (ringThr r pid (thr0 hT)) (waitSigEm r pid (thr0 hT)) ∧
    18 ≤ rs r pid (thr0 hT)) ∨
  (∃ r pid t, o = ringR1Occ T r pid t ∧ 23 ≤ rs r pid t) ∨
  (∃ r pid, o = .issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) r) ∧
    28 ≤ rs r pid (thr0 hT)) ∨
  (∃ r pid, o = .issued (ringThr r pid (thr0 hT)) (sigSetEm r pid (thr0 hT) r) ∧
    32 ≤ rs r pid (thr0 hT)) ∨
  (∃ (r pid : Fin 2) (t : Fin T), o = .segment (ringThr r pid t) ∅ ∅)

private theorem or_r {A B : Prop} (h : B) : A ∨ B := Or.inr h

private theorem histItem_mono {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps ps' : Fin 2 → Fin 2 → Nat} {rs rs' : Fin 2 → Fin 2 → Fin T → Nat} {o : Occurrence}
    (hps : ∀ r j, ps r j ≤ ps' r j)
    (hp47 : ∀ r j, (ps r j = 4 ∨ ps r j = 7) → (ps' r j = 4 ∨ ps' r j = 7))
    (hp7 : ∀ r j, ps r j = 7 → ps' r j = 7)
    (hrs : ∀ r pid t, rs r pid t ≤ rs' r pid t)
    (h : HistItem T hT persist ps rs o) : HistItem T hT persist ps' rs' o := by
  rcases h with ⟨r, j, rfl, h1⟩ | ⟨r, j, rfl, h1⟩ | ⟨r, j, rfl, h1⟩ | ⟨r, j, rfl, h1⟩ |
    ⟨r, j, rfl⟩ | ⟨r, pid, t, rfl, h1⟩ | ⟨r, pid, t, rfl, h1⟩ | ⟨r, pid, t, rfl, h1⟩ |
    ⟨r, pid, t, k, rfl, h1, h2⟩ | ⟨r, pid, rfl, h1⟩ | ⟨r, pid, rfl⟩ | ⟨r, pid, rfl, h1⟩ |
    ⟨r, pid, rfl, h1⟩ | ⟨r, pid, t, rfl, h1⟩ | ⟨r, pid, rfl, h1⟩ | ⟨r, pid, rfl, h1⟩ |
    ⟨r, pid, t, rfl⟩
  · exact .inl ⟨r, j, rfl, le_trans h1 (hps r j)⟩
  · exact .inr (.inl ⟨r, j, rfl, le_trans h1 (hps r j)⟩)
  · exact .inr (.inr (.inl ⟨r, j, rfl, hp47 r j h1⟩))
  · exact .inr (.inr (.inr (.inl ⟨r, j, rfl, hp7 r j h1⟩)))
  · exact or_r (.inr (.inr (.inr (.inl ⟨r, j, rfl⟩))))
  · exact .inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, t, rfl, le_trans h1 (hrs r pid t)⟩)))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, t, rfl, le_trans h1 (hrs r pid t)⟩))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, t, rfl, le_trans h1 (hrs r pid t)⟩)))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, t, k, rfl, h1, h2⟩))))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl, le_trans h1 (hrs r pid _)⟩)))))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl⟩))))))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl, le_trans h1 (hrs r pid _)⟩)))))))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl, le_trans h1 (hrs r pid _)⟩))))))))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, t, rfl, le_trans h1 (hrs r pid t)⟩)))))))))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl, le_trans h1 (hrs r pid _)⟩))))))))))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r, pid, rfl, le_trans h1 (hrs r pid _)⟩)))))))))))))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr ⟨r, pid, t, rfl⟩)))))))))))))))

/-! ## 2. Causal History Milestones (`PTMilestones`) and Full Invariant (`PTInvAt`) -/

/-- Causal milestone ordering & uniqueness invariants over a history `h`. -/
structure PTMilestones (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (ps : Fin 2 → Fin 2 → Nat) (rs : Fin 2 → Fin 2 → Fin T → Nat) (h : History) : Prop where
  histClassify : ∀ (i : Nat) (o : Occurrence), h[i]? = some o → HistItem T hT persist ps rs o
  prodStoreAt : ∀ r j, 1 ≤ ps r j → ∃ i : Nat, h[i]? = some (prodStoreOcc T r j)
  prodStoreUniq : ∀ r j (i₁ i₂ : Nat), h[i₁]? = some (prodStoreOcc T r j) → h[i₂]? = some (prodStoreOcc T r j) → i₁ = i₂
  cntRmwAt : ∀ r j, 2 ≤ ps r j → ∃ i : Nat, h[i]? = some (Occurrence.issued (prodAgent r j) (cntRmwEm r j))
  cntRmwUniq : ∀ r j (i₁ i₂ : Nat),
    h[i₁]? = some (Occurrence.issued (prodAgent r j) (cntRmwEm r j)) →
    h[i₂]? = some (Occurrence.issued (prodAgent r j) (cntRmwEm r j)) → i₁ = i₂
  prodStoreBeforeRmw : ∀ r j (i : Nat),
    h[i]? = some (Occurrence.issued (prodAgent r j) (cntRmwEm r j)) →
    ∃ k < i, h[k]? = some (prodStoreOcc T r j)
  flagSetAt : ∀ r j, (ps r j = 4 ∨ ps r j = 7) →
    ∃ i : Nat, h[i]? = some (Occurrence.issued (prodAgent r j) (flagSetEm persist r j))
  flagSetUniq : ∀ r j₁ j₂ (i₁ i₂ : Nat),
    h[i₁]? = some (Occurrence.issued (prodAgent r j₁) (flagSetEm persist r j₁)) →
    h[i₂]? = some (Occurrence.issued (prodAgent r j₂) (flagSetEm persist r j₂)) → j₁ = j₂ ∧ i₁ = i₂
  flagSetAfterRmw : ∀ r jL (i : Nat),
    h[i]? = some (Occurrence.issued (prodAgent r jL) (flagSetEm persist r jL)) →
    ∃ k < i, h[k]? = some (Occurrence.issued (prodAgent r jL) (cntRmwEm r jL)) ∧
      ∀ j' ≠ jL, ∃ m < k, h[m]? = some (Occurrence.issued (prodAgent r j') (cntRmwEm r j'))
  resetAfterRmw : ∀ r jL (i : Nat),
    h[i]? = some (prodResetOcc r jL) →
    ∃ k < i, h[k]? = some (Occurrence.issued (prodAgent r jL) (cntRmwEm r jL)) ∧
      ∀ j' ≠ jL, ∃ m < k, h[m]? = some (Occurrence.issued (prodAgent r j') (cntRmwEm r j'))
  noResetBeforeRmw : ∀ r j₁ j₂ (i₁ i₂ : Nat),
    h[i₁]? = some (prodResetOcc r j₁) →
    h[i₂]? = some (Occurrence.issued (prodAgent r j₂) (cntRmwEm r j₂)) → i₂ < i₁
  resetUniq : ∀ r j₁ j₂ (i₁ i₂ : Nat),
    h[i₁]? = some (prodResetOcc r j₁) → h[i₂]? = some (prodResetOcc r j₂) → j₁ = j₂ ∧ i₁ = i₂
  waitFlagAt : ∀ r pid t, 2 ≤ rs r pid t → ∃ i : Nat, h[i]? = some (Occurrence.issued (ringThr r pid t) (waitFlagEm r pid t))
  waitFlagAfterFlagSet : ∀ (r pid : Fin 2) (t : Fin T) (i : Nat),
    h[i]? = some (Occurrence.issued (ringThr r pid t) (waitFlagEm r pid t)) →
    ∃ j k, k < i ∧ h[k]? = some (Occurrence.issued (prodAgent r j) (flagSetEm persist r j))
  r0AfterWaitFlag : ∀ (r pid : Fin 2) (t : Fin T) (i : Nat),
    h[i]? = some (ringR0Occ T r pid t) →
    ∃ k < i, h[k]? = some (Occurrence.issued (ringThr r pid t) (waitFlagEm r pid t))
  r1AfterWaitFlag : ∀ (r pid : Fin 2) (t : Fin T) (i : Nat),
    h[i]? = some (ringR1Occ T r pid t) →
    ∃ k < i, h[k]? = some (Occurrence.issued (ringThr r pid t) (waitFlagEm r pid t))
  r0At : ∀ (r pid : Fin 2) (t : Fin T), 3 ≤ rs r pid t → ∃ i : Nat, h[i]? = some (ringR0Occ T r pid t)
  r0Uniq : ∀ (r pid : Fin 2) (t : Fin T) (i₁ i₂ : Nat), h[i₁]? = some (ringR0Occ T r pid t) → h[i₂]? = some (ringR0Occ T r pid t) → i₁ = i₂
  barArrAfterR0 : ∀ (r pid : Fin 2) (t : Fin T) (i : Nat),
    h[i]? = some (Occurrence.issued (ringThr r pid t) (barArrEm r pid t)) →
    ∃ k < i, h[k]? = some (ringR0Occ T r pid t)
  barWait1At : ∀ r pid t, 6 ≤ rs r pid t → ∃ i : Nat, h[i]? = some (Occurrence.issued (ringThr r pid t) (barWaitEm T r pid t 1))
  rsRmw0At : ∀ r pid, 8 ≤ rs r pid (thr0 hT) →
    ∃ i : Nat, h[i]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r)))
  rsRmw0Uniq : ∀ r pid (i₁ i₂ : Nat),
    h[i₁]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r))) →
    h[i₂]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r))) → i₁ = i₂
  rsRmw0AfterBar1 : ∀ r pid (i : Nat),
    h[i]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r))) →
    ∃ k < i, h[k]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (barWaitEm T r pid (thr0 hT) 1))
  sig0At : ∀ r pidL,
    (∀ pid ≠ pidL, 12 ≤ rs r pid (thr0 hT)) → 12 ≤ rs r pidL (thr0 hT) →
    ∃ (pid' : Fin 2) (i : Nat), h[i]? = some (Occurrence.issued (ringThr r pid' (thr0 hT)) (sigSetEm r pid' (thr0 hT) (peer r)))
  sig0Uniq : ∀ r pid₁ pid₂ (i₁ i₂ : Nat),
    h[i₁]? = some (Occurrence.issued (ringThr r pid₁ (thr0 hT)) (sigSetEm r pid₁ (thr0 hT) (peer r))) →
    h[i₂]? = some (Occurrence.issued (ringThr r pid₂ (thr0 hT)) (sigSetEm r pid₂ (thr0 hT) (peer r))) →
    pid₁ = pid₂ ∧ i₁ = i₂
  sig0AfterRsRmw0 : ∀ r pidL (i : Nat),
    h[i]? = some (Occurrence.issued (ringThr r pidL (thr0 hT)) (sigSetEm r pidL (thr0 hT) (peer r))) →
    ∃ k < i, h[k]? = some (Occurrence.issued (ringThr r pidL (thr0 hT)) (rsCntRmwEm r pidL (thr0 hT) (peer r))) ∧
      ∀ pid' ≠ pidL, ∃ m < k, h[m]? = some (Occurrence.issued (ringThr r pid' (thr0 hT)) (rsCntRmwEm r pid' (thr0 hT) (peer r)))
  waitSigAt : ∀ r pid, 18 ≤ rs r pid (thr0 hT) →
    ∃ i : Nat, h[i]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (waitSigEm r pid (thr0 hT)))
  waitSigAfterSig0 : ∀ r pid (i : Nat),
    h[i]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (waitSigEm r pid (thr0 hT))) →
    ∃ pidL k, k < i ∧ h[k]? = some (Occurrence.issued (ringThr (peer r) pidL (thr0 hT)) (sigSetEm (peer r) pidL (thr0 hT) r))
  barArr3AfterWaitSig : ∀ r pid (i : Nat),
    h[i]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (barArrEm r pid (thr0 hT))) →
    3 ≤ barArrivalsIn h (i + 1) r pid (ringThr r pid (thr0 hT)) →
    ∃ k < i, h[k]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (waitSigEm r pid (thr0 hT)))
  barWait3At : ∀ r pid t, 22 ≤ rs r pid t → ∃ i : Nat, h[i]? = some (Occurrence.issued (ringThr r pid t) (barWaitEm T r pid t 3))
  r1AfterBarWait3 : ∀ r pid t (i : Nat),
    h[i]? = some (ringR1Occ T r pid t) →
    ∃ k < i, h[k]? = some (Occurrence.issued (ringThr r pid t) (barWaitEm T r pid t 3))
  r1Uniq : ∀ r pid t (i₁ i₂ : Nat), h[i₁]? = some (ringR1Occ T r pid t) → h[i₂]? = some (ringR1Occ T r pid t) → i₁ = i₂

/-- Full inductive run invariant at progress `(ps, rs)` for `ringPTLaunch`. -/
structure PTInvAt (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (s₀ : DistState)
    (c : Config PTPC) (ps : Fin 2 → Fin 2 → Nat) (rs : Fin 2 → Fin 2 → Fin T → Nat) : Prop where
  noPending : c.pending = []
  otherNone : ∀ a, ptWho? T a = none → c.pc a = none
  psBound : ∀ r j, ps r j ≤ 7
  rsBound : ∀ r pid t, rs r pid t ≤ 37
  nonZeroSkip : ∀ r pid (t : Fin T), t.val ≠ 0 →
    (rs r pid t < 6 ∨ 12 ≤ rs r pid t) ∧
    (rs r pid t ≠ 16 ∧ rs r pid t ≠ 17) ∧
    (rs r pid t < 26 ∨ 32 ≤ rs r pid t)
  prodPC : ∀ r j, c.pc (prodAgent r j) = prodCursorAt persist r j (ps r j)
  ringPC : ∀ r pid t, c.pc (ringThr r pid t) = ringCursorAt T r pid t (rs r pid t)
  barCount : ∀ r pid, Counter.value (fun _ => 0) c.trace (ctaBar r pid) = ∑ t : Fin T, barArrOfStep (rs r pid t)
  barArrTrace : ∀ r pid t, barArrivalsIn c.history c.history.length r pid (ringThr r pid t) = barArrOfStep (rs r pid t)
  barSync1 : ∀ r pid t₁ t₂, 6 ≤ rs r pid t₁ → 4 ≤ rs r pid t₂
  barSync2 : ∀ r pid t₁ t₂, 16 ≤ rs r pid t₁ → 14 ≤ rs r pid t₂
  barSync3 : ∀ r pid t₁ t₂, 22 ≤ rs r pid t₁ → 20 ≤ rs r pid t₂
  barSync4 : ∀ r pid t₁ t₂, 26 ≤ rs r pid t₁ → 24 ≤ rs r pid t₂
  barSync5 : ∀ r pid t₁ t₂, 36 ≤ rs r pid t₁ → 34 ≤ rs r pid t₂
  prodState : ∀ r : Fin 2,
    (let arrived := (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps r j).card
     (arrived < 2 ∧
      c.mem.cell (cntAddr r) = .of .nat arrived ∧
      c.mem.cell (flagAddr r) = .of .nat 0 ∧
      (∀ j, ps r j ≤ 1 ∨ ps r j = 5 ∨ ps r j = 6)) ∨
     (arrived = 2 ∧ ∃ jL : Fin 2,
      (ps r jL = 2 ∨ ps r jL = 3 ∨ ps r jL = 4 ∨ ps r jL = 7) ∧
      (∀ j ≠ jL, ps r j = 5 ∨ ps r j = 6) ∧
      c.mem.cell (cntAddr r) = (if ps r jL = 7 then .of .nat 0 else .of .nat 2) ∧
      c.mem.cell (flagAddr r) = (if 4 ≤ ps r jL then .of .nat 1 else .of .nat 0)))
  r0State : ∀ r : Fin 2,
    (let t0 : Fin T := (thr0 hT)
     let arrived := (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid t0).card
     (arrived < 2 ∧
      c.mem.cell (rsCntAddr r (peer r)) = .of .nat arrived ∧
      c.mem.cell (symmSigAddr (peer r) (peer r)) = .of .nat 0 ∧
      (∀ pid, rs r pid t0 ≤ 7 ∨ 12 ≤ rs r pid t0)) ∨
     (arrived = 2 ∧ ∃ pidL : Fin 2,
      (∀ pid ≠ pidL, 12 ≤ rs r pid t0) ∧
      c.mem.cell (rsCntAddr r (peer r)) = .of .nat 2 ∧
      c.mem.cell (symmSigAddr (peer r) (peer r)) = (if 12 ≤ rs r pidL t0 then .of .nat 1 else .of .nat 0)))
  r1State : ∀ r : Fin 2,
    (let t0 : Fin T := (thr0 hT)
     let arrived := (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid t0).card
     (arrived < 2 ∧
      c.mem.cell (rsCntAddr r r) = .of .nat arrived ∧
      c.mem.cell (symmSigAddr (peer r) r) = .of .nat 0 ∧
      (∀ pid, rs r pid t0 ≤ 27 ∨ 32 ≤ rs r pid t0)) ∨
     (arrived = 2 ∧ ∃ pidL : Fin 2,
      (∀ pid ≠ pidL, 32 ≤ rs r pid t0) ∧
      c.mem.cell (rsCntAddr r r) = .of .nat 2 ∧
      c.mem.cell (symmSigAddr (peer r) r) = (if 32 ≤ rs r pidL t0 then .of .nat 1 else .of .nat 0)))
  sig0ImpliesMem : ∀ r pid (i : Nat),
    c.history[i]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (sigSetEm r pid (thr0 hT) (peer r))) →
    c.mem.cell (symmSigAddr (peer r) (peer r)) = .of .nat 1
  -- Records the last-arriver RMW ordering as soon as `jL` or `pidL` wins `old = 1`!
  prodLastRmwOrder : ∀ r jL, (ps r jL = 2 ∨ ps r jL = 3 ∨ ps r jL = 4 ∨ ps r jL = 7) →
    ∃ k : Nat, c.history[k]? = some (Occurrence.issued (prodAgent r jL) (cntRmwEm r jL)) ∧
      ∀ j' ≠ jL, ∃ m < k, c.history[m]? = some (Occurrence.issued (prodAgent r j') (cntRmwEm r j'))
  r0LastRmwOrder : ∀ r pidL, (8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11) →
    ∃ k : Nat, c.history[k]? = some (Occurrence.issued (ringThr r pidL (thr0 hT)) (rsCntRmwEm r pidL (thr0 hT) (peer r))) ∧
      ∀ pid' ≠ pidL, ∃ m < k, c.history[m]? = some (Occurrence.issued (ringThr r pid' (thr0 hT)) (rsCntRmwEm r pid' (thr0 hT) (peer r)))
  flagImpliesProd : ∀ r pid t, 2 ≤ rs r pid t → ∀ j, 2 ≤ ps r j
  sigImpliesR0 : ∀ r pid, 18 ≤ rs r pid (thr0 hT) → ∀ pid', 8 ≤ rs (peer r) pid' (thr0 hT)
  gemmVal : ∀ r j slot pid t, 1 ≤ ps r j →
    c.mem.cell (gemmAddr T r j slot pid t) = .of .fp16 (some (vals r j slot pid t))
  symmVal : ∀ r pid t, 3 ≤ rs r pid t →
    c.mem.cell (symmBufAddr T (peer r) (peer r) pid t) =
      .of .fp16 (some (vals r (peer r) 0 pid t + vals r (peer r) 1 pid t))
  outVal : ∀ r pid t, 23 ≤ rs r pid t →
    c.mem.cell (outAddr T r pid t) =
      .of .fp16 (some ((vals r r 0 pid t + vals r r 1 pid t) +
                       (vals (peer r) r 0 pid t + vals (peer r) r 1 pid t)))
  frame : ∀ p, ¬ IsRingPTCell T p → c.mem.cell p = s₀.cell p
  ms : PTMilestones T hT persist ps rs c.history

/-- Existential wrapper for `PTInvAt`. -/
def PTInv (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) (s₀ : DistState) (c : Config PTPC) : Prop :=
  ∃ ps rs, PTInvAt T hT persist vals s₀ c ps rs

private theorem barCount_eq {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    {s₀ : DistState} {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs) (r pid : Fin 2) :
    Counter.value (fun _ => 0) (s.history.filterMap Occurrence.event?) (ctaBar r pid) =
      ∑ t : Fin T, barArrOfStep (rs r pid t) := inv.barCount r pid

/-! ## 3. Generic Arithmetic, History, and Milestone Lifting Helpers -/

theorem card_fin2_filter_eq_two {P : Fin 2 → Prop} [DecidablePred P] :
    (Finset.univ.filter P).card = 2 ↔ P 0 ∧ P 1 := by
  constructor
  · intro h
    have hall : Finset.univ.filter P = Finset.univ := Finset.eq_univ_of_card _ (by simpa using h)
    have h0 : (0 : Fin 2) ∈ Finset.univ.filter P := hall.symm ▸ Finset.mem_univ (0 : Fin 2)
    have h1 : (1 : Fin 2) ∈ Finset.univ.filter P := hall.symm ▸ Finset.mem_univ (1 : Fin 2)
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at h0 h1
    exact ⟨h0, h1⟩
  · rintro ⟨h0, h1⟩
    have hall : Finset.univ.filter P = Finset.univ := by ext x; fin_cases x <;> simp [h0, h1]
    rw [hall, Finset.card_univ, Fintype.card_fin]

theorem card_fin2_filter_lt_two {P : Fin 2 → Prop} [DecidablePred P] :
    (Finset.univ.filter P).card < 2 ↔ ¬ (P 0 ∧ P 1) := by
  have hle : (Finset.univ.filter P).card ≤ 2 := (Finset.card_le_univ _).trans (by simp)
  constructor
  · intro hlt hboth; have := card_fin2_filter_eq_two.mpr hboth; omega
  · intro hnot; by_contra hge; exact hnot (card_fin2_filter_eq_two.mp (by omega))

private theorem card_fin2_add_one {P Q : Fin 2 → Prop} [DecidablePred P] [DecidablePred Q]
    {a : Fin 2} (hPa : ¬ P a) (hQa : Q a) (hoth : ∀ x ≠ a, Q x ↔ P x) :
    (Finset.univ.filter Q).card = (Finset.univ.filter P).card + 1 := by
  have heq : Finset.univ.filter Q = insert a (Finset.univ.filter P) := by
    ext x; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
    by_cases hx : x = a
    · subst hx; simp [hQa]
    · simp [hx, hoth x hx]
  rw [heq, Finset.card_insert_of_notMem (by simp [hPa])]

private theorem sum_barArr_lt {T : Nat} {f : Fin T → Nat} {k : Nat} {t₀ : Fin T}
    (hle : ∀ t : Fin T, f t ≤ k) (hlt : f t₀ < k) : (∑ t : Fin T, f t) < k * T := by
  have hsum := Finset.sum_lt_sum (s := Finset.univ) (f := f) (g := fun _ => k)
    (fun t _ => hle t) ⟨t₀, Finset.mem_univ t₀, hlt⟩
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at hsum
  rw [Nat.mul_comm] at hsum; exact hsum

private theorem barArrOfStep_le {s : Nat} :
    (s < 14 → barArrOfStep s ≤ 1) ∧
    (s < 20 → barArrOfStep s ≤ 2) ∧
    (s < 24 → barArrOfStep s ≤ 3) ∧
    (s < 34 → barArrOfStep s ≤ 4) ∧
    barArrOfStep s ≤ 5 := by
  unfold barArrOfStep
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, ?_⟩ <;> (split_ifs <;> omega)

private theorem barArrOfStep_lt {s : Nat} :
    (s < 4 → barArrOfStep s < 1) ∧
    (s < 14 → barArrOfStep s < 2) ∧
    (s < 20 → barArrOfStep s < 3) ∧
    (s < 24 → barArrOfStep s < 4) ∧
    (s < 34 → barArrOfStep s < 5) := by
  unfold barArrOfStep
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩ <;> (split_ifs <;> omega)

private theorem bar_all_arrived_1 {T : Nat} {f : Fin T → Nat}
    (hsum : 1 * T ≤ ∑ t : Fin T, barArrOfStep (f t))
    (hsync : ∀ t₁ t₂, 6 ≤ f t₁ → 4 ≤ f t₂) : ∀ t : Fin T, 4 ≤ f t := by
  by_cases hex : ∃ t₁, 6 ≤ f t₁
  · obtain ⟨t₁, ht₁⟩ := hex; exact fun t => hsync t₁ t ht₁
  · push Not at hex; intro t; by_contra hlt
    have := sum_barArr_lt (f := fun u => barArrOfStep (f u)) (t₀ := t) (fun u => barArrOfStep_le.1 (by have := hex u; omega)) (barArrOfStep_lt.1 (by omega))
    dsimp only at this; omega

private theorem bar_all_arrived_2 {T : Nat} {f : Fin T → Nat}
    (hsum : 2 * T ≤ ∑ t : Fin T, barArrOfStep (f t))
    (hsync : ∀ t₁ t₂, 16 ≤ f t₁ → 14 ≤ f t₂) : ∀ t : Fin T, 14 ≤ f t := by
  by_cases hex : ∃ t₁, 16 ≤ f t₁
  · obtain ⟨t₁, ht₁⟩ := hex; exact fun t => hsync t₁ t ht₁
  · push Not at hex; intro t; by_contra hlt
    have := sum_barArr_lt (f := fun u => barArrOfStep (f u)) (t₀ := t) (fun u => barArrOfStep_le.2.1 (by have := hex u; omega)) (barArrOfStep_lt.2.1 (by omega))
    dsimp only at this; omega

private theorem bar_all_arrived_3 {T : Nat} {f : Fin T → Nat}
    (hsum : 3 * T ≤ ∑ t : Fin T, barArrOfStep (f t))
    (hsync : ∀ t₁ t₂, 22 ≤ f t₁ → 20 ≤ f t₂) : ∀ t : Fin T, 20 ≤ f t := by
  by_cases hex : ∃ t₁, 22 ≤ f t₁
  · obtain ⟨t₁, ht₁⟩ := hex; exact fun t => hsync t₁ t ht₁
  · push Not at hex; intro t; by_contra hlt
    have := sum_barArr_lt (f := fun u => barArrOfStep (f u)) (t₀ := t) (fun u => barArrOfStep_le.2.2.1 (by have := hex u; omega)) (barArrOfStep_lt.2.2.1 (by omega))
    dsimp only at this; omega

private theorem bar_all_arrived_4 {T : Nat} {f : Fin T → Nat}
    (hsum : 4 * T ≤ ∑ t : Fin T, barArrOfStep (f t))
    (hsync : ∀ t₁ t₂, 26 ≤ f t₁ → 24 ≤ f t₂) : ∀ t : Fin T, 24 ≤ f t := by
  by_cases hex : ∃ t₁, 26 ≤ f t₁
  · obtain ⟨t₁, ht₁⟩ := hex; exact fun t => hsync t₁ t ht₁
  · push Not at hex; intro t; by_contra hlt
    have := sum_barArr_lt (f := fun u => barArrOfStep (f u)) (t₀ := t) (fun u => barArrOfStep_le.2.2.2.1 (by have := hex u; omega)) (barArrOfStep_lt.2.2.2.1 (by omega))
    dsimp only at this; omega

private theorem bar_all_arrived_5 {T : Nat} {f : Fin T → Nat}
    (hsum : 5 * T ≤ ∑ t : Fin T, barArrOfStep (f t)) : ∀ t : Fin T, 34 ≤ f t := by
  intro t; by_contra hlt
  have := sum_barArr_lt (f := fun u => barArrOfStep (f u)) (t₀ := t) (fun u => barArrOfStep_le.2.2.2.2) (barArrOfStep_lt.2.2.2.2 (by omega))
  dsimp only at this; omega

theorem getElem?_append_one_cases {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : (l ++ [x])[i]? = some y) :
    (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ y = x) := by
  by_cases hlt : i < l.length
  · rw [List.getElem?_append_left hlt] at h; exact .inl ⟨hlt, h⟩
  · by_cases heq : i = l.length
    · subst heq; simp at h; exact .inr ⟨rfl, h.symm⟩
    · rw [List.getElem?_eq_none (by simp; omega)] at h; cases h

theorem getElem?_append_left_of_some {α : Type} {l : List α} {x y : α} {i : Nat}
    (h : l[i]? = some y) : (l ++ [x])[i]? = some y := by
  have hlt : i < l.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at h; cases h
  rw [List.getElem?_append_left hlt]; exact h

private theorem idx_lt_length_of_some {α : Type} {l : List α} {x : α} {i : Nat} (h : l[i]? = some x) :
    i < l.length := by
  by_contra hge; rw [List.getElem?_eq_none (by omega)] at h; cases h

private theorem barArrivalsIn_append_prefix {h : History} {o : Occurrence} {n : Nat}
    {r pid : Fin 2} {who : Agent} (hn : n ≤ h.length) :
    barArrivalsIn (h ++ [o]) n r pid who = barArrivalsIn h n r pid who := by
  unfold barArrivalsIn; rw [List.take_append_of_le_length hn]

private theorem barArrivalsIn_append_full {h : History} {o : Occurrence} {r pid : Fin 2} {who : Agent} :
    barArrivalsIn (h ++ [o]) (h ++ [o]).length r pid who =
      barArrivalsIn h h.length r pid who +
      match o.event? with
      | some ae => if ae.1 = who ∧ ae.2.bump? = some ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩ then 1 else 0
      | none => 0 := by
  unfold barArrivalsIn
  rw [List.take_length, List.take_length, List.filterMap_append, List.countP_append]
  cases ho : o.event? with
  | none => simp [List.filterMap, ho]
  | some ae => simp [List.filterMap, ho]

private theorem barArrivalsIn_append_seg {h : History} {a : Agent} {R W : Set Addr} {r pid : Fin 2} {who : Agent} :
    barArrivalsIn (h ++ [Occurrence.segment a R W]) (h ++ [Occurrence.segment a R W]).length r pid who =
      barArrivalsIn h h.length r pid who := by
  rw [barArrivalsIn_append_full]; simp [Occurrence.event?]

theorem counterValue_append_seg {h : History} {a : Agent} {R W : Set Addr} {c : Counter} :
    Counter.value (fun _ => 0) ((h ++ [Occurrence.segment a R W]).filterMap Occurrence.event?) c =
      Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c := by
  have hfm : (h ++ [Occurrence.segment a R W]).filterMap Occurrence.event? = h.filterMap Occurrence.event? := by
    rw [List.filterMap_append]; simp [Occurrence.event?]
  rw [hfm]

theorem counterValue_append_issued {h : History} {a : Agent} {em : Emission} {c : Counter} :
    Counter.value (fun _ => 0) ((h ++ [Occurrence.issued a em]).filterMap Occurrence.event?) c =
      match em.event.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c) b.amount
                  else Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c
      | none => Counter.value (fun _ => 0) (h.filterMap Occurrence.event?) c := by
  have hfm : (h ++ [Occurrence.issued a em]).filterMap Occurrence.event? =
      h.filterMap Occurrence.event? ++ [(em.actor, em.event)] := by
    rw [List.filterMap_append]; simp [Occurrence.event?]
  rw [hfm]; unfold Counter.value; rw [List.foldl_append]; rfl

private theorem sum_barArr_update {T : Nat} (f : Fin T → Nat) (t₀ : Fin T) (v : Nat)
    (hinc : barArrOfStep v = barArrOfStep (f t₀) + 1) :
    (∑ t : Fin T, barArrOfStep (if t = t₀ then v else f t)) =
      (∑ t : Fin T, barArrOfStep (f t)) + 1 := by
  have h1 : ∀ t : Fin T, barArrOfStep (if t = t₀ then v else f t) =
      if t = t₀ then barArrOfStep v else barArrOfStep (f t) := fun t => by split_ifs <;> rfl
  simp_rw [h1]
  rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ t₀)]
  rw [← Finset.add_sum_erase Finset.univ (fun t => barArrOfStep (f t)) (Finset.mem_univ t₀)]
  simp only [↓reduceIte]
  have heq : (∑ x ∈ Finset.univ.erase t₀, if x = t₀ then barArrOfStep v else barArrOfStep (f x)) =
      ∑ x ∈ Finset.univ.erase t₀, barArrOfStep (f x) :=
    Finset.sum_congr rfl fun x hx => if_neg (Finset.ne_of_mem_erase hx)
  rw [heq, hinc]; omega

private theorem sum_barArr_update_eq {T : Nat} (f : Fin T → Nat) (t₀ : Fin T) (v : Nat)
    (heqv : barArrOfStep v = barArrOfStep (f t₀)) :
    (∑ t : Fin T, barArrOfStep (if t = t₀ then v else f t)) =
      (∑ t : Fin T, barArrOfStep (f t)) := by
  refine Finset.sum_congr rfl fun t _ => ?_
  by_cases h : t = t₀
  · subst h; rw [if_pos rfl, heqv]
  · rw [if_neg h]

/-- Updating a single `(r₀, pid₀, t₀)` entry of `rs` to `v`. -/
def updRS {T : Nat} (rs : Fin 2 → Fin 2 → Fin T → Nat) (r₀ pid₀ : Fin 2) (t₀ : Fin T) (v : Nat) :
    Fin 2 → Fin 2 → Fin T → Nat :=
  fun r pid t => if r = r₀ ∧ pid = pid₀ ∧ t = t₀ then v else rs r pid t

/-- Updating a single `(r₀, j₀)` entry of `ps` to `v`. -/
def updPS (ps : Fin 2 → Fin 2 → Nat) (r₀ j₀ : Fin 2) (v : Nat) : Fin 2 → Fin 2 → Nat :=
  fun r j => if r = r₀ ∧ j = j₀ then v else ps r j

/-- Master milestone append-lifter: lifts all 30 milestone fields across `h ++ [o]`. -/
private theorem ptMilestones_append {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps ps' : Fin 2 → Fin 2 → Nat} {rs rs' : Fin 2 → Fin 2 → Fin T → Nat}
    {h : History} {o : Occurrence}
    (m : PTMilestones T hT persist ps rs h)
    (hps : ∀ r j, ps r j ≤ ps' r j)
    (hp47 : ∀ r j, (ps r j = 4 ∨ ps r j = 7) → (ps' r j = 4 ∨ ps' r j = 7))
    (hp7 : ∀ r j, ps r j = 7 → ps' r j = 7)
    (hrs : ∀ r pid t, rs r pid t ≤ rs' r pid t)
    (hnew : HistItem T hT persist ps' rs' o)
    (hProdStoreAt : ∀ r j, 1 ≤ ps' r j → ¬ (1 ≤ ps r j) → o = prodStoreOcc T r j)
    (hCntRmwAt : ∀ r j, 2 ≤ ps' r j → ¬ (2 ≤ ps r j) → o = .issued (prodAgent r j) (cntRmwEm r j))
    (hFlagSetAt : ∀ r j, (ps' r j = 4 ∨ ps' r j = 7) → ¬ (ps r j = 4 ∨ ps r j = 7) →
      o = .issued (prodAgent r j) (flagSetEm persist r j))
    (hWaitFlagAt : ∀ r pid t, 2 ≤ rs' r pid t → ¬ (2 ≤ rs r pid t) → o = .issued (ringThr r pid t) (waitFlagEm r pid t))
    (hR0At : ∀ r pid t, 3 ≤ rs' r pid t → ¬ (3 ≤ rs r pid t) → o = ringR0Occ T r pid t)
    (hBarWait1At : ∀ r pid t, 6 ≤ rs' r pid t → ¬ (6 ≤ rs r pid t) → o = .issued (ringThr r pid t) (barWaitEm T r pid t 1))
    (hRsRmw0At : ∀ r pid, 8 ≤ rs' r pid (thr0 hT) → ¬ (8 ≤ rs r pid (thr0 hT)) →
      o = .issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r)))
    (hSig0At : ∀ r pidL, (∀ pid ≠ pidL, 12 ≤ rs' r pid (thr0 hT)) → 12 ≤ rs' r pidL (thr0 hT) →
      ¬ ((∀ pid ≠ pidL, 12 ≤ rs r pid (thr0 hT)) ∧ 12 ≤ rs r pidL (thr0 hT)) →
      ∃ pid' : Fin 2, (∃ i : Nat, h[i]? = some (Occurrence.issued (ringThr r pid' (thr0 hT)) (sigSetEm r pid' (thr0 hT) (peer r)))) ∨
        o = Occurrence.issued (ringThr r pid' (thr0 hT)) (sigSetEm r pid' (thr0 hT) (peer r)))
    (hWaitSigAt : ∀ r pid, 18 ≤ rs' r pid (thr0 hT) → ¬ (18 ≤ rs r pid (thr0 hT)) →
      o = Occurrence.issued (ringThr r pid (thr0 hT)) (waitSigEm r pid (thr0 hT)))
    (hBarWait3At : ∀ (r pid : Fin 2) (t : Fin T), 22 ≤ rs' r pid t → ¬ (22 ≤ rs r pid t) → o = Occurrence.issued (ringThr r pid t) (barWaitEm T r pid t 3))
    (hProdStoreFresh : ∀ r j, o = prodStoreOcc T r j → ∀ i : Nat, h[i]? ≠ some (prodStoreOcc T r j))
    (hCntRmwFresh : ∀ r j, o = Occurrence.issued (prodAgent r j) (cntRmwEm r j) →
      (∀ i : Nat, h[i]? ≠ some (Occurrence.issued (prodAgent r j) (cntRmwEm r j))) ∧
      (∃ k : Nat, h[k]? = some (prodStoreOcc T r j)) ∧
      (∀ (j' : Fin 2) (i' : Nat), h[i']? ≠ some (prodResetOcc r j')))
    (hFlagSetFresh : ∀ r j, o = Occurrence.issued (prodAgent r j) (flagSetEm persist r j) →
      (∀ (j' : Fin 2) (i : Nat), h[i]? ≠ some (Occurrence.issued (prodAgent r j') (flagSetEm persist r j'))) ∧
      (∃ k : Nat, h[k]? = some (Occurrence.issued (prodAgent r j) (cntRmwEm r j)) ∧
        ∀ j' ≠ j, ∃ m < k, h[m]? = some (Occurrence.issued (prodAgent r j') (cntRmwEm r j'))))
    (hResetFresh : ∀ r j, o = prodResetOcc r j →
      (∀ (j' : Fin 2) (i : Nat), h[i]? ≠ some (prodResetOcc r j')) ∧
      (∃ k : Nat, h[k]? = some (Occurrence.issued (prodAgent r j) (cntRmwEm r j)) ∧
        ∀ j' ≠ j, ∃ m < k, h[m]? = some (Occurrence.issued (prodAgent r j') (cntRmwEm r j'))))
    (hWaitFlagFresh : ∀ (r pid : Fin 2) (t : Fin T), o = Occurrence.issued (ringThr r pid t) (waitFlagEm r pid t) →
      ∃ (j : Fin 2) (k : Nat), h[k]? = some (Occurrence.issued (prodAgent r j) (flagSetEm persist r j)))
    (hR0Fresh : ∀ (r pid : Fin 2) (t : Fin T), o = ringR0Occ T r pid t →
      (∀ i : Nat, h[i]? ≠ some (ringR0Occ T r pid t)) ∧
      (∃ k : Nat, h[k]? = some (Occurrence.issued (ringThr r pid t) (waitFlagEm r pid t))))
    (hBarArrFresh : ∀ (r pid : Fin 2) (t : Fin T), o = Occurrence.issued (ringThr r pid t) (barArrEm r pid t) →
      ∃ k : Nat, h[k]? = some (ringR0Occ T r pid t))
    (hRsRmw0Fresh : ∀ r pid, o = Occurrence.issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r)) →
      (∀ i : Nat, h[i]? ≠ some (Occurrence.issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r)))) ∧
      (∃ k : Nat, h[k]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (barWaitEm T r pid (thr0 hT) 1))))
    (hSig0Fresh : ∀ r pid, o = Occurrence.issued (ringThr r pid (thr0 hT)) (sigSetEm r pid (thr0 hT) (peer r)) →
      (∀ (pid' : Fin 2) (i : Nat), h[i]? ≠ some (Occurrence.issued (ringThr r pid' (thr0 hT)) (sigSetEm r pid' (thr0 hT) (peer r)))) ∧
      (∃ k : Nat, h[k]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r))) ∧
        ∀ pid' ≠ pid, ∃ m < k, h[m]? = some (Occurrence.issued (ringThr r pid' (thr0 hT)) (rsCntRmwEm r pid' (thr0 hT) (peer r)))))
    (hWaitSigFresh : ∀ r pid, o = Occurrence.issued (ringThr r pid (thr0 hT)) (waitSigEm r pid (thr0 hT)) →
      ∃ (pidL : Fin 2) (k : Nat), h[k]? = some (Occurrence.issued (ringThr (peer r) pidL (thr0 hT)) (sigSetEm (peer r) pidL (thr0 hT) r)))
    (hBarArr3Fresh : ∀ r pid, o = Occurrence.issued (ringThr r pid (thr0 hT)) (barArrEm r pid (thr0 hT)) →
      3 ≤ barArrivalsIn (h ++ [o]) (h.length + 1) r pid (ringThr r pid (thr0 hT)) →
      ∃ k : Nat, h[k]? = some (Occurrence.issued (ringThr r pid (thr0 hT)) (waitSigEm r pid (thr0 hT))))
    (hR1Fresh : ∀ (r pid : Fin 2) (t : Fin T), o = ringR1Occ T r pid t →
      (∀ i : Nat, h[i]? ≠ some (ringR1Occ T r pid t)) ∧
      (∃ k : Nat, h[k]? = some (Occurrence.issued (ringThr r pid t) (waitFlagEm r pid t))) ∧
      (∃ k : Nat, h[k]? = some (Occurrence.issued (ringThr r pid t) (barWaitEm T r pid t 3)))) :
    PTMilestones T hT persist ps' rs' (h ++ [o]) where
  histClassify i x hi := by
    rcases getElem?_append_one_cases hi with ⟨_, hx⟩ | ⟨_, rfl⟩
    · exact histItem_mono hps hp47 hp7 hrs (m.histClassify i x hx)
    · exact hnew
  prodStoreAt r j h1 := by
    by_cases h0 : 1 ≤ ps r j
    · obtain ⟨i, hi⟩ := m.prodStoreAt r j h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hProdStoreAt r j h1 h0]⟩
  prodStoreUniq r j i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨_, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.prodStoreUniq r j i₁ i₂ ho₁ ho₂
    · exact (hProdStoreFresh r j he₂.symm i₁ ho₁).elim
    · exact (hProdStoreFresh r j he₁.symm i₂ ho₂).elim
    · rfl
  cntRmwAt r j h2 := by
    by_cases h0 : 2 ≤ ps r j
    · obtain ⟨i, hi⟩ := m.cntRmwAt r j h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hCntRmwAt r j h2 h0]⟩
  cntRmwUniq r j i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨_, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.cntRmwUniq r j i₁ i₂ ho₁ ho₂
    · exact ((hCntRmwFresh r j he₂.symm).1 i₁ ho₁).elim
    · exact ((hCntRmwFresh r j he₁.symm).1 i₂ ho₂).elim
    · rfl
  prodStoreBeforeRmw r j i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hst⟩ := m.prodStoreBeforeRmw r j i ho; exact ⟨k, hk, getElem?_append_left_of_some hst⟩
    · obtain ⟨k, hk⟩ := (hCntRmwFresh r j he.symm).2.1
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  flagSetAt r j h47 := by
    by_cases h0 : ps r j = 4 ∨ ps r j = 7
    · obtain ⟨i, hi⟩ := m.flagSetAt r j h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hFlagSetAt r j h47 h0]⟩
  flagSetUniq r j₁ j₂ i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨_, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.flagSetUniq r j₁ j₂ i₁ i₂ ho₁ ho₂
    · exact ((hFlagSetFresh r j₂ he₂.symm).1 j₁ i₁ ho₁).elim
    · exact ((hFlagSetFresh r j₁ he₁.symm).1 j₂ i₂ ho₂).elim
    · have hj : j₁ = j₂ := (prodAgent_inj (Occurrence.issued.inj (he₁.trans he₂.symm)).1).2
      exact ⟨hj, rfl⟩
  flagSetAfterRmw r jL i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hrmw, hoth⟩ := m.flagSetAfterRmw r jL i ho
      exact ⟨k, hk, getElem?_append_left_of_some hrmw, fun j' hne => by
        obtain ⟨k', hk', hm'⟩ := hoth j' hne; exact ⟨k', hk', getElem?_append_left_of_some hm'⟩⟩
    · obtain ⟨k, hk, hoth⟩ := (hFlagSetFresh r jL he.symm).2
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk, fun j' hne => by
        obtain ⟨k', hk', hm'⟩ := hoth j' hne; exact ⟨k', hk', getElem?_append_left_of_some hm'⟩⟩
  resetAfterRmw r jL i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hrmw, hoth⟩ := m.resetAfterRmw r jL i ho
      exact ⟨k, hk, getElem?_append_left_of_some hrmw, fun j' hne => by
        obtain ⟨k', hk', hm'⟩ := hoth j' hne; exact ⟨k', hk', getElem?_append_left_of_some hm'⟩⟩
    · obtain ⟨k, hk, hoth⟩ := (hResetFresh r jL he.symm).2
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk, fun j' hne => by
        obtain ⟨k', hk', hm'⟩ := hoth j' hne; exact ⟨k', hk', getElem?_append_left_of_some hm'⟩⟩
  noResetBeforeRmw r j₁ j₂ i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨hlt₂, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.noResetBeforeRmw r j₁ j₂ i₁ i₂ ho₁ ho₂
    · exact ((hCntRmwFresh r j₂ he₂.symm).2.2 j₁ i₁ ho₁).elim
    · exact hlt₂
    · exact (by cases (he₁.trans he₂.symm))
  resetUniq r j₁ j₂ i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨_, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.resetUniq r j₁ j₂ i₁ i₂ ho₁ ho₂
    · exact ((hResetFresh r j₂ he₂.symm).1 j₁ i₁ ho₁).elim
    · exact ((hResetFresh r j₁ he₁.symm).1 j₂ i₂ ho₂).elim
    · have hj : j₁ = j₂ := (prodAgent_inj (Occurrence.segment.inj (he₁.trans he₂.symm)).1).2
      exact ⟨hj, rfl⟩
  waitFlagAt r pid t h2 := by
    by_cases h0 : 2 ≤ rs r pid t
    · obtain ⟨i, hi⟩ := m.waitFlagAt r pid t h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hWaitFlagAt r pid t h2 h0]⟩
  waitFlagAfterFlagSet r pid t i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨j, k, hk, hfs⟩ := m.waitFlagAfterFlagSet r pid t i ho
      exact ⟨j, k, hk, getElem?_append_left_of_some hfs⟩
    · obtain ⟨j, k, hk⟩ := hWaitFlagFresh r pid t he.symm
      exact ⟨j, k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  r0AfterWaitFlag r pid t i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hwf⟩ := m.r0AfterWaitFlag r pid t i ho; exact ⟨k, hk, getElem?_append_left_of_some hwf⟩
    · obtain ⟨k, hk⟩ := (hR0Fresh r pid t he.symm).2
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  r1AfterWaitFlag r pid t i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hwf⟩ := m.r1AfterWaitFlag r pid t i ho; exact ⟨k, hk, getElem?_append_left_of_some hwf⟩
    · obtain ⟨k, hk⟩ := (hR1Fresh r pid t he.symm).2.1
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  r0At r pid t h3 := by
    by_cases h0 : 3 ≤ rs r pid t
    · obtain ⟨i, hi⟩ := m.r0At r pid t h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hR0At r pid t h3 h0]⟩
  r0Uniq r pid t i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨_, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.r0Uniq r pid t i₁ i₂ ho₁ ho₂
    · exact ((hR0Fresh r pid t he₂.symm).1 i₁ ho₁).elim
    · exact ((hR0Fresh r pid t he₁.symm).1 i₂ ho₂).elim
    · rfl
  barArrAfterR0 r pid t i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hr0⟩ := m.barArrAfterR0 r pid t i ho; exact ⟨k, hk, getElem?_append_left_of_some hr0⟩
    · obtain ⟨k, hk⟩ := hBarArrFresh r pid t he.symm
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  barWait1At r pid t h6 := by
    by_cases h0 : 6 ≤ rs r pid t
    · obtain ⟨i, hi⟩ := m.barWait1At r pid t h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hBarWait1At r pid t h6 h0]⟩
  rsRmw0At r pid h8 := by
    by_cases h0 : 8 ≤ rs r pid (thr0 hT)
    · obtain ⟨i, hi⟩ := m.rsRmw0At r pid h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hRsRmw0At r pid h8 h0]⟩
  rsRmw0Uniq r pid i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨_, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.rsRmw0Uniq r pid i₁ i₂ ho₁ ho₂
    · exact ((hRsRmw0Fresh r pid he₂.symm).1 i₁ ho₁).elim
    · exact ((hRsRmw0Fresh r pid he₁.symm).1 i₂ ho₂).elim
    · rfl
  rsRmw0AfterBar1 r pid i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hb⟩ := m.rsRmw0AfterBar1 r pid i ho; exact ⟨k, hk, getElem?_append_left_of_some hb⟩
    · obtain ⟨k, hk⟩ := (hRsRmw0Fresh r pid he.symm).2
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  sig0At r pidL hall hL := by
    by_cases h0 : (∀ pid ≠ pidL, 12 ≤ rs r pid (thr0 hT)) ∧ 12 ≤ rs r pidL (thr0 hT)
    · obtain ⟨p', i, hi⟩ := m.sig0At r pidL h0.1 h0.2; exact ⟨p', i, getElem?_append_left_of_some hi⟩
    · obtain ⟨p', ⟨i, hi⟩ | ho⟩ := hSig0At r pidL hall hL h0
      · exact ⟨p', i, getElem?_append_left_of_some hi⟩
      · exact ⟨p', h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, ho]⟩
  sig0Uniq r p₁ p₂ i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨_, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.sig0Uniq r p₁ p₂ i₁ i₂ ho₁ ho₂
    · exact ((hSig0Fresh r p₂ he₂.symm).1 p₁ i₁ ho₁).elim
    · exact ((hSig0Fresh r p₁ he₁.symm).1 p₂ i₂ ho₂).elim
    · have hp : p₁ = p₂ := (ringThr_inj (Occurrence.issued.inj (he₁.trans he₂.symm)).1).2.1
      exact ⟨hp, rfl⟩
  sig0AfterRsRmw0 r pidL i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hrmw, hoth⟩ := m.sig0AfterRsRmw0 r pidL i ho
      exact ⟨k, hk, getElem?_append_left_of_some hrmw, fun p' hne => by
        obtain ⟨k', hk', hm'⟩ := hoth p' hne; exact ⟨k', hk', getElem?_append_left_of_some hm'⟩⟩
    · obtain ⟨k, hk, hoth⟩ := (hSig0Fresh r pidL he.symm).2
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk, fun p' hne => by
        obtain ⟨k', hk', hm'⟩ := hoth p' hne; exact ⟨k', hk', getElem?_append_left_of_some hm'⟩⟩
  waitSigAt r pid h18 := by
    by_cases h0 : 18 ≤ rs r pid (thr0 hT)
    · obtain ⟨i, hi⟩ := m.waitSigAt r pid h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hWaitSigAt r pid h18 h0]⟩
  waitSigAfterSig0 r pid i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨pL, k, hk, hs0⟩ := m.waitSigAfterSig0 r pid i ho
      exact ⟨pL, k, hk, getElem?_append_left_of_some hs0⟩
    · obtain ⟨pL, k, hk⟩ := hWaitSigFresh r pid he.symm
      exact ⟨pL, k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  barArr3AfterWaitSig r pid i hi h3 := by
    rcases getElem?_append_one_cases hi with ⟨hlt, ho⟩ | ⟨rfl, he⟩
    · rw [barArrivalsIn_append_prefix (by omega)] at h3
      obtain ⟨k, hk, hws⟩ := m.barArr3AfterWaitSig r pid i ho h3
      exact ⟨k, hk, getElem?_append_left_of_some hws⟩
    · obtain ⟨k, hk⟩ := hBarArr3Fresh r pid he.symm h3
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  barWait3At r pid t h22 := by
    by_cases h0 : 22 ≤ rs r pid t
    · obtain ⟨i, hi⟩ := m.barWait3At r pid t h0; exact ⟨i, getElem?_append_left_of_some hi⟩
    · exact ⟨h.length, by rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero, hBarWait3At r pid t h22 h0]⟩
  r1AfterBarWait3 r pid t i hi := by
    rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨rfl, he⟩
    · obtain ⟨k, hk, hb⟩ := m.r1AfterBarWait3 r pid t i ho; exact ⟨k, hk, getElem?_append_left_of_some hb⟩
    · obtain ⟨k, hk⟩ := (hR1Fresh r pid t he.symm).2.2
      exact ⟨k, idx_lt_length_of_some hk, getElem?_append_left_of_some hk⟩
  r1Uniq r pid t i₁ i₂ h₁ h₂ := by
    rcases getElem?_append_one_cases h₁ with ⟨_, ho₁⟩ | ⟨rfl, he₁⟩ <;>
      rcases getElem?_append_one_cases h₂ with ⟨_, ho₂⟩ | ⟨rfl, he₂⟩
    · exact m.r1Uniq r pid t i₁ i₂ ho₁ ho₂
    · exact ((hR1Fresh r pid t he₂.symm).1 i₁ ho₁).elim
    · exact ((hR1Fresh r pid t he₁.symm).1 i₂ ho₂).elim
    · rfl

/-! ## 4. Occurrence Disjointness & Freshness Helpers -/

private theorem prodStoreOcc_ne_empty {T : Nat} (hT : 2 ≤ T) (r j : Fin 2) (a : Agent) :
    prodStoreOcc T r j ≠ .segment a ∅ ∅ := by
  intro he; simp only [prodStoreOcc, Occurrence.segment.injEq] at he
  have : gemmAddr T r j 0 0 (thr0 hT) ∈ (∅ : Set Addr) := by
    rw [← he.2.2]; simp [decodeProdGemm_eq_some_iff.mpr rfl]
  exact this.elim

private theorem prodResetOcc_ne_empty (r j : Fin 2) (a : Agent) :
    prodResetOcc r j ≠ .segment a ∅ ∅ := by
  intro he; simp only [prodResetOcc, Occurrence.segment.injEq] at he
  have : cntAddr r ∈ (∅ : Set Addr) := by rw [← he.2.2]; simp
  exact this.elim

private theorem prodStoreOcc_ne_reset {T : Nat} (r₁ j₁ r₂ j₂ : Fin 2) :
    prodStoreOcc T r₁ j₁ ≠ prodResetOcc r₂ j₂ := by
  intro he; simp only [prodStoreOcc, prodResetOcc, Occurrence.segment.injEq] at he
  have : cntAddr r₂ ∈ {a | (decodeProdGemm T r₁ j₁ a).isSome} := by rw [he.2.2]; simp
  simp [decodeProdGemm, cntAddr] at this

private theorem ringR0Occ_ne_empty {T : Nat} (r pid : Fin 2) (t : Fin T) (a : Agent) :
    ringR0Occ T r pid t ≠ .segment a ∅ ∅ := by
  intro he; simp only [ringR0Occ, Occurrence.segment.injEq] at he
  have : symmBufAddr T (peer r) (peer r) pid t ∈ (∅ : Set Addr) := by rw [← he.2.2]; simp
  exact this.elim

private theorem ringR1Occ_ne_empty {T : Nat} (r pid : Fin 2) (t : Fin T) (a : Agent) :
    ringR1Occ T r pid t ≠ .segment a ∅ ∅ := by
  intro he; simp only [ringR1Occ, Occurrence.segment.injEq] at he
  have : outAddr T r pid t ∈ (∅ : Set Addr) := by rw [← he.2.2]; simp
  exact this.elim

private theorem ringR0Occ_ne_ringR1Occ {T : Nat} (r₁ p₁ : Fin 2) (t₁ : Fin T) (r₂ p₂ : Fin 2) (t₂ : Fin T) :
    ringR0Occ T r₁ p₁ t₁ ≠ ringR1Occ T r₂ p₂ t₂ := by
  intro he; simp only [ringR0Occ, ringR1Occ, Occurrence.segment.injEq] at he
  have : outAddr T r₂ p₂ t₂ ∈ {a | (a == symmBufAddr T (peer r₁) (peer r₁) p₁ t₁) = true} := by
    rw [he.2.2]; simp
  simp [outAddr, symmBufAddr] at this

private theorem hist_no_prodStore_of_lt {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat} {h : History}
    (m : PTMilestones T hT persist ps rs h) {r j : Fin 2} (hlt : ps r j = 0) :
    ∀ i : Nat, h[i]? ≠ some (prodStoreOcc T r j) := by
  intro i hi
  rcases m.histClassify i _ hi with ⟨r', j', he, hge⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨r', j', he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ |
    ⟨_, _, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, _, he⟩
  · obtain ⟨rfl, rfl⟩ := prodAgent_inj (Occurrence.segment.inj he).1; omega
  all_goals try cases he
  · exact prodStoreOcc_ne_reset r j r' j' he
  · exact prodStoreOcc_ne_empty hT r j _ he
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1

private theorem hist_no_cntRmw_of_lt {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat} {h : History}
    (m : PTMilestones T hT persist ps rs h) {r j : Fin 2} (hlt : ps r j < 2) :
    ∀ i : Nat, h[i]? ≠ some (Occurrence.issued (prodAgent r j) (cntRmwEm r j)) := by
  intro i hi
  rcases m.histClassify i _ hi with ⟨_, _, he, _⟩ | ⟨r', j', he, hge⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ |
    ⟨_, _, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, _, he⟩
  all_goals try cases he
  · obtain ⟨rfl, rfl⟩ := prodAgent_inj (Occurrence.issued.inj he).1; omega
  · simp [cntRmwEm, flagSetEm] at he
  all_goals exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1

private theorem hist_no_flagSet_of_ne47 {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat} {h : History}
    (m : PTMilestones T hT persist ps rs h) {r : Fin 2}
    (hno : ∀ j', ps r j' ≠ 4 ∧ ps r j' ≠ 7) :
    ∀ (j' : Fin 2) (i : Nat), h[i]? ≠ some (Occurrence.issued (prodAgent r j') (flagSetEm persist r j')) := by
  intro j' i hi
  rcases m.histClassify i _ hi with ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨r', j'', he, h47⟩ |
    ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ |
    ⟨_, _, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, _, he⟩
  all_goals try cases he
  · simp [flagSetEm, cntRmwEm] at he
  · obtain ⟨rfl, rfl⟩ := prodAgent_inj (Occurrence.issued.inj he).1
    rcases h47 with h4 | h7
    · exact (hno j').1 h4
    · exact (hno j').2 h7
  all_goals exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1

private theorem hist_no_reset_of_ne7 {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat} {h : History}
    (m : PTMilestones T hT persist ps rs h) {r : Fin 2} (hno : ∀ j', ps r j' ≠ 7) :
    ∀ (j' : Fin 2) (i : Nat), h[i]? ≠ some (prodResetOcc r j') := by
  intro j' i hi
  rcases m.histClassify i _ hi with ⟨r', j'', he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨r', j'', he, h7⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ |
    ⟨_, _, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, _, he⟩
  · exact prodStoreOcc_ne_reset r' j'' r j' he.symm
  all_goals try cases he
  · obtain ⟨rfl, rfl⟩ := prodAgent_inj (Occurrence.segment.inj he).1; exact hno j' h7
  · exact prodResetOcc_ne_empty r j' _ he
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1

private theorem hist_no_r0_of_lt {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat} {h : History}
    (m : PTMilestones T hT persist ps rs h) {r pid : Fin 2} {t : Fin T} (hlt : rs r pid t < 3) :
    ∀ i : Nat, h[i]? ≠ some (ringR0Occ T r pid t) := by
  intro i hi
  rcases m.histClassify i _ hi with ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨r', p', t', he, hge⟩ | ⟨_, _, _, he, _⟩ |
    ⟨_, _, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨r', p', t', he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, _, he⟩
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm
  all_goals try cases he
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm
  · obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj (Occurrence.segment.inj he).1; omega
  · exact ringR0Occ_ne_ringR1Occ r pid t r' p' t' he
  · exact ringR0Occ_ne_empty r pid t _ he

private theorem hist_no_r1_of_lt {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat} {h : History}
    (m : PTMilestones T hT persist ps rs h) {r pid : Fin 2} {t : Fin T} (hlt : rs r pid t < 23) :
    ∀ i : Nat, h[i]? ≠ some (ringR1Occ T r pid t) := by
  intro i hi
  rcases m.histClassify i _ hi with ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨r', p', t', he, _⟩ | ⟨_, _, _, he, _⟩ |
    ⟨_, _, _, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨r', p', t', he, hge⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, _, he⟩
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm
  all_goals try cases he
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm
  · exact ringR0Occ_ne_ringR1Occ r' p' t' r pid t he.symm
  · obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj (Occurrence.segment.inj he).1; omega
  · exact ringR1Occ_ne_empty r pid t _ he

private theorem hist_no_rsRmw0_of_lt {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat} {h : History}
    (m : PTMilestones T hT persist ps rs h) {r pid : Fin 2} (hlt : rs r pid (thr0 hT) < 8) :
    ∀ i : Nat, h[i]? ≠ some (Occurrence.issued (ringThr r pid (thr0 hT)) (rsCntRmwEm r pid (thr0 hT) (peer r))) := by
  intro i hi
  rcases m.histClassify i _ hi with ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, he, _⟩ | ⟨_, _, he⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ | ⟨_, _, _, he, _⟩ |
    ⟨_, _, _, _, he, _⟩ | ⟨r', p', he, hge⟩ | ⟨_, _, he⟩ | ⟨_, _, he, _⟩ | ⟨_, _, he, _⟩ |
    ⟨_, _, _, he, _⟩ | ⟨r', p', he, _⟩ | ⟨_, _, he, _⟩ | ⟨_, _, _, he⟩
  all_goals try cases he
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm
  · exact prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm
  · simp [rsCntRmwEm, waitFlagEm] at he
  · simp [rsCntRmwEm, barArrEm] at he
  · simp [rsCntRmwEm, barWaitEm] at he
  · obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1; omega
  · simp [rsCntRmwEm, fenceEm] at he
  · simp [rsCntRmwEm, sigSetEm] at he
  · simp [rsCntRmwEm, waitSigEm] at he
  · obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1
    simp [rsCntRmwEm, rsCntAddr] at he
    exact (peer_ne r (Fin.ext he)).elim
  · simp [rsCntRmwEm, sigSetEm] at he

/-! ## 5. Initial Configuration Satisfies `PTInv` -/

theorem ptInv_init {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀) :
    PTInv T hT persist vals s₀ ((ringPTLaunch T persist reach w vals).initial s₀) := by
  refine ⟨fun _ _ => 0, fun _ _ _ => 0, {
    noPending := rfl
    otherNone := fun a ha => by simp [Launch.initial, ringPTLaunch, ha]
    psBound := fun _ _ => by omega
    rsBound := fun _ _ _ => by omega
    nonZeroSkip := fun _ _ _ _ => by omega
    prodPC := fun r j => by
      show ((match ptWho? T (PTWho.prod (T := T) r j).agent with
        | some (.prod _ _) => some (PTPC.prod .prodStore)
        | some (.ring _ _ _) => some (PTPC.ring .rWaitFlag) | none => none).map Cursor.ready) = _
      rw [ptWho?_agent]; rfl
    ringPC := fun r pid t => by
      show ((match ptWho? T (PTWho.ring r pid t).agent with
        | some (.prod _ _) => some (PTPC.prod .prodStore)
        | some (.ring _ _ _) => some (PTPC.ring .rWaitFlag) | none => none).map Cursor.ready) = _
      rw [ptWho?_agent]; rfl
    barCount := fun _ _ => by simp [Launch.initial, Machine.trace, Counter.value, barArrOfStep]
    barArrTrace := fun _ _ _ => by simp [Launch.initial, barArrivalsIn, barArrOfStep]
    barSync1 := fun _ _ _ _ h => by omega
    barSync2 := fun _ _ _ _ h => by omega
    barSync3 := fun _ _ _ _ h => by omega
    barSync4 := fun _ _ _ _ h => by omega
    barSync5 := fun _ _ _ _ h => by omega
    prodState := fun r => .inl ⟨by simp, by simp [Launch.initial, hclr.1 r], hclr.2.1 r, fun _ => .inl (by omega)⟩
    r0State := fun r => .inl ⟨by simp, by simp [Launch.initial, hclr.2.2.1 r (peer r)],
      hclr.2.2.2 (peer r) (peer r), fun _ => .inl (by omega)⟩
    r1State := fun r => .inl ⟨by simp, by simp [Launch.initial, hclr.2.2.1 r r],
      hclr.2.2.2 (peer r) r, fun _ => .inl (by omega)⟩
    sig0ImpliesMem := fun _ _ _ h => by simp [Launch.initial] at h
    prodLastRmwOrder := fun _ _ h => by rcases h with h | h | h | h <;> omega
    r0LastRmwOrder := fun _ _ h => by omega
    flagImpliesProd := fun _ _ _ h => by omega
    sigImpliesR0 := fun _ _ h => by omega
    gemmVal := fun _ _ _ _ _ h => by omega
    symmVal := fun _ _ _ h => by omega
    outVal := fun _ _ _ h => by omega
    frame := fun _ _ => rfl
    ms := {
      histClassify := fun _ _ h => by simp [Launch.initial] at h
      prodStoreAt := fun _ _ h => by omega
      prodStoreUniq := fun _ _ _ _ h => by simp [Launch.initial] at h
      cntRmwAt := fun _ _ h => by omega
      cntRmwUniq := fun _ _ _ _ h => by simp [Launch.initial] at h
      prodStoreBeforeRmw := fun _ _ _ h => by simp [Launch.initial] at h
      flagSetAt := fun _ _ h => by rcases h with h | h <;> omega
      flagSetUniq := fun _ _ _ _ _ h => by simp [Launch.initial] at h
      flagSetAfterRmw := fun _ _ _ h => by simp [Launch.initial] at h
      resetAfterRmw := fun _ _ _ h => by simp [Launch.initial] at h
      noResetBeforeRmw := fun _ _ _ _ _ h => by simp [Launch.initial] at h
      resetUniq := fun _ _ _ _ _ h => by simp [Launch.initial] at h
      waitFlagAt := fun _ _ _ h => by omega
      waitFlagAfterFlagSet := fun _ _ _ _ h => by simp [Launch.initial] at h
      r0AfterWaitFlag := fun _ _ _ _ h => by simp [Launch.initial] at h
      r1AfterWaitFlag := fun _ _ _ _ h => by simp [Launch.initial] at h
      r0At := fun _ _ _ h => by omega
      r0Uniq := fun _ _ _ _ _ h => by simp [Launch.initial] at h
      barArrAfterR0 := fun _ _ _ _ h => by simp [Launch.initial] at h
      barWait1At := fun _ _ _ h => by omega
      rsRmw0At := fun _ _ h => by omega
      rsRmw0Uniq := fun _ _ _ _ h => by simp [Launch.initial] at h
      rsRmw0AfterBar1 := fun _ _ _ h => by simp [Launch.initial] at h
      sig0At := fun _ _ _ h => by omega
      sig0Uniq := fun _ _ _ _ _ h => by simp [Launch.initial] at h
      sig0AfterRsRmw0 := fun _ _ _ h => by simp [Launch.initial] at h
      waitSigAt := fun _ _ h => by omega
      waitSigAfterSig0 := fun _ _ _ h => by simp [Launch.initial] at h
      barArr3AfterWaitSig := fun _ _ _ h => by simp [Launch.initial] at h
      barWait3At := fun _ _ _ h => by omega
      r1AfterBarWait3 := fun _ _ _ _ h => by simp [Launch.initial] at h
      r1Uniq := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    }
  }⟩

/-! ## 6. Four Factored Step Lemmas (`prod_seg`, `prod_fire`, `ring_seg`, `ring_fire`) -/

private theorem not_isRingPT_ne_gemm {T : Nat} {p : Addr} (hp : ¬ IsRingPTCell T p)
    (r j : Fin 2) : (decodeProdGemm T r j p).isSome = false := by
  cases hd : decodeProdGemm T r j p with
  | none => rfl
  | some u =>
    rcases u with ⟨slot, pid, t⟩
    exact (hp (.inl ⟨r, j, slot, pid, t, decodeProdGemm_eq_some_iff.mp hd⟩)).elim

private theorem prod_seg_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ j₀ : Fin 2} {pc : PTPC} {mem' : DistState}
    (atPC : s.pc (prodAgent r₀ j₀) = some (.ready pc))
    (hrun : (((ringPTLaunch T persist reach w vals).program (prodAgent r₀ j₀)).segment pc).run s.mem = some mem') :
    PTInv T hT persist vals s₀
      { mem := mem'
        pc := Function.update s.pc (prodAgent r₀ j₀)
          (((ringPTLaunch T persist reach w vals).program (prodAgent r₀ j₀)).next pc s.mem).cursor
        history := s.history ++ [.segment (prodAgent r₀ j₀)
          ((((ringPTLaunch T persist reach w vals).program (prodAgent r₀ j₀)).segment pc).reads s.mem)
          ((((ringPTLaunch T persist reach w vals).program (prodAgent r₀ j₀)).segment pc).writes s.mem)]
        pending := s.pending } := by
  rw [ringPTLaunch_prog_prod] at hrun ⊢
  have hpc := inv.prodPC r₀ j₀; rw [atPC] at hpc
  have hcases : (ps r₀ j₀ = 0 ∧ pc = .prod .prodStore) ∨
      (ps r₀ j₀ = 2 ∧ pc = .prod .prodSetFlag) ∨
      (ps r₀ j₀ = 4 ∧ pc = .prod .prodResetCnt) ∨
      (ps r₀ j₀ = 5 ∧ pc = .prod .prodDone) := by
    rcases hval : ps r₀ j₀ with _ | _ | _ | _ | _ | _ | _ | _ <;>
      rw [hval] at hpc <;> simp [prodCursorAt] at hpc
    · exact .inl ⟨rfl, hpc⟩
    · exact .inr (.inl ⟨rfl, hpc⟩)
    · exact .inr (.inr (.inl ⟨rfl, hpc⟩))
    · exact .inr (.inr (.inr ⟨rfl, hpc⟩))
  rcases hcases with ⟨hp0, rfl⟩ | ⟨hp2, rfl⟩ | ⟨hp4, rfl⟩ | ⟨hp5, rfl⟩
  · -- Stage 0: prodStore → 1
    simp only [prodProg, prodStoreSeg, mkThreadGlobalSeg, Option.some.injEq] at hrun; subst hrun
    let ps' := updPS ps r₀ j₀ 1
    have hps_ge : ∀ r j, ps r j ≤ ps' r j := fun r j => by dsimp [ps', updPS]; split_ifs with h; obtain ⟨rfl, rfl⟩ := h; omega; exact le_refl _
    have hps47 : ∀ r j, (ps r j = 4 ∨ ps r j = 7) → (ps' r j = 4 ∨ ps' r j = 7) := fun r j h => by
      dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
    have hps7 : ∀ r j, ps r j = 7 → ps' r j = 7 := fun r j h => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
    have hge2_eq : ∀ r j, (2 ≤ ps' r j) ↔ (2 ≤ ps r j) := fun r j => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; rfl
    refine ⟨ps', rs, {
      noPending := inv.noPending
      otherNone := fun a ha => by
        have hne : a ≠ prodAgent r₀ j₀ := fun e => by subst e; rw [show prodAgent r₀ j₀ = (PTWho.prod (T := T) r₀ j₀).agent from rfl, ptWho?_agent] at ha; cases ha
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
      psBound := fun r j => by dsimp [ps', updPS]; split_ifs; omega; exact inv.psBound r j
      rsBound := inv.rsBound, nonZeroSkip := inv.nonZeroSkip
      prodPC := fun r j => by
        dsimp [ps', updPS]
        by_cases h : r = r₀ ∧ j = j₀
        · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, prodProg, Next.cursor, prodCursorAt]
        · dsimp only; rw [Function.update_of_ne (fun e => h (prodAgent_inj e)), if_neg h]; exact inv.prodPC r j
      ringPC := fun r pid t => by dsimp only; rw [Function.update_of_ne (Ne.symm (prodAgent_ne_ringThr r₀ j₀ r pid t))]; exact inv.ringPC r pid t
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
        rw [counterValue_append_seg]; exact inv.barCount r pid
      barArrTrace := fun r pid t => by
        change barArrivalsIn (s.history ++ [.segment _ _ _]) _ _ _ _ = _
        rw [barArrivalsIn_append_seg]; exact inv.barArrTrace r pid t
      barSync1 := inv.barSync1, barSync2 := inv.barSync2, barSync3 := inv.barSync3
      barSync4 := inv.barSync4, barSync5 := inv.barSync5
      prodState := fun r => by
        have hfilt : (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps' r j) = (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps r j) := by ext j; simp [hge2_eq]
        dsimp only; rw [hfilt]
        have hcnt_f : (decodeProdGemm T r₀ j₀ (cntAddr r)).isSome = false := by simp [decodeProdGemm, cntAddr]
        have hflg_f : (decodeProdGemm T r₀ j₀ (flagAddr r)).isSome = false := by simp [decodeProdGemm, flagAddr]
        rcases inv.prodState r with ⟨hlt, hcnt, hflg, hall⟩ | ⟨heq, jL, hjL, hoth, hcnt, hflg⟩
        · exact .inl ⟨hlt, by rw [hcnt_f]; exact hcnt, by rw [hflg_f]; exact hflg,
            fun j => by dsimp [ps', updPS]; split_ifs; exact .inl (by omega); exact hall j⟩
        · have hneL : ¬ (r = r₀ ∧ jL = j₀) := by rintro ⟨rfl, rfl⟩; rcases hjL with h | h | h | h <;> omega
          have hjL' : ps' r jL = ps r jL := by dsimp [ps', updPS]; rw [if_neg hneL]
          refine .inr ⟨heq, jL, by rw [hjL']; exact hjL, fun j hne => ?_, by simp only [hcnt_f, Bool.false_eq_true, ↓reduceIte, hjL']; exact hcnt,
            by simp only [hflg_f, Bool.false_eq_true, ↓reduceIte, hjL']; exact hflg⟩
          have hne' : ¬ (r = r₀ ∧ j = j₀) := by rintro ⟨rfl, rfl⟩; rcases hoth j hne with h | h <;> omega
          dsimp [ps', updPS]; rw [if_neg hne']; exact hoth j hne
      r0State := fun r => by
        have h1 : (decodeProdGemm T r₀ j₀ (rsCntAddr r (peer r))).isSome = false := by simp [decodeProdGemm, rsCntAddr]
        have h2 : (decodeProdGemm T r₀ j₀ (symmSigAddr (peer r) (peer r))).isSome = false := by simp [decodeProdGemm, symmSigAddr]
        dsimp only; rw [h1, h2]; simpa using inv.r0State r
      r1State := fun r => by
        have h1 : (decodeProdGemm T r₀ j₀ (rsCntAddr r r)).isSome = false := by simp [decodeProdGemm, rsCntAddr]
        have h2 : (decodeProdGemm T r₀ j₀ (symmSigAddr (peer r) r)).isSome = false := by simp [decodeProdGemm, symmSigAddr]
        dsimp only; rw [h1, h2]; simpa using inv.r1State r
      sig0ImpliesMem := fun r pid i hi => by
        rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
        · have h2 : (decodeProdGemm T r₀ j₀ (symmSigAddr (peer r) (peer r))).isSome = false := by simp [decodeProdGemm, symmSigAddr]
          dsimp only; rw [h2]; exact inv.sig0ImpliesMem r pid i ho
        · cases he
      prodLastRmwOrder := fun r jL hL => by
        have hneL : ¬ (r = r₀ ∧ jL = j₀) := by rintro ⟨rfl, rfl⟩; dsimp [ps', updPS] at hL; simp at hL
        dsimp [ps', updPS] at hL; rw [if_neg hneL] at hL
        obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
        exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by
          obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      r0LastRmwOrder := fun r pidL hL => by
        obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL
        exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by
          obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      flagImpliesProd := fun r pid t h j => (hge2_eq r j).mpr (inv.flagImpliesProd r pid t h j)
      sigImpliesR0 := inv.sigImpliesR0
      gemmVal := fun r j slot pid t h1 => by
        dsimp only
        by_cases hm : r = r₀ ∧ j = j₀
        · obtain ⟨rfl, rfl⟩ := hm; simp [decodeProdGemm_eq_some_iff.mpr rfl]
        · have hd : decodeProdGemm T r₀ j₀ (gemmAddr T r j slot pid t) = none := by
            cases h' : decodeProdGemm T r₀ j₀ (gemmAddr T r j slot pid t) with
            | none => rfl
            | some u => rcases u with ⟨s', p', t'⟩; have he := gemmAddr_inj (decodeProdGemm_eq_some_iff.mp h'); exact (hm ⟨he.1, he.2.1⟩).elim
          simp only [hd, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
          dsimp [ps', updPS] at h1; rw [if_neg hm] at h1; exact inv.gemmVal r j slot pid t h1
      symmVal := fun r pid t h => by
        have hd : (decodeProdGemm T r₀ j₀ (symmBufAddr T (peer r) (peer r) pid t)).isSome = false := by simp [decodeProdGemm, symmBufAddr]
        dsimp only; rw [hd]; exact inv.symmVal r pid t h
      outVal := fun r pid t h => by
        have hd : (decodeProdGemm T r₀ j₀ (outAddr T r pid t)).isSome = false := by simp [decodeProdGemm, outAddr]
        dsimp only; rw [hd]; exact inv.outVal r pid t h
      frame := fun p hp => by dsimp only; rw [not_isRingPT_ne_gemm hp r₀ j₀]; exact inv.frame p hp
      ms := ptMilestones_append inv.ms hps_ge hps47 hps7 (fun _ _ _ => le_refl _)
        (.inl ⟨r₀, j₀, rfl, by dsimp [ps', updPS]; simp⟩)
        (fun r j h1 h0 => by dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; rfl; exact (h0 h1).elim)
        (fun r j h2 h0 => (h0 ((hge2_eq r j).mp h2)).elim)
        (fun r j h47 h0 => by dsimp [ps', updPS] at h47; split_ifs at h47 with hm; simp at h47; exact (h0 h47).elim)
        (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
        (fun _ _ h h0 => (h0 h).elim) (fun _ _ h1 h2 h0 => (h0 ⟨h1, h2⟩).elim)
        (fun _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
        (fun r j he => by
          obtain ⟨rfl, rfl⟩ := prodAgent_inj (Occurrence.segment.inj he).1
          exact hist_no_prodStore_of_lt inv.ms hp0)
        (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun r j he => (prodStoreOcc_ne_reset r₀ j₀ r j he).elim)
        (fun _ _ _ he => by cases he)
        (fun r pid t he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1).elim)
        (fun _ _ _ he => by cases he) (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun r pid t he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1).elim)
    }⟩
  · -- Stage 2: prodSetFlag (idle seg) → 3
    simp only [prodProg, thrIdleSeg, mkThreadGlobalSeg, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hrun
    have hmem : mem' = s.mem := hrun.symm
    subst hmem
    let ps' := updPS ps r₀ j₀ 3
    have hps_ge : ∀ r j, ps r j ≤ ps' r j := fun r j => by dsimp [ps', updPS]; split_ifs with h; obtain ⟨rfl, rfl⟩ := h; omega; exact le_refl _
    have hps47 : ∀ r j, (ps r j = 4 ∨ ps r j = 7) → (ps' r j = 4 ∨ ps' r j = 7) := fun r j h => by
      dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
    have hps7 : ∀ r j, ps r j = 7 → ps' r j = 7 := fun r j h => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
    have hge2_eq : ∀ r j, (2 ≤ ps' r j) ↔ (2 ≤ ps r j) := fun r j => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; rfl
    have hemp : (Occurrence.segment (prodAgent r₀ j₀)
        ((prodProg T persist vals r₀ j₀).segment (.prod .prodSetFlag) |>.reads s.mem)
        ((prodProg T persist vals r₀ j₀).segment (.prod .prodSetFlag) |>.writes s.mem)) = .segment (prodAgent r₀ j₀) ∅ ∅ := by
      simp [prodProg, thrIdleSeg, mkThreadGlobalSeg]
    refine ⟨ps', rs, {
      noPending := inv.noPending
      otherNone := fun a ha => by
        have hne : a ≠ prodAgent r₀ j₀ := fun e => by subst e; rw [show prodAgent r₀ j₀ = (PTWho.prod (T := T) r₀ j₀).agent from rfl, ptWho?_agent] at ha; cases ha
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
      psBound := fun r j => by dsimp [ps', updPS]; split_ifs; omega; exact inv.psBound r j
      rsBound := inv.rsBound, nonZeroSkip := inv.nonZeroSkip
      prodPC := fun r j => by
        dsimp [ps', updPS]
        by_cases h : r = r₀ ∧ j = j₀
        · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, prodProg, Next.cursor, prodCursorAt]
        · dsimp only; rw [Function.update_of_ne (fun e => h (prodAgent_inj e)), if_neg h]; exact inv.prodPC r j
      ringPC := fun r pid t => by dsimp only; rw [Function.update_of_ne (Ne.symm (prodAgent_ne_ringThr r₀ j₀ r pid t))]; exact inv.ringPC r pid t
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
        rw [counterValue_append_seg]; exact inv.barCount r pid
      barArrTrace := fun r pid t => by
        change barArrivalsIn (s.history ++ [.segment _ _ _]) _ _ _ _ = _
        rw [barArrivalsIn_append_seg]; exact inv.barArrTrace r pid t
      barSync1 := inv.barSync1, barSync2 := inv.barSync2, barSync3 := inv.barSync3
      barSync4 := inv.barSync4, barSync5 := inv.barSync5
      prodState := fun r => by
        have hfilt : (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps' r j) = (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps r j) := by ext j; simp [hge2_eq]
        dsimp only; rw [hfilt]
        rcases inv.prodState r with ⟨hlt, hcnt, hflg, hall⟩ | ⟨heq, jL, hjL, hoth, hcnt, hflg⟩
        · by_cases hr : r = r₀
          · subst hr; rcases hall j₀ with h | h | h <;> omega
          · exact .inl ⟨hlt, hcnt, hflg, fun j => by dsimp [ps', updPS]; rw [if_neg (fun hm => hr hm.1)]; exact hall j⟩
        · by_cases hL : r = r₀ ∧ jL = j₀
          · obtain ⟨rfl, rfl⟩ := hL
            refine .inr ⟨heq, jL, by dsimp [ps', updPS]; simp,
              fun j hne => by dsimp [ps', updPS]; rw [if_neg (fun hm => hne hm.2)]; exact hoth j hne,
              by dsimp [ps', updPS]; simp [hp2] at hcnt ⊢; exact hcnt,
              by dsimp [ps', updPS]; simp [hp2] at hflg ⊢; exact hflg⟩
          · have hne_oth : ∀ j ≠ jL, ¬ (r = r₀ ∧ j = j₀) := by rintro j hne ⟨rfl, rfl⟩; rcases hoth j hne with h | h <;> omega
            have hjL' : ps' r jL = ps r jL := by dsimp [ps', updPS]; rw [if_neg hL]
            exact .inr ⟨heq, jL, by rw [hjL']; exact hjL,
              fun j hne => by dsimp [ps', updPS]; rw [if_neg (hne_oth j hne)]; exact hoth j hne,
              by simp only [hjL']; exact hcnt,
              by simp only [hjL']; exact hflg⟩
      r0State := inv.r0State, r1State := inv.r1State
      sig0ImpliesMem := fun r pid i hi => by
        rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
        · exact inv.sig0ImpliesMem r pid i ho
        · cases he
      prodLastRmwOrder := fun r jL hL => by
        have hL0 : ps r jL = 2 ∨ ps r jL = 3 ∨ ps r jL = 4 ∨ ps r jL = 7 := by
          dsimp [ps', updPS] at hL; split_ifs at hL with hm; obtain ⟨rfl, rfl⟩ := hm; exact .inl hp2; exact hL
        obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL0
        exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by
          obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      r0LastRmwOrder := fun r pidL hL => by
        obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL
        exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by
          obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      flagImpliesProd := fun r pid t h j => (hge2_eq r j).mpr (inv.flagImpliesProd r pid t h j)
      sigImpliesR0 := inv.sigImpliesR0
      gemmVal := fun r j slot pid t h1 => inv.gemmVal r j slot pid t (by
        dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h1)
      symmVal := inv.symmVal, outVal := inv.outVal, frame := inv.frame
      ms := by
        rw [hemp]
        exact ptMilestones_append inv.ms hps_ge hps47 hps7 (fun _ _ _ => le_refl _)
          (or_r (.inr (.inr (.inr (.inl ⟨r₀, j₀, rfl⟩)))))
          (fun r j h1 h0 => by dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact (h0 h1).elim)
          (fun r j h2 h0 => (h0 ((hge2_eq r j).mp h2)).elim)
          (fun r j h47 h0 => by dsimp [ps', updPS] at h47; split_ifs at h47 with hm; simp at h47; exact (h0 h47).elim)
          (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
          (fun _ _ h h0 => (h0 h).elim) (fun _ _ h1 h2 h0 => (h0 ⟨h1, h2⟩).elim)
          (fun _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
          (fun r j he => (prodStoreOcc_ne_empty hT r j _ he.symm).elim)
          (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun r j he => (prodResetOcc_ne_empty r j _ he.symm).elim)
          (fun _ _ _ he => by cases he)
          (fun r pid t he => (ringR0Occ_ne_empty r pid t _ he.symm).elim)
          (fun _ _ _ he => by cases he) (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun r pid t he => (ringR1Occ_ne_empty r pid t _ he.symm).elim)
    }⟩
  · -- Stage 4: prodResetCnt → 7
    simp only [prodProg, prodResetSeg, mkThreadGlobalSeg, Option.some.injEq] at hrun; subst hrun
    let ps' := updPS ps r₀ j₀ 7
    have hps_ge : ∀ r j, ps r j ≤ ps' r j := fun r j => by dsimp [ps', updPS]; split_ifs with h; obtain ⟨rfl, rfl⟩ := h; omega; exact le_refl _
    have hps47 : ∀ r j, (ps r j = 4 ∨ ps r j = 7) → (ps' r j = 4 ∨ ps' r j = 7) := fun r j h => by
      dsimp [ps', updPS]; split_ifs with hm; exact .inr rfl; exact h
    have hps7 : ∀ r j, ps r j = 7 → ps' r j = 7 := fun r j h => by dsimp [ps', updPS]; split_ifs with hm; rfl; exact h
    have hge2_eq : ∀ r j, (2 ≤ ps' r j) ↔ (2 ≤ ps r j) := fun r j => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; rfl
    have hno7 : ∀ j', ps r₀ j' ≠ 7 := by
      rcases inv.prodState r₀ with ⟨_, _, _, hall⟩ | ⟨_, jL, _, hoth, _, _⟩
      · intro j'; rcases hall j' with h | h | h <;> omega
      · have hjL_eq : jL = j₀ := by by_contra hne; rcases hoth j₀ (Ne.symm hne) with h | h <;> omega
        subst hjL_eq; intro j'
        by_cases hj : j' = jL
        · subst hj; omega
        · rcases hoth j' hj with h | h <;> omega
    refine ⟨ps', rs, {
      noPending := inv.noPending
      otherNone := fun a ha => by
        have hne : a ≠ prodAgent r₀ j₀ := fun e => by subst e; rw [show prodAgent r₀ j₀ = (PTWho.prod (T := T) r₀ j₀).agent from rfl, ptWho?_agent] at ha; cases ha
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
      psBound := fun r j => by dsimp [ps', updPS]; split_ifs; omega; exact inv.psBound r j
      rsBound := inv.rsBound, nonZeroSkip := inv.nonZeroSkip
      prodPC := fun r j => by
        dsimp [ps', updPS]
        by_cases h : r = r₀ ∧ j = j₀
        · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, prodProg, Next.cursor, prodCursorAt]
        · dsimp only; rw [Function.update_of_ne (fun e => h (prodAgent_inj e)), if_neg h]; exact inv.prodPC r j
      ringPC := fun r pid t => by dsimp only; rw [Function.update_of_ne (Ne.symm (prodAgent_ne_ringThr r₀ j₀ r pid t))]; exact inv.ringPC r pid t
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
        rw [counterValue_append_seg]; exact inv.barCount r pid
      barArrTrace := fun r pid t => by
        change barArrivalsIn (s.history ++ [.segment _ _ _]) _ _ _ _ = _
        rw [barArrivalsIn_append_seg]; exact inv.barArrTrace r pid t
      barSync1 := inv.barSync1, barSync2 := inv.barSync2, barSync3 := inv.barSync3
      barSync4 := inv.barSync4, barSync5 := inv.barSync5
      prodState := fun r => by
        have hfilt : (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps' r j) = (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps r j) := by ext j; simp [hge2_eq]
        dsimp only; rw [hfilt]
        have hflg_ne : (flagAddr r == cntAddr r₀) = false := by simp [flagAddr, cntAddr]
        rcases inv.prodState r with ⟨hlt, hcnt, hflg, hall⟩ | ⟨heq, jL, hjL, hoth, hcnt, hflg⟩
        · by_cases hr : r = r₀
          · subst hr; rcases hall j₀ with h | h | h <;> omega
          · have hcnt_ne : (cntAddr r == cntAddr r₀) = false := by simp [cntAddr, Fin.val_ne_of_ne hr]
            exact .inl ⟨hlt, by rw [hcnt_ne]; exact hcnt, by rw [hflg_ne]; exact hflg,
              fun j => by dsimp [ps', updPS]; rw [if_neg (fun hm => hr hm.1)]; exact hall j⟩
        · by_cases hr : r = r₀
          · subst hr
            have hjL_eq : jL = j₀ := by by_contra hne; rcases hoth j₀ (Ne.symm hne) with h | h <;> omega
            subst hjL_eq
            exact .inr ⟨heq, jL, by dsimp [ps', updPS]; simp,
              fun j hne => by dsimp [ps', updPS]; rw [if_neg (fun hm => hne hm.2)]; exact hoth j hne,
              by dsimp [ps', updPS]; simp,
              by dsimp [ps', updPS]; simp only [hflg_ne, Bool.false_eq_true, ↓reduceIte, true_and]; simp [hp4] at hflg; exact hflg⟩
          · have hcnt_ne : (cntAddr r == cntAddr r₀) = false := by simp [cntAddr, Fin.val_ne_of_ne hr]
            have hne_r : ∀ j, ¬ (r = r₀ ∧ j = j₀) := fun _ hm => hr hm.1
            have hjL' : ps' r jL = ps r jL := by dsimp [ps', updPS]; rw [if_neg (hne_r jL)]
            exact .inr ⟨heq, jL, by rw [hjL']; exact hjL,
              fun j hne => by dsimp [ps', updPS]; rw [if_neg (hne_r j)]; exact hoth j hne,
              by simp only [hcnt_ne, Bool.false_eq_true, ↓reduceIte, hjL']; exact hcnt,
              by simp only [hflg_ne, Bool.false_eq_true, ↓reduceIte, hjL']; exact hflg⟩
      r0State := fun r => by
        have h1 : (rsCntAddr r (peer r) == cntAddr r₀) = false := by simp [rsCntAddr, cntAddr]
        have h2 : (symmSigAddr (peer r) (peer r) == cntAddr r₀) = false := by simp [symmSigAddr, cntAddr]
        dsimp only; rw [h1, h2]; simpa using inv.r0State r
      r1State := fun r => by
        have h1 : (rsCntAddr r r == cntAddr r₀) = false := by simp [rsCntAddr, cntAddr]
        have h2 : (symmSigAddr (peer r) r == cntAddr r₀) = false := by simp [symmSigAddr, cntAddr]
        dsimp only; rw [h1, h2]; simpa using inv.r1State r
      sig0ImpliesMem := fun r pid i hi => by
        rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
        · have h2 : (symmSigAddr (peer r) (peer r) == cntAddr r₀) = false := by simp [symmSigAddr, cntAddr]
          dsimp only; rw [h2]; exact inv.sig0ImpliesMem r pid i ho
        · cases he
      prodLastRmwOrder := fun r jL hL => by
        have hL0 : ps r jL = 2 ∨ ps r jL = 3 ∨ ps r jL = 4 ∨ ps r jL = 7 := by
          dsimp [ps', updPS] at hL; split_ifs at hL with hm; obtain ⟨rfl, rfl⟩ := hm; exact .inr (.inr (.inl hp4)); exact hL
        obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL0
        exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by
          obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      r0LastRmwOrder := fun r pidL hL => by
        obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL
        exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by
          obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      flagImpliesProd := fun r pid t h j => (hge2_eq r j).mpr (inv.flagImpliesProd r pid t h j)
      sigImpliesR0 := inv.sigImpliesR0
      gemmVal := fun r j slot pid t h1 => by
        have hne : (gemmAddr T r j slot pid t == cntAddr r₀) = false := by simp [gemmAddr, cntAddr]
        dsimp only; rw [hne]; exact inv.gemmVal r j slot pid t (by
          dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h1)
      symmVal := fun r pid t h => by
        have hne : (symmBufAddr T (peer r) (peer r) pid t == cntAddr r₀) = false := by simp [symmBufAddr, cntAddr]
        dsimp only; rw [hne]; exact inv.symmVal r pid t h
      outVal := fun r pid t h => by
        have hne : (outAddr T r pid t == cntAddr r₀) = false := by simp [outAddr, cntAddr]
        dsimp only; rw [hne]; exact inv.outVal r pid t h
      frame := fun p hp => by
        have hne : (p == cntAddr r₀) = false := by simp only [beq_eq_false_iff_ne]; intro he; exact hp (.inr (.inl ⟨r₀, he⟩))
        dsimp only; rw [hne]; exact inv.frame p hp
      ms := ptMilestones_append inv.ms hps_ge hps47 hps7 (fun _ _ _ => le_refl _)
        (.inr (.inr (.inr (.inl ⟨r₀, j₀, rfl, by dsimp [ps', updPS]; simp⟩))))
        (fun r j h1 h0 => by dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact (h0 h1).elim)
        (fun r j h2 h0 => (h0 ((hge2_eq r j).mp h2)).elim)
        (fun r j h47 h0 => by dsimp [ps', updPS] at h47; split_ifs at h47 with hm; obtain ⟨rfl, rfl⟩ := hm; exact (h0 (.inl hp4)).elim; exact (h0 h47).elim)
        (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
        (fun _ _ h h0 => (h0 h).elim) (fun _ _ h1 h2 h0 => (h0 ⟨h1, h2⟩).elim)
        (fun _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
        (fun r j he => (prodStoreOcc_ne_reset r j r₀ j₀ he.symm).elim)
        (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun r j he => by
          obtain ⟨rfl, rfl⟩ := prodAgent_inj (Occurrence.segment.inj he).1
          exact ⟨hist_no_reset_of_ne7 inv.ms hno7, inv.prodLastRmwOrder r₀ j₀ (.inr (.inr (.inl hp4)))⟩)
        (fun _ _ _ he => by cases he)
        (fun r pid t he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1).elim)
        (fun _ _ _ he => by cases he) (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun r pid t he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1).elim)
    }⟩
  · -- Stage 5: prodDone (idle seg) → 6
    simp only [prodProg, thrIdleSeg, mkThreadGlobalSeg, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hrun
    have hmem : mem' = s.mem := hrun.symm
    subst hmem
    let ps' := updPS ps r₀ j₀ 6
    have hps_ge : ∀ r j, ps r j ≤ ps' r j := fun r j => by dsimp [ps', updPS]; split_ifs with h; obtain ⟨rfl, rfl⟩ := h; omega; exact le_refl _
    have hps47 : ∀ r j, (ps r j = 4 ∨ ps r j = 7) → (ps' r j = 4 ∨ ps' r j = 7) := fun r j h => by
      dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
    have hps7 : ∀ r j, ps r j = 7 → ps' r j = 7 := fun r j h => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
    have hge2_eq : ∀ r j, (2 ≤ ps' r j) ↔ (2 ≤ ps r j) := fun r j => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; rfl
    have hemp : (Occurrence.segment (prodAgent r₀ j₀)
        ((prodProg T persist vals r₀ j₀).segment (.prod .prodDone) |>.reads s.mem)
        ((prodProg T persist vals r₀ j₀).segment (.prod .prodDone) |>.writes s.mem)) = .segment (prodAgent r₀ j₀) ∅ ∅ := by
      simp [prodProg, thrIdleSeg, mkThreadGlobalSeg]
    refine ⟨ps', rs, {
      noPending := inv.noPending
      otherNone := fun a ha => by
        have hne : a ≠ prodAgent r₀ j₀ := fun e => by subst e; rw [show prodAgent r₀ j₀ = (PTWho.prod (T := T) r₀ j₀).agent from rfl, ptWho?_agent] at ha; cases ha
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
      psBound := fun r j => by dsimp [ps', updPS]; split_ifs; omega; exact inv.psBound r j
      rsBound := inv.rsBound, nonZeroSkip := inv.nonZeroSkip
      prodPC := fun r j => by
        dsimp [ps', updPS]
        by_cases h : r = r₀ ∧ j = j₀
        · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, prodProg, Next.cursor, prodCursorAt]
        · dsimp only; rw [Function.update_of_ne (fun e => h (prodAgent_inj e)), if_neg h]; exact inv.prodPC r j
      ringPC := fun r pid t => by dsimp only; rw [Function.update_of_ne (Ne.symm (prodAgent_ne_ringThr r₀ j₀ r pid t))]; exact inv.ringPC r pid t
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
        rw [counterValue_append_seg]; exact inv.barCount r pid
      barArrTrace := fun r pid t => by
        change barArrivalsIn (s.history ++ [.segment _ _ _]) _ _ _ _ = _
        rw [barArrivalsIn_append_seg]; exact inv.barArrTrace r pid t
      barSync1 := inv.barSync1, barSync2 := inv.barSync2, barSync3 := inv.barSync3
      barSync4 := inv.barSync4, barSync5 := inv.barSync5
      prodState := fun r => by
        have hfilt : (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps' r j) = (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps r j) := by ext j; simp [hge2_eq]
        dsimp only; rw [hfilt]
        rcases inv.prodState r with ⟨hlt, hcnt, hflg, hall⟩ | ⟨heq, jL, hjL, hoth, hcnt, hflg⟩
        · exact .inl ⟨hlt, hcnt, hflg, fun j => by dsimp [ps', updPS]; split_ifs; exact .inr (.inr rfl); exact hall j⟩
        · have hneL : ¬ (r = r₀ ∧ jL = j₀) := by rintro ⟨rfl, rfl⟩; rcases hjL with h | h | h | h <;> omega
          have hjL' : ps' r jL = ps r jL := by dsimp [ps', updPS]; rw [if_neg hneL]
          exact .inr ⟨heq, jL, by rw [hjL']; exact hjL,
            fun j hne => by dsimp [ps', updPS]; split_ifs; exact .inr rfl; exact hoth j hne,
            by simp only [hjL']; exact hcnt,
            by simp only [hjL']; exact hflg⟩
      r0State := inv.r0State, r1State := inv.r1State
      sig0ImpliesMem := fun r pid i hi => by
        rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩; exact inv.sig0ImpliesMem r pid i ho; cases he
      prodLastRmwOrder := fun r jL hL => by
        have hneL : ¬ (r = r₀ ∧ jL = j₀) := by rintro ⟨rfl, rfl⟩; dsimp [ps', updPS] at hL; simp at hL
        dsimp [ps', updPS] at hL; rw [if_neg hneL] at hL
        obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
        exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by
          obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      r0LastRmwOrder := fun r pidL hL => by
        obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL
        exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by
          obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      flagImpliesProd := fun r pid t h j => (hge2_eq r j).mpr (inv.flagImpliesProd r pid t h j)
      sigImpliesR0 := inv.sigImpliesR0
      gemmVal := fun r j slot pid t h1 => inv.gemmVal r j slot pid t (by
        dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h1)
      symmVal := inv.symmVal, outVal := inv.outVal, frame := inv.frame
      ms := by
        rw [hemp]
        exact ptMilestones_append inv.ms hps_ge hps47 hps7 (fun _ _ _ => le_refl _)
          (or_r (.inr (.inr (.inr (.inl ⟨r₀, j₀, rfl⟩)))))
          (fun r j h1 h0 => by dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact (h0 h1).elim)
          (fun r j h2 h0 => (h0 ((hge2_eq r j).mp h2)).elim)
          (fun r j h47 h0 => by dsimp [ps', updPS] at h47; split_ifs at h47 with hm; simp at h47; exact (h0 h47).elim)
          (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
          (fun _ _ h h0 => (h0 h).elim) (fun _ _ h1 h2 h0 => (h0 ⟨h1, h2⟩).elim)
          (fun _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
          (fun r j he => (prodStoreOcc_ne_empty hT r j _ he.symm).elim)
          (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun r j he => (prodResetOcc_ne_empty r j _ he.symm).elim)
          (fun _ _ _ he => by cases he)
          (fun r pid t he => (ringR0Occ_ne_empty r pid t _ he.symm).elim)
          (fun _ _ _ he => by cases he) (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun r pid t he => (ringR1Occ_ne_empty r pid t _ he.symm).elim)
    }⟩

private theorem prod_fire_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ j₀ : Fin 2} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → PTPC}
    {final : Machine} {vs : List (Option MemCell)}
    (atPC : s.pc (prodAgent r₀ j₀) = some (.waiting h tl k))
    (events : FireGroup (ringPTLaunch T persist reach w vals) (prodAgent r₀ j₀) s.toMachine (h :: tl) final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (prodAgent r₀ j₀) (some (.ready (k vs))),
        history := final.history, pending := final.pending } := by
  have hpc := inv.prodPC r₀ j₀; rw [atPC] at hpc
  have hcases : (ps r₀ j₀ = 1 ∧ h = cntRmwEm r₀ j₀ ∧ tl = [] ∧ k = prodCntCont) ∨
      (ps r₀ j₀ = 3 ∧ h = flagSetEm persist r₀ j₀ ∧ tl = [] ∧ k = (fun _ => .prod .prodResetCnt)) := by
    rcases hval : ps r₀ j₀ with _ | _ | _ | _ | _ | _ | _ | _ <;>
      rw [hval] at hpc <;> simp [prodCursorAt] at hpc
    · exact .inl ⟨rfl, hpc.1, hpc.2.1, hpc.2.2⟩
    · exact .inr ⟨rfl, hpc.1, hpc.2.1, hpc.2.2⟩
  rcases hcases with ⟨hp1, rfl, rfl, rfl⟩ | ⟨hp3, rfl, rfl, rfl⟩
  · -- Firing cntRmwEm r₀ j₀ (ps = 1 → 2 if old=1 else 5)
    cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | bump _ _ old hcount =>
          -- Determine old from prodState r₀!
          have hold : old = (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps r₀ j).card ∧
              old < 2 ∧ s.mem.cell (flagAddr r₀) = .of .nat 0 ∧
              (∀ j, ps r₀ j ≤ 1 ∨ ps r₀ j = 5 ∨ ps r₀ j = 6) := by
            rcases inv.prodState r₀ with ⟨hlt, hcnt, hflg, hall⟩ | ⟨heq, jL, hjL, hoth, _, _⟩
            · have hc0 := hcount rfl
              change (s.mem.cell (cntAddr r₀)).readAs .nat = some old at hc0
              rw [hcnt] at hc0; simp only [MemCell.readAs_of_same, Option.some.injEq] at hc0
              exact ⟨hc0.symm, hc0 ▸ hlt, hflg, hall⟩
            · exfalso
              by_cases hj : j₀ = jL
              · subst hj; rcases hjL with h | h | h | h <;> omega
              · rcases hoth j₀ hj with h | h <;> omega
          have hmem_cnt : (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem ⟨.word (cntAddr r₀), .add, 1, .atomic .gpu .acqRel⟩ old).cell (cntAddr r₀) = .of .nat (old + 1) := by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_same, SignalOp.apply]
          have hmem_ne : ∀ p, p ≠ cntAddr r₀ → (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem ⟨.word (cntAddr r₀), .add, 1, .atomic .gpu .acqRel⟩ old).cell p = s.mem.cell p := fun p hp => by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_other _ _ _ _ hp]
          have hnext_val : prodCntCont [some (.of .nat old)] = if old = 1 then .prod .prodSetFlag else .prod .prodDone := by
            have h01 : old = 0 ∨ old = 1 := by omega
            rcases h01 with rfl | rfl <;> rfl
          let newSt : Nat := if old = 1 then 2 else 5
          let ps' := updPS ps r₀ j₀ newSt
          have hps_ge : ∀ r j, ps r j ≤ ps' r j := fun r j => by dsimp [ps', updPS, newSt]; split_ifs with h <;> (try obtain ⟨rfl, rfl⟩ := h) <;> omega
          have hps47 : ∀ r j, (ps r j = 4 ∨ ps r j = 7) → (ps' r j = 4 ∨ ps' r j = 7) := fun r j h => by
            dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
          have hps7 : ∀ r j, ps r j = 7 → ps' r j = 7 := fun r j h => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
          have hno7 : ∀ j', ps r₀ j' ≠ 7 := fun j' => by rcases hold.2.2.2 j' with h | h | h <;> omega
          have hcard : (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps' r₀ j).card = old + 1 := by
            rw [hold.1]
            exact card_fin2_add_one (a := j₀) (by omega) (by dsimp [ps', updPS, newSt]; split_ifs <;> omega)
              (fun j hne => by dsimp [ps', updPS]; rw [if_neg (fun hm => hne hm.2)])
          refine ⟨ps', rs, {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ prodAgent r₀ j₀ := fun e => by subst e; rw [show prodAgent r₀ j₀ = (PTWho.prod (T := T) r₀ j₀).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := fun r j => by dsimp [ps', updPS, newSt]; split_ifs <;> (try omega); exact inv.psBound r j
            rsBound := inv.rsBound, nonZeroSkip := inv.nonZeroSkip
            prodPC := fun r j => by
              dsimp [ps', updPS, newSt]
              by_cases h : r = r₀ ∧ j = j₀
              · obtain ⟨rfl, rfl⟩ := h
                rw [Function.update_self, hnext_val]; simp only [true_and, ↓reduceIte]
                split_ifs <;> rfl
              · rw [Function.update_of_ne (fun e => h (prodAgent_inj e)), if_neg h]; exact inv.prodPC r j
            ringPC := fun r pid t => by dsimp only; rw [Function.update_of_ne (Ne.symm (prodAgent_ne_ringThr r₀ j₀ r pid t))]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp [cntRmwEm, Event.bump?, ctaBar]; exact inv.barCount r pid
            barArrTrace := fun r pid t => by
              change barArrivalsIn (s.history ++ [.issued (prodAgent r₀ j₀) (cntRmwEm r₀ j₀)]) _ _ _ _ = _
              rw [barArrivalsIn_append_full]; simp [Occurrence.event?, cntRmwEm, Event.bump?, ctaBar, inv.barArrTrace]
            barSync1 := inv.barSync1, barSync2 := inv.barSync2, barSync3 := inv.barSync3
            barSync4 := inv.barSync4, barSync5 := inv.barSync5
            prodState := fun r => by
              by_cases hr : r = r₀
              · subst hr
                dsimp only; rw [hcard]
                by_cases ho1 : old = 1
                · subst ho1
                  have hj_oth : ∀ j ≠ j₀, ps r j = 5 ∨ ps r j = 6 := by
                    intro j hne
                    have hmem : j ∈ Finset.univ.filter (fun x : Fin 2 => 2 ≤ ps r x) := by
                      have hne_emp : (Finset.univ.filter fun x : Fin 2 => 2 ≤ ps r x).Nonempty :=
                        Finset.card_pos.mp (by omega)
                      obtain ⟨x, hx⟩ := hne_emp
                      have hxne : x ≠ j₀ := by intro e; subst e; simp at hx; omega
                      have heq : x = j := fin2_eq_of_ne hxne hne
                      exact heq ▸ hx
                    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hmem
                    rcases hold.2.2.2 j with h | h | h; omega; exact .inl h; exact .inr h
                  refine .inr ⟨rfl, j₀, by dsimp [ps', updPS, newSt]; simp, fun j hne => by
                    dsimp [ps', updPS]; rw [if_neg (fun hm => hne hm.2)]; exact hj_oth j hne, ?_, ?_⟩
                  · dsimp [ps', updPS, newSt]; simp only [true_and, ↓reduceIte, show ¬ (2 = 7) by omega]; exact hmem_cnt
                  · dsimp [ps', updPS, newSt]; simp only [true_and, ↓reduceIte, show ¬ (4 ≤ 2) by omega]
                    rw [hmem_ne _ (by simp [flagAddr, cntAddr])]; exact hold.2.2.1
                · have ho0 : old = 0 := by omega
                  subst ho0
                  refine .inl ⟨by omega, hmem_cnt, by rw [hmem_ne _ (by simp [flagAddr, cntAddr])]; exact hold.2.2.1, fun j => ?_⟩
                  dsimp [ps', updPS, newSt]; split_ifs; exact .inr (.inl rfl); exact hold.2.2.2 j
              · have hfilt : (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps' r j) = (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps r j) := by
                  ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; dsimp [ps', updPS]; rw [if_neg (fun hm => hr hm.1)]
                have hne_r : ∀ j, ps' r j = ps r j := fun j => by dsimp [ps', updPS]; rw [if_neg (fun hm => hr hm.1)]
                have hc_eq : (bumpMem _ s.mem _ old).cell (cntAddr r) = s.mem.cell (cntAddr r) :=
                  hmem_ne _ (fun e => hr (cntAddr_inj e))
                have hf_eq : (bumpMem _ s.mem _ old).cell (flagAddr r) = s.mem.cell (flagAddr r) :=
                  hmem_ne _ (by simp [flagAddr, cntAddr])
                dsimp only; rw [hfilt, hc_eq, hf_eq]; simp_rw [hne_r]; exact inv.prodState r
            r0State := fun r => by
              have h1 := hmem_ne (rsCntAddr r (peer r)) (by simp [rsCntAddr, cntAddr])
              have h2 := hmem_ne (symmSigAddr (peer r) (peer r)) (by simp [symmSigAddr, cntAddr])
              dsimp only; rw [h1, h2]; exact inv.r0State r
            r1State := fun r => by
              have h1 := hmem_ne (rsCntAddr r r) (by simp [rsCntAddr, cntAddr])
              have h2 := hmem_ne (symmSigAddr (peer r) r) (by simp [symmSigAddr, cntAddr])
              dsimp only; rw [h1, h2]; exact inv.r1State r
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
              · rw [hmem_ne _ (by simp [symmSigAddr, cntAddr])]; exact inv.sig0ImpliesMem r pid i ho
              · exact (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim
            prodLastRmwOrder := fun r jL hL => by
              by_cases hm : r = r₀ ∧ jL = j₀
              · obtain ⟨rfl, rfl⟩ := hm
                have ho1 : old = 1 := by
                  dsimp [ps', updPS, newSt] at hL; simp only [true_and, ↓reduceIte] at hL
                  split_ifs at hL with h; exact h; omega
                refine ⟨s.history.length, by simp, fun j' hne => ?_⟩
                have h2 : 2 ≤ ps r j' := by
                  have hne_emp : (Finset.univ.filter fun x : Fin 2 => 2 ≤ ps r x).Nonempty := Finset.card_pos.mp (by omega)
                  obtain ⟨x, hx⟩ := hne_emp
                  have hxne : x ≠ jL := by intro e; subst e; simp at hx; omega
                  have heq : x = j' := fin2_eq_of_ne hxne hne
                  subst heq; exact (Finset.mem_filter.mp hx).2
                obtain ⟨m, hm⟩ := inv.ms.cntRmwAt r j' h2
                exact ⟨m, idx_lt_length_of_some hm, getElem?_append_left_of_some hm⟩
              · dsimp [ps', updPS] at hL; rw [if_neg hm] at hL
                obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
                exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by
                  obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by
                obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h j => le_trans (inv.flagImpliesProd r pid t h j) (hps_ge r j)
            sigImpliesR0 := inv.sigImpliesR0
            gemmVal := fun r j slot pid t h1 => by
              rw [hmem_ne _ (by simp [gemmAddr, cntAddr])]
              exact inv.gemmVal r j slot pid t (by dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h1)
            symmVal := fun r pid t h => by rw [hmem_ne _ (by simp [symmBufAddr, cntAddr])]; exact inv.symmVal r pid t h
            outVal := fun r pid t h => by rw [hmem_ne _ (by simp [outAddr, cntAddr])]; exact inv.outVal r pid t h
            frame := fun p hp => by rw [hmem_ne p (fun e => hp (.inr (.inl ⟨r₀, e⟩)))]; exact inv.frame p hp
            ms := ptMilestones_append inv.ms hps_ge hps47 hps7 (fun _ _ _ => le_refl _)
              (.inr (.inl ⟨r₀, j₀, rfl, by dsimp [ps', updPS, newSt]; split_ifs <;> omega⟩))
              (fun r j h1 h0 => by dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact (h0 h1).elim)
              (fun r j h2 h0 => by dsimp [ps', updPS] at h2; split_ifs at h2 with hm; obtain ⟨rfl, rfl⟩ := hm; rfl; exact (h0 h2).elim)
              (fun r j h47 h0 => by dsimp [ps', updPS, newSt] at h47; split_ifs at h47 <;> omega)
              (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h1 h2 h0 => (h0 ⟨h1, h2⟩).elim)
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
              (fun _ _ he => by cases he)
              (fun r j he => by
                obtain ⟨rfl, rfl⟩ := prodAgent_inj (Occurrence.issued.inj he).1.symm
                exact ⟨hist_no_cntRmw_of_lt inv.ms (by omega), inv.ms.prodStoreAt r j (by omega), hist_no_reset_of_ne7 inv.ms hno7⟩)
              (fun _ _ he => by simp [cntRmwEm, flagSetEm] at he)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ _ he => by cases he)
          }⟩
  · -- Firing flagSetEm persist r₀ j₀ (ps = 3 → 4)
    cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | bump _ _ old _ =>
          have hmem_flg : (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (flagAddr r₀), .set, 1, .atomic (if persist then .sys else .gpu) .release⟩ old).cell (flagAddr r₀) = .of .nat 1 := by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_same, SignalOp.apply]
          have hmem_ne : ∀ p, p ≠ flagAddr r₀ → (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (flagAddr r₀), .set, 1, .atomic (if persist then .sys else .gpu) .release⟩ old).cell p = s.mem.cell p := fun p hp => by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_other _ _ _ _ hp]
          let ps' := updPS ps r₀ j₀ 4
          have hps_ge : ∀ r j, ps r j ≤ ps' r j := fun r j => by dsimp [ps', updPS]; split_ifs with h; obtain ⟨rfl, rfl⟩ := h; omega; exact le_refl _
          have hps47 : ∀ r j, (ps r j = 4 ∨ ps r j = 7) → (ps' r j = 4 ∨ ps' r j = 7) := fun r j h => by
            dsimp [ps', updPS]; split_ifs with hm; exact .inl rfl; exact h
          have hps7 : ∀ r j, ps r j = 7 → ps' r j = 7 := fun r j h => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h
          have hge2_eq : ∀ r j, (2 ≤ ps' r j) ↔ (2 ≤ ps r j) := fun r j => by dsimp [ps', updPS]; split_ifs with hm; obtain ⟨rfl, rfl⟩ := hm; omega; rfl
          have hno47 : ∀ j', ps r₀ j' ≠ 4 ∧ ps r₀ j' ≠ 7 := by
            rcases inv.prodState r₀ with ⟨_, _, _, hall⟩ | ⟨_, jL, _, hoth, _, _⟩
            · rcases hall j₀ with h | h | h <;> omega
            · have hjL_eq : jL = j₀ := by by_contra hne; rcases hoth j₀ (Ne.symm hne) with h | h <;> omega
              subst hjL_eq; intro j'
              by_cases hj : j' = jL
              · subst hj; omega
              · rcases hoth j' hj with h | h <;> omega
          refine ⟨ps', rs, {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ prodAgent r₀ j₀ := fun e => by subst e; rw [show prodAgent r₀ j₀ = (PTWho.prod (T := T) r₀ j₀).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := fun r j => by dsimp [ps', updPS]; split_ifs; omega; exact inv.psBound r j
            rsBound := inv.rsBound, nonZeroSkip := inv.nonZeroSkip
            prodPC := fun r j => by
              dsimp [ps', updPS]
              by_cases h : r = r₀ ∧ j = j₀
              · obtain ⟨rfl, rfl⟩ := h; simp [Function.update_self, prodCursorAt]
              · dsimp only; rw [Function.update_of_ne (fun e => h (prodAgent_inj e)), if_neg h]; exact inv.prodPC r j
            ringPC := fun r pid t => by dsimp only; rw [Function.update_of_ne (Ne.symm (prodAgent_ne_ringThr r₀ j₀ r pid t))]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp [flagSetEm, Event.bump?, ctaBar]; exact inv.barCount r pid
            barArrTrace := fun r pid t => by
              change barArrivalsIn (s.history ++ [.issued (prodAgent r₀ j₀) (flagSetEm persist r₀ j₀)]) _ _ _ _ = _
              rw [barArrivalsIn_append_full]; simp [Occurrence.event?, flagSetEm, Event.bump?, ctaBar, inv.barArrTrace]
            barSync1 := inv.barSync1, barSync2 := inv.barSync2, barSync3 := inv.barSync3
            barSync4 := inv.barSync4, barSync5 := inv.barSync5
            prodState := fun r => by
              have hfilt : (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps' r j) = (Finset.univ.filter fun j : Fin 2 => 2 ≤ ps r j) := by ext j; simp [hge2_eq]
              dsimp only; rw [hfilt]
              have hc_eq := hmem_ne (cntAddr r) (by simp [cntAddr, flagAddr])
              rcases inv.prodState r with ⟨hlt, hcnt, hflg, hall⟩ | ⟨heq, jL, hjL, hoth, hcnt, hflg⟩
              · by_cases hr : r = r₀
                · subst hr; rcases hall j₀ with h | h | h <;> omega
                · exact .inl ⟨hlt, by rw [hc_eq]; exact hcnt, by rw [hmem_ne _ (fun e => hr (flagAddr_inj e))]; exact hflg,
                    fun j => by dsimp [ps', updPS]; rw [if_neg (fun hm => hr hm.1)]; exact hall j⟩
              · by_cases hr : r = r₀
                · subst hr
                  have hjL_eq : jL = j₀ := by by_contra hne; rcases hoth j₀ (Ne.symm hne) with h | h <;> omega
                  subst hjL_eq
                  exact .inr ⟨heq, jL, by dsimp [ps', updPS]; simp,
                    fun j hne => by dsimp [ps', updPS]; rw [if_neg (fun hm => hne hm.2)]; exact hoth j hne,
                    by dsimp [ps', updPS]; rw [hc_eq]; simp [hp3] at hcnt ⊢; exact hcnt,
                    by dsimp [ps', updPS]; simp [hmem_flg]⟩
                · have hne_r : ∀ j, ¬ (r = r₀ ∧ j = j₀) := fun _ hm => hr hm.1
                  have hjL' : ps' r jL = ps r jL := by dsimp [ps', updPS]; rw [if_neg (hne_r jL)]
                  exact .inr ⟨heq, jL, by rw [hjL']; exact hjL,
                    fun j hne => by dsimp [ps', updPS]; rw [if_neg (hne_r j)]; exact hoth j hne,
                    by rw [hc_eq]; simp only [hjL']; exact hcnt,
                    by rw [hmem_ne _ (fun e => hr (flagAddr_inj e))]; simp only [hjL']; exact hflg⟩
            r0State := fun r => by
              have h1 := hmem_ne (rsCntAddr r (peer r)) (by simp [rsCntAddr, flagAddr])
              have h2 := hmem_ne (symmSigAddr (peer r) (peer r)) (by simp [symmSigAddr, flagAddr])
              dsimp only; rw [h1, h2]; exact inv.r0State r
            r1State := fun r => by
              have h1 := hmem_ne (rsCntAddr r r) (by simp [rsCntAddr, flagAddr])
              have h2 := hmem_ne (symmSigAddr (peer r) r) (by simp [symmSigAddr, flagAddr])
              dsimp only; rw [h1, h2]; exact inv.r1State r
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
              · rw [hmem_ne _ (by simp [symmSigAddr, flagAddr])]; exact inv.sig0ImpliesMem r pid i ho
              · exact (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim
            prodLastRmwOrder := fun r jL hL => by
              have hL0 : ps r jL = 2 ∨ ps r jL = 3 ∨ ps r jL = 4 ∨ ps r jL = 7 := by
                dsimp [ps', updPS] at hL; split_ifs at hL with hm; obtain ⟨rfl, rfl⟩ := hm; exact .inr (.inl hp3); exact hL
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL0
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by
                obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by
                obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h j => (hge2_eq r j).mpr (inv.flagImpliesProd r pid t h j)
            sigImpliesR0 := inv.sigImpliesR0
            gemmVal := fun r j slot pid t h1 => by
              rw [hmem_ne _ (by simp [gemmAddr, flagAddr])]
              exact inv.gemmVal r j slot pid t (by dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact h1)
            symmVal := fun r pid t h => by rw [hmem_ne _ (by simp [symmBufAddr, flagAddr])]; exact inv.symmVal r pid t h
            outVal := fun r pid t h => by rw [hmem_ne _ (by simp [outAddr, flagAddr])]; exact inv.outVal r pid t h
            frame := fun p hp => by rw [hmem_ne p (fun e => hp (.inr (.inr (.inl ⟨r₀, e⟩))))]; exact inv.frame p hp
            ms := ptMilestones_append inv.ms hps_ge hps47 hps7 (fun _ _ _ => le_refl _)
              (.inr (.inr (.inl ⟨r₀, j₀, rfl, by dsimp [ps', updPS]; simp⟩)))
              (fun r j h1 h0 => by dsimp [ps', updPS] at h1; split_ifs at h1 with hm; obtain ⟨rfl, rfl⟩ := hm; omega; exact (h0 h1).elim)
              (fun r j h2 h0 => (h0 ((hge2_eq r j).mp h2)).elim)
              (fun r j h47 h0 => by dsimp [ps', updPS] at h47; split_ifs at h47 with hm; obtain ⟨rfl, rfl⟩ := hm; rfl; exact (h0 h47).elim)
              (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h1 h2 h0 => (h0 ⟨h1, h2⟩).elim)
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ _ h h0 => (h0 h).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => by simp [flagSetEm, cntRmwEm] at he)
              (fun r j he => by
                obtain ⟨rfl, rfl⟩ := prodAgent_inj (Occurrence.issued.inj he).1.symm
                exact ⟨hist_no_flagSet_of_ne47 inv.ms hno47, inv.prodLastRmwOrder r j (.inr (.inl hp3))⟩)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1).elim)
              (fun _ _ _ he => by cases he)
          }⟩

/-- Unified helper for any idle ring segment step (`rs` even, not `2` and not `22`, increments `rs r₀ pid₀ t₀` by 1). -/
private theorem ring_idle_seg_step {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {pc : RingPC}
    (hk : rs r₀ pid₀ t₀ ≤ 36)
    (hcur : ((ringThrProg T r₀ pid₀ t₀).next (.ring pc) s.mem).cursor = ringCursorAt T r₀ pid₀ t₀ (rs r₀ pid₀ t₀ + 1))
    (hbar : barArrOfStep (rs r₀ pid₀ t₀ + 1) = barArrOfStep (rs r₀ pid₀ t₀))
    (hskip : t₀.val ≠ 0 →
      (rs r₀ pid₀ t₀ + 1 < 6 ∨ 12 ≤ rs r₀ pid₀ t₀ + 1) ∧
      (rs r₀ pid₀ t₀ + 1 ≠ 16 ∧ rs r₀ pid₀ t₀ + 1 ≠ 17) ∧
      (rs r₀ pid₀ t₀ + 1 < 26 ∨ 32 ≤ rs r₀ pid₀ t₀ + 1))
    (hnot_thresh : rs r₀ pid₀ t₀ ≠ 1 ∧ rs r₀ pid₀ t₀ ≠ 2 ∧ rs r₀ pid₀ t₀ ≠ 5 ∧ rs r₀ pid₀ t₀ ≠ 7 ∧
      rs r₀ pid₀ t₀ ≠ 11 ∧ rs r₀ pid₀ t₀ ≠ 15 ∧ rs r₀ pid₀ t₀ ≠ 17 ∧ rs r₀ pid₀ t₀ ≠ 21 ∧
      rs r₀ pid₀ t₀ ≠ 22 ∧ rs r₀ pid₀ t₀ ≠ 25 ∧ rs r₀ pid₀ t₀ ≠ 27 ∧ rs r₀ pid₀ t₀ ≠ 31 ∧ rs r₀ pid₀ t₀ ≠ 35)
    (hseg_eq : (Occurrence.segment (ringThr r₀ pid₀ t₀)
      (((ringThrProg T r₀ pid₀ t₀).segment (.ring pc)).reads s.mem)
      (((ringThrProg T r₀ pid₀ t₀).segment (.ring pc)).writes s.mem)) = .segment (ringThr r₀ pid₀ t₀) ∅ ∅) :
    PTInv T hT persist vals s₀
      { mem := s.mem
        pc := Function.update s.pc (ringThr r₀ pid₀ t₀) ((ringThrProg T r₀ pid₀ t₀).next (.ring pc) s.mem).cursor
        history := s.history ++ [.segment (ringThr r₀ pid₀ t₀)
          (((ringThrProg T r₀ pid₀ t₀).segment (.ring pc)).reads s.mem)
          (((ringThrProg T r₀ pid₀ t₀).segment (.ring pc)).writes s.mem)]
        pending := s.pending } := by
  let rs' := updRS rs r₀ pid₀ t₀ (rs r₀ pid₀ t₀ + 1)
  have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by
    dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; exact le_refl _
  have hge_iff : ∀ k, (rs r₀ pid₀ t₀ + 1 ≠ k) → ∀ r pid t, (k ≤ rs' r pid t ↔ k ≤ rs r pid t) := fun k hne r pid t => by
    dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; rfl
  refine ⟨ps, rs', {
    noPending := inv.noPending
    otherNone := fun a ha => by
      have hne : a ≠ ringThr r₀ pid₀ t₀ := fun e => by subst e; rw [show ringThr r₀ pid₀ t₀ = (PTWho.ring r₀ pid₀ t₀).agent from rfl, ptWho?_agent] at ha; cases ha
      dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
    psBound := inv.psBound
    rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; exact inv.rsBound r pid t
    nonZeroSkip := fun r pid t ht => by
      dsimp [rs', updRS]; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; exact hskip ht
      · exact inv.nonZeroSkip r pid t ht
    prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ t₀)]; exact inv.prodPC r j
    ringPC := fun r pid t => by
      dsimp [rs', updRS]
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ t = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := h; rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]; exact hcur
      · dsimp only; rw [Function.update_of_ne (fun e => h (ringThr_inj e)), if_neg h]; exact inv.ringPC r pid t
    barCount := fun r pid => by
      change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
      rw [counterValue_append_seg, barCount_eq inv r pid]
      by_cases h : r = r₀ ∧ pid = pid₀
      · obtain ⟨rfl, rfl⟩ := h
        have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = t₀ then rs r pid t₀ + 1 else rs r pid t := by
          funext t; dsimp [rs', updRS]; simp
        exact (sum_barArr_update_eq (rs r pid) t₀ (rs r pid t₀ + 1) hbar).symm.trans (by simp [hf])
      · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun hm => h ⟨hm.1, hm.2.1⟩)]
    barArrTrace := fun r pid t => by
      change barArrivalsIn (s.history ++ [.segment _ _ _]) _ _ _ _ = _
      rw [barArrivalsIn_append_seg, inv.barArrTrace r pid t]
      dsimp [rs', updRS]; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; exact hbar.symm
      · rfl
    barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_iff 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
    barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_iff 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
    barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_iff 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
    barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_iff 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
    barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_iff 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
    prodState := inv.prodState
    r0State := fun r => by
      have h8 : ∀ pid, (8 ≤ rs' r pid (thr0 hT)) ↔ (8 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 8 (by omega) r pid _
      have h12 : ∀ pid, (12 ≤ rs' r pid (thr0 hT)) ↔ (12 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 12 (by omega) r pid _
      have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
          (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [h8]
      dsimp only; rw [hfilt]
      rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
      · refine .inl ⟨hlt, hc, hs, fun pid => ?_⟩
        dsimp [rs', updRS]; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; rcases hall pid with h7 | h12' <;> omega
        · exact hall pid
      · refine .inr ⟨heq, pL, fun pid hne => (h12 pid).mpr (hoth pid hne), hc, ?_⟩
        simp only [h12 pL]; exact hs
    r1State := fun r => by
      have h28 : ∀ pid, (28 ≤ rs' r pid (thr0 hT)) ↔ (28 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 28 (by omega) r pid _
      have h32 : ∀ pid, (32 ≤ rs' r pid (thr0 hT)) ↔ (32 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 32 (by omega) r pid _
      have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
          (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [h28]
      dsimp only; rw [hfilt]
      rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
      · refine .inl ⟨hlt, hc, hs, fun pid => ?_⟩
        dsimp [rs', updRS]; split_ifs with h
        · obtain ⟨rfl, rfl, rfl⟩ := h; rcases hall pid with h27 | h32' <;> omega
        · exact hall pid
      · refine .inr ⟨heq, pL, fun pid hne => (h32 pid).mpr (hoth pid hne), hc, ?_⟩
        simp only [h32 pL]; exact hs
    sig0ImpliesMem := fun r pid i hi => by
      rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩; exact inv.sig0ImpliesMem r pid i ho; cases he
    prodLastRmwOrder := fun r jL hL => by
      obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
      exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by
        obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
    r0LastRmwOrder := fun r pidL hL => by
      have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
        dsimp [rs', updRS] at hL; split_ifs at hL with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; exact hL
      obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
      exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by
        obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
    flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_iff 2 (by omega) r pid t).mp h)
    sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_iff 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
    gemmVal := inv.gemmVal
    symmVal := fun r pid t h => inv.symmVal r pid t ((hge_iff 3 (by omega) r pid t).mp h)
    outVal := fun r pid t h => inv.outVal r pid t ((hge_iff 23 (by omega) r pid t).mp h)
    frame := inv.frame
    ms := by
      rw [hseg_eq]
      exact ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
        (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr ⟨r₀, pid₀, t₀, rfl⟩))))))))))))))))
        (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
        (fun r pid t h h0 => (h0 ((hge_iff 2 (by omega) r pid t).mp h)).elim)
        (fun r pid t h h0 => (h0 ((hge_iff 3 (by omega) r pid t).mp h)).elim)
        (fun r pid t h h0 => (h0 ((hge_iff 6 (by omega) r pid t).mp h)).elim)
        (fun r pid h h0 => (h0 ((hge_iff 8 (by omega) r pid _).mp h)).elim)
        (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_iff 12 (by omega) r p _).mp (hall p hne),
          (hge_iff 12 (by omega) r pidL _).mp hL⟩).elim)
        (fun r pid h h0 => (h0 ((hge_iff 18 (by omega) r pid _).mp h)).elim)
        (fun r pid t h h0 => (h0 ((hge_iff 22 (by omega) r pid t).mp h)).elim)
        (fun r j he => (prodStoreOcc_ne_empty hT r j _ he.symm).elim)
        (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun r j he => (prodResetOcc_ne_empty r j _ he.symm).elim)
        (fun _ _ _ he => by cases he)
        (fun r pid t he => (ringR0Occ_ne_empty r pid t _ he.symm).elim)
        (fun _ _ _ he => by cases he) (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun r pid t he => (ringR1Occ_ne_empty r pid t _ he.symm).elim)
  }⟩

private theorem ringCursorAt_idle_props {T : Nat} {r₀ pid₀ : Fin 2} {t₀ : Fin T} {n : Nat} {pc : PTPC}
    (hskip0 : t₀.val ≠ 0 → (n < 6 ∨ 12 ≤ n) ∧ (n ≠ 16 ∧ n ≠ 17) ∧ (n < 26 ∨ 32 ≤ n))
    (hpc : some (Cursor.ready pc) = ringCursorAt T r₀ pid₀ t₀ n)
    (h2 : n ≠ 2) (h22 : n ≠ 22) :
    ∃ p : RingPC, pc = .ring p ∧ p ≠ .r0Compute ∧ p ≠ .r1Compute ∧
      n ≤ 36 ∧
      (∀ mem, ((ringThrProg T r₀ pid₀ t₀).next (.ring p) mem).cursor = ringCursorAt T r₀ pid₀ t₀ (n + 1)) ∧
      barArrOfStep (n + 1) = barArrOfStep n ∧
      (t₀.val ≠ 0 → (n + 1 < 6 ∨ 12 ≤ n + 1) ∧ (n + 1 ≠ 16 ∧ n + 1 ≠ 17) ∧ (n + 1 < 26 ∨ 32 ≤ n + 1)) ∧
      (n ≠ 1 ∧ n ≠ 2 ∧ n ≠ 5 ∧ n ≠ 7 ∧ n ≠ 11 ∧ n ≠ 15 ∧ n ≠ 17 ∧ n ≠ 21 ∧
        n ≠ 22 ∧ n ≠ 25 ∧ n ≠ 27 ∧ n ≠ 31 ∧ n ≠ 35) := by
  match n with
  | 0 => simp [ringCursorAt] at hpc; exact ⟨.rWaitFlag, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 2 => exact (h2 rfl).elim
  | 4 => simp [ringCursorAt] at hpc; exact ⟨.r0Bar1Wait, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 6 => simp [ringCursorAt] at hpc; exact ⟨.r0RsRmw, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun ht => by have := hskip0 ht; omega, by decide⟩
  | 8 => simp [ringCursorAt] at hpc; exact ⟨.r0Fence, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun ht => by have := hskip0 ht; omega, by decide⟩
  | 10 => simp [ringCursorAt] at hpc; exact ⟨.r0Signal, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun ht => by have := hskip0 ht; omega, by decide⟩
  | 12 => simp [ringCursorAt] at hpc; exact ⟨.r0Bar2Arr, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 14 => simp [ringCursorAt] at hpc; exact ⟨.r0Bar2Wait, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 16 => simp [ringCursorAt] at hpc; exact ⟨.r1WaitSig, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun ht => by have := hskip0 ht; omega, by decide⟩
  | 18 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar3Arr, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 20 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar3Wait, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 22 => exact (h22 rfl).elim
  | 24 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar4Wait, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 26 => simp [ringCursorAt] at hpc; exact ⟨.r1RsRmw, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun ht => by have := hskip0 ht; omega, by decide⟩
  | 28 => simp [ringCursorAt] at hpc; exact ⟨.r1Fence, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun ht => by have := hskip0 ht; omega, by decide⟩
  | 30 => simp [ringCursorAt] at hpc; exact ⟨.r1Signal, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun ht => by have := hskip0 ht; omega, by decide⟩
  | 32 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar5Arr, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 34 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar5Wait, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 36 => simp [ringCursorAt] at hpc; exact ⟨.rDone, hpc, by decide, by decide, by omega, fun _ => rfl, by decide, fun _ => by omega, by decide⟩
  | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 | 31 | 33 | 35 | _ + 37 =>
    simp [ringCursorAt] at hpc

private theorem ring_seg_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {pc : PTPC} {mem' : DistState}
    (atPC : s.pc (ringThr r₀ pid₀ t₀) = some (.ready pc))
    (hrun : (((ringPTLaunch T persist reach w vals).program (ringThr r₀ pid₀ t₀)).segment pc).run s.mem = some mem') :
    PTInv T hT persist vals s₀
      { mem := mem'
        pc := Function.update s.pc (ringThr r₀ pid₀ t₀)
          (((ringPTLaunch T persist reach w vals).program (ringThr r₀ pid₀ t₀)).next pc s.mem).cursor
        history := s.history ++ [.segment (ringThr r₀ pid₀ t₀)
          ((((ringPTLaunch T persist reach w vals).program (ringThr r₀ pid₀ t₀)).segment pc).reads s.mem)
          ((((ringPTLaunch T persist reach w vals).program (ringThr r₀ pid₀ t₀)).segment pc).writes s.mem)]
        pending := s.pending } := by
  rw [ringPTLaunch_prog_ring] at hrun ⊢
  have hpc := inv.ringPC r₀ pid₀ t₀; rw [atPC] at hpc
  have hbd := inv.rsBound r₀ pid₀ t₀
  have hskip0 := inv.nonZeroSkip r₀ pid₀ t₀
  -- Check if rs r₀ pid₀ t₀ is 2 (r0Compute), 22 (r1Compute), or one of the 17 idle even stages!
  by_cases h2 : rs r₀ pid₀ t₀ = 2
  · -- r0Compute: writes symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀
    rw [h2] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc; subst hpc
    simp only [ringThrProg, ringR0Seg, mkThreadGlobalSeg, Option.some.injEq] at hrun; subst hrun
    have hprod := inv.flagImpliesProd r₀ pid₀ t₀ (by omega)
    have hg0 := inv.gemmVal r₀ (peer r₀) 0 pid₀ t₀ (by have := hprod (peer r₀); omega)
    have hg1 := inv.gemmVal r₀ (peer r₀) 1 pid₀ t₀ (by have := hprod (peer r₀); omega)
    let rs' := updRS rs r₀ pid₀ t₀ 3
    have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by
      dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; exact le_refl _
    have hge_iff : ∀ k, k ≠ 3 → ∀ r pid t, (k ≤ rs' r pid t ↔ k ≤ rs r pid t) := fun k hne r pid t => by
      dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; rfl
    refine ⟨ps, rs', {
      noPending := inv.noPending
      otherNone := fun a ha => by
        have hne : a ≠ ringThr r₀ pid₀ t₀ := fun e => by subst e; rw [show ringThr r₀ pid₀ t₀ = (PTWho.ring r₀ pid₀ t₀).agent from rfl, ptWho?_agent] at ha; cases ha
        dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
      psBound := inv.psBound
      rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs; omega; exact inv.rsBound r pid t
      nonZeroSkip := fun r pid t ht => by
        dsimp [rs', updRS]; split_ifs with h; omega; exact inv.nonZeroSkip r pid t ht
      prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ t₀)]; exact inv.prodPC r j
      ringPC := fun r pid t => by
        dsimp [rs', updRS]
        by_cases h : r = r₀ ∧ pid = pid₀ ∧ t = t₀
        · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, ringThrProg, ringNext, Next.cursor, ringCursorAt]
        · dsimp only; rw [Function.update_of_ne (fun e => h (ringThr_inj e)), if_neg h]; exact inv.ringPC r pid t
      barCount := fun r pid => by
        change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
        rw [counterValue_append_seg, barCount_eq inv r pid]
        by_cases h : r = r₀ ∧ pid = pid₀
        · obtain ⟨rfl, rfl⟩ := h
          have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = t₀ then 3 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
          exact (sum_barArr_update_eq (rs r pid) t₀ 3 (by simp [h2, barArrOfStep])).symm.trans (by simp [hf])
        · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun hm => h ⟨hm.1, hm.2.1⟩)]
      barArrTrace := fun r pid t => by
        change barArrivalsIn (s.history ++ [.segment _ _ _]) _ _ _ _ = _
        rw [barArrivalsIn_append_seg, inv.barArrTrace r pid t]
        dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; simp [h2, barArrOfStep]; rfl
      barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_iff 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
      barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_iff 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
      barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_iff 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
      barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_iff 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
      barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_iff 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
      prodState := fun r => by
        have h1 : (cntAddr r == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [cntAddr, symmBufAddr]
        have h2' : (flagAddr r == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [flagAddr, symmBufAddr]
        dsimp only; rw [h1, h2']; simpa using inv.prodState r
      r0State := fun r => by
        have h1 : (rsCntAddr r (peer r) == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [rsCntAddr, symmBufAddr]
        have h2' : (symmSigAddr (peer r) (peer r) == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [symmSigAddr, symmBufAddr]
        have h8 : ∀ pid, (8 ≤ rs' r pid (thr0 hT)) ↔ (8 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 8 (by omega) r pid _
        have h12 : ∀ pid, (12 ≤ rs' r pid (thr0 hT)) ↔ (12 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 12 (by omega) r pid _
        have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
            (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [h8]
        dsimp only; rw [h1, h2', hfilt]
        rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
        · exact .inl ⟨hlt, by simpa using hc, by simpa using hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inl (by omega); exact hall pid⟩
        · exact .inr ⟨heq, pL, fun pid hne => (h12 pid).mpr (hoth pid hne), by simpa using hc, by simp only [h12 pL]; simpa using hs⟩
      r1State := fun r => by
        have h1 : (rsCntAddr r r == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [rsCntAddr, symmBufAddr]
        have h2' : (symmSigAddr (peer r) r == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [symmSigAddr, symmBufAddr]
        have h28 : ∀ pid, (28 ≤ rs' r pid (thr0 hT)) ↔ (28 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 28 (by omega) r pid _
        have h32 : ∀ pid, (32 ≤ rs' r pid (thr0 hT)) ↔ (32 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 32 (by omega) r pid _
        have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
            (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [h28]
        dsimp only; rw [h1, h2', hfilt]
        rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
        · exact .inl ⟨hlt, by simpa using hc, by simpa using hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inl (by omega); exact hall pid⟩
        · exact .inr ⟨heq, pL, fun pid hne => (h32 pid).mpr (hoth pid hne), by simpa using hc, by simp only [h32 pL]; simpa using hs⟩
      sig0ImpliesMem := fun r pid i hi => by
        rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
        · have hne : (symmSigAddr (peer r) (peer r) == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [symmSigAddr, symmBufAddr]
          dsimp only; rw [hne]; exact inv.sig0ImpliesMem r pid i ho
        · cases he
      prodLastRmwOrder := fun r jL hL => by
        obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
        exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      r0LastRmwOrder := fun r pidL hL => by
        have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
          dsimp [rs', updRS] at hL; split_ifs at hL; omega; exact hL
        obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
        exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
      flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_iff 2 (by omega) r pid t).mp h)
      sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_iff 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
      gemmVal := fun r j slot pid t h1 => by
        have hne : (gemmAddr T r j slot pid t == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [gemmAddr, symmBufAddr]
        dsimp only; rw [hne]; exact inv.gemmVal r j slot pid t h1
      symmVal := fun r pid t h3 => by
        dsimp only
        by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = t₀
        · obtain ⟨rfl, rfl, rfl⟩ := hm; simp [hg0, hg1]
        · have hne : (symmBufAddr T (peer r) (peer r) pid t == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by
            simp only [beq_eq_false_iff_ne]; intro he
            obtain ⟨hp, _, rfl, rfl⟩ := symmBufAddr_inj he
            exact hm ⟨peer_inj hp, rfl, rfl⟩
          rw [hne]; dsimp [rs', updRS] at h3; rw [if_neg hm] at h3; exact inv.symmVal r pid t h3
      outVal := fun r pid t h => by
        have hne : (outAddr T r pid t == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by simp [outAddr, symmBufAddr]
        dsimp only; rw [hne]; exact inv.outVal r pid t ((hge_iff 23 (by omega) r pid t).mp h)
      frame := fun p hp => by
        have hne : (p == symmBufAddr T (peer r₀) (peer r₀) pid₀ t₀) = false := by
          simp only [beq_eq_false_iff_ne]; intro he; exact hp (.inr (.inr (.inr (.inr (.inr (.inl ⟨peer r₀, peer r₀, pid₀, t₀, he⟩))))))
        dsimp only; rw [hne]; exact inv.frame p hp
      ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
        (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, t₀, rfl, by dsimp [rs', updRS]; simp⟩)))))))
        (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
        (fun r pid t h h0 => (h0 ((hge_iff 2 (by omega) r pid t).mp h)).elim)
        (fun r pid t h3 h0 => by dsimp [rs', updRS] at h3; split_ifs at h3 with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; rfl; exact (h0 h3).elim)
        (fun r pid t h h0 => (h0 ((hge_iff 6 (by omega) r pid t).mp h)).elim)
        (fun r pid h h0 => (h0 ((hge_iff 8 (by omega) r pid _).mp h)).elim)
        (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_iff 12 (by omega) r p _).mp (hall p hne),
          (hge_iff 12 (by omega) r pidL _).mp hL⟩).elim)
        (fun r pid h h0 => (h0 ((hge_iff 18 (by omega) r pid _).mp h)).elim)
        (fun r pid t h h0 => (h0 ((hge_iff 22 (by omega) r pid t).mp h)).elim)
        (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm).elim)
        (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm).elim)
        (fun _ _ _ he => by cases he)
        (fun r pid t he => by
          obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj (Occurrence.segment.inj he).1.symm
          exact ⟨hist_no_r0_of_lt inv.ms (by omega), inv.ms.waitFlagAt r pid t (by omega)⟩)
        (fun _ _ _ he => by cases he) (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun _ _ he => by cases he) (fun _ _ he => by cases he)
        (fun r pid t he => (ringR0Occ_ne_ringR1Occ r₀ pid₀ t₀ r pid t he).elim)
    }⟩
  · by_cases h22 : rs r₀ pid₀ t₀ = 22
    · -- r1Compute: writes outAddr T r₀ pid₀ t₀
      rw [h22] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc; subst hpc
      simp only [ringThrProg, ringR1Seg, mkThreadGlobalSeg, Option.some.injEq] at hrun; subst hrun
      have hprod := inv.flagImpliesProd r₀ pid₀ t₀ (by omega)
      have hg0 := inv.gemmVal r₀ r₀ 0 pid₀ t₀ (by have := hprod r₀; omega)
      have hg1 := inv.gemmVal r₀ r₀ 1 pid₀ t₀ (by have := hprod r₀; omega)
      have hpeer_symm : s.mem.cell (symmBufAddr T r₀ r₀ pid₀ t₀) =
          .of .fp16 (some (vals (peer r₀) r₀ 0 pid₀ t₀ + vals (peer r₀) r₀ 1 pid₀ t₀)) := by
        have ht0_20 := inv.barSync3 r₀ pid₀ t₀ (thr0 hT) (by omega)
        have hpeer_8 := inv.sigImpliesR0 r₀ pid₀ (by omega) pid₀
        have hpeer_4 := inv.barSync1 (peer r₀) pid₀ (thr0 hT) t₀ (by omega)
        simpa [peer_peer] using inv.symmVal (peer r₀) pid₀ t₀ (by omega)
      let rs' := updRS rs r₀ pid₀ t₀ 23
      have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by
        dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; exact le_refl _
      have hge_iff : ∀ k, k ≠ 23 → ∀ r pid t, (k ≤ rs' r pid t ↔ k ≤ rs r pid t) := fun k hne r pid t => by
        dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; rfl
      refine ⟨ps, rs', {
        noPending := inv.noPending
        otherNone := fun a ha => by
          have hne : a ≠ ringThr r₀ pid₀ t₀ := fun e => by subst e; rw [show ringThr r₀ pid₀ t₀ = (PTWho.ring r₀ pid₀ t₀).agent from rfl, ptWho?_agent] at ha; cases ha
          dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
        psBound := inv.psBound
        rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs; omega; exact inv.rsBound r pid t
        nonZeroSkip := fun r pid t ht => by
          dsimp [rs', updRS]; split_ifs with h; omega; exact inv.nonZeroSkip r pid t ht
        prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ t₀)]; exact inv.prodPC r j
        ringPC := fun r pid t => by
          dsimp [rs', updRS]
          by_cases h : r = r₀ ∧ pid = pid₀ ∧ t = t₀
          · obtain ⟨rfl, rfl, rfl⟩ := h; simp [Function.update_self, ringThrProg, ringNext, Next.cursor, ringCursorAt]
          · dsimp only; rw [Function.update_of_ne (fun e => h (ringThr_inj e)), if_neg h]; exact inv.ringPC r pid t
        barCount := fun r pid => by
          change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.segment _ _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
          rw [counterValue_append_seg, barCount_eq inv r pid]
          by_cases h : r = r₀ ∧ pid = pid₀
          · obtain ⟨rfl, rfl⟩ := h
            have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = t₀ then 23 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
            exact (sum_barArr_update_eq (rs r pid) t₀ 23 (by simp [h22, barArrOfStep])).symm.trans (by simp [hf])
          · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun hm => h ⟨hm.1, hm.2.1⟩)]
        barArrTrace := fun r pid t => by
          change barArrivalsIn (s.history ++ [.segment _ _ _]) _ _ _ _ = _
          rw [barArrivalsIn_append_seg, inv.barArrTrace r pid t]
          dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; simp [h22, barArrOfStep]; rfl
        barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_iff 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
        barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_iff 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
        barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_iff 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
        barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_iff 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
        barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_iff 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
        prodState := fun r => by
          have h1 : (cntAddr r == outAddr T r₀ pid₀ t₀) = false := by simp [cntAddr, outAddr]
          have h2' : (flagAddr r == outAddr T r₀ pid₀ t₀) = false := by simp [flagAddr, outAddr]
          dsimp only; rw [h1, h2']; simpa using inv.prodState r
        r0State := fun r => by
          have h1 : (rsCntAddr r (peer r) == outAddr T r₀ pid₀ t₀) = false := by simp [rsCntAddr, outAddr]
          have h2' : (symmSigAddr (peer r) (peer r) == outAddr T r₀ pid₀ t₀) = false := by simp [symmSigAddr, outAddr]
          have h8 : ∀ pid, (8 ≤ rs' r pid (thr0 hT)) ↔ (8 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 8 (by omega) r pid _
          have h12 : ∀ pid, (12 ≤ rs' r pid (thr0 hT)) ↔ (12 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 12 (by omega) r pid _
          have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
              (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [h8]
          dsimp only; rw [h1, h2', hfilt]
          rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
          · exact .inl ⟨hlt, by simpa using hc, by simpa using hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inr (by omega); exact hall pid⟩
          · exact .inr ⟨heq, pL, fun pid hne => (h12 pid).mpr (hoth pid hne), by simpa using hc, by simp only [h12 pL]; simpa using hs⟩
        r1State := fun r => by
          have h1 : (rsCntAddr r r == outAddr T r₀ pid₀ t₀) = false := by simp [rsCntAddr, outAddr]
          have h2' : (symmSigAddr (peer r) r == outAddr T r₀ pid₀ t₀) = false := by simp [symmSigAddr, outAddr]
          have h28 : ∀ pid, (28 ≤ rs' r pid (thr0 hT)) ↔ (28 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 28 (by omega) r pid _
          have h32 : ∀ pid, (32 ≤ rs' r pid (thr0 hT)) ↔ (32 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 32 (by omega) r pid _
          have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
              (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [h28]
          dsimp only; rw [h1, h2', hfilt]
          rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
          · exact .inl ⟨hlt, by simpa using hc, by simpa using hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inl (by omega); exact hall pid⟩
          · exact .inr ⟨heq, pL, fun pid hne => (h32 pid).mpr (hoth pid hne), by simpa using hc, by simp only [h32 pL]; simpa using hs⟩
        sig0ImpliesMem := fun r pid i hi => by
          rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
          · have hne : (symmSigAddr (peer r) (peer r) == outAddr T r₀ pid₀ t₀) = false := by simp [symmSigAddr, outAddr]
            dsimp only; rw [hne]; exact inv.sig0ImpliesMem r pid i ho
          · cases he
        prodLastRmwOrder := fun r jL hL => by
          obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
          exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
        r0LastRmwOrder := fun r pidL hL => by
          have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
            dsimp [rs', updRS] at hL; split_ifs at hL; omega; exact hL
          obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
          exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
        flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_iff 2 (by omega) r pid t).mp h)
        sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_iff 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
        gemmVal := fun r j slot pid t h1 => by
          have hne : (gemmAddr T r j slot pid t == outAddr T r₀ pid₀ t₀) = false := by simp [gemmAddr, outAddr]
          dsimp only; rw [hne]; exact inv.gemmVal r j slot pid t h1
        symmVal := fun r pid t h => by
          have hne : (symmBufAddr T (peer r) (peer r) pid t == outAddr T r₀ pid₀ t₀) = false := by simp [symmBufAddr, outAddr]
          dsimp only; rw [hne]; exact inv.symmVal r pid t ((hge_iff 3 (by omega) r pid t).mp h)
        outVal := fun r pid t h23 => by
          dsimp only
          by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = t₀
          · obtain ⟨rfl, rfl, rfl⟩ := hm; simp [hg0, hg1, hpeer_symm]
          · have hne : (outAddr T r pid t == outAddr T r₀ pid₀ t₀) = false := by
              simp only [beq_eq_false_iff_ne]; intro he; exact hm (outAddr_inj he)
            rw [hne]; dsimp [rs', updRS] at h23; rw [if_neg hm] at h23; exact inv.outVal r pid t h23
        frame := fun p hp => by
          have hne : (p == outAddr T r₀ pid₀ t₀) = false := by
            simp only [beq_eq_false_iff_ne]; intro he; exact hp (.inr (.inr (.inr (.inr (.inr (.inr ⟨r₀, pid₀, t₀, he⟩))))))
          dsimp only; rw [hne]; exact inv.frame p hp
        ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
          (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, t₀, rfl, by dsimp [rs', updRS]; simp⟩))))))))))))))
          (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
          (fun r pid t h h0 => (h0 ((hge_iff 2 (by omega) r pid t).mp h)).elim)
          (fun r pid t h h0 => (h0 ((hge_iff 3 (by omega) r pid t).mp h)).elim)
          (fun r pid t h h0 => (h0 ((hge_iff 6 (by omega) r pid t).mp h)).elim)
          (fun r pid h h0 => (h0 ((hge_iff 8 (by omega) r pid _).mp h)).elim)
          (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_iff 12 (by omega) r p _).mp (hall p hne),
            (hge_iff 12 (by omega) r pidL _).mp hL⟩).elim)
          (fun r pid h h0 => (h0 ((hge_iff 18 (by omega) r pid _).mp h)).elim)
          (fun r pid t h h0 => (h0 ((hge_iff 22 (by omega) r pid t).mp h)).elim)
          (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm).elim)
          (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.segment.inj he).1.symm).elim)
          (fun _ _ _ he => by cases he)
          (fun r pid t he => (ringR0Occ_ne_ringR1Occ r pid t r₀ pid₀ t₀ he.symm).elim)
          (fun _ _ _ he => by cases he) (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun _ _ he => by cases he) (fun _ _ he => by cases he)
          (fun r pid t he => by
            obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj (Occurrence.segment.inj he).1.symm
            exact ⟨hist_no_r1_of_lt inv.ms (by omega), inv.ms.waitFlagAt r pid t (by omega), inv.ms.barWait3At r pid t (by omega)⟩)
      }⟩
    · -- All 17 idle ring ready stages handled uniformly by `ring_idle_seg_step`!
      obtain ⟨p, rfl, hp1, hp2, hk, hcur, hbar, hsk, hnt⟩ := ringCursorAt_idle_props hskip0 hpc h2 h22
      have hseg_eq : (ringThrProg T r₀ pid₀ t₀).segment (.ring p) = thrIdleSeg (ringCta r₀ pid₀) t₀.val := by
        cases p <;> first | exact (hp1 rfl).elim | exact (hp2 rfl).elim | rfl
      rw [hseg_eq] at hrun
      simp only [thrIdleSeg, mkThreadGlobalSeg, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hrun
      have hmem : mem' = s.mem := hrun.symm
      subst hmem
      exact ring_idle_seg_step inv hk (hcur s.mem) hbar hsk hnt (by rw [hseg_eq]; simp [thrIdleSeg, mkThreadGlobalSeg])

/-- Unified helper for firing any of the 5 `barArrEm` stages (`rs ∈ {3, 13, 19, 23, 33}`). -/
private theorem ring_barArr_step {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {nextPC : RingPC}
    (hstep : rs r₀ pid₀ t₀ = 3 ∨ rs r₀ pid₀ t₀ = 13 ∨ rs r₀ pid₀ t₀ = 19 ∨ rs r₀ pid₀ t₀ = 23 ∨ rs r₀ pid₀ t₀ = 33)
    (hcur : some (Cursor.ready (.ring nextPC)) = ringCursorAt T r₀ pid₀ t₀ (rs r₀ pid₀ t₀ + 1)) :
    PTInv T hT persist vals s₀
      { mem := s.mem
        pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (.ring nextPC)))
        history := s.history ++ [.issued (ringThr r₀ pid₀ t₀) (barArrEm r₀ pid₀ t₀)]
        pending := s.pending } := by
  let rs' := updRS rs r₀ pid₀ t₀ (rs r₀ pid₀ t₀ + 1)
  have hinc : barArrOfStep (rs r₀ pid₀ t₀ + 1) = barArrOfStep (rs r₀ pid₀ t₀) + 1 := by
    rcases hstep with h | h | h | h | h <;> simp [h, barArrOfStep]
  have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by
    dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; exact le_refl _
  have hge_iff : ∀ k, rs r₀ pid₀ t₀ + 1 ≠ k → ∀ r pid t, (k ≤ rs' r pid t ↔ k ≤ rs r pid t) := fun k hne r pid t => by
    dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; omega; rfl
  have hnot_other : rs r₀ pid₀ t₀ + 1 ≠ 2 ∧ rs r₀ pid₀ t₀ + 1 ≠ 3 ∧ rs r₀ pid₀ t₀ + 1 ≠ 6 ∧
      rs r₀ pid₀ t₀ + 1 ≠ 8 ∧ rs r₀ pid₀ t₀ + 1 ≠ 12 ∧ rs r₀ pid₀ t₀ + 1 ≠ 16 ∧
      rs r₀ pid₀ t₀ + 1 ≠ 18 ∧ rs r₀ pid₀ t₀ + 1 ≠ 22 ∧ rs r₀ pid₀ t₀ + 1 ≠ 23 ∧
      rs r₀ pid₀ t₀ + 1 ≠ 26 ∧ rs r₀ pid₀ t₀ + 1 ≠ 28 ∧ rs r₀ pid₀ t₀ + 1 ≠ 32 ∧ rs r₀ pid₀ t₀ + 1 ≠ 36 := by
    rcases hstep with h | h | h | h | h <;> omega
  refine ⟨ps, rs', {
    noPending := inv.noPending
    otherNone := fun a ha => by
      have hne : a ≠ ringThr r₀ pid₀ t₀ := fun e => by subst e; rw [show ringThr r₀ pid₀ t₀ = (PTWho.ring r₀ pid₀ t₀).agent from rfl, ptWho?_agent] at ha; cases ha
      dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
    psBound := inv.psBound
    rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; rcases hstep with h | h | h | h | h <;> omega; exact inv.rsBound r pid t
    nonZeroSkip := fun r pid t ht => by
      dsimp [rs', updRS]; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; rcases hstep with h | h | h | h | h <;> omega
      · exact inv.nonZeroSkip r pid t ht
    prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ t₀)]; exact inv.prodPC r j
    ringPC := fun r pid t => by
      dsimp [rs', updRS]
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ t = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := h; rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]; exact hcur
      · dsimp only; rw [Function.update_of_ne (fun e => h (ringThr_inj e)), if_neg h]; exact inv.ringPC r pid t
    barCount := fun r pid => by
      change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
      rw [counterValue_append_issued]
      simp only [barArrEm, Event.bump?, SignalOp.apply]
      by_cases h : r = r₀ ∧ pid = pid₀
      · obtain ⟨rfl, rfl⟩ := h
        rw [if_pos rfl, barCount_eq inv r pid]
        have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = t₀ then rs r pid t₀ + 1 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
        exact (sum_barArr_update (rs r pid) t₀ (rs r pid t₀ + 1) hinc).symm.trans (by simp [hf])
      · rw [if_neg (fun e => h (ctaBar_inj e.symm)), barCount_eq inv r pid]
        refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun hm => h ⟨hm.1, hm.2.1⟩)]
    barArrTrace := fun r pid t => by
      rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
      dsimp [Occurrence.event?, barArrEm, Event.bump?, rs', updRS]
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ t = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := h; simp [hinc]
      · have hne : ringThr r₀ pid₀ t₀ ≠ ringThr r pid t := fun e => h (by obtain ⟨r1, r2, r3⟩ := ringThr_inj e; exact ⟨r1.symm, r2.symm, r3.symm⟩)
        simp [hne, h]
    barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_iff 6 hnot_other.2.2.1 r pid t₁).mp h)) (hrs_ge r pid t₂)
    barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_iff 16 hnot_other.2.2.2.2.2.1 r pid t₁).mp h)) (hrs_ge r pid t₂)
    barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_iff 22 hnot_other.2.2.2.2.2.2.2.1 r pid t₁).mp h)) (hrs_ge r pid t₂)
    barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_iff 26 hnot_other.2.2.2.2.2.2.2.2.2.1 r pid t₁).mp h)) (hrs_ge r pid t₂)
    barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_iff 36 hnot_other.2.2.2.2.2.2.2.2.2.2.2.2 r pid t₁).mp h)) (hrs_ge r pid t₂)
    prodState := inv.prodState
    r0State := fun r => by
      have h8 : ∀ pid, (8 ≤ rs' r pid (thr0 hT)) ↔ (8 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 8 hnot_other.2.2.2.1 r pid _
      have h12 : ∀ pid, (12 ≤ rs' r pid (thr0 hT)) ↔ (12 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 12 hnot_other.2.2.2.2.1 r pid _
      have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
          (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [h8]
      dsimp only; rw [hfilt]
      rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
      · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; rcases hstep with h | h | h | h | h <;> omega; exact hall pid⟩
      · exact .inr ⟨heq, pL, fun pid hne => (h12 pid).mpr (hoth pid hne), hc, by simp only [h12 pL]; exact hs⟩
    r1State := fun r => by
      have h28 : ∀ pid, (28 ≤ rs' r pid (thr0 hT)) ↔ (28 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 28 hnot_other.2.2.2.2.2.2.2.2.2.2.1 r pid _
      have h32 : ∀ pid, (32 ≤ rs' r pid (thr0 hT)) ↔ (32 ≤ rs r pid (thr0 hT)) := fun pid => hge_iff 32 hnot_other.2.2.2.2.2.2.2.2.2.2.2.1 r pid _
      have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
          (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [h28]
      dsimp only; rw [hfilt]
      rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
      · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs with h; obtain ⟨rfl, rfl, rfl⟩ := h; rcases hstep with h | h | h | h | h <;> omega; exact hall pid⟩
      · exact .inr ⟨heq, pL, fun pid hne => (h32 pid).mpr (hoth pid hne), hc, by simp only [h32 pL]; exact hs⟩
    sig0ImpliesMem := fun r pid i hi => by
      rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
      · exact inv.sig0ImpliesMem r pid i ho
      · simp [sigSetEm, barArrEm] at he
    prodLastRmwOrder := fun r jL hL => by
      obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
      exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
    r0LastRmwOrder := fun r pidL hL => by
      have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
        dsimp [rs', updRS] at hL; split_ifs at hL with h; obtain ⟨rfl, rfl, rfl⟩ := h; rcases hstep with h | h | h | h | h <;> omega; exact hL
      obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
      exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
    flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_iff 2 hnot_other.1 r pid t).mp h)
    sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_iff 18 hnot_other.2.2.2.2.2.2.1 r pid _).mp h) pid') (hrs_ge _ _ _)
    gemmVal := inv.gemmVal
    symmVal := fun r pid t h => inv.symmVal r pid t ((hge_iff 3 hnot_other.2.1 r pid t).mp h)
    outVal := fun r pid t h => inv.outVal r pid t ((hge_iff 23 hnot_other.2.2.2.2.2.2.2.2.1 r pid t).mp h)
    frame := inv.frame
    ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
      (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, t₀, rfl, by dsimp [rs', updRS]; simp; rcases hstep with h | h | h | h | h <;> omega⟩))))))))
      (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
      (fun r pid t h h0 => (h0 ((hge_iff 2 hnot_other.1 r pid t).mp h)).elim)
      (fun r pid t h h0 => (h0 ((hge_iff 3 hnot_other.2.1 r pid t).mp h)).elim)
      (fun r pid t h h0 => (h0 ((hge_iff 6 hnot_other.2.2.1 r pid t).mp h)).elim)
      (fun r pid h h0 => (h0 ((hge_iff 8 hnot_other.2.2.2.1 r pid _).mp h)).elim)
      (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_iff 12 hnot_other.2.2.2.2.1 r p _).mp (hall p hne),
        (hge_iff 12 hnot_other.2.2.2.2.1 r pidL _).mp hL⟩).elim)
      (fun r pid h h0 => (h0 ((hge_iff 18 hnot_other.2.2.2.2.2.2.1 r pid _).mp h)).elim)
      (fun r pid t h h0 => (h0 ((hge_iff 22 hnot_other.2.2.2.2.2.2.2.1 r pid t).mp h)).elim)
      (fun _ _ he => by cases he)
      (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
      (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
      (fun _ _ he => by cases he)
      (fun _ _ _ he => by simp [barArrEm, waitFlagEm] at he)
      (fun _ _ _ he => by cases he)
      (fun r pid t he => by
        obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj (Occurrence.issued.inj he).1.symm
        exact inv.ms.r0At r pid t (by rcases hstep with h | h | h | h | h <;> omega))
      (fun _ _ he => by simp [barArrEm, rsCntRmwEm] at he)
      (fun _ _ he => by simp [barArrEm, sigSetEm] at he)
      (fun _ _ he => by simp [barArrEm, waitSigEm] at he)
      (fun r pid he h3 => by
        obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj (Occurrence.issued.inj he).1.symm
        have hlen : (s.history ++ [Occurrence.issued (ringThr r pid (thr0 hT)) (barArrEm r pid (thr0 hT))]).length = s.history.length + 1 := by simp
        rw [← hlen, barArrivalsIn_append_full, inv.barArrTrace] at h3
        simp only [Occurrence.event?, barArrEm, Event.bump?, and_self, ↓reduceIte] at h3
        have hge18 : 18 ≤ rs r pid (thr0 hT) := by rcases hstep with h | h | h | h | h <;> simp [h, barArrOfStep] at h3 ⊢
        exact inv.ms.waitSigAt r pid hge18)
      (fun _ _ _ he => by cases he)
  }⟩

/-- Unified helper for firing any of the 5 `barWaitEm k` stages (`rs ∈ {5, 15, 21, 25, 35}`). -/
private theorem ring_barWait_step {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {kRound newSt : Nat} {nextPC : PTPC}
    (hcases :
      (kRound = 1 ∧ rs r₀ pid₀ t₀ = 5 ∧ newSt = (if t₀.val == 0 then 6 else 12)) ∨
      (kRound = 2 ∧ rs r₀ pid₀ t₀ = 15 ∧ newSt = (if t₀.val == 0 then 16 else 18)) ∨
      (kRound = 3 ∧ rs r₀ pid₀ t₀ = 21 ∧ newSt = 22) ∨
      (kRound = 4 ∧ rs r₀ pid₀ t₀ = 25 ∧ newSt = (if t₀.val == 0 then 26 else 32)) ∨
      (kRound = 5 ∧ rs r₀ pid₀ t₀ = 35 ∧ newSt = 36))
    (hcur : some (Cursor.ready nextPC) = ringCursorAt T r₀ pid₀ t₀ newSt)
    (hheld : kRound * T ≤ Counter.value (fun _ => 0) s.trace (ctaBar r₀ pid₀)) :
    PTInv T hT persist vals s₀
      { mem := s.mem
        pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready nextPC))
        history := s.history ++ [.issued (ringThr r₀ pid₀ t₀) (barWaitEm T r₀ pid₀ t₀ kRound)]
        pending := s.pending } := by
  let rs' := updRS rs r₀ pid₀ t₀ newSt
  rw [inv.barCount r₀ pid₀] at hheld
  have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by
    dsimp [rs', updRS]; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h
      rcases hcases with ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ <;>
        (subst h2; try split_ifs) <;> omega
    · exact le_refl _
  have hbarEq : barArrOfStep newSt = barArrOfStep (rs r₀ pid₀ t₀) := by
    rcases hcases with ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ <;>
      (rw [h1, h2]; try split_ifs) <;> rfl
  have hk_bd : 1 ≤ kRound ∧ kRound ≤ 5 := by
    rcases hcases with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega
  -- Key: if `t₀.val = 0`, `newSt` NEVER jumps across `8, 12, 18, 28, 32`!
  have ht0_no_jump : ∀ r pid,
      (8 ≤ rs' r pid (thr0 hT) ↔ 8 ≤ rs r pid (thr0 hT)) ∧
      (12 ≤ rs' r pid (thr0 hT) ↔ 12 ≤ rs r pid (thr0 hT)) ∧
      (18 ≤ rs' r pid (thr0 hT) ↔ 18 ≤ rs r pid (thr0 hT)) ∧
      (28 ≤ rs' r pid (thr0 hT) ↔ 28 ≤ rs r pid (thr0 hT)) ∧
      (32 ≤ rs' r pid (thr0 hT) ↔ 32 ≤ rs r pid (thr0 hT)) := by
    intro r pid; dsimp [rs', updRS]
    split_ifs with h
    · obtain ⟨rfl, rfl, htz⟩ := h
      have hz : t₀.val = 0 := congrArg Fin.val htz.symm
      have ht0 : t₀ = thr0 hT := htz.symm
      rw [← ht0]
      rcases hcases with ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ <;>
        (rw [h1, h2]; simp [hz])
    · exact ⟨Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl⟩
  have hge2_iff : ∀ r pid t, 2 ≤ rs' r pid t ↔ 2 ≤ rs r pid t := fun r pid t => by
    dsimp [rs', updRS]; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h
      rcases hcases with ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ <;>
        (rw [h1, h2]; try split_ifs) <;> omega
    · rfl
  have hge3_iff : ∀ r pid t, 3 ≤ rs' r pid t ↔ 3 ≤ rs r pid t := fun r pid t => by
    dsimp [rs', updRS]; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h
      rcases hcases with ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ <;>
        (rw [h1, h2]; try split_ifs) <;> omega
    · rfl
  have hge23_iff : ∀ r pid t, 23 ≤ rs' r pid t ↔ 23 ≤ rs r pid t := fun r pid t => by
    dsimp [rs', updRS]; split_ifs with h
    · obtain ⟨rfl, rfl, rfl⟩ := h
      rcases hcases with ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ <;>
        (rw [h1, h2]; try split_ifs) <;> omega
    · rfl
  refine ⟨ps, rs', {
    noPending := inv.noPending
    otherNone := fun a ha => by
      have hne : a ≠ ringThr r₀ pid₀ t₀ := fun e => by subst e; rw [show ringThr r₀ pid₀ t₀ = (PTWho.ring r₀ pid₀ t₀).agent from rfl, ptWho?_agent] at ha; cases ha
      dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
    psBound := inv.psBound
    rsBound := fun r pid t => by
      dsimp [rs', updRS]; split_ifs with h
      · rcases hcases with ⟨_, _, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩ <;> (rw [h2]; try split_ifs) <;> omega
      · exact inv.rsBound r pid t
    nonZeroSkip := fun r pid t ht => by
      dsimp [rs', updRS]; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h
        have hnz : (t.val == 0) = false := beq_false_of_ne ht
        rcases hcases with ⟨_, _, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩ | ⟨_, _, h2⟩ <;> (rw [h2]; simp [hnz])
      · exact inv.nonZeroSkip r pid t ht
    prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ t₀)]; exact inv.prodPC r j
    ringPC := fun r pid t => by
      dsimp [rs', updRS]
      by_cases h : r = r₀ ∧ pid = pid₀ ∧ t = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := h; rw [Function.update_self, if_pos ⟨rfl, rfl, rfl⟩]; exact hcur
      · dsimp only; rw [Function.update_of_ne (fun e => h (ringThr_inj e)), if_neg h]; exact inv.ringPC r pid t
    barCount := fun r pid => by
      change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
      rw [counterValue_append_issued]; simp only [barWaitEm, Event.bump?]
      rw [barCount_eq inv r pid]
      by_cases h : r = r₀ ∧ pid = pid₀
      · obtain ⟨rfl, rfl⟩ := h
        have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = t₀ then newSt else rs r pid t := by funext t; dsimp [rs', updRS]; simp
        exact (sum_barArr_update_eq (rs r pid) t₀ newSt hbarEq).symm.trans (by simp [hf])
      · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun hm => h ⟨hm.1, hm.2.1⟩)]
    barArrTrace := fun r pid t => by
      rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
      simp only [Occurrence.event?, barWaitEm, Event.bump?, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
      dsimp [rs', updRS]; split_ifs with h
      · obtain ⟨rfl, rfl, rfl⟩ := h; exact hbarEq.symm
      · rfl
    barSync1 := fun r pid t₁ t₂ h => by
      by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t₁ = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := hm
        rcases hcases with ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩
        · exact le_trans (bar_all_arrived_1 hheld (inv.barSync1 r pid) t₂) (hrs_ge r pid t₂)
        all_goals exact le_trans (inv.barSync1 r pid t₁ t₂ (by omega)) (hrs_ge r pid t₂)
      · dsimp [rs', updRS] at h; rw [if_neg hm] at h; exact le_trans (inv.barSync1 r pid t₁ t₂ h) (hrs_ge r pid t₂)
    barSync2 := fun r pid t₁ t₂ h => by
      by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t₁ = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := hm
        rcases hcases with ⟨rfl, h1, h2⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; split_ifs at h <;> omega
        · exact le_trans (bar_all_arrived_2 hheld (inv.barSync2 r pid) t₂) (hrs_ge r pid t₂)
        all_goals exact le_trans (inv.barSync2 r pid t₁ t₂ (by omega)) (hrs_ge r pid t₂)
      · dsimp [rs', updRS] at h; rw [if_neg hm] at h; exact le_trans (inv.barSync2 r pid t₁ t₂ h) (hrs_ge r pid t₂)
    barSync3 := fun r pid t₁ t₂ h => by
      by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t₁ = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := hm
        rcases hcases with ⟨rfl, h1, h2⟩ | ⟨rfl, h1, h2⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; split_ifs at h <;> omega
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; split_ifs at h <;> omega
        · exact le_trans (bar_all_arrived_3 hheld (inv.barSync3 r pid) t₂) (hrs_ge r pid t₂)
        all_goals exact le_trans (inv.barSync3 r pid t₁ t₂ (by omega)) (hrs_ge r pid t₂)
      · dsimp [rs', updRS] at h; rw [if_neg hm] at h; exact le_trans (inv.barSync3 r pid t₁ t₂ h) (hrs_ge r pid t₂)
    barSync4 := fun r pid t₁ t₂ h => by
      by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t₁ = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := hm
        rcases hcases with ⟨rfl, h1, h2⟩ | ⟨rfl, h1, h2⟩ | ⟨rfl, h1, h2⟩ | ⟨rfl, h1, _⟩ | ⟨rfl, h1, _⟩
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; split_ifs at h <;> omega
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; split_ifs at h <;> omega
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; omega
        · exact le_trans (bar_all_arrived_4 hheld (inv.barSync4 r pid) t₂) (hrs_ge r pid t₂)
        · exact le_trans (inv.barSync4 r pid t₁ t₂ (by omega)) (hrs_ge r pid t₂)
      · dsimp [rs', updRS] at h; rw [if_neg hm] at h; exact le_trans (inv.barSync4 r pid t₁ t₂ h) (hrs_ge r pid t₂)
    barSync5 := fun r pid t₁ t₂ h => by
      by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t₁ = t₀
      · obtain ⟨rfl, rfl, rfl⟩ := hm
        rcases hcases with ⟨rfl, h1, h2⟩ | ⟨rfl, h1, h2⟩ | ⟨rfl, h1, h2⟩ | ⟨rfl, h1, h2⟩ | ⟨rfl, h1, _⟩
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; split_ifs at h <;> omega
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; split_ifs at h <;> omega
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; omega
        · dsimp [rs', updRS] at h; rw [if_pos ⟨rfl, rfl, rfl⟩, h2] at h; split_ifs at h <;> omega
        · exact le_trans (bar_all_arrived_5 hheld t₂) (hrs_ge r pid t₂)
      · dsimp [rs', updRS] at h; rw [if_neg hm] at h; exact le_trans (inv.barSync5 r pid t₁ t₂ h) (hrs_ge r pid t₂)
    prodState := inv.prodState
    r0State := fun r => by
      have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
          (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [(ht0_no_jump r pid).1]
      dsimp only; rw [hfilt]
      rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
      · refine .inl ⟨hlt, hc, hs, fun pid => ?_⟩
        dsimp [rs', updRS]; split_ifs with h
        · obtain ⟨rfl, rfl, htz⟩ := h
          have hz : t₀.val = 0 := congrArg Fin.val htz.symm
          rcases hcases with ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ <;>
            (rw [h2]; simp [hz])
        · exact hall pid
      · exact .inr ⟨heq, pL, fun pid hne => (ht0_no_jump r pid).2.1.mpr (hoth pid hne), hc,
          by simp only [(ht0_no_jump r pL).2.1]; exact hs⟩
    r1State := fun r => by
      have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
          (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [(ht0_no_jump r pid).2.2.2.1]
      dsimp only; rw [hfilt]
      rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
      · refine .inl ⟨hlt, hc, hs, fun pid => ?_⟩
        dsimp [rs', updRS]; split_ifs with h
        · obtain ⟨rfl, rfl, htz⟩ := h
          have hz : t₀.val = 0 := congrArg Fin.val htz.symm
          rcases hcases with ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ | ⟨_, h1, h2⟩ <;>
            (rw [h2]; simp [hz])
        · exact hall pid
      · exact .inr ⟨heq, pL, fun pid hne => (ht0_no_jump r pid).2.2.2.2.mpr (hoth pid hne), hc,
          by simp only [(ht0_no_jump r pL).2.2.2.2]; exact hs⟩
    sig0ImpliesMem := fun r pid i hi => by
      rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
      · exact inv.sig0ImpliesMem r pid i ho
      · simp [sigSetEm, barWaitEm] at he
    prodLastRmwOrder := fun r jL hL => by
      obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
      exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
    r0LastRmwOrder := fun r pidL hL => by
      have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
        have h8 := (ht0_no_jump r pidL).1.mp hL.1
        have h12 : ¬ (12 ≤ rs r pidL (thr0 hT)) := by
          intro h12'; have := (ht0_no_jump r pidL).2.1.mpr h12'; omega
        omega
      obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
      exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
    flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge2_iff r pid t).mp h)
    sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((ht0_no_jump r pid).2.2.1.mp h) pid') (hrs_ge _ _ _)
    gemmVal := inv.gemmVal
    symmVal := fun r pid t h => inv.symmVal r pid t ((hge3_iff r pid t).mp h)
    outVal := fun r pid t h => inv.outVal r pid t ((hge23_iff r pid t).mp h)
    frame := inv.frame
    ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
      (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, t₀, kRound, rfl, hk_bd.1, hk_bd.2⟩)))))))))
      (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
      (fun r pid t h h0 => (h0 ((hge2_iff r pid t).mp h)).elim)
      (fun r pid t h h0 => (h0 ((hge3_iff r pid t).mp h)).elim)
      (fun r pid t h6 h0 => by
        dsimp [rs', updRS] at h6; split_ifs at h6 with hm
        · obtain ⟨rfl, rfl, rfl⟩ := hm
          rcases hcases with ⟨rfl, _, _⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩
          · rfl
          all_goals exact (h0 (by omega)).elim
        · exact (h0 h6).elim)
      (fun r pid h h0 => (h0 ((ht0_no_jump r pid).1.mp h)).elim)
      (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (ht0_no_jump r p).2.1.mp (hall p hne),
        (ht0_no_jump r pidL).2.1.mp hL⟩).elim)
      (fun r pid h h0 => (h0 ((ht0_no_jump r pid).2.2.1.mp h)).elim)
      (fun r pid t h22 h0 => by
        dsimp [rs', updRS] at h22; split_ifs at h22 with hm
        · obtain ⟨rfl, rfl, rfl⟩ := hm
          rcases hcases with ⟨_, _, h2⟩ | ⟨_, _, h2⟩ | ⟨rfl, _, _⟩ | ⟨_, h1, _⟩ | ⟨_, h1, _⟩
          · rw [h2] at h22; split_ifs at h22 <;> omega
          · rw [h2] at h22; split_ifs at h22 <;> omega
          · rfl
          all_goals exact (h0 (by omega)).elim
        · exact (h0 h22).elim)
      (fun _ _ he => by cases he)
      (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
      (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
      (fun _ _ he => by cases he)
      (fun _ _ _ he => by simp [barWaitEm, waitFlagEm] at he)
      (fun _ _ _ he => by cases he)
      (fun _ _ _ he => by simp [barWaitEm, barArrEm] at he)
      (fun _ _ he => by simp [barWaitEm, rsCntRmwEm] at he)
      (fun _ _ he => by simp [barWaitEm, sigSetEm] at he)
      (fun _ _ he => by simp [barWaitEm, waitSigEm] at he)
      (fun _ _ he => by simp [barWaitEm, barArrEm] at he)
      (fun _ _ _ he => by cases he)
  }⟩

private theorem ringCursorAt_waiting_cases {T : Nat} {r pid : Fin 2} {t : Fin T} {n : Nat}
    {h : Emission} {tl : List Emission} {k : List (Option MemCell) → PTPC}
    (heq : some (Cursor.waiting h tl k) = ringCursorAt T r pid t n) :
    n = 1 ∨ n = 3 ∨ n = 5 ∨ n = 7 ∨ n = 9 ∨ n = 11 ∨ n = 13 ∨ n = 15 ∨ n = 17 ∨
    n = 19 ∨ n = 21 ∨ n = 23 ∨ n = 25 ∨ n = 27 ∨ n = 29 ∨ n = 31 ∨ n = 33 ∨ n = 35 := by
  match n with
  | 1 => exact .inl rfl
  | 3 => exact .inr (.inl rfl)
  | 5 => exact .inr (.inr (.inl rfl))
  | 7 => exact .inr (.inr (.inr (.inl rfl)))
  | 9 => exact or_r (.inr (.inr (.inr (.inl rfl))))
  | 11 => exact .inr (.inr (.inr (.inr (.inr (.inl rfl)))))
  | 13 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))
  | 15 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))
  | 17 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))
  | 19 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))))
  | 21 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))))
  | 23 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))))))
  | 25 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))))))
  | 27 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))))))))
  | 29 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))))))))
  | 31 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))))))))))
  | 33 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))))))))))
  | 35 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr rfl))))))))))))))))
  | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 | 34 | 36 | _ + 37 =>
    simp [ringCursorAt] at heq

private theorem ring_fire_barArr_helper {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {nextPC : RingPC} {final : Machine} {vs : List (Option MemCell)}
    (hstep : rs r₀ pid₀ t₀ = 3 ∨ rs r₀ pid₀ t₀ = 13 ∨ rs r₀ pid₀ t₀ = 19 ∨ rs r₀ pid₀ t₀ = 23 ∨ rs r₀ pid₀ t₀ = 33)
    (hcur : some (Cursor.ready (.ring nextPC)) = ringCursorAt T r₀ pid₀ t₀ (rs r₀ pid₀ t₀ + 1))
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [barArrEm r₀ pid₀ t₀] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (.ring nextPC))),
        history := final.history, pending := final.pending } := by
  cases events with
  | cons _ _ _ fstep rest =>
    cases rest with
    | nil =>
      cases fstep with
      | bump _ _ old hcnt =>
        have hmem : bumpMem (ringPTLaunch T persist reach w vals).cells s.mem ⟨ctaBar r₀ pid₀, .add, 1, .atomic .cta .release⟩ old = s.mem := rfl
        change PTInv T hT persist vals s₀ { mem := _, pc := _, history := _, pending := _ }
        rw [hmem]
        exact ring_barArr_step inv hstep hcur

private theorem ring_fire_barWait_helper {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {kRound newSt : Nat} {nextPC : PTPC} {final : Machine} {vs : List (Option MemCell)}
    (hcases :
      (kRound = 1 ∧ rs r₀ pid₀ t₀ = 5 ∧ newSt = (if t₀.val == 0 then 6 else 12)) ∨
      (kRound = 2 ∧ rs r₀ pid₀ t₀ = 15 ∧ newSt = (if t₀.val == 0 then 16 else 18)) ∨
      (kRound = 3 ∧ rs r₀ pid₀ t₀ = 21 ∧ newSt = 22) ∨
      (kRound = 4 ∧ rs r₀ pid₀ t₀ = 25 ∧ newSt = (if t₀.val == 0 then 26 else 32)) ∨
      (kRound = 5 ∧ rs r₀ pid₀ t₀ = 35 ∧ newSt = 36))
    (hcur : some (Cursor.ready nextPC) = ringCursorAt T r₀ pid₀ t₀ newSt)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [barWaitEm T r₀ pid₀ t₀ kRound] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready nextPC)),
        history := final.history, pending := final.pending } := by
  cases events with
  | cons _ _ _ fstep rest =>
    cases rest with
    | nil =>
      cases fstep with
      | wait _ _ _ _ _ actual hcnt hhold =>
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by
          funext c; cases c <;> rfl
        simp only [Machine.count?, ctaBar, hinit0, Option.some.injEq] at hcnt; subst hcnt
        simp only [Cmp.holds] at hhold
        exact ring_barWait_step inv hcases hcur hhold

private theorem ring_fire_waitFlag {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {final : Machine} {vs : List (Option MemCell)}
    (hval : rs r₀ pid₀ t₀ = 1)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [waitFlagEm r₀ pid₀ t₀] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (.ring .r0Compute))),
        history := final.history, pending := final.pending } := by
  cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | wait _ _ _ _ _ actual hcnt hhold =>
          simp only [Cmp.holds] at hhold; subst hhold
          change (s.mem.cell (flagAddr r₀)).readAs .nat = some 1 at hcnt
          -- From prodState r₀, flagAddr r₀ = 1 forces arrived = 2 and flagSetAt!
          have hprod2 : (∀ j, 2 ≤ ps r₀ j) ∧ ∃ jL, ps r₀ jL = 4 ∨ ps r₀ jL = 7 := by
            rcases inv.prodState r₀ with ⟨_, _, hflg, _⟩ | ⟨heq, jL, hjL, _, _, hflg⟩
            · rw [hflg] at hcnt; simp at hcnt
            · have hall := card_fin2_filter_eq_two.mp heq
              have h4 : 4 ≤ ps r₀ jL := by
                by_contra hlt4; rw [if_neg hlt4] at hflg; rw [hflg] at hcnt; simp at hcnt
              exact ⟨fun j => by fin_cases j <;> [exact hall.1; exact hall.2], jL, by rcases hjL with h | h | h | h <;> omega⟩
          let rs' := updRS rs r₀ pid₀ t₀ 2
          have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by
            dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; exact le_refl _
          have hge_iff : ∀ m, m ≠ 2 → ∀ r pid t, (m ≤ rs' r pid t ↔ m ≤ rs r pid t) := fun m hne r pid t => by
            dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; rfl
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ ringThr r₀ pid₀ t₀ := fun e => by subst e; rw [show ringThr r₀ pid₀ t₀ = (PTWho.ring r₀ pid₀ t₀).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := inv.psBound
            rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs; omega; exact inv.rsBound r pid t
            nonZeroSkip := fun r pid t ht => by dsimp [rs', updRS]; split_ifs; omega; exact inv.nonZeroSkip r pid t ht
            prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ t₀)]; exact inv.prodPC r j
            ringPC := fun r pid t => by
              dsimp [rs', updRS]
              by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = t₀
              · obtain ⟨rfl, rfl, rfl⟩ := hm; simp [Function.update_self, ringCursorAt]
              · dsimp only; rw [Function.update_of_ne (fun e => hm (ringThr_inj e)), if_neg hm]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp only [waitFlagEm, Event.bump?]
              rw [barCount_eq inv r pid]
              by_cases hm : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = t₀ then 2 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
                exact (sum_barArr_update_eq (rs r pid) t₀ 2 (by simp [hval, barArrOfStep])).symm.trans (by simp [hf])
              · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun h' => hm ⟨h'.1, h'.2.1⟩)]
            barArrTrace := fun r pid t => by
              rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
              simp only [Occurrence.event?, waitFlagEm, Event.bump?, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
              dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [hval, barArrOfStep]; rfl
            barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_iff 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_iff 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_iff 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_iff 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_iff 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            prodState := inv.prodState
            r0State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_iff 8 (by omega)]
              dsimp only; rw [hfilt]
              rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inl (by omega); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_iff 12 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_iff 12 (by omega)]; exact hs⟩
            r1State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_iff 28 (by omega)]
              dsimp only; rw [hfilt]
              rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inl (by omega); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_iff 32 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_iff 32 (by omega)]; exact hs⟩
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
              · exact inv.sig0ImpliesMem r pid i ho
              · simp [sigSetEm, waitFlagEm] at he
            prodLastRmwOrder := fun r jL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
                dsimp [rs', updRS] at hL; split_ifs at hL; omega; exact hL
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h j => by
              dsimp [rs', updRS] at h; split_ifs at h with hm
              · obtain ⟨rfl, rfl, rfl⟩ := hm; exact hprod2.1 j
              · exact inv.flagImpliesProd r pid t h j
            sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_iff 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
            gemmVal := inv.gemmVal
            symmVal := fun r pid t h => inv.symmVal r pid t ((hge_iff 3 (by omega) r pid t).mp h)
            outVal := fun r pid t h => inv.outVal r pid t ((hge_iff 23 (by omega) r pid t).mp h)
            frame := inv.frame
            ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
              (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, t₀, rfl, by dsimp [rs', updRS]; simp⟩))))))
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
              (fun r pid t h2 h0 => by dsimp [rs', updRS] at h2; split_ifs at h2 with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; rfl; exact (h0 h2).elim)
              (fun r pid t h h0 => (h0 ((hge_iff 3 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_iff 6 (by omega) r pid t).mp h)).elim)
              (fun r pid h h0 => (h0 ((hge_iff 8 (by omega) r pid _).mp h)).elim)
              (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_iff 12 (by omega) r p _).mp (hall p hne),
                (hge_iff 12 (by omega) r pidL _).mp hL⟩).elim)
              (fun r pid h h0 => (h0 ((hge_iff 18 (by omega) r pid _).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_iff 22 (by omega) r pid t).mp h)).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => by cases he)
              (fun r pid t he => by
                obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj (Occurrence.issued.inj he).1.symm
                obtain ⟨jL, hjL⟩ := hprod2.2
                obtain ⟨k, hk⟩ := inv.ms.flagSetAt r jL hjL
                exact ⟨jL, k, hk⟩)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => by simp [waitFlagEm, barArrEm] at he)
              (fun _ _ he => by simp [waitFlagEm, rsCntRmwEm] at he)
              (fun _ _ he => by simp [waitFlagEm, sigSetEm] at he)
              (fun _ _ he => by simp [waitFlagEm, waitSigEm] at he)
              (fun _ _ he => by simp [waitFlagEm, barArrEm] at he)
              (fun _ _ _ he => by cases he)
          }⟩
private theorem ring_fire_r0RsRmw {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {final : Machine} {vs : List (Option MemCell)}
    (hval : rs r₀ pid₀ t₀ = 7)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [rsCntRmwEm r₀ pid₀ t₀ (peer r₀)] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (r0RsCont vs))),
        history := final.history, pending := final.pending } := by
  have hskip0 := inv.nonZeroSkip r₀ pid₀ t₀
  have ht0 : t₀ = (thr0 hT) := Fin.ext (by by_contra hnz; have := (hskip0 hnz).1; omega)
  subst ht0
  cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | bump _ _ old hcount =>
          have hold : old = (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r₀ pid (thr0 hT)).card ∧
              old < 2 ∧ s.mem.cell (symmSigAddr (peer r₀) (peer r₀)) = .of .nat 0 ∧
              (∀ pid, rs r₀ pid (thr0 hT) ≤ 7 ∨ 12 ≤ rs r₀ pid (thr0 hT)) := by
            rcases inv.r0State r₀ with ⟨hlt, hcnt, hsig, hall⟩ | ⟨heq, pL, hoth, _, _⟩
            · have hc0 := hcount rfl
              change (s.mem.cell (rsCntAddr r₀ (peer r₀))).readAs .nat = some old at hc0
              rw [hcnt] at hc0; simp only [MemCell.readAs_of_same, Option.some.injEq] at hc0
              exact ⟨hc0.symm, hc0 ▸ hlt, hsig, hall⟩
            · exfalso
              have hall := card_fin2_filter_eq_two.mp heq
              by_cases hp : pid₀ = 0
              · subst hp; have := hall.1; omega
              · have : pid₀ = 1 := by fin_cases pid₀; exact (hp rfl).elim; rfl
                subst this; have := hall.2; omega
          have hmem_cnt : (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (rsCntAddr r₀ (peer r₀)), .add, 1, .atomic .sys .acqRel⟩ old).cell (rsCntAddr r₀ (peer r₀)) = .of .nat (old + 1) := by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_same, SignalOp.apply]
          have hmem_ne : ∀ p, p ≠ rsCntAddr r₀ (peer r₀) → (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (rsCntAddr r₀ (peer r₀)), .add, 1, .atomic .sys .acqRel⟩ old).cell p = s.mem.cell p := fun p hp => by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_other _ _ _ _ hp]
          have hnext_val : r0RsCont [some (.of .nat old)] = if old = 1 then .ring .r0Fence else .ring .r0Bar2Arr := by
            have : old = 0 ∨ old = 1 := by omega
            rcases this with rfl | rfl <;> rfl
          let newSt : Nat := if old = 1 then 8 else 12
          let rs' := updRS rs r₀ pid₀ (thr0 hT) newSt
          have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by
            dsimp [rs', updRS, newSt]; split_ifs with hm <;> (try obtain ⟨rfl, rfl, rfl⟩ := hm) <;> omega
          have hbarEq : barArrOfStep newSt = barArrOfStep 7 := by dsimp [newSt]; split_ifs <;> rfl
          have hcard : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r₀ pid (thr0 hT)).card = old + 1 := by
            rw [hold.1]
            exact card_fin2_add_one (a := pid₀) (by omega) (by dsimp [rs', updRS, newSt]; split_ifs <;> omega)
              (fun pid hne => by dsimp [rs', updRS]; rw [if_neg (fun hm => hne hm.2.1)])
          have hge_ne : ∀ m, (m ≠ 8 ∧ m ≠ 9 ∧ m ≠ 10 ∧ m ≠ 11 ∧ m ≠ 12) → ∀ r pid t, (m ≤ rs' r pid t ↔ m ≤ rs r pid t) := fun m hm r pid t => by
            dsimp [rs', updRS, newSt]; split_ifs with h <;> (try obtain ⟨rfl, rfl, rfl⟩ := h) <;> omega
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ ringThr r₀ pid₀ (thr0 hT) := fun e => by subst e; rw [show ringThr r₀ pid₀ (thr0 hT) = (PTWho.ring r₀ pid₀ (thr0 hT)).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := inv.psBound
            rsBound := fun r pid t => by dsimp [rs', updRS, newSt]; split_ifs <;> (try omega); exact inv.rsBound r pid t
            nonZeroSkip := fun r pid t ht => by
              dsimp [rs', updRS]; rw [if_neg (fun hm => ht (congrArg Fin.val hm.2.2))]; exact inv.nonZeroSkip r pid t ht
            prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ _)]; exact inv.prodPC r j
            ringPC := fun r pid t => by
              dsimp [rs', updRS, newSt]
              by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = (thr0 hT)
              · obtain ⟨rfl, rfl, rfl⟩ := hm
                rw [Function.update_self, hnext_val]; simp only [true_and, ↓reduceIte]; split_ifs <;> rfl
              · dsimp only; rw [Function.update_of_ne (fun e => hm (ringThr_inj e)), if_neg hm]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp only [rsCntRmwEm, Event.bump?]
              rw [if_neg (by simp [ctaBar]), barCount_eq inv r pid]
              by_cases hm : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = (thr0 hT) then newSt else rs r pid t := by funext t; dsimp [rs', updRS]; simp
                exact (sum_barArr_update_eq (rs r pid) (thr0 hT) newSt (by rw [hval]; exact hbarEq)).symm.trans (by simp [hf])
              · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun h' => hm ⟨h'.1, h'.2.1⟩)]
            barArrTrace := fun r pid t => by
              rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
              simp only [Occurrence.event?, rsCntRmwEm, Event.bump?, ctaBar, Option.some.injEq, Bump.mk.injEq,
                reduceCtorEq, false_and, and_false, ↓reduceIte, Nat.add_zero]
              dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; rw [hval]; exact hbarEq.symm; rfl
            barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_ne 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_ne 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_ne 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_ne 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_ne 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            prodState := fun r => by
              have h1 := hmem_ne (cntAddr r) (by simp [cntAddr, rsCntAddr])
              have h2 := hmem_ne (flagAddr r) (by simp [flagAddr, rsCntAddr])
              dsimp only; rw [h1, h2]; exact inv.prodState r
            r0State := fun r => by
              by_cases hr : r = r₀
              · subst hr; dsimp only; rw [hcard]
                by_cases ho1 : old = 1
                · subst ho1
                  have hp_oth : ∀ pid ≠ pid₀, 12 ≤ rs r pid (thr0 hT) := by
                    intro pid hne
                    have hne_emp : (Finset.univ.filter fun x : Fin 2 => 8 ≤ rs r x (thr0 hT)).Nonempty := Finset.card_pos.mp (by omega)
                    obtain ⟨x, hx⟩ := hne_emp
                    have hxne : x ≠ pid₀ := by intro e; subst e; simp at hx; omega
                    have heq : x = pid := fin2_eq_of_ne hxne hne
                    subst heq; have h8 := (Finset.mem_filter.mp hx).2
                    rcases hold.2.2.2 x with h7 | h12; omega; exact h12
                  refine .inr ⟨rfl, pid₀, fun pid hne => by dsimp [rs', updRS]; rw [if_neg (fun hm => hne hm.2.1)]; exact hp_oth pid hne,
                    hmem_cnt, ?_⟩
                  dsimp [rs', updRS, newSt]; simp only [true_and, ↓reduceIte, show ¬ (12 ≤ 8) by omega]
                  rw [hmem_ne _ (by simp [symmSigAddr, rsCntAddr])]; exact hold.2.2.1
                · have ho0 : old = 0 := by omega
                  subst ho0
                  refine .inl ⟨by omega, hmem_cnt, by rw [hmem_ne _ (by simp [symmSigAddr, rsCntAddr])]; exact hold.2.2.1, fun pid => ?_⟩
                  dsimp [rs', updRS, newSt]; split_ifs; exact .inr (le_refl _); exact hold.2.2.2 pid
              · have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
                    (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by
                  ext pid; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]
                have hne_r : ∀ pid, rs' r pid (thr0 hT) = rs r pid (thr0 hT) := fun pid => by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]
                have hc_eq := hmem_ne (rsCntAddr r (peer r)) (fun e => hr (rsCntAddr_inj e).1)
                have hs_eq := hmem_ne (symmSigAddr (peer r) (peer r)) (by simp [symmSigAddr, rsCntAddr])
                dsimp only; rw [hfilt, hc_eq, hs_eq]; simp_rw [hne_r]; exact inv.r0State r
            r1State := fun r => by
              have h1 : rsCntAddr r r ≠ rsCntAddr r₀ (peer r₀) := fun e => by
                obtain ⟨rfl, hseg⟩ := rsCntAddr_inj e; exact peer_ne r hseg.symm
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 28 (by omega)]
              dsimp only; rw [hfilt, hmem_ne _ h1, hmem_ne _ (by simp [symmSigAddr, rsCntAddr])]
              rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS, newSt]; split_ifs <;> (try exact .inl (by omega)); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 32 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 32 (by omega)]; exact hs⟩
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
              · rw [hmem_ne _ (by simp [symmSigAddr, rsCntAddr])]; exact inv.sig0ImpliesMem r pid i ho
              · simp [sigSetEm, rsCntRmwEm] at he
            prodLastRmwOrder := fun r jL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              by_cases hm : r = r₀ ∧ pidL = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have ho1 : old = 1 := by
                  dsimp [rs', updRS, newSt] at hL; simp only [true_and, ↓reduceIte] at hL
                  split_ifs at hL with h; exact h; omega
                refine ⟨s.history.length, by simp, fun pid' hne => ?_⟩
                have h8 : 8 ≤ rs r pid' (thr0 hT) := by
                  have hne_emp : (Finset.univ.filter fun x : Fin 2 => 8 ≤ rs r x (thr0 hT)).Nonempty := Finset.card_pos.mp (by omega)
                  obtain ⟨x, hx⟩ := hne_emp
                  have hxne : x ≠ pidL := by intro e; subst e; simp at hx; omega
                  have heq : x = pid' := fin2_eq_of_ne hxne hne
                  subst heq; exact (Finset.mem_filter.mp hx).2
                obtain ⟨m, hm⟩ := inv.ms.rsRmw0At r pid' h8
                exact ⟨m, idx_lt_length_of_some hm, getElem?_append_left_of_some hm⟩
              · have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
                  dsimp [rs', updRS] at hL; rw [if_neg (fun h => hm ⟨h.1, h.2.1⟩)] at hL; exact hL
                obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
                exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_ne 2 (by omega) r pid t).mp h)
            sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_ne 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
            gemmVal := fun r j slot pid t h1 => by rw [hmem_ne _ (by simp [gemmAddr, rsCntAddr])]; exact inv.gemmVal r j slot pid t h1
            symmVal := fun r pid t h => by rw [hmem_ne _ (by simp [symmBufAddr, rsCntAddr])]; exact inv.symmVal r pid t ((hge_ne 3 (by omega) r pid t).mp h)
            outVal := fun r pid t h => by rw [hmem_ne _ (by simp [outAddr, rsCntAddr])]; exact inv.outVal r pid t ((hge_ne 23 (by omega) r pid t).mp h)
            frame := fun p hp => by rw [hmem_ne p (fun e => hp (.inr (.inr (.inr (.inl ⟨r₀, peer r₀, e⟩)))))]; exact inv.frame p hp
            ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
              (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, rfl, by dsimp [rs', updRS, newSt]; split_ifs <;> omega⟩))))))))))
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 2 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 3 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 6 (by omega) r pid t).mp h)).elim)
              (fun r pid h8 h0 => by
                dsimp [rs', updRS] at h8; split_ifs at h8 with hm; obtain ⟨rfl, rfl, _⟩ := hm; rfl; exact (h0 h8).elim)
              (fun r pidL hall hL h0 => by
                -- Can both CTAs become ≥ 12 here? Only if old = 0 AND the other CTA was ALREADY ≥ 12, impossible since old = 0 means arrived = 0!
                exfalso
                by_cases hr : r = r₀
                · subst hr
                  have hboth : 12 ≤ rs' r 0 (thr0 hT) ∧ 12 ≤ rs' r 1 (thr0 hT) := by
                    by_cases hp : pidL = 0
                    · subst hp; exact ⟨hL, hall 1 (by decide)⟩
                    · have : pidL = 1 := by
                        fin_cases pidL
                        · exact (hp rfl).elim
                        · rfl
                      subst this; exact ⟨hall 0 (by decide), hL⟩
                  by_cases ho1 : old = 1
                  · have hlt12 : ¬ (12 ≤ rs' r pid₀ (thr0 hT)) := by dsimp [rs', updRS, newSt]; simp [ho1]
                    fin_cases pid₀
                    · exact hlt12 hboth.1
                    · exact hlt12 hboth.2
                  · have ho0 : old = 0 := by omega
                    have hnone : ∀ pid : Fin 2, ¬ (8 ≤ rs r pid (thr0 hT)) := fun pid h8 => by
                      have : 0 < (Finset.univ.filter fun x : Fin 2 => 8 ≤ rs r x (thr0 hT)).card :=
                        Finset.card_pos.mpr ⟨pid, by simp [h8]⟩
                      omega
                    have hoth_lt : ¬ (12 ≤ rs' r (peer pid₀) (thr0 hT)) := by
                      dsimp [rs', updRS]; rw [if_neg (fun hm => peer_ne pid₀ hm.2.1)]
                      have := hnone (peer pid₀); omega
                    fin_cases pid₀
                    · simp [peer] at hoth_lt; have := hboth.2; omega
                    · simp [peer] at hoth_lt; have := hboth.1; omega
                · refine h0 ⟨fun p hne => ?_, ?_⟩
                  · have := hall p hne; dsimp [rs', updRS] at this; rw [if_neg (fun hm => hr hm.1)] at this; exact this
                  · dsimp [rs', updRS] at hL; rw [if_neg (fun hm => hr hm.1)] at hL; exact hL)
              (fun r pid h h0 => (h0 ((hge_ne 18 (by omega) r pid _).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 22 (by omega) r pid t).mp h)).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => by simp [rsCntRmwEm, waitFlagEm] at he)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => by simp [rsCntRmwEm, barArrEm] at he)
              (fun r pid he => by
                obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1.symm
                exact ⟨hist_no_rsRmw0_of_lt inv.ms (by omega), inv.ms.barWait1At r pid (thr0 hT) (by omega)⟩)
              (fun _ _ he => by simp [rsCntRmwEm, sigSetEm] at he)
              (fun _ _ he => by simp [rsCntRmwEm, waitSigEm] at he)
              (fun _ _ he => by simp [rsCntRmwEm, barArrEm] at he)
              (fun _ _ _ he => by cases he)
          }⟩
private theorem ring_fire_fence0 {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {final : Machine} {vs : List (Option MemCell)}
    (hval : rs r₀ pid₀ t₀ = 9)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [fenceEm r₀ pid₀ t₀] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (.ring .r0Signal))),
        history := final.history, pending := final.pending } := by
  have hskip0 := inv.nonZeroSkip r₀ pid₀ t₀
  have ht0 : t₀ = (thr0 hT) := Fin.ext (by by_contra hnz; have := (hskip0 hnz).1; omega)
  subst ht0
  cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | fence _ _ =>
          let rs' := updRS rs r₀ pid₀ (thr0 hT) 10
          have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; exact le_refl _
          have hge_ne : ∀ m, m ≠ 10 → ∀ r pid t, (m ≤ rs' r pid t ↔ m ≤ rs r pid t) := fun m hne r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; rfl
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ ringThr r₀ pid₀ (thr0 hT) := fun e => by subst e; rw [show ringThr r₀ pid₀ (thr0 hT) = (PTWho.ring r₀ pid₀ (thr0 hT)).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := inv.psBound
            rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs; omega; exact inv.rsBound r pid t
            nonZeroSkip := fun r pid t ht => by dsimp [rs', updRS]; rw [if_neg (fun hm => ht (congrArg Fin.val hm.2.2))]; exact inv.nonZeroSkip r pid t ht
            prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ _)]; exact inv.prodPC r j
            ringPC := fun r pid t => by
              dsimp [rs', updRS]
              by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = (thr0 hT)
              · obtain ⟨rfl, rfl, rfl⟩ := hm; simp [Function.update_self, ringCursorAt]
              · dsimp only; rw [Function.update_of_ne (fun e => hm (ringThr_inj e)), if_neg hm]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp only [fenceEm, Event.bump?]
              rw [barCount_eq inv r pid]
              by_cases hm : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = (thr0 hT) then 10 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
                exact (sum_barArr_update_eq (rs r pid) (thr0 hT) 10 (by simp [hval, barArrOfStep])).symm.trans (by simp [hf])
              · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun h' => hm ⟨h'.1, h'.2.1⟩)]
            barArrTrace := fun r pid t => by
              rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
              simp only [Occurrence.event?, fenceEm, Event.bump?, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
              dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [hval, barArrOfStep]; rfl
            barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_ne 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_ne 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_ne 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_ne 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_ne 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            prodState := inv.prodState
            r0State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 8 (by omega)]
              dsimp only; rw [hfilt]
              rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · by_cases hr : r = r₀
                · subst hr; rcases hall pid₀ with h7 | h12 <;> omega
                · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]; exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 12 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 12 (by omega)]; exact hs⟩
            r1State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 28 (by omega)]
              dsimp only; rw [hfilt]
              rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inl (by omega); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 32 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 32 (by omega)]; exact hs⟩
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩; exact inv.sig0ImpliesMem r pid i ho; simp [sigSetEm, fenceEm] at he
            prodLastRmwOrder := fun r jL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
                dsimp [rs', updRS] at hL; split_ifs at hL with hm; obtain ⟨rfl, rfl, _⟩ := hm; omega; exact hL
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_ne 2 (by omega) r pid t).mp h)
            sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_ne 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
            gemmVal := inv.gemmVal
            symmVal := fun r pid t h => inv.symmVal r pid t ((hge_ne 3 (by omega) r pid t).mp h)
            outVal := fun r pid t h => inv.outVal r pid t ((hge_ne 23 (by omega) r pid t).mp h)
            frame := inv.frame
            ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
              (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, rfl⟩)))))))))))
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 2 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 3 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 6 (by omega) r pid t).mp h)).elim)
              (fun r pid h h0 => (h0 ((hge_ne 8 (by omega) r pid _).mp h)).elim)
              (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_ne 12 (by omega) r p _).mp (hall p hne),
                (hge_ne 12 (by omega) r pidL _).mp hL⟩).elim)
              (fun r pid h h0 => (h0 ((hge_ne 18 (by omega) r pid _).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 22 (by omega) r pid t).mp h)).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => by simp [fenceEm, waitFlagEm] at he)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => by simp [fenceEm, barArrEm] at he)
              (fun _ _ he => by simp [fenceEm, rsCntRmwEm] at he)
              (fun _ _ he => by simp [fenceEm, sigSetEm] at he)
              (fun _ _ he => by simp [fenceEm, waitSigEm] at he)
              (fun _ _ he => by simp [fenceEm, barArrEm] at he)
              (fun _ _ _ he => by cases he)
          }⟩
private theorem ring_fire_r0Signal {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {final : Machine} {vs : List (Option MemCell)}
    (hval : rs r₀ pid₀ t₀ = 11)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [sigSetEm r₀ pid₀ t₀ (peer r₀)] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (.ring .r0Bar2Arr))),
        history := final.history, pending := final.pending } := by
  have hskip0 := inv.nonZeroSkip r₀ pid₀ t₀
  have ht0 : t₀ = (thr0 hT) := Fin.ext (by by_contra hnz; have := (hskip0 hnz).1; omega)
  subst ht0
  cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | bump _ _ old _ =>
          have hmem_sig : (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (symmSigAddr (peer r₀) (peer r₀)), .set, 1, .shmem .release⟩ old).cell (symmSigAddr (peer r₀) (peer r₀)) = .of .nat 1 := by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_same, SignalOp.apply]
          have hmem_ne : ∀ p, p ≠ symmSigAddr (peer r₀) (peer r₀) → (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (symmSigAddr (peer r₀) (peer r₀)), .set, 1, .shmem .release⟩ old).cell p = s.mem.cell p := fun p hp => by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_other _ _ _ _ hp]
          have hsig0_was0 : s.mem.cell (symmSigAddr (peer r₀) (peer r₀)) = .of .nat 0 := by
            rcases inv.r0State r₀ with ⟨_, _, _, hall⟩ | ⟨_, pL, hoth, _, hs⟩
            · rcases hall pid₀ with h7 | h12 <;> omega
            · have hpL : pL = pid₀ := by by_contra hne; have := hoth pid₀ (Ne.symm hne); omega
              subst hpL; simp [hval] at hs; exact hs
          let rs' := updRS rs r₀ pid₀ (thr0 hT) 12
          have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; exact le_refl _
          have hge_ne : ∀ m, m ≠ 12 → ∀ r pid t, (m ≤ rs' r pid t ↔ m ≤ rs r pid t) := fun m hne r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; rfl
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ ringThr r₀ pid₀ (thr0 hT) := fun e => by subst e; rw [show ringThr r₀ pid₀ (thr0 hT) = (PTWho.ring r₀ pid₀ (thr0 hT)).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := inv.psBound
            rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs; omega; exact inv.rsBound r pid t
            nonZeroSkip := fun r pid t ht => by dsimp [rs', updRS]; rw [if_neg (fun hm => ht (congrArg Fin.val hm.2.2))]; exact inv.nonZeroSkip r pid t ht
            prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ _)]; exact inv.prodPC r j
            ringPC := fun r pid t => by
              dsimp [rs', updRS]
              by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = (thr0 hT)
              · obtain ⟨rfl, rfl, rfl⟩ := hm; simp [Function.update_self, ringCursorAt]
              · dsimp only; rw [Function.update_of_ne (fun e => hm (ringThr_inj e)), if_neg hm]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp only [sigSetEm, Event.bump?]
              rw [if_neg (by simp [ctaBar]), barCount_eq inv r pid]
              by_cases hm : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = (thr0 hT) then 12 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
                exact (sum_barArr_update_eq (rs r pid) (thr0 hT) 12 (by simp [hval, barArrOfStep])).symm.trans (by simp [hf])
              · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun h' => hm ⟨h'.1, h'.2.1⟩)]
            barArrTrace := fun r pid t => by
              rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
              simp only [Occurrence.event?, sigSetEm, Event.bump?, ctaBar, Option.some.injEq, Bump.mk.injEq,
                reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
              dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [hval, barArrOfStep]; rfl
            barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_ne 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_ne 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_ne 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_ne 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_ne 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            prodState := fun r => by
              have h1 := hmem_ne (cntAddr r) (by simp [cntAddr, symmSigAddr])
              have h2 := hmem_ne (flagAddr r) (by simp [flagAddr, symmSigAddr])
              dsimp only; rw [h1, h2]; exact inv.prodState r
            r0State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 8 (by omega)]
              dsimp only; rw [hfilt, hmem_ne (rsCntAddr r (peer r)) (by simp [rsCntAddr, symmSigAddr])]
              rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · by_cases hr : r = r₀
                · subst hr; rcases hall pid₀ with h7 | h12 <;> omega
                · exact .inl ⟨hlt, hc, by rw [hmem_ne _ (fun e => hr (peer_inj (symmSigAddr_inj e).1))]; exact hs,
                    fun pid => by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]; exact hall pid⟩
              · by_cases hr : r = r₀
                · subst hr
                  have hpL : pL = pid₀ := by by_contra hne; have := hoth pid₀ (Ne.symm hne); omega
                  subst hpL
                  exact .inr ⟨heq, pL, fun pid hne => by dsimp [rs', updRS]; rw [if_neg (fun hm => hne hm.2.1)]; exact hoth pid hne,
                    hc, by dsimp [rs', updRS]; simp [hmem_sig]⟩
                · have hpL' : rs' r pL (thr0 hT) = rs r pL (thr0 hT) := by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]
                  exact .inr ⟨heq, pL, fun pid hne => by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]; exact hoth pid hne,
                    hc, by rw [hmem_ne _ (fun e => hr (peer_inj (symmSigAddr_inj e).1))]; simp only [hpL']; exact hs⟩
            r1State := fun r => by
              have h1 : symmSigAddr (peer r) r ≠ symmSigAddr (peer r₀) (peer r₀) := fun e => by
                obtain ⟨hpr, hseg⟩ := symmSigAddr_inj e
                have := peer_inj hpr; subst this; exact peer_ne r hseg.symm
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 28 (by omega)]
              dsimp only; rw [hfilt, hmem_ne _ (by simp [rsCntAddr, symmSigAddr]), hmem_ne _ h1]
              rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inl (by omega); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 32 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 32 (by omega)]; exact hs⟩
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
              · by_cases hr : r = r₀
                · subst hr; exact hmem_sig
                · rw [hmem_ne _ (fun e => hr (peer_inj (symmSigAddr_inj e).1))]; exact inv.sig0ImpliesMem r pid i ho
              · obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1; exact hmem_sig
            prodLastRmwOrder := fun r jL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              have hne : ¬ (r = r₀ ∧ pidL = pid₀) := by rintro ⟨rfl, rfl⟩; dsimp [rs', updRS] at hL; simp at hL
              have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
                dsimp [rs', updRS] at hL; rw [if_neg (fun h => hne ⟨h.1, h.2.1⟩)] at hL; exact hL
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne' => by obtain ⟨m, hm, hm'⟩ := hoth p' hne'; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_ne 2 (by omega) r pid t).mp h)
            sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_ne 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
            gemmVal := fun r j slot pid t h1 => by rw [hmem_ne _ (by simp [gemmAddr, symmSigAddr])]; exact inv.gemmVal r j slot pid t h1
            symmVal := fun r pid t h => by rw [hmem_ne _ (by simp [symmBufAddr, symmSigAddr])]; exact inv.symmVal r pid t ((hge_ne 3 (by omega) r pid t).mp h)
            outVal := fun r pid t h => by rw [hmem_ne _ (by simp [outAddr, symmSigAddr])]; exact inv.outVal r pid t ((hge_ne 23 (by omega) r pid t).mp h)
            frame := fun p hp => by rw [hmem_ne p (fun e => hp (or_r (.inr (.inr (.inr (.inl ⟨peer r₀, peer r₀, e⟩))))))]; exact inv.frame p hp
            ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
              (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, rfl, by dsimp [rs', updRS]; simp⟩))))))))))))
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 2 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 3 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 6 (by omega) r pid t).mp h)).elim)
              (fun r pid h h0 => (h0 ((hge_ne 8 (by omega) r pid _).mp h)).elim)
              (fun r pidL hall hL h0 => by
                by_cases hr : r = r₀
                · subst hr; exact ⟨pid₀, .inr rfl⟩
                · exfalso; refine h0 ⟨fun p hne => ?_, ?_⟩
                  · have := hall p hne; dsimp [rs', updRS] at this; rw [if_neg (fun hm => hr hm.1)] at this; exact this
                  · dsimp [rs', updRS] at hL; rw [if_neg (fun hm => hr hm.1)] at hL; exact hL)
              (fun r pid h h0 => (h0 ((hge_ne 18 (by omega) r pid _).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 22 (by omega) r pid t).mp h)).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => by simp [sigSetEm, waitFlagEm] at he)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => by simp [sigSetEm, barArrEm] at he)
              (fun _ _ he => by simp [sigSetEm, rsCntRmwEm] at he)
              (fun r pid he => by
                obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1.symm
                refine ⟨fun pid' i hi => ?_, inv.r0LastRmwOrder r pid (by omega)⟩
                have h1 := inv.sig0ImpliesMem r pid' i hi
                rw [hsig0_was0] at h1; cases h1)
              (fun _ _ he => by simp [sigSetEm, waitSigEm] at he)
              (fun _ _ he => by simp [sigSetEm, barArrEm] at he)
              (fun _ _ _ he => by cases he)
          }⟩
private theorem ring_fire_waitSig {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {final : Machine} {vs : List (Option MemCell)}
    (hval : rs r₀ pid₀ t₀ = 17)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [waitSigEm r₀ pid₀ t₀] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (.ring .r1Bar3Arr))),
        history := final.history, pending := final.pending } := by
  have hskip0 := inv.nonZeroSkip r₀ pid₀ t₀
  have ht0 : t₀ = (thr0 hT) := Fin.ext (by by_contra hnz; have := (hskip0 hnz).2.1; omega)
  subst ht0
  cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | wait _ _ _ _ _ actual hcnt hhold =>
          simp only [Cmp.holds] at hhold; subst hhold
          change (s.mem.cell (symmSigAddr r₀ r₀)).readAs .nat = some 1 at hcnt
          -- From r0State (peer r₀), symmSigAddr r₀ r₀ = 1 forces arrived = 2 and sig0At!
          have hr0_done : (∀ pid', 8 ≤ rs (peer r₀) pid' (thr0 hT)) ∧
              ∃ pidL, (∀ pid ≠ pidL, 12 ≤ rs (peer r₀) pid (thr0 hT)) ∧ 12 ≤ rs (peer r₀) pidL (thr0 hT) := by
            have hst := inv.r0State (peer r₀)
            simp only [peer_peer] at hst
            rcases hst with ⟨_, _, hsig, _⟩ | ⟨heq, pL, hoth, _, hsig⟩
            · rw [hsig] at hcnt; simp at hcnt
            · have hall := card_fin2_filter_eq_two.mp heq
              have h12 : 12 ≤ rs (peer r₀) pL (thr0 hT) := by
                by_contra hlt12; rw [if_neg hlt12] at hsig; rw [hsig] at hcnt; simp at hcnt
              exact ⟨fun p => by fin_cases p <;> [exact hall.1; exact hall.2], pL, hoth, h12⟩
          let rs' := updRS rs r₀ pid₀ (thr0 hT) 18
          have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; exact le_refl _
          have hge_ne : ∀ m, m ≠ 18 → ∀ r pid t, (m ≤ rs' r pid t ↔ m ≤ rs r pid t) := fun m hne r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; rfl
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ ringThr r₀ pid₀ (thr0 hT) := fun e => by subst e; rw [show ringThr r₀ pid₀ (thr0 hT) = (PTWho.ring r₀ pid₀ (thr0 hT)).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := inv.psBound
            rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs; omega; exact inv.rsBound r pid t
            nonZeroSkip := fun r pid t ht => by dsimp [rs', updRS]; rw [if_neg (fun hm => ht (congrArg Fin.val hm.2.2))]; exact inv.nonZeroSkip r pid t ht
            prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ _)]; exact inv.prodPC r j
            ringPC := fun r pid t => by
              dsimp [rs', updRS]
              by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = (thr0 hT)
              · obtain ⟨rfl, rfl, rfl⟩ := hm; simp [Function.update_self, ringCursorAt]
              · dsimp only; rw [Function.update_of_ne (fun e => hm (ringThr_inj e)), if_neg hm]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp only [waitSigEm, Event.bump?]
              rw [barCount_eq inv r pid]
              by_cases hm : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = (thr0 hT) then 18 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
                exact (sum_barArr_update_eq (rs r pid) (thr0 hT) 18 (by simp [hval, barArrOfStep])).symm.trans (by simp [hf])
              · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun h' => hm ⟨h'.1, h'.2.1⟩)]
            barArrTrace := fun r pid t => by
              rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
              simp only [Occurrence.event?, waitSigEm, Event.bump?, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
              dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [hval, barArrOfStep]; rfl
            barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_ne 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_ne 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_ne 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_ne 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_ne 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            prodState := inv.prodState
            r0State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 8 (by omega)]
              dsimp only; rw [hfilt]
              rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inr (by omega); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 12 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 12 (by omega)]; exact hs⟩
            r1State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 28 (by omega)]
              dsimp only; rw [hfilt]
              rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inl (by omega); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 32 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 32 (by omega)]; exact hs⟩
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩; exact inv.sig0ImpliesMem r pid i ho; simp [sigSetEm, waitSigEm] at he
            prodLastRmwOrder := fun r jL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
                dsimp [rs', updRS] at hL; split_ifs at hL; omega; exact hL
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_ne 2 (by omega) r pid t).mp h)
            sigImpliesR0 := fun r pid h pid' => by
              dsimp [rs', updRS] at h; split_ifs at h with hm
              · obtain ⟨rfl, rfl, _⟩ := hm; exact le_trans (hr0_done.1 pid') (hrs_ge _ _ _)
              · exact le_trans (inv.sigImpliesR0 r pid h pid') (hrs_ge _ _ _)
            gemmVal := inv.gemmVal
            symmVal := fun r pid t h => inv.symmVal r pid t ((hge_ne 3 (by omega) r pid t).mp h)
            outVal := fun r pid t h => inv.outVal r pid t ((hge_ne 23 (by omega) r pid t).mp h)
            frame := inv.frame
            ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
              (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, rfl, by dsimp [rs', updRS]; simp⟩)))))))))))))
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 2 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 3 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 6 (by omega) r pid t).mp h)).elim)
              (fun r pid h h0 => (h0 ((hge_ne 8 (by omega) r pid _).mp h)).elim)
              (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_ne 12 (by omega) r p _).mp (hall p hne),
                (hge_ne 12 (by omega) r pidL _).mp hL⟩).elim)
              (fun r pid h18 h0 => by dsimp [rs', updRS] at h18; split_ifs at h18 with hm; obtain ⟨rfl, rfl, _⟩ := hm; rfl; exact (h0 h18).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 22 (by omega) r pid t).mp h)).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => by simp [waitSigEm, waitFlagEm] at he)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => by simp [waitSigEm, barArrEm] at he)
              (fun _ _ he => by simp [waitSigEm, rsCntRmwEm] at he)
              (fun _ _ he => by simp [waitSigEm, sigSetEm] at he)
              (fun r pid he => by
                obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1.symm
                obtain ⟨pL, hoth, hpL⟩ := hr0_done.2
                obtain ⟨p', k, hk⟩ := inv.ms.sig0At (peer r) pL hoth hpL
                exact ⟨p', k, by simpa [peer_peer] using hk⟩)
              (fun _ _ he => by simp [waitSigEm, barArrEm] at he)
              (fun _ _ _ he => by cases he)
          }⟩
private theorem ring_fire_r1RsRmw {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {final : Machine} {vs : List (Option MemCell)}
    (hval : rs r₀ pid₀ t₀ = 27)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [rsCntRmwEm r₀ pid₀ t₀ r₀] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (r1RsCont vs))),
        history := final.history, pending := final.pending } := by
  have hskip0 := inv.nonZeroSkip r₀ pid₀ t₀
  have ht0 : t₀ = (thr0 hT) := Fin.ext (by by_contra hnz; have := (hskip0 hnz).2.2; omega)
  subst ht0
  cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | bump _ _ old hcount =>
          have hold : old = (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r₀ pid (thr0 hT)).card ∧
              old < 2 ∧ s.mem.cell (symmSigAddr (peer r₀) r₀) = .of .nat 0 ∧
              (∀ pid, rs r₀ pid (thr0 hT) ≤ 27 ∨ 32 ≤ rs r₀ pid (thr0 hT)) := by
            rcases inv.r1State r₀ with ⟨hlt, hcnt, hsig, hall⟩ | ⟨heq, pL, hoth, _, _⟩
            · have hc0 := hcount rfl
              change (s.mem.cell (rsCntAddr r₀ r₀)).readAs .nat = some old at hc0
              rw [hcnt] at hc0; simp only [MemCell.readAs_of_same, Option.some.injEq] at hc0
              exact ⟨hc0.symm, hc0 ▸ hlt, hsig, hall⟩
            · exfalso
              have hall := card_fin2_filter_eq_two.mp heq
              by_cases hp : pid₀ = 0
              · subst hp; have := hall.1; omega
              · have : pid₀ = 1 := by fin_cases pid₀; exact (hp rfl).elim; rfl
                subst this; have := hall.2; omega
          have hmem_cnt : (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (rsCntAddr r₀ r₀), .add, 1, .atomic .sys .acqRel⟩ old).cell (rsCntAddr r₀ r₀) = .of .nat (old + 1) := by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_same, SignalOp.apply]
          have hmem_ne : ∀ p, p ≠ rsCntAddr r₀ r₀ → (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (rsCntAddr r₀ r₀), .add, 1, .atomic .sys .acqRel⟩ old).cell p = s.mem.cell p := fun p hp => by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_other _ _ _ _ hp]
          have hnext_val : r1RsCont [some (.of .nat old)] = if old = 1 then .ring .r1Fence else .ring .r1Bar5Arr := by
            have : old = 0 ∨ old = 1 := by omega
            rcases this with rfl | rfl <;> rfl
          let newSt : Nat := if old = 1 then 28 else 32
          let rs' := updRS rs r₀ pid₀ (thr0 hT) newSt
          have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by
            dsimp [rs', updRS, newSt]; split_ifs with hm <;> (try obtain ⟨rfl, rfl, rfl⟩ := hm) <;> omega
          have hbarEq : barArrOfStep newSt = barArrOfStep 27 := by dsimp [newSt]; split_ifs <;> rfl
          have hcard : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r₀ pid (thr0 hT)).card = old + 1 := by
            rw [hold.1]
            exact card_fin2_add_one (a := pid₀) (by omega) (by dsimp [rs', updRS, newSt]; split_ifs <;> omega)
              (fun pid hne => by dsimp [rs', updRS]; rw [if_neg (fun hm => hne hm.2.1)])
          have hge_ne : ∀ m, (m ≤ 27 ∨ 33 ≤ m) → ∀ r pid t, (m ≤ rs' r pid t ↔ m ≤ rs r pid t) := fun m hm r pid t => by
            dsimp [rs', updRS, newSt]; split_ifs with h <;> (try obtain ⟨rfl, rfl, rfl⟩ := h) <;> omega
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ ringThr r₀ pid₀ (thr0 hT) := fun e => by subst e; rw [show ringThr r₀ pid₀ (thr0 hT) = (PTWho.ring r₀ pid₀ (thr0 hT)).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := inv.psBound
            rsBound := fun r pid t => by dsimp [rs', updRS, newSt]; split_ifs <;> (try omega); exact inv.rsBound r pid t
            nonZeroSkip := fun r pid t ht => by dsimp [rs', updRS]; rw [if_neg (fun hm => ht (congrArg Fin.val hm.2.2))]; exact inv.nonZeroSkip r pid t ht
            prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ _)]; exact inv.prodPC r j
            ringPC := fun r pid t => by
              dsimp [rs', updRS, newSt]
              by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = (thr0 hT)
              · obtain ⟨rfl, rfl, rfl⟩ := hm
                rw [Function.update_self, hnext_val]; simp only [true_and, ↓reduceIte]; split_ifs <;> rfl
              · dsimp only; rw [Function.update_of_ne (fun e => hm (ringThr_inj e)), if_neg hm]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp only [rsCntRmwEm, Event.bump?]
              rw [if_neg (by simp [ctaBar]), barCount_eq inv r pid]
              by_cases hm : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = (thr0 hT) then newSt else rs r pid t := by funext t; dsimp [rs', updRS]; simp
                exact (sum_barArr_update_eq (rs r pid) (thr0 hT) newSt (by rw [hval]; exact hbarEq)).symm.trans (by simp [hf])
              · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun h' => hm ⟨h'.1, h'.2.1⟩)]
            barArrTrace := fun r pid t => by
              rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
              simp only [Occurrence.event?, rsCntRmwEm, Event.bump?, ctaBar, Option.some.injEq, Bump.mk.injEq,
                reduceCtorEq, false_and, and_false, ↓reduceIte, Nat.add_zero]
              dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; rw [hval]; exact hbarEq.symm; rfl
            barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_ne 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_ne 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_ne 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_ne 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_ne 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            prodState := fun r => by
              have h1 := hmem_ne (cntAddr r) (by simp [cntAddr, rsCntAddr])
              have h2 := hmem_ne (flagAddr r) (by simp [flagAddr, rsCntAddr])
              dsimp only; rw [h1, h2]; exact inv.prodState r
            r0State := fun r => by
              have h1 : rsCntAddr r (peer r) ≠ rsCntAddr r₀ r₀ := fun e => by obtain ⟨rfl, hseg⟩ := rsCntAddr_inj e; exact peer_ne r hseg
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 8 (by omega)]
              dsimp only; rw [hfilt, hmem_ne _ h1, hmem_ne _ (by simp [symmSigAddr, rsCntAddr])]
              rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS, newSt]; split_ifs <;> (try exact .inr (by omega)); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 12 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 12 (by omega)]; exact hs⟩
            r1State := fun r => by
              by_cases hr : r = r₀
              · subst hr; dsimp only; rw [hcard]
                by_cases ho1 : old = 1
                · subst ho1
                  have hp_oth : ∀ pid ≠ pid₀, 32 ≤ rs r pid (thr0 hT) := by
                    intro pid hne
                    have hne_emp : (Finset.univ.filter fun x : Fin 2 => 28 ≤ rs r x (thr0 hT)).Nonempty := Finset.card_pos.mp (by omega)
                    obtain ⟨x, hx⟩ := hne_emp
                    have hxne : x ≠ pid₀ := by intro e; subst e; simp at hx; omega
                    have heq : x = pid := fin2_eq_of_ne hxne hne
                    subst heq; have h28 := (Finset.mem_filter.mp hx).2
                    rcases hold.2.2.2 x with h27 | h32; omega; exact h32
                  refine .inr ⟨rfl, pid₀, fun pid hne => by dsimp [rs', updRS]; rw [if_neg (fun hm => hne hm.2.1)]; exact hp_oth pid hne,
                    hmem_cnt, ?_⟩
                  dsimp [rs', updRS, newSt]; simp only [true_and, ↓reduceIte, show ¬ (32 ≤ 28) by omega]
                  rw [hmem_ne _ (by simp [symmSigAddr, rsCntAddr])]; exact hold.2.2.1
                · have ho0 : old = 0 := by omega
                  subst ho0
                  refine .inl ⟨by omega, hmem_cnt, by rw [hmem_ne _ (by simp [symmSigAddr, rsCntAddr])]; exact hold.2.2.1, fun pid => ?_⟩
                  dsimp [rs', updRS, newSt]; split_ifs; exact .inr (le_refl _); exact hold.2.2.2 pid
              · have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
                    (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by
                  ext pid; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]
                have hne_r : ∀ pid, rs' r pid (thr0 hT) = rs r pid (thr0 hT) := fun pid => by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]
                have hc_eq := hmem_ne (rsCntAddr r r) (fun e => hr (rsCntAddr_inj e).1)
                have hs_eq := hmem_ne (symmSigAddr (peer r) r) (by simp [symmSigAddr, rsCntAddr])
                dsimp only; rw [hfilt, hc_eq, hs_eq]; simp_rw [hne_r]; exact inv.r1State r
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
              · rw [hmem_ne _ (by simp [symmSigAddr, rsCntAddr])]; exact inv.sig0ImpliesMem r pid i ho
              · simp [sigSetEm, rsCntRmwEm] at he
            prodLastRmwOrder := fun r jL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
                dsimp [rs', updRS, newSt] at hL; split_ifs at hL <;> omega
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_ne 2 (by omega) r pid t).mp h)
            sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_ne 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
            gemmVal := fun r j slot pid t h1 => by rw [hmem_ne _ (by simp [gemmAddr, rsCntAddr])]; exact inv.gemmVal r j slot pid t h1
            symmVal := fun r pid t h => by rw [hmem_ne _ (by simp [symmBufAddr, rsCntAddr])]; exact inv.symmVal r pid t ((hge_ne 3 (by omega) r pid t).mp h)
            outVal := fun r pid t h => by rw [hmem_ne _ (by simp [outAddr, rsCntAddr])]; exact inv.outVal r pid t ((hge_ne 23 (by omega) r pid t).mp h)
            frame := fun p hp => by rw [hmem_ne p (fun e => hp (.inr (.inr (.inr (.inl ⟨r₀, r₀, e⟩)))))]; exact inv.frame p hp
            ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
              (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, rfl, by dsimp [rs', updRS, newSt]; split_ifs <;> omega⟩)))))))))))))))
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 2 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 3 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 6 (by omega) r pid t).mp h)).elim)
              (fun r pid h h0 => (h0 ((hge_ne 8 (by omega) r pid _).mp h)).elim)
              (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_ne 12 (by omega) r p _).mp (hall p hne),
                (hge_ne 12 (by omega) r pidL _).mp hL⟩).elim)
              (fun r pid h h0 => (h0 ((hge_ne 18 (by omega) r pid _).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 22 (by omega) r pid t).mp h)).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => by simp [rsCntRmwEm, waitFlagEm] at he)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => by simp [rsCntRmwEm, barArrEm] at he)
              (fun r pid he => by
                obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1.symm
                simp [rsCntRmwEm, rsCntAddr] at he
                exact (peer_ne r (Fin.ext he).symm).elim)
              (fun _ _ he => by simp [rsCntRmwEm, sigSetEm] at he)
              (fun _ _ he => by simp [rsCntRmwEm, waitSigEm] at he)
              (fun _ _ he => by simp [rsCntRmwEm, barArrEm] at he)
              (fun _ _ _ he => by cases he)
          }⟩
private theorem ring_fire_fence1 {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {final : Machine} {vs : List (Option MemCell)}
    (hval : rs r₀ pid₀ t₀ = 29)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [fenceEm r₀ pid₀ t₀] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (.ring .r1Signal))),
        history := final.history, pending := final.pending } := by
  have hskip0 := inv.nonZeroSkip r₀ pid₀ t₀
  have ht0 : t₀ = (thr0 hT) := Fin.ext (by by_contra hnz; have := (hskip0 hnz).2.2; omega)
  subst ht0
  cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | fence _ _ =>
          let rs' := updRS rs r₀ pid₀ (thr0 hT) 30
          have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; exact le_refl _
          have hge_ne : ∀ m, m ≠ 30 → ∀ r pid t, (m ≤ rs' r pid t ↔ m ≤ rs r pid t) := fun m hne r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; rfl
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ ringThr r₀ pid₀ (thr0 hT) := fun e => by subst e; rw [show ringThr r₀ pid₀ (thr0 hT) = (PTWho.ring r₀ pid₀ (thr0 hT)).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := inv.psBound
            rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs; omega; exact inv.rsBound r pid t
            nonZeroSkip := fun r pid t ht => by dsimp [rs', updRS]; rw [if_neg (fun hm => ht (congrArg Fin.val hm.2.2))]; exact inv.nonZeroSkip r pid t ht
            prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ _)]; exact inv.prodPC r j
            ringPC := fun r pid t => by
              dsimp [rs', updRS]
              by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = (thr0 hT)
              · obtain ⟨rfl, rfl, rfl⟩ := hm; simp [Function.update_self, ringCursorAt]
              · dsimp only; rw [Function.update_of_ne (fun e => hm (ringThr_inj e)), if_neg hm]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp only [fenceEm, Event.bump?]
              rw [barCount_eq inv r pid]
              by_cases hm : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = (thr0 hT) then 30 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
                exact (sum_barArr_update_eq (rs r pid) (thr0 hT) 30 (by simp [hval, barArrOfStep])).symm.trans (by simp [hf])
              · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun h' => hm ⟨h'.1, h'.2.1⟩)]
            barArrTrace := fun r pid t => by
              rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
              simp only [Occurrence.event?, fenceEm, Event.bump?, reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
              dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [hval, barArrOfStep]; rfl
            barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_ne 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_ne 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_ne 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_ne 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_ne 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            prodState := inv.prodState
            r0State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 8 (by omega)]
              dsimp only; rw [hfilt]
              rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inr (by omega); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 12 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 12 (by omega)]; exact hs⟩
            r1State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 28 (by omega)]
              dsimp only; rw [hfilt]
              rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · by_cases hr : r = r₀
                · subst hr; rcases hall pid₀ with h27 | h32 <;> omega
                · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]; exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 32 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 32 (by omega)]; exact hs⟩
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩; exact inv.sig0ImpliesMem r pid i ho; simp [sigSetEm, fenceEm] at he
            prodLastRmwOrder := fun r jL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
                dsimp [rs', updRS] at hL; split_ifs at hL; omega; exact hL
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_ne 2 (by omega) r pid t).mp h)
            sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_ne 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
            gemmVal := inv.gemmVal
            symmVal := fun r pid t h => inv.symmVal r pid t ((hge_ne 3 (by omega) r pid t).mp h)
            outVal := fun r pid t h => inv.outVal r pid t ((hge_ne 23 (by omega) r pid t).mp h)
            frame := inv.frame
            ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
              (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, rfl⟩)))))))))))
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 2 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 3 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 6 (by omega) r pid t).mp h)).elim)
              (fun r pid h h0 => (h0 ((hge_ne 8 (by omega) r pid _).mp h)).elim)
              (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_ne 12 (by omega) r p _).mp (hall p hne),
                (hge_ne 12 (by omega) r pidL _).mp hL⟩).elim)
              (fun r pid h h0 => (h0 ((hge_ne 18 (by omega) r pid _).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 22 (by omega) r pid t).mp h)).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => by simp [fenceEm, waitFlagEm] at he)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => by simp [fenceEm, barArrEm] at he)
              (fun _ _ he => by simp [fenceEm, rsCntRmwEm] at he)
              (fun _ _ he => by simp [fenceEm, sigSetEm] at he)
              (fun _ _ he => by simp [fenceEm, waitSigEm] at he)
              (fun _ _ he => by simp [fenceEm, barArrEm] at he)
              (fun _ _ _ he => by cases he)
          }⟩
private theorem ring_fire_r1Signal {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {final : Machine} {vs : List (Option MemCell)}
    (hval : rs r₀ pid₀ t₀ = 31)
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine [sigSetEm r₀ pid₀ t₀ r₀] final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (.ring .r1Bar5Arr))),
        history := final.history, pending := final.pending } := by
  have hskip0 := inv.nonZeroSkip r₀ pid₀ t₀
  have ht0 : t₀ = (thr0 hT) := Fin.ext (by by_contra hnz; have := (hskip0 hnz).2.2; omega)
  subst ht0
  cases events with
    | cons _ _ _ fstep rest =>
      cases rest with
      | nil =>
        cases fstep with
        | bump _ _ old _ =>
          have hmem_sig : (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (symmSigAddr (peer r₀) r₀), .set, 1, .shmem .release⟩ old).cell (symmSigAddr (peer r₀) r₀) = .of .nat 1 := by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_same, SignalOp.apply]
          have hmem_ne : ∀ p, p ≠ symmSigAddr (peer r₀) r₀ → (bumpMem (ringPTLaunch T persist reach w vals).cells s.mem
              ⟨.word (symmSigAddr (peer r₀) r₀), .set, 1, .shmem .release⟩ old).cell p = s.mem.cell p := fun p hp => by
            simp [bumpMem, (ringPTLaunch T persist reach w vals).cells.read_other _ _ _ _ hp]
          let rs' := updRS rs r₀ pid₀ (thr0 hT) 32
          have hrs_ge : ∀ r pid t, rs r pid t ≤ rs' r pid t := fun r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; exact le_refl _
          have hge_ne : ∀ m, m ≠ 32 → ∀ r pid t, (m ≤ rs' r pid t ↔ m ≤ rs r pid t) := fun m hne r pid t => by dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; omega; rfl
          refine ⟨ps, rs', {
            noPending := inv.noPending
            otherNone := fun a ha => by
              have hne : a ≠ ringThr r₀ pid₀ (thr0 hT) := fun e => by subst e; rw [show ringThr r₀ pid₀ (thr0 hT) = (PTWho.ring r₀ pid₀ (thr0 hT)).agent from rfl, ptWho?_agent] at ha; cases ha
              dsimp only; rw [Function.update_of_ne hne]; exact inv.otherNone a ha
            psBound := inv.psBound
            rsBound := fun r pid t => by dsimp [rs', updRS]; split_ifs; omega; exact inv.rsBound r pid t
            nonZeroSkip := fun r pid t ht => by dsimp [rs', updRS]; rw [if_neg (fun hm => ht (congrArg Fin.val hm.2.2))]; exact inv.nonZeroSkip r pid t ht
            prodPC := fun r j => by dsimp only; rw [Function.update_of_ne (prodAgent_ne_ringThr r j r₀ pid₀ _)]; exact inv.prodPC r j
            ringPC := fun r pid t => by
              dsimp [rs', updRS]
              by_cases hm : r = r₀ ∧ pid = pid₀ ∧ t = (thr0 hT)
              · obtain ⟨rfl, rfl, rfl⟩ := hm; simp [Function.update_self, ringCursorAt]
              · dsimp only; rw [Function.update_of_ne (fun e => hm (ringThr_inj e)), if_neg hm]; exact inv.ringPC r pid t
            barCount := fun r pid => by
              change Counter.value (fun _ => 0) ((s.history ++ [Occurrence.issued _ _]).filterMap Occurrence.event?) (ctaBar r pid) = _
              rw [counterValue_append_issued]; simp only [sigSetEm, Event.bump?]
              rw [if_neg (by simp [ctaBar]), barCount_eq inv r pid]
              by_cases hm : r = r₀ ∧ pid = pid₀
              · obtain ⟨rfl, rfl⟩ := hm
                have hf : (fun t : Fin T => rs' r pid t) = fun t => if t = (thr0 hT) then 32 else rs r pid t := by funext t; dsimp [rs', updRS]; simp
                exact (sum_barArr_update_eq (rs r pid) (thr0 hT) 32 (by simp [hval, barArrOfStep])).symm.trans (by simp [hf])
              · refine Finset.sum_congr rfl fun t _ => ?_; dsimp [rs', updRS]; rw [if_neg (fun h' => hm ⟨h'.1, h'.2.1⟩)]
            barArrTrace := fun r pid t => by
              rw [barArrivalsIn_append_full, inv.barArrTrace r pid t]
              simp only [Occurrence.event?, sigSetEm, Event.bump?, ctaBar, Option.some.injEq, Bump.mk.injEq,
                reduceCtorEq, and_false, ↓reduceIte, Nat.add_zero]
              dsimp [rs', updRS]; split_ifs with hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [hval, barArrOfStep]; rfl
            barSync1 := fun r pid t₁ t₂ h => le_trans (inv.barSync1 r pid t₁ t₂ ((hge_ne 6 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync2 := fun r pid t₁ t₂ h => le_trans (inv.barSync2 r pid t₁ t₂ ((hge_ne 16 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync3 := fun r pid t₁ t₂ h => le_trans (inv.barSync3 r pid t₁ t₂ ((hge_ne 22 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync4 := fun r pid t₁ t₂ h => le_trans (inv.barSync4 r pid t₁ t₂ ((hge_ne 26 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            barSync5 := fun r pid t₁ t₂ h => le_trans (inv.barSync5 r pid t₁ t₂ ((hge_ne 36 (by omega) r pid t₁).mp h)) (hrs_ge r pid t₂)
            prodState := fun r => by
              have h1 := hmem_ne (cntAddr r) (by simp [cntAddr, symmSigAddr])
              have h2 := hmem_ne (flagAddr r) (by simp [flagAddr, symmSigAddr])
              dsimp only; rw [h1, h2]; exact inv.prodState r
            r0State := fun r => by
              have h1 : symmSigAddr (peer r) (peer r) ≠ symmSigAddr (peer r₀) r₀ := fun e => by
                obtain ⟨hpr, hseg⟩ := symmSigAddr_inj e; have := peer_inj hpr; subst this; exact peer_ne r hseg
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 8 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 8 (by omega)]
              dsimp only; rw [hfilt, hmem_ne _ (by simp [rsCntAddr, symmSigAddr]), hmem_ne _ h1]
              rcases inv.r0State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · exact .inl ⟨hlt, hc, hs, fun pid => by dsimp [rs', updRS]; split_ifs; exact .inr (by omega); exact hall pid⟩
              · exact .inr ⟨heq, pL, fun pid hne => (hge_ne 12 (by omega) r pid _).mpr (hoth pid hne), hc,
                  by simp only [hge_ne 12 (by omega)]; exact hs⟩
            r1State := fun r => by
              have hfilt : (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs' r pid (thr0 hT)) =
                  (Finset.univ.filter fun pid : Fin 2 => 28 ≤ rs r pid (thr0 hT)) := by ext pid; simp [hge_ne 28 (by omega)]
              dsimp only; rw [hfilt, hmem_ne (rsCntAddr r r) (by simp [rsCntAddr, symmSigAddr])]
              rcases inv.r1State r with ⟨hlt, hc, hs, hall⟩ | ⟨heq, pL, hoth, hc, hs⟩
              · by_cases hr : r = r₀
                · subst hr; rcases hall pid₀ with h27 | h32 <;> omega
                · exact .inl ⟨hlt, hc, by rw [hmem_ne _ (fun e => hr (peer_inj (symmSigAddr_inj e).1))]; exact hs,
                    fun pid => by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]; exact hall pid⟩
              · by_cases hr : r = r₀
                · subst hr
                  have hpL : pL = pid₀ := by by_contra hne; have := hoth pid₀ (Ne.symm hne); omega
                  subst hpL
                  exact .inr ⟨heq, pL, fun pid hne => by dsimp [rs', updRS]; rw [if_neg (fun hm => hne hm.2.1)]; exact hoth pid hne,
                    hc, by dsimp [rs', updRS]; simp [hmem_sig]⟩
                · have hpL' : rs' r pL (thr0 hT) = rs r pL (thr0 hT) := by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]
                  exact .inr ⟨heq, pL, fun pid hne => by dsimp [rs', updRS]; rw [if_neg (fun hm => hr hm.1)]; exact hoth pid hne,
                    hc, by rw [hmem_ne _ (fun e => hr (peer_inj (symmSigAddr_inj e).1))]; simp only [hpL']; exact hs⟩
            sig0ImpliesMem := fun r pid i hi => by
              rcases getElem?_append_one_cases hi with ⟨_, ho⟩ | ⟨_, he⟩
              · have h1 : symmSigAddr (peer r) (peer r) ≠ symmSigAddr (peer r₀) r₀ := fun e => by
                  obtain ⟨hpr, hseg⟩ := symmSigAddr_inj e; have := peer_inj hpr; subst this; exact peer_ne r hseg
                rw [hmem_ne _ h1]; exact inv.sig0ImpliesMem r pid i ho
              · obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1
                simp [sigSetEm, symmSigAddr] at he
                exact (peer_ne r (Fin.ext he)).elim
            prodLastRmwOrder := fun r jL hL => by
              obtain ⟨k, hk, hoth⟩ := inv.prodLastRmwOrder r jL hL
              exact ⟨k, getElem?_append_left_of_some hk, fun j' hne => by obtain ⟨m, hm, hm'⟩ := hoth j' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            r0LastRmwOrder := fun r pidL hL => by
              have hL0 : 8 ≤ rs r pidL (thr0 hT) ∧ rs r pidL (thr0 hT) ≤ 11 := by
                dsimp [rs', updRS] at hL; split_ifs at hL; omega; exact hL
              obtain ⟨k, hk, hoth⟩ := inv.r0LastRmwOrder r pidL hL0
              exact ⟨k, getElem?_append_left_of_some hk, fun p' hne => by obtain ⟨m, hm, hm'⟩ := hoth p' hne; exact ⟨m, hm, getElem?_append_left_of_some hm'⟩⟩
            flagImpliesProd := fun r pid t h => inv.flagImpliesProd r pid t ((hge_ne 2 (by omega) r pid t).mp h)
            sigImpliesR0 := fun r pid h pid' => le_trans (inv.sigImpliesR0 r pid ((hge_ne 18 (by omega) r pid _).mp h) pid') (hrs_ge _ _ _)
            gemmVal := fun r j slot pid t h1 => by rw [hmem_ne _ (by simp [gemmAddr, symmSigAddr])]; exact inv.gemmVal r j slot pid t h1
            symmVal := fun r pid t h => by rw [hmem_ne _ (by simp [symmBufAddr, symmSigAddr])]; exact inv.symmVal r pid t ((hge_ne 3 (by omega) r pid t).mp h)
            outVal := fun r pid t h => by rw [hmem_ne _ (by simp [outAddr, symmSigAddr])]; exact inv.outVal r pid t ((hge_ne 23 (by omega) r pid t).mp h)
            frame := fun p hp => by rw [hmem_ne p (fun e => hp (or_r (.inr (.inr (.inr (.inl ⟨peer r₀, r₀, e⟩))))))]; exact inv.frame p hp
            ms := ptMilestones_append inv.ms (fun _ _ => le_refl _) (fun _ _ h => h) (fun _ _ h => h) hrs_ge
              (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨r₀, pid₀, rfl, by dsimp [rs', updRS]; simp⟩))))))))))))))))
              (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim) (fun _ _ h h0 => (h0 h).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 2 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 3 (by omega) r pid t).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 6 (by omega) r pid t).mp h)).elim)
              (fun r pid h h0 => (h0 ((hge_ne 8 (by omega) r pid _).mp h)).elim)
              (fun r pidL hall hL h0 => (h0 ⟨fun p hne => (hge_ne 12 (by omega) r p _).mp (hall p hne),
                (hge_ne 12 (by omega) r pidL _).mp hL⟩).elim)
              (fun r pid h h0 => (h0 ((hge_ne 18 (by omega) r pid _).mp h)).elim)
              (fun r pid t h h0 => (h0 ((hge_ne 22 (by omega) r pid t).mp h)).elim)
              (fun _ _ he => by cases he)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => (prodAgent_ne_ringThr _ _ _ _ _ (Occurrence.issued.inj he).1.symm).elim)
              (fun _ _ he => by cases he)
              (fun _ _ _ he => by simp [sigSetEm, waitFlagEm] at he)
              (fun _ _ _ he => by cases he)
              (fun _ _ _ he => by simp [sigSetEm, barArrEm] at he)
              (fun _ _ he => by simp [sigSetEm, rsCntRmwEm] at he)
              (fun r pid he => by
                obtain ⟨rfl, rfl, _⟩ := ringThr_inj (Occurrence.issued.inj he).1.symm
                simp [sigSetEm, symmSigAddr] at he
                exact (peer_ne r (Fin.ext he).symm).elim)
              (fun _ _ he => by simp [sigSetEm, waitSigEm] at he)
              (fun _ _ he => by simp [sigSetEm, barArrEm] at he)
              (fun _ _ _ he => by cases he)
          }⟩
/-- Firing any ring consumer thread group step (`rs` odd in `1..35`). -/
private theorem ring_fire_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → PTPC}
    {final : Machine} {vs : List (Option MemCell)}
    (atPC : s.pc (ringThr r₀ pid₀ t₀) = some (.waiting h tl k))
    (events : FireGroup (ringPTLaunch T persist reach w vals) (ringThr r₀ pid₀ t₀) s.toMachine (h :: tl) final vs) :
    PTInv T hT persist vals s₀
      { mem := final.mem, pc := Function.update s.pc (ringThr r₀ pid₀ t₀) (some (.ready (k vs))),
        history := final.history, pending := final.pending } := by
  have hpc := inv.ringPC r₀ pid₀ t₀; rw [atPC] at hpc
  rcases ringCursorAt_waiting_cases hpc with
    hval | hval | hval | hval | hval | hval | hval | hval | hval |
    hval | hval | hval | hval | hval | hval | hval | hval | hval
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_waitFlag inv hval events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barArr_helper inv (.inl hval) (by simp [hval, ringCursorAt]) events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barWait_helper inv (.inl ⟨rfl, hval, rfl⟩) (by split_ifs <;> rfl) events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_r0RsRmw inv hval events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_fence0 inv hval events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_r0Signal inv hval events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barArr_helper inv (.inr (.inl hval)) (by simp [hval, ringCursorAt]) events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barWait_helper inv (.inr (.inl ⟨rfl, hval, rfl⟩)) (by split_ifs <;> rfl) events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_waitSig inv hval events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barArr_helper inv (.inr (.inr (.inl hval))) (by simp [hval, ringCursorAt]) events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barWait_helper inv (.inr (.inr (.inl ⟨rfl, hval, rfl⟩))) rfl events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barArr_helper inv (.inr (.inr (.inr (.inl hval)))) (by simp [hval, ringCursorAt]) events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barWait_helper inv (.inr (.inr (.inr (.inl ⟨rfl, hval, rfl⟩)))) (by split_ifs <;> rfl) events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_r1RsRmw inv hval events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_fence1 inv hval events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_r1Signal inv hval events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barArr_helper inv (or_r (.inr (.inr (.inr hval)))) (by simp [hval, ringCursorAt]) events
  · rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
    obtain ⟨rfl, rfl, rfl⟩ := hpc; exact ring_fire_barWait_helper inv (or_r (.inr (.inr (.inr ⟨rfl, hval, rfl⟩)))) rfl events

/-! ## 7. Main `ptInv_step` and `ptInv_run` -/

theorem ptInv_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s u : Config PTPC} {ch : Choice}
    (hinv : PTInv T hT persist vals s₀ s)
    (st : step (ringPTLaunch T persist reach w vals) s ch u) :
    PTInv T hT persist vals s₀ u := by
  obtain ⟨ps, rs, inv⟩ := hinv
  cases st with
  | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← hout, inv.noPending] at this; cases this
  | @segment a pc seg mem' atPC hseg _ _ hrun =>
    subst hseg
    cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      cases who with
      | prod r j => exact prod_seg_step inv atPC hrun
      | ring r pid t => exact ring_seg_step inv atPC hrun
  | @fire a h tl k final vs atPC _ events =>
    cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      cases who with
      | prod r j => exact prod_fire_step inv atPC events
      | ring r pid t => exact ring_fire_step inv atPC events

theorem ptInv_run {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀) {sched : Schedule} {f : Config PTPC}
    (hrun : Run (ringPTLaunch T persist reach w vals) ((ringPTLaunch T persist reach w vals).initial s₀) sched f) :
    PTInv T hT persist vals s₀ f := by
  have go : ∀ {s f : Config PTPC} {cs}, Run (ringPTLaunch T persist reach w vals) s cs f →
      PTInv T hT persist vals s₀ s → PTInv T hT persist vals s₀ f := by
    intro s f cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (ptInv_step inv st)
  exact go hrun (ptInv_init hclr)

end

#axiomsClean ptInv_init
#axiomsClean ptInv_step
#axiomsClean ptInv_run

end VeriTile.Bench.MoeReduceRS.RingPerThread
