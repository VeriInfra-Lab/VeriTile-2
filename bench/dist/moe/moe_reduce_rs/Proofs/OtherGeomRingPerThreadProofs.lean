import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadDRF
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1968 (#1590 Parts 2+4): Per-Thread Parametric Ring Progress, Completion & End-to-End Correctness

Proves the remaining headline judgments on `ringPTGeomLaunch` for **arbitrary** `G : D4Geom`
(`numRanks ≥ 2`, multi-token, multi-N, multi-chunk, `numRingCtas ≥ 1` including the host's 6,
`numProdPerChunk ≥ 1`) and **arbitrary** `T ≥ 2` threads per ring CTA with explicit `T`-member
`__syncthreads()` phase barriers (`RoundEdge`, zero `CountingEdge`s):

1. `ringPTGeom_can_complete`: `CanCompleteFromEveryPrefix` (**zero** A21/A22 trust assumptions),
   by strong induction on the global stage measure `ptGeomMeasure` using global-minimum progress
   over `Fin G.numRanks × Fin G.numRingCtas × Fin T`.
2. `ringPTGeom_completes`: `Completes` under A21 + A22 only.
3. `ringPTGeom_implements_all`: `ImplementsAll` against `Reference.output` in ring reduction
   order `G.ringReduceOrder`, producer counter reset `cntAddr = 0`, and non-D4 frame preservation,
   under A21 + A22 only.
4. `ringPTGeom_chunk_noninterference`: cross-chunk output non-interference under A21 + A22 only.
5. `ringPTGeom_bf16_exact_coordinate`: multi-rank software BF16 exactness under A21 + A22 only.

These unsigned theorems sit **beside** the six unchanged signed D4 rows and signed `OtherGeom*`
rows `303–310` (`REPORT.md`).
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

/-! ## 1. Linear Stage Decoders & Injectivity -/

/-- Remaining producer steps (`6` and `7` are both terminal `none`, hence `0`). -/
private def prodRem (k : Nat) : Nat :=
  match k with
  | 0 => 6
  | 1 => 5
  | 2 => 4
  | 3 => 3
  | 4 => 2
  | 5 => 1
  | _ => 0

private theorem prodRem_zero_iff {k : Nat} : prodRem k = 0 ↔ 6 ≤ k := by
  rcases k with _ | _ | _ | _ | _ | _ | k' <;> simp [prodRem]

private def prodRemOfCursor {G : D4Geom} : Option (Cursor (RingPTPC G)) → Nat
  | some (.ready .prodStore) => 6
  | some (.waiting _ _ _) => 5
  | some (.ready .prodSetFlag) => 4
  | some (.ready .prodResetCnt) => 2
  | some (.ready .prodDone) => 1
  | _ => 0

private theorem prodRem_eq_of_cursor_eq {G : D4Geom} {persist : Bool} {r : Fin G.numRanks}
    {ch : Fin G.nChunks} {p : Fin G.numProdPerChunk} {k₁ k₂ : Nat}
    (h : prodCursorAt G persist r ch p k₁ = prodCursorAt G persist r ch p k₂) :
    prodRem k₁ = prodRem k₂ := by
  have hc : ∀ k, k ≠ 3 → prodRemOfCursor (prodCursorAt G persist r ch p k) = prodRem k := by
    intro k hk; rcases k with _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt, prodRemOfCursor, prodRem] at hk ⊢
  by_cases h1 : k₁ = 3 <;> by_cases h2 : k₂ = 3
  · rw [h1, h2]
  · rw [h1] at h
    rcases k₂ with _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt, flagSetEm, cntRmwEm] at h h2
  · rw [h2] at h
    rcases k₁ with _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt, flagSetEm, cntRmwEm] at h h1
  · rw [← hc k₁ h1, ← hc k₂ h2, h]

/-- Total left-inverse decoder for `ringCursorAt G T r pid thr` on valid stages. -/
private def ringCursorDecode (G : D4Geom) (T : Nat) : Option (Cursor (RingPTPC G)) → Nat
  | none => G.nChunks * chunkStride G + 1
  | some (.ready (.rWaitFlag ch)) => ch.val * chunkStride G
  | some (.ready (.rWaitSig ch rid)) => roundBase G ch rid
  | some (.ready (.rBarAArr ch rid)) => roundBase G ch rid + 2
  | some (.ready (.rBarAWait ch rid)) => roundBase G ch rid + 4
  | some (.ready (.rCompute ch rid)) => roundBase G ch rid + 6
  | some (.ready (.rBarBWait ch rid)) => roundBase G ch rid + 8
  | some (.ready (.rRsRmw ch rid)) => roundBase G ch rid + 10
  | some (.ready (.rFence ch rid)) => roundBase G ch rid + 12
  | some (.ready (.rSignal ch rid)) => roundBase G ch rid + 14
  | some (.ready (.rBarCArr ch rid)) => roundBase G ch rid + 16
  | some (.ready (.rBarCWait ch rid)) => roundBase G ch rid + 18
  | some (.ready .rDone) => G.nChunks * chunkStride G
  | some (.waiting e _ cont) =>
      match e.event, cont [] with
      | .wait (.word _) _ _ _, .rCompute ch _ => ch.val * chunkStride G + 1
      | .wait (.word _) _ _ _, .rBarAArr ch rid => roundBase G ch rid + 1
      | .bump _, .rBarAWait ch rid => roundBase G ch rid + 3
      | .wait (.phase _ _) _ _ _, .rCompute ch rid => roundBase G ch rid + 5
      | .bump _, .rBarBWait ch rid => roundBase G ch rid + 7
      | .wait (.phase _ _) _ _ _, .rRsRmw ch rid => roundBase G ch rid + 9
      | .wait (.phase _ _) _ _ _, .rBarCArr ch rid => roundBase G ch rid + 9
      | .bump b, .rBarCArr ch rid =>
          match b.op with
          | .add => roundBase G ch rid + 11
          | .set => roundBase G ch rid + 15
      | .fence _, .rSignal ch rid => roundBase G ch rid + 13
      | .bump _, .rBarCWait ch rid => roundBase G ch rid + 17
      | .wait (.phase _ _) _ n _, _ =>
          let m := n / T
          let chv := (m - 1) / barriersPerChunk G
          let ridv := ((m - 1) % barriersPerChunk G - 1) / 3
          chv * chunkStride G + 2 + ridv * 20 + 19
      | _, _ => 0
  | _ => 0

private theorem ringCursorDecode_left_inv {G : D4Geom} {T : Nat} (hT : 2 ≤ T)
    {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {thr : Fin T} {k : Nat}
    (hk : k ≤ G.nChunks * chunkStride G + 1)
    (hno0 : ∀ ch : Fin G.nChunks, ¬ (ch.val * chunkStride G + 2 ≤ k ∧ k < ch.val * chunkStride G + 8))
    (hskip : thr.val ≠ 0 → ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      k ≠ roundBase G ch rid ∧ k ≠ roundBase G ch rid + 1 ∧
      ¬ (roundBase G ch rid + 10 ≤ k ∧ k < roundBase G ch rid + 16)) :
    ringCursorDecode G T (ringCursorAt G T r pid thr k) = k := by
  cases hc : ringCursorAt G T r pid thr k with
  | none =>
    have h1 := (ringCursorAt_eq_none_iff G T r pid thr hk).mp hc
    simp [ringCursorDecode, h1]
  | some cur =>
    cases cur with
    | ready pc =>
      rcases ringCursorAt_ready_cases hk hno0 hskip hc with
        ⟨ch, hk_eq, rfl⟩ | ⟨ch, rid, hr⟩ | ⟨hk_eq, rfl⟩
      · simp [ringCursorDecode, hk_eq]
      · rcases hr with ⟨_, _, hk_eq, rfl⟩ | ⟨_, hk_eq, rfl⟩ | ⟨_, hk_eq, rfl⟩ |
          ⟨hk_eq, rfl⟩ | ⟨hk_eq, rfl⟩ | ⟨_, hk_eq, rfl⟩ | ⟨_, hk_eq, rfl⟩ |
          ⟨_, hk_eq, rfl⟩ | ⟨hk_eq, rfl⟩ | ⟨hk_eq, rfl⟩ <;>
          simp [ringCursorDecode, hk_eq]
      · simp [ringCursorDecode, hk_eq]
    | waiting e es cont =>
      rcases ringCursorAt_waiting_cases hk hno0 hskip hc with
        ⟨ch, hk_eq, rfl, rfl, rfl⟩ | ⟨ch, rid, hw⟩
      · simp [ringCursorDecode, waitFlagEm, hk_eq]
      · rcases hw with ⟨_, _, hk_eq, rfl, rfl, rfl⟩ | ⟨_, hk_eq, rfl, rfl, rfl⟩ |
          ⟨_, hk_eq, rfl, rfl, rfl⟩ | ⟨hk_eq, rfl, rfl, rfl⟩ | ⟨hk_eq, rfl, rfl, rfl⟩ |
          ⟨_, hk_eq, rfl, rfl, rfl⟩ | ⟨_, hk_eq, rfl, rfl, rfl⟩ | ⟨_, hk_eq, rfl, rfl, rfl⟩ |
          ⟨hk_eq, rfl, rfl, rfl⟩ | ⟨hk_eq, rfl, rfl, rfl⟩
        · simp [ringCursorDecode, waitSigEm, hk_eq]
        · simp [ringCursorDecode, barArrEm, hk_eq]
        · simp [ringCursorDecode, barWaitEm, ctaBar, hk_eq]
        · simp [ringCursorDecode, barArrEm, hk_eq]
        · by_cases h0 : thr.val = 0
          · simp [ringCursorDecode, barWaitEm, ctaBar, h0, hk_eq]
          · simp [ringCursorDecode, barWaitEm, ctaBar, beq_false_of_ne h0, hk_eq]
        · simp [ringCursorDecode, rsCntRmwEm, rsCntCont, hk_eq]
        · simp [ringCursorDecode, fenceEm, hk_eq]
        · simp [ringCursorDecode, sigSetEm, hk_eq]
        · simp [ringCursorDecode, barArrEm, hk_eq]
        · have hnext_ne : ringNextPC G thr ch rid ≠ .rCompute ch rid ∧
              ringNextPC G thr ch rid ≠ .rRsRmw ch rid ∧ ringNextPC G thr ch rid ≠ .rBarCArr ch rid := by
            unfold ringNextPC; split_ifs <;> simp
          have hTpos : 0 < T := by omega
          have hm : (barRoundC G ch rid * T) / T = barRoundC G ch rid := Nat.mul_div_cancel _ hTpos
          have hb_lt : 3 * rid.val + 1 < barriersPerChunk G := by
            unfold barriersPerChunk; have := rid.isLt; omega
          have hsub : barRoundC G ch rid - 1 = ch.val * barriersPerChunk G + (3 * rid.val + 1) := by
            unfold barRoundC; omega
          have hchv : (barRoundC G ch rid - 1) / barriersPerChunk G = ch.val := by
            rw [hsub, Nat.add_comm, Nat.add_mul_div_right _ _ (barriersPerChunk_pos G),
                Nat.div_eq_of_lt hb_lt, Nat.zero_add]
          have hmod : (barRoundC G ch rid - 1) % barriersPerChunk G = 3 * rid.val + 1 := by
            rw [hsub, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb_lt]
          have hridv : ((barRoundC G ch rid - 1) % barriersPerChunk G - 1) / 3 = rid.val := by
            rw [hmod]; omega
          have hdec : ringCursorDecode G T (some (.waiting (barWaitEm G T r pid thr (barRoundC G ch rid)) []
              (fun _ => ringNextPC G thr ch rid))) = roundBase G ch rid + 19 := by
            unfold ringNextPC
            split_ifs <;>
              (dsimp only [ringCursorDecode, barWaitEm, ctaBar]
               rw [hm, hchv, hridv]; rfl)
          rw [hdec, hk_eq]

private theorem ringCursorAt_inj {G : D4Geom} {T : Nat} (hT : 2 ≤ T)
    {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {thr : Fin T} {k₁ k₂ : Nat}
    (hk₁ : k₁ ≤ G.nChunks * chunkStride G + 1) (hk₂ : k₂ ≤ G.nChunks * chunkStride G + 1)
    (hno0₁ : ∀ ch : Fin G.nChunks, ¬ (ch.val * chunkStride G + 2 ≤ k₁ ∧ k₁ < ch.val * chunkStride G + 8))
    (hno0₂ : ∀ ch : Fin G.nChunks, ¬ (ch.val * chunkStride G + 2 ≤ k₂ ∧ k₂ < ch.val * chunkStride G + 8))
    (hskip₁ : thr.val ≠ 0 → ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      k₁ ≠ roundBase G ch rid ∧ k₁ ≠ roundBase G ch rid + 1 ∧
      ¬ (roundBase G ch rid + 10 ≤ k₁ ∧ k₁ < roundBase G ch rid + 16))
    (hskip₂ : thr.val ≠ 0 → ∀ (ch : Fin G.nChunks) (rid : Fin G.numRanks),
      k₂ ≠ roundBase G ch rid ∧ k₂ ≠ roundBase G ch rid + 1 ∧
      ¬ (roundBase G ch rid + 10 ≤ k₂ ∧ k₂ < roundBase G ch rid + 16))
    (h : ringCursorAt G T r pid thr k₁ = ringCursorAt G T r pid thr k₂) : k₁ = k₂ := by
  have h1 := ringCursorDecode_left_inv (r := r) (pid := pid) hT hk₁ hno0₁ hskip₁
  have h2 := ringCursorDecode_left_inv (r := r) (pid := pid) hT hk₂ hno0₂ hskip₂
  rw [← h1, h, h2]

/-! ## 2. Global Stage Progress Measure (`ptGeomMeasure`) -/

private def ptGeomMeasure (G : D4Geom) (T : Nat)
    (ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat)
    (rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat) : Nat :=
  (∑ r : Fin G.numRanks, ∑ ch : Fin G.nChunks, ∑ p : Fin G.numProdPerChunk, prodRem (ps r ch p)) +
  (∑ r : Fin G.numRanks, ∑ pid : Fin G.numRingCtas, ∑ thr : Fin T,
    (G.nChunks * chunkStride G + 1 - rs r pid thr))

private theorem sum_prodRem_lt_of_single {G : D4Geom}
    {ps' ps : Fin G.numRanks → Fin G.nChunks → Fin G.numProdPerChunk → Nat}
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk}
    (hlt : prodRem (ps' r₀ ch₀ p₀) < prodRem (ps r₀ ch₀ p₀))
    (hoth : ∀ r ch p, (r ≠ r₀ ∨ ch ≠ ch₀ ∨ p ≠ p₀) → prodRem (ps' r ch p) = prodRem (ps r ch p)) :
    (∑ r, ∑ ch, ∑ p, prodRem (ps' r ch p)) < ∑ r, ∑ ch, ∑ p, prodRem (ps r ch p) := by
  refine Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun ch _ => Finset.sum_le_sum fun p _ => ?_)
    ⟨r₀, Finset.mem_univ _, Finset.sum_lt_sum (fun ch _ => Finset.sum_le_sum fun p _ => ?_)
      ⟨ch₀, Finset.mem_univ _, Finset.sum_lt_sum (fun p _ => ?_) ⟨p₀, Finset.mem_univ _, hlt⟩⟩⟩
  · by_cases h : r = r₀ ∧ ch = ch₀ ∧ p = p₀
    · rcases h with ⟨rfl, rfl, rfl⟩; omega
    · have hne : r ≠ r₀ ∨ ch ≠ ch₀ ∨ p ≠ p₀ := by tauto
      rw [hoth r ch p hne]
  · by_cases h : ch = ch₀ ∧ p = p₀
    · rcases h with ⟨rfl, rfl⟩; omega
    · have hne : r₀ ≠ r₀ ∨ ch ≠ ch₀ ∨ p ≠ p₀ := by tauto
      rw [hoth r₀ ch p hne]
  · by_cases hp : p = p₀
    · subst hp; omega
    · rw [hoth r₀ ch₀ p (.inr (.inr hp))]

private theorem sum_ringRem_lt_of_single {G : D4Geom} {T : Nat}
    {rs' rs : Fin G.numRanks → Fin G.numRingCtas → Fin T → Nat}
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numRingCtas} {thr₀ : Fin T}
    (hlt : G.nChunks * chunkStride G + 1 - rs' r₀ pid₀ thr₀ <
           G.nChunks * chunkStride G + 1 - rs r₀ pid₀ thr₀)
    (hoth : ∀ r pid thr, (r ≠ r₀ ∨ pid ≠ pid₀ ∨ thr ≠ thr₀) → rs' r pid thr = rs r pid thr) :
    (∑ r, ∑ pid, ∑ thr, (G.nChunks * chunkStride G + 1 - rs' r pid thr)) <
    ∑ r, ∑ pid, ∑ thr, (G.nChunks * chunkStride G + 1 - rs r pid thr) := by
  refine Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun pid _ => Finset.sum_le_sum fun thr _ => ?_)
    ⟨r₀, Finset.mem_univ _, Finset.sum_lt_sum (fun pid _ => Finset.sum_le_sum fun thr _ => ?_)
      ⟨pid₀, Finset.mem_univ _, Finset.sum_lt_sum (fun thr _ => ?_) ⟨thr₀, Finset.mem_univ _, hlt⟩⟩⟩
  · by_cases h : r = r₀ ∧ pid = pid₀ ∧ thr = thr₀
    · rcases h with ⟨rfl, rfl, rfl⟩; omega
    · have hne : r ≠ r₀ ∨ pid ≠ pid₀ ∨ thr ≠ thr₀ := by tauto
      rw [hoth r pid thr hne]
  · by_cases h : pid = pid₀ ∧ thr = thr₀
    · rcases h with ⟨rfl, rfl⟩; omega
    · have hne : r₀ ≠ r₀ ∨ pid ≠ pid₀ ∨ thr ≠ thr₀ := by tauto
      rw [hoth r₀ pid thr hne]
  · by_cases ht : thr = thr₀
    · subst ht; omega
    · rw [hoth r₀ pid₀ thr (.inr (.inr ht))]

/-! ## 3. Single-Step Existence & Measure Decrease (Producers and Global-Minimum Ring Thread) -/

private theorem prod_step_exists {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals s₀ c ps rs}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    (r₀ : Fin G.numRanks) (ch₀ : Fin G.nChunks) (p₀ : Fin G.numProdPerChunk)
    {cur : Cursor (RingPTPC G)} (hcur : c.pc (prodAgent G r₀ ch₀ p₀) = some cur) :
    ∃ c', step (ringPTGeomLaunch G T hT persist reach w vals) c (.agent (prodAgent G r₀ ch₀ p₀)) c' := by
  have hnoIF := ptGeomInv_no_inFlight inv
  have hnoPF := ptGeomInv_no_pendingFence inv
  have hpc := inv.prodPC r₀ ch₀ p₀
  rw [hcur] at hpc
  have hprog : (ringPTGeomLaunch G T hT persist reach w vals).program (prodAgent G r₀ ch₀ p₀) =
      prodProg G persist vals r₀ ch₀ p₀ := by
    unfold ringPTGeomLaunch; dsimp only
    rw [show prodAgent G r₀ ch₀ p₀ = (PTGeomWho.prod (T := T) r₀ ch₀ p₀).agent from rfl, ptGeomWho?_agent]
  cases cur with
  | ready pc =>
    have hpc_cases : pc = .prodStore ∨ pc = .prodSetFlag ∨ pc = .prodResetCnt ∨ pc = .prodDone := by
      rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
        (rw [hv] at hpc; simp [prodCursorAt] at hpc; try tauto)
    rcases hpc_cases with rfl | rfl | rfl | rfl
    · refine ⟨_, step.segment hcur rfl (by rw [hprog]; rfl) (fun q hq => ⟨?_, hnoIF q⟩) (by rw [hprog]; rfl)⟩
      rw [hprog] at hq
      simp only [prodProg, prodStoreSeg, mkThreadGlobalSeg, Set.mem_union,
        Set.mem_empty_iff_false, false_or, Set.mem_setOf_eq] at hq
      obtain ⟨⟨seg, t, slot, cl⟩, hd⟩ := Option.isSome_iff_exists.mp hq
      have hqeq := (decodeGemm_eq_some_iff.mp hd).1
      rw [hqeq]; simp [AccessibleAt, Accessible, gemmAddr, prodAgent, prodCta, Agent.rankOf]
    · exact ⟨_, step.segment hcur rfl (by rw [hprog]; rfl)
        (fun q hq => by rw [hprog] at hq; simp [prodProg, thrIdleSeg, mkThreadGlobalSeg] at hq)
        (by rw [hprog]; rfl)⟩
    · refine ⟨_, step.segment hcur rfl (by rw [hprog]; rfl) (fun q hq => ⟨?_, hnoIF q⟩) (by rw [hprog]; rfl)⟩
      rw [hprog] at hq
      simp only [prodProg, prodResetSeg, mkThreadGlobalSeg, Set.mem_union,
        Set.mem_empty_iff_false, false_or, Set.mem_setOf_eq, beq_iff_eq] at hq
      rw [hq]; simp [AccessibleAt, Accessible, cntAddr, prodAgent, prodCta, Agent.rankOf]
    · exact ⟨_, step.segment hcur rfl (by rw [hprog]; rfl)
        (fun q hq => by rw [hprog] at hq; simp [prodProg, thrIdleSeg, mkThreadGlobalSeg] at hq)
        (by rw [hprog]; rfl)⟩
  | waiting h t cont =>
    have hw_cases : (h = cntRmwEm G r₀ ch₀ p₀ ∧ t = [] ∧ cont = prodCntCont G) ∨
        (h = flagSetEm G persist r₀ ch₀ p₀ ∧ t = [] ∧ cont = fun _ => .prodResetCnt) := by
      rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
        (rw [hv] at hpc; simp [prodCursorAt] at hpc; try tauto)
    rcases hw_cases with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
    · have hmc : ∃ old, c.count? (ringPTGeomLaunch G T hT persist reach w vals).initialCount
          (.word (G.cntAddr r₀ ch₀)) = some old := by
        rcases inv.prodState r₀ ch₀ with ⟨_, _, hm, _⟩ | ⟨_, _, _, _, hm, _⟩ <;>
          exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
      obtain ⟨old, hold⟩ := hmc
      exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
        (FireGroup.cons (fun _ q _ hq => by
          simp [cntRmwEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]
          simp [AccessibleAt, Accessible, cntAddr, cntRmwEm, prodAgent, prodCta, Agent.rankOf])
          (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ old (fun _ => hold)) (FireGroup.nil _))⟩
    · exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
        (FireGroup.cons (fun _ q _ hq => by
          simp [flagSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]
          simp [AccessibleAt, Accessible, flagAddr, flagSetEm, prodAgent, prodCta, Agent.rankOf])
          (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))⟩

private theorem prod_step_measure_lt {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals s₀ c c' ps rs}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {r₀ : Fin G.numRanks} {ch₀ : Fin G.nChunks} {p₀ : Fin G.numProdPerChunk}
    (hlt6 : ps r₀ ch₀ p₀ < 6)
    (stp : step (ringPTGeomLaunch G T hT persist reach w vals) c (.agent (prodAgent G r₀ ch₀ p₀)) c') :
    ∃ ps' rs', PTGeomInvAt G T hT persist vals s₀ c' ps' rs' ∧
      ptGeomMeasure G T ps' rs' < ptGeomMeasure G T ps rs := by
  obtain ⟨ps', rs', inv'⟩ := ptGeomInv_step ⟨ps, rs, inv⟩ stp
  have hpc_oth : ∀ a, a ≠ prodAgent G r₀ ch₀ p₀ → c'.pc a = c.pc a := fun a hne => by
    cases stp <;> simp [Function.update_of_ne hne]
  have hrs_eq : ∀ r pid thr, rs' r pid thr = rs r pid thr := fun r pid thr => by
    have hcur := hpc_oth (ringThr G r pid thr) (prodAgent_ne_ringThr r₀ ch₀ p₀ r pid thr).symm
    rw [inv'.ringPC, inv.ringPC] at hcur
    exact ringCursorAt_inj hT (inv'.rsBound r pid thr) (inv.rsBound r pid thr)
      (inv'.ringNoWait0 r pid thr) (inv.ringNoWait0 r pid thr)
      (fun hne ch rid => inv'.nonZeroSkip r pid thr ch rid hne)
      (fun hne ch rid => inv.nonZeroSkip r pid thr ch rid hne) hcur
  have hps_oth : ∀ r ch p, (r ≠ r₀ ∨ ch ≠ ch₀ ∨ p ≠ p₀) →
      prodRem (ps' r ch p) = prodRem (ps r ch p) := fun r ch p hne => by
    have hnea : prodAgent G r ch p ≠ prodAgent G r₀ ch₀ p₀ := fun h => by
      obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj h; rcases hne with h | h | h <;> exact h rfl
    have hcur := hpc_oth (prodAgent G r ch p) hnea
    rw [inv'.prodPC, inv.prodPC] at hcur
    exact prodRem_eq_of_cursor_eq hcur
  have hrem_lt : prodRem (ps' r₀ ch₀ p₀) < prodRem (ps r₀ ch₀ p₀) := by
    have h1 := inv'.prodPC r₀ ch₀ p₀
    have h2 := inv.prodPC r₀ ch₀ p₀
    have hprog : (ringPTGeomLaunch G T hT persist reach w vals).program (prodAgent G r₀ ch₀ p₀) =
        prodProg G persist vals r₀ ch₀ p₀ := by
      unfold ringPTGeomLaunch; dsimp only
      rw [show prodAgent G r₀ ch₀ p₀ = (PTGeomWho.prod (T := T) r₀ ch₀ p₀).agent from rfl, ptGeomWho?_agent]
    cases stp with
    | @segment a pc seg mem' atPC _ _ _ _ =>
      rw [atPC] at h2; simp only [Function.update_self, hprog] at h1
      rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
        (rw [hv] at h2 hlt6; simp [prodCursorAt] at h2; try omega)
      · subst h2; simp [prodProg, Next.cursor] at h1
        have := prodRem_eq_of_cursor_eq (h1.symm.trans (show prodCursorAt G persist r₀ ch₀ p₀ 1 = _ from rfl).symm)
        simp [prodRem] at this ⊢; omega
      · subst h2; simp [prodProg, Next.cursor] at h1
        have := prodRem_eq_of_cursor_eq (h1.symm.trans (show prodCursorAt G persist r₀ ch₀ p₀ 3 = _ from rfl).symm)
        simp [prodRem] at this ⊢; omega
      · subst h2; simp [prodProg, Next.cursor] at h1
        have := prodRem_eq_of_cursor_eq (h1.symm.trans (show prodCursorAt G persist r₀ ch₀ p₀ 7 = _ from rfl).symm)
        simp [prodRem] at this ⊢; omega
      · subst h2; simp [prodProg, Next.cursor] at h1
        have := prodRem_eq_of_cursor_eq (h1.symm.trans (show prodCursorAt G persist r₀ ch₀ p₀ 6 = _ from rfl).symm)
        simp [prodRem] at this ⊢; omega
    | @fire a e es cont final vals' atPC _ _ =>
      rw [atPC] at h2; simp only [Function.update_self] at h1
      rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;>
        (rw [hv] at h2 hlt6; simp [prodCursorAt] at h2; try omega)
      · obtain ⟨rfl, rfl, rfl⟩ := h2
        have hcont : prodCntCont G vals' = .prodSetFlag ∨ prodCntCont G vals' = .prodDone := by
          cases vals' with
          | nil => exact .inr rfl
          | cons v vs =>
            cases v with
            | none => exact .inr rfl
            | some mc =>
              cases vs with
              | nil =>
                cases mc with
                | mk dt val =>
                  cases dt <;> simp [prodCntCont]
                  dsimp only [TileCarrier] at val
                  by_cases hl : val + 1 = G.numProdPerChunk <;> simp [hl]
              | cons _ _ => cases mc with | mk dt _ => cases dt <;> exact .inr rfl
        rcases hcont with hsf | hdn
        · rw [hsf] at h1
          have := prodRem_eq_of_cursor_eq (h1.symm.trans (show prodCursorAt G persist r₀ ch₀ p₀ 2 = _ from rfl).symm)
          simp [prodRem] at this ⊢; omega
        · rw [hdn] at h1
          have := prodRem_eq_of_cursor_eq (h1.symm.trans (show prodCursorAt G persist r₀ ch₀ p₀ 5 = _ from rfl).symm)
          simp [prodRem] at this ⊢; omega
      · obtain ⟨rfl, rfl, rfl⟩ := h2
        have := prodRem_eq_of_cursor_eq (h1.symm.trans (show prodCursorAt G persist r₀ ch₀ p₀ 4 = _ from rfl).symm)
        simp [prodRem] at this ⊢; omega
  refine ⟨ps', rs', inv', ?_⟩
  unfold ptGeomMeasure
  have hring_eq : (∑ r, ∑ pid, ∑ thr, (G.nChunks * chunkStride G + 1 - rs' r pid thr)) =
      ∑ r, ∑ pid, ∑ thr, (G.nChunks * chunkStride G + 1 - rs r pid thr) :=
    Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun pid _ =>
      Finset.sum_congr rfl fun thr _ => by rw [hrs_eq r pid thr]
  rw [hring_eq]
  exact Nat.add_lt_add_right (sum_prodRem_lt_of_single hrem_lt hps_oth) _

private theorem ring_ready_step_exists {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals s₀ c ps rs}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    (r₀ : Fin G.numRanks) (pid₀ : Fin G.numRingCtas) (thr₀ : Fin T)
    (pc : RingPTPC G) (hcur : c.pc (ringThr G r₀ pid₀ thr₀) = some (.ready pc)) :
    ∃ c', step (ringPTGeomLaunch G T hT persist reach w vals) c (.agent (ringThr G r₀ pid₀ thr₀)) c' := by
  have hnoIF := ptGeomInv_no_inFlight inv
  have hprog : (ringPTGeomLaunch G T hT persist reach w vals).program (ringThr G r₀ pid₀ thr₀) =
      ringThrProg G T hT r₀ pid₀ thr₀ := by
    unfold ringPTGeomLaunch; dsimp only
    rw [show ringThr G r₀ pid₀ thr₀ = (PTGeomWho.ring r₀ pid₀ thr₀).agent from rfl, ptGeomWho?_agent]
  cases pc with
  | rCompute ch rid =>
    refine ⟨_, step.segment hcur rfl (by rw [hprog]; rfl) (fun q hq => ⟨?_, hnoIF q⟩) (by rw [hprog]; rfl)⟩
    rw [hprog] at hq
    simp only [ringThrProg, ringComputeSeg, mkThreadGlobalSeg, Set.mem_union,
      Set.mem_setOf_eq] at hq
    rcases hq with (⟨t, cl, slot, _, _, rfl⟩ | ⟨_, t, cl, _, _, rfl⟩) | hq
    · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
    · simp [AccessibleAt, Accessible, ringPTGeomLaunch, isSymm, symmBufAddr]
    · by_cases hlast : rid.val + 1 = G.numRanks
      · simp only [beq_iff_eq.mpr hlast, ↓reduceIte] at hq
        obtain ⟨⟨t, cl⟩, hd⟩ := Option.isSome_iff_exists.mp hq
        rw [(decodeOutThr_eq_some_iff.mp hd).1]
        simp [AccessibleAt, Accessible, outAddr, ringThr, ringCta, Agent.rankOf]
      · simp only [beq_false_of_ne hlast, Bool.false_eq_true, ↓reduceIte] at hq
        obtain ⟨⟨t, cl⟩, hd⟩ := Option.isSome_iff_exists.mp hq
        rw [(decodeSymmBufThr_eq_some_iff.mp hd).1]
        simp [AccessibleAt, Accessible, ringPTGeomLaunch, isSymm, symmBufAddr]
  | _ =>
    exact ⟨_, step.segment hcur rfl (by rw [hprog]; rfl)
      (fun q hq => by rw [hprog] at hq; simp [ringThrProg, thrIdleSeg, mkThreadGlobalSeg] at hq)
      (by rw [hprog]; rfl)⟩

/-- Absence of execution faults (`¬ Fault`) along every reachable run of `ringPTGeomLaunch`
at **arbitrary** `G : D4Geom` and `T ≥ 2` (**zero** A21/A22 trust assumptions). -/
theorem ringPTGeom_no_fault (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀) :
    ∀ sched final,
      Run (ringPTGeomLaunch G T hT persist reach w vals)
        ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) sched final →
      ¬ Fault (ringPTGeomLaunch G T hT persist reach w vals) final := by
  intro sched c hrun hfault
  obtain ⟨ps, rs, inv⟩ := ptGeomInv_run hclr hrun
  rcases hfault with ⟨a, cur, hcur, hnostep, hbad⟩ | ⟨o, ho, _⟩
  · cases hw : ptGeomWho? G T a with
    | none => rw [inv.otherNone a hw] at hcur; cases hcur
    | some who =>
      have ha := eq_of_ptGeomWho? hw; subst ha
      cases who with
      | prod r ch p => exact hnostep (prod_step_exists inv r ch p hcur)
      | ring r pid thr =>
        dsimp only [PTGeomWho.agent] at hcur hnostep hbad
        cases cur with
        | ready pc => exact hnostep (ring_ready_step_exists inv r pid thr pc hcur)
        | waiting h t cont =>
          have hnoIF := ptGeomInv_no_inFlight inv
          have hnoPF := ptGeomInv_no_pendingFence inv
          have hpc := inv.ringPC r pid thr; rw [hcur] at hpc
          have hbar_wait_no_fault : ∀ m : Nat,
              h = barWaitEm G T r pid thr m → t = [] → False := by
            intro m hh ht; subst hh; subst ht
            by_cases hge : m * T ≤ Counter.value (fun _ => 0) c.trace (ctaBar G r pid)
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ _ _ hq => by simp [barWaitEm, Event.accesses, ctaBar] at hq)
                  (fun _ q _ _ => hnoIF q) (hnoPF _)
                  (Fire.wait _ _ _ _ _ (Counter.value (fun _ => 0) c.trace (ctaBar G r pid)) rfl
                    (by simp [Cmp.holds, hge])) (FireGroup.nil _))⟩
            · apply hbad
              refine ⟨by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl, ?_⟩
              exact ⟨[], barWaitEm G T r pid thr m, [], c.toMachine, [], rfl, FireGroup.nil _,
                (fun _ _ _ hq => by simp [barWaitEm, Event.accesses, ctaBar] at hq),
                (fun _ q _ _ => hnoIF q),
                Or.inr ⟨ctaBar G r pid, .ge, m * T, .atomic .cta .acquire,
                  Counter.value (fun _ => 0) c.trace (ctaBar G r pid), rfl, rfl, rfl, by simp [Cmp.holds, hge]⟩⟩
          have hbar_arr_no_fault :
              h = barArrEm G r pid thr → t = [] → False := by
            intro hh ht; subst hh; subst ht
            exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
              (FireGroup.cons (fun _ _ _ hq => by simp [barArrEm, Event.accesses, Bump.accesses, ctaBar] at hq)
                (fun _ q _ _ => hnoIF q) (hnoPF _)
                (Fire.bump _ _ (Counter.value (fun _ => 0) c.trace (ctaBar G r pid)) (fun _ => rfl))
                (FireGroup.nil _))⟩
          rcases ringCursorAt_waiting_cases (inv.rsBound r pid thr) (inv.ringNoWait0 r pid thr)
              (fun hne ch rid => inv.nonZeroSkip r pid thr ch rid hne) hpc.symm with
            ⟨ch, _, rfl, rfl, rfl⟩ | ⟨ch, rid, hw⟩
          · have hfl_val : c.mem.cell (G.flagAddr r ch) = .of .nat 0 ∨ c.mem.cell (G.flagAddr r ch) = .of .nat 1 := by
              rcases inv.prodState r ch with ⟨_, _, _, hm, _⟩ | ⟨_, pL, _, _, _, hm, _⟩
              · exact Or.inl hm
              · split at hm <;> [exact Or.inr hm; exact Or.inl hm]
            rcases hfl_val with h0 | h1
            · apply hbad
              refine ⟨by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl, ?_⟩
              exact ⟨[], waitFlagEm G r pid thr ch, [], c.toMachine, [], rfl, FireGroup.nil _,
                (fun _ q _ hq => by simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, waitFlagEm, ringThr, ringCta, Agent.rankOf, flagAddr]),
                (fun _ q _ _ => hnoIF q),
                Or.inr ⟨.word (G.flagAddr r ch), .eq, 1, .atomic .gpu .acquire, 0, rfl, rfl, by simp [Machine.count?, h0], by simp [Cmp.holds]⟩⟩
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, waitFlagEm, ringThr, ringCta, Agent.rankOf, flagAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _)
                  (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, h1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
          · rcases hw with ⟨hpos, _, _, rfl, rfl, rfl⟩ | ⟨_, _, rfl, rfl, rfl⟩ |
              ⟨_, _, rfl, rfl, rfl⟩ | ⟨_, rfl, rfl, rfl⟩ | ⟨_, rfl, rfl, rfl⟩ |
              ⟨_, _, rfl, rfl, rfl⟩ | ⟨_, _, rfl, rfl, rfl⟩ | ⟨_, _, rfl, rfl, rfl⟩ |
              ⟨_, rfl, rfl, rfl⟩ | ⟨_, rfl, rfl, rfl⟩
            · set rPrev := G.ringPrev r
              set ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
              have haddr_eq : G.symmSigAddr (G.ringPeer rPrev) ch (G.ringSegment rPrev ridPrev) =
                  G.symmSigAddr r ch (G.ringSegment r rid) := by
                rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r rid hpos]
              have hsig_val : c.mem.cell (G.symmSigAddr r ch (G.ringSegment r rid)) = .of .nat 0 ∨
                  c.mem.cell (G.symmSigAddr r ch (G.ringSegment r rid)) = .of .nat 1 := by
                rcases inv.ringState rPrev ch ridPrev with ⟨_, _, _, hm, _⟩ | ⟨_, _, _, _, _, (⟨_, hm, _⟩ | ⟨_, hm, _⟩)⟩ <;>
                  rw [haddr_eq] at hm
                · exact Or.inl hm
                · exact Or.inl hm
                · exact Or.inr hm
              rcases hsig_val with h0 | h1
              · apply hbad
                refine ⟨by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl, ?_⟩
                exact ⟨[], waitSigEm G r pid thr ch rid, [], c.toMachine, [], rfl, FireGroup.nil _,
                  (fun _ q _ hq => by simp [waitSigEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, ringPTGeomLaunch, isSymm, symmSigAddr]),
                  (fun _ q _ _ => hnoIF q),
                  Or.inr ⟨.word (G.symmSigAddr r ch (G.ringSegment r rid)), .eq, 1, .shmem .acquire, 0, rfl, rfl, by simp [Machine.count?, h0], by simp [Cmp.holds]⟩⟩
              · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                  (FireGroup.cons (fun _ q _ hq => by simp [waitSigEm, Event.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, ringPTGeomLaunch, isSymm, symmSigAddr])
                    (fun _ q _ _ => hnoIF q) (hnoPF _)
                    (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, h1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
            · exact hbar_arr_no_fault rfl rfl
            · exact hbar_wait_no_fault (barRoundA G ch rid) rfl rfl
            · exact hbar_arr_no_fault rfl rfl
            · exact hbar_wait_no_fault (barRoundB G ch rid) rfl rfl
            · have hmc : ∃ old, c.count? (ringPTGeomLaunch G T hT persist reach w vals).initialCount
                  (.word (G.rsCntAddr r ch (G.ringSegment r rid))) = some old := by
                rcases inv.ringState r ch rid with ⟨_, _, hm, _⟩ | ⟨_, _, _, hm, _⟩ <;>
                  exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
              obtain ⟨old, hold⟩ := hmc
              exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [rsCntRmwEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, rsCntRmwEm, ringThr, ringCta, Agent.rankOf, rsCntAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ old (fun _ => hold)) (FireGroup.nil _))⟩
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ _ _ hq => by simp [fenceEm, Event.accesses] at hq)
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.fence _ _) (FireGroup.nil _))⟩
            · exact hnostep ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by simp [sigSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]; simp [AccessibleAt, Accessible, ringPTGeomLaunch, isSymm, symmSigAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))⟩
            · exact hbar_arr_no_fault rfl rfl
            · exact hbar_wait_no_fault (barRoundC G ch rid) rfl rfl
  · rw [inv.noPending] at ho; cases ho

/-- Combined `Safe` judgment (`SoundLaunch` + `DRF` + `¬ Fault`) for `ringPTGeomLaunch` at
arbitrary `G : D4Geom` and `T ≥ 2` under A21 + A22 only. -/
theorem ringPTGeom_safe (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Safe (ringPTGeomLaunch G T hT persist reach w vals) s₀ :=
  ⟨ringPTGeom_sound G T hT persist reach w vals,
   ringPTGeom_drf G T hT persist reach w vals s₀ hclr fsrc wsrc,
   ringPTGeom_no_fault G T hT persist reach w vals s₀ hclr⟩

private theorem ring_step_measure_lt {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals s₀ c c' ps rs}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    (hprod_done : ∀ r ch p, 6 ≤ ps r ch p)
    {r₀ : Fin G.numRanks} {pid₀ : Fin G.numRingCtas} {thr₀ : Fin T}
    (stp : step (ringPTGeomLaunch G T hT persist reach w vals) c (.agent (ringThr G r₀ pid₀ thr₀)) c') :
    ∃ ps' rs', PTGeomInvAt G T hT persist vals s₀ c' ps' rs' ∧
      ptGeomMeasure G T ps' rs' < ptGeomMeasure G T ps rs := by
  obtain ⟨ps', rs', inv'⟩ := ptGeomInv_step ⟨ps, rs, inv⟩ stp
  have hpc_oth : ∀ a, a ≠ ringThr G r₀ pid₀ thr₀ → c'.pc a = c.pc a := fun a hne => by
    cases stp <;> simp [Function.update_of_ne hne]
  have hps_zero : ∀ r ch p, prodRem (ps' r ch p) = 0 := fun r ch p => by
    have hcur := hpc_oth (prodAgent G r ch p) (prodAgent_ne_ringThr r ch p r₀ pid₀ thr₀)
    rw [inv'.prodPC, inv.prodPC] at hcur
    rw [prodRem_eq_of_cursor_eq hcur, prodRem_zero_iff.mpr (hprod_done r ch p)]
  have hps_zero0 : ∀ r ch p, prodRem (ps r ch p) = 0 := fun r ch p =>
    prodRem_zero_iff.mpr (hprod_done r ch p)
  have hrs_oth : ∀ r pid thr, (r ≠ r₀ ∨ pid ≠ pid₀ ∨ thr ≠ thr₀) → rs' r pid thr = rs r pid thr :=
    fun r pid thr hne => by
      have hnea : ringThr G r pid thr ≠ ringThr G r₀ pid₀ thr₀ := fun h => by
        obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj h; rcases hne with h | h | h <;> exact h rfl
      have hcur := hpc_oth (ringThr G r pid thr) hnea
      rw [inv'.ringPC, inv.ringPC] at hcur
      exact ringCursorAt_inj hT (inv'.rsBound r pid thr) (inv.rsBound r pid thr)
        (inv'.ringNoWait0 r pid thr) (inv.ringNoWait0 r pid thr)
        (fun hne ch rid => inv'.nonZeroSkip r pid thr ch rid hne)
        (fun hne ch rid => inv.nonZeroSkip r pid thr ch rid hne) hcur
  have hprog : (ringPTGeomLaunch G T hT persist reach w vals).program (ringThr G r₀ pid₀ thr₀) =
      ringThrProg G T hT r₀ pid₀ thr₀ := by
    unfold ringPTGeomLaunch; dsimp only
    rw [show ringThr G r₀ pid₀ thr₀ = (PTGeomWho.ring r₀ pid₀ thr₀).agent from rfl, ptGeomWho?_agent]
  have hrs_lt : rs r₀ pid₀ thr₀ < rs' r₀ pid₀ thr₀ := by
    have h1 := inv'.ringPC r₀ pid₀ thr₀
    have h2 := inv.ringPC r₀ pid₀ thr₀
    have hdec := ringCursorDecode_left_inv (r := r₀) (pid := pid₀) hT (inv'.rsBound r₀ pid₀ thr₀)
      (inv'.ringNoWait0 r₀ pid₀ thr₀) (fun hne ch rid => inv'.nonZeroSkip r₀ pid₀ thr₀ ch rid hne)
    cases stp with
    | @segment a pc seg mem' atPC _ _ _ _ =>
      rw [atPC] at h2; simp only [Function.update_self, hprog] at h1
      rw [← hdec, ← h1]
      rcases ringCursorAt_ready_cases (inv.rsBound r₀ pid₀ thr₀) (inv.ringNoWait0 r₀ pid₀ thr₀)
          (fun hne ch rid => inv.nonZeroSkip r₀ pid₀ thr₀ ch rid hne) h2.symm with
        ⟨ch, hrs, rfl⟩ | ⟨ch, rid, hr⟩ | ⟨hrs, rfl⟩
      · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, waitFlagEm, hrs]
      · rcases hr with ⟨_, _, hrs, rfl⟩ | ⟨_, hrs, rfl⟩ | ⟨_, hrs, rfl⟩ |
          ⟨hrs, rfl⟩ | ⟨hrs, rfl⟩ | ⟨_, hrs, rfl⟩ | ⟨_, hrs, rfl⟩ |
          ⟨_, hrs, rfl⟩ | ⟨hrs, rfl⟩ | ⟨hrs, rfl⟩
        · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, waitSigEm, hrs]
        · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, barArrEm, hrs]
        · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, barWaitEm, ctaBar, hrs]
        · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, barArrEm, hrs]
        · by_cases h0 : thr₀.val = 0
          · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, barWaitEm, ctaBar, h0, hrs]
          · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, barWaitEm, ctaBar, beq_false_of_ne h0, hrs]
        · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, rsCntRmwEm, rsCntCont, hrs]
        · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, fenceEm, hrs]
        · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, sigSetEm, hrs]
        · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, barArrEm, hrs]
        · have hTpos : 0 < T := by omega
          have hm : (barRoundC G ch rid * T) / T = barRoundC G ch rid := Nat.mul_div_cancel _ hTpos
          have hb_lt : 3 * rid.val + 1 < barriersPerChunk G := by
            unfold barriersPerChunk; have := rid.isLt; omega
          have hsub : barRoundC G ch rid - 1 = ch.val * barriersPerChunk G + (3 * rid.val + 1) := by
            unfold barRoundC; omega
          have hchv : (barRoundC G ch rid - 1) / barriersPerChunk G = ch.val := by
            rw [hsub, Nat.add_comm, Nat.add_mul_div_right _ _ (barriersPerChunk_pos G),
                Nat.div_eq_of_lt hb_lt, Nat.zero_add]
          have hmod : (barRoundC G ch rid - 1) % barriersPerChunk G = 3 * rid.val + 1 := by
            rw [hsub, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb_lt]
          have hridv : ((barRoundC G ch rid - 1) % barriersPerChunk G - 1) / 3 = rid.val := by
            rw [hmod]; omega
          have hdecC : ringCursorDecode G T ((ringThrProg G T hT r₀ pid₀ thr₀).next (.rBarCWait ch rid) c.mem).cursor =
              roundBase G ch rid + 19 := by
            simp only [ringThrProg, ringNext, Next.cursor]; unfold ringNextPC
            split_ifs <;> (dsimp only [ringCursorDecode, barWaitEm, ctaBar]; rw [hm, hchv, hridv]; rfl)
          rw [hdecC, hrs]; omega
      · simp [ringThrProg, ringNext, Next.cursor, ringCursorDecode, hrs]
    | @fire a e es cont final vals' atPC _ _ =>
      rw [atPC] at h2; simp only [Function.update_self] at h1
      rw [← hdec, ← h1]
      rcases ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀ thr₀) (inv.ringNoWait0 r₀ pid₀ thr₀)
          (fun hne ch rid => inv.nonZeroSkip r₀ pid₀ thr₀ ch rid hne) h2.symm with
        ⟨ch, hrs, rfl, rfl, rfl⟩ | ⟨ch, rid, hw⟩
      · simp [ringCursorDecode, roundBase, hrs]
      · rcases hw with ⟨_, _, hrs, rfl, rfl, rfl⟩ | ⟨_, hrs, rfl, rfl, rfl⟩ |
          ⟨_, hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩ |
          ⟨_, hrs, rfl, rfl, rfl⟩ | ⟨_, hrs, rfl, rfl, rfl⟩ | ⟨_, hrs, rfl, rfl, rfl⟩ |
          ⟨hrs, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩
        · simp [ringCursorDecode, hrs]
        · simp [ringCursorDecode, hrs]
        · simp [ringCursorDecode, hrs]
        · simp [ringCursorDecode, hrs]
        · by_cases h0 : thr₀.val = 0
          · simp [ringCursorDecode, h0, hrs]
          · simp [ringCursorDecode, beq_false_of_ne h0, hrs]
        · have hcont : rsCntCont G ch rid vals' = .rFence ch rid ∨ rsCntCont G ch rid vals' = .rBarCArr ch rid := by
            cases vals' with
            | nil => exact .inr rfl
            | cons v vs =>
              cases v with
              | none => exact .inr rfl
              | some mc =>
                cases vs with
                | nil =>
                  cases mc with
                  | mk dt val =>
                    cases dt <;> simp [rsCntCont]
                    dsimp only [TileCarrier] at val
                    by_cases hl : val + 1 = G.numRingCtas <;> simp [hl]
                | cons _ _ => cases mc with | mk dt _ => cases dt <;> exact .inr rfl
          rcases hcont with hf | hc
          · simp [hf, ringCursorDecode, hrs]
          · simp [hc, ringCursorDecode, hrs]
        · simp [ringCursorDecode, hrs]
        · simp [ringCursorDecode, hrs]
        · simp [ringCursorDecode, hrs]
        · unfold ringNextPC
          split_ifs with hrid h0 hch
          · simp [ringCursorDecode, roundBase, hrs]; omega
          · simp [ringCursorDecode, roundBase, hrs]; omega
          · simp only [ringCursorDecode, hrs]; unfold roundBase chunkStride
            have hlast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
            rw [Nat.add_mul, Nat.one_mul]; omega
          · simp only [ringCursorDecode, hrs]; unfold roundBase
            have hlast : rid.val + 1 = G.numRanks := by have := rid.isLt; omega
            have hchlast : ch.val + 1 = G.nChunks := by have := ch.isLt; omega
            have hmul : (ch.val + 1) * chunkStride G = G.nChunks * chunkStride G :=
              congrArg (· * chunkStride G) hchlast
            rw [← hmul, Nat.add_mul, Nat.one_mul]; unfold chunkStride; omega
  have hbd' := inv'.rsBound r₀ pid₀ thr₀
  refine ⟨ps', rs', inv', ?_⟩
  unfold ptGeomMeasure
  have h01 : (∑ r, ∑ ch, ∑ p, prodRem (ps' r ch p)) = 0 := by simp [hps_zero]
  have h02 : (∑ r, ∑ ch, ∑ p, prodRem (ps r ch p)) = 0 := by simp [hps_zero0]
  rw [h01, h02, Nat.zero_add, Nat.zero_add]
  exact sum_ringRem_lt_of_single (r₀ := r₀) (pid₀ := pid₀) (thr₀ := thr₀) (by omega) hrs_oth

/-! ## 4. `CanCompleteFromEveryPrefix` (Zero Trust Assumptions) & `Completes` (A21 + A22) -/

private theorem ptGeomInv_can_complete_aux {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {reach : ShmemReach} {w : CellWrites} {vals s₀} :
    ∀ n (c : Config (RingPTPC G)) ps rs,
      PTGeomInvAt G T hT persist vals s₀ c ps rs → ptGeomMeasure G T ps rs ≤ n →
      ∃ rest g, Run (ringPTGeomLaunch G T hT persist reach w vals) c rest g ∧ Complete g := by
  intro n
  induction n with
  | zero =>
    intro c ps rs inv hm
    have hps0 : ∀ r ch p, 6 ≤ ps r ch p := fun r ch p => by
      have hsum0 : (∑ r, ∑ ch, ∑ p, prodRem (ps r ch p)) = 0 := by unfold ptGeomMeasure at hm; omega
      have := Finset.sum_eq_zero_iff.mp hsum0 r (Finset.mem_univ _)
      have := Finset.sum_eq_zero_iff.mp this ch (Finset.mem_univ _)
      exact prodRem_zero_iff.mp (Finset.sum_eq_zero_iff.mp this p (Finset.mem_univ _))
    have hrs0 : ∀ r pid thr, rs r pid thr = G.nChunks * chunkStride G + 1 := fun r pid thr => by
      have hsum0 : (∑ r, ∑ pid, ∑ thr, (G.nChunks * chunkStride G + 1 - rs r pid thr)) = 0 := by
        unfold ptGeomMeasure at hm; omega
      have := Finset.sum_eq_zero_iff.mp hsum0 r (Finset.mem_univ _)
      have := Finset.sum_eq_zero_iff.mp this pid (Finset.mem_univ _)
      have hsub := Finset.sum_eq_zero_iff.mp this thr (Finset.mem_univ _)
      have hbd := inv.rsBound r pid thr; omega
    refine ⟨[], c, Run.nil _, fun a => ?_, fun o ho => by rw [inv.noPending] at ho; cases ho⟩
    cases hw : ptGeomWho? G T a with
    | none => exact inv.otherNone a hw
    | some who =>
      have ha := eq_of_ptGeomWho? hw; subst ha
      cases who with
      | prod r ch p =>
        dsimp only [PTGeomWho.agent]; rw [inv.prodPC r ch p]
        have := hps0 r ch p
        rcases hv : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt] at * <;> omega
      | ring r pid thr =>
        dsimp only [PTGeomWho.agent]; rw [inv.ringPC r pid thr, hrs0 r pid thr, ringCursorAt_none]
  | succ n ih =>
    intro c ps rs inv hm
    by_cases hprod : ∃ r ch p, ps r ch p < 6
    · obtain ⟨r₀, ch₀, p₀, hlt6⟩ := hprod
      have hsome : ∃ cur, c.pc (prodAgent G r₀ ch₀ p₀) = some cur := by
        rw [inv.prodPC r₀ ch₀ p₀]
        rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ <;> (simp [prodCursorAt] at *; try omega)
      obtain ⟨cur, hcur⟩ := hsome
      obtain ⟨c', stp⟩ := prod_step_exists inv r₀ ch₀ p₀ hcur
      obtain ⟨ps', rs', inv', hmlt⟩ := prod_step_measure_lt inv hlt6 stp
      obtain ⟨rest, g, hrun, hcomp⟩ := ih c' ps' rs' inv' (by omega)
      exact ⟨_ :: rest, g, Run.cons stp hrun, hcomp⟩
    · have hprod_done : ∀ r ch p, 6 ≤ ps r ch p := fun r ch p => by
        by_contra hlt; exact hprod ⟨r, ch, p, by omega⟩
      by_cases hring : ∃ r pid thr, rs r pid thr < G.nChunks * chunkStride G + 1
      · -- Pick `(r₀, pid₀, thr₀)` minimizing `rs` across all `(r, pid, thr)`!
        have hne_univ : (Finset.univ : Finset (Fin G.numRanks × Fin G.numRingCtas × Fin T)).Nonempty :=
          ⟨(⟨0, G.numRanks_pos⟩, ⟨0, G.hRingCtas⟩, thr0 hT), Finset.mem_univ _⟩
        obtain ⟨⟨r₀, pid₀, thr₀⟩, _, hmin⟩ :=
          Finset.exists_min_image Finset.univ
            (fun u : Fin G.numRanks × Fin G.numRingCtas × Fin T => rs u.1 u.2.1 u.2.2) hne_univ
        obtain ⟨rx, pidx, thrx, hrlt⟩ := hring
        have hlt_end : rs r₀ pid₀ thr₀ < G.nChunks * chunkStride G + 1 :=
          Nat.lt_of_le_of_lt (hmin (rx, pidx, thrx) (Finset.mem_univ _)) hrlt
        have hsome : ∃ cur, c.pc (ringThr G r₀ pid₀ thr₀) = some cur := by
          rw [inv.ringPC r₀ pid₀ thr₀]
          cases hc : ringCursorAt G T r₀ pid₀ thr₀ (rs r₀ pid₀ thr₀) with
          | some cur => exact ⟨cur, rfl⟩
          | none =>
            have h1e := (ringCursorAt_eq_none_iff G T r₀ pid₀ thr₀ (inv.rsBound r₀ pid₀ thr₀)).mp hc
            omega
        obtain ⟨cur, hcur⟩ := hsome
        have hstep : ∃ c', step (ringPTGeomLaunch G T hT persist reach w vals) c (.agent (ringThr G r₀ pid₀ thr₀)) c' := by
          cases cur with
          | ready pc => exact ring_ready_step_exists inv r₀ pid₀ thr₀ pc hcur
          | waiting h t cont =>
            have hnoIF := ptGeomInv_no_inFlight inv
            have hnoPF := ptGeomInv_no_pendingFence inv
            have hpc := inv.ringPC r₀ pid₀ thr₀; rw [hcur] at hpc
            have hbar_fire : ∀ m : Nat, m = barArrOfStep G (rs r₀ pid₀ thr₀) →
                c.pc (ringThr G r₀ pid₀ thr₀) = some (.waiting (barWaitEm G T r₀ pid₀ thr₀ m) [] cont) →
                ∃ c', step (ringPTGeomLaunch G T hT persist reach w vals) c (.agent (ringThr G r₀ pid₀ thr₀)) c' := by
              intro m hm hcur'
              have hsum_ge : m * T ≤ Counter.value (fun _ => 0) c.trace (ctaBar G r₀ pid₀) := by
                rw [inv.barCount r₀ pid₀]
                calc m * T = ∑ _thr' : Fin T, m := by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, Nat.mul_comm]
                  _ ≤ ∑ thr' : Fin T, barArrOfStep G (rs r₀ pid₀ thr') :=
                    Finset.sum_le_sum fun thr' _ => by
                      rw [hm]; exact barArrOfStep_mono G (hmin (r₀, pid₀, thr') (Finset.mem_univ _))
              exact ⟨_, step.fire hcur' (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ _ _ hq => by simp [barWaitEm, Event.accesses, ctaBar] at hq)
                  (fun _ q _ _ => hnoIF q) (hnoPF _)
                  (Fire.wait _ _ _ _ _ (Counter.value (fun _ => 0) c.trace (ctaBar G r₀ pid₀)) rfl
                    (by simp [Cmp.holds, hsum_ge])) (FireGroup.nil _))⟩
            have hbarArr_fire :
                c.pc (ringThr G r₀ pid₀ thr₀) = some (.waiting (barArrEm G r₀ pid₀ thr₀) [] cont) →
                ∃ c', step (ringPTGeomLaunch G T hT persist reach w vals) c (.agent (ringThr G r₀ pid₀ thr₀)) c' := by
              intro hcur'
              exact ⟨_, step.fire hcur' (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ _ _ hq => by simp [barArrEm, Event.accesses, Bump.accesses, ctaBar] at hq)
                  (fun _ q _ _ => hnoIF q) (hnoPF _)
                  (Fire.bump _ _ (Counter.value (fun _ => 0) c.trace (ctaBar G r₀ pid₀)) (fun _ => rfl))
                  (FireGroup.nil _))⟩
            rcases ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀ thr₀) (inv.ringNoWait0 r₀ pid₀ thr₀)
                (fun hne ch rid => inv.nonZeroSkip r₀ pid₀ thr₀ ch rid hne) hpc.symm with
              ⟨ch, _, rfl, rfl, rfl⟩ | ⟨ch, rid, hw⟩
            · -- waitFlagEm: all producers ≥ 6 ⇒ flagAddr = 1!
              have hfl1 : c.mem.cell (G.flagAddr r₀ ch) = .of .nat 1 := by
                rcases inv.prodState r₀ ch with ⟨hdone, _, _⟩ | ⟨_, pL, hpl, _, _, hm, _⟩
                · have hall : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r₀ ch p) = Finset.univ := by
                    ext p; simp; have := hprod_done r₀ ch p; omega
                  rw [hall, Finset.card_univ, Fintype.card_fin] at hdone; omega
                · have := hprod_done r₀ ch pL
                  have h7 : ps r₀ ch pL = 7 := by rcases hpl with h | h | h | h <;> omega
                  simpa [h7] using hm
              exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                (FireGroup.cons (fun _ q _ hq => by
                  simp [waitFlagEm, Event.accesses] at hq; rw [hq.2.1]
                  simp [AccessibleAt, Accessible, waitFlagEm, ringThr, ringCta, Agent.rankOf, flagAddr])
                  (fun _ q _ _ => hnoIF q) (hnoPF _)
                  (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hfl1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
            · rcases hw with ⟨hpos, _, hrs, rfl, rfl, rfl⟩ | ⟨_, _, rfl, rfl, rfl⟩ |
                ⟨hpos, hrs, rfl, rfl, rfl⟩ | ⟨_, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩ |
                ⟨_, _, rfl, rfl, rfl⟩ | ⟨_, _, rfl, rfl, rfl⟩ | ⟨_, _, rfl, rfl, rfl⟩ |
                ⟨_, rfl, rfl, rfl⟩ | ⟨hrs, rfl, rfl, rfl⟩
              · -- waitSigEm: by global minimality, every CTA's thread 0 on `ringPrev r₀` has `rs ≥ thPrev + 4` ⇒ symmSigAddr = 1!
                set rPrev := G.ringPrev r₀
                set ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
                have hall_prev : ∀ pid', ringRmwThresh G ch ridPrev + 4 ≤ rs rPrev pid' (thr0 hT) := fun pid' => by
                  have hle := hmin (rPrev, pid', thr0 hT) (Finset.mem_univ _)
                  dsimp only at hle
                  unfold ringRmwThresh; unfold roundBase at hrs ⊢
                  show ch.val * chunkStride G + 2 + (rid.val - 1) * 20 + 12 + 4 ≤ rs rPrev pid' (thr0 hT)
                  omega
                have hsig1 : c.mem.cell (G.symmSigAddr r₀ ch (G.ringSegment r₀ rid)) = .of .nat 1 := by
                  have haddr_eq : G.symmSigAddr (G.ringPeer rPrev) ch (G.ringSegment rPrev ridPrev) =
                      G.symmSigAddr r₀ ch (G.ringSegment r₀ rid) := by
                    rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r₀ rid hpos]
                  rcases inv.ringState rPrev ch ridPrev with ⟨hdone, _, _, _, _⟩ | ⟨_, pidL, _, _, _, (⟨hlt4, _⟩ | ⟨_, hm, _⟩)⟩
                  · have hall_th : (Finset.univ.filter fun pid' : Fin G.numRingCtas =>
                        ringRmwThresh G ch ridPrev ≤ rs rPrev pid' (thr0 hT)).card = G.numRingCtas := by
                      have heq : (Finset.univ.filter fun pid' : Fin G.numRingCtas =>
                          ringRmwThresh G ch ridPrev ≤ rs rPrev pid' (thr0 hT)) = Finset.univ := by
                        ext pid'; simp; have := hall_prev pid'; omega
                      rw [heq, Finset.card_univ, Fintype.card_fin]
                    omega
                  · have := hall_prev pidL; omega
                  · rw [haddr_eq] at hm; exact hm
                exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                  (FireGroup.cons (fun _ q _ hq => by
                    simp [waitSigEm, Event.accesses] at hq; rw [hq.2.1]
                    simp [AccessibleAt, Accessible, ringPTGeomLaunch, isSymm, symmSigAddr])
                    (fun _ q _ _ => hnoIF q) (hnoPF _)
                    (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hsig1]) (by simp [Cmp.holds])) (FireGroup.nil _))⟩
              · exact hbarArr_fire hcur
              · exact hbar_fire (barRoundA G ch rid) (by
                  rw [hrs, barArrOfStep_round G ch rid 5 (by omega)]; unfold barArrInRound barRoundA
                  have hne0 : rid.val ≠ 0 := by omega
                  simp [hne0]; omega) hcur
              · exact hbarArr_fire hcur
              · exact hbar_fire (barRoundB G ch rid) (by
                  rw [hrs, barArrOfStep_round G ch rid 9 (by omega)]; unfold barArrInRound barRoundB
                  split_ifs <;> omega) hcur
              · -- rsCntRmwEm: always fires!
                have hmc : ∃ old, c.count? (ringPTGeomLaunch G T hT persist reach w vals).initialCount
                    (.word (G.rsCntAddr r₀ ch (G.ringSegment r₀ rid))) = some old := by
                  rcases inv.ringState r₀ ch rid with ⟨_, _, hm, _⟩ | ⟨_, _, _, hm, _⟩ <;>
                    exact ⟨_, by change (c.mem.cell _).readAs .nat = some _; rw [hm]; exact MemCell.readAs_of_same .nat _⟩
                obtain ⟨old, hold⟩ := hmc
                exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                  (FireGroup.cons (fun _ q _ hq => by
                    simp [rsCntRmwEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]
                    simp [AccessibleAt, Accessible, rsCntRmwEm, ringThr, ringCta, Agent.rankOf, rsCntAddr])
                    (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ old (fun _ => hold)) (FireGroup.nil _))⟩
              · -- fenceEm: always fires!
                exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                  (FireGroup.cons (fun _ _ _ hq => by simp [fenceEm, Event.accesses] at hq)
                    (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.fence _ _) (FireGroup.nil _))⟩
              · -- sigSetEm: always fires!
                exact ⟨_, step.fire hcur (by intro x hx; simp only [List.mem_singleton] at hx; subst hx; rfl)
                  (FireGroup.cons (fun _ q _ hq => by
                    simp [sigSetEm, Event.accesses, Bump.accesses] at hq; rw [hq.2.1]
                    simp [AccessibleAt, Accessible, ringPTGeomLaunch, isSymm, symmSigAddr])
                    (fun _ q _ _ => hnoIF q) (hnoPF _) (Fire.bump _ _ 0 (fun h => by cases h)) (FireGroup.nil _))⟩
              · exact hbarArr_fire hcur
              · exact hbar_fire (barRoundC G ch rid) (by
                  rw [hrs, barArrOfStep_round G ch rid 19 (by omega)]; unfold barArrInRound barRoundC
                  split_ifs <;> omega) hcur
        obtain ⟨c', stp⟩ := hstep
        obtain ⟨ps', rs', inv', hmlt⟩ := ring_step_measure_lt inv hprod_done stp
        obtain ⟨rest, g, hrun, hcomp⟩ := ih c' ps' rs' inv' (by omega)
        exact ⟨_ :: rest, g, Run.cons stp hrun, hcomp⟩
      · -- Every producer ≥ 6 AND every ring thread = N*stride + 1 → already Complete!
        have hrs_done : ∀ r pid thr, rs r pid thr = G.nChunks * chunkStride G + 1 := fun r pid thr => by
          have hbd := inv.rsBound r pid thr
          by_contra hne; exact hring ⟨r, pid, thr, by omega⟩
        refine ⟨[], c, Run.nil _, fun a => ?_, fun o ho => by rw [inv.noPending] at ho; cases ho⟩
        cases hw : ptGeomWho? G T a with
        | none => exact inv.otherNone a hw
        | some who =>
          have ha := eq_of_ptGeomWho? hw; subst ha
          cases who with
          | prod r ch p =>
            dsimp only [PTGeomWho.agent]; rw [inv.prodPC r ch p]
            have := hprod_done r ch p
            rcases hv : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt] at * <;> omega
          | ring r pid thr =>
            dsimp only [PTGeomWho.agent]; rw [inv.ringPC r pid thr, hrs_done r pid thr, ringCursorAt_none]

/-- Every reachable finite prefix of `ringPTGeomLaunch` admits a finite continuation to `Complete`
(holds for arbitrary `G : D4Geom` and `T ≥ 2`, **zero** A21/A22 trust assumptions!). -/
theorem ringPTGeom_can_complete (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀) :
    CanCompleteFromEveryPrefix (ringPTGeomLaunch G T hT persist reach w vals) s₀ := by
  intro sched f hrun
  obtain ⟨ps, rs, inv⟩ := ptGeomInv_run hclr hrun
  exact ptGeomInv_can_complete_aux (ptGeomMeasure G T ps rs) f ps rs inv (le_refl _)

/-- `Completes` for `ringPTGeomLaunch` at arbitrary `G : D4Geom` and `T ≥ 2` (cites A21, A22 via `ringPTGeom_drf`). -/
theorem ringPTGeom_completes (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Completes (ringPTGeomLaunch G T hT persist reach w vals) s₀ := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    ringPTGeom_can_complete G T hT persist reach w vals s₀ hclr [] _ (Run.nil _)
  exact ⟨sched, final, hrun, hcomp,
    ringPTGeom_drf G T hT persist reach w vals s₀ hclr fsrc wsrc sched final hrun⟩

/-! ## 5. End-to-End Postcondition, `ImplementsAll`, Chunk Non-Interference & BF16 Exactness -/

/-- Direct postcondition of the per-thread parametric D4 ring kernel on `moe_out`:
1. Every `(r, t, ch, cl)` output cell equals `Reference.output` in ring reduction order
   `G.ringReduceOrder r`, with no host `torch.sum`.
2. Every producer counter `cntAddr r ch` is reset to `0`.
3. Every non-D4 cell is preserved equal to `s₀.cell p`. -/
def RingPTGeomPost (G : D4Geom)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (final : Config (RingPTPC G)) : Prop :=
  (∀ r t ch cl,
    final.mem.cell (G.outAddr r t ch cl) =
      .of .fp16 (some (Reference.output (fun r _ => G.ringReduceOrder r) (G.toRefRows vals) r (t, G.flatCol ch cl)))) ∧
  (∀ r ch, final.mem.cell (G.cntAddr r ch) = .of .nat 0) ∧
  (∀ p, ¬ G.IsD4GeomCell p → final.mem.cell p = s₀.cell p)

/-- Full `ImplementsAll` for `ringPTGeomLaunch` at arbitrary `G : D4Geom` and `T ≥ 2` threads/CTA
under A21 + A22 only (sitting **beside** the six signed D4 rows and signed `OtherGeom*` rows `303–310`). -/
theorem ringPTGeom_implements_all (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringPTGeomLaunch G T hT persist reach w vals) s₀ (RingPTGeomPost G vals s₀) := by
  refine ⟨ringPTGeom_safe G T hT persist reach w vals s₀ hclr fsrc wsrc, fun sched final hrun hcomp => ?_⟩
  obtain ⟨ps, rs, inv⟩ := ptGeomInv_run hclr hrun
  have hps6 : ∀ r ch p, 6 ≤ ps r ch p := fun r ch p => by
    have hn := hcomp.1 (prodAgent G r ch p)
    rw [inv.prodPC r ch p] at hn
    rcases hv : ps r ch p with _ | _ | _ | _ | _ | _ | _ <;> (rw [hv] at hn; simp [prodCursorAt] at hn ⊢)
  have hrs_end : ∀ r pid thr, rs r pid thr = G.nChunks * chunkStride G + 1 := fun r pid thr => by
    have hn := hcomp.1 (ringThr G r pid thr)
    rw [inv.ringPC r pid thr] at hn
    exact (ringCursorAt_eq_none_iff G T r pid thr (inv.rsBound r pid thr)).mp hn
  refine ⟨fun r t ch cl => ?_, fun r ch => ?_, inv.frame⟩
  · set pid := G.ringOwnerCta t cl
    set thr := ringOwnerThr G T hT t cl
    have hge : roundBase G ch ⟨G.numRanks - 1, Nat.sub_lt G.numRanks_pos (by omega)⟩ + 7 ≤ rs r pid thr := by
      rw [hrs_end]
      have hle : (ch.val + 1) * chunkStride G ≤ G.nChunks * chunkStride G := Nat.mul_le_mul_right _ ch.isLt
      rw [Nat.add_mul, Nat.one_mul] at hle
      have hlt : 2 + (G.numRanks - 1) * 20 + 7 < chunkStride G := by unfold chunkStride; have := G.hRanks; omega
      unfold roundBase; omega
    have hout := inv.outVal r pid thr ch t cl rfl rfl hge
    rw [hout, G.ringPartialSum_eq_refOutput vals r t ch cl]
  · rcases inv.prodState r ch with ⟨hdone, _, _⟩ | ⟨_, pL, hpl, _, hm, _⟩
    · have hall : (Finset.univ.filter fun p : Fin G.numProdPerChunk => 2 ≤ ps r ch p) = Finset.univ := by
        ext p; simp; have := hps6 r ch p; omega
      rw [hall, Finset.card_univ, Fintype.card_fin] at hdone; omega
    · have := hps6 r ch pL
      have h7 : ps r ch pL = 7 := by rcases hpl with h | h | h | h <;> omega
      simpa [h7] using hm

/-- Multi-chunk output non-interference for completed per-thread ring executions: changing GEMM inputs
in chunks `ch' ≠ ch` leaves every completed output cell in chunk `ch` identical. -/
theorem ringPTGeom_chunk_noninterference (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals₁ vals₂ : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (ch : Fin G.nChunks)
    (hagree : ∀ r seg t slot cl, vals₁ r seg t slot ch cl = vals₂ r seg t slot ch cl)
    {s₀ : DistState} (hclr : ClearedPTGeomFlags G s₀)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config (RingPTPC G)}
    (hrun₁ : Run (ringPTGeomLaunch G T hT persist reach w vals₁)
      ((ringPTGeomLaunch G T hT persist reach w vals₁).initial s₀) sched₁ f₁)
    (hcomp₁ : Complete f₁)
    (hrun₂ : Run (ringPTGeomLaunch G T hT persist reach w vals₂)
      ((ringPTGeomLaunch G T hT persist reach w vals₂).initial s₀) sched₂ f₂)
    (hcomp₂ : Complete f₂)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ∀ r t cl, f₁.mem.cell (G.outAddr r t ch cl) = f₂.mem.cell (G.outAddr r t ch cl) := by
  intro r t cl
  have h1 := (ringPTGeom_implements_all G T hT persist reach w vals₁ s₀ hclr fsrc wsrc).2 sched₁ f₁ hrun₁ hcomp₁
  have h2 := (ringPTGeom_implements_all G T hT persist reach w vals₂ s₀ hclr fsrc wsrc).2 sched₂ f₂ hrun₂ hcomp₂
  rw [h1.1 r t ch cl, h2.1 r t ch cl]
  exact congrArg (fun x => MemCell.of .fp16 (some x))
    (G.refOutput_chunk_noninterference (fun r _ => G.ringReduceOrder r) vals₁ vals₂ r t ch cl
      (G.ringReduceOrder_covers r) (fun q slot => hagree q r t slot cl))

/-- General multi-rank software BF16 exactness on any completed per-thread ring execution (`numRanks ≥ 2`,
`topk = 2`, `T ≥ 2`) when every rank's two top-k contributions are representable BF16 words whose prefix
sums remain exact. -/
theorem ringPTGeom_bf16_exact_coordinate (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (htopk : G.topk = 2)
    (values : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin 2 → Fin G.nChunks → Fin G.nPerChunk → Rat)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (hvals : ∀ q dst t (k : Fin 2) ch cl,
      vals q dst t ⟨k.val, by omega⟩ ch cl = (values q dst t k ch cl : ℝ))
    {s₀ : DistState} (hclr : ClearedPTGeomFlags G s₀)
    {sched : Schedule} {final : Config (RingPTPC G)}
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals)
      ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) sched final)
    (hcomp : Complete final)
    (dst : Fin G.numRanks) (t : Fin G.tokensPerRank) (ch : Fin G.nChunks) (cl : Fin G.nPerChunk)
    (rankList : List (Fin G.numRanks))
    (hnd : rankList.Nodup)
    (hfull : ∀ q : Fin G.numRanks, q ∈ rankList)
    (words : Fin G.numRanks → Fin 2 → T05.BF16.Word)
    (hfin : ∀ q j, (words q j).toRat? = some (values q dst t j ch cl))
    (hlocal : ∀ q, T05.BF16.Representable (values q dst t 0 ch cl + values q dst t 1 ch cl))
    (horder : T05.BF16.ExactOrder (rankList.map fun q =>
      values q dst t 0 ch cl + values q dst t 1 ch cl))
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    let subtotalWord := fun q => FP.add .ieeeValue (words q 0) (words q 1)
    ∃ z : Rat,
      (T05.BF16.addWords (rankList.map subtotalWord)).toRat? = some z ∧
      final.mem.cell (G.outAddr dst t ch cl) = .of .fp16 (some (z : ℝ)) := by
  have hpost := (ringPTGeom_implements_all G T hT persist reach w vals s₀ hclr fsrc wsrc).2 sched final hrun hcomp
  have hval := hpost.1 dst t ch cl
  rw [G.refOutput_eq_sum (fun r _ => G.ringReduceOrder r) vals dst t ch cl (G.ringReduceOrder_covers dst)] at hval
  obtain ⟨z, hword, hz⟩ := G.exact_bf16_general_ranks rankList hnd hfull values dst t ch cl words hfin hlocal horder
  refine ⟨z, hword, ?_⟩
  rw [hval, hz]
  congr 2
  refine Finset.sum_congr rfl fun q _ => ?_
  have h2_top : (∑ slot : Fin G.topk, vals q dst t slot ch cl) =
      vals q dst t ⟨0, by omega⟩ ch cl + vals q dst t ⟨1, by omega⟩ ch cl := by
    have : (Finset.univ : Finset (Fin G.topk)) = {⟨0, by omega⟩, ⟨1, by omega⟩} := by
      ext s; simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_singleton, true_iff, Fin.ext_iff]
      have := s.isLt; omega
    rw [this, Finset.sum_pair (by intro h; have := congrArg Fin.val h; simp at this)]
  have h0 := hvals q dst t 0 ch cl
  have h1 := hvals q dst t 1 ch cl
  dsimp only [Fin.val_zero, Fin.val_one] at h0 h1
  rw [h2_top, Fin.sum_univ_two, h0, h1]

end

#axiomsClean ringPTGeom_sound
#axiomsClean ctaRoundEdge_hb
#axiomsClean ringPTGeom_drf
#axiomsClean ringPTGeom_no_fault
#axiomsClean ringPTGeom_safe
#axiomsClean ringPTGeom_can_complete
#axiomsClean ringPTGeom_completes
#axiomsClean ringPTGeom_implements_all
#axiomsClean ringPTGeom_chunk_noninterference
#axiomsClean ringPTGeom_bf16_exact_coordinate

/--
info: Trust assumptions used by ringPTGeom_sound:
  none
-/
#guard_msgs in #print_trust_assumptions ringPTGeom_sound

/--
info: Trust assumptions used by ctaRoundEdge_hb:
  none
-/
#guard_msgs in #print_trust_assumptions ctaRoundEdge_hb

/--
info: Trust assumptions used by ringPTGeom_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions ringPTGeom_no_fault

/--
info: Trust assumptions used by ringPTGeom_can_complete:
  none
-/
#guard_msgs in #print_trust_assumptions ringPTGeom_can_complete

/--
info: Trust assumptions used by ringPTGeom_drf:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPTGeom_drf

/--
info: Trust assumptions used by ringPTGeom_safe:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPTGeom_safe

/--
info: Trust assumptions used by ringPTGeom_completes:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPTGeom_completes

/--
info: Trust assumptions used by ringPTGeom_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPTGeom_implements_all

end VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread
