import bench.dist.moe.moe_reduce_rs.Proofs.FP16Rounding
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) IEEE FP16 Rounding Public Client (`#1590` Part 5)

Public client (**zero `open private`**) instantiating the unsigned, gate-checked
`VeriTile.Bench.MoeReduceRS.FP16Rounding` module:

1. **Concrete asymmetric FP16-exact positive witnesses** (`3/2, 5/4` and `7, -1/2` on token 0
   → `37/4`; `16, 1/8` and `3/4, 5` on token 1 → `175/8`):
   - `d4_fp16_reference_exact_witness`: instantiates `d4ReduceScatterFP16_eq_reference_exact`
     directly against `Reference.output`.
   - `d4_fp16_a2a_exact_witness`: plugs into signed `a2a_implements_all` via `d4_a2a_fp16_exact`
     (plus `Completes`) for both `keep = false` (ordinary) and `keep = true` (persistent)
     producers, confirming exact readbacks `37/4` on rank 0 and `175/8` on rank 1.
   - `d4_fp16_ring_exact_witness`: plugs into signed `ring_implements_all` via `d4_ring_fp16_exact`
     (plus `Completes`) for both `keep` values, carrying ONLY A21 + A22, confirming exact
     readbacks `37/4` on rank 0 and `175/8` on rank 1.
2. **Concrete live negative rounding witnesses on both signed launches:**
   - `d4_fp16_neg_local_topk_a2a` & `d4_fp16_neg_local_topk_ring`: inputs `2048` and `1` are
     each FP16-exact, yet their local top-k FP16 sum `2049` rounds to `2048` (`≠ 2049` on live
     race-free completed runs of both signed launches).
   - `d4_fp16_neg_cross_rank_a2a` & `d4_fp16_neg_cross_rank_ring`: every input and every rank's
     local top-k sum (`1024`, `1025`) is FP16-exact, yet the cross-rank FP16 sum `2049` rounds
     to `2048` (`≠ 2049` on live race-free completed runs of both signed launches).
3. **`#axiomsClean` and `#guard_msgs in #print_trust_assumptions`** pinning trust assumptions
   for every public theorem (zero new trust assumptions; A2A theorems print `none`, Ring
   theorems print ONLY A21 + A22).
-/

section

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.FP16Rounding

private noncomputable def putCellWrites : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := by simp [DistState.putCell]
  read_other s p q v hne := by simp [DistState.putCell, Function.update_of_ne hne]
  local_frame s p v a := by unfold DistState.SameLocal; cases a <;> rfl
  commute s p q u v hne := by
    cases s
    simp only [DistState.putCell]
    congr 1
    funext x
    by_cases hxp : x = p
    · subst hxp; simp [Function.update_of_ne hne]
    · by_cases hxq : x = q
      · subst hxq; simp [Function.update_of_ne (Ne.symm hne)]
      · simp [Function.update_of_ne hxp, Function.update_of_ne hxq]

/-- Asymmetric FP16-exact post-GEMM fixture with distinct signs and dyadic fractions:
- Token 0: rank 0 `(3/2, 5/4)` (local sum `11/4`), rank 1 `(7, -1/2)` (local sum `13/2`),
  cross-rank sum `37/4 = 9.25`.
- Token 1: rank 0 `(16, 1/8)` (local sum `129/8`), rank 1 `(3/4, 5)` (local sum `23/4`),
  cross-rank sum `175/8 = 21.875`. -/
private def asymExactVals : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat :=
  ![ ![ ![![(3 : Rat) / 2], ![(5 : Rat) / 4]], ![![16], ![(1 : Rat) / 8]] ],
     ![ ![![7],             ![-(1 : Rat) / 2]], ![![(3 : Rat) / 4], ![5]] ] ]

private def asymExactWords : Fin 2 → Fin 2 → Fin 2 → Fin 1 → FP16Word :=
  fun q tok k c => roundFP16 (asymExactVals q tok k c)

private theorem asymExact_fin (q tok k : Fin 2) :
    (asymExactWords q tok k 0).toRat? = some (asymExactVals q tok k 0) := by
  fin_cases q <;> fin_cases tok <;> fin_cases k <;> decide +kernel

private theorem asymExact_local (q tok : Fin 2) :
    ExactOrderFP16 ((List.finRange 2).map fun k => asymExactVals q tok k 0) := by
  fin_cases q <;> fin_cases tok <;>
    exact ⟨fun z => by cases z <;> decide +kernel, trivial⟩

private theorem asymExact_cross_a2a (p : Fin 2) :
    ExactOrderFP16 ((a2aRankOrder p (0, 0)).map fun q =>
      ∑ k : Fin 2, asymExactVals q (finProdFinEquiv (p, (0 : Fin 1))) k 0) := by
  fin_cases p <;>
    exact ⟨fun z => by cases z <;> decide +kernel, trivial⟩

private theorem asymExact_cross_ring (r : Fin 2) :
    ExactOrderFP16 ((ringRankOrder r (0, 0)).map fun q =>
      ∑ k : Fin 2, asymExactVals q (finProdFinEquiv (r, (0 : Fin 1))) k 0) := by
  fin_cases r <;>
    exact ⟨fun z => by cases z <;> decide +kernel, trivial⟩

private theorem a2aInstalled_gv (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) (q tok k : Fin 2) :
    A2AConsumerPayload.gv (A2AConsumerComplete.installed (mkA2ACall values)) q (2 * tok.1 + k.1) =
      (values q tok k 0 : ℝ) := by
  rw [A2AConsumerImplements.gv_installed]
  exact mkA2ACall_gv values q tok k

private theorem a2aInstalled_premises (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) (keep : Bool) :
    (∀ x : A2AConsumerSound.Who,
      A2AConsumerGuards.Inv keep x (A2AConsumerSound.startOf x)
        ((A2AConsumerComplete.installed (mkA2ACall values)).view x.agent)) ∧
    A2AConsumerCounter.CounterZero (A2AConsumerComplete.installed (mkA2ACall values)) ∧
    A2AConsumerImplements.ReadyZero (A2AConsumerComplete.installed (mkA2ACall values)) ∧
    A2AConsumerWords.WordsZero (A2AConsumerComplete.installed (mkA2ACall values)) := by
  let s := mkA2ACall values
  have hst : ∀ x : A2AConsumerSound.Who,
      A2AConsumerGuards.Inv keep x (A2AConsumerSound.startOf x)
        ((A2AConsumerComplete.installed s).view x.agent) := by
    intro x
    have m := A2AConsumerGuards.inv_memFree keep x (A2AConsumerSound.startOf x)
    exact m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
      (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
        (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
          (m.sameLocal (DistState.sameLocal_putCell _ _ _ _)
            (mkA2ACall_start values keep x))))
  have hcz : A2AConsumerCounter.CounterZero (A2AConsumerComplete.installed s) := by
    intro r
    have h0 := (A2AConsumerCounter.counterZero_install s rfl rfl).2 r
    simp only [A2AConsumerComplete.installed]
    rw [DistState.cell_putCell_ne _ (fun e => by fin_cases r <;> simp [A2AConsumerCounter.counterAddr, A2AConsumer.readyAddr] at e),
      DistState.cell_putCell_ne _ (fun e => by fin_cases r <;> simp [A2AConsumerCounter.counterAddr, A2AConsumer.readyAddr] at e)]
    exact h0
  have hrz : A2AConsumerImplements.ReadyZero (A2AConsumerComplete.installed s) := by
    intro r
    fin_cases r
    · simp only [A2AConsumerComplete.installed]
      rw [DistState.cell_putCell_ne _ (by simp [A2AConsumer.readyAddr]), DistState.cell_putCell]
      rfl
    · simp only [A2AConsumerComplete.installed]
      rw [DistState.cell_putCell]
      rfl
  have hwz : A2AConsumerWords.WordsZero (A2AConsumerComplete.installed s) := by
    have keepW : ∀ q : Addr, q.region ≠ "counter" → q.region ≠ "ready" →
        (A2AConsumerComplete.installed s).cell q = s.cell q := by
      intro q h1 h2
      have n1 : ∀ r' : Nat, q ≠ A2AConsumerCounter.counterAddr r' := fun r' e => h1 (by rw [e]; rfl)
      have n2 : ∀ r' : Nat, q ≠ A2AConsumer.readyAddr r' := fun r' e => h2 (by rw [e]; rfl)
      simp only [A2AConsumerComplete.installed]
      rw [DistState.cell_putCell_ne _ (n2 1), DistState.cell_putCell_ne _ (n2 0),
        DistState.cell_putCell_ne _ (n1 1), DistState.cell_putCell_ne _ (n1 0)]
    refine ⟨fun r => ?_, fun q i => ?_⟩
    · rw [keepW _ (by simp [A2AConsumerWords.entryW, Frontend.RegionHandoff.perCta])
            (by simp [A2AConsumerWords.entryW, Frontend.RegionHandoff.perCta]),
        keepW _ (by simp [A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta])
            (by simp [A2AConsumerWords.exitW, Frontend.RegionHandoff.perCta])]
      exact (mkA2ACall_wordsZero values).1 r
    · rw [keepW _ (by simp [A2AConsumerRun.symmBarrier]) (by simp [A2AConsumerRun.symmBarrier])]
      exact (mkA2ACall_wordsZero values).2 q i
  exact ⟨hst, hcz, hrz, hwz⟩

private theorem ringInstalled_gv (values : Fin 2 → Fin 2 → Fin 2 → Fin 1 → Rat) (q tok k : Fin 2) :
    RingConsumerImplements.gv (RingConsumerComplete.ringInstalled (mkRingCall values)) q (2 * tok.1 + k.1) =
      (values q tok k 0 : ℝ) := by
  have heq : RingConsumerImplements.gv (RingConsumerComplete.ringInstalled (mkRingCall values)) q (2 * tok.1 + k.1) =
      RingConsumerImplements.gv (mkRingCall values) q (2 * tok.1 + k.1) := by
    simp only [RingConsumerImplements.gv, RingConsumerComplete.ringInstalled,
      RingConsumerSound.rsCounterInstalled, RingConsumerSound.symmSignalInstalled]
    repeat rw [DistState.cell_putCell_ne _ (by
      simp [RingConsumerFoot.gemmAddr, RingConsumerSound.counterAddr,
        RingConsumerSound.readyAddr, RingConsumerSound.symmSignalAddr, RingConsumerSound.rsCounterAddr])]
  rw [heq]
  exact mkRingCall_gv values q tok k

/-! ### 1. Concrete asymmetric FP16-exact positive witnesses -/

/-- Direct public instantiation of `d4ReduceScatterFP16_eq_reference_exact` on the asymmetric
dyadic-fraction fixture (`dst = 0 → 37/4`, `dst = 1 → 175/8`). -/
theorem d4_fp16_reference_exact_witness (dst : Fin 2) :
    ∃ z : Rat,
      (d4ReduceScatterFP16 a2aRankOrder asymExactWords dst (0, 0)).toRat? = some z ∧
      (z : ℝ) = Reference.output A2AConsumerPayload.hostOrder
        (fun q tok k c => (asymExactVals q tok k c : ℝ)) dst (0, 0) ∧
      z = if dst = 0 then (37 : Rat) / 4 else (175 : Rat) / 8 := by
  have hcov : (A2AConsumerPayload.hostOrder dst (0, 0)).Covers :=
    ⟨by simp [A2AConsumerPayload.hostOrder, ReduceOrder.leaves],
     fun x => by fin_cases x <;> simp [A2AConsumerPayload.hostOrder, ReduceOrder.leaves]⟩
  have hperm : (a2aRankOrder dst (0, 0)).Perm (List.finRange 2) := by
    show ([0, 1] : List (Fin 2)).Perm [0, 1]
    exact List.Perm.refl _
  obtain ⟨z, hzRat, hzReal⟩ := d4ReduceScatterFP16_eq_reference_exact
    A2AConsumerPayload.hostOrder a2aRankOrder asymExactWords asymExactVals dst 0 0
    hcov hperm
    (fun q k => asymExact_fin q (finProdFinEquiv (dst, (0 : Fin 1))) k)
    (fun q => asymExact_local q (finProdFinEquiv (dst, (0 : Fin 1))))
    (asymExact_cross_a2a dst)
  have hval : z = if dst = 0 then (37 : Rat) / 4 else (175 : Rat) / 8 := by
    fin_cases dst
    · have hdec : (d4ReduceScatterFP16 a2aRankOrder asymExactWords 0 (0, 0)).toRat? = some ((37 : Rat) / 4) := by
        decide +kernel
      change (d4ReduceScatterFP16 a2aRankOrder asymExactWords 0 (0, 0)).toRat? = some z at hzRat
      rw [hdec] at hzRat
      exact (Option.some.inj hzRat).symm
    · have hdec : (d4ReduceScatterFP16 a2aRankOrder asymExactWords 1 (0, 0)).toRat? = some ((175 : Rat) / 8) := by
        decide +kernel
      change (d4ReduceScatterFP16 a2aRankOrder asymExactWords 1 (0, 0)).toRat? = some z at hzRat
      rw [hdec] at hzRat
      exact (Option.some.inj hzRat).symm
  exact ⟨z, hzRat, hzReal, hval⟩

/-- Concrete non-vacuous positive witness on the signed A2A launch (`keep` arbitrary):
plugs into `d4_a2a_fp16_exact` (and `Completes`), confirming exact FP16 intermediate peer
`symm` cells (`11/4`, `13/2`, `129/8`, `23/4`) and exact `hostSum` readbacks `37/4` on rank 0
and `175/8` on rank 1. Zero trust assumptions. -/
theorem d4_fp16_a2a_exact_witness (keep : Bool) :
    ImplementsAll (A2AConsumerSound.launch keep putCellWrites)
      (A2AConsumerComplete.installed (mkA2ACall asymExactVals))
      (fun f =>
        A2AConsumerPayload.hostSum f.mem 0 = ((37 : Rat) / 4 : ℝ) ∧
        A2AConsumerPayload.hostSum f.mem 1 = ((175 : Rat) / 8 : ℝ) ∧
        (∀ p : Fin 2,
          ∃ z : Rat,
            (d4ReduceScatterFP16 a2aRankOrder asymExactWords p (0, 0)).toRat? = some z ∧
            A2AConsumerPayload.hostSum f.mem p = (z : ℝ))) ∧
    Completes (A2AConsumerSound.launch keep putCellWrites)
      (A2AConsumerComplete.installed (mkA2ACall asymExactVals)) := by
  obtain ⟨hst, hcz, hrz, hwz⟩ := a2aInstalled_premises asymExactVals keep
  obtain ⟨hsafe, hpost⟩ := d4_a2a_fp16_exact (keep := keep) (w := putCellWrites)
    hst hcz hrz hwz asymExactWords asymExactVals
    (a2aInstalled_gv asymExactVals) asymExact_fin asymExact_local asymExact_cross_a2a
  have hcomp := (mkA2ACall_host_implements_all asymExactVals keep putCellWrites).2
  refine ⟨⟨hsafe, fun sched f hrun hdone => ?_⟩, hcomp⟩
  obtain ⟨_, _, hcross⟩ := hpost sched f hrun hdone
  refine ⟨?_, ?_, hcross⟩
  · obtain ⟨z, hzRat, hzEq⟩ := hcross 0
    have hdec : (d4ReduceScatterFP16 a2aRankOrder asymExactWords 0 (0, 0)).toRat? = some ((37 : Rat) / 4) := by
      decide +kernel
    rw [hdec] at hzRat
    cases Option.some.inj hzRat
    simpa [Fin.val_zero] using hzEq
  · obtain ⟨z, hzRat, hzEq⟩ := hcross 1
    have hdec : (d4ReduceScatterFP16 a2aRankOrder asymExactWords 1 (0, 0)).toRat? = some ((175 : Rat) / 8) := by
      decide +kernel
    rw [hdec] at hzRat
    cases Option.some.inj hzRat
    simpa [Fin.val_one] using hzEq

/-- Concrete non-vacuous positive witness on the signed Ring launch (`keep` arbitrary):
plugs into `d4_ring_fp16_exact` (and `Completes`), confirming exact direct `output[0]`
readbacks `37/4` on rank 0 and `175/8` on rank 1 matching `d4ReduceScatterFP16 ringRankOrder`.
Carries ONLY A21 + A22. -/
theorem d4_fp16_ring_exact_witness (keep : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (RingConsumerSound.launch keep putCellWrites)
      (RingConsumerComplete.ringInstalled (mkRingCall asymExactVals))
      (fun f =>
        RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr 0 0)) = ((37 : Rat) / 4 : ℝ) ∧
        RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr 1 0)) = ((175 : Rat) / 8 : ℝ) ∧
        (∀ r : Fin 2,
          ∃ z : Rat,
            (d4ReduceScatterFP16 ringRankOrder asymExactWords r (0, 0)).toRat? = some z ∧
            f.mem.cell (RingConsumerFoot.outAddr r 0) = RingConsumerImplements.fp16Cell (z : ℝ) ∧
            RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr r 0)) = (z : ℝ))) ∧
    Completes (RingConsumerSound.launch keep putCellWrites)
      (RingConsumerComplete.ringInstalled (mkRingCall asymExactVals)) := by
  obtain ⟨hst, hcz, hrz, hsz, hrsz⟩ :=
    RingConsumerComplete.ringInstalled_premises (keep := keep) (mkRingCall asymExactVals)
      (mkRingCall_start asymExactVals keep)
  obtain ⟨hsafe, hpost⟩ := d4_ring_fp16_exact (keep := keep) (w := putCellWrites)
    hst hcz hrsz hrz hsz fsrc wsrc asymExactWords asymExactVals
    (ringInstalled_gv asymExactVals) asymExact_fin asymExact_local asymExact_cross_ring
  have hcomp := (mkRingCall_host_implements_all asymExactVals keep putCellWrites fsrc wsrc).2
  refine ⟨⟨hsafe, fun sched f hrun hdone => ?_⟩, hcomp⟩
  obtain ⟨_, hcross⟩ := hpost sched f hrun hdone
  refine ⟨?_, ?_, hcross⟩
  · obtain ⟨z, hzRat, _, hzVal⟩ := hcross 0
    have hdec : (d4ReduceScatterFP16 ringRankOrder asymExactWords 0 (0, 0)).toRat? = some ((37 : Rat) / 4) := by
      decide +kernel
    rw [hdec] at hzRat
    cases Option.some.inj hzRat
    simpa [Fin.val_zero] using hzVal
  · obtain ⟨z, hzRat, _, hzVal⟩ := hcross 1
    have hdec : (d4ReduceScatterFP16 ringRankOrder asymExactWords 1 (0, 0)).toRat? = some ((175 : Rat) / 8) := by
      decide +kernel
    rw [hdec] at hzRat
    cases Option.some.inj hzRat
    simpa [Fin.val_one] using hzVal

/-! ### 2. Concrete instantiations of both live negative examples on both signed launches -/

/-- Live Negative 1 (local top-k FP16 rounding: `2048 + 1` rounds to `2048`) on the signed
A2A launch (`keep` arbitrary). -/
theorem d4_fp16_neg_local_topk_a2a (keep : Bool) :
    (∀ q tok k : Fin 2, (localRoundNegWords q tok k 0).toRat? = some (localRoundNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => localRoundNegWords 0 0 k 0)).toRat? = some (2048 : Rat) ∧
    (d4ReduceScatterFP16 a2aRankOrder localRoundNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    ∃ sched f,
      Run (A2AConsumerSound.launch keep putCellWrites)
        ((A2AConsumerSound.launch keep putCellWrites).initial
          (A2AConsumerComplete.installed (mkA2ACall localRoundNegVals)))
        sched f ∧
      Complete f ∧
      ¬ DataRace (A2AConsumerSound.launch keep putCellWrites) f.history ∧
      A2AConsumerImplements.Post (mkA2ACall localRoundNegVals) f ∧
      A2AConsumerPayload.hostSum f.mem 0 = (2049 : ℝ) ∧
      ((2048 : Rat) : ℝ) ≠ A2AConsumerPayload.hostSum f.mem 0 :=
  d4_neg_local_topk_rounding_a2a keep putCellWrites

/-- Live Negative 1 (local top-k FP16 rounding: `2048 + 1` rounds to `2048`) on the signed
Ring launch (`keep` arbitrary; carries ONLY A21 + A22). -/
theorem d4_fp16_neg_local_topk_ring (keep : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    (∀ q tok k : Fin 2, (localRoundNegWords q tok k 0).toRat? = some (localRoundNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => localRoundNegWords 0 0 k 0)).toRat? = some (2048 : Rat) ∧
    (d4ReduceScatterFP16 ringRankOrder localRoundNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    ∃ sched f,
      Run (RingConsumerSound.launch keep putCellWrites)
        ((RingConsumerSound.launch keep putCellWrites).initial
          (RingConsumerComplete.ringInstalled (mkRingCall localRoundNegVals)))
        sched f ∧
      Complete f ∧
      ¬ DataRace (RingConsumerSound.launch keep putCellWrites) f.history ∧
      RingConsumerImplements.RingPost (mkRingCall localRoundNegVals) f ∧
      Reference.output RingConsumerImplements.ringOrder
        (RingConsumerImplements.rowsOf (mkRingCall localRoundNegVals)) 0 (0, 0) = (2049 : ℝ) ∧
      ((2048 : Rat) : ℝ) ≠ RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr 0 0)) :=
  d4_neg_local_topk_rounding_ring keep putCellWrites fsrc wsrc

/-- Live Negative 2 (cross-rank FP16 rounding: exact local sums `1024` and `1025`, cross-rank
sum `1024 + 1025` rounds to `2048`) on the signed A2A launch (`keep` arbitrary). -/
theorem d4_fp16_neg_cross_rank_a2a (keep : Bool) :
    (∀ q tok k : Fin 2, (crossRankNegWords q tok k 0).toRat? = some (crossRankNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 0 0 k 0)).toRat? = some (1024 : Rat) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 1 0 k 0)).toRat? = some (1025 : Rat) ∧
    (d4ReduceScatterFP16 a2aRankOrder crossRankNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    ∃ sched f,
      Run (A2AConsumerSound.launch keep putCellWrites)
        ((A2AConsumerSound.launch keep putCellWrites).initial
          (A2AConsumerComplete.installed (mkA2ACall crossRankNegVals)))
        sched f ∧
      Complete f ∧
      ¬ DataRace (A2AConsumerSound.launch keep putCellWrites) f.history ∧
      A2AConsumerImplements.Post (mkA2ACall crossRankNegVals) f ∧
      f.mem.cell (A2AConsumerPayload.symAddr 0 0) = A2AConsumerPayload.fp16Cell (1024 : ℝ) ∧
      f.mem.cell (A2AConsumerPayload.symAddr 0 1) = A2AConsumerPayload.fp16Cell (1025 : ℝ) ∧
      A2AConsumerPayload.hostSum f.mem 0 = (2049 : ℝ) ∧
      ((2048 : Rat) : ℝ) ≠ A2AConsumerPayload.hostSum f.mem 0 :=
  d4_neg_cross_rank_rounding_a2a keep putCellWrites

/-- Live Negative 2 (cross-rank FP16 rounding: exact local sums `1024` and `1025`, cross-rank
sum `1024 + 1025` rounds to `2048`) on the signed Ring launch (`keep` arbitrary; carries ONLY
A21 + A22). -/
theorem d4_fp16_neg_cross_rank_ring (keep : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    (∀ q tok k : Fin 2, (crossRankNegWords q tok k 0).toRat? = some (crossRankNegVals q tok k 0)) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 0 0 k 0)).toRat? = some (1024 : Rat) ∧
    (d4LocalTopkFP16 (fun k => crossRankNegWords 1 0 k 0)).toRat? = some (1025 : Rat) ∧
    (d4ReduceScatterFP16 ringRankOrder crossRankNegWords 0 (0, 0)).toRat? = some (2048 : Rat) ∧
    ∃ sched f,
      Run (RingConsumerSound.launch keep putCellWrites)
        ((RingConsumerSound.launch keep putCellWrites).initial
          (RingConsumerComplete.ringInstalled (mkRingCall crossRankNegVals)))
        sched f ∧
      Complete f ∧
      ¬ DataRace (RingConsumerSound.launch keep putCellWrites) f.history ∧
      RingConsumerImplements.RingPost (mkRingCall crossRankNegVals) f ∧
      Reference.output RingConsumerImplements.ringOrder
        (RingConsumerImplements.rowsOf (mkRingCall crossRankNegVals)) 0 (0, 0) = (2049 : ℝ) ∧
      ((2048 : Rat) : ℝ) ≠ RingConsumerImplements.fp16Val (f.mem.cell (RingConsumerFoot.outAddr 0 0)) :=
  d4_neg_cross_rank_rounding_ring keep putCellWrites fsrc wsrc

/-! ### 3. Axiom audits and `#guard_msgs`-pinned trust prints -/

#axiomsClean d4_fp16_reference_exact_witness
#axiomsClean d4_fp16_a2a_exact_witness
#axiomsClean d4_fp16_ring_exact_witness
#axiomsClean d4_fp16_neg_local_topk_a2a
#axiomsClean d4_fp16_neg_local_topk_ring
#axiomsClean d4_fp16_neg_cross_rank_a2a
#axiomsClean d4_fp16_neg_cross_rank_ring

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.FP16Rounding.d4ReduceScatterFP16_eq_reference_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.FP16Rounding.d4ReduceScatterFP16_eq_reference_exact

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.FP16Rounding.d4_a2a_fp16_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.FP16Rounding.d4_a2a_fp16_exact

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.FP16Rounding.d4_ring_fp16_exact:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.FP16Rounding.d4_ring_fp16_exact

/--
info: Trust assumptions used by d4_fp16_reference_exact_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_fp16_reference_exact_witness

/--
info: Trust assumptions used by d4_fp16_a2a_exact_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_fp16_a2a_exact_witness

/--
info: Trust assumptions used by d4_fp16_ring_exact_witness:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions d4_fp16_ring_exact_witness

/--
info: Trust assumptions used by d4_fp16_neg_local_topk_a2a:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_fp16_neg_local_topk_a2a

/--
info: Trust assumptions used by d4_fp16_neg_local_topk_ring:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions d4_fp16_neg_local_topk_ring

/--
info: Trust assumptions used by d4_fp16_neg_cross_rank_a2a:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_fp16_neg_cross_rank_a2a

/--
info: Trust assumptions used by d4_fp16_neg_cross_rank_ring:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions d4_fp16_neg_cross_rank_ring

end
