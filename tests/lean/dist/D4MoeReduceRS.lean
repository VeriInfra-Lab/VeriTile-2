import bench.dist.moe.moe_reduce_rs.Proofs.Negatives
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Public Client (`#187`)

Public client (no `open private`) instantiating the hand-built 14-actor D4 full-mesh
model (`launch Bool.true`), explicit software-BF16 exactness (`w B1 (a)`), model-level
two-call composition (`d4_two_call_reuse`, assuming an external quiescent point between
calls; no source-level repeated-call claim), and both negative witnesses:

1. `concrete_d4_judgments`: Instantiates `ImplementsAll`, `Completes`, and
   `CanCompleteFromEveryPrefix` from `ClearedD4Flags` on the 2-rank × 2-group × 2-slot ×
   2-column fixture matching `Reference.rows`, reading back exact `[[9, 19], [14, 9]]` at
   every `outAddr r col`, verifying model self-reset `cntAddr = 0` and `k11Addr = 0`,
   and preserving untouched neighbor cell `neighborAddr` (`42`).
2. `concrete_d4_bf16_exact`: Instantiates `d4_bf16_exact_coordinate` on every
   coordinate `(dst, col)` of the fixture, linking the completed model output
   cell `outAddr dst col` to exact software nearest-even BF16 arithmetic.
3. `concrete_d4_two_call_reuse`: Model-level composition running call 1 on `vals₁`
   (`[[9, 19], [14, 9]]`), applying `resetHostFlags` (clearing `flagAddr` and
   `gridFlagAddr` while relying on call 1's `cntAddr`/`k11Addr` self-resets under an
   assumed global quiescent point), and running call 2 on fresh `vals₂` reading back
   `[[13, 23], [18, 13]]` while keeping `neighborAddr = 42`.
4. `concrete_d4_stale_flag_negative`: Stale `flagAddr 0 0 = 1` (modelling unrepaired
   host `:920` before `:945`) allows `cons 0 0` to scatter stale sentinels
   `77 + 88 = 165` and `99 + 111 = 210` before any producer runs and breaks `DRF`.
5. `concrete_d4_release_counter_negative`: Unrepaired `repair = Bool.false`
   (`:243`/`:324` GPU `.release` counter ADD) breaks `DRF` from the exact same
   cleared initial state `cleanInit`.

`#print_trust_assumptions` prints `none` on these model theorems because the hand-built
model takes its primitives as given; representing the source rests on A1, A3, A8, A9, A14.
-/

section

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.Distributed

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

private def concreteReach : ShmemReach := .ownRank

/-- Untouched exterior cell outside all D4 address families. -/
private def neighborAddr : Addr := ⟨.global 0, "exterior_sentinel", 7⟩

private theorem neighbor_not_d4 : ¬ IsD4Cell neighborAddr := by
  rintro (⟨r, g, s, c, h⟩ | ⟨r, g, h⟩ | ⟨r, g, h⟩ | ⟨d, src, c, h⟩ | ⟨r, g, h⟩ | ⟨d, src, h⟩ | ⟨r, c, h⟩) <;>
    (have hreg := congrArg Addr.region h
     simp [neighborAddr, gemmAddr, cntAddr, flagAddr, symmAddr, gridFlagAddr, k11Addr, outAddr] at hreg)

/-- Call-1 rational post-GEMM fixture matching `Reference.rows` (`[[9, 19], [14, 9]]`). -/
private def call1Rat : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Rat :=
  ![ ![ ![![1, 2], ![3, 5]], ![![2, -1], ![5, 4]] ],
     ![ ![![7, 11], ![-2, 1]], ![![3, 8], ![4, -2]] ] ]

private def call1Vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ :=
  fun r g s c => (call1Rat r g s c : ℝ)

/-- Call-2 fresh post-GEMM fixture (`+1` at every entry → expected `[[13, 23], [18, 13]]`). -/
private def call2Vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ :=
  fun r g s c => call1Vals r g s c + 1

private def expectedCall1 : Fin 2 → Fin 2 → ℝ :=
  ![ ![9, 19], ![14, 9] ]

private def expectedCall2 : Fin 2 → Fin 2 → ℝ :=
  ![ ![13, 23], ![18, 13] ]

/-- Clean initial state: all D4 counters/flags/K11 words = `0`, neighbor sentinel = `42`. -/
private noncomputable def cleanInit : DistState where
  numRanks := 2
  context a := (DistState.single default).context a
  cell p := if p = neighborAddr then .of .nat 42 else .of .nat 0

private theorem cleanInit_cleared : ClearedD4Flags cleanInit := by
  refine ⟨fun r g => ?_, fun r g => ?_, fun r g => ?_, fun d src => ?_⟩
  · have hne : cntAddr r g ≠ neighborAddr := fun h => by
      have := congrArg Addr.region h; simp [cntAddr, neighborAddr] at this
    simp [cleanInit, hne]
  · have hne : flagAddr r g ≠ neighborAddr := fun h => by
      have := congrArg Addr.region h; simp [flagAddr, neighborAddr] at this
    simp [cleanInit, hne]
  · have hne : gridFlagAddr r g ≠ neighborAddr := fun h => by
      have := congrArg Addr.region h; simp [gridFlagAddr, neighborAddr] at this
    simp [cleanInit, hne]
  · have hne : k11Addr d src ≠ neighborAddr := fun h => by
      have := congrArg Addr.region h; simp [k11Addr, neighborAddr] at this
    simp [cleanInit, hne]

private theorem call1_ref_eq (r col : Fin 2) :
    Reference.output (chunk := 1) (fun _ _ => .add (.input 0) (.input 1))
      call1Vals r (0, col) = expectedCall1 r col := by
  unfold Reference.output
  rw [reduceScatter_twoRanks]
  fin_cases r <;> fin_cases col <;>
    norm_num [Fin.sum_univ_two, call1Vals, call1Rat, expectedCall1, finProdFinEquiv]

private theorem call2_ref_eq (r col : Fin 2) :
    Reference.output (chunk := 1) (fun _ _ => .add (.input 0) (.input 1))
      call2Vals r (0, col) = expectedCall2 r col := by
  unfold Reference.output
  rw [reduceScatter_twoRanks]
  fin_cases r <;> fin_cases col <;>
    norm_num [Fin.sum_univ_two, call2Vals, call1Vals, call1Rat, expectedCall2, finProdFinEquiv]

/-- 1. Full D4 distributed judgments and concrete output/reset/frame readbacks on `call1Vals`. -/
theorem concrete_d4_judgments :
    ImplementsAll (launch Bool.true concreteReach putCellWrites call1Vals) cleanInit
      (fun f =>
        (∀ r col : Fin 2, f.mem.cell (outAddr r col) = .of .bf16 (some (expectedCall1 r col))) ∧
        (∀ r g : Fin 2, f.mem.cell (cntAddr r g) = .of .nat 0) ∧
        (∀ d src : Fin 2, f.mem.cell (k11Addr d src) = .of .nat 0) ∧
        f.mem.cell neighborAddr = .of .nat 42) ∧
    Completes (launch Bool.true concreteReach putCellWrites call1Vals) cleanInit ∧
    CanCompleteFromEveryPrefix (launch Bool.true concreteReach putCellWrites call1Vals) cleanInit := by
  obtain ⟨⟨hSafe, hPost⟩, hComp, hEvery⟩ :=
    d4_moe_reduce_rs concreteReach putCellWrites call1Vals cleanInit cleanInit_cleared
  refine ⟨⟨hSafe, fun sched f hRun hDone => ?_⟩, hComp, hEvery⟩
  obtain ⟨hOut, hCnt, hK11, hFrame⟩ := hPost sched f hRun hDone
  refine ⟨fun r col => by rw [hOut r col, call1_ref_eq r col], hCnt, hK11, ?_⟩
  rw [hFrame neighborAddr neighbor_not_d4]
  simp [cleanInit]

/-- 2. Explicit software-BF16 exactness (`w B1 (a)`) on every coordinate `(dst, col)` of `call1Rat`. -/
theorem concrete_d4_bf16_exact {sched : Schedule} {f : Config PC}
    (hRun : Run (launch Bool.true concreteReach putCellWrites call1Vals)
      ((launch Bool.true concreteReach putCellWrites call1Vals).initial cleanInit) sched f)
    (hDone : Complete f)
    (dst col : Fin 2) :
    let words : Fin 2 → Fin 2 → T05.BF16.Word :=
      fun q j => FP.round .bf16 .ieeeValue (call1Rat q dst j col) false
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      f.mem.cell (outAddr dst col) = .of .bf16 (some (z : ℝ)) := by
  have hFin : ∀ q j : Fin 2,
      (FP.round .bf16 .ieeeValue (call1Rat q dst j col) false).toRat? = some (call1Rat q dst j col) := by
    fin_cases dst <;> fin_cases col <;> intro q j <;> fin_cases q <;> fin_cases j <;> decide +kernel
  have hLocal : ∀ q : Fin 2,
      T05.BF16.Representable (call1Rat q dst 0 col + call1Rat q dst 1 col) := by
    fin_cases dst <;> fin_cases col <;> intro q <;> fin_cases q <;> intro neg <;> cases neg <;> decide +kernel
  have hRank : T05.BF16.Representable
      ((call1Rat 0 dst 0 col + call1Rat 0 dst 1 col) +
       (call1Rat 1 dst 0 col + call1Rat 1 dst 1 col)) := by
    fin_cases dst <;> fin_cases col <;> intro neg <;> cases neg <;> decide +kernel
  exact d4_bf16_exact_coordinate call1Rat cleanInit cleanInit_cleared hRun hDone dst col
    (fun q j => FP.round .bf16 .ieeeValue (call1Rat q dst j col) false) hFin hLocal hRank

/-- 3. Consecutive two-call reuse (`bq Q3 (a)`): host resets ONLY `flagAddr`/`gridFlagAddr`,
leaving call 1's self-reset `cntAddr = 0` and `k11Addr = 0` untouched, and call 2 computes
`expectedCall2 = [[13, 23], [18, 13]]` while preserving `neighborAddr = 42`. -/
theorem concrete_d4_two_call_reuse :
    ∃ sched₁ f₁ sched₂ f₂,
      Run (launch Bool.true concreteReach putCellWrites call1Vals)
        ((launch Bool.true concreteReach putCellWrites call1Vals).initial cleanInit) sched₁ f₁ ∧
      Complete f₁ ∧
      (∀ r col : Fin 2, f₁.mem.cell (outAddr r col) = .of .bf16 (some (expectedCall1 r col))) ∧
      let s₁ := resetHostFlags putCellWrites f₁.mem
      ClearedD4Flags s₁ ∧
      Run (launch Bool.true concreteReach putCellWrites call2Vals)
        ((launch Bool.true concreteReach putCellWrites call2Vals).initial s₁) sched₂ f₂ ∧
      Complete f₂ ∧
      ¬ DataRace (launch Bool.true concreteReach putCellWrites call2Vals) f₂.history ∧
      (∀ r col : Fin 2, f₂.mem.cell (outAddr r col) = .of .bf16 (some (expectedCall2 r col))) ∧
      f₂.mem.cell neighborAddr = .of .nat 42 := by
  obtain ⟨sched₁, f₁, hRun₁, hDone₁, _⟩ :=
    d4_completes concreteReach putCellWrites call1Vals cleanInit cleanInit_cleared
  obtain ⟨hPost₁, hClr₁, ⟨_, hPost₂⟩, ⟨sched₂, f₂, hRun₂, hDone₂, hNoRace₂⟩, _, hFrame₁⟩ :=
    d4_two_call_reuse concreteReach putCellWrites call1Vals call2Vals cleanInit cleanInit_cleared hRun₁ hDone₁
  obtain ⟨hOut₂, _, _, hFrame₂⟩ := hPost₂ sched₂ f₂ hRun₂ hDone₂
  refine ⟨sched₁, f₁, sched₂, f₂, hRun₁, hDone₁,
    fun r col => by rw [hPost₁.1 r col, call1_ref_eq r col],
    hClr₁, hRun₂, hDone₂, hNoRace₂,
    fun r col => by rw [hOut₂ r col, call2_ref_eq r col], ?_⟩
  rw [hFrame₂ neighborAddr neighbor_not_d4, hFrame₁ neighborAddr neighbor_not_d4]
  simp [cleanInit]

/-- Stale initial state modelling unrepaired host `:920` before `:945`:
`flagAddr 0 0 = 1` and stale GEMM entries `77, 88, 99, 111`. -/
private noncomputable def staleInit : DistState :=
  ((((cleanInit.putCell (flagAddr 0 0) (.of .nat 1)).putCell
      (gemmAddr 0 0 0 0) (.of .bf16 (some 77))).putCell
      (gemmAddr 0 0 1 0) (.of .bf16 (some 88))).putCell
      (gemmAddr 0 0 0 1) (.of .bf16 (some 99))).putCell
      (gemmAddr 0 0 1 1) (.of .bf16 (some 111))

/-- 4. Concrete stale-flag negative: `cons 0 0` scatters stale `165` and `210` before any
producer runs, and the launch violates `DRF`. -/
theorem concrete_d4_stale_flag_negative :
    (∃ sched f,
      Run (launch Bool.true concreteReach putCellWrites call1Vals)
        ((launch Bool.true concreteReach putCellWrites call1Vals).initial staleInit) sched f ∧
      f.mem.cell (symmAddr 0 0 0) = .of .bf16 (some (165 : ℝ)) ∧
      f.mem.cell (symmAddr 0 0 1) = .of .bf16 (some (210 : ℝ)) ∧
      (∀ r g s, f.pc (prod r g s) = some (.ready .prodStore)) ∧
      (∀ x ∈ f.history, ∀ r g s, x.owner ≠ prod r g s)) ∧
    ¬ DRF (launch Bool.true concreteReach putCellWrites call1Vals) staleInit := by
  have hFlag : staleInit.cell (flagAddr 0 0) = .of .nat 1 := by
    have h0 : flagAddr 0 0 ≠ gemmAddr 0 0 1 1 := fun h => by have := congrArg Addr.region h; simp [flagAddr, gemmAddr] at this
    have h1 : flagAddr 0 0 ≠ gemmAddr 0 0 0 1 := fun h => by have := congrArg Addr.region h; simp [flagAddr, gemmAddr] at this
    have h2 : flagAddr 0 0 ≠ gemmAddr 0 0 1 0 := fun h => by have := congrArg Addr.region h; simp [flagAddr, gemmAddr] at this
    have h3 : flagAddr 0 0 ≠ gemmAddr 0 0 0 0 := fun h => by have := congrArg Addr.region h; simp [flagAddr, gemmAddr] at this
    simp [staleInit, DistState.putCell, Function.update_of_ne h0, Function.update_of_ne h1,
      Function.update_of_ne h2, Function.update_of_ne h3]
  have h00 : staleInit.cell (gemmAddr 0 0 0 0) = .of .bf16 (some 77) := by
    have h0 : gemmAddr 0 0 0 0 ≠ gemmAddr 0 0 1 1 := fun h => by cases (gemmAddr_inj h).2.2.1
    have h1 : gemmAddr 0 0 0 0 ≠ gemmAddr 0 0 0 1 := fun h => by cases (gemmAddr_inj h).2.2.2
    have h2 : gemmAddr 0 0 0 0 ≠ gemmAddr 0 0 1 0 := fun h => by cases (gemmAddr_inj h).2.2.1
    simp [staleInit, DistState.putCell, Function.update_of_ne h0, Function.update_of_ne h1, Function.update_of_ne h2]
  have h10 : staleInit.cell (gemmAddr 0 0 1 0) = .of .bf16 (some 88) := by
    have h0 : gemmAddr 0 0 1 0 ≠ gemmAddr 0 0 1 1 := fun h => by cases (gemmAddr_inj h).2.2.2
    have h1 : gemmAddr 0 0 1 0 ≠ gemmAddr 0 0 0 1 := fun h => by cases (gemmAddr_inj h).2.2.1
    simp [staleInit, DistState.putCell, Function.update_of_ne h0, Function.update_of_ne h1]
  have h01 : staleInit.cell (gemmAddr 0 0 0 1) = .of .bf16 (some 99) := by
    have h0 : gemmAddr 0 0 0 1 ≠ gemmAddr 0 0 1 1 := fun h => by cases (gemmAddr_inj h).2.2.1
    simp [staleInit, DistState.putCell, Function.update_of_ne h0]
  have h11 : staleInit.cell (gemmAddr 0 0 1 1) = .of .bf16 (some 111) := by
    simp [staleInit, DistState.putCell]
  have h := stale_flag_allows_early_scatter Bool.true concreteReach putCellWrites call1Vals
    staleInit 77 88 99 111 hFlag h00 h10 h01 h11
  refine ⟨?_, h.2⟩
  obtain ⟨sched, f, hRun, hs0, hs1, hpc, hhist⟩ := h.1
  refine ⟨sched, f, hRun, ?_, ?_, hpc, hhist⟩
  · simpa [show (77 : ℝ) + 88 = 165 by norm_num] using hs0
  · simpa [show (99 : ℝ) + 111 = 210 by norm_num] using hs1

/-- 5. Concrete original `.release` counter ADD negative (`repair = Bool.false`, `:243`/`:324`):
starting from the exact same `cleanInit`, `launch Bool.false` violates `DRF`. -/
theorem concrete_d4_release_counter_negative :
    ¬ DRF (launch Bool.false concreteReach putCellWrites call1Vals) cleanInit :=
  original_release_counter_not_drf concreteReach putCellWrites call1Vals cleanInit cleanInit_cleared

#axiomsClean concrete_d4_judgments
#axiomsClean concrete_d4_bf16_exact
#axiomsClean concrete_d4_two_call_reuse
#axiomsClean concrete_d4_stale_flag_negative
#axiomsClean concrete_d4_release_counter_negative

#print_trust_assumptions concrete_d4_judgments
#print_trust_assumptions concrete_d4_bf16_exact
#print_trust_assumptions concrete_d4_two_call_reuse
#print_trust_assumptions concrete_d4_stale_flag_negative
#print_trust_assumptions concrete_d4_release_counter_negative

end
