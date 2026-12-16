import bench.dist.moe.moe_reduce_ar.Proofs.HostConfigMultiToken
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 `moe_reduce_ar` Host-Config & Multi-Token Model (`#1517` Part 2)

Exercises only public exports (zero `open private`) of
`bench.dist.moe.moe_reduce_ar.Proofs.HostConfigMultiToken`, sitting **beside** the 11 signed D5
rows (none of the signed rows is presented as a special case of these theorems):

1. **Concrete Instance 1 (`geo1`: `R = 2`, `N_CHUNKS = 3 > 2`, `ntokens = 3 > 1` non-multiple of
   `BM`, `BM = 2 > 1`, `BN = 2 > 1` `= N_per_chunk`, `K = 2`, `P = 2`; `N = 6`, `M_tiles = 2`,
   tail row `3` masked out; all inputs and partial sums exact BF16 integers in `[1, 102] ⊂ [0, 256]`):**
   - `d5_hostConfig_geo1_tile_bijection`: host tile-assignment bijection (`blocks_n_per_chunk = 1`,
     CTA `0` owns tokens `0, 1`, CTA `1` owns token `2`, tail row `3` excluded).
   - `d5_hostConfig_geo1_sound`, `d5_hostConfig_geo1_drf`, `d5_hostConfig_geo1_no_fault`,
     `d5_hostConfig_geo1_hb`, `d5_hostConfig_geo1_implements_all`,
     `d5_hostConfig_geo1_can_complete`, `d5_hostConfig_geo1_completes`.
   - `d5_hostConfig_geo1_numeric_and_tail_frame`: exact reduced sums for all `2 × 3 × 3 × 2`
     valid coordinates, `gemm_counter = 0`, `gemm_done_flag = 1`, `topk_done_ptr = 1`,
     untouched masked tail row `tok = 3` (`reduceCell = 88`, `outCell = 77`), and untouched
     neighbor `otherAddr = 73`.
   - `d5_hostConfig_geo1_bf16_exact`: concrete software BF16 exactness at every coordinate.
   - Four concrete must-fail negative controls on `geo1`:
     - `d5_hostConfig_geo1_neg_tail_oob`: dropping `tok < ntokens` overwrites tail row `3` (`77 → 0`)
       and refutes `ImplementsAll`.
     - `d5_hostConfig_geo1_neg_dropped_gemm_flag`: dropping producer `gemm_done_flag` release
       refutes `Completes` and `CanCompleteFromEveryPrefix`.
     - `d5_hostConfig_geo1_neg_dropped_pre_barrier`: dropping the pre-publish grid barrier
       refutes `DRF` and `ImplementsAll`.
     - `d5_hostConfig_geo1_neg_mismatched_bn`: negative control of the model, which omits `mask_n`
       (`D5:608`, `D5:635`) and fixes one N-tile per chunk (not source behavior): mutating
       `tileCols? := some 1` (`1 < 2`) refutes `ImplementsAll` (column `1` keeps stale sentinel
       `99`), and mutating `tileCols? := some 3` (`3 > 2`) overlaps chunk `0` and chunk `1` write
       sets at `reduceCell` column `(ch = 1, lc = 0)`.

2. **Concrete Instance 2 (`geo2`: `R = 4`, `N_CHUNKS = 3 > 2`, `ntokens = 2`, `BM = 2`,
   `BN = 2 = N_per_chunk`, `K = 2`, `P = 2`; `N = 6`, `M_tiles = 1`, demonstrating the exact
   `D5:683–685` `pid 0`-per-chunk regime where CTA `0` owns the sole tile per chunk while CTA `1`
   owns 0 tiles; all inputs and partial sums exact BF16 integers in `[1, 132] ⊂ [0, 256]`):**
   - `d5_hostConfig_geo2_single_tile_pid0`: `M_tiles = 1`, CTA `0` owns all valid tokens, CTA `1`
     owns zero M-tiles.
   - `d5_hostConfig_geo2_implements_and_completes`: `SoundLaunch ∧ ImplementsAll ∧ Completes ∧
     CanCompleteFromEveryPrefix`.
   - `d5_hostConfig_geo2_numeric_and_frame`: exact reduced sums across all `4 × 2 × 3 × 2`
     coordinates, untouched out-of-bounds row `tok = 2` (`outCell = 66`), and `otherAddr = 73`. -/

namespace VeriTile.Tests.Dist.D5HostConfigMultiToken

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.HostConfigMultiToken
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-- Concrete `CellWrites` instance updating `cell` directly. -/
abbrev directWrites : CellWrites := putCellWrites

/-- Unrelated non-D5 neighbor address used to verify exterior memory framing. -/
def otherAddr : Addr := ⟨.global 0, "unrelated_neighbor_buf", 0⟩

theorem otherAddr_not_written (g : HostGeo) : ¬ WrittenByHostConfig g otherAddr := by
  intro h
  generalize hq : otherAddr = q at h
  cases h <;> simp [otherAddr, gemmCell, cntCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at hq

/-! ### 1. Concrete Instance 1: `R = 2, N_CHUNKS = 3, ntokens = 3, BM = 2, BN = 2, K = 2, P = 2` -/

/-- Host-configuration geometry with `ntokens = 3 > 1` (non-multiple of `BM = 2`), `BM = 2 > 1`,
`BN = 2 > 1` (`= N_per_chunk`), `N_CHUNKS = 3 > 2`, `R = 2`, `K = 2`, `P = 2` (`N = 6`, `M_tiles = 2`,
tail row `3` masked out). -/
abbrev geo1 : HostGeo where
  R := 2
  C := 3
  ntokens := 3
  K := 2
  BM := 2
  BN := 2
  P := 2
  hR := by omega
  hC := by omega
  hTok := by omega
  hK := by omega
  hBM := by omega
  hBN := by omega
  hP := by omega

/-- Asymmetric BF16-exact integer inputs for `geo1`: entries in `[1, 26]`, local sums in `[5, 49]`,
allreduce sums in `[12, 100] ⊂ [0, 256]`. -/
def sampleRats1 : Fin geo1.R → Fin geo1.ntokens → Fin geo1.K → Fin geo1.C → Fin geo1.BN → Rat :=
  fun r t k ch lc => ((r.val + 1) + 2 * t.val + 3 * k.val + 5 * ch.val + 7 * lc.val : Nat)

noncomputable def sampleInputs1 : Inputs geo1 :=
  fun r t k ch lc => (sampleRats1 r t k ch lc : ℝ)

/-- Expected exact integer allreduce output for `geo1` at `(t, ch, lc)`:
`12 + 8 * t + 20 * ch + 28 * lc` (`∈ [12, 96] ⊂ [0, 256]`). -/
def expectedVal1 (t : Fin geo1.ntokens) (ch : Fin geo1.C) (lc : Fin geo1.BN) : Rat :=
  ((12 + 8 * t.val + 20 * ch.val + 28 * lc.val : Nat) : Rat)

/-- Concrete initial state for `geo1` with cleared flags, nonzero sentinels on masked tail row `3`
(`reduceCell = 88`, `outCell = 77`), stale sentinel `99` on `outCell 0 0 0 1` (for the undersized
`BN = 1` negative control), and exterior neighbor sentinel `73` on `otherAddr`. -/
noncomputable def sampleInit1 : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun q =>
      if q = outCell geo1 0 3 0 0 then MemCell.real 77
      else if q = reduceCell geo1 0 3 0 0 then MemCell.real 88
      else if q = outCell geo1 0 0 0 1 then MemCell.real 99
      else if q = otherAddr then MemCell.real 73
      else .of .nat 0 }

theorem sampleInit1_cleared : ClearedFlags geo1 sampleInit1 := by
  intro r ch
  refine ⟨?_, ?_, ?_⟩
  · simp [sampleInit1, cntCell, outCell, reduceCell, otherAddr]
  · simp [sampleInit1, gemmDoneCell, outCell, reduceCell, otherAddr]
  · simp [sampleInit1, topkDoneCell, outCell, reduceCell, otherAddr]

/-- Concrete host tile-assignment bijection & partition check on `geo1`:
`blocks_n_per_chunk = 1`, `M_tiles = 2`, CTA `0` owns tokens `0, 1`, CTA `1` owns token `2`,
and padded tail row `3` lies outside `[0, ntokens)`. -/
theorem d5_hostConfig_geo1_tile_bijection :
    geo1.blocks_n_per_chunk = 1 ∧
    geo1.M_tiles = 2 ∧
    geo1.tailRow = 3 ∧
    ownerCTAOfTok geo1 ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    ownerCTAOfTok geo1 ⟨1, by decide⟩ = ⟨0, by decide⟩ ∧
    ownerCTAOfTok geo1 ⟨2, by decide⟩ = ⟨1, by decide⟩ ∧
    (∀ tc : Fin geo1.ntokens × Fin geo1.N, hostTileEncode geo1 (hostTileDecode geo1 tc) = tc) ∧
    (∀ x : ValidTileCoord geo1, hostTileDecode geo1 (hostTileEncode geo1 x) = x) := by
  have hbij := hostTileAssignment_bijection geo1
  exact ⟨hbij.1, by decide, by decide, by decide, by decide, by decide, hbij.2.1, hbij.2.2.1⟩

theorem d5_hostConfig_geo1_sound :
    SoundLaunch (repHostConfigLaunch geo1 sampleInputs1 directWrites) :=
  hostConfig_sound geo1 sampleInputs1 directWrites

theorem d5_hostConfig_geo1_drf :
    DRF (repHostConfigLaunch geo1 sampleInputs1 directWrites) sampleInit1 :=
  hostConfig_drf geo1 sampleInputs1 directWrites sampleInit1_cleared

theorem d5_hostConfig_geo1_no_fault :
    ∀ sched final,
      Run (repHostConfigLaunch geo1 sampleInputs1 directWrites)
        ((repHostConfigLaunch geo1 sampleInputs1 directWrites).initial sampleInit1) sched final →
      ¬ Fault (repHostConfigLaunch geo1 sampleInputs1 directWrites) final :=
  hostConfig_no_fault geo1 sampleInputs1 directWrites sampleInit1_cleared

theorem d5_hostConfig_geo1_hb
    {sched : Schedule} {final : Config (PC geo1)}
    (hrun : Run (repHostConfigLaunch geo1 sampleInputs1 directWrites)
      ((repHostConfigLaunch geo1 sampleInputs1 directWrites).initial sampleInit1) sched final) :
    (∀ (r : Fin geo1.R) (t : Fin geo1.ntokens) (k : Fin geo1.K) (ch : Fin geo1.C) (lc : Fin geo1.BN)
      (i j : Nat) (x y : Occurrence) (m₁ m₂ : Mode),
      let q := gemmCell geo1 r.val t.val k.val ch.val lc.val
      final.history[i]? = some x → final.history[j]? = some y →
      x.access q .store m₁ → y.access q .load m₂ →
      HB (repHostConfigLaunch geo1 sampleInputs1 directWrites) final.history q i j) ∧
    (∀ (peer : Fin geo1.R) (t : Fin geo1.ntokens) (ch : Fin geo1.C) (lc : Fin geo1.BN)
      (i j : Nat) (x y : Occurrence) (m₁ m₂ : Mode),
      let q := reduceCell geo1 peer.val t.val ch.val lc.val
      final.history[i]? = some x → final.history[j]? = some y →
      x.access q .store m₁ → y.access q .load m₂ →
      HB (repHostConfigLaunch geo1 sampleInputs1 directWrites) final.history q i j) :=
  hostConfig_hb geo1 sampleInputs1 directWrites sampleInit1_cleared hrun

theorem d5_hostConfig_geo1_implements_all :
    ImplementsAll (repHostConfigLaunch geo1 sampleInputs1 directWrites) sampleInit1
      (hostConfigPost geo1 sampleInputs1 sampleInit1) :=
  hostConfig_implements_all geo1 sampleInputs1 directWrites sampleInit1_cleared

theorem d5_hostConfig_geo1_can_complete :
    CanCompleteFromEveryPrefix (repHostConfigLaunch geo1 sampleInputs1 directWrites) sampleInit1 :=
  hostConfig_can_complete geo1 sampleInputs1 directWrites sampleInit1_cleared

theorem d5_hostConfig_geo1_completes :
    Completes (repHostConfigLaunch geo1 sampleInputs1 directWrites) sampleInit1 :=
  hostConfig_completes geo1 sampleInputs1 directWrites sampleInit1_cleared

/-- Concrete numeric readback on every completed run of `geo1` across all `2` ranks × `3` tokens ×
`3` chunks × `2` cols, plus exact flag values, **untouched masked tail row `3`** (`reduceCell = 88`,
`outCell = 77`), and untouched exterior neighbor `otherAddr = 73`. -/
theorem d5_hostConfig_geo1_numeric_and_tail_frame
    {sched : Schedule} {final : Config (PC geo1)}
    (hrun : Run (repHostConfigLaunch geo1 sampleInputs1 directWrites)
      ((repHostConfigLaunch geo1 sampleInputs1 directWrites).initial sampleInit1) sched final)
    (hcomp : Complete final) :
    (∀ (dst : Fin 2) (t : Fin 3) (ch : Fin 3) (lc : Fin 2),
      final.mem.cell (outCell geo1 dst.val t.val ch.val lc.val) =
        MemCell.real ((expectedVal1 t ch lc : Rat) : ℝ)) ∧
    (∀ (dst : Fin 2),
      final.mem.cell (outCell geo1 dst.val 0 0 0) = MemCell.real 12 ∧
      final.mem.cell (outCell geo1 dst.val 0 0 1) = MemCell.real 40 ∧
      final.mem.cell (outCell geo1 dst.val 1 1 0) = MemCell.real 40 ∧
      final.mem.cell (outCell geo1 dst.val 2 2 1) = MemCell.real 96) ∧
    (∀ (r : Fin 2) (ch : Fin 3),
      final.mem.cell (cntCell r.val ch.val) = .of .nat 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1 ∧
      final.mem.cell (topkDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell (reduceCell geo1 0 3 0 0) = MemCell.real 88 ∧
    final.mem.cell (outCell geo1 0 3 0 0) = MemCell.real 77 ∧
    final.mem.cell otherAddr = MemCell.real 73 := by
  have hpost := hostConfig_post geo1 sampleInputs1 directWrites sampleInit1_cleared hrun hcomp
  have hout : ∀ (dst : Fin 2) (t : Fin 3) (ch : Fin 3) (lc : Fin 2),
      final.mem.cell (outCell geo1 dst.val t.val ch.val lc.val) =
        MemCell.real ((expectedVal1 t ch lc : Rat) : ℝ) := by
    intro dst t ch lc
    rw [hpost.1 dst t ch lc, expectedOutput_eq]
    congr 1
    fin_cases t <;> fin_cases ch <;> fin_cases lc <;>
      (simp only [sampleInputs1, sampleRats1, expectedVal1, Fin.sum_univ_two]; norm_num)
  have htail := hostConfig_tail_rows_preserved geo1 sampleInputs1 directWrites sampleInit1_cleared
    hrun hcomp 0 3 (chZero geo1) (lcZero geo1) (le_refl 3)
  simp only [chZero, lcZero] at htail
  refine ⟨hout, fun dst => ⟨?_, ?_, ?_, ?_⟩,
    fun r ch => ⟨hpost.2.2.2.1 r ch, hpost.2.2.2.2.1 r ch, hpost.2.2.2.2.2.1 r ch⟩, ?_, ?_, ?_⟩
  · simpa [expectedVal1] using hout dst 0 0 0
  · simpa [expectedVal1] using hout dst 0 0 1
  · simpa [expectedVal1] using hout dst 1 1 0
  · simpa [expectedVal1] using hout dst 2 2 1
  · rw [htail.1]; simp [sampleInit1, reduceCell, outCell]
  · rw [htail.2]; simp [sampleInit1, outCell]
  · rw [hpost.2.2.2.2.2.2 otherAddr (otherAddr_not_written geo1)]
    simp [sampleInit1, otherAddr, reduceCell, outCell]

/-- Concrete software nearest-even BF16 exactness at every `(dst, t, ch, lc)` of `geo1`. -/
theorem d5_hostConfig_geo1_bf16_exact
    {sched : Schedule} {final : Config (PC geo1)}
    (hrun : Run (repHostConfigLaunch geo1 sampleInputs1 directWrites)
      ((repHostConfigLaunch geo1 sampleInputs1 directWrites).initial sampleInit1) sched final)
    (hcomp : Complete final)
    (dst : Fin geo1.R) (t : Fin geo1.ntokens) (ch : Fin geo1.C) (lc : Fin geo1.BN) :
    let words : Fin geo1.R → Fin geo1.K → VeriTile.Bench.T05.BF16.Word :=
      fun peer k => FP.round .bf16 .ieeeValue (sampleRats1 peer t k ch lc) false
    let localWord := fun peer : Fin geo1.R =>
      VeriTile.Bench.T05.BF16.addWords ((List.finRange geo1.K).map (words peer))
    let totalWord := VeriTile.Bench.T05.BF16.addWords ((List.finRange geo1.R).map localWord)
    ∃ z : Rat, totalWord.toRat? = some z ∧
      final.mem.cell (outCell geo1 dst.val t.val ch.val lc.val) = MemCell.real (z : ℝ) := by
  refine hostConfig_bf16_exact geo1 sampleRats1 directWrites sampleInit1_cleared hrun hcomp
    dst t ch lc (fun peer k => FP.round .bf16 .ieeeValue (sampleRats1 peer t k ch lc) false)
    ?_ ?_ ?_
  · intro peer k
    fin_cases peer <;> fin_cases k <;> fin_cases t <;> fin_cases ch <;> fin_cases lc <;>
      decide +kernel
  · intro peer
    fin_cases peer <;> fin_cases t <;> fin_cases ch <;> fin_cases lc <;>
      exact ⟨fun b => by cases b <;> decide +kernel, trivial⟩
  · fin_cases t <;> fin_cases ch <;> fin_cases lc <;>
      exact ⟨fun b => by cases b <;> decide +kernel, trivial⟩

/-! ### 2. Concrete Must-Fail Negative Witnesses on `geo1` (`ntokens = 3, BM = 2, BN = 2, C = 3, R = 2`) -/

/-- Negative witness 1: dropping `tok < ntokens` (`maskTailRows = false`) overwrites tail row `3`
sentinel `77 → 0` and refutes `ImplementsAll`. -/
theorem d5_hostConfig_geo1_neg_tail_oob :
    (∃ sched final,
      Run (hostConfigLaunch geo1 { maskTailRows := false } sampleInputs1 directWrites)
        ((hostConfigLaunch geo1 { maskTailRows := false } sampleInputs1 directWrites).initial sampleInit1)
        sched final ∧
      Complete final ∧
      final.mem.cell (outCell geo1 0 3 0 0) ≠ sampleInit1.cell (outCell geo1 0 3 0 0)) ∧
    ¬ ImplementsAll (hostConfigLaunch geo1 { maskTailRows := false } sampleInputs1 directWrites)
        sampleInit1 (hostConfigPost geo1 sampleInputs1 sampleInit1) := by
  have hsent : sampleInit1.cell (outCell geo1 0 geo1.tailRow 0 0) ≠
      MemCell.real (∑ peer : Fin geo1.R, ∑ k : Fin geo1.K,
        readReal sampleInit1 (gemmCell geo1 peer.val geo1.tailRow k.val 0 0)) := by
    have htail3 : geo1.tailRow = 3 := by decide
    rw [htail3]
    have hinit : sampleInit1.cell (outCell geo1 0 3 0 0) = MemCell.real 77 := by
      simp [sampleInit1]
    have hgemm : ∀ (peer : Fin 2) (k : Fin 2),
        readReal sampleInit1 (gemmCell geo1 peer.val 3 k.val 0 0) = 0 := by
      intro peer k
      exact readReal_nat sampleInit1 _ 0 (by simp [sampleInit1, gemmCell, outCell, reduceCell, otherAddr])
    rw [hinit]
    simp only [hgemm, Finset.sum_const_zero]
    intro h
    have hval := congrArg (fun c : MemCell => c.readAs .real) h
    simp only [MemCell.real, MemCell.of, MemCell.readAs, ↓reduceDIte, cast_eq] at hval
    have hval' := Option.some.inj (Option.some.inj hval)
    norm_num at hval'
  exact ⟨by simpa [show geo1.tailRow = 3 by decide] using
          dropped_tail_mask_overwrites_oob geo1 (by decide) sampleInputs1 directWrites sampleInit1_cleared hsent,
         dropped_tail_mask_not_implements_all geo1 (by decide) sampleInputs1 directWrites sampleInit1_cleared hsent⟩

/-- Negative witness 2: dropping producer `gemm_done_flag` publication refutes `Completes` and
`CanCompleteFromEveryPrefix`. -/
theorem d5_hostConfig_geo1_neg_dropped_gemm_flag :
    ¬ Completes (hostConfigLaunch geo1 { withProdPublish := false } sampleInputs1 directWrites)
        sampleInit1 ∧
    ¬ CanCompleteFromEveryPrefix
        (hostConfigLaunch geo1 { withProdPublish := false } sampleInputs1 directWrites)
        sampleInit1 :=
  dropped_gemm_flag_not_completes geo1 sampleInputs1 directWrites sampleInit1_cleared

/-- Negative witness 3: dropping the pre-publish grid barrier on `geo1` (`BM = 2 < 3 = ntokens`,
`P = 2`) refutes both `DRF` and `ImplementsAll`. -/
theorem d5_hostConfig_geo1_neg_dropped_pre_barrier :
    ¬ DRF (hostConfigLaunch geo1 { withPreBarrier := false } sampleInputs1 directWrites) sampleInit1 ∧
    ¬ ImplementsAll (hostConfigLaunch geo1 { withPreBarrier := false } sampleInputs1 directWrites)
        sampleInit1 (hostConfigPost geo1 sampleInputs1 sampleInit1) :=
  ⟨dropped_pre_barrier_not_drf geo1 (by decide) (by decide) sampleInputs1 directWrites sampleInit1_cleared,
   dropped_pre_barrier_not_implements_all geo1 (by decide) (by decide) sampleInputs1 directWrites sampleInit1_cleared⟩

/-- Negative witness 4 on `geo1` — negative controls of the model, which omits `mask_n`
(`D5:608`, `D5:635`) and fixes one N-tile per chunk (not source behavior, where `mask_n` prevents
next-chunk overlap and `blocks_n_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)` at `D5:589`
covers undersized `BLOCK_SIZE_N` with more N-tiles):
- Mutating `tileCols? := some 1` (`1 < 2`): leaves column `1` unwritten (retaining stale sentinel
  `99` ≠ `40`), refuting `ImplementsAll`;
- Mutating `tileCols? := some 3` (`3 > 2`): causes chunk `0` and chunk `1` write sets to overlap
  on `(ch = 1, lc = 0)`. -/
theorem d5_hostConfig_geo1_neg_mismatched_bn :
    ¬ ImplementsAll (hostConfigLaunch geo1 { tileCols? := some 1 } sampleInputs1 directWrites)
        sampleInit1 (hostConfigPost geo1 sampleInputs1 sampleInit1) ∧
    (reduceCell geo1 0 0 1 0 ∈ consLocalReduceWrites geo1 { tileCols? := some 3 } (rZero geo1) (pZero geo1) ⟨0, by decide⟩ ∧
     reduceCell geo1 0 0 1 0 ∈ consLocalReduceWrites geo1 { tileCols? := some 3 } (rZero geo1) (pZero geo1) ⟨1, by decide⟩) := by
  have hsent : sampleInit1.cell (outCell geo1 0 0 0 1) ≠
      MemCell.real (expectedOutput geo1 sampleInputs1 (rZero geo1) (tZero geo1) (chZero geo1) ⟨1, by decide⟩) := by
    have hinit : sampleInit1.cell (outCell geo1 0 0 0 1) = MemCell.real 99 := by
      simp [sampleInit1, outCell, tokColOff, reduceCell, HostGeo.N, HostGeo.N_per_chunk]
    rw [hinit, expectedOutput_eq]
    intro h
    have hval := congrArg (fun c : MemCell => c.readAs .real) h
    simp only [MemCell.real, MemCell.of, MemCell.readAs, ↓reduceDIte, cast_eq,
      sampleInputs1, sampleRats1, tZero, chZero, Fin.sum_univ_two] at hval
    have hval' := Option.some.inj (Option.some.inj hval)
    norm_num at hval'
  exact ⟨undersized_bn_not_implements_all geo1 1 (by decide) sampleInputs1 directWrites sampleInit1_cleared hsent,
         (oversized_bn_overlaps_next_chunk geo1 (by decide) 3 (by decide) (rZero geo1)).1⟩

/-! ### 3. Concrete Instance 2: `R = 4, N_CHUNKS = 3, ntokens = 2, BM = 2, BN = 2, K = 2, P = 2` (`pid 0` per chunk) -/

/-- Host-configuration geometry with `R = 4`, `N_CHUNKS = 3 > 2`, `ntokens = 2 = BM`, `BN = 2 = N_per_chunk`,
`K = 2`, `P = 2` (`N = 6`, `M_tiles = 1`: single tile per chunk owned solely by `pid = 0`). -/
abbrev geo2 : HostGeo where
  R := 4
  C := 3
  ntokens := 2
  K := 2
  BM := 2
  BN := 2
  P := 2
  hR := by omega
  hC := by omega
  hTok := by omega
  hK := by omega
  hBM := by omega
  hBN := by omega
  hP := by omega

/-- Asymmetric BF16-exact integer inputs for `geo2`: entries in `[1, 18]`, allreduce sums in
`[28, 132] ⊂ [0, 256]`. -/
def sampleRats2 : Fin geo2.R → Fin geo2.ntokens → Fin geo2.K → Fin geo2.C → Fin geo2.BN → Rat :=
  fun r t k ch lc => ((r.val + 1) + t.val + 2 * k.val + 3 * ch.val + 5 * lc.val : Nat)

noncomputable def sampleInputs2 : Inputs geo2 :=
  fun r t k ch lc => (sampleRats2 r t k ch lc : ℝ)

/-- Expected exact integer allreduce output for `geo2` at `(t, ch, lc)`:
`28 + 8 * t + 24 * ch + 40 * lc` (`∈ [28, 124] ⊂ [0, 256]`). -/
def expectedVal2 (t : Fin geo2.ntokens) (ch : Fin geo2.C) (lc : Fin geo2.BN) : Rat :=
  ((28 + 8 * t.val + 24 * ch.val + 40 * lc.val : Nat) : Rat)

noncomputable def sampleInit2 : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      if q = outCell geo2 0 2 0 0 then MemCell.real 66
      else if q = otherAddr then MemCell.real 73
      else .of .nat 0 }

theorem sampleInit2_cleared : ClearedFlags geo2 sampleInit2 := by
  intro r ch
  refine ⟨?_, ?_, ?_⟩
  · simp [sampleInit2, cntCell, outCell, otherAddr]
  · simp [sampleInit2, gemmDoneCell, outCell, otherAddr]
  · simp [sampleInit2, topkDoneCell, outCell, otherAddr]

/-- Concrete `D5:683–685` single-tile-per-chunk `pid = 0` check on `geo2` (`ntokens = 2 ≤ 2 = BM`). -/
theorem d5_hostConfig_geo2_single_tile_pid0 :
    geo2.M_tiles = 1 ∧
    (∀ t : Fin geo2.ntokens, ownerCTAOfTok geo2 t = ⟨0, by decide⟩) ∧
    (∀ mTile : Fin geo2.M_tiles, ownerCTA geo2 mTile ≠ ⟨1, by decide⟩) := by
  have h := hostTileAssignment_singleMTile_pid0 geo2 (by decide)
  exact ⟨h.1, h.2.1, h.2.2 ⟨1, by decide⟩ (by decide)⟩

theorem d5_hostConfig_geo2_implements_and_completes :
    SoundLaunch (repHostConfigLaunch geo2 sampleInputs2 directWrites) ∧
    ImplementsAll (repHostConfigLaunch geo2 sampleInputs2 directWrites) sampleInit2
      (hostConfigPost geo2 sampleInputs2 sampleInit2) ∧
    Completes (repHostConfigLaunch geo2 sampleInputs2 directWrites) sampleInit2 ∧
    CanCompleteFromEveryPrefix (repHostConfigLaunch geo2 sampleInputs2 directWrites) sampleInit2 :=
  ⟨hostConfig_sound geo2 sampleInputs2 directWrites,
   hostConfig_implements_all geo2 sampleInputs2 directWrites sampleInit2_cleared,
   hostConfig_completes geo2 sampleInputs2 directWrites sampleInit2_cleared,
   hostConfig_can_complete geo2 sampleInputs2 directWrites sampleInit2_cleared⟩

theorem d5_hostConfig_geo2_numeric_and_frame
    {sched : Schedule} {final : Config (PC geo2)}
    (hrun : Run (repHostConfigLaunch geo2 sampleInputs2 directWrites)
      ((repHostConfigLaunch geo2 sampleInputs2 directWrites).initial sampleInit2) sched final)
    (hcomp : Complete final) :
    (∀ (dst : Fin 4) (t : Fin 2) (ch : Fin 3) (lc : Fin 2),
      final.mem.cell (outCell geo2 dst.val t.val ch.val lc.val) =
        MemCell.real ((expectedVal2 t ch lc : Rat) : ℝ)) ∧
    (∀ (dst : Fin 4),
      final.mem.cell (outCell geo2 dst.val 0 0 0) = MemCell.real 28 ∧
      final.mem.cell (outCell geo2 dst.val 1 2 1) = MemCell.real 124) ∧
    final.mem.cell (outCell geo2 0 2 0 0) = MemCell.real 66 ∧
    final.mem.cell otherAddr = MemCell.real 73 := by
  have hpost := hostConfig_post geo2 sampleInputs2 directWrites sampleInit2_cleared hrun hcomp
  have hout : ∀ (dst : Fin 4) (t : Fin 2) (ch : Fin 3) (lc : Fin 2),
      final.mem.cell (outCell geo2 dst.val t.val ch.val lc.val) =
        MemCell.real ((expectedVal2 t ch lc : Rat) : ℝ) := by
    intro dst t ch lc
    rw [hpost.1 dst t ch lc, expectedOutput_eq]
    congr 1
    fin_cases t <;> fin_cases ch <;> fin_cases lc <;>
      (simp only [sampleInputs2, sampleRats2, expectedVal2, Fin.sum_univ_four, Fin.sum_univ_two]; norm_num)
  have htail := hostConfig_tail_rows_preserved geo2 sampleInputs2 directWrites sampleInit2_cleared
    hrun hcomp 0 2 (chZero geo2) (lcZero geo2) (le_refl 2)
  simp only [chZero, lcZero] at htail
  refine ⟨hout, fun dst => ⟨by simpa [expectedVal2] using hout dst 0 0 0,
    by simpa [expectedVal2] using hout dst 1 2 1⟩, ?_, ?_⟩
  · rw [htail.2]; simp [sampleInit2, outCell]
  · rw [hpost.2.2.2.2.2.2 otherAddr (otherAddr_not_written geo2)]
    simp [sampleInit2, otherAddr, outCell]

/-! ### 4. Axiom Hygiene & Pinned Trust Assumptions -/

#axiomsClean d5_hostConfig_geo1_tile_bijection
#axiomsClean d5_hostConfig_geo1_sound
#axiomsClean d5_hostConfig_geo1_drf
#axiomsClean d5_hostConfig_geo1_no_fault
#axiomsClean d5_hostConfig_geo1_hb
#axiomsClean d5_hostConfig_geo1_implements_all
#axiomsClean d5_hostConfig_geo1_can_complete
#axiomsClean d5_hostConfig_geo1_completes
#axiomsClean d5_hostConfig_geo1_numeric_and_tail_frame
#axiomsClean d5_hostConfig_geo1_bf16_exact
#axiomsClean d5_hostConfig_geo1_neg_tail_oob
#axiomsClean d5_hostConfig_geo1_neg_dropped_gemm_flag
#axiomsClean d5_hostConfig_geo1_neg_dropped_pre_barrier
#axiomsClean d5_hostConfig_geo1_neg_mismatched_bn
#axiomsClean d5_hostConfig_geo2_single_tile_pid0
#axiomsClean d5_hostConfig_geo2_implements_and_completes
#axiomsClean d5_hostConfig_geo2_numeric_and_frame

/-- info: Trust assumptions used by d5_hostConfig_geo1_tile_bijection:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_tile_bijection

/-- info: Trust assumptions used by d5_hostConfig_geo1_sound:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_sound

/-- info: Trust assumptions used by d5_hostConfig_geo1_drf:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_drf

/-- info: Trust assumptions used by d5_hostConfig_geo1_no_fault:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_no_fault

/-- info: Trust assumptions used by d5_hostConfig_geo1_hb:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_hb

/-- info: Trust assumptions used by d5_hostConfig_geo1_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_implements_all

/-- info: Trust assumptions used by d5_hostConfig_geo1_can_complete:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_can_complete

/-- info: Trust assumptions used by d5_hostConfig_geo1_completes:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_completes

/-- info: Trust assumptions used by d5_hostConfig_geo1_numeric_and_tail_frame:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_numeric_and_tail_frame

/-- info: Trust assumptions used by d5_hostConfig_geo1_bf16_exact:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_bf16_exact

/-- info: Trust assumptions used by d5_hostConfig_geo1_neg_tail_oob:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_neg_tail_oob

/-- info: Trust assumptions used by d5_hostConfig_geo1_neg_dropped_gemm_flag:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_neg_dropped_gemm_flag

/-- info: Trust assumptions used by d5_hostConfig_geo1_neg_dropped_pre_barrier:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_neg_dropped_pre_barrier

/-- info: Trust assumptions used by d5_hostConfig_geo1_neg_mismatched_bn:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo1_neg_mismatched_bn

/-- info: Trust assumptions used by d5_hostConfig_geo2_single_tile_pid0:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo2_single_tile_pid0

/-- info: Trust assumptions used by d5_hostConfig_geo2_implements_and_completes:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo2_implements_and_completes

/-- info: Trust assumptions used by d5_hostConfig_geo2_numeric_and_frame:
  none -/
#guard_msgs in #print_trust_assumptions d5_hostConfig_geo2_numeric_and_frame

end VeriTile.Tests.Dist.D5HostConfigMultiToken
