import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadLaunch
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadProofs
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadNegatives
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1968 (#1590 Parts 2+4): Per-Thread Parametric Ring Public Client

Public client (**zero `open private`**) instantiating the per-thread parametric-geometry D4 ring
proofs (`OtherGeomRingPerThreadLaunch`, `OtherGeomRingPerThreadProofs`,
`OtherGeomRingPerThreadNegatives`) sitting **beside** the six unchanged signed D4 rows and signed
`OtherGeom*` rows `303–310`, at two concrete multi-rank, multi-CTA, multi-thread geometries with
`reach := .ownRank`:

1. **`geom4x6T2` (4 ranks × 6 ring CTAs/rank × `T = 2` threads/CTA = 48 ring thread agents + 16 producers):**
   - `numRanks = 4`, `tokensPerRank = 3` (`ntokens = 12`), `topk = 2`, `nChunks = 2`,
     `nPerChunk = 4` (`N = 8`), `blockM = 1`, `blockN = 2` (`blocksPerChunkPerRank = 6`, all 6 ring
     CTAs and both threads `0, 1` active).
   - All six judgments: `SoundLaunch` (`none`), `DRF` (A21 + A22), `¬ Fault` (`none`),
     `CanCompleteFromEveryPrefix` (`none`), `Completes` (A21 + A22), `ImplementsAll` (A21 + A22)
     at `persist = false` and `true`, reading back exact nonzero reduced values across ranks,
     chunks, CTAs, and threads (`outAddr 0 0 0 0 = 24` on CTA 0 thr 0, `outAddr 0 0 0 1 = 32` on
     CTA 0 thr 1, `outAddr 3 2 1 3 = 136` on CTA 5 of 6 thr 1), counter resets (`cntAddr = 0`),
     exterior sentinel preservation (`42`), cross-chunk non-interference, and 4-rank BF16 exactness.
2. **`geom8x6T4` (8 ranks × 6 ring CTAs/rank × `T = 4` threads/CTA = 192 ring thread agents + 32 producers):**
   - `numRanks = 8`, `tokensPerRank = 2` (`ntokens = 16`), `topk = 2`, `nChunks = 2`,
     `nPerChunk = 12` (`N = 24`), `blockM = 1`, `blockN = 4` (`blocksPerChunkPerRank = 6`, all 6
     ring CTAs and all 4 threads `0..3` active).
   - All six judgments (`SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`,
     `ImplementsAll`) with exact output `16` on rank 0 CTA 0 thr 0 and rank 7 CTA 5 thr 3, counter
     resets, and exterior sentinel `42`.
3. **Must-fail intra-CTA `__syncthreads()` negative controls (`none`, zero A21/A22):**
   - Dropping Barrier A (`noBarA`, post-`signal_wait_until`, pinned `moe_reduce_rs_fixed.py:691`)
     breaks `DRF` (`¬ DRF`) on both `geom4x6T2` and `geom8x6T4`.
   - Dropping Barrier B (`noBarB`, pre-`rs_counter`, pinned `moe_reduce_rs_fixed.py:724`)
     breaks `DRF` (`¬ DRF`) on both `geom4x6T2` and `geom8x6T4`.
4. **`#axiomsClean`** on every theorem and **`#guard_msgs in #print_trust_assumptions`** pinning
   the exact trust footprint (`none` vs A21 + A22 only) on every headline and client theorem.
-/

namespace VeriTile.Tests.D4OtherGeomRingPerThread

section

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread
open scoped BigOperators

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

/-- Exterior sentinel address outside all D4 Ring regions. -/
def sentinelAddr : Addr := ⟨.global 0, "sentinel", 0⟩

private theorem sentinel_not_d4 (G : D4Geom) : ¬ G.IsD4GeomCell sentinelAddr := by
  rintro (⟨_, _, _, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, h⟩) <;>
    (have := congrArg Addr.region h
     simp [sentinelAddr, D4Geom.gemmAddr, D4Geom.cntAddr, D4Geom.flagAddr, D4Geom.rsCntAddr,
           D4Geom.symmSigAddr, D4Geom.k11Addr, D4Geom.symmBufAddr, D4Geom.outAddr] at this)

/-! ## Concrete Geometry 1: 4 Ranks × 6 Ring CTAs × `T = 2` Threads/CTA -/

/-- 4-rank, 3-token/rank (`ntokens = 12`), 2-chunk (`N_CHUNKS = 2`), `nPerChunk = 4` (`N = 8`),
`blockM = 1`, `blockN = 2`, 6-ring-CTA/rank (`blocksPerChunkPerRank = 6`, all 6 CTAs active),
exercising `T = 2` threads/CTA. -/
def geom4x6T2 : D4Geom where
  numRanks := 4
  tokensPerRank := 3
  topk := 2
  nChunks := 2
  nPerChunk := 4
  blockM := 1
  blockN := 2
  numProdPerChunk := 2
  numRingCtas := 6
  numA2ACtas := 16
  hRanks := by decide
  hTokens := by decide
  hTopk := by decide
  hChunks := by decide
  hNPerChunk := by decide
  hBlockM := by decide
  hBlockN := by decide
  hProd := by decide
  hRingCtas := by decide
  hA2ACtas := by decide

/-- Confirm all 6 ring CTAs and both threads `0, 1` are active on `geom4x6T2`. -/
theorem geom4x6T2_cta_thr_partition :
    geom4x6T2.blocksPerChunkPerRank = 6 ∧
    geom4x6T2.ringOwnerCta ⟨0, by decide⟩ ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    ringOwnerThr geom4x6T2 2 (by decide) ⟨0, by decide⟩ ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    geom4x6T2.ringOwnerCta ⟨0, by decide⟩ ⟨1, by decide⟩ = ⟨0, by decide⟩ ∧
    ringOwnerThr geom4x6T2 2 (by decide) ⟨0, by decide⟩ ⟨1, by decide⟩ = ⟨1, by decide⟩ ∧
    geom4x6T2.ringOwnerCta ⟨2, by decide⟩ ⟨3, by decide⟩ = ⟨5, by decide⟩ ∧
    ringOwnerThr geom4x6T2 2 (by decide) ⟨2, by decide⟩ ⟨3, by decide⟩ = ⟨1, by decide⟩ := by
  decide

/-- Exact small-integer rational GEMM inputs varying across all 6 coordinates `(q, dst, t, slot, ch, cl)`. -/
def ratVals4x6T2 (q dst : Fin geom4x6T2.numRanks) (t : Fin geom4x6T2.tokensPerRank)
    (slot : Fin 2) (ch : Fin geom4x6T2.nChunks) (cl : Fin geom4x6T2.nPerChunk) : Rat :=
  (q.val + 1 : Nat) + 2 * (dst.val : Nat) + (t.val : Nat) + (slot.val : Nat) +
    3 * (ch.val : Nat) + (cl.val : Nat)

/-- Real-valued lift of `ratVals4x6T2`. -/
def vals4x6T2 (q dst : Fin geom4x6T2.numRanks) (t : Fin geom4x6T2.tokensPerRank)
    (slot : Fin geom4x6T2.topk) (ch : Fin geom4x6T2.nChunks) (cl : Fin geom4x6T2.nPerChunk) : ℝ :=
  (ratVals4x6T2 q dst t ⟨slot.val, slot.isLt⟩ ch cl : ℝ)

/-- Alternate inputs agreeing with `vals4x6T2` on chunk `0` and shifted on chunk `1`. -/
def vals4x6T2Alt (q dst : Fin geom4x6T2.numRanks) (t : Fin geom4x6T2.tokensPerRank)
    (slot : Fin geom4x6T2.topk) (ch : Fin geom4x6T2.nChunks) (cl : Fin geom4x6T2.nPerChunk) : ℝ :=
  if ch.val = 0 then vals4x6T2 q dst t slot ch cl
  else vals4x6T2 q dst t slot ch cl + 10

/-- Cleared 4-rank initial state with exterior `sentinelAddr = 42`. -/
noncomputable def cleanState4 : DistState where
  numRanks := 4
  cell p := if p == sentinelAddr then .of .nat 42 else .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

private theorem cleanState4_cleared : ClearedPTGeomFlags geom4x6T2 cleanState4 where
  cntZero r ch := by
    have hne : geom4x6T2.cntAddr r ch ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.cntAddr, sentinelAddr] at this
    simp [cleanState4, hne]
  flagZero r ch := by
    have hne : geom4x6T2.flagAddr r ch ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.flagAddr, sentinelAddr] at this
    simp [cleanState4, hne]
  rsCntZero r ch seg := by
    have hne : geom4x6T2.rsCntAddr r ch seg ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.rsCntAddr, sentinelAddr] at this
    simp [cleanState4, hne]
  symmSigZero dst ch seg := by
    have hne : geom4x6T2.symmSigAddr dst ch seg ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.symmSigAddr, sentinelAddr] at this
    simp [cleanState4, hne]

private theorem vals4x6T2_sum_0000 :
    (∑ q : Fin geom4x6T2.numRanks, ∑ k : Fin geom4x6T2.topk,
      vals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨0, by decide⟩) = (24 : ℝ) := by
  change (∑ q : Fin 4, ∑ k : Fin 2,
    (ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨0, by decide⟩ : ℝ)) = 24
  simp [Fin.sum_univ_four, Fin.sum_univ_two, ratVals4x6T2]; norm_num

private theorem vals4x6T2_sum_0001 :
    (∑ q : Fin geom4x6T2.numRanks, ∑ k : Fin geom4x6T2.topk,
      vals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨1, by decide⟩) = (32 : ℝ) := by
  change (∑ q : Fin 4, ∑ k : Fin 2,
    (ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨1, by decide⟩ : ℝ)) = 32
  simp [Fin.sum_univ_four, Fin.sum_univ_two, ratVals4x6T2]; norm_num

private theorem vals4x6T2_sum_3213 :
    (∑ q : Fin geom4x6T2.numRanks, ∑ k : Fin geom4x6T2.topk,
      vals4x6T2 q ⟨3, by decide⟩ ⟨2, by decide⟩ k ⟨1, by decide⟩ ⟨3, by decide⟩) = (136 : ℝ) := by
  change (∑ q : Fin 4, ∑ k : Fin 2,
    (ratVals4x6T2 q ⟨3, by decide⟩ ⟨2, by decide⟩ k ⟨1, by decide⟩ ⟨3, by decide⟩ : ℝ)) = 136
  simp [Fin.sum_univ_four, Fin.sum_univ_two, ratVals4x6T2]; norm_num

/-! ### 4 Ranks × 6 Ring CTAs × `T = 2` Client Theorems (All 6 Judgments) -/

/-- 1. `SoundLaunch` on `geom4x6T2` (`none`). -/
theorem d4_ptgeom_4x6_t2_sound (persist : Bool) :
    SoundLaunch (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2) :=
  ringPTGeom_sound geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2

/-- 2. `DRF` on `geom4x6T2` (A21 + A22). -/
theorem d4_ptgeom_4x6_t2_drf (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    DRF (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2) cleanState4 :=
  ringPTGeom_drf geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2 cleanState4
    cleanState4_cleared fsrc wsrc

/-- 3. `¬ Fault` on `geom4x6T2` (`none`). -/
theorem d4_ptgeom_4x6_t2_no_fault (persist : Bool) :
    ∀ sched final,
      Run (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2)
        ((ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2).initial cleanState4)
        sched final →
      ¬ Fault (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2) final :=
  ringPTGeom_no_fault geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2 cleanState4
    cleanState4_cleared

/-- 4. `CanCompleteFromEveryPrefix` on `geom4x6T2` (`none`). -/
theorem d4_ptgeom_4x6_t2_can_complete (persist : Bool) :
    CanCompleteFromEveryPrefix
      (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2) cleanState4 :=
  ringPTGeom_can_complete geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2 cleanState4
    cleanState4_cleared

/-- 5–6. `ImplementsAll` + `Completes` on `geom4x6T2` (A21 + A22), reading back exact nonzero
reduced values across CTA 0 thr 0 (`24`), CTA 0 thr 1 (`32`), and CTA 5 of 6 thr 1 (`136`),
producer counter resets (`cntAddr = 0`), and exterior sentinel preservation (`42`). -/
theorem d4_ptgeom_4x6_t2_implements_all (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2) cleanState4
      (fun f =>
        f.mem.cell (geom4x6T2.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .fp16 (some 24) ∧
        f.mem.cell (geom4x6T2.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩) = .of .fp16 (some 32) ∧
        f.mem.cell (geom4x6T2.outAddr ⟨3, by decide⟩ ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨3, by decide⟩) = .of .fp16 (some 136) ∧
        f.mem.cell (geom4x6T2.cntAddr ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .nat 0 ∧
        f.mem.cell (geom4x6T2.cntAddr ⟨3, by decide⟩ ⟨1, by decide⟩) = .of .nat 0 ∧
        f.mem.cell sentinelAddr = .of .nat 42 ∧
        RingPTGeomPost geom4x6T2 vals4x6T2 cleanState4 f) ∧
    Completes (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2) cleanState4 := by
  obtain ⟨hsafe, hpost⟩ :=
    ringPTGeom_implements_all geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2
      cleanState4 cleanState4_cleared fsrc wsrc
  refine ⟨⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    ringPTGeom_completes geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2
      cleanState4 cleanState4_cleared fsrc wsrc⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨?_, ?_, ?_, hp.2.1 _ _, hp.2.1 _ _, ?_, hp⟩
  · rw [hp.1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩,
        geom4x6T2.refOutput_eq_sum _ _ _ _ _ _ (geom4x6T2.ringReduceOrder_covers _), vals4x6T2_sum_0000]
  · rw [hp.1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩,
        geom4x6T2.refOutput_eq_sum _ _ _ _ _ _ (geom4x6T2.ringReduceOrder_covers _), vals4x6T2_sum_0001]
  · rw [hp.1 ⟨3, by decide⟩ ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨3, by decide⟩,
        geom4x6T2.refOutput_eq_sum _ _ _ _ _ _ (geom4x6T2.ringReduceOrder_covers _), vals4x6T2_sum_3213]
  · rw [hp.2.2 sentinelAddr (sentinel_not_d4 geom4x6T2)]; simp [cleanState4]

/-- Multi-chunk output non-interference on `geom4x6T2` (A21 + A22). -/
theorem d4_ptgeom_4x6_t2_chunk_noninterference (persist : Bool)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config (RingPTPC geom4x6T2)}
    (hrun₁ : Run (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2)
      ((ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2).initial cleanState4)
      sched₁ f₁)
    (hcomp₁ : Complete f₁)
    (hrun₂ : Run (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2Alt)
      ((ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2Alt).initial cleanState4)
      sched₂ f₂)
    (hcomp₂ : Complete f₂)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ∀ r t cl, f₁.mem.cell (geom4x6T2.outAddr r t ⟨0, by decide⟩ cl) =
              f₂.mem.cell (geom4x6T2.outAddr r t ⟨0, by decide⟩ cl) :=
  ringPTGeom_chunk_noninterference geom4x6T2 2 (by decide) persist .ownRank putCellWrites
    vals4x6T2 vals4x6T2Alt ⟨0, by decide⟩ (fun _ _ _ _ _ => by simp [vals4x6T2Alt])
    cleanState4_cleared hrun₁ hcomp₁ hrun₂ hcomp₂ fsrc wsrc

/-- Concrete 4-rank software BF16 exactness at `(dst = 0, t = 0, ch = 0, cl = 0)` on `geom4x6T2`. -/
theorem d4_ptgeom_4x6_t2_bf16_exact (persist : Bool)
    {sched : Schedule} {f : Config (RingPTPC geom4x6T2)}
    (hrun : Run (ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2)
      ((ringPTGeomLaunch geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2).initial cleanState4)
      sched f)
    (hcomp : Complete f)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    let rankList : List (Fin geom4x6T2.numRanks) :=
      [⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨0, by decide⟩]
    let words : Fin geom4x6T2.numRanks → Fin 2 → T05.BF16.Word :=
      fun q j => FP.round .bf16 .ieeeValue
        (ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ j ⟨0, by decide⟩ ⟨0, by decide⟩) false
    let subtotalWord := fun q => FP.add .ieeeValue (words q 0) (words q 1)
    ∃ z : Rat,
      (T05.BF16.addWords (rankList.map subtotalWord)).toRat? = some z ∧
      f.mem.cell (geom4x6T2.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) =
        .of .fp16 (some (z : ℝ)) := by
  let rankList : List (Fin geom4x6T2.numRanks) :=
    [⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨0, by decide⟩]
  let words : Fin geom4x6T2.numRanks → Fin 2 → T05.BF16.Word :=
    fun q j => FP.round .bf16 .ieeeValue
      (ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ j ⟨0, by decide⟩ ⟨0, by decide⟩) false
  have hnd : rankList.Nodup := by decide
  have hfull : ∀ q : Fin geom4x6T2.numRanks, q ∈ rankList := by intro q; fin_cases q <;> decide
  have hfin : ∀ q j, (words q j).toRat? =
      some (ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ j ⟨0, by decide⟩ ⟨0, by decide⟩) := by
    intro q j; fin_cases q <;> fin_cases j <;> decide +kernel
  have hlocal : ∀ q : Fin geom4x6T2.numRanks,
      T05.BF16.Representable
        (ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ 0 ⟨0, by decide⟩ ⟨0, by decide⟩ +
         ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ 1 ⟨0, by decide⟩ ⟨0, by decide⟩) := by
    intro q; fin_cases q <;> intro neg <;> cases neg <;> decide +kernel
  have horder : T05.BF16.ExactOrder (rankList.map fun q =>
      ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ 0 ⟨0, by decide⟩ ⟨0, by decide⟩ +
      ratVals4x6T2 q ⟨0, by decide⟩ ⟨0, by decide⟩ 1 ⟨0, by decide⟩ ⟨0, by decide⟩) := by
    refine ⟨?_, ?_, ?_, trivial⟩
    · intro neg; cases neg <;> decide +kernel
    · intro neg; cases neg <;> decide +kernel
    · intro neg; cases neg <;> decide +kernel
  exact ringPTGeom_bf16_exact_coordinate geom4x6T2 2 (by decide) persist .ownRank putCellWrites rfl
    ratVals4x6T2 vals4x6T2 (fun _ _ _ _ _ _ => rfl) cleanState4_cleared hrun hcomp
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    rankList hnd hfull words hfin hlocal horder fsrc wsrc

/-! ## Concrete Geometry 2: 8 Ranks × 6 Ring CTAs × `T = 4` Threads/CTA -/

/-- 8-rank, 2-token/rank (`ntokens = 16`), 2-chunk (`N_CHUNKS = 2`), `nPerChunk = 12` (`N = 24`),
`blockM = 1`, `blockN = 4`, 6-ring-CTA/rank (`blocksPerChunkPerRank = 6`, all 6 CTAs active),
exercising `T = 4` threads/CTA (192 ring thread agents + 32 producer agents). -/
def geom8x6T4 : D4Geom where
  numRanks := 8
  tokensPerRank := 2
  topk := 2
  nChunks := 2
  nPerChunk := 12
  blockM := 1
  blockN := 4
  numProdPerChunk := 2
  numRingCtas := 6
  numA2ACtas := 16
  hRanks := by decide
  hTokens := by decide
  hTopk := by decide
  hChunks := by decide
  hNPerChunk := by decide
  hBlockM := by decide
  hBlockN := by decide
  hProd := by decide
  hRingCtas := by decide
  hA2ACtas := by decide

/-- Confirm all 6 ring CTAs and all 4 threads `0..3` are active on `geom8x6T4`. -/
theorem geom8x6T4_cta_thr_partition :
    geom8x6T4.blocksPerChunkPerRank = 6 ∧
    geom8x6T4.ringOwnerCta ⟨0, by decide⟩ ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    ringOwnerThr geom8x6T4 4 (by decide) ⟨0, by decide⟩ ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    geom8x6T4.ringOwnerCta ⟨0, by decide⟩ ⟨3, by decide⟩ = ⟨0, by decide⟩ ∧
    ringOwnerThr geom8x6T4 4 (by decide) ⟨0, by decide⟩ ⟨3, by decide⟩ = ⟨3, by decide⟩ ∧
    geom8x6T4.ringOwnerCta ⟨1, by decide⟩ ⟨11, by decide⟩ = ⟨5, by decide⟩ ∧
    ringOwnerThr geom8x6T4 4 (by decide) ⟨1, by decide⟩ ⟨11, by decide⟩ = ⟨3, by decide⟩ := by
  decide

/-- Constant unit GEMM inputs (`1`) on 8 ranks × `topk = 2` → every reduced output cell is `16`. -/
def unitVals8x6T4 : Fin geom8x6T4.numRanks → Fin geom8x6T4.numRanks →
    Fin geom8x6T4.tokensPerRank → Fin geom8x6T4.topk →
    Fin geom8x6T4.nChunks → Fin geom8x6T4.nPerChunk → ℝ :=
  fun _ _ _ _ _ _ => 1

/-- Cleared 8-rank initial state with exterior `sentinelAddr = 42`. -/
noncomputable def cleanState8 : DistState where
  numRanks := 8
  cell p := if p == sentinelAddr then .of .nat 42 else .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

private theorem cleanState8_cleared : ClearedPTGeomFlags geom8x6T4 cleanState8 where
  cntZero r ch := by
    have hne : geom8x6T4.cntAddr r ch ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.cntAddr, sentinelAddr] at this
    simp [cleanState8, hne]
  flagZero r ch := by
    have hne : geom8x6T4.flagAddr r ch ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.flagAddr, sentinelAddr] at this
    simp [cleanState8, hne]
  rsCntZero r ch seg := by
    have hne : geom8x6T4.rsCntAddr r ch seg ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.rsCntAddr, sentinelAddr] at this
    simp [cleanState8, hne]
  symmSigZero dst ch seg := by
    have hne : geom8x6T4.symmSigAddr dst ch seg ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.symmSigAddr, sentinelAddr] at this
    simp [cleanState8, hne]

private theorem unitVals8x6T4_sum (dst : Fin geom8x6T4.numRanks) (t : Fin geom8x6T4.tokensPerRank)
    (ch : Fin geom8x6T4.nChunks) (cl : Fin geom8x6T4.nPerChunk) :
    (∑ q : Fin geom8x6T4.numRanks, ∑ k : Fin geom8x6T4.topk, unitVals8x6T4 q dst t k ch cl) = (16 : ℝ) := by
  change (∑ _ : Fin 8, ∑ _ : Fin 2, (1 : ℝ)) = 16
  norm_num

/-! ### 8 Ranks × 6 Ring CTAs × `T = 4` Client Theorems (All 6 Judgments) -/

/-- 1. `SoundLaunch` on `geom8x6T4` (`none`). -/
theorem d4_ptgeom_8x6_t4_sound (persist : Bool) :
    SoundLaunch (ringPTGeomLaunch geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4) :=
  ringPTGeom_sound geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4

/-- 2. `DRF` on `geom8x6T4` (A21 + A22). -/
theorem d4_ptgeom_8x6_t4_drf (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    DRF (ringPTGeomLaunch geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4) cleanState8 :=
  ringPTGeom_drf geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4 cleanState8
    cleanState8_cleared fsrc wsrc

/-- 3. `¬ Fault` on `geom8x6T4` (`none`). -/
theorem d4_ptgeom_8x6_t4_no_fault (persist : Bool) :
    ∀ sched final,
      Run (ringPTGeomLaunch geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4)
        ((ringPTGeomLaunch geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4).initial cleanState8)
        sched final →
      ¬ Fault (ringPTGeomLaunch geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4) final :=
  ringPTGeom_no_fault geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4 cleanState8
    cleanState8_cleared

/-- 4. `CanCompleteFromEveryPrefix` on `geom8x6T4` (`none`). -/
theorem d4_ptgeom_8x6_t4_can_complete (persist : Bool) :
    CanCompleteFromEveryPrefix
      (ringPTGeomLaunch geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4) cleanState8 :=
  ringPTGeom_can_complete geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4 cleanState8
    cleanState8_cleared

/-- 5–6. `ImplementsAll` + `Completes` on `geom8x6T4` (A21 + A22), reading back exact `16` on
rank 0 CTA 0 thr 0 and rank 7 CTA 5 of 6 thr 3, counter resets, and exterior sentinel `42`. -/
theorem d4_ptgeom_8x6_t4_implements_all (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringPTGeomLaunch geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4) cleanState8
      (fun f =>
        f.mem.cell (geom8x6T4.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .fp16 (some 16) ∧
        f.mem.cell (geom8x6T4.outAddr ⟨7, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨11, by decide⟩) = .of .fp16 (some 16) ∧
        f.mem.cell (geom8x6T4.cntAddr ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .nat 0 ∧
        f.mem.cell (geom8x6T4.cntAddr ⟨7, by decide⟩ ⟨1, by decide⟩) = .of .nat 0 ∧
        f.mem.cell sentinelAddr = .of .nat 42 ∧
        RingPTGeomPost geom8x6T4 unitVals8x6T4 cleanState8 f) ∧
    Completes (ringPTGeomLaunch geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4) cleanState8 := by
  obtain ⟨hsafe, hpost⟩ :=
    ringPTGeom_implements_all geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4
      cleanState8 cleanState8_cleared fsrc wsrc
  refine ⟨⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    ringPTGeom_completes geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4
      cleanState8 cleanState8_cleared fsrc wsrc⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨?_, ?_, hp.2.1 _ _, hp.2.1 _ _, ?_, hp⟩
  · rw [hp.1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩,
        geom8x6T4.refOutput_eq_sum _ _ _ _ _ _ (geom8x6T4.ringReduceOrder_covers _), unitVals8x6T4_sum]
  · rw [hp.1 ⟨7, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨11, by decide⟩,
        geom8x6T4.refOutput_eq_sum _ _ _ _ _ _ (geom8x6T4.ringReduceOrder_covers _), unitVals8x6T4_sum]
  · rw [hp.2.2 sentinelAddr (sentinel_not_d4 geom8x6T4)]; simp [cleanState8]

/-! ## Must-Fail Intra-CTA `__syncthreads()` Negative Controls (`none`) -/

/-- Negative 1a (`geom4x6T2`): dropping intra-CTA `__syncthreads()` Barrier A (post-`signal_wait_until`,
pinned `moe_reduce_rs_fixed.py:691`) produces a data race (`¬ DRF`). -/
theorem d4_ptgeom_4x6_t2_neg_no_barA (persist : Bool) :
    ¬ DRF (negRingPTGeomLaunch .noBarA geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2) cleanState4 :=
  ringPTGeom_noBarA_not_drf geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2
    cleanState4 cleanState4_cleared ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide)

/-- Negative 1b (`geom8x6T4`): dropping intra-CTA `__syncthreads()` Barrier A produces `¬ DRF` on 8 ranks × 6 CTAs × `T = 4`. -/
theorem d4_ptgeom_8x6_t4_neg_no_barA (persist : Bool) :
    ¬ DRF (negRingPTGeomLaunch .noBarA geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4) cleanState8 :=
  ringPTGeom_noBarA_not_drf geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4
    cleanState8 cleanState8_cleared ⟨0, by decide⟩ ⟨3, by decide⟩ (by decide)

/-- Negative 2a (`geom4x6T2`): dropping intra-CTA `__syncthreads()` Barrier B (pre-`rs_counter`,
pinned `moe_reduce_rs_fixed.py:724`) produces a data race (`¬ DRF`). -/
theorem d4_ptgeom_4x6_t2_neg_no_barB (persist : Bool) :
    ¬ DRF (negRingPTGeomLaunch .noBarB geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2) cleanState4 :=
  ringPTGeom_noBarB_not_drf geom4x6T2 2 (by decide) persist .ownRank putCellWrites vals4x6T2
    cleanState4 cleanState4_cleared ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide)

/-- Negative 2b (`geom8x6T4`): dropping intra-CTA `__syncthreads()` Barrier B produces `¬ DRF` on 8 ranks × 6 CTAs × `T = 4`. -/
theorem d4_ptgeom_8x6_t4_neg_no_barB (persist : Bool) :
    ¬ DRF (negRingPTGeomLaunch .noBarB geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4) cleanState8 :=
  ringPTGeom_noBarB_not_drf geom8x6T4 4 (by decide) persist .ownRank putCellWrites unitVals8x6T4
    cleanState8 cleanState8_cleared ⟨0, by decide⟩ ⟨3, by decide⟩ (by decide)

end

/-! ## Axiom Audits & Trust Assumption Guards -/

#axiomsClean d4_ptgeom_4x6_t2_sound
#axiomsClean d4_ptgeom_4x6_t2_drf
#axiomsClean d4_ptgeom_4x6_t2_no_fault
#axiomsClean d4_ptgeom_4x6_t2_can_complete
#axiomsClean d4_ptgeom_4x6_t2_implements_all
#axiomsClean d4_ptgeom_4x6_t2_chunk_noninterference
#axiomsClean d4_ptgeom_4x6_t2_bf16_exact
#axiomsClean d4_ptgeom_8x6_t4_sound
#axiomsClean d4_ptgeom_8x6_t4_drf
#axiomsClean d4_ptgeom_8x6_t4_no_fault
#axiomsClean d4_ptgeom_8x6_t4_can_complete
#axiomsClean d4_ptgeom_8x6_t4_implements_all
#axiomsClean d4_ptgeom_4x6_t2_neg_no_barA
#axiomsClean d4_ptgeom_8x6_t4_neg_no_barA
#axiomsClean d4_ptgeom_4x6_t2_neg_no_barB
#axiomsClean d4_ptgeom_8x6_t4_neg_no_barB

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_sound:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_sound

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_drf:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_drf

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_no_fault

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_can_complete:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_can_complete

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_implements_all

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_chunk_noninterference:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_chunk_noninterference

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_bf16_exact:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_bf16_exact

/--
info: Trust assumptions used by d4_ptgeom_8x6_t4_sound:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_8x6_t4_sound

/--
info: Trust assumptions used by d4_ptgeom_8x6_t4_drf:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_8x6_t4_drf

/--
info: Trust assumptions used by d4_ptgeom_8x6_t4_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_8x6_t4_no_fault

/--
info: Trust assumptions used by d4_ptgeom_8x6_t4_can_complete:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_8x6_t4_can_complete

/--
info: Trust assumptions used by d4_ptgeom_8x6_t4_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_8x6_t4_implements_all

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_neg_no_barA:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_neg_no_barA

/--
info: Trust assumptions used by d4_ptgeom_8x6_t4_neg_no_barA:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_8x6_t4_neg_no_barA

/--
info: Trust assumptions used by d4_ptgeom_4x6_t2_neg_no_barB:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_4x6_t2_neg_no_barB

/--
info: Trust assumptions used by d4_ptgeom_8x6_t4_neg_no_barB:
  none
-/
#guard_msgs in #print_trust_assumptions d4_ptgeom_8x6_t4_neg_no_barB

end VeriTile.Tests.D4OtherGeomRingPerThread
