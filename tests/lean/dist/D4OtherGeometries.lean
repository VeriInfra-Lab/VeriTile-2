import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomBase
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingProofs
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AProofs
import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomNegatives
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 4: Other Geometries Public Client

Public client (**zero `open private`**) instantiating the parametric general-geometry D4
proofs (`OtherGeomBase`, `OtherGeomRingProofs`, `OtherGeomA2AProofs`, `OtherGeomNegatives`)
at concrete multi-rank, multi-token, multi-N, multi-chunk, multi-CTA geometries with exact
small-integer FP16/BF16 values and `reach := .ownRank`:

1. **`geom4x6`** (`numRanks = 4`, `tokensPerRank = 3` (`ntokens = 12`), `topk = 2`,
   `nChunks = 2`, `nPerChunk = 2` (`N = 4`), `blockM = 1`, `blockN = 1`,
   `numProdPerChunk = 2`, `numRingCtas = 6` matching host `:768`, `numA2ACtas = 16`
   matching host `:741`, so all 6 ring CTAs/rank own active tiles):
   - Ring (`persist = false` and `persist = true`, `reach = .ownRank`):
     `SoundLaunch`, `CanCompleteFromEveryPrefix` (zero A21/A22), `ImplementsAll` +
     `Completes` (A21 + A22) with concrete nonzero readbacks across ranks, chunks, and CTAs
     (`outAddr 0 0 0 0 = 24` on CTA 0 / chunk 0 / rank 0; `outAddr 3 2 1 1 = 120` on
     CTA 5 of 6 / chunk 1 / rank 3), counter reset `cntAddr = 0`, exterior sentinel `42`,
     cross-chunk non-interference (`d4_geom4x6_ring_chunk_noninterference`), and 4-rank
     software BF16 exactness (`d4_geom4x6_ring_bf16_exact`).
   - A2A (`persist = false` and `persist = true`, `reach = .ownRank`, **zero A21/A22**):
     `SoundLaunch`, `CanCompleteFromEveryPrefix`, `ImplementsAll` + `Completes` with
     concrete nonzero readbacks (`24` and `120`), `cntAddr = 0`, `k11Addr = 0`, exterior
     sentinel `42`, and cross-chunk non-interference (`d4_geom4x6_a2a_chunk_noninterference`).
2. **`geom8x6`** (`numRanks = 8`, `tokensPerRank = 2` (`ntokens = 16`), `topk = 2`,
   `nChunks = 2`, `nPerChunk = 3` (`N = 6`), `blockM = 1`, `blockN = 1`,
   `numRingCtas = 6`, `numA2ACtas = 16`):
   - 8-rank Ring (`ImplementsAll` + `Completes`, reading back `16` on rank 0 CTA 0 and
     rank 7 CTA 5) and 8-rank A2A (`ImplementsAll` + `Completes`, **zero A21/A22**).
3. **Five load-bearing negative controls** on `negGeom4x6` at `reach := .ownRank` (all
   zero A21/A22): overlapping 6-CTA write race, missing 6th ring CTA postcondition failure,
   aliased `N_CHUNKS = 2` ready-flag race, hardcoded 2-rank wrap failure on 4 ranks, and
   unrepaired `.atomic .sys .release` `rs_counter` RMW race at 4 ranks × 2 chunks × 6 CTAs.
4. **`#axiomsClean`** on every theorem and **`#guard_msgs in #print_trust_assumptions`**
   pinning the exact trust footprint of the headline theorems and client witnesses.

**Scope honesty:** These proofs cover the abstract parametric `Dist.Launch` models over
arbitrary `D4Geom` (not compiled Triton-distributed Python AST slices at larger geometries);
A21 (`d4_ring_signal_fence_cumulative`) and A22 (`d4_ring_signal_wait_acquire`) remain
explicit premises on the ring path's `DRF`/`Completes`/`ImplementsAll` theorems, while
`ringGeom_sound`, `ringGeom_can_complete`, all A2A theorems, and all five negative controls
carry zero trust assumptions (`none`).
-/

section

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeomRing
open VeriTile.Bench.MoeReduceRS.OtherGeomA2A
open VeriTile.Bench.MoeReduceRS.OtherGeomNegatives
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

/-! ## Concrete Geometry 1: 4 Ranks, 12 Tokens, 2 Chunks, N = 4, 6 Ring CTAs, 16 A2A CTAs -/

/-- 4-rank, 3-token/rank (`ntokens = 12`), 2-chunk (`N_CHUNKS = 2`), `N = 4`,
6-ring-CTA/rank (all 6 CTAs active: `blocksPerChunkPerRank = 6`), 16-A2A-CTA/rank geometry. -/
def geom4x6 : D4Geom := negGeom4x6

/-- Confirm all 6 ring CTAs/rank are active on `geom4x6` (tile `(2, 1)` belongs to CTA `5`). -/
theorem geom4x6_cta_partition :
    geom4x6.blocksPerChunkPerRank = 6 ∧
    geom4x6.ringOwnerCta ⟨0, by decide⟩ ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    geom4x6.ringOwnerCta ⟨2, by decide⟩ ⟨1, by decide⟩ = ⟨5, by decide⟩ := by
  decide

/-- Exact small-integer rational GEMM inputs (`≤ 18`, exact in FP16 and BF16) varying across
all 6 coordinates `(q, dst, t, slot, ch, cl)`. -/
def ratVals4x6 (q dst : Fin geom4x6.numRanks) (t : Fin geom4x6.tokensPerRank)
    (slot : Fin 2) (ch : Fin geom4x6.nChunks) (cl : Fin geom4x6.nPerChunk) : Rat :=
  (q.val + 1 : Nat) + 2 * (dst.val : Nat) + (t.val : Nat) + (slot.val : Nat) +
    3 * (ch.val : Nat) + (cl.val : Nat)

/-- Real-valued lift of `ratVals4x6`. -/
def vals4x6 (q dst : Fin geom4x6.numRanks) (t : Fin geom4x6.tokensPerRank)
    (slot : Fin geom4x6.topk) (ch : Fin geom4x6.nChunks) (cl : Fin geom4x6.nPerChunk) : ℝ :=
  (ratVals4x6 q dst t ⟨slot.val, slot.isLt⟩ ch cl : ℝ)

/-- Alternate inputs agreeing with `vals4x6` on chunk `0` but adding `10` on chunk `1`
(for multi-chunk non-interference witnesses). -/
def vals4x6Alt (q dst : Fin geom4x6.numRanks) (t : Fin geom4x6.tokensPerRank)
    (slot : Fin geom4x6.topk) (ch : Fin geom4x6.nChunks) (cl : Fin geom4x6.nPerChunk) : ℝ :=
  if ch.val = 0 then vals4x6 q dst t slot ch cl
  else vals4x6 q dst t slot ch cl + 10

/-- Exterior sentinel address outside all D4 Ring and A2A regions. -/
def sentinelAddr : Addr := ⟨.global 0, "sentinel", 0⟩

/-- Cleared 4-rank initial state with exterior `sentinelAddr = 42`. -/
noncomputable def cleanState4 : DistState where
  numRanks := 4
  cell p := if p == sentinelAddr then .of .nat 42 else .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

private theorem cleanState4_clearedRing : ClearedRingFlags geom4x6 cleanState4 where
  cntZero r ch := by
    have hne : geom4x6.cntAddr r ch ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.cntAddr, sentinelAddr] at this
    simp [cleanState4, hne]
  flagZero r ch := by
    have hne : geom4x6.flagAddr r ch ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.flagAddr, sentinelAddr] at this
    simp [cleanState4, hne]
  rsCntZero r ch seg := by
    have hne : geom4x6.rsCntAddr r ch seg ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.rsCntAddr, sentinelAddr] at this
    simp [cleanState4, hne]
  symmSigZero dst ch seg := by
    have hne : geom4x6.symmSigAddr dst ch seg ≠ sentinelAddr := fun h => by
      have := congrArg Addr.region h; simp [D4Geom.symmSigAddr, sentinelAddr] at this
    simp [cleanState4, hne]

private theorem cleanState4_clearedA2A : ClearedA2AFlags geom4x6 cleanState4 :=
  ⟨cleanState4_clearedRing.cntZero,
   cleanState4_clearedRing.flagZero,
   fun r => by
     have hne : a2aBarCntAddr geom4x6 r ≠ sentinelAddr := fun h => by
       have := congrArg Addr.region h; simp [a2aBarCntAddr, sentinelAddr] at this
     simp [cleanState4, hne],
   fun r => by
     have hne : a2aBarFlagAddr geom4x6 r ≠ sentinelAddr := fun h => by
       have := congrArg Addr.region h; simp [a2aBarFlagAddr, sentinelAddr] at this
     simp [cleanState4, hne],
   fun dst src => by
     have hne : geom4x6.k11Addr dst src ≠ sentinelAddr := fun h => by
       have := congrArg Addr.region h; simp [D4Geom.k11Addr, sentinelAddr] at this
     simp [cleanState4, hne]⟩

private theorem sentinel_not_d4 : ¬ geom4x6.IsD4GeomCell sentinelAddr := by
  rintro (⟨_, _, _, _, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, h⟩) <;>
    (have := congrArg Addr.region h
     simp [sentinelAddr, D4Geom.gemmAddr, D4Geom.cntAddr, D4Geom.flagAddr, D4Geom.rsCntAddr,
           D4Geom.symmSigAddr, D4Geom.k11Addr, D4Geom.symmBufAddr, D4Geom.outAddr] at this)

private theorem sentinel_not_a2a : ¬ IsA2AGeomCell geom4x6 sentinelAddr := by
  rintro (h | ⟨_, h⟩ | ⟨_, h⟩)
  · exact sentinel_not_d4 h
  · have := congrArg Addr.region h; simp [sentinelAddr, a2aBarCntAddr] at this
  · have := congrArg Addr.region h; simp [sentinelAddr, a2aBarFlagAddr] at this

private theorem vals4x6_sum_0000 :
    (∑ q : Fin geom4x6.numRanks, ∑ k : Fin geom4x6.topk,
      vals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨0, by decide⟩) = (24 : ℝ) := by
  change (∑ q : Fin 4, ∑ k : Fin 2,
    (ratVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨0, by decide⟩ : ℝ)) = 24
  simp [Fin.sum_univ_four, Fin.sum_univ_two, ratVals4x6]; norm_num

private theorem vals4x6_sum_3211 :
    (∑ q : Fin geom4x6.numRanks, ∑ k : Fin geom4x6.topk,
      vals4x6 q ⟨3, by decide⟩ ⟨2, by decide⟩ k ⟨1, by decide⟩ ⟨1, by decide⟩) = (120 : ℝ) := by
  change (∑ q : Fin 4, ∑ k : Fin 2,
    (ratVals4x6 q ⟨3, by decide⟩ ⟨2, by decide⟩ k ⟨1, by decide⟩ ⟨1, by decide⟩ : ℝ)) = 120
  simp [Fin.sum_univ_four, Fin.sum_univ_two, ratVals4x6]; norm_num

/-! ### 4-Rank × 6-CTA Ring Client Theorems (`reach := .ownRank`) -/

/-- 1. Unconditional `SoundLaunch` for the 4-rank, 2-chunk, 6-CTA/rank Ring launch (`none`). -/
theorem d4_geom4x6_ring_sound (persist : Bool) :
    SoundLaunch (ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6) :=
  ringGeom_sound geom4x6 persist .ownRank putCellWrites vals4x6

/-- 2. `CanCompleteFromEveryPrefix` for the 4-rank, 2-chunk, 6-CTA/rank Ring launch (**zero** A21/A22). -/
theorem d4_geom4x6_ring_can_complete (persist : Bool) :
    CanCompleteFromEveryPrefix (ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6) cleanState4 :=
  ringGeom_can_complete geom4x6 persist .ownRank putCellWrites vals4x6 cleanState4 cleanState4_clearedRing

/-- 3. Full `ImplementsAll` + `Completes` for the 4-rank, 2-chunk, 6-CTA/rank Ring launch
(`persist = false` and `true`, `reach = .ownRank`), reading back exact nonzero outputs across
ranks, chunks, and CTAs (`outAddr 0 0 0 0 = 24` from CTA 0, `outAddr 3 2 1 1 = 120` from CTA 5
of 6), producer counter resets, and exterior sentinel preservation (`42`). -/
theorem d4_geom4x6_ring_implements_all (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6) cleanState4
      (fun f =>
        f.mem.cell (geom4x6.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .fp16 (some 24) ∧
        f.mem.cell (geom4x6.outAddr ⟨3, by decide⟩ ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩) = .of .fp16 (some 120) ∧
        f.mem.cell (geom4x6.cntAddr ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .nat 0 ∧
        f.mem.cell (geom4x6.cntAddr ⟨3, by decide⟩ ⟨1, by decide⟩) = .of .nat 0 ∧
        f.mem.cell sentinelAddr = .of .nat 42 ∧
        RingGeomPost geom4x6 vals4x6 cleanState4 f) ∧
    Completes (ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6) cleanState4 := by
  obtain ⟨hsafe, hpost⟩ :=
    ringGeom_implements_all geom4x6 persist .ownRank putCellWrites vals4x6 cleanState4 cleanState4_clearedRing fsrc wsrc
  refine ⟨⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    ringGeom_completes geom4x6 persist .ownRank putCellWrites vals4x6 cleanState4 cleanState4_clearedRing fsrc wsrc⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨?_, ?_, hp.2.1 _ _, hp.2.1 _ _, ?_, hp⟩
  · rw [hp.1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩,
        geom4x6.refOutput_eq_sum _ _ _ _ _ _ (geom4x6.ringReduceOrder_covers _), vals4x6_sum_0000]
  · rw [hp.1 ⟨3, by decide⟩ ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩,
        geom4x6.refOutput_eq_sum _ _ _ _ _ _ (geom4x6.ringReduceOrder_covers _), vals4x6_sum_3211]
  · rw [hp.2.2 sentinelAddr sentinel_not_d4]; simp [cleanState4]

/-- 4. Multi-chunk non-interference for `geom4x6` Ring: perturbing chunk `1` (`vals4x6Alt`)
leaves every completed output cell of chunk `0` identical across all 4 ranks, 3 tokens, and 2 cols. -/
theorem d4_geom4x6_ring_chunk_noninterference (persist : Bool)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config (RingPC geom4x6)}
    (hrun₁ : Run (ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6)
      ((ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6).initial cleanState4) sched₁ f₁)
    (hcomp₁ : Complete f₁)
    (hrun₂ : Run (ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6Alt)
      ((ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6Alt).initial cleanState4) sched₂ f₂)
    (hcomp₂ : Complete f₂)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ∀ r t cl, f₁.mem.cell (geom4x6.outAddr r t ⟨0, by decide⟩ cl) =
              f₂.mem.cell (geom4x6.outAddr r t ⟨0, by decide⟩ cl) :=
  ringGeom_chunk_noninterference geom4x6 persist .ownRank putCellWrites vals4x6 vals4x6Alt
    ⟨0, by decide⟩ (fun _ _ _ _ _ => by simp [vals4x6Alt]) cleanState4_clearedRing
    hrun₁ hcomp₁ hrun₂ hcomp₂ fsrc wsrc

/-- 5. Concrete 4-rank software BF16 exactness at `(dst = 0, t = 0, ch = 0, cl = 0)` along the
exact 4-rank ring reduction order `[1, 2, 3, 0]`: subtotals `5, 7, 9, 3` and running BF16 prefix
sums `5, 12, 21, 24` are all exact BF16 words matching `f.mem.cell (outAddr 0 0 0 0) = 24`. -/
theorem d4_geom4x6_ring_bf16_exact (persist : Bool)
    {sched : Schedule} {f : Config (RingPC geom4x6)}
    (hrun : Run (ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6)
      ((ringLaunch geom4x6 persist .ownRank putCellWrites vals4x6).initial cleanState4) sched f)
    (hcomp : Complete f)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    let rankList : List (Fin geom4x6.numRanks) :=
      [⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨0, by decide⟩]
    let words : Fin geom4x6.numRanks → Fin 2 → T05.BF16.Word :=
      fun q j => FP.round .bf16 .ieeeValue
        (ratVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ j ⟨0, by decide⟩ ⟨0, by decide⟩) false
    let subtotalWord := fun q => FP.add .ieeeValue (words q 0) (words q 1)
    ∃ z : Rat,
      (T05.BF16.addWords (rankList.map subtotalWord)).toRat? = some z ∧
      f.mem.cell (geom4x6.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) =
        .of .fp16 (some (z : ℝ)) := by
  let rankList : List (Fin geom4x6.numRanks) :=
    [⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨0, by decide⟩]
  let words : Fin geom4x6.numRanks → Fin 2 → T05.BF16.Word :=
    fun q j => FP.round .bf16 .ieeeValue
      (ratVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ j ⟨0, by decide⟩ ⟨0, by decide⟩) false
  have hnd : rankList.Nodup := by decide
  have hfull : ∀ q : Fin geom4x6.numRanks, q ∈ rankList := by intro q; fin_cases q <;> decide
  have hfin : ∀ q j, (words q j).toRat? =
      some (ratVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ j ⟨0, by decide⟩ ⟨0, by decide⟩) := by
    intro q j; fin_cases q <;> fin_cases j <;> decide +kernel
  have hlocal : ∀ q : Fin geom4x6.numRanks,
      T05.BF16.Representable
        (ratVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ 0 ⟨0, by decide⟩ ⟨0, by decide⟩ +
         ratVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ 1 ⟨0, by decide⟩ ⟨0, by decide⟩) := by
    intro q; fin_cases q <;> intro neg <;> cases neg <;> decide +kernel
  have horder : T05.BF16.ExactOrder (rankList.map fun q =>
      ratVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ 0 ⟨0, by decide⟩ ⟨0, by decide⟩ +
      ratVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ 1 ⟨0, by decide⟩ ⟨0, by decide⟩) := by
    refine ⟨?_, ?_, ?_, trivial⟩
    · intro neg; cases neg <;> decide +kernel
    · intro neg; cases neg <;> decide +kernel
    · intro neg; cases neg <;> decide +kernel
  exact ringGeom_bf16_exact_coordinate geom4x6 persist .ownRank putCellWrites rfl
    ratVals4x6 vals4x6 (fun _ _ _ _ _ _ => rfl) cleanState4_clearedRing hrun hcomp
    ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    rankList hnd hfull words hfin hlocal horder fsrc wsrc

/-! ### 4-Rank × 16-CTA A2A Client Theorems (`reach := .ownRank`, ZERO A21/A22!) -/

/-- 6. Unconditional `SoundLaunch` for the 4-rank, 2-chunk, 16-CTA/rank A2A launch (`none`). -/
theorem d4_geom4x6_a2a_sound (persist : Bool) :
    SoundLaunch (a2aLaunch geom4x6 persist .ownRank putCellWrites vals4x6) :=
  a2aGeom_sound geom4x6 persist .ownRank putCellWrites vals4x6

/-- 7. `CanCompleteFromEveryPrefix` for the 4-rank, 2-chunk, 16-CTA/rank A2A launch (`none`). -/
theorem d4_geom4x6_a2a_can_complete (persist : Bool) :
    CanCompleteFromEveryPrefix (a2aLaunch geom4x6 persist .ownRank putCellWrites vals4x6) cleanState4 :=
  a2aGeom_can_complete geom4x6 persist .ownRank putCellWrites vals4x6 cleanState4 cleanState4_clearedA2A

/-- 8. Full `ImplementsAll` + `Completes` for the 4-rank, 2-chunk, 16-CTA/rank A2A launch
(`persist = false` and `true`, `reach = .ownRank`, **ZERO A21/A22**), reading back exact
nonzero outputs (`24` and `120`), producer counter reset, K11 barrier self-reset (`k11Addr = 0`),
and exterior sentinel preservation (`42`). -/
theorem d4_geom4x6_a2a_implements_all (persist : Bool) :
    ImplementsAll (a2aLaunch geom4x6 persist .ownRank putCellWrites vals4x6) cleanState4
      (fun f =>
        f.mem.cell (geom4x6.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .fp16 (some 24) ∧
        f.mem.cell (geom4x6.outAddr ⟨3, by decide⟩ ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩) = .of .fp16 (some 120) ∧
        f.mem.cell (geom4x6.cntAddr ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .nat 0 ∧
        f.mem.cell (geom4x6.k11Addr ⟨3, by decide⟩ ⟨0, by decide⟩) = .of .nat 0 ∧
        f.mem.cell sentinelAddr = .of .nat 42 ∧
        A2AGeomPost geom4x6 vals4x6 cleanState4 f) ∧
    Completes (a2aLaunch geom4x6 persist .ownRank putCellWrites vals4x6) cleanState4 := by
  obtain ⟨hsafe, hpost⟩ :=
    a2aGeom_implements_all geom4x6 persist .ownRank putCellWrites vals4x6 cleanState4 cleanState4_clearedA2A
  refine ⟨⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    a2aGeom_completes geom4x6 persist .ownRank putCellWrites vals4x6 cleanState4 cleanState4_clearedA2A⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨?_, ?_, hp.2.1 _ _, hp.2.2.1 _ _, ?_, hp⟩
  · rw [hp.1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩,
        geom4x6.refOutput_eq_sum _ _ _ _ _ _ geom4x6.a2aReduceOrder_covers, vals4x6_sum_0000]
  · rw [hp.1 ⟨3, by decide⟩ ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩,
        geom4x6.refOutput_eq_sum _ _ _ _ _ _ geom4x6.a2aReduceOrder_covers, vals4x6_sum_3211]
  · rw [hp.2.2.2 sentinelAddr sentinel_not_a2a]; simp [cleanState4]

/-- 9. Multi-chunk non-interference for `geom4x6` A2A (**zero** A21/A22). -/
theorem d4_geom4x6_a2a_chunk_noninterference (persist : Bool)
    {sched₁ sched₂ : Schedule} {f₁ f₂ : Config (A2APC geom4x6)}
    (hrun₁ : Run (a2aLaunch geom4x6 persist .ownRank putCellWrites vals4x6)
      ((a2aLaunch geom4x6 persist .ownRank putCellWrites vals4x6).initial cleanState4) sched₁ f₁)
    (hcomp₁ : Complete f₁)
    (hrun₂ : Run (a2aLaunch geom4x6 persist .ownRank putCellWrites vals4x6Alt)
      ((a2aLaunch geom4x6 persist .ownRank putCellWrites vals4x6Alt).initial cleanState4) sched₂ f₂)
    (hcomp₂ : Complete f₂) :
    ∀ r t cl, f₁.mem.cell (geom4x6.outAddr r t ⟨0, by decide⟩ cl) =
              f₂.mem.cell (geom4x6.outAddr r t ⟨0, by decide⟩ cl) :=
  a2aGeom_chunk_noninterference geom4x6 persist .ownRank putCellWrites vals4x6 vals4x6Alt
    ⟨0, by decide⟩ (fun _ _ _ _ _ => by simp [vals4x6Alt]) cleanState4_clearedA2A
    hrun₁ hcomp₁ hrun₂ hcomp₂

/-! ## Concrete Geometry 2: 8 Ranks (Full Intra-Node NVLink), 16 Tokens, 2 Chunks, N = 6, 6 Ring CTAs -/

/-- 8-rank, 2-token/rank (`ntokens = 16`), 2-chunk (`N_CHUNKS = 2`), `N = 6`,
6-ring-CTA/rank (`blocksPerChunkPerRank = 6`, all 6 CTAs active), 16-A2A-CTA/rank geometry. -/
def geom8x6 : D4Geom where
  numRanks := 8
  tokensPerRank := 2
  topk := 2
  nChunks := 2
  nPerChunk := 3
  blockM := 1
  blockN := 1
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

theorem geom8x6_cta_partition :
    geom8x6.blocksPerChunkPerRank = 6 ∧
    geom8x6.ringOwnerCta ⟨0, by decide⟩ ⟨0, by decide⟩ = ⟨0, by decide⟩ ∧
    geom8x6.ringOwnerCta ⟨1, by decide⟩ ⟨2, by decide⟩ = ⟨5, by decide⟩ := by
  decide

/-- Constant unit GEMM inputs (`1`, exact in FP16/BF16) on 8 ranks → every output is `8 * 2 = 16`. -/
def unitVals8x6 : Fin geom8x6.numRanks → Fin geom8x6.numRanks →
    Fin geom8x6.tokensPerRank → Fin geom8x6.topk →
    Fin geom8x6.nChunks → Fin geom8x6.nPerChunk → ℝ :=
  fun _ _ _ _ _ _ => 1

noncomputable def cleanState8 : DistState where
  numRanks := 8
  cell _ := .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

private theorem cleanState8_clearedRing : ClearedRingFlags geom8x6 cleanState8 where
  cntZero _ _ := rfl
  flagZero _ _ := rfl
  rsCntZero _ _ _ := rfl
  symmSigZero _ _ _ := rfl

private theorem cleanState8_clearedA2A : ClearedA2AFlags geom8x6 cleanState8 :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ => rfl, fun _ => rfl, fun _ _ => rfl⟩

private theorem unitVals8x6_sum (dst : Fin geom8x6.numRanks) (t : Fin geom8x6.tokensPerRank)
    (ch : Fin geom8x6.nChunks) (cl : Fin geom8x6.nPerChunk) :
    (∑ q : Fin geom8x6.numRanks, ∑ k : Fin geom8x6.topk, unitVals8x6 q dst t k ch cl) = (16 : ℝ) := by
  change (∑ _ : Fin 8, ∑ _ : Fin 2, (1 : ℝ)) = 16
  norm_num

/-- 10. 8-rank × 6-ring-CTA/rank Ring witness (`SoundLaunch`, `ImplementsAll`, `Completes`),
verifying exact output `16` on rank `0` (chunk `0`, CTA `0`) and rank `7` (chunk `1`, CTA `5`). -/
theorem d4_geom8x6_ring_implements_all (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    SoundLaunch (ringLaunch geom8x6 persist .ownRank putCellWrites unitVals8x6) ∧
    ImplementsAll (ringLaunch geom8x6 persist .ownRank putCellWrites unitVals8x6) cleanState8
      (fun f =>
        f.mem.cell (geom8x6.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .fp16 (some 16) ∧
        f.mem.cell (geom8x6.outAddr ⟨7, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨2, by decide⟩) = .of .fp16 (some 16) ∧
        RingGeomPost geom8x6 unitVals8x6 cleanState8 f) ∧
    Completes (ringLaunch geom8x6 persist .ownRank putCellWrites unitVals8x6) cleanState8 := by
  obtain ⟨hsafe, hpost⟩ :=
    ringGeom_implements_all geom8x6 persist .ownRank putCellWrites unitVals8x6 cleanState8 cleanState8_clearedRing fsrc wsrc
  refine ⟨ringGeom_sound geom8x6 persist .ownRank putCellWrites unitVals8x6,
    ⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    ringGeom_completes geom8x6 persist .ownRank putCellWrites unitVals8x6 cleanState8 cleanState8_clearedRing fsrc wsrc⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨?_, ?_, hp⟩
  · rw [hp.1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩,
        geom8x6.refOutput_eq_sum _ _ _ _ _ _ (geom8x6.ringReduceOrder_covers _), unitVals8x6_sum]
  · rw [hp.1 ⟨7, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨2, by decide⟩,
        geom8x6.refOutput_eq_sum _ _ _ _ _ _ (geom8x6.ringReduceOrder_covers _), unitVals8x6_sum]

/-- 11. 8-rank × 16-A2A-CTA/rank A2A witness (`SoundLaunch`, `ImplementsAll`, `Completes`,
**zero** A21/A22), verifying exact output `16` on rank `0` and rank `7` plus `k11Addr 7 0 = 0`. -/
theorem d4_geom8x6_a2a_implements_all (persist : Bool) :
    SoundLaunch (a2aLaunch geom8x6 persist .ownRank putCellWrites unitVals8x6) ∧
    ImplementsAll (a2aLaunch geom8x6 persist .ownRank putCellWrites unitVals8x6) cleanState8
      (fun f =>
        f.mem.cell (geom8x6.outAddr ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩) = .of .fp16 (some 16) ∧
        f.mem.cell (geom8x6.outAddr ⟨7, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨2, by decide⟩) = .of .fp16 (some 16) ∧
        f.mem.cell (geom8x6.k11Addr ⟨7, by decide⟩ ⟨0, by decide⟩) = .of .nat 0 ∧
        A2AGeomPost geom8x6 unitVals8x6 cleanState8 f) ∧
    Completes (a2aLaunch geom8x6 persist .ownRank putCellWrites unitVals8x6) cleanState8 := by
  obtain ⟨hsafe, hpost⟩ :=
    a2aGeom_implements_all geom8x6 persist .ownRank putCellWrites unitVals8x6 cleanState8 cleanState8_clearedA2A
  refine ⟨a2aGeom_sound geom8x6 persist .ownRank putCellWrites unitVals8x6,
    ⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    a2aGeom_completes geom8x6 persist .ownRank putCellWrites unitVals8x6 cleanState8 cleanState8_clearedA2A⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨?_, ?_, hp.2.2.1 _ _, hp⟩
  · rw [hp.1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩,
        geom8x6.refOutput_eq_sum _ _ _ _ _ _ geom8x6.a2aReduceOrder_covers, unitVals8x6_sum]
  · rw [hp.1 ⟨7, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨2, by decide⟩,
        geom8x6.refOutput_eq_sum _ _ _ _ _ _ geom8x6.a2aReduceOrder_covers, unitVals8x6_sum]

/-! ## Five Load-Bearing Negative Controls (`reach := .ownRank`, ZERO A21/A22) -/

/-- 12. Negative 1: overlapping 6-CTA ring write breaks `DRF`. -/
theorem d4_other_neg_overlapping_ring_cta :
    SoundLaunch (negOverlapLaunch .ownRank putCellWrites) ∧
    ¬ DRF (negOverlapLaunch .ownRank putCellWrites) cleanState4 :=
  ⟨negOverlapLaunch_sound .ownRank putCellWrites,
   overlapping_ring_cta_not_drf .ownRank putCellWrites cleanState4⟩

/-- 13. Negative 2: missing 6th ring CTA (`pid = 5`) breaks `ImplementsAll`. -/
theorem d4_other_neg_missing_ring_cta :
    SoundLaunch (negMissingCtaLaunch .ownRank putCellWrites) ∧
    ¬ ImplementsAll (negMissingCtaLaunch .ownRank putCellWrites) negZeroState
        (RingGeomPost negGeom4x6 unitVals4x6 negZeroState) :=
  ⟨negMissingCtaLaunch_sound .ownRank putCellWrites,
   missing_ring_cta_breaks_post .ownRank putCellWrites⟩

/-- 14. Negative 3: aliased `N_CHUNKS = 2` ready flag breaks `DRF`. -/
theorem d4_other_neg_aliased_chunk_signal :
    SoundLaunch (negAliasedChunkLaunch .ownRank putCellWrites) ∧
    ¬ DRF (negAliasedChunkLaunch .ownRank putCellWrites) cleanState4 :=
  ⟨negAliasedChunkLaunch_sound .ownRank putCellWrites,
   aliased_chunk_signal_not_drf .ownRank putCellWrites cleanState4⟩

/-- 15. Negative 4: hardcoded 2-rank ring wrap breaks `ReduceOrder.Covers` and mismatches
`Reference.output` (`4 ≠ 8`) on `num_ranks = 4`. -/
theorem d4_other_neg_wrong_ring_wrap :
    (∀ seg : Fin negGeom4x6.numRanks, ¬ (broken2RankOrder4 seg).Covers) ∧
    (broken2RankOrder4 ⟨0, by decide⟩).eval
      (fun q => ∑ k : Fin negGeom4x6.topk, unitVals4x6 q ⟨0, by decide⟩ ⟨0, by decide⟩ k ⟨0, by decide⟩ ⟨0, by decide⟩) ≠
    Reference.output (fun r _ => negGeom4x6.ringReduceOrder r) (negGeom4x6.toRefRows unitVals4x6)
      ⟨0, by decide⟩ (⟨0, by decide⟩, negGeom4x6.flatCol ⟨0, by decide⟩ ⟨0, by decide⟩) :=
  wrong_ring_wrap_breaks_covers

/-- 16. Negative 5: unrepaired `.atomic .sys .release` `rs_counter` RMW at 4 ranks × 2 chunks
× 6 CTAs/rank breaks `DRF`. -/
theorem d4_other_neg_unrepaired_6cta_counter :
    SoundLaunch (negWeakCounterLaunch .ownRank putCellWrites) ∧
    ¬ DRF (negWeakCounterLaunch .ownRank putCellWrites) negZeroState :=
  ⟨negWeakCounterLaunch_sound .ownRank putCellWrites,
   unrepaired_6cta_ring_counter_not_drf .ownRank putCellWrites⟩

/-! ## Axiom Audits (`#axiomsClean`) -/

#axiomsClean geom4x6_cta_partition
#axiomsClean geom8x6_cta_partition
#axiomsClean d4_geom4x6_ring_sound
#axiomsClean d4_geom4x6_ring_can_complete
#axiomsClean d4_geom4x6_ring_implements_all
#axiomsClean d4_geom4x6_ring_chunk_noninterference
#axiomsClean d4_geom4x6_ring_bf16_exact
#axiomsClean d4_geom4x6_a2a_sound
#axiomsClean d4_geom4x6_a2a_can_complete
#axiomsClean d4_geom4x6_a2a_implements_all
#axiomsClean d4_geom4x6_a2a_chunk_noninterference
#axiomsClean d4_geom8x6_ring_implements_all
#axiomsClean d4_geom8x6_a2a_implements_all
#axiomsClean d4_other_neg_overlapping_ring_cta
#axiomsClean d4_other_neg_missing_ring_cta
#axiomsClean d4_other_neg_aliased_chunk_signal
#axiomsClean d4_other_neg_wrong_ring_wrap
#axiomsClean d4_other_neg_unrepaired_6cta_counter

end

/-! ## Pinned `#print_trust_assumptions` Audits (`#guard_msgs`) -/

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_completes:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_can_complete

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_sound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_sound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_completes

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_can_complete

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_chunk_noninterference:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_chunk_noninterference

/--
info: Trust assumptions used by d4_geom4x6_ring_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions d4_geom4x6_ring_implements_all

/--
info: Trust assumptions used by d4_geom4x6_a2a_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_geom4x6_a2a_implements_all

/--
info: Trust assumptions used by d4_geom8x6_ring_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions d4_geom8x6_ring_implements_all

/--
info: Trust assumptions used by d4_geom8x6_a2a_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_geom8x6_a2a_implements_all

/--
info: Trust assumptions used by d4_other_neg_overlapping_ring_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_other_neg_overlapping_ring_cta

/--
info: Trust assumptions used by d4_other_neg_missing_ring_cta:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_other_neg_missing_ring_cta

/--
info: Trust assumptions used by d4_other_neg_aliased_chunk_signal:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_other_neg_aliased_chunk_signal

/--
info: Trust assumptions used by d4_other_neg_wrong_ring_wrap:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_other_neg_wrong_ring_wrap

/--
info: Trust assumptions used by d4_other_neg_unrepaired_6cta_counter:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_other_neg_unrepaired_6cta_counter
