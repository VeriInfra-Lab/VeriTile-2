import bench.dist.moe.moe_reduce_ar.Proofs.ReuseReduceSegment
import bench.dist.moe.moe_reduce_ar.Proofs.ReuseReduceSegmentLaunch
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 Reuse of K-M.8 / D4 `#187` Reduce Segment (`#1517`, Part 5)

Zero `open private`. Exercises only public exports of `ReuseReduceSegment.lean` and
`ReuseReduceSegmentLaunch.lean` on nonzero concrete fixtures:

1. S7 mathematical reference reuse tying D4's `MoeReduceRS.Reference.output` shards to D5's
   `MoeReduceAR.Reference.output` (`d4_d5_reference_reuse_concrete`).
2. Direct behavioral equivalence of D4's compiled `VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody`
   (`moe_utils.py:396-435`) against D5's `ScaledConsumer` local top-k reduction segment at both
   chunk 0 (unmodified `d4ReduceBody`) and chunk 1 (`chunkBase = 2`), plus multi-token (`M = 2`)
   direct execution (`d4_d5_segment_equiv_ch0_concrete`, `d4_d5_segment_equiv_ch1_concrete`,
   `d4_multitoken_segment_concrete`).
3. Composed `d5SharedReduceLaunch` (literally executing `reduceTopkNoBiasBody` inside D5's
   repaired consumer launch) on two nonzero concrete geometries:
   - `P = 2, twoChunks = false` (`N = 2`) with concrete readback of all `symm_reduce_buffer` and
     `symm_output_buffer` cells plus untouched exterior sentinel preservation;
   - `P = 32, twoChunks = true` (`NUM_COMM_SM = 32, N_CHUNKS = 2, N = 64`, 4 cooperative barrier
     phases `32, 64, 96, 128`) with concrete chunk-0 and chunk-1 readback plus untouched exterior
     sentinel preservation.
4. Load-bearing must-fail negative controls on the exact same segment/launch:
   - Segment-level stride mismatch (`neg_segment_stride_mismatch_concrete`);
   - Launch-level omitted pre-publish grid barrier (`neg_launch_no_preBarrier_P2`,
     `neg_launch_no_preBarrier_P32_2chunk`);
   - Launch-level stride mismatch `stride_m = N_per_chunk ≠ N_total`
     (`neg_launch_stride_mismatch_P2`, `neg_launch_stride_mismatch_P32_2chunk`).

All client theorems are `#axiomsClean` and `#guard_msgs`-pinned to `#print_trust_assumptions: none`. -/

namespace VeriTile.Tests.D5ReuseReduceSegment

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.ScaledConsumer
open VeriTile.Bench.MoeReduceAR.ReuseReduceSegment
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ### 1. S7 mathematical reference reuse -/

def refFixture : Fin 2 → Fin (2 * 2) → Fin 2 → Fin 2 → ℝ
  | ⟨0, _⟩, ⟨t, _⟩, ⟨k, _⟩, ⟨c, _⟩ => ((t + 1) * 10 + (k + 1) * 2 + c : ℝ)
  | ⟨1, _⟩, ⟨t, _⟩, ⟨k, _⟩, ⟨c, _⟩ => ((t + 1) * 10 + (k + 1) * 2 + c + 1 : ℝ)

def refArOrder : Fin 2 → Fin (2 * 2) × Fin 2 → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

def refRsOrder : Fin 2 → Fin 2 × Fin 2 → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

private theorem order_covers_two : (ReduceOrder.add (.input (0 : Fin 2)) (.input 1)).Covers :=
  canonOrder_covers 2 Bool.false 0 (0, ⟨0, by decide⟩)

theorem d4_d5_reference_reuse_concrete :
    Reference.output refArOrder refFixture 0 (finProdFinEquiv ((0 : Fin 2), (0 : Fin 2)), (0 : Fin 2)) =
      VeriTile.Bench.MoeReduceRS.Reference.output refRsOrder refFixture 0 ((0 : Fin 2), (0 : Fin 2)) ∧
    Reference.output refArOrder refFixture 1 (finProdFinEquiv ((1 : Fin 2), (0 : Fin 2)), (1 : Fin 2)) =
      VeriTile.Bench.MoeReduceRS.Reference.output refRsOrder refFixture 1 ((0 : Fin 2), (1 : Fin 2)) ∧
    Reference.output refArOrder refFixture 0 (finProdFinEquiv ((0 : Fin 2), (0 : Fin 2)), (0 : Fin 2)) = 54 ∧
    Reference.output refArOrder refFixture 1 (finProdFinEquiv ((1 : Fin 2), (0 : Fin 2)), (1 : Fin 2)) = 138 := by
  have h0 := d5_reference_matches_d4_shard refArOrder refRsOrder refFixture 0 0 0 order_covers_two order_covers_two
  have h1 := d5_reference_matches_d4_shard refArOrder refRsOrder refFixture 1 0 1 order_covers_two order_covers_two
  have hval0 : Reference.output refArOrder refFixture 0 (finProdFinEquiv ((0 : Fin 2), (0 : Fin 2)), (0 : Fin 2)) = 54 := by
    rw [Reference.output_of_covers _ _ _ _ _ order_covers_two]
    simp [Fin.sum_univ_two, finProdFinEquiv, refFixture]
    norm_num
  have hval2 : Reference.output refArOrder refFixture 1 (finProdFinEquiv ((1 : Fin 2), (0 : Fin 2)), (1 : Fin 2)) = 138 := by
    rw [Reference.output_of_covers _ _ _ _ _ order_covers_two]
    simp [Fin.sum_univ_two, finProdFinEquiv, refFixture]
    norm_num
  exact ⟨h0, h1, hval0, hval2⟩

/-! ### 2. Concrete initial-state constructors & sentinel -/

def sentinelAddr : Addr := ⟨.global 0, "exterior_sentinel", 99⟩

theorem sentinelAddr_not_written (P : Nat) (twoChunks : Bool) :
    ¬ ScaledWritten P twoChunks sentinelAddr := by
  rintro (⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩)
  · have := congrArg Addr.region h; simp [sentinelAddr, reduceCell] at this
  · have := congrArg Addr.region h; simp [sentinelAddr, topkDoneCell] at this
  · have := congrArg Addr.region h; simp [sentinelAddr, outCell] at this

noncomputable def mkSharedInit (P : Nat) (twoChunks : Bool) (stride_m : Nat)
    (inp : Inputs P twoChunks) (sentinel : Nat) : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, [p]⟩ =>
        if r < 2 ∧ p < P then
          ⟨d4InitRegs 1 P stride_m, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩
        else ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      if q = sentinelAddr then .of .nat sentinel
      else match q with
      | ⟨.global _, ⟨"gemm_done_flag_ptr"⟩, _⟩ => .of .nat 1
      | ⟨.global _, ⟨"topk_done_ptr"⟩, _⟩ => .of .nat 0
      | ⟨.global r, ⟨"grouped_gemm_out_ptr"⟩, off⟩ =>
        if hr : r < 2 then
          if h0 : off < totalCols P twoChunks then
            .of .fp16 (some (inp ⟨r, hr⟩ 0 ⟨off, h0⟩))
          else if h1 : off < 2 * totalCols P twoChunks then
            .of .fp16 (some (inp ⟨r, hr⟩ 1 ⟨off - totalCols P twoChunks, by omega⟩))
          else .of .fp16 (some 0)
        else .of .nat 0
      | _ => .of .nat 0 }

theorem mkSharedInit_valid (P : Nat) (twoChunks : Bool) (stride_m : Nat)
    (inp : Inputs P twoChunks) (sentinel : Nat) :
    SharedValidInitWithStride P twoChunks stride_m inp (mkSharedInit P twoChunks stride_m inp sentinel) := by
  refine ⟨rfl, fun r p => ?_, fun r ch => ?_, fun r ch => ?_, fun r k c => ?_⟩
  · simp only [mkSharedInit, cta, r.isLt, p.isLt, and_self, ↓reduceIte]
  · have hne : gemmDoneCell r.val ch.val ≠ sentinelAddr := by
      intro h; have := congrArg Addr.region h; simp [gemmDoneCell, sentinelAddr] at this
    dsimp only [mkSharedInit]; rw [if_neg hne]; rfl
  · have hne : topkDoneCell r.val ch.val ≠ sentinelAddr := by
      intro h; have := congrArg Addr.region h; simp [topkDoneCell, sentinelAddr] at this
    dsimp only [mkSharedInit]; rw [if_neg hne]; rfl
  · have hne : gemmCell P twoChunks r.val k.val c.val ≠ sentinelAddr := by
      intro h; have := congrArg Addr.region h; simp [gemmCell, sentinelAddr] at this
    dsimp only [mkSharedInit]; rw [if_neg hne]
    fin_cases k
    · simp only [gemmCell, Nat.zero_mul, Nat.zero_add, r.isLt, c.isLt, ↓reduceDIte]
      rfl
    · have hnot0 : ¬ (1 * totalCols P twoChunks + c.val < totalCols P twoChunks) := by omega
      have h1 : 1 * totalCols P twoChunks + c.val < 2 * totalCols P twoChunks := by
        have := c.isLt; omega
      simp only [gemmCell, r.isLt, hnot0, h1, ↓reduceDIte]
      have hsub : (⟨1 * totalCols P twoChunks + c.val - totalCols P twoChunks, by omega⟩ : Fin (totalCols P twoChunks)) = c := by
        apply Fin.ext; dsimp only; omega
      rw [hsub]
      rfl

/-- Register map satisfying `CoreView P twoChunks r p ch` directly for segment-level equivalence tests. -/
def scaledCoreRegs (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat) : RegFile :=
  fun dt sh nm =>
    if nm = "pid" then
      if h : dt = .nat ∧ sh = [] then some (h.1 ▸ h.2 ▸ Tile.scalar p.val) else none
    else if nm = "npid" then
      if h : dt = .nat ∧ sh = [] then some (h.1 ▸ h.2 ▸ Tile.scalar P) else none
    else if nm = "N_per_chunk" then
      if h : dt = .int ∧ sh = [] then some (h.1 ▸ h.2 ▸ Tile.scalar (P : Int)) else none
    else if nm = "blocks_n_per_chunk" then
      if h : dt = .int ∧ sh = [] then some (h.1 ▸ h.2 ▸ Tile.scalar (P : Int)) else none
    else if nm = "blocks_m" then
      if h : dt = .int ∧ sh = [] then some (h.1 ▸ h.2 ▸ Tile.scalar (1 : Int)) else none
    else if nm = "n_chunk" then
      if h : dt = .int ∧ sh = [] then some (h.1 ▸ h.2 ▸ Tile.scalar (ch : Int)) else none
    else scaledInitRegs P twoChunks r dt sh nm

noncomputable def mkScaledCoreState (P : Nat) (twoChunks : Bool) (ch : Nat) (inp : Inputs P twoChunks) : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, [p]⟩ =>
        if hr : r < 2 then
          if hp : p < P then
            ⟨scaledCoreRegs P twoChunks ⟨r, hr⟩ ⟨p, hp⟩ ch, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩
          else ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
        else ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      match q with
      | ⟨.global _, ⟨"gemm_done_flag_ptr"⟩, _⟩ => .of .nat 1
      | ⟨.global _, ⟨"topk_done_ptr"⟩, _⟩ => .of .nat 0
      | ⟨.global r, ⟨"grouped_gemm_out_ptr"⟩, off⟩ =>
        if hr : r < 2 then
          if h0 : off < totalCols P twoChunks then
            .of .bf16 (some (inp ⟨r, hr⟩ 0 ⟨off, h0⟩))
          else if h1 : off < 2 * totalCols P twoChunks then
            .of .bf16 (some (inp ⟨r, hr⟩ 1 ⟨off - totalCols P twoChunks, by omega⟩))
          else .of .nat 0
        else .of .nat 0
      | _ => .of .nat 0 }

private theorem coreView_mkScaledCoreState (P : Nat) (twoChunks : Bool) (r : Fin 2) (p : Fin P) (ch : Nat)
    (inp : Inputs P twoChunks) :
    CoreView P twoChunks r p ch ((mkScaledCoreState P twoChunks ch inp).view (cta r p)) := by
  have hctx : (mkScaledCoreState P twoChunks ch inp).context (cta r p) =
      ⟨scaledCoreRegs P twoChunks r p ch, fun _ _ => 0, fun ax => if ax = 0 then P else 1⟩ := by
    simp only [mkScaledCoreState, cta, r.isLt, p.isLt, ↓reduceDIte]
  have hvEq : (mkScaledCoreState P twoChunks ch inp).view (cta r p) =
      { mem := ((mkScaledCoreState P twoChunks ch inp).view (cta r p)).mem
        regs := scaledCoreRegs P twoChunks r p ch
        pids := DistState.programIds [p.val]
        undef := fun _ _ => 0
        numPids := fun ax => if ax = 0 then P else 1 } := by
    apply BlockState.ext
    · intros; rfl
    · intro dt sh nm; exact congrArg (fun c => c.regs dt sh nm) hctx
    · intros; rfl
    · intro reg off; exact congrArg (fun c => c.undef reg off) hctx
    · intro ax; exact congrArg (fun c => c.numPids ax) hctx
  rw [hvEq]
  have hCore : ∀ (nm : RegName) (dt : TileDType) (v : Tile dt []),
      (∀ dt' sh', scaledCoreRegs P twoChunks r p ch dt' sh' nm =
        if h : dt' = dt ∧ sh' = [] then some (h.1 ▸ h.2 ▸ v) else none) →
      HasReg { mem := ((mkScaledCoreState P twoChunks ch inp).view (cta r p)).mem,
               regs := scaledCoreRegs P twoChunks r p ch,
               pids := DistState.programIds [p.val],
               undef := fun _ _ => 0,
               numPids := fun ax => if ax = 0 then P else 1 } nm dt [] v := by
    intro nm dt v hspec
    refine ⟨by change scaledCoreRegs P twoChunks r p ch dt [] nm = some v; rw [hspec]; simp,
            fun dt' sh' hne => by
              change scaledCoreRegs P twoChunks r p ch dt' sh' nm = none
              rw [hspec]
              have hnot : ¬ (dt' = dt ∧ sh' = []) := fun h => hne ⟨h.1, h.2⟩
              simp [hnot]⟩
  have hInitReg : ∀ (nm : RegName) (dt : TileDType) (v : Tile dt []),
      nm ≠ "pid" → nm ≠ "npid" → nm ≠ "N_per_chunk" →
      nm ≠ "blocks_n_per_chunk" → nm ≠ "blocks_m" → nm ≠ "n_chunk" →
      HasReg { (default : BlockState) with regs := scaledInitRegs P twoChunks r.val } nm dt [] v →
      HasReg { mem := ((mkScaledCoreState P twoChunks ch inp).view (cta r p)).mem,
               regs := scaledCoreRegs P twoChunks r p ch,
               pids := DistState.programIds [p.val],
               undef := fun _ _ => 0,
               numPids := fun ax => if ax = 0 then P else 1 } nm dt [] v := by
    intro nm dt v h1 h2 h3 h4 h5 h6 hr
    refine ⟨?_, ?_⟩
    · change scaledCoreRegs P twoChunks r p ch dt [] nm = some v
      simp only [scaledCoreRegs, h1, h2, h3, h4, h5, h6, ↓reduceIte]
      exact hr.1
    · intro dt' sh' hne
      change scaledCoreRegs P twoChunks r p ch dt' sh' nm = none
      simp only [scaledCoreRegs, h1, h2, h3, h4, h5, h6, ↓reduceIte]
      exact hr.2 dt' sh' hne
  have hInitHas : ∀ (nm : RegName) (dt : TileDType) (v : Tile dt []),
      HasReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg (BlockState.setReg default "ntokens" .int [] (Tile.scalar (1 : Int))) "N" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))) "stride_m" .int [] (Tile.scalar ((totalCols P twoChunks : Nat) : Int))) "stride_n" .int [] (Tile.scalar (1 : Int))) "rank" .int [] (Tile.scalar (r.val : Int))) "num_ranks" .int [] (Tile.scalar (2 : Int))) "N_CHUNKS" .int [] (Tile.scalar ((chunkCount twoChunks : Nat) : Int))) nm dt [] v →
      HasReg { (default : BlockState) with regs := scaledInitRegs P twoChunks r.val } nm dt [] v :=
    fun _ _ _ h => h
  have hSetSame : ∀ (b : BlockState) (nm : RegName) (dt : TileDType) (v : Tile dt []),
      HasReg (b.setReg nm dt [] v) nm dt [] v := by
    intro b nm dt v
    refine ⟨by simp [BlockState.setReg], fun dt' sh' hne => ?_⟩
    unfold BlockState.setReg
    dsimp only
    by_cases hd : dt' = dt
    · subst hd
      have hsh : sh' ≠ [] := fun hs => hne ⟨rfl, hs⟩
      rw [dif_pos rfl, dif_pos rfl, dif_neg hsh]
    · rw [dif_pos rfl, dif_neg hd]
  have hSetNe : ∀ (b : BlockState) (nm nm' : RegName) (dt dt' : TileDType) (v : Tile dt []) (v' : Tile dt' []),
      nm ≠ nm' → HasReg b nm dt [] v → HasReg (b.setReg nm' dt' [] v') nm dt [] v := by
    intro b nm nm' dt dt' v v' hne h
    refine ⟨by simp [BlockState.setReg, hne, h.1], fun dt2 sh2 hne2 => by simp [BlockState.setReg, hne, h.2 dt2 sh2 hne2]⟩
  refine ⟨⟨rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact hInitReg "ntokens" .int _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (hInitHas _ _ _ (by repeat (first | exact hSetSame .. | apply hSetNe _ _ _ _ _ _ _ (by decide))))
  · exact hInitReg "N" .int _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (hInitHas _ _ _ (by repeat (first | exact hSetSame .. | apply hSetNe _ _ _ _ _ _ _ (by decide))))
  · exact hInitReg "stride_m" .int _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (hInitHas _ _ _ (by repeat (first | exact hSetSame .. | apply hSetNe _ _ _ _ _ _ _ (by decide))))
  · exact hInitReg "stride_n" .int _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (hInitHas _ _ _ (by repeat (first | exact hSetSame .. | apply hSetNe _ _ _ _ _ _ _ (by decide))))
  · exact hInitReg "rank" .int _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (hInitHas _ _ _ (by repeat (first | exact hSetSame .. | apply hSetNe _ _ _ _ _ _ _ (by decide))))
  · exact hInitReg "num_ranks" .int _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (hInitHas _ _ _ (by repeat (first | exact hSetSame .. | apply hSetNe _ _ _ _ _ _ _ (by decide))))
  · exact hInitReg "N_CHUNKS" .int _ (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (hInitHas _ _ _ (hSetSame ..))
  · exact hCore "pid" .nat (Tile.scalar p.val) (fun _ _ => by simp [scaledCoreRegs])
  · exact hCore "npid" .nat (Tile.scalar P) (fun _ _ => by simp [scaledCoreRegs])
  · exact hCore "N_per_chunk" .int (Tile.scalar (P : Int)) (fun _ _ => by simp [scaledCoreRegs])
  · exact hCore "blocks_n_per_chunk" .int (Tile.scalar (P : Int)) (fun _ _ => by simp [scaledCoreRegs])
  · exact hCore "blocks_m" .int (Tile.scalar (1 : Int)) (fun _ _ => by simp [scaledCoreRegs])
  · exact hCore "n_chunk" .int (Tile.scalar (ch : Int)) (fun _ _ => by simp [scaledCoreRegs])

private theorem d4View_mkSharedInit (P : Nat) (twoChunks : Bool) (stride_m : Nat)
    (inp : Inputs P twoChunks) (sentinel : Nat) (r : Fin 2) (p : Fin P) :
    D4ReduceView 1 P stride_m p.val P ((mkSharedInit P twoChunks stride_m inp sentinel).view (cta r p)) :=
  d4ReduceView_of_context ((mkSharedInit_valid P twoChunks stride_m inp sentinel).2.1 r p)

private theorem expectedOutput_eq {P : Nat} {twoChunks : Bool} (inp : Inputs P twoChunks)
    (dst : Fin 2) (c : Fin (totalCols P twoChunks)) :
    expectedOutput inp dst c = (inp 0 0 c + inp 0 1 c) + (inp 1 0 c + inp 1 1 c) := by
  unfold expectedOutput
  rw [Reference.output_of_covers _ _ _ _ _ (canonOrder_covers P twoChunks dst (0, c))]
  simp [Fin.sum_univ_two]

/-! ### 3. Direct D4 `reduceTopkNoBiasBody` ↔ D5 segment equivalence & multi-token execution -/

def inpSeg2x2 : Inputs 2 Bool.true
  | ⟨0, _⟩, ⟨0, _⟩, ⟨0, _⟩ => 5
  | ⟨0, _⟩, ⟨1, _⟩, ⟨0, _⟩ => 7
  | ⟨0, _⟩, ⟨0, _⟩, ⟨2, _⟩ => 11
  | ⟨0, _⟩, ⟨1, _⟩, ⟨2, _⟩ => 13
  | _, _, _ => 2

/-- Direct segment equivalence at chunk 0: executes unmodified `d4ReduceBody`
(`VeriTile.Bench.MoeReduceRS.reduceTopkNoBiasBody`) against D5's compiled `.localReduce`
cut on concrete inputs `(5, 7)`, proving identical footprints, exact erased S3 sum `12`,
and untouched exterior sentinel `4242`. -/
theorem d4_d5_segment_equiv_ch0_concrete :
    let σ4 := mkSharedInit 2 Bool.true 4 inpSeg2x2 4242
    let σ5 := mkScaledCoreState 2 Bool.true 0 inpSeg2x2
    let ch0 : Fin (chunkCount Bool.true) := ⟨0, by decide⟩
    let p0 : Fin 2 := ⟨0, by decide⟩
    let d4Seg := (agentProgram (d4ReduceArgs 0 0)).segment d4ReduceBody.start
    let d5Seg := (agentProgram (scaledArgs 2 0 p0)).segment (cursorOf 2 Bool.true 0 (.inChunk ch0 .localReduce))
    d4Seg.reads σ4 = d5Seg.reads σ5 ∧
    d4Seg.writes σ4 = d5Seg.writes σ5 ∧
    ∃ σ4' σ5',
      d4Seg.run σ4 = some σ4' ∧
      d5Seg.run σ5 = some σ5' ∧
      σ4'.cell (reduceCell 0 0) = .of .fp16 (some 12) ∧
      σ5'.cell (reduceCell 0 0) = .of .bf16 (some 12) ∧
      MemCell.eraseDType (σ4'.cell (reduceCell 0 0)) = MemCell.eraseDType (σ5'.cell (reduceCell 0 0)) ∧
      σ4'.cell sentinelAddr = .of .nat 4242 := by
  intro σ4 σ5 ch0 p0 d4Seg d5Seg
  have hv4 := mkSharedInit_valid 2 Bool.true 4 inpSeg2x2 4242
  have hD4 := d4View_mkSharedInit 2 Bool.true 4 inpSeg2x2 4242 0 p0
  have hD5 := coreView_mkScaledCoreState 2 Bool.true 0 p0 0 inpSeg2x2
  have hσ0 : σ4.cell (gemmCell 2 Bool.true 0 0 0) = .of .fp16 (some 5) := hv4.2.2.2.2 0 0 ⟨0, by decide⟩
  have hσ1 : σ4.cell (gemmCell 2 Bool.true 0 1 0) = .of .fp16 (some 7) := hv4.2.2.2.2 0 1 ⟨0, by decide⟩
  have hτ0 : σ5.cell (gemmCell 2 Bool.true 0 0 0) = .of .bf16 (some 5) := by
    simp [σ5, mkScaledCoreState, gemmCell, totalCols, chunkCount, inpSeg2x2]
  have hτ1 : σ5.cell (gemmCell 2 Bool.true 0 1 0) = .of .bf16 (some 7) := by
    simp [σ5, mkScaledCoreState, gemmCell, totalCols, chunkCount, inpSeg2x2]
  have heq := d4_eq_d5_localReduce_segment 2 (by decide) Bool.true putCellWrites 0 p0 ch0 σ4 σ5 5 7
    hD4 hD5 hσ0 hσ1 hτ0 hτ1
  have h4 := d4Reduce_agentProgram_eq_local 0 0 0 (σ := σ4) rfl
  have h5 := scaled_program_eq_agentProgram_of_guard (P := 2) (hP := by decide) (twoChunks := Bool.true)
    (w := putCellWrites) (r := 0) (p := p0) (pc := .inChunk ch0 .localReduce) (σ := σ5) rfl rfl hD5
  rcases heq with ⟨hrEq, _, hwEq, _, σ4', σ5', hrun4, hrun5, hval4, hval5, hErEq, _, _, hframe⟩
  have hne : sentinelAddr ≠ reduceCell 0 0 := by
    intro h; have := congrArg Addr.region h; simp [sentinelAddr, reduceCell] at this
  have hsent : σ4'.cell sentinelAddr = .of .nat 4242 := by
    rw [(hframe sentinelAddr hne).1]; simp [σ4, mkSharedInit]
  refine ⟨?_, ?_, σ4', σ5', ?_, ?_, ?_, ?_, ?_, hsent⟩
  · simpa [d4Seg, d5Seg, d4ChunkBody_zero, h4.2.1, h5.2.1] using hrEq
  · simpa [d4Seg, d5Seg, d4ChunkBody_zero, h4.2.2.1, h5.2.2.1] using hwEq
  · simpa [d4Seg, d4ChunkBody_zero, h4.1] using hrun4
  · simpa [d5Seg, h5.1] using hrun5
  · simpa [show (5 : ℝ) + 7 = 12 by norm_num] using hval4
  · simpa [show (5 : ℝ) + 7 = 12 by norm_num] using hval5
  · exact hErEq

/-- Direct segment equivalence at chunk 1 (`chunkBase = 2`): executes `d4ChunkBody 2`
against D5's compiled `.localReduce` cut on concrete inputs `(11, 13)`, proving identical
footprints and exact erased S3 sum `24`. -/
theorem d4_d5_segment_equiv_ch1_concrete :
    let σ4 := mkSharedInit 2 Bool.true 4 inpSeg2x2 4242
    let σ5 := mkScaledCoreState 2 Bool.true 1 inpSeg2x2
    let ch1 : Fin (chunkCount Bool.true) := ⟨1, by decide⟩
    let p0 : Fin 2 := ⟨0, by decide⟩
    let d4Seg := (agentProgram (d4ReduceArgs 0 0)).segment (d4ChunkBody 2).start
    let d5Seg := (agentProgram (scaledArgs 2 0 p0)).segment (cursorOf 2 Bool.true 0 (.inChunk ch1 .localReduce))
    d4Seg.reads σ4 = d5Seg.reads σ5 ∧
    d4Seg.writes σ4 = d5Seg.writes σ5 ∧
    ∃ σ4' σ5',
      d4Seg.run σ4 = some σ4' ∧
      d5Seg.run σ5 = some σ5' ∧
      MemCell.eraseDType (σ4'.cell (reduceCell 0 2)) = MemCell.eraseDType (σ5'.cell (reduceCell 0 2)) ∧
      MemCell.eraseDType (σ4'.cell (reduceCell 0 2)) = MemCell.real 24 := by
  intro σ4 σ5 ch1 p0 d4Seg d5Seg
  have hv4 := mkSharedInit_valid 2 Bool.true 4 inpSeg2x2 4242
  have hD4 := d4View_mkSharedInit 2 Bool.true 4 inpSeg2x2 4242 0 p0
  have hD5 := coreView_mkScaledCoreState 2 Bool.true 0 p0 1 inpSeg2x2
  have hσ0 : σ4.cell (gemmCell 2 Bool.true 0 0 2) = .of .fp16 (some 11) := hv4.2.2.2.2 0 0 ⟨2, by decide⟩
  have hσ1 : σ4.cell (gemmCell 2 Bool.true 0 1 2) = .of .fp16 (some 13) := hv4.2.2.2.2 0 1 ⟨2, by decide⟩
  have hτ0 : σ5.cell (gemmCell 2 Bool.true 0 0 2) = .of .bf16 (some 11) := by
    simp [σ5, mkScaledCoreState, gemmCell, totalCols, chunkCount, inpSeg2x2]
  have hτ1 : σ5.cell (gemmCell 2 Bool.true 0 1 2) = .of .bf16 (some 13) := by
    simp [σ5, mkScaledCoreState, gemmCell, totalCols, chunkCount, inpSeg2x2]
  have hraw := d4_agentProgram_eq_d5_localReduce_segment 2 (by decide) Bool.true putCellWrites
    0 p0 ch1 σ4 σ5 11 13 rfl rfl hD4 hD5 hσ0 hσ1 hτ0 hτ1
  simpa [d4Seg, d5Seg, show (11 : ℝ) + 13 = 24 by norm_num] using hraw

/-- Multi-token (`M = 2, N_per_chunk = 2, stride_m = 4, pid = 3`, token `m = 1`, col `n = 1`)
direct execution of unmodified `d4ReduceBody` (`reduceTopkNoBiasBody`). -/
theorem d4_multitoken_segment_concrete :
    let σ : DistState :=
      { (DistState.single default) with
        numRanks := 2
        context := fun _ => ⟨d4InitRegs 2 2 4, fun _ _ => 0, fun ax => if ax = 0 then 4 else 1⟩
        cell := fun q =>
          if q = ⟨.global 0, "grouped_gemm_out_ptr", 9⟩ then .of .fp16 (some 19)
          else if q = ⟨.global 0, "grouped_gemm_out_ptr", 13⟩ then .of .fp16 (some 23)
          else .of .nat 0 }
    ∃ σ',
      ((agentProgramLocal (d4ReduceArgs 0 3)).segment d4ReduceBody.start).run σ = some σ' ∧
      σ'.cell ⟨.global 0, "symm_reduce_buffer", 5⟩ = .of .fp16 (some 42) := by
  intro σ
  have hvEq : σ.view (.cta ⟨0, [3]⟩) =
      { mem := (σ.view (.cta ⟨0, [3]⟩)).mem
        regs := d4InitRegs 2 2 4
        pids := DistState.programIds [3]
        undef := fun _ _ => 0
        numPids := fun ax => if ax = 0 then 4 else 1 } := by
    apply BlockState.ext <;> intros <;> rfl
  have hdv : D4ReduceView 2 2 4 3 (2 * 2) (σ.view (.cta ⟨0, [3]⟩)) := by
    rw [hvEq]; exact d4ReduceView_of_initRegs
  obtain ⟨σ', hrun, _, _, hval, _, _, _, _, _⟩ :=
    d4Reduce_segment_general 2 2 4 0 0 3 (by decide) (by decide) σ hdv
  refine ⟨σ', by simpa [d4ChunkBody_zero] using hrun, ?_⟩
  simpa [σ, fp16ReadReal_of_fp16, show (19 : ℝ) + 23 = 42 by norm_num] using hval

/-! ### 4. Composed `d5SharedReduceLaunch` on two nonzero concrete geometries (`P = 2` and `P = 32, twoChunks = true`) -/

def inpP2 : Inputs 2 Bool.false
  | ⟨0, _⟩, ⟨0, _⟩, ⟨0, _⟩ => 3
  | ⟨0, _⟩, ⟨1, _⟩, ⟨0, _⟩ => 5
  | ⟨0, _⟩, ⟨0, _⟩, ⟨1, _⟩ => 7
  | ⟨0, _⟩, ⟨1, _⟩, ⟨1, _⟩ => 11
  | ⟨1, _⟩, ⟨0, _⟩, ⟨0, _⟩ => 13
  | ⟨1, _⟩, ⟨1, _⟩, ⟨0, _⟩ => 17
  | ⟨1, _⟩, ⟨0, _⟩, ⟨1, _⟩ => 19
  | ⟨1, _⟩, ⟨1, _⟩, ⟨1, _⟩ => 23

/-- Concrete composed-launch instantiation at `P = 2, twoChunks = false` (`N = 2`):
`SoundLaunch`, `Safe`, `Completes`, `CanCompleteFromEveryPrefix`, `ImplementsAll`,
plus explicit completed-run readback of every `symm_reduce_buffer` cell (`8, 18, 30, 42`),
every `symm_output_buffer` cell (`38, 60`), and untouched exterior sentinel (`4242`). -/
theorem d5SharedReduce_P2_1chunk_complete_and_readback :
    let init := mkSharedInit 2 Bool.false 2 inpP2 4242
    let l := d5SharedReduceLaunch 2 (by decide) Bool.false Bool.true putCellWrites
    SoundLaunch l ∧ Safe l init ∧ Completes l init ∧ CanCompleteFromEveryPrefix l init ∧
    ImplementsAll l init (fun f => sharedPost 2 Bool.false inpP2 init f.mem) ∧
    ∃ sched final, Run l (l.initial init) sched final ∧ Complete final ∧ ¬ DataRace l final.history ∧
      final.mem.cell (reduceCell 0 0) = .of .fp16 (some 8) ∧
      final.mem.cell (reduceCell 0 1) = .of .fp16 (some 18) ∧
      final.mem.cell (reduceCell 1 0) = .of .fp16 (some 30) ∧
      final.mem.cell (reduceCell 1 1) = .of .fp16 (some 42) ∧
      final.mem.cell (outCell 0 0) = .of .fp16 (some 38) ∧
      final.mem.cell (outCell 0 1) = .of .fp16 (some 60) ∧
      final.mem.cell (outCell 1 0) = .of .fp16 (some 38) ∧
      final.mem.cell (outCell 1 1) = .of .fp16 (some 60) ∧
      final.mem.cell sentinelAddr = .of .nat 4242 := by
  intro init l
  have hv : SharedValidInit 2 Bool.false inpP2 init := mkSharedInit_valid 2 Bool.false 2 inpP2 4242
  have hsnd := d5SharedReduce_sound 2 (by decide) Bool.false putCellWrites
  have hsafe := d5SharedReduce_safe 2 (by decide) Bool.false putCellWrites hv
  have hcomp := d5SharedReduce_completes 2 (by decide) Bool.false putCellWrites hv
  have hcan := d5SharedReduce_can_complete_from_every_prefix 2 (by decide) Bool.false putCellWrites hv
  have himp := d5SharedReduce_implements_all 2 (by decide) Bool.false putCellWrites hv
  obtain ⟨sched, final, hrun, hfin, hnodr⟩ := hcomp
  have hpost := himp.2 sched final hrun hfin
  refine ⟨hsnd, hsafe, ⟨sched, final, hrun, hfin, hnodr⟩, hcan, himp,
    sched, final, hrun, hfin, hnodr, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [inpP2, show (3 : ℝ) + 5 = 8 by norm_num] using hpost.2.1 0 ⟨0, by decide⟩
  · simpa [inpP2, show (7 : ℝ) + 11 = 18 by norm_num] using hpost.2.1 0 ⟨1, by decide⟩
  · simpa [inpP2, show (13 : ℝ) + 17 = 30 by norm_num] using hpost.2.1 1 ⟨0, by decide⟩
  · simpa [inpP2, show (19 : ℝ) + 23 = 42 by norm_num] using hpost.2.1 1 ⟨1, by decide⟩
  · have h := hpost.1 0 ⟨0, by decide⟩; rw [expectedOutput_eq] at h
    simpa [inpP2, show ((3 : ℝ) + 5) + (13 + 17) = 38 by norm_num] using h
  · have h := hpost.1 0 ⟨1, by decide⟩; rw [expectedOutput_eq] at h
    simpa [inpP2, show ((7 : ℝ) + 11) + (19 + 23) = 60 by norm_num] using h
  · have h := hpost.1 1 ⟨0, by decide⟩; rw [expectedOutput_eq] at h
    simpa [inpP2, show ((3 : ℝ) + 5) + (13 + 17) = 38 by norm_num] using h
  · have h := hpost.1 1 ⟨1, by decide⟩; rw [expectedOutput_eq] at h
    simpa [inpP2, show ((7 : ℝ) + 11) + (19 + 23) = 60 by norm_num] using h
  · rw [hpost.2.2 sentinelAddr (sentinelAddr_not_written 2 Bool.false)]; simp [init, mkSharedInit]

def inpP32 : Inputs 32 Bool.true :=
  fun r k c => ((r.val + 1) * 100 + (k.val + 1) * 10 + c.val : ℝ)

/-- Concrete composed-launch instantiation at `P = 32, twoChunks = true`
(`NUM_COMM_SM = 32, N_CHUNKS = 2, N = 64`, `16 ∣ N_per_chunk`, 4 cooperative barrier phases
`32, 64, 96, 128`): `SoundLaunch`, `Safe`, `Completes`, `CanCompleteFromEveryPrefix`,
`ImplementsAll`, plus concrete completed-run readback across chunk 0 (`col = 0, 31`) and
chunk 1 (`col = 32, 63`) and untouched exterior sentinel (`7777`). -/
theorem d5SharedReduce_P32_2chunk_complete_and_readback :
    let init := mkSharedInit 32 Bool.true 64 inpP32 7777
    let l := d5SharedReduceLaunch 32 (by decide) Bool.true Bool.true putCellWrites
    SoundLaunch l ∧ Safe l init ∧ Completes l init ∧ CanCompleteFromEveryPrefix l init ∧
    ImplementsAll l init (fun f => sharedPost 32 Bool.true inpP32 init f.mem) ∧
    ∃ sched final, Run l (l.initial init) sched final ∧ Complete final ∧ ¬ DataRace l final.history ∧
      final.mem.cell (reduceCell 0 0) = .of .fp16 (some 230) ∧
      final.mem.cell (reduceCell 1 63) = .of .fp16 (some 556) ∧
      final.mem.cell (outCell 0 0) = .of .fp16 (some 660) ∧
      final.mem.cell (outCell 1 31) = .of .fp16 (some 784) ∧
      final.mem.cell (outCell 0 32) = .of .fp16 (some 788) ∧
      final.mem.cell (outCell 1 63) = .of .fp16 (some 912) ∧
      final.mem.cell sentinelAddr = .of .nat 7777 := by
  intro init l
  have hv : SharedValidInit 32 Bool.true inpP32 init := mkSharedInit_valid 32 Bool.true 64 inpP32 7777
  have hsnd := d5SharedReduce_sound 32 (by decide) Bool.true putCellWrites
  have hsafe := d5SharedReduce_safe 32 (by decide) Bool.true putCellWrites hv
  have hcomp := d5SharedReduce_completes 32 (by decide) Bool.true putCellWrites hv
  have hcan := d5SharedReduce_can_complete_from_every_prefix 32 (by decide) Bool.true putCellWrites hv
  have himp := d5SharedReduce_implements_all 32 (by decide) Bool.true putCellWrites hv
  obtain ⟨sched, final, hrun, hfin, hnodr⟩ := hcomp
  have hpost := himp.2 sched final hrun hfin
  refine ⟨hsnd, hsafe, ⟨sched, final, hrun, hfin, hnodr⟩, hcan, himp,
    sched, final, hrun, hfin, hnodr, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h := hpost.2.1 0 ⟨0, by decide⟩; simp only [inpP32] at h; norm_num at h; exact h
  · have h := hpost.2.1 1 ⟨63, by decide⟩; simp only [inpP32] at h; norm_num at h; exact h
  · have h := hpost.1 0 ⟨0, by decide⟩; rw [expectedOutput_eq] at h; simp only [inpP32] at h; norm_num at h; exact h
  · have h := hpost.1 1 ⟨31, by decide⟩; rw [expectedOutput_eq] at h; simp only [inpP32] at h; norm_num at h; exact h
  · have h := hpost.1 0 ⟨32, by decide⟩; rw [expectedOutput_eq] at h; simp only [inpP32] at h; norm_num at h; exact h
  · have h := hpost.1 1 ⟨63, by decide⟩; rw [expectedOutput_eq] at h; simp only [inpP32] at h; norm_num at h; exact h
  · rw [hpost.2.2 sentinelAddr (sentinelAddr_not_written 32 Bool.true)]; simp [init, mkSharedInit]

/-! ### 5. Load-bearing must-fail negative controls -/

/-- Segment-level negative control: passing `stride_m = 2` (`N_per_chunk`) instead of `4` (`N_total`)
to D4's `reduceTopkNoBiasBody` reads offset `2` (value `11`) instead of offset `4` (value `7`),
producing `5 + 11 = 16 ≠ 12`. -/
theorem neg_segment_stride_mismatch_concrete :
    let σ := mkSharedInit 2 Bool.true 2 inpSeg2x2 4242
    let d4Seg := (agentProgramLocal (d4ReduceArgs 0 0)).segment d4ReduceBody.start
    (⟨.global 0, "grouped_gemm_out_ptr", 2⟩ : Addr) ∈ d4Seg.reads σ ∧
    (⟨.global 0, "grouped_gemm_out_ptr", 2⟩ : Addr) ≠ gemmCell 2 Bool.true 0 1 0 ∧
    ∃ σ',
      d4Seg.run σ = some σ' ∧
      σ'.cell (reduceCell 0 0) = .of .fp16 (some 16) ∧
      σ'.cell (reduceCell 0 0) ≠ .of .fp16 (some 12) := by
  intro σ d4Seg
  let ch0 : Fin (chunkCount Bool.true) := ⟨0, by decide⟩
  let p0 : Fin 2 := ⟨0, by decide⟩
  have hv := mkSharedInit_valid 2 Bool.true 2 inpSeg2x2 4242
  have hD4 := d4View_mkSharedInit 2 Bool.true 2 inpSeg2x2 4242 0 p0
  have hσ0 : σ.cell (gemmCell 2 Bool.true 0 0 0) = .of .fp16 (some 5) := hv.2.2.2.2 0 0 ⟨0, by decide⟩
  have hσBad : σ.cell ⟨.global 0, "grouped_gemm_out_ptr", 2⟩ = .of .fp16 (some 11) := by
    have h := hv.2.2.2.2 0 0 ⟨2, by decide⟩
    simpa [gemmCell, inpSeg2x2] using h
  have hneg := d4_stride_mismatch_wrong_slot_and_sum 2 (by decide) Bool.true 2 (by decide)
    0 p0 ch0 σ 5 7 11 (by norm_num) hD4 hσ0 hσBad
  simpa [d4Seg, d4ChunkBody_zero, show (5 : ℝ) + 11 = 16 by norm_num, show (5 : ℝ) + 7 = 12 by norm_num] using hneg

/-- Launch-level Negative Control 1 (`P = 2`): omitting the pre-publish grid barrier after D4's
`reduceTopkNoBiasBody` breaks `DRF`. -/
theorem neg_launch_no_preBarrier_P2 :
    ¬ DRF (d5SharedReduceLaunch 2 (by decide) Bool.false Bool.false putCellWrites)
      (mkSharedInit 2 Bool.false 2 inpP2 4242) :=
  d5SharedReduce_no_preBarrier_not_drf 2 (by decide) Bool.false putCellWrites
    (mkSharedInit_valid 2 Bool.false 2 inpP2 4242)

/-- Launch-level Negative Control 1 (`P = 32, twoChunks = true`): omitting the pre-publish grid
barrier after D4's `reduceTopkNoBiasBody` breaks `DRF` at 32-CTA 2-chunk scale. -/
theorem neg_launch_no_preBarrier_P32_2chunk :
    ¬ DRF (d5SharedReduceLaunch 32 (by decide) Bool.true Bool.false putCellWrites)
      (mkSharedInit 32 Bool.true 64 inpP32 7777) :=
  d5SharedReduce_no_preBarrier_not_drf 32 (by decide) Bool.true putCellWrites
    (mkSharedInit_valid 32 Bool.true 64 inpP32 7777)

/-- Launch-level Negative Control 2 (`P = 2`): passing `stride_m = 1` instead of `N_total = 2`
on the exact same repaired launch refutes `ImplementsAll ... sharedPost`. -/
theorem neg_launch_stride_mismatch_P2 :
    let init := mkSharedInit 2 Bool.false 1 inpP2 4242
    ¬ ImplementsAll (d5SharedReduceLaunch 2 (by decide) Bool.false Bool.true putCellWrites) init
      (fun f => sharedPost 2 Bool.false inpP2 init f.mem) := by
  intro init
  have hv := mkSharedInit_valid 2 Bool.false 1 inpP2 4242
  apply d5SharedReduce_stride_mismatch_not_implements_all 2 (by decide) Bool.false 1 putCellWrites hv
  have h1 : init.cell ⟨.global 0, "grouped_gemm_out_ptr", 1⟩ = .of .fp16 (some 7) := by
    have h := hv.2.2.2.2 0 0 ⟨1, by decide⟩; simpa [gemmCell, inpP2] using h
  rw [h1, fp16ReadReal_of_fp16]
  simp [inpP2]

/-- Launch-level Negative Control 2 (`P = 32, twoChunks = true`): passing `stride_m = 32`
(`N_per_chunk`) instead of `64` (`N_total`) on the exact same repaired 32-CTA 2-chunk launch
refutes `ImplementsAll ... sharedPost`. -/
theorem neg_launch_stride_mismatch_P32_2chunk :
    let init := mkSharedInit 32 Bool.true 32 inpP32 7777
    ¬ ImplementsAll (d5SharedReduceLaunch 32 (by decide) Bool.true Bool.true putCellWrites) init
      (fun f => sharedPost 32 Bool.true inpP32 init f.mem) := by
  intro init
  have hv := mkSharedInit_valid 32 Bool.true 32 inpP32 7777
  apply d5SharedReduce_stride_mismatch_not_implements_all 32 (by decide) Bool.true 32 putCellWrites hv
  have h32 : init.cell ⟨.global 0, "grouped_gemm_out_ptr", 32⟩ = .of .fp16 (some 142) := by
    have h := hv.2.2.2.2 0 0 ⟨32, by decide⟩
    simp only [gemmCell, Fin.val_zero, Nat.zero_mul, Nat.zero_add, inpP32] at h
    norm_num at h; exact h
  rw [h32, fp16ReadReal_of_fp16]
  simp only [inpP32]; norm_num

/-! ### 6. 100% Axiom and trust-assumption pins -/

#axiomsClean d4_d5_reference_reuse_concrete
#axiomsClean sentinelAddr_not_written
#axiomsClean mkSharedInit_valid
#axiomsClean d4_d5_segment_equiv_ch0_concrete
#axiomsClean d4_d5_segment_equiv_ch1_concrete
#axiomsClean d4_multitoken_segment_concrete
#axiomsClean d5SharedReduce_P2_1chunk_complete_and_readback
#axiomsClean d5SharedReduce_P32_2chunk_complete_and_readback
#axiomsClean neg_segment_stride_mismatch_concrete
#axiomsClean neg_launch_no_preBarrier_P2
#axiomsClean neg_launch_no_preBarrier_P32_2chunk
#axiomsClean neg_launch_stride_mismatch_P2
#axiomsClean neg_launch_stride_mismatch_P32_2chunk

/--
info: Trust assumptions used by d4_d5_reference_reuse_concrete:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_reference_reuse_concrete
/--
info: Trust assumptions used by sentinelAddr_not_written:
  none
-/
#guard_msgs in #print_trust_assumptions sentinelAddr_not_written
/--
info: Trust assumptions used by mkSharedInit_valid:
  none
-/
#guard_msgs in #print_trust_assumptions mkSharedInit_valid
/--
info: Trust assumptions used by d4_d5_segment_equiv_ch0_concrete:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_segment_equiv_ch0_concrete
/--
info: Trust assumptions used by d4_d5_segment_equiv_ch1_concrete:
  none
-/
#guard_msgs in #print_trust_assumptions d4_d5_segment_equiv_ch1_concrete
/--
info: Trust assumptions used by d4_multitoken_segment_concrete:
  none
-/
#guard_msgs in #print_trust_assumptions d4_multitoken_segment_concrete
/--
info: Trust assumptions used by d5SharedReduce_P2_1chunk_complete_and_readback:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_P2_1chunk_complete_and_readback
/--
info: Trust assumptions used by d5SharedReduce_P32_2chunk_complete_and_readback:
  none
-/
#guard_msgs in #print_trust_assumptions d5SharedReduce_P32_2chunk_complete_and_readback
/--
info: Trust assumptions used by neg_segment_stride_mismatch_concrete:
  none
-/
#guard_msgs in #print_trust_assumptions neg_segment_stride_mismatch_concrete
/--
info: Trust assumptions used by neg_launch_no_preBarrier_P2:
  none
-/
#guard_msgs in #print_trust_assumptions neg_launch_no_preBarrier_P2
/--
info: Trust assumptions used by neg_launch_no_preBarrier_P32_2chunk:
  none
-/
#guard_msgs in #print_trust_assumptions neg_launch_no_preBarrier_P32_2chunk
/--
info: Trust assumptions used by neg_launch_stride_mismatch_P2:
  none
-/
#guard_msgs in #print_trust_assumptions neg_launch_stride_mismatch_P2
/--
info: Trust assumptions used by neg_launch_stride_mismatch_P32_2chunk:
  none
-/
#guard_msgs in #print_trust_assumptions neg_launch_stride_mismatch_P32_2chunk

end VeriTile.Tests.D5ReuseReduceSegment
