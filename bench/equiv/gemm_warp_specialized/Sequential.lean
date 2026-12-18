import bench.equiv.gemm_warp_specialized.Spec

/-! # V3.5 (`#253`): Sequential TileLang GEMM Launch (`seqGemmLaunch`)

Models census root 8 (`example_gemm.py:5-26`) across the arbitrary `(numM, numN)` CTA grid:
each CTA `(by_, bx)` runs a single `Segment` (`seqTileSegment`) sequentially executing:
1. `T.clear(C_local)` (`clearContract`),
2. `for ko in range(numK)`: `T.copy(A tile, A_shared)` (`copyInAContract`),
   `T.copy(B tile, B_shared)` (`copyInBContract`),
   `T.gemm(A_shared, B_shared, C_local)` (`tileGemmContract`),
3. `T.copy(C_local, C tile)` (`copyOutContract`).

Proves `SoundLaunch`, `DRF`, `no_fault`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
and the universal postcondition `seqGemmLaunch_post` (exact `matmulSpec A B` on all `M × N`
output cells and exact frame preservation on `¬ WrittenByGemm`) under every schedule,
with zero C3 dependence. -/

namespace VeriTile.Bench.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Triton (BlockState MemCell TileDType FloatDType RoundingModel)
open VeriTile.TileLang.Expr
open VeriTile.TileLang.Ops

namespace Sequential

variable (cfg : GemmConfig)

/-! ## 1. Single-CTA Sequential Tile Execution -/

/-- Run one K-tile step: `T.copy(A)` → `T.copy(B)` → `T.gemm(A_shared, B_shared, C_local)`. -/
noncomputable def seqTileStep (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat)
    (σ : DistState) : Option DistState :=
  ((cfg.copyInAContract by_ bx ko).run σ).bind fun σ₁ =>
  ((cfg.copyInBContract by_ bx ko).run σ₁).bind fun σ₂ =>
  (cfg.tileGemmContract (cfg.seqActor by_ bx) by_ bx ⟨0, cfg.stages_pos⟩).run σ₂

/-- Run the first `kTiles` iterations of the `ko` loop sequentially. -/
noncomputable def seqTileLoop (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    Nat → DistState → Option DistState
  | 0, σ => some σ
  | k + 1, σ => (seqTileLoop by_ bx k σ).bind (seqTileStep cfg by_ bx k)

/-- Full sequential CTA execution: `clear` → `for ko < numK` → `copyOut`. -/
noncomputable def seqTileRun (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (σ : DistState) : Option DistState :=
  ((cfg.clearContract (cfg.seqActor by_ bx) by_ bx).run σ).bind fun σ₀ =>
  (seqTileLoop cfg by_ bx cfg.numK σ₀).bind fun σ₁ =>
  (cfg.copyOutContract (cfg.seqActor by_ bx) by_ bx).run σ₁

/-- Read footprint of CTA `(by_, bx)`'s sequential GEMM segment. -/
def seqTileReads (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Set Addr :=
  {p | (∃ ko < cfg.numK, p ∈ (cfg.aTileRegion by_ ko).cells ∨ p ∈ (cfg.bTileRegion bx ko).cells) ∨
       p ∈ (cfg.aSharedSeqRegion by_ bx).cells ∨
       p ∈ (cfg.bSharedSeqRegion by_ bx).cells ∨
       p ∈ (cfg.cLocalRegion by_ bx).cells}

/-- Write footprint of CTA `(by_, bx)`'s sequential GEMM segment. -/
def seqTileWrites (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Set Addr :=
  {p | p ∈ (cfg.aSharedSeqRegion by_ bx).cells ∨
       p ∈ (cfg.bSharedSeqRegion by_ bx).cells ∨
       p ∈ (cfg.cLocalRegion by_ bx).cells ∨
       p ∈ (cfg.cTileRegion by_ bx).cells}

/-- Scratch write footprint (shared + fragment) inside CTA `(by_, bx)`. -/
def seqScratchWrites (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Set Addr :=
  {p | p ∈ (cfg.aSharedSeqRegion by_ bx).cells ∨
       p ∈ (cfg.bSharedSeqRegion by_ bx).cells ∨
       p ∈ (cfg.cLocalRegion by_ bx).cells}

/-- S3 segment for CTA `(by_, bx)` in `seqGemmLaunch`. -/
noncomputable def seqTileSegment (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Segment where
  agent := cfg.seqActor by_ bx
  run := seqTileRun cfg by_ bx
  reads _ := seqTileReads cfg by_ bx
  writes _ := seqTileWrites cfg by_ bx

/-! ## 2. Footprint Soundness & Exact Value Postcondition of `seqTileSegment` -/

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState}
    (h1 : DistState.SameLocal a σ₁ σ₂)
    (h2 : DistState.SameLocal a σ₂ σ₃) :
    DistState.SameLocal a σ₁ σ₃ := by
  unfold DistState.SameLocal at *
  rw [← h2, ← h1]

private theorem state_ext {σ τ : DistState} (hn : σ.numRanks = τ.numRanks)
    (hc : σ.cell = τ.cell) (hx : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ; simp only at hn hc hx; subst hn hc hx; rfl

private theorem context_setSubView_self_eq (s : DistState) {a : Agent} {c : Cta}
    (ha : a.cta? = some c) (b₁ b₂ : BlockState) :
    ((s.setSubView a b₁).setSubView a b₂).context a = (s.setSubView a b₂).context a := by
  have hsub : ∀ σ : DistState, (σ.subView a).regs = (σ.context a).regs ∧
      (σ.subView a).undef = (σ.context a).undef ∧ (σ.subView a).numPids = (σ.context a).numPids := by
    intro σ
    cases a with
    | rank _ => simp [Agent.cta?] at ha
    | cta _ | group _ _ | thread _ _ _ => exact ⟨rfl, rfl, rfl⟩
  have h1 := DistState.subView_setSubView (s.setSubView a b₁) ha b₂
  have h2 := DistState.subView_setSubView s ha b₁
  have h3 := DistState.subView_setSubView s ha b₂
  have hr : (((s.setSubView a b₁).setSubView a b₂).context a).regs = ((s.setSubView a b₂).context a).regs := by
    rw [← (hsub _).1, ← (hsub _).1, h1, h3]
  have hu : (((s.setSubView a b₁).setSubView a b₂).context a).undef = ((s.setSubView a b₂).context a).undef := by
    rw [← (hsub _).2.1, ← (hsub _).2.1, h1, h3]; dsimp only
    rw [← (hsub _).2.1, h2]
  have hn : (((s.setSubView a b₁).setSubView a b₂).context a).numPids = ((s.setSubView a b₂).context a).numPids := by
    rw [← (hsub _).2.2, ← (hsub _).2.2, h1, h3]; dsimp only
    rw [← (hsub _).2.2, h2]
  cases hL : ((s.setSubView a b₁).setSubView a b₂).context a
  cases hR : (s.setSubView a b₂).context a
  rw [hL, hR] at hr hu hn; simp only at hr hu hn; subst hr hu hn; rfl

private theorem setView_setView_cta (s : DistState) (c : Cta) (b₁ b₂ : BlockState) :
    (s.setView (.cta c) b₁).setView (.cta c) b₂ = s.setView (.cta c) b₂ := by
  apply state_ext
  · rfl
  · funext p
    simp only [DistState.setView, DistState.setBlock_eq_setSubView]
    by_cases hp : ViewName.Visible (.cta c) p
    · rw [DistState.cell_setSubView_of_visible _ rfl _ _ hp,
          DistState.cell_setSubView_of_visible _ rfl _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
          DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
          DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
  · funext a'
    simp only [DistState.setView, DistState.setBlock_eq_setSubView]
    by_cases ha : a' = .cta c
    · subst ha; exact context_setSubView_self_eq s rfl b₁ b₂
    · rw [DistState.context_setSubView_ne _ ha,
          DistState.context_setSubView_ne _ ha,
          DistState.context_setSubView_ne _ ha]

private theorem confined_compose {a : Agent} {σ₀ σ₁ σ₂ : DistState}
    (h1 : (∃ b, σ₁ = σ₀.setView a b) ∧
      ∀ a' : Agent, ¬ a'.within a → ¬ a.within a' → DistState.SameLocal a' σ₀ σ₁)
    (h2 : (∃ b, σ₂ = σ₁.setView a b) ∧
      ∀ a' : Agent, ¬ a'.within a → ¬ a.within a' → DistState.SameLocal a' σ₁ σ₂)
    (hset : ∀ (s : DistState) (b₁ b₂ : BlockState), (s.setView a b₁).setView a b₂ = s.setView a b₂) :
    (∃ b, σ₂ = σ₀.setView a b) ∧
      ∀ a' : Agent, ¬ a'.within a → ¬ a.within a' → DistState.SameLocal a' σ₀ σ₂ := by
  obtain ⟨⟨b₁, hb₁⟩, ho₁⟩ := h1
  obtain ⟨⟨b₂, hb₂⟩, ho₂⟩ := h2
  refine ⟨⟨b₂, ?_⟩, fun a' h1' h2' => sameLocal_trans (ho₁ a' h1' h2') (ho₂ a' h1' h2')⟩
  rw [hb₂, hb₁, hset]

private theorem copyInA_writes_sub {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {ko : Nat}
    {σ : DistState} :
    (cfg.copyInAContract by_ bx ko).writes σ ⊆ seqScratchWrites cfg by_ bx :=
  fun _ hp => Or.inl (copyContract_writes_subset .triv _ _ _ σ hp)

private theorem copyInB_writes_sub {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {ko : Nat}
    {σ : DistState} :
    (cfg.copyInBContract by_ bx ko).writes σ ⊆ seqScratchWrites cfg by_ bx :=
  fun _ hp => Or.inr (Or.inl (copyContract_writes_subset .triv _ _ _ σ hp))

private theorem gemm_writes_sub {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {σ : DistState} :
    (cfg.tileGemmContract (cfg.seqActor by_ bx) by_ bx ⟨0, cfg.stages_pos⟩).writes σ ⊆
      seqScratchWrites cfg by_ bx :=
  fun _ hp => Or.inr (Or.inr (gemmContract_writes_subset _ _ _ _ _ _ _ _ _ _ _ σ hp))

private theorem seqTileStep_frame {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {ko : Nat}
    {σ σ' : DistState} (h : seqTileStep cfg by_ bx ko σ = some σ')
    {p : Addr} (hp : p ∉ seqScratchWrites cfg by_ bx) : σ'.cell p = σ.cell p := by
  unfold seqTileStep at h
  simp only [Option.bind_eq_some_iff] at h
  obtain ⟨σ₁, h1, σ₂, h2, h3⟩ := h
  have f1 := (copyContract_sound .triv _ _ _).frame h1 (fun hx => hp (copyInA_writes_sub cfg hx))
  have f2 := (copyContract_sound .triv _ _ _).frame h2 (fun hx => hp (copyInB_writes_sub cfg hx))
  have f3 := (cfg.tileGemmContract_sound _ _ _ _).frame h3 (fun hx => hp (gemm_writes_sub cfg hx))
  exact f3.trans (f2.trans f1)

private theorem seqTileStep_confined {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {ko : Nat}
    {σ σ' : DistState} (h : seqTileStep cfg by_ bx ko σ = some σ') :
    (∃ b, σ' = σ.setView (cfg.seqActor by_ bx) b) ∧
      ∀ a' : Agent, ¬ a'.within (cfg.seqActor by_ bx) → ¬ (cfg.seqActor by_ bx).within a' →
        DistState.SameLocal a' σ σ' := by
  unfold seqTileStep at h
  simp only [Option.bind_eq_some_iff] at h
  obtain ⟨σ₁, h1, σ₂, h2, h3⟩ := h
  have c1 := (copyContract_sound .triv _ _ _).confined _ _ h1
  have c2 := (copyContract_sound .triv _ _ _).confined _ _ h2
  have c3 := (cfg.tileGemmContract_sound _ _ _ _).confined _ _ h3
  have c12 := confined_compose c1 c2 (fun s b1 b2 => setView_setView_cta s _ b1 b2)
  exact confined_compose c12 c3 (fun s b1 b2 => setView_setView_cta s _ b1 b2)

private theorem seqTileStep_det {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {ko : Nat}
    (hko : ko < cfg.numK) {σ₁ σ₂ σ₁' : DistState}
    (hag : ∀ p ∈ seqTileReads cfg by_ bx, σ₁.cell p = σ₂.cell p)
    (hloc : DistState.SameLocal (cfg.seqActor by_ bx) σ₁ σ₂)
    (hrun : seqTileStep cfg by_ bx ko σ₁ = some σ₁') :
    ∃ σ₂', seqTileStep cfg by_ bx ko σ₂ = some σ₂' ∧
      (∀ p ∈ seqTileReads cfg by_ bx, σ₁'.cell p = σ₂'.cell p) ∧
      DistState.SameLocal (cfg.seqActor by_ bx) σ₁' σ₂' := by
  unfold seqTileStep at hrun ⊢
  simp only [Option.bind_eq_some_iff] at hrun ⊢
  obtain ⟨a₁, ha1, b₁, hb1, hg1⟩ := hrun
  -- Step 1: copyInA
  have sA := (copyContract_sound .triv (cfg.seqActor by_ bx)
    (cfg.aTileRegion by_ ko) (cfg.aSharedSeqRegion by_ bx)).reads_determine _ _
    (fun p hp => hag p (Or.inl ⟨ko, hko, Or.inl hp⟩)) hloc
  obtain ⟨a₂, ha2, hwa, hla⟩ := sA.2.2 a₁ ha1
  have hAg1 : ∀ p ∈ seqTileReads cfg by_ bx, a₁.cell p = a₂.cell p := by
    intro p hp
    by_cases hw : p ∈ (cfg.copyInAContract by_ bx ko).writes σ₁
    · exact hwa p hw
    · have hw2 : p ∉ (cfg.copyInAContract by_ bx ko).writes σ₂ := by
        change p ∉ (copyContract .triv (cfg.seqActor by_ bx) (cfg.aTileRegion by_ ko) (cfg.aSharedSeqRegion by_ bx)).segment.writes σ₂
        rw [sA.2.1]; exact hw
      rw [(copyContract_sound .triv _ _ _).frame ha1 hw,
          (copyContract_sound .triv _ _ _).frame ha2 hw2]
      exact hag p hp
  -- Step 2: copyInB
  have sB := (copyContract_sound .triv (cfg.seqActor by_ bx)
    (cfg.bTileRegion bx ko) (cfg.bSharedSeqRegion by_ bx)).reads_determine _ _
    (fun p hp => hAg1 p (Or.inl ⟨ko, hko, Or.inr hp⟩)) hla
  obtain ⟨b₂, hb2, hwb, hlb⟩ := sB.2.2 b₁ hb1
  have hAg2 : ∀ p ∈ seqTileReads cfg by_ bx, b₁.cell p = b₂.cell p := by
    intro p hp
    by_cases hw : p ∈ (cfg.copyInBContract by_ bx ko).writes a₁
    · exact hwb p hw
    · have hw2 : p ∉ (cfg.copyInBContract by_ bx ko).writes a₂ := by
        change p ∉ (copyContract .triv (cfg.seqActor by_ bx) (cfg.bTileRegion bx ko) (cfg.bSharedSeqRegion by_ bx)).segment.writes a₂
        rw [sB.2.1]; exact hw
      rw [(copyContract_sound .triv _ _ _).frame hb1 hw,
          (copyContract_sound .triv _ _ _).frame hb2 hw2]
      exact hAg1 p hp
  -- Step 3: gemm
  have sG := (cfg.tileGemmContract_sound (cfg.seqActor by_ bx) by_ bx ⟨0, cfg.stages_pos⟩).reads_determine _ _
    (fun p hp => by
      apply hAg2 p
      rcases hp with (h | h) | h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr (Or.inr h))) hlb
  obtain ⟨g₂, hg2, hwg, hlg⟩ := sG.2.2 σ₁' hg1
  refine ⟨g₂, ⟨a₂, ha2, b₂, hb2, hg2⟩, ?_, hlg⟩
  intro p hp
  by_cases hw : p ∈ (cfg.tileGemmContract (cfg.seqActor by_ bx) by_ bx ⟨0, cfg.stages_pos⟩).writes b₁
  · exact hwg p hw
  · have hw2 : p ∉ (cfg.tileGemmContract (cfg.seqActor by_ bx) by_ bx ⟨0, cfg.stages_pos⟩).writes b₂ := by
      change p ∉ (cfg.tileGemmContract (cfg.seqActor by_ bx) by_ bx ⟨0, cfg.stages_pos⟩).segment.writes b₂
      rw [sG.2.1]; exact hw
    rw [(cfg.tileGemmContract_sound _ _ _ _).frame hg1 hw,
        (cfg.tileGemmContract_sound _ _ _ _).frame hg2 hw2]
    exact hAg2 p hp

private theorem seqTileLoop_frame {by_ : Fin cfg.numM} {bx : Fin cfg.numN} :
    ∀ {k : Nat} {σ σ' : DistState}, seqTileLoop cfg by_ bx k σ = some σ' →
      ∀ {p : Addr}, p ∉ seqScratchWrites cfg by_ bx → σ'.cell p = σ.cell p
  | 0, _, _, h, _, _ => by cases h; rfl
  | k + 1, σ, σ', h, p, hp => by
    unfold seqTileLoop at h
    simp only [Option.bind_eq_some_iff] at h
    obtain ⟨σ₁, h1, h2⟩ := h
    exact (seqTileStep_frame cfg h2 hp).trans (seqTileLoop_frame h1 hp)

private theorem seqTileLoop_confined {by_ : Fin cfg.numM} {bx : Fin cfg.numN} :
    ∀ {k : Nat} {σ σ' : DistState}, seqTileLoop cfg by_ bx k σ = some σ' →
      (∃ b, σ' = σ.setView (cfg.seqActor by_ bx) b) ∧
        ∀ a' : Agent, ¬ a'.within (cfg.seqActor by_ bx) → ¬ (cfg.seqActor by_ bx).within a' →
          DistState.SameLocal a' σ σ'
  | 0, σ, _, h => by
    cases h
    exact ⟨⟨σ.view (cfg.seqActor by_ bx), (DistState.setBlock_block σ _ _).symm⟩,
      fun _ _ _ => rfl⟩
  | k + 1, σ, σ', h => by
    unfold seqTileLoop at h
    simp only [Option.bind_eq_some_iff] at h
    obtain ⟨σ₁, h1, h2⟩ := h
    exact confined_compose (seqTileLoop_confined h1) (seqTileStep_confined cfg h2)
      (fun s b1 b2 => setView_setView_cta s _ b1 b2)

private theorem seqTileLoop_det {by_ : Fin cfg.numM} {bx : Fin cfg.numN} :
    ∀ {k : Nat}, k ≤ cfg.numK → ∀ {σ₁ σ₂ σ₁' : DistState},
      (∀ p ∈ seqTileReads cfg by_ bx, σ₁.cell p = σ₂.cell p) →
      DistState.SameLocal (cfg.seqActor by_ bx) σ₁ σ₂ →
      seqTileLoop cfg by_ bx k σ₁ = some σ₁' →
      ∃ σ₂', seqTileLoop cfg by_ bx k σ₂ = some σ₂' ∧
        (∀ p ∈ seqTileReads cfg by_ bx, σ₁'.cell p = σ₂'.cell p) ∧
        DistState.SameLocal (cfg.seqActor by_ bx) σ₁' σ₂'
  | 0, _, _, _, _, hag, hloc, hrun => by
    cases hrun; exact ⟨_, rfl, hag, hloc⟩
  | k + 1, hk, σ₁, σ₂, σ₁', hag, hloc, hrun => by
    unfold seqTileLoop at hrun ⊢
    simp only [Option.bind_eq_some_iff] at hrun ⊢
    obtain ⟨m₁, hm1, hs1⟩ := hrun
    obtain ⟨m₂, hm2, hag', hloc'⟩ := seqTileLoop_det (Nat.le_of_succ_le hk) hag hloc hm1
    obtain ⟨σ₂', hs2, hag'', hloc''⟩ := seqTileStep_det cfg (by omega) hag' hloc' hs1
    exact ⟨σ₂', ⟨m₂, hm2, hs2⟩, hag'', hloc''⟩

/-- Every cell of `cTileRegion` is in `(copyOutContract ...).writes σ`. -/
private theorem cTileRegion_sub_copyOut_writes (agent : Agent) (by_ : Fin cfg.numM)
    (bx : Fin cfg.numN) (σ : DistState) :
    (cfg.cTileRegion by_ bx).cells ⊆ (cfg.copyOutContract agent by_ bx).writes σ := by
  intro p hp
  rw [mem_cells] at hp
  obtain ⟨m, n, hm, hn, rfl⟩ := cfg.mem_cTileRegion_addrs.1 hp
  have hb : inBounds [m, n] (cfg.cTileRegion by_ bx).extents = Bool.true := by
    simp [GemmConfig.cTileRegion, Region.extents, inBounds, hm, hn]
  obtain ⟨hsq, hexp⟩ := squeezeIdx_spec hb
  refine List.mem_map.2 ⟨squeezeIdx (cfg.cTileRegion by_ bx).extents [m, n],
    mem_indices.2 hsq, ?_⟩
  rw [hexp]

/-- `seqTileSegment` satisfies S3 `FootprintSound`. -/
theorem seqTileSegment_sound (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (seqTileSegment cfg by_ bx).FootprintSound := by
  constructor
  · -- frame
    intro σ σ' h p hp
    unfold seqTileSegment seqTileRun at h
    simp only [Option.bind_eq_some_iff] at h
    obtain ⟨σ₀, h0, σ₁, h1, h2⟩ := h
    have hpSc : p ∉ seqScratchWrites cfg by_ bx := by
      intro hs; apply hp; rcases hs with h | h | h
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr (Or.inl h))
    have f0 := (cfg.clearContract_sound _ _ _).frame h0
      (fun hw => hpSc (Or.inr (Or.inr (cfg.clearContract_writes_subset _ _ _ _ hw))))
    have f1 := seqTileLoop_frame cfg h1 hpSc
    have f2 := (copyContract_sound .triv _ _ _).frame h2
      (fun hw => hp (Or.inr (Or.inr (Or.inr (copyContract_writes_subset .triv _ _ _ _ hw)))))
    exact f2.trans (f1.trans f0)
  · -- confined
    intro σ σ' h
    unfold seqTileSegment seqTileRun at h
    simp only [Option.bind_eq_some_iff] at h
    obtain ⟨σ₀, h0, σ₁, h1, h2⟩ := h
    have c0 := (cfg.clearContract_sound _ _ _).confined _ _ h0
    have c1 := seqTileLoop_confined cfg h1
    have c2 := (copyContract_sound .triv _ _ _).confined _ _ h2
    have c01 := confined_compose c0 c1 (fun s b1 b2 => setView_setView_cta s _ b1 b2)
    exact confined_compose c01 c2 (fun s b1 b2 => setView_setView_cta s _ b1 b2)
  · -- reads_determine
    intro σ₁ σ₂ hag hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    unfold seqTileSegment seqTileRun at hrun ⊢
    simp only [Option.bind_eq_some_iff] at hrun ⊢
    obtain ⟨c₁, hc1, l₁, hl1, o₁⟩ := hrun
    have s0 := (cfg.clearContract_sound (cfg.seqActor by_ bx) by_ bx).reads_determine _ _
      (fun _ hp => False.elim hp) hloc
    obtain ⟨c₂, hc2, hwc, hlc⟩ := s0.2.2 c₁ hc1
    have hAg0 : ∀ p ∈ seqTileReads cfg by_ bx, c₁.cell p = c₂.cell p := by
      intro p hp
      by_cases hw : p ∈ (cfg.clearContract (cfg.seqActor by_ bx) by_ bx).writes σ₁
      · exact hwc p hw
      · have hw2 : p ∉ (cfg.clearContract (cfg.seqActor by_ bx) by_ bx).writes σ₂ := by
          change p ∉ (cfg.clearContract (cfg.seqActor by_ bx) by_ bx).segment.writes σ₂
          rw [s0.2.1]; exact hw
        rw [(cfg.clearContract_sound _ _ _).frame hc1 hw,
            (cfg.clearContract_sound _ _ _).frame hc2 hw2]
        exact hag p hp
    obtain ⟨l₂, hl2, hAg1, hll⟩ := seqTileLoop_det cfg (Nat.le_refl _) hAg0 hlc hl1
    have sOut := (copyContract_sound .triv (cfg.seqActor by_ bx)
      (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx)).reads_determine _ _
      (fun p hp => hAg1 p (Or.inr (Or.inr (Or.inr hp)))) hll
    obtain ⟨σ₂', ho2, hwo, hlo⟩ := sOut.2.2 σ₁' o₁
    refine ⟨σ₂', ⟨c₂, hc2, l₂, hl2, ho2⟩, ?_, hlo⟩
    intro p hp
    by_cases hw : p ∈ (cfg.copyOutContract (cfg.seqActor by_ bx) by_ bx).writes l₁
    · exact hwo p hw
    · have hw2 : p ∉ (cfg.copyOutContract (cfg.seqActor by_ bx) by_ bx).writes l₂ := by
        change p ∉ (copyContract .triv (cfg.seqActor by_ bx) (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx)).segment.writes l₂
        rw [sOut.2.1]; exact hw
      rw [(copyContract_sound .triv _ _ _).frame o₁ hw,
          (copyContract_sound .triv _ _ _).frame ho2 hw2]
      apply hAg1 p
      rcases hp with h | h | h | h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr (Or.inr h))
      · exact absurd (cTileRegion_sub_copyOut_writes cfg _ _ _ l₁ h) hw

/-- `seqTileRun` always succeeds from every state. -/
theorem seqTileLoop_isSome (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    ∀ k σ, (seqTileLoop cfg by_ bx k σ).isSome
  | 0, _ => rfl
  | k + 1, σ => by
    obtain ⟨σ₁, h1⟩ := Option.isSome_iff_exists.1 (seqTileLoop_isSome by_ bx k σ)
    have ha : ((cfg.copyInAContract by_ bx k).run σ₁).isSome := by
      unfold GemmConfig.copyInAContract
      rw [copyContract_run_isSome]; exact cfg.copyInAContract_admits by_ bx k
    obtain ⟨σ₂, h2⟩ := Option.isSome_iff_exists.1 ha
    have hb : ((cfg.copyInBContract by_ bx k).run σ₂).isSome := by
      unfold GemmConfig.copyInBContract
      rw [copyContract_run_isSome]; exact cfg.copyInBContract_admits by_ bx k
    obtain ⟨σ₃, h3⟩ := Option.isSome_iff_exists.1 hb
    have hg : ((cfg.tileGemmContract (cfg.seqActor by_ bx) by_ bx ⟨0, cfg.stages_pos⟩).run σ₃).isSome := by
      unfold GemmConfig.tileGemmContract
      rw [gemmContract_run_isSome]; exact cfg.tileGemmContract_admits rfl _
    obtain ⟨σ₄, h4⟩ := Option.isSome_iff_exists.1 hg
    have : seqTileLoop cfg by_ bx (k + 1) σ = some σ₄ := by
      simp [seqTileLoop, seqTileStep, h1, h2, h3, h4]
    rw [this]; rfl

theorem seqTileRun_isSome (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (σ : DistState) :
    (seqTileRun cfg by_ bx σ).isSome := by
  obtain ⟨σ₀, h0⟩ := Option.isSome_iff_exists.1 (cfg.clearContract_run_isSome (agent := cfg.seqActor by_ bx) rfl σ)
  obtain ⟨σ₁, h1⟩ := Option.isSome_iff_exists.1 (seqTileLoop_isSome cfg by_ bx cfg.numK σ₀)
  have ho : ((cfg.copyOutContract (cfg.seqActor by_ bx) by_ bx).run σ₁).isSome := by
    unfold GemmConfig.copyOutContract
    rw [copyContract_run_isSome]; exact cfg.copyOutContract_admits rfl
  obtain ⟨σ₂, h2⟩ := Option.isSome_iff_exists.1 ho
  have : seqTileRun cfg by_ bx σ = some σ₂ := by simp [seqTileRun, h0, h1, h2]
  rw [this]; rfl

/-- Exact value postcondition of `seqTileLoop` on `C_local`. -/
private theorem seqTileLoop_read {A B : Nat → Nat → ℝ} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} :
    ∀ {k : Nat}, k ≤ cfg.numK → ∀ {σ σ' : DistState},
      (∀ i < cfg.M, ∀ j < cfg.K, σ.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j))) →
      (∀ i < cfg.K, ∀ j < cfg.N, σ.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j))) →
      (∀ m < cfg.BM, ∀ n < cfg.BN,
        σ.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) = accumCell .fp32 0) →
      seqTileLoop cfg by_ bx k σ = some σ' →
      ∀ m < cfg.BM, ∀ n < cfg.BN,
        σ'.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          accumCell .fp32 (some (cfg.partialTileSum A B by_ bx m n k))
  | 0, _, σ, _, _, _, hC0, hrun, m, hm, n, hn => by
    cases hrun
    rw [hC0 m hm n hn, cfg.partialTileSum_zero]
    rfl
  | k + 1, hk, σ, σ', hA, hB, hC0, hrun, m, hm, n, hn => by
    unfold seqTileLoop at hrun
    simp only [Option.bind_eq_some_iff] at hrun
    obtain ⟨σ₁, hloop, hstep⟩ := hrun
    have hprev := seqTileLoop_read (Nat.le_of_succ_le hk) hA hB hC0 hloop
    unfold seqTileStep at hstep
    simp only [Option.bind_eq_some_iff] at hstep
    obtain ⟨σ₂, hcopyA, σ₃, hcopyB, hgemm⟩ := hstep
    have hA1 : ∀ i < cfg.M, ∀ j < cfg.K, σ₁.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
      intro i hi j hj
      rw [seqTileLoop_frame cfg hloop (by
        intro hsc; apply cfg.aGlobalAddr_not_written i j
        rcases hsc with h | h | h
        · exact Or.inl ⟨by_, bx, ⟨0, cfg.stages_pos⟩, mem_cells.1 h⟩
        · exact Or.inr (Or.inl ⟨by_, bx, ⟨0, cfg.stages_pos⟩, mem_cells.1 h⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, mem_cells.1 h⟩)))]
      exact hA i hi j hj
    have hB1 : ∀ i < cfg.K, ∀ j < cfg.N, σ₁.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
      intro i hi j hj
      rw [seqTileLoop_frame cfg hloop (by
        intro hsc; apply cfg.bGlobalAddr_not_written i j
        rcases hsc with h | h | h
        · exact Or.inl ⟨by_, bx, ⟨0, cfg.stages_pos⟩, mem_cells.1 h⟩
        · exact Or.inr (Or.inl ⟨by_, bx, ⟨0, cfg.stages_pos⟩, mem_cells.1 h⟩)
        · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, mem_cells.1 h⟩)))]
      exact hB i hi j hj
    have hA_sh : ∀ kk < cfg.BK,
        σ₃.cell ((cfg.aSharedSeqRegion by_ bx).addrAt [m, kk]) =
          .of .fp16 (some (A (by_.val * cfg.BM + m) (k * cfg.BK + kk))) := by
      intro kk hkk
      have hfrB : σ₃.cell ((cfg.aSharedSeqRegion by_ bx).addrAt [m, kk]) =
          σ₂.cell ((cfg.aSharedSeqRegion by_ bx).addrAt [m, kk]) := by
        apply (copyContract_sound .triv _ _ _).frame hcopyB
        intro hw
        have hmem := mem_cells.1 (copyContract_writes_subset .triv _ _ _ _ hw)
        obtain ⟨k', n', _, _, heq⟩ := cfg.mem_bSharedRegion_addrs.1 hmem
        unfold GemmConfig.aSharedSeqRegion at heq
        rw [cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at heq
        have hr := congrArg Addr.region heq; simp at hr
      rw [hfrB]
      have hselS : (cfg.aTileRegion by_ k).select ([m, kk].map fun i => .point (Int.ofNat i)) =
          .ok { cfg.aTileRegion by_ k with base := (cfg.aTileRegion by_ k).addrAt [m, kk], axes := [] } :=
        select_points.2 ⟨by simp [GemmConfig.aTileRegion, Region.extents, inBounds, hm, hkk], rfl⟩
      have hselD : (cfg.aSharedSeqRegion by_ bx).select ([m, kk].map fun i => .point (Int.ofNat i)) =
          .ok { cfg.aSharedSeqRegion by_ bx with base := (cfg.aSharedSeqRegion by_ bx).addrAt [m, kk], axes := [] } :=
        select_points.2 ⟨by simp [GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion, Region.extents, denseAxes, inBounds, hm, hkk], rfl⟩
      have hrd := copyContract_read_store .triv (cfg.seqActor by_ bx)
        (sf := .fp16) (df := .fp16) rfl rfl rfl hcopyA hselS hselD
      dsimp only at hrd
      rw [hrd, cfg.aTileRegion_addrAt]
      have hrow : by_.val * cfg.BM + m < cfg.M := by
        unfold GemmConfig.M
        have : (by_.val + 1) * cfg.BM ≤ cfg.numM * cfg.BM := Nat.mul_le_mul_right cfg.BM by_.isLt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      have hcol : k * cfg.BK + kk < cfg.K := by
        unfold GemmConfig.K
        have : (k + 1) * cfg.BK ≤ cfg.numK * cfg.BK := Nat.mul_le_mul_right cfg.BK (by omega)
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      rw [hA1 _ hrow _ hcol]
      simp [readFloat, floatCell, RoundingModel.triv, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
    have hB_sh : ∀ kk < cfg.BK,
        σ₃.cell ((cfg.bSharedSeqRegion by_ bx).addrAt [kk, n]) =
          .of .fp16 (some (B (k * cfg.BK + kk) (bx.val * cfg.BN + n))) := by
      intro kk hkk
      have hselS : (cfg.bTileRegion bx k).select ([kk, n].map fun i => .point (Int.ofNat i)) =
          .ok { cfg.bTileRegion bx k with base := (cfg.bTileRegion bx k).addrAt [kk, n], axes := [] } :=
        select_points.2 ⟨by simp [GemmConfig.bTileRegion, Region.extents, inBounds, hkk, hn], rfl⟩
      have hselD : (cfg.bSharedSeqRegion by_ bx).select ([kk, n].map fun i => .point (Int.ofNat i)) =
          .ok { cfg.bSharedSeqRegion by_ bx with base := (cfg.bSharedSeqRegion by_ bx).addrAt [kk, n], axes := [] } :=
        select_points.2 ⟨by simp [GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion, Region.extents, denseAxes, inBounds, hkk, hn], rfl⟩
      have hrd := copyContract_read_store .triv (cfg.seqActor by_ bx)
        (sf := .fp16) (df := .fp16) rfl rfl rfl hcopyB hselS hselD
      dsimp only at hrd
      rw [hrd, cfg.bTileRegion_addrAt]
      have hfrA : σ₂.cell (cfg.bGlobalAddr (k * cfg.BK + kk) (bx.val * cfg.BN + n)) =
          σ₁.cell (cfg.bGlobalAddr (k * cfg.BK + kk) (bx.val * cfg.BN + n)) := by
        apply (copyContract_sound .triv _ _ _).frame hcopyA
        intro hw
        have hsp := space_of_mem_addrs (mem_cells.1 (copyContract_writes_subset .triv _ _ _ _ hw))
        simp [GemmConfig.bGlobalAddr, GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] at hsp
      rw [hfrA]
      have hrow : k * cfg.BK + kk < cfg.K := by
        unfold GemmConfig.K
        have : (k + 1) * cfg.BK ≤ cfg.numK * cfg.BK := Nat.mul_le_mul_right cfg.BK (by omega)
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      have hcol : bx.val * cfg.BN + n < cfg.N := by
        unfold GemmConfig.N
        have : (bx.val + 1) * cfg.BN ≤ cfg.numN * cfg.BN := Nat.mul_le_mul_right cfg.BN bx.isLt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      rw [hB1 _ hrow _ hcol]
      simp [readFloat, floatCell, RoundingModel.triv, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
    have hC3 : σ₃.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
        accumCell .fp32 (some (cfg.partialTileSum A B by_ bx m n k)) := by
      have hfB : σ₃.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          σ₂.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) := by
        apply (copyContract_sound .triv _ _ _).frame hcopyB
        intro hw
        have hsp := space_of_mem_addrs (mem_cells.1 (copyContract_writes_subset .triv _ _ _ _ hw))
        simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.bSharedSeqRegion,
          GemmConfig.bSharedRegion] at hsp
      have hfA : σ₂.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
          σ₁.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) := by
        apply (copyContract_sound .triv _ _ _).frame hcopyA
        intro hw
        have hsp := space_of_mem_addrs (mem_cells.1 (copyContract_writes_subset .triv _ _ _ _ hw))
        simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.aSharedSeqRegion,
          GemmConfig.aSharedRegion] at hsp
      rw [hfB, hfA, hprev m hm n hn]
    have hG := gemmContract_read hgemm (cfg.tileGemmContract_dims by_ bx ⟨0, cfg.stages_pos⟩) hm hn
    rw [hG]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [hC3,
      cfg.gemmDot_eq_tileDot A B by_ bx ⟨0, cfg.stages_pos⟩ k m n σ₃ hA_sh hB_sh,
      cfg.partialTileSum_succ]
    simp [accumCell, realValue]
    rfl

/-- Exact value postcondition of `seqTileRun` on CTA `(by_, bx)`'s global output tile `C`. -/
theorem seqTileRun_read {A B : Nat → Nat → ℝ} {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    {σ σ' : DistState}
    (hA : ∀ i < cfg.M, ∀ j < cfg.K, σ.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)))
    (hB : ∀ i < cfg.K, ∀ j < cfg.N, σ.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)))
    (hrun : seqTileRun cfg by_ bx σ = some σ')
    {m n : Nat} (hm : m < cfg.BM) (hn : n < cfg.BN) :
    σ'.cell (cfg.cGlobalAddr (by_.val * cfg.BM + m) (bx.val * cfg.BN + n)) =
      .of .fp16 (some (cfg.matmulSpec A B (by_.val * cfg.BM + m) (bx.val * cfg.BN + n))) := by
  unfold seqTileRun at hrun
  simp only [Option.bind_eq_some_iff] at hrun
  obtain ⟨σ₀, hclear, σ₁, hloop, hcopyOut⟩ := hrun
  have hA0 : ∀ i < cfg.M, ∀ j < cfg.K, σ₀.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)) := by
    intro i hi j hj
    rw [(cfg.clearContract_sound _ _ _).frame hclear (fun hw => by
      have hsp := space_of_mem_addrs (mem_cells.1 (cfg.clearContract_writes_subset _ _ _ _ hw))
      simp [GemmConfig.aGlobalAddr, GemmConfig.cLocalRegion] at hsp)]
    exact hA i hi j hj
  have hB0 : ∀ i < cfg.K, ∀ j < cfg.N, σ₀.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)) := by
    intro i hi j hj
    rw [(cfg.clearContract_sound _ _ _).frame hclear (fun hw => by
      have hsp := space_of_mem_addrs (mem_cells.1 (cfg.clearContract_writes_subset _ _ _ _ hw))
      simp [GemmConfig.bGlobalAddr, GemmConfig.cLocalRegion] at hsp)]
    exact hB i hi j hj
  have hC1 := seqTileLoop_read cfg (Nat.le_refl _) hA0 hB0
    (fun m' hm' n' hn' => cfg.clearContract_read hclear hm' hn') hloop m hm n hn
  have hselS : (cfg.cLocalRegion by_ bx).select ([m, n].map fun i => .point (Int.ofNat i)) =
      .ok { cfg.cLocalRegion by_ bx with base := (cfg.cLocalRegion by_ bx).addrAt [m, n], axes := [] } :=
    select_points.2 ⟨by simp [GemmConfig.cLocalRegion, Region.extents, denseAxes, inBounds, hm, hn], rfl⟩
  have hselD : (cfg.cTileRegion by_ bx).select ([m, n].map fun i => .point (Int.ofNat i)) =
      .ok { cfg.cTileRegion by_ bx with base := (cfg.cTileRegion by_ bx).addrAt [m, n], axes := [] } :=
    select_points.2 ⟨by simp [GemmConfig.cTileRegion, Region.extents, inBounds, hm, hn], rfl⟩
  have hrd := copyContract_read_store .triv (cfg.seqActor by_ bx)
    (sf := .fp32) (df := .fp16) rfl rfl rfl hcopyOut hselS hselD
  dsimp only at hrd
  rw [← cfg.cTileRegion_addrAt, hrd, hC1, cfg.partialTileSum_numK_eq_matmulSpec]
  simp [accumCell, readFloat, floatCell, RoundingModel.triv, MemCell.readAs, MemCell.of,
    FloatDType.toWithBot]

/-! ## 3. Multi-CTA Sequential GEMM S4 `Launch` -/

/-- Empty no-op segment for inactive agents. -/
private def idleSegment (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

private theorem idleSegment_sound (a : Agent) : (idleSegment a).FootprintSound :=
  MbarrierRingS2.emptySegment_sound a

/-- Multi-CTA sequential TileLang GEMM S4 `Launch` (census root 8 `example_gemm.py` across
the `(numM, numN)` CTA grid). -/
noncomputable def seqGemmLaunch : Launch Unit where
  program a :=
    match a with
    | .cta c =>
      match cfg.findCta c with
      | some (by_, bx) => ⟨fun _ => seqTileSegment cfg by_ bx, fun _ _ => .finish⟩
      | none => ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
    | _ => ⟨fun _ => idleSegment a, fun _ _ => .finish⟩
  start a :=
    match a with
    | .cta c =>
      match cfg.findCta c with
      | some _ => some ()
      | none => none
    | _ => none
  symm _ := Bool.false
  reach := .ownRank
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := cfg.cells

/-! ## 4. Structural & Value Invariants for `seqGemmLaunch` -/

/-- Structural invariant holding from ANY initial state `init` (used for `SoundLaunch`). -/
private structure SeqShapeInv (s : Config Unit) : Prop where
  pending_nil : s.pending = []
  pc_other : ∀ a, (∀ by_ bx, a ≠ cfg.seqActor by_ bx) → s.pc a = none
  pc_cta : ∀ by_ bx, s.pc (cfg.seqActor by_ bx) = some (.ready ()) ∨
    s.pc (cfg.seqActor by_ bx) = none
  hist_shape : ∀ x ∈ s.history, ∃ by_ bx,
    x = .segment (cfg.seqActor by_ bx) (seqTileReads cfg by_ bx) (seqTileWrites cfg by_ bx)

private theorem seqShapeInv_init (init : DistState) :
    SeqShapeInv cfg ((seqGemmLaunch cfg).initial init) := by
  refine ⟨rfl, ?_, ?_, fun _ h => by simp [Launch.initial] at h⟩
  · intro a ha
    cases a with
    | cta c =>
      simp only [Launch.initial, seqGemmLaunch]
      cases h : cfg.findCta c with
      | none => rfl
      | some p =>
        have hc := cfg.findCta_eq_some_iff.1 h
        exact absurd (congrArg Agent.cta hc) (ha p.1 p.2)
    | _ => simp [Launch.initial, seqGemmLaunch]
  · intro by_ bx
    left
    simp [Launch.initial, seqGemmLaunch, GemmConfig.seqActor]

private theorem seqShapeInv_step {s t : Config Unit} {ch : Choice}
    (inv : SeqShapeInv cfg s) (st : step (seqGemmLaunch cfg) s ch t) :
    SeqShapeInv cfg t := by
  cases st with
  | @segment a pc seg mem atPC code owner _ _ =>
    have ha : ∃ by_ bx, a = cfg.seqActor by_ bx := by
      by_contra h
      push Not at h
      rw [inv.pc_other a h] at atPC; cases atPC
    obtain ⟨by_, bx, rfl⟩ := ha
    have hseg : seg = seqTileSegment cfg by_ bx := by
      simpa [seqGemmLaunch, GemmConfig.seqActor] using code
    have hnext : ((seqGemmLaunch cfg).program (cfg.seqActor by_ bx)).next pc s.mem = .finish := by
      simp [seqGemmLaunch, GemmConfig.seqActor]
    refine ⟨inv.pending_nil, ?_, ?_, ?_⟩
    · intro a' ha'
      dsimp only
      rw [Function.update_of_ne (ha' by_ bx)]
      exact inv.pc_other a' ha'
    · intro by' bx'
      dsimp only
      by_cases heq : cfg.seqActor by' bx' = cfg.seqActor by_ bx
      · rw [heq, Function.update_self, hnext]; exact Or.inr rfl
      · rw [Function.update_of_ne heq]; exact inv.pc_cta by' bx'
    · intro x hx
      rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.hist_shape x hx
      · exact ⟨by_, bx, by rw [hseg]; rfl⟩
  | @fire a h t k _ _ atPC _ _ =>
    by_cases ha : ∃ by_ bx, a = cfg.seqActor by_ bx
    · obtain ⟨by_, bx, rfl⟩ := ha
      rcases inv.pc_cta by_ bx with hp | hp <;> rw [hp] at atPC <;> cases atPC
    · push Not at ha
      rw [inv.pc_other a ha] at atPC; cases atPC
  | deliver hout _ _ _ _ _ _ =>
    rw [inv.pending_nil] at hout
    simp [List.append_eq_nil_iff] at hout

private theorem seqShapeInv_run {init : DistState} {sched : Schedule} {f : Config Unit}
    (hrun : Run (seqGemmLaunch cfg) ((seqGemmLaunch cfg).initial init) sched f) :
    SeqShapeInv cfg f := by
  have go : ∀ {s t : Config Unit} {cs : Schedule},
      SeqShapeInv cfg s → Run (seqGemmLaunch cfg) s cs t → SeqShapeInv cfg t := by
    intro s t cs hs hr
    induction hr with
    | nil => exact hs
    | cons st _ ih => exact ih (seqShapeInv_step cfg hs st)
  exact go (seqShapeInv_init cfg init) hrun

theorem seqGemmLaunch_soundLaunch : SoundLaunch (seqGemmLaunch cfg) := by
  refine {
    localNext := fun a => by
      intro pc σ₁ σ₂ _ _
      cases a with
      | cta c =>
        unfold seqGemmLaunch; dsimp only
        cases cfg.findCta c <;> rfl
      | _ => rfl
    footprints := fun a pc => by
      cases a with
      | cta c =>
        unfold seqGemmLaunch; dsimp only
        cases h : cfg.findCta c with
        | none => exact idleSegment_sound _
        | some p => exact seqTileSegment_sound cfg p.1 p.2
      | _ => exact idleSegment_sound _
    pidLength := fun a c hstart hcta => by
      cases a with
      | cta c' =>
        simp only [Agent.cta?, Option.some.injEq] at hcta; subst hcta
        unfold seqGemmLaunch at hstart; dsimp only at hstart
        cases h : cfg.findCta c' with
        | none => simp [h] at hstart
        | some p =>
          have hc := cfg.findCta_eq_some_iff.1 h
          subst hc; rfl
      | _ => simp [seqGemmLaunch] at hstart
    groups := fun a pc s h t k hnext => by
      cases a with
      | cta c =>
        unfold seqGemmLaunch at hnext; dsimp only at hnext
        cases hfc : cfg.findCta c <;> simp [hfc] at hnext
      | _ => simp [seqGemmLaunch] at hnext
    nestedPath := fun s sched f hrun x hx y hy a hpx hpy => by
      have inv := seqShapeInv_run cfg hrun
      obtain ⟨by1, bx1, rfl⟩ := inv.hist_shape x hx
      obtain ⟨by2, bx2, rfl⟩ := inv.hist_shape y hy
      simp only [Occurrence.program?, Option.some.injEq] at hpx hpy
      subst hpx
      rw [hpy]
      left
      simp [Occurrence.owner, GemmConfig.seqActor, Agent.within, Agent.cta?]
    uniqueThreadPath := fun s sched f hrun x hx _ _ c g t hox _ _ _ _ _ => by
      have inv := seqShapeInv_run cfg hrun
      obtain ⟨by1, bx1, rfl⟩ := inv.hist_shape x hx
      simp [Occurrence.owner, GemmConfig.seqActor] at hox
    rosters := fun s sched f hrun => by
      have inv := seqShapeInv_run cfg hrun
      have htr : f.trace = [] := by
        unfold Machine.trace
        have : ∀ l : History, (∀ x ∈ l, ∃ by_ bx,
            x = .segment (cfg.seqActor by_ bx) (seqTileReads cfg by_ bx) (seqTileWrites cfg by_ bx)) →
            l.filterMap Occurrence.event? = [] := by
          intro l hl
          induction l with
          | nil => rfl
          | cons hd tl ih =>
            obtain ⟨by1, bx1, rfl⟩ := hl _ (List.mem_cons_self)
            exact ih (fun z hz => hl z (List.mem_cons_of_mem _ hz))
        exact this f.history inv.hist_shape
      intro pre x post heq
      rw [htr] at heq
      cases pre <;> simp at heq
  }

/-- Full value + uniqueness invariant for `seqGemmLaunch` from `ValidGemmInit cfg A B init`. -/
private structure SeqInv (A B : Nat → Nat → ℝ) (init : DistState) (s : Config Unit) : Prop where
  shape : SeqShapeInv cfg s
  not_ran : ∀ by_ bx, s.pc (cfg.seqActor by_ bx) = some (.ready ()) →
    ∀ x ∈ s.history, x ≠ .segment (cfg.seqActor by_ bx) (seqTileReads cfg by_ bx) (seqTileWrites cfg by_ bx)
  unique : ∀ (i j : Nat) by_ bx,
    s.history[i]? = some (Occurrence.segment (cfg.seqActor by_ bx) (seqTileReads cfg by_ bx) (seqTileWrites cfg by_ bx)) →
    s.history[j]? = some (Occurrence.segment (cfg.seqActor by_ bx) (seqTileReads cfg by_ bx) (seqTileWrites cfg by_ bx)) →
    i = j
  a_const : ∀ i < cfg.M, ∀ j < cfg.K, s.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j))
  b_const : ∀ i < cfg.K, ∀ j < cfg.N, s.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j))
  c_done : ∀ by_ bx, s.pc (cfg.seqActor by_ bx) = none →
    ∀ m < cfg.BM, ∀ n < cfg.BN,
      s.mem.cell (cfg.cGlobalAddr (by_.val * cfg.BM + m) (bx.val * cfg.BN + n)) =
        .of .fp16 (some (cfg.matmulSpec A B (by_.val * cfg.BM + m) (bx.val * cfg.BN + n)))
  frame : ∀ p, ¬ cfg.WrittenByGemm p → s.mem.cell p = init.cell p

private theorem seqTileWrites_sub_written (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    {p : Addr} (hp : p ∈ seqTileWrites cfg by_ bx) : cfg.WrittenByGemm p := by
  rcases hp with h | h | h | h
  · exact Or.inl ⟨by_, bx, ⟨0, cfg.stages_pos⟩, mem_cells.1 h⟩
  · exact Or.inr (Or.inl ⟨by_, bx, ⟨0, cfg.stages_pos⟩, mem_cells.1 h⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, mem_cells.1 h⟩))
  · have h5 : (∃ by_ bx, p ∈ (cfg.cTileRegion by_ bx).addrs) := ⟨by_, bx, mem_cells.1 h⟩
    have h4 : (∃ by_ bx s, p = cfg.fullBar by_ bx s ∨ p = cfg.emptyBar by_ bx s) ∨ _ := Or.inr h5
    exact Or.inr (Or.inr (Or.inr h4))

private theorem seqInv_init {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) :
    SeqInv cfg A B init ((seqGemmLaunch cfg).initial init) := by
  refine ⟨seqShapeInv_init cfg init, fun _ _ _ _ hx => by simp [Launch.initial] at hx,
    fun _ _ _ _ hi => by simp [Launch.initial] at hi, hinit.aInit, hinit.bInit, ?_, fun _ _ => rfl⟩
  intro by_ bx hpc
  simp [Launch.initial, seqGemmLaunch, GemmConfig.seqActor] at hpc

private theorem seqInv_step {A B : Nat → Nat → ℝ} {init : DistState}
    {s t : Config Unit} {ch : Choice}
    (inv : SeqInv cfg A B init s) (st : step (seqGemmLaunch cfg) s ch t) :
    SeqInv cfg A B init t := by
  have sh' := seqShapeInv_step cfg inv.shape st
  cases st with
  | @segment a pc seg mem atPC code owner _ success =>
    have ha : ∃ by_ bx, a = cfg.seqActor by_ bx := by
      by_contra h; push Not at h; rw [inv.shape.pc_other a h] at atPC; cases atPC
    obtain ⟨by_, bx, rfl⟩ := ha
    have hseg : seg = seqTileSegment cfg by_ bx := by
      simpa [seqGemmLaunch, GemmConfig.seqActor] using code
    subst hseg
    have hnext : ((seqGemmLaunch cfg).program (cfg.seqActor by_ bx)).next pc s.mem = .finish := by
      simp [seqGemmLaunch, GemmConfig.seqActor]
    have hframe : ∀ p, p ∉ seqTileWrites cfg by_ bx → mem.cell p = s.mem.cell p :=
      fun p hp => (seqTileSegment_sound cfg by_ bx).frame s.mem mem success p hp
    refine ⟨sh', ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro by' bx' hpc x hx
      dsimp only at hpc
      by_cases heq : cfg.seqActor by' bx' = cfg.seqActor by_ bx
      · rw [heq, Function.update_self, hnext] at hpc; cases hpc
      · rw [Function.update_of_ne heq] at hpc
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.not_ran by' bx' hpc x hx
        · intro heq'; apply heq; injection heq' with h1; exact h1.symm
    · intro i j by' bx' hi hj
      dsimp only at hi hj
      have snoc_iff : ∀ {α : Type} {l : List α} {x y : α} {k : Nat},
          (l ++ [x])[k]? = some y ↔ (k < l.length ∧ l[k]? = some y) ∨ (k = l.length ∧ x = y) := by
        intro α l x y k
        by_cases hk : k < l.length
        · rw [List.getElem?_append_left hk]; constructor
          · intro h; exact Or.inl ⟨hk, h⟩
          · rintro (⟨_, h⟩ | ⟨he, _⟩); exact h; omega
        · rw [List.getElem?_append_right (Nat.le_of_not_lt hk)]
          cases hsub : k - l.length with
          | zero =>
            simp only [List.getElem?_cons_zero, Option.some.injEq]
            constructor
            · intro h; exact Or.inr ⟨by omega, h⟩
            · rintro (⟨h, _⟩ | ⟨_, h⟩); exact absurd h hk; exact h
          | succ m =>
            simp only [List.getElem?_cons_succ, List.getElem?_nil, reduceCtorEq, false_iff]
            rintro (⟨h, _⟩ | ⟨he, _⟩) <;> omega
      rw [snoc_iff] at hi hj
      rcases hi with ⟨hi1, hi2⟩ | ⟨rfl, hi2⟩ <;> rcases hj with ⟨hj1, hj2⟩ | ⟨rfl, hj2⟩
      · exact inv.unique i j by' bx' hi2 hj2
      · exfalso
        have hact : cfg.seqActor by_ bx = cfg.seqActor by' bx' := by injection hj2
        have hc : cfg.cta by_ bx = cfg.cta by' bx' := by injection hact
        have ⟨hby, hbx⟩ := cfg.cta_injective hc
        subst hby; subst hbx
        exact inv.not_ran by_ bx atPC _ (List.mem_of_getElem? hi2) rfl
      · exfalso
        have hact : cfg.seqActor by_ bx = cfg.seqActor by' bx' := by injection hi2
        have hc : cfg.cta by_ bx = cfg.cta by' bx' := by injection hact
        have ⟨hby, hbx⟩ := cfg.cta_injective hc
        subst hby; subst hbx
        exact inv.not_ran by_ bx atPC _ (List.mem_of_getElem? hj2) rfl
      · rfl
    · intro i hi j hj
      rw [hframe _ (fun hw => cfg.aGlobalAddr_not_written i j (seqTileWrites_sub_written cfg by_ bx hw))]
      exact inv.a_const i hi j hj
    · intro i hi j hj
      rw [hframe _ (fun hw => cfg.bGlobalAddr_not_written i j (seqTileWrites_sub_written cfg by_ bx hw))]
      exact inv.b_const i hi j hj
    · intro by' bx' hpc m hm n hn
      dsimp only at hpc ⊢
      by_cases heq : by' = by_ ∧ bx' = bx
      · obtain ⟨rfl, rfl⟩ := heq
        exact seqTileRun_read cfg inv.a_const inv.b_const success hm hn
      · have hne : cfg.seqActor by' bx' ≠ cfg.seqActor by_ bx := fun h => by
          have hc : cfg.cta by' bx' = cfg.cta by_ bx := by injection h
          have ⟨h1, h2⟩ := cfg.cta_injective hc
          exact heq ⟨h1, h2⟩
        rw [Function.update_of_ne hne] at hpc
        rw [hframe _ ?_]
        · exact inv.c_done by' bx' hpc m hm n hn
        · intro hw
          rcases hw with h | h | h | h
          · have hsp := space_of_mem_addrs (mem_cells.1 h)
            simp [GemmConfig.cGlobalAddr, GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] at hsp
          · have hsp := space_of_mem_addrs (mem_cells.1 h)
            simp [GemmConfig.cGlobalAddr, GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion] at hsp
          · have hsp := space_of_mem_addrs (mem_cells.1 h)
            simp [GemmConfig.cGlobalAddr, GemmConfig.cLocalRegion] at hsp
          · have hmem' : cfg.cGlobalAddr (by'.val * cfg.BM + m) (bx'.val * cfg.BN + n) ∈
                (cfg.cTileRegion by' bx').addrs := by
              rw [← cfg.cTileRegion_addrAt]; exact cfg.mem_cTileRegion_addrs.2 ⟨m, n, hm, hn, rfl⟩
            exact heq (cfg.cTileRegion_disjoint hmem' (mem_cells.1 h))
    · intro p hp
      rw [hframe p (fun hw => hp (seqTileWrites_sub_written cfg by_ bx hw))]
      exact inv.frame p hp
  | @fire a h t k _ _ atPC _ _ =>
    by_cases ha : ∃ by_ bx, a = cfg.seqActor by_ bx
    · obtain ⟨by_, bx, rfl⟩ := ha
      rcases inv.shape.pc_cta by_ bx with hp | hp <;> rw [hp] at atPC <;> cases atPC
    · push Not at ha; rw [inv.shape.pc_other a ha] at atPC; cases atPC
  | deliver hout _ _ _ _ _ _ =>
    rw [inv.shape.pending_nil] at hout; simp [List.append_eq_nil_iff] at hout

private theorem seqInv_run {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) {sched : Schedule} {f : Config Unit}
    (hrun : Run (seqGemmLaunch cfg) ((seqGemmLaunch cfg).initial init) sched f) :
    SeqInv cfg A B init f := by
  have go : ∀ {s t : Config Unit} {cs : Schedule},
      SeqInv cfg A B init s → Run (seqGemmLaunch cfg) s cs t → SeqInv cfg A B init t := by
    intro s t cs hs hr
    induction hr with
    | nil => exact hs
    | cons st _ ih => exact ih (seqInv_step cfg hs st)
  exact go (seqInv_init cfg hinit) hrun

/-! ## 5. DRF, No Faults, `Safe`, Liveness (`CanCompleteFromEveryPrefix`, `Completes`), & Postcondition -/

private theorem seqTileWrites_disjoint_reads_writes {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    (hne : by₁ ≠ by₂ ∨ bx₁ ≠ bx₂) {p : Addr}
    (hw : p ∈ seqTileWrites cfg by₁ bx₁) (hrw : p ∈ seqTileReads cfg by₂ bx₂ ∨ p ∈ seqTileWrites cfg by₂ bx₂) :
    False := by
  have hneq : ¬ (by₁ = by₂ ∧ bx₁ = bx₂) := fun ⟨h1, h2⟩ => hne.elim (· h1) (· h2)
  rcases hw with h | h | h | h
  · -- p in A_shared(by1, bx1)
    have hsp1 := space_of_mem_addrs (mem_cells.1 h)
    simp only [GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] at hsp1
    rcases hrw with (⟨ko, _, h2 | h2⟩ | h2 | h2 | h2) | (h2 | h2 | h2 | h2)
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.aTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.bTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · exact hneq (let ⟨h1, h2', _⟩ := cfg.aSharedRegion_disjoint (mem_cells.1 h) (mem_cells.1 h2); ⟨h1, h2'⟩)
    · obtain ⟨_, _, _, _, heq1⟩ := cfg.mem_aSharedRegion_addrs.1 (mem_cells.1 h)
      obtain ⟨_, _, _, _, heq2⟩ := cfg.mem_bSharedRegion_addrs.1 (mem_cells.1 h2)
      rw [heq1, cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at heq2
      have hr := congrArg Addr.region heq2; simp at hr
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cLocalRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · exact hneq (let ⟨h1, h2', _⟩ := cfg.aSharedRegion_disjoint (mem_cells.1 h) (mem_cells.1 h2); ⟨h1, h2'⟩)
    · obtain ⟨_, _, _, _, heq1⟩ := cfg.mem_aSharedRegion_addrs.1 (mem_cells.1 h)
      obtain ⟨_, _, _, _, heq2⟩ := cfg.mem_bSharedRegion_addrs.1 (mem_cells.1 h2)
      rw [heq1, cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at heq2
      have hr := congrArg Addr.region heq2; simp at hr
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cLocalRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
  · -- p in B_shared(by1, bx1)
    have hsp1 := space_of_mem_addrs (mem_cells.1 h)
    simp only [GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion] at hsp1
    rcases hrw with (⟨ko, _, h2 | h2⟩ | h2 | h2 | h2) | (h2 | h2 | h2 | h2)
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.aTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.bTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · obtain ⟨_, _, _, _, heq1⟩ := cfg.mem_bSharedRegion_addrs.1 (mem_cells.1 h)
      obtain ⟨_, _, _, _, heq2⟩ := cfg.mem_aSharedRegion_addrs.1 (mem_cells.1 h2)
      rw [heq1, cfg.bSharedRegion_addrAt, cfg.aSharedRegion_addrAt] at heq2
      have hr := congrArg Addr.region heq2; simp at hr
    · exact hneq (let ⟨h1, h2', _⟩ := cfg.bSharedRegion_disjoint (mem_cells.1 h) (mem_cells.1 h2); ⟨h1, h2'⟩)
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cLocalRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · obtain ⟨_, _, _, _, heq1⟩ := cfg.mem_bSharedRegion_addrs.1 (mem_cells.1 h)
      obtain ⟨_, _, _, _, heq2⟩ := cfg.mem_aSharedRegion_addrs.1 (mem_cells.1 h2)
      rw [heq1, cfg.bSharedRegion_addrAt, cfg.aSharedRegion_addrAt] at heq2
      have hr := congrArg Addr.region heq2; simp at hr
    · exact hneq (let ⟨h1, h2', _⟩ := cfg.bSharedRegion_disjoint (mem_cells.1 h) (mem_cells.1 h2); ⟨h1, h2'⟩)
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cLocalRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
  · -- p in C_local(by1, bx1)
    have hsp1 := space_of_mem_addrs (mem_cells.1 h)
    simp only [GemmConfig.cLocalRegion] at hsp1
    rcases hrw with (⟨ko, _, h2 | h2⟩ | h2 | h2 | h2) | (h2 | h2 | h2 | h2)
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.aTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.bTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · exact hneq (cfg.cLocalRegion_disjoint (mem_cells.1 h) (mem_cells.1 h2))
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · exact hneq (cfg.cLocalRegion_disjoint (mem_cells.1 h) (mem_cells.1 h2))
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cTileRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
  · -- p in C_tile(by1, bx1)
    have hsp1 := space_of_mem_addrs (mem_cells.1 h)
    simp only [GemmConfig.cTileRegion] at hsp1
    rcases hrw with (⟨ko, _, h2 | h2⟩ | h2 | h2 | h2) | (h2 | h2 | h2 | h2)
    · obtain ⟨_, _, _, _, heq1⟩ := cfg.mem_cTileRegion_addrs.1 (mem_cells.1 h)
      obtain ⟨_, _, _, _, heq2⟩ := cfg.mem_aTileRegion_addrs.1 (mem_cells.1 h2)
      rw [heq1, cfg.cTileRegion_addrAt, cfg.aTileRegion_addrAt] at heq2
      have hr := congrArg Addr.region heq2; simp [GemmConfig.cGlobalAddr, GemmConfig.aGlobalAddr] at hr
    · obtain ⟨_, _, _, _, heq1⟩ := cfg.mem_cTileRegion_addrs.1 (mem_cells.1 h)
      obtain ⟨_, _, _, _, heq2⟩ := cfg.mem_bTileRegion_addrs.1 (mem_cells.1 h2)
      rw [heq1, cfg.cTileRegion_addrAt, cfg.bTileRegion_addrAt] at heq2
      have hr := congrArg Addr.region heq2; simp [GemmConfig.cGlobalAddr, GemmConfig.bGlobalAddr] at hr
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cLocalRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · have hsp2 := space_of_mem_addrs (mem_cells.1 h2); simp [GemmConfig.cLocalRegion] at hsp2; rw [hsp1] at hsp2; cases hsp2
    · exact hneq (cfg.cTileRegion_disjoint (mem_cells.1 h) (mem_cells.1 h2))

theorem seqGemmLaunch_drf {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) : DRF (seqGemmLaunch cfg) init := by
  intro sched f hrun ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, haccX, haccY, hwr, _, _⟩
  have inv := seqInv_run cfg hinit hrun
  obtain ⟨by1, bx1, rfl⟩ := inv.shape.hist_shape x (List.mem_of_getElem? hi)
  obtain ⟨by2, bx2, rfl⟩ := inv.shape.hist_shape y (List.mem_of_getElem? hj)
  have hne : by1 ≠ by2 ∨ bx1 ≠ bx2 := by
    by_contra h
    push Not at h
    obtain ⟨rfl, rfl⟩ := h
    have := inv.unique i j by1 bx1 hi hj
    omega
  have hx : (k.writes = Bool.false ∧ p ∈ seqTileReads cfg by1 bx1) ∨
      (k.writes = Bool.true ∧ p ∈ seqTileWrites cfg by1 bx1) := by
    cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at haccX ⊢ <;> exact haccX
  have hy : (k'.writes = Bool.false ∧ p ∈ seqTileReads cfg by2 bx2) ∨
      (k'.writes = Bool.true ∧ p ∈ seqTileWrites cfg by2 bx2) := by
    cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at haccY ⊢ <;> exact haccY
  rcases hwr with hwk | hwk'
  · rcases hx with ⟨hf, _⟩ | ⟨_, hwx⟩
    · rw [hf] at hwk; cases hwk
    · rcases hy with ⟨_, hry⟩ | ⟨_, hwy⟩
      · exact seqTileWrites_disjoint_reads_writes cfg hne hwx (Or.inl hry)
      · exact seqTileWrites_disjoint_reads_writes cfg hne hwx (Or.inr hwy)
  · rcases hy with ⟨hf, _⟩ | ⟨_, hwy⟩
    · rw [hf] at hwk'; cases hwk'
    · have hne' : by2 ≠ by1 ∨ bx2 ≠ bx1 := hne.elim (Or.inl ·.symm) (Or.inr ·.symm)
      rcases hx with ⟨_, hrx⟩ | ⟨_, hwx⟩
      · exact seqTileWrites_disjoint_reads_writes cfg hne' hwy (Or.inl hrx)
      · exact seqTileWrites_disjoint_reads_writes cfg hne' hwy (Or.inr hwx)

private theorem seqTile_accessible (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    {p : Addr} (hp : p ∈ seqTileReads cfg by_ bx ∪ seqTileWrites cfg by_ bx) :
    AccessibleAt (seqGemmLaunch cfg).symm (cfg.seqActor by_ bx) p := by
  have hsp : p.space = .global 0 ∨ p.space = .shared (cfg.cta by_ bx) ∨
      p.space = .fragment (cfg.cta by_ bx) := by
    rcases hp with (⟨_, _, h | h⟩ | h | h | h) | (h | h | h | h)
    · left; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.aTileRegion] using this
    · left; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.bTileRegion] using this
    · right; left; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] using this
    · right; left; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion] using this
    · right; right; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.cLocalRegion] using this
    · right; left; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.aSharedSeqRegion, GemmConfig.aSharedRegion] using this
    · right; left; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.bSharedSeqRegion, GemmConfig.bSharedRegion] using this
    · right; right; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.cLocalRegion] using this
    · left; have := space_of_mem_addrs (mem_cells.1 h); simpa [GemmConfig.cTileRegion] using this
  rcases hsp with h | h | h <;>
    simp [AccessibleAt, Accessible, GemmConfig.seqActor, GemmConfig.cta, Agent.rankOf,
      Agent.cta?, Agent.within, h]

private theorem seqShapeInv_no_inFlight {s : Config Unit} (inv : SeqShapeInv cfg s) (p : Addr) :
    ¬ InFlight s.trace p := by
  have htr : s.trace = [] := by
    unfold Machine.trace
    have : ∀ l : History, (∀ x ∈ l, ∃ by_ bx,
        x = .segment (cfg.seqActor by_ bx) (seqTileReads cfg by_ bx) (seqTileWrites cfg by_ bx)) →
        l.filterMap Occurrence.event? = [] := by
      intro l hl
      induction l with
      | nil => rfl
      | cons hd tl ih =>
        obtain ⟨by1, bx1, rfl⟩ := hl _ List.mem_cons_self
        exact ih (fun z hz => hl z (List.mem_cons_of_mem _ hz))
    exact this s.history inv.hist_shape
  rw [htr]
  rintro ⟨t, hpos, _⟩
  simp [Transfer.pending] at hpos

private theorem seqTile_can_step {s : Config Unit} (inv : SeqShapeInv cfg s)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (hpc : s.pc (cfg.seqActor by_ bx) = some (.ready ())) :
    ∃ next, step (seqGemmLaunch cfg) s (.agent (cfg.seqActor by_ bx)) next := by
  obtain ⟨mem, hmem⟩ := Option.isSome_iff_exists.1 (seqTileRun_isSome cfg by_ bx s.mem)
  refine ⟨_, step.segment (seg := seqTileSegment cfg by_ bx) hpc
    (by simp [seqGemmLaunch, GemmConfig.seqActor]) rfl ?_ hmem⟩
  intro p hp
  exact ⟨seqTile_accessible cfg by_ bx hp, seqShapeInv_no_inFlight cfg inv p⟩

theorem seqGemmLaunch_no_fault {init : DistState} {sched : Schedule} {f : Config Unit}
    (hrun : Run (seqGemmLaunch cfg) ((seqGemmLaunch cfg).initial init) sched f) :
    ¬ Fault (seqGemmLaunch cfg) f := by
  have inv := seqShapeInv_run cfg hrun
  rintro (⟨a, cursor, hpc, hnostep, _⟩ | ⟨o, ho, _⟩)
  · by_cases ha : ∃ by_ bx, a = cfg.seqActor by_ bx
    · obtain ⟨by_, bx, rfl⟩ := ha
      rcases inv.pc_cta by_ bx with hp | hp
      · rw [hp] at hpc; injection hpc with hc; subst hc
        exact hnostep (seqTile_can_step cfg inv by_ bx hp)
      · rw [hp] at hpc; cases hpc
    · push Not at ha; rw [inv.pc_other a ha] at hpc; cases hpc
  · rw [inv.pending_nil] at ho; cases ho

theorem seqGemmLaunch_safe {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) : Safe (seqGemmLaunch cfg) init :=
  ⟨seqGemmLaunch_soundLaunch cfg, seqGemmLaunch_drf cfg hinit,
    fun _ _ hrun => seqGemmLaunch_no_fault cfg hrun⟩

/-- Number of remaining active CTAs in a configuration of `seqGemmLaunch`. -/
private def remainingCtas (s : Config Unit) : Nat :=
  ((List.finRange cfg.numM).flatMap fun by_ =>
    (List.finRange cfg.numN).map fun bx => (by_, bx)).countP
      fun p => decide (s.pc (cfg.seqActor p.1 p.2) ≠ none)

private theorem seqGemmLaunch_canComplete_aux :
    ∀ n (s : Config Unit), SeqShapeInv cfg s → remainingCtas cfg s = n →
      ∃ rest g, Run (seqGemmLaunch cfg) s rest g ∧ Complete g
  | 0, s, inv, hrem => by
    refine ⟨[], s, .nil _, ?_, fun o ho => by rw [inv.pending_nil] at ho; cases ho⟩
    intro a
    by_cases ha : ∃ by_ bx, a = cfg.seqActor by_ bx
    · obtain ⟨by_, bx, rfl⟩ := ha
      unfold remainingCtas at hrem
      rw [List.countP_eq_zero] at hrem
      have hmem : (by_, bx) ∈ (List.finRange cfg.numM).flatMap fun by' =>
          (List.finRange cfg.numN).map fun bx' => (by', bx') :=
        List.mem_flatMap.2 ⟨by_, List.mem_finRange _, List.mem_map.2 ⟨bx, List.mem_finRange _, rfl⟩⟩
      have := hrem (by_, bx) hmem
      simpa using this
    · push Not at ha; exact inv.pc_other a ha
  | n + 1, s, inv, hrem => by
    have hpos : 0 < remainingCtas cfg s := by omega
    unfold remainingCtas at hpos
    obtain ⟨⟨by_, bx⟩, hmem, hne⟩ := List.countP_pos_iff.1 hpos
    have hpc : s.pc (cfg.seqActor by_ bx) = some (.ready ()) := by
      rcases inv.pc_cta by_ bx with h | h
      · exact h
      · simp [h] at hne
    obtain ⟨next, st⟩ := seqTile_can_step cfg inv by_ bx hpc
    have inv' := seqShapeInv_step cfg inv st
    have hpc_upd : next.pc = Function.update s.pc (cfg.seqActor by_ bx) none := by
      cases st with
      | segment _ _ _ _ _ => simp [seqGemmLaunch, GemmConfig.seqActor, Next.cursor]
      | fire atPC _ _ => rw [hpc] at atPC; cases atPC
    have hnodup : ((List.finRange cfg.numM).flatMap fun by' =>
        (List.finRange cfg.numN).map fun bx' => (by', bx')).Nodup := by
      rw [List.nodup_flatMap]
      refine ⟨fun _ _ => (List.nodup_finRange _).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
      exact (List.nodup_finRange _).pairwise_of_forall_ne fun i _ j _ hij x hx hy => by
        obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
        obtain ⟨_, _, heq⟩ := List.mem_map.1 hy
        exact hij (Prod.mk.inj heq).1.symm
    have hdec : remainingCtas cfg next + 1 = remainingCtas cfg s := by
      unfold remainingCtas
      rw [hpc_upd]
      generalize hL : ((List.finRange cfg.numM).flatMap fun by' =>
        (List.finRange cfg.numN).map fun bx' => (by', bx')) = L at hmem hnodup ⊢
      clear hL
      induction L with
      | nil => cases hmem
      | cons hd tl ih =>
        rw [List.nodup_cons] at hnodup
        rcases List.mem_cons.1 hmem with rfl | htl
        · have htl_eq : tl.countP (fun p => decide (Function.update s.pc (cfg.seqActor by_ bx) none (cfg.seqActor p.1 p.2) ≠ none)) =
              tl.countP (fun p => decide (s.pc (cfg.seqActor p.1 p.2) ≠ none)) := by
            apply List.countP_congr
            intro p hp
            have hne' : cfg.seqActor p.1 p.2 ≠ cfg.seqActor by_ bx := fun h => by
              have hc : cfg.cta p.1 p.2 = cfg.cta by_ bx := by injection h
              have ⟨h1, h2⟩ := cfg.cta_injective hc
              exact hnodup.1 (by rcases p with ⟨p1, p2⟩; dsimp at h1 h2; subst h1; subst h2; exact hp)
            simp [Function.update_of_ne hne']
          simp only [List.countP_cons, Function.update_self, ne_eq, not_true_eq_false, decide_false,
            Bool.false_eq_true, ↓reduceIte, hpc, Option.some_ne_none, not_false_eq_true, decide_true,
            htl_eq]
        · have hne' : cfg.seqActor hd.1 hd.2 ≠ cfg.seqActor by_ bx := fun h => by
            have hc : cfg.cta hd.1 hd.2 = cfg.cta by_ bx := by injection h
            have ⟨h1, h2⟩ := cfg.cta_injective hc
            exact hnodup.1 (by rcases hd with ⟨p1, p2⟩; dsimp at h1 h2; subst h1; subst h2; exact htl)
          have hih := ih htl hnodup.2
          simp only [List.countP_cons, Function.update_of_ne hne']
          omega
    obtain ⟨rest, g, hrest, hcomp⟩ := seqGemmLaunch_canComplete_aux n next inv' (by omega)
    exact ⟨.agent (cfg.seqActor by_ bx) :: rest, g, .cons st hrest, hcomp⟩

theorem seqGemmLaunch_canCompleteFromEveryPrefix (init : DistState) :
    CanCompleteFromEveryPrefix (seqGemmLaunch cfg) init := by
  intro sched f hrun
  exact seqGemmLaunch_canComplete_aux cfg (remainingCtas cfg f) f (seqShapeInv_run cfg hrun) rfl

theorem seqGemmLaunch_completes {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) : Completes (seqGemmLaunch cfg) init := by
  obtain ⟨sched, f, hrun, hcomp⟩ :=
    seqGemmLaunch_canCompleteFromEveryPrefix cfg init [] ((seqGemmLaunch cfg).initial init) (.nil _)
  exact ⟨sched, f, hrun, hcomp, seqGemmLaunch_drf cfg hinit sched f hrun⟩

/-- Universal postcondition of `seqGemmLaunch` across every complete schedule:
every `(i, j)` cell of `C` equals `.of .fp16 (some (matmulSpec A B i j))`,
and every cell outside `WrittenByGemm cfg` is unchanged from `init`. -/
theorem seqGemmLaunch_post {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) {sched : Schedule} {final : Config Unit}
    (hrun : Run (seqGemmLaunch cfg) ((seqGemmLaunch cfg).initial init) sched final)
    (hcomp : Complete final) :
    (∀ (i : Fin cfg.M) (j : Fin cfg.N),
      final.mem.cell (cfg.cGlobalAddr i.val j.val) =
        .of .fp16 (some (cfg.matmulSpec A B i.val j.val))) ∧
    (∀ p, ¬ cfg.WrittenByGemm p → final.mem.cell p = init.cell p) := by
  have inv := seqInv_run cfg hinit hrun
  refine ⟨fun i j => ?_, inv.frame⟩
  obtain ⟨by_, bx, m, n, hm, hn, hi, hj⟩ := cfg.decompose_output_idx i j
  rw [← hi, ← hj]
  exact inv.c_done by_ bx (hcomp.1 (cfg.seqActor by_ bx)) m hm n hn

end Sequential
end VeriTile.Bench.Equiv.GemmWarpSpecialized
