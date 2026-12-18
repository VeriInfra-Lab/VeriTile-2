import bench.equiv.gemm_warp_specialized.Spec

/-! # V3.5 (`#253`): Warp-Specialized Barrier-Pipe GEMM Launch (`wsGemmLaunch`) & Value Invariant

Defines the multi-CTA warp-specialized `T.ws` mbarrier-pipe GEMM launch `wsGemmLaunch cfg r`
for **all `num_stages ≥ 1`**, arbitrary `(numM, numN)` CTA grid, arbitrary `numK`, and
arbitrary `(BM, BN, BK)` with `% 2` parity:
- Every synchronization emission and multi-cell TMA transfer is literally produced by signed
  `TileLangSync.underReading r` (`A19`, `Assumption.tilelang_barrier_phase_reading`) from
  `MbarrierRingS2.root9Program.syncSteps`.
- Consumer segments literally use `clearContract`, `tileGemmContract` (`VeriTile.TileLang.Ops.gemmContract`),
  and `copyOutContract` (`VeriTile.TileLang.Ops.copyContract .triv`).

Proves:
- `wsGemmLaunch_soundLaunch : SoundLaunch (wsGemmLaunch cfg r)`,
- the full per-CTA ring + memory-value + history-ordering invariant `WsInv`,
- `wsGemmLaunch_post`: every complete schedule from `ValidGemmInit cfg A B init` produces exact
  `matmulSpec A B` on every `(i, j)` of `C` and preserves every cell outside `WrittenByGemm`,
- `wsGemmLaunch_simulates_mbarrierRing`: every CTA's execution simulates `#1298`
  `MbarrierRing.barrierPipe cfg.stages cfg.stages_pos cfg.numK .lowBit`. -/

namespace VeriTile.Bench.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Dist.MbarrierRing (uses uses_slot uses_succ uses_mono slot_add_div xor_one_mod_two)
open VeriTile.Dist.MbarrierRingS2 (emptySegment emptySegment_sound)
open VeriTile.Triton (BlockState MemCell TileDType FloatDType RoundingModel)
open VeriTile.TileLang.Expr
open VeriTile.TileLang.Ops

/-- Dummy `DistState` used solely as argument to state-independent `.writes` footprints. -/
def wsDummyState : DistState where
  numRanks := 0
  cell _ := .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 0⟩

/-- Single-emission `FireGroup` inversion helper. -/
theorem fireGroup_singleton {P : Type} {l : Launch P} {a : Agent} {s final : Machine}
    {h : Emission} {values : List (Option MemCell)}
    (fg : FireGroup l a s [h] final values) :
    ∃ mem pending v,
      Fire l s h mem pending v ∧
      final = ⟨mem, s.history ++ [.issued a h], pending⟩ ∧
      values = [v] := by
  cases fg with
  | cons _ _ _ hf rest =>
    cases rest with
    | nil => exact ⟨_, _, _, hf, rfl, rfl⟩

/-- Injectivity for `Agent.group (cfg.cta by_ bx) g` (covers both `prodActor` and `consActor`). -/
theorem group_cta_inj {cfg : GemmConfig} {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    {g₁ g₂ : Nat}
    (h : Agent.group (cfg.cta by₁ bx₁) g₁ = Agent.group (cfg.cta by₂ bx₂) g₂) :
    by₁ = by₂ ∧ bx₁ = bx₂ := by
  injection h with hc _; exact cfg.cta_injective hc

/-- Fast inversion of `Fire` for wait emissions (avoids unfolding `TileLangSync.underReading`). -/
theorem ws_fire_wait_inv {P : Type} {l : Launch P} {s : Machine} {em : Emission}
    {mem : DistState} {pending : List Outstanding} {v : Option MemCell}
    {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode}
    (hf : Fire l s em mem pending v) (hev : em.event = .wait c cmp n m) :
    mem = s.mem ∧ pending = s.pending ∧
      ∃ old, s.count? l.initialCount c = some old ∧ cmp.holds old n := by
  cases hf with
  | wait _ _ _ _ _ old hrd hen =>
    injection hev with hc hcmp hn _; subst hc; subst hcmp; subst hn
    exact ⟨rfl, rfl, old, hrd, hen⟩
  | _ => cases hev

/-- Fast inversion of `Fire` for word-add bump emissions (`.noValue`). -/
theorem ws_fire_bump_word_add_inv {P : Type} {l : Launch P} {s : Machine} {em : Emission}
    {mem : DistState} {pending : List Outstanding} {v : Option MemCell}
    {p : Addr} {n : Nat} {m : Mode}
    (hf : Fire l s em mem pending v)
    (hev : em.event = .bump ⟨.word p, .add, n, m⟩) (hval : em.data = .noValue) :
    pending = s.pending ∧
      ∃ old, s.count? l.initialCount (.word p) = some old ∧
        mem = l.cells.put s.mem p (.of .nat (old + n)) := by
  cases hf with
  | bump _ b old hrd =>
    injection hev with hb; subst hb
    exact ⟨rfl, old, hrd rfl, rfl⟩
  | discardAdd _ _ _ _ _ _ => cases hval
  | _ => cases hev

/-- Fast inversion of `Fire` for transfer initiation emissions. -/
theorem ws_fire_initiate_inv {P : Type} {l : Launch P} {s : Machine} {em : Emission}
    {mem : DistState} {pending : List Outstanding} {v : Option MemCell}
    {tr : Transfer}
    (hf : Fire l s em mem pending v) (hev : em.event = .initiate tr) :
    mem = s.mem ∧
      pending = ⟨em.actor, tr, s.history.length,
        if tr.nbi then none else some (tr.src.map s.mem.cell)⟩ :: s.pending := by
  cases hf with
  | initiate _ _ _ =>
    injection hev with ht; subst ht
    exact ⟨rfl, rfl⟩
  | _ => cases hev

theorem lt_length_of_getElem?_eq_some {α : Type} {l : List α} {i : Nat} {x : α}
    (h : l[i]? = some x) : i < l.length :=
  (List.getElem?_eq_some_iff.mp h).1

theorem getElem?_snoc_lt {α : Type} {l : List α} {x : α} {i : Nat} (hi : i < l.length) :
    (l ++ [x])[i]? = l[i]? :=
  List.getElem?_append_left hi

theorem getElem?_snoc_self {α : Type} (l : List α) (x : α) :
    (l ++ [x])[l.length]? = some x := by
  rw [List.getElem?_append_right (Nat.le_refl _)]; simp

theorem getElem?_snoc_iff {α : Type} {l : List α} {x y : α} {i : Nat} :
    (l ++ [x])[i]? = some y ↔ (i < l.length ∧ l[i]? = some y) ∨ (i = l.length ∧ x = y) := by
  by_cases hi : i < l.length
  · rw [List.getElem?_append_left hi]; constructor
    · intro h; exact Or.inl ⟨hi, h⟩
    · rintro (⟨_, h⟩ | ⟨he, _⟩); exact h; omega
  · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)]
    cases hsub : i - l.length with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq]
      constructor
      · intro h; exact Or.inr ⟨by omega, h⟩
      · rintro (⟨h, _⟩ | ⟨_, h⟩); exact absurd h hi; exact h
    | succ m =>
      simp only [List.getElem?_cons_succ, List.getElem?_nil, reduceCtorEq, false_iff]
      rintro (⟨h, _⟩ | ⟨he, _⟩) <;> omega

theorem take_snoc_of_le {α : Type} {l : List α} {x : α} {n : Nat} (hn : n ≤ l.length) :
    (l ++ [x]).take n = l.take n := by
  rw [List.take_append_of_le_length hn]

theorem countP_take_mono {α : Type} (p : α → Bool) (l : List α) {i j : Nat} (hij : i ≤ j) :
    (l.take i).countP p ≤ (l.take j).countP p := by
  have hsplit : l.take j = l.take i ++ (l.drop i).take (j - i) := by
    rw [← List.take_add, Nat.add_sub_cancel' hij]
  rw [hsplit, List.countP_append]; omega

namespace WarpSpecialized

/-! ## 1. `WsPC`, `clearThenStoreSegment`, and `wsGemmLaunch` -/

/-- Program counter for producer (`T.ws(1)`) and consumer (`T.ws(0)`) warpgroups. -/
inductive WsPC where
  | prodWait (ko : Nat)
  | prodIssueA (ko : Nat)
  | prodIssueB (ko : Nat)
  | prodArrive (ko : Nat)
  | consWait (ko : Nat)
  | consGemm (ko : Nat)
  deriving DecidableEq, Repr

/-- Composed `T.clear(C_local)` followed by `T.copy(C_local, C tile)` for the degenerate
`numK = 0` case (zero K-tiles). -/
noncomputable def clearThenStoreRun (cfg : GemmConfig) (agent : Agent)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (σ : DistState) : Option DistState :=
  ((cfg.clearContract agent by_ bx).run σ).bind fun σ₀ =>
  (cfg.copyOutContract agent by_ bx).run σ₀

def clearThenStoreReads (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Set Addr :=
  (cfg.cLocalRegion by_ bx).cells

def clearThenStoreWrites (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Set Addr :=
  (cfg.cLocalRegion by_ bx).cells ∪ (cfg.cTileRegion by_ bx).cells

noncomputable def clearThenStoreSegment (cfg : GemmConfig) (agent : Agent)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Segment where
  agent := agent
  run := clearThenStoreRun cfg agent by_ bx
  reads _ := clearThenStoreReads cfg by_ bx
  writes _ := clearThenStoreWrites cfg by_ bx

private theorem state_ext_ws {σ τ : DistState} (hn : σ.numRanks = τ.numRanks)
    (hc : σ.cell = τ.cell) (hx : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ; simp only at hn hc hx; subst hn hc hx; rfl

private theorem setView_setView_group (s : DistState) (c : Cta) (g : Nat) (b₁ b₂ : BlockState) :
    (s.setView (.group c g) b₁).setView (.group c g) b₂ = s.setView (.group c g) b₂ := by
  apply state_ext_ws
  · rfl
  · funext p
    simp only [DistState.setView]
    by_cases hp : ViewName.Visible (.group c g) p
    · rw [DistState.cell_setSubView_of_visible _ rfl _ _ hp,
          DistState.cell_setSubView_of_visible _ rfl _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
          DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
          DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
  · funext a'
    simp only [DistState.setView]
    by_cases ha : a' = .group c g
    · subst ha
      have h1 := DistState.subView_setSubView (s.setSubView (.group c g) b₁) (a := .group c g) rfl b₂
      have h2 := DistState.subView_setSubView s (a := .group c g) rfl b₁
      have h3 := DistState.subView_setSubView s (a := .group c g) rfl b₂
      have hsub : ∀ σ : DistState,
          (σ.subView (.group c g)).regs = (σ.context (.group c g)).regs ∧
          (σ.subView (.group c g)).undef = (σ.context (.group c g)).undef ∧
          (σ.subView (.group c g)).numPids = (σ.context (.group c g)).numPids :=
        fun _ => ⟨rfl, rfl, rfl⟩
      have hr : (((s.setSubView (.group c g) b₁).setSubView (.group c g) b₂).context (.group c g)).regs =
          ((s.setSubView (.group c g) b₂).context (.group c g)).regs := by
        rw [← (hsub _).1, ← (hsub _).1, h1, h3]
      have hu : (((s.setSubView (.group c g) b₁).setSubView (.group c g) b₂).context (.group c g)).undef =
          ((s.setSubView (.group c g) b₂).context (.group c g)).undef := by
        rw [← (hsub _).2.1, ← (hsub _).2.1, h1, h3]; dsimp only
        rw [← (hsub _).2.1, h2]
      have hn : (((s.setSubView (.group c g) b₁).setSubView (.group c g) b₂).context (.group c g)).numPids =
          ((s.setSubView (.group c g) b₂).context (.group c g)).numPids := by
        rw [← (hsub _).2.2, ← (hsub _).2.2, h1, h3]; dsimp only
        rw [← (hsub _).2.2, h2]
      cases hL : ((s.setSubView (.group c g) b₁).setSubView (.group c g) b₂).context (.group c g)
      cases hR : (s.setSubView (.group c g) b₂).context (.group c g)
      rw [hL, hR] at hr hu hn; simp only at hr hu hn; subst hr hu hn; rfl
    · rw [DistState.context_setSubView_ne _ ha,
          DistState.context_setSubView_ne _ ha,
          DistState.context_setSubView_ne _ ha]

private theorem clearThenStoreSegment_sound (cfg : GemmConfig)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (clearThenStoreSegment cfg (cfg.consActor by_ bx) by_ bx).FootprintSound := by
  constructor
  · intro σ σ' h p hp
    unfold clearThenStoreSegment clearThenStoreRun at h
    simp only [Option.bind_eq_some_iff] at h
    obtain ⟨σ₀, h0, h1⟩ := h
    have f0 := (cfg.clearContract_sound _ _ _).frame h0
      (fun hw => hp (Or.inl (cfg.clearContract_writes_subset _ _ _ _ hw)))
    have f1 := (copyContract_sound .triv _ _ _).frame h1
      (fun hw => hp (Or.inr (copyContract_writes_subset .triv _ _ _ _ hw)))
    exact f1.trans f0
  · intro σ σ' h
    unfold clearThenStoreSegment clearThenStoreRun at h
    simp only [Option.bind_eq_some_iff] at h
    obtain ⟨σ₀, h0, h1⟩ := h
    obtain ⟨⟨b0, hb0⟩, ho0⟩ := (cfg.clearContract_sound _ _ _).confined _ _ h0
    obtain ⟨⟨b1, hb1⟩, ho1⟩ := (copyContract_sound .triv _ _ _).confined _ _ h1
    refine ⟨⟨b1, ?_⟩, fun a' h1' h2' => by
      have s0 := ho0 a' h1' h2'; have s1 := ho1 a' h1' h2'
      unfold DistState.SameLocal at *; rw [← s1, ← s0]⟩
    rw [hb1, hb0]
    exact setView_setView_group σ (cfg.cta by_ bx) 0 b0 b1
  · intro σ₁ σ₂ hag hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    unfold clearThenStoreSegment clearThenStoreRun at hrun ⊢
    simp only [Option.bind_eq_some_iff] at hrun ⊢
    obtain ⟨c₁, hc1, o₁⟩ := hrun
    have s0 := (cfg.clearContract_sound (cfg.consActor by_ bx) by_ bx).reads_determine _ _
      (fun _ hp => False.elim hp) hloc
    obtain ⟨c₂, hc2, hwc, hlc⟩ := s0.2.2 c₁ hc1
    have hAg0 : ∀ p ∈ (cfg.cLocalRegion by_ bx).cells, c₁.cell p = c₂.cell p := by
      intro p hp
      by_cases hw : p ∈ (cfg.clearContract (cfg.consActor by_ bx) by_ bx).writes σ₁
      · exact hwc p hw
      · have hw2 : p ∉ (cfg.clearContract (cfg.consActor by_ bx) by_ bx).writes σ₂ := by
          change p ∉ (cfg.clearContract (cfg.consActor by_ bx) by_ bx).segment.writes σ₂
          rw [s0.2.1]; exact hw
        rw [(cfg.clearContract_sound _ _ _).frame hc1 hw,
            (cfg.clearContract_sound _ _ _).frame hc2 hw2]
        exact hag p hp
    have s1 := (copyContract_sound .triv (cfg.consActor by_ bx)
      (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx)).reads_determine _ _ hAg0 hlc
    obtain ⟨σ₂', ho2, hwo, hlo⟩ := s1.2.2 σ₁' o₁
    refine ⟨σ₂', ⟨c₂, hc2, ho2⟩, ?_, hlo⟩
    intro p hp
    by_cases hw : p ∈ (cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).writes c₁
    · exact hwo p hw
    · have hw2 : p ∉ (cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).writes c₂ := by
        change p ∉ (copyContract .triv (cfg.consActor by_ bx) (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx)).segment.writes c₂
        rw [s1.2.1]; exact hw
      rw [(copyContract_sound .triv _ _ _).frame o₁ hw,
          (copyContract_sound .triv _ _ _).frame ho2 hw2]
      rcases hp with h | h
      · exact hAg0 p h
      · exfalso
        rw [mem_cells] at h
        obtain ⟨m, n, hm, hn, rfl⟩ := cfg.mem_cTileRegion_addrs.1 h
        have hb : inBounds [m, n] (cfg.cTileRegion by_ bx).extents = Bool.true := by
          simp [GemmConfig.cTileRegion, Region.extents, inBounds, hm, hn]
        obtain ⟨hsq, hexp⟩ := squeezeIdx_spec hb
        apply hw
        refine List.mem_map.2 ⟨squeezeIdx (cfg.cTileRegion by_ bx).extents [m, n],
          mem_indices.2 hsq, ?_⟩
        rw [hexp]

theorem clearThenStoreRun_isSome (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (σ : DistState) : (clearThenStoreRun cfg (cfg.consActor by_ bx) by_ bx σ).isSome := by
  obtain ⟨σ₀, h0⟩ := Option.isSome_iff_exists.1
    (cfg.clearContract_run_isSome (agent := cfg.consActor by_ bx) rfl σ)
  have h1 : ((cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).run σ₀).isSome := by
    unfold GemmConfig.copyOutContract
    rw [copyContract_run_isSome]; exact cfg.copyOutContract_admits rfl
  obtain ⟨σ₁, h1'⟩ := Option.isSome_iff_exists.1 h1
  have : clearThenStoreRun cfg (cfg.consActor by_ bx) by_ bx σ = some σ₁ := by
    simp [clearThenStoreRun, h0, h1']
  rw [this]; rfl

theorem clearThenStoreRun_read (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    {σ σ' : DistState} (h : clearThenStoreRun cfg (cfg.consActor by_ bx) by_ bx σ = some σ')
    {m n : Nat} (hm : m < cfg.BM) (hn : n < cfg.BN) :
    σ'.cell (cfg.cGlobalAddr (by_.val * cfg.BM + m) (bx.val * cfg.BN + n)) =
      .of .fp16 (some 0) := by
  unfold clearThenStoreRun at h
  simp only [Option.bind_eq_some_iff] at h
  obtain ⟨σ₀, h0, h1⟩ := h
  have hC0 := cfg.clearContract_read h0 hm hn
  have hselS : (cfg.cLocalRegion by_ bx).select ([m, n].map fun i => .point (Int.ofNat i)) =
      .ok { cfg.cLocalRegion by_ bx with base := (cfg.cLocalRegion by_ bx).addrAt [m, n], axes := [] } :=
    select_points.2 ⟨by simp [GemmConfig.cLocalRegion, Region.extents, denseAxes, inBounds, hm, hn], rfl⟩
  have hselD : (cfg.cTileRegion by_ bx).select ([m, n].map fun i => .point (Int.ofNat i)) =
      .ok { cfg.cTileRegion by_ bx with base := (cfg.cTileRegion by_ bx).addrAt [m, n], axes := [] } :=
    select_points.2 ⟨by simp [GemmConfig.cTileRegion, Region.extents, inBounds, hm, hn], rfl⟩
  have hrd := copyContract_read_store .triv (cfg.consActor by_ bx)
    (sf := .fp32) (df := .fp16) rfl rfl rfl h1 hselS hselD
  dsimp only at hrd
  rw [← cfg.cTileRegion_addrAt, hrd, hC0]
  simp [accumCell, readFloat, floatCell, RoundingModel.triv, MemCell.readAs, MemCell.of,
    FloatDType.toWithBot]

/-- Producer warpgroup program (`T.ws(1)`) for CTA `(by_, bx)`. -/
def wsProdProgram (cfg : GemmConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : AgentProgram WsPC where
  segment _ := emptySegment (cfg.prodActor by_ bx)
  next pc _ :=
    match pc with
    | .prodWait ko =>
      if ko < cfg.numK then
        .emitGroup (cfg.prodEmptyWaitEmission r by_ bx ko) [] (fun _ => .prodIssueA ko)
      else .finish
    | .prodIssueA ko =>
      .emitGroup (cfg.prodTmaAEmission r by_ bx ko) [] (fun _ => .prodIssueB ko)
    | .prodIssueB ko =>
      .emitGroup (cfg.prodTmaBEmission r by_ bx ko) [] (fun _ => .prodArrive ko)
    | .prodArrive ko =>
      .emitGroup (cfg.prodFullArriveEmission r by_ bx ko) [] (fun _ => .prodWait (ko + 1))
    | _ => .finish

/-- Consumer warpgroup program (`T.ws(0)`) for CTA `(by_, bx)`:
- `consWait 0`: runs `T.clear(C_local)` (or `clearThenStore` if `numK = 0`), then `fullWait 0`,
- `consGemm ko`: runs `T.gemm(A_shared[ko % stages], B_shared[ko % stages], C_local)`, then `emptyArrive ko`,
- `consWait (ko + 1)` (`ko + 1 < numK`): empty segment, then `fullWait (ko + 1)`,
- `consWait numK` (`numK > 0`): runs `T.copy(C_local, C tile)`, then finishes. -/
noncomputable def wsConsProgram (cfg : GemmConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : AgentProgram WsPC where
  segment
    | .consWait ko =>
      if ko = 0 then
        if cfg.numK = 0 then clearThenStoreSegment cfg (cfg.consActor by_ bx) by_ bx
        else (cfg.clearContract (cfg.consActor by_ bx) by_ bx).segment
      else if ko < cfg.numK then emptySegment (cfg.consActor by_ bx)
      else (cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).segment
    | .consGemm ko =>
      (cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx (cfg.slot ko)).segment
    | _ => emptySegment (cfg.consActor by_ bx)
  next pc _ :=
    match pc with
    | .consWait ko =>
      if ko < cfg.numK then
        .emitGroup (cfg.consFullWaitEmission r by_ bx ko) [] (fun _ => .consGemm ko)
      else .finish
    | .consGemm ko =>
      .emitGroup (cfg.consEmptyArriveEmission r by_ bx ko) [] (fun _ => .consWait (ko + 1))
    | _ => .finish

/-- Multi-CTA warp-specialized barrier-pipe TileLang GEMM S4 `Launch` (`% 2` parity,
all `stages ≥ 1`, signed S2 `TileLangSync.underReading r`, actual `gemmContract`/`copyContract`). -/
noncomputable def wsGemmLaunch (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading) : Launch WsPC where
  program a :=
    match a with
    | .group c 1 =>
      match cfg.findCta c with
      | some (by_, bx) => wsProdProgram cfg r by_ bx
      | none => ⟨fun _ => emptySegment a, fun _ _ => .finish⟩
    | .group c 0 =>
      match cfg.findCta c with
      | some (by_, bx) => wsConsProgram cfg r by_ bx
      | none => ⟨fun _ => emptySegment a, fun _ _ => .finish⟩
    | _ => ⟨fun _ => emptySegment a, fun _ _ => .finish⟩
  start a :=
    match a with
    | .group c 1 =>
      match cfg.findCta c with
      | some _ => some (.prodWait 0)
      | none => none
    | .group c 0 =>
      match cfg.findCta c with
      | some _ => some (.consWait 0)
      | none => none
    | _ => none
  symm _ := Bool.false
  reach := .ownRank
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := cfg.cells

/-! ## 2. `SoundLaunch` for `wsGemmLaunch` (arbitrary initial state `init`) -/

/-- Structural occurrence shape for `wsGemmLaunch` (independent of `ValidGemmInit`). -/
def WsBasicOcc (cfg : GemmConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (x : Occurrence) : Prop :=
  (∃ by_ bx, x = .segment (cfg.prodActor by_ bx) ∅ ∅) ∨
  (∃ by_ bx rSet wSet, x = .segment (cfg.consActor by_ bx) rSet wSet) ∨
  (∃ by_ bx ko, ko < cfg.numK ∧
    (x = .issued (cfg.prodActor by_ bx) (cfg.prodEmptyWaitEmission r by_ bx ko) ∨
     x = .issued (cfg.prodActor by_ bx) (cfg.prodTmaAEmission r by_ bx ko) ∨
     x = .issued (cfg.prodActor by_ bx) (cfg.prodTmaBEmission r by_ bx ko) ∨
     x = .issued (cfg.prodActor by_ bx) (cfg.prodFullArriveEmission r by_ bx ko))) ∨
  (∃ by_ bx ko, ko < cfg.numK ∧
    (x = .issued (cfg.consActor by_ bx) (cfg.consFullWaitEmission r by_ bx ko) ∨
     x = .issued (cfg.consActor by_ bx) (cfg.consEmptyArriveEmission r by_ bx ko))) ∨
  (∃ by_ bx ko st, ko < cfg.numK ∧
    (x = .delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st ∨
     x = .delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st))

/-- Cursor shape for `wsGemmLaunch` (independent of `ValidGemmInit`). -/
def WsCursorShape (cfg : GemmConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (s : Config WsPC) : Prop :=
  (∀ a, (∀ by_ bx, a ≠ cfg.prodActor by_ bx ∧ a ≠ cfg.consActor by_ bx) → s.pc a = none) ∧
  (∀ by_ bx,
    match s.pc (cfg.prodActor by_ bx) with
    | none => True
    | some (.ready (.prodWait ko)) => ko ≤ cfg.numK
    | some (.ready (.prodIssueA ko)) => ko < cfg.numK
    | some (.ready (.prodIssueB ko)) => ko < cfg.numK
    | some (.ready (.prodArrive ko)) => ko < cfg.numK
    | some (.waiting h t cont) =>
      t = [] ∧
      ((∃ ko < cfg.numK, h = cfg.prodEmptyWaitEmission r by_ bx ko ∧ cont = fun _ => .prodIssueA ko) ∨
       (∃ ko < cfg.numK, h = cfg.prodTmaAEmission r by_ bx ko ∧ cont = fun _ => .prodIssueB ko) ∨
       (∃ ko < cfg.numK, h = cfg.prodTmaBEmission r by_ bx ko ∧ cont = fun _ => .prodArrive ko) ∨
       (∃ ko < cfg.numK, h = cfg.prodFullArriveEmission r by_ bx ko ∧ cont = fun _ => .prodWait (ko + 1)))
    | _ => False) ∧
  (∀ by_ bx,
    match s.pc (cfg.consActor by_ bx) with
    | none => True
    | some (.ready (.consWait ko)) => ko ≤ cfg.numK
    | some (.ready (.consGemm ko)) => ko < cfg.numK
    | some (.waiting h t cont) =>
      t = [] ∧
      ((∃ ko < cfg.numK, h = cfg.consFullWaitEmission r by_ bx ko ∧ cont = fun _ => .consGemm ko) ∨
       (∃ ko < cfg.numK, h = cfg.consEmptyArriveEmission r by_ bx ko ∧ cont = fun _ => .consWait (ko + 1)))
    | _ => False)

structure WsBasicInv (cfg : GemmConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (s : Config WsPC) : Prop where
  cursor : WsCursorShape cfg r s
  hist : ∀ x ∈ s.history, WsBasicOcc cfg r x
  pend : ∀ o ∈ s.pending, ∃ by_ bx ko, ko < cfg.numK ∧
    o.owner = cfg.prodActor by_ bx ∧
    (o.transfer = cfg.tmaATransfer by_ bx ko ∨ o.transfer = cfg.tmaBTransfer by_ bx ko) ∧
    o.values = none

theorem wsBasicInv_init (cfg : GemmConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (init : DistState) : WsBasicInv cfg r ((wsGemmLaunch cfg r).initial init) := by
  refine ⟨⟨?_, ?_, ?_⟩, fun _ h => by simp [Launch.initial] at h, fun _ h => by simp [Launch.initial] at h⟩
  · intro a ha
    cases a with
    | group c g =>
      cases g with
      | zero =>
        simp only [Launch.initial, wsGemmLaunch]
        cases h : cfg.findCta c with
        | none => rfl
        | some p =>
          have hc := cfg.findCta_eq_some_iff.1 h
          exact absurd (by rw [hc]; rfl) (ha p.1 p.2).2
      | succ g' =>
        cases g' with
        | zero =>
          simp only [Launch.initial, wsGemmLaunch]
          cases h : cfg.findCta c with
          | none => rfl
          | some p =>
            have hc := cfg.findCta_eq_some_iff.1 h
            exact absurd (by rw [hc]; rfl) (ha p.1 p.2).1
        | succ _ => simp [Launch.initial, wsGemmLaunch]
    | _ => simp [Launch.initial, wsGemmLaunch]
  · intro by_ bx
    simp [Launch.initial, wsGemmLaunch, GemmConfig.prodActor]
  · intro by_ bx
    simp [Launch.initial, wsGemmLaunch, GemmConfig.consActor]

theorem wsBasicInv_step {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s t : Config WsPC} {ch : Choice}
    (inv : WsBasicInv cfg r s) (st : step (wsGemmLaunch cfg r) s ch t) :
    WsBasicInv cfg r t := by
  cases st with
  | @segment a pc seg mem atPC code owner _ _ =>
    have ha : (∃ by_ bx, a = cfg.prodActor by_ bx) ∨ (∃ by_ bx, a = cfg.consActor by_ bx) := by
      by_contra h
      push Not at h
      rw [inv.cursor.1 a (fun by_ bx => ⟨h.1 by_ bx, h.2 by_ bx⟩)] at atPC; cases atPC
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · have hcur := inv.cursor.2.1 by_ bx
      rw [atPC] at hcur
      have hseg : seg = emptySegment (cfg.prodActor by_ bx) := by
        simpa [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram] using code
      refine ⟨⟨?_, ?_, ?_⟩, ?_, inv.pend⟩
      · intro a' ha'; dsimp only; rw [Function.update_of_ne (ha' by_ bx).1]; exact inv.cursor.1 a' ha'
      · intro by' bx'
        dsimp only
        by_cases heq : cfg.prodActor by' bx' = cfg.prodActor by_ bx
        · have hc : cfg.cta by' bx' = cfg.cta by_ bx := by injection heq
          obtain ⟨rfl, rfl⟩ := cfg.cta_injective hc
          rw [Function.update_self]
          cases pc with
          | prodWait ko =>
            simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram]
            split_ifs with hlt
            · exact ⟨rfl, Or.inl ⟨ko, hlt, rfl, rfl⟩⟩
            · trivial
          | prodIssueA ko =>
            simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram, Next.cursor]
            exact ⟨trivial, Or.inr (Or.inl ⟨ko, hcur, rfl, rfl⟩)⟩
          | prodIssueB ko =>
            simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram, Next.cursor]
            exact ⟨trivial, Or.inr (Or.inr (Or.inl ⟨ko, hcur, rfl, rfl⟩))⟩
          | prodArrive ko =>
            simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram, Next.cursor]
            exact ⟨trivial, Or.inr (Or.inr (Or.inr ⟨ko, hcur, rfl, rfl⟩))⟩
          | consWait _ => exact False.elim hcur
          | consGemm _ => exact False.elim hcur
        · rw [Function.update_of_ne heq]; exact inv.cursor.2.1 by' bx'
      · intro by' bx'
        dsimp only
        rw [Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm]
        exact inv.cursor.2.2 by' bx'
      · intro x hx
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.hist x hx
        · exact Or.inl ⟨by_, bx, by rw [hseg]; rfl⟩
    · have hcur := inv.cursor.2.2 by_ bx
      rw [atPC] at hcur
      refine ⟨⟨?_, ?_, ?_⟩, ?_, inv.pend⟩
      · intro a' ha'; dsimp only; rw [Function.update_of_ne (ha' by_ bx).2]; exact inv.cursor.1 a' ha'
      · intro by' bx'
        dsimp only
        rw [Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx)]
        exact inv.cursor.2.1 by' bx'
      · intro by' bx'
        dsimp only
        by_cases heq : cfg.consActor by' bx' = cfg.consActor by_ bx
        · have hc : cfg.cta by' bx' = cfg.cta by_ bx := by injection heq
          obtain ⟨rfl, rfl⟩ := cfg.cta_injective hc
          rw [Function.update_self]
          cases pc with
          | consWait ko =>
            simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram]
            split_ifs with hlt
            · exact ⟨rfl, Or.inl ⟨ko, hlt, rfl, rfl⟩⟩
            · trivial
          | consGemm ko =>
            simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram, Next.cursor]
            exact ⟨trivial, Or.inr ⟨ko, hcur, rfl, rfl⟩⟩
          | _ => exact False.elim hcur
        · rw [Function.update_of_ne heq]; exact inv.cursor.2.2 by' bx'
      · intro x hx
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.hist x hx
        · exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
  | @fire a h tl cont final vals atPC _ events =>
    have ha : (∃ by_ bx, a = cfg.prodActor by_ bx) ∨ (∃ by_ bx, a = cfg.consActor by_ bx) := by
      by_contra h'
      push Not at h'
      rw [inv.cursor.1 a (fun by_ bx => ⟨h'.1 by_ bx, h'.2 by_ bx⟩)] at atPC; cases atPC
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · have hcur := inv.cursor.2.1 by_ bx
      rw [atPC] at hcur
      obtain ⟨rfl, hcases⟩ := hcur
      obtain ⟨_, _, _, hfire, hfin, _⟩ := fireGroup_singleton events
      rw [hfin]
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · intro a' ha'; dsimp only; rw [Function.update_of_ne (ha' by_ bx).1]; exact inv.cursor.1 a' ha'
      · intro by' bx'
        dsimp only
        by_cases heq : cfg.prodActor by' bx' = cfg.prodActor by_ bx
        · rw [heq, Function.update_self]
          rcases hcases with ⟨ko, hlt, _, rfl⟩ | ⟨ko, hlt, _, rfl⟩ | ⟨ko, hlt, _, rfl⟩ | ⟨ko, hlt, _, rfl⟩
          · exact hlt
          · exact hlt
          · exact hlt
          · exact hlt
        · rw [Function.update_of_ne heq]; exact inv.cursor.2.1 by' bx'
      · intro by' bx'
        dsimp only
        rw [Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm]
        exact inv.cursor.2.2 by' bx'
      · intro x hx
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.hist x hx
        · rcases hcases with ⟨ko, hlt, rfl, _⟩ | ⟨ko, hlt, rfl, _⟩ | ⟨ko, hlt, rfl, _⟩ | ⟨ko, hlt, rfl, _⟩
          · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inl rfl⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inr (Or.inl rfl)⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inr (Or.inr (Or.inl rfl))⟩))
          · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inr (Or.inr (Or.inr rfl))⟩))
      · intro o ho
        dsimp only at ho
        rcases hcases with ⟨ko, hlt, rfl, _⟩ | ⟨ko, hlt, rfl, _⟩ | ⟨ko, hlt, rfl, _⟩ | ⟨ko, hlt, rfl, _⟩
        · obtain ⟨_, hp, _⟩ := ws_fire_wait_inv hfire (cfg.prodEmptyWaitEmission_event r by_ bx ko)
          rw [hp] at ho; exact inv.pend o ho
        · obtain ⟨_, hp⟩ := ws_fire_initiate_inv hfire (cfg.prodTmaAEmission_event r by_ bx ko)
          rw [hp] at ho
          rcases List.mem_cons.1 ho with rfl | ho'
          · exact ⟨by_, bx, ko, hlt, rfl, Or.inl rfl, by simp [GemmConfig.tmaATransfer]⟩
          · exact inv.pend o ho'
        · obtain ⟨_, hp⟩ := ws_fire_initiate_inv hfire (cfg.prodTmaBEmission_event r by_ bx ko)
          rw [hp] at ho
          rcases List.mem_cons.1 ho with rfl | ho'
          · exact ⟨by_, bx, ko, hlt, rfl, Or.inr rfl, by simp [GemmConfig.tmaBTransfer]⟩
          · exact inv.pend o ho'
        · obtain ⟨hp, _⟩ := ws_fire_bump_word_add_inv hfire (cfg.prodFullArriveEmission_event r by_ bx ko) rfl
          rw [hp] at ho; exact inv.pend o ho
    · have hcur := inv.cursor.2.2 by_ bx
      rw [atPC] at hcur
      obtain ⟨rfl, hcases⟩ := hcur
      obtain ⟨_, _, _, hfire, hfin, _⟩ := fireGroup_singleton events
      rw [hfin]
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · intro a' ha'; dsimp only; rw [Function.update_of_ne (ha' by_ bx).2]; exact inv.cursor.1 a' ha'
      · intro by' bx'
        dsimp only
        rw [Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx)]
        exact inv.cursor.2.1 by' bx'
      · intro by' bx'
        dsimp only
        by_cases heq : cfg.consActor by' bx' = cfg.consActor by_ bx
        · rw [heq, Function.update_self]
          rcases hcases with ⟨ko, hlt, _, rfl⟩ | ⟨ko, hlt, _, rfl⟩
          · exact hlt
          · exact hlt
        · rw [Function.update_of_ne heq]; exact inv.cursor.2.2 by' bx'
      · intro x hx
        rw [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact inv.hist x hx
        · rcases hcases with ⟨ko, hlt, rfl, _⟩ | ⟨ko, hlt, rfl, _⟩
          · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inl rfl⟩)))
          · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, ko, hlt, Or.inr rfl⟩)))
      · intro o ho
        dsimp only at ho
        rcases hcases with ⟨ko, hlt, rfl, _⟩ | ⟨ko, hlt, rfl, _⟩
        · obtain ⟨_, hp, _⟩ := ws_fire_wait_inv hfire (cfg.consFullWaitEmission_event r by_ bx ko)
          rw [hp] at ho; exact inv.pend o ho
        · obtain ⟨hp, _⟩ := ws_fire_bump_word_add_inv hfire (cfg.consEmptyArriveEmission_event r by_ bx ko) rfl
          rw [hp] at ho; exact inv.pend o ho
  | @deliver pre post o b old hout _ _ _ _ _ _ =>
    have ho : o ∈ s.pending := by rw [hout]; exact List.mem_append_right _ List.mem_cons_self
    obtain ⟨by_, bx, ko, hlt, hown, htr, _⟩ := inv.pend o ho
    refine ⟨inv.cursor, ?_, ?_⟩
    · intro x hx
      rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.hist x hx
      · rcases htr with htr | htr
        · have hdel : ∃ (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko st : Nat), ko < cfg.numK ∧
              (Occurrence.delivered o.owner o.transfer o.start = .delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st ∨
               Occurrence.delivered o.owner o.transfer o.start = .delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st) :=
            ⟨by_, bx, ko, o.start, hlt, Or.inl (by simp [hown, htr])⟩
          have htail : (∃ (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat), ko < cfg.numK ∧
              (Occurrence.delivered o.owner o.transfer o.start = .issued (cfg.consActor by_ bx) (cfg.consFullWaitEmission r by_ bx ko) ∨
               Occurrence.delivered o.owner o.transfer o.start = .issued (cfg.consActor by_ bx) (cfg.consEmptyArriveEmission r by_ bx ko))) ∨ _ :=
            Or.inr hdel
          exact Or.inr (Or.inr (Or.inr htail))
        · have hdel : ∃ (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko st : Nat), ko < cfg.numK ∧
              (Occurrence.delivered o.owner o.transfer o.start = .delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st ∨
               Occurrence.delivered o.owner o.transfer o.start = .delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st) :=
            ⟨by_, bx, ko, o.start, hlt, Or.inr (by simp [hown, htr])⟩
          have htail : (∃ (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat), ko < cfg.numK ∧
              (Occurrence.delivered o.owner o.transfer o.start = .issued (cfg.consActor by_ bx) (cfg.consFullWaitEmission r by_ bx ko) ∨
               Occurrence.delivered o.owner o.transfer o.start = .issued (cfg.consActor by_ bx) (cfg.consEmptyArriveEmission r by_ bx ko))) ∨ _ :=
            Or.inr hdel
          exact Or.inr (Or.inr (Or.inr htail))
    · intro o' ho'
      apply inv.pend o'
      rw [hout]
      rcases List.mem_append.1 ho' with h1 | h2
      · exact List.mem_append_left _ h1
      · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)

private theorem wsBasicInv_run {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {init : DistState} {sched : Schedule} {f : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched f) :
    WsBasicInv cfg r f := by
  have go : ∀ {s t : Config WsPC} {cs : Schedule},
      WsBasicInv cfg r s → Run (wsGemmLaunch cfg r) s cs t → WsBasicInv cfg r t := by
    intro s t cs hs hr
    induction hr with
    | nil => exact hs
    | cons st _ ih => exact ih (wsBasicInv_step hs st)
  exact go (wsBasicInv_init cfg r init) hrun

/-- `wsGemmLaunch cfg r` satisfies `SoundLaunch` for all `stages ≥ 1`, all `numK`, all grid and
tile shapes, and every initial state. -/
theorem wsGemmLaunch_soundLaunch (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading) :
    SoundLaunch (wsGemmLaunch cfg r) := by
  refine {
    localNext := fun a => by
      intro pc σ₁ σ₂ _ _
      cases a with
      | group c g =>
        cases g with
        | zero =>
          unfold wsGemmLaunch; dsimp only; cases cfg.findCta c <;> rfl
        | succ g' =>
          cases g' with
          | zero => unfold wsGemmLaunch; dsimp only; cases cfg.findCta c <;> rfl
          | succ _ => rfl
      | _ => rfl
    footprints := fun a pc => by
      cases a with
      | group c g =>
        cases g with
        | zero =>
          unfold wsGemmLaunch; dsimp only
          cases h : cfg.findCta c with
          | none => exact emptySegment_sound _
          | some p =>
            cases pc with
            | consWait ko =>
              dsimp only [wsConsProgram]
              split_ifs
              · exact clearThenStoreSegment_sound cfg p.1 p.2
              · exact cfg.clearContract_sound _ p.1 p.2
              · exact emptySegment_sound _
              · exact copyContract_sound .triv _ _ _
            | consGemm ko => exact cfg.tileGemmContract_sound _ p.1 p.2 (cfg.slot ko)
            | _ => exact emptySegment_sound _
        | succ g' =>
          cases g' with
          | zero =>
            unfold wsGemmLaunch; dsimp only
            cases h : cfg.findCta c with
            | none => exact emptySegment_sound _
            | some _ => exact emptySegment_sound _
          | succ _ => exact emptySegment_sound _
      | _ => exact emptySegment_sound _
    pidLength := fun a c hstart hcta => by
      cases a with
      | group c' g =>
        simp only [Agent.cta?, Option.some.injEq] at hcta; subst hcta
        cases g with
        | zero =>
          unfold wsGemmLaunch at hstart; dsimp only at hstart
          cases h : cfg.findCta c' with
          | none => simp [h] at hstart
          | some p => have hc := cfg.findCta_eq_some_iff.1 h; subst hc; rfl
        | succ g' =>
          cases g' with
          | zero =>
            unfold wsGemmLaunch at hstart; dsimp only at hstart
            cases h : cfg.findCta c' with
            | none => simp [h] at hstart
            | some p => have hc := cfg.findCta_eq_some_iff.1 h; subst hc; rfl
          | succ _ => simp [wsGemmLaunch] at hstart
      | _ => simp [wsGemmLaunch] at hstart
    groups := fun a pc s h t k hnext => by
      cases a with
      | group c g =>
        cases g with
        | zero =>
          unfold wsGemmLaunch at hnext; dsimp only at hnext
          cases hc : cfg.findCta c with
          | none => simp [hc] at hnext
          | some p =>
            have hceq := cfg.findCta_eq_some_iff.1 hc; subst hceq
            simp only [hc, wsConsProgram] at hnext
            cases pc with
            | consWait ko =>
              dsimp only at hnext; split_ifs at hnext
              injection hnext with hh ht _
              subst hh; subst ht
              refine ⟨Or.inl rfl, fun x hx => ?_⟩
              rcases List.mem_singleton.1 hx with rfl
              exact cfg.consWaitThread_within p.1 p.2
            | consGemm ko =>
              injection hnext with hh ht _
              subst hh; subst ht
              refine ⟨Or.inl rfl, fun x hx => ?_⟩
              rcases List.mem_singleton.1 hx with rfl
              exact cfg.consWaitThread_within p.1 p.2
            | _ => simp at hnext
        | succ g' =>
          cases g' with
          | zero =>
            unfold wsGemmLaunch at hnext; dsimp only at hnext
            cases hc : cfg.findCta c with
            | none => simp [hc] at hnext
            | some p =>
              have hceq := cfg.findCta_eq_some_iff.1 hc; subst hceq
              simp only [hc, wsProdProgram] at hnext
              cases pc with
              | prodWait ko =>
                dsimp only at hnext; split_ifs at hnext
                injection hnext with hh ht _
                subst hh; subst ht
                refine ⟨Or.inl rfl, fun x hx => ?_⟩
                rcases List.mem_singleton.1 hx with rfl
                exact cfg.prodWaitThread_within p.1 p.2
              | prodIssueA ko =>
                injection hnext with hh ht _
                subst hh; subst ht
                refine ⟨Or.inl rfl, fun x hx => ?_⟩
                rcases List.mem_singleton.1 hx with rfl
                exact cfg.prodActor_within p.1 p.2
              | prodIssueB ko =>
                injection hnext with hh ht _
                subst hh; subst ht
                refine ⟨Or.inl rfl, fun x hx => ?_⟩
                rcases List.mem_singleton.1 hx with rfl
                exact cfg.prodActor_within p.1 p.2
              | prodArrive ko =>
                injection hnext with hh ht _
                subst hh; subst ht
                refine ⟨Or.inl rfl, fun x hx => ?_⟩
                rcases List.mem_singleton.1 hx with rfl
                exact cfg.prodWaitThread_within p.1 p.2
              | _ => simp at hnext
          | succ _ => simp [wsGemmLaunch] at hnext
      | _ => simp [wsGemmLaunch] at hnext
    nestedPath := fun s sched f hrun x hx y hy a hpx hpy => by
      have inv := wsBasicInv_run hrun
      have classify : ∀ z, WsBasicOcc cfg r z → z.program? = some a →
          (∃ by_ bx, a = cfg.prodActor by_ bx ∧ (z.owner = cfg.prodActor by_ bx ∨ z.owner = cfg.prodWaitThread by_ bx)) ∨
          (∃ by_ bx, a = cfg.consActor by_ bx ∧ (z.owner = cfg.consActor by_ bx ∨ z.owner = cfg.consWaitThread by_ bx)) := by
        intro z hz hp
        rcases hz with ⟨by_, bx, rfl⟩ | ⟨by_, bx, _, _, rfl⟩ |
          ⟨by_, bx, ko, _, rfl | rfl | rfl | rfl⟩ |
          ⟨by_, bx, ko, _, rfl | rfl⟩ | ⟨by_, bx, ko, st, _, rfl | rfl⟩
        · injection hp with h; subst h; exact Or.inl ⟨by_, bx, rfl, Or.inl rfl⟩
        · injection hp with h; subst h; exact Or.inr ⟨by_, bx, rfl, Or.inl rfl⟩
        · injection hp with h; subst h; exact Or.inl ⟨by_, bx, rfl, Or.inr rfl⟩
        · injection hp with h; subst h; exact Or.inl ⟨by_, bx, rfl, Or.inl rfl⟩
        · injection hp with h; subst h; exact Or.inl ⟨by_, bx, rfl, Or.inl rfl⟩
        · injection hp with h; subst h; exact Or.inl ⟨by_, bx, rfl, Or.inr rfl⟩
        · injection hp with h; subst h; exact Or.inr ⟨by_, bx, rfl, Or.inr rfl⟩
        · injection hp with h; subst h; exact Or.inr ⟨by_, bx, rfl, Or.inr rfl⟩
        · simp [Occurrence.program?] at hp
        · simp [Occurrence.program?] at hp
      rcases classify x (inv.hist x hx) hpx with ⟨by1, bx1, ha1, hox⟩ | ⟨by1, bx1, ha1, hox⟩ <;>
      rcases classify y (inv.hist y hy) hpy with ⟨by2, bx2, ha2, hoy⟩ | ⟨by2, bx2, ha2, hoy⟩
      · have hcta := cfg.cta_injective (by have := ha1.symm.trans ha2; injection this)
        obtain ⟨rfl, rfl⟩ := hcta
        rcases hox with hx' | hx' <;> rcases hoy with hy' | hy' <;> rw [hx', hy']
        · exact Or.inl (cfg.prodActor_within _ _)
        · exact Or.inr (cfg.prodWaitThread_within _ _)
        · exact Or.inl (cfg.prodWaitThread_within _ _)
        · exact Or.inl rfl
      · exact absurd (ha1.symm.trans ha2) (cfg.prodActor_ne_consActor _ _ _ _)
      · exact absurd (ha2.symm.trans ha1) (cfg.prodActor_ne_consActor _ _ _ _)
      · have hcta := cfg.cta_injective (by have := ha1.symm.trans ha2; injection this)
        obtain ⟨rfl, rfl⟩ := hcta
        rcases hox with hx' | hx' <;> rcases hoy with hy' | hy' <;> rw [hx', hy']
        · exact Or.inl (cfg.consActor_within _ _)
        · exact Or.inr (cfg.consWaitThread_within _ _)
        · exact Or.inl (cfg.consWaitThread_within _ _)
        · exact Or.inl rfl
    uniqueThreadPath := fun s sched f hrun x hx y hy c g t hox hoy a b hpx hpy => by
      have inv := wsBasicInv_run hrun
      have threadProg : ∀ z, WsBasicOcc cfg r z → z.owner = .thread c g t →
          ∀ p, z.program? = some p → p = .group c g := by
        intro z hz ho p hp
        rcases hz with ⟨by_, bx, rfl⟩ | ⟨by_, bx, _, _, rfl⟩ |
          ⟨by_, bx, ko, _, rfl | rfl | rfl | rfl⟩ |
          ⟨by_, bx, ko, _, rfl | rfl⟩ | ⟨by_, bx, ko, st, _, rfl | rfl⟩
        · cases ho
        · cases ho
        · injection hp with h; subst h; injection ho with hc hg _; subst hc; subst hg; rfl
        · cases ho
        · cases ho
        · injection hp with h; subst h; injection ho with hc hg _; subst hc; subst hg; rfl
        · injection hp with h; subst h; injection ho with hc hg _; subst hc; subst hg; rfl
        · injection hp with h; subst h; injection ho with hc hg _; subst hc; subst hg; rfl
        · simp [Occurrence.program?] at hp
        · simp [Occurrence.program?] at hp
      exact (threadProg x (inv.hist x hx) hox a hpx).trans
        (threadProg y (inv.hist y hy) hoy b hpy).symm
    rosters := fun s sched f hrun => by
      have inv := wsBasicInv_run hrun
      intro pre x post heq c hbar
      have hxtr : x ∈ f.trace := by rw [heq]; exact List.mem_append_right _ List.mem_cons_self
      obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.1 hxtr
      have noBar : ∀ z, WsBasicOcc cfg r z → ∀ e, z.event? = some e →
          (∀ b, e.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
          (∀ cmp n m, e.2 = .wait c cmp n m → False) := by
        intro z hz e he
        rcases hz with ⟨by_, bx, rfl⟩ | ⟨by_, bx, _, _, rfl⟩ |
          ⟨by_, bx, ko, _, rfl | rfl | rfl | rfl⟩ |
          ⟨by_, bx, ko, _, rfl | rfl⟩ | ⟨by_, bx, ko, st, _, rfl | rfl⟩
        · simp [Occurrence.event?] at he
        · simp [Occurrence.event?] at he
        · simp only [Occurrence.event?, Option.some.injEq] at he
          subst he
          simp only [cfg.prodEmptyWaitEmission_event, GemmConfig.prodEmptyWaitEvent]
          exact ⟨fun _ hb => by simp [Event.bump?] at hb,
            fun _ _ _ hw => by injection hw with hc; subst hc; exact hbar⟩
        · simp only [Occurrence.event?, Option.some.injEq] at he
          subst he
          simp only [cfg.prodTmaAEmission_event]
          exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ hw => by cases hw⟩
        · simp only [Occurrence.event?, Option.some.injEq] at he
          subst he
          simp only [cfg.prodTmaBEmission_event]
          exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ hw => by cases hw⟩
        · simp only [Occurrence.event?, Option.some.injEq] at he
          subst he
          simp only [cfg.prodFullArriveEmission_event, GemmConfig.prodFullArriveEvent]
          exact ⟨fun b hb => by simp [Event.bump?] at hb; subst hb; exact (by simp [Counter.IsBarrier]),
            fun _ _ _ hw => by cases hw⟩
        · simp only [Occurrence.event?, Option.some.injEq] at he
          subst he
          simp only [cfg.consFullWaitEmission_event, GemmConfig.consFullWaitEvent]
          exact ⟨fun _ hb => by simp [Event.bump?] at hb,
            fun _ _ _ hw => by injection hw with hc; subst hc; exact hbar⟩
        · simp only [Occurrence.event?, Option.some.injEq] at he
          subst he
          simp only [cfg.consEmptyArriveEmission_event, GemmConfig.consEmptyArriveEvent]
          exact ⟨fun b hb => by simp [Event.bump?] at hb; subst hb; exact (by simp [Counter.IsBarrier]),
            fun _ _ _ hw => by cases hw⟩
        · simp [Occurrence.event?, GemmConfig.tmaATransfer] at he
          subst he; exact ⟨fun b hb => by simp [Event.bump?] at hb; subst hb; exact (by simp [Counter.IsBarrier]),
            fun _ _ _ hw => by cases hw⟩
        · simp [Occurrence.event?, GemmConfig.tmaBTransfer] at he
          subst he; exact ⟨fun b hb => by simp [Event.bump?] at hb; subst hb; exact (by simp [Counter.IsBarrier]),
            fun _ _ _ hw => by cases hw⟩
      have hnb := noBar occ (inv.hist occ hocc) x hev
      exact ⟨fun b hb hc => absurd (hc ▸ hbar) (hnb.1 b hb),
        fun cmp n m _ hw _ => False.elim (hnb.2 cmp n m hw)⟩
  }

/-! ## 3. Per-CTA Progress Extractors & Multi-Cell TMA Delivery Helpers -/

section Extractors

variable (cfg : GemmConfig)

def pIter (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Nat :=
  match s.pc (cfg.prodActor by_ bx) with
  | some (.ready (.prodWait ko)) => ko
  | some (.ready (.prodIssueA ko)) => ko
  | some (.ready (.prodIssueB ko)) => ko
  | some (.ready (.prodArrive ko)) => ko
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodIssueA ko => ko
    | .prodIssueB ko => ko
    | .prodArrive ko => ko
    | .prodWait n => n - 1
    | _ => cfg.numK
  | _ => cfg.numK

def pPastWait (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Bool :=
  match s.pc (cfg.prodActor by_ bx) with
  | some (.ready (.prodIssueA _)) => Bool.true
  | some (.ready (.prodIssueB _)) => Bool.true
  | some (.ready (.prodArrive _)) => Bool.true
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodIssueB _ => Bool.true
    | .prodArrive _ => Bool.true
    | .prodWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

def pPastIssueA (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Bool :=
  match s.pc (cfg.prodActor by_ bx) with
  | some (.ready (.prodIssueB _)) => Bool.true
  | some (.ready (.prodArrive _)) => Bool.true
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodArrive _ => Bool.true
    | .prodWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

def pPastIssueB (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Bool :=
  match s.pc (cfg.prodActor by_ bx) with
  | some (.ready (.prodArrive _)) => Bool.true
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

def cIter (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Nat :=
  match s.pc (cfg.consActor by_ bx) with
  | some (.ready (.consWait ko)) => ko
  | some (.ready (.consGemm ko)) => ko
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .consGemm ko => ko
    | .consWait n => n - 1
    | _ => cfg.numK
  | _ => cfg.numK

def cPastWait (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Bool :=
  match s.pc (cfg.consActor by_ bx) with
  | some (.ready (.consGemm _)) => Bool.true
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .consWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

def cPastGemm (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Bool :=
  match s.pc (cfg.consActor by_ bx) with
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .consWait _ => Bool.true
    | _ => Bool.false
  | _ => Bool.false

/-- Whether `T.clear(C_local)` has already executed on CTA `(by_, bx)`. -/
def cCleared (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Bool :=
  match s.pc (cfg.consActor by_ bx) with
  | some (.ready (.consWait 0)) => Bool.false
  | _ => Bool.true

/-- Number of completed `T.gemm` segments on CTA `(by_, bx)`. -/
def cGemmDone (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Nat :=
  cIter cfg s by_ bx + if cPastGemm cfg s by_ bx = Bool.true then 1 else 0

def pArr (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (pIter cfg s by_ bx) sl

def pWait (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (pIter cfg s by_ bx) sl +
    if pPastWait cfg s by_ bx = Bool.true ∧ cfg.slot (pIter cfg s by_ bx) = sl then 1 else 0

def tmaAIssued (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (pIter cfg s by_ bx) sl +
    if pPastIssueA cfg s by_ bx = Bool.true ∧ cfg.slot (pIter cfg s by_ bx) = sl then 1 else 0

def tmaBIssued (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (pIter cfg s by_ bx) sl +
    if pPastIssueB cfg s by_ bx = Bool.true ∧ cfg.slot (pIter cfg s by_ bx) = sl then 1 else 0

def cArr (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (cIter cfg s by_ bx) sl

def cWait (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  uses cfg.stages (cIter cfg s by_ bx) sl +
    if cPastWait cfg s by_ bx = Bool.true ∧ cfg.slot (cIter cfg s by_ bx) = sl then 1 else 0

def isDelivA (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Occurrence → Bool
  | .delivered a t _ =>
    decide (a = cfg.prodActor by_ bx ∧ t.dst = (cfg.aSharedRegion by_ bx sl).addrs)
  | _ => Bool.false

def isDelivB (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Occurrence → Bool
  | .delivered a t _ =>
    decide (a = cfg.prodActor by_ bx ∧ t.dst = (cfg.bSharedRegion by_ bx sl).addrs)
  | _ => Bool.false

def tmaADeliv (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  s.history.countP (isDelivA cfg by_ bx sl)

def tmaBDeliv (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  s.history.countP (isDelivB cfg by_ bx sl)

def isPendA (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) (o : Outstanding) : Bool :=
  decide (o.owner = cfg.prodActor by_ bx ∧ o.transfer.dst = (cfg.aSharedRegion by_ bx sl).addrs)

def isPendB (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) (o : Outstanding) : Bool :=
  decide (o.owner = cfg.prodActor by_ bx ∧ o.transfer.dst = (cfg.bSharedRegion by_ bx sl).addrs)

def valFull (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  pArr cfg s by_ bx sl + tmaADeliv cfg s by_ bx sl * cfg.bytesA +
    tmaBDeliv cfg s by_ bx sl * cfg.bytesB

def valEmpty (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Nat :=
  cArr cfg s by_ bx sl

def isConsArr (_r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) : Occurrence → Bool
  | .issued prog em =>
    decide (prog = cfg.consActor by_ bx ∧
            em.actor = cfg.consWaitThread by_ bx ∧
            em.event = .bump ⟨.word (cfg.emptyBar by_ bx sl), .add, 1, .atomic .cta .release⟩)
  | _ => Bool.false

end Extractors

/-! ### Multi-Cell `foldl put` Lemma for TMA Delivery -/

theorem foldl_put_other (w : CellWrites) :
    ∀ (pairs : List (Addr × MemCell)) (σ : DistState) (p : Addr),
      (∀ q ∈ pairs, q.1 ≠ p) →
      (pairs.foldl (fun acc x => w.put acc x.1 x.2) σ).cell p = σ.cell p
  | [], _, _, _ => rfl
  | (q, v) :: rest, σ, p, hne => by
    simp only [List.foldl_cons]
    rw [foldl_put_other w rest _ p (fun r hr => hne r (List.mem_cons_of_mem _ hr))]
    exact w.read_other σ q p v (hne (q, v) List.mem_cons_self).symm

theorem foldl_put_mem (w : CellWrites) :
    ∀ (ds : List Addr) (vs : List MemCell) (σ : DistState),
      ds.Nodup → (hlen : ds.length = vs.length) →
      ∀ (i : Nat) (hi : i < ds.length),
        ((ds.zip vs).foldl (fun acc x => w.put acc x.1 x.2) σ).cell ds[i] =
          vs[i]'(hlen ▸ hi)
  | [], [], _, _, _, _, hi => by cases hi
  | d :: ds, v :: vs, σ, hnd, hlen, 0, _ => by
    rw [List.nodup_cons] at hnd
    simp only [List.zip_cons_cons, List.foldl_cons, List.getElem_cons_zero]
    rw [foldl_put_other w (ds.zip vs) _ d (fun q hq heq => by
      have hm := List.of_mem_zip hq
      rw [heq] at hm; exact hnd.1 hm.1)]
    exact w.read_same σ d v
  | d :: ds, v :: vs, σ, hnd, hlen, i + 1, hi => by
    rw [List.nodup_cons] at hnd
    simp only [List.zip_cons_cons, List.foldl_cons, List.getElem_cons_succ]
    exact foldl_put_mem w ds vs (w.put σ d v) hnd.2 (by simp at hlen; exact hlen) i (by simp at hi; omega)

/-- Exact cell-wise effect of delivering `tmaATransfer` on `aSharedRegion` and all other cells. -/
theorem deliver_tmaA_shared {cfg : GemmConfig} {A : Nat → Nat → ℝ}
    {s : Machine} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {ko st old : Nat}
    (hko : ko < cfg.numK)
    (hA : ∀ i < cfg.M, ∀ j < cfg.K, s.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j)))
    {m k : Nat} (hm : m < cfg.BM) (hk : k < cfg.BK) :
    let o : Outstanding := ⟨cfg.prodActor by_ bx, cfg.tmaATransfer by_ bx ko, st, none⟩
    let copied := (o.transfer.dst.zip (o.transfer.src.map s.mem.cell)).foldl
      (fun acc x => cfg.cells.put acc x.1 x.2) s.mem
    (cfg.cells.put copied (cfg.fullBar by_ bx (cfg.slot ko)) (.of .nat (old + cfg.bytesA))).cell
      ((cfg.aSharedRegion by_ bx (cfg.slot ko)).addrAt [m, k]) =
      .of .fp16 (some (A (by_.val * cfg.BM + m) (ko * cfg.BK + k))) := by
  intro o copied
  have hne : (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrAt [m, k] ≠
      cfg.fullBar by_ bx (cfg.slot ko) := by
    intro h; have := congrArg Addr.space h; simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.fullBar] at this
  rw [cfg.cells.read_other copied _ _ _ hne]
  have hlen : (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs.length =
      ((cfg.aTileRegion by_ ko).addrs.map s.mem.cell).length := by
    simp [Region.addrs, GemmConfig.aSharedRegion, GemmConfig.aTileRegion, Region.extents, denseAxes]
  have hmem : [m, k] ∈ indices [cfg.BM, cfg.BK] := mem_indices.2 (by simp [inBounds, hm, hk])
  obtain ⟨idx, hidx, hget⟩ := List.getElem_of_mem hmem
  have hhextA : (cfg.aSharedRegion by_ bx (cfg.slot ko)).extents = [cfg.BM, cfg.BK] := by
    simp [GemmConfig.aSharedRegion, Region.extents, denseAxes]
  have hhextT : (cfg.aTileRegion by_ ko).extents = [cfg.BM, cfg.BK] := by
    simp [GemmConfig.aTileRegion, Region.extents]
  have hltD : idx < (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs.length := by
    simpa [Region.addrs, hhextA] using hidx
  have hdst_eq : (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs[idx]'hltD =
      (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrAt [m, k] := by
    simp only [Region.addrs, List.getElem_map]
    exact congrArg (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrAt (by simpa [hhextA] using hget)
  rw [← hdst_eq]
  have hput := foldl_put_mem cfg.cells _ _ s.mem (cfg.aSharedRegion_nodup by_ bx (cfg.slot ko)) hlen idx hltD
  dsimp only [copied, o, GemmConfig.tmaATransfer] at hput ⊢
  rw [hput]
  simp only [List.getElem_map, Region.addrs]
  have hsrc_eq : (indices (cfg.aTileRegion by_ ko).extents)[idx]'(by simpa [hhextT] using hidx) = [m, k] := by
    simpa [hhextT] using hget
  rw [hsrc_eq, cfg.aTileRegion_addrAt]
  have hrow : by_.val * cfg.BM + m < cfg.M := by
    unfold GemmConfig.M
    have : (by_.val + 1) * cfg.BM ≤ cfg.numM * cfg.BM := Nat.mul_le_mul_right cfg.BM by_.isLt
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hcol : ko * cfg.BK + k < cfg.K := by
    unfold GemmConfig.K
    have : (ko + 1) * cfg.BK ≤ cfg.numK * cfg.BK := Nat.mul_le_mul_right cfg.BK hko
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact hA _ hrow _ hcol

/-- Exact cell-wise effect of delivering `tmaBTransfer` on `bSharedRegion`. -/
theorem deliver_tmaB_shared {cfg : GemmConfig} {B : Nat → Nat → ℝ}
    {s : Machine} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {ko st old : Nat}
    (hko : ko < cfg.numK)
    (hB : ∀ i < cfg.K, ∀ j < cfg.N, s.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j)))
    {k n : Nat} (hk : k < cfg.BK) (hn : n < cfg.BN) :
    let o : Outstanding := ⟨cfg.prodActor by_ bx, cfg.tmaBTransfer by_ bx ko, st, none⟩
    let copied := (o.transfer.dst.zip (o.transfer.src.map s.mem.cell)).foldl
      (fun acc x => cfg.cells.put acc x.1 x.2) s.mem
    (cfg.cells.put copied (cfg.fullBar by_ bx (cfg.slot ko)) (.of .nat (old + cfg.bytesB))).cell
      ((cfg.bSharedRegion by_ bx (cfg.slot ko)).addrAt [k, n]) =
      .of .fp16 (some (B (ko * cfg.BK + k) (bx.val * cfg.BN + n))) := by
  intro o copied
  have hne : (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrAt [k, n] ≠
      cfg.fullBar by_ bx (cfg.slot ko) := by
    intro h; have := congrArg Addr.space h; simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.fullBar] at this
  rw [cfg.cells.read_other copied _ _ _ hne]
  have hlen : (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs.length =
      ((cfg.bTileRegion bx ko).addrs.map s.mem.cell).length := by
    simp [Region.addrs, GemmConfig.bSharedRegion, GemmConfig.bTileRegion, Region.extents, denseAxes]
  have hmem : [k, n] ∈ indices [cfg.BK, cfg.BN] := mem_indices.2 (by simp [inBounds, hk, hn])
  obtain ⟨idx, hidx, hget⟩ := List.getElem_of_mem hmem
  have hhextB : (cfg.bSharedRegion by_ bx (cfg.slot ko)).extents = [cfg.BK, cfg.BN] := by
    simp [GemmConfig.bSharedRegion, Region.extents, denseAxes]
  have hhextT : (cfg.bTileRegion bx ko).extents = [cfg.BK, cfg.BN] := by
    simp [GemmConfig.bTileRegion, Region.extents]
  have hltD : idx < (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs.length := by
    simpa [Region.addrs, hhextB] using hidx
  have hdst_eq : (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs[idx]'hltD =
      (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrAt [k, n] := by
    simp only [Region.addrs, List.getElem_map]
    exact congrArg (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrAt (by simpa [hhextB] using hget)
  rw [← hdst_eq]
  have hput := foldl_put_mem cfg.cells _ _ s.mem (cfg.bSharedRegion_nodup by_ bx (cfg.slot ko)) hlen idx hltD
  dsimp only [copied, o, GemmConfig.tmaBTransfer] at hput ⊢
  rw [hput]
  simp only [List.getElem_map, Region.addrs]
  have hsrc_eq : (indices (cfg.bTileRegion bx ko).extents)[idx]'(by simpa [hhextT] using hidx) = [k, n] := by
    simpa [hhextT] using hget
  rw [hsrc_eq, cfg.bTileRegion_addrAt]
  have hrow : ko * cfg.BK + k < cfg.K := by
    unfold GemmConfig.K
    have : (ko + 1) * cfg.BK ≤ cfg.numK * cfg.BK := Nat.mul_le_mul_right cfg.BK hko
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hcol : bx.val * cfg.BN + n < cfg.N := by
    unfold GemmConfig.N
    have : (bx.val + 1) * cfg.BN ≤ cfg.numN * cfg.BN := Nat.mul_le_mul_right cfg.BN bx.isLt
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact hB _ hrow _ hcol

/-- Cell-wise frame for delivering any TMA transfer (on cells outside `dst` and not `fullBar`). -/
theorem deliver_other_cell {cfg : GemmConfig} {s : Machine} {o : Outstanding}
    {bar : Addr} {amt old : Nat} {p : Addr}
    (hndst : p ∉ o.transfer.dst) (hnbar : p ≠ bar) :
    let copied := (o.transfer.dst.zip (o.transfer.src.map s.mem.cell)).foldl
      (fun acc x => cfg.cells.put acc x.1 x.2) s.mem
    (cfg.cells.put copied bar (.of .nat (old + amt))).cell p = s.mem.cell p := by
  intro copied
  rw [cfg.cells.read_other copied bar p _ hnbar]
  exact foldl_put_other cfg.cells _ s.mem p (fun q hq heq => by
    have hm := List.of_mem_zip hq
    rw [heq] at hm; exact hndst hm.1)

/-! ## 4. Full Ring + Value + History-Ordering Invariant (`WsInv`) -/

/-- Exact occurrence shape for reachable histories of `wsGemmLaunch cfg r`. -/
def WsOccShape (cfg : GemmConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (x : Occurrence) : Prop :=
  (∃ by_ bx, x = .segment (cfg.prodActor by_ bx) ∅ ∅) ∨
  (∃ by_ bx, x = .segment (cfg.consActor by_ bx) ∅ ∅) ∨
  (∃ by_ bx, x = .segment (cfg.consActor by_ bx) ∅ ((cfg.clearContract (cfg.consActor by_ bx) by_ bx).writes wsDummyState)) ∨
  (∃ by_ bx, x = .segment (cfg.consActor by_ bx) (clearThenStoreReads cfg by_ bx) (clearThenStoreWrites cfg by_ bx)) ∨
  (∃ by_ bx, x = .segment (cfg.consActor by_ bx) (cfg.cLocalRegion by_ bx).cells
    ((cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).writes wsDummyState)) ∨
  (∃ by_ bx sl, x = .segment (cfg.consActor by_ bx)
    ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
    ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState)) ∨
  (∃ by_ bx ko, ko < cfg.numK ∧
    (x = .issued (cfg.prodActor by_ bx) (cfg.prodEmptyWaitEmission r by_ bx ko) ∨
     x = .issued (cfg.prodActor by_ bx) (cfg.prodTmaAEmission r by_ bx ko) ∨
     x = .issued (cfg.prodActor by_ bx) (cfg.prodTmaBEmission r by_ bx ko) ∨
     x = .issued (cfg.prodActor by_ bx) (cfg.prodFullArriveEmission r by_ bx ko))) ∨
  (∃ by_ bx ko, ko < cfg.numK ∧
    (x = .issued (cfg.consActor by_ bx) (cfg.consFullWaitEmission r by_ bx ko) ∨
     x = .issued (cfg.consActor by_ bx) (cfg.consEmptyArriveEmission r by_ bx ko))) ∨
  (∃ by_ bx ko st, ko < cfg.numK ∧
    (x = .delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st ∨
     x = .delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st))

/-- Full per-CTA ring, memory-value, and history-ordering invariant for `wsGemmLaunch cfg r`. -/
structure WsInv (cfg : GemmConfig) (r : Assumption.tilelang_barrier_phase_reading)
    (A B : Nat → Nat → ℝ) (init : DistState) (s : Config WsPC) : Prop where
  cursor : WsCursorShape cfg r s
  histShape : ∀ x ∈ s.history, WsOccShape cfg r x
  -- Physical mbarrier words
  fullBarMem : ∀ by_ bx sl, s.mem.cell (cfg.fullBar by_ bx sl) = .of .nat (valFull cfg s by_ bx sl)
  emptyBarMem : ∀ by_ bx sl, s.mem.cell (cfg.emptyBar by_ bx sl) = .of .nat (valEmpty cfg s by_ bx sl)
  -- Ring accounting per CTA & slot
  pendACount : ∀ by_ bx sl,
    tmaADeliv cfg s by_ bx sl + s.pending.countP (isPendA cfg by_ bx sl) =
      tmaAIssued cfg s by_ bx sl
  pendBCount : ∀ by_ bx sl,
    tmaBDeliv cfg s by_ bx sl + s.pending.countP (isPendB cfg by_ bx sl) =
      tmaBIssued cfg s by_ bx sl
  cArr_le_pArr : ∀ by_ bx sl, cArr cfg s by_ bx sl ≤ pArr cfg s by_ bx sl
  cArr_le_delivA : ∀ by_ bx sl, cArr cfg s by_ bx sl ≤ tmaADeliv cfg s by_ bx sl
  cArr_le_delivB : ∀ by_ bx sl, cArr cfg s by_ bx sl ≤ tmaBDeliv cfg s by_ bx sl
  pWait_le_cArr : ∀ by_ bx sl, pWait cfg s by_ bx sl ≤ cArr cfg s by_ bx sl + 1
  cWait_le_pArr : ∀ by_ bx sl, cWait cfg s by_ bx sl ≤ pArr cfg s by_ bx sl
  cWait_le_delivA : ∀ by_ bx sl, cWait cfg s by_ bx sl ≤ tmaADeliv cfg s by_ bx sl
  cWait_le_delivB : ∀ by_ bx sl, cWait cfg s by_ bx sl ≤ tmaBDeliv cfg s by_ bx sl
  -- Pending transfers well-formed & unique per (CTA, slot, A/B)
  pendValid : ∀ o ∈ s.pending, ∃ by_ bx ko, ko < cfg.numK ∧
    o.owner = cfg.prodActor by_ bx ∧ o.values = none ∧ o.start < s.history.length ∧
    ((o.transfer = cfg.tmaATransfer by_ bx ko ∧
      s.history[o.start]? = some (.issued (cfg.prodActor by_ bx) (cfg.prodTmaAEmission r by_ bx ko)) ∧
      tmaAIssued cfg s by_ bx (cfg.slot ko) = ko / cfg.stages + 1) ∨
     (o.transfer = cfg.tmaBTransfer by_ bx ko ∧
      s.history[o.start]? = some (.issued (cfg.prodActor by_ bx) (cfg.prodTmaBEmission r by_ bx ko)) ∧
      tmaBIssued cfg s by_ bx (cfg.slot ko) = ko / cfg.stages + 1))
  -- Exact Memory Values
  a_const : ∀ i < cfg.M, ∀ j < cfg.K, s.mem.cell (cfg.aGlobalAddr i j) = .of .fp16 (some (A i j))
  b_const : ∀ i < cfg.K, ∀ j < cfg.N, s.mem.cell (cfg.bGlobalAddr i j) = .of .fp16 (some (B i j))
  frame : ∀ p, ¬ cfg.WrittenByGemm p → s.mem.cell p = init.cell p
  aSharedVal : ∀ by_ bx sl,
    0 < tmaADeliv cfg s by_ bx sl →
    s.pending.countP (isPendA cfg by_ bx sl) = 0 →
    let koA := sl.val + (tmaADeliv cfg s by_ bx sl - 1) * cfg.stages
    ∀ m < cfg.BM, ∀ k < cfg.BK,
      s.mem.cell ((cfg.aSharedRegion by_ bx sl).addrAt [m, k]) =
        .of .fp16 (some (A (by_.val * cfg.BM + m) (koA * cfg.BK + k)))
  bSharedVal : ∀ by_ bx sl,
    0 < tmaBDeliv cfg s by_ bx sl →
    s.pending.countP (isPendB cfg by_ bx sl) = 0 →
    let koB := sl.val + (tmaBDeliv cfg s by_ bx sl - 1) * cfg.stages
    ∀ k < cfg.BK, ∀ n < cfg.BN,
      s.mem.cell ((cfg.bSharedRegion by_ bx sl).addrAt [k, n]) =
        .of .fp16 (some (B (koB * cfg.BK + k) (bx.val * cfg.BN + n)))
  cLocalVal : ∀ by_ bx, cCleared cfg s by_ bx = Bool.true →
    ∀ m < cfg.BM, ∀ n < cfg.BN,
      s.mem.cell ((cfg.cLocalRegion by_ bx).addrAt [m, n]) =
        accumCell .fp32 (some (cfg.partialTileSum A B by_ bx m n (cGemmDone cfg s by_ bx)))
  cGlobalDone : ∀ by_ bx, s.pc (cfg.consActor by_ bx) = none →
    ∀ m < cfg.BM, ∀ n < cfg.BN,
      s.mem.cell (cfg.cGlobalAddr (by_.val * cfg.BM + m) (bx.val * cfg.BN + n)) =
        .of .fp16 (some (cfg.matmulSpec A B (by_.val * cfg.BM + m) (bx.val * cfg.BN + n)))
  -- History ordering (for DRF without CountingEdge or C3)
  consArrCount : ∀ by_ bx sl,
    s.history.countP (isConsArr cfg r by_ bx sl) = cArr cfg s by_ bx sl
  delivAValid : ∀ (i : Nat) by_ bx ko st,
    s.history[i]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st) →
    st < i ∧ ko < cfg.numK ∧
    s.history[st]? = some (Occurrence.issued (cfg.prodActor by_ bx) (cfg.prodTmaAEmission r by_ bx ko))
  delivBValid : ∀ (i : Nat) by_ bx ko st,
    s.history[i]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st) →
    st < i ∧ ko < cfg.numK ∧
    s.history[st]? = some (Occurrence.issued (cfg.prodActor by_ bx) (cfg.prodTmaBEmission r by_ bx ko))
  delivAUnique : ∀ (i j : Nat) by_ bx ko st₁ st₂,
    s.history[i]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st₁) →
    s.history[j]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st₂) →
    i = j
  delivBUnique : ∀ (i j : Nat) by_ bx ko st₁ st₂,
    s.history[i]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st₁) →
    s.history[j]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st₂) →
    i = j
  delivA_not_pend : ∀ (i : Nat) by_ bx ko st,
    s.history[i]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st) →
    ∀ o ∈ s.pending, o.owner = cfg.prodActor by_ bx → o.transfer ≠ cfg.tmaATransfer by_ bx ko
  delivB_not_pend : ∀ (i : Nat) by_ bx ko st,
    s.history[i]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st) →
    ∀ o ∈ s.pending, o.owner = cfg.prodActor by_ bx → o.transfer ≠ cfg.tmaBTransfer by_ bx ko
  initAfterProdWait : ∀ (i : Nat) by_ bx ko,
    (s.history[i]? = some (Occurrence.issued (cfg.prodActor by_ bx) (cfg.prodTmaAEmission r by_ bx ko)) ∨
     s.history[i]? = some (Occurrence.issued (cfg.prodActor by_ bx) (cfg.prodTmaBEmission r by_ bx ko))) →
    ∃ pw < i, s.history[pw]? = some (Occurrence.issued (cfg.prodActor by_ bx) (cfg.prodEmptyWaitEmission r by_ bx ko))
  prodWaitDone : ∀ by_ bx, pPastWait cfg s by_ bx = Bool.true →
    ∃ pw < s.history.length,
      s.history[pw]? = some (Occurrence.issued (cfg.prodActor by_ bx) (cfg.prodEmptyWaitEmission r by_ bx (pIter cfg s by_ bx)))
  prodWaitConsArrCount : ∀ (i : Nat) by_ bx ko,
    s.history[i]? = some (Occurrence.issued (cfg.prodActor by_ bx) (cfg.prodEmptyWaitEmission r by_ bx ko)) →
    ko / cfg.stages ≤ (s.history.take i).countP (isConsArr cfg r by_ bx (cfg.slot ko))
  consWaitAfterDeliv : ∀ (i : Nat) by_ bx ko,
    s.history[i]? = some (Occurrence.issued (cfg.consActor by_ bx) (cfg.consFullWaitEmission r by_ bx ko)) →
    ∀ e ≤ ko / cfg.stages,
      (∃ (dA stA : Nat), dA < i ∧ s.history[dA]? = some (Occurrence.delivered (cfg.prodActor by_ bx)
        (cfg.tmaATransfer by_ bx ((cfg.slot ko).val + e * cfg.stages)) stA)) ∧
      (∃ (dB stB : Nat), dB < i ∧ s.history[dB]? = some (Occurrence.delivered (cfg.prodActor by_ bx)
        (cfg.tmaBTransfer by_ bx ((cfg.slot ko).val + e * cfg.stages)) stB))
  consWaitDone : ∀ by_ bx, cPastWait cfg s by_ bx = Bool.true →
    ∃ w < s.history.length,
      s.history[w]? = some (Occurrence.issued (cfg.consActor by_ bx) (cfg.consFullWaitEmission r by_ bx (cIter cfg s by_ bx)))
  gemmAfterConsWait : ∀ (i : Nat) by_ bx sl,
    s.history[i]? = some (Occurrence.segment (cfg.consActor by_ bx)
      ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
      ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState)) →
    ∃ w < i,
      s.history[w]? = some (Occurrence.issued (cfg.consActor by_ bx)
        (cfg.consFullWaitEmission r by_ bx (sl.val + (s.history.take i).countP (isConsArr cfg r by_ bx sl) * cfg.stages)))
  consArrAfterConsWait : ∀ (i : Nat) by_ bx sl (x : Occurrence),
    s.history[i]? = some x → isConsArr cfg r by_ bx sl x = Bool.true →
    ∃ w < i,
      s.history[w]? = some (Occurrence.issued (cfg.consActor by_ bx)
        (cfg.consFullWaitEmission r by_ bx (sl.val + (s.history.take i).countP (isConsArr cfg r by_ bx sl) * cfg.stages)))
  -- Ordering between gemm and consArr of the same epoch
  gemmBeforeConsArr : ∀ (i ca : Nat) by_ bx sl (x : Occurrence),
    s.history[i]? = some (Occurrence.segment (cfg.consActor by_ bx)
      ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
      ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState)) →
    s.history[ca]? = some x → isConsArr cfg r by_ bx sl x = Bool.true →
    (s.history.take i).countP (isConsArr cfg r by_ bx sl) =
      (s.history.take ca).countP (isConsArr cfg r by_ bx sl) →
    i < ca
  -- Exact delivered ko presence (for every e < tmaADeliv / tmaBDeliv)
  delivA_present : ∀ by_ bx sl e, e < tmaADeliv cfg s by_ bx sl →
    ∃ (d st : Nat), d < s.history.length ∧
      s.history[d]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx (sl.val + e * cfg.stages)) st)
  delivB_present : ∀ by_ bx sl e, e < tmaBDeliv cfg s by_ bx sl →
    ∃ (d st : Nat), d < s.history.length ∧
      s.history[d]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx (sl.val + e * cfg.stages)) st)
  delivA_lt : ∀ (i : Nat) by_ bx ko st,
    s.history[i]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st) →
    ko / cfg.stages < tmaADeliv cfg s by_ bx (cfg.slot ko)
  delivB_lt : ∀ (i : Nat) by_ bx ko st,
    s.history[i]? = some (Occurrence.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st) →
    ko / cfg.stages < tmaBDeliv cfg s by_ bx (cfg.slot ko)
  -- No gemm of current epoch yet when `cPastGemm = false`
  noGemmAtCurrentEpoch : ∀ by_ bx sl,
    (cPastGemm cfg s by_ bx = Bool.false ∨ cfg.slot (cIter cfg s by_ bx) ≠ sl) →
    ∀ (i : Nat),
      s.history[i]? = some (Occurrence.segment (cfg.consActor by_ bx)
        ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
        ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState)) →
      (s.history.take i).countP (isConsArr cfg r by_ bx sl) < cArr cfg s by_ bx sl

/-! ## 5. Arithmetic, Transfer-Injectivity, and Preservation Helpers -/

theorem slot_mul_eq {cfg : GemmConfig} (ko : Nat) :
    (cfg.slot ko).val + ko / cfg.stages * cfg.stages = ko :=
  slot_add_div ko (cfg.slot ko) rfl

theorem slot_add_epoch {cfg : GemmConfig} (sl : Fin cfg.stages) (e : Nat) :
    cfg.slot (sl.val + e * cfg.stages) = sl ∧ (sl.val + e * cfg.stages) / cfg.stages = e := by
  have h1 : (sl.val + e * cfg.stages) % cfg.stages = sl.val := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt sl.isLt]
  have h2 : (sl.val + e * cfg.stages) / cfg.stages = e := by
    rw [Nat.add_mul_div_right _ _ cfg.stages_pos, Nat.div_eq_of_lt sl.isLt, Nat.zero_add]
  exact ⟨Fin.ext h1, h2⟩

theorem aShared_reg_ne_bShared_reg :
    (⟨"A_shared"⟩ : VeriTile.Triton.RegionName) ≠ ⟨"B_shared"⟩ := by
  intro h; injection h with h; exact absurd h (by decide)

theorem tmaATransfer_ne_tmaBTransfer {cfg : GemmConfig}
    {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN} {ko₁ ko₂ : Nat} :
    cfg.tmaATransfer by₁ bx₁ ko₁ ≠ cfg.tmaBTransfer by₂ bx₂ ko₂ := by
  intro h
  have hdst := congrArg Transfer.dst h
  simp only [GemmConfig.tmaATransfer] at hdst
  have hm : (cfg.aSharedRegion by₁ bx₁ (cfg.slot ko₁)).addrAt [0, 0] ∈
      (cfg.aSharedRegion by₁ bx₁ (cfg.slot ko₁)).addrs :=
    cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩
  rw [hdst] at hm
  obtain ⟨k, n, _, _, heq⟩ := cfg.mem_bSharedRegion_addrs.1 hm
  rw [cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at heq
  exact aShared_reg_ne_bShared_reg (congrArg Addr.region heq)

theorem tmaATransfer_inj {cfg : GemmConfig}
    {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN} {ko₁ ko₂ : Nat}
    (h : cfg.tmaATransfer by₁ bx₁ ko₁ = cfg.tmaATransfer by₂ bx₂ ko₂) :
    by₁ = by₂ ∧ bx₁ = bx₂ ∧ ko₁ = ko₂ := by
  have hdst := congrArg Transfer.dst h
  have hsrc := congrArg Transfer.src h
  simp only [GemmConfig.tmaATransfer] at hdst hsrc
  have hm : (cfg.aSharedRegion by₁ bx₁ (cfg.slot ko₁)).addrAt [0, 0] ∈
      (cfg.aSharedRegion by₁ bx₁ (cfg.slot ko₁)).addrs :=
    cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩
  have hm2 : (cfg.aSharedRegion by₁ bx₁ (cfg.slot ko₁)).addrAt [0, 0] ∈
      (cfg.aSharedRegion by₂ bx₂ (cfg.slot ko₂)).addrs := by rw [← hdst]; exact hm
  obtain ⟨rfl, rfl, _⟩ := cfg.aSharedRegion_disjoint hm hm2
  refine ⟨rfl, rfl, ?_⟩
  have h0 : [0, 0] ∈ indices [cfg.BM, cfg.BK] := mem_indices.2 (by simp [inBounds, cfg.BM_pos, cfg.BK_pos])
  obtain ⟨idx, hidx, hget⟩ := List.getElem_of_mem h0
  have hext1 : (cfg.aTileRegion by₁ ko₁).extents = [cfg.BM, cfg.BK] := by simp [GemmConfig.aTileRegion, Region.extents]
  have hext2 : (cfg.aTileRegion by₁ ko₂).extents = [cfg.BM, cfg.BK] := by simp [GemmConfig.aTileRegion, Region.extents]
  have hlt1 : idx < (cfg.aTileRegion by₁ ko₁).addrs.length := by simpa [Region.addrs, hext1] using hidx
  have hge : (cfg.aTileRegion by₁ ko₁).addrs[idx]? = (cfg.aTileRegion by₁ ko₂).addrs[idx]? :=
    congrArg (fun l => l[idx]?) hsrc
  rw [List.getElem?_eq_getElem hlt1, List.getElem?_eq_getElem (by rw [← hsrc]; exact hlt1)] at hge
  injection hge with haddr
  simp only [Region.addrs, List.getElem_map] at haddr
  have hg1 : (indices (cfg.aTileRegion by₁ ko₁).extents)[idx]'(by simpa [hext1] using hidx) = [0, 0] := by
    simpa [hext1] using hget
  have hg2 : (indices (cfg.aTileRegion by₁ ko₂).extents)[idx]'(by simpa [hext2] using hidx) = [0, 0] := by
    simpa [hext2] using hget
  rw [hg1, hg2, cfg.aTileRegion_addrAt, cfg.aTileRegion_addrAt] at haddr
  injection haddr with _ _ hoff
  have : ko₁ * cfg.BK = ko₂ * cfg.BK := by omega
  exact Nat.eq_of_mul_eq_mul_right cfg.BK_pos this

theorem tmaBTransfer_inj {cfg : GemmConfig}
    {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN} {ko₁ ko₂ : Nat}
    (h : cfg.tmaBTransfer by₁ bx₁ ko₁ = cfg.tmaBTransfer by₂ bx₂ ko₂) :
    by₁ = by₂ ∧ bx₁ = bx₂ ∧ ko₁ = ko₂ := by
  have hdst := congrArg Transfer.dst h
  have hsrc := congrArg Transfer.src h
  simp only [GemmConfig.tmaBTransfer] at hdst hsrc
  have hm : (cfg.bSharedRegion by₁ bx₁ (cfg.slot ko₁)).addrAt [0, 0] ∈
      (cfg.bSharedRegion by₁ bx₁ (cfg.slot ko₁)).addrs :=
    cfg.mem_bSharedRegion_addrs.2 ⟨0, 0, cfg.BK_pos, cfg.BN_pos, rfl⟩
  have hm2 : (cfg.bSharedRegion by₁ bx₁ (cfg.slot ko₁)).addrAt [0, 0] ∈
      (cfg.bSharedRegion by₂ bx₂ (cfg.slot ko₂)).addrs := by rw [← hdst]; exact hm
  obtain ⟨rfl, rfl, _⟩ := cfg.bSharedRegion_disjoint hm hm2
  refine ⟨rfl, rfl, ?_⟩
  have h0 : [0, 0] ∈ indices [cfg.BK, cfg.BN] := mem_indices.2 (by simp [inBounds, cfg.BK_pos, cfg.BN_pos])
  obtain ⟨idx, hidx, hget⟩ := List.getElem_of_mem h0
  have hext1 : (cfg.bTileRegion bx₁ ko₁).extents = [cfg.BK, cfg.BN] := by simp [GemmConfig.bTileRegion, Region.extents]
  have hext2 : (cfg.bTileRegion bx₁ ko₂).extents = [cfg.BK, cfg.BN] := by simp [GemmConfig.bTileRegion, Region.extents]
  have hlt1 : idx < (cfg.bTileRegion bx₁ ko₁).addrs.length := by simpa [Region.addrs, hext1] using hidx
  have hge : (cfg.bTileRegion bx₁ ko₁).addrs[idx]? = (cfg.bTileRegion bx₁ ko₂).addrs[idx]? :=
    congrArg (fun l => l[idx]?) hsrc
  rw [List.getElem?_eq_getElem hlt1, List.getElem?_eq_getElem (by rw [← hsrc]; exact hlt1)] at hge
  injection hge with haddr
  simp only [Region.addrs, List.getElem_map] at haddr
  have hg1 : (indices (cfg.bTileRegion bx₁ ko₁).extents)[idx]'(by simpa [hext1] using hidx) = [0, 0] := by
    simpa [hext1] using hget
  have hg2 : (indices (cfg.bTileRegion bx₁ ko₂).extents)[idx]'(by simpa [hext2] using hidx) = [0, 0] := by
    simpa [hext2] using hget
  rw [hg1, hg2, cfg.bTileRegion_addrAt, cfg.bTileRegion_addrAt] at haddr
  simp only [GemmConfig.bGlobalAddr, Nat.add_zero] at haddr
  injection haddr with _ _ hoff
  have hmul : (ko₁ * cfg.BK) * cfg.N = (ko₂ * cfg.BK) * cfg.N := by omega
  have hNpos : 0 < cfg.N := Nat.mul_pos cfg.numN_pos cfg.BN_pos
  have := Nat.eq_of_mul_eq_mul_right hNpos hmul
  exact Nat.eq_of_mul_eq_mul_right cfg.BK_pos this

theorem pArr_le_pWait {cfg : GemmConfig} (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (sl : Fin cfg.stages) : pArr cfg s by_ bx sl ≤ pWait cfg s by_ bx sl := by
  unfold pArr pWait; omega

theorem cArr_le_cWait {cfg : GemmConfig} (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN)
    (sl : Fin cfg.stages) : cArr cfg s by_ bx sl ≤ cWait cfg s by_ bx sl := by
  unfold cArr cWait; omega

theorem tmaAIssued_le_pWait {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config WsPC} (hcur : WsCursorShape cfg r s)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) :
    tmaAIssued cfg s by_ bx sl ≤ pWait cfg s by_ bx sl := by
  unfold tmaAIssued pWait pPastIssueA pPastWait
  have hc := hcur.2.1 by_ bx
  cases hpc : s.pc (cfg.prodActor by_ bx) with
  | none => simp
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready pc => cases pc <;> simp_all
    | waiting h t cont =>
      obtain ⟨rfl, hcases⟩ := hc
      rcases hcases with ⟨ko, _, _, rfl⟩ | ⟨ko, _, _, rfl⟩ | ⟨ko, _, _, rfl⟩ | ⟨ko, _, _, rfl⟩ <;> simp

theorem tmaBIssued_le_tmaAIssued {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config WsPC} (hcur : WsCursorShape cfg r s)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) :
    tmaBIssued cfg s by_ bx sl ≤ tmaAIssued cfg s by_ bx sl := by
  unfold tmaBIssued tmaAIssued pPastIssueB pPastIssueA
  have hc := hcur.2.1 by_ bx
  cases hpc : s.pc (cfg.prodActor by_ bx) with
  | none => simp
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready pc => cases pc <;> simp_all
    | waiting h t cont =>
      obtain ⟨rfl, hcases⟩ := hc
      rcases hcases with ⟨ko, _, _, rfl⟩ | ⟨ko, _, _, rfl⟩ | ⟨ko, _, _, rfl⟩ | ⟨ko, _, _, rfl⟩ <;> simp

theorem pArr_le_tmaBIssued {cfg : GemmConfig} (s : Config WsPC) (by_ : Fin cfg.numM)
    (bx : Fin cfg.numN) (sl : Fin cfg.stages) :
    pArr cfg s by_ bx sl ≤ tmaBIssued cfg s by_ bx sl := by
  unfold pArr tmaBIssued; omega

theorem pIter_le_numK {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config WsPC} (hcur : WsCursorShape cfg r s) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    pIter cfg s by_ bx ≤ cfg.numK := by
  unfold pIter
  have hc := hcur.2.1 by_ bx
  cases hpc : s.pc (cfg.prodActor by_ bx) with
  | none => exact Nat.le_refl _
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready pc => cases pc <;> (simp_all; try omega)
    | waiting h t cont =>
      obtain ⟨rfl, hcases⟩ := hc
      rcases hcases with ⟨ko, hlt, _, rfl⟩ | ⟨ko, hlt, _, rfl⟩ | ⟨ko, hlt, _, rfl⟩ | ⟨ko, hlt, _, rfl⟩ <;>
        simp <;> omega

theorem cIter_le_numK {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config WsPC} (hcur : WsCursorShape cfg r s) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    cIter cfg s by_ bx ≤ cfg.numK := by
  unfold cIter
  have hc := hcur.2.2 by_ bx
  cases hpc : s.pc (cfg.consActor by_ bx) with
  | none => exact Nat.le_refl _
  | some cur =>
    rw [hpc] at hc
    cases cur with
    | ready pc => cases pc <;> (simp_all; try omega)
    | waiting h t cont =>
      obtain ⟨rfl, hcases⟩ := hc
      rcases hcases with ⟨ko, hlt, _, rfl⟩ | ⟨ko, hlt, _, rfl⟩ <;> (simp; omega)

/-- Lockstep lemma for consumer `fullWait`: when `valFull ≥ (ko / stages + 1) * fullWeight`,
all three components (`pArr`, `tmaADeliv`, `tmaBDeliv`) must equal `ko / stages + 1`! -/
theorem fullWait_lockstep {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC}
    (inv : WsInv cfg r A B init s) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat)
    (heq : cIter cfg s by_ bx = ko)
    (hge : (ko / cfg.stages + 1) * cfg.fullWeight ≤ valFull cfg s by_ bx (cfg.slot ko)) :
    pArr cfg s by_ bx (cfg.slot ko) = ko / cfg.stages + 1 ∧
    tmaADeliv cfg s by_ bx (cfg.slot ko) = ko / cfg.stages + 1 ∧
    tmaBDeliv cfg s by_ bx (cfg.slot ko) = ko / cfg.stages + 1 := by
  have hcArr : cArr cfg s by_ bx (cfg.slot ko) = ko / cfg.stages := by
    unfold cArr; rw [heq]; exact uses_slot ko (cfg.slot ko) rfl
  have hpW := inv.pWait_le_cArr by_ bx (cfg.slot ko)
  have hAI := tmaAIssued_le_pWait inv.cursor by_ bx (cfg.slot ko)
  have hBI := tmaBIssued_le_tmaAIssued inv.cursor by_ bx (cfg.slot ko)
  have hpA := pArr_le_tmaBIssued s by_ bx (cfg.slot ko)
  have hdA := inv.pendACount by_ bx (cfg.slot ko)
  have hdB := inv.pendBCount by_ bx (cfg.slot ko)
  have h1 : pArr cfg s by_ bx (cfg.slot ko) ≤ ko / cfg.stages + 1 := by omega
  have h2 : tmaADeliv cfg s by_ bx (cfg.slot ko) ≤ ko / cfg.stages + 1 := by omega
  have h3 : tmaBDeliv cfg s by_ bx (cfg.slot ko) ≤ ko / cfg.stages + 1 := by omega
  unfold valFull GemmConfig.fullWeight at hge
  have hbA := cfg.bytesA_pos
  have hbB := cfg.bytesB_pos
  have hmul : (ko / cfg.stages + 1) * (1 + cfg.bytesA + cfg.bytesB) =
      (ko / cfg.stages + 1) + (ko / cfg.stages + 1) * cfg.bytesA + (ko / cfg.stages + 1) * cfg.bytesB := by
    ring
  rw [hmul] at hge
  have h2' : tmaADeliv cfg s by_ bx (cfg.slot ko) * cfg.bytesA ≤ (ko / cfg.stages + 1) * cfg.bytesA :=
    Nat.mul_le_mul_right _ h2
  have h3' : tmaBDeliv cfg s by_ bx (cfg.slot ko) * cfg.bytesB ≤ (ko / cfg.stages + 1) * cfg.bytesB :=
    Nat.mul_le_mul_right _ h3
  have eq1 : pArr cfg s by_ bx (cfg.slot ko) = ko / cfg.stages + 1 := by omega
  have eq2' : tmaADeliv cfg s by_ bx (cfg.slot ko) * cfg.bytesA = (ko / cfg.stages + 1) * cfg.bytesA := by omega
  have eq3' : tmaBDeliv cfg s by_ bx (cfg.slot ko) * cfg.bytesB = (ko / cfg.stages + 1) * cfg.bytesB := by omega
  exact ⟨eq1, Nat.eq_of_mul_eq_mul_right hbA eq2', Nat.eq_of_mul_eq_mul_right hbB eq3'⟩

/-- Helper: `isConsArr` is false on segments, deliveries, producer events, and consFullWait. -/
theorem isConsArr_segment {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) (a : Agent) (rs ws : Set Addr) :
    isConsArr cfg r by_ bx sl (.segment a rs ws) = Bool.false := rfl

theorem isConsArr_delivered {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) (a : Agent) (t : Transfer) (st : Nat) :
    isConsArr cfg r by_ bx sl (.delivered a t st) = Bool.false := rfl

theorem isConsArr_prod {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (em : Emission) :
    isConsArr cfg r by₁ bx₁ sl (.issued (cfg.prodActor by₂ bx₂) em) = Bool.false := by
  simp [isConsArr, cfg.prodActor_ne_consActor]

theorem isConsArr_consWait {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko : Nat) :
    isConsArr cfg r by₁ bx₁ sl (.issued (cfg.consActor by₂ bx₂) (cfg.consFullWaitEmission r by₂ bx₂ ko)) = Bool.false := by
  simp [isConsArr, GemmConfig.consFullWaitEmission_event, GemmConfig.consFullWaitEvent]

theorem isConsArr_consArr {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko : Nat) :
    isConsArr cfg r by₁ bx₁ sl (.issued (cfg.consActor by₂ bx₂) (cfg.consEmptyArriveEmission r by₂ bx₂ ko)) =
      decide (by₁ = by₂ ∧ bx₁ = bx₂ ∧ cfg.slot ko = sl) := by
  simp only [isConsArr, GemmConfig.consEmptyArriveEmission_event, GemmConfig.consEmptyArriveEvent]
  have hact : (cfg.consEmptyArriveEmission r by₂ bx₂ ko).actor = cfg.consWaitThread by₂ bx₂ := rfl
  rw [hact]
  by_cases h : by₁ = by₂ ∧ bx₁ = bx₂ ∧ cfg.slot ko = sl
  · obtain ⟨rfl, rfl, hsl⟩ := h; simp [hsl]
  · simp only [decide_eq_false h, decide_eq_false_iff_not]
    rintro ⟨h1, _, h3⟩
    have hcta := group_cta_inj h1
    obtain ⟨rfl, rfl⟩ := hcta
    injection h3 with hb
    injection hb with hc _ _ _
    injection hc with hbar
    have ⟨_, _, hsl⟩ := cfg.emptyBar_inj hbar
    exact h ⟨rfl, rfl, hsl⟩

theorem isDelivA_tmaA {cfg : GemmConfig}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko st : Nat) :
    isDelivA cfg by₁ bx₁ sl (.delivered (cfg.prodActor by₂ bx₂) (cfg.tmaATransfer by₂ bx₂ ko) st) =
      decide (by₁ = by₂ ∧ bx₁ = bx₂ ∧ cfg.slot ko = sl) := by
  simp only [isDelivA, GemmConfig.tmaATransfer]
  by_cases h : by₁ = by₂ ∧ bx₁ = bx₂ ∧ cfg.slot ko = sl
  · obtain ⟨rfl, rfl, hsl⟩ := h; simp [hsl]
  · simp only [decide_eq_false h, decide_eq_false_iff_not]
    rintro ⟨h1, h2⟩
    have ⟨rfl, rfl⟩ := group_cta_inj h1
    have hm : (cfg.aSharedRegion by₂ bx₂ (cfg.slot ko)).addrAt [0, 0] ∈
        (cfg.aSharedRegion by₂ bx₂ (cfg.slot ko)).addrs :=
      cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩
    rw [h2] at hm
    have ⟨_, _, hsl⟩ := cfg.aSharedRegion_disjoint
      (cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩) hm
    exact h ⟨rfl, rfl, hsl⟩

theorem isDelivA_tmaB {cfg : GemmConfig}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko st : Nat) :
    isDelivA cfg by₁ bx₁ sl (.delivered (cfg.prodActor by₂ bx₂) (cfg.tmaBTransfer by₂ bx₂ ko) st) = Bool.false := by
  simp only [isDelivA, GemmConfig.tmaBTransfer, decide_eq_false_iff_not]
  rintro ⟨_, h2⟩
  have hm : (cfg.bSharedRegion by₂ bx₂ (cfg.slot ko)).addrAt [0, 0] ∈
      (cfg.bSharedRegion by₂ bx₂ (cfg.slot ko)).addrs :=
    cfg.mem_bSharedRegion_addrs.2 ⟨0, 0, cfg.BK_pos, cfg.BN_pos, rfl⟩
  rw [h2] at hm
  obtain ⟨_, _, _, _, heq⟩ := cfg.mem_aSharedRegion_addrs.1 hm
  rw [cfg.bSharedRegion_addrAt, cfg.aSharedRegion_addrAt] at heq
  exact aShared_reg_ne_bShared_reg (congrArg Addr.region heq).symm

theorem isDelivB_tmaB {cfg : GemmConfig}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko st : Nat) :
    isDelivB cfg by₁ bx₁ sl (.delivered (cfg.prodActor by₂ bx₂) (cfg.tmaBTransfer by₂ bx₂ ko) st) =
      decide (by₁ = by₂ ∧ bx₁ = bx₂ ∧ cfg.slot ko = sl) := by
  simp only [isDelivB, GemmConfig.tmaBTransfer]
  by_cases h : by₁ = by₂ ∧ bx₁ = bx₂ ∧ cfg.slot ko = sl
  · obtain ⟨rfl, rfl, hsl⟩ := h; simp [hsl]
  · simp only [decide_eq_false h, decide_eq_false_iff_not]
    rintro ⟨h1, h2⟩
    have ⟨rfl, rfl⟩ := group_cta_inj h1
    have hm : (cfg.bSharedRegion by₂ bx₂ (cfg.slot ko)).addrAt [0, 0] ∈
        (cfg.bSharedRegion by₂ bx₂ (cfg.slot ko)).addrs :=
      cfg.mem_bSharedRegion_addrs.2 ⟨0, 0, cfg.BK_pos, cfg.BN_pos, rfl⟩
    rw [h2] at hm
    have ⟨_, _, hsl⟩ := cfg.bSharedRegion_disjoint
      (cfg.mem_bSharedRegion_addrs.2 ⟨0, 0, cfg.BK_pos, cfg.BN_pos, rfl⟩) hm
    exact h ⟨rfl, rfl, hsl⟩

theorem isDelivB_tmaA {cfg : GemmConfig}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko st : Nat) :
    isDelivB cfg by₁ bx₁ sl (.delivered (cfg.prodActor by₂ bx₂) (cfg.tmaATransfer by₂ bx₂ ko) st) = Bool.false := by
  simp only [isDelivB, GemmConfig.tmaATransfer, decide_eq_false_iff_not]
  rintro ⟨_, h2⟩
  have hm : (cfg.aSharedRegion by₂ bx₂ (cfg.slot ko)).addrAt [0, 0] ∈
      (cfg.aSharedRegion by₂ bx₂ (cfg.slot ko)).addrs :=
    cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩
  rw [h2] at hm
  obtain ⟨_, _, _, _, heq⟩ := cfg.mem_bSharedRegion_addrs.1 hm
  rw [cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at heq
  exact aShared_reg_ne_bShared_reg (congrArg Addr.region heq)

theorem isPendA_tmaA {cfg : GemmConfig}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko st : Nat) (v : Option (List MemCell)) :
    isPendA cfg by₁ bx₁ sl ⟨cfg.prodActor by₂ bx₂, cfg.tmaATransfer by₂ bx₂ ko, st, v⟩ =
      decide (by₁ = by₂ ∧ bx₁ = bx₂ ∧ cfg.slot ko = sl) :=
  isDelivA_tmaA by₁ by₂ bx₁ bx₂ sl ko st

theorem isPendA_tmaB {cfg : GemmConfig}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko st : Nat) (v : Option (List MemCell)) :
    isPendA cfg by₁ bx₁ sl ⟨cfg.prodActor by₂ bx₂, cfg.tmaBTransfer by₂ bx₂ ko, st, v⟩ = Bool.false :=
  isDelivA_tmaB by₁ by₂ bx₁ bx₂ sl ko st

theorem isPendB_tmaB {cfg : GemmConfig}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko st : Nat) (v : Option (List MemCell)) :
    isPendB cfg by₁ bx₁ sl ⟨cfg.prodActor by₂ bx₂, cfg.tmaBTransfer by₂ bx₂ ko, st, v⟩ =
      decide (by₁ = by₂ ∧ bx₁ = bx₂ ∧ cfg.slot ko = sl) :=
  isDelivB_tmaB by₁ by₂ bx₁ bx₂ sl ko st

theorem isPendB_tmaA {cfg : GemmConfig}
    (by₁ by₂ : Fin cfg.numM) (bx₁ bx₂ : Fin cfg.numN) (sl : Fin cfg.stages) (ko st : Nat) (v : Option (List MemCell)) :
    isPendB cfg by₁ bx₁ sl ⟨cfg.prodActor by₂ bx₂, cfg.tmaATransfer by₂ bx₂ ko, st, v⟩ = Bool.false :=
  isDelivB_tmaA by₁ by₂ bx₁ bx₂ sl ko st

/-! ## 6. `WsInv` Initialization and Step Preservation -/

theorem wsInv_init {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} (hinit : cfg.ValidGemmInit A B init) :
    WsInv cfg r A B init ((wsGemmLaunch cfg r).initial init) := by
  have hcur := (wsBasicInv_init cfg r init).cursor
  have hp0 : ∀ by_ bx, pIter cfg ((wsGemmLaunch cfg r).initial init) by_ bx = 0 := fun _ _ => by
    simp [pIter, Launch.initial, wsGemmLaunch, GemmConfig.prodActor]
  have hc0 : ∀ by_ bx, cIter cfg ((wsGemmLaunch cfg r).initial init) by_ bx = 0 := fun _ _ => by
    simp [cIter, Launch.initial, wsGemmLaunch, GemmConfig.consActor]
  have hpw0 : ∀ by_ bx, pPastWait cfg ((wsGemmLaunch cfg r).initial init) by_ bx = Bool.false := fun _ _ => by
    simp [pPastWait, Launch.initial, wsGemmLaunch, GemmConfig.prodActor]
  have hpa0 : ∀ by_ bx, pPastIssueA cfg ((wsGemmLaunch cfg r).initial init) by_ bx = Bool.false := fun _ _ => by
    simp [pPastIssueA, Launch.initial, wsGemmLaunch, GemmConfig.prodActor]
  have hpb0 : ∀ by_ bx, pPastIssueB cfg ((wsGemmLaunch cfg r).initial init) by_ bx = Bool.false := fun _ _ => by
    simp [pPastIssueB, Launch.initial, wsGemmLaunch, GemmConfig.prodActor]
  have hcw0 : ∀ by_ bx, cPastWait cfg ((wsGemmLaunch cfg r).initial init) by_ bx = Bool.false := fun _ _ => by
    simp [cPastWait, Launch.initial, wsGemmLaunch, GemmConfig.consActor]
  refine {
    cursor := hcur
    histShape := fun _ h => by simp [Launch.initial] at h
    fullBarMem := fun by_ bx sl => by
      simp only [valFull, pArr, tmaADeliv, tmaBDeliv, hp0, uses]
      simp [Launch.initial, hinit.fullZero]
    emptyBarMem := fun by_ bx sl => by
      simp only [valEmpty, cArr, hc0, uses]
      simp [Launch.initial, hinit.emptyZero]
    pendACount := fun by_ bx sl => by
      simp only [tmaADeliv, tmaAIssued, hp0, hpa0, uses]
      simp [Launch.initial]
    pendBCount := fun by_ bx sl => by
      simp only [tmaBDeliv, tmaBIssued, hp0, hpb0, uses]
      simp [Launch.initial]
    cArr_le_pArr := fun by_ bx sl => by simp [cArr, pArr, hc0, hp0, uses]
    cArr_le_delivA := fun by_ bx sl => by
      simp only [cArr, tmaADeliv, hc0, uses]; simp [Launch.initial]
    cArr_le_delivB := fun by_ bx sl => by
      simp only [cArr, tmaBDeliv, hc0, uses]; simp [Launch.initial]
    pWait_le_cArr := fun by_ bx sl => by simp [pWait, cArr, hp0, hpw0, hc0, uses]
    cWait_le_pArr := fun by_ bx sl => by simp [cWait, pArr, hc0, hcw0, hp0, uses]
    cWait_le_delivA := fun by_ bx sl => by
      simp only [cWait, tmaADeliv, hc0, hcw0, uses]; simp [Launch.initial]
    cWait_le_delivB := fun by_ bx sl => by
      simp only [cWait, tmaBDeliv, hc0, hcw0, uses]; simp [Launch.initial]
    pendValid := fun _ h => by simp [Launch.initial] at h
    a_const := hinit.aInit
    b_const := hinit.bInit
    frame := fun _ _ => rfl
    aSharedVal := fun _ _ _ h => by simp [Launch.initial, tmaADeliv] at h
    bSharedVal := fun _ _ _ h => by simp [Launch.initial, tmaBDeliv] at h
    cLocalVal := fun by_ bx h => by
      simp [cCleared, Launch.initial, wsGemmLaunch, GemmConfig.consActor] at h
    cGlobalDone := fun by_ bx h => by
      simp [Launch.initial, wsGemmLaunch, GemmConfig.consActor] at h
    consArrCount := fun by_ bx sl => by
      simp only [cArr, hc0, uses]; simp [Launch.initial]
    delivAValid := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    delivBValid := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    delivAUnique := fun _ _ _ _ _ _ _ h => by simp [Launch.initial] at h
    delivBUnique := fun _ _ _ _ _ _ _ h => by simp [Launch.initial] at h
    delivA_not_pend := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    delivB_not_pend := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    initAfterProdWait := fun _ _ _ _ h => by simp [Launch.initial] at h
    prodWaitDone := fun by_ bx h => by rw [hpw0] at h; cases h
    prodWaitConsArrCount := fun _ _ _ _ h => by simp [Launch.initial] at h
    consWaitAfterDeliv := fun _ _ _ _ h => by simp [Launch.initial] at h
    consWaitDone := fun by_ bx h => by rw [hcw0] at h; cases h
    gemmAfterConsWait := fun _ _ _ _ h => by simp [Launch.initial] at h
    consArrAfterConsWait := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    gemmBeforeConsArr := fun _ _ _ _ _ _ h => by simp [Launch.initial] at h
    delivA_present := fun _ _ _ _ h => by simp [Launch.initial, tmaADeliv] at h
    delivB_present := fun _ _ _ _ h => by simp [Launch.initial, tmaBDeliv] at h
    delivA_lt := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    delivB_lt := fun _ _ _ _ _ h => by simp [Launch.initial] at h
    noGemmAtCurrentEpoch := fun _ _ _ _ _ h => by simp [Launch.initial] at h
  }

/-! ### Preservation Helper: `WsInv` under `step.segment` -/

private theorem or_inr_step {P Q : Prop} (h : Q) : P ∨ Q := Or.inr h

private theorem wsOccShape_copyOut {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    WsOccShape cfg r (.segment (cfg.consActor by_ bx) (cfg.cLocalRegion by_ bx).cells
      ((cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).writes wsDummyState)) :=
  or_inr_step (or_inr_step (or_inr_step (or_inr_step (Or.inl ⟨by_, bx, rfl⟩))))

private theorem written_of_cTile {cfg : GemmConfig} {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    {p : Addr} (hp : p ∈ (cfg.cTileRegion by_ bx).addrs) : cfg.WrittenByGemm p :=
  or_inr_step (or_inr_step (or_inr_step (or_inr_step ⟨by_, bx, hp⟩)))

theorem wsInv_step_segment {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC}
    (inv : WsInv cfg r A B init s)
    {a : Agent} {pc : WsPC} {seg : Segment} {mem : DistState}
    (atPC : s.pc a = some (.ready pc))
    (code : seg = ((wsGemmLaunch cfg r).program a).segment pc)
    (owner : seg.agent = a)
    (access : ∀ p, p ∈ seg.reads s.mem ∪ seg.writes s.mem →
      AccessibleAt (wsGemmLaunch cfg r).symm a p ∧ ¬ InFlight s.trace p)
    (success : seg.run s.mem = some mem) :
    WsInv cfg r A B init { s with
      mem := mem
      history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
      pc := Function.update s.pc a (((wsGemmLaunch cfg r).program a).next pc s.mem).cursor } := by
  let t : Config WsPC := { s with
    mem := mem
    history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)]
    pc := Function.update s.pc a (((wsGemmLaunch cfg r).program a).next pc s.mem).cursor }
  have hst : step (wsGemmLaunch cfg r) s (.agent a) t :=
    step.segment atPC code owner access success
  have hcur' : WsCursorShape cfg r t := by
    have hb : WsBasicInv cfg r s := ⟨inv.cursor, fun x hx => by
      rcases inv.histShape x hx with h | h | h | h | h | h | h | h | h
      · exact Or.inl h
      · obtain ⟨by_, bx, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
      · obtain ⟨by_, bx, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
      · obtain ⟨by_, bx, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
      · obtain ⟨by_, bx, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
      · obtain ⟨by_, bx, sl, rfl⟩ := h; exact Or.inr (Or.inl ⟨by_, bx, _, _, rfl⟩)
      · exact Or.inr (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
      · exact or_inr_step (or_inr_step (or_inr_step (or_inr_step h))),
      fun o ho => by
        obtain ⟨by_, bx, ko, hlt, hown, hval, _, htr⟩ := inv.pendValid o ho
        exact ⟨by_, bx, ko, hlt, hown, htr.elim (Or.inl ·.1) (Or.inr ·.1), hval⟩⟩
    exact (wsBasicInv_step hb hst).cursor
  -- Segment steps never change tmaADeliv, tmaBDeliv, pending, or isConsArr count!
  have hdelivA_eq : ∀ by' bx' sl, tmaADeliv cfg t by' bx' sl = tmaADeliv cfg s by' bx' sl := fun _ _ _ => by
    simp [t, tmaADeliv, List.countP_append, isDelivA]
  have hdelivB_eq : ∀ by' bx' sl, tmaBDeliv cfg t by' bx' sl = tmaBDeliv cfg s by' bx' sl := fun _ _ _ => by
    simp [t, tmaBDeliv, List.countP_append, isDelivB]
  have hconsArr_eq : ∀ by' bx' sl,
      t.history.countP (isConsArr cfg r by' bx' sl) = s.history.countP (isConsArr cfg r by' bx' sl) := fun _ _ _ => by
    simp [t, List.countP_append, isConsArr_segment]
  have hseg_sound : seg.FootprintSound := by
    rw [code]; exact (wsGemmLaunch_soundLaunch cfg r).footprints a pc
  -- Determine whether a is a producer or a consumer
  have ha : (∃ by_ bx, a = cfg.prodActor by_ bx) ∨ (∃ by_ bx, a = cfg.consActor by_ bx) := by
    by_contra h; push Not at h
    rw [inv.cursor.1 a (fun by_ bx => ⟨h.1 by_ bx, h.2 by_ bx⟩)] at atPC; cases atPC
  -- In EVERY case of segment: pIter, pPastWait, pPastIssueA, pPastIssueB, cIter, cPastWait are UNCHANGED!
  -- Only cCleared, cPastGemm (on consGemm), and mem change!
  have hmem_bar : ∀ by' bx' sl,
      mem.cell (cfg.fullBar by' bx' sl) = s.mem.cell (cfg.fullBar by' bx' sl) ∧
      mem.cell (cfg.emptyBar by' bx' sl) = s.mem.cell (cfg.emptyBar by' bx' sl) := by
    intro by' bx' sl
    have hnot : ∀ p, p.space = .barrier (cfg.cta by' bx') → p ∉ seg.writes s.mem := by
      intro p hsp hp
      rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
      · have hseg : seg = emptySegment (cfg.prodActor by_ bx) := by
          simpa [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram] using code
        rw [hseg] at hp; exact hp
      · have hcur := inv.cursor.2.2 by_ bx; rw [atPC] at hcur
        cases pc with
        | consWait ko =>
          simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
          rw [code] at hp
          split_ifs at hp
          · rcases hp with h | h
            · have := space_of_mem_addrs (mem_cells.1 h); simp [GemmConfig.cLocalRegion, hsp] at this
            · have := space_of_mem_addrs (mem_cells.1 h); simp [GemmConfig.cTileRegion, hsp] at this
          · have := space_of_mem_addrs (mem_cells.1 (cfg.clearContract_writes_subset (cfg.consActor by_ bx) by_ bx s.mem hp))
            simp [GemmConfig.cLocalRegion, hsp] at this
          · exact hp
          · have := space_of_mem_addrs (mem_cells.1 (copyContract_writes_subset .triv
              (cfg.consActor by_ bx) (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx) s.mem hp))
            simp [GemmConfig.cTileRegion, hsp] at this
        | consGemm ko =>
          simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
          rw [code] at hp
          dsimp only [GemmConfig.tileGemmContract, Contract.segment] at hp
          have hw : p ∈ (cfg.cLocalRegion by_ bx).cells :=
            gemmContract_writes_subset supportConservative (cfg.consActor by_ bx)
              (cfg.aSharedRegion by_ bx (cfg.slot ko)) (cfg.bSharedRegion by_ bx (cfg.slot ko))
              (cfg.cLocalRegion by_ bx) [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN]
              Bool.false Bool.false Bool.false s.mem hp
          have := space_of_mem_addrs (mem_cells.1 hw)
          simp [GemmConfig.cLocalRegion, hsp] at this
        | _ => exact False.elim hcur
    exact ⟨Segment.frame hseg_sound success (hnot _ rfl), Segment.frame hseg_sound success (hnot _ rfl)⟩
  have hmem_non_c : ∀ p,
      (∀ by' bx', p ∉ (cfg.cLocalRegion by' bx').cells ∧ p ∉ (cfg.cTileRegion by' bx').cells) →
      mem.cell p = s.mem.cell p := by
    intro p hnp
    apply Segment.frame hseg_sound success
    intro hp
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · have hseg : seg = emptySegment (cfg.prodActor by_ bx) := by
        simpa [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram] using code
      rw [hseg] at hp; exact hp
    · have hcur := inv.cursor.2.2 by_ bx; rw [atPC] at hcur
      cases pc with
      | consWait ko =>
        simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
        rw [code] at hp
        split_ifs at hp
        · rcases hp with h | h
          · exact (hnp by_ bx).1 h
          · exact (hnp by_ bx).2 h
        · exact (hnp by_ bx).1 (cfg.clearContract_writes_subset (cfg.consActor by_ bx) by_ bx s.mem hp)
        · exact hp
        · exact (hnp by_ bx).2 (copyContract_writes_subset .triv (cfg.consActor by_ bx)
            (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx) s.mem hp)
      | consGemm ko =>
        simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
        rw [code] at hp
        dsimp only [GemmConfig.tileGemmContract, Contract.segment] at hp
        exact (hnp by_ bx).1 (gemmContract_writes_subset supportConservative (cfg.consActor by_ bx)
          (cfg.aSharedRegion by_ bx (cfg.slot ko)) (cfg.bSharedRegion by_ bx (cfg.slot ko))
          (cfg.cLocalRegion by_ bx) [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN]
          Bool.false Bool.false Bool.false s.mem hp)
      | _ => exact False.elim hcur
  -- All producer/consumer iteration & wait extractors are preserved!
  have hpIter_eq : ∀ by' bx', pIter cfg t by' bx' = pIter cfg s by' bx' := by
    intro by' bx'
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · by_cases heq : cfg.prodActor by' bx' = cfg.prodActor by_ bx
      · obtain ⟨rfl, rfl⟩ := group_cta_inj heq
        have hcur := inv.cursor.2.1 by' bx'; rw [atPC] at hcur
        dsimp only [t, pIter]; rw [Function.update_self, atPC]
        cases pc with
        | prodWait ko =>
          simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram]
          split_ifs with hlt
          · simp [Next.cursor]
          · simp [Next.cursor]; omega
        | prodIssueA ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | prodIssueB ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | prodArrive ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | _ => exact False.elim hcur
      · simp [t, pIter, Function.update_of_ne heq]
    · simp [t, pIter, Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx)]
  have hpWait_eq : ∀ by' bx', pPastWait cfg t by' bx' = pPastWait cfg s by' bx' := by
    intro by' bx'
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · by_cases heq : cfg.prodActor by' bx' = cfg.prodActor by_ bx
      · obtain ⟨rfl, rfl⟩ := group_cta_inj heq
        have hcur := inv.cursor.2.1 by' bx'; rw [atPC] at hcur
        dsimp only [t, pPastWait]; rw [Function.update_self, atPC]
        cases pc with
        | prodWait ko =>
          simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram]
          split_ifs <;> simp [Next.cursor]
        | prodIssueA ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | prodIssueB ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | prodArrive ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | _ => exact False.elim hcur
      · simp [t, pPastWait, Function.update_of_ne heq]
    · simp [t, pPastWait, Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx)]
  have hpIssA_eq : ∀ by' bx', pPastIssueA cfg t by' bx' = pPastIssueA cfg s by' bx' := by
    intro by' bx'
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · by_cases heq : cfg.prodActor by' bx' = cfg.prodActor by_ bx
      · obtain ⟨rfl, rfl⟩ := group_cta_inj heq
        have hcur := inv.cursor.2.1 by' bx'; rw [atPC] at hcur
        dsimp only [t, pPastIssueA]; rw [Function.update_self, atPC]
        cases pc with
        | prodWait ko =>
          simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram]
          split_ifs <;> simp [Next.cursor]
        | prodIssueA ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | prodIssueB ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | prodArrive ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | _ => exact False.elim hcur
      · simp [t, pPastIssueA, Function.update_of_ne heq]
    · simp [t, pPastIssueA, Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx)]
  have hpIssB_eq : ∀ by' bx', pPastIssueB cfg t by' bx' = pPastIssueB cfg s by' bx' := by
    intro by' bx'
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · by_cases heq : cfg.prodActor by' bx' = cfg.prodActor by_ bx
      · obtain ⟨rfl, rfl⟩ := group_cta_inj heq
        have hcur := inv.cursor.2.1 by' bx'; rw [atPC] at hcur
        dsimp only [t, pPastIssueB]; rw [Function.update_self, atPC]
        cases pc with
        | prodWait ko =>
          simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram]
          split_ifs <;> simp [Next.cursor]
        | prodIssueA ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | prodIssueB ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | prodArrive ko => simp [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram, Next.cursor]
        | _ => exact False.elim hcur
      · simp [t, pPastIssueB, Function.update_of_ne heq]
    · simp [t, pPastIssueB, Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx)]
  have hcIter_eq : ∀ by' bx', cIter cfg t by' bx' = cIter cfg s by' bx' := by
    intro by' bx'
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · simp [t, cIter, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm]
    · by_cases heq : cfg.consActor by' bx' = cfg.consActor by_ bx
      · obtain ⟨rfl, rfl⟩ := group_cta_inj heq
        have hcur := inv.cursor.2.2 by' bx'; rw [atPC] at hcur
        dsimp only [t, cIter]; rw [Function.update_self, atPC]
        cases pc with
        | consWait ko =>
          simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram]
          split_ifs with hlt
          · simp [Next.cursor]
          · simp [Next.cursor]; omega
        | consGemm ko => simp [wsGemmLaunch, GemmConfig.consActor, wsConsProgram, Next.cursor]
        | _ => exact False.elim hcur
      · simp [t, cIter, Function.update_of_ne heq]
  have hcWait_eq : ∀ by' bx', cPastWait cfg t by' bx' = cPastWait cfg s by' bx' := by
    intro by' bx'
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · simp [t, cPastWait, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm]
    · by_cases heq : cfg.consActor by' bx' = cfg.consActor by_ bx
      · obtain ⟨rfl, rfl⟩ := group_cta_inj heq
        have hcur := inv.cursor.2.2 by' bx'; rw [atPC] at hcur
        dsimp only [t, cPastWait]; rw [Function.update_self, atPC]
        cases pc with
        | consWait ko =>
          simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram]
          split_ifs <;> simp [Next.cursor]
        | consGemm ko => simp [wsGemmLaunch, GemmConfig.consActor, wsConsProgram, Next.cursor]
        | _ => exact False.elim hcur
      · simp [t, cPastWait, Function.update_of_ne heq]
  have hpArr_eq : ∀ by' bx' sl, pArr cfg t by' bx' sl = pArr cfg s by' bx' sl := fun _ _ _ => by
    unfold pArr; rw [hpIter_eq]
  have hpW_eq : ∀ by' bx' sl, pWait cfg t by' bx' sl = pWait cfg s by' bx' sl := fun _ _ _ => by
    unfold pWait; rw [hpIter_eq, hpWait_eq]
  have htA_eq : ∀ by' bx' sl, tmaAIssued cfg t by' bx' sl = tmaAIssued cfg s by' bx' sl := fun _ _ _ => by
    unfold tmaAIssued; rw [hpIter_eq, hpIssA_eq]
  have htB_eq : ∀ by' bx' sl, tmaBIssued cfg t by' bx' sl = tmaBIssued cfg s by' bx' sl := fun _ _ _ => by
    unfold tmaBIssued; rw [hpIter_eq, hpIssB_eq]
  have hcArr_eq : ∀ by' bx' sl, cArr cfg t by' bx' sl = cArr cfg s by' bx' sl := fun _ _ _ => by
    unfold cArr; rw [hcIter_eq]
  have hcW_eq : ∀ by' bx' sl, cWait cfg t by' bx' sl = cWait cfg s by' bx' sl := fun _ _ _ => by
    unfold cWait; rw [hcIter_eq, hcWait_eq]
  have hvalF_eq : ∀ by' bx' sl, valFull cfg t by' bx' sl = valFull cfg s by' bx' sl := fun _ _ _ => by
    unfold valFull; rw [hpArr_eq, hdelivA_eq, hdelivB_eq]
  have hvalE_eq : ∀ by' bx' sl, valEmpty cfg t by' bx' sl = valEmpty cfg s by' bx' sl := fun _ _ _ => by
    unfold valEmpty; rw [hcArr_eq]
  -- Helper: the new occurrence at s.history.length is a `.segment`
  have hnew_shape : WsOccShape cfg r (.segment a (seg.reads s.mem) (seg.writes s.mem)) := by
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · have hseg : seg = emptySegment (cfg.prodActor by_ bx) := by
        simpa [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram] using code
      rw [hseg]; exact Or.inl ⟨by_, bx, rfl⟩
    · have hcur := inv.cursor.2.2 by_ bx; rw [atPC] at hcur
      cases pc with
      | consWait ko =>
        simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
        rw [code]
        split_ifs
        · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, rfl⟩)))
        · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, rfl⟩))
        · exact Or.inr (Or.inl ⟨by_, bx, rfl⟩)
        · exact wsOccShape_copyOut by_ bx
      | consGemm ko =>
        simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
        rw [code]
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨by_, bx, cfg.slot ko, rfl⟩)))))
      | _ => exact False.elim hcur
  -- Now construct `WsInv` for `t`
  refine {
    cursor := hcur'
    histShape := fun x hx => by
      rw [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact inv.histShape x hx
      · exact hnew_shape
    fullBarMem := fun by' bx' sl => by
      rw [hvalF_eq, (hmem_bar by' bx' sl).1]; exact inv.fullBarMem by' bx' sl
    emptyBarMem := fun by' bx' sl => by
      rw [hvalE_eq, (hmem_bar by' bx' sl).2]; exact inv.emptyBarMem by' bx' sl
    pendACount := fun by' bx' sl => by
      rw [hdelivA_eq, htA_eq]; exact inv.pendACount by' bx' sl
    pendBCount := fun by' bx' sl => by
      rw [hdelivB_eq, htB_eq]; exact inv.pendBCount by' bx' sl
    cArr_le_pArr := fun by' bx' sl => by rw [hcArr_eq, hpArr_eq]; exact inv.cArr_le_pArr by' bx' sl
    cArr_le_delivA := fun by' bx' sl => by rw [hcArr_eq, hdelivA_eq]; exact inv.cArr_le_delivA by' bx' sl
    cArr_le_delivB := fun by' bx' sl => by rw [hcArr_eq, hdelivB_eq]; exact inv.cArr_le_delivB by' bx' sl
    pWait_le_cArr := fun by' bx' sl => by rw [hpW_eq, hcArr_eq]; exact inv.pWait_le_cArr by' bx' sl
    cWait_le_pArr := fun by' bx' sl => by rw [hcW_eq, hpArr_eq]; exact inv.cWait_le_pArr by' bx' sl
    cWait_le_delivA := fun by' bx' sl => by rw [hcW_eq, hdelivA_eq]; exact inv.cWait_le_delivA by' bx' sl
    cWait_le_delivB := fun by' bx' sl => by rw [hcW_eq, hdelivB_eq]; exact inv.cWait_le_delivB by' bx' sl
    pendValid := fun o ho => by
      obtain ⟨by', bx', ko, hlt, hown, hval, hstlt, htr⟩ := inv.pendValid o ho
      refine ⟨by', bx', ko, hlt, hown, hval, by simp; omega, ?_⟩
      rcases htr with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
      · exact Or.inl ⟨h1, by rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htA_eq]; exact h3⟩
      · exact Or.inr ⟨h1, by rw [getElem?_snoc_lt hstlt]; exact h2, by rw [htB_eq]; exact h3⟩
    a_const := fun i hi j hj => by
      rw [hmem_non_c _ (fun by' bx' => ⟨fun h => cfg.aGlobalAddr_not_written i j (Or.inr (Or.inr (Or.inl ⟨by', bx', mem_cells.1 h⟩))),
        fun h => cfg.aGlobalAddr_not_written i j (written_of_cTile (mem_cells.1 h))⟩)]
      exact inv.a_const i hi j hj
    b_const := fun i hi j hj => by
      rw [hmem_non_c _ (fun by' bx' => ⟨fun h => cfg.bGlobalAddr_not_written i j (Or.inr (Or.inr (Or.inl ⟨by', bx', mem_cells.1 h⟩))),
        fun h => cfg.bGlobalAddr_not_written i j (written_of_cTile (mem_cells.1 h))⟩)]
      exact inv.b_const i hi j hj
    frame := fun p hp => by
      rw [hmem_non_c p (fun by' bx' => ⟨fun h => hp (Or.inr (Or.inr (Or.inl ⟨by', bx', mem_cells.1 h⟩))),
        fun h => hp (written_of_cTile (mem_cells.1 h))⟩)]
      exact inv.frame p hp
    aSharedVal := fun by' bx' sl hpos hp0 m hm k hk => by
      rw [hdelivA_eq] at hpos ⊢
      rw [hmem_non_c _ (fun by'' bx'' => ⟨fun h => by
          have hsp := space_of_mem_addrs (mem_cells.1 h)
          simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.cLocalRegion] at hsp,
        fun h => by
          have hsp := space_of_mem_addrs (mem_cells.1 h)
          simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.cTileRegion] at hsp⟩)]
      exact inv.aSharedVal by' bx' sl hpos hp0 m hm k hk
    bSharedVal := fun by' bx' sl hpos hp0 k hk n hn => by
      rw [hdelivB_eq] at hpos ⊢
      rw [hmem_non_c _ (fun by'' bx'' => ⟨fun h => by
          have hsp := space_of_mem_addrs (mem_cells.1 h)
          simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.cLocalRegion] at hsp,
        fun h => by
          have hsp := space_of_mem_addrs (mem_cells.1 h)
          simp [GemmConfig.bSharedRegion, Region.addrAt, GemmConfig.cTileRegion] at hsp⟩)]
      exact inv.bSharedVal by' bx' sl hpos hp0 k hk n hn
    cLocalVal := fun by' bx' hclr m hm n hn => by
      rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
      · have hseg : seg = emptySegment (cfg.prodActor by_ bx) := by
          simpa [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram] using code
        rw [hseg] at success; cases success
        have hpc_eq : t.pc (cfg.consActor by' bx') = s.pc (cfg.consActor by' bx') :=
          Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm _ s.pc
        have hclr' : cCleared cfg s by' bx' = Bool.true := by
          change cCleared cfg t by' bx' = Bool.true at hclr
          simpa [cCleared, hpc_eq] using hclr
        have hgd' : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
          simp [cGemmDone, cIter, cPastGemm, hpc_eq]
        rw [hgd']; exact inv.cLocalVal by' bx' hclr' m hm n hn
      · by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          have hcur := inv.cursor.2.2 by' bx'; rw [atPC] at hcur
          cases pc with
          | consWait ko =>
            simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
            rw [code] at success
            by_cases hko0 : ko = 0
            · subst hko0
              by_cases hK0 : cfg.numK = 0
              · simp only [↓reduceIte, hK0] at success
                unfold clearThenStoreSegment clearThenStoreRun at success
                simp only [Option.bind_eq_some_iff] at success
                obtain ⟨σ₀, hcl, hco⟩ := success
                have hfr : mem.cell ((cfg.cLocalRegion by' bx').addrAt [m, n]) =
                    σ₀.cell ((cfg.cLocalRegion by' bx').addrAt [m, n]) := by
                  apply (copyContract_sound .triv _ _ _).frame hco
                  intro hw; have hsp := space_of_mem_addrs (mem_cells.1 (copyContract_writes_subset .triv _ _ _ _ hw))
                  simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.cTileRegion] at hsp
                have hgd : cGemmDone cfg t by' bx' = 0 := by
                  simp [t, cGemmDone, cIter, cPastGemm, wsGemmLaunch, GemmConfig.consActor, wsConsProgram, hK0, Next.cursor]
                rw [hfr, cfg.clearContract_read hcl hm hn, hgd, cfg.partialTileSum_zero]; rfl
              · simp only [↓reduceIte, hK0] at success
                have hgd : cGemmDone cfg t by' bx' = 0 := by
                  have hlt0 : 0 < cfg.numK := Nat.pos_of_ne_zero hK0
                  simp [t, cGemmDone, cIter, cPastGemm, wsGemmLaunch, GemmConfig.consActor, wsConsProgram, hlt0, Next.cursor]
                rw [cfg.clearContract_read success hm hn, hgd, cfg.partialTileSum_zero]; rfl
            · have hclrS : cCleared cfg s by' bx' = Bool.true := by
                simp [cCleared, atPC, hko0]
              have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
                have hcpg : cPastGemm cfg t by' bx' = cPastGemm cfg s by' bx' := by
                  dsimp only [t, cPastGemm]
                  rw [Function.update_self, atPC]
                  simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram]
                  split_ifs <;> simp [Next.cursor]
                unfold cGemmDone
                rw [hcIter_eq by' bx', hcpg]
              rw [hgd]
              by_cases hlt : ko < cfg.numK
              · simp only [hko0, ↓reduceIte, hlt] at success
                cases success
                exact inv.cLocalVal by' bx' hclrS m hm n hn
              · simp only [hko0, ↓reduceIte, hlt] at success
                have hfr : mem.cell ((cfg.cLocalRegion by' bx').addrAt [m, n]) =
                    s.mem.cell ((cfg.cLocalRegion by' bx').addrAt [m, n]) := by
                  apply (copyContract_sound .triv _ _ _).frame success
                  intro hw; have hsp := space_of_mem_addrs (mem_cells.1 (copyContract_writes_subset .triv _ _ _ _ hw))
                  simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.cTileRegion] at hsp
                rw [hfr]; exact inv.cLocalVal by' bx' hclrS m hm n hn
          | consGemm ko =>
            simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
            rw [code] at success
            have hclrS : cCleared cfg s by' bx' = Bool.true := by simp [cCleared, atPC]
            have hgdS : cGemmDone cfg s by' bx' = ko := by simp [cGemmDone, cIter, cPastGemm, atPC]
            have hgdT : cGemmDone cfg t by' bx' = ko + 1 := by
              simp [t, cGemmDone, cIter, cPastGemm, wsGemmLaunch, GemmConfig.consActor, wsConsProgram, Next.cursor]
            -- Prove aSharedRegion[slot ko] and bSharedRegion[slot ko] hold exact tile ko!
            have hcW : cWait cfg s by' bx' (cfg.slot ko) = ko / cfg.stages + 1 := by
              unfold cWait; simp [cIter, cPastWait, atPC, uses_slot ko (cfg.slot ko) rfl]
            have hcArr : cArr cfg s by' bx' (cfg.slot ko) = ko / cfg.stages := by
              unfold cArr; simp [cIter, atPC, uses_slot ko (cfg.slot ko) rfl]
            have hdA_ge := inv.cWait_le_delivA by' bx' (cfg.slot ko)
            have hdB_ge := inv.cWait_le_delivB by' bx' (cfg.slot ko)
            have hpW_le := inv.pWait_le_cArr by' bx' (cfg.slot ko)
            have hAI_le := tmaAIssued_le_pWait inv.cursor by' bx' (cfg.slot ko)
            have hBI_le := tmaBIssued_le_tmaAIssued inv.cursor by' bx' (cfg.slot ko)
            have hpA := inv.pendACount by' bx' (cfg.slot ko)
            have hpB := inv.pendBCount by' bx' (cfg.slot ko)
            have hdA_eq : tmaADeliv cfg s by' bx' (cfg.slot ko) = ko / cfg.stages + 1 := by omega
            have hdB_eq : tmaBDeliv cfg s by' bx' (cfg.slot ko) = ko / cfg.stages + 1 := by omega
            have hpendA0 : s.pending.countP (isPendA cfg by' bx' (cfg.slot ko)) = 0 := by omega
            have hpendB0 : s.pending.countP (isPendB cfg by' bx' (cfg.slot ko)) = 0 := by omega
            have hko_eq : (cfg.slot ko).val + (tmaADeliv cfg s by' bx' (cfg.slot ko) - 1) * cfg.stages = ko := by
              rw [hdA_eq, Nat.add_sub_cancel]; exact slot_mul_eq ko
            have hkoB_eq : (cfg.slot ko).val + (tmaBDeliv cfg s by' bx' (cfg.slot ko) - 1) * cfg.stages = ko := by
              rw [hdB_eq, Nat.add_sub_cancel]; exact slot_mul_eq ko
            have hAsh : ∀ kk < cfg.BK,
                s.mem.cell ((cfg.aSharedRegion by' bx' (cfg.slot ko)).addrAt [m, kk]) =
                  .of .fp16 (some (A (by'.val * cfg.BM + m) (ko * cfg.BK + kk))) := fun kk hkk => by
              have := inv.aSharedVal by' bx' (cfg.slot ko) (by omega) hpendA0 m hm kk hkk
              simpa only [hko_eq] using this
            have hBsh : ∀ kk < cfg.BK,
                s.mem.cell ((cfg.bSharedRegion by' bx' (cfg.slot ko)).addrAt [kk, n]) =
                  .of .fp16 (some (B (ko * cfg.BK + kk) (bx'.val * cfg.BN + n))) := fun kk hkk => by
              have := inv.bSharedVal by' bx' (cfg.slot ko) (by omega) hpendB0 kk hkk n hn
              simpa only [hkoB_eq] using this
            have hprev := inv.cLocalVal by' bx' hclrS m hm n hn
            rw [hgdS] at hprev
            have hG := gemmContract_read success (cfg.tileGemmContract_dims by' bx' (cfg.slot ko)) hm hn
            rw [hG]
            simp only [Bool.false_eq_true, ↓reduceIte]
            rw [hprev,
              cfg.gemmDot_eq_tileDot A B by' bx' (cfg.slot ko) ko m n s.mem hAsh hBsh,
              hgdT, cfg.partialTileSum_succ]
            simp [accumCell, realValue]; rfl
          | _ => exact False.elim hcur
        · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          have hpc_eq : t.pc (cfg.consActor by' bx') = s.pc (cfg.consActor by' bx') :=
            Function.update_of_ne hne _ s.pc
          have hclrS : cCleared cfg s by' bx' = Bool.true := by
            change cCleared cfg t by' bx' = Bool.true at hclr
            simpa [cCleared, hpc_eq] using hclr
          have hgd : cGemmDone cfg t by' bx' = cGemmDone cfg s by' bx' := by
            simp [cGemmDone, cIter, cPastGemm, hpc_eq]
          rw [hgd]
          have hfr : mem.cell ((cfg.cLocalRegion by' bx').addrAt [m, n]) =
              s.mem.cell ((cfg.cLocalRegion by' bx').addrAt [m, n]) := by
            apply Segment.frame hseg_sound success
            intro hw
            have hcur := inv.cursor.2.2 by_ bx; rw [atPC] at hcur
            have hmem' : (cfg.cLocalRegion by' bx').addrAt [m, n] ∈ (cfg.cLocalRegion by' bx').addrs :=
              cfg.mem_cLocalRegion_addrs.2 ⟨m, n, hm, hn, rfl⟩
            cases pc with
            | consWait ko =>
              simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
              rw [code] at hw; split_ifs at hw
              · rcases hw with h | h
                · exact heq (cfg.cLocalRegion_disjoint hmem' (mem_cells.1 h))
                · have hsp := space_of_mem_addrs (mem_cells.1 h)
                  simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.cTileRegion] at hsp
              · exact heq (cfg.cLocalRegion_disjoint hmem' (mem_cells.1 (cfg.clearContract_writes_subset (cfg.consActor by_ bx) by_ bx s.mem hw)))
              · exact hw
              · have hsp := space_of_mem_addrs (mem_cells.1 (copyContract_writes_subset .triv (cfg.consActor by_ bx)
                  (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx) s.mem hw))
                simp [GemmConfig.cLocalRegion, Region.addrAt, GemmConfig.cTileRegion] at hsp
            | consGemm ko =>
              simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
              rw [code] at hw
              dsimp only [GemmConfig.tileGemmContract, Contract.segment] at hw
              exact heq (cfg.cLocalRegion_disjoint hmem' (mem_cells.1 (gemmContract_writes_subset supportConservative
                (cfg.consActor by_ bx) (cfg.aSharedRegion by_ bx (cfg.slot ko)) (cfg.bSharedRegion by_ bx (cfg.slot ko))
                (cfg.cLocalRegion by_ bx) [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN]
                Bool.false Bool.false Bool.false s.mem hw)))
            | _ => exact False.elim hcur
          rw [hfr]; exact inv.cLocalVal by' bx' hclrS m hm n hn
    cGlobalDone := fun by' bx' hdone m hm n hn => by
      rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
      · have hseg : seg = emptySegment (cfg.prodActor by_ bx) := by
          simpa [wsGemmLaunch, GemmConfig.prodActor, wsProdProgram] using code
        rw [hseg] at success; cases success
        have hpc_eq : t.pc (cfg.consActor by' bx') = s.pc (cfg.consActor by' bx') :=
          Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm _ s.pc
        rw [hpc_eq] at hdone
        exact inv.cGlobalDone by' bx' hdone m hm n hn
      · by_cases heq : by' = by_ ∧ bx' = bx
        · obtain ⟨rfl, rfl⟩ := heq
          have hcur := inv.cursor.2.2 by' bx'; rw [atPC] at hcur
          cases pc with
          | consWait ko =>
            simp only [Function.update_self, wsGemmLaunch, GemmConfig.consActor,
              GemmConfig.findCta_cta, wsConsProgram] at hdone
            split_ifs at hdone with hlt
            · simp [Next.cursor] at hdone
            · have hko : ko = cfg.numK := by omega
              subst hko
              simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
              rw [code] at success
              by_cases hK0 : cfg.numK = 0
              · simp only [hK0, ↓reduceIte] at success
                rw [clearThenStoreRun_read cfg by' bx' success hm hn]
                simp [GemmConfig.matmulSpec, GemmConfig.K, hK0]
              · have hne0 : cfg.numK ≠ 0 := hK0
                simp only [hne0, ↓reduceIte, lt_irrefl] at success
                have hclrS : cCleared cfg s by' bx' = Bool.true := by simp [cCleared, atPC, hne0]
                have hgdS : cGemmDone cfg s by' bx' = cfg.numK := by simp [cGemmDone, cIter, cPastGemm, atPC]
                have hC := inv.cLocalVal by' bx' hclrS m hm n hn
                rw [hgdS, cfg.partialTileSum_numK_eq_matmulSpec] at hC
                have hselS : (cfg.cLocalRegion by' bx').select ([m, n].map fun i => .point (Int.ofNat i)) =
                    .ok { cfg.cLocalRegion by' bx' with base := (cfg.cLocalRegion by' bx').addrAt [m, n], axes := [] } :=
                  select_points.2 ⟨by simp [GemmConfig.cLocalRegion, Region.extents, denseAxes, inBounds, hm, hn], rfl⟩
                have hselD : (cfg.cTileRegion by' bx').select ([m, n].map fun i => .point (Int.ofNat i)) =
                    .ok { cfg.cTileRegion by' bx' with base := (cfg.cTileRegion by' bx').addrAt [m, n], axes := [] } :=
                  select_points.2 ⟨by simp [GemmConfig.cTileRegion, Region.extents, inBounds, hm, hn], rfl⟩
                have hrd := copyContract_read_store .triv (cfg.consActor by' bx')
                  (sf := .fp32) (df := .fp16) rfl rfl rfl success hselS hselD
                dsimp only at hrd
                rw [← cfg.cTileRegion_addrAt, hrd, hC]
                simp [accumCell, readFloat, floatCell, RoundingModel.triv, MemCell.readAs, MemCell.of,
                  FloatDType.toWithBot]
          | consGemm ko =>
            simp [wsGemmLaunch, GemmConfig.consActor, wsConsProgram, Next.cursor] at hdone
          | _ => exact False.elim hcur
        · have hne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
            have ⟨h1, h2⟩ := group_cta_inj h; exact heq ⟨h1, h2⟩
          have hpc_eq : t.pc (cfg.consActor by' bx') = s.pc (cfg.consActor by' bx') :=
            Function.update_of_ne hne _ s.pc
          rw [hpc_eq] at hdone
          have hfr : mem.cell (cfg.cGlobalAddr (by'.val * cfg.BM + m) (bx'.val * cfg.BN + n)) =
              s.mem.cell (cfg.cGlobalAddr (by'.val * cfg.BM + m) (bx'.val * cfg.BN + n)) := by
            apply Segment.frame hseg_sound success
            intro hw
            have hcur := inv.cursor.2.2 by_ bx; rw [atPC] at hcur
            have hmem' : cfg.cGlobalAddr (by'.val * cfg.BM + m) (bx'.val * cfg.BN + n) ∈
                (cfg.cTileRegion by' bx').addrs := by
              rw [← cfg.cTileRegion_addrAt]; exact cfg.mem_cTileRegion_addrs.2 ⟨m, n, hm, hn, rfl⟩
            cases pc with
            | consWait ko =>
              simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
              rw [code] at hw; split_ifs at hw
              · rcases hw with h | h
                · have hsp := space_of_mem_addrs (mem_cells.1 h)
                  simp [GemmConfig.cGlobalAddr, GemmConfig.cLocalRegion] at hsp
                · exact heq (cfg.cTileRegion_disjoint hmem' (mem_cells.1 h))
              · have hsp := space_of_mem_addrs (mem_cells.1 (cfg.clearContract_writes_subset (cfg.consActor by_ bx) by_ bx s.mem hw))
                simp [GemmConfig.cGlobalAddr, GemmConfig.cLocalRegion] at hsp
              · exact hw
              · exact heq (cfg.cTileRegion_disjoint hmem' (mem_cells.1 (copyContract_writes_subset .triv (cfg.consActor by_ bx)
                  (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx) s.mem hw)))
            | consGemm ko =>
              simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
              rw [code] at hw
              dsimp only [GemmConfig.tileGemmContract, Contract.segment] at hw
              have hsp := space_of_mem_addrs (mem_cells.1 (gemmContract_writes_subset supportConservative
                (cfg.consActor by_ bx) (cfg.aSharedRegion by_ bx (cfg.slot ko)) (cfg.bSharedRegion by_ bx (cfg.slot ko))
                (cfg.cLocalRegion by_ bx) [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN]
                Bool.false Bool.false Bool.false s.mem hw))
              simp [GemmConfig.cGlobalAddr, GemmConfig.cLocalRegion] at hsp
            | _ => exact False.elim hcur
          rw [hfr]; exact inv.cGlobalDone by' bx' hdone m hm n hn
    consArrCount := fun by' bx' sl => by
      rw [hconsArr_eq, hcArr_eq]; exact inv.consArrCount by' bx' sl
    delivAValid := fun i by' bx' ko st hi => by
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨hlt, hi⟩ | ⟨_, hEq⟩
      · obtain ⟨hst, hko, hget⟩ := inv.delivAValid i by' bx' ko st hi
        exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlt)]; exact hget⟩
      · cases hEq
    delivBValid := fun i by' bx' ko st hi => by
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨hlt, hi⟩ | ⟨_, hEq⟩
      · obtain ⟨hst, hko, hget⟩ := inv.delivBValid i by' bx' ko st hi
        exact ⟨hst, hko, by rw [getElem?_snoc_lt (Nat.lt_trans hst hlt)]; exact hget⟩
      · cases hEq
    delivAUnique := fun i j by' bx' ko st₁ st₂ hi hj => by
      rw [getElem?_snoc_iff] at hi hj
      rcases hi with ⟨_, hi⟩ | ⟨_, h⟩ <;> [skip; cases h]
      rcases hj with ⟨_, hj⟩ | ⟨_, h⟩ <;> [skip; cases h]
      exact inv.delivAUnique i j by' bx' ko st₁ st₂ hi hj
    delivBUnique := fun i j by' bx' ko st₁ st₂ hi hj => by
      rw [getElem?_snoc_iff] at hi hj
      rcases hi with ⟨_, hi⟩ | ⟨_, h⟩ <;> [skip; cases h]
      rcases hj with ⟨_, hj⟩ | ⟨_, h⟩ <;> [skip; cases h]
      exact inv.delivBUnique i j by' bx' ko st₁ st₂ hi hj
    delivA_not_pend := fun i by' bx' ko st hi => by
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨_, hi⟩ | ⟨_, h⟩ <;> [exact inv.delivA_not_pend i by' bx' ko st hi; cases h]
    delivB_not_pend := fun i by' bx' ko st hi => by
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨_, hi⟩ | ⟨_, h⟩ <;> [exact inv.delivB_not_pend i by' bx' ko st hi; cases h]
    initAfterProdWait := fun i by' bx' ko hi => by
      rcases hi with hi | hi <;>
        (rw [getElem?_snoc_iff] at hi; rcases hi with ⟨hlt, hi⟩ | ⟨_, h⟩ <;> [skip; cases h])
      · obtain ⟨pw, hpw, hget⟩ := inv.initAfterProdWait i by' bx' ko (Or.inl hi)
        exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlt)]; exact hget⟩
      · obtain ⟨pw, hpw, hget⟩ := inv.initAfterProdWait i by' bx' ko (Or.inr hi)
        exact ⟨pw, hpw, by rw [getElem?_snoc_lt (Nat.lt_trans hpw hlt)]; exact hget⟩
    prodWaitDone := fun by' bx' hp => by
      rw [hpWait_eq] at hp; rw [hpIter_eq]
      obtain ⟨pw, hpw, hget⟩ := inv.prodWaitDone by' bx' hp
      exact ⟨pw, by simp; omega, by rw [getElem?_snoc_lt hpw]; exact hget⟩
    prodWaitConsArrCount := fun i by' bx' ko hi => by
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨hlt, hi⟩ | ⟨_, h⟩ <;> [skip; cases h]
      rw [take_snoc_of_le (Nat.le_of_lt hlt)]
      exact inv.prodWaitConsArrCount i by' bx' ko hi
    consWaitAfterDeliv := fun i by' bx' ko hi e he => by
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨hlt, hi⟩ | ⟨_, h⟩ <;> [skip; cases h]
      obtain ⟨⟨dA, stA, hltA, hA⟩, ⟨dB, stB, hltB, hB⟩⟩ := inv.consWaitAfterDeliv i by' bx' ko hi e he
      exact ⟨⟨dA, stA, hltA, by rw [getElem?_snoc_lt (Nat.lt_trans hltA hlt)]; exact hA⟩,
             ⟨dB, stB, hltB, by rw [getElem?_snoc_lt (Nat.lt_trans hltB hlt)]; exact hB⟩⟩
    consWaitDone := fun by' bx' hc => by
      rw [hcWait_eq] at hc; rw [hcIter_eq]
      obtain ⟨w, hw, hget⟩ := inv.consWaitDone by' bx' hc
      exact ⟨w, by simp; omega, by rw [getElem?_snoc_lt hw]; exact hget⟩
    gemmAfterConsWait := fun i by' bx' sl hi => by
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨hlt, hi⟩ | ⟨rfl, heq⟩
      · rw [take_snoc_of_le (Nat.le_of_lt hlt)]
        obtain ⟨w, hw, hget⟩ := inv.gemmAfterConsWait i by' bx' sl hi
        exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlt)]; exact hget⟩
      · -- The new segment is a gemm!
        injection heq with ha_eq hreads_eq _
        rw [take_snoc_of_le (Nat.le_refl _), List.take_length, inv.consArrCount]
        rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
        · exact absurd ha_eq (cfg.prodActor_ne_consActor _ _ _ _)
        · have ⟨rfl, rfl⟩ := group_cta_inj ha_eq
          have hcur := inv.cursor.2.2 by_ bx; rw [atPC] at hcur
          cases pc with
          | consGemm ko =>
            simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
            rw [code] at hreads_eq
            simp only [GemmConfig.tileGemmContract, Contract.segment, Contract.update, gemmContract] at hreads_eq
            have hsl : cfg.slot ko = sl := by
              have hm : (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrAt [0, 0] ∈
                  (cfg.aSharedRegion by_ bx (cfg.slot ko)).cells ∪
                  (cfg.bSharedRegion by_ bx (cfg.slot ko)).cells ∪
                  (cfg.cLocalRegion by_ bx).cells :=
                Or.inl (Or.inl (mem_cells.2 (cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩)))
              rw [hreads_eq] at hm
              rcases hm with (h | h) | h
              · exact (cfg.aSharedRegion_disjoint
                  (cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩) (mem_cells.1 h)).2.2
              · obtain ⟨_, _, _, _, he⟩ := cfg.mem_bSharedRegion_addrs.1 (mem_cells.1 h)
                rw [cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at he
                exact False.elim (aShared_reg_ne_bShared_reg (congrArg Addr.region he))
              · have hsp := space_of_mem_addrs (mem_cells.1 h)
                simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.cLocalRegion] at hsp
            subst hsl
            obtain ⟨w, hw, hget⟩ := inv.consWaitDone by_ bx (by simp [cPastWait, atPC])
            simp only [cIter, atPC] at hget
            have hcA : cArr cfg s by_ bx (cfg.slot ko) = ko / cfg.stages := by
              unfold cArr; simp [cIter, atPC, uses_slot ko (cfg.slot ko) rfl]
            rw [hcA, slot_mul_eq ko]
            exact ⟨w, hw, by rw [getElem?_snoc_lt hw]; exact hget⟩
          | consWait ko =>
            -- None of consWait's segments read aSharedRegion!
            exfalso
            have hm : (cfg.aSharedRegion by_ bx sl).addrAt [0, 0] ∈ seg.reads s.mem := by
              rw [hreads_eq]
              exact Or.inl (Or.inl (mem_cells.2 (cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩)))
            simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
            rw [code] at hm; split_ifs at hm
            · have hsp := space_of_mem_addrs (mem_cells.1 hm)
              simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.cLocalRegion] at hsp
            · exact hm
            · exact hm
            · have hsp := space_of_mem_addrs (mem_cells.1 hm)
              simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.cLocalRegion] at hsp
          | _ => exact False.elim hcur
    consArrAfterConsWait := fun i by' bx' sl x hi his => by
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨hlt, hi⟩ | ⟨_, rfl⟩
      · rw [take_snoc_of_le (Nat.le_of_lt hlt)]
        obtain ⟨w, hw, hget⟩ := inv.consArrAfterConsWait i by' bx' sl x hi his
        exact ⟨w, hw, by rw [getElem?_snoc_lt (Nat.lt_trans hw hlt)]; exact hget⟩
      · simp [isConsArr_segment] at his
    gemmBeforeConsArr := fun i ca by' bx' sl x hi hca his hcnt => by
      rw [getElem?_snoc_iff] at hca
      rcases hca with ⟨hltca, hca⟩ | ⟨_, rfl⟩
      · rw [take_snoc_of_le (Nat.le_of_lt hltca)] at hcnt
        rw [getElem?_snoc_iff] at hi
        rcases hi with ⟨hlti, hi⟩ | ⟨rfl, _⟩
        · rw [take_snoc_of_le (Nat.le_of_lt hlti)] at hcnt
          exact inv.gemmBeforeConsArr i ca by' bx' sl x hi hca his hcnt
        · -- Impossible: ca < s.history.length has countP < s.history.countP
          exfalso
          rw [take_snoc_of_le (Nat.le_refl _), List.take_length] at hcnt
          have hlt_c : (s.history.take ca).countP (isConsArr cfg r by' bx' sl) <
              s.history.countP (isConsArr cfg r by' bx' sl) := by
            have hsp : s.history = s.history.take ca ++ x :: s.history.drop (ca + 1) := by
              have h1 := List.take_append_drop ca s.history
              have h2 : s.history.drop ca = x :: s.history.drop (ca + 1) :=
                List.drop_eq_getElem_cons hltca ▸ (by
                  have := List.getElem?_eq_getElem hltca; rw [hca] at this; injection this with hx; rw [hx])
              rw [← h2]; exact h1.symm
            conv_rhs => rw [hsp]
            simp [List.countP_append, his]
          omega
      · simp [isConsArr_segment] at his
    delivA_present := fun by' bx' sl e he => by
      rw [hdelivA_eq] at he
      obtain ⟨d, st, hlt, hget⟩ := inv.delivA_present by' bx' sl e he
      exact ⟨d, st, by simp; omega, by rw [getElem?_snoc_lt hlt]; exact hget⟩
    delivB_present := fun by' bx' sl e he => by
      rw [hdelivB_eq] at he
      obtain ⟨d, st, hlt, hget⟩ := inv.delivB_present by' bx' sl e he
      exact ⟨d, st, by simp; omega, by rw [getElem?_snoc_lt hlt]; exact hget⟩
    delivA_lt := fun i by' bx' ko st hi => by
      rw [hdelivA_eq]
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨_, hi⟩ | ⟨_, h⟩ <;> [exact inv.delivA_lt i by' bx' ko st hi; cases h]
    delivB_lt := fun i by' bx' ko st hi => by
      rw [hdelivB_eq]
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨_, hi⟩ | ⟨_, h⟩ <;> [exact inv.delivB_lt i by' bx' ko st hi; cases h]
    noGemmAtCurrentEpoch := fun by' bx' sl hcond i hi => by
      rw [hcArr_eq]
      rw [getElem?_snoc_iff] at hi
      rcases hi with ⟨hlt, hi⟩ | ⟨rfl, heq⟩
      · rw [take_snoc_of_le (Nat.le_of_lt hlt)]
        apply inv.noGemmAtCurrentEpoch by' bx' sl ?_ i hi
        rcases hcond with hcpg | hnsl
        · left
          rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
          · simpa [t, cPastGemm, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm] using hcpg
          · by_cases he : cfg.consActor by' bx' = cfg.consActor by_ bx
            · obtain ⟨rfl, rfl⟩ := group_cta_inj he
              have hcur := inv.cursor.2.2 by' bx'; rw [atPC] at hcur
              cases pc <;> simp [cPastGemm, atPC]
            · simpa [t, cPastGemm, Function.update_of_ne he] using hcpg
        · right; rw [← hcIter_eq]; exact hnsl
      · -- The new segment is a gemm on (by', bx', sl) → impossible under hcond!
        exfalso
        injection heq with ha_eq hreads_eq _
        rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
        · exact absurd ha_eq (cfg.prodActor_ne_consActor _ _ _ _)
        · have ⟨rfl, rfl⟩ := group_cta_inj ha_eq
          have hcur := inv.cursor.2.2 by_ bx; rw [atPC] at hcur
          cases pc with
          | consGemm ko =>
            simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
            rw [code] at hreads_eq
            simp only [GemmConfig.tileGemmContract, Contract.segment, Contract.update, gemmContract] at hreads_eq
            have hsl : cfg.slot ko = sl := by
              have hm : (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrAt [0, 0] ∈
                  (cfg.aSharedRegion by_ bx (cfg.slot ko)).cells ∪
                  (cfg.bSharedRegion by_ bx (cfg.slot ko)).cells ∪
                  (cfg.cLocalRegion by_ bx).cells :=
                Or.inl (Or.inl (mem_cells.2 (cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩)))
              rw [hreads_eq] at hm
              rcases hm with (h | h) | h
              · exact (cfg.aSharedRegion_disjoint
                  (cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩) (mem_cells.1 h)).2.2
              · obtain ⟨_, _, _, _, he⟩ := cfg.mem_bSharedRegion_addrs.1 (mem_cells.1 h)
                rw [cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at he
                exact False.elim (aShared_reg_ne_bShared_reg (congrArg Addr.region he))
              · have hsp := space_of_mem_addrs (mem_cells.1 h)
                simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.cLocalRegion] at hsp
            rcases hcond with hcpg | hnsl
            · simp [cPastGemm, wsGemmLaunch, GemmConfig.consActor, wsConsProgram, Next.cursor] at hcpg
            · rw [hcIter_eq] at hnsl; simp [cIter, atPC] at hnsl; exact hnsl hsl
          | consWait ko =>
            have hm : (cfg.aSharedRegion by_ bx sl).addrAt [0, 0] ∈ seg.reads s.mem := by
              rw [hreads_eq]
              exact Or.inl (Or.inl (mem_cells.2 (cfg.mem_aSharedRegion_addrs.2 ⟨0, 0, cfg.BM_pos, cfg.BK_pos, rfl⟩)))
            simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram] at code
            rw [code] at hm; split_ifs at hm
            · have hsp := space_of_mem_addrs (mem_cells.1 hm)
              simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.cLocalRegion] at hsp
            · exact hm
            · exact hm
            · have hsp := space_of_mem_addrs (mem_cells.1 hm)
              simp [GemmConfig.aSharedRegion, Region.addrAt, GemmConfig.cLocalRegion] at hsp
          | _ => exact False.elim hcur
  }

end WarpSpecialized
end VeriTile.Bench.Equiv.GemmWarpSpecialized
