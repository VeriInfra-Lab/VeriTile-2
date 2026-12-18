import bench.equiv.gemm_params.TileProof
import VeriTile.Dist.Judgment
import VeriTile.Equiv.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Whole-Grid Multi-CTA TileLang GEMM Launch and Parametric Equivalence (`#252`, V3.4)

Builds the multi-CTA distributed launch `gemmLaunch w R cfg` for any problem shape
`sh : GemmShape` (`0 < M, 0 < N, 0 < K`), any `RoundingModel R`, and any admitted TileLang
GEMM configuration `cfg : GemmConfig sh` (arbitrary positive `(blockM, blockN, blockK)`
dividing `(M, N, K)` and arbitrary `numStages : Nat`), where each CTA `(bx, by_)` in the
`(N / blockN) × (M / blockM)` grid executes its full `cfg.numStages`-pipelined A5 TileLang
GEMM kernel (`GemmTileConfig.runPipelinedKernel`).

Proves the **headline parametric equivalence theorem (`tilelang_gemm_params_equiv`)**:
any two admitted configurations `cfg₁ cfg₂ : GemmConfig sh` (differing arbitrarily in
`blockM`, `blockN`, `blockK`, and `numStages`) are:
1. Both A5.8 surface-admitted with pipelining erasure to serial (`quotedGemm_erasePipelining_eq_serial`)
   and `[T.copy, T.copy, T.gemm]` body elaboration (`quotedGemm_body_tileOps`);
2. Both `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, and `Completes`;
3. **Equivalent under the V1 equivalence judgment (`VeriTile.Equiv.DistEquiv`)** on `observeC sh`
   and on every `GlobalObserver`, agreeing cell-for-cell on all `M × N` output cells of `C`
   (`gemmSpecCell R sh init`) and preserving every global cell outside `matCSet sh` across
   **every** pair of complete schedules.
-/

namespace VeriTile.Bench.Equiv.GemmParams

open Lean VeriTile.Dist VeriTile.Equiv VeriTile.TileLang VeriTile.TileLang.Erase
open VeriTile.TileLang.EraseGemm VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel RegionName BlockState)
open scoped BigOperators

noncomputable section

/-! ## Multi-CTA TileLang GEMM `Launch` -/

/-- Decode an agent into its 2D CTA grid coordinates `(bx, by_)` within `(gridN, gridM)` on
rank 0, matching `with T.Kernel(gridN, gridM) as (bx, by)`. -/
def ctaCoords? (gridN gridM : Nat) : Agent → Option (Nat × Nat)
  | .cta ⟨0, [bx, by_]⟩ => if bx < gridN ∧ by_ < gridM then some (bx, by_) else none
  | _ => none

theorem ctaCoords?_ctaOf {gridN gridM bx by_ : Nat} (hbx : bx < gridN) (hby : by_ < gridM) :
    ctaCoords? gridN gridM (.cta (GemmConfig.ctaOf bx by_)) = some (bx, by_) := by
  simp [ctaCoords?, GemmConfig.ctaOf, hbx, hby]

theorem ctaCoords?_eq_some_iff {gridN gridM : Nat} {a : Agent} {bx by_ : Nat} :
    ctaCoords? gridN gridM a = some (bx, by_) ↔
      a = .cta (GemmConfig.ctaOf bx by_) ∧ bx < gridN ∧ by_ < gridM := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pid⟩
    cases r with
    | zero =>
      rcases pid with _ | ⟨x, _ | ⟨y, _ | ⟨_, _⟩⟩⟩
      · simp [ctaCoords?, GemmConfig.ctaOf]
      · simp [ctaCoords?, GemmConfig.ctaOf]
      · simp only [ctaCoords?, GemmConfig.ctaOf]
        by_cases h : x < gridN ∧ y < gridM
        · simp only [h, ↓reduceIte, Option.some.injEq, Prod.mk.injEq, Agent.cta.injEq,
            Cta.mk.injEq, true_and, List.cons.injEq, and_true]
          exact ⟨fun ⟨hx, hy⟩ => ⟨⟨hx, hy⟩, hx ▸ h.1, hy ▸ h.2⟩, fun ⟨⟨hx, hy⟩, _, _⟩ => ⟨hx, hy⟩⟩
        · simp only [h, ↓reduceIte, reduceCtorEq, false_iff, Agent.cta.injEq, Cta.mk.injEq,
            true_and, List.cons.injEq, and_true, not_and]
          rintro ⟨rfl, rfl⟩ hbx hby
          exact h ⟨hbx, hby⟩
      · simp [ctaCoords?, GemmConfig.ctaOf]
    | succ r => simp [ctaCoords?, GemmConfig.ctaOf]
  | rank _ => simp [ctaCoords?, GemmConfig.ctaOf]
  | group _ _ => simp [ctaCoords?, GemmConfig.ctaOf]
  | thread _ _ _ => simp [ctaCoords?, GemmConfig.ctaOf]

/-- No-op segment used for inactive agents outside the launched CTA grid. -/
def noopSegment (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

theorem noopSegment_footprintSound (a : Agent) : (noopSegment a).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ _ h := by
    cases h
    refine ⟨?_, fun _ _ _ => rfl⟩
    cases a with
    | rank r => exact ⟨default, rfl⟩
    | cta c => exact ⟨σ.view (.cta c), (DistState.setView_view σ (.cta c)).symm⟩
    | group c g => exact ⟨σ.view (.group c g), (DistState.setView_view σ (.group c g)).symm⟩
    | thread c g t =>
      exact ⟨σ.view (.thread c g t), (DistState.setView_view σ (.thread c g t)).symm⟩
  reads_determine _ σ₂ _ hloc := ⟨rfl, rfl, fun _ h => by
    cases h; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩

/-- Multi-CTA `Launch Unit` for an admitted TileLang GEMM configuration `cfg` under rounding
model `R`. Launches the `(N / blockN) × (M / blockM)` 2D grid of CTAs on rank 0; each CTA
`(bx, by_)` runs its full `cfg.numStages`-pipelined A5 GEMM segment (`ctaSegment R cfg bx by_`)
and finishes. -/
def gemmLaunch {sh : GemmShape} (w : CellWrites) (R : RoundingModel) (cfg : GemmConfig sh) :
    Launch Unit where
  program a :=
    ⟨fun _ =>
      match ctaCoords? cfg.gridN cfg.gridM a with
      | some (bx, by_) => ctaSegment R cfg bx by_
      | none => noopSegment a,
     fun _ _ => .finish⟩
  start a := (ctaCoords? cfg.gridN cfg.gridM a).map fun _ => ()
  symm _ := false
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- Expected final global memory cell map after executing any admitted GEMM configuration
on `sh` under `R` starting from `init`. -/
def expectedGlobalCell (R : RoundingModel) (sh : GemmShape) (init : DistState) (p : Addr) :
    MemCell :=
  open Classical in
  if p.space = .global 0 ∧ p.region = ⟨"C"⟩ ∧ p.offset < sh.M * sh.N then
    gemmSpecCell R sh init (p.offset / sh.N) (p.offset % sh.N)
  else
    init.cell p

theorem expectedGlobalCell_at_C (R : RoundingModel) (sh : GemmShape) (init : DistState)
    {r c : Nat} (hr : r < sh.M) (hc : c < sh.N) :
    expectedGlobalCell R sh init (addrC sh r c) = gemmSpecCell R sh init r c := by
  have hoff : r * sh.N + c < sh.M * sh.N := by
    have h1 : (r + 1) * sh.N ≤ sh.M * sh.N := Nat.mul_le_mul_right sh.N hr
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hdiv : (r * sh.N + c) / sh.N = r := by
    rw [Nat.mul_comm, Nat.mul_add_div sh.hN, Nat.div_eq_of_lt hc, Nat.add_zero]
  have hmod : (r * sh.N + c) % sh.N = c := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hc]
  simp [expectedGlobalCell, addrC, hoff, hdiv, hmod]

theorem expectedGlobalCell_outside_C (R : RoundingModel) (sh : GemmShape) (init : DistState)
    {p : Addr} (hsp : p.space = .global 0) (hout : p ∉ matCSet sh) :
    expectedGlobalCell R sh init p = init.cell p := by
  unfold expectedGlobalCell
  split_ifs with h
  · exfalso
    obtain ⟨_, hreg, hlt⟩ := h
    have hr : p.offset / sh.N < sh.M := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hc : p.offset % sh.N < sh.N := Nat.mod_lt p.offset sh.hN
    have hp_eq : p = addrC sh (p.offset / sh.N) (p.offset % sh.N) := by
      cases p with | mk sp rg off =>
      simp only at hsp hreg
      subst hsp; subst hreg
      simp only [addrC, Addr.mk.injEq, true_and]
      have := Nat.div_add_mod off sh.N
      rw [Nat.mul_comm] at this
      exact this.symm
    exact hout ⟨p.offset / sh.N, hr, p.offset % sh.N, hc, hp_eq⟩
  · rfl

/-! ## Reachability invariant for `gemmLaunch` -/

private structure LaunchInv {sh : GemmShape} (R : RoundingModel) (cfg : GemmConfig sh)
    (init : DistState) (c : Config Unit) : Prop where
  pendingEmpty : c.pending = []
  pcReady : ∀ a cur, c.pc a = some cur →
    cur = .ready () ∧ (ctaCoords? cfg.gridN cfg.gridM a).isSome = true
  histOk : ∀ (k : Nat) (occ : Occurrence), c.history[k]? = some occ →
    ∃ bx by_, bx < cfg.gridN ∧ by_ < cfg.gridM ∧
      occ = Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
        (tileGlobalReads cfg bx by_) (ctaWriteSet cfg bx by_) ∧
      c.pc (.cta (GemmConfig.ctaOf bx by_)) = none
  histUnique : ∀ (i j : Nat) (bx by_ : Nat),
    c.history[i]? = some (Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
      (tileGlobalReads cfg bx by_) (ctaWriteSet cfg bx by_)) →
    c.history[j]? = some (Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
      (tileGlobalReads cfg bx by_) (ctaWriteSet cfg bx by_)) →
    i = j
  globalFrame : ∀ p : Addr, p.space = .global 0 → p ∉ matCSet sh → c.mem.cell p = init.cell p
  tileDone : ∀ bx by_, bx < cfg.gridN → by_ < cfg.gridM →
    c.pc (.cta (GemmConfig.ctaOf bx by_)) = none →
    ∀ m < cfg.blockM, ∀ n < cfg.blockN,
      c.mem.cell (addrC sh (by_ * cfg.blockM + m) (bx * cfg.blockN + n)) =
        gemmSpecCell R sh init (by_ * cfg.blockM + m) (bx * cfg.blockN + n)

private theorem launchInv_initial {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) :
    LaunchInv R cfg init ((gemmLaunch w R cfg).initial init) where
  pendingEmpty := rfl
  pcReady a cur h := by
    simp only [Launch.initial, gemmLaunch] at h
    cases hc : ctaCoords? cfg.gridN cfg.gridM a with
    | none => simp [hc] at h
    | some xy =>
      simp only [hc, Option.map_some, Option.some.injEq] at h
      exact ⟨h.symm, rfl⟩
  histOk _ _ h := by simp [Launch.initial] at h
  histUnique _ _ _ _ h _ := by simp [Launch.initial] at h
  globalFrame _ _ _ := rfl
  tileDone bx by_ hbx hby hpc := by
    simp [Launch.initial, gemmLaunch, ctaCoords?_ctaOf hbx hby] at hpc

private theorem gemmSpecCell_congr_AB {sh : GemmShape} (R : RoundingModel) {σ₁ σ₂ : DistState}
    (hA : ∀ r k, σ₁.cell (addrA sh r k) = σ₂.cell (addrA sh r k))
    (hB : ∀ k c, σ₁.cell (addrB sh k c) = σ₂.cell (addrB sh k c))
    (r c : Nat) :
    gemmSpecCell R sh σ₁ r c = gemmSpecCell R sh σ₂ r c := by
  simp only [gemmSpecCell, gemmSpecReal, aVal, bVal]
  congr 3
  apply Finset.sum_congr rfl
  intro k _
  rw [hA r k, hB k c]

private theorem addrA_not_mem_matCSet (sh : GemmShape) (r k : Nat) :
    addrA sh r k ∉ matCSet sh := by
  rintro ⟨_, _, _, _, h⟩
  have hreg := congrArg Addr.region h
  simp [addrA, addrC] at hreg

private theorem addrB_not_mem_matCSet (sh : GemmShape) (k c : Nat) :
    addrB sh k c ∉ matCSet sh := by
  rintro ⟨_, _, _, _, h⟩
  have hreg := congrArg Addr.region h
  simp [addrB, addrC] at hreg

private theorem launchInv_step {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {c c' : Config Unit} {ch : Choice}
    (inv : LaunchInv R cfg init c) (hst : step (gemmLaunch w R cfg) c ch c') :
    LaunchInv R cfg init c' := by
  cases hst with
  | @segment a pc seg mem atPC code owner _ success =>
    obtain ⟨_, hsome⟩ := inv.pcReady a (.ready pc) atPC
    obtain ⟨⟨bx, by_⟩, hcoords⟩ := Option.isSome_iff_exists.1 hsome
    obtain ⟨rfl, hbx, hby⟩ := ctaCoords?_eq_some_iff.1 hcoords
    have hseg : seg = ctaSegment R cfg bx by_ := by
      rw [code]; simp [gemmLaunch, hcoords]
    subst hseg
    have hnext : ((gemmLaunch w R cfg).program (.cta (GemmConfig.ctaOf bx by_))).next pc c.mem =
        .finish := rfl
    obtain ⟨σ_p, hpip, _, _, hfr_p, hout_p⟩ := cta_pipelined_spec cfg R bx by_ c.mem
    have hmem_eq : mem = σ_p := Option.some.inj (success.symm.trans hpip)
    subst hmem_eq
    have hspec_eq : ∀ r col, gemmSpecCell R sh c.mem r col = gemmSpecCell R sh init r col :=
      fun r col => gemmSpecCell_congr_AB R
        (fun r' k' => inv.globalFrame (addrA sh r' k') rfl (addrA_not_mem_matCSet sh r' k'))
        (fun k' c' => inv.globalFrame (addrB sh k' c') rfl (addrB_not_mem_matCSet sh k' c'))
        r col
    have hnotPrev : ∀ (k : Nat), c.history[k]? ≠
        some (Occurrence.segment (.cta (GemmConfig.ctaOf bx by_))
          (tileGlobalReads cfg bx by_) (ctaWriteSet cfg bx by_)) := by
      intro k hk
      obtain ⟨bx', by', _, _, heq, hpcNone⟩ := inv.histOk k _ hk
      simp only [Occurrence.segment.injEq] at heq
      have hctaEq := heq.1
      rw [← hctaEq] at hpcNone
      rw [atPC] at hpcNone
      cases hpcNone
    refine {
      pendingEmpty := inv.pendingEmpty
      pcReady := by
        intro a' cur' hpc'
        by_cases ha' : a' = .cta (GemmConfig.ctaOf bx by_)
        · subst ha'; simp [hnext, Next.cursor] at hpc'
        · simp only [Function.update_of_ne ha'] at hpc'
          exact inv.pcReady a' cur' hpc'
      histOk := by
        intro k occ hk
        by_cases hlt : k < c.history.length
        · rw [List.getElem?_append_left hlt] at hk
          obtain ⟨bx', by', hbx', hby', hocc, hpcNone⟩ := inv.histOk k occ hk
          refine ⟨bx', by', hbx', hby', hocc, ?_⟩
          by_cases ha' : Agent.cta (GemmConfig.ctaOf bx' by') = .cta (GemmConfig.ctaOf bx by_)
          · rw [ha'] at hpcNone; rw [atPC] at hpcNone; cases hpcNone
          · simp [Function.update_of_ne ha', hpcNone]
        · have hk' : k = c.history.length := by
            have hlt' := (List.getElem?_eq_some_iff.1 hk).1
            simp only [List.length_append, List.length_singleton] at hlt'
            omega
          subst hk'
          simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
            List.getElem?_cons_zero, Option.some.injEq] at hk
          subst hk
          exact ⟨bx, by_, hbx, hby, rfl, by simp [hnext, Next.cursor]⟩
      histUnique := by
        intro i j bx' by' hi hj
        have hcase : ∀ idx, (c.history ++ [.segment (.cta (GemmConfig.ctaOf bx by_))
            (tileGlobalReads cfg bx by_) (ctaWriteSet cfg bx by_)])[idx]? =
            some (.segment (.cta (GemmConfig.ctaOf bx' by'))
              (tileGlobalReads cfg bx' by') (ctaWriteSet cfg bx' by')) →
            (idx < c.history.length ∧ c.history[idx]? =
              some (.segment (.cta (GemmConfig.ctaOf bx' by'))
                (tileGlobalReads cfg bx' by') (ctaWriteSet cfg bx' by'))) ∨
            (idx = c.history.length ∧ bx' = bx ∧ by' = by_) := by
          intro idx hidx
          by_cases hlt : idx < c.history.length
          · rw [List.getElem?_append_left hlt] at hidx
            exact Or.inl ⟨hlt, hidx⟩
          · have hidx' : idx = c.history.length := by
              have hlt' := (List.getElem?_eq_some_iff.1 hidx).1
              simp only [List.length_append, List.length_singleton] at hlt'
              omega
            subst hidx'
            simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
              List.getElem?_cons_zero, Option.some.injEq, Occurrence.segment.injEq] at hidx
            have hpid := congrArg (fun a => match a with | .cta ct => ct.pid | _ => []) hidx.1
            simp only [GemmConfig.ctaOf, List.cons.injEq, and_true] at hpid
            exact Or.inr ⟨rfl, hpid.1.symm, hpid.2.symm⟩
        rcases hcase i hi with ⟨_, hi'⟩ | ⟨rfl, rfl, rfl⟩
        · rcases hcase j hj with ⟨_, hj'⟩ | ⟨rfl, rfl, rfl⟩
          · exact inv.histUnique i j bx' by' hi' hj'
          · exact absurd hi' (hnotPrev i)
        · rcases hcase j hj with ⟨_, hj'⟩ | ⟨rfl, _, _⟩
          · exact absurd hj' (hnotPrev j)
          · rfl
      globalFrame := by
        intro p hsp hout
        have hnt : p ∉ (cfg.tileConfig bx by_).tileC.cells := fun hm =>
          hout (tileC_cells_subset_matCSet cfg hbx hby hm)
        rw [hfr_p p (by rw [hsp]; intro h; cases h) (by rw [hsp]; intro h; cases h) hnt]
        exact inv.globalFrame p hsp hout
      tileDone := by
        intro bx' by' hbx' hby' hpc' m hm n hn
        by_cases hsame : (bx', by') = (bx, by_)
        · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsame
          rw [hout_p m hm n hn, hspec_eq]
        · have hcta_ne : Agent.cta (GemmConfig.ctaOf bx' by') ≠ .cta (GemmConfig.ctaOf bx by_) := by
            intro h
            have hpid := congrArg (fun a => match a with | .cta ct => ct.pid | _ => []) h
            simp only [GemmConfig.ctaOf, List.cons.injEq, and_true] at hpid
            exact hsame (Prod.ext hpid.1 hpid.2)
          simp only [Function.update_of_ne hcta_ne] at hpc'
          have hmem' : addrC sh (by' * cfg.blockM + m) (bx' * cfg.blockN + n) ∈
              (cfg.tileConfig bx' by').tileC.cells :=
            (mem_tileC_cells_iff cfg bx' by').2 ⟨m, hm, n, hn, rfl⟩
          have hnt : addrC sh (by' * cfg.blockM + m) (bx' * cfg.blockN + n) ∉
              (cfg.tileConfig bx by_).tileC.cells := fun hm' =>
            Set.disjoint_left.1 (tileC_cells_disjoint cfg hbx hbx' (Ne.symm hsame)) hm' hmem'
          rw [hfr_p _ (by simp [addrC]) (by simp [addrC]) hnt]
          exact inv.tileDone bx' by' hbx' hby' hpc' m hm n hn
    }
  | fire atPC _ _ =>
    obtain ⟨hcur, _⟩ := inv.pcReady _ _ atPC
    cases hcur
  | deliver outstanding _ _ _ _ _ _ =>
    rw [inv.pendingEmpty] at outstanding
    simp at outstanding

private theorem launchInv_run {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {sched : Schedule} {final : Config Unit}
    (run : Run (gemmLaunch w R cfg) ((gemmLaunch w R cfg).initial init) sched final) :
    LaunchInv R cfg init final := by
  have go : ∀ {s t : Config Unit} {cs}, Run (gemmLaunch w R cfg) s cs t →
      LaunchInv R cfg init s → LaunchInv R cfg init t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (launchInv_step w R cfg init inv st)
  exact go run (launchInv_initial w R cfg init)

/-! ## `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes` -/

theorem gemmLaunch_soundLaunch {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) : SoundLaunch (gemmLaunch w R cfg) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := by
    simp only [gemmLaunch]
    cases hc : ctaCoords? cfg.gridN cfg.gridM a with
    | none => exact noopSegment_footprintSound a
    | some xy => exact ctaSegment_footprintSound R cfg xy.1 xy.2
  pidLength a c hstart hcta := by
    simp only [gemmLaunch, Option.isSome_map] at hstart
    obtain ⟨⟨bx, by_⟩, hcoords⟩ := Option.isSome_iff_exists.1 hstart
    obtain ⟨rfl, _, _⟩ := ctaCoords?_eq_some_iff.1 hcoords
    simp only [Agent.cta?, Option.some.injEq] at hcta
    subst hcta
    rfl
  groups _ _ _ _ _ _ h := by cases h
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have inv := launchInv_run w R cfg s run
    obtain ⟨ix, hix, hgetX⟩ := List.getElem_of_mem hx
    obtain ⟨iy, hiy, hgetY⟩ := List.getElem_of_mem hy
    obtain ⟨bx₁, by₁, _, _, rfl, _⟩ := inv.histOk ix x (by rw [List.getElem?_eq_getElem hix, hgetX])
    obtain ⟨bx₂, by₂, _, _, rfl, _⟩ := inv.histOk iy y (by rw [List.getElem?_eq_getElem hiy, hgetY])
    simp only [Occurrence.program?, Option.some.injEq] at hpx hpy
    simp only [Occurrence.owner, hpx, hpy]
    exact Or.inl (by cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?])
  uniqueThreadPath s sched f run x hx _ _ c g t hown _ _ _ _ _ := by
    have inv := launchInv_run w R cfg s run
    obtain ⟨ix, hix, hgetX⟩ := List.getElem_of_mem hx
    obtain ⟨bx₁, by₁, _, _, rfl, _⟩ := inv.histOk ix x (by rw [List.getElem?_eq_getElem hix, hgetX])
    simp [Occurrence.owner] at hown
  rosters s sched f run pre x post htr := by
    have inv := launchInv_run w R cfg s run
    have htrEmpty : f.trace = [] := by
      unfold Machine.trace
      rw [List.filterMap_eq_nil_iff]
      intro occ hocc
      obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hocc
      obtain ⟨_, _, _, _, rfl, _⟩ := inv.histOk k occ (by rw [List.getElem?_eq_getElem hk, hget])
      rfl
    rw [htrEmpty] at htr
    cases pre <;> simp at htr

theorem gemmLaunch_drf {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) : DRF (gemmLaunch w R cfg) init := by
  intro sched final run
  have inv := launchInv_run w R cfg init run
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, _, _⟩
  obtain ⟨bx₁, by₁, hbx₁, _, rfl, _⟩ := inv.histOk i x hi
  obtain ⟨bx₂, by₂, hbx₂, _, rfl, _⟩ := inv.histOk j y hj
  have hne : (bx₁, by₁) ≠ (bx₂, by₂) := by
    intro heq
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
    have := inv.histUnique i j bx₁ by₁ hi hj
    omega
  rcases hwr with hw₁ | hw₂
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hax hw₁
    cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    · exact Set.disjoint_left.1 (ctaSegment_disjoint cfg hbx₁ hbx₂ hne) hax (Or.inl hay)
    · exact Set.disjoint_left.1 (ctaSegment_disjoint cfg hbx₁ hbx₂ hne) hax (Or.inr hay)
  · cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hw₂
    cases k <;> cases m <;> simp [Occurrence.access] at hax
    · exact Set.disjoint_left.1 (ctaSegment_disjoint cfg hbx₂ hbx₁ (Ne.symm hne)) hay (Or.inl hax)
    · exact Set.disjoint_left.1 (ctaSegment_disjoint cfg hbx₂ hbx₁ (Ne.symm hne)) hay (Or.inr hax)

private theorem cta_step_exists {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {c : Config Unit}
    (inv : LaunchInv R cfg init c) {bx by_ : Nat} (hbx : bx < cfg.gridN) (hby : by_ < cfg.gridM)
    (hat : c.pc (.cta (GemmConfig.ctaOf bx by_)) = some (.ready ())) :
    ∃ next, step (gemmLaunch w R cfg) c (.agent (.cta (GemmConfig.ctaOf bx by_))) next ∧
      next.pc = Function.update c.pc (.cta (GemmConfig.ctaOf bx by_)) none := by
  let a : Agent := .cta (GemmConfig.ctaOf bx by_)
  obtain ⟨σ_p, hpip, _, _, _, _⟩ := cta_pipelined_spec cfg R bx by_ c.mem
  have htrEmpty : c.trace = [] := by
    unfold Machine.trace
    rw [List.filterMap_eq_nil_iff]
    intro occ hocc
    obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hocc
    obtain ⟨_, _, _, _, rfl, _⟩ := inv.histOk k occ (by rw [List.getElem?_eq_getElem hk, hget])
    rfl
  have hacc : ∀ p, p ∈ (ctaSegment R cfg bx by_).reads c.mem ∪
      (ctaSegment R cfg bx by_).writes c.mem →
      AccessibleAt (gemmLaunch w R cfg).symm a p ∧ ¬ InFlight c.trace p := by
    intro p hp
    refine ⟨?_, by simp [InFlight, htrEmpty, Transfer.pending]⟩
    rcases hp with ⟨_, _, hA | hB⟩ | (hC | (hAcc | ⟨_, _, hShA | hShB⟩))
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hA
      exact ⟨by rw [hsp]; trivial, by rw [hsp]; exact Or.inl rfl⟩
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hB
      exact ⟨by rw [hsp]; trivial, by rw [hsp]; exact Or.inl rfl⟩
    · have hsp : p.space = .global 0 := Region.space_of_mem_cells hC
      exact ⟨by rw [hsp]; trivial, by rw [hsp]; exact Or.inl rfl⟩
    · have hsp : p.space = .fragment (GemmConfig.ctaOf bx by_) := Region.space_of_mem_cells hAcc
      exact ⟨by rw [hsp]; simp [a, Accessible, Agent.within, Agent.cta?], by rw [hsp]; trivial⟩
    · have hsp : p.space = .shared (GemmConfig.ctaOf bx by_) := Region.space_of_mem_cells hShA
      exact ⟨by rw [hsp]; simp [a, Accessible, Agent.within, Agent.cta?], by rw [hsp]; trivial⟩
    · have hsp : p.space = .shared (GemmConfig.ctaOf bx by_) := Region.space_of_mem_cells hShB
      exact ⟨by rw [hsp]; simp [a, Accessible, Agent.within, Agent.cta?], by rw [hsp]; trivial⟩
  refine ⟨_, step.segment hat (by simp [gemmLaunch, ctaCoords?_ctaOf hbx hby]) rfl hacc hpip, ?_⟩
  rfl

theorem gemmLaunch_no_fault {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {sched : Schedule} {final : Config Unit}
    (run : Run (gemmLaunch w R cfg) ((gemmLaunch w R cfg).initial init) sched final) :
    ¬ Fault (gemmLaunch w R cfg) final := by
  have inv := launchInv_run w R cfg init run
  rintro (⟨a, cursor, hpc, hnoStep, _⟩ | ⟨o, ho, _⟩)
  · obtain ⟨rfl, hsome⟩ := inv.pcReady a cursor hpc
    obtain ⟨⟨bx, by_⟩, hcoords⟩ := Option.isSome_iff_exists.1 hsome
    obtain ⟨rfl, hbx, hby⟩ := ctaCoords?_eq_some_iff.1 hcoords
    obtain ⟨next, hst, _⟩ := cta_step_exists w R cfg init inv hbx hby hpc
    exact hnoStep ⟨next, hst⟩
  · rw [inv.pendingEmpty] at ho; cases ho

theorem gemmLaunch_safe {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) : Safe (gemmLaunch w R cfg) init :=
  ⟨gemmLaunch_soundLaunch w R cfg, gemmLaunch_drf w R cfg init,
   fun _ _ run => gemmLaunch_no_fault w R cfg init run⟩

/-- Drain any list of grid coordinates `(bx, by_)` from a reachable configuration. -/
private theorem drain_coords {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) :
    ∀ (coords : List (Nat × Nat)) (c : Config Unit),
      LaunchInv R cfg init c →
      (∀ xy ∈ coords, xy.1 < cfg.gridN ∧ xy.2 < cfg.gridM) →
      ∃ rest g, Run (gemmLaunch w R cfg) c rest g ∧
        LaunchInv R cfg init g ∧
        (∀ a, c.pc a = none → g.pc a = none) ∧
        (∀ xy ∈ coords, g.pc (.cta (GemmConfig.ctaOf xy.1 xy.2)) = none) := by
  intro coords
  induction coords with
  | nil =>
    intro c inv _
    exact ⟨[], c, .nil c, inv, fun _ h => h, fun _ h => by cases h⟩
  | cons xy rest ih =>
    intro c inv hbounds
    obtain ⟨hbx, hby⟩ := hbounds xy List.mem_cons_self
    have hrest_bounds : ∀ z ∈ rest, z.1 < cfg.gridN ∧ z.2 < cfg.gridM :=
      fun z hz => hbounds z (List.mem_cons_of_mem _ hz)
    cases hpc : c.pc (.cta (GemmConfig.ctaOf xy.1 xy.2)) with
    | none =>
      obtain ⟨cs, g, hrun, invG, hkeep, hdone⟩ := ih c inv hrest_bounds
      refine ⟨cs, g, hrun, invG, hkeep, fun z hz => ?_⟩
      rcases List.mem_cons.1 hz with rfl | hz'
      · exact hkeep _ hpc
      · exact hdone z hz'
    | some cur =>
      obtain ⟨rfl, _⟩ := inv.pcReady _ cur hpc
      obtain ⟨next, hst, hpcNext⟩ := cta_step_exists w R cfg init inv hbx hby hpc
      have invNext := launchInv_step w R cfg init inv hst
      obtain ⟨cs, g, hrun, invG, hkeep, hdone⟩ := ih next invNext hrest_bounds
      refine ⟨.agent (.cta (GemmConfig.ctaOf xy.1 xy.2)) :: cs, g, .cons hst hrun, invG, ?_, ?_⟩
      · intro a ha
        apply hkeep a
        rw [hpcNext]
        by_cases hEq : a = .cta (GemmConfig.ctaOf xy.1 xy.2)
        · subst hEq; simp
        · simp [Function.update_of_ne hEq, ha]
      · intro z hz
        rcases List.mem_cons.1 hz with rfl | hz'
        · apply hkeep
          rw [hpcNext]; simp
        · exact hdone z hz'

theorem gemmLaunch_canCompleteFromEveryPrefix {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) :
    CanCompleteFromEveryPrefix (gemmLaunch w R cfg) init := by
  intro sched f run
  have inv := launchInv_run w R cfg init run
  let allCoords : List (Nat × Nat) :=
    (List.range cfg.gridN).flatMap fun bx => (List.range cfg.gridM).map (bx, ·)
  have hbounds : ∀ xy ∈ allCoords, xy.1 < cfg.gridN ∧ xy.2 < cfg.gridM := by
    intro xy hxy
    simp only [allCoords, List.mem_flatMap, List.mem_map, List.mem_range] at hxy
    obtain ⟨bx, hbx, by_, hby, rfl⟩ := hxy
    exact ⟨hbx, hby⟩
  obtain ⟨rest, g, hrun, invG, _, hdone⟩ := drain_coords w R cfg init allCoords f inv hbounds
  refine ⟨rest, g, hrun, ?_, fun _ ho => by rw [invG.pendingEmpty] at ho; cases ho⟩
  intro a
  cases hpc : g.pc a with
  | none => rfl
  | some cur =>
    obtain ⟨_, hsome⟩ := invG.pcReady a cur hpc
    obtain ⟨⟨bx, by_⟩, hcoords⟩ := Option.isSome_iff_exists.1 hsome
    obtain ⟨rfl, hbx, hby⟩ := ctaCoords?_eq_some_iff.1 hcoords
    have hmem : (bx, by_) ∈ allCoords := by
      simp only [allCoords, List.mem_flatMap, List.mem_map, List.mem_range]
      exact ⟨bx, hbx, by_, hby, rfl⟩
    rw [hdone (bx, by_) hmem] at hpc
    cases hpc

theorem gemmLaunch_completes {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) : Completes (gemmLaunch w R cfg) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    gemmLaunch_canCompleteFromEveryPrefix w R cfg init [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, gemmLaunch_drf w R cfg init sched final hrun⟩

/-! ## Exact all-schedules final memory characterization -/

/-- Every complete execution of `gemmLaunch w R cfg` agrees with `expectedGlobalCell R sh init`
on EVERY `.global 0` cell: exact `gemmSpecCell R sh init r c` on all `M × N` cells of `C`, and
exact frame preservation `init.cell p` on every global cell outside `matCSet sh`. -/
theorem gemmLaunch_complete_global {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {sched : Schedule} {final : Config Unit}
    (run : Run (gemmLaunch w R cfg) ((gemmLaunch w R cfg).initial init) sched final)
    (comp : Complete final) :
    (∀ r : Fin sh.M, ∀ c : Fin sh.N,
      final.mem.cell (addrC sh r.val c.val) = gemmSpecCell R sh init r.val c.val) ∧
    (∀ p : Addr, p.space = .global 0 → p ∉ matCSet sh → final.mem.cell p = init.cell p) ∧
    (∀ p : Addr, p.space = .global 0 →
      final.mem.cell p = expectedGlobalCell R sh init p) := by
  have inv := launchInv_run w R cfg init run
  have hC : ∀ r : Fin sh.M, ∀ c : Fin sh.N,
      final.mem.cell (addrC sh r.val c.val) = gemmSpecCell R sh init r.val c.val := by
    intro r c
    let by_ := r.val / cfg.blockM
    let m := r.val % cfg.blockM
    let bx := c.val / cfg.blockN
    let n := c.val % cfg.blockN
    have hby : by_ < cfg.gridM := by
      have hr : r.val < cfg.gridM * cfg.blockM := by rw [cfg.gridM_mul_blockM]; exact r.isLt
      exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hbx : bx < cfg.gridN := by
      have hc : c.val < cfg.gridN * cfg.blockN := by rw [cfg.gridN_mul_blockN]; exact c.isLt
      exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hm : m < cfg.blockM := Nat.mod_lt r.val cfg.hBM_pos
    have hn : n < cfg.blockN := Nat.mod_lt c.val cfg.hBN_pos
    have hr_eq : by_ * cfg.blockM + m = r.val := by
      have := Nat.div_add_mod r.val cfg.blockM; rw [Nat.mul_comm] at this; exact this
    have hc_eq : bx * cfg.blockN + n = c.val := by
      have := Nat.div_add_mod c.val cfg.blockN; rw [Nat.mul_comm] at this; exact this
    have htd := inv.tileDone bx by_ hbx hby (comp.1 (.cta (GemmConfig.ctaOf bx by_))) m hm n hn
    rwa [hr_eq, hc_eq] at htd
  refine ⟨hC, inv.globalFrame, fun p hsp => ?_⟩
  by_cases hmem : p ∈ matCSet sh
  · obtain ⟨r, hr, c, hc, rfl⟩ := hmem
    rw [hC ⟨r, hr⟩ ⟨c, hc⟩, expectedGlobalCell_at_C R sh init hr hc]
  · rw [inv.globalFrame p hsp hmem, expectedGlobalCell_outside_C R sh init hsp hmem]

/-- Every `GlobalObserver` attains the unique output `obs (expectedGlobalCell R sh init)` on
`gemmLaunch w R cfg`. -/
theorem gemmLaunch_completeOutput_iff {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg : GemmConfig sh) (init : DistState) {O : Type} (obs : (Addr → MemCell) → O)
    (hobs : GlobalObserver obs) (out : O) :
    CompleteOutput (gemmLaunch w R cfg) init obs out ↔
      out = obs (expectedGlobalCell R sh init) := by
  constructor
  · rintro ⟨sched, final, hrun, hcomp, rfl⟩
    exact hobs final.mem.cell (expectedGlobalCell R sh init)
      (gemmLaunch_complete_global w R cfg init hrun hcomp).2.2
  · rintro rfl
    obtain ⟨sched, final, hrun, hcomp, _⟩ := gemmLaunch_completes w R cfg init
    exact ⟨sched, final, hrun, hcomp,
      hobs final.mem.cell (expectedGlobalCell R sh init)
        (gemmLaunch_complete_global w R cfg init hrun hcomp).2.2⟩

/-! ## Headline Parametric Theorem (V3.4 / #252) -/

/-- **Headline Theorem (V3.4 / #252): Parametric TileLang GEMM Equivalence across Block Sizes and `num_stages`.**

For EVERY problem shape `sh : GemmShape` (`0 < M`, `0 < N`, `0 < K`), EVERY rounding model
`R : RoundingModel`, EVERY `CellWrites w`, EVERY initial state `init : DistState`, and ANY
TWO admitted configurations `cfg₁ cfg₂ : GemmConfig sh` (arbitrary positive block sizes
`(blockM₁, blockN₁, blockK₁)` and `(blockM₂, blockN₂, blockK₂)` dividing `(M, N, K)`, and
arbitrary pipeline stage depths `numStages₁ numStages₂ : Nat`):

1. Both configurations pass A5.8 quoted TileLang GEMM admission and `LoopForm.erasePipelining`
   erasure to `quotedGemmSerial`; body elaboration to `[T.copy, T.copy, T.gemm]` and the Q5c
   checked schedule are proved per configuration in `GemmConfig.a58_surface_erasure`.
2. Both multi-CTA launches `gemmLaunch w R cfg₁` and `gemmLaunch w R cfg₂` are `SoundLaunch`,
   `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, and `Completes`.
3. **V1 Equivalence (`DistEquiv`):** `gemmLaunch w R cfg₁` and `gemmLaunch w R cfg₂` are
   `DistEquiv` on `observeC sh` and on **every** `GlobalObserver`.
4. Across **every** pair of complete schedules of `cfg₁` and `cfg₂`, every output cell
   `C[r, c]` agrees identically and equals `gemmSpecCell R sh init r c`, and every global cell
   outside `matCSet sh` equals `init.cell p`.

Accumulation is an exact real sum (`gemmContract`); `R` rounds only the fp16 loads and the final
store. The K-reduction order is not modeled, so this is not an FP-accumulation equivalence across
`blockK`. -/
theorem tilelang_gemm_params_equiv {sh : GemmShape} (w : CellWrites) (R : RoundingModel)
    (cfg₁ cfg₂ : GemmConfig sh) (init : DistState) :
    let L₁ := gemmLaunch w R cfg₁
    let L₂ := gemmLaunch w R cfg₂
    -- (1) A5.8 surface admission, pipelining erasure, body elaboration, and checked schedule
    (quotedGemmPipelined.accepted = true ∧
     ((quotedGemmPipelinedAt cfg₁.numStages cfg₁.blockM cfg₁.blockN cfg₁.blockK).bind
         directKernelLoopForms).map (List.map LoopForm.erasePipelining) =
       (quotedGemmSerialAt cfg₁.blockM cfg₁.blockN cfg₁.blockK).bind directKernelLoopForms ∧
     ((quotedGemmPipelinedAt cfg₂.numStages cfg₂.blockM cfg₂.blockN cfg₂.blockK).bind
         directKernelLoopForms).map (List.map LoopForm.erasePipelining) =
       (quotedGemmSerialAt cfg₂.blockM cfg₂.blockN cfg₂.blockK).bind directKernelLoopForms) ∧
    -- (2) Safety, DRF, and completion for both launches
    (SoundLaunch L₁ ∧ DRF L₁ init ∧ Safe L₁ init ∧
      CanCompleteFromEveryPrefix L₁ init ∧ Completes L₁ init) ∧
    (SoundLaunch L₂ ∧ DRF L₂ init ∧ Safe L₂ init ∧
      CanCompleteFromEveryPrefix L₂ init ∧ Completes L₂ init) ∧
    -- (3) V1 equivalence (`DistEquiv`) on `observeC sh` and every `GlobalObserver`
    DistEquiv L₁ L₂ init (observeC sh) ∧
    (∀ {O : Type} (obs : (Addr → MemCell) → O), GlobalObserver obs → DistEquiv L₁ L₂ init obs) ∧
    -- (4) Exact all-schedules cell-by-cell output and global frame agreement
    (∀ sched₁ f₁ sched₂ f₂,
      Run L₁ (L₁.initial init) sched₁ f₁ → Complete f₁ →
      Run L₂ (L₂.initial init) sched₂ f₂ → Complete f₂ →
      (∀ (r : Fin sh.M) (c : Fin sh.N),
        f₁.mem.cell (addrC sh r.val c.val) = f₂.mem.cell (addrC sh r.val c.val) ∧
        f₁.mem.cell (addrC sh r.val c.val) = gemmSpecCell R sh init r.val c.val) ∧
      (∀ p : Addr, p.space = .global 0 → p ∉ matCSet sh →
        f₁.mem.cell p = init.cell p ∧ f₂.mem.cell p = init.cell p)) := by
  intro L₁ L₂
  have hs₁ := cfg₁.a58_surface_erasure
  have hs₂ := cfg₂.a58_surface_erasure
  have hDistAny : ∀ {O : Type} (obs : (Addr → MemCell) → O), GlobalObserver obs →
      DistEquiv L₁ L₂ init obs := fun obs hobs out => by
    rw [gemmLaunch_completeOutput_iff w R cfg₁ init obs hobs out,
        gemmLaunch_completeOutput_iff w R cfg₂ init obs hobs out]
  refine ⟨⟨hs₁.1, hs₁.2.2.1, hs₂.2.2.1⟩,
    ⟨gemmLaunch_soundLaunch w R cfg₁, gemmLaunch_drf w R cfg₁ init,
     gemmLaunch_safe w R cfg₁ init, gemmLaunch_canCompleteFromEveryPrefix w R cfg₁ init,
     gemmLaunch_completes w R cfg₁ init⟩,
    ⟨gemmLaunch_soundLaunch w R cfg₂, gemmLaunch_drf w R cfg₂ init,
     gemmLaunch_safe w R cfg₂ init, gemmLaunch_canCompleteFromEveryPrefix w R cfg₂ init,
     gemmLaunch_completes w R cfg₂ init⟩,
    hDistAny (observeC sh) (observeC_globalObserver sh),
    hDistAny,
    fun s₁ f₁ s₂ f₂ r₁ c₁ r₂ c₂ => ?_⟩
  have hg₁ := gemmLaunch_complete_global w R cfg₁ init r₁ c₁
  have hg₂ := gemmLaunch_complete_global w R cfg₂ init r₂ c₂
  refine ⟨fun r c => ⟨(hg₁.1 r c).trans (hg₂.1 r c).symm, hg₁.1 r c⟩,
    fun p hsp hout => ⟨hg₁.2.1 p hsp hout, hg₂.2.1 p hsp hout⟩⟩

#axiomsClean tilelang_gemm_params_equiv
#print_trust_assumptions tilelang_gemm_params_equiv

end
end VeriTile.Bench.Equiv.GemmParams
