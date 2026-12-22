import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Dist.ScopeCheck
import bench.dist.moe.moe_reduce_ar.Proofs.Reference
import bench.tilelang.moe.moe_reduce_ar.Kernels
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.22 (`#287`): TileScale `moe_reduce_ar` — 6-Actor S4 `Dist.Launch`, Lowerings, and Scope Check

**Transcription status:** Hand-written 6-actor S4 `Dist.Launch` model of the authored TileScale
`moe_reduce_ar` kernel (`bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py`, API pin
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; no upstream TileScale
`moe_reduce_ar` source exists; TileScale front-end admission `#1606` landed via #2375, but there
is no lowering from an admitted program to a `Dist.Launch`).
Every synchronization event and every communicating PC of `tsLaunch` is directly linked to the
primitive-lowering theorems in `bench/tilelang/moe/moe_reduce_ar/Kernels.lean`
(`tsLaunch_events_match_tilescale_lowerings`).

Geometry: `WORLD_SIZE = 2`, `ntokens = 1`, `TOPK = 2`, `N = 2`, `N_CHUNKS = 1`, matching D5
`bench/dist/moe/moe_reduce_ar/` (`Inputs := Fin 2 → Fin 2 → Fin 2 → ℝ`), parameterized by:
- `crossScope : Scope` (`.sys` for the authored kernel; `.gpu` for the device-scope downgrade
  negative control),
- `prodRepair : Bool` (`true` for GPU `acq_rel` producer counter ADD; `false` for unrepaired
  GPU `release`),
- `reach : ShmemReach`, `w : CellWrites`, and arbitrary real post-GEMM inputs
  `vals : Fin 2 → Fin 2 → Fin 2 → ℝ`.

Actors (6 CTAs across 2 ranks):
- **4 producer CTAs** `tsProd r s` (`r, s : Fin 2`): store rank `r`'s expert slot `s` across
  both columns into `gemmAddr r s col`, execute
  `T.atom_add(gemm_counter[0], 1, scope="gpu", sem="acq_rel" / "release")`, and the
  last-arriving CTA (`old == 1`) publishes `T.st(gemm_done_flag[0], 1, scope="gpu", sem="release")`
  and resets `T.st(gemm_counter[0], 0, scope="gpu", sem="relaxed")`.
- **2 consumer CTAs** `tsCons r` (`r : Fin 2`, matching `with T.Kernel(1, threads=threads)` in
  `moe_reduce_ar.py`):
  1. Wait GPU-acquire on `gemm_done_flag[0] == 1`;
  2. Sum local expert slots `0` then `1` (`tsSlotOrder`) per column into local symmetric
     `reduceAddr r col = ⟨.global r.val, "symm_reduce_buffer", col.val⟩`;
  3. Publish `T.st(topk_done_flag[otherRank r, r], 1, scope=crossScope, sem="release")` and
     wait `T.wait_eq(topk_done_flag[r, otherRank r], 1, scope=crossScope, semantics="acquire")`;
  4. Pull rank `0`'s and rank `1`'s `symm_reduce_buffer` via `T.get_block` and sum in explicit
     canonical rank order `tsRankOrder = fun _ _ => .add (.input 0) (.input 1)` into
     `outAddr r col = ⟨.global r.val, "symm_output_buffer", col.val⟩`.

All physical output addresses `outAddr r col` (`r, col : Fin 2`) coincide definitionally with
Triton-distributed D5 `Contract.outCell r.val col.val` and `RepairedSourceConsumer.outCell r.val col.val`.
-/

namespace VeriTile.Bench.TileScale.MoeReduceAR.Proof

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.TileScale.MoeReduceAR.Kernels

noncomputable section

/-! ## 1. Ranks, Actors, Physical Addresses, and Explicit Reduction Orders -/

/-- Post-GEMM real input tensor: `vals r slot col` is rank `r`, expert slot `slot`, column `col`
(1 token, 2 ranks, 2 expert slots, 2 columns — identical type to D5 `Contract.Inputs`). -/
abbrev Inputs := Fin 2 → Fin 2 → Fin 2 → ℝ

/-- Other rank in a 2-rank intra-node group. -/
def otherRank (r : Fin 2) : Fin 2 := ⟨1 - r.val, by omega⟩

theorem otherRank_invol (r : Fin 2) : otherRank (otherRank r) = r := by
  fin_cases r <;> decide

theorem otherRank_ne (r : Fin 2) : otherRank r ≠ r := by
  fin_cases r <;> decide

theorem otherRank_inj {r1 r2 : Fin 2} (h : otherRank r1 = otherRank r2) : r1 = r2 := by
  rw [← otherRank_invol r1, ← otherRank_invol r2, h]

theorem otherRank_of_ne {r1 r2 : Fin 2} (h : r1 ≠ r2) : otherRank r1 = r2 := by
  fin_cases r1 <;> fin_cases r2 <;> simp_all [otherRank]

theorem fin2_cases (x : Fin 2) : x = 0 ∨ x = 1 := by
  fin_cases x <;> simp

/-- Producer CTA `(r, s)`: rank `r`, expert-slot tile `s`. -/
def prodCta (r s : Fin 2) : Cta := ⟨r.val, [0, s.val]⟩
/-- Consumer CTA `r`: rank `r` (`with T.Kernel(1, threads=threads)`). -/
def consCta (r : Fin 2) : Cta := ⟨r.val, [1, 0]⟩

def tsProd (r s : Fin 2) : Agent := .cta (prodCta r s)
def tsCons (r : Fin 2) : Agent := .cta (consCta r)

theorem tsProd_inj {r1 s1 r2 s2 : Fin 2} (h : tsProd r1 s1 = tsProd r2 s2) :
    r1 = r2 ∧ s1 = s2 := by
  simp only [tsProd, prodCta, Agent.cta.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem tsCons_inj {r1 r2 : Fin 2} (h : tsCons r1 = tsCons r2) : r1 = r2 := by
  simp only [tsCons, consCta, Agent.cta.injEq, Cta.mk.injEq, and_true] at h
  exact Fin.ext h

theorem tsProd_ne_tsCons (r1 s1 r2 : Fin 2) : tsProd r1 s1 ≠ tsCons r2 := by
  intro h; simp [tsProd, tsCons, prodCta, consCta] at h

/-- Symmetric-heap predicate matching `create_moe_ar_context` (`moe_reduce_ar.py`). -/
def isSymm (reg : RegionName) : Bool :=
  reg == "symm_reduce_buffer" || reg == "topk_done_flag" || reg == "symm_output_buffer"

/-- Local grouped-GEMM output cell on rank `r`, expert slot `slot`, col `col`. -/
def gemmAddr (r slot col : Fin 2) : Addr :=
  ⟨.global r.val, "grouped_gemm_out", slot.val * 2 + col.val⟩
/-- Local int32 last-tile counter word `gemm_counter[0]` on rank `r`. -/
def cntAddr (r : Fin 2) : Addr := ⟨.global r.val, "gemm_counter", 0⟩
/-- Local int32 ready flag `gemm_done_flag[0]` on rank `r`. -/
def flagAddr (r : Fin 2) : Addr := ⟨.global r.val, "gemm_done_flag", 0⟩
/-- Symmetric local top-k reduced buffer cell `symm_reduce_buffer[col]` on rank `r`. -/
def reduceAddr (r col : Fin 2) : Addr := ⟨.global r.val, "symm_reduce_buffer", col.val⟩
/-- Symmetric cross-rank ready slot `topk_done_flag[dst, src]` on rank `dst` written by rank `src`. -/
def topkDoneAddr (dst src : Fin 2) : Addr := ⟨.global dst.val, "topk_done_flag", src.val⟩
/-- Symmetric final all-reduce output cell `symm_output_buffer[col]` on rank `r`. -/
def outAddr (r col : Fin 2) : Addr := ⟨.global r.val, "symm_output_buffer", col.val⟩

theorem reduceAddr_symm (r col : Fin 2) : isSymm (reduceAddr r col).region = Bool.true := by
  simp [isSymm, reduceAddr]

theorem topkDoneAddr_symm (dst src : Fin 2) : isSymm (topkDoneAddr dst src).region = Bool.true := by
  simp [isSymm, topkDoneAddr]

theorem outAddr_symm (r col : Fin 2) : isSymm (outAddr r col).region = Bool.true := by
  simp [isSymm, outAddr]

theorem gemmAddr_inj {r1 s1 c1 r2 s2 c2 : Fin 2}
    (h : gemmAddr r1 s1 c1 = gemmAddr r2 s2 c2) :
    r1 = r2 ∧ s1 = s2 ∧ c1 = c2 := by
  simp only [gemmAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext (by omega), Fin.ext (by omega)⟩

theorem cntAddr_inj {r1 r2 : Fin 2} (h : cntAddr r1 = cntAddr r2) : r1 = r2 := by
  simp only [cntAddr, Addr.mk.injEq, Space.global.injEq, and_true] at h
  exact Fin.ext h

theorem flagAddr_inj {r1 r2 : Fin 2} (h : flagAddr r1 = flagAddr r2) : r1 = r2 := by
  simp only [flagAddr, Addr.mk.injEq, Space.global.injEq, and_true] at h
  exact Fin.ext h

theorem reduceAddr_inj {r1 c1 r2 c2 : Fin 2}
    (h : reduceAddr r1 c1 = reduceAddr r2 c2) : r1 = r2 ∧ c1 = c2 := by
  simp only [reduceAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem topkDoneAddr_inj {d1 s1 d2 s2 : Fin 2}
    (h : topkDoneAddr d1 s1 = topkDoneAddr d2 s2) : d1 = d2 ∧ s1 = s2 := by
  simp only [topkDoneAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem outAddr_inj {r1 c1 r2 c2 : Fin 2} (h : outAddr r1 c1 = outAddr r2 c2) : r1 = r2 ∧ c1 = c2 := by
  simp only [outAddr, Addr.mk.injEq, Space.global.injEq, true_and] at h
  exact ⟨Fin.ext h.1, Fin.ext h.2⟩

/-- Explicit local expert-slot reduction order (`for k in T.serial(TOPK):` in `moe_reduce_ar.py`):
slot 0 added before slot 1. -/
def tsSlotOrder : ReduceOrder (Fin 2) := .add (.input 0) (.input 1)

/-- Explicit cross-rank all-reduce order (`for src_rank in T.serial(num_ranks):` in
`moe_reduce_ar.py`): rank 0 added before rank 1 at every destination rank and column. -/
def tsRankOrder : Fin 2 → Fin 1 × Fin 2 → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

theorem tsSlotOrder_covers : tsSlotOrder.Covers := by decide

theorem tsRankOrder_covers (r : Fin 2) (c : Fin 2) : (tsRankOrder r (0, c)).Covers :=
  tsSlotOrder_covers

/-- Embed 2×2×2 `Inputs` into D5 `Reference.output`'s `(ranks=2, tokens=1, slots=2, cols=2)` shape. -/
def toRefRows (vals : Inputs) : Fin 2 → Fin 1 → Fin 2 → Fin 2 → ℝ :=
  fun r _ k c => vals r k c

/-- Address predicate covering all 6 TileScale memory regions (used for the tight frame). -/
inductive IsTSCell : Addr → Prop
  | gemm (r slot col : Fin 2) : IsTSCell (gemmAddr r slot col)
  | cnt (r : Fin 2) : IsTSCell (cntAddr r)
  | flag (r : Fin 2) : IsTSCell (flagAddr r)
  | reduce (r col : Fin 2) : IsTSCell (reduceAddr r col)
  | topkDone (d src : Fin 2) : IsTSCell (topkDoneAddr d src)
  | out (r col : Fin 2) : IsTSCell (outAddr r col)

/-! ## 2. Footprint-Sound Segments -/

/-- Read a finite real payload from a BF16 `MemCell`. -/
def readBF16Real? (c : MemCell) : Option ℝ :=
  match c.readAs .bf16 with
  | some (some x) => some x
  | _ => none

theorem readBF16Real?_of (x : ℝ) : readBF16Real? (.of .bf16 (some x)) = some x := by
  simp [readBF16Real?, MemCell.readAs, MemCell.of]

/-- Apply a finite list of global `(Addr, MemCell)` updates via `DistState.putCell`. -/
def applyWrites (σ : DistState) (ws : List (Addr × MemCell)) : DistState :=
  ws.foldl (fun s pv => s.putCell pv.1 pv.2) σ

private theorem applyWrites_numRanks (σ : DistState) (ws : List (Addr × MemCell)) :
    (applyWrites σ ws).numRanks = σ.numRanks := by
  induction ws generalizing σ with
  | nil => rfl
  | cons _ _ ih => exact ih _

private theorem applyWrites_context (σ : DistState) (ws : List (Addr × MemCell)) :
    (applyWrites σ ws).context = σ.context := by
  induction ws generalizing σ with
  | nil => rfl
  | cons _ _ ih => exact ih _

theorem applyWrites_cell_not_mem (σ : DistState) (ws : List (Addr × MemCell))
    {p : Addr} (hp : p ∉ ws.map Prod.fst) :
    (applyWrites σ ws).cell p = σ.cell p := by
  induction ws generalizing σ with
  | nil => rfl
  | cons pv rest ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at hp
    rw [applyWrites, List.foldl_cons]
    change (applyWrites (σ.putCell pv.1 pv.2) rest).cell p = σ.cell p
    rw [ih (σ.putCell pv.1 pv.2) hp.2, DistState.cell_putCell_ne σ hp.1 pv.2]

private theorem applyWrites_cell_congr (σ₁ σ₂ : DistState) (ws : List (Addr × MemCell))
    {p : Addr} (hp : p ∈ ws.map Prod.fst) :
    (applyWrites σ₁ ws).cell p = (applyWrites σ₂ ws).cell p := by
  induction ws generalizing σ₁ σ₂ with
  | nil => simp at hp
  | cons pv rest ih =>
    simp only [List.map_cons, List.mem_cons] at hp
    by_cases hrest : p ∈ rest.map Prod.fst
    · exact ih _ _ hrest
    · rcases hp with rfl | hmem
      · rw [applyWrites, List.foldl_cons, applyWrites, List.foldl_cons]
        change (applyWrites (σ₁.putCell pv.1 pv.2) rest).cell pv.1 =
          (applyWrites (σ₂.putCell pv.1 pv.2) rest).cell pv.1
        rw [applyWrites_cell_not_mem _ rest hrest, applyWrites_cell_not_mem _ rest hrest,
          DistState.cell_putCell, DistState.cell_putCell]
      · exact absurd hmem hrest

private theorem setView_self (σ : DistState) (a : Agent) : σ.setView a (σ.view a) = σ := by
  rw [DistState.setView_eq_setSubView, DistState.view_eq_subView]
  exact σ.setSubView_subView a

private theorem globalUpdate_eq_setView (c : Cta) (σ σ' : DistState)
    (hRanks : σ'.numRanks = σ.numRanks)
    (hCtx : σ'.context = σ.context)
    (hNonVis : ∀ p, ¬ ViewName.Visible (.cta c) p → σ'.cell p = σ.cell p) :
    ∃ b, σ' = σ.setView (.cta c) b := by
  let b : BlockState :=
    { σ.view (.cta c) with mem := fun name i => σ'.cell (ViewName.address (.cta c) name i) }
  refine ⟨b, ?_⟩
  have h1 : (σ.setView (.cta c) b).numRanks = σ.numRanks := rfl
  have h2 : (σ.setView (.cta c) b).cell = σ'.cell := by
    funext p
    by_cases hv : ViewName.Visible (.cta c) p
    · have hsub := σ.subView_mem_after_write (w := .cta c) (r := .cta c)
        (cw := c) (cr := c) rfl rfl b p hv hv
      rw [(σ.setSubView (.cta c) b).subView_mem_visible (a := .cta c) (c := c) rfl p hv] at hsub
      change (σ.setSubView (.cta c) b).cell p = σ'.cell p
      rw [hsub]
      simp only [b, ViewName.address_name]
    · change (σ.setSubView (.cta c) b).cell p = σ'.cell p
      rw [σ.cell_setSubView_of_not_visible (.cta c) b p hv, hNonVis p hv]
  have h3 : (σ.setView (.cta c) b).context = σ.context := by
    funext t
    by_cases ht : t = .cta c
    · subst ht
      have hself := congrArg (fun s : DistState => s.context (.cta c)) (σ.setSubView_subView (.cta c))
      exact hself
    · exact σ.context_setSubView_ne ht b
  cases σ; cases σ'; dsimp only at hRanks hCtx h1 h2 h3
  subst hRanks; subst hCtx
  congr 1; exact h2.symm; exact h3.symm

private theorem sameLocal_refl (a : Agent) (σ : DistState) : DistState.SameLocal a σ σ := by
  unfold DistState.SameLocal DistState.view
  cases a <;> rfl

private theorem sameLocal_putCell_left (a : Agent) (σ₁ σ₂ : DistState) (p : Addr) (v : MemCell)
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a (σ₁.putCell p v) σ₂ := by
  unfold DistState.SameLocal DistState.view at h ⊢
  cases a <;> exact h

private theorem sameLocal_putCell_right (a : Agent) (σ₁ σ₂ : DistState) (p : Addr) (v : MemCell)
    (h : DistState.SameLocal a σ₁ σ₂) : DistState.SameLocal a σ₁ (σ₂.putCell p v) := by
  unfold DistState.SameLocal DistState.view at h ⊢
  cases a <;> apply BlockState.ext <;> intros <;> first
    | rfl
    | exact congrFun (congrFun (congrFun (congrArg BlockState.regs h) _) _) _
    | exact congrFun (congrArg BlockState.pids h) _
    | exact congrFun (congrFun (congrArg BlockState.undef h) _) _
    | exact congrFun (congrArg BlockState.numPids h) _

private theorem applyWrites_sameLocal_left (a : Agent) (ws : List (Addr × MemCell))
    {σ₁ σ₂ : DistState} (h : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a (applyWrites σ₁ ws) σ₂ := by
  induction ws generalizing σ₁ with
  | nil => exact h
  | cons pv _ ih => exact ih (sameLocal_putCell_left a σ₁ σ₂ pv.1 pv.2 h)

private theorem applyWrites_sameLocal_right (a : Agent) (ws : List (Addr × MemCell))
    {σ₁ σ₂ : DistState} (h : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a σ₁ (applyWrites σ₂ ws) := by
  induction ws generalizing σ₂ with
  | nil => exact h
  | cons pv _ ih => exact ih (sameLocal_putCell_right a σ₁ σ₂ pv.1 pv.2 h)

private theorem applyWrites_sameLocal (a : Agent) (σ : DistState) (ws : List (Addr × MemCell)) :
    DistState.SameLocal a σ (applyWrites σ ws) :=
  applyWrites_sameLocal_right a ws (sameLocal_refl a σ)

/-- No-op CTA segment with empty footprints. -/
def idleSeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound where
  frame σ σ' h := by cases h; intro _ _; rfl
  confined σ σ' h := by
    cases h
    exact ⟨⟨σ.view a, (setView_self σ a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine σ₁ σ₂ _ hloc := ⟨rfl, rfl, fun σ₁' hrun => by
    cases hrun; exact ⟨σ₂, rfl, (fun _ h => by cases h), hloc⟩⟩

/-- Generic partial batch-write segment builder over fixed read/write `List Addr` footprints. -/
def globalPartialSeg (c : Cta) (rs ws : List Addr)
    (compute : List MemCell → Option (List (Addr × MemCell))) : Segment where
  agent := .cta c
  run σ := (compute (rs.map σ.cell)).map (applyWrites σ)
  reads _ := match rs with | [] => ∅ | _ => { p | p ∈ rs }
  writes _ := { p | p ∈ ws }

private theorem globalPartialSeg_footprintSound (c : Cta) (rs ws : List Addr)
    (compute : List MemCell → Option (List (Addr × MemCell)))
    (hWs : ∀ vals out, compute vals = some out → out.map Prod.fst = ws)
    (hGlob : ∀ p ∈ ws, ∃ r, p.space = .global r) :
    (globalPartialSeg c rs ws compute).FootprintSound := by
  constructor
  · intro σ σ' hrun p hp
    simp only [globalPartialSeg, Option.map_eq_some_iff] at hrun
    obtain ⟨out, hout, rfl⟩ := hrun
    apply applyWrites_cell_not_mem
    rw [hWs _ _ hout]
    exact hp
  · intro σ σ' hrun
    simp only [globalPartialSeg, Option.map_eq_some_iff] at hrun
    obtain ⟨out, hout, rfl⟩ := hrun
    refine ⟨globalUpdate_eq_setView c σ _ (applyWrites_numRanks _ _) (applyWrites_context _ _)
      fun p hnv => ?_, fun a _ _ => applyWrites_sameLocal a σ _⟩
    apply applyWrites_cell_not_mem
    rw [hWs _ _ hout]
    intro hmem
    obtain ⟨r, hr⟩ := hGlob p hmem
    apply hnv
    cases p with
    | mk sp reg off =>
      simp only at hr; subst hr
      exact ViewName.visible_global _ _ _ _
  · intro σ₁ σ₂ hag hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    simp only [globalPartialSeg, Option.map_eq_some_iff] at hrun ⊢
    obtain ⟨out, hout, rfl⟩ := hrun
    have hmap : rs.map σ₂.cell = rs.map σ₁.cell := by
      cases rs with
      | nil => rfl
      | cons r0 rs' =>
        apply List.map_congr_left
        intro p hp
        exact (hag p hp).symm
    refine ⟨applyWrites σ₂ out, ⟨out, by rw [hmap]; exact hout, rfl⟩, fun p hp => ?_, ?_⟩
    · apply applyWrites_cell_congr
      rw [hWs _ _ hout]
      exact hp
    · exact applyWrites_sameLocal_left (.cta c) _ (applyWrites_sameLocal_right (.cta c) _ hloc)

/-- Cells written by producer CTA `(r, s)`: both columns of expert slot `s`. -/
def prodWriteAddrs (r s : Fin 2) : List Addr :=
  [gemmAddr r s 0, gemmAddr r s 1]

/-- All 4 local `grouped_gemm_out` cells read by consumer CTA `r` in Phase 1. -/
def consLocalReadAddrs (r : Fin 2) : List Addr :=
  [gemmAddr r 0 0, gemmAddr r 1 0, gemmAddr r 0 1, gemmAddr r 1 1]

/-- Both local `symm_reduce_buffer` cells written by consumer CTA `r` in Phase 1. -/
def consLocalWriteAddrs (r : Fin 2) : List Addr :=
  [reduceAddr r 0, reduceAddr r 1]

/-- All 4 `symm_reduce_buffer` cells read by consumer CTA `r` via `T.get_block` in Phase 3. -/
def consAllReduceReadAddrs : List Addr :=
  [reduceAddr 0 0, reduceAddr 1 0, reduceAddr 0 1, reduceAddr 1 1]

/-- Both `symm_output_buffer` cells written by consumer CTA `r` in Phase 3. -/
def consAllReduceWriteAddrs (r : Fin 2) : List Addr :=
  [outAddr r 0, outAddr r 1]

/-- Producer post-GEMM BF16 store segment for `(r, s)`: stores both columns of expert slot `s`. -/
def prodStoreSeg (r s : Fin 2) (vals : Inputs) : Segment :=
  globalPartialSeg (prodCta r s) [] (prodWriteAddrs r s) fun _ =>
    some [(gemmAddr r s 0, .of .bf16 (some (vals r s 0))),
          (gemmAddr r s 1, .of .bf16 (some (vals r s 1)))]

/-- Consumer Phase 1 local top-k reduction segment on rank `r`:
sums expert slots in explicit order `tsSlotOrder` (slot 0 + slot 1) into `symm_reduce_buffer`. -/
def consLocalReduceSeg (r : Fin 2) : Segment :=
  globalPartialSeg (consCta r) (consLocalReadAddrs r) (consLocalWriteAddrs r) fun xs =>
    match xs with
    | [c00, c10, c01, c11] =>
      match readBF16Real? c00, readBF16Real? c10, readBF16Real? c01, readBF16Real? c11 with
      | some a0, some b0, some a1, some b1 =>
        some [(reduceAddr r 0, .of .bf16 (some (tsSlotOrder.eval ![a0, b0]))),
              (reduceAddr r 1, .of .bf16 (some (tsSlotOrder.eval ![a1, b1])))]
      | _, _, _, _ => none
    | _ => none

/-- Consumer Phase 3 cross-rank all-reduce segment (`T.get_block` + accumulate) on rank `r`:
reads rank 0's and rank 1's `symm_reduce_buffer` and sums them in explicit rank order `tsRankOrder`
(rank 0 added before rank 1, matching `for src_rank in T.serial(num_ranks):`). -/
def consAllReduceSeg (r : Fin 2) : Segment :=
  globalPartialSeg (consCta r) consAllReduceReadAddrs (consAllReduceWriteAddrs r) fun xs =>
    match xs with
    | [s00, s10, s01, s11] =>
      match readBF16Real? s00, readBF16Real? s10, readBF16Real? s01, readBF16Real? s11 with
      | some a0, some b0, some a1, some b1 =>
        some [(outAddr r 0, .of .bf16 (some ((tsRankOrder r (0, 0)).eval ![a0, b0]))),
              (outAddr r 1, .of .bf16 (some ((tsRankOrder r (0, 1)).eval ![a1, b1])))]
      | _, _, _, _ => none
    | _ => none

theorem prodStoreSeg_footprintSound (r s : Fin 2) (vals : Inputs) :
    (prodStoreSeg r s vals).FootprintSound := by
  apply globalPartialSeg_footprintSound
  · intro _ _ h; cases h; rfl
  · intro p hp
    simp only [prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> exact ⟨r.val, rfl⟩

theorem consLocalReduceSeg_footprintSound (r : Fin 2) :
    (consLocalReduceSeg r).FootprintSound := by
  apply globalPartialSeg_footprintSound
  · intro xs out h
    match xs with
    | [c00, c10, c01, c11] =>
      dsimp only at h
      split at h <;> try cases h
      rfl
    | [] | [_] | [_, _] | [_, _, _] | _ :: _ :: _ :: _ :: _ :: _ =>
      cases h
  · intro p hp
    simp only [consLocalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> exact ⟨r.val, rfl⟩

theorem consAllReduceSeg_footprintSound (r : Fin 2) :
    (consAllReduceSeg r).FootprintSound := by
  apply globalPartialSeg_footprintSound
  · intro xs out h
    match xs with
    | [s00, s10, s01, s11] =>
      dsimp only at h
      split at h <;> try cases h
      rfl
    | [] | [_] | [_, _] | [_, _, _] | _ :: _ :: _ :: _ :: _ :: _ =>
      cases h
  · intro p hp
    simp only [consAllReduceWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> exact ⟨r.val, rfl⟩

/-! ## 3. Emissions, Static S5 Scope Check, and Program Definitions -/

/-- Atomic increment by 1 on a natural-valued counter cell (`T.atom_add(..., 1)`). -/
def addOne : MemCell → MemCell
  | c => match c.readAs .nat with
         | some n => .of .nat (n + 1)
         | none => c

/-- Producer counter RMW emission (`ts.ar.prod_counter_add`, `moe_reduce_ar.py`). -/
def prodRmwEmit (prodRepair : Bool) (r s : Fin 2) : Emission :=
  ⟨tsProd r s, .access .update (cntAddr r) (.atomic .gpu (if prodRepair then .acqRel else .release)),
    .update addOne⟩

/-- Last-arriving producer flag publish (`ts.ar.prod_flag_publish`, `moe_reduce_ar.py`). -/
def prodFlagEmit (r s : Fin 2) : Emission :=
  ⟨tsProd r s, .access .store (flagAddr r) (.atomic .gpu .release), .store (.of .nat 1)⟩

/-- Last-arriving producer counter reset (`ts.ar.prod_counter_reset`, `moe_reduce_ar.py`). -/
def prodResetEmit (r s : Fin 2) : Emission :=
  ⟨tsProd r s, .access .store (cntAddr r) (.atomic .gpu .relaxed), .store (.of .nat 0)⟩

/-- Consumer GPU-acquire flag wait (`ts.ar.cons_flag_wait`, `moe_reduce_ar.py`). -/
def consWaitFlagEmit (r : Fin 2) : Emission :=
  ⟨tsCons r, .wait (.word (flagAddr r)) .eq 1 (.atomic .gpu .acquire), .noValue⟩

/-- Consumer cross-rank peer-ready publish (`ts.ar.cons_peer_ready_publish`, `moe_reduce_ar.py`). -/
def consPubReadyEmit (crossScope : Scope) (r : Fin 2) : Emission :=
  ⟨tsCons r, .access .store (topkDoneAddr (otherRank r) r) (.atomic crossScope .release),
    .store (.of .nat 1)⟩

/-- Consumer cross-rank peer-ready wait (`ts.ar.cons_peer_ready_wait`, `moe_reduce_ar.py`). -/
def consWaitPeerEmit (crossScope : Scope) (r : Fin 2) : Emission :=
  ⟨tsCons r, .wait (.word (topkDoneAddr r (otherRank r))) .eq 1 (.atomic crossScope .acquire),
    .noValue⟩

/-- Static S5 `ScopeReliance` list for all intra-rank and cross-rank handoffs of `tsLaunch`:
- Local counter handoffs between `tsProd r 0` and `tsProd r 1` (`gemmAddr r slot col`);
- Local flag handoffs from `tsProd r s` to `tsCons r` (`gemmAddr r slot col`);
- Cross-rank peer-ready handoffs from `tsCons r` to `tsCons (otherRank r)` (`reduceAddr r col`),
  parameterized by publisher scope `pubScope` and waiter scope `waitScope`. -/
def tsReliances (pubScope waitScope : Scope) : List ScopeReliance :=
  [ -- Intra-rank producer counter handoffs (rank 0 and rank 1, both arrival orders)
    ⟨gemmAddr 0 0 0, (tsProd 0 0, (prodRmwEmit Bool.true 0 0).event),
      (tsProd 0 1, (prodRmwEmit Bool.true 0 1).event)⟩,
    ⟨gemmAddr 0 1 0, (tsProd 0 1, (prodRmwEmit Bool.true 0 1).event),
      (tsProd 0 0, (prodRmwEmit Bool.true 0 0).event)⟩,
    ⟨gemmAddr 1 0 0, (tsProd 1 0, (prodRmwEmit Bool.true 1 0).event),
      (tsProd 1 1, (prodRmwEmit Bool.true 1 1).event)⟩,
    ⟨gemmAddr 1 1 0, (tsProd 1 1, (prodRmwEmit Bool.true 1 1).event),
      (tsProd 1 0, (prodRmwEmit Bool.true 1 0).event)⟩,
    -- Intra-rank producer-to-consumer flag handoffs (rank 0 and rank 1)
    ⟨gemmAddr 0 0 0, (tsProd 0 0, (prodFlagEmit 0 0).event),
      (tsCons 0, (consWaitFlagEmit 0).event)⟩,
    ⟨gemmAddr 0 1 0, (tsProd 0 1, (prodFlagEmit 0 1).event),
      (tsCons 0, (consWaitFlagEmit 0).event)⟩,
    ⟨gemmAddr 1 0 0, (tsProd 1 0, (prodFlagEmit 1 0).event),
      (tsCons 1, (consWaitFlagEmit 1).event)⟩,
    ⟨gemmAddr 1 1 0, (tsProd 1 1, (prodFlagEmit 1 1).event),
      (tsCons 1, (consWaitFlagEmit 1).event)⟩,
    -- Cross-rank peer-ready handoffs for all remote symm_reduce_buffer cells pulled via T.get_block
    ⟨reduceAddr 0 0, (tsCons 0, (consPubReadyEmit pubScope 0).event),
      (tsCons 1, (consWaitPeerEmit waitScope 1).event)⟩,
    ⟨reduceAddr 0 1, (tsCons 0, (consPubReadyEmit pubScope 0).event),
      (tsCons 1, (consWaitPeerEmit waitScope 1).event)⟩,
    ⟨reduceAddr 1 0, (tsCons 1, (consPubReadyEmit pubScope 1).event),
      (tsCons 0, (consWaitPeerEmit waitScope 0).event)⟩,
    ⟨reduceAddr 1 1, (tsCons 1, (consPubReadyEmit pubScope 1).event),
      (tsCons 0, (consWaitPeerEmit waitScope 0).event)⟩ ]

/-- Positive S5 scope-consistency check: with system-scope cross-rank handshakes,
every reliance of TileScale `moe_reduce_ar` passes signed `scopeConsistent` under any `reach`. -/
theorem tsScopeConsistent_sys (reach : ShmemReach) :
    scopeConsistent reach (tsReliances .sys .sys) = Bool.true := by
  cases reach <;> decide

/-- Negative S5 scope-consistency check: downgrading the cross-rank scope from `.sys` to `.gpu`
(on both sides, on the publisher only, or on the waiter only) fails signed `scopeConsistent`
under every `reach`. -/
theorem tsScopeConsistent_gpu_fails (reach : ShmemReach) :
    scopeConsistent reach (tsReliances .gpu .gpu) = Bool.false ∧
    scopeConsistent reach (tsReliances .gpu .sys) = Bool.false ∧
    scopeConsistent reach (tsReliances .sys .gpu) = Bool.false := by
  cases reach <;> refine ⟨by decide, by decide, by decide⟩

/-! ## 4. Program Counters, Actor Programs, and 6-Actor `tsLaunch` -/

/-- Program counter across all 6 actors of `tsLaunch`. -/
inductive PC where
  | prodStore
  | prodFlag
  | prodReset
  | prodFinish
  | consWaitFlag
  | consLocalReduce
  | consWaitPeer
  | consAllReduce
  deriving DecidableEq

/-- Producer continuation after counter RMW: last arriver (`old = 1`) publishes flag and resets. -/
def prodAfterRmw (vals : List (Option MemCell)) : PC :=
  match vals with
  | [some c] => if c.readAs .nat = some 1 then .prodFlag else .prodFinish
  | _ => .prodFinish

def prodProg (prodRepair : Bool) (r s : Fin 2) (vals : Inputs) : AgentProgram PC where
  segment
    | .prodStore => prodStoreSeg r s vals
    | _ => idleSeg (tsProd r s)
  next
    | .prodStore, _ => .emitGroup (prodRmwEmit prodRepair r s) [] prodAfterRmw
    | .prodFlag, _ => .emitGroup (prodFlagEmit r s) [] (fun _ => .prodReset)
    | .prodReset, _ => .emitGroup (prodResetEmit r s) [] (fun _ => .prodFinish)
    | _, _ => .finish

def consProg (crossScope : Scope) (r : Fin 2) : AgentProgram PC where
  segment
    | .consLocalReduce => consLocalReduceSeg r
    | .consAllReduce => consAllReduceSeg r
    | _ => idleSeg (tsCons r)
  next
    | .consWaitFlag, _ => .emitGroup (consWaitFlagEmit r) [] (fun _ => .consLocalReduce)
    | .consLocalReduce, _ => .emitGroup (consPubReadyEmit crossScope r) [] (fun _ => .consWaitPeer)
    | .consWaitPeer, _ => .emitGroup (consWaitPeerEmit crossScope r) [] (fun _ => .consAllReduce)
    | _, _ => .finish

def otherProg (a : Agent) : AgentProgram PC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Exact computable actor lookup helpers. -/
def prodLookup : Agent → Option (Fin 2 × Fin 2)
  | .cta ⟨r, [0, s]⟩ =>
      if hr : r < 2 then if hs : s < 2 then some (⟨r, hr⟩, ⟨s, hs⟩) else none else none
  | _ => none

def consLookup : Agent → Option (Fin 2)
  | .cta ⟨r, [1, 0]⟩ =>
      if hr : r < 2 then some ⟨r, hr⟩ else none
  | _ => none

theorem prodLookup_prod (r s : Fin 2) : prodLookup (tsProd r s) = some (r, s) := by
  simp [prodLookup, tsProd, prodCta, r.isLt, s.isLt]

theorem prodLookup_cons (r : Fin 2) : prodLookup (tsCons r) = none := by
  simp [prodLookup, tsCons, consCta]

theorem consLookup_cons (r : Fin 2) : consLookup (tsCons r) = some r := by
  simp [consLookup, tsCons, consCta, r.isLt]

theorem consLookup_prod (r s : Fin 2) : consLookup (tsProd r s) = none := by
  simp [consLookup, tsProd, prodCta]

theorem prodLookup_eq_some {a : Agent} {r s : Fin 2}
    (h : prodLookup a = some (r, s)) : a = tsProd r s := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pid⟩
    cases pid with
    | nil => simp [prodLookup] at h
    | cons p0 rest =>
      cases p0 with
      | zero =>
        cases rest with
        | nil => simp [prodLookup] at h
        | cons p1 rest1 =>
          cases rest1 with
          | nil =>
            simp only [prodLookup] at h
            by_cases hr : rk < 2
            · simp only [hr, ↓reduceDIte] at h
              by_cases hs : p1 < 2
              · simp only [hs, ↓reduceDIte, Option.some.injEq, Prod.mk.injEq] at h
                obtain ⟨rfl, rfl⟩ := h; rfl
              · simp [hs] at h
            · simp [hr] at h
          | cons _ _ => simp [prodLookup] at h
      | succ _ => simp [prodLookup] at h
  | _ => simp [prodLookup] at h

theorem consLookup_eq_some {a : Agent} {r : Fin 2}
    (h : consLookup a = some r) : a = tsCons r := by
  cases a with
  | cta c =>
    rcases c with ⟨rk, pid⟩
    cases pid with
    | nil => simp [consLookup] at h
    | cons p0 rest =>
      cases p0 with
      | zero => simp [consLookup] at h
      | succ p0' =>
        cases p0' with
        | zero =>
          cases rest with
          | nil => simp [consLookup] at h
          | cons p1 rest1 =>
            cases p1 with
            | zero =>
              cases rest1 with
              | nil =>
                simp only [consLookup] at h
                by_cases hr : rk < 2
                · simp only [hr, ↓reduceDIte, Option.some.injEq] at h
                  subst h; rfl
                · simp [hr] at h
              | cons _ _ => simp [consLookup] at h
            | succ _ => simp [consLookup] at h
        | succ _ => simp [consLookup] at h
  | _ => simp [consLookup] at h

/-- Complete 6-actor TileScale `moe_reduce_ar` S4 `Dist.Launch`, parameterized by
`crossScope : Scope` (`.sys` vs `.gpu`), `prodRepair : Bool`, `reach : ShmemReach`,
`w : CellWrites`, and arbitrary real post-GEMM inputs `vals : Inputs`. -/
def tsLaunch (crossScope : Scope) (prodRepair : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Inputs) : Launch PC where
  program a :=
    match prodLookup a with
    | some (r, s) => prodProg prodRepair r s vals
    | none =>
      match consLookup a with
      | some r => consProg crossScope r
      | none => otherProg a
  start a :=
    match prodLookup a with
    | some _ => some .prodStore
    | none =>
      match consLookup a with
      | some _ => some .consWaitFlag
      | none => none
  symm := isSymm
  reach := reach
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := w

theorem tsLaunch_prog_prod (crossScope prodRepair reach w vals r s) :
    (tsLaunch crossScope prodRepair reach w vals).program (tsProd r s) =
      prodProg prodRepair r s vals := by
  simp [tsLaunch, prodLookup_prod]

theorem tsLaunch_prog_cons (crossScope prodRepair reach w vals r) :
    (tsLaunch crossScope prodRepair reach w vals).program (tsCons r) =
      consProg crossScope r := by
  simp [tsLaunch, prodLookup_cons, consLookup_cons]

theorem tsLaunch_start_prod (crossScope prodRepair reach w vals r s) :
    (tsLaunch crossScope prodRepair reach w vals).start (tsProd r s) = some .prodStore := by
  simp [tsLaunch, prodLookup_prod]

theorem tsLaunch_start_cons (crossScope prodRepair reach w vals r) :
    (tsLaunch crossScope prodRepair reach w vals).start (tsCons r) = some .consWaitFlag := by
  simp [tsLaunch, prodLookup_cons, consLookup_cons]

theorem tsLaunch_start_other (crossScope prodRepair reach w vals a)
    (hP : ∀ r s, a ≠ tsProd r s) (hC : ∀ r, a ≠ tsCons r) :
    (tsLaunch crossScope prodRepair reach w vals).start a = none := by
  simp only [tsLaunch]
  cases hp : prodLookup a with
  | some u => exact (hP u.1 u.2 (prodLookup_eq_some hp)).elim
  | none =>
    cases hc : consLookup a with
    | some r => exact (hC r (consLookup_eq_some hc)).elim
    | none => rfl

/-- Direct correspondence linking EVERY communicating PC of `tsLaunch .sys true`
(`(tsLaunch ...).program a |>.next pc σ = .emitGroup e [] k`) AND its emitted `e.event`
to the exact `.tileScale71e7145` lowering theorems in `Kernels.lean` (`Scale.Mem` / `Scale.Comm`). -/
theorem tsLaunch_events_match_tilescale_lowerings
    (reach : ShmemReach) (w : CellWrites) (vals : Inputs) (σ : DistState)
    (x : VeriTile.Dist.Primitive.Args) (r s : Fin 2) :
    let l := tsLaunch .sys Bool.true reach w vals
    (l.program (tsProd r s)).next .prodStore σ =
        .emitGroup (prodRmwEmit Bool.true r s) [] prodAfterRmw ∧
    VeriTile.TileLang.Scale.Mem.lower .tileScale71e7145 .atomAdd "gpu" "acq_rel"
        { x with cells := [cntAddr r] } = some (.lanes [[(prodRmwEmit Bool.true r s).event]]) ∧
    (l.program (tsProd r s)).next .prodFlag σ =
        .emitGroup (prodFlagEmit r s) [] (fun _ => .prodReset) ∧
    VeriTile.TileLang.Scale.Mem.lower .tileScale71e7145 .st "gpu" "release"
        { x with cells := [flagAddr r] } = some (.lanes [[(prodFlagEmit r s).event]]) ∧
    (l.program (tsProd r s)).next .prodReset σ =
        .emitGroup (prodResetEmit r s) [] (fun _ => .prodFinish) ∧
    VeriTile.TileLang.Scale.Mem.lower .tileScale71e7145 .st "gpu" "relaxed"
        { x with cells := [cntAddr r] } = some (.lanes [[(prodResetEmit r s).event]]) ∧
    (l.program (tsCons r)).next .consWaitFlag σ =
        .emitGroup (consWaitFlagEmit r) [] (fun _ => .consLocalReduce) ∧
    VeriTile.TileLang.Scale.Comm.lowerWait .eq "gpu" "acquire"
        { x with word := flagAddr r, value := 1 } = some (.events [(consWaitFlagEmit r).event]) ∧
    (l.program (tsCons r)).next .consLocalReduce σ =
        .emitGroup (consPubReadyEmit .sys r) [] (fun _ => .consWaitPeer) ∧
    VeriTile.TileLang.Scale.Mem.lower .tileScale71e7145 .st "sys" "release"
        { x with cells := [topkDoneAddr (otherRank r) r] } =
        some (.lanes [[(consPubReadyEmit .sys r).event]]) ∧
    (l.program (tsCons r)).next .consWaitPeer σ =
        .emitGroup (consWaitPeerEmit .sys r) [] (fun _ => .consAllReduce) ∧
    VeriTile.TileLang.Scale.Comm.lowerWait .eq "sys" "acquire"
        { x with word := topkDoneAddr r (otherRank r), value := 1 } =
        some (.events [(consWaitPeerEmit .sys r).event]) := by
  refine ⟨by rw [tsLaunch_prog_prod]; rfl, prodCounterAdd_lower x (cntAddr r),
          by rw [tsLaunch_prog_prod]; rfl, prodFlagPublish_lower x (flagAddr r),
          by rw [tsLaunch_prog_prod]; rfl, prodCounterReset_lower x (cntAddr r),
          by rw [tsLaunch_prog_cons]; rfl, (consFlagWait_lower x (flagAddr r)).1,
          by rw [tsLaunch_prog_cons]; rfl, consPeerReadyPublish_lower x (topkDoneAddr (otherRank r) r),
          by rw [tsLaunch_prog_cons]; rfl, consPeerReadyWait_lower x (topkDoneAddr r (otherRank r))⟩

/-- Initial cleared-flag precondition for one TileScale `moe_reduce_ar` invocation:
all producer counters, ready flags, and cross-rank `topk_done_flag` slots start at natural `0`. -/
structure ClearedTSFlags (s : DistState) : Prop where
  cntZero : ∀ r : Fin 2, s.cell (cntAddr r) = .of .nat 0
  flagZero : ∀ r : Fin 2, s.cell (flagAddr r) = .of .nat 0
  topkDoneZero : ∀ d src : Fin 2, s.cell (topkDoneAddr d src) = .of .nat 0

/-! ## 5. `SoundLaunch` Proof -/

private theorem actor_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem history_owner_eq_program {crossScope prodRepair reach w vals s sched f}
    (run : Run (tsLaunch crossScope prodRepair reach w vals)
      ((tsLaunch crossScope prodRepair reach w vals).initial s) sched f) :
    (∀ occ ∈ f.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
    (∀ a e es k, f.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
  have go {c1 c2 cs} (h : (∀ occ ∈ c1.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c1.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a))
      (r : Run (tsLaunch crossScope prodRepair reach w vals) c1 cs c2) :
      (∀ occ ∈ c2.history, ∀ a, occ.program? = some a → occ.owner = a) ∧
      (∀ a e es k, c2.pc a = some (.waiting e es k) → ∀ x ∈ e :: es, x.actor = a) := by
    induction r with
    | nil => exact h
    | cons stp _ ih =>
      apply ih
      cases stp with
      | @segment a pc seg mem atPC code owner _ _ =>
        refine ⟨fun occ hocc a' ha' => ?_, fun a' e es k hpc x hx => ?_⟩
        · simp only [List.mem_append, List.mem_singleton] at hocc
          rcases hocc with h1 | rfl
          · exact h.1 occ h1 a' ha'
          · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢; exact ha'
        · by_cases heq : a' = a
          · subst heq; simp only [Function.update_self] at hpc
            simp only [tsLaunch] at hpc
            cases hp : prodLookup a' with
            | some u =>
              rw [hp] at hpc
              cases pc <;> simp [prodProg, Next.cursor] at hpc
              · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (prodLookup_eq_some hp).symm
              · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (prodLookup_eq_some hp).symm
              · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (prodLookup_eq_some hp).symm
            | none =>
              rw [hp] at hpc
              cases hc : consLookup a' with
              | some r =>
                rw [hc] at hpc
                cases pc <;> simp [consProg, Next.cursor] at hpc
                · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (consLookup_eq_some hc).symm
                · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (consLookup_eq_some hc).symm
                · obtain ⟨rfl, rfl, _⟩ := hpc; simp at hx; subst hx; exact (consLookup_eq_some hc).symm
              | none => rw [hc] at hpc; simp [otherProg, Next.cursor] at hpc
          · simp only [Function.update_of_ne heq] at hpc
            exact h.2 a' e es k hpc x hx
      | @fire a e es k final vals' atPC _ events =>
        have hown : ∀ x ∈ e :: es, x.actor = a := h.2 a e es k atPC
        have hhist : ∀ occ ∈ final.history, ∀ a', occ.program? = some a' → occ.owner = a' := by
          have hg : ∀ {m1 m2 xs vs}, FireGroup (tsLaunch crossScope prodRepair reach w vals) a m1 xs m2 vs →
              (∀ occ ∈ m1.history, ∀ a', occ.program? = some a' → occ.owner = a') →
              (∀ x ∈ xs, x.actor = a) →
              (∀ occ ∈ m2.history, ∀ a', occ.program? = some a' → occ.owner = a') := by
            intro m1 m2 xs vs fg
            induction fg with
            | nil _ => intro h1 _; exact h1
            | cons _ _ _ _ _ ihr =>
              intro h1 hxs
              apply ihr _ (fun y hy => hxs y (List.mem_cons_of_mem _ hy))
              intro occ hocc a' ha'
              simp only [List.mem_append, List.mem_singleton] at hocc
              rcases hocc with ho | rfl
              · exact h1 occ ho a' ha'
              · simp [Occurrence.program?, Occurrence.owner] at ha' ⊢
                rw [← ha']; exact hxs _ List.mem_cons_self
          exact hg events h.1 hown
        refine ⟨hhist, fun a' e' es' k' hpc x hx => ?_⟩
        by_cases heq : a' = a
        · subst heq; simp [Function.update_self] at hpc
        · simp only [Function.update_of_ne heq] at hpc
          exact h.2 a' e' es' k' hpc x hx
      | @deliver pre post o b old _ _ _ _ _ _ _ =>
        refine ⟨fun occ hocc a' ha' => ?_, h.2⟩
        simp only [List.mem_append, List.mem_singleton] at hocc
        rcases hocc with h1 | rfl
        · exact h.1 occ h1 a' ha'
        · simp [Occurrence.program?] at ha'
  refine go ⟨(fun _ h => by cases h), fun a e es k hpc => ?_⟩ run
  simp only [Launch.initial, tsLaunch] at hpc
  cases prodLookup a <;> cases consLookup a <;> simp at hpc

/-- `tsLaunch` satisfies the signed `SoundLaunch` contract for all choices of `crossScope`,
`prodRepair`, `reach`, `w`, and arbitrary real post-GEMM inputs `vals`. -/
theorem ts_sound_launch (crossScope : Scope) (prodRepair : Bool) (reach : ShmemReach)
    (w : CellWrites) (vals : Inputs) :
    SoundLaunch (tsLaunch crossScope prodRepair reach w vals) where
  localNext a pc σ τ _ _ := by
    simp only [tsLaunch]
    cases prodLookup a with
    | some _ => cases pc <;> rfl
    | none =>
      cases consLookup a with
      | some _ => cases pc <;> rfl
      | none => rfl
  footprints a pc := by
    simp only [tsLaunch]
    cases prodLookup a with
    | some u =>
      cases pc <;> first | exact prodStoreSeg_footprintSound _ _ _ | exact idleSeg_footprintSound _
    | none =>
      cases consLookup a with
      | some r =>
        cases pc <;> first
          | exact consLocalReduceSeg_footprintSound _
          | exact consAllReduceSeg_footprintSound _
          | exact idleSeg_footprintSound _
      | none => exact idleSeg_footprintSound _
  pidLength a c hst hcta := by
    simp only [tsLaunch] at hst ⊢
    cases hp : prodLookup a with
    | some u =>
      have ha := prodLookup_eq_some hp; subst ha
      simp [tsProd, prodCta, Agent.cta?] at hcta; subst hcta; rfl
    | none =>
      rw [hp] at hst
      cases hc : consLookup a with
      | some r =>
        have ha := consLookup_eq_some hc; subst ha
        simp [tsCons, consCta, Agent.cta?] at hcta; subst hcta; rfl
      | none => rw [hc] at hst; simp at hst
  groups a pc s h t k hnext := by
    simp only [tsLaunch] at hnext
    cases hp : prodLookup a with
    | some u =>
      have ha := prodLookup_eq_some hp; subst ha
      rw [hp] at hnext
      cases pc <;> simp [prodProg] at hnext
      · obtain ⟨rfl, rfl, _⟩ := hnext
        exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
      · obtain ⟨rfl, rfl, _⟩ := hnext
        exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
      · obtain ⟨rfl, rfl, _⟩ := hnext
        exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
    | none =>
      rw [hp] at hnext
      cases hc : consLookup a with
      | some r =>
        have ha := consLookup_eq_some hc; subst ha
        rw [hc] at hnext
        cases pc <;> simp [consProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext
          exact ⟨Or.inl rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self _⟩
      | none => rw [hc] at hnext; simp [otherProg] at hnext
  nestedPath s sched f run x hx y hy a hpx hpy := by
    have hown := (history_owner_eq_program run).1
    rw [hown x hx a hpx, hown y hy a hpy]
    exact Or.inl (actor_within_self a)
  uniqueThreadPath s sched f run x hx y hy c g t hox hoy a b hpx hpy := by
    have hown := (history_owner_eq_program run).1
    have ha := hown x hx a hpx
    have hb := hown y hy b hpy
    rw [← ha, hox, ← hoy, hb]
  rosters s sched f run := by
    apply Launch.BarrierFree.rosters (l := tsLaunch crossScope prodRepair reach w vals) _ s sched f run
    intro e he
    rcases he with ⟨a, pc, st, h, t, k, hnext, hx⟩
    simp only [tsLaunch] at hnext
    cases hp : prodLookup a with
    | some u =>
      rw [hp] at hnext; cases pc <;> simp [prodProg] at hnext
      · obtain ⟨rfl, rfl, _⟩ := hnext; simp [prodRmwEmit] at hx; subst hx
        exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
      · obtain ⟨rfl, rfl, _⟩ := hnext; simp [prodFlagEmit] at hx; subst hx
        exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
      · obtain ⟨rfl, rfl, _⟩ := hnext; simp [prodResetEmit] at hx; subst hx
        exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
    | none =>
      rw [hp] at hnext
      cases hc : consLookup a with
      | some r =>
        rw [hc] at hnext; cases pc <;> simp [consProg] at hnext
        · obtain ⟨rfl, rfl, _⟩ := hnext; simp [consWaitFlagEmit] at hx; subst hx
          exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext; simp [consPubReadyEmit] at hx; subst hx
          exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
        · obtain ⟨rfl, rfl, _⟩ := hnext; simp [consWaitPeerEmit] at hx; subst hx
          exact ⟨fun _ hb => by simp [Event.bump?] at hb, fun _ _ _ _ _ _ => rfl, fun _ _ hi => by cases hi⟩
      | none => rw [hc] at hnext; simp [otherProg] at hnext

#axiomsClean tsSlotOrder_covers
#axiomsClean tsRankOrder_covers
#axiomsClean tsLaunch_events_match_tilescale_lowerings
#axiomsClean tsScopeConsistent_sys
#axiomsClean tsScopeConsistent_gpu_fails
#axiomsClean ts_sound_launch

/--
info: Trust assumptions used by ts_sound_launch:
  none
-/
#guard_msgs in
#print_trust_assumptions ts_sound_launch

/--
info: Trust assumptions used by tsLaunch_events_match_tilescale_lowerings:
  none
-/
#guard_msgs in
#print_trust_assumptions tsLaunch_events_match_tilescale_lowerings

/--
info: Trust assumptions used by tsScopeConsistent_sys:
  none
-/
#guard_msgs in
#print_trust_assumptions tsScopeConsistent_sys

/--
info: Trust assumptions used by tsScopeConsistent_gpu_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions tsScopeConsistent_gpu_fails

end
end VeriTile.Bench.TileScale.MoeReduceAR.Proof
