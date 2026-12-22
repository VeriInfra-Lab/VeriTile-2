import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.Explore.Sample
import VeriTile.Dist.Explore.Trace
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.moe.moe_reduce_rs.Kernels

/-!
# K-M.16 (`#195`): TileScale `moe_reduce_rs` — Two-Rank Distributed S4 Interpreter & Contract

**Transcription status:** Hand-written S4 `Dist.Launch` transcription of
`bench/tilelang/moe/moe_reduce_rs/moe_reduce_rs.py` (TileScale admission `#1606` landed
via #2375, but there is no lowering from an admitted program to a `Dist.Launch`). Every synchronization event matches the TileScale primitive lowerings
proved in `bench/tilelang/moe/moe_reduce_rs/Kernels.lean`.

Contents:
1. **`twoRankLaunch`**: 2-rank (`WORLD_SIZE = 2`, `ntokens = 2`, `TOPK = 2`, `N = 2`,
   `N_CHUNKS = 1`) 4-actor S4 launch (`prod 0, prod 1, cons 0, cons 1`) executing:
   - Producer GEMM tile store (`gemm_out`) + `T.atom_add(gemm_counter, 1, "gpu", "acq_rel")`
     + `T.st(gemm_done_flag, 1, "gpu", "release")` + `T.st(gemm_counter, 0, "gpu", "relaxed")`;
   - Consumer `T.wait_eq(gemm_done_flag, 1, "gpu", "acquire")` + local top-k reduction +
     `T.put_block` remote scatter to `symm_reduced_topk[peer, rank, col]`;
   - Explicit cross-rank handshake `T.st(symm_ready[peer, rank], 1, "sys", "release")` and
     `T.wait_eq(symm_ready[rank, peer], 1, "sys", "acquire")`;
   - Final cross-rank reduction summing `symm_reduced_topk[rank, 0..1, col]` into `moe_out[rank, col]`.
2. **Executable two-rank interpreter runs (`VeriTile.Dist.Explore`)**:
   - Proves `Explorable` and `ReduceSound`, so `explore_reduce_complete` applies to every
     complete `Run` of `twoRankLaunch`.
   - Verifies exhaustively (`!truncated`, `deadlocks = []`) that every complete two-rank
     schedule produces `out[0] = [13, 19]`, `out[1] = [17, 21]` (matching
     `Kernels.fixtureExpected` and signed `VeriTile.Dist.reduceScatter`), with
     `gemm_counter = 0` on both ranks.
   - Constructs a kernel-checked concrete 2-rank completing `Run` witness
     (`twoRank_completes_witness`) and three negative-control theorems:
     stale `gemm_done_flag = 1`, dropped cross-rank `symm_ready` wait, and non-symmetric heap.
3. **`twoProdLaunch`**: 2-CTA producer counter-handoff sub-launch exhaustively verified
   by `decide +kernel` over both producer arrival orders (`prodSlot 0` last vs `prodSlot 1` last).
-/

namespace VeriTile.Bench.TileScale.MoeReduceRS.Contract

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Bench.TileScale.MoeReduceRS.Kernels

/-! ## 1. Common Helpers: Canonical `CellWrites`, Initial State, and `FootprintSound` -/

/-- Canonical computable `CellWrites` backed by `DistState.putCell`. -/
def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Computable `DistState` with `numRanks := 2` and a given cell function. -/
def mkState (cellFn : Addr → MemCell) : DistState where
  numRanks := 2
  cell := cellFn
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Read a natural number from a cell (default 0 if non-nat). -/
def readNat (σ : DistState) (p : Addr) : Nat :=
  (σ.cell p).readAs .nat |>.getD 0

/-- Increment a `.nat` counter cell by 1 (semantics of `T.atom_add(..., 1)`). -/
def incCounter : MemCell → MemCell
  | c => match c.readAs .nat with | some n => .of .nat (n + 1) | none => c

/-- Other rank in a 2-rank intra-node group. -/
def otherRank (r : Fin 2) : Fin 2 := ⟨1 - r.val, by omega⟩

theorem otherRank_ne (r : Fin 2) : otherRank r ≠ r := by
  fin_cases r <;> decide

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
    · change (σ.setSubView (.cta c) b).context t = σ.context t
      exact σ.context_setSubView_ne ht b
  cases σ; cases σ'
  simp only at hRanks hCtx h1 h2 h3
  subst hRanks; subst hCtx
  exact congrArg₂ (DistState.mk _) h2.symm h3.symm

/-- Apply a list of `(Addr, MemCell)` writes via `DistState.putCell`. -/
def applyWrites (σ : DistState) (ws : List (Addr × MemCell)) : DistState :=
  ws.foldl (fun s pv => s.putCell pv.1 pv.2) σ

private theorem applyWrites_numRanks (σ : DistState) (ws : List (Addr × MemCell)) :
    (applyWrites σ ws).numRanks = σ.numRanks := by
  induction ws generalizing σ with
  | nil => rfl
  | cons pv rest ih => exact ih _

private theorem applyWrites_context (σ : DistState) (ws : List (Addr × MemCell)) :
    (applyWrites σ ws).context = σ.context := by
  induction ws generalizing σ with
  | nil => rfl
  | cons pv rest ih => exact ih _

private theorem applyWrites_cell_not_mem (σ : DistState) (ws : List (Addr × MemCell))
    {p : Addr} (hp : p ∉ ws.map Prod.fst) :
    (applyWrites σ ws).cell p = σ.cell p := by
  induction ws generalizing σ with
  | nil => rfl
  | cons pv rest ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at hp
    rw [applyWrites, List.foldl_cons]
    change (applyWrites (σ.putCell pv.1 pv.2) rest).cell p = σ.cell p
    rw [ih (σ.putCell pv.1 pv.2) hp.2, DistState.cell_putCell_ne σ hp.1 pv.2]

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
  | cons pv rest ih => exact ih (sameLocal_putCell_left a σ₁ σ₂ pv.1 pv.2 h)

private theorem applyWrites_sameLocal_right (a : Agent) (ws : List (Addr × MemCell))
    {σ₁ σ₂ : DistState} (h : DistState.SameLocal a σ₁ σ₂) :
    DistState.SameLocal a σ₁ (applyWrites σ₂ ws) := by
  induction ws generalizing σ₂ with
  | nil => exact h
  | cons pv rest ih => exact ih (sameLocal_putCell_right a σ₁ σ₂ pv.1 pv.2 h)

private theorem applyWrites_sameLocal (a : Agent) (σ : DistState) (ws : List (Addr × MemCell)) :
    DistState.SameLocal a σ (applyWrites σ ws) :=
  applyWrites_sameLocal_right a ws (sameLocal_refl a σ)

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

/-- Generic `Segment` builder for a CTA segment reading a fixed `List Addr` (`rs`) and
writing a computed list of global `(Addr, MemCell)` pairs depending only on `rs.map σ.cell`. -/
def globalBatchSeg (c : Cta) (rs ws : List Addr) (compute : List MemCell → List (Addr × MemCell)) :
    Segment where
  agent := .cta c
  run σ := some (applyWrites σ (compute (rs.map σ.cell)))
  reads _ := { p | p ∈ rs }
  writes _ := { p | p ∈ ws }

private theorem globalBatchSeg_footprintSound (c : Cta) (rs ws : List Addr)
    (compute : List MemCell → List (Addr × MemCell))
    (hWs : ∀ vals, (compute vals).map Prod.fst = ws)
    (hGlob : ∀ p ∈ ws, ∃ r, p.space = .global r) :
    (globalBatchSeg c rs ws compute).FootprintSound := by
  constructor
  · intro σ σ' hrun p hp
    simp only [globalBatchSeg, Option.some.injEq] at hrun
    subst hrun
    apply applyWrites_cell_not_mem
    rw [hWs]
    exact hp
  · intro σ σ' hrun
    simp only [globalBatchSeg, Option.some.injEq] at hrun
    subst hrun
    refine ⟨globalUpdate_eq_setView c σ _ (applyWrites_numRanks _ _) (applyWrites_context _ _)
      fun p hnv => ?_, fun a _ _ => applyWrites_sameLocal a σ _⟩
    apply applyWrites_cell_not_mem
    rw [hWs]
    intro hmem
    obtain ⟨r, hr⟩ := hGlob p hmem
    apply hnv
    cases p with
    | mk sp reg off =>
      simp only at hr
      subst hr
      exact ViewName.visible_global _ _ _ _
  · intro σ₁ σ₂ hag hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    simp only [globalBatchSeg, Option.some.injEq] at hrun
    subst hrun
    have hmap : rs.map σ₂.cell = rs.map σ₁.cell := by
      apply List.map_congr_left
      intro p hp
      exact (hag p hp).symm
    refine ⟨applyWrites σ₂ (compute (rs.map σ₂.cell)), rfl, fun p hp => ?_, ?_⟩
    · rw [hmap]
      apply applyWrites_cell_congr
      rw [hWs]
      exact hp
    · exact applyWrites_sameLocal_left (.cta c) _ (applyWrites_sameLocal_right (.cta c) _ hloc)

/-- Idle CTA segment with empty read/write footprints. -/
def idleSeg (a : Agent) : Segment := ⟨a, some, fun _ => ∅, fun _ => ∅⟩

private theorem idleSeg_footprintSound (a : Agent) : (idleSeg a).FootprintSound := by
  constructor
  · intro _ _ hrun _ _; cases hrun; rfl
  · intro σ _ hrun; cases hrun
    exact ⟨⟨σ.view a, (σ.setView_view a).symm⟩, fun _ _ _ => by
      unfold DistState.SameLocal; cases h : σ.view _; rfl⟩
  · intro σ₁ σ₂ _ hloc
    refine ⟨rfl, rfl, fun _ hrun => ?_⟩
    cases hrun
    exact ⟨σ₂, rfl, fun _ h => h.elim, hloc⟩

/-! ## 2. Two-Rank End-to-End TileScale `moe_reduce_rs` Launch (`twoRankLaunch`) -/

/-- Producer CTA on rank `r`. -/
def prodCta (r : Fin 2) : Cta := ⟨r.val, [0]⟩
/-- Consumer top-k reduce + scatter + final reduce CTA on rank `r`. -/
def consCta (r : Fin 2) : Cta := ⟨r.val, [1]⟩

def prod (r : Fin 2) : Agent := .cta (prodCta r)
def cons (r : Fin 2) : Agent := .cta (consCta r)

/-- Local grouped-GEMM output cell on rank `r`, token `tok`, expert slot `slot`, col `col`. -/
def gemmAddr (r tok slot col : Fin 2) : Addr :=
  ⟨.global r.val, "gemm_out", tok.val * 4 + slot.val * 2 + col.val⟩
/-- Local int32 last-tile counter word `gemm_counter[0]` on rank `r`. -/
def cntAddr (r : Fin 2) : Addr := ⟨.global r.val, "gemm_counter", 0⟩
/-- Local int32 ready flag `gemm_done_flag[0]` on rank `r`. -/
def flagAddr (r : Fin 2) : Addr := ⟨.global r.val, "gemm_done_flag", 0⟩
/-- Symmetric scatter buffer cell on destination rank `dst`, from source rank `src`, col `col`. -/
def symmAddr (dst src col : Fin 2) : Addr :=
  ⟨.global dst.val, "symm_reduced_topk", src.val * 2 + col.val⟩
/-- Symmetric cross-rank ready slot `symm_ready[dst, src]` on rank `dst` written by rank `src`. -/
def symmReadyAddr (dst src : Fin 2) : Addr := ⟨.global dst.val, "symm_ready", src.val⟩
/-- Local final reduce-scatter output cell `moe_out[col]` on rank `r`. -/
def outAddr (r col : Fin 2) : Addr := ⟨.global r.val, "moe_out", col.val⟩

/-- Configuration switches for the two-rank launch (supporting positive and negative controls). -/
structure TwoRankConfig where
  /-- Keep `T.wait_eq(symm_ready[rank, other], 1, "sys", "acquire")`. -/
  waitPeer : Bool := Bool.true
  /-- Declare `symm_reduced_topk` and `symm_ready` symmetric. -/
  symmetric : Bool := Bool.true
  deriving DecidableEq

/-- Symmetric-heap predicate matching `create_moe_rs_context` (`symm_reduced_topk`, `symm_ready`). -/
def isSymm (symmetric : Bool) (reg : RegionName) : Bool :=
  symmetric && (reg == "symm_reduced_topk" || reg == "symm_ready")

/-- All 8 `gemm_out` cells on rank `r` in canonical order `(tok, slot, col)`. -/
def prodWriteAddrs (r : Fin 2) : List Addr :=
  [gemmAddr r 0 0 0, gemmAddr r 0 0 1, gemmAddr r 0 1 0, gemmAddr r 0 1 1,
   gemmAddr r 1 0 0, gemmAddr r 1 0 1, gemmAddr r 1 1 0, gemmAddr r 1 1 1]

/-- All 4 `symm_reduced_topk` cells written by rank `r`'s `T.put_block` scatter. -/
def consScatterWriteAddrs (r : Fin 2) : List Addr :=
  [symmAddr 0 r 0, symmAddr 0 r 1, symmAddr 1 r 0, symmAddr 1 r 1]

/-- All 4 `symm_reduced_topk` cells read by rank `r`'s Phase 3 final reduction. -/
def consFinalReadAddrs (r : Fin 2) : List Addr :=
  [symmAddr r 0 0, symmAddr r 0 1, symmAddr r 1 0, symmAddr r 1 1]

/-- All 2 `moe_out` cells written by rank `r`'s Phase 3 final reduction. -/
def consFinalWriteAddrs (r : Fin 2) : List Addr :=
  [outAddr r 0, outAddr r 1]

private def cellNat (c : MemCell) : Nat := (c.readAs .nat).getD 0

/-- Producer GEMM store segment on rank `r`: writes rank `r`'s 8 `fixtureRows` values into
`gemm_out`. -/
def prodStoreSeg (r : Fin 2) : Segment :=
  globalBatchSeg (prodCta r) [] (prodWriteAddrs r) fun _ =>
    [(gemmAddr r 0 0 0, .of .nat (fixtureRows r 0 0 0)),
     (gemmAddr r 0 0 1, .of .nat (fixtureRows r 0 0 1)),
     (gemmAddr r 0 1 0, .of .nat (fixtureRows r 0 1 0)),
     (gemmAddr r 0 1 1, .of .nat (fixtureRows r 0 1 1)),
     (gemmAddr r 1 0 0, .of .nat (fixtureRows r 1 0 0)),
     (gemmAddr r 1 0 1, .of .nat (fixtureRows r 1 0 1)),
     (gemmAddr r 1 1 0, .of .nat (fixtureRows r 1 1 0)),
     (gemmAddr r 1 1 1, .of .nat (fixtureRows r 1 1 1))]

/-- Consumer Phase 1 top-k reduction + `T.put_block` scatter segment on rank `r`:
reads rank `r`'s 8 `gemm_out` cells, sums expert slots 0 and 1 per `(peer, col)`,
and stores the 4 subtotals into `symm_reduced_topk[peer, r, col]`. -/
def consScatterSeg (r : Fin 2) : Segment :=
  globalBatchSeg (consCta r) (prodWriteAddrs r) (consScatterWriteAddrs r) fun vals =>
    let v000 := cellNat (vals.getD 0 (.of .nat 0))
    let v001 := cellNat (vals.getD 1 (.of .nat 0))
    let v010 := cellNat (vals.getD 2 (.of .nat 0))
    let v011 := cellNat (vals.getD 3 (.of .nat 0))
    let v100 := cellNat (vals.getD 4 (.of .nat 0))
    let v101 := cellNat (vals.getD 5 (.of .nat 0))
    let v110 := cellNat (vals.getD 6 (.of .nat 0))
    let v111 := cellNat (vals.getD 7 (.of .nat 0))
    [(symmAddr 0 r 0, .of .nat (v000 + v010)),
     (symmAddr 0 r 1, .of .nat (v001 + v011)),
     (symmAddr 1 r 0, .of .nat (v100 + v110)),
     (symmAddr 1 r 1, .of .nat (v101 + v111))]

/-- Consumer Phase 3 final cross-rank reduction segment on rank `r`:
reads rank 0's and rank 1's scattered shards from `symm_reduced_topk[r, *, col]`,
sums them, and stores the result into `moe_out[r, col]`. -/
def consFinalReduceSeg (r : Fin 2) : Segment :=
  globalBatchSeg (consCta r) (consFinalReadAddrs r) (consFinalWriteAddrs r) fun vals =>
    let s00 := cellNat (vals.getD 0 (.of .nat 0))
    let s01 := cellNat (vals.getD 1 (.of .nat 0))
    let s10 := cellNat (vals.getD 2 (.of .nat 0))
    let s11 := cellNat (vals.getD 3 (.of .nat 0))
    [(outAddr r 0, .of .nat (s00 + s10)),
     (outAddr r 1, .of .nat (s01 + s11))]

/-- Program counter for each agent in `twoRankLaunch`. -/
inductive PC where
  | prodStore (r : Fin 2)
  | consWaitFlag (r : Fin 2)
  | consScatter (r : Fin 2)
  | consWaitPeer (r : Fin 2)
  | consFinalReduce (r : Fin 2)
  | done
  deriving DecidableEq

/-- Two-rank TileScale `moe_reduce_rs` S4 `Launch` (4 actors across 2 ranks).
Every emitted event matches the corresponding TileScale lowering theorem in `Kernels.lean`:
- `prodStore` emits `T.atom_add(cnt, 1, gpu, acq_rel)`, `T.st(flag, 1, gpu, release)`,
  and `T.st(cnt, 0, gpu, relaxed)`;
- `consWaitFlag` emits `T.wait_eq(flag, 1, gpu, acquire)`;
- `consScatter` runs the top-k sum + `T.put_block` stores, then emits
  `T.st(symm_ready[other, r], 1, sys, release)`;
- `consWaitPeer` emits `T.wait_eq(symm_ready[r, other], 1, sys, acquire)`;
- `consFinalReduce` runs the final cross-rank reduction into `moe_out[r, col]`. -/
def twoRankLaunch (cfg : TwoRankConfig := {}) : Launch PC where
  program a :=
    { segment := fun pc => match pc with
        | .prodStore r => if a == prod r then prodStoreSeg r else idleSeg a
        | .consScatter r => if a == cons r then consScatterSeg r else idleSeg a
        | .consFinalReduce r => if a == cons r then consFinalReduceSeg r else idleSeg a
        | _ => idleSeg a
      next := fun pc _ => match pc with
        | .prodStore r =>
          if a == prod r then
            .emitGroup
              ⟨prod r, .access .update (cntAddr r) (.atomic .gpu .acqRel), .update incCounter⟩
              [⟨prod r, .access .store (flagAddr r) (.atomic .gpu .release), .store (.of .nat 1)⟩,
               ⟨prod r, .access .store (cntAddr r) (.atomic .gpu .relaxed), .store (.of .nat 0)⟩]
              (fun _ => .done)
          else .finish
        | .consWaitFlag r =>
          if a == cons r then
            .emitGroup
              ⟨cons r, .wait (.word (flagAddr r)) .eq 1 (.atomic .gpu .acquire), .noValue⟩
              []
              (fun _ => .consScatter r)
          else .finish
        | .consScatter r =>
          if a == cons r then
            .emitGroup
              ⟨cons r, .access .store (symmReadyAddr (otherRank r) r) (.atomic .sys .release),
                .store (.of .nat 1)⟩
              []
              (fun _ => if cfg.waitPeer then .consWaitPeer r else .consFinalReduce r)
          else .finish
        | .consWaitPeer r =>
          if a == cons r then
            .emitGroup
              ⟨cons r, .wait (.word (symmReadyAddr r (otherRank r))) .eq 1 (.atomic .sys .acquire),
                .noValue⟩
              []
              (fun _ => .consFinalReduce r)
          else .finish
        | .consFinalReduce _ => .finish
        | .done => .finish }
  start a :=
    if a == prod 0 then some (.prodStore 0)
    else if a == prod 1 then some (.prodStore 1)
    else if a == cons 0 then some (.consWaitFlag 0)
    else if a == cons 1 then some (.consWaitFlag 1)
    else none
  symm := isSymm cfg.symmetric
  reach := .global
  gridRank _ := 2
  abstractInitial _ := 0
  roster _ := none
  cells := writes

/-- Exact `Explorable` instance for `twoRankLaunch`. -/
def twoRankExplorable (cfg : TwoRankConfig := {}) : Explorable (twoRankLaunch cfg) where
  agents := [prod 0, prod 1, cons 0, cons 1]
  starts a h := by
    simp only [twoRankLaunch] at h
    split at h
    · rename_i e; simp at e; subst e; simp
    · split at h
      · rename_i e; simp at e; subst e; simp
      · split at h
        · rename_i e; simp at e; subst e; simp
        · split at h
          · rename_i e; simp at e; subst e; simp
          · simp at h
  footprint a pc _ := match pc with
    | .prodStore r => if a == prod r then prodWriteAddrs r else []
    | .consScatter r => if a == cons r then prodWriteAddrs r ++ consScatterWriteAddrs r else []
    | .consFinalReduce r => if a == cons r then consFinalReadAddrs r ++ consFinalWriteAddrs r else []
    | _ => []
  footprint_iff a pc _ p := by
    cases pc <;> simp only [twoRankLaunch]
    · rename_i r
      by_cases h : a = prod r
      · simp [h, prodStoreSeg, globalBatchSeg]
      · simp [h, idleSeg]
    · simp [idleSeg]
    · rename_i r
      by_cases h : a = cons r
      · simp [h, consScatterSeg, globalBatchSeg]
      · simp [h, idleSeg]
    · simp [idleSeg]
    · rename_i r
      by_cases h : a = cons r
      · simp [h, consFinalReduceSeg, globalBatchSeg]
      · simp [h, idleSeg]
    · simp [idleSeg]

/-- Exact `ReduceSound` proof for `twoRankLaunch`: every segment is `FootprintSound`,
every `next` is `NextLocal`, and writes use canonical `putCell`. -/
theorem twoRankReduceSound (cfg : TwoRankConfig := {}) : ReduceSound (twoRankLaunch cfg) where
  canonical _ _ _ := rfl
  footprints a pc := by
    cases pc <;> simp only [twoRankLaunch]
    · rename_i r
      by_cases h : a = prod r
      · simp only [h, beq_self_eq_true, ↓reduceIte]
        exact globalBatchSeg_footprintSound (prodCta r) [] (prodWriteAddrs r) _
          (fun _ => rfl) (fun p hp => by
            simp only [prodWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
            rcases hp with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> exact ⟨r.val, rfl⟩)
      · simp only [beq_eq_false_iff_ne.mpr h, Bool.false_eq_true, ↓reduceIte]
        exact idleSeg_footprintSound a
    · exact idleSeg_footprintSound a
    · rename_i r
      by_cases h : a = cons r
      · simp only [h, beq_self_eq_true, ↓reduceIte]
        exact globalBatchSeg_footprintSound (consCta r) (prodWriteAddrs r) (consScatterWriteAddrs r) _
          (fun _ => rfl) (fun p hp => by
            simp only [consScatterWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
            rcases hp with rfl | rfl | rfl | rfl <;> exact ⟨_, rfl⟩)
      · simp only [beq_eq_false_iff_ne.mpr h, Bool.false_eq_true, ↓reduceIte]
        exact idleSeg_footprintSound a
    · exact idleSeg_footprintSound a
    · rename_i r
      by_cases h : a = cons r
      · simp only [h, beq_self_eq_true, ↓reduceIte]
        exact globalBatchSeg_footprintSound (consCta r) (consFinalReadAddrs r) (consFinalWriteAddrs r) _
          (fun _ => rfl) (fun p hp => by
            simp only [consFinalWriteAddrs, List.mem_cons, List.not_mem_nil, or_false] at hp
            rcases hp with rfl | rfl <;> exact ⟨r.val, rfl⟩)
      · simp only [beq_eq_false_iff_ne.mpr h, Bool.false_eq_true, ↓reduceIte]
        exact idleSeg_footprintSound a
    · exact idleSeg_footprintSound a
  localNext _ _ _ _ _ _ := rfl

/-- Initial two-rank state parameterized by `flag0Init` (0 for repaired host reset order,
1 for stale-flag negative control) and `gemmSentinel` (initial unproduced `gemm_out` value). -/
def twoRankInit (flag0Init : Nat := 0) (gemmSentinel : Nat := 99) : DistState :=
  mkState fun p =>
    if p == flagAddr 0 then .of .nat flag0Init
    else if p.region == "gemm_out" then .of .nat gemmSentinel
    else .of .nat 0

/-- Observable final cells: both ranks' reduce-scatter outputs and reset producer counters. -/
def twoRankObs : List (String × Addr) :=
  [("out_r0_c0", outAddr 0 0), ("out_r0_c1", outAddr 0 1),
   ("out_r1_c0", outAddr 1 0), ("out_r1_c1", outAddr 1 1),
   ("cnt_r0", cntAddr 0), ("cnt_r1", cntAddr 1),
   ("flag_r0", flagAddr 0), ("flag_r1", flagAddr 1)]

/-- Expected unique final observation of the two-rank TileScale execution. -/
def expectedTwoRankObs : Observation :=
  [("out_r0_c0", some (fixtureExpected 0 0)),
   ("out_r0_c1", some (fixtureExpected 0 1)),
   ("out_r1_c0", some (fixtureExpected 1 0)),
   ("out_r1_c1", some (fixtureExpected 1 1)),
   ("cnt_r0", some 0), ("cnt_r1", some 0),
   ("flag_r0", some 1), ("flag_r1", some 1)]

/-- Fuel bound: 4 actors, at most 18 total agent moves across both ranks. -/
def twoRankFuel : Nat := 24

/-- Run the exhaustive (reduced) VeriTile S4 distributed interpreter on `twoRankLaunch`. -/
def twoRankReport (cfg : TwoRankConfig := {}) (init : DistState := twoRankInit) : Report :=
  explore (twoRankExplorable cfg) init twoRankObs twoRankFuel Bool.true

-- Positive check (compiled interpreter): exhaustive exploration over ALL schedules terminates
-- without truncation or deadlocks, with the UNIQUE final observation `[[13, 19], [17, 21]]`.
#guard Id.run do
  let r := twoRankReport {} (twoRankInit 0 99)
  return !r.truncated && r.deadlocks.isEmpty && r.schedules > 1 &&
    r.finals == [expectedTwoRankObs]

-- Negative control 1 (stale flag, unrepaired host reset order): starting with `flag_r0 = 1`
-- allows `cons 0` to read stale sentinel `99` from `gemm_out` before `prod 0` runs, yielding
-- a corrupt final output (`out_r0_c0 = 207 ≠ 13`, `out_r0_c1 = 210 ≠ 19`).
#guard Id.run do
  let r := twoRankReport {} (twoRankInit 1 99)
  return !r.truncated && r.deadlocks.isEmpty && r.finals.length > 1 &&
    r.finals.any (fun o => o.contains ("out_r0_c0", some 207) && o.contains ("out_r0_c1", some 210))

-- Negative control 2 (dropped cross-rank `T.wait_eq(symm_ready, 1, sys, acquire)`):
-- `cons 0` can read `0` from rank 1's symmetric shard before rank 1's `T.put_block`, yielding
-- `out_r0_c0 = 4 ≠ 13`, `out_r0_c1 = 7 ≠ 19`.
#guard Id.run do
  let r := twoRankReport { waitPeer := Bool.false } (twoRankInit 0 99)
  return !r.truncated && r.deadlocks.isEmpty && r.finals.length > 1 &&
    r.finals.any (fun o => o.contains ("out_r0_c0", some 4) && o.contains ("out_r0_c1", some 7))

-- Negative control 3 (non-symmetric heap): `T.put_block` / `symm_ready` cannot access peer
-- memory, so zero schedules complete and deadlocks are reported.
#guard Id.run do
  let r := twoRankReport { symmetric := Bool.false } (twoRankInit 0 99)
  return !r.truncated && r.finals.isEmpty && !r.deadlocks.isEmpty

/-- Every complete `Run` of `twoRankLaunch cfg` ends in one of the final states reported by
`twoRankReport` when the reduced exploration is untruncated (direct corollary of signed
`explore_reduce_complete`). -/
theorem twoRank_all_complete_runs_in_report (cfg : TwoRankConfig) (init : DistState)
    (h : (twoRankReport cfg init).truncated = Bool.false)
    {cs : Schedule} {f : Config PC}
    (run : Run (twoRankLaunch cfg) ((twoRankLaunch cfg).initial init) cs f)
    (fin : Complete f) :
    observe twoRankObs f ∈ (twoRankReport cfg init).finals :=
  explore_reduce_complete (twoRankReduceSound cfg) (twoRankExplorable cfg) h run fin

/-! ## 3. Kernel-Checked Concrete Schedule Witnesses (Positive + 2 Negative Controls) -/

/-- Execute a concrete schedule through `Explorable.move` (sound by `moves_sound`). -/
def replaySchedule {P : Type} {l : Launch P} (X : Explorable l)
    (s : Config P) : Schedule → Option (Config P)
  | [] => some s
  | .agent a :: rest => (X.move s a) >>= fun t => replaySchedule X t rest
  | .delivery _ :: _ => none

/-- Soundness of `replaySchedule` when every agent choice belongs to `X.agents`. -/
theorem replaySchedule_run {P : Type} {l : Launch P} (X : Explorable l) :
    ∀ {cs : Schedule} {s f : Config P},
      (∀ c ∈ cs, ∃ a ∈ X.agents, c = .agent a) →
      replaySchedule X s cs = some f → Run l s cs f
  | [], s, f, _, h => by
    simp only [replaySchedule, Option.some.injEq] at h
    subst h; exact .nil s
  | .agent a :: rest, s, f, hall, h => by
    simp only [replaySchedule, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨t, hm, hrest⟩ := h
    obtain ⟨a', ha', heq⟩ := hall (.agent a) (List.mem_cons_self ..)
    cases heq
    have hmem : (Choice.agent a, t) ∈ X.moves s := by
      simp only [Explorable.moves, List.mem_append, List.mem_filterMap]
      exact .inl ⟨a, ha', by simp [hm]⟩
    exact .cons (X.moves_sound hmem)
      (replaySchedule_run X (fun c hc => hall c (List.mem_cons_of_mem _ hc)) hrest)
  | .delivery d :: _, _, _, hall, _ => by
    obtain ⟨_, _, heq⟩ := hall (.delivery d) (List.mem_cons_self ..)
    cases heq

/-- Complete interleaved two-rank witness schedule: rank 0 produces, rank 1 produces,
both consumers wait & scatter via `T.put_block`, both publish `symm_ready`, both wait on
peer `symm_ready`, and both run final cross-rank reduction into `moe_out`. -/
def goodTwoRankSchedule : Schedule :=
  [.agent (prod 0), .agent (prod 0), .agent (prod 0),
   .agent (prod 1), .agent (prod 1), .agent (prod 1),
   .agent (cons 0), .agent (cons 0), .agent (cons 0), .agent (cons 0),
   .agent (cons 1), .agent (cons 1), .agent (cons 1), .agent (cons 1),
   .agent (cons 0), .agent (cons 0), .agent (cons 0),
   .agent (cons 1), .agent (cons 1), .agent (cons 1)]

private theorem replaySchedule_within {P : Type} {l : Launch P} (X : Explorable l) :
    ∀ {cs : Schedule} {s f : Config P},
      (∀ c ∈ cs, ∃ a ∈ X.agents, c = .agent a) →
      X.Within s → replaySchedule X s cs = some f → X.Within f
  | [], s, f, _, hw, h => by simp [replaySchedule] at h; subst h; exact hw
  | .agent a :: rest, s, f, hall, hw, h => by
    simp only [replaySchedule, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨t, hm, hrest⟩ := h
    obtain ⟨a', ha', heq⟩ := hall (.agent a) (List.mem_cons_self ..)
    cases heq
    have hmem : (Choice.agent a, t) ∈ X.moves s := by
      simp only [Explorable.moves, List.mem_append, List.mem_filterMap]
      exact .inl ⟨a, ha', by simp [hm]⟩
    exact replaySchedule_within X (fun c hc => hall c (List.mem_cons_of_mem _ hc))
      (X.within_step hw (X.moves_sound hmem)) hrest
  | .delivery d :: _, _, _, hall, _, _ => by
    obtain ⟨_, _, heq⟩ := hall (.delivery d) (List.mem_cons_self ..)
    cases heq

/-- Helper: verify a concrete agent schedule completes with a specific observation,
producing a genuine kernel-checked `Run` + `Complete` theorem. -/
theorem witness_of_replay {P : Type} {l : Launch P} (X : Explorable l)
    (init : DistState) (obs : List (String × Addr)) (cs : Schedule) (expected : Observation)
    (hall : cs.all (fun c => match c with | .agent a => X.agents.contains a | .delivery _ => Bool.false) = Bool.true)
    (hcheck : (match replaySchedule X (l.initial init) cs with
      | some f => X.done f && (observe obs f == expected)
      | none => Bool.false) = Bool.true) :
    ∃ f, Run l (l.initial init) cs f ∧ Complete f ∧ observe obs f = expected := by
  have hall' : ∀ c ∈ cs, ∃ a ∈ X.agents, c = .agent a := by
    intro c hc
    have h1 := List.all_eq_true.mp hall c hc
    cases c with
    | agent a => exact ⟨a, by simpa using h1, rfl⟩
    | delivery _ => simp at h1
  cases hr : replaySchedule X (l.initial init) cs with
  | none => simp [hr] at hcheck
  | some f =>
    simp only [hr, Bool.and_eq_true, beq_iff_eq] at hcheck
    have hrun := replaySchedule_run X hall' hr
    have hwithin := replaySchedule_within X hall' (X.within_initial init) hr
    have hfin := (X.done_iff hwithin).mp hcheck.1
    exact ⟨f, hrun, hfin, hcheck.2⟩

/-- Kernel-checked positive witness: `goodTwoRankSchedule` executes `twoRankLaunch` to
`Complete` and produces the exact expected outputs `[[13, 19], [17, 21]]` (matching
`Kernels.fixture_matches_reference` / `VeriTile.Dist.reduceScatter`) with counters reset to 0. -/
theorem twoRank_completes_witness :
    ∃ f, Run (twoRankLaunch {}) ((twoRankLaunch {}).initial (twoRankInit 0 99))
      goodTwoRankSchedule f ∧ Complete f ∧ observe twoRankObs f = expectedTwoRankObs :=
  witness_of_replay (twoRankExplorable {}) (twoRankInit 0 99) twoRankObs goodTwoRankSchedule
    expectedTwoRankObs (by decide) (by decide +kernel)

/-- Schedule demonstrating the stale-flag bug (unrepaired host reset order `flag_r0 = 1`):
`cons 0` runs and scatters stale sentinel `99` before `prod 0` executes. -/
def staleFlagSchedule : Schedule :=
  [.agent (cons 0), .agent (cons 0), .agent (cons 0), .agent (cons 0),
   .agent (prod 0), .agent (prod 0), .agent (prod 0),
   .agent (prod 1), .agent (prod 1), .agent (prod 1),
   .agent (cons 1), .agent (cons 1), .agent (cons 1), .agent (cons 1),
   .agent (cons 0), .agent (cons 0), .agent (cons 0),
   .agent (cons 1), .agent (cons 1), .agent (cons 1)]

def staleFlagCorruptObs : Observation :=
  [("out_r0_c0", some 207), ("out_r0_c1", some 210),
   ("out_r1_c0", some 208), ("out_r1_c1", some 209),
   ("cnt_r0", some 0), ("cnt_r1", some 0),
   ("flag_r0", some 1), ("flag_r1", some 1)]

/-- Kernel-checked negative control 1: with stale `flag_r0 = 1` (unrepaired host reset order),
a complete two-rank run produces corrupt outputs `[207, 210] ≠ [13, 19]` on rank 0. -/
theorem stale_flag_corrupts_output :
    ∃ f, Run (twoRankLaunch {}) ((twoRankLaunch {}).initial (twoRankInit 1 99))
      staleFlagSchedule f ∧ Complete f ∧
      observe twoRankObs f = staleFlagCorruptObs ∧
      observe twoRankObs f ≠ expectedTwoRankObs := by
  obtain ⟨f, hrun, hfin, hobs⟩ :=
    witness_of_replay (twoRankExplorable {}) (twoRankInit 1 99) twoRankObs staleFlagSchedule
      staleFlagCorruptObs (by decide) (by decide +kernel)
  refine ⟨f, hrun, hfin, hobs, ?_⟩
  rw [hobs]; decide

/-- Schedule demonstrating the missing cross-rank wait defect (`waitPeer := false`):
`cons 0` runs final reduction before `cons 1` scatters, reading 0 for rank 1's shard. -/
def missingWaitSchedule : Schedule :=
  [.agent (prod 0), .agent (prod 0), .agent (prod 0),
   .agent (cons 0), .agent (cons 0), .agent (cons 0), .agent (cons 0), .agent (cons 0),
   .agent (prod 1), .agent (prod 1), .agent (prod 1),
   .agent (cons 1), .agent (cons 1), .agent (cons 1), .agent (cons 1), .agent (cons 1)]

def missingWaitCorruptObs : Observation :=
  [("out_r0_c0", some 4), ("out_r0_c1", some 7),
   ("out_r1_c0", some 17), ("out_r1_c1", some 21),
   ("cnt_r0", some 0), ("cnt_r1", some 0),
   ("flag_r0", some 1), ("flag_r1", some 1)]

/-- Kernel-checked negative control 2: dropping `T.wait_eq(symm_ready, 1, "sys", "acquire")`
allows a complete two-rank run where rank 0 outputs `[4, 7] ≠ [13, 19]` (missing rank 1). -/
theorem missing_peer_wait_corrupts_output :
    ∃ f, Run (twoRankLaunch { waitPeer := Bool.false })
      ((twoRankLaunch { waitPeer := Bool.false }).initial (twoRankInit 0 99))
      missingWaitSchedule f ∧ Complete f ∧
      observe twoRankObs f = missingWaitCorruptObs ∧
      observe twoRankObs f ≠ expectedTwoRankObs := by
  obtain ⟨f, hrun, hfin, hobs⟩ :=
    witness_of_replay (twoRankExplorable { waitPeer := Bool.false }) (twoRankInit 0 99) twoRankObs
      missingWaitSchedule missingWaitCorruptObs (by decide) (by decide +kernel)
  refine ⟨f, hrun, hfin, hobs, ?_⟩
  rw [hobs]; decide

/-! ## 4. Multi-CTA Producer Counter Handoff Sub-Launch (`twoProdLaunch`) -/

/-- Two producer CTAs on rank 0 (`slot = 0, 1`) racing on `gemm_counter[0]` via
`T.atom_add(..., 1, "gpu", "acq_rel")`, where whichever CTA sees `old == 1` publishes
`gemm_done_flag[0] = 1` and resets `gemm_counter[0] = 0`, followed by consumer top-k sum. -/
def slotProdCta (s : Fin 2) : Cta := ⟨0, [10 + s.val]⟩
def slotProd (s : Fin 2) : Agent := .cta (slotProdCta s)
def slotConsCta : Cta := ⟨0, [12]⟩
def slotCons : Agent := .cta slotConsCta

inductive TwoProdPC where
  | pStore (s : Fin 2)
  | pLastPublish (s : Fin 2)
  | cWait
  | cReduce
  | stop
  deriving DecidableEq

def slotStoreSeg (s : Fin 2) : Segment :=
  globalBatchSeg (slotProdCta s) [] [gemmAddr 0 0 s 0, gemmAddr 0 0 s 1] fun _ =>
    [(gemmAddr 0 0 s 0, .of .nat (fixtureRows 0 0 s 0)),
     (gemmAddr 0 0 s 1, .of .nat (fixtureRows 0 0 s 1))]

def slotReduceSeg : Segment :=
  globalBatchSeg slotConsCta
    [gemmAddr 0 0 0 0, gemmAddr 0 0 0 1, gemmAddr 0 0 1 0, gemmAddr 0 0 1 1]
    [outAddr 0 0, outAddr 0 1] fun vals =>
      let v00 := cellNat (vals.getD 0 (.of .nat 0))
      let v01 := cellNat (vals.getD 1 (.of .nat 0))
      let v10 := cellNat (vals.getD 2 (.of .nat 0))
      let v11 := cellNat (vals.getD 3 (.of .nat 0))
      [(outAddr 0 0, .of .nat (v00 + v10)),
       (outAddr 0 1, .of .nat (v01 + v11))]

def twoProdLaunch : Launch TwoProdPC where
  program a :=
    { segment := fun pc => match pc with
        | .pStore s => if a == slotProd s then slotStoreSeg s else idleSeg a
        | .cReduce => if a == slotCons then slotReduceSeg else idleSeg a
        | _ => idleSeg a
      next := fun pc _ => match pc with
        | .pStore s =>
          if a == slotProd s then
            .emitGroup
              ⟨slotProd s, .access .update (cntAddr 0) (.atomic .gpu .acqRel), .update incCounter⟩
              []
              (fun vs => match vs with
                | [some c] => if c.readAs .nat == some 1 then .pLastPublish s else .stop
                | _ => .stop)
          else .finish
        | .pLastPublish s =>
          if a == slotProd s then
            .emitGroup
              ⟨slotProd s, .access .store (flagAddr 0) (.atomic .gpu .release), .store (.of .nat 1)⟩
              [⟨slotProd s, .access .store (cntAddr 0) (.atomic .gpu .relaxed), .store (.of .nat 0)⟩]
              (fun _ => .stop)
          else .finish
        | .cWait =>
          if a == slotCons then
            .emitGroup
              ⟨slotCons, .wait (.word (flagAddr 0)) .eq 1 (.atomic .gpu .acquire), .noValue⟩
              []
              (fun _ => .cReduce)
          else .finish
        | .cReduce => .finish
        | .stop => .finish }
  start a :=
    if a == slotProd 0 then some (.pStore 0)
    else if a == slotProd 1 then some (.pStore 1)
    else if a == slotCons then some .cWait
    else none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 3
  abstractInitial _ := 0
  roster _ := none
  cells := writes

def twoProdExplorable : Explorable twoProdLaunch where
  agents := [slotProd 0, slotProd 1, slotCons]
  starts a h := by
    simp only [twoProdLaunch] at h
    split at h
    · rename_i e; simp at e; subst e; simp
    · split at h
      · rename_i e; simp at e; subst e; simp
      · split at h
        · rename_i e; simp at e; subst e; simp
        · simp at h
  footprint a pc _ := match pc with
    | .pStore s => if a == slotProd s then [gemmAddr 0 0 s 0, gemmAddr 0 0 s 1] else []
    | .cReduce => if a == slotCons then
        [gemmAddr 0 0 0 0, gemmAddr 0 0 0 1, gemmAddr 0 0 1 0, gemmAddr 0 0 1 1,
         outAddr 0 0, outAddr 0 1] else []
    | _ => []
  footprint_iff a pc _ p := by
    cases pc <;> simp only [twoProdLaunch]
    · rename_i s
      by_cases h : a = slotProd s
      · simp [h, slotStoreSeg, globalBatchSeg]
      · simp [h, idleSeg]
    · simp [idleSeg]
    · simp [idleSeg]
    · by_cases h : a = slotCons
      · simp [h, slotReduceSeg, globalBatchSeg]; tauto
      · simp [h, idleSeg]
    · simp [idleSeg]

theorem twoProdReduceSound : ReduceSound twoProdLaunch where
  canonical _ _ _ := rfl
  footprints a pc := by
    cases pc <;> simp only [twoProdLaunch]
    · rename_i s
      by_cases h : a = slotProd s
      · simp only [h, beq_self_eq_true, ↓reduceIte]
        exact globalBatchSeg_footprintSound (slotProdCta s) []
          [gemmAddr 0 0 s 0, gemmAddr 0 0 s 1] _ (fun _ => rfl)
          (fun p hp => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
            rcases hp with rfl | rfl <;> exact ⟨0, rfl⟩)
      · simp only [beq_eq_false_iff_ne.mpr h, Bool.false_eq_true, ↓reduceIte]
        exact idleSeg_footprintSound a
    · exact idleSeg_footprintSound a
    · exact idleSeg_footprintSound a
    · by_cases h : a = slotCons
      · simp only [h, beq_self_eq_true, ↓reduceIte]
        exact globalBatchSeg_footprintSound slotConsCta
          [gemmAddr 0 0 0 0, gemmAddr 0 0 0 1, gemmAddr 0 0 1 0, gemmAddr 0 0 1 1]
          [outAddr 0 0, outAddr 0 1] _ (fun _ => rfl)
          (fun p hp => by
            simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
            rcases hp with rfl | rfl <;> exact ⟨0, rfl⟩)
      · simp only [beq_eq_false_iff_ne.mpr h, Bool.false_eq_true, ↓reduceIte]
        exact idleSeg_footprintSound a
    · exact idleSeg_footprintSound a
  localNext _ _ _ _ _ _ := rfl

def twoProdObs : List (String × Addr) :=
  [("sub_c0", outAddr 0 0), ("sub_c1", outAddr 0 1),
   ("cnt_r0", cntAddr 0), ("flag_r0", flagAddr 0)]

def expectedTwoProdObs : Observation :=
  [("sub_c0", some 4), ("sub_c1", some 7), ("cnt_r0", some 0), ("flag_r0", some 1)]

def twoProdReport : Report :=
  explore twoProdExplorable (twoRankInit 0 99) twoProdObs 16 Bool.true

theorem twoProd_report_exact :
    twoProdReport.truncated = Bool.false ∧
    twoProdReport.finals = [expectedTwoProdObs] ∧
    twoProdReport.deadlocks = [] := by
  decide +kernel

/-- Exhaustive kernel-checked theorem: EVERY complete `Run` of the 2-CTA producer counter
handoff (under BOTH CTA arrival orders) computes rank-0 token-0's exact top-k subtotal
`[4, 7]`, sets `gemm_done_flag = 1`, and resets `gemm_counter = 0`. -/
theorem twoProd_all_complete_runs_exact {cs : Schedule} {f : Config TwoProdPC}
    (run : Run twoProdLaunch (twoProdLaunch.initial (twoRankInit 0 99)) cs f)
    (fin : Complete f) :
    observe twoProdObs f = expectedTwoProdObs := by
  have hmem : observe twoProdObs f ∈ twoProdReport.finals :=
    explore_reduce_complete twoProdReduceSound twoProdExplorable
      twoProd_report_exact.1 run fin
  rw [twoProd_report_exact.2.1] at hmem
  simpa using hmem

#axiomsClean otherRank_ne
#axiomsClean twoRankReduceSound
#axiomsClean twoRank_all_complete_runs_in_report
#axiomsClean twoRank_completes_witness
#axiomsClean stale_flag_corrupts_output
#axiomsClean missing_peer_wait_corrupts_output
#axiomsClean twoProdReduceSound
#axiomsClean twoProd_report_exact
#axiomsClean twoProd_all_complete_runs_exact

#print_trust_assumptions otherRank_ne
#print_trust_assumptions twoRankReduceSound
#print_trust_assumptions twoRank_all_complete_runs_in_report
#print_trust_assumptions twoRank_completes_witness
#print_trust_assumptions stale_flag_corrupts_output
#print_trust_assumptions missing_peer_wait_corrupts_output
#print_trust_assumptions twoProdReduceSound
#print_trust_assumptions twoProd_report_exact
#print_trust_assumptions twoProd_all_complete_runs_exact

end VeriTile.Bench.TileScale.MoeReduceRS.Contract
