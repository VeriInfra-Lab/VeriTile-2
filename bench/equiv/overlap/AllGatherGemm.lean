import bench.dist.tutorials.T07.Correct
import bench.equiv.ag_gemm_overlap.Equiv
import bench.tilelang.overlap.allgather_gemm_proof.RealCorrect
import bench.tilelang.overlap.allgather_gemm_proof.Symbolic
import VeriTile.Equiv.CrossFrontendSegments
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-S.6 (`#295`): Cross-Frontend Equivalence — Triton-Distributed T07 ≡ TileScale `allgather_gemm`

Establishes multi-rank cross-frontend equivalence between:
- **Triton-distributed T07** (`bench.dist.tutorials.T07.Correct`, unmodified signed `g.t07Launch w`), and
- **TileScale `allgather_gemm`** (`bench.tilelang.overlap.allgather_gemm` & `allgather_gemm_proof`,
  unmodified K-S.2/K-S.3 `agGemmLaunch fixedVariant`, `Symbolic.launch`, `Proof.overlap`, and an
  FP16-carrier `ChunkedMulti` instantiation `tsAgFP16Launch` over the exact same TileScale pull
  protocol and `env := agGemmLaunch fixedVariant` sharing one single `DistState` with T07).

## Main results
1. **Shared-state V0.1 `DistEquiv` & V2.2 `DistCrossFrontendEquiv`** (arbitrary rank count
   `R = n + 2 ≤ 2^15`, arbitrary real `A : Shards n`, `B : Weights n`, every destination `r : Fin (n + 2)`):
   - `t07_tileScale_agGemm_distEquiv`: unmodified signed T07 `(t07SymShape n hn).t07Launch` and
     TileScale `tsAgFP16Launch n hn A B r` are both `Safe` and `Completes` from the exact same
     initial state `sharedAGInit n hn A B`, satisfy `DistEquiv` on all `n + 2` output cells
     `cAddr r.val q.val = ⟨.global r.val, "C", q.val⟩`, and agree cell-for-cell with signed S7.1
     `VeriTile.Dist.allGatherGemm A B`.
   - `t07_tileScale_agGemm_distCrossFrontendEquiv`: V2.2 `DistCrossFrontendEquiv`
     (`VeriTile.Equiv.CrossFrontendSegments`) connecting `tritonDistT07Projection` and
     `tileScaleAGProjection` on `rankCAddrs n r`.
2. **Direct unmodified launch comparisons (zero wrapper / zero carrier adaptation):**
   - `t07_unmodified_agrees_with_tileScale_twoRank`: unmodified signed T07 vs unmodified K-S.2/K-S.3
     2-rank simultaneous `agGemmLaunch fixedVariant` on `(fixtureATensor, fixtureBTensor)`
     (`C[0] = [19, 43]`, `C[1] = [14, 30]`).
   - `t07_unmodified_agrees_with_tileScale_symbolic`: unmodified signed T07 vs unmodified K-S.3
     `Symbolic.launch A B r` for arbitrary `n + 2 ≤ 2^15`, `A`, `B`, `r`.
   - `t07_unmodified_agrees_with_tileScale_arbitrary_shape`: every signed T07 `GlobalShape g` vs
     TileScale K-S.3's arbitrary-shape timed model `Proof.overlap` (`Ordered t g.bm`).
3. **Discriminating negative controls (each explicitly paired with the unmodified pair passing on
   the exact same initial state):**
   - `tileScale_dropWait_breaks_equiv_same_state`: dropping the first remote wait on TileScale
     yields `DataRace`, `¬ Safe`, stale output `198 ≠ 6`, `¬ DistEquiv`, and
     `¬ DistCrossFrontendEquiv` on `sharedAGInit n hn constA3 constB1` (where unmodified passes).
   - `t07_dropWait_breaks_equiv_same_state`: dropping K17's turn-0 wait on T07 (`t07SkipWaitLaunch`)
     yields `DataRace`, `¬ DRF`, `¬ Safe`, stale output `660 ≠ 43`, `¬ DistEquiv`, and
     `¬ DistCrossFrontendEquiv` on `sharedAGInit 0 _ fixtureATensor fixtureBTensor` (where
     unmodified passes).
   - `tileScale_wrongPayload_breaks_equiv_same_state`: a `Safe`, `Completes` TileScale launch with
     perturbed payload `constA4` vs `constA3` refutes `DistEquiv` and `DistCrossFrontendEquiv` on
     `sharedAGInit n hn constA3 constB1` (where unmodified passes).
   - `tileScale_unmodified_negatives_discriminating`: unmodified K-S.2/K-S.3 negatives
     (`droppedWaitVariant`, `origHostSignalVariant`, `relaxedSignalVariant`, `nonSymmetricVariant`)
     on `twoRankInit`, plus `Symbolic.early_wrong` and `Proof.crossing_fails`.

## Honest boundaries
- Adequacy-by-construction on `DistCrossFrontendEquiv` (matching `VeriTile.Equiv.CrossFrontend`).
- `tsAgFP16Launch` adapts K-S.3 `Symbolic.launch` from `.real` to `.of .fp16 (some x)` cells so
  both launches share one physical `DistState` (`"B"` and `"C"` carry `.fp16` in T07 vs `.nat`/`.real`
  in K-S.2/K-S.3); the direct unmodified theorems compare the original `.nat`/`.real` launches
  without any carrier adapter via `decodeAGCell`.
- Theorems invoking signed `T07.t07_implementsAll` transparently report
  `same_rank_current_stream_order (semantic source)` via `#print_trust_assumptions` even though
  single-node shapes (`n = 1`) have zero relay hops and discharge `RelayStreamOrder` vacuously.
- Exact real arithmetic inside typed `.fp16`/`.real`/`.nat` cells (no hardware rounding claim),
  single call, UNSIGNED. GPU: the T07 and TileScale pairs agreed bit for bit on 2x H800
  (`ks-xfe-ag-gemm-t07-001` #2359 with `ks-allgather-gemm-002` #2392); evidence, not a theorem.
-/

namespace VeriTile.Bench.Equiv.Overlap.AllGatherGemm

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.ChunkedMulti
open VeriTile.Bench.T07 VeriTile.Bench.T07.AllSchedules VeriTile.Bench.T07.AllSchedules.GlobalShape
open VeriTile.Bench.Equiv.AgGemmOverlap
open VeriTile.Bench.Equiv.AgGemmOverlap.Examples
open VeriTile.Bench.TileScale.AllGatherGemm.Kernels
open VeriTile.Bench.TileScale.AllGatherGemm.Contract
open VeriTile.Bench.TileScale.AllGatherGemm.Proof
open VeriTile.Bench.TileScale.AllGatherGemm.Symbolic

noncomputable section

/-! ## 1. Symbolic single-node T07 geometry (`R = n + 2 ≤ 2^15`, `m = 1`, `K = 2`, `N = 1`) -/

private theorem cdiv_one (x : Nat) : VeriTile.Bench.T07.Geometry.cdiv x 1 = x := by
  simp [VeriTile.Bench.T07.Geometry.cdiv]

private theorem cdiv_two_two : VeriTile.Bench.T07.Geometry.cdiv 2 2 = 1 := by decide

private theorem cdiv_self_pos {x : Nat} (hx : 0 < x) :
    VeriTile.Bench.T07.Geometry.cdiv x x = 1 := by
  unfold VeriTile.Bench.T07.Geometry.cdiv
  have h1 : x + x - 1 = x + (x - 1) := by omega
  rw [h1, Nat.add_div_left _ hx, Nat.div_eq_of_lt (by omega : x - 1 < x)]

/-- Single-node T07 `GlobalShape` matching TileScale `allgather_gemm` (`R = n + 2`,
`M_per_rank = 1`, `K = 2`, `N = 1`, `bm = 1`, `bn = 1`, `bk = 2`, `sms = n + 2`, `value = 1`).
Because `n = 1` (single node), there are zero inter-node relay hops. -/
def t07SymShape (n : Nat) (hn : n + 2 ≤ 2 ^ 15) : GlobalShape where
  n := 1
  l := n + 2
  rows := 1
  bm := 1
  N := 1
  K := 2
  bn := 1
  bk := 2
  sms := ⟨n + 2, by omega⟩
  value := 1
  posNodes := by decide
  posL := by omega
  posRows := by decide
  posN := by decide
  posK := by decide
  valPos := by decide
  valFits := by decide
  accepts := by
    intro r hr
    simp only [Nat.one_mul] at hr ⊢
    simp only [VeriTile.Bench.T07.Geometry.launchAccepts, VeriTile.Bench.T07.Geometry.hostAccepts,
      Nat.mul_one, cdiv_one, cdiv_two_two, cdiv_self_pos (by omega : 0 < n + 2),
      Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨⟨hr, by omega, by decide, by decide, by simp⟩,
      by decide, by decide, by omega, ?_, ?_⟩
    · simp only [max_le_iff]; omega
    · simp only [max_lt_iff]; omega
  swizzleFit := by
    simp only [VeriTile.Bench.T07.Geometry.swizzleShapeBound, Nat.one_mul, ↓reduceIte,
      VeriTile.Bench.T07.Geometry.singleNodeSwizzleBound, Nat.mul_one, cdiv_one]
    omega

/-- Single-node T07 shapes have zero inter-node pairs, so `RelayStreamOrder` holds vacuously. -/
theorem t07SymShape_noRelay (n : Nat) (hn : n + 2 ≤ 2 ^ 15) :
    (t07SymShape n hn).RelayStreamOrder := by
  intro src dst hnode _
  exfalso
  apply hnode
  have hs : src.val < n + 2 := by simpa [t07SymShape, GlobalShape.w] using src.isLt
  have hd : dst.val < n + 2 := by simpa [t07SymShape, GlobalShape.w] using dst.isLt
  change src.val / (n + 2) = dst.val / (n + 2)
  rw [Nat.div_eq_of_lt hs, Nat.div_eq_of_lt hd]

theorem t07SymShape_w (n : Nat) (hn : n + 2 ≤ 2 ^ 15) : (t07SymShape n hn).w = n + 2 := by
  simp [t07SymShape, GlobalShape.w]

theorem t07SymShape_M (n : Nat) (hn : n + 2 ≤ 2 ^ 15) : (t07SymShape n hn).M = n + 2 := by
  simp [t07SymShape, GlobalShape.M, GlobalShape.w]

theorem t07SymShape_cCell_eq_cAddr (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (r q : Nat) :
    (t07SymShape n hn).cCell r q 0 = cAddr r q := by
  simp [GlobalShape.cCell, cAddr, t07SymShape]

/-- Two-rank T07 shape (`R = 2, m = 1, K = 2, N = 1`). -/
abbrev t07TwoRankShape : GlobalShape := t07SymShape 0 (by decide)

/-! ## 2. Shared physical initial state (`sharedAGInit`) and carrier decoder -/

/-- Lift `A : Shards n` (`RankTensor (n + 2) (TileIndex [1, 2])`) to T07's `aIn` signature. -/
def aInOf {n : Nat} (A : Shards n) : Nat → Nat → Nat → ℝ :=
  fun r _ k =>
    if hr : r < n + 2 then
      A ⟨r, hr⟩ (0, (if k = 0 then 0 else 1), PUnit.unit)
    else 0

/-- Lift `B : Weights n` (`RankTensor (n + 2) (TileIndex [2, 1])`) to T07's `bIn` signature. -/
def bInOf {n : Nat} (B : Weights n) : Nat → Nat → Nat → ℝ :=
  fun r _ k =>
    if hr : r < n + 2 then
      B ⟨r, hr⟩ ((if k = 0 then 0 else 1), 0, PUnit.unit)
    else 0

theorem allGatherGemm_t07SymShape {n : Nat} (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r q : Fin (n + 2)) :
    let g := t07SymShape n hn
    let dst : Fin g.w := ⟨r.val, by rw [t07SymShape_w]; exact r.isLt⟩
    let hr : q.val < g.M := by rw [t07SymShape_M]; exact q.isLt
    allGatherGemm (specA g (aInOf A)) (specB g (bInOf B)) dst
      (finProdFinEquiv
        (⟨q.val / g.rows,
          (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
         ⟨q.val % g.rows, Nat.mod_lt q.val g.posRows⟩),
       ⟨0, g.posN⟩, PUnit.unit) =
    allGatherGemm A B r (finProdFinEquiv (q, (0 : Fin 1)), (0 : Fin 1), PUnit.unit) := by
  dsimp only
  rw [allGatherGemm_apply, allGatherGemm_apply]
  change (∑ k : Fin 2, _) = ∑ k : Fin 2, _
  rw [Fin.sum_univ_two, Fin.sum_univ_two]
  have hq : q.val < n + 2 := q.isLt
  have hr' : r.val < n + 2 := r.isLt
  simp [specA, specB, aInOf, bInOf, t07SymShape, hq, hr']

private def k17InitViewSym (g : GlobalShape) (pid : Nat) : BlockState :=
  ({ (default : BlockState) with pids := fun _ => pid } : BlockState)
    |>.setReg "M" .int [] (Tile.scalar (g.M : Int))
    |>.setReg "N" .int [] (Tile.scalar (g.N : Int))
    |>.setReg "K" .int [] (Tile.scalar (g.K : Int))

/-- Single shared physical initial `DistState` simultaneously valid for:
- unmodified signed Triton-distributed T07 `(t07SymShape n hn).t07Launch w` (`InitData`), and
- TileScale FP16-carrier pull+GEMM launch `tsAgFP16Launch n hn A B r` (`MultiLayout.Valid`).

Both front ends read the exact same `.fp16` local weights in `"B"` (`bAddr r k = g.bCell r 0 k`)
and overwrite the exact same `.fp16` output cells in `"C"` (`cAddr r q = g.cCell r q 0`, starting
at sentinel `73`). Pre-delivery remote shard slots hold distinct stale sentinels (`55` in `"A"`
for T07, `99` in `"ag_buffer"` for TileScale). -/
def sharedAGInit (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n) : DistState where
  numRanks := n + 2
  context a :=
    match a with
    | .cta ⟨_, [pid, 2]⟩ => (DistState.single (k17InitViewSym (t07SymShape n hn) pid)).context a
    | _ => (DistState.single default).context a
  cell p :=
    match p with
    | ⟨.global r, reg, off⟩ =>
      if hr : r < n + 2 then
        let rf : Fin (n + 2) := ⟨r, hr⟩
        if reg = "ready" then
          MemCell.of .nat (if off = r then 1 else 0)
        else if reg = "A" then
          if off / 2 = r then
            MemCell.of .fp16 (some (A rf (0, (if off % 2 = 0 then 0 else 1), PUnit.unit)))
          else
            MemCell.of .fp16 (some 55)
        else if reg = "ag_buffer" then
          if off = r * 2 then MemCell.of .fp16 (some (A rf (0, 0, PUnit.unit)))
          else if off = r * 2 + 1 then MemCell.of .fp16 (some (A rf (0, 1, PUnit.unit)))
          else MemCell.of .fp16 (some 99)
        else if reg = "B" then
          MemCell.of .fp16 (some (B rf ((if off = 0 then 0 else 1), 0, PUnit.unit)))
        else if reg = "C" then
          MemCell.of .fp16 (some 73)
        else
          MemCell.of .nat 0
      else
        MemCell.of .nat 0
    | _ => MemCell.of .nat 0

theorem sharedAGInit_t07InitData (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n) :
    (t07SymShape n hn).InitData (aInOf A) (bInOf B) (sharedAGInit n hn A B) where
  numRanks := by simp [sharedAGInit, t07SymShape_w]
  localA := by
    intro r row hrow k hk
    have hr : r.val < n + 2 := by simpa [t07SymShape_w] using r.isLt
    have hrow0 : row = 0 := by simp [t07SymShape] at hrow; omega
    subst hrow0
    have hk2 : k < 2 := by simpa [t07SymShape] using hk
    have hdiv : (r.val * 2 + k) / 2 = r.val := by omega
    have hmod : (r.val * 2 + k) % 2 = k := by omega
    interval_cases k <;> simp [sharedAGInit, GlobalShape.aCell, t07SymShape, aInOf, hr, hdiv, hmod]
  localB := by
    intro r col hcol k hk
    have hr : r.val < n + 2 := by simpa [t07SymShape_w] using r.isLt
    have hcol0 : col = 0 := by simp [t07SymShape] at hcol; omega
    subst hcol0
    have hk2 : k < 2 := by simpa [t07SymShape] using hk
    interval_cases k <;> simp [sharedAGInit, GlobalShape.bCell, t07SymShape, bInOf, hr]
  readyInit := by
    intro dst src
    have hd : dst.val < n + 2 := by simpa [t07SymShape_w] using dst.isLt
    by_cases heq : src = dst
    · subst heq; simp [sharedAGInit, GlobalShape.readyCell, t07SymShape, hd]
    · have hne : src.val ≠ dst.val := fun h => heq (Fin.ext h)
      rw [if_neg heq]
      simp [sharedAGInit, GlobalShape.readyCell, t07SymShape, hd, hne]
  relayMarkInit := by
    intro dst src
    simp [sharedAGInit, GlobalShape.relayMarkWord]
  k17Init := by
    intro dst pid
    refine ⟨rfl, ?_, ?_, ?_⟩
    · change (k17InitViewSym (t07SymShape n hn) pid.val).regs .int [] "M" = _
      simp [k17InitViewSym, BlockState.setReg]
    · change (k17InitViewSym (t07SymShape n hn) pid.val).regs .int [] "N" = _
      simp [k17InitViewSym, BlockState.setReg]
    · change (k17InitViewSym (t07SymShape n hn) pid.val).regs .int [] "K" = _
      simp [k17InitViewSym, BlockState.setReg]

/-- Carrier-aware real decoder for AllGather+GEMM output cells (`.fp16` from T07, `.nat` from
TileScale K-S.2, `.real` from TileScale K-S.3 `Symbolic`). Absent or ill-typed cells return
`none`, remaining distinct from `some 0`. -/
def decodeAGCell (c : MemCell) : Option ℝ :=
  match c.readAs .fp16 with
  | some x => x
  | none =>
    match c.readAs .real with
    | some x => x
    | none => (c.readAs .nat).map fun k => (k : ℝ)

@[simp] theorem decodeAGCell_fp16 (x : ℝ) : decodeAGCell (.of .fp16 (some x)) = some x := rfl
@[simp] theorem decodeAGCell_real (x : ℝ) : decodeAGCell (.real x) = some x := rfl
@[simp] theorem decodeAGCell_nat (k : Nat) : decodeAGCell (.of .nat k) = some (k : ℝ) := rfl

/-! ## 3. FP16-carrier TileScale `allgather_gemm` `MultiLayout` sharing `sharedAGInit` with T07 -/

private def fp16Val (c : MemCell) : ℝ :=
  match c.readAs .fp16 with
  | some (some x) => x
  | _ => 0

private def multiplyFP16 (payload inputs : List MemCell) (index : Nat) : MemCell :=
  match payload, inputs with
  | [x, y], [b, d, u, v] =>
    let a₀ := if index = 0 then x else u
    let a₁ := if index = 0 then y else v
    MemCell.of .fp16 (some (fp16Val a₀ * fp16Val b + fp16Val a₁ * fp16Val d))
  | _, _ => .of .nat 0

private theorem next_ne_sym {n : Nat} (r : Fin (n + 2)) : r + 1 ≠ r := by
  intro h
  have e : (1 : Fin (n + 2)) = 0 := add_left_cancel (h.trans (add_zero r).symm)
  exact one_ne_zero e

/-- TileScale pull chunk carrying `.fp16` cells, mirroring `TileScale.AllGatherGemm.Symbolic.chunk`
with identical publisher CTA, `sigAddr`, `agAddr`, `bAddr`, `cAddr`, `.atomic .sys .release`,
and `.atomic .sys .acquire` synchronization (`fixed_pull_scopeConsistent`). -/
def tsAgFP16Chunk (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r q : Fin (n + 2)) : MultiChunk where
  publisher := ⟨r.val, [0]⟩
  flag := sigAddr r.val q.val
  waitCmp := .eq
  waitVal := 1
  releaseMode := .atomic .sys .release
  acquireMode := .atomic .sys .acquire
  payload :=
    [(agAddr r.val q.val 0, (sharedAGInit n hn A B).cell (agAddr q.val q.val 0)),
     (agAddr r.val q.val 1, (sharedAGInit n hn A B).cell (agAddr q.val q.val 1))]
  inputs := [bAddr r.val 0, bAddr r.val 1, agAddr r.val r.val 0, agAddr r.val r.val 1]
  outputs := cAddr r.val q.val :: (if q = r + 1 then [cAddr r.val r.val] else [])
  value data inputs _ i := multiplyFP16 data inputs i.val

/-- FP16-carrier TileScale `MultiLayout` for destination rank `r : Fin (n + 2)`. -/
def tsAgFP16Layout (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r : Fin (n + 2)) : MultiLayout :=
  ⟨[⟨r.val, [0]⟩], ⟨r.val, [2]⟩, (sources r).map (tsAgFP16Chunk n hn A B r)⟩

/-- Eager FP16-carrier TileScale launch (borrowing `env := agGemmLaunch fixedVariant`,
`reach = .global`, `cells = canonicalCellWrites`). -/
def tsAgFP16Launch (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r : Fin (n + 2)) : Launch Nat :=
  (tsAgFP16Layout n hn A B r).launch env (eager [] (tsAgFP16Layout n hn A B r).chunks)

/-- Negative-control FP16-carrier TileScale launch dropping the first remote chunk's wait. -/
def tsAgFP16DropWaitLaunch (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r : Fin (n + 2)) : Launch Nat :=
  match (tsAgFP16Layout n hn A B r).chunks with
  | c :: cs => (tsAgFP16Layout n hn A B r).launch env (eager [c] cs)
  | [] => tsAgFP16Launch n hn A B r

private theorem sharedAGInit_ag_source {n : Nat} (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (q : Fin (n + 2)) (k : Fin 2) :
    (sharedAGInit n hn A B).cell (agAddr q.val q.val k.val) =
      MemCell.of .fp16 (some (A q (0, k, PUnit.unit))) := by
  fin_cases k <;> simp [sharedAGInit, agAddr, q.isLt]

private theorem tsAgFP16_out_iff {n : Nat} (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r q : Fin (n + 2)) (p : Addr) :
    p ∈ (tsAgFP16Chunk n hn A B r q).outputs ↔
      p = cAddr r.val q.val ∨ (q = r + 1 ∧ p = cAddr r.val r.val) := by
  by_cases first : q = r + 1 <;> simp [tsAgFP16Chunk, first]

private theorem tsAgFP16_mem_chunk {n : Nat} (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r : Fin (n + 2)) (c : MultiChunk) :
    c ∈ (tsAgFP16Layout n hn A B r).chunks ↔ ∃ q, q ≠ r ∧ tsAgFP16Chunk n hn A B r q = c := by
  simp [tsAgFP16Layout, mem_sources]

private theorem tsAgFP16_published_iff {n : Nat} (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r q : Fin (n + 2)) (p : Addr) :
    p ∈ (tsAgFP16Chunk n hn A B r q).flag :: (tsAgFP16Chunk n hn A B r q).payload.map Prod.fst ↔
      p = sigAddr r.val q.val ∨ p = agAddr r.val q.val 0 ∨ p = agAddr r.val q.val 1 := by
  simp [tsAgFP16Chunk]

theorem tsAgFP16_protocol_valid (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r : Fin (n + 2)) :
    (tsAgFP16Layout n hn A B r).Valid env (sharedAGInit n hn A B) where
  canonicalWrites := rfl
  producersNodup := by simp [tsAgFP16Layout]
  different := by simp [tsAgFP16Layout]
  chunkPublisher := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    exact List.mem_singleton.mpr rfl
  dims := by
    refine ⟨fun p h => ?_, rfl⟩
    obtain rfl := List.mem_singleton.mp h
    rfl
  waitCondition := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    exact ⟨.inl rfl, Nat.zero_lt_one⟩
  modeAtomic := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    trivial
  modePairs := by
    intro c hc pv _
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    exact (fixed_pull_scopeConsistent _ _ (sigAddr r.val q.val) _ _).1
  fresh := by
    simp only [tsAgFP16Layout, List.flatMap_map, List.nodup_flatMap]
    refine ⟨fun q _ => ?_, (sources_nodup r).imp fun {x y} ne => ?_⟩
    · simp [tsAgFP16Chunk, sigAddr, agAddr]
    · intro p hx hy
      have hy := (tsAgFP16_published_iff hn A B r y p).mp hy
      rcases (tsAgFP16_published_iff hn A B r x p).mp hx with rfl | rfl | rfl <;>
        simp [sigAddr, agAddr] at hy <;> omega
  separate := by
    intro c hc p hp h
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    obtain ⟨d, hd, hit⟩ := List.mem_flatMap.mp h
    obtain ⟨t, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r d).mp hd
    rw [List.mem_append, tsAgFP16_out_iff] at hp
    rcases (tsAgFP16_published_iff hn A B r t p).mp hit with rfl | rfl | rfl <;>
      simp [tsAgFP16Chunk, sigAddr, cAddr, agAddr, bAddr] at hp <;> omega
  outputVisible := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    rcases (tsAgFP16_out_iff hn A B r q p).mp hp with rfl | ⟨_, rfl⟩ <;> exact ViewName.visible_global ..
  initial := by
    intro c hc
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    simp [tsAgFP16Chunk, sharedAGInit, sigAddr, r.isLt]
  shared := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    rcases (tsAgFP16_published_iff hn A B r q p).mp hp with rfl | rfl | rfl <;>
      exact ⟨⟨_, rfl⟩, ⟨trivial, .inl rfl⟩, ⟨trivial, .inl rfl⟩⟩
  localCells := by
    intro c hc p hp
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp hc
    rw [List.mem_append, tsAgFP16_out_iff] at hp
    rcases hp with h | rfl | ⟨_, rfl⟩
    · simp [tsAgFP16Chunk] at h
      rcases h with rfl | rfl | rfl | rfl <;> exact ⟨trivial, .inl rfl⟩
    all_goals exact ⟨trivial, .inl rfl⟩

private structure FP16Inputs {n : Nat} (A : Shards n) (B : Weights n) (r : Fin (n + 2))
    (s : DistState) : Prop where
  a : ∀ q : Fin (n + 2), ∀ k : Fin 2,
    s.cell (agAddr r.val q.val k.val) = MemCell.of .fp16 (some (A q (0, k, PUnit.unit)))
  b : ∀ k : Fin 2, s.cell (bAddr r.val k.val) = MemCell.of .fp16 (some (B r (k, 0, PUnit.unit)))

private theorem tsAgFP16_published_inputs {n : Nat} (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (r : Fin (n + 2)) :
    FP16Inputs A B r (publishedState (tsAgFP16Layout n hn A B r).chunks (sharedAGInit n hn A B)) := by
  have outside (q : Fin (n + 2)) (p : Addr)
      (hp : p ∈ (tsAgFP16Chunk n hn A B r q).inputs) (remote : q ≠ r) :
      (publishedState (tsAgFP16Layout n hn A B r).chunks (sharedAGInit n hn A B)).cell p =
        (sharedAGInit n hn A B).cell p :=
    publishedState_frame_outside ((tsAgFP16_protocol_valid n hn A B r).separate _
      ((tsAgFP16_mem_chunk hn A B r _).mpr ⟨q, remote, rfl⟩) p (List.mem_append_right _ hp)) _
  constructor
  · intro q k
    by_cases localRow : q = r
    · subst q
      rw [outside (r + 1) _ (by fin_cases k <;> simp [tsAgFP16Chunk]) (next_ne_sym r)]
      exact sharedAGInit_ag_source hn A B r k
    have hc := (tsAgFP16_mem_chunk hn A B r _).mpr ⟨q, localRow, rfl⟩
    have hp : (agAddr r.val q.val k.val, (sharedAGInit n hn A B).cell (agAddr q.val q.val k.val))
        ∈ (tsAgFP16Chunk n hn A B r q).payload := by fin_cases k <;> simp [tsAgFP16Chunk]
    exact (publishedState_payload (tsAgFP16_protocol_valid n hn A B r).fresh hc hp _).trans
      (sharedAGInit_ag_source hn A B q k)
  · intro k
    rw [outside (r + 1) _ (by fin_cases k <;> simp [tsAgFP16Chunk]) (next_ne_sym r)]
    fin_cases k <;> simp [sharedAGInit, bAddr, r.isLt]

private theorem tsAgFP16_keeps_inputs {n : Nat} (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (r q : Fin (n + 2)) (s : DistState) (h : FP16Inputs A B r s) :
    FP16Inputs A B r (applyCanonical (tsAgFP16Chunk n hn A B r q) s) := by
  constructor
  · intro t k
    rw [applyCanonical_frame (by simp [tsAgFP16_out_iff, agAddr, cAddr])]
    exact h.a t k
  · intro k
    rw [applyCanonical_frame (by simp [tsAgFP16_out_iff, bAddr, cAddr])]
    exact h.b k

/-- Expected FP16 cell holding signed S7.1 `allGatherGemm` output for destination `r`, row `q`. -/
def fp16Result {n : Nat} (A : Shards n) (B : Weights n) (r q : Fin (n + 2)) : MemCell :=
  MemCell.of .fp16 (some (VeriTile.Dist.allGatherGemm A B r (finProdFinEquiv (q, (0 : Fin 1)), 0, PUnit.unit)))

private theorem tsAgFP16_writes_result {n : Nat} (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (r q : Fin (n + 2)) (s : DistState) (h : FP16Inputs A B r s)
    (t : Fin (n + 2)) (ho : cAddr r.val t.val ∈ (tsAgFP16Chunk n hn A B r q).outputs) :
    (applyCanonical (tsAgFP16Chunk n hn A B r q) s).cell (cAddr r.val t.val) =
      fp16Result A B r t := by
  have nd : (tsAgFP16Chunk n hn A B r q).outputs.Nodup := by
    by_cases first : q = r + 1 <;> simp [tsAgFP16Chunk, first, cAddr, Fin.val_inj]
  have readA (x : Fin (n + 2)) :
      s.cell (agAddr r.val x.val 0) = MemCell.of .fp16 (some (A x (0, 0, PUnit.unit))) ∧
      s.cell (agAddr r.val x.val 1) = MemCell.of .fp16 (some (A x (0, 1, PUnit.unit))) :=
    ⟨h.a x 0, h.a x 1⟩
  have readB :
      s.cell (bAddr r.val 0) = MemCell.of .fp16 (some (B r (0, 0, PUnit.unit))) ∧
      s.cell (bAddr r.val 1) = MemCell.of .fp16 (some (B r (1, 0, PUnit.unit))) :=
    ⟨h.b 0, h.b 1⟩
  obtain ⟨i, hi⟩ := List.mem_iff_get.mp ho
  rw [← show (tsAgFP16Chunk n hn A B r q).outputs[i] = cAddr r.val t.val from hi,
      applyCanonical_mem nd]
  simp only [tsAgFP16Chunk, List.map_cons, List.map_nil, (readA q).1, (readA q).2, (readA r).1,
    (readA r).2, readB.1, readB.2, multiplyFP16, fp16Result]
  rw [allGatherGemm_apply A B r t 0 0, Fin.sum_univ_two]
  rcases i with ⟨i, bound⟩
  cases i with
  | zero =>
    have e : q = t := Fin.ext (congrArg Addr.offset hi)
    subst t
    rfl
  | succ i =>
    have first : q = r + 1 := by
      by_contra ne
      simp [tsAgFP16Chunk, ne] at bound
    simp [tsAgFP16Chunk, first] at bound
    subst i
    have e : r = t := by
      simpa [tsAgFP16Chunk, first, cAddr, Fin.val_inj] using hi
    subst t
    rfl

private theorem tsAgFP16_apply_result {n : Nat} (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (r : Fin (n + 2)) (cs : List MultiChunk)
    (sub : ∀ c ∈ cs, c ∈ (tsAgFP16Layout n hn A B r).chunks)
    (s : DistState) (h : FP16Inputs A B r s) (t : Fin (n + 2))
    (covered : cAddr r.val t.val ∈ cs.flatMap MultiChunk.outputs ∨
      s.cell (cAddr r.val t.val) = fp16Result A B r t) :
    (applyAll cs s).cell (cAddr r.val t.val) = fp16Result A B r t := by
  induction cs generalizing s with
  | nil => exact covered.resolve_left (by simp)
  | cons c cs ih =>
    obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn A B r c).mp (sub c (List.mem_cons_self ..))
    apply ih (fun d hd => sub d (List.mem_cons_of_mem _ hd)) _
      (tsAgFP16_keeps_inputs hn A B r q s h)
    by_cases hit : cAddr r.val t.val ∈ (tsAgFP16Chunk n hn A B r q).outputs
    · exact .inr (tsAgFP16_writes_result hn A B r q s h t hit)
    rw [applyCanonical_frame hit]
    simpa only [List.flatMap_cons, List.mem_append, hit, false_or] using covered

private theorem tsAgFP16_final_result {n : Nat} (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (r q : Fin (n + 2)) :
    (finalState (tsAgFP16Layout n hn A B r).chunks (sharedAGInit n hn A B)).cell (cAddr r.val q.val) =
      fp16Result A B r q := by
  apply tsAgFP16_apply_result hn A B r _ (fun _ h => h) _ (tsAgFP16_published_inputs hn A B r)
  left
  apply List.mem_flatMap.mpr
  by_cases localRow : q = r
  · subst q
    exact ⟨_, (tsAgFP16_mem_chunk hn A B r _).mpr ⟨r + 1, next_ne_sym r, rfl⟩,
      (tsAgFP16_out_iff hn A B r _ _).mpr (.inr ⟨rfl, rfl⟩)⟩
  · exact ⟨_, (tsAgFP16_mem_chunk hn A B r _).mpr ⟨q, localRow, rfl⟩,
      (tsAgFP16_out_iff hn A B r _ _).mpr (.inl rfl)⟩

/-- All-schedule safety, completion, and signed S7.1 `allGatherGemm` postcondition for
`tsAgFP16Launch n hn A B r` on `sharedAGInit n hn A B` (`#print_trust_assumptions: none`). -/
theorem tsAgFP16_correct (n : Nat) (hn : n + 2 ≤ 2 ^ 15) (A : Shards n) (B : Weights n)
    (r : Fin (n + 2)) :
    ImplementsAll (tsAgFP16Launch n hn A B r) (sharedAGInit n hn A B) (fun f =>
      ∀ q : Fin (n + 2), f.mem.cell (cAddr r.val q.val) = fp16Result A B r q) ∧
    Completes (tsAgFP16Launch n hn A B r) (sharedAGInit n hn A B) := by
  obtain ⟨safe, done, post⟩ :=
    (tsAgFP16Layout n hn A B r).eager_correct env (sharedAGInit n hn A B)
      (tsAgFP16_protocol_valid n hn A B r)
  refine ⟨⟨safe, ?_⟩, done⟩
  intro sched f run complete q
  rw [post sched f run complete]
  exact tsAgFP16_final_result hn A B r q

/-! ## 4. Shared observable output surface, V0.1 `DistEquiv`, and V2.2 `DistCrossFrontendEquiv` -/

/-- Declared physical output addresses for destination rank `r : Fin (n + 2)`:
`cAddr r.val q.val = ⟨.global r.val, "C", q.val⟩` for every gathered row `q : Fin (n + 2)`. -/
def rankCAddrs (n : Nat) (r : Fin (n + 2)) : List Addr :=
  (List.finRange (n + 2)).map fun q => cAddr r.val q.val

/-- Shared multi-rank output observer reading every cell in `rankCAddrs n r`. -/
def observeRankC (n : Nat) (r : Fin (n + 2)) (mem : Addr → MemCell) :
    Fin (rankCAddrs n r).length → MemCell :=
  fun i => mem ((rankCAddrs n r).get i)

theorem rankCAddrs_get (n : Nat) (r : Fin (n + 2)) (i : Fin (rankCAddrs n r).length) :
    (rankCAddrs n r).get i = cAddr r.val i.val := by
  simp [rankCAddrs]

/-- **Headline V0.1 `DistEquiv` (AllGather+GEMM):**
For arbitrary rank count `R = n + 2 ≤ 2^15`, arbitrary real `A : Shards n`, `B : Weights n`,
and every destination rank `r : Fin (n + 2)`, unmodified signed Triton-distributed T07
(`(t07SymShape n hn).t07Launch canonicalWriter`) and TileScale (`tsAgFP16Launch n hn A B r`)
are both `Safe` and `Completes` from the exact same physical state `sharedAGInit n hn A B`,
satisfy signed `VeriTile.Equiv.DistEquiv` on `observeRankC n r`, and agree cell-for-cell on
every `cAddr r.val q.val` matching signed S7.1 `VeriTile.Dist.allGatherGemm A B`. -/
theorem t07_tileScale_agGemm_distEquiv (n : Nat) (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (r : Fin (n + 2)) :
    let lT07 := (t07SymShape n hn).t07Launch canonicalWriter
    let lTS := tsAgFP16Launch n hn A B r
    let init := sharedAGInit n hn A B
    Safe lT07 init ∧
    Safe lTS init ∧
    Completes lT07 init ∧
    Completes lTS init ∧
    DistEquiv lT07 lTS init (observeRankC n r) ∧
    (∀ schedT fT schedS fS,
      Run lT07 (lT07.initial init) schedT fT → Complete fT →
      Run lTS (lTS.initial init) schedS fS → Complete fS →
      ∀ q : Fin (n + 2),
        fT.mem.cell (cAddr r.val q.val) = fS.mem.cell (cAddr r.val q.val) ∧
        fS.mem.cell (cAddr r.val q.val) = fp16Result A B r q) := by
  intro lT07 lTS init
  have hInitT07 := sharedAGInit_t07InitData n hn A B
  have hNoRelay := t07SymShape_noRelay n hn
  obtain ⟨hSafeT07, hPostT07⟩ :=
    VeriTile.Bench.T07.t07_implementsAll (t07SymShape n hn) canonicalWriter hInitT07 hNoRelay
  have hCompT07 := (t07SymShape n hn).t07_completes canonicalWriter hInitT07 hNoRelay
  obtain ⟨⟨hSafeTS, hPostTS⟩, hCompTS⟩ := tsAgFP16_correct n hn A B r
  have hT07Cell : ∀ schedT fT, Run lT07 (lT07.initial init) schedT fT → Complete fT →
      ∀ q : Fin (n + 2), fT.mem.cell (cAddr r.val q.val) = fp16Result A B r q := by
    intro schedT fT hRunT hDoneT q
    have hCell := hPostT07 schedT fT hRunT hDoneT
      ⟨r.val, by rw [t07SymShape_w]; exact r.isLt⟩ q.val 0
      (by rw [t07SymShape_M]; exact q.isLt) (t07SymShape n hn).posN
    rw [t07SymShape_cCell_eq_cAddr] at hCell
    rw [hCell, allGatherGemm_t07SymShape hn A B r q]
    rfl
  have hAgree : ∀ schedT fT schedS fS,
      Run lT07 (lT07.initial init) schedT fT → Complete fT →
      Run lTS (lTS.initial init) schedS fS → Complete fS →
      ∀ q : Fin (n + 2),
        fT.mem.cell (cAddr r.val q.val) = fS.mem.cell (cAddr r.val q.val) ∧
        fS.mem.cell (cAddr r.val q.val) = fp16Result A B r q := by
    intro sT fT sS fS hRT hDT hRS hDS q
    have h1 := hT07Cell sT fT hRT hDT q
    have h2 := hPostTS sS fS hRS hDS q
    exact ⟨h1.trans h2.symm, h2⟩
  have hObsEq : ∀ schedT fT schedS fS,
      Run lT07 (lT07.initial init) schedT fT → Complete fT →
      Run lTS (lTS.initial init) schedS fS → Complete fS →
      observeRankC n r fT.mem.cell = observeRankC n r fS.mem.cell := by
    intro sT fT sS fS hRT hDT hRS hDS
    funext i
    simp only [observeRankC, rankCAddrs_get]
    exact (hAgree sT fT sS fS hRT hDT hRS hDS ⟨i.val, by simpa [rankCAddrs] using i.isLt⟩).1
  have hEquiv : DistEquiv lT07 lTS init (observeRankC n r) := by
    obtain ⟨sT0, fT0, rT0, cT0, _⟩ := hCompT07
    obtain ⟨sS0, fS0, rS0, cS0, _⟩ := hCompTS
    intro out
    constructor
    · rintro ⟨sT, fT, hRT, hDT, rfl⟩
      exact ⟨sS0, fS0, rS0, cS0, (hObsEq sT fT sS0 fS0 hRT hDT rS0 cS0).symm⟩
    · rintro ⟨sS, fS, hRS, hDS, rfl⟩
      exact ⟨sT0, fT0, rT0, cT0, hObsEq sT0 fT0 sS fS rT0 cT0 hRS hDS⟩
  exact ⟨hSafeT07, hSafeTS, hCompT07, hCompTS, hEquiv, hAgree⟩

/-! ### V2.2 `DistCrossFrontendEquiv` adapters (`VeriTile.Equiv.CrossFrontendSegments`) -/

/-- Source-side descriptor for a Triton-distributed T07 launch instance.
`skipWait = none` selects unmodified signed `g.t07Launch`; `some pid` selects the negative
control `g.t07SkipWaitLaunch` dropping turn-0 ready wait on `(dst, pid)`. -/
structure TritonDistT07Spec (n : Nat) (hn : n + 2 ≤ 2 ^ 15) where
  dst : Fin (n + 2)
  skipWait : Option (Fin (t07SymShape n hn).activeCtas) := none

/-- Source-side descriptor for a TileScale FP16-carrier `allgather_gemm` launch instance.
`dropFirstWait = false` selects unmodified `tsAgFP16Launch`; `true` selects the negative
control dropping the first remote wait. -/
structure TileScaleAGSpec (n : Nat) (hn : n + 2 ≤ 2 ^ 15) where
  A : Shards n
  B : Weights n
  dst : Fin (n + 2)
  dropFirstWait : Bool := Bool.false

def tritonDistT07LaunchOf {n : Nat} {hn : n + 2 ≤ 2 ^ 15}
    (spec : TritonDistT07Spec n hn) : Launch T07PC :=
  match spec.skipWait with
  | none => (t07SymShape n hn).t07Launch canonicalWriter
  | some pid =>
    (t07SymShape n hn).t07SkipWaitLaunch canonicalWriter
      ⟨spec.dst.val, by rw [t07SymShape_w]; exact spec.dst.isLt⟩ pid

def tileScaleAGLaunchOf {n : Nat} {hn : n + 2 ≤ 2 ^ 15}
    (spec : TileScaleAGSpec n hn) : Launch Nat :=
  if spec.dropFirstWait then tsAgFP16DropWaitLaunch n hn spec.A spec.B spec.dst
  else tsAgFP16Launch n hn spec.A spec.B spec.dst

/-- Adequacy-by-construction `DistFrontendSemantics` for Triton-distributed T07. -/
def tritonDistT07Frontend (n : Nat) (hn : n + 2 ≤ 2 ^ 15) :
    DistFrontendSemantics (TritonDistT07Spec n hn) where
  outputs spec := rankCAddrs n spec.dst
  complete spec s mem :=
    let l := tritonDistT07LaunchOf spec
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Adequacy-by-construction `DistSegmentProjection` for Triton-distributed T07. -/
def tritonDistT07Projection (n : Nat) (hn : n + 2 ≤ 2 ^ 15) :
    DistSegmentProjection (P := T07PC) (tritonDistT07Frontend n hn) where
  lower spec := some (tritonDistT07LaunchOf spec)
  adequate spec l hl s mem := by cases hl; exact Iff.rfl

/-- Adequacy-by-construction `DistFrontendSemantics` for TileScale `allgather_gemm`. -/
def tileScaleAGFrontend (n : Nat) (hn : n + 2 ≤ 2 ^ 15) :
    DistFrontendSemantics (TileScaleAGSpec n hn) where
  outputs spec := rankCAddrs n spec.dst
  complete spec s mem :=
    let l := tileScaleAGLaunchOf spec
    ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- Adequacy-by-construction `DistSegmentProjection` for TileScale `allgather_gemm`. -/
def tileScaleAGProjection (n : Nat) (hn : n + 2 ≤ 2 ^ 15) :
    DistSegmentProjection (P := Nat) (tileScaleAGFrontend n hn) where
  lower spec := some (tileScaleAGLaunchOf spec)
  adequate spec l hl s mem := by cases hl; exact Iff.rfl

/-- **Headline V2.2 `DistCrossFrontendEquiv` (AllGather+GEMM):**
Triton-distributed T07 and TileScale `allgather_gemm` satisfy `VeriTile.Equiv.DistCrossFrontendEquiv`
across their distinct PC types (`(t07SymShape n hn).T07PC` vs `Nat`) on all declared outputs
`rankCAddrs n r`, for arbitrary `R = n + 2 ≤ 2^15`, arbitrary real `A, B`, and every `r : Fin (n + 2)`. -/
theorem t07_tileScale_agGemm_distCrossFrontendEquiv (n : Nat) (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (r : Fin (n + 2)) :
    DistCrossFrontendEquiv (tritonDistT07Projection n hn) (tileScaleAGProjection n hn)
      ⟨r, none⟩ ⟨A, B, r, Bool.false⟩ (sharedAGInit n hn A B) := by
  obtain ⟨_, _, ⟨sT, fT, rT, cT, _⟩, ⟨sS, fS, rS, cS, _⟩, hEquiv, _⟩ :=
    t07_tileScale_agGemm_distEquiv n hn A B r
  exact ⟨(t07SymShape n hn).t07Launch canonicalWriter, tsAgFP16Launch n hn A B r,
    rfl, rfl, rfl,
    ⟨fT.mem.cell, sT, fT, rT, cT, rfl⟩,
    ⟨fS.mem.cell, sS, fS, rS, cS, rfl⟩,
    hEquiv⟩

/-! ## 5. Direct unmodified launch comparisons (zero wrapper / zero carrier adaptation) -/

/-- Direct comparison between unmodified signed Triton-distributed T07
(`t07TwoRankShape.t07Launch w`) and unmodified TileScale K-S.2/K-S.3 simultaneous 2-rank launch
(`agGemmLaunch fixedVariant`) on `(fixtureATensor, fixtureBTensor)`: both are `Safe`, `Completes`,
and `CanCompleteFromEveryPrefix`, and on every `(r, q) : Fin 2 × Fin 2` at the exact same physical
address `cAddr r.val q.val`, both decode to `VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor`
(`C[0] = [19, 43]`, `C[1] = [14, 30]`). -/
theorem t07_unmodified_agrees_with_tileScale_twoRank (w : CellWrites) :
    let lT07 := t07TwoRankShape.t07Launch w
    let initT07 := sharedAGInit 0 (by decide) fixtureATensor fixtureBTensor
    let lTS := agGemmLaunch fixedVariant
    Safe lT07 initT07 ∧
    Safe lTS twoRankInit ∧
    Completes lT07 initT07 ∧
    Completes lTS twoRankInit ∧
    CanCompleteFromEveryPrefix lT07 initT07 ∧
    CanCompleteFromEveryPrefix lTS twoRankInit ∧
    (∀ schedT fT schedS fS,
      Run lT07 (lT07.initial initT07) schedT fT → Complete fT →
      Run lTS (lTS.initial twoRankInit) schedS fS → Complete fS →
      ∀ r q : Fin 2,
        decodeAGCell (fT.mem.cell (cAddr r.val q.val)) =
          decodeAGCell (fS.mem.cell (cAddr r.val q.val)) ∧
        decodeAGCell (fS.mem.cell (cAddr r.val q.val)) =
          some (VeriTile.Dist.allGatherGemm fixtureATensor fixtureBTensor r
            (finProdFinEquiv (q, (0 : Fin 1)), (0 : Fin 1), PUnit.unit))) := by
  intro lT07 initT07 lTS
  have hInit := sharedAGInit_t07InitData 0 (by decide) fixtureATensor fixtureBTensor
  have hNoRelay := t07SymShape_noRelay 0 (by decide)
  obtain ⟨hSafeT07, hPostT07⟩ :=
    VeriTile.Bench.T07.t07_implementsAll t07TwoRankShape w hInit hNoRelay
  have hCompT07 := t07TwoRankShape.t07_completes w hInit hNoRelay
  have hCanT07 := t07TwoRankShape.t07_canCompleteFromEveryPrefix w hInit
  obtain ⟨_, ⟨hSafeTS, hPostTS⟩, hCompTS, hCanTS⟩ := twoRank_correct
  refine ⟨hSafeT07, hSafeTS, hCompT07, hCompTS, hCanT07, hCanTS, ?_⟩
  intro sT fT sS fS hRT hDT hRS hDS r q
  have hT := hPostT07 sT fT hRT hDT ⟨r.val, by rw [t07SymShape_w]; exact r.isLt⟩
    q.val 0 (by rw [t07SymShape_M]; exact q.isLt) t07TwoRankShape.posN
  rw [t07SymShape_cCell_eq_cAddr, allGatherGemm_t07SymShape (by decide) fixtureATensor fixtureBTensor r q] at hT
  have hS := (hPostTS sS fS hRS hDS).2.1.1 r q
  have hFix := fixture_matches_allGatherGemm r q
  rw [hT, hS, decodeAGCell_fp16, decodeAGCell_nat, hFix]
  exact ⟨rfl, rfl⟩

/-- Direct symbolic-`R` comparison between unmodified signed Triton-distributed T07
(`(t07SymShape n hn).t07Launch w`) and unmodified TileScale K-S.3 `Symbolic.launch A B r` for
arbitrary `R = n + 2 ≤ 2^15`, arbitrary real `A : Shards n`, `B : Weights n`, and every
destination `r : Fin (n + 2)`. -/
theorem t07_unmodified_agrees_with_tileScale_symbolic (n : Nat) (hn : n + 2 ≤ 2 ^ 15)
    (w : CellWrites) (A : Shards n) (B : Weights n) (r : Fin (n + 2)) :
    let lT07 := (t07SymShape n hn).t07Launch w
    let initT07 := sharedAGInit n hn A B
    let lTS := VeriTile.Bench.TileScale.AllGatherGemm.Symbolic.launch A B r
    Safe lT07 initT07 ∧
    Safe lTS (VeriTile.Bench.TileScale.AllGatherGemm.Symbolic.initial A B) ∧
    Completes lT07 initT07 ∧
    Completes lTS (VeriTile.Bench.TileScale.AllGatherGemm.Symbolic.initial A B) ∧
    (∀ schedT fT schedS fS,
      Run lT07 (lT07.initial initT07) schedT fT → Complete fT →
      Run lTS (lTS.initial (VeriTile.Bench.TileScale.AllGatherGemm.Symbolic.initial A B)) schedS fS →
      Complete fS →
      ∀ q : Fin (n + 2),
        decodeAGCell (fT.mem.cell (cAddr r.val q.val)) =
          decodeAGCell (fS.mem.cell (cAddr r.val q.val)) ∧
        decodeAGCell (fS.mem.cell (cAddr r.val q.val)) =
          some (VeriTile.Dist.allGatherGemm A B r
            (finProdFinEquiv (q, (0 : Fin 1)), (0 : Fin 1), PUnit.unit))) := by
  intro lT07 initT07 lTS
  have hInit := sharedAGInit_t07InitData n hn A B
  have hNoRelay := t07SymShape_noRelay n hn
  obtain ⟨hSafeT07, hPostT07⟩ :=
    VeriTile.Bench.T07.t07_implementsAll (t07SymShape n hn) w hInit hNoRelay
  have hCompT07 := (t07SymShape n hn).t07_completes w hInit hNoRelay
  obtain ⟨⟨hSafeTS, hPostTS⟩, hCompTS⟩ :=
    VeriTile.Bench.TileScale.AllGatherGemm.Symbolic.receiver_correct A B r
  refine ⟨hSafeT07, hSafeTS, hCompT07, hCompTS, ?_⟩
  intro sT fT sS fS hRT hDT hRS hDS q
  have hT := hPostT07 sT fT hRT hDT ⟨r.val, by rw [t07SymShape_w]; exact r.isLt⟩
    q.val 0 (by rw [t07SymShape_M]; exact q.isLt) (t07SymShape n hn).posN
  rw [t07SymShape_cCell_eq_cAddr, allGatherGemm_t07SymShape hn A B r q] at hT
  have hS := hPostTS sS fS hRS hDS q
  rw [hT, hS, decodeAGCell_fp16, decodeAGCell_real]
  exact ⟨rfl, rfl⟩

/-- Arbitrary-shape comparison: for EVERY signed T07 `GlobalShape g`, every `InitData` state,
every `RelayStreamOrder`, and every TileScale K-S.3 timing `t : Times g.w g.rows g.K g.N`
satisfying `Ordered t g.bm`, every completed run of `g.t07Launch w` agrees pointwise with
`overlap t (specA g aIn) (specB g bIn) old` at every `(dst, row, col)`. -/
theorem t07_unmodified_agrees_with_tileScale_arbitrary_shape (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    (t : Times g.w g.rows g.K g.N) (hord : Ordered t g.bm)
    (old : RankTensor g.w (TileIndex [g.w * g.rows, g.K])) :
    Safe (g.t07Launch w) init ∧
    Completes (g.t07Launch w) init ∧
    ∀ sched f, Run (g.t07Launch w) ((g.t07Launch w).initial init) sched f → Complete f →
      ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
        f.mem.cell (g.cCell dst.val r c) =
          MemCell.of .fp16 (some (overlap t (specA g aIn) (specB g bIn) old dst
            (finProdFinEquiv
              (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
             ⟨c, hc⟩, PUnit.unit))) := by
  obtain ⟨hSafe, hPost⟩ := VeriTile.Bench.T07.t07_implementsAll g w hinit order
  have hComp := g.t07_completes w hinit order
  have hOvl := overlap_eq_allGatherGemm t g.bm g.posBM hord (specA g aIn) (specB g bIn) old
  refine ⟨hSafe, hComp, fun sched f hRun hDone dst r c hr hc => ?_⟩
  rw [hOvl]
  exact hPost sched f hRun hDone dst r c hr hc

/-! ## 6. Discriminating negative controls (unmodified pair passes on the exact same state) -/

/-- Constant `A = 3` shards for symbolic-`R` discriminating negative controls. -/
def constA3 (n : Nat) : Shards n := fun _ _ => 3

/-- Constant `A = 4` shards for safe/DRF wrong-payload discriminating negative control. -/
def constA4 (n : Nat) : Shards n := fun _ _ => 4

/-- Constant `B = 1` weights for symbolic-`R` discriminating negative controls. -/
def constB1 (n : Nat) : Weights n := fun _ _ => 1

private theorem tsAgFP16_disjoint_first {n : Nat} (hn : n + 2 ≤ 2 ^ 15)
    (A : Shards n) (B : Weights n) (r q : Fin (n + 2)) {cs : List MultiChunk}
    (head : (tsAgFP16Layout n hn A B r).chunks = tsAgFP16Chunk n hn A B r q :: cs) :
    ∀ p ∈ (tsAgFP16Chunk n hn A B r q).outputs, p ∉ cs.flatMap MultiChunk.outputs := by
  have nd : (tsAgFP16Layout n hn A B r).chunks.Nodup := by
    apply (sources_nodup r).map
    exact fun _ _ h => Fin.ext (congrArg (fun c : MultiChunk => c.flag.offset) h)
  rw [head, List.nodup_cons] at nd
  have hq : q ≠ r := by
    have hc : tsAgFP16Chunk n hn A B r q ∈ (tsAgFP16Layout n hn A B r).chunks := by
      rw [head]; exact List.mem_cons_self ..
    obtain ⟨t, ht, eq⟩ := (tsAgFP16_mem_chunk hn A B r _).mp hc
    have e : t = q := Fin.ext (congrArg (fun c : MultiChunk => c.flag.offset) eq)
    exact e ▸ ht
  intro p hp hit
  obtain ⟨d, hd, hout⟩ := List.mem_flatMap.mp hit
  obtain ⟨t, ht, rfl⟩ := (tsAgFP16_mem_chunk hn A B r d).mp (by rw [head]; exact List.mem_cons_of_mem _ hd)
  have ne : q ≠ t := fun eq => nd.1 (eq.symm ▸ hd)
  rw [tsAgFP16_out_iff] at hp hout
  rcases hp with rfl | ⟨_, rfl⟩ <;> simp [cAddr, Fin.val_inj] at hout <;> aesop

/-- **Negative Control 1 (TileScale drops first wait on `sharedAGInit n hn (constA3 n) (constB1 n)`):**
On the exact same initial state where the unmodified pair PASSES both `DistEquiv` and
`DistCrossFrontendEquiv`, dropping the first remote chunk wait on TileScale (`dropFirstWait = true`)
causes a `DataRace` (`¬ Safe`), admits a complete run storing stale `198 ≠ 6`, and refutes BOTH
raw `DistEquiv` and `DistCrossFrontendEquiv` for every `R = n + 2 ≤ 2^15` and every `r : Fin (n + 2)`. -/
theorem tileScale_dropWait_breaks_equiv_same_state (n : Nat) (hn : n + 2 ≤ 2 ^ 15)
    (r : Fin (n + 2)) :
    let a := constA3 n
    let b := constB1 n
    let init := sharedAGInit n hn a b
    let lT07 := (t07SymShape n hn).t07Launch canonicalWriter
    let lTSGood := tsAgFP16Launch n hn a b r
    let lTSBad := tsAgFP16DropWaitLaunch n hn a b r
    -- Unmodified pair PASSES on the exact same `init`:
    (Safe lT07 init ∧ Safe lTSGood init ∧
      DistEquiv lT07 lTSGood init (observeRankC n r) ∧
      DistCrossFrontendEquiv (tritonDistT07Projection n hn) (tileScaleAGProjection n hn)
        ⟨r, none⟩ ⟨a, b, r, Bool.false⟩ init) ∧
    -- Mutated TileScale FAILS on that exact same `init`:
    (∃ sched f, Run lTSBad (lTSBad.initial init) sched f ∧ DataRace lTSBad f.history) ∧
    ¬ Safe lTSBad init ∧
    (∃ q : Fin (n + 2), ∃ sched f,
      Run lTSBad (lTSBad.initial init) sched f ∧ Complete f ∧
      f.mem.cell (cAddr r.val q.val) = MemCell.of .fp16 (some 198) ∧
      fp16Result a b r q = MemCell.of .fp16 (some 6)) ∧
    ¬ DistEquiv lT07 lTSBad init (observeRankC n r) ∧
    ¬ DistCrossFrontendEquiv (tritonDistT07Projection n hn) (tileScaleAGProjection n hn)
        ⟨r, none⟩ ⟨a, b, r, Bool.true⟩ init := by
  intro a b init lT07 lTSGood lTSBad
  obtain ⟨hSafeT, hSafeS, _, _, hEquivGood, _⟩ := t07_tileScale_agGemm_distEquiv n hn a b r
  have hCFEGood := t07_tileScale_agGemm_distCrossFrontendEquiv n hn a b r
  have hFirst := (tsAgFP16_mem_chunk hn a b r _).mpr ⟨r + 1, next_ne_sym r, rfl⟩
  cases hlist : (tsAgFP16Layout n hn a b r).chunks with
  | nil => rw [hlist] at hFirst; contradiction
  | cons c cs =>
    obtain ⟨q, hq, rfl⟩ :=
      (tsAgFP16_mem_chunk hn a b r c).mp (by rw [hlist]; exact List.mem_cons_self ..)
    have hBadEq : lTSBad = (tsAgFP16Layout n hn a b r).launch env (eager [tsAgFP16Chunk n hn a b r q] cs) := by
      simp [lTSBad, tsAgFP16DropWaitLaunch, hlist]
    obtain ⟨hRace, _, hNotSafe⟩ := DropWait.dropFirstWait_races
      (tsAgFP16Layout n hn a b r) env init (tsAgFP16_protocol_valid n hn a b r) hlist (by rfl)
    obtain ⟨schedB, fB, runB, doneB, writeB⟩ := DropWait.dropFirstWait_complete_stale
      (tsAgFP16Layout n hn a b r) env init (tsAgFP16_protocol_valid n hn a b r) hlist
      (tsAgFP16_disjoint_first hn a b r q hlist)
    have hCell198 : fB.mem.cell (cAddr r.val q.val) = MemCell.of .fp16 (some 198) := by
      rw [writeB _ (List.mem_cons_self ..)]
      have nd : (tsAgFP16Chunk n hn a b r q).outputs.Nodup := by
        by_cases first : q = r + 1 <;> simp [tsAgFP16Chunk, first, cAddr, Fin.val_inj]
      have stale (k : Nat) (hk : k < 2) :
          init.cell (agAddr r.val q.val k) = MemCell.of .fp16 (some 99) := by
        have h₀ : q.val * 2 + k ≠ r.val * 2 := by omega
        have h₁ : q.val * 2 + k ≠ r.val * 2 + 1 := by omega
        simp [init, sharedAGInit, agAddr, r.isLt, h₀, h₁]
      have cell := applyCanonical_mem nd ⟨0, by simp [tsAgFP16Chunk]⟩ init
      refine cell.trans ?_
      simp only [tsAgFP16Chunk, List.map_cons, List.map_nil, stale 0 (by decide), stale 1 (by decide)]
      have hb (k : Nat) : init.cell (bAddr r.val k) = MemCell.of .fp16 (some 1) := by
        simp [init, sharedAGInit, bAddr, r.isLt, b, constB1]
      rw [hb, hb]
      change MemCell.of .fp16 (some (99 * 1 + 99 * 1)) = _
      norm_num
    have hRes6 : fp16Result a b r q = MemCell.of .fp16 (some 6) := by
      unfold fp16Result
      rw [allGatherGemm_apply a b r q 0 0, Fin.sum_univ_two]
      norm_num [a, b, constA3, constB1]
    have hNotDE : ¬ DistEquiv lT07 lTSBad init (observeRankC n r) := by
      intro hDE
      have hCO : CompleteOutput lTSBad init (observeRankC n r) (observeRankC n r fB.mem.cell) :=
        ⟨schedB, fB, hBadEq ▸ runB, doneB, rfl⟩
      obtain ⟨schedT, fT, runT, doneT, hObs⟩ := (hDE _).mpr hCO
      have hT07 := (VeriTile.Bench.T07.t07_implementsAll (t07SymShape n hn) canonicalWriter
        (sharedAGInit_t07InitData n hn a b) (t07SymShape_noRelay n hn)).2
        schedT fT runT doneT ⟨r.val, by rw [t07SymShape_w]; exact r.isLt⟩
        q.val 0 (by rw [t07SymShape_M]; exact q.isLt) (t07SymShape n hn).posN
      rw [t07SymShape_cCell_eq_cAddr, allGatherGemm_t07SymShape hn a b r q] at hT07
      have hIdx : q.val < (rankCAddrs n r).length := by simp [rankCAddrs]
      have hAt := congrFun hObs ⟨q.val, hIdx⟩
      simp only [observeRankC, rankCAddrs_get] at hAt
      change fT.mem.cell (cAddr r.val q.val) = fB.mem.cell (cAddr r.val q.val) at hAt
      rw [hCell198] at hAt
      have hT6 : fT.mem.cell (cAddr r.val q.val) = MemCell.of .fp16 (some 6) :=
        hT07.trans hRes6
      rw [hT6] at hAt
      have hfp := congrArg decodeAGCell hAt
      simp only [decodeAGCell_fp16, Option.some.injEq] at hfp
      norm_num at hfp
    have hNotCFE : ¬ DistCrossFrontendEquiv (tritonDistT07Projection n hn)
        (tileScaleAGProjection n hn) ⟨r, none⟩ ⟨a, b, r, Bool.true⟩ init := by
      rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
      cases hl₁; cases hl₂
      exact hNotDE hde
    refine ⟨⟨hSafeT, hSafeS, hEquivGood, hCFEGood⟩, hBadEq ▸ hRace, hBadEq ▸ hNotSafe,
      ⟨q, schedB, fB, hBadEq ▸ runB, doneB, hCell198, hRes6⟩, hNotDE, hNotCFE⟩

/-- **Negative Control 2 (T07 drops turn-0 wait on `sharedAGInit 0 _ fixtureATensor fixtureBTensor`):**
On the exact same 2-rank fixture state where the unmodified pair PASSES both `DistEquiv` and
`DistCrossFrontendEquiv` (`C[0] = [19, 43]`, `C[1] = [14, 30]`), dropping K17 CTA `(dst=0, pid=1)`'s
ready wait (`t07SkipWaitLaunch`) causes a `DataRace` (`¬ DRF`, `¬ Safe`), admits a complete run
storing stale `660 ≠ 43` at `C[0][1]`, and refutes BOTH `DistEquiv` and `DistCrossFrontendEquiv`. -/
theorem t07_dropWait_breaks_equiv_same_state :
    let init := sharedAGInit 0 (by decide) fixtureATensor fixtureBTensor
    let lT07Good := t07TwoRankShape.t07Launch canonicalWriter
    let lTSGood := tsAgFP16Launch 0 (by decide) fixtureATensor fixtureBTensor 0
    let pid1 : Fin t07TwoRankShape.activeCtas := ⟨1, by decide⟩
    let lT07Bad := t07TwoRankShape.t07SkipWaitLaunch canonicalWriter ⟨0, by decide⟩ pid1
    -- Unmodified pair PASSES on the exact same `init`:
    (Safe lT07Good init ∧ Safe lTSGood init ∧
      DistEquiv lT07Good lTSGood init (observeRankC 0 0) ∧
      DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
        (tileScaleAGProjection 0 (by decide))
        ⟨0, none⟩ ⟨fixtureATensor, fixtureBTensor, 0, Bool.false⟩ init) ∧
    -- Mutated T07 FAILS on that exact same `init`:
    (∃ sched f, Run lT07Bad (lT07Bad.initial init) sched f ∧ DataRace lT07Bad f.history) ∧
    ¬ DRF lT07Bad init ∧
    ¬ Safe lT07Bad init ∧
    (∃ sched f, Run lT07Bad (lT07Bad.initial init) sched f ∧ Complete f ∧
      f.mem.cell (cAddr 0 1) = MemCell.of .fp16 (some 660) ∧
      fp16Result fixtureATensor fixtureBTensor 0 1 = MemCell.of .fp16 (some 43)) ∧
    ¬ DistEquiv lT07Bad lTSGood init (observeRankC 0 0) ∧
    ¬ DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
        (tileScaleAGProjection 0 (by decide))
        ⟨0, some pid1⟩ ⟨fixtureATensor, fixtureBTensor, 0, Bool.false⟩ init := by
  intro init lT07Good lTSGood pid1 lT07Bad
  obtain ⟨hSafeT, hSafeS, _, _, hEquivGood, _⟩ :=
    t07_tileScale_agGemm_distEquiv 0 (by decide) fixtureATensor fixtureBTensor 0
  have hCFEGood :=
    t07_tileScale_agGemm_distCrossFrontendEquiv 0 (by decide) fixtureATensor fixtureBTensor 0
  have hInit := sharedAGInit_t07InitData 0 (by decide) fixtureATensor fixtureBTensor
  have hNoRelay := t07SymShape_noRelay 0 (by decide)
  have hOffM : (t07TwoRankShape.shape ⟨0, by decide⟩).offM 1 = 1 := by decide
  have hOffN : (t07TwoRankShape.shape ⟨0, by decide⟩).offN 1 = 0 := by decide
  let aBad : Nat → Nat → ℝ := fun row k =>
    if row = 0 then aInOf fixtureATensor 0 0 k else 55
  have hBacked : (t07TwoRankShape.shape ⟨0, by decide⟩).TileBacked 1
      (init.view (t07TwoRankShape.k17Agent ⟨0, by decide⟩ pid1)) aBad (bInOf fixtureBTensor 0) := by
    refine ⟨?_, ?_⟩
    · intro r hrlo hrhi hrM k hk
      rw [hOffM] at hrlo hrhi
      have hbm : (t07TwoRankShape.shape ⟨0, by decide⟩).bm = 1 := rfl
      have hK2 : (t07TwoRankShape.shape ⟨0, by decide⟩).K = 2 := rfl
      rw [hbm] at hrhi
      rw [hK2] at hk
      have hr1 : r = 1 := by omega
      subst hr1
      change (init.cell ⟨.global 0, "A", 1 * 2 + k⟩).readAs .fp16 = some (some (aBad 1 k))
      interval_cases k <;> rfl
    · intro c hclo hchi hcN k hk
      rw [hOffN] at hclo hchi
      have hbn : (t07TwoRankShape.shape ⟨0, by decide⟩).bn = 1 := rfl
      have hK2 : (t07TwoRankShape.shape ⟨0, by decide⟩).K = 2 := rfl
      rw [hbn] at hchi
      rw [hK2] at hk
      have hc0 : c = 0 := by omega
      subst hc0
      change (init.cell ⟨.global 0, "B", 0 * 2 + k⟩).readAs .fp16 = some (some (bInOf fixtureBTensor 0 0 k))
      interval_cases k <;> rfl
  have hSliceCovers : ∀ r, (t07TwoRankShape.shape ⟨0, by decide⟩).offM 1 ≤ r →
      r < (t07TwoRankShape.shape ⟨0, by decide⟩).offM 1 + t07TwoRankShape.bm →
      r < t07TwoRankShape.M → r / t07TwoRankShape.rows = 1 := by
    intro r hlo hhi hM
    rw [hOffM] at hlo hhi
    simp [t07TwoRankShape, t07SymShape, GlobalShape.M, GlobalShape.w] at hlo hhi hM ⊢
    omega
  have hDiff : gemmSum (aBad ((t07TwoRankShape.shape ⟨0, by decide⟩).offM 1))
      (bInOf fixtureBTensor 0 ((t07TwoRankShape.shape ⟨0, by decide⟩).offN 1)) t07TwoRankShape.K ≠
      gemmSum (fun k => aInOf fixtureATensor 1 ((t07TwoRankShape.shape ⟨0, by decide⟩).offM 1 % t07TwoRankShape.rows) k)
      (bInOf fixtureBTensor 0 ((t07TwoRankShape.shape ⟨0, by decide⟩).offN 1)) t07TwoRankShape.K := by
    rw [hOffM, hOffN]
    unfold gemmSum
    simp [t07TwoRankShape, t07SymShape, Finset.sum_range_succ, aBad, aInOf, bInOf,
      fixtureATensor, fixtureBTensor, fixtureA, fixtureB]
    norm_num
  obtain ⟨hRace, hNotDRF, hNotSafe⟩ :=
    t07_skipWait_dataRace t07TwoRankShape canonicalWriter hInit
      ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide) (by decide) pid1 aBad hBacked hSliceCovers hDiff
  obtain ⟨schedB, fB, runB, doneB, hCellB⟩ :=
    t07TwoRankShape.t07_skipWait_fails canonicalWriter hInit ⟨0, by decide⟩ pid1 aBad hBacked
  rw [hOffM, hOffN, t07SymShape_cCell_eq_cAddr] at hCellB
  have hCell660 : fB.mem.cell (cAddr 0 1) = MemCell.of .fp16 (some 660) := by
    rw [hCellB]
    have hsum : gemmSum (aBad 1) (bInOf fixtureBTensor 0 0) t07TwoRankShape.K = 660 := by
      unfold gemmSum
      simp [t07TwoRankShape, t07SymShape, Finset.sum_range_succ, aBad, bInOf,
        fixtureBTensor, fixtureB]
      norm_num
    rw [hsum]
  have hRes43 : fp16Result fixtureATensor fixtureBTensor 0 1 = MemCell.of .fp16 (some 43) := by
    unfold fp16Result
    rw [fixture_matches_allGatherGemm 0 1]
    simp [fixtureExpected]
  have hNotDE : ¬ DistEquiv lT07Bad lTSGood init (observeRankC 0 0) := by
    intro hDE
    have hCO : CompleteOutput lT07Bad init (observeRankC 0 0) (observeRankC 0 0 fB.mem.cell) :=
      ⟨schedB, fB, runB, doneB, rfl⟩
    obtain ⟨schedS, fS, runS, doneS, hObs⟩ := (hDE _).mp hCO
    have hS43 : fS.mem.cell (cAddr 0 1) = MemCell.of .fp16 (some 43) :=
      ((tsAgFP16_correct 0 (by decide) fixtureATensor fixtureBTensor 0).1.2 schedS fS runS doneS 1).trans hRes43
    have hAt := congrFun hObs ⟨1, by decide⟩
    simp only [observeRankC, rankCAddrs_get] at hAt
    change fS.mem.cell (cAddr 0 1) = fB.mem.cell (cAddr 0 1) at hAt
    rw [hS43, hCell660] at hAt
    have hfp := congrArg decodeAGCell hAt
    simp only [decodeAGCell_fp16, Option.some.injEq] at hfp
    norm_num at hfp
  have hNotCFE : ¬ DistCrossFrontendEquiv (tritonDistT07Projection 0 (by decide))
      (tileScaleAGProjection 0 (by decide))
      ⟨0, some pid1⟩ ⟨fixtureATensor, fixtureBTensor, 0, Bool.false⟩ init := by
    rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
    cases hl₁; cases hl₂
    exact hNotDE hde
  exact ⟨⟨hSafeT, hSafeS, hEquivGood, hCFEGood⟩,
    hRace, hNotDRF, hNotSafe, ⟨schedB, fB, runB, doneB, hCell660, hRes43⟩, hNotDE, hNotCFE⟩

/-- **Negative Control 3 (Safe/DRF wrong-payload TileScale on `sharedAGInit n hn (constA3 n) (constB1 n)`):**
On the exact same initial state where the unmodified pair PASSES both `DistEquiv` and
`DistCrossFrontendEquiv`, swapping TileScale's payload specification from `constA3 n` to
`constA4 n` (a completely `Safe` and `Completes` launch!) produces `8 ≠ 6` at `cAddr r.val (r + 1).val`
and refutes BOTH raw `DistEquiv` and `DistCrossFrontendEquiv`. -/
theorem tileScale_wrongPayload_breaks_equiv_same_state (n : Nat) (hn : n + 2 ≤ 2 ^ 15)
    (r : Fin (n + 2)) :
    let a3 := constA3 n
    let a4 := constA4 n
    let b1 := constB1 n
    let init := sharedAGInit n hn a3 b1
    let lT07 := (t07SymShape n hn).t07Launch canonicalWriter
    let lTSGood := tsAgFP16Launch n hn a3 b1 r
    let lTSWrong := tsAgFP16Launch n hn a4 b1 r
    -- Unmodified pair PASSES on the exact same `init`:
    (Safe lT07 init ∧ Safe lTSGood init ∧
      DistEquiv lT07 lTSGood init (observeRankC n r) ∧
      DistCrossFrontendEquiv (tritonDistT07Projection n hn) (tileScaleAGProjection n hn)
        ⟨r, none⟩ ⟨a3, b1, r, Bool.false⟩ init) ∧
    -- Perturbed TileScale is STILL `Safe` and `Completes` on `init`, yet FAILS equivalence:
    Safe lTSWrong init ∧
    Completes lTSWrong init ∧
    ¬ DistEquiv lT07 lTSWrong init (observeRankC n r) ∧
    ¬ DistCrossFrontendEquiv (tritonDistT07Projection n hn) (tileScaleAGProjection n hn)
        ⟨r, none⟩ ⟨a4, b1, r, Bool.false⟩ init := by
  intro a3 a4 b1 init lT07 lTSGood lTSWrong
  obtain ⟨hSafeT, hSafeS, _, _, hEquivGood, _⟩ := t07_tileScale_agGemm_distEquiv n hn a3 b1 r
  have hCFEGood := t07_tileScale_agGemm_distCrossFrontendEquiv n hn a3 b1 r
  have hValWrong : (tsAgFP16Layout n hn a4 b1 r).Valid env init := by
    have hV := tsAgFP16_protocol_valid n hn a4 b1 r
    exact {
      canonicalWrites := hV.canonicalWrites
      producersNodup := hV.producersNodup
      different := hV.different
      chunkPublisher := hV.chunkPublisher
      dims := hV.dims
      waitCondition := hV.waitCondition
      modeAtomic := hV.modeAtomic
      modePairs := hV.modePairs
      fresh := hV.fresh
      separate := hV.separate
      outputVisible := hV.outputVisible
      initial := by
        intro c hc
        obtain ⟨q, _, rfl⟩ := (tsAgFP16_mem_chunk hn a4 b1 r c).mp hc
        simp [tsAgFP16Chunk, init, sharedAGInit, sigAddr, r.isLt]
      shared := hV.shared
      localCells := hV.localCells }
  obtain ⟨hSafeW, hCompW, hPostW⟩ := (tsAgFP16Layout n hn a4 b1 r).eager_correct env init hValWrong
  have hNotDE : ¬ DistEquiv lT07 lTSWrong init (observeRankC n r) := by
    intro hDE
    obtain ⟨sW, fW, rW, cW, _⟩ := hCompW
    have hCO : CompleteOutput lTSWrong init (observeRankC n r) (observeRankC n r fW.mem.cell) :=
      ⟨sW, fW, rW, cW, rfl⟩
    obtain ⟨sT, fT, rT, cT, hObs⟩ := (hDE _).mpr hCO
    let q : Fin (n + 2) := r + 1
    have hqne : q ≠ r := next_ne_sym r
    -- `fT` writes `6` at `cAddr r.val q.val`
    have hT07 := (VeriTile.Bench.T07.t07_implementsAll (t07SymShape n hn) canonicalWriter
      (sharedAGInit_t07InitData n hn a3 b1) (t07SymShape_noRelay n hn)).2
      sT fT rT cT ⟨r.val, by rw [t07SymShape_w]; exact r.isLt⟩
      q.val 0 (by rw [t07SymShape_M]; exact q.isLt) (t07SymShape n hn).posN
    rw [t07SymShape_cCell_eq_cAddr, allGatherGemm_t07SymShape hn a3 b1 r q] at hT07
    have hT6 : fT.mem.cell (cAddr r.val q.val) = MemCell.of .fp16 (some 6) := by
      rw [hT07, allGatherGemm_apply a3 b1 r q 0 0, Fin.sum_univ_two]
      norm_num [a3, b1, constA3, constB1]
    -- `fW` writes `8` at `cAddr r.val q.val` (from `a4`'s published payload `4` * `b1`'s `1` + `4 * 1`)
    have hW8 : fW.mem.cell (cAddr r.val q.val) = MemCell.of .fp16 (some 8) := by
      rw [hPostW sW fW rW cW]
      -- Direct evaluation on `applyAll` for `q = r + 1` (the remote row whose payload is `a4`):
      have hPubRemote (k : Fin 2) :
          (publishedState (tsAgFP16Layout n hn a4 b1 r).chunks init).cell (agAddr r.val q.val k.val) =
            MemCell.of .fp16 (some 4) := by
        have hc := (tsAgFP16_mem_chunk hn a4 b1 r _).mpr ⟨q, hqne, rfl⟩
        have hp : (agAddr r.val q.val k.val, (sharedAGInit n hn a4 b1).cell (agAddr q.val q.val k.val))
            ∈ (tsAgFP16Chunk n hn a4 b1 r q).payload := by fin_cases k <;> simp [tsAgFP16Chunk]
        exact (publishedState_payload hValWrong.fresh hc hp init).trans
          (by simpa [a4, constA4] using sharedAGInit_ag_source hn a4 b1 q k)
      have hPubB (k : Fin 2) :
          (publishedState (tsAgFP16Layout n hn a4 b1 r).chunks init).cell (bAddr r.val k.val) =
            MemCell.of .fp16 (some 1) := by
        have hOut := publishedState_frame_outside (hValWrong.separate _
          ((tsAgFP16_mem_chunk hn a4 b1 r _).mpr ⟨q, hqne, rfl⟩) (bAddr r.val k.val)
          (List.mem_append_right _ (by fin_cases k <;> simp [tsAgFP16Chunk]))) init
        rw [hOut]
        fin_cases k <;> simp [init, sharedAGInit, bAddr, r.isLt, b1, constB1]
      -- Auxiliary induction: `applyAll` preserves `agAddr r q k`, `bAddr r k`, and sets `cAddr r q = 8`
      have hStep : ∀ (cs : List MultiChunk) (s : DistState),
          (∀ c ∈ cs, c ∈ (tsAgFP16Layout n hn a4 b1 r).chunks) →
          (∀ k : Fin 2, s.cell (agAddr r.val q.val k.val) = MemCell.of .fp16 (some 4)) →
          (∀ k : Fin 2, s.cell (bAddr r.val k.val) = MemCell.of .fp16 (some 1)) →
          (cAddr r.val q.val ∈ cs.flatMap MultiChunk.outputs ∨
            s.cell (cAddr r.val q.val) = MemCell.of .fp16 (some 8)) →
          (applyAll cs s).cell (cAddr r.val q.val) = MemCell.of .fp16 (some 8) := by
        intro cs
        induction cs with
        | nil => intro s _ _ _ hcov; exact hcov.resolve_left (by simp)
        | cons c cs ih =>
          intro s hsub hAg hB hcov
          obtain ⟨t, _, rfl⟩ := (tsAgFP16_mem_chunk hn a4 b1 r c).mp (hsub c (List.mem_cons_self ..))
          apply ih (applyCanonical (tsAgFP16Chunk n hn a4 b1 r t) s)
            (fun d hd => hsub d (List.mem_cons_of_mem _ hd))
          · intro k; rw [applyCanonical_frame (by simp [tsAgFP16_out_iff, agAddr, cAddr])]; exact hAg k
          · intro k; rw [applyCanonical_frame (by simp [tsAgFP16_out_iff, bAddr, cAddr])]; exact hB k
          · by_cases hit : cAddr r.val q.val ∈ (tsAgFP16Chunk n hn a4 b1 r t).outputs
            · right
              have hqt : t = q := by
                rw [tsAgFP16_out_iff] at hit
                rcases hit with heq | ⟨_, heq⟩
                · exact (Fin.ext (congrArg Addr.offset heq)).symm
                · exfalso; exact hqne (Fin.ext (congrArg Addr.offset heq))
              subst hqt
              have nd : (tsAgFP16Chunk n hn a4 b1 r q).outputs.Nodup := by
                by_cases first : q = r + 1 <;> simp [tsAgFP16Chunk, first, cAddr, Fin.val_inj]
              have cell := applyCanonical_mem nd ⟨0, by simp [tsAgFP16Chunk]⟩ s
              refine cell.trans ?_
              have hAg0 : s.cell (agAddr r.val q.val 0) = MemCell.of .fp16 (some 4) := hAg 0
              have hAg1 : s.cell (agAddr r.val q.val 1) = MemCell.of .fp16 (some 4) := hAg 1
              have hB0 : s.cell (bAddr r.val 0) = MemCell.of .fp16 (some 1) := hB 0
              have hB1 : s.cell (bAddr r.val 1) = MemCell.of .fp16 (some 1) := hB 1
              simp only [tsAgFP16Chunk, List.map_cons, List.map_nil, multiplyFP16, ↓reduceIte,
                hAg0, hAg1, hB0, hB1]
              change MemCell.of .fp16 (some (4 * 1 + 4 * 1)) = _
              norm_num
            · rw [applyCanonical_frame hit]
              simpa only [List.flatMap_cons, List.mem_append, hit, false_or] using hcov
      apply hStep _ _ (fun _ h => h) hPubRemote hPubB
      left
      exact List.mem_flatMap.mpr ⟨_, (tsAgFP16_mem_chunk hn a4 b1 r _).mpr ⟨q, hqne, rfl⟩,
        (tsAgFP16_out_iff hn a4 b1 r q _).mpr (.inl rfl)⟩
    have hIdx : q.val < (rankCAddrs n r).length := by simp [rankCAddrs]
    have hAt := congrFun hObs ⟨q.val, hIdx⟩
    simp only [observeRankC, rankCAddrs_get] at hAt
    change fT.mem.cell (cAddr r.val q.val) = fW.mem.cell (cAddr r.val q.val) at hAt
    rw [hT6, hW8] at hAt
    have hfp := congrArg decodeAGCell hAt
    simp only [decodeAGCell_fp16, Option.some.injEq] at hfp
    norm_num at hfp
  have hNotCFE : ¬ DistCrossFrontendEquiv (tritonDistT07Projection n hn)
      (tileScaleAGProjection n hn) ⟨r, none⟩ ⟨a4, b1, r, Bool.false⟩ init := by
    rintro ⟨l₁, l₂, hl₁, hl₂, _, _, _, hde⟩
    cases hl₁; cases hl₂
    exact hNotDE hde
  exact ⟨⟨hSafeT, hSafeS, hEquivGood, hCFEGood⟩, hSafeW, hCompW, hNotDE, hNotCFE⟩

/-- **Negative Control 4 (Unmodified K-S.2 / K-S.3 negatives paired with unmodified positive on
`twoRankInit` and arbitrary-shape `crossing_fails`):**
On `twoRankInit`, unmodified `agGemmLaunch fixedVariant` is `Safe` and matches T07 (`C[0][1] = 43`),
while single-change mutations (`droppedWaitVariant` outputting `1188 ≠ 43`, `origHostSignalVariant`
`¬ DRF`, `relaxedSignalVariant` `¬ DRF`, `nonSymmetricVariant` `Fault`) fail; and on straddling
tiles (`R = 2, m = 129, block = 128`), `Proof.crossing_fails` yields `99 ≠ 3`. -/
theorem tileScale_unmodified_negatives_discriminating :
    -- Positive unmodified passes on `twoRankInit` / `agInit`:
    (Safe (agGemmLaunch fixedVariant) twoRankInit ∧
      Safe (agGemmLaunch fixedVariant) agInit) ∧
    -- Unmodified K-S.2 / K-S.3 single-change negatives fail on that exact state:
    (∃ sched f, Run (agGemmLaunch droppedWaitVariant) ((agGemmLaunch droppedWaitVariant).initial twoRankInit)
      sched f ∧ Complete f ∧ f.mem.cell (cAddr 0 1) = .of .nat 1188 ∧ ¬ correctOutput f) ∧
    ¬ DRF (agGemmLaunch origHostSignalVariant) agInit ∧
    ¬ DRF (agGemmLaunch relaxedSignalVariant) agInit ∧
    (∃ sched f, Run (agGemmLaunch nonSymmetricVariant) ((agGemmLaunch nonSymmetricVariant).initial agInit)
      sched f ∧ Fault (agGemmLaunch nonSymmetricVariant) f) ∧
    -- Arbitrary-shape straddling-tile negative:
    (overlap (R := 2) (m := 129) (K := 1) (N := 1)
      ⟨fun _ _ _ _ => 1, fun _ _ => 2, fun _ _ _ _ => 3,
       fun r row _ _ => if r = 0 ∧ row.val / 128 = 1 then 0 else 4⟩
      (fun _ _ => 3) (fun _ _ => 1) (fun _ _ => 99) 0 (129, 0, PUnit.unit) = 99 ∧
     VeriTile.Dist.allGatherGemm (m := 129) (K := 1) (N := 1) (numRanks := 2)
      (fun _ _ => 3) (fun _ _ => 1) 0 (129, 0, PUnit.unit) = 3) :=
  ⟨⟨twoRank_correct.2.1.1, fixed_correct.1.1⟩,
   early_gemm_fails.1,
   neg_origHostSignal_dataRace,
   neg_relaxedSignal_dataRace,
   neg_nonSymmetric_fault,
   ⟨crossing_fails.2.2.1, crossing_fails.2.2.2⟩⟩

/-! ## 7. Axiom and trust-assumption pins -/

#axiomsClean tsAgFP16_correct
/--
info: Trust assumptions used by tsAgFP16_correct:
  none
-/
#guard_msgs in
#print_trust_assumptions tsAgFP16_correct

#axiomsClean t07_tileScale_agGemm_distEquiv
/--
info: Trust assumptions used by t07_tileScale_agGemm_distEquiv:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_tileScale_agGemm_distEquiv

#axiomsClean t07_tileScale_agGemm_distCrossFrontendEquiv
/--
info: Trust assumptions used by t07_tileScale_agGemm_distCrossFrontendEquiv:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_tileScale_agGemm_distCrossFrontendEquiv

#axiomsClean t07_unmodified_agrees_with_tileScale_twoRank
/--
info: Trust assumptions used by t07_unmodified_agrees_with_tileScale_twoRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_unmodified_agrees_with_tileScale_twoRank

#axiomsClean t07_unmodified_agrees_with_tileScale_symbolic
/--
info: Trust assumptions used by t07_unmodified_agrees_with_tileScale_symbolic:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_unmodified_agrees_with_tileScale_symbolic

#axiomsClean t07_unmodified_agrees_with_tileScale_arbitrary_shape
/--
info: Trust assumptions used by t07_unmodified_agrees_with_tileScale_arbitrary_shape:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_unmodified_agrees_with_tileScale_arbitrary_shape

#axiomsClean tileScale_dropWait_breaks_equiv_same_state
/--
info: Trust assumptions used by tileScale_dropWait_breaks_equiv_same_state:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions tileScale_dropWait_breaks_equiv_same_state

#axiomsClean t07_dropWait_breaks_equiv_same_state
/--
info: Trust assumptions used by t07_dropWait_breaks_equiv_same_state:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_dropWait_breaks_equiv_same_state

#axiomsClean tileScale_wrongPayload_breaks_equiv_same_state
/--
info: Trust assumptions used by tileScale_wrongPayload_breaks_equiv_same_state:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions tileScale_wrongPayload_breaks_equiv_same_state

#axiomsClean tileScale_unmodified_negatives_discriminating
/--
info: Trust assumptions used by tileScale_unmodified_negatives_discriminating:
  none
-/
#guard_msgs in
#print_trust_assumptions tileScale_unmodified_negatives_discriminating

end
end VeriTile.Bench.Equiv.Overlap.AllGatherGemm
