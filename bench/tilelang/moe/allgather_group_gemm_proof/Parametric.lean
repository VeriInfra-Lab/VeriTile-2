import bench.dist.moe.allgather_group_gemm.Contract
import bench.tilelang.moe.allgather_group_gemm_proof.Correct
import VeriTile.Dist.Judgment
import VeriTile.Dist.Protocol.Core
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Tactic.FinCases

/-! # Symbolic TileScale D6 Allgather + Grouped GEMM Proof (Part of #2601)

Signed FrozenStatements data rows 453–462 (#2601, owner list 78 item 5b, 2026-12-24) are the ten declarations
whose docstrings say "Signed"; every other declaration here is UNSIGNED.
This file adds new symbolic declarations only; no existing signed or
frozen declaration in `Kernels.lean`, `Correct.lean`, `Equiv.lean`, or
`bench/dist/moe/allgather_group_gemm/` is modified.

## What is parametric
- Rank count `W : Nat` (`0 < W`, with negative controls proved for all `2 ≤ W`).
- Local rows per rank `rows : Nat` (`0 < rows`), hidden dimension `K : Nat` (`0 < K`),
  output columns `N : Nat` (`0 < N`), expert count `E : Nat` (`0 < E`), and
  top-k fanout `topk : Nat` (`0 < topk`, defaulting to `1`).
- Routing map `expertOf : Nat → Nat` (`∀ t < W * rows * topk, expertOf t < E`).
- Arbitrary exact-real input rows `X` and per-rank expert weights `W` stored in
  `MemCell.of .fp16 (some x)` cells, arbitrary `CellWrites`, and arbitrary initial
  distributed state `init` with cleared `"Ready"` flags (`FreshFlags p.W init`).

## S4 model structure (`parametricLaunch`)
Each rank `r : Fin p.W` runs one CTA agent `actor r = .cta ⟨r.val, [0]⟩`:
1. **Gather (`put_block`):** for every destination `d : Fin p.W` (both local copy `d = r`
   and remote peer puts `d ≠ r`) and cell `idx < rows * K`, loads `X[r, idx]` and stores
   to symmetric `"G"` on rank `d` at offset `r * (rows * K) + idx` via plain S4 accesses.
2. **System release (`T.st Ready[r] = 1, scope="sys", sem="release", dst_pe=q`):** for
   every peer `q ≠ r`, emits a singleton S4 `.access .store` to `Ready[q, r]` with
   `.atomic cfg.flagScope cfg.signalOrder`.
3. **System acquire (`T.wait_eq Ready[q] == 1, scope="sys", semantics="acquire"`):** unless
   `cfg.dropWait = true`, waits on `Ready[r, q] == 1` for every peer `q ≠ r` via a
   singleton S4 `.wait` with `.atomic cfg.flagScope cfg.waitOrder`.
4. **Grouped GEMM (`multiply`):** executes a local `Segment` (`multiplySeg`) reading
   local `"G"` and rank-local `"W"` according to `expertOf`, writing exact-real grouped
   GEMM outputs into local `"Y"` matching `MoeAGGroupGemm.expected`.

## Fixed in this model / scope disclosure
- **No TileScale source program exists for `W > 2`:** the quoted TileScale source
  (`bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py` in `Kernels.lean`)
  hard-codes two ranks (`dst_pe = 1 - rank`, `Ready[1 - rank]`, `T.Parallel(2)`). At `W = 2`,
  `parametric_fixture2_matches_kernels_launch` proves that every complete run of
  `parametricLaunch fixture2Params repairedCfg stdCells` and every complete run of
  `Kernels.launch true false` (`Correct.launch_correct`) produce the same numerical `Y`
  (`7, 10, 12, 19`) and exact `Ready` (`1, 1`) observations on the matching fixture inputs.
- **No proved link to pinned TileScale source / `#1606`:** `parametricLaunch` is a
  hand-written S4 transcription generalizing `bench/tilelang/moe/allgather_group_gemm/Kernels.lean`;
  no automated TileScale-to-S4 lowering theorem links it to `allgather_group_gemm.py`.
- **Single-node peer-visible memory (E-TS1, A8):** `reach := .global`; cross-GPU
  system-scope atomics require platform support A8.
- **CTA-level abstraction (A5(a)):** one CTA per rank (`actor r`); intra-CTA thread
  interleavings around `T.sync_threads()` are not modeled.
- **Carrier change (`int32` → exact real in `.fp16` cells):** the TileScale source
  (`allgather_group_gemm.py:7–9`) uses `int32` tensors (and `Kernels.lean:71, 85` uses `.nat`
  cells); `Parametric.lean` stores and reads `MemCell.of .fp16 (some x)` with exact `ℝ` sums
  so that cross-frontend equivalence with Triton-distributed `MoeAGGroupGemm.expected`
  type-checks. `int32` overflow and wrap are not modelled on the TileScale side.
- **Single-call scope:** starts from `FreshFlags p.W init` (`Ready = 0`); repeated-launch
  flag reuse is outside this model.
- **Zero `CountingEdge`s:** DRF uses pure CUDA system-scope release/acquire `ReadsFrom` +
  `SyncEdge.hb_of_readsFrom` and program order. -/

namespace VeriTile.Bench.TileScale.GroupGemm.Parametric

open VeriTile VeriTile.Dist VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName BlockState gemmSum)
open VeriTile.Bench.MoeAGGroupGemm
open scoped BigOperators

private theorem run_trans {P : Type} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (h₁ : Run l s cs₁ t) (h₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction h₁ with
  | nil _ => exact h₂
  | cons st _ ih => exact .cons st (ih h₂)

/-! ## 1. Symbolic parameters, configuration, and addresses -/

/-- UNSIGNED. Symbolic geometry and routing parameters for TileScale D6 allgather + grouped GEMM. -/
structure Params where
  W : Nat
  rows : Nat
  K : Nat
  N : Nat
  E : Nat
  topk : Nat := 1
  posW : 0 < W
  posRows : 0 < rows
  posK : 0 < K
  posN : 0 < N
  posE : 0 < E
  posTopk : 0 < topk
  expertOf : Nat → Nat
  expertOf_lt : ∀ t < W * rows * topk, expertOf t < E

namespace Params

/-- Total gathered token-expert slots `M = W * rows * topk`. -/
def M (p : Params) : Nat := p.W * p.rows * p.topk

/-- Number of elements per rank's input shard `rows * K`. -/
def shardLen (p : Params) : Nat := p.rows * p.K

theorem posShardLen (p : Params) : 0 < p.shardLen :=
  Nat.mul_pos p.posRows p.posK

theorem posM (p : Params) : 0 < p.M :=
  Nat.mul_pos (Nat.mul_pos p.posW p.posRows) p.posTopk

/-- Convert `Params` plus K-tile size `bk` into D6 consumer `MoeAGGroupGemm.Shape`. -/
def toShape (p : Params) (bk : Nat) (posBk : 0 < bk) : Shape where
  w := p.W
  rows := p.rows
  K := p.K
  topk := p.topk
  bk := bk
  posTopk := p.posTopk
  posBk := posBk

theorem toShape_M (p : Params) (bk : Nat) (posBk : 0 < bk) :
    (p.toShape bk posBk).M = p.M := rfl

end Params

/-- UNSIGNED. Synchronization and symmetric-heap switches for positive and negative controls. -/
structure LaunchCfg where
  dropWait : Bool := false
  signalOrder : MemOrder := .release
  waitOrder : MemOrder := .acquire
  flagScope : Scope := .sys
  symmHeap : Bool := true
  deriving DecidableEq, Repr

/-- UNSIGNED. The repaired TileScale D6 configuration (`sys` release/acquire, symmetric heap). -/
def repairedCfg : LaunchCfg := {}

/-- Rank `r`'s CTA agent. -/
def actor (r : Nat) : Agent := .cta ⟨r, [0]⟩

theorem actor_inj {r₁ r₂ : Nat} (h : actor r₁ = actor r₂) : r₁ = r₂ := by
  simp only [actor, Agent.cta.injEq, Cta.mk.injEq] at h
  exact h.1

theorem actor_rankOf (r : Nat) : (actor r).rankOf = r := rfl

def xAddr (r idx : Nat) : Addr := ⟨.global r, "X", idx⟩
def gAddr (r idx : Nat) : Addr := ⟨.global r, "G", idx⟩
def readyAddr (r peer : Nat) : Addr := ⟨.global r, "Ready", peer⟩
def wAddr (r idx : Nat) : Addr := ⟨.global r, "W", idx⟩
def yAddr (r idx : Nat) : Addr := ⟨.global r, "Y", idx⟩

/-- Symmetric heap membership for `parametricLaunch`. `"G"` and `"Ready"` are symmetric when
`symmHeap = true`; `"X"`, `"W"`, and `"Y"` are rank-local. -/
def isSymm (symmHeap : Bool) (reg : RegionName) : Bool :=
  symmHeap && (reg == "G" || reg == "Ready")

/-- Exact-real extraction from an FP16-tagged `MemCell` (matching `MoeAGGroupGemm.Consumer.memVal`). -/
noncomputable def cellReal (c : MemCell) : ℝ :=
  match c.readAs .fp16 with
  | some (some x) => x
  | _ => 0

@[simp] theorem cellReal_of_fp16 (x : ℝ) : cellReal (MemCell.of .fp16 (some x)) = x := rfl

/-- Input shard tensor read from `"X"` in `σ`, matching `MoeAGGroupGemm.RankTensor`. -/
noncomputable def xTensor (p : Params) (σ : DistState) :
    RankTensor p.W (Fin p.rows × Fin p.K) :=
  fun r ik => cellReal (σ.cell (xAddr r.val (ik.1.val * p.K + ik.2.val)))

/-- Per-rank expert weight table read from `"W"` on rank `r` in `σ`. -/
noncomputable def wTensor (p : Params) (σ : DistState) (r : Fin p.W) :
    Nat → Nat → Nat → ℝ :=
  fun e k n => cellReal (σ.cell (wAddr r.val (e * p.K * p.N + k * p.N + n)))

/-- Exact-real grouped GEMM dot product read from rank `r`'s local `"G"` and `"W"` buffers. -/
noncomputable def dotVal (p : Params) (σ : DistState) (r t n : Nat) : ℝ :=
  ∑ k ∈ Finset.range p.K,
    cellReal (σ.cell (gAddr r ((t / p.topk) * p.K + k))) *
    cellReal (σ.cell (wAddr r (p.expertOf t * p.K * p.N + k * p.N + n)))

/-- Exact-real specification value on rank `r`, slot `t`, column `n`, matching
`MoeAGGroupGemm.expected`. -/
noncomputable def expectedVal (p : Params) (init : DistState) (r : Fin p.W)
    (t : Fin p.M) (n : Nat) : ℝ :=
  ∑ k ∈ Finset.range p.K,
    cellReal (init.cell (xAddr ((t.val / p.topk) / p.rows)
      (((t.val / p.topk) % p.rows) * p.K + k))) *
    wTensor p init r (p.expertOf t.val) k n

/-- `expectedVal` agrees identically with signed `MoeAGGroupGemm.expected` for any K-tile `bk > 0`. -/
theorem expectedVal_eq_expected (p : Params) (init : DistState) (bk : Nat) (posBk : 0 < bk)
    (r : Fin p.W) (t : Fin p.M) (n : Nat) :
    expectedVal p init r t n =
      MoeAGGroupGemm.expected (p.toShape bk posBk) (xTensor p init) r
        (wTensor p init r) p.expertOf t n := by
  unfold expectedVal MoeAGGroupGemm.expected gemmSum
  apply Finset.sum_congr rfl
  intro k hk
  have hk' : k < p.K := Finset.mem_range.mp hk
  have hrowLt : t.val / p.topk < p.W * p.rows :=
    (Nat.div_lt_iff_lt_mul p.posTopk).mpr t.isLt
  have hrLt : (t.val / p.topk) / p.rows < p.W :=
    (Nat.div_lt_iff_lt_mul p.posRows).mpr hrowLt
  have hiLt : (t.val / p.topk) % p.rows < p.rows :=
    Nat.mod_lt _ p.posRows
  simp only [Params.toShape, dif_pos hk', allGather, Shape.tokenRow, xTensor, Fin.divNat, Fin.modNat]

/-- Fresh-flags precondition: every cross-rank `"Ready"` word starts at `0`. -/
def FreshFlags (W : Nat) (init : DistState) : Prop :=
  ∀ d s : Fin W, d ≠ s → init.cell (readyAddr d.val s.val) = .of .nat 0

/-- Standard `CellWrites` backed by `DistState.putCell`. -/
def stdCells : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-! ## 2. Peer iteration helper and local grouped-GEMM segment -/

/-- Next peer index `≥ q` distinct from `r`. -/
def nextPeer (r q : Nat) : Nat := if q = r then q + 1 else q

theorem nextPeer_ne (r q : Nat) : nextPeer r q ≠ r := by
  unfold nextPeer; split <;> omega

theorem le_nextPeer (r q : Nat) : q ≤ nextPeer r q := by
  unfold nextPeer; split <;> omega

theorem lt_nextPeer_succ (r q : Nat) : q < nextPeer r (q + 1) := by
  unfold nextPeer; split <;> omega

theorem lt_nextPeer_iff {r q p : Nat} (hp : p ≠ r) :
    p < nextPeer r q ↔ p < q := by
  unfold nextPeer
  split
  · omega
  · rfl

theorem lt_nextPeer_succ_iff {r q p : Nat} (hp : p ≠ r) :
    p < nextPeer r (q + 1) ↔ p ≤ q := by
  rw [lt_nextPeer_iff hp]
  omega

/-- Read footprint of `multiplySeg p r`: rank `r`'s gathered `"G"` and local `"W"`. -/
def multiplyReads (p : Params) (r : Nat) : Set Addr :=
  {q | q.space = .global r ∧
    ((q.region = "G" ∧ q.offset < p.W * p.shardLen) ∨
     (q.region = "W" ∧ q.offset < p.E * p.K * p.N))}

/-- Write footprint of `multiplySeg p r`: rank `r`'s local `"Y"`. -/
def multiplyWrites (p : Params) (r : Nat) : Set Addr :=
  {q | q.space = .global r ∧ q.region = "Y" ∧ q.offset < p.M * p.N}

private theorem plain_home_Y (r : Nat) :
    ViewName.ofSpace (actor r) (.global r) "Y" = "Y" :=
  ViewName.plain_home (actor r) "Y" (by decide)

private theorem address_Y (r o : Nat) :
    ViewName.address (actor r) "Y" o = yAddr r o := by
  have hv := ViewName.visible_global (actor r) r "Y" o
  have h := ViewName.address_name (actor r) (yAddr r o) hv
  simpa [ViewName.name, yAddr, plain_home_Y] using h

private theorem name_eq_Y_iff (r : Nat) (q : Addr) (hv : ViewName.Visible (actor r) q) :
    ViewName.name (actor r) q hv = "Y" ↔ q.space = .global r ∧ q.region = "Y" := by
  constructor
  · intro h
    have ha := ViewName.address_name (actor r) q hv
    rw [h, address_Y] at ha
    rw [← ha]
    exact ⟨rfl, rfl⟩
  · rintro ⟨hsp, hrg⟩
    rcases q with ⟨sp, rg, o⟩
    simp only at hsp hrg
    subst hsp hrg
    exact plain_home_Y r

/-- Local `BlockState` produced by `multiplySeg p r` on `σ`. -/
noncomputable def multiplyBlock (p : Params) (r : Nat) (σ : DistState) : BlockState :=
  let b0 := σ.block r [0]
  { b0 with
    mem := fun reg off =>
      if reg = "Y" ∧ off < p.M * p.N then
        MemCell.of .fp16 (some (dotVal p σ r (off / p.N) (off % p.N)))
      else b0.mem reg off }

/-- Local grouped-GEMM segment for rank `r`: reads `"G"` and `"W"` on rank `r`, writes exact-real
grouped GEMM outputs into `"Y"` on rank `r`. -/
noncomputable def multiplySeg (p : Params) (r : Nat) : Segment where
  agent := actor r
  reads := fun _ => multiplyReads p r
  writes := fun _ => multiplyWrites p r
  run := fun σ => some (σ.setBlock r [0] (multiplyBlock p r σ))

private theorem cell_multiplyBlock_Y (p : Params) (r : Nat) (σ : DistState) {off : Nat}
    (hoff : off < p.M * p.N) :
    (σ.setBlock r [0] (multiplyBlock p r σ)).cell (yAddr r off) =
      MemCell.of .fp16 (some (dotVal p σ r (off / p.N) (off % p.N))) := by
  have hv := ViewName.visible_global (actor r) r "Y" off
  rw [DistState.cell_setBlock_of_visible σ ⟨r, [0]⟩ (multiplyBlock p r σ) (yAddr r off) hv]
  have hn : ViewName.name (actor r) (yAddr r off) hv = "Y" :=
    (name_eq_Y_iff r (yAddr r off) hv).mpr ⟨rfl, rfl⟩
  change (multiplyBlock p r σ).mem (ViewName.name (actor r) (yAddr r off) hv) off = _
  rw [hn]
  simp only [multiplyBlock, hoff, and_self, ↓reduceIte]

private theorem cell_multiplyBlock_other (p : Params) (r : Nat) (σ : DistState) {q : Addr}
    (hq : q ∉ multiplyWrites p r) :
    (σ.setBlock r [0] (multiplyBlock p r σ)).cell q = σ.cell q := by
  by_cases hv : ViewName.Visible (actor r) q
  · rw [DistState.cell_setBlock_of_visible σ ⟨r, [0]⟩ (multiplyBlock p r σ) q hv]
    have hnot : ¬ (ViewName.name (actor r) q hv = "Y" ∧ q.offset < p.M * p.N) := by
      rintro ⟨hn, hoff⟩
      obtain ⟨hsp, hrg⟩ := (name_eq_Y_iff r q hv).mp hn
      exact hq ⟨hsp, hrg, hoff⟩
    change (multiplyBlock p r σ).mem (ViewName.name (actor r) q hv) q.offset = σ.cell q
    unfold multiplyBlock
    dsimp only
    rw [if_neg hnot]
    exact DistState.subView_mem_visible σ (c := ⟨r, [0]⟩) rfl q hv
  · exact DistState.cell_setSubView_of_not_visible σ (actor r) (multiplyBlock p r σ) q hv

private theorem dotVal_congr {p : Params} {r : Nat} {σ₁ σ₂ : DistState}
    (hag : DistState.AgreesOn (multiplyReads p r) σ₁ σ₂)
    {t n : Nat} (ht : t < p.M) (hn : n < p.N) :
    dotVal p σ₁ r t n = dotVal p σ₂ r t n := by
  unfold dotVal
  apply Finset.sum_congr rfl
  intro k hk
  have hk' : k < p.K := Finset.mem_range.mp hk
  have hrowLt : t / p.topk < p.W * p.rows :=
    (Nat.div_lt_iff_lt_mul p.posTopk).mpr ht
  have hgLt : (t / p.topk) * p.K + k < p.W * p.shardLen := by
    unfold Params.shardLen
    have h1 : (t / p.topk + 1) * p.K ≤ (p.W * p.rows) * p.K :=
      Nat.mul_le_mul_right p.K hrowLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    rw [← Nat.mul_assoc]
    omega
  have hgMem : gAddr r ((t / p.topk) * p.K + k) ∈ multiplyReads p r :=
    ⟨rfl, Or.inl ⟨rfl, hgLt⟩⟩
  have heLt : p.expertOf t < p.E := p.expertOf_lt t ht
  have hwLt : p.expertOf t * p.K * p.N + k * p.N + n < p.E * p.K * p.N := by
    have h1 : (p.expertOf t * p.K + k + 1) * p.N ≤ (p.E * p.K) * p.N := by
      apply Nat.mul_le_mul_right
      have h2 : (p.expertOf t + 1) * p.K ≤ p.E * p.K := Nat.mul_le_mul_right p.K heLt
      rw [Nat.add_mul, Nat.one_mul] at h2
      omega
    rw [Nat.add_mul, Nat.add_mul, Nat.one_mul] at h1
    omega
  have hwMem : wAddr r (p.expertOf t * p.K * p.N + k * p.N + n) ∈ multiplyReads p r :=
    ⟨rfl, Or.inr ⟨rfl, hwLt⟩⟩
  rw [hag _ hgMem, hag _ hwMem]

/-- `multiplySeg p r` satisfies S3.2 `Segment.FootprintSound`. -/
theorem multiplySeg_sound (p : Params) (r : Nat) : (multiplySeg p r).FootprintSound := by
  constructor
  · intro σ σ' hrun q hq
    cases hrun
    exact cell_multiplyBlock_other p r σ hq
  · intro σ σ' hrun
    cases hrun
    refine ⟨⟨multiplyBlock p r σ, rfl⟩, fun a hna _ => ?_⟩
    have hne : a ≠ actor r := fun heq => hna (heq ▸ withinSelf (actor r))
    exact DistState.sameLocal_setView_ne σ hne (multiplyBlock p r σ)
  · intro σ₁ σ₂ hag hloc
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    cases hrun
    refine ⟨σ₂.setBlock r [0] (multiplyBlock p r σ₂), rfl, ?_, ?_⟩
    · intro q hq
      rcases q with ⟨sp, rg, off⟩
      rcases hq with ⟨hsp, hrg, hoff⟩
      simp only at hsp hrg hoff
      subst hsp hrg
      have ht : off / p.N < p.M := (Nat.div_lt_iff_lt_mul p.posN).mpr hoff
      have hn : off % p.N < p.N := Nat.mod_lt _ p.posN
      change (σ₁.setBlock r [0] (multiplyBlock p r σ₁)).cell (yAddr r off) =
        (σ₂.setBlock r [0] (multiplyBlock p r σ₂)).cell (yAddr r off)
      rw [cell_multiplyBlock_Y p r σ₁ hoff, cell_multiplyBlock_Y p r σ₂ hoff,
        dotVal_congr hag ht hn]
    · unfold DistState.SameLocal DistState.view at hloc ⊢
      simp only [multiplySeg, actor] at hloc ⊢
      rw [DistState.block_setBlock, DistState.block_setBlock]
      have hregs : (σ₁.block r [0]).regs = (σ₂.block r [0]).regs := by
        simpa using congrArg BlockState.regs hloc
      have hundef : (σ₁.context (.cta ⟨r, [0]⟩)).undef = (σ₂.context (.cta ⟨r, [0]⟩)).undef := by
        simpa using congrArg BlockState.undef hloc
      have hnp : (σ₁.context (.cta ⟨r, [0]⟩)).numPids = (σ₂.context (.cta ⟨r, [0]⟩)).numPids := by
        simpa using congrArg BlockState.numPids hloc
      apply BlockState.ext
      · intros; rfl
      · intros; simp [multiplyBlock, hregs]
      · intros; rfl
      · intros; simp [hundef]
      · intros; simp [hnp]

private theorem idleSegment_sound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h _ _; cases h; rfl
  · intro s s' h; cases h; exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ hloc
    refine ⟨rfl, rfl, fun u h => ?_⟩
    cases h; exact ⟨t, rfl, fun _ hp => False.elim hp, hloc⟩

/-! ## 3. Symbolic S4 Launch (`parametricLaunch`) -/

/-- Program counter of each rank CTA `actor r` in `parametricLaunch`. -/
inductive PC where
  | putLoad (r d idx : Nat)
  | putStore (r d idx : Nat) (val : MemCell)
  | releasePeer (r q : Nat)
  | waitPeer (r q : Nat)
  | multiply (r : Nat)

/-- Transition after `putStore r d idx val`. -/
def nextAfterPut (p : Params) (r d idx : Nat) : PC :=
  if idx + 1 < p.shardLen then .putLoad r d (idx + 1)
  else if d + 1 < p.W then .putLoad r (d + 1) 0
  else if nextPeer r 0 < p.W then .releasePeer r (nextPeer r 0)
  else .multiply r

/-- Transition after `releasePeer r q`. -/
def nextAfterRelease (p : Params) (cfg : LaunchCfg) (r q : Nat) : PC :=
  if nextPeer r (q + 1) < p.W then .releasePeer r (nextPeer r (q + 1))
  else if cfg.dropWait then .multiply r
  else if nextPeer r 0 < p.W then .waitPeer r (nextPeer r 0)
  else .multiply r

/-- Transition after `waitPeer r q`. -/
def nextAfterWait (p : Params) (r q : Nat) : PC :=
  if nextPeer r (q + 1) < p.W then .waitPeer r (nextPeer r (q + 1))
  else .multiply r

/-- Next-action function of agent `a` at program counter `pc`. -/
def nextOf (p : Params) (cfg : LaunchCfg) (a : Agent) : PC → Next PC
  | .putLoad r d idx =>
      .emitGroup ⟨a, .access .load (xAddr r idx) .plain, .noValue⟩ [] fun vs =>
        match vs with
        | [some v] => .putStore r d idx v
        | _ => .multiply r
  | .putStore r d idx val =>
      .emitGroup ⟨a, .access .store (gAddr d (r * p.shardLen + idx)) .plain, .store val⟩ []
        fun _ => nextAfterPut p r d idx
  | .releasePeer r q =>
      .emitGroup ⟨a, .access .store (readyAddr q r) (.atomic cfg.flagScope cfg.signalOrder),
        .store (.of .nat 1)⟩ [] fun _ => nextAfterRelease p cfg r q
  | .waitPeer r q =>
      .emitGroup ⟨a, .wait (.word (readyAddr r q)) .eq 1 (.atomic cfg.flagScope cfg.waitOrder),
        .noValue⟩ [] fun _ => nextAfterWait p r q
  | .multiply _ => .finish

/-- Segment of agent `a` at program counter `pc`. -/
noncomputable def segOf (p : Params) (a : Agent) : PC → Segment
  | .multiply r => if a = actor r then multiplySeg p r else idleSegment a
  | _ => idleSegment a

/-- Starting PC of agent `a`: `actor r` (`r < p.W`) starts at `putLoad r 0 0`. -/
def startPC (p : Params) (a : Agent) : Option PC :=
  match a with
  | .cta ⟨r, [0]⟩ => if r < p.W then some (.putLoad r 0 0) else none
  | _ => none

/-- UNSIGNED. Symbolic TileScale D6 allgather + grouped GEMM S4 `Launch`. -/
noncomputable def parametricLaunch (p : Params) (cfg : LaunchCfg) (w : CellWrites) : Launch PC where
  program a := ⟨segOf p a, fun pc _ => nextOf p cfg a pc⟩
  start := startPC p
  symm := isSymm cfg.symmHeap
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-! ## 4. `SoundLaunch` for every `cfg` (positive and negative controls) -/

private def EmissionGood (a : Agent) (h : Emission) : Prop :=
  h.actor = a ∧
  (∀ b, h.event.bump? = some b → ¬ b.counter.IsBarrier) ∧
  (∀ c cmp n m, h.event = .wait c cmp n m → ¬ c.IsBarrier) ∧
  (∀ tr, h.event ≠ .initiate tr)

private def HistOwnerGood (h : History) : Prop :=
  ∀ x ∈ h, (∀ a, x.program? = some a → x.owner = a ∧ ∃ r, a = actor r) ∧
    (∀ b t st, x ≠ .delivered b t st)

private def CursorActorGood (c : Config PC) : Prop :=
  (∀ a h t k, c.pc a = some (.waiting h t k) → EmissionGood a h ∧ t = []) ∧
  (∀ a, c.pc a ≠ none → ∃ r, a = actor r)

private def NoBarrierEvents (tr : Trace) : Prop :=
  ∀ x ∈ tr, (∀ b, x.2.bump? = some b → ¬ b.counter.IsBarrier) ∧
    (∀ c cmp n m, x.2 = .wait c cmp n m → ¬ c.IsBarrier)

private theorem nextOf_good (p : Params) (cfg : LaunchCfg) (a : Agent) (pc : PC)
    {h t k} (heq : nextOf p cfg a pc = .emitGroup h t k) :
    EmissionGood a h ∧ t = [] := by
  cases pc <;> simp only [nextOf, Next.emitGroup.injEq, reduceCtorEq] at heq
  all_goals rcases heq with ⟨rfl, rfl, rfl⟩
  all_goals refine ⟨⟨rfl, ?_, ?_, ?_⟩, rfl⟩
  all_goals try (intro b hb; simp [Event.bump?] at hb)
  all_goals try (intro c cmp n m hw; cases hw; simp [Counter.IsBarrier])
  all_goals try (intro c cmp n m hw; cases hw)

private theorem sound_inv_step {p : Params} {cfg : LaunchCfg} {w : CellWrites}
    {s u : Config PC} {ch : Choice}
    (hstep : step (parametricLaunch p cfg w) s ch u)
    (hpend : s.pending = []) (hcur : CursorActorGood s)
    (hown : HistOwnerGood s.history) (hbar : NoBarrierEvents s.trace) :
    u.pending = [] ∧ CursorActorGood u ∧ HistOwnerGood u.history ∧ NoBarrierEvents u.trace := by
  cases hstep with
  | @segment a pc seg mem atPC code owner _ _ =>
    have hact : ∃ r, a = actor r := hcur.2 a (by simp [atPC])
    refine ⟨hpend, ⟨?_, ?_⟩, ?_, ?_⟩
    · intro b h t k hpc
      by_cases hba : b = a
      · subst hba
        simp only [Function.update_self] at hpc
        cases hn : nextOf p cfg b pc with
        | finish => simp [parametricLaunch, hn, Next.cursor] at hpc
        | emitGroup h' t' k' =>
          simp only [parametricLaunch, hn, Next.cursor, Option.some.injEq,
            Cursor.waiting.injEq] at hpc
          obtain ⟨rfl, rfl, rfl⟩ := hpc
          exact nextOf_good p cfg b pc hn
      · exact hcur.1 b h t k (by simpa [Function.update_of_ne hba] using hpc)
    · intro b hne
      by_cases hba : b = a
      · subst hba; exact hact
      · exact hcur.2 b (by simpa [Function.update_of_ne hba] using hne)
    · intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hown x hx
      · refine ⟨fun b hb => ?_, fun _ _ _ h => by cases h⟩
        simp only [Occurrence.program?, Option.some.injEq] at hb
        subst hb; exact ⟨rfl, hact⟩
    · intro x hx
      have htr : Machine.trace ({ s with
          mem := mem
          history := s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)]
          pc := Function.update s.pc a (((parametricLaunch p cfg w).program a).next pc s.mem).cursor } : Config PC).toMachine =
          s.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      rw [htr] at hx; exact hbar x hx
  | @fire a h t k final vs atPC _ events =>
    have hact : ∃ r, a = actor r := hcur.2 a (by simp [atPC])
    obtain ⟨⟨hha, hnb, hnw, hni⟩, rfl⟩ := hcur.1 a h t k atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      refine ⟨?_, ⟨?_, ?_⟩, ?_, ?_⟩
      · cases fire with
        | initiate _ _ => exact absurd rfl (hni _)
        | _ => exact hpend
      · intro b h' t' k' hpc
        by_cases hba : b = a
        · subst hba; simp [Function.update_self] at hpc
        · exact hcur.1 b h' t' k' (by simpa [Function.update_of_ne hba] using hpc)
      · intro b hne
        by_cases hba : b = a
        · subst hba; exact hact
        · exact hcur.2 b (by simpa [Function.update_of_ne hba] using hne)
      · intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hown x hx
        · refine ⟨fun b hb => ?_, fun _ _ _ hc => by cases hc⟩
          simp only [Occurrence.program?, Option.some.injEq] at hb
          subst hb; exact ⟨hha, hact⟩
      · intro x hx
        simp only [Machine.trace, List.filterMap_append, Occurrence.event?, List.filterMap_cons,
          List.filterMap_nil, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hbar x hx
        · exact ⟨hnb, hnw⟩
  | @deliver pre post o b old outstanding =>
    rw [hpend] at outstanding
    cases pre <;> simp at outstanding

private theorem sound_inv_run {p : Params} {cfg : LaunchCfg} {w : CellWrites}
    {init : DistState} {cs : Schedule} {f : Config PC}
    (hrun : Run (parametricLaunch p cfg w) ((parametricLaunch p cfg w).initial init) cs f) :
    f.pending = [] ∧ CursorActorGood f ∧ HistOwnerGood f.history ∧ NoBarrierEvents f.trace := by
  have hinit :
      ((parametricLaunch p cfg w).initial init).pending = [] ∧
      CursorActorGood ((parametricLaunch p cfg w).initial init) ∧
      HistOwnerGood ((parametricLaunch p cfg w).initial init).history ∧
      NoBarrierEvents ((parametricLaunch p cfg w).initial init).trace := by
    refine ⟨rfl, ⟨?_, ?_⟩, (fun _ hx => by cases hx), (fun _ hx => by simp [Launch.initial, Machine.trace] at hx)⟩
    · intro a h t k hpc
      simp only [Launch.initial, parametricLaunch, Option.map_eq_some_iff] at hpc
      rcases hpc with ⟨_, _, h'⟩; cases h'
    · intro a hne
      simp only [Launch.initial, parametricLaunch, startPC] at hne
      cases a with
      | cta c =>
        rcases c with ⟨r, pid⟩
        cases pid with
        | nil => simp at hne
        | cons x xs =>
          cases x with
          | zero =>
            cases xs with
            | nil => exact ⟨r, rfl⟩
            | cons _ _ => simp at hne
          | succ _ => simp at hne
      | _ => simp at hne
  suffices ∀ {s cs f},
      (s.pending = [] ∧ CursorActorGood s ∧ HistOwnerGood s.history ∧ NoBarrierEvents s.trace) →
      Run (parametricLaunch p cfg w) s cs f →
      f.pending = [] ∧ CursorActorGood f ∧ HistOwnerGood f.history ∧ NoBarrierEvents f.trace from
    this hinit hrun
  intro s cs f hs hr
  induction hr with
  | nil _ => exact hs
  | cons st _ ih =>
    exact ih (sound_inv_step st hs.1 hs.2.1 hs.2.2.1 hs.2.2.2)

/-- UNSIGNED. `parametricLaunch` satisfies `SoundLaunch` for EVERY geometry `p`, EVERY
configuration `cfg` (both repaired and negative controls), and EVERY `CellWrites`. -/
theorem parametricLaunch_soundLaunch (p : Params) (cfg : LaunchCfg) (w : CellWrites) :
    SoundLaunch (parametricLaunch p cfg w) where
  localNext _ _ _ _ _ _ := rfl
  footprints a pc := by
    cases pc with
    | multiply r =>
      unfold parametricLaunch segOf
      dsimp only
      split
      · rename_i heq; subst heq; exact multiplySeg_sound p r
      · exact idleSegment_sound a
    | _ => exact idleSegment_sound a
  pidLength a c hstart hcta := by
    simp only [parametricLaunch, startPC] at hstart
    cases a with
    | cta c' =>
      simp only [Agent.cta?, Option.some.injEq] at hcta
      subst hcta
      rcases c' with ⟨r, pid⟩
      cases pid with
      | nil => simp at hstart
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil => rfl
          | cons _ _ => simp at hstart
        | succ _ => simp at hstart
    | rank _ => simp [Agent.cta?] at hcta
    | group _ _ => simp at hstart
    | thread _ _ _ => simp at hstart
  groups a pc _ h t k heq := by
    obtain ⟨⟨hact, _⟩, rfl⟩ := nextOf_good p cfg a pc heq
    refine ⟨Or.inl rfl, fun x hx => ?_⟩
    simp only [List.mem_singleton] at hx
    subst hx
    rw [hact]
    exact withinSelf a
  nestedPath s cs f hrun x hx y hy a hpx hpy := by
    have hown := (sound_inv_run hrun).2.2.1
    rw [(hown x hx).1 a hpx |>.1, (hown y hy).1 a hpy |>.1]
    exact Or.inl (withinSelf a)
  uniqueThreadPath s cs f hrun x hx _ _ c g t hth _ a _ hpx _ := by
    have ⟨hown, _, ha⟩ := (sound_inv_run hrun).2.2.1 x hx |>.1 a hpx
    rw [hown, ha] at hth
    cases hth
  rosters s cs f hrun pre x post htr c hc := by
    have hbar := (sound_inv_run hrun).2.2.2
    have hx : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨hnb, hnw⟩ := hbar x hx
    refine ⟨fun b hb hbc => absurd (hbc ▸ hc) (hnb b hb),
      fun cmp n m _ hw _ => absurd hc (hnw c cmp n m hw)⟩

/-! ## 5. Inductive run invariant for `parametricLaunch p repairedCfg w` -/

/-- Exact reachable cursor phase of rank `r` under `repairedCfg`. -/
inductive RankPhase (p : Params) (init : DistState) (r : Fin p.W) : Option (Cursor PC) → Prop where
  | readyPutLoad (d : Fin p.W) (idx : Nat) (hidx : idx < p.shardLen) :
      RankPhase p init r (some (.ready (.putLoad r.val d.val idx)))
  | waitPutLoad (d : Fin p.W) (idx : Nat) (hidx : idx < p.shardLen) :
      RankPhase p init r (some (.waiting
        ⟨actor r.val, .access .load (xAddr r.val idx) .plain, .noValue⟩ []
        fun vs => match vs with | [some v] => .putStore r.val d.val idx v | _ => .multiply r.val))
  | readyPutStore (d : Fin p.W) (idx : Nat) (hidx : idx < p.shardLen) :
      RankPhase p init r (some (.ready (.putStore r.val d.val idx (init.cell (xAddr r.val idx)))))
  | waitPutStore (d : Fin p.W) (idx : Nat) (hidx : idx < p.shardLen) :
      RankPhase p init r (some (.waiting
        ⟨actor r.val, .access .store (gAddr d.val (r.val * p.shardLen + idx)) .plain,
          .store (init.cell (xAddr r.val idx))⟩ []
        fun _ => nextAfterPut p r.val d.val idx))
  | readyRel (q : Fin p.W) (hq : q ≠ r) :
      RankPhase p init r (some (.ready (.releasePeer r.val q.val)))
  | waitRel (q : Fin p.W) (hq : q ≠ r) :
      RankPhase p init r (some (.waiting
        ⟨actor r.val, .access .store (readyAddr q.val r.val) (.atomic .sys .release),
          .store (.of .nat 1)⟩ []
        fun _ => nextAfterRelease p repairedCfg r.val q.val))
  | readyWait (q : Fin p.W) (hq : q ≠ r) :
      RankPhase p init r (some (.ready (.waitPeer r.val q.val)))
  | waitWait (q : Fin p.W) (hq : q ≠ r) :
      RankPhase p init r (some (.waiting
        ⟨actor r.val, .wait (.word (readyAddr r.val q.val)) .eq 1 (.atomic .sys .acquire),
          .noValue⟩ []
        fun _ => nextAfterWait p r.val q.val))
  | readyMul :
      RankPhase p init r (some (.ready (.multiply r.val)))
  | finished :
      RankPhase p init r none

/-- Whether rank `s` has already completed `putStore s d idx`. -/
def putDone (p : Params) (s d : Fin p.W) (idx : Nat) : Option (Cursor PC) → Prop
  | some (.ready (.putLoad _ d' idx')) => d.val * p.shardLen + idx < d' * p.shardLen + idx'
  | some (.waiting ⟨_, .access .load _ .plain, _⟩ [] k) =>
      match k [some (.of .nat 0)] with
      | .putStore _ d' idx' _ => d.val * p.shardLen + idx < d' * p.shardLen + idx'
      | _ => True
  | some (.ready (.putStore _ d' idx' _)) => d.val * p.shardLen + idx < d' * p.shardLen + idx'
  | some (.waiting ⟨_, .access .store addr .plain, _⟩ [] _) =>
      d.val * p.shardLen + idx < (match addr.space with | .global d' => d' | _ => 0) * p.shardLen +
        (addr.offset - s.val * p.shardLen)
  | _ => True

/-- Whether rank `s` has already fired `releasePeer s d` (`d ≠ s`). -/
def releasedPeer {W : Nat} (_s d : Fin W) : Option (Cursor PC) → Prop
  | some (.ready (.putLoad _ _ _)) => False
  | some (.waiting ⟨_, .access .load _ .plain, _⟩ [] _) => False
  | some (.ready (.putStore _ _ _ _)) => False
  | some (.waiting ⟨_, .access .store _ .plain, _⟩ [] _) => False
  | some (.ready (.releasePeer _ q)) => d.val < q
  | some (.waiting ⟨_, .access .store addr (.atomic _ _), _⟩ [] _) =>
      d.val < (match addr.space with | .global q => q | _ => 0)
  | _ => True

/-- Whether rank `d` has already fired `waitPeer d s` (`s ≠ d`). -/
def waitedPeer {W : Nat} (_d s : Fin W) : Option (Cursor PC) → Prop
  | some (.ready (.waitPeer _ q)) => s.val < q
  | some (.waiting ⟨_, .wait (.word addr) _ _ _, _⟩ [] _) => s.val < addr.offset
  | some (.ready (.multiply _)) => True
  | none => True
  | _ => False

/-- Whether rank `r` has already executed `multiply r`. -/
def mulDone : Option (Cursor PC) → Prop
  | none => True
  | _ => False

/-- Classification of every memory access in `c.history` for `parametricLaunch p repairedCfg w`. -/
inductive AccessClass (p : Params) (h : History) (i : Nat) (occ : Occurrence)
    (addr : Addr) (k : AccessKind) (m : Dist.Mode) : Prop where
  | xRead (r : Fin p.W) (idx : Nat) (ha : addr = xAddr r.val idx) (hk : k = .load) (hm : m = .plain)
  | wRead (r : Fin p.W) (idx : Nat) (ha : addr = wAddr r.val idx) (hk : k = .load) (hm : m = .plain)
  | yWrite (r : Fin p.W) (idx : Nat) (hidx : idx < p.M * p.N)
      (ha : addr = yAddr r.val idx) (hp : occ.program? = some (actor r.val))
      (hk : k = .store) (hm : m = .plain)
  | readyAccess (d s : Fin p.W) (hne : d ≠ s) (ha : addr = readyAddr d.val s.val)
      (hm : m = .atomic .sys (if k.writes then .release else .acquire))
      (hwr : k.writes = true → occ = .issued (actor s.val)
        ⟨actor s.val, .access .store (readyAddr d.val s.val) (.atomic .sys .release),
          .store (.of .nat 1)⟩)
  | gWrite (s d : Fin p.W) (idx : Nat) (hidx : idx < p.shardLen)
      (ha : addr = gAddr d.val (s.val * p.shardLen + idx))
      (hp : occ.program? = some (actor s.val))
      (hk : k = .store) (hm : m = .plain)
  | gRead (s d : Fin p.W) (idx : Nat) (hidx : idx < p.shardLen)
      (ha : addr = gAddr d.val (s.val * p.shardLen + idx))
      (hp : occ.program? = some (actor d.val))
      (hk : k = .load) (hm : m = .plain)
      (hsync : s ≠ d → ∃ iRel iWait, iRel < iWait ∧ iWait < i ∧
        h[iRel]? = some (.issued (actor s.val)
          ⟨actor s.val, .access .store (readyAddr d.val s.val) (.atomic .sys .release),
            .store (.of .nat 1)⟩) ∧
        h[iWait]? = some (.issued (actor d.val)
          ⟨actor d.val, .wait (.word (readyAddr d.val s.val)) .eq 1 (.atomic .sys .acquire),
            .noValue⟩))

private theorem AccessClass.append {p : Params} {h : History} {x : Occurrence}
    {i : Nat} {occ : Occurrence} {addr : Addr} {k : AccessKind} {m : Dist.Mode}
    (hlt : i < h.length) (hc : AccessClass p h i occ addr k m) :
    AccessClass p (h ++ [x]) i occ addr k m := by
  cases hc with
  | xRead r idx ha hk hm => exact .xRead r idx ha hk hm
  | wRead r idx ha hk hm => exact .wRead r idx ha hk hm
  | yWrite r idx hidx ha hp hk hm => exact .yWrite r idx hidx ha hp hk hm
  | readyAccess d s hne ha hm hwr => exact .readyAccess d s hne ha hm hwr
  | gWrite s d idx hidx ha hp hk hm => exact .gWrite s d idx hidx ha hp hk hm
  | gRead s d idx hidx ha hp hk hm hsync =>
    refine .gRead s d idx hidx ha hp hk hm fun hne => ?_
    obtain ⟨iRel, iWait, hRW, hWi, hR, hW⟩ := hsync hne
    exact ⟨iRel, iWait, hRW, hWi,
      by rw [List.getElem?_append_left (by omega)]; exact hR,
      by rw [List.getElem?_append_left (by omega)]; exact hW⟩

open Classical in
/-- Main inductive invariant of `parametricLaunch p repairedCfg w` from `init`. -/
private structure Inv (p : Params) (init : DistState) (c : Config PC) : Prop where
  pending_empty : c.pending = []
  no_init : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)
  phase : ∀ r : Fin p.W, RankPhase p init r (c.pc (actor r.val))
  other_none : ∀ a, (∀ r : Fin p.W, a ≠ actor r.val) → c.pc a = none
  x_const : ∀ r : Fin p.W, ∀ idx < p.shardLen, c.mem.cell (xAddr r.val idx) = init.cell (xAddr r.val idx)
  w_const : ∀ r : Fin p.W, ∀ idx < p.E * p.K * p.N, c.mem.cell (wAddr r.val idx) = init.cell (wAddr r.val idx)
  g_val : ∀ s d : Fin p.W, ∀ idx < p.shardLen, putDone p s d idx (c.pc (actor s.val)) →
    c.mem.cell (gAddr d.val (s.val * p.shardLen + idx)) = init.cell (xAddr s.val idx)
  ready_val : ∀ d s : Fin p.W, d ≠ s →
    c.mem.cell (readyAddr d.val s.val) = .of .nat (if releasedPeer s d (c.pc (actor s.val)) then 1 else 0)
  y_val : ∀ r : Fin p.W, mulDone (c.pc (actor r.val)) →
    ∀ (t : Fin p.M) (n : Fin p.N),
      c.mem.cell (yAddr r.val (t.val * p.N + n.val)) =
        MemCell.of .fp16 (some (expectedVal p init r t n.val))
  rel_hist : ∀ s d : Fin p.W, s ≠ d → releasedPeer s d (c.pc (actor s.val)) →
    ∃ iRel < c.history.length,
      c.history[iRel]? = some (Occurrence.issued (actor s.val)
        ⟨actor s.val, .access .store (readyAddr d.val s.val) (.atomic .sys .release),
          .store (.of .nat 1)⟩)
  rel_implies_released : ∀ (i : Nat) (s d : Fin p.W), s ≠ d →
    c.history[i]? = some (Occurrence.issued (actor s.val)
      ⟨actor s.val, .access .store (readyAddr d.val s.val) (.atomic .sys .release),
        .store (.of .nat 1)⟩) →
    releasedPeer s d (c.pc (actor s.val))
  wait_hist : ∀ d s : Fin p.W, d ≠ s → waitedPeer d s (c.pc (actor d.val)) →
    ∃ iRel iWait, iRel < iWait ∧ iWait < c.history.length ∧
      c.history[iRel]? = some (Occurrence.issued (actor s.val)
        ⟨actor s.val, .access .store (readyAddr d.val s.val) (.atomic .sys .release),
          .store (.of .nat 1)⟩) ∧
      c.history[iWait]? = some (Occurrence.issued (actor d.val)
        ⟨actor d.val, .wait (.word (readyAddr d.val s.val)) .eq 1 (.atomic .sys .acquire),
          .noValue⟩)
  gWrite_before_rel : ∀ (i : Nat) (occ : Occurrence) (s d : Fin p.W) (idx : Nat),
    idx < p.shardLen → s ≠ d →
    c.history[i]? = some occ →
    occ.access (gAddr d.val (s.val * p.shardLen + idx)) .store .plain →
    ∀ iRel, c.history[iRel]? = some (Occurrence.issued (actor s.val)
      ⟨actor s.val, .access .store (readyAddr d.val s.val) (.atomic .sys .release),
        .store (.of .nat 1)⟩) → i < iRel
  ready_write_unique : ∀ (d s : Fin p.W), d ≠ s →
    ∀ (i j : Nat) (x y : Occurrence) (k k' : AccessKind) (m m' : Dist.Mode),
      c.history[i]? = some x → c.history[j]? = some y →
      x.access (readyAddr d.val s.val) k m → y.access (readyAddr d.val s.val) k' m' →
      k.writes = true → k'.writes = true → i = j
  access_class : ∀ (i : Nat) (occ : Occurrence) (addr : Addr) (k : AccessKind) (m : Dist.Mode),
    c.history[i]? = some occ → occ.access addr k m →
    AccessClass p c.history i occ addr k m

private theorem not_inFlight_of_no_init {c : Config PC}
    (hno : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) (q : Addr) :
    ¬ InFlight c.trace q := by
  intro hinf
  obtain ⟨t, hpos, _⟩ := hinf
  have hzero : List.countP (fun x : Agent × Event => decide (x.2 = .initiate t)) c.trace = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae hdec
    simp only [decide_eq_true_eq] at hdec
    simp only [Machine.trace, List.mem_filterMap] at hae
    obtain ⟨x, hx, hxe⟩ := hae
    have hEq : ae = (ae.1, .initiate t) := Prod.ext rfl hdec
    exact hno x hx ae.1 t (hEq ▸ hxe)
  have hpend : t.pending c.trace = 0 := by
    unfold Transfer.pending
    rw [hzero]; simp
  omega

private theorem gAddr_shard_inj {p : Params} {s₁ d₁ s₂ d₂ : Fin p.W} {idx₁ idx₂ : Nat}
    (h1 : idx₁ < p.shardLen) (h2 : idx₂ < p.shardLen)
    (heq : gAddr d₁.val (s₁.val * p.shardLen + idx₁) = gAddr d₂.val (s₂.val * p.shardLen + idx₂)) :
    d₁ = d₂ ∧ s₁ = s₂ ∧ idx₁ = idx₂ := by
  simp only [gAddr, Addr.mk.injEq, Space.global.injEq] at heq
  obtain ⟨hd, -, hoff⟩ := heq
  have hs : s₁.val = s₂.val := by
    have hq1 : (s₁.val * p.shardLen + idx₁) / p.shardLen = s₁.val := by
      rw [Nat.mul_comm, Nat.mul_add_div p.posShardLen, Nat.div_eq_of_lt h1, Nat.add_zero]
    have hq2 : (s₂.val * p.shardLen + idx₂) / p.shardLen = s₂.val := by
      rw [Nat.mul_comm, Nat.mul_add_div p.posShardLen, Nat.div_eq_of_lt h2, Nat.add_zero]
    rw [← hq1, ← hq2, hoff]
  exact ⟨Fin.ext hd, Fin.ext hs, by rw [hs] at hoff; omega⟩

private theorem readyAddr_inj {W : Nat} {d₁ s₁ d₂ s₂ : Fin W}
    (heq : readyAddr d₁.val s₁.val = readyAddr d₂.val s₂.val) :
    d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [readyAddr, Addr.mk.injEq, Space.global.injEq] at heq
  exact ⟨Fin.ext heq.1, Fin.ext heq.2.2⟩

private theorem nextAfterPut_phase {p : Params} {init : DistState} (r d : Fin p.W) {idx : Nat}
    (_hidx : idx < p.shardLen) :
    RankPhase p init r (some (.ready (nextAfterPut p r.val d.val idx))) := by
  unfold nextAfterPut
  split
  · rename_i h1; exact .readyPutLoad d (idx + 1) h1
  · split
    · rename_i h2; exact .readyPutLoad ⟨d.val + 1, h2⟩ 0 p.posShardLen
    · split
      · rename_i h3
        exact .readyRel ⟨nextPeer r.val 0, h3⟩ (fun heq => nextPeer_ne r.val 0 (congrArg Fin.val heq))
      · exact .readyMul

private theorem nextAfterRelease_phase {p : Params} {init : DistState} (r q : Fin p.W) :
    RankPhase p init r (some (.ready (nextAfterRelease p repairedCfg r.val q.val))) := by
  unfold nextAfterRelease repairedCfg
  dsimp only
  split
  · rename_i h1
    exact .readyRel ⟨nextPeer r.val (q.val + 1), h1⟩
      (fun heq => nextPeer_ne r.val (q.val + 1) (congrArg Fin.val heq))
  · simp only [Bool.false_eq_true, ↓reduceIte]
    split
    · rename_i h2
      exact .readyWait ⟨nextPeer r.val 0, h2⟩
        (fun heq => nextPeer_ne r.val 0 (congrArg Fin.val heq))
    · exact .readyMul

private theorem nextAfterWait_phase {p : Params} {init : DistState} (r q : Fin p.W) :
    RankPhase p init r (some (.ready (nextAfterWait p r.val q.val))) := by
  unfold nextAfterWait
  split
  · rename_i h1
    exact .readyWait ⟨nextPeer r.val (q.val + 1), h1⟩
      (fun heq => nextPeer_ne r.val (q.val + 1) (congrArg Fin.val heq))
  · exact .readyMul

private theorem putDone_nextAfterPut {p : Params} (r d d' : Fin p.W) {idx idx' : Nat}
    (hidx : idx < p.shardLen) (hidx' : idx' < p.shardLen) :
    putDone p r d' idx' (some (.ready (nextAfterPut p r.val d.val idx))) ↔
      d'.val * p.shardLen + idx' ≤ d.val * p.shardLen + idx := by
  unfold nextAfterPut
  split
  · rename_i h1; simp only [putDone]; omega
  · rename_i h1
    split
    · rename_i h2
      simp only [putDone, Nat.add_mul, Nat.one_mul, Nat.add_zero]
      have hle : idx + 1 = p.shardLen := by omega
      omega
    · rename_i h2
      have hlast : d.val + 1 = p.W := by omega
      have hle : d'.val * p.shardLen + idx' ≤ d.val * p.shardLen + idx := by
        have h3 : d'.val ≤ d.val := by have := d'.isLt; omega
        by_cases heq : d'.val = d.val
        · rw [heq]; omega
        · have hlt : d'.val + 1 ≤ d.val := by omega
          have hm : (d'.val + 1) * p.shardLen ≤ d.val * p.shardLen := Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hm
          omega
      split <;> simp only [putDone, hle]

private theorem releasedPeer_nextAfterPut {p : Params} (r d q : Fin p.W) {idx : Nat}
    (hq : q ≠ r) :
    ¬ releasedPeer r q (some (.ready (nextAfterPut p r.val d.val idx))) := by
  have hne : q.val ≠ r.val := fun h => hq (Fin.ext h)
  unfold nextAfterPut
  split
  · simp [releasedPeer]
  · split
    · simp [releasedPeer]
    · split
      · simp only [releasedPeer, lt_nextPeer_iff hne]; omega
      · rename_i h3
        exfalso
        have := q.isLt
        unfold nextPeer at h3; split at h3 <;> omega

private theorem releasedPeer_nextAfterRelease {p : Params} (r q d : Fin p.W) (hd : d ≠ r) :
    releasedPeer r d (some (.ready (nextAfterRelease p repairedCfg r.val q.val))) ↔
      d.val ≤ q.val := by
  have hne : d.val ≠ r.val := fun h => hd (Fin.ext h)
  unfold nextAfterRelease repairedCfg
  dsimp only
  split
  · simp only [releasedPeer, lt_nextPeer_succ_iff hne]
  · rename_i h1
    have hle : d.val ≤ q.val := by
      have := d.isLt
      by_contra hgt
      have hlt : nextPeer r.val (q.val + 1) ≤ d.val := by
        unfold nextPeer; split <;> omega
      omega
    simp only [Bool.false_eq_true, ↓reduceIte]
    split <;> simp [releasedPeer, hle]

private theorem waitedPeer_nextAfterRelease {p : Params} (r q s : Fin p.W) (hs : s ≠ r) :
    ¬ waitedPeer r s (some (.ready (nextAfterRelease p repairedCfg r.val q.val))) := by
  have hne : s.val ≠ r.val := fun h => hs (Fin.ext h)
  unfold nextAfterRelease repairedCfg
  dsimp only
  split
  · simp [waitedPeer]
  · simp only [Bool.false_eq_true, ↓reduceIte]
    split
    · simp only [waitedPeer, lt_nextPeer_iff hne]; omega
    · rename_i h2
      exfalso
      have := s.isLt
      unfold nextPeer at h2; split at h2 <;> omega

private theorem waitedPeer_nextAfterWait {p : Params} (r q s : Fin p.W) (hs : s ≠ r) :
    waitedPeer r s (some (.ready (nextAfterWait p r.val q.val))) ↔ s.val ≤ q.val := by
  have hne : s.val ≠ r.val := fun h => hs (Fin.ext h)
  unfold nextAfterWait
  split
  · simp only [waitedPeer, lt_nextPeer_succ_iff hne]
  · rename_i h1
    have hle : s.val ≤ q.val := by
      have := s.isLt
      by_contra hgt
      have : nextPeer r.val (q.val + 1) ≤ s.val := by
        unfold nextPeer; split <;> omega
      omega
    simp [waitedPeer, hle]

private theorem Inv.init {p : Params} {w : CellWrites} {init : DistState}
    (hFresh : FreshFlags p.W init) :
    Inv p init ((parametricLaunch p repairedCfg w).initial init) where
  pending_empty := rfl
  no_init _ hx := by cases hx
  phase r := by
    simp only [Launch.initial, parametricLaunch, startPC, actor, r.isLt, ↓reduceIte, Option.map_some]
    exact .readyPutLoad ⟨0, p.posW⟩ 0 p.posShardLen
  other_none a ha := by
    simp only [Launch.initial, parametricLaunch, startPC]
    cases a with
    | cta c =>
      rcases c with ⟨r, pid⟩
      cases pid with
      | nil => rfl
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil =>
            by_cases hr : r < p.W
            · exact (ha ⟨r, hr⟩ rfl).elim
            · simp [hr]
          | cons _ _ => rfl
        | succ _ => rfl
    | _ => rfl
  x_const _ _ _ := rfl
  w_const _ _ _ := rfl
  g_val s d idx _ hdone := by
    simp only [Launch.initial, parametricLaunch, startPC, actor, s.isLt, ↓reduceIte,
      Option.map_some, putDone, Nat.zero_mul, Nat.add_zero] at hdone
    omega
  ready_val d s hne := by
    simp only [Launch.initial, parametricLaunch, startPC, actor, s.isLt, ↓reduceIte,
      Option.map_some, releasedPeer, ↓reduceIte]
    exact hFresh d s hne
  y_val r hmul := by
    simp only [Launch.initial, parametricLaunch, startPC, actor, r.isLt, ↓reduceIte,
      Option.map_some, mulDone] at hmul
  rel_hist s d _ hrel := by
    simp only [Launch.initial, parametricLaunch, startPC, actor, s.isLt, ↓reduceIte,
      Option.map_some, releasedPeer] at hrel
  rel_implies_released i _ _ _ hi := by simp [Launch.initial] at hi
  wait_hist d s _ hw := by
    simp only [Launch.initial, parametricLaunch, startPC, actor, d.isLt, ↓reduceIte,
      Option.map_some, waitedPeer] at hw
  gWrite_before_rel _ _ _ _ _ _ _ hi := by simp [Launch.initial] at hi
  ready_write_unique _ _ _ _ _ _ _ _ _ _ _ hi := by simp [Launch.initial] at hi
  access_class _ _ _ _ _ hi := by simp [Launch.initial] at hi

private theorem Inv.agent_of_pc {p : Params} {init : DistState} {c : Config PC}
    (inv : Inv p init c) {a : Agent} {cur : Cursor PC} (hpc : c.pc a = some cur) :
    ∃ r : Fin p.W, a = actor r.val := by
  by_contra hnone
  push Not at hnone
  rw [inv.other_none a hnone] at hpc
  cases hpc

/-- Helper: preserving `Inv` across an `idleSegment` step on rank `r` when predicates agree. -/
private theorem Inv.idle_seg {p : Params} {init : DistState} {c : Config PC}
    (inv : Inv p init c) (r : Fin p.W) (nextCur : Option (Cursor PC))
    (hph : RankPhase p init r nextCur)
    (hput : ∀ d idx, idx < p.shardLen → putDone p r d idx nextCur → putDone p r d idx (c.pc (actor r.val)))
    (hrel : ∀ d, d ≠ r → (releasedPeer r d nextCur ↔ releasedPeer r d (c.pc (actor r.val))))
    (hwait : ∀ s, s ≠ r → (waitedPeer r s nextCur → waitedPeer r s (c.pc (actor r.val))))
    (hmul : ¬ mulDone nextCur) :
    Inv p init { c with
      history := c.history ++ [.segment (actor r.val) ∅ ∅]
      pc := Function.update c.pc (actor r.val) nextCur } where
  pending_empty := inv.pending_empty
  no_init x hx a t := by
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact inv.no_init x hx a t
    · simp [Occurrence.event?]
  phase r' := by
    by_cases hr : r' = r
    · subst hr; simp only [Function.update_self]; exact hph
    · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))]; exact inv.phase r'
  other_none b hb := by
    simp only [Function.update_of_ne (hb r)]; exact inv.other_none b hb
  x_const := inv.x_const
  w_const := inv.w_const
  g_val s d' idx' hidx' hdone := by
    by_cases hs : s = r
    · subst hs; simp only [Function.update_self] at hdone
      exact inv.g_val s d' idx' hidx' (hput d' idx' hidx' hdone)
    · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hdone
      exact inv.g_val s d' idx' hidx' hdone
  ready_val d' s hne := by
    rw [inv.ready_val d' s hne]; congr 1; congr 1; apply propext
    by_cases hs : s = r
    · subst hs; simp only [Function.update_self]; exact (hrel d' hne).symm
    · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]
  y_val r' hm := by
    by_cases hr : r' = r
    · subst hr; simp only [Function.update_self] at hm; exact absurd hm hmul
    · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))] at hm
      exact inv.y_val r' hm
  rel_hist s d' hne hr' := by
    by_cases hs : s = r
    · subst hs; simp only [Function.update_self, hrel d' (Ne.symm hne)] at hr'
      obtain ⟨iR, hi, hg⟩ := inv.rel_hist s d' hne hr'
      exact ⟨iR, by simp; omega, by rw [List.getElem?_append_left hi]; exact hg⟩
    · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hr'
      obtain ⟨iR, hi, hg⟩ := inv.rel_hist s d' hne hr'
      exact ⟨iR, by simp; omega, by rw [List.getElem?_append_left hi]; exact hg⟩
  rel_implies_released i s d' hne hi := by
    have hlt : i < c.history.length := by
      by_contra hge
      have := (List.getElem?_eq_some_iff.mp hi).1
      have heq : i = c.history.length := by simp at this; omega
      subst heq; simp at hi
    rw [List.getElem?_append_left hlt] at hi
    have hr0 := inv.rel_implies_released i s d' hne hi
    by_cases hs : s = r
    · subst hs; simp only [Function.update_self, hrel d' (Ne.symm hne)]; exact hr0
    · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]; exact hr0
  wait_hist d' s hne hw := by
    by_cases hd : d' = r
    · subst hd; simp only [Function.update_self] at hw
      obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist d' s hne (hwait s (Ne.symm hne) hw)
      exact ⟨iR, iW, h1, by simp; omega,
        by rw [List.getElem?_append_left (by omega)]; exact hR,
        by rw [List.getElem?_append_left h2]; exact hW⟩
    · simp only [Function.update_of_ne (fun h => hd (Fin.ext (actor_inj h)))] at hw
      obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist d' s hne hw
      exact ⟨iR, iW, h1, by simp; omega,
        by rw [List.getElem?_append_left (by omega)]; exact hR,
        by rw [List.getElem?_append_left h2]; exact hW⟩
  gWrite_before_rel i occ s d' idx' hidx' hne hi hacc iRel hiRel := by
    have hlt1 : i < c.history.length := by
      by_contra hge
      have := (List.getElem?_eq_some_iff.mp hi).1
      have heq : i = c.history.length := by simp at this; omega
      subst heq; simp at hi; subst hi; simp [Occurrence.access] at hacc
    have hlt2 : iRel < c.history.length := by
      by_contra hge
      have := (List.getElem?_eq_some_iff.mp hiRel).1
      have heq : iRel = c.history.length := by simp at this; omega
      subst heq; simp at hiRel
    rw [List.getElem?_append_left hlt1] at hi
    rw [List.getElem?_append_left hlt2] at hiRel
    exact inv.gWrite_before_rel i occ s d' idx' hidx' hne hi hacc iRel hiRel
  ready_write_unique d' s hne i j x y k k' m m' hi hj hx hy hkw hkw' := by
    have hlt : ∀ idx' o k₀ m₀, (c.history ++ [.segment (actor r.val) ∅ ∅])[idx']? = some o →
        o.access (readyAddr d'.val s.val) k₀ m₀ → idx' < c.history.length := by
      intro idx' o k₀ m₀ hget ho
      by_contra hge
      have := (List.getElem?_eq_some_iff.mp hget).1
      have heq : idx' = c.history.length := by simp at this; omega
      subst heq; simp at hget; subst hget; cases k₀ <;> cases m₀ <;> simp [Occurrence.access] at ho
    have hi' := hlt i x k m hi hx; have hj' := hlt j y k' m' hj hy
    rw [List.getElem?_append_left hi'] at hi; rw [List.getElem?_append_left hj'] at hj
    exact inv.ready_write_unique d' s hne i j x y k k' m m' hi hj hx hy hkw hkw'
  access_class i occ addr k m hi hacc := by
    have hlt : i < c.history.length := by
      by_contra hge
      have := (List.getElem?_eq_some_iff.mp hi).1
      have heq : i = c.history.length := by simp at this; omega
      subst heq; simp at hi; subst hi; cases k <;> cases m <;> simp [Occurrence.access] at hacc
    rw [List.getElem?_append_left hlt] at hi
    exact (inv.access_class i occ addr k m hi hacc).append hlt

private theorem Inv.step {p : Params} {w : CellWrites} {init : DistState}
    {c u : Config PC} {ch : Choice}
    (inv : Inv p init c) (hst : step (parametricLaunch p repairedCfg w) c ch u) :
    Inv p init u := by
  cases hst with
  | @deliver pre _ _ _ _ outstanding _ _ _ _ =>
    rw [inv.pending_empty] at outstanding
    cases pre <;> simp at outstanding
  | @segment a pc seg mem atPC code owner _ hrun =>
    obtain ⟨r, rfl⟩ := inv.agent_of_pc atPC
    have hph := inv.phase r
    rw [atPC] at hph
    cases hph with
    | readyPutLoad d idx hidx =>
      subst code; simp only [parametricLaunch, segOf, idleSegment] at hrun; cases hrun
      exact inv.idle_seg r _ (.waitPutLoad d idx hidx)
        (fun _ _ _ h => by dsimp only [parametricLaunch, nextOf, Next.cursor] at h; rw [atPC]; exact h)
        (fun _ _ => by dsimp only [parametricLaunch, nextOf, Next.cursor]; rw [atPC]; rfl)
        (fun _ _ h => by dsimp only [parametricLaunch, nextOf, Next.cursor] at h; cases h)
        (by dsimp only [parametricLaunch, nextOf, Next.cursor]; simp [mulDone])
    | readyPutStore d idx hidx =>
      subst code; simp only [parametricLaunch, segOf, idleSegment] at hrun; cases hrun
      exact inv.idle_seg r _ (.waitPutStore d idx hidx)
        (fun _ _ _ h => by dsimp only [parametricLaunch, nextOf, Next.cursor] at h; rw [atPC]; simpa [putDone, gAddr] using h)
        (fun _ _ => by dsimp only [parametricLaunch, nextOf, Next.cursor]; rw [atPC]; rfl)
        (fun _ _ h => by dsimp only [parametricLaunch, nextOf, Next.cursor] at h; cases h)
        (by dsimp only [parametricLaunch, nextOf, Next.cursor]; simp [mulDone])
    | readyRel q hq =>
      subst code; simp only [parametricLaunch, segOf, idleSegment] at hrun; cases hrun
      exact inv.idle_seg r _ (.waitRel q hq)
        (fun _ _ _ _ => by rw [atPC]; trivial)
        (fun _ _ => by dsimp only [parametricLaunch, nextOf, Next.cursor]; rw [atPC]; simp [releasedPeer, readyAddr])
        (fun _ _ h => by dsimp only [parametricLaunch, nextOf, Next.cursor] at h; cases h)
        (by dsimp only [parametricLaunch, nextOf, Next.cursor]; simp [mulDone])
    | readyWait q hq =>
      subst code; simp only [parametricLaunch, segOf, idleSegment] at hrun; cases hrun
      exact inv.idle_seg r _ (.waitWait q hq)
        (fun _ _ _ _ => by rw [atPC]; trivial)
        (fun _ _ => by dsimp only [parametricLaunch, nextOf, Next.cursor]; rw [atPC]; rfl)
        (fun _ _ h => by dsimp only [parametricLaunch, nextOf, Next.cursor] at h; rw [atPC]; simpa [waitedPeer, readyAddr] using h)
        (by dsimp only [parametricLaunch, nextOf, Next.cursor]; simp [mulDone])
    | readyMul =>
      subst code
      simp only [parametricLaunch, segOf, ↓reduceIte, multiplySeg] at hrun
      cases hrun
      have hupd : Function.update c.pc (actor r.val)
          (((parametricLaunch p repairedCfg w).program (actor r.val)).next
            (.multiply r.val) c.mem).cursor =
          Function.update c.pc (actor r.val) none := rfl
      have hnonY : ∀ q : Addr, q.region ≠ ("Y" : RegionName) →
          (c.mem.setBlock r.val [0] (multiplyBlock p r.val c.mem)).cell q = c.mem.cell q :=
        fun q hne => cell_multiplyBlock_other p r.val c.mem (fun h => hne h.2.1)
      have hGready : ∀ (s : Fin p.W) (idx : Nat), idx < p.shardLen →
          c.mem.cell (gAddr r.val (s.val * p.shardLen + idx)) = init.cell (xAddr s.val idx) := by
        intro s idx hidx
        apply inv.g_val s r idx hidx
        by_cases hsr : s = r
        · subst hsr; rw [atPC]; trivial
        · have hw : waitedPeer r s (c.pc (actor r.val)) := by rw [atPC]; trivial
          obtain ⟨iRel, _, _, _, hR, _⟩ := inv.wait_hist r s (Ne.symm hsr) hw
          have hrel := inv.rel_implies_released iRel s r hsr hR
          have hps := inv.phase s
          generalize hcur_s : c.pc (actor s.val) = cur_s at hrel hps ⊢
          cases hps with
          | readyPutLoad _ _ _ | waitPutLoad _ _ _ | readyPutStore _ _ _ | waitPutStore _ _ _ =>
            cases hrel
          | readyRel _ _ | waitRel _ _ | readyWait _ _ | waitWait _ _ | readyMul | finished =>
            simp [putDone]
      have hdot : ∀ (t : Fin p.M) (n : Fin p.N),
          dotVal p c.mem r.val t.val n.val = expectedVal p init r t n.val := by
        intro t n
        unfold dotVal expectedVal wTensor
        apply Finset.sum_congr rfl
        intro k hk
        have hk' : k < p.K := Finset.mem_range.mp hk
        have hrowLt : t.val / p.topk < p.W * p.rows :=
          (Nat.div_lt_iff_lt_mul p.posTopk).mpr t.isLt
        let s : Fin p.W := ⟨(t.val / p.topk) / p.rows,
          (Nat.div_lt_iff_lt_mul p.posRows).mpr hrowLt⟩
        let rowMod : Nat := (t.val / p.topk) % p.rows
        have hrowMod : rowMod < p.rows := Nat.mod_lt _ p.posRows
        have hidxLt : rowMod * p.K + k < p.shardLen := by
          unfold Params.shardLen
          have h1 : (rowMod + 1) * p.K ≤ p.rows * p.K := Nat.mul_le_mul_right p.K hrowMod
          rw [Nat.add_mul, Nat.one_mul] at h1; omega
        have hoffEq : (t.val / p.topk) * p.K + k = s.val * p.shardLen + (rowMod * p.K + k) := by
          unfold Params.shardLen s rowMod
          have hdm := Nat.div_add_mod (t.val / p.topk) p.rows
          calc (t.val / p.topk) * p.K + k
              = (p.rows * ((t.val / p.topk) / p.rows) + (t.val / p.topk) % p.rows) * p.K + k := by
                rw [hdm]
            _ = ((t.val / p.topk) / p.rows) * (p.rows * p.K) + ((t.val / p.topk) % p.rows * p.K + k) := by
                ring
        have heLt : p.expertOf t.val < p.E := p.expertOf_lt t.val t.isLt
        have hwLt : p.expertOf t.val * p.K * p.N + k * p.N + n.val < p.E * p.K * p.N := by
          have h1 : (p.expertOf t.val * p.K + k + 1) * p.N ≤ (p.E * p.K) * p.N := by
            apply Nat.mul_le_mul_right
            have h2 : (p.expertOf t.val + 1) * p.K ≤ p.E * p.K := Nat.mul_le_mul_right p.K heLt
            rw [Nat.add_mul, Nat.one_mul] at h2; omega
          rw [Nat.add_mul, Nat.add_mul, Nat.one_mul] at h1
          have := n.isLt; omega
        rw [hoffEq, hGready s (rowMod * p.K + k) hidxLt, inv.w_const r _ hwLt]
      refine
        { pending_empty := inv.pending_empty
          no_init := fun x hx a t => by
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact inv.no_init x hx a t
            · simp [Occurrence.event?]
          phase := fun r' => by
            by_cases hr : r' = r
            · rcases hr with rfl; simp only [Function.update_self]; exact .finished
            · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))]; exact inv.phase r'
          other_none := fun b hb => by
            simp only [Function.update_of_ne (hb r)]; exact inv.other_none b hb
          x_const := fun r' idx hidx => by
            rw [hnonY _ (by simp [xAddr])]; exact inv.x_const r' idx hidx
          w_const := fun r' idx hidx => by
            rw [hnonY _ (by simp [wAddr])]; exact inv.w_const r' idx hidx
          g_val := fun s d' idx' hidx' hdone => by
            rw [hnonY _ (by simp [gAddr])]
            by_cases hs : s = r
            · rcases hs with rfl; exact inv.g_val s d' idx' hidx' (by rw [atPC]; trivial)
            · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hdone
              exact inv.g_val s d' idx' hidx' hdone
          ready_val := fun d' s hne => by
            rw [hnonY _ (by simp [readyAddr]), inv.ready_val d' s hne]
            congr 1; congr 1; apply propext
            by_cases hs : s = r
            · rcases hs with rfl
              rw [atPC]; dsimp only [parametricLaunch, nextOf, Next.cursor]
              simp [Function.update_self, releasedPeer]
            · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]
          y_val := fun r' hmul t n => by
            by_cases hr : r' = r
            · rcases hr with rfl
              have hoff : t.val * p.N + n.val < p.M * p.N := by
                have h1 : (t.val + 1) * p.N ≤ p.M * p.N := Nat.mul_le_mul_right p.N t.isLt
                rw [Nat.add_mul, Nat.one_mul] at h1; have := n.isLt; omega
              rw [cell_multiplyBlock_Y p r'.val c.mem hoff]
              have hd : (t.val * p.N + n.val) / p.N = t.val := by
                rw [Nat.mul_comm, Nat.mul_add_div p.posN, Nat.div_eq_of_lt n.isLt, Nat.add_zero]
              have hm : (t.val * p.N + n.val) % p.N = n.val := by
                rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt n.isLt]
              rw [hd, hm, hdot t n]
            · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))] at hmul
              rw [cell_multiplyBlock_other p r.val c.mem
                (fun h => hr (Fin.ext (Space.global.inj h.1)))]
              exact inv.y_val r' hmul t n
          rel_hist := fun s d' hne hrel => by
            by_cases hs : s = r
            · subst hs
              obtain ⟨iRel, hi, hget⟩ := inv.rel_hist s d' hne (by rw [atPC]; trivial)
              exact ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
            · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hrel
              obtain ⟨iRel, hi, hget⟩ := inv.rel_hist s d' hne hrel
              exact ⟨iRel, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
          rel_implies_released := fun i s d' hne hi => by
            have hlt : i < c.history.length := by
              by_contra hge
              have := (List.getElem?_eq_some_iff.mp hi).1
              have heq : i = c.history.length := by simp at this; omega
              subst heq; simp at hi
            rw [List.getElem?_append_left hlt] at hi
            have hrel := inv.rel_implies_released i s d' hne hi
            by_cases hs : s = r
            · subst hs; dsimp only [parametricLaunch, nextOf, Next.cursor]
              rw [Function.update_self]; trivial
            · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]; exact hrel
          wait_hist := fun d' s hne hw => by
            by_cases hd : d' = r
            · subst hd
              obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist d' s hne (by rw [atPC]; trivial)
              exact ⟨iR, iW, h1, by simp; omega,
                by rw [List.getElem?_append_left (by omega)]; exact hR,
                by rw [List.getElem?_append_left h2]; exact hW⟩
            · simp only [Function.update_of_ne (fun h => hd (Fin.ext (actor_inj h)))] at hw
              obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist d' s hne hw
              exact ⟨iR, iW, h1, by simp; omega,
                by rw [List.getElem?_append_left (by omega)]; exact hR,
                by rw [List.getElem?_append_left h2]; exact hW⟩
          gWrite_before_rel := fun i occ s d' idx' hidx' hne hi hacc iRel hiRel => by
            have hlt1 : i < c.history.length := by
              by_contra hge
              have := (List.getElem?_eq_some_iff.mp hi).1
              have heq : i = c.history.length := by simp at this; omega
              subst heq; simp at hi; subst hi
              simp only [Occurrence.access, parametricLaunch, segOf, ↓reduceIte, multiplySeg,
                multiplyWrites, Set.mem_setOf_eq, gAddr] at hacc
              exact absurd hacc.2.1 (by decide)
            have hlt2 : iRel < c.history.length := by
              by_contra hge
              have := (List.getElem?_eq_some_iff.mp hiRel).1
              have heq : iRel = c.history.length := by simp at this; omega
              subst heq; simp at hiRel
            rw [List.getElem?_append_left hlt1] at hi
            rw [List.getElem?_append_left hlt2] at hiRel
            exact inv.gWrite_before_rel i occ s d' idx' hidx' hne hi hacc iRel hiRel
          ready_write_unique := fun d' s hne i j x y k k' m m' hi hj hx hy hkw hkw' => by
            have hlt : ∀ idx' o k₀ m₀,
                (c.history ++ [Occurrence.segment (actor r.val) (multiplyReads p r.val) (multiplyWrites p r.val)])[idx']? = some o →
                o.access (readyAddr d'.val s.val) k₀ m₀ → idx' < c.history.length := by
              intro idx' o k₀ m₀ hget ho
              by_contra hge
              have := (List.getElem?_eq_some_iff.mp hget).1
              have heq : idx' = c.history.length := by simp at this; omega
              subst heq; simp at hget; subst hget
              cases k₀ <;> cases m₀ <;> simp only [Occurrence.access, multiplyReads, multiplyWrites,
                Set.mem_setOf_eq, readyAddr] at ho
              · rcases ho.2 with ⟨h, _⟩ | ⟨h, _⟩ <;> exact absurd h (by decide)
              · exact absurd ho.2.1 (by decide)
            have hseg : ((parametricLaunch p repairedCfg w).program (actor r.val)).segment (.multiply r.val) =
                multiplySeg p r.val := by simp [parametricLaunch, segOf]
            simp only [hseg, multiplySeg] at hi hj
            have hi' := hlt i x k m hi hx; have hj' := hlt j y k' m' hj hy
            rw [List.getElem?_append_left hi'] at hi; rw [List.getElem?_append_left hj'] at hj
            exact inv.ready_write_unique d' s hne i j x y k k' m m' hi hj hx hy hkw hkw'
          access_class := fun i occ addr k m hi hacc => by
            by_cases hlt : i < c.history.length
            · rw [List.getElem?_append_left hlt] at hi
              exact (inv.access_class i occ addr k m hi hacc).append hlt
            · have hlen := (List.getElem?_eq_some_iff.mp hi).1
              have heq : i = c.history.length := by simp at hlen; omega
              subst heq
              simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
                Option.some.injEq] at hi
              subst hi
              cases k <;> cases m <;> simp only [Occurrence.access, parametricLaunch, segOf, ↓reduceIte,
                multiplySeg, multiplyReads, multiplyWrites, Set.mem_setOf_eq] at hacc
              · rcases hacc with ⟨hsp, ⟨hrg, hoff⟩ | ⟨hrg, hoff⟩⟩
                · rcases addr with ⟨sp, rg, off⟩
                  simp only at hsp hrg hoff; subst hsp hrg
                  let s : Fin p.W := ⟨off / p.shardLen,
                    (Nat.div_lt_iff_lt_mul p.posShardLen).mpr hoff⟩
                  have hrem : off % p.shardLen < p.shardLen := Nat.mod_lt _ p.posShardLen
                  have hoffEq : off = s.val * p.shardLen + off % p.shardLen := by
                    have hdm := Nat.div_add_mod off p.shardLen
                    dsimp only [s]; rw [Nat.mul_comm]; exact hdm.symm
                  refine .gRead s r (off % p.shardLen) hrem (by simp [gAddr, ← hoffEq]) rfl rfl rfl fun hne => ?_
                  obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist r s (Ne.symm hne) (by rw [atPC]; trivial)
                  exact ⟨iR, iW, h1, h2,
                    by rw [List.getElem?_append_left (by omega)]; exact hR,
                    by rw [List.getElem?_append_left h2]; exact hW⟩
                · rcases addr with ⟨sp, rg, off⟩
                  simp only at hsp hrg hoff; subst hsp hrg
                  exact .wRead r off rfl rfl rfl
              · rcases hacc with ⟨hsp, hrg, hoff⟩
                rcases addr with ⟨sp, rg, off⟩
                simp only at hsp hrg hoff; subst hsp hrg
                exact .yWrite r off hoff rfl rfl rfl rfl }
  | @fire a h t k final vs atPC _ events =>
    obtain ⟨r, rfl⟩ := inv.agent_of_pc atPC
    have hph := inv.phase r
    rw [atPC] at hph
    cases hph with
    | waitPutLoad d idx hidx =>
      cases events with
      | cons _ _ _ fire rest =>
        cases rest; cases fire
        have hval : c.mem.cell (xAddr r.val idx) = init.cell (xAddr r.val idx) :=
          inv.x_const r idx hidx
        refine
          { pending_empty := inv.pending_empty
            no_init := fun x hx a' t' => by
              simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.no_init x hx a' t'
              · simp [Occurrence.event?]
            phase := fun r' => by
              by_cases hr : r' = r
              · subst hr; simp only [Function.update_self, hval]; exact .readyPutStore d idx hidx
              · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))]; exact inv.phase r'
            other_none := fun b hb => by
              simp only [Function.update_of_ne (hb r)]; exact inv.other_none b hb
            x_const := inv.x_const
            w_const := inv.w_const
            g_val := fun s d' idx' hidx' hdone => by
              by_cases hs : s = r
              · subst hs; simp only [Function.update_self] at hdone
                exact inv.g_val s d' idx' hidx' (by rw [atPC]; exact hdone)
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hdone
                exact inv.g_val s d' idx' hidx' hdone
            ready_val := fun d' s hne => by
              rw [inv.ready_val d' s hne]; congr 1; congr 1; apply propext
              by_cases hs : s = r
              · subst hs; rw [atPC]; simp [Function.update_self, releasedPeer]
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]
            y_val := fun r' hmul => by
              by_cases hr : r' = r
              · subst hr; simp only [Function.update_self, mulDone] at hmul
              · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))] at hmul
                exact inv.y_val r' hmul
            rel_hist := fun s d' hne hrel => by
              by_cases hs : s = r
              · subst hs; simp only [Function.update_self, releasedPeer] at hrel
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hrel
                obtain ⟨iR, hi, hget⟩ := inv.rel_hist s d' hne hrel
                exact ⟨iR, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
            rel_implies_released := fun i s d' hne hi => by
              have hlt : i < c.history.length := by
                by_contra hge
                have := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at this; omega
                subst heq; simp at hi
              rw [List.getElem?_append_left hlt] at hi
              have hrel := inv.rel_implies_released i s d' hne hi
              by_cases hs : s = r
              · subst hs; rw [atPC] at hrel; cases hrel
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]; exact hrel
            wait_hist := fun d' s hne hw => by
              by_cases hd : d' = r
              · subst hd; simp only [Function.update_self, waitedPeer] at hw
              · simp only [Function.update_of_ne (fun h => hd (Fin.ext (actor_inj h)))] at hw
                obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist d' s hne hw
                exact ⟨iR, iW, h1, by simp; omega,
                  by rw [List.getElem?_append_left (by omega)]; exact hR,
                  by rw [List.getElem?_append_left h2]; exact hW⟩
            gWrite_before_rel := fun i occ s d' idx' hidx' hne hi hacc iRel hiRel => by
              have hlt1 : i < c.history.length := by
                by_contra hge
                have := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at this; omega
                subst heq; simp at hi; subst hi; simp [Occurrence.access, Event.accesses] at hacc
              have hlt2 : iRel < c.history.length := by
                by_contra hge
                have := (List.getElem?_eq_some_iff.mp hiRel).1
                have heq : iRel = c.history.length := by simp at this; omega
                subst heq; simp at hiRel
              rw [List.getElem?_append_left hlt1] at hi
              rw [List.getElem?_append_left hlt2] at hiRel
              exact inv.gWrite_before_rel i occ s d' idx' hidx' hne hi hacc iRel hiRel
            ready_write_unique := fun d' s hne i j x y k k' m m' hi hj hx hy hkw hkw' => by
              have hlt : ∀ idx' o k₀ m₀,
                  (c.history ++ [.issued (actor r.val) ⟨actor r.val, .access .load (xAddr r.val idx) .plain, .noValue⟩])[idx']? = some o →
                  o.access (readyAddr d'.val s.val) k₀ m₀ → idx' < c.history.length := by
                intro idx' o k₀ m₀ hget ho
                by_contra hge
                have := (List.getElem?_eq_some_iff.mp hget).1
                have heq : idx' = c.history.length := by simp at this; omega
                subst heq; simp at hget; subst hget
                simp [Occurrence.access, Event.accesses, xAddr, readyAddr] at ho
              have hi' := hlt i x k m hi hx; have hj' := hlt j y k' m' hj hy
              rw [List.getElem?_append_left hi'] at hi; rw [List.getElem?_append_left hj'] at hj
              exact inv.ready_write_unique d' s hne i j x y k k' m m' hi hj hx hy hkw hkw'
            access_class := fun i occ addr k m hi hacc => by
              by_cases hlt : i < c.history.length
              · rw [List.getElem?_append_left hlt] at hi
                exact (inv.access_class i occ addr k m hi hacc).append hlt
              · have hlen := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at hlen; omega
                subst heq
                simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
                  Option.some.injEq] at hi
                subst hi
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                obtain ⟨rfl, rfl, rfl⟩ := hacc
                exact .xRead r idx rfl rfl rfl }
    | waitPutStore d idx hidx =>
      cases events with
      | cons _ _ _ fire rest =>
        cases rest; cases fire
        refine
          { pending_empty := inv.pending_empty
            no_init := fun x hx a' t' => by
              simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.no_init x hx a' t'
              · simp [Occurrence.event?]
            phase := fun r' => by
              by_cases hr : r' = r
              · rcases hr with rfl; simp only [Function.update_self]; exact nextAfterPut_phase r' d hidx
              · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))]; exact inv.phase r'
            other_none := fun b hb => by
              simp only [Function.update_of_ne (hb r)]; exact inv.other_none b hb
            x_const := fun r' idx' hidx' => by
              dsimp only [parametricLaunch]
              rw [w.read_other _ _ _ _ (by intro h; simp [xAddr, gAddr] at h)]
              exact inv.x_const r' idx' hidx'
            w_const := fun r' idx' hidx' => by
              dsimp only [parametricLaunch]
              rw [w.read_other _ _ _ _ (by intro h; simp [wAddr, gAddr] at h)]
              exact inv.w_const r' idx' hidx'
            g_val := fun s d' idx' hidx' hdone => by
              dsimp only [parametricLaunch]
              by_cases heq : gAddr d'.val (s.val * p.shardLen + idx') =
                  gAddr d.val (r.val * p.shardLen + idx)
              · obtain ⟨rfl, rfl, rfl⟩ := gAddr_shard_inj hidx' hidx heq
                exact w.read_same _ _ _
              · rw [w.read_other _ _ _ _ heq]
                by_cases hs : s = r
                · subst hs
                  simp only [Function.update_self] at hdone
                  have hle := (putDone_nextAfterPut s d d' hidx hidx').mp hdone
                  have hne' : d'.val * p.shardLen + idx' ≠ d.val * p.shardLen + idx := by
                    intro hnum
                    have hdd : d'.val = d.val := by
                      have hq1 : (d'.val * p.shardLen + idx') / p.shardLen = d'.val := by
                        rw [Nat.mul_comm, Nat.mul_add_div p.posShardLen, Nat.div_eq_of_lt hidx', Nat.add_zero]
                      have hq2 : (d.val * p.shardLen + idx) / p.shardLen = d.val := by
                        rw [Nat.mul_comm, Nat.mul_add_div p.posShardLen, Nat.div_eq_of_lt hidx, Nat.add_zero]
                      rw [← hq1, ← hq2, hnum]
                    have hii : idx' = idx := by rw [hdd] at hnum; omega
                    exact heq (by simp [gAddr, hdd, hii])
                  have hlt : d'.val * p.shardLen + idx' < d.val * p.shardLen + idx := by omega
                  exact inv.g_val s d' idx' hidx' (by rw [atPC]; simpa [putDone, gAddr] using hlt)
                · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hdone
                  exact inv.g_val s d' idx' hidx' hdone
            ready_val := fun d' s hne => by
              dsimp only [parametricLaunch]
              rw [w.read_other _ _ _ _ (by intro h; simp [readyAddr, gAddr] at h), inv.ready_val d' s hne]
              congr 1; congr 1; apply propext
              by_cases hs : s = r
              · subst hs; rw [atPC]; simp only [Function.update_self, releasedPeer]
                exact ⟨False.elim, releasedPeer_nextAfterPut s d d' hne⟩
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]
            y_val := fun r' hmul t n => by
              dsimp only [parametricLaunch]
              rw [w.read_other _ _ _ _ (by intro h; simp [yAddr, gAddr] at h)]
              by_cases hr : r' = r
              · subst hr; simp only [Function.update_self, mulDone] at hmul
              · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))] at hmul
                exact inv.y_val r' hmul t n
            rel_hist := fun s d' hne hrel => by
              by_cases hs : s = r
              · subst hs; simp only [Function.update_self] at hrel
                exact absurd hrel (releasedPeer_nextAfterPut s d d' (Ne.symm hne))
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hrel
                obtain ⟨iR, hi, hget⟩ := inv.rel_hist s d' hne hrel
                exact ⟨iR, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
            rel_implies_released := fun i s d' hne hi => by
              have hlt : i < c.history.length := by
                by_contra hge
                have := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at this; omega
                subst heq; simp at hi
              rw [List.getElem?_append_left hlt] at hi
              have hrel := inv.rel_implies_released i s d' hne hi
              by_cases hs : s = r
              · subst hs; rw [atPC] at hrel; cases hrel
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]; exact hrel
            wait_hist := fun d' s hne hw => by
              by_cases hd : d' = r
              · subst hd; simp only [Function.update_self] at hw
                unfold nextAfterPut at hw
                split at hw
                · simp [waitedPeer] at hw
                · split at hw
                  · simp [waitedPeer] at hw
                  · split at hw
                    · simp [waitedPeer] at hw
                    · rename_i h3
                      exfalso
                      have := s.isLt
                      have hne' : s.val ≠ d'.val := fun h => hne (Fin.ext h.symm)
                      unfold nextPeer at h3; split at h3 <;> omega
              · simp only [Function.update_of_ne (fun h => hd (Fin.ext (actor_inj h)))] at hw
                obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist d' s hne hw
                exact ⟨iR, iW, h1, by simp; omega,
                  by rw [List.getElem?_append_left (by omega)]; exact hR,
                  by rw [List.getElem?_append_left h2]; exact hW⟩
            gWrite_before_rel := fun i occ s d' idx' hidx' hne hi hacc iRel hiRel => by
              have hlt2 : iRel < c.history.length := by
                by_contra hge
                have := (List.getElem?_eq_some_iff.mp hiRel).1
                have heq : iRel = c.history.length := by simp at this; omega
                subst heq; simp at hiRel
              rw [List.getElem?_append_left hlt2] at hiRel
              by_cases hlt1 : i < c.history.length
              · rw [List.getElem?_append_left hlt1] at hi
                exact inv.gWrite_before_rel i occ s d' idx' hidx' hne hi hacc iRel hiRel
              · exfalso
                have hlen := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at hlen; omega
                subst heq
                simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
                  Option.some.injEq] at hi
                subst hi
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                obtain ⟨_, haddr, _⟩ := hacc
                obtain ⟨rfl, rfl, rfl⟩ := gAddr_shard_inj hidx' hidx haddr
                have hrel := inv.rel_implies_released iRel s d' hne hiRel
                rw [atPC] at hrel; cases hrel
            ready_write_unique := fun d' s hne i j x y k k' m m' hi hj hx hy hkw hkw' => by
              have hlt : ∀ idx' o k₀ m₀,
                  (c.history ++ [.issued (actor r.val) ⟨actor r.val, .access .store (gAddr d.val (r.val * p.shardLen + idx)) .plain, .store (init.cell (xAddr r.val idx))⟩])[idx']? = some o →
                  o.access (readyAddr d'.val s.val) k₀ m₀ → idx' < c.history.length := by
                intro idx' o k₀ m₀ hget ho
                by_contra hge
                have := (List.getElem?_eq_some_iff.mp hget).1
                have heq : idx' = c.history.length := by simp at this; omega
                subst heq; simp at hget; subst hget
                simp [Occurrence.access, Event.accesses, gAddr, readyAddr] at ho
              have hi' := hlt i x k m hi hx; have hj' := hlt j y k' m' hj hy
              rw [List.getElem?_append_left hi'] at hi; rw [List.getElem?_append_left hj'] at hj
              exact inv.ready_write_unique d' s hne i j x y k k' m m' hi hj hx hy hkw hkw'
            access_class := fun i occ addr k m hi hacc => by
              by_cases hlt : i < c.history.length
              · rw [List.getElem?_append_left hlt] at hi
                exact (inv.access_class i occ addr k m hi hacc).append hlt
              · have hlen := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at hlen; omega
                subst heq
                simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
                  Option.some.injEq] at hi
                subst hi
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                obtain ⟨rfl, rfl, rfl⟩ := hacc
                exact .gWrite r d idx hidx rfl rfl rfl rfl }
    | waitRel q hq =>
      cases events with
      | cons _ _ _ fire rest =>
        cases rest; cases fire
        refine
          { pending_empty := inv.pending_empty
            no_init := fun x hx a' t' => by
              simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact inv.no_init x hx a' t'
              · simp [Occurrence.event?]
            phase := fun r' => by
              by_cases hr : r' = r
              · rcases hr with rfl; simp only [Function.update_self]; exact nextAfterRelease_phase r' q
              · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))]; exact inv.phase r'
            other_none := fun b hb => by
              simp only [Function.update_of_ne (hb r)]; exact inv.other_none b hb
            x_const := fun r' idx' hidx' => by
              dsimp only [parametricLaunch]
              rw [w.read_other _ _ _ _ (by intro h; simp [xAddr, readyAddr] at h)]
              exact inv.x_const r' idx' hidx'
            w_const := fun r' idx' hidx' => by
              dsimp only [parametricLaunch]
              rw [w.read_other _ _ _ _ (by intro h; simp [wAddr, readyAddr] at h)]
              exact inv.w_const r' idx' hidx'
            g_val := fun s d' idx' hidx' hdone => by
              dsimp only [parametricLaunch]
              rw [w.read_other _ _ _ _ (by intro h; simp [gAddr, readyAddr] at h)]
              by_cases hs : s = r
              · subst hs; exact inv.g_val s d' idx' hidx' (by rw [atPC]; trivial)
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hdone
                exact inv.g_val s d' idx' hidx' hdone
            ready_val := fun d' s hne => by
              dsimp only [parametricLaunch]
              by_cases heq : readyAddr d'.val s.val = readyAddr q.val r.val
              · obtain ⟨rfl, rfl⟩ := readyAddr_inj heq
                rw [w.read_same]
                have htrue : releasedPeer s d' (Function.update c.pc (actor s.val)
                    (some (.ready (nextAfterRelease p repairedCfg s.val d'.val))) (actor s.val)) := by
                  simp only [Function.update_self]
                  exact (releasedPeer_nextAfterRelease s d' d' hne).mpr le_rfl
                rw [if_pos htrue]
              · rw [w.read_other _ _ _ _ heq, inv.ready_val d' s hne]
                congr 1; congr 1; apply propext
                by_cases hs : s = r
                · subst hs
                  have hqd : d' ≠ q := fun h => heq (by rw [h])
                  rw [atPC]; simp only [Function.update_self]
                  rw [releasedPeer_nextAfterRelease s q d' hne]
                  simp only [releasedPeer, readyAddr]
                  have : d'.val ≠ q.val := fun h => hqd (Fin.ext h)
                  omega
                · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]
            y_val := fun r' hmul t n => by
              dsimp only [parametricLaunch]
              rw [w.read_other _ _ _ _ (by intro h; simp [yAddr, readyAddr] at h)]
              by_cases hr : r' = r
              · subst hr; simp only [Function.update_self, mulDone] at hmul
              · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))] at hmul
                exact inv.y_val r' hmul t n
            rel_hist := fun s d' hne hrel => by
              by_cases hs : s = r
              · subst hs
                simp only [Function.update_self] at hrel
                have hle := (releasedPeer_nextAfterRelease s q d' (Ne.symm hne)).mp hrel
                by_cases hdq : d' = q
                · subst hdq
                  exact ⟨c.history.length, by simp, by simp⟩
                · have hlt : d'.val < q.val := by
                    have : d'.val ≠ q.val := fun h => hdq (Fin.ext h); omega
                  obtain ⟨iR, hi, hget⟩ := inv.rel_hist s d' hne (by rw [atPC]; simpa [releasedPeer, readyAddr] using hlt)
                  exact ⟨iR, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
              · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hrel
                obtain ⟨iR, hi, hget⟩ := inv.rel_hist s d' hne hrel
                exact ⟨iR, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
            rel_implies_released := fun i s d' hne hi => by
              by_cases hlt : i < c.history.length
              · rw [List.getElem?_append_left hlt] at hi
                have hrel := inv.rel_implies_released i s d' hne hi
                by_cases hs : s = r
                · subst hs
                  rw [atPC] at hrel; simp only [releasedPeer, readyAddr] at hrel
                  simp only [Function.update_self]
                  exact (releasedPeer_nextAfterRelease s q d' (Ne.symm hne)).mpr (Nat.le_of_lt hrel)
                · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]; exact hrel
              · have hlen := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at hlen; omega
                subst heq
                simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
                  Option.some.injEq, Occurrence.issued.injEq, Emission.mk.injEq, Event.access.injEq] at hi
                obtain ⟨hsEq, _, ⟨_, haddr, _⟩, _⟩ := hi
                have hs : s = r := Fin.ext (actor_inj hsEq.symm)
                obtain ⟨hd, _⟩ := readyAddr_inj haddr
                rcases hs with rfl; rcases hd with rfl
                simp only [Function.update_self]
                exact (releasedPeer_nextAfterRelease s q q (Ne.symm hne)).mpr le_rfl
            wait_hist := fun d' s hne hw => by
              by_cases hd : d' = r
              · subst hd; simp only [Function.update_self] at hw
                exact absurd hw (waitedPeer_nextAfterRelease d' q s (Ne.symm hne))
              · simp only [Function.update_of_ne (fun h => hd (Fin.ext (actor_inj h)))] at hw
                obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist d' s hne hw
                exact ⟨iR, iW, h1, by simp; omega,
                  by rw [List.getElem?_append_left (by omega)]; exact hR,
                  by rw [List.getElem?_append_left h2]; exact hW⟩
            gWrite_before_rel := fun i occ s d' idx' hidx' hne hi hacc iRel hiRel => by
              have hlt1 : i < c.history.length := by
                by_contra hge
                have := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at this; omega
                subst heq; simp at hi; subst hi
                simp [Occurrence.access, Event.accesses, gAddr, readyAddr] at hacc
              rw [List.getElem?_append_left hlt1] at hi
              by_cases hlt2 : iRel < c.history.length
              · rw [List.getElem?_append_left hlt2] at hiRel
                exact inv.gWrite_before_rel i occ s d' idx' hidx' hne hi hacc iRel hiRel
              · have hlen := (List.getElem?_eq_some_iff.mp hiRel).1
                have heq : iRel = c.history.length := by simp at hlen; omega
                omega
            ready_write_unique := fun d' s hne i j x y k k' m m' hi hj hx hy hkw hkw' => by
              have hnotOld : ∀ idx' o k₀ m₀, idx' < c.history.length →
                  c.history[idx']? = some o → o.access (readyAddr q.val r.val) k₀ m₀ →
                  k₀.writes = true → False := by
                intro idx' o k₀ m₀ _ hget ho hkw₀
                cases inv.access_class idx' o (readyAddr q.val r.val) k₀ m₀ hget ho with
                | xRead _ _ ha _ _ => simp [readyAddr, xAddr] at ha
                | wRead _ _ ha _ _ => simp [readyAddr, wAddr] at ha
                | yWrite _ _ _ ha _ _ _ => simp [readyAddr, yAddr] at ha
                | gWrite _ _ _ _ ha _ _ _ => simp [readyAddr, gAddr] at ha
                | gRead _ _ _ _ ha _ _ _ _ => simp [readyAddr, gAddr] at ha
                | readyAccess d₀ s₀ hne₀ ha _ hwr =>
                  obtain ⟨hd0, hs0⟩ := readyAddr_inj ha
                  rcases hd0 with rfl; rcases hs0 with rfl
                  have hocc := hwr hkw₀
                  rw [hocc] at hget
                  have hrel := inv.rel_implies_released idx' r q (Ne.symm hne₀) hget
                  rw [atPC] at hrel; simp [releasedPeer, readyAddr] at hrel
              have hnew : ∀ idx' o k₀ m₀, ¬ idx' < c.history.length →
                  (c.history ++ [.issued (actor r.val) ⟨actor r.val, .access .store (readyAddr q.val r.val) (.atomic .sys .release), .store (.of .nat 1)⟩])[idx']? = some o →
                  o.access (readyAddr d'.val s.val) k₀ m₀ →
                  idx' = c.history.length ∧ d' = q ∧ s = r := by
                intro idx' o k₀ m₀ hge hget ho
                have hlen := (List.getElem?_eq_some_iff.mp hget).1
                have heq : idx' = c.history.length := by simp at hlen; omega
                subst heq; simp at hget; subst hget
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ho
                obtain ⟨rfl, rfl⟩ := readyAddr_inj ho.2.1
                exact ⟨rfl, rfl, rfl⟩
              by_cases hiLt : i < c.history.length
              · rw [List.getElem?_append_left hiLt] at hi
                by_cases hjLt : j < c.history.length
                · rw [List.getElem?_append_left hjLt] at hj
                  exact inv.ready_write_unique d' s hne i j x y k k' m m' hi hj hx hy hkw hkw'
                · obtain ⟨_, rfl, rfl⟩ := hnew j y k' m' hjLt hj hy
                  exact (hnotOld i x k m hiLt hi hx hkw).elim
              · obtain ⟨hiEq, rfl, rfl⟩ := hnew i x k m hiLt hi hx
                by_cases hjLt : j < c.history.length
                · rw [List.getElem?_append_left hjLt] at hj
                  exact (hnotOld j y k' m' hjLt hj hy hkw').elim
                · obtain ⟨hjEq, _, _⟩ := hnew j y k' m' hjLt hj hy
                  exact hiEq.trans hjEq.symm
            access_class := fun i occ addr k m hi hacc => by
              by_cases hlt : i < c.history.length
              · rw [List.getElem?_append_left hlt] at hi
                exact (inv.access_class i occ addr k m hi hacc).append hlt
              · have hlen := (List.getElem?_eq_some_iff.mp hi).1
                have heq : i = c.history.length := by simp at hlen; omega
                subst heq
                simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
                  Option.some.injEq] at hi
                subst hi
                simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                obtain ⟨rfl, rfl, rfl⟩ := hacc
                exact .readyAccess q r hq rfl rfl (fun _ => rfl) }
    | waitWait q hq =>
      cases events with
      | cons _ _ _ fire rest =>
        cases rest
        cases fire with
        | wait _ _ _ _ _ old hread henab =>
          have hrel_q : releasedPeer q r (c.pc (actor q.val)) := by
            have hrv := inv.ready_val r q (Ne.symm hq)
            simp only [Machine.count?, hrv] at hread
            by_cases hrel : releasedPeer q r (c.pc (actor q.val))
            · exact hrel
            · rw [if_neg hrel] at hread
              simp [MemCell.readAs] at hread
              obtain ⟨_, hEq⟩ := hread
              simp [MemCell.of] at hEq
              subst hEq
              simp [Cmp.holds] at henab
          obtain ⟨iRel_q, hiRel_lt, hiRel_get⟩ := inv.rel_hist q r hq hrel_q
          refine
            { pending_empty := inv.pending_empty
              no_init := fun x hx a' t' => by
                simp only [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact inv.no_init x hx a' t'
                · simp [Occurrence.event?]
              phase := fun r' => by
                by_cases hr : r' = r
                · rcases hr with rfl; simp only [Function.update_self]; exact nextAfterWait_phase r' q
                · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))]; exact inv.phase r'
              other_none := fun b hb => by
                simp only [Function.update_of_ne (hb r)]; exact inv.other_none b hb
              x_const := inv.x_const
              w_const := inv.w_const
              g_val := fun s d' idx' hidx' hdone => by
                by_cases hs : s = r
                · subst hs; exact inv.g_val s d' idx' hidx' (by rw [atPC]; trivial)
                · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hdone
                  exact inv.g_val s d' idx' hidx' hdone
              ready_val := fun d' s hne => by
                rw [inv.ready_val d' s hne]; congr 1; congr 1; apply propext
                by_cases hs : s = r
                · subst hs; rw [atPC]; simp only [Function.update_self]
                  have htr : releasedPeer s d' (some (.ready (nextAfterWait p s.val q.val))) := by
                    unfold nextAfterWait; split <;> simp [releasedPeer]
                  exact iff_of_true (by simp [releasedPeer]) htr
                · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]
              y_val := fun r' hmul => by
                by_cases hr : r' = r
                · subst hr; simp only [Function.update_self] at hmul
                  unfold nextAfterWait at hmul; split at hmul <;> simp [mulDone] at hmul
                · simp only [Function.update_of_ne (fun h => hr (Fin.ext (actor_inj h)))] at hmul
                  exact inv.y_val r' hmul
              rel_hist := fun s d' hne hrel => by
                by_cases hs : s = r
                · subst hs
                  obtain ⟨iR, hi, hget⟩ := inv.rel_hist s d' hne (by rw [atPC]; trivial)
                  exact ⟨iR, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
                · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))] at hrel
                  obtain ⟨iR, hi, hget⟩ := inv.rel_hist s d' hne hrel
                  exact ⟨iR, by simp; omega, by rw [List.getElem?_append_left hi]; exact hget⟩
              rel_implies_released := fun i s d' hne hi => by
                have hlt : i < c.history.length := by
                  by_contra hge
                  have := (List.getElem?_eq_some_iff.mp hi).1
                  have heq : i = c.history.length := by simp at this; omega
                  subst heq; simp at hi
                rw [List.getElem?_append_left hlt] at hi
                have hrel := inv.rel_implies_released i s d' hne hi
                by_cases hs : s = r
                · subst hs; simp only [Function.update_self]
                  unfold nextAfterWait; split <;> simp [releasedPeer]
                · simp only [Function.update_of_ne (fun h => hs (Fin.ext (actor_inj h)))]; exact hrel
              wait_hist := fun d' s hne hw => by
                by_cases hd : d' = r
                · subst hd
                  simp only [Function.update_self] at hw
                  have hle := (waitedPeer_nextAfterWait d' q s (Ne.symm hne)).mp hw
                  by_cases hsq : s = q
                  · subst hsq
                    exact ⟨iRel_q, c.history.length, hiRel_lt, by simp,
                      by rw [List.getElem?_append_left hiRel_lt]; exact hiRel_get,
                      by simp⟩
                  · have hlt : s.val < q.val := by
                      have : s.val ≠ q.val := fun h => hsq (Fin.ext h); omega
                    obtain ⟨iR, iW, h1, h2, hR, hW⟩ :=
                      inv.wait_hist d' s hne (by rw [atPC]; simpa [waitedPeer, readyAddr] using hlt)
                    exact ⟨iR, iW, h1, by simp; omega,
                      by rw [List.getElem?_append_left (by omega)]; exact hR,
                      by rw [List.getElem?_append_left h2]; exact hW⟩
                · simp only [Function.update_of_ne (fun h => hd (Fin.ext (actor_inj h)))] at hw
                  obtain ⟨iR, iW, h1, h2, hR, hW⟩ := inv.wait_hist d' s hne hw
                  exact ⟨iR, iW, h1, by simp; omega,
                    by rw [List.getElem?_append_left (by omega)]; exact hR,
                    by rw [List.getElem?_append_left h2]; exact hW⟩
              gWrite_before_rel := fun i occ s d' idx' hidx' hne hi hacc iRel hiRel => by
                have hlt1 : i < c.history.length := by
                  by_contra hge
                  have := (List.getElem?_eq_some_iff.mp hi).1
                  have heq : i = c.history.length := by simp at this; omega
                  subst heq; simp at hi; subst hi
                  simp [Occurrence.access, Event.accesses, gAddr, readyAddr] at hacc
                have hlt2 : iRel < c.history.length := by
                  by_contra hge
                  have := (List.getElem?_eq_some_iff.mp hiRel).1
                  have heq : iRel = c.history.length := by simp at this; omega
                  subst heq; simp at hiRel
                rw [List.getElem?_append_left hlt1] at hi
                rw [List.getElem?_append_left hlt2] at hiRel
                exact inv.gWrite_before_rel i occ s d' idx' hidx' hne hi hacc iRel hiRel
              ready_write_unique := fun d' s hne i j x y k k' m m' hi hj hx hy hkw hkw' => by
                have hlt : ∀ idx' o k₀ m₀,
                    (c.history ++ [.issued (actor r.val) ⟨actor r.val, .wait (.word (readyAddr r.val q.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩])[idx']? = some o →
                    o.access (readyAddr d'.val s.val) k₀ m₀ → k₀.writes = true → idx' < c.history.length := by
                  intro idx' o k₀ m₀ hget ho hkw₀
                  by_contra hge
                  have := (List.getElem?_eq_some_iff.mp hget).1
                  have heq : idx' = c.history.length := by simp at this; omega
                  subst heq; simp at hget; subst hget
                  simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ho
                  obtain ⟨rfl, _, _⟩ := ho
                  cases hkw₀
                have hi' := hlt i x k m hi hx hkw; have hj' := hlt j y k' m' hj hy hkw'
                rw [List.getElem?_append_left hi'] at hi; rw [List.getElem?_append_left hj'] at hj
                exact inv.ready_write_unique d' s hne i j x y k k' m m' hi hj hx hy hkw hkw'
              access_class := fun i occ addr k m hi hacc => by
                by_cases hlt : i < c.history.length
                · rw [List.getElem?_append_left hlt] at hi
                  exact (inv.access_class i occ addr k m hi hacc).append hlt
                · have hlen := (List.getElem?_eq_some_iff.mp hi).1
                  have heq : i = c.history.length := by simp at hlen; omega
                  subst heq
                  simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
                    Option.some.injEq] at hi
                  subst hi
                  simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
                  obtain ⟨rfl, rfl, rfl⟩ := hacc
                  exact .readyAccess r q (Ne.symm hq) rfl rfl (fun h => by cases h) }

private theorem Inv.run {p : Params} {w : CellWrites} {init : DistState}
    (hFresh : FreshFlags p.W init) {cs : Schedule} {f : Config PC}
    (hrun : Run (parametricLaunch p repairedCfg w) ((parametricLaunch p repairedCfg w).initial init) cs f) :
    Inv p init f := by
  suffices ∀ {s cs f}, Inv p init s → Run (parametricLaunch p repairedCfg w) s cs f → Inv p init f from
    this (Inv.init hFresh) hrun
  intro s cs f hs hr
  induction hr with
  | nil _ => exact hs
  | cons st _ ih => exact ih (hs.step st)

/-! ## 6. DRF, Fault freedom, Safety, Deadlock freedom, and Full Postcondition -/

private theorem hb_of_program_order {l : Launch PC} {h : History} {p : Addr}
    {i j : Nat} {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem syncEdge_sys_rel_acq (p flag : Addr) (sender receiver : Agent) :
    SyncEdge .global p
      (sender, .access .store flag (.atomic .sys .release))
      (receiver, .wait (.word flag) .eq 1 (.atomic .sys .acquire)) :=
  ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
    by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- UNSIGNED. Data-race freedom of `parametricLaunch p repairedCfg w` for arbitrary geometry `p`,
arbitrary `CellWrites`, and arbitrary `FreshFlags` initial state (ZERO `CountingEdge`s). -/
theorem parametricLaunch_drf (p : Params) (w : CellWrites) (init : DistState)
    (hFresh : FreshFlags p.W init) :
    DRF (parametricLaunch p repairedCfg w) init := by
  intro cs f hrun hrace
  have inv := Inv.run hFresh hrun
  obtain ⟨i, j, x, y, addr, k, k', m, m', hij, hi, hj, hx, hy, hwr, hnotAt, hnotHB⟩ := hrace
  have cx := inv.access_class i x addr k m hi hx
  have cy := inv.access_class j y addr k' m' hj hy
  cases cx with
  | xRead r₁ idx₁ ha₁ hk₁ hm₁ =>
    subst hk₁
    cases cy with
    | xRead _ _ _ hk₂ _ => subst hk₂; simp [AccessKind.writes] at hwr
    | wRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [xAddr, wAddr] at ha₂
    | yWrite _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [xAddr, yAddr] at ha₂
    | readyAccess _ _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [xAddr, readyAddr] at ha₂
    | gWrite _ _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [xAddr, gAddr] at ha₂
    | gRead _ _ _ _ ha₂ _ _ _ _ => rw [ha₁] at ha₂; simp [xAddr, gAddr] at ha₂
  | wRead r₁ idx₁ ha₁ hk₁ hm₁ =>
    subst hk₁
    cases cy with
    | xRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [wAddr, xAddr] at ha₂
    | wRead _ _ _ hk₂ _ => subst hk₂; simp [AccessKind.writes] at hwr
    | yWrite _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [wAddr, yAddr] at ha₂
    | readyAccess _ _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [wAddr, readyAddr] at ha₂
    | gWrite _ _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [wAddr, gAddr] at ha₂
    | gRead _ _ _ _ ha₂ _ _ _ _ => rw [ha₁] at ha₂; simp [wAddr, gAddr] at ha₂
  | yWrite r₁ idx₁ _ ha₁ hp₁ _ _ =>
    cases cy with
    | xRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [yAddr, xAddr] at ha₂
    | wRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [yAddr, wAddr] at ha₂
    | readyAccess _ _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [yAddr, readyAddr] at ha₂
    | gWrite _ _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [yAddr, gAddr] at ha₂
    | gRead _ _ _ _ ha₂ _ _ _ _ => rw [ha₁] at ha₂; simp [yAddr, gAddr] at ha₂
    | yWrite r₂ _ _ ha₂ hp₂ _ _ =>
      rw [ha₁] at ha₂; simp only [yAddr, Addr.mk.injEq, Space.global.injEq] at ha₂
      have hr : r₁ = r₂ := Fin.ext ha₂.1
      subst hr
      exact hnotHB (hb_of_program_order hij hi hj hp₁ hp₂)
  | readyAccess d₁ s₁ _ ha₁ hm₁ _ =>
    cases cy with
    | xRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [readyAddr, xAddr] at ha₂
    | wRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [readyAddr, wAddr] at ha₂
    | yWrite _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [readyAddr, yAddr] at ha₂
    | gWrite _ _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [readyAddr, gAddr] at ha₂
    | gRead _ _ _ _ ha₂ _ _ _ _ => rw [ha₁] at ha₂; simp [readyAddr, gAddr] at ha₂
    | readyAccess _ _ _ _ hm₂ _ =>
      subst hm₁ hm₂
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers])
  | gWrite s₁ d₁ idx₁ hidx₁ ha₁ hp₁ hk₁ hm₁ =>
    cases cy with
    | xRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [gAddr, xAddr] at ha₂
    | wRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [gAddr, wAddr] at ha₂
    | yWrite _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [gAddr, yAddr] at ha₂
    | readyAccess _ _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [gAddr, readyAddr] at ha₂
    | gWrite s₂ d₂ idx₂ hidx₂ ha₂ hp₂ _ _ =>
      rw [ha₁] at ha₂
      obtain ⟨rfl, rfl, rfl⟩ := gAddr_shard_inj hidx₁ hidx₂ ha₂
      exact hnotHB (hb_of_program_order hij hi hj hp₁ hp₂)
    | gRead s₂ d₂ idx₂ hidx₂ ha₂ hp₂ _ _ hsync =>
      rw [ha₁] at ha₂
      obtain ⟨rfl, rfl, rfl⟩ := gAddr_shard_inj hidx₁ hidx₂ ha₂
      by_cases hsd : s₁ = d₁
      · subst hsd; exact hnotHB (hb_of_program_order hij hi hj hp₁ hp₂)
      · obtain ⟨iRel, iWait, hRW, hWj, hAtRel, hAtWait⟩ := hsync hsd
        subst hk₁ hm₁
        have hiRel : i < iRel :=
          inv.gWrite_before_rel i x s₁ d₁ idx₁ hidx₁ hsd hi (by rw [← ha₁]; exact hx) iRel hAtRel
        have hpo1 : HB (parametricLaunch p repairedCfg w) f.history addr i iRel :=
          hb_of_program_order hiRel hi hAtRel hp₁ rfl
        have hpo2 : HB (parametricLaunch p repairedCfg w) f.history addr iWait j :=
          hb_of_program_order hWj hAtWait hj rfl hp₂
        have hrf : ReadsFrom f.history iRel iWait (.word (readyAddr d₁.val s₁.val)) := by
          refine ⟨hRW, fun mid z h1 h2 hmid => ?_, by simp [Counter.IsBarrier]⟩
          intro k₀ m₀ hz hkw
          have heq := inv.ready_write_unique d₁ s₁ (Ne.symm hsd) iRel mid _ z .store k₀
            (.atomic .sys .release) m₀ hAtRel hmid
            (by simp [Occurrence.access, Event.accesses]) hz rfl hkw
          omega
        have hsyncHB : HB (parametricLaunch p repairedCfg w) f.history addr iRel iWait :=
          SyncEdge.hb_of_readsFrom (syncEdge_sys_rel_acq addr (readyAddr d₁.val s₁.val) (actor s₁.val) (actor d₁.val))
            (by rw [hAtRel]; rfl) (by rw [hAtWait]; rfl) rfl hrf
        exact hnotHB ((hpo1.trans hsyncHB).trans hpo2)
  | gRead s₁ d₁ idx₁ hidx₁ ha₁ hp₁ hk₁ _ hsync =>
    subst hk₁
    cases cy with
    | xRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [gAddr, xAddr] at ha₂
    | wRead _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [gAddr, wAddr] at ha₂
    | yWrite _ _ _ ha₂ _ _ _ => rw [ha₁] at ha₂; simp [gAddr, yAddr] at ha₂
    | readyAccess _ _ _ ha₂ _ _ => rw [ha₁] at ha₂; simp [gAddr, readyAddr] at ha₂
    | gRead _ _ _ _ _ _ hk₂ _ _ => subst hk₂; simp [AccessKind.writes] at hwr
    | gWrite s₂ d₂ idx₂ hidx₂ ha₂ hp₂ hk₂ hm₂ =>
      rw [ha₁] at ha₂
      obtain ⟨rfl, rfl, rfl⟩ := gAddr_shard_inj hidx₁ hidx₂ ha₂
      by_cases hsd : s₁ = d₁
      · subst hsd; exact hnotHB (hb_of_program_order hij hi hj hp₁ hp₂)
      · obtain ⟨iRel, iWait, hRW, hWi, hAtRel, _⟩ := hsync hsd
        subst hk₂ hm₂
        have hjRel : j < iRel :=
          inv.gWrite_before_rel j y s₁ d₁ idx₁ hidx₁ hsd hj (by rw [← ha₁]; exact hy) iRel hAtRel
        omega

private theorem inv_step_enabled_nonWait {p : Params} {w : CellWrites} {init : DistState}
    {c : Config PC} (inv : Inv p init c) (r : Fin p.W) :
    (∀ (q : Fin p.W) (_ : q ≠ r), c.pc (actor r.val) ≠ some (.waiting
      ⟨actor r.val, .wait (.word (readyAddr r.val q.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩ []
      fun _ => nextAfterWait p r.val q.val)) →
    c.pc (actor r.val) ≠ none →
    ∃ u, step (parametricLaunch p repairedCfg w) c (.agent (actor r.val)) u := by
  intro hnotW hne
  have hfree : ∀ q, ¬ InFlight c.trace q := not_inFlight_of_no_init inv.no_init
  have hnpend : ∀ x, ¬ PendingFence c.toMachine x := by
    intro x hpf
    rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho
  have hph := inv.phase r
  generalize hcur : c.pc (actor r.val) = cur at hph hnotW hne
  cases hph with
  | finished => exact (hne rfl).elim
  | readyPutLoad d idx hidx =>
    exact ⟨_, step.segment (l := parametricLaunch p repairedCfg w) hcur rfl rfl
      (fun _ hp => by simp [parametricLaunch, segOf, idleSegment] at hp) rfl⟩
  | readyPutStore d idx hidx =>
    exact ⟨_, step.segment (l := parametricLaunch p repairedCfg w) hcur rfl rfl
      (fun _ hp => by simp [parametricLaunch, segOf, idleSegment] at hp) rfl⟩
  | readyRel q hq =>
    exact ⟨_, step.segment (l := parametricLaunch p repairedCfg w) hcur rfl rfl
      (fun _ hp => by simp [parametricLaunch, segOf, idleSegment] at hp) rfl⟩
  | readyWait q hq =>
    exact ⟨_, step.segment (l := parametricLaunch p repairedCfg w) hcur rfl rfl
      (fun _ hp => by simp [parametricLaunch, segOf, idleSegment] at hp) rfl⟩
  | readyMul =>
    refine ⟨_, step.segment (l := parametricLaunch p repairedCfg w) (seg := multiplySeg p r.val)
      (mem := c.mem.setBlock r.val [0] (multiplyBlock p r.val c.mem)) hcur
      (by simp [parametricLaunch, segOf]) (by simp [multiplySeg])
      ?_ (by simp [multiplySeg])⟩
    intro q hq
    refine ⟨?_, hfree q⟩
    simp only [multiplySeg, Set.mem_union,
      multiplyReads, multiplyWrites, Set.mem_setOf_eq] at hq
    have hsp : q.space = .global r.val := hq.elim (·.1) (·.1)
    simp [AccessibleAt, Accessible, hsp, actor, Agent.rankOf]
  | waitPutLoad d idx hidx =>
    exact ⟨_, step.fire (l := parametricLaunch p repairedCfg w) hcur
      (by intro x hx; simp at hx; subst hx; exact withinSelf _)
      (FireGroup.cons
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, xAddr, actor, Agent.rankOf])
        (fun _ q _ _ => hfree q) (hnpend _)
        (Fire.load (actor r.val) (xAddr r.val idx) .plain) (FireGroup.nil _))⟩
  | waitPutStore d idx hidx =>
    exact ⟨_, step.fire (l := parametricLaunch p repairedCfg w) hcur
      (by intro x hx; simp at hx; subst hx; exact withinSelf _)
      (FireGroup.cons
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, gAddr, parametricLaunch, isSymm, repairedCfg])
        (fun _ q _ _ => hfree q) (hnpend _)
        (Fire.store (actor r.val) (gAddr d.val (r.val * p.shardLen + idx)) .plain
          (init.cell (xAddr r.val idx))) (FireGroup.nil _))⟩
  | waitRel q hq =>
    exact ⟨_, step.fire (l := parametricLaunch p repairedCfg w) hcur
      (by intro x hx; simp at hx; subst hx; exact withinSelf _)
      (FireGroup.cons
        (by intro _ q' _ hq'; simp [Event.accesses] at hq'; rcases hq' with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, readyAddr, parametricLaunch, isSymm, repairedCfg])
        (fun _ q' _ _ => hfree q') (hnpend _)
        (Fire.store (actor r.val) (readyAddr q.val r.val) (.atomic .sys .release) (.of .nat 1))
        (FireGroup.nil _))⟩
  | waitWait q hq =>
    exact (hnotW q hq rfl).elim

/-- UNSIGNED. Fault freedom of `parametricLaunch p repairedCfg w` across every reachable state. -/
theorem parametricLaunch_noFault (p : Params) (w : CellWrites) (init : DistState)
    (hFresh : FreshFlags p.W init) :
    ∀ cs f, Run (parametricLaunch p repairedCfg w) ((parametricLaunch p repairedCfg w).initial init) cs f →
      ¬ Fault (parametricLaunch p repairedCfg w) f := by
  intro cs f hrun hfault
  have inv := Inv.run hFresh hrun
  rcases hfault with ⟨a, cur, hpc, hnostep, hbad⟩ | ⟨o, ho, _⟩
  · obtain ⟨r, rfl⟩ := inv.agent_of_pc hpc
    have hph := inv.phase r
    rw [hpc] at hph
    cases hph with
    | readyPutLoad _ _ _ | readyPutStore _ _ _ | readyRel _ _ | readyWait _ _ | readyMul
    | waitPutLoad _ _ _ | waitPutStore _ _ _ | waitRel _ _ =>
      exact hnostep (inv_step_enabled_nonWait inv r (fun _ _ h => by rw [hpc] at h; cases h) (by simp [hpc]))
    | waitWait q hq =>
      have hfree : ∀ q', ¬ InFlight f.trace q' := not_inFlight_of_no_init inv.no_init
      have hnpend : ∀ x, ¬ PendingFence f.toMachine x := by
        intro x hpf
        rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho
      have hacc : (Event.wait (.word (readyAddr r.val q.val)) .eq 1 (.atomic .sys .acquire)).AccessibleBy
          (parametricLaunch p repairedCfg w).symm (actor r.val) := by
        intro _ q' _ hq'; simp [Event.accesses] at hq'; rcases hq' with ⟨_, rfl, _⟩
        simp [AccessibleAt, Accessible, readyAddr, parametricLaunch, isSymm, repairedCfg]
      have hrv := inv.ready_val r q (Ne.symm hq)
      by_cases hrel : releasedPeer q r (f.pc (actor q.val))
      · rw [if_pos hrel] at hrv
        apply hnostep
        have hfg : FireGroup (parametricLaunch p repairedCfg w) (actor r.val) f.toMachine
            [⟨actor r.val, .wait (.word (readyAddr r.val q.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩]
            ⟨f.mem, f.history ++ [Occurrence.issued (actor r.val)
              ⟨actor r.val, .wait (.word (readyAddr r.val q.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩],
              f.pending⟩ [some (.of .nat 1)] :=
          FireGroup.cons hacc (fun _ q' _ _ => hfree q') (hnpend _)
            (Fire.wait (actor r.val) (.word (readyAddr r.val q.val)) .eq 1 (.atomic .sys .acquire) 1
              (by rw [Machine.count?, hrv]; rfl) (by simp [Cmp.holds]))
            (FireGroup.nil _)
        exact ⟨_, step.fire (l := parametricLaunch p repairedCfg w) hpc
          (by intro x hx; simp at hx; subst hx; exact withinSelf _) hfg⟩
      · rw [if_neg hrel] at hrv
        apply hbad
        refine ⟨by intro x hx; simp at hx; subst hx; exact withinSelf _, ?_⟩
        exact ⟨[], _, [], f.toMachine, [], rfl, FireGroup.nil _, hacc, fun _ q' _ _ => hfree q',
          Or.inr ⟨.word (readyAddr r.val q.val), .eq, 1, .atomic .sys .acquire, 0, rfl, rfl,
            by rw [Machine.count?, hrv]; rfl, by simp [Cmp.holds]⟩⟩
  · rw [inv.pending_empty] at ho; cases ho

/-- UNSIGNED. Full `Safe` judgment (`SoundLaunch ∧ DRF ∧ ¬ Fault`) for `parametricLaunch p repairedCfg w`. -/
theorem parametricLaunch_safe (p : Params) (w : CellWrites) (init : DistState)
    (hFresh : FreshFlags p.W init) :
    Safe (parametricLaunch p repairedCfg w) init :=
  ⟨parametricLaunch_soundLaunch p repairedCfg w,
   parametricLaunch_drf p w init hFresh,
   parametricLaunch_noFault p w init hFresh⟩

/-- Remaining step budget for rank `r` (strictly decreasing on every step of `actor r`). -/
private def rankBudget (p : Params) (r : Fin p.W) : Option (Cursor PC) → Nat
  | some (.ready (.putLoad _ d idx)) =>
      4 * (p.W * p.shardLen - (d * p.shardLen + idx)) + 4 * p.W + 3
  | some (.waiting ⟨_, .access .load _ .plain, _⟩ [] k) =>
      match k [some (.of .nat 0)] with
      | .putStore _ d idx _ => 4 * (p.W * p.shardLen - (d * p.shardLen + idx)) + 4 * p.W + 2
      | _ => 0
  | some (.ready (.putStore _ d idx _)) =>
      4 * (p.W * p.shardLen - (d * p.shardLen + idx)) + 4 * p.W + 1
  | some (.waiting ⟨_, .access .store addr .plain, _⟩ [] _) =>
      4 * (p.W * p.shardLen - ((match addr.space with | .global d => d | _ => 0) * p.shardLen +
        (addr.offset - r.val * p.shardLen))) + 4 * p.W
  | some (.ready (.releasePeer _ q)) => 2 * (p.W - q) + 2 * p.W + 2
  | some (.waiting ⟨_, .access .store addr (.atomic _ _), _⟩ [] _) =>
      2 * (p.W - (match addr.space with | .global q => q | _ => 0)) + 2 * p.W + 1
  | some (.ready (.waitPeer _ q)) => 2 * (p.W - q) + 2
  | some (.waiting ⟨_, .wait (.word addr) _ _ _, _⟩ [] _) => 2 * (p.W - addr.offset) + 1
  | some (.ready (.multiply _)) => 1
  | _ => 0

private def totalBudget (p : Params) (c : Config PC) : Nat :=
  ∑ r : Fin p.W, rankBudget p r (c.pc (actor r.val))

private theorem sum_update_fin_lt {W : Nat} (f g : Fin W → Nat) (a : Fin W)
    (hother : ∀ i, i ≠ a → g i = f i) (hlt : g a < f a) :
    (∑ i : Fin W, g i) < ∑ i : Fin W, f i := by
  apply Finset.sum_lt_sum
  · intro i _
    by_cases h : i = a
    · subst h; exact Nat.le_of_lt hlt
    · rw [hother i h]
  · exact ⟨a, Finset.mem_univ a, hlt⟩

private theorem step_decreases_budget {p : Params} {w : CellWrites} {init : DistState}
    {c u : Config PC} {r : Fin p.W}
    (inv : Inv p init c) (hst : step (parametricLaunch p repairedCfg w) c (.agent (actor r.val)) u) :
    totalBudget p u < totalBudget p c := by
  have hlt : rankBudget p r (u.pc (actor r.val)) < rankBudget p r (c.pc (actor r.val)) := by
    cases hst with
    | @segment _ pc _ _ atPC _ _ _ _ =>
      have hph := inv.phase r; rw [atPC] at hph ⊢
      cases hph with
      | readyPutLoad d idx hidx =>
        simp only [Function.update_self, parametricLaunch, nextOf, Next.cursor, rankBudget]
        omega
      | readyPutStore d idx hidx =>
        simp only [Function.update_self, parametricLaunch, nextOf, Next.cursor, rankBudget, gAddr,
          Nat.add_sub_cancel_left]
        omega
      | readyRel q hq =>
        simp only [Function.update_self, parametricLaunch, nextOf, Next.cursor, rankBudget, readyAddr]
        omega
      | readyWait q hq =>
        simp only [Function.update_self, parametricLaunch, nextOf, Next.cursor, rankBudget, readyAddr]
        omega
      | readyMul =>
        simp only [Function.update_self, parametricLaunch, nextOf, Next.cursor, rankBudget]
        omega
    | @fire _ h t k final vs atPC _ events =>
      have hph := inv.phase r; rw [atPC] at hph ⊢
      cases hph with
      | waitPutLoad d idx hidx =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          simp only [Function.update_self, rankBudget]; omega
      | waitPutStore d idx hidx =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          simp only [Function.update_self]
          have hpos : d.val * p.shardLen + idx < p.W * p.shardLen := by
            have h1 : (d.val + 1) * p.shardLen ≤ p.W * p.shardLen := Nat.mul_le_mul_right _ d.isLt
            rw [Nat.add_mul, Nat.one_mul] at h1; omega
          unfold nextAfterPut
          split
          · rename_i h1
            simp only [rankBudget, gAddr, Nat.add_sub_cancel_left]; omega
          · rename_i h1
            split
            · rename_i h2
              simp only [rankBudget, gAddr, Nat.add_sub_cancel_left, Nat.add_mul, Nat.one_mul, Nat.add_zero]
              have : idx + 1 = p.shardLen := by omega
              omega
            · rename_i h2
              split
              · simp only [rankBudget, gAddr, Nat.add_sub_cancel_left]; omega
              · simp only [rankBudget, gAddr, Nat.add_sub_cancel_left]; omega
      | waitRel q hq =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          simp only [Function.update_self]
          have hqlt := q.isLt
          unfold nextAfterRelease repairedCfg; dsimp only
          split
          · rename_i h1
            have hgt := lt_nextPeer_succ r.val q.val
            simp only [rankBudget, readyAddr]; omega
          · simp only [Bool.false_eq_true, ↓reduceIte]
            split
            · simp only [rankBudget, readyAddr]; omega
            · simp only [rankBudget, readyAddr]; omega
      | waitWait q hq =>
        cases events with
        | cons _ _ _ fire rest =>
          cases rest; cases fire
          simp only [Function.update_self]
          have hqlt := q.isLt
          unfold nextAfterWait
          split
          · rename_i h1
            have hgt := lt_nextPeer_succ r.val q.val
            simp only [rankBudget, readyAddr]; omega
          · simp only [rankBudget, readyAddr]; omega
  apply sum_update_fin_lt _ _ r _ hlt
  intro r' hr'
  cases hst with
  | segment _ _ _ _ _ =>
    simp only [Function.update_of_ne (fun h => hr' (Fin.ext (actor_inj h)))]
  | fire _ _ _ =>
    simp only [Function.update_of_ne (fun h => hr' (Fin.ext (actor_inj h)))]

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 454).
Deadlock freedom (`CanCompleteFromEveryPrefix`): every reachable finite prefix of
`parametricLaunch p repairedCfg w` admits a finite continuation to completion. -/
theorem parametricLaunch_canCompleteFromEveryPrefix (p : Params) (w : CellWrites) (init : DistState)
    (hFresh : FreshFlags p.W init) :
    CanCompleteFromEveryPrefix (parametricLaunch p repairedCfg w) init := by
  intro cs c hrun
  have hinv := Inv.run hFresh hrun
  suffices ∀ n (c : Config PC), Inv p init c → totalBudget p c ≤ n →
      ∃ rest g, Run (parametricLaunch p repairedCfg w) c rest g ∧ Complete g from
    this (totalBudget p c) c hinv le_rfl
  intro n
  induction n with
  | zero =>
    intro c inv hbud
    refine ⟨[], c, .nil _, ?_, fun o ho => by rw [inv.pending_empty] at ho; cases ho⟩
    intro a
    by_cases ha : ∃ r : Fin p.W, a = actor r.val
    · obtain ⟨r, rfl⟩ := ha
      have h0 : rankBudget p r (c.pc (actor r.val)) = 0 := by
        have hle : rankBudget p r (c.pc (actor r.val)) ≤ totalBudget p c :=
          Finset.single_le_sum (f := fun i : Fin p.W => rankBudget p i (c.pc (actor i.val)))
            (fun _ _ => Nat.zero_le _) (Finset.mem_univ r)
        omega
      have hph := inv.phase r
      generalize hcur : c.pc (actor r.val) = cur at hph h0 ⊢
      cases hph with
      | finished => rfl
      | readyPutLoad _ _ _ | waitPutLoad _ _ _ | readyPutStore _ _ _
      | readyRel _ _ | waitRel _ _ | readyWait _ _ | waitWait _ _ | readyMul =>
        simp [rankBudget] at h0
      | waitPutStore _ _ _ =>
        have := p.posW; simp [rankBudget] at h0; omega
    · push Not at ha; exact inv.other_none a ha
  | succ k ih =>
    intro c inv hbud
    by_cases hcomp : ∀ r : Fin p.W, c.pc (actor r.val) = none
    · refine ⟨[], c, .nil _, ?_, fun o ho => by rw [inv.pending_empty] at ho; cases ho⟩
      intro a
      by_cases ha : ∃ r : Fin p.W, a = actor r.val
      · obtain ⟨r, rfl⟩ := ha; exact hcomp r
      · push Not at ha; exact inv.other_none a ha
    · -- Some rank is not finished; either some rank is non-waitWait (enabled unconditionally),
      -- or every non-finished rank is waitWait (so all ranks finished releasePeer, hence enabled!).
      push Not at hcomp
      obtain ⟨r₀, hr₀⟩ := hcomp
      by_cases hnonW : ∃ r : Fin p.W, c.pc (actor r.val) ≠ none ∧
          ∀ (q : Fin p.W) (_ : q ≠ r), c.pc (actor r.val) ≠ some (.waiting
            ⟨actor r.val, .wait (.word (readyAddr r.val q.val)) .eq 1 (.atomic .sys .acquire), .noValue⟩ []
            fun _ => nextAfterWait p r.val q.val)
      · obtain ⟨r, hne, hnw⟩ := hnonW
        obtain ⟨u, hst⟩ := inv_step_enabled_nonWait inv r hnw hne
        have hlt := step_decreases_budget inv hst
        obtain ⟨rest, g, hrest, hdone⟩ := ih u (inv.step hst) (by omega)
        exact ⟨.agent (actor r.val) :: rest, g, .cons hst hrest, hdone⟩
      · -- Every non-finished rank is waitWait, so every rank has released all peers!
        have hallRel : ∀ s d : Fin p.W, d ≠ s → releasedPeer s d (c.pc (actor s.val)) := by
          intro s d _
          have hps := inv.phase s
          generalize hcs : c.pc (actor s.val) = cs_cur at hps ⊢
          cases hps with
          | finished | waitWait _ _ => simp [releasedPeer]
          | readyPutLoad _ _ _ | waitPutLoad _ _ _ | readyPutStore _ _ _ | waitPutStore _ _ _
          | readyRel _ _ | waitRel _ _ | readyWait _ _ | readyMul =>
            exfalso
            apply hnonW
            exact ⟨s, by rw [hcs]; simp, fun q _ h => by rw [hcs] at h; cases h⟩
        have hpr := inv.phase r₀
        generalize hcr : c.pc (actor r₀.val) = cr_cur at hpr hr₀
        cases hpr with
        | finished => exact (hr₀ rfl).elim
        | waitWait q hq =>
          have hrv := inv.ready_val r₀ q (Ne.symm hq)
          rw [if_pos (hallRel q r₀ (Ne.symm hq))] at hrv
          have hfree : ∀ q', ¬ InFlight c.trace q' := not_inFlight_of_no_init inv.no_init
          have hnpend : ∀ x, ¬ PendingFence c.toMachine x := by
            intro x hpf
            rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [inv.pending_empty] at ho <;> cases ho
          have hacc : (Event.wait (.word (readyAddr r₀.val q.val)) .eq 1 (.atomic .sys .acquire)).AccessibleBy
              (parametricLaunch p repairedCfg w).symm (actor r₀.val) := by
            intro _ q' _ hq'; simp [Event.accesses] at hq'; rcases hq' with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, readyAddr, parametricLaunch, isSymm, repairedCfg]
          have hst : step (parametricLaunch p repairedCfg w) c (.agent (actor r₀.val)) _ :=
            step.fire (l := parametricLaunch p repairedCfg w) hcr
              (by intro x hx; simp at hx; subst hx; exact withinSelf _)
              (FireGroup.cons hacc (fun _ q' _ _ => hfree q') (hnpend _)
                (Fire.wait (actor r₀.val) (.word (readyAddr r₀.val q.val)) .eq 1 (.atomic .sys .acquire) 1
                  (by rw [Machine.count?, hrv]; rfl) (by simp [Cmp.holds]))
                (FireGroup.nil _))
          have hlt := step_decreases_budget inv hst
          obtain ⟨rest, g, hrest, hdone⟩ := ih _ (inv.step hst) (by omega)
          exact ⟨.agent (actor r₀.val) :: rest, g, .cons hst hrest, hdone⟩
        | readyPutLoad _ _ _ | waitPutLoad _ _ _ | readyPutStore _ _ _ | waitPutStore _ _ _
        | readyRel _ _ | waitRel _ _ | readyWait _ _ | readyMul =>
          exfalso; apply hnonW
          exact ⟨r₀, by rw [hcr]; simp, fun q _ h => by rw [hcr] at h; cases h⟩

/-- UNSIGNED. Existence of a complete, race-free run (`Completes`) for `parametricLaunch p repairedCfg w`. -/
theorem parametricLaunch_completes (p : Params) (w : CellWrites) (init : DistState)
    (hFresh : FreshFlags p.W init) :
    Completes (parametricLaunch p repairedCfg w) init := by
  obtain ⟨cs, f, hrun, hdone⟩ :=
    parametricLaunch_canCompleteFromEveryPrefix p w init hFresh [] _ (.nil _)
  exact ⟨cs, f, hrun, hdone, parametricLaunch_drf p w init hFresh cs f hrun⟩

/-- UNSIGNED. Exact-real grouped GEMM output postcondition for `parametricLaunch`. -/
def OutputPost (p : Params) (init : DistState) (bk : Nat) (posBk : 0 < bk) (f : Config PC) : Prop :=
  (∀ (r : Fin p.W) (t : Fin p.M) (n : Fin p.N),
    f.mem.cell (yAddr r.val (t.val * p.N + n.val)) =
      MemCell.of .fp16 (some (MoeAGGroupGemm.expected (p.toShape bk posBk) (xTensor p init) r
        (wTensor p init r) p.expertOf t n.val))) ∧
  (∀ (d s : Fin p.W), d ≠ s → f.mem.cell (readyAddr d.val s.val) = .of .nat 1)

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 453).
Headline `ImplementsAll` theorem: under EVERY interleaving of all `W` ranks,
`parametricLaunch p repairedCfg w` is `Safe` (`SoundLaunch ∧ DRF ∧ ¬ Fault`) and every completed
run computes exact `MoeAGGroupGemm.expected` at every `(r, t, n)` cell of `"Y"` and sets all
`"Ready"` flags to `1`. -/
theorem parametricLaunch_implementsAll (p : Params) (w : CellWrites) (init : DistState)
    (hFresh : FreshFlags p.W init) (bk : Nat) (posBk : 0 < bk) :
    ImplementsAll (parametricLaunch p repairedCfg w) init (OutputPost p init bk posBk) := by
  refine ⟨parametricLaunch_safe p w init hFresh, fun cs f hrun hdone => ?_⟩
  have inv := Inv.run hFresh hrun
  refine ⟨fun r t n => ?_, fun d s hne => ?_⟩
  · have hmul : mulDone (f.pc (actor r.val)) := by rw [hdone.1 (actor r.val)]; trivial
    rw [inv.y_val r hmul t n, expectedVal_eq_expected p init bk posBk r t n]
  · have hrv := inv.ready_val d s hne
    rw [hdone.1 (actor s.val)] at hrv
    simpa [releasedPeer] using hrv

/-! ## 7. Single-change negative controls (symbolic for all `2 ≤ W` + concrete stale witness) -/

/-- Generic HB closure helper: if no event of an agent in `P` can ever produce a cross-`P`
synchronization edge, then `HB` never leaves `P`. -/
private theorem no_hb_out_of_pred {l : Launch PC} {h : History} {p : Addr}
    (P : Agent → Prop)
    (hActor : ∀ y ∈ h, ∀ eb, y.event? = some eb → y.program? = some eb.1)
    (hClosed : ∀ x ∈ h, ∀ a, x.program? = some a → P a →
      (∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ t, ea.2 ≠ .initiate t) ∧
        (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
          ea.2.releaseOf? = some (c, m) → eb.2.acquireOf? = some (c, m') →
          Mode.Pairs l.reach p ea.1 eb.1 m m' →
          (∃ y ∈ h, y.event? = some eb) → P eb.1)) ∧
      (∀ b t st, x ≠ .delivered b t st))
    {i j : Nat} {xi xj : Occurrence} {a : Agent}
    (hi : h[i]? = some xi) (hpi : xi.program? = some a) (hPa : P a)
    (hj : h[j]? = some xj) (hHB : HB l h p i j) :
    ∃ b, xj.program? = some b ∧ P b := by
  have step_closed : ∀ {u v : Nat} {xu xv : Occurrence} {au : Agent},
      h[u]? = some xu → xu.program? = some au → P au → h[v]? = some xv →
      DirectHB l h p u v → ∃ av, xv.program? = some av ∧ P av := by
    intro u v xu xv au hu hpu hPau hv d
    rcases d with ⟨x, y, hx, hy, -, hEdge⟩
    rw [hu] at hx; cases hx
    rw [hv] at hy; cases hy
    have hcl := hClosed xu (List.mem_of_getElem? hu) au hpu hPau
    rcases hEdge with ⟨c, hpx, hpy⟩ | hRound | ⟨c, t, hInit, _⟩ |
      ⟨ea, eb, c, m, hEv, hEvY, hRel, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpu] at hpx; cases hpx; exact ⟨au, hpy, hPau⟩
    · rcases hRound with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hu] at hAt; have hBump := (hcl.1 _ hAt).2.1; simp [Event.bump?] at hBump
    · exact absurd rfl ((hcl.1 _ hInit).2.2.1 t)
    · obtain ⟨c', m1, m2, hr1, ha1, hPairs⟩ := hSync
      have hPb := (hcl.1 ea hEv).2.2.2 c' m1 m2 eb hr1 ha1 hPairs ⟨xv, List.mem_of_getElem? hv, hEvY⟩
      exact ⟨eb.1, hActor xv (List.mem_of_getElem? hv) eb hEvY, hPb⟩
    · rcases hCount with ⟨_, _, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hu] at hAt; have := (hcl.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, t, st, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca t st)
    · rcases hQuiet with ⟨ca, t, st, _, _, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca t st)
  induction hHB generalizing xj with
  | single d => exact step_closed hi hpi hPa hj d
  | tail _ d ih =>
    rename_i u v _
    have hmem : h[u]?.isSome := by
      rcases d with ⟨x, _, hx, _⟩; simp [hx]
    cases hu : h[u]? with
    | none => simp [hu] at hmem
    | some xu =>
      obtain ⟨au, hpu, hPau⟩ := ih hu
      exact step_closed hu hpu hPau hj d

/-- Run rank `r` alone through one `putLoad` + `putStore` cell. -/
private theorem step_put_cell {p : Params} {cfg : LaunchCfg} {w : CellWrites}
    {c : Config PC} {r d idx : Nat}
    (hsymm : cfg.symmHeap = true)
    (hpc : c.pc (actor r) = some (.ready (.putLoad r d idx)))
    (hpend : c.pending = [])
    (hno : ∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) :
    ∃ cs u, Run (parametricLaunch p cfg w) c cs u ∧
      u.pc = Function.update c.pc (actor r) (some (.ready (nextAfterPut p r d idx))) ∧
      u.pending = [] ∧
      (∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
      (∃ iStore, u.history[iStore]? = some (.issued (actor r)
        ⟨actor r, .access .store (gAddr d (r * p.shardLen + idx)) .plain,
          .store (c.mem.cell (xAddr r idx))⟩) ∧ c.history.length ≤ iStore) ∧
      (∀ q, q ≠ gAddr d (r * p.shardLen + idx) → u.mem.cell q = c.mem.cell q) ∧
      u.mem.cell (gAddr d (r * p.shardLen + idx)) = c.mem.cell (xAddr r idx) ∧
      (∀ x ∈ u.history, x ∈ c.history ∨ x.program? = some (actor r) ∧
        (∀ ea, x.event? = some ea → ea.1 = actor r ∧
          (∀ ctr m, ea.2.releaseOf? = some (ctr, m) → m = .plain) ∧
          (∀ ctr m, ea.2.acquireOf? = some (ctr, m) → m = .plain) ∧
          ea.2.bump? = none ∧ ∀ t, ea.2 ≠ .initiate t) ∧
        (∀ b t st, x ≠ .delivered b t st)) ∧
      (∀ k < c.history.length, u.history[k]? = c.history[k]?) := by
  have hnpend : ∀ (m : Machine) x, m.pending = [] → ¬ PendingFence m x := by
    intro m x hp hpf
    rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hp] at ho <;> cases ho
  set c1 : Config PC := { c with
    history := c.history ++ [Occurrence.segment (actor r) ∅ ∅]
    pc := Function.update c.pc (actor r) (some (.waiting
      ⟨actor r, .access .load (xAddr r idx) .plain, .noValue⟩ []
      fun vs => match vs with | [some v] => .putStore r d idx v | _ => .multiply r)) }
  have s1 : step (parametricLaunch p cfg w) c (.agent (actor r)) c1 :=
    step.segment (l := parametricLaunch p cfg w) hpc rfl rfl (fun _ hp => by simp [parametricLaunch, segOf, idleSegment] at hp) rfl
  have hno1 : ∀ x ∈ c1.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t; simp only [c1, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hno x hx a t
    · simp [Occurrence.event?]
  set c2 : Config PC := {
    mem := c.mem
    history := c1.history ++ [Occurrence.issued (actor r) ⟨actor r, .access .load (xAddr r idx) .plain, .noValue⟩]
    pending := c.pending
    pc := Function.update c1.pc (actor r) (some (.ready (.putStore r d idx (c.mem.cell (xAddr r idx))))) }
  have s2 : step (parametricLaunch p cfg w) c1 (.agent (actor r)) c2 :=
    step.fire (l := parametricLaunch p cfg w) (a := actor r)
      (k := fun vs => match vs with | [some v] => .putStore r d idx v | _ => .multiply r)
      (by simp [c1]) (by intro x hx; simp at hx; subst hx; exact withinSelf _)
      (FireGroup.cons
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, xAddr, actor, Agent.rankOf])
        (fun _ q _ _ => not_inFlight_of_no_init hno1 q) (hnpend _ _ hpend)
        (Fire.load (actor r) (xAddr r idx) .plain) (FireGroup.nil _))
  have hno2 : ∀ x ∈ c2.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t; simp only [c2, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hno1 x hx a t
    · simp [Occurrence.event?]
  set c3 : Config PC := {
    mem := c.mem
    history := c2.history ++ [Occurrence.segment (actor r) ∅ ∅]
    pending := c.pending
    pc := Function.update c2.pc (actor r) (some (.waiting
      ⟨actor r, .access .store (gAddr d (r * p.shardLen + idx)) .plain,
        .store (c.mem.cell (xAddr r idx))⟩ []
      fun _ => nextAfterPut p r d idx)) }
  have s3 : step (parametricLaunch p cfg w) c2 (.agent (actor r)) c3 :=
    step.segment (l := parametricLaunch p cfg w)
      (pc := .putStore r d idx (c.mem.cell (xAddr r idx)))
      (seg := idleSegment (actor r)) (by simp [c2]) rfl rfl (fun _ hp => by rcases hp with h | h <;> cases h) rfl
  have hno3 : ∀ x ∈ c3.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t; simp only [c3, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hno2 x hx a t
    · simp [Occurrence.event?]
  set u : Config PC := {
    mem := w.put c.mem (gAddr d (r * p.shardLen + idx)) (c.mem.cell (xAddr r idx))
    history := c3.history ++ [Occurrence.issued (actor r)
      ⟨actor r, .access .store (gAddr d (r * p.shardLen + idx)) .plain,
        .store (c.mem.cell (xAddr r idx))⟩]
    pending := c.pending
    pc := Function.update c3.pc (actor r) (some (.ready (nextAfterPut p r d idx))) }
  have s4 : step (parametricLaunch p cfg w) c3 (.agent (actor r)) u :=
    step.fire (l := parametricLaunch p cfg w) (a := actor r)
      (k := fun _ => nextAfterPut p r d idx)
      (by simp [c3]) (by intro x hx; simp at hx; subst hx; exact withinSelf _)
      (FireGroup.cons
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, gAddr, parametricLaunch, isSymm, hsymm])
        (fun _ q _ _ => not_inFlight_of_no_init hno3 q) (hnpend _ _ hpend)
        (Fire.store (actor r) (gAddr d (r * p.shardLen + idx)) .plain (c.mem.cell (xAddr r idx))) (FireGroup.nil _))
  refine ⟨[_, _, _, _], u, .cons s1 (.cons s2 (.cons s3 (.cons s4 (.nil _)))), ?_, hpend, ?_,
    ⟨c3.history.length, by simp [u], by simp [c3, c2, c1]⟩,
    fun q hne => w.read_other _ _ _ _ hne, w.read_same _ _ _, ?_, ?_⟩
  · funext a; by_cases h : a = actor r <;> simp [u, c3, c2, c1, h]
  · intro x hx a t; simp only [u, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hno3 x hx a t
    · simp [Occurrence.event?]
  · intro x hx
    simp only [u, c3, c2, c1, List.mem_append, List.mem_singleton] at hx
    rcases hx with (((hx | rfl) | rfl) | rfl) | rfl
    · exact Or.inl hx
    · exact Or.inr ⟨rfl, (fun _ h => by cases h), (fun _ _ _ h => by cases h)⟩
    · refine Or.inr ⟨rfl, fun ea h => ?_, fun _ _ _ h => by cases h⟩
      simp only [Occurrence.event?, Option.some.injEq] at h; subst h
      exact ⟨rfl, fun _ _ hr => by simp [Event.releaseOf?, AccessKind.writes] at hr,
        fun _ _ ha => by simp [Event.acquireOf?, AccessKind.reads] at ha; exact ha.2.symm,
        rfl, fun _ hc => by cases hc⟩
    · exact Or.inr ⟨rfl, (fun _ h => by cases h), (fun _ _ _ h => by cases h)⟩
    · refine Or.inr ⟨rfl, fun ea h => ?_, fun _ _ _ h => by cases h⟩
      simp only [Occurrence.event?, Option.some.injEq] at h; subst h
      exact ⟨rfl, fun _ _ hr => by simp [Event.releaseOf?, AccessKind.writes] at hr; exact hr.2.symm,
        fun _ _ ha => by simp [Event.acquireOf?, AccessKind.reads] at ha,
        rfl, fun _ hc => by cases hc⟩
  · intro k hk
    simp only [u, c3, c2, c1, List.append_assoc]
    rw [List.getElem?_append_left hk]

/-- Run rank `r` through all remaining `putLoad` cells starting from `(d, idx)`. -/
private theorem run_rank_puts {p : Params} {cfg : LaunchCfg} {w : CellWrites}
    (hsymm : cfg.symmHeap = true) (r : Nat) (_hr : r < p.W) :
    ∀ n (d idx : Nat) (c : Config PC),
      d < p.W → idx < p.shardLen →
      (p.W - d) * p.shardLen - idx ≤ n →
      c.pc (actor r) = some (.ready (.putLoad r d idx)) →
      c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      ∃ cs u, Run (parametricLaunch p cfg w) c cs u ∧
        u.pc = Function.update c.pc (actor r)
          (some (.ready (if nextPeer r 0 < p.W then .releasePeer r (nextPeer r 0) else .multiply r))) ∧
        u.pending = [] ∧
        (∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        (∀ x ∈ u.history, x ∈ c.history ∨ x.program? = some (actor r) ∧
          (∀ ea, x.event? = some ea → ea.1 = actor r ∧
            (∀ ctr m, ea.2.releaseOf? = some (ctr, m) → m = .plain) ∧
            (∀ ctr m, ea.2.acquireOf? = some (ctr, m) → m = .plain) ∧
            ea.2.bump? = none ∧ ∀ t, ea.2 ≠ .initiate t) ∧
          (∀ b t st, x ≠ .delivered b t st)) ∧
        (∀ k < c.history.length, u.history[k]? = c.history[k]?) ∧
        (∀ q, q.region ≠ ("G" : RegionName) → u.mem.cell q = c.mem.cell q) ∧
        (∀ d' idx', d' < p.W → idx' < p.shardLen →
          d * p.shardLen + idx ≤ d' * p.shardLen + idx' →
          ∃ iSt, u.history[iSt]? = some (.issued (actor r)
            ⟨actor r, .access .store (gAddr d' (r * p.shardLen + idx')) .plain,
              .store (c.mem.cell (xAddr r idx'))⟩) ∧ c.history.length ≤ iSt) := by
  intro n
  induction n with
  | zero =>
    intro d idx c hd hidx hle
    have hpos : 0 < (p.W - d) * p.shardLen - idx := by
      have : 1 * p.shardLen ≤ (p.W - d) * p.shardLen := Nat.mul_le_mul_right _ (by omega)
      omega
    omega
  | succ k ih =>
    intro d idx c hd hidx hle hpc hpend hno
    obtain ⟨cs1, c1, hrun1, hpc1, hpend1, hno1, ⟨iSt1, hiSt1, hiSt1Ge⟩, hmem1, _, hhist1, hpref1⟩ :=
      step_put_cell (p := p) (cfg := cfg) (w := w) hsymm hpc hpend hno
    have hnonG1 : ∀ q, q.region ≠ ("G" : RegionName) → c1.mem.cell q = c.mem.cell q := fun q hq =>
      hmem1 q (fun heq => hq (by rw [heq]; rfl))
    have hlen1 : c.history.length ≤ c1.history.length := by
      have := (List.getElem?_eq_some_iff.mp hiSt1).1; omega
    have hiSt1Lt : iSt1 < c1.history.length := (List.getElem?_eq_some_iff.mp hiSt1).1
    unfold nextAfterPut at hpc1
    split at hpc1
    · rename_i h1
      have hpc1' : c1.pc (actor r) = some (.ready (.putLoad r d (idx + 1))) := by simp [hpc1]
      obtain ⟨cs2, u, hrun2, hpc2, hpend2, hno2, hhist2, hpref2, hnonG2, hst2⟩ :=
        ih d (idx + 1) c1 hd h1 (by omega) hpc1' hpend1 hno1
      refine ⟨cs1 ++ cs2, u, run_trans hrun1 hrun2, ?_, hpend2, hno2, ?_, ?_, ?_, ?_⟩
      · funext a; by_cases ha : a = actor r
        · subst ha; simp [hpc2]
        · simp [hpc2, hpc1, ha]
      · intro x hx; rcases hhist2 x hx with h | h
        · exact hhist1 x h
        · exact Or.inr h
      · intro m hm; rw [hpref2 m (by omega), hpref1 m hm]
      · intro q hq; rw [hnonG2 q hq, hnonG1 q hq]
      · intro d' idx' hd' hidx' hord
        by_cases heq : d' * p.shardLen + idx' = d * p.shardLen + idx
        · have hdd : d' = d := by
            have q1 : (d' * p.shardLen + idx') / p.shardLen = d' := by
              rw [Nat.mul_comm, Nat.mul_add_div p.posShardLen, Nat.div_eq_of_lt hidx', Nat.add_zero]
            have q2 : (d * p.shardLen + idx) / p.shardLen = d := by
              rw [Nat.mul_comm, Nat.mul_add_div p.posShardLen, Nat.div_eq_of_lt hidx, Nat.add_zero]
            rw [← q1, ← q2, heq]
          have hii : idx' = idx := by rw [hdd] at heq; omega
          subst hdd hii
          exact ⟨iSt1, by rw [hpref2 iSt1 hiSt1Lt]; exact hiSt1, hiSt1Ge⟩
        · obtain ⟨iSt, hiSt, hiGe⟩ := hst2 d' idx' hd' hidx' (by omega)
          rw [hnonG1 (xAddr r idx') (by simp [xAddr])] at hiSt
          exact ⟨iSt, hiSt, by omega⟩
    · rename_i h1
      split at hpc1
      · rename_i h2
        have hpc1' : c1.pc (actor r) = some (.ready (.putLoad r (d + 1) 0)) := by simp [hpc1]
        have hbound : (p.W - (d + 1)) * p.shardLen - 0 ≤ k := by
          have hsub : p.W - d = (p.W - (d + 1)) + 1 := by omega
          rw [hsub, Nat.add_mul, Nat.one_mul] at hle
          have : idx + 1 = p.shardLen := by omega
          omega
        obtain ⟨cs2, u, hrun2, hpc2, hpend2, hno2, hhist2, hpref2, hnonG2, hst2⟩ :=
          ih (d + 1) 0 c1 h2 p.posShardLen hbound hpc1' hpend1 hno1
        refine ⟨cs1 ++ cs2, u, run_trans hrun1 hrun2, ?_, hpend2, hno2, ?_, ?_, ?_, ?_⟩
        · funext a; by_cases ha : a = actor r
          · subst ha; simp [hpc2]
          · simp [hpc2, hpc1, ha]
        · intro x hx; rcases hhist2 x hx with h | h
          · exact hhist1 x h
          · exact Or.inr h
        · intro m hm; rw [hpref2 m (by omega), hpref1 m hm]
        · intro q hq; rw [hnonG2 q hq, hnonG1 q hq]
        · intro d' idx' hd' hidx' hord
          by_cases heq : d' * p.shardLen + idx' = d * p.shardLen + idx
          · have hdd : d' = d := by
              have q1 : (d' * p.shardLen + idx') / p.shardLen = d' := by
                rw [Nat.mul_comm, Nat.mul_add_div p.posShardLen, Nat.div_eq_of_lt hidx', Nat.add_zero]
              have q2 : (d * p.shardLen + idx) / p.shardLen = d := by
                rw [Nat.mul_comm, Nat.mul_add_div p.posShardLen, Nat.div_eq_of_lt hidx, Nat.add_zero]
              rw [← q1, ← q2, heq]
            have hii : idx' = idx := by rw [hdd] at heq; omega
            subst hdd hii
            exact ⟨iSt1, by rw [hpref2 iSt1 hiSt1Lt]; exact hiSt1, hiSt1Ge⟩
          · have hnext : (d + 1) * p.shardLen + 0 ≤ d' * p.shardLen + idx' := by
              rw [Nat.add_mul, Nat.one_mul, Nat.add_zero]
              have : idx + 1 = p.shardLen := by omega
              omega
            obtain ⟨iSt, hiSt, hiGe⟩ := hst2 d' idx' hd' hidx' hnext
            rw [hnonG1 (xAddr r idx') (by simp [xAddr])] at hiSt
            exact ⟨iSt, hiSt, by omega⟩
      · rename_i h2
        refine ⟨cs1, c1, hrun1, hpc1, hpend1, hno1, hhist1, hpref1, hnonG1, ?_⟩
        intro d' idx' hd' hidx' hord
        have hdd : d' = d := by
          have : d' ≤ d := by omega
          by_contra hne
          have hlt : d' + 1 ≤ d := by omega
          have hm : (d' + 1) * p.shardLen ≤ d * p.shardLen := Nat.mul_le_mul_right _ hlt
          rw [Nat.add_mul, Nat.one_mul] at hm; omega
        have hii : idx' = idx := by rw [hdd] at hord; omega
        subst hdd hii
        exact ⟨iSt1, hiSt1, hiSt1Ge⟩

/-- Run rank `r` through all remaining `releasePeer` steps. -/
private theorem run_rank_releases {p : Params} {cfg : LaunchCfg} {w : CellWrites}
    (hsymm : cfg.symmHeap = true) (r : Nat) :
    ∀ n (q : Nat) (c : Config PC),
      q < p.W → p.W - q ≤ n →
      c.pc (actor r) = some (.ready (.releasePeer r q)) →
      c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      ∃ cs u, Run (parametricLaunch p cfg w) c cs u ∧
        u.pc = Function.update c.pc (actor r) (some (.ready
          (if cfg.dropWait then .multiply r
           else if nextPeer r 0 < p.W then .waitPeer r (nextPeer r 0) else .multiply r))) ∧
        u.pending = [] ∧
        (∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        (∀ x ∈ u.history, x ∈ c.history ∨ x.program? = some (actor r) ∧
          (∀ ea, x.event? = some ea → ea.1 = actor r ∧
            (∀ ctr m, ea.2.releaseOf? = some (ctr, m) → cfg.signalOrder = .relaxed →
              m = .plain ∨ m = .atomic cfg.flagScope .relaxed) ∧
            (∀ ctr m, ea.2.acquireOf? = some (ctr, m) → m = .plain) ∧
            ea.2.bump? = none ∧ ∀ t, ea.2 ≠ .initiate t) ∧
          (∀ b t st, x ≠ .delivered b t st)) ∧
        (∀ k < c.history.length, u.history[k]? = c.history[k]?) ∧
        (∀ q', q' ≠ r → q ≤ q' → q' < p.W → u.mem.cell (readyAddr q' r) = .of .nat 1) ∧
        (∀ addr, (∀ q', q ≤ q' → addr ≠ readyAddr q' r) → u.mem.cell addr = c.mem.cell addr) := by
  intro n
  induction n with
  | zero => intro q _ hq hle; omega
  | succ k ih =>
    intro q c hq hle hpc hpend hno
    have hnpend : ∀ (m : Machine) x, m.pending = [] → ¬ PendingFence m x := by
      intro m x hp hpf
      rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hp] at ho <;> cases ho
    set c1 : Config PC := { c with
      history := c.history ++ [Occurrence.segment (actor r) ∅ ∅]
      pc := Function.update c.pc (actor r) (some (.waiting
        ⟨actor r, .access .store (readyAddr q r) (.atomic cfg.flagScope cfg.signalOrder),
          .store (.of .nat 1)⟩ []
        fun _ => nextAfterRelease p cfg r q)) }
    have s1 : step (parametricLaunch p cfg w) c (.agent (actor r)) c1 :=
      step.segment (l := parametricLaunch p cfg w) hpc rfl rfl (fun _ hp => by simp [parametricLaunch, segOf, idleSegment] at hp) rfl
    have hno1 : ∀ x ∈ c1.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
      intro x hx a t; simp only [c1, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hno x hx a t
      · simp [Occurrence.event?]
    set c2 : Config PC := {
      mem := w.put c.mem (readyAddr q r) (.of .nat 1)
      history := c1.history ++ [Occurrence.issued (actor r)
        ⟨actor r, .access .store (readyAddr q r) (.atomic cfg.flagScope cfg.signalOrder),
          .store (.of .nat 1)⟩]
      pending := c.pending
      pc := Function.update c1.pc (actor r) (some (.ready (nextAfterRelease p cfg r q))) }
    have s2 : step (parametricLaunch p cfg w) c1 (.agent (actor r)) c2 :=
      step.fire (l := parametricLaunch p cfg w) (a := actor r)
        (k := fun _ => nextAfterRelease p cfg r q)
        (by simp [c1]) (by intro x hx; simp at hx; subst hx; exact withinSelf _)
        (FireGroup.cons
          (by intro _ q' _ hq'; simp [Event.accesses] at hq'; rcases hq' with ⟨_, rfl, _⟩
              simp [AccessibleAt, Accessible, readyAddr, parametricLaunch, isSymm, hsymm])
          (fun _ q' _ _ => not_inFlight_of_no_init hno1 q') (hnpend _ _ hpend)
          (Fire.store (actor r) (readyAddr q r) (.atomic cfg.flagScope cfg.signalOrder) (.of .nat 1))
          (FireGroup.nil _))
    have hno2 : ∀ x ∈ c2.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
      intro x hx a t; simp only [c2, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hno1 x hx a t
      · simp [Occurrence.event?]
    have hhist2 : ∀ x ∈ c2.history, x ∈ c.history ∨ x.program? = some (actor r) ∧
        (∀ ea, x.event? = some ea → ea.1 = actor r ∧
          (∀ ctr m, ea.2.releaseOf? = some (ctr, m) → cfg.signalOrder = .relaxed →
            m = .plain ∨ m = .atomic cfg.flagScope .relaxed) ∧
          (∀ ctr m, ea.2.acquireOf? = some (ctr, m) → m = .plain) ∧
          ea.2.bump? = none ∧ ∀ t, ea.2 ≠ .initiate t) ∧
        (∀ b t st, x ≠ .delivered b t st) := by
      intro x hx; simp only [c2, c1, List.mem_append, List.mem_singleton] at hx
      rcases hx with (hx | rfl) | rfl
      · exact Or.inl hx
      · exact Or.inr ⟨rfl, (fun _ h => by cases h), (fun _ _ _ h => by cases h)⟩
      · refine Or.inr ⟨rfl, fun ea h => ?_, fun _ _ _ h => by cases h⟩
        simp only [Occurrence.event?, Option.some.injEq] at h; subst h
        refine ⟨rfl, fun _ _ hr hrel => ?_,
          fun _ _ ha => by simp [Event.acquireOf?, AccessKind.reads] at ha,
          rfl, fun _ hc => by cases hc⟩
        simp only [Event.releaseOf?, AccessKind.writes, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hr
        exact Or.inr (hr.2.symm.trans (by rw [hrel]))
    have hpref2 : ∀ m < c.history.length, c2.history[m]? = c.history[m]? := by
      intro m hm; simp only [c2, c1, List.append_assoc]; rw [List.getElem?_append_left hm]
    have hframe2 : ∀ addr, (∀ q', q ≤ q' → addr ≠ readyAddr q' r) → c2.mem.cell addr = c.mem.cell addr :=
      fun addr ha => w.read_other _ _ _ _ (ha q le_rfl)
    have hrun12 : Run (parametricLaunch p cfg w) c [_, _] c2 := .cons s1 (.cons s2 (.nil _))
    by_cases hnext : nextPeer r (q + 1) < p.W
    · have hgt := lt_nextPeer_succ r q
      have hpc2 : c2.pc (actor r) = some (.ready (.releasePeer r (nextPeer r (q + 1)))) := by
        simp [c2, nextAfterRelease, hnext]
      obtain ⟨cs3, u, hrun3, hpc3, hpend3, hno3, hhist3, hpref3, hready3, hframe3⟩ :=
        ih (nextPeer r (q + 1)) c2 hnext (by omega) hpc2 hpend hno2
      refine ⟨[_, _] ++ cs3, u, run_trans hrun12 hrun3, ?_, hpend3, hno3, ?_, ?_, ?_, ?_⟩
      · funext a; by_cases ha : a = actor r
        · subst ha; simp [hpc3]
        · simp [hpc3, c2, c1, ha]
      · intro x hx; rcases hhist3 x hx with h | h
        · exact hhist2 x h
        · exact Or.inr h
      · intro m hm
        have hm2 : m < c2.history.length := by simp [c2, c1]; omega
        rw [hpref3 m hm2, hpref2 m hm]
      · intro q' hq'ne hle' hq'lt
        by_cases hqq' : q' = q
        · subst hqq'
          rw [hframe3 (readyAddr q' r) (fun q'' hge heq => by
            have := lt_nextPeer_succ r q'
            have hqeq : q' = q'' := Space.global.inj (congrArg Addr.space heq)
            omega)]
          exact w.read_same _ _ _
        · have hge : nextPeer r (q + 1) ≤ q' := by unfold nextPeer; split <;> omega
          exact hready3 q' hq'ne hge hq'lt
      · intro addr ha
        rw [hframe3 addr (fun q' hge => ha q' (by omega)), hframe2 addr ha]
    · refine ⟨[_, _], c2, hrun12, ?_, hpend, hno2, hhist2, hpref2, ?_, hframe2⟩
      · funext a; by_cases ha : a = actor r <;> simp [c2, c1, nextAfterRelease, hnext, ha]
      · intro q' hq'ne hle' hq'lt
        have hqq' : q' = q := by
          by_contra hne'
          have : nextPeer r (q + 1) ≤ q' := by unfold nextPeer; split <;> omega
          omega
        subst hqq'
        exact w.read_same _ _ _

/-- Run rank `r` through all remaining `waitPeer` steps when all `readyAddr r q' = 1`. -/
private theorem run_rank_waits {p : Params} {cfg : LaunchCfg} {w : CellWrites}
    (hsymm : cfg.symmHeap = true) (r : Nat) :
    ∀ n (q : Nat) (c : Config PC),
      q < p.W → q ≠ r → p.W - q ≤ n →
      c.pc (actor r) = some (.ready (.waitPeer r q)) →
      c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      (∀ q', q' ≠ r → q ≤ q' → q' < p.W → c.mem.cell (readyAddr r q') = .of .nat 1) →
      ∃ cs u, Run (parametricLaunch p cfg w) c cs u ∧
        u.pc = Function.update c.pc (actor r) (some (.ready (.multiply r))) ∧
        u.mem = c.mem ∧ u.pending = [] ∧
        (∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        (∀ x ∈ u.history, x ∈ c.history ∨ x.program? = some (actor r) ∧
          (∀ ea, x.event? = some ea → ea.1 = actor r ∧ ea.2.releaseOf? = none ∧
            ea.2.bump? = none ∧ ∀ t, ea.2 ≠ .initiate t) ∧
          (∀ b t st, x ≠ .delivered b t st)) ∧
        (∀ k < c.history.length, u.history[k]? = c.history[k]?) := by
  intro n
  induction n with
  | zero => intro q _ hq _ hle; omega
  | succ k ih =>
    intro q c hq hqr hle hpc hpend hno hready
    have hnpend : ∀ (m : Machine) x, m.pending = [] → ¬ PendingFence m x := by
      intro m x hp hpf
      rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hp] at ho <;> cases ho
    set c1 : Config PC := { c with
      history := c.history ++ [Occurrence.segment (actor r) ∅ ∅]
      pc := Function.update c.pc (actor r) (some (.waiting
        ⟨actor r, .wait (.word (readyAddr r q)) .eq 1 (.atomic cfg.flagScope cfg.waitOrder),
          .noValue⟩ []
        fun _ => nextAfterWait p r q)) }
    have s1 : step (parametricLaunch p cfg w) c (.agent (actor r)) c1 :=
      step.segment (l := parametricLaunch p cfg w) hpc rfl rfl (fun _ hp => by simp [parametricLaunch, segOf, idleSegment] at hp) rfl
    have hno1 : ∀ x ∈ c1.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
      intro x hx a t; simp only [c1, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hno x hx a t
      · simp [Occurrence.event?]
    have hrv : c.mem.cell (readyAddr r q) = .of .nat 1 := hready q hqr le_rfl hq
    set c2 : Config PC := {
      mem := c.mem
      history := c1.history ++ [Occurrence.issued (actor r)
        ⟨actor r, .wait (.word (readyAddr r q)) .eq 1 (.atomic cfg.flagScope cfg.waitOrder),
          .noValue⟩]
      pending := c.pending
      pc := Function.update c1.pc (actor r) (some (.ready (nextAfterWait p r q))) }
    have s2 : step (parametricLaunch p cfg w) c1 (.agent (actor r)) c2 :=
      step.fire (l := parametricLaunch p cfg w) (a := actor r)
        (k := fun _ => nextAfterWait p r q)
        (by simp [c1]) (by intro x hx; simp at hx; subst hx; exact withinSelf _)
        (FireGroup.cons
          (by intro _ q' _ hq'; simp [Event.accesses] at hq'; rcases hq' with ⟨_, rfl, _⟩
              simp [AccessibleAt, Accessible, readyAddr, parametricLaunch, isSymm, hsymm])
          (fun _ q' _ _ => not_inFlight_of_no_init hno1 q') (hnpend _ _ hpend)
          (Fire.wait (actor r) (.word (readyAddr r q)) .eq 1 (.atomic cfg.flagScope cfg.waitOrder) 1
            (by rw [Machine.count?]; dsimp only [c1]; rw [hrv]; rfl) (by simp [Cmp.holds]))
          (FireGroup.nil _))
    have hno2 : ∀ x ∈ c2.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
      intro x hx a t; simp only [c2, List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hno1 x hx a t
      · simp [Occurrence.event?]
    have hhist2 : ∀ x ∈ c2.history, x ∈ c.history ∨ x.program? = some (actor r) ∧
        (∀ ea, x.event? = some ea → ea.1 = actor r ∧ ea.2.releaseOf? = none ∧
          ea.2.bump? = none ∧ ∀ t, ea.2 ≠ .initiate t) ∧
        (∀ b t st, x ≠ .delivered b t st) := by
      intro x hx; simp only [c2, c1, List.mem_append, List.mem_singleton] at hx
      rcases hx with (hx | rfl) | rfl
      · exact Or.inl hx
      · exact Or.inr ⟨rfl, (fun _ h => by cases h), (fun _ _ _ h => by cases h)⟩
      · refine Or.inr ⟨rfl, fun ea h => ?_, fun _ _ _ h => by cases h⟩
        simp only [Occurrence.event?, Option.some.injEq] at h; subst h
        exact ⟨rfl, rfl, rfl, fun _ hc => by cases hc⟩
    have hpref2 : ∀ m < c.history.length, c2.history[m]? = c.history[m]? := by
      intro m hm; simp only [c2, c1, List.append_assoc]; rw [List.getElem?_append_left hm]
    have hrun12 : Run (parametricLaunch p cfg w) c [_, _] c2 := .cons s1 (.cons s2 (.nil _))
    by_cases hnext : nextPeer r (q + 1) < p.W
    · have hgt := lt_nextPeer_succ r q
      have hpc2 : c2.pc (actor r) = some (.ready (.waitPeer r (nextPeer r (q + 1)))) := by
        simp [c2, nextAfterWait, hnext]
      obtain ⟨cs3, u, hrun3, hpc3, hmem3, hpend3, hno3, hhist3, hpref3⟩ :=
        ih (nextPeer r (q + 1)) c2 hnext (nextPeer_ne r (q + 1)) (by omega) hpc2 hpend hno2
          (fun q' hne' hge' hlt' => hready q' hne' (by omega) hlt')
      refine ⟨[_, _] ++ cs3, u, run_trans hrun12 hrun3, ?_, hmem3, hpend3, hno3, ?_, ?_⟩
      · funext a; by_cases ha : a = actor r
        · subst ha; simp [hpc3]
        · simp [hpc3, c2, c1, ha]
      · intro x hx; rcases hhist3 x hx with h | h
        · exact hhist2 x h
        · exact Or.inr h
      · intro m hm
        have hm2 : m < c2.history.length := by simp [c2, c1]; omega
        rw [hpref3 m hm2, hpref2 m hm]
    · refine ⟨[_, _], c2, hrun12, ?_, rfl, hpend, hno2, hhist2, hpref2⟩
      funext a; by_cases ha : a = actor r <;> simp [c2, c1, nextAfterWait, hnext, ha]

/-- Run all ranks `r ∈ [lo .. p.W)` through puts + releases (to `waitPeer` or `multiply`). -/
private theorem run_ranks_puts_and_releases {p : Params} {cfg : LaunchCfg} {w : CellWrites}
    (hsymm : cfg.symmHeap = true) (hW : 2 ≤ p.W) :
    ∀ n (lo : Nat) (c : Config PC),
      p.W - lo ≤ n →
      (∀ r, lo ≤ r → r < p.W → c.pc (actor r) = some (.ready (.putLoad r 0 0))) →
      c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      ∃ cs u, Run (parametricLaunch p cfg w) c cs u ∧
        u.pending = [] ∧
        (∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)) ∧
        (∀ r, r < lo → u.pc (actor r) = c.pc (actor r)) ∧
        (∀ r, lo ≤ r → r < p.W → u.pc (actor r) = some (.ready
          (if cfg.dropWait then .multiply r else .waitPeer r (nextPeer r 0)))) ∧
        (∀ x ∈ u.history, x ∈ c.history ∨
          ∃ r, lo ≤ r ∧ r < p.W ∧ x.program? = some (actor r) ∧
            (∀ ea, x.event? = some ea → ea.1 = actor r ∧
              (∀ ctr m, ea.2.releaseOf? = some (ctr, m) → cfg.signalOrder = .relaxed →
                m = .plain ∨ m = .atomic cfg.flagScope .relaxed) ∧
              (∀ ctr m, ea.2.acquireOf? = some (ctr, m) → m = .plain) ∧
              ea.2.bump? = none ∧ ∀ t, ea.2 ≠ .initiate t) ∧
            (∀ b t st, x ≠ .delivered b t st)) ∧
        (∀ k < c.history.length, u.history[k]? = c.history[k]?) ∧
        (∀ d s, lo ≤ s → s < p.W → d < p.W → d ≠ s → u.mem.cell (readyAddr d s) = .of .nat 1) ∧
        (∀ addr, (∀ s, lo ≤ s → s < p.W → addr.region ≠ ("G" : RegionName) ∧ ∀ d, addr ≠ readyAddr d s) →
          u.mem.cell addr = c.mem.cell addr) ∧
        (∀ r, lo ≤ r → r < p.W →
          ∃ iSt, u.history[iSt]? = some (.issued (actor r)
            ⟨actor r, .access .store (gAddr 0 (r * p.shardLen + 0)) .plain,
              .store (c.mem.cell (xAddr r 0))⟩) ∧ c.history.length ≤ iSt) := by
  intro n
  induction n with
  | zero =>
    intro lo c hle _ hpend hno
    refine ⟨[], c, .nil _, hpend, hno, fun _ _ => rfl, fun _ h1 h2 => by omega,
      fun _ h => Or.inl h, fun _ _ => rfl, fun _ _ h1 h2 => by omega,
      fun _ _ => rfl, fun _ h1 h2 => by omega⟩
  | succ k ih =>
    intro lo c hle hpc hpend hno
    by_cases hlo : lo < p.W
    · have hnp : nextPeer lo 0 < p.W := by unfold nextPeer; split <;> omega
      obtain ⟨cs1, c1, hrun1, hpc1, hpend1, hno1, hhist1, hpref1, hnonG1, hst1⟩ :=
        run_rank_puts (p := p) (cfg := cfg) (w := w) hsymm lo hlo (p.W * p.shardLen) 0 0 c
          p.posW p.posShardLen (by simp) (hpc lo le_rfl hlo) hpend hno
      obtain ⟨iSt0, hiSt0, hiSt0Ge⟩ := hst1 0 0 p.posW p.posShardLen (by omega)
      have hiSt0Lt : iSt0 < c1.history.length := (List.getElem?_eq_some_iff.mp hiSt0).1
      have hpc1_lo : c1.pc (actor lo) = some (.ready (.releasePeer lo (nextPeer lo 0))) := by
        simp [hpc1, hnp]
      obtain ⟨cs2, c2, hrun2, hpc2, hpend2, hno2, hhist2, hpref2, hready2, hframe2⟩ :=
        run_rank_releases (p := p) (cfg := cfg) (w := w) hsymm lo p.W (nextPeer lo 0) c1
          hnp (by omega) hpc1_lo hpend1 hno1
      have hlen12 : c.history.length ≤ c1.history.length ∧ c1.history.length ≤ c2.history.length := by
        constructor
        · omega
        · by_cases h0 : c1.history.length = 0
          · omega
          · have hlt : c1.history.length - 1 < c1.history.length := by omega
            have hget := hpref2 (c1.history.length - 1) hlt
            have hsome : c1.history[c1.history.length - 1]?.isSome := by simp [hlt]
            rw [← hget] at hsome
            have := (List.getElem?_eq_some_iff.mp (Option.isSome_iff_exists.mp hsome).choose_spec).1
            omega
      have hpc2_rest : ∀ r, lo + 1 ≤ r → r < p.W → c2.pc (actor r) = some (.ready (.putLoad r 0 0)) := by
        intro r hr1 hr2
        have hne : actor r ≠ actor lo := fun h => by have := actor_inj h; omega
        rw [hpc2, Function.update_of_ne hne, hpc1, Function.update_of_ne hne]
        exact hpc r (by omega) hr2
      obtain ⟨cs3, u, hrun3, hpend3, hno3, hlt3, hge3, hhist3, hpref3, hready3, hframe3, hst3⟩ :=
        ih (lo + 1) c2 (by omega) hpc2_rest hpend2 hno2
      refine ⟨cs1 ++ cs2 ++ cs3, u, run_trans (run_trans hrun1 hrun2) hrun3, hpend3, hno3, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro r hr
        have hne : actor r ≠ actor lo := fun h => by have := actor_inj h; omega
        rw [hlt3 r (by omega), hpc2, Function.update_of_ne hne, hpc1, Function.update_of_ne hne]
      · intro r hr1 hr2
        by_cases hreq : r = lo
        · subst hreq
          rw [hlt3 r (by omega), hpc2, Function.update_self]
          simp [hnp]
        · exact hge3 r (by omega) hr2
      · intro x hx
        rcases hhist3 x hx with hx2 | ⟨r', hr1', hr2', hp', ha', hnd'⟩
        · rcases hhist2 x hx2 with hx1 | ⟨hp2, ha2, hnd2⟩
          · rcases hhist1 x hx1 with hx0 | ⟨hp1, ha1, hnd1⟩
            · exact Or.inl hx0
            · exact Or.inr ⟨lo, le_rfl, hlo, hp1, fun ea hea =>
                ⟨(ha1 ea hea).1, fun ctr m hr _ => Or.inl ((ha1 ea hea).2.1 ctr m hr),
                 (ha1 ea hea).2.2.1, (ha1 ea hea).2.2.2.1, (ha1 ea hea).2.2.2.2⟩, hnd1⟩
          · exact Or.inr ⟨lo, le_rfl, hlo, hp2, ha2, hnd2⟩
        · exact Or.inr ⟨r', by omega, hr2', hp', ha', hnd'⟩
      · intro m hm
        have hm1 : m < c1.history.length := by omega
        have hm2 : m < c2.history.length := by omega
        rw [hpref3 m hm2, hpref2 m hm1, hpref1 m hm]
      · intro d s hs1 hs2 hd hds
        by_cases hseq : s = lo
        · subst hseq
          have hfr : u.mem.cell (readyAddr d s) = c2.mem.cell (readyAddr d s) :=
            hframe3 (readyAddr d s) (fun s' hs1' _ => ⟨by simp [readyAddr], fun d' heq => by
              simp only [readyAddr, Addr.mk.injEq] at heq; omega⟩)
          rw [hfr]
          have hge_np : nextPeer s 0 ≤ d := by unfold nextPeer; split <;> omega
          exact hready2 d hds hge_np hd
        · exact hready3 d s (by omega) hs2 hd hds
      · intro addr ha
        have h3 := hframe3 addr (fun s hs1 hs2 => ha s (by omega) hs2)
        have h2 := hframe2 addr (fun q' _ => (ha lo le_rfl hlo).2 q')
        have h1 := hnonG1 addr (ha lo le_rfl hlo).1
        rw [h3, h2, h1]
      · intro r hr1 hr2
        by_cases hreq : r = lo
        · subst hreq
          refine ⟨iSt0, ?_, hiSt0Ge⟩
          rw [hpref3 iSt0 (by omega), hpref2 iSt0 hiSt0Lt]; exact hiSt0
        · obtain ⟨iSt, hiSt, hiGe⟩ := hst3 r (by omega) hr2
          have hxEq : c2.mem.cell (xAddr r 0) = c.mem.cell (xAddr r 0) := by
            rw [hframe2 (xAddr r 0) (fun _ _ h => by simp [xAddr, readyAddr] at h),
              hnonG1 (xAddr r 0) (by simp [xAddr])]
          rw [hxEq] at hiSt
          exact ⟨iSt, hiSt, by omega⟩
    · refine ⟨[], c, .nil _, hpend, hno, fun _ _ => rfl, fun _ h1 h2 => by omega,
        fun _ h => Or.inl h, fun _ _ => rfl, fun _ _ h1 h2 => by omega,
        fun _ _ => rfl, fun _ h1 h2 => by omega⟩

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 459).
Negative control 2 (symbolic for ALL `2 ≤ W`): relaxing the flag store from
`.atomic .sys .release` to `.atomic .sys .relaxed` breaks `DRF` (`¬ DRF`) with a concrete
cross-rank `DataRace` on `"G"`, even when ALL ranks complete their puts and relaxed stores
BEFORE rank 0 waits and multiplies! -/
theorem neg_relaxedSignal_not_drf (p : Params) (hW : 2 ≤ p.W) (w : CellWrites) (init : DistState) :
    ¬ DRF (parametricLaunch p { repairedCfg with signalOrder := .relaxed } w) init := by
  set cfg : LaunchCfg := { repairedCfg with signalOrder := .relaxed }
  set l := parametricLaunch p cfg w
  intro hdrf
  -- All ranks 0..W-1 run puts + relaxed stores; then rank 0 runs all its waits and multiply 0!
  obtain ⟨cs1, c1, hrun1, hpend1, hno1, _, hge1, hhist1, _, hready1, _, hst1⟩ :=
    run_ranks_puts_and_releases (p := p) (cfg := cfg) (w := w) rfl hW p.W 0 (l.initial init)
      (by omega) (fun r _ hr => by simp [l, Launch.initial, parametricLaunch, startPC, actor, hr])
      rfl (fun _ hx => by cases hx)
  obtain ⟨iStore, hiStore1, _⟩ := hst1 1 (by omega) (by omega)
  have hiStoreLt : iStore < c1.history.length := (List.getElem?_eq_some_iff.mp hiStore1).1
  have hpc1_0 : c1.pc (actor 0) = some (.ready (.waitPeer 0 1)) := by
    have h0 := hge1 0 le_rfl p.posW
    simpa [cfg, nextPeer] using h0
  obtain ⟨cs2, c2, hrun2, hpc2, _, hpend2, hno2, hhist2, hpref2⟩ :=
    run_rank_waits (p := p) (cfg := cfg) (w := w) rfl 0 p.W 1 c1 (by omega) (by decide) (by omega)
      hpc1_0 hpend1 hno1 (fun q' hqne _ hqlt => hready1 0 q' (Nat.zero_le _) hqlt p.posW (Ne.symm hqne))
  have hpc2_0 : c2.pc (actor 0) = some (.ready (.multiply 0)) := by simp [hpc2]
  set c3 : Config PC := {
    mem := c2.mem.setBlock 0 [0] (multiplyBlock p 0 c2.mem)
    history := c2.history ++ [Occurrence.segment (actor 0) (multiplyReads p 0) (multiplyWrites p 0)]
    pending := c2.pending
    pc := Function.update c2.pc (actor 0) none }
  have sMul : step l c2 (.agent (actor 0)) c3 :=
    step.segment (l := l) (seg := multiplySeg p 0) hpc2_0 (by simp [l, parametricLaunch, segOf])
      (by simp [multiplySeg])
      (fun q hq => by
        refine ⟨?_, not_inFlight_of_no_init hno2 q⟩
        simp only [multiplySeg, Set.mem_union,
          multiplyReads, multiplyWrites, Set.mem_setOf_eq] at hq
        have hsp : q.space = .global 0 := hq.elim (·.1) (·.1)
        simp [AccessibleAt, Accessible, hsp, actor, Agent.rankOf])
      (by simp [multiplySeg])
  have hrunAll : Run l (l.initial init) (cs1 ++ cs2 ++ [.agent (actor 0)]) c3 :=
    run_trans (run_trans hrun1 hrun2) (.cons sMul (.nil _))
  apply hdrf _ _ hrunAll
  have hiStoreLt2 : iStore < c2.history.length := by
    have hget := hpref2 iStore hiStoreLt
    rw [hiStore1] at hget
    exact (List.getElem?_eq_some_iff.mp hget).1
  have hiStore3 : c3.history[iStore]? = some (.issued (actor 1)
      ⟨actor 1, .access .store (gAddr 0 (1 * p.shardLen + 0)) .plain,
        .store ((l.initial init).mem.cell (xAddr 1 0))⟩) := by
    rw [List.getElem?_append_left hiStoreLt2, hpref2 iStore hiStoreLt]; exact hiStore1
  set iMul := c2.history.length
  have hiMul3 : c3.history[iMul]? = some (.segment (actor 0) (multiplyReads p 0) (multiplyWrites p 0)) := by
    simp [c3, iMul]
  have haddrWrite : (Occurrence.issued (actor 1)
      ⟨actor 1, .access .store (gAddr 0 (1 * p.shardLen + 0)) .plain,
        .store ((l.initial init).mem.cell (xAddr 1 0))⟩).access
      (gAddr 0 (1 * p.shardLen + 0)) .store .plain := by
    simp [Occurrence.access, Event.accesses]
  have haddrRead : (Occurrence.segment (actor 0) (multiplyReads p 0) (multiplyWrites p 0)).access
      (gAddr 0 (1 * p.shardLen + 0)) .load .plain := by
    refine ⟨rfl, Or.inl ⟨rfl, ?_⟩⟩
    have h1 : 2 * p.shardLen ≤ p.W * p.shardLen := Nat.mul_le_mul_right _ hW
    have := p.posShardLen; simp only [gAddr]; omega
  refine ⟨iStore, iMul, _, _, gAddr 0 (1 * p.shardLen + 0), .store, .load, .plain, .plain,
    hiStoreLt2, hiStore3, hiMul3, haddrWrite, haddrRead, Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  -- Every event in c3.history has releaseOf? = none (signalOrder = .relaxed),
  -- so HB can NEVER leave actor 1!
  have hActor : ∀ y ∈ c3.history, ∀ eb, y.event? = some eb → y.program? = some eb.1 := by
    intro y hy eb heb
    simp only [c3, List.mem_append, List.mem_singleton] at hy
    rcases hy with hy2 | rfl
    · rcases hhist2 y hy2 with hy1 | ⟨hp2, ha2, _⟩
      · rcases hhist1 y hy1 with hy0 | ⟨r', _, _, hp1, ha1, _⟩
        · cases hy0
        · rw [(ha1 eb heb).1]; exact hp1
      · rw [(ha2 eb heb).1]; exact hp2
    · cases heb
  have hClosed : ∀ x ∈ c3.history, ∀ a, x.program? = some a → a = actor 1 →
      (∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ t, ea.2 ≠ .initiate t) ∧
        (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
          ea.2.releaseOf? = some (c, m) → eb.2.acquireOf? = some (c, m') →
          Mode.Pairs l.reach (gAddr 0 (1 * p.shardLen + 0)) ea.1 eb.1 m m' →
          (∃ y ∈ c3.history, y.event? = some eb) → eb.1 = actor 1)) ∧
      (∀ b t st, x ≠ .delivered b t st) := by
    intro x hx a hpa ha1; subst ha1
    simp only [c3, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx2 | rfl
    · rcases hhist2 x hx2 with hx1 | ⟨hp2, _, _⟩
      · rcases hhist1 x hx1 with hx0 | ⟨r', _, _, hp1, ha1', hnd1⟩
        · cases hx0
        · rw [hp1] at hpa; simp only [Option.some.injEq] at hpa
          have hr1 : r' = 1 := actor_inj hpa
          subst hr1
          refine ⟨fun ea hea => ?_, hnd1⟩
          refine ⟨(ha1' ea hea).1, (ha1' ea hea).2.2.2.1, (ha1' ea hea).2.2.2.2,
            fun ctr m m' _ hr _ hPairs _ => ?_⟩
          rcases (ha1' ea hea).2.1 ctr m hr rfl with rfl | rfl
          · cases hPairs
          · cases m' <;> simp [Mode.Pairs, MemOrder.releases] at hPairs
      · rw [hp2] at hpa; simp only [Option.some.injEq] at hpa
        have := actor_inj hpa; omega
    · simp only [Occurrence.program?, Option.some.injEq] at hpa
      have := actor_inj hpa; omega
  obtain ⟨b, hpb, hb1⟩ := no_hb_out_of_pred (fun a => a = actor 1) hActor hClosed hiStore3 rfl rfl hiMul3 hHB
  simp only [Occurrence.program?, Option.some.injEq] at hpb
  have := actor_inj (hpb.trans hb1); omega

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 460).
Negative control 3 (symbolic for ALL `2 ≤ W`): disabling the symmetric heap
(`symmHeap := false`, so `symm := fun _ => false`) causes a reachable `Fault` (`¬ Safe`) when
rank 0 attempts its first remote put to rank 1's `"G"` buffer. -/
theorem neg_nonSymmetric_fault (p : Params) (hW : 2 ≤ p.W) (w : CellWrites) (init : DistState) :
    (∃ cs c, Run (parametricLaunch p { repairedCfg with symmHeap := false } w)
        ((parametricLaunch p { repairedCfg with symmHeap := false } w).initial init) cs c ∧
      Fault (parametricLaunch p { repairedCfg with symmHeap := false } w) c) ∧
    ¬ Safe (parametricLaunch p { repairedCfg with symmHeap := false } w) init := by
  set cfg : LaunchCfg := { repairedCfg with symmHeap := false }
  set l := parametricLaunch p cfg w
  -- First run rank 0's local puts (d = 0, idx = 0..shardLen-1) — all local on rank 0 so accessible!
  have hlocal_puts : ∀ n (idx : Nat) (c : Config PC),
      idx < p.shardLen → p.shardLen - idx ≤ n →
      c.pc (actor 0) = some (.ready (.putLoad 0 0 idx)) →
      c.pending = [] →
      (∀ x ∈ c.history, ∀ a t, x.event? ≠ some (a, .initiate t)) →
      ∃ cs u, Run l c cs u ∧
        u.pc (actor 0) = some (.ready (.putLoad 0 1 0)) ∧
        u.pending = [] ∧
        (∀ x ∈ u.history, ∀ a t, x.event? ≠ some (a, .initiate t)) := by
    intro n
    induction n with
    | zero => intro idx _ hidx hle; omega
    | succ k ih =>
      intro idx c hidx hle hpc hpend hno
      have hnpend : ∀ (m : Machine) x, m.pending = [] → ¬ PendingFence m x := by
        intro m x hp hpf
        rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hp] at ho <;> cases ho
      set c1 : Config PC := { c with
        history := c.history ++ [Occurrence.segment (actor 0) ∅ ∅]
        pc := Function.update c.pc (actor 0) (some (.waiting
          ⟨actor 0, .access .load (xAddr 0 idx) .plain, .noValue⟩ []
          fun vs => match vs with | [some v] => .putStore 0 0 idx v | _ => .multiply 0)) }
      have s1 : step l c (.agent (actor 0)) c1 :=
        step.segment (l := l) hpc rfl rfl (fun _ hp => by simp [l, parametricLaunch, segOf, idleSegment] at hp) rfl
      have hno1 : ∀ x ∈ c1.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
        intro x hx a t; simp only [c1, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hno x hx a t
        · simp [Occurrence.event?]
      set c2 : Config PC := {
        mem := c.mem
        history := c1.history ++ [Occurrence.issued (actor 0) ⟨actor 0, .access .load (xAddr 0 idx) .plain, .noValue⟩]
        pending := c.pending
        pc := Function.update c1.pc (actor 0) (some (.ready (.putStore 0 0 idx (c.mem.cell (xAddr 0 idx))))) }
      have s2 : step l c1 (.agent (actor 0)) c2 :=
        step.fire (l := l) (a := actor 0)
          (k := fun vs => match vs with | [some v] => .putStore 0 0 idx v | _ => .multiply 0)
          (by simp [c1]) (by intro x hx; simp at hx; subst hx; exact withinSelf _)
          (FireGroup.cons
            (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                simp [AccessibleAt, Accessible, xAddr, actor, Agent.rankOf])
            (fun _ q _ _ => not_inFlight_of_no_init hno1 q) (hnpend _ _ hpend)
            (Fire.load (actor 0) (xAddr 0 idx) .plain) (FireGroup.nil _))
      have hno2 : ∀ x ∈ c2.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
        intro x hx a t; simp only [c2, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hno1 x hx a t
        · simp [Occurrence.event?]
      set c3 : Config PC := {
        mem := c.mem
        history := c2.history ++ [Occurrence.segment (actor 0) ∅ ∅]
        pending := c.pending
        pc := Function.update c2.pc (actor 0) (some (.waiting
          ⟨actor 0, .access .store (gAddr 0 (0 * p.shardLen + idx)) .plain,
            .store (c.mem.cell (xAddr 0 idx))⟩ []
          fun _ => nextAfterPut p 0 0 idx)) }
      have s3 : step l c2 (.agent (actor 0)) c3 :=
        step.segment (l := l) (pc := .putStore 0 0 idx (c.mem.cell (xAddr 0 idx)))
          (seg := idleSegment (actor 0)) (by simp [c2]) rfl rfl (fun _ hp => by rcases hp with h | h <;> cases h) rfl
      have hno3 : ∀ x ∈ c3.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
        intro x hx a t; simp only [c3, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hno2 x hx a t
        · simp [Occurrence.event?]
      set c4 : Config PC := {
        mem := w.put c.mem (gAddr 0 (0 * p.shardLen + idx)) (c.mem.cell (xAddr 0 idx))
        history := c3.history ++ [Occurrence.issued (actor 0)
          ⟨actor 0, .access .store (gAddr 0 (0 * p.shardLen + idx)) .plain,
            .store (c.mem.cell (xAddr 0 idx))⟩]
        pending := c.pending
        pc := Function.update c3.pc (actor 0) (some (.ready (nextAfterPut p 0 0 idx))) }
      have s4 : step l c3 (.agent (actor 0)) c4 :=
        step.fire (l := l) (a := actor 0)
          (k := fun _ => nextAfterPut p 0 0 idx)
          (by simp [c3]) (by intro x hx; simp at hx; subst hx; exact withinSelf _)
          (FireGroup.cons
            (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
                simp [AccessibleAt, Accessible, gAddr, actor, Agent.rankOf])
            (fun _ q _ _ => not_inFlight_of_no_init hno3 q) (hnpend _ _ hpend)
            (Fire.store (actor 0) (gAddr 0 (0 * p.shardLen + idx)) .plain (c.mem.cell (xAddr 0 idx)))
            (FireGroup.nil _))
      have hno4 : ∀ x ∈ c4.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
        intro x hx a t; simp only [c4, List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | rfl
        · exact hno3 x hx a t
        · simp [Occurrence.event?]
      have hrun4 : Run l c [_, _, _, _] c4 := .cons s1 (.cons s2 (.cons s3 (.cons s4 (.nil _))))
      by_cases hnext : idx + 1 < p.shardLen
      · have hpc4 : c4.pc (actor 0) = some (.ready (.putLoad 0 0 (idx + 1))) := by
          simp [c4, nextAfterPut, hnext]
        obtain ⟨cs', u, hrun', hpc', hpend', hno'⟩ := ih (idx + 1) c4 hnext (by omega) hpc4 hpend hno4
        exact ⟨[_, _, _, _] ++ cs', u, run_trans hrun4 hrun', hpc', hpend', hno'⟩
      · have hpc4 : c4.pc (actor 0) = some (.ready (.putLoad 0 1 0)) := by
          simp [c4, nextAfterPut, hnext, show 1 < p.W by omega]
        exact ⟨[_, _, _, _], c4, hrun4, hpc4, hpend, hno4⟩
  have hpc0 : (l.initial init).pc (actor 0) = some (.ready (.putLoad 0 0 0)) := by
    simp [l, Launch.initial, parametricLaunch, startPC, actor, p.posW]
  obtain ⟨cs1, c1, hrun1, hpc1, hpend1, hno1⟩ :=
    hlocal_puts p.shardLen 0 (l.initial init) p.posShardLen (by omega) hpc0 rfl (fun _ hx => by cases hx)
  -- Now advance rank 0 from putLoad 0 1 0 -> waitPutLoad -> readyPutStore -> waitPutStore (remote G[1, 0])!
  have hnpend : ∀ (m : Machine) x, m.pending = [] → ¬ PendingFence m x := by
    intro m x hp hpf
    rcases hpf with ⟨o, ho, _⟩ | ⟨_, o, ho, _⟩ <;> rw [hp] at ho <;> cases ho
  set c2 : Config PC := { c1 with
    history := c1.history ++ [Occurrence.segment (actor 0) ∅ ∅]
    pc := Function.update c1.pc (actor 0) (some (.waiting
      ⟨actor 0, .access .load (xAddr 0 0) .plain, .noValue⟩ []
      fun vs => match vs with | [some v] => .putStore 0 1 0 v | _ => .multiply 0)) }
  have s1 : step l c1 (.agent (actor 0)) c2 :=
    step.segment (l := l) hpc1 rfl rfl (fun _ hp => by simp [l, parametricLaunch, segOf, idleSegment] at hp) rfl
  have hno2 : ∀ x ∈ c2.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t; simp only [c2, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hno1 x hx a t
    · simp [Occurrence.event?]
  set c3 : Config PC := {
    mem := c1.mem
    history := c2.history ++ [Occurrence.issued (actor 0) ⟨actor 0, .access .load (xAddr 0 0) .plain, .noValue⟩]
    pending := c1.pending
    pc := Function.update c2.pc (actor 0) (some (.ready (.putStore 0 1 0 (c1.mem.cell (xAddr 0 0))))) }
  have s2 : step l c2 (.agent (actor 0)) c3 :=
    step.fire (l := l) (a := actor 0)
      (k := fun vs => match vs with | [some v] => .putStore 0 1 0 v | _ => .multiply 0)
      (by simp [c2]) (by intro x hx; simp at hx; subst hx; exact withinSelf _)
      (FireGroup.cons
        (by intro _ q _ hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
            simp [AccessibleAt, Accessible, xAddr, actor, Agent.rankOf])
        (fun _ q _ _ => not_inFlight_of_no_init hno2 q) (hnpend _ _ hpend1)
        (Fire.load (actor 0) (xAddr 0 0) .plain) (FireGroup.nil _))
  set c4 : Config PC := {
    mem := c1.mem
    history := c3.history ++ [Occurrence.segment (actor 0) ∅ ∅]
    pending := c1.pending
    pc := Function.update c3.pc (actor 0) (some (.waiting
      ⟨actor 0, .access .store (gAddr 1 (0 * p.shardLen + 0)) .plain,
        .store (c1.mem.cell (xAddr 0 0))⟩ []
      fun _ => nextAfterPut p 0 1 0)) }
  have s3 : step l c3 (.agent (actor 0)) c4 :=
    step.segment (l := l) (pc := .putStore 0 1 0 (c1.mem.cell (xAddr 0 0)))
      (seg := idleSegment (actor 0)) (by simp [c3]) rfl rfl (fun _ hp => by rcases hp with h | h <;> cases h) rfl
  have hrunAll : Run l (l.initial init) (cs1 ++ [_, _, _]) c4 :=
    run_trans hrun1 (.cons s1 (.cons s2 (.cons s3 (.nil _))))
  have hnotAcc : ¬ (Event.access .store (gAddr 1 (0 * p.shardLen + 0)) .plain).AccessibleBy
      l.symm (actor 0) := by
    intro hacc
    have h1 := hacc .store (gAddr 1 (0 * p.shardLen + 0)) .plain (by simp [Event.accesses])
    simp [AccessibleAt, gAddr, actor, Agent.rankOf, l, parametricLaunch, isSymm, cfg] at h1
  have hfault : Fault l c4 := by
    left
    refine ⟨actor 0, _, by simp only [c4, Function.update_self]; rfl, ?_, ?_⟩
    · rintro ⟨u, hst⟩
      cases hst with
      | segment atPC _ _ _ _ => simp [c4] at atPC
      | fire atPC _ events =>
        simp only [c4, Function.update_self, Option.some.injEq, Cursor.waiting.injEq] at atPC
        obtain ⟨rfl, rfl, _⟩ := atPC
        cases events with
        | cons acc _ _ _ _ => exact hnotAcc acc
    · rintro ⟨_, pre, x, post, mid, vs, heqn, hfg, hbm⟩
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at heqn
        obtain ⟨rfl, rfl⟩ := heqn
        exact hnotAcc hbm.1
      | cons y ys =>
        simp only [List.cons_append, List.cons.injEq] at heqn
        have hlen := congrArg List.length heqn.2
        simp at hlen
  exact ⟨⟨cs1 ++ [_, _, _], c4, hrunAll, hfault⟩, fun hsafe => hsafe.2.2 _ _ hrunAll hfault⟩

/-! ## 8. Non-vacuity witnesses (`W = 2` recovering `#288`/`#289`, `W = 3` multi-column) & controls -/

/-- Exact `#288`/`#289` 2-rank geometry (`W=2, rows=1, K=2, N=1, E=2, topk=1`, `expertOf t = 1 - t`). -/
def fixture2Params : Params where
  W := 2
  rows := 1
  K := 2
  N := 1
  E := 2
  topk := 1
  posW := by decide
  posRows := by decide
  posK := by decide
  posN := by decide
  posE := by decide
  posTopk := by decide
  expertOf := fun t => 1 - t
  expertOf_lt := fun t ht => by omega

/-- Perturbed routing (`expertOf t = t`) for `neg_wrongExpert_mismatch`. -/
def fixture2SwappedParams : Params where
  W := 2
  rows := 1
  K := 2
  N := 1
  E := 2
  topk := 1
  posW := by decide
  posRows := by decide
  posK := by decide
  posN := by decide
  posE := by decide
  posTopk := by decide
  expertOf := fun t => t
  expertOf_lt := fun t ht => by omega

/-- Initial distributed state for the `#288`/`#289` 2-rank fixture:
rank 0 `X = (1, 2)`, `W = ((2, 1), (3, 2))`; rank 1 `X = (3, 4)`, `W = ((1, 4), (2, 5))`;
`Ready = 0`, `G = 0`. -/
noncomputable def fixture2Init : DistState where
  numRanks := 2
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell p :=
    let r := if p.space == .global 0 then 0 else 1
    if p.region == "X" then
      let xs : List ℝ := if r == 0 then [1, 2] else [3, 4]
      MemCell.of .fp16 (some (xs.getD p.offset 0))
    else if p.region == "W" then
      let ws : List ℝ := if r == 0 then [2, 1, 3, 2] else [1, 4, 2, 5]
      MemCell.of .fp16 (some (ws.getD p.offset 0))
    else if p.region == "Ready" then
      MemCell.of .nat 0
    else
      MemCell.of .fp16 (some 0)

theorem fixture2Init_fresh : FreshFlags 2 fixture2Init := by
  intro d s _
  fin_cases d <;> fin_cases s <;> rfl

/-- UNSIGNED. Non-vacuity witness 1 (`W = 2`): `parametricLaunch_implementsAll` instantiates on
`fixture2Params` and `fixture2Init` to recover the exact `[7, 10, 12, 19]` outputs of `#288`/`#289`
with `Safe`, `DRF`, `CanCompleteFromEveryPrefix`, and `Completes`. -/
theorem witness_2rank_fixture :
    let l := parametricLaunch fixture2Params repairedCfg stdCells
    Safe l fixture2Init ∧ CanCompleteFromEveryPrefix l fixture2Init ∧ Completes l fixture2Init ∧
    ∀ cs f, Run l (l.initial fixture2Init) cs f → Complete f →
      f.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 7) ∧
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 10) ∧
      f.mem.cell (yAddr 1 0) = MemCell.of .fp16 (some 12) ∧
      f.mem.cell (yAddr 1 1) = MemCell.of .fp16 (some 19) := by
  intro l
  have hImpl := parametricLaunch_implementsAll fixture2Params stdCells fixture2Init fixture2Init_fresh 2 (by decide)
  refine ⟨hImpl.1, parametricLaunch_canCompleteFromEveryPrefix _ _ _ fixture2Init_fresh,
    parametricLaunch_completes _ _ _ fixture2Init_fresh, fun cs f hrun hdone => ?_⟩
  have hout := (hImpl.2 cs f hrun hdone).1
  have evalCell : ∀ (r : Fin fixture2Params.W) (t : Fin fixture2Params.M),
      f.mem.cell (yAddr r.val t.val) =
        MemCell.of .fp16 (some (expectedVal fixture2Params fixture2Init r t 0)) := by
    intro r t
    have h := hout r t ⟨0, by decide⟩
    dsimp only at h
    rw [expectedVal_eq_expected fixture2Params fixture2Init 2 (by decide) r t 0]
    simpa [fixture2Params] using h
  have hev : ∀ (r : Fin fixture2Params.W) (t : Fin fixture2Params.M),
      expectedVal fixture2Params fixture2Init r t 0 =
        if r.val = 0 then (if t.val = 0 then 7 else 10) else (if t.val = 0 then 12 else 19) := by
    intro r t
    unfold expectedVal wTensor
    rw [show Finset.range fixture2Params.K = {0, 1} by decide, Finset.sum_pair (by decide : (0:Nat) ≠ 1)]
    fin_cases r <;> fin_cases t <;>
      (simp [fixture2Params, fixture2Init, xAddr, wAddr, cellReal]; norm_num)
  refine ⟨?_, ?_, ?_, ?_⟩
  · have := evalCell ⟨0, by decide⟩ ⟨0, by decide⟩; rw [hev] at this; exact this
  · have := evalCell ⟨0, by decide⟩ ⟨1, by decide⟩; rw [hev] at this; exact this
  · have := evalCell ⟨1, by decide⟩ ⟨0, by decide⟩; rw [hev] at this; exact this
  · have := evalCell ⟨1, by decide⟩ ⟨1, by decide⟩; rw [hev] at this; exact this

/-- UNSIGNED. Negative control 1b (stale output witness, parameterized over any `init` with
zeroed `G[0, 2..3]`): with `dropWait := true` on `fixture2Params`, there is a COMPLETED run where
rank 0 reads stale `G[0, 2..3] = 0` before rank 1 puts, producing `Y[0, 1] = 0 ≠ 10`. -/
theorem neg_droppedWait_stale_output_of (init : DistState)
    (hg2_init : init.cell (gAddr 0 2) = MemCell.of .fp16 (some 0))
    (hg3_init : init.cell (gAddr 0 3) = MemCell.of .fp16 (some 0)) :
    let l := parametricLaunch fixture2Params { repairedCfg with dropWait := true } stdCells
    ∃ cs f, Run l (l.initial init) cs f ∧ Complete f ∧
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 0) ∧
      f.mem.cell (yAddr 0 1) ≠ MemCell.of .fp16 (some 10) := by
  set cfg : LaunchCfg := { repairedCfg with dropWait := true }
  set l := parametricLaunch fixture2Params cfg stdCells
  have hpc0 : (l.initial init).pc (actor 0) = some (.ready (.putLoad 0 0 0)) := by
    simp [l, Launch.initial, parametricLaunch, startPC, actor, fixture2Params]
  obtain ⟨ca, u1, r1, pc1, p1, no1, _, m1, _, _, _⟩ :=
    step_put_cell (p := fixture2Params) (cfg := cfg) (w := stdCells) rfl hpc0 rfl (fun _ hx => by cases hx)
  have pc1' : u1.pc (actor 0) = some (.ready (.putLoad 0 0 1)) := by simp [pc1, nextAfterPut, fixture2Params, Params.shardLen]
  obtain ⟨cb, u2, r2, pc2, p2, no2, _, m2, _, _, _⟩ :=
    step_put_cell (p := fixture2Params) (cfg := cfg) (w := stdCells) rfl pc1' p1 no1
  have pc2' : u2.pc (actor 0) = some (.ready (.putLoad 0 1 0)) := by simp [pc2, nextAfterPut, fixture2Params, Params.shardLen]
  obtain ⟨cc, u3, r3, pc3, p3, no3, _, m3, _, _, _⟩ :=
    step_put_cell (p := fixture2Params) (cfg := cfg) (w := stdCells) rfl pc2' p2 no2
  have pc3' : u3.pc (actor 0) = some (.ready (.putLoad 0 1 1)) := by simp [pc3, nextAfterPut, fixture2Params, Params.shardLen]
  obtain ⟨cd, u4, r4, pc4, p4, no4, _, m4, _, _, _⟩ :=
    step_put_cell (p := fixture2Params) (cfg := cfg) (w := stdCells) rfl pc3' p3 no3
  have pc4' : u4.pc (actor 0) = some (.ready (.releasePeer 0 1)) := by
    simp [pc4, nextAfterPut, fixture2Params, Params.shardLen, nextPeer]
  obtain ⟨ce, u5, r5, pc5, p5, no5, _, _, _, hfr5⟩ :=
    run_rank_releases (p := fixture2Params) (cfg := cfg) (w := stdCells) rfl 0 2 1 u4
      (by decide) (by decide) pc4' p4 no4
  have pc5' : u5.pc (actor 0) = some (.ready (.multiply 0)) := by simp [pc5, cfg]
  set u6 : Config PC := {
    mem := u5.mem.setBlock 0 [0] (multiplyBlock fixture2Params 0 u5.mem)
    history := u5.history ++ [Occurrence.segment (actor 0) (multiplyReads fixture2Params 0) (multiplyWrites fixture2Params 0)]
    pending := u5.pending
    pc := Function.update u5.pc (actor 0) none }
  have sMul0 : step l u5 (.agent (actor 0)) u6 :=
    step.segment (l := l) (seg := multiplySeg fixture2Params 0) pc5'
      (by simp [l, parametricLaunch, segOf])
      (by simp [multiplySeg])
      (fun q hq => by
        refine ⟨?_, not_inFlight_of_no_init no5 q⟩
        simp only [multiplySeg, Set.mem_union,
          multiplyReads, multiplyWrites, Set.mem_setOf_eq] at hq
        have hsp : q.space = .global 0 := hq.elim (·.1) (·.1)
        simp [AccessibleAt, Accessible, hsp, actor, Agent.rankOf])
      (by simp [multiplySeg])
  have no6 : ∀ x ∈ u6.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t; simp only [u6, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact no5 x hx a t
    · simp [Occurrence.event?]
  have hY01_u6 : u6.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 0) := by
    have hoff : (1 : Nat) < fixture2Params.M * fixture2Params.N := by decide
    change (u5.mem.setBlock 0 [0] (multiplyBlock fixture2Params 0 u5.mem)).cell (yAddr 0 1) = _
    rw [cell_multiplyBlock_Y fixture2Params 0 u5.mem hoff]
    have hg2 : u5.mem.cell (gAddr 0 2) = MemCell.of .fp16 (some 0) := by
      rw [hfr5 _ (fun _ _ h => by simp [gAddr, readyAddr] at h),
        m4 _ (by decide), m3 _ (by decide), m2 _ (by decide), m1 _ (by decide)]
      exact hg2_init
    have hg3 : u5.mem.cell (gAddr 0 3) = MemCell.of .fp16 (some 0) := by
      rw [hfr5 _ (fun _ _ h => by simp [gAddr, readyAddr] at h),
        m4 _ (by decide), m3 _ (by decide), m2 _ (by decide), m1 _ (by decide)]
      exact hg3_init
    congr 1; congr 1
    unfold dotVal
    rw [show Finset.range fixture2Params.K = {0, 1} by decide, Finset.sum_pair (by decide : (0:Nat) ≠ 1)]
    simp [fixture2Params, hg2, hg3, cellReal]
  have pc6_1 : u6.pc (actor 1) = some (.ready (.putLoad 1 0 0)) := by
    simp [u6, pc5, pc4, pc3, pc2, pc1, l, Launch.initial, parametricLaunch, startPC, actor, fixture2Params]
  obtain ⟨cf, u7, r7, pc7, p7, no7, _, _, hnonG7, _⟩ :=
    run_rank_puts (p := fixture2Params) (cfg := cfg) (w := stdCells) rfl 1 (by decide) 4 0 0
      u6 (by decide) (by decide) (by decide) pc6_1 p5 no6
  have pc7_1 : u7.pc (actor 1) = some (.ready (.releasePeer 1 0)) := by
    simp [pc7, fixture2Params, nextPeer]
  obtain ⟨cg, u8, r8, pc8, p8, no8, _, _, _, hfr8⟩ :=
    run_rank_releases (p := fixture2Params) (cfg := cfg) (w := stdCells) rfl 1 2 0 u7
      (by decide) (by decide) pc7_1 p7 no7
  have pc8_1 : u8.pc (actor 1) = some (.ready (.multiply 1)) := by simp [pc8, cfg]
  set u9 : Config PC := {
    mem := u8.mem.setBlock 1 [0] (multiplyBlock fixture2Params 1 u8.mem)
    history := u8.history ++ [Occurrence.segment (actor 1) (multiplyReads fixture2Params 1) (multiplyWrites fixture2Params 1)]
    pending := u8.pending
    pc := Function.update u8.pc (actor 1) none }
  have sMul1 : step l u8 (.agent (actor 1)) u9 :=
    step.segment (l := l) (seg := multiplySeg fixture2Params 1) pc8_1
      (by simp [l, parametricLaunch, segOf])
      (by simp [multiplySeg])
      (fun q hq => by
        refine ⟨?_, not_inFlight_of_no_init no8 q⟩
        simp only [multiplySeg, Set.mem_union,
          multiplyReads, multiplyWrites, Set.mem_setOf_eq] at hq
        have hsp : q.space = .global 1 := hq.elim (·.1) (·.1)
        simp [AccessibleAt, Accessible, hsp, actor, Agent.rankOf])
      (by simp [multiplySeg])
  have hrunFin : Run l (l.initial init)
      (ca ++ cb ++ cc ++ cd ++ ce ++ [.agent (actor 0)] ++ cf ++ cg ++ [.agent (actor 1)]) u9 :=
    run_trans (run_trans (run_trans (run_trans (run_trans (run_trans (run_trans (run_trans
      r1 r2) r3) r4) r5) (.cons sMul0 (.nil _))) r7) r8) (.cons sMul1 (.nil _))
  have hcomp : Complete u9 := by
    refine ⟨fun a => ?_, fun o ho => by rw [p8] at ho; cases ho⟩
    by_cases h1 : a = actor 1
    · subst h1; simp [u9]
    · by_cases h0 : a = actor 0
      · subst h0; simp [u9, pc8, pc7, u6, h1]
      · simp only [u9, pc8, pc7, u6, pc5, pc4, pc3, pc2, pc1, Function.update_of_ne h1,
          Function.update_of_ne h0, l, Launch.initial, parametricLaunch, startPC]
        cases a with
        | cta c =>
          rcases c with ⟨r, pid⟩
          cases pid with
          | nil => rfl
          | cons x xs =>
            cases x with
            | zero =>
              cases xs with
              | nil =>
                have hr2 : ¬ r < 2 := by
                  intro hlt
                  cases r with
                  | zero => exact h0 rfl
                  | succ r' =>
                    cases r' with
                    | zero => exact h1 rfl
                    | succ _ => exact Nat.not_lt_zero _ (Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ hlt))
                simp [fixture2Params, hr2]
              | cons _ _ => rfl
            | succ _ => rfl
        | _ => rfl
  have hY01_u9 : u9.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 0) := by
    change (u8.mem.setBlock 1 [0] (multiplyBlock fixture2Params 1 u8.mem)).cell (yAddr 0 1) = _
    rw [cell_multiplyBlock_other fixture2Params 1 u8.mem (fun h => by simp [yAddr, multiplyWrites] at h),
      hfr8 _ (fun _ _ h => by simp [yAddr, readyAddr] at h),
      hnonG7 _ (by simp [yAddr]), hY01_u6]
  refine ⟨_, u9, hrunFin, hcomp, hY01_u9, ?_⟩
  rw [hY01_u9]
  intro h; have := congrArg cellReal h; norm_num at this

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 458).
Negative control 1b specialized to `fixture2Init`. -/
theorem neg_droppedWait_stale_output :
    let l := parametricLaunch fixture2Params { repairedCfg with dropWait := true } stdCells
    ∃ cs f, Run l (l.initial fixture2Init) cs f ∧ Complete f ∧
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 0) ∧
      f.mem.cell (yAddr 0 1) ≠ MemCell.of .fp16 (some 10) :=
  neg_droppedWait_stale_output_of fixture2Init rfl rfl

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 461).
Negative control 4 (`neg_wrongExpert_mismatch`): perturbing `expertOf` from
`fun t => 1 - t` to `fun t => t` changes rank 0's completed output at `Y[0, 0]` from `7` to `4`,
proving the output theorem genuinely depends on `expertOf`. -/
theorem neg_wrongExpert_mismatch :
    ∃ cs₁ f₁ cs₂ f₂,
      Run (parametricLaunch fixture2Params repairedCfg stdCells)
        ((parametricLaunch fixture2Params repairedCfg stdCells).initial fixture2Init) cs₁ f₁ ∧
      Complete f₁ ∧
      Run (parametricLaunch fixture2SwappedParams repairedCfg stdCells)
        ((parametricLaunch fixture2SwappedParams repairedCfg stdCells).initial fixture2Init) cs₂ f₂ ∧
      Complete f₂ ∧
      f₁.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 7) ∧
      f₂.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 4) ∧
      f₁.mem.cell (yAddr 0 0) ≠ f₂.mem.cell (yAddr 0 0) := by
  obtain ⟨cs₁, f₁, hr₁, hc₁, _⟩ := parametricLaunch_completes fixture2Params stdCells fixture2Init fixture2Init_fresh
  obtain ⟨cs₂, f₂, hr₂, hc₂, _⟩ := parametricLaunch_completes fixture2SwappedParams stdCells fixture2Init fixture2Init_fresh
  have h1 := (witness_2rank_fixture.2.2.2 cs₁ f₁ hr₁ hc₁).1
  have hImpl2 := parametricLaunch_implementsAll fixture2SwappedParams stdCells fixture2Init fixture2Init_fresh 2 (by decide)
  have h2raw := (hImpl2.2 cs₂ f₂ hr₂ hc₂).1 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
  dsimp only at h2raw
  rw [← expectedVal_eq_expected fixture2SwappedParams fixture2Init 2 (by decide) ⟨0, by decide⟩ ⟨0, by decide⟩ 0] at h2raw
  have h2val : expectedVal fixture2SwappedParams fixture2Init ⟨0, by decide⟩ ⟨0, by decide⟩ 0 = 4 := by
    unfold expectedVal wTensor
    rw [show Finset.range fixture2SwappedParams.K = {0, 1} by decide,
      Finset.sum_pair (by decide : (0:Nat) ≠ 1)]
    simp [fixture2SwappedParams, fixture2Init, xAddr, wAddr, cellReal]; norm_num
  have h2 : f₂.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 4) := by
    rw [h2val] at h2raw; simpa [fixture2SwappedParams] using h2raw
  refine ⟨cs₁, f₁, cs₂, f₂, hr₁, hc₁, hr₂, hc₂, h1, h2, ?_⟩
  rw [h1, h2]; intro h; have := congrArg cellReal h; norm_num at this

/-- Non-vacuity witness 2 geometry beyond 2 ranks and beyond `N = 1`:
`W = 3, rows = 1, K = 2, N = 2, E = 3, topk = 1`, cyclic routing `expertOf t = (t + 1) % 3`. -/
def fixture3Params : Params where
  W := 3
  rows := 1
  K := 2
  N := 2
  E := 3
  topk := 1
  posW := by decide
  posRows := by decide
  posK := by decide
  posN := by decide
  posE := by decide
  posTopk := by decide
  expertOf := fun t => (t + 1) % 3
  expertOf_lt := fun _ _ => Nat.mod_lt _ (by decide)

/-- Initial state for the 3-rank, 2-column, 3-expert witness:
- rank 0: `X = [1, 2]`
- rank 1: `X = [3, 4]`
- rank 2: `X = [5, 6]`
- rank `r` weight `W[e, k, n] = (r + 1) + e + k + 2 * n`. -/
noncomputable def fixture3Init : DistState where
  numRanks := 3
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
  cell p :=
    let r := match p.space with | .global r => r | _ => 0
    if p.region == "X" then
      MemCell.of .fp16 (some (((2 * r + p.offset + 1 : Nat) : ℝ)))
    else if p.region == "W" then
      let e := p.offset / 4
      let rem := p.offset % 4
      let k := rem / 2
      let n := rem % 2
      MemCell.of .fp16 (some ((((r + 1) + e + k + 2 * n : Nat) : ℝ)))
    else if p.region == "Ready" then
      MemCell.of .nat 0
    else
      MemCell.of .fp16 (some 0)

theorem fixture3Init_fresh : FreshFlags 3 fixture3Init := by
  intro d s _
  fin_cases d <;> fin_cases s <;> rfl

/-- UNSIGNED. Non-vacuity witness 2 (`W = 3, rows = 1, K = 2, N = 2, E = 3`):
instantiates `parametricLaunch_implementsAll` on 3 ranks with 2 output columns and 3 experts,
checking concrete outputs across all three ranks (including remote-token products). -/
theorem witness_3rank_multiCol :
    let l := parametricLaunch fixture3Params repairedCfg stdCells
    Safe l fixture3Init ∧ CanCompleteFromEveryPrefix l fixture3Init ∧ Completes l fixture3Init ∧
    ∀ cs f, Run l (l.initial fixture3Init) cs f → Complete f →
      -- Rank 0, token 0 (X=[1,2], expert 1): col 0 = 1*2 + 2*3 = 8; col 1 = 1*4 + 2*5 = 14
      f.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 8) ∧
      f.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 14) ∧
      -- Rank 1, token 2 (X=[5,6], expert 0): col 0 = 5*2 + 6*3 = 28; col 1 = 5*4 + 6*5 = 50
      f.mem.cell (yAddr 1 4) = MemCell.of .fp16 (some 28) ∧
      f.mem.cell (yAddr 1 5) = MemCell.of .fp16 (some 50) ∧
      -- Rank 2, token 1 (X=[3,4], expert 2): col 0 = 3*5 + 4*6 = 39; col 1 = 3*7 + 4*8 = 53
      f.mem.cell (yAddr 2 2) = MemCell.of .fp16 (some 39) ∧
      f.mem.cell (yAddr 2 3) = MemCell.of .fp16 (some 53) := by
  intro l
  have hImpl := parametricLaunch_implementsAll fixture3Params stdCells fixture3Init fixture3Init_fresh 2 (by decide)
  refine ⟨hImpl.1, parametricLaunch_canCompleteFromEveryPrefix _ _ _ fixture3Init_fresh,
    parametricLaunch_completes _ _ _ fixture3Init_fresh, fun cs f hrun hdone => ?_⟩
  have hout := (hImpl.2 cs f hrun hdone).1
  have evalCell : ∀ (r t : Fin 3) (n : Fin 2),
      f.mem.cell (yAddr r.val (t.val * 2 + n.val)) =
        MemCell.of .fp16 (some (expectedVal fixture3Params fixture3Init r t n.val)) := by
    intro r t n
    rw [expectedVal_eq_expected fixture3Params fixture3Init 2 (by decide) r t n.val]
    exact hout r t n
  have hcalc : ∀ (r t : Fin 3) (n : Fin 2),
      expectedVal fixture3Params fixture3Init r t n.val =
        ((2 * t.val + 1 : Nat) : ℝ) * (((r.val + 1) + (t.val + 1) % 3 + 2 * n.val : Nat) : ℝ) +
        ((2 * t.val + 2 : Nat) : ℝ) * (((r.val + 1) + (t.val + 1) % 3 + 1 + 2 * n.val : Nat) : ℝ) := by
    intro r t n
    unfold expectedVal wTensor
    rw [show Finset.range fixture3Params.K = {0, 1} by decide, Finset.sum_pair (by decide : (0:Nat) ≠ 1)]
    fin_cases r <;> fin_cases t <;> fin_cases n <;>
      (simp [fixture3Params, fixture3Init, xAddr, wAddr, cellReal]; norm_num)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · have := evalCell ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩
    rw [hcalc] at this; norm_num at this; exact this
  · have := evalCell ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩
    rw [hcalc] at this; norm_num at this; exact this
  · have := evalCell ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩
    rw [hcalc] at this; norm_num at this; exact this
  · have := evalCell ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨1, by decide⟩
    rw [hcalc] at this; norm_num at this; exact this
  · have := evalCell ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩
    rw [hcalc] at this; norm_num at this; exact this
  · have := evalCell ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩
    rw [hcalc] at this; norm_num at this; exact this

/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 457).
Negative control 1 (symbolic for ALL `2 ≤ W`): dropping peer waits
(`dropWait := true`) breaks `DRF` (`¬ DRF`) with a concrete cross-rank `DataRace` on `"G"`. -/
theorem neg_droppedWait_not_drf (p : Params) (hW : 2 ≤ p.W) (w : CellWrites) (init : DistState) :
    ¬ DRF (parametricLaunch p { repairedCfg with dropWait := true } w) init := by
  set cfg : LaunchCfg := { repairedCfg with dropWait := true }
  set l := parametricLaunch p cfg w
  intro hdrf
  have hpc0 : (l.initial init).pc (actor 0) = some (.ready (.putLoad 0 0 0)) := by
    simp [l, Launch.initial, parametricLaunch, startPC, actor, p.posW]
  obtain ⟨cs1, c1, hrun1, hpc1, hpend1, hno1, hhist1, _, _, _⟩ :=
    run_rank_puts (p := p) (cfg := cfg) (w := w) rfl 0 p.posW (p.W * p.shardLen) 0 0
      (l.initial init) p.posW p.posShardLen (by simp) hpc0 rfl (fun _ hx => by cases hx)
  have hnp0 : nextPeer 0 0 = 1 := by decide
  have hnp0lt : nextPeer 0 0 < p.W := by rw [hnp0]; omega
  have hpc1_0 : c1.pc (actor 0) = some (.ready (.releasePeer 0 1)) := by
    rw [hpc1, Function.update_self, if_pos hnp0lt, hnp0]
  obtain ⟨cs2, c2, hrun2, hpc2, hpend2, hno2, hhist2, _, _, _⟩ :=
    run_rank_releases (p := p) (cfg := cfg) (w := w) rfl 0 p.W 1 c1
      (by omega) (by omega) hpc1_0 hpend1 hno1
  have hpc2_0 : c2.pc (actor 0) = some (.ready (.multiply 0)) := by
    simp [hpc2, cfg]
  set c3 : Config PC := {
    mem := c2.mem.setBlock 0 [0] (multiplyBlock p 0 c2.mem)
    history := c2.history ++ [Occurrence.segment (actor 0) (multiplyReads p 0) (multiplyWrites p 0)]
    pending := c2.pending
    pc := Function.update c2.pc (actor 0) none }
  have sMul : step l c2 (.agent (actor 0)) c3 :=
    step.segment (l := l) (seg := multiplySeg p 0) hpc2_0 (by simp [l, parametricLaunch, segOf])
      (by simp [multiplySeg])
      (fun q hq => by
        refine ⟨?_, not_inFlight_of_no_init hno2 q⟩
        simp only [multiplySeg, Set.mem_union,
          multiplyReads, multiplyWrites, Set.mem_setOf_eq] at hq
        have hsp : q.space = .global 0 := hq.elim (·.1) (·.1)
        simp [AccessibleAt, Accessible, hsp, actor, Agent.rankOf])
      (by simp [multiplySeg])
  have hno3 : ∀ x ∈ c3.history, ∀ a t, x.event? ≠ some (a, .initiate t) := by
    intro x hx a t; simp only [c3, List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hno2 x hx a t
    · simp [Occurrence.event?]
  have hpc3_1 : c3.pc (actor 1) = some (.ready (.putLoad 1 0 0)) := by
    simp [c3, hpc2, hpc1, l, Launch.initial, parametricLaunch, startPC, actor, show 1 < p.W by omega]
  obtain ⟨cs4, c4, hrun4, _, _, _, ⟨iStore, hiStore, hiStoreGe⟩, _, _, hhist4, hpref4⟩ :=
    step_put_cell (p := p) (cfg := cfg) (w := w) rfl hpc3_1 hpend2 hno3
  have hrunAll : Run l (l.initial init) (cs1 ++ cs2 ++ [.agent (actor 0)] ++ cs4) c4 :=
    run_trans (run_trans (run_trans hrun1 hrun2) (.cons sMul (.nil _))) hrun4
  apply hdrf _ _ hrunAll
  set iMul := c2.history.length
  have hiMulLt : iMul < c3.history.length := by simp [c3, iMul]
  have hiMul : c4.history[iMul]? = some (.segment (actor 0) (multiplyReads p 0) (multiplyWrites p 0)) := by
    rw [hpref4 iMul hiMulLt]; simp [c3, iMul]
  have hlt : iMul < iStore := by simp [c3] at hiStoreGe; omega
  have haddrRead : (Occurrence.segment (actor 0) (multiplyReads p 0) (multiplyWrites p 0)).access
      (gAddr 0 (1 * p.shardLen + 0)) .load .plain := by
    refine ⟨rfl, Or.inl ⟨rfl, ?_⟩⟩
    have h1 : 2 * p.shardLen ≤ p.W * p.shardLen := Nat.mul_le_mul_right _ hW
    have := p.posShardLen; simp only [gAddr]; omega
  have haddrWrite : (Occurrence.issued (actor 1)
      ⟨actor 1, .access .store (gAddr 0 (1 * p.shardLen + 0)) .plain,
        .store (c3.mem.cell (xAddr 1 0))⟩).access
      (gAddr 0 (1 * p.shardLen + 0)) .store .plain := by
    simp [Occurrence.access, Event.accesses]
  refine ⟨iMul, iStore, _, _, gAddr 0 (1 * p.shardLen + 0), .load, .store, .plain, .plain,
    hlt, hiMul, hiStore, haddrRead, haddrWrite, Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  have hNoAcq : ∀ y ∈ c4.history, ∀ eb ctr m', y.event? = some eb →
      eb.2.acquireOf? = some (ctr, m') → m' = .plain := by
    intro y hy eb ctr m' heb ha
    rcases hhist4 y hy with hy3 | ⟨_, h4, _⟩
    · simp only [c3, List.mem_append, List.mem_singleton] at hy3
      rcases hy3 with hy2 | rfl
      · rcases hhist2 y hy2 with hy1 | ⟨_, h2, _⟩
        · rcases hhist1 y hy1 with hy0 | ⟨_, h1, _⟩
          · cases hy0
          · exact (h1 eb heb).2.2.1 ctr m' ha
        · exact (h2 eb heb).2.2.1 ctr m' ha
      · cases heb
    · exact (h4 eb heb).2.2.1 ctr m' ha
  have hActor : ∀ y ∈ c4.history, ∀ eb, y.event? = some eb → y.program? = some eb.1 := by
    intro y hy eb heb
    rcases hhist4 y hy with hy3 | ⟨hp, h4, _⟩
    · simp only [c3, List.mem_append, List.mem_singleton] at hy3
      rcases hy3 with hy2 | rfl
      · rcases hhist2 y hy2 with hy1 | ⟨hp, h2, _⟩
        · rcases hhist1 y hy1 with hy0 | ⟨hp, h1, _⟩
          · cases hy0
          · rw [(h1 eb heb).1]; exact hp
        · rw [(h2 eb heb).1]; exact hp
      · cases heb
    · rw [(h4 eb heb).1]; exact hp
  have hClosed : ∀ x ∈ c4.history, ∀ a, x.program? = some a → a = actor 0 →
      (∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ t, ea.2 ≠ .initiate t) ∧
        (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
          ea.2.releaseOf? = some (c, m) → eb.2.acquireOf? = some (c, m') →
          Mode.Pairs l.reach (gAddr 0 (1 * p.shardLen + 0)) ea.1 eb.1 m m' →
          (∃ y ∈ c4.history, y.event? = some eb) → eb.1 = actor 0)) ∧
      (∀ b t st, x ≠ .delivered b t st) := by
    intro x hx a hpa ha0; subst ha0
    have hkill : ∀ (c : Counter) (m m' : Mode) (ea eb : Agent × Event),
        eb.2.acquireOf? = some (c, m') →
        Mode.Pairs l.reach (gAddr 0 (1 * p.shardLen + 0)) ea.1 eb.1 m m' →
        (∃ y ∈ c4.history, y.event? = some eb) → eb.1 = actor 0 := by
      intro c m m' ea eb ha hPairs ⟨y, hy, hyv⟩
      have hm' := hNoAcq y hy eb c m' hyv ha
      subst hm'; cases m <;> cases hPairs
    rcases hhist4 x hx with hx3 | ⟨hp, _, _⟩
    · simp only [c3, List.mem_append, List.mem_singleton] at hx3
      rcases hx3 with hx2 | rfl
      · rcases hhist2 x hx2 with hx1 | ⟨_, h2, hnd2⟩
        · rcases hhist1 x hx1 with hx0 | ⟨_, h1, hnd1⟩
          · cases hx0
          · exact ⟨fun ea hea => ⟨(h1 ea hea).1, (h1 ea hea).2.2.2.1, (h1 ea hea).2.2.2.2,
              fun c m m' eb _ ha hPairs hy => hkill c m m' ea eb ha hPairs hy⟩, hnd1⟩
        · exact ⟨fun ea hea => ⟨(h2 ea hea).1, (h2 ea hea).2.2.2.1, (h2 ea hea).2.2.2.2,
            fun c m m' eb _ ha hPairs hy => hkill c m m' ea eb ha hPairs hy⟩, hnd2⟩
      · exact ⟨(fun _ hea => by cases hea), (fun _ _ _ hc => by cases hc)⟩
    · rw [hp] at hpa; simp only [Option.some.injEq] at hpa
      have := actor_inj hpa; omega
  obtain ⟨b, hpb, hb0⟩ := no_hb_out_of_pred (fun a => a = actor 0) hActor hClosed hiMul rfl rfl hiStore hHB
  simp only [Occurrence.program?, Option.some.injEq] at hpb
  have := actor_inj (hpb.trans hb0); omega

/-! ## 9. Axiom and trust-assumption audits -/

#axiomsClean parametricLaunch_soundLaunch
#axiomsClean parametricLaunch_drf
#axiomsClean parametricLaunch_noFault
#axiomsClean parametricLaunch_safe
#axiomsClean parametricLaunch_canCompleteFromEveryPrefix
#axiomsClean parametricLaunch_completes
#axiomsClean parametricLaunch_implementsAll
#axiomsClean neg_droppedWait_not_drf
#axiomsClean neg_droppedWait_stale_output
#axiomsClean neg_relaxedSignal_not_drf
#axiomsClean neg_nonSymmetric_fault
#axiomsClean neg_wrongExpert_mismatch
#axiomsClean witness_2rank_fixture
/-- Signed (#2601, owner list 78 item 5b, 2026-12-24; FrozenStatements data row 456).
`W = 2` bridge to `Kernels.launch true false` (`Correct.launch_correct`):
on the matching two-rank fixture inputs (`fixture2Init` with exact-real `.fp16` `X`/`W` cells
and `Correct.common` with `.nat` `X`/`W` cells, both carrying `X = [1,2]/[3,4]`,
`W = [2,1,3,2]/[1,4,2,5]`, and `Ready = 0`), every complete run `f_p` of
`parametricLaunch fixture2Params repairedCfg stdCells` and every complete run `f_k` of
`Kernels.launch true false` agree on every `Y` and `Ready` address of `Correct.outputs`:
each `Y` cell holds the same numerical value (`7, 10, 12, 19`, modulo the explicit
`.nat` vs `.fp16` exact-real carrier change) and each `Ready` cell holds `.of .nat 1`
identically. -/
theorem parametric_fixture2_matches_kernels_launch :
    let lp := parametricLaunch fixture2Params repairedCfg stdCells
    let lk := VeriTile.Bench.TileScale.GroupGemm.launch true false
    (∃ csp fp, Run lp (lp.initial fixture2Init) csp fp ∧ Complete fp) ∧
    (∃ csk fk, Run lk (lk.initial VeriTile.Bench.TileScale.GroupGemm.common) csk fk ∧ Complete fk) ∧
    ∀ csp fp csk fk,
      Run lp (lp.initial fixture2Init) csp fp → Complete fp →
      Run lk (lk.initial VeriTile.Bench.TileScale.GroupGemm.common) csk fk → Complete fk →
      (fp.mem.cell (yAddr 0 0) = MemCell.of .fp16 (some 7) ∧
        fk.mem.cell (yAddr 0 0) = MemCell.of .nat 7) ∧
      (fp.mem.cell (yAddr 0 1) = MemCell.of .fp16 (some 10) ∧
        fk.mem.cell (yAddr 0 1) = MemCell.of .nat 10) ∧
      (fp.mem.cell (yAddr 1 0) = MemCell.of .fp16 (some 12) ∧
        fk.mem.cell (yAddr 1 0) = MemCell.of .nat 12) ∧
      (fp.mem.cell (yAddr 1 1) = MemCell.of .fp16 (some 19) ∧
        fk.mem.cell (yAddr 1 1) = MemCell.of .nat 19) ∧
      (fp.mem.cell (readyAddr 0 1) = MemCell.of .nat 1 ∧
        fp.mem.cell (readyAddr 0 1) = fk.mem.cell (readyAddr 0 1)) ∧
      (fp.mem.cell (readyAddr 1 0) = MemCell.of .nat 1 ∧
        fp.mem.cell (readyAddr 1 0) = fk.mem.cell (readyAddr 1 0)) := by
  intro lp lk
  have hW := witness_2rank_fixture
  have hK := VeriTile.Bench.TileScale.GroupGemm.launch_correct
  have hImpl := parametricLaunch_implementsAll fixture2Params stdCells fixture2Init fixture2Init_fresh 2 (by decide)
  obtain ⟨csp0, fp0, hrunp0, hdonep0, -⟩ := hW.2.2.1
  refine ⟨⟨csp0, fp0, hrunp0, hdonep0⟩, hK.1, fun csp fp csk fk hrunp hdonep hrunk hdonek => ?_⟩
  have ⟨hy00p, hy01p, hy10p, hy11p⟩ := hW.2.2.2 csp fp hrunp hdonep
  have hReady := (hImpl.2 csp fp hrunp hdonep).2
  have hr01p : fp.mem.cell (readyAddr 0 1) = MemCell.of .nat 1 :=
    hReady ⟨0, by decide⟩ ⟨1, by decide⟩ (by decide)
  have hr10p : fp.mem.cell (readyAddr 1 0) = MemCell.of .nat 1 :=
    hReady ⟨1, by decide⟩ ⟨0, by decide⟩ (by decide)
  have hObs := hK.2 csk fk hrunk hdonek
  simp only [VeriTile.Dist.Explore.observe, VeriTile.Bench.TileScale.GroupGemm.outputs,
    VeriTile.Bench.TileScale.GroupGemm.expected, List.map_cons, List.map_nil, List.cons.injEq,
    Prod.mk.injEq, true_and, and_true] at hObs
  obtain ⟨hy00k, hy01k, hy10k, hy11k, hr01k, hr10k⟩ := hObs
  have readAs_nat_eq : ∀ {c : MemCell} {n : Nat}, c.readAs .nat = some n → c = MemCell.of .nat n := by
    intro c n h
    rcases c with ⟨ty, v⟩
    cases ty <;> simp [MemCell.readAs] at h
    subst h; rfl
  have hk00 : fk.mem.cell (yAddr 0 0) = MemCell.of .nat 7 := readAs_nat_eq hy00k
  have hk01 : fk.mem.cell (yAddr 0 1) = MemCell.of .nat 10 := readAs_nat_eq hy01k
  have hk10 : fk.mem.cell (yAddr 1 0) = MemCell.of .nat 12 := readAs_nat_eq hy10k
  have hk11 : fk.mem.cell (yAddr 1 1) = MemCell.of .nat 19 := readAs_nat_eq hy11k
  have hkr01 : fk.mem.cell (readyAddr 0 1) = MemCell.of .nat 1 := readAs_nat_eq hr01k
  have hkr10 : fk.mem.cell (readyAddr 1 0) = MemCell.of .nat 1 := readAs_nat_eq hr10k
  exact ⟨⟨hy00p, hk00⟩, ⟨hy01p, hk01⟩, ⟨hy10p, hk10⟩, ⟨hy11p, hk11⟩,
    ⟨hr01p, hr01p.trans hkr01.symm⟩, ⟨hr10p, hr10p.trans hkr10.symm⟩⟩

#axiomsClean witness_3rank_multiCol
#axiomsClean parametric_fixture2_matches_kernels_launch

/--
info: Trust assumptions used by parametricLaunch_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions parametricLaunch_soundLaunch

/--
info: Trust assumptions used by parametricLaunch_drf:
  none
-/
#guard_msgs in #print_trust_assumptions parametricLaunch_drf

/--
info: Trust assumptions used by parametricLaunch_safe:
  none
-/
#guard_msgs in #print_trust_assumptions parametricLaunch_safe

/--
info: Trust assumptions used by parametricLaunch_canCompleteFromEveryPrefix:
  none
-/
#guard_msgs in #print_trust_assumptions parametricLaunch_canCompleteFromEveryPrefix

/--
info: Trust assumptions used by parametricLaunch_completes:
  none
-/
#guard_msgs in #print_trust_assumptions parametricLaunch_completes

/--
info: Trust assumptions used by parametricLaunch_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions parametricLaunch_implementsAll

/--
info: Trust assumptions used by neg_droppedWait_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_droppedWait_not_drf

/--
info: Trust assumptions used by neg_relaxedSignal_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_relaxedSignal_not_drf

/--
info: Trust assumptions used by neg_nonSymmetric_fault:
  none
-/
#guard_msgs in #print_trust_assumptions neg_nonSymmetric_fault

/--
info: Trust assumptions used by witness_2rank_fixture:
  none
-/
#guard_msgs in #print_trust_assumptions witness_2rank_fixture

/--
info: Trust assumptions used by witness_3rank_multiCol:
  none
-/
#guard_msgs in #print_trust_assumptions witness_3rank_multiCol

/--
info: Trust assumptions used by parametric_fixture2_matches_kernels_launch:
  none
-/
#guard_msgs in #print_trust_assumptions parametric_fixture2_matches_kernels_launch

end VeriTile.Bench.TileScale.GroupGemm.Parametric
