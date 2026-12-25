import bench.tilelang.deepep_v1.ParametricDispatchContract
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout
import VeriTile.Dist.Event.TileLangSync
import VeriTile.Dist.HB
import VeriTile.Dist.Judgment
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Parametric DeepEP v1 K22 (`get_dispatch_layout_main`, `DL:78–154`) S4 Contract (`#2665`)

Fully symbolic, kernel-checked S4 contract for DeepEP v1 intranode layout computation
**K22** (`get_dispatch_layout_main`, `DL:78–154`), pinned at
`tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`,
`examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py` (abbreviated `DL`,
SHA-256 `dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd`), quoted in
`bench/tilelang/deepep_v1/intranode/References/GetDispatchLayout.lean`.

## All Parameters Are Symbolic Variables
`LayoutParams` makes every dimension and routing table an unrestricted symbolic variable:
1. `numRanks : Nat` — arbitrary rank count (`num_ranks`),
2. `numTokens : Nat` — arbitrary token count (`num_tokens`),
3. `numExperts : Nat` — arbitrary expert count (`num_experts`),
4. `topK : Nat` — arbitrary top-k routing width (`num_topk`),
5. `threads : Nat` (`0 < threads`) — arbitrary CTA thread count (`threads = 256` at `DL:69`),
6. `expertsPerSM : Nat` (`0 < expertsPerSM ≤ threads`) — experts per expert block (`4` at `DL:70`),
7. `ranksPerSM : Nat` (`0 < ranksPerSM ≤ threads`) — ranks per rank block (`8` at `DL:71`),
8. `topkIdx : Fin numTokens → Fin topK → Int` — arbitrary `int64` expert selections (`-1` or any
   out-of-range index denotes no selection, `DL:23–24, 99–100, 134–135`).

## Explicit DL-85 Compiler-Inserted Barrier Premise (`#2650`)
The quoted K22 source (`References/GetDispatchLayout.lean`, `DL:88–153`) contains no explicit
`T.sync_threads()` call between:
- per-thread shared-memory accumulation of `tokens_per_expert_per_thread[tx, ...]` (`DL:89, 101`)
  and the cross-thread reduction over `i ∈ [0, threads)` (`DL:103–108`); and
- per-thread shared-memory accumulation of `tokens_per_rank_per_thread[tx, ...]` (`DL:120, 143`)
  and the cross-thread reduction over `i ∈ [0, threads)` (`DL:147–152`).

This module carries two named compiler-lowering records on `k22_correct` and
`k22_correct_for_dispatchParams`:
1. `DL85CompilerBarrier cfg` (`DL:103` and `DL:147`): selects the barrier-enabled model
   configuration in `k22Launch` (TileLang/TileScale lowering inserts an intra-CTA shared-memory
   barrier `ThreadSync("shared")` before both cross-thread reductions; also used by `k22_drf`,
   `k22_canComplete`, `k22_completes`, `k22_implementsAll`, with four negative controls proving
   the model fails when either flag is `false`).
2. `DL85ClearOrdering clearCfg` (`DL:89` and `DL:120`): records the source-to-model step for
   idealization (a) and **has no Lean proof content** — `k22Launch` does not take `clearCfg`
   (the model already fixes own-row stores in idealization (a)), and the proofs discard `hClear`
   (any caller can discharge it with `{}` and `dl85ClearOrdering_satisfiable`). In the pinned
   source, each dropped block-wide `T.clear` must either fill only thread `tx`'s own row `tx` or
   be followed by a CTA barrier before thread `tx` increments its row (`DL:101`, `DL:143`).
   Generated CUDA for one geometry (`gpu-results` `3c42cd52`,
   `results/deepep-v1-intranode-001/intranode/identity/stderr.log`, lines 70–158; `E=8, R=2,
   top_k=2`) shows both: thread `tx` writes row `tx` with one `int4` store and a `__syncthreads()`
   follows each clear (separate from the two barriers named by `DL85CompilerBarrier`).

The proof does NOT establish that TileLang/TileScale lowering inserts these barriers or preserves
own-row clear ordering for arbitrary geometries; it also proves four single-change negative controls
showing that dropping either reduction barrier (`expertBarrier := false` or `rankBarrier := false`)
introduces both a cross-thread shared-memory `DataRace` (`¬ DRF`) and a complete execution with
stale shared-memory reads producing wrong output counts.

## Link to Pinned Source & Model Scope (Same Embedding Strength as `#2613`)
`k22_quoted_reference_shape` anchors the module directly to the quoted AST in
`VeriTile.Bench.References.GetDispatchLayout.program` (`#2582`), and
`k22_quoted_reference_no_explicit_sync_threads` checks on that quoted AST that no explicit
`T.sync_threads` call appears in the body (explaining the DL-85 premise). As in `#2613`
(`ParametricDispatchContract.lean`), no automated lowering from an admitted `TileLang.Program` to
a `Dist.Launch` is implemented; faithfulness of `k22Launch` to `DL:78–154` rests on the cited
source lines.

### Fixed / Idealized in This Model
- (a) Each thread's per-row `T.clear` (`DL:89, 120`) and serial accumulation (`DL:96–101, 127–145`)
  over its own shared-memory row `tx` are represented by one plain store per `(tx, col)` cell
  carrying the exact accumulated strided-loop count (`threadExpertCount`, `threadRankCount`).
  In the model thread `tx` writes only its own row `tx` before the barrier, preserving all
  cross-thread shared-memory read-after-write dependencies and data-race edges; in the pinned
  source `T.clear` is a block-wide fill, so the source-to-model step is recorded by
  `DL85ClearOrdering` (which has no Lean content — the model already fixes own-row stores and
  the proof does not use `DL85ClearOrdering`; for every symbolic `(threads, expertsPerSM,
  ranksPerSM)`, lowering must either fill row `tx` from thread `tx` or insert a CTA barrier after
  `T.clear` before `DL:101` / `DL:143`; generated CUDA in `gpu-results` `3c42cd52`,
  `results/deepep-v1-intranode-001/intranode/identity/stderr.log`, lines 70–158 for `E=8, R=2,
  top_k=2` shows both an own-row `int4` store and a `__syncthreads()` after each clear).
- (b) Arithmetic counters use unbounded `Nat` (`MemCell.of .nat`) and `Int` (`topkIdx`); `int32`
  overflow and `int64` narrowing at `DL:98–99, 132–134` are not modelled.
- (c) Each rank runs K22 independently on its own device memory (`Space.global rank`) with zero
  cross-rank communication (`DL:2`).

## Compatibility with `#2613` (`ParametricDispatchContract`) & `#2662` (`#2600`)
`LayoutParams.ofDispatchParams` and `k22_correct_for_dispatchParams` bridge K22 directly to
`ParametricDispatchContract`'s `DispatchParams`, proving exact agreement with
`DispatchParams.tokenToRank`, `DispatchParams.routeLen`, and per-expert selection counts so the
end-to-end DeepEP composition (`#2662` / `#2600`) can plug this theorem directly in place of its
K22 hypothesis. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.Layout

open scoped BigOperators
open Classical
open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric

private theorem or_skip2 {A B C : Prop} (h : C) : A ∨ B ∨ C :=
  Or.inr (Or.inr h)

/-! ## 1. Pinned Source Constants & Quoted AST Anchors (`#2582`) -/

/-- Pinned TileScale commit for DeepEP v1 intranode K22 (`get_dispatch_layout.py`). -/
def k22SourceCommit : String :=
  "9ba8a605d347f600a95d0275e2639cb00122c084"

/-- SHA-256 digest of `intranode/get_dispatch_layout.py` at `9ba8a605` (`source-sha256.json`). -/
def k22SourceSha256 : String :=
  "dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd"

-- Structurally recursive check for `T.sync_threads` so kernel reduction evaluates it directly.
mutual
/-- Recursively checks whether a TileLang statement contains any `T.sync_threads` invocation. -/
def stmtContainsSyncThreads : VeriTile.TileLang.Statement → Bool
  | .invoke callee _ => callee == `T.sync_threads
  | .branch _ yes no => stmtsContainSyncThreads yes || stmtsContainSyncThreads no
  | .loop _ _ _ body => stmtsContainSyncThreads body
  | .kernel _ _ body => stmtsContainSyncThreads body
  | .role _ body => stmtsContainSyncThreads body
  | .whileLoop _ body => stmtsContainSyncThreads body
  | _ => Bool.false

def stmtsContainSyncThreads : List VeriTile.TileLang.Statement → Bool
  | [] => Bool.false
  | s :: rest => stmtContainsSyncThreads s || stmtsContainSyncThreads rest
end

/-- Anchors this contract directly to the quoted AST in
`VeriTile.Bench.References.GetDispatchLayout.program` (`#2582`): `.tileScale` mode, factory
`get_dispatch_layout_kernel(num_topk, num_experts, num_ranks)` returning `@T.prim_func
get_dispatch_layout_main(topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank)`. -/
theorem k22_quoted_reference_shape :
    match VeriTile.Bench.References.GetDispatchLayout.program with
    | ⟨.tileScale, [], none, .factory fn [] pf ret⟩ =>
      fn.name = `get_dispatch_layout_kernel ∧
      pf.name = `get_dispatch_layout_main ∧
      ret = `get_dispatch_layout_main ∧
      fn.params.length = 3 ∧
      pf.params.length = 4
    | _ => False :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- Checks whether the quoted `get_dispatch_layout_main` body in
`VeriTile.Bench.References.GetDispatchLayout.program` contains any explicit `T.sync_threads`. -/
def quotedBodyContainsSyncThreads : Bool :=
  match VeriTile.Bench.References.GetDispatchLayout.program.definition with
  | .factory _ _ pf _ => stmtsContainSyncThreads pf.body
  | _ => Bool.true

/-- Quoted-AST check for DL-85: the pinned `get_dispatch_layout_main` body contains no explicit
`T.sync_threads` invocation, which is why cross-thread shared-memory ordering rests on the
named `DL85CompilerBarrier` premise (`#2650`). -/
theorem k22_quoted_reference_no_explicit_sync_threads :
    quotedBodyContainsSyncThreads = Bool.false :=
  rfl

/-! ## 2. Symbolic Parameters & Grid Decomposition (`DL:69–75, 91–93, 112–116`) -/

/-- Fully symbolic parameter bundle for DeepEP v1 K22 (`get_dispatch_layout_main`, `DL:64–154`).
Every dimension and routing entry is an unrestricted variable subject only to positive block/thread
extents and `expertsPerSM ≤ threads`, `ranksPerSM ≤ threads` (matching `4 ≤ 256` and `8 ≤ 256` at
`DL:69–71`). -/
structure LayoutParams where
  numRanks : Nat
  numTokens : Nat
  numExperts : Nat
  topK : Nat
  threads : Nat
  hThreads : 0 < threads
  expertsPerSM : Nat := 4
  hExpertsPerSM : 0 < expertsPerSM := by decide
  hExpertsPerSMLe : expertsPerSM ≤ threads
  ranksPerSM : Nat := 8
  hRanksPerSM : 0 < ranksPerSM := by decide
  hRanksPerSMLe : ranksPerSM ≤ threads
  /-- Per-token top-k expert selections (`int64`; `-1` or out-of-range = no selection). -/
  topkIdx : Fin numTokens → Fin topK → Int

namespace LayoutParams

/-- `experts_per_rank = num_experts // num_ranks` (`DL:73`). -/
def expertsPerRank (L : LayoutParams) : Nat :=
  L.numExperts / L.numRanks

/-- `sm_begin = T.ceildiv(num_experts, experts_per_sm)` (`DL:72, 112`). -/
def smBegin (L : LayoutParams) : Nat :=
  (L.numExperts + L.expertsPerSM - 1) / L.expertsPerSM

/-- `T.ceildiv(num_ranks, ranks_per_sm)` (`DL:72`). -/
def rankSMs (L : LayoutParams) : Nat :=
  (L.numRanks + L.ranksPerSM - 1) / L.ranksPerSM

/-- `num_sms = ceildiv(num_experts, experts_per_sm) + ceildiv(num_ranks, ranks_per_sm)` (`DL:72`). -/
def numSMs (L : LayoutParams) : Nat :=
  L.smBegin + L.rankSMs

/-- `expert_begin_idx = bx * experts_per_sm` (`DL:91`). -/
def expertBegin (L : LayoutParams) (bx : Nat) : Nat :=
  bx * L.expertsPerSM

/-- `expert_end_idx = T.min(expert_begin_idx + experts_per_sm, num_experts)` (`DL:93`). -/
def expertEnd (L : LayoutParams) (bx : Nat) : Nat :=
  min (L.expertBegin bx + L.expertsPerSM) L.numExperts

/-- Number of active experts handled by expert block `bx`. -/
def expertCount (L : LayoutParams) (bx : Nat) : Nat :=
  L.expertEnd bx - L.expertBegin bx

/-- `rank_begin_idx = (bx - sm_begin) * ranks_per_sm` (`DL:114`, for `bx ≥ smBegin`). -/
def rankBegin (L : LayoutParams) (bx : Nat) : Nat :=
  (bx - L.smBegin) * L.ranksPerSM

/-- `rank_end_idx = T.min(rank_begin_idx + ranks_per_sm, num_ranks)` (`DL:116`). -/
def rankEnd (L : LayoutParams) (bx : Nat) : Nat :=
  min (L.rankBegin bx + L.ranksPerSM) L.numRanks

/-- Number of active ranks handled by rank block `bx`. -/
def rankCount (L : LayoutParams) (bx : Nat) : Nat :=
  L.rankEnd bx - L.rankBegin bx

private theorem mul_lt_of_lt_ceildiv {a b k : Nat} (hk : 0 < k) (h : b < (a + k - 1) / k) :
    b * k < a := by
  by_contra hge
  have hle : a ≤ b * k := Nat.le_of_not_lt hge
  have h1 : a + k - 1 < (b + 1) * k := by
    rw [Nat.add_mul, Nat.one_mul]
    omega
  have h2 : (a + k - 1) / k < b + 1 := (Nat.div_lt_iff_lt_mul hk).mpr h1
  omega

private theorem div_lt_ceildiv {a k : Nat} (hk : 0 < k) (x : Nat) (hx : x < a) :
    x / k < (a + k - 1) / k := by
  have h1 : (x / k) * k ≤ x := Nat.div_mul_le_self x k
  have h2 : (x / k + 1) * k ≤ a + k - 1 := by
    rw [Nat.add_mul, Nat.one_mul]
    omega
  have h3 : x / k + 1 ≤ (a + k - 1) / k := (Nat.le_div_iff_mul_le hk).mpr h2
  omega

theorem expertBegin_lt_numExperts (L : LayoutParams) {bx : Nat} (h : bx < L.smBegin) :
    L.expertBegin bx < L.numExperts :=
  mul_lt_of_lt_ceildiv L.hExpertsPerSM h

theorem expertCount_pos (L : LayoutParams) {bx : Nat} (h : bx < L.smBegin) :
    0 < L.expertCount bx := by
  have hlt := L.expertBegin_lt_numExperts h
  have hk := L.hExpertsPerSM
  unfold expertCount expertEnd
  omega

theorem expertCount_le_expertsPerSM (L : LayoutParams) (bx : Nat) :
    L.expertCount bx ≤ L.expertsPerSM := by
  unfold expertCount expertEnd
  omega

theorem expertCount_le_threads (L : LayoutParams) (bx : Nat) :
    L.expertCount bx ≤ L.threads :=
  Nat.le_trans (L.expertCount_le_expertsPerSM bx) L.hExpertsPerSMLe

theorem expertBegin_add_lt_numExperts (L : LayoutParams) {bx col : Nat}
    (hcol : col < L.expertCount bx) :
    L.expertBegin bx + col < L.numExperts := by
  unfold expertCount expertEnd at hcol
  omega

theorem expert_bx_lt_smBegin (L : LayoutParams) (e : Fin L.numExperts) :
    e.val / L.expertsPerSM < L.smBegin :=
  div_lt_ceildiv L.hExpertsPerSM e.val e.isLt

theorem expert_col_lt_count (L : LayoutParams) (e : Fin L.numExperts) :
    e.val % L.expertsPerSM < L.expertCount (e.val / L.expertsPerSM) := by
  have hmod : e.val % L.expertsPerSM < L.expertsPerSM := Nat.mod_lt e.val L.hExpertsPerSM
  have hdiv : (e.val / L.expertsPerSM) * L.expertsPerSM + e.val % L.expertsPerSM = e.val := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod e.val L.expertsPerSM
  unfold expertCount expertEnd expertBegin
  omega

theorem expert_decomp (L : LayoutParams) (e : Fin L.numExperts) :
    L.expertBegin (e.val / L.expertsPerSM) + e.val % L.expertsPerSM = e.val := by
  unfold expertBegin
  rw [Nat.mul_comm]
  exact Nat.div_add_mod e.val L.expertsPerSM

theorem expert_unique (L : LayoutParams) {bx₁ col₁ bx₂ col₂ : Nat}
    (hc₁ : col₁ < L.expertCount bx₁) (hc₂ : col₂ < L.expertCount bx₂)
    (hEq : L.expertBegin bx₁ + col₁ = L.expertBegin bx₂ + col₂) :
    bx₁ = bx₂ ∧ col₁ = col₂ := by
  have h1 : col₁ < L.expertsPerSM := Nat.lt_of_lt_of_le hc₁ (L.expertCount_le_expertsPerSM bx₁)
  have h2 : col₂ < L.expertsPerSM := Nat.lt_of_lt_of_le hc₂ (L.expertCount_le_expertsPerSM bx₂)
  unfold expertBegin at hEq
  have hdiv1 : (bx₁ * L.expertsPerSM + col₁) / L.expertsPerSM = bx₁ := by
    rw [Nat.mul_comm, Nat.mul_add_div L.hExpertsPerSM, Nat.div_eq_of_lt h1, Nat.add_zero]
  have hdiv2 : (bx₂ * L.expertsPerSM + col₂) / L.expertsPerSM = bx₂ := by
    rw [Nat.mul_comm, Nat.mul_add_div L.hExpertsPerSM, Nat.div_eq_of_lt h2, Nat.add_zero]
  have hbx : bx₁ = bx₂ := by rw [← hdiv1, hEq, hdiv2]
  exact ⟨hbx, by subst hbx; omega⟩

theorem rankBegin_lt_numRanks (L : LayoutParams) {bx : Nat}
    (h1 : L.smBegin ≤ bx) (h2 : bx < L.numSMs) :
    L.rankBegin bx < L.numRanks := by
  unfold rankBegin
  apply mul_lt_of_lt_ceildiv L.hRanksPerSM
  unfold numSMs rankSMs at h2
  omega

theorem rankCount_pos (L : LayoutParams) {bx : Nat}
    (h1 : L.smBegin ≤ bx) (h2 : bx < L.numSMs) :
    0 < L.rankCount bx := by
  have hlt := L.rankBegin_lt_numRanks h1 h2
  have hk := L.hRanksPerSM
  unfold rankCount rankEnd
  omega

theorem rankCount_le_ranksPerSM (L : LayoutParams) (bx : Nat) :
    L.rankCount bx ≤ L.ranksPerSM := by
  unfold rankCount rankEnd
  omega

theorem rankCount_le_threads (L : LayoutParams) (bx : Nat) :
    L.rankCount bx ≤ L.threads :=
  Nat.le_trans (L.rankCount_le_ranksPerSM bx) L.hRanksPerSMLe

theorem rankBegin_add_lt_numRanks (L : LayoutParams) {bx col : Nat}
    (hcol : col < L.rankCount bx) :
    L.rankBegin bx + col < L.numRanks := by
  unfold rankCount rankEnd at hcol
  omega

theorem rank_bx_bounds (L : LayoutParams) (r : Fin L.numRanks) :
    L.smBegin ≤ L.smBegin + r.val / L.ranksPerSM ∧
    L.smBegin + r.val / L.ranksPerSM < L.numSMs := by
  have h := div_lt_ceildiv L.hRanksPerSM r.val r.isLt
  unfold numSMs rankSMs
  exact ⟨Nat.le_add_right _ _, by omega⟩

theorem rank_col_lt_count (L : LayoutParams) (r : Fin L.numRanks) :
    r.val % L.ranksPerSM < L.rankCount (L.smBegin + r.val / L.ranksPerSM) := by
  have hmod : r.val % L.ranksPerSM < L.ranksPerSM := Nat.mod_lt r.val L.hRanksPerSM
  have hdiv : (r.val / L.ranksPerSM) * L.ranksPerSM + r.val % L.ranksPerSM = r.val := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod r.val L.ranksPerSM
  unfold rankCount rankEnd rankBegin
  simp only [Nat.add_sub_cancel_left]
  omega

theorem rank_decomp (L : LayoutParams) (r : Fin L.numRanks) :
    L.rankBegin (L.smBegin + r.val / L.ranksPerSM) + r.val % L.ranksPerSM = r.val := by
  unfold rankBegin
  simp only [Nat.add_sub_cancel_left]
  rw [Nat.mul_comm]
  exact Nat.div_add_mod r.val L.ranksPerSM

theorem rank_unique (L : LayoutParams) {bx₁ col₁ bx₂ col₂ : Nat}
    (h1 : L.smBegin ≤ bx₁) (h2 : L.smBegin ≤ bx₂)
    (hc₁ : col₁ < L.rankCount bx₁) (hc₂ : col₂ < L.rankCount bx₂)
    (hEq : L.rankBegin bx₁ + col₁ = L.rankBegin bx₂ + col₂) :
    bx₁ = bx₂ ∧ col₁ = col₂ := by
  have hk1 : col₁ < L.ranksPerSM := Nat.lt_of_lt_of_le hc₁ (L.rankCount_le_ranksPerSM bx₁)
  have hk2 : col₂ < L.ranksPerSM := Nat.lt_of_lt_of_le hc₂ (L.rankCount_le_ranksPerSM bx₂)
  unfold rankBegin at hEq
  have hdiv1 : ((bx₁ - L.smBegin) * L.ranksPerSM + col₁) / L.ranksPerSM = bx₁ - L.smBegin := by
    rw [Nat.mul_comm, Nat.mul_add_div L.hRanksPerSM, Nat.div_eq_of_lt hk1, Nat.add_zero]
  have hdiv2 : ((bx₂ - L.smBegin) * L.ranksPerSM + col₂) / L.ranksPerSM = bx₂ - L.smBegin := by
    rw [Nat.mul_comm, Nat.mul_add_div L.hRanksPerSM, Nat.div_eq_of_lt hk2, Nat.add_zero]
  have hsub : bx₁ - L.smBegin = bx₂ - L.smBegin := by rw [← hdiv1, hEq, hdiv2]
  have hbx : bx₁ = bx₂ := by omega
  exact ⟨hbx, by subst hbx; omega⟩

/-! ## 3. Specification from `topk_idx` & Per-Thread Strided Accumulation -/

/-- Specification for `num_tokens_per_expert[e]` (`DL:32`): total number of `(token, topk_slot)`
selections equal to expert `e`. -/
def specNumTokensPerExpert (L : LayoutParams) (e : Fin L.numExperts) : Nat :=
  ∑ t : Fin L.numTokens, ∑ j : Fin L.topK,
    if L.topkIdx t j = (e.val : Int) then 1 else 0

/-- Specification for `is_token_in_rank[t, r]` (`DL:33`): `true` iff token `t` selects at least
one expert in rank `r`'s owned block `[r * expertsPerRank, (r + 1) * expertsPerRank)`. -/
def specIsTokenInRank (L : LayoutParams) (t : Fin L.numTokens) (r : Fin L.numRanks) : Bool :=
  (List.finRange L.topK).any fun j =>
    decide ((r.val * L.expertsPerRank : Int) ≤ L.topkIdx t j ∧
            L.topkIdx t j < ((r.val + 1) * L.expertsPerRank : Int))

/-- Specification for `num_tokens_per_rank[r]` (`DL:29`): number of tokens `t` with
`specIsTokenInRank t r = true` (deduplicated across multiple top-k hits on the same rank). -/
def specNumTokensPerRank (L : LayoutParams) (r : Fin L.numRanks) : Nat :=
  ∑ t : Fin L.numTokens, if L.specIsTokenInRank t r then 1 else 0

theorem specIsTokenInRank_eq_true (L : LayoutParams) (t : Fin L.numTokens) (r : Fin L.numRanks) :
    L.specIsTokenInRank t r = Bool.true ↔
      ∃ j : Fin L.topK,
        (r.val * L.expertsPerRank : Int) ≤ L.topkIdx t j ∧
        L.topkIdx t j < ((r.val + 1) * L.expertsPerRank : Int) := by
  simp [specIsTokenInRank]

/-- Exact iteration sequence of `for i in T.serial(cur, stop, step):` (`DL:96, 127`). -/
def serialRangeAux (cur stop step : Nat) (hStep : 0 < step) : List (Fin stop) :=
  if h : cur < stop then
    ⟨cur, h⟩ :: serialRangeAux (cur + step) stop step hStep
  else []
termination_by stop - cur
decreasing_by omega

/-- Strided token list visited by thread `tx` in `for i in T.serial(tx, num_tokens, threads):`
(`DL:96, 127`). -/
def stridedTokens (L : LayoutParams) (tx : Nat) : List (Fin L.numTokens) :=
  (List.finRange L.numTokens).filter fun t => decide (t.val % L.threads = tx)

private theorem mem_serialRangeAux {cur stop step : Nat} (hStep : 0 < step) (t : Fin stop) :
    t ∈ serialRangeAux cur stop step hStep ↔ cur ≤ t.val ∧ t.val % step = cur % step := by
  unfold serialRangeAux
  split_ifs with h
  · simp only [List.mem_cons]
    rw [mem_serialRangeAux hStep t]
    constructor
    · rintro (rfl | ⟨hle, hmod⟩)
      · exact ⟨Nat.le_refl _, rfl⟩
      · exact ⟨by omega, by simpa [Nat.add_mod_right] using hmod⟩
    · rintro ⟨hle, hmod⟩
      by_cases heq : t.val = cur
      · exact Or.inl (Fin.ext heq)
      · refine Or.inr ⟨?_, by simpa [Nat.add_mod_right] using hmod⟩
        have hlt : cur < t.val := Nat.lt_of_le_of_ne hle (Ne.symm heq)
        have hd : cur / step < t.val / step := by
          by_contra hge
          have hle' : t.val / step ≤ cur / step := Nat.le_of_not_lt hge
          have h1 := Nat.div_add_mod t.val step
          have h2 := Nat.div_add_mod cur step
          have hmul : step * (t.val / step) ≤ step * (cur / step) := Nat.mul_le_mul_left step hle'
          omega
        have h1 := Nat.div_add_mod t.val step
        have h2 := Nat.div_add_mod cur step
        have hmul : step * (cur / step + 1) ≤ step * (t.val / step) :=
          Nat.mul_le_mul_left step hd
        rw [Nat.mul_add, Nat.mul_one] at hmul
        omega
  · constructor
    · intro hm; cases hm
    · rintro ⟨hle, _⟩; omega
termination_by stop - cur
decreasing_by omega

private theorem pairwise_lt_serialRangeAux (cur stop step : Nat) (hStep : 0 < step) :
    (serialRangeAux cur stop step hStep).Pairwise (· < ·) := by
  unfold serialRangeAux
  split_ifs with h
  · refine List.pairwise_cons.mpr ⟨?_, pairwise_lt_serialRangeAux (cur + step) stop step hStep⟩
    intro t ht
    have hle := ((mem_serialRangeAux hStep t).mp ht).1
    exact show cur < t.val by omega
  · exact List.Pairwise.nil
termination_by stop - cur
decreasing_by omega

private theorem list_eq_of_pairwise_lt_iff {α : Type} [LinearOrder α] :
    ∀ {l₁ l₂ : List α}, l₁.Pairwise (· < ·) → l₂.Pairwise (· < ·) →
      (∀ x, x ∈ l₁ ↔ x ∈ l₂) → l₁ = l₂
  | [], [], _, _, _ => rfl
  | [], y :: _, _, _, h => absurd ((h y).mpr (List.mem_cons_self ..)) (by simp)
  | x :: _, [], _, _, h => absurd ((h x).mp (List.mem_cons_self ..)) (by simp)
  | x :: xs, y :: ys, h1, h2, h => by
    rw [List.pairwise_cons] at h1 h2
    have hxy : x = y := by
      rcases lt_trichotomy x y with hlt | rfl | hgt
      · have hx : x ∈ y :: ys := (h x).mp (List.mem_cons_self ..)
        rcases List.mem_cons.mp hx with rfl | hxs
        · exact (lt_irrefl _ hlt).elim
        · exact (lt_asymm hlt (h2.1 x hxs)).elim
      · rfl
      · have hy : y ∈ x :: xs := (h y).mpr (List.mem_cons_self ..)
        rcases List.mem_cons.mp hy with rfl | hys
        · exact (lt_irrefl _ hgt).elim
        · exact (lt_asymm hgt (h1.1 y hys)).elim
    subst hxy
    congr 1
    apply list_eq_of_pairwise_lt_iff h1.2 h2.2
    intro z
    constructor
    · intro hz
      have hne : z ≠ x := ne_of_gt (h1.1 z hz)
      exact (List.mem_cons.mp ((h z).mp (List.mem_cons_of_mem x hz))).resolve_left hne
    · intro hz
      have hne : z ≠ x := ne_of_gt (h2.1 z hz)
      exact (List.mem_cons.mp ((h z).mpr (List.mem_cons_of_mem x hz))).resolve_left hne

/-- The literal `T.serial(tx, num_tokens, threads)` sequence (`DL:96, 127`) equals
`L.stridedTokens tx` for every thread `tx < L.threads`. -/
theorem serialRangeAux_eq_stridedTokens (L : LayoutParams) {tx : Nat} (htx : tx < L.threads) :
    serialRangeAux tx L.numTokens L.threads L.hThreads = L.stridedTokens tx := by
  apply list_eq_of_pairwise_lt_iff
  · exact pairwise_lt_serialRangeAux tx L.numTokens L.threads L.hThreads
  · exact (List.pairwise_lt_finRange L.numTokens).filter _
  · intro t
    rw [mem_serialRangeAux L.hThreads t, stridedTokens, List.mem_filter]
    simp only [List.mem_finRange, true_and, decide_eq_true_eq, Nat.mod_eq_of_lt htx]
    constructor
    · exact And.right
    · intro hmod
      refine ⟨?_, hmod⟩
      have := Nat.mod_le t.val L.threads
      omega

theorem stridedTokens_nodup (L : LayoutParams) (tx : Nat) :
    (L.stridedTokens tx).Nodup :=
  (List.nodup_finRange L.numTokens).filter _

theorem mem_stridedTokens (L : LayoutParams) (tx : Nat) (t : Fin L.numTokens) :
    t ∈ L.stridedTokens tx ↔ t.val % L.threads = tx := by
  simp [stridedTokens]

theorem stridedTokens_map_sum_eq_filter_sum (L : LayoutParams) (tx : Nat)
    (f : Fin L.numTokens → Nat) :
    ((L.stridedTokens tx).map f).sum =
      ∑ t ∈ Finset.univ.filter (fun t : Fin L.numTokens => t.val % L.threads = tx), f t := by
  have hnd : (L.stridedTokens tx).Nodup := L.stridedTokens_nodup tx
  have h1 : ((L.stridedTokens tx).map f).sum =
      ∑ t ∈ (L.stridedTokens tx).toFinset, f t := by
    rw [← List.sum_toFinset _ hnd]
  rw [h1]
  congr 1
  ext t
  simp [stridedTokens]

/-- Exact thread-stride partition identity: summing any per-token function over each thread's
`T.serial(tx, num_tokens, threads)` slice and then over `tx : Fin L.threads` equals the sum over
all `t : Fin L.numTokens`. -/
theorem sum_over_threads_strided (L : LayoutParams) (f : Fin L.numTokens → Nat) :
    ∑ tx : Fin L.threads, ((L.stridedTokens tx.val).map f).sum = ∑ t : Fin L.numTokens, f t := by
  have hEq :
      ∑ tx : Fin L.threads, ((L.stridedTokens tx.val).map f).sum =
        ∑ tx : Fin L.threads,
          ∑ t ∈ Finset.univ.filter (fun t : Fin L.numTokens =>
            (⟨t.val % L.threads, Nat.mod_lt t.val L.hThreads⟩ : Fin L.threads) = tx), f t := by
    refine Finset.sum_congr rfl fun tx _ => ?_
    rw [L.stridedTokens_map_sum_eq_filter_sum]
    congr 1
    ext t
    simp [Fin.ext_iff]
  rw [hEq]
  exact Finset.sum_fiberwise_of_maps_to (fun _ _ => Finset.mem_univ _) f

/-- Per-thread shared-memory count `tokens_per_expert_per_thread[tx, col]` accumulated by
`DL:96–101` in expert block `bx`. -/
def threadExpertCount (L : LayoutParams) (bx tx col : Nat) : Nat :=
  ((L.stridedTokens tx).map fun t =>
    ∑ j : Fin L.topK,
      if L.topkIdx t j = ((L.expertBegin bx + col : Nat) : Int) then 1 else 0).sum

/-- Local rank hit counter `is_in_rank[col]` computed for token `t` in rank block `bx` by
`DL:128–138`. -/
def localIsInRank (L : LayoutParams) (bx : Nat) (t : Fin L.numTokens) (col : Nat) : Nat :=
  ∑ j : Fin L.topK,
    if (L.rankBegin bx * L.expertsPerRank : Int) ≤ L.topkIdx t j ∧
       L.topkIdx t j < (L.rankEnd bx * L.expertsPerRank : Int) ∧
       (L.topkIdx t j).toNat / L.expertsPerRank - L.rankBegin bx = col
    then 1 else 0

/-- Exact equivalence of `DL:135–141` (`is_in_rank[col] > 0`) to `specIsTokenInRank`, covering
all `expertsPerRank` (including `0`) and arbitrary `Int` values (including `-1` and out-of-range). -/
theorem localIsInRank_pos_iff (L : LayoutParams) {bx col : Nat}
    (hcol : col < L.rankCount bx) (t : Fin L.numTokens) :
    0 < L.localIsInRank bx t col ↔
      L.specIsTokenInRank t ⟨L.rankBegin bx + col, L.rankBegin_add_lt_numRanks hcol⟩ = Bool.true := by
  rw [L.specIsTokenInRank_eq_true]
  unfold localIsInRank
  have hSumPos :
      (0 < ∑ j : Fin L.topK,
        if (L.rankBegin bx * L.expertsPerRank : Int) ≤ L.topkIdx t j ∧
           L.topkIdx t j < (L.rankEnd bx * L.expertsPerRank : Int) ∧
           (L.topkIdx t j).toNat / L.expertsPerRank - L.rankBegin bx = col
        then 1 else 0) ↔
      ∃ j : Fin L.topK,
        (L.rankBegin bx * L.expertsPerRank : Int) ≤ L.topkIdx t j ∧
        L.topkIdx t j < (L.rankEnd bx * L.expertsPerRank : Int) ∧
        (L.topkIdx t j).toNat / L.expertsPerRank - L.rankBegin bx = col := by
    constructor
    · intro hpos
      by_contra hnone
      push Not at hnone
      have hzero :
          (∑ j : Fin L.topK,
            if (L.rankBegin bx * L.expertsPerRank : Int) ≤ L.topkIdx t j ∧
               L.topkIdx t j < (L.rankEnd bx * L.expertsPerRank : Int) ∧
               (L.topkIdx t j).toNat / L.expertsPerRank - L.rankBegin bx = col
            then 1 else 0) = 0 := by
        apply Finset.sum_eq_zero
        intro j _
        split_ifs with h
        · exact absurd h.2.2 (hnone j h.1 h.2.1)
        · rfl
      omega
    · rintro ⟨j, hj⟩
      have hle : (1 : Nat) ≤
          ∑ j' : Fin L.topK,
            if (L.rankBegin bx * L.expertsPerRank : Int) ≤ L.topkIdx t j' ∧
               L.topkIdx t j' < (L.rankEnd bx * L.expertsPerRank : Int) ∧
               (L.topkIdx t j').toNat / L.expertsPerRank - L.rankBegin bx = col
            then 1 else 0 := by
        have hmem : j ∈ (Finset.univ : Finset (Fin L.topK)) := Finset.mem_univ j
        have hsingle := Finset.single_le_sum (f := fun j' : Fin L.topK =>
          if (L.rankBegin bx * L.expertsPerRank : Int) ≤ L.topkIdx t j' ∧
             L.topkIdx t j' < (L.rankEnd bx * L.expertsPerRank : Int) ∧
             (L.topkIdx t j').toNat / L.expertsPerRank - L.rankBegin bx = col
          then 1 else 0) (fun _ _ => Nat.zero_le _) hmem
        simpa [hj] using hsingle
      omega
  rw [hSumPos]
  refine exists_congr fun j => ?_
  set x := L.topkIdx t j
  set epr := L.expertsPerRank
  set rb := L.rankBegin bx
  set re := L.rankEnd bx
  have hcol_lt : rb + col < re := by unfold rankCount at hcol; omega
  by_cases hepr : epr = 0
  · simp [hepr]
    omega
  · have heprPos : 0 < epr := Nat.pos_of_ne_zero hepr
    have hCastMul : ∀ a b : Nat, (a : Int) * (b : Int) = ((a * b : Nat) : Int) := fun a b =>
      (Int.natCast_mul a b).symm
    have hCastAdd : ∀ a b : Nat, (a : Int) + (b : Int) = ((a + b : Nat) : Int) := fun a b =>
      (Int.natCast_add a b).symm
    constructor
    · rintro ⟨h1, h2, h3⟩
      have hxnn : (0 : Int) ≤ x := le_trans (by positivity) h1
      have hxn : (x.toNat : Int) = x := Int.toNat_of_nonneg hxnn
      have h1n : rb * epr ≤ x.toNat := by
        rw [hCastMul, ← hxn] at h1
        exact Int.ofNat_le.mp h1
      have hdivGe : rb ≤ x.toNat / epr := (Nat.le_div_iff_mul_le heprPos).mpr h1n
      have hdivEq : x.toNat / epr = rb + col := by omega
      have hlo : (rb + col) * epr ≤ x.toNat := by
        rw [← hdivEq, Nat.mul_comm]; exact Nat.mul_div_le x.toNat epr
      have hhi : x.toNat < (rb + col + 1) * epr := by
        rw [← hdivEq, Nat.add_mul, Nat.one_mul, Nat.mul_comm]
        have := Nat.div_add_mod x.toNat epr
        have := Nat.mod_lt x.toNat heprPos
        omega
      dsimp only
      change ((rb + col : Nat) : Int) * (epr : Int) ≤ x ∧
        x < (((rb + col : Nat) : Int) + (1 : Nat)) * (epr : Int)
      rw [hCastAdd, hCastMul, hCastMul, ← hxn]
      exact ⟨Int.ofNat_le.mpr hlo, Int.ofNat_lt.mpr hhi⟩
    · rintro ⟨h1, h2⟩
      dsimp only at h1 h2
      have hxnn : (0 : Int) ≤ x := le_trans (by positivity) h1
      have hxn : (x.toNat : Int) = x := Int.toNat_of_nonneg hxnn
      change ((rb + col : Nat) : Int) * (epr : Int) ≤ x at h1
      change x < (((rb + col : Nat) : Int) + (1 : Nat)) * (epr : Int) at h2
      rw [hCastMul, ← hxn] at h1
      rw [hCastAdd, hCastMul, ← hxn] at h2
      have hlo : (rb + col) * epr ≤ x.toNat := Int.ofNat_le.mp h1
      have hhi : x.toNat < (rb + col + 1) * epr := Int.ofNat_lt.mp h2
      have hrb_le : rb * epr ≤ (rb + col) * epr :=
        Nat.mul_le_mul_right epr (Nat.le_add_right rb col)
      have hre_ge : (rb + col + 1) * epr ≤ re * epr :=
        Nat.mul_le_mul_right epr (by omega)
      have hdivEq : x.toNat / epr = rb + col := by
        have hge : rb + col ≤ x.toNat / epr := (Nat.le_div_iff_mul_le heprPos).mpr hlo
        have hlt : x.toNat / epr < rb + col + 1 := (Nat.div_lt_iff_lt_mul heprPos).mpr hhi
        omega
      rw [hCastMul, hCastMul, ← hxn]
      exact ⟨Int.ofNat_le.mpr (Nat.le_trans hrb_le hlo),
        Int.ofNat_lt.mpr (Nat.lt_of_lt_of_le hhi hre_ge), by show x.toNat / epr - rb = col; omega⟩

/-- Per-thread shared-memory count `tokens_per_rank_per_thread[tx, col]` accumulated by
`DL:127–145` in rank block `bx`. -/
def threadRankCount (L : LayoutParams) (bx tx col : Nat) : Nat :=
  ((L.stridedTokens tx).map fun t => if 0 < L.localIsInRank bx t col then 1 else 0).sum

/-- Cross-thread reduction identity for `DL:106–108` (`num_tokens_per_expert`). -/
theorem sum_threadExpertCount_eq_spec (L : LayoutParams) (e : Fin L.numExperts) :
    ∑ tx : Fin L.threads, L.threadExpertCount (e.val / L.expertsPerSM) tx.val (e.val % L.expertsPerSM) =
      L.specNumTokensPerExpert e := by
  unfold threadExpertCount specNumTokensPerExpert
  have hd := L.expert_decomp e
  simpa [hd] using L.sum_over_threads_strided fun t =>
    ∑ j : Fin L.topK, if L.topkIdx t j = (e.val : Int) then 1 else 0

/-- Cross-thread reduction identity for `DL:150–152` (`num_tokens_per_rank`). -/
theorem sum_threadRankCount_eq_spec (L : LayoutParams) (r : Fin L.numRanks) :
    ∑ tx : Fin L.threads,
      L.threadRankCount (L.smBegin + r.val / L.ranksPerSM) tx.val (r.val % L.ranksPerSM) =
      L.specNumTokensPerRank r := by
  unfold threadRankCount specNumTokensPerRank
  have hcol := L.rank_col_lt_count r
  have hdecomp := L.rank_decomp r
  have hfun :
      (fun t : Fin L.numTokens =>
        if 0 < L.localIsInRank (L.smBegin + r.val / L.ranksPerSM) t (r.val % L.ranksPerSM)
        then 1 else 0) =
      (fun t : Fin L.numTokens => if L.specIsTokenInRank t r then 1 else 0) := by
    funext t
    have hiff := L.localIsInRank_pos_iff hcol t
    have hr : (⟨L.rankBegin (L.smBegin + r.val / L.ranksPerSM) + r.val % L.ranksPerSM,
        L.rankBegin_add_lt_numRanks hcol⟩ : Fin L.numRanks) = r := Fin.ext hdecomp
    rw [hr] at hiff
    by_cases h : L.specIsTokenInRank t r = Bool.true
    · simp [h, hiff.mpr h]
    · have hfalse : L.specIsTokenInRank t r = Bool.false := by cases hb : L.specIsTokenInRank t r <;> simp_all
      have hnot : ¬ (0 < L.localIsInRank (L.smBegin + r.val / L.ranksPerSM) t (r.val % L.ranksPerSM)) :=
        fun hp => h (hiff.mp hp)
      simp [hfalse, hnot]
  rw [hfun]
  exact L.sum_over_threads_strided fun t => if L.specIsTokenInRank t r then 1 else 0

/-! ## 4. Direct Bridge to `#2613` (`DispatchParams`) for `#2662` / `#2600` -/

/-- Converts a rank `s`'s `Option (Fin P.numExperts)` routing table in `DispatchParams` (`#2613`)
into K22's `LayoutParams` (`none ↦ -1`, `some e ↦ e.val`). -/
def ofDispatchParams (P : DispatchParams) (s : Fin P.numRanks)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads) : LayoutParams where
  numRanks := P.numRanks
  numTokens := P.numTokens
  numExperts := P.numExperts
  topK := P.topK
  threads := threads
  hThreads := hThreads
  expertsPerSM := expertsPerSM
  hExpertsPerSM := hExpertsPerSM
  hExpertsPerSMLe := hExpertsPerSMLe
  ranksPerSM := ranksPerSM
  hRanksPerSM := hRanksPerSM
  hRanksPerSMLe := hRanksPerSMLe
  topkIdx t j :=
    match P.topkIdx s t j with
    | some e => (e.val : Int)
    | none => -1

/-- Default source-constant instantiation (`threads = 256, expertsPerSM = 4, ranksPerSM = 8`,
`DL:69–71`) of `ofDispatchParams`. -/
def ofDispatchParamsDefault (P : DispatchParams) (s : Fin P.numRanks) : LayoutParams :=
  ofDispatchParams P s 256 4 8 (by decide) (by decide) (by decide) (by decide) (by decide)

theorem ofDispatchParams_specIsTokenInRank_eq (P : DispatchParams) (s : Fin P.numRanks)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (t : Fin P.numTokens) (d : Fin P.numRanks) :
    (ofDispatchParams P s threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe).specIsTokenInRank t d =
      P.tokenToRank s t d := by
  unfold specIsTokenInRank DispatchParams.tokenToRank
  congr 1
  funext j
  dsimp only [ofDispatchParams, expertsPerRank, DispatchParams.ownsExpert, DispatchParams.numLocalExperts]
  have go : ∀ opt : Option (Fin P.numExperts),
      decide ((d.val : Int) * (P.numExperts / P.numRanks : Nat) ≤ (match opt with | some e => (e.val : Int) | none => -1) ∧
        (match opt with | some e => (e.val : Int) | none => -1) < ((d.val : Int) + 1) * (P.numExperts / P.numRanks : Nat)) =
      match opt with
      | some e => decide (d.val * (P.numExperts / P.numRanks) ≤ e.val ∧ e.val < (d.val + 1) * (P.numExperts / P.numRanks))
      | none => Bool.false := by
    intro opt
    cases opt with
    | none =>
      simp only [decide_eq_false_iff_not]
      intro hle
      have hnn : (0 : Int) ≤ (d.val : Int) * (P.numExperts / P.numRanks : Nat) := by positivity
      omega
    | some e =>
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq]
      norm_cast
  exact go (P.topkIdx s t j)

theorem ofDispatchParams_specNumTokensPerRank_eq (P : DispatchParams) (s : Fin P.numRanks)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (d : Fin P.numRanks) :
    (ofDispatchParams P s threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe).specNumTokensPerRank d =
      P.routeLen s d := by
  unfold specNumTokensPerRank DispatchParams.routeLen DispatchParams.routeTokens
  change (∑ t : Fin P.numTokens,
      if (ofDispatchParams P s threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe).specIsTokenInRank t d = Bool.true
      then 1 else 0) = _
  have hInd :
      (∑ t : Fin P.numTokens,
        if (ofDispatchParams P s threads expertsPerSM ranksPerSM hThreads
            hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe).specIsTokenInRank t d = Bool.true
        then 1 else 0) =
      ∑ t : Fin P.numTokens, if P.tokenToRank s t d = Bool.true then 1 else 0 := by
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [ofDispatchParams_specIsTokenInRank_eq]
  rw [hInd]
  have hCard :
      (∑ t : Fin P.numTokens, if P.tokenToRank s t d = Bool.true then 1 else 0) =
        ((List.finRange P.numTokens).filter fun t => P.tokenToRank s t d).length := by
    rw [Finset.sum_boole, Nat.cast_id]
    have hnd : ((List.finRange P.numTokens).filter fun t => P.tokenToRank s t d).Nodup :=
      (List.nodup_finRange P.numTokens).filter _
    rw [← List.toFinset_card_of_nodup hnd]
    congr 1
    ext t
    simp
  exact hCard

theorem ofDispatchParams_specNumTokensPerExpert_eq (P : DispatchParams) (s : Fin P.numRanks)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (e : Fin P.numExperts) :
    (ofDispatchParams P s threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe).specNumTokensPerExpert e =
      ∑ t : Fin P.numTokens, ∑ j : Fin P.topK, if P.topkIdx s t j = some e then 1 else 0 := by
  unfold specNumTokensPerExpert
  refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun j _ => ?_
  dsimp only [ofDispatchParams]
  have go : ∀ opt : Option (Fin P.numExperts),
      (if (match opt with | some e => (e.val : Int) | none => -1) = (e.val : Int) then 1 else 0) =
      (if opt = some e then 1 else 0) := by
    intro opt
    cases opt with
    | none =>
      by_cases heq : (-1 : Int) = (e.val : Int)
      · omega
      · simp [heq]
    | some e' =>
      simp only [Option.some.injEq]
      by_cases he : e' = e
      · subst he; simp
      · have hne : (e'.val : Int) ≠ (e.val : Int) := fun hval => he (Fin.ext (by omega))
        simp [he, hne]
  exact go (P.topkIdx s t j)

end LayoutParams

/-! ## 5. DL-85 Named Premise & S2 CTA Barrier Lowering (`#2650`) -/

/-- Configuration of the two intra-CTA shared-memory barriers corresponding to DL-85 (`#2650`):
- `expertBarrier`: `ThreadSync("shared")` between `DL:101` and `DL:103`;
- `rankBarrier`: `ThreadSync("shared")` between `DL:145` and `DL:147`. -/
structure K22BarrierCfg where
  expertBarrier : Bool := Bool.true
  rankBarrier : Bool := Bool.true
  deriving DecidableEq, Repr

/-- **DL-85 Named Premise (`#2650`):** asserts that TileLang/TileScale lowering inserts an
intra-CTA shared-memory barrier (`ThreadSync("shared")`, CTA-scope release on arrival and
CTA-scope acquire on exit over all `threads` threads of the block) before both cross-thread
shared-memory reductions (`DL:103` and `DL:147`).

Every positive K22 theorem takes `DL85CompilerBarrier cfg` as an explicit premise; no proof here
claims that the compiler inserts these barriers. -/
structure DL85CompilerBarrier (cfg : K22BarrierCfg) : Prop where
  expertSyncInserted : cfg.expertBarrier = Bool.true
  rankSyncInserted : cfg.rankBarrier = Bool.true

/-- Configuration of the second compiler-lowering premise for the dropped `T.clear` block-wide
fills (`DL:89`, `DL:120`): either the clear writes only thread `tx`'s own row `tx`, or
TileLang/TileScale lowering inserts a CTA barrier after the clear before thread `tx` increments
its row (`DL:101`, `DL:143`). -/
structure K22ClearCfg where
  expertClearOwnRow : Bool := Bool.true
  expertClearBarrier : Bool := Bool.true
  rankClearOwnRow : Bool := Bool.true
  rankClearBarrier : Bool := Bool.true
  deriving DecidableEq, Repr

/-- **Second DL-85 Compiler-Lowering Premise (`T.clear` at `DL:89`, `DL:120`):**
In the pinned source (`DL:89`, `DL:120`), `T.clear(tokens_per_expert_per_thread)` and
`T.clear(tokens_per_rank_per_thread)` are block-wide fills preceding each thread `tx`'s per-row
increments (`DL:101`, `DL:143`). Because idealization (a) collapses each `T.clear` and serial
accumulation into one plain store to row `tx` by thread `tx`, connecting `k22Launch` to the
pinned source relies on TileLang/TileScale lowering guaranteeing — for every symbolic
`(threads, expertsPerSM, ranksPerSM)` — that each `T.clear` is either own-row (thread `tx`
fills row `tx`) or followed by a CTA barrier before `DL:101` and `DL:143`.

Evidence for one geometry (`gpu-results` `3c42cd52`,
`results/deepep-v1-intranode-001/intranode/identity/stderr.log`, lines 70–158; `E=8, R=2,
top_k=2`): the generated CUDA inserts a `__syncthreads()` after each clear (separate from the
two reduction barriers named by `DL85CompilerBarrier`). The expert clear (`DL:89`) is one own-row
`int4` store by thread `tx`. The rank clear (`DL:120`) is two `int4` stores per thread that cross
into other threads' rows, so in that build only the barrier disjunct holds for it. The compile-only
batch `deepep-k22-clear-barrier-001` (#2902, judged PASS, issue comment 8046499618) found an
unconditional CTA barrier between the rank clear (`DL:120`) and `DL:143` (`rankClearBarrier`) in
all 5 geometries it compiled with the pinned TileScale `9ba8a605` JIT; that is evidence for those
geometries only, not a proof for symbolic ones. **No Lean proof content:** unlike `DL85CompilerBarrier` (which selects
the barrier-enabled `k22Launch` configuration `cfg`), `k22Launch` does not take `clearCfg` — the
model already fixes own-row stores (idealization (a)) and the proofs of `k22_correct` and
`k22_correct_for_dispatchParams` do not use `DL85ClearOrdering` (callers can discharge it with
`{}` and `dl85ClearOrdering_satisfiable`). This structure records the source-to-model step
alongside `DL85CompilerBarrier` rather than constraining the Lean proof; no proof here establishes
that the compiler guarantees it for arbitrary symbolic geometries. -/
structure DL85ClearOrdering (clearCfg : K22ClearCfg) : Prop where
  expertClearOrdered :
    clearCfg.expertClearOwnRow = Bool.true ∨ clearCfg.expertClearBarrier = Bool.true
  rankClearOrdered :
    clearCfg.rankClearOwnRow = Bool.true ∨ clearCfg.rankClearBarrier = Bool.true

/-- S2 lowering bridge: each DL-85 compiler-inserted CTA barrier (modelled at the S2 boundary by
signed `TileLangSync.blockBarrier`, D8) lowers to a `.atomic .cta .release` arrival bump and
`.atomic .cta .acquire` wait for `1 * threads` on the CTA phase counter. -/
theorem k22_dl85_barrier_lower (c : Cta) (tx threads : Nat) (ht : 0 < threads) :
    TileLangSync.blockBarrier
      { issuer := .thread c 0 tx
        barrier := ⟨.barrier c, "dl85_shared_sync", 0⟩
        epoch := 1
        named := []
        threads := threads
        warps := (threads + 31) / 32 } =
      some (.barrier
        (.bump ⟨.phase c (blockPhaseId [] ((threads + 31) / 32)), .add, 1, .atomic .cta .release⟩)
        (.wait (.phase c (blockPhaseId [] ((threads + 31) / 32))) .ge (1 * threads)
          (.atomic .cta .acquire))
        Bool.false) :=
  TileLangSync.blockBarrier_eq _ rfl Nat.zero_lt_one ht rfl

/-! ## 6. S4 Addresses, Agents, and `k22Launch` (`DL:78–154`) -/

/-- CTA `bx` on `rank` (`with T.Kernel(num_sms, threads=threads) as bx:`, `DL:84`). -/
def layoutCta (rank : Rank) (bx : Nat) : Cta := ⟨rank, [bx]⟩

/-- Thread `tx` inside CTA `bx` on `rank` (`tx = T.get_thread_binding()`, `DL:85`). -/
def layoutThread (rank : Rank) (bx tx : Nat) : Agent :=
  .thread (layoutCta rank bx) 0 tx

/-- Complete CTA barrier roster of `L.threads` threads in block `bx`. -/
def ctaRoster (L : LayoutParams) (rank : Rank) (bx : Nat) : List Agent :=
  (List.finRange L.threads).map fun tx => layoutThread rank bx tx.val

theorem ctaRoster_nodup (L : LayoutParams) (rank : Rank) (bx : Nat) :
    (ctaRoster L rank bx).Nodup := by
  unfold ctaRoster
  refine (List.nodup_finRange L.threads).map ?_
  intro a b h
  simp only [layoutThread, Agent.thread.injEq] at h
  exact Fin.ext h.2.2

theorem ctaRoster_length (L : LayoutParams) (rank : Rank) (bx : Nat) :
    (ctaRoster L rank bx).length = L.threads := by
  simp [ctaRoster]

theorem mem_ctaRoster_iff (L : LayoutParams) (rank : Rank) (bx : Nat) (a : Agent) :
    a ∈ ctaRoster L rank bx ↔ ∃ tx : Fin L.threads, a = layoutThread rank bx tx.val := by
  simp [ctaRoster, eq_comm]

/-- Shared-memory cell `tokens_per_expert_per_thread[tx, col]` in CTA `bx` (`DL:88`). -/
def shExpertAddr (rank : Rank) (bx tx col : Nat) : Addr :=
  ⟨.shared (layoutCta rank bx), "tokens_per_expert_per_thread", Nat.pair tx col⟩

/-- Shared-memory cell `tokens_per_rank_per_thread[tx, col]` in CTA `bx` (`DL:119`). -/
def shRankAddr (rank : Rank) (bx tx col : Nat) : Addr :=
  ⟨.shared (layoutCta rank bx), "tokens_per_rank_per_thread", Nat.pair tx col⟩

/-- Global output cell `num_tokens_per_expert[e]` on `rank` (`DL:81, 108`). -/
def numTokensPerExpertAddr (rank : Rank) (e : Nat) : Addr :=
  ⟨.global rank, "num_tokens_per_expert", e⟩

/-- Global output cell `num_tokens_per_rank[r]` on `rank` (`DL:80, 152`). -/
def numTokensPerRankAddr (rank : Rank) (r : Nat) : Addr :=
  ⟨.global rank, "num_tokens_per_rank", r⟩

/-- Global output cell `is_token_in_rank[t, r]` on `rank` (`DL:82, 142, 145`). -/
def isTokenInRankAddr (rank : Rank) (t r : Nat) : Addr :=
  ⟨.global rank, "is_token_in_rank", Nat.pair t r⟩

/-- Addresses written by K22 (`get_dispatch_layout_main`) on `rank`. -/
def IsK22WrittenAddr (L : LayoutParams) (rank : Rank) (p : Addr) : Prop :=
  (∃ bx tx col, bx < L.smBegin ∧ tx < L.threads ∧ col < L.expertCount bx ∧
    p = shExpertAddr rank bx tx col) ∨
  (∃ bx tx col, L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tx < L.threads ∧ col < L.rankCount bx ∧
    p = shRankAddr rank bx tx col) ∨
  (∃ e, e < L.numExperts ∧ p = numTokensPerExpertAddr rank e) ∨
  (∃ r, r < L.numRanks ∧ p = numTokensPerRankAddr rank r) ∨
  (∃ t r, t < L.numTokens ∧ r < L.numRanks ∧ p = isTokenInRankAddr rank t r)

/-- Program counter for one thread of K22 (`get_dispatch_layout_main`, `DL:78–154`). -/
inductive K22PC where
  /-- Expert block `DL:89, 96–101`: store `tokens_per_expert_per_thread[tx, col]`. -/
  | expStore (col : Nat)
  /-- Expert block DL-85 barrier arrival before `DL:103`. -/
  | expBarArrive
  /-- Expert block DL-85 barrier wait before `DL:103`. -/
  | expBarWait
  /-- Expert block `DL:106–107`: load `tokens_per_expert_per_thread[i, tx]` into `acc`. -/
  | expRedLoad (i acc : Nat)
  /-- Expert block `DL:108`: store `num_tokens_per_expert[expert_begin_idx + tx] = acc`. -/
  | expGlobalStore (acc : Nat)
  /-- Rank block `DL:140–145`: store `is_token_in_rank[tok, rank_begin_idx + col]`. -/
  | rankTokStore (tokIdx col : Nat)
  /-- Rank block `DL:120, 143`: store `tokens_per_rank_per_thread[tx, col]`. -/
  | rankShStore (col : Nat)
  /-- Rank block DL-85 barrier arrival before `DL:147`. -/
  | rankBarArrive
  /-- Rank block DL-85 barrier wait before `DL:147`. -/
  | rankBarWait
  /-- Rank block `DL:150–151`: load `tokens_per_rank_per_thread[i, tx]` into `acc`. -/
  | rankRedLoad (i acc : Nat)
  /-- Rank block `DL:152`: store `num_tokens_per_rank[rank_begin_idx + tx] = acc`. -/
  | rankGlobalStore (acc : Nat)
  /-- Thread completion state. -/
  | done
  deriving DecidableEq, Repr

/-- Decodes a `Nat` read from a `Fire.load` continuation result. -/
noncomputable def readNatOpt (vs : List (Option MemCell)) : Nat :=
  match vs with
  | some cell :: _ => (cell.readAs .nat).getD 0
  | _ => 0

private theorem readNatOpt_nat (n : Nat) : readNatOpt [some (.of .nat n)] = n := by
  simp [readNatOpt, MemCell.readAs, MemCell.of]

/-- Empty sequential segment for agent `a`. -/
def k22EmptySeg (a : Agent) : Segment where
  agent := a
  run σ := some σ
  reads _ := ∅
  writes _ := ∅

private theorem k22EmptySeg_sound (a : Agent) : (k22EmptySeg a).FootprintSound where
  frame σ σ' h p _ := by
    simp only [k22EmptySeg, Option.some.injEq] at h
    subst h; rfl
  confined σ σ' h := by
    simp only [k22EmptySeg, Option.some.injEq] at h
    subst h
    exact ⟨⟨σ.view a, (σ.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine σ₁ σ₂ _ hLoc := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    simp only [k22EmptySeg, Option.some.injEq] at h
    subst h
    exact ⟨σ₂, rfl, fun p hp => hp.elim, hLoc⟩

/-- Starting PC for thread `(bx, tx)` of `k22Launch`. -/
def k22StartPC (L : LayoutParams) (bx tx : Nat) : K22PC :=
  if bx < L.smBegin then
    .expStore 0
  else if 0 < (L.stridedTokens tx).length then
    .rankTokStore 0 0
  else
    .rankShStore 0

/-- Next-event transition function for thread `(bx, tx)` of K22 (`DL:78–154`). -/
noncomputable def k22Next (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx : Nat) : K22PC → Next K22PC
  | .expStore col =>
    let a := layoutThread rank bx tx
    let v := MemCell.of .nat (L.threadExpertCount bx tx col)
    let cont : K22PC :=
      if col + 1 < L.expertCount bx then .expStore (col + 1)
      else if cfg.expertBarrier then .expBarArrive
      else if tx < L.expertCount bx then .expRedLoad 0 0
      else .done
    .emitGroup ⟨a, .access .store (shExpertAddr rank bx tx col) .plain, .store v⟩ [] (fun _ => cont)
  | .expBarArrive =>
    let a := layoutThread rank bx tx
    .emitGroup ⟨a, .bump ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩, .noValue⟩
      [] (fun _ => .expBarWait)
  | .expBarWait =>
    let a := layoutThread rank bx tx
    let cont : K22PC := if tx < L.expertCount bx then .expRedLoad 0 0 else .done
    .emitGroup ⟨a, .wait (.phase (layoutCta rank bx) 0) .ge (1 * L.threads) (.atomic .cta .acquire),
      .noValue⟩ [] (fun _ => cont)
  | .expRedLoad i acc =>
    let a := layoutThread rank bx tx
    .emitGroup ⟨a, .access .load (shExpertAddr rank bx i tx) .plain, .noValue⟩ [] fun vs =>
      let acc' := acc + readNatOpt vs
      if i + 1 < L.threads then .expRedLoad (i + 1) acc' else .expGlobalStore acc'
  | .expGlobalStore acc =>
    let a := layoutThread rank bx tx
    .emitGroup ⟨a, .access .store (numTokensPerExpertAddr rank (L.expertBegin bx + tx)) .plain,
      .store (.of .nat acc)⟩ [] (fun _ => .done)
  | .rankTokStore tokIdx col =>
    let a := layoutThread rank bx tx
    let toks := L.stridedTokens tx
    if hTok : tokIdx < toks.length then
      let t := toks[tokIdx]'hTok
      let flag := decide (0 < L.localIsInRank bx t col)
      let cont : K22PC :=
        if col + 1 < L.rankCount bx then .rankTokStore tokIdx (col + 1)
        else if tokIdx + 1 < toks.length then .rankTokStore (tokIdx + 1) 0
        else .rankShStore 0
      .emitGroup ⟨a, .access .store (isTokenInRankAddr rank t.val (L.rankBegin bx + col)) .plain,
        .store (.of .bool flag)⟩ [] (fun _ => cont)
    else .finish
  | .rankShStore col =>
    let a := layoutThread rank bx tx
    let v := MemCell.of .nat (L.threadRankCount bx tx col)
    let cont : K22PC :=
      if col + 1 < L.rankCount bx then .rankShStore (col + 1)
      else if cfg.rankBarrier then .rankBarArrive
      else if tx < L.rankCount bx then .rankRedLoad 0 0
      else .done
    .emitGroup ⟨a, .access .store (shRankAddr rank bx tx col) .plain, .store v⟩ [] (fun _ => cont)
  | .rankBarArrive =>
    let a := layoutThread rank bx tx
    .emitGroup ⟨a, .bump ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩, .noValue⟩
      [] (fun _ => .rankBarWait)
  | .rankBarWait =>
    let a := layoutThread rank bx tx
    let cont : K22PC := if tx < L.rankCount bx then .rankRedLoad 0 0 else .done
    .emitGroup ⟨a, .wait (.phase (layoutCta rank bx) 1) .ge (1 * L.threads) (.atomic .cta .acquire),
      .noValue⟩ [] (fun _ => cont)
  | .rankRedLoad i acc =>
    let a := layoutThread rank bx tx
    .emitGroup ⟨a, .access .load (shRankAddr rank bx i tx) .plain, .noValue⟩ [] fun vs =>
      let acc' := acc + readNatOpt vs
      if i + 1 < L.threads then .rankRedLoad (i + 1) acc' else .rankGlobalStore acc'
  | .rankGlobalStore acc =>
    let a := layoutThread rank bx tx
    .emitGroup ⟨a, .access .store (numTokensPerRankAddr rank (L.rankBegin bx + tx)) .plain,
      .store (.of .nat acc)⟩ [] (fun _ => .done)
  | .done => .finish

/-- Parametric S4 launch for DeepEP v1 K22 (`get_dispatch_layout_main`, `DL:78–154`) on `rank`
under barrier configuration `cfg`. -/
noncomputable def k22Launch (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) :
    Launch K22PC where
  program a :=
    { segment := fun _ => k22EmptySeg a
      next := fun pc _ =>
        match a with
        | .thread ⟨r, [bx]⟩ 0 tx =>
          if r = rank ∧ bx < L.numSMs ∧ tx < L.threads then
            k22Next L rank cfg bx tx pc
          else .finish
        | _ => .finish }
  start a :=
    match a with
    | .thread ⟨r, [bx]⟩ 0 tx =>
      if r = rank ∧ bx < L.numSMs ∧ tx < L.threads then
        some (k22StartPC L bx tx)
      else none
    | _ => none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    match c with
    | .phase ⟨r, [bx]⟩ 0 =>
      if r = rank ∧ bx < L.smBegin then some (ctaRoster L rank bx) else none
    | .phase ⟨r, [bx]⟩ 1 =>
      if r = rank ∧ L.smBegin ≤ bx ∧ bx < L.numSMs then some (ctaRoster L rank bx) else none
    | _ => none
  cells := canonicalCellWrites

/-! ## 7. K22 Postcondition -/

/-- Exact K22 (`get_dispatch_layout_main`, `DL:78–154`) postcondition:
1. `num_tokens_per_expert[e]` equals `L.specNumTokensPerExpert e` for every `e : Fin L.numExperts`;
2. `num_tokens_per_rank[r]` equals `L.specNumTokensPerRank r` for every `r : Fin L.numRanks`;
3. `is_token_in_rank[t, r]` equals `L.specIsTokenInRank t r` for every `(t, r)`;
4. Frame preservation: every memory cell outside K22's written addresses is unchanged from `σ₀`. -/
def K22LayoutPost (L : LayoutParams) (rank : Rank) (σ₀ : DistState) (f : Config K22PC) : Prop :=
  (∀ e : Fin L.numExperts,
    f.mem.cell (numTokensPerExpertAddr rank e.val) = .of .nat (L.specNumTokensPerExpert e)) ∧
  (∀ r : Fin L.numRanks,
    f.mem.cell (numTokensPerRankAddr rank r.val) = .of .nat (L.specNumTokensPerRank r)) ∧
  (∀ (t : Fin L.numTokens) (r : Fin L.numRanks),
    f.mem.cell (isTokenInRankAddr rank t.val r.val) = .of .bool (L.specIsTokenInRank t r)) ∧
  (∀ p, ¬ IsK22WrittenAddr L rank p → f.mem.cell p = σ₀.cell p)

/-! ## 8. Structural & Accessibility Helpers -/

private theorem layoutThread_inj {r₁ bx₁ tx₁ r₂ bx₂ tx₂ : Nat}
    (h : layoutThread r₁ bx₁ tx₁ = layoutThread r₂ bx₂ tx₂) :
    r₁ = r₂ ∧ bx₁ = bx₂ ∧ tx₁ = tx₂ := by
  simp only [layoutThread, layoutCta, Agent.thread.injEq, Cta.mk.injEq, List.cons.injEq,
    and_true, true_and] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

private theorem shExpertAddr_inj {r₁ bx₁ tx₁ c₁ r₂ bx₂ tx₂ c₂ : Nat}
    (h : shExpertAddr r₁ bx₁ tx₁ c₁ = shExpertAddr r₂ bx₂ tx₂ c₂) :
    r₁ = r₂ ∧ bx₁ = bx₂ ∧ tx₁ = tx₂ ∧ c₁ = c₂ := by
  simp only [shExpertAddr, layoutCta, Addr.mk.injEq, Space.shared.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true, true_and, Nat.pair_eq_pair] at h
  exact ⟨h.1.1, h.1.2, h.2.1, h.2.2⟩

private theorem shRankAddr_inj {r₁ bx₁ tx₁ c₁ r₂ bx₂ tx₂ c₂ : Nat}
    (h : shRankAddr r₁ bx₁ tx₁ c₁ = shRankAddr r₂ bx₂ tx₂ c₂) :
    r₁ = r₂ ∧ bx₁ = bx₂ ∧ tx₁ = tx₂ ∧ c₁ = c₂ := by
  simp only [shRankAddr, layoutCta, Addr.mk.injEq, Space.shared.injEq, Cta.mk.injEq,
    List.cons.injEq, and_true, true_and, Nat.pair_eq_pair] at h
  exact ⟨h.1.1, h.1.2, h.2.1, h.2.2⟩

private theorem isTokenInRankAddr_inj {r₁ t₁ d₁ r₂ t₂ d₂ : Nat}
    (h : isTokenInRankAddr r₁ t₁ d₁ = isTokenInRankAddr r₂ t₂ d₂) :
    r₁ = r₂ ∧ t₁ = t₂ ∧ d₁ = d₂ := by
  simp only [isTokenInRankAddr, Addr.mk.injEq, Space.global.injEq, true_and, Nat.pair_eq_pair] at h
  exact ⟨h.1, h.2.1, h.2.2⟩

private theorem accessible_shExpert (rank bx tx i col : Nat) :
    AccessibleAt (fun _ => Bool.false) (layoutThread rank bx tx) (shExpertAddr rank bx i col) := by
  simp [AccessibleAt, Accessible, Agent.within, Agent.cta?, layoutThread, shExpertAddr]

private theorem accessible_shRank (rank bx tx i col : Nat) :
    AccessibleAt (fun _ => Bool.false) (layoutThread rank bx tx) (shRankAddr rank bx i col) := by
  simp [AccessibleAt, Accessible, Agent.within, Agent.cta?, layoutThread, shRankAddr]

private theorem accessible_global_own (rank bx tx : Nat) (reg : VeriTile.Triton.RegionName) (off : Nat) :
    AccessibleAt (fun _ => Bool.false) (layoutThread rank bx tx) ⟨.global rank, reg, off⟩ := by
  simp [AccessibleAt, Accessible, Agent.rankOf, layoutThread, layoutCta]

private theorem k22Launch_program_next (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} (hbx : bx < L.numSMs) (htx : tx < L.threads) (pc : K22PC) (σ : DistState) :
    ((k22Launch L rank cfg).program (layoutThread rank bx tx)).next pc σ =
      k22Next L rank cfg bx tx pc := by
  simp [k22Launch, layoutThread, layoutCta, hbx, htx]

private theorem k22Launch_start_thread (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} (hbx : bx < L.numSMs) (htx : tx < L.threads) :
    (k22Launch L rank cfg).start (layoutThread rank bx tx) = some (k22StartPC L bx tx) := by
  simp [k22Launch, layoutThread, layoutCta, hbx, htx]

private theorem k22Launch_start_some_iff (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (a : Agent) (pc : K22PC) :
    (k22Launch L rank cfg).start a = some pc ↔
      ∃ bx tx, bx < L.numSMs ∧ tx < L.threads ∧ a = layoutThread rank bx tx ∧
        pc = k22StartPC L bx tx := by
  constructor
  · intro h
    cases a with
    | thread c g tx =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => simp [k22Launch] at h
        | cons bx rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              simp only [k22Launch] at h
              split_ifs at h with cond
              · obtain ⟨hr, hbx, htx⟩ := cond
                subst hr
                simp only [Option.some.injEq] at h
                exact ⟨bx, tx, hbx, htx, rfl, h.symm⟩
            | succ _ => simp [k22Launch] at h
          | cons _ _ => simp [k22Launch] at h
    | _ => simp [k22Launch] at h
  · rintro ⟨bx, tx, hbx, htx, rfl, rfl⟩
    exact k22Launch_start_thread L rank cfg hbx htx

/-! ## 9. PC Ordering, Progress & Barrier Invariants -/

/-- Coarse phase stage of a `K22PC` (monotone along every thread's transitions). -/
private def pcStage : K22PC → Nat
  | .expStore _ => 0
  | .expBarArrive => 1
  | .expBarWait => 2
  | .expRedLoad _ _ => 3
  | .expGlobalStore _ => 4
  | .rankTokStore _ _ => 0
  | .rankShStore _ => 1
  | .rankBarArrive => 2
  | .rankBarWait => 3
  | .rankRedLoad _ _ => 4
  | .rankGlobalStore _ => 5
  | .done => 6

/-- Valid PC predicate for thread `(bx, tx)` of `k22Launch`. -/
private def ValidPC (L : LayoutParams) (cfg : K22BarrierCfg) (bx tx : Nat) : K22PC → Prop
  | .expStore col => bx < L.smBegin ∧ col < L.expertCount bx
  | .expBarArrive => bx < L.smBegin ∧ cfg.expertBarrier = Bool.true
  | .expBarWait => bx < L.smBegin ∧ cfg.expertBarrier = Bool.true
  | .expRedLoad i _ => bx < L.smBegin ∧ tx < L.expertCount bx ∧ i < L.threads
  | .expGlobalStore _ => bx < L.smBegin ∧ tx < L.expertCount bx
  | .rankTokStore tokIdx col =>
      L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tokIdx < (L.stridedTokens tx).length ∧ col < L.rankCount bx
  | .rankShStore col => L.smBegin ≤ bx ∧ bx < L.numSMs ∧ col < L.rankCount bx
  | .rankBarArrive => L.smBegin ≤ bx ∧ bx < L.numSMs ∧ cfg.rankBarrier = Bool.true
  | .rankBarWait => L.smBegin ≤ bx ∧ bx < L.numSMs ∧ cfg.rankBarrier = Bool.true
  | .rankRedLoad i _ => L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tx < L.rankCount bx ∧ i < L.threads
  | .rankGlobalStore _ => L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tx < L.rankCount bx
  | .done => True

/-- Cursor validity: either `none`, `some (.ready pc)` with `ValidPC`, or `some (.waiting e [] k)`
produced by `k22Next` from a valid `pc`. -/
private def ValidCursor (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat) :
    Option (Cursor K22PC) → Prop
  | none => True
  | some (.ready pc) => ValidPC L cfg bx tx pc
  | some (.waiting h t k) =>
      ∃ pc, ValidPC L cfg bx tx pc ∧ k22Next L rank cfg bx tx pc = .emitGroup h t k

/-- Extracts the underlying `K22PC` of an active cursor (`none` when finished). -/
private def cursorPC (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (cur : Option (Cursor K22PC)) : Option K22PC → Prop
  | none => cur = none
  | some pc =>
      ValidPC L cfg bx tx pc ∧
      (cur = some (.ready pc) ∨
        ∃ h t k, cur = some (.waiting h t k) ∧ k22Next L rank cfg bx tx pc = .emitGroup h t k)

/-- Whether thread `(bx, tx)` (in an expert block `bx < smBegin`) has already completed
`expBarArrive` (i.e. its cursor is at `expBarWait`, `expRedLoad`, `expGlobalStore`, `done`, or
`none`). -/
private def expArrivedPC : K22PC → Bool
  | .expStore _ | .expBarArrive => Bool.false
  | _ => Bool.true

/-- Whether thread `(bx, tx)` (in an expert block) has already completed `expBarWait`. -/
private def expWaitedPC : K22PC → Bool
  | .expStore _ | .expBarArrive | .expBarWait => Bool.false
  | _ => Bool.true

/-- Whether thread `(bx, tx)` (in a rank block) has already completed `rankBarArrive`. -/
private def rankArrivedPC : K22PC → Bool
  | .rankTokStore _ _ | .rankShStore _ | .rankBarArrive => Bool.false
  | _ => Bool.true

/-- Whether thread `(bx, tx)` (in a rank block) has already completed `rankBarWait`. -/
private def rankWaitedPC : K22PC → Bool
  | .rankTokStore _ _ | .rankShStore _ | .rankBarArrive | .rankBarWait => Bool.false
  | _ => Bool.true

private def cursorPred (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (bx tx : Nat)
    (P : K22PC → Prop) (cur : Option (Cursor K22PC)) : Prop :=
  match cur with
  | none => True
  | some (.ready pc) => P pc
  | some (.waiting h t k) =>
      ∀ pc, ValidPC L cfg bx tx pc → k22Next L rank cfg bx tx pc = .emitGroup h t k → P pc

private theorem validPC_start (L : LayoutParams) (cfg : K22BarrierCfg) {bx tx : Nat}
    (hbx : bx < L.numSMs) :
    ValidPC L cfg bx tx (k22StartPC L bx tx) := by
  unfold k22StartPC
  split_ifs with h1 h2
  · exact ⟨h1, L.expertCount_pos h1⟩
  · have hge : L.smBegin ≤ bx := Nat.le_of_not_lt h1
    exact ⟨hge, hbx, h2, L.rankCount_pos hge hbx⟩
  · have hge : L.smBegin ≤ bx := Nat.le_of_not_lt h1
    exact ⟨hge, hbx, L.rankCount_pos hge hbx⟩

private theorem k22Next_valid_cont (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc)
    {h t k} (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) (vs : List (Option MemCell)) :
    ValidPC L cfg bx tx (k vs) := by
  cases pc with
  | expStore col =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    dsimp only
    split_ifs with h1 h2 h3
    · exact ⟨hV.1, h1⟩
    · exact ⟨hV.1, h2⟩
    · exact ⟨hV.1, h3, L.hThreads⟩
    · trivial
  | expBarArrive =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    exact hV
  | expBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    dsimp only
    split_ifs with h1
    · exact ⟨hV.1, h1, L.hThreads⟩
    · trivial
  | expRedLoad i acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    dsimp only
    split_ifs with h1
    · exact ⟨hV.1, hV.2.1, h1⟩
    · exact ⟨hV.1, hV.2.1⟩
  | expGlobalStore acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    trivial
  | rankTokStore tokIdx col =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    dsimp only
    split_ifs with h1 h2
    · exact ⟨hV.1, hV.2.1, hV.2.2.1, h1⟩
    · exact ⟨hV.1, hV.2.1, h2, L.rankCount_pos hV.1 hV.2.1⟩
    · exact ⟨hV.1, hV.2.1, L.rankCount_pos hV.1 hV.2.1⟩
  | rankShStore col =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    dsimp only
    split_ifs with h1 h2 h3
    · exact ⟨hV.1, hV.2.1, h1⟩
    · exact ⟨hV.1, hV.2.1, h2⟩
    · exact ⟨hV.1, hV.2.1, h3, L.hThreads⟩
    · trivial
  | rankBarArrive =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    exact hV
  | rankBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    dsimp only
    split_ifs with h1
    · exact ⟨hV.1, hV.2.1, h1, L.hThreads⟩
    · trivial
  | rankRedLoad i acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    dsimp only
    split_ifs with h1
    · exact ⟨hV.1, hV.2.1, hV.2.2.1, h1⟩
    · exact ⟨hV.1, hV.2.1, hV.2.2.1⟩
  | rankGlobalStore acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    trivial
  | done =>
    simp [k22Next] at hNext

private theorem k22Next_singleton_actor (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) :
    t = [] ∧ h.actor = layoutThread rank bx tx := by
  cases pc with
  | rankTokStore tokIdx col =>
    by_cases hTok : tokIdx < (L.stridedTokens tx).length
    · simp only [k22Next, hTok, ↓reduceDIte, Next.emitGroup.injEq] at hNext
      obtain ⟨rfl, rfl, _⟩ := hNext
      exact ⟨rfl, rfl⟩
    · simp [k22Next, hTok] at hNext
  | done => simp [k22Next] at hNext
  | _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, rfl, _⟩ := hNext
    exact ⟨rfl, rfl⟩

/-! ## 10. Base Invariant & Unconditional `SoundLaunch` (All `cfg`) -/

/-- Base invariant holding on every reachable `Config K22PC` for **every** `cfg : K22BarrierCfg`
(both with and without the DL-85 barriers). Establishes `SoundLaunch` including M2
`RosterDiscipline`. -/
private structure K22BaseInv (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (s : Config K22PC) : Prop where
  pendingNil : s.pending = []
  pcRange : ∀ a, s.pc a ≠ none → ∃ bx tx, bx < L.numSMs ∧ tx < L.threads ∧ a = layoutThread rank bx tx
  validCur : ∀ bx tx, bx < L.numSMs → tx < L.threads →
    ValidCursor L rank cfg bx tx (s.pc (layoutThread rank bx tx))
  histOwners : ∀ o ∈ s.history,
    (∃ a, o = .segment a ∅ ∅) ∨
    (∃ bx tx e, bx < L.numSMs ∧ tx < L.threads ∧
      o = .issued (layoutThread rank bx tx) e ∧ e.actor = layoutThread rank bx tx)
  rosterOk : RosterDiscipline (k22Launch L rank cfg) s.trace
  expArrCount : ∀ bx tx, bx < L.smBegin → tx < L.threads →
    Trace.arrivals s.trace (layoutThread rank bx tx) (.phase (layoutCta rank bx) 0) =
      if cursorPred L rank cfg bx tx (fun pc => expArrivedPC pc = Bool.true) (s.pc (layoutThread rank bx tx))
      then (if cfg.expertBarrier then 1 else 0) else 0
  rankArrCount : ∀ bx tx, L.smBegin ≤ bx → bx < L.numSMs → tx < L.threads →
    Trace.arrivals s.trace (layoutThread rank bx tx) (.phase (layoutCta rank bx) 1) =
      if cursorPred L rank cfg bx tx (fun pc => rankArrivedPC pc = Bool.true) (s.pc (layoutThread rank bx tx))
      then (if cfg.rankBarrier then 1 else 0) else 0
  noOtherBarrierBumps : ∀ y ∈ s.trace, ∀ b, y.2.bump? = some b → b.counter.IsBarrier →
    (∃ bx tx, bx < L.smBegin ∧ tx < L.threads ∧ cfg.expertBarrier = Bool.true ∧
      y = (layoutThread rank bx tx, .bump ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩)) ∨
    (∃ bx tx, L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tx < L.threads ∧ cfg.rankBarrier = Bool.true ∧
      y = (layoutThread rank bx tx, .bump ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩))

-- Helper: `cursorPred` equivalence for `.ready` / `.waiting` / `none` when `ValidPC` uniquely fixes barrier PCs.
private theorem k22Next_expBarArrive_iff (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) :
    h.event = .bump ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩ ↔
      pc = .expBarArrive := by
  cases pc with
  | rankTokStore tokIdx col =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext; simp
  | done => simp [k22Next] at hNext
  | _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    simp

private theorem k22Next_rankBarArrive_iff (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) :
    h.event = .bump ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩ ↔
      pc = .rankBarArrive := by
  cases pc with
  | rankTokStore tokIdx col =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext; simp
  | done => simp [k22Next] at hNext
  | _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    simp

private theorem k22Next_expBarWait_iff (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) :
    h.event = .wait (.phase (layoutCta rank bx) 0) .ge (1 * L.threads) (.atomic .cta .acquire) ↔
      pc = .expBarWait := by
  cases pc with
  | rankTokStore tokIdx col =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext; simp
  | done => simp [k22Next] at hNext
  | _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    simp

private theorem k22Next_rankBarWait_iff (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) :
    h.event = .wait (.phase (layoutCta rank bx) 1) .ge (1 * L.threads) (.atomic .cta .acquire) ↔
      pc = .rankBarWait := by
  cases pc with
  | rankTokStore tokIdx col =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext; simp
  | done => simp [k22Next] at hNext
  | _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    simp

private def emissionTag (e : Emission) : Nat :=
  match e.event with
  | .access .store ⟨.shared _, "tokens_per_expert_per_thread", _⟩ .plain => 0
  | .bump ⟨.phase _ 0, .add, 1, .atomic .cta .release⟩ => 1
  | .wait (.phase _ 0) .ge _ (.atomic .cta .acquire) => 2
  | .access .load ⟨.shared _, "tokens_per_expert_per_thread", _⟩ .plain => 3
  | .access .store ⟨.global _, "num_tokens_per_expert", _⟩ .plain => 4
  | .access .store ⟨.global _, "is_token_in_rank", _⟩ .plain => 5
  | .access .store ⟨.shared _, "tokens_per_rank_per_thread", _⟩ .plain => 6
  | .bump ⟨.phase _ 1, .add, 1, .atomic .cta .release⟩ => 7
  | .wait (.phase _ 1) .ge _ (.atomic .cta .acquire) => 8
  | .access .load ⟨.shared _, "tokens_per_rank_per_thread", _⟩ .plain => 9
  | .access .store ⟨.global _, "num_tokens_per_rank", _⟩ .plain => 10
  | _ => 11

private def pcTag : K22PC → Nat
  | .expStore _ => 0
  | .expBarArrive => 1
  | .expBarWait => 2
  | .expRedLoad _ _ => 3
  | .expGlobalStore _ => 4
  | .rankTokStore _ _ => 5
  | .rankShStore _ => 6
  | .rankBarArrive => 7
  | .rankBarWait => 8
  | .rankRedLoad _ _ => 9
  | .rankGlobalStore _ => 10
  | .done => 11

private theorem emissionTag_k22Next (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) :
    emissionTag h = pcTag pc := by
  cases pc with
  | rankTokStore tokIdx col =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext; rfl
  | done => simp [k22Next] at hNext
  | _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext; rfl

-- When `pc₁` and `pc₂` both produce the same emission `h` with `ValidPC`, they have the same `pcTag`,
-- hence the same `expArrivedPC`, `rankArrivedPC`, `expWaitedPC`, and `rankWaitedPC`.
private theorem k22Next_same_emission_arrived (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc₁ pc₂ : K22PC} (hV₁ : ValidPC L cfg bx tx pc₁) (hV₂ : ValidPC L cfg bx tx pc₂)
    {h t k} (h1 : k22Next L rank cfg bx tx pc₁ = .emitGroup h t k)
    (h2 : k22Next L rank cfg bx tx pc₂ = .emitGroup h t k) :
    expArrivedPC pc₁ = expArrivedPC pc₂ ∧ rankArrivedPC pc₁ = rankArrivedPC pc₂ ∧
    expWaitedPC pc₁ = expWaitedPC pc₂ ∧ rankWaitedPC pc₁ = rankWaitedPC pc₂ := by
  have hTag : pcTag pc₁ = pcTag pc₂ :=
    (emissionTag_k22Next L rank cfg hV₁ h1).symm.trans (emissionTag_k22Next L rank cfg hV₂ h2)
  have hE : ∀ pc, expArrivedPC pc = decide (2 ≤ pcTag pc) := by intro pc; cases pc <;> rfl
  have hR : ∀ pc, rankArrivedPC pc = decide (pcTag pc ≤ 4 ∨ 8 ≤ pcTag pc) := by intro pc; cases pc <;> rfl
  have hEW : ∀ pc, expWaitedPC pc = decide (3 ≤ pcTag pc) := by intro pc; cases pc <;> rfl
  have hRW : ∀ pc, rankWaitedPC pc = decide (pcTag pc ≤ 4 ∨ 9 ≤ pcTag pc) := by intro pc; cases pc <;> rfl
  rw [hE, hE, hR, hR, hEW, hEW, hRW, hRW, hTag]
  exact ⟨rfl, rfl, rfl, rfl⟩

private theorem trace_arrivals_snoc (tr : Trace) (y : Agent × Event) (who : Agent) (c : Counter) :
    Trace.arrivals (tr ++ [y]) who c = Trace.arrivals tr who c +
      if y.1 = who ∧ y.2.bump?.map Bump.counter = some c then 1 else 0 := by
  simp [Trace.arrivals, List.countP_append]

private theorem rosterDiscipline_snoc_k22 {l : Launch K22PC} {tr : Trace} {y : Agent × Event}
    (hPrev : RosterDiscipline l tr)
    (hLast : ∀ c, c.IsBarrier →
      (∀ b, y.2.bump? = some b → b.counter = c →
        ∃ members m, l.roster c = some members ∧ members.Nodup ∧ l.initialCount c = 0 ∧
          y.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr y.1 c = 0 ∨
            ∃ m', (y.1, .wait c .ge (Trace.arrivals tr y.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, y.2 = .wait c cmp n m → l.roster c = some members →
        y.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr y.1 c ∧
          n = Trace.arrivals tr y.1 c * members.length) :
    RosterDiscipline l (tr ++ [y]) := by
  intro pre x post heq c hbar
  rcases List.eq_nil_or_concat post with rfl | ⟨post', w, rfl⟩
  · have hlen : pre.length = tr.length := by
      have := congrArg List.length heq; simp at this; omega
    have hpre : pre = tr := by
      have := congrArg (List.take tr.length) heq
      simp [hlen] at this
      exact this.symm
    subst hpre
    have hx : x = y := by simpa using heq.symm
    subst hx
    exact hLast c hbar
  · have heq' : tr ++ [y] = (pre ++ x :: post') ++ [w] := by simpa using heq
    have h1 : tr = pre ++ x :: post' := (List.append_inj' heq' rfl).1
    exact hPrev pre x post' h1 c hbar

private theorem k22BaseInv_init (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (σ₀ : DistState) :
    K22BaseInv L rank cfg ((k22Launch L rank cfg).initial σ₀) where
  pendingNil := rfl
  pcRange a hne := by
    cases hs : (k22Launch L rank cfg).start a with
    | none => simp [Launch.initial, hs] at hne
    | some pc =>
      obtain ⟨bx, tx, hbx, htx, rfl, _⟩ := (k22Launch_start_some_iff L rank cfg a pc).mp hs
      exact ⟨bx, tx, hbx, htx, rfl⟩
  validCur bx tx hbx htx := by
    simp only [Launch.initial, k22Launch_start_thread L rank cfg hbx htx, Option.map_some, ValidCursor]
    exact validPC_start L cfg hbx
  histOwners _ ho := by simp [Launch.initial] at ho
  rosterOk := RosterDiscipline.of_quiet (by simp [Launch.initial, Machine.trace])
  expArrCount bx tx hbx htx := by
    have hlt : bx < L.numSMs := Nat.lt_of_lt_of_le hbx (Nat.le_add_right _ _)
    simp [Launch.initial, Machine.trace, Trace.arrivals,
      k22Launch_start_thread L rank cfg hlt htx, cursorPred, k22StartPC, hbx, expArrivedPC]
  rankArrCount bx tx hbx1 hbx2 htx := by
    have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hbx1
    simp only [Launch.initial, Machine.trace, List.filterMap_nil, Trace.arrivals, List.countP_nil,
      k22Launch_start_thread L rank cfg hbx2 htx, Option.map_some, cursorPred, k22StartPC]
    split_ifs <;> simp [rankArrivedPC] at *
  noOtherBarrierBumps _ hy := by simp [Launch.initial, Machine.trace] at hy

private theorem k22BaseInv_step (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {s u : Config K22PC} {ch : Choice} (hInv : K22BaseInv L rank cfg s)
    (hStep : step (k22Launch L rank cfg) s ch u) :
    K22BaseInv L rank cfg u := by
  cases hStep with
  | deliver outstanding => simp [hInv.pendingNil] at outstanding
  | @segment a pc seg mem atPC code owner access success =>
    have hne : s.pc a ≠ none := by rw [atPC]; simp
    obtain ⟨bx, tx, hbx, htx, rfl⟩ := hInv.pcRange a hne
    have hV : ValidPC L cfg bx tx pc := by
      have hv := hInv.validCur bx tx hbx htx
      rw [atPC] at hv; exact hv
    have hSeg : seg = k22EmptySeg (layoutThread rank bx tx) := code
    have hTrEq : (s.history ++ [Occurrence.segment (layoutThread rank bx tx) (seg.reads s.mem) (seg.writes s.mem)]).filterMap
        Occurrence.event? = s.trace := by
      simp [Machine.trace, Occurrence.event?]
    refine ⟨hInv.pendingNil, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro b hb
      by_cases hba : b = layoutThread rank bx tx
      · subst hba; exact ⟨bx, tx, hbx, htx, rfl⟩
      · dsimp only at hb; simp only [Function.update_of_ne hba] at hb
        exact hInv.pcRange b hb
    · intro bx' tx' hbx' htx'
      by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
      · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
        simp only [Function.update_self, k22Launch_program_next L rank cfg hbx htx]
        cases hn : k22Next L rank cfg bx tx pc with
        | finish => simp [Next.cursor, ValidCursor]
        | emitGroup h t k =>
          simp only [Next.cursor, ValidCursor]
          exact ⟨pc, hV, hn⟩
      · simp only [Function.update_of_ne hEq]
        exact hInv.validCur bx' tx' hbx' htx'
    · intro o ho
      simp only [List.mem_append, List.mem_singleton] at ho
      rcases ho with ho | rfl
      · exact hInv.histOwners o ho
      · exact Or.inl ⟨layoutThread rank bx tx, by rw [hSeg]; rfl⟩
    · simpa [Machine.trace, hTrEq] using hInv.rosterOk
    · intro bx' tx' hbx' htx'
      have hTr : (Machine.mk mem
          (s.history ++ [Occurrence.segment (layoutThread rank bx tx) (seg.reads s.mem) (seg.writes s.mem)])
          s.pending).trace = s.trace := hTrEq
      dsimp only
      change Trace.arrivals (Machine.mk mem
          (s.history ++ [Occurrence.segment (layoutThread rank bx tx) (seg.reads s.mem) (seg.writes s.mem)])
          s.pending).trace _ _ = _
      rw [hTr]
      by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
      · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
        have hOld := hInv.expArrCount bx tx hbx' htx'
        rw [atPC] at hOld
        simp only [cursorPred] at hOld
        rw [hOld]
        simp only [Function.update_self, k22Launch_program_next L rank cfg hbx htx]
        cases hn : k22Next L rank cfg bx tx pc with
        | finish =>
          have hDone : pc = .done := by
            cases pc with
            | done => rfl
            | rankTokStore tokIdx col => simp [k22Next, hV.2.2.1] at hn
            | _ => simp [k22Next] at hn
          subst hDone; simp [Next.cursor, cursorPred, expArrivedPC]
        | emitGroup h t k =>
          simp only [Next.cursor, cursorPred]
          have hIff : (∀ pc', ValidPC L cfg bx tx pc' → k22Next L rank cfg bx tx pc' = .emitGroup h t k →
              expArrivedPC pc' = Bool.true) ↔ expArrivedPC pc = Bool.true := by
            constructor
            · intro hf; exact hf pc hV hn
            · intro hp pc' hV' hn'
              have hsame := (k22Next_same_emission_arrived L rank cfg hV hV' hn hn').1
              rw [← hsame]; exact hp
          simp [hIff]
      · simp only [Function.update_of_ne hEq]
        exact hInv.expArrCount bx' tx' hbx' htx'
    · intro bx' tx' hbx1' hbx2' htx'
      have hTr : (Machine.mk mem
          (s.history ++ [Occurrence.segment (layoutThread rank bx tx) (seg.reads s.mem) (seg.writes s.mem)])
          s.pending).trace = s.trace := hTrEq
      dsimp only
      change Trace.arrivals (Machine.mk mem
          (s.history ++ [Occurrence.segment (layoutThread rank bx tx) (seg.reads s.mem) (seg.writes s.mem)])
          s.pending).trace _ _ = _
      rw [hTr]
      by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
      · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
        have hOld := hInv.rankArrCount bx tx hbx1' hbx2' htx'
        rw [atPC] at hOld
        simp only [cursorPred] at hOld
        rw [hOld]
        simp only [Function.update_self, k22Launch_program_next L rank cfg hbx htx]
        cases hn : k22Next L rank cfg bx tx pc with
        | finish =>
          have hDone : pc = .done := by
            cases pc with
            | done => rfl
            | rankTokStore tokIdx col => simp [k22Next, hV.2.2.1] at hn
            | _ => simp [k22Next] at hn
          subst hDone; simp [Next.cursor, cursorPred, rankArrivedPC]
        | emitGroup h t k =>
          simp only [Next.cursor, cursorPred]
          have hIff : (∀ pc', ValidPC L cfg bx tx pc' → k22Next L rank cfg bx tx pc' = .emitGroup h t k →
              rankArrivedPC pc' = Bool.true) ↔ rankArrivedPC pc = Bool.true := by
            constructor
            · intro hf; exact hf pc hV hn
            · intro hp pc' hV' hn'
              have hsame := (k22Next_same_emission_arrived L rank cfg hV hV' hn hn').2.1
              rw [← hsame]; exact hp
          simp [hIff]
      · simp only [Function.update_of_ne hEq]
        exact hInv.rankArrCount bx' tx' hbx1' hbx2' htx'
    · intro y hy
      change y ∈ (Machine.mk mem
          (s.history ++ [Occurrence.segment (layoutThread rank bx tx) (seg.reads s.mem) (seg.writes s.mem)])
          s.pending).trace at hy
      rw [show (Machine.mk mem
          (s.history ++ [Occurrence.segment (layoutThread rank bx tx) (seg.reads s.mem) (seg.writes s.mem)])
          s.pending).trace = s.trace from hTrEq] at hy
      exact hInv.noOtherBarrierBumps y hy
  | @fire a h t k final values atPC owned events =>
    have hne : s.pc a ≠ none := by rw [atPC]; simp
    obtain ⟨bx, tx, hbx, htx, rfl⟩ := hInv.pcRange a hne
    have hCur := hInv.validCur bx tx hbx htx
    rw [atPC] at hCur
    obtain ⟨pc, hV, hNext⟩ := hCur
    obtain ⟨rfl, hActor⟩ := k22Next_singleton_actor L rank cfg hNext
    cases events with
    | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
      cases rest with
      | nil =>
        have hPend : pending = [] := by
          cases fire with
          | initiate =>
            cases pc with
            | rankTokStore tokIdx col => simp [k22Next, hV.2.2.1] at hNext
            | done => simp [k22Next] at hNext
            | _ => simp [k22Next] at hNext
          | _ => exact hInv.pendingNil
        have hTrace : (Machine.mk mem (s.history ++ [.issued (layoutThread rank bx tx) h]) pending).trace =
            s.trace ++ [(h.actor, h.event)] := by
          simp [Machine.trace, Occurrence.event?]
        have hContV : ValidPC L cfg bx tx (k [v]) := k22Next_valid_cont L rank cfg hV hNext [v]
        refine ⟨hPend, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro b hb
          by_cases hba : b = layoutThread rank bx tx
          · subst hba; exact ⟨bx, tx, hbx, htx, rfl⟩
          · simp only [Function.update_of_ne hba] at hb
            exact hInv.pcRange b hb
        · intro bx' tx' hbx' htx'
          by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
          · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
            simp only [Function.update_self, ValidCursor]
            exact hContV
          · simp only [Function.update_of_ne hEq]
            exact hInv.validCur bx' tx' hbx' htx'
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hInv.histOwners o ho
          · exact Or.inr ⟨bx, tx, h, hbx, htx, rfl, hActor⟩
        · rw [hTrace]
          apply rosterDiscipline_snoc_k22 hInv.rosterOk
          intro c hbar
          cases pc with
          | expBarArrive =>
            simp only [k22Next, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            refine ⟨?_, (fun _ _ _ _ hw => by cases hw)⟩
            intro b hb hbc
            simp only [Event.bump?, Option.some.injEq] at hb
            subst hb; subst hbc
            have hArr := hInv.expArrCount bx tx hV.1 htx
            have hNotArr : ¬ cursorPred L rank cfg bx tx (fun pc => expArrivedPC pc = Bool.true)
                (s.pc (layoutThread rank bx tx)) := by
              rw [atPC]
              intro hp
              have := hp .expBarArrive hV (by simp [k22Next])
              simp [expArrivedPC] at this
            simp only [hNotArr, ↓reduceIte] at hArr
            refine ⟨ctaRoster L rank bx, .atomic .cta .release, ?_, ctaRoster_nodup L rank bx,
              rfl, (mem_ctaRoster_iff L rank bx _).mpr ⟨⟨tx, htx⟩, rfl⟩, rfl, Or.inl hArr⟩
            simp [k22Launch, layoutCta, hV.1]
          | expBarWait =>
            simp only [k22Next, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            refine ⟨(fun _ hb => by cases hb), ?_⟩
            intro cmp n m members hw hros
            simp only [Event.wait.injEq] at hw
            obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
            simp only [k22Launch, layoutCta, hV.1, true_and, ↓reduceIte, Option.some.injEq] at hros
            subst hros
            have hArr := hInv.expArrCount bx tx hV.1 htx
            have hIsArr : cursorPred L rank cfg bx tx (fun pc => expArrivedPC pc = Bool.true)
                (s.pc (layoutThread rank bx tx)) := by
              rw [atPC]
              intro pc' hV' hn'
              have hsame := (k22Next_same_emission_arrived L rank cfg hV hV' (by simp [k22Next]) hn').1
              rw [← hsame]; rfl
            simp [hIsArr, hV.2] at hArr
            refine ⟨(mem_ctaRoster_iff L rank bx _).mpr ⟨⟨tx, htx⟩, rfl⟩, rfl, by rw [hArr]; decide, ?_⟩
            rw [hArr, ctaRoster_length]
          | rankBarArrive =>
            simp only [k22Next, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            refine ⟨?_, (fun _ _ _ _ hw => by cases hw)⟩
            intro b hb hbc
            simp only [Event.bump?, Option.some.injEq] at hb
            subst hb; subst hbc
            have hArr := hInv.rankArrCount bx tx hV.1 hV.2.1 htx
            have hNotArr : ¬ cursorPred L rank cfg bx tx (fun pc => rankArrivedPC pc = Bool.true)
                (s.pc (layoutThread rank bx tx)) := by
              rw [atPC]
              intro hp
              have := hp .rankBarArrive hV (by simp [k22Next])
              simp [rankArrivedPC] at this
            simp only [hNotArr, ↓reduceIte] at hArr
            refine ⟨ctaRoster L rank bx, .atomic .cta .release, ?_, ctaRoster_nodup L rank bx,
              rfl, (mem_ctaRoster_iff L rank bx _).mpr ⟨⟨tx, htx⟩, rfl⟩, rfl, Or.inl hArr⟩
            simp [k22Launch, layoutCta, hV.1, hV.2.1]
          | rankBarWait =>
            simp only [k22Next, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            refine ⟨(fun _ hb => by cases hb), ?_⟩
            intro cmp n m members hw hros
            simp only [Event.wait.injEq] at hw
            obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
            simp only [k22Launch, layoutCta, hV.1, hV.2.1, and_self, ↓reduceIte, Option.some.injEq] at hros
            subst hros
            have hArr := hInv.rankArrCount bx tx hV.1 hV.2.1 htx
            have hIsArr : cursorPred L rank cfg bx tx (fun pc => rankArrivedPC pc = Bool.true)
                (s.pc (layoutThread rank bx tx)) := by
              rw [atPC]
              intro pc' hV' hn'
              have hsame := (k22Next_same_emission_arrived L rank cfg hV hV' (by simp [k22Next]) hn').2.1
              rw [← hsame]; rfl
            simp [hIsArr, hV.2.2] at hArr
            refine ⟨(mem_ctaRoster_iff L rank bx _).mpr ⟨⟨tx, htx⟩, rfl⟩, rfl, by rw [hArr]; decide, ?_⟩
            rw [hArr, ctaRoster_length]
          | rankTokStore tokIdx col =>
            simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            exact ⟨(fun _ hb => by cases hb), (fun _ _ _ _ hw => by cases hw)⟩
          | done => simp [k22Next] at hNext
          | expStore _ | expRedLoad _ _ | expGlobalStore _ | rankShStore _ | rankRedLoad _ _ | rankGlobalStore _ =>
            simp only [k22Next, Next.emitGroup.injEq] at hNext
            obtain ⟨rfl, _, rfl⟩ := hNext
            exact ⟨(fun _ hb => by cases hb), (fun _ _ _ _ hw => by cases hw)⟩
        · -- `expArrCount`
          intro bx' tx' hbx' htx'
          rw [hTrace, trace_arrivals_snoc]
          by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
          · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
            have hOld := hInv.expArrCount bx tx hbx' htx'
            have hWaitExp : cursorPred L rank cfg bx tx (fun pc => expArrivedPC pc = Bool.true)
                (some (.waiting h [] k)) ↔ expArrivedPC pc = Bool.true :=
              ⟨fun hp => hp pc hV hNext, fun hp pc' hV' hn' => by
                dsimp only; rw [← (k22Next_same_emission_arrived L rank cfg hV hV' hNext hn').1]; exact hp⟩
            rw [atPC, hWaitExp] at hOld
            rw [hOld]
            simp only [Function.update_self, cursorPred, hActor]
            cases pc with
            | expStore col =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp only [expArrivedPC, reduceCtorEq, ↓reduceIte, Event.bump?, Option.map_none,
                and_false, Nat.add_zero]
              by_cases hbar : cfg.expertBarrier = Bool.true
              · simp [hbar]; split_ifs <;> rfl
              · simp [hbar]
            | expBarArrive =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp [expArrivedPC, Event.bump?, hV.2]
            | expBarWait =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp only [expArrivedPC, ↓reduceIte, Event.bump?, Option.map_none, reduceCtorEq,
                and_false, Nat.add_zero]
              by_cases hbar : cfg.expertBarrier = Bool.true
              · simp [hbar]; split_ifs <;> rfl
              · simp [hbar]
            | expRedLoad i acc =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp only [expArrivedPC, ↓reduceIte, Event.bump?, Option.map_none, reduceCtorEq,
                and_false, Nat.add_zero]
              by_cases hbar : cfg.expertBarrier = Bool.true
              · simp [hbar]; split_ifs <;> rfl
              · simp [hbar]
            | expGlobalStore acc =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp [expArrivedPC, Event.bump?]
            | rankTokStore _ _ | rankShStore _ | rankBarArrive | rankBarWait | rankRedLoad _ _ | rankGlobalStore _ =>
              have := hV.1; omega
            | done => simp [k22Next] at hNext
          · simp only [Function.update_of_ne hEq, hActor, Ne.symm hEq, false_and, ↓reduceIte, Nat.add_zero]
            exact hInv.expArrCount bx' tx' hbx' htx'
        · -- `rankArrCount`
          intro bx' tx' hbx1' hbx2' htx'
          rw [hTrace, trace_arrivals_snoc]
          by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
          · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
            have hOld := hInv.rankArrCount bx tx hbx1' hbx2' htx'
            have hWaitRank : cursorPred L rank cfg bx tx (fun pc => rankArrivedPC pc = Bool.true)
                (some (.waiting h [] k)) ↔ rankArrivedPC pc = Bool.true :=
              ⟨fun hp => hp pc hV hNext, fun hp pc' hV' hn' => by
                dsimp only; rw [← (k22Next_same_emission_arrived L rank cfg hV hV' hNext hn').2.1]; exact hp⟩
            rw [atPC, hWaitRank] at hOld
            rw [hOld]
            simp only [Function.update_self, cursorPred, hActor]
            cases pc with
            | rankTokStore tokIdx col =>
              simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp only [rankArrivedPC, reduceCtorEq, ↓reduceIte, Event.bump?, Option.map_none,
                and_false, Nat.add_zero]
              by_cases hbar : cfg.rankBarrier = Bool.true
              · simp [hbar]; split_ifs <;> rfl
              · simp [hbar]
            | rankShStore col =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp only [rankArrivedPC, reduceCtorEq, ↓reduceIte, Event.bump?, Option.map_none,
                and_false, Nat.add_zero]
              by_cases hbar : cfg.rankBarrier = Bool.true
              · simp [hbar]; split_ifs <;> rfl
              · simp [hbar]
            | rankBarArrive =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp [rankArrivedPC, Event.bump?, hV.2.2]
            | rankBarWait =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp only [rankArrivedPC, ↓reduceIte, Event.bump?, Option.map_none, reduceCtorEq,
                and_false, Nat.add_zero]
              by_cases hbar : cfg.rankBarrier = Bool.true
              · simp [hbar]; split_ifs <;> rfl
              · simp [hbar]
            | rankRedLoad i acc =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp only [rankArrivedPC, ↓reduceIte, Event.bump?, Option.map_none, reduceCtorEq,
                and_false, Nat.add_zero]
              by_cases hbar : cfg.rankBarrier = Bool.true
              · simp [hbar]; split_ifs <;> rfl
              · simp [hbar]
            | rankGlobalStore acc =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, rfl⟩ := hNext
              simp [rankArrivedPC, Event.bump?]
            | expStore _ | expBarArrive | expBarWait | expRedLoad _ _ | expGlobalStore _ =>
              have := hV.1; omega
            | done => simp [k22Next] at hNext
          · simp only [Function.update_of_ne hEq, hActor, Ne.symm hEq, false_and, ↓reduceIte, Nat.add_zero]
            exact hInv.rankArrCount bx' tx' hbx1' hbx2' htx'
        · -- `noOtherBarrierBumps`
          intro y hy b hb hbar
          rw [hTrace] at hy
          simp only [List.mem_append, List.mem_singleton] at hy
          rcases hy with hy | rfl
          · exact hInv.noOtherBarrierBumps y hy b hb hbar
          · cases pc with
            | expBarArrive =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, _⟩ := hNext
              exact Or.inl ⟨bx, tx, hV.1, htx, hV.2, rfl⟩
            | rankBarArrive =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, _⟩ := hNext
              exact Or.inr ⟨bx, tx, hV.1, hV.2.1, htx, hV.2.2, rfl⟩
            | rankTokStore tokIdx col =>
              simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, _⟩ := hNext; cases hb
            | done => simp [k22Next] at hNext
            | expStore _ | expBarWait | expRedLoad _ _ | expGlobalStore _ | rankShStore _ | rankBarWait | rankRedLoad _ _ | rankGlobalStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, _⟩ := hNext; cases hb

private theorem k22BaseInv_run (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {σ₀ : DistState} {sched : Schedule} {f : Config K22PC}
    (hRun : Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched f) :
    K22BaseInv L rank cfg f := by
  have go : ∀ {s u : Config K22PC} {cs}, Run (k22Launch L rank cfg) s cs u →
      K22BaseInv L rank cfg s → K22BaseInv L rank cfg u := by
    intro s u cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (k22BaseInv_step L rank cfg inv first)
  exact go hRun (k22BaseInv_init L rank cfg σ₀)

/-- **Parametric K22 `SoundLaunch`:** holds unconditionally for ALL symbolic `L`, `rank`, and
barrier configurations `cfg` (including negative controls without DL-85 barriers). -/
theorem k22_soundLaunch (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) :
    SoundLaunch (k22Launch L rank cfg) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := k22EmptySeg_sound a
  pidLength a c hSome hCta := by
    cases hs : (k22Launch L rank cfg).start a with
    | none => simp [hs] at hSome
    | some pc =>
      obtain ⟨bx, tx, _, _, rfl, _⟩ := (k22Launch_start_some_iff L rank cfg a pc).mp hs
      simp only [layoutThread, layoutCta, Agent.cta?, Option.some.injEq] at hCta
      subst hCta; rfl
  groups a pc σ h t k hNext := by
    cases a with
    | thread c g tx =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => simp [k22Launch] at hNext
        | cons bx rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              simp only [k22Launch] at hNext
              split_ifs at hNext with cond
              · obtain ⟨hr, _, _⟩ := cond
                obtain ⟨rfl, hAct⟩ := k22Next_singleton_actor L rank cfg hNext
                refine ⟨Or.inl rfl, ?_⟩
                intro x hx
                simp only [List.mem_singleton] at hx
                subst hx; rw [hAct, hr]; rfl
            | succ _ => simp [k22Launch] at hNext
          | cons _ _ => simp [k22Launch] at hNext
    | _ => simp [k22Launch] at hNext
  nestedPath σ sched f hRun x hx y hy a hpx hpy := by
    have hInv := k22BaseInv_run L rank cfg hRun
    have hOwn : ∀ o ∈ f.history, o.program? = some a → o.owner = a := by
      intro o ho hp
      rcases hInv.histOwners o ho with ⟨b, rfl⟩ | ⟨bx, tx, e, _, _, rfl, hAct⟩
      · simp only [Occurrence.program?, Option.some.injEq] at hp
        subst hp; rfl
      · simp only [Occurrence.program?, Option.some.injEq] at hp
        subst hp; exact hAct
    rw [hOwn x hx hpx, hOwn y hy hpy]
    cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]
  uniqueThreadPath σ sched f hRun x hx y hy c g t hox hoy a b hpx hpy := by
    have hInv := k22BaseInv_run L rank cfg hRun
    have hOwn : ∀ o ∈ f.history, ∀ u, o.program? = some u → o.owner = u := by
      intro o ho u hp
      rcases hInv.histOwners o ho with ⟨b', rfl⟩ | ⟨bx, tx, e, _, _, rfl, hAct⟩
      · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp; rfl
      · simp only [Occurrence.program?, Option.some.injEq] at hp; subst hp; exact hAct
    have ha := hOwn x hx a hpx
    have hb := hOwn y hy b hpy
    rw [← ha, ← hb, hox, hoy]
  rosters σ sched f hRun := (k22BaseInv_run L rank cfg hRun).rosterOk

/-! ## 11. Synchronized Inductive Invariant (Under `DL85CompilerBarrier cfg`) -/

private theorem roundEdge_append {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hRE : RoundEdge l h p i j) (extra : List Occurrence) :
    RoundEdge l (h ++ extra) p i j := by
  obtain ⟨c, a, b, m, m', members, k, hKind, hRos, hNodup, ha, hb, hInit, hk, hij,
    hi, hj, hOnly, ⟨hArrI, hArrJ⟩, hPairs⟩ := hRE
  have hjLt : j < h.length := by
    by_contra hge
    have : h[j]? = none := List.getElem?_eq_none (Nat.le_of_not_lt hge)
    simp [this] at hj
  have hiLt : i < h.length := Nat.lt_trans hij hjLt
  have hTakeJ : (h ++ extra).take j = h.take j := List.take_append_of_le_length (Nat.le_of_lt hjLt)
  have hTakeI : (h ++ extra).take (i + 1) = h.take (i + 1) :=
    List.take_append_of_le_length (Nat.succ_le_of_lt hiLt)
  refine ⟨c, a, b, m, m', members, k, hKind, hRos, hNodup, ha, hb, hInit, hk, hij, ?_, ?_, ?_, ?_, hPairs⟩
  · rwa [List.getElem?_append_left hiLt]
  · rwa [List.getElem?_append_left hjLt]
  · rwa [hTakeJ]
  · dsimp only; rw [hTakeI, hTakeJ]; exact ⟨hArrI, hArrJ⟩

private theorem roundEdge_hb {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (hRE : RoundEdge l h p i j) : HB l h p i j := by
  have ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, hij, hi, hj, _⟩ := hRE
  obtain ⟨x, hx, _⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y, hy, _⟩ := Option.bind_eq_some_iff.mp hj
  exact .single ⟨x, y, hx, hy, hij, Or.inr (Or.inl hRE)⟩

private theorem po_hb {l : Launch P} {h : History} {p : Addr} {i j : Nat} {x y : Occurrence}
    {a : Agent} (hij : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hij, Or.inl ⟨a, hpx, hpy⟩⟩

-- Helper: `Counter.value` on `.phase (layoutCta rank bx) tag` equals sum of thread arrivals.
private theorem counterValue_phase_eq_sum (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {s : Config K22PC} (hBase : K22BaseInv L rank cfg s)
    {bx tag : Nat}
    (hTag : (tag = 0 ∧ bx < L.smBegin) ∨ (tag = 1 ∧ L.smBegin ≤ bx ∧ bx < L.numSMs)) :
    Counter.value (k22Launch L rank cfg).initialCount s.trace (.phase (layoutCta rank bx) tag) =
      ∑ tx : Fin L.threads,
        Trace.arrivals s.trace (layoutThread rank bx tx.val) (.phase (layoutCta rank bx) tag) := by
  have hAux : ∀ tr : Trace,
      (∀ y ∈ tr, ∀ b, y.2.bump? = some b → b.counter = .phase (layoutCta rank bx) tag →
        (∃ tx : Fin L.threads, y.1 = layoutThread rank bx tx.val) ∧ b.op = .add ∧ b.amount = 1) →
      Counter.value (k22Launch L rank cfg).initialCount tr (.phase (layoutCta rank bx) tag) =
        ∑ tx : Fin L.threads,
          Trace.arrivals tr (layoutThread rank bx tx.val) (.phase (layoutCta rank bx) tag) := by
    intro tr hTr
    induction tr using List.reverseRecOn with
    | nil =>
      simp [Counter.value, Launch.initialCount, k22Launch, Trace.arrivals]
    | append_singleton tr y ih =>
      have hPrev : ∀ z ∈ tr, ∀ b, z.2.bump? = some b → b.counter = .phase (layoutCta rank bx) tag →
          (∃ tx : Fin L.threads, z.1 = layoutThread rank bx tx.val) ∧ b.op = .add ∧ b.amount = 1 :=
        fun z hz => hTr z (List.mem_append_left _ hz)
      have hIH := ih hPrev
      have hStepVal :
          Counter.value (k22Launch L rank cfg).initialCount (tr ++ [y]) (.phase (layoutCta rank bx) tag) =
          Counter.value (k22Launch L rank cfg).initialCount tr (.phase (layoutCta rank bx) tag) +
            match y.2.bump? with
            | some b => if b.counter = .phase (layoutCta rank bx) tag then 1 else 0
            | none => 0 := by
        simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil]
        cases hb : y.2.bump? with
        | none => simp
        | some b =>
          by_cases hc : b.counter = .phase (layoutCta rank bx) tag
          · obtain ⟨_, hop, hamt⟩ := hTr y (by simp) b hb hc
            simp [hc, hop, hamt, SignalOp.apply]
          · simp [hc]
      rw [hStepVal, hIH]
      have hSumSnoc :
          (∑ tx : Fin L.threads,
            Trace.arrivals (tr ++ [y]) (layoutThread rank bx tx.val) (.phase (layoutCta rank bx) tag)) =
          (∑ tx : Fin L.threads,
            Trace.arrivals tr (layoutThread rank bx tx.val) (.phase (layoutCta rank bx) tag)) +
          ∑ tx : Fin L.threads,
            if y.1 = layoutThread rank bx tx.val ∧
               y.2.bump?.map Bump.counter = some (.phase (layoutCta rank bx) tag)
            then 1 else 0 := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun tx _ => trace_arrivals_snoc tr y _ _
      rw [hSumSnoc]
      congr 1
      cases hb : y.2.bump? with
      | none => simp
      | some b =>
        by_cases hc : b.counter = .phase (layoutCta rank bx) tag
        · obtain ⟨⟨tx₀, htx₀⟩, _, _⟩ := hTr y (by simp) b hb hc
          simp only [hc, ↓reduceIte, Option.map_some, htx₀]
          symm
          rw [Finset.sum_eq_single tx₀]
          · simp
          · intro tx _ hne
            have : layoutThread rank bx tx₀.val ≠ layoutThread rank bx tx.val := fun heq =>
              hne (Fin.ext (layoutThread_inj heq).2.2.symm)
            simp [this]
          · intro hnot; exact absurd (Finset.mem_univ tx₀) hnot
        · simp [hc]
  apply hAux s.trace
  intro y hy b hb hc
  have hbar : b.counter.IsBarrier := by rw [hc]; trivial
  rcases hBase.noOtherBarrierBumps y hy b hb hbar with
    ⟨bx', tx', hbx', htx', _, rfl⟩ | ⟨bx', tx', hbx1', hbx2', htx', _, rfl⟩
  · simp only [Event.bump?, Option.some.injEq] at hb
    subst hb
    simp only [Counter.phase.injEq, layoutCta, Cta.mk.injEq, List.cons.injEq, and_true] at hc
    obtain ⟨⟨_, rfl⟩, rfl⟩ := hc
    exact ⟨⟨⟨tx', htx'⟩, rfl⟩, rfl, rfl⟩
  · simp only [Event.bump?, Option.some.injEq] at hb
    subst hb
    simp only [Counter.phase.injEq, layoutCta, Cta.mk.injEq, List.cons.injEq, and_true] at hc
    obtain ⟨⟨_, rfl⟩, rfl⟩ := hc
    exact ⟨⟨⟨tx', htx'⟩, rfl⟩, rfl, rfl⟩

/-- If every indicator in `Fin n → {0, 1}` sums to `≥ n`, then every entry is `1`. -/
private theorem all_one_of_sum_ge {n : Nat} {f : Fin n → Nat}
    (hle : ∀ i, f i ≤ 1) (hge : n ≤ ∑ i : Fin n, f i) :
    ∀ i : Fin n, f i = 1 := by
  intro i
  by_contra hne
  have hi0 : f i = 0 := by have := hle i; omega
  have hsum : ∑ j : Fin n, f j ≤ ∑ j : Fin n, if j = i then 0 else 1 := by
    apply Finset.sum_le_sum
    intro j _
    by_cases hji : j = i
    · subst hji; simp [hi0]
    · simp [hji, hle j]
  have hcard : (∑ j : Fin n, if j = i then (0 : Nat) else 1) = n - 1 := by
    have hsplit := Finset.add_sum_erase (s := (Finset.univ : Finset (Fin n)))
      (f := fun j => if j = i then (0 : Nat) else 1) (Finset.mem_univ i)
    simp only [↓reduceIte, Nat.zero_add] at hsplit
    rw [← hsplit]
    have hconst : ∑ j ∈ Finset.univ.erase i, (if j = i then (0 : Nat) else 1) =
        ∑ _j ∈ Finset.univ.erase i, (1 : Nat) := by
      refine Finset.sum_congr rfl fun j hj => ?_
      simp [Finset.ne_of_mem_erase hj]
    rw [hconst, Finset.sum_const, smul_eq_mul, mul_one, Finset.card_erase_of_mem (Finset.mem_univ i),
      Finset.card_fin]
  have hpos : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le i.val) i.isLt
  omega

-- Per-PC predicates tracking exact progress of each thread.
private def expStoreDonePC (col : Nat) : K22PC → Prop
  | .expStore c => col < c
  | _ => True

private def expGlobalDonePC : K22PC → Prop
  | .done => True
  | _ => False

private def expAccValidPC (L : LayoutParams) (bx tx : Nat) : K22PC → Prop
  | .expRedLoad i acc => acc = ∑ j ∈ Finset.range i, L.threadExpertCount bx j tx
  | .expGlobalStore acc => acc = ∑ j ∈ Finset.range L.threads, L.threadExpertCount bx j tx
  | _ => True

private def rankTokDonePC (tokIdx col : Nat) : K22PC → Prop
  | .rankTokStore ti c => tokIdx < ti ∨ (tokIdx = ti ∧ col < c)
  | _ => True

private def rankShDonePC (col : Nat) : K22PC → Prop
  | .rankTokStore _ _ => False
  | .rankShStore c => col < c
  | _ => True

private def rankGlobalDonePC : K22PC → Prop
  | .done => True
  | _ => False

private def rankAccValidPC (L : LayoutParams) (bx tx : Nat) : K22PC → Prop
  | .rankRedLoad i acc => acc = ∑ j ∈ Finset.range i, L.threadRankCount bx j tx
  | .rankGlobalStore acc => acc = ∑ j ∈ Finset.range L.threads, L.threadRankCount bx j tx
  | _ => True

-- Equivalence of `k22Next` same-emission for the remaining progress predicates.
private theorem k22Next_same_emission_eq_pc (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc₁ pc₂ : K22PC} (hV₁ : ValidPC L cfg bx tx pc₁) (hV₂ : ValidPC L cfg bx tx pc₂)
    {h t k} (h1 : k22Next L rank cfg bx tx pc₁ = .emitGroup h t k)
    (h2 : k22Next L rank cfg bx tx pc₂ = .emitGroup h t k) :
    pc₁ = pc₂ := by
  have hTag : pcTag pc₁ = pcTag pc₂ :=
    (emissionTag_k22Next L rank cfg hV₁ h1).symm.trans (emissionTag_k22Next L rank cfg hV₂ h2)
  cases pc₁ <;> cases pc₂
  all_goals try (simp [pcTag] at hTag; done)
  · -- expStore
    simp only [k22Next, Next.emitGroup.injEq] at h1 h2
    have hh := h1.1.trans h2.1.symm
    simp only [Emission.mk.injEq, Event.access.injEq] at hh
    exact congrArg K22PC.expStore (shExpertAddr_inj hh.2.1.2.1).2.2.2
  · rfl
  · rfl
  · -- expRedLoad
    rename_i i₁ acc₁ i₂ acc₂
    simp only [k22Next, Next.emitGroup.injEq] at h1 h2
    have hh := h1.1.trans h2.1.symm
    simp only [Emission.mk.injEq, Event.access.injEq] at hh
    have hi : i₁ = i₂ := (shExpertAddr_inj hh.2.1.2.1).2.2.1
    subst hi
    have hkEq := congrFun (h1.2.2.trans h2.2.2.symm) [some (MemCell.of .nat 0)]
    simp only [readNatOpt_nat, Nat.add_zero] at hkEq
    split_ifs at hkEq <;> simp at hkEq <;> exact congrArg (K22PC.expRedLoad i₁) hkEq
  · -- expGlobalStore
    rename_i acc₁ acc₂
    simp only [k22Next, Next.emitGroup.injEq] at h1 h2
    have hh := h1.1.trans h2.1.symm
    simp only [Emission.mk.injEq, AccessValue.store.injEq] at hh
    have hr := congrArg (fun c => c.readAs .nat) hh.2.2
    simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq, Option.some.injEq] at hr
    exact congrArg K22PC.expGlobalStore hr
  · -- rankTokStore
    rename_i ti₁ c₁ ti₂ c₂
    simp only [k22Next, hV₁.2.2.1, hV₂.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at h1 h2
    have hh := h1.1.trans h2.1.symm
    simp only [Emission.mk.injEq, Event.access.injEq] at hh
    obtain ⟨_, hTokV, hRankV⟩ := isTokenInRankAddr_inj hh.2.1.2.1
    have htok : (L.stridedTokens tx)[ti₁]'hV₁.2.2.1 = (L.stridedTokens tx)[ti₂]'hV₂.2.2.1 :=
      Fin.ext hTokV
    have hti : ti₁ = ti₂ := (List.Nodup.getElem_inj_iff (L.stridedTokens_nodup tx)).mp htok
    have hc : c₁ = c₂ := by omega
    subst hti; subst hc; rfl
  · -- rankShStore
    simp only [k22Next, Next.emitGroup.injEq] at h1 h2
    have hh := h1.1.trans h2.1.symm
    simp only [Emission.mk.injEq, Event.access.injEq] at hh
    exact congrArg K22PC.rankShStore (shRankAddr_inj hh.2.1.2.1).2.2.2
  · rfl
  · rfl
  · -- rankRedLoad
    rename_i i₁ acc₁ i₂ acc₂
    simp only [k22Next, Next.emitGroup.injEq] at h1 h2
    have hh := h1.1.trans h2.1.symm
    simp only [Emission.mk.injEq, Event.access.injEq] at hh
    have hi : i₁ = i₂ := (shRankAddr_inj hh.2.1.2.1).2.2.1
    subst hi
    have hkEq := congrFun (h1.2.2.trans h2.2.2.symm) [some (MemCell.of .nat 0)]
    simp only [readNatOpt_nat, Nat.add_zero] at hkEq
    split_ifs at hkEq <;> simp at hkEq <;> exact congrArg (K22PC.rankRedLoad i₁) hkEq
  · -- rankGlobalStore
    rename_i acc₁ acc₂
    simp only [k22Next, Next.emitGroup.injEq] at h1 h2
    have hh := h1.1.trans h2.1.symm
    simp only [Emission.mk.injEq, AccessValue.store.injEq] at hh
    have hr := congrArg (fun c => c.readAs .nat) hh.2.2
    simp only [MemCell.readAs, MemCell.of, ↓reduceDIte, cast_eq, Option.some.injEq] at hr
    exact congrArg K22PC.rankGlobalStore hr
  · rfl

private theorem cursorPred_waiting_iff (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) (P : K22PC → Prop) :
    cursorPred L rank cfg bx tx P (some (.waiting h t k)) ↔ P pc := by
  constructor
  · intro hp; exact hp pc hV hNext
  · intro hp pc' hV' hn'
    have heq := k22Next_same_emission_eq_pc L rank cfg hV hV' hNext hn'
    subst heq; exact hp

/-- Full synchronized inductive invariant for `k22Launch L rank cfg` under `DL85CompilerBarrier cfg`.
Carries shared-memory values, `RoundEdge` barrier ordering witnesses, accumulator invariants,
output cell values, exclusive write ownership, and frame preservation. -/
private structure K22SyncInv (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (σ₀ : DistState) (s : Config K22PC) : Prop where
  base : K22BaseInv L rank cfg s
  -- 1. Expert shared-memory values
  expShVal : ∀ bx tx col, bx < L.smBegin → tx < L.threads → col < L.expertCount bx →
    cursorPred L rank cfg bx tx (expStoreDonePC col) (s.pc (layoutThread rank bx tx)) →
    s.mem.cell (shExpertAddr rank bx tx col) = .of .nat (L.threadExpertCount bx tx col)
  -- 2. Expert barrier arrival witness & pre-arrival write bound
  expArrWitness : ∀ bx tx, bx < L.smBegin → tx < L.threads →
    cursorPred L rank cfg bx tx (fun pc => expArrivedPC pc = Bool.true) (s.pc (layoutThread rank bx tx)) →
    ∃ arrIdx, arrIdx < s.history.length ∧
      (s.history[arrIdx]? >>= Occurrence.event?) =
        some (layoutThread rank bx tx,
          .bump ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩) ∧
      ((s.history.take (arrIdx + 1)).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = layoutThread rank bx tx ∧
          ae.2.bump? = some ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩)) = 1 ∧
      (∀ i x col, i < s.history.length → s.history[i]? = some x →
        x.access (shExpertAddr rank bx tx col) .store .plain → i < arrIdx)
  -- 3. Expert barrier wait witness & post-wait read bound + RoundEdge from every thread
  expWaitWitness : ∀ bx tx, bx < L.smBegin → tx < L.threads →
    cursorPred L rank cfg bx tx (fun pc => expWaitedPC pc = Bool.true) (s.pc (layoutThread rank bx tx)) →
    ∃ waitIdx, waitIdx < s.history.length ∧
      (s.history[waitIdx]? >>= Occurrence.event?) =
        some (layoutThread rank bx tx,
          .wait (.phase (layoutCta rank bx) 0) .ge (1 * L.threads) (.atomic .cta .acquire)) ∧
      (∀ tx' : Fin L.threads,
        cursorPred L rank cfg bx tx'.val (fun pc => expArrivedPC pc = Bool.true)
          (s.pc (layoutThread rank bx tx'.val)) ∧
        ∀ col, ∃ arrIdx, arrIdx < waitIdx ∧
          (s.history[arrIdx]? >>= Occurrence.event?) =
            some (layoutThread rank bx tx'.val,
              .bump ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩) ∧
          RoundEdge (k22Launch L rank cfg) s.history (shExpertAddr rank bx tx'.val col) arrIdx waitIdx ∧
          (∀ i x, i < s.history.length → s.history[i]? = some x →
            x.access (shExpertAddr rank bx tx'.val col) .store .plain → i < arrIdx)) ∧
      (∀ i x tx', i < s.history.length → s.history[i]? = some x →
        x.access (shExpertAddr rank bx tx' tx) .load .plain → waitIdx < i)
  -- 4. Before wait, no reduction loads have occurred
  expNoReadBeforeWait : ∀ bx tx, bx < L.smBegin → tx < L.threads →
    ¬ cursorPred L rank cfg bx tx (fun pc => expWaitedPC pc = Bool.true) (s.pc (layoutThread rank bx tx)) →
    ∀ i x tx', i < s.history.length → s.history[i]? = some x →
      ¬ x.access (shExpertAddr rank bx tx' tx) .load .plain
  -- 5. Expert reduction accumulator & global output
  expAcc : ∀ bx tx, bx < L.smBegin → tx < L.threads →
    cursorPred L rank cfg bx tx (expAccValidPC L bx tx) (s.pc (layoutThread rank bx tx))
  expOut : ∀ bx tx, bx < L.smBegin → (htx : tx < L.expertCount bx) →
    cursorPred L rank cfg bx tx expGlobalDonePC (s.pc (layoutThread rank bx tx)) →
    s.mem.cell (numTokensPerExpertAddr rank (L.expertBegin bx + tx)) =
      .of .nat (L.specNumTokensPerExpert ⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts htx⟩)
  -- 6. Rank `is_token_in_rank` values
  rankTokVal : ∀ bx tx tokIdx col, L.smBegin ≤ bx → bx < L.numSMs → tx < L.threads →
    (htok : tokIdx < (L.stridedTokens tx).length) → (hcol : col < L.rankCount bx) →
    cursorPred L rank cfg bx tx (rankTokDonePC tokIdx col) (s.pc (layoutThread rank bx tx)) →
    s.mem.cell (isTokenInRankAddr rank ((L.stridedTokens tx)[tokIdx]'htok).val (L.rankBegin bx + col)) =
      .of .bool (L.specIsTokenInRank ((L.stridedTokens tx)[tokIdx]'htok)
        ⟨L.rankBegin bx + col, L.rankBegin_add_lt_numRanks hcol⟩)
  -- 7. Rank shared-memory values
  rankShVal : ∀ bx tx col, L.smBegin ≤ bx → bx < L.numSMs → tx < L.threads → col < L.rankCount bx →
    cursorPred L rank cfg bx tx (rankShDonePC col) (s.pc (layoutThread rank bx tx)) →
    s.mem.cell (shRankAddr rank bx tx col) = .of .nat (L.threadRankCount bx tx col)
  -- 8. Rank barrier arrival witness & pre-arrival write bound
  rankArrWitness : ∀ bx tx, L.smBegin ≤ bx → bx < L.numSMs → tx < L.threads →
    cursorPred L rank cfg bx tx (fun pc => rankArrivedPC pc = Bool.true) (s.pc (layoutThread rank bx tx)) →
    ∃ arrIdx, arrIdx < s.history.length ∧
      (s.history[arrIdx]? >>= Occurrence.event?) =
        some (layoutThread rank bx tx,
          .bump ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩) ∧
      ((s.history.take (arrIdx + 1)).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = layoutThread rank bx tx ∧
          ae.2.bump? = some ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩)) = 1 ∧
      (∀ i x col, i < s.history.length → s.history[i]? = some x →
        x.access (shRankAddr rank bx tx col) .store .plain → i < arrIdx)
  -- 9. Rank barrier wait witness & post-wait read bound + RoundEdge from every thread
  rankWaitWitness : ∀ bx tx, L.smBegin ≤ bx → bx < L.numSMs → tx < L.threads →
    cursorPred L rank cfg bx tx (fun pc => rankWaitedPC pc = Bool.true) (s.pc (layoutThread rank bx tx)) →
    ∃ waitIdx, waitIdx < s.history.length ∧
      (s.history[waitIdx]? >>= Occurrence.event?) =
        some (layoutThread rank bx tx,
          .wait (.phase (layoutCta rank bx) 1) .ge (1 * L.threads) (.atomic .cta .acquire)) ∧
      (∀ tx' : Fin L.threads,
        cursorPred L rank cfg bx tx'.val (fun pc => rankArrivedPC pc = Bool.true)
          (s.pc (layoutThread rank bx tx'.val)) ∧
        ∀ col, ∃ arrIdx, arrIdx < waitIdx ∧
          (s.history[arrIdx]? >>= Occurrence.event?) =
            some (layoutThread rank bx tx'.val,
              .bump ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩) ∧
          RoundEdge (k22Launch L rank cfg) s.history (shRankAddr rank bx tx'.val col) arrIdx waitIdx ∧
          (∀ i x, i < s.history.length → s.history[i]? = some x →
            x.access (shRankAddr rank bx tx'.val col) .store .plain → i < arrIdx)) ∧
      (∀ i x tx', i < s.history.length → s.history[i]? = some x →
        x.access (shRankAddr rank bx tx' tx) .load .plain → waitIdx < i)
  -- 10. Before wait, no rank reduction loads have occurred
  rankNoReadBeforeWait : ∀ bx tx, L.smBegin ≤ bx → bx < L.numSMs → tx < L.threads →
    ¬ cursorPred L rank cfg bx tx (fun pc => rankWaitedPC pc = Bool.true) (s.pc (layoutThread rank bx tx)) →
    ∀ i x tx', i < s.history.length → s.history[i]? = some x →
      ¬ x.access (shRankAddr rank bx tx' tx) .load .plain
  -- 11. Rank reduction accumulator & global output
  rankAcc : ∀ bx tx, L.smBegin ≤ bx → bx < L.numSMs → tx < L.threads →
    cursorPred L rank cfg bx tx (rankAccValidPC L bx tx) (s.pc (layoutThread rank bx tx))
  rankOut : ∀ bx tx, L.smBegin ≤ bx → bx < L.numSMs → (htx : tx < L.rankCount bx) →
    cursorPred L rank cfg bx tx rankGlobalDonePC (s.pc (layoutThread rank bx tx)) →
    s.mem.cell (numTokensPerRankAddr rank (L.rankBegin bx + tx)) =
      .of .nat (L.specNumTokensPerRank ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks htx⟩)
  -- 12. Exhaustive access classification (gives unique ownership for global outputs & shared rows)
  accessClass : ∀ x ∈ s.history, ∀ p k m, x.access p k m →
    m = .plain ∧
    ((∃ bx tx col, bx < L.smBegin ∧ tx < L.threads ∧ col < L.expertCount bx ∧
        p = shExpertAddr rank bx tx col ∧ k = .store ∧ x.program? = some (layoutThread rank bx tx)) ∨
     (∃ bx tx i, bx < L.smBegin ∧ tx < L.expertCount bx ∧ i < L.threads ∧
        p = shExpertAddr rank bx i tx ∧ k = .load ∧ x.program? = some (layoutThread rank bx tx)) ∨
     (∃ bx tx, bx < L.smBegin ∧ tx < L.expertCount bx ∧
        p = numTokensPerExpertAddr rank (L.expertBegin bx + tx) ∧ k = .store ∧
        x.program? = some (layoutThread rank bx tx)) ∨
     (∃ (bx tx : Nat) (t : Fin L.numTokens) (col : Nat), L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tx < L.threads ∧
        t ∈ L.stridedTokens tx ∧ col < L.rankCount bx ∧
        p = isTokenInRankAddr rank t.val (L.rankBegin bx + col) ∧ k = .store ∧
        x.program? = some (layoutThread rank bx tx)) ∨
     (∃ bx tx col, L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tx < L.threads ∧ col < L.rankCount bx ∧
        p = shRankAddr rank bx tx col ∧ k = .store ∧ x.program? = some (layoutThread rank bx tx)) ∨
     (∃ bx tx i, L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tx < L.rankCount bx ∧ i < L.threads ∧
        p = shRankAddr rank bx i tx ∧ k = .load ∧ x.program? = some (layoutThread rank bx tx)) ∨
     (∃ bx tx, L.smBegin ≤ bx ∧ bx < L.numSMs ∧ tx < L.rankCount bx ∧
        p = numTokensPerRankAddr rank (L.rankBegin bx + tx) ∧ k = .store ∧
        x.program? = some (layoutThread rank bx tx)))
  -- 13. Frame preservation
  frame : ∀ p, ¬ IsK22WrittenAddr L rank p → s.mem.cell p = σ₀.cell p

private theorem k22SyncInv_init (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (σ₀ : DistState) :
    K22SyncInv L rank cfg σ₀ ((k22Launch L rank cfg).initial σ₀) where
  base := k22BaseInv_init L rank cfg σ₀
  expShVal bx tx col hbx htx _ hDone := by
    have hlt : bx < L.numSMs := Nat.lt_of_lt_of_le hbx (Nat.le_add_right _ _)
    simp [Launch.initial, k22Launch_start_thread L rank cfg hlt htx, cursorPred, k22StartPC, hbx,
      expStoreDonePC] at hDone
  expArrWitness bx tx hbx htx hArr := by
    have hlt : bx < L.numSMs := Nat.lt_of_lt_of_le hbx (Nat.le_add_right _ _)
    simp [Launch.initial, k22Launch_start_thread L rank cfg hlt htx, cursorPred, k22StartPC, hbx,
      expArrivedPC] at hArr
  expWaitWitness bx tx hbx htx hW := by
    have hlt : bx < L.numSMs := Nat.lt_of_lt_of_le hbx (Nat.le_add_right _ _)
    simp [Launch.initial, k22Launch_start_thread L rank cfg hlt htx, cursorPred, k22StartPC, hbx,
      expWaitedPC] at hW
  expNoReadBeforeWait _ _ _ _ _ _ _ _ hi := by simp [Launch.initial] at hi
  expAcc bx tx hbx htx := by
    have hlt : bx < L.numSMs := Nat.lt_of_lt_of_le hbx (Nat.le_add_right _ _)
    simp [Launch.initial, k22Launch_start_thread L rank cfg hlt htx, cursorPred, k22StartPC, hbx,
      expAccValidPC]
  expOut bx tx hbx htx hDone := by
    have hlt : bx < L.numSMs := Nat.lt_of_lt_of_le hbx (Nat.le_add_right _ _)
    have htx' : tx < L.threads := Nat.lt_of_lt_of_le htx (L.expertCount_le_threads bx)
    simp [Launch.initial, k22Launch_start_thread L rank cfg hlt htx', cursorPred, k22StartPC, hbx,
      expGlobalDonePC] at hDone
  rankTokVal bx tx tokIdx col hbx1 hbx2 htx htok _ hDone := by
    have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hbx1
    have hpos : 0 < (L.stridedTokens tx).length := Nat.lt_of_le_of_lt (Nat.zero_le _) htok
    simp [Launch.initial, k22Launch_start_thread L rank cfg hbx2 htx, cursorPred, k22StartPC, hnot,
      hpos, rankTokDonePC] at hDone
  rankShVal bx tx col hbx1 hbx2 htx _ hDone := by
    have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hbx1
    simp only [Launch.initial, k22Launch_start_thread L rank cfg hbx2 htx, Option.map_some,
      cursorPred, k22StartPC, hnot, ↓reduceIte] at hDone
    split_ifs at hDone <;> simp [rankShDonePC] at hDone
  rankArrWitness bx tx hbx1 hbx2 htx hArr := by
    have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hbx1
    simp only [Launch.initial, k22Launch_start_thread L rank cfg hbx2 htx, Option.map_some,
      cursorPred, k22StartPC, hnot, ↓reduceIte] at hArr
    split_ifs at hArr <;> simp [rankArrivedPC] at hArr
  rankWaitWitness bx tx hbx1 hbx2 htx hW := by
    have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hbx1
    simp only [Launch.initial, k22Launch_start_thread L rank cfg hbx2 htx, Option.map_some,
      cursorPred, k22StartPC, hnot, ↓reduceIte] at hW
    split_ifs at hW <;> simp [rankWaitedPC] at hW
  rankNoReadBeforeWait _ _ _ _ _ _ _ _ _ hi := by simp [Launch.initial] at hi
  rankAcc bx tx hbx1 hbx2 htx := by
    have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hbx1
    simp only [Launch.initial, k22Launch_start_thread L rank cfg hbx2 htx, Option.map_some,
      cursorPred, k22StartPC, hnot, ↓reduceIte]
    split_ifs <;> simp [rankAccValidPC]
  rankOut bx tx hbx1 hbx2 htx hDone := by
    have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hbx1
    have htx' : tx < L.threads := Nat.lt_of_lt_of_le htx (L.rankCount_le_threads bx)
    simp only [Launch.initial, k22Launch_start_thread L rank cfg hbx2 htx', Option.map_some,
      cursorPred, k22StartPC, hnot, ↓reduceIte] at hDone
    split_ifs at hDone <;> simp [rankGlobalDonePC] at hDone
  accessClass _ hx := by simp [Launch.initial] at hx
  frame _ _ := rfl

-- Helper lemma: lifting `expArrWitness` / `expWaitWitness` / `rankArrWitness` / `rankWaitWitness`
-- across appending a single non-conflicting occurrence `o` to `s.history`.
private theorem getElem?_append_old {α : Type} {l : List α} {o : α} {i : Nat} (hi : i < l.length) :
    (l ++ [o])[i]? = l[i]? :=
  List.getElem?_append_left hi

private theorem take_append_old {α : Type} {l : List α} {o : α} {k : Nat} (hk : k ≤ l.length) :
    (l ++ [o]).take k = l.take k :=
  List.take_append_of_le_length hk

private theorem fin_sum_eq_range_sum {n : Nat} (f : Nat → Nat) :
    ∑ i ∈ Finset.range n, f i = ∑ i : Fin n, f i.val := by
  symm
  exact Fin.sum_univ_eq_sum_range f n

private theorem cursorPred_update_segment (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {s : Config K22PC} {bx tx bx' tx' : Nat} {pc : K22PC}
    (hbx : bx < L.numSMs) (htx : tx < L.threads)
    (atPC : s.pc (layoutThread rank bx tx) = some (.ready pc))
    (hV : ValidPC L cfg bx tx pc)
    (P : K22PC → Prop) (hPDone : P .done) :
    cursorPred L rank cfg bx' tx' P
      (Function.update s.pc (layoutThread rank bx tx)
        (((k22Launch L rank cfg).program (layoutThread rank bx tx)).next pc s.mem).cursor
        (layoutThread rank bx' tx')) ↔
    cursorPred L rank cfg bx' tx' P (s.pc (layoutThread rank bx' tx')) := by
  by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
  · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
    rw [Function.update_self, atPC, k22Launch_program_next L rank cfg hbx htx]
    cases hn : k22Next L rank cfg bx tx pc with
    | finish =>
      have hDone : pc = .done := by
        cases pc with
        | done => rfl
        | rankTokStore tokIdx col => simp [k22Next, hV.2.2.1] at hn
        | _ => simp [k22Next] at hn
      subst hDone
      simp [Next.cursor, cursorPred, hPDone]
    | emitGroup h t k =>
      simp only [Next.cursor, cursorPred]
      exact cursorPred_waiting_iff L rank cfg hV hn P
  · simp only [Function.update_of_ne hEq]

private theorem expArrived_imp_expStoreDone {pc : K22PC} (h : expArrivedPC pc = Bool.true) (col : Nat) :
    expStoreDonePC col pc := by
  cases pc <;> simp [expArrivedPC, expStoreDonePC] at h ⊢

private theorem rankArrived_imp_rankShDone {pc : K22PC} (h : rankArrivedPC pc = Bool.true) (col : Nat) :
    rankShDonePC col pc := by
  cases pc <;> simp [rankArrivedPC, rankShDonePC] at h ⊢

private theorem expArrived_mono_step (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) (vs : List (Option MemCell))
    (hArr : expArrivedPC pc = Bool.true) :
    expArrivedPC (k vs) = Bool.true := by
  cases pc with
  | expStore _ | expBarArrive => simp [expArrivedPC] at hArr
  | expBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> rfl
  | expRedLoad _ _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> rfl
  | expGlobalStore _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext; rfl
  | rankTokStore _ _ =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext; dsimp only; split_ifs <;> rfl
  | rankShStore _ | rankBarArrive | rankBarWait | rankRedLoad _ _ | rankGlobalStore _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; repeat (first | rfl | split_ifs)
  | done => simp [k22Next] at hNext

private theorem rankArrived_mono_step (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) (vs : List (Option MemCell))
    (hArr : rankArrivedPC pc = Bool.true) :
    rankArrivedPC (k vs) = Bool.true := by
  cases pc with
  | rankTokStore _ _ | rankShStore _ | rankBarArrive => simp [rankArrivedPC] at hArr
  | rankBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> rfl
  | rankRedLoad _ _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> rfl
  | rankGlobalStore _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext; rfl
  | expStore _ | expBarArrive | expBarWait | expRedLoad _ _ | expGlobalStore _ =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; repeat (first | rfl | split_ifs)
  | done => simp [k22Next] at hNext

private theorem k22SyncInv_step (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState)
    {s u : Config K22PC} {ch : Choice} (hInv : K22SyncInv L rank cfg σ₀ s)
    (hStep : step (k22Launch L rank cfg) s ch u) :
    K22SyncInv L rank cfg σ₀ u := by
  have hBase' := k22BaseInv_step L rank cfg hInv.base hStep
  cases hStep with
  | deliver outstanding => simp [hInv.base.pendingNil] at outstanding
  | @segment a pc seg mem atPC code owner access success =>
    have hne : s.pc a ≠ none := by rw [atPC]; simp
    obtain ⟨bx, tx, hbx, htx, rfl⟩ := hInv.base.pcRange a hne
    have hV : ValidPC L cfg bx tx pc := by
      have hv := hInv.base.validCur bx tx hbx htx; rw [atPC] at hv; exact hv
    have hSeg : seg = k22EmptySeg (layoutThread rank bx tx) := code
    have hMemEq : mem = s.mem := by
      rw [hSeg] at success; simp [k22EmptySeg] at success; exact success.symm
    subst hMemEq
    set oNew : Occurrence := .segment (layoutThread rank bx tx) (seg.reads s.mem) (seg.writes s.mem)
    have hNoAcc : ∀ p k m, ¬ oNew.access p k m := by
      intro p k m hAcc
      dsimp only [oNew] at hAcc
      rw [hSeg] at hAcc
      cases k <;> cases m <;> simp [Occurrence.access, k22EmptySeg] at hAcc
    have hCur := fun bx' tx' P hPD =>
      cursorPred_update_segment L rank cfg hbx htx atPC hV P hPD (bx' := bx') (tx' := tx')
    refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hInv.frame⟩
    · -- expShVal
      intro bx' tx' col h1 h2 h3 hp
      dsimp only at hp
      exact hInv.expShVal bx' tx' col h1 h2 h3 ((hCur bx' tx' _ trivial).mp hp)
    · -- expArrWitness
      intro bx' tx' h1 h2 hp
      dsimp only at hp
      obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ :=
        hInv.expArrWitness bx' tx' h1 h2 ((hCur bx' tx' (fun pc => expArrivedPC pc = Bool.true) rfl).mp hp)
      refine ⟨arrIdx, by simp; omega, ?_, ?_, ?_⟩
      · rw [getElem?_append_old hLt]; exact hAt
      · rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt
      · intro i x col hi hx hAcc
        by_cases hilt : i < s.history.length
        · rw [getElem?_append_old hilt] at hx
          exact hPre i x col hilt hx hAcc
        · have hiEq : i = s.history.length := by simp at hi; omega
          subst hiEq; simp at hx; subst hx
          exact absurd hAcc (hNoAcc _ _ _)
    · -- expWaitWitness
      intro bx' tx' h1 h2 hp
      dsimp only at hp
      obtain ⟨waitIdx, hLt, hAt, hAll, hPost⟩ :=
        hInv.expWaitWitness bx' tx' h1 h2 ((hCur bx' tx' (fun pc => expWaitedPC pc = Bool.true) rfl).mp hp)
      refine ⟨waitIdx, by simp; omega, ?_, ?_, ?_⟩
      · rw [getElem?_append_old hLt]; exact hAt
      · intro tx''
        obtain ⟨hArr'', hCols⟩ := hAll tx''
        refine ⟨(hCur bx' tx''.val (fun pc => expArrivedPC pc = Bool.true) rfl).mpr hArr'', fun col => ?_⟩
        obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols col
        refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt,
          roundEdge_append hRE [oNew], ?_⟩
        intro i x hi hx hAcc
        by_cases hilt : i < s.history.length
        · rw [getElem?_append_old hilt] at hx; exact hPre i x hilt hx hAcc
        · have hiEq : i = s.history.length := by simp at hi; omega
          subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
      · intro i x tx'' hi hx hAcc
        by_cases hilt : i < s.history.length
        · rw [getElem?_append_old hilt] at hx; exact hPost i x tx'' hilt hx hAcc
        · have hiEq : i = s.history.length := by simp at hi; omega
          subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
    · -- expNoReadBeforeWait
      intro bx' tx' h1 h2 hnot i x tx'' hi hx hAcc
      dsimp only at hnot
      have hnot' : ¬ cursorPred L rank cfg bx' tx' (fun pc => expWaitedPC pc = Bool.true)
          (s.pc (layoutThread rank bx' tx')) :=
        fun hp => hnot ((hCur bx' tx' (fun pc => expWaitedPC pc = Bool.true) rfl).mpr hp)
      by_cases hilt : i < s.history.length
      · rw [getElem?_append_old hilt] at hx
        exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot' i x tx'' hilt hx hAcc
      · have hiEq : i = s.history.length := by simp at hi; omega
        subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
    · -- expAcc
      intro bx' tx' h1 h2
      dsimp only
      exact (hCur bx' tx' _ trivial).mpr (hInv.expAcc bx' tx' h1 h2)
    · -- expOut
      intro bx' tx' h1 h2 hp
      dsimp only at hp
      exact hInv.expOut bx' tx' h1 h2 ((hCur bx' tx' _ trivial).mp hp)
    · -- rankTokVal
      intro bx' tx' ti col h1 h2 h3 h4 h5 hp
      dsimp only at hp
      exact hInv.rankTokVal bx' tx' ti col h1 h2 h3 h4 h5 ((hCur bx' tx' _ trivial).mp hp)
    · -- rankShVal
      intro bx' tx' col h1 h2 h3 h4 hp
      dsimp only at hp
      exact hInv.rankShVal bx' tx' col h1 h2 h3 h4 ((hCur bx' tx' _ trivial).mp hp)
    · -- rankArrWitness
      intro bx' tx' h1 h2 h3 hp
      dsimp only at hp
      obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ :=
        hInv.rankArrWitness bx' tx' h1 h2 h3 ((hCur bx' tx' (fun pc => rankArrivedPC pc = Bool.true) rfl).mp hp)
      refine ⟨arrIdx, by simp; omega, ?_, ?_, ?_⟩
      · rw [getElem?_append_old hLt]; exact hAt
      · rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt
      · intro i x col hi hx hAcc
        by_cases hilt : i < s.history.length
        · rw [getElem?_append_old hilt] at hx; exact hPre i x col hilt hx hAcc
        · have hiEq : i = s.history.length := by simp at hi; omega
          subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
    · -- rankWaitWitness
      intro bx' tx' h1 h2 h3 hp
      dsimp only at hp
      obtain ⟨waitIdx, hLt, hAt, hAll, hPost⟩ :=
        hInv.rankWaitWitness bx' tx' h1 h2 h3 ((hCur bx' tx' (fun pc => rankWaitedPC pc = Bool.true) rfl).mp hp)
      refine ⟨waitIdx, by simp; omega, ?_, ?_, ?_⟩
      · rw [getElem?_append_old hLt]; exact hAt
      · intro tx''
        obtain ⟨hArr'', hCols⟩ := hAll tx''
        refine ⟨(hCur bx' tx''.val (fun pc => rankArrivedPC pc = Bool.true) rfl).mpr hArr'', fun col => ?_⟩
        obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols col
        refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt,
          roundEdge_append hRE [oNew], ?_⟩
        intro i x hi hx hAcc
        by_cases hilt : i < s.history.length
        · rw [getElem?_append_old hilt] at hx; exact hPre i x hilt hx hAcc
        · have hiEq : i = s.history.length := by simp at hi; omega
          subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
      · intro i x tx'' hi hx hAcc
        by_cases hilt : i < s.history.length
        · rw [getElem?_append_old hilt] at hx; exact hPost i x tx'' hilt hx hAcc
        · have hiEq : i = s.history.length := by simp at hi; omega
          subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
    · -- rankNoReadBeforeWait
      intro bx' tx' h1 h2 h3 hnot i x tx'' hi hx hAcc
      dsimp only at hnot
      have hnot' : ¬ cursorPred L rank cfg bx' tx' (fun pc => rankWaitedPC pc = Bool.true)
          (s.pc (layoutThread rank bx' tx')) :=
        fun hp => hnot ((hCur bx' tx' (fun pc => rankWaitedPC pc = Bool.true) rfl).mpr hp)
      by_cases hilt : i < s.history.length
      · rw [getElem?_append_old hilt] at hx
        exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot' i x tx'' hilt hx hAcc
      · have hiEq : i = s.history.length := by simp at hi; omega
        subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
    · -- rankAcc
      intro bx' tx' h1 h2 h3
      dsimp only
      exact (hCur bx' tx' _ trivial).mpr (hInv.rankAcc bx' tx' h1 h2 h3)
    · -- rankOut
      intro bx' tx' h1 h2 h3 hp
      dsimp only at hp
      exact hInv.rankOut bx' tx' h1 h2 h3 ((hCur bx' tx' _ trivial).mp hp)
    · -- accessClass
      intro x hx p k m hAcc
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hInv.accessClass x hx p k m hAcc
      · exact absurd hAcc (hNoAcc p k m)
  | @fire a h t k final values atPC owned events =>
    have hne : s.pc a ≠ none := by rw [atPC]; simp
    obtain ⟨bx, tx, hbx, htx, rfl⟩ := hInv.base.pcRange a hne
    have hCur := hInv.base.validCur bx tx hbx htx
    rw [atPC] at hCur
    obtain ⟨pc, hV, hNext⟩ := hCur
    obtain ⟨rfl, hActor⟩ := k22Next_singleton_actor L rank cfg hNext
    cases events with
    | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
      cases rest with
      | nil =>
        set oNew : Occurrence := .issued (layoutThread rank bx tx) h
        have hPCWait : ∀ P : K22PC → Prop,
            cursorPred L rank cfg bx tx P (s.pc (layoutThread rank bx tx)) ↔ P pc := by
          intro P; rw [atPC]; exact cursorPred_waiting_iff L rank cfg hV hNext P
        -- Helper: any old `expArrived` / `rankArrived` stays true after firing!
        have hExpArrPres : ∀ bx' tx',
            cursorPred L rank cfg bx' tx' (fun pc => expArrivedPC pc = Bool.true)
              (s.pc (layoutThread rank bx' tx')) →
            cursorPred L rank cfg bx' tx' (fun pc => expArrivedPC pc = Bool.true)
              (Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v])))
                (layoutThread rank bx' tx')) := by
          intro bx' tx' hp
          by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
          · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
            simp only [Function.update_self]; simp only [cursorPred]
            exact expArrived_mono_step L rank cfg hV hNext [v] ((hPCWait _).mp hp)
          · simp only [Function.update_of_ne hEq]; exact hp
        have hRankArrPres : ∀ bx' tx',
            cursorPred L rank cfg bx' tx' (fun pc => rankArrivedPC pc = Bool.true)
              (s.pc (layoutThread rank bx' tx')) →
            cursorPred L rank cfg bx' tx' (fun pc => rankArrivedPC pc = Bool.true)
              (Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v])))
                (layoutThread rank bx' tx')) := by
          intro bx' tx' hp
          by_cases hEq : layoutThread rank bx' tx' = layoutThread rank bx tx
          · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hEq.symm
            simp only [Function.update_self]; simp only [cursorPred]
            exact rankArrived_mono_step L rank cfg hV hNext [v] ((hPCWait _).mp hp)
          · simp only [Function.update_of_ne hEq]; exact hp
        -- Now handle each `pc` cleanly:
        cases pc with
        | done => simp [k22Next] at hNext
        | expStore col =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          have hCellOther : ∀ q, q ≠ shExpertAddr rank bx tx col →
              ((k22Launch L rank cfg).cells.put s.mem (shExpertAddr rank bx tx col)
                (.of .nat (L.threadExpertCount bx tx col))).cell q = s.mem.cell q :=
            fun q hq => canonicalCellWrites.read_other s.mem _ q _ hq
          have hCellSelf :
              ((k22Launch L rank cfg).cells.put s.mem (shExpertAddr rank bx tx col)
                (.of .nat (L.threadExpertCount bx tx col))).cell (shExpertAddr rank bx tx col) =
                .of .nat (L.threadExpertCount bx tx col) :=
            canonicalCellWrites.read_same s.mem _ _
          have hNextNotArr : expArrivedPC (if col + 1 < L.expertCount bx then K22PC.expStore (col + 1)
              else if cfg.expertBarrier then K22PC.expBarArrive
              else if tx < L.expertCount bx then K22PC.expRedLoad 0 0 else K22PC.done) = Bool.false := by
            simp only [hDL85.expertSyncInserted, ↓reduceIte]
            split_ifs <;> rfl
          have hNextNotWait : expWaitedPC (if col + 1 < L.expertCount bx then K22PC.expStore (col + 1)
              else if cfg.expertBarrier then K22PC.expBarArrive
              else if tx < L.expertCount bx then K22PC.expRedLoad 0 0 else K22PC.done) = Bool.false := by
            simp only [hDL85.expertSyncInserted, ↓reduceIte]
            split_ifs <;> rfl
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · -- expShVal
            intro bx' tx' col' h1 h2 h3 hp
            by_cases hSelf : shExpertAddr rank bx' tx' col' = shExpertAddr rank bx tx col
            · obtain ⟨_, rfl, rfl, rfl⟩ := shExpertAddr_inj hSelf; exact hCellSelf
            · dsimp only; rw [hCellOther _ hSelf]
              apply hInv.expShVal bx' tx' col' h1 h2 h3
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self] at hp; simp only [cursorPred] at hp
                rw [hPCWait]; simp only [expStoreDonePC]
                have hneC : col' ≠ col := fun heq => hSelf (by subst heq; rfl)
                simp only [hDL85.expertSyncInserted, ↓reduceIte] at hp
                split_ifs at hp <;> simp only [expStoreDonePC] at hp <;> omega
              · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp [cursorPred, hNextNotArr] at hp
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hp
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro i x c' hi hx hAcc
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre i x c' hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                obtain ⟨_, hAddr, _⟩ := hAcc
                obtain ⟨_, rfl, rfl, _⟩ := shExpertAddr_inj hAddr
                exact absurd rfl hT
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp [cursorPred, hNextNotWait] at hp
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨waitIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
              refine ⟨waitIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
              · intro tx''
                obtain ⟨hArr'', hCols⟩ := hAll tx''
                refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                intro i x hi hx hAcc
                by_cases hilt : i < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPre i x hilt hx hAcc
                · have hiEq : i = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx
                  simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                  obtain ⟨_, hAddr, _⟩ := hAcc
                  obtain ⟨_, rfl, rfl, _⟩ := shExpertAddr_inj hAddr
                  have hBad := (hPCWait _).mp hArr''
                  simp [expArrivedPC] at hBad
              · intro i x tx'' hi hx hAcc
                by_cases hilt : i < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPost i x tx'' hilt hx hAcc
                · have hiEq : i = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx
                  simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot i x tx'' hi hx hAcc
            have hnot' : ¬ cursorPred L rank cfg bx' tx' (fun pc => expWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              intro hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                have := (hPCWait _).mp hp; simp [expWaitedPC] at this
              · exact hnot (by simp only [Function.update_of_ne hT]; exact hp)
            by_cases hilt : i < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot' i x tx'' hilt hx hAcc
            · have hiEq : i = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expAcc
            intro bx' tx' h1 h2
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp only [cursorPred, hDL85.expertSyncInserted, ↓reduceIte]
              split_ifs <;> simp [expAccValidPC]
            · simp only [Function.update_of_ne hT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            dsimp only; rw [hCellOther _ (by simp [numTokensPerExpertAddr, shExpertAddr])]
            apply hInv.expOut bx' tx' h1 h2
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp
              simp only [cursorPred, hDL85.expertSyncInserted, ↓reduceIte] at hp
              split_ifs at hp <;> simp [expGlobalDonePC] at hp
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankTokVal
            intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
            dsimp only; rw [hCellOther _ (by simp [isTokenInRankAddr, shExpertAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5 hp
          · -- rankShVal
            intro bx' tx' c' h1 h2 h3 h4 hp
            dsimp only; rw [hCellOther _ (by simp [shRankAddr, shExpertAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankShVal bx' tx' c' h1 h2 h3 h4 hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro i x c' hi hx hAcc
            by_cases hilt : i < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre i x c' hilt hx hAcc
            · have hiEq : i = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shRankAddr, shExpertAddr] at hAcc
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨waitIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
            refine ⟨waitIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro i x hi hx hAcc
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre i x hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shRankAddr, shExpertAddr] at hAcc
            · intro i x tx'' hi hx hAcc
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost i x tx'' hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot i x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : i < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot i x tx'' hilt hx hAcc
            · have hiEq : i = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            dsimp only; rw [hCellOther _ (by simp [numTokensPerRankAddr, shExpertAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankOut bx' tx' h1 h2 h3 hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨rfl, rfl, rfl⟩ := hAcc
              exact ⟨rfl, Or.inl ⟨bx, tx, col, hV.1, htx, hV.2, rfl, rfl, rfl⟩⟩
          · -- frame
            intro p hnot
            dsimp only; rw [hCellOther p (fun heq => hnot (Or.inl ⟨bx, tx, col, hV.1, htx, hV.2, heq⟩))]
            exact hInv.frame p hnot
        | expBarArrive =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          have hNoAcc : ∀ p k' m', ¬ oNew.access p k' m' := by
            intro p k' m' hAcc; simp [oNew, Occurrence.access, Event.accesses, Bump.accesses] at hAcc
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · -- expShVal
            intro bx' tx' col' h1 h2 h3 hp
            apply hInv.expShVal bx' tx' col' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              refine ⟨s.history.length, by simp, by simp [oNew, Occurrence.event?], ?_, ?_⟩
              · have hTake : (s.history ++ [oNew]).take (s.history.length + 1) = s.history ++ [oNew] := by
                  simp
                rw [hTake, List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
                simp only [oNew, Occurrence.event?, List.countP_append,
                  List.countP_cons, List.countP_nil, Event.bump?, and_self, decide_true, ↓reduceIte,
                  Nat.zero_add]
                have hPrevArr := hInv.base.expArrCount bx tx h1 h2
                have hNot : ¬ cursorPred L rank cfg bx tx (fun pc => expArrivedPC pc = Bool.true)
                    (s.pc (layoutThread rank bx tx)) := by
                  rw [hPCWait]; simp [expArrivedPC]
                simp only [hNot, ↓reduceIte] at hPrevArr
                have hLe : (s.trace.countP fun ae => decide (ae.1 = layoutThread rank bx tx ∧
                    ae.2.bump? = some ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩)) ≤
                    Trace.arrivals s.trace (layoutThread rank bx tx) (.phase (layoutCta rank bx) 0) := by
                  apply List.countP_mono_left
                  intro ae _ hdec
                  simp only [decide_eq_true_eq] at hdec ⊢
                  exact ⟨hdec.1, by simp [hdec.2]⟩
                have hZero : (s.history.filterMap Occurrence.event?).countP (fun ae =>
                    decide (ae.1 = layoutThread rank bx tx ∧
                      ae.2.bump? = some ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩)) = 0 := by
                  change (s.trace.countP _) = 0; omega
                change (s.history.filterMap Occurrence.event?).countP (fun ae =>
                    decide (ae.1 = layoutThread rank bx tx ∧
                      ae.2.bump? = some ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩)) + 1 = 1
                rw [hZero]
              · intro i x c' hi hx hAcc
                by_cases hilt : i < s.history.length
                · exact hilt
                · have hiEq : i = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hp
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro i x c' hi hx hAcc
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre i x c' hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp [cursorPred, expWaitedPC] at hp
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨waitIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
              refine ⟨waitIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
              · intro tx''
                obtain ⟨hArr'', hCols⟩ := hAll tx''
                refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                intro i x hi hx hAcc
                by_cases hilt : i < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPre i x hilt hx hAcc
                · have hiEq : i = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
              · intro i x tx'' hi hx hAcc
                by_cases hilt : i < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPost i x tx'' hilt hx hAcc
                · have hiEq : i = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot i x tx'' hi hx hAcc
            have hnot' : ¬ cursorPred L rank cfg bx' tx' (fun pc => expWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              intro hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                have := (hPCWait _).mp hp; simp [expWaitedPC] at this
              · exact hnot (by simp only [Function.update_of_ne hT]; exact hp)
            by_cases hilt : i < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot' i x tx'' hilt hx hAcc
            · have hiEq : i = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
          · -- expAcc
            intro bx' tx' h1 h2
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp [cursorPred, expAccValidPC]
            · simp only [Function.update_of_ne hT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            apply hInv.expOut bx' tx' h1 h2
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp [cursorPred, expGlobalDonePC] at hp
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankTokVal
            intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5 hp
          · -- rankShVal
            intro bx' tx' c' h1 h2 h3 h4 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankShVal bx' tx' c' h1 h2 h3 h4 hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro i x c' hi hx hAcc
            by_cases hilt : i < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre i x c' hilt hx hAcc
            · have hiEq : i = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨waitIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
            refine ⟨waitIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro i x hi hx hAcc
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre i x hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · intro i x tx'' hi hx hAcc
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost i x tx'' hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot i x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : i < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot i x tx'' hilt hx hAcc
            · have hiEq : i = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankOut bx' tx' h1 h2 h3 hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · exact absurd hAcc (hNoAcc p k' m')
          · -- frame
            intro p hnot; exact hInv.frame p hnot
        | expBarWait =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire with
          | wait _ _ _ _ _ old hRead hEn =>
            have hNoAcc : ∀ p k' m', ¬ oNew.access p k' m' := by
              intro p k' m' hAcc; simp [oNew, Occurrence.access, Event.accesses] at hAcc
            -- All threads in CTA `bx` have already arrived!
            simp only [Machine.count?, Option.some.injEq] at hRead
            simp only [Cmp.holds, Nat.one_mul] at hEn
            have hSumVal := counterValue_phase_eq_sum L rank cfg hInv.base (Or.inl ⟨rfl, hV.1⟩)
            have hAllArr : ∀ tx' : Fin L.threads,
                Trace.arrivals s.trace (layoutThread rank bx tx'.val) (.phase (layoutCta rank bx) 0) = 1 ∧
                cursorPred L rank cfg bx tx'.val (fun pc => expArrivedPC pc = Bool.true)
                  (s.pc (layoutThread rank bx tx'.val)) := by
              have hle1 : ∀ tx' : Fin L.threads,
                  Trace.arrivals s.trace (layoutThread rank bx tx'.val) (.phase (layoutCta rank bx) 0) ≤ 1 := by
                intro tx'
                rw [hInv.base.expArrCount bx tx'.val hV.1 tx'.isLt]
                split_ifs <;> omega
              have hEq1 := all_one_of_sum_ge hle1 (by omega)
              intro tx'
              have h1 := hEq1 tx'
              refine ⟨h1, ?_⟩
              have hc := hInv.base.expArrCount bx tx'.val hV.1 tx'.isLt
              rw [h1] at hc
              by_contra hnot
              simp [hnot] at hc
            refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hInv.frame⟩
            · -- expShVal
              intro bx' tx' col' h1 h2 h3 hp
              apply hInv.expShVal bx' tx' col' h1 h2 h3
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
              · simp only [Function.update_of_ne hT] at hp; exact hp
            · -- expArrWitness
              intro bx' tx' h1 h2 hp
              have hpOld : cursorPred L rank cfg bx' tx' (fun pc => expArrivedPC pc = Bool.true)
                  (s.pc (layoutThread rank bx' tx')) := by
                by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
                · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
                · simp only [Function.update_of_ne hT] at hp; exact hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hpOld
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro i x c' hi hx hAcc
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre i x c' hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · -- expWaitWitness
              intro bx' tx' h1 h2 hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                refine ⟨s.history.length, by simp, by simp [oNew, Occurrence.event?], ?_, ?_⟩
                · intro tx''
                  obtain ⟨hArr1, hArrPred⟩ := hAllArr tx''
                  refine ⟨hExpArrPres bx tx''.val hArrPred, fun col' => ?_⟩
                  obtain ⟨arrIdx, hALt, hAAt, hACnt, hAPre⟩ :=
                    hInv.expArrWitness bx tx''.val h1 tx''.isLt hArrPred
                  refine ⟨arrIdx, hALt, by rw [getElem?_append_old hALt]; exact hAAt, ?_, ?_⟩
                  · -- Construct `RoundEdge` from `arrIdx` to `s.history.length`!
                    refine ⟨.phase (layoutCta rank bx) 0, layoutThread rank bx tx''.val,
                      layoutThread rank bx tx, .atomic .cta .release, .atomic .cta .acquire,
                      ctaRoster L rank bx, 1, trivial,
                      by simp [k22Launch, layoutCta, h1],
                      ctaRoster_nodup L rank bx,
                      (mem_ctaRoster_iff L rank bx _).mpr ⟨tx'', rfl⟩,
                      (mem_ctaRoster_iff L rank bx _).mpr ⟨⟨tx, h2⟩, rfl⟩,
                      rfl, by decide, hALt,
                      by rw [getElem?_append_old hALt]; exact hAAt,
                      by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [oNew, Occurrence.event?, ctaRoster_length],
                      ?_, ⟨?_, ?_⟩, ?_⟩
                    · -- Only roster members bumped `.phase (layoutCta rank bx) 0`
                      intro x hx ae hae b hb hbc
                      have hx' : x ∈ s.history := by simpa [List.take_left] using hx
                      have hae' : ae ∈ s.trace := List.mem_filterMap.mpr ⟨x, hx', hae⟩
                      rcases hInv.base.noOtherBarrierBumps ae hae' b hb (by rw [hbc]; trivial) with
                        ⟨bx0, tx0, _, htx0, _, rfl⟩ | ⟨bx0, tx0, _, _, _, _, rfl⟩
                      · simp only [Event.bump?, Option.mem_def, Option.some.injEq] at hb; subst hb
                        simp only [Counter.phase.injEq, layoutCta, Cta.mk.injEq, List.cons.injEq,
                          and_true, true_and] at hbc
                        subst bx0
                        exact ⟨(mem_ctaRoster_iff L rank bx _).mpr ⟨⟨tx0, htx0⟩, rfl⟩, rfl⟩
                      · simp only [Event.bump?, Option.mem_def, Option.some.injEq] at hb; subst hb
                        simp at hbc
                    · -- `arrivals (arrIdx + 1) a = 1`
                      dsimp only; rw [take_append_old (Nat.succ_le_of_lt hALt)]
                      exact hACnt
                    · -- `∀ who ∈ members, 1 ≤ arrivals s.history.length who`
                      intro who hwho
                      obtain ⟨tx0, rfl⟩ := (mem_ctaRoster_iff L rank bx who).mp hwho
                      dsimp only; rw [List.take_left]
                      have hEqArr :
                          (s.trace.countP fun ae => decide (ae.1 = layoutThread rank bx tx0.val ∧
                            ae.2.bump? = some ⟨.phase (layoutCta rank bx) 0, .add, 1, .atomic .cta .release⟩)) =
                          Trace.arrivals s.trace (layoutThread rank bx tx0.val) (.phase (layoutCta rank bx) 0) := by
                        unfold Trace.arrivals
                        apply List.countP_congr
                        intro ae hae
                        simp only [decide_eq_true_eq]
                        constructor
                        · intro h; exact ⟨h.1, by simp [h.2]⟩
                        · rintro ⟨h1', h2'⟩
                          cases hb : ae.2.bump? with
                          | none => simp [hb] at h2'
                          | some b =>
                            simp only [hb, Option.map_some, Option.some.injEq] at h2'
                            rcases hInv.base.noOtherBarrierBumps ae hae b hb (by rw [h2']; trivial) with
                              ⟨bx0, tx1, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, rfl⟩
                            · simp only [Event.bump?, Option.some.injEq] at hb; subst hb
                              simp only [Counter.phase.injEq, layoutCta, Cta.mk.injEq,
                                List.cons.injEq, and_true, true_and] at h2'
                              subst bx0
                              exact ⟨h1', rfl⟩
                            · simp only [Event.bump?, Option.some.injEq] at hb; subst hb; simp at h2'
                      change 1 ≤ (s.trace.countP _)
                      rw [hEqArr, (hAllArr tx0).1]
                    · -- `Mode.Pairs`
                      simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
                        Agent.cta?, layoutThread]
                  · intro i x hi hx hAcc
                    by_cases hilt : i < s.history.length
                    · rw [getElem?_append_old hilt] at hx; exact hAPre i x col' hilt hx hAcc
                    · have hiEq : i = s.history.length := by simp at hi; omega
                      subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
                · intro i x tx'' hi hx hAcc
                  by_cases hilt : i < s.history.length
                  · rw [getElem?_append_old hilt] at hx
                    have hNotW : ¬ cursorPred L rank cfg bx tx (fun pc => expWaitedPC pc = Bool.true)
                        (s.pc (layoutThread rank bx tx)) := by rw [hPCWait]; simp [expWaitedPC]
                    exact absurd hAcc (hInv.expNoReadBeforeWait bx tx h1 h2 hNotW i x tx'' hilt hx)
                  · have hiEq : i = s.history.length := by simp at hi; omega
                    subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
              · simp only [Function.update_of_ne hT] at hp
                obtain ⟨waitIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
                refine ⟨waitIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
                · intro tx''
                  obtain ⟨hArr'', hCols⟩ := hAll tx''
                  refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                  obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                  refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                  intro i x hi hx hAcc
                  by_cases hilt : i < s.history.length
                  · rw [getElem?_append_old hilt] at hx; exact hPre i x hilt hx hAcc
                  · have hiEq : i = s.history.length := by simp at hi; omega
                    subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
                · intro i x tx'' hi hx hAcc
                  by_cases hilt : i < s.history.length
                  · rw [getElem?_append_old hilt] at hx; exact hPost i x tx'' hilt hx hAcc
                  · have hiEq : i = s.history.length := by simp at hi; omega
                    subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · -- expNoReadBeforeWait
              intro bx' tx' h1 h2 hnot i x tx'' hi hx hAcc
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self] at hnot
                exfalso; apply hnot; simp only [cursorPred]; split_ifs <;> rfl
              · simp only [Function.update_of_ne hT] at hnot
                by_cases hilt : i < s.history.length
                · rw [getElem?_append_old hilt] at hx
                  exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot i x tx'' hilt hx hAcc
                · have hiEq : i = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
            · -- expAcc
              intro bx' tx' h1 h2
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self]; simp only [cursorPred]
                split_ifs <;> simp [expAccValidPC]
              · simp only [Function.update_of_ne hT]; exact hInv.expAcc bx' tx' h1 h2
            · -- expOut
              intro bx' tx' h1 h2 hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self] at hp; simp only [cursorPred, h2, ↓reduceIte] at hp
                simp [expGlobalDonePC] at hp
              · simp only [Function.update_of_ne hT] at hp; exact hInv.expOut bx' tx' h1 h2 hp
            · -- rankTokVal
              intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              exact hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5 hp
            · -- rankShVal
              intro bx' tx' c' h1 h2 h3 h4 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              exact hInv.rankShVal bx' tx' c' h1 h2 h3 h4 hp
            · -- rankArrWitness
              intro bx' tx' h1 h2 h3 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hp
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro i x c' hi hx hAcc
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre i x c' hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · -- rankWaitWitness
              intro bx' tx' h1 h2 h3 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              obtain ⟨waitIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
              refine ⟨waitIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
              · intro tx''
                obtain ⟨hArr'', hCols⟩ := hAll tx''
                refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                intro i x hi hx hAcc
                by_cases hilt : i < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPre i x hilt hx hAcc
                · have hiEq : i = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
              · intro i x tx'' hi hx hAcc
                by_cases hilt : i < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPost i x tx'' hilt hx hAcc
                · have hiEq : i = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · -- rankNoReadBeforeWait
              intro bx' tx' h1 h2 h3 hnot i x tx'' hi hx hAcc
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hnot
              by_cases hilt : i < s.history.length
              · rw [getElem?_append_old hilt] at hx
                exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot i x tx'' hilt hx hAcc
              · have hiEq : i = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
            · -- rankAcc
              intro bx' tx' h1 h2 h3
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT]; exact hInv.rankAcc bx' tx' h1 h2 h3
            · -- rankOut
              intro bx' tx' h1 h2 h3 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              exact hInv.rankOut bx' tx' h1 h2 h3 hp
            · -- accessClass
              intro x hx p k' m' hAcc
              simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact hInv.accessClass x hx p k' m' hAcc
              · exact absurd hAcc (hNoAcc p k' m')
        | expRedLoad i acc =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          -- Read value from shared memory is guaranteed to equal `L.threadExpertCount bx i tx`!
          have hW : cursorPred L rank cfg bx tx (fun pc => expWaitedPC pc = Bool.true)
              (s.pc (layoutThread rank bx tx)) := by rw [hPCWait]; rfl
          obtain ⟨waitIdx, hWLt, _, hAllArr, _⟩ := hInv.expWaitWitness bx tx hV.1 htx hW
          have hIArr := (hAllArr ⟨i, hV.2.2⟩).1
          have hIDone : cursorPred L rank cfg bx i (expStoreDonePC tx) (s.pc (layoutThread rank bx i)) := by
            cases hc : s.pc (layoutThread rank bx i) with
            | none => trivial
            | some cur =>
              cases cur with
              | ready pc' =>
                rw [hc] at hIArr; exact expArrived_imp_expStoreDone hIArr tx
              | waiting h' t' k' =>
                rw [hc] at hIArr
                intro pc' hV' hn'
                exact expArrived_imp_expStoreDone (hIArr pc' hV' hn') tx
          have hShCell := hInv.expShVal bx i tx hV.1 hV.2.2 hV.2.1 hIDone
          have hAccOld : acc = ∑ j ∈ Finset.range i, L.threadExpertCount bx j tx := by
            have ha := hInv.expAcc bx tx hV.1 htx
            rw [hPCWait] at ha; exact ha
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hInv.frame⟩
          · -- expShVal
            intro bx' tx' col' h1 h2 h3 hp
            apply hInv.expShVal bx' tx' col' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            have hpOld : cursorPred L rank cfg bx' tx' (fun pc => expArrivedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
              · simp only [Function.update_of_ne hT] at hp; exact hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hpOld
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            have hpOld : cursorPred L rank cfg bx' tx' (fun pc => expWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
              · simp only [Function.update_of_ne hT] at hp; exact hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hpOld
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; exact hLt
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := by
              intro hT; obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hnot
              apply hnot; simp only [cursorPred]; split_ifs <;> rfl
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨_, hAddr, _⟩ := hAcc
              obtain ⟨_, rfl, _, rfl⟩ := shExpertAddr_inj hAddr
              exact hneT rfl
          · -- expAcc
            intro bx' tx' h1 h2
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp only [cursorPred, hShCell, readNatOpt_nat]
              split_ifs with hlt
              · simp only [expAccValidPC, Finset.sum_range_succ, hAccOld]
              · have hiEq : i + 1 = L.threads := by have := hV.2.2; omega
                simp only [expAccValidPC, ← hiEq, Finset.sum_range_succ, hAccOld]
            · simp only [Function.update_of_ne hT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp only [cursorPred] at hp
              split_ifs at hp <;> simp [expGlobalDonePC] at hp
            · simp only [Function.update_of_ne hT] at hp; exact hInv.expOut bx' tx' h1 h2 hp
          · -- rankTokVal
            intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5 hp
          · -- rankShVal
            intro bx' tx' c' h1 h2 h3 h4 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankShVal bx' tx' c' h1 h2 h3 h4 hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shRankAddr, shExpertAddr] at hAcc
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shRankAddr, shExpertAddr] at hAcc
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankOut bx' tx' h1 h2 h3 hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨rfl, rfl, rfl⟩ := hAcc
              exact ⟨rfl, Or.inr (Or.inl ⟨bx, tx, i, hV.1, hV.2.1, hV.2.2, rfl, rfl, rfl⟩)⟩
        | expGlobalStore acc =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          have hAccOld : acc = ∑ j ∈ Finset.range L.threads, L.threadExpertCount bx j tx := by
            have ha := hInv.expAcc bx tx hV.1 htx
            rw [hPCWait] at ha; exact ha
          have hAccSpec : acc = L.specNumTokensPerExpert
              ⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts hV.2⟩ := by
            rw [hAccOld, fin_sum_eq_range_sum]
            set e : Fin L.numExperts := ⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts hV.2⟩
            have hU := L.expert_unique hV.2 (L.expert_col_lt_count e) (L.expert_decomp e).symm
            rw [hU.1, hU.2]
            exact L.sum_threadExpertCount_eq_spec e
          have hCellOther : ∀ q, q ≠ numTokensPerExpertAddr rank (L.expertBegin bx + tx) →
              ((k22Launch L rank cfg).cells.put s.mem (numTokensPerExpertAddr rank (L.expertBegin bx + tx))
                (.of .nat acc)).cell q = s.mem.cell q :=
            fun q hq => canonicalCellWrites.read_other s.mem _ q _ hq
          have hCellSelf :
              ((k22Launch L rank cfg).cells.put s.mem (numTokensPerExpertAddr rank (L.expertBegin bx + tx))
                (.of .nat acc)).cell (numTokensPerExpertAddr rank (L.expertBegin bx + tx)) =
                .of .nat acc :=
            canonicalCellWrites.read_same s.mem _ _
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · -- expShVal
            intro bx' tx' col' h1 h2 h3 hp
            dsimp only; rw [hCellOther _ (by simp [shExpertAddr, numTokensPerExpertAddr])]
            apply hInv.expShVal bx' tx' col' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            have hpOld : cursorPred L rank cfg bx' tx' (fun pc => expArrivedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
              · simp only [Function.update_of_ne hT] at hp; exact hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hpOld
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, numTokensPerExpertAddr] at hAcc
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            have hpOld : cursorPred L rank cfg bx' tx' (fun pc => expWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
              · simp only [Function.update_of_ne hT] at hp; exact hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hpOld
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, numTokensPerExpertAddr] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := by
              intro hT; obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hnot; exact hnot rfl
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expAcc
            intro bx' tx' h1 h2
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp [cursorPred, expAccValidPC]
            · simp only [Function.update_of_ne hT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            by_cases hSelf : numTokensPerExpertAddr rank (L.expertBegin bx' + tx') =
                numTokensPerExpertAddr rank (L.expertBegin bx + tx)
            · simp only [numTokensPerExpertAddr, Addr.mk.injEq, true_and] at hSelf
              obtain ⟨rfl, rfl⟩ := L.expert_unique h2 hV.2 hSelf
              dsimp only; rw [hCellSelf, hAccSpec]
            · dsimp only; rw [hCellOther _ hSelf]
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                obtain ⟨_, rfl, rfl⟩ := layoutThread_inj heq; exact hSelf rfl
              simp only [Function.update_of_ne hneT] at hp
              exact hInv.expOut bx' tx' h1 h2 hp
          · -- rankTokVal
            intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
            dsimp only; rw [hCellOther _ (by simp [isTokenInRankAddr, numTokensPerExpertAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5 hp
          · -- rankShVal
            intro bx' tx' c' h1 h2 h3 h4 hp
            dsimp only; rw [hCellOther _ (by simp [shRankAddr, numTokensPerExpertAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankShVal bx' tx' c' h1 h2 h3 h4 hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shRankAddr, numTokensPerExpertAddr] at hAcc
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shRankAddr, numTokensPerExpertAddr] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            dsimp only; rw [hCellOther _ (by simp [numTokensPerRankAddr, numTokensPerExpertAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.rankOut bx' tx' h1 h2 h3 hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨rfl, rfl, rfl⟩ := hAcc
              exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨bx, tx, hV.1, hV.2, rfl, rfl, rfl⟩))⟩
          · -- frame
            intro p hnot
            dsimp only; rw [hCellOther p (fun heq => hnot (Or.inr (Or.inr (Or.inl
              ⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts hV.2, heq⟩))))]
            exact hInv.frame p hnot
        | rankTokStore tokIdx col =>
          simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          set tok := (L.stridedTokens tx)[tokIdx]'hV.2.2.1
          have hFlagEq : decide (0 < L.localIsInRank bx tok col) =
              L.specIsTokenInRank tok ⟨L.rankBegin bx + col, L.rankBegin_add_lt_numRanks hV.2.2.2⟩ := by
            apply Bool.eq_iff_iff.mpr
            simp only [decide_eq_true_eq]
            exact L.localIsInRank_pos_iff hV.2.2.2 tok
          have hCellOther : ∀ q, q ≠ isTokenInRankAddr rank tok.val (L.rankBegin bx + col) →
              ((k22Launch L rank cfg).cells.put s.mem (isTokenInRankAddr rank tok.val (L.rankBegin bx + col))
                (.of .bool (decide (0 < L.localIsInRank bx tok col)))).cell q = s.mem.cell q :=
            fun q hq => canonicalCellWrites.read_other s.mem _ q _ hq
          have hCellSelf :
              ((k22Launch L rank cfg).cells.put s.mem (isTokenInRankAddr rank tok.val (L.rankBegin bx + col))
                (.of .bool (decide (0 < L.localIsInRank bx tok col)))).cell
                (isTokenInRankAddr rank tok.val (L.rankBegin bx + col)) =
                .of .bool (L.specIsTokenInRank tok
                  ⟨L.rankBegin bx + col, L.rankBegin_add_lt_numRanks hV.2.2.2⟩) := by
            show (canonicalCellWrites.put s.mem _ _).cell _ = _
            rw [canonicalCellWrites.read_same, hFlagEq]
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · -- expShVal
            intro bx' tx' c' h1 h2 h3 hp
            dsimp only; rw [hCellOther _ (by simp [shExpertAddr, isTokenInRankAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expShVal bx' tx' c' h1 h2 h3 hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, isTokenInRankAddr] at hAcc
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, isTokenInRankAddr] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expAcc
            intro bx' tx' h1 h2
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            dsimp only; rw [hCellOther _ (by simp [numTokensPerExpertAddr, isTokenInRankAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expOut bx' tx' h1 h2 hp
          · -- rankTokVal
            intro bx' tx' ti' c' h1 h2 h3 h4 h5 hp
            by_cases hSelf : isTokenInRankAddr rank ((L.stridedTokens tx')[ti']'h4).val (L.rankBegin bx' + c') =
                isTokenInRankAddr rank tok.val (L.rankBegin bx + col)
            · obtain ⟨_, hTokV, hRankV⟩ := isTokenInRankAddr_inj hSelf
              obtain ⟨rfl, rfl⟩ := L.rank_unique h1 hV.1 h5 hV.2.2.2 hRankV
              have hMem1 : (L.stridedTokens tx')[ti']'h4 ∈ L.stridedTokens tx' := List.getElem_mem h4
              have hMem2 : tok ∈ L.stridedTokens tx := List.getElem_mem hV.2.2.1
              have htxEq : tx' = tx := by
                have hm1 := (L.mem_stridedTokens tx' _).mp hMem1
                have hm2 := (L.mem_stridedTokens tx _).mp hMem2
                rw [hTokV] at hm1
                omega
              subst tx'
              have htiEq : ti' = tokIdx :=
                (List.Nodup.getElem_inj_iff (L.stridedTokens_nodup tx)).mp (Fin.ext hTokV)
              subst htiEq
              exact hCellSelf
            · dsimp only; rw [hCellOther _ hSelf]
              apply hInv.rankTokVal bx' tx' ti' c' h1 h2 h3 h4 h5
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self] at hp; simp only [cursorPred] at hp
                rw [hPCWait]; simp only [rankTokDonePC]
                have hnePair : ¬ (ti' = tokIdx ∧ c' = col) := by
                  rintro ⟨rfl, rfl⟩; exact hSelf rfl
                split_ifs at hp <;> simp only [rankTokDonePC] at hp <;> omega
              · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankShVal
            intro bx' tx' c' h1 h2 h3 h4 hp
            dsimp only; rw [hCellOther _ (by simp [shRankAddr, isTokenInRankAddr])]
            apply hInv.rankShVal bx' tx' c' h1 h2 h3 h4
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp only [cursorPred] at hp
              split_ifs at hp <;> simp [rankShDonePC] at hp
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp only [cursorPred] at hp
              split_ifs at hp <;> simp [rankArrivedPC] at hp
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hp
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro idx x c' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shRankAddr, isTokenInRankAddr] at hAcc
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp only [cursorPred] at hp
              split_ifs at hp <;> simp [rankWaitedPC] at hp
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
              refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
              · intro tx''
                obtain ⟨hArr'', hCols⟩ := hAll tx''
                refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                intro idx x hi hx hAcc
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx
                  simp [oNew, Occurrence.access, Event.accesses, shRankAddr, isTokenInRankAddr] at hAcc
              · intro idx x tx'' hi hx hAcc
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot idx x tx'' hi hx hAcc
            have hnot' : ¬ cursorPred L rank cfg bx' tx' (fun pc => rankWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              intro hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                have := (hPCWait _).mp hp; simp [rankWaitedPC] at this
              · exact hnot (by simp only [Function.update_of_ne hT]; exact hp)
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot' idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp only [cursorPred]; split_ifs <;> simp [rankAccValidPC]
            · simp only [Function.update_of_ne hT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            dsimp only; rw [hCellOther _ (by simp [numTokensPerRankAddr, isTokenInRankAddr])]
            apply hInv.rankOut bx' tx' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp only [cursorPred] at hp
              split_ifs at hp <;> simp [rankGlobalDonePC] at hp
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨rfl, rfl, rfl⟩ := hAcc
              exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inl ⟨bx, tx, tok, col, hV.1, hV.2.1, htx,
                List.getElem_mem hV.2.2.1, hV.2.2.2, rfl, rfl, rfl⟩)))⟩
          · -- frame
            intro p hnot
            dsimp only; rw [hCellOther p (fun heq => hnot (or_skip2 (or_skip2
              ⟨tok.val, L.rankBegin bx + col, tok.isLt, L.rankBegin_add_lt_numRanks hV.2.2.2, heq⟩)))]
            exact hInv.frame p hnot
        | rankShStore col =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          have hCellOther : ∀ q, q ≠ shRankAddr rank bx tx col →
              ((k22Launch L rank cfg).cells.put s.mem (shRankAddr rank bx tx col)
                (.of .nat (L.threadRankCount bx tx col))).cell q = s.mem.cell q :=
            fun q hq => canonicalCellWrites.read_other s.mem _ q _ hq
          have hCellSelf :
              ((k22Launch L rank cfg).cells.put s.mem (shRankAddr rank bx tx col)
                (.of .nat (L.threadRankCount bx tx col))).cell (shRankAddr rank bx tx col) =
                .of .nat (L.threadRankCount bx tx col) :=
            canonicalCellWrites.read_same s.mem _ _
          have hNextNotArr : rankArrivedPC (if col + 1 < L.rankCount bx then K22PC.rankShStore (col + 1)
              else if cfg.rankBarrier then K22PC.rankBarArrive
              else if tx < L.rankCount bx then K22PC.rankRedLoad 0 0 else K22PC.done) = Bool.false := by
            simp only [hDL85.rankSyncInserted, ↓reduceIte]; split_ifs <;> rfl
          have hNextNotWait : rankWaitedPC (if col + 1 < L.rankCount bx then K22PC.rankShStore (col + 1)
              else if cfg.rankBarrier then K22PC.rankBarArrive
              else if tx < L.rankCount bx then K22PC.rankRedLoad 0 0 else K22PC.done) = Bool.false := by
            simp only [hDL85.rankSyncInserted, ↓reduceIte]; split_ifs <;> rfl
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · -- expShVal
            intro bx' tx' c' h1 h2 h3 hp
            dsimp only; rw [hCellOther _ (by simp [shExpertAddr, shRankAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expShVal bx' tx' c' h1 h2 h3 hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, shRankAddr] at hAcc
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, shRankAddr] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expAcc
            intro bx' tx' h1 h2
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            dsimp only; rw [hCellOther _ (by simp [numTokensPerExpertAddr, shRankAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expOut bx' tx' h1 h2 hp
          · -- rankTokVal
            intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
            dsimp only; rw [hCellOther _ (by simp [isTokenInRankAddr, shRankAddr])]
            apply hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankShVal
            intro bx' tx' col' h1 h2 h3 h4 hp
            by_cases hSelf : shRankAddr rank bx' tx' col' = shRankAddr rank bx tx col
            · obtain ⟨_, rfl, rfl, rfl⟩ := shRankAddr_inj hSelf; exact hCellSelf
            · dsimp only; rw [hCellOther _ hSelf]
              apply hInv.rankShVal bx' tx' col' h1 h2 h3 h4
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self] at hp; simp only [cursorPred] at hp
                rw [hPCWait]; simp only [rankShDonePC]
                have hneC : col' ≠ col := fun heq => hSelf (by subst heq; rfl)
                simp only [hDL85.rankSyncInserted, ↓reduceIte] at hp
                split_ifs at hp <;> simp only [rankShDonePC] at hp <;> omega
              · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp [cursorPred, hNextNotArr] at hp
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hp
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro idx x c' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                obtain ⟨_, hAddr, _⟩ := hAcc
                obtain ⟨_, rfl, rfl, _⟩ := shRankAddr_inj hAddr
                exact absurd rfl hT
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp [cursorPred, hNextNotWait] at hp
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
              refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
              · intro tx''
                obtain ⟨hArr'', hCols⟩ := hAll tx''
                refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                intro idx x hi hx hAcc
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx
                  simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                  obtain ⟨_, hAddr, _⟩ := hAcc
                  obtain ⟨_, rfl, rfl, _⟩ := shRankAddr_inj hAddr
                  have hBad := (hPCWait _).mp hArr''
                  simp [rankArrivedPC] at hBad
              · intro idx x tx'' hi hx hAcc
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot idx x tx'' hi hx hAcc
            have hnot' : ¬ cursorPred L rank cfg bx' tx' (fun pc => rankWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              intro hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                have := (hPCWait _).mp hp; simp [rankWaitedPC] at this
              · exact hnot (by simp only [Function.update_of_ne hT]; exact hp)
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot' idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp only [cursorPred, hDL85.rankSyncInserted, ↓reduceIte]
              split_ifs <;> simp [rankAccValidPC]
            · simp only [Function.update_of_ne hT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            dsimp only; rw [hCellOther _ (by simp [numTokensPerRankAddr, shRankAddr])]
            apply hInv.rankOut bx' tx' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp
              simp only [cursorPred, hDL85.rankSyncInserted, ↓reduceIte] at hp
              split_ifs at hp <;> simp [rankGlobalDonePC] at hp
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨rfl, rfl, rfl⟩ := hAcc
              exact ⟨rfl, or_skip2 (or_skip2 (Or.inl
                ⟨bx, tx, col, hV.1, hV.2.1, htx, hV.2.2, rfl, rfl, rfl⟩))⟩
          · -- frame
            intro p hnot
            dsimp only; rw [hCellOther p (fun heq => hnot (Or.inr (Or.inl
              ⟨bx, tx, col, hV.1, hV.2.1, htx, hV.2.2, heq⟩)))]
            exact hInv.frame p hnot
        | rankBarArrive =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          have hNoAcc : ∀ p k' m', ¬ oNew.access p k' m' := by
            intro p k' m' hAcc; simp [oNew, Occurrence.access, Event.accesses, Bump.accesses] at hAcc
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · -- expShVal
            intro bx' tx' c' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expShVal bx' tx' c' h1 h2 h3 hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
          · -- expAcc
            intro bx' tx' h1 h2
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expOut bx' tx' h1 h2 hp
          · -- rankTokVal
            intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
            apply hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankShVal
            intro bx' tx' c' h1 h2 h3 h4 hp
            apply hInv.rankShVal bx' tx' c' h1 h2 h3 h4
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              refine ⟨s.history.length, by simp, by simp [oNew, Occurrence.event?], ?_, ?_⟩
              · have hTake : (s.history ++ [oNew]).take (s.history.length + 1) = s.history ++ [oNew] := by
                  simp
                rw [hTake, List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
                simp only [oNew, Occurrence.event?, List.countP_append,
                  List.countP_cons, List.countP_nil, Event.bump?, and_self, decide_true, ↓reduceIte,
                  Nat.zero_add]
                have hPrevArr := hInv.base.rankArrCount bx tx h1 h2 h3
                have hNot : ¬ cursorPred L rank cfg bx tx (fun pc => rankArrivedPC pc = Bool.true)
                    (s.pc (layoutThread rank bx tx)) := by
                  rw [hPCWait]; simp [rankArrivedPC]
                simp only [hNot, ↓reduceIte] at hPrevArr
                have hLe : (s.trace.countP fun ae => decide (ae.1 = layoutThread rank bx tx ∧
                    ae.2.bump? = some ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩)) ≤
                    Trace.arrivals s.trace (layoutThread rank bx tx) (.phase (layoutCta rank bx) 1) := by
                  apply List.countP_mono_left
                  intro ae _ hdec
                  simp only [decide_eq_true_eq] at hdec ⊢
                  exact ⟨hdec.1, by simp [hdec.2]⟩
                have hZero : (s.history.filterMap Occurrence.event?).countP (fun ae =>
                    decide (ae.1 = layoutThread rank bx tx ∧
                      ae.2.bump? = some ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩)) = 0 := by
                  change (s.trace.countP _) = 0; omega
                change (s.history.filterMap Occurrence.event?).countP (fun ae =>
                    decide (ae.1 = layoutThread rank bx tx ∧
                      ae.2.bump? = some ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩)) + 1 = 1
                rw [hZero]
              · intro idx x c' hi hx hAcc
                by_cases hilt : idx < s.history.length
                · exact hilt
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hp
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro idx x c' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp [cursorPred, rankWaitedPC] at hp
            · simp only [Function.update_of_ne hT] at hp
              obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
              refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
              · intro tx''
                obtain ⟨hArr'', hCols⟩ := hAll tx''
                refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                intro idx x hi hx hAcc
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
              · intro idx x tx'' hi hx hAcc
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot idx x tx'' hi hx hAcc
            have hnot' : ¬ cursorPred L rank cfg bx' tx' (fun pc => rankWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              intro hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                have := (hPCWait _).mp hp; simp [rankWaitedPC] at this
              · exact hnot (by simp only [Function.update_of_ne hT]; exact hp)
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot' idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp [cursorPred, rankAccValidPC]
            · simp only [Function.update_of_ne hT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            apply hInv.rankOut bx' tx' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp [cursorPred, rankGlobalDonePC] at hp
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · exact absurd hAcc (hNoAcc p k' m')
          · -- frame
            intro p hnot; exact hInv.frame p hnot
        | rankBarWait =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire with
          | wait _ _ _ _ _ old hRead hEn =>
            have hNoAcc : ∀ p k' m', ¬ oNew.access p k' m' := by
              intro p k' m' hAcc; simp [oNew, Occurrence.access, Event.accesses] at hAcc
            simp only [Machine.count?, Option.some.injEq] at hRead
            simp only [Cmp.holds, Nat.one_mul] at hEn
            have hSumVal := counterValue_phase_eq_sum L rank cfg hInv.base (Or.inr ⟨rfl, hV.1, hV.2.1⟩)
            have hAllArr : ∀ tx' : Fin L.threads,
                Trace.arrivals s.trace (layoutThread rank bx tx'.val) (.phase (layoutCta rank bx) 1) = 1 ∧
                cursorPred L rank cfg bx tx'.val (fun pc => rankArrivedPC pc = Bool.true)
                  (s.pc (layoutThread rank bx tx'.val)) := by
              have hle1 : ∀ tx' : Fin L.threads,
                  Trace.arrivals s.trace (layoutThread rank bx tx'.val) (.phase (layoutCta rank bx) 1) ≤ 1 := by
                intro tx'
                rw [hInv.base.rankArrCount bx tx'.val hV.1 hV.2.1 tx'.isLt]
                split_ifs <;> omega
              have hEq1 := all_one_of_sum_ge hle1 (by omega)
              intro tx'
              have h1 := hEq1 tx'
              refine ⟨h1, ?_⟩
              have hc := hInv.base.rankArrCount bx tx'.val hV.1 hV.2.1 tx'.isLt
              rw [h1] at hc
              by_contra hnot; simp [hnot] at hc
            refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hInv.frame⟩
            · -- expShVal
              intro bx' tx' c' h1 h2 h3 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              exact hInv.expShVal bx' tx' c' h1 h2 h3 hp
            · -- expArrWitness
              intro bx' tx' h1 h2 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hp
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro idx x c' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · -- expWaitWitness
              intro bx' tx' h1 h2 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
              refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
              · intro tx''
                obtain ⟨hArr'', hCols⟩ := hAll tx''
                refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                intro idx x hi hx hAcc
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
              · intro idx x tx'' hi hx hAcc
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · -- expNoReadBeforeWait
              intro bx' tx' h1 h2 hnot idx x tx'' hi hx hAcc
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hnot
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx
                exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
            · -- expAcc
              intro bx' tx' h1 h2
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT]; exact hInv.expAcc bx' tx' h1 h2
            · -- expOut
              intro bx' tx' h1 h2 hp
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                have := (layoutThread_inj heq).2.1; have := hV.1; omega
              simp only [Function.update_of_ne hneT] at hp
              exact hInv.expOut bx' tx' h1 h2 hp
            · -- rankTokVal
              intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
              apply hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
              · simp only [Function.update_of_ne hT] at hp; exact hp
            · -- rankShVal
              intro bx' tx' c' h1 h2 h3 h4 hp
              apply hInv.rankShVal bx' tx' c' h1 h2 h3 h4
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
              · simp only [Function.update_of_ne hT] at hp; exact hp
            · -- rankArrWitness
              intro bx' tx' h1 h2 h3 hp
              have hpOld : cursorPred L rank cfg bx' tx' (fun pc => rankArrivedPC pc = Bool.true)
                  (s.pc (layoutThread rank bx' tx')) := by
                by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
                · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
                · simp only [Function.update_of_ne hT] at hp; exact hp
              obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hpOld
              refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
                by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
              intro idx x c' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · -- rankWaitWitness
              intro bx' tx' h1 h2 h3 hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                refine ⟨s.history.length, by simp, by simp [oNew, Occurrence.event?], ?_, ?_⟩
                · intro tx''
                  obtain ⟨hArr1, hArrPred⟩ := hAllArr tx''
                  refine ⟨hRankArrPres bx tx''.val hArrPred, fun col' => ?_⟩
                  obtain ⟨arrIdx, hALt, hAAt, hACnt, hAPre⟩ :=
                    hInv.rankArrWitness bx tx''.val h1 h2 tx''.isLt hArrPred
                  refine ⟨arrIdx, hALt, by rw [getElem?_append_old hALt]; exact hAAt, ?_, ?_⟩
                  · refine ⟨.phase (layoutCta rank bx) 1, layoutThread rank bx tx''.val,
                      layoutThread rank bx tx, .atomic .cta .release, .atomic .cta .acquire,
                      ctaRoster L rank bx, 1, trivial,
                      by simp [k22Launch, layoutCta, h1, h2],
                      ctaRoster_nodup L rank bx,
                      (mem_ctaRoster_iff L rank bx _).mpr ⟨tx'', rfl⟩,
                      (mem_ctaRoster_iff L rank bx _).mpr ⟨⟨tx, h3⟩, rfl⟩,
                      rfl, by decide, hALt,
                      by rw [getElem?_append_old hALt]; exact hAAt,
                      by rw [List.getElem?_append_right (Nat.le_refl _)]; simp [oNew, Occurrence.event?, ctaRoster_length],
                      ?_, ⟨?_, ?_⟩, ?_⟩
                    · intro x hx ae hae b hb hbc
                      have hx' : x ∈ s.history := by simpa [List.take_left] using hx
                      have hae' : ae ∈ s.trace := List.mem_filterMap.mpr ⟨x, hx', hae⟩
                      rcases hInv.base.noOtherBarrierBumps ae hae' b hb (by rw [hbc]; trivial) with
                        ⟨_, _, _, _, _, rfl⟩ | ⟨bx0, tx0, _, _, htx0, _, rfl⟩
                      · simp only [Event.bump?, Option.mem_def, Option.some.injEq] at hb; subst hb; simp at hbc
                      · simp only [Event.bump?, Option.mem_def, Option.some.injEq] at hb; subst hb
                        simp only [Counter.phase.injEq, layoutCta, Cta.mk.injEq, List.cons.injEq,
                          and_true, true_and] at hbc
                        subst bx0
                        exact ⟨(mem_ctaRoster_iff L rank bx _).mpr ⟨⟨tx0, htx0⟩, rfl⟩, rfl⟩
                    · dsimp only; rw [take_append_old (Nat.succ_le_of_lt hALt)]; exact hACnt
                    · intro who hwho
                      obtain ⟨tx0, rfl⟩ := (mem_ctaRoster_iff L rank bx who).mp hwho
                      dsimp only; rw [List.take_left]
                      have hEqArr :
                          (s.trace.countP fun ae => decide (ae.1 = layoutThread rank bx tx0.val ∧
                            ae.2.bump? = some ⟨.phase (layoutCta rank bx) 1, .add, 1, .atomic .cta .release⟩)) =
                          Trace.arrivals s.trace (layoutThread rank bx tx0.val) (.phase (layoutCta rank bx) 1) := by
                        unfold Trace.arrivals
                        apply List.countP_congr
                        intro ae hae
                        simp only [decide_eq_true_eq]
                        constructor
                        · intro h; exact ⟨h.1, by simp [h.2]⟩
                        · rintro ⟨h1', h2'⟩
                          cases hb : ae.2.bump? with
                          | none => simp [hb] at h2'
                          | some b =>
                            simp only [hb, Option.map_some, Option.some.injEq] at h2'
                            rcases hInv.base.noOtherBarrierBumps ae hae b hb (by rw [h2']; trivial) with
                              ⟨_, _, _, _, _, rfl⟩ | ⟨bx0, tx1, _, _, _, _, rfl⟩
                            · simp only [Event.bump?, Option.some.injEq] at hb; subst hb; simp at h2'
                            · simp only [Event.bump?, Option.some.injEq] at hb; subst hb
                              simp only [Counter.phase.injEq, layoutCta, Cta.mk.injEq,
                                List.cons.injEq, and_true, true_and] at h2'
                              subst bx0
                              exact ⟨h1', rfl⟩
                      change 1 ≤ (s.trace.countP _)
                      rw [hEqArr, (hAllArr tx0).1]
                    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
                        Agent.cta?, layoutThread]
                  · intro idx x hi hx hAcc
                    by_cases hilt : idx < s.history.length
                    · rw [getElem?_append_old hilt] at hx; exact hAPre idx x col' hilt hx hAcc
                    · have hiEq : idx = s.history.length := by simp at hi; omega
                      subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
                · intro idx x tx'' hi hx hAcc
                  by_cases hilt : idx < s.history.length
                  · rw [getElem?_append_old hilt] at hx
                    have hNotW : ¬ cursorPred L rank cfg bx tx (fun pc => rankWaitedPC pc = Bool.true)
                        (s.pc (layoutThread rank bx tx)) := by rw [hPCWait]; simp [rankWaitedPC]
                    exact absurd hAcc (hInv.rankNoReadBeforeWait bx tx h1 h2 h3 hNotW idx x tx'' hilt hx)
                  · have hiEq : idx = s.history.length := by simp at hi; omega
                    subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
              · simp only [Function.update_of_ne hT] at hp
                obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hp
                refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
                · intro tx''
                  obtain ⟨hArr'', hCols⟩ := hAll tx''
                  refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
                  obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
                  refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
                  intro idx x hi hx hAcc
                  by_cases hilt : idx < s.history.length
                  · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
                  · have hiEq : idx = s.history.length := by simp at hi; omega
                    subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
                · intro idx x tx'' hi hx hAcc
                  by_cases hilt : idx < s.history.length
                  · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
                  · have hiEq : idx = s.history.length := by simp at hi; omega
                    subst hiEq; simp at hx; subst hx; exact absurd hAcc (hNoAcc _ _ _)
            · -- rankNoReadBeforeWait
              intro bx' tx' h1 h2 h3 hnot idx x tx'' hi hx hAcc
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self] at hnot
                exfalso; apply hnot; simp only [cursorPred]; split_ifs <;> rfl
              · simp only [Function.update_of_ne hT] at hnot
                by_cases hilt : idx < s.history.length
                · rw [getElem?_append_old hilt] at hx
                  exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot idx x tx'' hilt hx hAcc
                · have hiEq : idx = s.history.length := by simp at hi; omega
                  subst hiEq; simp at hx; subst hx; exact hNoAcc _ _ _ hAcc
            · -- rankAcc
              intro bx' tx' h1 h2 h3
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self]; simp only [cursorPred]; split_ifs <;> simp [rankAccValidPC]
              · simp only [Function.update_of_ne hT]; exact hInv.rankAcc bx' tx' h1 h2 h3
            · -- rankOut
              intro bx' tx' h1 h2 h3 hp
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
                simp only [Function.update_self] at hp; simp only [cursorPred, h3, ↓reduceIte] at hp
                simp [rankGlobalDonePC] at hp
              · simp only [Function.update_of_ne hT] at hp; exact hInv.rankOut bx' tx' h1 h2 h3 hp
            · -- accessClass
              intro x hx p k' m' hAcc
              simp only [List.mem_append, List.mem_singleton] at hx
              rcases hx with hx | rfl
              · exact hInv.accessClass x hx p k' m' hAcc
              · exact absurd hAcc (hNoAcc p k' m')
        | rankRedLoad i acc =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          have hW : cursorPred L rank cfg bx tx (fun pc => rankWaitedPC pc = Bool.true)
              (s.pc (layoutThread rank bx tx)) := by rw [hPCWait]; rfl
          obtain ⟨waitIdx, hWLt, _, hAllArr, _⟩ := hInv.rankWaitWitness bx tx hV.1 hV.2.1 htx hW
          have hIArr := (hAllArr ⟨i, hV.2.2.2⟩).1
          have hIDone : cursorPred L rank cfg bx i (rankShDonePC tx) (s.pc (layoutThread rank bx i)) := by
            cases hc : s.pc (layoutThread rank bx i) with
            | none => trivial
            | some cur =>
              cases cur with
              | ready pc' => rw [hc] at hIArr; exact rankArrived_imp_rankShDone hIArr tx
              | waiting h' t' k' =>
                rw [hc] at hIArr; intro pc' hV' hn'; exact rankArrived_imp_rankShDone (hIArr pc' hV' hn') tx
          have hShCell := hInv.rankShVal bx i tx hV.1 hV.2.1 hV.2.2.2 hV.2.2.1 hIDone
          have hAccOld : acc = ∑ j ∈ Finset.range i, L.threadRankCount bx j tx := by
            have ha := hInv.rankAcc bx tx hV.1 hV.2.1 htx
            rw [hPCWait] at ha; exact ha
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hInv.frame⟩
          · -- expShVal
            intro bx' tx' c' h1 h2 h3 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expShVal bx' tx' c' h1 h2 h3 hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, shRankAddr] at hAcc
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, shRankAddr] at hAcc
          · -- expAcc
            intro bx' tx' h1 h2
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expOut bx' tx' h1 h2 hp
          · -- rankTokVal
            intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
            apply hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankShVal
            intro bx' tx' c' h1 h2 h3 h4 hp
            apply hInv.rankShVal bx' tx' c' h1 h2 h3 h4
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            have hpOld : cursorPred L rank cfg bx' tx' (fun pc => rankArrivedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
              · simp only [Function.update_of_ne hT] at hp; exact hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hpOld
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            have hpOld : cursorPred L rank cfg bx' tx' (fun pc => rankWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
              · simp only [Function.update_of_ne hT] at hp; exact hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hpOld
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; exact hLt
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := by
              intro hT; obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hnot
              apply hnot; simp only [cursorPred]; split_ifs <;> rfl
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨_, hAddr, _⟩ := hAcc
              obtain ⟨_, rfl, _, rfl⟩ := shRankAddr_inj hAddr
              exact hneT rfl
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp only [cursorPred, hShCell, readNatOpt_nat]
              split_ifs with hlt
              · simp only [rankAccValidPC, Finset.sum_range_succ, hAccOld]
              · have hiEq : i + 1 = L.threads := by have := hV.2.2.2; omega
                simp only [rankAccValidPC, ← hiEq, Finset.sum_range_succ, hAccOld]
            · simp only [Function.update_of_ne hT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hp; simp only [cursorPred] at hp
              split_ifs at hp <;> simp [rankGlobalDonePC] at hp
            · simp only [Function.update_of_ne hT] at hp; exact hInv.rankOut bx' tx' h1 h2 h3 hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨rfl, rfl, rfl⟩ := hAcc
              exact ⟨rfl, or_skip2 (or_skip2 (Or.inr (Or.inl
                ⟨bx, tx, i, hV.1, hV.2.1, hV.2.2.1, hV.2.2.2, rfl, rfl, rfl⟩)))⟩
        | rankGlobalStore acc =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, rfl⟩ := hNext
          cases fire
          have hAccOld : acc = ∑ j ∈ Finset.range L.threads, L.threadRankCount bx j tx := by
            have ha := hInv.rankAcc bx tx hV.1 hV.2.1 htx
            rw [hPCWait] at ha; exact ha
          have hAccSpec : acc = L.specNumTokensPerRank
              ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks hV.2.2⟩ := by
            rw [hAccOld, fin_sum_eq_range_sum]
            set r : Fin L.numRanks := ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks hV.2.2⟩
            have hU := L.rank_unique hV.1 (L.rank_bx_bounds r).1 hV.2.2 (L.rank_col_lt_count r)
              (L.rank_decomp r).symm
            rw [hU.1, hU.2]
            exact L.sum_threadRankCount_eq_spec r
          have hCellOther : ∀ q, q ≠ numTokensPerRankAddr rank (L.rankBegin bx + tx) →
              ((k22Launch L rank cfg).cells.put s.mem (numTokensPerRankAddr rank (L.rankBegin bx + tx))
                (.of .nat acc)).cell q = s.mem.cell q :=
            fun q hq => canonicalCellWrites.read_other s.mem _ q _ hq
          have hCellSelf :
              ((k22Launch L rank cfg).cells.put s.mem (numTokensPerRankAddr rank (L.rankBegin bx + tx))
                (.of .nat acc)).cell (numTokensPerRankAddr rank (L.rankBegin bx + tx)) =
                .of .nat acc :=
            canonicalCellWrites.read_same s.mem _ _
          refine ⟨hBase', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · -- expShVal
            intro bx' tx' c' h1 h2 h3 hp
            dsimp only; rw [hCellOther _ (by simp [shExpertAddr, numTokensPerRankAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expShVal bx' tx' c' h1 h2 h3 hp
          · -- expArrWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.expArrWitness bx' tx' h1 h2 hp
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, numTokensPerRankAddr] at hAcc
          · -- expWaitWitness
            intro bx' tx' h1 h2 hp
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.expWaitWitness bx' tx' h1 h2 hp
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hExpArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shExpertAddr, numTokensPerRankAddr] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expNoReadBeforeWait
            intro bx' tx' h1 h2 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.expNoReadBeforeWait bx' tx' h1 h2 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- expAcc
            intro bx' tx' h1 h2
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT]; exact hInv.expAcc bx' tx' h1 h2
          · -- expOut
            intro bx' tx' h1 h2 hp
            dsimp only; rw [hCellOther _ (by simp [numTokensPerExpertAddr, numTokensPerRankAddr])]
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
              have := (layoutThread_inj heq).2.1; have := hV.1; omega
            simp only [Function.update_of_ne hneT] at hp
            exact hInv.expOut bx' tx' h1 h2 hp
          · -- rankTokVal
            intro bx' tx' ti c' h1 h2 h3 h4 h5 hp
            dsimp only; rw [hCellOther _ (by simp [isTokenInRankAddr, numTokensPerRankAddr])]
            apply hInv.rankTokVal bx' tx' ti c' h1 h2 h3 h4 h5
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankShVal
            intro bx' tx' c' h1 h2 h3 h4 hp
            dsimp only; rw [hCellOther _ (by simp [shRankAddr, numTokensPerRankAddr])]
            apply hInv.rankShVal bx' tx' c' h1 h2 h3 h4
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; trivial
            · simp only [Function.update_of_ne hT] at hp; exact hp
          · -- rankArrWitness
            intro bx' tx' h1 h2 h3 hp
            have hpOld : cursorPred L rank cfg bx' tx' (fun pc => rankArrivedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
              · simp only [Function.update_of_ne hT] at hp; exact hp
            obtain ⟨arrIdx, hLt, hAt, hCnt, hPre⟩ := hInv.rankArrWitness bx' tx' h1 h2 h3 hpOld
            refine ⟨arrIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt,
              by rw [take_append_old (Nat.succ_le_of_lt hLt)]; exact hCnt, ?_⟩
            intro idx x c' hi hx hAcc
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx; exact hPre idx x c' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx
              simp [oNew, Occurrence.access, Event.accesses, shRankAddr, numTokensPerRankAddr] at hAcc
          · -- rankWaitWitness
            intro bx' tx' h1 h2 h3 hp
            have hpOld : cursorPred L rank cfg bx' tx' (fun pc => rankWaitedPC pc = Bool.true)
                (s.pc (layoutThread rank bx' tx')) := by
              by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
              · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm; rw [hPCWait]; rfl
              · simp only [Function.update_of_ne hT] at hp; exact hp
            obtain ⟨wIdx, hLt, hAt, hAll, hPost⟩ := hInv.rankWaitWitness bx' tx' h1 h2 h3 hpOld
            refine ⟨wIdx, by simp; omega, by rw [getElem?_append_old hLt]; exact hAt, ?_, ?_⟩
            · intro tx''
              obtain ⟨hArr'', hCols⟩ := hAll tx''
              refine ⟨hRankArrPres bx' tx''.val hArr'', fun c' => ?_⟩
              obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols c'
              refine ⟨arrIdx, hALt, by rw [getElem?_append_old (Nat.lt_trans hALt hLt)]; exact hAAt, roundEdge_append hRE _, ?_⟩
              intro idx x hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPre idx x hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx
                simp [oNew, Occurrence.access, Event.accesses, shRankAddr, numTokensPerRankAddr] at hAcc
            · intro idx x tx'' hi hx hAcc
              by_cases hilt : idx < s.history.length
              · rw [getElem?_append_old hilt] at hx; exact hPost idx x tx'' hilt hx hAcc
              · have hiEq : idx = s.history.length := by simp at hi; omega
                subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankNoReadBeforeWait
            intro bx' tx' h1 h2 h3 hnot idx x tx'' hi hx hAcc
            have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := by
              intro hT; obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self] at hnot; exact hnot rfl
            simp only [Function.update_of_ne hneT] at hnot
            by_cases hilt : idx < s.history.length
            · rw [getElem?_append_old hilt] at hx
              exact hInv.rankNoReadBeforeWait bx' tx' h1 h2 h3 hnot idx x tx'' hilt hx hAcc
            · have hiEq : idx = s.history.length := by simp at hi; omega
              subst hiEq; simp at hx; subst hx; simp [oNew, Occurrence.access, Event.accesses] at hAcc
          · -- rankAcc
            intro bx' tx' h1 h2 h3
            by_cases hT : layoutThread rank bx' tx' = layoutThread rank bx tx
            · obtain ⟨_, rfl, rfl⟩ := layoutThread_inj hT.symm
              simp only [Function.update_self]; simp [cursorPred, rankAccValidPC]
            · simp only [Function.update_of_ne hT]; exact hInv.rankAcc bx' tx' h1 h2 h3
          · -- rankOut
            intro bx' tx' h1 h2 h3 hp
            by_cases hSelf : numTokensPerRankAddr rank (L.rankBegin bx' + tx') =
                numTokensPerRankAddr rank (L.rankBegin bx + tx)
            · simp only [numTokensPerRankAddr, Addr.mk.injEq, true_and] at hSelf
              obtain ⟨rfl, rfl⟩ := L.rank_unique h1 hV.1 h3 hV.2.2 hSelf
              dsimp only; rw [hCellSelf, hAccSpec]
            · dsimp only; rw [hCellOther _ hSelf]
              have hneT : layoutThread rank bx' tx' ≠ layoutThread rank bx tx := fun heq => by
                obtain ⟨_, rfl, rfl⟩ := layoutThread_inj heq; exact hSelf rfl
              simp only [Function.update_of_ne hneT] at hp
              exact hInv.rankOut bx' tx' h1 h2 h3 hp
          · -- accessClass
            intro x hx p k' m' hAcc
            simp only [List.mem_append, List.mem_singleton] at hx
            rcases hx with hx | rfl
            · exact hInv.accessClass x hx p k' m' hAcc
            · simp only [oNew, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
              obtain ⟨rfl, rfl, rfl⟩ := hAcc
              exact ⟨rfl, or_skip2 (or_skip2 (or_skip2
                ⟨bx, tx, hV.1, hV.2.1, hV.2.2, rfl, rfl, rfl⟩))⟩
          · -- frame
            intro p hnot
            dsimp only; rw [hCellOther p (fun heq => hnot (Or.inr (Or.inr (Or.inr (Or.inl
              ⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks hV.2.2, heq⟩)))))]
            exact hInv.frame p hnot

private theorem k22SyncInv_run (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState)
    {sched : Schedule} {f : Config K22PC}
    (hRun : Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched f) :
    K22SyncInv L rank cfg σ₀ f := by
  have go : ∀ {s u : Config K22PC} {cs}, Run (k22Launch L rank cfg) s cs u →
      K22SyncInv L rank cfg σ₀ s → K22SyncInv L rank cfg σ₀ u := by
    intro s u cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (k22SyncInv_step L rank cfg hDL85 σ₀ inv first)
  exact go hRun (k22SyncInv_init L rank cfg σ₀)

/-! ## 12. Positive S4 Correctness Theorems (Under Explicit `DL85CompilerBarrier cfg`) -/

/-- **Parametric K22 `DRF`:** under `DL85CompilerBarrier cfg`, every reachable run is data-race
free across ALL symbolic parameters (`numRanks`, `numTokens`, `numExperts`, `topK`, `threads`,
`expertsPerSM`, `ranksPerSM`, `topkIdx`) and any initial state `σ₀`. -/
theorem k22_drf (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState) :
    DRF (k22Launch L rank cfg) σ₀ := by
  intro sched f hRun
  have hInv := k22SyncInv_run L rank cfg hDL85 σ₀ hRun
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, hAx, hAy, hWr, _, hNoHB⟩
  have hjLt : j < f.history.length := by
    by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hy; cases hy
  have hiLt : i < f.history.length := Nat.lt_trans hij hjLt
  have hxMem : x ∈ f.history := List.mem_of_getElem? hx
  have hyMem : y ∈ f.history := List.mem_of_getElem? hy
  obtain ⟨rfl, hCx⟩ := hInv.accessClass x hxMem p k m hAx
  obtain ⟨rfl, hCy⟩ := hInv.accessClass y hyMem p k' m' hAy
  apply hNoHB
  rcases hCx with
    ⟨bx, tx, col, hbx, htx, hcol, rfl, rfl, hpx⟩ |
    ⟨bx, tx, i', hbx, htx, hi', rfl, rfl, hpx⟩ |
    ⟨bx, tx, hbx, htx, rfl, rfl, hpx⟩ |
    ⟨bx, tx, t, col, hbx1, hbx2, htx, htmem, hcol, rfl, rfl, hpx⟩ |
    ⟨bx, tx, col, hbx1, hbx2, htx, hcol, rfl, rfl, hpx⟩ |
    ⟨bx, tx, i', hbx1, hbx2, htx, hi', rfl, rfl, hpx⟩ |
    ⟨bx, tx, hbx1, hbx2, htx, rfl, rfl, hpx⟩
  · -- x writes `shExpertAddr rank bx tx col`
    rcases hCy with
      ⟨bx2, tx2, col2, _, _, _, hEq, _, hpy⟩ |
      ⟨bx2, tx2, i2, _, htx2, _, hEq, rfl, hpy⟩ |
      ⟨_, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, _, hEq, _, _⟩
    · obtain ⟨_, rfl, rfl, rfl⟩ := shExpertAddr_inj hEq
      exact po_hb hij hx hy hpx hpy
    · obtain ⟨_, rfl, rfl, rfl⟩ := shExpertAddr_inj hEq
      -- `y` is thread `col` reading `shExpertAddr rank bx tx col`, so thread `col` is past wait!
      have hColThreads : col < L.threads := Nat.lt_of_lt_of_le hcol (L.expertCount_le_threads bx)
      have hWaitPred : cursorPred L rank cfg bx col (fun pc => expWaitedPC pc = Bool.true)
          (f.pc (layoutThread rank bx col)) := by
        by_contra hnot
        exact hInv.expNoReadBeforeWait bx col hbx hColThreads hnot j y tx hjLt hy hAy
      obtain ⟨waitIdx, hWLt, hWAt, hAll, hPost⟩ := hInv.expWaitWitness bx col hbx hColThreads hWaitPred
      obtain ⟨_, hCols⟩ := hAll ⟨tx, htx⟩
      obtain ⟨arrIdx, hALt, hAAt, hRE, hPre⟩ := hCols col
      -- `i < arrIdx < waitIdx < j`, with `x` and `arrIdx` same thread `tx`, `RoundEdge arrIdx waitIdx`, `waitIdx` and `y` same thread `col`!
      have hiArr : i < arrIdx := hPre i x hiLt hx hAx
      have hWPost : waitIdx < j := hPost j y tx hjLt hy hAy
      obtain ⟨xA, hxA, hxAE⟩ := Option.bind_eq_some_iff.mp hAAt
      obtain ⟨xW, hxW, hxWE⟩ := Option.bind_eq_some_iff.mp hWAt
      have hxAProg : xA.program? = some (layoutThread rank bx tx) := by
        rcases hInv.base.histOwners xA (List.mem_of_getElem? hxA) with ⟨_, rfl⟩ | ⟨_, _, e, _, _, rfl, hAct⟩
        · simp [Occurrence.event?] at hxAE
        · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxAE
          have : e.actor = layoutThread rank bx tx := hxAE.1
          rw [← hAct, this]; rfl
      have hxWProg : xW.program? = some (layoutThread rank bx col) := by
        rcases hInv.base.histOwners xW (List.mem_of_getElem? hxW) with ⟨_, rfl⟩ | ⟨_, _, e, _, _, rfl, hAct⟩
        · simp [Occurrence.event?] at hxWE
        · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxWE
          have : e.actor = layoutThread rank bx col := hxWE.1
          rw [← hAct, this]; rfl
      exact Relation.TransGen.trans (po_hb hiArr hx hxA hpx hxAProg)
        (Relation.TransGen.trans (roundEdge_hb hRE) (po_hb hWPost hxW hy hxWProg hpy))
    all_goals simp [shExpertAddr, numTokensPerExpertAddr, isTokenInRankAddr, shRankAddr,
      numTokensPerRankAddr] at hEq
  · -- x reads `shExpertAddr rank bx i' tx` -> `y` must write it (since `k = .load`, so `k'.writes = true`)
    rcases hCy with
      ⟨bx2, tx2, col2, _, _, _, hEq, rfl, hpy⟩ |
      ⟨_, _, _, _, _, _, _, rfl, _⟩ |
      ⟨_, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, _, hEq, _, _⟩
    · -- Impossible! Read `i` occurs AFTER wait, write `j` occurs BEFORE arrival < wait!
      obtain ⟨_, rfl, rfl, rfl⟩ := shExpertAddr_inj hEq
      have hTxThreads : tx < L.threads := Nat.lt_of_lt_of_le htx (L.expertCount_le_threads bx)
      have hWaitPred : cursorPred L rank cfg bx tx (fun pc => expWaitedPC pc = Bool.true)
          (f.pc (layoutThread rank bx tx)) := by
        by_contra hnot
        exact hInv.expNoReadBeforeWait bx tx hbx hTxThreads hnot i x i' hiLt hx hAx
      obtain ⟨waitIdx, _, _, hAll, hPost⟩ := hInv.expWaitWitness bx tx hbx hTxThreads hWaitPred
      obtain ⟨_, hCols⟩ := hAll ⟨i', hi'⟩
      obtain ⟨arrIdx, hALt, _, _, hPre⟩ := hCols tx
      have h1 := hPost i x i' hiLt hx hAx
      have h2 := hPre j y hjLt hy hAy
      omega
    · simp [AccessKind.writes] at hWr
    all_goals simp [shExpertAddr, numTokensPerExpertAddr, isTokenInRankAddr, shRankAddr,
      numTokensPerRankAddr] at hEq
  · -- x writes `numTokensPerExpertAddr`
    rcases hCy with
      ⟨_, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, hEq, _, _⟩ |
      ⟨bx2, tx2, _, htx2, hEq, _, hpy⟩ | ⟨_, _, _, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, _, hEq, _, _⟩
    · simp [numTokensPerExpertAddr, shExpertAddr] at hEq
    · simp [numTokensPerExpertAddr, shExpertAddr] at hEq
    · simp only [numTokensPerExpertAddr, Addr.mk.injEq, true_and] at hEq
      obtain ⟨rfl, rfl⟩ := L.expert_unique htx htx2 hEq
      exact po_hb hij hx hy hpx hpy
    all_goals simp [numTokensPerExpertAddr, isTokenInRankAddr, shRankAddr, numTokensPerRankAddr] at hEq
  · -- x writes `isTokenInRankAddr`
    rcases hCy with
      ⟨_, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, hEq, _, _⟩ |
      ⟨bx2, tx2, t2, col2, hbx1', _, _, htmem2, hcol2, hEq, _, hpy⟩ |
      ⟨_, _, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, _, hEq, _, _⟩
    · simp [isTokenInRankAddr, shExpertAddr] at hEq
    · simp [isTokenInRankAddr, shExpertAddr] at hEq
    · simp [isTokenInRankAddr, numTokensPerExpertAddr] at hEq
    · obtain ⟨_, htEq, hrEq⟩ := isTokenInRankAddr_inj hEq
      obtain ⟨rfl, rfl⟩ := L.rank_unique hbx1 hbx1' hcol hcol2 hrEq
      have hm1 := (L.mem_stridedTokens tx t).mp htmem
      have hm2 := (L.mem_stridedTokens tx2 t2).mp htmem2
      have htxEq : tx = tx2 := by rw [htEq] at hm1; omega
      subst htxEq
      exact po_hb hij hx hy hpx hpy
    all_goals simp [isTokenInRankAddr, shRankAddr, numTokensPerRankAddr] at hEq
  · -- x writes `shRankAddr rank bx tx col`
    rcases hCy with
      ⟨_, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨bx2, tx2, col2, _, _, _, _, hEq, _, hpy⟩ |
      ⟨bx2, tx2, i2, _, _, _, _, hEq, rfl, hpy⟩ |
      ⟨_, _, _, _, _, hEq, _, _⟩
    · simp [shRankAddr, shExpertAddr] at hEq
    · simp [shRankAddr, shExpertAddr] at hEq
    · simp [shRankAddr, numTokensPerExpertAddr] at hEq
    · simp [shRankAddr, isTokenInRankAddr] at hEq
    · obtain ⟨_, rfl, rfl, rfl⟩ := shRankAddr_inj hEq
      exact po_hb hij hx hy hpx hpy
    · obtain ⟨_, rfl, rfl, rfl⟩ := shRankAddr_inj hEq
      have hColThreads : col < L.threads := Nat.lt_of_lt_of_le hcol (L.rankCount_le_threads bx)
      have hWaitPred : cursorPred L rank cfg bx col (fun pc => rankWaitedPC pc = Bool.true)
          (f.pc (layoutThread rank bx col)) := by
        by_contra hnot
        exact hInv.rankNoReadBeforeWait bx col hbx1 hbx2 hColThreads hnot j y tx hjLt hy hAy
      obtain ⟨waitIdx, _, hWAt, hAll, hPost⟩ := hInv.rankWaitWitness bx col hbx1 hbx2 hColThreads hWaitPred
      obtain ⟨_, hCols⟩ := hAll ⟨tx, htx⟩
      obtain ⟨arrIdx, _, hAAt, hRE, hPre⟩ := hCols col
      have hiArr : i < arrIdx := hPre i x hiLt hx hAx
      have hWPost : waitIdx < j := hPost j y tx hjLt hy hAy
      obtain ⟨xA, hxA, hxAE⟩ := Option.bind_eq_some_iff.mp hAAt
      obtain ⟨xW, hxW, hxWE⟩ := Option.bind_eq_some_iff.mp hWAt
      have hxAProg : xA.program? = some (layoutThread rank bx tx) := by
        rcases hInv.base.histOwners xA (List.mem_of_getElem? hxA) with ⟨_, rfl⟩ | ⟨_, _, e, _, _, rfl, hAct⟩
        · simp [Occurrence.event?] at hxAE
        · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxAE
          have : e.actor = layoutThread rank bx tx := hxAE.1
          rw [← hAct, this]; rfl
      have hxWProg : xW.program? = some (layoutThread rank bx col) := by
        rcases hInv.base.histOwners xW (List.mem_of_getElem? hxW) with ⟨_, rfl⟩ | ⟨_, _, e, _, _, rfl, hAct⟩
        · simp [Occurrence.event?] at hxWE
        · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hxWE
          have : e.actor = layoutThread rank bx col := hxWE.1
          rw [← hAct, this]; rfl
      exact Relation.TransGen.trans (po_hb hiArr hx hxA hpx hxAProg)
        (Relation.TransGen.trans (roundEdge_hb hRE) (po_hb hWPost hxW hy hxWProg hpy))
    · simp [shRankAddr, numTokensPerRankAddr] at hEq
  · -- x reads `shRankAddr rank bx i' tx`
    rcases hCy with
      ⟨_, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨bx2, tx2, col2, _, _, _, _, hEq, rfl, hpy⟩ |
      ⟨_, _, _, _, _, _, _, _, rfl, _⟩ |
      ⟨_, _, _, _, _, hEq, _, _⟩
    · simp [shRankAddr, shExpertAddr] at hEq
    · simp [shRankAddr, shExpertAddr] at hEq
    · simp [shRankAddr, numTokensPerExpertAddr] at hEq
    · simp [shRankAddr, isTokenInRankAddr] at hEq
    · obtain ⟨_, rfl, rfl, rfl⟩ := shRankAddr_inj hEq
      have hTxThreads : tx < L.threads := Nat.lt_of_lt_of_le htx (L.rankCount_le_threads bx)
      have hWaitPred : cursorPred L rank cfg bx tx (fun pc => rankWaitedPC pc = Bool.true)
          (f.pc (layoutThread rank bx tx)) := by
        by_contra hnot
        exact hInv.rankNoReadBeforeWait bx tx hbx1 hbx2 hTxThreads hnot i x i' hiLt hx hAx
      obtain ⟨waitIdx, _, _, hAll, hPost⟩ := hInv.rankWaitWitness bx tx hbx1 hbx2 hTxThreads hWaitPred
      obtain ⟨_, hCols⟩ := hAll ⟨i', hi'⟩
      obtain ⟨arrIdx, hALt, _, _, hPre⟩ := hCols tx
      have h1 := hPost i x i' hiLt hx hAx
      have h2 := hPre j y hjLt hy hAy
      omega
    · simp [AccessKind.writes] at hWr
    · simp [shRankAddr, numTokensPerRankAddr] at hEq
  · -- x writes `numTokensPerRankAddr`
    rcases hCy with
      ⟨_, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨_, _, _, _, _, _, _, hEq, _, _⟩ | ⟨_, _, _, _, _, _, _, hEq, _, _⟩ |
      ⟨bx2, tx2, hbx1', _, htx2, hEq, _, hpy⟩
    · simp [numTokensPerRankAddr, shExpertAddr] at hEq
    · simp [numTokensPerRankAddr, shExpertAddr] at hEq
    · simp [numTokensPerRankAddr, numTokensPerExpertAddr] at hEq
    · simp [numTokensPerRankAddr, isTokenInRankAddr] at hEq
    · simp [numTokensPerRankAddr, shRankAddr] at hEq
    · simp [numTokensPerRankAddr, shRankAddr] at hEq
    · simp only [numTokensPerRankAddr, Addr.mk.injEq, true_and] at hEq
      obtain ⟨rfl, rfl⟩ := L.rank_unique hbx1 hbx1' htx htx2 hEq
      exact po_hb hij hx hy hpx hpy

private theorem k22_emission_accessible (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) :
    h.event.AccessibleBy (fun _ => Bool.false) h.actor := by
  cases pc with
  | rankTokStore tokIdx col =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨_, rfl, _⟩ := hm
    exact accessible_global_own rank bx tx _ _
  | done => simp [k22Next] at hNext
  | expStore col =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨_, rfl, _⟩ := hm
    exact accessible_shExpert rank bx tx tx col
  | expRedLoad i acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨_, rfl, _⟩ := hm
    exact accessible_shExpert rank bx tx i tx
  | expGlobalStore acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨_, rfl, _⟩ := hm
    exact accessible_global_own rank bx tx _ _
  | rankShStore col =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨_, rfl, _⟩ := hm
    exact accessible_shRank rank bx tx tx col
  | rankRedLoad i acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨_, rfl, _⟩ := hm
    exact accessible_shRank rank bx tx i tx
  | rankGlobalStore acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨_, rfl, _⟩ := hm
    exact accessible_global_own rank bx tx _ _
  | expBarArrive | expBarWait | rankBarArrive | rankBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext
    obtain ⟨rfl, _, _⟩ := hNext
    intro kind p mode hm
    simp [Event.accesses, Bump.accesses] at hm

/-- Helper: `k22Launch` emits zero `.initiate` events (it has no asynchronous transfers). -/
private theorem k22_noInitiate (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {σ₀ : DistState} {sched : Schedule} {f : Config K22PC}
    (hRun : Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched f) :
    ∀ x ∈ f.trace, ∀ tr, x.2 ≠ .initiate tr := by
  intro x hx tr hEq
  have hClosed : (k22Launch L rank cfg).Closed (fun _ _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ _ _ _ _ _ _ _ _ => trivial⟩
  rcases Run.sources_within hClosed hRun x hx with ⟨e, he, rfl⟩ | ⟨e, tr', he, hInit, _⟩
  all_goals
    obtain ⟨a, pc, σ, h, t, k, _, hNext, hMem⟩ := he
    cases a with
    | thread c g tx =>
      cases c with
      | mk r pid =>
        cases pid with
        | nil => simp [k22Launch] at hNext
        | cons bx rest =>
          cases rest with
          | nil =>
            cases g with
            | zero =>
              simp only [k22Launch] at hNext
              split_ifs at hNext with cond
              · obtain ⟨hr, _, _⟩ := cond
                obtain ⟨rfl, _⟩ := k22Next_singleton_actor L rank cfg hNext
                simp only [List.mem_singleton] at hMem; subst hMem
                cases pc with
                | rankTokStore tokIdx col =>
                  by_cases hTok : tokIdx < (L.stridedTokens tx).length
                  · simp only [k22Next, hTok, ↓reduceDIte, Next.emitGroup.injEq] at hNext
                    obtain ⟨rfl, _, _⟩ := hNext
                    first | cases hEq | cases hInit
                  · simp [k22Next, hTok] at hNext
                | done => simp [k22Next] at hNext
                | _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  first | cases hEq | cases hInit
            | succ _ => simp [k22Launch] at hNext
          | cons _ _ => simp [k22Launch] at hNext
    | _ => simp [k22Launch] at hNext

private theorem k22_noInFlight_of_run (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {σ₀ : DistState} {sched : Schedule} {f : Config K22PC}
    (hRun : Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched f) (p : Addr) :
    ¬ InFlight f.trace p := by
  intro ⟨tr, hpend, _⟩
  unfold Transfer.pending at hpend
  have hZero : f.trace.countP (fun x => decide (x.2 = .initiate tr)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx; simp [k22_noInitiate L rank cfg hRun x hx tr]
  omega

/-- **Parametric K22 `¬ Fault`:** holds unconditionally for ALL symbolic parameters and ALL
barrier configurations `cfg` (even without DL-85 barriers, K22 never faults; dropping DL-85
causes data races and wrong output rather than a memory fault). -/
theorem k22_noFault (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg) (σ₀ : DistState) :
    ∀ sched f,
      Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched f →
      ¬ Fault (k22Launch L rank cfg) f := by
  intro sched f hRun hFault
  have hBase := k22BaseInv_run L rank cfg hRun
  have hNoIF := k22_noInFlight_of_run L rank cfg hRun
  rcases hFault with ⟨a, cursor, atPC, hNoStep, hNotBlocked⟩ | ⟨o, ho, _⟩
  · have hne : f.pc a ≠ none := by rw [atPC]; simp
    obtain ⟨bx, tx, hbx, htx, rfl⟩ := hBase.pcRange a hne
    cases cursor with
    | ready pc =>
      apply hNoStep
      refine ⟨_, step.segment atPC rfl rfl (fun p hp => by simp [k22Launch, k22EmptySeg] at hp) rfl⟩
    | waiting h t k =>
      have hCur := hBase.validCur bx tx hbx htx
      rw [atPC] at hCur
      obtain ⟨pc, hV, hNext⟩ := hCur
      obtain ⟨rfl, hAct⟩ := k22Next_singleton_actor L rank cfg hNext
      have hAcc := k22_emission_accessible L rank cfg hV hNext
      have hOwned : ∀ x ∈ [h], x.actor.within (layoutThread rank bx tx) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx; rw [hAct]; rfl
      have hNoPendFence : ¬ PendingFence f.toMachine h := by
        rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hBase.pendingNil] at ho
      -- Either `h` fires immediately, or `h` is a blocked `.wait`!
      cases pc with
      | expBarWait =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext
        obtain ⟨rfl, _, _⟩ := hNext
        by_cases hEn : 1 * L.threads ≤
            Counter.value (k22Launch L rank cfg).initialCount f.trace (.phase (layoutCta rank bx) 0)
        · apply hNoStep
          refine ⟨_, step.fire atPC hOwned
            (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence
              (.wait _ _ _ _ _ _ rfl hEn) (.nil _))⟩
        · apply hNotBlocked
          refine ⟨hOwned, [], _, [], f.toMachine, [], rfl, .nil _, hAcc,
            fun _ p _ _ => hNoIF p, Or.inr ⟨_, _, _, _, _, rfl, rfl, rfl, hEn⟩⟩
      | rankBarWait =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext
        obtain ⟨rfl, _, _⟩ := hNext
        by_cases hEn : 1 * L.threads ≤
            Counter.value (k22Launch L rank cfg).initialCount f.trace (.phase (layoutCta rank bx) 1)
        · apply hNoStep
          refine ⟨_, step.fire atPC hOwned
            (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence
              (.wait _ _ _ _ _ _ rfl hEn) (.nil _))⟩
        · apply hNotBlocked
          refine ⟨hOwned, [], _, [], f.toMachine, [], rfl, .nil _, hAcc,
            fun _ p _ _ => hNoIF p, Or.inr ⟨_, _, _, _, _, rfl, rfl, rfl, hEn⟩⟩
      | expStore col =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.store _ _ _ _) (.nil _))⟩
      | expBarArrive =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.bump _ _ _ (fun _ => rfl)) (.nil _))⟩
      | expRedLoad i acc =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.load _ _ _) (.nil _))⟩
      | expGlobalStore acc =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.store _ _ _ _) (.nil _))⟩
      | rankTokStore tokIdx col =>
        simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
        obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.store _ _ _ _) (.nil _))⟩
      | rankShStore col =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.store _ _ _ _) (.nil _))⟩
      | rankBarArrive =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.bump _ _ _ (fun _ => rfl)) (.nil _))⟩
      | rankRedLoad i acc =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.load _ _ _) (.nil _))⟩
      | rankGlobalStore acc =>
        simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
        exact hNoStep ⟨_, step.fire atPC hOwned
          (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence (.store _ _ _ _) (.nil _))⟩
      | done => simp [k22Next] at hNext
  · simp [hBase.pendingNil] at ho

/-! ## 13. Liveness (`CanCompleteFromEveryPrefix` & `Completes`) -/

private theorem run_trans {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (r₁ : Run l s cs₁ t) (r₂ : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction r₁ with
  | nil => exact r₂
  | cons first _ ih => exact .cons first (ih r₂)

/-- Remaining step fuel of a `K22PC` (counts `segment` + `fire` steps to `none`). -/
private def pcFuel (L : LayoutParams) (bx tx : Nat) : K22PC → Nat
  | .expStore col => 2 * (L.expertCount bx - col) + 2 * (L.threads + 5)
  | .expBarArrive => 2 * (L.threads + 4)
  | .expBarWait => 2 * (L.threads + 3)
  | .expRedLoad i _ => 2 * (L.threads - i) + 4
  | .expGlobalStore _ => 3
  | .rankTokStore tokIdx col =>
      2 * (((L.stridedTokens tx).length - 1 - tokIdx) * L.rankCount bx + (L.rankCount bx - col)) +
      2 * (L.rankCount bx + L.threads + 6)
  | .rankShStore col => 2 * (L.rankCount bx - col) + 2 * (L.threads + 5)
  | .rankBarArrive => 2 * (L.threads + 4)
  | .rankBarWait => 2 * (L.threads + 3)
  | .rankRedLoad i _ => 2 * (L.threads - i) + 4
  | .rankGlobalStore _ => 3
  | .done => 1

private theorem pcFuel_cont_lt (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {bx tx : Nat} {pc : K22PC} (hV : ValidPC L cfg bx tx pc) {h t k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h t k) (vs : List (Option MemCell)) :
    pcFuel L bx tx (k vs) < pcFuel L bx tx pc := by
  cases pc with
  | expStore col =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> simp only [pcFuel] <;> have := hV.2 <;> omega
  | expBarArrive =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    simp [pcFuel]
  | expBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> simp only [pcFuel] <;> omega
  | expRedLoad i acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> simp only [pcFuel] <;> have := hV.2.2 <;> omega
  | expGlobalStore acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    simp [pcFuel]
  | rankTokStore tokIdx col =>
    simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
    obtain ⟨_, _, rfl⟩ := hNext
    dsimp only
    have hTok := hV.2.2.1
    have hCol := hV.2.2.2
    split_ifs with h1 h2
    · simp only [pcFuel]; omega
    · simp only [pcFuel]
      have hMul : ((L.stridedTokens tx).length - 1 - tokIdx) * L.rankCount bx =
          ((L.stridedTokens tx).length - 1 - (tokIdx + 1)) * L.rankCount bx + L.rankCount bx := by
        have hEq : (L.stridedTokens tx).length - 1 - tokIdx =
            ((L.stridedTokens tx).length - 1 - (tokIdx + 1)) + 1 := by omega
        rw [hEq, Nat.add_mul, Nat.one_mul]
      omega
    · simp only [pcFuel]; omega
  | rankShStore col =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> simp only [pcFuel] <;> have := hV.2.2 <;> omega
  | rankBarArrive =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    simp [pcFuel]
  | rankBarWait =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> simp only [pcFuel] <;> omega
  | rankRedLoad i acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    dsimp only; split_ifs <;> simp only [pcFuel] <;> have := hV.2.2.2 <;> omega
  | rankGlobalStore acc =>
    simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨_, _, rfl⟩ := hNext
    simp [pcFuel]
  | done => simp [k22Next] at hNext

/-- Fuel of a cursor (strictly decreases on every `segment` or `fire` step!). -/
private noncomputable def cursorFuel (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx : Nat) : Option (Cursor K22PC) → Nat
  | none => 0
  | some (.ready pc) => 2 * pcFuel L bx tx pc
  | some (.waiting h t k) =>
      if hex : ∃ pc, ValidPC L cfg bx tx pc ∧ k22Next L rank cfg bx tx pc = .emitGroup h t k then
        2 * pcFuel L bx tx hex.choose - 1
      else 0

private def isPreBarrier (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (bx tx : Nat) (cur : Option (Cursor K22PC)) : Prop :=
  if bx < L.smBegin then
    ¬ cursorPred L rank cfg bx tx (fun pc => expArrivedPC pc = Bool.true) cur
  else
    ¬ cursorPred L rank cfg bx tx (fun pc => rankArrivedPC pc = Bool.true) cur

private noncomputable def totalPreBarFuel (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (s : Config K22PC) : Nat :=
  ∑ bx : Fin L.numSMs, ∑ tx : Fin L.threads,
    let cur := s.pc (layoutThread rank bx.val tx.val)
    if isPreBarrier L rank cfg bx.val tx.val cur then cursorFuel L rank cfg bx.val tx.val cur else 0

private noncomputable def totalAllFuel (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (s : Config K22PC) : Nat :=
  ∑ bx : Fin L.numSMs, ∑ tx : Fin L.threads,
    cursorFuel L rank cfg bx.val tx.val (s.pc (layoutThread rank bx.val tx.val))

private theorem k22_step_preBarrier (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {σ₀ : DistState} {sched : Schedule} {s : Config K22PC}
    (hRun : Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched s)
    {bx tx : Nat} (hbx : bx < L.numSMs) (htx : tx < L.threads)
    (hPre : isPreBarrier L rank cfg bx tx (s.pc (layoutThread rank bx tx))) :
    ∃ s', step (k22Launch L rank cfg) s (.agent (layoutThread rank bx tx)) s' ∧
      totalPreBarFuel L rank cfg s' < totalPreBarFuel L rank cfg s := by
  have hBase := k22BaseInv_run L rank cfg hRun
  have hNoIF := k22_noInFlight_of_run L rank cfg hRun
  have hCurV := hBase.validCur bx tx hbx htx
  have hSumDec : ∀ (s' : Config K22PC),
      (∀ a, a ≠ layoutThread rank bx tx → s'.pc a = s.pc a) →
      (if isPreBarrier L rank cfg bx tx (s'.pc (layoutThread rank bx tx)) then
        cursorFuel L rank cfg bx tx (s'.pc (layoutThread rank bx tx)) else 0) <
      (if isPreBarrier L rank cfg bx tx (s.pc (layoutThread rank bx tx)) then
        cursorFuel L rank cfg bx tx (s.pc (layoutThread rank bx tx)) else 0) →
      totalPreBarFuel L rank cfg s' < totalPreBarFuel L rank cfg s := by
    intro s' hOther hLt
    unfold totalPreBarFuel
    apply Finset.sum_lt_sum
    · intro bx' _
      apply Finset.sum_le_sum
      intro tx' _
      by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
      · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq; subst h1; subst h2; exact Nat.le_of_lt hLt
      · rw [hOther _ hEq]
    · refine ⟨⟨bx, hbx⟩, Finset.mem_univ _, ?_⟩
      apply Finset.sum_lt_sum
      · intro tx' _
        by_cases hEq : layoutThread rank bx tx'.val = layoutThread rank bx tx
        · obtain ⟨_, _, h2⟩ := layoutThread_inj hEq; subst h2; exact Nat.le_of_lt hLt
        · rw [hOther _ hEq]
      · exact ⟨⟨tx, htx⟩, Finset.mem_univ _, hLt⟩
  cases hpc : s.pc (layoutThread rank bx tx) with
  | none =>
    simp [isPreBarrier, hpc, cursorPred] at hPre
  | some cur =>
    cases cur with
    | ready pc =>
      rw [hpc] at hCurV
      have hStep : step (k22Launch L rank cfg) s (.agent (layoutThread rank bx tx))
          { s with
            history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
            pc := Function.update s.pc (layoutThread rank bx tx)
              (((k22Launch L rank cfg).program (layoutThread rank bx tx)).next pc s.mem).cursor } :=
        step.segment hpc rfl rfl (fun p hp => by simp [k22Launch, k22EmptySeg] at hp) rfl
      refine ⟨_, hStep, hSumDec _ (fun a ha => Function.update_of_ne ha _ _) ?_⟩
      simp only [Function.update_self, hPre, ↓reduceIte, k22Launch_program_next L rank cfg hbx htx]
      cases hn : k22Next L rank cfg bx tx pc with
      | finish =>
        have hDone : pc = .done := by
          cases pc with
          | done => rfl
          | rankTokStore _ _ => simp [k22Next, hCurV.2.2.1] at hn
          | _ => simp [k22Next] at hn
        subst hDone; simp [isPreBarrier, hpc, cursorPred, expArrivedPC, rankArrivedPC] at hPre
      | emitGroup h t k =>
        have hEx : ∃ pc', ValidPC L cfg bx tx pc' ∧ k22Next L rank cfg bx tx pc' = .emitGroup h t k :=
          ⟨pc, hCurV, hn⟩
        have hChoose : hEx.choose = pc :=
          k22Next_same_emission_eq_pc L rank cfg hEx.choose_spec.1 hCurV hEx.choose_spec.2 hn
        have hPos : 0 < pcFuel L bx tx pc := by cases pc <;> simp [pcFuel]
        split_ifs with hPre'
        · simp only [Next.cursor, cursorFuel, hEx, ↓reduceDIte, hChoose, hpc]
          omega
        · simp only [cursorFuel, hpc]; omega
    | waiting h t k =>
      rw [hpc] at hCurV
      obtain ⟨pc, hV, hNext⟩ := hCurV
      obtain ⟨rfl, hAct⟩ := k22Next_singleton_actor L rank cfg hNext
      have hAcc := k22_emission_accessible L rank cfg hV hNext
      have hOwned : ∀ x ∈ [h], x.actor.within (layoutThread rank bx tx) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx; rw [hAct]; rfl
      have hNoPendFence : ¬ PendingFence s.toMachine h := by
        rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hBase.pendingNil] at ho
      have hNotWait : pc ≠ .expBarWait ∧ pc ≠ .rankBarWait := by
        constructor
        · rintro rfl
          have : bx < L.smBegin := hV.1
          simp only [isPreBarrier, this, ↓reduceIte, hpc] at hPre
          exact hPre ((cursorPred_waiting_iff L rank cfg hV hNext _).mpr rfl)
        · rintro rfl
          have : ¬ bx < L.smBegin := Nat.not_lt_of_ge hV.1
          simp only [isPreBarrier, this, ↓reduceIte, hpc] at hPre
          exact hPre ((cursorPred_waiting_iff L rank cfg hV hNext _).mpr rfl)
      have hFire : ∃ mem pend v, Fire (k22Launch L rank cfg) s.toMachine h mem pend v := by
        cases pc with
        | expBarWait => exact absurd rfl hNotWait.1
        | rankBarWait => exact absurd rfl hNotWait.2
        | done => simp [k22Next] at hNext
        | expStore _ =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
          exact ⟨_, _, _, .store _ _ _ _⟩
        | expBarArrive =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
          exact ⟨_, _, _, .bump _ _ _ (fun _ => rfl)⟩
        | expRedLoad _ _ =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
          exact ⟨_, _, _, .load _ _ _⟩
        | expGlobalStore _ =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
          exact ⟨_, _, _, .store _ _ _ _⟩
        | rankTokStore _ _ =>
          simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
          obtain ⟨rfl, _, _⟩ := hNext; exact ⟨_, _, _, .store _ _ _ _⟩
        | rankShStore _ =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
          exact ⟨_, _, _, .store _ _ _ _⟩
        | rankBarArrive =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
          exact ⟨_, _, _, .bump _ _ _ (fun _ => rfl)⟩
        | rankRedLoad _ _ =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
          exact ⟨_, _, _, .load _ _ _⟩
        | rankGlobalStore _ =>
          simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
          exact ⟨_, _, _, .store _ _ _ _⟩
      obtain ⟨mem, pend, v, fire⟩ := hFire
      have hStep := step.fire hpc hOwned
        (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence fire (.nil _))
      refine ⟨_, hStep, hSumDec _ (fun a ha => Function.update_of_ne ha _ _) ?_⟩
      simp only [Function.update_self, hPre, ↓reduceIte]
      have hEx : ∃ pc', ValidPC L cfg bx tx pc' ∧ k22Next L rank cfg bx tx pc' = .emitGroup h [] k :=
        ⟨pc, hV, hNext⟩
      have hChoose : hEx.choose = pc :=
        k22Next_same_emission_eq_pc L rank cfg hEx.choose_spec.1 hV hEx.choose_spec.2 hNext
      have hLt := pcFuel_cont_lt L rank cfg hV hNext [v]
      have hPos : 0 < pcFuel L bx tx pc := by cases pc <;> simp [pcFuel]
      split_ifs with hPre'
      · simp only [cursorFuel, hpc, hEx, ↓reduceDIte, hChoose]; omega
      · simp only [cursorFuel, hpc, hEx, ↓reduceDIte, hChoose]; omega

private theorem k22_drain_preBarrier (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {σ₀ : DistState} :
    ∀ n {sched : Schedule} {s : Config K22PC},
      Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched s →
      totalPreBarFuel L rank cfg s ≤ n →
      ∃ rest t, Run (k22Launch L rank cfg) s rest t ∧
        ∀ (bx : Fin L.numSMs) (tx : Fin L.threads),
          ¬ isPreBarrier L rank cfg bx.val tx.val (t.pc (layoutThread rank bx.val tx.val)) := by
  intro n
  induction n with
  | zero =>
    intro sched s hRun hLe
    refine ⟨[], s, .nil _, fun bx tx hPre => ?_⟩
    obtain ⟨_, _, hLt⟩ := k22_step_preBarrier L rank cfg hRun bx.isLt tx.isLt hPre
    omega
  | succ n ih =>
    intro sched s hRun hLe
    by_cases hAll : ∀ (bx : Fin L.numSMs) (tx : Fin L.threads),
        ¬ isPreBarrier L rank cfg bx.val tx.val (s.pc (layoutThread rank bx.val tx.val))
    · exact ⟨[], s, .nil _, hAll⟩
    · push Not at hAll
      obtain ⟨bx, tx, hPre⟩ := hAll
      obtain ⟨s', hStep, hLt⟩ := k22_step_preBarrier L rank cfg hRun bx.isLt tx.isLt hPre
      have hRun' := run_trans hRun (.cons hStep (.nil _))
      obtain ⟨rest, t, hRest, hDone⟩ := ih hRun' (by omega)
      exact ⟨_ :: rest, t, .cons hStep hRest, hDone⟩

private theorem k22_drain_all (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (hDL85 : DL85CompilerBarrier cfg) {σ₀ : DistState} :
    ∀ n {sched : Schedule} {s : Config K22PC},
      Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched s →
      (∀ (bx : Fin L.numSMs) (tx : Fin L.threads),
        ¬ isPreBarrier L rank cfg bx.val tx.val (s.pc (layoutThread rank bx.val tx.val))) →
      totalAllFuel L rank cfg s ≤ n →
      ∃ rest g, Run (k22Launch L rank cfg) s rest g ∧ Complete g := by
  intro n
  induction n with
  | zero =>
    intro sched s hRun _ hLe
    have hBase := k22BaseInv_run L rank cfg hRun
    refine ⟨[], s, .nil _, ⟨?_, by simp [hBase.pendingNil]⟩⟩
    intro a
    by_contra hne
    obtain ⟨bx, tx, hbx, htx, rfl⟩ := hBase.pcRange a hne
    have hCurV := hBase.validCur bx tx hbx htx
    have hZero : cursorFuel L rank cfg bx tx (s.pc (layoutThread rank bx tx)) = 0 := by
      have h1 : cursorFuel L rank cfg bx tx (s.pc (layoutThread rank bx tx)) ≤
          totalAllFuel L rank cfg s := by
        unfold totalAllFuel
        calc cursorFuel L rank cfg bx tx (s.pc (layoutThread rank bx tx))
            ≤ ∑ tx' : Fin L.threads, cursorFuel L rank cfg bx tx'.val (s.pc (layoutThread rank bx tx'.val)) :=
              Finset.single_le_sum
                (f := fun tx' : Fin L.threads => cursorFuel L rank cfg bx tx'.val (s.pc (layoutThread rank bx tx'.val)))
                (fun _ _ => Nat.zero_le _) (Finset.mem_univ (⟨tx, htx⟩ : Fin L.threads))
          _ ≤ _ := Finset.single_le_sum
              (f := fun bx' : Fin L.numSMs => ∑ tx' : Fin L.threads,
                cursorFuel L rank cfg bx'.val tx'.val (s.pc (layoutThread rank bx'.val tx'.val)))
              (fun _ _ => Nat.zero_le _) (Finset.mem_univ (⟨bx, hbx⟩ : Fin L.numSMs))
      omega
    cases hpc : s.pc (layoutThread rank bx tx) with
    | none => exact hne hpc
    | some cur =>
      rw [hpc] at hCurV hZero
      cases cur with
      | ready pc =>
        have hPos : 0 < pcFuel L bx tx pc := by cases pc <;> simp [pcFuel]
        simp only [cursorFuel] at hZero; omega
      | waiting h t k =>
        obtain ⟨pc, hV, hNext⟩ := hCurV
        have hEx : ∃ pc', ValidPC L cfg bx tx pc' ∧ k22Next L rank cfg bx tx pc' = .emitGroup h t k :=
          ⟨pc, hV, hNext⟩
        have hPos : 0 < pcFuel L bx tx hEx.choose := by
          cases hEx.choose <;> simp [pcFuel]
        simp only [cursorFuel, hEx, ↓reduceDIte] at hZero; omega
  | succ n ih =>
    intro sched s hRun hPost hLe
    have hBase := k22BaseInv_run L rank cfg hRun
    have hNoIF := k22_noInFlight_of_run L rank cfg hRun
    by_cases hDone : ∀ a, s.pc a = none
    · exact ⟨[], s, .nil _, ⟨hDone, by simp [hBase.pendingNil]⟩⟩
    · push Not at hDone
      obtain ⟨a, hne⟩ := hDone
      obtain ⟨bx, tx, hbx, htx, rfl⟩ := hBase.pcRange a hne
      have hCurV := hBase.validCur bx tx hbx htx
      have hPostPres : ∀ (s' : Config K22PC),
          (∀ b, b ≠ layoutThread rank bx tx → s'.pc b = s.pc b) →
          ¬ isPreBarrier L rank cfg bx tx (s'.pc (layoutThread rank bx tx)) →
          ∀ (bx' : Fin L.numSMs) (tx' : Fin L.threads),
            ¬ isPreBarrier L rank cfg bx'.val tx'.val (s'.pc (layoutThread rank bx'.val tx'.val)) := by
        intro s' hOther hSelf bx' tx'
        by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
        · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq; subst h1; subst h2; exact hSelf
        · rw [hOther _ hEq]; exact hPost bx' tx'
      have hSumDec : ∀ (s' : Config K22PC),
          (∀ b, b ≠ layoutThread rank bx tx → s'.pc b = s.pc b) →
          cursorFuel L rank cfg bx tx (s'.pc (layoutThread rank bx tx)) <
          cursorFuel L rank cfg bx tx (s.pc (layoutThread rank bx tx)) →
          totalAllFuel L rank cfg s' < totalAllFuel L rank cfg s := by
        intro s' hOther hLt
        unfold totalAllFuel
        apply Finset.sum_lt_sum
        · intro bx' _
          apply Finset.sum_le_sum
          intro tx' _
          by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
          · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq; subst h1; subst h2; exact Nat.le_of_lt hLt
          · rw [hOther _ hEq]
        · refine ⟨⟨bx, hbx⟩, Finset.mem_univ _, ?_⟩
          apply Finset.sum_lt_sum
          · intro tx' _
            by_cases hEq : layoutThread rank bx tx'.val = layoutThread rank bx tx
            · obtain ⟨_, _, h2⟩ := layoutThread_inj hEq; subst h2; exact Nat.le_of_lt hLt
            · rw [hOther _ hEq]
          · exact ⟨⟨tx, htx⟩, Finset.mem_univ _, hLt⟩
      cases hpc : s.pc (layoutThread rank bx tx) with
      | none => exact absurd hpc hne
      | some cur =>
        rw [hpc] at hCurV
        cases cur with
        | ready pc =>
          have hStep : step (k22Launch L rank cfg) s (.agent (layoutThread rank bx tx))
              { s with
                history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
                pc := Function.update s.pc (layoutThread rank bx tx)
                  (((k22Launch L rank cfg).program (layoutThread rank bx tx)).next pc s.mem).cursor } :=
            step.segment hpc rfl rfl (fun p hp => by simp [k22Launch, k22EmptySeg] at hp) rfl
          have hPostSelf : ¬ isPreBarrier L rank cfg bx tx
              ((((k22Launch L rank cfg).program (layoutThread rank bx tx)).next pc s.mem).cursor) := by
            have hOld := hPost ⟨bx, hbx⟩ ⟨tx, htx⟩
            unfold isPreBarrier at hOld ⊢
            split_ifs at hOld ⊢ with hlt
            · rw [not_not] at hOld ⊢
              have hEq := cursorPred_update_segment L rank cfg hbx htx hpc hCurV
                (fun pc => expArrivedPC pc = Bool.true) rfl (bx' := bx) (tx' := tx)
              simp only [Function.update_self] at hEq
              exact hEq.mpr hOld
            · rw [not_not] at hOld ⊢
              have hEq := cursorPred_update_segment L rank cfg hbx htx hpc hCurV
                (fun pc => rankArrivedPC pc = Bool.true) rfl (bx' := bx) (tx' := tx)
              simp only [Function.update_self] at hEq
              exact hEq.mpr hOld
          have hFuelLt : cursorFuel L rank cfg bx tx
              ((((k22Launch L rank cfg).program (layoutThread rank bx tx)).next pc s.mem).cursor) <
              cursorFuel L rank cfg bx tx (some (.ready pc)) := by
            rw [k22Launch_program_next L rank cfg hbx htx]
            have hPos : 0 < pcFuel L bx tx pc := by cases pc <;> simp [pcFuel]
            cases hn : k22Next L rank cfg bx tx pc with
            | finish => simp [Next.cursor, cursorFuel]; omega
            | emitGroup h t k =>
              have hEx : ∃ pc', ValidPC L cfg bx tx pc' ∧ k22Next L rank cfg bx tx pc' = .emitGroup h t k :=
                ⟨pc, hCurV, hn⟩
              have hChoose : hEx.choose = pc :=
                k22Next_same_emission_eq_pc L rank cfg hEx.choose_spec.1 hCurV hEx.choose_spec.2 hn
              simp only [Next.cursor, cursorFuel, hEx, ↓reduceDIte, hChoose]; omega
          have hLt := hSumDec
            { s with
              history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
              pc := Function.update s.pc (layoutThread rank bx tx)
                (((k22Launch L rank cfg).program (layoutThread rank bx tx)).next pc s.mem).cursor }
            (fun b hb => Function.update_of_ne hb _ _) (by simpa [hpc] using hFuelLt)
          have hRun' := run_trans hRun (.cons hStep (.nil _))
          obtain ⟨rest, g, hRest, hComp⟩ :=
            ih hRun' (hPostPres _ (fun b hb => Function.update_of_ne hb _ _) (by simpa using hPostSelf)) (by omega)
          exact ⟨_ :: rest, g, .cons hStep hRest, hComp⟩
        | waiting h t k =>
          obtain ⟨pc, hV, hNext⟩ := hCurV
          obtain ⟨rfl, hAct⟩ := k22Next_singleton_actor L rank cfg hNext
          have hAcc := k22_emission_accessible L rank cfg hV hNext
          have hOwned : ∀ x ∈ [h], x.actor.within (layoutThread rank bx tx) := by
            intro x hx; simp only [List.mem_singleton] at hx; subst hx; rw [hAct]; rfl
          have hNoPendFence : ¬ PendingFence s.toMachine h := by
            rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hBase.pendingNil] at ho
          have hFire : ∃ mem pend v, Fire (k22Launch L rank cfg) s.toMachine h mem pend v := by
            cases pc with
            | done => simp [k22Next] at hNext
            | expBarWait =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              have hSum := counterValue_phase_eq_sum L rank cfg hBase (Or.inl ⟨rfl, hV.1⟩)
              have hEn : 1 * L.threads ≤
                  Counter.value (k22Launch L rank cfg).initialCount s.trace (.phase (layoutCta rank bx) 0) := by
                rw [hSum, Nat.one_mul]
                have hEach : ∀ tx' : Fin L.threads,
                    Trace.arrivals s.trace (layoutThread rank bx tx'.val) (.phase (layoutCta rank bx) 0) = 1 := by
                  intro tx'
                  have hNP := hPost ⟨bx, hbx⟩ tx'
                  simp only [isPreBarrier, hV.1, ↓reduceIte, not_not] at hNP
                  rw [hBase.expArrCount bx tx'.val hV.1 tx'.isLt]
                  simp [hNP, hDL85.expertSyncInserted]
                simp [hEach]
              exact ⟨_, _, _, .wait _ _ _ _ _ _ rfl hEn⟩
            | rankBarWait =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              have hSum := counterValue_phase_eq_sum L rank cfg hBase (Or.inr ⟨rfl, hV.1, hV.2.1⟩)
              have hEn : 1 * L.threads ≤
                  Counter.value (k22Launch L rank cfg).initialCount s.trace (.phase (layoutCta rank bx) 1) := by
                rw [hSum, Nat.one_mul]
                have hEach : ∀ tx' : Fin L.threads,
                    Trace.arrivals s.trace (layoutThread rank bx tx'.val) (.phase (layoutCta rank bx) 1) = 1 := by
                  intro tx'
                  have hNP := hPost ⟨bx, hbx⟩ tx'
                  have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hV.1
                  simp only [isPreBarrier, hnot, ↓reduceIte, not_not] at hNP
                  rw [hBase.rankArrCount bx tx'.val hV.1 hV.2.1 tx'.isLt]
                  simp [hNP, hDL85.rankSyncInserted]
                simp [hEach]
              exact ⟨_, _, _, .wait _ _ _ _ _ _ rfl hEn⟩
            | expStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _⟩
            | expBarArrive =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .bump _ _ _ (fun _ => rfl)⟩
            | expRedLoad _ _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .load _ _ _⟩
            | expGlobalStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _⟩
            | rankTokStore _ _ =>
              simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, _⟩ := hNext; exact ⟨_, _, _, .store _ _ _ _⟩
            | rankShStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _⟩
            | rankBarArrive =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .bump _ _ _ (fun _ => rfl)⟩
            | rankRedLoad _ _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .load _ _ _⟩
            | rankGlobalStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _⟩
          obtain ⟨mem, pend, v, fire⟩ := hFire
          have hStep := step.fire hpc hOwned
            (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence fire (.nil _))
          have hPostSelf : ¬ isPreBarrier L rank cfg bx tx (some (.ready (k [v]))) := by
            have hOld := hPost ⟨bx, hbx⟩ ⟨tx, htx⟩
            unfold isPreBarrier at hOld ⊢
            split_ifs at hOld ⊢ with hlt
            · rw [not_not] at hOld ⊢
              rw [hpc] at hOld
              exact expArrived_mono_step L rank cfg hV hNext [v] ((cursorPred_waiting_iff L rank cfg hV hNext _).mp hOld)
            · rw [not_not] at hOld ⊢
              rw [hpc] at hOld
              exact rankArrived_mono_step L rank cfg hV hNext [v] ((cursorPred_waiting_iff L rank cfg hV hNext _).mp hOld)
          have hEx : ∃ pc', ValidPC L cfg bx tx pc' ∧ k22Next L rank cfg bx tx pc' = .emitGroup h [] k :=
            ⟨pc, hV, hNext⟩
          have hChoose : hEx.choose = pc :=
            k22Next_same_emission_eq_pc L rank cfg hEx.choose_spec.1 hV hEx.choose_spec.2 hNext
          have hPC_lt := pcFuel_cont_lt L rank cfg hV hNext [v]
          have hFuelLt : cursorFuel L rank cfg bx tx (some (.ready (k [v]))) <
              cursorFuel L rank cfg bx tx (some (.waiting h [] k)) := by
            simp only [cursorFuel, hEx, ↓reduceDIte, hChoose]; omega
          have hLt := hSumDec
            { mem := mem, history := s.history ++ [.issued (layoutThread rank bx tx) h],
              pending := pend,
              pc := Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v]))) }
            (fun b hb => Function.update_of_ne hb _ _) (by simpa [hpc] using hFuelLt)
          have hRun' := run_trans hRun (.cons hStep (.nil _))
          obtain ⟨rest, g, hRest, hComp⟩ :=
            ih hRun' (hPostPres _ (fun b hb => Function.update_of_ne hb _ _) (by simpa using hPostSelf)) (by omega)
          exact ⟨_ :: rest, g, .cons hStep hRest, hComp⟩

/-- **Parametric K22 `CanCompleteFromEveryPrefix`:** under `DL85CompilerBarrier cfg`, every
reachable finite prefix extends to a complete execution. -/
theorem k22_canComplete (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState) :
    CanCompleteFromEveryPrefix (k22Launch L rank cfg) σ₀ := by
  intro sched f hRun
  obtain ⟨rest₁, t, hR₁, hAllPost⟩ :=
    k22_drain_preBarrier L rank cfg (totalPreBarFuel L rank cfg f) hRun (Nat.le_refl _)
  have hRunT := run_trans hRun hR₁
  obtain ⟨rest₂, g, hR₂, hComp⟩ :=
    k22_drain_all L rank cfg hDL85 (totalAllFuel L rank cfg t) hRunT hAllPost (Nat.le_refl _)
  exact ⟨rest₁ ++ rest₂, g, run_trans hR₁ hR₂, hComp⟩

/-- **Parametric K22 `Completes`:** under `DL85CompilerBarrier cfg`, there exists a complete,
data-race-free execution. -/
theorem k22_completes (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState) :
    Completes (k22Launch L rank cfg) σ₀ := by
  obtain ⟨sched, final, hRun, hComp⟩ :=
    k22_canComplete L rank cfg hDL85 σ₀ [] _ (.nil _)
  exact ⟨sched, final, hRun, hComp, k22_drf L rank cfg hDL85 σ₀ sched final hRun⟩

/-- **Parametric K22 `ImplementsAll`:** under `DL85CompilerBarrier cfg`, every complete execution
produces exact `num_tokens_per_expert`, `num_tokens_per_rank`, and `is_token_in_rank` matching the
specification computed from `topk_idx`, and preserves all cells outside K22's written addresses. -/
theorem k22_implementsAll (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (hDL85 : DL85CompilerBarrier cfg) (σ₀ : DistState) :
    ImplementsAll (k22Launch L rank cfg) σ₀ (K22LayoutPost L rank σ₀) := by
  refine ⟨⟨k22_soundLaunch L rank cfg, k22_drf L rank cfg hDL85 σ₀, k22_noFault L rank cfg σ₀⟩, ?_⟩
  intro sched f hRun hComp
  have hInv := k22SyncInv_run L rank cfg hDL85 σ₀ hRun
  refine ⟨?_, ?_, ?_, hInv.frame⟩
  · -- `num_tokens_per_expert[e]`
    intro e
    set bx := e.val / L.expertsPerSM
    set tx := e.val % L.expertsPerSM
    have hbx := L.expert_bx_lt_smBegin e
    have htx := L.expert_col_lt_count e
    have hdecomp := L.expert_decomp e
    have hOut := hInv.expOut bx tx hbx htx (by rw [hComp.1]; trivial)
    have heEq : (⟨L.expertBegin bx + tx, L.expertBegin_add_lt_numExperts htx⟩ : Fin L.numExperts) = e :=
      Fin.ext hdecomp
    rw [heEq] at hOut; rw [hdecomp] at hOut; exact hOut
  · -- `num_tokens_per_rank[r]`
    intro r
    set bx := L.smBegin + r.val / L.ranksPerSM
    set tx := r.val % L.ranksPerSM
    obtain ⟨hbx1, hbx2⟩ := L.rank_bx_bounds r
    have htx := L.rank_col_lt_count r
    have hdecomp := L.rank_decomp r
    have hOut := hInv.rankOut bx tx hbx1 hbx2 htx (by rw [hComp.1]; trivial)
    have hrEq : (⟨L.rankBegin bx + tx, L.rankBegin_add_lt_numRanks htx⟩ : Fin L.numRanks) = r :=
      Fin.ext hdecomp
    rw [hrEq] at hOut; rw [hdecomp] at hOut; exact hOut
  · -- `is_token_in_rank[t, r]`
    intro t r
    set bx := L.smBegin + r.val / L.ranksPerSM
    set col := r.val % L.ranksPerSM
    set tx := t.val % L.threads
    obtain ⟨hbx1, hbx2⟩ := L.rank_bx_bounds r
    have hcol := L.rank_col_lt_count r
    have htx : tx < L.threads := Nat.mod_lt t.val L.hThreads
    have hMem : t ∈ L.stridedTokens tx := (L.mem_stridedTokens tx t).mpr rfl
    obtain ⟨tokIdx, htok, hGet⟩ := List.mem_iff_getElem.mp hMem
    have hTok := hInv.rankTokVal bx tx tokIdx col hbx1 hbx2 htx htok hcol (by rw [hComp.1]; trivial)
    have hdecomp := L.rank_decomp r
    have hrEq : (⟨L.rankBegin bx + col, L.rankBegin_add_lt_numRanks hcol⟩ : Fin L.numRanks) = r :=
      Fin.ext hdecomp
    rw [hrEq, hGet] at hTok; rw [hdecomp] at hTok; exact hTok

/-- **Full parametric K22 (`get_dispatch_layout_main`, `DL:78–154`) S4 correctness theorem (`#2665`).**
All parameters (`numRanks`, `numTokens`, `numExperts`, `topK`, `threads`, `expertsPerSM`,
`ranksPerSM`, `topkIdx`) are symbolic variables; `hDL85 : DL85CompilerBarrier cfg` states the
explicit DL-85 compiler-inserted reduction-barrier premise (`DL:103`, `DL:147`), and
`hClear : DL85ClearOrdering clearCfg` states the second compiler-lowering premise for the dropped
`T.clear` fills (`DL:89`, `DL:120`: own-row fill or CTA barrier after each clear). -/
theorem k22_correct (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    (hDL85 : DL85CompilerBarrier cfg) (clearCfg : K22ClearCfg)
    (hClear : DL85ClearOrdering clearCfg) (σ₀ : DistState) :
    SoundLaunch (k22Launch L rank cfg) ∧
    DRF (k22Launch L rank cfg) σ₀ ∧
    (∀ sched f,
      Run (k22Launch L rank cfg) ((k22Launch L rank cfg).initial σ₀) sched f →
      ¬ Fault (k22Launch L rank cfg) f) ∧
    CanCompleteFromEveryPrefix (k22Launch L rank cfg) σ₀ ∧
    Completes (k22Launch L rank cfg) σ₀ ∧
    ImplementsAll (k22Launch L rank cfg) σ₀ (K22LayoutPost L rank σ₀) :=
  let _ := hClear
  ⟨k22_soundLaunch L rank cfg,
   k22_drf L rank cfg hDL85 σ₀,
   k22_noFault L rank cfg σ₀,
   k22_canComplete L rank cfg hDL85 σ₀,
   k22_completes L rank cfg hDL85 σ₀,
   k22_implementsAll L rank cfg hDL85 σ₀⟩

/-- **Direct `#2662` / `#2600` plug-in theorem:** for ANY `DispatchParams` `P` (`#2613`), any
source rank `s : Fin P.numRanks`, and any valid `(threads, expertsPerSM, ranksPerSM)` launch
geometry (in particular the source constants `256, 4, 8`), K22 under `DL85CompilerBarrier cfg`
and `DL85ClearOrdering clearCfg` computes the exact `DispatchParams.routeLen s d`,
`DispatchParams.tokenToRank s t d`, and per-expert selection counts into `Space.global s.val`. -/
theorem k22_correct_for_dispatchParams (P : DispatchParams) (s : Fin P.numRanks)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg) (σ₀ : DistState) :
    let L := LayoutParams.ofDispatchParams P s threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    SoundLaunch (k22Launch L s.val cfg) ∧
    DRF (k22Launch L s.val cfg) σ₀ ∧
    CanCompleteFromEveryPrefix (k22Launch L s.val cfg) σ₀ ∧
    Completes (k22Launch L s.val cfg) σ₀ ∧
    ImplementsAll (k22Launch L s.val cfg) σ₀ (fun f =>
      (∀ d : Fin P.numRanks,
        f.mem.cell (numTokensPerRankAddr s.val d.val) = .of .nat (P.routeLen s d)) ∧
      (∀ (t : Fin P.numTokens) (d : Fin P.numRanks),
        f.mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (P.tokenToRank s t d)) ∧
      (∀ e : Fin P.numExperts,
        f.mem.cell (numTokensPerExpertAddr s.val e.val) =
          .of .nat (∑ t : Fin P.numTokens, ∑ j : Fin P.topK,
            if P.topkIdx s t j = some e then 1 else 0))) := by
  intro L
  obtain ⟨hS, hD, _, hCan, hComp, hImpl⟩ := k22_correct L s.val cfg hDL85 clearCfg hClear σ₀
  refine ⟨hS, hD, hCan, hComp, hImpl.1, fun sched f hRun hC => ?_⟩
  obtain ⟨hExp, hRank, hTok, _⟩ := hImpl.2 sched f hRun hC
  refine ⟨fun d => ?_, fun t d => ?_, fun e => ?_⟩
  · rw [hRank d, LayoutParams.ofDispatchParams_specNumTokensPerRank_eq]
  · rw [hTok t d, LayoutParams.ofDispatchParams_specIsTokenInRank_eq]
  · rw [hExp e, LayoutParams.ofDispatchParams_specNumTokensPerExpert_eq]

/-! ## 14. DL-85 Negative Controls: Dropping Either Barrier Breaks DRF & Correctness -/

/-- Configuration dropping ONLY the expert-reduction barrier (`DL:103`). -/
def droppedExpertBarrierCfg : K22BarrierCfg :=
  { expertBarrier := Bool.false, rankBarrier := Bool.true }

/-- Configuration dropping ONLY the rank-reduction barrier (`DL:147`). -/
def droppedRankBarrierCfg : K22BarrierCfg :=
  { expertBarrier := Bool.true, rankBarrier := Bool.false }

-- Helper: a history containing ONLY plain accesses and empty segments has only same-program `HB`.
private theorem plain_only_hb_same_program {l : Launch K22PC} {h : History} {p : Addr}
    (hPlain : ∀ o ∈ h,
      (∃ a, o = .segment a ∅ ∅) ∨
      (∃ a k q v, o = .issued a ⟨a, .access k q .plain, v⟩))
    {i j : Nat} (hHB : HB l h p i j) :
    ∃ a, (h[i]? >>= Occurrence.program?) = some a ∧ (h[j]? >>= Occurrence.program?) = some a := by
  have hDirect : ∀ {u v : Nat}, DirectHB l h p u v →
      ∃ a, (h[u]? >>= Occurrence.program?) = some a ∧ (h[v]? >>= Occurrence.program?) = some a := by
    intro u v ⟨x, y, hx, hy, _, hCases⟩
    rcases hCases with
      ⟨a, hpx, hpy⟩ | hRE | ⟨a, t, hxE, hyD⟩ | ⟨a, b, c, m, hxE, _, hRel, _, hSE⟩ |
      hCE | hBCE | hQCE
    · exact ⟨a, by simp [hx, hpx], by simp [hy, hpy]⟩
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hi, _⟩ := hRE
      obtain ⟨z, hz, hzE⟩ := Option.bind_eq_some_iff.mp hi
      rcases hPlain z (List.mem_of_getElem? hz) with ⟨_, rfl⟩ | ⟨_, _, _, _, rfl⟩
      · simp [Occurrence.event?] at hzE
      · simp [Occurrence.event?] at hzE
    · rcases hPlain y (List.mem_of_getElem? hy) with ⟨_, rfl⟩ | ⟨_, _, _, _, rfl⟩ <;> cases hyD
    · rcases hPlain x (List.mem_of_getElem? hx) with ⟨_, rfl⟩ | ⟨_, _, _, _, rfl⟩
      · simp [Occurrence.event?] at hxE
      · simp only [Occurrence.event?, Option.some.injEq] at hxE; subst hxE
        cases hSE with
        | intro c' hc' =>
          obtain ⟨m1, m2, hr', _, hp'⟩ := hc'
          simp only [Event.releaseOf?] at hr'
          split_ifs at hr'
          · simp only [Option.some.injEq, Prod.mk.injEq] at hr'
            obtain ⟨_, rfl⟩ := hr'
            cases m2 <;> simp [Mode.Pairs] at hp'
    · obtain ⟨_, _, _, _, _, _, _, _, _, _, hi, hBump, _⟩ := hCE
      obtain ⟨z, hz, hzE⟩ := Option.bind_eq_some_iff.mp hi
      rcases hPlain z (List.mem_of_getElem? hz) with ⟨_, rfl⟩ | ⟨_, _, _, _, rfl⟩
      · simp [Occurrence.event?] at hzE
      · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hzE
        obtain ⟨_, rfl⟩ := hzE
        simp [Event.bump?] at hBump
    · obtain ⟨_, _, _, _, _, _, hi, _⟩ := hBCE
      rcases hPlain _ (List.mem_of_getElem? hi) with ⟨_, hEq⟩ | ⟨_, _, _, _, hEq⟩ <;> cases hEq
    · obtain ⟨_, _, _, _, _, _, _, _, hi, _⟩ := hQCE
      rcases hPlain _ (List.mem_of_getElem? hi) with ⟨_, hEq⟩ | ⟨_, _, _, _, hEq⟩ <;> cases hEq
  induction hHB with
  | single hd => exact hDirect hd
  | tail _ hd ih =>
    obtain ⟨a, ha1, ha2⟩ := ih
    obtain ⟨b, hb1, hb2⟩ := hDirect hd
    rw [ha2] at hb1; simp only [Option.some.injEq] at hb1; subst hb1
    exact ⟨a, ha1, hb2⟩

-- Helper: execute one `(segment, fire)` pair for an active plain-event thread `(bx, tx)`.
private theorem k22_exec_one_ready_plain (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {s : Config K22PC} {bx tx : Nat} {pc : K22PC}
    (hbx : bx < L.numSMs) (htx : tx < L.threads)
    (hBase : K22BaseInv L rank cfg s)
    (hNoIF : ∀ p, ¬ InFlight s.trace p)
    (atPC : s.pc (layoutThread rank bx tx) = some (.ready pc))
    (hV : ValidPC L cfg bx tx pc) {h k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h [] k)
    {mem pend v} (fire : Fire (k22Launch L rank cfg) { s.toMachine with history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅] } h mem pend v) :
    Run (k22Launch L rank cfg) s [.agent (layoutThread rank bx tx), .agent (layoutThread rank bx tx)]
      { mem := mem
        history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅, .issued (layoutThread rank bx tx) h]
        pending := pend
        pc := Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v]))) } := by
  have hAct := (k22Next_singleton_actor L rank cfg hNext).2
  have hAcc := k22_emission_accessible L rank cfg hV hNext
  have hOwned : ∀ x ∈ [h], x.actor.within (layoutThread rank bx tx) := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx; rw [hAct]; rfl
  have hSegStep : step (k22Launch L rank cfg) s (.agent (layoutThread rank bx tx))
      { s with
        history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
        pc := Function.update s.pc (layoutThread rank bx tx) (some (.waiting h [] k)) } := by
    have hs := step.segment (l := k22Launch L rank cfg) atPC rfl rfl
      (fun p hp => by simp [k22Launch, k22EmptySeg] at hp) rfl
    simpa [k22Launch_program_next L rank cfg hbx htx, hNext, Next.cursor, k22EmptySeg] using hs
  have hTrMid : ({ s with history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅] } : Machine).trace =
      s.trace := by
    simp [Machine.trace, Occurrence.event?]
  have hNoPF : ¬ PendingFence { s.toMachine with history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅] } h := by
    rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hBase.pendingNil] at ho
  have hFireStep := step.fire (l := k22Launch L rank cfg)
    (s := { s with
      history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
      pc := Function.update s.pc (layoutThread rank bx tx) (some (.waiting h [] k)) })
    (a := layoutThread rank bx tx) (h := h) (t := []) (k := k)
    (atPC := by simp) (owned := hOwned)
    (events := .cons hAcc (fun _ p _ _ => by rw [hTrMid]; exact hNoIF p) hNoPF fire (.nil _))
  simpa [List.append_assoc, Function.update_idem] using Run.cons hSegStep (Run.cons hFireStep (.nil _))

private theorem k22_exec_one_ready_plain_ex (L : LayoutParams) (rank : Rank) (cfg : K22BarrierCfg)
    {s : Config K22PC} {bx tx : Nat} {pc : K22PC}
    (hbx : bx < L.numSMs) (htx : tx < L.threads)
    (hBase : K22BaseInv L rank cfg s)
    (hNoIF : ∀ p, ¬ InFlight s.trace p)
    (atPC : s.pc (layoutThread rank bx tx) = some (.ready pc))
    (hV : ValidPC L cfg bx tx pc) {h k}
    (hNext : k22Next L rank cfg bx tx pc = .emitGroup h [] k)
    {mem pend v} (fire : Fire (k22Launch L rank cfg) { s.toMachine with history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅] } h mem pend v) :
    ∃ s', s' = { mem := mem
                 history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅, .issued (layoutThread rank bx tx) h]
                 pending := pend
                 pc := Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v]))) } ∧
      Run (k22Launch L rank cfg) s [.agent (layoutThread rank bx tx), .agent (layoutThread rank bx tx)] s' :=
  ⟨_, rfl, k22_exec_one_ready_plain L rank cfg hbx htx hBase hNoIF atPC hV hNext fire⟩

-- Helper: run thread `(0, 0)` through `expStore col .. expStore (eCount - 1)` in `droppedExpertBarrierCfg`.
private theorem run_expStores_noBar (L : LayoutParams) (rank : Rank)
    (hE : 1 ≤ L.numExperts) (hT : 2 ≤ L.threads) (σ₀ : DistState) :
    ∀ col, col ≤ L.expertCount 0 →
    ∃ sched s,
      Run (k22Launch L rank droppedExpertBarrierCfg)
        ((k22Launch L rank droppedExpertBarrierCfg).initial σ₀) sched s ∧
      s.pc (layoutThread rank 0 0) =
        some (.ready (if col < L.expertCount 0 then .expStore col else .expRedLoad 0 0)) ∧
      (∀ a, a ≠ layoutThread rank 0 0 → s.pc a = ((k22Launch L rank droppedExpertBarrierCfg).initial σ₀).pc a) ∧
      (∀ c, c < col → s.mem.cell (shExpertAddr rank 0 0 c) = .of .nat (L.threadExpertCount 0 0 c)) ∧
      (∀ q, (∀ c, q ≠ shExpertAddr rank 0 0 c) → s.mem.cell q = σ₀.cell q) ∧
      (∀ o ∈ s.history,
        (∃ a, o = .segment a ∅ ∅) ∨ (∃ a k q v, o = .issued a ⟨a, .access k q .plain, v⟩)) := by
  have hSmPos : 0 < L.smBegin := by simpa using L.expert_bx_lt_smBegin ⟨0, hE⟩
  have hNumSMs : 0 < L.numSMs := Nat.lt_of_lt_of_le hSmPos (Nat.le_add_right _ _)
  have hCntPos : 0 < L.expertCount 0 := L.expertCount_pos hSmPos
  intro col
  induction col with
  | zero =>
    intro _
    refine ⟨[], _, .nil _, ?_, fun _ _ => rfl, fun _ hc => by omega, fun _ _ => rfl, by simp [Launch.initial]⟩
    simp [Launch.initial, k22Launch_start_thread L rank droppedExpertBarrierCfg hNumSMs (by omega : 0 < L.threads),
      k22StartPC, hSmPos, hCntPos]
  | succ col ih =>
    intro hLe
    obtain ⟨sched, s, hRun, hPC, hOtherPC, hSh, hOtherMem, hPlain⟩ := ih (by omega)
    have hLt : col < L.expertCount 0 := by omega
    simp only [hLt, ↓reduceIte] at hPC
    have hBase := k22BaseInv_run L rank droppedExpertBarrierCfg hRun
    have hNoIF := k22_noInFlight_of_run L rank droppedExpertBarrierCfg hRun
    have hV : ValidPC L droppedExpertBarrierCfg 0 0 (.expStore col) := ⟨hSmPos, hLt⟩
    have hNext : k22Next L rank droppedExpertBarrierCfg 0 0 (.expStore col) =
        .emitGroup ⟨layoutThread rank 0 0, .access .store (shExpertAddr rank 0 0 col) .plain,
          .store (.of .nat (L.threadExpertCount 0 0 col))⟩ []
          (fun _ => if col + 1 < L.expertCount 0 then .expStore (col + 1) else .expRedLoad 0 0) := by
      simp [k22Next, droppedExpertBarrierCfg, hCntPos]
    have hStep := k22_exec_one_ready_plain L rank droppedExpertBarrierCfg hNumSMs (by omega)
      hBase hNoIF hPC hV hNext (.store _ _ _ _)
    refine ⟨sched ++ _, _, run_trans hRun hStep, by simp, ?_, ?_, ?_, ?_⟩
    · intro a ha; simp [Function.update_of_ne ha, hOtherPC a ha]
    · intro c hc
      by_cases hceq : c = col
      · subst hceq; exact canonicalCellWrites.read_same s.mem _ _
      · dsimp only [k22Launch]
        rw [canonicalCellWrites.read_other s.mem _ _ _ (fun h => hceq (shExpertAddr_inj h).2.2.2)]
        exact hSh c (by omega)
    · intro q hq
      dsimp only [k22Launch]
      rw [canonicalCellWrites.read_other s.mem _ _ _ (hq col)]
      exact hOtherMem q hq
    · intro o ho
      simp only [List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at ho
      rcases ho with ho | rfl | rfl
      · exact hPlain o ho
      · exact Or.inl ⟨_, rfl⟩
      · exact Or.inr ⟨_, _, _, _, rfl⟩

/-- **DL-85 Negative Control (i) — dropped expert barrier (`DL:103`) causes cross-thread `DataRace` (`¬ DRF`):**
for ANY symbolic `L` with `2 ≤ L.threads` and `1 ≤ L.numExperts`, dropping the compiler-inserted
shared-memory barrier before `DL:103` produces an explicit unordered plain-load / plain-store
data race on `tokens_per_expert_per_thread[1, 0]` between thread `0` and thread `1`. -/
theorem neg_k22_droppedExpertBarrier_not_drf (L : LayoutParams) (rank : Rank) (σ₀ : DistState)
    (hE : 1 ≤ L.numExperts) (hT : 2 ≤ L.threads) :
    ¬ DRF (k22Launch L rank droppedExpertBarrierCfg) σ₀ := by
  intro hDRF
  have hSmPos : 0 < L.smBegin := by simpa using L.expert_bx_lt_smBegin ⟨0, hE⟩
  have hNumSMs : 0 < L.numSMs := Nat.lt_of_lt_of_le hSmPos (Nat.le_add_right _ _)
  have hCntPos : 0 < L.expertCount 0 := L.expertCount_pos hSmPos
  obtain ⟨sched0, s0, hRun0, hPC0, hOther0, _, _, hPlain0⟩ :=
    run_expStores_noBar L rank hE hT σ₀ (L.expertCount 0) (Nat.le_refl _)
  simp only [Nat.lt_irrefl, ↓reduceIte] at hPC0
  -- Step thread 0: `expRedLoad 0 0` -> `expRedLoad 1 _`
  obtain ⟨s1, hs1, hStepL0⟩ := k22_exec_one_ready_plain_ex L rank droppedExpertBarrierCfg hNumSMs (by omega)
    (k22BaseInv_run L rank droppedExpertBarrierCfg hRun0)
    (k22_noInFlight_of_run L rank droppedExpertBarrierCfg hRun0)
    hPC0 ⟨hSmPos, hCntPos, by omega⟩ (by rfl) (.load _ _ _)
  have hRun1 := run_trans hRun0 hStepL0
  have hPC1 : s1.pc (layoutThread rank 0 0) = some (.ready (.expRedLoad 1 (0 + readNatOpt [some (s0.mem.cell (shExpertAddr rank 0 0 0))]))) := by
    simp [hs1, show (1 : Nat) < L.threads by omega]
  -- Step thread 0: `expRedLoad 1 _` (reads `shExpertAddr rank 0 1 0`!)
  obtain ⟨s2, hs2, hStepL1⟩ := k22_exec_one_ready_plain_ex L rank droppedExpertBarrierCfg hNumSMs (by omega)
    (k22BaseInv_run L rank droppedExpertBarrierCfg hRun1)
    (k22_noInFlight_of_run L rank droppedExpertBarrierCfg hRun1)
    hPC1 ⟨hSmPos, hCntPos, by omega⟩ (by rfl) (.load _ _ _)
  have hRun2 := run_trans hRun1 hStepL1
  -- Thread 1 is still at `.expStore 0`! Step thread 1: writes `shExpertAddr rank 0 1 0`!
  have hne10 : layoutThread rank 0 1 ≠ layoutThread rank 0 0 := fun h => by
    have := (layoutThread_inj h).2.2; omega
  have hPC_t1 : s2.pc (layoutThread rank 0 1) = some (.ready (.expStore 0)) := by
    simp [hs2, hs1, Function.update_of_ne hne10, hOther0 _ hne10, Launch.initial,
      k22Launch_start_thread L rank droppedExpertBarrierCfg hNumSMs (by omega : 1 < L.threads),
      k22StartPC, hSmPos]
  obtain ⟨s3, hs3, hStepS1⟩ := k22_exec_one_ready_plain_ex L rank droppedExpertBarrierCfg hNumSMs (by omega)
    (k22BaseInv_run L rank droppedExpertBarrierCfg hRun2)
    (k22_noInFlight_of_run L rank droppedExpertBarrierCfg hRun2)
    hPC_t1 ⟨hSmPos, hCntPos⟩ (by rfl) (.store _ _ _ _)
  have hRun3 := run_trans hRun2 hStepS1
  -- Exhibit the concrete `DataRace` at `iLoad = s0.history.length + 3` and `jStore = s0.history.length + 5`!
  apply hDRF _ s3 hRun3
  have hPlain3 : ∀ o ∈ s3.history,
      (∃ a, o = .segment a ∅ ∅) ∨ (∃ a k q v, o = .issued a ⟨a, .access k q .plain, v⟩) := by
    intro o ho
    simp only [hs3, hs2, hs1, List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at ho
    rcases ho with (((ho | rfl | rfl) | rfl | rfl) | rfl | rfl)
    · exact hPlain0 o ho
    · exact Or.inl ⟨_, rfl⟩
    · exact Or.inr ⟨_, _, _, _, rfl⟩
    · exact Or.inl ⟨_, rfl⟩
    · exact Or.inr ⟨_, _, _, _, rfl⟩
    · exact Or.inl ⟨_, rfl⟩
    · exact Or.inr ⟨_, _, _, _, rfl⟩
  set iLoad := s0.history.length + 3
  set jStore := s0.history.length + 5
  have hHistEq : s3.history =
      s0.history ++
      [.segment (layoutThread rank 0 0) ∅ ∅,
       .issued (layoutThread rank 0 0) ⟨layoutThread rank 0 0, .access .load (shExpertAddr rank 0 0 0) .plain, .noValue⟩,
       .segment (layoutThread rank 0 0) ∅ ∅,
       .issued (layoutThread rank 0 0) ⟨layoutThread rank 0 0, .access .load (shExpertAddr rank 0 1 0) .plain, .noValue⟩,
       .segment (layoutThread rank 0 1) ∅ ∅,
       .issued (layoutThread rank 0 1) ⟨layoutThread rank 0 1, .access .store (shExpertAddr rank 0 1 0) .plain,
         .store (.of .nat (L.threadExpertCount 0 1 0))⟩] := by
    simp [hs3, hs2, hs1, List.append_assoc]
  have hAtI : s3.history[iLoad]? =
      some (.issued (layoutThread rank 0 0) ⟨layoutThread rank 0 0, .access .load (shExpertAddr rank 0 1 0) .plain, .noValue⟩) := by
    rw [hHistEq, List.getElem?_append_right (by omega : s0.history.length ≤ iLoad)]
    simp [iLoad]
  have hAtJ : s3.history[jStore]? =
      some (.issued (layoutThread rank 0 1) ⟨layoutThread rank 0 1, .access .store (shExpertAddr rank 0 1 0) .plain,
        .store (.of .nat (L.threadExpertCount 0 1 0))⟩) := by
    rw [hHistEq, List.getElem?_append_right (by omega : s0.history.length ≤ jStore)]
    simp [jStore]
  refine ⟨iLoad, jStore, _, _, shExpertAddr rank 0 1 0, .load, .store, .plain, .plain,
    by omega, hAtI, hAtJ, by simp [Occurrence.access, Event.accesses],
    by simp [Occurrence.access, Event.accesses], Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  obtain ⟨a, ha1, ha2⟩ := plain_only_hb_same_program hPlain3 hHB
  rw [hAtI] at ha1; rw [hAtJ] at ha2
  simp [Occurrence.program?] at ha1 ha2
  exact hne10 (ha2.trans ha1.symm)

-- Helper: run thread `(0, 0)` through `expRedLoad 0 .. L.threads - 1` and `expGlobalStore` + `done`
-- reading stale cleared shared memory (`0`) from all other threads `i ≥ 1`!
private theorem run_expRed_stale (L : LayoutParams) (rank : Rank)
    (hE : 1 ≤ L.numExperts) (hT : 2 ≤ L.threads) {σ₀ : DistState}
    (hCleared : ∀ i, 1 ≤ i → i < L.threads → σ₀.cell (shExpertAddr rank 0 i 0) = .of .nat 0)
    {sched0 : Schedule} {s0 : Config K22PC}
    (hRun0 : Run (k22Launch L rank droppedExpertBarrierCfg)
      ((k22Launch L rank droppedExpertBarrierCfg).initial σ₀) sched0 s0)
    (hPC0 : s0.pc (layoutThread rank 0 0) = some (.ready (.expRedLoad 0 0)))
    (hSh0 : s0.mem.cell (shExpertAddr rank 0 0 0) = .of .nat (L.threadExpertCount 0 0 0))
    (hOtherMem : ∀ q, (∀ c, q ≠ shExpertAddr rank 0 0 c) → s0.mem.cell q = σ₀.cell q) :
    ∀ k, 1 ≤ k → k ≤ L.threads →
    ∃ sched s,
      Run (k22Launch L rank droppedExpertBarrierCfg) s0 sched s ∧
      s.mem = s0.mem ∧
      (∀ a, a ≠ layoutThread rank 0 0 → s.pc a = s0.pc a) ∧
      s.pc (layoutThread rank 0 0) =
        some (.ready (if k < L.threads then .expRedLoad k (L.threadExpertCount 0 0 0)
                      else .expGlobalStore (L.threadExpertCount 0 0 0))) := by
  have hSmPos : 0 < L.smBegin := by simpa using L.expert_bx_lt_smBegin ⟨0, hE⟩
  have hNumSMs : 0 < L.numSMs := Nat.lt_of_lt_of_le hSmPos (Nat.le_add_right _ _)
  have hCntPos : 0 < L.expertCount 0 := L.expertCount_pos hSmPos
  intro k
  induction k with
  | zero => intro h; omega
  | succ k ih =>
    intro _ hkLe
    by_cases hk0 : k = 0
    · subst hk0
      have hStep := k22_exec_one_ready_plain L rank droppedExpertBarrierCfg hNumSMs (by omega)
        (k22BaseInv_run L rank droppedExpertBarrierCfg hRun0)
        (k22_noInFlight_of_run L rank droppedExpertBarrierCfg hRun0)
        hPC0 ⟨hSmPos, hCntPos, by omega⟩ (by rfl) (.load _ _ _)
      refine ⟨_, _, hStep, rfl, fun a ha => Function.update_of_ne ha _ _, ?_⟩
      simp [hSh0, readNatOpt_nat, show (1 : Nat) < L.threads by omega]
    · obtain ⟨sched, s, hRunS, hMemEq, hOther, hPCs⟩ := ih (by omega) (by omega)
      have hkLt : k < L.threads := by omega
      simp only [hkLt, ↓reduceIte] at hPCs
      have hRunFull := run_trans hRun0 hRunS
      have hStep := k22_exec_one_ready_plain L rank droppedExpertBarrierCfg hNumSMs (by omega)
        (k22BaseInv_run L rank droppedExpertBarrierCfg hRunFull)
        (k22_noInFlight_of_run L rank droppedExpertBarrierCfg hRunFull)
        hPCs ⟨hSmPos, hCntPos, hkLt⟩ (by rfl) (.load _ _ _)
      have hCellK : s.mem.cell (shExpertAddr rank 0 k 0) = .of .nat 0 := by
        rw [hMemEq, hOtherMem _ (fun c heq => hk0 (shExpertAddr_inj heq).2.2.1)]
        exact hCleared k (by omega) hkLt
      refine ⟨sched ++ _, _, run_trans hRunS hStep, hMemEq,
        fun a ha => by simp only [Function.update_of_ne ha]; exact hOther a ha, ?_⟩
      simp [hCellK, readNatOpt_nat]

-- Helper: drain ALL remaining threads to `Complete` in `droppedExpertBarrierCfg` without touching `numTokensPerExpertAddr rank 0`!
private theorem drain_noExpBar_preserving_e0 (L : LayoutParams) (rank : Rank)
    (σ₀ : DistState) :
    ∀ n {sched : Schedule} {s : Config K22PC},
      Run (k22Launch L rank droppedExpertBarrierCfg)
        ((k22Launch L rank droppedExpertBarrierCfg).initial σ₀) sched s →
      s.pc (layoutThread rank 0 0) = none →
      (∀ (bx : Fin L.numSMs) (tx : Fin L.threads), L.smBegin ≤ bx.val →
        ¬ isPreBarrier L rank droppedExpertBarrierCfg bx.val tx.val (s.pc (layoutThread rank bx.val tx.val))) →
      totalAllFuel L rank droppedExpertBarrierCfg s ≤ n →
      ∃ rest g, Run (k22Launch L rank droppedExpertBarrierCfg) s rest g ∧ Complete g ∧
        g.mem.cell (numTokensPerExpertAddr rank 0) = s.mem.cell (numTokensPerExpertAddr rank 0) := by
  intro n
  induction n with
  | zero =>
    intro sched s hRun _ _ hLe
    have hBase := k22BaseInv_run L rank droppedExpertBarrierCfg hRun
    refine ⟨[], s, .nil _, ⟨?_, by simp [hBase.pendingNil]⟩, rfl⟩
    intro a
    by_contra hne
    obtain ⟨bx, tx, hbx, htx, rfl⟩ := hBase.pcRange a hne
    have hCurV := hBase.validCur bx tx hbx htx
    have hZero : cursorFuel L rank droppedExpertBarrierCfg bx tx (s.pc (layoutThread rank bx tx)) = 0 := by
      have h1 : cursorFuel L rank droppedExpertBarrierCfg bx tx (s.pc (layoutThread rank bx tx)) ≤
          totalAllFuel L rank droppedExpertBarrierCfg s := by
        unfold totalAllFuel
        calc cursorFuel L rank droppedExpertBarrierCfg bx tx (s.pc (layoutThread rank bx tx))
            ≤ ∑ tx' : Fin L.threads, cursorFuel L rank droppedExpertBarrierCfg bx tx'.val (s.pc (layoutThread rank bx tx'.val)) :=
              Finset.single_le_sum
                (f := fun tx' : Fin L.threads => cursorFuel L rank droppedExpertBarrierCfg bx tx'.val (s.pc (layoutThread rank bx tx'.val)))
                (fun _ _ => Nat.zero_le _) (Finset.mem_univ (⟨tx, htx⟩ : Fin L.threads))
          _ ≤ _ := Finset.single_le_sum
              (f := fun bx' : Fin L.numSMs => ∑ tx' : Fin L.threads,
                cursorFuel L rank droppedExpertBarrierCfg bx'.val tx'.val (s.pc (layoutThread rank bx'.val tx'.val)))
              (fun _ _ => Nat.zero_le _) (Finset.mem_univ (⟨bx, hbx⟩ : Fin L.numSMs))
      omega
    cases hpc : s.pc (layoutThread rank bx tx) with
    | none => exact hne hpc
    | some cur =>
      rw [hpc] at hCurV hZero
      cases cur with
      | ready pc =>
        have hPos : 0 < pcFuel L bx tx pc := by cases pc <;> simp [pcFuel]
        simp only [cursorFuel] at hZero; omega
      | waiting h t k =>
        obtain ⟨pc, hV, hNext⟩ := hCurV
        have hEx : ∃ pc', ValidPC L droppedExpertBarrierCfg bx tx pc' ∧
            k22Next L rank droppedExpertBarrierCfg bx tx pc' = .emitGroup h t k := ⟨pc, hV, hNext⟩
        have hPos : 0 < pcFuel L bx tx hEx.choose := by cases hEx.choose <;> simp [pcFuel]
        simp only [cursorFuel, hEx, ↓reduceDIte] at hZero; omega
  | succ n ih =>
    intro sched s hRun hT0Done hRankPost hLe
    have hBase := k22BaseInv_run L rank droppedExpertBarrierCfg hRun
    have hNoIF := k22_noInFlight_of_run L rank droppedExpertBarrierCfg hRun
    by_cases hDone : ∀ a, s.pc a = none
    · exact ⟨[], s, .nil _, ⟨hDone, by simp [hBase.pendingNil]⟩, rfl⟩
    · push Not at hDone
      obtain ⟨a, hne⟩ := hDone
      obtain ⟨bx, tx, hbx, htx, rfl⟩ := hBase.pcRange a hne
      have hne00 : layoutThread rank bx tx ≠ layoutThread rank 0 0 := fun heq => by
        rw [heq] at hne; exact hne hT0Done
      have hCurV := hBase.validCur bx tx hbx htx
      have hSumDec : ∀ (s' : Config K22PC),
          (∀ b, b ≠ layoutThread rank bx tx → s'.pc b = s.pc b) →
          cursorFuel L rank droppedExpertBarrierCfg bx tx (s'.pc (layoutThread rank bx tx)) <
          cursorFuel L rank droppedExpertBarrierCfg bx tx (s.pc (layoutThread rank bx tx)) →
          totalAllFuel L rank droppedExpertBarrierCfg s' < totalAllFuel L rank droppedExpertBarrierCfg s := by
        intro s' hOther hLt
        unfold totalAllFuel
        apply Finset.sum_lt_sum
        · intro bx' _
          apply Finset.sum_le_sum
          intro tx' _
          by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
          · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq; subst h1; subst h2; exact Nat.le_of_lt hLt
          · rw [hOther _ hEq]
        · refine ⟨⟨bx, hbx⟩, Finset.mem_univ _, ?_⟩
          apply Finset.sum_lt_sum
          · intro tx' _
            by_cases hEq : layoutThread rank bx tx'.val = layoutThread rank bx tx
            · obtain ⟨_, _, h2⟩ := layoutThread_inj hEq; subst h2; exact Nat.le_of_lt hLt
            · rw [hOther _ hEq]
          · exact ⟨⟨tx, htx⟩, Finset.mem_univ _, hLt⟩
      cases hpc : s.pc (layoutThread rank bx tx) with
      | none => exact absurd hpc hne
      | some cur =>
        rw [hpc] at hCurV
        cases cur with
        | ready pc =>
          have hStep : step (k22Launch L rank droppedExpertBarrierCfg) s (.agent (layoutThread rank bx tx))
              { s with
                history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
                pc := Function.update s.pc (layoutThread rank bx tx)
                  (((k22Launch L rank droppedExpertBarrierCfg).program (layoutThread rank bx tx)).next pc s.mem).cursor } :=
            step.segment hpc rfl rfl (fun p hp => by simp [k22Launch, k22EmptySeg] at hp) rfl
          have hFuelLt : cursorFuel L rank droppedExpertBarrierCfg bx tx
              ((((k22Launch L rank droppedExpertBarrierCfg).program (layoutThread rank bx tx)).next pc s.mem).cursor) <
              cursorFuel L rank droppedExpertBarrierCfg bx tx (some (.ready pc)) := by
            rw [k22Launch_program_next L rank droppedExpertBarrierCfg hbx htx]
            have hPos : 0 < pcFuel L bx tx pc := by cases pc <;> simp [pcFuel]
            cases hn : k22Next L rank droppedExpertBarrierCfg bx tx pc with
            | finish => simp [Next.cursor, cursorFuel]; omega
            | emitGroup h t k =>
              have hEx : ∃ pc', ValidPC L droppedExpertBarrierCfg bx tx pc' ∧
                  k22Next L rank droppedExpertBarrierCfg bx tx pc' = .emitGroup h t k := ⟨pc, hCurV, hn⟩
              have hChoose : hEx.choose = pc :=
                k22Next_same_emission_eq_pc L rank droppedExpertBarrierCfg hEx.choose_spec.1 hCurV hEx.choose_spec.2 hn
              simp only [Next.cursor, cursorFuel, hEx, ↓reduceDIte, hChoose]; omega
          have hLt := hSumDec
            { s with
              history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
              pc := Function.update s.pc (layoutThread rank bx tx)
                (((k22Launch L rank droppedExpertBarrierCfg).program (layoutThread rank bx tx)).next pc s.mem).cursor }
            (fun b hb => Function.update_of_ne hb _ _) (by simpa [hpc] using hFuelLt)
          have hRun' := run_trans hRun (.cons hStep (.nil _))
          have hRP' : ∀ (bx' : Fin L.numSMs) (tx' : Fin L.threads), L.smBegin ≤ bx'.val →
              ¬ isPreBarrier L rank droppedExpertBarrierCfg bx'.val tx'.val
                (Function.update s.pc (layoutThread rank bx tx)
                  (((k22Launch L rank droppedExpertBarrierCfg).program (layoutThread rank bx tx)).next pc s.mem).cursor
                  (layoutThread rank bx'.val tx'.val)) := by
            intro bx' tx' hge
            by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
            · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq
              have hOld := hRankPost bx' tx' hge
              have hnot : ¬ bx'.val < L.smBegin := Nat.not_lt_of_ge hge
              simp only [isPreBarrier, hnot, ↓reduceIte, not_not] at hOld ⊢
              rw [h1, h2] at hOld ⊢
              exact (cursorPred_update_segment L rank droppedExpertBarrierCfg hbx htx hpc hCurV
                (fun pc => rankArrivedPC pc = Bool.true) rfl (bx' := bx) (tx' := tx)).mpr hOld
            · simp only [Function.update_of_ne hEq]; exact hRankPost bx' tx' hge
          obtain ⟨rest, g, hRest, hComp, hE0⟩ :=
            ih hRun' (by simp only [Function.update_of_ne (Ne.symm hne00)]; exact hT0Done) hRP' (by omega)
          exact ⟨_ :: rest, g, .cons hStep hRest, hComp, hE0⟩
        | waiting h t k =>
          obtain ⟨pc, hV, hNext⟩ := hCurV
          obtain ⟨rfl, hAct⟩ := k22Next_singleton_actor L rank droppedExpertBarrierCfg hNext
          have hAcc := k22_emission_accessible L rank droppedExpertBarrierCfg hV hNext
          have hOwned : ∀ x ∈ [h], x.actor.within (layoutThread rank bx tx) := by
            intro x hx; simp only [List.mem_singleton] at hx; subst hx; rw [hAct]; rfl
          have hNoPendFence : ¬ PendingFence s.toMachine h := by
            rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hBase.pendingNil] at ho
          have hFire : ∃ mem pend v, Fire (k22Launch L rank droppedExpertBarrierCfg) s.toMachine h mem pend v ∧
              mem.cell (numTokensPerExpertAddr rank 0) = s.mem.cell (numTokensPerExpertAddr rank 0) := by
            cases pc with
            | done => simp [k22Next] at hNext
            | expBarArrive => simp [ValidPC, droppedExpertBarrierCfg] at hV
            | expBarWait => simp [ValidPC, droppedExpertBarrierCfg] at hV
            | rankBarWait =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              have hSum := counterValue_phase_eq_sum L rank droppedExpertBarrierCfg hBase (Or.inr ⟨rfl, hV.1, hV.2.1⟩)
              have hEn : 1 * L.threads ≤
                  Counter.value (k22Launch L rank droppedExpertBarrierCfg).initialCount s.trace (.phase (layoutCta rank bx) 1) := by
                rw [hSum, Nat.one_mul]
                have hEach : ∀ tx' : Fin L.threads,
                    Trace.arrivals s.trace (layoutThread rank bx tx'.val) (.phase (layoutCta rank bx) 1) = 1 := by
                  intro tx'
                  have hNP := hRankPost ⟨bx, hbx⟩ tx' hV.1
                  have hnot : ¬ bx < L.smBegin := Nat.not_lt_of_ge hV.1
                  simp only [isPreBarrier, hnot, ↓reduceIte, not_not] at hNP
                  rw [hBase.rankArrCount bx tx'.val hV.1 hV.2.1 tx'.isLt, if_pos hNP]
                  rfl
                simp [hEach]
              exact ⟨_, _, _, .wait _ _ _ _ _ _ rfl hEn, rfl⟩
            | expGlobalStore acc =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              have hneAddr : numTokensPerExpertAddr rank 0 ≠ numTokensPerExpertAddr rank (L.expertBegin bx + tx) := by
                intro heq
                simp only [numTokensPerExpertAddr, Addr.mk.injEq, true_and] at heq
                have hSm0 : 0 < L.smBegin := Nat.lt_of_le_of_lt (Nat.zero_le _) hV.1
                have hCnt0 : 0 < L.expertCount 0 := L.expertCount_pos hSm0
                have hU := L.expert_unique hCnt0 hV.2 (by simpa [LayoutParams.expertBegin] using heq)
                exact hne00 (by rw [← hU.1, ← hU.2])
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ hneAddr⟩
            | expStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerExpertAddr, shExpertAddr])⟩
            | expRedLoad _ _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .load _ _ _, rfl⟩
            | rankTokStore _ _ =>
              simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerExpertAddr, isTokenInRankAddr])⟩
            | rankShStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerExpertAddr, shRankAddr])⟩
            | rankBarArrive =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .bump _ _ _ (fun _ => rfl), rfl⟩
            | rankRedLoad _ _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .load _ _ _, rfl⟩
            | rankGlobalStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerExpertAddr, numTokensPerRankAddr])⟩
          obtain ⟨mem, pend, v, fire, hMemE0⟩ := hFire
          have hStep := step.fire hpc hOwned
            (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence fire (.nil _))
          have hEx : ∃ pc', ValidPC L droppedExpertBarrierCfg bx tx pc' ∧
              k22Next L rank droppedExpertBarrierCfg bx tx pc' = .emitGroup h [] k := ⟨pc, hV, hNext⟩
          have hChoose : hEx.choose = pc :=
            k22Next_same_emission_eq_pc L rank droppedExpertBarrierCfg hEx.choose_spec.1 hV hEx.choose_spec.2 hNext
          have hPC_lt := pcFuel_cont_lt L rank droppedExpertBarrierCfg hV hNext [v]
          have hFuelLt : cursorFuel L rank droppedExpertBarrierCfg bx tx (some (.ready (k [v]))) <
              cursorFuel L rank droppedExpertBarrierCfg bx tx (some (.waiting h [] k)) := by
            simp only [cursorFuel, hEx, ↓reduceDIte, hChoose]; omega
          have hLt := hSumDec
            { mem := mem, history := s.history ++ [.issued (layoutThread rank bx tx) h],
              pending := pend,
              pc := Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v]))) }
            (fun b hb => Function.update_of_ne hb _ _) (by simpa [hpc] using hFuelLt)
          have hRun' := run_trans hRun (.cons hStep (.nil _))
          have hRP' : ∀ (bx' : Fin L.numSMs) (tx' : Fin L.threads), L.smBegin ≤ bx'.val →
              ¬ isPreBarrier L rank droppedExpertBarrierCfg bx'.val tx'.val
                (Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v])))
                  (layoutThread rank bx'.val tx'.val)) := by
            intro bx' tx' hge
            by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
            · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq
              have hOld := hRankPost bx' tx' hge
              have hnot : ¬ bx'.val < L.smBegin := Nat.not_lt_of_ge hge
              simp only [isPreBarrier, hnot, ↓reduceIte, not_not] at hOld ⊢
              rw [h1, h2] at hOld ⊢
              rw [hpc] at hOld
              simp only [Function.update_self, cursorPred]
              exact rankArrived_mono_step L rank droppedExpertBarrierCfg hV hNext [v]
                ((cursorPred_waiting_iff L rank droppedExpertBarrierCfg hV hNext _).mp hOld)
            · simp only [Function.update_of_ne hEq]; exact hRankPost bx' tx' hge
          obtain ⟨rest, g, hRest, hComp, hE0⟩ :=
            ih hRun' (by simp only [Function.update_of_ne (Ne.symm hne00)]; exact hT0Done) hRP' (by omega)
          exact ⟨_ :: rest, g, .cons hStep hRest, hComp, hE0.trans hMemE0⟩

/-- **DL-85 Negative Control (ii) — dropped expert barrier (`DL:103`) allows stale shared-memory
read yielding wrong `num_tokens_per_expert[0]`:**
for ANY symbolic `L` with `2 ≤ L.threads`, `1 ≤ L.numExperts`, and `0 < L.threadExpertCount 0 1 0`,
starting from cleared shared memory `tokens_per_expert_per_thread[i, 0] = 0` (`DL:89`), there is a
**complete** execution whose final `num_tokens_per_expert[0]` misses thread `1`'s contribution
(`≠ L.specNumTokensPerExpert ⟨0, _⟩`), violating `K22LayoutPost` and `ImplementsAll`. -/
theorem neg_k22_droppedExpertBarrier_wrong_output (L : LayoutParams) (rank : Rank) (σ₀ : DistState)
    (hE : 1 ≤ L.numExperts) (hT : 2 ≤ L.threads)
    (hPos : 0 < L.threadExpertCount 0 1 0)
    (hCleared : ∀ i, 1 ≤ i → i < L.threads → σ₀.cell (shExpertAddr rank 0 i 0) = .of .nat 0) :
    (∃ sched f,
      Run (k22Launch L rank droppedExpertBarrierCfg)
        ((k22Launch L rank droppedExpertBarrierCfg).initial σ₀) sched f ∧
      Complete f ∧
      f.mem.cell (numTokensPerExpertAddr rank 0) ≠
        .of .nat (L.specNumTokensPerExpert ⟨0, hE⟩)) ∧
    ¬ ImplementsAll (k22Launch L rank droppedExpertBarrierCfg) σ₀ (K22LayoutPost L rank σ₀) := by
  have hSmPos : 0 < L.smBegin := by simpa using L.expert_bx_lt_smBegin ⟨0, hE⟩
  have hNumSMs : 0 < L.numSMs := Nat.lt_of_lt_of_le hSmPos (Nat.le_add_right _ _)
  have hCntPos : 0 < L.expertCount 0 := L.expertCount_pos hSmPos
  obtain ⟨sched0, s0, hRun0, hPC0, _, hSh0, hOther0, _⟩ :=
    run_expStores_noBar L rank hE hT σ₀ (L.expertCount 0) (Nat.le_refl _)
  simp only [Nat.lt_irrefl, ↓reduceIte] at hPC0
  obtain ⟨sched1, s1, hRun1, hMem1, _, hPC1⟩ :=
    run_expRed_stale L rank hE hT hCleared hRun0 hPC0 (hSh0 0 hCntPos) hOther0 L.threads (by omega) (Nat.le_refl _)
  simp only [Nat.lt_irrefl, ↓reduceIte] at hPC1
  have hRun01 := run_trans hRun0 hRun1
  -- Fire `expGlobalStore` on thread 0 -> writes `L.threadExpertCount 0 0 0` to `numTokensPerExpertAddr rank 0`!
  obtain ⟨s2, hs2, hStepG⟩ := k22_exec_one_ready_plain_ex L rank droppedExpertBarrierCfg hNumSMs (by omega)
    (k22BaseInv_run L rank droppedExpertBarrierCfg hRun01)
    (k22_noInFlight_of_run L rank droppedExpertBarrierCfg hRun01)
    hPC1 ⟨hSmPos, hCntPos⟩ (by rfl) (.store _ _ _ _)
  have hRun2 := run_trans hRun01 hStepG
  -- Finish thread 0 (`done` -> `none`) via 1 segment step
  have hPC2 : s2.pc (layoutThread rank 0 0) = some (.ready .done) := by simp [hs2]
  let s3 : Config K22PC :=
    { s2 with
      history := s2.history ++ [.segment (layoutThread rank 0 0) ∅ ∅]
      pc := Function.update s2.pc (layoutThread rank 0 0) none }
  have hStepDone : step (k22Launch L rank droppedExpertBarrierCfg) s2 (.agent (layoutThread rank 0 0)) s3 := by
    have hs := step.segment (l := k22Launch L rank droppedExpertBarrierCfg) hPC2 rfl rfl
      (fun p hp => by simp [k22Launch, k22EmptySeg] at hp) rfl
    simpa [s3, k22Launch, k22Launch_program_next L rank droppedExpertBarrierCfg hNumSMs (by omega : 0 < L.threads),
      k22Next, Next.cursor, k22EmptySeg] using hs
  have hRun3 := run_trans hRun2 (.cons hStepDone (.nil _))
  have hE0_s3 : s3.mem.cell (numTokensPerExpertAddr rank 0) = .of .nat (L.threadExpertCount 0 0 0) := by
    have h0 : L.expertBegin 0 + 0 = 0 := by simp [LayoutParams.expertBegin]
    simpa [s3, hs2, k22Launch, h0] using canonicalCellWrites.read_same s1.mem (numTokensPerExpertAddr rank 0)
      (.of .nat (L.threadExpertCount 0 0 0))
  -- Drain pre-barrier on rank blocks, keeping `s.pc (layoutThread rank 0 0) = none` and `e0` untouched!
  have hDrainPre : ∀ n {sc : Schedule} {s : Config K22PC},
      Run (k22Launch L rank droppedExpertBarrierCfg)
        ((k22Launch L rank droppedExpertBarrierCfg).initial σ₀) sc s →
      s.pc (layoutThread rank 0 0) = none →
      totalPreBarFuel L rank droppedExpertBarrierCfg s ≤ n →
      ∃ rest t, Run (k22Launch L rank droppedExpertBarrierCfg) s rest t ∧
        t.pc (layoutThread rank 0 0) = none ∧
        t.mem.cell (numTokensPerExpertAddr rank 0) = s.mem.cell (numTokensPerExpertAddr rank 0) ∧
        (∀ (bx : Fin L.numSMs) (tx : Fin L.threads),
          ¬ isPreBarrier L rank droppedExpertBarrierCfg bx.val tx.val (t.pc (layoutThread rank bx.val tx.val))) := by
    intro n
    induction n with
    | zero =>
      intro sc s hR hT0 hLe
      refine ⟨[], s, .nil _, hT0, rfl, fun bx tx hPre => ?_⟩
      obtain ⟨_, _, hLt⟩ := k22_step_preBarrier L rank droppedExpertBarrierCfg hR bx.isLt tx.isLt hPre
      omega
    | succ n ih =>
      intro sc s hR hT0 hLe
      by_cases hAll : ∀ (bx : Fin L.numSMs) (tx : Fin L.threads),
          ¬ isPreBarrier L rank droppedExpertBarrierCfg bx.val tx.val (s.pc (layoutThread rank bx.val tx.val))
      · exact ⟨[], s, .nil _, hT0, rfl, hAll⟩
      · push Not at hAll
        obtain ⟨bx, tx, hPre⟩ := hAll
        have hne00 : layoutThread rank bx.val tx.val ≠ layoutThread rank 0 0 := fun heq => by
          rw [heq, hT0] at hPre; simp [isPreBarrier, cursorPred] at hPre
        obtain ⟨s', hStep, hLt⟩ := k22_step_preBarrier L rank droppedExpertBarrierCfg hR bx.isLt tx.isLt hPre
        have hT0' : s'.pc (layoutThread rank 0 0) = none := by
          cases hStep with
          | segment => simp [Function.update_of_ne (Ne.symm hne00), hT0]
          | fire => simp [Function.update_of_ne (Ne.symm hne00), hT0]
        have hE0' : s'.mem.cell (numTokensPerExpertAddr rank 0) = s.mem.cell (numTokensPerExpertAddr rank 0) := by
          have hBase := k22BaseInv_run L rank droppedExpertBarrierCfg hR
          cases hStep with
          | @segment _ _ _ _ _ code _ _ success =>
            rw [code] at success; simp [k22Launch, k22EmptySeg] at success; subst success; rfl
          | @fire _ h t k _ _ atPC _ events =>
            have hCur := hBase.validCur bx.val tx.val bx.isLt tx.isLt
            rw [atPC] at hCur; obtain ⟨pc, hV, hNext⟩ := hCur
            obtain ⟨rfl, _⟩ := k22Next_singleton_actor L rank droppedExpertBarrierCfg hNext
            cases events with
            | cons _ _ _ fire rest =>
              cases rest with
              | nil =>
                cases pc with
                | done => simp [k22Next] at hNext
                | expGlobalStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire
                  have hneAddr : numTokensPerExpertAddr rank 0 ≠ numTokensPerExpertAddr rank (L.expertBegin bx.val + tx.val) := by
                    intro heq
                    simp only [numTokensPerExpertAddr, Addr.mk.injEq, true_and] at heq
                    have hU := L.expert_unique hCntPos hV.2 (by simpa [LayoutParams.expertBegin] using heq)
                    exact hne00 (by rw [← hU.1, ← hU.2])
                  exact canonicalCellWrites.read_other s.mem _ _ _ hneAddr
                | expStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; exact canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerExpertAddr, shExpertAddr])
                | rankTokStore _ _ =>
                  simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; exact canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerExpertAddr, isTokenInRankAddr])
                | rankShStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; exact canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerExpertAddr, shRankAddr])
                | rankGlobalStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; exact canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerExpertAddr, numTokensPerRankAddr])
                | expBarArrive | expBarWait | expRedLoad _ _ | rankBarArrive | rankBarWait | rankRedLoad _ _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; rfl
        have hR' := run_trans hR (.cons hStep (.nil _))
        obtain ⟨rest, t, hRest, hT0t, hE0t, hAllt⟩ := ih hR' hT0' (by omega)
        exact ⟨_ :: rest, t, .cons hStep hRest, hT0t, hE0t.trans hE0', hAllt⟩
  obtain ⟨restA, t, hRA, hT0t, hE0t, hAllPre⟩ :=
    hDrainPre (totalPreBarFuel L rank droppedExpertBarrierCfg s3) hRun3 (by simp [s3]) (Nat.le_refl _)
  have hRunT := run_trans hRun3 hRA
  obtain ⟨restB, g, hRB, hComp, hE0g⟩ :=
    drain_noExpBar_preserving_e0 L rank σ₀ (totalAllFuel L rank droppedExpertBarrierCfg t)
      hRunT hT0t (fun bx tx _ => hAllPre bx tx) (Nat.le_refl _)
  have hFinalVal : g.mem.cell (numTokensPerExpertAddr rank 0) = .of .nat (L.threadExpertCount 0 0 0) := by
    rw [hE0g, hE0t, hE0_s3]
  have hStrictLt : L.threadExpertCount 0 0 0 < L.specNumTokensPerExpert ⟨0, hE⟩ := by
    rw [← L.sum_threadExpertCount_eq_spec ⟨0, hE⟩]
    simp only [Nat.zero_div, Nat.zero_mod]
    have h01 : (⟨0, by omega⟩ : Fin L.threads) ≠ ⟨1, by omega⟩ := by simp [Fin.ext_iff]
    have hSub : ({⟨0, by omega⟩, ⟨1, by omega⟩} : Finset (Fin L.threads)) ⊆ Finset.univ :=
      Finset.subset_univ _
    have hLe := Finset.sum_le_sum_of_subset (f := fun tx : Fin L.threads => L.threadExpertCount 0 tx.val 0) hSub
    rw [Finset.sum_pair h01] at hLe
    dsimp only at hLe
    omega
  have hNe : g.mem.cell (numTokensPerExpertAddr rank 0) ≠ .of .nat (L.specNumTokensPerExpert ⟨0, hE⟩) := by
    rw [hFinalVal]
    intro heq
    have hr := congrArg (fun c => readNatOpt [some c]) heq
    simp only [readNatOpt_nat] at hr
    omega
  refine ⟨⟨_, g, run_trans hRunT hRB, hComp, hNe⟩, fun hImpl => ?_⟩
  exact hNe ((hImpl.2 _ g (run_trans hRunT hRB) hComp).1 ⟨0, hE⟩)

-- Helper: run thread `(L.smBegin, 0)` through `rankTokStore` and `rankShStore` in `droppedRankBarrierCfg`.
private theorem run_rankToks_noBar (L : LayoutParams) (rank : Rank)
    (hR : 1 ≤ L.numRanks) (hT : 2 ≤ L.threads) (σ₀ : DistState) :
    ∀ steps, steps ≤ (L.stridedTokens 0).length * L.rankCount L.smBegin →
    ∃ sched s,
      Run (k22Launch L rank droppedRankBarrierCfg)
        ((k22Launch L rank droppedRankBarrierCfg).initial σ₀) sched s ∧
      s.pc (layoutThread rank L.smBegin 0) =
        some (.ready (if steps < (L.stridedTokens 0).length * L.rankCount L.smBegin then
          .rankTokStore (steps / L.rankCount L.smBegin) (steps % L.rankCount L.smBegin)
        else .rankShStore 0)) ∧
      (∀ a, a ≠ layoutThread rank L.smBegin 0 →
        s.pc a = ((k22Launch L rank droppedRankBarrierCfg).initial σ₀).pc a) ∧
      (∀ q, q.region ≠ ("is_token_in_rank" : Triton.RegionName) → s.mem.cell q = σ₀.cell q) ∧
      (∀ o ∈ s.history,
        (∃ a, o = .segment a ∅ ∅) ∨ (∃ a k q v, o = .issued a ⟨a, .access k q .plain, v⟩)) := by
  have hRB := L.rank_bx_bounds ⟨0, hR⟩
  simp only [Nat.zero_div, Nat.add_zero] at hRB
  have hRCntPos : 0 < L.rankCount L.smBegin := L.rankCount_pos hRB.1 hRB.2
  intro steps
  induction steps with
  | zero =>
    intro _
    refine ⟨[], _, .nil _, ?_, fun _ _ => rfl, fun _ _ => rfl, by simp [Launch.initial]⟩
    have hnot : ¬ L.smBegin < L.smBegin := Nat.lt_irrefl _
    simp only [Launch.initial, k22Launch_start_thread L rank droppedRankBarrierCfg hRB.2 (by omega : 0 < L.threads),
      Option.map_some, k22StartPC, hnot, ↓reduceIte, Nat.zero_div, Nat.zero_mod]
    by_cases hTokPos : 0 < (L.stridedTokens 0).length
    · have hMulPos : 0 < (L.stridedTokens 0).length * L.rankCount L.smBegin := Nat.mul_pos hTokPos hRCntPos
      simp [hTokPos, hMulPos]
    · have hTokZ : (L.stridedTokens 0).length = 0 := by omega
      simp [hTokZ]
  | succ steps ih =>
    intro hLe
    obtain ⟨sched, s, hRun, hPC, hOtherPC, hMem, hPlain⟩ := ih (by omega)
    have hLt : steps < (L.stridedTokens 0).length * L.rankCount L.smBegin := by omega
    simp only [hLt, ↓reduceIte] at hPC
    set ti := steps / L.rankCount L.smBegin
    set col := steps % L.rankCount L.smBegin
    have htiLt : ti < (L.stridedTokens 0).length := (Nat.div_lt_iff_lt_mul hRCntPos).mpr hLt
    have hcolLt : col < L.rankCount L.smBegin := Nat.mod_lt steps hRCntPos
    have hBase := k22BaseInv_run L rank droppedRankBarrierCfg hRun
    have hNoIF := k22_noInFlight_of_run L rank droppedRankBarrierCfg hRun
    have hV : ValidPC L droppedRankBarrierCfg L.smBegin 0 (.rankTokStore ti col) :=
      ⟨hRB.1, hRB.2, htiLt, hcolLt⟩
    have hNext : k22Next L rank droppedRankBarrierCfg L.smBegin 0 (.rankTokStore ti col) =
        .emitGroup ⟨layoutThread rank L.smBegin 0,
          .access .store (isTokenInRankAddr rank ((L.stridedTokens 0)[ti]'htiLt).val (L.rankBegin L.smBegin + col)) .plain,
          .store (.of .bool (decide (0 < L.localIsInRank L.smBegin ((L.stridedTokens 0)[ti]'htiLt) col)))⟩ []
          (fun _ => if col + 1 < L.rankCount L.smBegin then .rankTokStore ti (col + 1)
                    else if ti + 1 < (L.stridedTokens 0).length then .rankTokStore (ti + 1) 0
                    else .rankShStore 0) := by
      simp [k22Next, htiLt]
    have hStep := k22_exec_one_ready_plain L rank droppedRankBarrierCfg hRB.2 (by omega)
      hBase hNoIF hPC hV hNext (.store _ _ _ _)
    have hDivMod := Nat.div_add_mod steps (L.rankCount L.smBegin)
    refine ⟨sched ++ _, _, run_trans hRun hStep, ?_, ?_, ?_, ?_⟩
    · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq]
      have hdm : L.rankCount L.smBegin * ti + col = steps := hDivMod
      by_cases hCol : col + 1 < L.rankCount L.smBegin
      · have hStep1 : steps + 1 = L.rankCount L.smBegin * ti + (col + 1) := by omega
        have hLt1 : steps + 1 < (L.stridedTokens 0).length * L.rankCount L.smBegin := by
          have hMul : (ti + 1) * L.rankCount L.smBegin ≤ (L.stridedTokens 0).length * L.rankCount L.smBegin :=
            Nat.mul_le_mul_right _ htiLt
          rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm ti] at hMul
          omega
        have hd : (steps + 1) / L.rankCount L.smBegin = ti := by
          rw [hStep1, Nat.mul_add_div hRCntPos, Nat.div_eq_of_lt hCol, Nat.add_zero]
        have hm : (steps + 1) % L.rankCount L.smBegin = col + 1 := by
          rw [hStep1, Nat.mul_add_mod, Nat.mod_eq_of_lt hCol]
        simp [hCol, hLt1, hd, hm]
      · have hcolEq : col + 1 = L.rankCount L.smBegin := by omega
        have hStep1 : steps + 1 = L.rankCount L.smBegin * (ti + 1) := by
          rw [Nat.mul_add, Nat.mul_one]; omega
        by_cases hTi : ti + 1 < (L.stridedTokens 0).length
        · have hLt1 : steps + 1 < (L.stridedTokens 0).length * L.rankCount L.smBegin := by
            have hMul : (ti + 1) * L.rankCount L.smBegin < (L.stridedTokens 0).length * L.rankCount L.smBegin :=
              (Nat.mul_lt_mul_right hRCntPos).mpr hTi
            rw [Nat.mul_comm] at hMul; omega
          have hd : (steps + 1) / L.rankCount L.smBegin = ti + 1 := by
            rw [hStep1, Nat.mul_div_cancel_left _ hRCntPos]
          have hm : (steps + 1) % L.rankCount L.smBegin = 0 := by
            rw [hStep1, Nat.mul_mod_right]
          simp [hCol, hTi, hLt1, hd, hm]
        · have hTiEq : ti + 1 = (L.stridedTokens 0).length := by omega
          have hNotLt : ¬ steps + 1 < (L.stridedTokens 0).length * L.rankCount L.smBegin := by
            rw [hStep1, hTiEq, Nat.mul_comm]; exact Nat.lt_irrefl _
          simp [hCol, hTi, hNotLt]
    · intro a ha; simp [Function.update_of_ne ha, hOtherPC a ha]
    · intro q hq
      dsimp only [k22Launch]
      rw [canonicalCellWrites.read_other s.mem _ _ _ (fun heq => hq (by rw [heq]; rfl))]
      exact hMem q hq
    · intro o ho
      simp only [List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at ho
      rcases ho with ho | rfl | rfl
      · exact hPlain o ho
      · exact Or.inl ⟨_, rfl⟩
      · exact Or.inr ⟨_, _, _, _, rfl⟩

private theorem run_rankShStores_noBar (L : LayoutParams) (rank : Rank)
    (hR : 1 ≤ L.numRanks) (hT : 2 ≤ L.threads) (σ₀ : DistState) :
    ∀ col, col ≤ L.rankCount L.smBegin →
    ∃ sched s,
      Run (k22Launch L rank droppedRankBarrierCfg)
        ((k22Launch L rank droppedRankBarrierCfg).initial σ₀) sched s ∧
      s.pc (layoutThread rank L.smBegin 0) =
        some (.ready (if col < L.rankCount L.smBegin then .rankShStore col else .rankRedLoad 0 0)) ∧
      (∀ a, a ≠ layoutThread rank L.smBegin 0 →
        s.pc a = ((k22Launch L rank droppedRankBarrierCfg).initial σ₀).pc a) ∧
      (∀ c, c < col → s.mem.cell (shRankAddr rank L.smBegin 0 c) = .of .nat (L.threadRankCount L.smBegin 0 c)) ∧
      (∀ q, q.region ≠ ("is_token_in_rank" : Triton.RegionName) → (∀ c, q ≠ shRankAddr rank L.smBegin 0 c) →
        s.mem.cell q = σ₀.cell q) ∧
      (∀ o ∈ s.history,
        (∃ a, o = .segment a ∅ ∅) ∨ (∃ a k q v, o = .issued a ⟨a, .access k q .plain, v⟩)) := by
  have hRB := L.rank_bx_bounds ⟨0, hR⟩
  simp only [Nat.zero_div, Nat.add_zero] at hRB
  have hRCntPos : 0 < L.rankCount L.smBegin := L.rankCount_pos hRB.1 hRB.2
  intro col
  induction col with
  | zero =>
    intro _
    obtain ⟨sched, s, hRun, hPC, hOther, hMem, hPlain⟩ :=
      run_rankToks_noBar L rank hR hT σ₀ ((L.stridedTokens 0).length * L.rankCount L.smBegin) (Nat.le_refl _)
    simp only [Nat.lt_irrefl, ↓reduceIte] at hPC
    exact ⟨sched, s, hRun, by simp [hPC, hRCntPos], hOther, fun _ hc => by omega, fun q hq _ => hMem q hq, hPlain⟩
  | succ col ih =>
    intro hLe
    obtain ⟨sched, s, hRun, hPC, hOther, hSh, hMem, hPlain⟩ := ih (by omega)
    have hLt : col < L.rankCount L.smBegin := by omega
    simp only [hLt, ↓reduceIte] at hPC
    have hBase := k22BaseInv_run L rank droppedRankBarrierCfg hRun
    have hNoIF := k22_noInFlight_of_run L rank droppedRankBarrierCfg hRun
    have hV : ValidPC L droppedRankBarrierCfg L.smBegin 0 (.rankShStore col) := ⟨hRB.1, hRB.2, hLt⟩
    have hNext : k22Next L rank droppedRankBarrierCfg L.smBegin 0 (.rankShStore col) =
        .emitGroup ⟨layoutThread rank L.smBegin 0, .access .store (shRankAddr rank L.smBegin 0 col) .plain,
          .store (.of .nat (L.threadRankCount L.smBegin 0 col))⟩ []
          (fun _ => if col + 1 < L.rankCount L.smBegin then .rankShStore (col + 1) else .rankRedLoad 0 0) := by
      simp [k22Next, droppedRankBarrierCfg, hRCntPos]
    have hStep := k22_exec_one_ready_plain L rank droppedRankBarrierCfg hRB.2 (by omega)
      hBase hNoIF hPC hV hNext (.store _ _ _ _)
    refine ⟨sched ++ _, _, run_trans hRun hStep, by simp, ?_, ?_, ?_, ?_⟩
    · intro a ha; simp [Function.update_of_ne ha, hOther a ha]
    · intro c hc
      by_cases hceq : c = col
      · subst hceq; exact canonicalCellWrites.read_same s.mem _ _
      · dsimp only [k22Launch]
        rw [canonicalCellWrites.read_other s.mem _ _ _ (fun h => hceq (shRankAddr_inj h).2.2.2)]
        exact hSh c (by omega)
    · intro q hq1 hq2
      dsimp only [k22Launch]
      rw [canonicalCellWrites.read_other s.mem _ _ _ (hq2 col)]
      exact hMem q hq1 hq2
    · intro o ho
      simp only [List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at ho
      rcases ho with ho | rfl | rfl
      · exact hPlain o ho
      · exact Or.inl ⟨_, rfl⟩
      · exact Or.inr ⟨_, _, _, _, rfl⟩

/-- **DL-85 Negative Control (iii) — dropped rank barrier (`DL:147`) causes cross-thread `DataRace` (`¬ DRF`):**
for ANY symbolic `L` with `2 ≤ L.threads` and `1 ≤ L.numRanks`, dropping the compiler-inserted
shared-memory barrier before `DL:147` produces an explicit unordered plain-load / plain-store
data race on `tokens_per_rank_per_thread[1, 0]` between thread `0` and thread `1` in CTA `smBegin`. -/
theorem neg_k22_droppedRankBarrier_not_drf (L : LayoutParams) (rank : Rank) (σ₀ : DistState)
    (hR : 1 ≤ L.numRanks) (hT : 2 ≤ L.threads) :
    ¬ DRF (k22Launch L rank droppedRankBarrierCfg) σ₀ := by
  intro hDRF
  have hRB := L.rank_bx_bounds ⟨0, hR⟩
  simp only [Nat.zero_div, Nat.add_zero] at hRB
  have hRCntPos : 0 < L.rankCount L.smBegin := L.rankCount_pos hRB.1 hRB.2
  obtain ⟨sched0, s0, hRun0, hPC0, hOther0, _, _, hPlain0⟩ :=
    run_rankShStores_noBar L rank hR hT σ₀ (L.rankCount L.smBegin) (Nat.le_refl _)
  simp only [Nat.lt_irrefl, ↓reduceIte] at hPC0
  -- Thread 0 executes `rankRedLoad 0` then `rankRedLoad 1` (reading `shRankAddr rank L.smBegin 1 0`)
  obtain ⟨s1, hs1, hStepL0⟩ := k22_exec_one_ready_plain_ex L rank droppedRankBarrierCfg hRB.2 (by omega)
    (k22BaseInv_run L rank droppedRankBarrierCfg hRun0)
    (k22_noInFlight_of_run L rank droppedRankBarrierCfg hRun0)
    hPC0 ⟨hRB.1, hRB.2, hRCntPos, by omega⟩ (by rfl) (.load _ _ _)
  have hRun1 := run_trans hRun0 hStepL0
  have hPC1 : s1.pc (layoutThread rank L.smBegin 0) =
      some (.ready (.rankRedLoad 1 (0 + readNatOpt [some (s0.mem.cell (shRankAddr rank L.smBegin 0 0))]))) := by
    simp [hs1, show (1 : Nat) < L.threads by omega]
  obtain ⟨s2, hs2, hStepL1⟩ := k22_exec_one_ready_plain_ex L rank droppedRankBarrierCfg hRB.2 (by omega)
    (k22BaseInv_run L rank droppedRankBarrierCfg hRun1)
    (k22_noInFlight_of_run L rank droppedRankBarrierCfg hRun1)
    hPC1 ⟨hRB.1, hRB.2, hRCntPos, by omega⟩ (by rfl) (.load _ _ _)
  have hRun2 := run_trans hRun1 hStepL1
  -- Now run thread 1 (`layoutThread rank L.smBegin 1`) through its `rankTokStore`s up to `rankShStore 0`!
  have hne10 : layoutThread rank L.smBegin 1 ≠ layoutThread rank L.smBegin 0 := fun h => by
    have := (layoutThread_inj h).2.2; omega
  have hRunT1Toks : ∀ steps, steps ≤ (L.stridedTokens 1).length * L.rankCount L.smBegin →
      ∃ sched s,
        Run (k22Launch L rank droppedRankBarrierCfg) s2 sched s ∧
        s.history.take s2.history.length = s2.history ∧
        s2.history.length ≤ s.history.length ∧
        s.pc (layoutThread rank L.smBegin 1) =
          some (.ready (if steps < (L.stridedTokens 1).length * L.rankCount L.smBegin then
            .rankTokStore (steps / L.rankCount L.smBegin) (steps % L.rankCount L.smBegin)
          else .rankShStore 0)) ∧
        (∀ o ∈ s.history,
          (∃ a, o = .segment a ∅ ∅) ∨ (∃ a k q v, o = .issued a ⟨a, .access k q .plain, v⟩)) := by
    have hPlain2 : ∀ o ∈ s2.history,
        (∃ a, o = .segment a ∅ ∅) ∨ (∃ a k q v, o = .issued a ⟨a, .access k q .plain, v⟩) := by
      intro o ho
      simp only [hs2, hs1, List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at ho
      rcases ho with ((ho | rfl | rfl) | rfl | rfl)
      · exact hPlain0 o ho
      · exact Or.inl ⟨_, rfl⟩
      · exact Or.inr ⟨_, _, _, _, rfl⟩
      · exact Or.inl ⟨_, rfl⟩
      · exact Or.inr ⟨_, _, _, _, rfl⟩
    intro steps
    induction steps with
    | zero =>
      intro _
      refine ⟨[], s2, .nil _, by simp, Nat.le_refl _, ?_, hPlain2⟩
      have hnot : ¬ L.smBegin < L.smBegin := Nat.lt_irrefl _
      have hStart : s2.pc (layoutThread rank L.smBegin 1) = some (.ready (k22StartPC L L.smBegin 1)) := by
        simp [hs2, hs1, Function.update_of_ne hne10, hOther0 _ hne10, Launch.initial,
          k22Launch_start_thread L rank droppedRankBarrierCfg hRB.2 (by omega : 1 < L.threads)]
      rw [hStart]; unfold k22StartPC; simp only [hnot, ↓reduceIte, Nat.zero_div, Nat.zero_mod]
      by_cases hTokPos : 0 < (L.stridedTokens 1).length
      · have hMulPos : 0 < (L.stridedTokens 1).length * L.rankCount L.smBegin := Nat.mul_pos hTokPos hRCntPos
        simp [hTokPos, hMulPos]
      · have hTokZ : (L.stridedTokens 1).length = 0 := by omega
        simp [hTokZ]
    | succ steps ih =>
      intro hLe
      obtain ⟨sched, s, hR', hTake, hLenLe, hPCs, hPl⟩ := ih (by omega)
      have hLt : steps < (L.stridedTokens 1).length * L.rankCount L.smBegin := by omega
      simp only [hLt, ↓reduceIte] at hPCs
      set ti := steps / L.rankCount L.smBegin
      set col := steps % L.rankCount L.smBegin
      have htiLt : ti < (L.stridedTokens 1).length := (Nat.div_lt_iff_lt_mul hRCntPos).mpr hLt
      have hcolLt : col < L.rankCount L.smBegin := Nat.mod_lt steps hRCntPos
      have hRunFull := run_trans hRun2 hR'
      have hV : ValidPC L droppedRankBarrierCfg L.smBegin 1 (.rankTokStore ti col) :=
        ⟨hRB.1, hRB.2, htiLt, hcolLt⟩
      have hNext : k22Next L rank droppedRankBarrierCfg L.smBegin 1 (.rankTokStore ti col) =
          .emitGroup ⟨layoutThread rank L.smBegin 1,
            .access .store (isTokenInRankAddr rank ((L.stridedTokens 1)[ti]'htiLt).val (L.rankBegin L.smBegin + col)) .plain,
            .store (.of .bool (decide (0 < L.localIsInRank L.smBegin ((L.stridedTokens 1)[ti]'htiLt) col)))⟩ []
            (fun _ => if col + 1 < L.rankCount L.smBegin then .rankTokStore ti (col + 1)
                      else if ti + 1 < (L.stridedTokens 1).length then .rankTokStore (ti + 1) 0
                      else .rankShStore 0) := by
        simp [k22Next, htiLt]
      have hStep := k22_exec_one_ready_plain L rank droppedRankBarrierCfg hRB.2 (by omega)
        (k22BaseInv_run L rank droppedRankBarrierCfg hRunFull)
        (k22_noInFlight_of_run L rank droppedRankBarrierCfg hRunFull)
        hPCs hV hNext (.store _ _ _ _)
      have hDivMod := Nat.div_add_mod steps (L.rankCount L.smBegin)
      refine ⟨sched ++ _, _, run_trans hR' hStep, ?_, by simp; omega, ?_, ?_⟩
      · rw [List.take_append_of_le_length hLenLe]; exact hTake
      · simp only [Function.update_self, Option.some.injEq, Cursor.ready.injEq]
        have hdm : L.rankCount L.smBegin * ti + col = steps := hDivMod
        by_cases hCol : col + 1 < L.rankCount L.smBegin
        · have hStep1 : steps + 1 = L.rankCount L.smBegin * ti + (col + 1) := by omega
          have hLt1 : steps + 1 < (L.stridedTokens 1).length * L.rankCount L.smBegin := by
            have hMul : (ti + 1) * L.rankCount L.smBegin ≤ (L.stridedTokens 1).length * L.rankCount L.smBegin :=
              Nat.mul_le_mul_right _ htiLt
            rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm ti] at hMul
            omega
          have hd : (steps + 1) / L.rankCount L.smBegin = ti := by
            rw [hStep1, Nat.mul_add_div hRCntPos, Nat.div_eq_of_lt hCol, Nat.add_zero]
          have hm : (steps + 1) % L.rankCount L.smBegin = col + 1 := by
            rw [hStep1, Nat.mul_add_mod, Nat.mod_eq_of_lt hCol]
          simp [hCol, hLt1, hd, hm]
        · have hcolEq : col + 1 = L.rankCount L.smBegin := by omega
          have hStep1 : steps + 1 = L.rankCount L.smBegin * (ti + 1) := by
            rw [Nat.mul_add, Nat.mul_one]; omega
          by_cases hTi : ti + 1 < (L.stridedTokens 1).length
          · have hLt1 : steps + 1 < (L.stridedTokens 1).length * L.rankCount L.smBegin := by
              have hMul : (ti + 1) * L.rankCount L.smBegin < (L.stridedTokens 1).length * L.rankCount L.smBegin :=
                (Nat.mul_lt_mul_right hRCntPos).mpr hTi
              rw [Nat.mul_comm] at hMul; omega
            have hd : (steps + 1) / L.rankCount L.smBegin = ti + 1 := by
              rw [hStep1, Nat.mul_div_cancel_left _ hRCntPos]
            have hm : (steps + 1) % L.rankCount L.smBegin = 0 := by
              rw [hStep1, Nat.mul_mod_right]
            simp [hCol, hTi, hLt1, hd, hm]
          · have hTiEq : ti + 1 = (L.stridedTokens 1).length := by omega
            have hNotLt : ¬ steps + 1 < (L.stridedTokens 1).length * L.rankCount L.smBegin := by
              rw [hStep1, hTiEq, Nat.mul_comm]; exact Nat.lt_irrefl _
            simp [hCol, hTi, hNotLt]
      · intro o ho
        simp only [List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at ho
        rcases ho with ho | rfl | rfl
        · exact hPl o ho
        · exact Or.inl ⟨_, rfl⟩
        · exact Or.inr ⟨_, _, _, _, rfl⟩
  obtain ⟨schedT1, s3, hRunT1, hTake3, hLen3, hPC3, hPlain3⟩ :=
    hRunT1Toks ((L.stridedTokens 1).length * L.rankCount L.smBegin) (Nat.le_refl _)
  simp only [Nat.lt_irrefl, ↓reduceIte] at hPC3
  have hRun3 := run_trans hRun2 hRunT1
  -- Fire `rankShStore 0` on thread 1 (writes `shRankAddr rank L.smBegin 1 0`)!
  obtain ⟨s4, hs4, hStepS1⟩ := k22_exec_one_ready_plain_ex L rank droppedRankBarrierCfg hRB.2 (by omega)
    (k22BaseInv_run L rank droppedRankBarrierCfg hRun3)
    (k22_noInFlight_of_run L rank droppedRankBarrierCfg hRun3)
    hPC3 ⟨hRB.1, hRB.2, hRCntPos⟩ (by rfl) (.store _ _ _ _)
  have hRun4 := run_trans hRun3 hStepS1
  apply hDRF _ s4 hRun4
  have hPlain4 : ∀ o ∈ s4.history,
      (∃ a, o = .segment a ∅ ∅) ∨ (∃ a k q v, o = .issued a ⟨a, .access k q .plain, v⟩) := by
    intro o ho
    simp only [hs4, List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at ho
    rcases ho with ho | rfl | rfl
    · exact hPlain3 o ho
    · exact Or.inl ⟨_, rfl⟩
    · exact Or.inr ⟨_, _, _, _, rfl⟩
  set iLoad := s0.history.length + 3
  set jStore := s3.history.length + 1
  have hLenS2 : s2.history.length = s0.history.length + 4 := by simp [hs2, hs1]
  have hiLtS2 : iLoad < s2.history.length := by omega
  have hAtI_s2 : s2.history[iLoad]? =
      some (.issued (layoutThread rank L.smBegin 0)
        ⟨layoutThread rank L.smBegin 0, .access .load (shRankAddr rank L.smBegin 1 0) .plain, .noValue⟩) := by
    have hEq2 : s2.history = s0.history ++
        [.segment (layoutThread rank L.smBegin 0) ∅ ∅,
         .issued (layoutThread rank L.smBegin 0) ⟨layoutThread rank L.smBegin 0, .access .load (shRankAddr rank L.smBegin 0 0) .plain, .noValue⟩,
         .segment (layoutThread rank L.smBegin 0) ∅ ∅,
         .issued (layoutThread rank L.smBegin 0) ⟨layoutThread rank L.smBegin 0, .access .load (shRankAddr rank L.smBegin 1 0) .plain, .noValue⟩] := by
      simp [hs2, hs1, List.append_assoc]
    rw [hEq2, List.getElem?_append_right (by omega : s0.history.length ≤ iLoad)]
    simp [iLoad]
  have hAtI : s4.history[iLoad]? =
      some (.issued (layoutThread rank L.smBegin 0)
        ⟨layoutThread rank L.smBegin 0, .access .load (shRankAddr rank L.smBegin 1 0) .plain, .noValue⟩) := by
    have hiLt3 : iLoad < s3.history.length := Nat.lt_of_lt_of_le hiLtS2 hLen3
    rw [hs4]; dsimp only
    rw [List.getElem?_append_left hiLt3]
    have htk : (s3.history.take s2.history.length)[iLoad]? = s3.history[iLoad]? :=
      List.getElem?_take_of_lt hiLtS2
    rw [← htk, hTake3, hAtI_s2]
  have hAtJ : s4.history[jStore]? =
      some (.issued (layoutThread rank L.smBegin 1)
        ⟨layoutThread rank L.smBegin 1, .access .store (shRankAddr rank L.smBegin 1 0) .plain,
          .store (.of .nat (L.threadRankCount L.smBegin 1 0))⟩) := by
    rw [hs4]; dsimp only
    rw [List.getElem?_append_right (by omega : s3.history.length ≤ jStore)]
    simp [jStore]
  refine ⟨iLoad, jStore, _, _, shRankAddr rank L.smBegin 1 0, .load, .store, .plain, .plain,
    by omega, hAtI, hAtJ, by simp [Occurrence.access, Event.accesses],
    by simp [Occurrence.access, Event.accesses], Or.inr rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hHB
  obtain ⟨a, ha1, ha2⟩ := plain_only_hb_same_program hPlain4 hHB
  rw [hAtI] at ha1; rw [hAtJ] at ha2
  simp [Occurrence.program?] at ha1 ha2
  exact hne10 (ha2.trans ha1.symm)

private theorem run_rankRed_stale (L : LayoutParams) (rank : Rank)
    (hR : 1 ≤ L.numRanks) (hT : 2 ≤ L.threads) {σ₀ : DistState}
    (hCleared : ∀ i, 1 ≤ i → i < L.threads → σ₀.cell (shRankAddr rank L.smBegin i 0) = .of .nat 0)
    {sched0 : Schedule} {s0 : Config K22PC}
    (hRun0 : Run (k22Launch L rank droppedRankBarrierCfg)
      ((k22Launch L rank droppedRankBarrierCfg).initial σ₀) sched0 s0)
    (hPC0 : s0.pc (layoutThread rank L.smBegin 0) = some (.ready (.rankRedLoad 0 0)))
    (hSh0 : s0.mem.cell (shRankAddr rank L.smBegin 0 0) = .of .nat (L.threadRankCount L.smBegin 0 0))
    (hOtherMem : ∀ q, q.region ≠ ("is_token_in_rank" : Triton.RegionName) → (∀ c, q ≠ shRankAddr rank L.smBegin 0 c) →
      s0.mem.cell q = σ₀.cell q) :
    ∀ k, 1 ≤ k → k ≤ L.threads →
    ∃ sched s,
      Run (k22Launch L rank droppedRankBarrierCfg) s0 sched s ∧
      s.mem = s0.mem ∧
      (∀ a, a ≠ layoutThread rank L.smBegin 0 → s.pc a = s0.pc a) ∧
      s.pc (layoutThread rank L.smBegin 0) =
        some (.ready (if k < L.threads then .rankRedLoad k (L.threadRankCount L.smBegin 0 0)
                      else .rankGlobalStore (L.threadRankCount L.smBegin 0 0))) := by
  have hRB := L.rank_bx_bounds ⟨0, hR⟩
  simp only [Nat.zero_div, Nat.add_zero] at hRB
  have hRCntPos : 0 < L.rankCount L.smBegin := L.rankCount_pos hRB.1 hRB.2
  intro k
  induction k with
  | zero => intro h; omega
  | succ k ih =>
    intro _ hkLe
    by_cases hk0 : k = 0
    · subst hk0
      have hStep := k22_exec_one_ready_plain L rank droppedRankBarrierCfg hRB.2 (by omega)
        (k22BaseInv_run L rank droppedRankBarrierCfg hRun0)
        (k22_noInFlight_of_run L rank droppedRankBarrierCfg hRun0)
        hPC0 ⟨hRB.1, hRB.2, hRCntPos, by omega⟩ (by rfl) (.load _ _ _)
      refine ⟨_, _, hStep, rfl, fun a ha => Function.update_of_ne ha _ _, ?_⟩
      simp [hSh0, readNatOpt_nat, show (1 : Nat) < L.threads by omega]
    · obtain ⟨sched, s, hRunS, hMemEq, hOther, hPCs⟩ := ih (by omega) (by omega)
      have hkLt : k < L.threads := by omega
      simp only [hkLt, ↓reduceIte] at hPCs
      have hRunFull := run_trans hRun0 hRunS
      have hStep := k22_exec_one_ready_plain L rank droppedRankBarrierCfg hRB.2 (by omega)
        (k22BaseInv_run L rank droppedRankBarrierCfg hRunFull)
        (k22_noInFlight_of_run L rank droppedRankBarrierCfg hRunFull)
        hPCs ⟨hRB.1, hRB.2, hRCntPos, hkLt⟩ (by rfl) (.load _ _ _)
      have hCellK : s.mem.cell (shRankAddr rank L.smBegin k 0) = .of .nat 0 := by
        rw [hMemEq, hOtherMem _ (by simp [shRankAddr]) (fun c heq => hk0 (shRankAddr_inj heq).2.2.1)]
        exact hCleared k (by omega) hkLt
      refine ⟨sched ++ _, _, run_trans hRunS hStep, hMemEq,
        fun a ha => by simp only [Function.update_of_ne ha]; exact hOther a ha, ?_⟩
      simp [hCellK, readNatOpt_nat]

private theorem drain_noRankBar_preserving_r0 (L : LayoutParams) (rank : Rank)
    (σ₀ : DistState) :
    ∀ n {sched : Schedule} {s : Config K22PC},
      Run (k22Launch L rank droppedRankBarrierCfg)
        ((k22Launch L rank droppedRankBarrierCfg).initial σ₀) sched s →
      s.pc (layoutThread rank L.smBegin 0) = none →
      (∀ (bx : Fin L.numSMs) (tx : Fin L.threads), bx.val < L.smBegin →
        ¬ isPreBarrier L rank droppedRankBarrierCfg bx.val tx.val (s.pc (layoutThread rank bx.val tx.val))) →
      totalAllFuel L rank droppedRankBarrierCfg s ≤ n →
      ∃ rest g, Run (k22Launch L rank droppedRankBarrierCfg) s rest g ∧ Complete g ∧
        g.mem.cell (numTokensPerRankAddr rank 0) = s.mem.cell (numTokensPerRankAddr rank 0) := by
  intro n
  induction n with
  | zero =>
    intro sched s hRun _ _ hLe
    have hBase := k22BaseInv_run L rank droppedRankBarrierCfg hRun
    refine ⟨[], s, .nil _, ⟨?_, by simp [hBase.pendingNil]⟩, rfl⟩
    intro a
    by_contra hne
    obtain ⟨bx, tx, hbx, htx, rfl⟩ := hBase.pcRange a hne
    have hCurV := hBase.validCur bx tx hbx htx
    have hZero : cursorFuel L rank droppedRankBarrierCfg bx tx (s.pc (layoutThread rank bx tx)) = 0 := by
      have h1 : cursorFuel L rank droppedRankBarrierCfg bx tx (s.pc (layoutThread rank bx tx)) ≤
          totalAllFuel L rank droppedRankBarrierCfg s := by
        unfold totalAllFuel
        calc cursorFuel L rank droppedRankBarrierCfg bx tx (s.pc (layoutThread rank bx tx))
            ≤ ∑ tx' : Fin L.threads, cursorFuel L rank droppedRankBarrierCfg bx tx'.val (s.pc (layoutThread rank bx tx'.val)) :=
              Finset.single_le_sum
                (f := fun tx' : Fin L.threads => cursorFuel L rank droppedRankBarrierCfg bx tx'.val (s.pc (layoutThread rank bx tx'.val)))
                (fun _ _ => Nat.zero_le _) (Finset.mem_univ (⟨tx, htx⟩ : Fin L.threads))
          _ ≤ _ := Finset.single_le_sum
              (f := fun bx' : Fin L.numSMs => ∑ tx' : Fin L.threads,
                cursorFuel L rank droppedRankBarrierCfg bx'.val tx'.val (s.pc (layoutThread rank bx'.val tx'.val)))
              (fun _ _ => Nat.zero_le _) (Finset.mem_univ (⟨bx, hbx⟩ : Fin L.numSMs))
      omega
    cases hpc : s.pc (layoutThread rank bx tx) with
    | none => exact hne hpc
    | some cur =>
      rw [hpc] at hCurV hZero
      cases cur with
      | ready pc =>
        have hPos : 0 < pcFuel L bx tx pc := by cases pc <;> simp [pcFuel]
        simp only [cursorFuel] at hZero; omega
      | waiting h t k =>
        obtain ⟨pc, hV, hNext⟩ := hCurV
        have hEx : ∃ pc', ValidPC L droppedRankBarrierCfg bx tx pc' ∧
            k22Next L rank droppedRankBarrierCfg bx tx pc' = .emitGroup h t k := ⟨pc, hV, hNext⟩
        have hPos : 0 < pcFuel L bx tx hEx.choose := by cases hEx.choose <;> simp [pcFuel]
        simp only [cursorFuel, hEx, ↓reduceDIte] at hZero; omega
  | succ n ih =>
    intro sched s hRun hT0Done hExpPost hLe
    have hBase := k22BaseInv_run L rank droppedRankBarrierCfg hRun
    have hNoIF := k22_noInFlight_of_run L rank droppedRankBarrierCfg hRun
    by_cases hDone : ∀ a, s.pc a = none
    · exact ⟨[], s, .nil _, ⟨hDone, by simp [hBase.pendingNil]⟩, rfl⟩
    · push Not at hDone
      obtain ⟨a, hne⟩ := hDone
      obtain ⟨bx, tx, hbx, htx, rfl⟩ := hBase.pcRange a hne
      have hneR0 : layoutThread rank bx tx ≠ layoutThread rank L.smBegin 0 := fun heq => by
        rw [heq] at hne; exact hne hT0Done
      have hCurV := hBase.validCur bx tx hbx htx
      have hSumDec : ∀ (s' : Config K22PC),
          (∀ b, b ≠ layoutThread rank bx tx → s'.pc b = s.pc b) →
          cursorFuel L rank droppedRankBarrierCfg bx tx (s'.pc (layoutThread rank bx tx)) <
          cursorFuel L rank droppedRankBarrierCfg bx tx (s.pc (layoutThread rank bx tx)) →
          totalAllFuel L rank droppedRankBarrierCfg s' < totalAllFuel L rank droppedRankBarrierCfg s := by
        intro s' hOther hLt
        unfold totalAllFuel
        apply Finset.sum_lt_sum
        · intro bx' _
          apply Finset.sum_le_sum
          intro tx' _
          by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
          · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq; subst h1; subst h2; exact Nat.le_of_lt hLt
          · rw [hOther _ hEq]
        · refine ⟨⟨bx, hbx⟩, Finset.mem_univ _, ?_⟩
          apply Finset.sum_lt_sum
          · intro tx' _
            by_cases hEq : layoutThread rank bx tx'.val = layoutThread rank bx tx
            · obtain ⟨_, _, h2⟩ := layoutThread_inj hEq; subst h2; exact Nat.le_of_lt hLt
            · rw [hOther _ hEq]
          · exact ⟨⟨tx, htx⟩, Finset.mem_univ _, hLt⟩
      cases hpc : s.pc (layoutThread rank bx tx) with
      | none => exact absurd hpc hne
      | some cur =>
        rw [hpc] at hCurV
        cases cur with
        | ready pc =>
          have hStep : step (k22Launch L rank droppedRankBarrierCfg) s (.agent (layoutThread rank bx tx))
              { s with
                history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
                pc := Function.update s.pc (layoutThread rank bx tx)
                  (((k22Launch L rank droppedRankBarrierCfg).program (layoutThread rank bx tx)).next pc s.mem).cursor } :=
            step.segment hpc rfl rfl (fun p hp => by simp [k22Launch, k22EmptySeg] at hp) rfl
          have hFuelLt : cursorFuel L rank droppedRankBarrierCfg bx tx
              ((((k22Launch L rank droppedRankBarrierCfg).program (layoutThread rank bx tx)).next pc s.mem).cursor) <
              cursorFuel L rank droppedRankBarrierCfg bx tx (some (.ready pc)) := by
            rw [k22Launch_program_next L rank droppedRankBarrierCfg hbx htx]
            have hPos : 0 < pcFuel L bx tx pc := by cases pc <;> simp [pcFuel]
            cases hn : k22Next L rank droppedRankBarrierCfg bx tx pc with
            | finish => simp [Next.cursor, cursorFuel]; omega
            | emitGroup h t k =>
              have hEx : ∃ pc', ValidPC L droppedRankBarrierCfg bx tx pc' ∧
                  k22Next L rank droppedRankBarrierCfg bx tx pc' = .emitGroup h t k := ⟨pc, hCurV, hn⟩
              have hChoose : hEx.choose = pc :=
                k22Next_same_emission_eq_pc L rank droppedRankBarrierCfg hEx.choose_spec.1 hCurV hEx.choose_spec.2 hn
              simp only [Next.cursor, cursorFuel, hEx, ↓reduceDIte, hChoose]; omega
          have hLt := hSumDec
            { s with
              history := s.history ++ [.segment (layoutThread rank bx tx) ∅ ∅]
              pc := Function.update s.pc (layoutThread rank bx tx)
                (((k22Launch L rank droppedRankBarrierCfg).program (layoutThread rank bx tx)).next pc s.mem).cursor }
            (fun b hb => Function.update_of_ne hb _ _) (by simpa [hpc] using hFuelLt)
          have hRun' := run_trans hRun (.cons hStep (.nil _))
          have hEP' : ∀ (bx' : Fin L.numSMs) (tx' : Fin L.threads), bx'.val < L.smBegin →
              ¬ isPreBarrier L rank droppedRankBarrierCfg bx'.val tx'.val
                (Function.update s.pc (layoutThread rank bx tx)
                  (((k22Launch L rank droppedRankBarrierCfg).program (layoutThread rank bx tx)).next pc s.mem).cursor
                  (layoutThread rank bx'.val tx'.val)) := by
            intro bx' tx' hlt
            by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
            · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq
              have hOld := hExpPost bx' tx' hlt
              simp only [isPreBarrier, hlt, ↓reduceIte, not_not] at hOld ⊢
              rw [h1, h2] at hOld ⊢
              exact (cursorPred_update_segment L rank droppedRankBarrierCfg hbx htx hpc hCurV
                (fun pc => expArrivedPC pc = Bool.true) rfl (bx' := bx) (tx' := tx)).mpr hOld
            · simp only [Function.update_of_ne hEq]; exact hExpPost bx' tx' hlt
          obtain ⟨rest, g, hRest, hComp, hR0⟩ :=
            ih hRun' (by simp only [Function.update_of_ne (Ne.symm hneR0)]; exact hT0Done) hEP' (by omega)
          exact ⟨_ :: rest, g, .cons hStep hRest, hComp, hR0⟩
        | waiting h t k =>
          obtain ⟨pc, hV, hNext⟩ := hCurV
          obtain ⟨rfl, hAct⟩ := k22Next_singleton_actor L rank droppedRankBarrierCfg hNext
          have hAcc := k22_emission_accessible L rank droppedRankBarrierCfg hV hNext
          have hOwned : ∀ x ∈ [h], x.actor.within (layoutThread rank bx tx) := by
            intro x hx; simp only [List.mem_singleton] at hx; subst hx; rw [hAct]; rfl
          have hNoPendFence : ¬ PendingFence s.toMachine h := by
            rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> simp [hBase.pendingNil] at ho
          have hFire : ∃ mem pend v, Fire (k22Launch L rank droppedRankBarrierCfg) s.toMachine h mem pend v ∧
              mem.cell (numTokensPerRankAddr rank 0) = s.mem.cell (numTokensPerRankAddr rank 0) := by
            cases pc with
            | done => simp [k22Next] at hNext
            | rankBarArrive => simp [ValidPC, droppedRankBarrierCfg] at hV
            | rankBarWait => simp [ValidPC, droppedRankBarrierCfg] at hV
            | expBarWait =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              have hSum := counterValue_phase_eq_sum L rank droppedRankBarrierCfg hBase (Or.inl ⟨rfl, hV.1⟩)
              have hEn : 1 * L.threads ≤
                  Counter.value (k22Launch L rank droppedRankBarrierCfg).initialCount s.trace (.phase (layoutCta rank bx) 0) := by
                rw [hSum, Nat.one_mul]
                have hEach : ∀ tx' : Fin L.threads,
                    Trace.arrivals s.trace (layoutThread rank bx tx'.val) (.phase (layoutCta rank bx) 0) = 1 := by
                  intro tx'
                  have hNP := hExpPost ⟨bx, hbx⟩ tx' hV.1
                  simp only [isPreBarrier, hV.1, ↓reduceIte, not_not] at hNP
                  rw [hBase.expArrCount bx tx'.val hV.1 tx'.isLt, if_pos hNP]
                  rfl
                simp [hEach]
              exact ⟨_, _, _, .wait _ _ _ _ _ _ rfl hEn, rfl⟩
            | rankGlobalStore acc =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              have hneAddr : numTokensPerRankAddr rank 0 ≠ numTokensPerRankAddr rank (L.rankBegin bx + tx) := by
                intro heq
                simp only [numTokensPerRankAddr, Addr.mk.injEq, true_and] at heq
                have hRC0 : 0 < L.rankCount L.smBegin :=
                  L.rankCount_pos (Nat.le_refl _) (by have := hV.1; have := hV.2.1; omega)
                have hU := L.rank_unique (Nat.le_refl _) hV.1 hRC0 hV.2.2
                  (by simpa [LayoutParams.rankBegin] using heq)
                exact hneR0 (by rw [← hU.1, ← hU.2])
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ hneAddr⟩
            | expStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerRankAddr, shExpertAddr])⟩
            | expBarArrive =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .bump _ _ _ (fun _ => rfl), rfl⟩
            | expRedLoad _ _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .load _ _ _, rfl⟩
            | expGlobalStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerRankAddr, numTokensPerExpertAddr])⟩
            | rankTokStore _ _ =>
              simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext
              obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerRankAddr, isTokenInRankAddr])⟩
            | rankShStore _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .store _ _ _ _, canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerRankAddr, shRankAddr])⟩
            | rankRedLoad _ _ =>
              simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
              exact ⟨_, _, _, .load _ _ _, rfl⟩
          obtain ⟨mem, pend, v, fire, hMemR0⟩ := hFire
          have hStep := step.fire hpc hOwned
            (.cons hAcc (fun _ p _ _ => hNoIF p) hNoPendFence fire (.nil _))
          have hEx : ∃ pc', ValidPC L droppedRankBarrierCfg bx tx pc' ∧
              k22Next L rank droppedRankBarrierCfg bx tx pc' = .emitGroup h [] k := ⟨pc, hV, hNext⟩
          have hChoose : hEx.choose = pc :=
            k22Next_same_emission_eq_pc L rank droppedRankBarrierCfg hEx.choose_spec.1 hV hEx.choose_spec.2 hNext
          have hPC_lt := pcFuel_cont_lt L rank droppedRankBarrierCfg hV hNext [v]
          have hFuelLt : cursorFuel L rank droppedRankBarrierCfg bx tx (some (.ready (k [v]))) <
              cursorFuel L rank droppedRankBarrierCfg bx tx (some (.waiting h [] k)) := by
            simp only [cursorFuel, hEx, ↓reduceDIte, hChoose]; omega
          have hLt := hSumDec
            { mem := mem, history := s.history ++ [.issued (layoutThread rank bx tx) h],
              pending := pend,
              pc := Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v]))) }
            (fun b hb => Function.update_of_ne hb _ _) (by simpa [hpc] using hFuelLt)
          have hRun' := run_trans hRun (.cons hStep (.nil _))
          have hEP' : ∀ (bx' : Fin L.numSMs) (tx' : Fin L.threads), bx'.val < L.smBegin →
              ¬ isPreBarrier L rank droppedRankBarrierCfg bx'.val tx'.val
                (Function.update s.pc (layoutThread rank bx tx) (some (.ready (k [v])))
                  (layoutThread rank bx'.val tx'.val)) := by
            intro bx' tx' hlt
            by_cases hEq : layoutThread rank bx'.val tx'.val = layoutThread rank bx tx
            · obtain ⟨_, h1, h2⟩ := layoutThread_inj hEq
              have hOld := hExpPost bx' tx' hlt
              simp only [isPreBarrier, hlt, ↓reduceIte, not_not] at hOld ⊢
              rw [h1, h2] at hOld ⊢
              rw [hpc] at hOld
              simp only [Function.update_self, cursorPred]
              exact expArrived_mono_step L rank droppedRankBarrierCfg hV hNext [v]
                ((cursorPred_waiting_iff L rank droppedRankBarrierCfg hV hNext _).mp hOld)
            · simp only [Function.update_of_ne hEq]; exact hExpPost bx' tx' hlt
          obtain ⟨rest, g, hRest, hComp, hR0⟩ :=
            ih hRun' (by simp only [Function.update_of_ne (Ne.symm hneR0)]; exact hT0Done) hEP' (by omega)
          exact ⟨_ :: rest, g, .cons hStep hRest, hComp, hR0.trans hMemR0⟩

/-- **DL-85 Negative Control (iv) — dropped rank barrier (`DL:147`) allows stale shared-memory
read yielding wrong `num_tokens_per_rank[0]`:**
for ANY symbolic `L` with `2 ≤ L.threads`, `1 ≤ L.numRanks`, and `0 < L.threadRankCount L.smBegin 1 0`,
starting from cleared shared memory `tokens_per_rank_per_thread[i, 0] = 0` (`DL:120`), there is a
**complete** execution whose final `num_tokens_per_rank[0]` misses thread `1`'s contribution
(`≠ L.specNumTokensPerRank ⟨0, _⟩`), violating `K22LayoutPost` and `ImplementsAll`. -/
theorem neg_k22_droppedRankBarrier_wrong_output (L : LayoutParams) (rank : Rank) (σ₀ : DistState)
    (hR : 1 ≤ L.numRanks) (hT : 2 ≤ L.threads)
    (hPos : 0 < L.threadRankCount L.smBegin 1 0)
    (hCleared : ∀ i, 1 ≤ i → i < L.threads → σ₀.cell (shRankAddr rank L.smBegin i 0) = .of .nat 0) :
    (∃ sched f,
      Run (k22Launch L rank droppedRankBarrierCfg)
        ((k22Launch L rank droppedRankBarrierCfg).initial σ₀) sched f ∧
      Complete f ∧
      f.mem.cell (numTokensPerRankAddr rank 0) ≠
        .of .nat (L.specNumTokensPerRank ⟨0, hR⟩)) ∧
    ¬ ImplementsAll (k22Launch L rank droppedRankBarrierCfg) σ₀ (K22LayoutPost L rank σ₀) := by
  have hRB := L.rank_bx_bounds ⟨0, hR⟩
  simp only [Nat.zero_div, Nat.add_zero] at hRB
  have hRCntPos : 0 < L.rankCount L.smBegin := L.rankCount_pos hRB.1 hRB.2
  obtain ⟨sched0, s0, hRun0, hPC0, _, hSh0, hOther0, _⟩ :=
    run_rankShStores_noBar L rank hR hT σ₀ (L.rankCount L.smBegin) (Nat.le_refl _)
  simp only [Nat.lt_irrefl, ↓reduceIte] at hPC0
  obtain ⟨sched1, s1, hRun1, hMem1, _, hPC1⟩ :=
    run_rankRed_stale L rank hR hT hCleared hRun0 hPC0 (hSh0 0 hRCntPos) hOther0 L.threads (by omega) (Nat.le_refl _)
  simp only [Nat.lt_irrefl, ↓reduceIte] at hPC1
  have hRun01 := run_trans hRun0 hRun1
  obtain ⟨s2, hs2, hStepG⟩ := k22_exec_one_ready_plain_ex L rank droppedRankBarrierCfg hRB.2 (by omega)
    (k22BaseInv_run L rank droppedRankBarrierCfg hRun01)
    (k22_noInFlight_of_run L rank droppedRankBarrierCfg hRun01)
    hPC1 ⟨hRB.1, hRB.2, hRCntPos⟩ (by rfl) (.store _ _ _ _)
  have hRun2 := run_trans hRun01 hStepG
  have hPC2 : s2.pc (layoutThread rank L.smBegin 0) = some (.ready .done) := by simp [hs2]
  let s3 : Config K22PC :=
    { s2 with
      history := s2.history ++ [.segment (layoutThread rank L.smBegin 0) ∅ ∅]
      pc := Function.update s2.pc (layoutThread rank L.smBegin 0) none }
  have hStepDone : step (k22Launch L rank droppedRankBarrierCfg) s2 (.agent (layoutThread rank L.smBegin 0)) s3 := by
    have hs := step.segment (l := k22Launch L rank droppedRankBarrierCfg) hPC2 rfl rfl
      (fun p hp => by simp [k22Launch, k22EmptySeg] at hp) rfl
    simpa [s3, k22Launch, k22Launch_program_next L rank droppedRankBarrierCfg hRB.2 (by omega : 0 < L.threads),
      k22Next, Next.cursor, k22EmptySeg] using hs
  have hRun3 := run_trans hRun2 (.cons hStepDone (.nil _))
  have hR0_s3 : s3.mem.cell (numTokensPerRankAddr rank 0) = .of .nat (L.threadRankCount L.smBegin 0 0) := by
    have h0 : L.rankBegin L.smBegin + 0 = 0 := by simp [LayoutParams.rankBegin]
    simpa [s3, hs2, k22Launch, h0] using canonicalCellWrites.read_same s1.mem (numTokensPerRankAddr rank 0)
      (.of .nat (L.threadRankCount L.smBegin 0 0))
  have hDrainPre : ∀ n {sc : Schedule} {s : Config K22PC},
      Run (k22Launch L rank droppedRankBarrierCfg)
        ((k22Launch L rank droppedRankBarrierCfg).initial σ₀) sc s →
      s.pc (layoutThread rank L.smBegin 0) = none →
      totalPreBarFuel L rank droppedRankBarrierCfg s ≤ n →
      ∃ rest t, Run (k22Launch L rank droppedRankBarrierCfg) s rest t ∧
        t.pc (layoutThread rank L.smBegin 0) = none ∧
        t.mem.cell (numTokensPerRankAddr rank 0) = s.mem.cell (numTokensPerRankAddr rank 0) ∧
        (∀ (bx : Fin L.numSMs) (tx : Fin L.threads),
          ¬ isPreBarrier L rank droppedRankBarrierCfg bx.val tx.val (t.pc (layoutThread rank bx.val tx.val))) := by
    intro n
    induction n with
    | zero =>
      intro sc s hR' hT0 hLe
      refine ⟨[], s, .nil _, hT0, rfl, fun bx tx hPre => ?_⟩
      obtain ⟨_, _, hLt⟩ := k22_step_preBarrier L rank droppedRankBarrierCfg hR' bx.isLt tx.isLt hPre
      omega
    | succ n ih =>
      intro sc s hR' hT0 hLe
      by_cases hAll : ∀ (bx : Fin L.numSMs) (tx : Fin L.threads),
          ¬ isPreBarrier L rank droppedRankBarrierCfg bx.val tx.val (s.pc (layoutThread rank bx.val tx.val))
      · exact ⟨[], s, .nil _, hT0, rfl, hAll⟩
      · push Not at hAll
        obtain ⟨bx, tx, hPre⟩ := hAll
        have hneR0 : layoutThread rank bx.val tx.val ≠ layoutThread rank L.smBegin 0 := fun heq => by
          rw [heq, hT0] at hPre; simp [isPreBarrier, cursorPred] at hPre
        obtain ⟨s', hStep, hLt⟩ := k22_step_preBarrier L rank droppedRankBarrierCfg hR' bx.isLt tx.isLt hPre
        have hT0' : s'.pc (layoutThread rank L.smBegin 0) = none := by
          cases hStep with
          | segment => simp [Function.update_of_ne (Ne.symm hneR0), hT0]
          | fire => simp [Function.update_of_ne (Ne.symm hneR0), hT0]
        have hR0' : s'.mem.cell (numTokensPerRankAddr rank 0) = s.mem.cell (numTokensPerRankAddr rank 0) := by
          have hBase := k22BaseInv_run L rank droppedRankBarrierCfg hR'
          cases hStep with
          | @segment _ _ _ _ _ code _ _ success =>
            rw [code] at success; simp [k22Launch, k22EmptySeg] at success; subst success; rfl
          | @fire _ h t k _ _ atPC _ events =>
            have hCur := hBase.validCur bx.val tx.val bx.isLt tx.isLt
            rw [atPC] at hCur; obtain ⟨pc, hV, hNext⟩ := hCur
            obtain ⟨rfl, _⟩ := k22Next_singleton_actor L rank droppedRankBarrierCfg hNext
            cases events with
            | cons _ _ _ fire rest =>
              cases rest with
              | nil =>
                cases pc with
                | done => simp [k22Next] at hNext
                | rankGlobalStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire
                  have hneAddr : numTokensPerRankAddr rank 0 ≠ numTokensPerRankAddr rank (L.rankBegin bx.val + tx.val) := by
                    intro heq
                    simp only [numTokensPerRankAddr, Addr.mk.injEq, true_and] at heq
                    have hU := L.rank_unique (Nat.le_refl _) hV.1 hRCntPos hV.2.2
                      (by simpa [LayoutParams.rankBegin] using heq)
                    exact hneR0 (by rw [← hU.1, ← hU.2])
                  exact canonicalCellWrites.read_other s.mem _ _ _ hneAddr
                | expStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; exact canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerRankAddr, shExpertAddr])
                | expGlobalStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; exact canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerRankAddr, numTokensPerExpertAddr])
                | rankTokStore _ _ =>
                  simp only [k22Next, hV.2.2.1, ↓reduceDIte, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; exact canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerRankAddr, isTokenInRankAddr])
                | rankShStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; exact canonicalCellWrites.read_other s.mem _ _ _ (by simp [numTokensPerRankAddr, shRankAddr])
                | expBarArrive | expBarWait | expRedLoad _ _ | rankBarArrive | rankBarWait | rankRedLoad _ _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hNext; obtain ⟨rfl, _, _⟩ := hNext
                  cases fire; rfl
        have hR'' := run_trans hR' (.cons hStep (.nil _))
        obtain ⟨rest, t, hRest, hT0t, hR0t, hAllt⟩ := ih hR'' hT0' (by omega)
        exact ⟨_ :: rest, t, .cons hStep hRest, hT0t, hR0t.trans hR0', hAllt⟩
  obtain ⟨restA, t, hRA, hT0t, hR0t, hAllPre⟩ :=
    hDrainPre (totalPreBarFuel L rank droppedRankBarrierCfg s3) hRun3 (by simp [s3]) (Nat.le_refl _)
  have hRunT := run_trans hRun3 hRA
  obtain ⟨restB, g, hRB, hComp, hR0g⟩ :=
    drain_noRankBar_preserving_r0 L rank σ₀ (totalAllFuel L rank droppedRankBarrierCfg t)
      hRunT hT0t (fun bx tx _ => hAllPre bx tx) (Nat.le_refl _)
  have hFinalVal : g.mem.cell (numTokensPerRankAddr rank 0) = .of .nat (L.threadRankCount L.smBegin 0 0) := by
    rw [hR0g, hR0t, hR0_s3]
  have hStrictLt : L.threadRankCount L.smBegin 0 0 < L.specNumTokensPerRank ⟨0, hR⟩ := by
    rw [← L.sum_threadRankCount_eq_spec ⟨0, hR⟩]
    simp only [Nat.zero_div, Nat.add_zero, Nat.zero_mod]
    have h01 : (⟨0, by omega⟩ : Fin L.threads) ≠ ⟨1, by omega⟩ := by simp [Fin.ext_iff]
    have hSub : ({⟨0, by omega⟩, ⟨1, by omega⟩} : Finset (Fin L.threads)) ⊆ Finset.univ :=
      Finset.subset_univ _
    have hLe := Finset.sum_le_sum_of_subset (f := fun tx : Fin L.threads => L.threadRankCount L.smBegin tx.val 0) hSub
    rw [Finset.sum_pair h01] at hLe
    dsimp only at hLe
    omega
  have hNe : g.mem.cell (numTokensPerRankAddr rank 0) ≠ .of .nat (L.specNumTokensPerRank ⟨0, hR⟩) := by
    rw [hFinalVal]
    intro heq
    have hr := congrArg (fun c => readNatOpt [some c]) heq
    simp only [readNatOpt_nat] at hr
    omega
  refine ⟨⟨_, g, run_trans hRunT hRB, hComp, hNe⟩, fun hImpl => ?_⟩
  exact hNe ((hImpl.2 _ g (run_trans hRunT hRB) hComp).2.1 ⟨0, hR⟩)

/-! ## 15. Non-Vacuity Concrete Witnesses & `#2613` Fixture Bridge -/

/-- Non-vacuity concrete witness exercising:
- `numRanks = 2`, `numTokens = 3`, `numExperts = 4` (`expertsPerRank = 2`: `{0,1}` on rank 0, `{2,3}` on rank 1),
- `topK = 2`, `threads = 2`, `expertsPerSM = 2`, `ranksPerSM = 2`,
- token 0 (thread 0): `[0, 2]` -> ranks `{0, 1}`,
- token 1 (thread 1): `[0, 3]` -> ranks `{0, 1}` (thread 1 hits both expert 0 and rank 0, exercising both DL-85 negative controls!),
- token 2 (thread 0): `[2, 3]` -> rank `{1}` ONLY (two rank-1 experts deduplicated to 1 token in rank 1!),
plus a second witness with `-1` unselected slot. -/
def k22WitnessParams : LayoutParams where
  numRanks := 2
  numTokens := 3
  numExperts := 4
  topK := 2
  threads := 2
  hThreads := by decide
  expertsPerSM := 2
  hExpertsPerSM := by decide
  hExpertsPerSMLe := by decide
  ranksPerSM := 2
  hRanksPerSM := by decide
  hRanksPerSMLe := by decide
  topkIdx t j :=
    match t.val, j.val with
    | 0, 0 => 0
    | 0, 1 => 2
    | 1, 0 => 0
    | 1, 1 => 3
    | 2, 0 => 2
    | 2, 1 => 3
    | _, _ => -1

/-- Concrete witness with `-1` unselected slot (`DL:23–24`). -/
def k22WitnessWithUnselected : LayoutParams where
  numRanks := 2
  numTokens := 3
  numExperts := 4
  topK := 2
  threads := 2
  hThreads := by decide
  expertsPerSM := 2
  hExpertsPerSM := by decide
  hExpertsPerSMLe := by decide
  ranksPerSM := 2
  hRanksPerSM := by decide
  hRanksPerSMLe := by decide
  topkIdx t j :=
    match t.val, j.val with
    | 0, 0 => 0
    | 0, 1 => 2
    | 1, 0 => 2
    | 1, 1 => 3
    | 2, 0 => 1
    | 2, 1 => -1
    | _, _ => -1

/-- Concrete expected specification values for `k22WitnessParams`:
- `num_tokens_per_expert = [2, 0, 2, 2]`
- `num_tokens_per_rank = [2, 3]` (token 2 selects two rank-1 experts `[2, 3]` and is counted ONCE!)
- `is_token_in_rank = [[true, true], [true, true], [false, true]]`. -/
theorem k22Witness_spec_values :
    k22WitnessParams.specNumTokensPerExpert ⟨0, by decide⟩ = 2 ∧
    k22WitnessParams.specNumTokensPerExpert ⟨1, by decide⟩ = 0 ∧
    k22WitnessParams.specNumTokensPerExpert ⟨2, by decide⟩ = 2 ∧
    k22WitnessParams.specNumTokensPerExpert ⟨3, by decide⟩ = 2 ∧
    k22WitnessParams.specNumTokensPerRank ⟨0, by decide⟩ = 2 ∧
    k22WitnessParams.specNumTokensPerRank ⟨1, by decide⟩ = 3 ∧
    k22WitnessParams.specIsTokenInRank ⟨0, by decide⟩ ⟨0, by decide⟩ = Bool.true ∧
    k22WitnessParams.specIsTokenInRank ⟨0, by decide⟩ ⟨1, by decide⟩ = Bool.true ∧
    k22WitnessParams.specIsTokenInRank ⟨1, by decide⟩ ⟨0, by decide⟩ = Bool.true ∧
    k22WitnessParams.specIsTokenInRank ⟨1, by decide⟩ ⟨1, by decide⟩ = Bool.true ∧
    k22WitnessParams.specIsTokenInRank ⟨2, by decide⟩ ⟨0, by decide⟩ = Bool.false ∧
    k22WitnessParams.specIsTokenInRank ⟨2, by decide⟩ ⟨1, by decide⟩ = Bool.true := by
  decide

/-- Concrete expected specification values for `k22WitnessWithUnselected` (verifying `-1` ignored
and `[2, 3]` deduplicated on rank 1):
- `num_tokens_per_expert = [1, 1, 2, 1]`
- `num_tokens_per_rank = [2, 2]`
- `is_token_in_rank = [[true, true], [false, true], [true, false]]`. -/
theorem k22WitnessWithUnselected_spec_values :
    k22WitnessWithUnselected.specNumTokensPerExpert ⟨0, by decide⟩ = 1 ∧
    k22WitnessWithUnselected.specNumTokensPerExpert ⟨1, by decide⟩ = 1 ∧
    k22WitnessWithUnselected.specNumTokensPerExpert ⟨2, by decide⟩ = 2 ∧
    k22WitnessWithUnselected.specNumTokensPerExpert ⟨3, by decide⟩ = 1 ∧
    k22WitnessWithUnselected.specNumTokensPerRank ⟨0, by decide⟩ = 2 ∧
    k22WitnessWithUnselected.specNumTokensPerRank ⟨1, by decide⟩ = 2 ∧
    k22WitnessWithUnselected.specIsTokenInRank ⟨0, by decide⟩ ⟨0, by decide⟩ = Bool.true ∧
    k22WitnessWithUnselected.specIsTokenInRank ⟨0, by decide⟩ ⟨1, by decide⟩ = Bool.true ∧
    k22WitnessWithUnselected.specIsTokenInRank ⟨1, by decide⟩ ⟨0, by decide⟩ = Bool.false ∧
    k22WitnessWithUnselected.specIsTokenInRank ⟨1, by decide⟩ ⟨1, by decide⟩ = Bool.true ∧
    k22WitnessWithUnselected.specIsTokenInRank ⟨2, by decide⟩ ⟨0, by decide⟩ = Bool.true ∧
    k22WitnessWithUnselected.specIsTokenInRank ⟨2, by decide⟩ ⟨1, by decide⟩ = Bool.false := by
  decide

/-- Cleared witness `DistState` (`T.clear` initial state with every cell set to `0`). -/
def k22WitnessInitState : DistState where
  numRanks := 2
  cell _ := .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

/-- Non-vacuity witness: `DL85CompilerBarrier` is satisfiable (`{}` satisfies both fields). -/
theorem dl85CompilerBarrier_satisfiable : DL85CompilerBarrier {} :=
  ⟨rfl, rfl⟩

/-- Non-vacuity witness: `DL85ClearOrdering` is satisfiable (`{}` satisfies both own-row and
post-clear barrier disjuncts, matching the generated CUDA in `gpu-results` `3c42cd52`). -/
theorem dl85ClearOrdering_satisfiable : DL85ClearOrdering {} :=
  ⟨Or.inl rfl, Or.inl rfl⟩

/-- Non-vacuity positive witness: instantiates `k22_correct` on `k22WitnessParams`. -/
theorem k22Witness_correct :
    SoundLaunch (k22Launch k22WitnessParams 0 {}) ∧
    DRF (k22Launch k22WitnessParams 0 {}) k22WitnessInitState ∧
    (∀ sched f,
      Run (k22Launch k22WitnessParams 0 {})
        ((k22Launch k22WitnessParams 0 {}).initial k22WitnessInitState) sched f →
      ¬ Fault (k22Launch k22WitnessParams 0 {}) f) ∧
    CanCompleteFromEveryPrefix (k22Launch k22WitnessParams 0 {}) k22WitnessInitState ∧
    Completes (k22Launch k22WitnessParams 0 {}) k22WitnessInitState ∧
    ImplementsAll (k22Launch k22WitnessParams 0 {}) k22WitnessInitState
      (K22LayoutPost k22WitnessParams 0 k22WitnessInitState) :=
  k22_correct k22WitnessParams 0 {} dl85CompilerBarrier_satisfiable {}
    dl85ClearOrdering_satisfiable k22WitnessInitState

/-- Non-vacuity negative witness: instantiates all four DL-85 negative controls on
`k22WitnessParams` + `k22WitnessInitState` (proving every negative-control hypothesis is
simultaneously satisfiable!). -/
theorem k22Witness_negatives :
    ¬ DRF (k22Launch k22WitnessParams 0 droppedExpertBarrierCfg) k22WitnessInitState ∧
    ¬ ImplementsAll (k22Launch k22WitnessParams 0 droppedExpertBarrierCfg) k22WitnessInitState
        (K22LayoutPost k22WitnessParams 0 k22WitnessInitState) ∧
    ¬ DRF (k22Launch k22WitnessParams 0 droppedRankBarrierCfg) k22WitnessInitState ∧
    ¬ ImplementsAll (k22Launch k22WitnessParams 0 droppedRankBarrierCfg) k22WitnessInitState
        (K22LayoutPost k22WitnessParams 0 k22WitnessInitState) :=
  ⟨neg_k22_droppedExpertBarrier_not_drf k22WitnessParams 0 k22WitnessInitState (by decide) (by decide),
   (neg_k22_droppedExpertBarrier_wrong_output k22WitnessParams 0 k22WitnessInitState
      (by decide) (by decide) (by decide) (fun _ _ _ => rfl)).2,
   neg_k22_droppedRankBarrier_not_drf k22WitnessParams 0 k22WitnessInitState (by decide) (by decide),
   (neg_k22_droppedRankBarrier_wrong_output k22WitnessParams 0 k22WitnessInitState
      (by decide) (by decide) (by decide) (fun _ _ _ => rfl)).2⟩

/-- End-to-end instantiation on `#2613`'s `twoRankFixtureParams` with the exact source launch
constants (`threads = 256`, `expertsPerSM = 4`, `ranksPerSM = 8`, `DL:69–71`). -/
theorem k22_twoRankFixture_default_correct (s : Fin 2) (σ₀ : DistState) :
    let L := LayoutParams.ofDispatchParamsDefault twoRankFixtureParams s
    SoundLaunch (k22Launch L s.val {}) ∧
    DRF (k22Launch L s.val {}) σ₀ ∧
    CanCompleteFromEveryPrefix (k22Launch L s.val {}) σ₀ ∧
    Completes (k22Launch L s.val {}) σ₀ ∧
    ImplementsAll (k22Launch L s.val {}) σ₀ (fun f =>
      (∀ d : Fin 2,
        f.mem.cell (numTokensPerRankAddr s.val d.val) = .of .nat (twoRankFixtureParams.routeLen s d)) ∧
      (∀ (t : Fin 2) (d : Fin 2),
        f.mem.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (twoRankFixtureParams.tokenToRank s t d)) ∧
      (∀ e : Fin 2,
        f.mem.cell (numTokensPerExpertAddr s.val e.val) =
          .of .nat (∑ t : Fin 2, ∑ j : Fin 2,
            if twoRankFixtureParams.topkIdx s t j = some e then 1 else 0))) :=
  k22_correct_for_dispatchParams twoRankFixtureParams s 256 4 8
    (by decide) (by decide) (by decide) (by decide) (by decide) {}
    dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable σ₀

/-! ## 16. Self-Contained Axiom & Trust-Assumption Audits -/

#axiomsClean dl85ClearOrdering_satisfiable

#axiomsClean k22_quoted_reference_shape
#axiomsClean k22_quoted_reference_no_explicit_sync_threads
#axiomsClean LayoutParams.serialRangeAux_eq_stridedTokens
#axiomsClean LayoutParams.localIsInRank_pos_iff
#axiomsClean LayoutParams.sum_threadExpertCount_eq_spec
#axiomsClean LayoutParams.sum_threadRankCount_eq_spec
#axiomsClean LayoutParams.ofDispatchParams_specIsTokenInRank_eq
#axiomsClean LayoutParams.ofDispatchParams_specNumTokensPerRank_eq
#axiomsClean LayoutParams.ofDispatchParams_specNumTokensPerExpert_eq
#axiomsClean k22_dl85_barrier_lower
#axiomsClean k22_soundLaunch
#axiomsClean k22_drf
#axiomsClean k22_noFault
#axiomsClean k22_canComplete
#axiomsClean k22_completes
#axiomsClean k22_implementsAll
#axiomsClean k22_correct
#axiomsClean k22_correct_for_dispatchParams
#axiomsClean neg_k22_droppedExpertBarrier_not_drf
#axiomsClean neg_k22_droppedExpertBarrier_wrong_output
#axiomsClean neg_k22_droppedRankBarrier_not_drf
#axiomsClean neg_k22_droppedRankBarrier_wrong_output
#axiomsClean k22Witness_spec_values
#axiomsClean k22WitnessWithUnselected_spec_values
#axiomsClean dl85CompilerBarrier_satisfiable
#axiomsClean k22Witness_correct
#axiomsClean k22Witness_negatives
#axiomsClean k22_twoRankFixture_default_correct

/--
info: Trust assumptions used by k22_quoted_reference_shape:
  none
-/
#guard_msgs in #print_trust_assumptions k22_quoted_reference_shape

/--
info: Trust assumptions used by k22_quoted_reference_no_explicit_sync_threads:
  none
-/
#guard_msgs in #print_trust_assumptions k22_quoted_reference_no_explicit_sync_threads

/--
info: Trust assumptions used by k22_dl85_barrier_lower:
  none
-/
#guard_msgs in #print_trust_assumptions k22_dl85_barrier_lower

/--
info: Trust assumptions used by k22_soundLaunch:
  none
-/
#guard_msgs in #print_trust_assumptions k22_soundLaunch

/--
info: Trust assumptions used by k22_drf:
  none
-/
#guard_msgs in #print_trust_assumptions k22_drf

/--
info: Trust assumptions used by k22_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions k22_noFault

/--
info: Trust assumptions used by k22_canComplete:
  none
-/
#guard_msgs in #print_trust_assumptions k22_canComplete

/--
info: Trust assumptions used by k22_completes:
  none
-/
#guard_msgs in #print_trust_assumptions k22_completes

/--
info: Trust assumptions used by k22_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions k22_implementsAll

/--
info: Trust assumptions used by k22_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k22_correct

/--
info: Trust assumptions used by k22_correct_for_dispatchParams:
  none
-/
#guard_msgs in #print_trust_assumptions k22_correct_for_dispatchParams

/--
info: Trust assumptions used by neg_k22_droppedExpertBarrier_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22_droppedExpertBarrier_not_drf

/--
info: Trust assumptions used by neg_k22_droppedExpertBarrier_wrong_output:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22_droppedExpertBarrier_wrong_output

/--
info: Trust assumptions used by neg_k22_droppedRankBarrier_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22_droppedRankBarrier_not_drf

/--
info: Trust assumptions used by neg_k22_droppedRankBarrier_wrong_output:
  none
-/
#guard_msgs in #print_trust_assumptions neg_k22_droppedRankBarrier_wrong_output

/--
info: Trust assumptions used by k22Witness_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k22Witness_correct

/--
info: Trust assumptions used by k22Witness_negatives:
  none
-/
#guard_msgs in #print_trust_assumptions k22Witness_negatives

/--
info: Trust assumptions used by k22_twoRankFixture_default_correct:
  none
-/
#guard_msgs in #print_trust_assumptions k22_twoRankFixture_default_correct

end VeriTile.Bench.TileScaleDeepEPV1.Layout

