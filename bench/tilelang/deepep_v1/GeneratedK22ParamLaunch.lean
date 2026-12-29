import bench.tilelang.deepep_v1.GeneratedLayoutLaunch

/-!
# K22 symbolic single-executing-rank launch inputs (#2597, list 88 (b))

Unsigned. The factory takes the number of layout ranks, independently of the number of
ranks in the execution state. The thread table runs only the requested rank.
The kernel constants are 256 threads, 4 experts and 8 ranks per block.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout
open VeriTile.Bench.TileScaleDeepEPV1.DL85Insertion

def k22PBindings (L : LayoutParams) : Bindings :=
  [(`num_topk, .integer L.topK), (`num_experts, .integer L.numExperts), (`num_ranks, .integer L.numRanks)]

def k22PCaps (L : LayoutParams) : List (Name × Expr.Scalar) :=
  [(`experts_per_rank, .integer ((L.numExperts : Int).fdiv L.numRanks)), (`ranks_per_sm, .integer 8),
   (`experts_per_sm, .integer 4), (`threads, .integer 256), (`num_topk, .integer L.topK),
   (`num_experts, .integer L.numExperts), (`num_ranks, .integer L.numRanks)]

def k22PVals (L : LayoutParams) : List (Name × Int) := [(`num_tokens, L.numTokens)]

def k22PTens (L : LayoutParams) (rank : Rank) : List (Name × Expr.Scalar) :=
  [(`topk_idx,
     .region ⟨⟨.global rank, "topk_idx", 0⟩, Expr.denseAxes [L.numTokens, L.topK], .int, Bool.true⟩),
   (`is_token_in_rank,
     .region ⟨⟨.global rank, "is_token_in_rank", 0⟩, Expr.denseAxes [L.numTokens, L.numRanks], .bool, Bool.false⟩),
   (`num_tokens_per_rank,
     .region ⟨⟨.global rank, "num_tokens_per_rank", 0⟩, Expr.denseAxes [L.numRanks], .int, Bool.false⟩),
   (`num_tokens_per_expert,
     .region ⟨⟨.global rank, "num_tokens_per_expert", 0⟩, Expr.denseAxes [L.numExperts], .int, Bool.false⟩)]

def k22PArgs (L : LayoutParams) (world rank bx tx : Nat) : ScaleArgs :=
  { rank, numRanks := world, cta := ⟨rank, [bx]⟩, grid := [L.numSMs], binders := [`bx],
    threads := [256, 1, 1], threadCoord := [tx, 0, 0], support := fun _ _ _ _ _ => Bool.false,
    allocs := k22Allocs, consts := k22PCaps L, tensors := k22PTens L rank }

def k22PThreads (L : LayoutParams) (world rank : Nat) (S : Nat → Bool) : Agent → Option ScaleArgs
  | .thread ⟨r, [bx]⟩ g tx =>
    if r = rank ∧ S bx = Bool.true ∧ bx < L.numSMs ∧ tx < 256 ∧ g = tx / 32 then
      some (k22PArgs L world rank bx tx)
    else none
  | _ => none

def k22PMem (L : LayoutParams) (world rank : Nat) : DistState :=
  { DistState.single default with
    numRanks := world
    cell := fun p =>
      if h : p.space = .global rank ∧ p.region = "topk_idx" ∧ p.offset < L.numTokens * L.topK then
        have hk : 0 < L.topK := Nat.pos_of_mul_pos_left (Nat.zero_le _ |>.trans_lt h.2.2)
        .of .int (L.topkIdx ⟨p.offset / L.topK, (Nat.div_lt_iff_lt_mul hk).mpr h.2.2⟩
          ⟨p.offset % L.topK, Nat.mod_lt _ hk⟩)
      else (DistState.single default).cell p }

set_option maxHeartbeats 1500000 in
theorem k22PCaps_eq (L : LayoutParams) (cfg : K22BarrierCfg) (hn : 0 < L.numRanks) :
    Exec.captures (genProgram cfg) (k22PBindings L) = .ok (k22PCaps L) := by
  unfold k22PBindings k22PCaps
  generalize L.numRanks = n at *
  cases n with
  | zero => omega
  | succ n =>
  obtain ⟨e, r⟩ := cfg
  cases e <;> cases r <;> rfl

theorem k22PCaps_experts (L : LayoutParams) :
    (L.numExperts : Int).fdiv L.numRanks = L.expertsPerRank := by
  simp [LayoutParams.expertsPerRank, Int.fdiv_eq_ediv_of_nonneg _ (Int.natCast_nonneg _), Int.natCast_ediv]

theorem k22PDims_eq (L : LayoutParams) (cfg : K22BarrierCfg) (ht : L.numTokens < int32Limit) :
    (genProgram cfg).launchDims (k22PVals L) = [(`num_tokens, .integer L.numTokens)] := by
  unfold Program.launchDims
  rw [genProgram_dynamicDims]
  have h : (L.numTokens : Int) < 2^31 := by unfold int32Limit at ht; omega
  have hv : dimValue (k22PVals L) `num_tokens = some (`num_tokens, .integer L.numTokens) := by
    unfold dimValue
    rw [show (k22PVals L).lookup `num_tokens = some (L.numTokens : Int) from rfl]
    simp only [if_pos (And.intro (Int.natCast_nonneg _) h)]
  rw [List.filterMap_cons, hv]
  rfl

theorem k22PArgs_agent (L : LayoutParams) (world rank bx tx : Nat) :
    (k22PArgs L world rank bx tx).threadAgent =
      .thread (Layout.layoutCta rank bx) (tx / 32) tx := by
  simp [ScaleArgs.threadAgent, ScaleArgs.warpIdx, ScaleArgs.linearThreadIdx,
    k22PArgs, Layout.layoutCta, warpSize]

variable {L : LayoutParams} {world rank bx tx : Nat} {S : Nat → Bool}

theorem k22PArgs_valid (hr : rank < world) (hw : world < int32Limit)
    (hg : L.numSMs < int32Limit) (hb : bx < L.numSMs) (ht : tx < 256) :
    (k22PArgs L world rank bx tx).valid = Bool.true := by
  have hp : 0 < L.numSMs := Nat.zero_le _ |>.trans_lt hb
  simp +decide [ScaleArgs.valid, k22PArgs, k22PTens, ScaleArgs.isRegionEntry, Expr.inBounds, hr, hw, hg, hp, hb, ht]

theorem k22PVals_dims (ht : L.numTokens < int32Limit) :
    K22LaunchDims (k22PArgs L world rank bx tx) (k22PVals L) L := by
  exact ⟨rfl, by unfold int32Limit at ht; omega, rfl⟩

theorem k22PThreads_some {t : Agent} {a : ScaleArgs}
    (h : k22PThreads L world rank S t = some a) :
    ∃ b i, S b = Bool.true ∧ b < L.numSMs ∧ i < 256 ∧
      t = .thread (Layout.layoutCta rank b) (i / 32) i ∧ a = k22PArgs L world rank b i := by
  unfold k22PThreads at h
  split at h
  · split_ifs at h with hc
    obtain ⟨rfl, hS, hb, ht, rfl⟩ := hc
    cases h
    exact ⟨_, _, hS, hb, ht, rfl, rfl⟩
  · cases h

theorem k22PThreads_self (hS : S bx = Bool.true) (hb : bx < L.numSMs)
    (ht : tx < 256) :
    k22PThreads L world rank S (k22PArgs L world rank bx tx).threadAgent =
      some (k22PArgs L world rank bx tx) := by
  rw [k22PArgs_agent]
  simp [k22PThreads, Layout.layoutCta, hS, hb, ht]

theorem k22PThreads_eq {a : ScaleArgs} (h : k22PThreads L world rank S a.threadAgent = some a) :
    ∃ b i, S b = Bool.true ∧ b < L.numSMs ∧ i < 256 ∧ a = k22PArgs L world rank b i := by
  obtain ⟨b, i, hS, hb, ht, -, rfl⟩ := k22PThreads_some h
  exact ⟨b, i, hS, hb, ht, rfl⟩

theorem k22PThreads_matched :
    K22Matched (k22PThreads L world rank S) (.thread (Layout.layoutCta rank bx) (tx / 32) tx) ↔
      S bx = Bool.true ∧ bx < L.numSMs ∧ tx < 256 := by
  constructor
  · rintro ⟨a, hth, hag⟩
    obtain ⟨b, i, hS, hb, ht, rfl⟩ := k22PThreads_eq hth
    rw [k22PArgs_agent] at hag
    obtain ⟨hc, -, rfl⟩ := Agent.thread.inj hag
    simp [Layout.layoutCta] at hc
    subst hc
    exact ⟨hS, hb, ht⟩
  · rintro ⟨hS, hb, ht⟩
    exact ⟨_, k22PThreads_self hS hb ht, k22PArgs_agent _ _ _ _ _⟩

theorem k22PThreads_wf (L : LayoutParams) (world rank : Nat) (S : Nat → Bool) :
    ∀ actor a, k22PThreads L world rank S actor = some a → actor = a.threadAgent := by
  intro actor a h
  obtain ⟨_, _, -, -, -, rfl, rfl⟩ := k22PThreads_some h
  exact (k22PArgs_agent _ _ _ _ _).symm

theorem k22PThreads_lowered (L : LayoutParams) (world rank : Nat) (S : Nat → Bool)
    (cfg : K22BarrierCfg) (hn : 0 < L.numRanks) :
    LoweredThreads (k22PThreads L world rank S) cfg ∧
    LoweredConsts (k22PThreads L world rank S) cfg (k22PBindings L) := by
  constructor <;> intro actor a h <;>
    obtain ⟨_, _, -, -, -, -, rfl⟩ := k22PThreads_some h
  · exact (loweredAllocs_all cfg).symm
  · exact k22PCaps_eq _ _ hn

theorem k22PMem_topk (hrng : ∀ t j, -2^31 ≤ L.topkIdx t j ∧ L.topkIdx t j < 2^31) :
    K22TopkCells L rank (k22PMem L world rank) := by
  refine ⟨fun t j => ?_, hrng⟩
  have hk : 0 < L.topK := Nat.zero_le _ |>.trans_lt j.isLt
  have h : t.val * L.topK + j.val < L.numTokens * L.topK := by
    calc
      _ < (t.val + 1) * L.topK := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left j.isLt _
      _ ≤ _ := Nat.mul_le_mul_right _ t.isLt
  show (if h : _ then _ else _) = _
  rw [dif_pos ⟨rfl, rfl, h⟩]
  congr 2
  · exact Fin.ext (by simp only [Nat.mul_comm t.val, Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt,
      Nat.add_zero])
  · exact Fin.ext (by simp [Nat.mod_eq_of_lt j.isLt])

#axiomsClean k22PDims_eq
#axiomsClean k22PThreads_lowered
#axiomsClean k22PThreads_matched
#axiomsClean k22PArgs_valid
#axiomsClean k22PMem_topk

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
