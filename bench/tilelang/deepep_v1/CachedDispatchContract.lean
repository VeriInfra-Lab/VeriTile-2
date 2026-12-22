import bench.tilelang.deepep_v1.ParametricDispatchContract

/-! # Parametric DeepEP v1 K26 (`cached_dispatch_main`, `DD:547-747`) S4 Contract (`#2598`)

Dedicated S4 contract for **K26** (`cached_dispatch_main`, `DD:547-747`), separate from K25
(`dispatch_main`, `DD:270-516` in `ParametricDispatchContract.lean`).

## All Parameters Are Symbolic Variables
Like K25, K26 is parameterised by `P : DispatchParams` with **all six parameters variable**:
1. `numRanks : Nat` (rank count),
2. `numTokens : Nat` (tokens per rank),
3. `numExperts : Nat` (expert count, block-owned per rank via `numLocalExperts = numExperts / numRanks`, `DD:261, 379–386`),
4. `topK : Nat` (`top_k`, with arbitrary `topkIdx` / `topkWeight`),
5. `ringCap : Nat` with `1 ≤ ringCap` (arbitrary positive ring capacity),
6. `payload : Fin numRanks → Fin numTokens → ℝ` (arbitrary real-valued token payloads).

## Real Contract Differences from K25 (`DD:547-747` vs `DD:270-516`)
1. **Explicit K24 post-notify cached-state premise (`AfterNotifyCachedDispatchState`):**
   K26 follows K24 (`cached_notify_dispatch_main`, `DD:174-224`), which re-zeroes only the four
   channel metadata buffers (`channel_start_offset`, `channel_end_offset`, `channel_tail_idx`,
   `channel_head_idx`) while preserving cached `rank_prefix_matrix`, `recv_topk_idx`, and
   `recv_topk_weights` from the preceding K23+K25 dispatch. Item 2.5 (`#2599`) discharges
   `AfterNotifyCachedDispatchState` from repaired K24 without assuming a `T.barrier_blocks`
   exit acquire (`E-TS8` / `E-TS19`).
2. **2-field transfer only (`recv_x` and `recv_src_idx`) + explicit frame preservation:**
   Unlike K25 (which copies `2 + 2 * topK` fields per token), K26 copies **only** `recv_x` and
   `recv_src_idx` through `channel_x_buffers` and `channel_src_idx_buffers` (`k26Schema` has
   `numFields := 2`). Field `1` stores `token_idx` into `channel_src_idx_buffers` (`DD:374`),
   loads it with `.plain` (`DD:726–730`), and stores it to `recv_src_idx` (`DD:731`). By `#2605`,
   both the `nc=True` original and the coherent repair lower to `.plain`, so the third repair is
   now a modelled event; neither this PR nor `#2605` has a theorem separating the two (`#2605`,
   W1). K26's postcondition `K26CachedDispatchPost` proves fresh `MoEDispatch` on the new
   `payload` AND explicit frame preservation of the cached `recv_topk_idx`, `recv_topk_weights`,
   and `rank_prefix_matrix` cells from `σ₀`.
3. **K25 → K24 → K26 handoff bridge (`k25_post_rezero_satisfies_afterNotifyCached`):**
   Proves that re-zeroing only the four channel metadata words after any complete K25 run and
   replacing `payload` (holding the cached routing/layout fixed) yields a state satisfying
   `AfterNotifyCachedDispatchState` for the new `payload`.
4. **K26 `T.shuffle_elect(96)` boundary (`DD:653, 739`, `DeepEPInventory.md`):**
   One agent per route stores the tail (`DD:653–660`) and head (`DD:739–740`) once per round; the
   model has no thread or election parameter.
   - The model matches the pinned source at `numRanks = 8`.
   - For 2 and 4 ranks, the pinned source has several threads storing the same value
     (`DeepEPInventory.md`), which the model does not represent.
   - Above 8 ranks is outside the source's supported range (`buffer.py:57`); there a missing
     leader is a candidate, not a repair of the pinned source.
   - Negative control (vi) `neg_k26_missingTailLeader_not_completes` (`tailLeader := false`,
     global across all routes so no route publishes its tail) proves `¬ Completes` on any
     non-empty route; the head store at `DD:739` has no matching control.

## Link to Pinned Source (`#2610`) & Model Scope
No theorem links `parametricDispatchLaunch` / `parametricCachedDispatchLaunch` to the S4 launch of
`Kernels.lean` or to the pinned source; faithfulness rests on the cited `DD` lines. That link is
`#2610`. Unlike `#2607`, `SoundLaunch`, `DRF`, and `¬ Fault` are proved here for `N` agents
(covering `#2610`'s first bullet for dispatch). See `ParametricRing.lean` ("Fixed in this model")
for the complete list of structural parameters fixed in this model. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.Parametric

open VeriTile.Dist
open VeriTile.Triton (MemCell)

/-! ## 1. Explicit K24 Post-Notify Cached-State Premise & K25→K24→K26 Bridge -/

/-- Explicit post-K24 (`cached_notify_dispatch_main`) initial-state precondition for K26
(`cached_dispatch_main`). Discharged by item 2.5 (`#2599`) from repaired K24 without assuming
a `T.barrier_blocks` exit acquire (`E-TS8` / `E-TS19`).

**Model assumptions on pre-dispatch metadata:** this model assumes that `rank_prefix_matrix`,
`channel_prefix_matrix`, and `is_token_in_rank` (`DD:348`, `DD:352`, built by the layout kernel)
agree with the routing induced by `P`. Because the receiver in this model never reads
`rank_prefix_matrix` (the sender writes global `P.startOffset` directly; see item (h) under
"Fixed in this model" in `ParametricRing.lean`), the S4 proofs use `cachedRankPrefix`,
`cachedRecvTopkIdx`, and `cachedRecvTopkWeight` only to carry the cached values through the
frame preservation clause. -/
structure AfterNotifyCachedDispatchState (P : DispatchParams) (σ : DistState) : Prop where
  numRanksEq : σ.numRanks = P.numRanks
  channelZero : RingChannelZero P.numRanks σ
  cachedRankPrefix : ∀ s d : Fin P.numRanks,
    σ.cell (rankPrefixAddr s.val d.val) = .of .nat (P.endOffset s d)
  cachedRecvTopkIdx : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
    σ.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
      .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j)
  cachedRecvTopkWeight : ∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
    σ.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
      MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j)

/-- Concrete witness `DistState` satisfying `AfterNotifyCachedDispatchState P` for any `P` and
base state `σ'`. -/
noncomputable def witnessCachedDispatchState (P : DispatchParams) (σ' : DistState) : DistState where
  numRanks := P.numRanks
  cell p :=
    if p.region = "channel_start_offset" ∨ p.region = "channel_end_offset" ∨
        p.region = "channel_tail_idx" ∨ p.region = "channel_head_idx" then
      .of .nat 0
    else if p.region = "rank_prefix_matrix" then
      match p.space with
      | .global d =>
        if hd : d < P.numRanks then
          if hs : p.offset < P.numRanks then
            .of .nat (P.endOffset ⟨p.offset, hs⟩ ⟨d, hd⟩)
          else σ'.cell p
        else σ'.cell p
      | _ => σ'.cell p
    else if p.region = "recv_topk_idx" then
      match p.space with
      | .global d =>
        if hd : d < P.numRanks then
          let rj := Nat.unpair p.offset
          if hj : rj.2 < P.topK then
            match P.rows ⟨d, hd⟩ rj.1 with
            | some (s, t) => .of .int (P.localExpertIdx s t ⟨d, hd⟩ ⟨rj.2, hj⟩)
            | none => σ'.cell p
          else σ'.cell p
        else σ'.cell p
      | _ => σ'.cell p
    else if p.region = "recv_topk_weights" then
      match p.space with
      | .global d =>
        if hd : d < P.numRanks then
          let rj := Nat.unpair p.offset
          if hj : rj.2 < P.topK then
            match P.rows ⟨d, hd⟩ rj.1 with
            | some (s, t) => MemCell.real (P.localExpertWeight s t ⟨d, hd⟩ ⟨rj.2, hj⟩)
            | none => σ'.cell p
          else σ'.cell p
        else σ'.cell p
      | _ => σ'.cell p
    else σ'.cell p
  context := σ'.context

/-- Premise witness: `AfterNotifyCachedDispatchState P` is satisfiable for every symbolic `P`. -/
theorem afterNotifyCachedDispatch_satisfiable (P : DispatchParams) (σ' : DistState) :
    AfterNotifyCachedDispatchState P (witnessCachedDispatchState P σ') where
  numRanksEq := rfl
  channelZero :=
    { startOffZero := fun _ _ => by simp [witnessCachedDispatchState, startOff]
      endOffZero := fun _ _ => by simp [witnessCachedDispatchState, endOff]
      tailZero := fun _ _ => by simp [witnessCachedDispatchState, tailAddr]
      headZero := fun _ _ => by simp [witnessCachedDispatchState, headAddr] }
  cachedRankPrefix s d := by
    simp [witnessCachedDispatchState, rankPrefixAddr, s.isLt, d.isLt]
  cachedRecvTopkIdx s d k hk j := by
    simp [witnessCachedDispatchState, recvTopkIdxAddr, d.isLt, j.isLt, Nat.unpair_pair,
      P.rows_at s d k hk]
  cachedRecvTopkWeight s d k hk j := by
    simp [witnessCachedDispatchState, recvTopkWeightAddr, d.isLt, j.isLt, Nat.unpair_pair,
      P.rows_at s d k hk]

/-- Replace only the real token payloads of `P` while keeping the cached routing, expert layout,
and ring capacity fixed (the exact reuse pattern of K26 `cached_dispatch_main`). -/
abbrev DispatchParams.withPayload (P : DispatchParams)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ) : DispatchParams :=
  { P with payload := newPayload }

/-- **K25 → K24 → K26 handoff bridge:** starting from any complete K25 post-state `f` satisfying
`K25DispatchPost P σ₀ f`, any state `σ₁` that zeroes the four channel metadata words
(`RingChannelZero`) and preserves `rank_prefix_matrix`, `recv_topk_idx`, and `recv_topk_weights`
from `f.mem` satisfies `AfterNotifyCachedDispatchState (P.withPayload newPayload) σ₁` for
**any** new symbolic real payload `newPayload`! -/
theorem k25_post_rezero_satisfies_afterNotifyCached (P : DispatchParams) (σ₀ σ₁ : DistState)
    (newPayload : Fin P.numRanks → Fin P.numTokens → ℝ)
    {f : Config RingPC} (hK25 : K25DispatchPost P σ₀ f)
    (hRanks : σ₁.numRanks = P.numRanks)
    (hZero : RingChannelZero P.numRanks σ₁)
    (hKeepNonCtrl : ∀ p, ¬ IsControlAddr p → σ₁.cell p = f.mem.cell p) :
    AfterNotifyCachedDispatchState (P.withPayload newPayload) σ₁ := by
  rcases P with ⟨nR, nT, nE, tK, rC, hC, tI, tW, pay⟩
  let P0 : DispatchParams :=
    { numRanks := nR, numTokens := nT, numExperts := nE, topK := tK,
      ringCap := rC, hCap := hC, topkIdx := tI, topkWeight := tW, payload := pay }
  have hTokens : ∀ s d : Fin nR, (P0.withPayload newPayload).routeTokens s d = P0.routeTokens s d := by
    intro s d
    simp only [DispatchParams.routeTokens, DispatchParams.tokenToRank, P0]
    apply List.filter_congr; intro t _; congr 1; funext k
    cases tI s t k <;> simp [DispatchParams.ownsExpert, DispatchParams.numLocalExperts]
  have hLen : ∀ s d : Fin nR, (P0.withPayload newPayload).routeLen s d = P0.routeLen s d := fun s d =>
    congrArg List.length (hTokens s d)
  have hStart : ∀ s d : Fin nR, (P0.withPayload newPayload).startOffset s d = P0.startOffset s d := by
    intro s d
    simp only [DispatchParams.startOffset]
    refine Finset.sum_congr (by ext x; simp only [Finset.mem_filter, Finset.mem_univ, true_and]) ?_
    intro x _
    exact hLen x d
  have hTokEq : ∀ (s d : Fin nR) (k : Nat) (hk : k < (P0.withPayload newPayload).routeLen s d)
      (hk' : k < P0.routeLen s d),
      (P0.withPayload newPayload).routeToken s d k hk = P0.routeToken s d k hk' := by
    intro s d k hk hk'
    have hOpt : ((P0.withPayload newPayload).routeTokens s d)[k]? = (P0.routeTokens s d)[k]? :=
      congrArg (·[k]?) (hTokens s d)
    rw [List.getElem?_eq_getElem hk, List.getElem?_eq_getElem hk'] at hOpt
    exact Option.some.inj hOpt
  refine ⟨hRanks, hZero, ?_, ?_, ?_⟩
  · intro s d
    rw [hKeepNonCtrl (rankPrefixAddr s.val d.val) (by simp [IsControlAddr, rankPrefixAddr])]
    refine (hK25.2.2.2.2.1 s d).2.trans (congrArg (MemCell.of .nat) ?_)
    exact congrArg₂ (· + ·) (hStart s d).symm (hLen s d).symm
  · intro s d k hk j
    have hk' : k < P0.routeLen s d := (hLen s d) ▸ hk
    rw [hKeepNonCtrl (recvTopkIdxAddr d.val _ j.val) (by simp [IsControlAddr, recvTopkIdxAddr]),
      hStart s d, hTokEq s d k hk hk']
    refine (hK25.2.2.1 s d k hk' j).trans (congrArg (MemCell.of .int) ?_)
    simp only [DispatchParams.localExpertIdx, P0]
    cases tI s (P0.routeToken s d k hk') j <;> simp [DispatchParams.ownsExpert, DispatchParams.numLocalExperts]
  · intro s d k hk j
    have hk' : k < P0.routeLen s d := (hLen s d) ▸ hk
    rw [hKeepNonCtrl (recvTopkWeightAddr d.val _ j.val) (by simp [IsControlAddr, recvTopkWeightAddr]),
      hStart s d, hTokEq s d k hk hk']
    refine (hK25.2.2.2.1 s d k hk' j).trans (congrArg MemCell.real ?_)
    simp only [DispatchParams.localExpertWeight, P0]
    cases tI s (P0.routeToken s d k hk') j <;> simp [DispatchParams.ownsExpert, DispatchParams.numLocalExperts]

/-! ## 2. K26 Ring Schema (2 Fields Only: `recv_x` & `recv_src_idx`) -/

/-- Slot address for K26 field index `f : Fin 2`:
- `0` → `channel_x_buffers`,
- `1` → `channel_src_idx_buffers`.
K26 never touches `channel_topk_idx_buffers` or `channel_topk_weights_buffers`. -/
def k26SlotAddr (s d slot : Nat) (f : Fin 2) : Addr :=
  match f.val with
  | 0 => slotXAddr s d slot
  | _ => slotSrcIdxAddr s d slot

/-- Output address for K26 field index `f : Fin 2`:
- `0` → `recv_x`,
- `1` → `recv_src_idx`.
K26 never writes `recv_topk_idx` or `recv_topk_weights`. -/
def k26OutAddr (d row : Nat) (f : Fin 2) : Addr :=
  match f.val with
  | 0 => recvXAddr d row
  | _ => recvSrcIdxAddr d row

/-- Exact `MemCell` value transferred by K26 for route `(s, d)`, round `k`, field `f : Fin 2`. -/
noncomputable def k26ItemVal (P : DispatchParams) (s d : Fin P.numRanks) (k : Nat)
    (f : Fin 2) : MemCell :=
  if hk : k < P.routeLen s d then
    let tok := P.routeToken s d k hk
    match f.val with
    | 0 => MemCell.real (P.payload s tok)
    | _ => .of .nat tok.val
  else
    .of .nat 0

private theorem k26SlotAddr_space (s d slot : Nat) (f : Fin 2) :
    (k26SlotAddr s d slot f).space = .global d := by
  fin_cases f <;> rfl

private theorem k26OutAddr_space (d row : Nat) (f : Fin 2) :
    (k26OutAddr d row f).space = .global d := by
  fin_cases f <;> rfl

private theorem k26SlotAddr_not_control (s d slot : Nat) (f : Fin 2) :
    ¬ IsControlAddr (k26SlotAddr s d slot f) := by
  fin_cases f <;> simp [k26SlotAddr, IsControlAddr, slotXAddr, slotSrcIdxAddr]

private theorem k26OutAddr_not_control (d row : Nat) (f : Fin 2) :
    ¬ IsControlAddr (k26OutAddr d row f) := by
  fin_cases f <;> simp [k26OutAddr, IsControlAddr, recvXAddr, recvSrcIdxAddr]

private theorem k26SlotAddr_ne_outAddr (s d slot : Nat) (f : Fin 2)
    (d' row : Nat) (f' : Fin 2) :
    k26SlotAddr s d slot f ≠ k26OutAddr d' row f' := by
  fin_cases f <;> fin_cases f' <;>
    simp [k26SlotAddr, k26OutAddr, slotXAddr, slotSrcIdxAddr, recvXAddr, recvSrcIdxAddr]

private theorem k26SlotAddr_inj {s₁ d₁ slot₁ : Nat} {f₁ : Fin 2}
    {s₂ d₂ slot₂ : Nat} {f₂ : Fin 2}
    (h : k26SlotAddr s₁ d₁ slot₁ f₁ = k26SlotAddr s₂ d₂ slot₂ f₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ slot₁ = slot₂ ∧ f₁ = f₂ := by
  fin_cases f₁ <;> fin_cases f₂ <;>
    simp [k26SlotAddr, slotXAddr, slotSrcIdxAddr, Nat.pair_eq_pair] at h
  · exact ⟨h.2.1, h.1, h.2.2, rfl⟩
  · exact ⟨h.2.1, h.1, h.2.2, rfl⟩

private theorem k26OutAddr_inj {d₁ row₁ : Nat} {f₁ : Fin 2}
    {d₂ row₂ : Nat} {f₂ : Fin 2}
    (h : k26OutAddr d₁ row₁ f₁ = k26OutAddr d₂ row₂ f₂) :
    d₁ = d₂ ∧ row₁ = row₂ ∧ f₁ = f₂ := by
  fin_cases f₁ <;> fin_cases f₂ <;>
    simp [k26OutAddr, recvXAddr, recvSrcIdxAddr] at h
  · exact ⟨h.1, h.2, rfl⟩
  · exact ⟨h.1, h.2, rfl⟩

/-- K26 (`cached_dispatch_main`) instantiation of the parametric ring-buffer schema (`numFields = 2`). -/
noncomputable def k26Schema (P : DispatchParams) : RingSchema where
  numRanks := P.numRanks
  ringCap := P.ringCap
  hCap := P.hCap
  numFields := 2
  routeLen := P.routeLen
  startVal := P.startOffset
  slotAddr := k26SlotAddr
  outAddr := k26OutAddr
  itemVal := k26ItemVal P
  rowDisjoint := P.row_range_disjoint
  slotAddr_space := k26SlotAddr_space
  outAddr_space := k26OutAddr_space
  slotAddr_not_control := k26SlotAddr_not_control
  outAddr_not_control := k26OutAddr_not_control
  slotAddr_ne_outAddr := k26SlotAddr_ne_outAddr
  slotAddr_inj := k26SlotAddr_inj
  outAddr_inj := k26OutAddr_inj

/-- Parametric S4 launch for DeepEP v1 K26 (`cached_dispatch_main`, `DD:547-747`) under variant `v`.
Under `repairedRingVariant`, one agent per route stores `channel_tail_idx` (`DD:653–660`) and
`channel_head_idx` (`DD:739–740`) once per round; the model has no thread or election parameter.
This matches the pinned source at `numRanks = 8`, does not represent the multi-thread duplicate
stores at 2 and 4 ranks (`DeepEPInventory.md`), and treats `numRanks > 8` as outside the source's
supported range (`buffer.py:57`). `missingTailLeaderRingVariant` (`tailLeader := false`, global
across all routes) omits all tail publications. -/
noncomputable def parametricCachedDispatchLaunch (P : DispatchParams) (v : RingVariant) :
    Launch RingPC :=
  ringLaunch (k26Schema P) v

/-! ## 3. K26 Postcondition & Full Symbolic S4 Correctness Theorem -/

/-- Exact K26 (`cached_dispatch_main`) postcondition for all complete runs:
1. Frozen `MoEDispatch` holds on `recv_x` with respect to `P.routing`, `P.rows`, `P.tokens`;
2. Every routed output row carries the exact source token index in `recv_src_idx`;
3. **Cached metadata frame preservation:** `recv_topk_idx`, `recv_topk_weights`, and
   `rank_prefix_matrix` are untouched by K26 (`= σ₀.cell ...`); the companion "remain equal to"
   conjuncts (`P.localExpertIdx`, `P.localExpertWeight`, `P.endOffset`) simply carry the
   `AfterNotifyCachedDispatchState` premise through the frame (only the frame preservation
   `= σ₀.cell ...` is new content);
4. Every `(s, d)` ring channel has fully drained (`tail = head = P.routeLen s d`). -/
def K26CachedDispatchPost (P : DispatchParams) (σ₀ : DistState) (f : Config RingPC) : Prop :=
  MoEDispatch P.routing P.rows P.tokens (recvXOfState P.numRanks f.mem) ∧
  (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d),
    f.mem.cell (recvSrcIdxAddr d.val (P.startOffset s d + k)) = .of .nat (P.routeToken s d k hk).val) ∧
  (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
    f.mem.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
      σ₀.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) ∧
    f.mem.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
      .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j)) ∧
  (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
    f.mem.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
      σ₀.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) ∧
    f.mem.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
      MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j)) ∧
  (∀ s d : Fin P.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (P.endOffset s d)) ∧
  (∀ s d : Fin P.numRanks,
    f.mem.cell (tailAddr s.val d.val) = .of .nat (P.routeLen s d) ∧
    f.mem.cell (headAddr s.val d.val) = .of .nat (P.routeLen s d))

private theorem k26Post_of_ringPost (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀) {f : Config RingPC}
    (hPost : RingPost (k26Schema P) σ₀ f) :
    K26CachedDispatchPost P σ₀ f := by
  rcases hPost with ⟨hOut, hDrain, hFrame⟩
  refine ⟨⟨P.rows_assigns, ?_⟩, ?_, ?_, ?_, ?_, hDrain⟩
  · intro d row s t hRow _
    obtain ⟨k, hk, rfl, hTok⟩ := (P.rows_eq_some_iff d row s t).mp hRow
    have hCell := hOut s d k hk ⟨0, by dsimp only [k26Schema]; omega⟩
    simp only [k26Schema, k26OutAddr, k26ItemVal, dif_pos hk] at hCell
    simp only [recvXOfState, DispatchParams.tokens, hCell, readRealCell_real, hTok]
  · intro s d k hk
    have hCell := hOut s d k hk ⟨1, by dsimp only [k26Schema]; omega⟩
    simpa [k26Schema, k26OutAddr, k26ItemVal, dif_pos hk] using hCell
  · intro s d k hk j
    have hEq : f.mem.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
        σ₀.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) := by
      apply hFrame
      · simp [IsControlAddr, recvTopkIdxAddr]
      · intro s' d' sl fld; fin_cases fld <;> simp [k26Schema, k26SlotAddr, recvTopkIdxAddr, slotXAddr, slotSrcIdxAddr]
      · intro s' d' r _ fld; fin_cases fld <;> simp [k26Schema, k26OutAddr, recvTopkIdxAddr, recvXAddr, recvSrcIdxAddr]
    exact ⟨hEq, hEq.trans (hAfter.cachedRecvTopkIdx s d k hk j)⟩
  · intro s d k hk j
    have hEq : f.mem.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
        σ₀.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) := by
      apply hFrame
      · simp [IsControlAddr, recvTopkWeightAddr]
      · intro s' d' sl fld; fin_cases fld <;> simp [k26Schema, k26SlotAddr, recvTopkWeightAddr, slotXAddr, slotSrcIdxAddr]
      · intro s' d' r _ fld; fin_cases fld <;> simp [k26Schema, k26OutAddr, recvTopkWeightAddr, recvXAddr, recvSrcIdxAddr]
    exact ⟨hEq, hEq.trans (hAfter.cachedRecvTopkWeight s d k hk j)⟩
  · intro s d
    have hEq : f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) := by
      apply hFrame
      · simp [IsControlAddr, rankPrefixAddr]
      · intro s' d' sl fld; fin_cases fld <;> simp [k26Schema, k26SlotAddr, rankPrefixAddr, slotXAddr, slotSrcIdxAddr]
      · intro s' d' r _ fld; fin_cases fld <;> simp [k26Schema, k26OutAddr, rankPrefixAddr, recvXAddr, recvSrcIdxAddr]
    exact ⟨hEq, hEq.trans (hAfter.cachedRankPrefix s d)⟩

/-- **Parametric K26 `SoundLaunch`:** holds for all symbolic `P` and all variants `v`. -/
theorem parametricCachedDispatch_soundLaunch (P : DispatchParams) (v : RingVariant) :
    SoundLaunch (parametricCachedDispatchLaunch P v) :=
  ringLaunch_soundLaunch (k26Schema P) v

/-- **Parametric K26 `DRF`:** for ALL symbolic `numRanks, numTokens, numExperts, topK, ringCap ≥ 1,
payload` and any `AfterNotifyCachedDispatchState P σ₀`. -/
theorem parametricCachedDispatch_drf (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀) :
    DRF (parametricCachedDispatchLaunch P repairedRingVariant) σ₀ :=
  ringLaunch_drf (k26Schema P) σ₀ hAfter.channelZero

/-- **Parametric K26 `¬ Fault`:** for ALL symbolic parameters and any `AfterNotifyCachedDispatchState`. -/
theorem parametricCachedDispatch_noFault (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀) :
    ∀ sched f,
      Run (parametricCachedDispatchLaunch P repairedRingVariant)
        ((parametricCachedDispatchLaunch P repairedRingVariant).initial σ₀) sched f →
      ¬ Fault (parametricCachedDispatchLaunch P repairedRingVariant) f :=
  ringLaunch_noFault (k26Schema P) σ₀ hAfter.channelZero

/-- **Parametric K26 `CanCompleteFromEveryPrefix`:** for ALL symbolic parameters. -/
theorem parametricCachedDispatch_canComplete (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀) :
    CanCompleteFromEveryPrefix (parametricCachedDispatchLaunch P repairedRingVariant) σ₀ :=
  ringLaunch_canComplete (k26Schema P) σ₀ hAfter.channelZero

/-- **Parametric K26 `Completes`:** for ALL symbolic parameters. -/
theorem parametricCachedDispatch_completes (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀) :
    Completes (parametricCachedDispatchLaunch P repairedRingVariant) σ₀ :=
  ringLaunch_completes (k26Schema P) σ₀ hAfter.channelZero

/-- **Parametric K26 `ImplementsAll`:** every complete run satisfies `K26CachedDispatchPost P σ₀`
(frozen `MoEDispatch` + `recv_src_idx` + frame preservation of cached `recv_topk_idx`,
`recv_topk_weights`, and `rank_prefix_matrix`). -/
theorem parametricCachedDispatch_implementsAll (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀) :
    ImplementsAll (parametricCachedDispatchLaunch P repairedRingVariant) σ₀
      (K26CachedDispatchPost P σ₀) := by
  have hBase := ringLaunch_implementsAll (k26Schema P) σ₀ hAfter.channelZero
  exact ⟨hBase.1, fun sched f hRun hComp => k26Post_of_ringPost P σ₀ hAfter (hBase.2 sched f hRun hComp)⟩

/-- **Full parametric K26 (`cached_dispatch_main`, `DD:547-747`) S4 correctness theorem (`#2598`).**
All six parameters (`numRanks`, `numTokens`, `numExperts`, `topK`, `ringCap ≥ 1`, `payload`) are
unrestricted symbolic variables; `AfterNotifyCachedDispatchState P σ₀` states the explicit post-K24
premise discharged by `#2599`. -/
theorem parametricCachedDispatch_correct (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀) :
    SoundLaunch (parametricCachedDispatchLaunch P repairedRingVariant) ∧
    DRF (parametricCachedDispatchLaunch P repairedRingVariant) σ₀ ∧
    (∀ sched f,
      Run (parametricCachedDispatchLaunch P repairedRingVariant)
        ((parametricCachedDispatchLaunch P repairedRingVariant).initial σ₀) sched f →
      ¬ Fault (parametricCachedDispatchLaunch P repairedRingVariant) f) ∧
    CanCompleteFromEveryPrefix (parametricCachedDispatchLaunch P repairedRingVariant) σ₀ ∧
    Completes (parametricCachedDispatchLaunch P repairedRingVariant) σ₀ ∧
    ImplementsAll (parametricCachedDispatchLaunch P repairedRingVariant) σ₀
      (K26CachedDispatchPost P σ₀) :=
  ⟨parametricCachedDispatch_soundLaunch P repairedRingVariant,
   parametricCachedDispatch_drf P σ₀ hAfter,
   parametricCachedDispatch_noFault P σ₀ hAfter,
   parametricCachedDispatch_canComplete P σ₀ hAfter,
   parametricCachedDispatch_completes P σ₀ hAfter,
   parametricCachedDispatch_implementsAll P σ₀ hAfter⟩

/-! ## 4. K26 Single-Change Parametric Negative Controls (Including `T.shuffle_elect(96)` Hazard) -/

/-- **K26 Negative control (i) — dropped offset sync (`offsetWait := false`, `DD:673, 675`):**
dropping `T.wait_ne` breaks `CanCompleteFromEveryPrefix ∧ ImplementsAll` against `MoEDispatch`. -/
theorem neg_k26_droppedOffsetSync_breaks_moeDispatch (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hPos : 0 < P.routeLen s₀ d₀)
    (hSent : readRealCell (σ₀.cell (recvXAddr d₀.val (P.startOffset s₀ d₀))) ≠
      P.payload s₀ (P.routeToken s₀ d₀ 0 hPos)) :
    ¬ (CanCompleteFromEveryPrefix (parametricCachedDispatchLaunch P droppedOffsetSyncRingVariant) σ₀ ∧
       ImplementsAll (parametricCachedDispatchLaunch P droppedOffsetSyncRingVariant) σ₀
         (fun f => MoEDispatch P.routing P.rows P.tokens (recvXOfState P.numRanks f.mem))) := by
  rintro ⟨hCan, hImpl⟩
  apply neg_ring_droppedOffsetSync_breaks_contract (k26Schema P) σ₀ hAfter.channelZero
    s₀ d₀ hPos ⟨0, by dsimp only [k26Schema]; omega⟩
    (fun cell => readRealCell cell = P.payload s₀ (P.routeToken s₀ d₀ 0 hPos))
    (by simpa [k26Schema, k26OutAddr] using hSent)
  refine ⟨hCan, ⟨hImpl.1, fun sched f hRun hComp => ?_⟩⟩
  have hMoE := hImpl.2 sched f hRun hComp
  have hRow := P.rows_at s₀ d₀ 0 hPos
  have hEq := hMoE.2 d₀ (P.startOffset s₀ d₀) s₀ (P.routeToken s₀ d₀ 0 hPos) (by simpa using hRow) ()
  simpa [k26Schema, k26OutAddr, recvXOfState, DispatchParams.tokens] using hEq

/-- **K26 Negative control (ii) — dropped room wait (`roomWait := false`, `DD:603–607`):**
dropping `T.wait_ge(head, ...)` breaks `ImplementsAll` against `MoEDispatch`. -/
theorem neg_k26_droppedRoomWait_breaks_moeDispatch (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hWrap : P.ringCap < P.routeLen s₀ d₀)
    (hDistinct : P.payload s₀ (P.routeToken s₀ d₀ 0 (by have := P.hCap; omega)) ≠
      P.payload s₀ (P.routeToken s₀ d₀ P.ringCap hWrap)) :
    ¬ ImplementsAll (parametricCachedDispatchLaunch P droppedRoomWaitRingVariant) σ₀
        (fun f => MoEDispatch P.routing P.rows P.tokens (recvXOfState P.numRanks f.mem)) := by
  intro hImpl
  have hPos : 0 < P.routeLen s₀ d₀ := by have := P.hCap; omega
  apply neg_ring_droppedRoomWait_breaks_implementsAll (k26Schema P) σ₀ hAfter.channelZero
    s₀ d₀ hWrap ⟨0, by dsimp only [k26Schema]; omega⟩
    (fun cell => readRealCell cell = P.payload s₀ (P.routeToken s₀ d₀ 0 hPos))
    (by
      simp only [k26Schema, k26ItemVal, dif_pos hWrap, readRealCell_real]
      exact hDistinct.symm)
  refine ⟨hImpl.1, fun sched f hRun hComp => ?_⟩
  have hMoE := hImpl.2 sched f hRun hComp
  have hRow := P.rows_at s₀ d₀ 0 hPos
  have hEq := hMoE.2 d₀ (P.startOffset s₀ d₀) s₀ (P.routeToken s₀ d₀ 0 hPos) (by simpa using hRow) ()
  simpa [k26Schema, k26OutAddr, recvXOfState, DispatchParams.tokens] using hEq

/-- **K26 Negative control (iii) — unrepaired relaxed head publication (`headMode := sysRlx`, G2(a), `DD:740`):**
unrepaired K26 exhibits a cross-rank `DataRace` (`¬ DRF`) on ring slot `0`. -/
theorem neg_k26_unrepairedHeadMode_not_drf (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hne : s₀ ≠ d₀) (hWrap : P.ringCap < P.routeLen s₀ d₀) :
    ¬ DRF (parametricCachedDispatchLaunch P unrepairedHeadModeRingVariant) σ₀ :=
  neg_ring_unrepairedHeadMode_not_drf (k26Schema P) σ₀ hAfter.channelZero s₀ d₀ hne hWrap
    ⟨0, by dsimp only [k26Schema]; omega⟩

/-- **K26 Negative control (iv) — unmodified `scope="gpu"` offset load (A7, `DD:674, 676`):**
unmodified `scope="gpu"` offset loads exhibit a cross-rank `DataRace` (`¬ DRF`). -/
theorem neg_k26_unmodifiedOffsetLd_not_drf (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hne : s₀ ≠ d₀) :
    ¬ DRF (parametricCachedDispatchLaunch P unmodifiedOffsetLdRingVariant) σ₀ :=
  neg_ring_unmodifiedOffsetLd_not_drf (k26Schema P) σ₀ hAfter.channelZero s₀ d₀ hne

/-- **K26 Negative control (v) — non-symmetric heap (`symmetric := false`):**
disabling symmetric heap accessibility causes an immediate `Fault`. -/
theorem neg_k26_nonSymmetric_fault (P : DispatchParams) (σ₀ : DistState)
    (s₀ d₀ : Fin P.numRanks) (hne : s₀ ≠ d₀) :
    ∃ sched f,
      Run (parametricCachedDispatchLaunch P nonSymmetricRingVariant)
        ((parametricCachedDispatchLaunch P nonSymmetricRingVariant).initial σ₀) sched f ∧
      Fault (parametricCachedDispatchLaunch P nonSymmetricRingVariant) f :=
  neg_ring_nonSymmetric_fault (k26Schema P) σ₀ s₀ d₀ hne

/-- **K26 Negative control (vi) — missing tail publication (`tailLeader := false`, `DD:653`):**
`tailLeader := false` is global across all routes so no route publishes its tail; K26 then never
completes (`¬ Completes`) on any non-empty route `(s₀, d₀)`. Note that the head store at `DD:739`
has no matching control. -/
theorem neg_k26_missingTailLeader_not_completes (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyCachedDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hPos : 0 < P.routeLen s₀ d₀) :
    ¬ Completes (parametricCachedDispatchLaunch P missingTailLeaderRingVariant) σ₀ :=
  neg_ring_missingTailLeader_not_completes (k26Schema P) σ₀ hAfter.channelZero s₀ d₀ hPos

/-! ## 5. Concrete Two-Rank Fixture Instantiation Check -/

/-- End-to-end K26 instantiation check on `twoRankFixtureParams` (where route `0 → 1` carries 2
tokens through a `ringCap = 1` ring buffer, exercising the `T.wait_ge` room-wait crossing). -/
example (σ' : DistState) :
    SoundLaunch (parametricCachedDispatchLaunch twoRankFixtureParams repairedRingVariant) ∧
    DRF (parametricCachedDispatchLaunch twoRankFixtureParams repairedRingVariant)
      (witnessCachedDispatchState twoRankFixtureParams σ') ∧
    (∀ sched f,
      Run (parametricCachedDispatchLaunch twoRankFixtureParams repairedRingVariant)
        ((parametricCachedDispatchLaunch twoRankFixtureParams repairedRingVariant).initial
          (witnessCachedDispatchState twoRankFixtureParams σ')) sched f →
      ¬ Fault (parametricCachedDispatchLaunch twoRankFixtureParams repairedRingVariant) f) ∧
    CanCompleteFromEveryPrefix
      (parametricCachedDispatchLaunch twoRankFixtureParams repairedRingVariant)
      (witnessCachedDispatchState twoRankFixtureParams σ') ∧
    Completes (parametricCachedDispatchLaunch twoRankFixtureParams repairedRingVariant)
      (witnessCachedDispatchState twoRankFixtureParams σ') ∧
    ImplementsAll (parametricCachedDispatchLaunch twoRankFixtureParams repairedRingVariant)
      (witnessCachedDispatchState twoRankFixtureParams σ')
      (K26CachedDispatchPost twoRankFixtureParams
        (witnessCachedDispatchState twoRankFixtureParams σ')) :=
  parametricCachedDispatch_correct twoRankFixtureParams
    (witnessCachedDispatchState twoRankFixtureParams σ')
    (afterNotifyCachedDispatch_satisfiable twoRankFixtureParams σ')

end VeriTile.Bench.TileScaleDeepEPV1.Parametric
