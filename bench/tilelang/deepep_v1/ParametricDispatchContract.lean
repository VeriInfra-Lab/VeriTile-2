import bench.tilelang.deepep_v1.ParametricRing
import bench.tilelang.deepep_v1.Kernels

/-! # Parametric DeepEP v1 K25 (`dispatch_main`, `DD:270-516`) S4 Contract (`#2598`)

Generalises `twoRankDispatch_correct` (`DispatchContract.lean`) so that **every parameter is a
free symbolic variable**:
1. `numRanks : Nat` (rank count),
2. `numTokens : Nat` (tokens per rank),
3. `numExperts : Nat` (expert count, block-owned per rank via `numLocalExperts = numExperts / numRanks`, `DD:261, 379–386`),
4. `topK : Nat` (`top_k`, with arbitrary `topkIdx` / `topkWeight`),
5. `ringCap : Nat` with `1 ≤ ringCap` (arbitrary positive ring capacity),
6. `payload : Fin numRanks → Fin numTokens → ℝ` (arbitrary real-valued token payloads).

## Explicit After-Notify Premise (Discharged by `#2599`)
`AfterNotifyDispatchState P σ₀` states the exact post-K23 (`notify_dispatch_main`) state assumed
at K25 entry:
- `σ₀.numRanks = P.numRanks`,
- the four channel metadata buffers (`channel_start_offset`, `channel_end_offset`,
  `channel_tail_idx`, `channel_head_idx`) start at `0` for every `(s, d)` pair,
- `rank_prefix_matrix[s, d]` holds `P.endOffset s d`.
No proof in this file assumes an exit acquire on `T.barrier_blocks` (`E-TS8` / `E-TS19`); item 2.5
(`#2599`) discharges `AfterNotifyDispatchState` from repaired K23.

## Differences from K26 (`CachedDispatchContract.lean`)
K25 (`dispatch_main`, `DD:270-516`) transfers all `2 + 2 * P.topK` fields per routed token through
the `ringCap`-slot ring buffer:
- `recv_x` (real payload),
- `recv_src_idx` (source token index; field `1` stores `token_idx` into `channel_src_idx_buffers`
  (`DD:374`), loads it with `.plain` (`DD:485–489`), and stores it to `recv_src_idx` (`DD:490`);
  by `#2605`, both the `nc=True` original and the coherent repair lower to `.plain`, so the third
  repair is now a modelled event; neither this PR nor `#2605` has a theorem separating the two
  (`#2605`, W1)),
- `recv_topk_idx[0..topK-1]` (destination-filtered rank-local expert index `e - d * numLocalExperts`
  or `-1`, `DD:261, 379–386`),
- `recv_topk_weights[0..topK-1]` (destination-filtered gate weight or `0`, `DD:396`),
while preserving `rank_prefix_matrix` unchanged. K26 (`cached_dispatch_main`, `DD:547-747`) has
its own separate contract in `CachedDispatchContract.lean`.

## Link to Pinned Source (`#2610`) & Model Scope
No theorem links `parametricDispatchLaunch` / `parametricCachedDispatchLaunch` to the S4 launch of
`Kernels.lean` or to the pinned source; faithfulness rests on the cited `DD` lines. That link is
`#2610`. Unlike `#2607`, `SoundLaunch`, `DRF`, and `¬ Fault` are proved here for `N` agents
(covering `#2610`'s first bullet for dispatch). See `ParametricRing.lean` ("Fixed in this model")
for the complete list of structural parameters fixed in this model.

## Existing Signed Theorems Preserved
`DispatchContract.lean` (`twoRankDispatch_correct`) and `Kernels.lean` are untouched; the
concrete `twoRankFixtureParams` bridge at the bottom of this file shows that `DispatchParams`
instantiates verbatim to `Kernels.twoRankRouting`, `Kernels.twoRankRows`, and `Kernels.twoRankTokens`. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.Parametric

open VeriTile.Dist
open VeriTile.Triton (MemCell)

/-! ## 1. Explicit K23 Post-Notify State Premise -/

/-- Explicit post-K23 (`notify_dispatch_main`) initial-state precondition for K25 (`dispatch_main`).
Item 2.5 (`#2599`) discharges this premise from repaired K23 without assuming a `T.barrier_blocks`
exit acquire (`E-TS8` / `E-TS19`).

**Model assumptions on pre-dispatch metadata:** this model assumes that `rank_prefix_matrix`,
`channel_prefix_matrix`, and `is_token_in_rank` (`DD:348`, `DD:352`, built by the layout kernel)
agree with the routing induced by `P`. Because the receiver in this model never reads
`rank_prefix_matrix` (the sender writes global `P.startOffset` directly; see item (h) under
"Fixed in this model" in `ParametricRing.lean`), the S4 proofs use `rankPrefix` only for the
postcondition frame clause. -/
structure AfterNotifyDispatchState (P : DispatchParams) (σ : DistState) : Prop where
  numRanksEq : σ.numRanks = P.numRanks
  channelZero : RingChannelZero P.numRanks σ
  rankPrefix : ∀ s d : Fin P.numRanks,
    σ.cell (rankPrefixAddr s.val d.val) = .of .nat (P.endOffset s d)

/-- Concrete witness `DistState` satisfying `AfterNotifyDispatchState P` for any `P` and base
state `σ'`. -/
def witnessDispatchState (P : DispatchParams) (σ' : DistState) : DistState where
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
    else σ'.cell p
  context := σ'.context

/-- Premise witness: `AfterNotifyDispatchState P` is satisfiable for every symbolic `P`. -/
theorem afterNotifyDispatch_satisfiable (P : DispatchParams) (σ' : DistState) :
    AfterNotifyDispatchState P (witnessDispatchState P σ') where
  numRanksEq := rfl
  channelZero :=
    { startOffZero := fun _ _ => by simp [witnessDispatchState, startOff]
      endOffZero := fun _ _ => by simp [witnessDispatchState, endOff]
      tailZero := fun _ _ => by simp [witnessDispatchState, tailAddr]
      headZero := fun _ _ => by simp [witnessDispatchState, headAddr] }
  rankPrefix s d := by
    simp [witnessDispatchState, rankPrefixAddr, s.isLt, d.isLt]

/-! ## 2. K25 Ring Schema (`2 + 2 * P.topK` Fields per Routed Token) -/

/-- Slot address for K25 field index `f : Fin (2 + 2 * P.topK)`:
- `0` → `channel_x_buffers`,
- `1` → `channel_src_idx_buffers`,
- `2 + 2*j` → `channel_topk_idx_buffers` for slot `j`,
- `2 + 2*j + 1` → `channel_topk_weights_buffers` for slot `j`. -/
def k25SlotAddr (P : DispatchParams) (s d slot : Nat) (f : Fin (2 + 2 * P.topK)) : Addr :=
  match f.val with
  | 0 => slotXAddr s d slot
  | 1 => slotSrcIdxAddr s d slot
  | n + 2 =>
    if n % 2 = 0 then slotTopkIdxAddr s d slot (n / 2)
    else slotTopkWeightAddr s d slot (n / 2)

/-- Output address for K25 field index `f : Fin (2 + 2 * P.topK)`:
- `0` → `recv_x`,
- `1` → `recv_src_idx`,
- `2 + 2*j` → `recv_topk_idx` for slot `j`,
- `2 + 2*j + 1` → `recv_topk_weights` for slot `j`. -/
def k25OutAddr (P : DispatchParams) (d row : Nat) (f : Fin (2 + 2 * P.topK)) : Addr :=
  match f.val with
  | 0 => recvXAddr d row
  | 1 => recvSrcIdxAddr d row
  | n + 2 =>
    if n % 2 = 0 then recvTopkIdxAddr d row (n / 2)
    else recvTopkWeightAddr d row (n / 2)

/-- Exact `MemCell` value transferred by K25 for route `(s, d)`, round `k`, field `f`. -/
noncomputable def k25ItemVal (P : DispatchParams) (s d : Fin P.numRanks) (k : Nat)
    (f : Fin (2 + 2 * P.topK)) : MemCell :=
  if hk : k < P.routeLen s d then
    let tok := P.routeToken s d k hk
    match hf : f.val with
    | 0 => MemCell.real (P.payload s tok)
    | 1 => .of .nat tok.val
    | n + 2 =>
      let j : Fin P.topK := ⟨n / 2, by have := f.isLt; omega⟩
      if n % 2 = 0 then .of .int (P.localExpertIdx s tok d j)
      else MemCell.real (P.localExpertWeight s tok d j)
  else
    .of .nat 0

private theorem k25SlotAddr_space (P : DispatchParams) (s d slot : Nat)
    (f : Fin (2 + 2 * P.topK)) :
    (k25SlotAddr P s d slot f).space = .global d := by
  rcases f with ⟨_ | _ | n, hv⟩
  · rfl
  · rfl
  · unfold k25SlotAddr; dsimp only; split_ifs <;> rfl

private theorem k25OutAddr_space (P : DispatchParams) (d row : Nat)
    (f : Fin (2 + 2 * P.topK)) :
    (k25OutAddr P d row f).space = .global d := by
  rcases f with ⟨_ | _ | n, hv⟩
  · rfl
  · rfl
  · unfold k25OutAddr; dsimp only; split_ifs <;> rfl

private theorem k25SlotAddr_not_control (P : DispatchParams) (s d slot : Nat)
    (f : Fin (2 + 2 * P.topK)) :
    ¬ IsControlAddr (k25SlotAddr P s d slot f) := by
  rcases f with ⟨_ | _ | n, hv⟩
  · simp [k25SlotAddr, IsControlAddr, slotXAddr]
  · simp [k25SlotAddr, IsControlAddr, slotSrcIdxAddr]
  · unfold k25SlotAddr IsControlAddr; dsimp only; split_ifs <;> simp [slotTopkIdxAddr, slotTopkWeightAddr]

private theorem k25OutAddr_not_control (P : DispatchParams) (d row : Nat)
    (f : Fin (2 + 2 * P.topK)) :
    ¬ IsControlAddr (k25OutAddr P d row f) := by
  rcases f with ⟨_ | _ | n, hv⟩
  · simp [k25OutAddr, IsControlAddr, recvXAddr]
  · simp [k25OutAddr, IsControlAddr, recvSrcIdxAddr]
  · unfold k25OutAddr IsControlAddr; dsimp only; split_ifs <;> simp [recvTopkIdxAddr, recvTopkWeightAddr]

private theorem k25SlotAddr_ne_outAddr (P : DispatchParams)
    (s d slot : Nat) (f : Fin (2 + 2 * P.topK))
    (d' row : Nat) (f' : Fin (2 + 2 * P.topK)) :
    k25SlotAddr P s d slot f ≠ k25OutAddr P d' row f' := by
  rcases f with ⟨_ | _ | n, hv⟩ <;> rcases f' with ⟨_ | _ | n', hv'⟩ <;>
    (unfold k25SlotAddr k25OutAddr; dsimp only; try split_ifs) <;>
    simp [slotXAddr, slotSrcIdxAddr, slotTopkIdxAddr, slotTopkWeightAddr,
      recvXAddr, recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr]

private theorem k25SlotAddr_inj (P : DispatchParams)
    {s₁ d₁ slot₁ : Nat} {f₁ : Fin (2 + 2 * P.topK)}
    {s₂ d₂ slot₂ : Nat} {f₂ : Fin (2 + 2 * P.topK)}
    (h : k25SlotAddr P s₁ d₁ slot₁ f₁ = k25SlotAddr P s₂ d₂ slot₂ f₂) :
    s₁ = s₂ ∧ d₁ = d₂ ∧ slot₁ = slot₂ ∧ f₁ = f₂ := by
  rcases f₁ with ⟨_ | _ | n₁, hv₁⟩ <;> rcases f₂ with ⟨_ | _ | n₂, hv₂⟩ <;>
    (unfold k25SlotAddr at h; dsimp only at h)
  · simp [slotXAddr, Nat.pair_eq_pair] at h; exact ⟨h.2.1, h.1, h.2.2, rfl⟩
  · simp [slotXAddr, slotSrcIdxAddr] at h
  · split_ifs at h <;> simp [slotXAddr, slotTopkIdxAddr, slotTopkWeightAddr] at h
  · simp [slotXAddr, slotSrcIdxAddr] at h
  · simp [slotSrcIdxAddr, Nat.pair_eq_pair] at h; exact ⟨h.2.1, h.1, h.2.2, rfl⟩
  · split_ifs at h <;> simp [slotSrcIdxAddr, slotTopkIdxAddr, slotTopkWeightAddr] at h
  · split_ifs at h <;> simp [slotXAddr, slotTopkIdxAddr, slotTopkWeightAddr] at h
  · split_ifs at h <;> simp [slotSrcIdxAddr, slotTopkIdxAddr, slotTopkWeightAddr] at h
  · split_ifs at h with h1 h2 h2
    · simp [slotTopkIdxAddr, Nat.pair_eq_pair] at h
      exact ⟨h.2.1, h.1, h.2.2.1, Fin.ext (by dsimp only; omega)⟩
    · simp [slotTopkIdxAddr, slotTopkWeightAddr] at h
    · simp [slotTopkIdxAddr, slotTopkWeightAddr] at h
    · simp [slotTopkWeightAddr, Nat.pair_eq_pair] at h
      exact ⟨h.2.1, h.1, h.2.2.1, Fin.ext (by dsimp only; omega)⟩

private theorem k25OutAddr_inj (P : DispatchParams)
    {d₁ row₁ : Nat} {f₁ : Fin (2 + 2 * P.topK)}
    {d₂ row₂ : Nat} {f₂ : Fin (2 + 2 * P.topK)}
    (h : k25OutAddr P d₁ row₁ f₁ = k25OutAddr P d₂ row₂ f₂) :
    d₁ = d₂ ∧ row₁ = row₂ ∧ f₁ = f₂ := by
  rcases f₁ with ⟨_ | _ | n₁, hv₁⟩ <;> rcases f₂ with ⟨_ | _ | n₂, hv₂⟩ <;>
    (unfold k25OutAddr at h; dsimp only at h)
  · simp [recvXAddr] at h; exact ⟨h.1, h.2, rfl⟩
  · simp [recvXAddr, recvSrcIdxAddr] at h
  · split_ifs at h <;> simp [recvXAddr, recvTopkIdxAddr, recvTopkWeightAddr] at h
  · simp [recvXAddr, recvSrcIdxAddr] at h
  · simp [recvSrcIdxAddr] at h; exact ⟨h.1, h.2, rfl⟩
  · split_ifs at h <;> simp [recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr] at h
  · split_ifs at h <;> simp [recvXAddr, recvTopkIdxAddr, recvTopkWeightAddr] at h
  · split_ifs at h <;> simp [recvSrcIdxAddr, recvTopkIdxAddr, recvTopkWeightAddr] at h
  · split_ifs at h with h1 h2 h2
    · simp [recvTopkIdxAddr, Nat.pair_eq_pair] at h
      exact ⟨h.1, h.2.1, Fin.ext (by dsimp only; omega)⟩
    · simp [recvTopkIdxAddr, recvTopkWeightAddr] at h
    · simp [recvTopkIdxAddr, recvTopkWeightAddr] at h
    · simp [recvTopkWeightAddr, Nat.pair_eq_pair] at h
      exact ⟨h.1, h.2.1, Fin.ext (by dsimp only; omega)⟩

/-- K25 (`dispatch_main`) instantiation of the parametric ring-buffer schema. -/
noncomputable def k25Schema (P : DispatchParams) : RingSchema where
  numRanks := P.numRanks
  ringCap := P.ringCap
  hCap := P.hCap
  numFields := 2 + 2 * P.topK
  routeLen := P.routeLen
  startVal := P.startOffset
  slotAddr := k25SlotAddr P
  outAddr := k25OutAddr P
  itemVal := k25ItemVal P
  rowDisjoint := P.row_range_disjoint
  slotAddr_space := k25SlotAddr_space P
  outAddr_space := k25OutAddr_space P
  slotAddr_not_control := k25SlotAddr_not_control P
  outAddr_not_control := k25OutAddr_not_control P
  slotAddr_ne_outAddr := k25SlotAddr_ne_outAddr P
  slotAddr_inj := k25SlotAddr_inj P
  outAddr_inj := k25OutAddr_inj P

/-- Parametric S4 launch for DeepEP v1 K25 (`dispatch_main`, `DD:270-516`) under variant `v`. -/
noncomputable def parametricDispatchLaunch (P : DispatchParams) (v : RingVariant) : Launch RingPC :=
  ringLaunch (k25Schema P) v

/-! ## 3. K25 Postcondition & Full Symbolic S4 Correctness Theorem -/

/-- Exact K25 (`dispatch_main`) postcondition for all complete runs:
1. Frozen `MoEDispatch` holds on `recv_x` with respect to `P.routing`, `P.rows`, `P.tokens`;
2. Every routed output row carries the exact source token index in `recv_src_idx`;
3. Every routed output row carries destination-filtered `recv_topk_idx` and `recv_topk_weights`
   for every top-k slot `j : Fin P.topK`;
4. `rank_prefix_matrix` is preserved unchanged from `σ₀` (and equals `P.endOffset s d`);
5. Every `(s, d)` ring channel has fully drained (`tail = head = P.routeLen s d`). -/
def K25DispatchPost (P : DispatchParams) (σ₀ : DistState) (f : Config RingPC) : Prop :=
  MoEDispatch P.routing P.rows P.tokens (recvXOfState P.numRanks f.mem) ∧
  (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d),
    f.mem.cell (recvSrcIdxAddr d.val (P.startOffset s d + k)) = .of .nat (P.routeToken s d k hk).val) ∧
  (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
    f.mem.cell (recvTopkIdxAddr d.val (P.startOffset s d + k) j.val) =
      .of .int (P.localExpertIdx s (P.routeToken s d k hk) d j)) ∧
  (∀ s d : Fin P.numRanks, ∀ k (hk : k < P.routeLen s d) (j : Fin P.topK),
    f.mem.cell (recvTopkWeightAddr d.val (P.startOffset s d + k) j.val) =
      MemCell.real (P.localExpertWeight s (P.routeToken s d k hk) d j)) ∧
  (∀ s d : Fin P.numRanks,
    f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) ∧
    f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (P.endOffset s d)) ∧
  (∀ s d : Fin P.numRanks,
    f.mem.cell (tailAddr s.val d.val) = .of .nat (P.routeLen s d) ∧
    f.mem.cell (headAddr s.val d.val) = .of .nat (P.routeLen s d))

private theorem k25Post_of_ringPost (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀) {f : Config RingPC}
    (hPost : RingPost (k25Schema P) σ₀ f) :
    K25DispatchPost P σ₀ f := by
  rcases hPost with ⟨hOut, hDrain, hFrame⟩
  refine ⟨⟨P.rows_assigns, ?_⟩, ?_, ?_, ?_, ?_, hDrain⟩
  · -- Frozen `MoEDispatch` payload equality on every assigned row
    intro d row s t hRow _
    obtain ⟨k, hk, rfl, hTok⟩ := (P.rows_eq_some_iff d row s t).mp hRow
    have hCell := hOut s d k hk ⟨0, by dsimp only [k25Schema]; omega⟩
    simp only [k25Schema, k25OutAddr, k25ItemVal, dif_pos hk] at hCell
    simp only [recvXOfState, DispatchParams.tokens, hCell, readRealCell_real, hTok]
  · -- `recv_src_idx`
    intro s d k hk
    have hCell := hOut s d k hk ⟨1, by dsimp only [k25Schema]; omega⟩
    simpa [k25Schema, k25OutAddr, k25ItemVal, dif_pos hk] using hCell
  · -- `recv_topk_idx`
    intro s d k hk j
    have hCell := hOut s d k hk ⟨2 * j.val + 2, by dsimp only [k25Schema]; omega⟩
    simp only [k25Schema, k25OutAddr, k25ItemVal, dif_pos hk] at hCell
    have hEven : (2 * j.val) % 2 = 0 := by omega
    have hDiv : (2 * j.val) / 2 = j.val := by omega
    simp only [hEven, ↓reduceIte, hDiv] at hCell
    exact hCell
  · -- `recv_topk_weights`
    intro s d k hk j
    have hCell := hOut s d k hk ⟨(2 * j.val + 1) + 2, by dsimp only [k25Schema]; omega⟩
    simp only [k25Schema, k25OutAddr, k25ItemVal, dif_pos hk] at hCell
    have hOdd : ¬ ((2 * j.val + 1) % 2 = 0) := by omega
    have hDiv : (2 * j.val + 1) / 2 = j.val := by omega
    simp only [hOdd, ↓reduceIte, hDiv] at hCell
    exact hCell
  · -- `rank_prefix_matrix` frame preservation
    intro s d
    have hEq : f.mem.cell (rankPrefixAddr s.val d.val) = σ₀.cell (rankPrefixAddr s.val d.val) := by
      apply hFrame
      · simp [IsControlAddr, rankPrefixAddr]
      · intro s' d' sl fld
        rcases fld with ⟨_ | _ | n, hv⟩
        · simp [k25Schema, k25SlotAddr, rankPrefixAddr, slotXAddr]
        · simp [k25Schema, k25SlotAddr, rankPrefixAddr, slotSrcIdxAddr]
        · unfold k25Schema k25SlotAddr rankPrefixAddr; dsimp only
          split_ifs <;> simp [slotTopkIdxAddr, slotTopkWeightAddr]
      · intro s' d' r _ fld
        rcases fld with ⟨_ | _ | n, hv⟩
        · simp [k25Schema, k25OutAddr, rankPrefixAddr, recvXAddr]
        · simp [k25Schema, k25OutAddr, rankPrefixAddr, recvSrcIdxAddr]
        · unfold k25Schema k25OutAddr rankPrefixAddr; dsimp only
          split_ifs <;> simp [recvTopkIdxAddr, recvTopkWeightAddr]
    exact ⟨hEq, hEq.trans (hAfter.rankPrefix s d)⟩

/-- **Parametric K25 `SoundLaunch`:** holds for all symbolic `P` and all variants `v`. -/
theorem parametricDispatch_soundLaunch (P : DispatchParams) (v : RingVariant) :
    SoundLaunch (parametricDispatchLaunch P v) :=
  ringLaunch_soundLaunch (k25Schema P) v

/-- **Parametric K25 `DRF`:** for ALL symbolic `numRanks, numTokens, numExperts, topK, ringCap ≥ 1,
payload` and any `AfterNotifyDispatchState P σ₀`. -/
theorem parametricDispatch_drf (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀) :
    DRF (parametricDispatchLaunch P repairedRingVariant) σ₀ :=
  ringLaunch_drf (k25Schema P) σ₀ hAfter.channelZero

/-- **Parametric K25 `¬ Fault`:** for ALL symbolic parameters and any `AfterNotifyDispatchState`. -/
theorem parametricDispatch_noFault (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀) :
    ∀ sched f,
      Run (parametricDispatchLaunch P repairedRingVariant)
        ((parametricDispatchLaunch P repairedRingVariant).initial σ₀) sched f →
      ¬ Fault (parametricDispatchLaunch P repairedRingVariant) f :=
  ringLaunch_noFault (k25Schema P) σ₀ hAfter.channelZero

/-- **Parametric K25 `CanCompleteFromEveryPrefix`:** for ALL symbolic parameters. -/
theorem parametricDispatch_canComplete (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀) :
    CanCompleteFromEveryPrefix (parametricDispatchLaunch P repairedRingVariant) σ₀ :=
  ringLaunch_canComplete (k25Schema P) σ₀ hAfter.channelZero

/-- **Parametric K25 `Completes`:** for ALL symbolic parameters. -/
theorem parametricDispatch_completes (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀) :
    Completes (parametricDispatchLaunch P repairedRingVariant) σ₀ :=
  ringLaunch_completes (k25Schema P) σ₀ hAfter.channelZero

/-- **Parametric K25 `ImplementsAll`:** every complete run satisfies `K25DispatchPost P σ₀`
(including frozen `MoEDispatch`). -/
theorem parametricDispatch_implementsAll (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀) :
    ImplementsAll (parametricDispatchLaunch P repairedRingVariant) σ₀ (K25DispatchPost P σ₀) := by
  have hBase := ringLaunch_implementsAll (k25Schema P) σ₀ hAfter.channelZero
  exact ⟨hBase.1, fun sched f hRun hComp => k25Post_of_ringPost P σ₀ hAfter (hBase.2 sched f hRun hComp)⟩

/-- **Full parametric K25 (`dispatch_main`, `DD:270-516`) S4 correctness theorem (`#2598`).**
All six parameters (`numRanks`, `numTokens`, `numExperts`, `topK`, `ringCap ≥ 1`, `payload`) are
unrestricted symbolic variables; `AfterNotifyDispatchState P σ₀` states the explicit post-K23
premise discharged by `#2599`. -/
theorem parametricDispatch_correct (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀) :
    SoundLaunch (parametricDispatchLaunch P repairedRingVariant) ∧
    DRF (parametricDispatchLaunch P repairedRingVariant) σ₀ ∧
    (∀ sched f,
      Run (parametricDispatchLaunch P repairedRingVariant)
        ((parametricDispatchLaunch P repairedRingVariant).initial σ₀) sched f →
      ¬ Fault (parametricDispatchLaunch P repairedRingVariant) f) ∧
    CanCompleteFromEveryPrefix (parametricDispatchLaunch P repairedRingVariant) σ₀ ∧
    Completes (parametricDispatchLaunch P repairedRingVariant) σ₀ ∧
    ImplementsAll (parametricDispatchLaunch P repairedRingVariant) σ₀ (K25DispatchPost P σ₀) :=
  ⟨parametricDispatch_soundLaunch P repairedRingVariant,
   parametricDispatch_drf P σ₀ hAfter,
   parametricDispatch_noFault P σ₀ hAfter,
   parametricDispatch_canComplete P σ₀ hAfter,
   parametricDispatch_completes P σ₀ hAfter,
   parametricDispatch_implementsAll P σ₀ hAfter⟩

/-! ## 4. K25 Single-Change Parametric Negative Controls -/

/-- **K25 Negative control (i) — dropped offset sync (`offsetWait := false`):**
for ANY symbolic `P` with a non-empty route `(s₀, d₀)` whose initial `recv_x` cell does not already
equal the first routed token's payload, dropping `T.wait_ne` breaks `CanCompleteFromEveryPrefix ∧
ImplementsAll` against frozen `MoEDispatch`. -/
theorem neg_k25_droppedOffsetSync_breaks_moeDispatch (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hPos : 0 < P.routeLen s₀ d₀)
    (hSent : readRealCell (σ₀.cell (recvXAddr d₀.val (P.startOffset s₀ d₀))) ≠
      P.payload s₀ (P.routeToken s₀ d₀ 0 hPos)) :
    ¬ (CanCompleteFromEveryPrefix (parametricDispatchLaunch P droppedOffsetSyncRingVariant) σ₀ ∧
       ImplementsAll (parametricDispatchLaunch P droppedOffsetSyncRingVariant) σ₀
         (fun f => MoEDispatch P.routing P.rows P.tokens (recvXOfState P.numRanks f.mem))) := by
  rintro ⟨hCan, hImpl⟩
  apply neg_ring_droppedOffsetSync_breaks_contract (k25Schema P) σ₀ hAfter.channelZero
    s₀ d₀ hPos ⟨0, by dsimp only [k25Schema]; omega⟩
    (fun cell => readRealCell cell = P.payload s₀ (P.routeToken s₀ d₀ 0 hPos))
    hSent
  refine ⟨hCan, ⟨hImpl.1, fun sched f hRun hComp => ?_⟩⟩
  have hMoE := hImpl.2 sched f hRun hComp
  have hRow := P.rows_at s₀ d₀ 0 hPos
  have hEq := hMoE.2 d₀ (P.startOffset s₀ d₀) s₀ (P.routeToken s₀ d₀ 0 hPos) (by simpa using hRow) ()
  simpa [k25Schema, k25OutAddr, recvXOfState, DispatchParams.tokens] using hEq

/-- **K25 Negative control (ii) — dropped room wait (`roomWait := false`):**
for ANY symbolic `P` with a route `(s₀, d₀)` wrapping the ring (`P.ringCap < P.routeLen s₀ d₀`)
whose round-0 and round-`ringCap` tokens have distinct payloads, dropping `T.wait_ge(head, ...)`
breaks `ImplementsAll` against frozen `MoEDispatch`. -/
theorem neg_k25_droppedRoomWait_breaks_moeDispatch (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hWrap : P.ringCap < P.routeLen s₀ d₀)
    (hDistinct : P.payload s₀ (P.routeToken s₀ d₀ 0 (by have := P.hCap; omega)) ≠
      P.payload s₀ (P.routeToken s₀ d₀ P.ringCap hWrap)) :
    ¬ ImplementsAll (parametricDispatchLaunch P droppedRoomWaitRingVariant) σ₀
        (fun f => MoEDispatch P.routing P.rows P.tokens (recvXOfState P.numRanks f.mem)) := by
  intro hImpl
  have hPos : 0 < P.routeLen s₀ d₀ := by have := P.hCap; omega
  apply neg_ring_droppedRoomWait_breaks_implementsAll (k25Schema P) σ₀ hAfter.channelZero
    s₀ d₀ hWrap ⟨0, by dsimp only [k25Schema]; omega⟩
    (fun cell => readRealCell cell = P.payload s₀ (P.routeToken s₀ d₀ 0 hPos))
    (by
      simp only [k25Schema, k25ItemVal, dif_pos hWrap, readRealCell_real]
      exact hDistinct.symm)
  refine ⟨hImpl.1, fun sched f hRun hComp => ?_⟩
  have hMoE := hImpl.2 sched f hRun hComp
  have hRow := P.rows_at s₀ d₀ 0 hPos
  have hEq := hMoE.2 d₀ (P.startOffset s₀ d₀) s₀ (P.routeToken s₀ d₀ 0 hPos) (by simpa using hRow) ()
  simpa [k25Schema, k25OutAddr, recvXOfState, DispatchParams.tokens] using hEq

/-- **K25 Negative control (iii) — unrepaired relaxed head publication (`headMode := sysRlx`, G2(a)):**
for ANY symbolic `P` with a cross-rank route `s₀ ≠ d₀` wrapping the ring (`P.ringCap < P.routeLen s₀ d₀`),
unrepaired K25 (`DD:511` relaxed head store) exhibits a cross-rank `DataRace` (`¬ DRF`). -/
theorem neg_k25_unrepairedHeadMode_not_drf (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hne : s₀ ≠ d₀) (hWrap : P.ringCap < P.routeLen s₀ d₀) :
    ¬ DRF (parametricDispatchLaunch P unrepairedHeadModeRingVariant) σ₀ :=
  neg_ring_unrepairedHeadMode_not_drf (k25Schema P) σ₀ hAfter.channelZero s₀ d₀ hne hWrap
    ⟨0, by dsimp only [k25Schema]; omega⟩

/-- **K25 Negative control (iv) — unmodified `scope="gpu"` offset load (A7, `DD:432, 434`):**
for ANY symbolic `P` with a cross-rank pair `s₀ ≠ d₀`, unmodified `scope="gpu"` offset loads
exhibit a cross-rank `DataRace` (`¬ DRF`). -/
theorem neg_k25_unmodifiedOffsetLd_not_drf (P : DispatchParams) (σ₀ : DistState)
    (hAfter : AfterNotifyDispatchState P σ₀)
    (s₀ d₀ : Fin P.numRanks) (hne : s₀ ≠ d₀) :
    ¬ DRF (parametricDispatchLaunch P unmodifiedOffsetLdRingVariant) σ₀ :=
  neg_ring_unmodifiedOffsetLd_not_drf (k25Schema P) σ₀ hAfter.channelZero s₀ d₀ hne

/-- **K25 Negative control (v) — non-symmetric heap (`symmetric := false`):**
for ANY symbolic `P` with a cross-rank pair `s₀ ≠ d₀`, disabling symmetric heap accessibility
causes an immediate `Fault`. -/
theorem neg_k25_nonSymmetric_fault (P : DispatchParams) (σ₀ : DistState)
    (s₀ d₀ : Fin P.numRanks) (hne : s₀ ≠ d₀) :
    ∃ sched f,
      Run (parametricDispatchLaunch P nonSymmetricRingVariant)
        ((parametricDispatchLaunch P nonSymmetricRingVariant).initial σ₀) sched f ∧
      Fault (parametricDispatchLaunch P nonSymmetricRingVariant) f :=
  neg_ring_nonSymmetric_fault (k25Schema P) σ₀ s₀ d₀ hne

/-! ## 5. Concrete Two-Rank Fixture Instantiation Bridge -/

/-- Instantiation of `DispatchParams` reproducing the concrete two-rank fixture in `Kernels.lean`
(`numRanks = 2`, `numTokens = 2`, `numExperts = 2` so `numLocalExperts = 1`: rank `0` owns expert `0`
with local index `0` and rank `1` owns expert `1` with local index `0`; `topK = 2`, `ringCap = 1`,
payloads `11, 13, 21, 23`). -/
noncomputable def twoRankFixtureParams : DispatchParams where
  numRanks := 2
  numTokens := 2
  numExperts := 2
  topK := 2
  ringCap := 1
  hCap := Nat.le_refl 1
  topkIdx s t k :=
    match s.val, t.val, k.val with
    | 0, 0, 0 => some ⟨0, by omega⟩
    | 0, 0, 1 => some ⟨1, by omega⟩
    | 0, 1, 0 => some ⟨1, by omega⟩
    | 0, 1, 1 => none
    | 1, 0, 0 => some ⟨0, by omega⟩
    | 1, 0, 1 => none
    | 1, 1, 0 => some ⟨0, by omega⟩
    | 1, 1, 1 => some ⟨1, by omega⟩
    | _, _, _ => none
  topkWeight s t k :=
    match s.val, t.val, k.val with
    | 0, 0, _ => 1 / 2
    | 0, 1, 0 => 1
    | 1, 0, 0 => 1
    | 1, 1, _ => 1 / 2
    | _, _, _ => 0
  payload s t := fixtureTokenVal s t

theorem twoRankFixtureParams_routing_dest (s : Fin 2) (t : Fin 2) :
    twoRankFixtureParams.routing.dest s t = twoRankRouting.dest s t := by
  fin_cases s <;> fin_cases t <;>
    (ext d; fin_cases d <;>
      (rw [DispatchParams.mem_routing_dest];
       simp [DispatchParams.tokenToRank, DispatchParams.numLocalExperts,
         twoRankFixtureParams, twoRankRouting, List.finRange];
       decide))

private theorem twoRankFixture_routeTokens_00 :
    twoRankFixtureParams.routeTokens (0 : Fin 2) (0 : Fin 2) = [(0 : Fin 2)] := by
  simp [DispatchParams.routeTokens, DispatchParams.tokenToRank, DispatchParams.numLocalExperts,
    twoRankFixtureParams, List.finRange]

private theorem twoRankFixture_routeTokens_01 :
    twoRankFixtureParams.routeTokens (0 : Fin 2) (1 : Fin 2) = [(0 : Fin 2), (1 : Fin 2)] := by
  simp [DispatchParams.routeTokens, DispatchParams.tokenToRank, DispatchParams.numLocalExperts,
    twoRankFixtureParams, List.finRange]

private theorem twoRankFixture_routeTokens_10 :
    twoRankFixtureParams.routeTokens (1 : Fin 2) (0 : Fin 2) = [(0 : Fin 2), (1 : Fin 2)] := by
  simp [DispatchParams.routeTokens, DispatchParams.tokenToRank, DispatchParams.numLocalExperts,
    twoRankFixtureParams, List.finRange]

private theorem twoRankFixture_routeTokens_11 :
    twoRankFixtureParams.routeTokens (1 : Fin 2) (1 : Fin 2) = [(1 : Fin 2)] := by
  simp [DispatchParams.routeTokens, DispatchParams.tokenToRank, DispatchParams.numLocalExperts,
    twoRankFixtureParams, List.finRange]

private theorem twoRankFixture_routeLen_00 :
    twoRankFixtureParams.routeLen (0 : Fin 2) (0 : Fin 2) = 1 := by
  rw [DispatchParams.routeLen, twoRankFixture_routeTokens_00]; rfl

private theorem twoRankFixture_routeLen_01 :
    twoRankFixtureParams.routeLen (0 : Fin 2) (1 : Fin 2) = 2 := by
  rw [DispatchParams.routeLen, twoRankFixture_routeTokens_01]; rfl

private theorem twoRankFixture_routeLen_10 :
    twoRankFixtureParams.routeLen (1 : Fin 2) (0 : Fin 2) = 2 := by
  rw [DispatchParams.routeLen, twoRankFixture_routeTokens_10]; rfl

private theorem twoRankFixture_routeLen_11 :
    twoRankFixtureParams.routeLen (1 : Fin 2) (1 : Fin 2) = 1 := by
  rw [DispatchParams.routeLen, twoRankFixture_routeTokens_11]; rfl

private theorem twoRankFixture_startOffset_00 :
    twoRankFixtureParams.startOffset (0 : Fin 2) (0 : Fin 2) = 0 := by
  rw [DispatchParams.startOffset, Finset.sum_filter]
  change ∑ s' : Fin 2, (if s' < (0 : Fin 2) then twoRankFixtureParams.routeLen s' (0 : Fin 2) else 0) = 0
  rw [Fin.sum_univ_two]; decide

private theorem twoRankFixture_startOffset_01 :
    twoRankFixtureParams.startOffset (0 : Fin 2) (1 : Fin 2) = 0 := by
  rw [DispatchParams.startOffset, Finset.sum_filter]
  change ∑ s' : Fin 2, (if s' < (0 : Fin 2) then twoRankFixtureParams.routeLen s' (1 : Fin 2) else 0) = 0
  rw [Fin.sum_univ_two]; decide

private theorem twoRankFixture_startOffset_10 :
    twoRankFixtureParams.startOffset (1 : Fin 2) (0 : Fin 2) = 1 := by
  rw [DispatchParams.startOffset, Finset.sum_filter]
  change ∑ s' : Fin 2, (if s' < (1 : Fin 2) then twoRankFixtureParams.routeLen s' (0 : Fin 2) else 0) = 1
  rw [Fin.sum_univ_two]
  simp [twoRankFixture_routeLen_00]

private theorem twoRankFixture_startOffset_11 :
    twoRankFixtureParams.startOffset (1 : Fin 2) (1 : Fin 2) = 2 := by
  rw [DispatchParams.startOffset, Finset.sum_filter]
  change ∑ s' : Fin 2, (if s' < (1 : Fin 2) then twoRankFixtureParams.routeLen s' (1 : Fin 2) else 0) = 2
  rw [Fin.sum_univ_two]
  simp [twoRankFixture_routeLen_01]

private theorem twoRankFixture_endOffset_le_three (s d : Fin 2) :
    twoRankFixtureParams.endOffset s d ≤ 3 := by
  fin_cases s <;> fin_cases d
  · change twoRankFixtureParams.startOffset (0 : Fin 2) (0 : Fin 2) +
      twoRankFixtureParams.routeLen (0 : Fin 2) (0 : Fin 2) ≤ 3
    rw [twoRankFixture_startOffset_00, twoRankFixture_routeLen_00]; omega
  · change twoRankFixtureParams.startOffset (0 : Fin 2) (1 : Fin 2) +
      twoRankFixtureParams.routeLen (0 : Fin 2) (1 : Fin 2) ≤ 3
    rw [twoRankFixture_startOffset_01, twoRankFixture_routeLen_01]; omega
  · change twoRankFixtureParams.startOffset (1 : Fin 2) (0 : Fin 2) +
      twoRankFixtureParams.routeLen (1 : Fin 2) (0 : Fin 2) ≤ 3
    rw [twoRankFixture_startOffset_10, twoRankFixture_routeLen_10]
  · change twoRankFixtureParams.startOffset (1 : Fin 2) (1 : Fin 2) +
      twoRankFixtureParams.routeLen (1 : Fin 2) (1 : Fin 2) ≤ 3
    rw [twoRankFixture_startOffset_11, twoRankFixture_routeLen_11]

theorem twoRankFixtureParams_rows (d : Fin 2) (p : Nat) :
    twoRankFixtureParams.rows d p = twoRankRows d p := by
  have hR00 := twoRankFixture_routeTokens_00
  have hR01 := twoRankFixture_routeTokens_01
  have hR10 := twoRankFixture_routeTokens_10
  have hR11 := twoRankFixture_routeTokens_11
  have hL00 := twoRankFixture_routeLen_00
  have hL01 := twoRankFixture_routeLen_01
  have hL10 := twoRankFixture_routeLen_10
  have hL11 := twoRankFixture_routeLen_11
  have hS00 := twoRankFixture_startOffset_00
  have hS01 := twoRankFixture_startOffset_01
  have hS10 := twoRankFixture_startOffset_10
  have hS11 := twoRankFixture_startOffset_11
  match p with
  | 0 =>
    fin_cases d
    · have h := twoRankFixtureParams.rows_at (0 : Fin 2) (0 : Fin 2) 0 (by omega)
      simpa [hS00, DispatchParams.routeToken, hR00, twoRankRows] using h
    · have h := twoRankFixtureParams.rows_at (0 : Fin 2) (1 : Fin 2) 0 (by omega)
      simpa [hS01, DispatchParams.routeToken, hR01, twoRankRows] using h
  | 1 =>
    fin_cases d
    · have h := twoRankFixtureParams.rows_at (1 : Fin 2) (0 : Fin 2) 0 (by omega)
      simpa [hS10, DispatchParams.routeToken, hR10, twoRankRows] using h
    · have h := twoRankFixtureParams.rows_at (0 : Fin 2) (1 : Fin 2) 1 (by omega)
      simpa [hS01, DispatchParams.routeToken, hR01, twoRankRows] using h
  | 2 =>
    fin_cases d
    · have h := twoRankFixtureParams.rows_at (1 : Fin 2) (0 : Fin 2) 1 (by omega)
      simpa [hS10, DispatchParams.routeToken, hR10, twoRankRows] using h
    · have h := twoRankFixtureParams.rows_at (1 : Fin 2) (1 : Fin 2) 0 (by omega)
      simpa [hS11, DispatchParams.routeToken, hR11, twoRankRows] using h
  | n + 3 =>
    cases h : twoRankFixtureParams.rows d (n + 3) with
    | none => fin_cases d <;> rfl
    | some st =>
      obtain ⟨k, hk, hEq, _⟩ := (twoRankFixtureParams.rows_eq_some_iff d (n + 3) st.1 st.2).mp h
      have hLe := twoRankFixture_endOffset_le_three st.1 d
      unfold DispatchParams.endOffset at hLe
      omega

theorem twoRankFixtureParams_tokens :
    twoRankFixtureParams.tokens = twoRankTokens := by
  funext s i; rfl

/-- End-to-end instantiation check on `twoRankFixtureParams` (where route `0 → 1` carries 2 tokens
through a `ringCap = 1` ring buffer, exercising the `T.wait_ge` room-wait crossing). -/
example (σ' : DistState) :
    SoundLaunch (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant) ∧
    DRF (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
      (witnessDispatchState twoRankFixtureParams σ') ∧
    (∀ sched f,
      Run (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
        ((parametricDispatchLaunch twoRankFixtureParams repairedRingVariant).initial
          (witnessDispatchState twoRankFixtureParams σ')) sched f →
      ¬ Fault (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant) f) ∧
    CanCompleteFromEveryPrefix (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
      (witnessDispatchState twoRankFixtureParams σ') ∧
    Completes (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
      (witnessDispatchState twoRankFixtureParams σ') ∧
    ImplementsAll (parametricDispatchLaunch twoRankFixtureParams repairedRingVariant)
      (witnessDispatchState twoRankFixtureParams σ')
      (K25DispatchPost twoRankFixtureParams (witnessDispatchState twoRankFixtureParams σ')) :=
  parametricDispatch_correct twoRankFixtureParams
    (witnessDispatchState twoRankFixtureParams σ')
    (afterNotifyDispatch_satisfiable twoRankFixtureParams σ')

/-- Committed regression checks pinning `DispatchParams.localExpertIdx` to rank-local indices
(`e - d * numLocalExperts`, `DD:261, 379–386`) on `twoRankFixtureParams` (`numRanks = 2`,
`numExperts = 2`, `numLocalExperts = 1`): rank 1 receives expert 1 as local index `0` (not global
index `1`), and rank 0 receives unowned expert 1 as `-1`. Reverting `localExpertIdx` to global
`(e.val : Int)` breaks the two rank-1 examples. -/
private theorem twoRankFixture_localExpertIdx_r0_t0_d1 :
    twoRankFixtureParams.localExpertIdx ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ = 0 := by
  simp [DispatchParams.localExpertIdx, DispatchParams.numLocalExperts, twoRankFixtureParams]

private theorem twoRankFixture_localExpertIdx_r1_t1_d1 :
    twoRankFixtureParams.localExpertIdx ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ ⟨1, by decide⟩ = 0 := by
  simp [DispatchParams.localExpertIdx, DispatchParams.numLocalExperts, twoRankFixtureParams]

private theorem twoRankFixture_localExpertIdx_r0_t0_d0_unowned :
    twoRankFixtureParams.localExpertIdx ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨1, by decide⟩ = -1 := by
  simp [DispatchParams.localExpertIdx, DispatchParams.numLocalExperts, twoRankFixtureParams]

end VeriTile.Bench.TileScaleDeepEPV1.Parametric
