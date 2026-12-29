/-
Copyright (c) 2026 VeriInfra-Lab. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1_combine.InPlaceK27AndUnifiedChain

/-!
# DeepEP v1 K23 `barrier_signal` Release, Real S4 K24 Option (a) Launch & Raw-Int32 K26 Run Correspondence (`#2600`)

UNSIGNED. Additive hand-side composition module closing the remaining `#2964` review items (F1, F2,
F3) and Interface Table `8059652563` §5 items 1(i) and 8 without modifying any existing Lean file
or any signed/frozen artifact:

1. **Interface §5 Item 1(i) — Exact 1-to-1 `IntZeroSim` Run Correspondence for K26 (No `ctrlNat`
   State Conversion Needed Before K26):**
   - Defines `IntZeroSim Z σ₁ σ₂`: states `σ₁` and `σ₂` agree everywhere except possibly on control
     addresses `p ∈ Z` where `σ₁` holds `.of .int 0` (raw int32 zero written by K24 option (a)) and
     `σ₂` holds `.of .nat 0` (the `ctrlNat`-converted value).
   - Proves that `memExtRingLaunch S repairedExtVariant` (for any schema `S` whose `slotAddr` is
     disjoint from `IsExtCtrlRegion`) and `rowMajorSHCachedDispatchLaunch E repairedExtVariant`
     satisfy an exact **1-to-1 `Run` bijection** between raw `.of .int 0` control states (`k24RawPullback`)
     and `ctrlNat`-converted states (`k24CtrlToExtState`), preserving the exact `Schedule`, `History`,
     `pc`, `DRF`, `NoFault`, `Completes`, and byte-identical outputs on every non-control cell
     (`recv_x`, `recv_src_idx`, `send_head`, `recv_channel_offset`, `recv_topk_*`, `barrier_signal`,
     shared memory).
   - Includes single-change negative control `neg_intZeroSim_waitGeZero_not_completes`: a launch
     emitting `.wait (.word p) .ge 0` (threshold `0`) completes from `.of .nat 0` but hangs
     (`¬ Completes`) from `.of .int 0`, proving why the `¬ cmp.holds 0 n` invariant of K26's four
     wait sites is essential.

2. **Real Concurrent S4 Multi-Channel K24 Option (a) Launch (`k24Int32OptionALaunch`, closing `#2964` F1):**
   - Models `cached_notify_dispatch_main` (`DD:528–559`) as a genuine concurrent multi-rank S4
     launch writing `.of .int 0` to all `4 * C * N` row-major control cells `c * N + s` (`0 ≤ c < C`),
     incrementing `barrier_signal[r, t]` by `+1` via `.discardAddResult`, and synchronizing across
     all `N` ranks via repaired `T.barrier_blocks`.
   - Proves `SoundLaunch`, `NoFault`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
     `ImplementsAll`, and `k24Int32OptionA_inhabits_wrapPostContract` (inhabiting `K24WrapPostContract`
     from a real concurrent S4 launch run rather than a pure state transformer; honest scope note:
     `#2834`'s generated `k24WrapLaunch` still requires its own `barrierStep` and 8-region
     `preserveMeta` lemmas on the generated side).
   - Includes single-change negative control `neg_k24Int32OptionA_nonNatBarrier_not_completes`.

3. **Concurrent Memory-Routed K23 with `barrier_signal` `+1` Release (`memRoutedExtK23WithBarrierLaunch`,
   closing `#2964` F3 / §5 item 8):**
   - Extends `memRoutedExtK23Launch N C T` with concurrent rank-local atomic `.discardAddResult` `+1`
     increments on `barrier_signal[r, t]` (`DD:99`) inside ONE S4 launch.
   - Proves `SoundLaunch`, `NoFault`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
     `ImplementsAll`, discharge of `AfterNotifyExtDispatchWithChPrefix`, and `K24BarrierHeadroom N (k + 1) → k`.
   - Includes single-change negative control `neg_memRoutedExtK23WithBarrier_nonNatBarrier_not_completes`.

4. **Unbroken All-Launch 2-Iteration Raw-Int32 End-to-End Theorem & Zero-Binder Witnesses:**
   - `deepep_allLaunch_twoIter_rawInt0_chain_completes`: chains ALL 9 concurrent S4 launches
     (`K22 → K23(+1) → K25 → expert → inPlaceK27(+1) → K28 → resetK28GeneralSharedMem →
      k24Int32OptionALaunch(+1, raw .of .int 0) → k24RawPullback (ZERO ctrlNat!) →
      rowMajorSHCachedDispatchLaunch → expert → inPlaceK27(+1) → K28`), stepping `barrier_signal`
     headroom `k + 4 → k + 3 → k + 2 → k + 1 → k` across all four notify launches!
   - Zero-binder concrete witness `deepep_allLaunch_twoIter_twoRank_concrete_witness` (`N = 2, C = 2`,
     `barrier_signal: 0 → 1 → 2 → 3 → 4`) and negative-control witness
     `deepep_k23_k24_k26_rawInt0_controls_witness`.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Dist.Protocol
open VeriTile.Triton (MemCell RegionName)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric (DispatchParams canonicalCellWrites recvSrcIdxAddr rankPrefixAddr recvTopkIdxAddr recvTopkWeightAddr encodeOffset)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
open VeriTile.Bench.TileScaleDeepEPV1.Layout
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract (AfterNotifyCachedDispatchFrame notifyBarrierCounter notifyAgent notifyRoster notifyAgent_injective notifyRoster_nodup notifyRoster_length mem_notifyRoster notifyRank? notifyRank?_notifyAgent notifyRank?_eq_some_iff notifyCellWrites mkGarbageSendHeadState mkNotifyState agent_within_self IsChannelCtrlAddr ctrlAddr startOff endOff headAddr tailAddr)
open VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEnd
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndGeneralK28
open VeriTile.Bench.TileScaleDeepEPV1Combine.MemoryRoutedK23K25
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMemoryRouted
open VeriTile.Bench.TileScaleDeepEPV1Combine.MultiRankGenK22Bridge
open VeriTile.Bench.TileScaleDeepEPV1Combine.K24CtrlNatAndAddrTransport
open VeriTile.Bench.TileScaleDeepEPV1Combine.InPlaceK27AndUnifiedChain

open private mLdCell mStNat mStInt mStCell mWaitGe from bench.tilelang.deepep_v1_combine.MemoryRoutedK23K25
open private eStNat eStInt eStCell eLdCell eWaitNeZero eWaitGe from bench.tilelang.deepep_v1.ParametricDispatchLink

/-! ## Section 1: Interface §5 Item 1(i) — `IntZeroSim` Exact 1-to-1 K26 Run Correspondence -/

/-- State simulation relation `IntZeroSim Z σ₁ σ₂`: `σ₁` and `σ₂` have identical `numRanks` and
`context`, and agree on every cell except possibly on addresses `p ∈ Z` where `σ₁` holds raw
`.of .int 0` and `σ₂` holds `.of .nat 0`. -/
structure IntZeroSim (Z : Addr → Prop) (σ₁ σ₂ : DistState) : Prop where
  numRanks_eq : σ₁.numRanks = σ₂.numRanks
  context_eq : σ₁.context = σ₂.context
  cell_rel : ∀ p, σ₁.cell p = σ₂.cell p ∨ (Z p ∧ σ₁.cell p = .of .int 0 ∧ σ₂.cell p = .of .nat 0)

theorem IntZeroSim.cell_eq_of_not_mem {Z : Addr → Prop} {σ₁ σ₂ : DistState}
    (h : IntZeroSim Z σ₁ σ₂) {p : Addr} (hp : ¬ Z p) : σ₁.cell p = σ₂.cell p := by
  rcases h.cell_rel p with heq | ⟨hz, _, _⟩
  · exact heq
  · exact absurd hz hp

theorem IntZeroSim.putCell {Z : Addr → Prop} {σ₁ σ₂ : DistState}
    (h : IntZeroSim Z σ₁ σ₂) (p : Addr) (v : MemCell) :
    IntZeroSim Z (σ₁.putCell p v) (σ₂.putCell p v) where
  numRanks_eq := h.numRanks_eq
  context_eq := h.context_eq
  cell_rel q := by
    by_cases hq : q = p
    · subst hq; left; simp [DistState.putCell]
    · simp only [DistState.putCell, Function.update_of_ne hq]; exact h.cell_rel q

/-- Key wait equivalence under `IntZeroSim`: whenever a wait threshold blocks `0` (`¬ cmp.holds 0 n`),
`σ₁` (raw `.of .int 0`) and `σ₂` (`.of .nat 0`) have **identical** word-wait enablement and read
value `old`, AND whenever the wait IS enabled, `σ₁.cell p = σ₂.cell p` is forced! -/
theorem IntZeroSim.wait_word_iff {Z : Addr → Prop} {σ₁ σ₂ : DistState}
    (h : IntZeroSim Z σ₁ σ₂) {p : Addr} {cmp : Cmp} {n : Nat}
    (hZero : ¬ cmp.holds 0 n) (old : Nat) :
    ((σ₁.cell p).readAs .nat = some old ∧ cmp.holds old n) ↔
    ((σ₂.cell p).readAs .nat = some old ∧ cmp.holds old n) := by
  rcases h.cell_rel p with heq | ⟨_, h1, h2⟩
  · rw [heq]
  · constructor
    · rintro ⟨hr1, _⟩; rw [h1] at hr1; simp [MemCell.readAs, MemCell.of] at hr1
    · rintro ⟨hr2, hcmp⟩
      rw [h2] at hr2
      have h0 : old = 0 := Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using hr2.symm)
      subst h0
      exact absurd hcmp hZero

theorem IntZeroSim.cell_eq_of_wait_enabled {Z : Addr → Prop} {σ₁ σ₂ : DistState}
    (h : IntZeroSim Z σ₁ σ₂) {p : Addr} {cmp : Cmp} {n old : Nat}
    (hZero : ¬ cmp.holds 0 n)
    (hEn : ((σ₁.cell p).readAs .nat = some old ∧ cmp.holds old n) ∨
           ((σ₂.cell p).readAs .nat = some old ∧ cmp.holds old n)) :
    σ₁.cell p = σ₂.cell p := by
  rcases h.cell_rel p with heq | ⟨_, h1, h2⟩
  · exact heq
  · rcases hEn with ⟨hr1, _⟩ | ⟨hr2, hcmp⟩
    · rw [h1] at hr1; simp [MemCell.readAs, MemCell.of] at hr1
    · rw [h2] at hr2
      have h0 : old = 0 := Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using hr2.symm)
      subst h0
      exact absurd hcmp hZero

/-- Address predicate selecting global addresses in the 4 multi-channel control regions
(`channel_start_offset`, `channel_end_offset`, `channel_head_idx`, `channel_tail_idx`). -/
def IsExtCtrlAddrPred (p : Addr) : Prop := (∃ r, p.space = .global r) ∧ IsExtCtrlRegion p.region

private theorem not_isExtCtrlAddr_chPrefix (s d c : Nat) : ¬ IsExtCtrlAddrPred (chPrefixAddr s d c) := by
  simp [IsExtCtrlAddrPred, IsExtCtrlRegion, chPrefixAddr]

private theorem not_isExtCtrlAddr_isTokenInRank (s t d : Nat) : ¬ IsExtCtrlAddrPred (isTokenInRankAddr s t d) := by
  simp [IsExtCtrlAddrPred, IsExtCtrlRegion, isTokenInRankAddr]

private theorem not_isExtCtrlAddr_rankPrefix (s d : Nat) : ¬ IsExtCtrlAddrPred (rankPrefixAddr s d) := by
  simp [IsExtCtrlAddrPred, IsExtCtrlRegion, rankPrefixAddr]

/-- Well-formedness of a `MemExtPC` cursor ensuring every wait blocks `0` (`¬ cmp.holds 0 n`) and
every `rLdStart`/`rLdEnd` occurs only after `σ₁` and `σ₂` already agree on `chStartOff`/`chEndOff`. -/
private def MemExtSimCursorOk (S : MemExtRingSchema) (σ₁ σ₂ : DistState) (a : Agent)
    (cur : Option (Cursor (MemExtPC S.numTokens))) : Prop :=
  match cur with
  | none => True
  | some (.ready pc) =>
    match a with
    | .group ⟨r, [bx]⟩ g =>
      let ch := bx / 2
      if ch < S.numChannels ∧ r < S.numRanks ∧ g < S.numRanks then
        if bx % 2 = 0 then
          match pc with
          | .sWaitHead _ b => S.ringCap < (b + 1) * S.chunk
          | .rExt _ => False
          | _ => True
        else
          match pc with
          | .rExt (.rLdStart _) => σ₁.cell (chStartOff ch g r) = σ₂.cell (chStartOff ch g r)
          | .rExt (.rLdEnd _ _) => σ₁.cell (chEndOff ch g r) = σ₂.cell (chEndOff ch g r)
          | .rExt (.rWaitTail _ rem b) => b * S.chunk < rem
          | .rExt _ => True
          | _ => False
      else False
    | _ => False
  | some (.waiting h tl k) =>
    tl = [] ∧
    match a with
    | .group ⟨r, [bx]⟩ g =>
      let ch := bx / 2
      if hCh : ch < S.numChannels ∧ r < S.numRanks ∧ g < S.numRanks then
        if bx % 2 = 0 then
          ∃ pc, memExtSenderNext S repairedExtVariant ⟨ch, hCh.1⟩ ⟨r, hCh.2.1⟩ ⟨g, hCh.2.2⟩ a pc = .emitGroup h [] k ∧
            (∀ routed b, pc = .sWaitHead routed b → S.ringCap < (b + 1) * S.chunk)
        else
          ∃ rpc, mapNextExt (extRecvNext S.toExtRingSchema repairedExtVariant ⟨ch, hCh.1⟩ ⟨g, hCh.2.2⟩ ⟨r, hCh.2.1⟩ a rpc) =
              .emitGroup h [] k ∧
            (∀ rOff, rpc = .rLdStart rOff → σ₁.cell (chStartOff ch g r) = σ₂.cell (chStartOff ch g r)) ∧
            (∀ rOff chSt, rpc = .rLdEnd rOff chSt → σ₁.cell (chEndOff ch g r) = σ₂.cell (chEndOff ch g r)) ∧
            (∀ baseOff rem b, rpc = .rWaitTail baseOff rem b → b * S.chunk < rem)
      else False
    | _ => False

/-- Simulation invariant pairing two executions of `memExtRingLaunch S repairedExtVariant` on
raw `.of .int 0` vs `ctrlNat` `.of .nat 0` control memory. -/
private structure MemExtSimInv (S : MemExtRingSchema) (s₁ s₂ : Config (MemExtPC S.numTokens)) : Prop where
  mem_sim : IntZeroSim IsExtCtrlAddrPred s₁.mem s₂.mem
  pend1 : s₁.pending = []
  pend2 : s₂.pending = []
  hist_eq : s₁.history = s₂.history
  pc_eq : s₁.pc = s₂.pc
  cur_ok : ∀ a, MemExtSimCursorOk S s₁.mem s₂.mem a (s₁.pc a)

private theorem memExtSimCursorOk_putCell (S : MemExtRingSchema) {σ₁ σ₂ : DistState}
    (a : Agent) (cur : Option (Cursor (MemExtPC S.numTokens)))
    (hOk : MemExtSimCursorOk S σ₁ σ₂ a cur) (p : Addr) (v : MemCell) :
    MemExtSimCursorOk S (σ₁.putCell p v) (σ₂.putCell p v) a cur := by
  have hCell : ∀ q, σ₁.cell q = σ₂.cell q → (σ₁.putCell p v).cell q = (σ₂.putCell p v).cell q := by
    intro q hq
    by_cases hqp : q = p
    · subst hqp; simp [DistState.putCell]
    · simp [DistState.putCell, hqp, hq]
  cases cur with
  | none => trivial
  | some c =>
    cases c with
    | ready pc =>
      unfold MemExtSimCursorOk at hOk ⊢
      cases a with
      | rank _ | cta _ | thread _ _ _ => exact hOk
      | group ct g =>
        cases ct with | mk r blk =>
        cases blk with
        | nil => exact hOk
        | cons bx rest =>
          cases rest with
          | cons _ _ => exact hOk
          | nil =>
            dsimp only at hOk ⊢
            split_ifs at hOk ⊢
            · exact hOk
            · cases pc with
              | rExt rpc =>
                cases rpc with
                | rLdStart _ | rLdEnd _ _ => exact hCell _ hOk
                | _ => exact hOk
              | _ => exact hOk
    | waiting h tl k =>
      unfold MemExtSimCursorOk at hOk ⊢
      refine ⟨hOk.1, ?_⟩
      have hOk2 := hOk.2
      cases a with
      | rank _ | cta _ | thread _ _ _ => exact hOk2
      | group ct g =>
        cases ct with | mk r blk =>
        cases blk with
        | nil => exact hOk2
        | cons bx rest =>
          cases rest with
          | cons _ _ => exact hOk2
          | nil =>
            dsimp only at hOk2 ⊢
            split_ifs at hOk2 ⊢
            · exact hOk2
            · obtain ⟨rpc, hEq, hS, hE, hT⟩ := hOk2
              exact ⟨rpc, hEq, fun rOff hr => hCell _ (hS rOff hr), fun rOff chSt hr => hCell _ (hE rOff chSt hr), hT⟩

private theorem memExtSimInv_init (S : MemExtRingSchema) {σ₁ σ₂ : DistState}
    (hSim : IntZeroSim IsExtCtrlAddrPred σ₁ σ₂) :
    MemExtSimInv S ((memExtRingLaunch S repairedExtVariant).initial σ₁)
      ((memExtRingLaunch S repairedExtVariant).initial σ₂) where
  mem_sim := hSim
  pend1 := rfl
  pend2 := rfl
  hist_eq := rfl
  pc_eq := rfl
  cur_ok a := by
    simp only [Launch.initial, memExtRingLaunch]
    cases a with
    | rank _ | cta _ | thread _ _ _ => trivial
    | group ct g =>
      cases ct with | mk r blk =>
      cases blk with
      | nil => trivial
      | cons bx rest =>
        cases rest with
        | cons _ _ => trivial
        | nil =>
          dsimp only
          by_cases hB : bx / 2 < S.numChannels ∧ r < S.numRanks ∧ g < S.numRanks
          · rw [if_pos hB]
            by_cases hEv : bx % 2 = 0
            · rw [if_pos hEv]; simp [MemExtSimCursorOk, hB, hEv]; split_ifs <;> trivial
            · rw [if_neg hEv]
              simp only [Option.map_some, MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv, repairedExtVariant]
              split_ifs <;> trivial
          · rw [if_neg hB]; trivial

private theorem chunkEnd_pos {S : ExtRingSchema} {rem b : Nat} (hb : b * S.chunk < rem) :
    0 < S.chunkEnd rem b := by
  unfold ExtRingSchema.chunkEnd
  have hc := S.hChunkPos
  have : 0 < (b + 1) * S.chunk := by nlinarith
  omega

/-- Helper: one `Fire.wait` / `Fire.load` / `Fire.store` step on a singleton emission of
`memExtRingLaunch S repairedExtVariant` transfers 1-to-1 in BOTH directions under `MemExtSimInv`! -/
private theorem memExtSenderEnterChunk_ok (S : MemExtRingSchema) (routed : List (Fin S.numTokens)) (b : Nat) :
    match memExtSenderEnterChunk S repairedExtVariant routed b with
    | .sWaitHead _ b' => S.ringCap < (b' + 1) * S.chunk
    | .rExt _ => False
    | _ => True := by
  unfold memExtSenderEnterChunk
  by_cases h1 : b * S.chunk < routed.length
  · rw [if_pos h1]
    by_cases h2 : S.ringCap < (b + 1) * S.chunk
    · have h2b : (repairedExtVariant.roomWait && decide (S.ringCap < (b + 1) * S.chunk)) = Bool.true := by
        simp only [h2, decide_true, Bool.and_true]; rfl
      rw [if_pos h2b]; exact h2
    · have h2b : (repairedExtVariant.roomWait && decide (S.ringCap < (b + 1) * S.chunk)) = Bool.false := by
        simp [repairedExtVariant, h2]
      rw [if_neg (by simp [h2b])]
      by_cases h3 : 0 < S.numFields <;> simp [h3]
  · rw [if_neg h1]; trivial

private theorem memExtRingLaunch_step_sim (S : MemExtRingSchema)
    (hSlotNotCtrl : ∀ c s d slot fld, ¬ IsExtCtrlAddrPred (S.slotAddr c s d slot fld))
    {s₁ s₂ s₁' : Config (MemExtPC S.numTokens)} {ch : Choice}
    (hInv : MemExtSimInv S s₁ s₂)
    (hStep : step (memExtRingLaunch S repairedExtVariant) s₁ ch s₁') :
    ∃ s₂', step (memExtRingLaunch S repairedExtVariant) s₂ ch s₂' ∧ MemExtSimInv S s₁' s₂' := by
  cases hStep with
  | @segment a pc seg mem atPC hCode hOwner hAccess hSuccess =>
    have hseg : seg = idleSegment a := by rw [hCode]; rfl
    subst hseg
    simp only [idleSegment, Option.some.injEq] at hSuccess
    subst hSuccess
    have atPC2 : s₂.pc a = some (.ready pc) := by rwa [← hInv.pc_eq]
    have hNextEq : ((memExtRingLaunch S repairedExtVariant).program a).next pc s₂.mem =
        ((memExtRingLaunch S repairedExtVariant).program a).next pc s₁.mem := rfl
    have hStep2 : step (memExtRingLaunch S repairedExtVariant) s₂ (.agent a)
        { s₂ with
          history := s₂.history ++ [.segment a ∅ ∅]
          pc := Function.update s₂.pc a (((memExtRingLaunch S repairedExtVariant).program a).next pc s₂.mem).cursor } :=
      step.segment atPC2 rfl rfl (fun p hp => by rw [← hCode] at hp; simp [idleSegment] at hp) rfl
    refine ⟨_, hStep2, ?_⟩
    refine ⟨hInv.mem_sim, hInv.pend1, hInv.pend2, by simp [hInv.hist_eq, idleSegment], by simp [hInv.pc_eq, hNextEq], ?_⟩
    intro b
    by_cases hba : b = a
    · subst hba
      simp only [Function.update_self]
      have hCur := hInv.cur_ok b
      rw [atPC] at hCur
      cases b with
      | rank _ | cta _ | thread _ _ _ => exact False.elim hCur
      | group ct g =>
        cases ct with | mk r blk =>
        cases blk with
        | nil => exact False.elim hCur
        | cons bx rest =>
          cases rest with
          | cons _ _ => exact False.elim hCur
          | nil =>
            dsimp only [MemExtSimCursorOk] at hCur
            split_ifs at hCur with hB hEv
            · simp only [memExtRingLaunch, memExtRingProgram, dif_pos hB.1, if_pos hEv, dif_pos hB.2.1, dif_pos hB.2.2]
              cases hNx : memExtSenderNext S repairedExtVariant ⟨bx / 2, hB.1⟩ ⟨r, hB.2.1⟩ ⟨g, hB.2.2⟩ (.group ⟨r, [bx]⟩ g) pc with
              | finish => simp [Next.cursor, MemExtSimCursorOk]
              | emitGroup h tl k =>
                have htl : tl = [] := by
                  cases pc <;> simp only [memExtSenderNext] at hNx
                  all_goals (try split_ifs at hNx) <;> cases hNx <;> rfl
                subst htl
                simp only [Next.cursor, MemExtSimCursorOk, dif_pos hB, if_pos hEv]
                refine ⟨trivial, pc, hNx, ?_⟩
                intro routed b' hpc; subst hpc; exact hCur
            · cases pc with
              | rExt rpc =>
                simp only [memExtRingLaunch, memExtRingProgram, dif_pos hB.1, if_neg hEv, dif_pos hB.2.1, dif_pos hB.2.2]
                cases hNx : mapNextExt (extRecvNext S.toExtRingSchema repairedExtVariant ⟨bx / 2, hB.1⟩ ⟨g, hB.2.2⟩ ⟨r, hB.2.1⟩ (.group ⟨r, [bx]⟩ g) rpc) with
                | finish => simp [Next.cursor, MemExtSimCursorOk]
                | emitGroup h tl k =>
                  have htl : tl = [] := by
                    cases rpc <;> simp only [extRecvNext, mapNextExt] at hNx
                    all_goals (try split_ifs at hNx) <;> cases hNx <;> rfl
                  subst htl
                  simp only [Next.cursor, MemExtSimCursorOk, dif_pos hB, if_neg hEv]
                  refine ⟨trivial, rpc, hNx,
                    fun rOff hr => by subst hr; exact hCur,
                    fun rOff chSt hr => by subst hr; exact hCur,
                    fun baseOff rem b' hr => by subst hr; exact hCur⟩
              | _ => exact False.elim hCur
    · simp only [Function.update_of_ne hba]; exact hInv.cur_ok b
  | @fire a h tl k final values atPC hOwned hFG =>
    have hCur := hInv.cur_ok a
    rw [atPC] at hCur
    obtain ⟨rfl, hWait⟩ := hCur
    cases hFG with
    | cons hAcc hAvail hOrd hFire hRest =>
      cases hRest with
      | nil =>
        have atPC2 : s₂.pc a = some (.waiting h [] k) := by rwa [← hInv.pc_eq]
        have hNoPend2 : ∀ kk p m, (kk, p, m) ∈ h.event.accesses → ¬ InFlight s₂.toMachine.trace p := by
          intro kk p m hkm
          have h1 := hAvail kk p m hkm
          simpa [InFlight, Machine.trace, hInv.hist_eq] using h1
        have hNoOrd2 : ¬ PendingFence s₂.toMachine h := by
          simp [PendingFence, PendingArrival, hInv.pend2]
        -- Helper to conclude once we construct the matching `Fire` step in `s₂` with the same return value `v`
        -- and `IntZeroSim` + `MemExtSimCursorOk` for the updated state.
        have hFinish : ∀ {mem₁' mem₂ : DistState} {v₁ v : Option MemCell}
            (hFire2 : Fire (memExtRingLaunch S repairedExtVariant) s₂.toMachine h mem₂ [] v)
            (hvEq : v = v₁)
            (hMemSim' : IntZeroSim IsExtCtrlAddrPred mem₁' mem₂)
            (hCurOther : ∀ b, b ≠ a → MemExtSimCursorOk S mem₁' mem₂ b (s₁.pc b))
            (hCurNext : MemExtSimCursorOk S mem₁' mem₂ a (some (.ready (k [v₁])))),
            ∃ s₂', step (memExtRingLaunch S repairedExtVariant) s₂ (.agent a) s₂' ∧
              MemExtSimInv S
                { mem := mem₁', pending := s₁.pending, history := s₁.history ++ [.issued a h],
                  pc := Function.update s₁.pc a (some (.ready (k [v₁]))) } s₂' := by
          intro mem₁' mem₂ v₁ v hFire2 hvEq hMemSim' hCurOther hCurNext
          subst hvEq
          have hFG2 : FireGroup (memExtRingLaunch S repairedExtVariant) a s₂.toMachine [h]
              ⟨mem₂, s₂.history ++ [.issued a h], []⟩ [v] :=
            FireGroup.cons hAcc hNoPend2 hNoOrd2 hFire2 (FireGroup.nil _)
          have hStep2 := step.fire atPC2 hOwned hFG2
          refine ⟨_, hStep2, hMemSim', hInv.pend1, rfl, by simp [hInv.hist_eq], by simp [hInv.pc_eq], ?_⟩
          intro b
          by_cases hba : b = a
          · subst hba; simpa [Function.update_self] using hCurNext
          · simpa [Function.update_of_ne hba] using hCurOther b hba
        -- Case split on agent `a` (`sender` vs `receiver`) and PC!
        cases a with
        | rank _ | cta _ | thread _ _ _ => exact False.elim hWait
        | group ct g =>
          cases ct with | mk r blk =>
          cases blk with
          | nil => exact False.elim hWait
          | cons bx rest =>
            cases rest with
            | cons _ _ => exact False.elim hWait
            | nil =>
              dsimp only at hWait
              split_ifs at hWait with hB hEv
              · -- Sender fire
                obtain ⟨pc, hNx, hSW⟩ := hWait
                cases pc with
                | sLdChStart =>
                  simp only [memExtSenderNext] at hNx; cases hNx
                  cases hFire with
                  | load =>
                    have hEqCell : s₁.mem.cell (chPrefixAddr r g (bx / 2 - 1)) = s₂.mem.cell (chPrefixAddr r g (bx / 2 - 1)) :=
                      hInv.mem_sim.cell_eq_of_not_mem (not_isExtCtrlAddr_chPrefix _ _ _)
                    exact hFinish (hInv.pend2 ▸ Fire.load _ _ _) (congrArg some hEqCell.symm) hInv.mem_sim
                      (fun b _ => hInv.cur_ok b)
                      (by simp [MemExtSimCursorOk, hB, hEv])
                | sStStartOff chStart =>
                  simp only [memExtSenderNext] at hNx; cases hNx
                  cases hFire with
                  | store =>
                    exact hFinish (hInv.pend2 ▸ Fire.store _ _ _ _) rfl
                      (hInv.mem_sim.putCell _ _)
                      (fun b _ => memExtSimCursorOk_putCell S b _ (hInv.cur_ok b) _ _)
                      (by simp [MemExtSimCursorOk, hB, hEv])
                | sLdChEnd chStart =>
                  simp only [memExtSenderNext] at hNx; cases hNx
                  cases hFire with
                  | load =>
                    have hEqCell : s₁.mem.cell (chPrefixAddr r g (bx / 2)) = s₂.mem.cell (chPrefixAddr r g (bx / 2)) :=
                      hInv.mem_sim.cell_eq_of_not_mem (not_isExtCtrlAddr_chPrefix _ _ _)
                    exact hFinish (hInv.pend2 ▸ Fire.load _ _ _) (congrArg some hEqCell.symm) hInv.mem_sim
                      (fun b _ => hInv.cur_ok b)
                      (by simp [MemExtSimCursorOk, hB, hEv])
                | sStEndOff chStart chEnd =>
                  simp only [memExtSenderNext] at hNx; cases hNx
                  cases hFire with
                  | store =>
                    exact hFinish (hInv.pend2 ▸ Fire.store _ _ _ _) rfl
                      (hInv.mem_sim.putCell _ _)
                      (fun b _ => memExtSimCursorOk_putCell S b _ (hInv.cur_ok b) _ _)
                      (by
                        simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]
                        split_ifs
                        · trivial
                        · unfold memExtSenderEnterChunk; split_ifs with h1 h2 <;> simp_all)
                | sScanTok idx routed =>
                  simp only [memExtSenderNext] at hNx
                  split_ifs at hNx with hIdx
                  cases hNx
                  cases hFire with
                  | load =>
                    have hEqCell : s₁.mem.cell (isTokenInRankAddr r ((S.chSliceTokens ⟨bx / 2, hB.1⟩)[idx]'hIdx).val g) =
                        s₂.mem.cell (isTokenInRankAddr r ((S.chSliceTokens ⟨bx / 2, hB.1⟩)[idx]'hIdx).val g) :=
                      hInv.mem_sim.cell_eq_of_not_mem (not_isExtCtrlAddr_isTokenInRank _ _ _)
                    exact hFinish (hInv.pend2 ▸ Fire.load _ _ _) (congrArg some hEqCell.symm) hInv.mem_sim
                      (fun b _ => hInv.cur_ok b)
                      (by simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]; split_ifs <;> trivial)
                | sSendHead idx routed shVal =>
                  simp only [memExtSenderNext] at hNx
                  split_ifs at hNx with hIdx <;> (
                    cases hNx
                    cases hFire with
                    | store =>
                      exact hFinish (hInv.pend2 ▸ Fire.store _ _ _ _) rfl
                        (hInv.mem_sim.putCell _ _)
                        (fun b _ => memExtSimCursorOk_putCell S b _ (hInv.cur_ok b) _ _)
                        (by
                          simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]
                          try exact memExtSenderEnterChunk_ok S routed 0))
                | sWaitHead routed b =>
                  simp only [memExtSenderNext] at hNx; cases hNx
                  have hCapLt : S.ringCap < (b + 1) * S.chunk := hSW routed b rfl
                  have hZero : ¬ Cmp.ge.holds 0 ((b + 1) * S.chunk - S.ringCap) := by simp [Cmp.holds]; omega
                  cases hFire with
                  | wait _ _ _ _ _ old hRead hEn =>
                    have hRead2 := (hInv.mem_sim.wait_word_iff hZero old).mp ⟨hRead, hEn⟩
                    exact hFinish (hInv.pend2 ▸ Fire.wait _ (.word (chHeadAddr (bx / 2) r g)) _ _ _ old
                        (by simpa [Machine.count?] using hRead2.1) hRead2.2) rfl hInv.mem_sim
                      (fun b' _ => hInv.cur_ok b')
                      (by simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]; split_ifs <;> trivial)
                | sWriteField routed b k' f =>
                  simp only [memExtSenderNext] at hNx
                  split_ifs at hNx with hf hk <;> (
                    cases hNx
                    cases hFire with
                    | store =>
                      exact hFinish (hInv.pend2 ▸ Fire.store _ _ _ _) rfl
                        (hInv.mem_sim.putCell _ _)
                        (fun b' _ => memExtSimCursorOk_putCell S b' _ (hInv.cur_ok b') _ _)
                        (by simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]; try trivial))
                | sTail routed b =>
                  simp only [memExtSenderNext, repairedExtVariant] at hNx; cases hNx
                  cases hFire with
                  | store =>
                    exact hFinish (hInv.pend2 ▸ Fire.store _ _ _ _) rfl
                      (hInv.mem_sim.putCell _ _)
                      (fun b' _ => memExtSimCursorOk_putCell S b' _ (hInv.cur_ok b') _ _)
                      (by
                        simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]
                        exact memExtSenderEnterChunk_ok S routed (b + 1))
                | rExt _ | done => simp [memExtSenderNext] at hNx
              · -- Receiver fire
                obtain ⟨rpc, hNx, hStartEq, hEndEq, hTailLt⟩ := hWait
                cases rpc with
                | rLdRankPrefix =>
                  simp only [extRecvNext, mapNextExt] at hNx; cases hNx
                  cases hFire with
                  | load =>
                    have hEqCell : s₁.mem.cell (rankPrefixAddr (g - 1) r) = s₂.mem.cell (rankPrefixAddr (g - 1) r) :=
                      hInv.mem_sim.cell_eq_of_not_mem (not_isExtCtrlAddr_rankPrefix _ _)
                    exact hFinish (hInv.pend2 ▸ Fire.load _ _ _) (congrArg some hEqCell.symm) hInv.mem_sim
                      (fun b _ => hInv.cur_ok b)
                      (by simp [MemExtSimCursorOk, hB, hEv, repairedExtVariant]; split_ifs <;> trivial)
                | rWaitStart rOff =>
                  simp only [extRecvNext, mapNextExt] at hNx; cases hNx
                  have hZero : ¬ Cmp.ne.holds 0 0 := by simp [Cmp.holds]
                  cases hFire with
                  | wait _ _ _ _ _ old hRead hEn =>
                    have hRead2 := (hInv.mem_sim.wait_word_iff hZero old).mp ⟨hRead, hEn⟩
                    have hCellEq := hInv.mem_sim.cell_eq_of_wait_enabled hZero (Or.inl ⟨hRead, hEn⟩)
                    exact hFinish (hInv.pend2 ▸ Fire.wait _ _ _ _ _ old (by simpa [Machine.count?] using hRead2.1) hRead2.2) rfl hInv.mem_sim
                      (fun b _ => hInv.cur_ok b)
                      (by simp [MemExtSimCursorOk, hB, hEv, hCellEq])
                | rLdStart rOff =>
                  simp only [extRecvNext, mapNextExt] at hNx; cases hNx
                  cases hFire with
                  | load =>
                    have hEqCell := hStartEq rOff rfl
                    exact hFinish (hInv.pend2 ▸ Fire.load _ _ _) (congrArg some hEqCell.symm) hInv.mem_sim
                      (fun b _ => hInv.cur_ok b)
                      (by simp [MemExtSimCursorOk, hB, hEv])
                | rStRecvChOff rOff chSt =>
                  simp only [extRecvNext, mapNextExt] at hNx; cases hNx
                  cases hFire with
                  | store =>
                    exact hFinish (hInv.pend2 ▸ Fire.store _ _ _ _) rfl
                      (hInv.mem_sim.putCell _ _)
                      (fun b _ => memExtSimCursorOk_putCell S b _ (hInv.cur_ok b) _ _)
                      (by simp [MemExtSimCursorOk, hB, hEv, repairedExtVariant]; split_ifs <;> trivial)
                | rWaitEnd rOff chSt =>
                  simp only [extRecvNext, mapNextExt] at hNx; cases hNx
                  have hZero : ¬ Cmp.ne.holds 0 0 := by simp [Cmp.holds]
                  cases hFire with
                  | wait _ _ _ _ _ old hRead hEn =>
                    have hRead2 := (hInv.mem_sim.wait_word_iff hZero old).mp ⟨hRead, hEn⟩
                    have hCellEq := hInv.mem_sim.cell_eq_of_wait_enabled hZero (Or.inl ⟨hRead, hEn⟩)
                    exact hFinish (hInv.pend2 ▸ Fire.wait _ _ _ _ _ old (by simpa [Machine.count?] using hRead2.1) hRead2.2) rfl hInv.mem_sim
                      (fun b _ => hInv.cur_ok b)
                      (by simp [MemExtSimCursorOk, hB, hEv, hCellEq])
                | rLdEnd rOff chSt =>
                  simp only [extRecvNext, mapNextExt] at hNx; cases hNx
                  cases hFire with
                  | load =>
                    have hEqCell := hEndEq rOff chSt rfl
                    exact hFinish (hInv.pend2 ▸ Fire.load _ _ _) (congrArg some hEqCell.symm) hInv.mem_sim
                      (fun b _ => hInv.cur_ok b)
                      (by
                        simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]
                        split_ifs with hrem <;> first | trivial | (dsimp only; omega))
                | rWaitTail baseOff rem b =>
                  simp only [extRecvNext, mapNextExt] at hNx; cases hNx
                  have hbLt : b * S.chunk < rem := hTailLt baseOff rem b rfl
                  have hPos : 0 < S.toExtRingSchema.chunkEnd rem b := chunkEnd_pos hbLt
                  have hZero : ¬ Cmp.ge.holds 0 (S.toExtRingSchema.chunkEnd rem b) := by simp [Cmp.holds]; omega
                  cases hFire with
                  | wait _ _ _ _ _ old hRead hEn =>
                    have hRead2 := (hInv.mem_sim.wait_word_iff hZero old).mp ⟨hRead, hEn⟩
                    exact hFinish (hInv.pend2 ▸ Fire.wait _ _ _ _ _ old (by simpa [Machine.count?] using hRead2.1) hRead2.2) rfl hInv.mem_sim
                      (fun b' _ => hInv.cur_ok b')
                      (by simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]; split_ifs <;> trivial)
                | rLdField baseOff rem b k' f =>
                  simp only [extRecvNext, mapNextExt] at hNx
                  split_ifs at hNx with hf
                  cases hNx
                  cases hFire with
                  | load =>
                    have hEqCell := hInv.mem_sim.cell_eq_of_not_mem (hSlotNotCtrl (bx / 2) g r (k' % S.ringCap) ⟨f, hf⟩)
                    exact hFinish (hInv.pend2 ▸ Fire.load _ _ _) (congrArg some hEqCell.symm) hInv.mem_sim
                      (fun b' _ => hInv.cur_ok b')
                      (by simp [MemExtSimCursorOk, hB, hEv])
                | rStOut baseOff rem b k' f val =>
                  simp only [extRecvNext, mapNextExt] at hNx
                  split_ifs at hNx with hf <;> (
                    cases hNx
                    cases hFire with
                    | store =>
                      exact hFinish (hInv.pend2 ▸ Fire.store _ _ _ _) rfl
                        (hInv.mem_sim.putCell _ _)
                        (fun b' _ => memExtSimCursorOk_putCell S b' _ (hInv.cur_ok b') _ _)
                        (by simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]))
                | rStHead baseOff rem b =>
                  simp only [extRecvNext, mapNextExt] at hNx; cases hNx
                  cases hFire with
                  | store =>
                    exact hFinish (hInv.pend2 ▸ Fire.store _ _ _ _) rfl
                      (hInv.mem_sim.putCell _ _)
                      (fun b' _ => memExtSimCursorOk_putCell S b' _ (hInv.cur_ok b') _ _)
                      (by
                        simp only [MemExtSimCursorOk, hB, and_self, ↓reduceIte, hEv]
                        split_ifs with hlt
                        · exact hlt
                        · trivial)
                | sStartOff | sEndOff | sSendHead _ | sWaitHead _ | sWriteField _ _ _ | sTail _ | done =>
                  simp [extRecvNext, mapNextExt] at hNx
  | @deliver pre post o b old hPend =>
    rw [hInv.pend1] at hPend
    cases pre with | nil => cases hPend | cons _ _ => cases hPend

/-- Reverse single-step simulation: a step on `s₂` (`.of .nat 0` control memory) transfers 1-to-1
back to a step on `s₁` (raw `.of .int 0` control memory) under the exact same `MemExtSimInv`! -/
private theorem memExtRingLaunch_step_sim_bwd (S : MemExtRingSchema)
    (hSlotNotCtrl : ∀ c s d slot fld, ¬ IsExtCtrlAddrPred (S.slotAddr c s d slot fld))
    {s₁ s₂ s₂' : Config (MemExtPC S.numTokens)} {ch : Choice}
    (hInv : MemExtSimInv S s₁ s₂)
    (hStep : step (memExtRingLaunch S repairedExtVariant) s₂ ch s₂') :
    ∃ s₁', step (memExtRingLaunch S repairedExtVariant) s₁ ch s₁' ∧ MemExtSimInv S s₁' s₂' := by
  cases hStep with
  | @segment a pc seg mem atPC hCode hOwner hAccess hSuccess =>
    have hseg : seg = idleSegment a := by rw [hCode]; rfl
    subst hseg
    simp only [idleSegment, Option.some.injEq] at hSuccess
    subst hSuccess
    have atPC1 : s₁.pc a = some (.ready pc) := by rwa [hInv.pc_eq]
    have hNextEq : ((memExtRingLaunch S repairedExtVariant).program a).next pc s₁.mem =
        ((memExtRingLaunch S repairedExtVariant).program a).next pc s₂.mem := rfl
    have hStep1 : step (memExtRingLaunch S repairedExtVariant) s₁ (.agent a)
        { s₁ with
          history := s₁.history ++ [.segment a ∅ ∅]
          pc := Function.update s₁.pc a (((memExtRingLaunch S repairedExtVariant).program a).next pc s₁.mem).cursor } :=
      step.segment atPC1 rfl rfl (fun p hp => by rw [← hCode] at hp; simp [idleSegment] at hp) rfl
    obtain ⟨s₂'', hStep2', hInv'⟩ := memExtRingLaunch_step_sim S hSlotNotCtrl hInv hStep1
    have hEq2 : s₂'' = { s₂ with
        mem := s₂.mem
        history := s₂.history ++ [.segment a ∅ ∅]
        pc := Function.update s₂.pc a (((memExtRingLaunch S repairedExtVariant).program a).next pc s₂.mem).cursor } := by
      cases hStep2' with
      | @segment a' pc' seg' mem' atPC2' hCode2' _ _ hSucc2' =>
        rw [atPC] at atPC2'; cases atPC2'
        have : seg' = idleSegment a := by rw [hCode2']; rfl
        subst this; simp [idleSegment] at hSucc2'; subst hSucc2'; rfl
      | fire atPC2' => rw [atPC] at atPC2'; cases atPC2'
    rw [hEq2] at hInv'
    exact ⟨_, hStep1, hInv'⟩
  | @fire a h tl k final values atPC hOwned hFG =>
    have atPC1 : s₁.pc a = some (.waiting h tl k) := by rwa [hInv.pc_eq]
    have hCur := hInv.cur_ok a
    rw [atPC1] at hCur
    obtain ⟨rfl, hWait⟩ := hCur
    cases hFG with
    | cons hAcc hAvail hOrd hFire hRest =>
      cases hRest with
      | nil =>
        have hNoPend1 : ∀ kk p m, (kk, p, m) ∈ h.event.accesses → ¬ InFlight s₁.toMachine.trace p := by
          intro kk p m hkm
          have h2 := hAvail kk p m hkm
          simpa [InFlight, Machine.trace, hInv.hist_eq] using h2
        have hNoOrd1 : ¬ PendingFence s₁.toMachine h := by
          simp [PendingFence, PendingArrival, hInv.pend1]
        -- Construct the matching Fire in `s₁`, then immediately run `memExtRingLaunch_step_sim` forward
        -- and use determinism of the single event on `s₂` to match `s₂'`!
        have hLiftFire : ∀ {mem₁ mem₂ : DistState} {v₁ v₂ : Option MemCell}
            (hFire1 : Fire (memExtRingLaunch S repairedExtVariant) s₁.toMachine h mem₁ [] v₁)
            (hDet : ∀ {mem₂' pend₂' v₂'}, Fire (memExtRingLaunch S repairedExtVariant) s₂.toMachine h mem₂' pend₂' v₂' →
              mem₂' = mem₂ ∧ pend₂' = s₂.pending ∧ v₂' = v₂),
            ∃ s₁', step (memExtRingLaunch S repairedExtVariant) s₁ (.agent a) s₁' ∧
              MemExtSimInv S s₁'
                { mem := mem₂, pending := s₂.pending, history := s₂.history ++ [.issued a h],
                  pc := Function.update s₂.pc a (some (.ready (k [v₂]))) } := by
          intro mem₁ mem₂ v₁ v₂ hFire1 hDet
          have hFG1 : FireGroup (memExtRingLaunch S repairedExtVariant) a s₁.toMachine [h]
              ⟨mem₁, s₁.history ++ [.issued a h], []⟩ [v₁] :=
            FireGroup.cons hAcc hNoPend1 hNoOrd1 hFire1 (FireGroup.nil _)
          have hStep1 := step.fire atPC1 hOwned hFG1
          obtain ⟨s₂'', hStep2', hInv'⟩ := memExtRingLaunch_step_sim S hSlotNotCtrl hInv hStep1
          have hEq2 : s₂'' = {
              mem := mem₂
              pending := s₂.pending
              history := s₂.history ++ [.issued a h]
              pc := Function.update s₂.pc a (some (.ready (k [v₂]))) } := by
            cases hStep2' with
            | segment atPC2' => rw [atPC] at atPC2'; cases atPC2'
            | fire atPC2' _ hFG2' =>
              rw [atPC] at atPC2'; cases atPC2'
              cases hFG2' with
              | cons _ _ _ hF2' hR2' =>
                cases hR2' with
                | nil =>
                  obtain ⟨hm, hp2, hv⟩ := hDet hF2'
                  subst hm; subst hp2; subst hv; rfl
          rw [hEq2] at hInv'
          exact ⟨_, hStep1, hInv'⟩
        cases hFire with
        | load =>
          exact hLiftFire (hInv.pend1 ▸ Fire.load _ _ _) (fun hF => by cases hF; exact ⟨rfl, rfl, rfl⟩)
        | store =>
          exact hLiftFire (hInv.pend1 ▸ Fire.store _ _ _ _) (fun hF => by cases hF; exact ⟨rfl, rfl, rfl⟩)
        | wait _ c cmp n m old hRead hEn =>
          -- Extract `c = .word p` and `¬ cmp.holds 0 n` from `hWait`!
          have hWaitProps : ∃ p, c = .word p ∧ ¬ cmp.holds 0 n := by
            cases a with
            | rank _ | cta _ | thread _ _ _ => exact False.elim hWait
            | group ct g =>
              cases ct with | mk r blk =>
              cases blk with
              | nil => exact False.elim hWait
              | cons bx rest =>
                cases rest with
                | cons _ _ => exact False.elim hWait
                | nil =>
                  dsimp only at hWait
                  split_ifs at hWait with hB hEv
                  · obtain ⟨pc, hNx, hSW⟩ := hWait
                    cases pc <;> simp only [memExtSenderNext] at hNx
                    all_goals (try split_ifs at hNx) <;> cases hNx
                    all_goals try simp at *
                    all_goals (try simp [Cmp.holds]; try omega)
                  · obtain ⟨rpc, hNx, _, _, hTailLt⟩ := hWait
                    cases rpc <;> simp only [extRecvNext, mapNextExt] at hNx
                    all_goals (try split_ifs at hNx) <;> cases hNx
                    all_goals try simp at *
                    all_goals try simp [Cmp.holds]
                    all_goals (try have := chunkEnd_pos hTailLt; try omega)
          obtain ⟨p, rfl, hZero⟩ := hWaitProps
          have hRead1 := (hInv.mem_sim.wait_word_iff hZero old).mpr ⟨hRead, hEn⟩
          exact hLiftFire (hInv.pend1 ▸ Fire.wait _ (.word p) cmp n m old (by simpa [Machine.count?] using hRead1.1) hRead1.2)
            (fun hF => by
              cases hF with
              | wait _ _ _ _ _ old' hR' _ =>
                have : old' = old := Option.some.inj (hR'.symm.trans hRead)
                subst this; exact ⟨rfl, rfl, rfl⟩)
        | update | fence | bump | discardAdd | initiate =>
          -- Impossible: `memExtRingLaunch` never emits these events!
          cases a with
          | rank _ | cta _ | thread _ _ _ => exact False.elim hWait
          | group ct g =>
            cases ct with | mk r blk =>
            cases blk with
            | nil => exact False.elim hWait
            | cons bx rest =>
              cases rest with
              | cons _ _ => exact False.elim hWait
              | nil =>
                dsimp only at hWait
                split_ifs at hWait with hB hEv
                · obtain ⟨pc, hNx, _⟩ := hWait
                  cases pc <;> simp only [memExtSenderNext] at hNx
                  all_goals (try split_ifs at hNx) <;> cases hNx
                · obtain ⟨rpc, hNx, _⟩ := hWait
                  cases rpc <;> simp only [extRecvNext, mapNextExt] at hNx
                  all_goals (try split_ifs at hNx) <;> cases hNx
  | @deliver pre post o b old hPend =>
    rw [hInv.pend2] at hPend
    cases pre with | nil => cases hPend | cons _ _ => cases hPend

/-- Forward multi-step `IntZeroSim` run simulation for `memExtRingLaunch S repairedExtVariant`. -/
theorem memExtRingLaunch_intZeroSim_run_fwd (S : MemExtRingSchema)
    (hSlotNotCtrl : ∀ c s d slot fld, ¬ IsExtCtrlAddrPred (S.slotAddr c s d slot fld))
    {σ₁ σ₂ : DistState} (hSim : IntZeroSim IsExtCtrlAddrPred σ₁ σ₂)
    {sched : Schedule} {f₁ : Config (MemExtPC S.numTokens)}
    (hRun : Run (memExtRingLaunch S repairedExtVariant) ((memExtRingLaunch S repairedExtVariant).initial σ₁) sched f₁) :
    ∃ f₂, Run (memExtRingLaunch S repairedExtVariant) ((memExtRingLaunch S repairedExtVariant).initial σ₂) sched f₂ ∧
      IntZeroSim IsExtCtrlAddrPred f₁.mem f₂.mem ∧
      f₁.history = f₂.history ∧ f₁.pc = f₂.pc ∧ f₁.pending = [] ∧ f₂.pending = [] := by
  have hGo : ∀ {s₁ s₂ f₁' : Config (MemExtPC S.numTokens)} {sc : Schedule},
      MemExtSimInv S s₁ s₂ →
      Run (memExtRingLaunch S repairedExtVariant) s₁ sc f₁' →
      ∃ f₂', Run (memExtRingLaunch S repairedExtVariant) s₂ sc f₂' ∧ MemExtSimInv S f₁' f₂' := by
    intro s₁ s₂ f₁' sc hI hR
    induction hR generalizing s₂ with
    | nil => exact ⟨s₂, Run.nil _, hI⟩
    | cons hSt _ ih =>
      obtain ⟨s₂', hSt2, hI'⟩ := memExtRingLaunch_step_sim S hSlotNotCtrl hI hSt
      obtain ⟨f₂', hR2, hIf⟩ := ih hI'
      exact ⟨f₂', Run.cons hSt2 hR2, hIf⟩
  obtain ⟨f₂, hR2, hIf⟩ := hGo (memExtSimInv_init S hSim) hRun
  exact ⟨f₂, hR2, hIf.mem_sim, hIf.hist_eq, hIf.pc_eq, hIf.pend1, hIf.pend2⟩

/-- Backward multi-step `IntZeroSim` run simulation for `memExtRingLaunch S repairedExtVariant`. -/
theorem memExtRingLaunch_intZeroSim_run_bwd (S : MemExtRingSchema)
    (hSlotNotCtrl : ∀ c s d slot fld, ¬ IsExtCtrlAddrPred (S.slotAddr c s d slot fld))
    {σ₁ σ₂ : DistState} (hSim : IntZeroSim IsExtCtrlAddrPred σ₁ σ₂)
    {sched : Schedule} {f₂ : Config (MemExtPC S.numTokens)}
    (hRun : Run (memExtRingLaunch S repairedExtVariant) ((memExtRingLaunch S repairedExtVariant).initial σ₂) sched f₂) :
    ∃ f₁, Run (memExtRingLaunch S repairedExtVariant) ((memExtRingLaunch S repairedExtVariant).initial σ₁) sched f₁ ∧
      IntZeroSim IsExtCtrlAddrPred f₁.mem f₂.mem ∧
      f₁.history = f₂.history ∧ f₁.pc = f₂.pc ∧ f₁.pending = [] ∧ f₂.pending = [] := by
  have hGo : ∀ {s₁ s₂ f₂' : Config (MemExtPC S.numTokens)} {sc : Schedule},
      MemExtSimInv S s₁ s₂ →
      Run (memExtRingLaunch S repairedExtVariant) s₂ sc f₂' →
      ∃ f₁', Run (memExtRingLaunch S repairedExtVariant) s₁ sc f₁' ∧ MemExtSimInv S f₁' f₂' := by
    intro s₁ s₂ f₂' sc hI hR
    induction hR generalizing s₁ with
    | nil => exact ⟨s₁, Run.nil _, hI⟩
    | cons hSt _ ih =>
      obtain ⟨s₁', hSt1, hI'⟩ := memExtRingLaunch_step_sim_bwd S hSlotNotCtrl hI hSt
      obtain ⟨f₁', hR1, hIf⟩ := ih hI'
      exact ⟨f₁', Run.cons hSt1 hR1, hIf⟩
  obtain ⟨f₁, hR1, hIf⟩ := hGo (memExtSimInv_init S hSim) hRun
  exact ⟨f₁, hR1, hIf.mem_sim, hIf.hist_eq, hIf.pc_eq, hIf.pend1, hIf.pend2⟩

/-- Pure address pullback along `deepepUnifiedAddrMap N C` with **ZERO `ctrlNat` conversion**:
raw `.of .int 0` written by K24 option (a) stays `.of .int 0` on all 4 channel control regions! -/
def k24RawPullback (N C : Nat) (m : DistState) : DistState :=
  transportStateUnderMap (deepepUnifiedAddrMap N C) m

private theorem memExtK26Schema_slot_not_ctrl (E : ExtendedDispatchParams) (c s d slot : Nat)
    (fld : Fin (memExtK26Schema E).numFields) :
    ¬ IsExtCtrlAddrPred ((memExtK26Schema E).slotAddr c s d slot fld) := by
  unfold IsExtCtrlAddrPred IsExtCtrlRegion memExtK26Schema extK26Schema extK26SlotAddr
  dsimp only
  split_ifs <;> simp [chSlotXAddr, chSlotSrcIdxAddr]

/-- In-bounds multi-channel control address predicate (H-layout): `p` is one of the `4 * C * N^2`
multi-channel control words (`chStartOff`, `chEndOff`, `chHeadAddr`, `chTailAddr`). -/
def IsInBoundsExtCtrlAddr (C N : Nat) (p : Addr) : Prop :=
  ∃ (c : Fin C) (s d : Fin N) (slot : Fin 4), p = k24ExtCtrlAddr s.val d.val c.val slot

/-- Exact in-bounds `ctrlNat` projection on H-layout state `σ`: applies `k24NatOfIntCell` ONLY on
in-bounds multi-channel control words `IsInBoundsExtCtrlAddr C N p` and leaves every other cell
(including non-control regions and out-of-bounds addresses) untouched. -/
noncomputable def k24InBoundsCtrlNat (N C : Nat) (σ : DistState) : DistState :=
  letI := Classical.propDecidable
  { σ with cell := fun p => if IsInBoundsExtCtrlAddr C N p then k24NatOfIntCell (σ.cell p) else σ.cell p }

private theorem k24NatOfIntCell_eq_zero_cases {c : MemCell}
    (h : k24NatOfIntCell c = .of .nat 0) : c = .of .nat 0 ∨ c = .of .int 0 := by
  cases c with
  | mk ty v =>
    cases ty with
    | nat =>
      left
      simpa [k24NatOfIntCell] using h
    | int =>
      right
      dsimp only [k24NatOfIntCell] at h
      split_ifs at h with hge
      · have hnat : Int.toNat v = 0 :=
          Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using congrArg (fun x => x.readAs .nat) h)
        have hv0 : v = (0 : Int) := by
          have : (Int.toNat v : Int) = 0 := by omega
          rw [Int.toNat_of_nonneg hge] at this
          exact this
        subst hv0; rfl
      · have htag := congrArg Sigma.fst h; simp [MemCell.of] at htag
    | _ =>
      have htag := congrArg Sigma.fst h; simp [k24NatOfIntCell, MemCell.of] at htag

/-- Helper: `k24RawPullback` (ZERO `ctrlNat` conversion!) and `k24InBoundsCtrlNat` satisfy
`IntZeroSim IsExtCtrlAddrPred` unconditionally for ANY `m_post` meeting `K24WrapPostContract`. -/
theorem k24RawPullback_intZeroSim (E : ExtendedDispatchParams) {σ_pre m_post : DistState}
    (hK24 : K24WrapPostContract E.numChannels E.numRanks σ_pre m_post) :
    IntZeroSim IsExtCtrlAddrPred
      (k24RawPullback E.numRanks E.numChannels m_post)
      (k24InBoundsCtrlNat E.numRanks E.numChannels (k24RawPullback E.numRanks E.numChannels m_post)) where
  numRanks_eq := rfl
  context_eq := rfl
  cell_rel p := by
    unfold k24InBoundsCtrlNat
    dsimp only
    by_cases hIn : IsInBoundsExtCtrlAddr E.numChannels E.numRanks p
    · rw [if_pos hIn]
      obtain ⟨c, s, d, slot, rfl⟩ := hIn
      have hPred : IsExtCtrlAddrPred (k24ExtCtrlAddr s.val d.val c.val slot) := by
        fin_cases slot <;>
          exact ⟨⟨d.val, rfl⟩, by simp [IsExtCtrlRegion, k24ExtCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr]⟩
      have hZeroNat : k24NatOfIntCell ((k24RawPullback E.numRanks E.numChannels m_post).cell (k24ExtCtrlAddr s.val d.val c.val slot)) =
          .of .nat 0 := by
        by_cases hc0 : c.val = 0
        · have hIs : IsChannelCtrlAddr E.numRanks (ctrlAddr s.val d.val slot) := ⟨s, d, slot, rfl⟩
          have hRing0 := hK24.frameCtrlNat.2.1 s d
          have hOn : (k24CtrlNat E.numRanks m_post).cell (ctrlAddr s.val d.val slot) =
              k24NatOfIntCell (m_post.cell (ctrlAddr s.val d.val slot)) := by
            simp [k24CtrlNat, hIs]
          have hEqAddr : deepepUnifiedAddrMap E.numRanks E.numChannels (k24ExtCtrlAddr s.val d.val c.val slot) =
              ctrlAddr s.val d.val slot := by
            rw [hc0]; fin_cases slot <;>
              simp [k24ExtCtrlAddr, ctrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr,
                startOff, endOff, headAddr, tailAddr, deepepUnifiedAddrMap]
          unfold k24RawPullback transportStateUnderMap; dsimp only; rw [hEqAddr, ← hOn]
          fin_cases slot
          · exact hRing0.1
          · exact hRing0.2.1
          · exact hRing0.2.2.1
          · exact hRing0.2.2.2
        · have hcPos : 0 < c.val := Nat.pos_of_ne_zero hc0
          have hEx := hK24.extraCleared d.val c.val s.val d.isLt hcPos c.isLt s.isLt slot
          have hEqAddr : deepepUnifiedAddrMap E.numRanks E.numChannels (k24ExtCtrlAddr s.val d.val c.val slot) =
              ⟨.global d.val, ⟨k24CtrlSlotRegion slot⟩, c.val * E.numRanks + s.val⟩ := by
            fin_cases slot <;>
              simp [k24ExtCtrlAddr, k24CtrlSlotRegion, chStartOff, chEndOff, chHeadAddr, chTailAddr, deepepUnifiedAddrMap]
          unfold k24RawPullback transportStateUnderMap; dsimp only; rw [hEqAddr, hEx]; rfl
      rcases k24NatOfIntCell_eq_zero_cases hZeroNat with hNat | hInt
      · left; rw [hZeroNat, hNat]
      · right; exact ⟨hPred, hInt, hZeroNat⟩
    · rw [if_neg hIn]; left; rfl

/-- `k24InBoundsCtrlNat` over `k24RawPullback` discharges `AfterNotifyExtCachedDispatchWithChPrefix E`. -/
theorem k24InBoundsCtrlNat_discharges_cachedDispatch (E : ExtendedDispatchParams)
    {σ_pre m_post : DistState}
    (hMeta : CachedExtMetadataG E σ_pre)
    (hK24 : K24WrapPostContract E.numChannels E.numRanks σ_pre m_post) :
    AfterNotifyExtCachedDispatchWithChPrefix E
      (k24InBoundsCtrlNat E.numRanks E.numChannels (k24RawPullback E.numRanks E.numChannels m_post)) := by
  have hBase := k24WrapPost_discharges_afterNotifyExtCachedDispatchWithChPrefix E hMeta hK24
  have hCtrlEq : ∀ (c : Fin E.numChannels) (s d : Fin E.numRanks) (slot : Fin 4),
      (k24InBoundsCtrlNat E.numRanks E.numChannels (k24RawPullback E.numRanks E.numChannels m_post)).cell
        (k24ExtCtrlAddr s.val d.val c.val slot) =
      (k24CtrlToExtState E.numRanks E.numChannels m_post).cell (k24ExtCtrlAddr s.val d.val c.val slot) := by
    intro c s d slot
    have hIn : IsInBoundsExtCtrlAddr E.numChannels E.numRanks (k24ExtCtrlAddr s.val d.val c.val slot) :=
      ⟨c, s, d, slot, rfl⟩
    unfold k24InBoundsCtrlNat; dsimp only; rw [if_pos hIn]
    fin_cases slot <;>
      simp [k24RawPullback, transportStateUnderMap, k24CtrlToExtState, k24ExtCtrlAddr,
        chStartOff, chEndOff, chHeadAddr, chTailAddr, isCtrlRegionName]
  have hNonCtrlEq : ∀ p : Addr, ¬ IsExtCtrlRegion p.region →
      (k24InBoundsCtrlNat E.numRanks E.numChannels (k24RawPullback E.numRanks E.numChannels m_post)).cell p =
      (k24CtrlToExtState E.numRanks E.numChannels m_post).cell p := by
    intro p hp
    have hNotIn : ¬ IsInBoundsExtCtrlAddr E.numChannels E.numRanks p := by
      rintro ⟨c, s, d, slot, rfl⟩
      apply hp; fin_cases slot <;>
        simp [IsExtCtrlRegion, k24ExtCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr]
    have hNotName : isCtrlRegionName p.region.name = Bool.false := by
      by_cases h : isCtrlRegionName p.region.name = Bool.true
      · exfalso; apply hp
        simp only [isCtrlRegionName, Bool.or_eq_true, beq_iff_eq] at h
        cases hr : p.region with
        | mk rname =>
          rw [hr] at h
          rcases h with ((h | h) | h) | h <;> (dsimp only at h; simp [IsExtCtrlRegion, h])
      · exact Bool.eq_false_iff.mpr h
    unfold k24InBoundsCtrlNat k24RawPullback transportStateUnderMap k24CtrlToExtState
    dsimp only; rw [if_neg hNotIn, hNotName]; rfl
  refine ⟨⟨hBase.base.numRanksEq,
    ⟨fun c s d => by simpa [k24ExtCtrlAddr] using (hCtrlEq c s d ⟨0, by decide⟩).trans (hBase.base.ringInit.startOffZero c s d),
     fun c s d => by simpa [k24ExtCtrlAddr] using (hCtrlEq c s d ⟨1, by decide⟩).trans (hBase.base.ringInit.endOffZero c s d),
     fun c s d => by simpa [k24ExtCtrlAddr] using (hCtrlEq c s d ⟨3, by decide⟩).trans (hBase.base.ringInit.tailZero c s d),
     fun c s d => by simpa [k24ExtCtrlAddr] using (hCtrlEq c s d ⟨2, by decide⟩).trans (hBase.base.ringInit.headZero c s d),
     fun s d => (hNonCtrlEq _ (by simp [IsExtCtrlRegion, rankPrefixAddr])).trans (hBase.base.ringInit.rankPrefix s d)⟩,
    fun ch s d k hk j => (hNonCtrlEq _ (by simp [IsExtCtrlRegion, recvTopkIdxAddr])).trans
      (hBase.base.cachedRecvTopkIdx ch s d k hk j),
    fun ch s d k hk j => (hNonCtrlEq _ (by simp [IsExtCtrlRegion, recvTopkWeightAddr])).trans
      (hBase.base.cachedRecvTopkWeight ch s d k hk j)⟩,
    fun ch s d => (hNonCtrlEq _ (by simp [IsExtCtrlRegion, chPrefixAddr])).trans (hBase.chPrefix ch s d),
    fun s t d => (hNonCtrlEq _ (by simp [IsExtCtrlRegion, isTokenInRankAddr])).trans (hBase.isTokenInRank s t d)⟩

private theorem intZeroSim_mapState_sh (N T : Nat) {σ₁ σ₂ : DistState}
    (hSim : IntZeroSim IsExtCtrlAddrPred σ₁ σ₂) :
    IntZeroSim IsExtCtrlAddrPred
      ((sendHeadToRowMajorEquiv N T).symm.mapState σ₁)
      ((sendHeadToRowMajorEquiv N T).symm.mapState σ₂) where
  numRanks_eq := hSim.numRanks_eq
  context_eq := hSim.context_eq
  cell_rel p := by
    have hSp : ((sendHeadToRowMajorEquiv N T).equiv p).space = p.space :=
      (sendHeadToRowMajorEquiv N T).space_eq p
    have hReg : ((sendHeadToRowMajorEquiv N T).equiv p).region = p.region :=
      (sendHeadToRowMajorEquiv N T).region_eq p
    simpa [AddrBij.mapState, AddrBij.symm, transportStateUnderMap, Equiv.symm_symm,
      IsExtCtrlAddrPred, hSp, hReg] using hSim.cell_rel ((sendHeadToRowMajorEquiv N T).equiv p)

private theorem intZeroSim_mapState_sh_fwd (N T : Nat) {σ₁ σ₂ : DistState}
    (hSim : IntZeroSim IsExtCtrlAddrPred σ₁ σ₂) :
    IntZeroSim IsExtCtrlAddrPred
      ((sendHeadToRowMajorEquiv N T).mapState σ₁)
      ((sendHeadToRowMajorEquiv N T).mapState σ₂) where
  numRanks_eq := hSim.numRanks_eq
  context_eq := hSim.context_eq
  cell_rel p := by
    have hSp : ((sendHeadToRowMajorEquiv N T).equiv.symm p).space = p.space :=
      (sendHeadToRowMajorEquiv N T).symm.space_eq p
    have hReg : ((sendHeadToRowMajorEquiv N T).equiv.symm p).region = p.region :=
      (sendHeadToRowMajorEquiv N T).symm.region_eq p
    simpa [AddrBij.mapState, transportStateUnderMap, IsExtCtrlAddrPred, hSp, hReg] using
      hSim.cell_rel ((sendHeadToRowMajorEquiv N T).equiv.symm p)

/-- UNSIGNED (Interface Table `8059652563` §5 item 1(i)). **Exact 1-to-1 Forward Run Correspondence
for `rowMajorSHCachedDispatchLaunch E repairedExtVariant`:** every run starting from raw `.of .int 0`
control memory `σ₁` corresponds 1-to-1 (same `Schedule`, `History`, `pc`, and byte-identical memory
outside `IsExtCtrlAddrPred`) to a run starting from `.of .nat 0` control memory `σ₂`. -/
theorem rowMajorSHCachedDispatch_intZeroSim_run_fwd (E : ExtendedDispatchParams)
    {σ₁ σ₂ : DistState} (hSim : IntZeroSim IsExtCtrlAddrPred σ₁ σ₂)
    {sched : Schedule} {f₁ : Config (MemExtPC E.numTokens)}
    (hRun : Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant)
      ((rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ₁) sched f₁) :
    ∃ f₂, Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant)
      ((rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ₂) sched f₂ ∧
      IntZeroSim IsExtCtrlAddrPred f₁.mem f₂.mem ∧
      f₁.history = f₂.history ∧ f₁.pc = f₂.pc ∧ f₁.pending = [] ∧ f₂.pending = [] := by
  let φ := sendHeadToRowMajorEquiv E.numRanks E.numTokens
  have hRun0 := renameLaunchAddrs_run_bwd φ (memRoutedExtCachedDispatchLaunch E repairedExtVariant) rfl rfl hRun
  obtain ⟨f₂0, hRun20, hSim0, hHist0, hPc0, hP10, hP20⟩ :=
    memExtRingLaunch_intZeroSim_run_fwd (memExtK26Schema E) (memExtK26Schema_slot_not_ctrl E)
      (intZeroSim_mapState_sh E.numRanks E.numTokens hSim) hRun0
  have hRun2 := renameLaunchAddrs_run_fwd φ (memRoutedExtCachedDispatchLaunch E repairedExtVariant) rfl hRun20
  have hInitEq : φ.mapConfig ((memExtRingLaunch (memExtK26Schema E) repairedExtVariant).initial
      ((sendHeadToRowMajorEquiv E.numRanks E.numTokens).symm.mapState σ₂)) =
      (rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ₂ := by
    have hMapInit : φ.mapState ((sendHeadToRowMajorEquiv E.numRanks E.numTokens).symm.mapState σ₂) = σ₂ := by
      cases σ₂; simp [φ, AddrBij.mapState, AddrBij.symm, transportStateUnderMap]
    simp only [AddrBij.mapConfig, Launch.initial, renameLaunchAddrs, rowMajorSHCachedDispatchLaunch,
      memRoutedExtCachedDispatchLaunch, hMapInit, List.map_nil]
    congr 1
    funext a
    cases (memExtRingLaunch (memExtK26Schema E) repairedExtVariant).start a <;> rfl
  have hRun2' : Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant)
      ((rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ₂) sched (φ.mapConfig f₂0) :=
    Eq.mp (congrArg (fun c => Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant) c sched (φ.mapConfig f₂0)) hInitEq) hRun2
  have hSS : ∀ ψ : AddrBij, ψ.symm.symm = ψ := fun ⟨_, _, _⟩ => by simp [AddrBij.symm]
  have hMapF1 : φ.mapConfig (φ.symm.mapConfig f₁) = f₁ := by
    simpa [hSS φ] using φ.symm.mapConfig_symm_eq f₁
  refine ⟨φ.mapConfig f₂0, hRun2', ?_, ?_, ?_, ?_, ?_⟩
  · have hS := intZeroSim_mapState_sh_fwd E.numRanks E.numTokens hSim0
    have hM1 : φ.mapState (φ.symm.mapConfig f₁).mem = f₁.mem :=
      congrArg (fun c : Config (MemExtPC E.numTokens) => c.mem) hMapF1
    rwa [hM1] at hS
  · have hH1 : (φ.mapConfig (φ.symm.mapConfig f₁)).history = f₁.history :=
      congrArg (fun c : Config (MemExtPC E.numTokens) => c.history) hMapF1
    rw [← hH1]; simpa [AddrBij.mapConfig] using congrArg (List.map φ.mapOccurrence) hHist0
  · have hP1 : (φ.mapConfig (φ.symm.mapConfig f₁)).pc = f₁.pc :=
      congrArg (fun c : Config (MemExtPC E.numTokens) => c.pc) hMapF1
    rw [← hP1]; funext a; dsimp only [AddrBij.mapConfig]; exact congrArg (Option.map φ.mapCursor) (congrFun hPc0 a)
  · have hP1 : (φ.mapConfig (φ.symm.mapConfig f₁)).pending = f₁.pending :=
      congrArg (fun c : Config (MemExtPC E.numTokens) => c.pending) hMapF1
    rw [← hP1]; show (φ.symm.mapConfig f₁).pending.map φ.mapOutstanding = []; rw [hP10]; rfl
  · simp [AddrBij.mapConfig, hP20]

/-- UNSIGNED (Interface Table `8059652563` §5 item 1(i)). **Exact 1-to-1 Backward Run Correspondence
for `rowMajorSHCachedDispatchLaunch E repairedExtVariant`:** every run starting from `ctrlNat`
`.of .nat 0` control memory `σ₂` lifts 1-to-1 to a run starting directly from raw `.of .int 0`
control memory `σ₁`. -/
theorem rowMajorSHCachedDispatch_intZeroSim_run_bwd (E : ExtendedDispatchParams)
    {σ₁ σ₂ : DistState} (hSim : IntZeroSim IsExtCtrlAddrPred σ₁ σ₂)
    {sched : Schedule} {f₂ : Config (MemExtPC E.numTokens)}
    (hRun : Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant)
      ((rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ₂) sched f₂) :
    ∃ f₁, Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant)
      ((rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ₁) sched f₁ ∧
      IntZeroSim IsExtCtrlAddrPred f₁.mem f₂.mem ∧
      f₁.history = f₂.history ∧ f₁.pc = f₂.pc ∧ f₁.pending = [] ∧ f₂.pending = [] := by
  let φ := sendHeadToRowMajorEquiv E.numRanks E.numTokens
  have hRun0 := renameLaunchAddrs_run_bwd φ (memRoutedExtCachedDispatchLaunch E repairedExtVariant) rfl rfl hRun
  obtain ⟨f₁0, hRun10, hSim0, hHist0, hPc0, hP10, hP20⟩ :=
    memExtRingLaunch_intZeroSim_run_bwd (memExtK26Schema E) (memExtK26Schema_slot_not_ctrl E)
      (intZeroSim_mapState_sh E.numRanks E.numTokens hSim) hRun0
  have hRun1 := renameLaunchAddrs_run_fwd φ (memRoutedExtCachedDispatchLaunch E repairedExtVariant) rfl hRun10
  have hInitEq : φ.mapConfig ((memExtRingLaunch (memExtK26Schema E) repairedExtVariant).initial
      ((sendHeadToRowMajorEquiv E.numRanks E.numTokens).symm.mapState σ₁)) =
      (rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ₁ := by
    have hMapInit : φ.mapState ((sendHeadToRowMajorEquiv E.numRanks E.numTokens).symm.mapState σ₁) = σ₁ := by
      cases σ₁; simp [φ, AddrBij.mapState, AddrBij.symm, transportStateUnderMap]
    simp only [AddrBij.mapConfig, Launch.initial, renameLaunchAddrs, rowMajorSHCachedDispatchLaunch,
      memRoutedExtCachedDispatchLaunch, hMapInit, List.map_nil]
    congr 1
    funext a
    cases (memExtRingLaunch (memExtK26Schema E) repairedExtVariant).start a <;> rfl
  have hRun1' : Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant)
      ((rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ₁) sched (φ.mapConfig f₁0) :=
    Eq.mp (congrArg (fun c => Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant) c sched (φ.mapConfig f₁0)) hInitEq) hRun1
  have hSS : ∀ ψ : AddrBij, ψ.symm.symm = ψ := fun ⟨_, _, _⟩ => by simp [AddrBij.symm]
  have hMapF2 : φ.mapConfig (φ.symm.mapConfig f₂) = f₂ := by
    simpa [hSS φ] using φ.symm.mapConfig_symm_eq f₂
  refine ⟨φ.mapConfig f₁0, hRun1', ?_, ?_, ?_, ?_, ?_⟩
  · have hS := intZeroSim_mapState_sh_fwd E.numRanks E.numTokens hSim0
    have hM2 : φ.mapState (φ.symm.mapConfig f₂).mem = f₂.mem :=
      congrArg (fun c : Config (MemExtPC E.numTokens) => c.mem) hMapF2
    rwa [hM2] at hS
  · have hH2 : (φ.mapConfig (φ.symm.mapConfig f₂)).history = f₂.history :=
      congrArg (fun c : Config (MemExtPC E.numTokens) => c.history) hMapF2
    rw [← hH2]; simpa [AddrBij.mapConfig] using congrArg (List.map φ.mapOccurrence) hHist0
  · have hP2 : (φ.mapConfig (φ.symm.mapConfig f₂)).pc = f₂.pc :=
      congrArg (fun c : Config (MemExtPC E.numTokens) => c.pc) hMapF2
    rw [← hP2]; funext a; dsimp only [AddrBij.mapConfig]; exact congrArg (Option.map φ.mapCursor) (congrFun hPc0 a)
  · simp [AddrBij.mapConfig, hP10]
  · have hP2 : (φ.mapConfig (φ.symm.mapConfig f₂)).pending = f₂.pending :=
      congrArg (fun c : Config (MemExtPC E.numTokens) => c.pending) hMapF2
    rw [← hP2]; show (φ.symm.mapConfig f₂).pending.map φ.mapOutstanding = []; rw [hP20]; rfl

/-- UNSIGNED (Interface Table `8059652563` §5 item 1(i)). **Direct Raw-Int32 K26 Execution Theorem
(ZERO `ctrlNat` State Conversion):** for ANY `m_post` satisfying `K24WrapPostContract`, running
`rowMajorSHCachedDispatchLaunch E repairedExtVariant` DIRECTLY on the raw address pullback
`σ_raw = k24RawPullback E.numRanks E.numChannels m_post` (leaving K24's `.of .int 0` control cells
untouched!) satisfies:
1. `DRF` (race-freedom on EVERY run from `σ_raw`),
2. Exact `RowMajorSHK25Post E σ_raw` on EVERY completed run from `σ_raw`,
3. `Completes` (completion from `σ_raw`), and
4. Carried `K24BarrierCounting` and `K24BarrierHeadroom`!
Note on intermediate `Fault` / `ImplementsAll`: under frozen `Dist.BlockedMember`, an intermediate
polling state where a receiver waits on an unwritten raw `.of .int 0` control cell has
`count? = none` (rather than `some 0`), so `Safe`/`ImplementsAll` (intermediate `¬ Fault`) holds
on `k24InBoundsCtrlNat` (`.of .nat 0`, 1-to-1 run-bisimilar to `σ_raw` via
`rowMajorSHCachedDispatch_intZeroSim_run_fwd` and `_bwd`). -/
theorem k24WrapPost_runs_rowMajorSHCachedDispatch_rawInt0 (E : ExtendedDispatchParams) {k : Nat}
    {σ_pre m_post : DistState}
    (hMeta : CachedExtMetadataG E σ_pre)
    (hK24 : K24WrapPostContract E.numChannels E.numRanks σ_pre m_post)
    (hCnt : K24BarrierCounting E.numRanks σ_pre) (hHead : K24BarrierHeadroom E.numRanks (k + 1) σ_pre) :
    let σ_raw := k24RawPullback E.numRanks E.numChannels m_post
    DRF (rowMajorSHCachedDispatchLaunch E repairedExtVariant) σ_raw ∧
    (∀ sched f, Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant)
      ((rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ_raw) sched f →
      Dist.Complete f → RowMajorSHK25Post E σ_raw f) ∧
    Completes (rowMajorSHCachedDispatchLaunch E repairedExtVariant) σ_raw ∧
    K24BarrierCounting E.numRanks σ_raw ∧ K24BarrierHeadroom E.numRanks k σ_raw := by
  intro σ_raw
  let σ_nat := k24InBoundsCtrlNat E.numRanks E.numChannels σ_raw
  have hSim : IntZeroSim IsExtCtrlAddrPred σ_raw σ_nat := k24RawPullback_intZeroSim E hK24
  have hAfterNat : AfterNotifyExtCachedDispatchWithChPrefix E σ_nat :=
    k24InBoundsCtrlNat_discharges_cachedDispatch E hMeta hK24
  have hImplNat := rowMajorSHCachedDispatch_implementsAll E σ_nat hAfterNat
  have hCompNat := rowMajorSHCachedDispatch_completes E σ_nat hAfterNat
  have hDRFRaw : DRF (rowMajorSHCachedDispatchLaunch E repairedExtVariant) σ_raw := by
    intro sched f₁ hRun hRace
    obtain ⟨f₂, hRun2, _, hHist, _, _, _⟩ := rowMajorSHCachedDispatch_intZeroSim_run_fwd E hSim hRun
    rw [hHist] at hRace
    exact hImplNat.1.2.1 sched f₂ hRun2 hRace
  have hCompRaw : Completes (rowMajorSHCachedDispatchLaunch E repairedExtVariant) σ_raw := by
    obtain ⟨sched, f₂, hRun2, hC2, hNoR2⟩ := hCompNat
    obtain ⟨f₁, hRun1, _, hHist, hPc, hP1, _⟩ := rowMajorSHCachedDispatch_intZeroSim_run_bwd E hSim hRun2
    exact ⟨sched, f₁, hRun1,
      ⟨fun a => by rw [hPc]; exact hC2.1 a, fun _ ho => by rw [hP1] at ho; exact nomatch ho⟩,
      by rw [hHist]; exact hNoR2⟩
  have hPostRaw : ∀ sched f₁, Run (rowMajorSHCachedDispatchLaunch E repairedExtVariant)
      ((rowMajorSHCachedDispatchLaunch E repairedExtVariant).initial σ_raw) sched f₁ →
      Dist.Complete f₁ → RowMajorSHK25Post E σ_raw f₁ := by
    intro sched f₁ hRun1 hC1
    obtain ⟨f₂, hRun2, hSimF, _, hPc, _, hP2⟩ := rowMajorSHCachedDispatch_intZeroSim_run_fwd E hSim hRun1
    have hC2 : Dist.Complete f₂ :=
      ⟨fun a => by rw [← hPc]; exact hC1.1 a, fun _ ho => by rw [hP2] at ho; exact nomatch ho⟩
    have hPost2 := hImplNat.2 sched f₂ hRun2 hC2
    have hRecvEq : extRecvXOfState E.numRanks E.hidden f₁.mem = extRecvXOfState E.numRanks E.hidden f₂.mem := by
      funext d i; exact congrArg readRealCell (hSimF.cell_eq_of_not_mem (by simp [IsExtCtrlAddrPred, IsExtCtrlRegion, extRecvXAddr]))
    refine ⟨hSimF.numRanks_eq.trans hPost2.1,
      by rw [hRecvEq]; exact hPost2.2.1,
      fun ch s d k hk => (hSimF.cell_eq_of_not_mem (by simp [IsExtCtrlAddrPred, IsExtCtrlRegion, recvSrcIdxAddr])).trans (hPost2.2.2.1 ch s d k hk),
      fun ch s d k hk j => (hSimF.cell_eq_of_not_mem (by simp [IsExtCtrlAddrPred, IsExtCtrlRegion, recvTopkIdxAddr])).trans (hPost2.2.2.2.1 ch s d k hk j),
      fun ch s d k hk j => (hSimF.cell_eq_of_not_mem (by simp [IsExtCtrlAddrPred, IsExtCtrlRegion, recvTopkWeightAddr])).trans (hPost2.2.2.2.2.1 ch s d k hk j),
      fun ch s d => (hSimF.cell_eq_of_not_mem (by simp [IsExtCtrlAddrPred, IsExtCtrlRegion, chRecvOffsetAddr])).trans (hPost2.2.2.2.2.2.1 ch s d),
      fun s d t => (hSimF.cell_eq_of_not_mem (by simp [IsExtCtrlAddrPred, IsExtCtrlRegion, extSendHeadAddr])).trans (hPost2.2.2.2.2.2.2.1 s d t),
      fun s d =>
        ⟨(hSimF.cell_eq_of_not_mem (not_isExtCtrlAddr_rankPrefix _ _)).trans
          ((hPost2.2.2.2.2.2.2.2.1 s d).1.trans (hSim.cell_eq_of_not_mem (not_isExtCtrlAddr_rankPrefix _ _)).symm),
         (hSimF.cell_eq_of_not_mem (not_isExtCtrlAddr_rankPrefix _ _)).trans (hPost2.2.2.2.2.2.2.2.1 s d).2⟩,
      fun ch s d => (hSimF.cell_eq_of_not_mem (not_isExtCtrlAddr_chPrefix _ _ _)).trans (hPost2.2.2.2.2.2.2.2.2.1 ch s d),
      fun s t d => (hSimF.cell_eq_of_not_mem (not_isExtCtrlAddr_isTokenInRank _ _ _)).trans (hPost2.2.2.2.2.2.2.2.2.2.1 s t d),
      fun p hp =>
        have hNotCtrl : ¬ IsExtCtrlAddrPred p := fun ⟨⟨r, hr⟩, _⟩ => hp r hr
        (hSimF.cell_eq_of_not_mem hNotCtrl).trans
          ((hPost2.2.2.2.2.2.2.2.2.2.2.1 p hp).trans (hSim.cell_eq_of_not_mem hNotCtrl).symm),
      fun r t hr ht =>
        (hSimF.cell_eq_of_not_mem (by simp [IsExtCtrlAddrPred, IsExtCtrlRegion])).trans
          ((hPost2.2.2.2.2.2.2.2.2.2.2.2 r t hr ht).trans
            (hSim.cell_eq_of_not_mem (by simp [IsExtCtrlAddrPred, IsExtCtrlRegion])).symm)⟩
  obtain ⟨hCnt', hHead'⟩ := k24WrapPost_barrier_carry hK24 hCnt hHead
  have hBSMatch : ∀ r t, σ_raw.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ =
      m_post.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := fun r t => by
    simp [σ_raw, k24RawPullback, transportStateUnderMap, deepepUnifiedAddrMap]
  exact ⟨hDRFRaw, hPostRaw, hCompRaw,
    fun r t hr ht => by simpa [hBSMatch] using hCnt' r t hr ht,
    fun r t n hr ht hc => hHead' r t n hr ht (by simpa [hBSMatch] using hc)⟩

/-! ### 1.1 Single-Change Negative Control: Why `¬ cmp.holds 0 n` Is Necessary for `IntZeroSim` -/

/-- Minimal 2-state PC for the zero-threshold wait negative control. -/
inductive WaitZeroPC where
  | doWait
  | done
  deriving DecidableEq

/-- Minimal 1-agent launch waiting on `.wait (.word p) .ge 0 .atomic .sys .acquire` (violating
`¬ cmp.holds 0 n` because `0 ≥ 0` holds!). -/
def waitGeZeroLaunch (p : Addr) : Launch WaitZeroPC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc _ =>
        if a = .rank 0 then
          match pc with
          | .doWait => .emitGroup ⟨.rank 0, .wait (.word p) .ge 0 (.atomic .sys .acquire), .noValue⟩ [] (fun _ => .done)
          | .done => .finish
        else .finish }
  start a := if a = .rank 0 then some .doWait else none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-- UNSIGNED (Single-change negative control for §5 item 1(i)). A launch emitting `.wait (.word p) .ge 0`
**completes** on `.of .nat 0`, whereas on raw `.of .int 0` (even though `IntZeroSim` holds!) it
**hangs** (`¬ Completes`), demonstrating why K26's `¬ cmp.holds 0 n` invariant is essential! -/
theorem neg_intZeroSim_waitGeZero_not_completes (p : Addr) (hp : p.space = .global 0) (σ₀ : DistState) :
    Completes (waitGeZeroLaunch p) (σ₀.putCell p (.of .nat 0)) ∧
    ¬ Completes (waitGeZeroLaunch p) (σ₀.putCell p (.of .int 0)) := by
  constructor
  · -- Completes from `.of .nat 0` in 3 steps: segment, fire(wait), segment(finish)
    let L := waitGeZeroLaunch p
    let s0 := L.initial (σ₀.putCell p (.of .nat 0))
    let e : Emission := ⟨.rank 0, .wait (.word p) .ge 0 (.atomic .sys .acquire), .noValue⟩
    let s1 : Config WaitZeroPC := { s0 with history := [.segment (.rank 0) ∅ ∅], pc := Function.update s0.pc (.rank 0) (some (.waiting e [] (fun _ => .done))) }
    let s2 : Config WaitZeroPC := { s1 with history := s1.history ++ [.issued (.rank 0) e], pc := Function.update s1.pc (.rank 0) (some (.ready .done)) }
    let s3 : Config WaitZeroPC := { s2 with history := s2.history ++ [.segment (.rank 0) ∅ ∅], pc := Function.update s2.pc (.rank 0) none }
    have h1 : step L s0 (.agent (.rank 0)) s1 := by
      have hRaw := step.segment (l := L) (s := s0) (a := .rank 0) (pc := .doWait) (seg := idleSegment (.rank 0)) (mem := s0.mem)
        (by simp [s0, L, Launch.initial, waitGeZeroLaunch]) rfl rfl (fun _ hp => by simp [idleSegment] at hp) rfl
      simpa [s1, e, L, waitGeZeroLaunch, idleSegment, Next.cursor, s0, Launch.initial] using hRaw
    have h2 : step L s1 (.agent (.rank 0)) s2 := by
      have hAt : s1.pc (.rank 0) = some (.waiting e [] (fun _ => .done)) := by simp [s1]
      have hRaw := step.fire (l := L) hAt
        (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
        (FireGroup.cons
          (fun k q m hm => by simp [e, Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [AccessibleAt, Accessible, hp, e, Agent.rankOf])
          (fun _ _ _ _ ⟨t, hP, _⟩ => by simp [Transfer.pending, s1, Machine.trace, Occurrence.event?] at hP)
          (by simp [PendingFence, PendingArrival, e, s1, s0, Launch.initial])
          (Fire.wait (.rank 0) (.word p) .ge 0 (.atomic .sys .acquire) 0
            (by simp [Machine.count?, s1, s0, Launch.initial, DistState.cell_putCell, MemCell.readAs_of_same])
            (by simp [Cmp.holds]))
          (FireGroup.nil _))
      simpa [s2, s1, s0, e] using hRaw
    have h3 : step L s2 (.agent (.rank 0)) s3 := by
      have hRaw := step.segment (l := L) (s := s2) (a := .rank 0) (pc := .done) (seg := idleSegment (.rank 0)) (mem := s2.mem)
        (by simp [s2]) rfl rfl (fun _ hp => by simp [idleSegment] at hp) rfl
      simpa [s3, L, waitGeZeroLaunch, idleSegment, Next.cursor] using hRaw
    refine ⟨[.agent (.rank 0), .agent (.rank 0), .agent (.rank 0)], s3,
      Run.cons h1 (Run.cons h2 (Run.cons h3 (Run.nil _))), ?_, ?_⟩
    · refine ⟨fun a => ?_, fun _ ho => nomatch ho⟩
      by_cases ha : a = .rank 0
      · subst ha; simp [s3]
      · simp [s3, s2, s1, s0, Launch.initial, L, waitGeZeroLaunch, ha]
    · rintro ⟨i, j, x, y, q, k1, k2, m1, m2, hij, hxi, hyj, _, _, _, _, hNoHB⟩
      have hAll0 : ∀ o ∈ s3.history, o.program? = some (.rank 0) := by
        intro o ho; simp [s3, s2, s1] at ho
        rcases ho with rfl | rfl | rfl <;> rfl
      exact hNoHB (.single ⟨x, y, hxi, hyj, hij, Or.inl ⟨.rank 0, hAll0 x (List.mem_of_getElem? hxi), hAll0 y (List.mem_of_getElem? hyj)⟩⟩)
  · -- Hangs from `.of .int 0`: cell `p` stays `.of .int 0` and `.rank 0` can never pass `.doWait`
    rintro ⟨sched, f, hRun, hComp, _⟩
    let L := waitGeZeroLaunch p
    let e : Emission := ⟨.rank 0, .wait (.word p) .ge 0 (.atomic .sys .acquire), .noValue⟩
    have hInv : ∀ {s g : Config WaitZeroPC} {sc : Schedule},
        Run L s sc g →
        (s.mem.cell p = .of .int 0 ∧ s.pending = [] ∧
          (s.pc (.rank 0) = some (.ready .doWait) ∨ s.pc (.rank 0) = some (.waiting e [] (fun _ => .done))) ∧
          (∀ a, a ≠ .rank 0 → s.pc a = none)) →
        g.mem.cell p = .of .int 0 ∧ g.pending = [] ∧
          (g.pc (.rank 0) = some (.ready .doWait) ∨ g.pc (.rank 0) = some (.waiting e [] (fun _ => .done))) ∧
          (∀ a, a ≠ .rank 0 → g.pc a = none) := by
      intro s g sc hR hI
      induction hR with
      | nil => exact hI
      | cons hSt _ ih =>
        obtain ⟨hCell, hPend, hR0, hOther⟩ := hI
        cases hSt with
        | @segment a pc seg mem atPC hCode _ _ hSucc =>
          have ha : a = .rank 0 := by by_contra hne; rw [hOther a hne] at atPC; cases atPC
          subst ha
          have hseg : seg = idleSegment (.rank 0) := by rw [hCode]; rfl
          subst hseg; simp [idleSegment] at hSucc; subst hSucc
          rcases hR0 with hEq | hEq <;> rw [hEq] at atPC <;> cases atPC
          apply ih
          refine ⟨hCell, hPend, Or.inr (by simp [Function.update_self, L, waitGeZeroLaunch, Next.cursor, e]),
            fun b hb => by dsimp only; rw [Function.update_of_ne hb]; exact hOther b hb⟩
        | @fire a h tl k final values atPC _ hFG =>
          have ha : a = .rank 0 := by by_contra hne; rw [hOther a hne] at atPC; cases atPC
          subst ha
          rcases hR0 with hEq | hEq <;> rw [hEq] at atPC <;> cases atPC
          cases hFG with
          | cons _ _ _ hFire _ =>
            dsimp only [e] at hFire
            cases hFire with
            | wait _ _ _ _ _ old hRead _ =>
              simp [Machine.count?, hCell, MemCell.readAs, MemCell.of] at hRead
        | @deliver pre post o b old hP =>
          rw [hPend] at hP; cases pre with | nil => cases hP | cons _ _ => cases hP
    have hEnd := hInv hRun ⟨by simp [Launch.initial, DistState.putCell], rfl,
      Or.inl (by simp [Launch.initial, waitGeZeroLaunch]),
      fun a ha => by simp [Launch.initial, waitGeZeroLaunch, ha]⟩
    have hNone := hComp.1 (.rank 0)
    rcases hEnd.2.2.1 with h | h <;> rw [hNone] at h <;> cases h

/-! ## Section 2: Real Concurrent S4 Multi-Channel K24 Option (a) Launch (`k24Int32OptionALaunch`) -/

/-- Program counter for the real concurrent S4 multi-channel K24 option (a) launch
(`cached_notify_dispatch_main`, `DD:528–559`). -/
inductive K24Int32PC where
  | zeroCtrl (idx : Nat)
  | barrierWord (t : Nat)
  | barArrive
  | barWait
  | done
  deriving DecidableEq

/-- Block-0 notify agent for `k24Int32OptionALaunch` on rank `r`. -/
def k24Int32Agent (r : Nat) : Agent := .group ⟨r, [0]⟩ 0

/-- Barrier roster for `k24Int32OptionALaunch`: all `N` block-0 agents. -/
def k24Int32Roster (N : Nat) : List Agent :=
  (List.range N).map k24Int32Agent

private theorem k24Int32Agent_inj {r₁ r₂ : Nat} (h : k24Int32Agent r₁ = k24Int32Agent r₂) : r₁ = r₂ := by
  simp [k24Int32Agent] at h; exact h

private theorem k24Int32Roster_nodup (N : Nat) : (k24Int32Roster N).Nodup :=
  List.nodup_range.map (fun _ _ h => k24Int32Agent_inj h)

private theorem k24Int32Roster_length (N : Nat) : (k24Int32Roster N).length = N := by
  simp [k24Int32Roster]

private theorem mem_k24Int32Roster {N r : Nat} (hr : r < N) :
    k24Int32Agent r ∈ k24Int32Roster N := by
  simp only [k24Int32Roster, List.mem_map, List.mem_range]; exact ⟨r, hr, rfl⟩

/-- Row-major G-layout control address for `(r, idx)` where `idx < 4 * C * N`. -/
def k24Int32CtrlAddrAt (N idx r : Nat) : Addr :=
  let slot : Fin 4 := ⟨idx % 4, Nat.mod_lt _ (by decide)⟩
  let rem := idx / 4
  let c := rem / N
  let s := rem % N
  ⟨.global r, ⟨k24CtrlSlotRegion slot⟩, c * N + s⟩

/-- Next-event transition for rank `r` of `k24Int32OptionALaunch N C`:
1. Writes `.of .int 0` to all `4 * C * N` row-major control cells `c * N + s` on rank `r`;
2. Increments `barrier_signal[r, t]` (`t < N`) by `+1` via atomic `.discardAddResult`;
3. Runs repaired `T.barrier_blocks` (`notifyBarrierCounter`) across all `N` ranks. -/
def k24Int32Next (N C : Nat) (r : Nat) : K24Int32PC → Next K24Int32PC
  | .zeroCtrl idx =>
    let total := 4 * C * N
    if idx < total then
      .emitGroup ⟨k24Int32Agent r, .access .store (k24Int32CtrlAddrAt N idx r) .plain, .store (.of .int 0)⟩ []
        (fun _ => if idx + 1 < total then .zeroCtrl (idx + 1)
                  else if 0 < N then .barrierWord 0 else .barArrive)
    else if 0 < N then
      .emitGroup ⟨k24Int32Agent r,
        .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, 0⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩ []
        (fun _ => if 1 < N then .barrierWord 1 else .barArrive)
    else .finish
  | .barrierWord t =>
    if t < N then
      .emitGroup ⟨k24Int32Agent r,
        .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩ []
        (fun _ => if t + 1 < N then .barrierWord (t + 1) else .barArrive)
    else .finish
  | .barArrive =>
    .emitGroup ⟨k24Int32Agent r, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩ []
      (fun _ => .barWait)
  | .barWait =>
    .emitGroup ⟨k24Int32Agent r, .wait notifyBarrierCounter .ge N (.atomic .sys .acquire), .noValue⟩ []
      (fun _ => .done)
  | .done => .finish

/-- UNSIGNED (`#2964` F1). **Real Concurrent S4 Multi-Channel K24 Option (a) Launch
(`k24Int32OptionALaunch N C`):** models `cached_notify_dispatch_main` (`DD:528–559`) as an explicit
concurrent multi-rank S4 launch writing raw `.of .int 0` to all `4 * C * N` row-major control cells,
incrementing `barrier_signal[r, t]` by `+1`, and running repaired `T.barrier_blocks`. -/
def k24Int32OptionALaunch (N C : Nat) : Launch K24Int32PC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc _ =>
        match a with
        | .group ⟨r, [0]⟩ 0 => if r < N then k24Int32Next N C r pc else .finish
        | _ => .finish }
  start a :=
    match a with
    | .group ⟨r, [0]⟩ 0 =>
      if r < N then
        some (if 0 < 4 * C * N then .zeroCtrl 0 else if 0 < N then .barrierWord 0 else .barArrive)
      else none
    | _ => none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = notifyBarrierCounter then some (k24Int32Roster N) else none
  cells := canonicalCellWrites

/-- Regions written by `k24Int32OptionALaunch`. -/
def IsK24Int32WrittenRegion (reg : RegionName) : Prop :=
  IsExtCtrlRegion reg ∨ reg = ⟨"barrier_signal"⟩

/-- Exact postcondition of `k24Int32OptionALaunch N C`:
1. Preserves `numRanks`;
2. Every row-major channel control cell `(r, c, s, slot)` holds raw `.of .int 0`;
3. Every `barrier_signal[r, t]` (`r, t < N`) is incremented by `+1`;
4. Every address outside `IsK24Int32WrittenRegion` is preserved verbatim from `σ₀`! -/
def K24Int32OptionAPost (N C : Nat) (σ₀ : DistState) (f : Config K24Int32PC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ r c s : Nat, r < N → c < C → s < N → ∀ slot : Fin 4,
    f.mem.cell ⟨.global r, ⟨k24CtrlSlotRegion slot⟩, c * N + s⟩ = .of .int 0) ∧
  (∀ r t n : Nat, r < N → t < N →
    σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
    f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1)) ∧
  (∀ p, ¬ IsK24Int32WrittenRegion p.region → f.mem.cell p = σ₀.cell p)

private def K24RankStateOk (N C r : Nat) (σ₀ m : DistState) (arr : Nat) : K24Int32PC → Prop
  | .zeroCtrl k =>
    k < 4 * C * N ∧ arr = 0 ∧
    (∀ j < k, m.cell (k24Int32CtrlAddrAt N j r) = .of .int 0) ∧
    (∀ t < N, m.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩)
  | .barrierWord t =>
    t < N ∧ arr = 0 ∧
    (∀ j < 4 * C * N, m.cell (k24Int32CtrlAddrAt N j r) = .of .int 0) ∧
    (∀ t' < t, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat n →
      m.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat (n + 1)) ∧
    (∀ t', t ≤ t' → t' < N → m.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩)
  | .barArrive =>
    arr = 0 ∧
    (∀ j < 4 * C * N, m.cell (k24Int32CtrlAddrAt N j r) = .of .int 0) ∧
    (∀ t' < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat n →
      m.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat (n + 1))
  | .barWait | .done =>
    arr = 1 ∧
    (∀ j < 4 * C * N, m.cell (k24Int32CtrlAddrAt N j r) = .of .int 0) ∧
    (∀ t' < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat n →
      m.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat (n + 1))

private structure K24Int32Inv (N C : Nat) (σ₀ : DistState) (s : Config K24Int32PC) : Prop where
  numRanks_eq : s.mem.numRanks = σ₀.numRanks
  pending_nil : s.pending = []
  frame_other : ∀ p, ¬ IsK24Int32WrittenRegion p.region → s.mem.cell p = σ₀.cell p
  hist_owner : ∀ o ∈ s.history, ∀ p k m, o.access p k m →
    ∃ r < N, o.program? = some (k24Int32Agent r) ∧ p.space = .global r
  hist_bar : ∀ o ∈ s.history, ∀ a b, o.event? = some (a, .bump b) → b.counter.IsBarrier →
    ∃ r < N, a = k24Int32Agent r ∧ b = ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩
  hist_bar_wait : ∀ o ∈ s.history, ∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) →
    ∃ r < N, a = k24Int32Agent r ∧ c = notifyBarrierCounter ∧ cmp = .ge ∧ n = N ∧ m = .atomic .sys .acquire
  pc_inactive : ∀ a, (∀ r < N, a ≠ k24Int32Agent r) → s.pc a = none
  rank_ok : ∀ r < N,
    let arr := s.trace.arrivals (k24Int32Agent r) notifyBarrierCounter
    match s.pc (k24Int32Agent r) with
    | none => arr = 1 ∧
        (∀ j < 4 * C * N, s.mem.cell (k24Int32CtrlAddrAt N j r) = .of .int 0) ∧
        (∀ t' < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat n →
          s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat (n + 1))
    | some (.ready pc) => K24RankStateOk N C r σ₀ s.mem arr pc
    | some (.waiting h tl k) => tl = [] ∧ ∃ pc, k24Int32Next N C r pc = .emitGroup h [] k ∧
        K24RankStateOk N C r σ₀ s.mem arr pc

private theorem k24_arrivals_append_nonBump {h : History} {o : Occurrence} {a : Agent}
    (hNot : ∀ a' ev, o.event? = some (a', ev) → Option.map Bump.counter ev.bump? ≠ some notifyBarrierCounter) :
    Trace.arrivals (List.filterMap Occurrence.event? (h ++ [o])) a notifyBarrierCounter =
    Trace.arrivals (List.filterMap Occurrence.event? h) a notifyBarrierCounter := by
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Trace.arrivals, List.countP_append]
  cases hEv : o.event? with
  | none => simp
  | some ae =>
    simp only [List.countP_cons, List.countP_nil]
    have hF : decide (ae.1 = a ∧ Option.map Bump.counter ae.2.bump? = some notifyBarrierCounter) = Bool.false := by
      rw [decide_eq_false_iff_not]; rintro ⟨_, hm⟩
      exact hNot ae.1 ae.2 hEv hm
    rw [hF]; simp

private theorem k24_arrivals_append_bump {h : History} {p a a' : Agent} :
    Trace.arrivals (List.filterMap Occurrence.event?
      (h ++ [.issued p ⟨a, .bump ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩, .noValue⟩]))
      a' notifyBarrierCounter =
    Trace.arrivals (List.filterMap Occurrence.event? h) a' notifyBarrierCounter +
      if a = a' then 1 else 0 := by
  simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?,
    Trace.arrivals, List.countP_append, List.countP_cons, List.countP_nil, Event.bump?, Option.map_some]
  by_cases hEq : a = a' <;> simp [hEq]

private theorem k24Int32CtrlAddrAt_space (N idx r : Nat) :
    (k24Int32CtrlAddrAt N idx r).space = .global r := rfl

private theorem k24Int32CtrlAddrAt_region (N idx r : Nat) :
    IsK24Int32WrittenRegion (k24Int32CtrlAddrAt N idx r).region := by
  have hSlot : ∀ s : Fin 4, IsK24Int32WrittenRegion ⟨k24CtrlSlotRegion s⟩ := fun s => by
    fin_cases s <;> simp [IsK24Int32WrittenRegion, IsExtCtrlRegion, k24CtrlSlotRegion]
  exact hSlot ⟨idx % 4, Nat.mod_lt _ (by decide)⟩

private theorem k24Int32CtrlAddrAt_ne_bs (N idx r r' t : Nat) :
    k24Int32CtrlAddrAt N idx r ≠ ⟨.global r', ⟨"barrier_signal"⟩, t⟩ := by
  intro h
  have hR := congrArg Addr.region h
  have hSlot : ∀ s : Fin 4, (⟨k24CtrlSlotRegion s⟩ : RegionName) ≠ ⟨"barrier_signal"⟩ := fun s => by
    fin_cases s <;> simp [k24CtrlSlotRegion]
  exact hSlot ⟨idx % 4, Nat.mod_lt _ (by decide)⟩ hR

private theorem k24Int32Inv_init (N C : Nat) (σ₀ : DistState) :
    K24Int32Inv N C σ₀ ((k24Int32OptionALaunch N C).initial σ₀) where
  numRanks_eq := rfl
  pending_nil := rfl
  frame_other _ _ := rfl
  hist_owner _ ho := nomatch ho
  hist_bar _ ho := nomatch ho
  hist_bar_wait _ ho := nomatch ho
  pc_inactive a ha := by
    simp only [Launch.initial, k24Int32OptionALaunch]
    cases a with
    | rank _ | cta _ | thread _ _ _ => rfl
    | group ct g =>
      cases ct with | mk r blk =>
      cases blk with
      | nil => rfl
      | cons bx rest =>
        cases rest with
        | cons _ _ => cases bx <;> rfl
        | nil =>
          cases bx with
          | succ _ => rfl
          | zero =>
            cases g with
            | succ _ => rfl
            | zero =>
              by_cases hr : r < N
              · exact absurd rfl (ha r hr)
              · simp [hr]
  rank_ok r hr := by
    simp only [Launch.initial, k24Int32OptionALaunch, k24Int32Agent, hr, ↓reduceIte,
      Machine.trace, Trace.arrivals, List.filterMap_nil, List.countP_nil]
    by_cases hTot : 0 < 4 * C * N
    · rw [if_pos hTot]; exact ⟨hTot, rfl, fun _ hj => absurd hj (Nat.not_lt_zero _), fun _ _ => rfl⟩
    · rw [if_neg hTot]
      have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hr
      rw [if_pos hN]
      exact ⟨hN, rfl, fun _ hj => by omega, fun _ ht => absurd ht (Nat.not_lt_zero _), fun _ _ _ => rfl⟩

private theorem k24Int32Inv_step (N C : Nat) (σ₀ : DistState) {s s' : Config K24Int32PC} {ch : Choice}
    (hInv : K24Int32Inv N C σ₀ s) (hStep : step (k24Int32OptionALaunch N C) s ch s') :
    K24Int32Inv N C σ₀ s' := by
  cases hStep with
  | @segment a pc seg mem atPC hCode _ _ hSucc =>
    have hseg : seg = idleSegment a := by rw [hCode]; rfl
    subst hseg; simp [idleSegment] at hSucc; subst hSucc
    by_cases hR : ∃ r < N, a = k24Int32Agent r
    · obtain ⟨r, hr, rfl⟩ := hR
      have hRok := hInv.rank_ok r hr; dsimp only at hRok; rw [atPC] at hRok
      have hTrEq : ∀ a', Trace.arrivals (List.filterMap Occurrence.event? (s.history ++ [.segment (k24Int32Agent r) ∅ ∅]))
          a' notifyBarrierCounter = s.trace.arrivals a' notifyBarrierCounter :=
        fun _ => k24_arrivals_append_nonBump (fun _ _ h => by simp [Occurrence.event?] at h)
      refine ⟨hInv.numRanks_eq, hInv.pending_nil, hInv.frame_other, ?_, ?_, ?_, ?_, ?_⟩
      · intro o ho p k m hAcc
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hInv.hist_owner o ho p k m hAcc
        · cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at hAcc
      · intro o ho a' b hEv hBar
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hInv.hist_bar o ho a' b hEv hBar
        · simp [Occurrence.event?] at hEv
      · intro o ho a' c cmp n m hEv
        simp only [List.mem_append, List.mem_singleton] at ho
        rcases ho with ho | rfl
        · exact hInv.hist_bar_wait o ho a' c cmp n m hEv
        · simp [Occurrence.event?] at hEv
      · intro b hb; dsimp only; rw [Function.update_of_ne (hb r hr)]; exact hInv.pc_inactive b hb
      · intro r' hr'
        by_cases hrr : r' = r
        · subst r'; dsimp only; simp only [Function.update_self, Machine.trace, idleSegment, hTrEq]
          cases pc with
          | zeroCtrl k0 =>
            simp only [k24Int32OptionALaunch, k24Int32Agent, hr', ↓reduceIte, k24Int32Next, hRok.1, Next.cursor]
            exact ⟨trivial, .zeroCtrl k0, by simp [hRok.1], hRok⟩
          | barrierWord t0 =>
            simp only [k24Int32OptionALaunch, k24Int32Agent, hr', ↓reduceIte, k24Int32Next, hRok.1, Next.cursor]
            exact ⟨trivial, .barrierWord t0, by simp [hRok.1], hRok⟩
          | barArrive =>
            simp only [k24Int32OptionALaunch, k24Int32Agent, hr', ↓reduceIte, k24Int32Next, Next.cursor]
            exact ⟨trivial, .barArrive, rfl, hRok⟩
          | barWait =>
            simp only [k24Int32OptionALaunch, k24Int32Agent, hr', ↓reduceIte, k24Int32Next, Next.cursor]
            exact ⟨trivial, .barWait, rfl, hRok⟩
          | done =>
            simp only [k24Int32OptionALaunch, k24Int32Agent, hr', ↓reduceIte, k24Int32Next, Next.cursor]
            exact hRok
        · have hne : k24Int32Agent r' ≠ k24Int32Agent r := fun h => hrr (k24Int32Agent_inj h)
          dsimp only; simp only [Function.update_of_ne hne, Machine.trace, idleSegment, hTrEq]
          exact hInv.rank_ok r' hr'
    · rw [hInv.pc_inactive a (fun r hr hEq => hR ⟨r, hr, hEq⟩)] at atPC; cases atPC
  | @fire a h tl cont final values atPC _ hFG =>
    by_cases hR : ∃ r < N, a = k24Int32Agent r
    · obtain ⟨r, hr, rfl⟩ := hR
      have hRok := hInv.rank_ok r hr; dsimp only at hRok; rw [atPC] at hRok
      obtain ⟨rfl, pc, hNx, hSt⟩ := hRok
      cases hFG with
      | cons _ _ _ hFire hRest =>
        cases hRest with
        | nil =>
          cases pc with
          | zeroCtrl k0 =>
            have hk0 : k0 < 4 * C * N := hSt.1
            simp only [k24Int32Next, hk0, ↓reduceIte, Next.emitGroup.injEq] at hNx
            obtain ⟨rfl, _, rfl⟩ := hNx
            cases hFire with
            | store =>
              have hTrEq : ∀ a', Trace.arrivals (List.filterMap Occurrence.event?
                  (s.history ++ [.issued (k24Int32Agent r) ⟨k24Int32Agent r, .access .store (k24Int32CtrlAddrAt N k0 r) .plain, .store (.of .int 0)⟩]))
                  a' notifyBarrierCounter = s.trace.arrivals a' notifyBarrierCounter :=
                fun _ => k24_arrivals_append_nonBump (fun _ _ h => by simp [Occurrence.event?] at h; obtain ⟨_, rfl⟩ := h; simp [Event.bump?])
              refine ⟨hInv.numRanks_eq, hInv.pending_nil, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro p hp
                have hne : p ≠ k24Int32CtrlAddrAt N k0 r := fun hEq => hp (hEq ▸ k24Int32CtrlAddrAt_region N k0 r)
                simpa [k24Int32OptionALaunch, canonicalCellWrites, DistState.putCell, hne] using hInv.frame_other p hp
              · intro o ho p k m hAcc
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_owner o ho p k m hAcc
                · simp only [Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                  obtain ⟨_, rfl, _⟩ := hAcc
                  exact ⟨r, hr, rfl, k24Int32CtrlAddrAt_space N k0 r⟩
              · intro o ho a' b hEv hBar
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar o ho a' b hEv hBar
                · simp [Occurrence.event?] at hEv
              · intro o ho a' c cmp n m hEv
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar_wait o ho a' c cmp n m hEv
                · simp [Occurrence.event?] at hEv
              · intro b hb; dsimp only; rw [Function.update_of_ne (hb r hr)]; exact hInv.pc_inactive b hb
              · intro r' hr'
                by_cases hrr : r' = r
                · subst r'; dsimp only; simp only [Function.update_self, Machine.trace, hTrEq]
                  have hUpd : ∀ j < k0 + 1,
                      (DistState.putCell s.mem (k24Int32CtrlAddrAt N k0 r) (.of .int 0)).cell (k24Int32CtrlAddrAt N j r) = .of .int 0 := by
                    intro j hj
                    by_cases hjk : j = k0
                    · subst hjk; simp [DistState.putCell]
                    · by_cases hAddr : k24Int32CtrlAddrAt N j r = k24Int32CtrlAddrAt N k0 r
                      · rw [hAddr]; simp [DistState.putCell]
                      · simp [DistState.putCell, hAddr]; exact hSt.2.2.1 j (by omega)
                  have hBS : ∀ t < N, (DistState.putCell s.mem (k24Int32CtrlAddrAt N k0 r) (.of .int 0)).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ =
                      σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := fun t ht => by
                    simp [DistState.putCell, Ne.symm (k24Int32CtrlAddrAt_ne_bs N k0 r r t)]; exact hSt.2.2.2 t ht
                  by_cases hNext : k0 + 1 < 4 * C * N
                  · rw [if_pos hNext]; exact ⟨hNext, hSt.2.1, hUpd, hBS⟩
                  · rw [if_neg hNext]
                    have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hr
                    rw [if_pos hN]
                    exact ⟨hN, hSt.2.1, fun j hj => hUpd j (by omega), fun _ ht => absurd ht (Nat.not_lt_zero _), fun t _ ht => hBS t ht⟩
                · have hne : k24Int32Agent r' ≠ k24Int32Agent r := fun h => hrr (k24Int32Agent_inj h)
                  have hNeGlob : ∀ p : Addr, p.space = .global r' → p ≠ k24Int32CtrlAddrAt N k0 r := by
                    intro p hp hEq; rw [hEq, k24Int32CtrlAddrAt_space] at hp; exact hrr (Space.global.inj hp.symm)
                  dsimp only; simp only [Function.update_of_ne hne, Machine.trace, hTrEq]
                  have hOld := hInv.rank_ok r' hr'; dsimp only at hOld
                  have hPres : ∀ pc', K24RankStateOk N C r' σ₀ s.mem (s.trace.arrivals (k24Int32Agent r') notifyBarrierCounter) pc' →
                      K24RankStateOk N C r' σ₀ (DistState.putCell s.mem (k24Int32CtrlAddrAt N k0 r) (.of .int 0))
                        (s.trace.arrivals (k24Int32Agent r') notifyBarrierCounter) pc' := by
                    intro pc' hp'
                    cases pc' <;> simp only [K24RankStateOk] at hp' ⊢
                    · exact ⟨hp'.1, hp'.2.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.2.1 j hj,
                        fun t ht => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2.2 t ht⟩
                    · exact ⟨hp'.1, hp'.2.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.2.1 j hj,
                        fun t ht n hn => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2.2.1 t ht n hn,
                        fun t h1 h2 => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2.2.2 t h1 h2⟩
                    · exact ⟨hp'.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.1 j hj,
                        fun t ht n hn => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2 t ht n hn⟩
                    · exact ⟨hp'.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.1 j hj,
                        fun t ht n hn => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2 t ht n hn⟩
                    · exact ⟨hp'.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.1 j hj,
                        fun t ht n hn => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2 t ht n hn⟩
                  cases hC : s.pc (k24Int32Agent r') with
                  | none =>
                    rw [hC] at hOld
                    exact ⟨hOld.1,
                      fun j hj => by simp only [k24Int32OptionALaunch, canonicalCellWrites]; rw [DistState.cell_putCell_ne _ (hNeGlob _ (k24Int32CtrlAddrAt_space N j r'))]; exact hOld.2.1 j hj,
                      fun t ht n hn => by simp only [k24Int32OptionALaunch, canonicalCellWrites]; rw [DistState.cell_putCell_ne _ (hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl)]; exact hOld.2.2 t ht n hn⟩
                  | some cur =>
                    rw [hC] at hOld
                    cases cur with
                    | ready pc' => exact hPres pc' hOld
                    | waiting h' tl' k' =>
                      obtain ⟨htl, pc', hNx', hOk'⟩ := hOld
                      exact ⟨htl, pc', hNx', hPres pc' hOk'⟩
          | barrierWord t0 =>
            have ht0 : t0 < N := hSt.1
            simp only [k24Int32Next, ht0, ↓reduceIte, Next.emitGroup.injEq] at hNx
            obtain ⟨rfl, _, rfl⟩ := hNx
            cases hFire with
            | discardAdd _ _ _ _ old hRead =>
              have hTrEq : ∀ a', Trace.arrivals (List.filterMap Occurrence.event?
                  (s.history ++ [.issued (k24Int32Agent r) ⟨k24Int32Agent r,
                    .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t0⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩]))
                  a' notifyBarrierCounter = s.trace.arrivals a' notifyBarrierCounter :=
                fun _ => k24_arrivals_append_nonBump (fun _ _ h => by
                  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨_, rfl⟩ := h; simp [Event.bump?, notifyBarrierCounter])
              refine ⟨hInv.numRanks_eq, hInv.pending_nil, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro p hp
                have hne : p ≠ ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ := fun hEq => hp (hEq ▸ Or.inr rfl)
                simpa [k24Int32OptionALaunch, canonicalCellWrites, DistState.putCell, hne] using hInv.frame_other p hp
              · intro o ho p k m hAcc
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_owner o ho p k m hAcc
                · simp only [Occurrence.access, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hAcc
                  obtain ⟨_, rfl, _⟩ := hAcc; exact ⟨r, hr, rfl, rfl⟩
              · intro o ho a' b hEv hBar
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar o ho a' b hEv hBar
                · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, Event.bump.injEq] at hEv
                  obtain ⟨_, rfl⟩ := hEv; simp [Counter.IsBarrier] at hBar
              · intro o ho a' c cmp n m hEv
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar_wait o ho a' c cmp n m hEv
                · simp [Occurrence.event?] at hEv
              · intro b hb; dsimp only; rw [Function.update_of_ne (hb r hr)]; exact hInv.pc_inactive b hb
              · intro r' hr'
                by_cases hrr : r' = r
                · subst r'; dsimp only; simp only [Function.update_self, Machine.trace, hTrEq]
                  have hCtrl : ∀ j < 4 * C * N,
                      (DistState.putCell s.mem ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ (.of .nat (old + 1))).cell (k24Int32CtrlAddrAt N j r) = .of .int 0 :=
                    fun j hj => by simp [DistState.putCell, k24Int32CtrlAddrAt_ne_bs N j r r t0]; exact hSt.2.2.1 j hj
                  have hDoneT : ∀ t' < t0 + 1, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat n →
                      (DistState.putCell s.mem ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ (.of .nat (old + 1))).cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat (n + 1) := by
                    intro t' ht' n hn
                    by_cases hEqT : t' = t0
                    · subst hEqT
                      have hCur := hSt.2.2.2.2 t' (le_refl _) ht0
                      simp only [Machine.count?, hCur, hn, MemCell.readAs_of_same, Option.some.injEq] at hRead
                      subst hRead; simp [DistState.putCell]
                    · simp [DistState.putCell, hEqT]; exact hSt.2.2.2.1 t' (by omega) n hn
                  by_cases hNext : t0 + 1 < N
                  · rw [if_pos hNext]
                    exact ⟨hNext, hSt.2.1, hCtrl, hDoneT, fun t' h1 h2 => by
                      simp only [k24Int32OptionALaunch, canonicalCellWrites]
                      rw [DistState.cell_putCell_ne _ (fun hEq => by injection hEq with _ _ ht; omega)]; exact hSt.2.2.2.2 t' (by omega) h2⟩
                  · rw [if_neg hNext]
                    exact ⟨hSt.2.1, hCtrl, fun t' ht' n hn => hDoneT t' (by omega) n hn⟩
                · have hne : k24Int32Agent r' ≠ k24Int32Agent r := fun h => hrr (k24Int32Agent_inj h)
                  have hNeGlob : ∀ p : Addr, p.space = .global r' → p ≠ ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ := by
                    intro p hp hEq; rw [hEq] at hp; exact hrr (Space.global.inj hp.symm)
                  dsimp only; simp only [Function.update_of_ne hne, Machine.trace, hTrEq]
                  have hOld := hInv.rank_ok r' hr'; dsimp only at hOld
                  have hPres : ∀ pc', K24RankStateOk N C r' σ₀ s.mem (s.trace.arrivals (k24Int32Agent r') notifyBarrierCounter) pc' →
                      K24RankStateOk N C r' σ₀ (DistState.putCell s.mem ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ (.of .nat (old + 1)))
                        (s.trace.arrivals (k24Int32Agent r') notifyBarrierCounter) pc' := by
                    intro pc' hp'
                    cases pc' <;> simp only [K24RankStateOk] at hp' ⊢
                    · exact ⟨hp'.1, hp'.2.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.2.1 j hj,
                        fun t ht => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2.2 t ht⟩
                    · exact ⟨hp'.1, hp'.2.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.2.1 j hj,
                        fun t ht n hn => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2.2.1 t ht n hn,
                        fun t h1 h2 => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2.2.2 t h1 h2⟩
                    · exact ⟨hp'.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.1 j hj,
                        fun t ht n hn => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2 t ht n hn⟩
                    · exact ⟨hp'.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.1 j hj,
                        fun t ht n hn => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2 t ht n hn⟩
                    · exact ⟨hp'.1, fun j hj => by simp [DistState.putCell, hNeGlob _ (k24Int32CtrlAddrAt_space N j r')]; exact hp'.2.1 j hj,
                        fun t ht n hn => by simp [DistState.putCell, hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl]; exact hp'.2.2 t ht n hn⟩
                  cases hC : s.pc (k24Int32Agent r') with
                  | none =>
                    rw [hC] at hOld
                    exact ⟨hOld.1,
                      fun j hj => by simp only [k24Int32OptionALaunch, canonicalCellWrites]; rw [DistState.cell_putCell_ne _ (hNeGlob _ (k24Int32CtrlAddrAt_space N j r'))]; exact hOld.2.1 j hj,
                      fun t ht n hn => by simp only [k24Int32OptionALaunch, canonicalCellWrites]; rw [DistState.cell_putCell_ne _ (hNeGlob ⟨.global r', ⟨"barrier_signal"⟩, t⟩ rfl)]; exact hOld.2.2 t ht n hn⟩
                  | some cur =>
                    rw [hC] at hOld
                    cases cur with
                    | ready pc' => exact hPres pc' hOld
                    | waiting h' tl' k' =>
                      obtain ⟨htl, pc', hNx', hOk'⟩ := hOld
                      exact ⟨htl, pc', hNx', hPres pc' hOk'⟩
          | barArrive =>
            simp only [k24Int32Next, Next.emitGroup.injEq] at hNx
            obtain ⟨rfl, _, rfl⟩ := hNx
            cases hFire with
            | bump _ _ old _ =>
              refine ⟨hInv.numRanks_eq, hInv.pending_nil, hInv.frame_other, ?_, ?_, ?_, ?_, ?_⟩
              · intro o ho p k m hAcc
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_owner o ho p k m hAcc
                · simp [Occurrence.access, Event.accesses, Bump.accesses, notifyBarrierCounter] at hAcc
              · intro o ho a' b hEv hBar
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar o ho a' b hEv hBar
                · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, Event.bump.injEq] at hEv
                  obtain ⟨rfl, rfl⟩ := hEv; exact ⟨r, hr, rfl, rfl⟩
              · intro o ho a' c cmp n m hEv
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar_wait o ho a' c cmp n m hEv
                · simp [Occurrence.event?] at hEv
              · intro b hb; dsimp only; rw [Function.update_of_ne (hb r hr)]; exact hInv.pc_inactive b hb
              · intro r' hr'
                by_cases hrr : r' = r
                · subst r'; dsimp only; simp only [Function.update_self, Machine.trace, k24_arrivals_append_bump, ↓reduceIte]
                  have hA0 : Trace.arrivals (List.filterMap Occurrence.event? s.history) (k24Int32Agent r) notifyBarrierCounter = 0 := hSt.1
                  exact ⟨by rw [hA0], hSt.2.1, hSt.2.2⟩
                · have hne : k24Int32Agent r ≠ k24Int32Agent r' := fun h => hrr (k24Int32Agent_inj h).symm
                  dsimp only; simp only [Function.update_of_ne hne.symm, Machine.trace, k24_arrivals_append_bump, if_neg hne, Nat.add_zero]
                  exact hInv.rank_ok r' hr'
          | barWait =>
            simp only [k24Int32Next, Next.emitGroup.injEq] at hNx
            obtain ⟨rfl, _, rfl⟩ := hNx
            cases hFire with
            | wait _ _ _ _ _ _ _ _ =>
              have hTrEq : ∀ a', Trace.arrivals (List.filterMap Occurrence.event?
                  (s.history ++ [.issued (k24Int32Agent r) ⟨k24Int32Agent r, .wait notifyBarrierCounter .ge N (.atomic .sys .acquire), .noValue⟩]))
                  a' notifyBarrierCounter = s.trace.arrivals a' notifyBarrierCounter :=
                fun _ => k24_arrivals_append_nonBump (fun _ _ h => by simp [Occurrence.event?] at h; obtain ⟨_, rfl⟩ := h; simp [Event.bump?])
              refine ⟨hInv.numRanks_eq, hInv.pending_nil, hInv.frame_other, ?_, ?_, ?_, ?_, ?_⟩
              · intro o ho p k m hAcc
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_owner o ho p k m hAcc
                · simp [Occurrence.access, Event.accesses, notifyBarrierCounter] at hAcc
              · intro o ho a' b hEv hBar
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar o ho a' b hEv hBar
                · simp [Occurrence.event?] at hEv
              · intro o ho a' c cmp n m hEv
                simp only [List.mem_append, List.mem_singleton] at ho
                rcases ho with ho | rfl
                · exact hInv.hist_bar_wait o ho a' c cmp n m hEv
                · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, Event.wait.injEq] at hEv
                  obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := hEv; exact ⟨r, hr, rfl, rfl, rfl, rfl, rfl⟩
              · intro b hb; dsimp only; rw [Function.update_of_ne (hb r hr)]; exact hInv.pc_inactive b hb
              · intro r' hr'
                by_cases hrr : r' = r
                · subst r'; dsimp only; simp only [Function.update_self, Machine.trace, hTrEq]; exact hSt
                · have hne : k24Int32Agent r' ≠ k24Int32Agent r := fun h => hrr (k24Int32Agent_inj h)
                  dsimp only; simp only [Function.update_of_ne hne, Machine.trace, hTrEq]; exact hInv.rank_ok r' hr'
          | done => simp [k24Int32Next] at hNx
    · rw [hInv.pc_inactive a (fun r hr hEq => hR ⟨r, hr, hEq⟩)] at atPC; cases atPC
  | @deliver pre post o b old hP =>
    rw [hInv.pending_nil] at hP; cases pre with | nil => cases hP | cons _ _ => cases hP

private theorem k24Int32Inv_run (N C : Nat) (σ₀ : DistState) {sched : Schedule} {f : Config K24Int32PC}
    (hRun : Run (k24Int32OptionALaunch N C) ((k24Int32OptionALaunch N C).initial σ₀) sched f) :
    K24Int32Inv N C σ₀ f := by
  have hGo : ∀ {s g : Config K24Int32PC} {sc : Schedule},
      Run (k24Int32OptionALaunch N C) s sc g → K24Int32Inv N C σ₀ s → K24Int32Inv N C σ₀ g := by
    intro s g sc hR hI
    induction hR with
    | nil => exact hI
    | cons hSt _ ih => exact ih (k24Int32Inv_step N C σ₀ hI hSt)
  exact hGo hRun (k24Int32Inv_init N C σ₀)

private theorem k24IdleSegment_sound (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h p _
    cases h; rfl
  · intro s s' h
    cases h
    exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ localEq
    refine ⟨rfl, rfl, ?_⟩
    intro u h
    cases h
    exact ⟨t, rfl, fun _ hp => False.elim hp, localEq⟩

theorem k24Int32OptionA_soundLaunch (N C : Nat) :
    SoundLaunch (k24Int32OptionALaunch N C) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ := k24IdleSegment_sound a
  pidLength a c hS hC := by
    simp only [k24Int32OptionALaunch] at hS ⊢
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp at hS
    | group ct g =>
      cases ct with | mk r blk =>
      cases blk with
      | nil => simp at hS
      | cons bx rest =>
        cases rest with
        | cons _ _ => simp at hS
        | nil =>
          cases bx with
          | succ _ => simp at hS
          | zero =>
            cases g with
            | succ _ => simp at hS
            | zero =>
              simp [Agent.cta?] at hC; subst hC; rfl
  groups a pc σ h t k hNext := by
    simp only [k24Int32OptionALaunch] at hNext
    cases a with
    | rank _ | cta _ | thread _ _ _ => simp at hNext
    | group ct g =>
      cases ct with | mk r blk =>
      cases blk with
      | nil => simp at hNext
      | cons bx rest =>
        cases rest with
        | cons _ _ => simp at hNext
        | nil =>
          cases bx with
          | succ _ => simp at hNext
          | zero =>
            cases g with
            | succ _ => simp at hNext
            | zero =>
              dsimp only at hNext; split_ifs at hNext with hr
              cases pc <;> simp only [k24Int32Next] at hNext
              all_goals (try split_ifs at hNext) <;> cases hNext
              all_goals exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _⟩
  nestedPath σ₀ sched f hRun x hx y hy a hxa hya := by
    have hOwn : ∀ o ∈ f.history, ∀ a', o.program? = some a' → o.owner = a' := by
      have hGo : ∀ {s g : Config K24Int32PC} {sc : Schedule},
          Run (k24Int32OptionALaunch N C) s sc g → K24Int32Inv N C σ₀ s →
          (∀ o ∈ s.history, ∀ a', o.program? = some a' → o.owner = a') →
          ∀ o ∈ g.history, ∀ a', o.program? = some a' → o.owner = a' := by
        intro s g sc hR hI hIn
        induction hR with
        | nil => exact hIn
        | cons hSt _ ih =>
          apply ih (k24Int32Inv_step N C σ₀ hI hSt)
          intro o ho a' hap
          cases hSt with
          | segment =>
            simp only [List.mem_append, List.mem_singleton] at ho
            rcases ho with ho | rfl
            · exact hIn o ho a' hap
            · simp [Occurrence.program?, Occurrence.owner] at hap ⊢; exact hap
          | @fire af hf tlf kf _ _ atPC _ hFG =>
            by_cases hR' : ∃ r < N, af = k24Int32Agent r
            · obtain ⟨r, hr, rfl⟩ := hR'
              have hRok := hI.rank_ok r hr; dsimp only at hRok; rw [atPC] at hRok
              obtain ⟨rfl, pc', hNx', _⟩ := hRok
              cases hFG with
              | cons _ _ _ _ hRest =>
                cases hRest with
                | nil =>
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hIn o ho a' hap
                  · simp [Occurrence.program?] at hap; subst hap
                    cases pc' <;> simp only [k24Int32Next] at hNx'
                    all_goals (try split_ifs at hNx') <;> cases hNx' <;> rfl
            · rw [hI.pc_inactive af (fun r hr hE => hR' ⟨r, hr, hE⟩)] at atPC; cases atPC
          | @deliver pre _ _ _ _ hP => rw [hI.pending_nil] at hP; cases pre <;> cases hP
      exact hGo hRun (k24Int32Inv_init N C σ₀) (fun _ h => nomatch h)
    rw [hOwn x hx a hxa, hOwn y hy a hya]
    exact Or.inl (agent_within_self a)
  uniqueThreadPath σ₀ sched f hRun x hx y hy c g t hxo _ a b hxa _ := by
    have hNotThr : ∀ o ∈ f.history, ∀ c g t, o.owner ≠ .thread c g t := by
      have hGo : ∀ {s g0 : Config K24Int32PC} {sc : Schedule},
          Run (k24Int32OptionALaunch N C) s sc g0 → K24Int32Inv N C σ₀ s →
          (∀ o ∈ s.history, ∀ c g t, o.owner ≠ .thread c g t) →
          ∀ o ∈ g0.history, ∀ c g t, o.owner ≠ .thread c g t := by
        intro s g0 sc hR hI hIn
        induction hR with
        | nil => exact hIn
        | cons hSt _ ih =>
          apply ih (k24Int32Inv_step N C σ₀ hI hSt)
          intro o ho c' g' t'
          cases hSt with
          | @segment a' _ _ _ atPC _ _ _ _ =>
            by_cases hR' : ∃ r < N, a' = k24Int32Agent r
            · obtain ⟨r, _, rfl⟩ := hR'
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hIn o ho c' g' t'
              · simp [Occurrence.owner, k24Int32Agent]
            · rw [hI.pc_inactive a' (fun r hr hE => hR' ⟨r, hr, hE⟩)] at atPC; cases atPC
          | @fire a' _ _ _ _ _ atPC _ hFG =>
            by_cases hR' : ∃ r < N, a' = k24Int32Agent r
            · obtain ⟨r, hr, rfl⟩ := hR'
              have hRok := hI.rank_ok r hr; dsimp only at hRok; rw [atPC] at hRok
              obtain ⟨rfl, pc', hNx', _⟩ := hRok
              cases hFG with
              | cons _ _ _ _ hRest =>
                cases hRest with
                | nil =>
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hIn o ho c' g' t'
                  · cases pc' <;> simp only [k24Int32Next] at hNx'
                    all_goals (try split_ifs at hNx') <;> cases hNx' <;> simp [Occurrence.owner, k24Int32Agent]
            · rw [hI.pc_inactive a' (fun r hr hE => hR' ⟨r, hr, hE⟩)] at atPC; cases atPC
          | @deliver pre _ _ _ _ hP => rw [hI.pending_nil] at hP; cases pre <;> cases hP
      exact hGo hRun (k24Int32Inv_init N C σ₀) (fun _ h => nomatch h)
    exact absurd hxo (hNotThr x hx c g t)
  rosters σ₀ sched f hRun := by
    -- Induction along `hRun`: every barrier arrival happens at arrival count `0`, and every barrier
    -- wait happens at arrival count `1` with threshold `N = 1 * (k24Int32Roster N).length`.
    have hGo : ∀ {s g : Config K24Int32PC} {sc : Schedule},
        Run (k24Int32OptionALaunch N C) s sc g → K24Int32Inv N C σ₀ s →
        RosterDiscipline (k24Int32OptionALaunch N C) s.trace →
        RosterDiscipline (k24Int32OptionALaunch N C) g.trace := by
      intro s g sc hR hI hRD
      induction hR with
      | nil => exact hRD
      | @cons s0 s1 g0 ch0 sc0 hSt _ ih =>
        apply ih (k24Int32Inv_step N C σ₀ hI hSt)
        cases hSt with
        | @segment a pc seg mem _ _ _ _ _ =>
          let nextCfg : Config K24Int32PC :=
            { mem := mem
              pending := s0.pending
              history := s0.history ++ [Occurrence.segment a (seg.reads s0.mem) (seg.writes s0.mem)]
              pc := Function.update s0.pc a (((k24Int32OptionALaunch N C).program a).next pc s0.mem).cursor }
          have hTr : nextCfg.trace = s0.trace := by
            simp [nextCfg, Machine.trace, List.filterMap_append, Occurrence.event?]
          simpa [nextCfg, hTr] using hRD
        | @deliver pre _ _ _ _ hP => rw [hI.pending_nil] at hP; cases pre <;> cases hP
        | @fire a h tl k final values atPC _ hFG =>
          by_cases hR' : ∃ r < N, a = k24Int32Agent r
          · obtain ⟨r, hr, rfl⟩ := hR'
            have hRok := hI.rank_ok r hr; dsimp only at hRok; rw [atPC] at hRok
            obtain ⟨rfl, pc', hNx', hSt'⟩ := hRok
            cases hFG with
            | cons _ _ _ _ hRest =>
              cases hRest with
              | nil =>
                intro pre x post hEq c hc
                have hTrEq : s0.trace ++ [(h.actor, h.event)] = pre ++ x :: post := by
                  simpa [Machine.trace, List.filterMap_append, List.filterMap_cons, List.filterMap_nil, Occurrence.event?] using hEq
                cases post with
                | cons y ys =>
                  have hDrop : s0.trace = pre ++ x :: (y :: ys).dropLast := by
                    have h1 := congrArg List.dropLast hTrEq
                    simpa [List.dropLast_append_of_ne_nil, List.append_assoc] using h1
                  exact hRD pre x (y :: ys).dropLast hDrop c hc
                | nil =>
                  have hTrEq' : s0.trace ++ [(h.actor, h.event)] = pre ++ [x] := by simpa using hTrEq
                  have hPre : s0.trace = pre := List.append_inj_left' hTrEq' rfl
                  have hxEq : x = (h.actor, h.event) := by
                    have hR2 := List.append_inj_right' hTrEq' rfl
                    exact (List.cons.inj hR2).1.symm
                  subst hxEq; subst hPre
                  cases pc' with
                  | zeroCtrl j =>
                    have hj : j < 4 * C * N := hSt'.1
                    simp only [k24Int32Next, hj, ↓reduceIte] at hNx'; cases hNx'
                    exact ⟨fun b hb _ => by simp [Event.bump?] at hb, fun _ _ _ _ hw _ => by cases hw⟩
                  | barrierWord t =>
                    have ht : t < N := hSt'.1
                    simp only [k24Int32Next, ht, ↓reduceIte] at hNx'; cases hNx'
                    exact ⟨fun b hb hc' => by simp [Event.bump?] at hb; subst hb; subst hc'; simp [Counter.IsBarrier] at hc,
                      fun _ _ _ _ hw _ => by cases hw⟩
                  | barArrive =>
                    simp only [k24Int32Next] at hNx'; cases hNx'
                    refine ⟨fun b hb hc' => ?_, fun _ _ _ _ hw _ => by cases hw⟩
                    simp only [Event.bump?, Option.some.injEq] at hb; subst hb; subst hc'
                    exact ⟨k24Int32Roster N, .atomic .sys .release, by simp [k24Int32OptionALaunch],
                      k24Int32Roster_nodup N, rfl, mem_k24Int32Roster hr, rfl, Or.inl hSt'.1⟩
                  | barWait =>
                    simp only [k24Int32Next] at hNx'; cases hNx'
                    refine ⟨fun b hb _ => by simp [Event.bump?] at hb, fun cmp n m members hw hRos => ?_⟩
                    cases hw
                    simp only [k24Int32OptionALaunch, ↓reduceIte, Option.some.injEq] at hRos; subst hRos
                    exact ⟨mem_k24Int32Roster hr, rfl, by rw [hSt'.1]; omega, by rw [hSt'.1, Nat.one_mul, k24Int32Roster_length]⟩
                  | done => simp [k24Int32Next] at hNx'
          · rw [hI.pc_inactive a (fun r hr hE => hR' ⟨r, hr, hE⟩)] at atPC; cases atPC
    exact hGo hRun (k24Int32Inv_init N C σ₀) (fun pre x _ hEq => by simp [Launch.initial, Machine.trace] at hEq)

theorem k24Int32OptionA_drf (N C : Nat) (σ₀ : DistState) :
    DRF (k24Int32OptionALaunch N C) σ₀ := by
  intro sched f hRun ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hAccX, hAccY, _, _, hNoHB⟩
  have hInv := k24Int32Inv_run N C σ₀ hRun
  obtain ⟨r1, hr1, hxProg, hxSp⟩ := hInv.hist_owner x (List.mem_of_getElem? hxi) p k m hAccX
  obtain ⟨r2, hr2, hyProg, hySp⟩ := hInv.hist_owner y (List.mem_of_getElem? hyj) p k' m' hAccY
  have hrEq : r1 = r2 := Space.global.inj (hxSp.symm.trans hySp)
  subst hrEq
  exact hNoHB (.single ⟨x, y, hxi, hyj, hij, Or.inl ⟨k24Int32Agent r1, hxProg, hyProg⟩⟩)

theorem k24Int32OptionA_noFault (N C : Nat) (σ₀ : DistState) (hCnt : K24BarrierCounting N σ₀)
    {sched : Schedule} {f : Config K24Int32PC}
    (hRun : Run (k24Int32OptionALaunch N C) ((k24Int32OptionALaunch N C).initial σ₀) sched f) :
    ¬ Fault (k24Int32OptionALaunch N C) f := by
  intro hFault
  have hInv := k24Int32Inv_run N C σ₀ hRun
  have hNoIF : ∀ p : Addr, ¬ InFlight f.toMachine.trace p := by
    intro p ⟨t, hP, _⟩
    have hNoI : ∀ o ∈ f.history, ∀ a' tr, o.event? ≠ some (a', .initiate tr) := by
      have hGoI : ∀ {s0 g0 : Config K24Int32PC} {sc0 : Schedule},
          Run (k24Int32OptionALaunch N C) s0 sc0 g0 → K24Int32Inv N C σ₀ s0 →
          (∀ o' ∈ s0.history, ∀ a'' tr', o'.event? ≠ some (a'', .initiate tr')) →
          ∀ o' ∈ g0.history, ∀ a'' tr', o'.event? ≠ some (a'', .initiate tr') := by
        intro s0 g0 sc0 hR0 hI0 hIn0
        induction hR0 with
        | nil => exact hIn0
        | cons hSt _ ih0 =>
          apply ih0 (k24Int32Inv_step N C σ₀ hI0 hSt)
          intro o' ho' a'' tr'
          cases hSt with
          | segment =>
            simp only [List.mem_append, List.mem_singleton] at ho'
            rcases ho' with ho' | rfl
            · exact hIn0 o' ho' a'' tr'
            · simp [Occurrence.event?]
          | @fire a'' _ _ _ _ _ atPC' _ hFG' =>
            by_cases hR'' : ∃ r'' < N, a'' = k24Int32Agent r''
            · obtain ⟨r'', hr'', hEqA⟩ := hR''; subst hEqA
              have hRok' := hI0.rank_ok r'' hr''; dsimp only at hRok'; rw [atPC'] at hRok'
              obtain ⟨rfl, pc', hNx', _⟩ := hRok'
              cases hFG' with
              | cons _ _ _ _ hRest' =>
                cases hRest' with
                | nil =>
                  simp only [List.mem_append, List.mem_singleton] at ho'
                  rcases ho' with ho' | rfl
                  · exact hIn0 o' ho' a'' tr'
                  · cases pc' <;> simp only [k24Int32Next] at hNx'
                    all_goals (try split_ifs at hNx') <;> cases hNx' <;> simp [Occurrence.event?]
            · rw [hI0.pc_inactive _ (fun r'' hr'' hE => hR'' ⟨r'', hr'', hE⟩)] at atPC'; cases atPC'
          | @deliver pre _ _ _ _ hP => rw [hI0.pending_nil] at hP; cases pre <;> cases hP
      exact hGoI hRun (k24Int32Inv_init N C σ₀) (fun _ h => nomatch h)
    have hZero : (f.toMachine.trace.countP (fun x => decide (x.2 = .initiate t))) = 0 := by
      rw [List.countP_eq_zero]
      intro x hx
      simp only [Machine.trace, List.mem_filterMap] at hx
      obtain ⟨o, ho, hEv⟩ := hx
      simp only [decide_eq_true_eq]
      intro hEq
      rcases x with ⟨a', e'⟩
      dsimp only at hEq; subst hEq
      exact hNoI o ho a' t hEv
    unfold Transfer.pending at hP
    rw [hZero] at hP; omega
  have hNoPF : ∀ x : Emission, ¬ PendingFence f.toMachine x := fun _ => by
    simp [PendingFence, PendingArrival, hInv.pending_nil]
  rcases hFault with ⟨a, cur, hAt, hNoStep, hNoBlock⟩ | ⟨o, ho, _⟩
  · cases cur with
    | ready pc =>
      exact hNoStep ⟨_, step.segment hAt rfl rfl (fun _ hp => by simp [k24Int32OptionALaunch, idleSegment] at hp) rfl⟩
    | waiting h tl cont =>
      by_cases hR : ∃ r < N, a = k24Int32Agent r
      · obtain ⟨r, hr, rfl⟩ := hR
        have hRok := hInv.rank_ok r hr; dsimp only at hRok; rw [hAt] at hRok
        obtain ⟨rfl, pc, hNx, hSt⟩ := hRok
        cases pc with
        | zeroCtrl j =>
          have hj : j < 4 * C * N := hSt.1
          simp only [k24Int32Next, hj, ↓reduceIte, Next.emitGroup.injEq] at hNx
          obtain ⟨rfl, _, rfl⟩ := hNx
          exact hNoStep ⟨_, step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
            (FireGroup.cons
              (fun _ _ _ hm => by simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [AccessibleAt, Accessible, k24Int32CtrlAddrAt_space, k24Int32Agent, Agent.rankOf])
              (fun _ p _ _ => hNoIF p) (hNoPF _) (Fire.store _ _ _ _) (FireGroup.nil _))⟩
        | barrierWord t =>
          have ht : t < N := hSt.1
          simp only [k24Int32Next, ht, ↓reduceIte, Next.emitGroup.injEq] at hNx
          obtain ⟨rfl, _, rfl⟩ := hNx
          obtain ⟨old, hOld⟩ := hCnt r t hr ht
          have hCur : f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat old :=
            (hSt.2.2.2.2 t (le_refl _) ht).trans hOld
          exact hNoStep ⟨_, step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
            (FireGroup.cons
              (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [AccessibleAt, Accessible, k24Int32Agent, Agent.rankOf])
              (fun _ p _ _ => hNoIF p) (hNoPF _)
              (Fire.discardAdd _ _ _ _ old (by simp [Machine.count?, hCur, MemCell.readAs_of_same]))
              (FireGroup.nil _))⟩
        | barArrive =>
          simp only [k24Int32Next, Next.emitGroup.injEq] at hNx
          obtain ⟨rfl, _, rfl⟩ := hNx
          exact hNoStep ⟨_, step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
            (FireGroup.cons
              (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm)
              (fun _ p _ _ => hNoIF p) (hNoPF _)
              (Fire.bump _ _ _ (fun _ => rfl))
              (FireGroup.nil _))⟩
        | barWait =>
          simp only [k24Int32Next, Next.emitGroup.injEq] at hNx
          obtain ⟨rfl, _, rfl⟩ := hNx
          have hAcc : (Event.wait notifyBarrierCounter .ge N (.atomic .sys .acquire)).AccessibleBy
              (k24Int32OptionALaunch N C).symm (k24Int32Agent r) :=
            fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm
          let curVal := Counter.value (k24Int32OptionALaunch N C).initialCount f.trace notifyBarrierCounter
          by_cases hEn : Cmp.ge.holds curVal N
          · exact hNoStep ⟨_, step.fire hAt (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
              (FireGroup.cons hAcc (fun _ p _ _ => hNoIF p) (hNoPF _)
                (Fire.wait _ _ _ _ _ curVal rfl hEn) (FireGroup.nil _))⟩
          · exact hNoBlock ⟨fun x hx => by simp at hx; subst hx; exact agent_within_self _,
              [], _, [], f.toMachine, [], rfl, FireGroup.nil _,
              ⟨hAcc, fun _ p _ _ => hNoIF p,
                Or.inr ⟨notifyBarrierCounter, .ge, N, .atomic .sys .acquire, curVal, rfl, rfl, rfl, hEn⟩⟩⟩
        | done => simp [k24Int32Next] at hNx
      · rw [hInv.pc_inactive a (fun r hr hE => hR ⟨r, hr, hE⟩)] at hAt; cases hAt
  · rw [hInv.pending_nil] at ho; cases ho

private def k24PCRem (N C : Nat) : K24Int32PC → Nat
  | .zeroCtrl k => 4 * C * N - k + N + 3
  | .barrierWord t => N - t + 3
  | .barArrive => 3
  | .barWait => 2
  | .done => 1

private theorem runTrans {P : Type} {l : Launch P} {a b c : Config P} {s1 s2 : Schedule}
    (h1 : Run l a s1 b) (h2 : Run l b s2 c) : Run l a (s1 ++ s2) c := by
  induction h1 with
  | nil => exact h2
  | cons st _ ih => exact .cons st (ih h2)

private noncomputable def k24CurRem (N C r : Nat) : Option (Cursor K24Int32PC) → Nat
  | none => 0
  | some (.ready pc) => 2 * k24PCRem N C pc
  | some (.waiting h [] k) =>
    letI := Classical.propDecidable
    if hEx : ∃ pc, (∀ j, pc = .zeroCtrl j → j < 4 * C * N) ∧ k24Int32Next N C r pc = .emitGroup h [] k then
      2 * k24PCRem N C (Classical.choose hEx) - 1
    else 0
  | some (.waiting _ (_ :: _) _) => 0

private theorem k24PCRem_eq_of_emit {N C r : Nat} {pc₁ pc₂ : K24Int32PC} {h : Emission} {k : List (Option MemCell) → K24Int32PC}
    (h1 : k24Int32Next N C r pc₁ = .emitGroup h [] k)
    (h2 : k24Int32Next N C r pc₂ = .emitGroup h [] k)
    (hk1 : ∀ j, pc₁ = .zeroCtrl j → j < 4 * C * N)
    (hk2 : ∀ j, pc₂ = .zeroCtrl j → j < 4 * C * N) :
    k24PCRem N C pc₁ = k24PCRem N C pc₂ := by
  have hEq := h1.trans h2.symm
  cases pc₁ with
  | zeroCtrl j1 =>
    have hj1 := hk1 j1 rfl
    simp only [k24Int32Next, hj1, ↓reduceIte] at h1 hEq
    cases pc₂ with
    | zeroCtrl j2 =>
      have hj2 := hk2 j2 rfl
      dsimp only [k24Int32Next] at hEq
      simp only [hj2, ↓reduceIte, Next.emitGroup.injEq] at hEq
      have hFun := congrArg (fun f => f []) hEq.2.2
      by_cases hn1 : j1 + 1 < 4 * C * N <;> by_cases hn2 : j2 + 1 < 4 * C * N
      · rw [if_pos hn1, if_pos hn2] at hFun; cases hFun; rfl
      · rw [if_pos hn1, if_neg hn2] at hFun; by_cases h0 : 0 < N <;> simp [h0] at hFun
      · rw [if_neg hn1, if_pos hn2] at hFun; by_cases h0 : 0 < N <;> simp [h0] at hFun
      · have : j1 = j2 := by omega
        subst this; rfl
    | barrierWord t2 => dsimp only [k24Int32Next] at hEq; split_ifs at hEq <;> cases hEq
    | barArrive | barWait | done => dsimp only [k24Int32Next] at hEq; cases hEq
  | barrierWord t1 =>
    simp only [k24Int32Next] at h1 hEq
    by_cases ht1 : t1 < N
    · rw [if_pos ht1] at h1 hEq
      cases pc₂ with
      | zeroCtrl j2 => have hj2 := hk2 j2 rfl; dsimp only [k24Int32Next] at hEq; simp only [hj2, ↓reduceIte] at hEq; cases hEq
      | barrierWord t2 =>
        dsimp only [k24Int32Next] at hEq
        by_cases ht2 : t2 < N
        · rw [if_pos ht2] at hEq
          simp only [Next.emitGroup.injEq] at hEq
          have hEm := hEq.1
          injection hEm with _ hEv _
          injection hEv with hBp
          injection hBp with hCtr
          injection hCtr with hAd
          injection hAd with _ _ htEq
          subst htEq; rfl
        · rw [if_neg ht2] at hEq; cases hEq
      | barArrive | barWait | done => dsimp only [k24Int32Next] at hEq; cases hEq
    · rw [if_neg ht1] at h1; cases h1
  | barArrive =>
    simp only [k24Int32Next] at hEq
    cases pc₂ <;> dsimp only [k24Int32Next] at hEq <;> (try split_ifs at hEq) <;> cases hEq
    rfl
  | barWait =>
    simp only [k24Int32Next] at hEq
    cases pc₂ <;> dsimp only [k24Int32Next] at hEq <;> (try split_ifs at hEq) <;> cases hEq
    rfl
  | done => simp [k24Int32Next] at h1

private theorem k24CurRem_emit (N C r : Nat) (pc : K24Int32PC) (h : Emission) (k : List (Option MemCell) → K24Int32PC)
    (hNx : k24Int32Next N C r pc = .emitGroup h [] k)
    (hk : ∀ j, pc = .zeroCtrl j → j < 4 * C * N) :
    k24CurRem N C r (some (.waiting h [] k)) = 2 * k24PCRem N C pc - 1 := by
  simp only [k24CurRem]
  have hEx : ∃ p0, (∀ j, p0 = .zeroCtrl j → j < 4 * C * N) ∧ k24Int32Next N C r p0 = .emitGroup h [] k := ⟨pc, hk, hNx⟩
  rw [dif_pos hEx]
  have hEq := k24PCRem_eq_of_emit (Classical.choose_spec hEx).2 hNx (Classical.choose_spec hEx).1 hk
  rw [hEq]

theorem k24Int32OptionA_canCompleteFromEveryPrefix (N C : Nat) (σ₀ : DistState)
    (hCnt : K24BarrierCounting N σ₀) :
    CanCompleteFromEveryPrefix (k24Int32OptionALaunch N C) σ₀ := by
  intro sched s hRun
  let tot := fun (cfg : Config K24Int32PC) => ∑ r : Fin N, k24CurRem N C r.val (cfg.pc (k24Int32Agent r.val))
  suffices hGo : ∀ (n : Nat) (cfg : Config K24Int32PC) (sc : Schedule),
      Run (k24Int32OptionALaunch N C) ((k24Int32OptionALaunch N C).initial σ₀) sc cfg →
      tot cfg = n →
      ∃ sc' f, Run (k24Int32OptionALaunch N C) cfg sc' f ∧ Dist.Complete f from
    hGo (tot s) s sched hRun rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro cfg sc hR hTot
    have hInv := k24Int32Inv_run N C σ₀ hR
    have hNoPend : ∀ x : Emission, ∀ kk p m, (kk, p, m) ∈ x.event.accesses → ¬ InFlight cfg.toMachine.trace p := by
      intro x kk p m _ ⟨t, hP, _⟩
      -- No `.initiate` exists in `cfg.history`
      have hNoI : ∀ o ∈ cfg.history, ∀ a' tr, o.event? ≠ some (a', .initiate tr) := by
        have hGoI : ∀ {s0 g0 : Config K24Int32PC} {sc0 : Schedule},
            Run (k24Int32OptionALaunch N C) s0 sc0 g0 → K24Int32Inv N C σ₀ s0 →
            (∀ o' ∈ s0.history, ∀ a'' tr', o'.event? ≠ some (a'', .initiate tr')) →
            ∀ o' ∈ g0.history, ∀ a'' tr', o'.event? ≠ some (a'', .initiate tr') := by
          intro s0 g0 sc0 hR0 hI0 hIn0
          induction hR0 with
          | nil => exact hIn0
          | cons hSt _ ih0 =>
            apply ih0 (k24Int32Inv_step N C σ₀ hI0 hSt)
            intro o' ho' a'' tr'
            cases hSt with
            | segment =>
              simp only [List.mem_append, List.mem_singleton] at ho'
              rcases ho' with ho' | rfl
              · exact hIn0 o' ho' a'' tr'
              · simp [Occurrence.event?]
            | @fire a'' _ _ _ _ _ atPC' _ hFG' =>
              by_cases hR'' : ∃ r'' < N, a'' = k24Int32Agent r''
              · obtain ⟨r'', hr'', hEqA⟩ := hR''; subst hEqA
                have hRok' := hI0.rank_ok r'' hr''; dsimp only at hRok'; rw [atPC'] at hRok'
                obtain ⟨rfl, pc', hNx', _⟩ := hRok'
                cases hFG' with
                | cons _ _ _ _ hRest' =>
                  cases hRest' with
                  | nil =>
                    simp only [List.mem_append, List.mem_singleton] at ho'
                    rcases ho' with ho' | rfl
                    · exact hIn0 o' ho' a'' tr'
                    · cases pc' <;> simp only [k24Int32Next] at hNx'
                      all_goals (try split_ifs at hNx') <;> cases hNx' <;> simp [Occurrence.event?]
              · rw [hI0.pc_inactive _ (fun r'' hr'' hE => hR'' ⟨r'', hr'', hE⟩)] at atPC'; cases atPC'
            | @deliver pre _ _ _ _ hP => rw [hI0.pending_nil] at hP; cases pre <;> cases hP
        exact hGoI hR (k24Int32Inv_init N C σ₀) (fun _ h => nomatch h)
      have hZero : (cfg.toMachine.trace.countP (fun x => decide (x.2 = .initiate t))) = 0 := by
        rw [List.countP_eq_zero]
        intro x hx
        simp only [Machine.trace, List.mem_filterMap] at hx
        obtain ⟨o, ho, hEv⟩ := hx
        simp only [decide_eq_true_eq]
        intro hEq
        rcases x with ⟨a', e'⟩
        dsimp only at hEq; subst hEq
        exact hNoI o ho a' t hEv
      unfold Transfer.pending at hP
      rw [hZero] at hP; omega
    have hNoPF : ∀ x : Emission, ¬ PendingFence cfg.toMachine x := fun _ => by
      simp [PendingFence, PendingArrival, hInv.pending_nil]
    have hDec : ∀ (r : Fin N) (newCur : Option (Cursor K24Int32PC)),
        k24CurRem N C r.val newCur < k24CurRem N C r.val (cfg.pc (k24Int32Agent r.val)) →
        tot { cfg with pc := Function.update cfg.pc (k24Int32Agent r.val) newCur } < n := by
      intro r newCur hlt
      rw [← hTot]
      refine Finset.sum_lt_sum (fun r' _ => ?_) ⟨r, Finset.mem_univ r, by simpa using hlt⟩
      by_cases hrr : r' = r
      · subst hrr; simp [Nat.le_of_lt hlt]
      · dsimp only; rw [Function.update_of_ne (fun h => hrr (Fin.ext (k24Int32Agent_inj h)))]
    -- Helper: complete one step with strictly smaller `tot`.
    have hStepDec : ∀ (ch : Choice) (cfg' : Config K24Int32PC),
        step (k24Int32OptionALaunch N C) cfg ch cfg' → tot cfg' < n →
        ∃ sc' f, Run (k24Int32OptionALaunch N C) cfg sc' f ∧ Dist.Complete f := by
      intro ch cfg' hSt hlt
      obtain ⟨sc', f, hR', hC⟩ := ih (tot cfg') hlt cfg' (sc ++ [ch]) (runTrans hR (Run.cons hSt (Run.nil _))) rfl
      exact ⟨ch :: sc', f, Run.cons hSt hR', hC⟩
    -- Priority 1: any rank at `.ready` or `.waiting` on a non-`barWait` event
    by_cases hNonWait : ∃ r : Fin N,
        (∃ pc, cfg.pc (k24Int32Agent r.val) = some (.ready pc)) ∨
        (∃ h k pc, cfg.pc (k24Int32Agent r.val) = some (.waiting h [] k) ∧
          k24Int32Next N C r.val pc = .emitGroup h [] k ∧ pc ≠ .barWait)
    · rcases hNonWait with ⟨r, ⟨pc, hat⟩ | ⟨h, k, pc, hat, hNx, hNeW⟩⟩
      · have hRok := hInv.rank_ok r.val r.isLt; dsimp only at hRok; rw [hat] at hRok
        have hSt := step.segment (l := k24Int32OptionALaunch N C) (s := cfg) (a := k24Int32Agent r.val)
          (pc := pc) (seg := idleSegment (k24Int32Agent r.val)) (mem := cfg.mem)
          hat rfl rfl (fun _ hp => by simp [idleSegment] at hp) rfl
        refine hStepDec (.agent (k24Int32Agent r.val)) _ hSt (hDec r _ ?_)
        rw [hat]; simp only [k24Int32OptionALaunch, k24Int32Agent, r.isLt, ↓reduceIte]
        cases pc with
        | zeroCtrl j =>
          simp only [k24Int32Next, hRok.1, ↓reduceIte, Next.cursor]
          rw [k24CurRem_emit N C r.val (.zeroCtrl j) _ _ (by simp [k24Int32Next, hRok.1]) (fun _ h => by cases h; exact hRok.1)]
          simp only [k24CurRem, k24PCRem]; omega
        | barrierWord t =>
          simp only [k24Int32Next, hRok.1, ↓reduceIte, Next.cursor]
          rw [k24CurRem_emit N C r.val (.barrierWord t) _ _ (by simp [k24Int32Next, hRok.1]) (fun _ h => by cases h)]
          simp only [k24CurRem, k24PCRem]; omega
        | barArrive =>
          simp only [k24Int32Next, Next.cursor]
          rw [k24CurRem_emit N C r.val .barArrive _ _ rfl (fun _ h => by cases h)]
          simp only [k24CurRem, k24PCRem]; omega
        | barWait =>
          simp only [k24Int32Next, Next.cursor]
          rw [k24CurRem_emit N C r.val .barWait _ _ rfl (fun _ h => by cases h)]
          simp only [k24CurRem, k24PCRem]; omega
        | done => simp [k24Int32Next, Next.cursor, k24CurRem, k24PCRem]
      · have hRok := hInv.rank_ok r.val r.isLt; dsimp only at hRok; rw [hat] at hRok
        obtain ⟨_, pc', hNx', hSt'⟩ := hRok
        have hRemEq : k24CurRem N C r.val (cfg.pc (k24Int32Agent r.val)) = 2 * k24PCRem N C pc' - 1 := by
          rw [hat]
          exact k24CurRem_emit N C r.val pc' h k hNx' (fun j' hj' => by subst hj'; exact hSt'.1)
        have hNeW' : pc' ≠ .barWait := by
          intro hW; subst hW
          have hEq := hNx.trans hNx'.symm
          cases pc <;> simp only [k24Int32Next] at hNx hEq
          all_goals first | exact hNeW rfl | (split_ifs at hNx hEq <;> cases hEq) | cases hEq
        cases pc' with
        | zeroCtrl j =>
          have hj : j < 4 * C * N := hSt'.1
          simp only [k24Int32Next, hj, ↓reduceIte, Next.emitGroup.injEq] at hNx'
          obtain ⟨rfl, _, rfl⟩ := hNx'
          have hSt := step.fire (l := k24Int32OptionALaunch N C) hat (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
            (FireGroup.cons
              (fun _ _ _ hm => by simp [Event.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [AccessibleAt, Accessible, k24Int32CtrlAddrAt_space, k24Int32Agent, Agent.rankOf])
              (hNoPend _) (hNoPF _) (Fire.store _ _ _ _) (FireGroup.nil _))
          refine hStepDec (.agent (k24Int32Agent r.val)) _ hSt (hDec r _ ?_)
          rw [hRemEq]; simp only [k24CurRem]; split_ifs <;> simp only [k24PCRem] <;> omega
        | barrierWord t =>
          have ht : t < N := hSt'.1
          simp only [k24Int32Next, ht, ↓reduceIte, Next.emitGroup.injEq] at hNx'
          obtain ⟨rfl, _, rfl⟩ := hNx'
          obtain ⟨old, hOld⟩ := hCnt r.val t r.isLt ht
          have hCur : cfg.mem.cell ⟨.global r.val, ⟨"barrier_signal"⟩, t⟩ = .of .nat old :=
            (hSt'.2.2.2.2 t (le_refl _) ht).trans hOld
          have hSt := step.fire (l := k24Int32OptionALaunch N C) hat (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
            (FireGroup.cons
              (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [AccessibleAt, Accessible, k24Int32Agent, Agent.rankOf])
              (hNoPend _) (hNoPF _)
              (Fire.discardAdd _ _ _ _ old (by simp [Machine.count?, hCur, MemCell.readAs_of_same]))
              (FireGroup.nil _))
          refine hStepDec (.agent (k24Int32Agent r.val)) _ hSt (hDec r _ ?_)
          rw [hRemEq]; simp only [k24CurRem]; split_ifs <;> simp only [k24PCRem] <;> omega
        | barArrive =>
          simp only [k24Int32Next, Next.emitGroup.injEq] at hNx'
          obtain ⟨rfl, _, rfl⟩ := hNx'
          have hSt := step.fire (l := k24Int32OptionALaunch N C) hat (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
            (FireGroup.cons
              (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses, notifyBarrierCounter] at hm)
              (hNoPend _) (hNoPF _)
              (Fire.bump _ ⟨notifyBarrierCounter, .add, 1, .atomic .sys .release⟩
                (Counter.value (k24Int32OptionALaunch N C).initialCount cfg.trace notifyBarrierCounter) (fun _ => rfl))
              (FireGroup.nil _))
          refine hStepDec (.agent (k24Int32Agent r.val)) _ hSt (hDec r _ ?_)
          rw [hRemEq]; simp only [k24CurRem, k24PCRem]; omega
        | barWait => exact (hNeW' rfl).elim
        | done => simp [k24Int32Next] at hNx'
    · -- Priority 2: either some rank is waiting at `barWait` (all ranks arrived ≥ N!), or all done!
      by_cases hWait : ∃ r : Fin N, ∃ h k, cfg.pc (k24Int32Agent r.val) = some (.waiting h [] k)
      · obtain ⟨r, h, k, hat⟩ := hWait
        have hRok := hInv.rank_ok r.val r.isLt; dsimp only at hRok; rw [hat] at hRok
        obtain ⟨_, pc', hNx', hSt'⟩ := hRok
        have hIsW : pc' = .barWait := by
          by_contra hne; exact hNonWait ⟨r, Or.inr ⟨h, k, pc', hat, hNx', hne⟩⟩
        subst hIsW
        simp only [k24Int32Next, Next.emitGroup.injEq] at hNx'
        obtain ⟨rfl, _, rfl⟩ := hNx'
        -- Every rank `r'` has arrived (`arrivals = 1`), so `Counter.value ≥ N`!
        have hAllArr : ∀ r' : Fin N, cfg.trace.arrivals (k24Int32Agent r'.val) notifyBarrierCounter = 1 := by
          intro r'
          have hR' := hInv.rank_ok r'.val r'.isLt; dsimp only at hR'
          cases hC : cfg.pc (k24Int32Agent r'.val) with
          | none => rw [hC] at hR'; exact hR'.1
          | some cur =>
            cases cur with
            | ready pc0 => exact False.elim (hNonWait ⟨r', Or.inl ⟨pc0, hC⟩⟩)
            | waiting h0 tl0 k0 =>
              rw [hC] at hR'; obtain ⟨rfl, pc0, hNx0, hSt0⟩ := hR'
              have hW0 : pc0 = .barWait := by
                by_contra hne; exact hNonWait ⟨r', Or.inr ⟨h0, k0, pc0, hC, hNx0, hne⟩⟩
              subst hW0; exact hSt0.1
        have hValGe : N ≤ Counter.value (k24Int32OptionALaunch N C).initialCount cfg.trace notifyBarrierCounter := by
          have hSum := VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.counterValue_eq_sum_arrivals
            (init := (k24Int32OptionALaunch N C).initialCount) (c := notifyBarrierCounter) (tr := cfg.trace)
            (k24Int32Roster_nodup N)
            (fun ev hev b hB hc => by
              simp only [Machine.trace, List.mem_filterMap] at hev
              obtain ⟨o, ho, hOev⟩ := hev
              have hEvB : o.event? = some (ev.1, .bump b) := by
                cases hE : ev.2 with
                | bump b' =>
                  simp only [Event.bump?, hE, Option.some.injEq] at hB
                  subst hB; exact hOev.trans (by cases ev; dsimp only at hE; rw [hE])
                | complete t =>
                  have hNoC : ∀ o' ∈ cfg.history, ∀ a' t', o'.event? ≠ some (a', .complete t') := by
                    have hGoC : ∀ {s0 g0 : Config K24Int32PC} {sc0 : Schedule},
                        Run (k24Int32OptionALaunch N C) s0 sc0 g0 → K24Int32Inv N C σ₀ s0 →
                        (∀ o' ∈ s0.history, ∀ a' t', o'.event? ≠ some (a', .complete t')) →
                        ∀ o' ∈ g0.history, ∀ a' t', o'.event? ≠ some (a', .complete t') := by
                      intro s0 g0 sc0 hR0 hI0 hIn0
                      induction hR0 with
                      | nil => exact hIn0
                      | cons hSt _ ih0 =>
                        apply ih0 (k24Int32Inv_step N C σ₀ hI0 hSt)
                        intro o' ho' a' t'
                        cases hSt with
                        | segment =>
                          simp only [List.mem_append, List.mem_singleton] at ho'
                          rcases ho' with ho' | rfl
                          · exact hIn0 o' ho' a' t'
                          · simp [Occurrence.event?]
                        | @fire a'' _ _ _ _ _ atPC' _ hFG' =>
                          by_cases hR'' : ∃ r'' < N, a'' = k24Int32Agent r''
                          · obtain ⟨r'', hr'', hEqA⟩ := hR''; subst hEqA
                            have hRok' := hI0.rank_ok r'' hr''; dsimp only at hRok'; rw [atPC'] at hRok'
                            obtain ⟨rfl, pc', hNx', _⟩ := hRok'
                            cases hFG' with
                            | cons _ _ _ _ hRest' =>
                              cases hRest' with
                              | nil =>
                                simp only [List.mem_append, List.mem_singleton] at ho'
                                rcases ho' with ho' | rfl
                                · exact hIn0 o' ho' a' t'
                                · cases pc' <;> simp only [k24Int32Next] at hNx'
                                  all_goals (try split_ifs at hNx') <;> cases hNx' <;> simp [Occurrence.event?]
                          · rw [hI0.pc_inactive _ (fun r'' hr'' hE => hR'' ⟨r'', hr'', hE⟩)] at atPC'; cases atPC'
                        | @deliver pre _ _ _ _ hP => rw [hI0.pending_nil] at hP; cases pre <;> cases hP
                    exact hGoC hR (k24Int32Inv_init N C σ₀) (fun _ h => nomatch h)
                  exact False.elim (hNoC o ho ev.1 t (hOev.trans (by cases ev; dsimp only at hE; rw [hE])))
                | _ => simp [Event.bump?, hE] at hB
              obtain ⟨r0, hr0, hA, hBeq⟩ := hInv.hist_bar o ho ev.1 b hEvB (hc ▸ by simp [notifyBarrierCounter, Counter.IsBarrier])
              exact ⟨hA ▸ mem_k24Int32Roster hr0, hBeq ▸ rfl, hBeq ▸ rfl⟩)
          rw [hSum]
          have hLen : (k24Int32Roster N).length = N := k24Int32Roster_length N
          have hEach : ∀ a ∈ k24Int32Roster N, 1 ≤ cfg.trace.arrivals a notifyBarrierCounter := by
            intro a ha; simp only [k24Int32Roster, List.mem_map, List.mem_range] at ha
            obtain ⟨r', hr', rfl⟩ := ha; rw [hAllArr ⟨r', hr'⟩]
          have hGe := VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.sum_ge_mul_length hEach
          rw [hLen] at hGe; omega
        have hRemEq : k24CurRem N C r.val (cfg.pc (k24Int32Agent r.val)) = 2 * k24PCRem N C .barWait - 1 := by
          rw [hat]
          exact k24CurRem_emit N C r.val .barWait _ _ rfl (fun _ h => by cases h)
        have hSt := step.fire hat (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
          (FireGroup.cons
            (fun _ _ _ hm => by simp [Event.accesses, notifyBarrierCounter] at hm)
            (hNoPend _) (hNoPF _)
            (Fire.wait _ notifyBarrierCounter .ge N (.atomic .sys .acquire)
              (Counter.value (k24Int32OptionALaunch N C).initialCount cfg.trace notifyBarrierCounter) rfl hValGe)
            (FireGroup.nil _))
        refine hStepDec (.agent (k24Int32Agent r.val)) _ hSt (hDec r _ ?_)
        rw [hRemEq]; simp only [k24CurRem, k24PCRem]; omega
      · -- Complete!
        refine ⟨[], cfg, Run.nil _, ⟨fun a => ?_, fun _ ho => by rw [hInv.pending_nil] at ho; cases ho⟩⟩
        by_cases hR' : ∃ r < N, a = k24Int32Agent r
        · obtain ⟨r, hr, rfl⟩ := hR'
          cases hC : cfg.pc (k24Int32Agent r) with
          | none => rfl
          | some cur =>
            cases cur with
            | ready pc0 => exact False.elim (hNonWait ⟨⟨r, hr⟩, Or.inl ⟨pc0, hC⟩⟩)
            | waiting h0 tl0 k0 =>
              have hRok := hInv.rank_ok r hr; dsimp only at hRok; rw [hC] at hRok
              obtain ⟨rfl, _⟩ := hRok
              exact False.elim (hWait ⟨⟨r, hr⟩, h0, k0, hC⟩)
        · exact hInv.pc_inactive a (fun r hr hEq => hR' ⟨r, hr, hEq⟩)

theorem k24Int32OptionA_completes (N C : Nat) (σ₀ : DistState) (hCnt : K24BarrierCounting N σ₀) :
    Completes (k24Int32OptionALaunch N C) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ :=
    k24Int32OptionA_canCompleteFromEveryPrefix N C σ₀ hCnt [] _ (Run.nil _)
  exact ⟨sched, f, hRun, hComp, fun hR => k24Int32OptionA_drf N C σ₀ sched f hRun hR⟩

theorem k24Int32OptionA_implementsAll (N C : Nat) (σ₀ : DistState) (hCnt : K24BarrierCounting N σ₀) :
    ImplementsAll (k24Int32OptionALaunch N C) σ₀ (K24Int32OptionAPost N C σ₀) := by
  refine ⟨⟨k24Int32OptionA_soundLaunch N C, k24Int32OptionA_drf N C σ₀,
    fun _ _ hRun => k24Int32OptionA_noFault N C σ₀ hCnt hRun⟩, fun sched f hRun hComp => ?_⟩
  have hInv := k24Int32Inv_run N C σ₀ hRun
  refine ⟨hInv.numRanks_eq, ?_, ?_, hInv.frame_other⟩
  · intro r c s hr hc hs slot
    have hRok := hInv.rank_ok r hr; dsimp only at hRok; rw [hComp.1 (k24Int32Agent r)] at hRok
    let idx := (c * N + s) * 4 + slot.val
    have hIdxLt : idx < 4 * C * N := by
      have hcs : c * N + s < C * N := by nlinarith
      have h4 := slot.isLt
      dsimp only [idx]; nlinarith
    have hCell := hRok.2.1 idx hIdxLt
    have hMod4 : idx % 4 = slot.val := by
      dsimp only [idx]; rw [Nat.mul_comm _ 4, Nat.mul_add_mod, Nat.mod_eq_of_lt slot.isLt]
    have hDiv4 : idx / 4 = c * N + s := by
      dsimp only [idx]; rw [Nat.mul_comm _ 4, Nat.mul_add_div (by decide), Nat.div_eq_of_lt slot.isLt, Nat.add_zero]
    have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hs
    have hDivN : (c * N + s) / N = c := by
      rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt hs, Nat.add_zero]
    have hModN : (c * N + s) % N = s := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
    have hAddrEq : k24Int32CtrlAddrAt N idx r = ⟨.global r, ⟨k24CtrlSlotRegion slot⟩, c * N + s⟩ := by
      unfold k24Int32CtrlAddrAt; dsimp only
      simp only [hMod4, hDiv4, hDivN, hModN, Fin.eta]
    rwa [hAddrEq] at hCell
  · intro r t n hr ht hn
    have hRok := hInv.rank_ok r hr; dsimp only at hRok; rw [hComp.1 (k24Int32Agent r)] at hRok
    exact hRok.2.2 t ht n hn

/-- UNSIGNED (`#2964` F1). **Real Concurrent S4 Launch Inhabitation of `K24WrapPostContract`:**
EVERY complete run of `k24Int32OptionALaunch N C` from `σ₀` (with `σ₀.numRanks = N`, `0 < C`)
produces a final memory `f24.mem` satisfying `K24WrapPostContract C N σ₀ f24.mem`! -/
theorem k24Int32OptionA_inhabits_wrapPostContract (N C : Nat) (hC : 0 < C) (σ₀ : DistState)
    (hCnt : K24BarrierCounting N σ₀)
    (hNR : σ₀.numRanks = N) {sched : Schedule} {f24 : Config K24Int32PC}
    (hRun : Run (k24Int32OptionALaunch N C) ((k24Int32OptionALaunch N C).initial σ₀) sched f24)
    (hComp : Dist.Complete f24) :
    K24WrapPostContract C N σ₀ f24.mem := by
  have hPost := (k24Int32OptionA_implementsAll N C σ₀ hCnt).2 sched f24 hRun hComp
  have hNotCtrl : ∀ p : Addr, ¬ IsExtCtrlRegion p.region → ¬ IsChannelCtrlAddr N p := by
    intro p hp ⟨s, d, sl, hEq⟩
    subst hEq; apply hp
    fin_cases sl <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, IsExtCtrlRegion]
  have hCh0 : ∀ (s d : Fin N) (slot : Fin 4),
      (k24CtrlNat N f24.mem).cell (ctrlAddr s.val d.val slot) = .of .nat 0 := by
    intro s d slot
    have hIs : IsChannelCtrlAddr N (ctrlAddr s.val d.val slot) := ⟨s, d, slot, rfl⟩
    have hZero := hPost.2.1 d.val 0 s.val d.isLt hC s.isLt slot
    rw [Nat.zero_mul, Nat.zero_add] at hZero
    unfold k24CtrlNat; dsimp only; rw [if_pos hIs]
    fin_cases slot <;> simp [ctrlAddr, startOff, endOff, headAddr, tailAddr, k24CtrlSlotRegion] at hZero ⊢ <;>
      rw [hZero] <;> rfl
  refine ⟨⟨hPost.1.trans hNR,
    fun s d =>
      ⟨by simpa [ctrlAddr] using hCh0 s d ⟨0, by decide⟩,
       by simpa [ctrlAddr] using hCh0 s d ⟨1, by decide⟩,
       by simpa [ctrlAddr] using hCh0 s d ⟨2, by decide⟩,
       by simpa [ctrlAddr] using hCh0 s d ⟨3, by decide⟩⟩,
    fun s d => by
      have hNW : ¬ IsK24Int32WrittenRegion (VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.rankPrefixAddr s.val d.val).region := by
        simp [IsK24Int32WrittenRegion, IsExtCtrlRegion, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.rankPrefixAddr]
      unfold k24CtrlNat; dsimp only
      rw [if_neg (hNotCtrl _ (fun h => hNW (Or.inl h)))]
      exact hPost.2.2.2 _ hNW,
    fun d row j => by
      have hNW : ¬ IsK24Int32WrittenRegion (VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.recvTopkIdxAddr d.val row j).region := by
        simp [IsK24Int32WrittenRegion, IsExtCtrlRegion, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.recvTopkIdxAddr]
      unfold k24CtrlNat; dsimp only
      rw [if_neg (hNotCtrl _ (fun h => hNW (Or.inl h)))]
      exact hPost.2.2.2 _ hNW,
    fun d row j => by
      have hNW : ¬ IsK24Int32WrittenRegion (VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.recvTopkWeightAddr d.val row j).region := by
        simp [IsK24Int32WrittenRegion, IsExtCtrlRegion, VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract.recvTopkWeightAddr]
      unfold k24CtrlNat; dsimp only
      rw [if_neg (hNotCtrl _ (fun h => hNW (Or.inl h)))]
      exact hPost.2.2.2 _ hNW⟩,
    fun r c s hr _ hc hs slot => hPost.2.1 r c s hr hc hs slot,
    hPost.2.2.1,
    fun p hp => hPost.2.2.2 p (by
      cases hReg : p.region with
      | mk rn =>
        rw [hReg] at hp
        dsimp only at hp
        rcases hp with h | h | h | h | h | h | h | h <;>
          simp [IsK24Int32WrittenRegion, IsExtCtrlRegion, h])⟩

/-- UNSIGNED (Single-change negative control for `k24Int32OptionALaunch`). Starting with non-`.nat`
`barrier_signal[0, 0]` (`.of .int 0`) blocks rank 0's `discardAdd`, refuting `Completes`! -/
theorem neg_k24Int32OptionA_nonNatBarrier_not_completes (N C : Nat) (hN : 0 < N) (σ₀ : DistState)
    (hBad : σ₀.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0) :
    ¬ Completes (k24Int32OptionALaunch N C) σ₀ := by
  rintro ⟨sched, f, hRun, hComp, _⟩
  have hNoPass : ∀ {s g : Config K24Int32PC} {sc : Schedule},
      Run (k24Int32OptionALaunch N C) s sc g → K24Int32Inv N C σ₀ s →
      (s.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 ∧
        ∃ k, s.pc (k24Int32Agent 0) = some (.ready (.zeroCtrl k)) ∨
             s.pc (k24Int32Agent 0) = some (.ready (.barrierWord 0)) ∨
             (∃ h cont, s.pc (k24Int32Agent 0) = some (.waiting h [] cont) ∧
               (k24Int32Next N C 0 (.zeroCtrl k) = .emitGroup h [] cont ∨
                k24Int32Next N C 0 (.barrierWord 0) = .emitGroup h [] cont))) →
      g.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 ∧ g.pc (k24Int32Agent 0) ≠ none := by
    intro s g sc hR hI hP
    induction hR with
    | nil =>
      refine ⟨hP.1, ?_⟩
      rcases hP.2 with ⟨_, h1 | h2 | ⟨_, _, h3, _⟩⟩
      · simp [h1]
      · simp [h2]
      · simp [h3]
    | @cons sCur sNext gCur chCur scCur hSt _ ih =>
      apply ih (k24Int32Inv_step N C σ₀ hI hSt)
      obtain ⟨hBS0, k0, hCase⟩ := hP
      have hRok0 := hI.rank_ok 0 hN; dsimp only at hRok0
      cases hSt with
      | @segment a pc seg mem atPC hCode _ _ hSucc =>
        have hseg : seg = idleSegment a := by rw [hCode]; rfl
        subst hseg; simp [idleSegment] at hSucc; subst hSucc
        by_cases ha : a = k24Int32Agent 0
        · subst ha
          rw [atPC] at hRok0
          rcases hCase with hEq | hEq | ⟨_, _, hEq, _⟩ <;> rw [hEq] at atPC <;> cases atPC
          · refine ⟨hBS0, k0, Or.inr (Or.inr
              ⟨⟨k24Int32Agent 0, .access .store (k24Int32CtrlAddrAt N k0 0) .plain, .store (.of .int 0)⟩,
               (fun _ => if k0 + 1 < 4 * C * N then .zeroCtrl (k0 + 1)
                         else if 0 < N then .barrierWord 0 else .barArrive), ?_, Or.inl ?_⟩)⟩
            · dsimp only; rw [Function.update_self]; simp [k24Int32OptionALaunch, k24Int32Agent, hN, k24Int32Next, hRok0.1, Next.cursor]
            · simp [k24Int32Next, hRok0.1]
          · refine ⟨hBS0, 0, Or.inr (Or.inr
              ⟨⟨k24Int32Agent 0, .bump ⟨.word ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩,
               (fun _ => if 1 < N then .barrierWord 1 else .barArrive), ?_, Or.inr ?_⟩)⟩
            · dsimp only; rw [Function.update_self]; simp [k24Int32OptionALaunch, k24Int32Agent, hN, k24Int32Next, Next.cursor]
            · simp [k24Int32Next, hN]
        · refine ⟨hBS0, k0, ?_⟩; simpa [Function.update_of_ne (Ne.symm ha)] using hCase
      | @fire a h tl cont final values atPC _ hFG =>
        by_cases ha : a = k24Int32Agent 0
        · subst ha
          rcases hCase with hEq | hEq | ⟨h', cont', hEq, hNx0⟩
          · rw [hEq] at atPC; cases atPC
          · rw [hEq] at atPC; cases atPC
          · rw [hEq] at atPC; cases atPC
            rw [hEq] at hRok0; obtain ⟨_, pc', hNx', hSt'⟩ := hRok0
            cases hFG with
            | cons _ _ _ hFire hRest =>
              cases hRest with
              | nil =>
                rcases hNx0 with hZ | hBW
                · have hkLt : k0 < 4 * C * N := by
                    by_contra hge
                    have hZ' : k24Int32Next N C 0 (.zeroCtrl k0) = k24Int32Next N C 0 (.barrierWord 0) := by
                      simp [k24Int32Next, hge, hN]
                    rw [hZ'] at hZ
                    simp only [k24Int32Next, hN, ↓reduceIte] at hZ; cases hZ
                    cases hFire with
                    | discardAdd _ _ _ _ _ hRd => simp [Machine.count?, hBS0, MemCell.readAs, MemCell.of] at hRd
                  simp only [k24Int32Next, hkLt, ↓reduceIte] at hZ
                  cases hZ
                  cases hFire with
                  | store =>
                    have hBS0' : ((k24Int32OptionALaunch N C).cells.put sCur.mem (k24Int32CtrlAddrAt N k0 0) (.of .int 0)).cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 := by
                      simp only [k24Int32OptionALaunch, canonicalCellWrites]
                      rw [DistState.cell_putCell_ne _ (Ne.symm (k24Int32CtrlAddrAt_ne_bs N k0 0 0 0))]; exact hBS0
                    by_cases hNext : k0 + 1 < 4 * C * N
                    · exact ⟨hBS0', k0 + 1, Or.inl (by simp [Function.update_self, hNext])⟩
                    · exact ⟨hBS0', 0, Or.inr (Or.inl (by simp [Function.update_self, hNext, hN]))⟩
                · simp only [k24Int32Next, hN, ↓reduceIte] at hBW; cases hBW
                  cases hFire with
                  | discardAdd _ _ _ _ _ hRd => simp [Machine.count?, hBS0, MemCell.readAs, MemCell.of] at hRd
        · -- Another rank `r' ≠ 0` fired: cannot write rank 0's `barrier_signal`!
          by_cases hR' : ∃ r' < N, a = k24Int32Agent r'
          · obtain ⟨r', hr', rfl⟩ := hR'
            have hne0 : r' ≠ 0 := fun h => ha (by subst h; rfl)
            have hRok' := hI.rank_ok r' hr'; dsimp only at hRok'; rw [atPC] at hRok'
            obtain ⟨rfl, pc', hNx', hSt'⟩ := hRok'
            cases hFG with
            | cons _ _ _ hFire hRest =>
              cases hRest with
              | nil =>
                refine ⟨?_, k0, by simpa [Function.update_of_ne (Ne.symm ha)] using hCase⟩
                cases pc' with
                | zeroCtrl j =>
                  have hj : j < 4 * C * N := hSt'.1
                  simp only [k24Int32Next, hj, ↓reduceIte] at hNx'; cases hNx'; cases hFire
                  simp only [k24Int32OptionALaunch, canonicalCellWrites]
                  rw [DistState.cell_putCell_ne _ (Ne.symm (k24Int32CtrlAddrAt_ne_bs N j r' 0 0))]; exact hBS0
                | barrierWord t =>
                  have ht : t < N := hSt'.1
                  simp only [k24Int32Next, ht, ↓reduceIte] at hNx'; cases hNx'; cases hFire
                  simp only [k24Int32OptionALaunch, canonicalCellWrites]
                  rw [DistState.cell_putCell_ne _ (fun hEq => by injection hEq with hSp; exact hne0.symm (Space.global.inj hSp))]; exact hBS0
                | barArrive =>
                  simp only [k24Int32Next] at hNx'; cases hNx'; cases hFire; exact hBS0
                | barWait =>
                  simp only [k24Int32Next] at hNx'; cases hNx'; cases hFire; exact hBS0
                | done => simp [k24Int32Next] at hNx'
          · rw [hI.pc_inactive a (fun r' hr' hEq => hR' ⟨r', hr', hEq⟩)] at atPC; cases atPC
      | @deliver pre _ _ _ _ hP => rw [hI.pending_nil] at hP; cases pre <;> cases hP
  have hInit : ((k24Int32OptionALaunch N C).initial σ₀).mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 ∧
      ∃ k, ((k24Int32OptionALaunch N C).initial σ₀).pc (k24Int32Agent 0) = some (.ready (.zeroCtrl k)) ∨
           ((k24Int32OptionALaunch N C).initial σ₀).pc (k24Int32Agent 0) = some (.ready (.barrierWord 0)) ∨
           (∃ h cont, ((k24Int32OptionALaunch N C).initial σ₀).pc (k24Int32Agent 0) = some (.waiting h [] cont) ∧
             (k24Int32Next N C 0 (.zeroCtrl k) = .emitGroup h [] cont ∨
              k24Int32Next N C 0 (.barrierWord 0) = .emitGroup h [] cont)) := by
    refine ⟨hBad, 0, ?_⟩
    simp only [Launch.initial, k24Int32OptionALaunch, k24Int32Agent, hN, ↓reduceIte]
    split_ifs <;> simp
  exact (hNoPass hRun (k24Int32Inv_init N C σ₀) hInit).2 (hComp.1 (k24Int32Agent 0))

/-! ## Section 3: Concurrent Memory-Routed K23 with `barrier_signal` `+1` Release (`#2964` F3 / §5 Item 8) -/

/-- Program counter for the concurrent `barrier_signal[r, t]` `+1` agent in K23 (`DD:99`). -/
inductive K23BarWordPC where
  | bumpWord (t : Nat)
  | done
  deriving DecidableEq

/-- Combined PC for `memRoutedExtK23WithBarrierLaunch`: K23 block-0 / block-1..N agents (`Sum.inl`)
running concurrently with rank-local `barrier_signal` `+1` agents (`Sum.inr`). -/
abbrev MemK23BarPC := Sum MemK23PC K23BarWordPC

/-- Rank-local `barrier_signal` `+1` agent on rank `r` (`.group ⟨r, [0]⟩ 0`, disjoint from K23's
`notifyAgent r' = .cta ⟨r', [0]⟩` and `chPrefixAgent s d c = .thread ⟨s, [d + 1]⟩ 0 c`). -/
def k23BarWordAgent (r : Nat) : Agent := .group ⟨r, [0]⟩ 0

private theorem k23BarWordAgent_inj {r₁ r₂ : Nat} (h : k23BarWordAgent r₁ = k23BarWordAgent r₂) : r₁ = r₂ := by
  simp [k23BarWordAgent] at h; exact h

private theorem k23BarWordAgent_ne_notifyAgent {N : Nat} (r : Nat) (r' : Fin N) :
    k23BarWordAgent r ≠ notifyAgent r' := by
  intro h; simp [k23BarWordAgent, notifyAgent] at h

private theorem k23BarWordAgent_ne_chPrefixAgent (r s d c : Nat) :
    k23BarWordAgent r ≠ chPrefixAgent s d c := by
  intro h; simp [k23BarWordAgent, chPrefixAgent] at h

/-- Next-event transition for rank `r`'s `barrier_signal` `+1` agent (`DD:99`). -/
def k23BarWordNext (N r : Nat) : K23BarWordPC → Next K23BarWordPC
  | .bumpWord t =>
    if t < N then
      .emitGroup ⟨k23BarWordAgent r,
        .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩ []
        (fun _ => if t + 1 < N then .bumpWord (t + 1) else .done)
    else .finish
  | .done => .finish

private def liftNextL {A B : Type} : Next A → Next (Sum A B)
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (fun vs => .inl (k vs))

private def liftNextR {A B : Type} : Next B → Next (Sum A B)
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (fun vs => .inr (k vs))

/-- UNSIGNED (`#2964` F3 / §5 item 8). **Memory-Routed Multi-Channel K23 S4 Launch with
`barrier_signal` `+1` Release (`DD:55–120`):** runs `memRoutedExtK23Launch N C T` concurrently with
rank-local atomic `.discardAddResult` `+1` increments on `barrier_signal[r, t]` (`DD:99`) inside
ONE S4 launch! -/
def memRoutedExtK23WithBarrierLaunch (N C T : Nat) : Launch MemK23BarPC where
  program a :=
    { segment := fun _ => idleSegment a
      next := fun pc σ =>
        match pc with
        | .inl kpc => liftNextL (((memRoutedExtK23Launch N C T).program a).next kpc σ)
        | .inr bpc =>
          match a with
          | .group ⟨r, [0]⟩ 0 => if r < N then liftNextR (k23BarWordNext N r bpc) else .finish
          | _ => .finish }
  start a :=
    match (memRoutedExtK23Launch N C T).start a with
    | some kpc => some (.inl kpc)
    | none =>
      match a with
      | .group ⟨r, [0]⟩ 0 => if r < N then some (.inr (if 0 < N then .bumpWord 0 else .done)) else none
      | _ => none
  symm := (memRoutedExtK23Launch N C T).symm
  reach := (memRoutedExtK23Launch N C T).reach
  gridRank := (memRoutedExtK23Launch N C T).gridRank
  abstractInitial := (memRoutedExtK23Launch N C T).abstractInitial
  roster := (memRoutedExtK23Launch N C T).roster
  cells := (memRoutedExtK23Launch N C T).cells

/-- Regions written by `memRoutedExtK23WithBarrierLaunch`. -/
def IsMemK23WithBarrierWrittenRegion (reg : RegionName) : Prop :=
  IsMemK23WrittenRegion reg ∨ reg = ⟨"barrier_signal"⟩

/-- Exact postcondition of `memRoutedExtK23WithBarrierLaunch N C T`:
all of `MemK23Post` plus `barrier_signal[r, t]` incremented by `+1` and exact frame preservation
outside `IsMemK23WithBarrierWrittenRegion`. -/
def MemK23WithBarrierPost (N C T : Nat) (σ₀ : DistState) (f : Config MemK23BarPC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ (c : Fin C) (s d : Fin N) (slot : Fin 4), f.mem.cell (extCtrlAddr c.val s.val d.val slot) = .of .nat 0) ∧
  (∀ (s d : Fin N), f.mem.cell (rankPrefixAddr s.val d.val) = .of .nat (memK23RankPrefixSum σ₀ s.val d.val)) ∧
  (∀ (s d : Fin N) (c : Fin C), f.mem.cell (chPrefixAddr s.val d.val c.val) = .of .nat (memK23ChPrefixSum σ₀ C T s.val d.val c.val)) ∧
  (∀ r t n : Nat, r < N → t < N →
    σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
    f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1)) ∧
  (∀ p, ¬ IsMemK23WithBarrierWrittenRegion p.region → f.mem.cell p = σ₀.cell p)

/-! ### 3.1 Projection onto `memRoutedExtK23Launch` & Filter-Embedding Helpers -/

private def isK23Occ (o : Occurrence) : Bool :=
  match o.program? with
  | some (.group _ _) => Bool.false
  | _ => Bool.true

private def overrideBS (m σ₀ : DistState) : DistState where
  numRanks := m.numRanks
  cell p := if p.region = ⟨"barrier_signal"⟩ then σ₀.cell p else m.cell p
  context := m.context

private noncomputable def projK23Cursor : Cursor MemK23BarPC → Option (Cursor MemK23PC)
  | .ready (.inl kpc) => some (.ready kpc)
  | .waiting h tl k =>
    letI := Classical.propDecidable
    if hInl : ∀ vs, ∃ kpc, k vs = .inl kpc then
      some (.waiting h tl (fun vs => Classical.choose (hInl vs)))
    else none
  | .ready (.inr _) => none

private def liftK23Cursor : Cursor MemK23PC → Cursor MemK23BarPC
  | .ready kpc => .ready (.inl kpc)
  | .waiting h tl k => .waiting h tl (fun vs => .inl (k vs))

private theorem projK23Cursor_lift (c : Cursor MemK23PC) :
    projK23Cursor (liftK23Cursor c) = some c := by
  cases c with
  | ready kpc => rfl
  | waiting h tl k =>
    unfold liftK23Cursor projK23Cursor
    dsimp only
    have hInl : ∀ vs, ∃ kpc, (Sum.inl (k vs) : MemK23BarPC) = .inl kpc := fun vs => ⟨k vs, rfl⟩
    rw [dif_pos hInl]
    congr 1; congr 1; funext vs
    have hEq := Classical.choose_spec (hInl vs)
    exact Sum.inl.inj hEq.symm

/-- Filter-index embedding for lifting `DirectHB` / `HB` from `xs.filter p` back into `xs`. -/
private def k23FilterEmb {α : Type} (p : α → Bool) :
    (xs : List α) → (k : Nat) → k < (xs.filter p).length → Fin xs.length
  | [], _, hk => absurd hk (by simp)
  | x :: xs, k, hk =>
    if hp : p x = Bool.true then
      match k with
      | 0 => ⟨0, Nat.zero_lt_succ _⟩
      | k' + 1 =>
        let r := k23FilterEmb p xs k' (by simpa [List.filter_cons, hp] using hk)
        ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩
    else
      let r := k23FilterEmb p xs k (by simpa [List.filter_cons, hp] using hk)
      ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩

private theorem k23FilterEmb_get {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (k : Nat) (hk : k < (xs.filter p).length),
      xs[(k23FilterEmb p xs k hk).val]'(k23FilterEmb p xs k hk).isLt = (xs.filter p)[k]'hk
  | [], _, hk => absurd hk (by simp)
  | x :: xs, k, hk => by
    by_cases hp : p x = Bool.true
    · cases k with
      | zero => simp [k23FilterEmb, hp]
      | succ k' =>
        simp only [k23FilterEmb, dif_pos hp, List.getElem_cons_succ]
        simpa [List.filter_cons, hp] using k23FilterEmb_get p xs k' (by simpa [List.filter_cons, hp] using hk)
    · simp only [k23FilterEmb, dif_neg hp, List.getElem_cons_succ]
      simpa [List.filter_cons, hp] using k23FilterEmb_get p xs k (by simpa [List.filter_cons, hp] using hk)

private theorem k23FilterEmb_mono {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (k₁ k₂ : Nat) (h1 : k₁ < (xs.filter p).length) (h2 : k₂ < (xs.filter p).length),
      k₁ < k₂ → (k23FilterEmb p xs k₁ h1).val < (k23FilterEmb p xs k₂ h2).val
  | [], _, _, h1, _, _ => absurd h1 (by simp)
  | x :: xs, k₁, k₂, h1, h2, hlt => by
    unfold k23FilterEmb
    by_cases hp : p x = Bool.true
    · rw [dif_pos hp, dif_pos hp]
      cases k₁ with
      | zero => cases k₂ with | zero => omega | succ _ => exact Nat.zero_lt_succ _
      | succ k₁' => cases k₂ with | zero => omega | succ k₂' =>
        exact Nat.succ_lt_succ (k23FilterEmb_mono p xs k₁' k₂' _ _ (Nat.lt_of_succ_lt_succ hlt))
    · rw [dif_neg hp, dif_neg hp]
      exact Nat.succ_lt_succ (k23FilterEmb_mono p xs k₁ k₂ _ _ hlt)

private theorem k23FilterEmb_surj {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (i : Nat) (hi : i < xs.length),
      p (xs[i]'hi) = Bool.true →
      ∃ (k : Nat) (hk : k < (xs.filter p).length), (k23FilterEmb p xs k hk).val = i
  | [], _, hi, _ => absurd hi (by simp)
  | x :: xs, i, hi, hpi => by
    cases i with
    | zero =>
      simp only [List.getElem_cons_zero] at hpi
      exact ⟨0, by simp [hpi], by simp [k23FilterEmb, hpi]⟩
    | succ i' =>
      simp only [List.getElem_cons_succ] at hpi
      obtain ⟨k', hk', heq⟩ := k23FilterEmb_surj p xs i' (Nat.lt_of_succ_lt_succ hi) hpi
      by_cases hp : p x = Bool.true
      · exact ⟨k' + 1, by simpa [List.filter_cons, hp] using Nat.succ_lt_succ hk', by simp [k23FilterEmb, hp, heq]⟩
      · exact ⟨k', by simpa [List.filter_cons, hp] using hk', by simp [k23FilterEmb, hp, heq]⟩

private theorem k23FilterEmb_take_filter {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (k : Nat) (hk : k < (xs.filter p).length),
      (xs.take (k23FilterEmb p xs k hk).val).filter p = (xs.filter p).take k
  | [], _, hk => absurd hk (by simp)
  | x :: xs, k, hk => by
    unfold k23FilterEmb
    by_cases hp : p x = Bool.true
    · rw [dif_pos hp]; cases k with
      | zero => simp
      | succ k' =>
        simp only [List.take_succ_cons, List.filter_cons, hp, ↓reduceIte]
        exact congrArg (x :: ·) (k23FilterEmb_take_filter p xs k' _)
    · rw [dif_neg hp]
      simp only [List.take_succ_cons, List.filter_cons, hp, Bool.false_eq_true, ↓reduceIte]
      exact k23FilterEmb_take_filter p xs k _

private theorem k23FilterEmb_take_succ_filter {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (k : Nat) (hk : k < (xs.filter p).length),
      (xs.take ((k23FilterEmb p xs k hk).val + 1)).filter p = (xs.filter p).take (k + 1)
  | [], _, hk => absurd hk (by simp)
  | x :: xs, k, hk => by
    unfold k23FilterEmb
    by_cases hp : p x = Bool.true
    · rw [dif_pos hp]; cases k with
      | zero => simp [hp]
      | succ k' =>
        simp only [List.take_succ_cons, List.filter_cons, hp, ↓reduceIte]
        exact congrArg (x :: ·) (k23FilterEmb_take_succ_filter p xs k' _)
    · rw [dif_neg hp]
      simp only [List.take_succ_cons, List.filter_cons, hp, Bool.false_eq_true, ↓reduceIte]
      exact k23FilterEmb_take_succ_filter p xs k _

private def K23BarHistOk (N : Nat) (h : History) : Prop :=
  ∀ o ∈ h,
    (∀ a t s, o ≠ .delivered a t s) ∧
    (∀ a t, o.event? ≠ some (a, .initiate t)) ∧
    (isK23Occ o = Bool.false →
      (∃ r < N, o.program? = some (k23BarWordAgent r) ∧ o.owner = k23BarWordAgent r) ∧
      (∀ p k m, o.access p k m → ∃ r < N, o.program? = some (k23BarWordAgent r) ∧ p.space = .global r ∧ p.region = ⟨"barrier_signal"⟩) ∧
      (∀ a b, o.event? = some (a, .bump b) → ∃ r t, b.counter = .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩) ∧
      (∀ a c cmp n m, o.event? ≠ some (a, .wait c cmp n m)) ∧
      (∀ a t, o.event? ≠ some (a, .complete t))) ∧
    (isK23Occ o = Bool.true →
      ∀ p k m, o.access p k m → p.region ≠ ⟨"barrier_signal"⟩)

private theorem counterValue_filter_isK23 {N : Nat} (init : Counter → Nat) (c : Counter)
    (hc : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩) :
    ∀ (h : History), K23BarHistOk N h →
      Counter.value init ((h.filter isK23Occ).filterMap Occurrence.event?) c =
      Counter.value init (h.filterMap Occurrence.event?) c := by
  intro h hOk
  unfold Counter.value
  have hFold : ∀ (acc : Nat) (xs : History), K23BarHistOk N xs →
      ((xs.filter isK23Occ).filterMap Occurrence.event?).foldl
        (fun v x => match x.2.bump? with | some b => if b.counter = c then b.op.apply v b.amount else v | none => v) acc =
      (xs.filterMap Occurrence.event?).foldl
        (fun v x => match x.2.bump? with | some b => if b.counter = c then b.op.apply v b.amount else v | none => v) acc := by
    intro acc xs
    induction xs generalizing acc with
    | nil => intro _; rfl
    | cons o os ih =>
      intro hL
      have hLo := hL o List.mem_cons_self
      have hLos : K23BarHistOk N os := fun y hy => hL y (List.mem_cons_of_mem _ hy)
      cases hK : isK23Occ o with
      | «true» =>
        simp only [List.filter_cons, hK, ↓reduceIte, List.filterMap_cons]
        cases o.event? with | none => exact ih acc hLos | some _ => exact ih _ hLos
      | «false» =>
        simp only [List.filter_cons, hK, Bool.false_eq_true, ↓reduceIte, List.filterMap_cons]
        cases hEv : o.event? with
        | none => exact ih acc hLos
        | some ae =>
          dsimp only [List.foldl_cons]
          cases hB : ae.2.bump? with
          | none => exact ih acc hLos
          | some b =>
            have hEvB : o.event? = some (ae.1, .bump b) := by
              cases hE : ae.2 with
              | bump b' =>
                simp only [Event.bump?, hE, Option.some.injEq] at hB
                subst hB; exact hEv.trans (by cases ae; dsimp only at hE; rw [hE])
              | complete t =>
                exact False.elim ((hLo.2.2.1 hK).2.2.2.2 ae.1 t (hEv.trans (by cases ae; dsimp only at hE; rw [hE])))
              | _ => simp [Event.bump?, hE] at hB
            obtain ⟨r, t, hEqC⟩ := (hLo.2.2.1 hK).2.2.1 ae.1 b hEvB
            have hne : b.counter ≠ c := fun hEq => hc r t (hEq.symm.trans hEqC)
            simp only [if_neg hne]; exact ih acc hLos
  exact hFold (init c) h hOk

private theorem arrivals_filter_isK23 {N : Nat} (c : Counter) (m : Mode)
    (hc : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩) (who : Agent) :
    ∀ (h : History), K23BarHistOk N h →
      ((h.filter isK23Occ).filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) =
      (h.filterMap Occurrence.event?).countP
        (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) := by
  intro h hOk
  induction h with
  | nil => rfl
  | cons o os ih =>
    have hLo := hOk o List.mem_cons_self
    have hLos : K23BarHistOk N os := fun y hy => hOk y (List.mem_cons_of_mem _ hy)
    cases hK : isK23Occ o with
    | «true» =>
      simp only [List.filter_cons, hK, ↓reduceIte, List.filterMap_cons]
      cases o.event? with | none => exact ih hLos | some _ => simp only [List.countP_cons]; rw [ih hLos]
    | «false» =>
      simp only [List.filter_cons, hK, Bool.false_eq_true, ↓reduceIte, List.filterMap_cons]
      cases hEv : o.event? with
      | none => exact ih hLos
      | some ae =>
        simp only [List.countP_cons]
        have hF : decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩) = Bool.false := by
          rw [decide_eq_false_iff_not]; rintro ⟨_, hB⟩
          have hEvB : o.event? = some (ae.1, .bump ⟨c, .add, 1, m⟩) := by
            cases hE : ae.2 with
            | bump b' =>
              simp only [Event.bump?, hE, Option.some.injEq] at hB
              subst hB; exact hEv.trans (by cases ae; dsimp only at hE; rw [hE])
            | complete t =>
              exact False.elim ((hLo.2.2.1 hK).2.2.2.2 ae.1 t (hEv.trans (by cases ae; dsimp only at hE; rw [hE])))
            | _ => simp [Event.bump?, hE] at hB
          obtain ⟨r, t, hEqC⟩ := (hLo.2.2.1 hK).2.2.1 ae.1 _ hEvB
          exact hc r t hEqC
        rw [hF]; simpa using ih hLos

private theorem traceArrivals_filter_isK23 {N : Nat} (c : Counter)
    (hc : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩) (who : Agent) :
    ∀ (h : History), K23BarHistOk N h →
      Trace.arrivals ((h.filter isK23Occ).filterMap Occurrence.event?) who c =
      Trace.arrivals (h.filterMap Occurrence.event?) who c := by
  intro h hOk
  induction h with
  | nil => rfl
  | cons o os ih =>
    have hLo := hOk o List.mem_cons_self
    have hLos : K23BarHistOk N os := fun y hy => hOk y (List.mem_cons_of_mem _ hy)
    cases hK : isK23Occ o with
    | «true» =>
      simp only [List.filter_cons, hK, ↓reduceIte, List.filterMap_cons]
      cases o.event? with
      | none => exact ih hLos
      | some ae =>
        unfold Trace.arrivals at *
        simp only [List.countP_cons]
        congr 1
        exact ih hLos
    | «false» =>
      simp only [List.filter_cons, hK, Bool.false_eq_true, ↓reduceIte, List.filterMap_cons]
      cases hEv : o.event? with
      | none => exact ih hLos
      | some ae =>
        simp only [Trace.arrivals, List.countP_cons]
        have hF : decide (ae.1 = who ∧ Option.map Bump.counter ae.2.bump? = some c) = Bool.false := by
          rw [decide_eq_false_iff_not]; rintro ⟨_, hB⟩
          cases hBp : ae.2.bump? with
          | none => simp [hBp] at hB
          | some b =>
            simp only [hBp, Option.map_some, Option.some.injEq] at hB
            have hEvB : o.event? = some (ae.1, .bump b) := by
              cases hE : ae.2 with
              | bump b' =>
                simp only [Event.bump?, hE, Option.some.injEq] at hBp
                subst hBp; exact hEv.trans (by cases ae; dsimp only at hE; rw [hE])
              | complete t =>
                exact False.elim ((hLo.2.2.1 hK).2.2.2.2 ae.1 t (hEv.trans (by cases ae; dsimp only at hE; rw [hE])))
              | _ => simp [Event.bump?, hE] at hBp
            obtain ⟨r, t, hEqC⟩ := (hLo.2.2.1 hK).2.2.1 ae.1 b hEvB
            exact hc r t (hB.symm.trans hEqC)
        rw [hF]; simpa [Trace.arrivals] using ih hLos

private theorem list_filterMap_append_cons {α β : Type} (f : α → Option β) :
    ∀ (xs : List α) (pre post : List β) (y : β),
      xs.filterMap f = pre ++ y :: post →
      ∃ hPre o hPost, xs = hPre ++ o :: hPost ∧ hPre.filterMap f = pre ∧ f o = some y ∧ hPost.filterMap f = post
  | [], pre, _, _, h => by cases pre <;> simp at h
  | x :: xs, pre, post, y, h => by
    simp only [List.filterMap_cons] at h
    cases hx : f x with
    | none =>
      rw [hx] at h
      obtain ⟨hPre, o, hPost, hxs, h1, h2, h3⟩ := list_filterMap_append_cons f xs pre post y h
      exact ⟨x :: hPre, o, hPost, by simp [hxs], by simp [hx, h1], h2, h3⟩
    | some b =>
      rw [hx] at h
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact ⟨[], x, xs, rfl, rfl, hx, rfl⟩
      | cons p ps =>
        simp only [List.cons_append, List.cons.injEq] at h
        obtain ⟨rfl, hTail⟩ := h
        obtain ⟨hPre, o, hPost, hxs, h1, h2, h3⟩ := list_filterMap_append_cons f xs ps post y hTail
        exact ⟨x :: hPre, o, hPost, by simp [hxs], by simp [hx, h1], h2, h3⟩

private theorem k23Bar_not_inFlight {N : Nat} {h : History} (hOk : K23BarHistOk N h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  rintro ⟨t, hP, _⟩
  have hZero : ((h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t))) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp only [List.mem_filterMap] at hx
    obtain ⟨o, ho, hEv⟩ := hx
    simp only [decide_eq_true_eq]
    intro hEq
    rcases x with ⟨a', e'⟩
    dsimp only at hEq; subst hEq
    exact (hOk o ho).2.1 a' t hEv
  unfold Transfer.pending at hP
  rw [hZero] at hP; omega

private theorem directHB_lift_isK23 {N C T : Nat} {h : History} (hOk : K23BarHistOk N h)
    {p : Addr} (_hp : p.region ≠ ⟨"barrier_signal"⟩)
    {k₁ k₂ : Nat} (h1 : k₁ < (h.filter isK23Occ).length) (h2 : k₂ < (h.filter isK23Occ).length)
    (hD : DirectHB (memRoutedExtK23Launch N C T) (h.filter isK23Occ) p k₁ k₂) :
    DirectHB (memRoutedExtK23WithBarrierLaunch N C T) h p
      (k23FilterEmb isK23Occ h k₁ h1).val (k23FilterEmb isK23Occ h k₂ h2).val := by
  obtain ⟨x, y, hxk1, hyk2, hklt, hCase⟩ := hD
  have hxEq : h[(k23FilterEmb isK23Occ h k₁ h1).val]? = some x := by
    rw [List.getElem?_eq_getElem (k23FilterEmb isK23Occ h k₁ h1).isLt, k23FilterEmb_get]
    rwa [List.getElem?_eq_getElem h1] at hxk1
  have hyEq : h[(k23FilterEmb isK23Occ h k₂ h2).val]? = some y := by
    rw [List.getElem?_eq_getElem (k23FilterEmb isK23Occ h k₂ h2).isLt, k23FilterEmb_get]
    rwa [List.getElem?_eq_getElem h2] at hyk2
  have hMono : (k23FilterEmb isK23Occ h k₁ h1).val < (k23FilterEmb isK23Occ h k₂ h2).val :=
    k23FilterEmb_mono isK23Occ h k₁ k₂ h1 h2 hklt
  have hTakeOk : ∀ n, K23BarHistOk N (h.take n) := fun n o ho => hOk o (List.mem_of_mem_take ho)
  have hxMem : x ∈ h.filter isK23Occ := List.mem_of_getElem? hxk1
  have hK23x : isK23Occ x = Bool.true := (List.mem_filter.mp hxMem).2
  have hEmbLt : ∀ k' (hk' : k' < (h.filter isK23Occ).length),
      (k23FilterEmb isK23Occ h k₁ h1).val < (k23FilterEmb isK23Occ h k' hk').val →
      (k23FilterEmb isK23Occ h k' hk').val < (k23FilterEmb isK23Occ h k₂ h2).val →
      k₁ < k' ∧ k' < k₂ := by
    intro k' hk' hlt1 hlt2
    constructor
    · by_contra hle
      rcases Nat.lt_or_eq_of_le (Nat.le_of_not_lt hle) with hlt' | rfl
      · exact Nat.lt_asymm hlt1 (k23FilterEmb_mono isK23Occ h k' k₁ hk' h1 hlt')
      · exact Nat.lt_irrefl _ hlt1
    · by_contra hle
      rcases Nat.lt_or_eq_of_le (Nat.le_of_not_lt hle) with hlt' | rfl
      · exact Nat.lt_asymm hlt2 (k23FilterEmb_mono isK23Occ h k₂ k' h2 hk' hlt')
      · exact Nat.lt_irrefl _ hlt2
  refine ⟨x, y, hxEq, hyEq, hMono, ?_⟩
  rcases hCase with hPO | hRound | hInit | hSync | hCount | hBar | hQuiet
  · exact Or.inl hPO
  · right; left
    obtain ⟨c, a, b, m, m', members, k, hIsBar, hRos, hNodup, ha, hb, hInit0, hkPos, _, hSrc, hDst, hOnly, ⟨hArr1, hArr2⟩, hPair⟩ := hRound
    have hcNotBS : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
      intro r t hEq; rw [hEq] at hIsBar; exact False.elim hIsBar
    refine ⟨c, a, b, m, m', members, k, hIsBar, hRos, hNodup, ha, hb, hInit0, hkPos, hMono, ?_, ?_, ?_, ?_, hPair⟩
    · rw [hxEq]; simpa [hxk1] using hSrc
    · rw [hyEq]; simpa [hyk2] using hDst
    · intro z hz ae hEv bump hBump hEqC
      have hzOk := hOk z (List.mem_of_mem_take hz)
      cases hKz : isK23Occ z with
      | «true» =>
        have hzFilt : z ∈ (h.filter isK23Occ).take k₂ := by
          rw [← k23FilterEmb_take_filter isK23Occ h k₂ h2]
          exact List.mem_filter.mpr ⟨hz, hKz⟩
        exact hOnly z hzFilt ae hEv bump hBump hEqC
      | «false» =>
        have hEvB : z.event? = some (ae.1, .bump bump) := by
          cases hE : ae.2 with
          | bump b' =>
            simp only [Event.bump?, hE, Option.mem_def, Option.some.injEq] at hBump
            subst hBump; exact hEv.trans (by cases ae; dsimp only at hE; rw [hE])
          | complete t =>
            exact False.elim ((hzOk.2.2.1 hKz).2.2.2.2 ae.1 t (hEv.trans (by cases ae; dsimp only at hE; rw [hE])))
          | _ => simp [Event.bump?, hE] at hBump
        obtain ⟨r, t, hBS⟩ := (hzOk.2.2.1 hKz).2.2.1 ae.1 bump hEvB
        exact False.elim (hcNotBS r t (hEqC.symm.trans hBS))
    · constructor
      · dsimp only
        rw [← arrivals_filter_isK23 c m hcNotBS a (h.take _) (hTakeOk _), k23FilterEmb_take_succ_filter]
        exact hArr1
      · intro who hwho
        dsimp only
        rw [← arrivals_filter_isK23 c m hcNotBS who (h.take _) (hTakeOk _), k23FilterEmb_take_filter]
        exact hArr2 who hwho
  · obtain ⟨a, t, hEv, _⟩ := hInit
    exact False.elim ((hOk x (List.mem_of_getElem? hxEq)).2.1 a t hEv)
  · right; right; right; left
    obtain ⟨a, b, c, m, hEvX, hEvY, hRel, ⟨_, hMidExt, hNotBar⟩, hSE⟩ := hSync
    have hcNotBS : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
      intro r t hEq
      have hAcc : ∃ k' m', x.access ⟨.global r, ⟨"barrier_signal"⟩, t⟩ k' m' := by
        cases x with
        | segment _ _ _ => simp [Occurrence.event?] at hEvX
        | delivered a' t' s' => exact False.elim ((hOk _ (List.mem_of_getElem? hxEq)).1 a' t' s' rfl)
        | issued prog em =>
          simp only [Occurrence.event?, Option.some.injEq] at hEvX
          rw [← hEvX] at hRel
          cases hE : em.event with
          | access k' q' m' =>
            simp only [Event.releaseOf?, hE] at hRel
            split_ifs at hRel with hw
            simp only [Option.some.injEq, Prod.mk.injEq] at hRel
            have hq : q' = ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by injection (hRel.1.trans hEq)
            subst hq; exact ⟨k', m', by simp [Occurrence.access, hE, Event.accesses]⟩
          | bump bp =>
            simp only [Event.releaseOf?, hE, Option.some.injEq, Prod.mk.injEq] at hRel
            have hbp : bp.counter = .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := hRel.1.trans hEq
            exact ⟨bp.op.kind, bp.mode, by simp [Occurrence.access, hE, Event.accesses, Bump.accesses, hbp]⟩
          | complete tr =>
            simp only [Event.releaseOf?, hE, Option.map_eq_some_iff] at hRel
            obtain ⟨bp, hbp, hbpEq⟩ := hRel
            have hbc : bp.counter = .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := (Prod.mk.inj hbpEq).1.trans hEq
            exact ⟨bp.op.kind, bp.mode, by simp [Occurrence.access, hE, Event.accesses, hbp, Bump.accesses, hbc]⟩
          | _ => simp [Event.releaseOf?, hE] at hRel
      obtain ⟨k', m', hA⟩ := hAcc
      exact (hOk x (List.mem_of_getElem? hxEq)).2.2.2 hK23x _ k' m' hA rfl
    refine ⟨a, b, c, m, hEvX, hEvY, hRel, ⟨hMono, ?_, hNotBar⟩, hSE⟩
    intro k z hlt1 hlt2 hzk
    have hkLt : k < h.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hzk; cases hzk
    have hzEq : h[k] = z := Option.some.inj (by rwa [List.getElem?_eq_getElem hkLt] at hzk)
    cases hKz : isK23Occ z with
    | «true» =>
      obtain ⟨k', hk', hEmb⟩ := k23FilterEmb_surj isK23Occ h k hkLt (by rwa [hzEq])
      have ⟨hlt1', hlt2'⟩ := hEmbLt k' hk' (by rwa [hEmb]) (by rwa [hEmb])
      have hzk' : (h.filter isK23Occ)[k']? = some z := by
        rw [List.getElem?_eq_getElem hk', ← k23FilterEmb_get isK23Occ h k' hk',
          ← List.getElem?_eq_getElem (k23FilterEmb isK23Occ h k' hk').isLt, hEmb]
        exact hzk
      exact hMidExt k' z hlt1' hlt2' hzk'
    | «false» =>
      have hzOk := hOk z (List.mem_of_getElem? hzk)
      cases c with
      | word q =>
        intro k' m' hAcc _
        obtain ⟨r, _, _, hSp, hReg⟩ := (hzOk.2.2.1 hKz).2.1 q k' m' hAcc
        have hq : q = ⟨.global r, ⟨"barrier_signal"⟩, q.offset⟩ := by
          cases q; dsimp only at hSp hReg; subst hSp; subst hReg; rfl
        exact False.elim (hcNotBS r q.offset (by rw [hq]))
      | phase _ _ | rendezvous _ | delivered _ =>
        intro e hEv bp hBp hEqC
        have hEvB : z.event? = some (e.1, .bump bp) := by
          cases hE : e.2 with
          | bump b' =>
            simp only [Event.bump?, hE, Option.mem_def, Option.some.injEq] at hBp
            subst hBp; exact hEv.trans (by cases e; dsimp only at hE; rw [hE])
          | complete t =>
            exact False.elim ((hzOk.2.2.1 hKz).2.2.2.2 e.1 t (hEv.trans (by cases e; dsimp only at hE; rw [hE])))
          | _ => simp [Event.bump?, hE] at hBp
        obtain ⟨r, t, hBS⟩ := (hzOk.2.2.1 hKz).2.2.1 e.1 bp hEvB
        exact False.elim (hcNotBS r t (hEqC.symm.trans hBS))
  · right; right; right; right; left
    obtain ⟨a, ev, b, c, amount, m, cmp, n, m', _, hSrc, hBump, hDst, hCmp, hNotBar, hMidAdd, hPair⟩ := hCount
    have hcNotBS : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
      intro r t hEq
      have hEvX : x.event? = some (a, ev) := by simpa [hxk1] using hSrc
      have hAcc : x.access ⟨.global r, ⟨"barrier_signal"⟩, t⟩ .update m := by
        cases x with
        | segment _ _ _ => simp [Occurrence.event?] at hEvX
        | delivered a' t' s' => exact False.elim ((hOk _ (List.mem_of_getElem? hxEq)).1 a' t' s' rfl)
        | issued prog em =>
          simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hEvX
          rw [← hEvX.2] at hBump
          cases hE : em.event with
          | bump bp =>
            simp only [Event.bump?, hE, Option.some.injEq] at hBump
            subst hBump; simp [Occurrence.access, hE, Event.accesses, Bump.accesses, hEq, SignalOp.kind]
          | complete tr =>
            simp only [Event.bump?, hE] at hBump
            simp [Occurrence.access, hE, Event.accesses, hBump, Bump.accesses, hEq, SignalOp.kind]
          | _ => simp [Event.bump?, hE] at hBump
      exact (hOk x (List.mem_of_getElem? hxEq)).2.2.2 hK23x _ .update m hAcc rfl
    refine ⟨a, ev, b, c, amount, m, cmp, n, m', hMono, ?_, hBump, ?_, hCmp, hNotBar, ?_, hPair⟩
    · rw [hxEq]; simpa [hxk1] using hSrc
    · rw [hyEq]; simpa [hyk2] using hDst
    · intro k z hlt1 hlt2 hzk
      have hkLt : k < h.length := by
        by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hzk; cases hzk
      have hzEq : h[k] = z := Option.some.inj (by rwa [List.getElem?_eq_getElem hkLt] at hzk)
      cases hKz : isK23Occ z with
      | «true» =>
        obtain ⟨k', hk', hEmb⟩ := k23FilterEmb_surj isK23Occ h k hkLt (by rwa [hzEq])
        have ⟨hlt1', hlt2'⟩ := hEmbLt k' hk' (by rwa [hEmb]) (by rwa [hEmb])
        have hzk' : (h.filter isK23Occ)[k']? = some z := by
          rw [List.getElem?_eq_getElem hk', ← k23FilterEmb_get isK23Occ h k' hk',
            ← List.getElem?_eq_getElem (k23FilterEmb isK23Occ h k' hk').isLt, hEmb]
          exact hzk
        exact hMidAdd k' z hlt1' hlt2' hzk'
      | «false» =>
        have hzOk := hOk z (List.mem_of_getElem? hzk)
        cases z with
        | segment ag rs ws =>
          intro q hcq hqMem
          obtain ⟨r, _, _, hSp, hReg⟩ := (hzOk.2.2.1 hKz).2.1 q .store .plain hqMem
          have hq : q = ⟨.global r, ⟨"barrier_signal"⟩, q.offset⟩ := by
            cases q; dsimp only at hSp hReg; subst hSp; subst hReg; rfl
          exact hcNotBS r q.offset (hcq.trans (by rw [hq]))
        | delivered a' t' s' => exact False.elim (hzOk.1 a' t' s' rfl)
        | issued prog em =>
          cases hE : em.event with
          | access k' q' m' =>
            simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, hE]
            intro hcq
            obtain ⟨r, _, _, hSp, hReg⟩ := (hzOk.2.2.1 hKz).2.1 q' k' m' (by simp [Occurrence.access, hE, Event.accesses])
            have hq : q' = ⟨.global r, ⟨"barrier_signal"⟩, q'.offset⟩ := by
              cases q'; dsimp only at hSp hReg; subst hSp; subst hReg; rfl
            exact False.elim (hcNotBS r q'.offset (hcq.trans (by rw [hq])))
          | bump bp =>
            simp only [Occurrence.onlyAddsTo, Event.onlyAddsTo, hE]
            intro hbc
            obtain ⟨r, t, hBS⟩ := (hzOk.2.2.1 hKz).2.2.1 em.actor bp (by simp [Occurrence.event?, hE])
            exact False.elim (hcNotBS r t (hbc.symm.trans hBS))
          | complete tr =>
            exact False.elim ((hzOk.2.2.1 hKz).2.2.2.2 em.actor tr (by simp [Occurrence.event?, hE]))
          | _ => simp [Occurrence.onlyAddsTo, Event.onlyAddsTo, hE]
  · obtain ⟨a, t, st, _, _, _, hDel, _⟩ := hBar
    rw [hxk1] at hDel; cases hDel
    exact False.elim ((hOk _ (List.mem_of_getElem? hxEq)).1 a t st rfl)
  · obtain ⟨a, t, st, _, _, _, _, _, hDel, _⟩ := hQuiet
    rw [hxk1] at hDel; cases hDel
    exact False.elim ((hOk _ (List.mem_of_getElem? hxEq)).1 a t st rfl)

private theorem hb_lift_isK23 {N C T : Nat} {h : History} (hOk : K23BarHistOk N h)
    {p : Addr} (hp : p.region ≠ ⟨"barrier_signal"⟩)
    {k₁ k₂ : Nat} (h1 : k₁ < (h.filter isK23Occ).length) (h2 : k₂ < (h.filter isK23Occ).length)
    (hHB : HB (memRoutedExtK23Launch N C T) (h.filter isK23Occ) p k₁ k₂) :
    HB (memRoutedExtK23WithBarrierLaunch N C T) h p
      (k23FilterEmb isK23Occ h k₁ h1).val (k23FilterEmb isK23Occ h k₂ h2).val := by
  induction hHB with
  | single d => exact .single (directHB_lift_isK23 hOk hp h1 h2 d)
  | @tail mid b _ d ih =>
    have hMid : mid < (h.filter isK23Occ).length := by
      obtain ⟨x, _, hxm, _, _, _⟩ := d
      by_contra hge
      rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hxm; cases hxm
    exact .tail (ih hMid) (directHB_lift_isK23 hOk hp hMid h2 d)

private def K23BarWordStateOk (N r : Nat) (σ₀ m : DistState) : Option (Cursor MemK23BarPC) → Prop
  | none =>
    ∀ t < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
      m.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1)
  | some (.ready (.inr (.bumpWord t))) =>
    t < N ∧
    (∀ t' < t, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat n →
      m.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat (n + 1)) ∧
    (∀ t', t ≤ t' → t' < N → m.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩)
  | some (.ready (.inr .done)) =>
    ∀ t < N, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
      m.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1)
  | some (.waiting h tl k) =>
    tl = [] ∧ ∃ t < N, liftNextR (k23BarWordNext N r (.bumpWord t)) = .emitGroup h [] k ∧
      (∀ t' < t, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat n →
        m.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat (n + 1)) ∧
      (∀ t', t ≤ t' → t' < N → m.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩)
  | some (.ready (.inl _)) => False

/-- Combined invariant linking any reachable state `s` of `memRoutedExtK23WithBarrierLaunch N C T`
to a valid projected run of `memRoutedExtK23Launch N C T` plus exact `barrier_signal` progress! -/
private structure K23BarInv (N C T : Nat) (σ₀ : DistState) (s : Config MemK23BarPC) : Prop where
  pend_nil : s.pending = []
  hist_ok : K23BarHistOk N s.history
  bs_other : ∀ p : Addr, p.region = ⟨"barrier_signal"⟩ →
    (∀ r t, r < N → t < N → p ≠ ⟨.global r, ⟨"barrier_signal"⟩, t⟩) → s.mem.cell p = σ₀.cell p
  bar_ok : ∀ r < N, K23BarWordStateOk N r σ₀ s.mem (s.pc (k23BarWordAgent r))
  k23_pc_shape : ∀ a, (∀ r < N, a ≠ k23BarWordAgent r) →
    (s.pc a = none ∨ ∃ c : Cursor MemK23PC, s.pc a = some (liftK23Cursor c))
  k23_run : ∃ scK23 : Schedule,
    Run (memRoutedExtK23Launch N C T) ((memRoutedExtK23Launch N C T).initial σ₀) scK23
      { mem := overrideBS s.mem σ₀
        pending := []
        history := s.history.filter isK23Occ
        pc := fun a => (s.pc a).bind projK23Cursor }

private theorem extCtrlAddr_region_ne_bs (c s d : Nat) (sl : Fin 4) :
    (extCtrlAddr c s d sl).region ≠ ⟨"barrier_signal"⟩ := by
  fin_cases sl <;> simp [extCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr]

private theorem memK23_no_bs_emission (N C T : Nat) (a : Agent) (pc : MemK23PC) (σ : DistState)
    (h : Emission) (tl : List Emission) (k : List (Option MemCell) → MemK23PC)
    (hNx : ((memRoutedExtK23Launch N C T).program a).next pc σ = .emitGroup h tl k) :
    tl = [] ∧
    (∀ kk p m, (kk, p, m) ∈ h.event.accesses → p.region ≠ ⟨"barrier_signal"⟩) ∧
    (∀ t, h.event ≠ .initiate t) ∧
    (∀ b, h.event.bump? = some b → ∀ r t, b.counter ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩) ∧
    (∀ c cmp n m, h.event = .wait c cmp n m → ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩) ∧
    (∀ r < N, a ≠ k23BarWordAgent r) := by
  simp only [memRoutedExtK23Launch, memRoutedExtK23LaunchWith] at hNx
  cases hN : notifyRank? N a with
  | some r =>
    have ha : a = notifyAgent r := notifyRank?_eq_some_iff.mp hN
    rw [hN] at hNx
    have hDisj : ∀ r' < N, a ≠ k23BarWordAgent r' := fun r' _ hEq =>
      k23BarWordAgent_ne_notifyAgent r' r (hEq.symm.trans ha)
    cases pc <;> simp only [memK23Block0Next] at hNx
    all_goals (try split_ifs at hNx) <;> cases hNx
    all_goals refine ⟨rfl, ?_, by simp,
      fun b hb r' t => by simp [Event.bump?] at hb; try (subst hb; simp [notifyBarrierCounter]),
      fun c cmp n m hw r' t => by cases hw; try simp [notifyBarrierCounter],
      hDisj⟩
    all_goals (
      intro _ p _ hm
      simp only [Event.accesses, Bump.accesses, notifyBarrierCounter, List.mem_singleton, List.not_mem_nil, Prod.mk.injEq] at hm)
    all_goals (
      obtain ⟨_, rfl, _⟩ := hm
      first
      | exact extCtrlAddr_region_ne_bs _ _ _ _
      | (simp only [numTokensPerRankAddr, TileScaleDeepEPV1.NotifyRepairContract.perRankBufAddr, rankPrefixAddr]; decide))
  | none =>
    rw [hN] at hNx
    cases hC : chPrefixCoords? N C a with
    | none => rw [hC] at hNx; cases hNx
    | some sdc =>
      rcases sdc with ⟨s, d, c⟩
      have ha : a = chPrefixAgent s.val d.val c.val := chPrefixCoords?_eq_some_iff.mp hC
      rw [hC] at hNx
      have hDisj : ∀ r' < N, a ≠ k23BarWordAgent r' := fun r' _ hEq =>
        k23BarWordAgent_ne_chPrefixAgent r' s.val d.val c.val (hEq.symm.trans ha)
      cases pc <;> simp only [memK23Block1Next] at hNx
      all_goals (try split_ifs at hNx) <;> cases hNx
      all_goals refine ⟨rfl, ?_, by simp,
        fun b hb r' t => by simp [Event.bump?] at hb; try (subst hb; simp [chPrefixBarCounter]),
        fun c' cmp n m hw r' t => by cases hw; try simp [chPrefixBarCounter],
        hDisj⟩
      all_goals (
        intro _ p _ hm
        simp only [Event.accesses, Bump.accesses, chPrefixBarCounter, List.mem_singleton, List.not_mem_nil, Prod.mk.injEq] at hm
        try (obtain ⟨_, rfl, _⟩ := hm; simp [isTokenInRankAddr, chPrefixAddr]))

private def notGroupAgent : Agent → Prop
  | .group _ _ => False
  | _ => True

private theorem k23_isK23Occ_of_ne_group (a : Agent) (_ha : ∀ r < N, a ≠ k23BarWordAgent r)
    (hStart : ∃ kpc, (memRoutedExtK23Launch N C T).start a = some kpc) :
    notGroupAgent a := by
  obtain ⟨kpc, hS⟩ := hStart
  simp only [memRoutedExtK23Launch, memRoutedExtK23LaunchWith] at hS
  cases hN : notifyRank? N a with
  | some r => have := notifyRank?_eq_some_iff.mp hN; rw [this]; trivial
  | none =>
    rw [hN] at hS
    cases hC : chPrefixCoords? N C a with
    | none => rw [hC] at hS; cases hS
    | some sdc =>
      rcases sdc with ⟨s, d, c⟩
      have := chPrefixCoords?_eq_some_iff.mp hC; rw [this]; trivial

private theorem k23BarInv_init (N C T : Nat) (σ₀ : DistState) :
    K23BarInv N C T σ₀ ((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀) where
  pend_nil := rfl
  hist_ok _ ho := nomatch ho
  bs_other _ _ _ := rfl
  bar_ok r hr := by
    have hNone : (memRoutedExtK23Launch N C T).start (k23BarWordAgent r) = none := by
      simp [memRoutedExtK23Launch, memRoutedExtK23LaunchWith, notifyRank?, chPrefixCoords?, k23BarWordAgent]
    have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hr
    simp only [Launch.initial, memRoutedExtK23WithBarrierLaunch]
    rw [hNone]
    simp only [k23BarWordAgent, hr, ↓reduceIte, hN, Option.map_some]
    exact ⟨hN, fun _ ht => absurd ht (Nat.not_lt_zero _), fun _ _ _ => rfl⟩
  k23_pc_shape a ha := by
    simp only [Launch.initial, memRoutedExtK23WithBarrierLaunch]
    cases hS : (memRoutedExtK23Launch N C T).start a with
    | some kpc => right; exact ⟨.ready kpc, rfl⟩
    | none =>
      left
      cases a with
      | rank _ | cta _ | thread _ _ _ => rfl
      | group ct g =>
        cases ct with | mk r blk =>
        cases blk with
        | nil => rfl
        | cons bx rest =>
          cases rest with
          | cons _ _ => cases bx <;> rfl
          | nil =>
            cases bx with
            | succ _ => rfl
            | zero =>
              cases g with
              | succ _ => rfl
              | zero =>
                by_cases hr : r < N
                · exact absurd rfl (ha r hr)
                · simp [hr]
  k23_run := by
    refine ⟨[], ?_⟩
    have hMem : overrideBS σ₀ σ₀ = σ₀ := by
      cases σ₀; simp [overrideBS]
    have hPc : (fun a => (((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀).pc a).bind projK23Cursor) =
        ((memRoutedExtK23Launch N C T).initial σ₀).pc := by
      funext a
      simp only [Launch.initial, memRoutedExtK23WithBarrierLaunch]
      cases hS : (memRoutedExtK23Launch N C T).start a with
      | some kpc => rfl
      | none =>
        cases a with
        | rank _ | cta _ | thread _ _ _ => rfl
        | group ct g =>
          cases ct with | mk r blk =>
          cases blk with
          | nil => rfl
          | cons bx rest =>
            cases rest with
            | cons _ _ => cases bx <;> rfl
            | nil =>
              cases bx with
              | succ _ => rfl
              | zero =>
                cases g with
                | succ _ => rfl
                | zero => by_cases hr : r < N <;> simp [hr, projK23Cursor]
    have hEq : ({
        mem := overrideBS ((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀).mem σ₀
        pending := []
        history := ((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀).history.filter isK23Occ
        pc := fun a => (((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀).pc a).bind projK23Cursor } : Config MemK23PC) =
        (memRoutedExtK23Launch N C T).initial σ₀ :=
      congrArg₂ (fun m p => ({ mem := m, pending := [], history := [], pc := p } : Config MemK23PC)) hMem hPc
    rw [hEq]; exact Run.nil _

private theorem memK23_waiting_has_next (N C T : Nat) (σ₀ : DistState) {sc : Schedule} {g : Config MemK23PC}
    (hRun : Run (memRoutedExtK23Launch N C T) ((memRoutedExtK23Launch N C T).initial σ₀) sc g)
    {a : Agent} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → MemK23PC}
    (hAt : g.pc a = some (.waiting h tl k)) :
    ∃ pc, ((memRoutedExtK23Launch N C T).program a).next pc g.mem = .emitGroup h tl k := by
  have hGo : ∀ {s0 g0 : Config MemK23PC} {sc0 : Schedule},
      Run (memRoutedExtK23Launch N C T) s0 sc0 g0 →
      (∀ b h' tl' k', s0.pc b = some (.waiting h' tl' k') →
        ∃ pc', ((memRoutedExtK23Launch N C T).program b).next pc' s0.mem = .emitGroup h' tl' k') →
      ∀ b h' tl' k', g0.pc b = some (.waiting h' tl' k') →
        ∃ pc', ((memRoutedExtK23Launch N C T).program b).next pc' g0.mem = .emitGroup h' tl' k' := by
    intro s0 g0 sc0 hR0 hI0
    induction hR0 with
    | nil => exact hI0
    | @cons s1 s2 g1 ch1 sc1 hSt0 _ ih0 =>
      apply ih0
      intro b h' tl' k' hb
      cases hSt0 with
      | @segment b' pc' _ _ _ _ _ _ _ =>
        dsimp only at hb
        by_cases hbb : b = b'
        · subst hbb; rw [Function.update_self] at hb
          cases hNx' : ((memRoutedExtK23Launch N C T).program b).next pc' s1.mem with
          | finish => rw [hNx'] at hb; cases hb
          | emitGroup h1 t1 k1 =>
            rw [hNx'] at hb
            simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hb
            obtain ⟨rfl, rfl, rfl⟩ := hb; exact ⟨pc', hNx'⟩
        · rw [Function.update_of_ne hbb] at hb; exact hI0 b h' tl' k' hb
      | @fire b' _ _ _ _ _ _ _ _ =>
        dsimp only at hb
        by_cases hbb : b = b'
        · subst hbb; rw [Function.update_self] at hb; cases hb
        · rw [Function.update_of_ne hbb] at hb; exact hI0 b h' tl' k' hb
      | deliver => exact hI0 b h' tl' k' hb
  exact hGo hRun (fun b _ _ _ hW => by simp [Launch.initial] at hW) a h tl k hAt

private theorem k23BarInv_step (N C T : Nat) (σ₀ : DistState) {s s' : Config MemK23BarPC} {ch : Choice}
    (hInv : K23BarInv N C T σ₀ s) (hStep : step (memRoutedExtK23WithBarrierLaunch N C T) s ch s') :
    K23BarInv N C T σ₀ s' := by
  obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
  cases hStep with
  | @segment a pc seg mem atPC hCode _ _ hSucc =>
    have hseg : seg = idleSegment a := by rw [hCode]; rfl
    subst hseg; simp [idleSegment] at hSucc; subst hSucc
    by_cases hBarA : ∃ r < N, a = k23BarWordAgent r
    · -- Barrier-word agent segment step (stutter for K23!)
      obtain ⟨r, hr, rfl⟩ := hBarA
      have hBok := hInv.bar_ok r hr; rw [atPC] at hBok
      cases pc with
      | inl _ => exact False.elim hBok
      | inr bpc =>
        have hFiltEq : (s.history ++ [Occurrence.segment (k23BarWordAgent r) ∅ ∅]).filter isK23Occ = s.history.filter isK23Occ := by
          simp [List.filter_append, isK23Occ, Occurrence.program?, k23BarWordAgent]
        have hPcProjEq : (fun b => (Function.update s.pc (k23BarWordAgent r)
            (((memRoutedExtK23WithBarrierLaunch N C T).program (k23BarWordAgent r)).next (.inr bpc) s.mem).cursor b).bind projK23Cursor) =
            (fun b => (s.pc b).bind projK23Cursor) := by
          funext b
          by_cases hb : b = k23BarWordAgent r
          · subst hb; rw [Function.update_self, atPC]
            cases bpc with
            | bumpWord t =>
              simp only [memRoutedExtK23WithBarrierLaunch, k23BarWordAgent, hr, ↓reduceIte, k23BarWordNext,
                hBok.1, liftNextR, Next.cursor, Option.bind_some, projK23Cursor]
              have hNotInl : ¬ ∀ _vs : List (Option MemCell), ∃ kpc, (Sum.inr (if t + 1 < N then K23BarWordPC.bumpWord (t + 1) else .done) : MemK23BarPC) = .inl kpc := by
                intro h; obtain ⟨_, hEq⟩ := h []; cases hEq
              rw [dif_neg hNotInl]
            | done => simp [memRoutedExtK23WithBarrierLaunch, k23BarWordAgent, hr, k23BarWordNext, liftNextR, Next.cursor, projK23Cursor]
          · rw [Function.update_of_ne hb]
        refine ⟨hInv.pend_nil, ?_, hInv.bs_other, ?_, ?_, ⟨scK23, by simpa [idleSegment, hFiltEq, hPcProjEq] using hRunK23⟩⟩
        · intro o ho
          simp only [List.mem_append, List.mem_singleton] at ho
          rcases ho with ho | rfl
          · exact hInv.hist_ok o ho
          · refine ⟨(fun _ _ _ h => nomatch h), fun _ _ h => (by simp [Occurrence.event?] at h),
              fun _ => ⟨⟨r, hr, rfl, rfl⟩, fun _ k m hA => (by cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at hA),
                fun _ _ h => (by simp [Occurrence.event?] at h), fun _ _ _ _ _ h => (by simp [Occurrence.event?] at h),
                fun _ _ h => (by simp [Occurrence.event?] at h)⟩,
              fun hT => (by simp [isK23Occ, Occurrence.program?, k23BarWordAgent] at hT)⟩
        · intro r' hr'
          dsimp only
          by_cases hrr : r' = r
          · subst r'; rw [Function.update_self]
            cases bpc with
            | bumpWord t =>
              simp only [memRoutedExtK23WithBarrierLaunch, k23BarWordAgent, hr', ↓reduceIte, k23BarWordNext,
                hBok.1, liftNextR, Next.cursor]
              exact ⟨rfl, t, hBok.1, by simp [k23BarWordNext, hBok.1, liftNextR, k23BarWordAgent], hBok.2.1, hBok.2.2⟩
            | done =>
              simp only [memRoutedExtK23WithBarrierLaunch, k23BarWordAgent, hr', ↓reduceIte, k23BarWordNext,
                liftNextR, Next.cursor]
              exact hBok
          · rw [Function.update_of_ne (fun h => hrr (k23BarWordAgent_inj h))]; exact hInv.bar_ok r' hr'
        · intro b hb; dsimp only; rw [Function.update_of_ne (hb r hr)]; exact hInv.k23_pc_shape b hb
    · -- K23 agent segment step (projects 1-to-1 to K23!)
      have hNotBar : ∀ r < N, a ≠ k23BarWordAgent r := fun r hr hEq => hBarA ⟨r, hr, hEq⟩
      rcases hInv.k23_pc_shape a hNotBar with hNone | ⟨c, hC⟩
      · rw [hNone] at atPC; cases atPC
      · rw [hC] at atPC
        cases c with
        | waiting _ _ _ => simp [liftK23Cursor] at atPC
        | ready kpc =>
          simp only [liftK23Cursor, Option.some.injEq, Cursor.ready.injEq] at atPC; subst atPC
          have hIsNotGroup : notGroupAgent a := by
            have hK23At : (s.pc a).bind projK23Cursor = some (.ready kpc) := by simp only [hC, Option.bind_some, projK23Cursor_lift]
            -- From `hRunK23`, any agent with non-none PC in K23 must have `start ≠ none`, hence not `.group`!
            have hNotG : ∀ {s0 g0 : Config MemK23PC} {sc0 : Schedule},
                Run (memRoutedExtK23Launch N C T) s0 sc0 g0 →
                (∀ b, s0.pc b ≠ none → notGroupAgent b) →
                ∀ b, g0.pc b ≠ none → notGroupAgent b := by
              intro s0 g0 sc0 hR0 hI0
              induction hR0 with
              | nil => exact hI0
              | cons hSt0 _ ih0 =>
                apply ih0
                intro b hb
                cases hSt0 with
                | @segment b' _ _ _ at' _ _ _ _ =>
                  dsimp only at hb
                  by_cases hbb : b = b'
                  · subst hbb; exact hI0 b (by simp [at'])
                  · rw [Function.update_of_ne hbb] at hb; exact hI0 b hb
                | @fire b' _ _ _ _ _ at' _ _ =>
                  dsimp only at hb
                  by_cases hbb : b = b'
                  · subst hbb; exact hI0 b (by simp [at'])
                  · rw [Function.update_of_ne hbb] at hb; exact hI0 b hb
                | deliver => exact hI0 b hb
            exact hNotG hRunK23 (fun b hb => by
              simp only [Launch.initial] at hb
              cases hS : (memRoutedExtK23Launch N C T).start b with
              | none => simp [hS] at hb
              | some k0 => exact k23_isK23Occ_of_ne_group b (fun _ _ hEq => by
                  rw [hEq] at hS; simp [memRoutedExtK23Launch, memRoutedExtK23LaunchWith, notifyRank?, chPrefixCoords?, k23BarWordAgent] at hS) ⟨k0, hS⟩)
              a (by simp [hK23At])
          have hIsK23 : isK23Occ (Occurrence.segment a ∅ ∅) = Bool.true := by
            cases a with | group _ _ => exact False.elim hIsNotGroup | _ => rfl
          have hFiltEq : (s.history ++ [Occurrence.segment a ∅ ∅]).filter isK23Occ = s.history.filter isK23Occ ++ [Occurrence.segment a ∅ ∅] := by
            simp [List.filter_append, hIsK23]
          have hNextEq : ((memRoutedExtK23Launch N C T).program a).next kpc (overrideBS s.mem σ₀) =
              ((memRoutedExtK23Launch N C T).program a).next kpc s.mem := rfl
          have hLiftCur : (((memRoutedExtK23WithBarrierLaunch N C T).program a).next (.inl kpc) s.mem).cursor =
              (((memRoutedExtK23Launch N C T).program a).next kpc s.mem).cursor.map liftK23Cursor := by
            simp only [memRoutedExtK23WithBarrierLaunch]
            cases ((memRoutedExtK23Launch N C T).program a).next kpc s.mem <;> rfl
          have hPcProjEq : (fun b => (Function.update s.pc a
              (((memRoutedExtK23WithBarrierLaunch N C T).program a).next (.inl kpc) s.mem).cursor b).bind projK23Cursor) =
              Function.update (fun b => (s.pc b).bind projK23Cursor) a
                (((memRoutedExtK23Launch N C T).program a).next kpc (overrideBS s.mem σ₀)).cursor := by
            funext b
            by_cases hba : b = a
            · subst hba; rw [Function.update_self, Function.update_self, hLiftCur, hNextEq]
              cases (((memRoutedExtK23Launch N C T).program b).next kpc s.mem).cursor with
              | none => rfl
              | some c' => exact projK23Cursor_lift c'
            · rw [Function.update_of_ne hba, Function.update_of_ne hba]
          have hStepK23 := step.segment (l := memRoutedExtK23Launch N C T)
            (s := { mem := overrideBS s.mem σ₀, pending := [], history := s.history.filter isK23Occ,
                    pc := fun b => (s.pc b).bind projK23Cursor })
            (a := a) (pc := kpc) (seg := idleSegment a) (mem := overrideBS s.mem σ₀)
            (by simp only [hC, Option.bind_some, projK23Cursor_lift]) rfl rfl (fun _ hp => by simp [idleSegment] at hp) rfl
          refine ⟨hInv.pend_nil, ?_, hInv.bs_other, ?_, ?_, ⟨scK23 ++ [.agent a], ?_⟩⟩
          · intro o ho
            simp only [List.mem_append, List.mem_singleton] at ho
            rcases ho with ho | rfl
            · exact hInv.hist_ok o ho
            · refine ⟨(fun _ _ _ h => nomatch h), fun _ _ h => (by simp [Occurrence.event?] at h),
                fun hF => (by simp [idleSegment, hIsK23] at hF),
                fun _ _ k m hA => (by cases k <;> cases m <;> simp [Occurrence.access, idleSegment] at hA)⟩
          · intro r hr; dsimp only; rw [Function.update_of_ne (Ne.symm (hNotBar r hr))]; exact hInv.bar_ok r hr
          · intro b hb
            dsimp only
            by_cases hba : b = a
            · subst hba; rw [Function.update_self, hLiftCur]
              cases (((memRoutedExtK23Launch N C T).program b).next kpc s.mem).cursor with
              | none => left; rfl
              | some c' => right; exact ⟨c', rfl⟩
            · rw [Function.update_of_ne hba]; exact hInv.k23_pc_shape b hb
          · have hEnd := runTrans hRunK23 (Run.cons hStepK23 (Run.nil _))
            simpa [idleSegment, hFiltEq, hPcProjEq] using hEnd
  | @fire a h tl cont final values atPC hOwned hFG =>
    by_cases hBarA : ∃ r < N, a = k23BarWordAgent r
    · -- Barrier-word agent fire step (`discardAdd` on `barrier_signal[r, t]`, stutter for K23!)
      obtain ⟨r, hr, rfl⟩ := hBarA
      have hBok := hInv.bar_ok r hr; rw [atPC] at hBok
      obtain ⟨rfl, t0, ht0, hNx, hDoneT, hRemT⟩ := hBok
      simp only [k23BarWordNext, ht0, ↓reduceIte, liftNextR, Next.emitGroup.injEq] at hNx
      obtain ⟨rfl, _, rfl⟩ := hNx
      cases hFG with
      | cons _ _ _ hFire hRest =>
        cases hRest with
        | nil =>
          cases hFire with
          | discardAdd _ _ _ _ old hRead =>
            have hPutEq : (memRoutedExtK23WithBarrierLaunch N C T).cells.put s.mem ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ (.of .nat (old + 1)) =
                s.mem.putCell ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ (.of .nat (old + 1)) := rfl
            have hOverEq : overrideBS (s.mem.putCell ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ (.of .nat (old + 1))) σ₀ =
                overrideBS s.mem σ₀ := by
              unfold overrideBS; congr 1; funext p
              by_cases hp : p.region = ⟨"barrier_signal"⟩
              · simp [hp]
              · have hne : p ≠ ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ := fun hEq => hp (hEq ▸ rfl)
                simp [hp, DistState.putCell, hne]
            have hFiltEq : (s.history ++ [Occurrence.issued (k23BarWordAgent r)
                ⟨k23BarWordAgent r, .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t0⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩]).filter isK23Occ =
                s.history.filter isK23Occ := by
              simp [List.filter_append, isK23Occ, Occurrence.program?, k23BarWordAgent]
            have hPcProjEq : (fun b => (Function.update s.pc (k23BarWordAgent r)
                (some (.ready (.inr (if t0 + 1 < N then .bumpWord (t0 + 1) else .done)))) b).bind projK23Cursor) =
                (fun b => (s.pc b).bind projK23Cursor) := by
              funext b
              by_cases hb : b = k23BarWordAgent r
              · subst hb; rw [Function.update_self, atPC]
                simp only [Option.bind_some, projK23Cursor]
                have hNotInl : ¬ ∀ _vs : List (Option MemCell), ∃ kpc, (Sum.inr (if t0 + 1 < N then K23BarWordPC.bumpWord (t0 + 1) else .done) : MemK23BarPC) = .inl kpc := by
                  intro h; obtain ⟨_, hEq⟩ := h []; cases hEq
                rw [dif_neg hNotInl]
              · rw [Function.update_of_ne hb]
            refine ⟨hInv.pend_nil, ?_, ?_, ?_, ?_, ⟨scK23, by simpa [hPutEq, hOverEq, hFiltEq, hPcProjEq] using hRunK23⟩⟩
            · intro o ho
              simp only [List.mem_append, List.mem_singleton] at ho
              rcases ho with ho | rfl
              · exact hInv.hist_ok o ho
              · refine ⟨(fun _ _ _ h => nomatch h), fun _ _ h => (by simp [Occurrence.event?] at h),
                  fun _ => ⟨⟨r, hr, rfl, rfl⟩,
                    fun p k m hA => (by
                      simp only [Occurrence.access, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hA
                      obtain ⟨_, rfl, _⟩ := hA; exact ⟨r, hr, rfl, rfl, rfl⟩),
                    fun a' b hEv => (by
                      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq, Event.bump.injEq] at hEv
                      obtain ⟨_, rfl⟩ := hEv; exact ⟨r, t0, rfl⟩),
                    fun _ _ _ _ _ h => (by simp [Occurrence.event?] at h),
                    fun _ _ h => (by simp [Occurrence.event?] at h)⟩,
                  fun hT => (by simp [isK23Occ, Occurrence.program?, k23BarWordAgent] at hT)⟩
            · intro p hp hNotIn
              dsimp only
              rw [hPutEq, DistState.cell_putCell_ne _ (hNotIn r t0 hr ht0)]
              exact hInv.bs_other p hp hNotIn
            · intro r' hr'
              dsimp only
              by_cases hrr : r' = r
              · subst r'; rw [Function.update_self, hPutEq]
                have hDone' : ∀ t' < t0 + 1, ∀ n, σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat n →
                    (s.mem.putCell ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ (.of .nat (old + 1))).cell ⟨.global r, ⟨"barrier_signal"⟩, t'⟩ = .of .nat (n + 1) := by
                  intro t' ht' n hn
                  by_cases hEqT : t' = t0
                  · subst hEqT
                    have hCur := hRemT t' (le_refl _) ht0
                    simp only [Machine.count?, hCur, hn, MemCell.readAs_of_same, Option.some.injEq] at hRead
                    subst hRead; simp [DistState.putCell]
                  · simp [DistState.putCell, hEqT]; exact hDoneT t' (by omega) n hn
                by_cases hNext : t0 + 1 < N
                · rw [if_pos hNext]; refine ⟨hNext, hDone', fun t' h1 h2 => ?_⟩
                  simp [DistState.putCell, show t' ≠ t0 by omega]; exact hRemT t' (by omega) h2
                · rw [if_neg hNext]; exact fun t' ht' n hn => hDone' t' (by omega) n hn
              · rw [Function.update_of_ne (fun h => hrr (k23BarWordAgent_inj h)), hPutEq]
                have hOld := hInv.bar_ok r' hr'
                have hNe : ∀ t', (⟨.global r', ⟨"barrier_signal"⟩, t'⟩ : Addr) ≠ ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ :=
                  fun t' h => hrr (Space.global.inj (congrArg Addr.space h))
                cases hC : s.pc (k23BarWordAgent r') with
                | none => rw [hC] at hOld; exact fun t' ht' n hn => by simp [DistState.putCell, hNe t']; exact hOld t' ht' n hn
                | some cur =>
                  rw [hC] at hOld
                  cases cur with
                  | ready pc' =>
                    cases pc' with
                    | inl _ => exact False.elim hOld
                    | inr bpc' =>
                      cases bpc' with
                      | bumpWord t1 =>
                        exact ⟨hOld.1,
                          fun t' ht' n hn => by simp [DistState.putCell, hNe t']; exact hOld.2.1 t' ht' n hn,
                          fun t' h1 h2 => by simp [DistState.putCell, hNe t']; exact hOld.2.2 t' h1 h2⟩
                      | done => exact fun t' ht' n hn => by simp [DistState.putCell, hNe t']; exact hOld t' ht' n hn
                  | waiting h' tl' k' =>
                    obtain ⟨rfl, t1, ht1, hNx1, hD1, hR1⟩ := hOld
                    exact ⟨rfl, t1, ht1, hNx1,
                      fun t' ht' n hn => by simp [DistState.putCell, hNe t']; exact hD1 t' ht' n hn,
                      fun t' h1 h2 => by simp [DistState.putCell, hNe t']; exact hR1 t' h1 h2⟩
            · intro b hb; dsimp only; rw [Function.update_of_ne (hb r hr)]; exact hInv.k23_pc_shape b hb
    · -- K23 agent fire step (projects 1-to-1 to K23!)
      have hNotBar : ∀ r < N, a ≠ k23BarWordAgent r := fun r hr hEq => hBarA ⟨r, hr, hEq⟩
      rcases hInv.k23_pc_shape a hNotBar with hNone | ⟨c, hC⟩
      · rw [hNone] at atPC; cases atPC
      · rw [hC] at atPC
        cases c with
        | ready _ => simp [liftK23Cursor] at atPC
        | waiting h0 tl0 k0 =>
          simp only [liftK23Cursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
          obtain ⟨rfl, rfl, rfl⟩ := atPC
          -- From `hRunK23`, extract the emission properties of `(a, h0, tl0, k0)`!
          have hK23Waiting : (s.pc a).bind projK23Cursor = some (.waiting h0 tl0 k0) := by
            simp only [hC, Option.bind_some, projK23Cursor_lift]
          have hEmitProps := memK23_waiting_has_next N C T σ₀ hRunK23 hK23Waiting
          obtain ⟨kpc0, hNxK23⟩ := hEmitProps
          obtain ⟨rfl, hNoBSAcc, hNoInit, hNoBSBump, hNoBSWait, _⟩ := memK23_no_bs_emission N C T a kpc0 _ h0 tl0 k0 hNxK23
          have hIsNotGroup : notGroupAgent a := by
            simp only [memRoutedExtK23Launch, memRoutedExtK23LaunchWith] at hNxK23
            cases hN : notifyRank? N a with
            | some r => rw [notifyRank?_eq_some_iff.mp hN]; trivial
            | none =>
              rw [hN] at hNxK23
              cases hCp : chPrefixCoords? N C a with
              | none => rw [hCp] at hNxK23; cases hNxK23
              | some sdc => rcases sdc with ⟨s0, d0, c0⟩; rw [chPrefixCoords?_eq_some_iff.mp hCp]; trivial
          have hIsK23 : isK23Occ (Occurrence.issued a h0) = Bool.true := by
            cases a with | group _ _ => exact False.elim hIsNotGroup | _ => rfl
          cases hFG with
          | cons hAcc hAvail hOrd hFire hRest =>
            cases hRest with
            | nil =>
              have hFiltEq : (s.history ++ [Occurrence.issued a h0]).filter isK23Occ = s.history.filter isK23Occ ++ [Occurrence.issued a h0] := by
                simp [List.filter_append, hIsK23]
              have hPcProjEq : ∀ v : Option MemCell,
                  (fun b => (Function.update s.pc a (some (.ready (.inl (k0 [v])))) b).bind projK23Cursor) =
                  Function.update (fun b => (s.pc b).bind projK23Cursor) a (some (.ready (k0 [v]))) := fun v => by
                funext b; by_cases hba : b = a
                · subst hba; rw [Function.update_self, Function.update_self]; rfl
                · rw [Function.update_of_ne hba, Function.update_of_ne hba]
              -- Build matching `Fire` in `memRoutedExtK23Launch` on `overrideBS s.mem σ₀` and preserve `barrier_signal`!
              have hConclude : ∀ {mem' : DistState} {v : Option MemCell}
                  (hFireK23 : Fire (memRoutedExtK23Launch N C T)
                    ⟨overrideBS s.mem σ₀, s.history.filter isK23Occ, []⟩ h0 (overrideBS mem' σ₀) [] v)
                  (hBSKeep : ∀ p, p.region = ⟨"barrier_signal"⟩ → mem'.cell p = s.mem.cell p),
                  K23BarInv N C T σ₀
                    { mem := mem', pending := s.pending, history := s.history ++ [.issued a h0],
                      pc := Function.update s.pc a (some (.ready (.inl (k0 [v])))) } := by
                intro mem' v hFireK23 hBSKeep
                have hNoInFl : ∀ kk p m, (kk, p, m) ∈ h0.event.accesses →
                    ¬ InFlight (⟨overrideBS s.mem σ₀, s.history.filter isK23Occ, []⟩ : Machine).trace p := by
                  intro kk p m _ ⟨t, hP, _⟩
                  have hZero : ((⟨overrideBS s.mem σ₀, s.history.filter isK23Occ, []⟩ : Machine).trace.countP
                      (fun x => decide (x.2 = .initiate t))) = 0 := by
                    rw [List.countP_eq_zero]
                    intro x hx
                    simp only [Machine.trace, List.mem_filterMap, List.mem_filter] at hx
                    obtain ⟨o, ⟨ho, _⟩, hEv⟩ := hx
                    simp only [decide_eq_true_eq]
                    intro hEq
                    rcases x with ⟨a', e'⟩
                    dsimp only at hEq; subst hEq
                    exact (hInv.hist_ok o ho).2.1 a' t hEv
                  unfold Transfer.pending at hP
                  rw [hZero] at hP; omega
                have hStepK23 : step (memRoutedExtK23Launch N C T)
                    { mem := overrideBS s.mem σ₀, pending := [], history := s.history.filter isK23Occ,
                      pc := fun b => (s.pc b).bind projK23Cursor } (.agent a)
                    { mem := overrideBS mem' σ₀, pending := [], history := s.history.filter isK23Occ ++ [.issued a h0],
                      pc := Function.update (fun b => (s.pc b).bind projK23Cursor) a (some (.ready (k0 [v]))) } :=
                  step.fire hK23Waiting hOwned (FireGroup.cons hAcc hNoInFl (by simp [PendingFence, PendingArrival]) hFireK23 (FireGroup.nil _))
                refine ⟨hInv.pend_nil, ?_, ?_, ?_, ?_, ⟨scK23 ++ [.agent a], ?_⟩⟩
                · intro o ho
                  simp only [List.mem_append, List.mem_singleton] at ho
                  rcases ho with ho | rfl
                  · exact hInv.hist_ok o ho
                  · refine ⟨(fun _ _ _ h => nomatch h),
                      fun a' t hEv => (by
                        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hEv
                        exact hNoInit t hEv.2),
                      fun hF => (by rw [hIsK23] at hF; cases hF),
                      fun _ p k m hA => hNoBSAcc k p m hA⟩
                · intro p hp hNotIn; dsimp only; rw [hBSKeep p hp]; exact hInv.bs_other p hp hNotIn
                · intro r hr
                  dsimp only
                  rw [Function.update_of_ne (Ne.symm (hNotBar r hr))]
                  have hOld := hInv.bar_ok r hr
                  cases hC' : s.pc (k23BarWordAgent r) with
                  | none => rw [hC'] at hOld; exact fun t ht n hn => by rw [hBSKeep _ rfl]; exact hOld t ht n hn
                  | some cur =>
                    rw [hC'] at hOld
                    cases cur with
                    | ready pc' =>
                      cases pc' with
                      | inl _ => exact False.elim hOld
                      | inr bpc' =>
                        cases bpc' with
                        | bumpWord t1 =>
                          exact ⟨hOld.1,
                            fun t' ht' n hn => by rw [hBSKeep _ rfl]; exact hOld.2.1 t' ht' n hn,
                            fun t' h1 h2 => by rw [hBSKeep _ rfl]; exact hOld.2.2 t' h1 h2⟩
                        | done => exact fun t ht n hn => by rw [hBSKeep _ rfl]; exact hOld t ht n hn
                    | waiting h' tl' k' =>
                      obtain ⟨rfl, t1, ht1, hNx1, hD1, hR1⟩ := hOld
                      exact ⟨rfl, t1, ht1, hNx1,
                        fun t' ht' n hn => by rw [hBSKeep _ rfl]; exact hD1 t' ht' n hn,
                        fun t' h1 h2 => by rw [hBSKeep _ rfl]; exact hR1 t' h1 h2⟩
                · intro b hb
                  dsimp only
                  by_cases hba : b = a
                  · subst hba; rw [Function.update_self]; right; exact ⟨.ready (k0 [v]), rfl⟩
                  · rw [Function.update_of_ne hba]; exact hInv.k23_pc_shape b hb
                · have hEnd := runTrans hRunK23 (Run.cons hStepK23 (Run.nil _))
                  simpa [hFiltEq, hPcProjEq] using hEnd
              cases hFire with
              | load act p m =>
                have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .load p m (by simp [Event.accesses])
                have hCellEq : (overrideBS s.mem σ₀).cell p = s.mem.cell p := by simp [overrideBS, hpNe]
                have hF := Fire.load (l := memRoutedExtK23Launch N C T) (s := ⟨overrideBS s.mem σ₀, s.history.filter isK23Occ, []⟩) act p m
                rw [hCellEq] at hF
                exact hConclude hF (fun _ _ => rfl)
              | store act p m v =>
                have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .store p m (by simp [Event.accesses])
                have hPutOver : (memRoutedExtK23Launch N C T).cells.put (overrideBS s.mem σ₀) p v =
                    overrideBS ((memRoutedExtK23WithBarrierLaunch N C T).cells.put s.mem p v) σ₀ := by
                  show (overrideBS s.mem σ₀).putCell p v = overrideBS (s.mem.putCell p v) σ₀
                  unfold overrideBS DistState.putCell; congr 1; funext q
                  by_cases hq : q = p
                  · subst hq; simp [hpNe]
                  · simp [hq]
                have hF := Fire.store (l := memRoutedExtK23Launch N C T) (s := ⟨overrideBS s.mem σ₀, s.history.filter isK23Occ, []⟩) act p m v
                rw [hPutOver] at hF
                exact hConclude hF (fun q hq => by
                  have hne : q ≠ p := fun hEq => hpNe (hEq ▸ hq)
                  show (s.mem.putCell p v).cell q = s.mem.cell q; simp [DistState.putCell, hne])
              | wait act c cmp n m old hRead hEn =>
                have hcNe : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := hNoBSWait c cmp n m rfl
                have hReadK23 : (⟨overrideBS s.mem σ₀, s.history.filter isK23Occ, []⟩ : Machine).count?
                    (memRoutedExtK23Launch N C T).initialCount c = some old := by
                  cases c with
                  | word p =>
                    have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .load p m (by simp [Event.accesses])
                    simpa [Machine.count?, overrideBS, hpNe] using hRead
                  | phase _ _ | rendezvous _ | delivered _ =>
                    simp only [Machine.count?, Machine.trace] at hRead ⊢
                    rw [counterValue_filter_isK23 _ _ hcNe s.history hInv.hist_ok]
                    exact hRead
                exact hConclude (Fire.wait act c cmp n m old hReadK23 hEn) (fun _ _ => rfl)
              | bump act b old hRead =>
                have hcNe : ∀ r t, b.counter ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := hNoBSBump b (by simp [Event.bump?])
                have hNotWord : ∀ p, b.counter ≠ .word p := by
                  intro p hEq
                  simp only [memRoutedExtK23Launch, memRoutedExtK23LaunchWith] at hNxK23
                  cases hN : notifyRank? N a with
                  | some r =>
                    rw [hN] at hNxK23
                    cases kpc0 <;> simp only [memK23Block0Next] at hNxK23
                    all_goals (try split_ifs at hNxK23) <;> cases hNxK23 <;> simp [notifyBarrierCounter] at hEq
                  | none =>
                    rw [hN] at hNxK23
                    cases hCp : chPrefixCoords? N C a with
                    | none => rw [hCp] at hNxK23; cases hNxK23
                    | some sdc =>
                      rw [hCp] at hNxK23
                      cases kpc0 <;> simp only [memK23Block1Next] at hNxK23
                      all_goals (try split_ifs at hNxK23) <;> cases hNxK23 <;> simp [chPrefixBarCounter] at hEq
                have hReadK23 : b.op = .add → (⟨overrideBS s.mem σ₀, s.history.filter isK23Occ, []⟩ : Machine).count?
                    (memRoutedExtK23Launch N C T).initialCount b.counter = some old := by
                  intro hop
                  cases hbc : b.counter with
                  | word p => exact absurd hbc (hNotWord p)
                  | phase _ _ | rendezvous _ | delivered _ =>
                    have h1 := hRead hop
                    simp only [Machine.count?, Machine.trace, hbc] at h1 ⊢
                    rw [counterValue_filter_isK23 _ _ (hbc ▸ hcNe) s.history hInv.hist_ok]
                    exact h1
                have hF := Fire.bump (l := memRoutedExtK23Launch N C T)
                  (s := ⟨overrideBS s.mem σ₀, s.history.filter isK23Occ, []⟩) act b old hReadK23
                cases b with
                | mk cnt op amt mod =>
                  dsimp only at hNotWord hF ⊢
                  cases cnt with
                  | word p => exact absurd rfl (hNotWord p)
                  | phase _ _ | rendezvous _ | delivered _ =>
                    exact hConclude hF (fun _ _ => rfl)
              | update | fence | discardAdd | initiate =>
                -- Impossible: `memRoutedExtK23Launch` never emits `update`, `fence`, `discardAdd`, or `initiate`!
                simp only [memRoutedExtK23Launch, memRoutedExtK23LaunchWith] at hNxK23
                cases hN : notifyRank? N a with
                | some r =>
                  rw [hN] at hNxK23
                  cases kpc0 <;> simp only [memK23Block0Next] at hNxK23
                  all_goals (try split_ifs at hNxK23) <;> cases hNxK23
                | none =>
                  rw [hN] at hNxK23
                  cases hCp : chPrefixCoords? N C a with
                  | none => rw [hCp] at hNxK23; cases hNxK23
                  | some sdc =>
                    rw [hCp] at hNxK23
                    cases kpc0 <;> simp only [memK23Block1Next] at hNxK23
                    all_goals (try split_ifs at hNxK23) <;> cases hNxK23
  | @deliver pre _ _ _ _ hP => rw [hInv.pend_nil] at hP; cases pre <;> cases hP

private theorem k23BarInv_run (N C T : Nat) (σ₀ : DistState) {sched : Schedule} {f : Config MemK23BarPC}
    (hRun : Run (memRoutedExtK23WithBarrierLaunch N C T) ((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀) sched f) :
    K23BarInv N C T σ₀ f := by
  have hGo : ∀ {s g : Config MemK23BarPC} {sc : Schedule},
      Run (memRoutedExtK23WithBarrierLaunch N C T) s sc g → K23BarInv N C T σ₀ s → K23BarInv N C T σ₀ g := by
    intro s g sc hR hI
    induction hR with
    | nil => exact hI
    | cons hSt _ ih => exact ih (k23BarInv_step N C T σ₀ hI hSt)
  exact hGo hRun (k23BarInv_init N C T σ₀)

theorem memRoutedExtK23WithBarrier_soundLaunch (N C T : Nat) :
    SoundLaunch (memRoutedExtK23WithBarrierLaunch N C T) where
  localNext a pc σ₁ σ₂ _ _ := by
    cases pc with
    | inl kpc => rfl
    | inr bpc => rfl
  footprints a _ := k24IdleSegment_sound a
  pidLength a c hS hC := by
    simp only [memRoutedExtK23WithBarrierLaunch] at hS ⊢
    cases hK : (memRoutedExtK23Launch N C T).start a with
    | some kpc =>
      exact (memRoutedExtK23_soundLaunch N C T Bool.false Bool.false).pidLength a c (by simp [hK]) hC
    | none =>
      rw [hK] at hS
      cases a with
      | rank _ | cta _ | thread _ _ _ => simp at hS
      | group ct g =>
        cases ct with | mk r blk =>
        cases blk with
        | nil => simp at hS
        | cons bx rest =>
          cases rest with
          | cons _ _ => cases bx <;> simp at hS
          | nil =>
            cases bx with
            | succ _ => simp at hS
            | zero =>
              cases g with
              | succ _ => simp at hS
              | zero =>
                simp [Agent.cta?] at hC; subst hC
                simp [memRoutedExtK23Launch, memRoutedExtK23LaunchWith]
  groups a pc σ h t k hNext := by
    cases pc with
    | inl kpc =>
      simp only [memRoutedExtK23WithBarrierLaunch] at hNext
      cases hK : ((memRoutedExtK23Launch N C T).program a).next kpc σ with
      | finish => simp [hK, liftNextL] at hNext
      | emitGroup h0 t0 k0 =>
        simp only [hK, liftNextL, Next.emitGroup.injEq] at hNext
        obtain ⟨rfl, rfl, _⟩ := hNext
        exact (memRoutedExtK23_soundLaunch N C T Bool.false Bool.false).groups a kpc σ h0 t0 k0 hK
    | inr bpc =>
      simp only [memRoutedExtK23WithBarrierLaunch] at hNext
      cases a with
      | rank _ | cta _ | thread _ _ _ => cases hNext
      | group ct g =>
        cases ct with | mk r blk =>
        cases blk with
        | nil => cases hNext
        | cons bx rest =>
          cases rest with
          | cons _ _ => cases bx <;> cases hNext
          | nil =>
            cases bx with
            | succ _ => cases hNext
            | zero =>
              cases g with
              | succ _ => cases hNext
              | zero =>
                dsimp only at hNext; split_ifs at hNext with hr
                cases bpc with
                | done => cases hNext
                | bumpWord t0 =>
                  simp only [k23BarWordNext] at hNext
                  by_cases ht0 : t0 < N
                  · rw [if_pos ht0] at hNext
                    simp only [liftNextR, Next.emitGroup.injEq] at hNext
                    obtain ⟨rfl, rfl, _⟩ := hNext
                    exact ⟨Or.inl rfl, fun x hx => by simp only [List.mem_singleton] at hx; subst hx; exact agent_within_self _⟩
                  · rw [if_neg ht0] at hNext; cases hNext
  nestedPath σ₀ sched f hRun x hx y hy a hxa hya := by
    have hInv := k23BarInv_run N C T σ₀ hRun
    cases hKx : isK23Occ x with
    | «false» =>
      obtain ⟨r1, _, hP1, hO1⟩ := (hInv.hist_ok x hx).2.2.1 hKx |>.1
      have haEq : a = k23BarWordAgent r1 := Option.some.inj (hxa.symm.trans hP1)
      subst haEq
      have hKy : isK23Occ y = Bool.false := by simp [isK23Occ, hya, k23BarWordAgent]
      obtain ⟨r2, _, hP2, hO2⟩ := (hInv.hist_ok y hy).2.2.1 hKy |>.1
      have hrEq : r1 = r2 := k23BarWordAgent_inj (Option.some.inj (hya.symm.trans hP2))
      subst hrEq
      rw [hO1, hO2]; exact Or.inl (agent_within_self _)
    | «true» =>
      have hKy : isK23Occ y = Bool.true := by
        simp only [isK23Occ, hxa] at hKx
        simpa [isK23Occ, hya] using hKx
      obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
      exact (memRoutedExtK23_soundLaunch N C T Bool.false Bool.false).nestedPath σ₀ scK23 _ hRunK23
        x (List.mem_filter.mpr ⟨hx, hKx⟩) y (List.mem_filter.mpr ⟨hy, hKy⟩) a hxa hya
  uniqueThreadPath σ₀ sched f hRun x hx y hy c g t hxO hyO a b hxa hyb := by
    have hInv := k23BarInv_run N C T σ₀ hRun
    have hKx : isK23Occ x = Bool.true := by
      cases h : isK23Occ x with
      | «true» => rfl
      | «false» =>
        obtain ⟨r, _, _, hO⟩ := (hInv.hist_ok x hx).2.2.1 h |>.1
        rw [hO] at hxO; simp [k23BarWordAgent] at hxO
    have hKy : isK23Occ y = Bool.true := by
      cases h : isK23Occ y with
      | «true» => rfl
      | «false» =>
        obtain ⟨r, _, _, hO⟩ := (hInv.hist_ok y hy).2.2.1 h |>.1
        rw [hO] at hyO; simp [k23BarWordAgent] at hyO
    obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
    exact (memRoutedExtK23_soundLaunch N C T Bool.false Bool.false).uniqueThreadPath σ₀ scK23 _ hRunK23
      x (List.mem_filter.mpr ⟨hx, hKx⟩) y (List.mem_filter.mpr ⟨hy, hKy⟩) c g t hxO hyO a b hxa hyb
  rosters σ₀ sched f hRun := by
    have hInv := k23BarInv_run N C T σ₀ hRun
    obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
    have hRDK23 := (memRoutedExtK23_soundLaunch N C T Bool.false Bool.false).rosters σ₀ scK23 _ hRunK23
    intro pre x post hEq c hc
    have hcNotBS : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
      intro r t hE; rw [hE] at hc; exact False.elim hc
    obtain ⟨hPre, o, hPost, hHistEq, hPreEq, hEvO, hPostEq⟩ := list_filterMap_append_cons Occurrence.event? f.history pre post x hEq
    have hOkPre : K23BarHistOk N hPre := fun z hz => hInv.hist_ok z (by rw [hHistEq]; simp [hz])
    have hOkO := hInv.hist_ok o (by rw [hHistEq]; simp)
    cases hKo : isK23Occ o with
    | «false» =>
      constructor
      · intro b hb hc'
        have hEvB : o.event? = some (x.1, .bump b) := by
          cases hE : x.2 with
          | bump b' =>
            simp only [Event.bump?, hE, Option.some.injEq] at hb
            subst hb; exact hEvO.trans (by cases x; dsimp only at hE; rw [hE])
          | complete t =>
            exact False.elim ((hOkO.2.2.1 hKo).2.2.2.2 x.1 t (hEvO.trans (by cases x; dsimp only at hE; rw [hE])))
          | _ => simp [Event.bump?, hE] at hb
        obtain ⟨r, t, hBS⟩ := (hOkO.2.2.1 hKo).2.2.1 x.1 b hEvB
        exact False.elim (hcNotBS r t (hc'.symm.trans hBS))
      · intro cmp n m _ hw _
        exact False.elim ((hOkO.2.2.1 hKo).2.2.2.1 x.1 c cmp n m (hEvO.trans (by cases x; dsimp only at hw; rw [hw])))
    | «true» =>
      have hFiltTr : (f.history.filter isK23Occ).filterMap Occurrence.event? =
          (hPre.filter isK23Occ).filterMap Occurrence.event? ++ x :: (hPost.filter isK23Occ).filterMap Occurrence.event? := by
        rw [hHistEq, List.filter_append, List.filter_cons, if_pos hKo, List.filterMap_append, List.filterMap_cons, hEvO]
      have hRD := hRDK23 ((hPre.filter isK23Occ).filterMap Occurrence.event?) x
        ((hPost.filter isK23Occ).filterMap Occurrence.event?) hFiltTr c hc
      have hArrEq : Trace.arrivals ((hPre.filter isK23Occ).filterMap Occurrence.event?) x.1 c = Trace.arrivals pre x.1 c := by
        rw [← hPreEq]; exact traceArrivals_filter_isK23 c hcNotBS x.1 hPre hOkPre
      constructor
      · intro b hb hc'
        obtain ⟨members, m, hRos, hNodup, hInit0, hMem, hBeq, hArr⟩ := hRD.1 b hb hc'
        refine ⟨members, m, hRos, hNodup, hInit0, hMem, hBeq, ?_⟩
        rw [← hArrEq]
        rcases hArr with h0 | ⟨m', hWaitMem⟩
        · exact Or.inl h0
        · right; refine ⟨m', ?_⟩
          rw [← hPreEq]
          simp only [List.mem_filterMap, List.mem_filter] at hWaitMem ⊢
          obtain ⟨z, ⟨hz, _⟩, hEz⟩ := hWaitMem
          exact ⟨z, hz, hEz⟩
      · intro cmp n m members hw hRos
        obtain ⟨hMem, hCmp, hPos, hN⟩ := hRD.2 cmp n m members hw hRos
        rw [hArrEq] at hPos hN
        exact ⟨hMem, hCmp, hPos, hN⟩

theorem memRoutedExtK23WithBarrier_drf (N C T : Nat) (σ₀ : DistState) :
    DRF (memRoutedExtK23WithBarrierLaunch N C T) σ₀ := by
  intro sched f hRun ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hAccX, hAccY, hW, hNA, hNoHB⟩
  have hInv := k23BarInv_run N C T σ₀ hRun
  by_cases hBS : p.region = ⟨"barrier_signal"⟩
  · -- Both occurrences must be `k23BarWordAgent r` for the SAME rank `r` → ordered by program order!
    have hNotK23X : isK23Occ x = Bool.false := by
      cases h : isK23Occ x with
      | «false» => rfl
      | «true» => exact absurd hBS ((hInv.hist_ok x (List.mem_of_getElem? hxi)).2.2.2 h p k m hAccX)
    have hNotK23Y : isK23Occ y = Bool.false := by
      cases h : isK23Occ y with
      | «false» => rfl
      | «true» => exact absurd hBS ((hInv.hist_ok y (List.mem_of_getElem? hyj)).2.2.2 h p k' m' hAccY)
    obtain ⟨r1, _, hxP, hxSp, _⟩ := ((hInv.hist_ok x (List.mem_of_getElem? hxi)).2.2.1 hNotK23X).2.1 p k m hAccX
    obtain ⟨r2, _, hyP, hySp, _⟩ := ((hInv.hist_ok y (List.mem_of_getElem? hyj)).2.2.1 hNotK23Y).2.1 p k' m' hAccY
    have hrEq : r1 = r2 := Space.global.inj (hxSp.symm.trans hySp)
    subst hrEq
    exact hNoHB (.single ⟨x, y, hxi, hyj, hij, Or.inl ⟨k23BarWordAgent r1, hxP, hyP⟩⟩)
  · -- Both occurrences have `isK23Occ = true` → project race into `memRoutedExtK23Launch`!
    have hK23X : isK23Occ x = Bool.true := by
      cases h : isK23Occ x with
      | «true» => rfl
      | «false» =>
        obtain ⟨_, _, _, _, hReg⟩ := ((hInv.hist_ok x (List.mem_of_getElem? hxi)).2.2.1 h).2.1 p k m hAccX
        exact absurd hReg hBS
    have hK23Y : isK23Occ y = Bool.true := by
      cases h : isK23Occ y with
      | «true» => rfl
      | «false» =>
        obtain ⟨_, _, _, _, hReg⟩ := ((hInv.hist_ok y (List.mem_of_getElem? hyj)).2.2.1 h).2.1 p k' m' hAccY
        exact absurd hReg hBS
    have hiLt : i < f.history.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hxi; cases hxi
    have hjLt : j < f.history.length := by
      by_contra hge; rw [List.getElem?_eq_none (Nat.le_of_not_lt hge)] at hyj; cases hyj
    have hxi' : f.history[i]'hiLt = x := Option.some.inj (by rwa [List.getElem?_eq_getElem hiLt] at hxi)
    have hyj' : f.history[j]'hjLt = y := Option.some.inj (by rwa [List.getElem?_eq_getElem hjLt] at hyj)
    obtain ⟨k₁, hk1, hEmb1⟩ := k23FilterEmb_surj isK23Occ f.history i hiLt (hxi' ▸ hK23X)
    obtain ⟨k₂, hk2, hEmb2⟩ := k23FilterEmb_surj isK23Occ f.history j hjLt (hyj' ▸ hK23Y)
    have hklt : k₁ < k₂ := by
      by_contra hge
      rcases Nat.eq_or_lt_of_le (Nat.le_of_not_lt hge) with rfl | hlt
      · rw [hEmb1] at hEmb2; omega
      · have := k23FilterEmb_mono isK23Occ f.history k₂ k₁ hk2 hk1 hlt; omega
    obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
    apply memRoutedExtK23_drf N C T σ₀ scK23 _ hRunK23
    refine ⟨k₁, k₂, x, y, p, k, k', m, m', hklt, ?_, ?_, hAccX, hAccY, hW, hNA, ?_⟩
    · rw [List.getElem?_eq_getElem hk1, ← k23FilterEmb_get isK23Occ f.history k₁ hk1,
        ← List.getElem?_eq_getElem (k23FilterEmb isK23Occ f.history k₁ hk1).isLt, hEmb1]
      exact hxi
    · rw [List.getElem?_eq_getElem hk2, ← k23FilterEmb_get isK23Occ f.history k₂ hk2,
        ← List.getElem?_eq_getElem (k23FilterEmb isK23Occ f.history k₂ hk2).isLt, hEmb2]
      exact hyj
    · intro hHB
      have hLift := hb_lift_isK23 hInv.hist_ok hBS hk1 hk2 hHB
      rw [hEmb1, hEmb2] at hLift
      exact hNoHB hLift

/-- Lifting any single K23 step from `projK23Config s` back into `memRoutedExtK23WithBarrierLaunch`! -/
private theorem k23Bar_lift_k23_step (N C T : Nat) (σ₀ : DistState)
    {s : Config MemK23BarPC} {k' : Config MemK23PC} {ch : Choice}
    (hInv : K23BarInv N C T σ₀ s)
    (hStep : step (memRoutedExtK23Launch N C T)
      { mem := overrideBS s.mem σ₀, pending := [], history := s.history.filter isK23Occ,
        pc := fun a => (s.pc a).bind projK23Cursor } ch k') :
    ∃ s', step (memRoutedExtK23WithBarrierLaunch N C T) s ch s' ∧
      K23BarInv N C T σ₀ s' ∧
      overrideBS s'.mem σ₀ = k'.mem ∧
      s'.history.filter isK23Occ = k'.history ∧
      (fun a => (s'.pc a).bind projK23Cursor) = k'.pc := by
  cases hStep with
  | @segment a pc seg mem atPC hCode _ _ hSucc =>
    dsimp only at atPC
    have hseg : seg = idleSegment a := by rw [hCode]; rfl
    subst hseg; simp [idleSegment] at hSucc; subst hSucc
    have hNotBar : ∀ r < N, a ≠ k23BarWordAgent r := by
      intro r hr hEq; subst hEq
      have hBok := hInv.bar_ok r hr
      cases hC : s.pc (k23BarWordAgent r) with
      | none => rw [hC] at atPC; cases atPC
      | some cur =>
        rw [hC] at atPC hBok
        cases cur with
        | ready pc' => cases pc' with | inl _ => exact False.elim hBok | inr _ => simp [projK23Cursor] at atPC
        | waiting h' tl' k' =>
          obtain ⟨rfl, t0, ht0, hNx, _⟩ := hBok
          simp only [k23BarWordNext, ht0, ↓reduceIte, liftNextR, Next.emitGroup.injEq] at hNx
          obtain ⟨_, _, rfl⟩ := hNx
          simp only [Option.bind_some, projK23Cursor] at atPC
          have hNotInl : ¬ ∀ _vs : List (Option MemCell), ∃ kpc, (Sum.inr (if t0 + 1 < N then K23BarWordPC.bumpWord (t0 + 1) else .done) : MemK23BarPC) = .inl kpc := by
            intro h; obtain ⟨_, hE⟩ := h []; cases hE
          rw [dif_neg hNotInl] at atPC; cases atPC
    rcases hInv.k23_pc_shape a hNotBar with hNone | ⟨c, hC⟩
    · rw [hNone] at atPC; cases atPC
    · simp only [hC, Option.bind_some, projK23Cursor_lift, Option.some.injEq] at atPC; subst atPC
      have hSt := step.segment (l := memRoutedExtK23WithBarrierLaunch N C T) (s := s) (a := a)
        (pc := .inl pc) (seg := idleSegment a) (mem := s.mem) hC rfl rfl
        (fun _ hp => by simp [idleSegment] at hp) rfl
      have hInv' := k23BarInv_step N C T σ₀ hInv hSt
      have hNotG : notGroupAgent a := by
        obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
        have hGo : ∀ {s0 g0 : Config MemK23PC} {sc0 : Schedule},
            Run (memRoutedExtK23Launch N C T) s0 sc0 g0 →
            (∀ b, s0.pc b ≠ none → notGroupAgent b) →
            ∀ b, g0.pc b ≠ none → notGroupAgent b := by
          intro s0 g0 sc0 hR0 hI0
          induction hR0 with
          | nil => exact hI0
          | cons hSt0 _ ih0 =>
            apply ih0; intro b hb
            cases hSt0 with
            | @segment b' _ _ _ at' _ _ _ _ =>
              dsimp only at hb
              by_cases hbb : b = b'
              · subst hbb; exact hI0 b (by simp [at'])
              · rw [Function.update_of_ne hbb] at hb; exact hI0 b hb
            | @fire b' _ _ _ _ _ at' _ _ =>
              dsimp only at hb
              by_cases hbb : b = b'
              · subst hbb; exact hI0 b (by simp [at'])
              · rw [Function.update_of_ne hbb] at hb; exact hI0 b hb
            | deliver => exact hI0 b hb
        exact hGo hRunK23 (fun b hb => by
          simp only [Launch.initial] at hb
          cases hS : (memRoutedExtK23Launch N C T).start b with
          | none => simp [hS] at hb
          | some k0 => exact k23_isK23Occ_of_ne_group b (fun _ _ hEq => by
              rw [hEq] at hS; simp [memRoutedExtK23Launch, memRoutedExtK23LaunchWith, notifyRank?, chPrefixCoords?, k23BarWordAgent] at hS) ⟨k0, hS⟩)
          a (by simp [hC, projK23Cursor_lift])
      have hIsK23 : isK23Occ (Occurrence.segment a ∅ ∅) = Bool.true := by
        cases a with | group _ _ => exact False.elim hNotG | _ => rfl
      refine ⟨_, hSt, hInv', rfl, by simp [idleSegment, List.filter_append, hIsK23], ?_⟩
      funext b
      dsimp only
      by_cases hba : b = a
      · subst hba; rw [Function.update_self, Function.update_self]
        simp only [memRoutedExtK23WithBarrierLaunch]
        cases hNx : ((memRoutedExtK23Launch N C T).program b).next pc s.mem with
        | finish =>
          have hNx' : ((memRoutedExtK23Launch N C T).program b).next pc (overrideBS s.mem σ₀) = .finish := hNx
          rw [hNx']; rfl
        | emitGroup h0 t0 k0 =>
          have hNx' : ((memRoutedExtK23Launch N C T).program b).next pc (overrideBS s.mem σ₀) = .emitGroup h0 t0 k0 := hNx
          rw [hNx']; exact projK23Cursor_lift (.waiting h0 t0 k0)
      · rw [Function.update_of_ne hba, Function.update_of_ne hba]
  | @fire a h tl k final values atPC hOwned hFG =>
    dsimp only at atPC
    have hNotBar : ∀ r < N, a ≠ k23BarWordAgent r := by
      intro r hr hEq; subst hEq
      have hBok := hInv.bar_ok r hr
      cases hC : s.pc (k23BarWordAgent r) with
      | none => rw [hC] at atPC; cases atPC
      | some cur =>
        rw [hC] at atPC hBok
        cases cur with
        | ready pc' => cases pc' with | inl _ => exact False.elim hBok | inr _ => simp [projK23Cursor] at atPC
        | waiting h' tl' k' =>
          obtain ⟨rfl, t0, ht0, hNx, _⟩ := hBok
          simp only [k23BarWordNext, ht0, ↓reduceIte, liftNextR, Next.emitGroup.injEq] at hNx
          obtain ⟨_, _, rfl⟩ := hNx
          simp only [Option.bind_some, projK23Cursor] at atPC
          have hNotInl : ¬ ∀ _vs : List (Option MemCell), ∃ kpc, (Sum.inr (if t0 + 1 < N then K23BarWordPC.bumpWord (t0 + 1) else .done) : MemK23BarPC) = .inl kpc := by
            intro h; obtain ⟨_, hE⟩ := h []; cases hE
          rw [dif_neg hNotInl] at atPC; cases atPC
    rcases hInv.k23_pc_shape a hNotBar with hNone | ⟨c, hC⟩
    · rw [hNone] at atPC; cases atPC
    · simp only [hC, Option.bind_some, projK23Cursor_lift, Option.some.injEq] at atPC; subst atPC
      obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
      have hEmitProps := memK23_waiting_has_next N C T σ₀ hRunK23 (a := a) (h := h) (tl := tl) (k := k)
        (by simp only [hC, Option.bind_some, projK23Cursor_lift])
      obtain ⟨kpc0, hNxK23⟩ := hEmitProps
      obtain ⟨rfl, hNoBSAcc, _, hNoBSBump, hNoBSWait, _⟩ := memK23_no_bs_emission N C T a kpc0 _ h tl k hNxK23
      have hIsNotGroup : notGroupAgent a := by
        simp only [memRoutedExtK23Launch, memRoutedExtK23LaunchWith] at hNxK23
        cases hN : notifyRank? N a with
        | some r => rw [notifyRank?_eq_some_iff.mp hN]; trivial
        | none =>
          rw [hN] at hNxK23
          cases hCp : chPrefixCoords? N C a with
          | none => rw [hCp] at hNxK23; cases hNxK23
          | some sdc => rcases sdc with ⟨s0, d0, c0⟩; rw [chPrefixCoords?_eq_some_iff.mp hCp]; trivial
      have hIsK23 : isK23Occ (Occurrence.issued a h) = Bool.true := by
        cases a with | group _ _ => exact False.elim hIsNotGroup | _ => rfl
      cases hFG with
      | cons hAcc _ _ hFire hRest =>
        cases hRest with
        | nil =>
          have hNoInFl : ∀ kk p m, (kk, p, m) ∈ h.event.accesses → ¬ InFlight s.toMachine.trace p :=
            fun _ p _ _ => k23Bar_not_inFlight hInv.hist_ok p
          have hLift : ∀ {memK : DistState} {vK : Option MemCell} {mem' : DistState} {v : Option MemCell}
              (hFireB : Fire (memRoutedExtK23WithBarrierLaunch N C T) s.toMachine h mem' [] v)
              (hOver : overrideBS mem' σ₀ = memK) (hv : v = vK),
              ∃ s', step (memRoutedExtK23WithBarrierLaunch N C T) s (.agent a) s' ∧
                K23BarInv N C T σ₀ s' ∧ overrideBS s'.mem σ₀ = memK ∧
                s'.history.filter isK23Occ = s.history.filter isK23Occ ++ [Occurrence.issued a h] ∧
                (fun b => (s'.pc b).bind projK23Cursor) = Function.update (fun b => (s.pc b).bind projK23Cursor) a (some (.ready (k [vK]))) := by
            intro memK vK mem' v hFireB hOver hv
            subst hv
            have hSt := step.fire (l := memRoutedExtK23WithBarrierLaunch N C T) hC hOwned
              (FireGroup.cons hAcc hNoInFl
                (by simp [PendingFence, PendingArrival, hInv.pend_nil]) hFireB (FireGroup.nil _))
            refine ⟨_, hSt, k23BarInv_step N C T σ₀ hInv hSt, hOver, by simp [List.filter_append, hIsK23], ?_⟩
            funext b; dsimp only; by_cases hba : b = a
            · subst hba; rw [Function.update_self, Function.update_self]; rfl
            · rw [Function.update_of_ne hba, Function.update_of_ne hba]
          cases hFire with
          | load act p m =>
            have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .load p m (by simp [Event.accesses])
            have hCellEq : s.mem.cell p = (overrideBS s.mem σ₀).cell p := by simp [overrideBS, hpNe]
            exact hLift (hInv.pend_nil ▸ Fire.load act p m) rfl (congrArg some hCellEq)
          | store act p m v =>
            have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .store p m (by simp [Event.accesses])
            have hOver : overrideBS ((memRoutedExtK23WithBarrierLaunch N C T).cells.put s.mem p v) σ₀ =
                (memRoutedExtK23Launch N C T).cells.put (overrideBS s.mem σ₀) p v := by
              show overrideBS (s.mem.putCell p v) σ₀ = (overrideBS s.mem σ₀).putCell p v
              unfold overrideBS DistState.putCell; congr 1; funext q
              by_cases hq : q = p
              · subst hq; simp [hpNe]
              · simp [hq]
            exact hLift (hInv.pend_nil ▸ Fire.store act p m v) hOver rfl
          | wait act c cmp n m old hRead hEn =>
            have hcNe : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := hNoBSWait c cmp n m rfl
            have hReadB : s.toMachine.count? (memRoutedExtK23WithBarrierLaunch N C T).initialCount c = some old := by
              cases c with
              | word p =>
                have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .load p m (by simp [Event.accesses])
                simpa [Machine.count?, overrideBS, hpNe] using hRead
              | phase _ _ | rendezvous _ | delivered _ =>
                simp only [Machine.count?, Machine.trace] at hRead ⊢
                rw [← counterValue_filter_isK23 _ _ hcNe s.history hInv.hist_ok]
                exact hRead
            exact hLift (hInv.pend_nil ▸ Fire.wait act c cmp n m old hReadB hEn) rfl rfl
          | bump act b old hRead =>
            have hcNe : ∀ r t, b.counter ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := hNoBSBump b (by simp [Event.bump?])
            have hNotWord : ∀ p, b.counter ≠ .word p := by
              intro p hEq
              simp only [memRoutedExtK23Launch, memRoutedExtK23LaunchWith] at hNxK23
              cases hN : notifyRank? N a with
              | some r =>
                rw [hN] at hNxK23
                cases kpc0 <;> simp only [memK23Block0Next] at hNxK23
                all_goals (try split_ifs at hNxK23) <;> cases hNxK23 <;> simp [notifyBarrierCounter] at hEq
              | none =>
                rw [hN] at hNxK23
                cases hCp : chPrefixCoords? N C a with
                | none => rw [hCp] at hNxK23; cases hNxK23
                | some sdc =>
                  rw [hCp] at hNxK23
                  cases kpc0 <;> simp only [memK23Block1Next] at hNxK23
                  all_goals (try split_ifs at hNxK23) <;> cases hNxK23 <;> simp [chPrefixBarCounter] at hEq
            have hReadB : b.op = .add → s.toMachine.count? (memRoutedExtK23WithBarrierLaunch N C T).initialCount b.counter = some old := by
              intro hop
              cases hbc : b.counter with
              | word p => exact absurd hbc (hNotWord p)
              | phase _ _ | rendezvous _ | delivered _ =>
                have h1 := hRead hop
                simp only [Machine.count?, Machine.trace, hbc] at h1 ⊢
                rw [← counterValue_filter_isK23 _ _ (hbc ▸ hcNe) s.history hInv.hist_ok]
                exact h1
            cases b with
            | mk cnt op amt mod =>
              dsimp only at hNotWord hReadB ⊢
              cases cnt with
              | word p => exact absurd rfl (hNotWord p)
              | phase g ph =>
                have hFB := hInv.pend_nil ▸ Fire.bump (l := memRoutedExtK23WithBarrierLaunch N C T) (s := s.toMachine) act ⟨.phase g ph, op, amt, mod⟩ old hReadB
                exact hLift hFB rfl rfl
              | rendezvous g =>
                have hFB := hInv.pend_nil ▸ Fire.bump (l := memRoutedExtK23WithBarrierLaunch N C T) (s := s.toMachine) act ⟨.rendezvous g, op, amt, mod⟩ old hReadB
                exact hLift hFB rfl rfl
              | delivered p =>
                have hFB := hInv.pend_nil ▸ Fire.bump (l := memRoutedExtK23WithBarrierLaunch N C T) (s := s.toMachine) act ⟨.delivered p, op, amt, mod⟩ old hReadB
                exact hLift hFB rfl rfl
          | update | fence | discardAdd | initiate =>
            simp only [memRoutedExtK23Launch, memRoutedExtK23LaunchWith] at hNxK23
            cases hN : notifyRank? N a with
            | some r =>
              rw [hN] at hNxK23
              cases kpc0 <;> simp only [memK23Block0Next] at hNxK23
              all_goals (try split_ifs at hNxK23) <;> cases hNxK23
            | none =>
              rw [hN] at hNxK23
              cases hCp : chPrefixCoords? N C a with
              | none => rw [hCp] at hNxK23; cases hNxK23
              | some sdc =>
                rw [hCp] at hNxK23
                cases kpc0 <;> simp only [memK23Block1Next] at hNxK23
                all_goals (try split_ifs at hNxK23) <;> cases hNxK23
  | @deliver pre _ _ _ _ hP => cases pre <;> cases hP

theorem memRoutedExtK23WithBarrier_noFault (N C T : Nat) (σ₀ : DistState)
    (hCnt : K24BarrierCounting N σ₀)
    {sched : Schedule} {f : Config MemK23BarPC}
    (hRun : Run (memRoutedExtK23WithBarrierLaunch N C T) ((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀) sched f) :
    ¬ Fault (memRoutedExtK23WithBarrierLaunch N C T) f := by
  intro hFault
  have hInv := k23BarInv_run N C T σ₀ hRun
  have hNoIF : ∀ p : Addr, ¬ InFlight f.toMachine.trace p := k23Bar_not_inFlight hInv.hist_ok
  rcases hFault with ⟨a, cur, hAt, hNoStep, hNoBlock⟩ | ⟨o, ho, _⟩
  · cases cur with
    | ready pc =>
      exact hNoStep ⟨_, step.segment hAt rfl rfl (fun _ hp => by simp [memRoutedExtK23WithBarrierLaunch, idleSegment] at hp) rfl⟩
    | waiting h tl cont =>
      by_cases hBarA : ∃ r < N, a = k23BarWordAgent r
      · obtain ⟨r, hr, rfl⟩ := hBarA
        have hBok := hInv.bar_ok r hr; rw [hAt] at hBok
        obtain ⟨rfl, t0, ht0, hNx, _, hRemT⟩ := hBok
        simp only [k23BarWordNext, ht0, ↓reduceIte, liftNextR, Next.emitGroup.injEq] at hNx
        obtain ⟨rfl, _, rfl⟩ := hNx
        obtain ⟨old, hOld⟩ := hCnt r t0 hr ht0
        have hCur : f.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t0⟩ = .of .nat old :=
          (hRemT t0 (le_refl _) ht0).trans hOld
        exact hNoStep ⟨_, step.fire (l := memRoutedExtK23WithBarrierLaunch N C T) hAt
          (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
          (FireGroup.cons
            (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [AccessibleAt, Accessible, k23BarWordAgent, Agent.rankOf])
            (fun _ p _ _ => hNoIF p) (by simp [PendingFence, PendingArrival, hInv.pend_nil])
            (Fire.discardAdd _ _ _ _ old (by simp [Machine.count?, hCur, MemCell.readAs_of_same]))
            (FireGroup.nil _))⟩
      · have hNotBar : ∀ r < N, a ≠ k23BarWordAgent r := fun r hr hEq => hBarA ⟨r, hr, hEq⟩
        rcases hInv.k23_pc_shape a hNotBar with hNone | ⟨c, hC⟩
        · rw [hNone] at hAt; cases hAt
        · rw [hC] at hAt
          cases c with
          | ready _ => simp [liftK23Cursor] at hAt
          | waiting h0 tl0 k0 =>
            simp only [liftK23Cursor, Option.some.injEq, Cursor.waiting.injEq] at hAt
            obtain ⟨rfl, rfl, rfl⟩ := hAt
            obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
            apply memRoutedExtK23_noFault N C T Bool.false Bool.false σ₀ hRunK23
            refine Or.inl ⟨a, .waiting h0 tl0 k0, by simp only [hC, Option.bind_some, projK23Cursor_lift], ?_, ?_⟩
            · rintro ⟨k', hStK⟩
              obtain ⟨s', hStB, _⟩ := k23Bar_lift_k23_step N C T σ₀ hInv hStK
              exact hNoStep ⟨s', hStB⟩
            · intro hBlkK
              obtain ⟨hOwnK, pre, x, post, mid, vs, hEqList, hFGPre, hAccX, hAvailX, hReason⟩ := hBlkK
              have hEmitProps := memK23_waiting_has_next N C T σ₀ hRunK23 (a := a) (h := h0) (tl := tl0) (k := k0)
                (by simp only [hC, Option.bind_some, projK23Cursor_lift])
              obtain ⟨kpc0, hNxK23⟩ := hEmitProps
              obtain ⟨rfl, hNoBSAcc, _, _, hNoBSWait, _⟩ := memK23_no_bs_emission N C T a kpc0 _ h0 tl0 k0 hNxK23
              cases pre with
              | cons _ _ =>
                have hLen := congrArg List.length hEqList
                simp at hLen
              | nil =>
                simp only [List.nil_append, List.cons.injEq] at hEqList
                obtain ⟨rfl, rfl⟩ := hEqList
                cases hFGPre
                apply hNoBlock
                refine ⟨hOwnK, [], h0, [], f.toMachine, [], rfl, FireGroup.nil _, hAccX, fun _ p _ _ => hNoIF p, ?_⟩
                rcases hReason with hPF | ⟨c, cmp, n, m, actual, hData, hEvW, hCntK, hNotH⟩
                · simp [PendingFence, PendingArrival] at hPF
                · right
                  refine ⟨c, cmp, n, m, actual, hData, hEvW, ?_, hNotH⟩
                  have hcNe : ∀ r t, c ≠ .word ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := hNoBSWait c cmp n m hEvW
                  cases c with
                  | word p =>
                    have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .load p m (by simp [hEvW, Event.accesses])
                    simpa [Machine.count?, overrideBS, hpNe] using hCntK
                  | phase _ _ | rendezvous _ | delivered _ =>
                    simp only [Machine.count?, Machine.trace] at hCntK ⊢
                    rw [← counterValue_filter_isK23 _ _ hcNe f.history hInv.hist_ok]
                    exact hCntK
  · rw [hInv.pend_nil] at ho; cases ho

private theorem k23BarWordNext_inj (N r t1 t2 : Nat) (h1 : t1 < N)
    (hEq : liftNextR (A := MemK23PC) (k23BarWordNext N r (.bumpWord t1)) =
      .emitGroup ⟨k23BarWordAgent r, .bump ⟨.word ⟨.global r, ⟨"barrier_signal"⟩, t2⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩ []
        (fun _ => .inr (if t2 + 1 < N then .bumpWord (t2 + 1) else .done))) :
    t1 = t2 := by
  simp only [k23BarWordNext, h1, ↓reduceIte, liftNextR, Next.emitGroup.injEq] at hEq
  have hEv := congrArg Emission.event hEq.1
  cases hEv
  rfl

/-- Finish all remaining `k23BarWordAgent r` steps from a configuration where all K23 agents are complete! -/
private theorem k23Bar_finish_barWords (N C T : Nat) (σ₀ : DistState) (hCnt : K24BarrierCounting N σ₀)
    {s : Config MemK23BarPC} (hInv : K23BarInv N C T σ₀ s)
    (hK23Done : ∀ a, (∀ r < N, a ≠ k23BarWordAgent r) → s.pc a = none) :
    ∃ sc' f, Run (memRoutedExtK23WithBarrierLaunch N C T) s sc' f ∧ Dist.Complete f := by
  let barRem : Option (Cursor MemK23BarPC) → Nat
    | none => 0
    | some (.ready (.inr (.bumpWord t))) => 2 * (N - t + 1)
    | some (.ready (.inr .done)) => 1
    | some (.waiting _ _ _) => 2 * N + 3
    | some (.ready (.inl _)) => 0
  -- Even simpler: compute exact per-rank measure via `K23BarWordStateOk`!
  let rankRem (r : Fin N) (cfg : Config MemK23BarPC) : Nat :=
    letI := Classical.propDecidable
    match cfg.pc (k23BarWordAgent r.val) with
    | none => 0
    | some (.ready (.inr (.bumpWord t))) => 2 * (N - t) + 2
    | some (.ready (.inr .done)) => 1
    | some (.waiting h [] k) =>
      if hEx : ∃ t < N, liftNextR (k23BarWordNext N r.val (.bumpWord t)) = .emitGroup h [] k then
        2 * (N - Classical.choose hEx) + 1
      else 0
    | _ => 0
  let tot := fun (cfg : Config MemK23BarPC) => ∑ r : Fin N, rankRem r cfg
  suffices hGo : ∀ (n : Nat) (cfg : Config MemK23BarPC),
      K23BarInv N C T σ₀ cfg →
      (∀ a, (∀ r < N, a ≠ k23BarWordAgent r) → cfg.pc a = none) →
      tot cfg = n →
      ∃ sc' f, Run (memRoutedExtK23WithBarrierLaunch N C T) cfg sc' f ∧ Dist.Complete f from
    hGo (tot s) s hInv hK23Done rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro cfg hI hKD hTot
    have hDec : ∀ (r : Fin N) (cfg' : Config MemK23BarPC)
        (hOther : ∀ b, b ≠ k23BarWordAgent r.val → cfg'.pc b = cfg.pc b),
        rankRem r cfg' < rankRem r cfg → tot cfg' < n := by
      intro r cfg' hOther hlt
      rw [← hTot]
      refine Finset.sum_lt_sum (fun r' _ => ?_) ⟨r, Finset.mem_univ r, hlt⟩
      by_cases hrr : r' = r
      · subst hrr; exact Nat.le_of_lt hlt
      · have hne : k23BarWordAgent r'.val ≠ k23BarWordAgent r.val := fun h => hrr (Fin.ext (k23BarWordAgent_inj h))
        dsimp only [rankRem]; rw [hOther _ hne]
    by_cases hAct : ∃ r : Fin N, cfg.pc (k23BarWordAgent r.val) ≠ none
    · obtain ⟨r, hrNe⟩ := hAct
      have hBok := hI.bar_ok r.val r.isLt
      cases hC : cfg.pc (k23BarWordAgent r.val) with
      | none => exact absurd hC hrNe
      | some cur =>
        rw [hC] at hBok
        cases cur with
        | ready pc =>
          cases pc with
          | inl _ => exact False.elim hBok
          | inr bpc =>
            let cfg' : Config MemK23BarPC :=
              { mem := cfg.mem
                history := cfg.history ++ [Occurrence.segment (k23BarWordAgent r.val) ((idleSegment (k23BarWordAgent r.val)).reads cfg.mem) ((idleSegment (k23BarWordAgent r.val)).writes cfg.mem)]
                pending := cfg.pending
                pc := Function.update cfg.pc (k23BarWordAgent r.val) (((memRoutedExtK23WithBarrierLaunch N C T).program (k23BarWordAgent r.val)).next (.inr bpc) cfg.mem).cursor }
            have hSt : step (memRoutedExtK23WithBarrierLaunch N C T) cfg (.agent (k23BarWordAgent r.val)) cfg' :=
              step.segment (l := memRoutedExtK23WithBarrierLaunch N C T) (s := cfg)
                (a := k23BarWordAgent r.val) (pc := .inr bpc) (seg := idleSegment (k23BarWordAgent r.val)) (mem := cfg.mem)
                hC rfl rfl (fun _ hp => by simp [idleSegment] at hp) rfl
            have hLt : rankRem r cfg' < rankRem r cfg := by
              cases bpc with
              | bumpWord t =>
                have ht := hBok.1
                have hNextCur : (((memRoutedExtK23WithBarrierLaunch N C T).program (k23BarWordAgent r.val)).next (.inr (.bumpWord t)) cfg.mem).cursor =
                    some (.waiting ⟨k23BarWordAgent r.val, .bump ⟨.word ⟨.global r.val, ⟨"barrier_signal"⟩, t⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩ []
                      (fun _ => .inr (if t + 1 < N then .bumpWord (t + 1) else .done))) := by
                  simp [memRoutedExtK23WithBarrierLaunch, k23BarWordAgent, r.isLt, k23BarWordNext, ht, liftNextR, Next.cursor]
                dsimp only [rankRem, cfg']; rw [Function.update_self, hC, hNextCur]; dsimp only
                have hEx : ∃ t' < N, liftNextR (A := MemK23PC) (k23BarWordNext N r.val (.bumpWord t')) =
                    .emitGroup ⟨k23BarWordAgent r.val, .bump ⟨.word ⟨.global r.val, ⟨"barrier_signal"⟩, t⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩ []
                      (fun _ => .inr (if t + 1 < N then .bumpWord (t + 1) else .done)) :=
                  ⟨t, ht, by simp [k23BarWordNext, ht, liftNextR]⟩
                rw [dif_pos hEx]
                have htEq : Classical.choose hEx = t :=
                  k23BarWordNext_inj N r.val (Classical.choose hEx) t (Classical.choose_spec hEx).1 (Classical.choose_spec hEx).2
                rw [htEq]; omega
              | done =>
                dsimp only [rankRem, cfg']; rw [Function.update_self, hC]
                simp [memRoutedExtK23WithBarrierLaunch, k23BarWordAgent, r.isLt, k23BarWordNext, liftNextR, Next.cursor]
            have hI' := k23BarInv_step N C T σ₀ hI hSt
            have hKD' : ∀ a, (∀ r' < N, a ≠ k23BarWordAgent r') → cfg'.pc a = none := fun a ha => by
              dsimp only [cfg']; rw [Function.update_of_ne (ha r.val r.isLt)]; exact hKD a ha
            obtain ⟨sc', f, hR', hComp⟩ := ih (tot cfg') (hDec r cfg' (fun b hb => Function.update_of_ne hb _ _) hLt) cfg' hI' hKD' rfl
            exact ⟨.agent (k23BarWordAgent r.val) :: sc', f, Run.cons hSt hR', hComp⟩
        | waiting h tl k =>
          obtain ⟨rfl, t0, ht0, hNx, hDoneT, hRemT⟩ := hBok
          simp only [k23BarWordNext, ht0, ↓reduceIte, liftNextR, Next.emitGroup.injEq] at hNx
          obtain ⟨rfl, _, rfl⟩ := hNx
          obtain ⟨old, hOld⟩ := hCnt r.val t0 r.isLt ht0
          have hCur : cfg.mem.cell ⟨.global r.val, ⟨"barrier_signal"⟩, t0⟩ = .of .nat old :=
            (hRemT t0 (le_refl _) ht0).trans hOld
          have hNoInFl : ∀ kk p m, (kk, p, m) ∈ (Event.bump ⟨.word ⟨.global r.val, ⟨"barrier_signal"⟩, t0⟩, .add, 1, .atomic .sys .release⟩).accesses →
              ¬ InFlight cfg.toMachine.trace p :=
            fun _ p _ _ => k23Bar_not_inFlight hI.hist_ok p
          have hSt := step.fire (l := memRoutedExtK23WithBarrierLaunch N C T) hC
            (fun x hx => by simp at hx; subst hx; exact agent_within_self _)
            (FireGroup.cons
              (fun _ _ _ hm => by simp [Event.accesses, Bump.accesses] at hm; obtain ⟨rfl, rfl, rfl⟩ := hm; simp [AccessibleAt, Accessible, k23BarWordAgent, Agent.rankOf])
              hNoInFl (by simp [PendingFence, PendingArrival, hI.pend_nil])
              (Fire.discardAdd _ _ _ _ old (by simp [Machine.count?, hCur, MemCell.readAs_of_same]))
              (FireGroup.nil _))
          let cfg' : Config MemK23BarPC :=
            { mem := (memRoutedExtK23WithBarrierLaunch N C T).cells.put cfg.mem ⟨.global r.val, ⟨"barrier_signal"⟩, t0⟩ (.of .nat (old + 1))
              history := cfg.history ++ [Occurrence.issued (k23BarWordAgent r.val)
                ⟨k23BarWordAgent r.val, .bump ⟨.word ⟨.global r.val, ⟨"barrier_signal"⟩, t0⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩]
              pending := cfg.pending
              pc := Function.update cfg.pc (k23BarWordAgent r.val) (some (.ready (.inr (if t0 + 1 < N then .bumpWord (t0 + 1) else .done)))) }
          have hLt : rankRem r cfg' < rankRem r cfg := by
            dsimp only [rankRem, cfg']; rw [Function.update_self, hC]; dsimp only
            have hEx : ∃ t' < N, liftNextR (A := MemK23PC) (k23BarWordNext N r.val (.bumpWord t')) =
                .emitGroup ⟨k23BarWordAgent r.val, .bump ⟨.word ⟨.global r.val, ⟨"barrier_signal"⟩, t0⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩ []
                  (fun _ => .inr (if t0 + 1 < N then .bumpWord (t0 + 1) else .done)) :=
              ⟨t0, ht0, by simp [k23BarWordNext, ht0, liftNextR]⟩
            rw [dif_pos hEx]
            have htEq : Classical.choose hEx = t0 :=
              k23BarWordNext_inj N r.val (Classical.choose hEx) t0 (Classical.choose_spec hEx).1 (Classical.choose_spec hEx).2
            rw [htEq]
            by_cases hNext : t0 + 1 < N
            · simp only [hNext, ↓reduceIte]; omega
            · simp only [hNext, ↓reduceIte]; omega
          have hI' := k23BarInv_step N C T σ₀ hI hSt
          have hKD' : ∀ a, (∀ r' < N, a ≠ k23BarWordAgent r') → cfg'.pc a = none := fun a ha => by
            dsimp only [cfg']; rw [Function.update_of_ne (ha r.val r.isLt)]; exact hKD a ha
          obtain ⟨sc', f, hR', hComp⟩ := ih (tot cfg') (hDec r cfg' (fun b hb => Function.update_of_ne hb _ _) hLt) cfg' hI' hKD' rfl
          exact ⟨.agent (k23BarWordAgent r.val) :: sc', f, Run.cons hSt hR', hComp⟩
    · refine ⟨[], cfg, Run.nil _, ⟨fun a => ?_, fun _ ho => by rw [hI.pend_nil] at ho; exact nomatch ho⟩⟩
      by_cases hBarA : ∃ r < N, a = k23BarWordAgent r
      · obtain ⟨r, hr, rfl⟩ := hBarA
        by_contra hne; exact hAct ⟨⟨r, hr⟩, hne⟩
      · exact hKD a (fun r hr hEq => hBarA ⟨r, hr, hEq⟩)

theorem memRoutedExtK23WithBarrier_canCompleteFromEveryPrefix (N C T : Nat) (σ₀ : DistState)
    (hCnt : K24BarrierCounting N σ₀) :
    CanCompleteFromEveryPrefix (memRoutedExtK23WithBarrierLaunch N C T) σ₀ := by
  intro sched s hRun
  have hInv := k23BarInv_run N C T σ₀ hRun
  obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
  obtain ⟨scRem, fK23, hRunRem, hCompK23⟩ :=
    memRoutedExtK23_canCompleteFromEveryPrefix N C T Bool.false Bool.false σ₀ scK23 _ hRunK23
  -- Lift `hRunRem` step-by-step from `projK23Config s` into `memRoutedExtK23WithBarrierLaunch`!
  have hLiftRun : ∀ {k0 kf : Config MemK23PC} {sc : Schedule} (s0 : Config MemK23BarPC),
      K23BarInv N C T σ₀ s0 →
      k0 = { mem := overrideBS s0.mem σ₀, pending := [], history := s0.history.filter isK23Occ,
             pc := fun a => (s0.pc a).bind projK23Cursor } →
      Run (memRoutedExtK23Launch N C T) k0 sc kf →
      ∃ sf, Run (memRoutedExtK23WithBarrierLaunch N C T) s0 sc sf ∧
        K23BarInv N C T σ₀ sf ∧
        (fun a => (sf.pc a).bind projK23Cursor) = kf.pc := by
    intro k0 kf sc s0 hI0 hk0 hR
    induction hR generalizing s0 with
    | nil => subst hk0; exact ⟨s0, Run.nil _, hI0, rfl⟩
    | @cons k0 k1 kf ch sc' hSt _ ih =>
      subst hk0
      obtain ⟨s1, hSt1, hI1, hM1, hH1, hP1⟩ := k23Bar_lift_k23_step N C T σ₀ hI0 hSt
      have hPend1 : k1.pending = [] := by
        cases hSt with
        | segment => rfl
        | @fire a' h' tl' k' final' values' hAt _ hFG =>
          cases hFG with
          | cons _ _ _ hF hRest =>
            cases hRest with
            | nil =>
              cases hF with
              | load | store | update | fence | wait | bump | discardAdd => rfl
              | initiate act tr =>
                have hMem : Occurrence.issued a' ⟨act, .initiate tr, .noValue⟩ ∈ s1.history.filter isK23Occ := by
                  rw [hH1]; simp
                have hHo := (List.mem_filter.mp hMem).1
                exact False.elim ((hI1.hist_ok _ hHo).2.1 act tr rfl)
            | cons =>
              obtain ⟨scK23', hRunK23'⟩ := hI0.k23_run
              have hEmit := memK23_waiting_has_next N C T σ₀ hRunK23' hAt
              obtain ⟨kpc0, hNx0⟩ := hEmit
              have hTlNil := (memK23_no_bs_emission N C T a' kpc0 _ h' _ k' hNx0).1
              cases hTlNil
        | @deliver pre _ _ _ _ hP => cases pre <;> cases hP
      have hk1 : k1 =
          { mem := overrideBS s1.mem σ₀
            pending := []
            history := s1.history.filter isK23Occ
            pc := fun a => (s1.pc a).bind projK23Cursor } := by
        cases k1 with | mk m1 pc1 =>
        cases m1 with | mk mem1 hist1 pend1 =>
        dsimp only at hM1 hH1 hP1 hPend1
        subst hM1; subst hH1; subst hP1; subst hPend1; rfl
      obtain ⟨sf, hRf, hIf, hPf⟩ := ih s1 hI1 hk1
      exact ⟨sf, Run.cons hSt1 hRf, hIf, hPf⟩
  obtain ⟨sMid, hRunMid, hInvMid, hPcMid⟩ := hLiftRun s hInv rfl hRunRem
  have hK23Done : ∀ a, (∀ r < N, a ≠ k23BarWordAgent r) → sMid.pc a = none := by
    intro a ha
    rcases hInvMid.k23_pc_shape a ha with hNone | ⟨c, hC⟩
    · exact hNone
    · have h1 := congrFun hPcMid a
      simp only [hC, Option.bind_some, projK23Cursor_lift, hCompK23.1 a] at h1; cases h1
  obtain ⟨scBar, fEnd, hRunBar, hCompEnd⟩ := k23Bar_finish_barWords N C T σ₀ hCnt hInvMid hK23Done
  exact ⟨scRem ++ scBar, fEnd, runTrans hRunMid hRunBar, hCompEnd⟩

theorem memRoutedExtK23WithBarrier_completes (N C T : Nat) (σ₀ : DistState)
    (hCnt : K24BarrierCounting N σ₀) :
    Completes (memRoutedExtK23WithBarrierLaunch N C T) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ :=
    memRoutedExtK23WithBarrier_canCompleteFromEveryPrefix N C T σ₀ hCnt [] _ (Run.nil _)
  exact ⟨sched, f, hRun, hComp, fun hR => memRoutedExtK23WithBarrier_drf N C T σ₀ sched f hRun hR⟩

theorem memRoutedExtK23WithBarrier_implementsAll (N C T : Nat) (σ₀ : DistState)
    (hCnt : K24BarrierCounting N σ₀) :
    ImplementsAll (memRoutedExtK23WithBarrierLaunch N C T) σ₀ (MemK23WithBarrierPost N C T σ₀) := by
  refine ⟨⟨memRoutedExtK23WithBarrier_soundLaunch N C T, memRoutedExtK23WithBarrier_drf N C T σ₀,
      fun _ _ hRun => memRoutedExtK23WithBarrier_noFault N C T σ₀ hCnt hRun⟩,
    fun sched f hRun hComp => ?_⟩
  have hInv := k23BarInv_run N C T σ₀ hRun
  obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
  let fK23 : Config MemK23PC :=
    { mem := overrideBS f.mem σ₀
      pending := []
      history := f.history.filter isK23Occ
      pc := fun a => (f.pc a).bind projK23Cursor }
  have hCompK23 : Dist.Complete fK23 :=
    ⟨fun a => by simp [fK23, hComp.1 a], fun _ ho => nomatch ho⟩
  have hPostK23 := (memRoutedExtK23_implementsAll N C T σ₀).2 scK23 fK23 hRunK23 hCompK23
  refine ⟨hPostK23.1,
    fun c s d slot => by
      have hNe : (extCtrlAddr c.val s.val d.val slot).region ≠ ⟨"barrier_signal"⟩ := by
        fin_cases slot <;> simp [extCtrlAddr, chStartOff, chEndOff, chHeadAddr, chTailAddr]
      simpa [fK23, overrideBS, hNe] using hPostK23.2.1 c s d slot,
    fun s d => by
      have hNe : (rankPrefixAddr s.val d.val).region ≠ ⟨"barrier_signal"⟩ := by simp [rankPrefixAddr]
      simpa [fK23, overrideBS, hNe] using hPostK23.2.2.1 s d,
    fun s d c => by
      have hNe : (chPrefixAddr s.val d.val c.val).region ≠ ⟨"barrier_signal"⟩ := by simp [chPrefixAddr]
      simpa [fK23, overrideBS, hNe] using hPostK23.2.2.2.1 c s d,
    fun r t n hr ht hn => by
      have hBok := hInv.bar_ok r hr; rw [hComp.1 (k23BarWordAgent r)] at hBok
      exact hBok t ht n hn,
    fun p hp => by
      have hNeK23 : ¬ IsMemK23WrittenRegion p.region := fun h => hp (Or.inl h)
      have hNeBS : p.region ≠ ⟨"barrier_signal"⟩ := fun h => hp (Or.inr h)
      simpa [fK23, overrideBS, hNeBS] using hPostK23.2.2.2.2 p hNeK23⟩

/-- UNSIGNED (`#2964` F3 / §5 item 8). `memRoutedExtK23WithBarrierLaunch` discharges K25 entry
`AfterNotifyExtDispatchWithChPrefix E f23.mem` AND steps `barrier_signal` headroom `k + 1 → k`! -/
theorem memRoutedExtK23WithBarrier_discharges_of_k22MultiRankPost (E : ExtendedDispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    {k : Nat} (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hCnt : K24BarrierCounting E.numRanks σ₀) (hHead : K24BarrierHeadroom E.numRanks (k + 1) σ₀)
    {f22 : Config K22PC}
    (hPost22 : K22MultiRankPost E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ f22)
    (hBS22 : ∀ r t, r < E.numRanks → t < E.numRanks →
      f22.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩)
    {sched23 : Schedule} {f23 : Config MemK23BarPC}
    (hRun23 : Run (memRoutedExtK23WithBarrierLaunch E.numRanks E.numChannels E.numTokens)
      ((memRoutedExtK23WithBarrierLaunch E.numRanks E.numChannels E.numTokens).initial f22.mem) sched23 f23)
    (hComp23 : Dist.Complete f23) :
    AfterNotifyExtDispatchWithChPrefix E f23.mem ∧
    K24BarrierCounting E.numRanks f23.mem ∧
    K24BarrierHeadroom E.numRanks k f23.mem := by
  have hInv := k23BarInv_run E.numRanks E.numChannels E.numTokens f22.mem hRun23
  obtain ⟨scK23, hRunK23⟩ := hInv.k23_run
  let fK23 : Config MemK23PC :=
    { mem := overrideBS f23.mem f22.mem
      pending := []
      history := f23.history.filter isK23Occ
      pc := fun a => (f23.pc a).bind projK23Cursor }
  have hCompK23 : Dist.Complete fK23 :=
    ⟨fun a => by simp [fK23, hComp23.1 a], fun _ ho => nomatch ho⟩
  have hAfterOver := memRoutedExtK23_discharges_of_k22MultiRankPost E threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe σ₀ hNR hPost22 hRunK23 hCompK23
  have hAfter : AfterNotifyExtDispatchWithChPrefix E f23.mem := by
    refine ⟨⟨hAfterOver.base.numRanksEq,
      ⟨fun c s d => by simpa [overrideBS, chStartOff] using hAfterOver.base.ringInit.startOffZero c s d,
       fun c s d => by simpa [overrideBS, chEndOff] using hAfterOver.base.ringInit.endOffZero c s d,
       fun c s d => by simpa [overrideBS, chTailAddr] using hAfterOver.base.ringInit.tailZero c s d,
       fun c s d => by simpa [overrideBS, chHeadAddr] using hAfterOver.base.ringInit.headZero c s d,
       fun s d => by simpa [overrideBS, rankPrefixAddr] using hAfterOver.base.ringInit.rankPrefix s d⟩⟩,
      fun c s d => by simpa [overrideBS, chPrefixAddr] using hAfterOver.chPrefix c s d,
      fun s t d => by simpa [overrideBS, isTokenInRankAddr] using hAfterOver.isTokenInRank s t d⟩
  have hCnt22 : K24BarrierCounting E.numRanks f22.mem := fun r t hr ht => by
    rw [hBS22 r t hr ht]; exact hCnt r t hr ht
  have hPost23 := (memRoutedExtK23WithBarrier_implementsAll E.numRanks E.numChannels E.numTokens f22.mem hCnt22).2 sched23 f23 hRun23 hComp23
  refine ⟨hAfter, ?_, ?_⟩
  · intro r t hr ht
    obtain ⟨n, hn⟩ := hCnt r t hr ht
    exact ⟨n + 1, hPost23.2.2.2.2.1 r t n hr ht ((hBS22 r t hr ht).trans hn)⟩
  · intro r t n hr ht hc
    obtain ⟨n₀, hn₀⟩ := hCnt r t hr ht
    have hPost := hPost23.2.2.2.2.1 r t n₀ hr ht ((hBS22 r t hr ht).trans hn₀)
    rw [hPost] at hc
    have hEq : n₀ + 1 = n := Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using congrArg (fun c => c.readAs .nat) hc)
    have hB := hHead r t n₀ hr ht hn₀
    omega

/-- UNSIGNED (Single-change negative control for `memRoutedExtK23WithBarrierLaunch`). Starting with
non-`.nat` `barrier_signal[0, 0]` blocks rank 0's `discardAdd`, refuting `Completes`! -/
theorem neg_memRoutedExtK23WithBarrier_nonNatBarrier_not_completes (N C T : Nat) (hN : 0 < N)
    (σ₀ : DistState) (hBad : σ₀.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0) :
    ¬ Completes (memRoutedExtK23WithBarrierLaunch N C T) σ₀ := by
  rintro ⟨sched, f, hRun, hComp, _⟩
  have hInv := k23BarInv_run N C T σ₀ hRun
  have hNoPass : ∀ {s g : Config MemK23BarPC} {sc : Schedule},
      Run (memRoutedExtK23WithBarrierLaunch N C T) s sc g → K23BarInv N C T σ₀ s →
      (s.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 ∧
        (s.pc (k23BarWordAgent 0) = some (.ready (.inr (.bumpWord 0))) ∨
         ∃ h cont, s.pc (k23BarWordAgent 0) = some (.waiting h [] cont) ∧
           liftNextR (k23BarWordNext N 0 (.bumpWord 0)) = .emitGroup h [] cont)) →
      g.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 ∧ g.pc (k23BarWordAgent 0) ≠ none := by
    intro s g sc hR hI hP
    induction hR with
    | nil =>
      refine ⟨hP.1, ?_⟩
      rcases hP.2 with h1 | ⟨_, _, h2, _⟩
      · simp [h1]
      · simp [h2]
    | @cons sCur sNext _ _ _ hSt _ ih =>
      apply ih (k23BarInv_step N C T σ₀ hI hSt)
      obtain ⟨hBS0, hCase⟩ := hP
      cases hSt with
      | @segment a pc seg mem atPC hCode _ _ hSucc =>
        have hseg : seg = idleSegment a := by rw [hCode]; rfl
        subst hseg; simp [idleSegment] at hSucc; subst hSucc
        by_cases ha : a = k23BarWordAgent 0
        · subst ha
          rcases hCase with hEq | ⟨_, _, hEq, _⟩ <;> rw [hEq] at atPC <;> cases atPC
          refine ⟨hBS0, Or.inr
            ⟨⟨k23BarWordAgent 0, .bump ⟨.word ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩, .add, 1, .atomic .sys .release⟩, .discardAddResult⟩,
             (fun _ => .inr (if 1 < N then .bumpWord 1 else .done)), ?_, by simp [k23BarWordNext, hN, liftNextR]⟩⟩
          dsimp only; rw [Function.update_self]; simp [memRoutedExtK23WithBarrierLaunch, k23BarWordAgent, hN, k23BarWordNext, liftNextR, Next.cursor]
        · refine ⟨hBS0, ?_⟩; simpa [Function.update_of_ne (Ne.symm ha)] using hCase
      | @fire a h tl cont final values atPC _ hFG =>
        by_cases ha : a = k23BarWordAgent 0
        · subst ha
          rcases hCase with hEq | ⟨h', cont', hEq, hNx⟩
          · rw [hEq] at atPC; cases atPC
          · rw [hEq] at atPC; cases atPC
            simp only [k23BarWordNext, hN, ↓reduceIte, liftNextR, Next.emitGroup.injEq] at hNx
            obtain ⟨rfl, _, _⟩ := hNx
            cases hFG with
            | cons _ _ _ hFire _ =>
              cases hFire with
              | discardAdd _ _ _ _ _ hRd => simp [Machine.count?, hBS0, MemCell.readAs, MemCell.of] at hRd
        · -- Either another rank `r' ≠ 0` `k23BarWordAgent` fired, or a K23 agent fired (never touches `barrier_signal`!)
          have hBS0' : final.mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = MemCell.of .int 0 := by
            by_cases hBarA : ∃ r' < N, a = k23BarWordAgent r'
            · obtain ⟨r', hr', rfl⟩ := hBarA
              have hne0 : r' ≠ 0 := fun h => ha (by subst h; rfl)
              have hBok := hI.bar_ok r' hr'; rw [atPC] at hBok
              obtain ⟨rfl, t0, ht0, hNx, _⟩ := hBok
              simp only [k23BarWordNext, ht0, ↓reduceIte, liftNextR, Next.emitGroup.injEq] at hNx
              obtain ⟨rfl, _, _⟩ := hNx
              cases hFG with
              | cons _ _ _ hFire hRest =>
                cases hRest with | nil => cases hFire with
                | discardAdd =>
                  show (sCur.mem.putCell ⟨.global r', ⟨"barrier_signal"⟩, t0⟩ _).cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0
                  simp [DistState.putCell, hne0.symm, hBS0]
            · -- K23 agent: never writes `barrier_signal`!
              have hNotBar : ∀ r' < N, a ≠ k23BarWordAgent r' := fun r' hr' hEq => hBarA ⟨r', hr', hEq⟩
              rcases hI.k23_pc_shape a hNotBar with hNone | ⟨c, hC⟩
              · rw [hNone] at atPC; cases atPC
              · rw [hC] at atPC
                cases c with
                | ready _ => simp [liftK23Cursor] at atPC
                | waiting h0 tl0 k0 =>
                  simp only [liftK23Cursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
                  obtain ⟨rfl, rfl, _⟩ := atPC
                  obtain ⟨scK23, hRunK23⟩ := hI.k23_run
                  have hEmit := memK23_waiting_has_next N C T σ₀ hRunK23 (a := a) (h := h0) (tl := tl0) (k := k0)
                    (by simp only [hC, Option.bind_some, projK23Cursor_lift])
                  obtain ⟨kpc0, hNxK23⟩ := hEmit
                  obtain ⟨rfl, hNoBSAcc, _, hNoBSBump, _, _⟩ := memK23_no_bs_emission N C T a kpc0 _ h0 tl0 k0 hNxK23
                  cases hFG with
                  | cons _ _ _ hFire hRest =>
                    cases hRest with | nil =>
                    cases hFire with
                    | load | fence | wait | initiate => exact hBS0
                    | store _ p m _ =>
                      have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .store p m (by simp [Event.accesses])
                      have hne : (⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ : Addr) ≠ p := fun h => hpNe (h ▸ rfl)
                      show (sCur.mem.putCell p _).cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0
                      simp [DistState.putCell, hne, hBS0]
                    | update _ p m _ =>
                      have hpNe : p.region ≠ ⟨"barrier_signal"⟩ := hNoBSAcc .update p m (by simp [Event.accesses])
                      have hne : (⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ : Addr) ≠ p := fun h => hpNe (h ▸ rfl)
                      show (sCur.mem.putCell p _).cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0
                      simp [DistState.putCell, hne, hBS0]
                    | discardAdd _ p n m _ =>
                      have hne : (⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ : Addr) ≠ p := fun h =>
                        hNoBSBump ⟨.word p, .add, n, m⟩ (by simp [Event.bump?]) 0 0 (by rw [← h])
                      show (sCur.mem.putCell p _).cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0
                      simp [DistState.putCell, hne, hBS0]
                    | bump _ b _ _ =>
                      cases b with
                      | mk cnt op amt mod =>
                        cases cnt with
                        | phase _ _ | rendezvous _ | delivered _ => exact hBS0
                        | word p =>
                          have hne : (⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ : Addr) ≠ p := fun h =>
                            hNoBSBump ⟨.word p, op, amt, mod⟩ (by simp [Event.bump?]) 0 0 (by rw [← h])
                          show (sCur.mem.putCell p _).cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0
                          simp [DistState.putCell, hne, hBS0]
          refine ⟨hBS0', ?_⟩; simpa [Function.update_of_ne (Ne.symm ha)] using hCase
      | @deliver pre _ _ _ _ hP => rw [hI.pend_nil] at hP; cases pre <;> cases hP
  have hNone : (memRoutedExtK23Launch N C T).start (k23BarWordAgent 0) = none := by
    simp [memRoutedExtK23Launch, memRoutedExtK23LaunchWith, notifyRank?, chPrefixCoords?, k23BarWordAgent]
  have hInit : ((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀).mem.cell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ = .of .int 0 ∧
      (((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀).pc (k23BarWordAgent 0) = some (.ready (.inr (.bumpWord 0))) ∨
       ∃ h cont, ((memRoutedExtK23WithBarrierLaunch N C T).initial σ₀).pc (k23BarWordAgent 0) = some (.waiting h [] cont) ∧
         liftNextR (k23BarWordNext N 0 (.bumpWord 0)) = .emitGroup h [] cont) :=
    ⟨hBad, Or.inl (by simp only [Launch.initial, memRoutedExtK23WithBarrierLaunch]; rw [hNone]; simp [k23BarWordAgent, hN])⟩
  exact (hNoPass hRun (k23BarInv_init N C T σ₀) hInit).2 (hComp.1 (k23BarWordAgent 0))

/-! ## Section 4: Unbroken All-Launch 2-Iteration Raw-Int32 End-to-End Theorem & Zero-Binder Witnesses -/

private theorem k22MultiRank_preserves_barrier_signal (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads) (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (σ₀ : DistState) {sched : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f22)
    (comp22 : Dist.Complete f22) (r t : Nat) :
    f22.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
  have hPost := (k22MultiRank_correct P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀).2.2.2.2.2.2
    sched f22 run22 comp22
  exact hPost.2.2.2.2.2 ⟨.global r, ⟨"barrier_signal"⟩, t⟩ (by
    rintro ⟨s, hW⟩
    simp [IsK22WrittenAddr, numTokensPerRankAddr, numTokensPerExpertAddr, isTokenInRankAddr, shExpertAddr, shRankAddr] at hW)

private theorem k22MultiRank_preserves_genStart (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads) (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    (G : GeneralCombineParams) (σ₀ : DistState) (hStart : GenStartS4 G σ₀)
    {sched : Schedule} {f22 : Config K22PC}
    (run22 : Run (k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
      ((k22MultiRankLaunch P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched f22)
    (comp22 : Dist.Complete f22) :
    GenStartS4 G f22.mem := by
  have hPost := (k22MultiRank_correct P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀).2.2.2.2.2.2
    sched f22 run22 comp22
  have hFr := hPost.2.2.2.2.2
  refine ⟨fun c s d => (hFr _ (by rintro ⟨r, hW⟩; simp [IsK22WrittenAddr, extSharedTail, numTokensPerRankAddr, numTokensPerExpertAddr, isTokenInRankAddr, shExpertAddr, shRankAddr] at hW)).trans (hStart.sharedTail c s d),
    fun c s d w => (hFr _ (by rintro ⟨r, hW⟩; simp [IsK22WrittenAddr, extWarpHead, numTokensPerRankAddr, numTokensPerExpertAddr, isTokenInRankAddr, shExpertAddr, shRankAddr] at hW)).trans (hStart.warpHead c s d w),
    fun c s w => (hFr _ (by rintro ⟨r, hW⟩; simp [IsK22WrittenAddr, extWarpRetired, numTokensPerRankAddr, numTokensPerExpertAddr, isTokenInRankAddr, shExpertAddr, shRankAddr] at hW)).trans (hStart.warpRetired c s w)⟩

private theorem evalLocalExpertsExt_eq_of_rowMajorSHK25 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ₀ : DistState) {f25 : Config (MemExtPC E.numTokens)}
    (hPost : RowMajorSHK25Post E σ₀ f25)
    (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
    (hRow : E.toDispatchParams.rows d row = some (s, t)) (h : Fin E.hidden) :
    evalLocalExpertsExt E expertFn f25.mem d row h =
      rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h := by
  let σDummy : DistState :=
    { numRanks := f25.mem.numRanks
      cell := fun p =>
        if p.region = ⟨"send_head"⟩ then
          match p.space with
          | .global s0 =>
            let td := Nat.unpair p.offset
            if hs : s0 < E.numRanks then
              if ht : td.1 < E.numTokens then
                if hd : td.2 < E.numRanks then
                  .of .int (E.sendHeadVal (E.tokenChannel ⟨td.1, ht⟩) ⟨s0, hs⟩ ⟨td.1, ht⟩ ⟨td.2, hd⟩)
                else f25.mem.cell p
              else f25.mem.cell p
            else f25.mem.cell p
          | _ => f25.mem.cell p
        else if p.region = ⟨"channel_tail_idx"⟩ ∨ p.region = ⟨"channel_head_idx"⟩ then
          match p.space with
          | .global d0 =>
            let cs := Nat.unpair p.offset
            if hch : cs.1 < E.numChannels then
              if hs : cs.2 < E.numRanks then
                if hd : d0 < E.numRanks then
                  .of .nat (E.chRouteLen ⟨cs.1, hch⟩ ⟨cs.2, hs⟩ ⟨d0, hd⟩)
                else f25.mem.cell p
              else f25.mem.cell p
            else f25.mem.cell p
          | _ => f25.mem.cell p
        else f25.mem.cell p
      context := f25.mem.context }
  have hSameEval : evalLocalExpertsExt E expertFn f25.mem d row h =
      evalLocalExpertsExt E expertFn σDummy d row h := by
    unfold evalLocalExpertsExt extRecvXOfState
    have hX : ∀ h' : Fin E.hidden, σDummy.cell (extRecvXAddr d.val row h'.val) =
        f25.mem.cell (extRecvXAddr d.val row h'.val) := fun h' => by
      simp [σDummy, extRecvXAddr]
    have hI : ∀ j : Fin E.topK, σDummy.cell (recvTopkIdxAddr d.val row j.val) =
        f25.mem.cell (recvTopkIdxAddr d.val row j.val) := fun j => by
      simp [σDummy, recvTopkIdxAddr]
    have hW : ∀ j : Fin E.topK, σDummy.cell (recvTopkWeightAddr d.val row j.val) =
        f25.mem.cell (recvTopkWeightAddr d.val row j.val) := fun j => by
      simp [σDummy, recvTopkWeightAddr]
    simp only [hX, hI, hW]
  rw [hSameEval]
  let fDummy : Config ExtPC := { mem := σDummy, history := [], pending := [], pc := fun _ => none }
  have hExt : ExtK25DispatchPost E σ₀ fDummy :=
    ⟨by simpa [fDummy, σDummy, extRecvXOfState, extRecvXAddr] using hPost.2.1,
     fun ch s' d' k hk => by simpa [fDummy, σDummy, recvSrcIdxAddr] using hPost.2.2.1 ch s' d' k hk,
     fun ch s' d' k hk j => by simpa [fDummy, σDummy, recvTopkIdxAddr] using hPost.2.2.2.1 ch s' d' k hk j,
     fun ch s' d' k hk j => by simpa [fDummy, σDummy, recvTopkWeightAddr] using hPost.2.2.2.2.1 ch s' d' k hk j,
     fun ch s' d' => by simpa [fDummy, σDummy, chRecvOffsetAddr] using hPost.2.2.2.2.2.1 ch s' d',
     fun s' d' t' => by simp [fDummy, σDummy, chSendHeadAddr, Nat.unpair_pair, s'.isLt, t'.isLt, d'.isLt],
     fun s' d' => by simpa [fDummy, σDummy, rankPrefixAddr] using hPost.2.2.2.2.2.2.2.1 s' d',
     fun ch s' d' => by simp [fDummy, σDummy, chTailAddr, chHeadAddr, Nat.unpair_pair, ch.isLt, s'.isLt, d'.isLt]⟩
  exact evalLocalExpertsExt_eq_of_extK25 E expertFn σ₀ hExt d row s t hRow h

private theorem genDispatch_chPos_chRouteToken_eq (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (c : Fin E.numChannels) (s d : Fin E.numRanks) (k : Nat) (hk : k < E.chRouteLen c s d) :
    (genCombineParamsOfDispatch E E.toDispatchParams.routing k28Cap k28Chunk numRedWarps
        hChunk hRedWarps hChunkLeCap hSentinel).chPos c s d (E.chRouteToken c s d k hk).val = k :=
  extDispatch_chPos_chRouteToken_eq E (k28Chunk + numRedWarps) k28Chunk numRedWarps
    hChunk hRedWarps (by omega) hSentinel c s d k hk

private theorem applyLocalExpertsExt_discharges_genRowLayoutS4 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (σ_disp : DistState)
    (hEval : ∀ (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
      (h : Fin E.hidden),
      E.toDispatchParams.rows d row = some (s, t) →
        evalLocalExpertsExt E expertFn σ_disp d row h =
          rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    GenRowLayoutS4 G
      (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2)
      (applyLocalExpertsExt E expertFn σ_disp) := by
  intro G c s d t h hLo hHi hd
  have hChEq : c = E.tokenChannel t := E.token_channel_unique t c hLo hHi
  have hMemSlice : t ∈ E.chSliceTokens c := (E.mem_chSliceTokens_iff c t).mpr hChEq
  have hRouted : E.toDispatchParams.tokenToRank s t d = Bool.true :=
    (E.toDispatchParams.mem_routing_dest s t d).mp hd
  have hMemCh : t ∈ E.chRouteTokens c s d := List.mem_filter.mpr ⟨hMemSlice, hRouted⟩
  obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMemCh
  have hPos : G.chPos c s d t.val = k := by
    have hTok : E.chRouteToken c s d k hk = t := hGet
    rw [← hTok]
    exact genDispatch_chPos_chRouteToken_eq E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel c s d k hk
  obtain ⟨hGlob, hGlobTok⟩ := E.chRouteToken_eq_global c s d k hk
  have hRow : E.toDispatchParams.rows d (E.rankOffset s d + E.chStartOffset c s d + k) = some (s, t) := by
    have hAdd : E.rankOffset s d + E.chStartOffset c s d + k =
        E.toDispatchParams.startOffset s d + (E.chStartOffset c s d + k) := by
      unfold ExtendedDispatchParams.rankOffset; omega
    rw [hAdd, E.toDispatchParams.rows_at s d (E.chStartOffset c s d + k) hGlob, hGlobTok]
    exact congrArg (fun x => some (s, x)) hGet
  change (applyLocalExpertsExt E expertFn σ_disp).cell
    (extXAddr E.hidden d.val (E.rankOffset s d + E.chStartOffset c s d + G.chPos c s d t.val) h.val) = _
  rw [hPos, applyLocalExpertsExt_cell_x, hEval d _ s t h hRow]

private theorem genCombineS4_preserves_cell_outside (G : GeneralCombineParams) (σ₀ : DistState)
    {sched : Schedule} {f28 : Config GenCombinePC}
    (run28 : Run (generalCombineS4Launch G) ((generalCombineS4Launch G).initial σ₀) sched f28)
    (r : Rank) (reg : RegionName) (off : Nat)
    (h1 : reg ≠ "channel_x_buffers") (h2 : reg ≠ "channel_tail_idx")
    (h3 : reg ≠ "channel_head_idx") (h4 : reg ≠ "recv_x") :
    f28.mem.cell ⟨.global r, reg, off⟩ = σ₀.cell ⟨.global r, reg, off⟩ :=
  (generalCombineS4_preserves_numRanks_and_frame G Bool.false Bool.false Bool.false Bool.true σ₀ run28).2 r reg off h1 h2 h3 h4

private theorem withPayloadH_routing_eq' (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) :
    (E.withPayloadH np).toDispatchParams.routing = E.toDispatchParams.routing := by
  have hTTR : ∀ s t d, (E.withPayloadH np).toDispatchParams.tokenToRank s t d = E.toDispatchParams.tokenToRank s t d := by
    intro s t d
    unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank
    congr 1; funext j
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
    cases E.topkIdx s t j <;> rfl
  unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routing
  dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
  congr 1
  · funext s t; ext d
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact Iff.of_eq (congrArg (· = Bool.true) (hTTR s t d))
  · funext s t d
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
    cases E.topkIdx s t j <;> rfl

private theorem cachedExtMetadataG_withPayloadH (E : ExtendedDispatchParams)
    (np : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ) {σ_G : DistState}
    (hM : CachedExtMetadataG E σ_G) : CachedExtMetadataG (E.withPayloadH np) σ_G := by
  have hTTR : ∀ s t d, (E.withPayloadH np).toDispatchParams.tokenToRank s t d = E.toDispatchParams.tokenToRank s t d := by
    intro s t d
    unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.tokenToRank
    congr 1; funext j
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
    cases E.topkIdx s t j <;> rfl
  have hChToks : ∀ ch s d, (E.withPayloadH np).chRouteTokens ch s d = E.chRouteTokens ch s d := fun ch s d => by
    unfold ExtendedDispatchParams.chRouteTokens; apply List.filter_congr; intro t _; exact hTTR s t d
  have hChLen : ∀ ch s d, (E.withPayloadH np).chRouteLen ch s d = E.chRouteLen ch s d :=
    fun ch s d => congrArg List.length (hChToks ch s d)
  have hChStart : ∀ ch s d, (E.withPayloadH np).chStartOffset ch s d = E.chStartOffset ch s d := fun ch s d => by
    unfold ExtendedDispatchParams.chStartOffset; exact Finset.sum_congr rfl fun c' _ => hChLen c' s d
  have hChEnd : ∀ ch s d, (E.withPayloadH np).chEndOffset ch s d = E.chEndOffset ch s d := fun ch s d => by
    unfold ExtendedDispatchParams.chEndOffset; rw [hChStart, hChLen]
  have hRankOff : ∀ s d, (E.withPayloadH np).rankOffset s d = E.rankOffset s d := fun s d => by
    unfold ExtendedDispatchParams.rankOffset VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.startOffset
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
    refine Finset.sum_congr rfl fun s' _ => congrArg List.length (List.filter_congr fun t _ => hTTR s' t d)
  have hEndOff : ∀ s d, (E.withPayloadH np).toDispatchParams.endOffset s d = E.toDispatchParams.endOffset s d := fun s d => by
    unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.endOffset
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.startOffset
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeLen
      VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.routeTokens
    dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH]
    congr 1
    · exact Finset.sum_congr rfl fun s' _ => congrArg List.length (List.filter_congr fun t _ => hTTR s' t d)
    · exact congrArg List.length (List.filter_congr fun t _ => hTTR s t d)
  have hChTok : ∀ ch s d k0 hk0,
      (E.withPayloadH np).chRouteToken ch s d k0 hk0 = E.chRouteToken ch s d k0 (hChLen ch s d ▸ hk0) := by
    intro ch s d k0 hk0
    unfold ExtendedDispatchParams.chRouteToken
    have hgo : ∀ (l₁ l₂ : List (Fin E.numTokens)) (hl : l₁ = l₂) (h1 : k0 < l₁.length),
        l₁[k0]'h1 = l₂[k0]'(hl ▸ h1) := by intro l₁ l₂ hl h1; subst hl; rfl
    exact hgo _ _ (hChToks ch s d) hk0
  refine ⟨fun s d => by rw [hEndOff]; exact hM.rankPrefix s d,
    fun ch s d k0 hk0 j => by
      have hk0' : k0 < E.chRouteLen ch s d := hChLen ch s d ▸ hk0
      rw [hRankOff, hChStart, hChTok ch s d k0 hk0]
      have hLE : (E.withPayloadH np).toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k0 hk0') d j =
          E.toDispatchParams.localExpertIdx s (E.chRouteToken ch s d k0 hk0') d j := by
        unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertIdx
        dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
          VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
          VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
        cases E.topkIdx s (E.chRouteToken ch s d k0 hk0') j <;> rfl
      rw [hLE]; exact hM.cachedRecvTopkIdx ch s d k0 hk0' j,
    fun ch s d k0 hk0 j => by
      have hk0' : k0 < E.chRouteLen ch s d := hChLen ch s d ▸ hk0
      rw [hRankOff, hChStart, hChTok ch s d k0 hk0]
      have hLW : (E.withPayloadH np).toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k0 hk0') d j =
          E.toDispatchParams.localExpertWeight s (E.chRouteToken ch s d k0 hk0') d j := by
        unfold VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.localExpertWeight
        dsimp only [ExtendedDispatchParams.toDispatchParams, ExtendedDispatchParams.withPayloadH,
          VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.ownsExpert,
          VeriTile.Bench.TileScaleDeepEPV1.Parametric.DispatchParams.numLocalExperts]
        cases E.topkIdx s (E.chRouteToken ch s d k0 hk0') j <;> rfl
      rw [hLW]; exact hM.cachedRecvTopkWeight ch s d k0 hk0' j,
    fun ch s d => by rw [hChEnd]; exact hM.chPrefix ch s d,
    fun s t d => by rw [hTTR]; exact hM.isTokenInRank s t d⟩

/-- UNSIGNED (`#2600` §5 items 1(i), 2, 3, 6, 8 + `#2964` F1, F2, F3). **Headline Unbroken
All-Launch 2-Iteration Raw-Int32 End-to-End Completion Theorem:**
from `σ₀` with `K24BarrierCounting E.numRanks σ₀` and `K24BarrierHeadroom E.numRanks (k + 4) σ₀`,
constructs complete, race-free, fault-free concurrent runs across ALL NINE S4 launches:
- **Iteration 1:** `k22MultiRankLaunch` → `memRoutedExtK23WithBarrierLaunch` (`+1`: `k + 4 → k + 3`)
  → `rowMajorSHDispatchLaunch` → `applyLocalExpertsExt` → `inPlaceExtK27Launch` (`+1`: `k + 3 → k + 2`)
  → `generalCombineS4Launch`
- **Transition:** `resetK28GeneralSharedMem` → **`k24Int32OptionALaunch`** (real concurrent S4 launch!
  writes raw `.of .int 0` to all `4 * C * N` row-major control cells, steps `+1`: `k + 2 → k + 1`,
  and inhabits `K24WrapPostContract`)
- **Iteration 2:** **`k24RawPullback`** (ZERO `ctrlNat` state conversion — raw `.of .int 0` preserved!)
  → **`rowMajorSHCachedDispatchLaunch`** (running DIRECTLY on raw `.of .int 0` via §5 item 1(i)!)
  → `applyLocalExpertsExt` → `inPlaceExtK27Launch` (`+1`: `k + 1 → k`) → `generalCombineS4Launch`
  = exact `moeCombine` / `topkExpertEvalExt` on any fresh second-iteration payload AND carried
  `K24BarrierHeadroom E.numRanks k f28_2.mem`! -/
theorem deepep_allLaunch_twoIter_rawInt0_chain_completes
    (E : ExtendedDispatchParams)
    (newPayload : Fin E.numRanks → Fin E.numTokens → Fin E.hidden → ℝ)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : DL85ClearOrdering clearCfg)
    {k : Nat} (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hCnt : K24BarrierCounting E.numRanks σ₀)
    (hHead : K24BarrierHeadroom E.numRanks (k + 4) σ₀)
    (hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel) σ₀) :
    let E' := E.withPayloadH newPayload
    let φInv := deepepUnifiedAddrMapInv E.numRanks E.numChannels
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config MemK23BarPC)
      (sched25 : Schedule) (f25 : Config (MemExtPC E.numTokens))
      (sched27 : Schedule) (f27 : Config InPlaceK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC)
      (sched24 : Schedule) (f24 : Config K24Int32PC)
      (sched26 : Schedule) (f26 : Config (MemExtPC E.numTokens))
      (sched27_2 : Schedule) (f27_2 : Config InPlaceK27PC)
      (sched28_2 : Schedule) (f28_2 : Config GenCombinePC),
      let G1 := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
      let G2 := genCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
      let σ24_G := transportStateUnderMap φInv (resetK28GeneralSharedMem f28.mem)
      let σ26_raw := k24RawPullback E.numRanks E.numChannels f24.mem
      Run (k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg)
        ((k22MultiRankLaunch E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
          hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg).initial σ₀) sched22 f22 ∧
      Dist.Complete f22 ∧
      Run (memRoutedExtK23WithBarrierLaunch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23WithBarrierLaunch E.numRanks E.numChannels E.numTokens).initial f22.mem) sched23 f23 ∧
      Dist.Complete f23 ∧
      Run (rowMajorSHDispatchLaunch E repairedExtVariant)
        ((rowMajorSHDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧
      Dist.Complete f25 ∧
      Run (inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27 ∧
      Dist.Complete f27 ∧
      Run (generalCombineS4Launch G1) ((generalCombineS4Launch G1).initial f27.mem) sched28 f28 ∧
      Dist.Complete f28 ∧
      Run (k24Int32OptionALaunch E.numRanks E.numChannels)
        ((k24Int32OptionALaunch E.numRanks E.numChannels).initial σ24_G) sched24 f24 ∧
      Dist.Complete f24 ∧ K24WrapPostContract E.numChannels E.numRanks σ24_G f24.mem ∧
      Run (rowMajorSHCachedDispatchLaunch E' repairedExtVariant)
        ((rowMajorSHCachedDispatchLaunch E' repairedExtVariant).initial σ26_raw) sched26 f26 ∧
      Dist.Complete f26 ∧ ¬ DataRace (rowMajorSHCachedDispatchLaunch E' repairedExtVariant) f26.history ∧
      Run (inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((inPlaceExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E' expertFn f26.mem)) sched27_2 f27_2 ∧
      Dist.Complete f27_2 ∧
      Run (generalCombineS4Launch G2) ((generalCombineS4Launch G2).initial f27_2.mem) sched28_2 f28_2 ∧
      Dist.Complete f28_2 ∧
      K24BarrierCounting E.numRanks f28_2.mem ∧ K24BarrierHeadroom E.numRanks k f28_2.mem ∧
      (∀ r t n : Nat, r < E.numRanks → t < E.numRanks →
        σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
        f28_2.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 4)) ∧
      (E.numRanks ∣ E.numExperts →
        ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
          combineOfGenS4State G2 f28_2.mem s (t, h) =
            topkExpertEvalExt E' expertFn s t (fun h' => newPayload s t h') h) := by
  intro E' φInv
  have hChunkLeCap : k28Chunk ≤ k28Cap := by omega
  have hK22_all := k22MultiRank_correct E.toDispatchParams threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀
  obtain ⟨sched22, f22, run22, comp22, _⟩ := hK22_all.2.2.2.2.1
  have hPost22 := hK22_all.2.2.2.2.2.2 sched22 f22 run22 comp22
  have hReq := hPost22.2.2.2.2.1
  have hBS22 : ∀ r t, r < E.numRanks → t < E.numRanks →
      f22.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ :=
    fun r t _ _ => k22MultiRank_preserves_barrier_signal E.toDispatchParams threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear σ₀ run22 comp22 r t
  have hCnt22 : K24BarrierCounting E.numRanks f22.mem := fun r t hr ht => by
    rw [hBS22 r t hr ht]; exact hCnt r t hr ht
  obtain ⟨sched23, f23, run23, comp23, _⟩ :=
    memRoutedExtK23WithBarrier_completes E.numRanks E.numChannels E.numTokens f22.mem hCnt22
  have hPost23 := (memRoutedExtK23WithBarrier_implementsAll E.numRanks E.numChannels E.numTokens f22.mem hCnt22).2 sched23 f23 run23 comp23
  obtain ⟨hAfter23, hCnt23, hHead23⟩ :=
    memRoutedExtK23WithBarrier_discharges_of_k22MultiRankPost E threads expertsPerSM ranksPerSM
      hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe (k := k + 3)
      σ₀ hNR hCnt hHead hPost22 hBS22 run23 comp23
  obtain ⟨sched25, f25, run25, comp25, _⟩ := rowMajorSHDispatch_completes E f23.mem hAfter23
  have hPost25 := (rowMajorSHDispatch_implementsAll E f23.mem hAfter23).2 sched25 f25 run25 comp25
  have hBS_exp1 : ∀ r t, r < E.numRanks → t < E.numRanks →
      (applyLocalExpertsExt E expertFn f25.mem).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ =
      f23.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := fun r t hr ht => by
    rw [applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp)]
    exact hPost25.2.2.2.2.2.2.2.2.2.2.2 r t hr ht
  have hCnt_exp1 : K24BarrierCounting E.numRanks (applyLocalExpertsExt E expertFn f25.mem) :=
    fun r t hr ht => by rw [hBS_exp1 r t hr ht]; exact hCnt23 r t hr ht
  have hHead_exp1 : K24BarrierHeadroom E.numRanks (k + 3) (applyLocalExpertsExt E expertFn f25.mem) :=
    fun r t n hr ht hc => hHead23 r t n hr ht (by rwa [hBS_exp1 r t hr ht] at hc)
  obtain ⟨sched27, f27, run27, comp27, _⟩ :=
    inPlaceExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E expertFn f25.mem) hCnt_exp1
  have hPost27 := (inPlaceExtK27_implementsAll E.numRanks E.numChannels E.numTokens E.hChannels
    (applyLocalExpertsExt E expertFn f25.mem) hCnt_exp1).2 sched27 f27 run27 comp27
  -- Discharge K28 preconditions for Iteration 1
  have hStart22 := k22MultiRank_preserves_genStart E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear _ σ₀ hStart0 run22 comp22
  have hStart23 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f23.mem :=
    ⟨fun c s d => (hPost23.2.2.2.2.2 _ (by simp [IsMemK23WithBarrierWrittenRegion, IsMemK23WrittenRegion, IsExtCtrlRegion, extSharedTail])).trans (hStart22.sharedTail c s d),
     fun c s d w => (hPost23.2.2.2.2.2 _ (by simp [IsMemK23WithBarrierWrittenRegion, IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpHead])).trans (hStart22.warpHead c s d w),
     fun c s w => (hPost23.2.2.2.2.2 _ (by simp [IsMemK23WithBarrierWrittenRegion, IsMemK23WrittenRegion, IsExtCtrlRegion, extWarpRetired])).trans (hStart22.warpRetired c s w)⟩
  have hStart25 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) f25.mem :=
    ⟨fun c s d => (hPost25.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart23.sharedTail c s d),
     fun c s d w => (hPost25.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart23.warpHead c s d w),
     fun c s w => (hPost25.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart23.warpRetired c s w)⟩
  let back1 : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp1 := applyLocalExpertsExt_discharges_genRowLayoutS4 E expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_rowMajorSHK25 E expertFn f23.mem hPost25 d row s t hRow h)
  have hStart_exp1 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E expertFn f25.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSharedTail])).trans (hStart25.sharedTail c s d),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpHead])).trans (hStart25.warpHead c s d w),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extWarpRetired])).trans (hStart25.warpRetired c s w)⟩
  have hSH_exp1 : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell (extSendHeadAddr E.numRanks s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _ (by simp [extSendHeadAddr])).trans
      (hPost25.2.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27_1, hRL27_1, hST27_1, hCnt27_1, hHead27_1⟩ :=
    inPlaceExtK27_discharges_generalCombine E k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back1 (applyLocalExpertsExt E expertFn f25.mem) hCnt_exp1 hHead_exp1 hSH_exp1 hRL_exp1 hStart_exp1 run27 comp27
  let G1 := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  obtain ⟨sched28, f28, run28, comp28, _⟩ :=
    generalCombineS4_completes G1 back1 f27.mem hCap hAN27_1 hRL27_1 hST27_1
  have hPost28 := (generalCombineS4_implementsAll G1 back1 f27.mem hAN27_1 hRL27_1 hST27_1).2 sched28 f28 run28 comp28
  have hBS28 : ∀ r t, f28.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = f27.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ :=
    fun r t => genCombineS4_preserves_cell_outside G1 f27.mem run28 r ⟨"barrier_signal"⟩ t (by decide) (by decide) (by decide) (by decide)
  -- Transition: `resetK28GeneralSharedMem` → REAL S4 `k24Int32OptionALaunch`!
  let σ24_G := transportStateUnderMap φInv (resetK28GeneralSharedMem f28.mem)
  have hNR28 : f28.mem.numRanks = E.numRanks := by
    have h1 := (generalCombineS4_preserves_numRanks_and_frame G1 Bool.false Bool.false Bool.false Bool.true f27.mem run28).1
    have h2 := hPost27.1
    have h3 : (applyLocalExpertsExt E expertFn f25.mem).numRanks = f25.mem.numRanks := rfl
    have h4 := hPost25.1
    have h5 := hPost23.1
    have h6 := hPost22.1
    exact h1.trans (h2.trans (h3.trans (h4.trans (h5.trans (h6.trans hNR)))))
  have hNR24_G : σ24_G.numRanks = E.numRanks := by
    simpa [σ24_G, transportStateUnderMap, resetK28GeneralSharedMem] using hNR28
  have hCnt24_G : K24BarrierCounting E.numRanks σ24_G := fun r t hr ht => by
    have hEq : σ24_G.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = f27.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
      simpa [σ24_G, transportStateUnderMap, φInv, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hBS28 r t
    rw [hEq]; exact hCnt27_1 r t hr ht
  have hHead24_G : K24BarrierHeadroom E.numRanks (k + 2) σ24_G := fun r t n hr ht hc => by
    have hEq : σ24_G.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = f27.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := by
      simpa [σ24_G, transportStateUnderMap, φInv, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hBS28 r t
    exact hHead27_1 r t n hr ht (by rwa [← hEq])
  obtain ⟨sched24, f24, run24, comp24, _⟩ :=
    k24Int32OptionA_completes E.numRanks E.numChannels σ24_G hCnt24_G
  have hK24 : K24WrapPostContract E.numChannels E.numRanks σ24_G f24.mem :=
    k24Int32OptionA_inhabits_wrapPostContract E.numRanks E.numChannels E.hChannels σ24_G hCnt24_G hNR24_G run24 comp24
  -- Cached metadata preservation from f25 through K27, K28, resetK28GeneralSharedMem into σ24_G
  have hPresMeta : ∀ (r : Rank) (reg : RegionName) (off : Nat),
      (reg = ⟨"rank_prefix_matrix"⟩ ∨ reg = ⟨"recv_topk_idx"⟩ ∨
       reg = ⟨"recv_topk_weights"⟩ ∨ reg = ⟨"channel_prefix_matrix"⟩ ∨
       reg = ⟨"is_token_in_rank"⟩) →
      f28.mem.cell ⟨.global r, reg, off⟩ = f25.mem.cell ⟨.global r, reg, off⟩ := by
    intro r reg off hp
    have h28 := genCombineS4_preserves_cell_outside G1 f27.mem run28 r reg off
      (by rcases hp with h | h | h | h | h <;> simp [h])
      (by rcases hp with h | h | h | h | h <;> simp [h])
      (by rcases hp with h | h | h | h | h <;> simp [h])
      (by rcases hp with h | h | h | h | h <;> simp [h])
    have h27 := hPost27.2.2.2.2 ⟨.global r, reg, off⟩ (by rcases hp with h | h | h | h | h <;> simp [IsInPlaceK27WrittenRegion, h])
    have hExp := applyLocalExpertsExt_cell_ne_x E expertFn f25.mem ⟨.global r, reg, off⟩ (by rcases hp with h | h | h | h | h <;> simp [h])
    exact h28.trans (h27.trans hExp)
  have hMetaG : CachedExtMetadataG E σ24_G := by
    have hInvU : ∀ p, DeepepUnifiedHLayoutDom E.numRanks E.numChannels p →
        σ24_G.cell (deepepUnifiedAddrMap E.numRanks E.numChannels p) = (resetK28GeneralSharedMem f28.mem).cell p := fun p hp => by
      simp [σ24_G, φInv, transportStateUnderMap, deepepUnifiedAddrMap_leftInv E.numRanks E.numChannels hp]
    refine ⟨fun s d => by
        rw [hInvU (rankPrefixAddr s.val d.val) (by simp [DeepepUnifiedHLayoutDom, rankPrefixAddr, d.isLt])]
        simp only [resetK28GeneralSharedMem, rankPrefixAddr]
        exact (hPresMeta _ _ _ (Or.inl rfl)).trans (hPost25.2.2.2.2.2.2.2.1 s d).2,
      fun ch s d k0 hk0 j => by
        have hEq := hInvU (recvTopkIdxAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k0) j.val)
          (by simp [DeepepUnifiedHLayoutDom, recvTopkIdxAddr])
        simp only [deepepUnifiedAddrMap, recvTopkIdxAddr, resetK28GeneralSharedMem] at hEq
        exact hEq.trans ((hPresMeta _ _ _ (Or.inr (Or.inl rfl))).trans (hPost25.2.2.2.1 ch s d k0 hk0 j)),
      fun ch s d k0 hk0 j => by
        have hEq := hInvU (recvTopkWeightAddr d.val (E.rankOffset s d + E.chStartOffset ch s d + k0) j.val)
          (by simp [DeepepUnifiedHLayoutDom, recvTopkWeightAddr])
        simp only [deepepUnifiedAddrMap, recvTopkWeightAddr, resetK28GeneralSharedMem] at hEq
        exact hEq.trans ((hPresMeta _ _ _ (Or.inr (Or.inr (Or.inl rfl)))).trans (hPost25.2.2.2.2.1 ch s d k0 hk0 j)),
      fun ch s d => by
        rw [hInvU (chPrefixAddr s.val d.val ch.val) (by simp [DeepepUnifiedHLayoutDom, chPrefixAddr, ch.isLt])]
        simp only [resetK28GeneralSharedMem, chPrefixAddr]
        exact (hPresMeta _ _ _ (Or.inr (Or.inr (Or.inr (Or.inl rfl))))).trans (hPost25.2.2.2.2.2.2.2.2.1 ch s d),
      fun s t d => by
        rw [hInvU (isTokenInRankAddr s.val t.val d.val) (by simp [DeepepUnifiedHLayoutDom, isTokenInRankAddr, d.isLt])]
        simp only [resetK28GeneralSharedMem, isTokenInRankAddr]
        exact (hPresMeta _ _ _ (by simp)).trans (hPost25.2.2.2.2.2.2.2.2.2.1 s t d)⟩
  have hMetaG' : CachedExtMetadataG E' σ24_G := cachedExtMetadataG_withPayloadH E newPayload hMetaG
  -- Iteration 2: DIRECT raw `.of .int 0` K26 run (ZERO `ctrlNat` conversion!)
  obtain ⟨_hDRF26, hPostFn26, hComp26, hCnt26, hHead26⟩ :=
    k24WrapPost_runs_rowMajorSHCachedDispatch_rawInt0 E' hMetaG' hK24 hCnt24_G hHead24_G
  obtain ⟨sched26, f26, run26, comp26, drf26⟩ := hComp26
  have hPost26 := hPostFn26 sched26 f26 run26 comp26
  have hBS_exp2 : ∀ r t, r < E'.numRanks → t < E'.numRanks →
      (applyLocalExpertsExt E' expertFn f26.mem).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ =
      (k24RawPullback E.numRanks E.numChannels f24.mem).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ := fun r t hr ht => by
    rw [applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp)]
    exact hPost26.2.2.2.2.2.2.2.2.2.2.2 r t hr ht
  have hCnt_exp2 : K24BarrierCounting E'.numRanks (applyLocalExpertsExt E' expertFn f26.mem) :=
    fun r t hr ht => by rw [hBS_exp2 r t hr ht]; exact hCnt26 r t hr ht
  have hHead_exp2 : K24BarrierHeadroom E'.numRanks (k + 1) (applyLocalExpertsExt E' expertFn f26.mem) :=
    fun r t n hr ht hc => hHead26 r t n hr ht (by rwa [hBS_exp2 r t hr ht] at hc)
  obtain ⟨sched27_2, f27_2, run27_2, comp27_2, _⟩ :=
    inPlaceExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E' expertFn f26.mem) hCnt_exp2
  have hPost27_2 := (inPlaceExtK27_implementsAll E.numRanks E.numChannels E.numTokens E.hChannels
    (applyLocalExpertsExt E' expertFn f26.mem) hCnt_exp2).2 sched27_2 f27_2 run27_2 comp27_2
  let back2 : Fin E'.numRanks → RankTensor E'.numRanks (Fin E'.numTokens × Fin E'.hidden) :=
    fun s' d i => rankExpertContributionExt E' expertFn s' i.1 d (fun h' => newPayload s' i.1 h') i.2
  have hRL_exp2 := applyLocalExpertsExt_discharges_genRowLayoutS4 E' expertFn k28Cap k28Chunk numRedWarps
    hChunk hRedWarps hChunkLeCap hSentinel f26.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_rowMajorSHK25 E' expertFn _ hPost26 d row s t hRow h)
  have hStart26 : GenStartS4 (genCombineParamsOfDispatch E' E'.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)
      (k24RawPullback E.numRanks E.numChannels f24.mem) := by
    refine ⟨fun c s d => ?_, fun c s d w => ?_, fun c s w => ?_⟩
    · have hP := hK24.preserveMeta (extSharedTail c.val s.val d.val) (by simp [extSharedTail])
      simpa [k24RawPullback, transportStateUnderMap, deepepUnifiedAddrMap, extSharedTail,
        σ24_G, φInv, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hP
    · have hP := hK24.preserveMeta (extWarpHead c.val s.val w.val d.val) (by simp [extWarpHead])
      simpa [k24RawPullback, transportStateUnderMap, deepepUnifiedAddrMap, extWarpHead,
        σ24_G, φInv, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hP
    · have hP := hK24.preserveMeta (extWarpRetired c.val s.val w.val) (by simp [extWarpRetired])
      simpa [k24RawPullback, transportStateUnderMap, deepepUnifiedAddrMap, extWarpRetired,
        σ24_G, φInv, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using hP
  have hStart_exp2 : GenStartS4 (genCombineParamsOfDispatch E' E'.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) (applyLocalExpertsExt E' expertFn f26.mem) :=
    ⟨fun c s d => (applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp [extSharedTail])).trans
        ((hPost26.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extSharedTail] at h)).trans (hStart26.sharedTail c s d)),
     fun c s d w => (applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp [extWarpHead])).trans
        ((hPost26.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extWarpHead] at h)).trans (hStart26.warpHead c s d w)),
     fun c s w => (applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp [extWarpRetired])).trans
        ((hPost26.2.2.2.2.2.2.2.2.2.2.1 _ (fun r h => by simp [extWarpRetired] at h)).trans (hStart26.warpRetired c s w))⟩
  have hSH_exp2 : ∀ (s d : Fin E'.numRanks) (t : Fin E'.numTokens),
      (applyLocalExpertsExt E' expertFn f26.mem).cell (extSendHeadAddr E'.numRanks s.val t.val d.val) =
        .of .int (E'.sendHeadVal (E'.tokenChannel t) s t d) :=
    fun s d t => (applyLocalExpertsExt_cell_ne_x E' expertFn f26.mem _ (by simp [extSendHeadAddr])).trans
      (hPost26.2.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27_2, hRL27_2, hST27_2, hCnt27_2, hHead27_2⟩ :=
    inPlaceExtK27_discharges_generalCombine E' k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
      back2 (applyLocalExpertsExt E' expertFn f26.mem) hCnt_exp2 hHead_exp2 hSH_exp2 hRL_exp2 hStart_exp2 run27_2 comp27_2
  let G2 := genCombineParamsOfDispatch E' E'.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  obtain ⟨sched28_2, f28_2, run28_2, comp28_2, _⟩ :=
    generalCombineS4_completes G2 back2 f27_2.mem hCap hAN27_2 hRL27_2 hST27_2
  have hPost28_2 := (generalCombineS4_implementsAll G2 back2 f27_2.mem hAN27_2 hRL27_2 hST27_2).2 sched28_2 f28_2 run28_2 comp28_2
  have hBS28_2 : ∀ r t, f28_2.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = f27_2.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ :=
    fun r t => genCombineS4_preserves_cell_outside G2 f27_2.mem run28_2 r ⟨"barrier_signal"⟩ t (by decide) (by decide) (by decide) (by decide)
  have hR2_eq : E'.toDispatchParams.routing = E.toDispatchParams.routing := withPayloadH_routing_eq' E newPayload
  -- Exact `+4` `barrier_signal` accounting across K23(+1) → K27(+1) → K24(+1) → K27(+1)!
  have hBSPlus4 : ∀ r t n : Nat, r < E.numRanks → t < E.numRanks →
      σ₀.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat n →
      f28_2.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 4) := by
    intro r t n hr ht hn
    have h1 : f23.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 1) :=
      hPost23.2.2.2.2.1 r t n hr ht ((hBS22 r t hr ht).trans hn)
    have h2 : f27.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 2) :=
      hPost27.2.2.2.1 r t (n + 1) hr ht ((hBS_exp1 r t hr ht).trans h1)
    have h2_G : σ24_G.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 2) := by
      simpa [σ24_G, transportStateUnderMap, φInv, deepepUnifiedAddrMapInv, resetK28GeneralSharedMem] using
        (hBS28 r t).trans h2
    have h3 : f24.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 3) :=
      hK24.barrierStep r t (n + 2) hr ht h2_G
    have h3_exp : (applyLocalExpertsExt E' expertFn f26.mem).cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 3) := by
      rw [hBS_exp2 r t hr ht]; simpa [k24RawPullback, transportStateUnderMap, deepepUnifiedAddrMap] using h3
    have h4 : f27_2.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat (n + 4) :=
      hPost27_2.2.2.2.1 r t (n + 3) hr ht h3_exp
    exact (hBS28_2 r t).trans h4
  refine ⟨sched22, f22, sched23, f23, sched25, f25, sched27, f27, sched28, f28,
    sched24, f24, sched26, f26, sched27_2, f27_2, sched28_2, f28_2,
    run22, comp22, run23, comp23, run25, comp25, run27, comp27,
    by rw [hReq]; exact run28, comp28,
    run24, comp24, hK24,
    run26, comp26, drf26, run27_2, comp27_2,
    by rw [hReq]; simpa [G2, hR2_eq] using run28_2, comp28_2,
    fun r t hr ht => by rw [hBS28_2 r t]; exact hCnt27_2 r t hr ht,
    fun r t n hr ht hc => hHead27_2 r t n hr ht (by rwa [hBS28_2 r t] at hc),
    hBSPlus4, ?_⟩
  intro hDiv s t h
  rw [hReq]
  have hComb := hPost28_2.1 (fun s' t' => ReduceOrder.ofList (E'.toDispatchParams.routing.dest s' t').toList)
    (fun s' t' => ReduceOrder.ofList_finset_coversOn _) s t h
  have hSumEq := ReduceOrder.eval_eq_sum_of_coversOn
    (fun d => rankExpertContributionExt E' expertFn s t d (fun h' => newPayload s t h') h)
    (ReduceOrder.ofList_finset_coversOn (E'.toDispatchParams.routing.dest s t))
  have hGoal : combineOfGenS4State G2 f28_2.mem s (t, h) =
      topkExpertEvalExt E' expertFn s t (fun h' => newPayload s t h') h :=
    (hComb.trans hSumEq).trans
      (sum_rankExpertContributionExt_eq_topk_sum E' hDiv expertFn s t (fun h' => newPayload s t h') h)
  simpa [G2, hR2_eq] using hGoal

/-! ### 4.1 Zero-Binder Concrete Witnesses (`N = 2, C = 2`, `barrier_signal: 0 → 1 → 2 → 3 → 4`) -/

private theorem w_h256 : 0 < 256 := by decide
private theorem w_h4 : 0 < 4 := by decide
private theorem w_h4le : 4 ≤ 256 := by decide
private theorem w_h8 : 0 < 8 := by decide
private theorem w_h8le : 8 ≤ 256 := by decide
private theorem w_h2 : 0 < 2 := by decide
private theorem w_hCap : 2 + (2 - 1) ≤ 3 := by decide
private theorem w_hSent6 : 6 ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel := by
  norm_num [VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel]
private theorem w_hBSBound4 : 0 + (1 + 4) < 2 ^ 32 := by norm_num

/-- UNSIGNED. **Zero-binder concrete witness 1 (`N = 2, C = 2` All-Launch 2-Iteration Raw-Int32 Chain):**
all 9 concurrent S4 launches (`K22 → K23(+1) → K25 → inPlaceK27(+1) → K28 → k24Int32OptionALaunch(+1) →
K26 on raw .of .int 0 (ZERO ctrlNat!) → inPlaceK27(+1) → K28`), with `barrier_signal[r, t]` stepping
`0 → 1 → 2 → 3 → 4`! -/
theorem deepep_allLaunch_twoIter_twoRank_concrete_witness :
    let E := concreteExtWitnessParams
    let E' := E.withPayloadH witnessCachedPayload2H
    let φInv := deepepUnifiedAddrMapInv 2 2
    ∃ (sched22 : Schedule) (f22 : Config K22PC)
      (sched23 : Schedule) (f23 : Config MemK23BarPC)
      (sched25 : Schedule) (f25 : Config (MemExtPC 6))
      (sched27 : Schedule) (f27 : Config InPlaceK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC)
      (sched24 : Schedule) (f24 : Config K24Int32PC)
      (sched26 : Schedule) (f26 : Config (MemExtPC 6))
      (sched27_2 : Schedule) (f27_2 : Config InPlaceK27PC)
      (sched28_2 : Schedule) (f28_2 : Config GenCombinePC),
      let G1 := genCombineParamsOfDispatch E (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 w_h2 w_h2 (by decide) w_hSent6
      let G2 := genCombineParamsOfDispatch E' (routingOfK22State E.toDispatchParams f22.mem)
        3 2 2 w_h2 w_h2 (by decide) w_hSent6
      let σ24_G := transportStateUnderMap φInv (resetK28GeneralSharedMem f28.mem)
      let σ26_raw := k24RawPullback 2 2 f24.mem
      Run (k22MultiRankLaunch E.toDispatchParams 256 4 8 w_h256 w_h4 w_h4le w_h8 w_h8le {})
        ((k22MultiRankLaunch E.toDispatchParams 256 4 8 w_h256 w_h4 w_h4le w_h8 w_h8le {}).initial
          (mkGarbageSendHeadState 2)) sched22 f22 ∧ Dist.Complete f22 ∧
      Run (memRoutedExtK23WithBarrierLaunch 2 2 6)
        ((memRoutedExtK23WithBarrierLaunch 2 2 6).initial f22.mem) sched23 f23 ∧ Dist.Complete f23 ∧
      Run (rowMajorSHDispatchLaunch E repairedExtVariant)
        ((rowMajorSHDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Dist.Complete f25 ∧
      Run (inPlaceExtK27Launch 2 2 6)
        ((inPlaceExtK27Launch 2 2 6).initial (applyLocalExpertsExt E (witnessVecExpert2H 4) f25.mem))
        sched27 f27 ∧ Dist.Complete f27 ∧
      Run (generalCombineS4Launch G1) ((generalCombineS4Launch G1).initial f27.mem) sched28 f28 ∧ Dist.Complete f28 ∧
      Run (k24Int32OptionALaunch 2 2) ((k24Int32OptionALaunch 2 2).initial σ24_G) sched24 f24 ∧
        Dist.Complete f24 ∧ K24WrapPostContract 2 2 σ24_G f24.mem ∧
      Run (rowMajorSHCachedDispatchLaunch E' repairedExtVariant)
        ((rowMajorSHCachedDispatchLaunch E' repairedExtVariant).initial σ26_raw) sched26 f26 ∧ Dist.Complete f26 ∧
      Run (inPlaceExtK27Launch 2 2 6)
        ((inPlaceExtK27Launch 2 2 6).initial (applyLocalExpertsExt E' (witnessVecExpert2H 4) f26.mem))
        sched27_2 f27_2 ∧ Dist.Complete f27_2 ∧
      Run (generalCombineS4Launch G2) ((generalCombineS4Launch G2).initial f27_2.mem) sched28_2 f28_2 ∧ Dist.Complete f28_2 ∧
      (∀ r t, r < 2 → t < 2 → f28_2.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, t⟩ = .of .nat 4) := by
  intro E E' φInv
  have hStart0 : GenStartS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
      3 2 2 w_h2 w_h2 (by decide) w_hSent6) (mkGarbageSendHeadState 2) :=
    ⟨fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extSharedTail],
     fun _ _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpHead],
     fun _ _ _ => by simp [mkGarbageSendHeadState, mkNotifyState, extWarpRetired]⟩
  have hCnt0 : K24BarrierCounting 2 (mkGarbageSendHeadState 2) :=
    fun r t _ _ => ⟨0, by simp [mkGarbageSendHeadState, mkNotifyState]⟩
  have hHead0 : K24BarrierHeadroom 2 (1 + 4) (mkGarbageSendHeadState 2) := by
    intro r t n _ _ hc
    simp only [mkGarbageSendHeadState, mkNotifyState] at hc
    have hn : 0 = n := Option.some.inj (by simpa [MemCell.readAs, MemCell.of] using congrArg (fun c => c.readAs .nat) hc)
    subst hn; exact w_hBSBound4
  obtain ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28, s24, f24, s26, f26, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28, r24, c24, hK24, r26, c26, _, r27_2, c27_2, r28_2, c28_2,
    _, _, hBS4, _⟩ :=
    deepep_allLaunch_twoIter_rawInt0_chain_completes E witnessCachedPayload2H
      3 2 2 w_h2 w_h2 w_hCap w_hSent6 (witnessVecExpert2H 4)
      256 4 8 w_h256 w_h4 w_h4le w_h8 w_h8le
      {} dl85CompilerBarrier_satisfiable {} dl85ClearOrdering_satisfiable
      (k := 1) (mkGarbageSendHeadState 2) rfl hCnt0 hHead0 hStart0
  exact ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28, s24, f24, s26, f26, s27_2, f27_2, s28_2, f28_2,
    r22, c22, r23, c23, r25, c25, r27, c27, r28, c28, r24, c24, hK24, r26, c26, r27_2, c27_2, r28_2, c28_2,
    fun r t hr ht => hBS4 r t 0 hr ht (by simp [mkGarbageSendHeadState, mkNotifyState])⟩

/-- UNSIGNED. **Zero-binder concrete witness 2 (All 3 New Negative Controls):**
1. Zero-threshold `.wait (.word p) .ge 0` completes on `.of .nat 0` but hangs on raw `.of .int 0`;
2. Non-`.nat` `barrier_signal[0, 0]` makes `k24Int32OptionALaunch` hang (`¬ Completes`);
3. Non-`.nat` `barrier_signal[0, 0]` makes `memRoutedExtK23WithBarrierLaunch` hang (`¬ Completes`). -/
theorem deepep_k23_k24_k26_rawInt0_controls_witness :
    Completes (waitGeZeroLaunch (chStartOff 0 0 0)) ((mkGarbageSendHeadState 2).putCell (chStartOff 0 0 0) (.of .nat 0)) ∧
    ¬ Completes (waitGeZeroLaunch (chStartOff 0 0 0)) ((mkGarbageSendHeadState 2).putCell (chStartOff 0 0 0) (.of .int 0)) ∧
    ¬ Completes (k24Int32OptionALaunch 2 2) ((mkGarbageSendHeadState 2).putCell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ (.of .int 0)) ∧
    ¬ Completes (memRoutedExtK23WithBarrierLaunch 2 2 6) ((mkGarbageSendHeadState 2).putCell ⟨.global 0, ⟨"barrier_signal"⟩, 0⟩ (.of .int 0)) :=
  ⟨(neg_intZeroSim_waitGeZero_not_completes (chStartOff 0 0 0) rfl (mkGarbageSendHeadState 2)).1,
   (neg_intZeroSim_waitGeZero_not_completes (chStartOff 0 0 0) rfl (mkGarbageSendHeadState 2)).2,
   neg_k24Int32OptionA_nonNatBarrier_not_completes 2 2 w_h2 _ (by simp [DistState.putCell]),
   neg_memRoutedExtK23WithBarrier_nonNatBarrier_not_completes 2 2 6 w_h2 _ (by simp [DistState.putCell])⟩

end VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim

#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memExtRingLaunch_intZeroSim_run_fwd
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memExtRingLaunch_intZeroSim_run_bwd
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.rowMajorSHCachedDispatch_intZeroSim_run_fwd
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.rowMajorSHCachedDispatch_intZeroSim_run_bwd
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24WrapPost_runs_rowMajorSHCachedDispatch_rawInt0
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.neg_intZeroSim_waitGeZero_not_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24Int32OptionA_soundLaunch
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24Int32OptionA_drf
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24Int32OptionA_noFault
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24Int32OptionA_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24Int32OptionA_implementsAll
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24Int32OptionA_inhabits_wrapPostContract
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.neg_k24Int32OptionA_nonNatBarrier_not_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memRoutedExtK23WithBarrier_soundLaunch
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memRoutedExtK23WithBarrier_drf
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memRoutedExtK23WithBarrier_noFault
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memRoutedExtK23WithBarrier_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memRoutedExtK23WithBarrier_implementsAll
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memRoutedExtK23WithBarrier_discharges_of_k22MultiRankPost
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.neg_memRoutedExtK23WithBarrier_nonNatBarrier_not_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.deepep_allLaunch_twoIter_rawInt0_chain_completes
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.deepep_allLaunch_twoIter_twoRank_concrete_witness
#axiomsClean VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.deepep_k23_k24_k26_rawInt0_controls_witness

#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24WrapPost_runs_rowMajorSHCachedDispatch_rawInt0
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.k24Int32OptionA_inhabits_wrapPostContract
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.memRoutedExtK23WithBarrier_discharges_of_k22MultiRankPost
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.deepep_allLaunch_twoIter_rawInt0_chain_completes
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.deepep_allLaunch_twoIter_twoRank_concrete_witness
#print_trust_assumptions VeriTile.Bench.TileScaleDeepEPV1Combine.K23BarrierAndK24K26CtrlNatSim.deepep_k23_k24_k26_rawInt0_controls_witness
