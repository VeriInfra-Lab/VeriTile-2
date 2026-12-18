import bench.tilelang.deepep_v1_combine.Kernels
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.Judgment

/-! # DeepEP v1 intranode K28 Combine Contract (`WORLD_SIZE = 2`, G2(a) + G3 `#636` variant)

Concrete two-rank (`WORLD_SIZE = 2`) distributed S4 launch `twoRankCombineLaunch` (`reach := .global`,
`gridRank := 1`, singleton event groups, zero new `CountingEdge`s, zero new `.atomic .sys` transfer
sites) modeling DeepEP v1 intranode K28 (`combine_main`, `DC:119–352`) in the G2(a) + G3 (`#636`
CTA-scope shared-array) variant:

- **Boundary record (`PostK27Boundary`, fields set by hand; no source reading is checked — not
  evidence for K27):** Records the assumed pre-K28 setup (channel head/tail words start at `0`,
  `twoRankSendHead` rewritten, and specification-level `MoEDispatch ... twoRankRecv`). No proof
  relies on `T.barrier_blocks` exit acquire (E-TS19).
- **Singleton event groups & `SoundLaunch`:** Every step emits exactly one S4 event (`CASGroup h []`),
  `gridRank _ := 1` matches every CTA's 1-element `pid`, and `combineSoundLaunch v` proves
  `SoundLaunch (twoRankCombineLaunch v)` for every `v : CombineVariant`.
- **Concurrent per-peer warp groups across both ranks:**
  - Rank 0: `sender0` (`.group (sendCta 0) 0`), `recvW0_0` (warp 0 coordinator),
    `recvW1_0` (reduction warp 1, token `(0, 0)`), `recvW2_0` (reduction warp 2, token `(0, 1)`).
  - Rank 1: `sender1` (`.group (sendCta 1) 0`), `recvW0_1` (warp 0 coordinator),
    `recvW1_1` (reduction warp 1, tokens `(1, 0)` and `(1, 1)`).
- **1-slot ring reuse & full synchronization chain:**
  - Rank 1 → Rank 0 sends 2 tokens (`3`, then `5`) through Rank 0's **1-slot** `channel_x_buffers`
    ring, exercising cross-rank `sys` tail release/acquire (`DC:218 → DC:253`), intra-CTA `cta`
    shared-tail release/acquire (`DC:255 → DC:284/286`), intra-CTA `cta` `warp_channel_head_idx`
    and `warp_retired` release/acquire (`DC:343–345, 350 → DC:247/261/262`, G3 `#636`, A11), and
    cross-rank `sys` head release/acquire (`DC:265 → DC:175` `T.wait_ge`, G2(a)).
  - Rank 0 → Rank 1 concurrently sends token `(1, 0)` (`2`) through Rank 1's channel and combines
    with local expert outputs (`2 + 6 = 8` and local-only `6`).

## Honesty Note on Kernel-Proved vs Optional Compiled `#guard` Sanity Checks

- `combineSoundLaunch`, `combineExplorable`, `combineReduceSound`, `expectedCombineObs_implies_moeCombine`,
  `twoRankCombine_completes_witness` (a kernel-checked two-rank completing run whose S4 final state
  satisfies `combineOfState f.mem = moeCombine twoRankOrder twoRankBack`), the three single-change
  dropped-wait corrupt-run witnesses (`droppedCtaSharedSync_corrupt_witness`,
  `droppedRoomWait_corrupt_witness`, `droppedTailAcquire_corrupt_witness`), the non-symmetric heap
  fault control (`nonSymmetric_no_complete_runs`), and the two single-change memory-mode `¬ DRF`
  controls (`unrepairedHeadMode_not_drf` for G2(a) `DC:265` relaxed, and
  `unrepairedCtaSharedMode_not_drf` for G3 `#636` plain shared arrays) are **kernel-proved** here.
- Unconditional kernel-checked `DRF`, `¬ Fault`, `Safe`, `ImplementsAll`, `Completes`, and
  `CanCompleteFromEveryPrefix` on the full 7-agent singleton-event launch
  `twoRankCombineLaunch repairedVariant` are proved in `Proofs.lean` (zero `#guard`-conditional
  all-runs claims).
- `Client.lean` additionally runs optional compiled `#guard` sanity checks of `Explore` on the
  single-channel slices (`ringReuseChannelVariant`, `peerRank1ChannelVariant`) and negative controls;
  no theorem depends on those `#guard`s. -/
namespace VeriTile.Bench.TileScaleDeepEPV1Combine.Contract

open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1Combine.Kernels

/-! ## Concrete CTAs, Agents, and Memory Addresses (`WORLD_SIZE = 2`) -/

def sendCta (r : Nat) : Cta := ⟨r, [0]⟩
def recvCta (r : Nat) : Cta := ⟨r, [1]⟩

/-- Rank 0 sender warp (even block, sends Rank 0's row for `(1, 0)` to Rank 1). -/
def sender0 : Agent := .group (sendCta 0) 0
/-- Rank 1 sender warp (even block, sends Rank 1's rows for `(0, 0)` and `(0, 1)` to Rank 0's
1-slot ring buffer). -/
def sender1 : Agent := .group (sendCta 1) 0

/-- Rank 0 receiver warp 0 (odd block, head/tail coordinator). -/
def recvW0_0 : Agent := .group (recvCta 0) 0
/-- Rank 0 receiver warp 1 (odd block, reduction warp for token `(0, 0)`). -/
def recvW1_0 : Agent := .group (recvCta 0) 1
/-- Rank 0 receiver warp 2 (odd block, reduction warp for token `(0, 1)`). -/
def recvW2_0 : Agent := .group (recvCta 0) 2

/-- Rank 1 receiver warp 0 (odd block, head/tail coordinator). -/
def recvW0_1 : Agent := .group (recvCta 1) 0
/-- Rank 1 receiver warp 1 (odd block, reduction warp for tokens `(1, 0)` and `(1, 1)`). -/
def recvW1_1 : Agent := .group (recvCta 1) 1

/-- 1-slot symmetric ring buffer cell `channel_x_buffers` on destination rank `r`. -/
def channelSlot (r : Nat) : Addr := ⟨.global r, "channel_x_buffers", 0⟩
/-- Cross-rank tail index `channel_tail_idx` on destination rank `r`. -/
def channelTail (r : Nat) : Addr := ⟨.global r, "channel_tail_idx", 0⟩
/-- Cross-rank head index `channel_head_idx` on destination rank `r`. -/
def channelHead (r : Nat) : Addr := ⟨.global r, "channel_head_idx", 0⟩

/-- CTA-shared `shared_channel_tail_idx` inside receiver CTA `recvCta r`. -/
def sharedTail (r : Nat) : Addr := ⟨.shared (recvCta r), "shared_channel_tail_idx", 0⟩
/-- CTA-shared `warp_channel_head_idx` inside receiver CTA `recvCta r`. -/
def warpHead (r : Nat) : Addr := ⟨.shared (recvCta r), "warp_channel_head_idx", 0⟩
/-- CTA-shared `warp_retired` counter inside receiver CTA `recvCta r`. -/
def warpRetired (r : Nat) : Addr := ⟨.shared (recvCta r), "warp_retired", 0⟩

/-- Rank-local combined output cell `recv_x[tok]` on rank `r`. -/
def recvOut (r tok : Nat) : Addr := ⟨.global r, "recv_x", tok⟩

/-- Variant knobs toggling the repaired G2(a)+G3 protocol vs its 6 **single-change** negative
controls (3 dropped-wait controls, 1 non-symmetric heap fault control, and 2 memory-mode `¬ DRF`
controls) and per-channel exhaustive exploration slices. -/
structure CombineVariant where
  /-- Single-change **dropped-wait** control: when `false`, drops `recvW0_0`'s waits on
  `warp_retired` and `warp_channel_head_idx` before advancing `channel_head_idx` for token 0
  (`DC:247/261/262`), without changing any other step. (This is a dropped-wait control; the
  unmodified G3 plain memory-mode control is `ctaSharedPlain := true` below.) -/
  ctaSharedSync : Bool := Bool.true
  /-- Single-change **dropped-wait** control: when `false`, drops `sender1`'s `DC:175`
  `wait_ge (channelHead 0) >= 1` room wait on 1-slot ring reuse, without changing any other step.
  (This is a dropped-wait control; the unmodified G2(a) relaxed memory-mode control is
  `headStoreRelaxed := true` below.) -/
  roomWaitSync : Bool := Bool.true
  /-- Single-change **dropped-wait** control for cross-rank `DC:253` `sys` acquire on
  `channel_tail_idx`: when `false`, drops `recvW0_0`'s `wait_ge (channelTail 0) >= 1` on token 0
  without changing any other step. -/
  tailAcquireSync : Bool := Bool.true
  /-- Single-change toggle for symmetric heap visibility (`true` for NVLink-mapped symmetric
  buffers; `false` triggers a symmetric-heap access fault). -/
  symmetric : Bool := Bool.true
  /-- Include Channel `1 → 0` (Rank 1 sender → Rank 0 3-warp receiver CTA, 1-slot ring reuse). -/
  includeRank0 : Bool := Bool.true
  /-- Include Channel `0 → 1` (Rank 0 sender → Rank 1 2-warp receiver CTA). -/
  includeRank1 : Bool := Bool.true
  /-- Single-change memory-mode control for G2(a) (`DC:265`): when `true`, changes ONLY
  `recvW0_0`'s stores to `channelHead 0` (`DC:265`) from `.atomic .sys .release` to
  `.atomic .sys .relaxed`, matching unmodified G2(a) memory mode. -/
  headStoreRelaxed : Bool := Bool.false
  /-- Single-change memory-mode control for G3 (`#636`): when `true`, changes ONLY the G3
  shared-array accesses on `warpHead 0` and `warpRetired 0` (`recvW1_0`/`recvW2_0` stores and
  `recvW0_0` waits) from `.atomic .cta .release` / `.atomic .cta .acquire` to `.plain`, matching
  unmodified G3 memory mode. -/
  ctaSharedPlain : Bool := Bool.false
  deriving DecidableEq, Repr

/-- Full two-rank repaired G2(a) + G3 launch (both channels active, 7 agents). -/
def repairedVariant : CombineVariant := {}
/-- Single-change negative control 1 (dropped-wait): drop `recvW0_0`'s waits on `warp_retired` and
`warp_channel_head_idx` before token-0 head advance. -/
def droppedCtaSharedSyncVariant : CombineVariant := { ctaSharedSync := Bool.false }
/-- Single-change negative control 2 (dropped-wait): drop `sender1`'s `DC:175` room wait on 1-slot
ring reuse. -/
def droppedRoomWaitVariant : CombineVariant := { roomWaitSync := Bool.false }
/-- Single-change negative control 3 (dropped-wait): drop `recvW0_0`'s `DC:253` wait on
`channel_tail_idx`. -/
def droppedTailAcquireVariant : CombineVariant := { tailAcquireSync := Bool.false }
/-- Single-change negative control 4 (heap fault): disable symmetric heap (`symmetric := false`). -/
def nonSymmetricVariant : CombineVariant := { symmetric := Bool.false }
/-- Single-change negative control 5 (G2(a) unmodified memory mode): change ONLY `DC:265`
(`recvW0_0`'s store to `channelHead 0`) from `.atomic .sys .release` to `.atomic .sys .relaxed`. -/
def unrepairedHeadModeVariant : CombineVariant := { headStoreRelaxed := Bool.true }
/-- Single-change negative control 6 (G3 `#636` unmodified memory mode): change ONLY the G3
shared-array accesses on `warpHead 0` and `warpRetired 0` (`recvW1_0`/`recvW2_0` stores and
`recvW0_0` waits) from `.atomic .cta .release` / `.atomic .cta .acquire` to `.plain`. -/
def unrepairedCtaSharedModeVariant : CombineVariant := { ctaSharedPlain := Bool.true }

/-- Per-channel exhaustive exploration slices (each is a cross-rank Rank 0 ↔ Rank 1 launch). -/
def ringReuseChannelVariant : CombineVariant := { includeRank1 := Bool.false }
def peerRank1ChannelVariant : CombineVariant := { includeRank0 := Bool.false }

/-! ## Singleton-Event Agent Programs & Two-Rank S4 Launch -/

abbrev PC := Nat × Option MemCell
/-- Each step emits a single S4 event (required for `SoundLaunch.groups` / `CASGroup h []`). -/
abbrev Step := Option MemCell → Emission

def addNatCell (base : Nat) (v : Option MemCell) : MemCell :=
  .of .nat (base + ((v.bind (·.readAs .nat)).getD 0))

/-- Sender on Rank 1 (`DC:175, 189, 218`): sends token `(0, 0)` (`3`) and reuses Rank 0's 1-slot
ring for token `(0, 1)` (`5`), one singleton event per step. -/
def scriptSender1 (v : CombineVariant) : List Step :=
  if v.includeRank0 then
    [ fun _ => ⟨sender1, .wait (.word (channelHead 0)) .ge 0 (.atomic .sys .acquire), .noValue⟩,
      fun _ => ⟨sender1, .access .store (channelSlot 0) .plain, .store (.of .nat 3)⟩,
      fun _ => ⟨sender1, .access .store (channelTail 0) (.atomic .sys .release), .store (.of .nat 1)⟩ ]
    ++ (if v.roomWaitSync then
          [fun _ => ⟨sender1, .wait (.word (channelHead 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩]
        else [])
    ++ [ fun _ => ⟨sender1, .access .store (channelSlot 0) .plain, .store (.of .nat 5)⟩,
         fun _ => ⟨sender1, .access .store (channelTail 0) (.atomic .sys .release), .store (.of .nat 2)⟩ ]
  else []

/-- Receiver warp 0 on Rank 0 (`DC:247, 253, 255, 261, 262, 265`): coordinates `channel_tail_idx`,
`shared_channel_tail_idx`, `warp_channel_head_idx`, `warp_retired`, and `channel_head_idx`, one
singleton event per step. -/
def scriptRecvW0_0 (v : CombineVariant) : List Step :=
  if v.includeRank0 then
    (if v.tailAcquireSync then
       [fun _ => ⟨recvW0_0, .wait (.word (channelTail 0)) .ge 1 (.atomic .sys .acquire), .noValue⟩]
     else [])
    ++ [fun _ => ⟨recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release), .store (.of .nat 1)⟩]
    ++ (if v.ctaSharedSync then
          [ fun _ => ⟨recvW0_0, .wait (.word (warpRetired 0)) .ge 1
              (if v.ctaSharedPlain then .plain else .atomic .cta .acquire), .noValue⟩,
            fun _ => ⟨recvW0_0, .wait (.word (warpHead 0)) .ge 1
              (if v.ctaSharedPlain then .plain else .atomic .cta .acquire), .noValue⟩ ]
        else [])
    ++ [ fun _ => ⟨recvW0_0, .access .store (channelHead 0)
           (if v.headStoreRelaxed then .atomic .sys .relaxed else .atomic .sys .release),
           .store (.of .nat 1)⟩,
         fun _ => ⟨recvW0_0, .wait (.word (channelTail 0)) .ge 2 (.atomic .sys .acquire), .noValue⟩,
         fun _ => ⟨recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release), .store (.of .nat 2)⟩,
         fun _ => ⟨recvW0_0, .wait (.word (warpRetired 0)) .ge 2
           (if v.ctaSharedPlain then .plain else .atomic .cta .acquire), .noValue⟩,
         fun _ => ⟨recvW0_0, .access .store (channelHead 0)
           (if v.headStoreRelaxed then .atomic .sys .relaxed else .atomic .sys .release),
           .store (.of .nat 2)⟩ ]
  else []

/-- Receiver warp 1 on Rank 0 (`DC:284, 312, 318, 343–345, 350`): reduces token `(0, 0)`
(`local 1 + remote = 4`), then CTA-releases `warp_channel_head_idx` and `warp_retired`. -/
def scriptRecvW1_0 (v : CombineVariant) : List Step :=
  if v.includeRank0 then
    [ fun _ => ⟨recvW1_0, .wait (.word (sharedTail 0)) .ge 1 (.atomic .cta .acquire), .noValue⟩,
      fun _ => ⟨recvW1_0, .access .load (channelSlot 0) .plain, .noValue⟩,
      fun loaded => ⟨recvW1_0, .access .store (recvOut 0 0) .plain, .store (addNatCell 1 loaded)⟩,
      fun _ => ⟨recvW1_0, .access .store (warpHead 0)
        (if v.ctaSharedPlain then .plain else .atomic .cta .release), .store (.of .nat 1)⟩,
      fun _ => ⟨recvW1_0, .access .store (warpRetired 0)
        (if v.ctaSharedPlain then .plain else .atomic .cta .release), .store (.of .nat 1)⟩ ]
  else []

/-- Receiver warp 2 on Rank 0 (`DC:284, 312, 318, 343–345, 350`): reduces token `(0, 1)`
(`remote = 5`), then CTA-releases `warp_channel_head_idx` and `warp_retired`. -/
def scriptRecvW2_0 (v : CombineVariant) : List Step :=
  if v.includeRank0 then
    [ fun _ => ⟨recvW2_0, .wait (.word (sharedTail 0)) .ge 2 (.atomic .cta .acquire), .noValue⟩,
      fun _ => ⟨recvW2_0, .access .load (channelSlot 0) .plain, .noValue⟩,
      fun loaded => ⟨recvW2_0, .access .store (recvOut 0 1) .plain, .store (addNatCell 0 loaded)⟩,
      fun _ => ⟨recvW2_0, .access .store (warpHead 0)
        (if v.ctaSharedPlain then .plain else .atomic .cta .release), .store (.of .nat 2)⟩,
      fun _ => ⟨recvW2_0, .access .store (warpRetired 0)
        (if v.ctaSharedPlain then .plain else .atomic .cta .release), .store (.of .nat 2)⟩ ]
  else []

/-- Sender on Rank 0 (`DC:175, 189, 218`): sends token `(1, 0)` (`2`) to Rank 1's ring buffer. -/
def scriptSender0 (v : CombineVariant) : List Step :=
  if v.includeRank1 then
    [ fun _ => ⟨sender0, .wait (.word (channelHead 1)) .ge 0 (.atomic .sys .acquire), .noValue⟩,
      fun _ => ⟨sender0, .access .store (channelSlot 1) .plain, .store (.of .nat 2)⟩,
      fun _ => ⟨sender0, .access .store (channelTail 1) (.atomic .sys .release), .store (.of .nat 1)⟩ ]
  else []

/-- Receiver warp 0 on Rank 1 (`DC:247, 253, 255, 265`). -/
def scriptRecvW0_1 (v : CombineVariant) : List Step :=
  if v.includeRank1 then
    [ fun _ => ⟨recvW0_1, .wait (.word (channelTail 1)) .ge 1 (.atomic .sys .acquire), .noValue⟩,
      fun _ => ⟨recvW0_1, .access .store (sharedTail 1) (.atomic .cta .release), .store (.of .nat 1)⟩,
      fun _ => ⟨recvW0_1, .wait (.word (warpRetired 1)) .ge 1 (.atomic .cta .acquire), .noValue⟩,
      fun _ => ⟨recvW0_1, .access .store (channelHead 1) (.atomic .sys .release), .store (.of .nat 1)⟩ ]
  else []

/-- Receiver warp 1 on Rank 1 (`DC:284, 312, 318, 343–345, 350`): reduces token `(1, 0)`
(`remote + local 6 = 8`), stores local-only token `(1, 1)` (`6`), and CTA-releases
`warp_channel_head_idx` and `warp_retired`. -/
def scriptRecvW1_1 (v : CombineVariant) : List Step :=
  if v.includeRank1 then
    [ fun _ => ⟨recvW1_1, .wait (.word (sharedTail 1)) .ge 1 (.atomic .cta .acquire), .noValue⟩,
      fun _ => ⟨recvW1_1, .access .load (channelSlot 1) .plain, .noValue⟩,
      fun loaded => ⟨recvW1_1, .access .store (recvOut 1 0) .plain, .store (addNatCell 6 loaded)⟩,
      fun _ => ⟨recvW1_1, .access .store (recvOut 1 1) .plain, .store (.of .nat 6)⟩,
      fun _ => ⟨recvW1_1, .access .store (warpHead 1) (.atomic .cta .release), .store (.of .nat 1)⟩,
      fun _ => ⟨recvW1_1, .access .store (warpRetired 1) (.atomic .cta .release), .store (.of .nat 1)⟩ ]
  else []

def combineScript (v : CombineVariant) (a : Agent) : List Step :=
  if a = sender1 then scriptSender1 v
  else if a = recvW0_0 then scriptRecvW0_0 v
  else if a = recvW1_0 then scriptRecvW1_0 v
  else if a = recvW2_0 then scriptRecvW2_0 v
  else if a = sender0 then scriptSender0 v
  else if a = recvW0_1 then scriptRecvW0_1 v
  else if a = recvW1_1 then scriptRecvW1_1 v
  else []

def combineAgents : List Agent :=
  [sender1, recvW0_0, recvW1_0, recvW2_0, sender0, recvW0_1, recvW1_1]

def combineProgram (v : CombineVariant) (a : Agent) : AgentProgram PC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next pc _ :=
    match (combineScript v a)[pc.1]? with
    | some mk =>
      .emitGroup (mk pc.2) [] fun vs =>
        (pc.1 + 1, match vs with | [some x] => some x | _ => pc.2)
    | none => .finish

def combineWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Concrete two-rank K28 combine S4 launch (`reach := .global`, `gridRank := 1`, singleton
event groups, zero transfers/counting edges). -/
def twoRankCombineLaunch (v : CombineVariant) : Launch PC where
  program := combineProgram v
  start a := if a ∈ combineAgents then some (0, none) else none
  symm _ := v.symmetric
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := combineWrites

def combineExplorable (v : CombineVariant) : Explorable (twoRankCombineLaunch v) where
  agents := combineAgents
  starts a h := by
    by_cases hm : a ∈ combineAgents
    · exact hm
    · simp [twoRankCombineLaunch, hm] at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [twoRankCombineLaunch, combineProgram]

theorem combineReduceSound (v : CombineVariant) : ReduceSound (twoRankCombineLaunch v) where
  canonical _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  localNext _ _ _ _ _ _ := rfl

/-! ## `SoundLaunch` Proof (Kernel-Checked for Every `CombineVariant`) -/

private theorem combineScript_props (v : CombineVariant) (a : Agent) (n : Nat)
    (m : Option MemCell) (mk : Step) (h : (combineScript v a)[n]? = some mk) :
    (mk m).actor = a ∧ (mk m).event.bump? = none ∧ ∀ t, (mk m).event ≠ .initiate t := by
  have hmem : mk ∈ combineScript v a := List.mem_of_getElem? h
  rcases v with ⟨cta, head, tail, sym, r0, r1, headRlx, ctaPl⟩
  unfold combineScript at hmem
  split_ifs at hmem with h1 h2 h3 h4 h5 h6 h7
  · subst h1; unfold scriptSender1 at hmem
    cases r0 <;> cases head <;> simp at hmem <;>
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨rfl, rfl, fun _ hc => by cases hc⟩
  · subst h2; unfold scriptRecvW0_0 at hmem
    cases r0 <;> cases tail <;> cases cta <;>
      simp at hmem <;>
      rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨rfl, rfl, fun _ hc => by cases hc⟩
  · subst h3; unfold scriptRecvW1_0 at hmem
    cases r0 <;> simp at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨rfl, rfl, fun _ hc => by cases hc⟩
  · subst h4; unfold scriptRecvW2_0 at hmem
    cases r0 <;> simp at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨rfl, rfl, fun _ hc => by cases hc⟩
  · subst h5; unfold scriptSender0 at hmem
    cases r1 <;> simp at hmem
    rcases hmem with rfl | rfl | rfl <;>
      exact ⟨rfl, rfl, fun _ hc => by cases hc⟩
  · subst h6; unfold scriptRecvW0_1 at hmem
    cases r1 <;> simp at hmem
    rcases hmem with rfl | rfl | rfl | rfl <;>
      exact ⟨rfl, rfl, fun _ hc => by cases hc⟩
  · subst h7; unfold scriptRecvW1_1 at hmem
    cases r1 <;> simp at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨rfl, rfl, fun _ hc => by cases hc⟩
  · simp at hmem

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private def ConfigInv (s : Config PC) : Prop :=
  (∀ a, (s.pc a).isSome → a ∈ combineAgents) ∧
  (∀ a h t k, s.pc a = some (.waiting h t k) →
    t = [] ∧ h.actor = a ∧ h.event.bump? = none ∧ ∀ tr, h.event ≠ .initiate tr) ∧
  s.pending = [] ∧
  (∀ x ∈ s.history,
    (∀ a, x.program? = some a → x.owner = a ∧ a ∈ combineAgents) ∧
    (∀ actor ev, x.event? = some (actor, ev) → ev.bump? = none))

private theorem configInv_initial (v : CombineVariant) (s : DistState) :
    ConfigInv ((twoRankCombineLaunch v).initial s) := by
  refine ⟨?_, ?_, rfl, ?_⟩
  · intro a ha
    exact (combineExplorable v).within_initial s a ha
  · intro a h t k hpc
    simp only [Launch.initial, twoRankCombineLaunch] at hpc
    split_ifs at hpc <;> simp at hpc
  · intro x hx
    simp [Launch.initial] at hx

private theorem configInv_step (v : CombineVariant) {s s' : Config PC} {c : Choice}
    (hinv : ConfigInv s) (hstep : step (twoRankCombineLaunch v) s c s') :
    ConfigInv s' := by
  obtain ⟨hwithin, hwait, hpend, hhist⟩ := hinv
  cases hstep with
  | @segment a pc seg mem atPC hseg _ _ hrun =>
    have ha : a ∈ combineAgents := hwithin a (by simp [atPC])
    refine ⟨?_, ?_, hpend, ?_⟩
    · intro b hb
      by_cases e : b = a
      · subst e; exact ha
      · exact hwithin b (by simpa [Function.update_of_ne e] using hb)
    · intro b h t k hpc
      by_cases e : b = a
      · subst e
        simp only [Function.update_self, twoRankCombineLaunch, combineProgram] at hpc
        cases hget : (combineScript v b)[pc.1]? with
        | none => simp [hget, Next.cursor] at hpc
        | some mk =>
          simp only [hget, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
          obtain ⟨rfl, rfl, _⟩ := hpc
          exact ⟨rfl, combineScript_props v b pc.1 pc.2 mk hget⟩
      · exact hwait b h t k (by simpa [Function.update_of_ne e] using hpc)
    · intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact hhist x hx
      · simp only [List.mem_singleton] at hx
        subst hx
        refine ⟨fun b hb => ?_, fun _ _ he => by simp [Occurrence.event?] at he⟩
        simp only [Occurrence.program?, Option.some.injEq] at hb
        subst hb
        exact ⟨rfl, ha⟩
  | @fire a h t k _ _ atPC _ hgroup =>
    have ha : a ∈ combineAgents := hwithin a (by simp [atPC])
    obtain ⟨rfl, hact, hnobump, hnoinit⟩ := hwait a h t k atPC
    cases hgroup with
    | cons _ _ _ hfire htail =>
      cases htail
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro b hb
        by_cases e : b = a
        · subst e; exact ha
        · exact hwithin b (by simpa [Function.update_of_ne e] using hb)
      · intro b h' t' k' hpc
        by_cases e : b = a
        · subst e; simp at hpc
        · exact hwait b h' t' k' (by simpa [Function.update_of_ne e] using hpc)
      · cases hfire <;> first | exact hpend | exact absurd rfl (hnoinit _)
      · intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hhist x hx
        · simp only [List.mem_singleton] at hx
          subst hx
          refine ⟨fun b hb => ?_, fun actor ev he => ?_⟩
          · simp only [Occurrence.program?, Option.some.injEq] at hb
            subst hb
            exact ⟨hact, ha⟩
          · simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
            obtain ⟨_, rfl⟩ := he
            exact hnobump
  | deliver outstanding =>
    simp [hpend] at outstanding

private theorem configInv_run (v : CombineVariant) (s : DistState) {sched : Schedule} {f : Config PC}
    (hrun : Run (twoRankCombineLaunch v) ((twoRankCombineLaunch v).initial s) sched f) :
    ConfigInv f := by
  have aux : ∀ {c1 c2 : Config PC} {sc : Schedule},
      ConfigInv c1 → Run (twoRankCombineLaunch v) c1 sc c2 → ConfigInv c2 := by
    intro c1 c2 sc hc hr
    induction hr with
    | nil => exact hc
    | cons st _ ih => exact ih (configInv_step v hc st)
  exact aux (configInv_initial v s) hrun

/-- Kernel-proved `SoundLaunch` for `twoRankCombineLaunch v` across every `CombineVariant`
(singleton event groups, `gridRank := 1`, no thread ownership conflicts, empty barrier roster). -/
theorem combineSoundLaunch (v : CombineVariant) : SoundLaunch (twoRankCombineLaunch v) where
  localNext := (combineReduceSound v).localNext
  footprints := (combineReduceSound v).footprints
  pidLength a c hstart hcta := by
    have ha : a ∈ combineAgents := (combineExplorable v).starts a hstart
    simp only [combineAgents, List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [sender1, recvW0_0, recvW1_0, recvW2_0, sender0, recvW0_1, recvW1_1,
        sendCta, recvCta, Agent.cta?] at hcta <;>
      subst hcta <;> rfl
  groups a pc s h t k hnext := by
    simp only [twoRankCombineLaunch, combineProgram] at hnext
    cases hget : (combineScript v a)[pc.1]? with
    | none => simp [hget] at hnext
    | some mk =>
      simp only [hget, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨Or.inl rfl, ?_⟩
      intro x hx
      simp only [List.mem_singleton] at hx
      subst hx
      rw [(combineScript_props v a pc.1 pc.2 mk hget).1]
      exact agent_within_self a
  nestedPath s sched f hrun x hx y hy a hxa hya := by
    have hhist := (configInv_run v s hrun).2.2.2
    have hox := (hhist x hx).1 a hxa
    have hoy := (hhist y hy).1 a hya
    rw [hox.1, hoy.1]
    exact Or.inl (agent_within_self a)
  uniqueThreadPath s sched f hrun x hx _ _ c g t howner _ a _ hxa _ := by
    have hhist := (configInv_run v s hrun).2.2.2
    obtain ⟨hox, ha⟩ := (hhist x hx).1 a hxa
    rw [hox] at howner
    subst howner
    simp [combineAgents, sender1, recvW0_0, recvW1_0, recvW2_0, sender0, recvW0_1, recvW1_1] at ha
  rosters s sched f hrun pre x post htr c _ := by
    have hhist := (configInv_run v s hrun).2.2.2
    refine ⟨?_, fun _ _ _ _ _ hros => by simp [twoRankCombineLaunch] at hros⟩
    intro b hbump _
    have hxtr : x ∈ f.trace := by rw [htr]; simp
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hxtr
    have hnone := (hhist occ hocc).2 x.1 x.2 hev
    simp [hnone] at hbump

/-! ## Initial State (Post-K27 Precondition) and Observations -/

/-- Post-K27 initial state: channel head/tail words and CTA-shared arrays initialized to `0`;
ring buffer slots and output tensor `recv_x` filled with sentinel `99` so any unsynchronized
early read is directly observable. -/
def initialCombineState : DistState :=
  let cells : List (Addr × Nat) :=
    [(channelHead 0, 0), (channelTail 0, 0), (channelSlot 0, 99),
     (channelHead 1, 0), (channelTail 1, 0), (channelSlot 1, 99),
     (sharedTail 0, 0), (warpHead 0, 0), (warpRetired 0, 0),
     (sharedTail 1, 0), (warpHead 1, 0), (warpRetired 1, 0),
     (recvOut 0 0, 99), (recvOut 0 1, 99), (recvOut 1 0, 99), (recvOut 1 1, 99)]
  cells.foldl (fun s c => s.putCell c.1 (.of .nat c.2)) (DistState.single default)

/-- Hand-populated `PostK27Boundary 2 2` boundary record (fields set by hand; no source reading
is checked; NOT evidence for K27). Note that `dispatchOutputsVisible` is a statement about the
specification tensor (`MoEDispatch twoRankRouting twoRankRows twoRankTokens twoRankRecv`), not
about S4 memory. -/
def initialPostK27Boundary : PostK27Boundary 2 2 where
  channelIndicesZeroed :=
    (initialCombineState.cell (channelHead 0)).readAs .nat = some 0 ∧
    (initialCombineState.cell (channelTail 0)).readAs .nat = some 0 ∧
    (initialCombineState.cell (channelHead 1)).readAs .nat = some 0 ∧
    (initialCombineState.cell (channelTail 1)).readAs .nat = some 0
  sendHeadRewritten := twoRankSendHead 0 1 0 = -2 ∧ twoRankSendHead 1 1 0 = -2
  dispatchOutputsVisible := MoEDispatch twoRankRouting twoRankRows twoRankTokens twoRankRecv

/-- Checks the three hand-populated fields of the `initialPostK27Boundary` boundary record (not
evidence for K27; `dispatchOutputsVisible` is about the specification tensor `twoRankRecv`, not
S4 memory). -/
theorem initialCombineState_satisfies_postK27Boundary :
    initialPostK27Boundary.channelIndicesZeroed ∧
    initialPostK27Boundary.sendHeadRewritten ∧
    initialPostK27Boundary.dispatchOutputsVisible :=
  ⟨by dsimp [initialPostK27Boundary]; decide, ⟨rfl, rfl⟩, twoRank_moeDispatch⟩

def combineObs : List (String × Addr) :=
  [("out0_0", recvOut 0 0), ("out0_1", recvOut 0 1),
   ("out1_0", recvOut 1 0), ("out1_1", recvOut 1 1),
   ("head0", channelHead 0), ("tail0", channelTail 0),
   ("head1", channelHead 1), ("tail1", channelTail 1)]

def expectedCombineObs : Observation :=
  [("out0_0", some 4), ("out0_1", some 5),
   ("out1_0", some 8), ("out1_1", some 6),
   ("head0", some 2), ("tail0", some 2),
   ("head1", some 1), ("tail1", some 1)]

/-- Read the real-valued combined output tensor `recv_x` out of an S4 `DistState`. -/
noncomputable def combineOfState (s : DistState) : RankTensor 2 (Fin 2 × Unit) :=
  fun r idx => (((s.cell (recvOut r.val idx.1.val)).readAs .nat).getD 0 : ℝ)

/-- If a final S4 configuration `f` matches `expectedCombineObs`, then its physical `recv_x`
cells (`combineOfState f.mem`) equal the signed specification tensor
`moeCombine twoRankOrder twoRankBack` (and hence match `moeCombine_of_moeDispatch`). -/
theorem expectedCombineObs_implies_moeCombine (f : Config PC)
    (hObs : observe combineObs f = expectedCombineObs) :
    combineOfState f.mem = moeCombine twoRankOrder twoRankBack := by
  simp only [observe, combineObs, expectedCombineObs, List.map, List.cons.injEq,
    Prod.mk.injEq, true_and, and_true] at hObs
  rcases hObs with ⟨h00, h01, h10, h11, _⟩
  funext s ⟨t, ⟨⟩⟩
  rw [twoRankCombine_roundtrip_moeCombine_of_moeDispatch.2 s t]
  fin_cases s <;> fin_cases t <;>
    simp [combineOfState, twoRankExpectedCombineNat, h00, h01, h10, h11]

def expectedRingReuseChannelObs : Observation :=
  [("out0_0", some 4), ("out0_1", some 5),
   ("out1_0", some 99), ("out1_1", some 99),
   ("head0", some 2), ("tail0", some 2),
   ("head1", some 0), ("tail1", some 0)]

def expectedPeerRank1ChannelObs : Observation :=
  [("out0_0", some 99), ("out0_1", some 99),
   ("out1_0", some 8), ("out1_1", some 6),
   ("head0", some 0), ("tail0", some 0),
   ("head1", some 1), ("tail1", some 1)]

/-- Exhaustive exploration report (fuel `100` exceeds the maximum 83 moves across all 7 agents). -/
def combineReport (v : CombineVariant) (reduce := Bool.true) : Report :=
  explore (combineExplorable v) initialCombineState combineObs 100 reduce

/-! ## Deterministic Schedule Replay for Kernel-Checked Witnesses -/

def replaySchedule (v : CombineVariant) : List Agent → Config PC → Option (Config PC)
  | [], s => some s
  | a :: as, s =>
    match (combineExplorable v).move s a with
    | some s' => replaySchedule v as s'
    | none => none

theorem replaySchedule_sound (v : CombineVariant) (as : List Agent) {s f : Config PC}
    (h : replaySchedule v as s = some f) :
    Run (twoRankCombineLaunch v) s (as.map .agent) f := by
  induction as generalizing s with
  | nil =>
    simp [replaySchedule] at h
    subst h
    exact .nil _
  | cons a as ih =>
    simp only [replaySchedule] at h
    cases hm : (combineExplorable v).move s a with
    | none => simp [hm] at h
    | some s' =>
      simp only [hm] at h
      exact .cons ((combineExplorable v).move_sound hm) (ih h)

theorem within_of_run {P : Type} {l : Launch P} (X : Explorable l)
    {s f : Config P} {cs : Schedule} (hw : X.Within s) (hrun : Run l s cs f) :
    X.Within f := by
  induction hrun with
  | nil => exact hw
  | cons mv _ ih => exact ih (X.within_step hw mv)

/-- Check whether replaying `as` from the post-K27 initial state reaches a `Complete` final
state with observation `target`. -/
def replayReachesObs (v : CombineVariant) (as : List Agent) (target : Observation) : Bool :=
  match replaySchedule v as ((twoRankCombineLaunch v).initial initialCombineState) with
  | some f => (combineExplorable v).done f && decide (observe combineObs f = target)
  | none => Bool.false

theorem replayReachesObs_sound (v : CombineVariant) (as : List Agent) (target : Observation)
    (h : replayReachesObs v as target = Bool.true) :
    ∃ f,
      Run (twoRankCombineLaunch v)
        ((twoRankCombineLaunch v).initial initialCombineState) (as.map .agent) f ∧
      Complete f ∧
      observe combineObs f = target := by
  unfold replayReachesObs at h
  cases hr : replaySchedule v as ((twoRankCombineLaunch v).initial initialCombineState) with
  | none => simp [hr] at h
  | some f =>
    simp only [hr, Bool.and_eq_true, decide_eq_true_eq] at h
    have hrun := replaySchedule_sound v as hr
    have hw := within_of_run (combineExplorable v)
      ((combineExplorable v).within_initial initialCombineState) hrun
    exact ⟨f, hrun, ((combineExplorable v).done_iff hw).mp h.1, h.2⟩

private def doN (a : Agent) (n : Nat) : List Agent := List.replicate (2 * n) a

private def rank1ChannelSchedule : List Agent :=
  doN sender0 3 ++ [sender0] ++
  doN recvW0_1 2 ++
  doN recvW1_1 6 ++ [recvW1_1] ++
  doN recvW0_1 2 ++ [recvW0_1]

/-- Completing schedule for the repaired G2(a) + G3 full two-rank launch (83 singleton-event moves). -/
def repairedCompleteSchedule : List Agent :=
  doN sender1 3 ++
  doN recvW0_0 2 ++
  doN recvW1_0 5 ++ [recvW1_0] ++
  doN recvW0_0 3 ++
  doN sender1 3 ++ [sender1] ++
  doN recvW0_0 2 ++
  doN recvW2_0 5 ++ [recvW2_0] ++
  doN recvW0_0 2 ++ [recvW0_0] ++
  rank1ChannelSchedule

/-- Corrupt schedule for single-change dropped-wait control `droppedCtaSharedSyncVariant`:
dropping `recvW0_0`'s waits on `warp_retired` and `warp_channel_head_idx` lets warp 0 advance
`channel_head_idx` before reduction warp 1 reads token 0, letting Rank 1's sender overwrite slot 0
with `5`, producing `out0_0 = 6 ≠ 4`. -/
def droppedCtaSharedSyncSchedule : List Agent :=
  doN sender1 3 ++
  doN recvW0_0 2 ++
  doN recvW0_0 1 ++
  doN sender1 3 ++ [sender1] ++
  doN recvW1_0 5 ++ [recvW1_0] ++
  doN recvW0_0 2 ++
  doN recvW2_0 5 ++ [recvW2_0] ++
  doN recvW0_0 2 ++ [recvW0_0] ++
  rank1ChannelSchedule

/-- Corrupt schedule for single-change dropped-wait control `droppedRoomWaitVariant`: dropping
`sender1`'s `DC:175` room wait on 1-slot ring reuse lets Rank 1's sender immediately overwrite
slot 0 with `5` before Rank 0 reads token 0, producing `out0_0 = 6 ≠ 4`. -/
def droppedRoomWaitSchedule : List Agent :=
  doN sender1 5 ++ [sender1] ++
  doN recvW0_0 2 ++
  doN recvW1_0 5 ++ [recvW1_0] ++
  doN recvW0_0 5 ++
  doN recvW2_0 5 ++ [recvW2_0] ++
  doN recvW0_0 2 ++ [recvW0_0] ++
  rank1ChannelSchedule

/-- Corrupt schedule for single-change dropped-wait control `droppedTailAcquireVariant`: dropping
`recvW0_0`'s `DC:253` wait on `channel_tail_idx` lets Rank 0 read stale sentinel `99` before Rank 1
writes slot 0, producing `out0_0 = 100 ≠ 4`. -/
def droppedTailAcquireSchedule : List Agent :=
  doN recvW0_0 1 ++
  doN recvW1_0 5 ++ [recvW1_0] ++
  doN sender1 3 ++
  doN recvW0_0 3 ++
  doN sender1 3 ++ [sender1] ++
  doN recvW0_0 2 ++
  doN recvW2_0 5 ++ [recvW2_0] ++
  doN recvW0_0 2 ++ [recvW0_0] ++
  rank1ChannelSchedule

def corruptOverwriteObs : Observation :=
  [("out0_0", some 6), ("out0_1", some 5),
   ("out1_0", some 8), ("out1_1", some 6),
   ("head0", some 2), ("tail0", some 2),
   ("head1", some 1), ("tail1", some 1)]

def corruptStaleSentinelObs : Observation :=
  [("out0_0", some 100), ("out0_1", some 5),
   ("out1_0", some 8), ("out1_1", some 6),
   ("head0", some 2), ("tail0", some 2),
   ("head1", some 1), ("tail1", some 1)]

/-! ## Headline Theorems: Completing Witness and 6 Single-Change Negative Controls -/

/-- Kernel-checked two-rank completing run witness for `twoRankCombineLaunch repairedVariant`:
reaches a `Complete` final state whose `combineObs` matches `expectedCombineObs` and whose
physical S4 output cells satisfy `combineOfState f.mem = moeCombine twoRankOrder twoRankBack`. -/
theorem twoRankCombine_completes_witness :
    ∃ cs f,
      Run (twoRankCombineLaunch repairedVariant)
        ((twoRankCombineLaunch repairedVariant).initial initialCombineState) cs f ∧
      Complete f ∧
      observe combineObs f = expectedCombineObs ∧
      combineOfState f.mem = moeCombine twoRankOrder twoRankBack := by
  have hcheck : replayReachesObs repairedVariant repairedCompleteSchedule expectedCombineObs = Bool.true := by
    decide +kernel
  obtain ⟨f, hrun, hfin, hobs⟩ :=
    replayReachesObs_sound repairedVariant repairedCompleteSchedule expectedCombineObs hcheck
  exact ⟨repairedCompleteSchedule.map .agent, f, hrun, hfin, hobs,
    expectedCombineObs_implies_moeCombine f hobs⟩

/-- Single-change negative control 1 (dropped-wait): dropping `recvW0_0`'s waits on `warp_retired`
and `warp_channel_head_idx` yields a kernel-checked complete run on the full two-rank launch where
premature head advance lets Rank 1's sender overwrite slot 0 before Rank 0 reduction warp 1 reads
token 0 (`out0_0 = 6 ≠ 4`). (For the unmodified G3 plain memory-mode control, see
`unrepairedCtaSharedMode_not_drf`.) -/
theorem droppedCtaSharedSync_corrupt_witness :
    ∃ cs f,
      Run (twoRankCombineLaunch droppedCtaSharedSyncVariant)
        ((twoRankCombineLaunch droppedCtaSharedSyncVariant).initial initialCombineState) cs f ∧
      Complete f ∧
      observe combineObs f = corruptOverwriteObs ∧
      observe combineObs f ≠ expectedCombineObs := by
  have hcheck : replayReachesObs droppedCtaSharedSyncVariant
      droppedCtaSharedSyncSchedule corruptOverwriteObs = Bool.true := by
    decide +kernel
  obtain ⟨f, hrun, hfin, hobs⟩ := replayReachesObs_sound droppedCtaSharedSyncVariant
    droppedCtaSharedSyncSchedule corruptOverwriteObs hcheck
  exact ⟨droppedCtaSharedSyncSchedule.map .agent, f, hrun, hfin, hobs, by
    rw [hobs]; decide⟩

/-- Single-change negative control 2 (dropped-wait): dropping `sender1`'s `DC:175` room wait on
1-slot ring reuse yields a kernel-checked complete run on the full two-rank launch where Rank 1's
sender overwrites slot 0 with token 1 before Rank 0 consumes token 0 (`out0_0 = 6 ≠ 4`). (For the
unmodified G2(a) relaxed memory-mode control, see `unrepairedHeadMode_not_drf`.) -/
theorem droppedRoomWait_corrupt_witness :
    ∃ cs f,
      Run (twoRankCombineLaunch droppedRoomWaitVariant)
        ((twoRankCombineLaunch droppedRoomWaitVariant).initial initialCombineState) cs f ∧
      Complete f ∧
      observe combineObs f = corruptOverwriteObs ∧
      observe combineObs f ≠ expectedCombineObs := by
  have hcheck : replayReachesObs droppedRoomWaitVariant
      droppedRoomWaitSchedule corruptOverwriteObs = Bool.true := by
    decide +kernel
  obtain ⟨f, hrun, hfin, hobs⟩ := replayReachesObs_sound droppedRoomWaitVariant
    droppedRoomWaitSchedule corruptOverwriteObs hcheck
  exact ⟨droppedRoomWaitSchedule.map .agent, f, hrun, hfin, hobs, by
    rw [hobs]; decide⟩

/-- Single-change negative control 3 (dropped-wait): dropping `recvW0_0`'s `DC:253` wait on
`channel_tail_idx` yields a kernel-checked complete run on the full two-rank launch where Rank 0
reads stale sentinel `99` before Rank 1 writes slot 0 (`out0_0 = 100 ≠ 4`). -/
theorem droppedTailAcquire_corrupt_witness :
    ∃ cs f,
      Run (twoRankCombineLaunch droppedTailAcquireVariant)
        ((twoRankCombineLaunch droppedTailAcquireVariant).initial initialCombineState) cs f ∧
      Complete f ∧
      observe combineObs f = corruptStaleSentinelObs ∧
      observe combineObs f ≠ expectedCombineObs := by
  have hcheck : replayReachesObs droppedTailAcquireVariant
      droppedTailAcquireSchedule corruptStaleSentinelObs = Bool.true := by
    decide +kernel
  obtain ⟨f, hrun, hfin, hobs⟩ := replayReachesObs_sound droppedTailAcquireVariant
    droppedTailAcquireSchedule corruptStaleSentinelObs hcheck
  exact ⟨droppedTailAcquireSchedule.map .agent, f, hrun, hfin, hobs, by
    rw [hobs]; decide⟩

/-- Single-change negative control 4 (non-symmetric heap fault, `symmetric := false`):
kernel-checked exhaustive exploration on the full two-rank launch proves **zero complete runs**
(`finals = []`, `deadlocks ≠ []`) because cross-rank symmetric accesses fault. -/
theorem nonSymmetric_no_complete_runs :
    (combineReport nonSymmetricVariant Bool.true).truncated = Bool.false ∧
    (combineReport nonSymmetricVariant Bool.true).finals = [] ∧
    (combineReport nonSymmetricVariant Bool.true).deadlocks.isEmpty = Bool.false ∧
    ∀ cs f,
      Run (twoRankCombineLaunch nonSymmetricVariant)
        ((twoRankCombineLaunch nonSymmetricVariant).initial initialCombineState) cs f →
      ¬ Complete f := by
  have hTrunc : (combineReport nonSymmetricVariant Bool.true).truncated = Bool.false := by decide +kernel
  have hFinals : (combineReport nonSymmetricVariant Bool.true).finals = [] := by decide +kernel
  have hDead : (combineReport nonSymmetricVariant Bool.true).deadlocks.isEmpty = Bool.false := by decide +kernel
  refine ⟨hTrunc, hFinals, hDead, ?_⟩
  intro cs f hRun hFin
  have hMem := explore_reduce_complete (combineReduceSound nonSymmetricVariant)
    (combineExplorable nonSymmetricVariant) hTrunc hRun hFin
  simp only [combineReport] at hFinals
  rw [hFinals] at hMem
  cases hMem

/-! ## Single-Change Memory-Mode Negative Controls (`¬ DRF` for Unmodified G2(a) and G3) -/

private def modeNoRelease : Mode → Bool
  | .plain => Bool.true
  | .atomic _ o => !o.releases
  | .shmem o => !o.releases

private def modeCtaOnly : Mode → Bool
  | .atomic .cta _ => Bool.true
  | _ => Bool.false

private theorem not_modePairs_of_noRelease {reach : ShmemReach} {p : Addr} {a b : Agent}
    {m m' : Mode} (hm : modeNoRelease m = Bool.true) : ¬ Mode.Pairs reach p a b m m' := by
  cases m with
  | plain => cases m' <;> simp [Mode.Pairs]
  | atomic sc o =>
    cases m' <;> simp [Mode.Pairs]
    intro hRel; simp [modeNoRelease, hRel] at hm
  | shmem o =>
    cases m' <;> simp [Mode.Pairs]
    intro hRel; simp [modeNoRelease, hRel] at hm

private theorem cta_eq_of_modePairs_ctaOnly {reach : ShmemReach} {p : Addr} {a b : Agent}
    {m m' : Mode} (hm : modeCtaOnly m = Bool.true) (hp : Mode.Pairs reach p a b m m') :
    a.cta? = b.cta? := by
  cases m with
  | plain => simp [modeCtaOnly] at hm
  | shmem _ => simp [modeCtaOnly] at hm
  | atomic sc o =>
    cases sc with
    | cta =>
      cases m' with
      | plain => simp [Mode.Pairs] at hp
      | shmem _ => simp [Mode.Pairs] at hp
      | atomic sc' o' => exact hp.2.2.1.2
    | gpu => simp [modeCtaOnly] at hm
    | sys => simp [modeCtaOnly] at hm

private theorem no_hb_out_of_pred {l : Launch PC} {h : History} {p : Addr}
    (P : Agent → Prop)
    (hActor : ∀ y ∈ h, ∀ eb, y.event? = some eb → y.program? = some eb.1)
    (hClosed : ∀ x ∈ h, ∀ a, x.program? = some a → P a →
      (∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ t, ea.2 ≠ .initiate t) ∧
        (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
          ea.2.releaseOf? = some (c, m) → Mode.Pairs l.reach p ea.1 eb.1 m m' → P eb.1)) ∧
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
      rw [hu] at hAt
      have hBump := (hcl.1 _ hAt).2.1
      simp [Event.bump?] at hBump
    · exact absurd rfl ((hcl.1 _ hInit).2.2.1 t)
    · obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
      have hPb := (hcl.1 ea hEv).2.2.2 _ m1 m2 eb hr1 hPairs
      exact ⟨eb.1, hActor xv (List.mem_of_getElem? hv) eb hEvY, hPb⟩
    · rcases hCount with ⟨_, _, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hu] at hAt
      have := (hcl.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, t, st, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca t st)
    · rcases hQuiet with ⟨ca, t, st, _, _, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca t st)
  induction hHB generalizing xj with
  | single d => exact step_closed hi hpi hPa hj d
  | tail _ d ih =>
    have ⟨xm, _, hm, _, _, _⟩ := d
    obtain ⟨am, hpm, hPam⟩ := ih hm
    exact step_closed hm hpm hPam hj d

/-- 30-move normal in-order prefix on Channel `1 → 0` through `sender1`'s slot-reuse store of `5`
to `channelSlot 0`, used by both memory-mode `¬ DRF` controls. -/
private def racePrefixSchedule : List Agent :=
  doN sender1 3 ++
  doN recvW0_0 2 ++
  doN recvW1_0 5 ++
  doN recvW0_0 3 ++
  doN sender1 2

private def isIssuedLoadPlain (a : Agent) (p : Addr) : Option Occurrence → Bool
  | some (.issued a' ⟨b, .access .load p' .plain, .noValue⟩) =>
    decide (a' = a) && decide (b = a) && decide (p' = p)
  | _ => Bool.false

private def isIssuedStorePlainNat (a : Agent) (p : Addr) (n : Nat) : Option Occurrence → Bool
  | some (.issued a' ⟨b, .access .store p' .plain, .store val⟩) =>
    decide (a' = a) && decide (b = a) && decide (p' = p) && decide (val.readAs .nat = some n)
  | _ => Bool.false

private def occActorOk : Occurrence → Bool
  | .segment _ _ _ => Bool.true
  | .issued a e => decide (e.actor = a)
  | .delivered _ _ _ => Bool.false

private def eventReleaseOk (allowCta : Bool) (e : Event) : Bool :=
  match e.releaseOf? with
  | none => Bool.true
  | some (_, m) => modeNoRelease m || (allowCta && modeCtaOnly m)

private def occClosedOk (inSet : Agent → Bool) (allowCta : Bool) : Occurrence → Bool
  | .segment _ _ _ => Bool.true
  | .issued a e =>
    if inSet a then
      decide (e.actor = a) && e.event.bump?.isNone &&
      (match e.event with | .initiate _ => Bool.false | _ => Bool.true) &&
      eventReleaseOk allowCta e.event
    else Bool.true
  | .delivered _ _ _ => Bool.false

private def unrepairedHeadModeCheck : Bool :=
  match replaySchedule unrepairedHeadModeVariant racePrefixSchedule
      ((twoRankCombineLaunch unrepairedHeadModeVariant).initial initialCombineState) with
  | some f =>
    isIssuedLoadPlain recvW1_0 (channelSlot 0) f.history[13]? &&
    isIssuedStorePlainNat sender1 (channelSlot 0) 5 f.history[29]? &&
    f.history.all occActorOk &&
    f.history.all (occClosedOk (fun a => decide (a.cta? = some (recvCta 0))) Bool.true)
  | none => Bool.false

private theorem unrepairedHeadModeCheck_true : unrepairedHeadModeCheck = Bool.true := by
  decide +kernel

private def unrepairedCtaSharedModeCheck : Bool :=
  match replaySchedule unrepairedCtaSharedModeVariant racePrefixSchedule
      ((twoRankCombineLaunch unrepairedCtaSharedModeVariant).initial initialCombineState) with
  | some f =>
    isIssuedLoadPlain recvW1_0 (channelSlot 0) f.history[13]? &&
    isIssuedStorePlainNat sender1 (channelSlot 0) 5 f.history[29]? &&
    f.history.all occActorOk &&
    f.history.all (occClosedOk (fun a => decide (a = recvW1_0)) Bool.false)
  | none => Bool.false

private theorem unrepairedCtaSharedModeCheck_true : unrepairedCtaSharedModeCheck = Bool.true := by
  decide +kernel

/-- Single-change negative control 5 (G2(a) unmodified memory mode: `headStoreRelaxed := true`,
changing ONLY `DC:265` `recvW0_0` store to `channelHead 0` from `.atomic .sys .release` to
`.atomic .sys .relaxed`): kernel-proved `¬ DRF` on the full 7-agent launch, exhibiting a concrete
cross-rank `DataRace` on `channelSlot 0` between `recvW1_0`'s plain load and `sender1`'s plain
slot-reuse store of `5` because no `HB` edge leaves `recvCta 0`. -/
theorem unrepairedHeadMode_not_drf :
    ¬ DRF (twoRankCombineLaunch unrepairedHeadModeVariant) initialCombineState := by
  intro hDRF
  have hc := unrepairedHeadModeCheck_true
  unfold unrepairedHeadModeCheck at hc
  cases hRep : replaySchedule unrepairedHeadModeVariant racePrefixSchedule
      ((twoRankCombineLaunch unrepairedHeadModeVariant).initial initialCombineState) with
  | none => simp [hRep] at hc
  | some f =>
    simp only [hRep, Bool.and_eq_true, List.all_eq_true] at hc
    obtain ⟨⟨⟨h13B, h29B⟩, hActAll⟩, hClsAll⟩ := hc
    have hRun := replaySchedule_sound unrepairedHeadModeVariant racePrefixSchedule hRep
    cases h13 : f.history[13]? with
    | none => simp [h13, isIssuedLoadPlain] at h13B
    | some x13 =>
      cases x13 with
      | segment _ _ _ | delivered _ _ _ => simp [h13, isIssuedLoadPlain] at h13B
      | issued a13 e13 =>
        rcases e13 with ⟨b13, ev13, d13⟩
        cases ev13 <;> simp [h13, isIssuedLoadPlain] at h13B
        rename_i ak13 p13 m13
        cases ak13 <;> cases m13 <;> cases d13 <;> simp at h13B
        rcases h13B with ⟨⟨rfl, rfl⟩, rfl⟩
        cases h29 : f.history[29]? with
        | none => simp [h29, isIssuedStorePlainNat] at h29B
        | some x29 =>
          cases x29 with
          | segment _ _ _ | delivered _ _ _ => simp [h29, isIssuedStorePlainNat] at h29B
          | issued a29 e29 =>
            rcases e29 with ⟨b29, ev29, d29⟩
            cases ev29 <;> simp [h29, isIssuedStorePlainNat] at h29B
            rename_i ak29 p29 m29
            cases ak29 <;> cases m29 <;> cases d29 <;> simp at h29B
            rcases h29B with ⟨⟨⟨rfl, rfl⟩, rfl⟩, _⟩
            apply hDRF _ f hRun
            refine ⟨13, 29, _, _, channelSlot 0, .load, .store, .plain, .plain,
              by omega, h13, h29,
              by simp [Occurrence.access, Event.accesses],
              by simp [Occurrence.access, Event.accesses],
              Or.inr rfl, ?_, ?_⟩
            · rintro ⟨_, _, _, _, h, _⟩
            · intro hHB
              have hActor : ∀ y ∈ f.history, ∀ eb, y.event? = some eb → y.program? = some eb.1 := by
                intro y hy eb hev
                have ha := hActAll y hy
                cases y with
                | segment => simp [Occurrence.event?] at hev
                | delivered => simp [occActorOk] at ha
                | issued a e =>
                  simp only [occActorOk, decide_eq_true_eq] at ha
                  simp only [Occurrence.event?, Option.some.injEq] at hev
                  subst hev
                  simp [Occurrence.program?, ha]
              have hClosed : ∀ x ∈ f.history, ∀ a, x.program? = some a → a.cta? = some (recvCta 0) →
                  (∀ ea, x.event? = some ea →
                    ea.1 = a ∧ ea.2.bump? = none ∧ (∀ t, ea.2 ≠ .initiate t) ∧
                    (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
                      ea.2.releaseOf? = some (c, m) →
                      Mode.Pairs (twoRankCombineLaunch unrepairedHeadModeVariant).reach (channelSlot 0)
                        ea.1 eb.1 m m' → eb.1.cta? = some (recvCta 0))) ∧
                  (∀ b t st, x ≠ .delivered b t st) := by
                intro x hx a hpx hcta
                have hb := hClsAll x hx
                cases x with
                | segment =>
                  exact ⟨fun _ he => (by cases he), fun _ _ _ h => (by cases h)⟩
                | delivered => simp [occClosedOk] at hb
                | issued a' e =>
                  simp only [Occurrence.program?, Option.some.injEq] at hpx
                  subst hpx
                  simp only [occClosedOk, hcta, decide_true, ↓reduceIte, Bool.and_eq_true,
                    decide_eq_true_eq, Option.isNone_iff_eq_none] at hb
                  obtain ⟨⟨⟨heact, hnobump⟩, hnoinit⟩, hrelok⟩ := hb
                  refine ⟨fun ea hea => ?_, fun _ _ _ h => by cases h⟩
                  simp only [Occurrence.event?, Option.some.injEq] at hea
                  subst hea
                  refine ⟨heact, hnobump, fun t ht => ?_, fun c m m' eb hrel hpairs => ?_⟩
                  · dsimp only at ht; rw [ht] at hnoinit; cases hnoinit
                  · simp only [eventReleaseOk, hrel, Bool.true_and, Bool.or_eq_true] at hrelok
                    rcases hrelok with hnr | hctaOnly
                    · exact absurd hpairs (not_modePairs_of_noRelease hnr)
                    · have heq := cta_eq_of_modePairs_ctaOnly hctaOnly hpairs
                      rw [← heq, heact]; exact hcta
              obtain ⟨b, hpb, hctaB⟩ := no_hb_out_of_pred (fun a => a.cta? = some (recvCta 0))
                hActor hClosed h13 rfl (by simp [recvW1_0, Agent.cta?]) h29 hHB
              simp only [Occurrence.program?, Option.some.injEq] at hpb
              subst hpb
              simp [sender1, sendCta, recvCta, Agent.cta?] at hctaB

/-- Single-change negative control 6 (G3 `#636` unmodified memory mode: `ctaSharedPlain := true`,
changing ONLY the G3 shared-array accesses on `warpHead 0` and `warpRetired 0` from CTA
release/acquire to `.plain`): kernel-proved `¬ DRF` on the full 7-agent launch, exhibiting a
concrete `DataRace` on `channelSlot 0` between `recvW1_0`'s plain load and `sender1`'s plain
slot-reuse store of `5` because `recvW1_0`'s plain stores form no outgoing `HB` edge. -/
theorem unrepairedCtaSharedMode_not_drf :
    ¬ DRF (twoRankCombineLaunch unrepairedCtaSharedModeVariant) initialCombineState := by
  intro hDRF
  have hc := unrepairedCtaSharedModeCheck_true
  unfold unrepairedCtaSharedModeCheck at hc
  cases hRep : replaySchedule unrepairedCtaSharedModeVariant racePrefixSchedule
      ((twoRankCombineLaunch unrepairedCtaSharedModeVariant).initial initialCombineState) with
  | none => simp [hRep] at hc
  | some f =>
    simp only [hRep, Bool.and_eq_true, List.all_eq_true] at hc
    obtain ⟨⟨⟨h13B, h29B⟩, hActAll⟩, hClsAll⟩ := hc
    have hRun := replaySchedule_sound unrepairedCtaSharedModeVariant racePrefixSchedule hRep
    cases h13 : f.history[13]? with
    | none => simp [h13, isIssuedLoadPlain] at h13B
    | some x13 =>
      cases x13 with
      | segment _ _ _ | delivered _ _ _ => simp [h13, isIssuedLoadPlain] at h13B
      | issued a13 e13 =>
        rcases e13 with ⟨b13, ev13, d13⟩
        cases ev13 <;> simp [h13, isIssuedLoadPlain] at h13B
        rename_i ak13 p13 m13
        cases ak13 <;> cases m13 <;> cases d13 <;> simp at h13B
        rcases h13B with ⟨⟨rfl, rfl⟩, rfl⟩
        cases h29 : f.history[29]? with
        | none => simp [h29, isIssuedStorePlainNat] at h29B
        | some x29 =>
          cases x29 with
          | segment _ _ _ | delivered _ _ _ => simp [h29, isIssuedStorePlainNat] at h29B
          | issued a29 e29 =>
            rcases e29 with ⟨b29, ev29, d29⟩
            cases ev29 <;> simp [h29, isIssuedStorePlainNat] at h29B
            rename_i ak29 p29 m29
            cases ak29 <;> cases m29 <;> cases d29 <;> simp at h29B
            rcases h29B with ⟨⟨⟨rfl, rfl⟩, rfl⟩, _⟩
            apply hDRF _ f hRun
            refine ⟨13, 29, _, _, channelSlot 0, .load, .store, .plain, .plain,
              by omega, h13, h29,
              by simp [Occurrence.access, Event.accesses],
              by simp [Occurrence.access, Event.accesses],
              Or.inr rfl, ?_, ?_⟩
            · rintro ⟨_, _, _, _, h, _⟩
            · intro hHB
              have hActor : ∀ y ∈ f.history, ∀ eb, y.event? = some eb → y.program? = some eb.1 := by
                intro y hy eb hev
                have ha := hActAll y hy
                cases y with
                | segment => simp [Occurrence.event?] at hev
                | delivered => simp [occActorOk] at ha
                | issued a e =>
                  simp only [occActorOk, decide_eq_true_eq] at ha
                  simp only [Occurrence.event?, Option.some.injEq] at hev
                  subst hev
                  simp [Occurrence.program?, ha]
              have hClosed : ∀ x ∈ f.history, ∀ a, x.program? = some a → a = recvW1_0 →
                  (∀ ea, x.event? = some ea →
                    ea.1 = a ∧ ea.2.bump? = none ∧ (∀ t, ea.2 ≠ .initiate t) ∧
                    (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
                      ea.2.releaseOf? = some (c, m) →
                      Mode.Pairs (twoRankCombineLaunch unrepairedCtaSharedModeVariant).reach (channelSlot 0)
                        ea.1 eb.1 m m' → eb.1 = recvW1_0)) ∧
                  (∀ b t st, x ≠ .delivered b t st) := by
                intro x hx a hpx haEq
                subst haEq
                have hb := hClsAll x hx
                cases x with
                | segment =>
                  exact ⟨fun _ he => (by cases he), fun _ _ _ h => (by cases h)⟩
                | delivered => simp [occClosedOk] at hb
                | issued a' e =>
                  simp only [Occurrence.program?, Option.some.injEq] at hpx
                  subst hpx
                  simp only [occClosedOk, decide_true, ↓reduceIte, Bool.and_eq_true,
                    decide_eq_true_eq, Option.isNone_iff_eq_none] at hb
                  obtain ⟨⟨⟨heact, hnobump⟩, hnoinit⟩, hrelok⟩ := hb
                  refine ⟨fun ea hea => ?_, fun _ _ _ h => by cases h⟩
                  simp only [Occurrence.event?, Option.some.injEq] at hea
                  subst hea
                  refine ⟨heact, hnobump, fun t ht => ?_, fun c m m' eb hrel hpairs => ?_⟩
                  · dsimp only at ht; rw [ht] at hnoinit; cases hnoinit
                  · simp only [eventReleaseOk, hrel, Bool.false_and, Bool.or_false] at hrelok
                    exact absurd hpairs (not_modePairs_of_noRelease hrelok)
              obtain ⟨b, hpb, hbEq⟩ := no_hb_out_of_pred (fun a => a = recvW1_0)
                hActor hClosed h13 rfl rfl h29 hHB
              simp only [Occurrence.program?, Option.some.injEq] at hpb
              subst hpb
              simp [sender1, recvW1_0, sendCta, recvCta] at hbEq

end VeriTile.Bench.TileScaleDeepEPV1Combine.Contract
