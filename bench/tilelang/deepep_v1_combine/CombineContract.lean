import bench.tilelang.deepep_v1_combine.Kernels
import VeriTile.Dist.Explore.Exhaustive
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.Judgment

/-! # DeepEP v1 intranode K28 Combine Contract (`WORLD_SIZE = 2`, G2(a) + G3 `#636` variant)

Concrete two-rank (`WORLD_SIZE = 2`) distributed S4 launch `twoRankCombineLaunch` (`reach := .global`,
`gridRank := 1`, singleton event groups, zero new `CountingEdge`s, zero new `.atomic .sys` transfer
sites) modeling DeepEP v1 intranode K28 (`combine_main`, `DC:119–352`) in the G2(a) + G3 (`#636`
CTA-scope shared-array) variant:

- **Stated start-state precondition (`PostK27Boundary`):** Channel head/tail words start at `0`,
  `send_head` is rewritten per K27 (`DC:40–69`), and post-expert rows are ready. No proof relies
  on `T.barrier_blocks` exit acquire (E-TS19).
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

- `combineSoundLaunch`, `combineExplorable`, `combineReduceSound`, `twoRankCombine_completes_witness`
  (a kernel-checked two-rank completing run), the three single-change corrupt-run witnesses
  (`droppedCtaSharedSync_corrupt_witness`, `droppedHeadRelease_corrupt_witness`,
  `droppedTailAcquire_corrupt_witness`), and `nonSymmetric_no_complete_runs` are **kernel-proved**
  here.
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

/-- Variant knobs toggling the repaired G2(a)+G3 protocol vs its 4 **single-change** negative
controls and per-channel exhaustive exploration slices. -/
structure CombineVariant where
  /-- Single-change toggle for G3 (`#636`): when `false`, drops `recvW0_0`'s CTA-acquire waits
  on `warp_retired` and `warp_channel_head_idx` before advancing `channel_head_idx` for token 0
  (`DC:247/261/262`), modeling unmodified plain shared-array accesses without changing any other
  step. -/
  ctaSharedSync : Bool := Bool.true
  /-- Single-change toggle for G2(a) room wait: when `false`, drops `sender1`'s `DC:175`
  `wait_ge (channelHead 0) >= 1` room check on 1-slot ring reuse (corresponding to unmodified
  relaxed `DC:265` lacking a release `SyncEdge` in `Kernels.lean`), without changing any other
  step. -/
  roomWaitSync : Bool := Bool.true
  /-- Single-change toggle for cross-rank `DC:253` `sys` acquire on `channel_tail_idx`: when
  `false`, drops `recvW0_0`'s `wait_ge (channelTail 0) >= 1` on token 0 without changing any
  other step. -/
  tailAcquireSync : Bool := Bool.true
  /-- Single-change toggle for symmetric heap visibility (`true` for NVLink-mapped symmetric
  buffers; `false` triggers a symmetric-heap access fault). -/
  symmetric : Bool := Bool.true
  /-- Include Channel `1 → 0` (Rank 1 sender → Rank 0 3-warp receiver CTA, 1-slot ring reuse). -/
  includeRank0 : Bool := Bool.true
  /-- Include Channel `0 → 1` (Rank 0 sender → Rank 1 2-warp receiver CTA). -/
  includeRank1 : Bool := Bool.true
  deriving DecidableEq, Repr

/-- Full two-rank repaired G2(a) + G3 launch (both channels active, 7 agents). -/
def repairedVariant : CombineVariant := {}
/-- Single-change negative control 1: drop G3 CTA shared-array acquire waits (`DC:247/261/262`). -/
def droppedCtaSharedSyncVariant : CombineVariant := { ctaSharedSync := Bool.false }
/-- Single-change negative control 2: drop G2(a) `DC:175` room wait on 1-slot ring reuse. -/
def droppedHeadReleaseVariant : CombineVariant := { roomWaitSync := Bool.false }
/-- Single-change negative control 3: drop `DC:253` cross-rank `sys` acquire on `channel_tail_idx`. -/
def droppedTailAcquireVariant : CombineVariant := { tailAcquireSync := Bool.false }
/-- Single-change negative control 4: disable symmetric heap (`symmetric := false`). -/
def nonSymmetricVariant : CombineVariant := { symmetric := Bool.false }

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
          [ fun _ => ⟨recvW0_0, .wait (.word (warpRetired 0)) .ge 1 (.atomic .cta .acquire), .noValue⟩,
            fun _ => ⟨recvW0_0, .wait (.word (warpHead 0)) .ge 1 (.atomic .cta .acquire), .noValue⟩ ]
        else [])
    ++ [ fun _ => ⟨recvW0_0, .access .store (channelHead 0) (.atomic .sys .release), .store (.of .nat 1)⟩,
         fun _ => ⟨recvW0_0, .wait (.word (channelTail 0)) .ge 2 (.atomic .sys .acquire), .noValue⟩,
         fun _ => ⟨recvW0_0, .access .store (sharedTail 0) (.atomic .cta .release), .store (.of .nat 2)⟩,
         fun _ => ⟨recvW0_0, .wait (.word (warpRetired 0)) .ge 2 (.atomic .cta .acquire), .noValue⟩,
         fun _ => ⟨recvW0_0, .access .store (channelHead 0) (.atomic .sys .release), .store (.of .nat 2)⟩ ]
  else []

/-- Receiver warp 1 on Rank 0 (`DC:284, 312, 318, 343–345, 350`): reduces token `(0, 0)`
(`local 1 + remote = 4`), then CTA-releases `warp_channel_head_idx` and `warp_retired`. -/
def scriptRecvW1_0 (v : CombineVariant) : List Step :=
  if v.includeRank0 then
    [ fun _ => ⟨recvW1_0, .wait (.word (sharedTail 0)) .ge 1 (.atomic .cta .acquire), .noValue⟩,
      fun _ => ⟨recvW1_0, .access .load (channelSlot 0) .plain, .noValue⟩,
      fun loaded => ⟨recvW1_0, .access .store (recvOut 0 0) .plain, .store (addNatCell 1 loaded)⟩,
      fun _ => ⟨recvW1_0, .access .store (warpHead 0) (.atomic .cta .release), .store (.of .nat 1)⟩,
      fun _ => ⟨recvW1_0, .access .store (warpRetired 0) (.atomic .cta .release), .store (.of .nat 1)⟩ ]
  else []

/-- Receiver warp 2 on Rank 0 (`DC:284, 312, 318, 343–345, 350`): reduces token `(0, 1)`
(`remote = 5`), then CTA-releases `warp_channel_head_idx` and `warp_retired`. -/
def scriptRecvW2_0 (v : CombineVariant) : List Step :=
  if v.includeRank0 then
    [ fun _ => ⟨recvW2_0, .wait (.word (sharedTail 0)) .ge 2 (.atomic .cta .acquire), .noValue⟩,
      fun _ => ⟨recvW2_0, .access .load (channelSlot 0) .plain, .noValue⟩,
      fun loaded => ⟨recvW2_0, .access .store (recvOut 0 1) .plain, .store (addNatCell 0 loaded)⟩,
      fun _ => ⟨recvW2_0, .access .store (warpHead 0) (.atomic .cta .release), .store (.of .nat 2)⟩,
      fun _ => ⟨recvW2_0, .access .store (warpRetired 0) (.atomic .cta .release), .store (.of .nat 2)⟩ ]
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
  rcases v with ⟨cta, head, tail, sym, r0, r1⟩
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

/-- Explicit `PostK27Boundary 2 2` witness satisfied by `initialCombineState`. -/
def initialPostK27Boundary : PostK27Boundary 2 2 where
  channelIndicesZeroed :=
    (initialCombineState.cell (channelHead 0)).readAs .nat = some 0 ∧
    (initialCombineState.cell (channelTail 0)).readAs .nat = some 0 ∧
    (initialCombineState.cell (channelHead 1)).readAs .nat = some 0 ∧
    (initialCombineState.cell (channelTail 1)).readAs .nat = some 0
  sendHeadRewritten := twoRankSendHead 0 1 0 = -2 ∧ twoRankSendHead 1 1 0 = -2
  dispatchOutputsVisible := MoEDispatch twoRankRouting twoRankRows twoRankTokens twoRankRecv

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

/-- Corrupt schedule for single-change `droppedCtaSharedSyncVariant` (unmodified G3: warp 0
advances `channel_head_idx` before reduction warp 1 reads token 0, letting Rank 1's sender
overwrite slot 0 with `5`, producing `out0_0 = 6 ≠ 4`). -/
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

/-- Corrupt schedule for single-change `droppedHeadReleaseVariant` (dropped G2(a) `DC:175` room
wait on token 1: Rank 1's sender immediately overwrites slot 0 with `5` before Rank 0 reads
token 0, producing `out0_0 = 6 ≠ 4`). -/
def droppedHeadReleaseSchedule : List Agent :=
  doN sender1 5 ++ [sender1] ++
  doN recvW0_0 2 ++
  doN recvW1_0 5 ++ [recvW1_0] ++
  doN recvW0_0 5 ++
  doN recvW2_0 5 ++ [recvW2_0] ++
  doN recvW0_0 2 ++ [recvW0_0] ++
  rank1ChannelSchedule

/-- Corrupt schedule for single-change `droppedTailAcquireVariant` (dropped `DC:253` `sys` acquire
on `channel_tail_idx`: Rank 0 reads stale sentinel `99` before Rank 1 writes slot 0, producing
`out0_0 = 100 ≠ 4`). -/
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

/-! ## Headline Theorems: Completing Witness and 4 Single-Change Negative Controls -/

/-- Kernel-checked two-rank completing run witness for `twoRankCombineLaunch repairedVariant`:
reaches a `Complete` final state whose `combineObs` matches `expectedCombineObs` and whose
four token outputs match signed `VeriTile.Dist.moeCombine_of_moeDispatch`. -/
theorem twoRankCombine_completes_witness :
    ∃ cs f,
      Run (twoRankCombineLaunch repairedVariant)
        ((twoRankCombineLaunch repairedVariant).initial initialCombineState) cs f ∧
      Complete f ∧
      observe combineObs f = expectedCombineObs ∧
      (∀ s t, moeCombine twoRankOrder twoRankBack s (t, ()) =
        (twoRankExpectedCombineNat s t : ℝ)) := by
  have hcheck : replayReachesObs repairedVariant repairedCompleteSchedule expectedCombineObs = Bool.true := by
    decide +kernel
  obtain ⟨f, hrun, hfin, hobs⟩ :=
    replayReachesObs_sound repairedVariant repairedCompleteSchedule expectedCombineObs hcheck
  exact ⟨repairedCompleteSchedule.map .agent, f, hrun, hfin, hobs,
    twoRankCombine_roundtrip_moeCombine_of_moeDispatch.2⟩

/-- Single-change negative control 1 (G3 unmodified shared-array accesses): kernel-checked
complete run on the full two-rank launch where premature head release causes Rank 1's sender
to overwrite slot 0 before Rank 0 reduction warp 1 reads token 0 (`out0_0 = 6 ≠ 4`). -/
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

/-- Single-change negative control 2 (G2(a) dropped `DC:175` room wait on 1-slot ring reuse):
kernel-checked complete run on the full two-rank launch where Rank 1's sender overwrites slot 0
with token 1 before Rank 0 consumes token 0 (`out0_0 = 6 ≠ 4`). -/
theorem droppedHeadRelease_corrupt_witness :
    ∃ cs f,
      Run (twoRankCombineLaunch droppedHeadReleaseVariant)
        ((twoRankCombineLaunch droppedHeadReleaseVariant).initial initialCombineState) cs f ∧
      Complete f ∧
      observe combineObs f = corruptOverwriteObs ∧
      observe combineObs f ≠ expectedCombineObs := by
  have hcheck : replayReachesObs droppedHeadReleaseVariant
      droppedHeadReleaseSchedule corruptOverwriteObs = Bool.true := by
    decide +kernel
  obtain ⟨f, hrun, hfin, hobs⟩ := replayReachesObs_sound droppedHeadReleaseVariant
    droppedHeadReleaseSchedule corruptOverwriteObs hcheck
  exact ⟨droppedHeadReleaseSchedule.map .agent, f, hrun, hfin, hobs, by
    rw [hobs]; decide⟩

/-- Single-change negative control 3 (dropped cross-rank `DC:253` `sys` acquire on
`channel_tail_idx`): kernel-checked complete run on the full two-rank launch where Rank 0 reads
stale sentinel `99` before Rank 1 writes slot 0 (`out0_0 = 100 ≠ 4`). -/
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

end VeriTile.Bench.TileScaleDeepEPV1Combine.Contract
